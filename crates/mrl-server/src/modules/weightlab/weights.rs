//! The registry owns file settlement and checkpoint safety. We own job inputs and cache keys.
use super::*;
use crate::modules::{
    artifacts::InputFile,
    builtin::{self, BuiltinJob},
    models::{
        gates, outputs,
        store::{self, VersionRow},
    },
};
use mrl_domain::ids::{JobId, ModelVersionId};

fn mv(id: Uuid) -> String {
    ModelVersionId::from_uuid(id).to_string()
}
pub(crate) async fn ready(c: &Call, id: &str) -> Result<VersionRow> {
    let id: ModelVersionId = scope::parse_id(id, "model version")?;
    gates::ready_in(c.db(), c.org, c.project, id.as_uuid())
        .await?
        .filter(|v| v.code_approved())
        .ok_or_else(|| JobsError::not_found("ready model version"))
}

pub(crate) async fn versions(c: &Call) -> Result<Value> {
    type VersionSummary = (
        Uuid,
        String,
        i32,
        String,
        Option<Uuid>,
        String,
        Option<String>,
        Value,
    );
    let rows:Vec<VersionSummary>=sqlx::query_as(
        "SELECT v.id,m.name,v.seq,v.state,v.base_model_version_id,v.stage,v.kind,COALESCE(v.source_ref->'control','null'::jsonb)
         FROM model_versions v JOIN models m ON m.id=v.model_id
         WHERE v.org_id=$1 AND v.project_id=$2 AND m.org_id=$1 AND m.project_id=$2
         ORDER BY v.created_at DESC LIMIT 500")
        .bind(c.org).bind(c.project).fetch_all(c.db().pool()).await?;
    let rows:Vec<_>=rows.into_iter().map(|(id,name,seq,state,base,stage,kind,control)|json!({
        "id":mv(id),"name":name,"seq":seq,"state":state,"base":base.map(mv),"kind":kind,"stage":stage,"control":control
    })).collect();
    Ok(json!({"versions":rows}))
}

async fn files(c: &Call, v: &VersionRow, label: &str) -> Result<Vec<InputFile>> {
    Ok(store::files(c.db(), v.id)
        .await?
        .into_iter()
        .map(|f| InputFile {
            name: label.to_string(),
            key: f.object_key,
            sha256: store::hex(&f.sha256),
            size: f.size_bytes as u64,
            local_path: format!("{label}/{}", f.path),
        })
        .collect())
}

async fn cached(c: &Call, version: Uuid) -> Result<Option<(Uuid, String)>> {
    Ok(sqlx::query_as(
        "SELECT j.id,j.state FROM weight_inspections i JOIN jobs j ON j.id=i.job_id
        WHERE i.version_id=$1 AND j.org_id=$2 AND j.project_id=$3",
    )
    .bind(version)
    .bind(c.org)
    .bind(c.project)
    .fetch_optional(c.db().pool())
    .await?)
}

pub(crate) async fn queue_stats(c: &Call, id: &str) -> Result<Value> {
    let v = ready(c, id).await?;
    let mut inputs = files(c, &v, "model").await?;
    if let Some(base) = v
        .base_model_version_id
        .filter(|_| v.kind.as_deref() == Some("full_weights"))
    {
        let b = ready(c, &mv(base)).await?;
        if b.kind == v.kind {
            inputs.extend(files(c, &b, "base").await?);
        }
    }
    // Do not reuse a malformed result accepted by an older verifier.
    let invalid_job = match cached(c, v.id).await? {
        Some((job, state)) if state == "COMPLETED" && !valid_stats(&stats(c, job).await?) => {
            Some(job)
        }
        _ => None,
    };
    let mut tx = c.db().begin().await?;
    store::lock_version(&mut tx, v.id).await?;
    let existing: Option<Uuid> = sqlx::query_scalar(
        "SELECT i.job_id FROM weight_inspections i JOIN jobs j ON j.id=i.job_id
        WHERE version_id=$1 AND j.id IS DISTINCT FROM $2 AND j.state NOT IN ('CANCELLED','FAILED','REJECTED')",
    )
    .bind(v.id).bind(invalid_job)
    .fetch_optional(&mut *tx)
    .await?;
    let job = if let Some(job) = existing {
        job
    } else {
        let job = builtin::submit(
            &mut tx,
            BuiltinJob {
                kind: "DATA_PREP".into(),
                task: "weight_stats".into(),
                org_id: c.org,
                project_id: c.project,
                subject: json!({"model_version_id":id}),
                inputs: json!({}),
                files: inputs,
                created_by: c.actor().into(),
                grants: vec![],
                node_id: None,
            },
        )
        .await?;
        sqlx::query("INSERT INTO weight_inspections VALUES ($1,$2) ON CONFLICT(version_id) DO UPDATE SET job_id=$2")
            .bind(v.id).bind(job.id).execute(&mut *tx).await?;
        c.audit(&mut tx, "weightlab.inspect", job.id).await?;
        job.id
    };
    tx.commit().await?;
    Ok(json!({"job_id":JobId::from_uuid(job)}))
}

async fn stats(c: &Call, job: Uuid) -> Result<Value> {
    let out = builtin::outputs(c.db(), c.org, job)
        .await?
        .ok_or_else(unreadable)?;
    read_file(&c.lab, c.org, &out, "stats.json").await
}
fn unreadable() -> JobsError {
    invalid("The statistics file is missing or damaged. Inspect a ready safetensors version.")
}
pub(crate) async fn inspect(c: &Call, id: &str) -> Result<Value> {
    let v = ready(c, id).await?;
    let Some((job, state)) = cached(c, v.id).await? else {
        return Ok(json!({"state":"NEW"}));
    };
    let mut result = json!({"job_id":JobId::from_uuid(job),"state":state});
    if state == "COMPLETED" {
        let doc = stats(c, job).await?;
        if !valid_stats(&doc) {
            return Err(unreadable());
        }
        result["stats"] = doc;
    }
    Ok(result)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Control {
    method: String,
    other: Option<String>,
    ratio: f64,
    #[serde(default)]
    layers: Vec<u32>,
}
fn incompatible() -> JobsError {
    invalid("Use compatible unquantized models with the same architecture and tokenizer, or the recorded base for this adapter.")
}
fn full(v: &VersionRow) -> Result<()> {
    if v.kind.as_deref() != Some("full_weights") || v.quantization.is_some() {
        return Err(incompatible());
    }
    Ok(())
}

fn compatible(a: &VersionRow, b: &VersionRow) -> Result<()> {
    full(b)?;
    if a.architecture.is_none()
        || a.tokenizer_sha256.is_none()
        || a.architecture != b.architecture
        || a.model_type != b.model_type
        || a.tokenizer_sha256 != b.tokenizer_sha256
    {
        return Err(incompatible());
    }
    Ok(())
}

pub(crate) async fn control(
    c: &Call,
    id: Uuid,
    version: &str,
    params: Value,
    node: Option<Uuid>,
) -> Result<Value> {
    c.allow("models.import").await?;
    let op: Control = decode(params.clone())?;
    let method = op.method.as_str();
    if !matches!(
        method,
        "linear" | "slerp" | "ties" | "dare" | "scale" | "blend" | "unmerge"
    ) || !(0.0..=if method == "scale" { 2.0 } else { 1.0 }).contains(&op.ratio)
        || op.layers.len() > 4096
        || method == "blend" && op.layers.is_empty()
    {
        return Err(invalid("Check the strength, method and layers."));
    }
    let selected = ready(c, version).await?;
    let (a, b) = if matches!(method, "scale" | "unmerge") {
        let base = selected.base_model_version_id.ok_or_else(incompatible)?;
        (ready(c, &mv(base)).await?, selected)
    } else {
        let other = ready(c, op.other.as_deref().ok_or_else(incompatible)?).await?;
        (selected, other)
    };
    full(&a)?;
    if method == "scale" {
        if b.kind.as_deref() != Some("adapter") {
            return Err(incompatible());
        }
    } else if method != "unmerge" {
        compatible(&a, &b)?;
    }
    let mut staged = files(c, &a, "base").await?;
    if method != "unmerge" {
        staged.extend(files(c, &b, "other").await?);
    }
    if matches!(method, "ties" | "dare") {
        let origin = a
            .base_model_version_id
            .filter(|id| Some(*id) == b.base_model_version_id)
            .ok_or_else(incompatible)?;
        let origin = ready(c, &mv(origin)).await?;
        compatible(&a, &origin)?;
        staged.extend(files(c, &origin, "origin").await?);
    }
    let request = json!({"model_version_id":version,"control":params});
    let mut tx = c.db().begin().await?;
    sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1,49001))")
        .bind(id.to_string())
        .execute(&mut *tx)
        .await?;
    let old:Option<(Uuid,bool)>=sqlx::query_as("SELECT version_id, project_id=$2 AND actor=$3 AND request=$4 FROM weight_controls WHERE id=$1")
        .bind(id).bind(c.project).bind(c.actor()).bind(&request).fetch_optional(&mut *tx).await?;
    if let Some((output, same)) = old {
        if !same {
            return Err(invalid("Use a new request id for different controls."));
        }
        return Ok(json!({"model_version_id":mv(output)}));
    }
    let model: store::ModelRow = sqlx::query_as(
        "SELECT * FROM models WHERE id=$1 AND org_id=$2 AND project_id=$3 FOR UPDATE",
    )
    .bind(a.model_id)
    .bind(c.org)
    .bind(c.project)
    .fetch_one(&mut *tx)
    .await?;
    let output = store::insert_version(
        &mut tx,
        &model,
        &store::NewVersion {
            source_kind: "merge",
            source_ref: json!({"adapter":mv(b.id),"base":mv(a.id),"control":params}),
            base_model_version_id: Some(a.id),
            files: vec![],
            created_by: c.actor().into(),
        },
    )
    .await?;
    let job = builtin::submit(
        &mut tx,
        BuiltinJob {
            org_id: c.org,
            project_id: c.project,
            kind: "CONVERT".into(),
            task: "weight_ops".into(),
            inputs: json!({"method":method,"ratio":op.ratio,"layers":op.layers}),
            files: staged,
            subject: json!({"model_version_id":mv(output.id)}),
            created_by: c.actor().into(),
            node_id: node,
            grants: vec![],
        },
    )
    .await?;
    store::set_job(&mut tx, output.id, job.id).await?;
    sqlx::query("INSERT INTO weight_controls VALUES ($1,$2,$3,$4,$5)")
        .bind(id)
        .bind(c.project)
        .bind(c.actor())
        .bind(&request)
        .bind(output.id)
        .execute(&mut *tx)
        .await?;
    c.audit(&mut tx, "weightlab.control", output.id).await?;
    tx.commit().await?;
    Ok(json!({"model_version_id":mv(output.id)}))
}

// The built-in verifier commits the output artifact before COMPLETED. Restarting
// repeats only unsettled versions. P26 locks the version and checks both sources.
pub(super) async fn settle(lab: &Lab) -> Result<()> {
    let rows:Vec<(Uuid,Uuid)>=sqlx::query_as("SELECT j.org_id,j.id FROM weight_controls w JOIN model_versions v ON v.id=w.version_id
        JOIN jobs j ON j.id=v.job_id WHERE v.state='IMPORTING' AND j.state='COMPLETED' ORDER BY j.id LIMIT 32")
        .fetch_all(lab.0.db().pool()).await?;
    for (org, id) in rows {
        if let Some(out) = builtin::outputs(lab.0.db(), org, id).await? {
            let produced = outputs::Produced {
                artifact_id: out.artifact_id,
                manifest: out.manifest,
            };
            if let Err(e) = outputs::record(&lab.0, id, Some(&produced)).await {
                tracing::warn!("Weight output {id}: {e}");
            }
        }
    }
    Ok(())
}

async fn read_file(lab: &Lab, org: Uuid, out: &builtin::JobOutputs, path: &str) -> Result<Value> {
    let entry = out.manifest["files"]
        .as_array()
        .and_then(|fs| fs.iter().find(|f| f["path"] == path))
        .ok_or_else(unreadable)?;
    let hash = entry["sha256"].as_str().ok_or_else(unreadable)?;
    let size = entry["size"]
        .as_u64()
        .filter(|n| *n <= 32 * 1024 * 1024)
        .ok_or_else(unreadable)?;
    let store = lab
        .0
        .store
        .org_store(&outputs::storage_org(org))
        .await
        .map_err(|_| unreadable())?;
    let key = store.keys().blob(hash).map_err(|_| unreadable())?;
    let bytes = store
        .get(&key)
        .await
        .map_err(|e| SeamError::new("weightlab", e.to_string()))?;
    if bytes.len() as u64 != size || mrl_storage::sha256_hex(&bytes) != hash {
        return Err(unreadable());
    }
    serde_json::from_slice(&bytes).map_err(|_| unreadable())
}

use crate::modules::jobs::{CompletionVerifier, JobRow, Rejection, Verification};
use crate::seams::SeamError;

#[async_trait::async_trait]
impl CompletionVerifier for Lab {
    fn name(&self) -> &'static str {
        "weight_outputs"
    }
    async fn verify(&self, job: &JobRow) -> std::result::Result<Verification, SeamError> {
        if !matches!(job.kind.as_str(), "DATA_PREP" | "CONVERT") {
            return Ok(Verification::Abstain);
        }
        let seam = |e: sqlx::Error| SeamError::new("weightlab", e.to_string());
        let task: Option<String> =
            sqlx::query_scalar("SELECT task FROM builtin_jobs WHERE job_id=$1")
                .bind(job.id)
                .fetch_optional(self.0.db().pool())
                .await
                .map_err(seam)?;
        let path = match task.as_deref() {
            Some("weight_ops") => "inspection.json",
            Some("weight_stats") => "stats.json",
            _ => return Ok(Verification::Abstain),
        };
        let out = builtin::outputs(self.0.db(), job.org_id, job.id)
            .await
            .map_err(seam)?
            .ok_or_else(|| SeamError::new("weightlab", "Waiting for the output files."))?;
        let valid = match read_file(self, job.org_id, &out, path).await {
            Ok(doc) if path == "inspection.json" => {
                doc["kind"] == "full_weights"
                    && doc["format"] == "safetensors"
                    && out.manifest["files"].as_array().is_some_and(|files| {
                        files.iter().any(|f| {
                            f["path"].as_str().is_some_and(|p| {
                                p.starts_with("model/") && p.ends_with(".safetensors")
                            })
                        })
                    })
            }
            Ok(doc) => valid_stats(&doc),
            Err(JobsError::Seam(e)) => return Err(e),
            Err(_) => false,
        };
        Ok(if valid {
            Verification::Verified
        } else {
            Verification::Failed(Rejection::new(
                crate::modules::models::codes::UNREADABLE,
                None,
                "The weight job did not produce a usable result.",
            ))
        })
    }
}

fn valid_stats(doc: &Value) -> bool {
    doc["parameters"].is_u64()
        && doc["sampled"].is_boolean()
        && doc["tensors"].as_array().is_some_and(|rows| {
            !rows.is_empty()
                && rows.len() <= 40000
                && rows.iter().all(|r| {
                    r["name"].is_string()
                        && r.get("change").is_none_or(Value::is_number)
                        && r.get("adapter_rank").is_none_or(Value::is_u64)
                        && r["bins"]
                            .as_array()
                            .is_some_and(|a| a.len() == 12 && a.iter().all(Value::is_u64))
                        && r["sampled"].is_boolean()
                        && [
                            "mean", "std", "norm", "sparsity", "samples", "count", "min", "max",
                        ]
                        .iter()
                        .all(|k| r[*k].is_number())
                })
        })
}

#[test]
fn inspection_rejects_malformed_optional_fields() {
    let doc = json!({"parameters":1,"sampled":false,"tensors":[{"name":"weight","bins":vec![0;12],"sampled":false,"mean":1,"std":0,"norm":1,"sparsity":0,"samples":1,"count":1,"min":1,"max":1,"change":0.1,"adapter_rank":1}]});
    assert!(valid_stats(&doc));
    for field in ["change", "adapter_rank"] {
        let mut bad = doc.clone();
        bad["tensors"][0][field] = json!("bad");
        assert!(!valid_stats(&bad), "{field}");
    }
}
