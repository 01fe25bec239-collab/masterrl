//! Offline feedback generation. A Run pins the registry versions and settings. The worker
//! supplies only answers. The server pairs them with the original, hash-checked prompts.

use super::api::{self, TaskRow};
use super::spec::{self, ItemInput};
use super::{label, Feedback};
use crate::app::AppState;
use crate::db::{Db, Tx};
use crate::modules::artifacts::InputFile;
use crate::modules::builtin::{self, BuiltinJob};
use crate::modules::checkpoints::service::storage_org;
use crate::modules::evals::EvalsError;
use crate::modules::jobs::chains::{CompletionWrite, PreparedVerification};
use crate::modules::jobs::{
    scope, CompletionVerifier, JobRow, JobsError, Projects, Rejection, Verification,
};
use crate::modules::lineage::{LineageWriter, NodeRef, Relation};
use crate::modules::runs::experiments;
use crate::modules::{datasets, models};
use crate::seams::{RequestContext, SeamError};
use async_trait::async_trait;
use mrl_domain::failure::{FailureClass, FailureCode};
use mrl_domain::ids::{DatasetVersionId, FeedbackTaskId, JobId, ModelVersionId, ProjectId, RunId};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use utoipa::ToSchema;
use uuid::Uuid;

const MAX_INPUT: usize = 16 << 20;
const MAX_OUTPUT: u64 = 32 << 20;

/// Generate feedback items from a registered prompt dataset using local HF models.
#[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = FeedbackGenerationInput)]
pub struct GenerationInput {
    /// READY rl.prompt.v1 version in this project.
    pub dataset_version_id: String,
    /// One or two distinct READY, full-weight causal language models.
    pub model_version_ids: Vec<String>,
    /// Samples per model and prompt, 1–8. Defaults to two for a single-model pair, else one.
    pub samples: Option<usize>,
    /// Maximum new tokens, 1–2048 (default 128).
    pub max_tokens: Option<u32>,
    /// Sampling temperature, 0–2 (default 0.7). Zero selects greedy decoding.
    pub temperature: Option<f64>,
    /// Reproducible CPU sampling seed (default 0).
    pub seed: Option<u32>,
}

/// Validated request and the exact bytes staged for generation.
pub(super) struct Plan {
    dataset: Uuid,
    base: Uuid,
    settings: Value,
    prompts: InputFile,
}

fn invalid(message: &str) -> EvalsError {
    api::field(
        "/generate",
        message,
        "Check the model and dataset versions and sampling settings.",
    )
}

fn seam(e: impl std::fmt::Display) -> SeamError {
    SeamError::new("feedback generation", e.to_string())
}

fn prompt(row: &Value) -> Option<String> {
    let value = &row["prompt"];
    if let Some(s) = value.as_str() {
        return Some(s.to_owned());
    }
    let mut lines = Vec::new();
    for msg in value.as_array()? {
        lines.push(format!(
            "{}: {}",
            msg["role"].as_str()?,
            msg["content"].as_str()?
        ));
    }
    Some(lines.join("\n"))
}

async fn stage_prompts(
    svc: &Feedback,
    v: &datasets::store::VersionRow,
    count: usize,
) -> Result<InputFile, EvalsError> {
    let store = svc
        .store
        .org_store(&storage_org(v.org_id))
        .await
        .map_err(seam)?;
    let bad = || invalid("The prompt dataset has missing, invalid or oversized records.");
    let pages = v
        .summary
        .as_ref()
        .and_then(|s| s["browse"].as_array())
        .ok_or_else(bad)?;
    let mut bytes = Vec::new();
    let mut n = 0;
    for page in pages {
        let path = page["path"]
            .as_str()
            .filter(|s| s.starts_with("browse/"))
            .ok_or_else(bad)?;
        let f = datasets::store::file(&svc.db, v.id, path)
            .await?
            .filter(|f| f.role == "derived" && f.size_bytes <= MAX_INPUT as i64)
            .ok_or_else(bad)?;
        let data = store.get(&f.object_key).await.map_err(seam)?;
        if data.len() != f.size_bytes as usize || Sha256::digest(&data).as_slice() != f.sha256 {
            return Err(bad());
        }
        for line in data.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
            let text = serde_json::from_slice(line)
                .ok()
                .as_ref()
                .and_then(prompt)
                .filter(|s| {
                    !s.trim().is_empty() && !s.contains('\0') && s.chars().count() <= spec::MAX_TEXT
                })
                .ok_or_else(bad)?;
            serde_json::to_writer(&mut bytes, &text).map_err(seam)?;
            bytes.push(b'\n');
            n += 1;
            if bytes.len() > MAX_INPUT || n > count {
                return Err(bad());
            }
        }
    }
    if n != count {
        return Err(bad());
    }
    Ok(label::stage(&svc.store, v.org_id, "prompts", "prompts.jsonl", bytes).await?)
}

pub(super) async fn prepare(
    state: &AppState,
    svc: &Feedback,
    ctx: &RequestContext,
    (org, project): (Uuid, Uuid),
    kind: &str,
    g: GenerationInput,
) -> Result<Plan, EvalsError> {
    let prj = ProjectId::from_uuid(project).to_string();
    scope::authorize(
        state,
        &ctx.clone().with_project(prj.clone()),
        "runs.submit",
        &scope::resource("project", Some(prj), org, project),
    )
    .await?;
    let pair = kind == "pairwise";
    let models = g.model_version_ids.len();
    let samples = g.samples.unwrap_or(if pair && models == 1 { 2 } else { 1 });
    let tokens = g.max_tokens.unwrap_or(128);
    let temp = g.temperature.unwrap_or(0.7);
    if !(1..=2).contains(&models)
        || !(1..=8).contains(&samples)
        || !(1..=2048).contains(&tokens)
        || !(0.0..=2.0).contains(&temp)
        || (samples > 1 && temp == 0.0)
        || (pair && models == 1 && !samples.is_multiple_of(2))
    {
        return Err(invalid("Use one or two models, 1–8 samples, 1–2048 tokens and temperature 0–2. Multiple samples need positive temperature. Single-model pairs need even samples."));
    }
    let data = datasets::api::authorized_version(
        state,
        &svc.db,
        ctx,
        &g.dataset_version_id,
        "datasets.read",
    )
    .await?;
    if (data.org_id, data.project_id) != (org, project) {
        return Err(JobsError::not_found("dataset version").into());
    }
    datasets::api::export_allowed(&data)?;
    let count = data
        .row_count
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or_default();
    let per = models * samples / if pair { 2 } else { 1 };
    if data.state != "READY"
        || data.schema_id != "rl.prompt.v1"
        || count == 0
        || count > spec::MAX_ITEMS_PER_REQUEST / per
    {
        return Err(invalid(
            "Use a ready rl.prompt.v1 dataset that produces 1–2000 feedback items.",
        ));
    }
    let registry = models::Models {
        db: svc.db.clone(),
        store: svc.store.clone(),
        projects: Projects::registered(&svc.db),
    };
    let mut ids = Vec::new();
    for name in &g.model_version_ids {
        let v =
            models::api::authorized_version(state, &registry, ctx, name, &["models.read"]).await?;
        if (v.org_id, v.project_id) != (org, project) {
            return Err(JobsError::not_found("model version").into());
        }
        let id = ModelVersionId::from_uuid(v.id);
        let acknowledged = models::store::acknowledged(&svc.db, project, v.model_id).await?;
        if v.state != "READY"
            || v.kind.as_deref() != Some("full_weights")
            || !matches!(v.family.as_deref(), Some("decoder" | "decoder-moe"))
            || v.quantization.is_some()
            || v.requires_remote_code
            || v.tokenizer_sha256.is_none()
            || !v
                .license_sha256
                .as_ref()
                .is_some_and(|h| acknowledged.contains(h))
            || ids.contains(&id)
            || !models::store::files(&svc.db, v.id)
                .await?
                .iter()
                .any(|f| f.role == "weights" && f.format == "safetensors")
        {
            return Err(invalid("Choose distinct ready decoder models with full safetensors weights, a tokenizer, no custom code and an accepted license."));
        }
        ids.push(id);
    }
    Ok(Plan {
        dataset: data.id,
        base: ids[0].as_uuid(),
        settings: json!({"model_version_ids": ids, "dataset_version_id": DatasetVersionId::from_uuid(data.id),
            "samples":samples,"max_tokens":tokens,"temperature":temp,"seed":g.seed.unwrap_or(0),"prompts":count}),
        prompts: stage_prompts(svc, &data, count).await?,
    })
}

impl Plan {
    pub(super) async fn queue(
        self,
        tx: &mut Tx,
        state: &AppState,
        ctx: &RequestContext,
        t: &TaskRow,
    ) -> Result<JobId, EvalsError> {
        let (org, project) = (t.org_id, t.project_id);
        let run = Uuid::now_v7();
        let exp = experiments::get_or_create(
            tx,
            org,
            project,
            experiments::DEFAULT_EXPERIMENT,
            &t.created_by,
        )
        .await?;
        let hash = Sha256::digest(self.settings.to_string()).to_vec();
        sqlx::query("INSERT INTO runs (id,org_id,project_id,experiment_id,name,kind,algorithm_id,base_model_version_id,submit_key,submit_fingerprint,created_by)
            VALUES ($1,$2,$3,$4,$5,'GENERATE','generate',$6,$7,$8,$9)")
            .bind(run).bind(org).bind(project).bind(exp).bind(&t.name).bind(self.base)
            .bind(format!("feedback:{}",t.id)).bind(&hash).bind(&t.created_by).execute(&mut **tx).await?;
        sqlx::query("INSERT INTO run_configs (run_id,org_id,submitted,resolved,resolved_sha256,dataset_version_ids,seeds,runtime_ref)
            VALUES ($1,$2,$3,$3,$4,$5,$6,$7)")
            .bind(run).bind(org).bind(&self.settings).bind(hash).bind(vec![self.dataset])
            .bind(json!({"global": self.settings["seed"]})).bind(builtin::launch::runtime_ref()).execute(&mut **tx).await?;
        let job = builtin::submit_with_run(tx, BuiltinJob {
            org_id: org, project_id: project, kind: "GENERATE".into(), task:"generate".into(),
            inputs: self.settings, files: vec![self.prompts], grants: vec![], node_id: None,
            subject: json!({"kind":"feedback_generation","feedback_task_id": FeedbackTaskId::from_uuid(t.id)}),
            created_by:t.created_by.clone(),
        }, Some(run)).await?;
        scope::audit(
            tx,
            state,
            ctx,
            (org, project),
            "runs.submit",
            RunId::from_uuid(run).to_string(),
        )
        .await?;
        Ok(JobId::from_uuid(job.id))
    }
}

#[derive(Deserialize)]
struct Settings {
    model_version_ids: Vec<ModelVersionId>,
    dataset_version_id: DatasetVersionId,
    samples: usize,
    prompts: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Answer {
    prompt: usize,
    model: usize,
    sample: usize,
    completion: String,
}

fn items(
    task: &TaskRow,
    run: Uuid,
    s: &Settings,
    prompts: &[u8],
    answers: &[u8],
) -> Option<Vec<ItemInput>> {
    let mut slots = std::collections::BTreeMap::new();
    for line in answers
        .strip_suffix(b"\n")
        .unwrap_or(answers)
        .split(|&c| c == b'\n')
    {
        let a: Answer = serde_json::from_slice(line).ok()?;
        if a.prompt >= s.prompts
            || a.model >= s.model_version_ids.len()
            || a.sample >= s.samples
            || slots
                .insert((a.prompt, a.model, a.sample), a.completion)
                .is_some()
        {
            return None;
        }
    }
    let mut output = Vec::new();
    for (n, line) in prompts
        .strip_suffix(b"\n")?
        .split(|&c| c == b'\n')
        .enumerate()
    {
        let text: String = serde_json::from_slice(line).ok()?;
        for (idx, model) in s.model_version_ids.iter().enumerate() {
            for sample in 0..s.samples {
                let Some(a) = slots.remove(&(n, idx, sample)) else {
                    continue;
                };
                let mut origin = json!({"generated_by":RunId::from_uuid(run),"dataset_version_id":s.dataset_version_id,
                    "prompt":n,"model_a": model,"sample_a":sample});
                let mut b = None;
                if task.kind == "pairwise" {
                    let (other, k) = if s.model_version_ids.len() == 1 {
                        (0, sample + 1)
                    } else {
                        (1, sample)
                    };
                    b = Some(slots.remove(&(n, other, k))?);
                    origin["model_b"] = json!(s.model_version_ids[other]);
                    origin["sample_b"] = json!(k);
                }
                output.push(ItemInput {
                    prompt: text.clone(),
                    response_a: a,
                    response_b: b,
                    origin: Some(origin),
                    gold: None,
                });
            }
        }
    }
    let expected = s.prompts * s.samples * s.model_version_ids.len()
        / if task.kind == "pairwise" { 2 } else { 1 };
    if !slots.is_empty() || output.len() != expected {
        return None;
    }
    let mut errors = Vec::new();
    spec::check_items(&task.kind, &task.config.0, &output, &mut errors);
    errors.is_empty().then_some(output)
}

#[derive(Debug)]
struct Publish {
    task: TaskRow,
    run: Uuid,
    artifact: Uuid,
    dataset: Uuid,
    models: Vec<Uuid>,
    items: Vec<ItemInput>,
}

#[async_trait]
impl CompletionWrite for Publish {
    async fn commit(&self, tx: &mut Tx) -> Result<(), SeamError> {
        let t = &self.task;
        let result = sqlx::query(
            "UPDATE feedback_tasks SET generated_artifact_id=$2
            WHERE id=$1 AND state='OPEN' AND generated_artifact_id IS NULL
              AND EXISTS (SELECT 1 FROM dataset_versions v JOIN datasets d ON d.id = v.dataset_id
                WHERE v.id=$3 AND v.state='READY' AND d.deleted_at IS NULL
                  AND NOT dataset_version_is_restricted(v.id) FOR SHARE OF v,d)",
        )
        .bind(t.id)
        .bind(self.artifact)
        .bind(self.dataset)
        .execute(&mut **tx)
        .await
        .map_err(seam)?;
        if result.rows_affected() == 0 {
            // Roll back the guarded job transition. A new verification sees the closure
            // or dataset policy change and fails the job instead of losing its items.
            return Err(seam(
                "The feedback task or prompt dataset changed during verification.",
            ));
        }
        api::insert_items(tx, t, &self.items).await.map_err(seam)?;
        let org = storage_org(t.org_id);
        let task = NodeRef::new("fbt", t.id);
        let run = NodeRef::new("run", self.run);
        for (from, rel, to) in [
            (task, Relation::GeneratedBy, run),
            (
                run,
                Relation::DerivedFrom,
                NodeRef::new("dsv", self.dataset),
            ),
            (run, Relation::Produced, NodeRef::new("art", self.artifact)),
        ] {
            LineageWriter::link(tx, &org, from, rel, to)
                .await
                .map_err(seam)?;
        }
        for &model in &self.models {
            LineageWriter::link(
                tx,
                &org,
                task,
                Relation::GeneratedBy,
                NodeRef::new("mv", model),
            )
            .await
            .map_err(seam)?;
        }
        Ok(())
    }
}

/// Verifies local generation output before the job and feedback items commit together.
pub struct GeneratedItems(pub Db);

fn failed() -> PreparedVerification {
    (Verification::Failed(Rejection::failure(
        FailureCode::class_only(FailureClass::VerificationFailed),
        "The generated answers are incomplete or invalid, or their task or prompt dataset is no longer available.",
    )), None)
}

#[async_trait]
impl CompletionVerifier for GeneratedItems {
    fn name(&self) -> &'static str {
        "feedback_generation"
    }

    async fn verify(&self, job: &JobRow) -> Result<Verification, SeamError> {
        Ok(self.prepare(job).await?.0)
    }

    async fn prepare(&self, job: &JobRow) -> Result<PreparedVerification, SeamError> {
        let Some(run) = job.run_id.filter(|_| job.kind == "GENERATE") else {
            return Ok((Verification::Abstain, None));
        };
        let Some(id) = job
            .subject_ref
            .as_ref()
            .and_then(|v| v["feedback_task_id"].as_str())
            .and_then(|s| s.parse::<FeedbackTaskId>().ok())
        else {
            return Ok(failed());
        };
        let Some(task) = api::fetch_task(&self.0, id.as_uuid())
            .await
            .map_err(seam)?
            .filter(|t| {
                (t.org_id, t.project_id, t.state.as_str()) == (job.org_id, job.project_id, "OPEN")
            })
        else {
            return Ok(failed());
        };
        let org = storage_org(job.org_id);
        type Output = (Value, sqlx::types::Json<Vec<InputFile>>, Uuid);
        let row: Option<Output> = sqlx::query_as(
            "SELECT b.inputs,b.files,a.id FROM builtin_jobs b
             JOIN artifacts a ON a.id=b.artifact_id AND a.org_id=$2 AND a.project_id=$3
             JOIN run_configs r ON r.run_id=$4 AND r.org_id=$5 AND r.resolved=b.inputs
             JOIN dataset_versions v ON v.id=r.dataset_version_ids[1] AND v.org_id=$5
             JOIN datasets d ON d.id=v.dataset_id AND d.org_id=$5 AND d.project_id=$6
             WHERE b.job_id=$1 AND b.task='generate' AND b.upload_attempt_id=$7
               AND v.state='READY' AND NOT dataset_version_is_restricted(v.id) AND d.deleted_at IS NULL
               AND a.state='COMMITTED' AND a.kind='dataset'")
            .bind(job.id).bind(&org).bind(ProjectId::from_uuid(job.project_id).to_string())
            .bind(run).bind(job.org_id).bind(job.project_id).bind(job.current_attempt_id)
            .fetch_optional(self.0.pool()).await.map_err(seam)?;
        let Some((settings, files, artifact)) = row else {
            return Ok(failed());
        };
        let s: Settings = serde_json::from_value(settings).map_err(seam)?;
        let [input] = files.0.as_slice() else {
            return Ok(failed());
        };
        let store = label::store_for(&self.0).ok_or_else(|| seam("no feedback storage"))?;
        let st = store.org_store(&org).await.map_err(seam)?;
        if input.size > MAX_INPUT as u64
            || st.keys().blob(&input.sha256).map_err(seam)? != input.key
        {
            return Ok(failed());
        }
        let prompts = st.get(&input.key).await.map_err(seam)?;
        if input.size != prompts.len() as u64 || mrl_storage::sha256_hex(&prompts) != input.sha256 {
            return Ok(failed());
        }
        let read = |path| {
            crate::modules::evals::benchmarks::verifier::output_file(
                &self.0,
                &store,
                (job.org_id, job.id),
                path,
                MAX_OUTPUT,
            )
        };
        let Ok(parquet) = read("generations.parquet").await? else {
            return Ok(failed());
        };
        // The archive is opaque in the core. Check its framing and footer bounds.
        // Only the strict JSONL rows below can create feedback items.
        let Some(footer) = parquet
            .strip_prefix(b"PAR1")
            .and_then(|b| b.strip_suffix(b"PAR1"))
            .and_then(|body| body.split_last_chunk::<4>())
        else {
            return Ok(failed());
        };
        let size = u32::from_le_bytes(*footer.1) as usize;
        if size == 0 || size > footer.0.len() {
            return Ok(failed());
        }
        let Ok(bytes) = read("generations.jsonl").await? else {
            return Ok(failed());
        };
        let Some(items) = items(&task, run, &s, &prompts, &bytes) else {
            return Ok(failed());
        };
        let write = Publish {
            task,
            run,
            artifact,
            dataset: s.dataset_version_id.as_uuid(),
            models: s
                .model_version_ids
                .iter()
                .map(ModelVersionId::as_uuid)
                .collect(),
            items,
        };
        Ok((Verification::Verified, Some(Arc::new(write))))
    }
}
