//! Offline GGUF exports. Keep the full weights immutable. The new artifact
//! has no training role and is linked only when its job commits.
use crate::modules::{
    artifacts::InputFile,
    builtin::{self, BuiltinJob},
    checkpoints::service::storage_org,
    jobs::{
        chains::{CompletionWrite, PreparedVerification},
        scope, CompletionVerifier, Job, JobRow, JobsError, Rejection, Verification,
    },
    lineage::{LineageWriter, NodeRef, Relation},
    models::{api::authorized_version, gates, store, Models},
};
use crate::seams::SeamError;
use crate::{AppState, Db, RequestContext, ServerModule, Tx};
use axum::{
    extract::{Path, State},
    http::StatusCode,
    routing::post,
    Extension, Json, Router,
};
use mrl_domain::failure::{FailureClass, FailureCode};
use serde_json::{json, Value};
use std::sync::Arc;
use utoipa::OpenApi;
use uuid::Uuid;

/// API for exporting a model as a GGUF artifact.
pub(crate) struct GgufModule(pub(crate) Arc<Models>);

#[derive(OpenApi)]
#[openapi(paths(export), components(schemas(GgufExport, GgufFormat)))]
struct Doc;

impl ServerModule for GgufModule {
    fn name(&self) -> &'static str {
        "gguf"
    }
    fn routes(&self) -> Router<AppState> {
        Router::new()
            .route("/gguf/{mv}/exports", post(export))
            .route_layer(axum::middleware::from_fn(
                crate::modules::jobs::error::render,
            ))
            .layer(Extension(self.0.clone()))
    }
    fn openapi(&self) -> utoipa::openapi::OpenApi {
        Doc::openapi()
    }
}

#[derive(serde::Deserialize, serde::Serialize, utoipa::ToSchema)]
#[serde(rename_all = "lowercase")]
enum GgufFormat {
    F16,
    Q8_0,
    Q4_0,
}

#[derive(serde::Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct GgufExport {
    format: GgufFormat,
}

fn unsuitable() -> JobsError {
    JobsError::illegal("Choose a ready full Llama model with safetensors and an accepted license.")
}

#[utoipa::path(post,path="/gguf/{mv}/exports",operation_id="gguf_export_model",tag="models",
params(("mv"=String,Path,description="Full model version.")),request_body=GgufExport,
responses((status=202,description="Inference-only export job.",body=Job),
(status=409,description="The source cannot be converted.",body=crate::error::Problem)))]
async fn export(
    State(state): State<AppState>,
    Extension(models): Extension<Arc<Models>>,
    ctx: RequestContext,
    Path(mv): Path<String>,
    Json(body): Json<GgufExport>,
) -> Result<(StatusCode, Json<Job>), JobsError> {
    let v = authorized_version(&state, &models, &ctx, &mv, &["models.export"]).await?;
    let db = models.db();
    let (org, project) = (v.org_id, v.project_id);
    let files = store::files(db, v.id).await?;
    let accepted = store::acknowledged(db, project, v.model_id).await?;
    let mut tx = db.begin().await?;
    let current = store::lock_version(&mut tx, v.id)
        .await?
        .filter(|m| {
            m.org_id == org
                && m.project_id == project
                && m.state == "READY"
                && m.kind.as_deref() == Some("full_weights")
                && m.quantization.is_none()
                && !m.requires_remote_code
                && m.model_type.as_deref() == Some("llama")
                && m.license_sha256
                    .as_ref()
                    .is_some_and(|h| accepted.contains(h))
                && m.manifest_sha256.is_some()
                && m.manifest_sha256 == v.manifest_sha256
        })
        .ok_or_else(unsuitable)?;
    if !gates::source_eligible(&mut tx, &current).await?
        || !files.iter().any(|f| f.path == "model.safetensors")
    {
        return Err(unsuitable());
    }
    let (kind, task) = match body.format {
        GgufFormat::F16 => ("CONVERT", "gguf"),
        _ => ("QUANTIZE", "quantize"),
    };
    let subject = json!({"kind":"gguf","model_version_id":mrl_domain::ids::ModelVersionId::from_uuid(v.id).to_string(),"format":body.format});
    let prior:Option<JobRow>=sqlx::query_as("SELECT * FROM jobs WHERE org_id=$1 AND project_id=$2 AND kind=$3 AND subject_ref=$4 AND state NOT IN ('FAILED','CANCELLED','REJECTED') ORDER BY created_at DESC LIMIT 1")
        .bind(org).bind(project).bind(kind).bind(&subject).fetch_optional(&mut *tx).await?;
    if let Some(job) = prior {
        return Ok((StatusCode::ACCEPTED, Json(job.view())));
    }
    let files = files
        .into_iter()
        .filter(|f| {
            matches!(
                f.path.as_str(),
                "config.json"
                    | "model.safetensors"
                    | "tokenizer.model"
                    | "tokenizer.json"
                    | "tokenizer_config.json"
                    | "special_tokens_map.json"
                    | "added_tokens.json"
                    | "chat_template.jinja"
            )
        })
        .map(|f| {
            Ok(InputFile {
                name: "model".into(),
                size: u64::try_from(f.size_bytes).map_err(|_| unsuitable())?,
                key: f.object_key,
                sha256: store::hex(&f.sha256),
                local_path: format!("model/{}", f.path),
            })
        })
        .collect::<Result<Vec<_>, JobsError>>()?;
    let job = builtin::submit(
        &mut tx,
        BuiltinJob {
            org_id: org,
            project_id: project,
            kind: kind.into(),
            task: task.into(),
            inputs: json!({"format":body.format}),
            files,
            subject,
            grants: vec![],
            created_by: ctx.principal.id.clone(),
            node_id: None,
        },
    )
    .await?;
    scope::audit(
        &mut tx,
        &state,
        &ctx,
        (org, project),
        "models.export_gguf",
        mv,
    )
    .await?;
    tx.commit().await?;
    Ok((StatusCode::ACCEPTED, Json(job.view())))
}

/// Finalize only a registered output for the pinned source model.
pub(crate) struct GgufOutputs(pub(crate) Db);

#[derive(Debug)]
struct Link {
    org: Uuid,
    model: Uuid,
    artifact: Uuid,
}

fn seam(e: impl std::fmt::Display) -> SeamError {
    SeamError::new("gguf", e.to_string())
}

#[async_trait::async_trait]
impl CompletionWrite for Link {
    async fn commit(&self, tx: &mut Tx) -> Result<(), SeamError> {
        LineageWriter::link(
            tx,
            &storage_org(self.org),
            NodeRef::new("mv", self.model),
            Relation::ExportedAs,
            NodeRef::new("art", self.artifact),
        )
        .await
        .map_err(seam)
    }
}

fn valid(manifest: &Value, task: &str) -> bool {
    let Some(files) = manifest["files"].as_array() else {
        return false;
    };
    manifest["kind"] == "model"
        && manifest["source"]["task"] == task
        && files.len() == 2
        && [
            ("model.gguf", "weights", "gguf"),
            ("inference.json", "config", "json"),
        ]
        .iter()
        .all(|&(path, role, format)| {
            files.iter().any(|f| {
                f["path"] == path
                    && f["role"] == role
                    && f["format"] == format
                    && f["size"].as_u64().is_some_and(|n| n > 0)
            })
        })
}

#[async_trait::async_trait]
impl CompletionVerifier for GgufOutputs {
    fn name(&self) -> &'static str {
        "gguf_outputs"
    }
    async fn verify(&self, job: &JobRow) -> Result<Verification, SeamError> {
        Ok(self.prepare(job).await?.0)
    }
    async fn prepare(&self, job: &JobRow) -> Result<PreparedVerification, SeamError> {
        let Some(subject) = job.subject_ref.as_ref().filter(|s| s["kind"] == "gguf") else {
            return Ok((Verification::Abstain, None));
        };
        let failed = || {
            (
                Verification::Failed(Rejection::failure(
                    FailureCode::class_only(FailureClass::VerificationFailed),
                    "The GGUF source or output did not pass verification.",
                )),
                None,
            )
        };
        let task = match (job.kind.as_str(), subject["format"].as_str()) {
            ("CONVERT", Some("f16")) => "gguf",
            ("QUANTIZE", Some("q8_0" | "q4_0")) => "quantize",
            _ => return Ok(failed()),
        };
        let Some(id) = subject["model_version_id"]
            .as_str()
            .and_then(|s| s.parse::<mrl_domain::ids::ModelVersionId>().ok())
        else {
            return Ok(failed());
        };
        let Some(v) = gates::ready_in(&self.0, job.org_id, job.project_id, id.as_uuid())
            .await
            .map_err(seam)?
        else {
            return Ok(failed());
        };
        let Some(out) = builtin::outputs(&self.0, job.org_id, job.id)
            .await
            .map_err(seam)?
        else {
            return Ok(failed());
        };
        let mut conn = self.0.pool().acquire().await.map_err(seam)?;
        if !valid(&out.manifest, task)
            || !gates::source_eligible(&mut conn, &v).await.map_err(seam)?
        {
            return Ok(failed());
        }
        Ok((
            Verification::Verified,
            Some(Arc::new(Link {
                org: job.org_id,
                model: v.id,
                artifact: out.artifact_id,
            })),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn require_both_registered_files_from_the_correct_task() {
        let mut manifest = json!({"kind":"model","source":{"task":"quantize"},"files":[
            {"path":"model.gguf","role":"weights","format":"gguf","size":512},
            {"path":"inference.json","role":"config","format":"json","size":100}
        ]});
        assert!(valid(&manifest, "quantize"));
        assert!(!valid(&manifest, "gguf"));
        manifest["files"][1]["path"] = json!("../inference.json");
        assert!(!valid(&manifest, "quantize"));
    }
}
