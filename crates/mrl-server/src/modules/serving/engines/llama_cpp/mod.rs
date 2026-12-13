//! Offline GGUF exports. Keep the full weights immutable. The new artifact
//! has no training role and is linked only when its job commits.
mod header;

use crate::modules::{
    artifacts::{ArtifactStore, InputFile},
    builtin::{self, BuiltinJob},
    checkpoints::service::storage_org,
    jobs::{
        chains::{CompletionWrite, PreparedVerification},
        scope, CompletionVerifier, Job, JobRow, JobsError, Rejection, Verification,
    },
    lineage::{LineageWriter, NodeRef, Relation},
    models::{api::authorized_version, gates, store, submission::Submission, Models},
};
use crate::seams::{AuditEvent, AuditOutcome, AuditSink, SeamError};
use crate::{AppState, Db, RequestContext, ServerModule, Tx};
use axum::{
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
    Extension, Json, Router,
};
use mrl_domain::failure::{FailureClass, FailureCode};
use mrl_domain::ids::{ArtifactId, ProjectId};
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
    fn handler_idempotency_paths(&self) -> &'static [&'static str] {
        &["/gguf/{mv}/exports"]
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

#[derive(serde::Deserialize, serde::Serialize, utoipa::ToSchema)]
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
    headers: HeaderMap,
    Json(body): Json<GgufExport>,
) -> Result<Response, JobsError> {
    let v = authorized_version(&state, &models, &ctx, &mv, &["models.export"]).await?;
    let db = models.db();
    let (org, project) = (v.org_id, v.project_id);
    let key = Submission::new((org, project), &ctx, &headers, "gguf", &mv, &body)?;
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
    if !gates::source_eligible(&mut tx, &current).await? || !valid_source(&current, &files) {
        return Err(unsuitable());
    }
    if let Some(response) = key.claim(&mut tx).await? {
        return Ok(response);
    }
    let (kind, task) = match body.format {
        GgufFormat::F16 => ("CONVERT", "gguf"),
        _ => ("QUANTIZE", "quantize"),
    };
    let subject = json!({"kind":"gguf","model_version_id":mrl_domain::ids::ModelVersionId::from_uuid(v.id).to_string(),"format":body.format,"source_sha256":v.manifest_sha256.as_deref().map(store::hex)});
    let prior:Option<JobRow>=sqlx::query_as("SELECT * FROM jobs WHERE org_id=$1 AND project_id=$2 AND kind=$3 AND subject_ref=$4 AND state NOT IN ('FAILED','CANCELLED','REJECTED') ORDER BY created_at DESC LIMIT 1")
        .bind(org).bind(project).bind(kind).bind(&subject).fetch_optional(&mut *tx).await?;
    if let Some(job) = prior {
        key.save(&mut tx, &job.view()).await?;
        tx.commit().await?;
        return Ok((StatusCode::ACCEPTED, Json(job.view())).into_response());
    }
    let files = files
        .into_iter()
        .filter(|f| staged(&f.path))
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
    key.save(&mut tx, &job.view()).await?;
    tx.commit().await?;
    Ok((StatusCode::ACCEPTED, Json(job.view())).into_response())
}

fn staged(path: &str) -> bool {
    matches!(
        path,
        "config.json"
            | "generation_config.json"
            | "model.safetensors"
            | "tokenizer.model"
            | "tokenizer.json"
            | "tokenizer_config.json"
            | "special_tokens_map.json"
            | "added_tokens.json"
            | "chat_template.jinja"
            | "chat_template.json"
    )
}

fn valid_source(v: &store::VersionRow, files: &[store::FileRow]) -> bool {
    let has = |path: &str| files.iter().any(|f| f.path == path);
    has("config.json")
        && (has("tokenizer.json") || has("tokenizer.model"))
        && files
            .iter()
            .any(|f| f.path == "model.safetensors" && f.role == "weights")
        && files.iter().all(|f| {
            let lower = f.path.to_ascii_lowercase();
            f.path == "model.safetensors"
                || (!matches!(f.role.as_str(), "weights" | "adapter")
                    && ![
                        ".safetensors",
                        ".index.json",
                        ".bin",
                        ".pt",
                        ".pth",
                        ".gguf",
                        ".onnx",
                        ".ckpt",
                    ]
                    .iter()
                    .any(|s| lower.ends_with(s)))
        })
        && v.weights_sha256 == store::weights_hash(files)
        && v.manifest_sha256 == Some(store::files_hash(files.iter()))
}

/// Finalize only a registered output for the pinned source model.
pub(crate) struct GgufOutputs(pub(crate) Db, pub(crate) Arc<ArtifactStore>);

struct Link {
    db: Db,
    project: Uuid,
    manifest: Vec<u8>,
    org: Uuid,
    model: Uuid,
    artifact: Uuid,
}

impl std::fmt::Debug for Link {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Link")
            .field("artifact", &self.artifact)
            .finish_non_exhaustive()
    }
}

fn seam(e: impl std::fmt::Display) -> SeamError {
    SeamError::new("gguf", e.to_string())
}

#[async_trait::async_trait]
impl CompletionWrite for Link {
    async fn commit(&self, tx: &mut Tx) -> Result<(), SeamError> {
        let current = store::lock_version(tx, self.model)
            .await
            .map_err(seam)?
            .filter(|v| {
                v.org_id == self.org
                    && v.project_id == self.project
                    && v.state == "READY"
                    && v.manifest_sha256.as_ref() == Some(&self.manifest)
            })
            .ok_or_else(|| seam("The GGUF source changed during verification."))?;
        if !gates::source_eligible(tx, &current).await.map_err(seam)? {
            return Err(seam("The source checkpoint changed during verification."));
        }
        LineageWriter::link(
            tx,
            &storage_org(self.org),
            NodeRef::new("mv", self.model),
            Relation::ExportedAs,
            NodeRef::new("art", self.artifact),
        )
        .await
        .map_err(seam)?;
        crate::modules::audit::PgAuditSink::new(self.db.clone())
            .record_in(
                tx,
                AuditEvent {
                    at: time::OffsetDateTime::now_utc(),
                    actor: "system:model-registry".into(),
                    org: scope::org_text(self.org),
                    project: Some(ProjectId::from_uuid(self.project).to_string()),
                    action: "models.gguf_exported".into(),
                    target: ArtifactId::from_uuid(self.artifact).to_string(),
                    outcome: AuditOutcome::Success,
                    trace_id: Uuid::now_v7().simple().to_string(),
                },
            )
            .await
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
        let files = store::files(&self.0, v.id).await.map_err(seam)?;
        let Some(manifest) = v.manifest_sha256.as_ref() else {
            return Ok(failed());
        };
        if !valid_source(&v, &files)
            || subject["source_sha256"] != store::hex(manifest)
            || !valid(&out.manifest, task)
        {
            return Ok(failed());
        }
        let org = storage_org(job.org_id);
        let project = ProjectId::from_uuid(job.project_id).to_string();
        let Some(artifact) = self
            .1
            .get(&org, out.artifact_id)
            .await
            .map_err(seam)?
            .filter(|a| {
                a.state == "COMMITTED"
                    && a.kind == "model"
                    && a.project_id.as_deref() == Some(&project)
                    && a.manifest == out.manifest
            })
        else {
            return Ok(failed());
        };
        let Ok(bytes) = crate::modules::evals::benchmarks::verifier::output_file(
            &self.0,
            &self.1,
            (job.org_id, job.id),
            "inference.json",
            64 * 1024,
        )
        .await?
        else {
            return Ok(failed());
        };
        let (key, weights) = self
            .1
            .download_source(&org, &artifact, "model.gguf")
            .await
            .map_err(seam)?;
        let source_files: Value = files
            .iter()
            .filter(|f| staged(&f.path))
            .map(|f| (f.path.clone(), Value::from(store::hex(&f.sha256))))
            .collect();
        let expected = json!({
            "kind":"inference_only", "format":"gguf", "llama_cpp":"b9000",
            "quantization":subject["format"], "sha256":weights.sha256,
            "chat_template_sha256":v.chat_template_sha256.as_deref().map(store::hex),
            "source_files":source_files
        });
        if serde_json::from_slice::<Value>(&bytes).ok() != Some(expected) {
            return Ok(failed());
        }
        // Bound the metadata read even for a hostile artifact. Never fetch all weights.
        let st = self.1.org_store(&org).await.map_err(seam)?;
        let prefix = st
            .get_range(&key, 0..weights.size.min(32 * 1024 * 1024))
            .await
            .map_err(seam)?;
        let file = |path: &str| files.iter().find(|f| f.path == path);
        let (Some(cfg), Some(source)) = (file("config.json"), file("model.safetensors")) else {
            return Ok(failed());
        };
        if !(1..=1024 * 1024).contains(&cfg.size_bytes) || source.size_bytes < 8 {
            return Ok(failed());
        }
        let config_range = 0..cfg.size_bytes as u64;
        let config = st
            .get_range(&cfg.object_key, config_range)
            .await
            .map_err(seam)?;
        let raw = st.get_range(&source.object_key, 0..8).await.map_err(seam)?;
        let Ok(raw) = raw.as_ref().try_into() else {
            return Ok(failed());
        };
        let length = u64::from_le_bytes(raw);
        if !(1..=32 * 1024 * 1024).contains(&length) || length + 8 >= source.size_bytes as u64 {
            return Ok(failed());
        }
        let source_header = st
            .get_range(&source.object_key, 8..8 + length)
            .await
            .map_err(seam)?;
        let (Ok(cfg), Ok(tensors)) = (
            serde_json::from_slice(&config),
            serde_json::from_slice(&source_header),
        ) else {
            return Ok(failed());
        };
        let Some((format, template)) = header::facts(&prefix, weights.size, &cfg, &tensors) else {
            return Ok(failed());
        };
        let mut conn = self.0.pool().acquire().await.map_err(seam)?;
        if subject["format"] != format
            || template != v.chat_template_sha256.as_deref().map(store::hex)
            || !gates::source_eligible(&mut conn, &v).await.map_err(seam)?
        {
            return Ok(failed());
        }
        Ok((
            Verification::Verified,
            Some(Arc::new(Link {
                db: self.0.clone(),
                project: job.project_id,
                manifest: manifest.clone(),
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
