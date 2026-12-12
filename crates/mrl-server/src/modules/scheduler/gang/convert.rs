//! The checkpoint action is dispatched by the existing checkpoint router.
use crate::app::{AppState, ServerModule};
use crate::modules::artifacts::InputFile;
use crate::modules::builtin::{self, BuiltinJob};
use crate::modules::checkpoints::service::{self, CheckpointRow, CheckpointService};
use crate::modules::jobs::{
    scope, CompletionVerifier, Job, JobRow, JobsError, Rejection, Verification,
};
use crate::seams::{RequestContext, SeamError};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use mrl_domain::failure::{FailureClass, FailureCode};
use mrl_domain::ids::CheckpointId;
use serde_json::json;
use utoipa::OpenApi;
use uuid::Uuid;

/// Documents the action served by the checkpoint router.
pub struct DistributedModule;

#[derive(OpenApi)]
#[openapi(paths(consolidate))]
struct Doc;

impl ServerModule for DistributedModule {
    fn name(&self) -> &'static str {
        "distributed"
    }

    fn openapi(&self) -> utoipa::openapi::OpenApi {
        Doc::openapi()
    }
}

fn unsuitable() -> JobsError {
    JobsError::domain(
        crate::modules::checkpoints::codes::NOT_COMMITTED,
        StatusCode::CONFLICT,
        "Choose a committed sharded final checkpoint from a completed training run.",
    )
}

/// Queue one conversion per final checkpoint, after the route authorizes checkpoints.write.
#[utoipa::path(post, path = "/checkpoints/{ckpt}:consolidate", operation_id = "consolidate_checkpoint", tag = "checkpoints",
    params(("ckpt" = String, Path, description = "Sharded checkpoint id.")),
    responses((status = 202, description = "The model conversion job.", body = Job),
              (status = 409, description = "Choose a verified sharded final checkpoint.", body = crate::error::Problem)))]
pub async fn consolidate(
    state: &AppState,
    ctx: &RequestContext,
    service: &CheckpointService,
    row: CheckpointRow,
    (org, project): (Uuid, Uuid),
) -> Result<Response, JobsError> {
    if row.org_id != org || !row.is_final || row.layout != "hf-trainer-v1" {
        return Err(unsuitable());
    }
    let snapshot = service.require_full_verification(row.id).await?;
    let files = service.files(row.id).await?;
    if !files.iter().any(|f| f.path == "shards.json") {
        return Err(unsuitable());
    }
    let mut tx = service.db().begin().await?;
    let valid: Option<Uuid> = sqlx::query_scalar(
        "SELECT r.id FROM runs r JOIN jobs j ON j.run_id=r.id AND j.org_id=r.org_id
         WHERE r.id=$1 AND r.org_id=$2 AND r.project_id=$3 AND r.final_checkpoint_id=$4
           AND j.state='COMPLETED' AND j.kind='TRAIN' FOR UPDATE OF r",
    )
    .bind(row.run_id)
    .bind(org)
    .bind(project)
    .bind(row.id)
    .fetch_optional(&mut *tx)
    .await?;
    let current = service::lock_row(&mut tx, row.id)
        .await?
        .ok_or_else(unsuitable)?;
    if valid.is_none() || !service::same_committed_files(&current, &snapshot) {
        return Err(unsuitable());
    }
    crate::modules::safety::check_checkpoint_in(&mut *tx, row.id).await?;
    let key = CheckpointId::from_uuid(row.id).to_string();
    let subject = json!({"kind":"consolidate","checkpoint_id":key});
    let existing: Option<JobRow> = sqlx::query_as(
        "SELECT * FROM jobs WHERE org_id=$1 AND project_id=$2 AND kind='CONVERT'
         AND subject_ref=$3 AND state NOT IN ('FAILED','CANCELLED','REJECTED')
         ORDER BY created_at DESC LIMIT 1",
    )
    .bind(org)
    .bind(project)
    .bind(&subject)
    .fetch_optional(&mut *tx)
    .await?;
    if let Some(job) = existing {
        return Ok((StatusCode::ACCEPTED, Json(job.view())).into_response());
    }
    let files = files
        .into_iter()
        .filter(|f| {
            f.path == "shards.json"
                || f.path == "model.safetensors.index.json"
                || (f.path.starts_with("model-") && f.path.ends_with(".safetensors"))
                || model_metadata(&f.path)
        })
        .map(|f| InputFile {
            local_path: format!("checkpoint/{}", f.path),
            name: "checkpoint".into(),
            size: f.size_bytes as u64,
            key: f.object_key,
            sha256: service::hex(&f.sha256),
        })
        .collect();
    let job = builtin::submit(
        &mut tx,
        BuiltinJob {
            org_id: org,
            project_id: project,
            kind: "CONVERT".into(),
            task: "consolidate".into(),
            inputs: json!({}),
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
        state,
        ctx,
        (org, project),
        "checkpoints.consolidate",
        key,
    )
    .await?;
    tx.commit().await?;
    Ok((StatusCode::ACCEPTED, Json(job.view())).into_response())
}

pub(crate) fn model_metadata(name: &str) -> bool {
    matches!(
        name,
        "config.json"
            | "generation_config.json"
            | "tokenizer.json"
            | "tokenizer_config.json"
            | "special_tokens_map.json"
            | "tokenizer.model"
            | "vocab.json"
            | "merges.txt"
            | "chat_template.jinja"
    )
}

// The builtin sink already verifies uploaded hashes and the current attempt.
fn model_files(manifest: &serde_json::Value) -> bool {
    let Some(files) = manifest["files"].as_array() else {
        return false;
    };
    let mut names = std::collections::BTreeSet::new();
    for file in files {
        let Some(name) = file["path"].as_str().and_then(|p| p.strip_prefix("model/")) else {
            return false;
        };
        let bytes = file["size"].as_u64().unwrap_or_default();
        if !names.insert(name) {
            return false;
        }
        if name == "model.safetensors" {
            if bytes <= 8 || file["role"] != "weights" {
                return false;
            }
        } else if !model_metadata(name)
            || file["role"] != "config"
            || (name == "config.json" && bytes == 0)
        {
            return false;
        }
    }
    manifest["kind"] == "model"
        && names.contains("model.safetensors")
        && names.contains("config.json")
}

/// Require a weights-only Transformers artifact before completing a consolidation.
pub struct ConvertedModel(
    pub crate::db::Db,
    pub std::sync::Arc<crate::modules::artifacts::ArtifactStore>,
);

async fn verified_model(
    store: &mrl_storage::Store,
    manifest: &serde_json::Value,
) -> Result<bool, SeamError> {
    if !model_files(manifest) {
        return Ok(false);
    }
    for f in manifest["files"].as_array().into_iter().flatten() {
        let tensor = f["path"] == "model/model.safetensors";
        if !tensor && f["path"] != "model/config.json" {
            continue;
        }
        let Some(hash) = f["sha256"].as_str() else {
            return Ok(false);
        };
        let Ok(key) = store.keys().blob(hash) else {
            return Ok(false);
        };
        let name = if tensor {
            "model.safetensors"
        } else {
            "config.json"
        };
        let doc = service::read_doc(
            store,
            &key,
            f["size"].as_u64().unwrap_or_default(),
            name,
            tensor,
        )
        .await
        .map_err(|e| SeamError::new("consolidate", e.to_string()))?;
        if tensor {
            if !doc.as_object().is_some_and(service::has_base_weights) {
                return Ok(false);
            }
        } else if !doc["model_type"].as_str().is_some_and(|s| {
            !s.is_empty()
                && s.bytes()
                    .all(|c| c.is_ascii_alphanumeric() || b"_-.".contains(&c))
        }) || !doc["vocab_size"].as_u64().is_some_and(|n| n > 0)
            || !["hidden_size", "n_embd", "d_model"]
                .iter()
                .any(|k| doc[*k].as_u64().is_some_and(|n| n > 0))
        {
            return Ok(false);
        }
    }
    Ok(true)
}

#[async_trait::async_trait]
impl CompletionVerifier for ConvertedModel {
    fn name(&self) -> &'static str {
        "consolidated_model"
    }

    async fn verify(&self, job: &JobRow) -> Result<Verification, SeamError> {
        if job.kind != "CONVERT"
            || job
                .subject_ref
                .as_ref()
                .is_none_or(|s| s["kind"] != "consolidate")
        {
            return Ok(Verification::Abstain);
        }
        let output = builtin::outputs(&self.0, job.org_id, job.id)
            .await
            .map_err(|e| SeamError::new("consolidate", e.to_string()))?;
        let valid = if let Some(o) = output {
            let store = self
                .1
                .org_store(&service::storage_org(job.org_id))
                .await
                .map_err(|e| SeamError::new("consolidate", e.to_string()))?;
            verified_model(&store, &o.manifest).await?
        } else {
            false
        };
        Ok(if valid {
            Verification::Verified
        } else {
            Verification::Failed(Rejection::failure(
                FailureCode::class_only(FailureClass::VerificationFailed),
                "The conversion did not return a complete model folder. Check the checkpoint and retry.",
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn arbitrary_hashed_bytes_are_not_a_converted_model() {
        let root = tempfile::tempdir().unwrap();
        let store = mrl_storage::Backend::connect(&mrl_storage::BackendConfig::Local {
            root: root.path().into(),
        })
        .unwrap()
        .org("local")
        .unwrap();
        let header = br#"{"model.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let weights = [&(header.len() as u64).to_le_bytes()[..], header, &[0; 4]].concat();
        let config = br#"{"model_type":"llama","vocab_size":4,"hidden_size":2}"#;
        for (tensor, model, valid) in [
            (b"123456789".as_slice(), config.as_slice(), false),
            (weights.as_slice(), b"x".as_slice(), false),
            (weights.as_slice(), config.as_slice(), true),
        ] {
            let mut files = vec![];
            for (path, role, bytes) in [
                ("model.safetensors", "weights", tensor),
                ("config.json", "config", model),
            ] {
                let sha = mrl_storage::sha256_hex(bytes);
                store
                    .put(&store.keys().blob(&sha).unwrap(), bytes.to_vec().into())
                    .await
                    .unwrap();
                files.push(json!({"path":format!("model/{path}"),"size":bytes.len(),"role":role,"sha256":sha}));
            }
            assert_eq!(
                verified_model(&store, &json!({"kind":"model","files":files}))
                    .await
                    .unwrap(),
                valid
            );
        }
    }

    #[test]
    fn conversion_requires_weights_and_configuration_and_excludes_training_state() {
        let mut manifest = json!({"kind":"model","files":[
            {"path":"model/model.safetensors","size":4096,"role":"weights"},
            {"path":"model/config.json","size":128,"role":"config"}]});
        assert!(model_files(&manifest));
        manifest["files"][0]["size"] = json!(0);
        assert!(!model_files(&manifest));
        manifest["files"][0]["size"] = json!(4096);
        manifest["files"][1]["path"] = json!("model/optimizer.pt");
        assert!(!model_files(&manifest));
        manifest["files"][1]["path"] = json!("model/config.json");
        manifest["files"]
            .as_array_mut()
            .unwrap()
            .push(json!({"path":"model/../key","size":1,"role":"config"}));
        assert!(!model_files(&manifest));
    }
}
