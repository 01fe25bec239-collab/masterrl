//! The checkpoint action is dispatched by the existing checkpoint router.
use crate::app::{AppState, ServerModule};
use crate::modules::artifacts::InputFile;
use crate::modules::builtin::{self, BuiltinJob};
use crate::modules::checkpoints::service::{self, CheckpointRow, CheckpointService};
use crate::modules::jobs::{scope, Job, JobRow, JobsError};
use crate::seams::RequestContext;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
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
                || matches!(
                    f.path.as_str(),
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
