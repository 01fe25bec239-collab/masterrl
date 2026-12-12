//! Durable user requests to pause a run or save its current progress.

use crate::app::{AppState, ServerModule};
use crate::db::{Db, DbError, Tx};
use crate::error::{ApiError, ErrorCode};
use crate::modules::jobs::{error::codes, scope, JobChange, JobRow, JobTransitions, JobsError};
use crate::modules::nodes::{
    commands::{CommandKind, CommandSender, NewCommand},
    NodesModule,
};
use crate::seams::{RequestContext, SeamError};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Json, Router};
use mrl_domain::ids::{AttemptId, CheckpointId, JobId, NodeId, RunId};
use mrl_domain::state::{JobEvent, Owner};
use mrl_proto::agent::v1::{command::Kind, CheckpointAttempt};
use mrl_proto::common::v1::AttemptRef;
use serde::{Deserialize, Serialize};
use sqlx::types::Json as DbJson;
use std::time::Duration;
use time::OffsetDateTime;
use utoipa::OpenApi;
use uuid::Uuid;

use super::api::{find_run, RunRow};

/// A pause request was recorded for the scheduler.
#[derive(Serialize, utoipa::ToSchema)]
#[serde(tag = "outcome", rename_all = "snake_case")]
enum RunPauseResponse {
    Pausing,
}

/// A checkpoint requested by the caller was committed.
#[derive(Serialize, utoipa::ToSchema)]
#[serde(tag = "outcome", rename_all = "snake_case")]
enum RunCheckpointResponse {
    Committed {
        /// The verified checkpoint's ID.
        checkpoint_id: String,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
enum RunControlAnswer {
    Pausing,
    Committed { checkpoint_id: String },
    Refused { message: String },
}

impl IntoResponse for RunControlAnswer {
    fn into_response(self) -> Response {
        match self {
            Self::Pausing => Json(RunPauseResponse::Pausing).into_response(),
            Self::Committed { checkpoint_id } => {
                Json(RunCheckpointResponse::Committed { checkpoint_id }).into_response()
            }
            Self::Refused { message } => JobsError::illegal(message).into_response(),
        }
    }
}

#[utoipa::path(post, path = "/runs/{run}:pause", operation_id = "pause_run", tag = "runs",
    params(("run" = String, Path), ("Idempotency-Key" = String, Header)),
    responses((status = 200, description = "Pause requested.", body = RunPauseResponse),
              (status = 400, description = "The key or request body is invalid.", body = crate::error::Problem),
              (status = 403, description = "You cannot control this run.", body = crate::error::Problem),
              (status = 404, description = "No such run, or hidden from you.", body = crate::error::Problem),
              (status = 409, description = "This run cannot pause.", body = crate::error::Problem)))]
async fn pause(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    run: &str,
    headers: &HeaderMap,
    body: &[u8],
) -> Result<RunControlAnswer, JobsError> {
    act(state, db, ctx, run, "pause", headers, body).await
}

#[utoipa::path(post, path = "/runs/{run}:checkpoint", operation_id = "checkpoint_run", tag = "runs",
    params(("run" = String, Path), ("Idempotency-Key" = String, Header)),
    responses((status = 200, description = "Checkpoint saved.", body = RunCheckpointResponse),
              (status = 400, description = "The key or request body is invalid.", body = crate::error::Problem),
              (status = 403, description = "You cannot control this run.", body = crate::error::Problem),
              (status = 404, description = "No such run, or hidden from you.", body = crate::error::Problem),
              (status = 409, description = "The run could not save a checkpoint.", body = crate::error::Problem)))]
async fn checkpoint(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    run: &str,
    headers: &HeaderMap,
    body: &[u8],
) -> Result<RunControlAnswer, JobsError> {
    act(state, db, ctx, run, "checkpoint", headers, body).await
}

/// OpenAPI for actions dispatched by the runs module.
pub struct ControlModule;

#[derive(OpenApi)]
#[openapi(
    paths(pause, checkpoint),
    components(schemas(RunPauseResponse, RunCheckpointResponse))
)]
struct Doc;

impl ServerModule for ControlModule {
    fn name(&self) -> &'static str {
        "run-control"
    }

    fn handler_idempotency_paths(&self) -> &'static [&'static str] {
        &["/runs/{run}:pause", "/runs/{run}:checkpoint"]
    }

    fn routes(&self) -> Router<AppState> {
        Router::new()
    }

    fn openapi(&self) -> utoipa::openapi::OpenApi {
        Doc::openapi()
    }
}

/// Dispatches the two run actions, or returns None for other actions.
pub async fn action(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    segment: &str,
    headers: &HeaderMap,
    body: &[u8],
) -> Option<Result<Response, JobsError>> {
    let (run, verb) = segment.rsplit_once(':')?;
    let result = match verb {
        "pause" => pause(state, db, ctx, run, headers, body).await,
        "checkpoint" => checkpoint(state, db, ctx, run, headers, body).await,
        _ => return None,
    };
    Some(result.map(IntoResponse::into_response))
}

#[derive(sqlx::FromRow)]
struct Receipt {
    answer: Option<DbJson<RunControlAnswer>>,
    command_id: Option<Uuid>,
    request_id: Option<String>,
    attempt_id: Option<Uuid>,
    epoch: Option<i64>,
    started_at: OffsetDateTime,
    deadline: OffsetDateTime,
}

async fn act(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    run: &str,
    verb: &str,
    headers: &HeaderMap,
    body: &[u8],
) -> Result<RunControlAnswer, JobsError> {
    let id: RunId = scope::parse_id(run, "run")?;
    let row = find_run(db, id.as_uuid())
        .await?
        .ok_or_else(|| JobsError::not_found("run"))?;
    let resource = scope::resource("run", Some(id.to_string()), row.org_id, row.project_id);
    scope::authorize(state, ctx, "runs.read", &resource).await?;
    scope::authorize_cancel(state, ctx, &resource, &row.created_by).await?;
    if !body.is_empty() {
        return Err(ApiError::new(
            ErrorCode::BadBody,
            "This action does not take any settings.",
        )
        .into());
    }
    let key = headers
        .get("idempotency-key")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.trim().is_empty() && s.len() <= 200)
        .ok_or_else(|| {
            JobsError::domain(
                codes::SUBMIT_KEY_MISSING,
                StatusCode::BAD_REQUEST,
                "Send an Idempotency-Key between 1 and 200 characters.",
            )
        })?;
    let gateway = NodesModule::from_config(db.clone(), &state.config).gateway();
    let commands = CommandSender::new(&gateway, &[CommandKind::CheckpointAttempt]);
    let actor = &ctx.principal.id;
    // Capability checks use the pool. Do not hold a connection or job lock across them.
    let capability = if verb == "pause" && row.state == "RUNNING" {
        let observed: JobRow = sqlx::query_as("SELECT * FROM jobs WHERE id = $1 AND org_id = $2")
            .bind(row.job_id)
            .bind(row.org_id)
            .fetch_one(db.pool())
            .await?;
        let pipeline = crate::modules::scheduler::registry::pipeline(
            db,
            &state.config,
            state.seams.audit.clone(),
        );
        let allowed = pipeline
            .can_pause(&observed)
            .await
            .map_err(|e| SeamError::new("pause", e.to_string()))?;
        Some((observed.state_version, allowed))
    } else {
        None
    };
    let mut tx = db.begin().await?;
    let job = JobTransitions::lock(&mut tx, row.org_id, row.job_id)
        .await?
        .ok_or_else(|| JobsError::not_found("run"))?;
    let saved: Option<Receipt> = sqlx::query_as(
        "SELECT answer, command_id, request_id, attempt_id, epoch, started_at, deadline
           FROM run_control_requests WHERE run_id = $1 AND principal_id = $2 AND action = $3 AND key = $4",
    )
    .bind(row.id).bind(actor).bind(verb).bind(key).fetch_optional(&mut *tx).await?;
    let receipt = if let Some(saved) = saved {
        saved
    } else {
        let mut sent = None;
        let answer = if job.state.as_str() != "RUNNING" {
            Some(refused(
                "Wait until the run is learning before you use this action.",
            ))
        } else if verb == "pause" {
            let (version, allowed) = capability.ok_or_else(|| JobsError::changed("run"))?;
            if version != job.state_version {
                return Err(JobsError::changed("run"));
            }
            if allowed {
                JobTransitions::apply(
                    &mut tx,
                    &job,
                    JobEvent::RequestPause,
                    Owner::Jobs,
                    JobChange::default(),
                )
                .await?;
                Some(RunControlAnswer::Pausing)
            } else {
                Some(refused(
                    "This training engine cannot pause. You can save a checkpoint or stop the run.",
                ))
            }
        } else {
            sent = send_checkpoint(state, &commands, &mut tx, &job).await?;
            sent.is_none()
                .then(|| refused("This run has no active worker that can save its progress."))
        };
        if !matches!(answer, Some(RunControlAnswer::Refused { .. })) {
            let action = if verb == "pause" {
                "runs.pause"
            } else {
                "runs.checkpoint"
            };
            scope::audit(
                &mut tx,
                state,
                ctx,
                (row.org_id, row.project_id),
                action,
                id.to_string(),
            )
            .await?;
        }
        sqlx::query_as::<_, Receipt>(
            "INSERT INTO run_control_requests
                 (run_id, principal_id, action, key, answer, command_id, request_id, attempt_id, epoch, deadline)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, now() + make_interval(secs => $10))
             RETURNING answer, command_id, request_id, attempt_id, epoch, started_at, deadline",
        )
        .bind(row.id).bind(actor).bind(verb).bind(key).bind(answer.map(DbJson))
        .bind(sent.as_ref().map(|s| s.0)).bind(sent.as_ref().map(|s| &s.1))
        .bind(sent.as_ref().map(|s| s.2)).bind(sent.as_ref().map(|s| s.3))
        .bind(state.config.checkpoints.emergency_deadline_seconds as f64)
        .fetch_one(&mut *tx).await?
    };
    tx.commit().await.map_err(DbError::from)?;
    if let Some(answer) = receipt.answer {
        return checked_answer(db, &row, answer.0).await;
    }
    let answer = wait(db, &commands, &row, &receipt).await?;
    // Concurrent waiters all return the same final answer, even across the deadline.
    let answer: DbJson<RunControlAnswer> = sqlx::query_scalar(
        "UPDATE run_control_requests SET answer = COALESCE(answer, $5)
         WHERE run_id = $1 AND principal_id = $2 AND action = $3 AND key = $4 RETURNING answer",
    )
    .bind(row.id)
    .bind(actor)
    .bind(verb)
    .bind(key)
    .bind(DbJson(answer))
    .fetch_one(db.pool())
    .await?;
    checked_answer(db, &row, answer.0).await
}

async fn checked_answer(
    db: &Db,
    run: &RunRow,
    answer: RunControlAnswer,
) -> Result<RunControlAnswer, JobsError> {
    if let RunControlAnswer::Committed { checkpoint_id } = &answer {
        let checkpoint: CheckpointId = scope::parse_id(checkpoint_id, "checkpoint")?;
        let present: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM checkpoints
              WHERE id = $1 AND run_id = $2 AND state = 'COMMITTED')",
        )
        .bind(checkpoint.as_uuid())
        .bind(run.id)
        .fetch_one(db.pool())
        .await?;
        if !present {
            return Ok(refused(
                "The saved checkpoint was removed. Save the current progress again.",
            ));
        }
    }
    Ok(answer)
}

fn refused(message: impl Into<String>) -> RunControlAnswer {
    RunControlAnswer::Refused {
        message: message.into(),
    }
}

// P23's emergency call combines sending and waiting. Keep the command write inside
// the action transaction so a crash between the send and response cannot send it twice.
async fn send_checkpoint(
    state: &AppState,
    commands: &CommandSender,
    tx: &mut Tx,
    job: &JobRow,
) -> Result<Option<(Uuid, String, Uuid, i64)>, JobsError> {
    let target: Option<(Uuid, i64, Uuid)> = sqlx::query_as(
        "SELECT a.id, a.epoch, c.node_id FROM job_attempts a JOIN agent_commands c
           ON c.attempt_id = a.id AND c.epoch = a.epoch AND c.kind = 'LaunchAttempt'
              AND c.state IN ('SENT', 'RECEIVED', 'COMPLETED')
         WHERE a.id = $1 AND a.epoch = $2 AND a.state = 'RUNNING'
           AND trainer_writer(a.id, c.node_id)
         ORDER BY c.created_at DESC, c.id DESC LIMIT 1",
    )
    .bind(job.current_attempt_id)
    .bind(job.epoch)
    .fetch_optional(&mut **tx)
    .await?;
    let Some((attempt, epoch, node)) = target else {
        return Ok(None);
    };
    let request = Uuid::now_v7().simple().to_string();
    let deadline_s = state.config.checkpoints.emergency_deadline_seconds as u32;
    let cmd = CheckpointAttempt {
        attempt: Some(AttemptRef {
            job_id: JobId::from_uuid(job.id).to_string(),
            attempt_id: AttemptId::from_uuid(attempt).to_string(),
            fencing_epoch: epoch as u64,
        }),
        request_id: request.clone(),
        deadline_s,
        reason: "user_request".into(),
    };
    let sent = commands
        .send_in(
            tx,
            NodeId::from_uuid(node),
            NewCommand::new(Kind::CheckpointAttempt(cmd))
                .attempt(AttemptId::from_uuid(attempt), epoch as u64)
                .deadline(Duration::from_secs(u64::from(deadline_s))),
        )
        .await
        .map_err(|e| SeamError::new("checkpoint command", e.to_string()))?;
    Ok(Some((sent.id, request, attempt, epoch)))
}

async fn wait(
    db: &Db,
    commands: &CommandSender,
    run: &RunRow,
    receipt: &Receipt,
) -> Result<RunControlAnswer, JobsError> {
    let command = receipt.command_id.ok_or_else(|| {
        ApiError::new(
            ErrorCode::Internal,
            "The checkpoint request has no command.",
        )
    })?;
    loop {
        let done: Option<Uuid> = sqlx::query_scalar(
            "SELECT id FROM checkpoints WHERE job_id = $1 AND state = 'COMMITTED' AND committed_at IS NOT NULL
               AND attempt_id = $2 AND attempt_epoch = $3 AND committed_at <= $6
               AND ($4 = ANY(request_ids) OR (request_ids = '{}' AND created_at >= $5))
             ORDER BY ($4 = ANY(request_ids)) DESC, global_step DESC, id LIMIT 1",
        )
        .bind(run.job_id)
        .bind(receipt.attempt_id)
        .bind(receipt.epoch)
        .bind(&receipt.request_id)
        .bind(receipt.started_at)
        .bind(receipt.deadline)
        .fetch_optional(db.pool())
        .await?;
        if let Some(id) = done {
            return Ok(RunControlAnswer::Committed {
                checkpoint_id: CheckpointId::from_uuid(id).to_string(),
            });
        }
        let status = commands
            .status(command)
            .await
            .map_err(|e| SeamError::new("checkpoint status", e.to_string()))?;
        if status.is_some_and(|s| {
            matches!(s.state.as_str(), "FAILED" | "SUPERSEDED" | "EXPIRED")
                || s.result.is_some_and(|r| r["accepted"] == false)
        }) {
            return Ok(refused(
                "The worker could not save its progress. Check the logs and try again.",
            ));
        }
        if OffsetDateTime::now_utc() >= receipt.deadline {
            return Ok(refused(
                "Saving timed out. Check that the machine is connected and try again.",
            ));
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}
