//! Task runtime preparation and Python checks over the machine's agent connection.

use super::remote;
use crate::app::AppState;
use crate::db::{Db, DbError};
use crate::error::{ApiError, ErrorCode};
use crate::modules::jobs::JobsError;
use crate::modules::machines::{audit, authorize_node, codes, node_id, Machines};
use crate::modules::nodes::commands::{CommandKind, CommandSender, NewCommand};
use crate::seams::RequestContext;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::{Extension, Json};
use mrl_domain::ids::NodeId;
use mrl_proto::agent::v1::{command::Kind, EnvironmentProbe, Probe};
use mrl_proto::ENVIRONMENT_PROBE_PREFIX;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use std::time::Duration;
use utoipa::ToSchema;
use uuid::Uuid;

const DELIVERY: Duration = Duration::from_secs(30);
const RUN: Duration = Duration::from_secs(91 * 60);

#[derive(Debug, Clone, Copy, Deserialize, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum EnvironmentOperation {
    List,
    Prepare,
    Check,
}

impl EnvironmentOperation {
    fn name(self) -> &'static str {
        match self {
            Self::List => "list",
            Self::Prepare => "prepare",
            Self::Check => "check",
        }
    }
}

#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct EnvironmentAction {
    operation: EnvironmentOperation,
    /// Task name from a locally configured profile. Omit it to list profiles.
    task: Option<String>,
}

#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct EnvironmentProfile {
    task: String,
    can_check_python: bool,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum EnvironmentPhase {
    Queued,
    Checking,
    Installing,
    Verifying,
    Ready,
    Failed,
}

impl EnvironmentPhase {
    fn order(self) -> i16 {
        match self {
            Self::Queued => 0,
            Self::Checking => 1,
            Self::Installing => 2,
            Self::Verifying => 3,
            Self::Ready | Self::Failed => 4,
        }
    }
}

#[derive(Debug, Deserialize, Serialize, ToSchema)]
pub struct EnvironmentUpdate {
    phase: EnvironmentPhase,
    detail: Option<String>,
    profiles: Option<Vec<EnvironmentProfile>>,
}

#[derive(Serialize, ToSchema)]
pub struct EnvironmentRequest {
    operation: EnvironmentOperation,
    task: String,
    update: EnvironmentUpdate,
}

fn valid_task(task: &str) -> bool {
    !task.is_empty()
        && task.len() <= 80
        && task.as_bytes()[0].is_ascii_alphanumeric()
        && task
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b".-_".contains(&c))
}

fn failed(detail: &str) -> EnvironmentUpdate {
    EnvironmentUpdate {
        phase: EnvironmentPhase::Failed,
        detail: Some(detail.into()),
        profiles: None,
    }
}

fn request_error(detail: &str) -> JobsError {
    JobsError::domain(
        codes::ENVIRONMENT_REQUEST,
        StatusCode::UNPROCESSABLE_ENTITY,
        detail,
    )
}

#[utoipa::path(get, path = "/machines/{node}/doctor/environment", tag = "machines", operation_id = "machines_get_environment",
    params(("node" = String, Path, description = "Machine id.")),
    responses((status = 200, body = Vec<EnvironmentRequest>)))]
pub async fn status(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Path(node): Path<String>,
) -> Result<Json<Vec<EnvironmentRequest>>, JobsError> {
    let node = node_id(&node)?;
    authorize_node(&state, &m.db, &ctx, "compute.read", node).await?;
    let rows: Vec<(
        String,
        String,
        Option<sqlx::types::Json<EnvironmentUpdate>>,
        bool,
    )> = sqlx::query_as(
        "SELECT r.operation, r.task, r.result,
                    (r.expires_at <= now()
                      OR COALESCE(c.state IN ('FAILED', 'EXPIRED', 'SUPERSEDED'), true))
             FROM machine_environment_requests r LEFT JOIN agent_commands c ON c.id = r.command_id
             WHERE r.node_id = $1",
    )
    .bind(node)
    .fetch_all(m.db.pool())
    .await
    .map_err(super::api::unavailable)?;
    Ok(Json(
        rows.into_iter()
            .map(|(operation, task, result, expired)| {
                let operation = match operation.as_str() {
                    "list" => EnvironmentOperation::List,
                    "prepare" => EnvironmentOperation::Prepare,
                    _ => EnvironmentOperation::Check,
                };
                let update = match result {
                    Some(sqlx::types::Json(update)) if !expired || update.phase.order() == 4 => {
                        update
                    }
                    _ if expired => failed("The agent did not finish. Reconnect it and try again."),
                    _ => EnvironmentUpdate {
                        phase: EnvironmentPhase::Queued,
                        detail: None,
                        profiles: None,
                    },
                };
                EnvironmentRequest {
                    operation,
                    task,
                    update,
                }
            })
            .collect(),
    ))
}

#[utoipa::path(post, path = "/machines/{node}/doctor/environment", tag = "machines", operation_id = "machines_start_environment",
    params(("node" = String, Path, description = "Machine id.")),
    request_body = EnvironmentAction,
    responses((status = 202, description = "The agent action was queued."),
        (status = 422, body = crate::error::Problem)))]
pub async fn start(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Path(node): Path<String>,
    Json(body): Json<EnvironmentAction>,
) -> Result<StatusCode, JobsError> {
    let node = node_id(&node)?;
    authorize_node(&state, &m.db, &ctx, "compute.manage", node).await?;
    let task = match (body.operation, body.task) {
        (EnvironmentOperation::List, None) => String::new(),
        (EnvironmentOperation::Prepare | EnvironmentOperation::Check, Some(task))
            if valid_task(&task) =>
        {
            task
        }
        _ => {
            return Err(
                ApiError::new(ErrorCode::Validation, "Choose one of the machine's tasks.").into(),
            )
        }
    };
    if !remote::connected(&m.db, node)
        .await
        .map_err(super::api::unavailable)?
    {
        return Err(request_error(
            "Reconnect the agent before preparing a task environment.",
        ));
    }
    let mut tx = m.db.begin().await?;
    // Serialize operations with each other. On a repeated click keep the in-flight request.
    sqlx::query("SELECT id FROM compute_nodes WHERE id = $1 FOR UPDATE")
        .bind(node)
        .execute(&mut *tx)
        .await
        .map_err(super::api::unavailable)?;
    let running: Option<(String, String)> = sqlx::query_as(
        "SELECT r.operation, r.task FROM machine_environment_requests r
         JOIN agent_commands c ON c.id = r.command_id
         WHERE r.node_id = $1 AND r.progress < 4 AND r.expires_at > now()
           AND c.state NOT IN ('FAILED', 'EXPIRED', 'SUPERSEDED')",
    )
    .bind(node)
    .fetch_optional(&mut *tx)
    .await
    .map_err(super::api::unavailable)?;
    if let Some((operation, current)) = running {
        if operation == body.operation.name() && current == task {
            return Ok(StatusCode::ACCEPTED);
        }
        return Err(request_error(
            "Wait for the current environment check or download to finish.",
        ));
    }

    let id = Uuid::now_v7();
    let probe = Kind::Probe(Probe {
        request_id: format!("{ENVIRONMENT_PROBE_PREFIX}{id}"),
        environment: Some(EnvironmentProbe {
            task: task.clone(),
            check_python: matches!(body.operation, EnvironmentOperation::Check),
        }),
        ..Default::default()
    });
    let sent = CommandSender::new(&m.gateway, &[CommandKind::Probe])
        .send_in(
            &mut tx,
            NodeId::from_uuid(node),
            NewCommand::new(probe).deadline(DELIVERY),
        )
        .await
        .map_err(|_| request_error("The agent did not accept the environment request."))?;
    let timeout = if matches!(body.operation, EnvironmentOperation::Prepare) {
        RUN
    } else {
        Duration::from_secs(90)
    };
    sqlx::query(
        "INSERT INTO machine_environment_requests (node_id, operation, task, request_id, command_id, expires_at)
         VALUES ($1, $2, $3, $4, $5, now() + make_interval(secs => $6))
         ON CONFLICT (node_id, operation) DO UPDATE
         SET task = excluded.task, request_id = excluded.request_id, command_id = excluded.command_id,
             expires_at = excluded.expires_at, progress = 0, result = NULL",
    )
    .bind(node)
    .bind(body.operation.name())
    .bind(task)
    .bind(id)
    .bind(sent.id)
    .bind(timeout.as_secs_f64())
    .execute(&mut *tx)
    .await
    .map_err(super::api::unavailable)?;
    audit(
        &mut tx,
        &state,
        &ctx,
        "machines.doctor_environment",
        &NodeId::from_uuid(node).to_string(),
    )
    .await?;
    tx.commit().await.map_err(DbError::from)?;
    Ok(StatusCode::ACCEPTED)
}

pub(super) async fn update(
    db: &Db,
    node: Uuid,
    id: Uuid,
    value: Option<&str>,
) -> Result<(), DbError> {
    let result = value
        .filter(|body| body.len() <= 12_000)
        .and_then(|body| serde_json::from_str::<EnvironmentUpdate>(body).ok())
        .filter(|update| {
            update.phase.order() > 0
                && update
                    .detail
                    .as_ref()
                    .is_none_or(|detail| detail.len() <= 250)
                && update.profiles.as_ref().is_none_or(|items| {
                    items.len() <= 64 && items.iter().all(|item| valid_task(&item.task))
                })
        })
        .unwrap_or_else(|| {
            failed("Update the agent to prepare task environments from the Doctor.")
        });
    sqlx::query(
        "UPDATE machine_environment_requests SET progress = $3, result = $4
         WHERE node_id = $1 AND request_id = $2 AND progress < $3 AND expires_at > now()",
    )
    .bind(node)
    .bind(id)
    .bind(result.phase.order())
    .bind(sqlx::types::Json(&result))
    .execute(db.pool())
    .await?;
    Ok(())
}
