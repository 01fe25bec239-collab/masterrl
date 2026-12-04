use super::{registry::DETECTORS, SafetyAction};
use crate::app::AppState;
use crate::db::Db;
use crate::modules::jobs::{scope, JobsError};
use crate::seams::{RequestContext, Resource};
use axum::extract::{Path, State};
use axum::routing::get;
use axum::{Extension, Json, Router};
use mrl_domain::ids::RunId;
use serde::Serialize;
use utoipa::{OpenApi, ToSchema};
use uuid::Uuid;

#[derive(Serialize, ToSchema)]
struct SafetyDetectorSchema {
    id: &'static str,
    title: &'static str,
    inputs: &'static [&'static str],
}

#[derive(Serialize, ToSchema)]
struct SafetyMonitorSchema {
    actions: [SafetyAction; 3],
    detectors: Vec<SafetyDetectorSchema>,
}

#[utoipa::path(get, path = "/safety/monitor-schema", operation_id = "get_safety_monitor_schema",
    responses((status = 200, body = SafetyMonitorSchema), (status = 403), (status = 404)))]
async fn schema(
    State(state): State<AppState>,
    ctx: RequestContext,
) -> Result<Json<SafetyMonitorSchema>, JobsError> {
    scope::authorize(
        &state,
        &ctx,
        "runs.read",
        &Resource {
            kind: "org".into(),
            id: ctx.org.clone(),
            org: ctx.org.clone(),
            project: None,
        },
    )
    .await?;
    Ok(Json(SafetyMonitorSchema {
        actions: [
            SafetyAction::Default,
            SafetyAction::Alert,
            SafetyAction::Pause,
        ],
        detectors: DETECTORS
            .iter()
            .map(|d| SafetyDetectorSchema {
                id: d.id,
                title: d.title,
                inputs: d.inputs,
            })
            .collect(),
    }))
}

#[derive(Clone, Copy, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
enum SafetyMonitorStatus {
    Unavailable,
    Watching,
    Warning,
    Critical,
}

#[derive(Serialize, ToSchema)]
struct SafetyRunMonitor {
    id: &'static str,
    title: &'static str,
    status: SafetyMonitorStatus,
}

#[utoipa::path(get, path = "/runs/{run}/safety", operation_id = "list_run_safety_monitors",
    params(("run" = String, Path, description = "Run id")),
    responses((status = 200, body = [SafetyRunMonitor]), (status = 403), (status = 404)))]
async fn monitors(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    ctx: RequestContext,
    Path(run): Path<String>,
) -> Result<Json<Vec<SafetyRunMonitor>>, JobsError> {
    let id = scope::parse_id::<RunId>(&run, "run")?.as_uuid();
    let org = scope::tenant(&ctx)?;
    let project: Option<Uuid> =
        sqlx::query_scalar("SELECT project_id FROM runs WHERE id = $1 AND org_id = $2")
            .bind(id)
            .bind(org)
            .fetch_optional(db.pool())
            .await?;
    let project = project.ok_or_else(|| JobsError::not_found("run"))?;
    scope::authorize(
        &state,
        &ctx,
        "metrics_logs.read",
        &scope::resource("run", Some(run), org, project),
    )
    .await?;
    let rows: Vec<(String, i16)> = sqlx::query_as(
        "SELECT m.detector, m.severity FROM safety_monitors m JOIN runs r ON r.id = m.run_id
             WHERE r.id = $1 AND r.org_id = $2 AND r.project_id = $3",
    )
    .bind(id)
    .bind(org)
    .bind(project)
    .fetch_all(db.pool())
    .await?;
    Ok(Json(
        DETECTORS
            .iter()
            .map(|d| {
                let status = match rows.iter().find(|(id, _)| id == d.id).map(|(_, s)| s) {
                    None => SafetyMonitorStatus::Unavailable,
                    Some(0) => SafetyMonitorStatus::Watching,
                    Some(1) => SafetyMonitorStatus::Warning,
                    Some(_) => SafetyMonitorStatus::Critical,
                };
                SafetyRunMonitor {
                    id: d.id,
                    title: d.title,
                    status,
                }
            })
            .collect(),
    ))
}

pub(super) fn routes(db: Db) -> Router<AppState> {
    Router::new()
        .route("/safety/monitor-schema", get(schema))
        .route("/runs/{run}/safety", get(monitors))
        .route_layer(axum::middleware::from_fn(
            crate::modules::jobs::error::render,
        ))
        .layer(Extension(db))
}

#[derive(OpenApi)]
#[openapi(
    paths(schema, monitors),
    components(schemas(
        SafetyMonitorSchema,
        SafetyDetectorSchema,
        SafetyAction,
        SafetyRunMonitor,
        SafetyMonitorStatus
    ))
)]
struct Doc;

pub(super) fn doc() -> utoipa::openapi::OpenApi {
    Doc::openapi()
}
