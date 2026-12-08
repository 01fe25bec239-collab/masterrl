use super::{registry::DETECTORS, SafetyAction};
use crate::app::AppState;
use crate::db::Db;
use crate::error::{ApiError, ErrorCode};
use crate::http::pagination::{Page, PageQuery};
use crate::modules::jobs::{scope, JobsError};
use crate::seams::{RequestContext, Resource};
use axum::extract::{Path, Query, State};
use axum::routing::get;
use axum::{Extension, Json, Router};
use serde::Serialize;
use serde_json::Value;
use time::OffsetDateTime;
use utoipa::{OpenApi, ToSchema};
use uuid::Uuid;

#[derive(Serialize, ToSchema)]
struct SafetyDetectorSchema {
    id: &'static str,
    title: &'static str,
    inputs: &'static [&'static str],
    condition: &'static str,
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
                condition: d.condition,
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
    let (id, org, project) = visible_run(&state, &db, &ctx, &run).await?;
    let rows: Vec<(String, i16)> = sqlx::query_as(
        "SELECT m.detector, m.severity FROM safety_monitors m
             JOIN runs r ON r.id = m.run_id
             JOIN jobs j ON j.run_id = r.id AND j.org_id = r.org_id AND j.current_attempt_id = m.attempt_id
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

async fn visible_run(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    run: &str,
) -> Result<(Uuid, Uuid, Uuid), JobsError> {
    let row = crate::modules::telemetry::read_run(state, db, ctx, run, "metrics_logs.read").await?;
    Ok((row.id, row.org_id, row.project_id))
}

#[derive(Serialize, ToSchema)]
struct SafetyActionEvent {
    id: String,
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    at: OffsetDateTime,
    code: String,
    title: String,
    details: Value,
}

#[utoipa::path(get, path = "/runs/{run}/safety-events", operation_id = "list_run_safety_events",
    params(("run" = String, Path, description = "Run id"), PageQuery),
    responses((status = 200, body = Page<SafetyActionEvent>), (status = 403), (status = 404)))]
async fn events(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    ctx: RequestContext,
    Path(run): Path<String>,
    Query(query): Query<PageQuery>,
) -> Result<Json<Page<SafetyActionEvent>>, JobsError> {
    let (id, org, project) = visible_run(&state, &db, &ctx, &run).await?;
    let page = query.resolve()?;
    let after: Option<i64> = page
        .after
        .as_deref()
        .map(|cursor| {
            cursor.parse().map_err(|_| {
                ApiError::new(
                    ErrorCode::Pagination,
                    "Use the cursor from the previous page.",
                )
            })
        })
        .transpose()?;
    let rows: Vec<(i64, OffsetDateTime, String, String, Value)> = sqlx::query_as(
        "SELECT e.id, e.at, e.payload->>'code', e.payload->>'title', e.payload->'details'
         FROM safety_action_events e JOIN runs r ON r.id = e.run_id
         WHERE e.run_id = $1 AND r.org_id = $2 AND r.project_id = $3
           AND ($4::bigint IS NULL OR e.id < $4)
         ORDER BY e.id DESC LIMIT $5",
    )
    .bind(id)
    .bind(org)
    .bind(project)
    .bind(after)
    .bind(i64::try_from(page.fetch()).unwrap_or(i64::MAX))
    .fetch_all(db.pool())
    .await?;
    let (rows, next_cursor) = scope::cut(rows, &page, |row| row.0.to_string());
    let items = rows
        .into_iter()
        .map(|(id, at, code, title, details)| SafetyActionEvent {
            id: id.to_string(),
            at,
            code,
            title,
            details,
        })
        .collect();
    Ok(Json(Page { items, next_cursor }))
}

pub(super) fn routes(db: Db) -> Router<AppState> {
    Router::new()
        .route("/safety/monitor-schema", get(schema))
        .route("/runs/{run}/safety", get(monitors))
        .route("/runs/{run}/safety-events", get(events))
        .route_layer(axum::middleware::from_fn(
            crate::modules::jobs::error::render,
        ))
        .layer(Extension(db))
}

#[derive(OpenApi)]
#[openapi(
    paths(schema, monitors, events),
    components(schemas(
        SafetyMonitorSchema,
        SafetyDetectorSchema,
        SafetyAction,
        SafetyRunMonitor,
        SafetyMonitorStatus,
        SafetyActionEvent
    ))
)]
struct Doc;

pub(super) fn doc() -> utoipa::openapi::OpenApi {
    Doc::openapi()
}
