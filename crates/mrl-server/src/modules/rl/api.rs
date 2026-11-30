use crate::app::AppState;
use crate::db::Db;
use crate::modules::{jobs::JobsError, telemetry::read_run};
use crate::seams::RequestContext;
use axum::{
    extract::{Path, Query, State},
    Extension, Json,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sqlx::Row;

#[derive(utoipa::OpenApi)]
#[openapi(
    paths(versions, batches),
    components(schemas(RlHistoryPage, RlHistoryRecord))
)]
pub(super) struct Doc;

#[derive(Deserialize, utoipa::IntoParams)]
#[into_params(parameter_in = Query)]
pub(super) struct RlHistoryQuery {
    /// Last returned record id. Omit for the first page.
    after: Option<i64>,
}

#[derive(Serialize, utoipa::ToSchema)]
struct RlHistoryRecord {
    id: i64,
    attempt_id: String,
    summary: Value,
}

#[derive(Serialize, utoipa::ToSchema)]
pub(super) struct RlHistoryPage {
    items: Vec<RlHistoryRecord>,
    next_after: Option<i64>,
}

async fn page(
    db: &Db,
    state: &AppState,
    ctx: &RequestContext,
    run: String,
    after: Option<i64>,
    sql: &'static str,
) -> Result<Json<RlHistoryPage>, JobsError> {
    let run = read_run(state, db, ctx, &run, "metrics_logs.read").await?;
    let rows = sqlx::query(sql)
        .bind(run.id)
        .bind(after.unwrap_or(0))
        .fetch_all(db.pool())
        .await?;
    let more = rows.len() > 100;
    let mut items = Vec::new();
    for row in rows.into_iter().take(100) {
        items.push(RlHistoryRecord {
            id: row.try_get("id")?,
            attempt_id: mrl_domain::ids::AttemptId::from_uuid(row.try_get("attempt_id")?)
                .to_string(),
            summary: row.try_get("summary")?,
        });
    }
    let next_after = items.last().filter(|_| more).map(|item| item.id);
    Ok(Json(RlHistoryPage { items, next_after }))
}

#[utoipa::path(get, path = "/runs/{run}/policy-versions", tag="rl", operation_id="list_run_policy_versions",
    params(("run" = String, Path), RlHistoryQuery),
    responses((status=200, body=RlHistoryPage),
        (status=403, description="You cannot read this run's history", body=crate::error::Problem, content_type="application/problem+json"),
        (status=404, description="No such run")))]
pub(super) async fn versions(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    ctx: RequestContext,
    Path(run): Path<String>,
    Query(q): Query<RlHistoryQuery>,
) -> Result<Json<RlHistoryPage>, JobsError> {
    page(&db,&state,&ctx,run,q.after,"SELECT id, attempt_id, summary FROM policy_versions WHERE run_id=$1 AND id>$2 ORDER BY id LIMIT 101").await
}

#[utoipa::path(get, path = "/runs/{run}/rollout-batches", tag="rl", operation_id="list_run_rollout_batches",
    params(("run" = String, Path), RlHistoryQuery),
    responses((status=200, body=RlHistoryPage),
        (status=403, description="You cannot read this run's history", body=crate::error::Problem, content_type="application/problem+json"),
        (status=404, description="No such run")))]
pub(super) async fn batches(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    ctx: RequestContext,
    Path(run): Path<String>,
    Query(q): Query<RlHistoryQuery>,
) -> Result<Json<RlHistoryPage>, JobsError> {
    page(&db,&state,&ctx,run,q.after,"SELECT id, attempt_id, summary FROM rollout_batches WHERE run_id=$1 AND id>$2 ORDER BY id LIMIT 101").await
}
