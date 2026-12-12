//! Promotion routes under `/api/v1`. Every route authorizes on the record's org and project;
//! other orgs' records answer 404.
//!
//! | Route | Action |
//! |---|---|
//! | `GET /projects/{prj}/promotion-policy` | `promotions.read` |
//! | `PUT /projects/{prj}/promotion-policy` | `promotions.approve` |
//! | `POST /model-versions/{mv}:request-promotion` (served by the models router) | `promotions.request` |
//! | `GET /projects/{prj}/promotions` | `promotions.read` |
//! | `GET /promotions/{prm}` | `promotions.read` |
//! | `POST /promotions/{prm}:approve`, `:reject` | `promotions.approve` |

use super::gates::{self, GateResult, Outcome};
use super::policy::{self, Policy};
use super::PromotionConfig;
use crate::app::AppState;
use crate::config::Mode;
use crate::db::{Db, Tx};
use crate::error::{ApiError, ErrorCode, FieldError};
use crate::http::pagination::{Page, PageQuery};
use crate::modules::evals::api::body;
use crate::modules::evals::{codes, ids, storage, EvalsConfig, EvalsError};
use crate::modules::events::{NewEvent, OutboxWriter};
use crate::modules::jobs::{scope, JobsError, Projects};
use crate::seams::RequestContext;
use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Extension, Json, Router};
use mrl_domain::ids::{ModelId, ModelVersionId, ProjectId};
use mrl_domain::state::{ModelStage, ModelStageEvent, StateMachine};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use time::OffsetDateTime;
use utoipa::{IntoParams, OpenApi, ToSchema};
use uuid::Uuid;

/// What every handler shares.
#[derive(Clone)]
struct Ctx {
    db: Db,
    config: PromotionConfig,
    projects: Projects,
}

/// The project's policy.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = PromotionPolicy)]
pub struct PolicyView {
    /// The policy (`null`: none yet, so nothing can be promoted).
    pub policy: Option<Policy>,
    /// Who set it.
    pub updated_by: Option<String>,
    /// When.
    #[serde(with = "time::serde::rfc3339::option")]
    #[schema(value_type = Option<String>, format = DateTime)]
    pub updated_at: Option<OffsetDateTime>,
}

/// One approval or rejection.
#[derive(Debug, Clone, Serialize, ToSchema, sqlx::FromRow)]
#[schema(as = PromotionApproval)]
pub struct ApprovalView {
    /// Who.
    pub approver: String,
    /// APPROVE or REJECT.
    pub decision: String,
    /// Their comment.
    pub comment: String,
    /// When.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub created_at: OffsetDateTime,
}

/// A promotion request.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = Promotion)]
pub struct PromotionView {
    /// `prm_…`.
    pub id: String,
    /// `prj_…`.
    pub project_id: String,
    /// `mv_…`.
    pub model_version_id: String,
    /// REQUESTED (gates met, waiting for approvals), BLOCKED (a gate isn't met), APPROVED or
    /// REJECTED.
    pub state: String,
    /// Each gate's result when last checked.
    pub gates: Vec<GateResult>,
    /// Why it's blocked, in plain words.
    pub reason: Option<String>,
    /// Approvals needed.
    pub approvals_needed: u32,
    /// Decisions so far.
    pub approvals: Vec<ApprovalView>,
    /// The requester's note.
    pub note: String,
    /// Who asked.
    pub requested_by: String,
    /// When.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub requested_at: OffsetDateTime,
    /// Who decided (the last approver, or the rejecter).
    pub decided_by: Option<String>,
    /// When.
    #[serde(with = "time::serde::rfc3339::option")]
    #[schema(value_type = Option<String>, format = DateTime)]
    pub decided_at: Option<OffsetDateTime>,
}

/// `POST /model-versions/{mv}:request-promotion`.
#[derive(Debug, Clone, Default, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PromotionRequest)]
pub struct RequestBody {
    /// Why this version should be promoted.
    #[serde(default)]
    pub note: String,
}

/// `POST /promotions/{prm}:approve` and `:reject`.
#[derive(Debug, Clone, Default, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = PromotionDecisionRequest)]
pub struct DecisionBody {
    /// A comment kept with the decision.
    #[serde(default)]
    pub comment: String,
}

/// `GET /projects/{prj}/promotions` filters.
#[derive(Debug, Clone, Deserialize, IntoParams)]
#[into_params(parameter_in = Query)]
pub struct PromotionFilter {
    /// Only this model version's, `mv_…`.
    pub model_version: Option<String>,
    /// Only this state.
    pub state: Option<String>,
}

#[derive(Debug, Clone, sqlx::FromRow)]
struct Row {
    id: Uuid,
    org_id: Uuid,
    project_id: Uuid,
    model_version_id: Uuid,
    state: String,
    policy: Value,
    gates: Value,
    note: String,
    requested_by: String,
    requested_at: OffsetDateTime,
    decided_by: Option<String>,
    decided_at: Option<OffsetDateTime>,
}

const COLS: &str = "id, org_id, project_id, model_version_id, state, policy, gates, note, \
                    requested_by, requested_at, decided_by, decided_at";

#[derive(OpenApi)]
#[openapi(
    paths(get_policy, put_policy, request, list_promotions, get_promotion,
          approve_promotion, reject_promotion),
    components(schemas(PolicyView, Policy, policy::Gate, policy::BaselineRule, GateResult,
                       ApprovalView, PromotionView, RequestBody, DecisionBody)),
    tags((name = "promotions", description = "Promotion gates and approvals."))
)]
struct Doc;

/// The module's OpenAPI document.
pub fn openapi() -> utoipa::openapi::OpenApi {
    Doc::openapi()
}

/// The routes (`:request-promotion` is served by the models router through [`request`]).
pub fn routes(db: Db, config: PromotionConfig) -> Router<AppState> {
    let projects = Projects::registered(&db);
    Router::new()
        .route(
            "/projects/{prj}/promotion-policy",
            get(get_policy).put(put_policy),
        )
        .route("/projects/{prj}/promotions", get(list_promotions))
        .route("/promotions/{prm}", get(get_promotion).post(action))
        .layer(axum::middleware::from_fn(crate::modules::evals::render))
        .layer(axum::middleware::from_fn(
            crate::modules::jobs::error::render,
        ))
        .layer(Extension(Ctx {
            db,
            config,
            projects,
        }))
}

fn resource(org: Uuid, project: Uuid, id: Option<String>) -> crate::seams::Resource {
    scope::resource("promotion", id, org, project)
}

async fn project_scope(
    state: &AppState,
    ctx: &RequestContext,
    c: &Ctx,
    prj: &str,
    action: &str,
) -> Result<(Uuid, Uuid), EvalsError> {
    let project: ProjectId = scope::parse_id(prj, "project")?;
    let org = c.projects.org_for(ctx, project).await?;
    scope::authorize(state, ctx, action, &resource(org, project.as_uuid(), None)).await?;
    Ok((org, project.as_uuid()))
}

fn evals_config(db: &Db) -> EvalsConfig {
    storage::lookup(db).map_or_else(EvalsConfig::default, |s| s.config)
}

async fn stored_policy(db: &Db, owner: (Uuid, Uuid)) -> Result<Option<Policy>, EvalsError> {
    let raw: Option<Value> = sqlx::query_scalar(
        "SELECT policy FROM promotion_policies WHERE org_id = $1 AND project_id = $2",
    )
    .bind(owner.0)
    .bind(owner.1)
    .fetch_optional(db.pool())
    .await?;
    Ok(raw.and_then(|v| serde_json::from_value(v).ok()))
}

async fn view(db: &Db, r: &Row) -> Result<PromotionView, EvalsError> {
    let approvals: Vec<ApprovalView> = sqlx::query_as(
        "SELECT approver, decision, comment, created_at FROM promotion_approvals
          WHERE promotion_id = $1 ORDER BY created_at, approver",
    )
    .bind(r.id)
    .fetch_all(db.pool())
    .await?;
    let p: Option<Policy> = serde_json::from_value(r.policy.clone()).ok();
    Ok(PromotionView {
        id: ids::text(ids::PROMOTION, r.id),
        project_id: ProjectId::from_uuid(r.project_id).to_string(),
        model_version_id: ModelVersionId::from_uuid(r.model_version_id).to_string(),
        state: r.state.clone(),
        gates: serde_json::from_value(r.gates["gates"].clone()).unwrap_or_default(),
        reason: r.gates["reason"].as_str().map(str::to_owned),
        approvals_needed: p.map_or(1, |p| p.approvals),
        approvals,
        note: r.note.clone(),
        requested_by: r.requested_by.clone(),
        requested_at: r.requested_at,
        decided_by: r.decided_by.clone(),
        decided_at: r.decided_at,
    })
}

fn gates_doc(o: &Outcome) -> Value {
    json!({"gates": o.gates, "reason": o.reason})
}

async fn lock_stage(tx: &mut Tx, id: Uuid, promoting: bool) -> Result<String, EvalsError> {
    let version = crate::modules::models::store::lock_version(tx, id)
        .await?
        .ok_or_else(|| JobsError::not_found("model version"))?;
    if promoting && !crate::modules::models::gates::source_eligible(&mut **tx, &version).await? {
        return Err(EvalsError::problem(
            crate::modules::safety::SUSPECT,
            StatusCode::CONFLICT,
            "The source checkpoint is no longer eligible. Choose an earlier committed checkpoint.",
        ));
    }
    Ok(version.stage)
}

/// Moves the model version's stage (locked by the caller) and records the event.
async fn move_stage(
    tx: &mut Tx,
    (org, mv): (Uuid, Uuid),
    from: &str,
    event: ModelStageEvent,
    promotion: Uuid,
) -> Result<(), EvalsError> {
    let from_state = from
        .parse::<<ModelStage as StateMachine>::State>()
        .map_err(|e| JobsError::from(sqlx::Error::Protocol(e.to_string())))?;
    let to = ModelStage::can_transition(from_state, event).map_err(|e| {
        EvalsError::problem(codes::PROMOTION_CLOSED, StatusCode::CONFLICT, e.to_string())
    })?;
    sqlx::query("UPDATE model_versions SET stage = $2 WHERE id = $1 AND stage = $3")
        .bind(mv)
        .bind(to.as_str())
        .bind(from)
        .execute(&mut **tx)
        .await?;
    let seq: i64 = sqlx::query_scalar(
        "SELECT COALESCE(max(aggregate_seq), 0) + 1 FROM outbox_events
          WHERE aggregate_kind = $1 AND aggregate_id = $2",
    )
    .bind(ModelStage::AGGREGATE)
    .bind(mv)
    .fetch_one(&mut **tx)
    .await?;
    let e = NewEvent::new(
        event.event_type(),
        ModelStage::AGGREGATE,
        mv,
        seq,
        json!({"from": from, "to": to.as_str(),
               "promotion_id": ids::text(ids::PROMOTION, promotion)}),
    )
    .map(|e| e.org(org))
    .map_err(|e| JobsError::from(sqlx::Error::Protocol(format!("event payload: {e}"))))?;
    OutboxWriter::write(tx, &e).await?;
    Ok(())
}

/// Counts one promotion decision on the suites and benchmarks whose results it used.
async fn count_reuse(tx: &mut Tx, o: &Outcome) -> Result<(), EvalsError> {
    sqlx::query("UPDATE eval_suites SET reuse_count = reuse_count + 1 WHERE id = ANY($1)")
        .bind(&o.suites)
        .execute(&mut **tx)
        .await?;
    crate::modules::evals::benchmarks::store::count_reuse(tx, &o.benchmarks).await?;
    Ok(())
}

// ---- policy ----

#[utoipa::path(get, path = "/projects/{prj}/promotion-policy", tag = "promotions", operation_id = "get_promotion_policy",
    params(("prj" = String, Path, description = "Project id, `prj_…`.")),
    responses((status = 200, description = "The project's policy (null when none is set).", body = PolicyView),
              (status = 404, description = "No such project.", body = crate::error::Problem)))]
async fn get_policy(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prj): Path<String>,
) -> Result<Json<PolicyView>, EvalsError> {
    let owner = project_scope(&state, &ctx, &c, &prj, "promotions.read").await?;
    let row: Option<(Value, String, OffsetDateTime)> = sqlx::query_as(
        "SELECT policy, updated_by, updated_at FROM promotion_policies
          WHERE org_id = $1 AND project_id = $2",
    )
    .bind(owner.0)
    .bind(owner.1)
    .fetch_optional(c.db.pool())
    .await?;
    Ok(Json(match row {
        Some((p, by, at)) => PolicyView {
            policy: serde_json::from_value(p).ok(),
            updated_by: Some(by),
            updated_at: Some(at),
        },
        None => PolicyView {
            policy: None,
            updated_by: None,
            updated_at: None,
        },
    }))
}

/// Problems that need the database: each gate's suite, task and metric.
async fn check_gates(
    db: &Db,
    owner: (Uuid, Uuid),
    p: &mut Policy,
) -> Result<Vec<FieldError>, EvalsError> {
    let mut out = Vec::new();
    let bad = |path: String, message: &str, hint: &str| {
        let mut e = FieldError::new(path, ErrorCode::FieldValue, message, hint);
        e.code = codes::POLICY_INVALID.to_string();
        e
    };
    for (i, g) in p.gates.iter_mut().enumerate() {
        let at = format!("/gates/{i}");
        let Some(suite) = ids::parse(ids::SUITE, &g.suite_id) else {
            continue;
        };
        let found = crate::modules::evals::store::suite(db, suite)
            .await?
            .filter(|s| (s.org_id, s.project_id) == owner);
        let Some(s) = found else {
            out.push(bad(
                format!("{at}/suite_id"),
                "There is no such suite in this project.",
                "Pick a suite of this project.",
            ));
            continue;
        };
        use crate::modules::evals::store;
        let version = if let Some(id) = &g.suite_version_id {
            match ids::parse(ids::SUITE_VERSION, id) {
                Some(id) => store::version(db, id).await?.filter(|v| v.suite_id == s.id),
                None => None,
            }
        } else {
            store::versions(db, s.id).await?.into_iter().next()
        };
        let Some((version, spec)) = version.and_then(|v| v.spec().map(|spec| (v, spec))) else {
            out.push(bad(
                format!("{at}/suite_version_id"),
                "The suite version is unavailable.",
                "Pick a version of this suite.",
            ));
            continue;
        };
        g.suite_version_id = Some(ids::text(ids::SUITE_VERSION, version.id));
        let Some(task) = spec.tasks.iter().find(|t| t.id == g.task) else {
            out.push(bad(
                format!("{at}/task"),
                "The suite version has no such task.",
                "Name a task of the suite.",
            ));
            continue;
        };
        if let Some(rule) = &g.vs_baseline {
            let baseline = match rule
                .baseline_evaluation_id
                .as_deref()
                .and_then(|id| id.parse::<mrl_domain::ids::EvaluationId>().ok())
            {
                Some(id) => store::evaluation(db, id.as_uuid()).await?,
                None => None,
            };
            if !baseline.is_some_and(|e| {
                (e.org_id, e.project_id) == owner
                    && e.suite_version_id == version.id
                    && e.state == "READY"
            }) {
                out.push(bad(
                    format!("{at}/vs_baseline/baseline_evaluation_id"),
                    "Choose a finished baseline evaluation from this suite version.",
                    "Use the ID of a READY evaluation in this project.",
                ));
            }
        }
        if g.metric
            .as_ref()
            .is_some_and(|m| !task.metrics.iter().any(|x| &x.name == m))
        {
            out.push(bad(
                format!("{at}/metric"),
                "The task has no such metric.",
                "Name one of the task's metrics, or leave it out for its primary metric.",
            ));
        }
    }
    Ok(out)
}

#[utoipa::path(put, path = "/projects/{prj}/promotion-policy", tag = "promotions", operation_id = "put_promotion_policy",
    params(("prj" = String, Path, description = "Project id, `prj_…`.")),
    request_body = Policy,
    responses((status = 200, description = "The saved policy.", body = PolicyView),
              (status = 404, description = "No such project.", body = crate::error::Problem),
              (status = 422, description = "The policy needs a change (MRL-VAL-323).", body = crate::error::Problem)))]
async fn put_policy(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    raw: Bytes,
) -> Result<Json<PolicyView>, EvalsError> {
    let owner = project_scope(&state, &ctx, &c, &prj, "promotions.approve").await?;
    let mut p: Policy = body(&raw)?;
    let mut problems = policy::problems(&p);
    if problems.is_empty() {
        problems = check_gates(&c.db, owner, &mut p).await?;
    }
    if !problems.is_empty() {
        return Err(EvalsError::fields(problems));
    }
    let doc = serde_json::to_value(&p)
        .map_err(|e| JobsError::from(sqlx::Error::Protocol(e.to_string())))?;
    let mut tx = c.db.begin().await?;
    let at: OffsetDateTime = sqlx::query_scalar(
        "INSERT INTO promotion_policies (org_id, project_id, policy, updated_by) VALUES ($1, $2, $3, $4)
         ON CONFLICT (org_id, project_id) DO UPDATE SET policy = $3, updated_by = $4, updated_at = now()
         RETURNING updated_at",
    )
    .bind(owner.0)
    .bind(owner.1)
    .bind(&doc)
    .bind(&ctx.principal.id)
    .fetch_one(&mut *tx)
    .await?;
    scope::audit(
        &mut tx,
        &state,
        &ctx,
        owner,
        "promotions.policy_update",
        ProjectId::from_uuid(owner.1).to_string(),
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok(Json(PolicyView {
        policy: Some(p),
        updated_by: Some(ctx.principal.id.clone()),
        updated_at: Some(at),
    }))
}

fn evidence_changed() -> EvalsError {
    EvalsError::problem(
        codes::GATES_NOT_MET,
        StatusCode::CONFLICT,
        "A new evaluation finished during this decision. Please try again.",
    )
}

// ---- requests ----

fn to_jobs(e: EvalsError) -> JobsError {
    match e {
        EvalsError::Jobs(j) => j,
        EvalsError::Problem(p) => JobsError::domain(p.code, p.status, p.detail),
    }
}

#[utoipa::path(post, path = "/model-versions/{mv}:request-promotion", tag = "promotions", operation_id = "request_model_version_promotion",
    params(("mv" = String, Path, description = "Model version id, `mv_…`.")),
    request_body = RequestBody,
    responses((status = 201, description = "The request: REQUESTED (gates met; the version is now CANDIDATE) or BLOCKED (see each gate).", body = PromotionView),
              (status = 200, description = "An open request for this version exists; that request.", body = PromotionView),
              (status = 404, description = "No such model version.", body = crate::error::Problem),
              (status = 409, description = "No policy, or the version can't be promoted (MRL-STATE-324).", body = crate::error::Problem)))]
/// `POST /model-versions/{mv}:request-promotion`, called by the models router's action arm
/// (`db` is the models module's database).
pub async fn request(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    mv: &str,
    raw: Option<Value>,
) -> Result<Response, JobsError> {
    request_inner(state, db.clone(), ctx, mv, raw)
        .await
        .map_err(to_jobs)
}

async fn request_inner(
    state: &AppState,
    db: Db,
    ctx: &RequestContext,
    mv: &str,
    raw: Option<Value>,
) -> Result<Response, EvalsError> {
    let id: ModelVersionId = scope::parse_id(mv, "model version")?;
    let row: Option<(Uuid, Uuid, Uuid, String, String)> = sqlx::query_as(
        "SELECT org_id, project_id, model_id, state, stage FROM model_versions WHERE id = $1",
    )
    .bind(id.as_uuid())
    .fetch_optional(db.pool())
    .await?;
    let (org, project, model, v_state, stage) =
        row.ok_or_else(|| JobsError::not_found("model version"))?;
    let rctx = ctx
        .clone()
        .with_project(ProjectId::from_uuid(project).to_string());
    scope::authorize(
        state,
        &rctx,
        "promotions.request",
        &scope::resource(
            "model",
            Some(ModelId::from_uuid(model).to_string()),
            org,
            project,
        ),
    )
    .await
    .map_err(|e| match e {
        JobsError::Api(a) if a.code == ErrorCode::NotFound => JobsError::not_found("model version"),
        other => other,
    })?;
    let req: RequestBody = match raw {
        None | Some(Value::Null) => RequestBody::default(),
        Some(v) => {
            scope::no_nul(&v)?;
            serde_json::from_value(v).map_err(|e| {
                ApiError::new(
                    ErrorCode::FieldValue,
                    format!("The body could not be read: {e}."),
                )
            })?
        }
    };
    if req.note.chars().count() > 2000 {
        return Err(EvalsError::from(ApiError::new(
            ErrorCode::FieldValue,
            "Keep the note under 2000 characters.",
        )));
    }
    let closed = |m: String| EvalsError::problem(codes::PROMOTION_CLOSED, StatusCode::CONFLICT, m);
    if v_state != "READY" {
        return Err(closed(format!(
            "This model version is {v_state}; only READY versions can be promoted."
        )));
    }
    if !matches!(stage.as_str(), "EXPERIMENTAL" | "CANDIDATE") {
        return Err(closed(format!("This model version is already {stage}.")));
    }
    let Some(p) = stored_policy(&db, (org, project)).await? else {
        return Err(closed(
            "This project has no promotion policy yet; an admin sets it first.".into(),
        ));
    };
    let open: Option<Row> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT {COLS} FROM promotions WHERE model_version_id = $1 AND state = 'REQUESTED'"
    )))
    .bind(id.as_uuid())
    .fetch_optional(db.pool())
    .await?;
    if let Some(r) = open {
        return Ok((StatusCode::OK, Json(view(&db, &r).await?)).into_response());
    }
    let outcome =
        gates::evaluate(&db, &evals_config(&db), (org, project), id.as_uuid(), &p).await?;
    let mut tx = db.begin().await?;
    let stage_now = lock_stage(&mut tx, id.as_uuid(), true).await?;
    if !matches!(stage_now.as_str(), "EXPERIMENTAL" | "CANDIDATE") {
        return Err(closed(format!(
            "This model version is already {stage_now}."
        )));
    }
    if !gates::unchanged(&mut tx, (org, project), id.as_uuid(), &outcome).await? {
        return Err(evidence_changed());
    }
    let promotion = Uuid::now_v7();
    let state_text = if outcome.passed {
        "REQUESTED"
    } else {
        "BLOCKED"
    };
    let inserted: Option<Row> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "INSERT INTO promotions (id, org_id, project_id, model_version_id, state, policy, gates, note,
           requested_by) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
         ON CONFLICT (model_version_id) WHERE state = 'REQUESTED' DO NOTHING RETURNING {COLS}"
    )))
    .bind(promotion)
    .bind(org)
    .bind(project)
    .bind(id.as_uuid())
    .bind(state_text)
    .bind(serde_json::to_value(&p).unwrap_or(Value::Null))
    .bind(gates_doc(&outcome))
    .bind(&req.note)
    .bind(&ctx.principal.id)
    .fetch_optional(&mut *tx)
    .await?;
    let Some(r) = inserted else {
        // Another request for this version was saved first: answer with it.
        let r: Row = sqlx::query_as(sqlx::AssertSqlSafe(format!(
            "SELECT {COLS} FROM promotions WHERE model_version_id = $1 AND state = 'REQUESTED'"
        )))
        .bind(id.as_uuid())
        .fetch_one(&mut *tx)
        .await?;
        tx.commit().await.map_err(crate::db::DbError::from)?;
        return Ok((StatusCode::OK, Json(view(&db, &r).await?)).into_response());
    };
    if outcome.passed && stage_now == "EXPERIMENTAL" {
        move_stage(
            &mut tx,
            (org, id.as_uuid()),
            "EXPERIMENTAL",
            ModelStageEvent::RequestPromotion,
            promotion,
        )
        .await?;
    }
    scope::audit(
        &mut tx,
        state,
        ctx,
        (org, project),
        "promotions.request",
        ids::text(ids::PROMOTION, promotion),
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok((StatusCode::CREATED, Json(view(&db, &r).await?)).into_response())
}

#[utoipa::path(get, path = "/projects/{prj}/promotions", tag = "promotions", operation_id = "list_promotions",
    params(("prj" = String, Path, description = "Project id, `prj_…`."), PromotionFilter, PageQuery),
    responses((status = 200, description = "The project's promotion requests, newest first.", body = Page<PromotionView>),
              (status = 404, description = "No such project.", body = crate::error::Problem)))]
async fn list_promotions(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    Query(f): Query<PromotionFilter>,
    Query(q): Query<PageQuery>,
) -> Result<Json<Page<PromotionView>>, EvalsError> {
    let owner = project_scope(&state, &ctx, &c, &prj, "promotions.read").await?;
    let page = q.resolve()?;
    let mv = match &f.model_version {
        Some(m) => Some(scope::parse_id::<ModelVersionId>(m, "model version")?.as_uuid()),
        None => None,
    };
    let after = match page.after.as_deref() {
        Some(a) => Some(
            ids::parse(ids::PROMOTION, a)
                .ok_or_else(|| ApiError::new(ErrorCode::FieldValue, "The cursor can't be read."))?,
        ),
        None => None,
    };
    let rows: Vec<Row> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT {COLS} FROM promotions WHERE org_id = $1 AND project_id = $2
           AND ($3::uuid IS NULL OR model_version_id = $3) AND ($4::text IS NULL OR state = $4)
           AND ($5::uuid IS NULL OR id < $5) ORDER BY id DESC LIMIT $6"
    )))
    .bind(owner.0)
    .bind(owner.1)
    .bind(mv)
    .bind(&f.state)
    .bind(after)
    .bind(page.fetch() as i64)
    .fetch_all(c.db.pool())
    .await?;
    let (rows, next_cursor) = scope::cut(rows, &page, |r| ids::text(ids::PROMOTION, r.id));
    let mut items = Vec::with_capacity(rows.len());
    for r in &rows {
        items.push(view(&c.db, r).await?);
    }
    Ok(Json(Page { items, next_cursor }))
}

async fn read(
    state: &AppState,
    ctx: &RequestContext,
    c: &Ctx,
    prm: &str,
    action: &str,
) -> Result<Row, EvalsError> {
    let r: Option<Row> = match ids::parse(ids::PROMOTION, prm) {
        Some(id) => {
            sqlx::query_as(sqlx::AssertSqlSafe(format!(
                "SELECT {COLS} FROM promotions WHERE id = $1"
            )))
            .bind(id)
            .fetch_optional(c.db.pool())
            .await?
        }
        None => None,
    };
    let r = r.ok_or_else(|| JobsError::not_found("promotion"))?;
    scope::authorize(
        state,
        ctx,
        action,
        &resource(r.org_id, r.project_id, Some(prm.to_owned())),
    )
    .await
    .map_err(|e| match e {
        JobsError::Api(a) if a.code == ErrorCode::NotFound => JobsError::not_found("promotion"),
        other => other,
    })?;
    Ok(r)
}

#[utoipa::path(get, path = "/promotions/{prm}", tag = "promotions", operation_id = "get_promotion",
    params(("prm" = String, Path, description = "Promotion id, `prm_…`.")),
    responses((status = 200, description = "The request, its gates and decisions.", body = PromotionView),
              (status = 404, description = "No such promotion.", body = crate::error::Problem)))]
async fn get_promotion(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prm): Path<String>,
) -> Result<Json<PromotionView>, EvalsError> {
    let r = read(&state, &ctx, &c, &prm, "promotions.read").await?;
    Ok(Json(view(&c.db, &r).await?))
}

#[utoipa::path(post, path = "/promotions/{prm}:approve", tag = "promotions", operation_id = "approve_promotion",
    params(("prm" = String, Path, description = "Promotion id, `prm_…`.")),
    request_body = DecisionBody,
    responses((status = 200, description = "The request after this approval (APPROVED once enough people approved).", body = PromotionView),
              (status = 403, description = "In Team mode you can't approve your own request (MRL-PERM-321).", body = crate::error::Problem),
              (status = 404, description = "No such promotion.", body = crate::error::Problem),
              (status = 409, description = "A gate is no longer met (MRL-STATE-323), or it was decided already (MRL-STATE-324).", body = crate::error::Problem)))]
/// Approves a requested promotion.
async fn approve_promotion(
    state: &AppState,
    c: &Ctx,
    ctx: &RequestContext,
    prm: &str,
    raw: &Bytes,
) -> Result<Response, EvalsError> {
    decide(state, c, ctx, prm, raw, true).await
}

#[utoipa::path(post, path = "/promotions/{prm}:reject", tag = "promotions", operation_id = "reject_promotion",
    params(("prm" = String, Path, description = "Promotion id, `prm_…`.")),
    request_body = DecisionBody,
    responses((status = 200, description = "The request, REJECTED.", body = PromotionView),
              (status = 404, description = "No such promotion.", body = crate::error::Problem),
              (status = 409, description = "It was decided already (MRL-STATE-324).", body = crate::error::Problem)))]
/// Rejects a requested promotion.
async fn reject_promotion(
    state: &AppState,
    c: &Ctx,
    ctx: &RequestContext,
    prm: &str,
    raw: &Bytes,
) -> Result<Response, EvalsError> {
    decide(state, c, ctx, prm, raw, false).await
}

/// `POST /promotions/{prm}:approve|:reject` (axum sees the action in the segment).
async fn action(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(segment): Path<String>,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    match segment.split_once(':') {
        Some((prm, "approve")) => approve_promotion(&state, &c, &ctx, prm, &raw).await,
        Some((prm, "reject")) => reject_promotion(&state, &c, &ctx, prm, &raw).await,
        _ => Err(ApiError::new(ErrorCode::RouteNotFound, "No endpoint has this path.").into()),
    }
}

async fn decide(
    state: &AppState,
    c: &Ctx,
    ctx: &RequestContext,
    prm: &str,
    raw: &Bytes,
    approve: bool,
) -> Result<Response, EvalsError> {
    let (state, c, ctx) = (state.clone(), c.clone(), ctx.clone());
    let r = read(&state, &ctx, &c, prm, "promotions.approve").await?;
    let req: DecisionBody = if raw.is_empty() {
        DecisionBody::default()
    } else {
        body(raw)?
    };
    if req.comment.chars().count() > 2000 {
        return Err(ApiError::new(
            ErrorCode::FieldValue,
            "Keep the comment under 2000 characters.",
        )
        .into());
    }
    if approve
        && state.config.server.mode == Mode::Team
        && !c.config.team_self_approval
        && r.requested_by == ctx.principal.id
    {
        return Err(EvalsError::problem(
            codes::SELF_APPROVAL,
            StatusCode::FORBIDDEN,
            "You asked for this promotion, so someone else approves it.",
        ));
    }
    let p: Policy = serde_json::from_value(r.policy.clone())
        .map_err(|e| JobsError::from(sqlx::Error::Protocol(e.to_string())))?;
    let outcome = gates::evaluate(
        &c.db,
        &evals_config(&c.db),
        (r.org_id, r.project_id),
        r.model_version_id,
        &p,
    )
    .await?;
    let mut tx = c.db.begin().await?;
    let locked: Option<String> =
        sqlx::query_scalar("SELECT state FROM promotions WHERE id = $1 FOR UPDATE")
            .bind(r.id)
            .fetch_optional(&mut *tx)
            .await?;
    if locked.as_deref() != Some("REQUESTED") {
        return Err(EvalsError::problem(
            codes::PROMOTION_CLOSED,
            StatusCode::CONFLICT,
            format!(
                "This promotion is {}; only requested promotions can be decided.",
                locked.unwrap_or_default()
            ),
        ));
    }
    let stage = lock_stage(&mut tx, r.model_version_id, approve).await?;
    let decision = if approve { "APPROVE" } else { "REJECT" };
    let existing: Option<String> = sqlx::query_scalar(
        "SELECT decision FROM promotion_approvals WHERE promotion_id = $1 AND approver = $2",
    )
    .bind(r.id)
    .bind(&ctx.principal.id)
    .fetch_optional(&mut *tx)
    .await?;
    if let Some(existing) = existing {
        if existing != decision {
            return Err(EvalsError::problem(
                codes::PROMOTION_CLOSED,
                StatusCode::CONFLICT,
                "You already voted on this request.",
            ));
        }
        tx.commit().await.map_err(crate::db::DbError::from)?;
        return Ok(Json(view(&c.db, &r).await?).into_response());
    }
    if !gates::unchanged(
        &mut tx,
        (r.org_id, r.project_id),
        r.model_version_id,
        &outcome,
    )
    .await?
    {
        return Err(evidence_changed());
    }
    let target = ids::text(ids::PROMOTION, r.id);
    if approve && !outcome.passed {
        sqlx::query("UPDATE promotions SET state = 'BLOCKED', gates = $2 WHERE id = $1")
            .bind(r.id)
            .bind(gates_doc(&outcome))
            .execute(&mut *tx)
            .await?;
        scope::audit(
            &mut tx,
            &state,
            &ctx,
            (r.org_id, r.project_id),
            "promotions.blocked",
            target,
        )
        .await?;
        tx.commit().await.map_err(crate::db::DbError::from)?;
        return Err(EvalsError::problem(
            codes::GATES_NOT_MET,
            StatusCode::CONFLICT,
            outcome
                .reason
                .unwrap_or_else(|| "A gate is no longer met.".into()),
        ));
    }
    sqlx::query(
        "INSERT INTO promotion_approvals (promotion_id, org_id, approver, decision, comment)
         VALUES ($1, $2, $3, $4, $5) ON CONFLICT (promotion_id, approver) DO NOTHING",
    )
    .bind(r.id)
    .bind(r.org_id)
    .bind(&ctx.principal.id)
    .bind(decision)
    .bind(&req.comment)
    .execute(&mut *tx)
    .await?;
    let approvals: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM promotion_approvals WHERE promotion_id = $1 AND decision = 'APPROVE'",
    )
    .bind(r.id)
    .fetch_one(&mut *tx)
    .await?;
    let decided = if !approve {
        Some("REJECTED")
    } else if approvals >= i64::from(p.approvals) {
        Some("APPROVED")
    } else {
        None
    };
    sqlx::query("UPDATE promotions SET gates = $2 WHERE id = $1")
        .bind(r.id)
        .bind(gates_doc(&outcome))
        .execute(&mut *tx)
        .await?;
    if let Some(to) = decided {
        sqlx::query(
            "UPDATE promotions SET state = $2, decided_by = $3, decided_at = now() WHERE id = $1",
        )
        .bind(r.id)
        .bind(to)
        .bind(&ctx.principal.id)
        .execute(&mut *tx)
        .await?;
        if to == "APPROVED" {
            if stage == "EXPERIMENTAL" {
                move_stage(
                    &mut tx,
                    (r.org_id, r.model_version_id),
                    "EXPERIMENTAL",
                    ModelStageEvent::RequestPromotion,
                    r.id,
                )
                .await?;
            }
            move_stage(
                &mut tx,
                (r.org_id, r.model_version_id),
                "CANDIDATE",
                ModelStageEvent::ApprovePromotion,
                r.id,
            )
            .await?;
        }
        count_reuse(&mut tx, &outcome).await?;
    }
    let action_name = if approve {
        "promotions.approve"
    } else {
        "promotions.reject"
    };
    scope::audit(
        &mut tx,
        &state,
        &ctx,
        (r.org_id, r.project_id),
        action_name,
        target,
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    let r: Row = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT {COLS} FROM promotions WHERE id = $1"
    )))
    .bind(r.id)
    .fetch_one(c.db.pool())
    .await?;
    Ok(Json(view(&c.db, &r).await?).into_response())
}
