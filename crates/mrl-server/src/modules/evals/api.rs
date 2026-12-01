//! REST endpoints under `/api/v1` (Evaluation Lab). Every route authorizes on the record's
//! org and project: other orgs' and missing projects or records answer 404.
//!
//! | Route | Action |
//! |---|---|
//! | `GET/POST /projects/{prj}/eval-suites` | `evaluations.read` / `evaluations.run` |
//! | `GET /eval-suites/{evs}` | `evaluations.read` |
//! | `POST /eval-suites/{evs}/versions` | `evaluations.run` |
//! | `GET /eval-suite-versions/{evsv}` | `evaluations.read` |
//! | `GET/POST /projects/{prj}/evaluations` | `evaluations.read` / `evaluations.run` + `runs.submit` |
//! | `GET /evaluations/{evr}` | `evaluations.read` |
//! | `GET /evaluations/{evr}/samples` | `evaluations.read` (sealed suites: `promotions.approve`) |
//! | `POST /evaluations:compare` | `evaluations.read` on both |

use super::spec::{self, SuiteSpec};
use super::stats::{self, Verdict};
use super::store::{self, EvaluationRow, ResultRow, SuiteRow, VersionRow};
use super::{codes, ids, EvalsConfig, EvalsError};
use crate::app::AppState;
use crate::db::Db;
use crate::error::{ApiError, ErrorCode, FieldError};
use crate::http::pagination::{Page, PageQuery};
use crate::modules::jobs::{scope, Chains, JobsError, Projects};
use crate::seams::RequestContext;
use axum::body::{to_bytes, Bytes};
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use mrl_domain::ids::{
    CheckpointId, DatasetVersionId, EvaluationId, JobId, ModelVersionId, ProjectId, RunId,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use time::OffsetDateTime;
use utoipa::{IntoParams, OpenApi, ToSchema};
use uuid::Uuid;

/// What every handler shares.
#[derive(Clone)]
pub(crate) struct Ctx {
    pub(crate) db: Db,
    pub(crate) config: EvalsConfig,
    pub(crate) projects: Projects,
    pub(crate) chains: Option<Chains>,
}

/// `POST /projects/{prj}/eval-suites`.
#[derive(Debug, Clone, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = EvalSuiteCreateRequest)]
pub struct CreateSuite {
    /// Unique in the project: lowercase letters, digits, `.`, `_`, `-` (1–100).
    pub name: String,
    /// What it measures.
    #[serde(default)]
    pub description: String,
    /// Show aggregates only; per-sample results need the right to approve promotions.
    #[serde(default)]
    pub sealed: bool,
    /// The first version's spec.
    pub spec: SuiteSpec,
}

/// Changes to a suite's display metadata. Existing versions and results keep their identity.
#[derive(Debug, Clone, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = EvalSuiteUpdateRequest)]
pub struct UpdateSuite {
    /// A unique name within the project.
    pub name: Option<String>,
    /// What it measures.
    pub description: Option<String>,
}

/// `POST /eval-suites/{evs}/versions`.
#[derive(Debug, Clone, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = EvalSuiteVersionCreateRequest)]
pub struct CreateVersion {
    /// The spec.
    pub spec: SuiteSpec,
}

/// A suite version.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = EvalSuiteVersion)]
pub struct VersionView {
    /// `evsv_…`.
    pub id: String,
    /// `evs_…`.
    pub suite_id: String,
    /// 1, 2, …
    pub seq: i32,
    /// The spec.
    #[schema(value_type = Object)]
    pub spec: Value,
    /// Its content hash.
    pub spec_sha256: String,
    /// `dsv_…`, in staging order.
    pub dataset_version_ids: Vec<String>,
    /// Creator.
    pub created_by: String,
    /// Created.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub created_at: OffsetDateTime,
}

/// Training data that overlaps a suite's data.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = EvalContamination)]
pub struct Contamination {
    /// The training dataset version, `dsv_…`.
    pub training_dataset_version_id: String,
    /// The suite's dataset version, `dsv_…`.
    pub eval_dataset_version_id: String,
    /// Share of the suite's items that also appear in the training data (0–1).
    pub overlap_ratio: f64,
}

/// A suite.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = EvalSuite)]
pub struct SuiteView {
    /// `evs_…`.
    pub id: String,
    /// `prj_…`.
    pub project_id: String,
    /// Name.
    pub name: String,
    /// Description.
    pub description: String,
    /// Aggregates only.
    pub sealed: bool,
    /// This suite is unavailable for new runs and versions.
    pub archived: bool,
    /// Promotion decisions that used its results; many uses risk tuning to the test set.
    pub reuse_count: i64,
    /// Versions, newest first.
    pub versions: Vec<VersionView>,
    /// This project's training data that overlaps the latest version's datasets.
    pub contamination: Vec<Contamination>,
    /// Creator.
    pub created_by: String,
    /// Created.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub created_at: OffsetDateTime,
}

/// `POST /projects/{prj}/evaluations` (send `Idempotency-Key` to make retries safe).
#[derive(Debug, Clone, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = EvaluationCreateRequest)]
pub struct CreateEvaluation {
    /// `evsv_…`.
    pub suite_version_id: String,
    /// The model version to evaluate (`mv_…`); give this or `checkpoint_id`.
    #[serde(default)]
    pub model_version_id: Option<String>,
    /// A COMMITTED checkpoint of a run in this project (`ckpt_…`).
    #[serde(default)]
    pub checkpoint_id: Option<String>,
    /// An earlier evaluation of the same suite version to compare with (`evr_…`).
    #[serde(default)]
    pub baseline_evaluation_id: Option<String>,
    /// Model version to evaluate as the baseline if none is available yet.
    pub baseline_model_version_id: Option<String>,
    /// Checkpoint to evaluate as the baseline if none is available yet.
    pub baseline_checkpoint_id: Option<String>,
    /// The run's name; a default names the suite.
    #[serde(default)]
    pub name: Option<String>,
    /// Run on one GPU (default) or on CPU only.
    #[serde(default = "yes")]
    pub use_gpu: bool,
    /// Higher runs first, −1000 to 1000.
    #[serde(default)]
    pub priority: i32,
}

const fn yes() -> bool {
    true
}

/// One aggregate result.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = EvaluationResult)]
pub struct ResultView {
    /// Task id.
    pub task: String,
    /// Metric.
    pub metric: String,
    /// Mean over items.
    pub value: f64,
    /// 95% bootstrap interval, low end.
    pub ci_lo: f64,
    /// 95% bootstrap interval, high end.
    pub ci_hi: f64,
    /// Items scored.
    pub n: i32,
    /// The task's primary metric.
    pub primary: bool,
    /// Higher is better (false for losses).
    pub higher_is_better: bool,
}

/// What was evaluated.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = EvaluationSubject)]
pub struct Subject {
    /// `model_version` or `checkpoint`.
    pub kind: String,
    /// `mv_…` (the checkpoint's base for checkpoints).
    pub model_version_id: String,
    /// `ckpt_…`.
    pub checkpoint_id: Option<String>,
}

/// An evaluation.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = Evaluation)]
pub struct EvaluationView {
    /// `evr_…`.
    pub id: String,
    /// `prj_…`.
    pub project_id: String,
    /// The EVAL run, `run_…`.
    pub run_id: String,
    /// Its job, `job_…`.
    pub job_id: String,
    /// The job's state (QUEUED, RUNNING, …).
    pub job_state: String,
    /// `evs_…`.
    pub suite_id: String,
    /// `evsv_…`.
    pub suite_version_id: String,
    /// The suite's name.
    pub suite_name: String,
    /// The version's seq.
    pub suite_seq: i32,
    /// What was evaluated.
    pub subject: Subject,
    /// `evr_…` to compare with.
    pub baseline_evaluation_id: Option<String>,
    /// PENDING, READY or FAILED.
    pub state: String,
    /// Why it failed: `{code?, message}`.
    #[schema(value_type = Option<Object>)]
    pub state_reason: Option<Value>,
    /// Plain warnings, like `contaminated_eval` (training data overlaps the suite's data).
    #[schema(value_type = Vec<Object>)]
    pub warnings: Value,
    /// Aggregates with 95% intervals (READY only).
    pub results: Vec<ResultView>,
    /// Aggregates only (sealed suite).
    pub sealed: bool,
    /// Creator.
    pub created_by: String,
    /// Created.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub created_at: OffsetDateTime,
    /// Finished.
    #[serde(with = "time::serde::rfc3339::option")]
    #[schema(value_type = Option<String>, format = DateTime)]
    pub finished_at: Option<OffsetDateTime>,
}

/// Filters of `GET /projects/{prj}/evaluations`.
#[derive(Debug, Clone, Default, Deserialize, IntoParams)]
#[into_params(parameter_in = Query)]
pub struct EvaluationFilter {
    /// Only this suite (`evs_…`).
    pub suite: Option<String>,
    /// Only this model version (`mv_…`).
    pub model_version: Option<String>,
    /// Only this checkpoint (`ckpt_…`).
    pub checkpoint: Option<String>,
    /// Only evaluations of this run (`run_…`): the EVAL run itself, or of its checkpoints and
    /// of model versions promoted from them.
    pub run: Option<String>,
}

/// Filter of `GET /evaluations/{evr}/samples`.
#[derive(Debug, Clone, Default, Deserialize, IntoParams)]
#[into_params(parameter_in = Query)]
pub struct SampleFilter {
    /// Only this task.
    pub task: Option<String>,
}

/// One item's result.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = EvaluationSample)]
pub struct SampleView {
    /// Task id.
    pub task: String,
    /// Item id.
    pub sample_id: String,
    /// Position in the task.
    pub position: i32,
    /// Input.
    pub input: String,
    /// Reference.
    pub reference: Option<String>,
    /// The model's answer or chosen option.
    pub prediction: String,
    /// `{metric: value}`.
    #[schema(value_type = Object)]
    pub scores: Value,
}

/// `POST /evaluations:compare`.
#[derive(Debug, Clone, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = EvaluationCompareRequest)]
pub struct CompareRequest {
    /// The candidate, `evr_…`.
    pub candidate_evaluation_id: String,
    /// The baseline, `evr_…` (same suite version).
    pub baseline_evaluation_id: String,
}

/// One metric's paired comparison.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = EvaluationCompareRow)]
pub struct CompareRow {
    /// Task.
    pub task: String,
    /// Metric.
    pub metric: String,
    /// The task's primary metric.
    pub primary: bool,
    /// Higher is better.
    pub higher_is_better: bool,
    /// Items in both.
    pub n_paired: usize,
    /// Items only the candidate has.
    pub unpaired_candidate: usize,
    /// Items only the baseline has.
    pub unpaired_baseline: usize,
    /// Candidate mean over paired items.
    pub candidate: f64,
    /// Baseline mean over paired items.
    pub baseline: f64,
    /// Mean change (candidate − baseline).
    pub delta: f64,
    /// 95% bootstrap interval of the change, low end.
    pub delta_ci_lo: f64,
    /// High end.
    pub delta_ci_hi: f64,
    /// better, worse or inconclusive.
    pub verdict: Verdict,
    /// Why, in plain words.
    pub reason: String,
}

/// A paired comparison.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = EvaluationComparison)]
pub struct Comparison {
    /// `evr_…`.
    pub candidate_evaluation_id: String,
    /// `evr_…`.
    pub baseline_evaluation_id: String,
    /// `evsv_…`.
    pub suite_version_id: String,
    /// `multiple_comparisons` when more than 5 metrics are compared (no correction applied).
    pub caution: Option<String>,
    /// Per task and metric.
    pub rows: Vec<CompareRow>,
}

#[derive(OpenApi)]
#[openapi(
    paths(list_suites, create_suite, get_suite, update_suite, archive_suite, create_version, get_version,
          list_evaluations, start, get_evaluation, get_results, list_samples, compare),
    components(schemas(CreateSuite, UpdateSuite, CreateVersion, VersionView, Contamination, SuiteView,
        CreateEvaluation, ResultView, Subject, EvaluationView, SampleView, CompareRequest,
        CompareRow, Comparison, Verdict, SuiteSpec, spec::Task, spec::Metric, spec::Generation,
        spec::Limits, spec::Provider, spec::Output)),
    tags((name = "evaluations", description = "Evaluation Lab: suites, evaluations and results."))
)]
struct Doc;

/// The module's OpenAPI document.
pub fn openapi() -> utoipa::openapi::OpenApi {
    let mut doc = Doc::openapi();
    doc.merge(super::benchmarks::api::openapi());
    doc
}

/// The routes. `chains` is the run submit chain (`None`: starting evaluations answers 503).
pub fn routes(db: Db, config: EvalsConfig, chains: Option<Chains>) -> Router<AppState> {
    let projects = Projects::registered(&db);
    Router::new()
        .route(
            "/projects/{prj}/eval-suites",
            get(list_suites).post(create_suite),
        )
        .route(
            "/eval-suites/{evs}",
            get(get_suite).patch(update_suite).delete(archive_suite),
        )
        .route("/eval-suites/{evs}/versions", post(create_version))
        .route("/eval-suite-versions/{evsv}", get(get_version))
        .route(
            "/projects/{prj}/evaluations",
            get(list_evaluations).post(start),
        )
        .route("/evaluations/{evr}", get(get_evaluation))
        .route("/evaluations/{evr}/results", get(get_results))
        .route("/evaluations/{evr}/samples", get(list_samples))
        .route("/evaluations:compare", post(compare))
        .merge(super::benchmarks::api::routes())
        .layer(axum::middleware::from_fn(super::render))
        .layer(axum::middleware::from_fn(
            crate::modules::jobs::error::render,
        ))
        .layer(Extension(Ctx {
            db,
            config,
            projects,
            chains,
        }))
}

pub(crate) fn body<T: for<'de> Deserialize<'de>>(bytes: &Bytes) -> Result<T, EvalsError> {
    let bad = |m: String| EvalsError::from(ApiError::new(ErrorCode::FieldValue, m));
    let raw: Value =
        serde_json::from_slice(bytes).map_err(|e| bad(format!("The body is not JSON: {e}.")))?;
    scope::no_nul(&raw)?;
    serde_json::from_value(raw).map_err(|e| bad(format!("The body could not be read: {e}.")))
}

pub(crate) fn field(path: &str, message: impl Into<String>, hint: impl Into<String>) -> FieldError {
    FieldError::new(path, ErrorCode::FieldValue, message, hint)
}

fn suite_resource(org: Uuid, project: Uuid, suite: Option<Uuid>) -> crate::seams::Resource {
    scope::resource(
        "evaluation",
        suite.map(|s| ids::text(ids::SUITE, s)),
        org,
        project,
    )
}

pub(crate) async fn project_scope(
    state: &AppState,
    ctx: &RequestContext,
    c: &Ctx,
    prj: &str,
    action: &str,
) -> Result<(Uuid, Uuid), EvalsError> {
    let project: ProjectId = scope::parse_id(prj, "project")?;
    let org = c.projects.org_for(ctx, project).await?;
    scope::authorize(
        state,
        ctx,
        action,
        &suite_resource(org, project.as_uuid(), None),
    )
    .await?;
    Ok((org, project.as_uuid()))
}

async fn read_suite(
    state: &AppState,
    ctx: &RequestContext,
    c: &Ctx,
    evs: &str,
    action: &str,
) -> Result<SuiteRow, EvalsError> {
    let s = match ids::parse(ids::SUITE, evs) {
        Some(id) => store::suite(&c.db, id).await?,
        None => None,
    }
    .ok_or_else(|| JobsError::not_found("evaluation suite"))?;
    scope::authorize(
        state,
        ctx,
        action,
        &suite_resource(s.org_id, s.project_id, Some(s.id)),
    )
    .await?;
    Ok(s)
}

async fn read_evaluation(
    state: &AppState,
    ctx: &RequestContext,
    c: &Ctx,
    evr: &str,
) -> Result<EvaluationRow, EvalsError> {
    let e = match evr.parse::<EvaluationId>() {
        Ok(id) => store::evaluation(&c.db, id.as_uuid()).await?,
        Err(_) => None,
    }
    .ok_or_else(|| JobsError::not_found("evaluation"))?;
    let res = scope::resource("evaluation", Some(evr.to_owned()), e.org_id, e.project_id);
    scope::authorize(state, ctx, "evaluations.read", &res).await?;
    Ok(e)
}

fn version_view(v: &VersionRow) -> VersionView {
    VersionView {
        id: ids::text(ids::SUITE_VERSION, v.id),
        suite_id: ids::text(ids::SUITE, v.suite_id),
        seq: v.seq,
        spec: v.spec.clone(),
        spec_sha256: v.spec_sha256.clone(),
        dataset_version_ids: v
            .dataset_version_ids
            .iter()
            .map(|d| DatasetVersionId::from_uuid(*d).to_string())
            .collect(),
        created_by: v.created_by.clone(),
        created_at: v.created_at,
    }
}

async fn suite_view(c: &Ctx, s: &SuiteRow) -> Result<SuiteView, EvalsError> {
    let versions = store::versions(&c.db, s.id).await?;
    let contamination = match versions.first() {
        Some(v) => store::contamination(&c.db, (s.org_id, s.project_id), &v.dataset_version_ids)
            .await?
            .into_iter()
            .map(|(t, e, r)| Contamination {
                training_dataset_version_id: DatasetVersionId::from_uuid(t).to_string(),
                eval_dataset_version_id: DatasetVersionId::from_uuid(e).to_string(),
                overlap_ratio: r,
            })
            .collect(),
        None => Vec::new(),
    };
    Ok(SuiteView {
        id: ids::text(ids::SUITE, s.id),
        project_id: ProjectId::from_uuid(s.project_id).to_string(),
        name: s.name.clone(),
        description: s.description.clone(),
        sealed: s.sealed,
        archived: s.archived,
        reuse_count: s.reuse_count,
        versions: versions.iter().map(version_view).collect(),
        contamination,
        created_by: s.created_by.clone(),
        created_at: s.created_at,
    })
}

/// Checks `spec` and its datasets (READY `eval.v1` versions of the project).
async fn check_spec(
    c: &Ctx,
    (org, project): (Uuid, Uuid),
    spec: &SuiteSpec,
) -> Result<(), EvalsError> {
    let mut problems = spec::problems(
        spec,
        "/spec",
        c.config.max_tasks,
        c.config.max_samples_per_task,
    );
    if problems.is_empty() {
        let datasets: Vec<Uuid> = spec.datasets().iter().map(|d| d.as_uuid()).collect();
        let bad = store::unusable_datasets(&c.db, (org, project), &datasets).await?;
        let benches = spec.benchmarks();
        let bad_benches =
            super::benchmarks::store::unusable(&c.db, (org, project), &benches).await?;
        for (i, t) in spec.tasks.iter().enumerate() {
            let suite_invalid = |path: String, why: String, hint: &str| {
                let mut e = field(&path, why, hint);
                e.code = codes::SUITE_INVALID.to_string();
                e
            };
            let id = t
                .dataset_version_id
                .as_deref()
                .and_then(|d| d.parse::<DatasetVersionId>().ok())
                .map(|d| d.as_uuid());
            if let Some((_, why)) = bad.iter().find(|(d, _)| Some(*d) == id) {
                problems.push(suite_invalid(
                    format!("/spec/tasks/{i}/dataset_version_id"),
                    why.clone(),
                    "Pick a READY eval.v1 dataset version of this project.",
                ));
            }
            let bench = t
                .benchmark_version_id
                .as_deref()
                .and_then(|b| ids::parse(ids::BENCHMARK_VERSION, b));
            if let Some(b) = bench {
                if let Some((_, why)) = bad_benches.iter().find(|(x, _)| *x == b) {
                    let mut e = suite_invalid(
                        format!("/spec/tasks/{i}/benchmark_version_id"),
                        format!("{}{}.", why[..1].to_uppercase(), &why[1..]),
                        "Pick a READY benchmark version of this project.",
                    );
                    e.code = codes::BENCHMARK_NOT_READY.to_string();
                    problems.push(e);
                } else if let Some(v) = super::benchmarks::store::version(&c.db, b).await? {
                    let resolved = v.resolved();
                    let output = resolved.as_ref().map(|r| r.output.provider());
                    if output.is_some_and(|(p, o)| (p, o) != (t.provider, t.output)) {
                        problems.push(suite_invalid(
                            format!("/spec/tasks/{i}/provider"),
                            "This benchmark asks for answers another way.".into(),
                            "Use provider `custom` for written answers, `lmeval` with `multiple_choice` for choices.",
                        ));
                    }
                    if t.metrics.iter().any(|m| m.name == "script") && !v.has_script {
                        problems.push(suite_invalid(
                            format!("/spec/tasks/{i}/metrics"),
                            "This benchmark version has no scoring script.".into(),
                            "Remove the `script` metric, or add a version with a script.",
                        ));
                    }
                }
            }
            for (j, m) in t.metrics.iter().enumerate() {
                let Some(rwdv) = (m.name == "reward")
                    .then(|| m.params.get("reward_version_id").and_then(Value::as_str))
                    .flatten()
                    .and_then(|r| r.parse::<mrl_domain::ids::RewardVersionId>().ok())
                else {
                    continue;
                };
                let found = crate::modules::rewards::store::version(&c.db, rwdv.as_uuid())
                    .await
                    .map_err(|e| JobsError::from(sqlx::Error::Protocol(e.to_string())))?
                    .filter(|v| v.org_id == org && v.project_id == project);
                if !found.is_some_and(|v| v.state == "PUBLISHED") {
                    problems.push(suite_invalid(
                        format!("/spec/tasks/{i}/metrics/{j}/params/reward_version_id"),
                        "Pick a published reward version of this project.".into(),
                        "Publish the reward version first.",
                    ));
                }
            }
        }
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(EvalsError::fields(problems))
    }
}

#[utoipa::path(get, path = "/projects/{prj}/eval-suites", tag = "evaluations", operation_id = "list_eval_suites",
    params(("prj" = String, Path, description = "Project id, `prj_…`."), PageQuery),
    responses((status = 200, description = "The project's suites, by name.", body = Page<SuiteView>),
              (status = 404, description = "No such project.", body = crate::error::Problem)))]
async fn list_suites(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    Query(q): Query<PageQuery>,
) -> Result<Json<Page<SuiteView>>, EvalsError> {
    let scope_ids = project_scope(&state, &ctx, &c, &prj, "evaluations.read").await?;
    let page = q.resolve()?;
    let rows = store::suites(&c.db, scope_ids, page.after.as_deref(), page.fetch() as i64).await?;
    let (rows, next_cursor) = scope::cut(rows, &page, |s| s.name.clone());
    let mut items = Vec::with_capacity(rows.len());
    for s in &rows {
        items.push(suite_view(&c, s).await?);
    }
    Ok(Json(Page { items, next_cursor }))
}

#[utoipa::path(post, path = "/projects/{prj}/eval-suites", tag = "evaluations", operation_id = "create_eval_suite",
    params(("prj" = String, Path, description = "Project id, `prj_…`.")),
    request_body = CreateSuite,
    responses((status = 201, description = "The suite with its first version.", body = SuiteView),
              (status = 404, description = "No such project.", body = crate::error::Problem),
              (status = 409, description = "The name is taken (MRL-CONFLICT-320).", body = crate::error::Problem),
              (status = 422, description = "The spec needs a change (MRL-VAL-320).", body = crate::error::Problem)))]
async fn create_suite(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    let (org, project) = project_scope(&state, &ctx, &c, &prj, "evaluations.run").await?;
    let req: CreateSuite = body(&raw)?;
    let mut problems = Vec::new();
    if !spec::valid_name(&req.name, 100) {
        problems.push(field(
            "/name",
            "Use 1–100 lowercase letters, digits, dots, dashes or underscores.",
            "Like `domain-qa`.",
        ));
    }
    if req.description.chars().count() > 2000 {
        problems.push(field(
            "/description",
            "Use at most 2000 characters.",
            "Shorten the description.",
        ));
    }
    if !problems.is_empty() {
        return Err(EvalsError::fields(problems));
    }
    check_spec(&c, (org, project), &req.spec).await?;
    let mut tx = c.db.begin().await?;
    let suite: Option<SuiteRow> = sqlx::query_as(
        "INSERT INTO eval_suites (id, org_id, project_id, name, description, sealed, created_by)
         VALUES ($1, $2, $3, $4, $5, $6, $7) ON CONFLICT (org_id, project_id, name) DO NOTHING
         RETURNING *",
    )
    .bind(Uuid::now_v7())
    .bind(org)
    .bind(project)
    .bind(&req.name)
    .bind(&req.description)
    .bind(req.sealed)
    .bind(&ctx.principal.id)
    .fetch_optional(&mut *tx)
    .await?;
    let Some(suite) = suite else {
        return Err(EvalsError::problem(
            codes::SUITE_NAME_TAKEN,
            StatusCode::CONFLICT,
            format!("This project already has a suite called `{}`.", req.name),
        ));
    };
    store::add_version(&mut tx, &suite, &req.spec, &ctx.principal.id).await?;
    scope::audit(
        &mut tx,
        &state,
        &ctx,
        (org, project),
        "evaluations.suite_create",
        ids::text(ids::SUITE, suite.id),
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok((StatusCode::CREATED, Json(suite_view(&c, &suite).await?)).into_response())
}

#[utoipa::path(get, path = "/eval-suites/{evs}", tag = "evaluations", operation_id = "get_eval_suite",
    params(("evs" = String, Path, description = "Suite id, `evs_…`.")),
    responses((status = 200, description = "The suite with its versions.", body = SuiteView),
              (status = 404, description = "No such suite.", body = crate::error::Problem)))]
async fn get_suite(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(evs): Path<String>,
) -> Result<Json<SuiteView>, EvalsError> {
    let s = read_suite(&state, &ctx, &c, &evs, "evaluations.read").await?;
    Ok(Json(suite_view(&c, &s).await?))
}

#[utoipa::path(patch, path = "/eval-suites/{evs}", tag = "evaluations", operation_id = "update_eval_suite",
    params(("evs" = String, Path, description = "Suite id.")), request_body = UpdateSuite,
    responses((status = 200, description = "Updated suite.", body = SuiteView),
              (status = 404, description = "No such suite.", body = crate::error::Problem)))]
async fn update_suite(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(evs): Path<String>,
    raw: Bytes,
) -> Result<Json<SuiteView>, EvalsError> {
    let old = read_suite(&state, &ctx, &c, &evs, "evaluations.run").await?;
    let req: UpdateSuite = body(&raw)?;
    if req
        .name
        .as_ref()
        .is_some_and(|name| !spec::valid_name(name, 100))
    {
        return Err(EvalsError::fields(vec![field(
            "/name",
            "Use 1–100 lowercase letters, digits, dots, dashes or underscores.",
            "Like domain-qa.",
        )]));
    }
    if req
        .description
        .as_ref()
        .is_some_and(|description| description.chars().count() > 2000)
    {
        return Err(EvalsError::fields(vec![field(
            "/description",
            "Use at most 2000 characters.",
            "Shorten the description.",
        )]));
    }
    let mut tx = c.db.begin().await?;
    let row = sqlx::query_as(
        "UPDATE eval_suites SET name = COALESCE($2, name), description = COALESCE($3, description)
          WHERE id = $1 AND org_id = $4 AND project_id = $5 RETURNING *",
    )
    .bind(old.id)
    .bind(req.name)
    .bind(req.description)
    .bind(old.org_id)
    .bind(old.project_id)
    .fetch_optional(&mut *tx)
    .await
    .map_err(|e| {
        let e = JobsError::from(e);
        if e.is_unique_violation("eval_suites_org_id_project_id_name_key") {
            EvalsError::problem(
                codes::SUITE_NAME_TAKEN,
                StatusCode::CONFLICT,
                "This project already has a suite with that name.",
            )
        } else {
            e.into()
        }
    })?
    .ok_or_else(|| JobsError::not_found("evaluation suite"))?;
    scope::audit(
        &mut tx,
        &state,
        &ctx,
        (old.org_id, old.project_id),
        "evaluations.suite_update",
        evs,
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok(Json(suite_view(&c, &row).await?))
}

#[utoipa::path(delete, path = "/eval-suites/{evs}", tag = "evaluations", operation_id = "archive_eval_suite",
    params(("evs" = String, Path, description = "Suite id.")),
    responses((status = 204, description = "Archived. Existing evaluations remain readable."),
              (status = 404, description = "No such suite.", body = crate::error::Problem)))]
async fn archive_suite(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(evs): Path<String>,
) -> Result<StatusCode, EvalsError> {
    let suite = read_suite(&state, &ctx, &c, &evs, "evaluations.run").await?;
    let mut tx = c.db.begin().await?;
    let changed = sqlx::query(
        "UPDATE eval_suites SET archived = true WHERE id = $1 AND org_id = $2
          AND project_id = $3 AND NOT archived",
    )
    .bind(suite.id)
    .bind(suite.org_id)
    .bind(suite.project_id)
    .execute(&mut *tx)
    .await?;
    if changed.rows_affected() != 0 {
        scope::audit(
            &mut tx,
            &state,
            &ctx,
            (suite.org_id, suite.project_id),
            "evaluations.suite_archive",
            evs,
        )
        .await?;
    }
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok(StatusCode::NO_CONTENT)
}

#[utoipa::path(post, path = "/eval-suites/{evs}/versions", tag = "evaluations", operation_id = "create_eval_suite_version",
    params(("evs" = String, Path, description = "Suite id, `evs_…`.")),
    request_body = CreateVersion,
    responses((status = 201, description = "A new version.", body = VersionView),
              (status = 200, description = "A version with the same spec exists; that version.", body = VersionView),
              (status = 404, description = "No such suite.", body = crate::error::Problem),
              (status = 422, description = "The spec needs a change (MRL-VAL-320).", body = crate::error::Problem)))]
async fn create_version(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(evs): Path<String>,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    let s = read_suite(&state, &ctx, &c, &evs, "evaluations.run").await?;
    let req: CreateVersion = body(&raw)?;
    if s.archived {
        return Err(EvalsError::problem(
            codes::SUBJECT_UNUSABLE,
            StatusCode::CONFLICT,
            "This evaluation suite is archived.",
        ));
    }
    check_spec(&c, (s.org_id, s.project_id), &req.spec).await?;
    let mut tx = c.db.begin().await?;
    let archived: bool =
        sqlx::query_scalar("SELECT archived FROM eval_suites WHERE id = $1 FOR UPDATE")
            .bind(s.id)
            .fetch_one(&mut *tx)
            .await?;
    if archived {
        return Err(EvalsError::problem(
            codes::SUBJECT_UNUSABLE,
            StatusCode::CONFLICT,
            "This evaluation suite is archived.",
        ));
    }
    let (v, created) = store::add_version(&mut tx, &s, &req.spec, &ctx.principal.id).await?;
    if !created {
        drop(tx);
        return Ok((StatusCode::OK, Json(version_view(&v))).into_response());
    }
    scope::audit(
        &mut tx,
        &state,
        &ctx,
        (s.org_id, s.project_id),
        "evaluations.suite_version_create",
        ids::text(ids::SUITE_VERSION, v.id),
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok((StatusCode::CREATED, Json(version_view(&v))).into_response())
}

#[utoipa::path(get, path = "/eval-suite-versions/{evsv}", tag = "evaluations", operation_id = "get_eval_suite_version",
    params(("evsv" = String, Path, description = "Suite version id, `evsv_…`.")),
    responses((status = 200, description = "The version.", body = VersionView),
              (status = 404, description = "No such version.", body = crate::error::Problem)))]
async fn get_version(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(evsv): Path<String>,
) -> Result<Json<VersionView>, EvalsError> {
    let v = match ids::parse(ids::SUITE_VERSION, &evsv) {
        Some(id) => store::version(&c.db, id).await?,
        None => None,
    }
    .ok_or_else(|| JobsError::not_found("suite version"))?;
    scope::authorize(
        &state,
        &ctx,
        "evaluations.read",
        &suite_resource(v.org_id, v.project_id, Some(v.suite_id)),
    )
    .await?;
    Ok(Json(version_view(&v)))
}

async fn evaluation_view(c: &Ctx, e: &EvaluationRow) -> Result<EvaluationView, EvalsError> {
    let version = store::version(&c.db, e.suite_version_id)
        .await?
        .ok_or_else(|| JobsError::not_found("suite version"))?;
    let suite = store::suite(&c.db, version.suite_id)
        .await?
        .ok_or_else(|| JobsError::not_found("evaluation suite"))?;
    let spec = version.spec();
    let better = |task: &str, metric: &str| {
        spec.as_ref()
            .and_then(|s| s.tasks.iter().find(|t| t.id == task))
            .and_then(|t| t.metrics.iter().find(|m| m.name == metric))
            .is_none_or(spec::higher_is_better)
    };
    let results = store::results(&c.db, e.id).await?;
    Ok(EvaluationView {
        id: EvaluationId::from_uuid(e.id).to_string(),
        project_id: ProjectId::from_uuid(e.project_id).to_string(),
        run_id: RunId::from_uuid(e.run_id).to_string(),
        job_id: JobId::from_uuid(e.job_id).to_string(),
        job_state: e.job_state.clone(),
        suite_id: ids::text(ids::SUITE, suite.id),
        suite_version_id: ids::text(ids::SUITE_VERSION, version.id),
        suite_name: suite.name.clone(),
        suite_seq: version.seq,
        subject: Subject {
            kind: e.subject_kind.clone(),
            model_version_id: ModelVersionId::from_uuid(e.model_version_id).to_string(),
            checkpoint_id: e
                .checkpoint_id
                .map(|k| CheckpointId::from_uuid(k).to_string()),
        },
        baseline_evaluation_id: e
            .baseline_evaluation_id
            .map(|b| EvaluationId::from_uuid(b).to_string()),
        state: e.state.clone(),
        state_reason: e.state_reason.clone(),
        warnings: e.warnings.clone(),
        results: results
            .iter()
            .map(|r: &ResultRow| ResultView {
                task: r.task.clone(),
                metric: r.metric.clone(),
                value: r.value,
                ci_lo: r.ci_lo,
                ci_hi: r.ci_hi,
                n: r.n,
                primary: r.is_primary,
                higher_is_better: better(&r.task, &r.metric),
            })
            .collect(),
        sealed: suite.sealed,
        created_by: e.created_by.clone(),
        created_at: e.created_at,
        finished_at: e.finished_at,
    })
}

#[utoipa::path(get, path = "/projects/{prj}/evaluations", tag = "evaluations", operation_id = "list_evaluations",
    params(("prj" = String, Path, description = "Project id, `prj_…`."), EvaluationFilter, PageQuery),
    responses((status = 200, description = "The project's evaluations, newest first.", body = Page<EvaluationView>),
              (status = 404, description = "No such project.", body = crate::error::Problem)))]
async fn list_evaluations(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    Query(f): Query<EvaluationFilter>,
    Query(q): Query<PageQuery>,
) -> Result<Json<Page<EvaluationView>>, EvalsError> {
    let scope_ids = project_scope(&state, &ctx, &c, &prj, "evaluations.read").await?;
    let page = q.resolve()?;
    let after = scope::after::<EvaluationId>(&page, |e| e.as_uuid())?;
    let bad = |what: &str| {
        EvalsError::from(ApiError::new(
            ErrorCode::FieldValue,
            format!("The {what} filter is not an id of that kind."),
        ))
    };
    let filter = store::Filter {
        suite: f
            .suite
            .as_deref()
            .map(|s| ids::parse(ids::SUITE, s).ok_or_else(|| bad("suite")))
            .transpose()?,
        model_version: f
            .model_version
            .as_deref()
            .map(|s| {
                s.parse::<ModelVersionId>()
                    .map(|m| m.as_uuid())
                    .map_err(|_| bad("model_version"))
            })
            .transpose()?,
        checkpoint: f
            .checkpoint
            .as_deref()
            .map(|s| {
                s.parse::<CheckpointId>()
                    .map(|k| k.as_uuid())
                    .map_err(|_| bad("checkpoint"))
            })
            .transpose()?,
        run: f
            .run
            .as_deref()
            .map(|s| {
                s.parse::<mrl_domain::ids::RunId>()
                    .map(|r| r.as_uuid())
                    .map_err(|_| bad("run"))
            })
            .transpose()?,
    };
    let rows = store::evaluations(&c.db, scope_ids, &filter, after, page.fetch() as i64).await?;
    let (rows, next_cursor) =
        scope::cut(rows, &page, |e| EvaluationId::from_uuid(e.id).to_string());
    let mut items = Vec::with_capacity(rows.len());
    for e in &rows {
        items.push(evaluation_view(&c, e).await?);
    }
    Ok(Json(Page { items, next_cursor }))
}

/// `POST /projects/{prj}/evaluations`: builds an EVAL run submission and hands it to the run
/// submit (same checks, idempotency and audit); the evaluation is saved with the run.
#[utoipa::path(post, path = "/projects/{prj}/evaluations", tag = "evaluations", operation_id = "start_evaluation",
    params(("prj" = String, Path, description = "Project id, `prj_…`."),
           ("Idempotency-Key" = Option<String>, Header, description = "A new random value per evaluation; a retry with the same key returns the same evaluation. Without one, every request starts a new evaluation.")),
    request_body = CreateEvaluation,
    responses((status = 201, description = "The evaluation, with its run QUEUED (or REJECTED with the reasons).", body = EvaluationView),
              (status = 404, description = "No such project, suite version, model version or checkpoint.", body = crate::error::Problem),
              (status = 422, description = "The request needs a change.", body = crate::error::Problem)))]
async fn start(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    mut headers: HeaderMap,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    let (org, project) = project_scope(&state, &ctx, &c, &prj, "evaluations.run").await?;
    // Without a key every request starts a new evaluation; with one, a retry answers the same.
    if !headers.contains_key(&crate::http::idempotency::IDEMPOTENCY_KEY) {
        let key = format!("eval-{}", Uuid::now_v7());
        if let Ok(v) = axum::http::HeaderValue::from_str(&key) {
            headers.insert(crate::http::idempotency::IDEMPOTENCY_KEY.clone(), v);
        }
    }
    let req: CreateEvaluation = body(&raw)?;
    let key = headers
        .get(&crate::http::idempotency::IDEMPOTENCY_KEY)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
        .ok_or_else(|| ApiError::new(ErrorCode::FieldValue, "Use an ASCII idempotency key."))?;
    use sha2::{Digest, Sha256};
    let fingerprint = Sha256::new()
        .chain_update(prj.as_bytes())
        .chain_update(b"\n")
        .chain_update(&raw)
        .finalize()
        .to_vec();
    project_scope(&state, &ctx, &c, &prj, "runs.submit").await?;
    // A dedicated connection releases the key on every exit, including cancellation.
    let mut guard = c.db.dedicated().await.map_err(JobsError::from)?;
    let locked: bool =
        sqlx::query_scalar("SELECT pg_try_advisory_lock(hashtextextended($1, 32004))")
            .bind(json!([org.to_string(), ctx.principal.id, key]).to_string())
            .fetch_one(&mut guard)
            .await?;
    if !locked {
        return Err(ApiError::new(
            ErrorCode::IdempotencyInProgress,
            "An evaluation with this key is still being submitted.",
        )
        .into());
    }
    if let Some(existing) =
        crate::modules::runs::api::find_by_key(&c.db, org, &ctx.principal.id, &key, &fingerprint)
            .await?
    {
        let response = crate::modules::runs::api::replay(&existing, &fingerprint)?;
        for checkpoint in [&req.checkpoint_id, &req.baseline_checkpoint_id]
            .into_iter()
            .flatten()
        {
            super::submission::checkpoint_model(&state, &ctx, &c.db, (org, project), checkpoint)
                .await?;
        }
        return evaluation_response(&c, response).await;
    }
    let chains = c.chains.clone().ok_or_else(|| {
        EvalsError::from(ApiError::new(
            ErrorCode::Unavailable,
            "Evaluations can't be started on this server yet.",
        ))
    })?;
    let version =
        ids::parse(ids::SUITE_VERSION, &req.suite_version_id).map(|id| store::version(&c.db, id));
    let version = match version {
        Some(f) => f.await?,
        None => None,
    }
    .filter(|v| v.org_id == org && v.project_id == project)
    .ok_or_else(|| JobsError::not_found("suite version"))?;
    let suite = store::suite(&c.db, version.suite_id)
        .await?
        .ok_or_else(|| JobsError::not_found("evaluation suite"))?;
    if suite.archived {
        return Err(EvalsError::problem(
            codes::SUBJECT_UNUSABLE,
            StatusCode::CONFLICT,
            "This evaluation suite is archived.",
        ));
    }
    let (model, checkpoint) = match (&req.model_version_id, &req.checkpoint_id) {
        (Some(mv), None) => (mv.clone(), None),
        (None, Some(ck)) => {
            let base = super::submission::checkpoint_model(&state, &ctx, &c.db, (org, project), ck)
                .await?;
            (
                ModelVersionId::from_uuid(base).to_string(),
                Some(ck.clone()),
            )
        }
        _ => {
            return Err(EvalsError::fields(vec![field(
                "/model_version_id",
                "Name what to evaluate: a model version or a checkpoint, not both.",
                "Give model_version_id (`mv_…`) or checkpoint_id (`ckpt_…`).",
            )]))
        }
    };
    let baseline_subject = match (
        &req.baseline_evaluation_id,
        &req.baseline_model_version_id,
        &req.baseline_checkpoint_id,
    ) {
        (None, Some(model), None) => Some(("model_version_id", model)),
        (None, None, Some(checkpoint)) => Some(("checkpoint_id", checkpoint)),
        (_, None, None) => None,
        _ => {
            return Err(EvalsError::fields(vec![field(
                "/baseline_evaluation_id",
                "Choose just one kind of baseline.",
                "Use an evaluation, model version or checkpoint.",
            )]))
        }
    };
    let mut baseline = req.baseline_evaluation_id.clone();
    if let Some((kind, subject)) = baseline_subject {
        let matches_candidate = match kind {
            "model_version_id" => checkpoint.is_none() && subject == &model,
            _ => checkpoint.as_ref() == Some(subject),
        };
        if matches_candidate {
            return Err(EvalsError::fields(vec![field(
                "/baseline_evaluation_id",
                "The baseline must be a different subject.",
                "Pick another model version or checkpoint.",
            )]));
        }
        let (baseline_model, baseline_checkpoint) = if kind == "model_version_id" {
            (
                Some(
                    scope::parse_id::<ModelVersionId>(subject, "baseline model version")?.as_uuid(),
                ),
                None,
            )
        } else {
            super::submission::checkpoint_model(&state, &ctx, &c.db, (org, project), subject)
                .await?;
            (
                None,
                Some(scope::parse_id::<CheckpointId>(subject, "baseline checkpoint")?.as_uuid()),
            )
        };
        let existing: Option<Uuid> = sqlx::query_scalar(
            "SELECT id FROM evaluations WHERE org_id = $1 AND project_id = $2 AND suite_version_id = $3
               AND (($4::uuid IS NOT NULL AND model_version_id = $4 AND checkpoint_id IS NULL) OR checkpoint_id = $5)
               AND state IN ('PENDING', 'SCORING', 'READY')
               ORDER BY (state = 'READY') DESC, id DESC LIMIT 1",
        ).bind(org).bind(project).bind(version.id).bind(baseline_model).bind(baseline_checkpoint)
         .fetch_optional(c.db.pool()).await?;
        baseline = Some(match existing {
            Some(id) => EvaluationId::from_uuid(id).to_string(),
            None => {
                let request = json!({
                    "suite_version_id": req.suite_version_id, kind: subject,
                    "name": "Evaluation baseline", "use_gpu": req.use_gpu,
                });
                let key = spec::canonical_sha256(&json!([
                    project.to_string(),
                    version.id.to_string(),
                    kind,
                    subject,
                    req.use_gpu
                ]));
                let mut baseline_headers = HeaderMap::new();
                if let Ok(value) =
                    axum::http::HeaderValue::from_str(&format!("eval-baseline-{key}"))
                {
                    baseline_headers
                        .insert(crate::http::idempotency::IDEMPOTENCY_KEY.clone(), value);
                }
                let response = Box::pin(start(
                    State(state.clone()),
                    Extension(c.clone()),
                    ctx.clone(),
                    Path(prj.clone()),
                    baseline_headers,
                    Bytes::from(request.to_string()),
                ))
                .await?;
                if !response.status().is_success() {
                    return Ok(response);
                }
                let data = to_bytes(response.into_body(), 1 << 20).await.map_err(|e| {
                    EvalsError::from(crate::seams::SeamError::new("evals", e.to_string()))
                })?;
                let evaluation: Value = serde_json::from_slice(&data).unwrap_or(Value::Null);
                evaluation["id"]
                    .as_str()
                    .ok_or_else(|| JobsError::not_found("baseline evaluation"))?
                    .to_owned()
            }
        });
    }
    let mut pin = json!({"suite_version_id": req.suite_version_id});
    if let Some(ck) = &checkpoint {
        pin["checkpoint_id"] = json!(ck);
    }
    if let Some(b) = &baseline {
        pin["baseline_evaluation_id"] = json!(b);
    }
    let name = req
        .name
        .clone()
        .unwrap_or_else(|| format!("eval {} v{}", suite.name, version.seq));
    let gpus = u32::from(req.use_gpu);
    let submission = json!({
        "name": name,
        "kind": "EVAL",
        "algorithm_id": super::submission::METHOD,
        "base_model_version_id": model,
        "config": {"eval": pin},
        "priority": req.priority,
        "resources": {"roles": [{"role": "trainer", "replicas": 1, "gpu_count": gpus,
            "cpu_millis": 2000, "mem_bytes": 8u64 << 30}]},
    });
    let res = crate::modules::runs::api::submit_keyed(
        &state,
        c.db.clone(),
        chains,
        c.projects.clone(),
        &ctx,
        &prj,
        crate::modules::runs::api::Keyed { key, fingerprint },
        submission.to_string().as_bytes(),
    )
    .await?;
    evaluation_response(&c, res).await
}

async fn evaluation_response(c: &Ctx, res: Response) -> Result<Response, EvalsError> {
    let status = res.status();
    if !status.is_success() {
        return Ok(res);
    }
    let replayed = res
        .headers()
        .get(crate::http::idempotency::REPLAYED)
        .cloned();
    let bytes = to_bytes(res.into_body(), 1 << 20)
        .await
        .map_err(|e| EvalsError::from(crate::seams::SeamError::new("evals", e.to_string())))?;
    let run: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let run = run["id"]
        .as_str()
        .and_then(|r| r.parse::<RunId>().ok())
        .ok_or_else(|| {
            EvalsError::from(crate::seams::SeamError::new(
                "evals",
                "the run submit answered without a run",
            ))
        })?;
    let e = store::evaluation_of_run(&c.db, run.as_uuid())
        .await?
        .ok_or_else(|| JobsError::not_found("evaluation"))?;
    let mut response = (status, Json(evaluation_view(c, &e).await?)).into_response();
    if let Some(value) = replayed {
        response
            .headers_mut()
            .insert(crate::http::idempotency::REPLAYED, value);
    }
    Ok(response)
}

#[utoipa::path(get, path = "/evaluations/{evr}", tag = "evaluations", operation_id = "get_evaluation",
    params(("evr" = String, Path, description = "Evaluation id, `evr_…`.")),
    responses((status = 200, description = "The evaluation with its results.", body = EvaluationView),
              (status = 404, description = "No such evaluation.", body = crate::error::Problem)))]
async fn get_evaluation(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(evr): Path<String>,
) -> Result<Json<EvaluationView>, EvalsError> {
    let e = read_evaluation(&state, &ctx, &c, &evr).await?;
    Ok(Json(evaluation_view(&c, &e).await?))
}

#[utoipa::path(get, path = "/evaluations/{evr}/results", tag = "evaluations", operation_id = "get_evaluation_results",
    params(("evr" = String, Path, description = "Evaluation id.")),
    responses((status = 200, description = "Aggregate results with confidence intervals.", body = Vec<ResultView>),
              (status = 404, description = "No such evaluation.", body = crate::error::Problem)))]
async fn get_results(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(evr): Path<String>,
) -> Result<Json<Vec<ResultView>>, EvalsError> {
    let evaluation = read_evaluation(&state, &ctx, &c, &evr).await?;
    Ok(Json(evaluation_view(&c, &evaluation).await?.results))
}

#[utoipa::path(get, path = "/evaluations/{evr}/samples", tag = "evaluations", operation_id = "list_evaluation_samples",
    params(("evr" = String, Path, description = "Evaluation id, `evr_…`."), SampleFilter, PageQuery),
    responses((status = 200, description = "Per-item results, by task and position.", body = Page<SampleView>),
              (status = 403, description = "The suite is sealed (MRL-PERM-320).", body = crate::error::Problem),
              (status = 404, description = "No such evaluation.", body = crate::error::Problem)))]
async fn list_samples(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(evr): Path<String>,
    Query(f): Query<SampleFilter>,
    Query(q): Query<PageQuery>,
) -> Result<Json<Page<SampleView>>, EvalsError> {
    let e = read_evaluation(&state, &ctx, &c, &evr).await?;
    let version = store::version(&c.db, e.suite_version_id)
        .await?
        .ok_or_else(|| JobsError::not_found("suite version"))?;
    let suite = store::suite(&c.db, version.suite_id)
        .await?
        .ok_or_else(|| JobsError::not_found("evaluation suite"))?;
    if suite.sealed {
        let res = scope::resource("evaluation", Some(evr.clone()), e.org_id, e.project_id);
        if !scope::allowed(&state, &ctx, "promotions.approve", &res).await? {
            return Err(EvalsError::problem(
                codes::SEALED,
                StatusCode::FORBIDDEN,
                "This suite is sealed: only people who approve promotions can see its items.",
            ));
        }
    }
    let page = q.resolve()?;
    let after = page.after.as_deref().map(|cursor| {
        let (t, p) = cursor.rsplit_once('\n').unwrap_or((cursor, "0"));
        (t.to_owned(), p.parse().unwrap_or(0))
    });
    let rows = store::samples(&c.db, e.id, f.task.as_deref(), after, page.fetch() as i64).await?;
    let (rows, next_cursor) = scope::cut(rows, &page, |s| format!("{}\n{}", s.task, s.position));
    Ok(Json(Page {
        items: rows
            .into_iter()
            .map(|s| SampleView {
                task: s.task,
                sample_id: s.sample_id,
                position: s.position,
                input: s.input,
                reference: s.reference,
                prediction: s.prediction,
                scores: s.scores,
            })
            .collect(),
        next_cursor,
    }))
}

/// Per-item values of every (task, metric) of an evaluation.
type Values = std::collections::BTreeMap<(String, String), Vec<(String, f64)>>;

async fn values(db: &Db, evaluation: Uuid) -> Result<Values, EvalsError> {
    let mut out = Values::new();
    for (task, sample, scores) in store::metric_values(db, evaluation).await? {
        if let Some(m) = scores.as_object() {
            for (metric, v) in m {
                if let Some(v) = v.as_f64() {
                    out.entry((task.clone(), metric.clone()))
                        .or_default()
                        .push((sample.clone(), v));
                }
            }
        }
    }
    Ok(out)
}

/// The paired comparison of two READY evaluations of one suite version.
pub async fn paired_rows(
    db: &Db,
    config: &EvalsConfig,
    candidate: &EvaluationRow,
    baseline: &EvaluationRow,
) -> Result<Vec<CompareRow>, EvalsError> {
    if candidate.suite_version_id != baseline.suite_version_id {
        return Err(EvalsError::problem(
            codes::NOT_COMPARABLE,
            StatusCode::CONFLICT,
            "The two evaluations ran different suite versions; items pair only within one version.",
        ));
    }
    if candidate.state != "READY" || baseline.state != "READY" {
        return Err(EvalsError::problem(
            codes::NOT_COMPARABLE,
            StatusCode::CONFLICT,
            "Both evaluations need results (READY) before they can be compared.",
        ));
    }
    let version = store::version(db, candidate.suite_version_id)
        .await?
        .ok_or_else(|| JobsError::not_found("suite version"))?;
    let spec = version.spec().ok_or_else(|| {
        EvalsError::from(crate::seams::SeamError::new(
            "evals",
            "the suite spec can't be read",
        ))
    })?;
    let (a, b) = (
        values(db, candidate.id).await?,
        values(db, baseline.id).await?,
    );
    let mut rows = Vec::new();
    for task in &spec.tasks {
        for m in &task.metrics {
            let key = (task.id.clone(), m.name.clone());
            let empty = Vec::new();
            let higher = spec::higher_is_better(m);
            let seed = stats::seed_of(&format!(
                "{}\n{}\n{}\n{}",
                EvaluationId::from_uuid(candidate.id),
                EvaluationId::from_uuid(baseline.id),
                task.id,
                m.name
            ));
            let p = stats::paired(
                a.get(&key).unwrap_or(&empty),
                b.get(&key).unwrap_or(&empty),
                higher,
                spec.min_paired as usize,
                config.bootstrap_resamples,
                seed,
            );
            rows.push(CompareRow {
                task: task.id.clone(),
                metric: m.name.clone(),
                primary: m.name == task.primary(),
                higher_is_better: higher,
                n_paired: p.n_paired,
                unpaired_candidate: p.unpaired_candidate,
                unpaired_baseline: p.unpaired_baseline,
                candidate: p.candidate,
                baseline: p.baseline,
                delta: p.delta.mean,
                delta_ci_lo: p.delta.lo,
                delta_ci_hi: p.delta.hi,
                verdict: p.verdict,
                reason: p.reason,
            });
        }
    }
    Ok(rows)
}

#[utoipa::path(post, path = "/evaluations:compare", tag = "evaluations", operation_id = "compare_evaluations",
    request_body = CompareRequest,
    responses((status = 200, description = "Paired change per task and metric, with 95% bootstrap intervals.", body = Comparison),
              (status = 404, description = "No such evaluation.", body = crate::error::Problem),
              (status = 409, description = "Different suite versions, or not READY (MRL-STATE-321).", body = crate::error::Problem)))]
async fn compare(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    raw: Bytes,
) -> Result<Json<Comparison>, EvalsError> {
    let req: CompareRequest = body(&raw)?;
    let candidate = read_evaluation(&state, &ctx, &c, &req.candidate_evaluation_id).await?;
    let baseline = read_evaluation(&state, &ctx, &c, &req.baseline_evaluation_id).await?;
    if candidate.id == baseline.id {
        return Err(EvalsError::fields(vec![field(
            "/baseline_evaluation_id",
            "Compare two different evaluations.",
            "Pick another evaluation of the same suite version.",
        )]));
    }
    let rows = paired_rows(&c.db, &c.config, &candidate, &baseline).await?;
    Ok(Json(Comparison {
        candidate_evaluation_id: EvaluationId::from_uuid(candidate.id).to_string(),
        baseline_evaluation_id: EvaluationId::from_uuid(baseline.id).to_string(),
        suite_version_id: ids::text(ids::SUITE_VERSION, candidate.suite_version_id),
        caution: (rows.len() > 5).then(|| "multiple_comparisons".to_owned()),
        rows,
    }))
}
