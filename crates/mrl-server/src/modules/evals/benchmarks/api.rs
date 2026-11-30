//! Benchmark routes under `/api/v1` (merged into the evals router). Every route authorizes on
//! the record's org and project; other orgs' records answer 404.
//!
//! | Route | Action |
//! |---|---|
//! | `GET/POST /projects/{prj}/benchmarks` | `evaluations.read` / `evaluations.run` |
//! | `GET /benchmarks/{bm}` | `evaluations.read` |
//! | `POST /benchmarks/{bm}/versions` | `evaluations.run` (+ `uploads.write` on each upload) |
//! | `GET /benchmark-versions/{bmv}` | `evaluations.read` |
//! | `POST /projects/{prj}/benchmark-previews` | `evaluations.run` (+ `uploads.write`) |
//! | `GET /benchmark-previews/{job}` | `evaluations.read` |

use super::store::{self, BenchmarkRow, VersionRow};
use super::{
    jobs, verifier, Mapping, Output, Source, Spec, IMPORT_KIND, IMPORT_REPORT, IMPORT_TASK,
};
use crate::app::AppState;
use crate::http::pagination::{Page, PageQuery};
use crate::modules::builtin::{self, BuiltinJob};
use crate::modules::evals::api::{body, field, project_scope, Ctx};
use crate::modules::evals::{codes, ids, spec, storage, EvalsError};
use crate::modules::jobs::{scope, JobsError};
use crate::seams::RequestContext;
use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Extension, Json, Router};
use mrl_domain::ids::{DatasetVersionId, JobId, ProjectId};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use time::OffsetDateTime;
use utoipa::ToSchema;
use uuid::Uuid;

/// `POST /projects/{prj}/benchmarks`.
#[derive(Debug, Clone, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = BenchmarkCreateRequest)]
pub struct CreateBenchmark {
    /// Unique in the project: lowercase letters, digits, `.`, `_`, `-` (1–100).
    pub name: String,
    /// What it measures.
    #[serde(default)]
    pub description: String,
}

/// `POST /projects/{prj}/benchmark-previews`.
#[derive(Debug, Clone, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = BenchmarkPreviewRequest)]
pub struct PreviewRequest {
    /// The source to read.
    pub source: Source,
    /// A mapping to try on the first rows.
    #[serde(default)]
    pub mapping: Option<Mapping>,
}

/// Training data that shares prompts with a benchmark version.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = BenchmarkContamination)]
pub struct ContaminationView {
    /// The training dataset version, `dsv_…`.
    pub training_dataset_version_id: String,
    /// Benchmark items whose prompt is also in the training data.
    pub overlapping_rows: i64,
    /// Their share of the benchmark (0–1).
    pub overlap_ratio: f64,
}

/// A benchmark version.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = BenchmarkVersion)]
pub struct VersionView {
    /// `bmv_…`.
    pub id: String,
    /// `bm_…`.
    pub benchmark_id: String,
    /// 1, 2, …
    pub seq: i32,
    /// IMPORTING, CHECKING (the 5-item trial run), READY or INVALID.
    pub state: String,
    /// Why INVALID: `{code, message, problems?}`.
    #[schema(value_type = Option<Object>)]
    pub state_reason: Option<Value>,
    /// What it was built from (`benchmark/v1`).
    #[schema(value_type = Object)]
    pub spec: Value,
    /// Content hash of the request and its uploads.
    pub spec_sha256: String,
    /// The mapping, scoring and output in effect.
    pub resolved: Option<super::Resolved>,
    /// Items.
    pub row_count: Option<i64>,
    /// The first mapped items.
    #[schema(value_type = Option<Object>)]
    pub preview: Option<Value>,
    /// The trial run's summary per metric.
    #[schema(value_type = Option<Object>)]
    pub dry_run: Option<Value>,
    /// It brings a scoring script.
    pub has_script: bool,
    /// Training data that shares prompts with it.
    pub contamination: Vec<ContaminationView>,
    /// Creator.
    pub created_by: String,
    /// Created.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub created_at: OffsetDateTime,
    /// When it became READY.
    #[serde(with = "time::serde::rfc3339::option")]
    #[schema(value_type = Option<String>, format = DateTime)]
    pub ready_at: Option<OffsetDateTime>,
}

/// A benchmark.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = Benchmark)]
pub struct BenchmarkView {
    /// `bm_…`.
    pub id: String,
    /// `prj_…`.
    pub project_id: String,
    /// Name.
    pub name: String,
    /// Description.
    pub description: String,
    /// Promotion decisions that used its results; past a few, consider a fresh test set.
    pub reuse_count: i64,
    /// Versions, newest first.
    pub versions: Vec<VersionView>,
    /// Creator.
    pub created_by: String,
    /// Created.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub created_at: OffsetDateTime,
}

/// A mapping preview.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = BenchmarkPreview)]
pub struct PreviewView {
    /// The preview job, `job_…`.
    pub id: String,
    /// The job's state (QUEUED … COMPLETED, FAILED).
    pub state: String,
    /// Why it failed.
    pub failure: Option<String>,
    /// When done: `{passed, columns, rows, suggested, mapped, resolved}` or `{passed: false,
    /// code, message}`.
    #[schema(value_type = Option<Object>)]
    pub report: Option<Value>,
}

#[derive(utoipa::OpenApi)]
#[openapi(
    paths(
        list_benchmarks,
        create_benchmark,
        get_benchmark,
        create_version,
        get_version,
        create_preview,
        get_preview
    ),
    components(schemas(
        CreateBenchmark,
        PreviewRequest,
        ContaminationView,
        VersionView,
        BenchmarkView,
        PreviewView,
        super::Source,
        super::Mapping,
        super::Output,
        super::Scoring,
        super::Spec,
        super::Resolved
    ))
)]
struct Doc;

/// The benchmark routes' OpenAPI document (merged into the evals module's).
pub fn openapi() -> utoipa::openapi::OpenApi {
    <Doc as utoipa::OpenApi>::openapi()
}

/// The routes, merged into the evals router.
pub fn routes() -> Router<AppState> {
    Router::new()
        .route(
            "/projects/{prj}/benchmarks",
            get(list_benchmarks).post(create_benchmark),
        )
        .route("/benchmarks/{bm}", get(get_benchmark))
        .route("/benchmarks/{bm}/versions", post(create_version))
        .route("/benchmark-versions/{bmv}", get(get_version))
        .route("/projects/{prj}/benchmark-previews", post(create_preview))
        .route("/benchmark-previews/{job}", get(get_preview))
}

fn resource(org: Uuid, project: Uuid, id: Option<String>) -> crate::seams::Resource {
    scope::resource("evaluation", id, org, project)
}

async fn read_benchmark(
    state: &AppState,
    ctx: &RequestContext,
    c: &Ctx,
    bm: &str,
    action: &str,
) -> Result<BenchmarkRow, EvalsError> {
    let b = match ids::parse(ids::BENCHMARK, bm) {
        Some(id) => store::benchmark(&c.db, id).await?,
        None => None,
    }
    .ok_or_else(|| JobsError::not_found("benchmark"))?;
    scope::authorize(
        state,
        ctx,
        action,
        &resource(b.org_id, b.project_id, Some(bm.to_owned())),
    )
    .await?;
    Ok(b)
}

async fn version_view(c: &Ctx, v: &VersionRow) -> Result<VersionView, EvalsError> {
    let contamination = store::contamination(&c.db, v.org_id, &[v.id])
        .await?
        .into_iter()
        .map(|(t, _, ratio, rows)| ContaminationView {
            training_dataset_version_id: DatasetVersionId::from_uuid(t).to_string(),
            overlapping_rows: rows,
            overlap_ratio: ratio,
        })
        .collect();
    Ok(VersionView {
        id: ids::text(ids::BENCHMARK_VERSION, v.id),
        benchmark_id: ids::text(ids::BENCHMARK, v.benchmark_id),
        seq: v.seq,
        state: v.state.clone(),
        state_reason: v.state_reason.clone(),
        spec: v.spec.clone(),
        spec_sha256: v.spec_sha256.clone(),
        resolved: v.resolved(),
        row_count: v.row_count,
        preview: v.preview.clone(),
        dry_run: v.dry_run.clone(),
        has_script: v.has_script,
        contamination,
        created_by: v.created_by.clone(),
        created_at: v.created_at,
        ready_at: v.ready_at,
    })
}

async fn benchmark_view(c: &Ctx, b: &BenchmarkRow) -> Result<BenchmarkView, EvalsError> {
    let mut versions = Vec::new();
    for v in store::versions(&c.db, b.id).await? {
        versions.push(version_view(c, &v).await?);
    }
    Ok(BenchmarkView {
        id: ids::text(ids::BENCHMARK, b.id),
        project_id: ProjectId::from_uuid(b.project_id).to_string(),
        name: b.name.clone(),
        description: b.description.clone(),
        reuse_count: b.reuse_count,
        versions,
        created_by: b.created_by.clone(),
        created_at: b.created_at,
    })
}

#[utoipa::path(get, path = "/projects/{prj}/benchmarks", tag = "evaluations", operation_id = "list_benchmarks",
    params(("prj" = String, Path, description = "Project id, `prj_…`."), PageQuery),
    responses((status = 200, description = "The project's benchmarks, by name.", body = Page<BenchmarkView>),
              (status = 404, description = "No such project.", body = crate::error::Problem)))]
async fn list_benchmarks(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    Query(q): Query<PageQuery>,
) -> Result<Json<Page<BenchmarkView>>, EvalsError> {
    let owner = project_scope(&state, &ctx, &c, &prj, "evaluations.read").await?;
    let page = q.resolve()?;
    let rows = store::benchmarks(&c.db, owner, page.after.as_deref(), page.fetch() as i64).await?;
    let (rows, next_cursor) = scope::cut(rows, &page, |b| b.name.clone());
    let mut items = Vec::with_capacity(rows.len());
    for b in &rows {
        items.push(benchmark_view(&c, b).await?);
    }
    Ok(Json(Page { items, next_cursor }))
}

#[utoipa::path(post, path = "/projects/{prj}/benchmarks", tag = "evaluations", operation_id = "create_benchmark",
    params(("prj" = String, Path, description = "Project id, `prj_…`.")),
    request_body = CreateBenchmark,
    responses((status = 201, description = "The new benchmark (add versions next).", body = BenchmarkView),
              (status = 404, description = "No such project.", body = crate::error::Problem),
              (status = 409, description = "The name is taken (MRL-CONFLICT-321).", body = crate::error::Problem),
              (status = 422, description = "A field needs a change.", body = crate::error::Problem)))]
async fn create_benchmark(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    let (org, project) = project_scope(&state, &ctx, &c, &prj, "evaluations.run").await?;
    let req: CreateBenchmark = body(&raw)?;
    let mut problems = Vec::new();
    if !spec::valid_name(&req.name, 100) {
        problems.push(field(
            "/name",
            "Use 1–100 lowercase letters, digits, dots, dashes or underscores.",
            "Like `support-qa`.",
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
        for p in &mut problems {
            p.code = codes::BENCHMARK_INVALID.to_string();
        }
        return Err(EvalsError::fields(problems));
    }
    let mut tx = c.db.begin().await?;
    let row: Option<BenchmarkRow> = sqlx::query_as(
        "INSERT INTO benchmarks (id, org_id, project_id, name, description, created_by)
         VALUES ($1, $2, $3, $4, $5, $6) ON CONFLICT (org_id, project_id, name) DO NOTHING
         RETURNING id, org_id, project_id, name, description, reuse_count, created_by, created_at",
    )
    .bind(Uuid::now_v7())
    .bind(org)
    .bind(project)
    .bind(&req.name)
    .bind(&req.description)
    .bind(&ctx.principal.id)
    .fetch_optional(&mut *tx)
    .await?;
    let Some(b) = row else {
        return Err(EvalsError::problem(
            codes::BENCHMARK_NAME_TAKEN,
            StatusCode::CONFLICT,
            format!(
                "This project already has a benchmark called `{}`.",
                req.name
            ),
        ));
    };
    scope::audit(
        &mut tx,
        &state,
        &ctx,
        (org, project),
        "evaluations.benchmark_create",
        ids::text(ids::BENCHMARK, b.id),
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok((StatusCode::CREATED, Json(benchmark_view(&c, &b).await?)).into_response())
}

#[utoipa::path(get, path = "/benchmarks/{bm}", tag = "evaluations", operation_id = "get_benchmark",
    params(("bm" = String, Path, description = "Benchmark id, `bm_…`.")),
    responses((status = 200, description = "The benchmark with its versions.", body = BenchmarkView),
              (status = 404, description = "No such benchmark.", body = crate::error::Problem)))]
async fn get_benchmark(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(bm): Path<String>,
) -> Result<Json<BenchmarkView>, EvalsError> {
    let b = read_benchmark(&state, &ctx, &c, &bm, "evaluations.read").await?;
    Ok(Json(benchmark_view(&c, &b).await?))
}

/// What a version request stages.
struct Staged {
    files: Vec<crate::modules::artifacts::InputFile>,
    shas: Vec<String>,
    grants: Vec<crate::modules::builtin::BuiltinGrant>,
}

async fn stage(
    state: &AppState,
    ctx: &RequestContext,
    c: &Ctx,
    owner: (Uuid, Uuid),
    source: &Source,
    script: Option<&str>,
) -> Result<Staged, EvalsError> {
    let store = storage::lookup(&c.db)
        .map(|s| s.store)
        .ok_or_else(|| jobs::unavailable("Benchmark storage is not available yet."))?;
    let mut out = Staged {
        files: Vec::new(),
        shas: Vec::new(),
        grants: Vec::new(),
    };
    match source {
        Source::File { upload_ids } | Source::Folder { upload_ids } => {
            let (f, s) = jobs::uploads(
                state,
                &c.db,
                &store,
                ctx,
                owner,
                upload_ids,
                "source",
                "/source/upload_ids",
            )
            .await?;
            out.files.extend(f);
            out.shas.extend(s);
        }
        Source::Hf { secret_id, .. } | Source::LmevalYaml { secret_id, .. } => {
            if let Some(secret) = secret_id {
                out.grants
                    .push(jobs::hub_grant(state, &c.db, ctx, owner, secret).await?);
            }
        }
    }
    if let Some(upload) = script {
        let at = "/scoring/script_upload_id";
        let (f, s) = jobs::uploads(
            state,
            &c.db,
            &store,
            ctx,
            owner,
            &[upload.to_owned()],
            "script",
            at,
        )
        .await?;
        let too_big = f.iter().any(|x| x.size > super::MAX_SCRIPT_BYTES as u64);
        let not_py = f.iter().any(|x| !x.local_path.ends_with(".py"));
        if too_big || not_py {
            let mut e = field(
                at,
                "The scoring script is a .py file of at most 256 KiB.",
                "Upload score.py with `def score(prediction, reference, item)`.",
            );
            e.code = codes::BENCHMARK_INVALID.to_string();
            return Err(EvalsError::fields(vec![e]));
        }
        out.files.extend(f);
        out.shas
            .extend(s.into_iter().map(|s| format!("script:{s}")));
    }
    Ok(out)
}

#[utoipa::path(post, path = "/benchmarks/{bm}/versions", tag = "evaluations", operation_id = "create_benchmark_version",
    params(("bm" = String, Path, description = "Benchmark id, `bm_…`.")),
    request_body = Spec,
    responses((status = 201, description = "A new version, IMPORTING.", body = VersionView),
              (status = 200, description = "A version built from the same request and files exists; that version.", body = VersionView),
              (status = 404, description = "No such benchmark or upload.", body = crate::error::Problem),
              (status = 422, description = "The request needs a change (MRL-VAL-322, MRL-VAL-321).", body = crate::error::Problem)))]
async fn create_version(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(bm): Path<String>,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    let b = read_benchmark(&state, &ctx, &c, &bm, "evaluations.run").await?;
    let req: Spec = body(&raw)?;
    let problems = super::problems(&req);
    if !problems.is_empty() {
        return Err(EvalsError::fields(problems));
    }
    let owner = (b.org_id, b.project_id);
    let script = req
        .scoring
        .as_ref()
        .and_then(|s| s.script_upload_id.as_deref());
    let staged = stage(&state, &ctx, &c, owner, &req.source, script).await?;
    let (against, against_files) = jobs::against(&c.db, owner).await?;
    let spec_json = serde_json::to_value(&req)
        .map_err(|e| JobsError::from(sqlx::Error::Protocol(e.to_string())))?;
    let sha = spec::canonical_sha256(&json!({"spec": spec_json, "uploads": staged.shas}));
    let mut tx = c.db.begin().await?;
    sqlx::query("SELECT id FROM benchmarks WHERE id = $1 FOR UPDATE")
        .bind(b.id)
        .execute(&mut *tx)
        .await?;
    let existing: Option<Uuid> = sqlx::query_scalar(
        "SELECT id FROM benchmark_versions WHERE benchmark_id = $1 AND spec_sha256 = $2",
    )
    .bind(b.id)
    .bind(&sha)
    .fetch_optional(&mut *tx)
    .await?;
    if let Some(id) = existing {
        drop(tx);
        let v = store::version(&c.db, id)
            .await?
            .ok_or_else(|| JobsError::not_found("benchmark version"))?;
        return Ok((StatusCode::OK, Json(version_view(&c, &v).await?)).into_response());
    }
    let seq: i32 = sqlx::query_scalar(
        "SELECT COALESCE(max(seq), 0) + 1 FROM benchmark_versions WHERE benchmark_id = $1",
    )
    .bind(b.id)
    .fetch_one(&mut *tx)
    .await?;
    let id = Uuid::now_v7();
    let bmv = ids::text(ids::BENCHMARK_VERSION, id);
    let mut files = staged.files;
    files.extend(against_files);
    let job = builtin::submit(
        &mut tx,
        BuiltinJob {
            org_id: b.org_id,
            project_id: b.project_id,
            kind: IMPORT_KIND.into(),
            task: IMPORT_TASK.into(),
            inputs: jobs::import_inputs(&req, "import", !staged.grants.is_empty(), against),
            files,
            subject: json!({"benchmark_version_id": bmv}),
            created_by: ctx.principal.id.clone(),
            grants: staged.grants,
            node_id: None,
        },
    )
    .await?;
    sqlx::query(
        "INSERT INTO benchmark_versions (id, benchmark_id, org_id, project_id, seq, spec,
           spec_sha256, upload_sha256s, import_job_id, created_by)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
    )
    .bind(id)
    .bind(b.id)
    .bind(b.org_id)
    .bind(b.project_id)
    .bind(seq)
    .bind(&spec_json)
    .bind(&sha)
    .bind(&staged.shas)
    .bind(job.id)
    .bind(&ctx.principal.id)
    .execute(&mut *tx)
    .await?;
    scope::audit(
        &mut tx,
        &state,
        &ctx,
        owner,
        "evaluations.benchmark_version_create",
        bmv,
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    let v = store::version(&c.db, id)
        .await?
        .ok_or_else(|| JobsError::not_found("benchmark version"))?;
    Ok((StatusCode::CREATED, Json(version_view(&c, &v).await?)).into_response())
}

#[utoipa::path(get, path = "/benchmark-versions/{bmv}", tag = "evaluations", operation_id = "get_benchmark_version",
    params(("bmv" = String, Path, description = "Benchmark version id, `bmv_…`.")),
    responses((status = 200, description = "The version, its checks and contamination.", body = VersionView),
              (status = 404, description = "No such version.", body = crate::error::Problem)))]
async fn get_version(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(bmv): Path<String>,
) -> Result<Json<VersionView>, EvalsError> {
    let v = match ids::parse(ids::BENCHMARK_VERSION, &bmv) {
        Some(id) => store::version(&c.db, id).await?,
        None => None,
    }
    .ok_or_else(|| JobsError::not_found("benchmark version"))?;
    scope::authorize(
        &state,
        &ctx,
        "evaluations.read",
        &resource(
            v.org_id,
            v.project_id,
            Some(ids::text(ids::BENCHMARK, v.benchmark_id)),
        ),
    )
    .await?;
    Ok(Json(version_view(&c, &v).await?))
}

#[utoipa::path(post, path = "/projects/{prj}/benchmark-previews", tag = "evaluations", operation_id = "create_benchmark_preview",
    params(("prj" = String, Path, description = "Project id, `prj_…`.")),
    request_body = PreviewRequest,
    responses((status = 202, description = "The preview is being read; poll it.", body = PreviewView),
              (status = 404, description = "No such project or upload.", body = crate::error::Problem),
              (status = 422, description = "The source needs a change (MRL-VAL-322).", body = crate::error::Problem)))]
async fn create_preview(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    let owner = project_scope(&state, &ctx, &c, &prj, "evaluations.run").await?;
    let req: PreviewRequest = body(&raw)?;
    let as_spec = Spec {
        source: req.source,
        mapping: req.mapping,
        scoring: None,
        output: Some(Output::Generate),
        max_rows: None,
    };
    let problems: Vec<_> = super::problems(&as_spec)
        .into_iter()
        .filter(|p| p.path != "/mapping")
        .collect();
    if !problems.is_empty() {
        return Err(EvalsError::fields(problems));
    }
    let staged = stage(&state, &ctx, &c, owner, &as_spec.source, None).await?;
    let mut tx = c.db.begin().await?;
    let job = builtin::submit(
        &mut tx,
        BuiltinJob {
            org_id: owner.0,
            project_id: owner.1,
            kind: IMPORT_KIND.into(),
            task: IMPORT_TASK.into(),
            inputs: jobs::import_inputs(&as_spec, "preview", !staged.grants.is_empty(), json!({})),
            files: staged.files,
            subject: json!({"benchmark_preview": true}),
            created_by: ctx.principal.id.clone(),
            grants: staged.grants,
            node_id: None,
        },
    )
    .await?;
    sqlx::query(
        "INSERT INTO benchmark_previews (job_id, org_id, project_id, created_by) VALUES ($1, $2, $3, $4)",
    )
    .bind(job.id)
    .bind(owner.0)
    .bind(owner.1)
    .bind(&ctx.principal.id)
    .execute(&mut *tx)
    .await?;
    scope::audit(
        &mut tx,
        &state,
        &ctx,
        owner,
        "evaluations.benchmark_preview_create",
        JobId::from_uuid(job.id).to_string(),
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    let view = PreviewView {
        id: JobId::from_uuid(job.id).to_string(),
        state: job.state.clone(),
        failure: None,
        report: None,
    };
    Ok((StatusCode::ACCEPTED, Json(view)).into_response())
}

#[utoipa::path(get, path = "/benchmark-previews/{job}", tag = "evaluations", operation_id = "get_benchmark_preview",
    params(("job" = String, Path, description = "The preview job id, `job_…`.")),
    responses((status = 200, description = "The preview's state and, when done, its report.", body = PreviewView),
              (status = 404, description = "No such preview.", body = crate::error::Problem)))]
async fn get_preview(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(job): Path<String>,
) -> Result<Json<PreviewView>, EvalsError> {
    let id: JobId = scope::parse_id(&job, "benchmark preview")?;
    let (org, project, _) = store::preview(&c.db, id.as_uuid())
        .await?
        .ok_or_else(|| JobsError::not_found("benchmark preview"))?;
    scope::authorize(
        &state,
        &ctx,
        "evaluations.read",
        &resource(org, project, None),
    )
    .await
    .map_err(|e| match e {
        JobsError::Api(a) if a.code == crate::error::ErrorCode::NotFound => {
            JobsError::not_found("benchmark preview")
        }
        other => other,
    })?;
    let (job_state, job_reason): (String, Option<Value>) =
        sqlx::query_as("SELECT state, state_reason FROM jobs WHERE id = $1 AND org_id = $2")
            .bind(id.as_uuid())
            .bind(org)
            .fetch_optional(c.db.pool())
            .await?
            .ok_or_else(|| JobsError::not_found("benchmark preview"))?;
    let failure = job_reason
        .as_ref()
        .and_then(|r| r["message"].as_str().map(str::to_owned));
    let report = if job_state == "COMPLETED" {
        let store = storage::lookup(&c.db)
            .map(|s| s.store)
            .ok_or_else(|| jobs::unavailable("Benchmark storage is not available yet."))?;
        match verifier::output_file(
            &c.db,
            &store,
            (org, id.as_uuid()),
            IMPORT_REPORT,
            verifier::MAX_REPORT_BYTES,
        )
        .await
        {
            Ok(Ok(bytes)) => serde_json::from_slice(&bytes).ok(),
            _ => None,
        }
    } else {
        None
    };
    Ok(Json(PreviewView {
        id: job,
        state: job_state,
        failure,
        report,
    }))
}
