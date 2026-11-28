//! `POST /runs/{run}:branch` and `POST /runs/{run}:resume` (P31).
//!
//! - **Branch**: a new run from a COMMITTED checkpoint of the run (its latest by default),
//!   with the parent's submission plus an optional JSON Merge Patch on `config`. It goes
//!   through submit itself ([`api::submit`]): the same access checks, resolvers,
//!   validators (license and remote-code gates, preflight), audit and Idempotency rules.
//!   Its first attempt starts from the checkpoint (the scheduler pins `parent_checkpoint_id`).
//! - **Resume**: a PAUSED run continues in place from its latest checkpoint (validated
//!   again, then RESUMING → QUEUED through [`JobTransitions`]); a FAILED or CANCELLED run
//!   (finished jobs never start again) or a paused run asked to start from an older
//!   checkpoint continues as a branch named `… (resumed)`.
//!
//! Both answer the run that will run next. A repeated `Idempotency-Key` gets the same
//! answer (P07's store keeps it). Lineage: the new run is `derived_from` its parent run and
//! checkpoint ([`BranchLineage`], written in the submit transaction).

use crate::app::AppState;
use crate::error::{ApiError, ErrorCode, FieldError};
use crate::http::idempotency::IDEMPOTENCY_KEY;
use crate::modules::jobs::scope::{self, resource};
use crate::modules::jobs::{
    Chains, JobChange, JobSpec, JobTransitions, JobsError, Projects, ResolveError,
    SubmissionResolver, SubmitScope, Validation,
};
use crate::modules::lineage::{LineageWriter, NodeRef, Relation};
use crate::modules::runs::api::{self, find_run, Run, RunRow};
use crate::seams::RequestContext;
use crate::Db;
use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::{Extension, Json};
use mrl_domain::errors::{ErrorCode as DomainCode, ErrorFamily};
use mrl_domain::ids::{CheckpointId, ExperimentId, ProjectId, RunId};
use mrl_domain::state::{JobEvent, JobState, Owner};
use serde::Deserialize;
use serde_json::{json, Value};
use std::str::FromStr;
use uuid::Uuid;

#[cfg(test)]
mod tests;

/// Codes this part adds (guidance/fragments/errors/p31.yaml).
pub mod codes {
    use mrl_domain::errors::{ErrorCode, ErrorFamily};

    const fn code(family: ErrorFamily, n: u16) -> ErrorCode {
        match ErrorCode::new(family, n) {
            Some(c) => c,
            None => panic!("error code numbers must be 1 to 999"),
        }
    }

    /// Only a paused, failed or cancelled run can resume.
    pub const NOT_RESUMABLE: ErrorCode = code(ErrorFamily::State, 310);
    /// The run has no committed checkpoint to start from.
    pub const NO_CHECKPOINT: ErrorCode = code(ErrorFamily::State, 311);
}

/// `POST /runs/{run}:branch` body.
#[derive(Debug, Default, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct RunBranchRequest {
    /// The COMMITTED checkpoint of this run to start from, `ckpt_…`; default its latest.
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    pub checkpoint_id: Option<CheckpointId>,
    /// The new run's name; default `<parent name> (branch)`.
    #[serde(default)]
    pub name: Option<String>,
    /// A JSON Merge Patch over the parent's submitted `config` (lists replace, `null` removes).
    /// The new config is checked like a new submission.
    #[serde(default)]
    #[schema(value_type = Option<Object>)]
    pub config_patch: Option<Value>,
}

/// `POST /runs/{run}:resume` body (may be empty).
#[derive(Debug, Default, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct RunResumeRequest {
    /// The COMMITTED checkpoint of this run to continue from, `ckpt_…`; default its latest.
    #[serde(default)]
    #[schema(value_type = Option<String>)]
    pub checkpoint_id: Option<CheckpointId>,
}

/// Handles `segment` when it is `<run>:branch` or `<run>:resume`; `None` for other actions.
pub async fn action(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    segment: &str,
    body: &Bytes,
) -> Option<Result<Json<Run>, JobsError>> {
    if let Some(run) = segment.strip_suffix(":branch") {
        return Some(branch(state, db, ctx, run, body).await.map(Json));
    }
    if let Some(run) = segment.strip_suffix(":resume") {
        return Some(resume(state, db, ctx, run, body).await.map(Json));
    }
    None
}

fn bad_body(detail: impl Into<String>) -> JobsError {
    ApiError::new(ErrorCode::BadBody, detail).into()
}

fn parse<T: Default + for<'de> Deserialize<'de>>(body: &Bytes) -> Result<T, JobsError> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(T::default());
    }
    let v: Value = serde_json::from_slice(body)
        .map_err(|e| bad_body(format!("The body is not JSON: {e}.")))?;
    scope::no_nul(&v)?;
    serde_json::from_value(v).map_err(|e| bad_body(format!("The body could not be read: {e}.")))
}

/// Reads run `run`: `runs.read` on it (other orgs and missing runs: 404), then
/// `runs.submit` on its project (403), before any state is looked at.
async fn read(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    run: &str,
) -> Result<RunRow, JobsError> {
    let id: RunId = scope::parse_id(run, "run")?;
    let row = find_run(db, id.as_uuid())
        .await?
        .ok_or_else(|| JobsError::not_found("run"))?;
    scope::authorize(state, ctx, "runs.read", &run_resource(&row)).await?;
    let project = resource(
        "project",
        Some(ProjectId::from_uuid(row.project_id).to_string()),
        row.org_id,
        row.project_id,
    );
    scope::authorize(state, ctx, "runs.submit", &project).await?;
    Ok(row)
}

fn run_resource(row: &RunRow) -> crate::seams::Resource {
    resource(
        "run",
        Some(RunId::from_uuid(row.id).to_string()),
        row.org_id,
        row.project_id,
    )
}

/// The COMMITTED checkpoint of `row` to start from: `chosen`, else the run's latest.
async fn start_point(
    db: &Db,
    row: &RunRow,
    chosen: Option<CheckpointId>,
) -> Result<Uuid, JobsError> {
    let Some(ckpt) = chosen
        .map(|c| c.as_uuid())
        .or(row.latest_committed_checkpoint_id)
    else {
        return Err(JobsError::domain(
            codes::NO_CHECKPOINT,
            StatusCode::CONFLICT,
            "This run has no committed checkpoint to start from.",
        ));
    };
    let found: Option<Uuid> = sqlx::query_scalar(
        "SELECT id FROM checkpoints WHERE id = $1 AND run_id = $2 AND org_id = $3 \
           AND state = 'COMMITTED'",
    )
    .bind(ckpt)
    .bind(row.id)
    .bind(row.org_id)
    .fetch_optional(db.pool())
    .await?;
    found.ok_or_else(|| JobsError::not_found("committed checkpoint of this run"))
}

/// The new run's name: `name`, else `<parent> <suffix>`, cut to 200 characters.
fn child_name(name: Option<&str>, parent: &str, suffix: &str) -> String {
    match name {
        Some(n) => n.to_owned(),
        None => {
            let keep = 200usize.saturating_sub(suffix.chars().count() + 1);
            format!("{} {suffix}", parent.chars().take(keep).collect::<String>())
        }
    }
}

/// The parent's submission with the new name, parent ids and patched config.
fn child_submission(
    submitted: &Value,
    row: &RunRow,
    ckpt: Uuid,
    name: String,
    patch: Option<&Value>,
) -> Result<Value, JobsError> {
    let mut sub = submitted.clone();
    let Some(obj) = sub.as_object_mut() else {
        return Err(JobsError::illegal(
            "This run's stored submission can't be read, so it can't be branched.",
        ));
    };
    let mut config = obj.remove("config").unwrap_or_else(|| json!({}));
    if let Some(patch) = patch {
        if !patch.is_object() {
            return Err(ApiError::validation(vec![FieldError::new(
                "/config_patch",
                ErrorCode::FieldValue,
                "config_patch must be a JSON object.",
                "Send only the settings to change, like {\"engine\": {\"learning_rate\": 0.0001}}.",
            )])
            .into());
        }
        crate::modules::submission::resolve::merge_patch(&mut config, patch);
    }
    obj.insert("config".into(), config);
    obj.insert("name".into(), json!(name));
    obj.insert(
        "experiment_id".into(),
        json!(ExperimentId::from_uuid(row.experiment_id).to_string()),
    );
    obj.insert(
        "parent_run_id".into(),
        json!(RunId::from_uuid(row.id).to_string()),
    );
    obj.insert(
        "parent_checkpoint_id".into(),
        json!(CheckpointId::from_uuid(ckpt).to_string()),
    );
    Ok(sub)
}

/// Submits `sub` in the parent's project through submit itself, with registered chains.
async fn submit_child(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    row: &RunRow,
    sub: Value,
) -> Result<Run, JobsError> {
    let body = serde_json::to_vec(&sub).map_err(|e| bad_body(e.to_string()))?;
    let mut headers = HeaderMap::new();
    // ponytail: a fresh submit key per call; retries are deduped by P07's Idempotency-Key
    // store, since this action can't see the request headers (see the P31 handoff).
    let key = format!("p31:{}", Uuid::now_v7());
    let key = HeaderValue::from_str(&key).map_err(|e| bad_body(e.to_string()))?;
    headers.insert(IDEMPOTENCY_KEY, key);
    let res = api::submit(
        State(state.clone()),
        Extension(db.clone()),
        Extension(Chains::registered(db, &state.config)),
        Extension(Projects::registered(db)),
        ctx.clone(),
        Path(ProjectId::from_uuid(row.project_id).to_string()),
        headers,
        Bytes::from(body),
    )
    .await?;
    let bytes = axum::body::to_bytes(res.into_body(), 1 << 20)
        .await
        .map_err(|e| JobsError::Seam(crate::seams::SeamError::new("runs", e.to_string())))?;
    let id = serde_json::from_slice::<Value>(&bytes)
        .ok()
        .and_then(|v| v["id"].as_str().and_then(|s| RunId::from_str(s).ok()))
        .ok_or_else(|| JobsError::not_found("run"))?;
    Ok(find_run(db, id.as_uuid())
        .await?
        .ok_or_else(|| JobsError::not_found("run"))?
        .view())
}

async fn submitted(db: &Db, row: &RunRow) -> Result<Value, JobsError> {
    sqlx::query_scalar("SELECT submitted FROM run_configs WHERE run_id = $1 AND org_id = $2")
        .bind(row.id)
        .bind(row.org_id)
        .fetch_optional(db.pool())
        .await?
        .ok_or_else(|| JobsError::not_found("run config"))
}

/// `POST /runs/{run}:branch`
#[utoipa::path(post, path = "/runs/{run}:branch", operation_id = "branch_run", tag = "runs",
    params(("run" = String, Path, description = "Run id, `run_…`."),
           ("Idempotency-Key" = Option<String>, Header, description = "A retry with the same key gets the same run.")),
    request_body = RunBranchRequest,
    responses((status = 200, description = "The new run, QUEUED or REJECTED (with every problem).", body = Run),
              (status = 403, description = "You may read this run but not start runs in its project.", body = crate::error::Problem),
              (status = 404, description = "No such run, or no such committed checkpoint of it.", body = crate::error::Problem),
              (status = 409, description = "The run has no committed checkpoint (MRL-STATE-311).", body = crate::error::Problem),
              (status = 422, description = "The body or the patched config needs a change.", body = crate::error::Problem)))]
pub async fn branch(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    run: &str,
    body: &Bytes,
) -> Result<Run, JobsError> {
    let row = read(state, db, ctx, run).await?;
    let req: RunBranchRequest = parse(body)?;
    let ckpt = start_point(db, &row, req.checkpoint_id).await?;
    let name = child_name(req.name.as_deref(), &row.name, "(branch)");
    let sub = child_submission(
        &submitted(db, &row).await?,
        &row,
        ckpt,
        name,
        req.config_patch.as_ref(),
    )?;
    submit_child(state, db, ctx, &row, sub).await
}

/// `POST /runs/{run}:resume`
#[utoipa::path(post, path = "/runs/{run}:resume", operation_id = "resume_run", tag = "runs",
    params(("run" = String, Path, description = "Run id, `run_…`."),
           ("Idempotency-Key" = Option<String>, Header, description = "A retry with the same key gets the same answer.")),
    request_body = RunResumeRequest,
    responses((status = 200, description = "The run that continues: this one (QUEUED) when it was paused, else a new run.", body = Run),
              (status = 403, description = "You may read this run but not start runs in its project.", body = crate::error::Problem),
              (status = 404, description = "No such run, or no such committed checkpoint of it.", body = crate::error::Problem),
              (status = 409, description = "The run can't resume in its state (MRL-STATE-310) or has no committed checkpoint (MRL-STATE-311).", body = crate::error::Problem),
              (status = 422, description = "The run's settings no longer pass the checks.", body = crate::error::Problem)))]
pub async fn resume(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    run: &str,
    body: &Bytes,
) -> Result<Run, JobsError> {
    let row = read(state, db, ctx, run).await?;
    let req: RunResumeRequest = parse(body)?;
    let job_state: JobState = row.state.parse().map_err(|_| {
        JobsError::illegal(format!("The run is in an unknown state {}.", row.state))
    })?;
    let in_place = job_state == JobState::Paused
        && req
            .checkpoint_id
            .is_none_or(|c| Some(c.as_uuid()) == row.latest_committed_checkpoint_id);
    if in_place {
        return resume_in_place(state, db, ctx, &row).await;
    }
    if !matches!(
        job_state,
        JobState::Paused | JobState::Failed | JobState::Cancelled
    ) {
        return Err(JobsError::domain(
            codes::NOT_RESUMABLE,
            StatusCode::CONFLICT,
            format!(
                "Only a paused, failed or cancelled run can resume; this one is {}.",
                row.state
            ),
        ));
    }
    let ckpt = start_point(db, &row, req.checkpoint_id).await?;
    let name = child_name(None, &row.name, "(resumed)");
    let sub = child_submission(&submitted(db, &row).await?, &row, ckpt, name, None)?;
    submit_child(state, db, ctx, &row, sub).await
}

/// PAUSED → RESUMING → QUEUED, after the validators accept the run's settings again.
async fn resume_in_place(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    row: &RunRow,
) -> Result<Run, JobsError> {
    let spec = spec(db, row).await?;
    // Validators run with no transaction open (they may need a pool connection).
    if let Validation::Rejected(problems) = Chains::registered(db, &state.config)
        .validate(&spec)
        .await?
    {
        let first = problems.first();
        let code = first
            .and_then(|p| DomainCode::from_str(&p.code).ok())
            .or(DomainCode::new(ErrorFamily::Val, 3))
            .ok_or_else(|| JobsError::illegal("The run's settings no longer pass the checks."))?;
        let detail = problems
            .iter()
            .map(|p| p.message.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        return Err(JobsError::domain(
            code,
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("The run can't resume: {detail}"),
        ));
    }
    let mut tx = db.begin().await?;
    let job = JobTransitions::lock(&mut tx, row.org_id, row.job_id)
        .await?
        .ok_or_else(|| JobsError::not_found("run"))?;
    if job.job_state()? != JobState::Paused {
        return Err(JobsError::domain(
            codes::NOT_RESUMABLE,
            StatusCode::CONFLICT,
            format!("The run is {} now, so it can't resume.", job.state),
        ));
    }
    let job = JobTransitions::apply(
        &mut tx,
        &job,
        JobEvent::Resume,
        Owner::Jobs,
        JobChange::default(),
    )
    .await?;
    JobTransitions::apply(
        &mut tx,
        &job,
        JobEvent::Requeue,
        Owner::Jobs,
        JobChange::default(),
    )
    .await?;
    let target = RunId::from_uuid(row.id).to_string();
    scope::audit(
        &mut tx,
        state,
        ctx,
        (row.org_id, row.project_id),
        "runs.resume",
        target,
    )
    .await?;
    tx.commit().await?;
    Ok(find_run(db, row.id)
        .await?
        .ok_or_else(|| JobsError::not_found("run"))?
        .view())
}

/// The job as the validators saw it at submit: the run's stored config and resources.
async fn spec(db: &Db, row: &RunRow) -> Result<JobSpec, JobsError> {
    type Stored = (Value, Vec<Uuid>, Value, Option<i64>, String);
    let (resolved, datasets, resources, max_runtime, kind): Stored = sqlx::query_as(
        "SELECT c.resolved, c.dataset_version_ids, j.resource_request, j.max_runtime_seconds, j.kind \
           FROM run_configs c JOIN jobs j ON j.run_id = c.run_id \
          WHERE c.run_id = $1 AND c.org_id = $2",
    )
    .bind(row.id)
    .bind(row.org_id)
    .fetch_optional(db.pool())
    .await?
    .ok_or_else(|| JobsError::not_found("run config"))?;
    Ok(JobSpec {
        org_id: row.org_id,
        project_id: row.project_id,
        kind,
        algorithm_id: row.algorithm_id.clone(),
        base_model_version_id: row.base_model_version_id,
        reward_version_id: row.reward_version_id,
        dataset_version_ids: datasets,
        resolved,
        resources: serde_json::from_value(resources).map_err(|e| {
            JobsError::illegal(format!("The run's resource request can't be read: {e}."))
        })?,
        max_runtime_seconds: max_runtime,
    })
}

/// Submission resolver that records lineage for runs started from a checkpoint: the new run
/// is `derived_from` the checkpoint and its run, in the submit transaction. It leaves the
/// config as it is.
pub struct BranchLineage;

#[async_trait::async_trait]
impl SubmissionResolver for BranchLineage {
    fn name(&self) -> &'static str {
        "branch_lineage"
    }

    async fn resolve(
        &self,
        _scope: &mut SubmitScope,
        _submitted: &Value,
        resolved: Value,
    ) -> Result<Value, ResolveError> {
        Ok(resolved)
    }

    async fn record(
        &self,
        tx: &mut crate::Tx,
        run_id: Uuid,
        scope: &SubmitScope,
    ) -> Result<(), ResolveError> {
        let Some(ckpt) = scope.parent_checkpoint_id else {
            return Ok(());
        };
        let parent: Option<Uuid> =
            sqlx::query_scalar("SELECT run_id FROM checkpoints WHERE id = $1 AND org_id = $2")
                .bind(ckpt)
                .bind(scope.org_id)
                .fetch_optional(&mut **tx)
                .await
                .map_err(db_seam)?;
        let org = scope::org_text(scope.org_id)
            .unwrap_or_else(|| crate::modules::artifacts::LOCAL_ORG.to_owned());
        let child = NodeRef::new("run", run_id);
        LineageWriter::link(
            tx,
            &org,
            child,
            Relation::DerivedFrom,
            NodeRef::new("ckpt", ckpt),
        )
        .await
        .map_err(|e| ResolveError::Seam(e.into()))?;
        if let Some(parent) = parent {
            LineageWriter::link(
                tx,
                &org,
                child,
                Relation::DerivedFrom,
                NodeRef::new("run", parent),
            )
            .await
            .map_err(|e| ResolveError::Seam(e.into()))?;
        }
        Ok(())
    }
}

fn db_seam(e: sqlx::Error) -> ResolveError {
    ResolveError::Seam(crate::db::DbError::from(e).into())
}

/// Lineage lookup for runs (`run`) and checkpoints (`ckpt`): which org and project own them,
/// checked with `runs.read` / `checkpoints.read` like their own GET routes.
pub struct RunLineage {
    db: Db,
    checkpoints: bool,
}

impl RunLineage {
    /// Runs (`checkpoints = false`) or checkpoints (`true`).
    pub fn new(db: Db, checkpoints: bool) -> Self {
        Self { db, checkpoints }
    }
}

#[async_trait::async_trait]
impl crate::modules::artifacts::NodeLookup for RunLineage {
    async fn find(
        &self,
        org: &str,
        id: Uuid,
    ) -> Result<Option<(&'static str, crate::seams::Resource)>, crate::modules::artifacts::Error>
    {
        let sql = if self.checkpoints {
            "SELECT r.id, r.org_id, r.project_id FROM checkpoints c JOIN runs r ON r.id = c.run_id \
              WHERE c.id = $1 AND c.tombstoned_at IS NULL"
        } else {
            "SELECT id, org_id, project_id FROM runs WHERE id = $1"
        };
        let row: Option<(Uuid, Uuid, Uuid)> = sqlx::query_as(sql)
            .bind(id)
            .fetch_optional(self.db.pool())
            .await
            .map_err(|e| {
                crate::modules::artifacts::Error::coded(
                    "MRL-STORE-005",
                    StatusCode::SERVICE_UNAVAILABLE,
                    e.to_string(),
                )
            })?;
        Ok(row
            .filter(|(_, owner, _)| {
                scope::org_text(*owner)
                    .unwrap_or_else(|| crate::modules::artifacts::LOCAL_ORG.to_owned())
                    == org
            })
            .map(|(run, owner, project)| {
                let action = if self.checkpoints {
                    "checkpoints.read"
                } else {
                    "runs.read"
                };
                (
                    action,
                    resource(
                        "run",
                        Some(RunId::from_uuid(run).to_string()),
                        owner,
                        project,
                    ),
                )
            }))
    }
}

#[derive(utoipa::OpenApi)]
#[openapi(
    paths(branch, resume),
    components(schemas(RunBranchRequest, RunResumeRequest))
)]
struct Doc;

/// Serves no routes of its own (`:branch` and `:resume` are runs actions); it adds their
/// OpenAPI paths. Register with `Box::new(crate::modules::runs::branch::BranchModule),`.
pub struct BranchModule;

impl crate::app::ServerModule for BranchModule {
    fn name(&self) -> &'static str {
        "runs-branch"
    }

    fn openapi(&self) -> utoipa::openapi::OpenApi {
        <Doc as utoipa::OpenApi>::openapi()
    }
}
