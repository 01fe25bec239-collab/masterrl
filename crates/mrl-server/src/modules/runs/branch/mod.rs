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
//! run after current permissions are checked. Lineage: the new run is `derived_from` its parent run and
//! checkpoint ([`BranchLineage`], written in the submit transaction).

use crate::app::AppState;
use crate::error::{ApiError, ErrorCode, FieldError};
use crate::http::idempotency::{IDEMPOTENCY_KEY, REPLAYED};
use crate::modules::artifacts::ArtifactsModule;
use crate::modules::checkpoints::service::{CheckpointService, Secrets};
use crate::modules::jobs::scope::{self, resource};
use crate::modules::jobs::{
    Chains, JobChange, JobSpec, JobTransitions, JobsError, Projects, ResolveError,
    SubmissionResolver, SubmitScope, Validation,
};
use crate::modules::lineage::{LineageWriter, NodeRef, Relation};
use crate::modules::nodes::NodesModule;
use crate::modules::runs::api::{self, find_run, Keyed, Run, RunRow, RunSubmission};
use crate::modules::scheduler::pipeline::{LaunchContributor, LaunchError, LaunchPlan, Placement};
use crate::seams::RequestContext;
use crate::Db;
use axum::body::Bytes;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use mrl_domain::errors::{ErrorCode as DomainCode, ErrorFamily};
use mrl_domain::failure::FailureClass;
use mrl_domain::ids::{CheckpointId, ExperimentId, ProjectId, RunId};
use mrl_domain::state::{JobEvent, JobState, Owner};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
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

/// Handles the two run actions with caller authorization ahead of durable replay.
pub async fn action(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    segment: &str,
    headers: &HeaderMap,
    body: &Bytes,
) -> Option<Result<Response, JobsError>> {
    let (run, kind) = segment.rsplit_once(':')?;
    if !matches!(kind, "branch" | "resume") {
        return None;
    }
    Some(handle(state, db, ctx, run, kind, headers, body).await)
}

struct ActionKey {
    org: Uuid,
    principal: String,
    key: String,
    fingerprint: Vec<u8>,
}

// Public submit keys contain only visible characters. The child stores an internal key
// while both outcomes claim the same action key in their committing transaction.
const CHILD_KEY_PREFIX: &str = "\u{1f}";

impl ActionKey {
    fn child_key(&self) -> String {
        format!("{CHILD_KEY_PREFIX}{}", self.key)
    }

    async fn lookup<'e>(&self, db: impl sqlx::PgExecutor<'e>) -> Result<Option<Uuid>, JobsError> {
        let found: Option<(Vec<u8>, Uuid)> = sqlx::query_as(
            "SELECT fingerprint, result_run_id FROM run_action_results
             WHERE org_id = $1 AND principal_id = $2 AND key = $3",
        )
        .bind(self.org)
        .bind(&self.principal)
        .bind(&self.key)
        .fetch_optional(db)
        .await?;
        match found {
            Some((fingerprint, _)) if fingerprint != self.fingerprint => Err(ApiError::new(
                ErrorCode::IdempotencyMismatch,
                "This key was already used for a different run action.",
            )
            .into()),
            found => Ok(found.map(|(_, id)| id)),
        }
    }

    async fn claim(&self, tx: &mut crate::Tx, result: Uuid) -> Result<Option<Uuid>, JobsError> {
        let inserted = sqlx::query(
            "INSERT INTO run_action_results (org_id, principal_id, key, fingerprint, result_run_id)
             VALUES ($1, $2, $3, $4, $5) ON CONFLICT DO NOTHING",
        )
        .bind(self.org)
        .bind(&self.principal)
        .bind(&self.key)
        .bind(&self.fingerprint)
        .bind(result)
        .execute(&mut **tx)
        .await?;
        if inserted.rows_affected() == 1 {
            return Ok(None);
        }
        self.lookup(&mut **tx).await
    }
}

async fn answer(db: &Db, id: Uuid, replayed: bool) -> Result<Response, JobsError> {
    let row = find_run(db, id)
        .await?
        .ok_or_else(|| JobsError::not_found("run"))?;
    let mut response = Json(row.view()).into_response();
    if replayed {
        response
            .headers_mut()
            .insert(REPLAYED, HeaderValue::from_static("true"));
    }
    Ok(response)
}

async fn handle(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    run: &str,
    kind: &str,
    headers: &HeaderMap,
    body: &Bytes,
) -> Result<Response, JobsError> {
    let row = read(state, db, ctx, run).await?;
    let key = headers
        .get(&IDEMPOTENCY_KEY)
        .and_then(|v| v.to_str().ok())
        .map(|key| ActionKey {
            org: row.org_id,
            principal: ctx.principal.id.clone(),
            key: format!("p31:{kind}:{key}"),
            fingerprint: Sha256::new()
                .chain_update(row.id.as_bytes())
                .chain_update(body)
                .finalize()
                .to_vec(),
        });
    if let Some(key) = &key {
        if let Some(id) = replay(db, key).await? {
            return answer(db, id, true).await;
        }
    }
    let result = if kind == "branch" {
        branch(state, db, ctx, &row, body, key.as_ref()).await
    } else {
        resume(state, db, ctx, &row, body, key.as_ref()).await
    };
    if let (Err(_), Some(key)) = (&result, &key) {
        if let Some(id) = replay(db, key).await? {
            return answer(db, id, true).await;
        }
    }
    result
}

async fn replay(db: &Db, key: &ActionKey) -> Result<Option<Uuid>, JobsError> {
    if let Some(id) = key.lookup(db.pool()).await? {
        return Ok(Some(id));
    }
    // The run row also preserves child replays after a tenant rehome and on older data.
    for submit_key in [&key.child_key(), &key.key] {
        if let Some(row) =
            api::find_by_key(db, key.org, &key.principal, submit_key, &key.fingerprint).await?
        {
            if row.submit_fingerprint != key.fingerprint {
                return Err(ApiError::new(
                    ErrorCode::IdempotencyMismatch,
                    "This key was already used for a different run action.",
                )
                .into());
            }
            return Ok(Some(row.id));
        }
    }
    Ok(None)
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
    if v.is_null() {
        return Ok(T::default());
    }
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

/// The readable checkpoint to start from, with fallback only for an implicit choice.
async fn start_point(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    row: &RunRow,
    chosen: Option<CheckpointId>,
) -> Result<Uuid, JobsError> {
    if !scope::allowed(state, ctx, "checkpoints.read", &run_resource(row)).await? {
        return Err(JobsError::not_found("committed checkpoint of this run"));
    }
    let config = &state.config;
    let storage = ArtifactsModule::new(db.clone(), config).store();
    let gateway = NodesModule::from_config(db.clone(), config).gateway();
    let checkpoints = CheckpointService::new(
        db.clone(),
        storage,
        Secrets::keychain(config),
        &gateway,
        config.checkpoints.clone(),
    );
    let Some(ckpt) = chosen.map(|c| c.as_uuid()) else {
        return checkpoints
            .resume_point(row.id)
            .await?
            .ok_or_else(no_checkpoint);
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
    let found = found.ok_or_else(|| JobsError::not_found("committed checkpoint of this run"))?;
    crate::modules::safety::check_checkpoint(db, found).await?;
    checkpoints.require_full_verification(found).await?;
    Ok(found)
}

fn no_checkpoint() -> JobsError {
    JobsError::domain(
        codes::NO_CHECKPOINT,
        StatusCode::CONFLICT,
        "This run has no committed checkpoint to start from.",
    )
}

fn incompatible_checkpoint() -> JobsError {
    JobsError::domain(
        crate::modules::submission::codes::RESUME_INCOMPATIBLE,
        StatusCode::UNPROCESSABLE_ENTITY,
        "This checkpoint has only weights. Pick a checkpoint with training state, or start a new run from the promoted weights.",
    )
}

/// P37 uses the normal P31 checks and child ledger with a private, per-run action key.
pub(crate) async fn safety_branch(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    run: Uuid,
    checkpoint: Uuid,
    learning_rate: f64,
) -> Result<Uuid, JobsError> {
    let row = read(state, db, ctx, &RunId::from_uuid(run).to_string()).await?;
    if row.created_by != ctx.principal.id
        || row.state != "CANCELLED"
        || row.failure_class.as_deref() != Some("SAFETY_HALT")
        || ctx.project.as_deref() != Some(&ProjectId::from_uuid(row.project_id).to_string())
        || ctx.org != scope::org_text(row.org_id)
    {
        return Err(JobsError::changed("rollback parent"));
    }
    let body = Bytes::from(
        json!({"checkpoint_id": CheckpointId::from_uuid(checkpoint).to_string(),
        "config_patch":{"engine":{"learning_rate":learning_rate}}})
        .to_string(),
    );
    let key = ActionKey {
        org: row.org_id,
        principal: row.created_by.clone(),
        key: format!("p37:rollback:{run}"),
        fingerprint: Sha256::digest(&body).to_vec(),
    };
    if let Some(id) = key.lookup(db.pool()).await? {
        return Ok(id);
    }
    // Recover an already committed child above, but never turn an older pending
    // intent into a new run without the parent's explicit mitigation policy.
    let options = crate::modules::safety::guard_overrides(db, run).await?;
    if !crate::modules::safety::auto_rollback_enabled(&options) {
        return Err(JobsError::changed("rollback policy"));
    }
    branch(state, db, ctx, &row, &body, Some(&key)).await?;
    key.lookup(db.pool())
        .await?
        .ok_or_else(|| JobsError::changed("rollback result"))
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

/// Submits the child through the same validators and transaction as a normal run.
async fn submit_child(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    row: &RunRow,
    sub: Value,
    key: Option<&ActionKey>,
) -> Result<Response, JobsError> {
    let body = serde_json::to_vec(&sub).map_err(|e| bad_body(e.to_string()))?;
    let keyed = key.map_or_else(
        || Keyed {
            key: format!("p31:{}", Uuid::now_v7()),
            fingerprint: Sha256::digest(&body).to_vec(),
        },
        |key| Keyed {
            key: key.child_key(),
            fingerprint: key.fingerprint.clone(),
        },
    );
    let mut response = api::submit_keyed(
        state,
        db.clone(),
        Chains::registered(db, &state.config),
        Projects::registered(db),
        ctx,
        &ProjectId::from_uuid(row.project_id).to_string(),
        keyed,
        &body,
    )
    .await?;
    *response.status_mut() = StatusCode::OK;
    Ok(response)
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
    request_body = Option<RunBranchRequest>,
    responses((status = 200, description = "The new run, QUEUED or REJECTED (with every problem).", body = Run),
              (status = 400, description = "The request body could not be read.", body = crate::error::Problem),
              (status = 403, description = "You may read this run but not start runs in its project.", body = crate::error::Problem),
              (status = 404, description = "No such run, or no such committed checkpoint of it.", body = crate::error::Problem),
              (status = 409, description = "No committed checkpoint is available (MRL-STATE-311), or the selected checkpoint changed or has missing or corrupt files.", body = crate::error::Problem),
              (status = 422, description = "The body or the patched config needs a change.", body = crate::error::Problem)))]
async fn branch(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    row: &RunRow,
    body: &Bytes,
    key: Option<&ActionKey>,
) -> Result<Response, JobsError> {
    let req: RunBranchRequest = parse(body)?;
    let ckpt = start_point(state, db, ctx, row, req.checkpoint_id).await?;
    let name = child_name(req.name.as_deref(), &row.name, "(branch)");
    let sub = child_submission(
        &submitted(db, row).await?,
        row,
        ckpt,
        name,
        req.config_patch.as_ref(),
    )?;
    submit_child(state, db, ctx, row, sub, key).await
}

/// `POST /runs/{run}:resume`
#[utoipa::path(post, path = "/runs/{run}:resume", operation_id = "resume_run", tag = "runs",
    params(("run" = String, Path, description = "Run id, `run_…`."),
           ("Idempotency-Key" = Option<String>, Header, description = "A retry with the same key gets the same answer.")),
    request_body = Option<RunResumeRequest>,
    responses((status = 200, description = "The run that continues: this one (QUEUED) when it was paused, else a new run.", body = Run),
              (status = 400, description = "The request body could not be read.", body = crate::error::Problem),
              (status = 403, description = "You may read this run but not start runs in its project.", body = crate::error::Problem),
              (status = 404, description = "No such run, or no such committed checkpoint of it.", body = crate::error::Problem),
              (status = 409, description = "The run can't resume in its state (MRL-STATE-310), no committed checkpoint is available (MRL-STATE-311), or the selected checkpoint changed or has missing or corrupt files.", body = crate::error::Problem),
              (status = 422, description = "The run's settings no longer pass the checks.", body = crate::error::Problem)))]
async fn resume(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    row: &RunRow,
    body: &Bytes,
    key: Option<&ActionKey>,
) -> Result<Response, JobsError> {
    let req: RunResumeRequest = parse(body)?;
    let job_state: JobState = row.state.parse().map_err(|_| {
        JobsError::illegal(format!("The run is in an unknown state {}.", row.state))
    })?;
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
    let ckpt = start_point(state, db, ctx, row, req.checkpoint_id).await?;
    let in_place = job_state == JobState::Paused
        && (req.checkpoint_id.is_none() || Some(ckpt) == row.latest_committed_checkpoint_id);
    if in_place {
        return resume_in_place(state, db, ctx, row, ckpt, key).await;
    }
    let name = child_name(None, &row.name, "(resumed)");
    let sub = child_submission(&submitted(db, row).await?, row, ckpt, name, None)?;
    submit_child(state, db, ctx, row, sub, key).await
}

/// PAUSED → RESUMING → QUEUED, after the validators accept the run's settings again.
async fn resume_in_place(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    row: &RunRow,
    checkpoint: Uuid,
    key: Option<&ActionKey>,
) -> Result<Response, JobsError> {
    let submitted = submitted(db, row).await?;
    let mut sub: RunSubmission =
        serde_json::from_value(submitted).map_err(|e| bad_body(e.to_string()))?;
    sub.parent_run_id = Some(RunId::from_uuid(row.id));
    sub.parent_checkpoint_id = Some(CheckpointId::from_uuid(checkpoint));
    api::check_inputs(state, db, ctx, (row.org_id, row.project_id), &sub).await?;
    let spec = spec(db, row).await?;
    let mut scope = SubmitScope {
        org_id: row.org_id,
        project_id: row.project_id,
        kind: spec.kind.clone(),
        algorithm_id: spec.algorithm_id.clone(),
        base_model_version_id: spec.base_model_version_id,
        reward_version_id: spec.reward_version_id,
        dataset_version_ids: spec.dataset_version_ids.clone(),
        parent_checkpoint_id: Some(checkpoint),
        resources: spec.resources.clone(),
        estimate_id: None,
        notes: Default::default(),
    };
    let chains = Chains::registered(db, &state.config);
    let resolved = chains
        .resolve(&mut scope, &sub.config)
        .await
        .map_err(resolve_error)?;
    if let Validation::Rejected(problems) = chains.validate(&spec).await? {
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
    if resolved != spec.resolved
        || scope.resources != spec.resources
        || scope.reward_version_id != spec.reward_version_id
    {
        return Err(ApiError::validation(vec![FieldError::new(
            "/checkpoint_id",
            ErrorCode::FieldValue,
            "The run needs different settings to continue safely.",
            "Branch from this checkpoint to submit the updated settings as a new run.",
        )])
        .into());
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
    // This row is locked before the checkpoint, matching the publisher's lock order.
    sqlx::query("SELECT id FROM runs WHERE id = $1 FOR UPDATE")
        .bind(row.id)
        .fetch_one(&mut *tx)
        .await?;
    // A child locks the parent through its foreign key before it can claim the action.
    if let Some(key) = key {
        if let Some(id) = key.claim(&mut tx, row.id).await? {
            tx.rollback().await?;
            return answer(db, id, true).await;
        }
    }
    if CheckpointService::latest_resumable(&mut *tx, row.id).await? != Some(checkpoint) {
        return Err(JobsError::changed("resume checkpoint"));
    }
    let kind: Option<String> = sqlx::query_scalar(
        "SELECT kind FROM checkpoints WHERE id = $1 AND run_id = $2 AND state = 'COMMITTED' AND safety_status <> 'SUSPECT' FOR SHARE",
    ).bind(checkpoint).bind(row.id).fetch_optional(&mut *tx).await?;
    match kind.as_deref() {
        Some("weights_only") => return Err(incompatible_checkpoint()),
        Some(_) => {}
        None => return Err(no_checkpoint()),
    }
    chains
        .record(&mut tx, row.id, &scope)
        .await
        .map_err(resolve_error)?;
    sqlx::query("INSERT INTO run_manual_resumes (run_id) VALUES ($1) ON CONFLICT DO NOTHING")
        .bind(row.id)
        .execute(&mut *tx)
        .await?;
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
    answer(db, row.id, false).await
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

fn resolve_error(error: ResolveError) -> JobsError {
    match error {
        ResolveError::Invalid(errors) => ApiError::validation(errors).into(),
        ResolveError::Seam(error) => JobsError::Seam(error),
    }
}

/// Prevents a manually resumed job from training from scratch if all checkpoints disappear.
pub struct RequireResumeCheckpoint(pub Db);

#[async_trait::async_trait]
impl LaunchContributor for RequireResumeCheckpoint {
    fn name(&self) -> &'static str {
        "require_resume_checkpoint"
    }

    async fn contribute(
        &self,
        job: &crate::modules::jobs::JobRow,
        attempt: &crate::modules::jobs::AttemptRow,
        _: &Placement,
        _: &mut LaunchPlan,
    ) -> Result<(), LaunchError> {
        if let (Some(run), None) = (job.run_id, attempt.resume_from_checkpoint_id) {
            let required: bool = sqlx::query_scalar(
                "SELECT EXISTS (SELECT 1 FROM run_manual_resumes WHERE run_id = $1)",
            )
            .bind(run)
            .fetch_one(self.0.pool())
            .await
            .map_err(|e| LaunchError::Transient(e.to_string()))?;
            if required {
                return Err(LaunchError::Fail(
                    FailureClass::UserConfig,
                    "No committed checkpoint remains for this resumed run.".to_owned(),
                ));
            }
        }
        Ok(())
    }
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
        let parent: Option<(Uuid, bool)> = sqlx::query_as(concat!(
            "SELECT c.run_id, ",
            crate::modules::checkpoints::service::has_training_state!(),
            " FROM checkpoints c WHERE c.id = $1 AND c.org_id = $2
             AND c.state = 'COMMITTED' AND c.safety_status <> 'SUSPECT' FOR SHARE OF c",
        ))
        .bind(ckpt)
        .bind(scope.org_id)
        .fetch_optional(&mut **tx)
        .await
        .map_err(db_seam)?;
        let Some((parent, has_state)) = parent else {
            return Err(ResolveError::Invalid(vec![checkpoint_field(
                "The checkpoint is no longer committed.",
            )]));
        };
        if !has_state {
            return Err(ResolveError::Invalid(vec![checkpoint_field(
                "This checkpoint contains only weights. Choose one with training state, or start a new run from promoted weights.",
            )]));
        }
        if parent == run_id {
            return Ok(());
        }
        sqlx::query(
            "INSERT INTO run_action_results (org_id, principal_id, key, fingerprint, result_run_id)
             SELECT org_id, created_by, substr(submit_key, 2), submit_fingerprint, id
               FROM runs WHERE id = $1 AND starts_with(submit_key, $2)",
        )
        .bind(run_id)
        .bind(CHILD_KEY_PREFIX)
        .execute(&mut **tx)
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
        LineageWriter::link(
            tx,
            &org,
            child,
            Relation::DerivedFrom,
            NodeRef::new("run", parent),
        )
        .await
        .map_err(|e| ResolveError::Seam(e.into()))?;
        Ok(())
    }
}

fn checkpoint_field(message: &str) -> FieldError {
    FieldError::new(
        "/parent_checkpoint_id",
        ErrorCode::FieldValue,
        message,
        "Choose a COMMITTED checkpoint with training state.",
    )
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
