//! The three extension chains later parts plug into.
//!
//! - [`JobValidator`]s decide whether a submitted job may be queued (P24 adds the engine
//!   capability check). A job is queued only when no member rejects it and at least one
//!   member vouches for it; with none vouching it is REJECTED with MRL-CAP-001.
//! - [`CompletionVerifier`]s decide whether a FINALIZING job may become COMPLETED (P23 adds
//!   checkpoint and metric checks). With none verifying it, it FAILS with VERIFICATION_FAILED.
//! - [`SubmissionResolver`]s turn the submitted config into the resolved one (P28 adds
//!   presets and defaults). With none registered the config is kept as submitted.
//!
//! Each part adds one line inside its block in [`Chains::registered`], like
//! `Arc::new(crate::modules::engines::CapabilityValidator::new(db.clone())),`.

use super::error::{codes, JobsError};
use super::model::{JobRow, Rejection};
use crate::app::AppState;
use crate::db::Db;
use crate::error::FieldError;
use crate::modules::runs::api::RunSubmission;
use crate::seams::{RequestContext, SeamError};
use async_trait::async_trait;
use mrl_domain::capability::matcher::Placement;
use mrl_domain::failure::{FailureClass, FailureCode};
use mrl_domain::resources::ResourceRequest;
use sqlx::Row;
use std::sync::Arc;
use uuid::Uuid;

/// What a validator sees: the job as it would be queued.
#[derive(Debug, Clone, PartialEq)]
pub struct JobSpec {
    /// Owning org.
    pub org_id: Uuid,
    /// Owning project.
    pub project_id: Uuid,
    /// `TRAIN` or `EVAL` for runs.
    pub kind: String,
    /// The method, like `sft`.
    pub algorithm_id: String,
    /// The model version to start from.
    pub base_model_version_id: Uuid,
    /// The reward version, if any.
    pub reward_version_id: Option<Uuid>,
    /// Dataset versions.
    pub dataset_version_ids: Vec<Uuid>,
    /// The resolved config (after every [`SubmissionResolver`]).
    pub resolved: serde_json::Value,
    /// What the job asks the scheduler for.
    pub resources: ResourceRequest,
    /// Longest allowed run time.
    pub max_runtime_seconds: Option<i64>,
}

impl JobSpec {
    /// The immutable inputs and engine pin for an existing run, including legacy jobs
    /// whose resource request contains a snapshot of the submit-time inventory.
    pub(crate) async fn stored(
        db: &Db,
        org: Uuid,
        run: Uuid,
    ) -> Result<(Self, Option<Uuid>), JobsError> {
        let row = sqlx::query(
            "SELECT r.project_id, r.algorithm_id, r.engine_version_id, r.base_model_version_id,
                    r.reward_version_id, c.resolved, c.dataset_version_ids, j.resource_request,
                    j.max_runtime_seconds, j.kind
             FROM runs r JOIN run_configs c ON c.run_id = r.id AND c.org_id = r.org_id
             JOIN jobs j ON j.run_id = r.id AND j.org_id = r.org_id
             WHERE r.id = $1 AND r.org_id = $2",
        )
        .bind(run)
        .bind(org)
        .fetch_optional(db.pool())
        .await?
        .ok_or_else(|| JobsError::not_found("run config"))?;
        let spec = Self {
            org_id: org,
            project_id: row.try_get("project_id")?,
            kind: row.try_get("kind")?,
            algorithm_id: row.try_get("algorithm_id")?,
            base_model_version_id: row.try_get("base_model_version_id")?,
            reward_version_id: row.try_get("reward_version_id")?,
            dataset_version_ids: row.try_get("dataset_version_ids")?,
            resolved: row.try_get("resolved")?,
            resources: serde_json::from_value(row.try_get("resource_request")?).map_err(|e| {
                JobsError::illegal(format!("The run's resource request can't be read: {e}."))
            })?,
            max_runtime_seconds: row.try_get("max_runtime_seconds")?,
        };
        Ok((spec, row.try_get("engine_version_id")?))
    }
}

/// A validator's answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Nothing to say about this job (not this validator's engine or method).
    Abstain,
    /// Checked and runnable: this validator vouches for the job.
    Accept,
    /// Checked and runnable on this engine version (`engine_versions.id`); the run records it.
    AcceptEngine(Uuid),
    /// Problems found; the job is REJECTED with them.
    Reject(Vec<Rejection>),
}

/// Decides whether a job may be queued.
#[async_trait]
pub trait JobValidator: Send + Sync {
    /// Short name for logs, like `schema`.
    fn name(&self) -> &'static str;
    /// Checks `spec`. `Err` fails the submit request (503) and changes nothing.
    async fn validate(&self, spec: &JobSpec) -> Result<Verdict, SeamError>;

    /// The engine validator also records the machines and GPUs it checked.
    async fn validate_for_placement(
        &self,
        spec: &JobSpec,
        _placement: &mut Placement,
    ) -> Result<Verdict, SeamError> {
        self.validate(spec).await
    }

    /// Refresh only runtime eligibility for a queued run. Submit policies do not run again.
    async fn pinned_placement(
        &self,
        _spec: &JobSpec,
        _engine: Uuid,
    ) -> Result<Option<Placement>, SeamError> {
        Ok(None)
    }
}

/// A verifier's answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verification {
    /// Nothing to say about this job.
    Abstain,
    /// The results are complete and sound.
    Verified,
    /// The results are not acceptable; the job FAILS with VERIFICATION_FAILED.
    Failed(Rejection),
    /// Checking failed for a passing reason (like storage being down); retry later.
    RetryLater(String),
}

/// A durable change that belongs in the transaction applying a verified outcome.
#[async_trait]
pub trait CompletionWrite: std::fmt::Debug + Send + Sync {
    /// Applies the change after the job snapshot has been checked.
    async fn commit(&self, tx: &mut crate::db::Tx) -> Result<(), SeamError>;
}

/// A decision and any durable write it needs.
pub type PreparedVerification = (Verification, Option<Arc<dyn CompletionWrite>>);

/// Decides whether a FINALIZING job may become COMPLETED.
#[async_trait]
pub trait CompletionVerifier: Send + Sync {
    /// Short name for logs.
    fn name(&self) -> &'static str;
    /// Checks the finished `job`.
    async fn verify(&self, job: &JobRow) -> Result<Verification, SeamError>;

    /// Checks outputs before the guarded transaction, and prepares any write it needs.
    async fn prepare(&self, job: &JobRow) -> Result<PreparedVerification, SeamError> {
        Ok((self.verify(job).await?, None))
    }
}

/// Why a resolver refused a submission.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ResolveError {
    /// The submission names something the resolver can't use (422).
    #[error("{} field(s) need a change", .0.len())]
    Invalid(Vec<FieldError>),
    /// The resolver's backend failed (503).
    #[error(transparent)]
    Seam(#[from] SeamError),
}

/// What a submission is for, so a resolver can pick defaults for its method.
#[derive(Debug, Clone)]
pub struct SubmitScope {
    /// The org.
    pub org_id: Uuid,
    /// The project.
    pub project_id: Uuid,
    /// The job kind (`TRAIN`, `EVAL`, …).
    pub kind: String,
    /// The method, like `sft`.
    pub algorithm_id: String,
    /// The model version to start from.
    pub base_model_version_id: Uuid,
    /// Dataset versions.
    pub dataset_version_ids: Vec<Uuid>,
    /// The reward version, if any.
    pub reward_version_id: Option<Uuid>,
    /// The checkpoint the run starts from; submit has already checked the caller may read it.
    pub parent_checkpoint_id: Option<Uuid>,
    /// What the job asks the scheduler for. A resolver may narrow it (like a role's
    /// `min_vram_bytes`) but keeps the pool and node constraints the submitter set.
    pub resources: ResourceRequest,
    /// The estimate this run's config points at; the resolver that sets it saves the row in
    /// `record` (submit writes it to `run_configs.estimate_id`).
    pub estimate_id: Option<Uuid>,
    /// What resolvers decided, keyed by resolver name; each saves its own in `record`.
    pub notes: serde_json::Map<String, serde_json::Value>,
}

/// Turns the submitted config into the resolved one.
#[async_trait]
pub trait SubmissionResolver: Send + Sync {
    /// Short name for logs.
    fn name(&self) -> &'static str;
    /// Checks the caller's current permission on every submission, including replays.
    async fn authorize(
        &self,
        _state: &AppState,
        _ctx: &RequestContext,
        _scope: (Uuid, Uuid),
        _submission: &RunSubmission,
    ) -> Result<(), JobsError> {
        Ok(())
    }
    /// Returns the config after this step; `resolved` is the output of the previous member.
    async fn resolve(
        &self,
        scope: &mut SubmitScope,
        submitted: &serde_json::Value,
        resolved: serde_json::Value,
    ) -> Result<serde_json::Value, ResolveError>;
    /// Saves what `resolve` decided, in the submit transaction once the run row exists.
    /// Validate (a dry run) never calls it. `Err` fails the submit and saves nothing;
    /// `Invalid` answers 422 (like a pin that changed before this transaction locked it).
    async fn record(
        &self,
        tx: &mut crate::Tx,
        run_id: Uuid,
        scope: &SubmitScope,
    ) -> Result<(), ResolveError> {
        let _ = (tx, run_id, scope);
        Ok(())
    }
}

/// The default validator: checks the submission's own rules. It never vouches for a job.
pub struct SchemaChecks;

#[async_trait]
impl JobValidator for SchemaChecks {
    fn name(&self) -> &'static str {
        "schema"
    }

    async fn validate(&self, spec: &JobSpec) -> Result<Verdict, SeamError> {
        let mut problems = Vec::new();
        if let Err(e) = spec.resources.validate() {
            problems.push(Rejection::new(
                codes::FIELD_VALUE,
                Some("/resources"),
                format!("The resource request can't be placed: {e}."),
            ));
        }
        if spec.kind == "TRAIN" && spec.dataset_version_ids.is_empty() {
            problems.push(Rejection::new(
                codes::FIELD_MISSING,
                Some("/dataset_version_ids"),
                "A training run needs at least one dataset version.",
            ));
        }
        if !spec.resolved.is_object() {
            problems.push(Rejection::new(
                codes::FIELD_VALUE,
                Some("/config"),
                "The run config must be a JSON object.",
            ));
        }
        Ok(if problems.is_empty() {
            Verdict::Abstain
        } else {
            Verdict::Reject(problems)
        })
    }
}

/// The outcome of the validator chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Validation {
    /// Queue the job, on the engine version a validator picked (if any).
    Accepted(Option<Uuid>),
    /// Reject it with these problems (never empty).
    Rejected(Vec<Rejection>),
}

/// A verifier decision tied to the job snapshot the chain inspected.
#[derive(Debug, Clone)]
pub struct Completion {
    snapshot: (Uuid, Uuid, i64, i64),
    outcome: CompletionOutcome,
    writes: Vec<Arc<dyn CompletionWrite>>,
}

impl Completion {
    fn new(job: &JobRow, outcome: CompletionOutcome) -> Self {
        Self {
            snapshot: (job.org_id, job.id, job.state_version, job.epoch),
            outcome,
            writes: Vec::new(),
        }
    }

    pub(super) fn for_job(
        self,
        job: &JobRow,
    ) -> Option<(CompletionOutcome, Vec<Arc<dyn CompletionWrite>>)> {
        (self.snapshot == (job.org_id, job.id, job.state_version, job.epoch))
            .then_some((self.outcome, self.writes))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum CompletionOutcome {
    /// Complete the job.
    Verified,
    /// Fail it with VERIFICATION_FAILED.
    Failed(Rejection),
    /// Retry later (INFRA_TRANSIENT).
    RetryLater(String),
}

/// Every registered chain member, in order. Cheap to clone.
#[derive(Clone)]
pub struct Chains {
    validators: Arc<[Arc<dyn JobValidator>]>,
    verifiers: Arc<[Arc<dyn CompletionVerifier>]>,
    resolvers: Arc<[Arc<dyn SubmissionResolver>]>,
}

impl Chains {
    fn validators(
        db: &Db,
        config: &crate::Config,
        capability: crate::modules::engines::CapabilityValidator,
        candidate: Option<&crate::modules::preflight::MachineFacts>,
    ) -> Vec<Arc<dyn JobValidator>> {
        vec![
            Arc::new(SchemaChecks),
            // <mrl:job-validators> Validators go right below this line.
            Arc::new(capability.clone()),
            // <mrl:job-validators P26> P26 validators go right below this line.
            Arc::new(crate::modules::models::gates::ModelGates::new(db.clone())),
            // <mrl:job-validators P28> P28 validators go right below this line.
            Arc::new(
                crate::modules::submission::policy::MethodPolicy::with_capability(
                    db.clone(),
                    capability,
                ),
            ),
            Arc::new(
                crate::modules::submission::policy::Guardian::new(db.clone(), config.submission)
                    .with_candidate(candidate),
            ),
            // <mrl:job-validators P31> P31 validators go right below this line.
            // <mrl:job-validators P32> P32 validators go right below this line.
            // <mrl:job-validators P33> P33 validators go right below this line.
            // <mrl:job-validators P34> P34 validators go right below this line.
            // <mrl:job-validators P35> P35 validators go right below this line.
            // <mrl:job-validators P36> P36 validators go right below this line.
            // <mrl:job-validators P37> P37 validators go right below this line.
            // <mrl:job-validators P38> P38 validators go right below this line.
            // <mrl:job-validators P39> P39 validators go right below this line.
            // <mrl:job-validators P40> P40 validators go right below this line.
            // <mrl:job-validators P41> P41 validators go right below this line.
            // <mrl:job-validators P42> P42 validators go right below this line.
            // <mrl:job-validators P43> P43 validators go right below this line.
            // <mrl:job-validators P44> P44 validators go right below this line.
            std::sync::Arc::new(crate::modules::gang::Preflight(db.clone())),
            // <mrl:job-validators P45> P45 validators go right below this line.
            // <mrl:job-validators P46> P46 validators go right below this line.
            // <mrl:job-validators P47> P47 validators go right below this line.
            // <mrl:job-validators P48> P48 validators go right below this line.
            // <mrl:job-validators P49> P49 validators go right below this line.
            // <mrl:job-validators P50> P50 validators go right below this line.
        ]
    }

    // Only validation needs the candidate. Reuse the registered resolvers and verifiers.
    pub(crate) fn for_candidate(
        &self,
        db: &Db,
        config: &crate::Config,
        capability: crate::modules::engines::CapabilityValidator,
        candidate: &crate::modules::preflight::MachineFacts,
    ) -> Self {
        Self {
            validators: Self::validators(db, config, capability, Some(candidate)).into(),
            ..self.clone()
        }
    }

    /// The members this build registers. Each part adds one line inside its block; a member
    /// with settings reads them from `config` (like P28's `config.submission`).
    pub fn registered(db: &Db, config: &crate::Config) -> Self {
        Self::new(
            Self::validators(
                db,
                config,
                crate::modules::engines::CapabilityValidator::new(db.clone()),
                None,
            ),
            vec![
                // <mrl:completion-verifiers> Verifiers go right below this line.
                Arc::new(crate::modules::builtin::OutputsVerifier::new(db.clone())),
                Arc::new(crate::modules::checkpoints::FinalCheckpointVerifier::new(
                    db.clone(),
                )),
                // <mrl:completion-verifiers P26> P26 verifiers go right below this line.
                Arc::new(crate::modules::models::outputs::ModelOutputs::new(
                    db.clone(),
                    Some(config),
                )),
                // <mrl:completion-verifiers P27> P27 verifiers go right below this line.
                Arc::new(crate::modules::datasets::work::DatasetVerifier::new(
                    db.clone(),
                )),
                // <mrl:completion-verifiers P28> P28 verifiers go right below this line.
                Arc::new(crate::modules::submission::probe::ProbeVerifier),
                // <mrl:completion-verifiers P29> P29 verifiers go right below this line.
                Arc::new(crate::modules::rewards::verifier::ReportVerifier::registered(db.clone())),
                // <mrl:completion-verifiers P31> P31 verifiers go right below this line.
                // <mrl:completion-verifiers P32> P32 verifiers go right below this line.
                Arc::new(crate::modules::evals::verifier::EvalResults::new(
                    db.clone(),
                )),
                Arc::new(crate::modules::evals::verifier::EvalScored::new(db.clone())),
                Arc::new(
                    crate::modules::evals::benchmarks::verifier::BenchmarkSteps::new(db.clone()),
                ),
                // <mrl:completion-verifiers P33> P33 verifiers go right below this line.
                Arc::new(crate::modules::doctor::link::LinkCheckVerifier::new(
                    db.clone(),
                    config,
                )),
                // <mrl:completion-verifiers P34> P34 verifiers go right below this line.
                // <mrl:completion-verifiers P35> P35 verifiers go right below this line.
                // <mrl:completion-verifiers P36> P36 verifiers go right below this line.
                // <mrl:completion-verifiers P37> P37 verifiers go right below this line.
                // <mrl:completion-verifiers P38> P38 verifiers go right below this line.
                // <mrl:completion-verifiers P39> P39 verifiers go right below this line.
                Arc::new(crate::modules::providers::verifier::ProviderResults::new(
                    db, config,
                )),
                Arc::new(crate::modules::feedback::generate::GeneratedItems(
                    db.clone(),
                )),
                Arc::new(crate::modules::feedback::label::JudgeLabels::new(
                    db.clone(),
                )),
                // <mrl:completion-verifiers P40> P40 verifiers go right below this line.
                // <mrl:completion-verifiers P41> P41 verifiers go right below this line.
                // <mrl:completion-verifiers P42> P42 verifiers go right below this line.
                // <mrl:completion-verifiers P43> P43 verifiers go right below this line.
                // <mrl:completion-verifiers P44> P44 verifiers go right below this line.
                std::sync::Arc::new(crate::modules::gang::ConvertedModel(
                    db.clone(),
                    crate::modules::artifacts::ArtifactsModule::new(db.clone(), config).store(),
                )),
                // <mrl:completion-verifiers P45> P45 verifiers go right below this line.
                // <mrl:completion-verifiers P46> P46 verifiers go right below this line.
                // <mrl:completion-verifiers P47> P47 verifiers go right below this line.
                // <mrl:completion-verifiers P48> P48 verifiers go right below this line.
                std::sync::Arc::new(crate::modules::llama_cpp::GgufOutputs(
                    db.clone(),
                    crate::modules::artifacts::ArtifactsModule::new(db.clone(), config).store(),
                )),
                // <mrl:completion-verifiers P49> P49 verifiers go right below this line.
                // <mrl:completion-verifiers P50> P50 verifiers go right below this line.
            ],
            vec![
                // <mrl:submission-resolvers P29> P29 resolvers go right below this line.
                Arc::new(crate::modules::rewards::submission::RewardVersions::new(
                    db.clone(),
                )),
                // <mrl:submission-resolvers P31> P31 resolvers go right below this line.
                Arc::new(crate::modules::runs::branch::BranchLineage),
                // <mrl:submission-resolvers P32> P32 resolvers go right below this line.
                Arc::new(crate::modules::evals::submission::EvalSuites::new(
                    db.clone(),
                )),
                // <mrl:submission-resolvers P33> P33 resolvers go right below this line.
                // <mrl:submission-resolvers P34> P34 resolvers go right below this line.
                // <mrl:submission-resolvers P35> P35 resolvers go right below this line.
                // <mrl:submission-resolvers P36> P36 resolvers go right below this line.
                // <mrl:submission-resolvers P37> P37 resolvers go right below this line.
                std::sync::Arc::new(crate::modules::safety::MonitorSettings),
                // <mrl:submission-resolvers P38> P38 resolvers go right below this line.
                // <mrl:submission-resolvers P39> P39 resolvers go right below this line.
                // <mrl:submission-resolvers P40> P40 resolvers go right below this line.
                // <mrl:submission-resolvers P41> P41 resolvers go right below this line.
                // <mrl:submission-resolvers P42> P42 resolvers go right below this line.
                // <mrl:submission-resolvers P43> P43 resolvers go right below this line.
                // <mrl:submission-resolvers P44> P44 resolvers go right below this line.
                // <mrl:submission-resolvers P45> P45 resolvers go right below this line.
                // <mrl:submission-resolvers P46> P46 resolvers go right below this line.
                // <mrl:submission-resolvers P47> P47 resolvers go right below this line.
                // <mrl:submission-resolvers P48> P48 resolvers go right below this line.
                std::sync::Arc::new(crate::modules::teacher::AdvancedSteps),
                // <mrl:submission-resolvers P49> P49 resolvers go right below this line.
                // <mrl:submission-resolvers P50> P50 resolvers go right below this line.
                // <mrl:submission-resolvers> Resolvers go right below this line.
                Arc::new(crate::modules::submission::resolve::Presets::new(
                    db.clone(),
                    config.submission,
                )),
            ],
        )
    }

    /// Chains with exactly these members (tests use this).
    pub fn new(
        validators: Vec<Arc<dyn JobValidator>>,
        verifiers: Vec<Arc<dyn CompletionVerifier>>,
        resolvers: Vec<Arc<dyn SubmissionResolver>>,
    ) -> Self {
        Self {
            validators: validators.into(),
            verifiers: verifiers.into(),
            resolvers: resolvers.into(),
        }
    }

    /// Runs every validator. Rejections from all members are collected.
    pub async fn validate(&self, spec: &JobSpec) -> Result<Validation, SeamError> {
        Ok(self.validate_for_placement(spec).await?.0)
    }

    /// Return eligibility from the same inventory and engine choice as validation.
    pub async fn validate_for_placement(
        &self,
        spec: &JobSpec,
    ) -> Result<(Validation, Placement), SeamError> {
        let mut placement = Placement::new();
        let mut problems = Vec::new();
        let mut vouched = false;
        let mut engine = None;
        for v in self.validators.iter() {
            match v.validate_for_placement(spec, &mut placement).await? {
                Verdict::Abstain => {}
                Verdict::Accept => vouched = true,
                Verdict::AcceptEngine(id) => {
                    if engine.is_some_and(|e| e != id) {
                        return Err(SeamError::new(
                            "jobs",
                            "Two validators picked different engine versions for this job.",
                        ));
                    }
                    vouched = true;
                    engine = Some(id);
                }
                Verdict::Reject(p) => problems.extend(p),
            }
        }
        if problems.is_empty() && !vouched {
            problems.push(Rejection::new(
                codes::NO_ENGINE,
                Some("/algorithm_id"),
                format!(
                    "No engine is registered for the method `{}` yet, so the app can't check that this run can work.",
                    spec.algorithm_id
                ),
            ));
        }
        Ok(if problems.is_empty() {
            (Validation::Accepted(engine), placement)
        } else {
            // A dry run replaces a stale preflight verdict with a fresh probe. Keep
            // the engine's limits on where that probe may run.
            (Validation::Rejected(problems), placement)
        })
    }

    /// No match means the pinned run must wait for compatible inventory.
    pub(crate) async fn pinned_placement(
        &self,
        spec: &JobSpec,
        engine: Uuid,
    ) -> Result<Option<Placement>, SeamError> {
        for validator in self.validators.iter() {
            if let Some(placement) = validator.pinned_placement(spec, engine).await? {
                return Ok(Some(placement));
            }
        }
        Ok(None)
    }

    /// Runs every verifier: any failure fails, else any retry retries, else one verification completes.
    pub async fn verify(&self, job: &JobRow) -> Result<Completion, SeamError> {
        let mut retry = None;
        let mut verified = false;
        let mut writes = Vec::new();
        for v in self.verifiers.iter() {
            let (decision, write) = v.prepare(job).await?;
            match decision {
                Verification::Abstain => {}
                Verification::Verified => {
                    verified = true;
                    writes.extend(write);
                }
                Verification::Failed(r) => {
                    let mut completion = Completion::new(job, CompletionOutcome::Failed(r));
                    completion.writes.extend(write);
                    return Ok(completion);
                }
                Verification::RetryLater(why) => retry = Some(why),
            }
        }
        let outcome = match (retry, verified) {
            (Some(why), _) => CompletionOutcome::RetryLater(why),
            (None, true) => CompletionOutcome::Verified,
            (None, false) => CompletionOutcome::Failed(Rejection::failure(
                FailureCode::class_only(FailureClass::VerificationFailed),
                "No checker is registered to confirm this job's results, so it can't be marked complete.",
            )),
        };
        let mut completion = Completion::new(job, outcome);
        if completion.outcome == CompletionOutcome::Verified {
            completion.writes = writes;
        }
        Ok(completion)
    }

    /// Checks each resolver's submission permissions before looking up the replay key.
    pub async fn authorize_submission(
        &self,
        state: &AppState,
        ctx: &RequestContext,
        scope: (Uuid, Uuid),
        submission: &RunSubmission,
    ) -> Result<(), JobsError> {
        for resolver in self.resolvers.iter() {
            resolver.authorize(state, ctx, scope, submission).await?;
        }
        Ok(())
    }

    /// Runs every resolver in order, starting from the submitted config.
    pub async fn resolve(
        &self,
        scope: &mut SubmitScope,
        submitted: &serde_json::Value,
    ) -> Result<serde_json::Value, ResolveError> {
        let mut resolved = submitted.clone();
        for r in self.resolvers.iter() {
            resolved = r.resolve(scope, submitted, resolved).await?;
        }
        Ok(resolved)
    }

    /// Lets every resolver save its decision for the new run `run_id`, in `tx`.
    pub async fn record(
        &self,
        tx: &mut crate::Tx,
        run_id: Uuid,
        scope: &SubmitScope,
    ) -> Result<(), ResolveError> {
        for r in self.resolvers.iter() {
            r.record(tx, run_id, scope).await?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mrl_domain::resources::{GpuConstraints, RoleRequest, WorkloadRole};

    fn spec() -> JobSpec {
        JobSpec {
            org_id: Uuid::nil(),
            project_id: Uuid::nil(),
            kind: "TRAIN".into(),
            algorithm_id: "sft".into(),
            base_model_version_id: Uuid::nil(),
            reward_version_id: None,
            dataset_version_ids: vec![Uuid::nil()],
            resolved: serde_json::json!({}),
            resources: ResourceRequest {
                roles: vec![RoleRequest {
                    role: WorkloadRole::Trainer,
                    replicas: 1,
                    gpu_count: 1,
                    gpu: GpuConstraints::default(),
                    node_ids: vec![],
                    cpu_millis: 1000,
                    mem_bytes: 1 << 30,
                }],
            },
            max_runtime_seconds: None,
        }
    }

    struct Fixed(Verdict);
    #[async_trait]
    impl JobValidator for Fixed {
        fn name(&self) -> &'static str {
            "fixed"
        }
        async fn validate(&self, _: &JobSpec) -> Result<Verdict, SeamError> {
            Ok(self.0.clone())
        }
    }

    #[tokio::test]
    async fn default_chain_rejects_with_no_engine() {
        let chains = Chains::new(vec![Arc::new(SchemaChecks)], vec![], vec![]);
        let Validation::Rejected(p) = chains.validate(&spec()).await.unwrap() else {
            panic!("expected a rejection");
        };
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].code, "MRL-CAP-001");
        assert_eq!(p[0].path.as_deref(), Some("/algorithm_id"));
        assert!(p[0].message.contains("`sft`"));
        assert!(p[0].hint.contains("Pick another method"), "{}", p[0].hint);
    }

    #[tokio::test]
    async fn schema_problems_are_listed_and_no_engine_is_not_added() {
        let chains = Chains::new(vec![Arc::new(SchemaChecks)], vec![], vec![]);
        let mut s = spec();
        s.dataset_version_ids.clear();
        s.resources.roles.clear();
        s.resolved = serde_json::json!([1]);
        let Validation::Rejected(p) = chains.validate(&s).await.unwrap() else {
            panic!("expected a rejection");
        };
        let paths: Vec<_> = p.iter().filter_map(|r| r.path.as_deref()).collect();
        assert_eq!(paths, ["/resources", "/dataset_version_ids", "/config"]);
    }

    #[tokio::test]
    async fn an_accepting_member_queues_unless_another_rejects() {
        let accept: Arc<dyn JobValidator> = Arc::new(Fixed(Verdict::Accept));
        let chains = Chains::new(vec![Arc::new(SchemaChecks), accept.clone()], vec![], vec![]);
        assert_eq!(
            chains.validate(&spec()).await.unwrap(),
            Validation::Accepted(None)
        );
        let reject = Arc::new(Fixed(Verdict::Reject(vec![Rejection::new(
            codes::NO_ENGINE,
            None,
            "no",
        )])));
        let chains = Chains::new(vec![accept, reject], vec![], vec![]);
        assert!(matches!(
            chains.validate(&spec()).await.unwrap(),
            Validation::Rejected(_)
        ));
    }

    #[tokio::test]
    async fn the_picked_engine_is_kept_and_two_picks_must_agree() {
        let (a, b) = (Uuid::from_u128(1), Uuid::from_u128(2));
        let pick = |id| -> Arc<dyn JobValidator> { Arc::new(Fixed(Verdict::AcceptEngine(id))) };
        let accept: Arc<dyn JobValidator> = Arc::new(Fixed(Verdict::Accept));
        let chains = Chains::new(vec![accept, pick(a), pick(a)], vec![], vec![]);
        assert_eq!(
            chains.validate(&spec()).await.unwrap(),
            Validation::Accepted(Some(a))
        );
        let chains = Chains::new(vec![pick(a), pick(b)], vec![], vec![]);
        assert!(chains.validate(&spec()).await.is_err());
    }

    struct Says(Verification);
    #[async_trait]
    impl CompletionVerifier for Says {
        fn name(&self) -> &'static str {
            "says"
        }
        async fn verify(&self, _: &JobRow) -> Result<Verification, SeamError> {
            Ok(self.0.clone())
        }
    }

    fn job() -> JobRow {
        let now = time::OffsetDateTime::UNIX_EPOCH;
        JobRow {
            id: Uuid::nil(),
            org_id: Uuid::nil(),
            project_id: Uuid::nil(),
            kind: "TRAIN".into(),
            run_id: Some(Uuid::nil()),
            subject_ref: None,
            state: "FINALIZING".into(),
            state_version: 1,
            version: 1,
            state_reason: None,
            failure_class: None,
            epoch: 1,
            priority: 0,
            pool_id: None,
            resource_request: serde_json::json!({}),
            retry_policy: serde_json::json!({}),
            retries_used: serde_json::json!({}),
            current_attempt_id: None,
            queued_at: None,
            started_at: None,
            finished_at: None,
            next_eligible_at: None,
            max_runtime_seconds: None,
            created_by: "u".into(),
            created_at: now,
            updated_at: now,
        }
    }

    #[tokio::test]
    async fn verifier_chain_rules() {
        let none = Chains::new(vec![], vec![], vec![]);
        let CompletionOutcome::Failed(r) = none.verify(&job()).await.unwrap().outcome else {
            panic!("no verifier must fail");
        };
        assert_eq!(r.code, "VERIFICATION_FAILED");
        let ok: Arc<dyn CompletionVerifier> = Arc::new(Says(Verification::Verified));
        let retry: Arc<dyn CompletionVerifier> =
            Arc::new(Says(Verification::RetryLater("storage down".into())));
        let fail: Arc<dyn CompletionVerifier> = Arc::new(Says(Verification::Failed(
            Rejection::new(codes::FIELD_VALUE, None, "bad"),
        )));
        let c = |v: Vec<Arc<dyn CompletionVerifier>>| Chains::new(vec![], v, vec![]);
        assert_eq!(
            c(vec![ok.clone()]).verify(&job()).await.unwrap().outcome,
            CompletionOutcome::Verified
        );
        assert_eq!(
            c(vec![ok.clone(), retry.clone()])
                .verify(&job())
                .await
                .unwrap()
                .outcome,
            CompletionOutcome::RetryLater("storage down".into())
        );
        assert!(matches!(
            c(vec![retry, fail, ok])
                .verify(&job())
                .await
                .unwrap()
                .outcome,
            CompletionOutcome::Failed(_)
        ));
    }

    struct AddKey;
    #[async_trait]
    impl SubmissionResolver for AddKey {
        fn name(&self) -> &'static str {
            "add-key"
        }
        async fn resolve(
            &self,
            scope: &mut SubmitScope,
            _: &serde_json::Value,
            mut resolved: serde_json::Value,
        ) -> Result<serde_json::Value, ResolveError> {
            resolved["lr"] = serde_json::json!(0.1);
            resolved["method"] = serde_json::json!(scope.algorithm_id);
            scope.resources.roles[0].gpu.min_vram_bytes = Some(24 << 30);
            scope
                .notes
                .insert("add-key".into(), serde_json::json!("fits"));
            Ok(resolved)
        }
    }

    #[tokio::test]
    async fn resolvers_fold_in_order_and_default_keeps_config() {
        let submitted = serde_json::json!({"epochs": 1});
        let mut scope = SubmitScope {
            org_id: Uuid::nil(),
            project_id: Uuid::nil(),
            kind: "TRAIN".into(),
            algorithm_id: "sft".into(),
            base_model_version_id: Uuid::nil(),
            dataset_version_ids: vec![],
            reward_version_id: None,
            parent_checkpoint_id: None,
            resources: crate::modules::runs::api::default_resources(),
            estimate_id: None,
            notes: serde_json::Map::new(),
        };
        let none = Chains::new(vec![], vec![], vec![]);
        assert_eq!(
            none.resolve(&mut scope, &submitted).await.unwrap(),
            submitted
        );
        assert_eq!(
            scope.resources,
            crate::modules::runs::api::default_resources()
        );
        let one = Chains::new(vec![], vec![], vec![Arc::new(AddKey)]);
        assert_eq!(
            one.resolve(&mut scope, &submitted).await.unwrap(),
            serde_json::json!({"epochs": 1, "lr": 0.1, "method": "sft"})
        );
        // Resolvers may narrow the request and leave notes for `record`.
        assert_eq!(scope.resources.roles[0].gpu.min_vram_bytes, Some(24 << 30));
        assert_eq!(scope.notes["add-key"], "fits");
    }
}
