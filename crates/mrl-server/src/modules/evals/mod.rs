//! Evaluation Lab (P32): suites, evaluations and their results.
//!
//! - A **suite** (`evs_…`) names a set of evaluation tasks in a project. Its **versions**
//!   (`evsv_…`) hold an immutable, validated [`spec::SuiteSpec`]: tasks (`custom` tasks score
//!   an `eval.v1` dataset with built-in metrics; `lmeval` tasks run lm-evaluation-harness over
//!   one), deterministic generation settings (greedy, fixed seed) and limits.
//! - An **evaluation** (`evr_…`) is one EVAL run of a suite version on a subject: a READY
//!   model version or a COMMITTED checkpoint of the project. Starting one goes through the
//!   normal run submit ([`api::start`] builds the submission); [`submission::EvalSuites`]
//!   resolves the suite into the run config and saves the evaluation in the submit
//!   transaction, so a run and its evaluation always exist together.
//! - The run's engine is `lmeval` (python/adapters/mrl-adapter-lmeval). It commits its
//!   progress as checkpoints every few batches (a restarted attempt continues from the last
//!   one) and its results in the final checkpoint: `results.json` and `samples.jsonl`.
//! - [`verifier::EvalResults`] reads them when the job finishes, computes 95% bootstrap
//!   intervals ([`stats`]) and records the results in the transaction that completes the job;
//!   [`verifier::EvalEnded`] marks evaluations whose job ended without results.
//! - `POST /evaluations:compare` pairs two evaluations of the same suite version per sample
//!   and bootstraps the mean difference.

pub mod api;
pub mod benchmarks;
pub mod ids;
pub mod launch;
pub mod spec;
pub mod stats;
pub mod storage;
pub mod store;
pub mod submission;
pub mod verifier;

use crate::app::{AppState, ServerModule};
use crate::db::Db;
use crate::error::{FieldError, Problem, PROBLEM_JSON};
use crate::modules::jobs::JobsError;
use crate::seams::{RequestMeta, SeamError, StartupStep};
use async_trait::async_trait;
use axum::body::Body;
use axum::extract::{OriginalUri, Request};
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Router;
use mrl_domain::errors::ErrorCode as DomainCode;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// `[evals]` settings.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct EvalsConfig {
    /// Bootstrap resamples per interval (200–20000).
    pub bootstrap_resamples: u32,
    /// Most tasks in one suite (1–100).
    pub max_tasks: u32,
    /// Most samples one task may score (1–100000).
    pub max_samples_per_task: u32,
    /// Longest stored input, reference or answer, in characters (256–65536).
    pub max_text_chars: u32,
}

impl Default for EvalsConfig {
    fn default() -> Self {
        Self {
            bootstrap_resamples: 2000,
            max_tasks: 50,
            max_samples_per_task: 10_000,
            max_text_chars: 4000,
        }
    }
}

impl EvalsConfig {
    /// Settings that can't be used, in plain words.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut range = |name: &str, v: u32, lo: u32, hi: u32| {
            if !(lo..=hi).contains(&v) {
                out.push(format!("evals.{name}: use {lo}–{hi} (got {v})"));
            }
        };
        range("bootstrap_resamples", self.bootstrap_resamples, 200, 20_000);
        range("max_tasks", self.max_tasks, 1, 100);
        range(
            "max_samples_per_task",
            self.max_samples_per_task,
            1,
            100_000,
        );
        range("max_text_chars", self.max_text_chars, 256, 65_536);
        out
    }
}

/// Codes this part adds (guidance/fragments/errors/p32.yaml) or reuses.
pub mod codes {
    use mrl_domain::errors::{ErrorCode, ErrorFamily};

    const fn code(family: ErrorFamily, n: u16) -> ErrorCode {
        match ErrorCode::new(family, n) {
            Some(c) => c,
            None => panic!("error code numbers must be 1 to 999"),
        }
    }

    /// The suite spec has a problem.
    pub const SUITE_INVALID: ErrorCode = code(ErrorFamily::Val, 320);
    /// A suite with this name exists in the project.
    pub const SUITE_NAME_TAKEN: ErrorCode = code(ErrorFamily::Conflict, 320);
    /// The model version or checkpoint can't be evaluated in its state.
    pub const SUBJECT_UNUSABLE: ErrorCode = code(ErrorFamily::State, 320);
    /// The two evaluations can't be compared.
    pub const NOT_COMPARABLE: ErrorCode = code(ErrorFamily::State, 321);
    /// The evaluation's results can't be read or don't match its suite.
    pub const RESULTS_UNREADABLE: ErrorCode = code(ErrorFamily::Data, 320);
    /// Per-sample results of a sealed suite need the right to approve promotions.
    pub const SEALED: ErrorCode = code(ErrorFamily::Perm, 320);
    /// Judge metrics need BYO model providers (P39).
    pub const JUDGE_UNAVAILABLE: ErrorCode = code(ErrorFamily::Val, 321);
    /// The benchmark request (source, mapping, scoring) has a problem.
    pub const BENCHMARK_INVALID: ErrorCode = code(ErrorFamily::Val, 322);
    /// The promotion policy has a problem.
    pub const POLICY_INVALID: ErrorCode = code(ErrorFamily::Val, 323);
    /// A benchmark with this name exists in the project.
    pub const BENCHMARK_NAME_TAKEN: ErrorCode = code(ErrorFamily::Conflict, 321);
    /// The benchmark version is not READY (still importing or checking, or invalid).
    pub const BENCHMARK_NOT_READY: ErrorCode = code(ErrorFamily::State, 322);
    /// A promotion gate is not met.
    pub const GATES_NOT_MET: ErrorCode = code(ErrorFamily::State, 323);
    /// The project has no promotion policy, or the promotion is no longer open.
    pub const PROMOTION_CLOSED: ErrorCode = code(ErrorFamily::State, 324);
    /// In Team mode, the person who asked for a promotion can't approve it.
    pub const SELF_APPROVAL: ErrorCode = code(ErrorFamily::Perm, 321);
    /// The benchmark's source can't be read or mapped (`mrl_runtime.evals.benchmark`).
    pub const SOURCE_UNREADABLE: ErrorCode = code(ErrorFamily::Data, 321);
    /// A sandboxed metric scored none of the items (`mrl_runtime.evals.scoring`).
    pub const SCORING_FAILED: ErrorCode = code(ErrorFamily::Data, 322);
    /// Custom scoring scripts need Linux with bubblewrap (`mrl_runtime.evals.scoring`).
    pub const SCRIPT_NEEDS_JAIL: ErrorCode = code(ErrorFamily::Cap, 320);
}

/// A problem with a domain code and, optionally, field problems.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalProblem {
    /// The registry code.
    pub code: DomainCode,
    /// HTTP status.
    pub status: StatusCode,
    /// What happened, in plain words.
    pub detail: String,
    /// Field problems (each with its own code).
    pub errors: Vec<FieldError>,
}

/// What the Evaluation Lab modules (evals, benchmarks, promotion) return.
#[derive(Debug, thiserror::Error)]
pub enum EvalsError {
    /// Shared runs/jobs errors (404, 403, database, seams, domain codes).
    #[error(transparent)]
    Jobs(#[from] JobsError),
    /// An Evaluation Lab problem.
    #[error("{}: {}", .0.code, .0.detail)]
    Problem(EvalProblem),
}

impl EvalsError {
    /// A domain-coded problem.
    pub fn problem(code: DomainCode, status: StatusCode, detail: impl Into<String>) -> Self {
        Self::Problem(EvalProblem {
            code,
            status,
            detail: detail.into(),
            errors: Vec::new(),
        })
    }

    /// 422 with field problems; the first problem's code is the document's code.
    pub fn fields(errors: Vec<FieldError>) -> Self {
        let code = errors
            .first()
            .and_then(|e| e.code.parse().ok())
            .unwrap_or(codes::SUITE_INVALID);
        let detail = match errors.as_slice() {
            [one] => one.message.clone(),
            many => format!(
                "{} problems need a change before this can be saved.",
                many.len()
            ),
        };
        Self::Problem(EvalProblem {
            code,
            status: StatusCode::UNPROCESSABLE_ENTITY,
            detail,
            errors,
        })
    }

    /// The code string (tests and logs).
    pub fn code(&self) -> String {
        match self {
            Self::Jobs(e) => e.code(),
            Self::Problem(p) => p.code.to_string(),
        }
    }
}

impl From<crate::db::DbError> for EvalsError {
    fn from(e: crate::db::DbError) -> Self {
        Self::Jobs(e.into())
    }
}

impl From<sqlx::Error> for EvalsError {
    fn from(e: sqlx::Error) -> Self {
        Self::Jobs(e.into())
    }
}

impl From<SeamError> for EvalsError {
    fn from(e: SeamError) -> Self {
        Self::Jobs(e.into())
    }
}

impl From<crate::error::ApiError> for EvalsError {
    fn from(e: crate::error::ApiError) -> Self {
        Self::Jobs(e.into())
    }
}

impl IntoResponse for EvalsError {
    fn into_response(self) -> Response {
        match self {
            Self::Jobs(e) => e.into_response(),
            Self::Problem(p) => {
                let mut res = p.status.into_response();
                res.extensions_mut().insert(Arc::new(p));
                res
            }
        }
    }
}

/// Route layer: renders [`EvalProblem`]s as `application/problem+json`.
pub async fn render(req: Request, next: Next) -> Response {
    let instance = req
        .extensions()
        .get::<OriginalUri>()
        .map_or_else(|| req.uri().path().to_owned(), |u| u.path().to_owned());
    let trace_id = req
        .extensions()
        .get::<RequestMeta>()
        .map(|m| m.trace_id.clone())
        .unwrap_or_default();
    let res = next.run(req).await;
    let Some(p) = res.extensions().get::<Arc<EvalProblem>>().cloned() else {
        return res;
    };
    let code = p.code.to_string();
    let problem = Problem {
        r#type: format!("{}{code}", crate::error::ERROR_TYPE_BASE),
        title: p.code.title().unwrap_or("Something went wrong.").to_owned(),
        status: p.status.as_u16(),
        detail: p.detail.clone(),
        instance,
        code,
        errors: p.errors.clone(),
        trace_id,
    };
    let (mut parts, _) = res.into_parts();
    parts.extensions.remove::<Arc<EvalProblem>>();
    parts.headers.remove(header::CONTENT_LENGTH);
    parts
        .headers
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(PROBLEM_JSON));
    let body = serde_json::to_vec(&problem).unwrap_or_else(|_| b"{}".to_vec());
    Response::from_parts(parts, Body::from(body))
}

/// The `evals` module: suites, evaluations and results.
pub struct EvalsModule {
    db: Db,
    config: EvalsConfig,
    chains: Option<crate::modules::jobs::Chains>,
}

impl EvalsModule {
    /// The module for this build: its own handles on object storage (results files) and on
    /// P23's checkpoint service (verifying checkpoint subjects), shared with its chain members
    /// through [`storage`].
    pub fn new(db: Db, config: &crate::Config) -> Self {
        let store = crate::modules::artifacts::ArtifactsModule::new(db.clone(), config).store();
        // ponytail: a second checkpoint service (same database, storage and keychain), as
        // modules can't reach another module's instance; it only verifies and lists files.
        let gateway = crate::modules::nodes::NodesModule::from_config(db.clone(), config).gateway();
        let checkpoints = Arc::new(
            crate::modules::checkpoints::service::CheckpointService::new(
                db.clone(),
                store.clone(),
                crate::modules::checkpoints::service::Secrets::keychain(config),
                &gateway,
                config.checkpoints.clone(),
            ),
        );
        let chains = crate::modules::jobs::Chains::registered(&db, config);
        Self::with_parts(
            db,
            config.evals.clone(),
            store,
            Some(checkpoints),
            Some(chains),
        )
    }

    /// The module with explicit parts (tests and embedders).
    pub fn with_parts(
        db: Db,
        config: EvalsConfig,
        store: Arc<crate::modules::artifacts::ArtifactStore>,
        checkpoints: Option<Arc<crate::modules::checkpoints::service::CheckpointService>>,
        chains: Option<crate::modules::jobs::Chains>,
    ) -> Self {
        storage::register(
            &db,
            storage::Shared {
                store,
                config: config.clone(),
                checkpoints,
            },
        );
        Self { db, config, chains }
    }
}

impl ServerModule for EvalsModule {
    fn name(&self) -> &'static str {
        "evals"
    }

    fn handler_idempotency_paths(&self) -> &'static [&'static str] {
        &["/projects/{prj}/evaluations"]
    }

    fn routes(&self) -> Router<AppState> {
        api::routes(self.db.clone(), self.config.clone(), self.chains.clone())
    }

    fn openapi(&self) -> utoipa::openapi::OpenApi {
        api::openapi()
    }

    fn startup_steps(&self) -> Vec<Arc<dyn StartupStep>> {
        vec![Arc::new(CheckSettings(self.config.clone()))]
    }
}

/// Startup step: refuses `[evals]` settings that can't be used.
pub struct CheckSettings(EvalsConfig);

#[async_trait]
impl StartupStep for CheckSettings {
    fn name(&self) -> &str {
        "evals.settings"
    }

    async fn run(&self) -> Result<(), SeamError> {
        let problems = self.0.problems();
        if problems.is_empty() {
            Ok(())
        } else {
            Err(SeamError::new("evals", problems.join("; ")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_ranges_are_checked() {
        assert!(EvalsConfig::default().problems().is_empty());
        let bad = EvalsConfig {
            bootstrap_resamples: 10,
            max_text_chars: 1,
            ..EvalsConfig::default()
        };
        assert_eq!(bad.problems().len(), 2, "{:?}", bad.problems());
    }

    #[test]
    fn every_code_is_registered_and_catalogued() {
        for c in [
            codes::SUITE_INVALID,
            codes::SUITE_NAME_TAKEN,
            codes::SUBJECT_UNUSABLE,
            codes::NOT_COMPARABLE,
            codes::RESULTS_UNREADABLE,
            codes::SEALED,
            codes::JUDGE_UNAVAILABLE,
            codes::BENCHMARK_INVALID,
            codes::POLICY_INVALID,
            codes::BENCHMARK_NAME_TAKEN,
            codes::BENCHMARK_NOT_READY,
            codes::GATES_NOT_MET,
            codes::PROMOTION_CLOSED,
            codes::SELF_APPROVAL,
            codes::SOURCE_UNREADABLE,
            codes::SCORING_FAILED,
            codes::SCRIPT_NEEDS_JAIL,
        ] {
            assert!(c.title().is_some(), "{c} missing from mrl-domain");
            assert!(
                !crate::modules::jobs::error::hint_for(&c.to_string()).is_empty(),
                "{c} has no guidance steps"
            );
        }
    }
}
