//! The submission resolver for EVAL runs: turns `config.eval` into what the `lmeval` engine
//! reads and saves the evaluation (and its lineage) in the submit transaction.
//!
//! An EVAL run is submitted with method `eval`, the subject's model version as
//! `base_model_version_id`, and
//! `config.eval = {suite_version_id, checkpoint_id?, baseline_evaluation_id?}`. The suite
//! version's datasets become the run's dataset versions (staged as `dataset_<n>`); a
//! checkpoint subject must be COMMITTED, in the project, and of a run on that model version.
//! The resolved config's `engine` block is `{suite, evaluation_id, subject}`.

use super::spec::SuiteSpec;
use super::{codes, ids, store};
use crate::app::AppState;
use crate::db::{Db, Tx};
use crate::error::{ErrorCode, FieldError};
use crate::modules::artifacts::LOCAL_ORG;
use crate::modules::checkpoints::service::{lock_row, lock_run};
use crate::modules::jobs::{scope, JobsError, ResolveError, SubmissionResolver, SubmitScope};
use crate::modules::lineage::{LineageWriter, NodeRef, Relation};
use crate::modules::runs::api::{RunKind, RunSubmission};
use crate::seams::{RequestContext, SeamError};
use async_trait::async_trait;
use mrl_domain::ids::{CheckpointId, DatasetVersionId, EvaluationId, ProjectId, RunId};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::LazyLock;
use uuid::Uuid;

/// The method every evaluation engine offers.
pub const METHOD: &str = "eval";
/// This resolver's key in `SubmitScope::notes`.
const NOTE: &str = "evals";
/// Staged folder of a checkpoint subject (the model version is `model`).
pub const SUBJECT_INPUT: &str = "subject";

// Registry upgrades retain older versions for pinned runs. Default new evaluations
// to the bundle shipped with this core before the preset resolver picks by registration order.
static LMEVAL: LazyLock<Result<String, SeamError>> = LazyLock::new(|| {
    crate::modules::engines::embedded_bundles()?
        .into_iter()
        .find(|bundle| bundle.name == "lmeval")
        .map(|bundle| format!("lmeval@{}", bundle.version))
        .ok_or_else(|| SeamError::new("evals", "The embedded lmeval bundle is missing."))
});

/// What an EVAL run names in `config.eval`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pin {
    suite_version_id: String,
    #[serde(default)]
    checkpoint_id: Option<String>,
    #[serde(default)]
    baseline_evaluation_id: Option<String>,
}

/// See the module docs.
pub struct EvalSuites {
    db: Db,
}

impl EvalSuites {
    /// Reads suites from `db`.
    pub fn new(db: Db) -> Self {
        Self { db }
    }
}

pub(super) async fn checkpoint_model(
    state: &AppState,
    ctx: &RequestContext,
    db: &Db,
    (org, project): (Uuid, Uuid),
    checkpoint: &str,
) -> Result<Uuid, JobsError> {
    let id: CheckpointId = scope::parse_id(checkpoint, "checkpoint")?;
    let (run, model): (Uuid, Uuid) = sqlx::query_as(
        "SELECT r.id, r.base_model_version_id FROM checkpoints k
           JOIN runs r ON r.id = k.run_id
          WHERE k.id=$1 AND k.org_id=$2 AND r.org_id=$2 AND r.project_id=$3",
    )
    .bind(id.as_uuid())
    .bind(org)
    .bind(project)
    .fetch_optional(db.pool())
    .await?
    .ok_or_else(|| JobsError::not_found("checkpoint"))?;
    let res = scope::resource("run", Some(RunId::from_uuid(run).to_string()), org, project);
    let ctx = ctx
        .clone()
        .with_project(ProjectId::from_uuid(project).to_string());
    scope::authorize(state, &ctx, "checkpoints.read", &res).await?;
    Ok(model)
}

/// Check a referenced evaluation's checkpoint under the current caller's grants.
pub(super) async fn authorize_baseline_checkpoint(
    state: &AppState,
    ctx: &RequestContext,
    db: &Db,
    owner: (Uuid, Uuid),
    baseline: Option<&str>,
) -> Result<(), JobsError> {
    if let Some(id) = baseline.and_then(|text| text.parse::<EvaluationId>().ok()) {
        if let Some(checkpoint) = store::evaluation(db, id.as_uuid())
            .await?
            .filter(|e| e.org_id == owner.0 && e.project_id == owner.1)
            .and_then(|e| e.checkpoint_id)
        {
            checkpoint_model(
                state,
                ctx,
                db,
                owner,
                &CheckpointId::from_uuid(checkpoint).to_string(),
            )
            .await?;
        }
    }
    Ok(())
}

fn field(path: &str, message: impl Into<String>, hint: impl Into<String>) -> FieldError {
    FieldError::new(path, ErrorCode::FieldValue, message, hint)
}

fn coded(
    path: &str,
    code: mrl_domain::errors::ErrorCode,
    message: impl Into<String>,
) -> FieldError {
    let mut e = field(path, message, "");
    e.code = code.to_string();
    e.hint = crate::modules::jobs::error::hint_for(&e.code);
    e
}

fn invalid(errors: Vec<FieldError>) -> ResolveError {
    ResolveError::Invalid(errors)
}

fn seam(e: impl std::fmt::Display) -> ResolveError {
    ResolveError::Seam(SeamError::new("evals", e.to_string()))
}

/// The decisions `record` saves.
#[derive(Debug, Clone, PartialEq)]
struct Decided {
    evaluation: Uuid,
    suite_version: Uuid,
    checkpoint: Option<Uuid>,
    checkpoint_run: Option<Uuid>,
    baseline: Option<Uuid>,
    warnings: Value,
}

impl Decided {
    fn note(&self) -> Value {
        json!({
            "evaluation_id": self.evaluation.to_string(),
            "suite_version_id": self.suite_version.to_string(),
            "checkpoint_id": self.checkpoint.map(|c| c.to_string()),
            "checkpoint_run_id": self.checkpoint_run.map(|r| r.to_string()),
            "baseline_evaluation_id": self.baseline.map(|b| b.to_string()),
            "warnings": self.warnings,
        })
    }

    fn from_note(v: &Value) -> Option<Self> {
        let id = |k: &str| {
            v.get(k)
                .and_then(Value::as_str)
                .and_then(|s| s.parse().ok())
        };
        Some(Self {
            evaluation: id("evaluation_id")?,
            suite_version: id("suite_version_id")?,
            checkpoint: id("checkpoint_id"),
            checkpoint_run: id("checkpoint_run_id"),
            baseline: id("baseline_evaluation_id"),
            warnings: v.get("warnings").cloned().unwrap_or_else(|| json!([])),
        })
    }
}

/// Plain warnings for training datasets of `trained_on` that overlap the suite's datasets.
async fn overlap_warnings(
    db: &Db,
    scope: &SubmitScope,
    eval_datasets: &[Uuid],
    trained_on: &[Uuid],
) -> Result<Value, sqlx::Error> {
    if trained_on.is_empty() {
        return Ok(json!([]));
    }
    let rows = store::contamination(db, (scope.org_id, scope.project_id), eval_datasets).await?;
    Ok(Value::Array(
        rows.into_iter()
            .filter(|(train, _, _)| trained_on.contains(train))
            .map(|(train, eval, ratio)| {
                json!({
                    "code": "contaminated_eval",
                    "training_dataset_version_id": DatasetVersionId::from_uuid(train),
                    "eval_dataset_version_id": DatasetVersionId::from_uuid(eval),
                    "overlap_ratio": ratio,
                    "message": format!(
                        "{:.1}% of this suite's items also appear in the training data \
                         {}, so its results may look better than they are.",
                        ratio * 100.0,
                        DatasetVersionId::from_uuid(train)
                    ),
                })
            })
            .collect(),
    ))
}

// Fingerprint files are generated by dataset and benchmark import. Unknown comparisons must
// stay visible, including when storage is temporarily unavailable.
async fn hashes(
    store: &mrl_storage::Store,
    key: &str,
    sha: &str,
    size: u64,
) -> Option<std::collections::BTreeSet<String>> {
    // shortcut: cap each digest file at 8 MiB, move larger comparisons to a background job.
    if size > 8 << 20 {
        return None;
    }
    if size == 0 {
        return Some(Default::default());
    }
    let bytes = store.get_range(key, 0..size).await.ok()?;
    if mrl_storage::sha256_hex(&bytes) != sha {
        return None;
    }
    let text = std::str::from_utf8(&bytes).ok()?;
    Some(text.lines().map(str::to_owned).collect())
}

/// Warnings comparing the pinned benchmark to the versions that actually trained the subject.
async fn benchmark_warnings(
    db: &Db,
    org: Uuid,
    benchmarks: &[Uuid],
    trained_on: &[Uuid],
) -> Result<Vec<Value>, sqlx::Error> {
    if trained_on.is_empty() || benchmarks.is_empty() {
        return Ok(Vec::new());
    }
    let rows: Vec<(Uuid, Uuid, f64, i64)> = sqlx::query_as(
        "SELECT training_dataset_version_id, benchmark_version_id, overlap_ratio, overlapping_rows
           FROM benchmark_contamination WHERE org_id = $1
            AND benchmark_version_id = ANY($2) AND training_dataset_version_id = ANY($3)",
    )
    .bind(org)
    .bind(benchmarks)
    .bind(trained_on)
    .fetch_all(db.pool())
    .await?;
    let known: std::collections::HashMap<_, _> = rows
        .into_iter()
        .map(|(train, bench, ratio, rows)| ((train, bench), (ratio, rows)))
        .collect();
    let storage = super::storage::lookup(db).map(|s| s.store);
    let org_text = crate::modules::checkpoints::service::storage_org(org);
    let storage_files = match &storage {
        Some(storage) => storage.org_store(&org_text).await.ok(),
        None => None,
    };
    let mut warnings = Vec::new();
    for &bench in benchmarks {
        let bench_text = ids::text(ids::BENCHMARK_VERSION, bench);
        let mut bench_hashes = None;
        let mut loaded = false;
        for &train in trained_on {
            let train_text = DatasetVersionId::from_uuid(train);
            if let Some(&(ratio, rows)) = known.get(&(train, bench)) {
                if rows > 0 {
                    warnings.push(json!({
                        "code": "contaminated_eval", "training_dataset_version_id": train_text,
                        "benchmark_version_id": bench_text, "overlap_ratio": ratio,
                        "message": format!("{rows} items of this benchmark also appear in the training data."),
                    }));
                }
                continue;
            }
            if !loaded {
                loaded = true;
                if let (Some(storage), Some(files)) = (&storage, &storage_files) {
                    if let Some(id) = super::benchmarks::store::version(db, bench)
                        .await?
                        .filter(|v| v.org_id == org)
                        .and_then(|v| v.artifact_id)
                    {
                        if let Ok(Some(artifact)) = storage.get(&org_text, id).await {
                            if let Ok((key, file)) = storage
                                .download_source(&org_text, &artifact, "content_hashes.txt")
                                .await
                            {
                                bench_hashes = hashes(files, &key, &file.sha256, file.size).await;
                            }
                        }
                    }
                }
            }
            let mut overlap = None;
            if let (Some(benchmark), Some(files)) = (&bench_hashes, &storage_files) {
                let row: Option<(String, Vec<u8>, i64)> = sqlx::query_as(
                    "SELECT object_key, sha256, size_bytes FROM dataset_files
                      WHERE org_id = $1 AND dataset_version_id = $2 AND path = 'content_hashes.txt'",
                ).bind(org).bind(train).fetch_optional(db.pool()).await?;
                if let Some((key, sha, size)) = row {
                    if let Ok(size) = u64::try_from(size) {
                        overlap = hashes(files, &key, &super::spec::hex(&sha), size)
                            .await
                            .map(|training| training.intersection(benchmark).count());
                    }
                }
            }
            let Some((code, message)) = (match overlap {
                Some(0) => None,
                Some(count) => Some(("contaminated_eval", format!("{count} distinct prompts in this benchmark also appear in the training data."))),
                None => Some(("contamination_unchecked", "The benchmark could not be checked against this training dataset version.".to_owned())),
            }) else { continue };
            warnings.push(json!({
                "code": code, "training_dataset_version_id": train_text,
                "benchmark_version_id": bench_text, "message": message,
            }));
        }
    }
    Ok(warnings)
}

#[async_trait]
impl SubmissionResolver for EvalSuites {
    fn name(&self) -> &'static str {
        "eval-suites"
    }

    async fn authorize(
        &self,
        state: &AppState,
        ctx: &RequestContext,
        owner: (Uuid, Uuid),
        submission: &RunSubmission,
    ) -> Result<(), JobsError> {
        if submission.kind != RunKind::Eval {
            return Ok(());
        }
        let project = ProjectId::from_uuid(owner.1).to_string();
        let ctx = ctx.clone().with_project(project.clone());
        let res = scope::resource("project", Some(project), owner.0, owner.1);
        scope::authorize(state, &ctx, "evaluations.run", &res).await?;
        let pin = &submission.config["eval"];
        if let Some(checkpoint) = pin["checkpoint_id"].as_str() {
            checkpoint_model(state, &ctx, &self.db, owner, checkpoint).await?;
        }
        authorize_baseline_checkpoint(
            state,
            &ctx,
            &self.db,
            owner,
            pin["baseline_evaluation_id"].as_str(),
        )
        .await?;
        Ok(())
    }

    async fn resolve(
        &self,
        scope: &mut SubmitScope,
        _submitted: &Value,
        resolved: Value,
    ) -> Result<Value, ResolveError> {
        let named = resolved.get("eval");
        if scope.kind != "EVAL" {
            if named.is_some() {
                return Err(invalid(vec![field(
                    "/config/eval",
                    "Only evaluation runs (kind EVAL) take `eval` settings.",
                    "Remove `config.eval`, or submit the run with kind EVAL.",
                )]));
            }
            return Ok(resolved);
        }
        if scope.algorithm_id != METHOD {
            return Err(invalid(vec![field(
                "/algorithm_id",
                format!("Evaluation runs use the method `{METHOD}`."),
                "Set algorithm_id to `eval`.",
            )]));
        }
        let pin: Pin = named
            .cloned()
            .ok_or_else(|| {
                invalid(vec![field(
                    "/config/eval",
                    "Name the suite version this evaluation runs.",
                    "Add `config.eval.suite_version_id` (`evsv_…`).",
                )])
            })
            .and_then(|v| {
                serde_json::from_value(v).map_err(|e| {
                    invalid(vec![field(
                        "/config/eval",
                        format!("The evaluation settings can't be read: {e}."),
                        "Use {suite_version_id, checkpoint_id?, baseline_evaluation_id?}.",
                    )])
                })
            })?;
        let version = match ids::parse(ids::SUITE_VERSION, &pin.suite_version_id) {
            Some(id) => store::version(&self.db, id).await.map_err(seam)?,
            None => None,
        }
        .filter(|v| v.org_id == scope.org_id && v.project_id == scope.project_id)
        .ok_or_else(|| {
            invalid(vec![field(
                "/config/eval/suite_version_id",
                "There is no such suite version in this project.",
                "Pick a version of one of this project's suites.",
            )])
        })?;
        if store::suite(&self.db, version.suite_id)
            .await
            .map_err(seam)?
            .is_none_or(|s| s.archived)
        {
            return Err(invalid(vec![coded(
                "/config/eval/suite_version_id",
                codes::SUBJECT_UNUSABLE,
                "This evaluation suite is archived.",
            )]));
        }
        let spec: SuiteSpec = version
            .spec()
            .ok_or_else(|| seam("a stored suite spec can't be read"))?;
        if !scope.dataset_version_ids.is_empty()
            && scope.dataset_version_ids != version.dataset_version_ids
        {
            return Err(invalid(vec![field(
                "/dataset_version_ids",
                "An evaluation reads its suite's datasets.",
                "Leave dataset_version_ids empty.",
            )]));
        }
        scope
            .dataset_version_ids
            .clone_from(&version.dataset_version_ids);
        let unusable = store::unusable_datasets(
            &self.db,
            (scope.org_id, scope.project_id),
            &version.dataset_version_ids,
        )
        .await
        .map_err(seam)?;
        if let Some((id, why)) = unusable.first() {
            return Err(invalid(vec![coded(
                "/config/eval/suite_version_id",
                codes::SUBJECT_UNUSABLE,
                format!("Dataset {}: {why}", DatasetVersionId::from_uuid(*id)),
            )]));
        }
        let unready = super::benchmarks::store::unusable(
            &self.db,
            (scope.org_id, scope.project_id),
            &version.benchmark_version_ids,
        )
        .await
        .map_err(seam)?;
        if let Some((id, why)) = unready.first() {
            return Err(invalid(vec![coded(
                "/config/eval/suite_version_id",
                codes::BENCHMARK_NOT_READY,
                format!(
                    "Benchmark version {}: {why}.",
                    ids::text(ids::BENCHMARK_VERSION, *id)
                ),
            )]));
        }
        // The subject.
        let (checkpoint, subject_run) = match &pin.checkpoint_id {
            None => {
                let ready: Option<String> = sqlx::query_scalar(
                    "SELECT state FROM model_versions WHERE id = $1 AND org_id = $2 AND project_id = $3",
                )
                .bind(scope.base_model_version_id)
                .bind(scope.org_id)
                .bind(scope.project_id)
                .fetch_optional(self.db.pool())
                .await
                .map_err(seam)?;
                match ready.as_deref() {
                    Some("READY") => {}
                    Some(state) => {
                        return Err(invalid(vec![coded(
                            "/base_model_version_id",
                            codes::SUBJECT_UNUSABLE,
                            format!(
                            "This model version is {state}; only READY versions can be evaluated."
                        ),
                        )]))
                    }
                    None => {
                        return Err(invalid(vec![field(
                            "/base_model_version_id",
                            "There is no such model version in this project.",
                            "Pick a model version of this project.",
                        )]))
                    }
                }
                (None, None)
            }
            Some(text) => {
                let at = "/config/eval/checkpoint_id";
                let missing = || {
                    invalid(vec![field(
                        at,
                        "There is no such checkpoint in this project.",
                        "Pick a checkpoint of a run in this project.",
                    )])
                };
                let id: CheckpointId = text.parse().map_err(|_| missing())?;
                let row: Option<(String, Uuid, Uuid)> = sqlx::query_as(
                    "SELECT k.state, r.base_model_version_id, r.id
                       FROM checkpoints k JOIN runs r ON r.id = k.run_id
                      WHERE k.id = $1 AND k.org_id = $2 AND r.org_id = $2 AND r.project_id = $3",
                )
                .bind(id.as_uuid())
                .bind(scope.org_id)
                .bind(scope.project_id)
                .fetch_optional(self.db.pool())
                .await
                .map_err(seam)?;
                let (state, base, run) = row.ok_or_else(missing)?;
                if state != "COMMITTED" {
                    return Err(invalid(vec![coded(
                        at,
                        codes::SUBJECT_UNUSABLE,
                        format!("This checkpoint is {state}; only COMMITTED checkpoints can be evaluated."),
                    )]));
                }
                if base != scope.base_model_version_id {
                    return Err(invalid(vec![field(
                        "/base_model_version_id",
                        "A checkpoint is evaluated with the model version its run started from.",
                        "Use the checkpoint's run's base model version.",
                    )]));
                }
                (Some(id.as_uuid()), Some(run))
            }
        };
        let baseline = match &pin.baseline_evaluation_id {
            None => None,
            Some(text) => {
                let found = match text.parse::<EvaluationId>() {
                    Ok(id) => store::evaluation(&self.db, id.as_uuid())
                        .await
                        .map_err(seam)?,
                    Err(_) => None,
                }
                .filter(|e| e.org_id == scope.org_id && e.project_id == scope.project_id);
                let Some(found) = found else {
                    return Err(invalid(vec![field(
                        "/config/eval/baseline_evaluation_id",
                        "There is no such evaluation in this project.",
                        "Pick an evaluation of this project.",
                    )]));
                };
                if found.suite_version_id != version.id {
                    return Err(invalid(vec![coded(
                        "/config/eval/baseline_evaluation_id",
                        codes::NOT_COMPARABLE,
                        "The baseline ran another suite version; results pair only within one suite version.",
                    )]));
                }
                Some(found.id)
            }
        };
        let training = store::training_runs(
            &self.db,
            scope.org_id,
            scope.base_model_version_id,
            subject_run,
        )
        .await
        .map_err(seam)?;
        let trained_on: Vec<Uuid> = sqlx::query_scalar(
            "SELECT DISTINCT d FROM run_configs c CROSS JOIN LATERAL unnest(c.dataset_version_ids) d
              WHERE c.org_id = $1 AND c.run_id = ANY($2)",
        ).bind(scope.org_id).bind(&training).fetch_all(self.db.pool()).await.map_err(seam)?;
        let mut warnings =
            overlap_warnings(&self.db, scope, &version.dataset_version_ids, &trained_on)
                .await
                .map_err(seam)?;
        let bench = benchmark_warnings(
            &self.db,
            scope.org_id,
            &version.benchmark_version_ids,
            &trained_on,
        )
        .await
        .map_err(seam)?;
        if let Some(list) = warnings.as_array_mut() {
            list.extend(bench);
        }
        let decided = Decided {
            evaluation: Uuid::now_v7(),
            suite_version: version.id,
            checkpoint,
            checkpoint_run: subject_run,
            baseline,
            warnings,
        };
        scope.notes.insert(NOTE.to_owned(), decided.note());
        let mut out = match resolved {
            Value::Object(m) => m,
            _ => serde_json::Map::new(),
        };
        let mut engine = match out.remove("engine") {
            Some(Value::Object(m)) => m,
            _ => serde_json::Map::new(),
        };
        engine.insert("suite".into(), spec.for_engine());
        engine.insert(
            "evaluation_id".into(),
            json!(EvaluationId::from_uuid(decided.evaluation)),
        );
        engine.insert(
            "subject".into(),
            json!(if checkpoint.is_some() {
                SUBJECT_INPUT
            } else {
                "model"
            }),
        );
        out.insert("engine".into(), Value::Object(engine));
        let common = out.entry("common").or_insert_with(|| json!({}));
        if common.is_null() {
            *common = json!({});
        }
        if let Some(c) = common.as_object_mut() {
            c.entry("seed").or_insert(json!(spec.generation.seed));
            if c.get("engine").is_none_or(|engine| engine == "lmeval") {
                c.insert("engine".into(), Value::String(LMEVAL.clone()?));
            }
        }
        Ok(Value::Object(out))
    }

    async fn record(
        &self,
        tx: &mut Tx,
        run_id: Uuid,
        scope: &SubmitScope,
    ) -> Result<(), ResolveError> {
        if scope.kind != "EVAL" {
            return Ok(());
        }
        let decided = scope
            .notes
            .get(NOTE)
            .and_then(Decided::from_note)
            .ok_or_else(|| seam("the evaluation settings were not resolved"))?;
        let archived: bool = sqlx::query_scalar(
            "SELECT s.archived FROM eval_suites s JOIN eval_suite_versions v ON v.suite_id = s.id
              WHERE v.id = $1 FOR SHARE OF s",
        )
        .bind(decided.suite_version)
        .fetch_one(&mut **tx)
        .await
        .map_err(seam)?;
        if archived {
            return Err(invalid(vec![coded(
                "/config/eval/suite_version_id",
                codes::SUBJECT_UNUSABLE,
                "This evaluation suite is archived.",
            )]));
        }
        let (subject_kind, subject) = match decided.checkpoint {
            Some(c) => {
                let run = decided
                    .checkpoint_run
                    .ok_or_else(|| seam("the checkpoint's run was not resolved"))?;
                // P23 locks the source run before the checkpoint when deleting either.
                lock_run(tx, run).await.map_err(seam)?;
                let current = lock_row(tx, c).await.map_err(seam)?;
                if !current.is_some_and(|row| {
                    row.org_id == scope.org_id && row.run_id == run && row.state == "COMMITTED"
                }) {
                    return Err(invalid(vec![coded(
                        "/config/eval/checkpoint_id",
                        codes::SUBJECT_UNUSABLE,
                        "The checkpoint is no longer committed.",
                    )]));
                }
                ("checkpoint", NodeRef::new("ckpt", c))
            }
            None => (
                "model_version",
                NodeRef::new("mv", scope.base_model_version_id),
            ),
        };
        sqlx::query(
            "INSERT INTO evaluations (id, org_id, project_id, run_id, suite_version_id,
               subject_kind, model_version_id, checkpoint_id, baseline_evaluation_id, warnings,
               created_by)
             SELECT $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, r.created_by FROM runs r WHERE r.id = $4",
        )
        .bind(decided.evaluation)
        .bind(scope.org_id)
        .bind(scope.project_id)
        .bind(run_id)
        .bind(decided.suite_version)
        .bind(subject_kind)
        .bind(scope.base_model_version_id)
        .bind(decided.checkpoint)
        .bind(decided.baseline)
        .bind(&decided.warnings)
        .execute(&mut **tx)
        .await
        .map_err(seam)?;
        let org = scope::org_text(scope.org_id);
        LineageWriter::link(
            tx,
            org.as_deref().unwrap_or(LOCAL_ORG),
            subject,
            Relation::EvaluatedBy,
            NodeRef::new("run", run_id),
        )
        .await
        .map_err(seam)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decisions_survive_the_note() {
        let d = Decided {
            evaluation: Uuid::now_v7(),
            suite_version: Uuid::now_v7(),
            checkpoint: Some(Uuid::now_v7()),
            checkpoint_run: Some(Uuid::now_v7()),
            baseline: Some(Uuid::now_v7()),
            warnings: json!([{"code": "contaminated_eval"}]),
        };
        assert_eq!(Decided::from_note(&d.note()), Some(d));
        assert_eq!(Decided::from_note(&json!({})), None);
    }
}
