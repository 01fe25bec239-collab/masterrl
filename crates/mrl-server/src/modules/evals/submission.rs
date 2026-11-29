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
use crate::db::{Db, Tx};
use crate::error::{ErrorCode, FieldError};
use crate::modules::artifacts::LOCAL_ORG;
use crate::modules::jobs::{scope, ResolveError, SubmissionResolver, SubmitScope};
use crate::modules::lineage::{LineageWriter, NodeRef, Relation};
use crate::seams::SeamError;
use async_trait::async_trait;
use mrl_domain::ids::{CheckpointId, DatasetVersionId, EvaluationId};
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

/// The method every evaluation engine offers.
pub const METHOD: &str = "eval";
/// This resolver's key in `SubmitScope::notes`.
const NOTE: &str = "evals";
/// Staged folder of a checkpoint subject (the model version is `model`).
pub const SUBJECT_INPUT: &str = "subject";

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
    baseline: Option<Uuid>,
    warnings: Value,
}

impl Decided {
    fn note(&self) -> Value {
        json!({
            "evaluation_id": self.evaluation.to_string(),
            "suite_version_id": self.suite_version.to_string(),
            "checkpoint_id": self.checkpoint.map(|c| c.to_string()),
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

/// Plain warnings for training datasets of `trained_on` that share prompts with the suite's
/// benchmark versions (found when each benchmark version was imported).
async fn benchmark_warnings(
    db: &Db,
    org: Uuid,
    benchmarks: &[Uuid],
    trained_on: &[Uuid],
) -> Result<Vec<Value>, sqlx::Error> {
    if trained_on.is_empty() || benchmarks.is_empty() {
        return Ok(Vec::new());
    }
    let rows = super::benchmarks::store::contamination(db, org, benchmarks).await?;
    Ok(rows
        .into_iter()
        .filter(|(train, _, _, _)| trained_on.contains(train))
        .map(|(train, bench, ratio, rows)| {
            json!({
                "code": "contaminated_eval",
                "training_dataset_version_id": DatasetVersionId::from_uuid(train),
                "benchmark_version_id": ids::text(ids::BENCHMARK_VERSION, bench),
                "overlap_ratio": ratio,
                "message": format!(
                    "{rows} items ({:.1}%) of benchmark {} also appear in the training data \
                     {}, so its results may look better than they are.",
                    ratio * 100.0,
                    ids::text(ids::BENCHMARK_VERSION, bench),
                    DatasetVersionId::from_uuid(train)
                ),
            })
        })
        .collect())
}

#[async_trait]
impl SubmissionResolver for EvalSuites {
    fn name(&self) -> &'static str {
        "eval-suites"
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
        let mut trained_on: Vec<Uuid> = Vec::new();
        let checkpoint = match &pin.checkpoint_id {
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
                // A model promoted from a checkpoint was trained on its run's datasets.
                let source: Option<Value> = sqlx::query_scalar(
                    "SELECT source_ref FROM model_versions WHERE id = $1 AND source_kind = 'checkpoint'",
                )
                .bind(scope.base_model_version_id)
                .fetch_optional(self.db.pool())
                .await
                .map_err(seam)?;
                let run = source
                    .as_ref()
                    .and_then(|s| s["run_id"].as_str())
                    .and_then(|r| r.parse::<mrl_domain::ids::RunId>().ok());
                if let Some(run) = run {
                    let datasets: Option<Vec<Uuid>> = sqlx::query_scalar(
                        "SELECT dataset_version_ids FROM run_configs WHERE run_id = $1 AND org_id = $2",
                    )
                    .bind(run.as_uuid())
                    .bind(scope.org_id)
                    .fetch_optional(self.db.pool())
                    .await
                    .map_err(seam)?;
                    trained_on.extend(datasets.unwrap_or_default());
                }
                None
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
                let row: Option<(String, Uuid, Uuid, Vec<Uuid>)> = sqlx::query_as(
                    "SELECT k.state, r.base_model_version_id, r.id, c.dataset_version_ids
                       FROM checkpoints k JOIN runs r ON r.id = k.run_id
                       JOIN run_configs c ON c.run_id = r.id
                      WHERE k.id = $1 AND k.org_id = $2 AND r.org_id = $2 AND r.project_id = $3",
                )
                .bind(id.as_uuid())
                .bind(scope.org_id)
                .bind(scope.project_id)
                .fetch_optional(self.db.pool())
                .await
                .map_err(seam)?;
                let (state, base, _run, datasets) = row.ok_or_else(missing)?;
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
                trained_on = datasets;
                Some(id.as_uuid())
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
        if let Some(c) = common.as_object_mut() {
            c.entry("seed").or_insert(json!(spec.generation.seed));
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
        let (subject_kind, subject) = match decided.checkpoint {
            Some(c) => ("checkpoint", NodeRef::new("ckpt", c)),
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
            checkpoint: None,
            baseline: Some(Uuid::now_v7()),
            warnings: json!([{"code": "contaminated_eval"}]),
        };
        assert_eq!(Decided::from_note(&d.note()), Some(d));
        assert_eq!(Decided::from_note(&json!({})), None);
    }
}
