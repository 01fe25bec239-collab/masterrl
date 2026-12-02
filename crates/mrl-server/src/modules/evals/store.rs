//! Rows and queries of the Evaluation Lab tables (migration 32001).

use super::spec::SuiteSpec;
use crate::db::{Db, Tx};
use serde_json::Value;
use time::OffsetDateTime;
use uuid::Uuid;

/// A suite.
#[derive(Debug, Clone, PartialEq, sqlx::FromRow)]
pub struct SuiteRow {
    /// Id.
    pub id: Uuid,
    /// Org.
    pub org_id: Uuid,
    /// Project.
    pub project_id: Uuid,
    /// Name.
    pub name: String,
    /// Description.
    pub description: String,
    /// Aggregates only.
    pub sealed: bool,
    /// Unavailable for new versions and evaluations.
    pub archived: bool,
    /// Promotion decisions that used it.
    pub reuse_count: i64,
    /// Creator.
    pub created_by: String,
    /// Created.
    pub created_at: OffsetDateTime,
}

/// A suite version.
#[derive(Debug, Clone, PartialEq, sqlx::FromRow)]
pub struct VersionRow {
    /// Id.
    pub id: Uuid,
    /// Suite.
    pub suite_id: Uuid,
    /// Org.
    pub org_id: Uuid,
    /// Project.
    pub project_id: Uuid,
    /// 1, 2, …
    pub seq: i32,
    /// The spec.
    pub spec: Value,
    /// Its hash.
    pub spec_sha256: String,
    /// Dataset versions, in staging order.
    pub dataset_version_ids: Vec<Uuid>,
    /// Creator.
    pub created_by: String,
    /// Created.
    pub created_at: OffsetDateTime,
    /// Benchmark versions, in staging order (`benchmark_<n>`).
    pub benchmark_version_ids: Vec<Uuid>,
}

impl VersionRow {
    /// The stored spec.
    pub fn spec(&self) -> Option<SuiteSpec> {
        serde_json::from_value(self.spec.clone()).ok()
    }
}

/// An evaluation.
#[derive(Debug, Clone, PartialEq, sqlx::FromRow)]
pub struct EvaluationRow {
    /// Id.
    pub id: Uuid,
    /// Org.
    pub org_id: Uuid,
    /// Project.
    pub project_id: Uuid,
    /// The EVAL run.
    pub run_id: Uuid,
    /// Suite version.
    pub suite_version_id: Uuid,
    /// `model_version` or `checkpoint`.
    pub subject_kind: String,
    /// Model version (the checkpoint's base for checkpoints).
    pub model_version_id: Uuid,
    /// Checkpoint.
    pub checkpoint_id: Option<Uuid>,
    /// Baseline evaluation.
    pub baseline_evaluation_id: Option<Uuid>,
    /// PENDING, READY or FAILED.
    pub state: String,
    /// Why it failed.
    pub state_reason: Option<Value>,
    /// Final checkpoint the results came from.
    pub results_checkpoint_id: Option<Uuid>,
    /// Warnings.
    pub warnings: Value,
    /// Creator.
    pub created_by: String,
    /// Created.
    pub created_at: OffsetDateTime,
    /// Finished.
    pub finished_at: Option<OffsetDateTime>,
    /// The run's job.
    pub job_id: Uuid,
    /// The job's state.
    pub job_state: String,
}

/// Columns of [`EvaluationRow`] (`e` = evaluations, `j` = the run's job).
#[macro_export]
macro_rules! evaluation_cols {
    () => {
        "e.id, e.org_id, e.project_id, e.run_id, e.suite_version_id, e.subject_kind, \
         e.model_version_id, e.checkpoint_id, e.baseline_evaluation_id, e.state, \
         e.state_reason, e.results_checkpoint_id, e.warnings, e.created_by, e.created_at, \
         e.finished_at, j.id AS job_id, j.state AS job_state"
    };
}

/// One aggregate result.
#[derive(Debug, Clone, PartialEq, sqlx::FromRow)]
pub struct ResultRow {
    /// Task id.
    pub task: String,
    /// Metric.
    pub metric: String,
    /// Mean over samples.
    pub value: f64,
    /// 95% bootstrap interval, low end.
    pub ci_lo: f64,
    /// High end.
    pub ci_hi: f64,
    /// Samples.
    pub n: i32,
    /// The task's primary metric.
    pub is_primary: bool,
}

/// One per-sample result.
#[derive(Debug, Clone, PartialEq, sqlx::FromRow)]
pub struct SampleRow {
    /// Task id.
    pub task: String,
    /// The item's id (its `meta.id`, else its position).
    pub sample_id: String,
    /// Position in the task.
    pub position: i32,
    /// Input text.
    pub input: String,
    /// Reference.
    pub reference: Option<String>,
    /// The model's answer (or chosen option).
    pub prediction: String,
    /// `{metric: value}`.
    pub scores: Value,
}

/// The suite `id`, if it exists.
pub async fn suite(db: &Db, id: Uuid) -> Result<Option<SuiteRow>, sqlx::Error> {
    sqlx::query_as("SELECT * FROM eval_suites WHERE id = $1")
        .bind(id)
        .fetch_optional(db.pool())
        .await
}

/// The project's suites, by name, after `after`.
pub async fn suites(
    db: &Db,
    (org, project): (Uuid, Uuid),
    after: Option<&str>,
    limit: i64,
) -> Result<Vec<SuiteRow>, sqlx::Error> {
    sqlx::query_as(
        "SELECT * FROM eval_suites WHERE org_id = $1 AND project_id = $2
           AND NOT archived AND ($3::text IS NULL OR name > $3) ORDER BY name LIMIT $4",
    )
    .bind(org)
    .bind(project)
    .bind(after)
    .bind(limit)
    .fetch_all(db.pool())
    .await
}

/// The suite version `id`, if it exists.
pub async fn version(db: &Db, id: Uuid) -> Result<Option<VersionRow>, sqlx::Error> {
    sqlx::query_as("SELECT * FROM eval_suite_versions WHERE id = $1")
        .bind(id)
        .fetch_optional(db.pool())
        .await
}

/// A suite's versions, newest first.
pub async fn versions(db: &Db, suite: Uuid) -> Result<Vec<VersionRow>, sqlx::Error> {
    sqlx::query_as("SELECT * FROM eval_suite_versions WHERE suite_id = $1 ORDER BY seq DESC")
        .bind(suite)
        .fetch_all(db.pool())
        .await
}

/// Adds a version with `spec` to `suite` (locked), or returns the version with the same
/// content: `(row, created)`.
pub async fn add_version(
    tx: &mut Tx,
    suite: &SuiteRow,
    spec: &SuiteSpec,
    created_by: &str,
) -> Result<(VersionRow, bool), sqlx::Error> {
    sqlx::query("SELECT id FROM eval_suites WHERE id = $1 FOR UPDATE")
        .bind(suite.id)
        .execute(&mut **tx)
        .await?;
    let sha = spec.sha256();
    let same: Option<VersionRow> = sqlx::query_as(
        "SELECT * FROM eval_suite_versions WHERE suite_id = $1 AND spec_sha256 = $2",
    )
    .bind(suite.id)
    .bind(&sha)
    .fetch_optional(&mut **tx)
    .await?;
    if let Some(v) = same {
        return Ok((v, false));
    }
    let datasets: Vec<Uuid> = spec.datasets().iter().map(|d| d.as_uuid()).collect();
    let row = sqlx::query_as(
        "INSERT INTO eval_suite_versions
           (id, suite_id, org_id, project_id, seq, spec, spec_sha256, dataset_version_ids,
            created_by, benchmark_version_ids)
         SELECT $1, $2, $3, $4, COALESCE(MAX(seq), 0) + 1, $5, $6, $7, $8, $9
           FROM eval_suite_versions WHERE suite_id = $2
         RETURNING *",
    )
    .bind(Uuid::now_v7())
    .bind(suite.id)
    .bind(suite.org_id)
    .bind(suite.project_id)
    .bind(serde_json::to_value(spec).unwrap_or(Value::Null))
    .bind(&sha)
    .bind(&datasets)
    .bind(created_by)
    .bind(spec.benchmarks())
    .fetch_one(&mut **tx)
    .await?;
    Ok((row, true))
}

/// Training runs that contributed to a model or checkpoint, including continued runs and merges.
pub(crate) async fn training_runs(
    db: &Db,
    org: Uuid,
    model: Uuid,
    run: Option<Uuid>,
) -> Result<Vec<Uuid>, sqlx::Error> {
    use mrl_domain::ids::{ModelVersionId, RunId};
    let mut models = vec![model];
    let mut runs: Vec<_> = run.into_iter().collect();
    let mut visited_models = std::collections::HashSet::new();
    let mut visited_runs = std::collections::HashSet::new();
    let mut training = Vec::new();
    while !models.is_empty() || !runs.is_empty() {
        if let Some(id) = models.pop() {
            if !visited_models.insert(id) {
                continue;
            }
            let row: Option<(Option<Uuid>, String, Value)> = sqlx::query_as(
                "SELECT base_model_version_id, source_kind, source_ref FROM model_versions
                  WHERE id = $1 AND org_id = $2",
            )
            .bind(id)
            .bind(org)
            .fetch_optional(db.pool())
            .await?;
            if let Some((base, kind, source)) = row {
                models.extend(base);
                match kind.as_str() {
                    "checkpoint" => runs.extend(
                        source["run_id"]
                            .as_str()
                            .and_then(|id| id.parse::<RunId>().ok())
                            .map(|id| id.as_uuid()),
                    ),
                    "merge" => models.extend(
                        source["adapter"]
                            .as_str()
                            .and_then(|id| id.parse::<ModelVersionId>().ok())
                            .map(|id| id.as_uuid()),
                    ),
                    _ => {}
                }
            }
        } else if let Some(id) = runs.pop() {
            if !visited_runs.insert(id) {
                continue;
            }
            let row: Option<(String, Uuid, Option<Uuid>, Option<Uuid>)> = sqlx::query_as(
                "SELECT r.kind, r.base_model_version_id, r.parent_run_id, c.run_id
                   FROM runs r LEFT JOIN checkpoints c ON c.id = r.parent_checkpoint_id
                    AND c.org_id = r.org_id WHERE r.id = $1 AND r.org_id = $2",
            )
            .bind(id)
            .bind(org)
            .fetch_optional(db.pool())
            .await?;
            if let Some((kind, base, parent, checkpoint_run)) = row {
                if kind == "TRAIN" {
                    training.push(id);
                }
                models.push(base);
                runs.extend(parent);
                runs.extend(checkpoint_run);
            }
        }
    }
    Ok(training)
}

/// The dataset versions in `ids` that the project can't evaluate on, with the reason:
/// not found in the project, deleted, not READY, or not `eval.v1`.
pub async fn unusable_datasets(
    db: &Db,
    (org, project): (Uuid, Uuid),
    ids: &[Uuid],
) -> Result<Vec<(Uuid, String)>, sqlx::Error> {
    let rows: Vec<(Uuid, String, String)> = sqlx::query_as(
        "SELECT v.id, v.state, v.schema_id FROM dataset_versions v
           JOIN datasets d ON d.id = v.dataset_id AND d.org_id = v.org_id
          WHERE v.id = ANY($1) AND v.org_id = $2 AND d.project_id = $3 AND d.deleted_at IS NULL",
    )
    .bind(ids)
    .bind(org)
    .bind(project)
    .fetch_all(db.pool())
    .await?;
    Ok(ids
        .iter()
        .filter_map(|id| match rows.iter().find(|r| r.0 == *id) {
            None => Some((
                *id,
                "There is no such dataset version in this project.".to_owned(),
            )),
            Some((_, state, _)) if state != "READY" => Some((
                *id,
                format!("This dataset version is {state}; only READY versions can be used."),
            )),
            Some((_, _, schema)) if schema != "eval.v1" => Some((
                *id,
                format!("This dataset is {schema}; evaluation tasks read eval.v1 datasets."),
            )),
            Some(_) => None,
        })
        .collect())
}

/// The evaluation `id` with its job, if it exists.
pub async fn evaluation(db: &Db, id: Uuid) -> Result<Option<EvaluationRow>, sqlx::Error> {
    sqlx::query_as(concat!(
        "SELECT ",
        crate::evaluation_cols!(),
        " FROM evaluations e JOIN jobs j ON j.run_id = e.run_id WHERE e.id = $1"
    ))
    .bind(id)
    .fetch_optional(db.pool())
    .await
}

/// The evaluation of run `run`, if it is an evaluation's run.
pub async fn evaluation_of_run(db: &Db, run: Uuid) -> Result<Option<EvaluationRow>, sqlx::Error> {
    sqlx::query_as(concat!(
        "SELECT ",
        crate::evaluation_cols!(),
        " FROM evaluations e JOIN jobs j ON j.run_id = e.run_id WHERE e.run_id = $1"
    ))
    .bind(run)
    .fetch_optional(db.pool())
    .await
}

/// Filters for [`evaluations`].
#[derive(Debug, Clone, Default)]
pub struct Filter {
    /// Only this suite.
    pub suite: Option<Uuid>,
    /// Only this model version (as subject or checkpoint base).
    pub model_version: Option<Uuid>,
    /// Only this checkpoint.
    pub checkpoint: Option<Uuid>,
    /// Only evaluations of this run: the EVAL run itself, its checkpoints, or model versions
    /// promoted from them.
    pub run: Option<Uuid>,
}

/// The project's evaluations, newest first, after the id `after`.
pub async fn evaluations(
    db: &Db,
    (org, project): (Uuid, Uuid),
    filter: &Filter,
    after: Option<Uuid>,
    limit: i64,
) -> Result<Vec<EvaluationRow>, sqlx::Error> {
    sqlx::query_as(concat!(
        "SELECT ",
        crate::evaluation_cols!(),
        " FROM evaluations e JOIN jobs j ON j.run_id = e.run_id
          JOIN eval_suite_versions v ON v.id = e.suite_version_id
         WHERE e.org_id = $1 AND e.project_id = $2
           AND ($3::uuid IS NULL OR v.suite_id = $3)
           AND ($4::uuid IS NULL OR e.model_version_id = $4)
           AND ($5::uuid IS NULL OR e.checkpoint_id = $5)
           AND ($6::uuid IS NULL OR e.id < $6)
           AND ($8::uuid IS NULL OR e.run_id = $8
                OR e.checkpoint_id IN (SELECT id FROM checkpoints WHERE run_id = $8)
                OR e.model_version_id IN (SELECT id FROM model_versions
                     WHERE source_kind = 'checkpoint' AND source_ref->>'run_id' = $9))
         ORDER BY e.id DESC LIMIT $7"
    ))
    .bind(org)
    .bind(project)
    .bind(filter.suite)
    .bind(filter.model_version)
    .bind(filter.checkpoint)
    .bind(after)
    .bind(limit)
    .bind(filter.run)
    .bind(
        filter
            .run
            .map(|r| mrl_domain::ids::RunId::from_uuid(r).to_string()),
    )
    .fetch_all(db.pool())
    .await
}

/// An evaluation's aggregate results, by task and metric.
pub async fn results(db: &Db, evaluation: Uuid) -> Result<Vec<ResultRow>, sqlx::Error> {
    sqlx::query_as(
        "SELECT task, metric, value, ci_lo, ci_hi, n, is_primary FROM evaluation_results
          WHERE evaluation_id = $1 ORDER BY task, is_primary DESC, metric",
    )
    .bind(evaluation)
    .fetch_all(db.pool())
    .await
}

/// A page of an evaluation's per-sample results for `task` (all tasks when `None`), in
/// task and position order after `(task, position)`.
pub async fn samples(
    db: &Db,
    evaluation: Uuid,
    task: Option<&str>,
    after: Option<(String, i32)>,
    limit: i64,
) -> Result<Vec<SampleRow>, sqlx::Error> {
    let (after_task, after_pos) = after.map_or((None, None), |(t, p)| (Some(t), Some(p)));
    sqlx::query_as(
        "SELECT task, sample_id, position, input, reference, prediction, scores
           FROM evaluation_samples
          WHERE evaluation_id = $1 AND ($2::text IS NULL OR task = $2)
            AND ($3::text IS NULL OR (task, position) > ($3, $4))
          ORDER BY task, position LIMIT $5",
    )
    .bind(evaluation)
    .bind(task)
    .bind(after_task)
    .bind(after_pos)
    .bind(limit)
    .fetch_all(db.pool())
    .await
}

/// `{task: {sample_id: value}}` of `metric` per task for an evaluation (paired comparison).
pub async fn metric_values(
    db: &Db,
    evaluation: Uuid,
) -> Result<Vec<(String, String, Value)>, sqlx::Error> {
    sqlx::query_as(
        "SELECT task, sample_id, scores FROM evaluation_samples WHERE evaluation_id = $1
          ORDER BY task, position",
    )
    .bind(evaluation)
    .fetch_all(db.pool())
    .await
}

/// The training datasets of the project that overlap the suite version's datasets
/// (P27's `eval_contamination`), as `(training dsv, eval dsv, overlap ratio)`.
pub async fn contamination(
    db: &Db,
    (org, project): (Uuid, Uuid),
    eval_datasets: &[Uuid],
) -> Result<Vec<(Uuid, Uuid, f64)>, sqlx::Error> {
    sqlx::query_as(
        "SELECT c.dataset_version_id, c.eval_dataset_version_id, c.overlap_ratio::float8
           FROM eval_contamination c
           JOIN dataset_versions t ON t.id = c.dataset_version_id AND t.org_id = c.org_id
           JOIN datasets d ON d.id = t.dataset_id AND d.org_id = t.org_id
          WHERE c.org_id = $1 AND d.project_id = $2 AND d.deleted_at IS NULL
            AND c.eval_dataset_version_id = ANY($3) AND c.overlap_ratio > 0
          ORDER BY c.overlap_ratio DESC, c.dataset_version_id",
    )
    .bind(org)
    .bind(project)
    .bind(eval_datasets)
    .fetch_all(db.pool())
    .await
}

#[cfg(test)]
mod tests {
    #[test]
    fn evaluation_columns_name_the_job() {
        let cols = crate::evaluation_cols!();
        assert!(cols.contains("j.id AS job_id") && cols.contains("e.warnings"));
    }
}
