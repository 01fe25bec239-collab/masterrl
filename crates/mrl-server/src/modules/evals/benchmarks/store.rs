//! Benchmark records.

use super::Resolved;
use crate::db::{Db, Tx};
use serde_json::Value;
use time::OffsetDateTime;
use uuid::Uuid;

/// A benchmark.
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct BenchmarkRow {
    /// Id.
    pub id: Uuid,
    /// Org.
    pub org_id: Uuid,
    /// Project.
    pub project_id: Uuid,
    /// Unique in the project.
    pub name: String,
    /// Plain description.
    pub description: String,
    /// Promotion decisions that used it.
    pub reuse_count: i64,
    /// Creator.
    pub created_by: String,
    /// When.
    pub created_at: OffsetDateTime,
}

/// A benchmark version.
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct VersionRow {
    /// Id.
    pub id: Uuid,
    /// Its benchmark.
    pub benchmark_id: Uuid,
    /// Org.
    pub org_id: Uuid,
    /// Project.
    pub project_id: Uuid,
    /// 1, 2, …
    pub seq: i32,
    /// The request (`benchmark/v1`).
    pub spec: Value,
    /// Content hash of the request and its uploads.
    pub spec_sha256: String,
    /// IMPORTING, CHECKING, READY or INVALID.
    pub state: String,
    /// Why INVALID: `{code, message, problems?}`.
    pub state_reason: Option<Value>,
    /// The mapping, scoring and output in effect.
    pub resolved: Option<Value>,
    /// Items.
    pub row_count: Option<i64>,
    /// The first mapped items.
    pub preview: Option<Value>,
    /// The import's outputs.
    pub artifact_id: Option<Uuid>,
    /// The folder holds `score.py`.
    pub has_script: bool,
    /// The import job.
    pub import_job_id: Option<Uuid>,
    /// The dry-run job.
    pub check_job_id: Option<Uuid>,
    /// The dry run's summary.
    pub dry_run: Option<Value>,
    /// Creator.
    pub created_by: String,
    /// When.
    pub created_at: OffsetDateTime,
    /// When it became READY.
    pub ready_at: Option<OffsetDateTime>,
}

impl VersionRow {
    /// The settled mapping, scoring and output (READY versions).
    pub fn resolved(&self) -> Option<Resolved> {
        self.resolved
            .clone()
            .and_then(|v| serde_json::from_value(v).ok())
    }
}

const BENCHMARK_COLS: &str =
    "id, org_id, project_id, name, description, reuse_count, created_by, created_at";

/// Version columns, in [`VersionRow`] order.
#[macro_export]
macro_rules! benchmark_version_cols {
    () => {
        "id, benchmark_id, org_id, project_id, seq, spec, spec_sha256, state, state_reason, \
         resolved, row_count, preview, artifact_id, has_script, import_job_id, check_job_id, \
         dry_run, created_by, created_at, ready_at"
    };
}

/// The benchmark `id`.
pub async fn benchmark(db: &Db, id: Uuid) -> Result<Option<BenchmarkRow>, sqlx::Error> {
    sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT {BENCHMARK_COLS} FROM benchmarks WHERE id = $1"
    )))
    .bind(id)
    .fetch_optional(db.pool())
    .await
}

/// A project's benchmarks by name, after the name `after`.
pub async fn benchmarks(
    db: &Db,
    (org, project): (Uuid, Uuid),
    after: Option<&str>,
    limit: i64,
) -> Result<Vec<BenchmarkRow>, sqlx::Error> {
    sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT {BENCHMARK_COLS} FROM benchmarks WHERE org_id = $1 AND project_id = $2
           AND ($3::text IS NULL OR name > $3) ORDER BY name LIMIT $4"
    )))
    .bind(org)
    .bind(project)
    .bind(after)
    .bind(limit)
    .fetch_all(db.pool())
    .await
}

/// The version `id`.
pub async fn version(db: &Db, id: Uuid) -> Result<Option<VersionRow>, sqlx::Error> {
    sqlx::query_as(concat!(
        "SELECT ",
        crate::benchmark_version_cols!(),
        " FROM benchmark_versions WHERE id = $1"
    ))
    .bind(id)
    .fetch_optional(db.pool())
    .await
}

/// The version `id`, locked.
pub async fn lock_version(tx: &mut Tx, id: Uuid) -> Result<Option<VersionRow>, sqlx::Error> {
    sqlx::query_as(concat!(
        "SELECT ",
        crate::benchmark_version_cols!(),
        " FROM benchmark_versions WHERE id = $1 FOR UPDATE"
    ))
    .bind(id)
    .fetch_optional(&mut **tx)
    .await
}

/// A benchmark's versions, newest first.
pub async fn versions(db: &Db, benchmark: Uuid) -> Result<Vec<VersionRow>, sqlx::Error> {
    sqlx::query_as(concat!(
        "SELECT ",
        crate::benchmark_version_cols!(),
        " FROM benchmark_versions WHERE benchmark_id = $1 ORDER BY seq DESC"
    ))
    .bind(benchmark)
    .fetch_all(db.pool())
    .await
}

/// The version an import or dry-run job belongs to.
pub async fn version_of_job(db: &Db, job: Uuid) -> Result<Option<VersionRow>, sqlx::Error> {
    sqlx::query_as(concat!(
        "SELECT ",
        crate::benchmark_version_cols!(),
        " FROM benchmark_versions WHERE import_job_id = $1 OR check_job_id = $1"
    ))
    .bind(job)
    .fetch_optional(db.pool())
    .await
}

/// Versions of `ids` that aren't READY versions of the project, with why.
pub async fn unusable(
    db: &Db,
    (org, project): (Uuid, Uuid),
    ids: &[Uuid],
) -> Result<Vec<(Uuid, String)>, sqlx::Error> {
    let found: Vec<(Uuid, String)> = sqlx::query_as(
        "SELECT id, state FROM benchmark_versions
          WHERE id = ANY($1) AND org_id = $2 AND project_id = $3",
    )
    .bind(ids)
    .bind(org)
    .bind(project)
    .fetch_all(db.pool())
    .await?;
    Ok(ids
        .iter()
        .filter_map(|id| match found.iter().find(|(f, _)| f == id) {
            None => Some((
                *id,
                "there is no such benchmark version in this project".into(),
            )),
            Some((_, s)) if s != "READY" => Some((
                *id,
                format!("the benchmark version is {s}; only READY versions can be used"),
            )),
            Some(_) => None,
        })
        .collect())
}

/// Contamination of benchmark versions `ids` with the project's training datasets:
/// `(training dataset version, benchmark version, overlap ratio)`, largest first.
pub async fn contamination(
    db: &Db,
    org: Uuid,
    ids: &[Uuid],
) -> Result<Vec<(Uuid, Uuid, f64, i64)>, sqlx::Error> {
    sqlx::query_as(
        "SELECT training_dataset_version_id, benchmark_version_id, overlap_ratio, overlapping_rows
           FROM benchmark_contamination
          WHERE org_id = $1 AND benchmark_version_id = ANY($2) AND overlapping_rows > 0
          ORDER BY overlap_ratio DESC, training_dataset_version_id",
    )
    .bind(org)
    .bind(ids)
    .fetch_all(db.pool())
    .await
}

/// The project's latest READY version of each training dataset (not an eval set) with leakage
/// hashes: `(version, object key, sha256, size)`.
pub async fn training_hashes(
    db: &Db,
    (org, project): (Uuid, Uuid),
) -> Result<Vec<(Uuid, String, Vec<u8>, i64)>, sqlx::Error> {
    sqlx::query_as(
        "SELECT v.id, f.object_key, f.sha256, f.size_bytes FROM datasets d
           JOIN LATERAL (SELECT id FROM dataset_versions
             WHERE dataset_id = d.id AND org_id = d.org_id AND state = 'READY'
             ORDER BY seq DESC LIMIT 1) v ON true
           JOIN dataset_files f ON f.dataset_version_id = v.id AND f.org_id = d.org_id
          WHERE d.org_id = $1 AND d.project_id = $2 AND d.deleted_at IS NULL AND NOT d.eval_set
            AND f.path = 'content_hashes.txt'
          ORDER BY v.id LIMIT $3",
    )
    .bind(org)
    .bind(project)
    .bind(super::MAX_AGAINST)
    .fetch_all(db.pool())
    .await
}

/// Counts one promotion decision on every benchmark whose versions `ids` it used.
pub async fn count_reuse(tx: &mut Tx, ids: &[Uuid]) -> Result<(), sqlx::Error> {
    sqlx::query(
        "UPDATE benchmarks SET reuse_count = reuse_count + 1
          WHERE id IN (SELECT DISTINCT benchmark_id FROM benchmark_versions WHERE id = ANY($1))",
    )
    .bind(ids)
    .execute(&mut **tx)
    .await
    .map(|_| ())
}

/// A preview job of the project: `(org, project, creator)`.
pub async fn preview(db: &Db, job: Uuid) -> Result<Option<(Uuid, Uuid, String)>, sqlx::Error> {
    sqlx::query_as(
        "SELECT org_id, project_id, created_by FROM benchmark_previews WHERE job_id = $1",
    )
    .bind(job)
    .fetch_optional(db.pool())
    .await
}
