//! Completion of the benchmark jobs (registered in `jobs::chains` under the P32 marker).
//!
//! - **Import** (`benchmark_import`, IMPORT): the report says whether every row became an
//!   `eval.v1` item. The server checks the scoring in effect itself, records the folder,
//!   preview and contamination, and starts the dry run, all in the transaction that completes
//!   the import job. Bad data never fails the job: the version becomes INVALID with the
//!   report's code.
//! - **Dry run** (`eval_score`, REWARD_PREVIEW): READY when every metric scored at least one
//!   of the 5 items; otherwise INVALID with the scoring report's code (a script without a jail
//!   is MRL-CAP-320).
//! - **Preview**: verified once its report is saved.
//!
//! [`BenchmarkEnded`] makes the version INVALID when one of its jobs fails, is cancelled or
//! rejected (a sandbox violation fails the job, so it lands here). Replays find the version
//! settled and change nothing.

use super::store::{self, VersionRow};
use super::{
    jobs, Output, Resolved, Scoring, IMPORT_KIND, IMPORT_REPORT, SCORE_KIND, SCORE_REPORT,
};
use crate::db::{Db, Tx};
use crate::modules::artifacts::{ArtifactStore, LOCAL_ORG};
use crate::modules::builtin::{self, BuiltinJob};
use crate::modules::evals::{codes, storage};
use crate::modules::events::{ConsumerError, Event, EventConsumer};
use crate::modules::jobs::chains::{CompletionWrite, PreparedVerification};
use crate::modules::jobs::{scope, CompletionVerifier, JobRow, Rejection, Verification};
use crate::seams::SeamError;
use async_trait::async_trait;
use mrl_domain::failure::{FailureClass, FailureCode};
use mrl_domain::ids::DatasetVersionId;
use serde_json::{json, Value};
use std::sync::Arc;
use uuid::Uuid;

/// Largest report read, in bytes.
pub const MAX_REPORT_BYTES: u64 = 8 << 20;

fn seam(e: impl std::fmt::Display) -> SeamError {
    SeamError::new("benchmarks", e.to_string())
}

/// The bytes of output file `name` of built-in job `job`: `Ok(Err(why))` when it is missing,
/// too large or changed in storage; `Err` while the outputs are still being saved.
pub async fn output_file(
    db: &Db,
    store: &ArtifactStore,
    (job_org, job_id): (Uuid, Uuid),
    name: &str,
    max: u64,
) -> Result<Result<Vec<u8>, String>, SeamError> {
    let Some(out) = builtin::outputs(db, job_org, job_id).await.map_err(seam)? else {
        return Err(seam("the job's outputs are still being saved"));
    };
    let org = scope::org_text(job_org).unwrap_or_else(|| LOCAL_ORG.to_owned());
    let artifact = store
        .get(&org, out.artifact_id)
        .await
        .map_err(seam)?
        .ok_or_else(|| seam("the job's outputs artifact is missing"))?;
    let listed = artifact.manifest["files"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let Some(entry) = listed.iter().find(|f| f["path"] == name) else {
        return Ok(Err(format!("the job saved no {name}")));
    };
    if entry["size"].as_u64().is_none_or(|n| n > max) {
        return Ok(Err(format!("{name} is larger than {max} bytes")));
    }
    let (key, file) = store
        .download_source(&org, &artifact, name)
        .await
        .map_err(seam)?;
    let bytes = store
        .org_store(&org)
        .await
        .map_err(seam)?
        .get(&key)
        .await
        .map_err(seam)?;
    if mrl_storage::sha256_hex(&bytes) != file.sha256 {
        return Ok(Err(format!("{name} changed in storage after it was saved")));
    }
    Ok(Ok(bytes.to_vec()))
}

/// The registered outputs artifact of `job`.
async fn outputs_artifact(db: &Db, job: &JobRow) -> Result<Option<(Uuid, Value)>, SeamError> {
    Ok(builtin::outputs(db, job.org_id, job.id)
        .await
        .map_err(seam)?
        .map(|o| (o.artifact_id, o.manifest)))
}

fn reason(code: impl std::fmt::Display, message: impl Into<String>) -> Value {
    json!({"code": code.to_string(), "message": message.into()})
}

/// What a finished job settles.
#[derive(Debug, Clone)]
enum Step {
    /// The import passed: record it and start the dry run.
    Imported {
        resolved: Box<Resolved>,
        rows: i64,
        preview: Value,
        artifact: Uuid,
        has_script: bool,
        contamination: Vec<(Uuid, i64, f64)>,
        dry_run: (Value, Vec<crate::modules::artifacts::InputFile>),
    },
    /// The dry run passed.
    Ready { summary: Value },
    /// The version can't be used.
    Invalid { reason: Value },
}

#[derive(Debug)]
struct Settle {
    version: Uuid,
    from: &'static str,
    step: Step,
}

#[async_trait]
impl CompletionWrite for Settle {
    async fn commit(&self, tx: &mut Tx) -> Result<(), SeamError> {
        let Some(v) = store::lock_version(tx, self.version).await.map_err(seam)? else {
            return Ok(());
        };
        if v.state != self.from {
            return Ok(());
        }
        match &self.step {
            Step::Invalid { reason } => {
                sqlx::query(
                    "UPDATE benchmark_versions SET state = 'INVALID', state_reason = $2 WHERE id = $1",
                )
                .bind(v.id)
                .bind(reason)
                .execute(&mut **tx)
                .await
                .map_err(seam)?;
            }
            Step::Ready { summary } => {
                sqlx::query(
                    "UPDATE benchmark_versions SET state = 'READY', dry_run = $2, ready_at = now()
                      WHERE id = $1",
                )
                .bind(v.id)
                .bind(summary)
                .execute(&mut **tx)
                .await
                .map_err(seam)?;
            }
            Step::Imported {
                resolved,
                rows,
                preview,
                artifact,
                has_script,
                contamination,
                dry_run: (inputs, files),
            } => {
                for (training, overlapping, ratio) in contamination {
                    sqlx::query(
                        "INSERT INTO benchmark_contamination (benchmark_version_id,
                           training_dataset_version_id, org_id, overlapping_rows, overlap_ratio)
                         VALUES ($1, $2, $3, $4, $5) ON CONFLICT DO NOTHING",
                    )
                    .bind(v.id)
                    .bind(training)
                    .bind(v.org_id)
                    .bind(overlapping)
                    .bind(ratio)
                    .execute(&mut **tx)
                    .await
                    .map_err(seam)?;
                }
                let job = builtin::submit(
                    tx,
                    BuiltinJob {
                        org_id: v.org_id,
                        project_id: v.project_id,
                        kind: SCORE_KIND.into(),
                        task: super::SCORE_TASK.into(),
                        inputs: inputs.clone(),
                        files: files.clone(),
                        subject: json!({"benchmark_version_id":
                            crate::modules::evals::ids::text(crate::modules::evals::ids::BENCHMARK_VERSION, v.id)}),
                        created_by: v.created_by.clone(),
                        grants: Vec::new(),
                        node_id: None,
                    },
                )
                .await
                .map_err(seam)?;
                sqlx::query(
                    "UPDATE benchmark_versions SET state = 'CHECKING', resolved = $2, row_count = $3,
                       preview = $4, artifact_id = $5, has_script = $6, check_job_id = $7
                      WHERE id = $1",
                )
                .bind(v.id)
                .bind(serde_json::to_value(resolved).map_err(seam)?)
                .bind(rows)
                .bind(preview)
                .bind(artifact)
                .bind(has_script)
                .bind(job.id)
                .execute(&mut **tx)
                .await
                .map_err(seam)?;
            }
        }
        Ok(())
    }
}

/// See the module docs.
pub struct BenchmarkSteps {
    db: Db,
}

impl BenchmarkSteps {
    /// Reads the jobs' outputs with the evals module's storage for `db`.
    pub fn new(db: Db) -> Self {
        Self { db }
    }

    fn store(&self) -> Result<Arc<ArtifactStore>, SeamError> {
        storage::lookup(&self.db)
            .map(|s| s.store)
            .ok_or_else(|| seam("evaluation storage is not available yet"))
    }

    async fn import(
        &self,
        job: &JobRow,
        v: &VersionRow,
        report: &Value,
    ) -> Result<Step, SeamError> {
        if report["passed"] != json!(true) {
            let code = report["code"]
                .as_str()
                .filter(|c| c.starts_with("MRL-"))
                .map_or_else(|| codes::SOURCE_UNREADABLE.to_string(), str::to_owned);
            let message = report["message"]
                .as_str()
                .unwrap_or("The benchmark's rows can't be used.");
            let mut r = reason(code, clip(message));
            r["problems"] = report["problems"].clone();
            return Ok(Step::Invalid { reason: r });
        }
        let asked: super::Spec = serde_json::from_value(v.spec.clone()).map_err(seam)?;
        let resolved_doc = &report["resolved"];
        let output = asked
            .output
            .or_else(|| serde_json::from_value(resolved_doc["output"].clone()).ok())
            .unwrap_or(Output::Generate);
        let scoring: Scoring = match &asked.scoring {
            Some(s) => s.clone(),
            None => match serde_json::from_value::<Scoring>(resolved_doc["scoring"].clone()) {
                Ok(s) => s,
                Err(_) if resolved_doc["scoring"].is_null() => Scoring::default_for(output),
                Err(e) => {
                    return Ok(Step::Invalid {
                        reason: reason(
                            codes::BENCHMARK_INVALID,
                            clip(&format!("The benchmark's scoring can't be read: {e}.")),
                        ),
                    })
                }
            },
        };
        let problems = super::scoring_problems(&scoring, output, "/scoring");
        if let Some(p) = problems.first() {
            return Ok(Step::Invalid {
                reason: reason(&p.code, clip(&format!("{}: {}", p.path, p.message))),
            });
        }
        let Some((artifact, manifest)) = outputs_artifact(&self.db, job).await? else {
            return Err(seam("the job's outputs are still being saved"));
        };
        let listed = |path: &str| {
            manifest["files"]
                .as_array()
                .is_some_and(|f| f.iter().any(|x| x["path"] == path))
        };
        let has_script = listed(super::SCRIPT);
        if scoring.uses_script() && !has_script {
            return Ok(Step::Invalid {
                reason: reason(
                    codes::BENCHMARK_INVALID,
                    "The `script` metric needs a scoring script, and the import saved none.",
                ),
            });
        }
        if !listed("dataset.json") {
            return Ok(Step::Invalid {
                reason: reason(
                    codes::SOURCE_UNREADABLE,
                    "The import passed but saved no dataset.json.",
                ),
            });
        }
        let inputs: Option<Value> =
            sqlx::query_scalar("SELECT inputs FROM builtin_jobs WHERE job_id = $1")
                .bind(job.id)
                .fetch_optional(self.db.pool())
                .await
                .map_err(seam)?;
        let against = inputs.map(|i| i["against"].clone()).unwrap_or(Value::Null);
        let mut contamination = Vec::new();
        if let Some(found) = report["contamination"].as_object() {
            for (name, c) in found {
                let Some(dsv) = against[name]
                    .as_str()
                    .and_then(|s| s.parse::<DatasetVersionId>().ok())
                else {
                    continue;
                };
                let overlapping = c["overlapping"].as_i64().unwrap_or(0).max(0);
                let ratio = c["ratio"].as_f64().filter(|r| r.is_finite()).unwrap_or(0.0);
                contamination.push((dsv.as_uuid(), overlapping, ratio.clamp(0.0, 1.0)));
            }
        }
        let resolved = Resolved {
            mapping: resolved_doc.get("mapping").cloned(),
            scoring,
            output,
        };
        let mut settled = v.clone();
        settled.artifact_id = Some(artifact);
        settled.has_script = has_script;
        settled.resolved = Some(serde_json::to_value(&resolved).map_err(seam)?);
        let store = self.store()?;
        let dry_run = match jobs::dry_run(&self.db, &store, &settled, &resolved).await {
            Ok(d) => d,
            Err(crate::modules::rewards::launch::StageError::Gone(why)) => {
                return Ok(Step::Invalid {
                    reason: reason(codes::BENCHMARK_INVALID, clip(&format!("{why}."))),
                })
            }
            Err(e) => return Err(seam(e)),
        };
        let preview: Value = report["preview"]
            .as_array()
            .map(|a| Value::Array(a.iter().take(10).cloned().collect()))
            .unwrap_or_else(|| json!([]));
        Ok(Step::Imported {
            resolved: Box::new(resolved),
            rows: report["rows"].as_i64().unwrap_or(0).max(0),
            preview,
            artifact,
            has_script,
            contamination,
            dry_run,
        })
    }

    async fn dry_run(&self, job: &JobRow, rows: i64, report: &Value) -> Result<Step, SeamError> {
        let asked: Option<Value> =
            sqlx::query_scalar("SELECT inputs FROM builtin_jobs WHERE job_id = $1")
                .bind(job.id)
                .fetch_optional(self.db.pool())
                .await
                .map_err(seam)?;
        let wanted = asked
            .as_ref()
            .and_then(|i| i["metrics"].as_array())
            .map(Vec::as_slice)
            .unwrap_or_default();
        let metrics = report["metrics"].as_array().cloned().unwrap_or_default();
        let expected_rows = rows.clamp(0, 5);
        let scored_all = expected_rows > 0
            && !wanted.is_empty()
            && metrics.len() == wanted.len()
            && metrics.iter().zip(wanted).all(|(actual, expected)| {
                actual["metric"] == expected["metric"]
                    && actual["task"] == expected["task"]
                    && actual["scored"].as_i64() == Some(expected_rows)
                    && actual["failed"].as_i64() == Some(0)
            });
        if report["passed"] == json!(true) && scored_all {
            return Ok(Step::Ready {
                summary: json!({"metrics": metrics}),
            });
        }
        let code = report["code"]
            .as_str()
            .filter(|c| c.starts_with("MRL-"))
            .map_or_else(|| codes::SCORING_FAILED.to_string(), str::to_owned);
        let message = report["message"]
            .as_str()
            .unwrap_or("The trial run didn't score every metric.");
        let mut r = reason(code, clip(message));
        r["metrics"] = Value::Array(metrics);
        Ok(Step::Invalid { reason: r })
    }
}

fn clip(s: &str) -> String {
    let clean = s.replace('\0', "");
    match clean.char_indices().nth(1000) {
        Some((at, _)) => format!("{}…", &clean[..at]),
        None => clean,
    }
}

fn failed(why: &str) -> Verification {
    Verification::Failed(Rejection::failure(
        FailureCode::class_only(FailureClass::VerificationFailed),
        format!("The benchmark job's results can't be used: {why}."),
    ))
}

#[async_trait]
impl CompletionVerifier for BenchmarkSteps {
    fn name(&self) -> &'static str {
        "benchmark_steps"
    }

    async fn verify(&self, job: &JobRow) -> Result<Verification, SeamError> {
        Ok(self.prepare(job).await?.0)
    }

    async fn prepare(&self, job: &JobRow) -> Result<PreparedVerification, SeamError> {
        if !matches!(job.kind.as_str(), IMPORT_KIND | SCORE_KIND) || job.run_id.is_some() {
            return Ok((Verification::Abstain, None));
        }
        if store::preview(&self.db, job.id)
            .await
            .map_err(seam)?
            .is_some()
        {
            let store = self.store()?;
            return Ok(
                match output_file(
                    &self.db,
                    &store,
                    (job.org_id, job.id),
                    IMPORT_REPORT,
                    MAX_REPORT_BYTES,
                )
                .await?
                {
                    Ok(_) => (Verification::Verified, None),
                    Err(why) => (failed(&why), None),
                },
            );
        }
        let Some(v) = store::version_of_job(&self.db, job.id)
            .await
            .map_err(seam)?
        else {
            return Ok((Verification::Abstain, None));
        };
        let importing = v.import_job_id == Some(job.id);
        let from = if importing { "IMPORTING" } else { "CHECKING" };
        if v.state != from {
            // Settled by an earlier pass (a replay) or by the ended-job consumer.
            return Ok((Verification::Verified, None));
        }
        let store = self.store()?;
        let file = if importing {
            IMPORT_REPORT
        } else {
            SCORE_REPORT
        };
        let step = match output_file(
            &self.db,
            &store,
            (job.org_id, job.id),
            file,
            MAX_REPORT_BYTES,
        )
        .await?
        {
            Err(why) => Step::Invalid {
                reason: reason(codes::SOURCE_UNREADABLE, clip(&format!("{why}."))),
            },
            Ok(bytes) => match serde_json::from_slice::<Value>(&bytes) {
                Err(e) => Step::Invalid {
                    reason: reason(
                        codes::SOURCE_UNREADABLE,
                        format!("The job's report can't be read: {e}."),
                    ),
                },
                Ok(report) if importing => self.import(job, &v, &report).await?,
                Ok(report) => {
                    self.dry_run(job, v.row_count.unwrap_or_default(), &report)
                        .await?
                }
            },
        };
        let write: Arc<dyn CompletionWrite> = Arc::new(Settle {
            version: v.id,
            from,
            step,
        });
        Ok((Verification::Verified, Some(write)))
    }
}

/// Event consumer: a benchmark version whose import or dry-run job failed, was cancelled or
/// rejected becomes INVALID with the job's reason. It reads the job's current state, so late
/// or replayed deliveries change nothing.
pub struct BenchmarkEnded;

#[async_trait]
impl EventConsumer for BenchmarkEnded {
    fn name(&self) -> &'static str {
        "benchmarks-job-ended"
    }

    fn accepts(&self, t: &str) -> bool {
        matches!(t, "job.failed" | "job.cancelled" | "job.rejected")
    }

    async fn handle(&self, tx: &mut Tx, event: &Event) -> Result<(), ConsumerError> {
        let row: Option<(Uuid, Option<Value>, String)> = sqlx::query_as(
            "SELECT v.id, j.state_reason, j.state FROM jobs j
               JOIN benchmark_versions v ON (v.import_job_id = j.id AND v.state = 'IMPORTING')
                                         OR (v.check_job_id = j.id AND v.state = 'CHECKING')
              WHERE j.id = $1 AND j.state IN ('FAILED', 'CANCELLED', 'REJECTED')
              FOR UPDATE OF v",
        )
        .bind(event.aggregate_id)
        .fetch_optional(&mut **tx)
        .await?;
        let Some((id, job_reason, state)) = row else {
            return Ok(());
        };
        let mut r = job_reason.unwrap_or_else(
            || json!({"message": format!("The benchmark's check ended as {state}.")}),
        );
        if r.get("code").and_then(Value::as_str).is_none() {
            r["code"] = json!(codes::SCORING_FAILED.to_string());
        }
        sqlx::query(
            "UPDATE benchmark_versions SET state = 'INVALID', state_reason = $2
              WHERE id = $1 AND state IN ('IMPORTING', 'CHECKING')",
        )
        .bind(id)
        .bind(r)
        .execute(&mut **tx)
        .await?;
        Ok(())
    }
}
