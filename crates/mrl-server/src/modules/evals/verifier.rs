//! Recording an evaluation's results.
//!
//! The `lmeval` engine commits its results as the run's final checkpoint: `samples.jsonl`
//! (one line per scored item: `{task, sample_id, position, input, reference, prediction,
//! scores: {metric: value}}`) and `results.json` (a summary for people). [`EvalResults`]
//! (completion chain) reads `samples.jsonl` from storage, checks it against the suite
//! version (every task and metric, finite values, unique items, sizes) and computes each
//! mean's 95% bootstrap interval itself; the results and per-sample rows are written in the
//! transaction that completes the job. A file that can't be used fails the job
//! (VERIFICATION_FAILED) and the evaluation (MRL-DATA-320). [`EvalEnded`] marks the
//! evaluation FAILED when its job fails, is cancelled or rejected.

use super::spec::SuiteSpec;
use super::stats::{bootstrap, resamples_for, seed_of};
use super::{codes, storage, store, EvalsConfig};
use crate::db::{Db, Tx};
use crate::modules::events::{ConsumerError, Event, EventConsumer};
use crate::modules::jobs::chains::{CompletionWrite, PreparedVerification};
use crate::modules::jobs::{CompletionVerifier, JobRow, Rejection, Verification};
use crate::seams::SeamError;
use async_trait::async_trait;
use mrl_domain::failure::{FailureClass, FailureCode};
use mrl_domain::ids::EvaluationId;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use uuid::Uuid;

/// The per-sample results file in the final checkpoint.
pub const SAMPLES_FILE: &str = "samples.jsonl";
/// Largest `samples.jsonl` the server reads.
pub const MAX_SAMPLES_BYTES: i64 = 256 << 20;

fn seam(e: impl std::fmt::Display) -> SeamError {
    SeamError::new("evals", e.to_string())
}

/// One line of `samples.jsonl`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    /// Task id.
    pub task: String,
    /// The item's id.
    pub sample_id: String,
    /// Position in the task.
    pub position: u32,
    /// Input text.
    pub input: String,
    /// Reference.
    #[serde(default)]
    pub reference: Option<String>,
    /// The answer (or chosen option).
    pub prediction: String,
    /// `{metric: value}`.
    pub scores: BTreeMap<String, f64>,
}

/// An aggregate, ready to store.
#[derive(Debug, Clone, PartialEq)]
pub struct Aggregate {
    /// Task.
    pub task: String,
    /// Metric.
    pub metric: String,
    /// Mean.
    pub value: f64,
    /// 95% interval.
    pub lo: f64,
    /// 95% interval.
    pub hi: f64,
    /// Items.
    pub n: usize,
    /// The task's primary metric.
    pub primary: bool,
}

fn clip(s: &str, max: usize) -> String {
    let clean = s.replace('\0', "");
    match clean.char_indices().nth(max) {
        Some((at, _)) => format!("{}…", &clean[..at]),
        None => clean,
    }
}

/// Reads and checks `samples.jsonl` against `spec`, then computes the aggregates (seeded by
/// the evaluation id). Texts are cut to `config.max_text_chars`.
pub fn read_samples(
    bytes: &[u8],
    spec: &SuiteSpec,
    evaluation: Uuid,
    config: &EvalsConfig,
) -> Result<(Vec<Sample>, Vec<Aggregate>), String> {
    let text =
        std::str::from_utf8(bytes).map_err(|_| "samples.jsonl is not UTF-8 text".to_owned())?;
    let max = config.max_text_chars as usize;
    let mut samples = Vec::new();
    let mut seen = HashSet::new();
    for (i, line) in text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
    {
        let mut s: Sample = serde_json::from_str(line)
            .map_err(|e| format!("line {} of samples.jsonl can't be read: {e}", i + 1))?;
        let task = spec.tasks.iter().find(|t| t.id == s.task).ok_or_else(|| {
            format!(
                "line {} names task `{}`, which the suite doesn't have",
                i + 1,
                s.task
            )
        })?;
        let want: Vec<&str> = task.metrics.iter().map(|m| m.name.as_str()).collect();
        let got: Vec<&str> = s.scores.keys().map(String::as_str).collect();
        let mut want_sorted = want.clone();
        want_sorted.sort_unstable();
        if got != want_sorted {
            return Err(format!(
                "line {} scores {got:?}, but task `{}` has the metrics {want:?}",
                i + 1,
                s.task
            ));
        }
        if s.scores.values().any(|v| !v.is_finite()) {
            return Err(format!(
                "line {} has a score that is not a finite number",
                i + 1
            ));
        }
        if s.sample_id.is_empty() || s.sample_id.chars().count() > 200 {
            return Err(format!(
                "line {} has an item id that is empty or longer than 200 characters",
                i + 1
            ));
        }
        if !seen.insert((s.task.clone(), s.sample_id.clone())) {
            return Err(format!(
                "item `{}` of task `{}` is listed twice",
                s.sample_id, s.task
            ));
        }
        let limit = task
            .max_samples
            .unwrap_or(spec.limits.max_samples)
            .min(config.max_samples_per_task);
        if s.position >= limit {
            return Err(format!(
                "task `{}` has more items than its limit of {limit}",
                s.task
            ));
        }
        s.sample_id = clip(&s.sample_id, 200);
        s.input = clip(&s.input, max);
        s.prediction = clip(&s.prediction, max);
        s.reference = s.reference.as_deref().map(|r| clip(r, max));
        samples.push(s);
    }
    samples.sort_by(|a, b| (a.task.as_str(), a.position).cmp(&(b.task.as_str(), b.position)));
    let mut aggregates = Vec::new();
    let ev = EvaluationId::from_uuid(evaluation).to_string();
    for task in &spec.tasks {
        let rows: Vec<&Sample> = samples.iter().filter(|s| s.task == task.id).collect();
        if rows.is_empty() {
            return Err(format!("task `{}` has no scored items", task.id));
        }
        for m in &task.metrics {
            let values: Vec<f64> = rows.iter().map(|s| s.scores[&m.name]).collect();
            let seed = seed_of(&format!("{ev}\n{}\n{}", task.id, m.name));
            let i = bootstrap(
                &values,
                resamples_for(values.len(), config.bootstrap_resamples),
                seed,
            )
            .ok_or_else(|| {
                format!(
                    "task `{}` metric `{}` has no usable values",
                    task.id, m.name
                )
            })?;
            aggregates.push(Aggregate {
                task: task.id.clone(),
                metric: m.name.clone(),
                value: i.mean,
                lo: i.lo,
                hi: i.hi,
                n: values.len(),
                primary: m.name == task.primary(),
            });
        }
    }
    Ok((samples, aggregates))
}

/// The write that records results (or the failure) with the completed job.
#[derive(Debug)]
struct Record {
    evaluation: Uuid,
    org: Uuid,
    checkpoint: Uuid,
    outcome: Result<(Vec<Sample>, Vec<Aggregate>), String>,
}

#[async_trait]
impl CompletionWrite for Record {
    async fn commit(&self, tx: &mut Tx) -> Result<(), SeamError> {
        let state: Option<String> =
            sqlx::query_scalar("SELECT state FROM evaluations WHERE id = $1 FOR UPDATE")
                .bind(self.evaluation)
                .fetch_optional(&mut **tx)
                .await
                .map_err(seam)?;
        if state.as_deref() != Some("PENDING") {
            return Ok(());
        }
        let (samples, aggregates) = match &self.outcome {
            Ok(ok) => ok,
            Err(why) => {
                sqlx::query(
                    "UPDATE evaluations SET state = 'FAILED', finished_at = now(),
                       state_reason = $2 WHERE id = $1",
                )
                .bind(self.evaluation)
                .bind(json!({"code": codes::RESULTS_UNREADABLE.to_string(),
                             "message": format!("The results can't be used: {why}.")}))
                .execute(&mut **tx)
                .await
                .map_err(seam)?;
                return Ok(());
            }
        };
        for chunk in samples.chunks(1000) {
            let col = |f: fn(&Sample) -> String| chunk.iter().map(f).collect::<Vec<_>>();
            sqlx::query(
                "INSERT INTO evaluation_samples (evaluation_id, org_id, task, sample_id, position,
                   input, reference, prediction, scores)
                 SELECT $1, $2, t, s, p, i, r, d, c::jsonb
                   FROM UNNEST($3::text[], $4::text[], $5::int[], $6::text[], $7::text[],
                               $8::text[], $9::text[]) AS u(t, s, p, i, r, d, c)
                 ON CONFLICT DO NOTHING",
            )
            .bind(self.evaluation)
            .bind(self.org)
            .bind(col(|s| s.task.clone()))
            .bind(col(|s| s.sample_id.clone()))
            .bind(
                chunk
                    .iter()
                    .map(|s| i32::try_from(s.position).unwrap_or(i32::MAX))
                    .collect::<Vec<_>>(),
            )
            .bind(col(|s| s.input.clone()))
            .bind(
                chunk
                    .iter()
                    .map(|s| s.reference.clone())
                    .collect::<Vec<_>>(),
            )
            .bind(col(|s| s.prediction.clone()))
            .bind(col(|s| json!(s.scores).to_string()))
            .execute(&mut **tx)
            .await
            .map_err(seam)?;
        }
        for a in aggregates {
            sqlx::query(
                "INSERT INTO evaluation_results (evaluation_id, org_id, task, metric, value, ci_lo,
                   ci_hi, n, is_primary) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                 ON CONFLICT DO NOTHING",
            )
            .bind(self.evaluation)
            .bind(self.org)
            .bind(&a.task)
            .bind(&a.metric)
            .bind(a.value)
            .bind(a.lo)
            .bind(a.hi)
            .bind(i32::try_from(a.n).unwrap_or(i32::MAX))
            .bind(a.primary)
            .execute(&mut **tx)
            .await
            .map_err(seam)?;
        }
        sqlx::query(
            "UPDATE evaluations SET state = 'READY', finished_at = now(),
               results_checkpoint_id = $2 WHERE id = $1",
        )
        .bind(self.evaluation)
        .bind(self.checkpoint)
        .execute(&mut **tx)
        .await
        .map_err(seam)?;
        Ok(())
    }
}

/// See the module docs (registered in `jobs::chains` under the P32 marker).
pub struct EvalResults {
    db: Db,
}

impl EvalResults {
    /// Reads results with the evals module's storage for `db`.
    pub fn new(db: Db) -> Self {
        Self { db }
    }
}

fn failed(why: &str) -> Verification {
    Verification::Failed(Rejection::failure(
        FailureCode::class_only(FailureClass::VerificationFailed),
        format!("The evaluation's results can't be used: {why}."),
    ))
}

#[async_trait]
impl CompletionVerifier for EvalResults {
    fn name(&self) -> &'static str {
        "eval_results"
    }

    async fn verify(&self, job: &JobRow) -> Result<Verification, SeamError> {
        Ok(self.prepare(job).await?.0)
    }

    async fn prepare(&self, job: &JobRow) -> Result<PreparedVerification, SeamError> {
        let Some(run) = job.run_id.filter(|_| job.kind == "EVAL") else {
            return Ok((Verification::Abstain, None));
        };
        let Some(eval) = store::evaluation_of_run(&self.db, run)
            .await
            .map_err(seam)?
        else {
            return Ok((Verification::Abstain, None));
        };
        match eval.state.as_str() {
            "READY" => return Ok((Verification::Verified, None)),
            "FAILED" => return Ok((failed("they were refused earlier"), None)),
            _ => {}
        }
        let finals: Vec<(Uuid, String, String)> = sqlx::query_as(
            "SELECT id, state, storage_org FROM checkpoints
              WHERE run_id = $1 AND org_id = $2 AND is_final ORDER BY global_step DESC, id DESC",
        )
        .bind(run)
        .bind(job.org_id)
        .fetch_all(self.db.pool())
        .await
        .map_err(seam)?;
        let Some((ckpt, _, org)) = finals.iter().find(|f| f.1 == "COMMITTED").cloned() else {
            if finals
                .iter()
                .any(|f| matches!(f.1.as_str(), "WRITING" | "UPLOADED" | "VERIFYING"))
            {
                // Not RetryLater (that retries the whole job): the next finalize pass looks again.
                return Err(seam("The evaluation's results are still being saved."));
            }
            return Ok((
                failed("the evaluation finished without saving its results"),
                None,
            ));
        };
        let shared = storage::lookup(&self.db)
            .ok_or_else(|| seam("evaluation storage is not available yet"))?;
        let file: Option<(String, Vec<u8>, i64)> = sqlx::query_as(
            "SELECT object_key, sha256, size_bytes FROM checkpoint_files
              WHERE checkpoint_id = $1 AND path = $2",
        )
        .bind(ckpt)
        .bind(SAMPLES_FILE)
        .fetch_optional(self.db.pool())
        .await
        .map_err(seam)?;
        let outcome = match file {
            None => Err("the final checkpoint has no samples.jsonl".to_owned()),
            Some((_, _, size)) if size > MAX_SAMPLES_BYTES => {
                Err("samples.jsonl is larger than 256 MiB".to_owned())
            }
            Some((key, sha, _)) => {
                let bytes = shared
                    .store
                    .org_store(&org)
                    .await
                    .map_err(seam)?
                    .get(&key)
                    .await
                    .map_err(seam)?;
                if mrl_storage::sha256_hex(&bytes) != super::spec::hex(&sha) {
                    Err("samples.jsonl changed in storage after it was saved".to_owned())
                } else {
                    let version = store::version(&self.db, eval.suite_version_id)
                        .await
                        .map_err(seam)?;
                    let spec = version
                        .and_then(|v| v.spec())
                        .ok_or_else(|| seam("the suite version is gone"))?;
                    let config = shared.config.clone();
                    let id = eval.id;
                    tokio::task::spawn_blocking(move || read_samples(&bytes, &spec, id, &config))
                        .await
                        .map_err(seam)?
                }
            }
        };
        let verdict = match &outcome {
            Ok(_) => Verification::Verified,
            Err(why) => failed(why),
        };
        let write: Arc<dyn CompletionWrite> = Arc::new(Record {
            evaluation: eval.id,
            org: eval.org_id,
            checkpoint: ckpt,
            outcome,
        });
        Ok((verdict, Some(write)))
    }
}

/// Event consumer: an evaluation whose job failed, was cancelled or rejected is FAILED with
/// the job's reason. It acts on the job's state when the event is handled, not on the event,
/// so a late, replayed or reordered delivery changes nothing.
pub struct EvalEnded;

#[async_trait]
impl EventConsumer for EvalEnded {
    fn name(&self) -> &'static str {
        "evals-job-ended"
    }

    fn accepts(&self, t: &str) -> bool {
        matches!(t, "job.failed" | "job.cancelled" | "job.rejected")
    }

    async fn handle(&self, tx: &mut Tx, event: &Event) -> Result<(), ConsumerError> {
        let row: Option<(Uuid, Option<Value>, String)> = sqlx::query_as(
            "SELECT e.id, j.state_reason, j.state FROM jobs j JOIN evaluations e ON e.run_id = j.run_id
              WHERE j.id = $1 AND e.state = 'PENDING'
                AND j.state IN ('FAILED', 'CANCELLED', 'REJECTED') FOR UPDATE OF e",
        )
        .bind(event.aggregate_id)
        .fetch_optional(&mut **tx)
        .await?;
        let Some((id, reason, state)) = row else {
            return Ok(());
        };
        let reason = reason.unwrap_or_else(|| {
            json!({"message": format!("The evaluation's run ended as {state} without results.")})
        });
        sqlx::query(
            "UPDATE evaluations SET state = 'FAILED', state_reason = $2, finished_at = now()
              WHERE id = $1 AND state = 'PENDING'",
        )
        .bind(id)
        .bind(reason)
        .execute(&mut **tx)
        .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> SuiteSpec {
        serde_json::from_value(json!({"tasks": [
            {"id": "a", "provider": "custom", "dataset_version_id": mrl_domain::ids::DatasetVersionId::new(),
             "metrics": [{"name": "loss"}, {"name": "exact_match"}], "max_samples": 3}]}))
        .unwrap()
    }

    fn line(id: &str, pos: u32, loss: f64, em: f64) -> String {
        json!({"task": "a", "sample_id": id, "position": pos, "input": "q\u{0}x", "reference": "r",
               "prediction": "p", "scores": {"exact_match": em, "loss": loss}})
        .to_string()
    }

    #[test]
    fn good_samples_give_seeded_intervals() {
        let text = [
            line("s0", 0, 2.0, 1.0),
            line("s1", 1, 1.0, 0.0),
            String::new(),
            line("s2", 2, 3.0, 1.0),
        ]
        .join("\n");
        let id = Uuid::now_v7();
        let (samples, agg) =
            read_samples(text.as_bytes(), &spec(), id, &EvalsConfig::default()).unwrap();
        assert_eq!(samples.len(), 3);
        assert_eq!(samples[0].input, "qx", "NUL removed");
        let loss = agg.iter().find(|a| a.metric == "loss").unwrap();
        assert_eq!((loss.value, loss.n, loss.primary), (2.0, 3, true));
        assert!(loss.lo <= 2.0 && loss.hi >= 2.0);
        let again = read_samples(text.as_bytes(), &spec(), id, &EvalsConfig::default()).unwrap();
        assert_eq!(again.1, agg, "the same evaluation gives the same interval");
    }

    #[test]
    fn bad_files_are_refused_with_a_reason() {
        let cfg = EvalsConfig::default();
        let id = Uuid::now_v7();
        let cases: Vec<(String, &str)> = vec![
            (
                line("s0", 0, 1.0, 1.0).replace("\"a\"", "\"b\""),
                "doesn't have",
            ),
            (
                line("s0", 0, 1.0, 1.0).replace(",\"loss\":1.0", ""),
                "has the metrics",
            ),
            (
                [line("s0", 0, 1.0, 1.0), line("s0", 1, 1.0, 1.0)].join("\n"),
                "twice",
            ),
            (line("s9", 7, 1.0, 1.0), "limit of 3"),
            (String::new(), "no scored items"),
            ("{not json".into(), "can't be read"),
            (
                line("s0", 0, 1.0, 1.0).replace("\"input\"", "\"extra\":1,\"input\""),
                "can't be read",
            ),
        ];
        for (text, want) in cases {
            let err = read_samples(text.as_bytes(), &spec(), id, &cfg).unwrap_err();
            assert!(err.contains(want), "{err} should mention {want}");
        }
        assert!(read_samples(&[0xff, 0xfe], &spec(), id, &cfg)
            .unwrap_err()
            .contains("UTF-8"));
    }

    #[test]
    fn long_texts_are_cut() {
        let cfg = EvalsConfig {
            max_text_chars: 256,
            ..EvalsConfig::default()
        };
        let long = "é".repeat(1000);
        let text = json!({"task": "a", "sample_id": "s", "position": 0, "input": long,
            "prediction": "p", "scores": {"exact_match": 1.0, "loss": 0.5}})
        .to_string();
        let (s, _) = read_samples(text.as_bytes(), &spec(), Uuid::now_v7(), &cfg).unwrap();
        assert_eq!(s[0].input.chars().count(), 257);
    }
}
