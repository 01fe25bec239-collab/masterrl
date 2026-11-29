//! Gate evaluation: each gate against the candidate's latest READY evaluation on its suite,
//! and the independence rule (at least one passing gate must not score with a reward the
//! model was trained on).

use super::policy::{Gate, Policy};
use crate::db::Db;
use crate::modules::evals::{api as evals_api, ids, spec, store as evals, EvalsConfig, EvalsError};
use mrl_domain::ids::{EvaluationId, ModelVersionId, RewardVersionId, RunId};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeSet;
use uuid::Uuid;

/// One gate's result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema)]
#[schema(as = PromotionGateResult)]
pub struct GateResult {
    /// The suite, `evs_…`.
    pub suite_id: String,
    /// Task.
    pub task: String,
    /// Metric.
    pub metric: String,
    /// The evaluation read, `evr_…`.
    pub evaluation_id: Option<String>,
    /// Its mean.
    pub value: Option<f64>,
    /// 95% interval of the mean.
    pub ci: Option<[f64; 2]>,
    /// The baseline evaluation compared with, `evr_…`.
    pub baseline_evaluation_id: Option<String>,
    /// Paired change (candidate − baseline) and its 95% interval.
    pub delta: Option<[f64; 3]>,
    /// The gate doesn't score with a reward the model was trained on.
    pub independent: bool,
    /// The gate is met.
    pub passed: bool,
    /// Why, in plain words.
    pub reason: String,
}

/// All gates' results.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Outcome {
    /// Per gate.
    pub gates: Vec<GateResult>,
    /// Every gate passed, and one passing gate is independent of the training reward.
    pub passed: bool,
    /// Why not, in plain words.
    pub reason: Option<String>,
    /// Suites whose results were used.
    pub suites: Vec<Uuid>,
    /// Benchmark versions whose results were used.
    pub benchmarks: Vec<Uuid>,
}

/// Reward definitions (`reward_id`) of the runs that trained `mv`: the run of its source
/// checkpoint, and of an adapter's source when it was merged (a few hops at most).
pub async fn training_rewards(db: &Db, mv: Uuid) -> Result<BTreeSet<Uuid>, sqlx::Error> {
    let mut runs = Vec::new();
    let mut next = Some(mv);
    for _ in 0..5 {
        let Some(id) = next.take() else { break };
        let row: Option<(String, Value)> =
            sqlx::query_as("SELECT source_kind, source_ref FROM model_versions WHERE id = $1")
                .bind(id)
                .fetch_optional(db.pool())
                .await?;
        let Some((kind, source)) = row else { break };
        match kind.as_str() {
            "checkpoint" => {
                if let Some(run) = source["run_id"]
                    .as_str()
                    .and_then(|r| r.parse::<RunId>().ok())
                {
                    runs.push(run.as_uuid());
                }
            }
            "merge" => {
                next = source["adapter"]
                    .as_str()
                    .and_then(|a| a.parse::<ModelVersionId>().ok())
                    .map(|a| a.as_uuid());
            }
            _ => {}
        }
    }
    let ids: Vec<Uuid> = sqlx::query_scalar(
        "SELECT DISTINCT v.reward_id FROM runs r JOIN reward_versions v ON v.id = r.reward_version_id
          WHERE r.id = ANY($1)",
    )
    .bind(&runs)
    .fetch_all(db.pool())
    .await?;
    Ok(ids.into_iter().collect())
}

async fn latest(
    db: &Db,
    (org, project): (Uuid, Uuid),
    mv: Uuid,
    suite: Uuid,
) -> Result<Option<evals::EvaluationRow>, sqlx::Error> {
    let id: Option<Uuid> = sqlx::query_scalar(
        "SELECT e.id FROM evaluations e JOIN eval_suite_versions v ON v.id = e.suite_version_id
          WHERE e.org_id = $1 AND e.project_id = $2 AND e.model_version_id = $3
            AND e.subject_kind = 'model_version' AND v.suite_id = $4 AND e.state = 'READY'
          ORDER BY e.created_at DESC, e.id DESC LIMIT 1",
    )
    .bind(org)
    .bind(project)
    .bind(mv)
    .bind(suite)
    .fetch_optional(db.pool())
    .await?;
    match id {
        Some(id) => evals::evaluation(db, id).await,
        None => Ok(None),
    }
}

fn result(g: &Gate, metric: &str, reason: impl Into<String>) -> GateResult {
    GateResult {
        suite_id: g.suite_id.clone(),
        task: g.task.clone(),
        metric: metric.to_owned(),
        evaluation_id: None,
        value: None,
        ci: None,
        baseline_evaluation_id: None,
        delta: None,
        independent: true,
        passed: false,
        reason: reason.into(),
    }
}

/// Whether metric `m` scores with one of the `trained` reward definitions.
async fn dependent(
    db: &Db,
    m: &spec::Metric,
    trained: &BTreeSet<Uuid>,
) -> Result<bool, sqlx::Error> {
    if m.name != "reward" || trained.is_empty() {
        return Ok(false);
    }
    let Some(rwdv) = m
        .params
        .get("reward_version_id")
        .and_then(Value::as_str)
        .and_then(|r| r.parse::<RewardVersionId>().ok())
    else {
        return Ok(false);
    };
    let reward: Option<Uuid> =
        sqlx::query_scalar("SELECT reward_id FROM reward_versions WHERE id = $1")
            .bind(rwdv.as_uuid())
            .fetch_optional(db.pool())
            .await?;
    Ok(reward.is_some_and(|r| trained.contains(&r)))
}

async fn one(
    db: &Db,
    config: &EvalsConfig,
    owner: (Uuid, Uuid),
    mv: Uuid,
    g: &Gate,
    trained: &BTreeSet<Uuid>,
    out: &mut Outcome,
) -> Result<GateResult, EvalsError> {
    let asked = g.metric.clone().unwrap_or_default();
    let Some(suite) = ids::parse(ids::SUITE, &g.suite_id) else {
        return Ok(result(g, &asked, "The gate names no suite."));
    };
    let Some(e) = latest(db, owner, mv, suite).await? else {
        return Ok(result(
            g,
            &asked,
            "This model version has no finished evaluation on the suite yet.",
        ));
    };
    if !out.suites.contains(&suite) {
        out.suites.push(suite);
    }
    let version = evals::version(db, e.suite_version_id).await?;
    for b in version
        .as_ref()
        .map(|v| v.benchmark_version_ids.clone())
        .unwrap_or_default()
    {
        if !out.benchmarks.contains(&b) {
            out.benchmarks.push(b);
        }
    }
    let Some(task) = version
        .as_ref()
        .and_then(|v| v.spec())
        .and_then(|s| s.tasks.into_iter().find(|t| t.id == g.task))
    else {
        return Ok(result(
            g,
            &asked,
            "The evaluated suite version has no such task.",
        ));
    };
    let name = g
        .metric
        .clone()
        .unwrap_or_else(|| task.primary().to_owned());
    let Some(metric) = task.metrics.iter().find(|m| m.name == name) else {
        return Ok(result(g, &name, "The task has no such metric."));
    };
    let higher = spec::higher_is_better(metric);
    let mut r = result(g, &name, "");
    r.evaluation_id = Some(EvaluationId::from_uuid(e.id).to_string());
    r.independent = !dependent(db, metric, trained).await?;
    let row = evals::results(db, e.id)
        .await?
        .into_iter()
        .find(|x| x.task == g.task && x.metric == name);
    let Some(row) = row else {
        r.reason = "The evaluation has no result for this metric.".into();
        return Ok(r);
    };
    r.value = Some(row.value);
    r.ci = Some([row.ci_lo, row.ci_hi]);
    let mut why = Vec::new();
    if let Some(min) = g.min_value {
        let ok = if higher {
            row.value >= min
        } else {
            row.value <= min
        };
        if !ok {
            why.push(format!(
                "the mean {:.4} is {} the threshold {min}",
                row.value,
                if higher { "below" } else { "above" }
            ));
        }
    }
    if let Some(rule) = &g.vs_baseline {
        match e.baseline_evaluation_id {
            None => why.push("the evaluation ran without a baseline to compare with".into()),
            Some(b) => {
                r.baseline_evaluation_id = Some(EvaluationId::from_uuid(b).to_string());
                let base = evals::evaluation(db, b).await?;
                let rows = match &base {
                    Some(base) => evals_api::paired_rows(db, config, &e, base).await.ok(),
                    None => None,
                };
                match rows.and_then(|rows| {
                    rows.into_iter()
                        .find(|x| x.task == g.task && x.metric == name)
                }) {
                    None => why.push("its baseline has no comparable results".into()),
                    Some(c) => {
                        r.delta = Some([c.delta, c.delta_ci_lo, c.delta_ci_hi]);
                        let ok = if higher {
                            c.delta_ci_lo >= -rule.max_drop
                        } else {
                            c.delta_ci_hi <= rule.max_drop
                        };
                        if !ok {
                            why.push(format!(
                                "compared with its baseline it may have dropped by more than {} \
                                 (95% interval of the change: {:.4} to {:.4})",
                                rule.max_drop, c.delta_ci_lo, c.delta_ci_hi
                            ));
                        }
                    }
                }
            }
        }
    }
    r.passed = why.is_empty();
    r.reason = if r.passed {
        "Met.".into()
    } else {
        let joined = why.join("; ");
        format!("{}{}.", joined[..1].to_uppercase(), &joined[1..])
    };
    Ok(r)
}

/// Evaluates `policy` for model version `mv` of the project.
pub async fn evaluate(
    db: &Db,
    config: &EvalsConfig,
    owner: (Uuid, Uuid),
    mv: Uuid,
    policy: &Policy,
) -> Result<Outcome, EvalsError> {
    let trained = training_rewards(db, mv).await?;
    let mut out = Outcome::default();
    for g in &policy.gates {
        let r = one(db, config, owner, mv, g, &trained, &mut out).await?;
        out.gates.push(r);
    }
    let all = out.gates.iter().all(|g| g.passed);
    let independent = out.gates.iter().any(|g| g.passed && g.independent);
    out.passed = all && independent;
    out.reason = if !all {
        let n = out.gates.iter().filter(|g| !g.passed).count();
        Some(format!("{n} of {} gates are not met.", out.gates.len()))
    } else if !independent {
        Some(
            "Every gate scores with a reward this model was trained on; add a gate it wasn't \
             trained to please."
                .into(),
        )
    } else {
        None
    };
    Ok(out)
}
