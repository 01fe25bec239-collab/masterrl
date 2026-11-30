//! Gate evaluation: each gate against the candidate's latest READY evaluation on its suite,
//! and the independence rule (at least one passing gate must not score with a reward the
//! model was trained on).

use super::policy::{Gate, Policy};
use crate::db::{Db, Tx};
use crate::modules::evals::{api as evals_api, ids, spec, store as evals, EvalsConfig, EvalsError};
use mrl_domain::ids::{EvaluationId, RewardVersionId};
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
    evidence: std::collections::BTreeMap<Uuid, Option<Uuid>>,
}

/// Digests of the reward versions used anywhere in the model's training lineage.
async fn training_rewards(db: &Db, org: Uuid, mv: Uuid) -> Result<BTreeSet<String>, sqlx::Error> {
    let runs = evals::training_runs(db, org, mv, None).await?;
    let hashes: Vec<String> = sqlx::query_scalar(
        "SELECT DISTINCT v.content_sha256 FROM runs r JOIN reward_versions v ON v.id = r.reward_version_id
          WHERE r.org_id = $1 AND r.id = ANY($2)",
    )
    .bind(org)
    .bind(&runs)
    .fetch_all(db.pool())
    .await?;
    Ok(hashes.into_iter().collect())
}

async fn latest<'a>(
    conn: impl sqlx::PgExecutor<'a>,
    (org, project): (Uuid, Uuid),
    mv: Uuid,
    version: Uuid,
) -> Result<Option<Uuid>, sqlx::Error> {
    sqlx::query_scalar(
        "SELECT e.id FROM evaluations e
          WHERE e.org_id = $1 AND e.project_id = $2 AND e.model_version_id = $3
            AND e.subject_kind = 'model_version' AND e.suite_version_id = $4 AND e.state = 'READY'
          ORDER BY e.created_at DESC, e.id DESC LIMIT 1",
    )
    .bind(org)
    .bind(project)
    .bind(mv)
    .bind(version)
    .fetch_optional(conn)
    .await
}

/// Confirm the evaluated results still match while holding the model version's row lock.
pub(super) async fn unchanged(
    tx: &mut Tx,
    owner: (Uuid, Uuid),
    mv: Uuid,
    outcome: &Outcome,
) -> Result<bool, sqlx::Error> {
    for (&version, &id) in &outcome.evidence {
        if latest(&mut **tx, owner, mv, version).await? != id {
            return Ok(false);
        }
    }
    Ok(true)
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

/// Whether metric `m` scores with one of the training reward digests.
async fn dependent(
    db: &Db,
    m: &spec::Metric,
    trained: &BTreeSet<String>,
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
    let reward: Option<String> =
        sqlx::query_scalar("SELECT content_sha256 FROM reward_versions WHERE id = $1")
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
    trained: &BTreeSet<String>,
    out: &mut Outcome,
) -> Result<GateResult, EvalsError> {
    let asked = g.metric.clone().unwrap_or_default();
    let Some(suite) = ids::parse(ids::SUITE, &g.suite_id) else {
        return Ok(result(g, &asked, "The gate names no suite."));
    };
    let Some(pinned_version) = g
        .suite_version_id
        .as_deref()
        .and_then(|id| ids::parse(ids::SUITE_VERSION, id))
    else {
        return Ok(result(
            g,
            &asked,
            "Save the policy again to select a suite version.",
        ));
    };
    let selected = match out.evidence.get(&pinned_version) {
        Some(&id) => id,
        None => {
            let id = latest(db.pool(), owner, mv, pinned_version).await?;
            out.evidence.insert(pinned_version, id);
            id
        }
    };
    let evaluation = match selected {
        Some(id) => evals::evaluation(db, id).await?,
        None => None,
    };
    let Some(e) = evaluation else {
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
    let Some(suite_spec) = version.as_ref().and_then(|v| v.spec()) else {
        return Ok(result(
            g,
            &asked,
            "The evaluated suite version could not be read.",
        ));
    };
    let Some(task) = suite_spec.tasks.iter().find(|t| t.id == g.task) else {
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
        match rule
            .baseline_evaluation_id
            .as_deref()
            .and_then(|id| id.parse::<EvaluationId>().ok())
            .map(|id| id.as_uuid())
        {
            None => why.push("the policy needs a pinned baseline evaluation".into()),
            Some(b) => {
                r.baseline_evaluation_id = Some(EvaluationId::from_uuid(b).to_string());
                let base = evals::evaluation(db, b).await?;
                let rows = match &base {
                    Some(base) if (base.org_id, base.project_id) == owner && base.id != e.id => {
                        if base.state == "READY" && base.suite_version_id == e.suite_version_id {
                            Some(evals_api::paired_rows(db, config, &e, base).await?)
                        } else {
                            None
                        }
                    }
                    Some(_) => None,
                    None => None,
                };
                match rows.and_then(|rows| {
                    rows.into_iter()
                        .find(|x| x.task == g.task && x.metric == name)
                }) {
                    None => why.push("its baseline has no comparable results".into()),
                    Some(c) if c.n_paired < suite_spec.min_paired as usize => {
                        why.push(format!(
                            "the comparison needs {} paired items and has {}",
                            suite_spec.min_paired, c.n_paired
                        ));
                    }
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
    let trained = training_rewards(db, owner.0, mv).await?;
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
