//! A provider can choose numeric settings, never code, destinations or credentials.
use super::*;
use crate::modules::{
    evals::{self, stats::Verdict},
    providers::{self, api, connect, limits::Gate},
};
use mrl_domain::ids::ModelVersionId;
use std::time::Duration;

async fn choose(c: &Call, session: Uuid, id: Uuid, plan: &Plan) -> Result<Value> {
    let provider = plan
        .providers
        .first()
        .and_then(|p| providers::parse_provider_id(p))
        .ok_or_else(|| invalid("Select a provider for AI planning."))?;
    c.allow("tenancy.read").await?;
    let row = api::fetch(c.db(), provider)
        .await?
        .filter(|r| {
            r.org_id == c.org
                && r.project_id == c.project
                && r.command.is_none()
                && r.base_url.is_some()
        })
        .ok_or_else(|| JobsError::not_found("HTTP provider"))?;
    let notices = api::require_notices(c.db(), &row, "teacher_outputs", c.actor())
        .await
        .map_err(|_| invalid("Accept the provider terms for teacher outputs first."))?;
    let limits = &row.limits.0;
    let history:Vec<Value>=sqlx::query_scalar("SELECT result FROM experiment_journal WHERE session_id=$1 AND tool='suggest' AND state='done' ORDER BY created_at DESC LIMIT 5")
        .bind(session).fetch_all(c.db().pool()).await?;
    let prompt=format!("Suggest one small experiment. Avoid settings already tried {}. Return just a JSON object of numeric values, one within each range. Goal {}. Ranges {}. Maximize {} and protect {}.",
        json!(history),plan.goal,json!(plan.variables),plan.success,json!(plan.guards));
    let price = match (limits.price_in_per_mtok, limits.price_out_per_mtok) {
        (Some(a), Some(b)) => ((prompt.len() + 1024) as f64 * a + 512. * b) / 1_000_000.,
        (None, None) if row.kind == "local" => 0.,
        _ => return Err(invalid("Set both token prices before using this provider.")),
    };
    let owner = c.owner().await?;
    let mut tx = c.db().begin().await?;
    let budget = locked(c, &mut tx, owner, session).await?;
    budget.live()?;
    if let Some(old) = entry(&mut tx, session, id).await? {
        if old.tool == "suggest" {
            return old.result.ok_or_else(|| {
                JobsError::illegal(
                    "This suggestion was already requested. Check the journal before retrying.",
                )
            });
        }
        return Err(invalid("Choose a new request id."));
    }
    if budget.runs >= plan.max_runs {
        return Err(invalid(
            "No runs remain. Start a new session to try more settings.",
        ));
    }
    api::lock_live(&mut tx, &row)
        .await
        .map_err(|_| invalid("The provider changed. Review it again."))?;
    if limits.max_spend_usd_per_job.is_some_and(|cap| price > cap)
        || sqlx::query("UPDATE experiment_sessions SET spend=spend+$2 WHERE id=$1 AND spend+$2<=$3")
            .bind(session)
            .bind(price)
            .bind(plan.max_spend)
            .execute(&mut *tx)
            .await?
            .rows_affected()
            != 1
    {
        return Err(invalid("The provider request exceeds the spending limit."));
    }
    let ticket = Uuid::now_v7();
    sqlx::query("INSERT INTO experiment_journal(session_id,id,ticket,actor,tool,arguments,reason,state) VALUES ($1,$2,$3,$4,'suggest',$5,'Request numeric settings from the selected provider.','reserved')")
        .bind(session).bind(id).bind(ticket).bind(c.actor()).bind(json!({"provider":plan.providers.first(),"reserved_usd":price})).execute(&mut *tx).await?;
    api::record_use(
        &mut tx,
        &row,
        "teacher_outputs",
        None,
        None,
        &notices,
        c.actor(),
    )
    .await?;
    c.audit(&mut tx, "experiment.suggest", id).await?;
    tx.commit().await?;
    let answer = async {
        let key = api::key(&c.state, c.db(), &row).await.ok()?;
        let gate = Gate::of(row.id, limits, row.limits_revision);
        let _slot = gate.acquire(Duration::from_secs(1)).await.ok()?;
        let live:bool=sqlx::query_scalar("SELECT NOT stopped AND deadline>clock_timestamp() FROM experiment_sessions WHERE id=$1")
            .bind(session).fetch_one(c.db().pool()).await.ok()?;
        if !live { return None; }
        let target = api::target(c.state.config.server.mode, &row, key);
        let reply = connect::answer(&target, &prompt, 512).await.ok()?;
        serde_json::from_str::<Value>(&reply.text)
            .ok()
            .filter(|v| valid_choice(plan, v))
    }
    .await;
    let mut tx = c.db().begin().await?;
    sqlx::query("UPDATE experiment_journal SET state=$2,result=$3 WHERE ticket=$1")
        .bind(ticket)
        .bind(if answer.is_some() { "done" } else { "failed" })
        .bind(&answer)
        .execute(&mut *tx)
        .await?;
    c.audit(&mut tx, "experiment.suggestion", id).await?;
    tx.commit().await?;
    answer.ok_or_else(|| invalid("Check the provider connection, access and numeric ranges. No valid settings came back."))
}

pub(super) fn valid_choice(plan: &Plan, v: &Value) -> bool {
    v.as_object().is_some_and(|obj| {
        obj.len() == plan.variables.len()
            && plan
                .variables
                .iter()
                .all(|(k, [a, b])| v[k].as_f64().is_some_and(|n| (*a..=*b).contains(&n)))
    })
}

// Promote the lowest final training loss among completed small trials.
// This ranking is only for allocating more compute. Applying a result still
// requires separate held-out evaluation and the promotion gates.
pub(super) async fn promising(c: &Call, session: Uuid, plan: &Plan) -> Result<Value> {
    c.allow("runs.read").await?;
    c.allow(tools_api::action("get_metrics")).await?;
    let trials: Vec<(Uuid, Value)> = sqlx::query_as(
        "SELECT r.id,j.arguments FROM experiment_journal j
        JOIN runs r ON r.submit_key='experiment-'||j.ticket::text AND r.created_by=COALESCE(j.decided_by,j.actor)
        WHERE j.session_id=$1 AND j.tool='start_run' AND r.org_id=$2 AND r.project_id=$3
        AND r.status_summary='COMPLETED' ORDER BY j.created_at",
    )
    .bind(session)
    .bind(c.org)
    .bind(c.project)
    .fetch_all(c.db().pool())
    .await?;
    let mut best = None;
    for (run, args) in trials {
        let engine = &args["config"]["config"]["engine"];
        let choice: Value = plan
            .variables
            .keys()
            .map(|name| (name.clone(), engine[name].clone()))
            .collect();
        if plan
            .training(&choice, true)
            .is_none_or(|t| t != args["config"])
        {
            continue;
        }
        let metrics = tools_api::read(
            c,
            "get_metrics",
            &json!({"run_id":mrl_domain::ids::RunId::from_uuid(run),"names":["train/loss"]}),
        )
        .await?;
        if let Some(loss) = metrics["final"]["train/loss"].as_f64() {
            if best.as_ref().is_none_or(|(score, _)| loss < *score) {
                best = Some((loss, choice));
            }
        }
    }
    best.map(|(_, choice)| choice)
        .ok_or_else(|| invalid("Finish a short trial that records training loss first."))
}

pub(super) async fn step(
    c: &Call,
    session: Uuid,
    id: Uuid,
    plan: &Plan,
    advance: bool,
) -> Result<Value> {
    let mut template = plan
        .template
        .clone()
        .filter(Value::is_object)
        .ok_or_else(|| invalid("Choose a control or a training template."))?;
    let choice = if advance {
        promising(c, session, plan).await?
    } else {
        choose(c, session, id, plan).await?
    };
    let (name, args) = if template["control"].is_object() {
        template["control"]["ratio"] = choice["ratio"].clone();
        ("apply_weight_control", template)
    } else {
        let training = plan.training(&choice, !advance).ok_or_else(|| {
            invalid("Choose a training template with engine settings and at least two steps.")
        })?;
        ("start_run", json!({"config":training}))
    };
    let request = |tool: &str, arguments: Value, salt: u128| tools_api::ExperimentCall {
        session: session.to_string(),
        id: Uuid::from_u128(id.as_u128() ^ salt).to_string(),
        name: tool.into(),
        arguments,
    };
    tools_api::dispatch(
        c,
        request(
            "propose_experiment",
            json!({"plan":{"settings":choice,"goal":plan.goal,"full_training":advance}}),
            1,
        ),
    )
    .await?;
    if name == "start_run"
        && tools_api::dispatch(c, request("validate_run", args.clone(), 2)).await?["ok"] != true
    {
        return Err(invalid(
            "The trial failed validation. Review the journal before starting a run.",
        ));
    }
    tools_api::dispatch(c, request(name, args, 3)).await
}

fn metric<'a>(rows: &'a [evals::api::CompareRow], key: &str) -> Option<&'a evals::api::CompareRow> {
    let mut hits = rows
        .iter()
        .filter(|r| r.metric == key || format!("{}/{}", r.task, r.metric) == key);
    let first = hits.next()?;
    hits.next().is_none().then_some(first)
}

pub(super) async fn report(
    c: &Call,
    session: Uuid,
    id: Uuid,
    plan: &Plan,
    apply: bool,
) -> Result<Value> {
    c.allow("evaluations.read").await?;
    let saved:Option<Value>=sqlx::query_scalar("SELECT result FROM experiment_journal WHERE session_id=$1 AND id=$2 AND tool='report' AND actor=$3 AND state='done'")
        .bind(session).bind(id).bind(c.actor()).fetch_optional(c.db().pool()).await?;
    if apply {
        let version = saved
            .as_ref()
            .and_then(|r| r["best"].as_str())
            .ok_or_else(|| invalid("Choose a saved report with a recommendation."))?;
        return tools_api::dispatch(
            c,
            tools_api::ExperimentCall {
                session: session.to_string(),
                id: Uuid::from_u128(id.as_u128() ^ 4).to_string(),
                name: "promote_model".into(),
                arguments: json!({"model_version_id":version}),
            },
        )
        .await;
    }
    if let Some(result) = saved {
        return Ok(result);
    }
    let suite = plan
        .benchmark
        .as_deref()
        .and_then(|s| evals::ids::parse(evals::ids::SUITE_VERSION, s))
        .ok_or_else(|| invalid("Choose an evaluation suite version."))?;
    // The first evaluated model is the baseline. A retry must evaluate that
    // same version on the selected suite, even if another model finished first.
    let evaluations:Vec<(Uuid,Uuid,String)>=sqlx::query_as("SELECT e.id,e.model_version_id,e.state FROM experiment_journal j JOIN runs r ON r.submit_key='experiment-'||j.ticket::text AND r.created_by=COALESCE(j.decided_by,j.actor)
        JOIN evaluations e ON e.run_id=r.id WHERE j.session_id=$1 AND j.tool='start_eval' AND e.org_id=$2 AND e.project_id=$3 AND e.suite_version_id=$4
        ORDER BY j.created_at,j.id")
        .bind(session).bind(c.org).bind(c.project).bind(suite).fetch_all(c.db().pool()).await?;
    let baseline = evaluations
        .first()
        .and_then(|(_, model, _)| {
            evaluations
                .iter()
                .find(|(_, v, state)| v == model && state == "READY")
        })
        .ok_or_else(|| invalid("Finish a successful evaluation of the baseline version first."))?;
    let load = |id| evals::store::evaluation(c.db(), id);
    let missing = || JobsError::not_found("evaluation");
    let base = load(baseline.0).await?.ok_or_else(missing)?;
    let mut best = None;
    let mut evidence = vec![];
    for (eval, model, _) in &evaluations {
        if *model == base.model_version_id {
            continue;
        }
        let candidate = load(*eval).await?.ok_or_else(missing)?;
        if candidate.state != "READY" {
            continue;
        }
        let rows = evals::api::paired_rows(c.db(), &c.state.config.evals, &candidate, &base)
            .await
            .map_err(|_| invalid("The results are not comparable."))?;
        let guarded = plan.guards.iter().all(|g| {
            metric(&rows, g).is_some_and(|m| {
                m.n_paired > 0
                    && m.unpaired_baseline == 0
                    && m.unpaired_candidate == 0
                    && if m.higher_is_better {
                        m.delta >= 0.
                    } else {
                        m.delta <= 0.
                    }
            })
        });
        let version = ModelVersionId::from_uuid(candidate.model_version_id).to_string();
        if let Some(m) =
            metric(&rows, &plan.success).filter(|m| guarded && m.verdict == Verdict::Better)
        {
            let score = if m.higher_is_better {
                m.delta
            } else {
                -m.delta
            };
            if best.as_ref().is_none_or(|(s, _)| score > *s) {
                best = Some((score, version.clone()));
            }
        }
        evidence.push(json!({"model":version,"guards_pass":guarded,"comparison":rows}));
    }
    if evidence.is_empty() {
        return Err(invalid("Finish a candidate evaluation first."));
    }
    let winner = best.map(|(_, v)| v);
    let summary = if winner.is_some() {
        "The recommended version improved the success metric and held every guard."
    } else {
        "Keep the baseline. No clear improvement passed every guard."
    };
    let settings: Option<Value> = if let Some(model) = winner.as_ref() {
        let v = crate::modules::weightlab::ready(c, model).await?;
        if v.source_kind == "checkpoint" {
            if let Some(run) = v.source_ref["run_id"]
                .as_str()
                .and_then(|s| s.parse::<mrl_domain::ids::RunId>().ok())
            {
                c.allow("runs.read").await?;
                sqlx::query_scalar(
                    "SELECT jsonb_build_object('config',f.submitted)
                    FROM runs r JOIN run_configs f ON f.run_id=r.id AND f.org_id=r.org_id
                    WHERE r.id=$1 AND r.org_id=$2 AND r.project_id=$3 AND r.kind='TRAIN'",
                )
                .bind(run.as_uuid())
                .bind(c.org)
                .bind(c.project)
                .fetch_optional(c.db().pool())
                .await?
            } else {
                None
            }
        } else {
            sqlx::query_scalar("SELECT arguments FROM experiment_journal WHERE session_id=$1 AND tool='apply_weight_control' AND result->>'model_version_id'=$2")
                .bind(session).bind(model).fetch_optional(c.db().pool()).await?
        }
    } else {
        None
    };
    let result = json!({"settings":settings,"summary":summary,"baseline_evaluation":mrl_domain::ids::EvaluationId::from_uuid(base.id),"baseline":ModelVersionId::from_uuid(base.model_version_id),"best":winner,"evidence":evidence});
    let mut tx = c.db().begin().await?;
    locked(c, &mut tx, c.owner().await?, session)
        .await?
        .live()?;
    if let Some(old) = entry(&mut tx, session, id).await? {
        if old.tool == "report" && old.actor == c.actor() {
            return old
                .result
                .ok_or_else(|| invalid("The report is unavailable."));
        }
        return Err(invalid("Choose a new request id for this report."));
    }
    sqlx::query("INSERT INTO experiment_journal(session_id,id,ticket,actor,tool,arguments,reason,state,result)
        VALUES ($1,$2,$3,$4,'report','{}',$5,'done',$6)").bind(session).bind(id).bind(Uuid::now_v7()).bind(c.actor()).bind(summary).bind(&result).execute(&mut *tx).await?;
    c.audit(&mut tx, "experiment.report", id).await?;
    tx.commit().await?;
    Ok(result)
}
