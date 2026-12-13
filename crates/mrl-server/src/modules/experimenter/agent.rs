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
    let prompt=format!("Suggest one small experiment. Return just a JSON object of numeric values, one within each range. Goal {}. Ranges {}. Maximize {} and protect {}.",
        plan.goal,json!(plan.variables),plan.success,json!(plan.guards));
    let price = match (limits.price_in_per_mtok, limits.price_out_per_mtok) {
        (Some(a), Some(b)) => ((prompt.len() + 1024) as f64 * a + 512. * b) / 1_000_000.,
        _ if row.kind == "local" => 0.,
        _ => return Err(invalid("Set both token prices before using this provider.")),
    };
    let owner = c.owner().await?;
    let mut tx = c.db().begin().await?;
    locked(c, &mut tx, owner, session).await?.live()?;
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
    let key = api::key(&c.state, c.db(), &row)
        .await
        .map_err(|_| invalid("Check the provider credential."))?;
    let gate = Gate::of(row.id, limits, row.limits_revision);
    let _slot = gate
        .acquire(Duration::from_secs(1))
        .await
        .map_err(|_| invalid("The provider is busy."))?;
    let target = api::target(c.state.config.server.mode, &row, key);
    let answer = connect::answer(&target, &prompt, 512)
        .await
        .ok()
        .and_then(|a| serde_json::from_str::<Value>(&a.text).ok())
        .filter(|v| valid_choice(plan, v));
    let mut tx = c.db().begin().await?;
    sqlx::query("UPDATE experiment_journal SET state=$2,result=$3 WHERE ticket=$1")
        .bind(ticket)
        .bind(if answer.is_some() { "done" } else { "failed" })
        .bind(&answer)
        .execute(&mut *tx)
        .await?;
    c.audit(&mut tx, "experiment.suggestion", id).await?;
    tx.commit().await?;
    answer.ok_or_else(|| invalid("The provider did not return valid settings within the ranges."))
}

fn valid_choice(plan: &Plan, v: &Value) -> bool {
    v.as_object().is_some_and(|obj| {
        obj.len() == plan.variables.len()
            && plan
                .variables
                .iter()
                .all(|(k, [a, b])| v[k].as_f64().is_some_and(|n| (*a..=*b).contains(&n)))
    })
}

pub(super) async fn step(c: &Call, session: Uuid, id: Uuid, plan: &Plan) -> Result<Value> {
    let mut template = plan
        .template
        .clone()
        .filter(Value::is_object)
        .ok_or_else(|| invalid("Choose a control or a training template."))?;
    let choice = choose(c, session, id, plan).await?;
    let (name, args) = if template["control"].is_object() {
        template["control"]["ratio"] = choice["ratio"].clone();
        ("apply_weight_control", template)
    } else {
        let config = template["config"]
            .as_object_mut()
            .ok_or_else(|| invalid("Choose a training template with settings."))?;
        for key in plan.variables.keys() {
            config.insert(key.clone(), choice[key].clone());
        }
        ("start_run", json!({"config":template}))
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
            json!({"plan":{"settings":choice,"goal":plan.goal}}),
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
    let suite = plan
        .benchmark
        .as_deref()
        .and_then(|s| evals::ids::parse(evals::ids::SUITE_VERSION, s))
        .ok_or_else(|| invalid("Choose an evaluation suite version."))?;
    let ids:Vec<Uuid>=sqlx::query_scalar("SELECT e.id FROM experiment_journal j JOIN runs r ON r.submit_key='experiment-'||j.ticket::text AND r.created_by=j.actor
        JOIN evaluations e ON e.run_id=r.id WHERE j.session_id=$1 AND j.tool='start_eval' AND e.org_id=$2 AND e.project_id=$3 AND e.suite_version_id=$4 AND e.state='READY'
        ORDER BY j.created_at LIMIT 100")
        .bind(session).bind(c.org).bind(c.project).bind(suite).fetch_all(c.db().pool()).await?;
    if ids.len() < 2 {
        return Err(invalid(
            "Finish the baseline and at least one candidate evaluation first.",
        ));
    }
    let load = |id| evals::store::evaluation(c.db(), id);
    let missing = || JobsError::not_found("evaluation");
    let base = load(ids[0]).await?.ok_or_else(missing)?;
    let mut best = None;
    let mut evidence = vec![];
    for eval in &ids[1..] {
        let candidate = load(*eval).await?.ok_or_else(missing)?;
        let rows = evals::api::paired_rows(c.db(), &c.state.config.evals, &candidate, &base)
            .await
            .map_err(|_| invalid("The results are not comparable."))?;
        let guarded = plan.guards.iter().all(|g| {
            metric(&rows, g).is_some_and(|m| {
                m.n_paired > 0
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
    let winner = best.map(|(_, v)| v);
    if apply {
        let version = winner
            .ok_or_else(|| invalid("No candidate clearly improved without a guard regression."))?;
        return tools_api::dispatch(
            c,
            tools_api::ExperimentCall {
                session: session.to_string(),
                id: id.to_string(),
                name: "promote_model".into(),
                arguments: json!({"model_version_id":version}),
            },
        )
        .await;
    }
    let summary = if winner.is_some() {
        "The recommended version improved the success metric and held every guard."
    } else {
        "Keep the baseline. No clear improvement passed every guard."
    };
    let result = json!({"summary":summary,"baseline":ModelVersionId::from_uuid(base.model_version_id),"best":winner,"evidence":evidence});
    let mut tx = c.db().begin().await?;
    sqlx::query("INSERT INTO experiment_journal(session_id,id,ticket,actor,tool,arguments,reason,state,result)
        VALUES ($1,$2,$3,$4,'report','{}',$5,'done',$6) ON CONFLICT DO NOTHING").bind(session).bind(id).bind(Uuid::now_v7()).bind(c.actor()).bind(summary).bind(&result).execute(&mut *tx).await?;
    c.audit(&mut tx, "experiment.report", id).await?;
    tx.commit().await?;
    Ok(result)
}
