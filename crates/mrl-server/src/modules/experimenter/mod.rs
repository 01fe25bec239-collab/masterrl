//! Persistent session decisions. Reserve limits before any compute or provider call.
mod agent;
mod guard;
use crate::app::AppState;
use crate::db::Tx;
use crate::modules::{
    alerts::{AlertScope, AlertSink, NewAlert, Severity},
    jobs::{scope, JobsError},
    runs::api::{RunKind, RunSubmission},
    tools_api,
    weightlab::{decode, invalid, Call, Lab, Result},
};
use crate::seams::RequestContext;
use axum::{
    extract::{Path, State},
    Extension, Json,
};
pub(crate) use guard::expire;
pub use guard::Guard;
use mrl_domain::ids::{DatasetVersionId, NodeId};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use uuid::Uuid;

#[derive(Default, Debug, PartialEq, Deserialize, Clone, Copy)]
#[serde(rename_all = "snake_case")]
enum Mode {
    #[default]
    AutoReview,
    FullPermission,
    AskEveryTime,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    goal: String,
    variables: BTreeMap<String, [f64; 2]>,
    success: String,
    guards: Vec<String>,
    #[serde(default)]
    mode: Mode,
    max_runs: i32,
    max_gpu_hours: f64,
    wall_seconds: i32,
    machines: Vec<NodeId>,
    providers: Vec<String>,
    max_spend: f64,
    #[serde(default)]
    datasets: Vec<DatasetVersionId>,
    template: Option<Value>,
    benchmark: Option<String>,
}
impl Plan {
    fn valid(&self) -> bool {
        !self.goal.trim().is_empty()
            && self.goal.len() <= 2000
            && !self.success.trim().is_empty()
            && self.guards.len() <= 16
            && self.guards.iter().all(|s| !s.trim().is_empty())
            && !self.variables.is_empty()
            && self.variables.len() <= 16
            && self.variables.iter().all(|(k, [a, b])| {
                !k.is_empty() && k.len() <= 100 && a <= b && a.is_finite() && b.is_finite()
            })
            && (1..=1000).contains(&self.max_runs)
            && (0.0..=100000.0).contains(&self.max_gpu_hours)
            && (1..=2592000).contains(&self.wall_seconds)
            && !self.machines.is_empty()
            && self.machines.len() <= 100
            && self.providers.len() <= 32
            && self
                .providers
                .iter()
                .all(|p| crate::modules::providers::parse_provider_id(p).is_some())
            && (0.0..=100000.0).contains(&self.max_spend)
    }

    fn fits(&self, runs: i32, seconds: i64, extra: i64) -> bool {
        runs < self.max_runs && seconds.saturating_add(extra) as f64 <= self.max_gpu_hours * 3600.
    }

    // Build both sizes from the same approved template. The provider can only
    // vary numeric engine settings. It never controls the trial length.
    fn training(&self, choice: &Value, pilot: bool) -> Option<Value> {
        if !agent::valid_choice(self, choice) || self.variables.contains_key("max_steps") {
            return None;
        }
        let mut template = self.template.clone()?;
        let engine = template
            .get_mut("config")?
            .get_mut("engine")?
            .as_object_mut()?;
        let steps = engine.get("max_steps")?.as_u64().filter(|n| *n >= 2)?;
        if pilot {
            engine.insert("max_steps".into(), json!((steps / 10).max(1)));
        }
        for key in self.variables.keys() {
            engine.insert(key.clone(), choice[key].clone());
        }
        Some(template)
    }

    // A second, deterministic review of the exact action. Auto-review escalates
    // changes outside the planned variables or the agreed benchmark.
    fn review(&self, tool: &str, args: &Value) -> bool {
        match tool {
            "start_eval" => self
                .benchmark
                .as_ref()
                .is_some_and(|b| args["benchmark"] == *b),
            "apply_weight_control" => self.variables.get("ratio").is_some_and(|[lo, hi]| {
                args["control"]["ratio"]
                    .as_f64()
                    .is_some_and(|v| (*lo..=*hi).contains(&v))
                    && self.template.as_ref().is_some_and(|t| {
                        t["model_version_id"] == args["model_version_id"]
                            && t["control"]["method"] == args["control"]["method"]
                            && t["control"]["other"] == args["control"]["other"]
                            && t["control"]["layers"] == args["control"]["layers"]
                    })
            }),
            "start_run" => {
                let engine = &args["config"]["config"]["engine"];
                let choice: Value = self
                    .variables
                    .keys()
                    .map(|name| (name.clone(), engine[name].clone()))
                    .collect();
                self.training(&choice, true)
                    .is_some_and(|t| t == args["config"])
            }
            _ => false,
        }
    }
}

fn asks(mode: Mode, risk: &str, flagged: bool, over: bool) -> bool {
    match risk {
        "read_only" | "plan" => false,
        "compute" => over || mode == Mode::AskEveryTime || (mode == Mode::AutoReview && flagged),
        _ => true, // v1's only important tool is promotion. No mode can approve it.
    }
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExperimentCommand {
    session: String,
    action: String,
    id: Option<String>,
    #[schema(value_type=Option<Object>)]
    plan: Option<Value>,
}

#[utoipa::path(get,path="/projects/{prj}/experimenter",operation_id="experiment_sessions",tag="weightlab",params(("prj"=String,Path)),responses((status=200,body=Object)))]
pub(crate) async fn list(
    State(state): State<AppState>,
    Extension(lab): Extension<Lab>,
    ctx: RequestContext,
    Path(prj): Path<String>,
) -> Result<Json<Value>> {
    let c = Call::new(state, lab, ctx, prj, "runs.submit").await?;
    c.human()?;
    let rows:Vec<Value>=sqlx::query_scalar("SELECT jsonb_build_object('id',s.id,'plan',plan,'runs',runs,'gpu_seconds',gpu_seconds,'spend',spend,'deadline',deadline,
         'stopped',stopped OR deadline<=now(),'journal',COALESCE((SELECT jsonb_agg(jsonb_build_object('id',id,'tool',tool,'arguments',arguments,'result',result,
         'reason',reason,'state',state,'at',created_at,'approved_at',approved_at,'requested_by',actor,'decided_by',decided_by) ORDER BY created_at) FROM experiment_journal j WHERE j.session_id=s.id),'[]'))
         FROM experiment_sessions s WHERE org_id=$1 AND project_id=$2 AND owner_id=$3
         AND ((NOT stopped AND deadline>now()) OR s.id IN
             (SELECT id FROM experiment_sessions WHERE org_id=$1 AND project_id=$2 AND owner_id=$3 ORDER BY created_at DESC LIMIT 30))
         ORDER BY created_at DESC")
        .bind(c.org).bind(c.project).bind(c.owner().await?).fetch_all(c.db().pool()).await?;
    Ok(Json(json!({"sessions":rows})))
}

#[utoipa::path(post,path="/projects/{prj}/experimenter",operation_id="experiment_change",tag="weightlab",params(("prj"=String,Path)),request_body=ExperimentCommand,responses((status=200,body=Object)))]
pub(crate) async fn change(
    State(state): State<AppState>,
    Extension(lab): Extension<Lab>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    Json(body): Json<ExperimentCommand>,
) -> Result<Json<Value>> {
    let c = Call::new(state, lab, ctx, prj, "runs.submit").await?;
    c.human()?;
    let session: Uuid = scope::parse_id(&body.session, "session")?;
    let owner = c.owner().await?;
    let action = body.action.as_str();
    if action == "open" {
        let raw = body.plan.unwrap_or_default();
        scope::no_nul(&raw)?;
        let plan: Plan = decode(raw.clone())?;
        if !plan.valid() || raw.to_string().len() > 32768 {
            return Err(invalid(
                "Enter a goal, variables, metrics and valid session limits.",
            ));
        }
        let mut tx = c.db().begin().await?;
        let created = sqlx::query(
            "INSERT INTO experiment_sessions(id,org_id,project_id,owner_id,plan,deadline)
          VALUES ($1,$2,$3,$4,$5,now()+make_interval(secs=>$6)) ON CONFLICT DO NOTHING",
        )
        .bind(session)
        .bind(c.org)
        .bind(c.project)
        .bind(owner)
        .bind(&raw)
        .bind(f64::from(plan.wall_seconds))
        .execute(&mut *tx)
        .await?;
        if created.rows_affected() == 0 {
            if locked(&c, &mut tx, owner, session).await?.plan != raw {
                return Err(invalid("Use a new session id for a new plan."));
            }
        } else {
            c.audit(&mut tx, "experiment.open", session).await?;
        }
        tx.commit().await?;
        return Ok(Json(json!({"session":session.to_string()})));
    }
    let mut tx = c.db().begin().await?;
    let row = locked(&c, &mut tx, owner, session).await?;
    if action == "stop" {
        sqlx::query("UPDATE experiment_sessions SET stopped=true WHERE id=$1")
            .bind(session)
            .execute(&mut *tx)
            .await?;
        close_pending(&mut tx, c.org, session, c.actor()).await?;
        c.audit(&mut tx, "experiment.stop", session).await?;
        tx.commit().await?;
        return Ok(Json(json!({"stopped":true})));
    }
    row.live()?;
    let plan: Plan = decode(row.plan)?;
    let id: Uuid = scope::parse_id(body.id.as_deref().unwrap_or_default(), "call")?;
    if matches!(action, "approve" | "decline" | "retry") {
        let entry = entry(&mut tx, session, id)
            .await?
            .ok_or_else(|| JobsError::not_found("approval"))?;
        if action == "retry"
            && entry.state == "reserved"
            && entry.decided_by.as_deref().unwrap_or(&entry.actor) == c.actor()
            && entry.tool != "suggest"
        {
            tx.commit().await?;
            return Ok(Json(finish(&c, session, entry, &plan).await?));
        }
        if entry.state != "pending" || action == "retry" {
            return Err(JobsError::illegal("This approval is no longer pending."));
        }
        let yes = action == "approve";
        if yes && entry.reason == BUDGET {
            return Err(invalid(
                "Open a new session with higher limits before running this request.",
            ));
        }
        if !yes
            && entry.reason != BUDGET
            && tools_api::validate(&entry.tool, &entry.arguments)? == "compute"
        {
            let seconds = charge(&plan, &entry.tool, &entry.arguments)?;
            sqlx::query(
                "UPDATE experiment_sessions SET runs=runs-1,gpu_seconds=gpu_seconds-$2 WHERE id=$1",
            )
            .bind(session)
            .bind(seconds)
            .execute(&mut *tx)
            .await?;
        }
        sqlx::query("UPDATE experiment_journal SET state=$3,decided_by=$4,approved_at=CASE WHEN $5 THEN now() END WHERE session_id=$1 AND id=$2")
            .bind(session).bind(id).bind(if yes{"reserved"}else{"declined"}).bind(c.actor()).bind(yes).execute(&mut *tx).await?;
        AlertSink::resolve(&mut tx, c.org, &alert_key(session, id), c.actor()).await?;
        c.audit(
            &mut tx,
            if yes {
                "experiment.approve"
            } else {
                "experiment.decline"
            },
            id,
        )
        .await?;
        tx.commit().await?;
        if !yes {
            return Ok(Json(json!({"state":"declined"})));
        }
        return Ok(Json(finish(&c, session, entry, &plan).await?));
    }
    tx.commit().await?;
    match action {
        "step" | "advance" => Ok(Json(
            agent::step(&c, session, id, &plan, action == "advance").await?,
        )),
        "report" | "apply" => Ok(Json(
            agent::report(&c, session, id, &plan, action == "apply").await?,
        )),
        _ => Err(invalid("Choose a session action.")),
    }
}

#[derive(sqlx::FromRow)]
struct Session {
    plan: Value,
    active: bool,
    runs: i32,
    gpu_seconds: i64,
}
impl Session {
    fn live(&self) -> Result<()> {
        if !self.active {
            return Err(JobsError::illegal(
                "The session stopped or reached its time limit.",
            ));
        }
        Ok(())
    }
}
async fn locked(c: &Call, tx: &mut Tx, owner: Uuid, id: Uuid) -> Result<Session> {
    sqlx::query_as("SELECT plan,NOT stopped AND deadline>clock_timestamp() AS active,runs,gpu_seconds
        FROM experiment_sessions WHERE id=$1 AND owner_id=$2 AND project_id=$3 AND org_id=$4 FOR UPDATE")
        .bind(id).bind(owner).bind(c.project).bind(c.org).fetch_optional(&mut **tx).await?.ok_or_else(||JobsError::not_found("session"))
}

#[derive(sqlx::FromRow)]
struct Entry {
    ticket: Uuid,
    tool: String,
    arguments: Value,
    state: String,
    actor: String,
    decided_by: Option<String>,
    reason: String,
    result: Option<Value>,
}
async fn entry(tx: &mut Tx, session: Uuid, id: Uuid) -> Result<Option<Entry>> {
    Ok(
        sqlx::query_as("SELECT * FROM experiment_journal WHERE session_id=$1 AND id=$2")
            .bind(session)
            .bind(id)
            .fetch_optional(&mut **tx)
            .await?,
    )
}
async fn close_pending(tx: &mut Tx, org: Uuid, session: Uuid, actor: &str) -> Result<()> {
    let pending:Vec<Uuid>=sqlx::query_scalar("UPDATE experiment_journal SET state='declined' WHERE session_id=$1 AND state='pending' RETURNING id")
            .bind(session).fetch_all(&mut **tx).await?;
    for id in pending {
        AlertSink::resolve(tx, org, &alert_key(session, id), actor).await?;
    }
    Ok(())
}
fn alert_key(session: Uuid, id: Uuid) -> String {
    format!("experiment:{session}:{id}")
}
const BUDGET: &str = "The request exceeds the hard limits. Start a new session to raise them.";

fn charge(plan: &Plan, name: &str, args: &Value) -> Result<i64> {
    if name != "start_run" {
        return Ok(0);
    }
    let sub: RunSubmission = decode(args["config"].clone())?;
    if sub.kind != RunKind::Train
        || !sub.secret_ids.is_empty()
        || !sub.artifact_inputs.is_empty()
        || sub.reward_version_id.is_some()
        || sub
            .dataset_version_ids
            .iter()
            .any(|d| !plan.datasets.contains(d))
    {
        return Err(invalid(
            "Use approved training data without secret, provider or artifact grants.",
        ));
    }
    let seconds = sub
        .max_runtime_seconds
        .filter(|s| (1..=i64::from(plan.wall_seconds)).contains(s))
        .ok_or_else(|| invalid("Set a run time within the session time limit."))?;
    let resources = sub
        .resources
        .ok_or_else(|| invalid("Choose one approved machine."))?;
    let [role] = resources.roles.as_slice() else {
        return Err(invalid("Choose a single training role."));
    };
    if role.replicas != 1
        || role.node_ids.is_empty()
        || role.node_ids.iter().any(|id| !plan.machines.contains(id))
    {
        return Err(invalid("Use only machines approved for this session."));
    }
    Ok(i64::from(role.gpu_count) * seconds)
}

pub(crate) async fn call(
    c: &Call,
    session: Uuid,
    id: Uuid,
    name: &str,
    args: Value,
    risk: &str,
) -> Result<Value> {
    c.allow(tools_api::action(name)).await?;
    if risk == "compute" {
        c.allow("runs.submit").await?;
    }
    let owner = c.owner().await?;
    // The plan is immutable. Read pilot evidence outside the session lock.
    let mut winner = None;
    if name == "start_run" {
        let raw:Value=sqlx::query_scalar("SELECT plan FROM experiment_sessions WHERE id=$1 AND owner_id=$2 AND org_id=$3 AND project_id=$4 AND NOT stopped AND deadline>now()")
            .bind(session).bind(owner).bind(c.org).bind(c.project).fetch_optional(c.db().pool()).await?.ok_or_else(||JobsError::not_found("live session"))?;
        let plan: Plan = decode(raw)?;
        if plan.mode == Mode::AutoReview && !plan.review(name, &args) {
            if let Ok(choice) = agent::promising(c, session, &plan).await {
                winner = plan.training(&choice, false);
            }
        }
    }
    let mut tx = c.db().begin().await?;
    let row = locked(c, &mut tx, owner, session).await?;
    row.live()?;
    let plan: Plan = decode(row.plan)?;
    if risk == "read_only" {
        tx.commit().await?;
        return tools_api::read(c, name, &args).await;
    }
    if let Some(old) = entry(&mut tx, session, id).await? {
        if old.tool != name || old.arguments != args || old.actor != c.actor() {
            return Err(invalid(
                "That call id already belongs to a different request.",
            ));
        }
        tx.commit().await?;
        if old.state == "failed" {
            let result = old.result.unwrap_or_default();
            let status = result["status"]
                .as_u64()
                .and_then(|s| u16::try_from(s).ok())
                .and_then(|s| axum::http::StatusCode::from_u16(s).ok())
                .unwrap_or(axum::http::StatusCode::INTERNAL_SERVER_ERROR);
            return Err(tools_api::problem(
                &result["error"],
                status,
                &result["message"],
                &result["errors"],
            ));
        }
        return if old.state == "reserved"
            && old.decided_by.as_deref().is_none_or(|a| a == c.actor())
        {
            finish(c, session, old, &plan).await
        } else {
            Ok(old
                .result
                .unwrap_or_else(|| json!({"state":old.state,"reason":old.reason})))
        };
    }
    let extra = charge(&plan, name, &args)?;
    let compute = risk == "compute";
    let over = compute && !plan.fits(row.runs, row.gpu_seconds, extra);
    let flag = compute && !plan.review(name, &args) && winner.as_ref() != Some(&args["config"]);
    let ask = asks(plan.mode, risk, flag, over);
    let reason = if over {
        BUDGET
    } else if risk == "important" {
        "Promotion requires human review."
    } else if flag && ask {
        "This action differs from the approved plan."
    } else if ask {
        "The session asks before each compute action."
    } else if compute {
        "Within the session limits."
    } else {
        "Plan or validation only."
    };
    if compute && !over {
        sqlx::query(
            "UPDATE experiment_sessions SET runs=runs+1,gpu_seconds=gpu_seconds+$2 WHERE id=$1",
        )
        .bind(session)
        .bind(extra)
        .execute(&mut *tx)
        .await?;
    }
    let ticket = Uuid::now_v7();
    let record: Entry = sqlx::query_as(
        "INSERT INTO experiment_journal(session_id,id,ticket,actor,tool,arguments,reason,state)
        VALUES ($1,$2,$3,$4,$5,$6,$7,$8) RETURNING *",
    )
    .bind(session)
    .bind(id)
    .bind(ticket)
    .bind(c.actor())
    .bind(name)
    .bind(&args)
    .bind(reason)
    .bind(if ask { "pending" } else { "reserved" })
    .fetch_one(&mut *tx)
    .await?;
    if ask {
        AlertSink::fire(
            &mut tx,
            &NewAlert {
                org: c.org,
                project: Some(c.project),
                scope: AlertScope::System,
                source: "budget",
                code: "experiment.approval".into(),
                severity: Severity::Warning,
                title: "Review a request in Weight Lab.".into(),
                details: json!({}),
                dedup_key: alert_key(session, id),
            },
        )
        .await?;
    }
    c.audit(&mut tx, "experiment.propose", id).await?;
    tx.commit().await?;
    if ask {
        return Ok(json!({"state":"pending","id":id.to_string(),"reason":reason}));
    }
    finish(c, session, record, &plan).await
}

async fn finish(c: &Call, session: Uuid, item: Entry, plan: &Plan) -> Result<Value> {
    c.allow(tools_api::action(&item.tool)).await?;
    // Serialize execution without holding a pool connection during a routed submission.
    let mut conn = c.db().dedicated().await?;
    if !sqlx::query_scalar::<_, bool>("SELECT pg_try_advisory_lock(hashtextextended($1,49002))")
        .bind(item.ticket.to_string())
        .fetch_one(&mut conn)
        .await?
    {
        return Err(JobsError::illegal(
            "This action is running. Refresh the journal.",
        ));
    }
    let live:bool=sqlx::query_scalar("SELECT EXISTS(SELECT 1 FROM experiment_journal j JOIN experiment_sessions s ON s.id=j.session_id
        WHERE j.ticket=$1 AND j.session_id=$2 AND j.state='reserved' AND COALESCE(j.decided_by,j.actor)=$3 AND NOT s.stopped AND s.deadline>now())")
        .bind(item.ticket).bind(session).bind(c.actor()).fetch_one(&mut conn).await?;
    if !live {
        return Err(JobsError::illegal(
            "The action finished or the session stopped.",
        ));
    }
    let out = tools_api::execute(c, item.ticket, &item.tool, &item.arguments, &plan.machines).await;
    let (status, result) = match &out {
        Ok(v) => ("done", v.clone()),
        Err(e) => {
            use axum::http::StatusCode;
            let uncertain =
                "The request could not be confirmed. Check the run list before trying again.";
            let (status, message) = match e {
                JobsError::Api(a) => (a.code.status(), a.detail.as_str()),
                JobsError::Domain(d) => (d.status, d.detail.as_str()),
                JobsError::Db(crate::db::DbError::Unavailable(_)) | JobsError::Seam(_) => {
                    (StatusCode::SERVICE_UNAVAILABLE, uncertain)
                }
                JobsError::Db(_) => (StatusCode::INTERNAL_SERVER_ERROR, uncertain),
            };
            let mut result = json!({"error":e.code(),"status":status.as_u16(),"message":message});
            if let JobsError::Api(a) = e {
                if !a.errors.is_empty() {
                    result["errors"] = json!(a.errors);
                }
            }
            ("failed", result)
        }
    };
    let mut tx = c.db().begin().await?;
    sqlx::query(
        "UPDATE experiment_journal SET state=$2,result=$3 WHERE ticket=$1 AND state='reserved'",
    )
    .bind(item.ticket)
    .bind(status)
    .bind(result)
    .execute(&mut *tx)
    .await?;
    c.audit(&mut tx, "experiment.result", item.ticket).await?;
    tx.commit().await?;
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_approval_mode() {
        for mode in [Mode::AutoReview, Mode::AskEveryTime, Mode::FullPermission] {
            for risk in ["plan", "read_only"] {
                assert!(!asks(mode, risk, true, true))
            }
            assert!(asks(mode, "important", false, false));
            assert!(asks(mode, "compute", false, true));
            assert_eq!(
                asks(mode, "compute", true, false),
                mode != Mode::FullPermission
            );
            assert_eq!(
                asks(mode, "compute", false, false),
                mode == Mode::AskEveryTime
            );
        }
    }

    #[test]
    fn pilots_change_only_engine_settings_and_length() {
        let raw = json!({"goal":"Improve accuracy","variables":{"learning_rate":[0.001,0.01]},"success":"accuracy","guards":[],"max_runs":3,
            "wall_seconds":3600,"max_gpu_hours":0.5,"machines":[NodeId::new()],"providers":[],"max_spend":0,
            "template":{"name":"Trial","config":{"engine":{"max_steps":100}}}});
        let plan: Plan = decode(raw).unwrap();
        let choice = json!({"learning_rate":0.003});
        for (pilot, steps) in [(true, 10), (false, 100)] {
            let mut args = json!({"config":plan.training(&choice,pilot).unwrap()});
            assert_eq!(args["config"]["config"]["engine"]["max_steps"], steps);
            assert_eq!(plan.review("start_run", &args), pilot);
            args["config"]["config"]["engine"]["max_steps"] = json!(101);
            assert!(!plan.review("start_run", &args));
        }
        assert!(plan.training(&json!({"learning_rate":1}), true).is_none());
    }

    #[test]
    fn enforce_limits() {
        let node = NodeId::new();
        let raw = json!({"goal":"Improve accuracy","variables":{"ratio":[0,1]},"success":"accuracy","guards":[],"max_runs":3,
            "wall_seconds":3600,"max_gpu_hours":0.5,"machines":[node],"providers":[],"max_spend":0});
        let plan: Plan = decode(raw.clone()).unwrap();
        assert!(plan.valid());
        assert_eq!(plan.mode, Mode::AutoReview);
        for k in [
            "machines",
            "providers",
            "wall_seconds",
            "max_gpu_hours",
            "max_runs",
            "max_spend",
        ] {
            let mut bad = raw.clone();
            bad.as_object_mut().unwrap().remove(k);
            assert!(decode::<Plan>(bad).is_err());
        }
        assert!(plan.fits(2, 1700, 100));
        assert!(!plan.fits(3, 0, 0));
        assert!(!plan.fits(0, 1799, 2));
        let mut resources = crate::modules::runs::api::default_resources();
        resources.roles[0].node_ids = vec![node];
        let mut args = json!({"config":{"name":"Trial","algorithm_id":"sft","base_model_version_id":mrl_domain::ids::ModelVersionId::new(),"resources":resources,"max_runtime_seconds":50}});
        assert_eq!(charge(&plan, "start_run", &args).unwrap(), 50);
        args["config"]["resources"]["roles"][0]["node_ids"] = json!([NodeId::new()]);
        assert!(charge(&plan, "start_run", &args).is_err());
    }
}
