//! Tool API v1. The built-in agent and external clients share this dispatcher.
use crate::app::{AppState, ServerModule};
use crate::modules::{
    engines::CapabilityValidator,
    evals, experimenter,
    jobs::{scope, Chains, JobsError, Projects, ResolveError, SubmissionResolver, SubmitScope},
    preflight, promotion, runs, submission,
    weightlab::{self, decode, invalid, Call, Lab, Result},
};
use crate::seams::RequestContext;
use axum::{
    body::{to_bytes, Body},
    extract::{Path, State},
    http::Request,
    response::Response,
    Extension, Json,
};
use mrl_domain::ids::{DatasetVersionId, ModelVersionId, NodeId, RunId};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::{Arc, LazyLock};
use tower::ServiceExt;
use uuid::Uuid;

// P09's canonical v1 catalog is also the schema used to check arguments below.
pub(crate) static CATALOG: LazyLock<Value> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../../../../tests/contracts/examples/tool-api/v1/valid-experimenter-tools.json"
    ))
    .unwrap_or_default()
});

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExperimentCall {
    pub session: String,
    pub id: String,
    pub name: String,
    #[schema(value_type=Object)]
    pub arguments: Value,
}

#[utoipa::path(get,path="/projects/{prj}/tools",operation_id="experiment_tools",tag="weightlab",params(("prj"=String,Path)),responses((status=200,body=Object)))]
pub(crate) async fn catalog(
    State(state): State<AppState>,
    Extension(lab): Extension<Lab>,
    ctx: RequestContext,
    Path(prj): Path<String>,
) -> Result<Json<Value>> {
    Call::new(state, lab, ctx, prj, "runs.read").await?;
    Ok(Json(CATALOG.clone()))
}

#[utoipa::path(post,path="/projects/{prj}/tools",operation_id="experiment_invoke",tag="weightlab",params(("prj"=String,Path)),request_body=ExperimentCall,responses((status=200,body=Object)))]
pub(crate) async fn invoke(
    State(state): State<AppState>,
    Extension(lab): Extension<Lab>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    Json(body): Json<ExperimentCall>,
) -> Result<Json<Value>> {
    let c = Call::new(state, lab, ctx, prj, "runs.read").await?;
    Ok(Json(dispatch(&c, body).await?))
}

pub(crate) fn validate(name: &str, args: &Value) -> Result<&'static str> {
    let malformed = || invalid("Check the tool name and its required arguments.");
    let tool = CATALOG["tools"]
        .as_array()
        .and_then(|t| t.iter().find(|t| t["name"] == name))
        .ok_or_else(malformed)?;
    let schema = &tool["input_schema"];
    scope::no_nul(args)?;
    if args.to_string().len() > 65536
        || schema["required"]
            .as_array()
            .ok_or_else(malformed)?
            .iter()
            .any(|v| v.as_str().is_none_or(|k| args.get(k).is_none()))
    {
        return Err(malformed());
    }
    for (k, v) in args.as_object().ok_or_else(malformed)? {
        let good = match schema["properties"][k]["type"].as_str() {
            Some("object") => v.is_object(),
            Some("string") => v.is_string(),
            Some("array") => v.as_array().is_some_and(|a| a.iter().all(Value::is_string)),
            _ => false,
        };
        if !good {
            return Err(malformed());
        }
    }
    tool["risk"].as_str().ok_or_else(malformed)
}

pub(crate) async fn dispatch(c: &Call, body: ExperimentCall) -> Result<Value> {
    let risk = validate(&body.name, &body.arguments)?;
    let session = scope::parse_id(&body.session, "session")?;
    let id = scope::parse_id(&body.id, "call")?;
    experimenter::call(c, session, id, &body.name, body.arguments, risk).await
}

pub(crate) fn action(name: &str) -> &'static str {
    match name {
        "list_models" | "inspect_weights" => "models.read",
        "apply_weight_control" => "models.import",
        "list_datasets" => "datasets.read",
        "get_machine_status" => "compute.read",
        "get_eval_results" => "evaluations.read",
        "promote_model" => "promotions.request",
        "start_eval" => "evaluations.run",
        "list_runs" | "get_run" => "runs.read",
        "get_metrics" => "metrics_logs.read",
        _ => "runs.submit",
    }
}

pub(crate) async fn read(c: &Call, name: &str, args: &Value) -> Result<Value> {
    let db = c.db();
    let run = || scope::parse_id::<RunId>(args["run_id"].as_str().unwrap_or_default(), "run");
    match name {
        "list_models" => weightlab::versions(c).await,
        "inspect_weights" => {
            weightlab::inspect(c, args["model_version_id"].as_str().unwrap_or_default()).await
        }
        "list_datasets" => {
            let rows:Vec<(Uuid,String,i32)>=sqlx::query_as("SELECT v.id,d.name,v.seq FROM dataset_versions v JOIN datasets d ON d.id=v.dataset_id
                WHERE d.org_id=$1 AND d.project_id=$2 AND v.org_id=$1 AND d.deleted_at IS NULL AND v.state='READY' AND NOT d.eval_set ORDER BY v.id DESC LIMIT 500")
                .bind(c.org).bind(c.project).fetch_all(db.pool()).await?;
            Ok(
                json!({"datasets":rows.into_iter().map(|(id,name,seq)|json!({"id":DatasetVersionId::from_uuid(id),"name":name,"seq":seq})).collect::<Vec<_>>()}),
            )
        }
        "get_machine_status" => {
            let nodes = preflight::inventory(db, c.org, None).await?;
            let queued: i64 = sqlx::query_scalar(
                "SELECT count(*) FROM jobs WHERE org_id=$1 AND project_id=$2 AND state='QUEUED'",
            )
            .bind(c.org)
            .bind(c.project)
            .fetch_one(db.pool())
            .await?;
            Ok(
                json!({"queued":queued,"machines":nodes.into_iter().map(|(m,_)|json!({"id":NodeId::from_uuid(m.node_id),"name":m.hostname,"gpus":m.gpus})).collect::<Vec<_>>()}),
            )
        }
        "list_runs" => {
            if args["project_id"] != c.prj {
                return Err(JobsError::not_found("project"));
            }
            let rows:Vec<(Uuid,String,String)>=sqlx::query_as("SELECT id,name,status_summary FROM runs WHERE org_id=$1 AND project_id=$2 ORDER BY id DESC LIMIT 100")
                .bind(c.org).bind(c.project).fetch_all(db.pool()).await?;
            Ok(
                json!({"runs":rows.into_iter().map(|(id,name,status)|json!({"id":RunId::from_uuid(id),"name":name,"status":status})).collect::<Vec<_>>()}),
            )
        }
        "get_run" | "get_metrics" | "get_eval_results" => {
            let id = run()?.as_uuid();
            let (status,model,config,parent):(String,Uuid,Value,Option<Uuid>)=sqlx::query_as("SELECT r.status_summary,r.base_model_version_id,f.resolved,r.parent_run_id
              FROM runs r JOIN run_configs f ON f.run_id=r.id WHERE r.org_id=$1 AND r.project_id=$2 AND r.id=$3")
                .bind(c.org).bind(c.project).bind(id).fetch_optional(db.pool()).await?.ok_or_else(||JobsError::not_found("run"))?;
            if name == "get_run" {
                return Ok(
                    json!({"status":status,"model":ModelVersionId::from_uuid(model),"config":config,"parent":parent.map(RunId::from_uuid)}),
                );
            }
            let rows: Vec<Value> = if name == "get_metrics" {
                let names: Option<Vec<String>> = decode(args["names"].clone())?;
                let mut final_values =
                    crate::modules::telemetry::history::final_values(db, id).await?;
                if let Some(selected) = &names {
                    final_values.retain(|k, _| selected.contains(k));
                }
                let history: Vec<Value>=sqlx::query_scalar("SELECT jsonb_build_object('name',s.name,'step',p.step,'value',p.value,'split',s.split,'rank',s.rank,'attempt',p.attempt_no)
                    FROM metric_series s JOIN metric_points p ON p.series_id=s.id
                    WHERE s.run_id=$1 AND s.org_id=$2 AND ($3::text[] IS NULL OR s.name=ANY($3))
                    ORDER BY p.step DESC,p.attempt_no DESC,p.ts DESC,p.batch_id DESC LIMIT 1000").bind(id).bind(c.org).bind(names).fetch_all(db.pool()).await?;
                return Ok(json!({"status":status,"results":history,"final":final_values}));
            } else {
                sqlx::query_scalar("SELECT jsonb_build_object('metric',r.metric,'task',r.task,'value',r.value,'lo',r.ci_lo,'hi',r.ci_hi,'n',r.n)
                    FROM evaluations e JOIN evaluation_results r ON r.evaluation_id=e.id WHERE e.run_id=$1 AND e.org_id=$2 AND e.state='READY'")
                    .bind(id).bind(c.org).fetch_all(db.pool()).await?
            };
            Ok(json!({"status":status,"results":rows}))
        }
        _ => Err(invalid("Choose a read tool.")),
    }
}

pub(super) fn problem(
    code: &Value,
    status: axum::http::StatusCode,
    detail: &Value,
    errors: &Value,
) -> JobsError {
    use crate::error::{ApiError, ErrorCode, FieldError};
    let detail = detail
        .as_str()
        .unwrap_or("The project rejected this action.");
    if let Some(api) = ErrorCode::ALL
        .iter()
        .find(|c| code == c.as_str() && status == c.status())
    {
        let mut err = ApiError::new(*api, detail);
        if let Some(fields) = errors.as_array() {
            err.errors = fields
                .iter()
                .filter_map(|f| {
                    Some(FieldError {
                        path: f["path"].as_str()?.into(),
                        code: f["code"].as_str()?.into(),
                        message: f["message"].as_str()?.into(),
                        hint: f["hint"].as_str()?.into(),
                    })
                })
                .collect();
        }
        return err.into();
    }
    match code.as_str().and_then(|s| s.parse().ok()) {
        Some(code) => JobsError::domain(code, status, detail),
        None => crate::error::ApiError::new(crate::error::ErrorCode::Internal, detail).into(),
    }
}

async fn response(res: Response) -> Result<Value> {
    if let Some(e) = res.extensions().get::<Arc<crate::error::ApiError>>() {
        return Err(JobsError::Api(e.as_ref().clone()));
    }
    let status = res.status();
    let bytes = to_bytes(res.into_body(), 2 * 1024 * 1024)
        .await
        .map_err(|_| invalid("The tool response was too large."))?;
    let v: Value =
        serde_json::from_slice(&bytes).map_err(|_| invalid("The tool did not return a result."))?;
    if !status.is_success() {
        return Err(problem(&v["code"], status, &v["detail"], &v["errors"]));
    }
    Ok(v)
}

// P32 writes the note in the transaction that records the gate decision.
// If P32 reused an unrelated open request, an interrupted call with no matching
// note must be checked by a human. Retrying it could reopen a rejected request.
async fn promote(c: &Call, ticket: Uuid, model: &str) -> Result<Value> {
    let db = c.db();
    let version = weightlab::ready(c, model).await?;
    let note = format!("Weight Lab request {ticket}");
    let mut tx = db.begin().await?;
    let first=sqlx::query("UPDATE experiment_journal SET promotion_dispatched=true WHERE ticket=$1 AND NOT promotion_dispatched")
        .bind(ticket).execute(&mut *tx).await?.rows_affected()==1;
    if first {
        c.audit(&mut tx, "experiment.promotion", ticket).await?;
        tx.commit().await?;
        return response(
            promotion::api::request(&c.state, db, &c.ctx, model, Some(json!({"note":note})))
                .await?,
        )
        .await;
    }
    tx.commit().await?;
    let id:Uuid=sqlx::query_scalar("SELECT id FROM promotions WHERE org_id=$1 AND project_id=$2 AND model_version_id=$3 AND requested_by=$4 AND note=$5 ORDER BY requested_at LIMIT 1")
        .bind(c.org).bind(c.project).bind(version.id).bind(c.actor()).bind(note).fetch_optional(db.pool()).await?
        .ok_or_else(|| JobsError::illegal("Check the project promotion history before making a new request."))?;
    let prm = evals::ids::text(evals::ids::PROMOTION, id);
    let req = Request::get(format!("/promotions/{prm}"))
        .extension(c.ctx.clone())
        .body(Body::empty())
        .map_err(|_| invalid("Check the promotion id."))?;
    let res = promotion::PromotionModule::new(db.clone(), &c.state.config)
        .routes()
        .with_state(c.state.clone())
        .oneshot(req)
        .await
        .unwrap_or_else(|never| match never {});
    response(res).await
}

// P32 builds the EVAL submission itself. Carry only the session's approved
// node set through that request, without accepting an override from a client.
tokio::task_local! { static EVAL_MACHINES: Vec<NodeId>; }

/// Pin Experimenter evaluations before validation and scheduling.
pub struct EvalMachines;
#[async_trait::async_trait]
impl SubmissionResolver for EvalMachines {
    fn name(&self) -> &'static str {
        "experiment_machines"
    }
    async fn resolve(
        &self,
        scope: &mut SubmitScope,
        _: &Value,
        resolved: Value,
    ) -> std::result::Result<Value, ResolveError> {
        if scope.kind == "EVAL" {
            if let Ok(nodes) = EVAL_MACHINES.try_with(Clone::clone) {
                for role in &mut scope.resources.roles {
                    role.node_ids.clone_from(&nodes);
                }
            }
        }
        Ok(resolved)
    }
}

pub(crate) async fn execute(
    c: &Call,
    ticket: Uuid,
    name: &str,
    args: &Value,
    machines: &[NodeId],
) -> Result<Value> {
    let db = c.db();
    let model = args["model_version_id"].as_str().unwrap_or_default();
    let key = format!("experiment-{ticket}");
    match name {
        "propose_experiment" => Ok(json!({"plan":args["plan"]})),
        "validate_run" => {
            let sub = decode(args["config"].clone())?;
            let ctx = submission::Ctx {
                db: db.clone(),
                chains: Chains::registered(db, &c.state.config),
                projects: Projects::registered(db),
                capability: Arc::new(CapabilityValidator::new(db.clone())),
                config: c.state.config.submission,
            };
            let mut nodes: Vec<_> = preflight::inventory(db, c.org, None)
                .await?
                .into_iter()
                .map(|(m, _)| m)
                .collect();
            nodes.retain(|m| machines.contains(&NodeId::from_uuid(m.node_id)));
            let result = submission::api::check_for_ranking(
                &c.state,
                &ctx,
                &c.ctx,
                (c.org, c.project),
                &sub,
                &nodes,
            )
            .await?;
            Ok(json!(result))
        }
        "apply_weight_control" => {
            weightlab::control(
                c,
                ticket,
                model,
                args["control"].clone(),
                machines.first().map(|n| n.as_uuid()),
            )
            .await
        }
        "promote_model" => promote(c, ticket, model).await,
        "start_run" | "start_eval" => {
            let (router, path, body) = if name == "start_run" {
                (
                    runs::RunsModule::new(db.clone(), &c.state.config).routes(),
                    "runs",
                    args["config"].clone(),
                )
            } else {
                weightlab::ready(c, model).await?;
                (
                    evals::EvalsModule::new(db.clone(), &c.state.config).routes(),
                    "evaluations",
                    json!({"suite_version_id":args["benchmark"],"model_version_id":model,"use_gpu":false}),
                )
            };
            // Fixed internal routes preserve every existing validation, permission,
            // audit and submission replay rule. No user supplied path or headers.
            let req = Request::post(format!("/projects/{}/{path}", c.prj))
                .extension(c.ctx.clone())
                .header("content-type", "application/json")
                .header("idempotency-key", key)
                .body(Body::from(body.to_string()))
                .map_err(|_| invalid("Check the project id."))?;
            let submit = router.with_state(c.state.clone()).oneshot(req);
            let res = if name == "start_eval" {
                EVAL_MACHINES.scope(machines.to_vec(), submit).await
            } else {
                submit.await
            }
            .unwrap_or_else(|never| match never {});
            response(res).await
        }
        _ => Err(invalid("This tool cannot make changes.")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn contract() {
        assert_eq!(CATALOG["schema_version"], "tool-api/v1");
        assert_eq!(CATALOG["tools"].as_array().unwrap().len(), 14);
        assert_eq!(validate("list_models", &json!({})).unwrap(), "read_only");
        for (name, v) in [
            ("shell", json!({})),
            ("get_run", json!({})),
            ("start_run", json!({"config":1})),
            ("get_metrics", json!({"run_id":"r","names":[1]})),
            (
                "promote_model",
                json!({"model_version_id":"v","approved":true}),
            ),
        ] {
            assert!(validate(name, &v).is_err());
        }
    }
}
