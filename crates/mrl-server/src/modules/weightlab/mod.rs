//! Offline inspection, immutable model controls and the shared experiment routes.
mod weights;

use crate::app::{AppState, ServerModule, Task};
use crate::db::{Db, Tx};
use crate::error::{ApiError, ErrorCode};
use crate::modules::{
    experimenter,
    jobs::{scope, JobsError, Projects},
    mcp,
    models::{Models, ModelsModule},
    runs::experiments::project_scope,
    tenancy, tools_api,
};
use crate::seams::{PrincipalKind, RequestContext};
use axum::{
    extract::{Path, Query, State},
    routing::{get, post},
    Extension, Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use std::sync::Arc;
use utoipa::OpenApi;
use uuid::Uuid;
pub(crate) use weights::{control, inspect, ready, versions};

pub(crate) type Result<T> = std::result::Result<T, JobsError>;
pub(crate) fn invalid(msg: impl Into<String>) -> JobsError {
    ApiError::new(ErrorCode::FieldValue, msg.into()).into()
}
pub(crate) fn forbidden() -> JobsError {
    ApiError::new(
        ErrorCode::Forbidden,
        "Sign in as the experiment owner to do this.",
    )
    .into()
}
pub(crate) fn decode<T: serde::de::DeserializeOwned>(v: Value) -> Result<T> {
    serde_json::from_value(v).map_err(|e| invalid(format!("Check the request. {e}")))
}

/// The project-scoped Weight Lab.
#[derive(Clone)]
pub struct Lab(pub(crate) Arc<Models>);
impl Lab {
    /// Use the same model registry, project directory and object store as model jobs.
    pub fn new(db: Db, config: &crate::Config) -> Self {
        Self(ModelsModule::new(db, config).models())
    }
}

pub(crate) struct Call {
    pub state: AppState,
    pub lab: Lab,
    pub ctx: RequestContext,
    pub org: Uuid,
    pub project: Uuid,
    pub prj: String,
}
impl Call {
    pub async fn new(
        state: AppState,
        lab: Lab,
        ctx: RequestContext,
        prj: String,
        action: &str,
    ) -> Result<Self> {
        let (org, project) = project_scope(
            &state,
            &ctx,
            &Projects::registered(lab.0.db()),
            &prj,
            action,
        )
        .await?;
        Ok(Self {
            state,
            lab,
            ctx: ctx.with_project(prj.clone()),
            org,
            project,
            prj,
        })
    }
    pub fn db(&self) -> &Db {
        self.lab.0.db()
    }
    pub fn actor(&self) -> &str {
        &self.ctx.principal.id
    }
    pub async fn owner(&self) -> Result<Uuid> {
        tenancy::acting_user(self.db(), &self.ctx.principal)
            .await?
            .map(|u| u.as_uuid())
            .ok_or_else(forbidden)
    }
    pub fn human(&self) -> Result<()> {
        if self.ctx.principal.kind == PrincipalKind::Service {
            return Err(forbidden());
        }
        Ok(())
    }
    pub async fn allow(&self, action: &str) -> Result<()> {
        scope::authorize(
            &self.state,
            &self.ctx,
            action,
            &scope::resource("project", Some(self.prj.clone()), self.org, self.project),
        )
        .await
    }
    pub async fn audit(&self, tx: &mut Tx, action: &str, id: Uuid) -> Result<()> {
        scope::audit(
            tx,
            &self.state,
            &self.ctx,
            (self.org, self.project),
            action,
            id.to_string(),
        )
        .await
    }
}

#[derive(Deserialize, utoipa::IntoParams)]
#[into_params(parameter_in=Query)]
struct WeightQuery {
    version: Option<String>,
}

#[utoipa::path(get,path="/projects/{prj}/weight-lab",operation_id="weight_lab_view",tag="weightlab",
 params(("prj"=String,Path),WeightQuery),responses((status=200,body=Object)))]
async fn view(
    State(state): State<AppState>,
    Extension(lab): Extension<Lab>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    Query(q): Query<WeightQuery>,
) -> Result<Json<Value>> {
    let c = Call::new(state, lab, ctx, prj, "models.read").await?;
    Ok(Json(match q.version {
        Some(v) => inspect(&c, &v).await?,
        None => versions(&c).await?,
    }))
}

#[derive(Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
struct WeightRequest {
    id: String,
    model_version_id: String,
    #[schema(value_type=Option<Object>)]
    control: Option<Value>,
}

#[utoipa::path(post,path="/projects/{prj}/weight-lab",operation_id="weight_lab_start",tag="weightlab",
 params(("prj"=String,Path)),request_body=WeightRequest,responses((status=200,body=Object)))]
async fn start(
    State(state): State<AppState>,
    Extension(lab): Extension<Lab>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    Json(body): Json<WeightRequest>,
) -> Result<Json<Value>> {
    let c = Call::new(state, lab, ctx, prj, "runs.submit").await?;
    c.human()?;
    c.allow("models.read").await?;
    let result = if let Some(op) = body.control {
        control(
            &c,
            scope::parse_id(&body.id, "request")?,
            &body.model_version_id,
            op,
            None,
        )
        .await?
    } else {
        weights::queue_stats(&c, &body.model_version_id).await?
    };
    Ok(Json(result))
}

#[derive(OpenApi)]
#[openapi(paths(view,start,experimenter::list,experimenter::change,tools_api::catalog,tools_api::invoke,mcp::rpc),
 components(schemas(WeightRequest,experimenter::ExperimentCommand,tools_api::ExperimentCall)),
 tags((name="weightlab",description="Weight inspection, controls and experiment sessions.")))]
struct Doc;
impl ServerModule for Lab {
    fn name(&self) -> &'static str {
        "weightlab"
    }
    fn handler_idempotency_paths(&self) -> &'static [&'static str] {
        &[
            "/projects/{prj}/weight-lab",
            "/projects/{prj}/experimenter",
            "/projects/{prj}/tools",
            "/projects/{prj}/mcp/{session}",
        ]
    }
    fn routes(&self) -> Router<AppState> {
        Router::new()
            .route("/projects/{prj}/weight-lab", get(view).post(start))
            .route(
                "/projects/{prj}/experimenter",
                get(experimenter::list).post(experimenter::change),
            )
            .route(
                "/projects/{prj}/tools",
                get(tools_api::catalog).post(tools_api::invoke),
            )
            .route("/projects/{prj}/mcp/{session}", post(mcp::rpc))
            .route_layer(axum::middleware::from_fn(
                crate::modules::jobs::error::render,
            ))
            .layer(Extension(self.clone()))
    }
    fn openapi(&self) -> utoipa::openapi::OpenApi {
        Doc::openapi()
    }
    fn background_tasks_with_state(&self, state: &AppState) -> Vec<Task> {
        let (lab, guard, state) = (self.clone(), self.clone(), state.clone());
        vec![
            Task::new(
                "weightlab",
                crate::config::Role::Background,
                move |cancel| async move {
                    let mut interval = tokio::time::interval(std::time::Duration::from_secs(2));
                    loop {
                        tokio::select! {_=cancel.cancelled()=>return Ok(()),_=interval.tick()=>{}}
                        if let Err(e) = weights::settle(&lab).await {
                            tracing::warn!("Weight Lab output: {e}");
                        }
                    }
                },
            ),
            Task::new(
                "experiment_limits",
                crate::config::Role::Background,
                move |cancel| async move {
                    let mut interval = tokio::time::interval(std::time::Duration::from_secs(2));
                    loop {
                        tokio::select! {_=cancel.cancelled()=>return Ok(()),_=interval.tick()=>{}}
                        if let Err(e) = experimenter::expire(&guard, &state).await {
                            tracing::warn!("Experiment limit: {e}");
                        }
                    }
                },
            ),
        ]
    }
}
