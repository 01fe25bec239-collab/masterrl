//! Leased local serving. Inference uses the existing mutual-TLS machine link.
//! Only the core binds a client listener, always on IPv4 loopback.
#[path = "engines.registry.rs"]
pub(crate) mod engines;
mod lifecycle;
mod openai;
mod source;

use crate::modules::{
    artifacts::{ArtifactStore, ArtifactsModule},
    checkpoints::service::{CheckpointService, Secrets},
    jobs::{scope, JobsError, Projects},
    nodes::{
        commands::{CommandKind, CommandSender, NewCommand},
        lanes::LaneRouter,
        NodesModule,
    },
    playground,
    runs::experiments::project_scope,
};
use crate::{
    ApiError, AppState, Config, Db, ErrorCode, RequestContext, Role, ServerModule, Task, Tx,
};
use axum::{Extension, Router};
use mrl_agent::serving::Operation;
use mrl_domain::ids::{NodeId, ProjectId};
use mrl_proto::agent::v1::{command::Kind, LaunchDeployment};
use std::{
    sync::{atomic::AtomicU16, Arc},
    time::Duration,
};
use uuid::Uuid;

pub(crate) type Result<T> = std::result::Result<T, JobsError>;

pub(crate) fn invalid(detail: &str) -> JobsError {
    ApiError::new(ErrorCode::FieldValue, detail).into()
}
fn unavailable<E>(_: E) -> JobsError {
    ApiError::new(
        ErrorCode::Unavailable,
        "The model service is unavailable. Check the machine and try again.",
    )
    .into()
}

#[derive(Clone)]
pub(crate) struct Core {
    pub db: Db,
    projects: Projects,
    commands: CommandSender,
    store: Arc<ArtifactStore>,
    checkpoints: Arc<CheckpointService>,
    pub port: Arc<AtomicU16>,
}

pub(crate) type Scope = (Uuid, Uuid);

#[derive(sqlx::FromRow)]
pub(crate) struct Session {
    pub id: Uuid,
    pub org_id: Uuid,
    pub project_id: Uuid,
    pub owner_id: String,
    pub subject: String,
    pub engine: String,
    pub node_id: Uuid,
    pub reservation_id: Uuid,
    pub state: String,
    pub idle_minutes: i32,
    pub warning: bool,
    pub members: Vec<String>,
    lease_until: time::OffsetDateTime,
    last_seq: i64,
    training_template: Option<String>,
}

impl Session {
    pub fn scope(&self) -> Scope {
        (self.org_id, self.project_id)
    }
    pub fn allows(&self, who: &str) -> bool {
        self.owner_id == who || self.members.iter().any(|m| m == who)
    }
    pub fn owner(&self, ctx: &RequestContext) -> Result<()> {
        if self.owner_id == ctx.principal.id {
            Ok(())
        } else {
            Err(JobsError::not_found("session"))
        }
    }
}

impl Core {
    pub async fn scope(
        &self,
        state: &AppState,
        ctx: &RequestContext,
        project: &str,
    ) -> Result<Scope> {
        project_scope(state, ctx, &self.projects, project, "playground.use").await
    }

    pub async fn locked(
        &self,
        tx: &mut Tx,
        (org, prj): Scope,
        ctx: &RequestContext,
        id: Uuid,
    ) -> Result<Session> {
        sqlx::query_as::<_, Session>(
            "SELECT * FROM playground_sessions WHERE id=$1 AND org_id=$2 AND project_id=$3 FOR
             UPDATE",
        )
        .bind(id)
        .bind(org)
        .bind(prj)
        .fetch_optional(&mut **tx)
        .await?
        .filter(|s| s.allows(&ctx.principal.id))
        .ok_or_else(|| JobsError::not_found("session"))
    }

    async fn send(
        &self,
        tx: &mut Tx,
        id: Uuid,
        node: Uuid,
        model: &str,
        op: Operation,
    ) -> Result<Uuid> {
        let mut launch = LaunchDeployment {
            deployment_id: id.simple().to_string(),
            model_version_id: model.into(),
            config_json: serde_json::to_string(&op).map_err(unavailable)?,
            ..Default::default()
        };
        if let Operation::Start { role, .. } = op {
            launch.environment_digest = role.runtime_ref;
            launch.gpu_indices = role.gpus;
        }
        let cmd = NewCommand::new(Kind::LaunchDeployment(launch)).deadline(Duration::from_secs(30));
        Ok(self
            .commands
            .send_in(tx, NodeId::from_uuid(node), cmd)
            .await
            .map_err(unavailable)?
            .id)
    }
}

/// Management routes and a dedicated loopback listener for standard OpenAI clients.
pub struct ServingModule(Core);
impl ServingModule {
    /// Build the command sender and the verifier over this server's storage.
    pub fn new(db: Db, config: &Config) -> Self {
        let gateway = NodesModule::from_config(db.clone(), config).gateway();
        let store = ArtifactsModule::new(db.clone(), config).store();
        let checkpoints = CheckpointService::new(
            db.clone(),
            store.clone(),
            Secrets::keychain(config),
            &gateway,
            config.checkpoints.clone(),
        );
        let commands = CommandSender::new(
            &gateway,
            &[CommandKind::LaunchDeployment, CommandKind::StopDeployment],
        );
        Self(Core {
            projects: Projects::registered(&db),
            db,
            commands,
            store,
            checkpoints: Arc::new(checkpoints),
            port: Default::default(),
        })
    }
}
impl ServerModule for ServingModule {
    fn name(&self) -> &'static str {
        "playground"
    }
    fn routes(&self) -> Router<AppState> {
        playground::routes()
            .route_layer(axum::middleware::from_fn(
                crate::modules::jobs::error::render,
            ))
            .layer(Extension(self.0.clone()))
    }
    fn openapi(&self) -> utoipa::openapi::OpenApi {
        playground::document()
    }
    fn handler_idempotency_paths(&self) -> &'static [&'static str] {
        &[
            "/projects/{prj}/playground/sessions",
            "/projects/{prj}/playground/sessions/{id}/token",
            "/projects/{prj}/playground/chat",
        ]
    }
    fn background_tasks_with_state(&self, state: &AppState) -> Vec<Task> {
        LaneRouter::global().register(Arc::new(lifecycle::Reports(self.0.clone(), state.clone())));
        let (core, app) = (self.0.clone(), state.clone());
        let (listener, api) = (core.clone(), app.clone());
        vec![
            Task::new("playground", Role::Background, move |cancel| {
                Box::pin(async move {
                    let mut tick = tokio::time::interval(Duration::from_secs(2));
                    loop {
                        tokio::select! {
                            ()=cancel.cancelled()=>return Ok(()),
                            _=tick.tick()=>if let Err(e)=core.tick(&app).await {tracing::warn!("serving: {e}");}
                        }
                    }
                })
            }),
            Task::new("playground-api", Role::Api, move |cancel| {
                Box::pin(openai::listen(listener, api, cancel))
            }),
        ]
    }
}
