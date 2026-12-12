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
use axum::{http::HeaderMap, Extension, Router};
use mrl_agent::serving::Operation;
use mrl_domain::ids::{NodeId, ProjectId};
use mrl_proto::agent::v1::{command::Kind, LaunchDeployment};
use sha2::{Digest, Sha256};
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

pub(crate) struct Access {
    pub scope: Scope,
    pub who: String,
}

// The shared store owns only the in-flight claim. The durable replay record
// is playground_requests, committed with the command even if this process dies.
struct Preparing {
    state: AppState,
    scope: String,
    key: String,
}

impl Preparing {
    async fn begin(state: &AppState, scope: String, key: String, hash: [u8; 32]) -> Result<Self> {
        use crate::seams::IdempotencyBegin;
        let app = state.clone();
        // Finish acquiring the claim even on disconnect so its guard can release it.
        state
            .tasks()
            .spawn(async move {
                match app.seams.idempotency.begin(&scope, &key, hash).await? {
                    IdempotencyBegin::Started => Ok(Self {
                        state: app,
                        scope,
                        key,
                    }),
                    IdempotencyBegin::InProgress => Err(ApiError::new(
                        ErrorCode::IdempotencyInProgress,
                        "This request is still running. Try again shortly.",
                    )
                    .retry_after(1)
                    .into()),
                    IdempotencyBegin::Mismatch => Err(ApiError::new(
                        ErrorCode::IdempotencyMismatch,
                        "Use a new Idempotency-Key for a different request.",
                    )
                    .into()),
                    IdempotencyBegin::Replay(_) => Err(unavailable(())),
                }
            })
            .await
            .map_err(unavailable)?
    }
}

impl Drop for Preparing {
    fn drop(&mut self) {
        let store = self.state.seams.idempotency.clone();
        let scope = std::mem::take(&mut self.scope);
        let key = std::mem::take(&mut self.key);
        self.state.tasks().spawn(async move {
            if let Err(e) = store.release(&scope, &key).await {
                tracing::error!(error = %e, "could not release Playground claim");
            }
        });
    }
}

pub(crate) struct Retry(Option<(String, [u8; 32])>);
impl Retry {
    pub fn new(headers: &HeaderMap, route: &str, body: &impl serde::Serialize) -> Result<Self> {
        // The shared HTTP layer validates keys before dispatch to handler-owned routes.
        let key = headers
            .get(crate::http::idempotency::IDEMPOTENCY_KEY)
            .and_then(|h| h.to_str().ok());
        let Some(key) = key else {
            return Ok(Self(None));
        };
        let bytes = serde_json::to_vec(&(route, body)).map_err(unavailable)?;
        Ok(Self(Some((key.to_owned(), Sha256::digest(bytes).into()))))
    }

    async fn prepare(&self, state: &AppState, access: &Access) -> Result<Option<Preparing>> {
        let Some((key, hash)) = &self.0 else {
            return Ok(None);
        };
        let (org, project) = access.scope;
        let scope = format!("playground:key:{org}:{project}:{}", access.who);
        Preparing::begin(state, scope, key.clone(), *hash)
            .await
            .map(Some)
    }

    async fn receipt(
        &self,
        db: impl sqlx::PgExecutor<'_>,
        access: &Access,
    ) -> Result<Option<Uuid>> {
        let Some((key, hash)) = &self.0 else {
            return Ok(None);
        };
        let (org, project) = access.scope;
        let row: Option<(Vec<u8>, Uuid)> = sqlx::query_as(
            "SELECT request_sha256,result_id FROM playground_requests
             WHERE org_id=$1 AND project_id=$2 AND owner_id=$3 AND key=$4",
        )
        .bind(org)
        .bind(project)
        .bind(&access.who)
        .bind(key)
        .fetch_optional(db)
        .await?;
        let Some((digest, result)) = row else {
            return Ok(None);
        };
        if digest != *hash {
            return Err(ApiError::new(
                ErrorCode::IdempotencyMismatch,
                "Use a new Idempotency-Key for a different request.",
            )
            .into());
        }
        Ok(Some(result))
    }

    async fn claim(&self, tx: &mut Tx, access: &Access, id: Uuid) -> Result<Option<Uuid>> {
        let Some((key, hash)) = &self.0 else {
            return Ok(None);
        };
        let (org, project) = access.scope;
        loop {
            if let Some(existing) = self.receipt(&mut **tx, access).await? {
                return Ok(Some(existing));
            }
            let inserted = sqlx::query(
                "INSERT INTO playground_requests(org_id,project_id,owner_id,key,request_sha256,result_id)
                 VALUES($1,$2,$3,$4,$5,$6) ON CONFLICT DO NOTHING",
            )
            .bind(org).bind(project).bind(&access.who).bind(key).bind(hash.as_slice()).bind(id)
            .execute(&mut **tx).await?;
            if inserted.rows_affected() == 1 {
                return Ok(None);
            }
            // A concurrent claim won. Read its result or retry if it has already failed.
        }
    }
}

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
    pub version: i32,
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
    pub fn owner(&self, access: &Access) -> Result<()> {
        if self.owner_id == access.who {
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
    ) -> Result<Access> {
        let scope = project_scope(state, ctx, &self.projects, project, "playground.use").await?;
        let user = crate::modules::tenancy::acting_user(&self.db, &ctx.principal)
            .await?
            .ok_or_else(|| JobsError::not_found("user"))?;
        Ok(Access {
            scope,
            who: user.to_string(),
        })
    }

    pub async fn locked(&self, tx: &mut Tx, access: &Access, id: Uuid) -> Result<Session> {
        let (org, prj) = access.scope;
        sqlx::query_as::<_, Session>(
            "SELECT * FROM playground_sessions WHERE id=$1 AND org_id=$2 AND project_id=$3 FOR
             UPDATE",
        )
        .bind(id)
        .bind(org)
        .bind(prj)
        .fetch_optional(&mut **tx)
        .await?
        .filter(|s| s.allows(&access.who))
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
