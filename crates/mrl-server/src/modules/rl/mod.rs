//! Run-scoped policy versions and rollout batch summaries.
//!
//! An archive reference names a committed P19 artifact linked as `run produced art`.
//! Its single Parquet file uses `rollouts/{policy_version}/{batch_no}.parquet`.
//! The sink keeps the batch summary when the archive cannot be indexed.
mod api;
/// Stage, publish and guard rollout artifacts.
pub mod archive;
/// Run-wide policy numbering and recovery.
pub mod policy;
mod sink;

use crate::app::{AppState, ServerModule, Task};
use crate::config::{Config, Role};
use crate::db::{Db, LeaderElection};
use crate::modules::artifacts::ArtifactsModule;
use crate::modules::nodes::lanes::LaneRouter;
use crate::modules::nodes::NodesModule;
use axum::{routing::get, Extension, Router};
use std::sync::Arc;
use std::time::Duration;
use utoipa::OpenApi;

/// Registers worker CONTROL consumers and run history endpoints.
pub struct RolloutModule(Db, Option<Arc<archive::Publisher>>);

impl RolloutModule {
    /// Register this database's sink with the process gateway.
    pub fn new(db: Db, config: &Config) -> Self {
        let mut module = Self::with_router(db.clone(), &LaneRouter::global());
        let store = ArtifactsModule::new(db.clone(), config).store();
        let gateway = NodesModule::from_config(db.clone(), config).gateway();
        module.1 = Some(Arc::new(archive::Publisher::new(db, store, &gateway)));
        module
    }

    /// Register on an isolated gateway router for an embedded core.
    pub fn with_router(db: Db, router: &LaneRouter) -> Self {
        router.register(Arc::new(sink::RolloutSink(db.clone())));
        Self(db, None)
    }
}

impl ServerModule for RolloutModule {
    fn name(&self) -> &'static str {
        "rl"
    }

    fn routes(&self) -> Router<AppState> {
        Router::new()
            .route("/runs/{run}/policy-versions", get(api::versions))
            .route("/runs/{run}/rollout-batches", get(api::batches))
            .route_layer(axum::middleware::from_fn(
                crate::modules::jobs::error::render,
            ))
            .layer(Extension(self.0.clone()))
    }

    fn background_tasks_with_seams(&self, seams: &crate::seams::Seams) -> Vec<Task> {
        let Some(publisher) = self.1.clone() else {
            return Vec::new();
        };
        let db = self.0.clone();
        let seams = Arc::new(seams.clone());
        vec![Task::new(
            "rollout.archives",
            Role::Background,
            move |cancel| async move {
                LeaderElection::new(db, "rollout-archives", Duration::from_secs(30))
                .run(cancel, |lead| {
                    let (publisher, seams) = (publisher.clone(), seams.clone());
                    async move {
                        loop {
                            if let Err(error) = publisher.pass(&seams).await {
                                tracing::warn!(error=%error, "could not advance rollout archives");
                            }
                            tokio::select! {
                                () = lead.cancelled() => return Ok(()),
                                () = tokio::time::sleep(Duration::from_secs(2)) => {}
                            }
                        }
                    }
                }).await;
                Ok(())
            },
        )]
    }

    fn openapi(&self) -> utoipa::openapi::OpenApi {
        api::Doc::openapi()
    }
}
