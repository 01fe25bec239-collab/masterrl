//! Run-scoped policy versions and rollout batch summaries.
//!
//! An archive reference names a committed P19 artifact linked as `run produced art`.
//! Its single Parquet file uses `rollouts/{policy_version}/{batch_no}.parquet`.
//! The sink keeps the batch summary when the archive cannot be indexed.
mod api;
/// Run-wide policy numbering and recovery.
pub mod policy;
mod sink;

use crate::app::{AppState, ServerModule};
use crate::db::Db;
use crate::modules::nodes::lanes::LaneRouter;
use axum::{routing::get, Extension, Router};
use std::sync::Arc;
use utoipa::OpenApi;

/// Registers worker CONTROL consumers and run history endpoints.
pub struct RolloutModule(Db);

impl RolloutModule {
    /// Register this database's sink with the process gateway.
    pub fn new(db: Db) -> Self {
        Self::with_router(db, &LaneRouter::global())
    }

    /// Register on an isolated gateway router for an embedded core.
    pub fn with_router(db: Db, router: &LaneRouter) -> Self {
        router.register(Arc::new(sink::RolloutSink(db.clone())));
        Self(db)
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

    fn openapi(&self) -> utoipa::openapi::OpenApi {
        api::Doc::openapi()
    }
}
