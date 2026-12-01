//! Promotion gates and approvals (P32, S13-T10): a model version goes EXPERIMENTAL →
//! CANDIDATE → APPROVED only through the project's policy ([`policy`]).
//!
//! - `PUT /projects/{prj}/promotion-policy` sets the gates: suite, task, metric, a threshold
//!   and/or a CI-based comparison with the baseline, and how many approvals are needed.
//! - `POST /model-versions/{mv}:request-promotion` (an arm of the models router) checks every
//!   gate against the version's latest READY evaluations ([`gates`]). All met, with at least
//!   one gate independent of any reward the model was trained on → REQUESTED and the version
//!   becomes CANDIDATE; otherwise BLOCKED with each gate's reason, nothing moves.
//! - `POST /promotions/{prm}:approve` re-checks the gates and records the approval; with
//!   enough approvals the version becomes APPROVED. In Team mode the requester can't approve
//!   their own request (MRL-PERM-321). `:reject` closes it.
//! - Every request, decision and policy change is audited in its transaction, and each
//!   decision counts one reuse on the suites and benchmarks whose results it used.
//!
//! Register with `Box::new(crate::modules::promotion::PromotionModule::new(db.clone(), config)),`.

pub mod api;
pub mod gates;
pub mod policy;

use crate::app::{AppState, ServerModule};
use crate::db::Db;
use axum::Router;
use serde::{Deserialize, Serialize};

/// `[promotion]` settings.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct PromotionConfig {
    /// Let the requester approve their own promotion in Team mode too (default false; Solo
    /// installs have one person and always allow it).
    pub team_self_approval: bool,
}

/// The `promotion` module.
pub struct PromotionModule {
    db: Db,
    config: PromotionConfig,
}

impl PromotionModule {
    /// The module for this build.
    pub fn new(db: Db, config: &crate::Config) -> Self {
        Self {
            db,
            config: config.promotion.clone(),
        }
    }
}

impl ServerModule for PromotionModule {
    fn name(&self) -> &'static str {
        "promotion"
    }

    fn routes(&self) -> Router<AppState> {
        api::routes(self.db.clone(), self.config.clone())
    }

    fn openapi(&self) -> utoipa::openapi::OpenApi {
        api::openapi()
    }
}
