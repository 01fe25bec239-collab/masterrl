//! Feedback (P39, 15b S13-T02…T07): people and AI judges label model answers, and the labels
//! become versioned datasets.
//!
//! - **Tasks** ([`spec`]): thumbs, rating (a 1–N scale), pairwise (which of two answers is
//!   better) or correction (a written fix). Each has versioned guidelines, an overlap (how
//!   many people label each item), a share of gold items with known answers, an assignment
//!   time limit and, optionally, no review of one's own answers.
//! - **Assignment** ([`assign`]): `next-item` hands a person an item they haven't labelled
//!   while it still needs labels. Pairwise sides are shuffled on the server; a person sees
//!   only "left" and "right".
//! - **Records** are append-only (a database trigger refuses changes); an edit is a new
//!   record naming the one it replaces. Submissions are idempotent per person and key.
//! - **Quality** ([`quality`]): gold accuracy per person, Cohen's κ and Krippendorff's α,
//!   disputed items and unusually fast labellers. Annotator names are shown only to project maintainers.
//! - **Export** ([`export`]): the only path from feedback to training. It writes a new
//!   dataset version (P27 checks it like an upload) with pseudonymous annotators, and records
//!   its filters and provenance. Records added later never change an exported version.
//! - **AI labels** ([`label`], [`judge`]): any registered provider (P39 providers) labels the
//!   pairs, subject to its terms notice. The judge sees the answers as delimited data, both
//!   orders are asked, and inconsistent or unreadable answers are dropped. AI labels are
//!   tagged `ai_pref` and never mixed silently with people's labels.
//!
//! Register with `Box::new(crate::modules::feedback::FeedbackModule::new(db.clone(), config)),`.

pub mod api;
pub mod assign;
pub mod export;
pub mod generate;
pub mod judge;
pub mod label;
pub mod quality;
mod replay;
pub mod spec;

use crate::app::{AppState, ServerModule, Task};
use crate::config::Mode;
use crate::db::Db;
use crate::modules::artifacts::ArtifactStore;
use axum::Router;
use mrl_domain::ids::{decode_base32, encode_base32};
use std::sync::Arc;
use uuid::Uuid;

/// Id prefix of feedback items (`fbi_…`).
pub const ITEM_PREFIX: &str = "fbi";

/// `fbi_…` for `id`.
pub fn item_id_text(id: Uuid) -> String {
    format!("{ITEM_PREFIX}_{}", encode_base32(id.into_bytes()))
}

/// The UUID of a `fbi_…` id.
pub fn parse_item_id(text: &str) -> Option<Uuid> {
    let rest = text.strip_prefix(ITEM_PREFIX)?.strip_prefix('_')?;
    decode_base32(rest).ok().map(Uuid::from_bytes)
}

/// What the routes and background passes share.
#[derive(Clone)]
pub struct Feedback {
    /// The database.
    pub db: Db,
    /// Solo or Team.
    pub mode: Mode,
    /// Object storage (exports, labelling inputs and outputs).
    pub store: Arc<ArtifactStore>,
    /// The providers' shared parts (custom commands run with these).
    pub providers: crate::modules::providers::Providers,
}

/// The module.
pub struct FeedbackModule {
    svc: Feedback,
}

impl FeedbackModule {
    /// The module for this build, with its own handle on object storage.
    pub fn new(db: Db, config: &crate::Config) -> Self {
        let store = crate::modules::artifacts::ArtifactsModule::new(db.clone(), config).store();
        let providers =
            crate::modules::providers::ProvidersModule::new(db.clone(), config).shared();
        Self::with_parts(db, config.server.mode, store, providers)
    }

    /// The module with explicit parts (tests and embedders).
    pub fn with_parts(
        db: Db,
        mode: Mode,
        store: Arc<ArtifactStore>,
        providers: crate::modules::providers::Providers,
    ) -> Self {
        label::register_store(&db, store.clone());
        Self {
            svc: Feedback {
                db,
                mode,
                store,
                providers,
            },
        }
    }
}

impl ServerModule for FeedbackModule {
    fn name(&self) -> &'static str {
        "feedback"
    }

    fn routes(&self) -> Router<AppState> {
        api::routes(self.svc.clone())
    }

    fn openapi(&self) -> utoipa::openapi::OpenApi {
        api::openapi()
    }

    fn handler_idempotency_paths(&self) -> &'static [&'static str] {
        &[
            "/projects/{prj}/feedback/tasks",
            "/feedback/tasks/{ft}/items",
            "/feedback/tasks/{ft}/guidelines",
            "/feedback/tasks/{ft}/next-item",
            "/feedback/items/{fi}/records",
            "/feedback/items/{fi}:resolve",
            "/feedback/tasks/{ft}:label",
            "/feedback/tasks/{ft}:export",
        ]
    }

    fn background_tasks_with_seams(&self, seams: &crate::seams::Seams) -> Vec<Task> {
        vec![label::resume_pass(self.svc.clone(), seams.secrets.clone())]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn item_ids_round_trip() {
        let id = Uuid::now_v7();
        let text = item_id_text(id);
        assert!(text.starts_with("fbi_"));
        assert_eq!(parse_item_id(&text), Some(id));
        assert_eq!(parse_item_id("fbt_x"), None);
    }
}
