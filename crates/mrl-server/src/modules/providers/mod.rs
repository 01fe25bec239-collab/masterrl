//! Bring-your-own AI providers (P39, Doc 26 Part A): a registry of the AI services a project
//! may call, the terms notices that must be accepted before their answers become training
//! signal, and a connection test with plain diagnostics.
//!
//! - Kinds ([`spec::KINDS`]): OpenAI-compatible APIs, Anthropic, Gemini, local model servers
//!   (Ollama, LM Studio, vLLM, llama.cpp, MLX), MasterRL model versions served on a connected
//!   machine, and a custom command (a program that reads the prompt on standard input and
//!   prints the answer).
//! - Keys are never stored here: a provider names a secret (P19, value in the keychain) that
//!   allows the [`spec::KEY_USE`] use. Responses never carry a key.
//! - Limits per provider: requests per minute, requests at once, a timeout, caching of
//!   identical calls and, where the provider reports token usage, a spending cap per job.
//! - Calls go from this computer (the core, or the job on a connected machine) straight to
//!   the provider; nothing passes through a MasterRL service.
//! - Notices ([`notices`]): a closed (not open-weight) provider used for judge rewards, AI
//!   labels, teacher outputs or synthetic data needs the `distillation` notice accepted per
//!   person, provider and use; a closed custom command also needs `subscription_cli`. The
//!   text comes from the guidance catalog; a new text version asks again.
//! - Custom commands run only on a Solo core, through the agent's `command` sandbox profile
//!   ([`command`]), with the provider's network switch, time limit and output limit.
//!
//! Register with `Box::new(crate::modules::providers::ProvidersModule::new(db.clone(), config)),`.

pub(crate) mod admission;
pub mod api;
pub mod command;
pub mod connect;
mod document;
pub mod limits;
pub mod notices;
pub mod spec;
pub(crate) mod verifier;
pub(crate) mod work;

/// Provider lookups use the same scope and permission as the provider detail route.
pub struct LineageLookup(pub Db);

#[async_trait::async_trait]
impl crate::modules::artifacts::NodeLookup for LineageLookup {
    async fn find(
        &self,
        org: &str,
        id: Uuid,
    ) -> Result<Option<(&'static str, crate::seams::Resource)>, crate::modules::artifacts::Error>
    {
        Ok(api::fetch_in(&self.0, id, true)
            .await?
            .filter(|row| crate::modules::checkpoints::service::storage_org(row.org_id) == org)
            .map(|row| {
                (
                    api::READ,
                    api::resource(row.org_id, row.project_id, Some(id)),
                )
            }))
    }
}

use crate::app::{AppState, ServerModule};
use crate::config::Mode;
use crate::db::Db;
use axum::Router;
use mrl_domain::ids::{decode_base32, encode_base32};
use std::path::PathBuf;
use uuid::Uuid;

/// Codes this part adds (guidance/fragments/errors/p39.yaml).
pub mod codes {
    use mrl_domain::errors::{ErrorCode, ErrorFamily};

    const fn code(family: ErrorFamily, n: u16) -> ErrorCode {
        match ErrorCode::new(family, n) {
            Some(c) => c,
            None => panic!("error code numbers must be 1 to 999"),
        }
    }

    /// A provider field can't be used.
    pub const PROVIDER_INVALID: ErrorCode = code(ErrorFamily::Val, 390);
    /// The project already has a provider with this name.
    pub const PROVIDER_NAME_TAKEN: ErrorCode = code(ErrorFamily::Conflict, 390);
    /// A terms notice must be accepted first.
    pub const NOTICE_REQUIRED: ErrorCode = code(ErrorFamily::State, 390);
    /// Custom commands run only on a Solo core.
    pub const COMMAND_SOLO_ONLY: ErrorCode = code(ErrorFamily::State, 391);
    /// The provider couldn't be reached or answered badly.
    pub const PROVIDER_UNREACHABLE: ErrorCode = code(ErrorFamily::Link, 390);
    /// A request or spending limit was reached.
    pub const PROVIDER_LIMIT: ErrorCode = code(ErrorFamily::Quota, 390);
    /// Custom commands need Linux with bubblewrap.
    pub const COMMAND_NEEDS_SANDBOX: ErrorCode = code(ErrorFamily::Cap, 390);
    /// A feedback task or answer field can't be used.
    pub const FEEDBACK_INVALID: ErrorCode = code(ErrorFamily::Val, 391);
    /// The project already has a feedback task with this name.
    pub const TASK_NAME_TAKEN: ErrorCode = code(ErrorFamily::Conflict, 391);
    /// Another job uses the provider.
    pub const PROVIDER_BUSY: ErrorCode = code(ErrorFamily::Conflict, 392);
    /// The task doesn't take answers now (closed, preparing, not assigned).
    pub const TASK_NOT_OPEN: ErrorCode = code(ErrorFamily::State, 392);
    /// The export is below the task's quality gate.
    pub const QUALITY_GATE: ErrorCode = code(ErrorFamily::State, 393);
    /// A generation or labelling job's outputs can't be used.
    pub const OUTPUTS_UNUSABLE: ErrorCode = code(ErrorFamily::Data, 390);
}

/// Id prefix of providers (`prv_…`).
pub const PROVIDER_PREFIX: &str = "prv";

/// `prv_…` for `id`.
pub fn provider_id_text(id: Uuid) -> String {
    format!("{PROVIDER_PREFIX}_{}", encode_base32(id.into_bytes()))
}

/// The UUID of a `prv_…` id.
pub fn parse_provider_id(text: &str) -> Option<Uuid> {
    let rest = text.strip_prefix(PROVIDER_PREFIX)?.strip_prefix('_')?;
    decode_base32(rest).ok().map(Uuid::from_bytes)
}

/// What the routes share.
#[derive(Clone)]
pub struct Providers {
    /// The database.
    pub db: Db,
    /// Solo or Team: custom commands and private addresses are Solo-only.
    pub mode: Mode,
    /// Folders a custom command must never see (the server's data folders).
    pub forbidden: Vec<PathBuf>,
    /// Where custom commands get their scratch folders.
    pub scratch: PathBuf,
}

/// The module.
pub struct ProvidersModule {
    svc: Providers,
}

impl ProvidersModule {
    /// The module for this build.
    pub fn new(db: Db, config: &crate::Config) -> Self {
        let scratch = std::env::temp_dir().join("masterrl-provider-commands");
        Self {
            svc: Providers {
                db,
                mode: config.server.mode,
                forbidden: forbidden_paths(config),
                scratch,
            },
        }
    }

    /// The module with explicit parts (tests).
    pub fn with_parts(svc: Providers) -> Self {
        Self { svc }
    }

    /// The parts other modules (feedback) run providers with.
    pub fn shared(&self) -> Providers {
        self.svc.clone()
    }
}

fn forbidden_paths(config: &crate::Config) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(dir) = crate::pgbundle::data_dir(&config.pgbundle) {
        paths.push(dir);
    }
    if let Some(dir) = config
        .object_store
        .url
        .as_deref()
        .and_then(|raw| url::Url::parse(raw).ok())
        .and_then(|url| url.to_file_path().ok())
    {
        paths.push(dir);
    }
    match mrl_agent::config::AgentConfig::load(config.desktop.agent_config.as_deref()) {
        Ok((agent, file)) => {
            paths.push(agent.state_dir);
            paths.extend(agent.allowed_paths);
            paths.extend(file.parent().map(std::path::Path::to_path_buf));
        }
        Err(_) => {
            paths.push(mrl_agent::config::default_state_dir());
            paths.extend(
                config
                    .desktop
                    .agent_config
                    .as_deref()
                    .and_then(std::path::Path::parent)
                    .map(std::path::Path::to_path_buf),
            );
        }
    }
    paths
}

impl ServerModule for ProvidersModule {
    fn name(&self) -> &'static str {
        "providers"
    }

    fn routes(&self) -> Router<AppState> {
        api::routes(self.svc.clone())
    }

    fn public_routes(&self) -> Router<AppState> {
        self.transfer_routes()
    }

    fn transfer_routes(&self) -> Router<AppState> {
        admission::routes(self.svc.db.clone())
    }

    fn handler_idempotency_paths(&self) -> &'static [&'static str] {
        &["/providers/{p}:generate"]
    }

    fn openapi(&self) -> utoipa::openapi::OpenApi {
        api::openapi()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn configured_artifact_and_agent_paths_are_forbidden() {
        let root = tempfile::tempdir().unwrap();
        let files = root.path().join("artifacts");
        let state = root.path().join("node-state");
        let data = root.path().join("node-data");
        let agent = root.path().join("agent.toml");
        std::fs::write(
            &agent,
            format!("state_dir = {:?}\nallowed_paths = [{:?}]\n", state, data),
        )
        .unwrap();
        let mut config = crate::Config::default();
        config.object_store.url = Some(url::Url::from_directory_path(&files).unwrap().into());
        config.desktop.agent_config = Some(agent);

        let paths = forbidden_paths(&config);
        assert!(paths.contains(&files));
        assert!(paths.contains(&state));
        assert!(paths.contains(&data));
    }

    #[test]
    fn provider_ids_round_trip() {
        let id = Uuid::now_v7();
        let t = provider_id_text(id);
        assert!(t.starts_with("prv_"));
        assert_eq!(parse_provider_id(&t), Some(id));
        assert_eq!(parse_provider_id("prv_x"), None);
        assert_eq!(parse_provider_id(&t.replace("prv_", "prx_")), None);
    }
}
