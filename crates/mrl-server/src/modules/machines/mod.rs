//! Machines, in plain language (P33): the add-machine wizard, one-click agent installs, the
//! machine list and detail, and the Environment and Link Doctors' endpoints.
//!
//! - [`wizard`]: which transport to use (`POST /machines/transport-advice`), the SSH check
//!   before an install, confirming a host key, `~/.ssh/config` hosts, the connection test.
//! - [`api`]: `GET /machines`, a machine's running attempts, installs (over SSH or on this
//!   computer, [`crate::modules::ssh_install`]), agent updates, and the one-line install
//!   command for the other transports.
//! - [`crate::modules::doctor`]: each machine's Environment Doctor report and the Link Doctor.
//!
//! Reading needs `compute.read`, changing `compute.manage`, on the pool or machine (scoped to
//! its org, so other orgs' machines are 404). Changes are audited in their transaction.
//!
//! Register with `Box::new(crate::modules::machines::MachinesModule::new(db.clone(), config)),`.

pub mod api;
pub mod live;
pub(crate) mod transfer;
pub mod wizard;

use crate::app::{AppState, ServerModule, Task};
use crate::config::Role;
use crate::db::{Db, Tx};
use crate::error::{ApiError, ErrorCode};
use crate::modules::jobs::JobsError;
use crate::modules::nodes::Gateway;
use crate::seams::{AuditEvent, AuditOutcome, RequestContext, Resource};
use axum::routing::{get, post};
use axum::{Extension, Router};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;
use utoipa::OpenApi;
use uuid::Uuid;

/// Codes this part adds (guidance/fragments/errors/p33.yaml).
pub mod codes {
    use mrl_domain::errors::{ErrorCode, ErrorFamily};

    const fn code(family: ErrorFamily, n: u16) -> ErrorCode {
        match ErrorCode::new(family, n) {
            Some(c) => c,
            None => panic!("error code numbers must be 1 to 999"),
        }
    }

    /// The SSH server refused every key and the password.
    pub const SIGN_IN_REFUSED: ErrorCode = code(ErrorFamily::Link, 330);
    /// The Link Doctor couldn't measure the link between two machines.
    pub const LINK_NOT_MEASURED: ErrorCode = code(ErrorFamily::Link, 331);
    /// The machine's system can't run the agent.
    pub const UNSUPPORTED: ErrorCode = code(ErrorFamily::Env, 330);
    /// No agent build for that system on this computer.
    pub const NO_BUILD: ErrorCode = code(ErrorFamily::Env, 331);
    /// The core can't run this machine's doctor itself.
    pub const DOCTOR_UNREACHABLE: ErrorCode = code(ErrorFamily::Env, 332);
    /// A task environment action could not start.
    pub const ENVIRONMENT_REQUEST: ErrorCode = code(ErrorFamily::Env, 333);
    /// A step on the machine failed.
    pub const COMMAND_FAILED: ErrorCode = code(ErrorFamily::Node, 330);
    /// The agent didn't come online after the install.
    pub const NOT_ONLINE: ErrorCode = code(ErrorFamily::Node, 331);
    /// Another install for this machine is running.
    pub const BUSY: ErrorCode = code(ErrorFamily::State, 330);
    /// The machine has no SSH link, so the app can't update it itself.
    pub const NO_SSH_LINK: ErrorCode = code(ErrorFamily::State, 331);
    /// No install with this id.
    pub const NO_SUCH_INSTALL: ErrorCode = code(ErrorFamily::Res, 330);
    /// A link check is already running on one of the machines.
    pub const LINK_CHECK_BUSY: ErrorCode = code(ErrorFamily::State, 332);
    /// The machine is running work, so WSL2 can't restart now.
    pub const MACHINE_BUSY: ErrorCode = code(ErrorFamily::State, 333);
    /// No link check with this id.
    pub const NO_SUCH_LINK_CHECK: ErrorCode = code(ErrorFamily::Res, 331);
}

/// `[machines]`: installs and the Link Doctor.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct MachinesConfig {
    /// Folder of agent builds named `mrl-agent-<os>-<arch>` (like `mrl-agent-linux-x86_64`).
    /// The folder of the running server is searched too (the desktop app ships its own build).
    pub agent_builds: Option<PathBuf>,
    /// The loopback port an SSH-installed agent waits on (the core forwards to it over SSH).
    pub agent_port: u16,
    /// Longest one install command may take, in seconds (10–3600).
    pub command_seconds: u64,
    /// Longest the enrollment and the wait for the machine to come online take (10–3600).
    pub verify_seconds: u64,
    /// The port the Link Doctor measures between two machines (also the one multi-machine
    /// training uses first).
    pub link_check_port: u16,
    /// How long the Link Doctor's measurement may take on each machine (5–600 s).
    pub link_check_seconds: u64,
}

impl Default for MachinesConfig {
    fn default() -> Self {
        Self {
            agent_builds: None,
            agent_port: 7443,
            command_seconds: 120,
            verify_seconds: 180,
            link_check_port: 29500,
            link_check_seconds: 60,
        }
    }
}

impl MachinesConfig {
    /// Problems with these settings, in plain words.
    pub fn problems(&self) -> Vec<String> {
        let mut p = Vec::new();
        if self.agent_port == 0 {
            p.push("machines.agent_port must be 1–65535".to_owned());
        }
        if !(1024..=u16::MAX - crate::modules::doctor::link::EXTRA_PORTS)
            .contains(&self.link_check_port)
        {
            p.push("machines.link_check_port must be 1024–65533".to_owned());
        }
        for (name, v, lo, hi) in [
            ("command_seconds", self.command_seconds, 10, 3600),
            ("verify_seconds", self.verify_seconds, 10, 3600),
            ("link_check_seconds", self.link_check_seconds, 5, 600),
        ] {
            if !(lo..=hi).contains(&v) {
                p.push(format!("machines.{name} must be {lo} to {hi}"));
            }
        }
        if self.agent_builds.as_ref().is_some_and(|d| !d.is_absolute()) {
            p.push("machines.agent_builds must be a full path".to_owned());
        }
        p
    }
}

/// What the handlers share.
pub struct Machines {
    /// The app database.
    pub db: Db,
    /// The gateway handle: transports, known hosts.
    pub gateway: Arc<Gateway>,
    /// Installs.
    pub installer: crate::modules::ssh_install::flow::Installer,
    /// Settings.
    pub config: MachinesConfig,
    /// This computer's Environment Doctor (P30's, with the local agent's settings).
    pub local_doctor: Arc<dyn crate::modules::desktop::doctor::DoctorSource>,
    /// Running installs (so a stopping core can wait for none).
    pub tasks: tokio_util::task::TaskTracker,
}

/// The module.
pub struct MachinesModule {
    machines: Arc<Machines>,
}

impl MachinesModule {
    /// The module for this build: its own gateway handle (commands are rows, the registered
    /// nodes module keeps the streams), the real doctor.
    pub fn new(db: Db, config: &crate::Config) -> Self {
        let gateway = crate::modules::nodes::NodesModule::from_config(db.clone(), config).gateway();
        Self::with_parts(
            db,
            config,
            gateway,
            Arc::new(crate::modules::desktop::doctor::LocalDoctor::new(
                config.desktop.agent_config.clone(),
            )),
        )
    }

    /// The module with explicit parts (tests).
    pub fn with_parts(
        db: Db,
        config: &crate::Config,
        gateway: Arc<Gateway>,
        local_doctor: Arc<dyn crate::modules::desktop::doctor::DoctorSource>,
    ) -> Self {
        gateway
            .lanes
            .register(Arc::new(crate::modules::doctor::remote::DoctorSink(
                db.clone(),
            )));
        let env = gateway.transport_env();
        let m = &config.machines;
        let installer = crate::modules::ssh_install::flow::Installer {
            db: db.clone(),
            known_hosts: env.known_hosts,
            ssh_config: env.ssh_config,
            builds: crate::modules::ssh_install::Builds::new(m.agent_builds.clone()),
            agent_port: m.agent_port,
            grpc_port: config.server.listeners.grpc.port(),
            local_agent_config: config.desktop.agent_config.clone(),
            command_limit: Duration::from_secs(m.command_seconds),
            verify_limit: Duration::from_secs(m.verify_seconds),
        };
        Self {
            machines: Arc::new(Machines {
                db,
                gateway,
                installer,
                config: m.clone(),
                local_doctor,
                tasks: tokio_util::task::TaskTracker::new(),
            }),
        }
    }

    /// The shared parts (tests).
    pub fn machines(&self) -> Arc<Machines> {
        self.machines.clone()
    }
}

/// The caller's org as a database id (`None`: no org, like the Solo owner).
pub fn caller_org(ctx: &RequestContext) -> Result<Option<Uuid>, ApiError> {
    ctx.org
        .as_deref()
        .map(|o| {
            mrl_domain::ids::OrgId::from_str(o)
                .map(|o| o.as_uuid())
                .map_err(|_| {
                    ApiError::new(
                        ErrorCode::Forbidden,
                        "Your account's organization can't be read.",
                    )
                })
        })
        .transpose()
}

/// What the authorizer sees: the kind, its id and its org (none: platform).
pub fn scoped(kind: &str, id: Option<String>, org: Option<Uuid>) -> Resource {
    Resource {
        id,
        org: org.map(|o| mrl_domain::ids::OrgId::from_uuid(o).to_string()),
        ..Resource::kind(kind)
    }
}

fn unavailable(e: impl std::fmt::Display) -> ApiError {
    tracing::error!(error = %e, "machines request failed");
    ApiError::new(ErrorCode::Unavailable, "The database did not answer.")
}

/// A `pool_…` id (404 when it can't be one).
pub fn pool_id(s: &str) -> Result<Uuid, ApiError> {
    mrl_domain::ids::PoolId::from_str(s)
        .map(|p| p.as_uuid())
        .map_err(|_| ApiError::new(ErrorCode::NotFound, "No pool with this id exists."))
}

/// A `node_…` id (404 when it can't be one).
pub fn node_id(s: &str) -> Result<Uuid, ApiError> {
    mrl_domain::ids::NodeId::from_str(s)
        .map(|n| n.as_uuid())
        .map_err(|_| ApiError::new(ErrorCode::NotFound, "No machine with this id exists."))
}

/// Authorizes `action` on the pool, scoped by its org; returns that org (404 when missing).
pub async fn authorize_pool(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    action: &str,
    pool: Uuid,
) -> Result<Option<Uuid>, ApiError> {
    let org = crate::modules::nodes::store::pool_org(db, pool)
        .await
        .map_err(unavailable)?
        .ok_or_else(|| ApiError::new(ErrorCode::NotFound, "No pool with this id exists."))?;
    let id = mrl_domain::ids::PoolId::from_uuid(pool).to_string();
    state
        .authorize(ctx, action, &scoped("pool", Some(id), org))
        .await?;
    Ok(org)
}

/// Authorizes `action` on the machine, scoped by its pool's org; returns that org (404 when
/// missing or hidden).
pub async fn authorize_node(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    action: &str,
    node: Uuid,
) -> Result<Option<Uuid>, ApiError> {
    let org = crate::modules::nodes::store::node_org(db, node)
        .await
        .map_err(unavailable)?
        .ok_or_else(|| ApiError::new(ErrorCode::NotFound, "No machine with this id exists."))?;
    let id = mrl_domain::ids::NodeId::from_uuid(node).to_string();
    state
        .authorize(ctx, action, &scoped("node", Some(id), org))
        .await?;
    Ok(org)
}

/// Authorizes `action` on machines in general (no single pool), in the caller's org.
pub async fn authorize_any(
    state: &AppState,
    ctx: &RequestContext,
    action: &str,
) -> Result<Option<Uuid>, ApiError> {
    let org = caller_org(ctx)?;
    state
        .authorize(ctx, action, &scoped("pool", None, org))
        .await?;
    Ok(org)
}

/// Records a successful change inside `tx`, before it commits.
pub async fn audit(
    tx: &mut Tx,
    state: &AppState,
    ctx: &RequestContext,
    action: &str,
    target: &str,
) -> Result<(), JobsError> {
    audit_outcome(tx, state, ctx, action, target, AuditOutcome::Success).await
}

pub(crate) async fn audit_outcome(
    tx: &mut Tx,
    state: &AppState,
    ctx: &RequestContext,
    action: &str,
    target: &str,
    outcome: AuditOutcome,
) -> Result<(), JobsError> {
    let event = AuditEvent {
        at: state.seams.clock.now(),
        actor: ctx.principal.id.clone(),
        org: ctx.org.clone(),
        project: ctx.project.clone(),
        action: action.to_owned(),
        target: target.to_owned(),
        outcome,
        trace_id: ctx.trace_id.clone(),
    };
    state.seams.audit.record_in(tx, event).await?;
    Ok(())
}

#[derive(OpenApi)]
#[openapi(
    paths(
        wizard::transport_advice,
        wizard::ssh_check,
        wizard::trust_host_key,
        wizard::ssh_hosts,
        wizard::connection_test,
        api::list_machines,
        api::machine_attempts,
        api::start_install,
        api::get_install,
        api::update_agent,
        api::install_command,
        transfer::route,
        crate::modules::doctor::api::get_doctor,
        crate::modules::doctor::api::run_doctor,
        crate::modules::doctor::environment::status,
        crate::modules::doctor::environment::start,
        crate::modules::doctor::link_api::start_link_check,
        crate::modules::doctor::link_api::get_link_check,
        crate::modules::doctor::link_api::list_link_checks,
        crate::modules::doctor::wsl::wsl_networking,
        live::live,
    ),
    components(schemas(
        wizard::MachinesTransportAnswers,
        wizard::MachinesTransportAdvice,
        wizard::MachinesTransportOption,
        wizard::MachinesSshCheck,
        wizard::MachinesSshCheckResult,
        wizard::MachinesTrustHostKey,
        wizard::MachinesSshHost,
        wizard::MachinesConnectionTest,
        api::MachineSummary,
        api::MachineList,
        api::MachineAttempt,
        api::MachineAttemptList,
        api::MachineInstallRequest,
        api::MachineInstallView,
        api::MachineInstallStep,
        api::MachineInstallCommandRequest,
        api::MachineInstallCommand,
        crate::modules::ssh_install::Platform,
        crate::modules::ssh_install::Os,
        crate::modules::doctor::report::MachineDoctorReport,
        crate::modules::doctor::report::MachineDoctorCheck,
        crate::modules::doctor::report::MachineDoctorTask,
        crate::modules::doctor::report::MachineDoctorInstall,
        crate::modules::doctor::report::MachineDoctorView,
        crate::modules::doctor::api::MachineDoctorState,
        crate::modules::doctor::link_api::LinkCheckRequest,
        crate::modules::doctor::link_api::LinkCheckMachine,
        crate::modules::doctor::link_api::LinkCheckView,
        crate::modules::doctor::link_api::LinkCheckList,
        crate::modules::doctor::link::LinkResult,
        crate::modules::doctor::link::LinkFinding,
        crate::modules::doctor::wsl::WslNetworkingRequest,
        crate::modules::doctor::wsl::WslNetworkingStep,
        crate::modules::doctor::wsl::WslNetworkingResult,
        live::MachineLiveSample,
        live::MachineLiveGpu,
    )),
    tags((name = "machines", description = "Adding machines, installing the agent, and the Environment and Link Doctors."))
)]
struct Doc;

impl ServerModule for MachinesModule {
    fn name(&self) -> &'static str {
        "machines"
    }

    fn routes(&self) -> Router<AppState> {
        Router::new()
            .route("/machines", get(api::list_machines))
            .route("/machines/transport-advice", post(wizard::transport_advice))
            .route("/machines/ssh-check", post(wizard::ssh_check))
            .route("/machines/ssh-trust", post(wizard::trust_host_key))
            .route("/machines/ssh-hosts", get(wizard::ssh_hosts))
            .route("/machines/connection-test", post(wizard::connection_test))
            .route("/machines/installs", post(api::start_install))
            .route("/machines/installs/{install}", get(api::get_install))
            .route("/machines/install-command", post(api::install_command))
            .route(
                "/machines/link-checks",
                get(crate::modules::doctor::link_api::list_link_checks)
                    .post(crate::modules::doctor::link_api::start_link_check),
            )
            .route(
                "/machines/{node}/wsl-networking",
                post(crate::modules::doctor::wsl::wsl_networking),
            )
            .route(
                "/machines/link-checks/{check}",
                get(crate::modules::doctor::link_api::get_link_check),
            )
            .route("/machines/{node}/attempts", get(api::machine_attempts))
            .route("/machines/{node}/live", get(live::live))
            .route("/machines/{node}/transfer-check", post(transfer::route))
            .route("/machines/{node}/update-agent", post(api::update_agent))
            .route(
                "/machines/{node}/doctor",
                get(crate::modules::doctor::api::get_doctor),
            )
            .route(
                "/machines/{node}/doctor/run",
                post(crate::modules::doctor::api::run_doctor),
            )
            .route(
                "/machines/{node}/doctor/environment",
                get(crate::modules::doctor::environment::status)
                    .post(crate::modules::doctor::environment::start),
            )
            .route_layer(axum::middleware::from_fn(
                crate::modules::jobs::error::render,
            ))
            .layer(Extension(self.machines.clone()))
    }

    fn openapi(&self) -> utoipa::openapi::OpenApi {
        Doc::openapi()
    }

    fn background_tasks(&self) -> Vec<Task> {
        let m = self.machines.clone();
        vec![Task::new(
            "machines.installs",
            Role::Background,
            move |cancel| async move {
                // Installs a stopped core left RUNNING are closed, so they can run again.
                loop {
                    if let Err(e) = crate::modules::ssh_install::store::close_abandoned(&m.db).await
                    {
                        tracing::warn!(error = %e, "abandoned installs not closed yet");
                    }
                    if let Err(e) = crate::modules::doctor::remote::prune(&m.db).await {
                        tracing::warn!(error = %e, "expired Doctor requests not removed yet");
                    }
                    if let Err(e) = crate::modules::doctor::link::settle_checks(&m.db).await {
                        tracing::warn!(error = %e, "link checks not settled yet");
                    }
                    tokio::select! {
                        () = cancel.cancelled() => break,
                        () = tokio::time::sleep(Duration::from_secs(30)) => {}
                    }
                }
                m.tasks.close();
                m.tasks.wait().await;
                Ok(())
            },
        )]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_are_checked() {
        assert!(MachinesConfig::default().problems().is_empty());
        let bad = MachinesConfig {
            agent_builds: Some(PathBuf::from("builds")),
            agent_port: 0,
            command_seconds: 1,
            verify_seconds: 99_999,
            link_check_port: 0,
            link_check_seconds: 0,
        };
        assert_eq!(bad.problems().len(), 6);
        let c = crate::config::Config::from_toml_with_env("[machines]\nagent_port = 0", Vec::new())
            .unwrap();
        assert!(c.validate().unwrap_err().to_string().contains("agent_port"));
    }

    #[test]
    fn codes_are_in_the_registry() {
        let known: Vec<String> = mrl_domain::errors::all()
            .map(|(c, _)| c.to_string())
            .collect();
        for c in [
            codes::SIGN_IN_REFUSED,
            codes::LINK_NOT_MEASURED,
            codes::UNSUPPORTED,
            codes::NO_BUILD,
            codes::DOCTOR_UNREACHABLE,
            codes::ENVIRONMENT_REQUEST,
            codes::COMMAND_FAILED,
            codes::NOT_ONLINE,
            codes::BUSY,
            codes::NO_SSH_LINK,
            codes::NO_SUCH_INSTALL,
        ] {
            assert!(known.contains(&c.to_string()), "{c} is not registered");
        }
        for c in [
            crate::modules::ssh_install::codes::SIGN_IN_REFUSED,
            crate::modules::ssh_install::codes::UNSUPPORTED,
            crate::modules::ssh_install::codes::NO_BUILD,
            crate::modules::ssh_install::codes::COMMAND_FAILED,
            crate::modules::ssh_install::codes::NOT_ONLINE,
            crate::modules::ssh_install::codes::BUSY,
        ] {
            assert!(known.iter().any(|k| k == c), "{c} is not registered");
        }
    }
}
