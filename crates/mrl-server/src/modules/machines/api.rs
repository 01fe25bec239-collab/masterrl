//! Machine list and detail extras, installs, agent updates and the one-line install command.

use super::{authorize_node, authorize_pool, codes, node_id, pool_id, Machines};
use crate::app::AppState;
use crate::error::{ApiError, ErrorCode, FieldError};
use crate::modules::jobs::JobsError;
use crate::modules::nodes::store::Lifecycle;
use crate::modules::ssh_install::flow::{self, THIS_COMPUTER};
use crate::modules::ssh_install::session::Credentials;
use crate::modules::ssh_install::store::{self, InstallRow, NewInstall};
use crate::seams::RequestContext;
use crate::transports::{Endpoint, TransportKind};
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::{Extension, Json};
use mrl_domain::ids::{JobId, NodeId, PoolId};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::str::FromStr;
use std::sync::Arc;
use time::OffsetDateTime;
use uuid::Uuid;

fn unavailable(e: impl std::fmt::Display) -> JobsError {
    tracing::error!(error = %e, "machines request failed");
    ApiError::new(ErrorCode::Unavailable, "The database did not answer.").into()
}

/// One machine in the list.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct MachineSummary {
    /// `node_…`.
    pub id: String,
    /// `pool_…`.
    pub pool_id: String,
    /// The pool's name.
    pub pool_name: String,
    /// Host name the agent reported.
    pub hostname: String,
    /// ENROLLING, ONLINE, DEGRADED, OFFLINE or DRAINING.
    pub status: String,
    /// Why the status last changed.
    pub status_reason: Option<String>,
    /// `direct`, `ssh`, `tailscale` or `cloudflare_tunnel`.
    pub transport: Option<String>,
    /// `PLATFORM_LINUX`, `PLATFORM_MACOS`, `PLATFORM_WSL2`… from the inventory.
    pub platform: Option<String>,
    /// `x86_64` or `aarch64`.
    pub arch: Option<String>,
    /// GPUs.
    pub gpu_count: i64,
    /// Distinct GPU models.
    pub gpu_models: Vec<String>,
    /// Memory (unified memory on Apple Silicon).
    pub memory_bytes: Option<i64>,
    /// Agent version.
    pub agent_version: Option<String>,
    /// Last heartbeat.
    #[serde(with = "time::serde::rfc3339::option")]
    #[schema(value_type = Option<String>, format = DateTime)]
    pub last_heartbeat_at: Option<OffsetDateTime>,
    /// Attempts running at the last heartbeat.
    pub running_attempts: i32,
    /// True when the core reaches it over SSH (the app can update it itself).
    pub ssh: bool,
    /// True when the agent was installed on the computer running the core.
    pub this_computer: bool,
    /// When its Environment Doctor report was taken, if there is one.
    #[serde(with = "time::serde::rfc3339::option")]
    #[schema(value_type = Option<String>, format = DateTime)]
    pub doctor_at: Option<OffsetDateTime>,
}

/// `GET /machines`.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct MachineList {
    /// Machines in pools the caller can see, removed ones left out.
    pub items: Vec<MachineSummary>,
}

#[derive(sqlx::FromRow)]
struct SummaryRow {
    id: Uuid,
    pool_id: Uuid,
    pool_org: Option<Uuid>,
    pool_name: String,
    hostname: String,
    status: String,
    status_reason: Option<String>,
    transport: Option<String>,
    inventory: Option<Value>,
    endpoint: Option<Value>,
    gpu_count: i64,
    gpu_models: Vec<String>,
    agent_version: Option<String>,
    last_heartbeat_at: Option<OffsetDateTime>,
    running_attempts: i32,
    this_computer: bool,
    doctor_at: Option<OffsetDateTime>,
}

const MAX_MACHINES: i64 = 1000;

#[utoipa::path(get, path = "/machines", tag = "machines", operation_id = "machines_list",
    responses((status = 200, body = MachineList)))]
/// Every machine in the pools the caller can see, with what the list shows.
pub async fn list_machines(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
) -> Result<Json<MachineList>, JobsError> {
    let org = super::authorize_any(&state, &ctx, "compute.read").await?;
    let rows: Vec<SummaryRow> = sqlx::query_as(
        "SELECT n.id, n.pool_id, p.org_id AS pool_org, p.name AS pool_name, n.hostname, n.status,
                n.status_reason, n.transport, n.inventory, n.endpoint, n.agent_version,
                n.last_heartbeat_at, n.running_attempts,
                (SELECT count(*) FROM gpu_devices g WHERE g.node_id = n.id AND g.present) AS gpu_count,
                COALESCE((SELECT array_agg(DISTINCT g.model) FROM gpu_devices g
                          WHERE g.node_id = n.id AND g.present), '{}') AS gpu_models,
                EXISTS (SELECT 1 FROM machine_installs i WHERE i.node_id = n.id
                          AND i.target = 'this_computer' AND i.state = 'SUCCEEDED') AS this_computer,
                (SELECT d.taken_at FROM machine_doctor_reports d WHERE d.node_id = n.id) AS doctor_at
           FROM compute_nodes n JOIN compute_pools p ON p.id = n.pool_id
          WHERE n.status <> 'DECOMMISSIONED' AND (p.org_id IS NULL OR p.org_id = $1)
          ORDER BY p.name, n.hostname, n.id
          LIMIT $2",
    )
    .bind(org)
    .bind(MAX_MACHINES)
    .fetch_all(m.db.pool())
    .await
    .map_err(unavailable)?;
    let mut items = Vec::new();
    for r in rows {
        let pool = PoolId::from_uuid(r.pool_id).to_string();
        let resource = super::scoped("pool", Some(pool.clone()), r.pool_org);
        match state.authorize(&ctx, "compute.read", &resource).await {
            Ok(()) => {}
            Err(e) if matches!(e.code, ErrorCode::Forbidden | ErrorCode::NotFound) => continue,
            Err(e) => return Err(e.into()),
        }
        let inv = r.inventory.as_ref();
        let s = |k: &str| {
            inv.and_then(|i| i.get(k))
                .and_then(Value::as_str)
                .map(str::to_owned)
        };
        let n = |k: &str| {
            inv.and_then(|i| i.get(k))
                .and_then(Value::as_i64)
                .filter(|v| *v > 0)
        };
        items.push(MachineSummary {
            id: NodeId::from_uuid(r.id).to_string(),
            pool_id: pool,
            pool_name: r.pool_name,
            hostname: r.hostname,
            status: r.status,
            status_reason: r.status_reason,
            transport: r.transport,
            platform: s("platform"),
            arch: s("arch"),
            gpu_count: r.gpu_count,
            gpu_models: r.gpu_models,
            memory_bytes: n("unified_memory_bytes").or_else(|| n("ram_bytes")),
            agent_version: r.agent_version,
            last_heartbeat_at: r.last_heartbeat_at,
            running_attempts: r.running_attempts,
            ssh: r
                .endpoint
                .as_ref()
                .and_then(|e| e.get("kind"))
                .is_some_and(|k| k == "ssh"),
            this_computer: r.this_computer,
            doctor_at: r.doctor_at,
        });
    }
    Ok(Json(MachineList { items }))
}

/// An attempt on a machine.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct MachineAttempt {
    /// `att_…`.
    pub attempt_id: String,
    /// `job_…`.
    pub job_id: String,
    /// `run_…` for training and evaluation jobs.
    pub run_id: Option<String>,
    /// Job kind, like `TRAIN`.
    pub kind: String,
    /// PENDING, LAUNCHING or RUNNING.
    pub state: String,
    /// Its role on this machine, like `trainer`.
    pub role: String,
    /// When it started.
    #[serde(with = "time::serde::rfc3339::option")]
    #[schema(value_type = Option<String>, format = DateTime)]
    pub started_at: Option<OffsetDateTime>,
}

#[derive(sqlx::FromRow)]
struct AttemptRow {
    attempt: Uuid,
    job: Uuid,
    run: Option<Uuid>,
    kind: String,
    state: String,
    role: String,
    started_at: Option<OffsetDateTime>,
    org: Uuid,
    project: Uuid,
}

/// `GET /machines/{node}/attempts`.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct MachineAttemptList {
    /// Attempts the caller may see (their project's runs).
    pub items: Vec<MachineAttempt>,
    /// Attempts in projects the caller can't see.
    pub hidden: i64,
}

#[utoipa::path(get, path = "/machines/{node}/attempts", tag = "machines", operation_id = "machines_attempts",
    params(("node" = String, Path, description = "`node_…`")),
    responses((status = 200, body = MachineAttemptList),
        (status = 404, description = "No such machine", body = crate::error::Problem)))]
/// The attempts running (or starting) on a machine.
pub async fn machine_attempts(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Path(node): Path<String>,
) -> Result<Json<MachineAttemptList>, JobsError> {
    let node = node_id(&node)?;
    authorize_node(&state, &m.db, &ctx, "compute.read", node).await?;
    let rows: Vec<AttemptRow> = sqlx::query_as(
        "SELECT a.id AS attempt, j.id AS job, j.run_id AS run, j.kind, a.state, p.role,
                a.started_at, j.org_id AS org, j.project_id AS project
           FROM attempt_placements p
           JOIN job_attempts a ON a.id = p.attempt_id
           JOIN jobs j ON j.id = a.job_id
          WHERE p.node_id = $1 AND a.state IN ('PENDING', 'LAUNCHING', 'RUNNING')
          ORDER BY a.created_at LIMIT 200",
    )
    .bind(node)
    .fetch_all(m.db.pool())
    .await
    .map_err(unavailable)?;
    let mut out = MachineAttemptList {
        items: Vec::new(),
        hidden: 0,
    };
    for AttemptRow {
        attempt,
        job,
        run,
        kind,
        state: st,
        role,
        started_at: started,
        org,
        project,
    } in rows
    {
        let resource = crate::seams::Resource {
            id: Some(JobId::from_uuid(job).to_string()),
            org: Some(mrl_domain::ids::OrgId::from_uuid(org).to_string()),
            project: Some(mrl_domain::ids::ProjectId::from_uuid(project).to_string()),
            ..crate::seams::Resource::kind("job")
        };
        match state.authorize(&ctx, "runs.read", &resource).await {
            Ok(()) => out.items.push(MachineAttempt {
                attempt_id: mrl_domain::ids::AttemptId::from_uuid(attempt).to_string(),
                job_id: JobId::from_uuid(job).to_string(),
                run_id: run.map(|r| mrl_domain::ids::RunId::from_uuid(r).to_string()),
                kind,
                state: st,
                role,
                started_at: started,
            }),
            Err(e) if matches!(e.code, ErrorCode::Forbidden | ErrorCode::NotFound) => {
                out.hidden += 1;
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(Json(out))
}

/// `POST /machines/installs`.
#[derive(Clone, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct MachineInstallRequest {
    /// `pool_…` the machine joins.
    pub pool: String,
    /// `this_computer`, or the SSH host, address or `~/.ssh/config` alias.
    pub target: String,
    /// SSH port (default: from `~/.ssh/config`, else 22).
    #[serde(default)]
    pub port: Option<u16>,
    /// SSH user (default: from `~/.ssh/config`, else this account's name).
    #[serde(default)]
    pub user: Option<String>,
    /// A password for this install only (never stored). Keys are tried first; when only the
    /// password works, your SSH public key is added on the machine so the app can reconnect.
    #[serde(default)]
    pub password: Option<String>,
}

impl std::fmt::Debug for MachineInstallRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MachineInstallRequest")
            .field("pool", &self.pool)
            .field("target", &self.target)
            .finish_non_exhaustive()
    }
}

/// One install step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, utoipa::ToSchema)]
pub struct MachineInstallStep {
    /// `connect`, `detect`, `authorize_key`, `upload`, `enroll`, `service`, `verify` or `doctor`.
    pub name: String,
    /// Whether it worked.
    pub ok: bool,
    /// What happened, in plain words.
    pub detail: String,
}

/// An install and its steps.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct MachineInstallView {
    /// Install id.
    pub id: String,
    /// `pool_…`.
    pub pool_id: String,
    /// `this_computer` or the SSH host.
    pub target: String,
    /// RUNNING, SUCCEEDED or FAILED.
    pub state: String,
    /// Steps so far, in order.
    pub steps: Vec<MachineInstallStep>,
    /// The failing step's code (its guidance has the fix).
    pub code: Option<String>,
    /// The failing step's detail.
    pub detail: Option<String>,
    /// First SSH connection: the host key fingerprint to confirm, then run it again.
    pub fingerprint: Option<String>,
    /// The machine's system, once found.
    #[schema(value_type = Option<crate::modules::ssh_install::Platform>)]
    pub platform: Option<Value>,
    /// `node_…`, once enrolled.
    pub node_id: Option<String>,
    /// Started.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub created_at: OffsetDateTime,
    /// Ended.
    #[serde(with = "time::serde::rfc3339::option")]
    #[schema(value_type = Option<String>, format = DateTime)]
    pub finished_at: Option<OffsetDateTime>,
}

fn view(r: InstallRow) -> MachineInstallView {
    let steps = r
        .steps
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|s| {
                    Some(MachineInstallStep {
                        name: s.get("name")?.as_str()?.to_owned(),
                        ok: s.get("ok")?.as_bool()?,
                        detail: s.get("detail")?.as_str()?.to_owned(),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    MachineInstallView {
        id: r.id.to_string(),
        pool_id: PoolId::from_uuid(r.pool_id).to_string(),
        target: r.target,
        state: r.state,
        steps,
        code: r.code,
        detail: r.detail,
        fingerprint: r.fingerprint,
        platform: r.platform,
        node_id: r.node_id.map(|n| NodeId::from_uuid(n).to_string()),
        created_at: r.created_at,
        finished_at: r.finished_at,
    }
}

fn busy() -> JobsError {
    JobsError::domain(
        codes::BUSY,
        StatusCode::CONFLICT,
        "An install for this machine is already running. Wait for it, then try again.",
    )
}

/// Creates the install row (audited) and runs it in the background.
async fn launch(
    state: &AppState,
    m: &Arc<Machines>,
    ctx: &RequestContext,
    new: NewInstall,
    password: Option<String>,
) -> Result<MachineInstallView, JobsError> {
    let mut tx = m.db.begin().await?;
    let Some(row) = store::create(&mut tx, &new).await.map_err(unavailable)? else {
        return Err(busy());
    };
    super::audit(&mut tx, state, ctx, "machines.install", &new.target).await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    let (m2, r2) = (m.clone(), row.clone());
    let audit = state.seams.audit.clone();
    let trace_id = ctx.trace_id.clone();
    m.tasks.spawn(async move {
        flow::install(
            &m2.installer,
            &r2,
            Credentials { password },
            audit.as_ref(),
            &trace_id,
        )
        .await;
    });
    Ok(view(row))
}

#[utoipa::path(post, path = "/machines/installs", tag = "machines", operation_id = "machines_start_install",
    request_body = MachineInstallRequest,
    responses((status = 202, body = MachineInstallView),
        (status = 404, description = "No such pool", body = crate::error::Problem),
        (status = 409, description = "An install for this machine is running (MRL-STATE-330)", body = crate::error::Problem),
        (status = 422, description = "A value can't be used", body = crate::error::Problem)))]
/// Installs (or updates) the agent on a machine over SSH, or on this computer, and joins it to
/// the pool. Runs in the background; follow it with `GET /machines/installs/{install}`.
pub async fn start_install(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Json(body): Json<MachineInstallRequest>,
) -> Result<(StatusCode, Json<MachineInstallView>), JobsError> {
    let pool = pool_id(&body.pool)?;
    let org = authorize_pool(&state, &m.db, &ctx, "compute.manage", pool).await?;
    let here = body.target == THIS_COMPUTER;
    if body.port == Some(0) {
        return Err(ApiError::validation(vec![FieldError::new(
            "/port",
            ErrorCode::FieldValue,
            "Use an SSH port from 1 to 65535.",
            "Leave it empty to use the SSH settings.",
        )])
        .into());
    }
    if !here {
        super::wizard::check_host(&body.target)?;
        super::wizard::check_user(body.user.as_deref())?;
    } else if body.port.is_some() || body.user.is_some() || body.password.is_some() {
        return Err(ApiError::validation(vec![FieldError::new(
            "/target",
            ErrorCode::FieldValue,
            "This computer needs no SSH settings.",
            "Leave port, user and password out.",
        )])
        .into());
    }
    if here && state.config.server.mode != crate::Mode::Solo {
        return Err(ApiError::validation(vec![FieldError::new(
            "/target",
            ErrorCode::FieldValue,
            "A team server installs agents over SSH only.",
            "Give the machine's SSH host.",
        )])
        .into());
    }
    let new = NewInstall {
        org_id: org,
        pool_id: pool,
        target: body.target.clone(),
        ssh_port: body.port,
        ssh_user: body.user.clone(),
        node_id: None,
        created_by: ctx.principal.id.clone(),
    };
    let v = launch(&state, &m, &ctx, new, body.password.clone()).await?;
    Ok((StatusCode::ACCEPTED, Json(v)))
}

#[utoipa::path(get, path = "/machines/installs/{install}", tag = "machines", operation_id = "machines_get_install",
    params(("install" = String, Path, description = "Install id")),
    responses((status = 200, body = MachineInstallView),
        (status = 404, description = "No such install (MRL-RES-330)", body = crate::error::Problem)))]
/// An install and its steps so far.
pub async fn get_install(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Path(install): Path<String>,
) -> Result<Json<MachineInstallView>, JobsError> {
    let missing = || {
        JobsError::domain(
            codes::NO_SUCH_INSTALL,
            StatusCode::NOT_FOUND,
            "There is no install with this id.",
        )
    };
    let id = Uuid::from_str(&install).map_err(|_| missing())?;
    let row = store::get(&m.db, id)
        .await
        .map_err(unavailable)?
        .ok_or_else(missing)?;
    // Hidden like a missing one when the caller can't see its pool.
    match authorize_pool(&state, &m.db, &ctx, "compute.read", row.pool_id).await {
        Ok(_) => {}
        Err(e) if e.code == ErrorCode::NotFound => return Err(missing()),
        Err(e) => return Err(e.into()),
    }
    Ok(Json(view(row)))
}

#[utoipa::path(post, path = "/machines/{node}/update-agent", tag = "machines", operation_id = "machines_update_agent",
    params(("node" = String, Path, description = "`node_…`")),
    responses((status = 202, body = MachineInstallView),
        (status = 404, description = "No such machine", body = crate::error::Problem),
        (status = 409, description = "No SSH link (MRL-STATE-331), or an install is running (MRL-STATE-330)", body = crate::error::Problem)))]
/// Updates the agent on a machine the app reaches over SSH (or on this computer): the install
/// again, which keeps the machine's identity and its running attempts.
pub async fn update_agent(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Path(node): Path<String>,
) -> Result<(StatusCode, Json<MachineInstallView>), JobsError> {
    let node = node_id(&node)?;
    let org = authorize_node(&state, &m.db, &ctx, "compute.manage", node).await?;
    let row: Option<(Uuid, Option<Value>, bool)> = sqlx::query_as(
        "SELECT n.pool_id, n.endpoint,
                EXISTS (SELECT 1 FROM machine_installs i WHERE i.node_id = n.id
                          AND i.target = 'this_computer' AND i.state = 'SUCCEEDED')
           FROM compute_nodes n WHERE n.id = $1 AND n.status <> 'DECOMMISSIONED'",
    )
    .bind(node)
    .fetch_optional(m.db.pool())
    .await
    .map_err(unavailable)?;
    let Some((pool, endpoint, here)) = row else {
        return Err(ApiError::new(ErrorCode::NotFound, "No machine with this id exists.").into());
    };
    let endpoint = endpoint.and_then(|e| serde_json::from_value::<Endpoint>(e).ok());
    let new = match (endpoint, here) {
        (_, true) => NewInstall {
            org_id: org,
            pool_id: pool,
            target: THIS_COMPUTER.to_owned(),
            ssh_port: None,
            ssh_user: None,
            node_id: Some(node),
            created_by: ctx.principal.id.clone(),
        },
        (Some(Endpoint::Ssh { host, port, user, .. }), false) => NewInstall {
            org_id: org,
            pool_id: pool,
            target: host,
            ssh_port: port,
            ssh_user: user,
            node_id: Some(node),
            created_by: ctx.principal.id.clone(),
        },
        _ => {
            return Err(JobsError::domain(
                codes::NO_SSH_LINK,
                StatusCode::CONFLICT,
                "The app reaches this machine without SSH, so it can't update the agent itself. Run the install command on the machine again.",
            ))
        }
    };
    let v = launch(&state, &m, &ctx, new, None).await?;
    Ok((StatusCode::ACCEPTED, Json(v)))
}

/// `POST /machines/install-command`.
#[derive(Debug, Clone, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct MachineInstallCommandRequest {
    /// `pool_…` the machine joins.
    pub pool: String,
    /// How the core reaches the agent: `direct`, `tailscale` or `cloudflare_tunnel` (SSH
    /// installs itself instead).
    pub endpoint: Endpoint,
    /// `linux`, `macos` or `windows` (the command for that system's terminal).
    pub system: String,
}

/// The command to paste on the machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, utoipa::ToSchema)]
pub struct MachineInstallCommand {
    /// One line for the machine's terminal (PowerShell on Windows). Holds a single-use join
    /// token: shown once.
    pub command: String,
    /// When the token in it stops working.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub expires_at: OffsetDateTime,
    /// What to do first, in plain words.
    pub before: String,
}

/// The one-line install for `system`: put `mrl-agent` in `~/.local/bin`, join with `enroll`,
/// then install the service, the same steps the SSH install runs.
pub fn one_line(system: &str, listen: &str, token: &str) -> Option<String> {
    let script = format!(
        "set -e; b=$HOME/.local/bin/mrl-agent; [ -x $b ] || {{ echo Copy the mrl-agent program to $b first. >&2; exit 1; }}; $b enroll --listen {listen} --token {token}; $b service install"
    );
    match system {
        "linux" | "macos" => Some(format!("sh -c '{script}'")),
        "windows" => {
            let script = format!("{script}; schtasks.exe /Run /TN 'MasterRL Agent'");
            Some(format!("wsl.exe -e sh -c '{}'", script.replace('\'', "''")))
        }
        _ => None,
    }
}

#[utoipa::path(post, path = "/machines/install-command", tag = "machines", operation_id = "machines_install_command",
    request_body = MachineInstallCommandRequest,
    responses((status = 201, body = MachineInstallCommand),
        (status = 404, description = "No such pool", body = crate::error::Problem),
        (status = 422, description = "A value can't be used", body = crate::error::Problem)))]
/// A one-line install for a machine the app can't reach by SSH: run it there and the core
/// finishes the enrollment over the chosen transport.
pub async fn install_command(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    headers: axum::http::HeaderMap,
    Json(body): Json<MachineInstallCommandRequest>,
) -> Result<(StatusCode, Json<MachineInstallCommand>), JobsError> {
    let pool = pool_id(&body.pool)?;
    authorize_pool(&state, &m.db, &ctx, "compute.manage", pool).await?;
    let field = |path: &str, msg: &str, hint: &str| -> JobsError {
        ApiError::validation(vec![FieldError::new(
            path,
            ErrorCode::FieldValue,
            msg,
            hint,
        )])
        .into()
    };
    // The answer holds a join token, which the idempotency cache would keep as plain text.
    if headers.contains_key("idempotency-key") {
        return Err(field(
            "/Idempotency-Key",
            "An install command can't be made with an Idempotency-Key (its answer holds a join token).",
            "Send the request without one.",
        ));
    }
    if let Some(p) = body.endpoint.problems().into_iter().next() {
        return Err(field("/endpoint", &p, &p));
    }
    let listen = match &body.endpoint {
        Endpoint::Ssh { .. } => {
            return Err(field(
                "/endpoint",
                "SSH machines are installed by the app itself.",
                "Use POST /machines/installs for SSH.",
            ))
        }
        Endpoint::Direct { address } | Endpoint::Tailscale { address } => {
            let port = crate::transports::split_host_port(address).map_or(7443, |(_, p)| p);
            format!("0.0.0.0:{port}")
        }
        // cloudflared on the machine forwards the tunnel to the agent's loopback port.
        Endpoint::CloudflareTunnel { .. } => format!("127.0.0.1:{}", m.config.agent_port),
    };
    let ca: Option<String> = sqlx::query_scalar("SELECT fingerprint FROM gateway_ca WHERE id = 1")
        .fetch_optional(m.db.pool())
        .await
        .map_err(unavailable)?;
    let Some(ca) = ca else {
        return Err(ApiError::new(
            ErrorCode::Unavailable,
            "The certificate authority is not ready yet.",
        )
        .into());
    };
    let mut secret = [0u8; 32];
    getrandom::fill(&mut secret).map_err(unavailable)?;
    let token = format!(
        "mrlj_{}_{ca}",
        secret
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    let Some(command) = one_line(&body.system, &listen, &token) else {
        return Err(field(
            "/system",
            "Use linux, macos or windows.",
            "Pick the machine's system.",
        ));
    };
    let expires_at = OffsetDateTime::now_utc() + time::Duration::hours(1);
    let mut tx = m.db.begin().await?;
    crate::modules::nodes::store::create_token_in(
        &mut tx,
        pool,
        &token,
        &serde_json::json!({}),
        Lifecycle::Static,
        expires_at,
        Some(&body.endpoint),
        &ctx.principal.id,
    )
    .await
    .map_err(unavailable)?;
    super::audit(
        &mut tx,
        &state,
        &ctx,
        "machines.install_command",
        body.endpoint.kind().as_str(),
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    let before = match body.endpoint.kind() {
        TransportKind::Tailscale => "Install Tailscale on the machine and sign in to the same tailnet. Copy the mrl-agent program to ~/.local/bin there.",
        TransportKind::CloudflareTunnel => "Run cloudflared on the machine so its tunnel hostname forwards to the agent's port. Copy the mrl-agent program to ~/.local/bin there.",
        _ => "Copy the mrl-agent program to ~/.local/bin on the machine. Let its firewall accept the agent's port from this computer.",
    };
    Ok((
        StatusCode::CREATED,
        Json(MachineInstallCommand {
            command,
            expires_at,
            before: before.to_owned(),
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_one_line_install_runs_the_same_steps_on_every_system() {
        let unix = one_line("linux", "0.0.0.0:7443", "mrlj_a_b").unwrap();
        assert!(unix.starts_with("sh -c '") && unix.ends_with("service install'"));
        assert!(unix.contains("enroll --listen 0.0.0.0:7443 --token mrlj_a_b"));
        let win = one_line("windows", "0.0.0.0:7443", "mrlj_a_b").unwrap();
        assert!(win.starts_with("wsl.exe -e sh -c '"));
        assert!(!win[18..win.len() - 1].contains('"'));
        assert!(one_line("plan9", "x", "y").is_none());
        assert!(crate::modules::ssh_install::Wrap::Wsl
            .command(&win[18..win.len() - 1])
            .is_ok());
    }
}
