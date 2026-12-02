//! `GET /machines/{node}/doctor` and `POST /machines/{node}/doctor/run`.

use super::remote;
use super::report::{self, MachineDoctorView};
use crate::app::AppState;
use crate::error::{ApiError, ErrorCode};
use crate::modules::jobs::JobsError;
use crate::modules::machines::{authorize_node, codes, node_id, Machines};
use crate::modules::nodes::NodesError;
use crate::modules::ssh_install::session::{Credentials, Session};
use crate::modules::ssh_install::{Shell, SshShell, Wrap};
use crate::seams::RequestContext;
use crate::transports::ssh::SshTarget;
use crate::transports::Endpoint;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::{Extension, Json};
use serde::Serialize;
use serde_json::Value;
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

/// A machine's doctor state.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct MachineDoctorState {
    /// `node_…`.
    pub node_id: String,
    /// The latest report, if one was taken.
    pub latest: Option<MachineDoctorView>,
    /// True when the app can run the doctor there.
    pub can_run: bool,
    /// How to get a report when it can't, in plain words.
    pub how: Option<String>,
}

pub(super) fn unavailable(e: impl std::fmt::Display) -> JobsError {
    tracing::error!(error = %e, "doctor request failed");
    ApiError::new(ErrorCode::Unavailable, "The database did not answer.").into()
}

/// How the app reaches a machine's doctor (and its Windows shell, for WSL2 changes).
pub(crate) enum Reach {
    /// This computer.
    Here,
    /// Over SSH; `wsl` as the install found it.
    Ssh {
        host: String,
        port: Option<u16>,
        user: Option<String>,
        wsl: Option<bool>,
    },
    /// Neither.
    None,
}

/// How the app reaches `node`.
pub(crate) async fn reach(m: &Machines, node: Uuid) -> Result<Reach, JobsError> {
    let row: Option<(Option<Value>, bool, Option<Value>)> = sqlx::query_as(
        "SELECT n.endpoint,
                EXISTS (SELECT 1 FROM machine_installs i WHERE i.node_id = n.id
                          AND i.target = 'this_computer' AND i.state = 'SUCCEEDED'),
                (SELECT i.platform FROM machine_installs i WHERE i.node_id = n.id
                   AND i.state = 'SUCCEEDED' ORDER BY i.created_at DESC LIMIT 1)
           FROM compute_nodes n WHERE n.id = $1",
    )
    .bind(node)
    .fetch_optional(m.db.pool())
    .await
    .map_err(unavailable)?;
    let Some((endpoint, here, platform)) = row else {
        return Err(ApiError::new(ErrorCode::NotFound, "No machine with this id exists.").into());
    };
    if here {
        return Ok(Reach::Here);
    }
    let wsl = platform.and_then(|p| p.get("wsl").and_then(Value::as_bool));
    Ok(
        match endpoint.and_then(|e| serde_json::from_value::<Endpoint>(e).ok()) {
            Some(Endpoint::Ssh {
                host, port, user, ..
            }) => Reach::Ssh {
                host,
                port,
                user,
                wsl,
            },
            _ => Reach::None,
        },
    )
}

const NO_REACH: &str =
    "Reconnect the machine to run the Doctor here, or run `mrl-agent doctor` on the machine.";

#[utoipa::path(get, path = "/machines/{node}/doctor", tag = "machines", operation_id = "machines_get_doctor",
    params(("node" = String, Path, description = "`node_…`")),
    responses((status = 200, body = MachineDoctorState),
        (status = 404, description = "No such machine", body = crate::error::Problem)))]
/// A machine's latest Environment Doctor report: what it can do, can't do, and what to install.
pub async fn get_doctor(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Path(node): Path<String>,
) -> Result<Json<MachineDoctorState>, JobsError> {
    let node = node_id(&node)?;
    authorize_node(&state, &m.db, &ctx, "compute.read", node).await?;
    let can_run = !matches!(reach(&m, node).await?, Reach::None)
        || remote::connected(&m.db, node).await.map_err(unavailable)?;
    Ok(Json(MachineDoctorState {
        node_id: mrl_domain::ids::NodeId::from_uuid(node).to_string(),
        latest: report::latest(&m.db, node).await.map_err(unavailable)?,
        can_run,
        how: (!can_run).then(|| NO_REACH.to_owned()),
    }))
}

fn unreachable(detail: impl Into<String>) -> JobsError {
    JobsError::domain(
        codes::DOCTOR_UNREACHABLE,
        StatusCode::SERVICE_UNAVAILABLE,
        detail,
    )
}

/// Runs the agent's doctor over SSH. Tries the wrap the install found, else both.
async fn over_ssh(
    m: &Machines,
    host: &str,
    port: Option<u16>,
    user: Option<&str>,
    wsl: Option<bool>,
) -> Result<report::MachineDoctorReport, JobsError> {
    let target = SshTarget::resolve(host, port, user, m.installer.ssh_config.as_deref());
    let session = Session::open(&target, &m.installer.known_hosts, &Credentials::default())
        .await
        .map_err(|e| unreachable(format!("{} ({})", e.detail, e.code)))?;
    let wraps: &[Wrap] = match wsl {
        Some(true) => &[Wrap::Wsl],
        Some(false) => &[Wrap::Posix],
        None => &[Wrap::Posix, Wrap::Wsl],
    };
    let mut last = String::from("no answer");
    for wrap in wraps {
        let shell = SshShell {
            session: &session,
            wrap: *wrap,
        };
        let out = shell
            .run(
                "b=$HOME/.local/bin/mrl-agent; [ -x $b ] || b=mrl-agent; $b doctor --json",
                None,
                m.installer.command_limit,
            )
            .await;
        match out {
            Ok(o) => {
                let parsed = serde_json::from_str::<Value>(&o.stdout).ok();
                if let Some(r) = parsed.as_ref().and_then(report::from_agent_json) {
                    session.close().await;
                    return Ok(r);
                }
                last = o.last_line();
            }
            Err(e) => last = e.detail,
        }
    }
    session.close().await;
    Err(unreachable(format!(
        "the doctor on {host} did not give a report: {last}"
    )))
}

#[utoipa::path(post, path = "/machines/{node}/doctor/run", tag = "machines", operation_id = "machines_run_doctor",
    params(("node" = String, Path, description = "`node_…`")),
    responses((status = 200, body = MachineDoctorView),
        (status = 404, description = "No such machine", body = crate::error::Problem),
        (status = 503, description = "The doctor couldn't run there (MRL-ENV-332)", body = crate::error::Problem)))]
/// Runs the Environment Doctor on the machine now and
/// saves the report.
pub async fn run_doctor(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Path(node): Path<String>,
) -> Result<Json<MachineDoctorView>, JobsError> {
    let node = node_id(&node)?;
    authorize_node(&state, &m.db, &ctx, "compute.manage", node).await?;
    let (r, source) = match reach(&m, node).await? {
        Reach::Here => {
            let agent =
                m.local_doctor.run().await.map_err(|why| {
                    unreachable(format!("the computer check could not start: {why}"))
                })?;
            let json = serde_json::to_value(&agent).map_err(unavailable)?;
            let r = report::from_agent_json(&json)
                .ok_or_else(|| unreachable("the computer check gave no report"))?;
            (r, "local")
        }
        Reach::Ssh {
            host,
            port,
            user,
            wsl,
        } => (
            over_ssh(&m, &host, port, user.as_deref(), wsl).await?,
            "ssh",
        ),
        Reach::None => return run_remote(&state, &m, &ctx, node).await.map(Json),
    };
    let mut tx = m.db.begin().await?;
    report::save(&mut tx, node, &r, source)
        .await
        .map_err(unavailable)?;
    crate::modules::machines::audit(
        &mut tx,
        &state,
        &ctx,
        "machines.doctor_run",
        &mrl_domain::ids::NodeId::from_uuid(node).to_string(),
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    // Taken just now; read back for the stored time.
    let view = report::latest(&m.db, node)
        .await
        .map_err(unavailable)?
        .ok_or_else(|| unreachable("the report was not saved"))?;
    Ok(Json(view))
}

async fn run_remote(
    state: &AppState,
    m: &Machines,
    ctx: &RequestContext,
    node: Uuid,
) -> Result<MachineDoctorView, JobsError> {
    if !remote::connected(&m.db, node).await.map_err(unavailable)? {
        return Err(unreachable(NO_REACH));
    }
    let mut tx = m.db.begin().await?;
    let id = remote::request(&mut tx, &m.gateway, node)
        .await
        .map_err(|e| match e {
            NodesError::CommandRefused(detail) => unreachable(detail),
            other => unavailable(other),
        })?;
    crate::modules::machines::audit(
        &mut tx,
        state,
        ctx,
        "machines.doctor_run",
        &mrl_domain::ids::NodeId::from_uuid(node).to_string(),
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    tokio::time::timeout(remote::WAIT, async {
        loop {
            if let Some(reply) = remote::answer(&m.db, node, id).await.map_err(unavailable)? {
                return reply.ok_or_else(|| {
                    unreachable("The agent gave no Doctor report. Update the agent and try again.")
                });
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    })
    .await
    .map_err(|_| {
        unreachable("The agent did not answer in time. Check that it is connected and try again.")
    })?
}
