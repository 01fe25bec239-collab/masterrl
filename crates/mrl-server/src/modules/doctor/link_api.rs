//! The Link Doctor's endpoints: start a check between two machines, read one, list recent.

use super::link::{self, LinkCheckRow, LinkResult, NewLinkCheck};
use crate::app::AppState;
use crate::error::{ApiError, ErrorCode};
use crate::modules::jobs::JobsError;
use crate::modules::machines::{audit, authorize_node, codes, node_id, Machines};
use crate::seams::RequestContext;
use crate::transports::ssh::SshTarget;
use crate::transports::Endpoint;
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::{Extension, Json};
use mrl_domain::ids::{NodeId, ProjectId};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::str::FromStr;
use std::sync::Arc;
use time::OffsetDateTime;
use uuid::Uuid;

/// Start a Link Doctor check.
#[derive(Debug, Clone, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub struct LinkCheckRequest {
    /// Machine A (`node_…`): it waits for B.
    pub node_a: String,
    /// Machine B (`node_…`): it connects to A.
    pub node_b: String,
    /// The project the two check jobs belong to (`prj_…`); none: they are machine work
    /// outside any project.
    pub project_id: Option<String>,
    /// Advanced: how B reaches A (name or address). Default: the address the app uses for A.
    pub address: Option<String>,
    /// Use one NVIDIA GPU per machine for an additional NCCL measurement.
    #[serde(default)]
    pub nccl: bool,
}

/// A machine in a check.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct LinkCheckMachine {
    /// `node_…`.
    pub id: String,
    /// Its name.
    pub name: String,
}

/// A Link Doctor check.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct LinkCheckView {
    /// Id.
    pub id: String,
    /// Waits for B.
    pub node_a: LinkCheckMachine,
    /// Connects to A.
    pub node_b: LinkCheckMachine,
    /// How B reaches A.
    pub address: String,
    /// The port it measures (and the ones after it).
    pub port: u16,
    /// `RUNNING`, `DONE`, `REFUSED` (different chips: nothing ran) or `FAILED`.
    pub state: String,
    /// The verdict (findings so far while running).
    pub result: LinkResult,
    /// Machines whose check hasn't started yet.
    pub waiting_for: Vec<String>,
    /// Started.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub created_at: OffsetDateTime,
    /// Finished.
    #[serde(with = "time::serde::rfc3339::option")]
    #[schema(value_type = Option<String>, format = DateTime)]
    pub finished_at: Option<OffsetDateTime>,
}

/// Recent checks.
#[derive(Debug, Clone, PartialEq, Serialize, utoipa::ToSchema)]
pub struct LinkCheckList {
    /// Newest first.
    pub items: Vec<LinkCheckView>,
}

/// `?node=`.
#[derive(Debug, Clone, Deserialize, utoipa::IntoParams)]
#[into_params(parameter_in = Query)]
pub struct LinkCheckFilter {
    /// Only checks with this machine (`node_…`).
    pub node: Option<String>,
}

fn unavailable(e: impl std::fmt::Display) -> JobsError {
    tracing::error!(error = %e, "link check request failed");
    ApiError::new(ErrorCode::Unavailable, "The database did not answer.").into()
}

fn invalid(field: &str, detail: &str) -> JobsError {
    ApiError::validation(vec![crate::error::FieldError::new(
        field,
        ErrorCode::FieldValue,
        detail,
        "",
    )])
    .into()
}

fn missing() -> JobsError {
    JobsError::domain(
        codes::NO_SUCH_LINK_CHECK,
        StatusCode::NOT_FOUND,
        "There is no link check with this id.",
    )
}

/// A name or address B may dial: letters, digits and `.-_`.
fn address_ok(a: &str) -> bool {
    (1..=253).contains(&a.len())
        && a.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b".-_".contains(&b))
}

/// The host in `host:port` (`[v6]:port` too).
fn host_of(address: &str) -> String {
    if let Some(rest) = address.strip_prefix('[') {
        return rest.split(']').next().unwrap_or_default().to_owned();
    }
    match address.rsplit_once(':') {
        Some((h, p)) if p.parse::<u16>().is_ok() && !h.contains(':') => h.to_owned(),
        _ => address.to_owned(),
    }
}

/// How B reaches A by default: the host the app dials A at, else A's name.
async fn default_address(m: &Machines, node: Uuid) -> Result<String, JobsError> {
    let (endpoint, hostname): (Option<Value>, String) =
        sqlx::query_as("SELECT endpoint, hostname FROM compute_nodes WHERE id = $1")
            .bind(node)
            .fetch_one(m.db.pool())
            .await
            .map_err(unavailable)?;
    Ok(
        match endpoint.and_then(|e| serde_json::from_value::<Endpoint>(e).ok()) {
            Some(Endpoint::Ssh {
                host, port, user, ..
            }) => {
                SshTarget::resolve(
                    &host,
                    port,
                    user.as_deref(),
                    m.installer.ssh_config.as_deref(),
                )
                .hostname
            }
            Some(Endpoint::Direct { address } | Endpoint::Tailscale { address }) => {
                host_of(&address)
            }
            _ => hostname,
        },
    )
}

async fn view(m: &Machines, row: LinkCheckRow) -> Result<LinkCheckView, JobsError> {
    let mut conn = m.db.pool().acquire().await.map_err(unavailable)?;
    let a = link::facts(&mut conn, row.node_a)
        .await
        .map_err(unavailable)?
        .unwrap_or_default();
    let b = link::facts(&mut conn, row.node_b)
        .await
        .map_err(unavailable)?
        .unwrap_or_default();
    let mut waiting_for = Vec::new();
    if row.state == "RUNNING" {
        for (job, name) in [(row.job_a, &a.name), (row.job_b, &b.name)] {
            let st: Option<String> = sqlx::query_scalar("SELECT state FROM jobs WHERE id = $1")
                .bind(job)
                .fetch_optional(&mut *conn)
                .await
                .map_err(unavailable)?;
            if matches!(
                st.as_deref(),
                Some("CREATED" | "VALIDATING" | "QUEUED" | "ALLOCATING")
            ) {
                waiting_for.push(name.clone());
            }
        }
    }
    Ok(LinkCheckView {
        id: row.id.to_string(),
        node_a: LinkCheckMachine {
            id: NodeId::from_uuid(row.node_a).to_string(),
            name: a.name,
        },
        node_b: LinkCheckMachine {
            id: NodeId::from_uuid(row.node_b).to_string(),
            name: b.name,
        },
        address: row.address,
        port: u16::try_from(row.port).unwrap_or_default(),
        state: row.state,
        result: serde_json::from_value(row.result).unwrap_or_default(),
        waiting_for,
        created_at: row.created_at,
        finished_at: row.finished_at,
    })
}

async fn reconciled(m: &Machines, row: LinkCheckRow) -> Result<LinkCheckRow, JobsError> {
    if row.state != "RUNNING" {
        return Ok(row);
    }
    let mut tx = m.db.begin().await.map_err(unavailable)?;
    let now = link::reconcile(&mut tx, row.id)
        .await
        .map_err(unavailable)?;
    tx.commit().await.map_err(unavailable)?;
    Ok(now.unwrap_or(row))
}

/// True when the caller may read both machines (a hidden one hides the check).
async fn visible(
    state: &AppState,
    m: &Machines,
    ctx: &RequestContext,
    row: &LinkCheckRow,
) -> Result<bool, JobsError> {
    for node in [row.node_a, row.node_b] {
        match authorize_node(state, &m.db, ctx, "compute.read", node).await {
            Ok(_) => {}
            Err(e) if e.code == ErrorCode::NotFound => return Ok(false),
            Err(e) => return Err(e.into()),
        }
    }
    if !row.project_id.is_nil() {
        let project = ProjectId::from_uuid(row.project_id);
        let resource = crate::seams::Resource {
            project: Some(project.to_string()),
            org: row.org_id.and_then(crate::modules::jobs::scope::org_text),
            ..crate::seams::Resource::kind("project")
        };
        return crate::modules::jobs::scope::allowed(state, ctx, "runs.read", &resource)
            .await
            .map_err(unavailable);
    }
    Ok(true)
}

#[utoipa::path(post, path = "/machines/link-checks", tag = "machines", operation_id = "machines_start_link_check",
    request_body = LinkCheckRequest,
    responses((status = 201, description = "Started, or refused (different chips) with the reason", body = LinkCheckView),
        (status = 404, description = "No such machine or project", body = crate::error::Problem),
        (status = 409, description = "A check is already running on one of the machines", body = crate::error::Problem),
        (status = 422, description = "Invalid request", body = crate::error::Problem)))]
/// Starts the Link Doctor between two machines: checks what they reported, then runs one
/// measuring job on each (A waits, B connects). Different kinds of chips are refused at once,
/// with the reason and what to do instead.
pub async fn start_link_check(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Json(req): Json<LinkCheckRequest>,
) -> Result<(StatusCode, Json<LinkCheckView>), JobsError> {
    let a = node_id(&req.node_a)?;
    let b = node_id(&req.node_b)?;
    if a == b {
        return Err(invalid("/node_b", "Pick two different machines."));
    }
    let org_a = authorize_node(&state, &m.db, &ctx, "compute.manage", a).await?;
    let org_b = authorize_node(&state, &m.db, &ctx, "compute.manage", b).await?;
    let tenant = crate::modules::jobs::scope::tenant(&ctx)?;
    if matches!((org_a, org_b), (Some(a), Some(b)) if a != b)
        || (!tenant.is_nil()
            && [org_a, org_b]
                .into_iter()
                .flatten()
                .any(|org| org != tenant))
    {
        return Err(missing());
    }
    let (job_org, project) = match req.project_id.as_deref() {
        // Machine work outside any project: the machines' org (or the caller's), no project.
        None => (org_a.or(org_b).unwrap_or(tenant), Uuid::nil()),
        Some(text) => {
            let project = ProjectId::from_str(text)
                .map_err(|_| invalid("/project_id", "This isn't a project id."))?
                .as_uuid();
            let project_org: Option<Uuid> = sqlx::query_scalar(
                "SELECT org_id FROM projects WHERE id = $1 AND deleted_at IS NULL",
            )
            .bind(project)
            .fetch_optional(m.db.pool())
            .await
            .map_err(unavailable)?;
            // The jobs belong to the project: it must be the caller's and the machines' org.
            let job_org = project_org
                .filter(|o| {
                    *o == tenant && [org_a, org_b].iter().all(|n| n.is_none_or(|n| n == *o))
                })
                .ok_or_else(|| JobsError::not_found("project"))?;
            crate::modules::jobs::scope::authorize(
                &state,
                &ctx,
                "runs.submit",
                &crate::modules::jobs::scope::resource(
                    "project",
                    Some(text.to_owned()),
                    job_org,
                    project,
                ),
            )
            .await?;
            (job_org, project)
        }
    };
    let address = match req
        .address
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(a) if address_ok(a) => a.to_owned(),
        Some(_) => return Err(invalid(
            "/address",
            "Use the other machine's name or IPv4 address, like 192.168.1.20 or laptop-a.local.",
        )),
        None => default_address(&m, a).await?,
    };
    if !address_ok(&address) {
        return Err(invalid(
            "/address",
            "The app has no address for machine A that B can dial. Enter one under Advanced.",
        ));
    }
    let port = m.config.link_check_port;
    let id = Uuid::now_v7();
    let mut tx = m.db.begin().await.map_err(unavailable)?;
    // One check per machine at a time: lock both machines (in a fixed order), then look.
    sqlx::query("SELECT id FROM compute_nodes WHERE id IN ($1, $2) ORDER BY id FOR UPDATE")
        .bind(a)
        .bind(b)
        .fetch_all(&mut *tx)
        .await
        .map_err(unavailable)?;
    for running in link::running_with(&mut tx, a, b)
        .await
        .map_err(unavailable)?
    {
        let still = link::reconcile(&mut tx, running)
            .await
            .map_err(unavailable)?;
        if still.is_some_and(|r| r.state == "RUNNING")
            || link::has_live_jobs(&mut tx, running)
                .await
                .map_err(unavailable)?
        {
            return Err(JobsError::domain(
                codes::LINK_CHECK_BUSY,
                StatusCode::CONFLICT,
                "A link check is already running on one of these machines. Wait for it to finish, then run this one.",
            ));
        }
    }
    let fa = link::facts(&mut tx, a)
        .await
        .map_err(unavailable)?
        .unwrap_or_default();
    let fb = link::facts(&mut tx, b)
        .await
        .map_err(unavailable)?
        .unwrap_or_default();
    if req.nccl && (fa.family != "nvidia" || fb.family != "nvidia") {
        return Err(invalid(
            "/nccl",
            "Choose two NVIDIA machines for the GPU check.",
        ));
    }
    let findings = link::evaluate_machines(&fa, &fb, port);
    let refused = findings.iter().any(|f| f.code == "MRL-LINK-001");
    let mut new = NewLinkCheck {
        id,
        org_id: crate::modules::jobs::scope::org_text(job_org).map(|_| job_org),
        project_id: project,
        node_a: a,
        node_b: b,
        address: address.clone(),
        port,
        state: if refused { "REFUSED" } else { "RUNNING" },
        jobs: None,
        result: LinkResult {
            alternatives: if refused {
                link::alternatives(&fa, &fb)
            } else {
                Vec::new()
            },
            findings,
            ..LinkResult::default()
        },
        created_by: ctx.principal.id.clone(),
    };
    if !refused {
        let session = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
        let (mut in_a, mut in_b) =
            link::inputs(&session, &address, port, m.config.link_check_seconds);
        if req.nccl {
            in_a["nccl"] = json!(true);
            in_b["nccl"] = json!(true);
        }
        let mut jobs = Vec::new();
        for (node, inputs) in [(a, in_a), (b, in_b)] {
            let row = crate::modules::builtin::submit(
                &mut tx,
                crate::modules::builtin::BuiltinJob {
                    org_id: job_org,
                    project_id: project,
                    kind: link::KIND.to_owned(),
                    task: link::TASK.to_owned(),
                    inputs,
                    files: Vec::new(),
                    subject: json!({"kind": "link_check", "link_check_id": id.to_string(),
                                    "node_id": NodeId::from_uuid(node).to_string()}),
                    created_by: ctx.principal.id.clone(),
                    grants: Vec::new(),
                    node_id: Some(node),
                },
            )
            .await?;
            jobs.push(row.id);
        }
        new.jobs = Some((jobs[0], jobs[1]));
    }
    link::insert(&mut tx, &new).await.map_err(unavailable)?;
    audit(
        &mut tx,
        &state,
        &ctx,
        "machines.link_check",
        &id.to_string(),
    )
    .await?;
    tx.commit().await.map_err(unavailable)?;
    let row = link::get(&m.db, id)
        .await
        .map_err(unavailable)?
        .ok_or_else(missing)?;
    Ok((StatusCode::CREATED, Json(view(&m, row).await?)))
}

#[utoipa::path(get, path = "/machines/link-checks/{check}", tag = "machines", operation_id = "machines_get_link_check",
    params(("check" = String, Path, description = "The check's id")),
    responses((status = 200, body = LinkCheckView),
        (status = 404, description = "No such check", body = crate::error::Problem)))]
/// A Link Doctor check: its state, measurements and findings with their fixes.
pub async fn get_link_check(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Path(check): Path<String>,
) -> Result<Json<LinkCheckView>, JobsError> {
    let id = Uuid::from_str(&check).map_err(|_| missing())?;
    let row = link::get(&m.db, id)
        .await
        .map_err(unavailable)?
        .ok_or_else(missing)?;
    if !visible(&state, &m, &ctx, &row).await? {
        return Err(missing());
    }
    let row = reconciled(&m, row).await?;
    Ok(Json(view(&m, row).await?))
}

#[utoipa::path(get, path = "/machines/link-checks", tag = "machines", operation_id = "machines_list_link_checks",
    params(LinkCheckFilter),
    responses((status = 200, body = LinkCheckList)))]
/// The latest Link Doctor checks (50), newest first; only those whose machines you can see.
pub async fn list_link_checks(
    State(state): State<AppState>,
    Extension(m): Extension<Arc<Machines>>,
    ctx: RequestContext,
    Query(f): Query<LinkCheckFilter>,
) -> Result<Json<LinkCheckList>, JobsError> {
    let node = match f.node.as_deref() {
        Some(n) => {
            let n = node_id(n)?;
            authorize_node(&state, &m.db, &ctx, "compute.read", n).await?;
            Some(n)
        }
        None => {
            crate::modules::machines::authorize_any(&state, &ctx, "compute.read").await?;
            None
        }
    };
    let mut items = Vec::new();
    for row in link::recent(&m.db, node, 50).await.map_err(unavailable)? {
        if visible(&state, &m, &ctx, &row).await? {
            let row = reconciled(&m, row).await?;
            items.push(view(&m, row).await?);
        }
    }
    Ok(Json(LinkCheckList { items }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_are_names_or_ips_only() {
        for ok in ["192.168.1.20", "laptop-a.local", "100.64.0.2"] {
            assert!(address_ok(ok), "{ok}");
        }
        for bad in [
            "",
            "fe80::1%en0",
            "[::1]",
            "a b",
            "a;rm -rf",
            "$(id)",
            "a/b",
            &"x".repeat(254),
        ] {
            assert!(!address_ok(bad), "{bad}");
        }
        assert_eq!(host_of("10.0.0.2:7443"), "10.0.0.2");
        assert_eq!(host_of("[fe80::1]:7443"), "fe80::1");
        assert_eq!(host_of("laptop.tail1.ts.net:7443"), "laptop.tail1.ts.net");
        assert_eq!(host_of("fe80::1"), "fe80::1");
    }
}
