use crate::{
    db::{Db, Tx},
    error::{ApiError, ErrorCode},
    modules::{
        audit,
        auth::Caller,
        jobs::{scope, JobsError},
        quotas::TeamLimits,
        tenancy, usage,
    },
    seams::{AuditOutcome, PrincipalKind, RequestContext, Resource},
    AppState, Mode,
};
use axum::{
    extract::{Path, State},
    http::StatusCode,
    Extension, Json,
};
use base64::{engine::general_purpose::URL_SAFE_NO_PAD as URL64, Engine};
use hmac::{Hmac, KeyInit, Mac};
use mrl_domain::{
    errors::ErrorFamily,
    ids::{NodeId, OrgId, UserId},
    rbac::Role,
};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use time::OffsetDateTime;
use utoipa::ToSchema;
use uuid::Uuid;

pub(super) fn bad(detail: &str) -> JobsError {
    ApiError::new(ErrorCode::FieldValue, detail).into()
}
pub(super) fn forbidden() -> JobsError {
    ApiError::new(
        ErrorCode::Forbidden,
        "Only a signed-in team member with this permission can do that.",
    )
    .into()
}
pub(super) fn invalid() -> JobsError {
    match mrl_domain::errors::ErrorCode::new(ErrorFamily::Auth, 431) {
        Some(c) => JobsError::domain(
            c,
            StatusCode::UNPROCESSABLE_ENTITY,
            "Ask the owner for a new invite. This one cannot be used.",
        ),
        None => bad("Check the invite and try again."),
    }
}
pub(super) async fn record(
    tx: &mut Tx,
    state: &AppState,
    ctx: &RequestContext,
    org: OrgId,
    action: &str,
    target: &str,
) -> Result<(), JobsError> {
    state
        .seams
        .audit
        .record_in(
            tx,
            audit::event(
                state.seams.clock.now(),
                &ctx.principal.id,
                Some(&org.to_string()),
                action,
                target,
                AuditOutcome::Success,
                &ctx.trace_id,
            ),
        )
        .await?;
    Ok(())
}
fn human(ctx: &RequestContext) -> Result<UserId, JobsError> {
    if ctx.principal.kind != PrincipalKind::User {
        return Err(forbidden());
    }
    ctx.principal.id.parse().map_err(|_| forbidden())
}
// Serialize permission checks with role changes. Every action rechecks the live binding.
pub(super) async fn begin(
    db: &Db,
    state: &AppState,
    ctx: &RequestContext,
    id: &str,
    action: &str,
) -> Result<(OrgId, UserId, Tx), JobsError> {
    let org: OrgId = scope::parse_id(id, "team")?;
    if state.config.server.mode != Mode::Team {
        return Err(JobsError::not_found("team"));
    }
    state
        .authorize(
            ctx,
            action,
            &Resource {
                org: Some(org.to_string()),
                ..Resource::kind("team")
            },
        )
        .await?;
    let user = human(ctx)?;
    let allowed = tenancy::roles_allowing(tenancy::action_from_str(action).ok_or_else(forbidden)?);
    let mut tx = db.begin().await?;
    sqlx::query(
        "SELECT org_id FROM team_settings WHERE org_id=$1 AND deleted_at IS NULL FOR UPDATE",
    )
    .bind(org.as_uuid())
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(|| JobsError::not_found("team"))?;
    // The binding can change between authorization and acquiring the team lock.
    let authorized: Option<bool> = sqlx::query_scalar(
        "SELECT bool_or(b.role=ANY($3)) FROM role_bindings b JOIN users u ON u.id=b.principal_id
         WHERE b.org_id=$1 AND b.principal_id=$2 AND b.principal_kind='user'
         AND b.scope_kind='org' AND u.status='active'",
    )
    .bind(org.as_uuid())
    .bind(user.as_uuid())
    .bind(allowed)
    .fetch_one(&mut *tx)
    .await?;
    match authorized {
        None => return Err(JobsError::not_found("team")),
        Some(false) => return Err(forbidden()),
        Some(true) => {}
    }
    Ok((org, user, tx))
}

#[derive(Serialize, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct TeamJoin {
    pub address: String,
    /// Omit to reopen an existing membership after a lost reply.
    pub invite: Option<String>,
}
#[derive(Serialize, Deserialize, ToSchema)]
pub(super) struct TeamIdentity {
    pub org: String,
    pub name: String,
    pub address: String,
    pub role: String,
    pub user: String,
}
#[derive(Serialize, Deserialize, ToSchema)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum TeamChange {
    Delete {
        revision: i64,
    },
    Invite {
        role: String,
        hours: u32,
    },
    Member {
        user: String,
        role: Option<String>,
        limits: Option<TeamLimits>,
        revision: i64,
    },
    Settings {
        preemption: bool,
        personal: Vec<String>,
        transport: String,
        revision: i64,
    },
}
#[derive(Default, Serialize, Deserialize, ToSchema)]
pub(super) struct TeamReply {
    pub invite: Option<String>,
    pub identity: Option<TeamIdentity>,
    pub overview: Option<TeamOverview>,
    pub history: Option<TeamHistory>,
}
#[derive(Serialize, Deserialize, ToSchema)]
pub(super) struct TeamMember {
    user: String,
    name: String,
    role: String,
    limits: Option<TeamLimits>,
}
#[derive(Serialize, Deserialize, ToSchema)]
pub(super) struct TeamMachine {
    id: String,
    name: String,
    status: String,
}
#[derive(Serialize, Deserialize, ToSchema)]
pub(super) struct TeamOverview {
    revision: i64,
    preemption: bool,
    transport: String,
    personal: Vec<String>,
    members: Vec<TeamMember>,
    machines: Vec<TeamMachine>,
    queue: Vec<usage::TeamWaiting>,
    usage: Vec<usage::TeamUsage>,
}
#[derive(Serialize, Deserialize, ToSchema)]
pub(super) struct TeamHistory {
    project: Option<super::projects::TeamProject>,
    next: Option<String>,
}
fn role(s: &str) -> Result<Role, JobsError> {
    Role::ALL
        .into_iter()
        .find(|r| r.is_human() && r.as_str() == s)
        .ok_or_else(|| bad("Choose a human team role."))
}
fn signature(key: &[u8], body: &str) -> Result<Hmac<Sha256>, JobsError> {
    let mut mac = <Hmac<Sha256> as KeyInit>::new_from_slice(key).map_err(|_| invalid())?;
    mac.update(body.as_bytes());
    Ok(mac)
}

#[derive(Serialize, Deserialize)]
struct Invite {
    id: String,
    org: String,
    address: String,
    role: String,
    expires: i64,
}
impl Invite {
    fn sign(&self, key: &[u8]) -> Result<String, JobsError> {
        let body = URL64.encode(serde_json::to_vec(self).map_err(|_| invalid())?);
        let tag = URL64.encode(signature(key, &body)?.finalize().into_bytes());
        Ok(format!("masterrl://team/join?invite={body}.{tag}"))
    }
    fn verify(raw: &str, key: &[u8]) -> Result<Self, JobsError> {
        if raw.len() > 1024 {
            return Err(invalid());
        }
        let (body, tag) = raw.split_once('.').ok_or_else(invalid)?;
        signature(key, body)?
            .verify_slice(&URL64.decode(tag).map_err(|_| invalid())?)
            .map_err(|_| invalid())?;
        serde_json::from_slice(&URL64.decode(body).map_err(|_| invalid())?).map_err(|_| invalid())
    }
}

#[utoipa::path(post,path="/team/join",tag="team",operation_id="team_join",request_body=TeamJoin,responses((status=200,body=TeamIdentity,description="Your membership"),(status=422,description="Request a fresh invite")))]
pub(super) async fn join(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    Caller(ctx): Caller,
    Json(b): Json<TeamJoin>,
) -> Result<Json<TeamIdentity>, JobsError> {
    state
        .authorize(&ctx, "auth.session", &Resource::kind("team"))
        .await?;
    let user = human(&ctx)?;
    if state.config.server.mode != Mode::Team {
        return Err(invalid());
    }
    let mut tx = db.begin().await?;
    let (id,name,key):(Uuid,String,Vec<u8>)=sqlx::query_as("SELECT s.org_id,o.name,s.signing_key FROM team_settings s JOIN organizations o ON o.id=s.org_id WHERE s.address=$1 AND s.deleted_at IS NULL FOR UPDATE OF s")
        .bind(&b.address).fetch_optional(&mut *tx).await?.ok_or_else(invalid)?;
    let org = OrgId::from_uuid(id);
    let current:Option<String>=sqlx::query_scalar("SELECT role FROM role_bindings WHERE principal_kind='user' AND principal_id=$1 AND org_id=$2 AND scope_kind='org' ORDER BY created_at LIMIT 1")
        .bind(user.as_uuid()).bind(id).fetch_optional(&mut *tx).await?;
    let membership = if let Some(raw) = b.invite {
        let c = Invite::verify(&raw, &key)?;
        if c.address != b.address || c.org != org.to_string() || current.is_some() {
            return Err(invalid());
        }
        let invite = Uuid::parse_str(&c.id).map_err(|_| invalid())?;
        let redeemed=sqlx::query("UPDATE team_invites i SET used_by=$1 WHERE id=$2 AND org_id=$3 AND used_by IS NULL AND NOT withdrawn
            AND expires_at=to_timestamp($4) AND expires_at>clock_timestamp()
            AND EXISTS(SELECT FROM role_bindings r WHERE r.org_id=i.org_id AND r.scope_kind='org' AND r.principal_id=i.issuer AND r.principal_kind='user' AND r.role='owner')")
            .bind(user.as_uuid()).bind(invite).bind(id).bind(c.expires as f64).execute(&mut *tx).await?;
        if redeemed.rows_affected() != 1 {
            return Err(invalid());
        }
        tenancy::bind_role(&mut tx, org, user, role(&c.role)?, tenancy::Scope::Org).await?;
        sqlx::query("UPDATE team_settings SET revision=revision+1 WHERE org_id=$1")
            .bind(id)
            .execute(&mut *tx)
            .await?;
        record(&mut tx, &state, &ctx, org, "team.join", &user.to_string()).await?;
        c.role
    } else {
        current.ok_or_else(|| JobsError::not_found("membership"))?
    };
    tx.commit().await?;
    Ok(Json(TeamIdentity {
        org: org.to_string(),
        name,
        address: b.address,
        role: membership,
        user: user.to_string(),
    }))
}

async fn machines(tx: &mut Tx, org: Uuid, ids: &[String]) -> Result<Vec<Uuid>, JobsError> {
    if ids.len() > 1024 {
        return Err(bad("Choose up to 1024 machines."));
    }
    let ids = ids
        .iter()
        .map(|v| scope::parse_id::<NodeId>(v, "machine").map(|n| n.as_uuid()))
        .collect::<Result<Vec<_>, _>>()?;
    let count:i64=sqlx::query_scalar("SELECT count(*) FROM compute_nodes n JOIN compute_pools p ON n.pool_id=p.id WHERE p.org_id=$1 AND n.id=ANY($2)")
        .bind(org).bind(&ids).fetch_one(&mut **tx).await?;
    if count != ids.len() as i64 {
        return Err(JobsError::not_found("machine"));
    }
    Ok(ids)
}
async fn revision(tx: &mut Tx, org: Uuid, expected: i64) -> Result<(), JobsError> {
    if sqlx::query("UPDATE team_settings SET revision=revision+1 WHERE org_id=$1 AND revision=$2")
        .bind(org)
        .bind(expected)
        .execute(&mut **tx)
        .await?
        .rows_affected()
        == 0
    {
        return Err(JobsError::changed("team"));
    }
    Ok(())
}
#[utoipa::path(post,path="/team/{org}/manage",tag="team",operation_id="team_manage",params(("org"=String,Path,description="Team organization")),request_body=TeamChange,responses((status=200,body=TeamReply,description="Updated team or single-use invite")))]
pub(super) async fn manage(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    Caller(ctx): Caller,
    Path(id): Path<String>,
    Json(change): Json<TeamChange>,
) -> Result<Json<TeamReply>, JobsError> {
    let permission = if matches!(change, TeamChange::Delete { .. }) {
        "tenancy.manage_org"
    } else {
        "tenancy.manage_members"
    };
    let (org, actor, mut tx) = begin(&db, &state, &ctx, &id, permission).await?;
    let o = org.as_uuid();
    let mut reply = TeamReply::default();
    match change {
        TeamChange::Delete { revision: v } => {
            revision(&mut tx, o, v).await?;
            sqlx::query(
                "UPDATE team_settings SET deleted_at=now(), preemption=false WHERE org_id=$1",
            )
            .bind(o)
            .execute(&mut *tx)
            .await?;
            sqlx::query("UPDATE team_invites SET withdrawn=true WHERE org_id=$1")
                .bind(o)
                .execute(&mut *tx)
                .await?;
            sqlx::query("DELETE FROM role_bindings WHERE org_id=$1")
                .bind(o)
                .execute(&mut *tx)
                .await?;
            sqlx::query(
                "UPDATE projects SET deleted_at=now() WHERE org_id=$1 AND deleted_at IS NULL",
            )
            .bind(o)
            .execute(&mut *tx)
            .await?;
            sqlx::query(
                "UPDATE workspaces SET deleted_at=now() WHERE org_id=$1 AND deleted_at IS NULL",
            )
            .bind(o)
            .execute(&mut *tx)
            .await?;
            record(&mut tx, &state, &ctx, org, "team.delete", &id).await?;
        }
        TeamChange::Invite { role: r, hours } => {
            let role = role(&r)?;
            if role == Role::Owner || !(1..=168).contains(&hours) {
                return Err(bad(
                    "Choose a non-owner role and an expiry between 1 and 168 hours.",
                ));
            }
            let (address, key): (String, Vec<u8>) =
                sqlx::query_as("SELECT address,signing_key FROM team_settings WHERE org_id=$1")
                    .bind(o)
                    .fetch_one(&mut *tx)
                    .await?;
            let token = Uuid::new_v4();
            let expires = OffsetDateTime::now_utc().unix_timestamp() + i64::from(hours) * 3600;
            sqlx::query("INSERT INTO team_invites(id,org_id,issuer,expires_at) VALUES($1,$2,$3,to_timestamp($4))")
                .bind(token).bind(o).bind(actor.as_uuid()).bind(expires as f64).execute(&mut *tx).await?;
            reply.invite = Some(
                Invite {
                    id: token.to_string(),
                    org: id,
                    address,
                    role: r,
                    expires,
                }
                .sign(&key)?,
            );
            record(
                &mut tx,
                &state,
                &ctx,
                org,
                "team.invite",
                &format!("{token}/{role}"),
            )
            .await?;
        }
        TeamChange::Member {
            user,
            role: r,
            limits,
            revision: v,
        } => {
            let target: UserId = scope::parse_id(&user, "member")?;
            revision(&mut tx, o, v).await?;
            let u = target.as_uuid();
            let current: String = sqlx::query_scalar(
                "SELECT role FROM role_bindings WHERE org_id=$1 AND principal_kind='user'
                 AND principal_id=$2 AND scope_kind='org' ORDER BY created_at LIMIT 1",
            )
            .bind(o)
            .bind(u)
            .fetch_optional(&mut *tx)
            .await?
            .ok_or_else(|| JobsError::not_found("member"))?;
            if r.as_deref() != Some(&current) {
                if target == actor {
                    return Err(bad("Ask another owner to change your role."));
                }
                sqlx::query("DELETE FROM role_bindings WHERE org_id=$1 AND principal_kind='user' AND principal_id=$2")
                    .bind(o).bind(u).execute(&mut *tx).await?;
                sqlx::query("UPDATE team_invites SET withdrawn=true WHERE org_id=$1 AND issuer=$2 AND used_by IS NULL")
                    .bind(o).bind(u).execute(&mut *tx).await?;
                if let Some(role_name) = &r {
                    tenancy::bind_role(&mut tx, org, target, role(role_name)?, tenancy::Scope::Org)
                        .await?;
                }
            }
            sqlx::query("DELETE FROM team_limits WHERE org_id=$1 AND user_id=$2")
                .bind(o)
                .bind(u)
                .execute(&mut *tx)
                .await?;
            if let Some(l) = limits {
                if r.is_none() {
                    return Err(bad("Choose a role to set member limits."));
                }
                let allowed = machines(&mut tx, o, &l.machines).await?;
                l.store(&mut tx, o, u, &allowed).await?;
            }
            record(
                &mut tx,
                &state,
                &ctx,
                org,
                if r.is_some() {
                    "team.member"
                } else {
                    "team.revoke"
                },
                &user,
            )
            .await?;
        }
        TeamChange::Settings {
            preemption,
            personal,
            transport,
            revision: v,
        } => {
            if !super::transport(&transport) {
                return Err(bad("Choose LAN, SSH, Tailscale or Cloudflare Tunnel."));
            }
            revision(&mut tx, o, v).await?;
            let ids = machines(&mut tx, o, &personal).await?;
            sqlx::query(
                "UPDATE team_settings SET preemption=$2,personal=$3,transport=$4 WHERE org_id=$1",
            )
            .bind(o)
            .bind(preemption)
            .bind(ids)
            .bind(transport)
            .execute(&mut *tx)
            .await?;
            record(&mut tx, &state, &ctx, org, "team.settings", &id).await?;
        }
    }
    tx.commit().await?;
    Ok(Json(reply))
}
pub(super) fn nodes(ids: Vec<Uuid>) -> Vec<String> {
    ids.into_iter()
        .map(|n| NodeId::from_uuid(n).to_string())
        .collect()
}
#[utoipa::path(get,path="/team/{org}/overview",tag="team",operation_id="team_overview",params(("org"=String,Path,description="Team organization")),responses((status=200,body=TeamOverview,description="Members, machines, queue and GPU hours")))]
pub(super) async fn overview(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    Caller(ctx): Caller,
    Path(id): Path<String>,
) -> Result<Json<TeamOverview>, JobsError> {
    let (org, _, mut tx) = begin(&db, &state, &ctx, &id, "tenancy.read").await?;
    let o = org.as_uuid();
    let (revision, preemption, transport, personal): (i64, bool, String, Vec<Uuid>) =
        sqlx::query_as(
            "SELECT revision,preemption,transport,personal FROM team_settings WHERE org_id=$1",
        )
        .bind(o)
        .fetch_one(&mut *tx)
        .await?;
    let rows=sqlx::query_as::<_,(Uuid,String,String,Option<i32>,Option<i32>,Option<i64>,Option<Vec<Uuid>>,Option<bool>)>(
        "SELECT u.id,u.display_name,r.role,l.max_gpus,l.max_queued,l.max_seconds,l.machines,l.high
         FROM role_bindings r JOIN users u ON u.id=r.principal_id LEFT JOIN team_limits l ON l.org_id=r.org_id AND l.user_id=u.id
         WHERE r.org_id=$1 AND r.scope_kind='org' AND r.principal_kind='user' ORDER BY u.display_name,u.id")
        .bind(o).fetch_all(&mut *tx).await?;
    let members = rows
        .into_iter()
        .map(|(u, name, role, g, q, s, m, h)| TeamMember {
            user: UserId::from_uuid(u).to_string(),
            name,
            role,
            limits: g.map(|max_gpus| TeamLimits {
                max_gpus,
                max_queued: q.unwrap_or_default(),
                max_seconds: s.unwrap_or_default(),
                machines: nodes(m.unwrap_or_default()),
                high: h.unwrap_or_default(),
            }),
        })
        .collect();
    let machines=sqlx::query_as::<_,(Uuid,String,String)>("SELECT n.id,n.hostname,n.status FROM compute_nodes n JOIN compute_pools p ON p.id=n.pool_id WHERE p.org_id=$1 ORDER BY n.hostname,n.id")
        .bind(o).fetch_all(&mut *tx).await?.into_iter().map(|(n,name,status)|TeamMachine{id:NodeId::from_uuid(n).to_string(),name,status}).collect();
    let queue = usage::queue(&mut tx, o).await?;
    let usage = usage::totals(&mut tx, o).await?;
    record(&mut tx, &state, &ctx, org, "team.overview", &id).await?;
    tx.commit().await?;
    Ok(Json(TeamOverview {
        revision,
        preemption,
        transport,
        personal: nodes(personal),
        members,
        machines,
        queue,
        usage,
    }))
}

#[derive(Deserialize, utoipa::IntoParams)]
#[into_params(parameter_in=Query)]
pub(super) struct HistoryParams {
    after: Option<String>,
}

// One project per page. Each project was itself accepted in a bounded import request.
#[utoipa::path(get,path="/team/{org}/history",tag="team",operation_id="team_history",params(("org"=String,Path,description="Team organization"),HistoryParams),responses((status=200,body=TeamHistory,description="One imported project and its run history")))]
pub(super) async fn history(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    Caller(ctx): Caller,
    Path(id): Path<String>,
    axum::extract::Query(query): axum::extract::Query<HistoryParams>,
) -> Result<Json<TeamHistory>, JobsError> {
    use mrl_domain::ids::ProjectId;
    let (org, _, mut tx) = begin(&db, &state, &ctx, &id, "tenancy.read").await?;
    let after = query
        .after
        .filter(|value| !value.is_empty())
        .map(|s| scope::parse_id::<ProjectId>(&s, "project").map(|p| p.as_uuid()))
        .transpose()?;
    let row = sqlx::query_as::<_, (Uuid, sqlx::types::Json<super::projects::TeamProject>, bool)>(
        "SELECT i.project_id,i.lineage,lead(i.project_id) OVER(ORDER BY i.project_id) IS NOT NULL
         FROM team_imports i JOIN projects p ON p.id=i.project_id AND p.org_id=i.org_id
         WHERE i.org_id=$1 AND p.deleted_at IS NULL AND ($2::uuid IS NULL OR i.project_id>$2)
         ORDER BY i.project_id LIMIT 1",
    )
    .bind(org.as_uuid())
    .bind(after)
    .fetch_optional(&mut *tx)
    .await?;
    record(&mut tx, &state, &ctx, org, "team.history", &id).await?;
    tx.commit().await?;
    let next = row
        .as_ref()
        .and_then(|(p, _, more)| more.then(|| ProjectId::from_uuid(*p).to_string()));
    Ok(Json(TeamHistory {
        project: row.map(|(_, p, _)| p.0),
        next,
    }))
}
