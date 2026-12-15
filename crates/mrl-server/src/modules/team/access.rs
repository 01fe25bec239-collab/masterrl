//! A stream or transfer lives only as long as the binding that authorized it.
use crate::{
    db::Db,
    modules::{
        artifacts::{self, Error},
        tenancy,
    },
    seams::{AuditEvent, AuditOutcome, Principal, PrincipalKind, RequestContext, Seams},
};
use mrl_domain::ids::{OrgId, UserId};
use mrl_storage::{StorageError, TicketClaims, TicketMethod, TransferTicket};
use sha2::{Digest, Sha256};
use time::OffsetDateTime;
use uuid::Uuid;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Membership {
    binding: Uuid,
    user: Uuid,
}
impl Membership {
    pub(crate) fn org(text: &str) -> Option<Uuid> {
        text.parse::<OrgId>()
            .ok()
            .map(|o| o.as_uuid())
            .or_else(|| text.parse().ok())
    }

    // The binding is an immutable grant ID. Bracket the original RBAC check with
    // the same ID so a concurrent change can only deny this request, never rebind it.
    pub(crate) async fn authorize<T, E>(
        db: &Db,
        ctx: &RequestContext,
        org: Option<Uuid>,
        check: impl std::future::Future<Output = Result<T, E>>,
    ) -> Result<(T, Option<Self>), E>
    where
        E: From<crate::db::DbError> + From<crate::error::ApiError>,
    {
        // Match tenancy::Rbac for a platform pool with no resource org.
        let org = org.or_else(|| ctx.org.as_deref().and_then(Self::org));
        let member = Self::capture(db, &ctx.principal, org).await?;
        let value = check.await?;
        if !Self::permits(db, member).await {
            return Err(crate::error::ApiError::new(
                crate::error::ErrorCode::Forbidden,
                "Your team access changed. Open the team again.",
            )
            .into());
        }
        Ok((value, member))
    }

    async fn capture(
        db: &Db,
        principal: &Principal,
        org: Option<Uuid>,
    ) -> Result<Option<Self>, crate::db::DbError> {
        let Some(org) = org else { return Ok(None) };
        if principal.kind == PrincipalKind::LocalOwner
            || !sqlx::query_scalar::<_, bool>(
                "SELECT EXISTS(SELECT FROM team_settings WHERE org_id=$1)",
            )
            .bind(org)
            .fetch_one(db.pool())
            .await?
        {
            return Ok(None);
        }
        let user = tenancy::acting_user(db, principal)
            .await?
            .map_or(Uuid::nil(), |u| u.as_uuid());
        let binding=sqlx::query_scalar("SELECT id FROM role_bindings WHERE org_id=$1 AND principal_kind='user' AND principal_id=$2 AND scope_kind='org' ORDER BY id LIMIT 1")
            .bind(org).bind(user).fetch_optional(db.pool()).await?.unwrap_or_default();
        Ok(Some(Self { binding, user }))
    }
    // Stop idle subscriptions promptly too. Recheck at delivery even for buffered events.
    pub(crate) fn guard<S: futures_util::Stream>(
        db: Db,
        members: Vec<Self>,
        stream: S,
    ) -> impl futures_util::Stream<Item = S::Item> {
        use futures_util::StreamExt;
        let members = std::sync::Arc::new(members);
        let watcher = members.clone();
        let watch_db = db.clone();
        let revoked = async move {
            if watcher.is_empty() {
                std::future::pending::<()>().await;
            }
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                for &member in watcher.iter() {
                    if !Self::permits(&watch_db, Some(member)).await {
                        return;
                    }
                }
            }
        };
        stream.take_until(revoked).take_while(move |_| {
            let members = members.clone();
            let db = db.clone();
            async move {
                for &member in members.iter() {
                    if !Self::permits(&db, Some(member)).await {
                        return false;
                    }
                }
                true
            }
        })
    }
    pub(crate) async fn permits(db: &Db, access: Option<Self>) -> bool {
        let Some(a) = access else { return true };
        tenancy::is_active(db, UserId::from_uuid(a.user))
            .await
            .unwrap_or(false)
            && sqlx::query_scalar(
                "SELECT EXISTS(SELECT FROM role_bindings WHERE id=$1 AND principal_id=$2)",
            )
            .bind(a.binding)
            .bind(a.user)
            .fetch_one(db.pool())
            .await
            .unwrap_or(false)
    }
}

fn denied() -> Error {
    StorageError::TicketInvalid("this team transfer is no longer available").into()
}

pub(crate) async fn grant(
    db: &Db,
    seams: &Seams,
    (ctx, member): (&RequestContext, Option<Membership>),
    key: &str,
    method: TicketMethod,
    max_size: u64,
    deadline: Option<OffsetDateTime>,
) -> Result<Option<TransferTicket>, Error> {
    let org = artifacts::org_of(ctx)?;
    if ctx.principal.kind == PrincipalKind::Service && !ctx.principal.id.starts_with("tok_") {
        return Ok(None);
    }
    let Some(member) = member else {
        // The generic worker ticket path never substitutes a fresh human grant.
        if Membership::capture(db, &ctx.principal, Membership::org(&org))
            .await?
            .is_some()
        {
            return Err(denied());
        }
        return Ok(None);
    };
    if !Membership::permits(db, Some(member)).await {
        return Err(denied());
    }
    mrl_storage::OrgScope::new(&org)?.check(key)?;
    let now = OffsetDateTime::now_utc();
    let claims = TicketClaims {
        key: key.to_owned(),
        method,
        max_size,
        issued_at: now.unix_timestamp(),
        expires_at: deadline
            .unwrap_or(now + artifacts::TICKET_TTL)
            .unix_timestamp(),
    };
    let mut random = [0u8; 32];
    getrandom::fill(&mut random).map_err(|_| denied())?;
    let token = format!(
        "team-{}",
        base64::Engine::encode(&base64::engine::general_purpose::URL_SAFE_NO_PAD, random)
    );
    let expires_at =
        OffsetDateTime::from_unix_timestamp(claims.expires_at).map_err(|_| denied())?;
    let mut tx = db.begin().await?;
    sqlx::query("SELECT id FROM role_bindings WHERE id=$1 AND principal_id=$2 FOR KEY SHARE")
        .bind(member.binding)
        .bind(member.user)
        .fetch_optional(&mut *tx)
        .await?
        .ok_or_else(denied)?;
    sqlx::query("DELETE FROM team_grants WHERE expires_at<=now()")
        .execute(&mut *tx)
        .await?;
    sqlx::query("INSERT INTO team_grants(digest,binding,claims,expires_at) VALUES($1,$2,$3,$4)")
        .bind(Sha256::digest(token.as_bytes()).to_vec())
        .bind(member.binding)
        .bind(sqlx::types::Json(&claims))
        .bind(expires_at)
        .execute(&mut *tx)
        .await?;
    seams
        .audit
        .record_in(
            &mut tx,
            AuditEvent {
                at: seams.clock.now(),
                actor: ctx.principal.id.clone(),
                org: Some(org),
                project: ctx.project.clone(),
                action: "transfer.ticket_issued".into(),
                target: claims.key.clone(),
                outcome: AuditOutcome::Success,
                trace_id: ctx.trace_id.clone(),
            },
        )
        .await?;
    tx.commit().await?;
    Ok(Some(TransferTicket {
        method: claims.method,
        key: claims.key,
        max_size: claims.max_size,
        expires_at,
        url: format!("{}{token}", mrl_storage::PROXY_PATH),
        presigned: false,
        headers: Default::default(),
    }))
}

pub(crate) async fn verify(
    db: &Db,
    token: &str,
    method: TicketMethod,
) -> Result<(TicketClaims, Membership), Error> {
    let (claims,binding,user)=sqlx::query_as::<_,(sqlx::types::Json<TicketClaims>,Uuid,Uuid)>(
        "SELECT g.claims,g.binding,r.principal_id FROM team_grants g JOIN role_bindings r ON r.id=g.binding WHERE g.digest=$1 AND g.expires_at>clock_timestamp()")
        .bind(Sha256::digest(token.as_bytes()).to_vec()).fetch_optional(db.pool()).await?.ok_or_else(denied)?;
    let access = Membership { binding, user };
    if claims.method != method || !Membership::permits(db, Some(access)).await {
        return Err(denied());
    }
    Ok((claims.0, access))
}
