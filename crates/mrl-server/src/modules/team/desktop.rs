//! The access token never enters the renderer. An invite cannot grant an origin trust.
use super::{api::*, projects};
use crate::{
    db::Db,
    error::{ApiError, ErrorCode},
    modules::{
        auth::{
            signin::{Access, SignIn},
            supabase::Supabase,
            Caller,
        },
        desktop::api,
        jobs::JobsError,
        sync, tenancy,
    },
    seams::RequestContext,
    AppState,
};
use axum::{extract::State, http::StatusCode, Extension, Json};
use mrl_domain::{
    errors::ErrorFamily,
    ids::{OrgId, UserId},
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};

#[derive(Serialize, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct TeamConnect {
    address: String,
    invite: Option<String>,
    change: Option<TeamChange>,
    project: Option<String>,
}
pub(super) async fn access(
    db: &Db,
    state: &AppState,
    ctx: &RequestContext,
) -> Result<(UserId, Access), JobsError> {
    api::guard(state, ctx).await?;
    let account = SignIn::new(
        db.clone(),
        Supabase::from_config(&state.config.auth),
        state.seams.secrets.clone(),
    )
    .access()
    .await
    .map_err(|_| {
        ApiError::new(
            ErrorCode::Unauthenticated,
            "Sign in to your account to open a team.",
        )
    })?;
    let owner = tenancy::local_owner(db)
        .await?
        .filter(|o| o.supabase_user_id == Some(account.user.id))
        .ok_or_else(forbidden)?;
    Ok((owner.id, account))
}
fn offline() -> JobsError {
    match mrl_domain::errors::ErrorCode::new(ErrorFamily::Link, 432) {
        Some(code) => JobsError::domain(
            code,
            StatusCode::SERVICE_UNAVAILABLE,
            "Team server unreachable — your running jobs are safe",
        ),
        None => bad("Check your team connection."),
    }
}
async fn send<T: DeserializeOwned>(
    req: reqwest::RequestBuilder,
    access: &Access,
) -> Result<T, JobsError> {
    let mut res = req
        .bearer_auth(access.token.expose())
        .send()
        .await
        .map_err(|_| offline())?;
    if !res.status().is_success() {
        return Err(match res.status().as_u16() {
            401 => ApiError::new(
                ErrorCode::Unauthenticated,
                "Sign in again to use this team.",
            )
            .into(),
            403 => forbidden(),
            404 => JobsError::not_found("team membership"),
            409 => JobsError::changed("team"),
            422 => bad("Check your invite, role or team limits and try again."),
            _ => offline(),
        });
    }
    let mut raw = Vec::new();
    while let Some(c) = res.chunk().await.map_err(|_| offline())? {
        if raw.len() + c.len() > 4 * 1024 * 1024 {
            return Err(offline());
        }
        raw.extend_from_slice(&c);
    }
    serde_json::from_slice(&raw).map_err(|_| offline())
}
async fn save(
    db: &Db,
    state: &AppState,
    ctx: &RequestContext,
    owner: UserId,
    access: &Access,
    i: &TeamIdentity,
) -> Result<(), JobsError> {
    if !super::valid_name(&i.name)
        || !matches!(
            i.role.as_str(),
            "owner" | "maintainer" | "researcher" | "annotator" | "viewer"
        )
    {
        return Err(offline());
    }
    let mut tx = db.begin().await?;
    sqlx::query(
        "SELECT id FROM users WHERE id=$1 AND is_local_owner AND supabase_user_id=$2 FOR SHARE",
    )
    .bind(owner.as_uuid())
    .bind(access.user.id)
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(forbidden)?;
    let member = serde_json::json!({"name":i.name,"address":i.address,"role":i.role});
    if sync::find_secret(&member, "").is_some() {
        return Err(bad(
            "Check the team name and address for private credentials.",
        ));
    }
    let mut fresh = serde_json::json!(sync::SetupProfile::default());
    fresh["team_memberships"] = serde_json::json!([member]);
    let changed=sqlx::query("INSERT INTO setup_profiles(user_id,profile) VALUES($1,$2)
        ON CONFLICT(user_id) DO UPDATE SET profile=jsonb_set(setup_profiles.profile,'{team_memberships}',
        coalesce((SELECT jsonb_agg(v) FROM jsonb_array_elements(setup_profiles.profile->'team_memberships') v WHERE v->>'address' <> $3),'[]') || $4::jsonb),updated_at=now()
        WHERE NOT coalesce(setup_profiles.profile->'team_memberships','[]') @> jsonb_build_array($4::jsonb)")
        .bind(owner.as_uuid()).bind(fresh).bind(&i.address).bind(member).execute(&mut *tx).await?;
    if changed.rows_affected() > 0 {
        api::audit(&mut tx, state, ctx, "team.save", &i.org).await?
    }
    tx.commit().await?;
    Ok(())
}

#[utoipa::path(post,path="/team/desktop",tag="team",operation_id="team_desktop",request_body=TeamConnect,responses((status=200,body=TeamReply,description="Remote workspace"),(status=503,description="Server unreachable")))]
pub(super) async fn connect(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    Caller(ctx): Caller,
    Json(b): Json<TeamConnect>,
) -> Result<Json<TeamReply>, JobsError> {
    let (owner, account) = access(&db, &state, &ctx).await?;
    if !state.config.team.trusted_cores.contains(&b.address) || !super::origin(&b.address) {
        return Err(bad("Check the address with your owner, then add it to team.trusted_cores in your app settings."));
    }
    if [b.invite.is_some(), b.change.is_some(), b.project.is_some()]
        .into_iter()
        .filter(|a| *a)
        .count()
        > 1
    {
        return Err(bad("Choose one team action."));
    }
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(std::time::Duration::from_secs(15))
        .build()
        .map_err(|_| offline())?;
    let base = format!("{}/api/v1/team", b.address);
    let identity: TeamIdentity = send(
        client.post(format!("{base}/join")).json(&TeamJoin {
            address: b.address.clone(),
            invite: b.invite,
        }),
        &account,
    )
    .await?;
    let org = identity.org.parse::<OrgId>().map_err(|_| offline())?;
    if identity.address != b.address {
        return Err(offline());
    }
    save(&db, &state, &ctx, owner, &account, &identity).await?;
    let mut reply = if let Some(change) = b.change {
        send(
            client.post(format!("{base}/{org}/manage")).json(&change),
            &account,
        )
        .await?
    } else if let Some(project) = b.project {
        let export = projects::export(&db, &project).await?;
        send(
            client.post(format!("{base}/{org}/import")).json(&export),
            &account,
        )
        .await?
    } else {
        TeamReply::default()
    };
    if identity.role != "annotator" && reply.invite.is_none() {
        reply.overview = Some(send(client.get(format!("{base}/{org}/overview")), &account).await?);
    }
    reply.identity = Some(identity);
    Ok(Json(reply))
}
