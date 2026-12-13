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
    /// Empty for the first history page. Omit for normal team operations.
    history_after: Option<String>,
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
    if [
        b.invite.is_some(),
        b.change.is_some(),
        b.project.is_some(),
        b.history_after.is_some(),
    ]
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
    let deleting = matches!(b.change, Some(TeamChange::Delete { .. }));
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
    if deleting {
        let mut tx = db.begin().await?;
        sqlx::query("UPDATE setup_profiles SET profile=jsonb_set(profile,'{team_memberships}',coalesce((SELECT jsonb_agg(v) FROM jsonb_array_elements(profile->'team_memberships') v WHERE v->>'address'<>$2),'[]')),updated_at=now() WHERE user_id=$1")
            .bind(owner.as_uuid()).bind(&identity.address).execute(&mut *tx).await?;
        api::audit(&mut tx, &state, &ctx, "team.forget", &identity.org).await?;
        tx.commit().await?;
        return Ok(Json(reply));
    }
    if let Some(after) = b.history_after {
        reply.history = Some(
            send(
                client
                    .get(format!("{base}/{org}/history"))
                    .query(&[("after", after)]),
                &account,
            )
            .await?,
        );
    } else if identity.role != "annotator" && reply.invite.is_none() {
        reply.overview = Some(send(client.get(format!("{base}/{org}/overview")), &account).await?);
    }
    reply.identity = Some(identity);
    Ok(Json(reply))
}

/// A generated API request for a saved workspace. Only the Solo core sees the account token.
#[derive(Default, Deserialize, utoipa::ToSchema)]
#[serde(deny_unknown_fields)]
pub(super) struct TeamRequest {
    address: String,
    path: String,
    method: String,
    body: Option<String>,
    binary: Option<bool>,
    idempotency_key: Option<String>,
    last_event_id: Option<String>,
    if_match: Option<String>,
    range: Option<String>,
}

#[utoipa::path(post,path="/team/workspace",operation_id="team_workspace",tag="team",request_body=TeamRequest,
    responses((status=200,description="Response from the selected team"),(status=503,description="Server unreachable")))]
pub(super) async fn workspace(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    Caller(ctx): Caller,
    Json(req): Json<TeamRequest>,
) -> Result<axum::response::Response, JobsError> {
    relay(&state, &db, &ctx, req, None).await
}

#[derive(Deserialize, utoipa::IntoParams)]
#[into_params(parameter_in=Query)]
pub(super) struct UploadTarget {
    address: String,
}

// A full part already occupies the HTTP body limit. Keep it binary end to end.
#[utoipa::path(put,path="/team/workspace/uploads/{up}/parts/{n}",tag="team",operation_id="team_upload_part",
 params(("up"=String,Path,description="Upload ID"),("n"=u64,Path,description="Part number"),UploadTarget),
 request_body(content=Vec<u8>,content_type="application/octet-stream"),
 responses((status=200,description="Part receipt"),(status=503,description="Server unreachable")))]
pub(super) async fn upload_part(
    State(state): State<AppState>,
    Extension(db): Extension<Db>,
    Caller(ctx): Caller,
    axum::extract::Path((up, n)): axum::extract::Path<(String, u64)>,
    axum::extract::Query(target): axum::extract::Query<UploadTarget>,
    bytes: axum::body::Bytes,
) -> Result<axum::response::Response, JobsError> {
    let id = up
        .parse::<mrl_domain::ids::UploadId>()
        .map_err(|_| bad("Choose a valid upload."))?;
    let req = TeamRequest {
        address: target.address,
        method: "PUT".into(),
        path: format!("/api/v1/uploads/{id}/parts/{n}"),
        ..Default::default()
    };
    relay(&state, &db, &ctx, req, Some(bytes)).await
}

async fn relay(
    state: &AppState,
    db: &Db,
    ctx: &RequestContext,
    req: TeamRequest,
    bytes: Option<axum::body::Bytes>,
) -> Result<axum::response::Response, JobsError> {
    use axum::http::{header, Method};
    let (owner, account) = access(db, state, ctx).await?;
    let invalid = || bad("Choose a saved team and a valid workspace request.");
    if !super::origin(&req.address)
        || !state.config.team.trusted_cores.contains(&req.address)
        || !req.path.starts_with("/api/v1/")
    {
        return Err(invalid());
    }
    let url = url::Url::parse(&format!("{}{}", req.address, req.path)).map_err(|_| invalid())?;
    if url.origin().ascii_serialization() != req.address
        || url.fragment().is_some()
        || !url.path().starts_with("/api/v1/")
        || matches!(
            url.path().split('/').nth(3),
            Some("auth" | "sync" | "desktop" | "team" | "admin")
        )
    {
        return Err(invalid());
    }
    let method = req.method.parse::<Method>().map_err(|_| invalid())?;
    if !matches!(
        method,
        Method::GET | Method::POST | Method::PATCH | Method::PUT | Method::DELETE
    ) {
        return Err(invalid());
    }
    let saved=sqlx::query_scalar::<_,bool>("SELECT EXISTS(SELECT FROM setup_profiles WHERE user_id=$1 AND profile->'team_memberships' @> jsonb_build_array(jsonb_build_object('address',$2::text)))")
        .bind(owner.as_uuid()).bind(&req.address).fetch_one(db.pool()).await?;
    if !saved {
        return Err(forbidden());
    }
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(std::time::Duration::from_secs(10))
        .build()
        .map_err(|_| offline())?;
    let mut out = client
        .request(method, url)
        .bearer_auth(account.token.expose());
    for (key, value) in [
        ("idempotency-key", req.idempotency_key),
        ("last-event-id", req.last_event_id),
        ("if-match", req.if_match),
        ("range", req.range),
    ] {
        if let Some(v) = value {
            out = out.header(key, v);
        }
    }
    if let Some(bytes) = bytes {
        out = out
            .header(header::CONTENT_TYPE, "application/octet-stream")
            .body(bytes);
    } else if let Some(body) = req.body {
        out = if req.binary == Some(true) {
            use base64::Engine;
            out.header(header::CONTENT_TYPE, "application/octet-stream")
                .body(
                    base64::engine::general_purpose::STANDARD
                        .decode(body)
                        .map_err(|_| invalid())?,
                )
        } else {
            out.header(header::CONTENT_TYPE, "application/json")
                .body(body)
        };
    }
    let response = tokio::time::timeout(std::time::Duration::from_secs(60), out.send())
        .await
        .map_err(|_| offline())?
        .map_err(|_| offline())?;
    if response.status().is_redirection() {
        return Err(offline());
    }
    let mut reply = axum::response::Response::builder()
        .status(response.status())
        .header(header::X_CONTENT_TYPE_OPTIONS, "nosniff");
    for key in [
        header::CONTENT_TYPE,
        header::CONTENT_RANGE,
        header::ETAG,
        header::RETRY_AFTER,
    ] {
        if let Some(v) = response.headers().get(&key) {
            if key == header::CONTENT_TYPE
                && !matches!(
                    v.to_str().unwrap_or_default().split(';').next(),
                    Some(
                        "application/json"
                            | "application/problem+json"
                            | "text/event-stream"
                            | "application/octet-stream"
                            | "text/plain"
                    )
                )
            {
                return Err(offline());
            }
            reply = reply.header(key, v);
        }
    }
    let stream = futures_util::stream::try_unfold(response, |mut r| async move {
        Ok::<_, reqwest::Error>(r.chunk().await?.map(|bytes| (bytes, r)))
    });
    reply
        .body(axum::body::Body::from_stream(stream))
        .map_err(|_| offline())
}
