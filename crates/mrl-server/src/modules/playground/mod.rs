//! Project-scoped Playground. Session membership never replaces project authorization.
use super::{
    jobs::scope,
    serving::{
        engines::{PlaygroundEngine, ENGINES},
        invalid, Core, Result, Retry, Session,
    },
    tenancy,
};
use crate::{AppState, Mode, RequestContext};
use axum::{
    extract::{Path, State},
    http::{HeaderMap, StatusCode},
    routing::{delete, get, post, put},
    Extension, Json, Router,
};
use mrl_domain::ids::{CheckpointId, ModelVersionId, NodeId, OrgId, ProjectId, RunId, UserId};
use serde::{Deserialize, Serialize};
use utoipa::{OpenApi, ToSchema};
use uuid::Uuid;

#[derive(Serialize, ToSchema)]
struct PlaygroundChoice {
    id: String,
    label: String,
    run_id: Option<String>,
}
#[derive(Serialize, ToSchema)]
struct PlaygroundSession {
    id: String,
    subject: String,
    engine: String,
    node_id: String,
    state: String,
    owner: bool,
    warning: bool,
    members: Vec<String>,
    version: i32,
    idle_minutes: i32,
}
#[derive(Deserialize, Serialize, ToSchema, sqlx::FromRow)]
#[serde(deny_unknown_fields)]
struct PlaygroundPrompts {
    name: String,
    prompts: Vec<String>,
}
#[derive(Serialize, ToSchema)]
struct PlaygroundCatalog {
    sessions: Vec<PlaygroundSession>,
    models: Vec<PlaygroundChoice>,
    machines: Vec<PlaygroundChoice>,
    engines: &'static [PlaygroundEngine],
    prompt_sets: Vec<PlaygroundPrompts>,
    team: bool,
}
#[derive(Deserialize, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct PlaygroundStart {
    pub id: String,
    pub node_id: String,
    pub subject: String,
    pub engine: String,
    pub idle_minutes: Option<i32>,
}
#[derive(Serialize, ToSchema)]
struct PlaygroundStarted {
    id: String,
}
#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct PlaygroundShare {
    members: Vec<String>,
    version: i32,
}
#[derive(Serialize, ToSchema)]
pub(crate) struct PlaygroundToken {
    pub base_url: String,
    pub key: String,
}
#[derive(Deserialize, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct PlaygroundMessage {
    pub role: String,
    pub content: String,
}
#[derive(Deserialize, Serialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub(crate) struct PlaygroundChat {
    pub session_id: String,
    pub messages: Vec<PlaygroundMessage>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub max_tokens: Option<u32>,
}
#[derive(Serialize, ToSchema)]
pub(crate) struct PlaygroundReply {
    pub text: String,
    pub warning: bool,
}

#[derive(OpenApi)]
#[openapi(
    paths(catalog, start, stop, share, token, chat, save),
    components(schemas(
        PlaygroundCatalog,
        PlaygroundChoice,
        PlaygroundSession,
        PlaygroundStart,
        PlaygroundStarted,
        PlaygroundToken,
        PlaygroundEngine,
        PlaygroundMessage,
        PlaygroundChat,
        PlaygroundReply,
        PlaygroundPrompts,
        PlaygroundShare
    ))
)]
struct Doc;
pub(crate) fn document() -> utoipa::openapi::OpenApi {
    Doc::openapi()
}
pub(crate) fn routes() -> Router<AppState> {
    Router::new()
        .route("/projects/{prj}/playground", get(catalog))
        .route("/projects/{prj}/playground/sessions", post(start))
        .route(
            "/projects/{prj}/playground/sessions/{id}",
            delete(stop).put(share),
        )
        .route(
            "/projects/{prj}/playground/sessions/{id}/token",
            post(token),
        )
        .route("/projects/{prj}/playground/chat", post(chat))
        .route("/projects/{prj}/playground/prompts", put(save))
}

#[utoipa::path(get,path="/projects/{prj}/playground",operation_id="get_playground",params(("prj"=String,Path)),responses((status=200,body=PlaygroundCatalog)))]
async fn catalog(
    State(app): State<AppState>,
    Extension(core): Extension<Core>,
    ctx: RequestContext,
    Path(prj): Path<String>,
) -> Result<Json<PlaygroundCatalog>> {
    let access = core.scope(&app, &ctx, &prj).await?;
    let (org, project) = access.scope;
    let db = core.db.pool();
    let who = &access.who;
    let sessions = sqlx::query_as::<_, Session>(
        "SELECT * FROM playground_sessions WHERE org_id=$1 AND project_id=$2 AND (owner_id=$3 OR
         $3=ANY(members))
         AND (state IN ('STARTING','READY','STOPPING') OR (state='FAILED' AND
         used_at>now()-interval '5 minutes')) ORDER BY created_at",
    )
    .bind(org)
    .bind(project)
    .bind(who)
    .fetch_all(db)
    .await?
    .into_iter()
    .map(|s| {
        let owner = &s.owner_id == who;
        PlaygroundSession {
            id: s.id.to_string(),
            node_id: NodeId::from_uuid(s.node_id).to_string(),
            subject: s.subject,
            engine: s.engine,
            state: s.state,
            warning: s.warning,
            owner,
            version: s.version,
            members: if owner { s.members } else { vec![] },
            idle_minutes: s.idle_minutes,
        }
    })
    .collect();
    let mut models = sqlx::query_as::<_, (Uuid, String, i32, Option<String>)>(
        "SELECT v.id,m.name,v.seq,v.source_ref->>'run_id' FROM model_versions v JOIN models m ON
         m.id=v.model_id AND m.project_id=v.project_id AND m.org_id=v.org_id
         WHERE v.org_id=$1 AND v.project_id=$2 AND v.state='READY' ORDER BY v.created_at DESC",
    )
    .bind(org)
    .bind(project)
    .fetch_all(db)
    .await?
    .into_iter()
    .map(|(id, name, seq, run_id)| PlaygroundChoice {
        id: ModelVersionId::from_uuid(id).to_string(),
        label: format!("{name} · v{seq}"),
        run_id,
    })
    .collect::<Vec<_>>();
    if scope::allowed(
        &app,
        &ctx,
        "checkpoints.read",
        &scope::resource("project", Some(prj), org, project),
    )
    .await?
    {
        for (id, run, name, step) in sqlx::query_as::<_, (Uuid, Uuid, String, i64)>(
            "SELECT c.id,r.id,r.name,c.global_step FROM checkpoints c JOIN runs r ON
             r.id=c.run_id AND r.org_id=c.org_id
             WHERE c.org_id=$1 AND r.project_id=$2 AND r.kind='TRAIN' AND c.state='COMMITTED' AND
             c.safety_status<>'SUSPECT' ORDER BY c.created_at DESC",
        )
        .bind(org)
        .bind(project)
        .fetch_all(db)
        .await?
        {
            models.push(PlaygroundChoice {
                id: CheckpointId::from_uuid(id).to_string(),
                label: format!("{name} · step {step}"),
                run_id: Some(RunId::from_uuid(run).to_string()),
            });
        }
    }
    let machines = sqlx::query_as::<_, (Uuid, String)>(
        "SELECT n.id,n.hostname FROM compute_nodes n JOIN compute_pools p ON p.id=n.pool_id WHERE
         (p.org_id=$1 OR p.org_id IS NULL)
         AND p.provider_kind='agent' AND n.status='ONLINE' ORDER BY n.hostname,n.id",
    )
    .bind(org)
    .fetch_all(db)
    .await?
    .into_iter()
    .map(|(id, label)| PlaygroundChoice {
        id: NodeId::from_uuid(id).to_string(),
        label,
        run_id: None,
    })
    .collect();
    let prompt_sets = sqlx::query_as(
        "SELECT name,prompts FROM playground_prompts WHERE org_id=$1 AND project_id=$2 AND
         owner_id=$3 ORDER BY name",
    )
    .bind(org)
    .bind(project)
    .bind(who)
    .fetch_all(db)
    .await?;
    Ok(Json(PlaygroundCatalog {
        sessions,
        models,
        machines,
        engines: ENGINES,
        prompt_sets,
        team: app.config.server.mode == Mode::Team,
    }))
}

#[utoipa::path(post,path="/projects/{prj}/playground/sessions",operation_id="start_playground_session",params(("prj"=String,Path),("Idempotency-Key"=Option<String>,Header)),request_body=PlaygroundStart,responses((status=200,body=PlaygroundStarted)))]
async fn start(
    State(app): State<AppState>,
    Extension(core): Extension<Core>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    headers: HeaderMap,
    Json(body): Json<PlaygroundStart>,
) -> Result<Json<PlaygroundStarted>> {
    let access = core.scope(&app, &ctx, &prj).await?;
    let retry = Retry::new(&headers, "start", &body)?;
    let id = core.start(&app, &ctx, access, body, retry).await?;
    Ok(Json(PlaygroundStarted { id: id.to_string() }))
}

#[utoipa::path(delete,path="/projects/{prj}/playground/sessions/{id}",operation_id="stop_playground_session",params(("prj"=String,Path),("id"=String,Path)),responses((status=204)))]
async fn stop(
    State(app): State<AppState>,
    Extension(core): Extension<Core>,
    ctx: RequestContext,
    Path((prj, id)): Path<(String, String)>,
) -> Result<StatusCode> {
    let access = core.scope(&app, &ctx, &prj).await?;
    let mut tx = core.db.begin().await?;
    let s = core
        .locked(&mut tx, &access, scope::parse_id(&id, "session")?)
        .await?;
    s.owner(&access)?;
    core.stop(&mut tx, &app, &ctx, &s).await?;
    tx.commit().await?;
    Ok(StatusCode::NO_CONTENT)
}

#[utoipa::path(put,path="/projects/{prj}/playground/sessions/{id}",operation_id="share_playground_session",params(("prj"=String,Path),("id"=String,Path)),request_body=PlaygroundShare,responses((status=204)))]
async fn share(
    State(app): State<AppState>,
    Extension(core): Extension<Core>,
    ctx: RequestContext,
    Path((prj, id)): Path<(String, String)>,
    Json(mut body): Json<PlaygroundShare>,
) -> Result<StatusCode> {
    let access = core.scope(&app, &ctx, &prj).await?;
    let sc @ (org, project) = access.scope;
    if app.config.server.mode != Mode::Team || body.members.len() > 100 {
        return Err(invalid("Choose up to 100 members in Team mode."));
    }
    for member in &mut body.members {
        let user: UserId = scope::parse_id(member, "member")?;
        let roles = tenancy::roles(
            &core.db,
            user,
            OrgId::from_uuid(org),
            Some(ProjectId::from_uuid(project)),
            None,
        )
        .await?;
        if !roles
            .iter()
            .any(|r| mrl_domain::rbac::allowed(*r, mrl_domain::rbac::Action::PlaygroundUse))
            || !tenancy::is_active(&core.db, user).await?
        {
            return Err(invalid(
                "Only active project members with Playground access can use this model.",
            ));
        }
        *member = user.to_string();
    }
    body.members.sort();
    body.members.dedup();
    let mut tx = core.db.begin().await?;
    let s = core
        .locked(&mut tx, &access, scope::parse_id(&id, "session")?)
        .await?;
    s.owner(&access)?;
    if s.state != "READY" {
        return Err(super::jobs::JobsError::illegal("Share a ready session."));
    }
    if s.version != body.version {
        return Err(super::jobs::JobsError::changed("member list"));
    }
    sqlx::query("UPDATE playground_sessions SET members=$2,version=version+1 WHERE id=$1")
        .bind(s.id)
        .bind(&body.members)
        .execute(&mut *tx)
        .await?;
    sqlx::query(
        "DELETE FROM playground_keys WHERE session_id=$1 AND member_id<>$2 AND NOT
         member_id=ANY($3)",
    )
    .bind(s.id)
    .bind(&access.who)
    .bind(&body.members)
    .execute(&mut *tx)
    .await?;
    scope::audit(&mut tx, &app, &ctx, sc, "playground.share", id).await?;
    tx.commit().await?;
    Ok(StatusCode::NO_CONTENT)
}

#[utoipa::path(post,path="/projects/{prj}/playground/sessions/{id}/token",operation_id="issue_playground_token",params(("prj"=String,Path),("id"=String,Path)),responses((status=200,body=PlaygroundToken)))]
async fn token(
    State(app): State<AppState>,
    Extension(core): Extension<Core>,
    ctx: RequestContext,
    Path((prj, id)): Path<(String, String)>,
    headers: HeaderMap,
) -> Result<([(&'static str, &'static str); 1], Json<PlaygroundToken>)> {
    let access = core.scope(&app, &ctx, &prj).await?;
    super::auth::no_replay(&headers)?;
    Ok((
        [("cache-control", "no-store")],
        Json(
            core.token(&app, &ctx, access, scope::parse_id(&id, "session")?)
                .await?,
        ),
    ))
}

#[utoipa::path(post,path="/projects/{prj}/playground/chat",operation_id="chat_playground",params(("prj"=String,Path),("Idempotency-Key"=Option<String>,Header)),request_body=PlaygroundChat,responses((status=200,body=PlaygroundReply)))]
async fn chat(
    State(app): State<AppState>,
    Extension(core): Extension<Core>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    headers: HeaderMap,
    Json(body): Json<PlaygroundChat>,
) -> Result<Json<PlaygroundReply>> {
    let access = core.scope(&app, &ctx, &prj).await?;
    let retry = Retry::new(&headers, "chat", &body)?;
    Ok(Json(core.chat(&app, &ctx, access, body, retry).await?))
}

#[utoipa::path(put,path="/projects/{prj}/playground/prompts",operation_id="save_playground_prompts",params(("prj"=String,Path)),request_body=PlaygroundPrompts,responses((status=204)))]
async fn save(
    State(app): State<AppState>,
    Extension(core): Extension<Core>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    Json(body): Json<PlaygroundPrompts>,
) -> Result<StatusCode> {
    let access = core.scope(&app, &ctx, &prj).await?;
    let sc @ (org, project) = access.scope;
    if body.name.trim().is_empty()
        || body.name.len() > 80
        || body.name.contains('\0')
        || !(1..=50).contains(&body.prompts.len())
        || body
            .prompts
            .iter()
            .any(|p| p.trim().is_empty() || p.len() > 8192 || p.contains('\0'))
    {
        return Err(invalid(
            "Name the set and add 1–50 prompts of up to 8 KiB each.",
        ));
    }
    let mut tx = core.db.begin().await?;
    let count:i32=sqlx::query_scalar(
        "INSERT INTO playground_prompts(org_id,project_id,owner_id,name,prompts) VALUES
         ($1,$2,$3,$4,ARRAY(SELECT p FROM unnest($5::text[]) WITH ORDINALITY a(p,n) GROUP BY p ORDER BY min(n)))
         ON CONFLICT(org_id,project_id,owner_id,name) DO UPDATE SET prompts=ARRAY(
           SELECT p FROM unnest(playground_prompts.prompts || excluded.prompts) WITH ORDINALITY a(p,n)
           GROUP BY p ORDER BY min(n))
         RETURNING cardinality(prompts)",
    )
    .bind(org)
    .bind(project)
    .bind(&access.who)
    .bind(body.name.trim())
    .bind(body.prompts)
    .fetch_one(&mut *tx)
    .await?;
    if count > 50 {
        return Err(invalid("This set holds 50 prompts. Choose another set."));
    }
    scope::audit(
        &mut tx,
        &app,
        &ctx,
        sc,
        "playground.save_prompts",
        project.to_string(),
    )
    .await?;
    tx.commit().await?;
    Ok(StatusCode::NO_CONTENT)
}
