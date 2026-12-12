//! Provider routes under `/api/v1`. Every route authorizes on the provider's org and project;
//! another org's providers and unknown ids answer 404. Responses never carry a key: a
//! provider shows only the id of the secret that holds it.
//!
//! | Route | Action |
//! |---|---|
//! | `GET /projects/{prj}/providers` | `tenancy.read` |
//! | `POST /projects/{prj}/providers` | `secrets.manage` (and on the named secret) |
//! | `GET /providers/{p}` | `tenancy.read` |
//! | `PUT /providers/{p}`, `DELETE /providers/{p}` | `secrets.manage` |
//! | `POST /providers/{p}:test` | `secrets.manage` |
//! | `GET /providers/{p}/notice?use=` | `tenancy.read` |
//! | `POST /providers/{p}/notice:acknowledge` | the use's own action ([`use_action`]) |
//! | `GET /providers/{p}/uses` | `tenancy.read` |

use super::connect::{self, CallError, Report, Target};
use super::document::{
    self, ProviderDocument, ProviderDocumentCommand, ProviderDocumentImport,
    ProviderDocumentLimits, ProviderDocumentSetup, ProviderRegistration,
};
use super::notices::{self, Status};
use super::spec::{self, Checked, CommandTemplate, Limits, ProviderInput};
use super::{codes, parse_provider_id, provider_id_text, Providers};
use crate::app::AppState;
use crate::config::Mode;
use crate::db::Tx;
use crate::error::{ApiError, ErrorCode, FieldError};
use crate::http::idempotency::{IDEMPOTENCY_KEY, REPLAYED};
use crate::modules::artifacts::{self, ArtifactsModule};
use crate::modules::builtin::{self, BuiltinJob};
use crate::modules::checkpoints::service::storage_org;
use crate::modules::evals::EvalsError;
use crate::modules::jobs::{scope, JobsError, Projects};
use crate::seams::{PrincipalKind, RequestContext, Resource, Secret};
use axum::body::Bytes;
use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Extension, Json, Router};
use mrl_domain::ids::{JobId, ModelVersionId, ProjectId, SecretId};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::time::Duration;
use time::OffsetDateTime;
use tokio_util::sync::CancellationToken;
use utoipa::{IntoParams, OpenApi, ToSchema};
use uuid::Uuid;

/// Reads providers and their notices.
pub const READ: &str = "tenancy.read";
/// Adds, changes, removes and tests providers.
pub const MANAGE: &str = "secrets.manage";

/// The action that accepting the notice for `use_` needs: the right to make that kind of
/// training signal or data.
pub fn use_action(use_: &str) -> Option<&'static str> {
    Some(match use_ {
        "judge_rewards" => "rewards.write",
        "ai_labels" => "feedback.manage",
        "teacher_outputs" => "runs.submit",
        "synthetic_data" => "datasets.import",
        _ => return None,
    })
}

#[derive(Clone)]
struct Ctx {
    svc: Providers,
    projects: Projects,
}

/// A stored provider.
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct Row {
    /// Id.
    pub id: Uuid,
    /// Org.
    pub org_id: Uuid,
    /// Project.
    pub project_id: Uuid,
    /// Name.
    pub name: String,
    /// An optional display label.
    pub display_name: Option<String>,
    /// Kind.
    pub kind: String,
    /// Local server.
    pub server: Option<String>,
    /// Address.
    pub base_url: Option<String>,
    /// Model.
    pub model: String,
    /// Served model version.
    pub model_version_id: Option<Uuid>,
    /// Key secret.
    pub secret_id: Option<Uuid>,
    /// Open weights.
    pub open_weight: bool,
    /// Terms page.
    pub terms_url: Option<String>,
    /// Limits.
    pub limits: sqlx::types::Json<Limits>,
    /// Custom command.
    pub command: Option<sqlx::types::Json<CommandTemplate>>,
    /// Who made it.
    pub created_by: String,
    /// When.
    pub created_at: OffsetDateTime,
    /// Last change.
    pub updated_at: OffsetDateTime,
    /// Monotonic provider settings revision.
    pub limits_revision: i64,
}

const COLS: &str =
    "id, org_id, project_id, name, kind, server, base_url, model, model_version_id, \
                    secret_id, open_weight, terms_url, limits, command, created_by, created_at, \
                    updated_at, display_name, limits_revision";

/// A provider as the API shows it. It never holds a key.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = Provider)]
pub struct ProviderView {
    /// `prv_…`.
    pub id: String,
    /// `prj_…`.
    pub project_id: String,
    /// Name.
    pub name: String,
    /// An optional display label.
    pub display_name: Option<String>,
    /// Kind.
    pub kind: String,
    /// Local server.
    pub server: Option<String>,
    /// The API address (none for custom commands).
    pub base_url: Option<String>,
    /// Model.
    pub model: String,
    /// Served model version, `mv_…`.
    pub model_version_id: Option<String>,
    /// The secret holding the key, `sec_…`.
    pub secret_id: Option<String>,
    /// Open weights: no terms notice needed.
    pub open_weight: bool,
    /// The provider's terms page.
    pub terms_url: Option<String>,
    /// Limits.
    pub limits: Limits,
    /// Custom command.
    pub command: Option<CommandTemplate>,
    /// Who made it.
    pub created_by: String,
    /// When.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub created_at: OffsetDateTime,
    /// Last change.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub updated_at: OffsetDateTime,
}

impl From<&Row> for ProviderView {
    fn from(r: &Row) -> Self {
        Self {
            id: provider_id_text(r.id),
            project_id: ProjectId::from_uuid(r.project_id).to_string(),
            name: r.name.clone(),
            display_name: r.display_name.clone(),
            kind: r.kind.clone(),
            server: r.server.clone(),
            base_url: r.base_url.clone(),
            model: r.model.clone(),
            model_version_id: r
                .model_version_id
                .map(|v| ModelVersionId::from_uuid(v).to_string()),
            secret_id: r.secret_id.map(|s| SecretId::from_uuid(s).to_string()),
            open_weight: r.open_weight,
            terms_url: r
                .terms_url
                .as_deref()
                .and_then(spec::safe_terms_url)
                .map(str::to_owned),
            limits: r.limits.0.clone(),
            command: r.command.as_ref().map(|c| c.0.clone()),
            created_by: r.created_by.clone(),
            created_at: r.created_at,
            updated_at: r.updated_at,
        }
    }
}

/// `GET /projects/{prj}/providers`.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = ProviderList)]
pub struct ListView {
    /// The project's providers, oldest first.
    pub items: Vec<ProviderView>,
    /// Custom commands can run on this computer (Linux with bubblewrap, Solo core).
    pub commands_available: bool,
}

/// `GET /providers/{p}/notice` query.
#[derive(Debug, Clone, Deserialize, IntoParams)]
#[into_params(parameter_in = Query)]
pub struct NoticeQuery {
    /// `judge_rewards`, `ai_labels`, `teacher_outputs`, `synthetic_data`, `evaluation` or
    /// `candidates`.
    #[serde(rename = "use")]
    pub use_: String,
}

/// An open-weight provider of the project, offered instead of a closed one.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = ProviderAlternative)]
pub struct Alternative {
    /// `prv_…`.
    pub id: String,
    /// Name.
    pub name: String,
    /// Kind.
    pub kind: String,
    /// Model.
    pub model: String,
}

/// What must be accepted before using the provider for this use.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = ProviderNotice)]
pub struct NoticeView {
    /// `prv_…`.
    pub provider_id: String,
    /// The use asked about.
    #[serde(rename = "use")]
    pub use_: String,
    /// True while a notice is still to be accepted: the use is blocked until then.
    pub blocked: bool,
    /// The notices this use needs (none for open-weight providers or uses that make no
    /// training signal).
    pub notices: Vec<Status>,
    /// The provider's terms page.
    pub terms_url: Option<String>,
    /// The project's open-weight providers, for "Use a local open-weight model instead".
    pub alternatives: Vec<Alternative>,
}

/// `POST /providers/{p}/notice:acknowledge`.
#[derive(Debug, Clone, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
#[schema(as = ProviderNoticeAcknowledge)]
pub struct AckBody {
    /// The use, like `ai_labels`.
    #[serde(rename = "use")]
    pub use_: String,
    /// The notice, `distillation` or `subscription_cli`.
    pub notice: String,
    /// The version that was shown. An older version is refused: the text changed.
    pub version: u32,
}

/// One recorded use of a provider.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = ProviderUse)]
pub struct UseView {
    /// What it was used for.
    #[serde(rename = "use")]
    pub use_: String,
    /// The job, `job_…`.
    pub job_id: Option<String>,
    /// The feedback task, `fbt_…`.
    pub feedback_task_id: Option<String>,
    /// The provider as it was then (kind, address, model).
    #[schema(value_type = Object)]
    pub provider: Value,
    /// The notices accepted for it: `[{notice, version, text_sha256}]`.
    #[schema(value_type = Vec<Object>)]
    pub notices: Value,
    /// Who.
    pub used_by: String,
    /// When.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub created_at: OffsetDateTime,
}

/// `GET /providers/{p}/uses`.
#[derive(Debug, Clone, Serialize, ToSchema)]
#[schema(as = ProviderUseList)]
pub struct UseList {
    /// Newest first (at most 200).
    pub items: Vec<UseView>,
}

#[derive(OpenApi)]
#[openapi(
    paths(list_providers, create_provider, get_provider, put_provider, delete_provider,
          test_provider, generate, get_notice, acknowledge_notice, list_uses),
    components(schemas(ProviderView, ListView, ProviderInput, Limits, CommandTemplate, ProviderRegistration,
                       ProviderDocument, ProviderDocumentImport, ProviderDocumentSetup,
                       ProviderDocumentLimits, ProviderDocumentCommand,
                       NoticeView, Alternative, AckBody, Status, notices::NoticeText,
                       Report, connect::Step, UseView, UseList, ProviderJob, ProviderTest, ProviderGenerate)),
    tags((name = "providers", description = "Bring-your-own AI providers, their limits and terms notices."))
)]
struct Doc;

/// The module's OpenAPI document.
pub fn openapi() -> utoipa::openapi::OpenApi {
    Doc::openapi()
}

/// The routes.
pub fn routes(svc: Providers) -> Router<AppState> {
    let projects = Projects::registered(&svc.db);
    Router::new()
        .route(
            "/projects/{prj}/providers",
            get(list_providers).post(create_provider),
        )
        .route(
            "/providers/{p}",
            get(get_provider)
                .put(put_provider)
                .delete(delete_provider)
                .post(provider_action),
        )
        .route("/providers/{p}/notice", get(get_notice))
        .route("/providers/{p}/uses", get(list_uses))
        .route(
            "/providers/{p}/{action}",
            axum::routing::post(notice_action),
        )
        .layer(axum::middleware::from_fn(crate::modules::evals::render))
        .layer(axum::middleware::from_fn(
            crate::modules::jobs::error::render,
        ))
        .layer(Extension(Ctx { svc, projects }))
}

/// The authorizer's resource for a provider.
pub fn resource(org: Uuid, project: Uuid, id: Option<Uuid>) -> Resource {
    scope::resource("ai_provider", id.map(provider_id_text), org, project)
}

/// Reads a JSON body without ever repeating its values in the error (a key pasted into the
/// wrong field must not come back in an answer or a log).
pub fn read_body<T: for<'de> Deserialize<'de>>(bytes: &Bytes) -> Result<T, EvalsError> {
    let bad = |e: serde_json::Error| {
        EvalsError::from(ApiError::new(
            ErrorCode::FieldValue,
            format!(
                "The body could not be read near line {}, column {}. Check the field names and types.",
                e.line(),
                e.column()
            ),
        ))
    };
    let raw: Value = serde_json::from_slice(bytes).map_err(bad)?;
    scope::no_nul(&raw)?;
    serde_json::from_value(raw).map_err(bad)
}

async fn read_provider(
    db: &crate::db::Db,
    owner: (Uuid, Uuid),
    raw: &Bytes,
) -> Result<ProviderInput, EvalsError> {
    let payload: Value = read_body(raw)?;
    let canonical = payload
        .get("provider")
        .or_else(|| payload.get("schema_version").map(|_| &payload));
    if canonical.is_some_and(|raw| !document::valid_document(raw)) {
        return Err(invalid(vec![document::field(
            "/schema_version",
            "The provider document does not match provider/v1.",
            "Check its fields against the provider/v1 schema.",
        )]));
    }
    let request: ProviderRegistration = serde_json::from_value(payload).map_err(|_| {
        ApiError::new(
            ErrorCode::FieldValue,
            "Check the provider's field names and types.",
        )
    })?;
    let (mut input, key_ref) = request.into_settings();
    if let Some(reference) = key_ref.filter(|_| input.secret_id.is_none()) {
        let id: Option<Uuid> = if let Ok(id) = reference.parse::<SecretId>() {
            Some(id.as_uuid())
        } else {
            sqlx::query_scalar(
                "SELECT id FROM secrets_metadata
                 WHERE org_id = $1 AND (project_id IS NULL OR project_id = $2)
                   AND backend = 'secret_store' AND NOT deleting
                   AND (ref = $3 OR name = $3)
                 ORDER BY (ref = $3) DESC, project_id NULLS LAST LIMIT 1",
            )
            .bind(storage_org(owner.0))
            .bind(ProjectId::from_uuid(owner.1).to_string())
            .bind(reference)
            .fetch_optional(db.pool())
            .await?
        };
        input.secret_id = Some(
            id.map(|id| SecretId::from_uuid(id).to_string())
                .ok_or_else(|| {
                    invalid(vec![document::field(
                        "/api_key_ref",
                        "The provider's key is missing from this project.",
                        "Store the key in Secrets and bind it with setup.secret_id.",
                    )])
                })?,
        );
    }
    Ok(input)
}

fn invalid(errors: Vec<FieldError>) -> EvalsError {
    let mut e = EvalsError::fields(errors);
    if let EvalsError::Problem(p) = &mut e {
        p.code = codes::PROVIDER_INVALID;
    }
    e
}

fn hidden_as(kind: &'static str) -> impl Fn(JobsError) -> JobsError {
    move |e| match e {
        JobsError::Api(a) if a.code == ErrorCode::NotFound => JobsError::not_found(kind),
        other => other,
    }
}

async fn project_scope(
    state: &AppState,
    ctx: &RequestContext,
    c: &Ctx,
    prj: &str,
    action: &str,
) -> Result<(Uuid, Uuid), EvalsError> {
    let project: ProjectId = scope::parse_id(prj, "project")?;
    let org = c.projects.org_for(ctx, project).await?;
    scope::authorize(state, ctx, action, &resource(org, project.as_uuid(), None))
        .await
        .map_err(hidden_as("project"))?;
    Ok((org, project.as_uuid()))
}

/// The live provider `p`, after checking `action` on it (404 when missing, removed, in
/// another org, or hidden from the caller).
pub async fn load(
    state: &AppState,
    ctx: &RequestContext,
    db: &crate::db::Db,
    p: &str,
    action: &str,
) -> Result<Row, EvalsError> {
    load_in(state, ctx, db, p, action, false).await
}

async fn load_in(
    state: &AppState,
    ctx: &RequestContext,
    db: &crate::db::Db,
    p: &str,
    action: &str,
    removed_too: bool,
) -> Result<Row, EvalsError> {
    let row = match parse_provider_id(p) {
        Some(id) => fetch_in(db, id, removed_too).await?,
        None => None,
    }
    .ok_or_else(|| JobsError::not_found("provider"))?;
    scope::authorize(
        state,
        ctx,
        action,
        &resource(row.org_id, row.project_id, Some(row.id)),
    )
    .await
    .map_err(hidden_as("provider"))?;
    Ok(row)
}

/// The live provider `id`, without any permission check.
pub async fn fetch(db: &crate::db::Db, id: Uuid) -> Result<Option<Row>, sqlx::Error> {
    fetch_in(db, id, false).await
}

/// Keep a validated snapshot live until the job, grants and use are committed.
pub(crate) async fn lock_live(tx: &mut Tx, row: &Row) -> Result<(), EvalsError> {
    sqlx::query(
        "SELECT 1 FROM ai_providers WHERE id = $1 AND org_id = $2 AND project_id = $3
                 AND deleted_at IS NULL AND limits_revision = $4 FOR SHARE",
    )
    .bind(row.id)
    .bind(row.org_id)
    .bind(row.project_id)
    .bind(row.limits_revision)
    .fetch_optional(&mut **tx)
    .await?
    .ok_or_else(|| JobsError::not_found("provider"))?;
    Ok(())
}

pub(super) async fn fetch_in(
    db: &crate::db::Db,
    id: Uuid,
    removed_too: bool,
) -> Result<Option<Row>, sqlx::Error> {
    sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT {COLS} FROM ai_providers WHERE id = $1 AND ($2 OR deleted_at IS NULL)"
    )))
    .bind(id)
    .bind(removed_too)
    .fetch_optional(db.pool())
    .await
}

/// Checks the secret `raw` may hold this project's provider key, and that the caller may
/// manage it.
async fn check_secret(
    state: &AppState,
    ctx: &RequestContext,
    db: &crate::db::Db,
    owner: (Uuid, Uuid),
    raw: &str,
) -> Result<Uuid, EvalsError> {
    let bad = |m: &str| {
        invalid(vec![FieldError {
            path: "/secret_id".into(),
            code: codes::PROVIDER_INVALID.to_string(),
            message: m.into(),
            hint: "Store the key with Settings, then Secrets, allowing the ai_provider use.".into(),
        }])
    };
    let id: SecretId = raw.parse().map_err(|_| bad("This isn't a secret id."))?;
    let org = storage_org(owner.0);
    let legacy = (state.config.server.mode == Mode::Solo
        && ctx.principal.kind == PrincipalKind::LocalOwner)
        .then_some(artifacts::LOCAL_ORG);
    let row: Option<(Option<String>, Vec<String>, String)> = sqlx::query_as(
        "SELECT project_id, allowed_uses, backend FROM secrets_metadata
          WHERE id = $1 AND (org_id = $2 OR org_id = $3) AND NOT deleting
            AND (project_id IS NULL OR project_id = $4)",
    )
    .bind(id.as_uuid())
    .bind(&org)
    .bind(legacy)
    .bind(ProjectId::from_uuid(owner.1).to_string())
    .fetch_optional(db.pool())
    .await?;
    let (project, uses, backend) =
        row.ok_or_else(|| bad("No secret with this id is in this project."))?;
    scope::authorize(
        state,
        ctx,
        MANAGE,
        &Resource {
            kind: "secret".into(),
            id: Some(raw.to_owned()),
            org: scope::org_text(owner.0),
            project,
        },
    )
    .await?;
    if backend != "secret_store" {
        return Err(bad("Provider keys must be stored in Secrets."));
    }
    if !uses.iter().any(|u| u == spec::KEY_USE) {
        return Err(bad("The secret doesn't allow the ai_provider use."));
    }
    Ok(id.as_uuid())
}

async fn check_model_version(
    db: &crate::db::Db,
    owner: (Uuid, Uuid),
    raw: &str,
) -> Result<Uuid, EvalsError> {
    let bad = || {
        invalid(vec![FieldError {
            path: "/model_version_id".into(),
            code: codes::PROVIDER_INVALID.to_string(),
            message: "No ready model version with this id is in this project.".into(),
            hint: "Pick a ready model version of this project.".into(),
        }])
    };
    let id: ModelVersionId = raw.parse().map_err(|_| bad())?;
    let ok: Option<i32> = sqlx::query_scalar(
        "SELECT 1 FROM model_versions WHERE id = $1 AND org_id = $2 AND project_id = $3
            AND state = 'READY'",
    )
    .bind(id.as_uuid())
    .bind(owner.0)
    .bind(owner.1)
    .fetch_optional(db.pool())
    .await?;
    ok.map(|_| id.as_uuid()).ok_or_else(bad)
}

/// Checks a provider body against the project; `Ok` has the row's fields.
async fn checked(
    state: &AppState,
    ctx: &RequestContext,
    c: &Ctx,
    owner: (Uuid, Uuid),
    input: &ProviderInput,
) -> Result<(Checked, Option<Uuid>, Option<Uuid>), EvalsError> {
    let checked = spec::check(input).map_err(invalid)?;
    if checked.kind == "custom_command" && c.svc.mode == Mode::Team {
        return Err(EvalsError::problem(
            codes::COMMAND_SOLO_ONLY,
            StatusCode::CONFLICT,
            "A team server never runs people's own commands. Add this provider in the desktop app, or use the service's API key.",
        ));
    }
    let secret = match input.secret_id.as_deref() {
        Some(s) => Some(check_secret(state, ctx, &c.svc.db, owner, s).await?),
        None => None,
    };
    let mv = match input.model_version_id.as_deref() {
        Some(m) => Some(check_model_version(&c.svc.db, owner, m).await?),
        None => None,
    };
    Ok((checked, secret, mv))
}

fn name_taken(e: &sqlx::Error) -> bool {
    matches!(e, sqlx::Error::Database(d) if d.constraint() == Some("ai_providers_live_name"))
}

fn taken() -> EvalsError {
    EvalsError::problem(
        codes::PROVIDER_NAME_TAKEN,
        StatusCode::CONFLICT,
        "This project already has a provider with this name. Pick another name.",
    )
}

async fn audit(
    tx: &mut Tx,
    state: &AppState,
    ctx: &RequestContext,
    row: (Uuid, Uuid, Uuid),
    action: &str,
) -> Result<(), EvalsError> {
    scope::audit(
        tx,
        state,
        ctx,
        (row.0, row.1),
        action,
        provider_id_text(row.2),
    )
    .await?;
    Ok(())
}

#[utoipa::path(get, path = "/projects/{prj}/providers", tag = "providers", operation_id = "list_ai_providers",
    params(("prj" = String, Path, description = "Project id, `prj_…`.")),
    responses((status = 200, description = "The project's providers.", body = ListView),
              (status = 404, description = "No such project.", body = crate::error::Problem)))]
async fn list_providers(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prj): Path<String>,
) -> Result<Json<ListView>, EvalsError> {
    let owner = project_scope(&state, &ctx, &c, &prj, READ).await?;
    let rows: Vec<Row> = sqlx::query_as(sqlx::AssertSqlSafe(format!(
        "SELECT {COLS} FROM ai_providers WHERE org_id = $1 AND project_id = $2
           AND deleted_at IS NULL ORDER BY created_at, id LIMIT 500"
    )))
    .bind(owner.0)
    .bind(owner.1)
    .fetch_all(c.svc.db.pool())
    .await?;
    Ok(Json(ListView {
        items: rows.iter().map(ProviderView::from).collect(),
        commands_available: c.svc.mode == Mode::Solo && super::command::Runner::available(),
    }))
}

#[utoipa::path(post, path = "/projects/{prj}/providers", tag = "providers", operation_id = "create_ai_provider",
    params(("prj" = String, Path, description = "Project id, `prj_…`.")),
    request_body = ProviderRegistration,
    responses((status = 201, description = "The new provider.", body = ProviderView),
              (status = 404, description = "No such project.", body = crate::error::Problem),
              (status = 409, description = "The name is taken (MRL-CONFLICT-390), or a custom command on a team server (MRL-STATE-391).", body = crate::error::Problem),
              (status = 422, description = "Fields to change (MRL-VAL-390).", body = crate::error::Problem)))]
async fn create_provider(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(prj): Path<String>,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    let owner = project_scope(&state, &ctx, &c, &prj, MANAGE).await?;
    let input = read_provider(&c.svc.db, owner, &raw).await?;
    let (k, secret, mv) = checked(&state, &ctx, &c, owner, &input).await?;
    let id = state.seams.ids.new_uuid();
    let mut tx = c.svc.db.begin().await?;
    let inserted = sqlx::query(
        "INSERT INTO ai_providers (id, org_id, project_id, name, kind, server, base_url, model,
            model_version_id, secret_id, open_weight, terms_url, limits, command, created_by, display_name)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)",
    )
    .bind(id)
    .bind(owner.0)
    .bind(owner.1)
    .bind(&k.name)
    .bind(&k.kind)
    .bind(&k.server)
    .bind(&k.base_url)
    .bind(&k.model)
    .bind(mv)
    .bind(secret)
    .bind(k.open_weight)
    .bind(&k.terms_url)
    .bind(sqlx::types::Json(&k.limits))
    .bind(k.command.as_ref().map(sqlx::types::Json))
    .bind(&ctx.principal.id)
    .bind(&k.display_name)
    .execute(&mut *tx)
    .await;
    match inserted {
        Err(e) if name_taken(&e) => return Err(taken()),
        other => {
            other?;
        }
    }
    audit(
        &mut tx,
        &state,
        &ctx,
        (owner.0, owner.1, id),
        "providers.create",
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    let row = fetch(&c.svc.db, id)
        .await?
        .ok_or_else(|| JobsError::not_found("provider"))?;
    Ok((StatusCode::CREATED, Json(ProviderView::from(&row))).into_response())
}

#[utoipa::path(get, path = "/providers/{p}", tag = "providers", operation_id = "get_ai_provider",
    params(("p" = String, Path, description = "Provider id, `prv_…`.")),
    responses((status = 200, description = "The provider.", body = ProviderView),
              (status = 404, description = "No such provider.", body = crate::error::Problem)))]
async fn get_provider(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(p): Path<String>,
) -> Result<Json<ProviderView>, EvalsError> {
    let row = load(&state, &ctx, &c.svc.db, &p, READ).await?;
    Ok(Json(ProviderView::from(&row)))
}

#[utoipa::path(put, path = "/providers/{p}", tag = "providers", operation_id = "replace_ai_provider",
    params(("p" = String, Path, description = "Provider id, `prv_…`.")),
    request_body = ProviderRegistration,
    responses((status = 200, description = "The provider with its new settings.", body = ProviderView),
              (status = 404, description = "No such provider.", body = crate::error::Problem),
              (status = 409, description = "The name is taken (MRL-CONFLICT-390).", body = crate::error::Problem),
              (status = 422, description = "Fields to change (MRL-VAL-390); the kind can't change.", body = crate::error::Problem)))]
async fn put_provider(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(p): Path<String>,
    raw: Bytes,
) -> Result<Json<ProviderView>, EvalsError> {
    let row = load(&state, &ctx, &c.svc.db, &p, MANAGE).await?;
    let owner = (row.org_id, row.project_id);
    let input = read_provider(&c.svc.db, owner, &raw).await?;
    if input.kind != row.kind {
        return Err(invalid(vec![FieldError {
            path: "/kind".into(),
            code: codes::PROVIDER_INVALID.to_string(),
            message: "A provider's kind can't change.".into(),
            hint: "Add a new provider of the other kind instead.".into(),
        }]));
    }
    let (k, secret, mv) = checked(&state, &ctx, &c, owner, &input).await?;
    let mut tx = c.svc.db.begin().await?;
    let updated = sqlx::query(
        "UPDATE ai_providers SET name = $2, server = $3, base_url = $4, model = $5,
            model_version_id = $6, secret_id = $7, open_weight = $8, terms_url = $9,
            limits = $10, command = $11, display_name = $12, limits_revision = limits_revision + 1, updated_at = now()
          WHERE id = $1 AND deleted_at IS NULL",
    )
    .bind(row.id)
    .bind(&k.name)
    .bind(&k.server)
    .bind(&k.base_url)
    .bind(&k.model)
    .bind(mv)
    .bind(secret)
    .bind(k.open_weight)
    .bind(&k.terms_url)
    .bind(sqlx::types::Json(&k.limits))
    .bind(k.command.as_ref().map(sqlx::types::Json))
    .bind(&k.display_name)
    .execute(&mut *tx)
    .await;
    match updated {
        Err(e) if name_taken(&e) => return Err(taken()),
        Ok(r) if r.rows_affected() == 0 => return Err(JobsError::not_found("provider").into()),
        other => {
            other?;
        }
    }
    audit(
        &mut tx,
        &state,
        &ctx,
        (owner.0, owner.1, row.id),
        "providers.update",
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    let row = fetch(&c.svc.db, row.id)
        .await?
        .ok_or_else(|| JobsError::not_found("provider"))?;
    Ok(Json(ProviderView::from(&row)))
}

#[utoipa::path(delete, path = "/providers/{p}", tag = "providers", operation_id = "delete_ai_provider",
    params(("p" = String, Path, description = "Provider id, `prv_…`.")),
    responses((status = 204, description = "Removed (also when already removed). Records that name it keep it."),
              (status = 404, description = "No such provider.", body = crate::error::Problem)))]
async fn delete_provider(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(p): Path<String>,
) -> Result<StatusCode, EvalsError> {
    // Removing twice answers 204 again: a replayed delete changes nothing.
    let row = load_in(&state, &ctx, &c.svc.db, &p, MANAGE, true).await?;
    let mut tx = c.svc.db.begin().await?;
    let gone = sqlx::query(
        "UPDATE ai_providers SET deleted_at = now() WHERE id = $1 AND deleted_at IS NULL",
    )
    .bind(row.id)
    .execute(&mut *tx)
    .await?;
    if gone.rows_affected() == 0 {
        return Ok(StatusCode::NO_CONTENT);
    }
    audit(
        &mut tx,
        &state,
        &ctx,
        (row.org_id, row.project_id, row.id),
        "providers.delete",
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn provider_action(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(segment): Path<String>,
    headers: HeaderMap,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    let receipt = headers
        .get(IDEMPOTENCY_KEY)
        .and_then(|h| h.to_str().ok())
        .map(|key| {
            let mut hash = Sha256::new();
            hash.update(segment.as_bytes());
            hash.update([0]);
            hash.update(&raw);
            Receipt {
                key,
                fingerprint: hash.finalize().to_vec(),
            }
        });
    match segment.split_once(':') {
        Some((p, "test")) => test_provider(&state, &c, &ctx, p, &raw, receipt).await,
        Some((p, "generate")) => generate(&state, &c, &ctx, p, &raw, receipt).await,
        _ => Err(ApiError::new(ErrorCode::RouteNotFound, "No endpoint has this path.").into()),
    }
}

/// The provider's key, when it has one.
pub async fn key(
    state: &AppState,
    db: &crate::db::Db,
    row: &Row,
) -> Result<Option<Secret>, EvalsError> {
    let Some(secret) = row.secret_id else {
        return Ok(None);
    };
    // Team resolution accepts only SecretStore-backed secrets, including old registry rows.
    let resolver = crate::modules::secrets::SecretResolver::new(db.clone(), Mode::Team);
    let id = SecretId::from_uuid(secret);
    let org = storage_org(row.org_id);
    let legacy = (state.config.server.mode == Mode::Solo).then_some(artifacts::LOCAL_ORG);
    let key_org: Option<String> = sqlx::query_scalar(
        "SELECT org_id FROM secrets_metadata
           WHERE id = $1 AND (org_id = $2 OR org_id = $3)
             AND (project_id IS NULL OR project_id = $4) AND backend = 'secret_store'",
    )
    .bind(id.as_uuid())
    .bind(&org)
    .bind(legacy)
    .bind(ProjectId::from_uuid(row.project_id).to_string())
    .fetch_optional(db.pool())
    .await?;
    let key_org = key_org.ok_or_else(|| JobsError::not_found("provider key"))?;
    let value = resolver
        .resolve(state.seams.secrets.as_ref(), &key_org, id, spec::KEY_USE)
        .await
        .map_err(secret_error)?;
    Ok(Some(value))
}

/// A secret error as this module's problem (the P19 code and status, never the value).
fn secret_error(e: artifacts::Error) -> EvalsError {
    match e {
        artifacts::Error::Api(a) => a.into(),
        artifacts::Error::Coded {
            code,
            status,
            detail,
        } => match code.parse::<mrl_domain::errors::ErrorCode>() {
            Ok(c) => EvalsError::problem(c, status, detail),
            Err(_) => ApiError::new(ErrorCode::Internal, detail).into(),
        },
    }
}

/// The call target of an API provider.
pub fn target(mode: Mode, row: &Row, key: Option<Secret>) -> Target {
    Target {
        kind: row.kind.clone(),
        base_url: row.base_url.clone().unwrap_or_default(),
        model: row.model.clone(),
        key,
        timeout: Duration::from_secs(u64::from(row.limits.0.timeout_seconds)),
        allow_private: mode == Mode::Solo,
    }
}

/// The machine for an HTTP connection check.
#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct ProviderTest {
    node_id: Option<String>,
}

/// One selected machine and the prompts it will send to a provider.
#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct ProviderGenerate {
    node_id: String,
    /// `teacher_outputs` or `synthetic_data`.
    #[serde(rename = "use")]
    use_kind: String,
    prompts: Vec<String>,
}

/// A request accepted on the selected machine. Read its result through the Jobs API.
#[derive(Serialize, ToSchema)]
struct ProviderJob {
    job_id: String,
}

struct Receipt<'a> {
    key: &'a str,
    fingerprint: Vec<u8>,
}

impl Receipt<'_> {
    async fn replay(
        &self,
        db: impl sqlx::PgExecutor<'_>,
        org: Uuid,
        who: &str,
    ) -> Result<Option<Response>, EvalsError> {
        let found: Option<(Vec<u8>, Uuid)> = sqlx::query_as(
            "SELECT fingerprint, job_id FROM provider_submissions
             WHERE org_id = $1 AND principal_id = $2 AND key = $3",
        )
        .bind(org)
        .bind(who)
        .bind(self.key)
        .fetch_optional(db)
        .await?;
        let Some((fingerprint, id)) = found else {
            return Ok(None);
        };
        if fingerprint != self.fingerprint {
            return Err(ApiError::new(
                ErrorCode::IdempotencyMismatch,
                "This key was already used with a different provider request.",
            )
            .into());
        }
        Ok(Some(
            (
                StatusCode::ACCEPTED,
                [(REPLAYED, "true")],
                Json(ProviderJob {
                    job_id: JobId::from_uuid(id).to_string(),
                }),
            )
                .into_response(),
        ))
    }
}

async fn http_job(
    state: &AppState,
    c: &Ctx,
    ctx: &RequestContext,
    row: &Row,
    (node, receipt): (Uuid, Option<Receipt<'_>>),
    prompts: &[String],
    usage: Option<(&str, Value)>,
) -> Result<Response, EvalsError> {
    let (provider, grants) = super::work::provider_inputs(&c.svc.db, row, c.svc.mode).await?;
    if let Some(r) = &receipt {
        if let Some(replay) = r
            .replay(c.svc.db.pool(), row.org_id, &ctx.principal.id)
            .await?
        {
            return Ok(replay);
        }
    }
    let store = ArtifactsModule::new(c.svc.db.clone(), &state.config).store();
    let rows: Vec<_> = prompts
        .iter()
        .enumerate()
        .map(|(id, prompt)| json!({"id": id.to_string(), "prompt": prompt}))
        .collect();
    let input = crate::modules::feedback::label::stage(
        &store,
        row.org_id,
        "prompts",
        "prompts.jsonl",
        crate::modules::feedback::export::jsonl(&rows),
    )
    .await
    .map_err(JobsError::from)?;
    let mut tx = c.svc.db.begin().await?;
    lock_live(&mut tx, row).await?;
    let probe = usage.is_none();
    let job = builtin::submit(&mut tx, BuiltinJob {
        org_id: row.org_id,
        project_id: row.project_id,
        kind: super::work::GENERATE.into(),
        task: "generate".into(),
        inputs: json!({"provider": provider, "probe": probe, "max_tokens": if probe { 8 } else { 512 }}),
        files: vec![input],
        subject: json!({"provider_id": provider_id_text(row.id),
                        "kind": if probe { "provider_test" } else { "provider_generation" }}),
        created_by: ctx.principal.id.clone(),
        grants,
        node_id: Some(node),
    }).await?;
    if let Some(r) = receipt {
        let added = sqlx::query(
            "INSERT INTO provider_submissions (org_id, principal_id, key, fingerprint, job_id)
             VALUES ($1, $2, $3, $4, $5) ON CONFLICT DO NOTHING",
        )
        .bind(row.org_id)
        .bind(&ctx.principal.id)
        .bind(r.key)
        .bind(&r.fingerprint)
        .bind(job.id)
        .execute(&mut *tx)
        .await?;
        if added.rows_affected() == 0 {
            // The concurrent winner committed. Roll back our provisional job and events.
            tx.rollback().await.map_err(crate::db::DbError::from)?;
            return r
                .replay(c.svc.db.pool(), row.org_id, &ctx.principal.id)
                .await?
                .ok_or_else(|| JobsError::not_found("provider job").into());
        }
    }
    let action = if let Some((purpose, accepted)) = usage {
        record_use(
            &mut tx,
            row,
            purpose,
            Some(job.id),
            None,
            &accepted,
            &ctx.principal.id,
        )
        .await?;
        "providers.generate"
    } else {
        "providers.test"
    };
    audit(
        &mut tx,
        state,
        ctx,
        (row.org_id, row.project_id, row.id),
        action,
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok((
        StatusCode::ACCEPTED,
        Json(ProviderJob {
            job_id: JobId::from_uuid(job.id).to_string(),
        }),
    )
        .into_response())
}

#[utoipa::path(post, path = "/providers/{p}:generate", tag = "providers", operation_id = "generate_with_ai_provider",
    params(("p" = String, Path, description = "Provider id"),
            ("Idempotency-Key" = Option<String>, Header, description = "Reuse this key when retrying the request.")),
    request_body = ProviderGenerate,
    responses((status = 202, body = ProviderJob), (status = 409, body = crate::error::Problem),
              (status = 422, body = crate::error::Problem)))]
async fn generate(
    state: &AppState,
    c: &Ctx,
    ctx: &RequestContext,
    p: &str,
    raw: &Bytes,
    receipt: Option<Receipt<'_>>,
) -> Result<Response, EvalsError> {
    let input: ProviderGenerate = read_body(raw)?;
    let permission = match input.use_kind.as_str() {
        "teacher_outputs" => "runs.submit",
        "synthetic_data" => "datasets.import",
        _ => {
            return Err(ApiError::new(
                ErrorCode::FieldValue,
                "Choose teacher_outputs or synthetic_data.",
            )
            .into());
        }
    };
    let row = load(state, ctx, &c.svc.db, p, permission).await?;
    if row.kind == "custom_command" {
        return Err(ApiError::new(
            ErrorCode::FieldValue,
            "Choose an HTTP provider for generation on a machine.",
        )
        .into());
    }
    if input.prompts.is_empty()
        || input.prompts.len() > 500
        || input
            .prompts
            .iter()
            .any(|p| p.trim().is_empty() || p.len() > 32768)
    {
        return Err(ApiError::new(
            ErrorCode::FieldValue,
            "Give 1 to 500 non-empty prompts, each at most 32 KiB.",
        )
        .into());
    }
    let accepted = require_notices(&c.svc.db, &row, &input.use_kind, &ctx.principal.id).await?;
    let node =
        super::work::selected_node(state, &c.svc.db, ctx, row.org_id, Some(&input.node_id)).await?;
    http_job(
        state,
        c,
        ctx,
        &row,
        (node, receipt),
        &input.prompts,
        Some((&input.use_kind, accepted)),
    )
    .await
}

#[utoipa::path(post, path = "/providers/{p}:test", tag = "providers", operation_id = "test_ai_provider",
    params(("p" = String, Path, description = "Provider id, `prv_…`."),
            ("Idempotency-Key" = Option<String>, Header, description = "Reuse this key when retrying the request.")),
    request_body = Option<ProviderTest>,
    responses((status = 202, description = "HTTP check queued on the selected machine.", body = ProviderJob),
              (status = 200, description = "Each step of the command test, with plain diagnostics (MRL-LINK-390, MRL-QUOTA-390, MRL-CAP-390 when one fails).", body = Report),
              (status = 404, description = "No such provider.", body = crate::error::Problem)))]
async fn test_provider(
    state: &AppState,
    c: &Ctx,
    ctx: &RequestContext,
    p: &str,
    raw: &Bytes,
    receipt: Option<Receipt<'_>>,
) -> Result<Response, EvalsError> {
    let row = load(state, ctx, &c.svc.db, p, MANAGE).await?;
    let node = if raw.is_empty() {
        None
    } else {
        read_body::<ProviderTest>(raw)?.node_id
    };
    if row.kind != "custom_command" {
        let node =
            super::work::selected_node(state, &c.svc.db, ctx, row.org_id, node.as_deref()).await?;
        let mut response = http_job(
            state,
            c,
            ctx,
            &row,
            (node, receipt),
            &[connect::TEST_PROMPT.into()],
            None,
        )
        .await?;
        // HTTP probes have their own durable receipt and must re-authorize on replay.
        // Synchronous command checks keep the standard idempotency middleware.
        response
            .extensions_mut()
            .insert(crate::http::idempotency::NotReplayable);
        return Ok(response);
    }
    if c.svc.mode != Mode::Solo {
        return Err(EvalsError::problem(
            codes::COMMAND_SOLO_ONLY,
            StatusCode::CONFLICT,
            "A team server never runs people's own commands. Use the desktop app.",
        ));
    }
    if node.is_some() {
        return Err(ApiError::new(
            ErrorCode::FieldValue,
            "Custom commands run on this desktop. Clear the machine selection.",
        )
        .into());
    }
    let key = match key(state, &c.svc.db, &row).await {
        Ok(k) => k,
        Err(e) => {
            let detail = format!("The key can't be read: {}", e.code());
            let r = Report::failed(Vec::new(), "key", &CallError::Address(detail));
            return Ok(Json(r).into_response());
        }
    };
    let gate = super::limits::Gate::of(row.id, &row.limits.0, row.limits_revision);
    let report = match gate.acquire(Duration::from_secs(5)).await {
        Err(e) => Report::failed(Vec::new(), "limits", &e),
        Ok(_slot) => match (&row.kind[..], &row.command) {
            ("custom_command", Some(cmd)) if c.svc.mode == Mode::Solo => {
                let runner = super::command::Runner {
                    forbidden: c.svc.forbidden.clone(),
                    scratch: c.svc.scratch.clone(),
                };
                let started = std::time::Instant::now();
                match runner
                    .answer(
                        &super::command::Runner::bounded_template(
                            &cmd.0,
                            row.limits.0.timeout_seconds,
                        ),
                        &row.model,
                        key.as_ref(),
                        connect::TEST_PROMPT,
                        CancellationToken::new(),
                    )
                    .await
                {
                    Ok(_) => Report::answered(
                        vec![connect::Step {
                            step: "sandbox".into(),
                            ok: true,
                            detail: "The command's sandbox is available.".into(),
                        }],
                        started.elapsed(),
                    ),
                    Err(e @ CallError::Sandbox(_)) => Report::failed(Vec::new(), "sandbox", &e),
                    Err(e) => Report::failed(
                        vec![connect::Step {
                            step: "sandbox".into(),
                            ok: true,
                            detail: "The command's sandbox is available.".into(),
                        }],
                        "answer",
                        &e,
                    ),
                }
            }
            _ => Report::failed(
                Vec::new(),
                "sandbox",
                &CallError::Sandbox("A team server never runs people's own commands.".into()),
            ),
        },
    };
    let mut tx = c.svc.db.begin().await?;
    audit(
        &mut tx,
        state,
        ctx,
        (row.org_id, row.project_id, row.id),
        "providers.test",
    )
    .await?;
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok(Json(report).into_response())
}

/// The open-weight providers of the project (other than `except`).
async fn alternatives(
    db: &crate::db::Db,
    owner: (Uuid, Uuid),
    except: Uuid,
) -> Result<Vec<Alternative>, sqlx::Error> {
    let rows: Vec<(Uuid, String, String, String)> = sqlx::query_as(
        "SELECT id, name, kind, model FROM ai_providers
          WHERE org_id = $1 AND project_id = $2 AND deleted_at IS NULL AND open_weight
            AND id <> $3 ORDER BY created_at LIMIT 20",
    )
    .bind(owner.0)
    .bind(owner.1)
    .bind(except)
    .fetch_all(db.pool())
    .await?;
    Ok(rows
        .into_iter()
        .map(|(id, name, kind, model)| Alternative {
            id: provider_id_text(id),
            name,
            kind,
            model,
        })
        .collect())
}

fn use_problem(path: &str) -> EvalsError {
    invalid(vec![FieldError {
        path: path.into(),
        code: codes::PROVIDER_INVALID.to_string(),
        message: "This use isn't known.".into(),
        hint: "Use judge_rewards, ai_labels, teacher_outputs, synthetic_data, evaluation or candidates."
            .into(),
    }])
}

/// The notice state of `row` for `use_` and the caller.
pub async fn notice_view(
    db: &crate::db::Db,
    row: &Row,
    use_: &str,
    who: &str,
) -> Result<NoticeView, EvalsError> {
    let mut conn = db.pool().acquire().await?;
    let statuses =
        notices::statuses(&mut conn, (row.id, &row.kind, row.open_weight), use_, who).await?;
    drop(conn);
    let blocked = statuses.iter().any(|s| !s.acknowledged);
    Ok(NoticeView {
        provider_id: provider_id_text(row.id),
        use_: use_.to_owned(),
        blocked,
        notices: statuses,
        terms_url: row
            .terms_url
            .as_deref()
            .and_then(spec::safe_terms_url)
            .map(str::to_owned),
        alternatives: if blocked {
            alternatives(db, (row.org_id, row.project_id), row.id).await?
        } else {
            Vec::new()
        },
    })
}

#[utoipa::path(get, path = "/providers/{p}/notice", tag = "providers", operation_id = "get_ai_provider_notice",
    params(("p" = String, Path, description = "Provider id, `prv_…`."), NoticeQuery),
    responses((status = 200, description = "The notices this use needs and whether you accepted them.", body = NoticeView),
              (status = 404, description = "No such provider.", body = crate::error::Problem),
              (status = 422, description = "Unknown use (MRL-VAL-390).", body = crate::error::Problem)))]
async fn get_notice(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(p): Path<String>,
    Query(q): Query<NoticeQuery>,
) -> Result<Json<NoticeView>, EvalsError> {
    let row = load(&state, &ctx, &c.svc.db, &p, READ).await?;
    if !spec::USES.contains(&q.use_.as_str()) {
        return Err(use_problem("/use"));
    }
    Ok(Json(
        notice_view(&c.svc.db, &row, &q.use_, &ctx.principal.id).await?,
    ))
}

async fn notice_action(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path((p, action)): Path<(String, String)>,
    raw: Bytes,
) -> Result<Response, EvalsError> {
    if action != "notice:acknowledge" {
        return Err(ApiError::new(ErrorCode::RouteNotFound, "No endpoint has this path.").into());
    }
    acknowledge_notice(&state, &c, &ctx, &p, &raw).await
}

#[utoipa::path(post, path = "/providers/{p}/notice:acknowledge", tag = "providers", operation_id = "acknowledge_ai_provider_notice",
    params(("p" = String, Path, description = "Provider id, `prv_…`.")),
    request_body = AckBody,
    responses((status = 200, description = "The notice state after accepting.", body = NoticeView),
              (status = 403, description = "You may not make this kind of training signal in the project.", body = crate::error::Problem),
              (status = 404, description = "No such provider.", body = crate::error::Problem),
              (status = 409, description = "The notice changed since it was shown (MRL-STATE-390): read it again.", body = crate::error::Problem),
              (status = 422, description = "Unknown use or a notice this use doesn't need (MRL-VAL-390).", body = crate::error::Problem)))]
async fn acknowledge_notice(
    state: &AppState,
    c: &Ctx,
    ctx: &RequestContext,
    p: &str,
    raw: &Bytes,
) -> Result<Response, EvalsError> {
    // Who may see the provider at all comes first, so a hidden provider stays 404.
    let row = load(state, ctx, &c.svc.db, p, READ).await?;
    let body: AckBody = read_body(raw)?;
    let action = use_action(&body.use_).ok_or_else(|| use_problem("/use"))?;
    scope::authorize(
        state,
        ctx,
        action,
        &resource(row.org_id, row.project_id, Some(row.id)),
    )
    .await
    .map_err(hidden_as("provider"))?;
    let needed = notices::required(&row.kind, row.open_weight, &body.use_);
    if !needed.contains(&body.notice.as_str()) {
        return Err(invalid(vec![FieldError {
            path: "/notice".into(),
            code: codes::PROVIDER_INVALID.to_string(),
            message: "This provider doesn't need this notice for this use.".into(),
            hint: "Read the notice list for the use first.".into(),
        }]));
    }
    let n = notices::text(&body.notice).ok_or_else(|| JobsError::not_found("notice"))?;
    if n.version != body.version {
        return Err(EvalsError::problem(
            codes::NOTICE_REQUIRED,
            StatusCode::CONFLICT,
            "The notice's text changed since it was shown. Read the new text, then accept it.",
        ));
    }
    let mut tx = c.svc.db.begin().await?;
    let recorded = notices::acknowledge(
        &mut tx,
        (row.org_id, row.project_id),
        row.id,
        &body.use_,
        &n,
        &ctx.principal.id,
    )
    .await?;
    if recorded {
        audit(
            &mut tx,
            state,
            ctx,
            (row.org_id, row.project_id, row.id),
            "providers.notice_acknowledge",
        )
        .await?;
    }
    tx.commit().await.map_err(crate::db::DbError::from)?;
    Ok(Json(notice_view(&c.svc.db, &row, &body.use_, &ctx.principal.id).await?).into_response())
}

/// Refuses `use_` of `row` by `who` until every notice it needs is accepted (409
/// MRL-STATE-390). On success: the accepted notices, for the use record.
pub async fn require_notices(
    db: &crate::db::Db,
    row: &Row,
    use_: &str,
    who: &str,
) -> Result<Value, EvalsError> {
    let mut conn = db.pool().acquire().await?;
    let statuses =
        notices::statuses(&mut conn, (row.id, &row.kind, row.open_weight), use_, who).await?;
    if let Some(s) = statuses.iter().find(|s| !s.acknowledged) {
        return Err(EvalsError::problem(
            codes::NOTICE_REQUIRED,
            StatusCode::CONFLICT,
            format!(
                "Read and accept the {:?} notice of the provider {:?} for {use_} first. Or pick a local open-weight model.",
                s.notice.id, row.name
            ),
        ));
    }
    Ok(json!(statuses
        .iter()
        .map(
            |s| json!({"notice": s.notice.id, "version": s.notice.version,
                        "text_sha256": s.notice.text_sha256})
        )
        .collect::<Vec<_>>()))
}

/// Records that `row` is used for `use_` (by a job and/or for a feedback task) in `tx`.
#[allow(clippy::too_many_arguments)]
pub async fn record_use(
    tx: &mut Tx,
    row: &Row,
    use_: &str,
    job: Option<Uuid>,
    task: Option<Uuid>,
    accepted: &Value,
    who: &str,
) -> Result<(), sqlx::Error> {
    sqlx::query(
        "INSERT INTO provider_uses (id, org_id, project_id, provider_id, use_kind, job_id,
            feedback_task_id, provider, notices, used_by)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
    )
    .bind(Uuid::now_v7())
    .bind(row.org_id)
    .bind(row.project_id)
    .bind(row.id)
    .bind(use_)
    .bind(job)
    .bind(task)
    .bind(snapshot(row))
    .bind(accepted)
    .bind(who)
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// The provider as recorded with its uses (never the key).
pub fn snapshot(row: &Row) -> Value {
    json!({"id": provider_id_text(row.id), "name": row.name, "kind": row.kind,
           "base_url": row.base_url, "model": row.model, "open_weight": row.open_weight,
           "model_version_id": row.model_version_id.map(|v| ModelVersionId::from_uuid(v).to_string())})
}

#[utoipa::path(get, path = "/providers/{p}/uses", tag = "providers", operation_id = "list_ai_provider_uses",
    params(("p" = String, Path, description = "Provider id, `prv_…`.")),
    responses((status = 200, description = "Jobs and feedback tasks that used the provider, newest first.", body = UseList),
              (status = 404, description = "No such provider.", body = crate::error::Problem)))]
async fn list_uses(
    State(state): State<AppState>,
    Extension(c): Extension<Ctx>,
    ctx: RequestContext,
    Path(p): Path<String>,
) -> Result<Json<UseList>, EvalsError> {
    let row = load_in(&state, &ctx, &c.svc.db, &p, READ, true).await?;
    #[allow(clippy::type_complexity)]
    let rows: Vec<(
        String,
        Option<Uuid>,
        Option<Uuid>,
        Value,
        Value,
        String,
        OffsetDateTime,
    )> = sqlx::query_as(
        "SELECT use_kind, job_id, feedback_task_id, provider, notices, used_by, created_at
               FROM provider_uses WHERE provider_id = $1 AND org_id = $2 AND project_id = $3
              ORDER BY created_at DESC LIMIT 200",
    )
    .bind(row.id)
    .bind(row.org_id)
    .bind(row.project_id)
    .fetch_all(c.svc.db.pool())
    .await?;
    Ok(Json(UseList {
        items: rows
            .into_iter()
            .map(
                |(use_, job, task, provider, notices, used_by, created_at)| UseView {
                    use_,
                    job_id: job.map(|j| mrl_domain::ids::JobId::from_uuid(j).to_string()),
                    feedback_task_id: task
                        .map(|t| mrl_domain::ids::FeedbackTaskId::from_uuid(t).to_string()),
                    provider,
                    notices,
                    used_by,
                    created_at,
                },
            )
            .collect(),
    }))
}
