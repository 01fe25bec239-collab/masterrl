//! Owner-approved, signed platform adapters. The control plane only handles metadata.

mod probes;
pub use probes::Launch;

use crate::app::{AppState, ServerModule, Task};
use crate::config::{Mode, Role};
use crate::db::Db;
use crate::error::{ApiError, ErrorCode};
use crate::modules::jobs::{error::render, JobsError};
use crate::modules::machines::audit;
use crate::modules::nodes::{
    commands::{CommandKind, CommandSender},
    NodesModule,
};
use crate::seams::{PrincipalKind, RequestContext, Resource};
use axum::{
    extract::{Path, State},
    routing::{get, post},
    Extension, Json, Router,
};
use jsonwebtoken::{Algorithm, DecodingKey};
use mrl_domain::capability::manifest::Bundle;
use serde::{Deserialize, Serialize};
use sqlx::Row;
use std::time::Duration;
use utoipa::{OpenApi, ToSchema};
use uuid::Uuid;

/// An installation is public to the server, so only one designated Team org administers it.
#[derive(Debug, Clone, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Settings {
    /// Trusted publisher's Ed25519 public key as unpadded base64url (32 raw bytes). Empty disables installs.
    pub publisher_key: String,
    /// Organization allowed to administer platform engines in Team mode.
    pub authority_org: Option<String>,
}

#[derive(Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
struct EngineInstallRequest {
    /// Exact signed bundle JSON (manifest and inlined schemas).
    bundle: String,
    /// Lowercase SHA-256 of the UTF-8 bundle.
    digest: String,
    /// Base64url without padding, Ed25519 over the exact UTF-8 bundle.
    signature: String,
}

#[derive(Serialize, ToSchema)]
struct EngineInstallReceipt {
    id: String,
    name: String,
    version: String,
    status: String,
}

fn invalid(reason: &str) -> JobsError {
    ApiError::new(ErrorCode::Validation, reason.to_owned()).into()
}

fn verify(req: &EngineInstallRequest, settings: &Settings) -> Result<(Bundle, String), JobsError> {
    let bytes = req.bundle.as_bytes();
    if bytes.len() > 512 * 1024 || req.digest != mrl_storage::sha256_hex(bytes) {
        return Err(invalid("Check the bundle size and SHA-256 digest."));
    }
    let key = DecodingKey::from_ed_components(&settings.publisher_key)
        .map_err(|_| invalid("Set the publisher's Ed25519 public key on the server first."))?;
    if !matches!(
        jsonwebtoken::crypto::verify(&req.signature, bytes, &key, Algorithm::EdDSA),
        Ok(true)
    ) {
        return Err(invalid("The trusted publisher did not sign this bundle."));
    }
    let bundle = Bundle::parse(&req.bundle).map_err(|e| invalid(&e.to_string()))?;
    let spec = &bundle.raw["spec"];
    let env = &spec["runtime"]["environments"][0];
    let pin = env["lockSha256"].as_str().unwrap_or_default();
    let prefix = format!("x-{}.", bundle.name);
    let valid = bundle.engine.as_ref().is_some_and(|e| {
        e.spec
            .algorithms
            .iter()
            .all(|a| a.id.starts_with(&prefix) && a.maturity == "experimental")
    }) && !bundle.dev_only
        && bundle
            .source
            .strip_prefix("sha256:")
            .is_some_and(mrl_agent::attempts::spec::is_sha256)
        && bundle.name.starts_with("ext-")
        && !bundle.schemas.contains_key("__mrl_nodes")
        && spec["adapter"]["workerProtocol"] == ">=1.0,<2"
        && spec["adapter"]["adapterApi"] == ">=1.0,<2"
        && spec["runtime"]["environments"]
            .as_array()
            .is_some_and(|e| e.len() == 1)
        && env["kind"] == "uv"
        && env["lockfile"] == "uv.lock"
        && env["accelerator"]["vendor"] == "cpu"
        && pin.len() == 64
        && pin
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        && spec["hardware"]["accelerators"] == serde_json::json!(["cpu"])
        && spec["runtimes"] == serde_json::json!([{"role":"trainer","runtime_ref":env["id"]}])
        && spec["topology"]["network"] == "none"
        && spec["topology"]["launcher"] == "inprocess"
        && spec["topology"]["roles"].as_array().is_some_and(|roles| {
            roles.len() == 1
                && roles[0]["kind"] == "trainer"
                && roles[0]["environment"] == env["id"]
                && roles[0]["id"] == spec["topology"]["primary"]
                && roles[0]["count"] == 1
        })
        && spec["capabilities"]["trustRemoteCode"] == "never"
        && spec["capabilities"]["multiNode"] == false;
    if !valid {
        return Err(invalid("Include the package SHA-256 digest and use an ext- engine with experimental x-<engine> methods, one locked CPU trainer, no network and API and worker ranges >=1.0,<2."));
    }
    let hash = pin.to_owned();
    Ok((bundle, hash))
}

#[derive(Clone)]
/// Registry extension and resumable environment checks.
pub struct Installs {
    db: Db,
    sender: CommandSender,
    settings: Settings,
}

impl Installs {
    /// Use the agent command journal already owned by the nodes module.
    pub fn new(db: Db, config: &crate::Config) -> Self {
        let gateway = NodesModule::from_config(db.clone(), config).gateway();
        Self {
            db,
            sender: CommandSender::new(&gateway, &[CommandKind::Probe]),
            settings: config.engine_install.clone(),
        }
    }
}

async fn authorize(
    state: &AppState,
    ctx: &RequestContext,
    approval: bool,
) -> Result<(), JobsError> {
    // Team machine managers (org owners and maintainers) may approve a signed install.
    // Service tokens always need the distinct engines.manage scope.
    let team = state.config.server.mode == Mode::Team;
    let action = if approval && team && ctx.principal.kind == PrincipalKind::User {
        "compute.manage"
    } else {
        "engines.manage"
    };
    state
        .authorize(ctx, action, &Resource::kind("engine"))
        .await?;
    if team && (ctx.org.is_none() || state.config.engine_install.authority_org != ctx.org) {
        return Err(JobsError::not_found("engine installation"));
    }
    Ok(())
}

type Reply = Result<Json<EngineInstallReceipt>, JobsError>;

fn summary(row: &sqlx::postgres::PgRow) -> Result<EngineInstallReceipt, sqlx::Error> {
    Ok(EngineInstallReceipt {
        id: row.try_get::<Uuid, _>("id")?.to_string(),
        name: row.try_get("name")?,
        version: row.try_get("version")?,
        status: row.try_get("status")?,
    })
}

fn receipt(row: &sqlx::postgres::PgRow) -> Reply {
    Ok(Json(summary(row)?))
}

#[utoipa::path(get,path="/engine-installs",tag="engines",operation_id="list_engine_installs",
    responses((status=200,description="Installations for this authority.",body=[EngineInstallReceipt])))]
async fn list(
    State(state): State<AppState>,
    Extension(service): Extension<Installs>,
    ctx: RequestContext,
) -> Result<Json<Vec<EngineInstallReceipt>>, JobsError> {
    authorize(&state, &ctx, true).await?;
    let rows = sqlx::query("SELECT id,name,version,status FROM engine_installs WHERE org IS NOT DISTINCT FROM $1 ORDER BY id DESC")
        .bind(&ctx.org).fetch_all(service.db.pool()).await?;
    Ok(Json(rows.iter().map(summary).collect::<Result<_, _>>()?))
}

#[utoipa::path(post,path="/engines",tag="engines",operation_id="install_signed_engine",
    request_body=EngineInstallRequest,responses((status=200,description="Installation status.",body=EngineInstallReceipt)))]
async fn install(
    State(state): State<AppState>,
    Extension(service): Extension<Installs>,
    ctx: RequestContext,
    Json(req): Json<EngineInstallRequest>,
) -> Reply {
    authorize(&state, &ctx, false).await?;
    let (bundle, lock) = verify(&req, &service.settings)?;
    let mut tx = service.db.begin().await?;
    let id = Uuid::now_v7();
    let created = sqlx::query("INSERT INTO engine_installs(id,name,version,digest,document,signature,lock_hash,org,status)
        VALUES($1,$2,$3,$4,$5,$6,$7,$8,'PENDING_APPROVAL') ON CONFLICT DO NOTHING")
        .bind(id).bind(bundle.name).bind(bundle.version).bind(&req.digest)
        .bind(req.bundle).bind(req.signature).bind(lock).bind(&ctx.org).execute(&mut *tx).await?;
    let row = sqlx::query("SELECT id,name,version,status FROM engine_installs WHERE digest=$1 AND org IS NOT DISTINCT FROM $2")
        .bind(req.digest).bind(&ctx.org).fetch_optional(&mut *tx).await?
        .ok_or_else(||JobsError::illegal("This version already has a different signed bundle."))?;
    if created.rows_affected() == 1 {
        audit(&mut tx, &state, &ctx, "engines.install", &id.to_string()).await?;
    }
    tx.commit().await?;
    receipt(&row)
}

#[utoipa::path(post,path="/engine-installs/{id}/approve",tag="engines",operation_id="approve_engine_install",
    params(("id"=String,Path)), responses((status=200,description="Machine checks requested.",body=EngineInstallReceipt)))]
async fn approve(
    State(state): State<AppState>,
    Extension(service): Extension<Installs>,
    ctx: RequestContext,
    Path(id): Path<String>,
) -> Reply {
    change(&state, &service, &ctx, &id, true).await
}

#[utoipa::path(post,path="/engine-installs/{id}/disable",tag="engines",operation_id="disable_engine_install",
    params(("id"=String,Path)),responses((status=200,description="New launches blocked.",body=EngineInstallReceipt)))]
async fn disable(
    State(state): State<AppState>,
    Extension(service): Extension<Installs>,
    ctx: RequestContext,
    Path(id): Path<String>,
) -> Reply {
    change(&state, &service, &ctx, &id, false).await
}

async fn change(
    state: &AppState,
    service: &Installs,
    ctx: &RequestContext,
    raw: &str,
    approval: bool,
) -> Reply {
    authorize(state, ctx, approval).await?;
    let missing = || JobsError::not_found("engine installation");
    let id = Uuid::parse_str(raw).map_err(|_| missing())?;
    let mut tx = service.db.begin().await?;
    let row = sqlx::query(
        "SELECT * FROM engine_installs WHERE id=$1 AND org IS NOT DISTINCT FROM $2 FOR UPDATE",
    )
    .bind(id)
    .bind(&ctx.org)
    .fetch_optional(&mut *tx)
    .await?
    .ok_or_else(missing)?;
    let status: String = row.try_get("status")?;
    match (approval, status.as_str()) {
        (true, "PENDING_APPROVAL") => {
            verify(&request(&row)?, &service.settings)?;
            sqlx::query("UPDATE engine_installs SET status='PROBING',approved_by=$2 WHERE id=$1")
                .bind(id)
                .bind(&ctx.principal.id)
                .execute(&mut *tx)
                .await?;
            audit(&mut tx, state, ctx, "engines.approve", raw).await?;
        }
        (true, "DISABLED") => {
            return Err(JobsError::illegal(
                "This version was disabled. Sign a new version.",
            ))
        }
        (false, "DISABLED") | (true, _) => return receipt(&row),
        (false, _) => {
            sqlx::query("UPDATE engine_installs SET status='DISABLED' WHERE id=$1")
                .bind(id)
                .execute(&mut *tx)
                .await?;
            sqlx::query("UPDATE engine_versions SET status='DISABLED',state_version=state_version+1 WHERE id=$1")
                .bind(id).execute(&mut *tx).await?;
            audit(&mut tx, state, ctx, "engines.disable", raw).await?;
        }
    }
    let row = sqlx::query("SELECT * FROM engine_installs WHERE id=$1")
        .bind(id)
        .fetch_one(&mut *tx)
        .await?;
    tx.commit().await?;
    receipt(&row)
}

fn request(row: &sqlx::postgres::PgRow) -> Result<EngineInstallRequest, sqlx::Error> {
    Ok(EngineInstallRequest {
        bundle: row.try_get("document")?,
        digest: row.try_get("digest")?,
        signature: row.try_get("signature")?,
    })
}

#[derive(OpenApi)]
#[openapi(
    paths(install, list, approve, disable),
    components(schemas(EngineInstallRequest, EngineInstallReceipt))
)]
struct Doc;

impl ServerModule for Installs {
    fn name(&self) -> &'static str {
        "engine_install"
    }
    fn routes(&self) -> Router<AppState> {
        Router::new()
            .route("/engines", post(install))
            .route("/engine-installs", get(list))
            .route("/engine-installs/{id}/approve", post(approve))
            .route("/engine-installs/{id}/disable", post(disable))
            .layer(Extension(self.clone()))
            .layer(axum::middleware::from_fn(render))
    }
    fn openapi(&self) -> utoipa::openapi::OpenApi {
        // The server nests whole path items. Keep the catalog GET beside our POST.
        let mut doc = Doc::openapi();
        if let Some(path) = doc.paths.paths.get_mut("/engines") {
            path.get = crate::modules::engines::api::openapi()
                .paths
                .paths
                .remove("/engines")
                .and_then(|item| item.get);
        }
        doc
    }
    fn background_tasks(&self) -> Vec<Task> {
        let service = self.clone();
        vec![Task::new(
            "engine_install.probes",
            Role::Background,
            move |cancel| async move {
                loop {
                    if let Err(error) = service.tick().await {
                        tracing::warn!(%error,"adapter probe pass failed");
                    }
                    tokio::select! {
                        ()=cancel.cancelled()=>return Ok(()),
                        ()=tokio::time::sleep(Duration::from_secs(5))=>{}
                    }
                }
            },
        )]
    }
}

/// Pin the adapter's effective settings for both the checkpoint verifier and safety rollback.
pub(crate) fn normalize_verl(name: &str, config: &mut serde_json::Value) {
    if name != "verl"
        || !config.is_object()
        || ["common", "engine"]
            .iter()
            .any(|key| config.get(key).is_some_and(|v| !v.is_object()))
    {
        return;
    }
    // An explicit engine patch (including a rollback) wins over common settings.
    for (key, default) in [
        ("max_steps", serde_json::json!(10)),
        ("learning_rate", serde_json::json!(1e-5)),
    ] {
        let value = config["engine"]
            .get(key)
            .or_else(|| config["common"].get(key))
            .cloned()
            .unwrap_or(default);
        config["common"][key] = value.clone();
        config["engine"][key] = value;
    }
}
