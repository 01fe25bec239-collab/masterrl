//! Team membership, desktop connections and the headless service.
pub(crate) mod access;
mod api;
mod desktop;
mod install;
mod projects;

use crate::{
    db::Db,
    modules::{audit, tenancy},
    seams::{AuditOutcome, AuditSink, SeamError, StartupStep},
    AppState, Config, Mode, ServerModule,
};
use axum::{
    routing::{get, post},
    Extension, Router,
};
use mrl_domain::{ids::OrgId, rbac::Role};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use utoipa::OpenApi;
use uuid::Uuid;

/// A team server trusts its configured first owner only on first boot.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TeamConfig {
    /// Initial organization on a fresh team server.
    pub bootstrap: Option<Bootstrap>,
    /// Exact origins a Solo installation may send its Supabase access token to.
    pub trusted_cores: Vec<String>,
    /// Trusted installation packages for the target OS and CPU.
    pub builds: Option<std::path::PathBuf>,
}

/// The initial team identity, written by the installer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bootstrap {
    /// Supabase user ID of the installer.
    pub owner: String,
    /// Display name.
    pub name: String,
    /// Address members use.
    pub address: String,
    /// Network path.
    pub transport: String,
}

fn transport(v: &str) -> bool {
    matches!(v, "ssh" | "lan" | "tailscale" | "cloudflare_tunnel")
}
fn origin(v: &str) -> bool {
    let Ok(u) = url::Url::parse(v) else {
        return false;
    };
    (u.scheme() == "https"
        || (u.scheme() == "http"
            && matches!(u.host_str(), Some("127.0.0.1" | "[::1]"))
            && u.port().is_some()))
        && v.len() <= 256
        && u.origin().ascii_serialization() == v
        && u.host().is_some()
}
fn valid_name(v: &str) -> bool {
    !v.trim().is_empty()
        && v.chars().count() <= 100
        && !v.chars().any(char::is_control)
        && crate::modules::sync::find_secret(&serde_json::json!(v), "").is_none()
}

impl TeamConfig {
    /// Problems that must be fixed before starting the server.
    pub fn problems(&self) -> Vec<String> {
        let mut p = Vec::new();
        if self.bootstrap.as_ref().is_some_and(|b| {
            !valid_name(&b.name)
                || !transport(&b.transport)
                || !origin(&b.address)
                || Uuid::parse_str(&b.owner).is_err()
        }) {
            p.push(
                "Check the team owner ID, team name, transport and HTTPS server address.".into(),
            );
        }
        if self.trusted_cores.iter().any(|a| !origin(a)) {
            p.push("Use an HTTPS origin without a trailing slash in team.trusted_cores.".into());
        }
        p
    }
}

/// Team routes and scheduling maintenance.
pub struct TeamModule {
    db: Db,
    config: Config,
}
impl TeamModule {
    /// Build using the app's configuration.
    pub fn new(db: Db, config: &Config) -> Self {
        Self {
            db,
            config: config.clone(),
        }
    }
}

// A rolled-back scheduler can narrow requests again after migration 43002.
// Drain its saved originals atomically so later edits survive every restart.
struct RestoreRequests(Db);
#[async_trait::async_trait]
impl StartupStep for RestoreRequests {
    fn name(&self) -> &str {
        "team.restore_requests"
    }
    async fn run(&self) -> Result<(), SeamError> {
        let mut tx = self.0.begin().await?;
        let restored = sqlx::query_as::<_, (Uuid, Uuid)>(
            "WITH saved AS (DELETE FROM team_requests RETURNING job_id,original)
             UPDATE jobs j SET resource_request=s.original FROM saved s WHERE j.id=s.job_id
               AND j.state NOT IN ('COMPLETED','FAILED','CANCELLED','REJECTED')
               AND j.resource_request IS DISTINCT FROM s.original RETURNING j.org_id,j.id",
        )
        .fetch_all(&mut *tx)
        .await
        .map_err(crate::db::DbError::from)?;
        let sink = audit::PgAuditSink::new(self.0.clone());
        for (org, job) in restored {
            sink.record_in(
                &mut tx,
                audit::event(
                    time::OffsetDateTime::now_utc(),
                    "team.install",
                    Some(&OrgId::from_uuid(org).to_string()),
                    self.name(),
                    &mrl_domain::ids::JobId::from_uuid(job).to_string(),
                    AuditOutcome::Success,
                    "team.install",
                ),
            )
            .await?;
        }
        tx.commit().await.map_err(crate::db::DbError::from)?;
        Ok(())
    }
}

struct FirstBoot(Db, Bootstrap);
#[async_trait::async_trait]
impl StartupStep for FirstBoot {
    fn name(&self) -> &str {
        "team.install"
    }
    async fn run(&self) -> Result<(), SeamError> {
        let Self(db, b) = self;
        let mut tx = db.begin().await?;
        sqlx::query("SELECT pg_advisory_xact_lock(43001)")
            .execute(&mut *tx)
            .await
            .map_err(crate::db::DbError::from)?;
        let sub = Uuid::parse_str(&b.owner)
            .map_err(|_| SeamError::new("team", "Check the owner's Supabase ID."))?;
        if let Some((id, address)) =
            sqlx::query_as::<_, (Uuid, String)>("SELECT org_id,address FROM team_settings LIMIT 1")
                .fetch_optional(&mut *tx)
                .await
                .map_err(crate::db::DbError::from)?
        {
            // The original installer may since have transferred ownership. Never rebind it.
            let installed=sqlx::query_scalar::<_,bool>(
                "SELECT EXISTS(SELECT FROM audit_events a JOIN users u ON u.id=team_author(a.actor)
                    WHERE a.action='team.create' AND a.org_id=$1 AND a.outcome='success' AND u.supabase_user_id=$2)")
                .bind(OrgId::from_uuid(id).to_string()).bind(sub)
                .fetch_one(&mut *tx).await.map_err(crate::db::DbError::from)?;
            if address != b.address || !installed {
                return Err(SeamError::new(
                    "team",
                    "Check the original team address and installer account before upgrading.",
                ));
            }
            return Ok(());
        }
        let org = OrgId::new();
        let mut key = [0u8; 32];
        getrandom::fill(&mut key)
            .map_err(|_| SeamError::new("team", "The server could not create its signing key."))?;
        sqlx::query("INSERT INTO organizations(id,slug,name,kind) VALUES($1,'team',$2,'team')")
            .bind(org.as_uuid())
            .bind(&b.name)
            .execute(&mut *tx)
            .await
            .map_err(crate::db::DbError::from)?;
        sqlx::query("INSERT INTO workspaces(id,org_id,slug,name) VALUES($1,$2,'default','Team')")
            .bind(Uuid::now_v7())
            .bind(org.as_uuid())
            .execute(&mut *tx)
            .await
            .map_err(crate::db::DbError::from)?;
        sqlx::query(
            "INSERT INTO team_settings(org_id,address,transport,signing_key) VALUES($1,$2,$3,$4)",
        )
        .bind(org.as_uuid())
        .bind(&b.address)
        .bind(&b.transport)
        .bind(key.as_slice())
        .execute(&mut *tx)
        .await
        .map_err(crate::db::DbError::from)?;
        sqlx::query("INSERT INTO compute_pools(id,org_id,name,scheduling_policy) VALUES($1,$2,'Shared machines',$3)")
            .bind(Uuid::now_v7())
            .bind(org.as_uuid())
            .bind(serde_json::json!({"placement":"fair_share"}))
            .execute(&mut *tx)
            .await
            .map_err(crate::db::DbError::from)?;
        let owner = tenancy::upsert_supabase_user_in(
            &mut tx,
            &tenancy::Profile {
                supabase_user_id: sub,
                email: None,
                display_name: "Team owner".into(),
                avatar_url: None,
            },
        )
        .await?;
        tenancy::bind_role(&mut tx, org, owner, Role::Owner, tenancy::Scope::Org).await?;
        audit::PgAuditSink::new(db.clone())
            .record_in(
                &mut tx,
                audit::event(
                    time::OffsetDateTime::now_utc(),
                    &owner.to_string(),
                    Some(&org.to_string()),
                    "team.create",
                    &org.to_string(),
                    AuditOutcome::Success,
                    "team.install",
                ),
            )
            .await?;
        tx.commit().await.map_err(crate::db::DbError::from)?;
        Ok(())
    }
}

#[derive(OpenApi)]
#[openapi(paths(api::join,api::manage,api::overview,api::history,desktop::connect,desktop::workspace,desktop::upload_part,install::install,projects::import),
components(schemas(api::TeamJoin,api::TeamChange,api::TeamReply,api::TeamMember,api::TeamMachine,
api::TeamOverview,api::TeamHistory,api::TeamIdentity,crate::modules::usage::TeamUsage,crate::modules::usage::TeamWaiting,
crate::modules::quotas::TeamLimits,desktop::TeamConnect,desktop::TeamRequest,install::TeamInstall,projects::TeamProject,projects::TeamExperiment,projects::TeamRun)),
tags((name="team",description="Team access, machines and GPU sharing.")))]
struct Doc;
impl ServerModule for TeamModule {
    fn name(&self) -> &'static str {
        "team"
    }
    fn openapi(&self) -> utoipa::openapi::OpenApi {
        Doc::openapi()
    }
    // Caller verifies the session and refuses replay keys before reading any secret.
    fn public_routes(&self) -> Router<AppState> {
        Router::new()
            .route("/team/join", post(api::join))
            .route("/team/{org}/manage", post(api::manage))
            .route("/team/{org}/import", post(projects::import))
            .route("/team/{org}/overview", get(api::overview))
            .route("/team/{org}/history", get(api::history))
            .route(
                "/team/workspace/uploads/{up}/parts/{n}",
                axum::routing::put(desktop::upload_part),
            )
            .route("/team/desktop", post(desktop::connect))
            .route(
                "/team/workspace",
                post(desktop::workspace).layer(axum::extract::DefaultBodyLimit::max(32 << 20)),
            )
            .route("/team/install", post(install::install))
            .route_layer(axum::middleware::from_fn(
                crate::modules::jobs::error::render,
            ))
            .layer(Extension(self.db.clone()))
    }
    fn startup_steps(&self) -> Vec<Arc<dyn StartupStep>> {
        let mut steps: Vec<Arc<dyn StartupStep>> = vec![];
        if self.config.server.mode == Mode::Team {
            if let Some(b) = &self.config.team.bootstrap {
                steps.push(Arc::new(FirstBoot(self.db.clone(), b.clone())));
            }
            steps.push(Arc::new(RestoreRequests(self.db.clone())));
        }
        steps
    }
    fn background_tasks(&self) -> Vec<crate::app::Task> {
        if self.config.server.mode == Mode::Team {
            vec![crate::modules::policy::maintenance(
                self.db.clone(),
                &self.config,
            )]
        } else {
            vec![]
        }
    }
}
