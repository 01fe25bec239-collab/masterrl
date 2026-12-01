//! `machine_installs`: one row per install, with its steps as they happen.
//!
//! A running install renews `alive_at` with every step and every few seconds while a step
//! runs. A row whose `alive_at` stops moving (the core was stopped or crashed mid-install) is
//! closed as FAILED by [`close_abandoned`], so the person can run it again; re-runs pick up
//! where it stopped (the steps are idempotent).

use crate::db::{Db, Tx};
use crate::transports::Check;
use serde::Serialize;
use serde_json::{json, Value};
use time::OffsetDateTime;
use uuid::Uuid;

/// A running install's `alive_at` older than this means it stopped.
pub const ABANDONED_AFTER_SECONDS: i64 = 60;

/// An install, as stored.
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct InstallRow {
    /// Row id.
    pub id: Uuid,
    /// Owning org (`None`: no org, like the Solo owner).
    pub org_id: Option<Uuid>,
    /// The pool the machine joins.
    pub pool_id: Uuid,
    /// `this_computer`, or the SSH host or `~/.ssh/config` alias.
    pub target: String,
    /// SSH port given (else from `~/.ssh/config`, else 22).
    pub ssh_port: Option<i32>,
    /// SSH user given (else from `~/.ssh/config`, else this account).
    pub ssh_user: Option<String>,
    /// RUNNING, SUCCEEDED or FAILED.
    pub state: String,
    /// Steps so far.
    pub steps: Value,
    /// The failing step's code.
    pub code: Option<String>,
    /// The failing step's detail.
    pub detail: Option<String>,
    /// An unknown host key's fingerprint, to confirm.
    pub fingerprint: Option<String>,
    /// What was found (`Platform` JSON).
    pub platform: Option<Value>,
    /// The machine, once enrolled.
    pub node_id: Option<Uuid>,
    /// Who started it.
    pub created_by: String,
    /// Started.
    pub created_at: OffsetDateTime,
    /// Ended.
    pub finished_at: Option<OffsetDateTime>,
}

const COLS: &str = "id, org_id, pool_id, target, ssh_port, ssh_user, state, steps, code, detail, \
                    fingerprint, platform, node_id, created_by, created_at, finished_at";

/// One step as stored and shown.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Step {
    /// Step name, like `upload`.
    pub name: String,
    /// Whether it worked.
    pub ok: bool,
    /// What happened, in plain words.
    pub detail: String,
}

impl From<Step> for Check {
    fn from(s: Step) -> Self {
        Check {
            name: s.name,
            ok: s.ok,
            detail: s.detail,
        }
    }
}

/// What a new install is for.
#[derive(Debug, Clone)]
pub struct NewInstall {
    /// Owning org.
    pub org_id: Option<Uuid>,
    /// Pool to join.
    pub pool_id: Uuid,
    /// `this_computer` or the SSH host.
    pub target: String,
    /// SSH port.
    pub ssh_port: Option<u16>,
    /// SSH user.
    pub ssh_user: Option<String>,
    /// The node an update is allowed to change.
    pub node_id: Option<Uuid>,
    /// Who.
    pub created_by: String,
}

/// Creates a RUNNING install in `tx`. `None`: one is already running for this target in the
/// pool.
pub async fn create(tx: &mut Tx, new: &NewInstall) -> Result<Option<InstallRow>, sqlx::Error> {
    close_abandoned_in(tx).await?;
    sqlx::query_as::<_, InstallRow>(sqlx::AssertSqlSafe(format!(
        "INSERT INTO machine_installs (id, org_id, pool_id, target, ssh_port, ssh_user, created_by, node_id)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
         ON CONFLICT DO NOTHING RETURNING {COLS}"
    )))
    .bind(Uuid::now_v7())
    .bind(new.org_id)
    .bind(new.pool_id)
    .bind(&new.target)
    .bind(new.ssh_port.map(i32::from))
    .bind(&new.ssh_user)
    .bind(&new.created_by)
    .bind(new.node_id)
    .fetch_optional(&mut **tx)
    .await
}

/// The install `id`, if it exists.
pub async fn get(db: &Db, id: Uuid) -> Result<Option<InstallRow>, sqlx::Error> {
    sqlx::query_as::<_, InstallRow>(sqlx::AssertSqlSafe(format!(
        "SELECT {COLS} FROM machine_installs WHERE id = $1"
    )))
    .bind(id)
    .fetch_optional(db.pool())
    .await
}

/// Adds a step (only while the install runs).
pub async fn step(db: &Db, id: Uuid, step: &Step) -> Result<(), sqlx::Error> {
    sqlx::query(
        "UPDATE machine_installs SET steps = steps || $2::jsonb, alive_at = now()
         WHERE id = $1 AND state = 'RUNNING'",
    )
    .bind(id)
    .bind(json!([step]))
    .execute(db.pool())
    .await?;
    Ok(())
}

/// Renews `alive_at` while a long step runs.
pub async fn alive(db: &Db, id: Uuid) -> Result<(), sqlx::Error> {
    sqlx::query("UPDATE machine_installs SET alive_at = now() WHERE id = $1 AND state = 'RUNNING'")
        .bind(id)
        .execute(db.pool())
        .await?;
    Ok(())
}

/// Records what was found and the machine once known.
pub async fn found(
    db: &Db,
    id: Uuid,
    platform: Option<&Value>,
    node: Option<Uuid>,
) -> Result<(), sqlx::Error> {
    sqlx::query(
        "UPDATE machine_installs SET platform = COALESCE($2, platform), node_id = COALESCE($3, node_id)
         WHERE id = $1",
    )
    .bind(id)
    .bind(platform)
    .bind(node)
    .execute(db.pool())
    .await?;
    Ok(())
}

/// Ends the install: SUCCEEDED, or FAILED with the failing step's code and detail.
pub async fn finish(
    db: &Db,
    id: Uuid,
    failure: Option<&super::InstallError>,
) -> Result<(), sqlx::Error> {
    sqlx::query(
        "UPDATE machine_installs SET state = $2, code = $3, detail = $4, fingerprint = $5,
                finished_at = now(), alive_at = now()
         WHERE id = $1 AND state = 'RUNNING'",
    )
    .bind(id)
    .bind(if failure.is_some() {
        "FAILED"
    } else {
        "SUCCEEDED"
    })
    .bind(failure.map(|f| f.code.as_str()))
    .bind(failure.map(|f| f.detail.as_str()))
    .bind(failure.and_then(|f| f.fingerprint.as_deref()))
    .execute(db.pool())
    .await?;
    Ok(())
}

async fn close_abandoned_in(tx: &mut Tx) -> Result<u64, sqlx::Error> {
    Ok(sqlx::query(
        "UPDATE machine_installs
            SET state = 'FAILED', code = $1, finished_at = now(),
                detail = 'The app stopped during this install. Run it again: it picks up where it stopped.'
          WHERE state = 'RUNNING' AND alive_at < now() - make_interval(secs => $2)",
    )
    .bind(super::codes::COMMAND_FAILED)
    .bind(ABANDONED_AFTER_SECONDS as f64)
    .execute(&mut **tx)
    .await?
    .rows_affected())
}

/// Closes installs whose core stopped mid-way (FAILED, with a plain reason).
pub async fn close_abandoned(db: &Db) -> Result<u64, sqlx::Error> {
    let mut tx = db.begin().await.map_err(sqlx_of)?;
    let n = close_abandoned_in(&mut tx).await?;
    tx.commit().await?;
    Ok(n)
}

fn sqlx_of(e: crate::db::DbError) -> sqlx::Error {
    match e {
        crate::db::DbError::Query(q) | crate::db::DbError::Unavailable(q) => q,
        other => sqlx::Error::Protocol(other.to_string()),
    }
}
