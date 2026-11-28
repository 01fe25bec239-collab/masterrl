//! `GET /desktop/activity`: what the tray, OS notifications and the sleep blocker need.
//!
//! - `running`: jobs that hold or are getting a machine (ALLOCATING … FINALIZING).
//! - `training_active`: a job is training or saving right now (keeps the computer awake).
//! - `changes`: jobs that finished, failed, were cancelled or paused, after `since`.
//!
//! Changes come from the job outbox in snapshot windows. A cursor holds the database snapshot
//! of the previous answer (`lo`); the next answer lists the job events that became visible
//! since (not visible in `lo`, visible in a newer snapshot `hi`). Every committed event becomes
//! visible in exactly one window, so following the cursors lists each once, whatever order
//! the transactions commit in and however long an unrelated transaction stays open. A full
//! page keeps `lo` and `hi` and the position in the window, so the next page goes on there.

use super::{api, Desktop};
use crate::app::AppState;
use crate::modules::jobs::JobsError;
use crate::seams::RequestContext;
use axum::extract::{Query, State};
use axum::{Extension, Json};
use mrl_domain::ids::{JobId, RunId};
use serde::{Deserialize, Serialize};
use sqlx::Row;
use std::sync::Arc;
use time::OffsetDateTime;
use uuid::Uuid;

/// Longest `since` accepted (a snapshot lists the transactions open when it was taken).
const MAX_CURSOR: usize = 16 * 1024;
/// Most jobs listed in `running` and in `changes`.
pub const LIMIT: i64 = 50;

/// States listed in `running`.
pub const RUNNING: [&str; 7] = [
    "ALLOCATING",
    "PREPARING",
    "RUNNING",
    "PAUSING",
    "RESUMING",
    "FINALIZING",
    "CANCELLING",
];
/// States that keep the computer awake.
pub const TRAINING: [&str; 4] = ["PREPARING", "RUNNING", "PAUSING", "FINALIZING"];
/// States the app tells the person about.
pub const NOTIFIED: [&str; 4] = ["COMPLETED", "FAILED", "CANCELLED", "PAUSED"];

/// Query of `GET /desktop/activity`.
#[derive(Debug, Clone, Deserialize, utoipa::IntoParams)]
#[into_params(parameter_in = Query)]
pub struct ActivityQuery {
    /// `cursor` from the previous answer. Omit on the first call.
    pub since: Option<String>,
}

/// A job that holds or is getting a machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, utoipa::ToSchema)]
pub struct DesktopJob {
    /// `job_…`.
    pub job_id: String,
    /// `run_…` for training and evaluation jobs.
    pub run_id: Option<String>,
    /// The run's name, or the job kind.
    pub name: String,
    /// Job state, like `RUNNING`.
    pub state: String,
    /// When it started on a machine.
    #[serde(with = "time::serde::rfc3339::option")]
    #[schema(value_type = Option<String>, format = DateTime)]
    pub started_at: Option<OffsetDateTime>,
}

/// A job that finished, failed, was cancelled or paused.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, utoipa::ToSchema)]
pub struct DesktopJobChange {
    /// `job_…`.
    pub job_id: String,
    /// `run_…` for training and evaluation jobs.
    pub run_id: Option<String>,
    /// The run's name, or the job kind.
    pub name: String,
    /// `COMPLETED`, `FAILED`, `CANCELLED` or `PAUSED`.
    pub state: String,
    /// Grows with every state change of the job; show each `(job_id, state_version)` once.
    pub state_version: i64,
    /// When it changed.
    #[serde(with = "time::serde::rfc3339")]
    #[schema(value_type = String, format = DateTime)]
    pub at: OffsetDateTime,
}

/// Activity on this core.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, utoipa::ToSchema)]
pub struct DesktopActivity {
    /// Pass as `since` next time.
    pub cursor: String,
    /// A job is training or saving right now.
    pub training_active: bool,
    /// Jobs on or getting a machine, oldest first (at most 50).
    pub running: Vec<DesktopJob>,
    /// Committed changes after `since`, in cursor order (at most 50).
    pub changes: Vec<DesktopJobChange>,
}

fn name_of(run_name: Option<String>, kind: &str) -> String {
    run_name.unwrap_or_else(|| {
        let lower = kind.replace('_', " ").to_lowercase();
        format!("{} job", lower)
    })
}

fn run_text(run: Option<Uuid>) -> Option<String> {
    run.map(|r| RunId::from_uuid(r).to_string())
}

/// Where the previous answer stopped.
#[derive(Debug, PartialEq, Eq)]
struct Cursor {
    /// Everything visible in this snapshot was listed.
    lo: String,
    /// Mid-window: the window's end and the last event listed in it.
    page: Option<(String, i64, i64)>,
}

/// `xmin:xmax:xip,…` as PostgreSQL writes a `pg_snapshot`.
fn snapshot_ok(s: &str) -> bool {
    let mut parts = s.split(':');
    let (Some(xmin), Some(xmax), Some(xip), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    let num = |n: &str| !n.is_empty() && n.len() <= 20 && n.bytes().all(|b| b.is_ascii_digit());
    num(xmin)
        && num(xmax)
        && xmin.parse::<u64>().ok() <= xmax.parse::<u64>().ok()
        && (xip.is_empty() || xip.split(',').all(num))
}

fn bad_cursor() -> JobsError {
    crate::error::ApiError::new(
        crate::error::ErrorCode::Pagination,
        "since must be the cursor from the previous answer.",
    )
    .into()
}

/// `lo` or `lo~hi~xid.id`.
fn parse_since(since: &str) -> Result<Cursor, JobsError> {
    if since.len() > MAX_CURSOR {
        return Err(bad_cursor());
    }
    let parts: Vec<&str> = since.split('~').collect();
    match parts[..] {
        [lo] if snapshot_ok(lo) => Ok(Cursor {
            lo: lo.to_owned(),
            page: None,
        }),
        [lo, hi, at] if snapshot_ok(lo) && snapshot_ok(hi) => {
            let (xid, id) = at.split_once('.').ok_or_else(bad_cursor)?;
            match (xid.parse::<i64>(), id.parse::<i64>()) {
                (Ok(xid), Ok(id)) if xid >= 0 && id >= 0 => Ok(Cursor {
                    lo: lo.to_owned(),
                    page: Some((hi.to_owned(), xid, id)),
                }),
                _ => Err(bad_cursor()),
            }
        }
        _ => Err(bad_cursor()),
    }
}

#[utoipa::path(get, path = "/desktop/activity", tag = "desktop", operation_id = "desktop_get_activity",
    params(ActivityQuery),
    responses((status = 200, body = DesktopActivity),
        (status = 400, description = "since is not a cursor (MRL-VAL-005)"),
        (status = 409, description = "A team core (MRL-STATE-300)")))]
/// Running jobs and recent changes, for the tray, notifications and the sleep blocker.
pub async fn get_activity(
    State(state): State<AppState>,
    Extension(desktop): Extension<Arc<Desktop>>,
    ctx: RequestContext,
    Query(q): Query<ActivityQuery>,
) -> Result<Json<DesktopActivity>, JobsError> {
    api::guard(&state, &ctx).await?;
    let since = q.since.as_deref().map(parse_since).transpose()?;
    let pool = desktop.db.pool();
    let running = sqlx::query(
        "SELECT j.id, j.run_id, j.kind, j.state, j.started_at, r.name
           FROM jobs j LEFT JOIN runs r ON r.id = j.run_id
          WHERE j.state = ANY($1)
          ORDER BY j.started_at NULLS LAST, j.id LIMIT $2",
    )
    .bind(&RUNNING[..])
    .bind(LIMIT)
    .fetch_all(pool)
    .await?
    .into_iter()
    .map(|row| -> Result<DesktopJob, sqlx::Error> {
        let kind: String = row.try_get("kind")?;
        Ok(DesktopJob {
            job_id: JobId::from_uuid(row.try_get("id")?).to_string(),
            run_id: run_text(row.try_get("run_id")?),
            name: name_of(row.try_get("name")?, &kind),
            state: row.try_get("state")?,
            started_at: row.try_get("started_at")?,
        })
    })
    .collect::<Result<Vec<_>, _>>()?;
    let training_active: bool =
        sqlx::query_scalar("SELECT EXISTS (SELECT 1 FROM jobs WHERE state = ANY($1))")
            .bind(&TRAINING[..])
            .fetch_one(pool)
            .await?;
    let (cursor, changes) = match since {
        None => (current_snapshot(pool).await?, Vec::new()),
        Some(since) => changes_after(pool, since).await?,
    };
    Ok(Json(DesktopActivity {
        cursor,
        training_active,
        running,
        changes,
    }))
}

async fn current_snapshot(pool: &sqlx::PgPool) -> Result<String, sqlx::Error> {
    sqlx::query_scalar("SELECT pg_current_snapshot()::text")
        .fetch_one(pool)
        .await
}

/// The changes in the cursor's window (one page), and the cursor for the next call.
async fn changes_after(
    pool: &sqlx::PgPool,
    since: Cursor,
) -> Result<(String, Vec<DesktopJobChange>), JobsError> {
    let (hi, xid, id) = match since.page {
        Some(page) => page,
        None => (current_snapshot(pool).await?, 0, 0),
    };
    let rows = sqlx::query(
        "SELECT j.id, j.run_id, j.kind, o.payload->>'to' AS state,
                o.aggregate_seq AS state_version, o.created_at, r.name,
                o.xid::text::bigint AS xid, o.id AS outbox_id
           FROM outbox_events o JOIN jobs j ON j.id = o.aggregate_id
           LEFT JOIN runs r ON r.id = j.run_id
          WHERE o.xid >= pg_snapshot_xmin($1::text::pg_snapshot)
            AND o.xid < pg_snapshot_xmax($2::text::pg_snapshot)
            AND NOT pg_visible_in_snapshot(o.xid, $1::text::pg_snapshot)
            AND pg_visible_in_snapshot(o.xid, $2::text::pg_snapshot)
            AND (o.xid, o.id) > (($3::bigint)::text::xid8, $4)
            AND o.aggregate_kind = 'job' AND o.payload->>'to' = ANY($5)
          ORDER BY o.xid, o.id LIMIT $6",
    )
    .bind(&since.lo)
    .bind(&hi)
    .bind(xid)
    .bind(id)
    .bind(&NOTIFIED[..])
    .bind(LIMIT)
    .fetch_all(pool)
    .await
    // A snapshot PostgreSQL can't read (edited by hand) is a bad cursor; any other error is
    // the core's, and the app keeps its cursor for the next try.
    .map_err(|e| match e {
        sqlx::Error::Database(d) if d.code().as_deref() == Some("22P02") => bad_cursor(),
        other => JobsError::from(other),
    })?;
    let cursor = match rows.last().filter(|_| rows.len() as i64 == LIMIT) {
        Some(last) => {
            let xid: i64 = last.try_get("xid")?;
            let id: i64 = last.try_get("outbox_id")?;
            format!("{}~{hi}~{xid}.{id}", since.lo)
        }
        None => hi,
    };
    let mut changes = Vec::with_capacity(rows.len());
    for row in rows {
        let kind: String = row.try_get("kind")?;
        changes.push(DesktopJobChange {
            job_id: JobId::from_uuid(row.try_get("id")?).to_string(),
            run_id: run_text(row.try_get("run_id")?),
            name: name_of(row.try_get("name")?, &kind),
            state: row.try_get("state")?,
            state_version: row.try_get("state_version")?,
            at: row.try_get("created_at")?,
        });
    }
    Ok((cursor, changes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobs_without_a_run_are_named_by_kind() {
        assert_eq!(name_of(None, "DATA_PREP"), "data prep job");
        assert_eq!(name_of(Some("sft-1".into()), "TRAIN"), "sft-1");
    }

    #[test]
    fn since_must_be_a_cursor() {
        for bad in [
            "yesterday",
            "2026-11-27T10:00:00Z",
            "12:34",
            "9:3:",
            "3:9:x",
            "3:9:~3:9:~1",
            "3:9:~3:9:~1.-2",
        ] {
            assert!(parse_since(bad).is_err(), "{bad}");
        }
        assert_eq!(
            parse_since("3:9:4,6").ok(),
            Some(Cursor {
                lo: "3:9:4,6".into(),
                page: None
            })
        );
        assert_eq!(
            parse_since("3:9:4~10:10:~7.42").ok().and_then(|c| c.page),
            Some(("10:10:".to_owned(), 7, 42))
        );
    }
}
