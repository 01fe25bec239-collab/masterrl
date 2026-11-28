//! `pg_dump` backups of the app database (Doc 22 §10): daily and before every migration,
//! newest `keep` kept, restorable in one step.

use super::cluster::{run, Target};
use super::{BundleError, PgBinaries, DATABASE};
use sqlx::{Connection, PgConnection};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};
use time::OffsetDateTime;

/// Backups of one bundled database.
#[derive(Debug)]
pub struct Backups {
    bins: PgBinaries,
    target: Target,
    dir: PathBuf,
    keep: usize,
    busy: tokio::sync::Mutex<()>,
}

impl Backups {
    pub(crate) fn new(bins: PgBinaries, target: Target, dir: PathBuf, keep: usize) -> Self {
        Self {
            bins,
            target,
            dir,
            keep: keep.max(1),
            busy: tokio::sync::Mutex::new(()),
        }
    }

    /// The folder backups go to.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Dumps the database to `masterrl-<UTC time>-<reason>.dump`, then keeps only the
    /// newest `keep`. Returns the new file.
    pub async fn create(&self, reason: &str) -> Result<PathBuf, BundleError> {
        let _one_at_a_time = self.busy.lock().await;
        super::create_private_dir(&self.dir).map_err(|e| {
            BundleError::Backup(format!("could not create {}: {e}", self.dir.display()))
        })?;
        let reason: String = reason
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
            .collect();
        let path = self.dir.join(format!(
            "masterrl-{}-{reason}.dump",
            stamp(OffsetDateTime::now_utc())
        ));
        let partial = path.with_extension("partial");
        let mut cmd = self.target.client(self.bins.tool("pg_dump"));
        cmd.arg("-d")
            .arg(DATABASE)
            .args(["-Fc", "-f"])
            .arg(&partial);
        if let Err(e) = run(cmd, "pg_dump").await {
            let _ = std::fs::remove_file(&partial);
            return Err(BundleError::Backup(e));
        }
        std::fs::rename(&partial, &path)
            .map_err(|e| BundleError::Backup(format!("could not save {}: {e}", path.display())))?;
        for old in self.list()?.into_iter().skip(self.keep) {
            if let Err(e) = std::fs::remove_file(&old) {
                tracing::warn!(file = %old.display(), error = %e, "could not delete an old backup");
            }
        }
        tracing::info!(file = %path.display(), "database backed up");
        Ok(path)
    }

    /// Replaces the app database with `file`. The backup is restored into a database of its
    /// own first; only a complete restore takes the app database's name (open connections to
    /// the old one are ended). A crash at any point leaves either the old or the restored data,
    /// which [`recover`] puts back under the app name when the server next starts.
    pub async fn restore(&self, file: &Path) -> Result<(), BundleError> {
        let _one_at_a_time = self.busy.lock().await;
        let mut conn = admin(&self.target).await?;
        exec(
            &mut conn,
            &format!("DROP DATABASE IF EXISTS {RESTORING} WITH (FORCE)"),
        )
        .await?;
        exec(&mut conn, &format!("CREATE DATABASE {RESTORING}")).await?;
        let mut cmd = self.target.client(self.bins.tool("pg_restore"));
        cmd.arg("-d")
            .arg(RESTORING)
            .args(["--no-owner", "--exit-on-error", "--single-transaction"])
            .arg(file);
        if let Err(e) = run(cmd, "pg_restore").await {
            let _ = exec(&mut conn, &format!("DROP DATABASE IF EXISTS {RESTORING}")).await;
            return Err(BundleError::Backup(e));
        }
        exec(
            &mut conn,
            &format!("DROP DATABASE IF EXISTS {REPLACED} WITH (FORCE)"),
        )
        .await?;
        // No new sessions, then end the open ones, so the rename can run.
        exec(
            &mut conn,
            &format!("ALTER DATABASE {DATABASE} WITH ALLOW_CONNECTIONS false"),
        )
        .await?;
        let renamed = rename_when_idle(&mut conn, DATABASE, REPLACED).await;
        if let Err(e) = renamed {
            let _ = exec(
                &mut conn,
                &format!("ALTER DATABASE {DATABASE} WITH ALLOW_CONNECTIONS true"),
            )
            .await;
            return Err(e);
        }
        exec(
            &mut conn,
            &format!("ALTER DATABASE {RESTORING} RENAME TO {DATABASE}"),
        )
        .await?;
        exec(&mut conn, &format!("DROP DATABASE {REPLACED} WITH (FORCE)")).await?;
        let _ = conn.close().await;
        tracing::warn!(file = %file.display(), "database restored from backup");
        Ok(())
    }

    /// Backup files, newest first.
    pub fn list(&self) -> Result<Vec<PathBuf>, BundleError> {
        let entries = match std::fs::read_dir(&self.dir) {
            Ok(e) => e,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => {
                return Err(BundleError::Backup(format!(
                    "could not list {}: {e}",
                    self.dir.display()
                )))
            }
        };
        let mut files: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("masterrl-") && n.ends_with(".dump"))
            })
            .collect();
        files.sort_by(|a, b| b.cmp(a));
        Ok(files)
    }

    /// True when the newest backup is older than `every`, or there is none.
    pub fn due(&self, every: Duration) -> bool {
        let newest = self.list().ok().and_then(|l| l.into_iter().next());
        let age = newest
            .and_then(|p| std::fs::metadata(p).ok()?.modified().ok())
            .and_then(|m| SystemTime::now().duration_since(m).ok());
        age.is_none_or(|a| a >= every)
    }
}

/// A restore's new data until it is complete.
const RESTORING: &str = "masterrl_restoring";
/// The old data between the restore's two renames.
const REPLACED: &str = "masterrl_replaced";

/// Finishes or undoes a restore that a crash stopped (see [`Backups::restore`]); `conn` is to
/// the `postgres` database. Runs before the app database is opened.
pub(super) async fn recover(conn: &mut PgConnection) -> Result<(), BundleError> {
    let names: Vec<String> =
        sqlx::query_scalar("SELECT datname::text FROM pg_database WHERE datname = ANY($1)")
            .bind([DATABASE, RESTORING, REPLACED])
            .fetch_all(&mut *conn)
            .await
            .map_err(reset_failed)?;
    let has = |n: &str| names.iter().any(|x| x == n);
    if !has(DATABASE) {
        // Only between a restore's two renames, when the restored data is complete.
        let back = if has(RESTORING) { RESTORING } else { REPLACED };
        if has(back) {
            tracing::warn!(from = back, "finishing a restore that was interrupted");
            exec(conn, &format!("ALTER DATABASE {back} RENAME TO {DATABASE}")).await?;
        }
    } else if has(RESTORING) {
        tracing::warn!("dropping a restore that was interrupted before it was complete");
    }
    exec(
        conn,
        &format!("DROP DATABASE IF EXISTS {RESTORING} WITH (FORCE)"),
    )
    .await?;
    exec(
        conn,
        &format!("DROP DATABASE IF EXISTS {REPLACED} WITH (FORCE)"),
    )
    .await?;
    if has(DATABASE) || has(RESTORING) || has(REPLACED) {
        exec(
            conn,
            &format!("ALTER DATABASE {DATABASE} WITH ALLOW_CONNECTIONS true"),
        )
        .await?;
    }
    Ok(())
}

async fn admin(target: &Target) -> Result<PgConnection, BundleError> {
    PgConnection::connect_with(&target.options("postgres"))
        .await
        .map_err(reset_failed)
}

async fn exec(conn: &mut PgConnection, sql: &str) -> Result<(), BundleError> {
    sqlx::raw_sql(sqlx::AssertSqlSafe(sql.to_owned()))
        .execute(conn)
        .await
        .map(|_| ())
        .map_err(reset_failed)
}

/// Ends the sessions on `from` and renames it; a session still exiting is waited for.
async fn rename_when_idle(
    conn: &mut PgConnection,
    from: &str,
    to: &str,
) -> Result<(), BundleError> {
    let mut tries = 0;
    loop {
        sqlx::query("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = $1 AND pid <> pg_backend_pid()")
            .bind(from)
            .execute(&mut *conn)
            .await
            .map_err(reset_failed)?;
        match exec(conn, &format!("ALTER DATABASE {from} RENAME TO {to}")).await {
            Ok(()) => return Ok(()),
            Err(_) if tries < 50 => tries += 1,
            Err(e) => return Err(e),
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

fn reset_failed(e: sqlx::Error) -> BundleError {
    BundleError::Backup(format!("could not reset the database: {e}"))
}

/// `20261115T093000123Z`: sorts by time as text.
fn stamp(t: OffsetDateTime) -> String {
    format!(
        "{:04}{:02}{:02}T{:02}{:02}{:02}{:03}Z",
        t.year(),
        u8::from(t.month()),
        t.day(),
        t.hour(),
        t.minute(),
        t.second(),
        t.millisecond()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamps_sort_by_time() {
        let a = OffsetDateTime::from_unix_timestamp(1_700_000_000).unwrap();
        let b = a + time::Duration::milliseconds(5);
        assert_eq!(stamp(a), "20231114T221320000Z");
        assert!(stamp(a) < stamp(b));
    }
}
