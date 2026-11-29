//! The invariant checker (Doc 12 §6) behind `just invariants`: P21's scheduler rules
//! ([`mrl_server::modules::scheduler::invariants::check`]) plus the run and checkpoint rules
//! below. One checker: chaos and end-to-end tests call [`check`], the command prints it.
//!
//! - no COMPLETED training run without a COMMITTED final checkpoint;
//! - a run's latest checkpoint is COMMITTED;
//! - no checkpoint committed from a fenced epoch (another epoch than its attempt's, or after
//!   its attempt was lost or killed);
//! - P21: at most one live attempt per job, live attempts at their job's epoch, one holder per
//!   GPU, reservations within each machine's capacity, no reservation held by a finished job.

use mrl_server::db::Db;

const RULES: [(&str, &str); 3] = [
    (
        "completed training runs without a committed final checkpoint",
        "SELECT r.id::text FROM runs r JOIN jobs j ON j.run_id = r.id
           LEFT JOIN checkpoints c ON c.id = r.final_checkpoint_id
         WHERE j.state = 'COMPLETED' AND j.kind = 'TRAIN'
           AND (c.id IS NULL OR c.state <> 'COMMITTED' OR NOT c.is_final)",
    ),
    (
        "runs whose latest checkpoint is not committed",
        "SELECT r.id::text FROM runs r JOIN checkpoints c ON c.id = r.latest_committed_checkpoint_id
         WHERE c.state <> 'COMMITTED'",
    ),
    (
        "checkpoints committed from a fenced epoch",
        // Older checkpoints lack a saved fence. The outbox ids provide ordering while retained.
        "SELECT c.id::text FROM checkpoints c JOIN job_attempts a ON a.id = c.attempt_id
         WHERE c.committed_at IS NOT NULL
           AND (c.attempt_epoch <> a.epoch
             OR c.attempt_epoch <> c.p31_commit_epoch
             OR (a.state IN ('LOST', 'KILLED') AND c.committed_at > a.ended_at)
             OR (c.p31_commit_epoch IS NULL AND EXISTS (SELECT 1 FROM job_attempts newer
                         LEFT JOIN outbox_events launched ON launched.aggregate_kind = 'attempt'
                              AND launched.aggregate_id = newer.id AND launched.aggregate_seq = 0
                              AND launched.type = 'attempt.created'
                         LEFT JOIN outbox_events committed ON committed.aggregate_kind = 'checkpoint'
                              AND committed.aggregate_id = c.id AND committed.type = 'checkpoint.committed'
                         WHERE newer.job_id = a.job_id AND newer.epoch > a.epoch
                           AND coalesce(launched.id < committed.id, newer.started_at <= c.committed_at))))",
    ),
];

/// Every broken rule, one plain line each (`what: ids`). Empty: all hold.
pub async fn check(db: &Db) -> Result<Vec<String>, sqlx::Error> {
    let mut out = mrl_server::modules::scheduler::invariants::check(db).await?;
    for (what, sql) in RULES {
        let ids: Vec<String> = sqlx::query_scalar(sql).fetch_all(db.pool()).await?;
        if !ids.is_empty() {
            out.push(format!("{what}: {}", ids.join(", ")));
        }
    }
    Ok(out)
}
