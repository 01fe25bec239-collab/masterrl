//! The leader-elected scheduler loop. One tick, in order:
//!
//! 1. Gap check (D-04-09): if the last tick (any leader) is older than
//!    `outage_threshold_seconds`, every live lease is extended by one lease length first, so a
//!    control-plane outage never makes an attempt LOST.
//! 2. Retries due: RETRY_WAIT → QUEUED.
//! 3. Leases: mirror the gateway's grants (the launch row's last renewal + the pool's lease)
//!    onto attempts and reservations; past lease + grace → LOST (epoch bump, GPUs
//!    quarantined, job retries); unused HELD holds past their lease expire.
//! 4. Launches to send (or that never took).
//! 5. Controls: cancels for CANCELLING jobs, pauses for PAUSING jobs, fenced cancels for
//!    quarantined attempts, holds on removed machines released.
//! 6. FINALIZING jobs verified.
//! 7. The queue: admission, placement, hold + launch in one transaction.
//!
//! Placement rechecks the job and capacity under lock. The `one_holder_per_gpu` index
//! protects allocations even if leadership changes mid-tick (D-04-08).

use super::control::{self, cancel, end_unstarted, lock_job, refuse_pause};
use super::launch::{self, attempt_ref, latest_command};
use super::pipeline::{
    Admission, Demand, Fit, Placement, PlacementHints, PoolInfo, QueuedJob, Resume,
};
use super::reservations::{self, NewReservation};
use super::{codes, pools, Core, SchedError, WAKE_CHANNEL};
use crate::db::LeaderElection;
use crate::modules::compute::NodeCapacity;
use crate::modules::doctor::link::MeasuredLink;
use crate::modules::jobs::{JobChange, JobRow, JobSpec, JobTransitions};
use crate::modules::nodes::commands::NewCommand;
use mrl_domain::failure::FailureClass;
use mrl_domain::ids::{AttemptId, JobId, NodeId};
use mrl_domain::resources::ReservationOwner;
use mrl_domain::state::{JobAttemptState, JobEvent, JobState, Owner, ReservationEvent};
use mrl_proto::agent::v1::command::Kind;
use mrl_proto::agent::v1::PauseAttempt;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// Runs the loop while this replica leads `scheduler`.
pub async fn run(core: Arc<Core>, cancel: CancellationToken) {
    let election = LeaderElection::new(core.db.clone(), "scheduler", Duration::from_secs(10));
    election
        .run(cancel, |lead| {
            let core = core.clone();
            async move {
                *core.queue_scan.lock().await = QueueScan::default();
                let since = Instant::now();
                let every = Duration::from_secs(core.cfg.tick_seconds);
                loop {
                    once(&core, since.elapsed()).await;
                    tokio::select! {
                        () = lead.cancelled() => return Ok(()),
                        () = core.wake.notified() => {}
                        () = tokio::time::sleep(every) => {}
                    }
                }
            }
        })
        .await;
}

/// Wakes the loop when any replica notifies [`WAKE_CHANNEL`].
pub async fn listen(core: Arc<Core>, cancel: CancellationToken) {
    while !cancel.is_cancelled() {
        let listener = async {
            let mut l = sqlx::postgres::PgListener::connect_with(core.db.pool()).await?;
            l.listen(WAKE_CHANNEL).await?;
            loop {
                l.recv().await?;
                core.wake.notify_one();
            }
            #[allow(unreachable_code)]
            Ok::<(), sqlx::Error>(())
        };
        tokio::select! {
            () = cancel.cancelled() => return,
            r = listener => if let Err(e) = r {
                tracing::debug!(error = %e, "scheduler wake listener stopped; the tick runs meanwhile");
            }
        }
        tokio::select! {
            () = cancel.cancelled() => return,
            () = tokio::time::sleep(Duration::from_secs(1)) => {}
        }
    }
}

fn log(pass: &str, r: Result<(), SchedError>) {
    if let Err(e) = r {
        if e.is_race() {
            tracing::debug!(pass, error = %e, "scheduler step lost a race; it runs again next tick");
        } else {
            tracing::warn!(pass, error = %e, "scheduler step failed");
        }
    }
}

/// One tick (public for tests: drive the scheduler step by step).
pub async fn once(core: &Core, leader_for: Duration) {
    if let Err(e) = gap(core).await {
        log("gap", Err(e));
        return;
    }
    log("recovery", recoveries(core).await);
    log("retries", retries(core).await);
    log("leases", leases(core).await);
    log("launches", launches(core, leader_for).await);
    log("controls", controls(core).await);
    log("finalize", finalize_all(core).await);
    log("scrub", scrub(core).await);
    log("queue", queue(core, leader_for).await);
}

/// Empties the payload of every `UpdateCredentials` command that can never be sent again, so
/// secret values don't stay in the database. An unsent EXPIRED command of a still PENDING
/// attempt is kept: the gap pass may send it again.
async fn scrub(core: &Core) -> Result<(), SchedError> {
    sqlx::query(
        "UPDATE agent_commands c SET payload = ''::bytea
         WHERE c.kind = 'UpdateCredentials' AND octet_length(c.payload) > 0
           AND c.state NOT IN ('PENDING','SENT')
           AND (c.state <> 'EXPIRED' OR c.sent_at IS NOT NULL OR NOT EXISTS (
             SELECT 1 FROM job_attempts a WHERE a.id = c.attempt_id AND a.state = 'PENDING'))",
    )
    .execute(core.db.pool())
    .await?;
    Ok(())
}

async fn gap(core: &Core) -> Result<(), SchedError> {
    let mut tx = core.db.begin().await?;
    let gap: Option<f64> = sqlx::query_scalar(
        "SELECT extract(epoch from now() - last_tick_at)::float8 FROM scheduler_ticks WHERE id = 1 FOR UPDATE",
    )
    .fetch_optional(&mut *tx)
    .await?;
    let threshold = core.cfg.outage_threshold_seconds as f64;
    if gap.is_none_or(|g| g > threshold) {
        let n = sqlx::query(
            "UPDATE job_attempts a SET lease_expires_at = GREATEST(a.lease_expires_at, now() + p.attempt_lease_ttl)
             FROM resource_reservations r JOIN compute_pools p ON p.id = r.pool_id
             WHERE r.attempt_id = a.id AND a.state IN ('LAUNCHING','RUNNING')",
        )
        .execute(&mut *tx)
        .await?
        .rows_affected();
        sqlx::query(
            "UPDATE resource_reservations r SET lease_expires_at = GREATEST(r.lease_expires_at, now() + p.attempt_lease_ttl)
             FROM compute_pools p WHERE p.id = r.pool_id AND r.state IN ('HELD','ACTIVE','RELEASING')",
        )
        .execute(&mut *tx)
        .await?;
        if let Some(elapsed) = gap {
            sqlx::query(
                "UPDATE agent_commands c SET deadline_at = LEAST(deadline_at + make_interval(secs => $1), not_after),
                   state = CASE WHEN state = 'EXPIRED' THEN 'PENDING' ELSE state END
                 WHERE kind IN ('LaunchAttempt','StageArtifacts','UpdateCredentials','CancelAttempt','PauseAttempt')
                   AND (not_after IS NULL OR not_after > now())
                   AND EXISTS (SELECT 1 FROM attempt_placements p
                     JOIN job_attempts a ON a.id = p.attempt_id JOIN jobs j ON j.id = a.job_id
                     WHERE p.attempt_id = c.attempt_id AND p.node_id = c.node_id AND a.epoch = c.epoch
                       AND (c.kind = 'CancelAttempt' OR
                         (j.current_attempt_id = a.id AND j.epoch = a.epoch AND (
                           (c.kind = 'PauseAttempt' AND j.state = 'PAUSING') OR
                           (c.kind IN ('LaunchAttempt','StageArtifacts','UpdateCredentials')
                               AND j.state = 'PREPARING' AND a.state = 'PENDING')
                         )))
                   )
                   AND deadline_at BETWEEN now() - make_interval(secs => $1) AND now()
                   AND (state IN ('PENDING','SENT') OR (
                     state = 'EXPIRED' AND sent_at IS NULL
                       AND NOT EXISTS (SELECT 1 FROM agent_commands newer
                         WHERE newer.node_id = c.node_id AND newer.seq > c.seq AND newer.sent_at IS NOT NULL)
                   ))",
            )
            .bind(elapsed)
            .execute(&mut *tx)
            .await?;
            tracing::warn!(
                gap_seconds = gap,
                extended = n,
                "the scheduler was not running for a while; live leases were extended"
            );
        }
    }
    sqlx::query(
        "INSERT INTO scheduler_ticks (id, last_tick_at) VALUES (1, now())
         ON CONFLICT (id) DO UPDATE SET last_tick_at = now()",
    )
    .execute(&mut *tx)
    .await?;
    tx.commit().await?;
    Ok(())
}

// An ended current attempt with its job still active means fate was deferred.
// Reuse the original failure and the same locked decision after a restart too.
async fn recoveries(core: &Core) -> Result<(), SchedError> {
    let pending: Vec<(Uuid, Uuid)> = sqlx::query_as(
        "SELECT a.org_id, a.id FROM jobs j JOIN job_attempts a
           ON a.id = j.current_attempt_id AND a.job_id = j.id AND a.org_id = j.org_id
         WHERE j.kind = 'TRAIN' AND j.state IN ('PREPARING','RUNNING','PAUSING','FINALIZING')
           AND a.state IN ('LOST','EXITED_ERROR','KILLED')
           AND split_part(a.failure_class, '/', 1) = 'NODE_LOST'",
    )
    .fetch_all(core.db.pool())
    .await?;
    for (org, id) in pending {
        log(
            "recovery",
            async {
                let mut tx = core.db.begin().await?;
                if let Some(a) = JobTransitions::lock_attempt(&mut tx, org, id).await? {
                    let failure = a
                        .failure_class
                        .as_deref()
                        .unwrap_or_default()
                        .parse()
                        .map_err(|_| SchedError::internal("invalid node loss code"))?;
                    let message = a
                        .exit_report
                        .as_ref()
                        .and_then(|r| r["failure"]["message"].as_str())
                        .unwrap_or("Contact with the machine was lost.");
                    control::fate(core, &mut tx, &a, failure, message).await?;
                }
                tx.commit().await?;
                Ok(())
            }
            .await,
        );
    }
    Ok(())
}

async fn retries(core: &Core) -> Result<(), SchedError> {
    let due: Vec<(Uuid, Uuid)> = sqlx::query_as(
        "SELECT org_id, id FROM jobs WHERE state = 'RETRY_WAIT' AND next_eligible_at <= now()
         ORDER BY next_eligible_at LIMIT 500",
    )
    .fetch_all(core.db.pool())
    .await?;
    for (org, id) in due {
        log(
            "retry",
            async {
                let mut tx = core.db.begin().await?;
                if let Some(row) = JobTransitions::lock(&mut tx, org, id).await? {
                    if row.job_state()? == JobState::RetryWait {
                        JobTransitions::apply(
                            &mut tx,
                            &row,
                            JobEvent::Retry,
                            Owner::Scheduler,
                            JobChange::default(),
                        )
                        .await?;
                        core.audit_job(&mut tx, &row, "scheduler.retry_ready")
                            .await?;
                    }
                }
                tx.commit().await?;
                Ok(())
            }
            .await,
        );
    }
    Ok(())
}

async fn leases(core: &Core) -> Result<(), SchedError> {
    // The gateway grants a lease on each heartbeat by touching the launch row; the server's
    // view starts at that touch, never before the agent's own deadline.
    sqlx::query(
        "UPDATE job_attempts a SET lease_expires_at = g.until FROM (
           SELECT c.attempt_id, c.epoch, max(c.updated_at + p.attempt_lease_ttl) AS until
           FROM agent_commands c JOIN compute_nodes n ON n.id = c.node_id
           JOIN compute_pools p ON p.id = n.pool_id
           WHERE c.kind = 'LaunchAttempt' AND c.state IN ('SENT','RECEIVED','COMPLETED')
             AND c.attempt_id IN (SELECT id FROM job_attempts WHERE state IN ('LAUNCHING','RUNNING'))
           GROUP BY c.attempt_id, c.epoch) g
         WHERE g.attempt_id = a.id AND g.epoch = a.epoch AND a.state IN ('LAUNCHING','RUNNING')
           AND (a.lease_expires_at IS NULL OR a.lease_expires_at < g.until)
           AND NOT EXISTS (SELECT 1 FROM attempt_placements ap
                           WHERE ap.attempt_id = a.id AND ap.node_rank > 0)",
    )
    .execute(core.db.pool())
    .await?;
    // Machine heartbeats renew only their own lease. The group loses its lease as soon
    // as any machine's lease runs out, even while the other machines are still online.
    sqlx::query(
        "UPDATE job_attempts a SET lease_expires_at = deadlines.until
         FROM (
           SELECT held.attempt_id, min(GREATEST(held.lease_expires_at, renewal.until)) FILTER (WHERE s.trainer_completed IS NOT TRUE) AS until
           FROM resource_reservations held
           JOIN job_attempts live ON live.id = held.attempt_id AND live.state IN ('LAUNCHING','RUNNING')
           JOIN compute_pools pool ON pool.id = held.pool_id
           LEFT JOIN scheduler_attempt_reports s ON s.attempt_id=held.attempt_id AND s.node_id=held.node_id
           LEFT JOIN LATERAL (
             SELECT max(cmd.updated_at + pool.attempt_lease_ttl) AS until
             FROM agent_commands cmd
             WHERE cmd.attempt_id = held.attempt_id AND cmd.epoch = held.epoch
               AND cmd.node_id = held.node_id AND cmd.kind = 'LaunchAttempt'
               AND cmd.state IN ('SENT','RECEIVED','COMPLETED')
           ) renewal ON true
           GROUP BY held.attempt_id HAVING count(*) > 1
         ) deadlines
         WHERE deadlines.attempt_id = a.id AND a.state IN ('LAUNCHING','RUNNING')
           AND a.lease_expires_at IS DISTINCT FROM deadlines.until",
    )
    .execute(core.db.pool())
    .await?;
    sqlx::query(
        "UPDATE resource_reservations r SET lease_expires_at = a.lease_expires_at
         FROM job_attempts a WHERE r.attempt_id = a.id AND r.state IN ('ACTIVE','RELEASING')
           AND a.lease_expires_at > r.lease_expires_at",
    )
    .execute(core.db.pool())
    .await?;
    let grace = core.cfg.lease_grace_seconds as f64;
    let expired: Vec<(Uuid, Uuid)> = sqlx::query_as(
        "SELECT org_id, id FROM job_attempts WHERE state IN ('LAUNCHING','RUNNING')
           AND lease_expires_at < now() - make_interval(secs => $1)
         ORDER BY lease_expires_at LIMIT 200",
    )
    .bind(grace)
    .fetch_all(core.db.pool())
    .await?;
    for (org, id) in expired {
        log("lease", async {
            let mut tx = core.db.begin().await?;
            if let Some(a) = JobTransitions::lock_attempt(&mut tx, org, id).await? {
                if !matches!(a.attempt_state()?, JobAttemptState::Launching | JobAttemptState::Running) {
                    return Ok(());
                }
                // A heartbeat can have renewed the command since the bulk mirror.
                let grants: Vec<(Uuid, time::OffsetDateTime)> = sqlx::query_as(
                    "SELECT c.node_id, c.updated_at + p.attempt_lease_ttl FROM agent_commands c
                     JOIN compute_nodes n ON n.id = c.node_id
                     LEFT JOIN resource_reservations r ON r.attempt_id = c.attempt_id
                       AND r.node_id = c.node_id AND r.epoch = c.epoch
                     JOIN compute_pools p ON p.id = COALESCE(r.pool_id, n.pool_id)
                     WHERE c.kind = 'LaunchAttempt' AND c.attempt_id = $1 AND c.epoch = $2
                       AND c.state IN ('SENT','RECEIVED','COMPLETED')
                     ORDER BY c.id FOR UPDATE OF c",
                )
                .bind(id)
                .bind(a.epoch)
                .fetch_all(&mut *tx)
                .await?;
                let holds: Vec<(Uuid, time::OffsetDateTime)> = sqlx::query_as(
                    "SELECT r.node_id, r.lease_expires_at FROM resource_reservations r
                     LEFT JOIN scheduler_attempt_reports s ON s.attempt_id=r.attempt_id AND s.node_id=r.node_id
                     WHERE r.attempt_id = $1 AND s.trainer_completed IS NOT TRUE",
                ).bind(id).fetch_all(&mut *tx).await?;
                let until = if holds.len() <= 1 {
                    grants.into_iter().filter(|(id, _)| holds.first().is_none_or(|(node, _)| id == node)).map(|(_, until)| until).chain(a.lease_expires_at).max()
                } else {
                    holds.into_iter().map(|(node, held_until)| {
                        grants.iter().filter(|(n, _)| *n == node)
                            .map(|(_, until)| *until).fold(held_until, time::OffsetDateTime::max)
                    }).min()
                };
                let still: Option<bool> = sqlx::query_scalar(
                    "SELECT $1::timestamptz < clock_timestamp() - make_interval(secs => $2)",
                )
                .bind(until)
                .bind(grace)
                .fetch_one(&mut *tx)
                .await?;
                if still == Some(true) {
                    tracing::warn!(attempt = %AttemptId::from_uuid(id), "attempt lease ran out; it counts as lost");
                    control::lease_ran_out(core, &mut tx, &a, "Contact with the machine was lost and the attempt's lease ran out.").await?;
                    let job = lock_job(&mut tx, org, a.job_id).await?;
                    core.audit_job(&mut tx, &job, "scheduler.lease_lost").await?;
                }
            }
            tx.commit().await?;
            Ok(())
        }
        .await);
    }
    let held: Vec<Uuid> = sqlx::query_scalar(
        "SELECT id FROM resource_reservations WHERE state = 'HELD' AND lease_expires_at < now() LIMIT 200",
    )
    .fetch_all(core.db.pool())
    .await?;
    for id in held {
        log(
            "hold",
            async {
                let mut tx = core.db.begin().await?;
                if let Some(r) = reservations::lock(&mut tx, id).await? {
                    let expired: bool =
                        sqlx::query_scalar("SELECT $1::timestamptz < clock_timestamp()")
                            .bind(r.lease_expires_at)
                            .fetch_one(&mut *tx)
                            .await?;
                    if r.state == "HELD" && expired {
                        let ended = reservations::settle(
                            &mut tx,
                            &r,
                            ReservationEvent::Expire,
                            "the hold was not used in time",
                        )
                        .await?;
                        core.audit_reservation(&mut tx, &ended, "scheduler.hold_expired")
                            .await?;
                    }
                }
                tx.commit().await?;
                Ok(())
            }
            .await,
        );
    }
    Ok(())
}

async fn launches(core: &Core, leader_for: Duration) -> Result<(), SchedError> {
    let pending: Vec<(Uuid, Uuid)> = sqlx::query_as(
        "SELECT j.org_id, j.id FROM jobs j JOIN job_attempts a ON a.id = j.current_attempt_id
         WHERE j.state = 'PREPARING' AND a.state = 'PENDING'",
    )
    .fetch_all(core.db.pool())
    .await?;
    for (org, id) in pending {
        log(
            "launch",
            async {
                if let Some((job, attempt)) = launch::current(core, org, id).await? {
                    if attempt.attempt_state()? == JobAttemptState::Pending
                        && job.job_state()? == JobState::Preparing
                    {
                        launch::ensure_launched(core, &job, &attempt, leader_for).await?;
                    }
                }
                Ok(())
            }
            .await,
        );
    }
    Ok(())
}

/// The distinct machines an attempt was placed on.
async fn nodes_of(core: &Core, attempt: Uuid) -> Result<Vec<Uuid>, SchedError> {
    Ok(sqlx::query_scalar(
        "SELECT DISTINCT node_id FROM attempt_placements WHERE attempt_id = $1 ORDER BY node_id",
    )
    .bind(attempt)
    .fetch_all(core.db.pool())
    .await?)
}

async fn controls(core: &Core) -> Result<(), SchedError> {
    let busy: Vec<(Uuid, Uuid)> = sqlx::query_as(
        "SELECT j.org_id, j.id FROM jobs j
         WHERE j.state IN ('CANCELLING','PAUSING') AND EXISTS (SELECT 1 FROM job_attempts a
           WHERE a.job_id = j.id AND a.state IN ('PENDING','LAUNCHING','RUNNING'))",
    )
    .fetch_all(core.db.pool())
    .await?;
    for (org, id) in busy {
        log(
            "control",
            async {
                let Some((job, attempt)) = launch::current(core, org, id).await? else {
                    return Ok(());
                };
                if !matches!(
                    attempt.attempt_state()?,
                    JobAttemptState::Pending
                        | JobAttemptState::Launching
                        | JobAttemptState::Running
                ) {
                    return Ok(());
                }
                let nodes = nodes_of(core, attempt.id).await?;
                if nodes.is_empty() {
                    return Ok(());
                }
                match job.job_state()? {
                    JobState::Cancelling => deliver_cancel(core, &job, &attempt, &nodes).await,
                    JobState::Pausing => deliver_pause(core, &job, &attempt, &nodes).await,
                    _ => Ok(()),
                }
            }
            .await,
        );
    }
    // Quarantined attempts: the machine is told to stop them (sent when it reconnects).
    let quarantined: Vec<(Uuid, Uuid, Uuid)> = sqlx::query_as(
        "SELECT r.node_id, a.id, a.org_id FROM resource_reservations r
         JOIN job_attempts a ON a.id = r.attempt_id WHERE r.state = 'QUARANTINED'
            OR (r.state = 'RELEASING' AND a.state IN ('LOST','KILLED','EXITED_OK','EXITED_ERROR'))",
    )
    .fetch_all(core.db.pool())
    .await?;
    for (node, attempt, org) in quarantined {
        log(
            "fence",
            async {
                let mut tx = core.db.begin().await?;
                let a = JobTransitions::lock_attempt(&mut tx, org, attempt).await?;
                tx.rollback().await?;
                if let Some(a) = a {
                    cancel(
                        core,
                        node,
                        attempt_ref(&a),
                        "FENCED",
                        Duration::from_secs(0),
                    )
                    .await?;
                }
                Ok(())
            }
            .await,
        );
    }
    // Holds on removed machines: nothing runs there any more.
    let gone: Vec<Uuid> = sqlx::query_scalar(
        "SELECT r.id FROM resource_reservations r JOIN compute_nodes n ON n.id = r.node_id
         WHERE n.status = 'DECOMMISSIONED' AND r.state IN ('HELD','ACTIVE','RELEASING','QUARANTINED') LIMIT 500",
    )
    .fetch_all(core.db.pool())
    .await?;
    for id in gone {
        log(
            "removed",
            async {
                let mut tx = core.db.begin().await?;
                if let Some(r) = reservations::lock(&mut tx, id).await? {
                    let ended =
                        reservations::release(&mut tx, &r, "the machine was removed").await?;
                    if ended.state_version != r.state_version {
                        core.audit_reservation(&mut tx, &ended, "scheduler.node_removed")
                            .await?;
                    }
                }
                tx.commit().await?;
                Ok(())
            }
            .await,
        );
    }
    Ok(())
}

async fn deliver_cancel(
    core: &Core,
    job: &JobRow,
    attempt: &crate::modules::jobs::AttemptRow,
    nodes: &[Uuid],
) -> Result<(), SchedError> {
    if attempt.attempt_state()? == JobAttemptState::Pending {
        // A pending gang has no useful work to drain. Fence it now, even if
        // every launch was accepted before the agents went offline.
        if crate::modules::gang::requested(&job.resource_request) {
            return end_unstarted(
                core,
                attempt,
                FailureClass::CancelledByUser,
                "Cancelled before all trainers started.".into(),
            )
            .await;
        }
        let mut launched = false;
        for &node in nodes {
            let launch = latest_command(&core.db, "LaunchAttempt", attempt, node).await?;
            launched |= launch.is_some_and(|row| {
                row.sent && (row.accepted() || (row.in_flight() && !row.past_deadline))
            });
        }
        if !launched {
            let why = "Cancelled before any machine confirmed it started.".to_owned();
            return end_unstarted(core, attempt, FailureClass::CancelledByUser, why).await;
        }
    }
    let source = crate::modules::guardian::stop_source(job);
    let grace = if source == "USER" {
        Duration::from_secs(u64::from(core.cfg.cancel_grace_seconds))
    } else {
        Duration::ZERO
    };
    let mut result = Ok(());
    for &node in nodes {
        let sent = cancel(core, node, attempt_ref(attempt), source, grace).await;
        result = result.and(sent);
    }
    result?;
    let mut tx = core.db.begin().await?;
    let ids: Vec<Uuid> = sqlx::query_scalar(
        "SELECT id FROM resource_reservations WHERE attempt_id = $1 AND state = 'ACTIVE'",
    )
    .bind(attempt.id)
    .fetch_all(&mut *tx)
    .await?;
    for id in ids {
        if let Some(r) = reservations::lock(&mut tx, id).await? {
            let releasing = reservations::start_release(&mut tx, &r, "cancel sent").await?;
            if releasing.state_version != r.state_version {
                core.audit_reservation(&mut tx, &releasing, "scheduler.cancel_sent")
                    .await?;
            }
        }
    }
    tx.commit().await?;
    Ok(())
}

// Unsupported or refused safety pause. Keep PAUSING (and the reservation)
// until the attempt exits or is fenced. The command and its receipt commit
// together so each tick, including after a restart, waits for the same save.
async fn request_safety_save(
    core: &Core,
    tx: &mut crate::db::Tx,
    job: &JobRow,
    attempt: &crate::modules::jobs::AttemptRow,
    node: Uuid,
    why: &str,
) -> Result<(), SchedError> {
    if control::fallback_command(job).is_some() {
        return Ok(());
    }
    let trainer: Option<Uuid> =
        sqlx::query_scalar("SELECT trainer FROM rollout_attempt_links WHERE attempt_id=$1")
            .bind(attempt.id)
            .fetch_optional(&mut **tx)
            .await?;
    let reference = attempt_ref(attempt);
    let epoch = reference.fencing_epoch;
    let seconds = core.cfg.pause_deadline_seconds;
    let cmd = NewCommand::new(Kind::CheckpointAttempt(
        mrl_proto::agent::v1::CheckpointAttempt {
            attempt: Some(reference),
            request_id: format!("safety-{}-{epoch}", attempt.id),
            reason: "SAFETY".into(),
            deadline_s: seconds,
        },
    ))
    .attempt(AttemptId::from_uuid(attempt.id), epoch)
    .deadline(Duration::from_secs(seconds.into()));
    let sent = core
        .sender
        .send_in(tx, NodeId::from_uuid(trainer.unwrap_or(node)), cmd)
        .await?;
    sqlx::query(
        "UPDATE jobs SET state_reason = state_reason || $3, version = version + 1, updated_at = now()
         WHERE id = $1 AND org_id = $2"
    ).bind(job.id).bind(job.org_id)
    .bind(json!({"safety_checkpoint_command":sent.id.to_string(),"pause_refusal":why}))
    .execute(&mut **tx).await?;
    Ok(())
}

async fn deliver_pause(
    core: &Core,
    job: &JobRow,
    attempt: &crate::modules::jobs::AttemptRow,
    nodes: &[Uuid],
) -> Result<(), SchedError> {
    let source = crate::modules::guardian::stop_source(job);
    if let Some(command) = control::fallback_command(job) {
        // Match the P23 receipt, including engines that do not echo request ids.
        let waiting: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT FROM agent_commands c
             WHERE c.id=$1 AND c.attempt_id=$2 AND c.epoch=$3 AND c.kind='CheckpointAttempt'
               AND c.deadline_at > now() AND c.state IN ('PENDING','SENT','RECEIVED','COMPLETED')
               AND (c.result->>'accepted') IS DISTINCT FROM 'false'
               AND NOT EXISTS (SELECT FROM checkpoints k WHERE k.job_id=$4 AND k.attempt_id=$2
                   AND k.attempt_epoch=$3 AND k.state='COMMITTED'
                   AND ($5=ANY(k.request_ids) OR (k.request_ids='{}' AND k.created_at>=c.created_at))))"
        ).bind(command).bind(attempt.id).bind(attempt.epoch).bind(job.id)
        .bind(format!("safety-{}-{}", attempt.id, attempt.epoch))
        .fetch_one(core.db.pool()).await?;
        if !waiting {
            return deliver_cancel(core, job, attempt, nodes).await;
        }
        return Ok(());
    }
    // Rank zero requests the synchronized save and stop. Other ranks must
    // not wait for a checkpoint receipt they cannot publish.
    let writer;
    let nodes = if crate::modules::gang::requested(&job.resource_request) {
        writer = sqlx::query_scalar::<_,Uuid>(
            "SELECT node_id FROM attempt_placements WHERE attempt_id=$1 AND node_rank=0 AND role='trainer'",
        ).bind(attempt.id).fetch_one(core.db.pool()).await?;
        std::slice::from_ref(&writer)
    } else {
        nodes
    };
    let refuse = |why: String| async move {
        let mut tx = core.db.begin().await?;
        let row = lock_job(&mut tx, job.org_id, job.id).await?;
        if row.job_state()? == JobState::Pausing
            && row.state_version == job.state_version
            && row.current_attempt_id == Some(attempt.id)
            && row.epoch == attempt.epoch
        {
            match source {
                "SAFETY" => {
                    request_safety_save(core, &mut tx, &row, attempt, nodes[0], &why).await?
                }
                // A hard resource stop may already be executing on the machine.
                "GUARD" if crate::modules::guardian::hard_guard_pause(&row) => {
                    JobTransitions::safety_stop(
                        &mut tx,
                        &row,
                        row.state_reason.clone().unwrap_or_default(),
                    )
                    .await?;
                }
                _ => {
                    refuse_pause(&mut tx, &row, &why).await?;
                }
            }
            core.audit_job(&mut tx, &row, "scheduler.pause_refused")
                .await?;
        }
        tx.commit().await?;
        Ok::<(), SchedError>(())
    };
    if !core.pipeline.can_pause(job).await? {
        return refuse(if source == "USER" {
            "This training method can't pause, so the run keeps going. Cancel it to stop it.".into()
        } else {
            "This training method can't pause.".into()
        })
        .await;
    }
    let epoch = u64::try_from(attempt.epoch).unwrap_or(0);
    let request_id = format!(
        "pause-{}-{epoch}-{}",
        AttemptId::from_uuid(attempt.id),
        job.state_version
    );
    // An expired pause never reached the machine; deliver it again on this node (INT-4).
    let mut unsent = Vec::new();
    for &node in nodes {
        match latest_command(&core.db, "PauseAttempt", attempt, node)
            .await?
            .filter(|row| row.is_pause_request(&request_id) && row.state != "EXPIRED")
        {
            None => unsent.push(node),
            Some(row) if !row.in_flight() && !row.accepted() => {
                return refuse(row.failure_message()).await;
            }
            Some(_) => {}
        }
    }
    if unsent.is_empty() {
        return Ok(());
    }
    // Publish all copies together while the job still asks this attempt to pause (INT-2).
    let mut tx = core.db.begin().await?;
    let row = lock_job(&mut tx, job.org_id, job.id).await?;
    if row.job_state()? == JobState::Pausing
        && row.state_version == job.state_version
        && row.current_attempt_id == Some(attempt.id)
        && row.epoch == attempt.epoch
    {
        for node in unsent {
            let k = Kind::PauseAttempt(PauseAttempt {
                attempt: Some(attempt_ref(attempt)),
                request_id: request_id.clone(),
                deadline_s: core.cfg.pause_deadline_seconds,
                reason: match crate::modules::guardian::stop_source(&row) {
                    "GUARD" => mrl_proto::worker::v1::PauseReason::Guard,
                    "SAFETY" => mrl_proto::worker::v1::PauseReason::Safety,
                    _ => mrl_proto::worker::v1::PauseReason::User,
                } as i32,
            });
            let cmd = NewCommand::new(k)
                .attempt(AttemptId::from_uuid(attempt.id), epoch)
                .deadline(Duration::from_secs(core.cfg.cancel_deadline_seconds));
            core.sender
                .send_in(&mut tx, NodeId::from_uuid(node), cmd)
                .await?;
        }
        tx.commit().await?;
    }
    Ok(())
}

async fn finalize_all(core: &Core) -> Result<(), SchedError> {
    let jobs: Vec<(Uuid, Uuid)> =
        sqlx::query_as("SELECT org_id, id FROM jobs WHERE state = 'FINALIZING'")
            .fetch_all(core.db.pool())
            .await?;
    for (org, id) in jobs {
        log("finalize", control::finalize(core, org, id).await);
    }
    Ok(())
}

/// Sets a QUEUED job's reason (no state change) when it differs.
async fn set_reason(
    core: &Core,
    job: &JobRow,
    code: &str,
    message: &str,
) -> Result<(), SchedError> {
    let reason = json!({ "code": code, "message": message });
    let mut tx = core.db.begin().await?;
    let changed = sqlx::query(
        "UPDATE jobs SET state_reason = $3, version = version + 1, updated_at = now()
         WHERE id = $1 AND org_id = $2 AND state = 'QUEUED' AND state_version = $4
           AND state_reason IS DISTINCT FROM $3",
    )
    .bind(job.id)
    .bind(job.org_id)
    .bind(&reason)
    .bind(job.state_version)
    .execute(&mut *tx)
    .await?;
    if changed.rows_affected() != 0 {
        core.audit_job(&mut tx, job, "scheduler.queue_reason")
            .await?;
    }
    tx.commit().await?;
    Ok(())
}

/// Machines earlier attempts of `job` failed on with a class that asks for another machine.
async fn avoid(core: &Core, job: Uuid) -> Result<Vec<Uuid>, SchedError> {
    avoid_nodes(&core.db, job).await
}

pub(crate) async fn avoid_nodes(db: &crate::db::Db, job: Uuid) -> Result<Vec<Uuid>, SchedError> {
    Ok(sqlx::query_scalar(
        "SELECT DISTINCT p.node_id FROM job_attempts a JOIN attempt_placements p ON p.attempt_id = a.id
         WHERE a.job_id = $1 AND (a.failure_class LIKE 'NODE_LOST%' OR a.failure_class LIKE 'HARDWARE%')",
    )
    .bind(job)
    .fetch_all(db.pool())
    .await?)
}

/// Marks what a placement took in the tick's capacity snapshot.
pub(crate) fn take(nodes: &mut [NodeCapacity], p: &Placement) {
    let ids = p.gpu_ids();
    if let Some(n) = nodes.iter_mut().find(|n| n.node_id == p.node_id) {
        for g in &mut n.gpus {
            if ids.contains(&g.id) {
                g.free = false;
            }
        }
        n.cpu_millis_free = n.cpu_millis_free.saturating_sub(p.cpu_millis);
        n.mem_bytes_free = n.mem_bytes_free.saturating_sub(p.mem_bytes);
    }
}

#[derive(Default)]
pub(crate) struct QueueScan {
    cursor: Option<(i64, Option<time::OffsetDateTime>, Uuid)>,
    started_at: Option<time::OffsetDateTime>,
    ahead: HashMap<Uuid, u32>,
}

async fn queue(core: &Core, leader_for: Duration) -> Result<(), SchedError> {
    let all = pools(&core.db, None).await?;
    let usable: Vec<PoolInfo> = all
        .into_iter()
        .filter(|p| {
            core.pipeline
                .providers
                .contains_key(p.provider_kind.as_str())
        })
        .collect();
    let mut capacity: HashMap<Uuid, Vec<NodeCapacity>> = HashMap::new();
    let limit = core.cfg.max_jobs_per_tick;
    let mut scan = core.queue_scan.lock().await;
    // A job queued since this scan started that sorts before the cursor (higher priority,
    // or a retry) would wait for the scan to wrap: start again from the top instead.
    if let (Some((p, t, id)), Some(started)) = (scan.cursor, scan.started_at) {
        let jumped: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM jobs WHERE state = 'QUEUED' AND queued_at >= $4
               AND (-priority::bigint, queued_at, id) <
                 (-$1::bigint, COALESCE($2::timestamptz, 'infinity'), $3))",
        )
        .bind(p)
        .bind(t)
        .bind(id)
        .bind(started)
        .fetch_one(core.db.pool())
        .await?;
        if jumped {
            *scan = QueueScan::default();
        }
    }
    if scan.started_at.is_none() {
        scan.started_at = Some(
            sqlx::query_scalar("SELECT clock_timestamp()")
                .fetch_one(core.db.pool())
                .await?,
        );
    }
    let (priority, queued_at, id) = scan
        .cursor
        .map_or((0, None, None), |(p, t, id)| (p, t, Some(id)));
    let jobs: Vec<JobRow> = sqlx::query_as(concat!(
        "SELECT ",
        crate::modules::jobs::transitions::job_cols!(),
        " FROM jobs WHERE state = 'QUEUED'
           AND ($3::uuid IS NULL OR (-priority::bigint, COALESCE(queued_at, 'infinity'), id) >
             (-$1::bigint, COALESCE($2::timestamptz, 'infinity'), $3))
         ORDER BY priority DESC, queued_at, id LIMIT $4"
    ))
    .bind(priority)
    .bind(queued_at)
    .bind(id)
    .bind(i64::from(limit))
    .fetch_all(core.db.pool())
    .await?;
    let last_page = jobs.len() < limit as usize;
    for job in jobs {
        scan.cursor = Some((i64::from(job.priority), job.queued_at, job.id));
        let n = scan.ahead.entry(job.project_id).or_insert(0);
        let queued = QueuedJob {
            ahead_in_project: *n,
            job,
        };
        match place_one(core, &usable, &mut capacity, &queued, leader_for).await {
            Ok(true) => {}
            Ok(false) => *n = n.saturating_add(1),
            Err(e) => log("place", Err(e)),
        }
    }
    if last_page {
        *scan = QueueScan::default();
    }
    Ok(())
}

async fn place_one(
    core: &Core,
    pools: &[PoolInfo],
    capacity: &mut HashMap<Uuid, Vec<NodeCapacity>>,
    q: &QueuedJob,
    leader_for: Duration,
) -> Result<bool, SchedError> {
    let job = &q.job;
    // Every attempt (first, retry or manual resume) uses current inventory.
    // Only runs with a recorded engine participate. Probes keep their own pins.
    let mut placement = Default::default();
    if let Some(run) = job.run_id {
        let (spec, pin) = JobSpec::stored(&core.db, job.org_id, run).await?;
        if let Some(engine) = pin {
            let Some(current) = core.chains.pinned_placement(&spec, engine).await? else {
                set_reason(
                    core,
                    job,
                    &codes::WAITING_FOR_MACHINE.to_string(),
                    "Waiting for a machine compatible with the run's engine and settings.",
                )
                .await?;
                return Ok(false);
            };
            placement = current;
        }
    }
    let Some(demand) = Demand::with_placement(&job.resource_request, placement) else {
        let msg = "The job's resource request can't be read, so it can't be placed. Submit it again with valid resources.";
        set_reason(core, job, &codes::NEVER_FITS.to_string(), msg).await?;
        return Ok(false);
    };
    let hints = PlacementHints {
        avoid_nodes: avoid(core, job.id).await?,
    };
    // The most useful reason across pools: busy beats never beats an admission hold.
    let mut why: Option<(u8, String, String)> = None;
    let mut keep = |rank: u8, code: String, msg: String| {
        if why.as_ref().is_none_or(|(r, _, _)| rank > *r) {
            why = Some((rank, code, msg));
        }
    };
    for pool in pools {
        match core.pipeline.admit(q, pool).await? {
            Admission::Admit => {}
            Admission::Hold { code, message } => {
                let rank = if code == codes::NO_POOL.to_string() {
                    0
                } else {
                    1
                };
                keep(rank, code, message);
                continue;
            }
        }
        let (Some(strategy), Some(provider)) = (
            core.pipeline.strategy(pool),
            core.pipeline.providers.get(pool.provider_kind.as_str()),
        ) else {
            continue;
        };
        if let std::collections::hash_map::Entry::Vacant(e) = capacity.entry(pool.id) {
            e.insert(provider.capacity(pool.id).await?);
        }
        let nodes = capacity
            .get(&pool.id)
            .map(Vec::as_slice)
            .unwrap_or_default();
        let nodes = &crate::modules::policy::allowed_nodes(&core.db, job, nodes).await?;
        let topology = topology(&job.resource_request, &demand);
        let mut gang = None;
        let (fit, link) = if crate::modules::gang::requested(&job.resource_request) {
            match crate::modules::gang::plan_for_run(&core.db, pool, &demand, nodes, job.run_id)
                .await?
            {
                Ok(plan) => {
                    let placements = plan.placements().to_vec();
                    gang = Some(plan);
                    (Ok(placements), None)
                }
                Err(refused) => (Err(refused), None),
            }
        } else if topology == Topology::AcrossNodes {
            match across_fit(core, pool, &demand, nodes, &hints).await? {
                Ok((placements, link)) => (Ok(placements), Some(link)),
                Err(refused) => (Err(refused), None),
            }
        } else {
            let one = if topology == Topology::SharedGpu {
                shared_fit(&demand, nodes, &hints)
            } else {
                strategy.place(&demand, nodes, &hints)
            };
            (
                match one {
                    Fit::Placed(p) => Ok(vec![p]),
                    refusal => Err(refusal),
                },
                None,
            )
        };
        match fit {
            Ok(placements) => {
                match hold_and_launch(core, job, pool, &placements, link.as_ref(), gang.as_ref())
                    .await?
                {
                    Some((j, a)) => {
                        if let Some(nodes) = capacity.get_mut(&pool.id) {
                            for p in &placements {
                                take(nodes, p);
                            }
                        }
                        tracing::info!(job = %JobId::from_uuid(j.id), machines = placements.len(), "job placed");
                        let launched = async {
                            super::failpoint("launch.after_placement", j.org_id)?;
                            launch::ensure_launched(core, &j, &a, leader_for).await
                        };
                        log("launch", launched.await);
                        return Ok(true);
                    }
                    None => {
                        // Taken meanwhile: read the pool again next time.
                        capacity.remove(&pool.id);
                        keep(
                            3,
                            codes::WAITING_FOR_MACHINE.to_string(),
                            "Waiting for a machine: the one chosen was taken meanwhile.".into(),
                        );
                    }
                }
            }
            Err(Fit::Busy(msg)) => keep(3, codes::WAITING_FOR_MACHINE.to_string(), msg),
            Err(Fit::Never(msg)) => keep(2, codes::NEVER_FITS.to_string(), msg),
            Err(Fit::Placed(_)) => unreachable!("across_nodes returns only refusals on error"),
        }
    }
    let (_, code, msg) = why.unwrap_or((
        0,
        codes::NO_POOL.to_string(),
        "No pool is set up to run jobs yet. Create a pool and add a machine to it.".into(),
    ));
    set_reason(core, job, &code, &msg).await?;
    Ok(false)
}

/// How a job's roles are laid out (P35). Roles share GPUs only when the request opts in
/// (`gpu.shared` on a role). They go to different machines only when every role is pinned to
/// one machine and the pins differ (an explicit topology).
#[derive(Debug, PartialEq)]
enum Topology {
    Packed,
    SharedGpu,
    AcrossNodes,
}

fn topology(request: &serde_json::Value, demand: &Demand) -> Topology {
    let pins: Option<std::collections::HashSet<Uuid>> = demand
        .roles
        .iter()
        .map(|r| match r.node_ids.as_slice() {
            [n] => Some(*n),
            _ => None,
        })
        .collect();
    if pins.is_some_and(|p| p.len() > 1) {
        return Topology::AcrossNodes;
    }
    let shared = request["roles"]
        .as_array()
        .is_some_and(|r| r.iter().any(|r| r["gpu"]["shared"] == true));
    if shared {
        Topology::SharedGpu
    } else {
        Topology::Packed
    }
}

/// The first machine the roles fit on while sharing GPUs. Machines to avoid go last.
pub(crate) fn shared_fit(demand: &Demand, nodes: &[NodeCapacity], hints: &PlacementHints) -> Fit {
    let mut order: Vec<&NodeCapacity> = nodes.iter().collect();
    order.sort_by_key(|n| hints.avoid_nodes.contains(&n.node_id));
    let mut best =
        Fit::Never("No machine in the pool can hold these roles, even sharing GPUs.".into());
    for node in order {
        match super::roles::shared_on_node(demand, node) {
            Fit::Placed(p) => return Fit::Placed(p),
            Fit::Busy(m) => best = Fit::Busy(m),
            Fit::Never(m) if matches!(best, Fit::Never(_)) => best = Fit::Never(m),
            Fit::Never(_) => {}
        }
    }
    best
}

/// The trainer dials the rollout on the route checked by Link Doctor.
async fn across_fit(
    core: &Core,
    pool: &PoolInfo,
    demand: &Demand,
    nodes: &[NodeCapacity],
    hints: &PlacementHints,
) -> Result<Result<(Vec<Placement>, MeasuredLink), Fit>, SchedError> {
    let pinned = |role: &str| {
        demand
            .roles
            .iter()
            .find(|r| r.role == role)
            .and_then(|r| r.node_ids.first().copied())
    };
    let (Some(trainer), Some(rollout)) = (pinned("trainer"), pinned("rollout")) else {
        return Ok(Err(Fit::Never(
            "Pin the trainer and rollout to their machines.".into(),
        )));
    };
    if trainer == rollout
        || demand
            .roles
            .iter()
            .any(|r| r.node_ids.len() != 1 || ![trainer, rollout].contains(&r.node_ids[0]))
    {
        return Ok(Err(Fit::Never(
            "Cross-machine rollout uses a trainer and a rollout on two machines.".into(),
        )));
    }
    let link = crate::modules::doctor::link::passed(
        &core.db,
        pool.org_id,
        rollout,
        trainer,
        Duration::from_secs(7 * 86400),
    )
    .await?;
    let Some(link) = link.filter(|link| link.listener == rollout && link.dialer == trainer) else {
        return Ok(Err(Fit::Never(
            "Run Link Doctor with the rollout machine listening and the trainer connecting.".into(),
        )));
    };
    Ok(super::roles::across_nodes(demand, nodes, hints, true).map(|placements| (placements, link)))
}

/// One transaction: QUEUED → ALLOCATING (pool set), all holds, ALLOCATING → PREPARING with a
/// new PENDING attempt at `epoch + 1`, its ACTIVE holds and placement rows.
/// `None`: the job or the machine changed meanwhile (nothing written).
async fn hold_and_launch(
    core: &Core,
    snapshot: &JobRow,
    pool: &PoolInfo,
    placements: &[Placement],
    link: Option<&MeasuredLink>,
    gang: Option<&crate::modules::gang::Plan>,
) -> Result<Option<(JobRow, crate::modules::jobs::AttemptRow)>, SchedError> {
    let Some(provider) = core.pipeline.providers.get(pool.provider_kind.as_str()) else {
        return Ok(None);
    };
    let mut tx = core.db.begin().await?;
    let Some(row) = JobTransitions::lock(&mut tx, snapshot.org_id, snapshot.id).await? else {
        return Ok(None);
    };
    if row.job_state()? != JobState::Queued || row.state_version != snapshot.state_version {
        return Ok(None);
    }
    let placed = JobTransitions::apply(
        &mut tx,
        &row,
        JobEvent::Place,
        Owner::Scheduler,
        JobChange::default(),
    )
    .await?;
    sqlx::query("UPDATE jobs SET pool_id = $3 WHERE id = $1 AND org_id = $2")
        .bind(placed.id)
        .bind(placed.org_id)
        .bind(pool.id)
        .execute(&mut *tx)
        .await?;
    // Lock nodes in the same order even when jobs request their roles in opposite orders.
    let ordinary = if gang.is_some() { &[][..] } else { placements };
    let mut ordered: Vec<_> = ordinary.iter().collect();
    ordered.sort_unstable_by_key(|p| p.node_id);
    let mut held = Vec::with_capacity(ordered.len());
    for p in ordered {
        let new = NewReservation {
            id: Uuid::now_v7(),
            org_id: placed.org_id,
            owner: ReservationOwner::Job(JobId::from_uuid(placed.id)),
            pool_id: pool.id,
            node_id: p.node_id,
            gpus: p.gpu_ids(),
            roles: launch::role_gpus(p),
            cpu_millis: p.cpu_millis,
            mem_bytes: p.mem_bytes,
            epoch: placed.epoch + 1,
            lease: pool.lease_ttl + Duration::from_secs(core.cfg.launch_deadline_seconds),
        };
        match provider.place(&mut tx, &new).await {
            Ok(Some(r)) => held.push(r),
            Ok(None) => return Ok(None),
            Err(e) if e.is_unique_violation("one_holder_per_gpu") => return Ok(None),
            Err(e) => return Err(e),
        }
    }
    // A checkpoint an attempt couldn't stage (checksum mismatch, MRL-STORE-010) is skipped
    // until the checkpoints pass re-hashes it: CORRUPT, or verified again and usable.
    // INT-5: the attempt pins a verified COMMITTED checkpoint (verified at commit), the run's
    // latest first, else its newest, else the parent checkpoint it was branched from (checked
    // readable at submit; the first attempt starts from it). The share lock holds it COMMITTED until this transaction
    // commits the attempt that references it: corrupting or cleaning it needs the row lock, and
    // cleanup keeps every checkpoint an attempt references.
    let resume = match placed.run_id {
        Some(run) => {
            let Resume::Ready(checkpoint) = resume_checkpoint(&mut tx, run, placed.org_id).await?
            else {
                return Ok(None);
            };
            checkpoint
        }
        None => None,
    };
    let (job, attempt) = JobTransitions::launch(&mut tx, &placed, resume).await?;
    if let Some(plan) = gang {
        let Some(reserved) = plan.reserve(tx, provider.as_ref(), pool, &attempt).await? else {
            return Ok(None);
        };
        tx = reserved;
    }
    for r in &held {
        reservations::activate(&mut tx, r, attempt.id, attempt.epoch).await?;
    }
    if let Some(run) = job.run_id.filter(|_| job.kind == "TRAIN") {
        if !crate::modules::rl::policy::assign(&mut tx, run, &attempt).await? {
            control::end_before_launch(
                core,
                &mut tx,
                &attempt,
                FailureClass::UserConfig,
                "This run has used all available policy version numbers.",
                "scheduler.launch_ended",
            )
            .await?;
            tx.commit().await?;
            return Ok(None);
        }
    }
    for (rank, p) in ordinary.iter().enumerate() {
        let rank = i32::try_from(rank).map_err(|e| SchedError::internal(e.to_string()))?;
        for (role, _) in &p.roles {
            sqlx::query(
                "INSERT INTO attempt_placements (attempt_id, node_id, org_id, node_rank, rank_lo, rank_hi, role)
                 VALUES ($1, $2, $3, $4, $4, $4, $5)",
            )
            .bind(attempt.id)
            .bind(p.node_id)
            .bind(attempt.org_id)
            .bind(rank)
            .bind(role)
            .execute(&mut *tx)
            .await?;
        }
    }
    if let Some(link) = link {
        let endpoint = match link.listener_ip.or_else(|| link.address.parse().ok()) {
            Some(ip) => std::net::SocketAddr::new(ip, link.port).to_string(),
            None => format!("{}:{}", link.address, link.port),
        };
        sqlx::query(
            "INSERT INTO rollout_attempt_links (attempt_id, trainer, rollout, endpoint, peer_ip)
                     VALUES ($1, $2, $3, $4, $5)",
        )
        .bind(attempt.id)
        .bind(link.dialer)
        .bind(link.listener)
        .bind(endpoint)
        .bind(link.peer_ip.to_string())
        .execute(&mut *tx)
        .await?;
    }
    core.audit_job(&mut tx, &job, "scheduler.place").await?;
    tx.commit().await?;
    Ok(Some((job, attempt)))
}

/// Wait for backfill instead of treating an unverified save as a missing one.
pub(super) async fn resume_checkpoint(
    tx: &mut crate::Tx,
    run: Uuid,
    org: Uuid,
) -> Result<Resume, sqlx::Error> {
    // Check pending first: if backfill finishes between these reads, the
    // candidate query sees its result. The opposite order could miss both.
    let pending: bool = sqlx::query_scalar(concat!(
        "SELECT EXISTS (SELECT FROM checkpoints c
           JOIN runs r ON c.run_id = r.id OR c.id = r.parent_checkpoint_id
         WHERE r.id = $1 AND r.org_id = $2 AND c.org_id = r.org_id
           AND c.safety_status <> 'SUSPECT' AND ",
        crate::modules::checkpoints::service::unchecked!(),
        ")",
    ))
    .bind(run)
    .bind(org)
    .fetch_one(&mut **tx)
    .await?;
    let checkpoint = sqlx::query_scalar(concat!(
        "SELECT c.id FROM checkpoints c
               JOIN runs r ON c.run_id = r.id OR c.id = r.parent_checkpoint_id
             WHERE r.id = $1 AND r.org_id = $2 AND c.org_id = r.org_id AND ",
        crate::modules::checkpoints::service::resumable!(),
        " ORDER BY (c.run_id = r.id) DESC, (c.id = r.latest_committed_checkpoint_id) DESC NULLS LAST,
                      c.global_step DESC, c.committed_at DESC, c.id DESC
             LIMIT 1 FOR SHARE OF c",
    ))
    .bind(run)
    .bind(org)
    .fetch_optional(&mut **tx)
    .await?;
    Ok(if pending && checkpoint.is_none() {
        Resume::Pending
    } else {
        Resume::Ready(checkpoint)
    })
}
