use crate::db::Tx;
use crate::modules::jobs::AttemptRow;
use crate::modules::nodes::lanes::Admission;
use mrl_domain::capability::rl_rules::grouped_method;
use mrl_proto::worker::v1::{worker_message::Body, PolicyVersionState};
use serde_json::Value;
use uuid::Uuid;

// Reserve versions before a trainer can transfer weights while disconnected.
const VERSIONS_PER_ATTEMPT: i64 = 1 << 32;

/// Assigns the run-wide range before a launch becomes visible to any node.
pub async fn assign(tx: &mut Tx, run: Uuid, attempt: &AttemptRow) -> Result<bool, sqlx::Error> {
    sqlx::query("SELECT id FROM runs WHERE id=$1 FOR NO KEY UPDATE")
        .bind(run)
        .fetch_one(&mut **tx)
        .await?;
    let parent: Option<i64> = match attempt.resume_from_checkpoint_id {
        Some(checkpoint) => {
            sqlx::query_scalar("SELECT policy_version FROM checkpoints WHERE id=$1 AND org_id=$2")
                .bind(checkpoint)
                .bind(attempt.org_id)
                .fetch_optional(&mut **tx)
                .await?
                .flatten()
        }
        None => None,
    };
    let high: i64 = sqlx::query_scalar(
        "SELECT COALESCE(GREATEST(
            (SELECT max(version) FROM policy_versions WHERE run_id=$1),
            (SELECT max(GREATEST(high, reserved_through)) FROM rollout_attempt_policy WHERE run_id=$1),
            $2), -1)",
    )
    .bind(run)
    .bind(parent)
    .fetch_one(&mut **tx)
    .await?;
    let Some(last) = high
        .checked_add(VERSIONS_PER_ATTEMPT)
        .filter(|last| *last < i64::MAX)
    else {
        return Ok(false);
    };
    let base = high + 1;
    sqlx::query(
        "INSERT INTO rollout_attempt_policy (attempt_id, run_id, base, parent, high, reserved_through)
         VALUES ($1,$2,$3,$4,$3,$5)",
    )
    .bind(attempt.id)
    .bind(run)
    .bind(base)
    .bind(parent)
    .bind(last)
    .execute(&mut **tx)
    .await?;
    orphan(tx, run, attempt.id).await?;
    Ok(true)
}

fn verified(workers: u64, delta: f64, fingerprint: &str) -> bool {
    workers == 1 && (0.0..=0.05).contains(&delta) && !fingerprint.is_empty()
}

// Recovery can orphan an already verified version before its admitted batch is dispatched.
fn proof_step(state: i16, summary: &Value) -> Option<i64> {
    if matches!(state, 4 | 5)
        && verified(
            summary["acked_workers"].as_u64()?,
            summary["probe_delta"].as_f64()?,
            summary["fingerprint"].as_str()?,
        )
    {
        return summary["trainer_step"].as_i64();
    }
    None
}

async fn synchronous_admission(
    tx: &mut Tx,
    attempt: Uuid,
    version: i64,
    body: &Body,
) -> Result<Admission, sqlx::Error> {
    let batch = match body {
        Body::PolicyVersion(v) => {
            if matches!(
                v.state(),
                PolicyVersionState::Active | PolicyVersionState::Superseded
            ) && (i64::try_from(v.trainer_step).is_err()
                || !verified(v.acked_workers.into(), v.probe_delta, &v.fingerprint))
            {
                return Ok(Admission::Refused);
            }
            return Ok(Admission::Fenced);
        }
        Body::RolloutBatch(b) => b,
        _ => return Ok(Admission::Refused),
    };
    let Ok(step) = i64::try_from(batch.trainer_step) else {
        return Ok(Admission::Refused);
    };
    if batch.policy_version_min != batch.policy_version_max
        || batch.n_samples == 0
        || batch.lag_histogram.len() != 1
        || batch.lag_histogram.get(&0).copied() != Some(batch.n_samples.into())
    {
        return Ok(Admission::Refused);
    }
    let policy: Option<(i16, Value)> = sqlx::query_as(
        "SELECT COALESCE(p.state_before_recovery,p.state), p.summary FROM policy_versions p
         JOIN rollout_attempt_policy h ON h.run_id=p.run_id AND h.attempt_id=p.attempt_id
         WHERE h.attempt_id=$1 AND p.version=$2",
    )
    .bind(attempt)
    .bind(version)
    .fetch_optional(&mut **tx)
    .await?;
    Ok(match policy {
        Some((state, summary)) if proof_step(state, &summary) == Some(step) => Admission::Fenced,
        Some((4..=7, _)) => Admission::Refused,
        _ => Admission::AwaitingPolicy {
            attempt,
            version,
            step,
        },
    })
}

/// The job row serializes admission with publication, so a later proof cannot miss a waiter.
/// Return whether this attempt publishes complete, synchronous policy events.
pub(super) async fn admission(
    tx: &mut Tx,
    attempt: Uuid,
    body: &Body,
    allocate: bool,
) -> Result<(Admission, bool), sqlx::Error> {
    let (min, max, batch) = match body {
        Body::PolicyVersion(v) => (v.policy_version, v.policy_version, false),
        Body::RolloutBatch(b) => (b.policy_version_min, b.policy_version_max, true),
        _ => return Ok((Admission::Refused, false)),
    };
    let (Ok(min), Ok(max)) = (i64::try_from(min), i64::try_from(max)) else {
        return Ok((Admission::Refused, false));
    };
    if max < min || max == i64::MAX {
        return Ok((Admission::Refused, false));
    }
    let range: Option<(i64, Option<i64>, Option<i64>, String)> = sqlx::query_as(
        "SELECT h.base, h.parent, h.reserved_through, r.algorithm_id
         FROM rollout_attempt_policy h JOIN runs r ON r.id=h.run_id WHERE h.attempt_id=$1",
    )
    .bind(attempt)
    .fetch_optional(&mut **tx)
    .await?;
    let mut admission = Admission::Fenced;
    let mut synchronous = false;
    if let Some((base, parent, last, algorithm)) = range {
        // Existing P35 attempts have no reservation. Other trainers can still sample the parent.
        synchronous = last.is_some() && grouped_method(&algorithm);
        if last.is_some_and(|last| max > last)
            || (min < base
                && (synchronous || !batch || parent != Some(min) || (max < base && max != min)))
        {
            return Ok((Admission::Refused, false));
        }
        if synchronous {
            admission = synchronous_admission(tx, attempt, min, body).await?;
        }
        if !allocate || admission == Admission::Refused {
            return Ok((admission, synchronous));
        }
        sqlx::query("UPDATE rollout_attempt_policy SET high=GREATEST(high,$2) WHERE attempt_id=$1")
            .bind(attempt)
            .bind(max)
            .execute(&mut **tx)
            .await?;
    } else if allocate {
        // Attempts already running at upgrade can still report allocations before dispatch.
        sqlx::query(
            "INSERT INTO rollout_attempt_policy (attempt_id, run_id, base, high)
             SELECT a.id, j.run_id, 0, $2 FROM job_attempts a JOIN jobs j ON j.id=a.job_id
             WHERE a.id=$1 AND j.run_id IS NOT NULL
             ON CONFLICT (attempt_id) DO UPDATE SET high=GREATEST(rollout_attempt_policy.high,EXCLUDED.high)",
        )
        .bind(attempt)
        .bind(max)
        .execute(&mut **tx)
        .await?;
    }
    Ok((admission, synchronous))
}

/// Only a verified activation at the sampled step can release a queued batch.
pub(super) async fn release(
    tx: &mut Tx,
    attempt: Uuid,
    version: i64,
    state: i16,
    summary: &Value,
) -> Result<(), sqlx::Error> {
    if state < 4 {
        return Ok(());
    }
    let step = proof_step(state, summary);
    sqlx::query(
        "DELETE FROM node_control_inbox WHERE waiting_attempt=$1 AND waiting_version=$2
                 AND waiting_step IS DISTINCT FROM $3",
    )
    .bind(attempt)
    .bind(version)
    .bind(step)
    .execute(&mut **tx)
    .await?;
    if let Some(step) = step {
        sqlx::query(
            "UPDATE node_control_inbox SET waiting_attempt=NULL, waiting_version=NULL, waiting_step=NULL
             WHERE waiting_attempt=$1 AND waiting_version=$2 AND waiting_step=$3",
        )
        .bind(attempt)
        .bind(version)
        .bind(step)
        .execute(&mut **tx)
        .await?;
    }
    Ok(())
}

/// Applies the recovery cutoff to stored history, including events dispatched after recovery.
pub(super) async fn orphan(tx: &mut Tx, run: Uuid, current: Uuid) -> Result<(), sqlx::Error> {
    sqlx::query(
        "UPDATE policy_versions p
         SET state_before_recovery=p.state, state=7, summary=jsonb_set(p.summary,'{state}','\"POLICY_VERSION_STATE_ORPHANED\"')
         FROM rollout_attempt_policy h
         WHERE h.attempt_id=$2 AND h.run_id=$1 AND p.run_id=$1
           AND p.attempt_id<>h.attempt_id AND p.version<h.base
           AND (h.parent IS NULL OR p.version>h.parent) AND p.state NOT IN (6,7)",
    )
    .bind(run)
    .bind(current)
    .execute(&mut **tx)
    .await?;
    Ok(())
}
