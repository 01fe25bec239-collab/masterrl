use crate::db::Tx;
use crate::modules::jobs::AttemptRow;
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

/// Records assigned versions before acknowledging the event, even if dispatch runs after retry.
pub(super) async fn admitted(
    tx: &mut Tx,
    attempt: Uuid,
    min: i64,
    max: i64,
    batch: bool,
) -> Result<bool, sqlx::Error> {
    if max < min || max == i64::MAX {
        return Ok(false);
    }
    let base: Option<(i64, Option<i64>, Option<i64>)> = sqlx::query_as(
        "SELECT base, parent, reserved_through FROM rollout_attempt_policy WHERE attempt_id=$1",
    )
    .bind(attempt)
    .fetch_optional(&mut **tx)
    .await?;
    if let Some((base, parent, last)) = base {
        if last.is_some_and(|last| max > last)
            || (min < base && (!batch || parent != Some(min) || (max < base && max != min)))
        {
            return Ok(false);
        }
        sqlx::query("UPDATE rollout_attempt_policy SET high=GREATEST(high,$2) WHERE attempt_id=$1")
            .bind(attempt)
            .bind(max)
            .execute(&mut **tx)
            .await?;
    } else {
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
    Ok(true)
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
