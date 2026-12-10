//! Handing out items (`next-item`) and taking labels.
//!
//! An item goes to a person while it has fewer than `overlap` people's labels plus live
//! assignments, the person hasn't labelled it, and (with `no_self_review`) the person didn't
//! make its answers. The item row is locked while it is handed out (`SKIP LOCKED`), so two
//! people asking at once never push an item past its overlap. Asking again before answering
//! gives the same item back; an assignment that runs out returns the item to the queue.

use crate::db::Tx;
use serde_json::Value;
use time::OffsetDateTime;
use uuid::Uuid;

/// An item as the person labelling it sees it.
#[derive(Debug, Clone, sqlx::FromRow)]
pub struct Assigned {
    /// Item.
    pub item_id: Uuid,
    /// Its number in the task.
    pub seq: i32,
    /// The request.
    pub prompt: String,
    /// First answer.
    pub response_a: String,
    /// Second answer (pairwise).
    pub response_b: Option<String>,
    /// Pairwise: the second answer is shown on the left.
    pub swapped: bool,
    /// The assignment ends.
    pub expires_at: OffsetDateTime,
    /// Guideline version pinned to this assignment.
    pub guideline_version: i32,
    /// Guideline text pinned to this assignment.
    pub guidelines: String,
}

/// The person's open assignment in `task`, or a new one; `None` when nothing is left for
/// them.
pub async fn next(
    tx: &mut Tx,
    task: Uuid,
    who: &str,
    (overlap, ttl_seconds, no_self_review): (u32, u32, bool),
) -> Result<Option<Assigned>, sqlx::Error> {
    let open: Option<Assigned> = sqlx::query_as(
        "SELECT i.id AS item_id, i.seq, i.prompt, i.response_a, i.response_b, i.swapped,
                a.expires_at, g.version AS guideline_version, g.body AS guidelines
           FROM feedback_assignments a JOIN feedback_items i ON i.id = a.item_id
           JOIN annotation_guidelines g ON g.task_id = a.task_id AND g.version = a.guideline_version
          WHERE a.task_id = $1 AND a.annotator = $2 AND a.done_at IS NULL
            AND a.expires_at > now()
            AND NOT EXISTS (SELECT 1 FROM feedback_records r
                             WHERE r.item_id = a.item_id AND r.annotator = $2)
          ORDER BY a.assigned_at LIMIT 1",
    )
    .bind(task)
    .bind(who)
    .fetch_optional(&mut **tx)
    .await?;
    if open.is_some() {
        return Ok(open);
    }
    let pick: Option<Uuid> = sqlx::query_scalar(
        "SELECT i.id FROM feedback_items i
          WHERE i.task_id = $1
            AND NOT EXISTS (SELECT 1 FROM feedback_records r
                             WHERE r.item_id = i.id AND r.annotator = $2)
            AND NOT EXISTS (SELECT 1 FROM feedback_assignments a
                             WHERE a.item_id = i.id AND a.annotator = $2
                               AND (a.done_at IS NOT NULL OR a.expires_at > now()))
            AND (NOT $3 OR coalesce(i.origin ->> 'made_by', '') <> $2)
            AND (SELECT count(DISTINCT r.annotator) FROM feedback_records r
                  WHERE r.item_id = i.id AND r.annotator_kind = 'human')
              + (SELECT count(*) FROM feedback_assignments a
                  WHERE a.item_id = i.id AND a.done_at IS NULL AND a.expires_at > now()
                    AND a.annotator <> $2) < $4
          ORDER BY i.seq
          LIMIT 1
          FOR UPDATE OF i SKIP LOCKED",
    )
    .bind(task)
    .bind(who)
    .bind(no_self_review)
    .bind(i64::from(overlap))
    .fetch_optional(&mut **tx)
    .await?;
    let Some(item) = pick else {
        return Ok(None);
    };
    sqlx::query(
        "INSERT INTO feedback_assignments (id, org_id, task_id, item_id, annotator, expires_at, guideline_version)
         SELECT $1, i.org_id, i.task_id, i.id, $3, now() + make_interval(secs => $4), t.guideline_version
           FROM feedback_items i JOIN feedback_tasks t ON t.id = i.task_id WHERE i.id = $2
         ON CONFLICT (item_id, annotator) DO UPDATE
            SET assigned_at = now(), expires_at = EXCLUDED.expires_at, done_at = NULL,
                guideline_version = EXCLUDED.guideline_version",
    )
    .bind(Uuid::now_v7())
    .bind(item)
    .bind(who)
    .bind(f64::from(ttl_seconds))
    .execute(&mut **tx)
    .await?;
    sqlx::query_as(
        "SELECT i.id AS item_id, i.seq, i.prompt, i.response_a, i.response_b, i.swapped,
                a.expires_at, g.version AS guideline_version, g.body AS guidelines
           FROM feedback_items i JOIN feedback_assignments a
             ON a.item_id = i.id AND a.annotator = $2
           JOIN annotation_guidelines g ON g.task_id = a.task_id AND g.version = a.guideline_version
          WHERE i.id = $1",
    )
    .bind(item)
    .bind(who)
    .fetch_optional(&mut **tx)
    .await
}

/// A new record.
#[derive(Debug, Clone)]
pub struct NewRecord {
    /// Org.
    pub org_id: Uuid,
    /// Task.
    pub task_id: Uuid,
    /// Item.
    pub item_id: Uuid,
    /// Person or `ai:<provider>`.
    pub annotator: String,
    /// The AI provider, for AI labels.
    pub provider_id: Option<Uuid>,
    /// The judge template version, for AI labels.
    pub judge_template: Option<i32>,
    /// The stored label (or none when skipped).
    pub value: Option<Value>,
    /// Why it was skipped.
    pub skip_reason: Option<String>,
    /// The guideline version the person saw.
    pub guideline_version: i32,
    /// Milliseconds spent.
    pub time_ms: Option<i32>,
    /// The record this one replaces.
    pub supersedes_id: Option<Uuid>,
    /// The client's key, for retries.
    pub idempotency_key: Option<String>,
    /// SHA-256 of the request, to tell a retry from a different request with the same key.
    pub request_sha256: Option<String>,
}

/// Inserts `r`; `false` when an AI label for the item and provider already exists.
pub async fn insert(tx: &mut Tx, r: &NewRecord, id: Uuid) -> Result<bool, sqlx::Error> {
    let ai = r.provider_id.is_some();
    let done = sqlx::query(
        "INSERT INTO feedback_records (id, org_id, task_id, item_id, annotator, annotator_kind,
            source, provider_id, judge_template, value, skip_reason, guideline_version, time_ms,
            supersedes_id, idempotency_key, request_sha256)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16)
         ON CONFLICT (item_id, provider_id) WHERE annotator_kind = 'ai_judge' DO NOTHING",
    )
    .bind(id)
    .bind(r.org_id)
    .bind(r.task_id)
    .bind(r.item_id)
    .bind(&r.annotator)
    .bind(if ai { "ai_judge" } else { "human" })
    .bind(if ai { "ai_pref" } else { "human_pref" })
    .bind(r.provider_id)
    .bind(r.judge_template)
    .bind(&r.value)
    .bind(&r.skip_reason)
    .bind(r.guideline_version)
    .bind(r.time_ms)
    .bind(r.supersedes_id)
    .bind(&r.idempotency_key)
    .bind(&r.request_sha256)
    .execute(&mut **tx)
    .await?;
    if !ai {
        sqlx::query(
            "UPDATE feedback_assignments SET done_at = coalesce(done_at, now())
              WHERE item_id = $1 AND annotator = $2",
        )
        .bind(r.item_id)
        .bind(&r.annotator)
        .execute(&mut **tx)
        .await?;
    }
    Ok(done.rows_affected() == 1)
}
