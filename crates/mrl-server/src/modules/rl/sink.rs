use crate::db::{Db, Tx};
use crate::modules::audit::PgAuditSink;
use crate::modules::jobs::{scope::org_text, JobsError};
use crate::modules::nodes::lanes::{Admission, Delivery, LaneItem, LaneKind, LaneSink, SinkError};
use crate::seams::{AuditEvent, AuditOutcome, AuditSink};
use mrl_domain::ids::{ArtifactId, AttemptId, JobId, ProjectId};
use mrl_proto::agent::v1::agent_message::Body;
use mrl_proto::worker::v1::{
    worker_message::Body as WorkerBody, PolicyVersionState, RolloutArchiveStaged,
};
use prost::Message;
use serde_json::{json, Value};
use sqlx::Row;
use std::ops::RangeInclusive;
use uuid::Uuid;

pub(super) struct RolloutSink(pub(super) Db);

struct ArchiveRef {
    id: ArtifactId,
    versions: RangeInclusive<u64>,
}

enum Record {
    Version(i64, PolicyVersionState, Value),
    Batch(i64, Option<ArchiveRef>, Option<RolloutArchiveStaged>, Value),
}

fn record(body: &WorkerBody) -> Option<Record> {
    match body {
        WorkerBody::PolicyVersion(v)
            if v.encoded_len() <= 65536
                && (1..=7).contains(&v.state)
                && v.probe_delta.is_finite() =>
        {
            Some(Record::Version(
                v.policy_version.try_into().ok()?,
                v.state(),
                json!({
                    "policy_version":v.policy_version,"parent_policy_version":v.parent_policy_version,
                    "state":v.state().as_str_name(),"trainer_step":v.trainer_step,"fingerprint":v.fingerprint,
                    "full_hash":v.full_hash,"checkpoint_id":v.checkpoint_id,"acked_workers":v.acked_workers,
                    "transfer_ms":v.transfer_ms,"probe_delta":v.probe_delta,"abort_reason":v.abort_reason,
                    "time":v.time.as_ref().map(|t|json!({"seconds":t.seconds,"nanos":t.nanos})),
                    "optimizer_updates":v.optimizer_updates
                }),
            ))
        }
        WorkerBody::RolloutBatch(b)
            if b.encoded_len() <= 65536
                && (0.0..=1.0).contains(&b.truncated_frac)
                && b.policy_version_min <= b.policy_version_max =>
        {
            Some(Record::Batch(
                b.batch_no.try_into().ok()?,
                b.archive_ref.parse().ok().map(|id| ArchiveRef {
                    id,
                    versions: b.policy_version_min..=b.policy_version_max,
                }),
                b.staged_archive
                    .as_ref()
                    .filter(|a| {
                        (b.policy_version_min..=b.policy_version_max).contains(&a.policy_version)
                            && a.policy_version <= i64::MAX as u64
                            && (1..=64 << 20).contains(&a.size)
                            && a.sha256.len() == 64
                            && a.sha256
                                .bytes()
                                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                    })
                    .cloned(),
                json!({
                    "batch_no":b.batch_no,"trainer_step":b.trainer_step,"policy_version_min":b.policy_version_min,
                    "policy_version_max":b.policy_version_max,"lag_histogram":b.lag_histogram,
                    "n_prompts":b.n_prompts,"n_samples":b.n_samples,"tokens_generated":b.tokens_generated,
                    "truncated_frac":b.truncated_frac,"reward_version_id":b.reward_version_id,"archive_ref":null
                }),
            ))
        }
        _ => None,
    }
}

// Delivery can skip intermediate states, but it cannot cross between branches of the lifecycle.
fn precedes(earlier: PolicyVersionState, later: PolicyVersionState) -> bool {
    use PolicyVersionState::*;
    matches!(
        (earlier, later),
        (
            Proposed,
            Transferring | Acked | Active | Superseded | Aborted | Orphaned
        ) | (
            Transferring,
            Acked | Active | Superseded | Aborted | Orphaned
        ) | (Acked, Active | Superseded | Orphaned)
            | (Active, Superseded | Orphaned)
            | (Superseded, Orphaned)
    )
}

fn missing(v: &Value) -> bool {
    v.is_null() || v.as_str() == Some("") || v.as_f64() == Some(0.0)
}

async fn store_version(
    tx: &mut Tx,
    run: Uuid,
    attempt: AttemptId,
    version: i64,
    state: PolicyVersionState,
    mut summary: Value,
    synchronous: bool,
) -> Result<bool, JobsError> {
    // The caller holds the run row lock across this read and write.
    let current: Option<(Uuid, i16, Value, Option<i16>)> = sqlx::query_as(
        "SELECT attempt_id, state, summary, state_before_recovery FROM policy_versions WHERE run_id=$1 AND version=$2",
    )
    .bind(run)
    .bind(version)
    .fetch_optional(&mut **tx)
    .await?;
    let mut next = state;
    let mut recovered = false;
    if let Some((owner, previous, mut kept, before_recovery)) = current {
        recovered = before_recovery.is_some();
        let previous =
            PolicyVersionState::try_from(i32::from(before_recovery.unwrap_or(previous))).ok();
        let Some(previous) = previous.filter(|_| owner == attempt.as_uuid()) else {
            return Ok(false);
        };
        let advance = precedes(previous, state);
        if !advance && !precedes(state, previous) {
            return Ok(false);
        }
        if synchronous {
            // P38 emits complete events. Zero is a real step and a real probe delta.
            // Never build proof by merging a proposal or a late ACK into an activation.
            if !advance {
                return Ok(false);
            }
            if matches!(
                previous,
                PolicyVersionState::Active | PolicyVersionState::Superseded
            ) {
                if state == PolicyVersionState::Superseded
                    && [
                        "trainer_step",
                        "parent_policy_version",
                        "fingerprint",
                        "full_hash",
                        "checkpoint_id",
                        "optimizer_updates",
                        "acked_workers",
                        "probe_delta",
                    ]
                    .iter()
                    .any(|field| kept[*field] != summary[*field])
                {
                    return Ok(false);
                }
                summary = kept;
            }
        } else {
            let before = kept.clone();
            if let Some(incoming) = summary.as_object() {
                for (field, value) in incoming {
                    // The wire uses proto3 defaults for fields a state event leaves out.
                    let state_data = matches!(
                        field.as_str(),
                        "state"
                            | "time"
                            | "acked_workers"
                            | "transfer_ms"
                            | "probe_delta"
                            | "abort_reason"
                    );
                    if !missing(value) && (missing(&kept[field]) || advance && state_data) {
                        kept[field] = value.clone();
                    }
                }
            }
            if !advance {
                if kept == before {
                    return Ok(false);
                }
                next = previous;
            }
            summary = kept;
        }
    }
    let before_recovery = (recovered && next != PolicyVersionState::Aborted).then_some(next as i16);
    if before_recovery.is_some() {
        next = PolicyVersionState::Orphaned;
    }
    summary["state"] = json!(next.as_str_name());
    sqlx::query(
        "INSERT INTO policy_versions(run_id, attempt_id, version, state, summary, state_before_recovery)
         VALUES ($1, $2, $3, $4, $5, $6)
         ON CONFLICT(run_id, version) DO UPDATE
         SET state = EXCLUDED.state, summary = EXCLUDED.summary,
             state_before_recovery = EXCLUDED.state_before_recovery",
    )
    .bind(run)
    .bind(attempt.as_uuid())
    .bind(version)
    .bind(next as i16)
    .bind(&summary)
    .bind(before_recovery)
    .execute(&mut **tx)
    .await?;
    super::policy::release(
        tx,
        attempt.as_uuid(),
        version,
        before_recovery.unwrap_or(next as i16),
        &summary,
    )
    .await?;
    Ok(true)
}

// The worker supplies a P19 artifact ID. Only its checked Parquet file for this
// batch, linked to this run and allowed by the dataset policy, can be indexed.
async fn archived(
    tx: &mut Tx,
    run: Uuid,
    org: Uuid,
    project: ProjectId,
    archive: &ArchiveRef,
    batch: i64,
) -> Result<bool, JobsError> {
    let path: Option<Option<String>> = sqlx::query_scalar(
        "SELECT a.manifest->'files'->0->>'path'
           FROM artifacts a
           JOIN lineage_edges l ON l.org_id=a.org_id AND l.to_kind='art' AND l.to_id=a.id
          WHERE a.id=$1 AND a.org_id=$2 AND a.project_id=$3 AND a.kind='other'
            AND a.state='COMMITTED' AND a.files_checked AND a.manifest->'files'->1 IS NULL
            AND l.from_kind='run' AND l.from_id=$4 AND l.relation='produced'
            AND rollout_archive_allowed($5, $4)",
    )
    .bind(archive.id.as_uuid())
    .bind(crate::modules::telemetry::storage_org(org))
    .bind(project.to_string())
    .bind(run)
    .bind(org)
    .fetch_optional(&mut **tx)
    .await?;
    let Some(path) = path.flatten() else {
        return Ok(false);
    };
    let batch_suffix = format!("/{batch}.parquet");
    let version = path
        .strip_prefix("rollouts/")
        .and_then(|p| p.strip_suffix(&batch_suffix))
        .and_then(|v| v.parse::<u64>().ok().filter(|n| n.to_string() == v));
    Ok(version.is_some_and(|v| archive.versions.contains(&v)))
}

impl RolloutSink {
    async fn store(&self, item: LaneItem, lease: Option<Uuid>) -> Result<Delivery, JobsError> {
        let fenced = lease.is_some();
        let Some(Body::Worker(relay)) = item.message.body else {
            return Ok(Delivery::Rejected);
        };
        let Some(at) = relay.attempt else {
            return Ok(Delivery::Rejected);
        };
        let (Ok(attempt), Ok(job), Ok(epoch)) = (
            at.attempt_id.parse::<AttemptId>(),
            at.job_id.parse::<JobId>(),
            i64::try_from(at.fencing_epoch),
        ) else {
            return Ok(Delivery::Rejected);
        };
        let Some(body) = relay.message.and_then(|m| m.body) else {
            return Ok(Delivery::Rejected);
        };
        let Some(record) = record(&body) else {
            return Ok(Delivery::Rejected);
        };
        let summary = match &record {
            Record::Version(_, _, s) | Record::Batch(_, _, _, s) => s,
        };
        if crate::modules::jobs::scope::no_nul(summary).is_err() {
            return Ok(Delivery::Rejected);
        }

        let mut tx = self.0.begin().await?;
        let owner = sqlx::query(
            "SELECT r.id, r.org_id, r.project_id, j.current_attempt_id FROM job_attempts a
          JOIN jobs j ON j.id=a.job_id JOIN runs r ON r.id=j.run_id
          WHERE a.id=$1 AND j.id=$2 AND a.epoch=$3
          AND ($5 OR j.epoch=$3 AND EXISTS(SELECT 1 FROM attempt_placements p
                       WHERE p.attempt_id=a.id AND p.node_id=$4 AND p.role='trainer'))
          FOR NO KEY UPDATE OF j,r",
        )
        .bind(attempt.as_uuid())
        .bind(job.as_uuid())
        .bind(epoch)
        .bind(item.node_id)
        .bind(fenced)
        .fetch_optional(&mut *tx)
        .await?;
        let Some(row) = owner else {
            return Ok(Delivery::Rejected);
        };
        let (admission, synchronous) =
            super::policy::admission(&mut tx, attempt.as_uuid(), &body, false).await?;
        match (admission, lease) {
            (Admission::Fenced, _) => {}
            (
                Admission::AwaitingPolicy {
                    attempt,
                    version,
                    step,
                },
                Some(token),
            ) => {
                // Pre-38002 rows have no wait key. Install it under the same job lock
                // as publication, and relinquish only this dispatcher's lease.
                sqlx::query(
                    "UPDATE node_control_inbox SET waiting_attempt=$1, waiting_version=$2,
                         waiting_step=$3, leased_until=NULL, lease_token=NULL
                     WHERE node_id=$4 AND stream=$5 AND seq=$6 AND lease_token=$7",
                )
                .bind(attempt)
                .bind(version)
                .bind(step)
                .bind(item.node_id)
                .bind(item.stream as i16)
                .bind(item.seq as i64)
                .bind(token)
                .execute(&mut *tx)
                .await?;
                tx.commit().await?;
                return Ok(Delivery::Deferred);
            }
            _ => return Ok(Delivery::Rejected),
        }
        let run: Uuid = row.try_get("id")?;
        let org: Uuid = row.try_get("org_id")?;
        let project = ProjectId::from_uuid(row.try_get("project_id")?);
        let (written, action) = match record {
            Record::Version(version, state, summary) => (
                store_version(&mut tx, run, attempt, version, state, summary, synchronous).await?,
                "worker.policy_version",
            ),
            Record::Batch(batch, archive, staged, mut summary) => {
                summary["archive_ref"] = match archive {
                    Some(archive)
                        if archived(&mut tx, run, org, project, &archive, batch).await? =>
                    {
                        json!(archive.id)
                    }
                    _ => Value::Null,
                };
                let result = sqlx::query(
                    "INSERT INTO rollout_batches(run_id, attempt_id, batch_no, summary)
                     VALUES ($1, $2, $3, $4)
                     ON CONFLICT(attempt_id, batch_no) DO UPDATE
                       SET summary = jsonb_set(rollout_batches.summary, '{archive_ref}', EXCLUDED.summary->'archive_ref')
                     WHERE rollout_batches.summary->>'archive_ref' IS NULL
                       AND EXCLUDED.summary->>'archive_ref' IS NOT NULL
                       AND rollout_batches.summary - 'archive_ref' = EXCLUDED.summary - 'archive_ref'",
                )
                .bind(run)
                .bind(attempt.as_uuid())
                .bind(batch)
                .bind(&summary)
                .execute(&mut *tx)
                .await?;
                if let Some(staged) = staged.filter(|_| fenced && summary["archive_ref"].is_null())
                {
                    sqlx::query(
                        "INSERT INTO rollout_archive_uploads(attempt_id,batch_no,node_id,policy_version,size_bytes,sha256)
                         SELECT $1,$2,$3,$4,$5,$6
                         FROM rollout_batches b
                         WHERE b.attempt_id=$1 AND b.batch_no=$2 AND b.summary=$7
                           AND rollout_archive_allowed($8, b.run_id)
                         ON CONFLICT (attempt_id,batch_no) DO NOTHING",
                    )
                    .bind(attempt.as_uuid())
                    .bind(batch)
                    .bind(item.node_id)
                    .bind(staged.policy_version as i64)
                    .bind(staged.size as i64)
                    .bind(&staged.sha256)
                    .bind(&summary)
                    .bind(org)
                    .execute(&mut *tx)
                    .await?;
                }
                (result.rows_affected() != 0, "worker.rollout_batch")
            }
        };
        let current: Option<Uuid> = row.try_get("current_attempt_id")?;
        if let Some(current) = current.filter(|current| *current != attempt.as_uuid()) {
            super::policy::orphan(&mut tx, run, current).await?;
        }
        if written {
            PgAuditSink::new(self.0.clone())
                .record_in(
                    &mut tx,
                    AuditEvent {
                        at: time::OffsetDateTime::now_utc(),
                        actor: format!("node_{}", item.node_id),
                        org: org_text(org),
                        project: Some(project.to_string()),
                        action: action.into(),
                        target: at.attempt_id,
                        outcome: AuditOutcome::Success,
                        trace_id: format!("{}:{}", item.stream as i32, item.seq),
                    },
                )
                .await?;
        }
        tx.commit().await?;
        Ok(Delivery::Taken)
    }
}

#[async_trait::async_trait]
impl LaneSink for RolloutSink {
    fn name(&self) -> &'static str {
        "rollout"
    }
    fn lanes(&self) -> &'static [LaneKind] {
        &[LaneKind::Control]
    }
    fn control_kinds(&self) -> &'static [&'static str] {
        &["worker.policy_version", "worker.rollout_batch"]
    }
    async fn admit(
        &self,
        tx: &mut Tx,
        node: Uuid,
        msg: &mrl_proto::agent::v1::AgentMessage,
    ) -> Result<Admission, sqlx::Error> {
        let Some(Body::Worker(relay)) = &msg.body else {
            return Ok(Admission::Refused);
        };
        let Some(at) = &relay.attempt else {
            return Ok(Admission::Refused);
        };
        let (Ok(attempt), Ok(job), Ok(epoch)) = (
            at.attempt_id.parse::<AttemptId>(),
            at.job_id.parse::<JobId>(),
            i64::try_from(at.fencing_epoch),
        ) else {
            return Ok(Admission::Refused);
        };
        if !matches!(relay.role_id.as_str(), "trainer" | "trainer.0") {
            return Ok(Admission::Refused);
        }
        let live: Option<Uuid> = sqlx::query_scalar(
            "SELECT j.id FROM jobs j JOIN job_attempts a ON a.job_id=j.id AND a.id=$1
              WHERE j.id=$2 AND a.epoch=$3 AND j.epoch=$3 AND j.current_attempt_id=a.id
                AND a.state IN ('PENDING','LAUNCHING','RUNNING')
                AND EXISTS (SELECT FROM attempt_placements p
                             WHERE p.attempt_id=a.id AND p.node_id=$4 AND p.role='trainer')
                AND EXISTS (SELECT FROM resource_reservations r WHERE r.attempt_id=a.id
                             AND r.node_id=$4 AND r.epoch=$3 AND r.state='ACTIVE'
                             AND r.lease_expires_at > clock_timestamp())
              FOR NO KEY UPDATE OF j,a",
        )
        .bind(attempt.as_uuid())
        .bind(job.as_uuid())
        .bind(epoch)
        .bind(node)
        .fetch_optional(&mut **tx)
        .await?;
        if live.is_none() {
            return Ok(Admission::Refused);
        }
        let Some(body) = relay.message.as_ref().and_then(|m| m.body.as_ref()) else {
            return Ok(Admission::Refused);
        };
        if record(body).is_none() {
            return Ok(Admission::Refused);
        }
        super::policy::admission(tx, attempt.as_uuid(), body, true)
            .await
            .map(|(admission, _)| admission)
    }

    async fn deliver(&self, item: LaneItem) -> Result<(), SinkError> {
        self.store(item, None).await.map(|_| ()).map_err(sink_error)
    }

    async fn deliver_fenced(&self, item: LaneItem, lease: Uuid) -> Result<Delivery, SinkError> {
        self.store(item, Some(lease)).await.map_err(sink_error)
    }
}

fn sink_error(error: JobsError) -> SinkError {
    SinkError {
        sink: "rollout",
        detail: error.to_string(),
    }
}
