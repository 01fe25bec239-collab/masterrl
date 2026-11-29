use crate::db::Db;
use crate::modules::audit::PgAuditSink;
use crate::modules::jobs::{scope::org_text, JobsError};
use crate::modules::nodes::lanes::{LaneItem, LaneKind, LaneSink, SinkError};
use crate::seams::{AuditEvent, AuditOutcome, AuditSink};
use mrl_domain::ids::{AttemptId, JobId, ProjectId};
use mrl_proto::agent::v1::agent_message::Body;
use mrl_proto::worker::v1::worker_message::Body as WorkerBody;
use prost::Message;
use serde_json::{json, Value};
use sqlx::Row;
use uuid::Uuid;

pub(super) struct RolloutSink(pub(super) Db);

enum Record {
    Version(i64, i16, Value),
    Batch(i64, Value),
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
                v.state as i16,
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
            let archive = (!b.archive_ref.is_empty()).then_some(&b.archive_ref);
            Some(Record::Batch(
                b.batch_no.try_into().ok()?,
                json!({
                    "batch_no":b.batch_no,"trainer_step":b.trainer_step,"policy_version_min":b.policy_version_min,
                    "policy_version_max":b.policy_version_max,"lag_histogram":b.lag_histogram,
                    "n_prompts":b.n_prompts,"n_samples":b.n_samples,"tokens_generated":b.tokens_generated,
                    "truncated_frac":b.truncated_frac,"reward_version_id":b.reward_version_id,"archive_ref":archive
                }),
            ))
        }
        _ => None,
    }
}

impl RolloutSink {
    async fn store(&self, item: LaneItem) -> Result<(), JobsError> {
        let Some(Body::Worker(relay)) = item.message.body else {
            return Ok(());
        };
        let Some(at) = relay.attempt else {
            return Ok(());
        };
        let (Ok(attempt), Ok(job), Ok(epoch)) = (
            at.attempt_id.parse::<AttemptId>(),
            at.job_id.parse::<JobId>(),
            i64::try_from(at.fencing_epoch),
        ) else {
            return Ok(());
        };
        let Some(record) = relay.message.and_then(|m| m.body).as_ref().and_then(record) else {
            return Ok(());
        };
        let summary = match &record {
            Record::Version(_, _, s) | Record::Batch(_, s) => s,
        };
        if crate::modules::jobs::scope::no_nul(summary).is_err() {
            return Ok(());
        }

        let mut tx = self.0.begin().await?;
        let owner = sqlx::query(
            "SELECT r.id, r.org_id, r.project_id FROM job_attempts a
          JOIN jobs j ON j.id=a.job_id JOIN runs r ON r.id=j.run_id
          WHERE a.id=$1 AND j.id=$2 AND a.epoch=$3 AND j.epoch=$3
          AND EXISTS(SELECT 1 FROM attempt_placements p WHERE p.attempt_id=a.id AND p.node_id=$4)
          FOR NO KEY UPDATE OF j,r",
        )
        .bind(attempt.as_uuid())
        .bind(job.as_uuid())
        .bind(epoch)
        .bind(item.node_id)
        .fetch_optional(&mut *tx)
        .await?;
        let Some(row) = owner else { return Ok(()) };
        let run: Uuid = row.try_get("id")?;
        let (written, action) = match record {
            Record::Version(version, state, summary) => {
                let result = sqlx::query(
                    "INSERT INTO policy_versions(run_id, attempt_id, version, state, summary)
                     VALUES ($1, $2, $3, $4, $5)
                     ON CONFLICT(run_id, version) DO UPDATE
                     SET state = EXCLUDED.state, summary = EXCLUDED.summary
                     WHERE policy_versions.attempt_id = EXCLUDED.attempt_id
                       AND policy_versions.state < EXCLUDED.state
                       AND (EXCLUDED.state != 6 OR policy_versions.state < 4)",
                )
                .bind(run)
                .bind(attempt.as_uuid())
                .bind(version)
                .bind(state)
                .bind(summary)
                .execute(&mut *tx)
                .await?;
                (result, "worker.policy_version")
            }
            Record::Batch(batch, summary) => {
                let result = sqlx::query(
                    "INSERT INTO rollout_batches(run_id, attempt_id, batch_no, summary)
                     VALUES ($1, $2, $3, $4) ON CONFLICT DO NOTHING",
                )
                .bind(run)
                .bind(attempt.as_uuid())
                .bind(batch)
                .bind(summary)
                .execute(&mut *tx)
                .await?;
                (result, "worker.rollout_batch")
            }
        };
        if written.rows_affected() != 0 {
            PgAuditSink::new(self.0.clone())
                .record_in(
                    &mut tx,
                    AuditEvent {
                        at: time::OffsetDateTime::now_utc(),
                        actor: format!("node_{}", item.node_id),
                        org: org_text(row.try_get("org_id")?),
                        project: Some(ProjectId::from_uuid(row.try_get("project_id")?).to_string()),
                        action: action.into(),
                        target: at.attempt_id,
                        outcome: AuditOutcome::Success,
                        trace_id: format!("{}:{}", item.stream as i32, item.seq),
                    },
                )
                .await?;
        }
        tx.commit().await?;
        Ok(())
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
    async fn deliver(&self, item: LaneItem) -> Result<(), SinkError> {
        self.store(item).await.map_err(|e| SinkError {
            sink: "rollout",
            detail: e.to_string(),
        })
    }
}
