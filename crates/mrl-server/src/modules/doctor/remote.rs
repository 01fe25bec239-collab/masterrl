//! Environment Doctor requests over the authenticated agent connection.

use super::report::{self, MachineDoctorView};
use crate::db::{Db, DbError, Tx};
use crate::modules::nodes::commands::{CommandKind, CommandSender, NewCommand};
use crate::modules::nodes::lanes::{LaneItem, LaneKind, LaneSink, SinkError};
use crate::modules::nodes::{Gateway, NodesError};
use mrl_domain::ids::NodeId;
use mrl_proto::agent::v1::{agent_message::Body, command::Kind, Probe};
use mrl_proto::{DOCTOR_PROBE_PREFIX, ENVIRONMENT_PROBE_PREFIX};
use serde_json::Value;
use std::{sync::Arc, time::Duration};
use time::OffsetDateTime;
use uuid::Uuid;

/// Minutes are unnecessary for a Doctor probe, and the desktop request has a 30s timeout.
pub(super) const WAIT: Duration = Duration::from_secs(20);
const SOURCE: &str = "agent";

pub(crate) async fn connected(db: &Db, node: Uuid) -> Result<bool, sqlx::Error> {
    sqlx::query_scalar(
        "SELECT session_holder IS NOT NULL AND status IN ('ONLINE', 'DEGRADED', 'DRAINING')
         FROM compute_nodes WHERE id = $1",
    )
    .bind(node)
    .fetch_one(db.pool())
    .await
}

pub(super) async fn request(
    tx: &mut Tx,
    gateway: &Arc<Gateway>,
    node: Uuid,
) -> Result<Uuid, NodesError> {
    let id = Uuid::now_v7();
    sqlx::query(
        "INSERT INTO machine_doctor_requests (id, node_id, expires_at)
         VALUES ($1, $2, now() + make_interval(secs => $3))",
    )
    .bind(id)
    .bind(node)
    .bind(WAIT.as_secs_f64())
    .execute(&mut **tx)
    .await?;
    let probe = Kind::Probe(Probe {
        request_id: format!("{DOCTOR_PROBE_PREFIX}{id}"),
        ..Default::default()
    });
    CommandSender::new(gateway, &[CommandKind::Probe])
        .send_in(
            tx,
            NodeId::from_uuid(node),
            NewCommand::new(probe).deadline(WAIT),
        )
        .await?;
    Ok(id)
}

/// The report (or a missing reply body) for this request alone.
pub(super) async fn answer(
    db: &Db,
    node: Uuid,
    id: Uuid,
) -> Result<Option<Option<MachineDoctorView>>, sqlx::Error> {
    let row: Option<(Option<Value>, OffsetDateTime)> = sqlx::query_as(
        "SELECT report, finished_at FROM machine_doctor_requests
         WHERE id = $1 AND node_id = $2 AND finished_at IS NOT NULL",
    )
    .bind(id)
    .bind(node)
    .fetch_optional(db.pool())
    .await?;
    Ok(row.map(|(doc, at)| doc.and_then(|doc| report::view(node, SOURCE, at, &doc))))
}

pub(crate) async fn prune(db: &Db) -> Result<(), sqlx::Error> {
    sqlx::query(
        "DELETE FROM machine_doctor_requests WHERE expires_at < now() - interval '1 minute'",
    )
    .execute(db.pool())
    .await?;
    Ok(())
}

pub(crate) struct DoctorSink(pub Db);

impl DoctorSink {
    async fn take(&self, item: LaneItem) -> Result<(), DbError> {
        let Some(Body::ProbeResult(probe)) = item.message.body else {
            return Ok(());
        };
        if let Some(id) = probe
            .request_id
            .strip_prefix(ENVIRONMENT_PROBE_PREFIX)
            .and_then(|id| Uuid::parse_str(id).ok())
        {
            return super::environment::update(
                &self.0,
                item.node_id,
                id,
                probe.doctor_report_json.as_deref(),
            )
            .await;
        }
        let Some(id) = probe
            .request_id
            .strip_prefix(DOCTOR_PROBE_PREFIX)
            .and_then(|id| Uuid::parse_str(id).ok())
        else {
            return Ok(());
        };
        let parsed = probe
            .doctor_report_json
            .as_deref()
            .and_then(|json| serde_json::from_str::<Value>(json).ok())
            .as_ref()
            .and_then(report::from_agent_json);
        let json = parsed
            .as_ref()
            .map(serde_json::to_value)
            .transpose()
            .map_err(|e| sqlx::Error::Protocol(e.to_string()))?;
        let mut tx = self.0.begin().await?;
        let updated = sqlx::query(
            "UPDATE machine_doctor_requests SET finished_at = now(), report = $3
             WHERE id = $1 AND node_id = $2 AND finished_at IS NULL AND expires_at > now()",
        )
        .bind(id)
        .bind(item.node_id)
        .bind(json)
        .execute(&mut *tx)
        .await?;
        if let Some(parsed) = parsed.filter(|_| updated.rows_affected() == 1) {
            report::save(&mut tx, item.node_id, &parsed, SOURCE).await?;
        }
        tx.commit().await.map_err(DbError::from)
    }
}

#[async_trait::async_trait]
impl LaneSink for DoctorSink {
    fn name(&self) -> &'static str {
        "machines.doctor"
    }

    fn lanes(&self) -> &'static [LaneKind] {
        &[LaneKind::Control]
    }

    fn control_kinds(&self) -> &'static [&'static str] {
        &["doctor_probe_result"]
    }

    async fn deliver(&self, item: LaneItem) -> Result<(), SinkError> {
        self.take(item).await.map_err(|e| SinkError {
            sink: self.name(),
            detail: e.to_string(),
        })
    }
}
