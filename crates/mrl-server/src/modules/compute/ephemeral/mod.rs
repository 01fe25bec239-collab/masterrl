//! A temporary, single-attempt pool. P18 still owns enrollment, mTLS and revocation.
use crate::db::{Db, Tx};
use crate::modules::{
    compute::{ComputeProvider, LocalAgentPool, NodeCapacity},
    jobs::{scope, AttemptRow},
    nodes::store::{self, Lifecycle},
    scheduler::{
        reservations::{NewReservation, ReservationRow},
        SchedError,
    },
};
use crate::seams::{AuditEvent, AuditOutcome, AuditSink};
use mrl_domain::{
    ids::{AttemptId, ProjectId},
    resources::ReservationOwner,
};
use serde_json::json;
use time::OffsetDateTime;
use uuid::Uuid;

/// Provider for a machine provisioned specifically for a pending job attempt.
pub struct EphemeralPool(Db);

impl EphemeralPool {
    /// Use the same database and resource accounting as the other agent pools.
    pub fn new(db: Db) -> Self {
        Self(db)
    }

    /// Issue a one-use P18 join secret to the trusted provisioner. Deliver it only after
    /// commit. The pin comes from the server's CA, never from a submitted job.
    pub async fn issue_in(
        tx: &mut Tx,
        audit: &dyn AuditSink,
        pool: Uuid,
        attempt: &AttemptRow,
        ca_pin: &str,
    ) -> Result<Option<String>, SchedError> {
        if ca_pin.len() != 64 || !ca_pin.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Err(SchedError::internal(
                "The server CA fingerprint is invalid.",
            ));
        }
        let project:Option<Uuid>=sqlx::query_scalar(
 "SELECT j.project_id FROM jobs j JOIN job_attempts a ON a.job_id=j.id AND a.org_id=j.org_id
    JOIN compute_pools p ON j.pool_id=p.id AND p.org_id=j.org_id
  WHERE p.id=$1 AND p.provider_kind='ephemeral' AND j.org_id=$2 AND j.id=$3 AND a.id=$4
    AND j.current_attempt_id=a.id AND j.epoch=a.epoch AND a.epoch=$5
    AND j.state='PREPARING' AND a.state='PENDING' FOR UPDATE OF a,j")
 .bind(pool).bind(attempt.org_id).bind(attempt.job_id).bind(attempt.id).bind(attempt.epoch).fetch_optional(&mut **tx).await?;
        let Some(project) = project else {
            return Ok(None);
        };
        let secret = format!(
            "mrlj_{}{}_{ca_pin}",
            Uuid::new_v4().simple(),
            Uuid::new_v4().simple()
        );
        let now = OffsetDateTime::now_utc();
        let token = store::create_token_in(
            tx,
            pool,
            &secret,
            &json!({}),
            Lifecycle::Ephemeral,
            now + time::Duration::minutes(15),
            None,
            "system:provisioner",
        )
        .await?;
        sqlx::query("INSERT INTO ephemeral_bindings(token_id,attempt_id) VALUES ($1,$2)")
            .bind(token)
            .bind(attempt.id)
            .execute(&mut **tx)
            .await?;
        audit
            .record_in(
                tx,
                AuditEvent {
                    at: now,
                    actor: "system:provisioner".into(),
                    org: scope::org_text(attempt.org_id),
                    project: Some(ProjectId::from_uuid(project).to_string()),
                    action: "compute.ephemeral_enroll".into(),
                    target: AttemptId::from_uuid(attempt.id).to_string(),
                    outcome: AuditOutcome::Success,
                    trace_id: Uuid::new_v4().simple().to_string(),
                },
            )
            .await?;
        Ok(Some(secret))
    }
}

#[async_trait::async_trait]
impl ComputeProvider for EphemeralPool {
    fn kind(&self) -> &'static str {
        "ephemeral"
    }
    async fn capacity(&self, pool: Uuid) -> Result<Vec<NodeCapacity>, SchedError> {
        let ids: Vec<Uuid> =
            sqlx::query_scalar("SELECT node_id FROM live_ephemeral_nodes WHERE pool_id=$1")
                .bind(pool)
                .fetch_all(self.0.pool())
                .await?;
        if ids.is_empty() {
            return Err(SchedError::Refused {
                code: crate::modules::scheduler::codes::NEVER_FITS,
                detail: crate::modules::gang::Refusal::Provisioner.to_string(),
            });
        }
        let mut nodes = LocalAgentPool::new(self.0.clone()).capacity(pool).await?;
        nodes.retain(|n| ids.contains(&n.node_id));
        Ok(nodes)
    }
    async fn place(
        &self,
        tx: &mut Tx,
        new: &NewReservation,
    ) -> Result<Option<ReservationRow>, SchedError> {
        let ReservationOwner::Job(job) = new.owner else {
            return Ok(None);
        };
        let bound:Option<Uuid>=sqlx::query_scalar(
 "SELECT attempt_id FROM live_ephemeral_nodes WHERE node_id=$1 AND pool_id=$2 AND job_id=$3 AND org_id=$4 AND epoch=$5 FOR UPDATE")
 .bind(new.node_id).bind(new.pool_id).bind(job.as_uuid()).bind(new.org_id).bind(new.epoch).fetch_optional(&mut **tx).await?;
        if bound.is_none() {
            return Ok(None);
        }
        LocalAgentPool::new(self.0.clone()).place(tx, new).await
    }
    async fn release(
        &self,
        tx: &mut Tx,
        held: &ReservationRow,
        why: &str,
    ) -> Result<ReservationRow, SchedError> {
        LocalAgentPool::new(self.0.clone())
            .release(tx, held, why)
            .await
    }
}
