use super::{
    ComputeProvider, Demand, FairShare, Fit, LocalAgentPool, PlacementHints, PlacementStrategy,
};
use crate::{
    app::Task,
    db::{Db, LeaderElection, Tx},
    modules::{
        audit,
        checkpoints::service::EmergencyOutcome,
        desktop::update::{EmergencyCheckpoints, ServiceCheckpoints},
        jobs::{JobChange, JobTransitions, JobsError},
    },
    seams::{AuditOutcome, AuditSink},
    Config,
};
use mrl_domain::{
    ids::{JobId, OrgId},
    state::{JobEvent, Owner},
};
use std::{sync::Arc, time::Duration};
use uuid::Uuid;

/// Team runtime enforcement and checkpoint-first yielding. The database holds every resume intent.
pub struct Preemption {
    db: Db,
    checkpoints: Arc<dyn EmergencyCheckpoints>,
    deadline: Duration,
}
impl Preemption {
    /// Use the same emergency protocol as a desktop update.
    pub fn new(db: Db, checkpoints: Arc<dyn EmergencyCheckpoints>, deadline: Duration) -> Self {
        Self {
            db,
            checkpoints,
            deadline,
        }
    }
    async fn audit(
        &self,
        tx: &mut Tx,
        org: Uuid,
        job: Uuid,
        action: &str,
    ) -> Result<(), JobsError> {
        audit::PgAuditSink::new(self.db.clone())
            .record_in(
                tx,
                audit::event(
                    time::OffsetDateTime::now_utc(),
                    "scheduler",
                    Some(&OrgId::from_uuid(org).to_string()),
                    action,
                    &JobId::from_uuid(job).to_string(),
                    AuditOutcome::Success,
                    "team.scheduler",
                ),
            )
            .await?;
        Ok(())
    }
    async fn resume(&self) -> Result<(), JobsError> {
        let rows=sqlx::query_as::<_,(Uuid,Uuid,i64,Uuid)>("SELECT j.org_id,j.id,p.epoch,p.checkpoint_id FROM team_pauses p JOIN jobs j ON j.id=p.job_id
          WHERE j.state<>'PAUSING'").fetch_all(self.db.pool()).await?;
        for (org, id, epoch, checkpoint) in rows {
            let mut tx = self.db.begin().await?;
            let Some(j) = JobTransitions::lock(&mut tx, org, id).await? else {
                continue;
            };
            if j.state == "PAUSING" {
                continue;
            }
            if sqlx::query("DELETE FROM team_pauses WHERE job_id=$1 AND epoch=$2")
                .bind(id)
                .bind(epoch)
                .execute(&mut *tx)
                .await?
                .rows_affected()
                == 0
            {
                continue;
            }
            if j.state == "PAUSED" && j.epoch == epoch {
                if !sqlx::query_scalar::<_,bool>("SELECT EXISTS(SELECT FROM checkpoints c JOIN runs r ON r.id=c.run_id WHERE c.id=$1 AND c.job_id=$2 AND c.state='COMMITTED' AND r.latest_committed_checkpoint_id IS NOT NULL)")
                    .bind(checkpoint).bind(id).fetch_one(&mut *tx).await?{continue}
                let j = JobTransitions::apply(
                    &mut tx,
                    &j,
                    JobEvent::Resume,
                    Owner::Jobs,
                    JobChange::default(),
                )
                .await?;
                JobTransitions::apply(
                    &mut tx,
                    &j,
                    JobEvent::Requeue,
                    Owner::Jobs,
                    JobChange::default(),
                )
                .await?;
                self.audit(&mut tx, org, id, "team.resume").await?;
            }
            tx.commit().await?;
        }
        Ok(())
    }
    async fn enforce(&self) -> Result<(), JobsError> {
        let rows = sqlx::query_as::<_, (Uuid, Uuid, i64)>(
            "SELECT org_id,id,epoch FROM team_runtime WHERE seconds>=max_seconds",
        )
        .fetch_all(self.db.pool())
        .await?;
        for (o, id, epoch) in rows {
            let mut tx = self.db.begin().await?;
            let Some(j) = JobTransitions::lock(&mut tx, o, id).await? else {
                continue;
            };
            if j.state == "RUNNING" && j.epoch == epoch {
                sqlx::query("SELECT org_id FROM team_settings WHERE org_id=$1 FOR UPDATE")
                    .bind(o)
                    .execute(&mut *tx)
                    .await?;
                if !sqlx::query_scalar::<_, bool>(
                    "SELECT EXISTS(SELECT FROM team_runtime WHERE id=$1 AND seconds>=max_seconds)",
                )
                .bind(id)
                .fetch_one(&mut *tx)
                .await?
                {
                    continue;
                }
                JobTransitions::request_cancel(&mut tx, &j, "team runtime limit").await?;
                self.audit(&mut tx, o, id, "team.runtime_limit").await?;
                tx.commit().await?;
            }
        }
        Ok(())
    }
    /// One pass. A refusal, timeout or stale epoch leaves the running job alone.
    pub async fn tick(&self) -> Result<(), JobsError> {
        self.resume().await?;
        self.enforce().await?;
        let candidates = sqlx::query_as::<_,(Uuid,Uuid,Uuid,i64,Uuid,Uuid,serde_json::Value)>(
            "SELECT q.org_id,q.id,j.id,j.epoch,r.node_id,r.pool_id,q.resource_request
             FROM team_queue q JOIN team_settings s ON s.org_id=q.org_id
             JOIN resource_reservations r ON r.org_id=q.org_id AND r.state='ACTIVE'
             JOIN jobs j ON j.id=r.job_id JOIN team_jobs t ON t.job_id=j.id
             LEFT JOIN team_limits l ON l.org_id=j.org_id AND l.user_id=t.member
             WHERE s.preemption AND q.high AND NOT coalesce(l.high,false) AND j.state='RUNNING' AND j.kind='TRAIN'
             AND q.member_position<=q.max_queued AND (q.pool_id IS NULL OR q.pool_id=r.pool_id)
             AND NOT r.node_id=ANY(s.personal) AND (cardinality(q.machines)=0 OR r.node_id=ANY(q.machines))
             AND q.state_reason->>'code'='MRL-QUOTA-210'
             AND NOT EXISTS(SELECT FROM team_pauses p WHERE p.waiting_for=q.id)
             ORDER BY q.recent,q.priority DESC,q.queued_at,j.started_at DESC LIMIT 64")
             .fetch_all(self.db.pool()).await?;
        for (org, waiting, id, epoch, node, pool, req) in candidates {
            let Some(d) = Demand::from_request(&req) else {
                continue;
            };
            if d.gpus() == 0 || !self.would_fit(&d, pool, node, id).await? {
                continue;
            }
            let mut check = self.db.begin().await?;
            if !Self::eligible(&mut check, org, waiting, id, d.gpus()).await? {
                continue;
            }
            check.commit().await?;
            let Ok(EmergencyOutcome::Committed(ckpt)) = self
                .checkpoints
                .checkpoint(id, "team priority", self.deadline)
                .await
            else {
                break;
            };
            let mut tx = self.db.begin().await?;
            let Some(j) = JobTransitions::lock(&mut tx, org, id).await? else {
                continue;
            };
            if j.state != "RUNNING" || j.epoch != epoch {
                continue;
            }
            if sqlx::query(
                "SELECT id FROM jobs WHERE id=$1 AND org_id=$2 AND state='QUEUED' FOR UPDATE",
            )
            .bind(waiting)
            .bind(org)
            .fetch_optional(&mut *tx)
            .await?
            .is_none()
            {
                continue;
            }
            sqlx::query("SELECT org_id FROM team_settings WHERE org_id=$1 FOR UPDATE")
                .bind(org)
                .execute(&mut *tx)
                .await?;
            if !Self::eligible(&mut tx, org, waiting, id, d.gpus()).await? {
                continue;
            }
            if sqlx::query("SELECT id FROM checkpoints WHERE id=$1 AND job_id=$2 AND attempt_epoch=$3 AND state='COMMITTED' FOR SHARE").bind(ckpt).bind(id).bind(epoch).fetch_optional(&mut *tx).await?.is_none(){continue}
            JobTransitions::apply(&mut tx,&j,JobEvent::RequestPause,Owner::Jobs,JobChange{reason:Some(serde_json::json!({"source":"team","message":"Saved your work for a higher priority job. It will resume automatically."})),failure:None}).await?;
            sqlx::query("INSERT INTO team_pauses(job_id,epoch,checkpoint_id,waiting_for) VALUES($1,$2,$3,$4)").bind(id).bind(epoch).bind(ckpt).bind(waiting).execute(&mut *tx).await?;
            self.audit(&mut tx, org, id, "team.preempt").await?;
            tx.commit().await?;
            break;
        }
        Ok(())
    }
    // Only ask for a checkpoint when freeing this particular allocation would help.
    async fn would_fit(
        &self,
        demand: &Demand,
        pool: Uuid,
        node: Uuid,
        job: Uuid,
    ) -> Result<bool, JobsError> {
        let capacity = LocalAgentPool::new(self.db.clone())
            .capacity(pool)
            .await
            .map_err(crate::seams::SeamError::from)?;
        let fits = |nodes: &[_]| {
            matches!(
                FairShare.place(demand, nodes, &PlacementHints::default()),
                Fit::Placed(_)
            )
        };
        if fits(&capacity) {
            return Ok(false);
        }
        let Some(mut n) = capacity.into_iter().find(|n| n.node_id == node) else {
            return Ok(false);
        };
        let Some((cpu, mem, devices)) = sqlx::query_as::<_,(i64, i64, Vec<Uuid>)>(
            "SELECT r.cpu_millis,r.mem_bytes,array_agg(d.gpu_device_id)
             FROM resource_reservations r JOIN reservation_devices d ON d.reservation_id=r.id AND d.active
             WHERE r.job_id=$1 AND r.node_id=$2 AND r.state='ACTIVE' GROUP BY r.id")
            .bind(job).bind(node).fetch_optional(self.db.pool()).await? else {return Ok(false)};
        n.cpu_millis_free = n
            .cpu_millis_free
            .saturating_add(cpu as u64)
            .min(n.cpu_millis_total);
        n.mem_bytes_free = n
            .mem_bytes_free
            .saturating_add(mem as u64)
            .min(n.mem_bytes_total);
        for gpu in &mut n.gpus {
            if devices.contains(&gpu.id) {
                gpu.free = true;
            }
        }
        Ok(fits(&[n]))
    }
    async fn eligible(
        tx: &mut Tx,
        org: Uuid,
        waiting: Uuid,
        id: Uuid,
        gpus: u32,
    ) -> Result<bool, JobsError> {
        Ok(sqlx::query_scalar("SELECT EXISTS(SELECT FROM team_queue q JOIN team_settings s ON s.org_id=q.org_id
            JOIN jobs w ON w.id=q.id JOIN resource_reservations r ON r.org_id=q.org_id AND r.job_id=$3 AND r.state='ACTIVE'
            WHERE q.org_id=$1 AND q.id=$2 AND q.high AND s.preemption AND q.active+$4::bigint<=q.max_gpus
            AND q.state_reason->>'code'='MRL-QUOTA-210' AND q.member_position<=q.max_queued
            AND (w.max_runtime_seconds IS NULL OR w.max_runtime_seconds<=q.max_seconds)
            AND NOT r.node_id=ANY(s.personal) AND (cardinality(q.machines)=0 OR r.node_id=ANY(q.machines))
            AND NOT EXISTS(SELECT FROM team_pauses WHERE waiting_for=q.id)
            AND EXISTS(SELECT FROM role_bindings b WHERE b.principal_id=q.member AND b.org_id=q.org_id AND b.scope_kind='org' AND b.role IN ('owner','maintainer','researcher'))
            AND NOT EXISTS(SELECT FROM team_limits l JOIN team_jobs t ON t.member=l.user_id WHERE t.job_id=$3 AND l.org_id=q.org_id AND l.high))")
            .bind(org).bind(waiting).bind(id).bind(i64::from(gpus)).fetch_one(&mut **tx).await?)
    }
}
pub(crate) fn maintenance(db: Db, cfg: &Config) -> Task {
    let service = Preemption::new(
        db.clone(),
        Arc::new(ServiceCheckpoints::new(db.clone(), cfg)),
        Duration::from_secs(cfg.checkpoints.emergency_deadline_seconds),
    );
    Task::new(
        "team.scheduler",
        crate::config::Role::Background,
        move |cancel| async move {
            LeaderElection::new(db,"team.scheduler",Duration::from_secs(15)).run(cancel,|lead|{
            let service=&service;
            async move{loop{
                tokio::select!{()=lead.cancelled()=>return Ok(()),result=service.tick()=>if let Err(e)=result{tracing::warn!(error=%e,"Team scheduling pass failed")}}
                tokio::select!{()=lead.cancelled()=>return Ok(()),()=tokio::time::sleep(Duration::from_secs(3))=>{}}
            }}
        }).await;
            Ok(())
        },
    )
}
