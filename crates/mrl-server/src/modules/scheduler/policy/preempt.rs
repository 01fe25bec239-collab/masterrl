use super::{ComputeProvider, FairShare, LocalAgentPool, MemberLimits};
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
    policy: MemberLimits,
}
impl Preemption {
    /// Use the same emergency protocol as a desktop update.
    pub fn new(db: Db, checkpoints: Arc<dyn EmergencyCheckpoints>, deadline: Duration) -> Self {
        Self::configured(db, checkpoints, deadline, &Config::default())
    }
    fn configured(
        db: Db,
        checkpoints: Arc<dyn EmergencyCheckpoints>,
        deadline: Duration,
        cfg: &Config,
    ) -> Self {
        Self {
            policy: MemberLimits::new(db.clone(), cfg),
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
        let rows=sqlx::query_as::<_,(Uuid,Uuid)>("SELECT j.org_id,j.id FROM team_pauses p JOIN jobs j ON j.id=p.job_id WHERE j.state NOT IN ('PAUSING','QUEUED','ALLOCATING')").fetch_all(self.db.pool()).await?;
        for (org, id) in rows {
            let mut tx = self.db.begin().await?;
            let Some(j) = JobTransitions::lock(&mut tx, org, id).await? else {
                continue;
            };
            let Some((epoch,version,queued))=sqlx::query_as::<_,(i64,i64,Option<i64>)>(
                "SELECT epoch,pause_version,queued_version FROM team_pauses WHERE job_id=$1 FOR UPDATE")
                .bind(id).fetch_optional(&mut *tx).await? else{continue};
            if matches!(j.state.as_str(), "PAUSING" | "QUEUED" | "ALLOCATING")
                || (queued.is_some() && matches!(j.state.as_str(), "PREPARING" | "RETRY_WAIT"))
            {
                continue;
            }
            if j.state == "PAUSED"
                && j.epoch == epoch
                && j.state_version == version + 1
                && queued.is_none()
            {
                if pinned(&mut tx, &j).await?.is_none() {
                    continue;
                }
                let j = JobTransitions::apply(
                    &mut tx,
                    &j,
                    JobEvent::Resume,
                    Owner::Jobs,
                    JobChange::default(),
                )
                .await?;
                let queued = match JobTransitions::apply(
                    &mut tx,
                    &j,
                    JobEvent::Requeue,
                    Owner::Jobs,
                    JobChange::default(),
                )
                .await
                {
                    Ok(row) => row,
                    Err(e) if e.code() == "MRL-QUOTA-430" => continue,
                    Err(e) => return Err(e),
                };
                sqlx::query("UPDATE team_pauses SET queued_version=$2 WHERE job_id=$1")
                    .bind(id)
                    .bind(queued.state_version)
                    .execute(&mut *tx)
                    .await?;
                self.audit(&mut tx, org, id, "team.resume").await?;
            } else {
                sqlx::query("DELETE FROM team_pauses WHERE job_id=$1")
                    .bind(id)
                    .execute(&mut *tx)
                    .await?;
                self.audit(&mut tx, org, id, "team.pause_discarded").await?;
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
        self.enforce().await?;
        self.resume().await?;
        // A save can take minutes. Keep checking all running jobs during that wait.
        let enforce = async {
            loop {
                tokio::time::sleep(Duration::from_secs(1)).await;
                self.enforce().await?;
            }
        };
        tokio::select! {
            result=self.preempt()=>result,
            result=enforce=>result,
        }
    }
    async fn preempt(&self) -> Result<(), JobsError> {
        let candidates = sqlx::query_as::<_,(Uuid,Uuid,Uuid,i64,Uuid)>(
            "SELECT q.org_id,q.id,j.id,j.epoch,r.pool_id
             FROM team_queue q JOIN team_settings s ON s.org_id=q.org_id
             JOIN resource_reservations r ON r.org_id=q.org_id AND r.state='ACTIVE'
             JOIN jobs j ON j.id=r.job_id JOIN team_jobs t ON t.job_id=j.id
             LEFT JOIN team_limits l ON l.org_id=j.org_id AND l.user_id=t.member
             WHERE s.preemption AND q.high AND NOT coalesce(l.high,false) AND j.state='RUNNING' AND j.kind='TRAIN'
             AND q.member_position<=q.max_queued AND (q.pool_id IS NULL OR q.pool_id=r.pool_id)
             AND NOT r.node_id=ANY(s.personal) AND (cardinality(q.machines)=0 OR r.node_id=ANY(q.machines))
             AND q.state_reason->>'code'='MRL-QUOTA-210'
             AND NOT EXISTS(SELECT FROM team_pauses p WHERE p.waiting_for=q.id AND p.queued_version IS NULL)
             AND NOT EXISTS(SELECT FROM outbox_events e WHERE e.aggregate_kind='job' AND e.aggregate_id=j.id
                 AND e.aggregate_seq=j.state_version AND e.type='job.pause_refused' AND e.created_at>now()-interval '1 minute')
             ORDER BY q.recent,q.priority DESC,q.queued_at,j.started_at DESC LIMIT 64")
             .fetch_all(self.db.pool()).await?;
        let mut tried = std::collections::HashSet::new();
        for (org, waiting, id, epoch, pool) in candidates {
            if !tried.insert((waiting, id)) {
                continue;
            }
            let Some(need) = self.would_fit(org, waiting, pool, id).await? else {
                continue;
            };
            let mut check = self.db.begin().await?;
            if !Self::eligible(&mut check, org, waiting, id, need).await? {
                continue;
            }
            check.commit().await?;
            let Ok(EmergencyOutcome::Committed(ckpt)) = self
                .checkpoints
                .checkpoint(id, "team priority", self.deadline)
                .await
            else {
                continue;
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
            let Some(need) = self.would_fit(org, waiting, pool, id).await? else {
                continue;
            };
            if !Self::eligible(&mut tx, org, waiting, id, need).await? {
                continue;
            }
            let Some(step)=sqlx::query_scalar::<_,i64>(concat!(
                "SELECT c.global_step FROM checkpoints c WHERE c.id=$1 AND c.job_id=$2 AND c.attempt_epoch=$3 AND c.run_id=$4 AND c.org_id=$5 AND ",
                crate::modules::checkpoints::service::resumable!()," FOR SHARE OF c"))
                .bind(ckpt).bind(id).bind(epoch).bind(j.run_id).bind(org).fetch_optional(&mut *tx).await? else{continue};
            let pause=JobTransitions::apply(&mut tx,&j,JobEvent::RequestPause,Owner::Jobs,JobChange{reason:Some(serde_json::json!({"source":"team","message":"Saved your work for a higher priority job. It will resume automatically."})),failure:None}).await?;
            sqlx::query("INSERT INTO team_pauses(job_id,epoch,checkpoint_id,waiting_for,pause_version,min_step) VALUES($1,$2,$3,$4,$5,$6)").bind(id).bind(epoch).bind(ckpt).bind(waiting).bind(pause.state_version).bind(step).execute(&mut *tx).await?;
            self.audit(&mut tx, org, id, "team.preempt").await?;
            tx.commit().await?;
            break;
        }
        Ok(())
    }
    // Only ask for a checkpoint when freeing this particular allocation would help.
    async fn would_fit(
        &self,
        org: Uuid,
        waiting: Uuid,
        pool: Uuid,
        job: Uuid,
    ) -> Result<Option<u32>, JobsError> {
        use crate::seams::SeamError;
        let Some(info) = crate::modules::scheduler::pool_info(&self.db, pool)
            .await
            .map_err(SeamError::from)?
        else {
            return Ok(None);
        };
        if info.org_id != Some(org) || info.provider_kind != "agent" {
            return Ok(None);
        }
        let order = FairShare::order(&self.db, org, pool)
            .await
            .map_err(SeamError::from)?;
        let Some(w) = order.iter().find(|w| w.id == waiting) else {
            return Ok(None);
        };
        let mut nodes = LocalAgentPool::new(self.db.clone())
            .capacity(pool)
            .await
            .map_err(SeamError::from)?;
        if self
            .policy
            .fit(w, &info, &nodes)
            .await
            .map_err(SeamError::from)?
            .is_some()
        {
            return Ok(None);
        }
        let allocations=sqlx::query_as::<_,(Uuid,i64,i64,Vec<Uuid>)>(
            "SELECT r.node_id,r.cpu_millis,r.mem_bytes,array_agg(d.gpu_device_id)
             FROM resource_reservations r JOIN reservation_devices d ON d.reservation_id=r.id AND d.active
             WHERE r.job_id=$1 AND r.pool_id=$2 AND r.state='ACTIVE' GROUP BY r.id")
             .bind(job).bind(pool).fetch_all(self.db.pool()).await?;
        for (id, cpu, mem, devices) in allocations {
            let Some(n) = nodes.iter_mut().find(|n| n.node_id == id) else {
                continue;
            };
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
        }
        Ok(self
            .policy
            .fit(w, &info, &nodes)
            .await
            .map_err(SeamError::from)?
            .map(|devices| devices.len() as u32))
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
            AND NOT EXISTS(SELECT FROM team_pauses WHERE waiting_for=q.id AND queued_version IS NULL)
            AND EXISTS(SELECT FROM role_bindings b WHERE b.principal_id=q.member AND b.org_id=q.org_id AND b.scope_kind='org' AND b.role IN ('owner','maintainer','researcher'))
            AND NOT EXISTS(SELECT FROM team_limits l JOIN team_jobs t ON t.member=l.user_id WHERE t.job_id=$3 AND l.org_id=q.org_id AND l.high))")
            .bind(org).bind(waiting).bind(id).bind(i64::from(gpus)).fetch_one(&mut **tx).await?)
    }
}
async fn pinned(tx: &mut Tx, j: &crate::modules::jobs::JobRow) -> Result<Option<Uuid>, JobsError> {
    Ok(sqlx::query_scalar(concat!(
        "SELECT c.id FROM checkpoints c JOIN team_pauses p ON p.job_id=c.job_id AND p.epoch=c.attempt_epoch
         WHERE p.job_id=$1 AND c.run_id=$2 AND c.org_id=$3 AND (c.id=p.checkpoint_id OR c.global_step>p.min_step) AND ",
        crate::modules::checkpoints::service::resumable!(),
        " ORDER BY (c.id=p.checkpoint_id) DESC,c.global_step DESC,c.id DESC LIMIT 1 FOR SHARE OF c"))
        .bind(j.id).bind(j.run_id).bind(j.org_id).fetch_optional(&mut **tx).await?)
}

// Recheck inside launch. A disappearing save rolls back the placement, never a fresh start.
pub(crate) async fn resume_checkpoint(
    tx: &mut Tx,
    j: &crate::modules::jobs::JobRow,
    default: Option<Uuid>,
) -> Result<Option<Uuid>, JobsError> {
    if !required(tx, j.id).await? {
        return Ok(default);
    }
    let save = pinned(tx, j)
        .await?
        .ok_or_else(|| JobsError::changed("team resume checkpoint"))?;
    // A manual Resume can beat maintenance. Preserve the same requirement through
    // every unstarted attempt even when a retry increments the job epoch.
    sqlx::query(
        "UPDATE team_pauses SET queued_version=$2 WHERE job_id=$1 AND queued_version IS NULL",
    )
    .bind(j.id)
    .bind(j.state_version)
    .execute(&mut **tx)
    .await?;
    Ok(Some(save))
}

async fn required(tx: &mut Tx, id: Uuid) -> Result<bool, JobsError> {
    Ok(sqlx::query_scalar(
        "SELECT EXISTS(SELECT FROM team_pauses p WHERE p.job_id=$1 AND p.pause_version>=0 AND
           (p.queued_version IS NOT NULL OR EXISTS(SELECT FROM outbox_events e WHERE e.aggregate_kind='job'
             AND e.aggregate_id=p.job_id AND e.aggregate_seq=p.pause_version+1 AND e.payload->>'to'='PAUSED')))")
        .bind(id).fetch_one(&mut **tx).await?)
}

pub(super) async fn ready(db: &Db, j: &crate::modules::jobs::JobRow) -> Result<bool, JobsError> {
    let mut tx = db.begin().await?;
    Ok(!required(&mut tx, j.id).await? || pinned(&mut tx, j).await?.is_some())
}

pub(crate) async fn started(tx: &mut Tx, job: Uuid) -> Result<(), JobsError> {
    sqlx::query("DELETE FROM team_pauses WHERE job_id=$1 AND queued_version IS NOT NULL")
        .bind(job)
        .execute(&mut **tx)
        .await?;
    Ok(())
}

pub(crate) fn maintenance(db: Db, cfg: &Config) -> Task {
    let service = Preemption::configured(
        db.clone(),
        Arc::new(ServiceCheckpoints::new(db.clone(), cfg)),
        Duration::from_secs(cfg.checkpoints.emergency_deadline_seconds),
        cfg,
    );
    Task::new(
        "team.scheduler",
        crate::config::Role::Background,
        move |cancel| async move {
            LeaderElection::new(db,"team.scheduler",Duration::from_secs(15)).run(cancel,|lead|{
            let service=&service;
            async move{
                loop {
                    tokio::select!{
                        ()=lead.cancelled()=>return Ok(()),
                        result=service.tick()=>if let Err(e)=result {tracing::warn!(error=%e,"Team scheduling pass failed")}
                    }
                    tokio::select!{
                        ()=lead.cancelled()=>return Ok(()),
                        ()=tokio::time::sleep(Duration::from_secs(1))=>{}
                    }
                }
            }
        }).await;
            Ok(())
        },
    )
}
