//! Keep all holds, rank order and barrier commands in PostgreSQL across leader changes.
use super::{devices, requested, Member, Plan};
use crate::db::{Db, Tx};
use crate::modules::compute::{ComputeProvider, GpuSlot};
use crate::modules::engines::store::{enabled_classes, machine_from_row};
use crate::modules::jobs::{AttemptRow, JobRow, JobTransitions};
use crate::modules::nodes::commands::{CommandSender, NewCommand};
use crate::modules::scheduler::{
    launch::{attempt_ref, role_gpus},
    pipeline::{Demand, LaunchContributor, LaunchError, LaunchPlan, Placement, PoolInfo},
    reservations::{self, NewReservation},
    SchedError,
};
use crate::seams::{AuditEvent, AuditOutcome, AuditSink};
use mrl_domain::capability::manifest::{EngineManifest, HardwareClass};
use mrl_domain::failure::FailureClass;
use mrl_domain::ids::{AttemptId, JobId, NodeId, ProjectId};
use mrl_domain::resources::ReservationOwner;
use mrl_proto::agent::v1::{command::Kind, AttemptPhase, AttemptStatus, StartAttempt};
use mrl_proto::worker::v1::ExitKind;
use sqlx::{types::Json, Row};
use uuid::Uuid;

impl Plan {
    /// Consume the placement transaction after P21 has locked the job and pinned
    /// its resume point. A lost race rolls back the new attempt and every hold.
    /// The caller finishes policy assignment and the placement audit before commit.
    pub async fn reserve(
        &self,
        mut tx: Tx,
        provider: &dyn ComputeProvider,
        pool: &PoolInfo,
        attempt: &AttemptRow,
    ) -> Result<Option<Tx>, SchedError> {
        let Some(job) = JobTransitions::lock(&mut tx, attempt.org_id, attempt.job_id).await? else {
            return Ok(None);
        };
        if job.current_attempt_id != Some(attempt.id)
            || job.epoch != attempt.epoch
            || job.state != "PREPARING"
            || attempt.state != "PENDING"
            || job.pool_id != Some(pool.id)
            || pool.provider_kind != provider.kind()
            || pool.org_id.is_some_and(|o| o != job.org_id)
            || job.kind != "TRAIN"
            || Demand::from_request(&job.resource_request).as_ref() != Some(&self.demand)
        {
            return Ok(None);
        }
        // A claimed launch can still reach the store after a disconnect. Keep
        // the endpoint reserved until even quarantined holds have been settled.
        let address = self.members[0].address.to_string();
        sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1, $2))")
            .bind(&address)
            .bind(i64::from(self.port))
            .execute(&mut *tx)
            .await?;
        let taken: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT FROM trainer_gangs g
              JOIN resource_reservations r USING(attempt_id)
              WHERE g.members #>> '{0,address}'=$1 AND g.master_port=$2
              AND r.state IN ('HELD','ACTIVE','RELEASING','QUARANTINED'))",
        )
        .bind(address)
        .bind(i32::from(self.port))
        .fetch_one(&mut *tx)
        .await?;
        if taken {
            return Ok(None);
        }
        let mut ordered: Vec<_> = self.placements.iter().enumerate().collect();
        ordered.sort_by_key(|(_, p)| p.node_id);
        let seconds = if self.wifi { 1800 } else { 900 };
        for (rank, p) in ordered {
            let new = NewReservation {
                id: Uuid::now_v7(),
                org_id: job.org_id,
                owner: ReservationOwner::Job(JobId::from_uuid(job.id)),
                pool_id: pool.id,
                node_id: p.node_id,
                gpus: p.gpu_ids(),
                roles: role_gpus(p),
                cpu_millis: p.cpu_millis,
                mem_bytes: p.mem_bytes,
                epoch: attempt.epoch,
                lease: pool.lease_ttl,
            };
            let hold = match provider.place(&mut tx, &new).await {
                Ok(Some(hold)) => hold,
                Ok(None) => return Ok(None),
                Err(e) if e.is_unique_violation("one_holder_per_gpu") => return Ok(None),
                Err(e) => return Err(e),
            };
            reservations::activate(&mut tx, &hold, attempt.id, attempt.epoch).await?;
            sqlx::query("INSERT INTO attempt_placements(attempt_id,node_id,org_id,node_rank,rank_lo,rank_hi,role)
                VALUES ($1,$2,$3,$4,$4,$4,'trainer')")
                .bind(attempt.id).bind(p.node_id).bind(job.org_id).bind(rank as i32).execute(&mut *tx).await?;
        }
        let Some(precision) = fit_locked(&mut tx, attempt, &job, false).await? else {
            return Ok(None);
        };
        sqlx::query(
            "INSERT INTO trainer_gangs(attempt_id,members,master_port,wifi,deadline,effective_precision,ray_token)
            VALUES ($1,$2,$3,$4,now()+make_interval(secs=>$5),$6,
                CASE WHEN EXISTS (SELECT FROM runs r JOIN engine_versions v ON v.id=r.engine_version_id
                  JOIN training_engines e ON e.id=v.engine_id
                  WHERE r.id=$7 AND r.org_id=$8 AND e.name='verl' AND e.origin='first_party')
                THEN replace(gen_random_uuid()::text || gen_random_uuid()::text,'-','') END)",
        )
        .bind(attempt.id)
        .bind(Json(&self.members))
        .bind(i32::from(self.port))
        .bind(self.wifi)
        .bind(seconds as f64)
        .bind(precision)
        .bind(job.run_id)
        .bind(job.org_id)
        .execute(&mut *tx)
        .await?;
        Ok(Some(tx))
    }
}

// Validate exactly the held devices, not another GPU on the same host. The
// gateway renews individual LaunchAttempt grants even before RUNNING.
async fn fit_locked(
    tx: &mut Tx,
    a: &AttemptRow,
    job: &JobRow,
    prepared: bool,
) -> Result<Option<String>, SchedError> {
    let Some(demand) = Demand::from_request(&job.resource_request) else {
        return Ok(None);
    };
    let [role] = demand.roles.as_slice() else {
        return Ok(None);
    };
    let gpu = role.gpu_count == 1;
    let (precision, minimum, manifest) = if gpu {
        let Some(run) = job.run_id else {
            return Ok(None);
        };
        let Some(pin) = devices::Measurement::load(tx, run).await? else {
            return Ok(None);
        };
        let Some((Json(manifest),probes)) = sqlx::query_as::<_,(Json<EngineManifest>,serde_json::Value)>(
            "SELECT ev.manifest,ev.probe_results FROM engine_versions ev JOIN training_engines te ON te.id=ev.engine_id
             WHERE ev.id=$1 AND te.listed AND ev.status IN ('PROBING','ENABLED') FOR SHARE OF ev,te")
            .bind(pin.engine).fetch_optional(&mut **tx).await? else{return Ok(None)};
        if !enabled_classes(&probes).contains(&HardwareClass::Nvidia) {
            return Ok(None);
        }
        (pin.precision, pin.minimum, Some(manifest))
    } else {
        let explicit: Option<String> = sqlx::query_scalar(
            "SELECT resolved #>> '{common,precision}' FROM run_configs WHERE run_id=$1",
        )
        .bind(job.run_id)
        .fetch_optional(&mut **tx)
        .await?
        .flatten();
        let Ok(precision) = devices::cpu_precision(explicit.as_deref().unwrap_or("auto")) else {
            return Ok(None);
        };
        (precision.into(), 0, None)
    };
    let rows: Vec<(Uuid,Option<serde_json::Value>)>=sqlx::query_as(
        "SELECT r.node_id,n.inventory FROM resource_reservations r JOIN compute_nodes n
         ON n.id=r.node_id AND n.pool_id=r.pool_id
         WHERE r.attempt_id=$1 AND r.epoch=$2 AND r.state='ACTIVE'
          AND n.status='ONLINE' AND (n.quarantined_until IS NULL OR n.quarantined_until<clock_timestamp())
         ORDER BY n.id FOR UPDATE OF n,r")
        .bind(a.id).bind(a.epoch).fetch_all(&mut **tx).await?;
    if rows.len() != role.node_ids.len() {
        return Ok(None);
    }
    let mut held = Vec::new();
    for (node, inv) in rows {
        if !role.node_ids.contains(&node)
            || super::plan::inventory(&inv.unwrap_or_default(), gpu).is_err()
        {
            return Ok(None);
        }
        if let Some(manifest) = &manifest {
            // Only the locked GPU can satisfy the pinned runtime. Another
            // compatible GPU on the same machine must not mask a downgrade.
            let chosen=sqlx::query(
                "SELECT n.id,n.inventory,d.index_on_node,d.model,d.arch,
                 jsonb_build_array(jsonb_build_object('id',d.id,'vendor',d.vendor,
                    'memory',d.vram_total_bytes,'index',d.index_on_node)) AS devices
                 FROM gpu_devices d JOIN compute_nodes n ON n.id=d.node_id JOIN reservation_devices h
                 ON h.gpu_device_id=d.id AND h.active JOIN resource_reservations r ON r.id=h.reservation_id
                 WHERE r.attempt_id=$1 AND r.node_id=$2 AND d.node_id=r.node_id
                 AND d.index_on_node=(r.placement #>> '{trainer,0}')::integer AND d.vendor='nvidia'
                 AND d.health='OK' AND d.present AND d.mig_profile IS NULL AND d.parent_device_id IS NULL
                 FOR UPDATE OF d,h")
                .bind(a.id).bind(node).fetch_optional(&mut **tx).await?;
            let Some(row) = chosen else { return Ok(None) };
            let machine = machine_from_row(&row)?;
            let [gpu] = machine.devices.as_slice() else {
                return Ok(None);
            };
            let arch: String = row.try_get("arch")?;
            if role.platform.is_some_and(|p| machine.platform != Some(p))
                || !machine.supports(manifest, HardwareClass::Nvidia)
                || gpu
                    .compute_capability
                    .as_ref()
                    .is_none_or(|cc| format!("sm_{}", cc.replace('.', "")) != arch)
            {
                return Ok(None);
            }
            held.push((
                node,
                GpuSlot {
                    id: gpu.id.as_uuid(),
                    index: row.try_get::<i32, _>("index_on_node")? as u32,
                    model: row.try_get("model")?,
                    vendor: "nvidia".into(),
                    arch,
                    vram_bytes: gpu.memory,
                    nvlink_peers: vec![],
                    free: false,
                },
            ));
        }
        if prepared {
            let granted:Option<bool>=sqlx::query_scalar(
                "SELECT c.updated_at + p.attempt_lease_ttl > clock_timestamp()
                 FROM agent_commands c JOIN resource_reservations r ON r.attempt_id=c.attempt_id AND r.node_id=c.node_id
                 JOIN compute_pools p ON p.id=r.pool_id
                 WHERE c.attempt_id=$1 AND c.epoch=$2 AND c.node_id=$3 AND c.kind='LaunchAttempt'
                   AND c.state='COMPLETED' AND c.sent_at IS NOT NULL AND c.result->>'accepted'='true'
                 ORDER BY c.seq DESC LIMIT 1 FOR UPDATE OF c")
                .bind(a.id).bind(a.epoch).bind(node).fetch_optional(&mut **tx).await?;
            if granted != Some(true) {
                return Ok(None);
            }
        }
    }
    Ok(devices::select(
        held.iter().map(|(node, gpu)| (*node, gpu)),
        role,
        &precision,
        minimum,
    )
    .ok()
    .map(|_| precision))
}

/// Choose the distributed worker only for attempts with an authoritative placement.
pub struct Launch(pub Db);

#[async_trait::async_trait]
impl LaunchContributor for Launch {
    fn name(&self) -> &'static str {
        "distributed_sft"
    }
    async fn contribute(
        &self,
        job: &JobRow,
        a: &AttemptRow,
        p: &Placement,
        plan: &mut LaunchPlan,
    ) -> Result<(), LaunchError> {
        if !requested(&job.resource_request) {
            return Ok(());
        }
        let missing = || {
            LaunchError::Fail(
                FailureClass::UserConfig,
                "The training group has no matching distributed placement.".into(),
            )
        };
        #[derive(sqlx::FromRow)]
        struct Group {
            members: Json<Vec<Member>>,
            master_port: i32,
            wifi: bool,
            deadline: i64,
            effective_precision: String,
            ray_token: Option<String>,
        }
        let Group {
            members: Json(members),
            master_port: port,
            wifi,
            deadline,
            effective_precision: precision,
            ray_token,
        } = sqlx::query_as(
            "SELECT g.members,g.master_port,g.wifi,(extract(epoch from g.deadline)*1000)::bigint AS deadline,
             g.effective_precision,g.ray_token FROM trainer_gangs g JOIN job_attempts a ON a.id=g.attempt_id
             JOIN jobs j ON j.current_attempt_id=a.id AND a.job_id=j.id AND a.epoch=j.epoch
             WHERE a.id=$1 AND a.org_id=$2 AND a.epoch=$3 AND j.id=$4 AND j.org_id=$2",
        )
        .bind(a.id)
        .bind(job.org_id)
        .bind(a.epoch)
        .bind(job.id)
        .fetch_optional(self.0.pool())
        .await
        .map_err(|e| LaunchError::Transient(e.to_string()))?
        .ok_or_else(missing)?;
        let rank = members
            .iter()
            .position(|m| m.node.as_uuid() == p.node_id)
            .ok_or_else(missing)?;
        let ray = plan.launch.engine_name == "verl";
        if ray {
            if members.len() != 2
                || precision != "fp32"
                || members.iter().any(|m| !m.address.is_ipv4())
            {
                return Err(missing());
            }
            // The reservation transaction pins one token for both ranks and any replay.
            // It never enters the job config, endpoints, worker arguments or audit.
            let token = ray_token.ok_or_else(missing)?;
            plan.credentials.push(mrl_proto::agent::v1::Credential {
                name: "ray_token".into(),
                value: token.into_bytes(),
                expires_at: None,
            });
        } else if plan.launch.engine_name != "trl" {
            return Err(missing());
        }
        // The same precision drives the scaler on every rank and its server proof.
        let mut spec: serde_json::Value =
            serde_json::from_str(&plan.launch.job_spec_json).map_err(|_| missing())?;
        let common = spec
            .get_mut("common")
            .and_then(serde_json::Value::as_object_mut)
            .ok_or_else(missing)?;
        common.insert("precision".into(), precision.into());
        plan.launch.job_spec_json = spec.to_string();
        let allocation = plan.launch.allocation.as_mut().ok_or_else(missing)?;
        allocation.world_size = members.len() as u32;
        allocation.node_rank = rank as u32;
        allocation.role_endpoints.extend([
            ("fencing_epoch".into(), a.epoch.to_string()),
            ("master_addr".into(), members[0].address.to_string()),
            ("master_port".into(), port.to_string()),
            ("local_addr".into(), members[rank].address.to_string()),
            ("interface".into(), members[rank].interface.clone()),
            ("wifi".into(), wifi.to_string()),
            ("deadline_ms".into(), deadline.to_string()),
            (
                "peers".into(),
                members
                    .iter()
                    .filter(|m| m.node.as_uuid() != p.node_id)
                    .map(|m| m.address.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
            ),
        ]);
        plan.launch.barrier = true;
        if !ray {
            plan.launch.engine_name = "trl-distributed".into();
        }
        Ok(())
    }
}

/// Result for P21's still-pending launch loop.
#[derive(Debug, PartialEq, Eq)]
pub enum Barrier {
    /// The attempt uses the normal launch protocol.
    Single,
    /// At least one member is still preparing.
    Waiting,
    /// All StartAttempt rows have been saved together.
    Released,
    /// Pass to P21 end_pending_locked to fence every delivered launch.
    Failed(&'static str),
}

/// Advance the barrier in P21's locked launch transaction. No separate clock
/// starts on replay, and the row lock serializes concurrent release attempts.
pub async fn barrier(
    tx: &mut Tx,
    sender: &CommandSender,
    audit: &dyn AuditSink,
    a: &AttemptRow,
) -> Result<Barrier, SchedError> {
    #[derive(sqlx::FromRow)]
    struct Gate {
        members: Json<Vec<Member>>,
        released: bool,
        deadline: time::OffsetDateTime,
        expired: bool,
        project_id: Uuid,
    }
    let row: Option<Gate> = sqlx::query_as(
        "SELECT g.members,g.released_at IS NOT NULL AS released,g.deadline,
                g.deadline<=now() AS expired,j.project_id FROM trainer_gangs g
         JOIN job_attempts a ON a.id=g.attempt_id JOIN jobs j ON j.id=a.job_id
         WHERE a.id=$1 AND a.epoch=$2 AND a.org_id=$3 AND j.org_id=$3 AND j.current_attempt_id=a.id
           AND a.job_id=$4 AND j.epoch=a.epoch AND j.state='PREPARING' AND a.state='PENDING'
         FOR UPDATE OF g",
    )
    .bind(a.id)
    .bind(a.epoch)
    .bind(a.org_id)
    .bind(a.job_id)
    .fetch_optional(&mut **tx)
    .await?;
    let Some(gate) = row else {
        return Ok(Barrier::Single);
    };
    if gate.expired {
        return Ok(Barrier::Failed(
            "The machines did not start in time. Check the network and retry.",
        ));
    }
    let mut ids: Vec<_> = gate.members.iter().map(|m| m.node.as_uuid()).collect();
    ids.sort_unstable();
    let failed: bool = sqlx::query_scalar(
        "SELECT EXISTS(SELECT FROM agent_commands WHERE attempt_id=$1 AND epoch=$2
        AND kind IN ('StartAttempt','LaunchAttempt') AND (state IN ('EXPIRED','FAILED')
        OR (state IN ('PENDING','SENT','RECEIVED') AND deadline_at <= now())
        OR (state='COMPLETED' AND result->'accepted' IS DISTINCT FROM 'true'::jsonb)))",
    )
    .bind(a.id)
    .bind(a.epoch)
    .fetch_one(&mut **tx)
    .await?;
    if failed {
        return Ok(Barrier::Failed("One of the machines refused to start."));
    }
    if gate.released {
        return Ok(Barrier::Released);
    }
    let ready:i64=sqlx::query_scalar(
        "SELECT count(DISTINCT r.node_id) FROM resource_reservations r
         JOIN scheduler_attempt_reports s ON s.attempt_id=r.attempt_id AND s.node_id=r.node_id
         JOIN agent_commands c ON c.attempt_id=r.attempt_id AND c.node_id=r.node_id AND c.epoch=r.epoch
         WHERE r.attempt_id=$1 AND r.epoch=$2 AND r.state='ACTIVE' AND s.prepared
           AND r.node_id=ANY($3) AND c.kind='LaunchAttempt' AND c.state='COMPLETED'
           AND c.result->'accepted'='true'::jsonb")
        .bind(a.id).bind(a.epoch).bind(&ids).fetch_one(&mut **tx).await?;
    if ready != ids.len() as i64 {
        return Ok(Barrier::Waiting);
    }
    // Lock every recipient before writing the first start. A concurrent drain must
    // either win here or see the complete set of committed start commands.
    let Some(job) = JobTransitions::lock(tx, a.org_id, a.job_id).await? else {
        return Ok(Barrier::Failed("The training job is no longer available."));
    };
    if fit_locked(tx, a, &job, true).await?.is_none() {
        return Ok(Barrier::Failed(
            "One of the trainers is no longer available.",
        ));
    }
    // fit_locked holds every node row against a CONTROL disconnect or takeover.
    // A delayed PREPARED report from an earlier session cannot reopen the gate.
    let connected: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM scheduler_attempt_reports s JOIN compute_nodes n ON n.id=s.node_id
         WHERE s.attempt_id=$1 AND n.id=ANY($2) AND n.session_holder IS NOT NULL
           AND s.prepared_session=n.session_epoch",
    )
    .bind(a.id)
    .bind(&ids)
    .fetch_one(&mut **tx)
    .await?;
    if connected != ids.len() as i64 {
        return Ok(Barrier::Waiting);
    }
    for node in ids {
        let reference = attempt_ref(a);
        let epoch = reference.fencing_epoch;
        sender
            .send_in(
                tx,
                NodeId::from_uuid(node),
                NewCommand::new(Kind::StartAttempt(StartAttempt {
                    attempt: Some(reference),
                }))
                .attempt(AttemptId::from_uuid(a.id), epoch)
                .not_after(Some(gate.deadline)),
            )
            .await?;
    }
    sqlx::query("UPDATE trainer_gangs SET released_at=now(),ray_token=NULL WHERE attempt_id=$1")
        .bind(a.id)
        .execute(&mut **tx)
        .await?;
    audit
        .record_in(
            tx,
            AuditEvent {
                at: time::OffsetDateTime::now_utc(),
                actor: "system:scheduler".into(),
                org: crate::modules::jobs::scope::org_text(a.org_id),
                project: Some(ProjectId::from_uuid(gate.project_id).to_string()),
                action: "scheduler.start_trainers".into(),
                target: AttemptId::from_uuid(a.id).to_string(),
                outcome: AuditOutcome::Success,
                trace_id: Uuid::new_v4().simple().to_string(),
            },
        )
        .await?;
    Ok(Barrier::Released)
}

/// After P21 checks node, epoch and sequence, consume intermediate reports.
/// All errors and self-fences fall through immediately to the existing whole-attempt
/// failure path. Only the last successful exit can advance the job to FINALIZING.
pub async fn hold_report(
    tx: &mut Tx,
    a: &AttemptRow,
    node: Uuid,
    status: &AttemptStatus,
) -> Result<bool, SchedError> {
    let row:Option<(bool,i32)>=sqlx::query_as(
        "SELECT released_at IS NOT NULL,jsonb_array_length(members) FROM trainer_gangs WHERE attempt_id=$1")
        .bind(a.id).fetch_optional(&mut **tx).await?;
    let Some((released, count)) = row else {
        return Ok(false);
    };
    let completed = status.phase == AttemptPhase::Exited as i32
        && status.exit_kind == ExitKind::Completed as i32;
    if !completed && status.phase != AttemptPhase::Running as i32 {
        return Ok(matches!(
            AttemptPhase::try_from(status.phase),
            Ok(AttemptPhase::Staging
                | AttemptPhase::Preparing
                | AttemptPhase::Prepared
                | AttemptPhase::Stopping)
        ));
    }
    if !released {
        return Ok(true);
    }
    let updated = sqlx::query(
        "UPDATE scheduler_attempt_reports s SET trainer_running=true,
            trainer_completed=trainer_completed OR $3
         WHERE attempt_id=$1 AND node_id=$2 AND EXISTS(SELECT FROM agent_commands c
           WHERE c.attempt_id=s.attempt_id AND c.node_id=s.node_id AND c.kind='StartAttempt'
           AND c.epoch=$4 AND c.sent_at IS NOT NULL)",
    )
    .bind(a.id)
    .bind(node)
    .bind(completed)
    .bind(a.epoch)
    .execute(&mut **tx)
    .await?;
    if updated.rows_affected() != 1 {
        return Ok(true);
    }
    let n: i64 = sqlx::query_scalar(
        "SELECT count(*) FROM scheduler_attempt_reports WHERE attempt_id=$1
          AND CASE WHEN $2 THEN trainer_completed ELSE trainer_running END",
    )
    .bind(a.id)
    .bind(completed)
    .fetch_one(&mut **tx)
    .await?;
    Ok(n < i64::from(count))
}
