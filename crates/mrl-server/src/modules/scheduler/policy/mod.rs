//! Team scheduling. Compare members before packing, when the job identity is available.
mod preempt;
use crate::modules::{
    jobs::{Chains, JobRow, JobSpec},
    scheduler::{
        admission::{MaxQueuedPerProject, PoolFlags, PoolMembership},
        roles, tick,
    },
};
use crate::{
    db::Db,
    modules::{
        compute::{ComputeProvider, LocalAgentPool, NodeCapacity},
        scheduler::{
            pipeline::{
                Admission, AdmissionPolicy, Demand, Fit, Placement, PlacementHints,
                PlacementStrategy, PoolInfo, QueuedJob,
            },
            placement::SingleNodePacking,
            SchedError,
        },
    },
};
pub(crate) use preempt::maintenance;
pub use preempt::Preemption;
pub(crate) use preempt::{requeued, resume_checkpoint, started};
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use uuid::Uuid;

/// Scheduler admission across the member's jobs and projects.
pub struct MemberLimits {
    db: Db,
    chains: Chains,
    max: u32,
}
impl MemberLimits {
    /// Use the scheduler's configured cutoff and the same registered engine validators.
    pub fn new(db: Db, cfg: &crate::Config) -> Self {
        Self {
            chains: Chains::registered(&db, cfg),
            db,
            max: cfg.scheduler.max_queued_per_project,
        }
    }
}
/// Order feasible requests by owner priority, GPU seconds over seven days, then FIFO.
pub struct FairShare;

impl PlacementStrategy for FairShare {
    fn name(&self) -> &'static str {
        "fair_share"
    }
    fn place(&self, d: &Demand, n: &[NodeCapacity], h: &PlacementHints) -> Fit {
        SingleNodePacking.place(d, n, h)
    }
}

fn hold(message: &str) -> Admission {
    Admission::Hold {
        code: "MRL-QUOTA-430".into(),
        message: message.into(),
    }
}
#[derive(sqlx::FromRow)]
struct Waiting {
    id: Uuid,
    member: Uuid,
    original: Value,
    ahead: i64,
    active: i64,
    max_gpus: Option<i32>,
    max_queued: Option<i32>,
    max_seconds: Option<i64>,
    max_runtime_seconds: Option<i64>,
    member_position: i64,
    machines: Vec<Uuid>,
    personal: Vec<Uuid>,
    permitted: bool,
}
impl Waiting {
    fn limits(&self, need: u32) -> Option<&'static str> {
        if !self.permitted {
            return Some("An owner needs to restore this member’s access to run jobs.");
        }
        if self
            .max_queued
            .is_some_and(|c| self.member_position > i64::from(c))
        {
            return Some("Earlier jobs are using your team queue allowance.");
        }
        if self
            .max_gpus
            .is_some_and(|c| self.active + i64::from(need) > i64::from(c))
        {
            return Some("Waiting for enough GPUs within your team limit.");
        }
        if matches!((self.max_seconds,self.max_runtime_seconds),(Some(c),Some(r)) if r>c) {
            return Some("The requested run is longer than your team limit. Choose a shorter run.");
        }
        None
    }
    fn available(&self, n: Uuid) -> bool {
        !self.personal.contains(&n) && (self.machines.is_empty() || self.machines.contains(&n))
    }
    fn shared(&self) -> bool {
        self.original["roles"]
            .as_array()
            .is_some_and(|v| v.iter().any(|r| r["gpu"]["shared"] == true))
    }
    fn need(&self, d: &Demand) -> u32 {
        if self.shared() && !across(d) {
            d.roles.iter().map(|r| r.gpu_count).max().unwrap_or(0)
        } else {
            d.gpus()
        }
    }
}

fn across(d: &Demand) -> bool {
    d.roles.iter().all(|r| r.node_ids.len() == 1)
        && d.roles
            .iter()
            .map(|r| r.node_ids[0])
            .collect::<HashSet<_>>()
            .len()
            > 1
}

/// Restrict only this placement, never the saved request or the pool's cached capacity.
pub(crate) async fn allowed_nodes(
    db: &Db,
    job: &JobRow,
    nodes: &[NodeCapacity],
) -> Result<Vec<NodeCapacity>, SchedError> {
    let limits=sqlx::query_as::<_,(Vec<Uuid>,Vec<Uuid>)>(
        "SELECT s.personal,coalesce(l.machines,'{}') FROM team_settings s LEFT JOIN team_jobs t ON t.job_id=$1 LEFT JOIN team_limits l ON l.org_id=s.org_id AND l.user_id=t.member WHERE s.org_id=$2")
        .bind(job.id).bind(job.org_id).fetch_optional(db.pool()).await?;
    Ok(nodes
        .iter()
        .filter(|n| {
            limits.as_ref().is_none_or(|(personal, allowed)| {
                !personal.contains(&n.node_id)
                    && (allowed.is_empty() || allowed.contains(&n.node_id))
            })
        })
        .cloned()
        .collect())
}

impl MemberLimits {
    // A contender must be placeable by the scheduler before anyone yields to it.
    async fn fit(
        &self,
        w: &Waiting,
        pool: &PoolInfo,
        nodes: &[NodeCapacity],
    ) -> Result<Option<Vec<Placement>>, SchedError> {
        let Some(job) =
            sqlx::query_as::<_, JobRow>("SELECT * FROM jobs WHERE id=$1 AND state='QUEUED'")
                .bind(w.id)
                .fetch_optional(self.db.pool())
                .await?
        else {
            return Ok(None);
        };
        let q = QueuedJob {
            job,
            ahead_in_project: u32::try_from(w.ahead).unwrap_or(u32::MAX),
        };
        if !preempt::ready(&self.db, &q.job).await?
            || !matches!(PoolMembership.admit(&q, pool).await?, Admission::Admit)
            || !matches!(PoolFlags.admit(&q, pool).await?, Admission::Admit)
            || !matches!(
                (MaxQueuedPerProject { max: self.max })
                    .admit(&q, pool)
                    .await?,
                Admission::Admit
            )
        {
            return Ok(None);
        }
        let mut placement = Default::default();
        if let Some(run) = q.job.run_id {
            let Ok((spec, engine)) = JobSpec::stored(&self.db, q.job.org_id, run).await else {
                return Ok(None);
            };
            if let Some(engine) = engine {
                let Some(pin) = self.chains.pinned_placement(&spec, engine).await? else {
                    return Ok(None);
                };
                placement = pin;
            }
        }
        let Some(d) = Demand::with_placement(&q.job.resource_request, placement) else {
            return Ok(None);
        };
        if w.limits(w.need(&d)).is_some() {
            return Ok(None);
        }
        let choices: Vec<_> = nodes
            .iter()
            .filter(|n| w.available(n.node_id))
            .cloned()
            .collect();
        let hints = PlacementHints {
            avoid_nodes: tick::avoid_nodes(&self.db, w.id).await?,
        };
        let placed = if across(&d) {
            let pin = |name: &str| {
                d.roles
                    .iter()
                    .find(|r| r.role == name)
                    .map(|r| r.node_ids[0])
            };
            let (Some(trainer), Some(rollout)) = (pin("trainer"), pin("rollout")) else {
                return Ok(None);
            };
            if trainer == rollout
                || d.roles
                    .iter()
                    .any(|r| ![trainer, rollout].contains(&r.node_ids[0]))
            {
                return Ok(None);
            }
            let link = crate::modules::doctor::link::passed(
                &self.db,
                pool.org_id,
                rollout,
                trainer,
                std::time::Duration::from_secs(7 * 86400),
            )
            .await?;
            if !link.is_some_and(|l| l.listener == rollout && l.dialer == trainer) {
                return Ok(None);
            }
            let Ok(placed) = roles::across_nodes(&d, &choices, &hints, true) else {
                return Ok(None);
            };
            placed
        } else if w.shared() {
            let Fit::Placed(p) = tick::shared_fit(&d, &choices, &hints) else {
                return Ok(None);
            };
            vec![p]
        } else {
            let Fit::Placed(p) = FairShare.place(&d, &choices, &hints) else {
                return Ok(None);
            };
            vec![p]
        };
        Ok(w.limits(device_count(&placed)).is_none().then_some(placed))
    }

    // Charge each simulated placement to both the pool and its member.
    async fn take_if_fit(
        &self,
        w: &Waiting,
        pool: &PoolInfo,
        nodes: &mut [NodeCapacity],
        used: &mut u32,
    ) -> Result<bool, SchedError> {
        let Some(plan) = self.fit(w, pool, nodes).await? else {
            return Ok(false);
        };
        let total = *used + device_count(&plan);
        if w.limits(total).is_some() {
            return Ok(false);
        }
        *used = total;
        for placement in &plan {
            tick::take(nodes, placement);
        }
        Ok(true)
    }
}

fn device_count(placed: &[Placement]) -> u32 {
    placed
        .iter()
        .flat_map(Placement::gpu_ids)
        .collect::<HashSet<_>>()
        .len() as u32
}

impl FairShare {
    async fn order(db: &Db, org: Uuid, pool: Uuid) -> Result<Vec<Waiting>, SchedError> {
        Ok(sqlx::query_as("SELECT q.id,q.member,q.resource_request original,
            (SELECT count(*) FROM jobs x WHERE x.project_id=q.project_id AND x.state='QUEUED'
              AND (-x.priority::bigint,coalesce(x.queued_at,'infinity'),x.id)<(-q.priority::bigint,coalesce(q.queued_at,'infinity'),q.id)) ahead,q.active,q.max_gpus,q.max_queued,q.max_seconds,
            j.max_runtime_seconds,q.member_position,q.machines,q.personal,
            EXISTS(SELECT FROM role_bindings b JOIN users u ON u.id=b.principal_id WHERE u.status='active' AND b.org_id=q.org_id AND b.principal_id=q.member
              AND b.principal_kind='user' AND b.scope_kind='org' AND b.role IN ('owner','maintainer','researcher')) permitted
            FROM team_queue q JOIN jobs j ON q.id=j.id
            WHERE q.org_id=$1 AND (q.pool_id IS NULL OR q.pool_id=$2)
            ORDER BY q.high DESC,q.recent,q.priority DESC,q.queued_at,q.id").bind(org).bind(pool).fetch_all(db.pool()).await?)
    }
}
#[async_trait::async_trait]
impl AdmissionPolicy for MemberLimits {
    fn name(&self) -> &'static str {
        "member_limits"
    }
    async fn admit(&self, q: &QueuedJob, pool: &PoolInfo) -> Result<Admission, SchedError> {
        let job = &q.job;
        if !sqlx::query_scalar::<_, bool>(
            "SELECT EXISTS(SELECT FROM team_settings WHERE org_id=$1)",
        )
        .bind(job.org_id)
        .fetch_one(self.db.pool())
        .await?
        {
            return Ok(Admission::Admit);
        }
        if pool.org_id != Some(job.org_id) {
            return Ok(hold("Choose a machine in this team."));
        }
        let order = FairShare::order(&self.db, job.org_id, pool.id).await?;
        let Some(idx) = order.iter().position(|w| w.id == job.id) else {
            return Ok(
                if job.created_by.starts_with("usr_") || job.created_by.starts_with("tok_") {
                    hold("Check the membership used for this job.")
                } else {
                    Admission::Admit
                },
            );
        };
        let w = &order[idx];
        let Some(d) = Demand::from_request(&w.original) else {
            return Ok(hold("Check the resources for this job."));
        };
        if let Some(reason) = w.limits(w.need(&d)) {
            return Ok(hold(reason));
        }
        if !preempt::ready(&self.db, job).await? {
            return Ok(hold(
                "Waiting for a verified checkpoint to resume this job.",
            ));
        }
        if pool.provider_kind == "agent"
            && (idx > 0 || !w.personal.is_empty() || !w.machines.is_empty() || w.shared())
        {
            let mut nodes = LocalAgentPool::new(self.db.clone())
                .capacity(pool.id)
                .await?;
            if (!w.personal.is_empty() || !w.machines.is_empty())
                && !nodes.iter().any(|n| w.available(n.node_id))
            {
                return Ok(hold("Waiting for a shared machine you can use."));
            }
            if idx > 0 {
                let Some(mine) = self.fit(w, pool, &nodes).await? else {
                    return Ok(Admission::Admit);
                };
                // Pack higher-ranked jobs in order, both with and without this job.
                let mut reserved = HashMap::from([(w.member, (0, device_count(&mine)))]);
                let mut remaining = nodes.clone();
                for placement in &mine {
                    tick::take(&mut remaining, placement);
                }
                for earlier in &order[..idx] {
                    let (without, with) = reserved.entry(earlier.member).or_default();
                    // Repacking can free a pinned machine in just one simulation.
                    let fits_without = self.take_if_fit(earlier, pool, &mut nodes, without).await?;
                    let fits_with = self
                        .take_if_fit(earlier, pool, &mut remaining, with)
                        .await?;
                    if fits_without && !fits_with {
                        return Ok(hold(
                            "Another member has priority or has used fewer GPU hours this week.",
                        ));
                    }
                }
            }
        }
        Ok(Admission::Admit)
    }
}
