//! Team scheduling. Compare members before packing, when the job identity is available.
mod preempt;
use crate::{
    db::Db,
    modules::{
        compute::{ComputeProvider, LocalAgentPool, NodeCapacity},
        scheduler::{
            pipeline::{
                Admission, AdmissionPolicy, Demand, Fit, PlacementHints, PlacementStrategy,
                PoolInfo, QueuedJob,
            },
            placement::SingleNodePacking,
            SchedError,
        },
    },
};
use mrl_domain::ids::NodeId;
pub(crate) use preempt::maintenance;
pub use preempt::Preemption;
use serde_json::Value;
use uuid::Uuid;

/// Scheduler admission across the member's jobs and projects.
pub struct MemberLimits(pub Db);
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
    original: Value,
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
    fn narrowed(&self, all: &[Uuid]) -> Option<Value> {
        if self.personal.is_empty() && self.machines.is_empty() {
            return Some(self.original.clone());
        }
        let mut v = self.original.clone();
        for role in v.get_mut("roles")?.as_array_mut()? {
            let pins = role["node_ids"].as_array().filter(|a| !a.is_empty());
            let ids: Vec<_> = all
                .iter()
                .filter(|n| self.available(**n))
                .map(|n| NodeId::from_uuid(*n).to_string())
                .filter(|id| pins.is_none_or(|p| p.iter().any(|i| i == id)))
                .collect();
            if ids.is_empty() {
                return None;
            }
            role["node_ids"] = serde_json::json!(ids);
        }
        Some(v)
    }
}
impl FairShare {
    async fn order(db: &Db, org: Uuid, pool: Uuid) -> Result<Vec<Waiting>, SchedError> {
        Ok(sqlx::query_as("SELECT q.id,coalesce(t.original,q.resource_request) original,q.active,q.max_gpus,q.max_queued,q.max_seconds,
            j.max_runtime_seconds,q.member_position,q.machines,q.personal,
            EXISTS(SELECT FROM role_bindings b JOIN users u ON u.id=b.principal_id WHERE u.status='active' AND b.org_id=q.org_id AND b.principal_id=q.member
              AND b.principal_kind='user' AND b.scope_kind='org' AND b.role IN ('owner','maintainer','researcher')) permitted
            FROM team_queue q JOIN jobs j ON q.id=j.id LEFT JOIN team_requests t ON t.job_id=q.id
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
        .fetch_one(self.0.pool())
        .await?
        {
            return Ok(Admission::Admit);
        }
        if pool.org_id != Some(job.org_id) {
            return Ok(hold("Choose a machine in this team."));
        }
        let order = FairShare::order(&self.0, job.org_id, pool.id).await?;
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
        if let Some(reason) = w.limits(d.gpus()) {
            return Ok(hold(reason));
        }
        if !w.personal.is_empty() || !w.machines.is_empty() || job.resource_request != w.original {
            let all:Vec<Uuid>=sqlx::query_scalar("SELECT n.id FROM compute_nodes n JOIN compute_pools p ON p.id=n.pool_id WHERE p.org_id=$1 AND n.status<>'DECOMMISSIONED' ORDER BY n.id")
                .bind(job.org_id).fetch_all(self.0.pool()).await?;
            let Some(req) = w.narrowed(&all) else {
                return Ok(hold("Waiting for a shared machine you can use."));
            };
            if req != job.resource_request {
                // The pipeline has already read demand. Re-read next pass with the approved pins.
                let mut tx = self.0.begin().await?;
                sqlx::query("INSERT INTO team_requests(job_id,original) VALUES($1,$2) ON CONFLICT DO NOTHING")
                    .bind(job.id).bind(&w.original).execute(&mut *tx).await?;
                sqlx::query("UPDATE jobs SET resource_request=$2 WHERE id=$1 AND state='QUEUED' AND state_version=$3")
                    .bind(job.id).bind(req).bind(job.state_version).execute(&mut *tx).await?;
                tx.commit().await?;
                return Ok(hold("Checking the machines your team has shared with you."));
            }
        }
        if idx > 0 && d.gpus() > 0 && pool.provider_kind == "agent" {
            let nodes = LocalAgentPool::new(self.0.clone())
                .capacity(pool.id)
                .await?;
            for earlier in &order[..idx] {
                let Some(want) = Demand::from_request(&earlier.original) else {
                    continue;
                };
                if want.gpus() == 0 || earlier.limits(want.gpus()).is_some() {
                    continue;
                }
                let choices: Vec<_> = nodes
                    .iter()
                    .filter(|n| earlier.available(n.node_id) && w.available(n.node_id))
                    .cloned()
                    .collect();
                if matches!(
                    FairShare.place(&want, &choices, &PlacementHints::default()),
                    Fit::Placed(_)
                ) {
                    return Ok(hold(
                        "Another member has priority or has used fewer GPU hours this week.",
                    ));
                }
            }
        }
        Ok(Admission::Admit)
    }
}
