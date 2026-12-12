//! Check the requested machines at submission and again when choosing devices.
use super::devices::{self, Measurement};
use crate::db::Db;
use crate::modules::compute::{ComputeProvider, LocalAgentPool, NodeCapacity};
use crate::modules::doctor::link;
use crate::modules::estimates::{self, EstimateRow};
use crate::modules::jobs::{JobSpec, JobValidator, JobsError, Rejection, Verdict};
use crate::modules::preflight::MachineFacts;
use crate::modules::scheduler::{
    codes,
    pipeline::{
        Admission, AdmissionPolicy, Demand, Fit, Placement, PlacementHints, PoolInfo, QueuedJob,
        RoleDemand,
    },
    roles, SchedError,
};
use crate::modules::submission::{
    self,
    api::{IssueSeverity, ValidateIssue},
};
use crate::seams::SeamError;
use mrl_domain::capability::matcher::Placement as EnginePlacement;
use mrl_domain::ids::NodeId;
use mrl_domain::resources::{GpuVendor, ResourceRequest, WorkloadRole};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{borrow::Cow, collections::BTreeSet, net::IpAddr, time::Duration};
use uuid::Uuid;

const MAX_NODES: usize = 16;

/// A validation failure with a fix suitable for the run form.
#[derive(Debug, thiserror::Error)]
pub enum Refusal {
    /// Only one explicitly pinned trainer group can be scheduled together.
    #[error("Select 2 to 16 different machines in one pool, one per trainer rank.")]
    Topology,
    /// No provisioner can create a new temporary machine on this server.
    #[error(
        "Choose an agent pool. Temporary machines need a provisioner before training can start."
    )]
    Provisioner,
    /// An unsupported combination.
    #[error(
        "Choose full TRL SFT with DDP or FSDP and one NVIDIA GPU per machine. CPU tests use DDP."
    )]
    Method,
    /// CPU runs have no FP16 scaler.
    #[error("CPU DDP does not support FP16. Choose auto, FP32 or BF16.")]
    CpuPrecision,
    /// Existing inventory or selected hardware cannot run this group.
    #[error(
        "A Mac and an NVIDIA machine cannot train together. Use Linux or WSL2 on every machine."
    )]
    Hardware,
    /// Windows cannot use the GPU link through NAT.
    #[error("Use WSL2 with mirrored networking on every Windows machine. Run Link Doctor again.")]
    Mirrored,
    /// Missing or unusable P28 probe.
    #[error(
        "Validate the run on a connected machine to get a GPU memory estimate before starting."
    )]
    Estimate,
    /// Minimum applies per device.
    #[error("The training memory must fit on the smallest selected GPU. Lower the batch size or choose a larger GPU.")]
    Memory,
    /// The measured route must be fresh and in the same scope.
    #[error("Run Link Doctor for each pair, with the first machine listening. All pairs must pass on the same network.")]
    Link,
}

impl From<Refusal> for Fit {
    fn from(reason: Refusal) -> Self {
        Fit::Never(reason.to_string())
    }
}

/// Does this request need the trainer group scheduler?
pub fn requested(resources: &Value) -> bool {
    resources["roles"].as_array().is_some_and(|roles| {
        roles
            .iter()
            .any(|r| r["role"] == "trainer" && r["replicas"].as_u64().is_some_and(|n| n > 1))
    })
}

fn check(spec: &JobSpec) -> Result<(), Refusal> {
    let [role] = spec.resources.roles.as_slice() else {
        return Err(Refusal::Topology);
    };
    if role.role != WorkloadRole::Trainer
        || role.node_ids.len() != role.replicas as usize
        || !(2..=MAX_NODES).contains(&role.node_ids.len())
        || spec.resources.validate().is_err()
    {
        return Err(Refusal::Topology);
    }
    let common = &spec.resolved["common"];
    if spec.kind != "TRAIN"
        || spec.algorithm_id != "sft"
        || common["update"]["strategy"] != "full"
        || !matches!(common["parallelism"].as_str(), Some("ddp" | "fsdp"))
        || role.gpu_count > 1
        || role.gpu.shared
        || role.gpu.vendor.is_some_and(|v| v != GpuVendor::Nvidia)
        || (role.gpu_count == 0 && common["parallelism"] != "ddp")
    {
        return Err(Refusal::Method);
    }
    if role.gpu_count == 0 {
        devices::cpu_precision(common["precision"].as_str().unwrap_or("auto"))?;
    }
    if role.gpu_count == 1 && role.gpu.min_vram_bytes.unwrap_or_default() == 0 {
        return Err(Refusal::Memory);
    }
    Ok(())
}

/// A rank's fixed, measured address and network device.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Member {
    /// Agent identity.
    pub node: NodeId,
    /// Route measured by Link Doctor.
    pub address: IpAddr,
    /// Interface on this machine.
    pub interface: String,
}

/// A complete plan. Rank order is the user's pin order, independent of lock order.
#[derive(Debug)]
pub struct Plan {
    /// One allocation per rank.
    pub(super) placements: Vec<Placement>,
    pub(super) demand: Demand,
    pub(super) members: Vec<Member>,
    pub(super) port: u16,
    /// Wi-Fi gets longer rendezvous and process group deadlines.
    pub wifi: bool,
}

impl Plan {
    /// The exact ordered placements to use for policy assignment and auditing.
    pub fn placements(&self) -> &[Placement] {
        &self.placements
    }
}

pub(super) fn inventory(inv: &Value, gpu: bool) -> Result<(), Refusal> {
    match inv["platform"].as_str() {
        Some("PLATFORM_LINUX") => Ok(()),
        Some("PLATFORM_MACOS") if !gpu => Ok(()),
        Some("PLATFORM_WSL2") if inv["wsl2_mirrored_networking"] == true => Ok(()),
        Some("PLATFORM_WINDOWS" | "PLATFORM_WSL2") => Err(Refusal::Mirrored),
        _ => Err(Refusal::Hardware),
    }
}

fn topology(role: &RoleDemand) -> Result<Demand, Refusal> {
    let ids = &role.node_ids;
    if role.role != "trainer"
        || role.replicas as usize != ids.len()
        || !(2..=MAX_NODES).contains(&ids.len())
        || ids.iter().collect::<BTreeSet<_>>().len() != ids.len()
    {
        return Err(Refusal::Topology);
    }
    if role.gpu_count > 1 || role.vendor.as_deref().is_some_and(|v| v != "nvidia") {
        return Err(Refusal::Method);
    }
    if role.gpu_count == 1 && role.min_vram_bytes.unwrap_or_default() == 0 {
        return Err(Refusal::Memory);
    }
    Ok(Demand {
        roles: ids
            .iter()
            .map(|node| RoleDemand {
                node_ids: vec![*node],
                replicas: 1,
                vendor: (role.gpu_count == 1).then(|| "nvidia".into()),
                ..role.clone()
            })
            .collect(),
    })
}

async fn routes(
    db: &Db,
    org: Option<Uuid>,
    ids: &[Uuid],
    gpu: bool,
) -> Result<(Vec<Member>, u16, bool), SchedError> {
    let mut members = vec![];
    let mut port = 0;
    let mut wifi = false;
    let missing = || SchedError::Refused {
        code: codes::NEVER_FITS,
        detail: Refusal::Link.to_string(),
    };
    for (i, a) in ids.iter().enumerate() {
        for b in &ids[i + 1..] {
            let link = link::passed(db, org, *a, *b, Duration::from_secs(7 * 86400))
                .await?
                .ok_or_else(missing)?;
            let (side_a, side_b, result): (Value, Value, Value) = sqlx::query_as(
                "SELECT COALESCE(side_a,'{}'),COALESCE(side_b,'{}'),COALESCE(result,'{}') FROM link_checks WHERE node_a=$1 AND node_b=$2
               AND org_id IS NOT DISTINCT FROM $3 AND finished_at=$4 AND state='DONE'
               ORDER BY id DESC LIMIT 1",
            )
            .bind(link.listener)
            .bind(link.dialer)
            .bind(org)
            .bind(link.measured_at)
            .fetch_optional(db.pool())
            .await?
            .ok_or_else(missing)?;
            wifi |= side_a["wifi"] == true
                || side_b["wifi"] == true
                || result["wifi"].as_array().is_some_and(|v| !v.is_empty());
            let ip = link
                .listener_ip
                .or_else(|| link.address.parse().ok())
                .ok_or_else(missing)?;
            if i == 0 && (link.listener != *a || (port != 0 && port != link.port)) {
                return Err(missing());
            }
            if i == 0 {
                port = link.port
            }
            for (node, address, side) in [
                (link.listener, ip, &side_a),
                (link.dialer, link.peer_ip, &side_b),
            ] {
                let interface = side["interface"].as_str().unwrap_or_default().to_owned();
                if matches!(address, IpAddr::V4(a) if a.is_broadcast())
                    || matches!(address, IpAddr::V6(a) if a.to_ipv4_mapped().is_some())
                    || address.is_ipv4() != ip.is_ipv4()
                    || (address.is_loopback() && (gpu || ids.len() != 2 || !ip.is_loopback()))
                    || address.is_loopback() != ip.is_loopback()
                    || address.is_multicast()
                    || address.is_unspecified()
                    || interface.is_empty()
                    || interface.len() > 64
                    || !interface
                        .bytes()
                        .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
                {
                    return Err(missing());
                }
                let next = Member {
                    node: NodeId::from_uuid(node),
                    address,
                    interface,
                };
                if let Some(old) = members.iter().find(|m: &&Member| m.node.as_uuid() == node) {
                    if old != &next {
                        return Err(missing());
                    }
                } else {
                    if !address.is_loopback() && members.iter().any(|m| m.address == address) {
                        return Err(missing());
                    }
                    members.push(next);
                }
            }
        }
    }
    Ok((members, port, wifi))
}

// P28 normally chooses the best machine. A trainer group needs all pins,
// so run Guardian against the smallest eligible device among the pins.
pub(crate) async fn after_probe<'a>(
    db: &Db,
    resources: &ResourceRequest,
    engine: &EnginePlacement,
    estimate: Option<&EstimateRow>,
    all: &'a [MachineFacts],
    issues: &mut Vec<ValidateIssue>,
) -> Result<Cow<'a, [MachineFacts]>, JobsError> {
    if !devices::gpu_group(resources) {
        return Ok(Cow::Borrowed(all));
    }
    let mut reason = Refusal::Estimate;
    let measurement = Measurement::load(&mut *db.pool().acquire().await?, estimate).await?;
    if let Some(measure) = measurement {
        let ids: Vec<_> = all.iter().map(|m| m.node_id).collect();
        let selected = devices::group(
            db,
            &ids,
            resources,
            engine,
            &measure.requested,
            measure.minimum,
        )
        .await?;
        match selected.and_then(|s| s.verified(Some(&measure))) {
            Ok(group) => {
                if let Some((node, gpu)) = group.weakest() {
                    if let Some(machine) = all.iter().find(|m| m.node_id == *node) {
                        let mut weakest = machine.clone();
                        weakest.gpus = vec![(gpu.vendor.clone(), gpu.vram_bytes as i64)];
                        return Ok(Cow::Owned(vec![weakest]));
                    }
                }
            }
            Err(e) => reason = e,
        }
    }
    let rejection = Rejection::new(
        submission::codes::DOES_NOT_FIT,
        Some("/resources/roles"),
        reason.to_string(),
    );
    issues.push(ValidateIssue {
        severity: IssueSeverity::Error,
        code: rejection.code,
        path: rejection.path,
        message: rejection.message,
        hint: rejection.hint,
    });
    Ok(Cow::Borrowed(&[]))
}

pub(crate) async fn plan_for_run(
    db: &Db,
    pool: &PoolInfo,
    demand: &Demand,
    nodes: &[NodeCapacity],
    run: Option<Uuid>,
) -> Result<Result<Plan, Fit>, SchedError> {
    let mut measurement = None;
    if matches!(demand.roles.as_slice(),[r] if r.gpu_count==1) {
        let Some(run) = run else {
            return Ok(Err(Refusal::Estimate.into()));
        };
        let mut conn = db.pool().acquire().await?;
        let estimate = estimates::estimate_for_run(&mut conn, run).await?;
        measurement = Measurement::load(&mut conn, estimate.as_ref()).await?;
        if measurement.is_none() {
            return Ok(Err(Refusal::Estimate.into()));
        }
    }
    plan_at(db, pool, demand, nodes, measurement.as_ref()).await
}

/// Resolve only a complete, reachable group. Never return a partial placement.
pub async fn plan(
    db: &Db,
    pool: &PoolInfo,
    demand: &Demand,
    nodes: &[NodeCapacity],
) -> Result<Result<Plan, Fit>, SchedError> {
    plan_at(db, pool, demand, nodes, None).await
}

async fn plan_at(
    db: &Db,
    pool: &PoolInfo,
    demand: &Demand,
    nodes: &[NodeCapacity],
    measurement: Option<&Measurement>,
) -> Result<Result<Plan, Fit>, SchedError> {
    if pool.provider_kind == "ephemeral" {
        return Ok(Err(Refusal::Provisioner.into()));
    }
    let [role] = demand.roles.as_slice() else {
        return Ok(Err(Refusal::Topology.into()));
    };
    let mut split = match topology(role) {
        Ok(d) => d,
        Err(e) => return Ok(Err(e.into())),
    };
    let rows: Vec<(Uuid, Option<Value>)> = sqlx::query_as(
        "SELECT n.id,n.inventory FROM compute_nodes n JOIN compute_pools p ON p.id=n.pool_id
         WHERE n.pool_id=$1 AND p.org_id IS NOT DISTINCT FROM $2 AND n.id=ANY($3)",
    )
    .bind(pool.id)
    .bind(pool.org_id)
    .bind(&role.node_ids)
    .fetch_all(db.pool())
    .await?;
    if rows.len() != split.roles.len() {
        return Ok(Err(Refusal::Topology.into()));
    }
    let local_only = rows.iter().any(|(_, inv)| {
        inv.as_ref()
            .is_some_and(|v| v["platform"] == "PLATFORM_MACOS")
    });
    for (_, inv) in rows {
        if let Err(e) = inventory(&inv.unwrap_or_default(), role.gpu_count == 1) {
            return Ok(Err(e.into()));
        }
    }
    let (requested, minimum) =
        measurement.map_or(("auto", 0), |m| (m.requested.as_str(), m.minimum));
    let selected = match devices::select(devices::slots(nodes), role, requested, minimum)
        .and_then(|s| s.verified(measurement))
    {
        Ok(s) => s,
        Err(e) => return Ok(Err(e.into())),
    };
    let (members, port, wifi) =
        match routes(db, pool.org_id, &role.node_ids, role.gpu_count == 1).await {
            Ok(route) => route,
            Err(SchedError::Refused { detail, .. }) => return Ok(Err(Fit::Never(detail))),
            Err(e) => return Err(e),
        };
    if local_only && members.iter().any(|m| !m.address.is_loopback()) {
        return Ok(Err(Refusal::Hardware.into()));
    }
    // The GPU assignment is final. P35 only needs to check the remaining
    // platform, CPU, RAM and availability requirements on the pinned nodes.
    for rank in &mut split.roles {
        rank.gpu_count = 0;
    }
    let mut placements = match roles::across_nodes(&split, nodes, &PlacementHints::default(), true)
    {
        Ok(p) => p,
        Err(why) => return Ok(Err(why)),
    };
    placements.sort_by_key(|p| role.node_ids.iter().position(|id| *id == p.node_id));
    for (p, (_, gpu)) in placements.iter_mut().zip(selected.devices) {
        if !gpu.free {
            return Ok(Err(Fit::Busy(
                "Waiting for the selected trainer GPUs to be free.".into(),
            )));
        }
        p.roles[0].1.push(gpu);
    }
    let mut demand = demand.clone();
    // Runtime fit is derived by P21, not serialized in resource_request.
    demand.roles[0].engine_fit = None;
    Ok(Ok(Plan {
        demand,
        placements,
        members,
        port,
        wifi,
    }))
}

/// The submission and admission checks share the same inventory and measured-link policy.
pub struct Preflight(pub Db);

#[async_trait::async_trait]
impl JobValidator for Preflight {
    fn name(&self) -> &'static str {
        "distributed_sft"
    }
    async fn validate(&self, spec: &JobSpec) -> Result<Verdict, SeamError> {
        self.validate_for_placement(spec, &mut EnginePlacement::new())
            .await
    }
    async fn validate_for_placement(
        &self,
        spec: &JobSpec,
        engine: &mut EnginePlacement,
    ) -> Result<Verdict, SeamError> {
        let ResourceRequest { roles } = &spec.resources;
        if spec.algorithm_id == "sft"
            && matches!(
                spec.resolved["common"]["parallelism"].as_str(),
                Some("ddp" | "fsdp")
            )
            && !roles
                .iter()
                .any(|r| r.role == WorkloadRole::Trainer && r.replicas > 1)
        {
            return Ok(Verdict::Reject(vec![Rejection::new(
                codes::NEVER_FITS,
                Some("/resources/roles"),
                Refusal::Topology.to_string(),
            )]));
        }
        if !roles
            .iter()
            .any(|r| r.role == WorkloadRole::Trainer && r.replicas > 1)
        {
            return Ok(Verdict::Abstain);
        }
        let refuse = |message: String| {
            Verdict::Reject(vec![Rejection::new(
                codes::NEVER_FITS,
                Some("/resources/roles"),
                message,
            )])
        };
        if let Err(e) = check(spec) {
            return Ok(refuse(e.to_string()));
        }
        let first = roles[0].node_ids[0].as_uuid();
        let pool: Option<Uuid> = sqlx::query_scalar(
            "SELECT p.id FROM compute_pools p JOIN compute_nodes n ON p.id=n.pool_id
            WHERE n.id=$1 AND (p.org_id IS NULL OR p.org_id=$2)",
        )
        .bind(first)
        .bind(spec.org_id)
        .fetch_optional(self.0.pool())
        .await
        .map_err(SchedError::from)?;
        let Some(pool) = pool else {
            return Ok(refuse(Refusal::Topology.to_string()));
        };
        let Some(pool) = crate::modules::scheduler::pool_info(&self.0, pool).await? else {
            return Ok(refuse(Refusal::Topology.to_string()));
        };
        let Some(demand) = devices::demand(&spec.resources, engine) else {
            return Ok(refuse(Refusal::Topology.to_string()));
        };
        let mut measurement = None;
        if roles[0].gpu_count == 1 {
            let estimate = estimates::latest(
                &self.0,
                spec.org_id,
                spec.project_id,
                &estimates::inputs_sha256(spec),
            )
            .await
            .map_err(SchedError::from)?;
            let mut conn = self.0.pool().acquire().await.map_err(SchedError::from)?;
            measurement = Measurement::load(&mut conn, estimate.as_ref())
                .await
                .map_err(SchedError::from)?;
        }
        let missing = roles[0].gpu_count == 1 && measurement.is_none();
        let nodes = LocalAgentPool::new(self.0.clone())
            .capacity(pool.id)
            .await?;
        let fit = plan_at(&self.0, &pool, &demand, &nodes, measurement.as_ref()).await?;
        // The validation route replaces pre-probe memory verdicts after L1.
        // Submit has no probe and must reject missing estimates immediately.
        let memory = |why: Refusal| {
            Verdict::Reject(vec![Rejection::new(
                submission::codes::DOES_NOT_FIT,
                Some("/resources/roles"),
                why.to_string(),
            )])
        };
        Ok(match fit {
            Err(Fit::Never(reason)) if reason == Refusal::Memory.to_string() => {
                memory(Refusal::Memory)
            }
            Err(Fit::Never(reason)) if reason == Refusal::Estimate.to_string() => {
                memory(Refusal::Estimate)
            }
            Err(Fit::Never(reason)) => refuse(reason),
            _ if missing => memory(Refusal::Estimate),
            _ => Verdict::Abstain,
        })
    }
}

#[async_trait::async_trait]
impl AdmissionPolicy for Preflight {
    fn name(&self) -> &'static str {
        "gang"
    }
    async fn admit(&self, _q: &QueuedJob, pool: &PoolInfo) -> Result<Admission, SchedError> {
        if pool.provider_kind == "ephemeral" {
            return Ok(Admission::Hold {
                code: codes::NEVER_FITS.to_string(),
                message: Refusal::Provisioner.to_string(),
            });
        }
        // P21 immediately runs plan_for_run with the pinned engine placement.
        // Admission has no engine inventory and must not choose devices.
        Ok(Admission::Admit)
    }
}
