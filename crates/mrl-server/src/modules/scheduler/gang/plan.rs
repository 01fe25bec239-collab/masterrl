//! Check the requested machines at submission and again when choosing devices.
use crate::db::Db;
use crate::modules::compute::{ComputeProvider, LocalAgentPool, NodeCapacity};
use crate::modules::doctor::link;
use crate::modules::estimates::{self, EstimateRange, RunEstimate};
use crate::modules::jobs::{JobSpec, JobValidator, Rejection, Verdict};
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
use mrl_domain::ids::NodeId;
use mrl_domain::resources::{GpuVendor, ResourceRequest, WorkloadRole};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeSet, net::IpAddr, time::Duration};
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

// The final digit is the minor capability, e.g. sm_120 is 12.0.
pub(crate) fn supports_bf16(arch: &str) -> bool {
    arch.strip_prefix("sm_")
        .and_then(|digits| digits.parse::<u32>().ok())
        .is_some_and(|capability| capability >= 80)
}

// One device per pin, preferring free devices in index order just like
// SingleNodePacking. The worker needs the group's common precision and floor.
pub(crate) async fn probe_target(
    db: &Db,
    machines: &[Uuid],
    role: &mrl_domain::resources::RoleRequest,
) -> Result<Option<Value>, sqlx::Error> {
    let ids: Vec<_> = role.node_ids.iter().map(|id| id.as_uuid()).collect();
    if ids.len() != role.replicas as usize || !ids.iter().all(|id| machines.contains(id)) {
        return Ok(None);
    }
    let gpus: Vec<(String, String, i64)> = sqlx::query_as(
        "SELECT DISTINCT ON (g.node_id) g.model, g.arch, g.vram_total_bytes
         FROM gpu_devices g WHERE g.node_id=ANY($1) AND g.vendor='nvidia'
           AND g.present AND g.health='OK' AND g.mig_profile IS NULL AND g.parent_device_id IS NULL
           AND g.vram_total_bytes >= $2
         ORDER BY g.node_id, EXISTS(SELECT FROM reservation_devices d
             WHERE d.gpu_device_id=g.id AND d.active), g.index_on_node",
    )
    .bind(&ids)
    .bind(i64::try_from(role.gpu.min_vram_bytes.unwrap_or_default()).unwrap_or(i64::MAX))
    .fetch_all(db.pool())
    .await?;
    if gpus.len() != ids.len() {
        return Ok(None);
    }
    let bf16 = gpus.iter().all(|(_, arch, _)| supports_bf16(arch));
    Ok(gpus
        .iter()
        .min_by_key(|(_, _, bytes)| *bytes)
        .map(|(model, _, bytes)| {
            serde_json::json!({"kind":"cuda","name":model,"bf16":bf16,
            "memory_gib": *bytes as f64 / f64::from(1u32 << 30)})
        }))
}

// The probe job persists exactly the target the TRL estimator received.
// Never reinterpret its memory result at a different precision.
pub(super) async fn measured_precision(
    conn: &mut sqlx::PgConnection,
    estimate: Uuid,
    all_bf16: bool,
) -> Result<Option<&'static str>, sqlx::Error> {
    let (requested, target): (Option<String>, Option<bool>) = sqlx::query_as(
        "SELECT e.probe_spec #>> '{resolved,common,precision}',
                (j.subject_ref #>> '{launch_spec,target_device,bf16}')::boolean
         FROM resource_estimates e JOIN jobs j ON j.id=e.job_id AND j.org_id=e.org_id
         WHERE e.id=$1 AND j.subject_ref #>> '{launch_spec,target_device,kind}'='cuda'",
    )
    .bind(estimate)
    .fetch_optional(conn)
    .await?
    .unwrap_or_default();
    Ok(match (requested.as_deref().unwrap_or("auto"), target) {
        ("auto", Some(measured)) if measured == all_bf16 => {
            Some(if measured { "bf16" } else { "fp16" })
        }
        ("bf16", Some(true)) if all_bf16 => Some("bf16"),
        ("fp16", Some(_)) => Some("fp16"),
        ("fp32", Some(_)) => Some("fp32"),
        _ => None,
    })
}

impl Plan {
    async fn matches_probe(&self, db: &Db, estimate: Uuid) -> Result<bool, SchedError> {
        let bf16 = self
            .placements
            .iter()
            .flat_map(|p| &p.roles)
            .flat_map(|(_, gpus)| gpus)
            .all(|gpu| supports_bf16(&gpu.arch));
        Ok(
            measured_precision(&mut *db.pool().acquire().await?, estimate, bf16)
                .await?
                .is_some(),
        )
    }
}

/// Apply P28's calibrated expectation to every discrete GPU, even when
/// the request did not specify a vendor.
pub(super) fn floor(requested: u64, range: Option<EstimateRange>) -> Option<u64> {
    let expected = range?.expected;
    if !expected.is_finite() || expected <= 0.0 {
        return None;
    }
    Some(requested.max((expected * f64::from(1u32 << 30)).ceil() as u64))
}

// P28 normally chooses the best machine. A trainer group needs all pins,
// so run Guardian against the smallest eligible device among the pins.
pub(crate) fn after_probe<'a>(
    resources: &ResourceRequest,
    estimate: &RunEstimate,
    all: &'a [MachineFacts],
    issues: &mut Vec<ValidateIssue>,
) -> &'a [MachineFacts] {
    let [role] = resources.roles.as_slice() else {
        return all;
    };
    if role.role != WorkloadRole::Trainer || role.replicas < 2 || role.gpu_count != 1 {
        return all;
    }
    let required = floor(
        role.gpu.min_vram_bytes.unwrap_or_default(),
        estimate.per_gpu_memory_gib,
    );
    let weakest = role
        .node_ids
        .iter()
        .map(|pin| {
            let machine = all.iter().find(|m| m.node_id == pin.as_uuid());
            let bytes = machine
                .and_then(|m| {
                    m.gpus
                        .iter()
                        .filter(|(v, _)| v == "nvidia")
                        .map(|(_, size)| *size)
                        .max()
                })
                .unwrap_or_default();
            (bytes, machine)
        })
        .min_by_key(|(bytes, _)| *bytes);
    if required.is_none()
        || weakest.is_none_or(|(bytes, _)| (bytes.max(0) as u64) < required.unwrap_or_default())
    {
        let reason = if required.is_some() {
            Refusal::Memory
        } else {
            Refusal::Estimate
        };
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
    }
    weakest
        .and_then(|(_, m)| m)
        .map_or(&[], std::slice::from_ref)
}

pub(crate) async fn plan_for_run(
    db: &Db,
    pool: &PoolInfo,
    demand: &Demand,
    nodes: &[NodeCapacity],
    run: Option<Uuid>,
) -> Result<Result<Plan, Fit>, SchedError> {
    let mut adjusted = demand.clone();
    let mut probe = None;
    if let [role] = adjusted.roles.as_mut_slice() {
        if role.gpu_count == 1 {
            let Some(run) = run else {
                return Ok(Err(Refusal::Estimate.into()));
            };
            let mut conn = db.pool().acquire().await?;
            let estimate = estimates::estimate_for_run(&mut conn, run).await?;
            probe = estimate.as_ref().map(|e| e.id);
            let range = estimate
                .as_ref()
                .and_then(|e| RunEstimate::of(e).per_gpu_memory_gib);
            let Some(bytes) = floor(role.min_vram_bytes.unwrap_or_default(), range) else {
                return Ok(Err(Refusal::Estimate.into()));
            };
            role.min_vram_bytes = Some(bytes);
        }
    }
    let mut result = plan(db, pool, &adjusted, nodes).await?;
    if let Ok(plan) = &mut result {
        if let Some(id) = probe {
            if !plan.matches_probe(db, id).await? {
                return Ok(Err(Refusal::Estimate.into()));
            }
        }
        plan.demand.roles[0].min_vram_bytes = demand.roles[0].min_vram_bytes;
    }
    Ok(result)
}

/// Resolve only a complete, reachable group. Never return a partial placement.
pub async fn plan(
    db: &Db,
    pool: &PoolInfo,
    demand: &Demand,
    nodes: &[NodeCapacity],
) -> Result<Result<Plan, Fit>, SchedError> {
    if pool.provider_kind == "ephemeral" {
        return Ok(Err(Refusal::Provisioner.into()));
    }
    let [role] = demand.roles.as_slice() else {
        return Ok(Err(Refusal::Topology.into()));
    };
    let split = match topology(role) {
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
    for (node, inv) in rows {
        if let Err(e) = inventory(&inv.unwrap_or_default(), role.gpu_count == 1) {
            return Ok(Err(e.into()));
        }
        if role.gpu_count == 1
            && !nodes
                .iter()
                .filter(|n| n.node_id == node && n.pool_id == pool.id)
                .flat_map(|n| &n.gpus)
                .any(|g| {
                    g.vendor == "nvidia" && g.vram_bytes >= role.min_vram_bytes.unwrap_or_default()
                })
        {
            return Ok(Err(Refusal::Memory.into()));
        }
    }
    let (members, port, wifi) =
        match routes(db, pool.org_id, &role.node_ids, role.gpu_count == 1).await {
            Ok(route) => route,
            Err(SchedError::Refused { detail, .. }) => return Ok(Err(Fit::Never(detail))),
            Err(e) => return Err(e),
        };
    if local_only && members.iter().any(|m| !m.address.is_loopback()) {
        return Ok(Err(Refusal::Hardware.into()));
    }
    let mut placements = match roles::across_nodes(&split, nodes, &PlacementHints::default(), true)
    {
        Ok(p) => p,
        Err(why) => return Ok(Err(why)),
    };
    placements.sort_by_key(|p| role.node_ids.iter().position(|id| *id == p.node_id));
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

async fn available(
    db: &Db,
    pool: &PoolInfo,
    request: &Value,
    run: Option<Uuid>,
) -> Result<Result<Plan, Fit>, SchedError> {
    let Some(d) = Demand::from_request(request) else {
        return Ok(Err(Refusal::Topology.into()));
    };
    let nodes = LocalAgentPool::new(db.clone()).capacity(pool.id).await?;
    plan_for_run(db, pool, &d, &nodes, run).await
}

#[async_trait::async_trait]
impl JobValidator for Preflight {
    fn name(&self) -> &'static str {
        "distributed_sft"
    }
    async fn validate(&self, spec: &JobSpec) -> Result<Verdict, SeamError> {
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
        let request = serde_json::to_value(&spec.resources)
            .map_err(|e| SeamError::new("gang", e.to_string()))?;
        let Some(mut demand) = Demand::from_request(&request) else {
            return Ok(refuse(Refusal::Topology.to_string()));
        };
        let mut missing = false;
        let mut probe = None;
        if roles[0].gpu_count == 1 {
            let estimate = estimates::latest(
                &self.0,
                spec.org_id,
                spec.project_id,
                &estimates::inputs_sha256(spec),
            )
            .await
            .map_err(SchedError::from)?;
            let range = estimate
                .as_ref()
                .and_then(|e| RunEstimate::of(e).per_gpu_memory_gib);
            probe = estimate.as_ref().map(|e| e.id);
            let role = &mut demand.roles[0];
            if let Some(bytes) = floor(role.min_vram_bytes.unwrap_or_default(), range) {
                role.min_vram_bytes = Some(bytes);
            } else {
                missing = true;
            }
        }
        let nodes = LocalAgentPool::new(self.0.clone())
            .capacity(pool.id)
            .await?;
        let fit = plan(&self.0, &pool, &demand, &nodes).await?;
        if let (Ok(plan), Some(id)) = (&fit, probe) {
            missing |= !plan.matches_probe(&self.0, id).await?;
        }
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
    async fn admit(&self, q: &QueuedJob, pool: &PoolInfo) -> Result<Admission, SchedError> {
        if pool.provider_kind == "ephemeral" {
            return Ok(Admission::Hold {
                code: codes::NEVER_FITS.to_string(),
                message: Refusal::Provisioner.to_string(),
            });
        }
        if !requested(&q.job.resource_request) {
            return Ok(Admission::Admit);
        }
        match available(&self.0, pool, &q.job.resource_request, q.job.run_id).await? {
            Err(Fit::Never(message)) => Ok(Admission::Hold {
                code: codes::NEVER_FITS.to_string(),
                message,
            }),
            Err(Fit::Busy(message)) => Ok(Admission::Hold {
                code: codes::WAITING_FOR_MACHINE.to_string(),
                message,
            }),
            _ => Ok(Admission::Admit),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn first_probe_is_limited_by_the_smallest_pinned_gpu() {
        let nodes = [4, 6].map(|gib| MachineFacts {
            node_id: Uuid::now_v7(),
            hostname: "trainer".into(),
            gpus: vec![("nvidia".into(), gib << 30)],
            ram_bytes: None,
            unified_bytes: None,
        });
        let mut request: ResourceRequest = serde_json::from_value(json!({"roles":[{
            "role":"trainer","replicas":2,"gpu_count":1,"gpu":{"min_vram_bytes":1},
            "node_ids":nodes.each_ref().map(|n|NodeId::from_uuid(n.node_id)),
            "cpu_millis":100,"mem_bytes":1<<20
        }]}))
        .unwrap();
        let mut estimate = RunEstimate::unknown("no probe");
        let mut issues = vec![];
        after_probe(&request, &estimate, &nodes, &mut issues);
        assert!(issues.pop().unwrap().message.contains("estimate"));
        estimate.per_gpu_memory_gib = Some(EstimateRange::analytic(6.0, 6.0));
        let checked = after_probe(&request, &estimate, &nodes, &mut issues);
        assert_eq!(checked[0].node_id, nodes[0].node_id);
        assert!(issues.pop().unwrap().message.contains("smallest"));
        request.roles[0].replicas = 1;
        assert_eq!(
            after_probe(&request, &estimate, &nodes, &mut issues).len(),
            2
        );
        assert!(issues.is_empty());
    }
}
