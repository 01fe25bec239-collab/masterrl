//! One GPU per trainer. Only the memory floor may change between probe passes.
use super::Refusal;
use crate::db::Db;
use crate::modules::compute::{ComputeProvider, GpuSlot, LocalAgentPool, NodeCapacity};
use crate::modules::estimates::{self, EstimateRow, RunEstimate};
use crate::modules::jobs::JobsError;
use crate::modules::scheduler::pipeline::{Demand, RoleDemand};
use crate::modules::submission::probe::{self, NewProbe, Outcome};
use crate::seams::SeamError;
use mrl_domain::capability::matcher::Placement as EnginePlacement;
use mrl_domain::ids::NodeId;
use mrl_domain::resources::{ResourceRequest, WorkloadRole};
use serde_json::{json, Value};
use std::time::Duration;
use uuid::Uuid;

// The final digit is the minor capability, e.g. sm_120 is 12.0.
pub(crate) fn supports_bf16(arch: &str) -> bool {
    arch.strip_prefix("sm_")
        .and_then(|digits| digits.parse::<u32>().ok())
        .is_some_and(|capability| capability >= 80)
}

fn precision(request: &str, bf16: bool) -> Result<&'static str, Refusal> {
    match request {
        "auto" if !bf16 => Ok("fp16"),
        "auto" | "bf16" if bf16 => Ok("bf16"),
        "fp16" => Ok("fp16"),
        "fp32" => Ok("fp32"),
        _ => Err(Refusal::Estimate),
    }
}

fn floor(row: &EstimateRow) -> Option<u64> {
    let expected = RunEstimate::of(row).per_gpu_memory_gib?.expected;
    (expected.is_finite() && expected > 0.0)
        .then(|| (expected * f64::from(1u32 << 30)).ceil() as u64)
}

pub(super) struct Measurement {
    pub requested: String,
    pub minimum: u64,
    pub precision: &'static str,
}

impl Measurement {
    // Use the worker's actual target. Never reinterpret an estimate at a
    // different precision, even if availability changed since validation.
    pub async fn load(
        conn: &mut sqlx::PgConnection,
        row: Option<&EstimateRow>,
    ) -> Result<Option<Self>, sqlx::Error> {
        let Some(row) = row else { return Ok(None) };
        let Some(minimum) = floor(row) else {
            return Ok(None);
        };
        let Some((requested, target)): Option<(String, Value)> = sqlx::query_as(
            "SELECT COALESCE(e.probe_spec #>> '{resolved,common,precision}','auto'),
                    j.subject_ref #> '{launch_spec,target_device}'
             FROM resource_estimates e JOIN jobs j ON j.id=e.job_id AND j.org_id=e.org_id
             WHERE e.id=$1 AND j.subject_ref #>> '{launch_spec,target_device,kind}'='cuda'",
        )
        .bind(row.id)
        .fetch_optional(conn)
        .await?
        else {
            return Ok(None);
        };
        let Some(precision) = target["bf16"]
            .as_bool()
            .and_then(|b| precision(&requested, b).ok())
        else {
            return Ok(None);
        };
        Ok(Some(Self {
            requested,
            minimum: minimum.max(target["floor_bytes"].as_u64().unwrap_or_default()),
            precision,
        }))
    }
}

pub(super) struct Selection {
    pub devices: Vec<(Uuid, GpuSlot)>,
    pub precision: &'static str,
    bf16: bool,
}

impl Selection {
    pub fn verified(self, measurement: Option<&Measurement>) -> Result<Self, Refusal> {
        if measurement.is_some_and(|m| m.precision != self.precision) {
            return Err(Refusal::Estimate);
        }
        Ok(self)
    }

    pub fn weakest(&self) -> Option<&(Uuid, GpuSlot)> {
        self.devices.iter().min_by_key(|(_, g)| g.vram_bytes)
    }

    fn target(&self, minimum: u64) -> Option<Value> {
        let (_, gpu) = self.weakest()?;
        Some(json!({"kind":"cuda","name":gpu.model,
            "bf16":self.bf16,
            "memory_gib":gpu.vram_bytes as f64 / f64::from(1u32<<30),
            "floor_bytes":minimum}))
    }
}

pub(super) fn cpu_precision(requested: &str) -> Result<&'static str, Refusal> {
    match requested {
        "auto" | "fp32" => Ok("fp32"),
        "bf16" => Ok("bf16"),
        _ => Err(Refusal::CpuPrecision),
    }
}

// RoleDemand carries P24's engine-eligible machines and GPU ids. During launch
// the input is narrowed to the locked reservations, never a fresh choice.
pub(super) fn select<'a>(
    machines: impl IntoIterator<Item = (Uuid, &'a GpuSlot)>,
    role: &RoleDemand,
    requested: &str,
    minimum: u64,
) -> Result<Selection, Refusal> {
    if role.gpu_count == 0 {
        let precision = cpu_precision(requested)?;
        return Ok(Selection {
            devices: vec![],
            precision,
            bf16: false,
        });
    }
    let candidates: Vec<_> = machines
        .into_iter()
        .filter(|(node, gpu)| {
            role.node_ids.contains(node)
                && role
                    .engine_fit
                    .as_ref()
                    .is_none_or(|fit| fit.nodes.contains(&NodeId::from_uuid(*node)))
                && gpu.vendor == "nvidia"
                && role.accepts(gpu)
                && gpu.vram_bytes >= minimum
        })
        .collect();
    let mut devices = Vec::with_capacity(role.node_ids.len());
    for node in &role.node_ids {
        let (_, gpu) = candidates
            .iter()
            .filter(|(id, _)| id == node)
            .min_by_key(|(_, g)| (!g.free, g.index))
            .ok_or(Refusal::Memory)?;
        devices.push((*node, (*gpu).clone()));
    }
    let bf16 = devices.iter().all(|(_, g)| supports_bf16(&g.arch));
    let precision = precision(requested, bf16)?;
    Ok(Selection {
        devices,
        precision,
        bf16,
    })
}

pub(super) fn slots(nodes: &[NodeCapacity]) -> impl Iterator<Item = (Uuid, &GpuSlot)> {
    nodes
        .iter()
        .flat_map(|n| n.gpus.iter().map(|g| (n.node_id, g)))
}

pub(super) fn demand(resources: &ResourceRequest, engine: &EnginePlacement) -> Option<Demand> {
    let mut demand = Demand::from_request(&serde_json::to_value(resources).ok()?)?;
    let [role] = demand.roles.as_mut_slice() else {
        return None;
    };
    role.engine_fit = engine.get(&WorkloadRole::Trainer).cloned();
    Some(demand)
}

pub(super) fn gpu_group(resources: &ResourceRequest) -> bool {
    matches!(resources.roles.as_slice(),[r] if r.role==WorkloadRole::Trainer && r.replicas>1 && r.gpu_count==1)
}

pub(super) async fn group(
    db: &Db,
    machines: &[Uuid],
    resources: &ResourceRequest,
    engine: &EnginePlacement,
    requested: &str,
    minimum: u64,
) -> Result<Result<Selection, Refusal>, JobsError> {
    let Some(demand) = demand(resources, engine) else {
        return Ok(Err(Refusal::Topology));
    };
    let role = &demand.roles[0];
    if role.node_ids.len() < 2
        || role.node_ids.len() != role.replicas as usize
        || !role.node_ids.iter().all(|n| machines.contains(n))
    {
        return Ok(Err(Refusal::Topology));
    }
    let Some(pool) = sqlx::query_scalar("SELECT pool_id FROM compute_nodes WHERE id=$1")
        .bind(role.node_ids[0])
        .fetch_optional(db.pool())
        .await?
    else {
        return Ok(Err(Refusal::Topology));
    };
    let nodes = LocalAgentPool::new(db.clone())
        .capacity(pool)
        .await
        .map_err(SeamError::from)?;
    Ok(select(slots(&nodes), role, requested, minimum))
}

pub(crate) async fn probe_target(
    db: &Db,
    machines: &[Uuid],
    resources: &ResourceRequest,
    engine: &EnginePlacement,
    requested: &str,
) -> Result<Option<Value>, JobsError> {
    Ok(group(db, machines, resources, engine, requested, 0)
        .await?
        .ok()
        .and_then(|s| s.target(0)))
}

// Two CUDA precisions, each with its own memory estimate. Keep the larger
// floor. After both have been measured, at most one final probe is needed
// to record the stable precision. The final selection is verified again
// before Guardian, on submission and under the launch locks.
pub(crate) async fn probe_and_wait(
    db: &Db,
    mut request: NewProbe<'_>,
    resources: &ResourceRequest,
    engine: &EnginePlacement,
    budget: Duration,
) -> Result<(Uuid, Outcome), JobsError> {
    let machines: Vec<_> = request.node_ids.iter().map(|n| n.as_uuid()).collect();
    let requested = request.spec.resolved["common"]["precision"]
        .as_str()
        .unwrap_or("auto");
    request.target_device =
        probe::target_device(db, &machines, resources, engine, requested).await?;
    let deadline = tokio::time::Instant::now() + budget;
    let mut minimum = 0;
    let mut retries = 2;
    loop {
        let (id, job) = probe::start(db, &request).await?;
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        let outcome = probe::wait(db, id, job, remaining).await?;
        if !gpu_group(resources)
            || requested != "auto"
            || retries == 0
            || !matches!(outcome, Outcome::Answered { ok: true, .. })
        {
            return Ok((id, outcome));
        }
        let Some(bytes) = estimates::ready(db, id).await?.as_ref().and_then(floor) else {
            return Ok((id, outcome));
        };
        minimum = minimum.max(bytes);
        let Ok(next) = group(db, &machines, resources, engine, requested, minimum).await? else {
            return Ok((id, outcome));
        };
        if request
            .target_device
            .as_ref()
            .and_then(|t| t["bf16"].as_bool())
            == Some(next.bf16)
        {
            return Ok((id, outcome));
        }
        request.target_device = next.target(minimum);
        retries -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_validation_and_launch_allow_the_same_precisions() {
        for (requested, expected) in [("auto", "fp32"), ("fp32", "fp32"), ("bf16", "bf16")] {
            assert_eq!(cpu_precision(requested).unwrap(), expected);
        }
        assert!(matches!(cpu_precision("fp16"), Err(Refusal::CpuPrecision)));
    }
}
