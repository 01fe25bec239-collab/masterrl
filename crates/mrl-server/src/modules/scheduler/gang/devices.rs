//! Select the precision once, then place only compatible GPUs.
use super::Refusal;
use crate::db::Db;
use crate::modules::compute::{ComputeProvider, GpuSlot, LocalAgentPool, NodeCapacity};
use crate::modules::estimates::{self, EstimateRow, RunEstimate};
use crate::modules::jobs::{JobSpec, JobsError};
use crate::modules::runs::api::RunSubmission;
use crate::modules::scheduler::pipeline::{Demand, RoleDemand};
use crate::modules::submission::probe::{self, NewProbe, Outcome, ProbeSpec};
use crate::seams::SeamError;
use mrl_domain::capability::matcher::Placement as EnginePlacement;
use mrl_domain::ids::NodeId;
use mrl_domain::resources::{ResourceRequest, WorkloadRole};
use serde_json::{json, Value};
use std::time::Duration;
use tokio::time::Instant;
use uuid::Uuid;

// The final digit is the minor capability, e.g. sm_120 is 12.0.
pub(crate) fn supports_bf16(arch: &str) -> bool {
    arch.strip_prefix("sm_")
        .and_then(|digits| digits.parse::<u32>().ok())
        .is_some_and(|capability| capability >= 80)
}

fn floor(row: &EstimateRow) -> Option<u64> {
    let expected = RunEstimate::of(row).per_gpu_memory_gib?.expected;
    (expected.is_finite() && expected > 0.0)
        .then(|| (expected * f64::from(1u32 << 30)).ceil() as u64)
}

// Run configuration, engine and matching calibrated estimate form a single pin.
pub(super) struct Measurement {
    pub precision: String,
    pub minimum: u64,
    pub engine: Uuid,
}

impl Measurement {
    pub async fn load(
        conn: &mut sqlx::PgConnection,
        run: Uuid,
    ) -> Result<Option<Self>, sqlx::Error> {
        let Some(row) = estimates::estimate_for_run(conn, run).await? else {
            return Ok(None);
        };
        let Some(minimum) = floor(&row) else {
            return Ok(None);
        };
        let pin: Option<(String, Uuid)> = sqlx::query_as(
            "SELECT c.resolved #>> '{common,precision}',r.engine_version_id
             FROM run_configs c JOIN runs r ON r.id=c.run_id
             JOIN resource_estimates e ON e.id=c.estimate_id AND e.engine_version_id=r.engine_version_id
             WHERE c.run_id=$1 AND e.id=$2 AND c.resolved #>> '{common,precision}' IN ('fp16','bf16','fp32')",
        )
        .bind(run)
        .bind(row.id)
        .fetch_optional(conn)
        .await?;
        Ok(pin.map(|(precision, engine)| Self {
            precision,
            minimum,
            engine,
        }))
    }
}

pub(super) struct Selection {
    pub devices: Vec<(Uuid, GpuSlot)>,
}

impl Selection {
    fn weakest(&self) -> Option<&(Uuid, GpuSlot)> {
        self.devices.iter().min_by_key(|(_, g)| g.vram_bytes)
    }

    fn target(&self, precision: &str) -> Option<Value> {
        let (_, gpu) = self.weakest()?;
        Some(
            json!({"kind":"cuda","name":gpu.model,"bf16":precision=="bf16",
            "memory_gib":gpu.vram_bytes as f64 / f64::from(1u32<<30)}),
        )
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
        return Ok(Selection { devices: vec![] });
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
                && match requested {
                    "bf16" => supports_bf16(&gpu.arch),
                    "fp16" => gpu
                        .arch
                        .strip_prefix("sm_")
                        .and_then(|cc| cc.parse::<u32>().ok())
                        .is_some_and(|cc| cc >= 53),
                    "fp32" => true,
                    _ => false,
                }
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
    Ok(Selection { devices })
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

pub(crate) fn gpu_group(resources: &ResourceRequest) -> bool {
    matches!(resources.roles.as_slice(), [r] if r.role == WorkloadRole::Trainer && r.replicas > 1 && r.gpu_count == 1)
}

async fn inventory(db: &Db, role: &RoleDemand) -> Result<Vec<NodeCapacity>, JobsError> {
    let Some(node) = role.node_ids.first() else {
        return Ok(vec![]);
    };
    let Some(pool) = sqlx::query_scalar("SELECT pool_id FROM compute_nodes WHERE id=$1")
        .bind(node)
        .fetch_optional(db.pool())
        .await?
    else {
        return Ok(vec![]);
    };
    Ok(LocalAgentPool::new(db.clone())
        .capacity(pool)
        .await
        .map_err(SeamError::from)?)
}

pub(crate) async fn probe_target(
    db: &Db,
    machines: &[Uuid],
    resources: &ResourceRequest,
    engine: &EnginePlacement,
    requested: &str,
) -> Result<Option<Value>, JobsError> {
    let Some(d) = demand(resources, engine) else {
        return Ok(None);
    };
    let role = &d.roles[0];
    if !role.node_ids.iter().all(|id| machines.contains(id)) {
        return Ok(None);
    }
    let nodes = inventory(db, role).await?;
    let target = |p| {
        select(slots(&nodes), role, p, 0)
            .ok()
            .and_then(|s| s.target(p))
    };
    Ok(if requested == "auto" {
        target("bf16").or_else(|| target("fp16"))
    } else {
        target(requested)
    })
}

pub(crate) struct Decision {
    pub resolved: Value,
    pub estimate: EstimateRow,
    pub weakest: (Uuid, GpuSlot),
    pub issues: Vec<Value>,
}

pub(crate) struct Probe<'a> {
    pub db: &'a Db,
    pub spec: &'a JobSpec,
    pub engine: Uuid,
    pub placement: &'a EnginePlacement,
    pub who: &'a str,
    pub sub: &'a RunSubmission,
    pub timeout: u64,
}

impl Probe<'_> {
    // Availability only determines when a run can start. A busy GPU is still
    // a candidate for deciding which precision this pinned group can run.
    pub async fn decide(&self, submit: bool) -> Result<Result<Decision, Refusal>, JobsError> {
        let deadline = Instant::now() + Duration::from_secs(self.timeout);
        let Some(d) = demand(&self.spec.resources, self.placement) else {
            return Ok(Err(Refusal::Topology));
        };
        let role = &d.roles[0];
        if role.engine_fit.is_none() {
            return Ok(Err(Refusal::Hardware));
        }
        let nodes = inventory(self.db, role).await?;
        let requested = self.spec.resolved["common"]["precision"]
            .as_str()
            .unwrap_or("auto");
        let candidate = |precision| self.measure(&nodes, role, precision, submit, deadline);
        if requested != "auto" {
            return candidate(requested).await;
        }
        match candidate("bf16").await? {
            Err(Refusal::Memory | Refusal::Precision(_)) => candidate("fp16").await,
            other => Ok(other),
        }
    }

    async fn measure(
        &self,
        nodes: &[NodeCapacity],
        role: &RoleDemand,
        precision: &str,
        submit: bool,
        deadline: Instant,
    ) -> Result<Result<Decision, Refusal>, JobsError> {
        let Ok(group) = select(slots(nodes), role, precision, 0) else {
            return Ok(Err(Refusal::Precision(precision.to_uppercase())));
        };
        let mut spec = self.spec.clone();
        spec.resolved["common"]["precision"] = json!(precision);
        let estimator: String = sqlx::query_scalar(
            "SELECT te.name||'@'||ev.version FROM engine_versions ev
             JOIN training_engines te ON te.id=ev.engine_id WHERE ev.id=$1",
        )
        .bind(self.engine)
        .fetch_one(self.db.pool())
        .await?;
        let inputs_sha256 = estimates::inputs_sha256(&spec);
        let probe_spec = ProbeSpec {
            algorithm: spec.algorithm_id.clone(),
            base_model_version_id: self.sub.base_model_version_id.to_string(),
            dataset_version_ids: self
                .sub
                .dataset_version_ids
                .iter()
                .map(ToString::to_string)
                .collect(),
            reward_version_id: self.sub.reward_version_id.map(|v| v.to_string()),
            target_resources: Some(spec.resources.clone()),
            seeds: self
                .sub
                .seeds
                .clone()
                .unwrap_or_else(|| json!({"global":0})),
            resolved: spec.resolved.clone(),
        };
        // Job deadlines are whole seconds. The caller waits only to the shared instant.
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Ok(Err(Refusal::Estimate));
        }
        let timeout_seconds = remaining.as_secs_f64().ceil() as u64;
        let (id, job) = probe::start(
            self.db,
            &NewProbe {
                org: spec.org_id,
                project: spec.project_id,
                created_by: self.who,
                spec: &probe_spec,
                engine_version_id: self.engine,
                calibration_key: estimates::calibration_key(
                    &estimator,
                    &spec.algorithm_id,
                    &spec.resolved,
                    "unknown",
                ),
                estimator_version: estimator,
                inputs_sha256,
                target_device: group.target(precision),
                node_ids: spec.resources.roles[0].node_ids.clone(),
                timeout_seconds,
                max_runtime_seconds: (timeout_seconds * 2) as i64,
            },
        )
        .await?;
        let budget = deadline.saturating_duration_since(Instant::now());
        let outcome = match probe::wait(self.db, id, job, budget).await {
            // The sweep can have removed this private answer at its deadline.
            Err(JobsError::Api(e)) if matches!(e.code, crate::error::ErrorCode::NotFound) => {
                return Ok(Err(Refusal::Estimate));
            }
            other => other?,
        };
        let mut tx = self.db.begin().await?;
        let row = sqlx::query(
            "SELECT * FROM resource_estimates
             WHERE id=$1 AND state='ISOLATED' AND ok IS TRUE FOR UPDATE",
        )
        .bind(id)
        .fetch_optional(&mut *tx)
        .await?;
        let decision = match (outcome, row) {
            (Outcome::Answered { ok: true, issues }, Some(row)) => {
                let estimate = estimates::row_to_estimate(&row)?;
                floor(&estimate)
                    .ok_or(Refusal::Estimate)
                    .and_then(|minimum| select(slots(nodes), role, precision, minimum))
                    .and_then(|g| g.weakest().cloned().ok_or(Refusal::Memory))
                    .map(|weakest| Decision {
                        resolved: spec.resolved,
                        estimate,
                        weakest,
                        issues,
                    })
            }
            (Outcome::Answered { ok: false, issues }, _) => Err(Refusal::Probe(
                issues
                    .iter()
                    .find_map(|i| i["message"].as_str())
                    .unwrap_or("Check the trainer settings.")
                    .into(),
            )),
            _ => Err(Refusal::Estimate),
        };
        if !submit || decision.is_err() {
            sqlx::query("DELETE FROM resource_estimates WHERE id=$1 AND state='ISOLATED'")
                .bind(id)
                .execute(&mut *tx)
                .await?;
        }
        tx.commit().await?;
        Ok(decision)
    }
}

pub(crate) async fn publish(tx: &mut crate::Tx, run: Uuid, id: Uuid) -> Result<(), JobsError> {
    let result = sqlx::query(
        "UPDATE resource_estimates e SET state='READY'
         FROM runs r JOIN run_configs c ON c.run_id=r.id
         WHERE r.id=$1 AND e.id=$2 AND c.estimate_id=e.id AND e.state='ISOLATED'
           AND e.org_id=r.org_id AND e.project_id=r.project_id AND e.engine_version_id=r.engine_version_id
           AND e.ok AND e.probe_spec->'resolved'=c.resolved",
    )
    .bind(run)
    .bind(id)
    .execute(&mut **tx)
    .await?;
    if result.rows_affected() != 1 {
        return Err(JobsError::changed("training estimate"));
    }
    Ok(())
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
