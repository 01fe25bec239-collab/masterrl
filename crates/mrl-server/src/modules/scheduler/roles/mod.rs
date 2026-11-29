//! Placement of attempt roles, including explicitly pinned groups on different nodes.

use super::pipeline::{Demand, Fit, Placement, PlacementHints, PlacementStrategy};
use super::placement::SingleNodePacking;
use crate::modules::compute::NodeCapacity;
use std::collections::BTreeMap;
use uuid::Uuid;

/// Scheduler role placement. The ordinary pool strategy keeps all roles on one node.
pub struct MultiRolePlacement;

impl PlacementStrategy for MultiRolePlacement {
    fn name(&self) -> &'static str {
        "multi_role"
    }

    fn place(&self, demand: &Demand, nodes: &[NodeCapacity], hints: &PlacementHints) -> Fit {
        SingleNodePacking.place(demand, nodes, hints)
    }
}

/// Resolve an explicitly pinned cross-node topology after the peer link check.
/// Groups reserve all resources together or return one refusal.
pub fn across_nodes(
    demand: &Demand,
    nodes: &[NodeCapacity],
    hints: &PlacementHints,
    link_doctor_passed: bool,
) -> Result<Vec<Placement>, Fit> {
    if !link_doctor_passed {
        return Err(Fit::Never(
            "Run Link Doctor before placing roles on different machines.".into(),
        ));
    }
    let mut groups = BTreeMap::<Uuid, Demand>::new();
    for role in &demand.roles {
        let [id] = role.node_ids.as_slice() else {
            return Err(Fit::Never("Select one machine for each role.".into()));
        };
        groups.entry(*id).or_default().roles.push(role.clone());
    }
    if groups.len() < 2 {
        return Err(Fit::Never("Select at least two different machines.".into()));
    }
    groups
        .into_values()
        .map(
            |group| match SingleNodePacking.place(&group, nodes, hints) {
                Fit::Placed(p) => Ok(p),
                failure => Err(failure),
            },
        )
        .collect()
}

/// Place roles sharing devices on a specific node. CPU and memory remain additive.
/// The caller reserves the union of GPU ids and sends each role its own mask.
pub fn shared_on_node(demand: &Demand, node: &NodeCapacity) -> Fit {
    let hints = PlacementHints::default();
    let nodes = std::slice::from_ref(node);
    let mut resources = demand.clone();
    for role in &mut resources.roles {
        role.gpu_count = 0;
    }
    let mut placement = match SingleNodePacking.place(&resources, nodes, &hints) {
        Fit::Placed(p) => p,
        failure => return failure,
    };
    placement.roles.clear();
    for role in &demand.roles {
        let one = Demand {
            roles: vec![role.clone()],
        };
        match SingleNodePacking.place(&one, nodes, &hints) {
            Fit::Placed(p) => placement.roles.extend(p.roles),
            failure => return failure,
        }
    }
    Fit::Placed(placement)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::compute::GpuSlot;
    use crate::modules::scheduler::pipeline::RoleDemand;

    #[test]
    fn sharing_and_cross_node_require_explicit_plans() {
        let node = |n| NodeCapacity {
            node_id: Uuid::from_u128(n),
            pool_id: Uuid::nil(),
            schedulable: true,
            platform: None,
            cpu_millis_total: 2,
            cpu_millis_free: 2,
            mem_bytes_total: 2,
            mem_bytes_free: 2,
            gpus: vec![GpuSlot {
                id: Uuid::from_u128(n),
                index: 0,
                vendor: "nvidia".into(),
                model: "test".into(),
                arch: String::new(),
                vram_bytes: 4 << 30,
                nvlink_peers: vec![],
                free: true,
            }],
        };
        let nodes = [node(1), node(2)];
        let mut d = Demand {
            roles: ["trainer", "rollout"]
                .map(|name| RoleDemand {
                    role: name.into(),
                    replicas: 1,
                    gpu_count: 1,
                    cpu_millis: 1,
                    ..RoleDemand::default()
                })
                .to_vec(),
        };
        let hints = PlacementHints::default();
        assert!(matches!(
            MultiRolePlacement.place(&d, &nodes, &hints),
            Fit::Never(_)
        ));
        let Fit::Placed(p) = shared_on_node(&d, &nodes[0]) else {
            panic!("roles should share the GPU")
        };
        assert_eq!(p.roles[0].1, p.roles[1].1);
        for (role, node) in d.roles.iter_mut().zip(&nodes) {
            role.node_ids.push(node.node_id);
        }
        assert!(across_nodes(&d, &nodes, &hints, false).is_err());
        assert_eq!(across_nodes(&d, &nodes, &hints, true).unwrap().len(), 2);
    }
}
