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
    all_placements(
        groups
            .into_values()
            .map(|group| SingleNodePacking.place(&group, nodes, hints)),
    )
}

fn all_placements(fits: impl Iterator<Item = Fit>) -> Result<Vec<Placement>, Fit> {
    let mut placements = Vec::new();
    let mut busy = None;
    for fit in fits {
        match fit {
            Fit::Placed(p) => placements.push(p),
            never @ Fit::Never(_) => return Err(never),
            blocked @ Fit::Busy(_) => {
                busy.get_or_insert(blocked);
            }
        }
    }
    busy.map_or(Ok(placements), Err)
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
    let masks = demand.roles.iter().map(|role| {
        let one = Demand {
            roles: vec![role.clone()],
        };
        SingleNodePacking.place(&one, nodes, &hints)
    });
    let fits = std::iter::once(SingleNodePacking.place(&resources, nodes, &hints)).chain(masks);
    match all_placements(fits) {
        Ok(plan) => Fit::Placed(Placement {
            node_id: node.node_id,
            roles: plan.into_iter().skip(1).flat_map(|p| p.roles).collect(),
            cpu_millis: demand.cpu_millis(),
            mem_bytes: demand.mem_bytes(),
        }),
        Err(failure) => failure,
    }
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
        let mut nodes = [node(1), node(2)];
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

        nodes[0].gpus[0].free = false;
        assert!(matches!(
            across_nodes(&d, &nodes, &hints, true),
            Err(Fit::Busy(_))
        ));
        d.roles[1].gpu_count = 2;
        assert!(matches!(
            across_nodes(&d, &nodes, &hints, true),
            Err(Fit::Never(_))
        ));
        d.roles[1].node_ids.clear();
        assert!(matches!(shared_on_node(&d, &nodes[0]), Fit::Never(_)));
        nodes[0].cpu_millis_free = 0;
        assert!(matches!(shared_on_node(&d, &nodes[0]), Fit::Never(_)));
    }
}
