//! Recursive leaf pruning of the anchored gravity graph. A node with a single bond (a facade leaf,
//! a chain or tree hanging off the frame after breaks) is statically determinate: its bond carries
//! exactly its load. Pruning removes it, records that bond's value in closed form and moves the
//! load to the attachment node as force `F` and torque `T + (x_leaf - x_node) × F`, repeated until
//! no leaf is left.
//!
//! Only for anchored graphs: a free impact body would need the leaf masses merged into composite
//! inertias, which a scalar node inertia cannot represent exactly.

use crate::graph::{LoadKey, LoadSource, StressGraph};
use glam::DVec3;
use std::collections::BTreeSet;

/// A pruned bond and its closed-form value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeafBond {
    /// Structure bond id.
    pub id: u32,
    /// The pruned node.
    pub leaf: u32,
    /// `[ang, lin]` applied to the bond's `a` node, N·m and N (the solver's convention).
    pub value: [f64; 6],
}

#[derive(Clone, Debug)]
pub struct Pruned {
    /// The graph without its leaves, carrying their loads.
    pub core: StressGraph,
    /// In pruning order.
    pub leaves: Vec<LeafBond>,
}

pub fn prune(graph: &StressGraph) -> Pruned {
    let n = graph.node_count();
    let bonds = graph.bonds();
    let mut incident: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (j, bond) in bonds.iter().enumerate() {
        incident[bond.a as usize].push(j);
        if let Some(b) = bond.b {
            incident[b as usize].push(j);
        }
    }
    let mut degree: Vec<usize> = incident.iter().map(Vec::len).collect();
    let loads = graph.node_loads();
    let mut force: Vec<DVec3> = loads.iter().map(|l| l.force).collect();
    let mut torque: Vec<DVec3> = loads.iter().map(|l| l.torque).collect();
    let mut bond_gone = vec![false; bonds.len()];
    let mut pruned = vec![false; n];
    let mut queue: BTreeSet<u32> = (0..n as u32)
        .filter(|&i| graph.is_alive(i) && degree[i as usize] == 1)
        .collect();
    let mut leaves = Vec::new();
    // (leaf, attachment node) for transfers onto nodes that stay in the core.
    let mut transfers = Vec::new();
    let nodes = graph.nodes();
    while let Some(leaf) = queue.pop_first() {
        let li = leaf as usize;
        let Some(&j) = incident[li].iter().find(|&&j| !bond_gone[j]) else {
            continue;
        };
        let bond = &bonds[j];
        let x_leaf = nodes[li].com;
        let (f, t) = (force[li], torque[li]);
        // Equilibrium of the leaf: as `a` it gets `lin` and `ang + r_a × lin`; as `b` the negatives.
        let (other, value) = if bond.a == leaf {
            let r_a = bond.centroid - x_leaf;
            (bond.b, (-t + r_a.cross(f), -f))
        } else {
            let r_b = bond.centroid - x_leaf;
            (Some(bond.a), (t - r_b.cross(f), f))
        };
        let (ang, lin) = value;
        leaves.push(LeafBond {
            id: bond.id,
            leaf,
            value: [ang.x, ang.y, ang.z, lin.x, lin.y, lin.z],
        });
        bond_gone[j] = true;
        pruned[li] = true;
        degree[li] = 0;
        if let Some(p) = other {
            let pi = p as usize;
            force[pi] += f;
            torque[pi] += t + (x_leaf - nodes[pi].com).cross(f);
            transfers.push((leaf, p));
            degree[pi] -= 1;
            if degree[pi] == 1 {
                queue.insert(p);
            }
        }
    }
    let mut core = graph.clone();
    let gone: Vec<u32> = (0..n as u32).filter(|&i| pruned[i as usize]).collect();
    core.remove_nodes(&gone);
    for (leaf, p) in transfers {
        if pruned[p as usize] {
            continue;
        }
        let li = leaf as usize;
        core.set_load(
            LoadKey {
                node: p,
                source: LoadSource::Pruned(leaf),
            },
            force[li],
            torque[li],
            nodes[li].com,
        );
    }
    Pruned { core, leaves }
}
