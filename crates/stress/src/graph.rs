//! The bond graph of one building: present blocks as nodes, intact bonds between them (and the
//! ground bonds of present level-0 columns) as bonds, node loads, and the frozen solver scales.
//!
//! Node indices are fixed at build: removing a node marks it dead. Bonds are kept in ascending
//! structure-bond id; removal compacts in order, so a graph edited incrementally holds the same
//! nodes, bonds and loads as a graph built fresh from the same state (scales aside: they are frozen
//! at build, see [`Scales`]).

use glam::{DVec2, DVec3};
use std::sync::atomic::{AtomicU64, Ordering};
use structure::{BondEnd, BondKind, Structure, StructureState};

/// One block of the graph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    pub block: u32,
    /// kg.
    pub mass: f64,
    /// Centre of mass, structure frame.
    pub com: DVec3,
    /// Scalar inertia, kg·m²: the mean principal moment of the box, `m (w² + h² + d²) / 18`.
    pub inertia: f64,
}

/// One intact bond. `b == None` is the ground anchor (mass 0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphBond {
    /// Structure bond id.
    pub id: u32,
    pub kind: BondKind,
    /// Node index of the smaller block id.
    pub a: u32,
    pub b: Option<u32>,
    /// Contact rectangle centre at mid-separation (`structure::Contact::anchor`).
    pub centroid: DVec3,
    /// Axis of the contact normal: 0 = X, 1 = Y, 2 = Z.
    pub normal_axis: u8,
    /// Unit normal along `normal_axis`, pointing from `a` towards `b`.
    pub normal: DVec3,
    /// Contact sides on the two other axes, ascending axis order, m.
    pub size: DVec2,
    /// m².
    pub area: f64,
}

/// Blast's mass and length scales (`stress.cpp` `prepare`, `MASS_AND_LENGTH_SCALING`): the geometric
/// mean of the node masses and the mean distance from a bond centroid to its massive ends.
/// Computed at build and frozen for the life of the graph and every graph derived from it, so a
/// solver's scaled unknowns stay valid across edits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scales {
    pub mass: f64,
    pub length: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LoadSource {
    Gravity,
    /// A load that stays until cleared (a merged body, a test load).
    Dead(u64),
    /// A load of one tick (impact); removed by [`StressGraph::clear_transient`].
    Transient(u64),
    /// The load of a pruned leaf node moved onto its attachment node.
    Pruned(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LoadKey {
    pub node: u32,
    pub source: LoadSource,
}

/// Force (N) and torque about the node's centre of mass (N·m).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Load {
    pub force: DVec3,
    pub torque: DVec3,
}

/// Which subgraph an impact on a node is solved on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImpactClass {
    /// The node owns a ground bond: the subgraph keeps its ground bonds.
    Anchored,
    /// A free body: no ground bonds, inertia relief.
    Free,
}

static NEXT_STAMP: AtomicU64 = AtomicU64::new(1);

fn next_stamp() -> u64 {
    NEXT_STAMP.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Debug)]
pub struct StressGraph {
    nodes: Vec<Node>,
    alive: Vec<bool>,
    /// Ascending `id`.
    bonds: Vec<GraphBond>,
    node_of_block: Vec<Option<u32>>,
    scales: Scales,
    /// Ascending key; summed in this order.
    loads: Vec<(LoadKey, Load)>,
    /// Changes on every edit; a solver compares it to know whether it is in sync.
    stamp: u64,
}

impl StressGraph {
    /// Graph of the present blocks with `!gone[block]` and the intact bonds between them.
    pub fn build(structure: &Structure, state: &StructureState, gone: &[bool]) -> Self {
        let mut graph = Self::build_unscaled(structure, state, gone);
        graph.scales = graph.blast_scales();
        graph
    }

    /// [`Self::build`] with given scales (a reference built fresh but solved in the metric of an
    /// edited graph).
    pub fn build_with_scales(
        structure: &Structure,
        state: &StructureState,
        gone: &[bool],
        scales: Scales,
    ) -> Self {
        let mut graph = Self::build_unscaled(structure, state, gone);
        graph.scales = scales;
        graph
    }

    fn build_unscaled(structure: &Structure, state: &StructureState, gone: &[bool]) -> Self {
        let blocks = structure.blocks();
        assert_eq!(
            gone.len(),
            blocks.len(),
            "gone mask length must equal the block count"
        );
        let mut nodes = Vec::new();
        let mut node_of_block = vec![None; blocks.len()];
        for (i, block) in blocks.iter().enumerate() {
            if !state.present(i as u32) || gone[i] {
                continue;
            }
            let mass = f64::from(block.mass);
            let side = 2.0 * block.half_extents.as_dvec3();
            node_of_block[i] = Some(nodes.len() as u32);
            nodes.push(Node {
                block: i as u32,
                mass,
                com: block.center.as_dvec3(),
                inertia: mass * side.length_squared() / 18.0,
            });
        }
        let mut bonds = Vec::new();
        for (id, bond) in structure.bonds().iter().enumerate() {
            if !state.intact(id as u32) {
                continue;
            }
            let Some(a) = node_of_block[bond.a as usize] else {
                continue;
            };
            let b = match bond.b {
                BondEnd::Ground => None,
                BondEnd::Block(block) => match node_of_block[block as usize] {
                    Some(node) => Some(node),
                    None => continue,
                },
            };
            let contact = &bond.contact;
            let centroid = contact.anchor.as_dvec3();
            let axis = usize::from(contact.normal_axis);
            let mut normal = DVec3::ZERO;
            normal[axis] = if centroid[axis] >= nodes[a as usize].com[axis] {
                1.0
            } else {
                -1.0
            };
            bonds.push(GraphBond {
                id: id as u32,
                kind: bond.kind,
                a,
                b,
                centroid,
                normal_axis: contact.normal_axis,
                normal,
                size: contact.size.as_dvec2(),
                area: f64::from(contact.area),
            });
        }
        let alive = vec![true; nodes.len()];
        Self {
            nodes,
            alive,
            bonds,
            node_of_block,
            scales: Scales {
                mass: 1.0,
                length: 1.0,
            },
            loads: Vec::new(),
            stamp: next_stamp(),
        }
    }

    /// Blast `prepare` with `centerBonds = false`: length = mean `|c - x|` over bond ends with mass,
    /// mass = geometric mean of the node masses.
    fn blast_scales(&self) -> Scales {
        let (mut length, mut ends) = (0.0, 0u64);
        for bond in &self.bonds {
            length += (bond.centroid - self.nodes[bond.a as usize].com).length();
            ends += 1;
            if let Some(b) = bond.b {
                length += (bond.centroid - self.nodes[b as usize].com).length();
                ends += 1;
            }
        }
        let (mut log_mass, mut massive) = (0.0, 0u64);
        for node in &self.nodes {
            if node.mass > 0.0 {
                log_mass += node.mass.ln();
                massive += 1;
            }
        }
        Scales {
            mass: if massive > 0 {
                (log_mass / massive as f64).exp()
            } else {
                1.0
            },
            length: if ends > 0 { length / ends as f64 } else { 1.0 },
        }
    }

    /// Every node index, dead ones included.
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_alive(&self, node: u32) -> bool {
        self.alive[node as usize]
    }

    /// Intact bonds in ascending structure-bond id.
    pub fn bonds(&self) -> &[GraphBond] {
        &self.bonds
    }

    /// Position of structure bond `id` in [`Self::bonds`].
    pub fn bond_index(&self, id: u32) -> Option<usize> {
        self.bonds.binary_search_by_key(&id, |b| b.id).ok()
    }

    /// Live node of `block`.
    pub fn node_of_block(&self, block: u32) -> Option<u32> {
        let node = self.node_of_block.get(block as usize).copied().flatten()?;
        self.alive[node as usize].then_some(node)
    }

    pub fn block_of_node(&self, node: u32) -> u32 {
        self.nodes[node as usize].block
    }

    pub fn scales(&self) -> Scales {
        self.scales
    }

    pub fn stamp(&self) -> u64 {
        self.stamp
    }

    /// Loads in ascending key.
    pub fn loads(&self) -> &[(LoadKey, Load)] {
        &self.loads
    }

    /// Removes bond `id`; false if it is not in the graph.
    pub fn remove_bond(&mut self, id: u32) -> bool {
        let Some(index) = self.bond_index(id) else {
            return false;
        };
        self.bonds.remove(index);
        self.stamp = next_stamp();
        true
    }

    /// Removes every live node of `nodes` with its bonds and loads in one pass (the state of
    /// [`Self::remove_node`] on each); the number removed.
    pub fn remove_nodes(&mut self, nodes: &[u32]) -> usize {
        let mut dead = vec![false; self.nodes.len()];
        let mut removed = 0;
        for &node in nodes {
            if self.alive[node as usize] {
                self.alive[node as usize] = false;
                dead[node as usize] = true;
                removed += 1;
            }
        }
        if removed > 0 {
            self.bonds
                .retain(|b| !dead[b.a as usize] && b.b.is_none_or(|n| !dead[n as usize]));
            self.loads.retain(|(key, _)| !dead[key.node as usize]);
            self.stamp = next_stamp();
        }
        removed
    }

    /// Removes `node`, its bonds and its loads; false if it is already dead.
    pub fn remove_node(&mut self, node: u32) -> bool {
        if !self.alive[node as usize] {
            return false;
        }
        self.alive[node as usize] = false;
        self.bonds.retain(|b| b.a != node && b.b != Some(node));
        self.loads.retain(|(key, _)| key.node != node);
        self.stamp = next_stamp();
        true
    }

    /// Sets the load of `key`: `force` applied at `at` plus a free `torque`. Stored as force and
    /// torque about the node's centre of mass. Ignored for a dead node.
    pub fn set_load(&mut self, key: LoadKey, force: DVec3, torque: DVec3, at: DVec3) {
        if !self.alive[key.node as usize] {
            return;
        }
        let com = self.nodes[key.node as usize].com;
        let load = Load {
            force,
            torque: torque + (at - com).cross(force),
        };
        match self.loads.binary_search_by(|(k, _)| k.cmp(&key)) {
            Ok(i) => self.loads[i].1 = load,
            Err(i) => self.loads.insert(i, (key, load)),
        }
        self.stamp = next_stamp();
    }

    pub fn clear_load(&mut self, key: LoadKey) -> bool {
        let Ok(i) = self.loads.binary_search_by(|(k, _)| k.cmp(&key)) else {
            return false;
        };
        self.loads.remove(i);
        self.stamp = next_stamp();
        true
    }

    /// Drops every [`LoadSource::Transient`] load.
    pub fn clear_transient(&mut self) {
        let before = self.loads.len();
        self.loads
            .retain(|(key, _)| !matches!(key.source, LoadSource::Transient(_)));
        if self.loads.len() != before {
            self.stamp = next_stamp();
        }
    }

    /// Weight `m g` (down, at the centre of mass) on every live node, source [`LoadSource::Gravity`].
    pub fn add_gravity(&mut self) {
        for node in 0..self.nodes.len() as u32 {
            if self.alive[node as usize] {
                let n = self.nodes[node as usize];
                self.set_load(
                    LoadKey {
                        node,
                        source: LoadSource::Gravity,
                    },
                    DVec3::new(0.0, -n.mass * structure::G, 0.0),
                    DVec3::ZERO,
                    n.com,
                );
            }
        }
    }

    /// Total load per node index (dead nodes zero), summed in key order.
    pub fn node_loads(&self) -> Vec<Load> {
        let mut out = vec![Load::default(); self.nodes.len()];
        for (key, load) in &self.loads {
            let total = &mut out[key.node as usize];
            total.force += load.force;
            total.torque += load.torque;
        }
        out
    }

    /// Impact class of a hit on `node`: anchored iff the node owns an intact ground bond.
    pub fn impact_class(&self, node: u32) -> ImpactClass {
        if self.bonds.iter().any(|b| b.a == node && b.b.is_none()) {
            ImpactClass::Anchored
        } else {
            ImpactClass::Free
        }
    }

    /// Hop distance from the nearest of `sources` over block-block bonds (`u32::MAX` unreached).
    pub fn hops(&self, sources: &[u32]) -> Vec<u32> {
        let n = self.nodes.len();
        let mut offsets = vec![0usize; n + 1];
        for bond in &self.bonds {
            if let Some(b) = bond.b {
                offsets[bond.a as usize + 1] += 1;
                offsets[b as usize + 1] += 1;
            }
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut cursor = offsets.clone();
        let mut adjacent = vec![0u32; offsets[n]];
        for bond in &self.bonds {
            if let Some(b) = bond.b {
                adjacent[cursor[bond.a as usize]] = b;
                cursor[bond.a as usize] += 1;
                adjacent[cursor[b as usize]] = bond.a;
                cursor[b as usize] += 1;
            }
        }
        let mut hop = vec![u32::MAX; n];
        let mut sorted: Vec<u32> = sources
            .iter()
            .copied()
            .filter(|&s| self.alive[s as usize])
            .collect();
        sorted.sort_unstable();
        sorted.dedup();
        let mut queue = std::collections::VecDeque::new();
        for &s in &sorted {
            hop[s as usize] = 0;
            queue.push_back(s);
        }
        while let Some(u) = queue.pop_front() {
            for &v in &adjacent[offsets[u as usize]..offsets[u as usize + 1]] {
                if hop[v as usize] == u32::MAX {
                    hop[v as usize] = hop[u as usize] + 1;
                    queue.push_back(v);
                }
            }
        }
        hop
    }

    /// The nodes within `k` hops of `hit_nodes` and the bonds with both ends among them; ground
    /// bonds of those nodes only when `anchored`. Nodes renumbered in ascending order, scales
    /// inherited, no loads.
    pub fn subgraph(&self, hit_nodes: &[u32], k: u32, anchored: bool) -> StressGraph {
        let hop = self.hops(hit_nodes);
        let mut new_index = vec![None; self.nodes.len()];
        let mut nodes = Vec::new();
        let mut node_of_block = vec![None; self.node_of_block.len()];
        for (i, node) in self.nodes.iter().enumerate() {
            if self.alive[i] && hop[i] <= k {
                new_index[i] = Some(nodes.len() as u32);
                node_of_block[node.block as usize] = Some(nodes.len() as u32);
                nodes.push(*node);
            }
        }
        let bonds = self
            .bonds
            .iter()
            .filter_map(|bond| {
                let a = new_index[bond.a as usize]?;
                let b = match bond.b {
                    Some(b) => Some(new_index[b as usize]?),
                    None if anchored => None,
                    None => return None,
                };
                Some(GraphBond { a, b, ..*bond })
            })
            .collect();
        let alive = vec![true; nodes.len()];
        StressGraph {
            nodes,
            alive,
            bonds,
            node_of_block,
            scales: self.scales,
            loads: Vec::new(),
            stamp: next_stamp(),
        }
    }

    /// Same live nodes (by block), bonds and loads (by block) as `other`; scales and stamps aside.
    pub fn same_content(&self, other: &StressGraph) -> bool {
        let live = |g: &StressGraph| -> Vec<Node> {
            (0..g.nodes.len())
                .filter(|&i| g.alive[i])
                .map(|i| g.nodes[i])
                .collect()
        };
        let block = |g: &StressGraph, node: u32| g.nodes[node as usize].block;
        let bonds = |g: &StressGraph| -> Vec<(GraphBond, u32, Option<u32>)> {
            g.bonds
                .iter()
                .map(|b| (*b, block(g, b.a), b.b.map(|n| block(g, n))))
                .map(|(b, ba, bb)| {
                    let bond = GraphBond { a: 0, b: None, ..b };
                    (bond, ba, bb)
                })
                .collect()
        };
        let loads = |g: &StressGraph| -> Vec<(u32, LoadSource, Load)> {
            g.loads
                .iter()
                .map(|(k, l)| (block(g, k.node), k.source, *l))
                .collect()
        };
        live(self) == live(other) && bonds(self) == bonds(other) && loads(self) == loads(other)
    }
}
