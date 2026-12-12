//! The named scenes of the calibration probe and of the scene gates (S1b, S1c): s1 (a slab must
//! fail by weight), s3 (redundancy), s4 (aimed undermine).

use super::{Member, grid_column, t};
use stress::{BondLimits, BondStress, GraphBond, Mode, StressGraph};
use structure::{BlockKind, Structure};

#[derive(Clone, Copy, Debug)]
pub enum Check {
    /// At least one bond of the slab of bay (i, j) on `level` over fatal.
    SlabFails { level: u32 },
    /// No bond over fatal.
    Holds,
    /// Bonds over fatal exist and their tipping offset ([`tip_sign`] x X offset, averaged) points
    /// to the undermined side (`side`) from the centroid of the remaining ground bonds, and not
    /// beyond [`LEAN_SLACK`] to the far side from the centre of mass: the structure loses support
    /// on the undermined side (or its far-side ties lift), so it leans that way. (A 2x2-bay tower
    /// without its +x row hinges on its middle row, under the centre of mass.)
    Leans { side: f64 },
}

/// m: half a column; a failing set centred on the centre of mass is the hinge line.
pub const LEAN_SLACK: f64 = 0.5;

#[derive(Clone, Debug)]
pub enum Removal {
    /// (level, i, j) grid columns.
    Columns(Vec<(u32, usize, usize)>),
    /// Every level-0 column on the X-max (`side` > 0) or X-min edge row.
    GroundRow { side: f64 },
}

pub struct Scene {
    pub name: &'static str,
    pub member: Member,
    pub remove: Removal,
    pub check: Check,
}

/// s1 (a slab must fail by weight), s3 (redundancy), s4 (aimed undermine: the core verb, both
/// sides of two towers).
pub fn scenes() -> Vec<Scene> {
    let row = |name, member, side| Scene {
        name,
        member,
        remove: Removal::GroundRow { side },
        check: Check::Leans { side },
    };
    vec![
        Scene {
            name: "s1_t6x2x2_L1",
            member: t(6, 2),
            remove: Removal::Columns(vec![(1, 0, 0), (1, 1, 0)]),
            check: Check::SlabFails { level: 1 },
        },
        Scene {
            name: "s1_t30x2x2_L15",
            member: t(30, 2),
            remove: Removal::Columns(vec![(15, 0, 0), (15, 1, 0)]),
            check: Check::SlabFails { level: 15 },
        },
        Scene {
            name: "s3_t30x2x2_interior",
            member: t(30, 2),
            remove: Removal::Columns(vec![(0, 1, 1)]),
            check: Check::Holds,
        },
        row("s4_t30x2x2_+x", t(30, 2), 1.0),
        row("s4_t30x2x2_-x", t(30, 2), -1.0),
        row("s4_s42b759_+x", Member::Seed42(759), 1.0),
        row("s4_s42b759_-x", Member::Seed42(759), -1.0),
    ]
}

/// Blocks a removal takes out.
pub fn removed_blocks(s: &Structure, removal: &Removal) -> Vec<u32> {
    match removal {
        Removal::Columns(columns) => columns
            .iter()
            .map(|&(level, i, j)| grid_column(s, level, i, j))
            .collect(),
        Removal::GroundRow { side } => ground_row(s, *side),
    }
}

/// Level-0 columns on the X-max (`side` > 0) or X-min edge row.
pub fn ground_row(s: &Structure, side: f64) -> Vec<u32> {
    let columns: Vec<(u32, f32)> = s
        .blocks()
        .iter()
        .enumerate()
        .filter(|(_, b)| b.kind == BlockKind::Column && b.level == 0)
        .map(|(i, b)| (i as u32, b.center.x))
        .collect();
    let edge = columns
        .iter()
        .map(|&(_, x)| x * side as f32)
        .fold(f32::NEG_INFINITY, f32::max);
    let row: Vec<u32> = columns
        .iter()
        .filter(|&&(_, x)| (x * side as f32 - edge).abs() < 1e-3)
        .map(|&(i, _)| i)
        .collect();
    assert!(!row.is_empty(), "GATE BROKEN: no level-0 column row");
    row
}

/// Removes `blocks` and then every node no longer connected to the ground (it would leave as an
/// island); returns the removed node count.
pub fn undermine(graph: &mut StressGraph, blocks: &[u32]) -> Vec<u32> {
    let mut removed = Vec::new();
    for &block in blocks {
        let node = graph
            .node_of_block(block)
            .expect("GATE BROKEN: block is not a live node");
        graph.remove_node(node);
        removed.push(node);
    }
    let grounded: Vec<u32> = graph
        .bonds()
        .iter()
        .filter(|b| b.b.is_none())
        .map(|b| b.a)
        .collect();
    let hops = graph.hops(&grounded);
    for node in 0..graph.node_count() as u32 {
        if graph.is_alive(node) && hops[node as usize] == u32::MAX {
            graph.remove_node(node);
            removed.push(node);
        }
    }
    removed
}

/// X of the centre of mass of the live nodes.
pub fn com_x(graph: &StressGraph) -> f64 {
    let (mass, moment) = (0..graph.node_count())
        .filter(|&i| graph.is_alive(i as u32))
        .map(|i| graph.nodes()[i])
        .fold((0.0, 0.0), |(m, mx), n| (m + n.mass, mx + n.mass * n.com.x));
    moment / mass
}

/// Mean X of the ground bonds.
pub fn support_x(graph: &StressGraph) -> f64 {
    let xs: Vec<f64> = graph
        .bonds()
        .iter()
        .filter(|b| b.b.is_none())
        .map(|b| b.centroid.x)
        .collect();
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// Tipping sign of an over-fatal bond: -1 for a bond with a vertical normal (ground, stacked
/// blocks) whose governing mode is tension, an uplift tie (the structure lifts there); +1 for the
/// others (the structure loses support there).
pub fn tip_sign(bond: &GraphBond, stress: &BondStress, limits: &BondLimits) -> f64 {
    let ratio = |m: Mode| stress.get(m) / limits.get(m).fatal;
    let governing = Mode::ALL
        .into_iter()
        .max_by(|a, b| ratio(*a).total_cmp(&ratio(*b)))
        .expect("three modes");
    if bond.normal_axis == 1 && governing == Mode::Tension {
        -1.0
    } else {
        1.0
    }
}

/// The lean of a failing set: the over-fatal count and the mean tipping offset of the over-fatal
/// bonds from the centre of mass and from the support centroid.
#[derive(Clone, Copy, Debug, Default)]
pub struct Lean {
    pub over: usize,
    pub from_com: f64,
    pub from_support: f64,
}

impl Lean {
    pub fn of<'a>(
        bonds: impl Iterator<Item = (&'a GraphBond, BondStress, &'a BondLimits)>,
        com_x: f64,
        support_x: f64,
    ) -> Self {
        let mut lean = Lean::default();
        for (bond, stress, limits) in bonds {
            if limits.over_fatal(&stress) {
                let sign = tip_sign(bond, &stress, limits);
                lean.over += 1;
                lean.from_com += sign * (bond.centroid.x - com_x);
                lean.from_support += sign * (bond.centroid.x - support_x);
            }
        }
        if lean.over > 0 {
            lean.from_com /= lean.over as f64;
            lean.from_support /= lean.over as f64;
        }
        lean
    }

    /// [`Check::Leans`] towards `side`.
    pub fn towards(&self, side: f64) -> bool {
        self.over > 0 && self.from_support * side > 0.0 && self.from_com * side >= -LEAN_SLACK
    }
}
