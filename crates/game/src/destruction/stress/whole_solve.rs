//! The whole-body solve of one island (`whole`), run off the main thread. A picked set starts a
//! task on `AsyncComputeTaskPool` in the tick it was picked, from that tick's bonds, health and
//! loads, and is taken at a fixed due step: `max(whole_body.solve_ticks, ceil(bonds /
//! whole_body.bonds_per_tick))` steps later, waited for if it is late. Its result is a pure function
//! of its input, so every break lands at the same step on any machine and thread count. While a
//! solve of an island is in flight, the island is no candidate.
//!
//! - **Contact capacity**: a contact zone passes at most the force its bonds carry before it
//!   crushes. Per block that carries contact forces (landings, held contacts, a released hinge),
//!   the capacity is `whole_body.crush_factor` × Σ over its intact bonds of `limit_scale` × fatal
//!   compression × area × health. A block whose contact force is over it crushes: its forces are
//!   scaled down to the capacity, all its bonds break, and the rest of the reaction stays in the
//!   body's momentum (the free-body solve relieves it by inertia). So a hit that would stop a
//!   falling part at one point crushes that point and loads the body only with what the point
//!   passes, and the body bends at the hit instead of shattering from the contact out.
//! - **Decision**: the other bonds break when one mode on their remaining area reaches
//!   `limit_scale` × their fatal limit and their ratio is at least `whole_body.break_band` of the
//!   largest ratio outside the crushed blocks (`BreakCause::IslandBody`). In the solve of a
//!   landing tick, a section cut (`whole_body.section`, `stress::SectionRule`) also breaks every
//!   bond crossing the storey section of the island's bending hump, so the island folds there
//!   instead of keeping the partial breaks of its worst bonds. At the due step only the bonds
//!   still intact between two blocks of the island break.

use super::impacts::Body;
use super::whole::{Snapshot, StressWhole, WholeSolve};
use super::{BuildingStress, StressStats};
use crate::destruction::damage::{Advance, BreakCause, Building, BuildingDamage, LogEntry};
use bevy::math::DVec3;
use bevy::tasks::{AsyncComputeTaskPool, Task, block_on, futures::check_ready};
use std::collections::BTreeMap;
use std::sync::Arc;
use stress::{
    AngLin6, BondLimits, DirectSolver, LoadKey, LoadSource, Mode, SectionRule, StressConfig,
    StressGraph, stress_of,
};
use structure::{Structure, StructureState};

/// What one solve reads, copied from the tick it was picked in.
struct Input {
    structure: Arc<Structure>,
    state: StructureState,
    gone: Vec<bool>,
    health: Vec<f64>,
    limits: Arc<[BondLimits]>,
    set: Snapshot,
    stiffness: bool,
    limit_scale: f64,
    break_band: f64,
    crush_factor: f64,
    section: SectionRule,
    record: bool,
    /// The step the solve started at and its due step.
    started: u64,
    due: u64,
}

/// What a solve found.
pub(super) struct Outcome {
    set: Snapshot,
    /// Bonds to break: id, mode, ratio (crushed blocks' bonds first, then the decision's).
    broken: Vec<(u32, Mode, f64)>,
    crushed: Vec<u32>,
    /// Σ |contact force| passed after the capacity, N.
    passed: f64,
    started: u64,
    due: u64,
    blocks: usize,
    bonds: usize,
    peak: Option<(u32, f64)>,
    max_bond_force: f64,
    level_peaks: Vec<f64>,
    ms: f64,
}

/// A solve in flight.
pub struct WholeTask {
    task: Task<Outcome>,
    due: u64,
    /// Ticks it was kept past its due step while the island waited for a detach.
    held: u64,
}

/// The contact capacity of every node with contact forces: node -> (Σ force, capacity).
fn capacities(
    graph: &StressGraph,
    contacts: &[(u32, DVec3, DVec3)],
    health: &[f64],
    limits: &[BondLimits],
    factor: f64,
) -> BTreeMap<u32, (DVec3, f64)> {
    let mut zones: BTreeMap<u32, (DVec3, f64)> = BTreeMap::new();
    for &(block, force, _) in contacts {
        if let Some(node) = graph.node_of_block(block) {
            zones.entry(node).or_default().0 += force;
        }
    }
    for bond in graph.bonds() {
        let carry = factor
            * limits[bond.id as usize].compression.fatal
            * bond.area
            * health[bond.id as usize];
        for node in [Some(bond.a), bond.b].into_iter().flatten() {
            if let Some(zone) = zones.get_mut(&node) {
                zone.1 += carry;
            }
        }
    }
    zones
}

fn run(input: Input) -> Outcome {
    let start = std::time::Instant::now();
    let Input {
        structure,
        state,
        gone,
        health,
        limits,
        set,
        stiffness,
        limit_scale,
        break_band,
        crush_factor,
        section,
        record,
        started,
        due,
    } = input;
    let mut graph = StressGraph::build(&structure, &state, &gone);
    let blocks = (0..graph.node_count() as u32)
        .filter(|&n| graph.is_alive(n))
        .count();
    let bonds = graph.bonds().len();
    let mut out = Outcome {
        set,
        broken: Vec::new(),
        crushed: Vec::new(),
        passed: 0.0,
        started,
        due,
        blocks,
        bonds,
        peak: None,
        max_bond_force: 0.0,
        level_peaks: Vec::new(),
        ms: 0.0,
    };
    if bonds == 0 {
        return out;
    }
    let zones = capacities(
        &graph,
        &out.set.contacts,
        &health,
        &limits,
        crush_factor * limit_scale,
    );
    // Node -> the share of its contact force it passes (crushed nodes only).
    let crushed: BTreeMap<u32, f64> = zones
        .iter()
        .filter(|(_, (force, capacity))| force.length() > *capacity)
        .map(|(&node, (force, capacity))| (node, capacity / force.length()))
        .collect();
    let mut source = 0u64;
    let mut key = |node| {
        source += 1;
        LoadKey {
            node,
            source: LoadSource::Transient(source),
        }
    };
    for &(block, force, torque) in &out.set.inertial {
        if let Some(node) = graph.node_of_block(block) {
            let at = graph.nodes()[node as usize].com;
            graph.set_load(key(node), force, torque, at);
        }
    }
    for &(block, force, at) in &out.set.contacts {
        if let Some(node) = graph.node_of_block(block) {
            let force = force * crushed.get(&node).copied().unwrap_or(1.0);
            out.passed += force.length();
            graph.set_load(key(node), force, DVec3::ZERO, at);
        }
    }
    let mut solver = DirectSolver::new(stiffness);
    solver.solve(&graph);
    let mut decided: Vec<(u32, Mode, f64)> = Vec::new();
    // Bonds between two blocks outside the crushed ones: id, mode, ratio and the levels of
    // their ends (lower, upper).
    let mut rated: Vec<(u32, Mode, f64, u32, u32)> = Vec::new();
    for (bond, value) in graph.bonds().iter().zip(solver.impulses_f64()) {
        let on =
            stress_of(bond, &AngLin6::from_array(*value)).on_remaining(health[bond.id as usize]);
        let limit = &limits[bond.id as usize];
        let (mode, ratio) = Mode::ALL
            .iter()
            .map(|&m| (m, on.get(m) / (limit.get(m).fatal * limit_scale)))
            .fold((Mode::Compression, f64::NEG_INFINITY), |acc, x| {
                if x.1 > acc.1 { x } else { acc }
            });
        out.max_bond_force = out
            .max_bond_force
            .max(DVec3::new(value[3], value[4], value[5]).length());
        if record {
            let level = |n: u32| structure.blocks()[graph.block_of_node(n) as usize].level as usize;
            let at = bond
                .b
                .map_or(level(bond.a), |n| level(bond.a).min(level(n)));
            if out.level_peaks.len() <= at {
                out.level_peaks.resize(at + 1, 0.0);
            }
            out.level_peaks[at] = out.level_peaks[at].max(ratio);
        }
        let in_crushed = [Some(bond.a), bond.b]
            .into_iter()
            .flatten()
            .any(|n| crushed.contains_key(&n));
        if in_crushed {
            out.broken.push((bond.id, Mode::Compression, f64::INFINITY));
            continue;
        }
        if out.peak.is_none_or(|p| ratio > p.1) {
            out.peak = Some((bond.id, ratio));
        }
        if let Some(other) = bond.b {
            let level = |n: u32| structure.blocks()[graph.block_of_node(n) as usize].level;
            let (x, y) = (level(bond.a), level(other));
            rated.push((bond.id, mode, ratio, x.min(y), x.max(y)));
        }
        if ratio >= 1.0 {
            decided.push((bond.id, mode, ratio));
        }
    }
    // Failure starts where the solution is worst outside the crushed blocks (module docs).
    let floor = out.peak.map_or(f64::INFINITY, |p| p.1 * break_band);
    out.broken
        .extend(decided.into_iter().filter(|b| b.2 >= floor));
    let cuts = if out.set.landing {
        section_cuts(&rated, section)
    } else {
        Vec::new()
    };
    if !cuts.is_empty() {
        let taken: std::collections::BTreeSet<u32> = out.broken.iter().map(|b| b.0).collect();
        out.broken.extend(
            rated
                .iter()
                .filter(|r| !taken.contains(&r.0) && cuts.iter().any(|&l| r.3 <= l && l < r.4))
                .map(|r| (r.0, r.1, r.2)),
        );
    }
    out.crushed = crushed.keys().map(|&n| graph.block_of_node(n)).collect();
    out.ms = start.elapsed().as_secs_f64() * 1e3;
    out
}

/// The storey section a decision cuts (`stress::SectionRule`): section `l` lies between levels
/// `l` and `l + 1` and is crossed by the bonds of `rated` (id, mode, ratio, lower and upper level)
/// with `lower <= l < upper`.
fn section_cuts(rated: &[(u32, Mode, f64, u32, u32)], rule: SectionRule) -> Vec<u32> {
    if rule == SectionRule::Off {
        return Vec::new();
    }
    let mut peaks: BTreeMap<u32, f64> = BTreeMap::new();
    for &(_, _, ratio, lower, upper) in rated {
        for l in lower..upper {
            let p = peaks.entry(l).or_insert(f64::NEG_INFINITY);
            *p = p.max(ratio);
        }
    }
    let peak = |l: u32| peaks.get(&l).copied();
    // The largest interior local maximum over 1 (ties: the lowest section).
    peaks
        .iter()
        .filter(|&(&l, &p)| {
            p >= 1.0
                && l > 0
                && peak(l - 1).is_some_and(|q| p >= q)
                && peak(l + 1).is_some_and(|q| p >= q)
        })
        .max_by(|x, y| x.1.total_cmp(y.1).then(y.0.cmp(x.0)))
        .map(|(&l, _)| vec![l])
        .unwrap_or_default()
}

/// Starts the solve of `set` on the island's blocks and intact bonds as they are now (module
/// docs).
#[expect(
    clippy::too_many_arguments,
    reason = "a solve copies the tick, the building's state, the island, its loads and the rule"
)]
pub(super) fn spawn(
    step: u64,
    damage: &BuildingDamage,
    stress: &BuildingStress,
    b: &Building,
    body: Body,
    set: Snapshot,
    cfg: &StressConfig,
    record: bool,
) -> WholeTask {
    let structure = Arc::clone(&b.structure);
    let gone: Vec<bool> = (0u32..structure.blocks().len() as u32)
        .map(|block| !body.holds(damage, stress, block))
        .collect();
    // The island's bonds: those with both ends present and not gone.
    let bonds = (0u32..)
        .zip(structure.bonds())
        .filter(|(id, bond)| {
            damage.state.intact(*id)
                && !gone[bond.a as usize]
                && matches!(bond.b, structure::BondEnd::Block(o) if !gone[o as usize])
        })
        .count() as u64;
    let w = &cfg.whole_body;
    let ticks = u64::from(w.solve_ticks).max(bonds.div_ceil(w.bonds_per_tick.max(1)));
    let input = Input {
        structure,
        state: damage.state.clone(),
        gone,
        health: stress.health.clone(),
        limits: Arc::clone(&stress.rest.limits),
        set,
        stiffness: cfg.variant.stiffness_weighted(),
        limit_scale: w.limit_scale,
        break_band: w.break_band,
        crush_factor: w.crush_factor,
        section: w.section,
        record,
        started: step,
        due: step + ticks,
    };
    let due = input.due;
    let task = AsyncComputeTaskPool::get().spawn(async move { run(input) });
    WholeTask { task, due, held: 0 }
}

/// Takes the solve if it is due at `step` (waiting for it if it is late); a due solve of an
/// island that waits for a detach (`waiting`) is kept one more tick.
pub(super) fn join(
    mut task: WholeTask,
    step: u64,
    waiting: bool,
    stats: &mut StressStats,
) -> Result<(Outcome, u64), WholeTask> {
    if step < task.due {
        return Err(task);
    }
    if waiting {
        task.held += 1;
        return Err(task);
    }
    let WholeTask { mut task, held, .. } = task;
    let outcome = match check_ready(&mut task) {
        Some(outcome) => outcome,
        None => {
            stats.whole_late += 1;
            block_on(task)
        }
    };
    Ok((outcome, held))
}

/// Breaks what a taken solve decided, on the bonds still intact between two blocks of the island
/// (module docs). Returns the bonds broken.
#[expect(
    clippy::too_many_arguments,
    reason = "a solve's outcome writes the tick, the building's state, the counters and the recorder"
)]
pub(super) fn apply(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    stress: &mut BuildingStress,
    stats: &mut StressStats,
    recorder: Option<&mut StressWhole>,
    b: &Building,
    body: Body,
    (outcome, held): (Outcome, u64),
) -> usize {
    let structure = &*b.structure;
    let step = ctx.step.get();
    let mut broken = Vec::new();
    for &(id, mode, ratio) in &outcome.broken {
        let bond = &structure.bonds()[id as usize];
        let both = match bond.b {
            structure::BondEnd::Block(o) => {
                body.holds(damage, stress, bond.a) && body.holds(damage, stress, o)
            }
            structure::BondEnd::Ground => false,
        };
        if !both || !damage.state.intact(id) {
            continue;
        }
        stress.health[id as usize] = 0.0;
        damage.state.break_bond(id);
        broken.push(id);
        ctx.log.0.push(LogEntry::BondBroken {
            step,
            building: b.id,
            bond: id,
            mode,
            cause: BreakCause::IslandBody,
            ratio_bits: ratio.to_bits(),
        });
    }
    stats.whole_solves += 1;
    stats.whole_bonds_broken += broken.len() as u64;
    stats.whole_crushed += outcome.crushed.len() as u64;
    stats.bonds_broken += broken.len() as u64;
    if let Some(rec) = recorder {
        let set = &outcome.set;
        rec.0.push(WholeSolve {
            step,
            building: b.id,
            island: set.island,
            loads_step: set.step,
            blocks: outcome.blocks,
            bonds: outcome.bonds,
            impact: set.impact,
            broken: broken.clone(),
            crushed: outcome.crushed.clone(),
            passed: outcome.passed,
            started: outcome.started,
            due: outcome.due,
            held,
            peak: outcome.peak,
            max_bond_force: outcome.max_bond_force,
            level_peaks: outcome.level_peaks,
            contact_load: set.contact_load,
            inertial_load: set.inertial.iter().map(|i| i.1.length()).sum(),
            starts: set.starts,
            held_points: set.held_points,
            held_load: set.held_load,
            weight: set.weight,
            hits: set.hits,
            scale: set.scale,
            inertial_net: set.inertial_net,
            ms: outcome.ms,
        });
    }
    broken.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::shipped_text;
    use crate::proving_ground::building::tower_building;
    use bevy::prelude::{Entity, Vec2};
    use stress::ModeLimits;
    use structure::{BlockKind, StructureConfig};

    /// The solve of a free t4x1x1 above its ground floor stopped by one force on a level-1 column
    /// (the d'Alembert loads balance it), with that column's contact capacity `capacity` and the
    /// column's graph node.
    fn stopped(force_over_capacity: f64) -> (Outcome, f64, u32, StressGraph) {
        let cfg = StructureConfig::from_ron_str(&shipped_text("world/structure.ron")).unwrap();
        let b = tower_building(
            4,
            (1, 1),
            3.6,
            0.0,
            cfg.bay_span,
            cfg.column.width,
            Vec2::ZERO,
        );
        let s = Arc::new(structure::generate(&b, &cfg).unwrap());
        let state = s.intact_state();
        let gone: Vec<bool> = s.blocks().iter().map(|b| b.level == 0).collect();
        let graph = StressGraph::build(&s, &state, &gone);
        let mode = |fatal: f64| ModeLimits {
            elastic: 0.8 * fatal,
            fatal,
        };
        let limits: Arc<[BondLimits]> = vec![
            BondLimits {
                compression: mode(4.0e7),
                tension: mode(4.0e6),
                shear: mode(4.0e6),
            };
            s.bonds().len()
        ]
        .into();
        let health = vec![1.0; s.bonds().len()];
        let (limit_scale, crush_factor) = (4.0, 1.0);
        let column = s
            .blocks()
            .iter()
            .position(|b| b.level == 1 && b.kind == BlockKind::Column)
            .expect("a level-1 column") as u32;
        let node = graph
            .node_of_block(column)
            .expect("the column is in the island");
        // The capacity by its definition (module docs), from the bonds at the node.
        let capacity: f64 = graph
            .bonds()
            .iter()
            .filter(|bond| bond.a == node || bond.b == Some(node))
            .map(|bond| {
                crush_factor
                    * limit_scale
                    * limits[bond.id as usize].compression.fatal
                    * bond.area
                    * health[bond.id as usize]
            })
            .sum();
        assert!(capacity > 0.0, "GATE BROKEN: the column has no bonds");
        let force = DVec3::Y * force_over_capacity * capacity;
        let mass: f64 = graph.nodes().iter().map(|n| n.mass).sum();
        let inertial = (0..graph.node_count() as u32)
            .filter(|&n| graph.is_alive(n))
            .map(|n| {
                let node = &graph.nodes()[n as usize];
                (node.block, -force * node.mass / mass, DVec3::ZERO)
            })
            .collect();
        let at = s.blocks()[column as usize].min().as_dvec3();
        let set = Snapshot {
            island: Entity::from_raw_u32(1).expect("entity"),
            building: 1,
            first_block: 0,
            step: 1,
            inertial,
            contacts: vec![(column, force, at)],
            starts: 1,
            held_points: 0,
            held_load: 0.0,
            weight: 0.0,
            hits: 0,
            scale: 1.0,
            inertial_net: force.length(),
            contact_load: force.length(),
            impact: true,
            landing: true,
        };
        let out = run(Input {
            structure: s,
            state,
            gone,
            health,
            limits,
            set,
            stiffness: true,
            limit_scale,
            break_band: 0.2,
            crush_factor,
            section: SectionRule::Off,
            record: false,
            started: 1,
            due: 2,
        });
        (out, capacity, node, graph)
    }

    /// The contact capacity (S5d): a block whose contact force is over the capacity of its bonds
    /// crushes (every bond at it breaks) and passes exactly its capacity into the body; under it,
    /// the block passes the whole force and nothing crushes.
    #[test]
    fn contact_capacity_crushes_the_block_and_passes_its_capacity() {
        let (over, capacity, node, graph) = stopped(3.0);
        let column = graph.block_of_node(node);
        assert_eq!(over.crushed, vec![column], "the stopped column crushes");
        let broken: std::collections::BTreeSet<u32> = over.broken.iter().map(|b| b.0).collect();
        for bond in graph.bonds() {
            if bond.a == node || bond.b == Some(node) {
                assert!(broken.contains(&bond.id), "bond {} of the column", bond.id);
            }
        }
        assert!(
            (over.passed - capacity).abs() <= 1e-9 * capacity,
            "passed {} N, capacity {capacity} N",
            over.passed
        );
        let (under, capacity, _, _) = stopped(0.5);
        assert!(
            under.crushed.is_empty(),
            "under its capacity nothing crushes"
        );
        assert!(
            (under.passed - 0.5 * capacity).abs() <= 1e-9 * capacity,
            "passed {} N of {} N",
            under.passed,
            0.5 * capacity
        );
    }
}
