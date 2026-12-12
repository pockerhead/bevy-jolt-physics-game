//! Model D impact solves (in `advance_stress`, before the gravity slice): the contact loads of
//! this tick on one building are solved on small subgraphs around their blocks and superposed on
//! the last converged gravity solution.
//!
//! - Each point load is `impulse / dt × impact.force_scale` along the contact's direction into the
//!   building, applied at the point (force and moment about the hit block's centre of mass).
//! - Hit blocks split by class: **anchored** if the block owns a ground bond (its subgraph keeps
//!   the ground bonds, `anchored_hops`), else **free** (inertia relief, `free_hops`): a box on a
//!   tower's upper floors does not load the base. One union subgraph per class, capped at
//!   `max_subgraph_bonds` by keeping the strongest hits; dropped hits are counted.
//! - Each class is solved cold (`impact.variant`) to `impact.tolerance` within
//!   `impact.max_iterations`; an unconverged solve breaks nothing (counted). The total per bond is
//!   the gravity value plus both class solutions; Blast's damage rule decides it. Up to
//!   `max_break_rounds` rounds: broken bonds leave the subgraphs, loads on blocks left without a
//!   bond are dropped, and the rest is solved again. Health losses short of a break come from the
//!   last round.
//! - **Fragments**: the standing blocks whose centre lies within `fragment.radius` of a contact
//!   point (or of a contact's impulse-weighted centre) and that lost a bond this tick. Each leaves at
//!   `min(max_debris_speed, max(0, J - C) / m)` along the contact direction, `J` the scaled impulse
//!   put on the block this tick and `C` what its broken bonds could carry at their fatal stress
//!   over one tick; its pieces add `spread_speed` away from the contact (`fragments`).
//! - **Carry per impactor** (punch-through, `contacts`): each fragment block counts for the
//!   impactor of its nearest contact point; an impactor's carry is the sum of `C` over the distinct
//!   bonds its fragment blocks lost (a bond between two of them counts once), unscaled N·s.
//!
//! **Islands** (`Body::island`): the same solve runs on an island body's blocks and their intact
//! bonds for its hits (its landings go to the whole-body solve, `whole`), in the island's frame
//! (its pose carries the blocks at their structure poses). An island
//! has no ground bond, so every hit is free (inertia relief), and it carries no gravity value: a
//! free body's weight loads no bond. Its breaks are `BreakCause::IslandImpact` and never touch the
//! building's gravity solve.

use super::contacts::ContactLoad;
use super::fragments::FragmentBlock;
use super::{BuildingStress, StressStats};
use crate::destruction::damage::{
    Advance, BlockHome, BreakCause, Building, BuildingDamage, LogEntry,
};
use bevy::math::DVec3;
use bevy::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use stress::{
    AngLin6, Change, GraphBond, ImpactClass, LoadKey, LoadSource, Mode, Solver, Start,
    StressConfig, StressGraph, damaged_health, stress_of,
};
use structure::Frame;

/// One class solve of one round, recorded while the resource exists (gates and probes).
#[derive(Clone, Debug, PartialEq)]
pub struct ImpactSolve {
    pub step: u64,
    pub building: u64,
    /// The island body solved, `None` for the static compound.
    pub island: Option<Entity>,
    pub round: u32,
    pub class: ImpactClass,
    pub hops: u32,
    /// Hit blocks kept in the subgraph, strongest first.
    pub hit_blocks: Vec<u32>,
    pub nodes: usize,
    pub bonds: usize,
    pub iterations: u32,
    pub converged: bool,
    /// Σ |F| of the loads on the subgraph, N.
    pub applied: f64,
    /// Σ |force| over the ground bonds of the solution, N.
    pub ground: f64,
    /// Wall time of the solve, ms (not state).
    pub ms: f64,
}

#[derive(Resource, Clone, Debug, Default)]
pub struct StressImpacts(pub Vec<ImpactSolve>);

/// The point loads on one hit block (structure frame).
struct HitLoad {
    block: u32,
    /// (force N, application point).
    forces: Vec<(DVec3, DVec3)>,
    magnitude: f64,
}

/// The body an impact solve runs on: the building's static compound (`island` `None`, `frame` the
/// structure frame) or one island body (`frame` its pose).
#[derive(Clone, Copy, Debug)]
pub(super) struct Body {
    pub island: Option<Entity>,
    pub frame: Frame,
}

impl Body {
    /// Whether `block` belongs to this body and is not leaving it.
    pub fn holds(&self, damage: &BuildingDamage, stress: &BuildingStress, block: u32) -> bool {
        let home = match self.island {
            None => BlockHome::Static,
            Some(e) => BlockHome::Island(e),
        };
        damage.home[block as usize] == home && !stress.leaving.contains_key(&block)
    }
}

/// What the impacts of one building did this tick.
#[derive(Default)]
pub(super) struct ImpactResult {
    pub broken: usize,
    /// Fragment blocks, ascending.
    pub fragments: Vec<FragmentBlock>,
    /// The carry (N·s) of the bonds broken under each impactor's fragment blocks (module docs).
    pub carry: BTreeMap<Entity, f64>,
}

/// See the module docs. `skip`: blocks already leaving this tick (demolition).
#[expect(
    clippy::too_many_arguments,
    reason = "one body's impact step reads the tick, its state, the config and the recorder"
)]
pub(super) fn apply_impacts(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    stress: &mut BuildingStress,
    stats: &mut StressStats,
    mut recorder: Option<&mut StressImpacts>,
    b: &Building,
    body: Body,
    loads: &[ContactLoad],
    skip: &BTreeSet<u32>,
    cfg: &StressConfig,
) -> ImpactResult {
    let structure = &*b.structure;
    let frame = body.frame;
    let step = ctx.step.get();
    let dt = ctx.fixed.timestep().as_secs_f64();
    let standing = |damage: &BuildingDamage, stress: &BuildingStress, block: u32| {
        body.holds(damage, stress, block) && !skip.contains(&block)
    };
    let mut hits: BTreeMap<u32, HitLoad> = BTreeMap::new();
    for load in loads {
        if !standing(damage, stress, load.block) {
            stats.contacts_on_leaving += 1;
            continue;
        }
        let direction = (frame.rotation.conjugate() * load.direction).as_dvec3();
        let hit = hits.entry(load.block).or_insert_with(|| HitLoad {
            block: load.block,
            forces: Vec::new(),
            magnitude: 0.0,
        });
        for &(point, impulse) in &load.points {
            let scale = if body.island.is_some() {
                cfg.impact.island_force_scale
            } else {
                cfg.impact.force_scale
            };
            let force = direction * (f64::from(impulse) / dt * scale);
            hit.magnitude += force.length();
            hit.forces.push((force, frame.to_local(point).as_dvec3()));
        }
    }
    if hits.is_empty() {
        return ImpactResult::default();
    }
    let gone: Vec<bool> = (0u32..structure.blocks().len() as u32)
        .map(|block| !standing(damage, stress, block))
        .collect();
    let graph = StressGraph::build(structure, &damage.state, &gone);
    let grounded: BTreeSet<u32> = graph
        .bonds()
        .iter()
        .filter(|bond| bond.b.is_none())
        .map(|bond| bond.a)
        .collect();
    // Per class: its hops and the hit blocks with their load magnitude (N).
    type Hits = Vec<(u32, f64)>;
    let mut classes: Vec<(ImpactClass, u32, Hits)> = vec![
        (ImpactClass::Anchored, cfg.impact.anchored_hops, Vec::new()),
        (ImpactClass::Free, cfg.impact.free_hops, Vec::new()),
    ];
    for hit in hits.values() {
        let Some(node) = graph.node_of_block(hit.block) else {
            continue;
        };
        let class = usize::from(!grounded.contains(&node));
        classes[class].2.push((hit.block, hit.magnitude));
    }
    let mut subs: Vec<(ImpactClass, u32, Vec<u32>, StressGraph)> = Vec::new();
    for (class, hops, mut blocks) in classes {
        if blocks.is_empty() {
            continue;
        }
        // Strongest first, ties by block.
        blocks.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
        let anchored = class == ImpactClass::Anchored;
        let mut n = blocks.len();
        let sub = loop {
            let nodes: Vec<u32> = blocks[..n]
                .iter()
                .filter_map(|&(block, _)| graph.node_of_block(block))
                .collect();
            let sub = graph.subgraph(&nodes, hops, anchored);
            if sub.bonds().len() <= cfg.impact.max_subgraph_bonds as usize {
                break Some(sub);
            }
            n -= 1;
            if n == 0 {
                break None;
            }
        };
        stats.impact_hits_dropped += (blocks.len() - n) as u64;
        let Some(mut sub) = sub else {
            continue;
        };
        let kept: Vec<u32> = blocks[..n].iter().map(|&(block, _)| block).collect();
        let mut source = 0u64;
        for &block in &kept {
            let node = sub
                .node_of_block(block)
                .expect("a kept hit is in its subgraph");
            for &(force, at) in &hits[&block].forces {
                let key = LoadKey {
                    node,
                    source: LoadSource::Transient(source),
                };
                source += 1;
                sub.set_load(key, force, DVec3::ZERO, at);
            }
        }
        subs.push((class, hops, kept, sub));
    }

    let mut broken: BTreeMap<u32, (Mode, f64, f64)> = BTreeMap::new();
    let mut health_next: BTreeMap<u32, f64> = BTreeMap::new();
    let reach = if body.island.is_some() {
        cfg.impact.island_break_radius
    } else {
        cfg.impact.break_radius
    } as f32;
    let within = |id: u32| {
        let anchor = structure.bonds()[id as usize].contact.anchor;
        hits.values()
            .flat_map(|h| h.forces.iter())
            .any(|&(_, at)| at.as_vec3().distance(anchor) <= reach)
    };
    // Only bonds within the punch are decided by the impact; the rest are left to gravity, so
    // their totals are never formed. Memo per structure bond: the hits do not change over rounds.
    let mut near: Vec<Option<bool>> = vec![None; structure.bonds().len()];
    let rounds = cfg.max_break_rounds.max(1);
    for round in 0..rounds {
        let mut total: BTreeMap<u32, (GraphBond, [f64; 6])> = BTreeMap::new();
        let mut converged = true;
        for (class, hops, kept, sub) in &subs {
            let start = std::time::Instant::now();
            let mut solver = Solver::<f32>::new(sub, cfg.impact.variant);
            let report = solver.solve(
                sub,
                Start::Cold,
                cfg.impact.max_iterations,
                cfg.impact.tolerance,
            );
            let ms = start.elapsed().as_secs_f64() * 1e3;
            stats.impact_solves += 1;
            stats.impact_iterations += u64::from(report.iterations);
            let values = solver.impulses_f64();
            if let Some(rec) = recorder.as_deref_mut() {
                let applied = sub
                    .loads()
                    .iter()
                    .map(|(_, load)| load.force.length())
                    .sum();
                let ground = sub
                    .bonds()
                    .iter()
                    .zip(&values)
                    .filter(|(bond, _)| bond.b.is_none())
                    .map(|(_, v)| DVec3::new(v[3], v[4], v[5]).length())
                    .sum();
                rec.0.push(ImpactSolve {
                    step,
                    building: b.id,
                    island: body.island,
                    round,
                    class: *class,
                    hops: *hops,
                    hit_blocks: kept.clone(),
                    nodes: sub.node_count(),
                    bonds: sub.bonds().len(),
                    iterations: report.iterations,
                    converged: report.converged,
                    applied,
                    ground,
                    ms,
                });
            }
            if !report.converged {
                stats.impact_unconverged += 1;
                converged = false;
                continue;
            }
            for (bond, v) in sub.bonds().iter().zip(values) {
                if !*near[bond.id as usize].get_or_insert_with(|| within(bond.id)) {
                    continue;
                }
                let entry = total.entry(bond.id).or_insert((*bond, [0.0; 6]));
                for (sum, x) in entry.1.iter_mut().zip(v) {
                    *sum += x;
                }
            }
        }
        if !converged {
            break;
        }
        health_next.clear();
        let mut fresh = Vec::new();
        for (id, (bond, value)) in total {
            if !damage.state.intact(id) || broken.contains_key(&id) {
                continue;
            }
            // A free island's weight loads no bond.
            let g = match body.island {
                None => stress.gravity_j[id as usize].to_array(),
                Some(_) => [0.0; 6],
            };
            let sum: [f64; 6] = std::array::from_fn(|k| g[k] + value[k]);
            let full = stress_of(&bond, &AngLin6::from_array(sum));
            let before = stress.health[id as usize];
            let limits = stress.limits(id);
            let after = damaged_health(before, &full, limits);
            if after <= 0.0 {
                let on = full.on_remaining(before);
                let (mode, ratio) = Mode::ALL
                    .iter()
                    .map(|&m| (m, on.get(m) / limits.get(m).fatal))
                    .fold((Mode::Compression, f64::NEG_INFINITY), |a, x| {
                        if x.1 > a.1 { x } else { a }
                    });
                fresh.push((id, mode, ratio, before));
            } else if after != before {
                health_next.insert(id, after);
            }
        }
        if fresh.is_empty() {
            break;
        }
        for &(id, mode, ratio, before) in &fresh {
            broken.insert(id, (mode, ratio, before));
            for (_, _, _, sub) in &mut subs {
                sub.remove_bond(id);
            }
        }
        // A loaded block left without a bond flies off: its load is not carried.
        for (_, _, _, sub) in &mut subs {
            let mut bonded = vec![false; sub.node_count()];
            for bond in sub.bonds() {
                bonded[bond.a as usize] = true;
                if let Some(n) = bond.b {
                    bonded[n as usize] = true;
                }
            }
            let loose: Vec<LoadKey> = sub
                .loads()
                .iter()
                .map(|(key, _)| *key)
                .filter(|key| !bonded[key.node as usize])
                .collect();
            for key in loose {
                sub.clear_load(key);
            }
        }
    }
    for (id, h) in health_next {
        if !broken.contains_key(&id) {
            stress.health[id as usize] = h;
        }
    }
    let cause = match body.island {
        None => BreakCause::Impact,
        Some(_) => BreakCause::IslandImpact,
    };
    for (&id, &(mode, ratio, _)) in &broken {
        stress.health[id as usize] = 0.0;
        damage.state.break_bond(id);
        if body.island.is_none() {
            stress.gravity.queue(Change::RemoveBond(id));
        }
        ctx.log.0.push(LogEntry::BondBroken {
            step,
            building: b.id,
            bond: id,
            mode,
            cause,
            ratio_bits: ratio.to_bits(),
        });
    }
    stats.bonds_broken += broken.len() as u64;
    stats.impact_bonds_broken += broken.len() as u64;
    let (fragments, carry) = fragment_blocks(
        ctx, damage, stress, b, frame, loads, &hits, &broken, &gone, cfg,
    );
    ImpactResult {
        broken: broken.len(),
        fragments,
        carry,
    }
}

/// The fragment blocks of the tick's impacts with their launch velocity, and the carry per
/// impactor (module docs).
#[expect(
    clippy::too_many_arguments,
    reason = "the fragment rule reads the contacts, the loads, the breaks and the limits"
)]
fn fragment_blocks(
    ctx: &Advance,
    damage: &BuildingDamage,
    stress: &BuildingStress,
    b: &Building,
    frame: Frame,
    loads: &[ContactLoad],
    hits: &BTreeMap<u32, HitLoad>,
    broken: &BTreeMap<u32, (Mode, f64, f64)>,
    gone: &[bool],
    cfg: &StressConfig,
) -> (Vec<FragmentBlock>, BTreeMap<Entity, f64>) {
    if broken.is_empty() {
        return (Vec::new(), BTreeMap::new());
    }
    let structure = &*b.structure;
    let dt = ctx.fixed.timestep().as_secs_f64();
    let radius = cfg.fragment.radius as f32;
    // Contact points and each contact's impulse-weighted centre (structure frame), with the world
    // point, the contact direction and the impactor. A box face wider than the block it hits puts
    // the manifold corners more than a radius from the block's centre; the contact centre is on
    // its face.
    let points: Vec<(Vec3, Vec3, Vec3, Entity)> = loads
        .iter()
        .filter(|l| hits.contains_key(&l.block))
        .flat_map(|l| {
            let weight: f32 = l.points.iter().map(|p| p.1).sum();
            let centre = if weight > 0.0 {
                l.points.iter().map(|&(p, j)| p * j).sum::<Vec3>() / weight
            } else {
                l.points.iter().map(|p| p.0).sum::<Vec3>() / l.points.len().max(1) as f32
            };
            l.points
                .iter()
                .map(|p| p.0)
                .chain(std::iter::once(centre))
                .map(move |p| (frame.to_local(p), p, l.direction, l.impactor))
        })
        .collect();
    // C of one broken bond: what it could carry at its fatal stress over one tick, N·s.
    let carry = |bond: u32| {
        let (mode, _, before) = broken[&bond];
        let area = f64::from(structure.bonds()[bond as usize].contact.area);
        stress.limits(bond).get(mode).fatal * area * before * dt
    };
    let mut lost_by: BTreeMap<Entity, BTreeSet<u32>> = BTreeMap::new();
    let mut out = Vec::new();
    for (block, info) in (0u32..).zip(structure.blocks()) {
        if gone[block as usize] || !damage.state.present(block) {
            continue;
        }
        let lost: Vec<u32> = structure
            .neighbours(block)
            .iter()
            .map(|&(_, bond)| bond)
            .filter(|bond| broken.contains_key(bond))
            .collect();
        if lost.is_empty() {
            continue;
        }
        let near = points
            .iter()
            .map(|&(local, world, dir, impactor)| {
                // Distance to the block's box, not its centre: a 4 m slab block hit on its edge is
                // two metres from its centre but touches the contact.
                let outside = ((local - info.center).abs() - info.half_extents).max(Vec3::ZERO);
                (outside.length(), world, dir, impactor)
            })
            .filter(|&(d, ..)| d <= radius)
            .min_by(|x, y| x.0.total_cmp(&y.0));
        let Some((_, contact, direction, impactor)) = near else {
            continue;
        };
        let j: f64 = hits.get(&block).map_or(0.0, |h| {
            h.forces.iter().map(|(f, _)| f.length()).sum::<f64>() * dt
        });
        let c: f64 = lost.iter().map(|&bond| carry(bond)).sum();
        lost_by.entry(impactor).or_default().extend(&lost);
        let mass = f64::from(info.mass);
        let speed = ((j - c).max(0.0) / mass).min(cfg.max_debris_speed) as f32;
        out.push(FragmentBlock {
            block,
            velocity: direction.normalize_or_zero() * speed,
            contact,
            whole: false,
        });
    }
    let per_impactor = lost_by
        .into_iter()
        .map(|(impactor, bonds)| (impactor, bonds.into_iter().map(carry).sum()))
        .collect();
    (out, per_impactor)
}
