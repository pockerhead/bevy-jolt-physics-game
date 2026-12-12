//! Model D domino (in `advance_stress`): a falling part of one building that lands on another
//! loads the other's structure, so a toppled tower brings part of its neighbour down.
//!
//! - **Landing** (`contacts`): the island's starts on the other building's static blocks are its
//!   impacts, taken `domino.dynamic_factor` times. The island takes the same starts as a whole
//!   body (`whole`), released from its hinge if it had one (`hinge::strike`).
//! - **Resting weight** (here, every tick per building, before its gravity slice starts): an island
//!   body that holds contacts (`whole::HeldContact`) on a block of another building's static compound
//!   rests part of its weight there. Its supports are the points of all its held contacts and, while
//!   a hinge held it in the step, the hinge point; the share of its weight they carry is
//!   `1 + a_y / g` of its measured centre-of-mass acceleration (clamped to `[0, 1]`: a part in free
//!   fall rests on nothing, a still one with its whole weight), split over them by statics (the
//!   least-squares forces that balance the weight's force and moment, `statics::support`). The force
//!   of a contact on the other building's standing block, times `domino.weight_share`, is a dead load
//!   of that building's gravity solve at the mean of the contact's points (a contact that would pull
//!   the block up is left out), summed per (block, island). A load is set again once it changed by
//!   `domino.min_change` of itself or moved `domino.move_m`, and cleared when its contacts end, the
//!   island goes or the block leaves. Each change starts a gravity epoch, whose decision breaks what
//!   the weight overloads.
//!
//! Only other buildings: a part resting on its own building's blocks (its stump) is not loaded
//! here.

use super::BuildingStress;
use super::advance::Roots;
use super::profile::LoopCounts;
use super::statics::{box_centre, support};
use super::whole::{self, HeldContact, WholeBody, WholeBodyState};
use crate::destruction::damage::{Advance, BlockHome, Building, BuildingDamage};
use bevy::math::DVec3;
use bevy::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use stress::DominoConfig;

/// The first dead-load source of resting weights (below it: tests and probes).
const SOURCE_BASE: u64 = 1 << 32;

/// A resting load of an island on one block: force (N) and point (structure frame).
pub type Resting = (DVec3, DVec3);

/// An island body that holds a contact on another building, as the resting weights see it.
#[derive(Clone, Debug)]
pub struct RestingBody {
    /// Its blocks (ascending): a held contact counts while its block is one of them.
    pub members: Vec<u32>,
    /// Structure mass, kg, and the centre of mass (world).
    pub mass: f64,
    pub com: Vec3,
    /// The hinge point (world) if a hinge held it in the step.
    pub hinge: Option<Vec3>,
    /// The share of its weight its supports carried in the step, `[0, 1]`.
    pub supported: f64,
}

/// The force a held contact of an island puts on another building's block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Support {
    pub island: Entity,
    pub root: Entity,
    pub block: u32,
    /// World point and force on the block (N, world).
    pub at: Vec3,
    pub force: Vec3,
}

/// The share of the weight carried in a step of centre-of-mass velocity change `dv_y` (m/s, up)
/// over `dt`: `1 + a_y / g`, clamped to `[0, 1]`.
pub fn supported(dv_y: f64, dt: f64) -> f64 {
    (1.0 + dv_y / (dt * structure::G)).clamp(0.0, 1.0)
}

/// The forces of the held contacts of `bodies` on other buildings' blocks (module docs).
pub fn supports(
    state: &WholeBodyState,
    bodies: &BTreeMap<Entity, RestingBody>,
    transforms: &Query<&Transform>,
    span: f64,
    scanned: &mut u32,
) -> Vec<Support> {
    let mut out = Vec::new();
    for (&island, body) in bodies {
        let Ok(t) = transforms.get(island) else {
            continue;
        };
        *scanned += state.held_scan(island) as u32;
        let world = |p: Vec3| t.rotation * p + t.translation;
        let held: Vec<&HeldContact> = state
            .held_of(island)
            .filter(|h| body.members.binary_search(&h.block).is_ok())
            .collect();
        let mut points: Vec<DVec3> = held
            .iter()
            .flat_map(|h| h.points.iter().map(|&p| world(p).as_dvec3()))
            .collect();
        if points.is_empty() {
            continue;
        }
        points.extend(body.hinge.map(Vec3::as_dvec3));
        let up = DVec3::Y * (body.mass * structure::G * body.supported);
        let forces = support(&points, up, body.com.as_dvec3().cross(up), span);
        let mut next = 0;
        for h in held {
            let n = h.points.len();
            let on_block = -forces[next..next + n].iter().copied().sum::<DVec3>();
            let at = points[next..next + n].iter().copied().sum::<DVec3>() / n as f64;
            next += n;
            let Some((root, block)) = h.on else {
                continue;
            };
            if on_block.y > 0.0 {
                continue;
            }
            out.push(Support {
                island,
                root,
                block,
                at: at.as_vec3(),
                force: on_block.as_vec3(),
            });
        }
    }
    out
}

/// Sets, moves and clears the resting loads on the standing blocks of `b` (module docs).
pub(super) fn rest_loads(
    damage: &BuildingDamage,
    stress: &mut BuildingStress,
    b: &Building,
    supports: &[Support],
    cfg: &DominoConfig,
) {
    let frame = *b.structure.frame();
    let mut want: BTreeMap<(u32, Entity), (DVec3, DVec3, f64)> = BTreeMap::new();
    if cfg.weight_share > 0.0 {
        for s in supports {
            if s.root != b.root
                || damage.home[s.block as usize] != BlockHome::Static
                || stress.leaving.contains_key(&s.block)
            {
                continue;
            }
            let force = (frame.rotation.conjugate() * s.force).as_dvec3() * cfg.weight_share;
            let weight = force.length();
            if weight <= 0.0 {
                continue;
            }
            let e = want
                .entry((s.block, s.island))
                .or_insert((DVec3::ZERO, DVec3::ZERO, 0.0));
            e.0 += force;
            e.1 += frame.to_local(s.at).as_dvec3() * weight;
            e.2 += weight;
        }
    }
    let stale: Vec<(u32, Entity)> = stress
        .resting
        .keys()
        .filter(|k| !want.contains_key(k))
        .copied()
        .collect();
    for (block, island) in stale {
        stress.resting.remove(&(block, island));
        if let Some(&source) = stress.rest_sources.get(&island) {
            stress.gravity.clear_dead_load(block, source);
        }
    }
    for ((block, island), (force, moment, weight)) in want {
        let at = moment / weight;
        let changed = stress.resting.get(&(block, island)).is_none_or(|&(f, p)| {
            (force - f).length() > cfg.min_change * f.length() || at.distance(p) > cfg.move_m
        });
        if !changed {
            continue;
        }
        let next = SOURCE_BASE + stress.rest_sources.len() as u64;
        let source = *stress.rest_sources.entry(island).or_insert(next);
        stress.gravity.set_dead_load(block, source, force, at);
        stress.resting.insert((block, island), (force, at));
    }
}

/// The resting-weight supports of every island that holds a contact on another building
/// (`domino`), from the islands' state after this tick's strikes. Only the buildings of those
/// islands are walked (every building with `WholeBodyState::legacy`).
pub(super) fn resting_supports(
    ctx: &Advance,
    whole: &WholeBody,
    roots: &Roots,
    step: u64,
    setup: &stress::StressConfig,
    loops: &mut LoopCounts,
) -> Vec<Support> {
    let (on, owners): (BTreeSet<Entity>, BTreeSet<Entity>) = whole
        .state
        .held()
        .filter(|h| h.on.is_some())
        .map(|h| (h.island, h.root))
        .unzip();
    loops.domino_on += on.len() as u32;
    if on.is_empty() {
        return Vec::new();
    }
    let dt = ctx.fixed.timestep().as_secs_f64();
    let walked: Vec<_> = if whole.state.legacy {
        roots.iter().collect()
    } else {
        owners.iter().filter_map(|&r| roots.get(r).ok()).collect()
    };
    let mut bodies = BTreeMap::new();
    for (_, _, destructible, _, damage, stress) in walked {
        loops.domino_roots += 1;
        let structure = &destructible.structure;
        for (island, members) in whole::island_homes(damage) {
            if !on.contains(&island) {
                continue;
            }
            let (Some(&mass), Ok(t)) =
                (stress.islands_mass.get(&island), ctx.transforms.get(island))
            else {
                continue;
            };
            let com = t.rotation * box_centre(structure, &members) + t.translation;
            let hinge = match stress.hinges.get(&island) {
                Some(h) => Some(structure.frame().to_world(h.plan.point)),
                None => whole
                    .state
                    .joint(island)
                    .map(|(_, at, _)| t.rotation * at + t.translation),
            };
            let supported = match (
                whole.state.previous_velocity(island, step, &members),
                whole.velocities.get(island),
            ) {
                (Some(prev), Ok((v, ..))) => supported(f64::from(v.0.y - prev.y), dt),
                _ => 1.0,
            };
            bodies.insert(
                island,
                RestingBody {
                    members,
                    mass,
                    com,
                    hinge,
                    supported,
                },
            );
        }
    }
    supports(
        &whole.state,
        &bodies,
        &ctx.transforms,
        setup.whole_body.moment_span_m,
        &mut loops.held_scanned,
    )
}
