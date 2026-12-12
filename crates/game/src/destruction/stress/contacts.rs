//! Model D impacts (`FixedPostUpdate`, `DestructionSystems::Impacts`): this tick's
//! `CollisionStart` messages become contact loads on the static blocks they touch, solved by
//! `advance_stress` in the same tick.
//!
//! A start counts on each side whose collider is a `CompoundBlock` child of a building root still
//! holding the block in its static compound, not leaving it, and when it carries Jolt's estimate.
//! The thrown-box spawn guard and model C's `min_speed` / `min_impulse` filters and strongest pair
//! per block apply (`impact::select`), without C's hit-queue caps: a falling top lands on every
//! column at once. A contact on a block that is leaving is dropped and counted.
//!
//! **Per impactor body per tick** the kept pairs are normalised to its momentum. Jolt estimates
//! each pair alone with the body's full mass and inertia, so N simultaneous pairs of one body sum
//! up to N times its momentum. The raw sum `Σ impulse_k × mass_scale` (`mass_scale` = an island's
//! structure mass over its clamped `Mass`, else 1) is capped by the budget
//! `mass_sum × max(0, (v_prev + g dt)·n̄)`, `v_prev` the body's velocity stored at the previous
//! tick and `n̄` the impulse-weighted mean direction into the building; a body without a previous
//! velocity (spawned this tick) is not capped. Logged as `LogEntry::ImpactScaled`.
//!
//! **Island blocks** take contacts too: a side whose collider is a block of a live island body
//! (`IslandBlock`, its home `Island` of that body) is a load on that island, with the same filters.
//! The other body may be static (the island lands on the ground or on a building). For such a
//! side the speed filter and the budget use the pair's reduced mass `μ = m_i m_o / (m_i + m_o)`
//! (a static body counts as infinite) and the relative velocity
//! `(v_o + [o dynamic] g dt) − (v_i + g dt)` along `n̄`; `mass_scale` is `μ` over the same with the
//! clamped `Mass`es. For a static compound side `μ` is the impactor's mass and the rule above is
//! unchanged.
//!
//! **Domino**: a side on the static compound whose impactor is an island body of another building
//! (a toppled tower landing on its neighbour) takes `domino.dynamic_factor` times its normalised
//! impulse: a sudden load. Its resting weight while the contact holds is `domino` in `advance`.
//!
//! **Punch-through**: a body with `PunchThrough` has its velocity recorded before every physics
//! step (`record_punchers`). When its contacts of a tick break bonds and fragment blocks, it goes
//! on along that velocity at `max(0, |v| − absorption × C / m)` (`punch_velocity`), set when those
//! blocks leave the static geometry (their fragment commit, `ops`): `C` (N·s) is what the distinct
//! bonds lost by the fragment blocks nearest its contacts could carry at their fatal stress over one
//! tick (the fragment rule's unscaled carry, `impacts`), `m` its `Mass`. Nothing broken or no speed
//! left: Jolt's response stays.

use super::{BuildingStress, StressSetup, StressStats};
use crate::destruction::config::{DestructionConfig, ImpactConfig};
use crate::destruction::damage::{BlockHome, BuildingDamage, DestructionLog, LogEntry};
use crate::destruction::impact::{Candidate, guarded, select};
use crate::destruction::islands::{IslandBlock, IslandRoot};
use crate::destruction::{CompoundBlock, CompoundBlocks, DestructibleStructure};
use crate::proving_ground::ThrownBox;
use bevy::prelude::*;
use oxijolt_bevy::{
    CollisionEventsEnabled, CollisionStart, ImpactEstimate, LinearVelocity, Mass, PhysicsStep,
    RigidBody, StableId,
};
use std::collections::{BTreeMap, BTreeSet};

/// One normalised contact on one block of a building's static compound (`island` `None`) or of
/// its island body `island`: its points (world) with their impulse (N·s, the estimate times the
/// mass factor and the momentum scale), and the unit direction into the block's body.
#[derive(Clone, Debug, PartialEq)]
pub struct ContactLoad {
    pub building: u64,
    pub root: Entity,
    pub island: Option<Entity>,
    pub block: u32,
    pub impactor: Entity,
    pub points: Vec<(Vec3, f32)>,
    pub direction: Vec3,
    pub step: u64,
}

impl ContactLoad {
    /// N·s.
    pub fn impulse(&self) -> f32 {
        self.points.iter().map(|p| p.1).sum()
    }
}

/// The contact loads of this tick (taken by `advance_stress`), the impactor velocities of the
/// previous tick and the punch-through bodies as they entered this tick's step.
#[derive(Resource, Clone, Debug, Default)]
pub struct StressContacts {
    pub loads: Vec<ContactLoad>,
    velocities: BTreeMap<Entity, Vec3>,
    punchers: BTreeMap<Entity, Puncher>,
}

/// A body that keeps its momentum through what it breaks (module docs): `absorption` scales the
/// carry of the broken bonds taken from it (1 the physical rule).
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct PunchThrough {
    pub absorption: f32,
}

/// A punch-through body before the step: its velocity (m/s), `Mass` (kg) and absorption.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Puncher {
    velocity: Vec3,
    mass: f32,
    absorption: f32,
}

impl StressContacts {
    /// The velocity `body` goes on with after its contacts broke bonds carrying `carry` N·s
    /// (module docs); `None` if it is no punch-through body or has no speed left.
    pub fn punch_velocity(&self, body: Entity, carry: f64) -> Option<Vec3> {
        let p = self.punchers.get(&body)?;
        if p.mass <= 0.0 {
            return None;
        }
        let speed = p.velocity.length() - p.absorption * (carry / f64::from(p.mass)) as f32;
        (speed > 0.0).then(|| p.velocity.normalize_or_zero() * speed)
    }
}

/// Records the velocity of every punch-through body before the physics step (`FixedPostUpdate`,
/// before `PhysicsSystems::Prepare`: the value the step starts from).
pub fn record_punchers(
    bodies: Query<(Entity, &PunchThrough, &LinearVelocity, &Mass)>,
    mut contacts: ResMut<StressContacts>,
) {
    contacts.punchers = bodies
        .iter()
        .map(|(e, p, v, m)| {
            let puncher = Puncher {
                velocity: v.0,
                mass: m.0,
                absorption: p.absorption,
            };
            (e, puncher)
        })
        .collect();
}

/// One side of a start on a static or island block, before the selection.
struct Side {
    candidate: Candidate,
    /// The island body hit, `None` for the static compound.
    island: Option<Entity>,
    impactor: Entity,
    points: Vec<(Vec3, f32)>,
}

/// The clamped (`Mass`) and structure mass of a body; `None` for a static (infinite) body. A
/// dynamic body without `Mass` has mass 0 (unmassed: the selection drops it).
#[derive(Clone, Copy, Debug)]
struct Inertia {
    clamped: Option<f32>,
    real: Option<f32>,
}

/// The reduced mass of two bodies (`None`: static, infinite); 0 when both are static.
fn reduced(a: Option<f32>, b: Option<f32>) -> f32 {
    match (a, b) {
        (Some(a), Some(b)) if a + b > 0.0 => a * b / (a + b),
        (Some(_), Some(_)) | (None, None) => 0.0,
        (Some(m), None) | (None, Some(m)) => m,
    }
}

type Roots<'w, 's> = Query<
    'w,
    's,
    (
        &'static StableId,
        &'static DestructibleStructure,
        &'static CompoundBlocks,
        Option<&'static BuildingDamage>,
        Option<&'static BuildingStress>,
    ),
>;

/// See the module docs. Drains every tick; the buildings first hit get their `BuildingDamage`.
#[expect(
    clippy::too_many_arguments,
    reason = "the starts, the blocks, the roots, the impactors, the boxes and the clock"
)]
pub fn collect_contacts(
    mut reader: MessageReader<CollisionStart>,
    mut commands: Commands,
    config: Res<DestructionConfig>,
    setup: Res<StressSetup>,
    step: Res<PhysicsStep>,
    fixed: Res<Time<Fixed>>,
    blocks: Query<(&CompoundBlock, &ChildOf, Option<&IslandBlock>)>,
    roots: Roots,
    masses: Query<&Mass>,
    motions: Query<&RigidBody>,
    islands: Query<&IslandRoot>,
    thrown: Query<&ThrownBox>,
    flagged: Query<(Entity, &LinearVelocity), With<CollisionEventsEnabled>>,
    mut contacts: ResMut<StressContacts>,
    mut log: ResMut<DestructionLog>,
    mut stats: ResMut<StressStats>,
) {
    let mut sides = Vec::new();
    for start in reader.read() {
        let ImpactEstimate::Estimated(estimate) = &start.impact else {
            continue;
        };
        if guarded(&thrown, start.entity1, start.step)
            || guarded(&thrown, start.entity2, start.step)
        {
            continue;
        }
        let impulse: f32 = estimate.contact_impulses.iter().sum();
        // `normal` points from body 1 to body 2: a block of body 1 is pushed along -normal.
        let ends = [
            (start.collider1, start.entity2, -1.0, 0),
            (start.collider2, start.entity1, 1.0, 1),
        ];
        for (collider, impactor, sign, own) in ends {
            let Ok((block, parent, island_block)) = blocks.get(collider) else {
                continue;
            };
            // A block of an island body names its building; its parent is the island.
            let (root, island) = match island_block {
                Some(i) => (i.building, Some(parent.parent())),
                None => (parent.parent(), None),
            };
            let Ok((id, _, compound, damage, stress)) = roots.get(root) else {
                continue;
            };
            let index = block.index as usize;
            let home = match island {
                None => BlockHome::Static,
                Some(e) => BlockHome::Island(e),
            };
            if compound.0.get(index) != Some(&collider)
                || damage.map_or(island.is_some(), |d| d.home[index] != home)
            {
                continue;
            }
            if stress.is_some_and(|s| s.leaving.contains_key(&block.index)) {
                stats.contacts_on_leaving += 1;
                continue;
            }
            let points = start
                .points
                .iter()
                .zip(&estimate.contact_impulses)
                .map(|(p, &j)| (p[own], j))
                .collect();
            // The speed filter: the impactor's speed change on the static compound, the pair's
            // on an island.
            let impactor_mass = match island {
                None => masses.get(impactor).ok().map(|m| m.0),
                Some(e) => Some(reduced(
                    clamped(&masses, &motions, e),
                    clamped(&masses, &motions, impactor),
                )),
            };
            sides.push(Side {
                candidate: Candidate {
                    building: id.0,
                    root,
                    block: block.index,
                    impulse,
                    impactor_mass,
                    direction: sign * start.normal,
                    step: start.step,
                },
                island,
                impactor,
                points,
            });
        }
    }
    let dt = fixed.timestep().as_secs_f32();
    let contacts = &mut *contacts;
    if !sides.is_empty() {
        let kept = select_sides(sides, &config.impact);
        stats.contacts += kept.len() as u64;
        let fresh = normalise(
            kept,
            &roots,
            &masses,
            &motions,
            &islands,
            &contacts.velocities,
            dt,
            setup.0.domino.dynamic_factor as f32,
            step.get(),
            &mut contacts.loads,
            &mut log,
        );
        for root in fresh {
            let Ok((_, destructible, ..)) = roots.get(root) else {
                continue;
            };
            commands
                .entity(root)
                .try_insert(BuildingDamage::new(&destructible.structure));
        }
    }
    contacts.velocities = flagged.iter().map(|(e, v)| (e, v.0)).collect();
}

/// Model C's filters and strongest pair per block, without its hit-queue caps (in the selection's
/// order).
fn select_sides(sides: Vec<Side>, impact: &ImpactConfig) -> Vec<Side> {
    let uncapped = ImpactConfig {
        max_per_step: u32::MAX,
        max_per_building_per_step: u32::MAX,
        max_queued_per_building: u32::MAX,
        ..impact.clone()
    };
    let candidates: Vec<Candidate> = sides.iter().map(|s| s.candidate).collect();
    let selection = select(&candidates, &BTreeSet::new(), &BTreeMap::new(), &uncapped);
    let mut sides: Vec<Option<Side>> = sides.into_iter().map(Some).collect();
    selection
        .chosen
        .iter()
        .filter_map(|c| {
            let i = sides
                .iter()
                .position(|s| s.as_ref().is_some_and(|s| s.candidate == *c))?;
            sides[i].take()
        })
        .collect()
}

/// The clamped mass of `body`: `None` if it is static.
fn clamped(masses: &Query<&Mass>, motions: &Query<&RigidBody>, body: Entity) -> Option<f32> {
    if motions.get(body).is_ok_and(|m| *m == RigidBody::Static) {
        return None;
    }
    Some(masses.get(body).map_or(0.0, |m| m.0))
}

/// The clamped and structure mass of `body` (an island's structure mass from its building).
fn inertia(
    roots: &Roots,
    masses: &Query<&Mass>,
    motions: &Query<&RigidBody>,
    islands: &Query<&IslandRoot>,
    body: Entity,
) -> Inertia {
    let clamped = clamped(masses, motions, body);
    let real = islands
        .get(body)
        .ok()
        .and_then(|i| roots.get(i.building).ok())
        .and_then(|(.., stress)| stress?.islands_mass.get(&body).copied())
        .map_or(clamped, |m| Some(m as f32));
    Inertia { clamped, real }
}

/// Scales the kept sides per hit body and impactor (module docs), appends their loads and returns
/// the roots that have no `BuildingDamage` yet.
#[expect(
    clippy::too_many_arguments,
    reason = "the masses come from Mass, the motion type or the island's building"
)]
fn normalise(
    kept: Vec<Side>,
    roots: &Roots,
    masses: &Query<&Mass>,
    motions: &Query<&RigidBody>,
    islands: &Query<&IslandRoot>,
    velocities: &BTreeMap<Entity, Vec3>,
    dt: f32,
    dynamic_factor: f32,
    step: u64,
    out: &mut Vec<ContactLoad>,
    log: &mut DestructionLog,
) -> BTreeSet<Entity> {
    let mut by_impactor: BTreeMap<(u64, Option<Entity>, Entity), Vec<Side>> = BTreeMap::new();
    for side in kept {
        by_impactor
            .entry((side.candidate.building, side.island, side.impactor))
            .or_default()
            .push(side);
    }
    let mut fresh = BTreeSet::new();
    let gravity = Vec3::new(0.0, -structure::G as f32, 0.0);
    for ((building, island, impactor), sides) in by_impactor {
        let mean: Vec3 = sides
            .iter()
            .map(|s| s.candidate.direction * s.candidate.impulse)
            .sum::<Vec3>()
            .normalize_or_zero();
        let (mass_scale, budget) = match island {
            None => {
                let mass = masses.get(impactor).map_or(0.0, |m| m.0);
                let mass_sum = inertia(roots, masses, motions, islands, impactor)
                    .real
                    .unwrap_or(mass);
                let mass_scale = if mass > 0.0 { mass_sum / mass } else { 1.0 };
                let budget = velocities
                    .get(&impactor)
                    .map(|v| mass_sum * (*v + gravity * dt).dot(mean).max(0.0));
                (mass_scale, budget)
            }
            Some(hit) => {
                let (i, o) = (
                    inertia(roots, masses, motions, islands, hit),
                    inertia(roots, masses, motions, islands, impactor),
                );
                let (clamped, real) = (reduced(i.clamped, o.clamped), reduced(i.real, o.real));
                let mass_scale = if clamped > 0.0 { real / clamped } else { 1.0 };
                // A static body's velocity is zero and gravity does not move it.
                let moving = |body: Entity, m: Inertia| match m.clamped {
                    None => Some(Vec3::ZERO),
                    Some(_) => velocities.get(&body).map(|v| *v + gravity * dt),
                };
                let budget = moving(impactor, o)
                    .zip(moving(hit, i))
                    .map(|(vo, vi)| real * (vo - vi).dot(mean).max(0.0));
                (mass_scale, budget)
            }
        };
        let raw: f32 = sides.iter().map(|s| s.candidate.impulse).sum::<f32>() * mass_scale;
        let scale = match budget {
            Some(budget) if raw > 0.0 => (budget / raw).min(1.0),
            _ => 1.0,
        };
        log.0.push(LogEntry::ImpactScaled {
            step,
            building,
            impactor,
            pairs: sides.len() as u32,
            raw_bits: raw.to_bits(),
            budget_bits: budget.map(f32::to_bits),
            scale_bits: scale.to_bits(),
        });
        // A falling part of another building on this static compound: a sudden load.
        let domino = island.is_none()
            && islands.get(impactor).is_ok_and(|i| {
                sides
                    .first()
                    .is_some_and(|s| s.candidate.root != i.building)
            });
        let factor = mass_scale * scale * if domino { dynamic_factor } else { 1.0 };
        for side in sides {
            let c = side.candidate;
            if roots
                .get(c.root)
                .is_ok_and(|(_, _, _, damage, _)| damage.is_none())
            {
                fresh.insert(c.root);
            }
            out.push(ContactLoad {
                building: c.building,
                root: c.root,
                island,
                block: c.block,
                impactor,
                points: side
                    .points
                    .into_iter()
                    .map(|(p, j)| (p, j * factor))
                    .collect(),
                direction: c.direction,
                step: c.step,
            });
        }
    }
    fresh
}
