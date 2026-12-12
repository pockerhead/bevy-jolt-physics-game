//! Model D whole-body loads of moving islands (in `advance_stress`, before an island's impact solve
//! and its split). A falling or toppling part is loaded by its own inertia and all its contacts at
//! once, not only near a contact, so a part landing from height breaks along its body instead of
//! staying whole.
//!
//! - **Landings and hits**: every `CollisionStart` whose side is a block of a live island body is
//!   held until its `CollisionEnd`, with its points in the island's frame
//!   (`track_island_contacts`, `DestructionSystems::Impacts`): whatever it touches (the ground, a
//!   building, another island, debris resting under it, a thrown body) may support it. A start
//!   against a static body or another island is a landing: its contact load (from the impact
//!   collection, normalised per impactor) goes to this solve. The island's other starts (thrown
//!   bodies, debris) are hits for the impact solve (`impacts`). A start against a block of another
//!   building (its static compound or one of its islands) also strikes the island: a hinged island
//!   lets go of its hinge (`hinge::strike`) and takes the landing whole.
//! - **Motion**: the island's `LinearVelocity` (of Jolt's centre of mass) and `AngularVelocity` at
//!   the end of every step are kept for the next one. Jolt's centre of mass is the volume-weighted
//!   centre of the island's block boxes (its compound children have one density). A tick is used
//!   only if the previous step measured the same blocks (a split moves the centre of mass and
//!   changes the velocity there) and no detach of the island is in flight.
//! - **Loads** (island frame): each block `i` gets d'Alembert's `m_i (g − a_i)` at its centre,
//!   `a_i = a + α × r_i + ω × (ω × r_i)` (`a`, `α` the finite differences of the velocities over the
//!   step, `r_i` from the centre of mass), and the torque `−I_i α` (its scalar inertia). This tick's
//!   landings add `J / dt` at their points, and a hinge released this tick by a strike
//!   (`hinge::strike`) its joint's force at the hinge point. What the contacts must supply beyond
//!   that (the negated force and moment of every load) goes to the held contacts' points as the
//!   least-squares point forces that balance both (`statics::support`); without a held contact, or
//!   for the moment the points cannot take (one point, a line), the free-body solve relieves the rest
//!   by inertia. The island's hits of the tick (every start of a dynamic body that is no island on
//!   its blocks: thrown bodies, debris, whether or not the impact filters keep it for the impact
//!   solve) are taken out of its measured motion first: the velocity change Jolt gave it for their
//!   estimated impulses (its `Mass` and the inertia of its boxes at one density scaled to it, as
//!   Jolt's), so no held contact takes a hit's reaction. On a tick with a landing (any start against
//!   a static body or another island, its load filtered out or not), Jolt stopped a body as stiff as
//!   a rigid one in one step; the structure takes that velocity change over
//!   `whole_body.impact_seconds`, so every load of the tick is scaled by
//!   `min(1, dt / impact_seconds)`. The ticks of the same stop are scaled alike: while a held
//!   contact on a static body or another island started less than `impact_seconds` ago, the
//!   velocity Jolt still takes out through it (a part landed on one end swings its other end down
//!   onto the contact) is part of that stop, not a new one.
//! - **Candidates**: an island with a landing this tick, or with a held contact on a static body or
//!   another island while its fastest block moves at least `whole_body.min_speed`; not a hinged
//!   island (`hinge`) while its joint holds: it turns as one rigid body until the joint goes (its
//!   solve would put the joint's reaction into its base, whose shear breaks it at ~12 degrees of a
//!   30-floor turn). At most `whole_body.max_solves_per_tick` are solved per tick over every
//!   building, the largest contact load first (ties by building and first block), and past the first
//!   only while their blocks stay within `whole_body.max_blocks_per_tick`; the others keep their
//!   loads for the next tick unless a larger set replaces them.
//! - **Solve** (`whole_solve`, on the task pool with a fixed due step): the island's blocks and
//!   intact bonds as one free body, solved directly in the gravity metric (`stress::DirectSolver`,
//!   exact up to rounding: the loads are in equilibrium, or relieved by inertia where a contact
//!   zone's capacity cuts its force). One decision per solve: a contact block over its capacity
//!   crushes, and a bond breaks when one mode on its remaining area reaches
//!   `whole_body.limit_scale` × its fatal limit (`BreakCause::IslandBody`) and its ratio is at least
//!   `whole_body.break_band` of the solve's largest; health is not worn. What the breaks change is
//!   measured at the next ticks, through the split (`split`) and the parts' own motion.

use super::contacts::ContactLoad;
use super::profile::LoopCounts;
use super::statics::{block_inertia, box_centre, hit_motion, support};
use super::{BuildingStress, StressStats};
use crate::destruction::CompoundBlock;
use crate::destruction::damage::{Advance, BlockHome, Building, BuildingDamage};
use crate::destruction::islands::{IslandBlock, IslandRoot};
use bevy::ecs::system::SystemParam;
use bevy::math::DVec3;
use bevy::prelude::*;
use oxijolt_bevy::{
    AngularVelocity, CollisionEnd, CollisionStart, ImpactEstimate, LinearVelocity, Mass, RigidBody,
};
use std::collections::{BTreeMap, BTreeSet};
use stress::StressConfig;
use structure::Frame;

/// A contact of an island block that Jolt still holds: the island, its building's root, the
/// block, the points (island frame, as at the start), the step it started, the other body, and the
/// other building's root and block when the other side is a block of another building's static
/// compound.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldContact {
    pub island: Entity,
    pub root: Entity,
    pub block: u32,
    pub points: Vec<Vec3>,
    pub step: u64,
    pub other: Entity,
    pub on: Option<(Entity, u32)>,
    /// The other body is static or an island (it makes the island a candidate).
    pub holds: bool,
}

/// The measured motion of an island body after one step.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Motion {
    step: u64,
    linear: Vec3,
    angular: Vec3,
    /// [`members_key`] of the blocks it held.
    members: u64,
}

/// The whole-body state: held island contacts by (own collider, other collider) and their keys
/// by island, the motion of every island body at its last step, and the loads waiting for a solve.
#[derive(Resource, Debug, Default)]
pub struct WholeBodyState {
    held: BTreeMap<(Entity, Entity), HeldContact>,
    /// The keys of `held` by the contact's island, kept in step with it (`hold`, `end`,
    /// `retain_islands`).
    by_island: BTreeMap<Entity, BTreeSet<(Entity, Entity)>>,
    /// `held_of` filters every held contact instead of reading `by_island` (`--idle-skip off`,
    /// the reference of the index).
    pub legacy: bool,
    /// This tick's starts of island blocks against a static body or another island: (island,
    /// other body). Their contact loads are the island's landing, taken by the whole-body solve;
    /// the island's other contacts (thrown bodies, debris) are hits for the impact solve.
    landings: BTreeSet<(Entity, Entity)>,
    /// This tick's starts of island blocks against a block of another building: island -> that
    /// building's root (the lowest if several).
    struck: BTreeMap<Entity, Entity>,
    /// The hinges released this tick by a strike: island -> (edge block, hinge point in the
    /// island frame, the joint's force on the island over the step, world, N).
    joints: BTreeMap<Entity, (u32, Vec3, Vec3)>,
    /// This tick's starts of other bodies (dynamic, not an island) on island blocks with Jolt's
    /// estimate: island -> (point, impulse on the island; world), whatever the impact filters keep.
    hits: BTreeMap<Entity, Vec<(Vec3, Vec3)>>,
    motion: BTreeMap<Entity, Motion>,
    pending: BTreeMap<Entity, Snapshot>,
}

impl WholeBodyState {
    /// Whether a contact load of `island` from `other` is a landing (whole-body) rather than a hit.
    pub fn is_landing(&self, island: Entity, other: Entity) -> bool {
        self.landings.contains(&(island, other))
    }

    /// The held contacts of `island`, ascending by key.
    pub fn held_of(&self, island: Entity) -> impl Iterator<Item = &HeldContact> {
        let filtered = self
            .legacy
            .then(|| self.held.values().filter(move |h| h.island == island));
        let indexed = (!self.legacy).then(|| {
            let keys = self.by_island.get(&island).into_iter().flatten();
            keys.map(|k| &self.held[k])
        });
        filtered
            .into_iter()
            .flatten()
            .chain(indexed.into_iter().flatten())
    }

    /// The entries one `held_of(island)` visits (`LoopCounts::held_scanned`).
    pub fn held_scan(&self, island: Entity) -> usize {
        if self.legacy {
            self.held.len()
        } else {
            self.by_island.get(&island).map_or(0, BTreeSet::len)
        }
    }

    /// Holds `contact` under `key`, unlinking the key from the island of a contact it replaces.
    fn hold(&mut self, key: (Entity, Entity), contact: HeldContact) {
        let island = contact.island;
        if let Some(old) = self.held.insert(key, contact)
            && old.island != island
        {
            self.unlink(old.island, key);
        }
        self.by_island.entry(island).or_default().insert(key);
    }

    /// Ends the contact held under `key`.
    fn end(&mut self, key: (Entity, Entity)) {
        if let Some(old) = self.held.remove(&key) {
            self.unlink(old.island, key);
        }
    }

    /// Drops the held contacts of every island `keep` refuses.
    fn retain_islands(&mut self, keep: impl Fn(Entity) -> bool) {
        self.held.retain(|_, h| keep(h.island));
        self.by_island.retain(|i, _| keep(*i));
    }

    fn unlink(&mut self, island: Entity, key: (Entity, Entity)) {
        if let Some(keys) = self.by_island.get_mut(&island) {
            keys.remove(&key);
            if keys.is_empty() {
                self.by_island.remove(&island);
            }
        }
    }

    /// Whether a whole-body set of `island` waits for a later tick.
    pub fn is_pending(&self, island: Entity) -> bool {
        self.pending.contains_key(&island)
    }

    /// Every held contact, ascending by (own collider, other collider).
    pub fn held(&self) -> impl Iterator<Item = &HeldContact> {
        self.held.values()
    }

    /// The islands struck this tick by a block of another building, with that building's root.
    pub fn struck(&self) -> &BTreeMap<Entity, Entity> {
        &self.struck
    }

    /// Whether `island` had a start against a static body or another island this tick (a
    /// landing, whether or not its contact load passed the impact filters).
    pub fn landed(&self, island: Entity) -> bool {
        self.landings.iter().any(|&(i, _)| i == island)
    }

    /// Records the reaction of a hinge released this tick (see `joints`).
    pub fn set_joint(&mut self, island: Entity, block: u32, at: Vec3, force: Vec3) {
        self.joints.insert(island, (block, at, force));
    }

    /// The reaction of the hinge released this tick, if any.
    pub fn joint(&self, island: Entity) -> Option<(u32, Vec3, Vec3)> {
        self.joints.get(&island).copied()
    }

    /// The island's centre-of-mass velocity at the previous step, if it was measured with the same
    /// blocks (`members`, ascending) at step `step - 1`.
    pub fn previous_velocity(&self, island: Entity, step: u64, members: &[u32]) -> Option<Vec3> {
        self.motion
            .get(&island)
            .filter(|m| m.step + 1 == step && m.members == members_key(members))
            .map(|m| m.linear)
    }
}

/// One whole-body solve, recorded while the resource exists (gates and probes).
#[derive(Clone, Debug, PartialEq)]
pub struct WholeSolve {
    pub step: u64,
    pub building: u64,
    pub island: Entity,
    /// The step whose motion the loads come from (earlier for a deferred set).
    pub loads_step: u64,
    pub blocks: usize,
    pub bonds: usize,
    /// The loads of an impact tick (spread over `impact_seconds`).
    pub impact: bool,
    /// Bonds broken, ascending, and the blocks crushed by their contact force
    /// (`whole_solve`).
    pub broken: Vec<u32>,
    pub crushed: Vec<u32>,
    /// Σ |contact force| passed after the contact capacity, N.
    pub passed: f64,
    /// The step the solve started at on the task pool and its due step (`step` is the step its
    /// breaks landed at: `due + held`).
    pub started: u64,
    pub due: u64,
    /// Ticks the solve was kept past its due step while the island waited for a detach.
    pub held: u64,
    /// The bond with the largest ratio of stress to its scaled fatal limit, and that ratio
    /// (`None` without a bond).
    pub peak: Option<(u32, f64)>,
    /// The largest bond force, N.
    pub max_bond_force: f64,
    /// The largest ratio per structure level (a bond counts at the lower level of its ends).
    pub level_peaks: Vec<f64>,
    /// Σ |contact force| of the set, N.
    pub contact_load: f64,
    /// Σ |d'Alembert force| of the set, N.
    pub inertial_load: f64,
    pub starts: usize,
    pub held_points: usize,
    /// Σ |the held points' forces|, N, and the set's weight Σ m g, N.
    pub held_load: f64,
    pub weight: f64,
    /// Hit points taken out of the motion.
    pub hits: usize,
    /// The impact scale of the loads (`min(1, dt / impact_seconds)` on a tick of a stop, else 1)
    /// and |Σ d'Alembert forces| before it, N.
    pub scale: f64,
    pub inertial_net: f64,
    /// Wall time, ms (not state).
    pub ms: f64,
}

#[derive(Resource, Clone, Debug, Default)]
pub struct StressWhole(pub Vec<WholeSolve>);

/// What `advance_stress` needs for the whole-body solves.
#[derive(SystemParam)]
pub struct WholeBody<'w, 's> {
    pub state: ResMut<'w, WholeBodyState>,
    pub velocities: Query<
        'w,
        's,
        (
            &'static LinearVelocity,
            &'static AngularVelocity,
            Option<&'static Mass>,
        ),
        With<IslandRoot>,
    >,
    pub recorder: Option<ResMut<'w, StressWhole>>,
}

/// The loads of one island at one step, island frame (structure frame of its building).
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    pub island: Entity,
    pub building: u64,
    pub first_block: u32,
    pub step: u64,
    /// Per block: d'Alembert force (N) and torque (N·m) at its centre.
    pub inertial: Vec<(u32, DVec3, DVec3)>,
    /// Per contact point: the block, the force (N) and the point.
    pub contacts: Vec<(u32, DVec3, DVec3)>,
    pub starts: usize,
    pub held_points: usize,
    /// Σ |the held points' forces|, N, the weight Σ m g, N, and the hit points taken out.
    pub held_load: f64,
    pub weight: f64,
    pub hits: usize,
    /// The impact scale of the loads, and |Σ d'Alembert forces| before it, N.
    pub scale: f64,
    pub inertial_net: f64,
    /// Σ |contact force|, N: the priority.
    pub contact_load: f64,
    /// The loads of an impact tick (spread over `impact_seconds`).
    pub impact: bool,
    /// The tick of a landing whose load passed the impact filters (a start against a static body
    /// or another island at `impact.min_speed` or more) or of a strike's hinge release, not a later
    /// tick of its stop nor a slow re-touch.
    pub landing: bool,
}

/// A key of a block set (FNV-1a over the ascending ids).
fn members_key(blocks: &[u32]) -> u64 {
    blocks.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Tracks the contacts of island blocks (module docs): every contact is held until its end, those
/// against static bodies and other islands are this tick's landings, the others its hits. Starts
/// first, then ends (an end removes a contact that started at or before its step).
pub fn track_island_contacts(
    mut starts: MessageReader<CollisionStart>,
    mut ends: MessageReader<CollisionEnd>,
    blocks: Query<(&CompoundBlock, &ChildOf), With<IslandBlock>>,
    others: Query<(&CompoundBlock, &ChildOf, Option<&IslandBlock>)>,
    islands: Query<(&IslandRoot, &Transform)>,
    motions: Query<&RigidBody>,
    mut state: ResMut<WholeBodyState>,
) {
    state.landings.clear();
    state.struck.clear();
    state.joints.clear();
    state.hits.clear();
    for start in starts.read() {
        let sides = [
            (start.collider1, start.collider2, start.entity2, 0),
            (start.collider2, start.collider1, start.entity1, 1),
        ];
        for (own, other_collider, other, index) in sides {
            let Ok((block, parent)) = blocks.get(own) else {
                continue;
            };
            let island = parent.parent();
            let Ok((root, t)) = islands.get(island) else {
                continue;
            };
            let holds = islands.contains(other)
                || motions.get(other).is_ok_and(|m| *m == RigidBody::Static);
            if !holds && let ImpactEstimate::Estimated(e) = &start.impact {
                // A hit: Jolt's estimate of what it gave the island, along the normal (it points
                // from body 1 to body 2).
                let normal = if index == 0 {
                    -start.normal
                } else {
                    start.normal
                };
                let hits = state.hits.entry(island).or_default();
                for (p, &j) in start.points.iter().zip(&e.contact_impulses) {
                    hits.push((p[index], normal * j));
                }
            }
            if start.points.is_empty() {
                continue;
            }
            let frame = Frame {
                translation: t.translation,
                rotation: t.rotation,
            };
            if holds {
                state.landings.insert((island, other));
            }
            // The other side's building, and its block when it is that building's static compound.
            let (other_root, on) = match others.get(other_collider) {
                Ok((_, _, Some(i))) => (Some(i.building), None),
                Ok((b, p, None)) => (Some(p.parent()), Some((p.parent(), b.index))),
                Err(_) => (None, None),
            };
            let on = on.filter(|&(r, _)| r != root.building);
            if let Some(r) = other_root.filter(|&r| r != root.building) {
                let e = state.struck.entry(island).or_insert(r);
                *e = (*e).min(r);
            }
            state.hold(
                (own, other_collider),
                HeldContact {
                    island,
                    root: root.building,
                    block: block.index,
                    points: start
                        .points
                        .iter()
                        .map(|p| frame.to_local(p[index]))
                        .collect(),
                    step: start.step,
                    other,
                    on,
                    holds,
                },
            );
        }
    }
    for end in ends.read() {
        for key in [
            (end.collider1, end.collider2),
            (end.collider2, end.collider1),
        ] {
            if state.held.get(&key).is_some_and(|h| h.step <= end.step) {
                state.end(key);
            }
        }
    }
    state.retain_islands(|i| islands.contains(i));
}

/// The loads of `island` this tick, if it is a candidate (module docs). `members`: its blocks
/// (none leaving), `loads`: its starts of the tick.
#[expect(
    clippy::too_many_arguments,
    reason = "the loads read the island, its motion, its contacts and the rule"
)]
pub(super) fn snapshot(
    ctx: &Advance,
    whole: &WholeBody,
    stats: &mut StressStats,
    b: &Building,
    island: Entity,
    members: &[u32],
    frame: Frame,
    loads: &[ContactLoad],
    cfg: &StressConfig,
) -> Option<Snapshot> {
    let structure = &*b.structure;
    let held: Vec<&HeldContact> = whole
        .state
        .held_of(island)
        .filter(|h| members.binary_search(&h.block).is_ok())
        .collect();
    // Only contacts with static bodies and islands (and landings) make a candidate; debris under
    // the island and thrown bodies only share its support.
    if loads.is_empty() && !held.iter().any(|h| h.holds) {
        return None;
    }
    let step = ctx.step.get();
    let (v, w, body_mass) = whole.velocities.get(island).ok()?;
    let prev = whole.state.motion.get(&island).copied();
    let Some(prev) = prev.filter(|p| p.step + 1 == step && p.members == members_key(members))
    else {
        stats.whole_no_motion += 1;
        return None;
    };
    let dt = ctx.fixed.timestep().as_secs_f64();
    let inverse = frame.rotation.conjugate();
    let local = |world: Vec3| (inverse * world).as_dvec3();
    let com = box_centre(structure, members).as_dvec3();
    let mut a = local(v.0 - prev.linear) / dt;
    let mut alpha = local(w.0 - prev.angular) / dt;
    // The hits' share of the step's velocity change is theirs (module docs).
    let hits = whole.state.hits.get(&island).map_or(&[][..], Vec::as_slice);
    if !hits.is_empty() {
        let mass = body_mass.map_or(0.0, |m| f64::from(m.0));
        let (dv, dw) = hit_motion(structure, members, com, mass, frame, hits);
        a -= dv / dt;
        alpha -= dw / dt;
    }
    let omega = local(w.0);
    let g = local(Vec3::new(0.0, -structure::G as f32, 0.0));
    if loads.is_empty() {
        let lin = local(v.0);
        let fastest = members
            .iter()
            .map(|&block| {
                let r = structure.blocks()[block as usize].center.as_dvec3() - com;
                (lin + omega.cross(r)).length()
            })
            .fold(0.0, f64::max);
        if fastest < cfg.whole_body.min_speed {
            return None;
        }
    }
    // A tick of a stop: the step's velocity change is a contact impulse, which a body as stiff as
    // Jolt's takes in one step; the structure takes it over `impact_seconds` (module docs).
    let starts: Vec<&ContactLoad> = loads
        .iter()
        .filter(|l| members.binary_search(&l.block).is_ok())
        .collect();
    let stop_ticks = (cfg.whole_body.impact_seconds / dt).ceil() as u64;
    let in_stop = held.iter().any(|h| h.holds && step < h.step + stop_ticks);
    let k = if starts.is_empty() && !whole.state.landed(island) && !in_stop {
        1.0
    } else {
        (dt / cfg.whole_body.impact_seconds).min(1.0)
    };
    // Every load's force and moment about the island frame's origin.
    let (mut total, mut moment) = (DVec3::ZERO, DVec3::ZERO);
    let mut inertial = Vec::with_capacity(members.len());
    for &block in members {
        let blk = &structure.blocks()[block as usize];
        let r = blk.center.as_dvec3() - com;
        let acc = a + alpha.cross(r) + omega.cross(omega.cross(r));
        let force = f64::from(blk.mass) * (g - acc) * k;
        let torque = -block_inertia(structure, block) * alpha * k;
        total += force;
        moment += blk.center.as_dvec3().cross(force) + torque;
        inertial.push((block, force, torque));
    }
    let mut contacts = Vec::new();
    let mut push = |block: u32, force: DVec3, at: DVec3| {
        total += force;
        moment += at.cross(force);
        contacts.push((block, force, at));
    };
    for load in &starts {
        let direction = local(load.direction);
        for &(point, impulse) in &load.points {
            let force = direction * (f64::from(impulse) / dt * k);
            push(load.block, force, frame.to_local(point).as_dvec3());
        }
    }
    // A hinge released this tick held the island through the step: its reaction is a load.
    let mut joint = false;
    if let Some(&(block, at, force)) = whole.state.joints.get(&island)
        && members.binary_search(&block).is_ok()
    {
        push(block, local(force) * k, at.as_dvec3());
        joint = true;
    }
    let held_points: usize = held.iter().map(|h| h.points.len()).sum();
    let mut held_load = 0.0;
    if held_points > 0 {
        let points: Vec<DVec3> = held
            .iter()
            .flat_map(|h| h.points.iter().map(|p| p.as_dvec3()))
            .collect();
        let forces = support(&points, -total, -moment, cfg.whole_body.moment_span_m);
        let mut forces = forces.into_iter();
        for h in &held {
            for &p in &h.points {
                let f = forces.next().expect("one force per held point");
                held_load += f.length();
                contacts.push((h.block, f, p.as_dvec3()));
            }
        }
    }
    let contact_load = contacts.iter().map(|c| c.1.length()).sum();
    let inertial_net = inertial.iter().map(|i| i.1).sum::<DVec3>().length() / k;
    Some(Snapshot {
        island,
        building: b.id,
        first_block: members[0],
        step,
        inertial,
        contacts,
        starts: starts.len(),
        held_points,
        held_load,
        weight: members
            .iter()
            .map(|&block| f64::from(structure.blocks()[block as usize].mass) * structure::G)
            .sum(),
        hits: hits.len(),
        scale: k,
        inertial_net,
        contact_load,
        impact: k < 1.0,
        landing: !starts.is_empty() || joint,
    })
}

/// Picks this tick's solves from the fresh sets and those waiting (module docs); the others wait.
pub(super) fn select(
    state: &mut WholeBodyState,
    fresh: Vec<Snapshot>,
    live: &dyn Fn(Entity) -> bool,
    (max, max_blocks): (u32, u32),
    stats: &mut StressStats,
) -> BTreeMap<Entity, Snapshot> {
    let mut all = std::mem::take(&mut state.pending);
    all.retain(|e, _| live(*e));
    for s in fresh {
        match all.get(&s.island) {
            Some(old) if old.contact_load >= s.contact_load => {}
            _ => {
                all.insert(s.island, s);
            }
        }
    }
    let mut order: Vec<Snapshot> = all.into_values().collect();
    order.sort_by(|x, y| {
        y.contact_load
            .total_cmp(&x.contact_load)
            .then(x.building.cmp(&y.building))
            .then(x.first_block.cmp(&y.first_block))
    });
    let mut chosen = BTreeMap::new();
    let mut blocks = 0usize;
    for s in order {
        let fits = chosen.is_empty()
            || (chosen.len() < max as usize && blocks + s.inertial.len() <= max_blocks as usize);
        if fits {
            blocks += s.inertial.len();
            chosen.insert(s.island, s);
        } else {
            stats.whole_deferred += 1;
            state.pending.insert(s.island, s);
        }
    }
    chosen
}

/// Records every island body's motion after this step, with the blocks it held.
pub(super) fn record_motion(
    whole: &mut WholeBody,
    step: u64,
    islands: impl Iterator<Item = (Entity, Vec<u32>)>,
) {
    let mut motion = BTreeMap::new();
    for (island, blocks) in islands {
        if let Ok((v, w, _)) = whole.velocities.get(island) {
            motion.insert(
                island,
                Motion {
                    step,
                    linear: v.0,
                    angular: w.0,
                    members: members_key(&blocks),
                },
            );
        }
    }
    whole.state.motion = motion;
}

/// The island bodies of a building with every block whose home is that island (ascending).
pub(super) fn island_homes(damage: &BuildingDamage) -> BTreeMap<Entity, Vec<u32>> {
    let mut out: BTreeMap<Entity, Vec<u32>> = BTreeMap::new();
    for (block, home) in (0u32..).zip(&damage.home) {
        if let BlockHome::Island(e) = *home {
            out.entry(e).or_default().push(block);
        }
    }
    out
}

/// The fresh whole-body sets of one building's islands this tick: islands without a detach or a
/// whole-body solve in flight, with their starts of the tick (`loads`: the building's contact
/// loads).
#[expect(
    clippy::too_many_arguments,
    reason = "the sets read the tick, the building's state, its contacts and the rule"
)]
pub(super) fn building_sets(
    ctx: &Advance,
    whole: &WholeBody,
    stats: &mut StressStats,
    b: &Building,
    damage: &BuildingDamage,
    stress: &BuildingStress,
    loads: &[ContactLoad],
    cfg: &StressConfig,
    loops: &mut LoopCounts,
) -> Vec<Snapshot> {
    let mut out = Vec::new();
    for (island, members) in island_homes(damage) {
        if stress.hinges.contains_key(&island)
            || stress.whole.contains_key(&island)
            || members
                .iter()
                .any(|block| stress.leaving.contains_key(block))
        {
            continue;
        }
        let Ok(t) = ctx.transforms.get(island) else {
            continue;
        };
        let frame = Frame {
            translation: t.translation,
            rotation: t.rotation,
        };
        let starts: Vec<ContactLoad> = loads
            .iter()
            .filter(|l| l.island == Some(island) && whole.state.is_landing(island, l.impactor))
            .cloned()
            .collect();
        loops.snapshots += 1;
        loops.held_scanned += whole.state.held_scan(island) as u32;
        out.extend(snapshot(
            ctx, whole, stats, b, island, &members, frame, &starts, cfg,
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(island: u32, building: u64, first_block: u32, contact_load: f64) -> Snapshot {
        Snapshot {
            island: Entity::from_raw_u32(island).expect("entity"),
            building,
            first_block,
            step: 1,
            inertial: Vec::new(),
            contacts: Vec::new(),
            starts: 0,
            held_points: 0,
            held_load: 0.0,
            weight: 0.0,
            hits: 0,
            scale: 1.0,
            inertial_net: 0.0,
            contact_load,
            impact: false,
            landing: false,
        }
    }

    /// The most loaded sets are solved, ties by building then first block; the rest wait and keep
    /// their loads unless a larger set of the same island replaces them.
    #[test]
    fn select_picks_the_most_loaded_and_keeps_the_rest() {
        let mut state = WholeBodyState::default();
        let mut stats = StressStats::default();
        let fresh = vec![set(1, 7, 0, 5.0), set(2, 3, 9, 9.0), set(3, 3, 2, 5.0)];
        let chosen = select(&mut state, fresh, &|_| true, (2, u32::MAX), &mut stats);
        let mut picked: Vec<u32> = chosen.keys().map(|e| e.index_u32()).collect();
        picked.sort_unstable();
        assert_eq!(
            picked,
            vec![2, 3],
            "the heaviest, then building 3 before 7 on a tie"
        );
        assert_eq!(stats.whole_deferred, 1);
        assert_eq!(state.pending.len(), 1);
        // The waiting set of island 1 is kept against a lighter one and replaced by a heavier one.
        let chosen = select(
            &mut state,
            vec![set(1, 7, 0, 1.0)],
            &|_| true,
            (1, u32::MAX),
            &mut stats,
        );
        assert_eq!(chosen.values().next().map(|s| s.contact_load), Some(5.0));
        state
            .pending
            .insert(set(1, 7, 0, 5.0).island, set(1, 7, 0, 5.0));
        let chosen = select(
            &mut state,
            vec![set(1, 7, 0, 8.0)],
            &|_| true,
            (1, u32::MAX),
            &mut stats,
        );
        assert_eq!(chosen.values().next().map(|s| s.contact_load), Some(8.0));
        // A set of an island that is gone is dropped.
        state
            .pending
            .insert(set(4, 1, 0, 1.0).island, set(4, 1, 0, 1.0));
        let chosen = select(
            &mut state,
            Vec::new(),
            &|_| false,
            (1, u32::MAX),
            &mut stats,
        );
        assert!(chosen.is_empty() && state.pending.is_empty());
        // The block budget: the most loaded set always, the next only while it fits.
        let big = |island, load| Snapshot {
            inertial: vec![(0, DVec3::ZERO, DVec3::ZERO); 10],
            ..set(island, 1, island, load)
        };
        let chosen = select(
            &mut state,
            vec![big(5, 9.0), big(6, 8.0), set(7, 1, 7, 7.0)],
            &|_| true,
            (4, 10),
            &mut stats,
        );
        let mut picked: Vec<u32> = chosen.keys().map(|e| e.index_u32()).collect();
        picked.sort_unstable();
        assert_eq!(
            picked,
            vec![5, 7],
            "the first always, the second over budget waits"
        );
    }

    /// The island index of the held contacts answers `held_of` as the filter over every held
    /// contact, order included, after every insert, re-insert with another island, end and
    /// retain of a seeded sequence.
    #[test]
    fn held_index_matches_the_filter() {
        let e = |n: u32| Entity::from_raw_u32(n).unwrap();
        let contact = |island: u32, block: u32| HeldContact {
            island: e(island),
            root: e(100),
            block,
            points: Vec::new(),
            step: 0,
            other: e(101),
            on: None,
            holds: false,
        };
        let islands = [1u32, 2, 3, 4];
        let mut state = WholeBodyState::default();
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let mut reinserts = 0;
        for n in 0..4000u32 {
            let key = (e(10 + next(12) as u32), e(30 + next(6) as u32));
            match next(10) {
                0..=5 => {
                    let island = islands[next(4) as usize];
                    reinserts +=
                        usize::from(state.held.get(&key).is_some_and(|h| h.island != e(island)));
                    state.hold(key, contact(island, n));
                }
                6..=8 => state.end(key),
                _ => {
                    let gone = islands[next(4) as usize];
                    state.retain_islands(|i| i != e(gone));
                }
            }
            for &i in &islands {
                let indexed: Vec<_> = state.held_of(e(i)).cloned().collect();
                let filtered: Vec<_> = state
                    .held
                    .values()
                    .filter(|h| h.island == e(i))
                    .cloned()
                    .collect();
                assert_eq!(indexed, filtered, "island {i}");
                assert_eq!(state.held_scan(e(i)), filtered.len());
            }
        }
        assert!(
            reinserts > 0,
            "GATE broken: no re-insert with another island"
        );
    }

    #[test]
    fn members_key_tells_block_sets_apart() {
        assert_eq!(members_key(&[1, 2, 3]), members_key(&[1, 2, 3]));
        assert_ne!(members_key(&[1, 2, 3]), members_key(&[1, 2]));
        assert_ne!(members_key(&[1, 2, 3]), members_key(&[1, 2, 4]));
    }
}
