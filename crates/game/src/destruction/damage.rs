//! Damage of a static compound building: a hit wakes a damage zone into welded dynamic blocks.
//!
//! One op per building is in flight at a time, driven by `advance_destruction` in
//! `FixedPostUpdate` after the plugin's break pass:
//! 1. **Wake start**: the zone (`Structure::damage_zone_world` over the blocks still in the
//!    compound) is moved out of the compound with `DetachIsland { motion: Static }` into an empty
//!    destination. Before it is queued, every destruction weld naming the root is despawned and
//!    withheld (any constraint on the parent blocks a detach); the dynamic bodies it held get
//!    `GravityScale(0)` until the welds come back.
//! 2. **Wake commit** (the destination has a body): the destination and the moved children are
//!    despawned and the zone is respawned as one dynamic body per block at the same poses, in the
//!    same update, so static and dynamic geometry never coexist natively. The zone's welds are
//!    spawned (inner, ground and edge bonds), the withheld welds come back to the bonds' current
//!    ends with their armed state, and the held bodies get their gravity back.
//!
//! 3. **Islands** (`islands`): the static parts the zone cuts off the ground (static-only
//!    grounding, `ungrounded_static_islands`) are found at wake start. While they are pending the
//!    zone bodies are held at `GravityScale(0)` and its edge welds to the compound are withheld;
//!    then every island leaves the compound as one dynamic body (`DetachIsland { motion: Dynamic }`,
//!    mass clamped at `MAX_MASS`): all islands of a zone in one op and one `Prepare`, lowest
//!    first; each fails alone. Only after the last one the withheld welds come back and gravity
//!    returns. Weld breaks trigger the same island check once no op is in flight.
//!
//! Welds are force-only and spawned unarmed (`welds`). A plugin `DetachFailed` for a wake
//! destination aborts the op, drops the pending islands and brings the withheld welds and gravity
//! back. A failed island destination is despawned while the other islands of its op still commit;
//! a failed island's blocks stay in the static compound until a later weld break re-runs the
//! island check. A refused hit or island check warns with its counts (a hit that reaches no static block
//! only logs at debug level). Every step of this is recorded in `DestructionLog` as typed entries.
//!
//! Hits come from two sources: the debug `DamageHit` (read in `Update` by `enqueue_hits`) and
//! impacts (`impact::queue_impacts`, `FixedPostUpdate` before this state machine): a flagged
//! body's contact on a static block whose estimated impulse and impactor speed change pass
//! `impact` in `destruction.ron` queues a hit centred on that block. Impact hits run on the fixed
//! clock, so they land at the same step for every number of ticks per update; both kinds take the
//! same wake path (caps, islands, welds, arming). An impact hit whose block left the static
//! compound before its wake starts is dropped (its zone would be the block's neighbours).
//!
//! 4. **Lifetime** (`lifetime`), every tick before the caps are counted: bodies under the kill
//!    plane or off the ground square are removed with their welds, and resting weld components
//!    that no weld ties to the root merge into the building's static rubble compound. The caps
//!    count only the bodies still live.

use super::config::DestructionConfig;
use super::islands::{finish_drop_island, start_drop_islands, ungrounded_static_islands};
use super::lifetime::{Live, Rest, Still, apply_lifetime, rest_steps};
use super::welds::{
    DestructionWeld, arm_and_push, release_withheld, spawn_weld, update_pushes, withhold_root_welds,
};
use super::{CompoundBlocks, CompoundShapes, DestructibleStructure};
use crate::city::{City, CitySetup};
use crate::proving_ground::GroundCollider;
use bevy::ecs::lifecycle::HookContext;
use bevy::ecs::system::SystemParam;
use bevy::ecs::world::DeferredWorld;
use bevy::prelude::*;
use oxijolt_bevy::{
    CollisionLayer, DetachError, DetachFailed, DetachIsland, Friction, GravityScale, JointBroken,
    JoltEntities, JoltWorld, Mass, PhysicsStep, RigidBody, StableId,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use structure::{BondEnd, Structure, StructureState};

/// Where a block of a damaged building lives now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockHome {
    /// A child of the static compound root.
    Static,
    /// Its own dynamic zone body.
    Zone(Entity),
    /// A child of a dynamic island body.
    Island(Entity),
    /// A child of the building's static rubble compound (this root).
    Rubble(Entity),
    /// Removed.
    Gone,
}

impl BlockHome {
    /// The body the block belongs to: the root for static blocks.
    pub fn body(self, root: Entity) -> Option<Entity> {
        match self {
            Self::Static => Some(root),
            Self::Zone(e) | Self::Island(e) => Some(e),
            Self::Rubble(_) | Self::Gone => None,
        }
    }

    pub fn is_dynamic(self) -> bool {
        matches!(self, Self::Zone(_) | Self::Island(_))
    }
}

/// A debug hit at `center` (world). `direction` is the push direction of the woken zone; a zero
/// direction wakes the zone without a push. `radius` overrides `hit.radius` of the config.
#[derive(Message, Clone, Copy, Debug, PartialEq)]
pub struct DamageHit {
    pub center: Vec3,
    pub direction: Vec3,
    pub radius: Option<f32>,
}

/// Where a hit came from: it picks the push acceleration of its zone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HitSource {
    /// A `DamageHit` (`hit` in `destruction.ron`).
    Debug,
    /// An impact on a static block (`impact` in `destruction.ron`).
    Impact,
}

/// One hit queued on a building, with the zone radius in force when it was queued. `block` is the
/// hit block of an impact, `None` for a debug hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub center: Vec3,
    pub direction: Vec3,
    pub radius: f32,
    pub source: HitSource,
    pub block: Option<u32>,
}

/// The op in flight on a building.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    /// The zone `blocks` is being detached into the static destination `dest`.
    Wake {
        dest: Entity,
        blocks: Vec<u32>,
        hit: Hit,
    },
    /// The islands `drops` are being detached, all in one `Prepare`; `done` holds the
    /// destinations that committed or failed.
    DropIslands {
        drops: Vec<IslandDrop>,
        done: BTreeSet<Entity>,
    },
}

/// One island of a `DropIslands` op: its `blocks` (total block mass `mass_sum`, kg) are being
/// detached into the dynamic destination `dest`.
#[derive(Clone, Debug, PartialEq)]
pub struct IslandDrop {
    pub dest: Entity,
    pub blocks: Vec<u32>,
    pub mass_sum: f64,
}

impl Op {
    /// The destinations still waiting for their detach.
    pub fn dests(&self) -> Vec<Entity> {
        match self {
            Self::Wake { dest, .. } => vec![*dest],
            Self::DropIslands { drops, done } => drops
                .iter()
                .map(|d| d.dest)
                .filter(|dest| !done.contains(dest))
                .collect(),
        }
    }
}

/// One woken zone: its blocks, its hit, when it armed and until which step it is pushed.
#[derive(Clone, Debug, PartialEq)]
pub struct Zone {
    pub blocks: Vec<u32>,
    pub hit: Hit,
    pub armed_at: Option<u64>,
    pub push_until: Option<u64>,
    /// Zone bodies still pushed.
    pub pushed: BTreeSet<Entity>,
}

/// The damage of one compound building, on its root; inserted by its first hit. Despawning the
/// root (or removing this) despawns every body, weld and destination it owns.
#[derive(Component, Clone, Debug)]
#[component(on_remove = despawn_owned)]
pub struct BuildingDamage {
    pub state: StructureState,
    /// Per block id.
    pub home: Vec<BlockHome>,
    /// Live destruction welds by bond id.
    pub welds: BTreeMap<u32, Entity>,
    /// Bonds whose live weld has its `BreakableJoint`.
    pub armed: BTreeSet<u32>,
    /// Bonds whose weld is withheld while an op is in flight, with their armed state.
    pub withheld: BTreeMap<u32, bool>,
    /// Bodies at `GravityScale(0)` until the withheld welds come back.
    pub held: BTreeSet<Entity>,
    pub op: Option<Op>,
    /// Static islands still to detach, lowest first; the withheld welds wait for them.
    pub pending_islands: VecDeque<Vec<u32>>,
    /// A weld broke since the last island check.
    pub recheck: bool,
    /// Hits waiting for the op in flight.
    pub hits: VecDeque<Hit>,
    pub zones: Vec<Zone>,
    /// `PhysicsStep` of the last op finish: the arming clock.
    pub clock: u64,
    /// Per live zone or island body that sleeps: the step it fell asleep at.
    pub rest: BTreeMap<Entity, u64>,
    /// Per live zone or island body: its still anchor and still clock (`lifetime::track_still`).
    pub still: BTreeMap<Entity, Still>,
    /// The building's static rubble compound, once something merged.
    pub rubble: Option<Entity>,
    /// World bounds of the rubble children (centres widened by their half-diagonals).
    pub rubble_bounds: Option<(Vec3, Vec3)>,
    /// The rubble cannot grow any more (warned once).
    pub rubble_full: bool,
    /// Blocks removed by the kill plane.
    pub killed: u64,
    /// An impact hit was refused for a cap since the last op finished (warned once).
    pub impact_warned: bool,
}

impl BuildingDamage {
    pub fn new(structure: &Structure) -> Self {
        Self {
            state: structure.intact_state(),
            home: vec![BlockHome::Static; structure.blocks().len()],
            welds: BTreeMap::new(),
            armed: BTreeSet::new(),
            withheld: BTreeMap::new(),
            held: BTreeSet::new(),
            op: None,
            pending_islands: VecDeque::new(),
            recheck: false,
            hits: VecDeque::new(),
            zones: Vec::new(),
            clock: 0,
            rest: BTreeMap::new(),
            still: BTreeMap::new(),
            rubble: None,
            rubble_bounds: None,
            rubble_full: false,
            killed: 0,
            impact_warned: false,
        }
    }

    /// Blocks still in the static compound, per block id.
    pub fn static_mask(&self) -> Vec<bool> {
        self.home.iter().map(|h| *h == BlockHome::Static).collect()
    }

    /// The bodies the two ends of `bond` belong to now (the ground for a ground end), or `None`
    /// when no weld is needed: an end is gone, both ends are one body, or neither end is dynamic.
    pub fn weld_ends(
        &self,
        structure: &Structure,
        bond: u32,
        root: Entity,
        ground: Option<Entity>,
    ) -> Option<(Entity, Entity)> {
        let bond = &structure.bonds()[bond as usize];
        let a = self.home[bond.a as usize];
        let (b, b_dynamic) = match bond.b {
            BondEnd::Ground => (ground?, false),
            BondEnd::Block(b) => {
                let home = self.home[b as usize];
                (home.body(root)?, home.is_dynamic())
            }
        };
        if !(a.is_dynamic() || b_dynamic) {
            return None;
        }
        let a = a.body(root)?;
        if a == b {
            return None;
        }
        // Ground first, as the proving-ground building does.
        Some(if bond.b == BondEnd::Ground {
            (b, a)
        } else {
            (a, b)
        })
    }

    /// Every entity this damage owns: welds, zone and island bodies, the op's destinations, the
    /// rubble root (its children go with it).
    fn owned(&self) -> Vec<Entity> {
        let mut out: BTreeSet<Entity> = self.welds.values().copied().collect();
        out.extend(self.rubble);
        for home in &self.home {
            if let BlockHome::Zone(e) | BlockHome::Island(e) = *home {
                out.insert(e);
            }
        }
        if let Some(op) = &self.op {
            out.extend(op.dests());
        }
        out.into_iter().collect()
    }
}

fn despawn_owned(mut world: DeferredWorld, ctx: HookContext) {
    let Some(owned) = world
        .get::<BuildingDamage>(ctx.entity)
        .map(BuildingDamage::owned)
    else {
        return;
    };
    let mut commands = world.commands();
    for entity in owned {
        commands.entity(entity).try_despawn();
    }
}

/// The empty destination a zone is detached into, on `layers::BUILDING`: building matter in place
/// until its zone bodies replace it.
#[derive(Component, Clone, Copy, Debug)]
pub struct WakeDestination {
    pub building: Entity,
}

/// One woken block: its own dynamic body.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZoneBlock {
    pub building: Entity,
    pub block: u32,
}

/// On a damaged root: the blocks still in its static compound, per block id. Changed at every
/// commit; the building meshes are rebuilt from it.
#[derive(Component, Clone, Debug)]
pub struct StaticMask(pub Arc<[bool]>);

/// Why a hit changed nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// No static block within the radius.
    Empty,
    /// The zone would exceed `max_destruction_bodies` live zone bodies.
    Cap,
    /// The islands it cuts off would exceed `max_islands_in_flight` live island bodies.
    Islands,
}

/// One destruction event. `building` is the root's `StableId`.
#[derive(Clone, Debug, PartialEq)]
pub enum LogEntry {
    Wake {
        step: u64,
        building: u64,
        blocks: Vec<u32>,
    },
    /// An island committed as one dynamic body: its blocks, the sum of their masses and the
    /// `Mass` it got (the sum clamped at `MAX_MASS`).
    Island {
        step: u64,
        building: u64,
        blocks: Vec<u32>,
        mass_sum: f64,
        mass: f32,
        clamped: bool,
    },
    Break {
        step: u64,
        building: u64,
        bond: u32,
        force_bits: u32,
    },
    Refused {
        step: u64,
        building: u64,
        reason: Refusal,
    },
    Failed {
        step: u64,
        building: u64,
        error: DetachError,
    },
    /// Resting blocks merged into the building's rubble compound (ascending).
    Rubble {
        step: u64,
        building: u64,
        blocks: Vec<u32>,
    },
    /// Blocks removed by the kill plane, or by model D's debris budget (an island that rested on
    /// neither the ground nor rubble) (ascending).
    Killed {
        step: u64,
        building: u64,
        blocks: Vec<u32>,
    },
    /// The weld of `bond` between a pushed zone body and an island body was removed (or not
    /// re-added) when the push started or the island's welds came back: a pushed zone does not hold
    /// the island. The bond is broken in the state; this is not a `Break`.
    Released { step: u64, building: u64, bond: u32 },
    /// An impact queued as a hit on `block`: the step of the contact's start, its estimated normal
    /// impulse (N·s), the zone radius (m) and the push direction (unit, into the building).
    Impact {
        step: u64,
        building: u64,
        block: u32,
        impulse_bits: u32,
        radius_bits: u32,
        direction_bits: [u32; 3],
    },
    /// Model D: a converged gravity epoch was decided; `iterations` were spent in the slice that
    /// converged.
    Epoch {
        step: u64,
        building: u64,
        epoch: u64,
        iterations: u32,
    },
    /// Model D: a bond broke from its stress: the mode with the largest stress over fatal and that
    /// ratio (on the remaining area, before the decision).
    BondBroken {
        step: u64,
        building: u64,
        bond: u32,
        mode: stress::Mode,
        cause: BreakCause,
        ratio_bits: u64,
    },
    /// Model D: parts queued to leave the static compound (`island` `None`) or the island body
    /// `island` in one detach: islands (each ascending; from the compound the ungrounded ones,
    /// lowest first) and the fragment blocks (ascending).
    Separated {
        step: u64,
        building: u64,
        island: Option<Entity>,
        islands: Vec<Vec<u32>>,
        fragments: Vec<u32>,
    },
    /// Model D: a fragment block left the compound; its `pieces` got their bodies.
    Fragmented {
        step: u64,
        building: u64,
        block: u32,
        pieces: u32,
    },
    /// Model D: the blocks of a failed detach are static (and visible) again (ascending).
    Reverted {
        step: u64,
        building: u64,
        blocks: Vec<u32>,
    },
    /// Model D: fragment pieces removed by the kill plane, or by the debris budget (pieces that
    /// rested on neither the ground nor rubble), as (block, piece, mass kg).
    PiecesKilled {
        step: u64,
        building: u64,
        pieces: Vec<(u32, u32, f64)>,
    },
    /// Model D: resting fragment pieces merged into the building's rubble compound, as (block,
    /// piece).
    PiecesRubble {
        step: u64,
        building: u64,
        pieces: Vec<(u32, u32)>,
    },
    /// Model D: the impact pairs of one impactor body on one building in one tick, normalised to
    /// its momentum: `pairs` contacts kept, their raw sum (estimate × the island's mass factor,
    /// N·s), the momentum budget (N·s, `None` without a previous velocity) and the factor applied
    /// (`min(1, budget / raw)`).
    ImpactScaled {
        step: u64,
        building: u64,
        impactor: Entity,
        pairs: u32,
        raw_bits: u32,
        budget_bits: Option<u32>,
        scale_bits: u32,
    },
    /// Model D: the hinge of the island whose smallest block id is `first_block` formed or went.
    Hinge {
        step: u64,
        building: u64,
        first_block: u32,
        event: super::stress::hinge::HingeEvent,
    },
}

/// What broke a model D bond.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BreakCause {
    /// The decision of a converged gravity epoch.
    Gravity { epoch: u64 },
    /// An impact solve on the static compound.
    Impact,
    /// An impact solve on an island body.
    IslandImpact,
    /// The whole-body solve of a moving island (its inertia and every contact of the tick).
    IslandBody,
    /// A standing part overturns: its centre of mass lies past the edge of its ground support.
    Overturn,
}

#[derive(Resource, Clone, Debug, Default)]
pub struct DestructionLog(pub Vec<LogEntry>);

/// Queues every `DamageHit` on the buildings it reaches (`Update`): those with a live compound
/// body whose bounding circle (world x/z) lies within the hit radius of the center, and in model D
/// those with an island body whose bounding sphere does, in `StableId` order. The first hit of a
/// building inserts its `BuildingDamage`. Drains every frame.
pub fn enqueue_hits(
    mut reader: MessageReader<DamageHit>,
    mut commands: Commands,
    config: Res<DestructionConfig>,
    bodies: JoltEntities,
    // The last propagated pose: `Transform` is written in `Update` (by other plugins).
    islands: Query<&GlobalTransform, With<super::islands::IslandRoot>>,
    mut roots: Query<(
        Entity,
        &StableId,
        &DestructibleStructure,
        Option<&mut BuildingDamage>,
    )>,
) {
    let mut fresh: BTreeMap<u64, (Entity, BuildingDamage)> = BTreeMap::new();
    for message in reader.read() {
        let radius = message.radius.unwrap_or(config.hit.radius);
        let hit = Hit {
            center: message.center,
            direction: message.direction,
            radius,
            source: HitSource::Debug,
            block: None,
        };
        // An island body carries its blocks at their structure poses: they lie within the
        // structure's bounding sphere around the island's origin.
        let island_near = |d: &DestructibleStructure, damage: Option<&BuildingDamage>| {
            let Some(damage) = damage.filter(|_| config.model == super::DestructionModel::D) else {
                return false;
            };
            let mut reach = None;
            damage.home.iter().any(|home| {
                let BlockHome::Island(e) = *home else {
                    return false;
                };
                let r = *reach.get_or_insert_with(|| {
                    d.structure
                        .blocks()
                        .iter()
                        .map(|b| b.center.length() + b.half_extents.length())
                        .fold(0.0, f32::max)
                });
                islands
                    .get(e)
                    .is_ok_and(|t| t.translation().distance(hit.center) <= r + radius)
            })
        };
        let mut targets: Vec<(u64, Entity)> = roots
            .iter()
            .filter(|(root, _, d, damage)| {
                let at = d.structure.frame().translation;
                (at.xz().distance(hit.center.xz()) <= d.reach + radius
                    && bodies.body_of(*root).is_some())
                    || island_near(d, damage.as_deref())
            })
            .map(|(root, id, _, _)| (id.0, root))
            .collect();
        targets.sort_unstable();
        for (id, root) in targets {
            let Ok((_, _, d, damage)) = roots.get_mut(root) else {
                continue;
            };
            match damage {
                Some(mut damage) => damage.hits.push_back(hit),
                None => fresh
                    .entry(id)
                    .or_insert_with(|| (root, BuildingDamage::new(&d.structure)))
                    .1
                    .hits
                    .push_back(hit),
            }
        }
    }
    for (_, (root, damage)) in fresh {
        commands.entity(root).try_insert(damage);
    }
}

/// What `advance_destruction` reads and writes besides the buildings.
#[derive(SystemParam)]
pub struct Advance<'w, 's> {
    pub commands: Commands<'w, 's>,
    pub step: Res<'w, PhysicsStep>,
    pub config: Res<'w, DestructionConfig>,
    pub setup: Res<'w, CitySetup>,
    pub bodies: JoltEntities<'w, 's>,
    pub jolt: Res<'w, JoltWorld>,
    pub shapes: ResMut<'w, CompoundShapes>,
    pub log: ResMut<'w, DestructionLog>,
    pub ground: Query<'w, 's, Entity, With<GroundCollider>>,
    pub transforms: Query<'w, 's, &'static Transform>,
    pub city: Option<Res<'w, City>>,
    pub fixed: Res<'w, Time<Fixed>>,
    /// Model D's fracture pattern library (`fragment.mode: Pattern` only).
    pub library: Option<Res<'w, super::stress::PieceLibrary>>,
    /// Where resting debris stays dynamic (`live_zone`).
    pub live_zones: super::live_zone::LiveZones<'w, 's>,
}

type Roots<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static StableId,
        &'static DestructibleStructure,
        &'static CompoundBlocks,
        &'static mut BuildingDamage,
    ),
>;

/// The destruction state machine (`FixedPostUpdate`, after the plugin's break pass): records weld
/// breaks, applies the debris lifetime, aborts ops whose detach failed, finishes committed wakes,
/// starts the next queued hit, arms settled zones and pushes them. Buildings in `StableId` order.
/// Readers drain every tick.
pub fn advance_destruction(
    mut ctx: Advance,
    mut broken: MessageReader<JointBroken>,
    mut failed: MessageReader<DetachFailed>,
    mut roots: Roots,
    welds: Query<&DestructionWeld>,
) {
    let step = ctx.step.get();
    for message in broken.read() {
        let Ok(weld) = welds.get(message.joint) else {
            continue;
        };
        let Ok((_, id, _, _, mut damage)) = roots.get_mut(weld.building) else {
            continue;
        };
        if damage.welds.get(&weld.bond) != Some(&message.joint) {
            continue;
        }
        damage.welds.remove(&weld.bond);
        damage.armed.remove(&weld.bond);
        damage.state.break_bond(weld.bond);
        damage.recheck = true;
        // A broken weld stays as a disabled joint, and any joint on a compound parent blocks its
        // detaches: despawn it.
        ctx.commands.entity(message.joint).try_despawn();
        ctx.log.0.push(LogEntry::Break {
            step: message.step,
            building: id.0,
            bond: weld.bond,
            force_bits: message.force.to_bits(),
        });
    }
    let failures: BTreeMap<Entity, DetachError> =
        failed.read().map(|m| (m.target, m.error.clone())).collect();

    let mut order: Vec<(u64, Entity)> = roots.iter().map(|(e, id, ..)| (id.0, e)).collect();
    order.sort_unstable();
    let ground = ctx.ground.single().ok();
    let rest = Rest {
        asleep_steps: rest_steps(ctx.config.lifetime.rest_seconds, ctx.fixed.timestep()),
        still_steps: rest_steps(ctx.config.lifetime.still_seconds, ctx.fixed.timestep()),
        still_m: ctx.config.lifetime.still_m,
        creep_m: ctx.config.lifetime.still_creep_m,
    };
    let ground_half = ctx.city.as_ref().map(|c| c.layout.ground_size / 2.0);
    for &(id, root) in &order {
        let Ok((_, _, destructible, compound, mut damage)) = roots.get_mut(root) else {
            continue;
        };
        let b = Building {
            structure: Arc::clone(&destructible.structure),
            compound,
            root,
            id,
            ground,
        };
        apply_lifetime(
            &mut ctx,
            &mut damage,
            &b,
            rest,
            ground_half,
            None,
            false,
            (None, None),
        );
    }
    let mut live = Live::default();
    for (.., d) in &roots {
        live.add(Live::of(d));
    }
    for (id, root) in order {
        let Ok((_, _, destructible, compound, mut damage)) = roots.get_mut(root) else {
            continue;
        };
        let b = Building {
            structure: Arc::clone(&destructible.structure),
            compound,
            root,
            id,
            ground,
        };
        let damage = &mut *damage;
        update_pushes(&mut ctx, damage, &b.structure, root, ground);
        match damage.op.clone() {
            Some(Op::Wake { dest, blocks, hit }) => {
                if let Some(error) = failures.get(&dest) {
                    ctx.log.0.push(LogEntry::Failed {
                        step,
                        building: id,
                        error: error.clone(),
                    });
                    ctx.commands.entity(dest).try_despawn();
                    damage.pending_islands.clear();
                    end_ops(&mut ctx, damage, &b);
                } else if ctx.bodies.body_of(dest).is_some() {
                    finish_wake(&mut ctx, damage, &b, dest, blocks, hit);
                    start_pending_islands_or_end(&mut ctx, damage, &b);
                }
            }
            Some(Op::DropIslands { drops, mut done }) => {
                // Failures first, then commits, each in `drops` order; outcomes accumulate over
                // ticks until every destination has one.
                for drop in &drops {
                    if done.contains(&drop.dest) {
                        continue;
                    }
                    if let Some(error) = failures.get(&drop.dest) {
                        ctx.log.0.push(LogEntry::Failed {
                            step,
                            building: id,
                            error: error.clone(),
                        });
                        ctx.commands.entity(drop.dest).try_despawn();
                        done.insert(drop.dest);
                    }
                }
                for drop in &drops {
                    if !done.contains(&drop.dest) && ctx.bodies.body_of(drop.dest).is_some() {
                        let blocks = drop.blocks.clone();
                        finish_drop_island(&mut ctx, damage, &b, drop.dest, blocks, drop.mass_sum);
                        done.insert(drop.dest);
                    }
                }
                if done.len() == drops.len() {
                    end_ops(&mut ctx, damage, &b);
                } else {
                    damage.op = Some(Op::DropIslands { drops, done });
                }
            }
            None => {
                if std::mem::take(&mut damage.recheck) {
                    let islands =
                        ungrounded_static_islands(&b.structure, &damage.state, &damage.home);
                    if !islands.is_empty() {
                        if live.islands + islands.len() > ctx.config.max_islands_in_flight as usize
                        {
                            let at = Refused {
                                building: id,
                                reason: Refusal::Islands,
                                source: HitSource::Debug,
                            };
                            refuse(&mut ctx, damage, at, &live, 0, islands.len());
                        } else {
                            live.islands += islands.len();
                            damage.pending_islands = islands.into();
                            start_pending_islands_or_end(&mut ctx, damage, &b);
                            continue;
                        }
                    }
                }
                if let Some(hit) = damage.hits.pop_front() {
                    start_wake(&mut ctx, damage, &b, hit, &mut live);
                } else {
                    arm_and_push(&mut ctx, damage, &b.structure, id, root, ground);
                }
            }
        }
    }
}

/// A refused hit or break check: the building's `StableId`, why, and the hit's source (a break
/// check counts as `Debug`).
struct Refused {
    building: u64,
    reason: Refusal,
    source: HitSource,
}

/// Logs a refused hit or break check, and warns with the counts behind it; a hit that reaches no
/// static block logs only at debug level (a hit grazes every building it reaches). A refused
/// impact logs at debug level and warns once per building until its next op finishes (a falling
/// part hits many blocks).
fn refuse(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    refused: Refused,
    live: &Live,
    zone_blocks: usize,
    islands: usize,
) {
    let Refused {
        building,
        reason,
        source,
    } = refused;
    let text = format!(
        "destruction refused on building {building}: {reason:?}; would add {zone_blocks} zone bodies \
         to {} live (max_destruction_bodies {}) and {islands} islands to {} live \
         (max_islands_in_flight {}); live bodies are awake, resting less than \
         lifetime.rest_seconds, waiting for an op, or welded to their building (destruction.ron)",
        live.zone_bodies,
        ctx.config.max_destruction_bodies,
        live.islands,
        ctx.config.max_islands_in_flight,
    );
    let warn = match (reason, source) {
        (Refusal::Empty, _) => false,
        (_, HitSource::Debug) => true,
        (_, HitSource::Impact) => !std::mem::replace(&mut damage.impact_warned, true),
    };
    if warn {
        warn!("{text}");
    } else {
        debug!("{text} ({source:?} hit)");
    }
    ctx.log.0.push(LogEntry::Refused {
        step: ctx.step.get(),
        building,
        reason,
    });
}

/// One damaged building as the ops see it.
pub struct Building<'a> {
    pub structure: Arc<Structure>,
    pub compound: &'a CompoundBlocks,
    pub root: Entity,
    /// The root's `StableId`.
    pub id: u64,
    pub ground: Option<Entity>,
}

/// Starts the detach of every pending island in one op, or ends the building's ops: the withheld
/// welds come back, the held bodies get gravity, and the arming clock restarts.
fn start_pending_islands_or_end(ctx: &mut Advance, damage: &mut BuildingDamage, b: &Building) {
    if damage.pending_islands.is_empty() {
        end_ops(ctx, damage, b);
    } else {
        let islands = damage.pending_islands.drain(..).collect();
        start_drop_islands(ctx, damage, b, islands);
    }
}

fn end_ops(ctx: &mut Advance, damage: &mut BuildingDamage, b: &Building) {
    damage.op = None;
    damage.impact_warned = false;
    damage.clock = ctx.step.get();
    release_withheld(ctx, damage, &b.structure, b.id, b.root, b.ground);
}

/// Picks the zone of `hit` among the static blocks and queues its detach, or logs the refusal.
/// The static parts the zone cuts off the ground become the building's pending islands.
fn start_wake(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    b: &Building,
    hit: Hit,
    live: &mut Live,
) {
    let step = ctx.step.get();
    let structure = &*b.structure;
    if let Some(block) = hit.block
        && damage.home[block as usize] != BlockHome::Static
    {
        debug!(
            "impact on building {} block {block} dropped: the block left the static compound",
            b.id
        );
        return;
    }
    let mut statics = damage.state.clone();
    for (block, home) in (0u32..).zip(&damage.home) {
        if *home != BlockHome::Static {
            statics.remove_block(structure, block);
        }
    }
    let blocks = structure
        .damage_zone_world(&statics, hit.center, hit.radius)
        .map(|zone| zone.blocks)
        .unwrap_or_default();
    let islands = if blocks.is_empty() {
        Vec::new()
    } else {
        let mut after = damage.home.clone();
        for &block in &blocks {
            after[block as usize] = BlockHome::Gone;
        }
        ungrounded_static_islands(structure, &damage.state, &after)
    };
    let refusal = if blocks.is_empty() {
        Some(Refusal::Empty)
    } else if live.zone_bodies + blocks.len() > ctx.config.max_destruction_bodies as usize {
        Some(Refusal::Cap)
    } else if live.islands + islands.len() > ctx.config.max_islands_in_flight as usize {
        Some(Refusal::Islands)
    } else {
        None
    };
    if let Some(reason) = refusal {
        let at = Refused {
            building: b.id,
            reason,
            source: hit.source,
        };
        refuse(ctx, damage, at, live, blocks.len(), islands.len());
        return;
    }
    live.zone_bodies += blocks.len();
    live.islands += islands.len();
    damage.pending_islands = islands.into();
    withhold_root_welds(ctx, damage, structure, b.root, b.ground);
    let dest = ctx
        .commands
        .spawn((
            WakeDestination { building: b.root },
            CollisionLayer(crate::layers::BUILDING),
        ))
        .id();
    let children = blocks.iter().map(|&i| b.compound.0[i as usize]).collect();
    ctx.commands.entity(dest).queue(DetachIsland {
        children,
        motion: RigidBody::Static,
    });
    ctx.log.0.push(LogEntry::Wake {
        step,
        building: b.id,
        blocks: blocks.clone(),
    });
    damage.op = Some(Op::Wake { dest, blocks, hit });
}

/// The zone left the compound: replaces the destination by one dynamic body per block and welds
/// the zone. With islands pending, the zone bodies are held and its edge welds to the compound
/// withheld until the islands are out.
fn finish_wake(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    b: &Building,
    dest: Entity,
    blocks: Vec<u32>,
    hit: Hit,
) {
    let structure = &*b.structure;
    let hold = !damage.pending_islands.is_empty();
    // Takes the moved children along; the next `Prepare` removes it before creating the zone.
    ctx.commands.entity(dest).despawn();
    let frame = *structure.frame();
    let materials = &ctx.setup.structure.materials;
    for &index in &blocks {
        let block = &structure.blocks()[index as usize];
        let mut body = ctx.commands.spawn((
            ZoneBlock {
                building: b.root,
                block: index,
            },
            RigidBody::Dynamic,
            ctx.shapes.cuboid(block.half_extents),
            Mass(block.mass),
            Friction(materials.get(block.material).friction),
            Transform::from_translation(frame.to_world(block.center)).with_rotation(frame.rotation),
        ));
        if hold {
            body.insert(GravityScale(0.0));
            damage.held.insert(body.id());
        }
        damage.home[index as usize] = BlockHome::Zone(body.id());
    }
    let mut bonds = BTreeSet::new();
    for &index in &blocks {
        for &(_, bond) in structure.neighbours(index) {
            if damage.state.intact(bond)
                && !damage.welds.contains_key(&bond)
                && !damage.withheld.contains_key(&bond)
            {
                bonds.insert(bond);
            }
        }
    }
    for bond in bonds {
        if let Some((x, y)) = damage.weld_ends(structure, bond, b.root, b.ground) {
            if hold && (x == b.root || y == b.root) {
                damage.withheld.insert(bond, false);
            } else {
                let weld = spawn_weld(ctx, structure, b.root, bond, x, y);
                damage.welds.insert(bond, weld);
            }
        }
    }
    ctx.commands
        .entity(b.root)
        .try_insert(StaticMask(damage.static_mask().into()));
    damage.zones.push(Zone {
        blocks,
        hit,
        armed_at: None,
        push_until: None,
        pushed: BTreeSet::new(),
    });
}
