//! The impact watch of the impact gates (TASK-026): an independent selection of the impacts each
//! tick from the plugin's `CollisionStart` messages, and per-tick samples of the caps.
//!
//! The selection resolves a start's collider through `ChildOf` and the root's `CompoundBlocks` (not
//! the `CompoundBlock` marker the code reads), stamps a thrown box's first step from its native
//! body, reads the impactor's `Mass` from the world and applies the guard window, the speed floor,
//! the strongest start per block, the threshold, the busy blocks, the order and the caps of a
//! snapshot of the loaded `ImpactConfig` taken when the watch is added. The busy blocks and the
//! queue lengths are read from the damage record: they are inputs of the selection, not its output.

use crate::common::building::Laws;
use crate::common::model_c::log;
use bevy::prelude::*;
use game::destruction::config::ImpactConfig;
use game::destruction::lifetime::Live;
use game::destruction::{
    BuildingDamage, CompoundBlocks, DestructibleStructure, DestructionConfig, DestructionSystems,
    IslandRoot, LogEntry, Op, ZoneBlock,
};
use game::proving_ground::{ProvingGroundConfig, ThrownBox};
use oxijolt_bevy::{CollisionStart, JoltEntities, Mass, PhysicsStep, PhysicsSystems, StableId};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

pub const IMPACT_RECORD_LAW: &str = "impact record equals messages";
pub const LIVE_LAW: &str = "live zone bodies";
pub const CAP_LAW: &str = "caps hold";
pub const RATE_LAW: &str = "impact rate";

/// The guard window of the oracle, its own literal (not the code's `THROW_GUARD_STEPS`): a thrown
/// box makes no impact in its first step and the next one.
pub const GUARD_WINDOW_STEPS: u64 = 1;

/// Most violations kept per law (the first ones say enough).
const KEEP: usize = 8;

/// One side of a `CollisionStart` on a block of a compound root's static compound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    pub step: u64,
    pub building: u64,
    pub root: Entity,
    pub block: u32,
    pub impulse: Option<f32>,
    /// The body on the other side.
    pub impactor: Entity,
    pub mass: Option<f32>,
    /// The impactor is a thrown box.
    pub thrown: bool,
    /// A side of the start is a thrown box inside its guard window (or without a body yet).
    pub guarded: bool,
    /// Away from the impactor: `-normal` for a block of body 1, `+normal` for body 2.
    pub direction: Vec3,
}

/// One impact the watch expects as a `LogEntry::Impact`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Expected {
    pub step: u64,
    pub building: u64,
    pub block: u32,
    pub impulse_bits: u32,
    pub radius_bits: u32,
    pub direction_bits: [u32; 3],
}

#[derive(Resource)]
pub struct ImpactWatch {
    /// The loaded `impact` section when the watch was added.
    pub config: ImpactConfig,
    pub contacts: Vec<Contact>,
    pub expected: Vec<Expected>,
    /// Selected impacts the caps dropped (per building, per step, queue).
    pub dropped: u64,
    /// Per thrown box: the step it first had a native body.
    pub first_steps: BTreeMap<Entity, u64>,
    pub live_violations: Vec<String>,
    pub cap_violations: Vec<String>,
    pub rate_violations: Vec<String>,
    /// Ticks sampled, most zone bodies and most thrown boxes seen at once.
    pub sampled: u64,
    pub most_zone_bodies: usize,
    pub most_thrown: usize,
}

/// Adds the watch with a snapshot of the loaded impact config.
pub fn add_impact_watch(app: &mut App) {
    let config = app.world().resource::<DestructionConfig>().impact.clone();
    app.insert_resource(ImpactWatch {
        config,
        contacts: Vec::new(),
        expected: Vec::new(),
        dropped: 0,
        first_steps: BTreeMap::new(),
        live_violations: Vec::new(),
        cap_violations: Vec::new(),
        rate_violations: Vec::new(),
        sampled: 0,
        most_zone_bodies: 0,
        most_thrown: 0,
    })
    .add_systems(
        FixedPostUpdate,
        expect_impacts
            .after(PhysicsSystems::Breakables)
            .before(DestructionSystems::Impacts),
    )
    .add_systems(FixedPreUpdate, sample_caps);
}

pub fn watch(app: &App) -> &ImpactWatch {
    app.world()
        .get_resource::<ImpactWatch>()
        .expect("GATE BROKEN: impact watch not added")
}

/// The zone radius of `impulse` under `c`, computed here.
pub fn radius(impulse: f32, c: &ImpactConfig) -> f32 {
    (c.min_radius * (impulse / c.min_impulse).powf(c.radius_exponent))
        .clamp(c.min_radius, c.max_radius)
}

fn bits(v: Vec3) -> [u32; 3] {
    v.to_array().map(f32::to_bits)
}

/// Strongest first, then building, block, step, direction bits, impactor mass bits.
fn order(a: &Contact, b: &Contact) -> Ordering {
    let j = |c: &Contact| c.impulse.unwrap_or(f32::NEG_INFINITY);
    j(b).total_cmp(&j(a))
        .then(a.building.cmp(&b.building))
        .then(a.block.cmp(&b.block))
        .then(a.step.cmp(&b.step))
        .then_with(|| bits(a.direction).cmp(&bits(b.direction)))
        .then_with(|| a.mass.map(f32::to_bits).cmp(&b.mass.map(f32::to_bits)))
}

#[allow(clippy::too_many_arguments)]
fn expect_impacts(
    mut watch: ResMut<ImpactWatch>,
    mut reader: MessageReader<CollisionStart>,
    step: Res<PhysicsStep>,
    parents: Query<&ChildOf>,
    roots: Query<
        (&StableId, &CompoundBlocks, Option<&BuildingDamage>),
        With<DestructibleStructure>,
    >,
    masses: Query<&Mass>,
    thrown: Query<Entity, With<ThrownBox>>,
    bodies: JoltEntities,
) {
    let now = step.get();
    for e in &thrown {
        if bodies.body_of(e).is_some() {
            watch.first_steps.entry(e).or_insert(now);
        }
    }
    let first_steps = watch.first_steps.clone();
    let guarded = |e: Entity, at: u64| {
        thrown.contains(e)
            && first_steps
                .get(&e)
                .is_none_or(|&f| at <= f + GUARD_WINDOW_STEPS)
    };
    let mut fresh: Vec<Contact> = Vec::new();
    for start in reader.read() {
        let impulse = start.impact.normal_impulse();
        let g = guarded(start.entity1, start.step) || guarded(start.entity2, start.step);
        for (collider, impactor, sign) in [
            (start.collider1, start.entity2, -1.0),
            (start.collider2, start.entity1, 1.0),
        ] {
            let Ok(parent) = parents.get(collider) else {
                continue;
            };
            let root = parent.parent();
            let Ok((id, blocks, _)) = roots.get(root) else {
                continue;
            };
            let Some(block) = blocks.0.iter().position(|&c| c == collider) else {
                continue;
            };
            fresh.push(Contact {
                step: start.step,
                building: id.0,
                root,
                block: block as u32,
                impulse,
                impactor,
                mass: masses.get(impactor).ok().map(|m| m.0),
                thrown: thrown.contains(impactor),
                guarded: g,
                direction: sign * start.normal,
            });
        }
    }
    if fresh.is_empty() {
        return;
    }
    let c = watch.config.clone();
    let mut fast: Vec<Contact> = fresh
        .iter()
        .filter(|x| {
            !x.guarded
                && match (x.impulse, x.mass) {
                    (Some(j), Some(m)) => m.is_finite() && m > 0.0 && j / m >= c.min_speed,
                    _ => false,
                }
        })
        .copied()
        .collect();
    fast.sort_by(|a, b| {
        (a.building, a.block)
            .cmp(&(b.building, b.block))
            .then_with(|| order(a, b))
    });
    fast.dedup_by_key(|x| (x.building, x.block));
    fast.retain(|x| x.impulse.is_some_and(|j| j > c.min_impulse));
    let mut busy: BTreeSet<(u64, u32)> = BTreeSet::new();
    let mut waiting: BTreeMap<u64, usize> = BTreeMap::new();
    for (id, _, d) in &roots {
        let Some(d) = d else { continue };
        waiting.insert(id.0, d.hits.len());
        busy.extend(d.hits.iter().filter_map(|h| h.block).map(|b| (id.0, b)));
        if let Some(Op::Wake { blocks, .. }) = &d.op {
            busy.extend(blocks.iter().map(|&b| (id.0, b)));
        }
    }
    fast.retain(|x| !busy.contains(&(x.building, x.block)));
    fast.sort_by(order);
    let mut taken: BTreeMap<u64, usize> = BTreeMap::new();
    let mut chosen = 0usize;
    for x in fast {
        let n = taken.entry(x.building).or_default();
        if *n >= c.max_per_building_per_step as usize
            || chosen >= c.max_per_step as usize
            || waiting.get(&x.building).copied().unwrap_or(0) + *n
                >= c.max_queued_per_building as usize
        {
            watch.dropped += 1;
            continue;
        }
        *n += 1;
        chosen += 1;
        let j = x.impulse.unwrap_or_default();
        watch.expected.push(Expected {
            step: x.step,
            building: x.building,
            block: x.block,
            impulse_bits: j.to_bits(),
            radius_bits: radius(j, &c).to_bits(),
            direction_bits: bits(x.direction),
        });
    }
    watch.contacts.extend(fresh);
}

/// Before every tick: world zone bodies against the code's live count, and the caps (the live
/// configs, so lowering one live goes red).
#[allow(clippy::too_many_arguments)]
fn sample_caps(
    mut watch: ResMut<ImpactWatch>,
    step: Res<PhysicsStep>,
    zones: Query<&ZoneBlock>,
    islands: Query<(), With<IslandRoot>>,
    boxes: Query<(), With<ThrownBox>>,
    damages: Query<(&StableId, &BuildingDamage)>,
    config: Res<DestructionConfig>,
    pg: Res<ProvingGroundConfig>,
) {
    let at = step.get();
    let world_zone = zones.iter().count();
    let (mut code, mut in_flight) = (0, 0);
    for (id, d) in &damages {
        code += Live::of(d).zone_bodies;
        if let Some(Op::Wake { blocks, .. }) = &d.op {
            in_flight += blocks.len();
        }
        if d.hits.len() > watch.config.max_queued_per_building as usize
            && watch.rate_violations.len() < KEEP
        {
            let n = d.hits.len();
            watch
                .rate_violations
                .push(format!("step {at}: building {}: {n} hits queued", id.0));
        }
    }
    if world_zone + in_flight != code && watch.live_violations.len() < KEEP {
        watch.live_violations.push(format!(
            "step {at}: {world_zone} ZoneBlock entities + {in_flight} in flight, code counts {code}"
        ));
    }
    let n_islands = islands.iter().count();
    let n_boxes = boxes.iter().count();
    let over = [
        (
            world_zone,
            config.max_destruction_bodies as usize,
            "zone bodies",
        ),
        (
            n_islands,
            config.max_islands_in_flight as usize,
            "island bodies",
        ),
        (n_boxes, pg.throw.max_live as usize, "thrown boxes"),
    ];
    for (n, cap, what) in over {
        if n > cap && watch.cap_violations.len() < KEEP {
            watch
                .cap_violations
                .push(format!("step {at}: {n} {what}, cap {cap}"));
        }
    }
    watch.sampled += 1;
    watch.most_zone_bodies = watch.most_zone_bodies.max(world_zone);
    watch.most_thrown = watch.most_thrown.max(n_boxes);
}

/// The `Impact` entries of the record, in record order.
pub fn logged_impacts(app: &App) -> Vec<Expected> {
    log(app)
        .iter()
        .filter_map(|e| match *e {
            LogEntry::Impact {
                step,
                building,
                block,
                impulse_bits,
                radius_bits,
                direction_bits,
            } => Some(Expected {
                step,
                building,
                block,
                impulse_bits,
                radius_bits,
                direction_bits,
            }),
            _ => None,
        })
        .collect()
}

/// I3: the `Impact` entries equal the watch's own selection, entry by entry.
pub fn check_impact_record(app: &App, laws: &mut Laws) {
    let got = logged_impacts(app);
    let want = &watch(app).expected;
    let first = got.iter().zip(want).position(|(a, b)| a != b);
    laws.check(got == *want, || {
        format!(
            "{IMPACT_RECORD_LAW}: {} logged, {} expected; first difference at {first:?}: logged {:?}, expected {:?}",
            got.len(),
            want.len(),
            first.and_then(|i| got.get(i)).or(got.get(want.len())),
            first.and_then(|i| want.get(i)).or(want.get(got.len())),
        )
    });
}

/// R1: live count, caps and rates on every sampled tick, and the rate of the record.
pub fn check_caps(app: &App, laws: &mut Laws) {
    let w = watch(app);
    assert!(w.sampled > 0, "GATE BROKEN: no tick sampled");
    laws.check(w.live_violations.is_empty(), || {
        format!("{LIVE_LAW}: {:?}", w.live_violations)
    });
    laws.check(w.cap_violations.is_empty(), || {
        format!("{CAP_LAW}: {:?}", w.cap_violations)
    });
    let mut per_step: BTreeMap<u64, usize> = BTreeMap::new();
    let mut per_building: BTreeMap<(u64, u64), usize> = BTreeMap::new();
    for e in logged_impacts(app) {
        *per_step.entry(e.step).or_default() += 1;
        *per_building.entry((e.building, e.step)).or_default() += 1;
    }
    let c = &w.config;
    let mut bad: Vec<String> = w.rate_violations.clone();
    bad.extend(
        per_step
            .iter()
            .filter(|(_, n)| **n > c.max_per_step as usize)
            .map(|(s, n)| format!("step {s}: {n} impacts")),
    );
    bad.extend(
        per_building
            .iter()
            .filter(|(_, n)| **n > c.max_per_building_per_step as usize)
            .map(|((b, s), n)| format!("step {s}: building {b}: {n} impacts")),
    );
    laws.check(bad.is_empty(), || format!("{RATE_LAW}: {bad:?}"));
}
