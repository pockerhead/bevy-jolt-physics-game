//! Determinism gate of model C destruction (TASK-024, TASK-027): the destruction record (wakes,
//! islands with their masses, weld breaks with step, bond and force bits, rubble merges and kill
//! plane removals), the final pose bits of every island body and the pose bits of every rubble
//! block are equal for 1 and 3 Jolt workers, the single-threaded job system, and 1, 2 or 4 fixed ticks
//! per update. Synthetic t30x2x2 tower hit on its axis at level 0 at a fixed step with the shipped
//! push, watched to a fixed step about 20 s after the arming; and one city-on pair (seed 42, the
//! deterministic start): the narrowest building of at least 30 floors hit the same way, workers 1
//! with k = 1 against workers 3 with k = 4. Shipped debris lifetime: each reference holds a
//! `Rubble` entry.
//!
//! D1 (TASK-026), impact damage on, same variants against workers 1, k = 1: the t30x1x1 cascade
//! (axis hit at level 15, shipped push; the top lands on the remainder and its impacts wake zones
//! there), and one shipped throw at the t10x1x1 level-2 facade written after step `target - k`;
//! the records include the `Impact` entries and the thrown box's pose bits, and each reference
//! holds an `Impact` and a `Wake` after it.
//!
//! Sabotage (against the unsabotaged reference): the zone's weld entities respawned in reverse bond
//! order before their `Prepare`, or one zone body moved 1 mm before its `Prepare` (G5 and the D1
//! cascade): the records differ.
//! Run: `cargo test -p game --release --test city model_c_determinism:: -- --nocapture`

use crate::common;
use crate::model_c_gates;

use bevy::prelude::*;
use common::model_c::{city_app, city_lock, damage, hit, log, run_to, run_until_compounds};
use common::model_c::{open_app, spawn_tower, tower};
use common::{body_of, c_setup, oracle, steps};
use game::city::BuildingIndex;
use game::destruction::{BuildingDamage, DestructionWeld, LogEntry, RubbleBlock, ZoneBlock};
use game::physics::Jobs;
use game::proving_ground::{ThrowRequest, ThrownBox};
use model_c_gates::impact_scenes::{Shot, launch};
use model_c_gates::island::{Member, axis_point, island_pose_bits, island_scene, reach};
use model_c_gates::scenes::SITE;
use oxijolt_bevy::{FixedJoint, JointSolverOverrides};
use structure::Structure;

const MEMBER: Member = Member {
    name: "t30x2x2",
    floors: 30,
    bays: (2, 2),
    level: 0,
};
/// Fixed end step: the zone arms near step 88; 20 s more, rounded up to a multiple of 4.
const END_STEP: u64 = 1376;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Sabotage {
    None,
    ReversedWelds,
    MovedZoneBody,
}

type Record = (Vec<LogEntry>, Vec<(u32, [u32; 7])>, Vec<(u32, [u32; 7])>);

/// The pose bits of every rubble block of `root` (translation, rotation), by block.
fn rubble_pose_bits(app: &mut App, root: Entity) -> Vec<(u32, [u32; 7])> {
    let world = app.world_mut();
    let mut out: Vec<(u32, [u32; 7])> = world
        .query::<(&RubbleBlock, &Transform)>()
        .iter(world)
        .filter(|(b, _)| b.building == root)
        .map(|(b, t)| {
            let (p, r) = (t.translation, t.rotation);
            (
                b.block,
                [p.x, p.y, p.z, r.x, r.y, r.z, r.w].map(f32::to_bits),
            )
        })
        .collect();
    out.sort_unstable();
    out
}

fn record(app: &mut App, root: Entity) -> Record {
    (
        log(app).to_vec(),
        island_pose_bits(app, root),
        rubble_pose_bits(app, root),
    )
}

/// After the update that spawned the zone bodies (none has a native body yet), once.
fn perturb(app: &mut App, root: Entity, sabotage: Sabotage, done: &mut bool) {
    if *done || sabotage == Sabotage::None {
        return;
    }
    let world = app.world_mut();
    let zone: Vec<Entity> = world
        .query::<(Entity, &ZoneBlock)>()
        .iter(world)
        .filter(|(_, z)| z.building == root)
        .map(|(e, _)| e)
        .collect();
    if zone.is_empty() || body_of(app, zone[0]).is_some() {
        return;
    }
    *done = true;
    let world = app.world_mut();
    match sabotage {
        Sabotage::None => {}
        Sabotage::MovedZoneBody => {
            let mut t = world.get_mut::<Transform>(zone[0]).expect("zone transform");
            t.translation.x += 1e-3;
        }
        Sabotage::ReversedWelds => {
            let welds: Vec<(
                Entity,
                DestructionWeld,
                FixedJoint,
                Option<JointSolverOverrides>,
            )> = world
                .query::<(
                    Entity,
                    &DestructionWeld,
                    &FixedJoint,
                    Option<&JointSolverOverrides>,
                )>()
                .iter(world)
                .filter(|(_, w, ..)| w.building == root)
                .map(|(e, w, j, o)| (e, *w, j.clone(), o.cloned()))
                .collect();
            let mut welds = welds;
            welds.sort_by_key(|w| std::cmp::Reverse(w.1.bond));
            for (e, w, j, o) in welds {
                world.despawn(e);
                let mut new = world.spawn((w, j));
                if let Some(o) = o {
                    new.insert(o);
                }
                let id = new.id();
                world
                    .get_mut::<BuildingDamage>(root)
                    .expect("damage")
                    .welds
                    .insert(w.bond, id);
            }
        }
    }
}

fn synthetic(jobs: Jobs, k: u32, sabotage: Sabotage) -> Record {
    let mut setup = c_setup();
    setup.physics.jobs = jobs;
    let mut done = false;
    let mut sc = island_scene(setup, MEMBER, true, k, Some(END_STEP), |app, root| {
        perturb(app, root, sabotage, &mut done)
    });
    assert!(
        sabotage == Sabotage::None || done,
        "GATE BROKEN: sabotage {sabotage:?} not applied"
    );
    assert_eq!(steps(&sc.app), END_STEP, "GATE BROKEN: end step");
    let root = sc.root;
    record(&mut sc.app, root)
}

fn breaks(r: &Record) -> usize {
    r.0.iter()
        .filter(|e| matches!(e, LogEntry::Break { .. }))
        .count()
}

fn merges(r: &Record) -> usize {
    r.0.iter()
        .filter(|e| matches!(e, LogEntry::Rubble { .. }))
        .count()
}

fn islands(r: &Record) -> usize {
    r.0.iter()
        .filter(|e| matches!(e, LogEntry::Island { .. }))
        .count()
}

#[test]
fn g5_synthetic_records_equal_across_workers_and_chunking() {
    let reference = synthetic(Jobs::JoltPool { workers: 1 }, 1, Sabotage::None);
    assert!(
        breaks(&reference) > 0 && islands(&reference) > 0 && merges(&reference) > 0,
        "GATE BROKEN: no break, island or rubble merge in the reference"
    );
    let variants = [
        (Jobs::JoltPool { workers: 3 }, 1),
        (Jobs::SingleThreaded, 1),
        (Jobs::JoltPool { workers: 3 }, 2),
        (Jobs::JoltPool { workers: 3 }, 4),
    ];
    for (jobs, k) in variants {
        let got = synthetic(jobs, k, Sabotage::None);
        assert!(
            got == reference,
            "G5: {jobs:?} k={k} differs: {} vs {} entries, poses {:?} vs {:?}",
            got.0.len(),
            reference.0.len(),
            got.1,
            reference.1
        );
    }
    println!(
        "GATE determinism profile=release member={} entries={} breaks={} islands={} merges={} rubble_blocks={} variants={}",
        MEMBER.name,
        reference.0.len(),
        breaks(&reference),
        islands(&reference),
        merges(&reference),
        reference.2.len(),
        variants.len()
    );
}

#[test]
fn sabotage_reversed_welds_change_the_record() {
    let reference = synthetic(Jobs::JoltPool { workers: 1 }, 1, Sabotage::None);
    let got = synthetic(Jobs::JoltPool { workers: 1 }, 1, Sabotage::ReversedWelds);
    assert!(got != reference, "sabotage stayed equal");
}

#[test]
fn sabotage_moved_zone_body_changes_the_record() {
    let reference = synthetic(Jobs::JoltPool { workers: 1 }, 1, Sabotage::None);
    let got = synthetic(Jobs::JoltPool { workers: 1 }, 1, Sabotage::MovedZoneBody);
    assert!(got != reference, "sabotage stayed equal");
}

// ---- city-on pair -------------------------------------------------------------------------------

/// The city hit is queued after this step (the compounds are done at step 36; a multiple of 4).
const CITY_HIT_STEP: u64 = 64;
const CITY_END_STEP: u64 = CITY_HIT_STEP + 1280;

/// The narrowest (smallest footprint radius) seed-42 building of at least 30 floors.
pub fn tall_building(structures: &[Structure]) -> u32 {
    let floors = |s: &Structure| s.blocks().iter().map(|b| b.level).max().unwrap_or(0) + 1;
    (0u32..)
        .zip(structures)
        .filter(|(_, s)| floors(s) >= 30)
        .min_by(|a, b| reach(a.1).total_cmp(&reach(b.1)).then(a.0.cmp(&b.0)))
        .map(|(i, _)| i)
        .expect("GATE BROKEN: no building of 30 floors")
}

fn city(jobs: Jobs, k: u32) -> (Record, u32) {
    let mut setup = c_setup();
    setup.physics.jobs = jobs;
    let (_, structures) = oracle(&setup);
    let index = tall_building(&structures);
    let s = &structures[index as usize];
    setup.destruction.hit.radius = reach(s) + 0.5;
    let mut app = city_app(setup, k);
    run_until_compounds(&mut app);
    // The hit is queued in the `Update` of the update that ends at `CITY_HIT_STEP`, for every k.
    run_to(&mut app, CITY_HIT_STEP - u64::from(k));
    let root = app.world().resource::<BuildingIndex>().0[index as usize];
    hit(&mut app, axis_point(s, 0), Vec3::X);
    run_to(&mut app, CITY_END_STEP);
    assert!(damage(&app, root).is_some(), "GATE BROKEN: the hit missed");
    (record(&mut app, root), index)
}

#[test]
fn g5_city_records_equal_across_workers_and_chunking() {
    let _lock = city_lock();
    let (reference, index) = city(Jobs::JoltPool { workers: 1 }, 1);
    assert!(
        breaks(&reference) > 0 && merges(&reference) > 0,
        "GATE BROKEN: no break or rubble merge in the city reference (building {index})"
    );
    let (got, _) = city(Jobs::JoltPool { workers: 3 }, 4);
    assert!(
        got == reference,
        "G5 city: workers 3 k=4 differs: {} vs {} entries",
        got.0.len(),
        reference.0.len()
    );
    println!(
        "GATE determinism_city profile=release building={index} entries={} breaks={} islands={} merges={} rubble_blocks={} hit_step={} end_step={}",
        reference.0.len(),
        breaks(&reference),
        islands(&reference),
        merges(&reference),
        reference.2.len(),
        CITY_HIT_STEP,
        CITY_END_STEP
    );
}

// ---- D1: impact damage --------------------------------------------------------------------------

const CASCADE: Member = Member {
    name: "t30x1x1",
    floors: 30,
    bays: (1, 1),
    level: 15,
};
/// The cascade's top lands on the remainder about 180 steps after the arming (K1); 1024 covers
/// its impact zones.
const CASCADE_END: u64 = 1024;
/// Throw member: tower spawn step, the step after which the throw is consumed, end step.
const THROW_SPAWN: u64 = 8;
const THROW_STEP: u64 = 32;
const THROW_END: u64 = THROW_STEP + 512;

fn impacts(r: &Record) -> usize {
    r.0.iter()
        .filter(|e| matches!(e, LogEntry::Impact { .. }))
        .count()
}

/// A `Wake` after the first `Impact`.
fn impact_wakes(r: &Record) -> bool {
    r.0.iter()
        .skip_while(|e| !matches!(e, LogEntry::Impact { .. }))
        .any(|e| matches!(e, LogEntry::Wake { .. }))
}

fn cascade(jobs: Jobs, k: u32, sabotage: Sabotage) -> Record {
    let mut setup = c_setup();
    setup.physics.jobs = jobs;
    let mut done = false;
    let mut sc = island_scene(setup, CASCADE, true, k, Some(CASCADE_END), |app, root| {
        perturb(app, root, sabotage, &mut done)
    });
    assert!(
        sabotage == Sabotage::None || done,
        "GATE BROKEN: sabotage {sabotage:?} not applied"
    );
    assert_eq!(steps(&sc.app), CASCADE_END, "GATE BROKEN: end step");
    let root = sc.root;
    record(&mut sc.app, root)
}

fn thrown(jobs: Jobs, k: u32) -> (Record, Vec<[u32; 7]>) {
    let mut setup = c_setup();
    setup.physics.jobs = jobs;
    let speed = setup.proving_ground.throw.speed;
    let half = setup.proving_ground.throw.radius;
    let s = tower(&setup, 10, (1, 1), SITE);
    let mut app = open_app(setup, k);
    run_to(&mut app, THROW_SPAWN);
    let root = spawn_tower(&mut app, std::sync::Arc::clone(&s), 0);
    // The request is consumed in the `Update` of the update that ends at `THROW_STEP`, for every k.
    run_to(&mut app, THROW_STEP - u64::from(k));
    let (origin, direction) = launch(&s, 0.0, Shot::Wake, speed, half);
    app.world_mut()
        .write_message(ThrowRequest { origin, direction });
    run_to(&mut app, THROW_END);
    let world = app.world_mut();
    let boxes: Vec<[u32; 7]> = world
        .query_filtered::<&Transform, With<ThrownBox>>()
        .iter(world)
        .map(|t| {
            let (p, r) = (t.translation, t.rotation);
            [p.x, p.y, p.z, r.x, r.y, r.z, r.w].map(f32::to_bits)
        })
        .collect();
    (record(&mut app, root), boxes)
}

const D1_VARIANTS: [(Jobs, u32); 4] = [
    (Jobs::JoltPool { workers: 3 }, 1),
    (Jobs::SingleThreaded, 1),
    (Jobs::JoltPool { workers: 3 }, 2),
    (Jobs::JoltPool { workers: 3 }, 4),
];

#[test]
fn d1_cascade_records_equal_across_workers_and_chunking() {
    let reference = cascade(Jobs::JoltPool { workers: 1 }, 1, Sabotage::None);
    assert!(
        impacts(&reference) > 0 && impact_wakes(&reference),
        "GATE BROKEN: no impact or no impact wake in the cascade reference"
    );
    for (jobs, k) in D1_VARIANTS {
        let got = cascade(jobs, k, Sabotage::None);
        assert!(
            got == reference,
            "D1 cascade: {jobs:?} k={k} differs: {} vs {} entries",
            got.0.len(),
            reference.0.len()
        );
    }
    println!(
        "GATE d1_cascade profile=release member={} entries={} impacts={} breaks={} islands={} merges={} end_step={CASCADE_END}",
        CASCADE.name,
        reference.0.len(),
        impacts(&reference),
        breaks(&reference),
        islands(&reference),
        merges(&reference)
    );
}

#[test]
fn d1_throw_records_equal_across_workers_and_chunking() {
    let reference = thrown(Jobs::JoltPool { workers: 1 }, 1);
    assert!(
        impacts(&reference.0) > 0 && impact_wakes(&reference.0) && reference.1.len() == 1,
        "GATE BROKEN: no impact, no impact wake or no box in the throw reference"
    );
    for (jobs, k) in D1_VARIANTS {
        let got = thrown(jobs, k);
        assert!(
            got == reference,
            "D1 throw: {jobs:?} k={k} differs: {} vs {} entries, box {:?} vs {:?}",
            got.0.0.len(),
            reference.0.0.len(),
            got.1,
            reference.1
        );
    }
    println!(
        "GATE d1_throw profile=release entries={} impacts={} merges={} end_step={THROW_END}",
        reference.0.0.len(),
        impacts(&reference.0),
        merges(&reference.0)
    );
}

#[test]
fn sabotage_moved_zone_body_changes_the_cascade_record() {
    let reference = cascade(Jobs::JoltPool { workers: 1 }, 1, Sabotage::None);
    let got = cascade(Jobs::JoltPool { workers: 1 }, 1, Sabotage::MovedZoneBody);
    assert!(got != reference, "sabotage stayed equal");
}
