//! Island scenes and checks of the island gates (G3, G3b) and the debris bound. Every law reads the
//! world (bodies, children, native masses, plugin messages) against an oracle computed from the
//! structure, not the damage record.

use crate::common::building::Laws;
use crate::common::model_c::{
    damage, failures, hit, log, open_app, rest_off, run_to, seen, spawn_tower, tower,
};
use crate::common::{body_of, c_setup, steps};
use crate::model_c_gates::lifetime::{add_kill_witness, check_bookkeeping, check_state};
use crate::model_c_gates::scenes::SITE;
use crate::model_c_gates::zone::{oracle_zone, without};
use crate::model_c_gates::{COMPLETE_LAW, OWNERSHIP_LAW, QUIET_LAW};
use bevy::prelude::*;
use game::config::GameSetup;
use game::destruction::{
    CompoundBlock, DestructionWeld, IslandBlock, IslandRoot, LogEntry, ZoneBlock,
};
use oxijolt_bevy::oxijolt::MotionType;
use oxijolt_bevy::oxijolt::limits::MAX_MASS;
use oxijolt_bevy::{FixedJoint, JointBroken, JoltDiagnostics, JoltWorld, ownership_report};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use structure::{BlockKind, Structure};

pub const ISLAND_LAW: &str = "islands equal oracle";
pub const ONE_BODY_LAW: &str = "island one body";
pub const ISLAND_MASS_LAW: &str = "island mass";
pub const FALL_LAW: &str = "island falls";
pub const SETTLE_LAW: &str = "island settled";
pub const GROUND_LAW: &str = "above ground";
pub const STAND_LAW: &str = "island stands";
pub const RECORD_LAW: &str = "break record";
pub const HOLD_LAW: &str = "island held";

/// 40 s at 64 Hz: the gates watch this long after the zone arms. Since a pushed zone holds no
/// island (TASK-026), the t40x1x1 level-0 island drops straight and topples slowly: still 8.4 m/s
/// at 20 s, settled by 40 s.
pub const WATCH_STEPS: u64 = 2560;
/// Steps a scene waits for its ops and arming (harness bound).
const ARM_CAP: u64 = 1024;
/// The least drop of the largest island's block centroid with the shipped push: one floor height
/// (TASK-024 P3, release: 30- and 40-floor towers fall 50-73 m).
pub const FALL_M: f32 = 3.6;
/// Largest speed of a settled island body after `WATCH_STEPS`, m/s.
pub const SETTLE_SPEED: f32 = 0.5;
/// Largest drift of an island's block centroid without a push (P3: at most 0.037 m), m.
pub const STAND_DRIFT_M: f32 = 0.1;
/// Lowest corner allowances below the ground per kind over the whole motion, m (P3, release, shipped
/// push: island blocks down to -0.69, zone bodies down to -0.60 on the ground square; TASK-026, a
/// pushed zone holding no island: the top lands on the zone debris, zone bodies down to -0.90).
pub const ISLAND_BELOW_M: f32 = 1.0;
pub const ZONE_BELOW_M: f32 = 1.0;
/// Largest offset of an island's block centroid from its rest pose in the structure when its
/// building's ops finished, m. The island is detached and held with no weld and no gravity until
/// then; without the hold it drops 2.4 mm in its commit step alone (P0(d)).
pub const HOLD_M: f32 = 1e-4;

/// One member of the island corpus: a synthetic tower and the level its hit is centred on.
#[derive(Clone, Copy, Debug)]
pub struct Member {
    pub name: &'static str,
    pub floors: u32,
    pub bays: (u32, u32),
    pub level: u32,
}

/// G3's corpus: 30 and 40 floors, islands with a clamped mass (level 0) and without (t30x1x1
/// level 2, which also cuts four one-block islands off).
pub const CORPUS: [Member; 4] = [
    Member {
        name: "t30x1x1",
        floors: 30,
        bays: (1, 1),
        level: 0,
    },
    Member {
        name: "t30x1x1",
        floors: 30,
        bays: (1, 1),
        level: 2,
    },
    Member {
        name: "t40x1x1",
        floors: 40,
        bays: (1, 1),
        level: 0,
    },
    Member {
        name: "t30x2x2",
        floors: 30,
        bays: (2, 2),
        level: 0,
    },
];

/// Footprint radius of `s` around its frame origin (world x/z), m.
pub fn reach(s: &Structure) -> f32 {
    s.blocks()
        .iter()
        .map(|b| b.center.xz().length() + b.half_extents.xz().length())
        .fold(0.0, f32::max)
}

/// The world point on the tower axis at the mid height of `level`'s columns.
pub fn axis_point(s: &Structure, level: u32) -> Vec3 {
    let column = s
        .blocks()
        .iter()
        .find(|b| b.kind == BlockKind::Column && b.level == level)
        .expect("GATE BROKEN: no column on the level");
    s.frame().to_world(Vec3::new(0.0, column.center.y, 0.0))
}

/// The oracle of a severing hit: its zone and the static-only ungrounded components left by it.
pub struct IslandOracle {
    pub zone: Vec<u32>,
    pub islands: BTreeSet<Vec<u32>>,
}

pub fn island_oracle(s: &Structure, center: Vec3, radius: f32) -> IslandOracle {
    let intact = s.intact_state();
    let zone = oracle_zone(s, &intact, center, radius).blocks;
    let state = without(s, &intact, &zone);
    let islands = s
        .islands(&state)
        .islands
        .into_iter()
        .filter(|i| !i.grounded)
        .map(|i| {
            let mut b = i.blocks;
            b.sort_unstable();
            b
        })
        .collect();
    IslandOracle { zone, islands }
}

/// What a scene watched over the whole motion.
#[derive(Debug, Default)]
pub struct Track {
    /// Block centroid of every island body when its building's ops finished, world y.
    pub start: BTreeMap<Entity, f32>,
    /// Lowest corner of an island block / a zone body on the ground square, world y.
    pub island_low: f32,
    pub zone_low: f32,
    /// Most live zone bodies at once.
    pub most_zone_bodies: usize,
    /// Blocks the kill plane removed, set by the structure laws.
    pub killed: usize,
}

pub struct IslandScene {
    pub app: App,
    pub root: Entity,
    pub s: Arc<Structure>,
    pub oracle: IslandOracle,
    pub track: Track,
    pub armed_at: u64,
}

/// The block centroid (world y) of every island body, and the lowest corners of island blocks and
/// zone bodies standing over the ground square.
fn sample(app: &mut App, s: &Structure, half: f32) -> (BTreeMap<Entity, f32>, f32, f32, usize) {
    let on_ground = |p: Vec3| p.x.abs() < half && p.z.abs() < half;
    let world = app.world_mut();
    let mut zone_low = f32::INFINITY;
    let mut zones = 0;
    for (z, t) in world.query::<(&ZoneBlock, &Transform)>().iter(world) {
        zones += 1;
        if on_ground(t.translation) {
            zone_low = zone_low.min(lowest(t, s.blocks()[z.block as usize].half_extents));
        }
    }
    let roots: Vec<(Entity, Transform)> = world
        .query_filtered::<(Entity, &Transform), With<IslandRoot>>()
        .iter(world)
        .map(|(e, t)| (e, *t))
        .collect();
    let mut sums: BTreeMap<Entity, (f32, f32)> = BTreeMap::new();
    let mut island_low = f32::INFINITY;
    for (block, child, t) in world
        .query::<(&IslandBlock, &ChildOf, &Transform)>()
        .iter(world)
    {
        let Some((_, rt)) = roots.iter().find(|(e, _)| *e == child.parent()) else {
            continue;
        };
        let w = rt.mul_transform(*t);
        if on_ground(w.translation) {
            island_low = island_low.min(lowest(&w, s.blocks()[block.block as usize].half_extents));
        }
        let e = sums.entry(child.parent()).or_default();
        e.0 += w.translation.y;
        e.1 += 1.0;
    }
    let centroids = sums.into_iter().map(|(e, (y, n))| (e, y / n)).collect();
    (centroids, island_low, zone_low, zones)
}

/// Lowest world y of the corners of a box with `half` extents under `t`.
pub fn lowest(t: &Transform, half: Vec3) -> f32 {
    (0..8)
        .map(|i| {
            let c = Vec3::new(
                if i & 1 == 0 { -half.x } else { half.x },
                if i & 2 == 0 { -half.y } else { half.y },
                if i & 4 == 0 { -half.z } else { half.z },
            );
            t.transform_point(c).y
        })
        .fold(f32::INFINITY, f32::min)
}

/// Step at which a scene spawns its tower, and the step after which its hit is queued (aligned to
/// k = 1, 2, 4).
pub const SPAWN_STEP: u64 = 8;
pub const HIT_STEP: u64 = 16;

/// Spawns `member` as a standalone tower at `SPAWN_STEP`, hits it on its axis at `HIT_STEP`
/// (radius = footprint radius + 0.5 m, push along +X when `push`), and runs until its ops are done
/// and its zone armed, then `WATCH_STEPS` more (or up to `end_at`, aligned to k), tracking the
/// motion. `perturb` runs after every update (sabotage hook).
pub fn island_scene(
    setup: GameSetup,
    member: Member,
    push: bool,
    k: u32,
    end_at: Option<u64>,
    mut perturb: impl FnMut(&mut App, Entity),
) -> IslandScene {
    let mut setup = setup;
    let s = tower(&setup, member.floors, member.bays, SITE);
    let radius = reach(&s) + 0.5;
    setup.destruction.hit.radius = radius;
    let mut app = open_app(setup, k);
    add_kill_witness(&mut app);
    let half = app
        .world()
        .resource::<game::city::City>()
        .layout
        .ground_size
        / 2.0;
    run_to(&mut app, SPAWN_STEP);
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    // The hit is queued in the `Update` of the update that ends at `HIT_STEP`, for every k.
    run_to(&mut app, HIT_STEP - u64::from(k));
    let center = axis_point(&s, member.level);
    let oracle = island_oracle(&s, center, radius);
    hit(&mut app, center, if push { Vec3::X } else { Vec3::ZERO });
    let mut track = Track {
        island_low: f32::INFINITY,
        zone_low: f32::INFINITY,
        ..default()
    };
    let cap = steps(&app) + ARM_CAP;
    let mut armed_at = None;
    let mut end = end_at.unwrap_or(u64::MAX);
    while steps(&app) < end {
        app.update();
        perturb(&mut app, root);
        let (centroids, island_low, zone_low, zones) = sample(&mut app, &s, half);
        track.island_low = track.island_low.min(island_low);
        track.zone_low = track.zone_low.min(zone_low);
        track.most_zone_bodies = track.most_zone_bodies.max(zones);
        let d = damage(&app, root).expect("GATE BROKEN: the hit reached no building");
        if d.op.is_none() && d.hits.is_empty() {
            for (e, y) in centroids {
                track.start.entry(e).or_insert(y);
            }
        }
        if armed_at.is_none()
            && let Some(at) = d.zones.first().and_then(|z| z.armed_at)
        {
            armed_at = Some(at);
            if end_at.is_none() {
                end = steps(&app) + WATCH_STEPS;
            }
        }
        assert!(
            armed_at.is_some() || steps(&app) < cap,
            "GATE BROKEN: {}: not armed after {ARM_CAP} steps",
            member.name
        );
    }
    IslandScene {
        app,
        root,
        s,
        oracle,
        track,
        armed_at: armed_at.unwrap_or_default(),
    }
}

/// The island scene with the rest merge off: the island laws read the island bodies at the end.
pub fn shipped_island_scene(member: Member, push: bool) -> IslandScene {
    island_scene(rest_off(c_setup()), member, push, 1, None, |_, _| {})
}

/// The island bodies of `root` and their block children: island body → block ids ascending.
pub fn island_bodies(app: &mut App, root: Entity) -> BTreeMap<Entity, Vec<u32>> {
    let world = app.world_mut();
    let mut out: BTreeMap<Entity, Vec<u32>> = world
        .query::<(Entity, &IslandRoot)>()
        .iter(world)
        .filter(|(_, i)| i.building == root)
        .map(|(e, _)| (e, Vec::new()))
        .collect();
    for (block, child) in world.query::<(&CompoundBlock, &ChildOf)>().iter(world) {
        if let Some(list) = out.get_mut(&child.parent()) {
            list.push(block.index);
        }
    }
    for list in out.values_mut() {
        list.sort_unstable();
    }
    out
}

/// Diagnostics quiet, complete steps, ownership consistent, break record = `JointBroken`.
fn common_laws(app: &mut App, laws: &mut Laws) {
    let quiet = failures(app);
    laws.check(quiet.is_empty(), || format!("{QUIET_LAW}: {quiet:?}"));
    let incomplete = app.world().resource::<JoltDiagnostics>().incomplete_steps();
    laws.check(incomplete == 0, || {
        format!("{COMPLETE_LAW}: {incomplete} incomplete steps")
    });
    let report = ownership_report(app.world_mut()).expect("GATE BROKEN: no JoltWorld");
    laws.check(report.is_consistent(), || {
        format!("{OWNERSHIP_LAW}: {report:?}")
    });
    let broken = seen::<JointBroken>(app).len();
    let recorded = log(app)
        .iter()
        .filter(|e| matches!(e, LogEntry::Break { .. }))
        .count();
    laws.check(recorded == broken, || {
        format!("{RECORD_LAW}: {recorded} Break entries, {broken} JointBroken")
    });
}

/// What the island laws saw, for the gate line.
#[derive(Debug)]
pub struct IslandReport {
    pub zone: usize,
    pub islands: Vec<(usize, f64, bool)>,
    pub fell_m: f32,
    pub breaks: usize,
    pub island_low: f32,
    pub zone_low: f32,
    /// Largest offset of an island's block centroid from its rest pose when the ops finished, m.
    pub held_m: f32,
    /// Blocks the kill plane removed.
    pub killed: usize,
}

/// The block centroid of every island body now, world y.
fn centroids_now(sc: &mut IslandScene) -> BTreeMap<Entity, f32> {
    let half = sc
        .app
        .world()
        .resource::<game::city::City>()
        .layout
        .ground_size
        / 2.0;
    let s = Arc::clone(&sc.s);
    sample(&mut sc.app, &s, half).0
}

/// The structure laws of an island scene: the islands are exactly the oracle's (one `Island` entry
/// and one island body each), each is one native dynamic body with its blocks as children and the
/// clamped sum of their masses; the blocks are partitioned over the compound, the zone bodies and
/// the island bodies, and their masses sum to the structure's; the common laws.
///
/// The hold law: every island's block centroid when its building's ops finished is within `HOLD_M`
/// of the structure's rest centroid of its blocks. Returns the islands and the largest offset.
fn structure_laws(sc: &mut IslandScene, laws: &mut Laws) -> (Vec<(usize, f64, bool)>, f32) {
    let s = Arc::clone(&sc.s);
    let root = sc.root;
    let logged: BTreeSet<Vec<u32>> = log(&sc.app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Island { blocks, .. } => {
                let mut b = blocks.clone();
                b.sort_unstable();
                Some(b)
            }
            _ => None,
        })
        .collect();
    let entries = log(&sc.app)
        .iter()
        .filter(|e| matches!(e, LogEntry::Island { .. }))
        .count();
    let bodies = island_bodies(&mut sc.app, root);
    let children: BTreeSet<Vec<u32>> = bodies.values().cloned().collect();
    laws.check(
        logged == sc.oracle.islands
            && children == sc.oracle.islands
            && entries == sc.oracle.islands.len()
            && bodies.len() == sc.oracle.islands.len(),
        || {
            format!(
                "{ISLAND_LAW}: {entries} Island entries, {} bodies, oracle {} islands (sizes logged {:?}, \
                 bodies {:?}, oracle {:?})",
                bodies.len(),
                sc.oracle.islands.len(),
                logged.iter().map(Vec::len).collect::<Vec<_>>(),
                children.iter().map(Vec::len).collect::<Vec<_>>(),
                sc.oracle.islands.iter().map(Vec::len).collect::<Vec<_>>(),
            )
        },
    );
    let mut out = Vec::new();
    for (&body, blocks) in &bodies {
        let sum: f64 = blocks
            .iter()
            .map(|&b| f64::from(s.blocks()[b as usize].mass))
            .sum();
        let want = sum.min(f64::from(MAX_MASS)) as f32;
        let native = body_of(&mut sc.app, body).and_then(|id| {
            let jolt = sc.app.world().resource::<JoltWorld>();
            jolt.body(id).ok().map(|b| (b.motion_type(), b.mass()))
        });
        laws.check(
            native.is_some_and(|(m, _)| m == MotionType::Dynamic),
            || {
                format!(
                    "{ONE_BODY_LAW}: island {body} ({} blocks): native {native:?}",
                    blocks.len()
                )
            },
        );
        let mass = native.and_then(|n| n.1);
        laws.check(
            mass.is_some_and(|m| (m - want).abs() <= want * 1e-6),
            || {
                format!(
                    "{ISLAND_MASS_LAW}: island {body}: native {mass:?}, want {want} (sum {sum})"
                )
            },
        );
        out.push((blocks.len(), sum, sum > f64::from(MAX_MASS)));
    }
    let frame = *s.frame();
    let mut held = 0.0f32;
    for (body, blocks) in &bodies {
        let rest = blocks
            .iter()
            .map(|&b| frame.to_world(s.blocks()[b as usize].center).y)
            .sum::<f32>()
            / blocks.len() as f32;
        let start = sc.track.start.get(body).copied();
        let offset = start.map_or(f32::INFINITY, |y| (y - rest).abs());
        held = held.max(offset);
        laws.check(offset <= HOLD_M, || {
            format!(
                "{HOLD_LAW}: island {body} ({} blocks) at {start:?} when the ops finished, rest {rest} \
                 (offset {offset} m, law {HOLD_M})",
                blocks.len()
            )
        });
    }
    // Every block exactly once over the compound, the live bodies, the rubble and the blocks the
    // kill plane removed (the shipped push throws blocks off the ground square).
    let sets = check_bookkeeping(&mut sc.app, root, &s, laws);
    check_state(&sc.app, root, &s, &sets, laws);
    sc.track.killed = sets.removed.len();
    common_laws(&mut sc.app, laws);
    (out, held)
}

/// G3: the structure laws; the largest island's block centroid fell at least `FALL_M` from where it
/// was when the ops finished; every island body is slower than `SETTLE_SPEED` at the end; no island
/// block or zone body on the ground square ever went below its allowance.
pub fn check_island_fall(sc: &mut IslandScene) -> Result<IslandReport, String> {
    let mut laws = Laws::default();
    let (islands, held_m) = structure_laws(sc, &mut laws);
    let root = sc.root;
    let bodies = island_bodies(&mut sc.app, root);
    let now = centroids_now(sc);
    let largest = bodies.iter().max_by_key(|(_, b)| b.len()).map(|(&e, _)| e);
    let fell = largest
        .and_then(|e| Some(sc.track.start.get(&e)? - now.get(&e)?))
        .unwrap_or(f32::NAN);
    laws.check(fell >= FALL_M, || {
        format!("{FALL_LAW}: largest island fell {fell} m, law {FALL_M}")
    });
    for &e in bodies.keys() {
        let speed = body_of(&mut sc.app, e).and_then(|id| {
            let jolt = sc.app.world().resource::<JoltWorld>();
            jolt.body(id).ok().map(|b| {
                let v = b.linear_velocity();
                Vec3::new(v.x, v.y, v.z).length()
            })
        });
        laws.check(speed.is_some_and(|v| v < SETTLE_SPEED), || {
            format!("{SETTLE_LAW}: island {e}: speed {speed:?} m/s after {WATCH_STEPS} steps")
        });
    }
    let t = &sc.track;
    laws.check(
        t.island_low >= -ISLAND_BELOW_M && t.zone_low >= -ZONE_BELOW_M,
        || {
            format!(
                "{GROUND_LAW}: island blocks down to {}, zone bodies down to {} (allowances {ISLAND_BELOW_M}, \
                 {ZONE_BELOW_M})",
                t.island_low, t.zone_low
            )
        },
    );
    let report = IslandReport {
        zone: sc.oracle.zone.len(),
        islands,
        fell_m: fell,
        breaks: seen::<JointBroken>(&sc.app).len(),
        island_low: t.island_low,
        zone_low: t.zone_low,
        held_m,
        killed: sc.track.killed,
    };
    laws.result(report)
}

/// G3b: the structure laws; with no push no weld breaks and no island's block centroid moves more
/// than `STAND_DRIFT_M` from where it was when the ops finished.
pub fn check_island_stands(sc: &mut IslandScene) -> Result<IslandReport, String> {
    let mut laws = Laws::default();
    let (islands, held_m) = structure_laws(sc, &mut laws);
    let breaks = seen::<JointBroken>(&sc.app).len();
    let now = centroids_now(sc);
    let drift = sc
        .track
        .start
        .iter()
        .filter_map(|(e, y)| Some((y - now.get(e)?).abs()))
        .fold(0.0f32, f32::max);
    laws.check(
        breaks == 0 && drift <= STAND_DRIFT_M && now.len() == sc.oracle.islands.len(),
        || {
            format!(
                "{STAND_LAW}: {breaks} breaks, drift {drift} m (law {STAND_DRIFT_M}), {} islands watched",
                now.len()
            )
        },
    );
    laws.result(IslandReport {
        zone: sc.oracle.zone.len(),
        islands,
        fell_m: drift,
        breaks,
        island_low: sc.track.island_low,
        zone_low: sc.track.zone_low,
        held_m,
        killed: sc.track.killed,
    })
}

/// The destruction welds of `root` with their joints, by bond id.
pub fn weld_joints(app: &mut App, root: Entity) -> BTreeMap<u32, (Entity, FixedJoint)> {
    let world = app.world_mut();
    world
        .query::<(Entity, &DestructionWeld, &FixedJoint)>()
        .iter(world)
        .filter(|(_, w, _)| w.building == root)
        .map(|(e, w, j)| (w.bond, (e, j.clone())))
        .collect()
}

/// The pose bits of every island body of `root` (translation, rotation), in block order of their
/// lowest block.
pub fn island_pose_bits(app: &mut App, root: Entity) -> Vec<(u32, [u32; 7])> {
    let bodies = island_bodies(app, root);
    let mut out: Vec<(u32, [u32; 7])> = bodies
        .iter()
        .map(|(&e, blocks)| {
            let t = app.world().get::<Transform>(e).copied().unwrap_or_default();
            let (p, r) = (t.translation, t.rotation);
            (
                blocks.first().copied().unwrap_or(u32::MAX),
                [p.x, p.y, p.z, r.x, r.y, r.z, r.w].map(f32::to_bits),
            )
        })
        .collect();
    out.sort_unstable();
    out
}

/// The first bond of the grounded static remainder (after `zone` leaves the intact compound) whose
/// break cuts a further part off the ground: more than `islands` ungrounded components.
pub fn without_bond_islands(s: &Structure, zone: &[u32], islands: usize) -> Option<u32> {
    let state = without(s, &s.intact_state(), zone);
    let all = s.islands(&state);
    let grounded: BTreeSet<u32> = all
        .islands
        .iter()
        .filter(|i| i.grounded)
        .flat_map(|i| i.blocks.iter().copied())
        .collect();
    let ungrounded = |st: &structure::StructureState| {
        s.islands(st).islands.iter().filter(|i| !i.grounded).count()
    };
    (0u32..).zip(s.bonds()).find_map(|(i, bond)| {
        let inside = grounded.contains(&bond.a)
            && match bond.b {
                structure::BondEnd::Ground => true,
                structure::BondEnd::Block(o) => grounded.contains(&o),
            };
        if !inside || !state.intact(i) {
            return None;
        }
        let mut cut = state.clone();
        cut.break_bond(i);
        (ungrounded(&cut) > islands).then_some(i)
    })
}
