//! P1 (TASK-026): impact damage inputs. City compounds off, standalone towers at `SITE`.
//!
//! - `probe_throw_ladder`: t10x1x1, t30x2x2 and the 10-floor 3x3 proving-ground tower; one thrown
//!   box per run at the level-2 column face (-Z facade, local x = 0), launched horizontally so
//!   it crosses the facade plane at the ladder speed (origin `d = clamp(0.5 s · v, 4, 30)` m out,
//!   raised by the fall over `d / v`), at the speed x mass ladder, impacts off. Per box↔tower
//!   `CollisionStart`: step, impulse, impulse / box mass, which side the tower is, block kind and
//!   level, variant, speculative, inside the guard window, and the zone size the shipped radius
//!   rule gives.
//! - `probe_cascade_*`: t30x1x1, t30x2x2, t40x1x1 severed at level 15 (axis hit, radius = reach +
//!   0.5 m, shipped push along +X), watched 20 s after the sever zone armed, at a ladder of
//!   `min_impulse` x `min_speed` x impact push. Per run: impacts, island↔remainder starts
//!   (estimated / not recorded / speculative, and those within 4 steps after a republish of the
//!   remainder with their impulse / island mass), starts the floor rejected, wakes, breaks,
//!   islands, the first break, the lowest level that lost a static block, floors below the cut that
//!   lost one, static blocks left below the cut, non-idle ticks, the zone-body peak, `Refused`,
//!   incomplete steps, step and update p50/p95.
//! - `probe_island_ground`: G3 level-0 islands (t30x1x1, t40x1x1, t30x2x2) landing on the ground,
//!   impacts off: island↔ground starts with impulse and impulse / island mass (input to S7).
//!
//! Prints `PROBE ...` lines and asserts only harness conditions.
//! Run: `cargo test -p game --release --test probes model_c_impact_probe:: -- --ignored --nocapture
//! --test-threads 1`, then `grep -o "PROBE .*"`.

use crate::common;
use crate::model_c_gates;

use bevy::prelude::*;
use common::model_c::{
    damage, facade_point, hit, impacts_off, log, open_app, run_until, spawn_tower, tower,
};
use common::{c_setup, steps};
use game::destruction::{
    BlockHome, CompoundBlocks, ImpactStats, IslandRoot, LogEntry, Refusal, ZoneBlock, impact_radius,
};
use game::perf::percentiles;
use game::proving_ground::{ThrowRequest, ThrownBox};
use model_c_gates::island::{axis_point, reach};
use model_c_gates::scenes::SITE;
use model_c_gates::zone::oracle_zone;
use oxijolt_bevy::{
    CollisionStart, ImpactEstimate, JoltDiagnostics, Mass, PhysicsStep, PhysicsSystems,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;
use structure::Structure;

/// 20 s at 64 Hz.
const WATCH_STEPS: u64 = 1280;
/// Harness bound of a wait, steps.
const CAP: u64 = 4096;
/// Steps after a republish of the remainder whose starts are counted as republish-induced.
const REPUBLISH_WINDOW: u64 = 4;
/// The cut of the cascade members.
const CUT: u32 = 15;

#[derive(Resource, Default)]
struct Starts(Vec<CollisionStart>);

fn collect(mut r: MessageReader<CollisionStart>, mut s: ResMut<Starts>) {
    s.0.extend(r.read().cloned());
}

fn add_starts(app: &mut App) {
    app.init_resource::<Starts>()
        .add_systems(FixedPostUpdate, collect.after(PhysicsSystems::Breakables));
}

fn starts(app: &App) -> &[CollisionStart] {
    &app.world().resource::<Starts>().0
}

fn variant(i: &ImpactEstimate) -> &'static str {
    match i {
        ImpactEstimate::Estimated(_) => "Estimated",
        ImpactEstimate::NotRecorded => "NotRecorded",
        ImpactEstimate::NoPoints => "NoPoints",
        ImpactEstimate::Sensor => "Sensor",
        _ => "Other",
    }
}

/// The tower block a start touches, through `CompoundBlocks` (not the marker): (side, block).
fn tower_side(app: &App, root: Entity, start: &CollisionStart) -> Option<(u8, u32)> {
    let blocks = &app.world().get::<CompoundBlocks>(root)?.0;
    let index = |c: Entity| blocks.iter().position(|&e| e == c).map(|i| i as u32);
    if start.entity1 == root {
        index(start.collider1).map(|b| (1, b))
    } else if start.entity2 == root {
        index(start.collider2).map(|b| (2, b))
    } else {
        None
    }
}

fn other(start: &CollisionStart, side: u8) -> Entity {
    if side == 1 {
        start.entity2
    } else {
        start.entity1
    }
}

// ---- throw ladder -------------------------------------------------------------------------------

fn throw_run(name: &str, floors: u32, bays: (u32, u32), speed: f32, mass: f32) {
    let mut setup = impacts_off(c_setup());
    setup.proving_ground.throw.speed = speed;
    setup.proving_ground.throw.mass = mass;
    let shipped = c_setup().destruction.impact;
    let s = tower(&setup, floors, bays, SITE);
    let half = setup.proving_ground.throw.radius;
    let mut app = open_app(setup, 1);
    add_starts(&mut app);
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    let target = facade_point(&s, 2, 0.0, 0.0);
    let out = facade_point(&s, 2, 0.0, 1.0);
    let dir = (target - out).normalize();
    let d = (0.5 * speed).clamp(4.0, 30.0) + half;
    let t = d / speed;
    let origin = target - dir * d + Vec3::Y * (0.5 * 9.81 * t * t);
    app.world_mut().write_message(ThrowRequest {
        origin,
        direction: dir,
    });
    let throw_step = steps(&app);
    for _ in 0..((t * 64.0) as u64 + 96) {
        app.update();
    }
    let first = {
        let world = app.world_mut();
        world
            .query::<&ThrownBox>()
            .iter(world)
            .next()
            .and_then(|b| b.first_step)
    };
    let intact = s.intact_state();
    let mut lines = 0;
    for start in starts(&app) {
        let Some((side, block)) = tower_side(&app, root, start) else {
            continue;
        };
        let o = other(start, side);
        if app.world().get::<ThrownBox>(o).is_none() {
            continue;
        }
        let b = &s.blocks()[block as usize];
        let j = start.impact.normal_impulse();
        let zone = j.map(|j| {
            let r = impact_radius(j, &shipped);
            let c = s.frame().to_world(b.center);
            (r, oracle_zone(&s, &intact, c, r).blocks.len())
        });
        println!(
            "PROBE throw member={name} speed={speed} mass={mass} throw_step={throw_step} first_step={first:?} \
             step={} side={side} block={block} kind={:?} level={} variant={} impulse={j:?} \
             j_over_m={:?} speculative={} guarded={} zone={zone:?}",
            start.step,
            b.kind,
            b.level,
            variant(&start.impact),
            j.map(|j| j / mass),
            start.penetration_depth < 0.0,
            first.is_none_or(|f| start.step <= f + 1),
        );
        lines += 1;
    }
    if lines == 0 {
        println!("PROBE throw member={name} speed={speed} mass={mass} no_contact=true");
    }
}

#[test]
#[ignore]
fn probe_throw_ladder() {
    for (name, floors, bays) in [
        ("t10x1x1", 10, (1, 1)),
        ("t30x2x2", 30, (2, 2)),
        ("t10x3x3", 10, (3, 3)),
    ] {
        for speed in [5.0, 10.0, 20.0, 30.0, 45.0] {
            for mass in [2e3, 2e4, 6e4] {
                throw_run(name, floors, bays, speed, mass);
            }
        }
    }
}

// ---- cascade ------------------------------------------------------------------------------------

struct Knobs {
    min_impulse: f32,
    min_speed: f32,
    push: f32,
    /// Push of the severing debug hit; `None` = shipped `hit.push_acceleration`.
    sever_push: Option<f32>,
}

fn static_count(app: &App, root: Entity) -> usize {
    damage(app, root).map_or(usize::MAX, |d| {
        d.home.iter().filter(|h| **h == BlockHome::Static).count()
    })
}

fn cascade_run(name: &str, floors: u32, bays: (u32, u32), k: &Knobs) {
    let mut setup = c_setup();
    let s: Arc<Structure> = tower(&setup, floors, bays, SITE);
    let radius = reach(&s) + 0.5;
    setup.destruction.hit.radius = radius;
    setup.destruction.impact.min_impulse = k.min_impulse;
    setup.destruction.impact.min_speed = k.min_speed;
    setup.destruction.impact.push_acceleration = k.push;
    if let Some(p) = k.sever_push {
        setup.destruction.hit.push_acceleration = p;
    }
    let cap = setup.destruction.max_destruction_bodies;
    let mut app = open_app(setup, 1);
    add_starts(&mut app);
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    hit(&mut app, axis_point(&s, CUT), Vec3::X);
    let hit_step = steps(&app);
    assert!(
        run_until(&mut app, CAP, |a| damage(a, root)
            .and_then(|d| d.zones.first())
            .is_some_and(|z| z.armed_at.is_some())),
        "GATE BROKEN: {name}: the sever zone did not arm"
    );
    let armed = steps(&app);
    let mut republish: Vec<u64> = Vec::new();
    let mut statics = static_count(&app, root);
    let (mut non_idle, mut peak) = (0u64, 0usize);
    let (mut update_ms, mut step_ms) = (Vec::new(), Vec::new());
    let end = armed + WATCH_STEPS;
    // Every island body and zone body seen (islands merge into rubble before the end).
    let mut masses: BTreeMap<Entity, f32> = BTreeMap::new();
    let mut zone_bodies: BTreeSet<Entity> = BTreeSet::new();
    let mut track = Vec::new();
    while steps(&app) < end {
        let t = Instant::now();
        app.update();
        update_ms.push(t.elapsed().as_secs_f32() * 1e3);
        step_ms.push(
            app.world()
                .resource::<JoltDiagnostics>()
                .last_step_duration()
                .as_secs_f32()
                * 1e3,
        );
        let now = static_count(&app, root);
        if now != statics {
            republish.push(steps(&app));
            statics = now;
        }
        let d = damage(&app, root).expect("GATE BROKEN: no damage");
        if d.op.is_some() || !d.hits.is_empty() {
            non_idle += 1;
        }
        let world = app.world_mut();
        let zones: Vec<Entity> = world
            .query_filtered::<Entity, With<ZoneBlock>>()
            .iter(world)
            .collect();
        peak = peak.max(zones.len());
        zone_bodies.extend(zones);
        masses.extend(
            world
                .query_filtered::<(Entity, &Mass), With<IslandRoot>>()
                .iter(world)
                .map(|(e, m)| (e, m.0)),
        );
        // The heaviest island's root height, every 32 steps.
        if steps(&app).is_multiple_of(32) {
            let world = app.world_mut();
            let y = world
                .query_filtered::<(&Mass, &Transform), With<IslandRoot>>()
                .iter(world)
                .max_by(|a, b| a.0.0.total_cmp(&b.0.0))
                .map(|(m, t)| (m.0, (t.translation.y * 100.0).round() / 100.0));
            track.push((steps(&app), y));
        }
    }
    let world = app.world_mut();
    let islands: BTreeSet<Entity> = world
        .query_filtered::<Entity, With<IslandRoot>>()
        .iter(world)
        .collect();
    let (mut est, mut not_rec, mut spec, mut after_rep) = (0, 0, 0, Vec::new());
    let mut by_step: BTreeMap<(u64, u32), (f32, Option<f32>)> = BTreeMap::new();
    let mut rows = Vec::new();
    for start in starts(&app) {
        let Some((side, block)) = tower_side(&app, root, start) else {
            continue;
        };
        let o = other(start, side);
        if zone_bodies.contains(&o) {
            continue;
        }
        let m = masses.get(&o).copied();
        rows.push(format!(
            "({},L{},{:?},{:?},{:?},{})",
            start.step,
            s.blocks()[block as usize].level,
            start.impact.normal_impulse().map(f32::round),
            m,
            start.impact.normal_impulse().zip(m).map(|(j, m)| j / m),
            start.penetration_depth < 0.0
        ));
        match start.impact.normal_impulse() {
            Some(j) => {
                est += 1;
                by_step.insert((start.step, block), (j, m.map(|m| j / m)));
                if republish
                    .iter()
                    .any(|&r| start.step > r && start.step <= r + REPUBLISH_WINDOW)
                {
                    after_rep.push((start.step, m.map_or(f32::NAN, |m| j / m)));
                }
            }
            None => not_rec += 1,
        }
        if start.penetration_depth < 0.0 {
            spec += 1;
        }
    }
    // Every start of an island body: (step, other side, impulse, island mass).
    let mut island_rows = Vec::new();
    for start in starts(&app) {
        for (me, o) in [
            (start.entity1, start.entity2),
            (start.entity2, start.entity1),
        ] {
            let Some(&m) = masses.get(&me) else { continue };
            if m < 1e4 {
                continue;
            }
            let what = if o == root {
                "root"
            } else if zone_bodies.contains(&o) {
                "zone"
            } else if masses.contains_key(&o) {
                "island"
            } else {
                "other"
            };
            island_rows.push(format!(
                "({},{what},{:?},{m})",
                start.step,
                start.impact.normal_impulse().map(f32::round)
            ));
        }
    }
    let entries = log(&app).to_vec();
    let impacts: Vec<String> = entries
        .iter()
        .filter_map(|e| match e {
            LogEntry::Impact {
                step,
                block,
                impulse_bits,
                radius_bits,
                ..
            } => Some(format!(
                "({step},L{},{:.0},{:.2},{:.2})",
                s.blocks()[*block as usize].level,
                f32::from_bits(*impulse_bits),
                by_step
                    .get(&(*step, *block))
                    .and_then(|x| x.1)
                    .unwrap_or(f32::NAN),
                f32::from_bits(*radius_bits)
            )),
            _ => None,
        })
        .collect();
    let count = |f: &dyn Fn(&LogEntry) -> bool| entries.iter().filter(|e| f(e)).count();
    let wakes = count(&|e| matches!(e, LogEntry::Wake { .. }));
    let isl = count(&|e| matches!(e, LogEntry::Island { .. }));
    let breaks = count(&|e| matches!(e, LogEntry::Break { .. }));
    let refused_cap = count(&|e| {
        matches!(
            e,
            LogEntry::Refused {
                reason: Refusal::Cap,
                ..
            }
        )
    });
    let refused_islands = count(&|e| {
        matches!(
            e,
            LogEntry::Refused {
                reason: Refusal::Islands,
                ..
            }
        )
    });
    let first_break = entries.iter().find_map(|e| match e {
        LogEntry::Break { step, .. } => Some(*step),
        _ => None,
    });
    let d = damage(&app, root).expect("damage");
    let lost: Vec<u32> = (0..s.blocks().len())
        .filter(|&i| d.home[i] != BlockHome::Static && s.blocks()[i].level < CUT)
        .map(|i| s.blocks()[i].level)
        .collect();
    let lowest = lost.iter().min().copied();
    let floors_down: BTreeSet<u32> = lost.iter().copied().collect();
    let below_cut = s.blocks().iter().filter(|b| b.level < CUT).count();
    let stats = *app.world().resource::<ImpactStats>();
    let incomplete = app.world().resource::<JoltDiagnostics>().incomplete_steps();
    let failures = common::model_c::failures(&app);
    let (u, st) = (percentiles(&update_ms), percentiles(&step_ms));
    let after_max = after_rep.iter().map(|x| x.1).fold(f32::NAN, f32::max);
    println!(
        "PROBE cascade member={name} min_impulse={} min_speed={} push={} sever_push={:?} hit_step={hit_step} \
         armed={armed} impacts={} wakes={wakes} islands={isl} breaks={breaks} first_break={first_break:?} \
         lowest_level={lowest:?} floors_down={} floors_down_list={floors_down:?} \
         static_below_cut={}/{below_cut} non_idle_ticks={non_idle} zone_peak={peak}/{cap} \
         refused_cap={refused_cap} refused_islands={refused_islands} remainder_starts_est={est} \
         not_recorded={not_rec} speculative={spec} republishes={} after_republish={} \
         after_republish_max_j_over_m={after_max:.3} stats={stats:?} live_islands_end={} \
         incomplete={incomplete} failures={failures:?} step_p50={:.3} step_p95={:.3} \
         update_p50={:.2} update_p95={:.2} impact_seq={} remainder_rows={} heaviest_island={track:?}          island_starts={}",
        k.min_impulse,
        k.min_speed,
        k.push,
        k.sever_push,
        impacts.len(),
        floors_down.len(),
        below_cut - lost.len(),
        republish.len(),
        after_rep.len(),
        islands.len(),
        st.p50,
        st.p95,
        u.p50,
        u.p95,
        impacts.join(" "),
        rows.join(" "),
        island_rows.join(" "),
    );
}

fn cascade(name: &str, floors: u32, bays: (u32, u32)) {
    for min_impulse in [1e4, 1e5, 1e6] {
        for min_speed in [0.5, 1.0, 2.0] {
            for push in [0.0, 1000.0, 3000.0] {
                cascade_run(
                    name,
                    floors,
                    bays,
                    &Knobs {
                        min_impulse,
                        min_speed,
                        push,
                        sever_push: None,
                    },
                );
            }
        }
    }
}

#[test]
#[ignore]
fn probe_cascade_t30x1x1() {
    cascade("t30x1x1", 30, (1, 1));
}

#[test]
#[ignore]
fn probe_cascade_t30x2x2() {
    cascade("t30x2x2", 30, (2, 2));
}

#[test]
#[ignore]
fn probe_cascade_t40x1x1() {
    cascade("t40x1x1", 40, (1, 1));
}

/// One cascade run at the shipped impact values (the shipped-value check).
#[test]
#[ignore]
fn probe_cascade_shipped() {
    let i = c_setup().destruction.impact;
    for (name, floors, bays) in [
        ("t30x1x1", 30, (1, 1)),
        ("t30x2x2", 30, (2, 2)),
        ("t40x1x1", 40, (1, 1)),
    ] {
        cascade_run(
            name,
            floors,
            bays,
            &Knobs {
                min_impulse: i.min_impulse,
                min_speed: i.min_speed,
                push: i.push_acceleration,
                sever_push: None,
            },
        );
    }
}

/// The shipped impact values at a ladder of sever pushes (2000 severs every member but t40x1x1,
/// TASK-024 P3): does a gentler sever drop the upper part on the remainder?
#[test]
#[ignore]
fn probe_cascade_sever_push() {
    let i = c_setup().destruction.impact;
    for sever in [2000.0, 2500.0, 3000.0] {
        for (name, floors, bays) in [
            ("t30x1x1", 30, (1, 1)),
            ("t30x2x2", 30, (2, 2)),
            ("t40x1x1", 40, (1, 1)),
        ] {
            cascade_run(
                name,
                floors,
                bays,
                &Knobs {
                    min_impulse: i.min_impulse,
                    min_speed: i.min_speed,
                    push: i.push_acceleration,
                    sever_push: Some(sever),
                },
            );
        }
    }
}

// ---- islands on the ground ----------------------------------------------------------------------

#[test]
#[ignore]
fn probe_island_ground() {
    for (name, floors, bays) in [
        ("t30x1x1", 30, (1, 1)),
        ("t40x1x1", 40, (1, 1)),
        ("t30x2x2", 30, (2, 2)),
    ] {
        let mut setup = impacts_off(c_setup());
        let s = tower(&setup, floors, bays, SITE);
        setup.destruction.hit.radius = reach(&s) + 0.5;
        let mut app = open_app(setup, 1);
        add_starts(&mut app);
        let root = spawn_tower(&mut app, Arc::clone(&s), 0);
        hit(&mut app, axis_point(&s, 0), Vec3::X);
        // Every island seen (they merge into rubble once they rest).
        let mut islands: BTreeMap<Entity, f32> = BTreeMap::new();
        for _ in 0..WATCH_STEPS {
            app.update();
            let world = app.world_mut();
            islands.extend(
                world
                    .query_filtered::<(Entity, &Mass), With<IslandRoot>>()
                    .iter(world)
                    .map(|(e, m)| (e, m.0)),
            );
        }
        let step = app.world().resource::<PhysicsStep>().get();
        let mut rows = Vec::new();
        for start in starts(&app) {
            let (island, other) = if islands.contains_key(&start.entity1) {
                (start.entity1, start.entity2)
            } else if islands.contains_key(&start.entity2) {
                (start.entity2, start.entity1)
            } else {
                continue;
            };
            if other == root || islands.contains_key(&other) {
                continue;
            }
            let ground = app.world().get::<ZoneBlock>(other).is_none();
            let m = islands[&island];
            let j = start.impact.normal_impulse();
            rows.push(format!(
                "({},{},{},{:?},{:?})",
                start.step,
                if ground { "ground" } else { "zone" },
                variant(&start.impact),
                j.map(|j| j.round()),
                j.map(|j| (j / m * 1000.0).round() / 1000.0)
            ));
        }
        println!(
            "PROBE island_ground member={name} islands={} masses={:?} end_step={step} starts={} rows={}",
            islands.len(),
            islands.values().collect::<Vec<_>>(),
            rows.len(),
            rows.join(" ")
        );
    }
}
