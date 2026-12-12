//! P3 `probe_island` (TASK-024): severing hits on tall synthetic towers (city compounds off).
//! Members t30x1x1, t30x2x2, t40x1x1; hits on the tower axis at the mid height of level 0 and
//! level 2, radius = footprint radius + 0.5 m, push along +X at a ladder of accelerations (0 = no
//! push). Per run: zone and island sizes, the island's block-mass sum and whether its `Mass` is
//! clamped, the steps of hit, wake, island commit, op finish and arming, the weld breaks, the
//! island centroid height (at the finish, lowest, at 20 s after the arming), the lowest corner
//! below the ground per kind (island block, welded zone body, free zone body), incomplete steps,
//! and the native step and update wall time p50/p95 from the hit on.
//!
//! `probe_island_contacts` re-runs the shipped collapse at a ladder of `max_contact_constraints`.
//!
//! Prints `PROBE ...` lines and asserts only harness conditions.
//! Run: `cargo test -p game --release --test probes model_c_island_probe:: -- --ignored --nocapture
//! --test-threads 1`, then `grep -o "PROBE .*"`.

use crate::common;
use crate::model_c_gates;

use bevy::prelude::*;
use common::model_c::{hit, log, open_app, rest_off, seen, spawn_tower, tower};
use common::{c_setup, steps};
use game::config::GameSetup;
use game::destruction::{BuildingDamage, DestructionWeld, IslandRoot, LogEntry, ZoneBlock};
use game::perf::percentiles;
use model_c_gates::island::{axis_point, lowest, reach};
use model_c_gates::scenes::SITE;
use oxijolt_bevy::{Ccd, FixedJoint, JointBroken, JoltDiagnostics};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Instant;
use structure::Structure;

/// 20 s at 64 Hz.
const RUN_STEPS: u64 = 1280;
const MEMBERS: [(&str, u32, (u32, u32)); 3] = [
    ("t30x1x1", 30, (1, 1)),
    ("t30x2x2", 30, (2, 2)),
    ("t40x1x1", 40, (1, 1)),
];

#[derive(Default)]
struct Sample {
    /// Island block centroid, world y (mean of block centers), per island root.
    centroid: Vec<(Entity, f32)>,
    island_low: f32,
    welded_low: f32,
    free_low: f32,
    /// Farthest zone body from the site (world x/z), m.
    far: f32,
}

fn sample(app: &mut App, s: &Structure) -> Sample {
    let world = app.world_mut();
    let welded: BTreeSet<Entity> = world
        .query_filtered::<&FixedJoint, With<DestructionWeld>>()
        .iter(world)
        .flat_map(|j| [j.body1, j.body2])
        .collect();
    let mut out = Sample {
        island_low: f32::INFINITY,
        welded_low: f32::INFINITY,
        free_low: f32::INFINITY,
        ..default()
    };
    for (e, z, t) in world
        .query::<(Entity, &ZoneBlock, &Transform)>()
        .iter(world)
    {
        let low = lowest(t, s.blocks()[z.block as usize].half_extents);
        out.far = out.far.max(t.translation.xz().distance(SITE));
        let slot = if welded.contains(&e) {
            &mut out.welded_low
        } else {
            &mut out.free_low
        };
        *slot = slot.min(low);
    }
    let roots: Vec<(Entity, Transform, Vec<Entity>)> = world
        .query_filtered::<(Entity, &Transform, &Children), With<IslandRoot>>()
        .iter(world)
        .map(|(e, t, c)| (e, *t, c.iter().collect()))
        .collect();
    for (root, rt, children) in roots {
        let mut sum = 0.0;
        let mut n = 0.0;
        for c in children {
            let Some(block) = world.get::<game::destruction::IslandBlock>(c).copied() else {
                continue;
            };
            let Some(ct) = world.get::<Transform>(c).copied() else {
                continue;
            };
            let t = rt.mul_transform(ct);
            out.island_low = out
                .island_low
                .min(lowest(&t, s.blocks()[block.block as usize].half_extents));
            sum += t.translation.y;
            n += 1.0;
        }
        if n > 0.0 {
            out.centroid.push((root, sum / n));
        }
    }
    out
}

struct Outcome {
    fell: f32,
    breaks: usize,
}

fn run(
    setup: GameSetup,
    name: &str,
    floors: u32,
    bays: (u32, u32),
    level: u32,
    push: f32,
    ccd: bool,
) -> Outcome {
    let mut setup = setup;
    let s = tower(&setup, floors, bays, SITE);
    let radius = reach(&s) + 0.5;
    setup.destruction.hit.radius = radius;
    setup.destruction.hit.push_acceleration = push.max(1.0);
    let contacts = setup.physics.max_contact_constraints;
    let mut app = open_app(setup, 1);
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    let center = axis_point(&s, level);
    let direction = if push > 0.0 { Vec3::X } else { Vec3::ZERO };
    hit(&mut app, center, direction);
    let hit_step = steps(&app);
    let mut finish_centroid: Option<f32> = None;
    let mut min_centroid = f32::INFINITY;
    let (mut island_low, mut welded_low, mut free_low) =
        (f32::INFINITY, f32::INFINITY, f32::INFINITY);
    let mut update_ms = Vec::new();
    let mut step_ms = Vec::new();
    let mut end = None;
    let mut armed = None;
    let mut below: Option<(u64, Option<f32>, f32)> = None;
    let mut far = 0.0f32;
    let ground_half = app
        .world()
        .resource::<game::city::City>()
        .layout
        .ground_size
        / 2.0;
    let cap = hit_step + 4 * RUN_STEPS;
    while end.is_none_or(|e| steps(&app) < e) && steps(&app) < cap {
        if ccd {
            let world = app.world_mut();
            let fresh: Vec<Entity> = world
                .query_filtered::<Entity, (With<ZoneBlock>, Without<Ccd>)>()
                .iter(world)
                .collect();
            for e in fresh {
                world.entity_mut(e).insert(Ccd);
            }
        }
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
        let d = app
            .world()
            .get::<BuildingDamage>(root)
            .expect("GATE BROKEN: no damage");
        let idle = d.op.is_none() && d.hits.is_empty();
        let a = d.zones.first().and_then(|z| z.armed_at);
        if armed.is_none() && a.is_some() {
            armed = a;
            end = Some(steps(&app) + RUN_STEPS);
        }
        let smp = sample(&mut app, &s);
        if let Some(&(_, c)) = smp.centroid.first() {
            if idle && finish_centroid.is_none() {
                finish_centroid = Some(c);
            }
            min_centroid = min_centroid.min(c);
        }
        if below.is_none() && smp.welded_low.min(smp.free_low) < -1.0 {
            below = Some((steps(&app), smp.centroid.first().map(|c| c.1), smp.far));
        }
        far = far.max(smp.far);
        island_low = island_low.min(smp.island_low);
        welded_low = welded_low.min(smp.welded_low);
        free_low = free_low.min(smp.free_low);
    }
    let end_centroid = sample(&mut app, &s).centroid.first().map(|c| c.1);
    let entries = log(&app).to_vec();
    let wake = entries.iter().find_map(|e| match e {
        LogEntry::Wake { step, blocks, .. } => Some((*step, blocks.len())),
        _ => None,
    });
    let islands: Vec<(u64, usize, f64, bool)> = entries
        .iter()
        .filter_map(|e| match e {
            LogEntry::Island {
                step,
                blocks,
                mass_sum,
                clamped,
                ..
            } => Some((*step, blocks.len(), *mass_sum, *clamped)),
            _ => None,
        })
        .collect();
    let d = app.world().get::<BuildingDamage>(root).expect("damage");
    let finish = d.clock;
    let breaks = seen::<JointBroken>(&app).len();
    let failures = common::model_c::failures(&app);
    let incomplete = app.world().resource::<JoltDiagnostics>().incomplete_steps();
    let (u, st) = (percentiles(&update_ms), percentiles(&step_ms));
    let fell = finish_centroid
        .zip(end_centroid)
        .map_or(f32::NAN, |(a, b)| a - b);
    println!(
        "PROBE island member={name} floors={floors} level={level} radius={radius:.2} push={push} \
         ccd={ccd} first_below_1m={below:?} far_m={far:.1} ground_half={ground_half} contacts={contacts} zone={:?} islands={islands:?} hit_step={hit_step} finish_step={finish} \
         armed_step={armed:?} breaks={breaks} centroid_finish={finish_centroid:?} \
         centroid_min={min_centroid:.3} centroid_end={end_centroid:?} fell_m={fell:.3} \
         island_low={island_low:.4} welded_low={welded_low:.4} free_low={free_low:.4} \
         incomplete_steps={incomplete} failures={failures:?} step_p50={:.3} step_p95={:.3} \
         update_p50={:.2} update_p95={:.2} refused={:?}",
        wake,
        st.p50,
        st.p95,
        u.p50,
        u.p95,
        entries
            .iter()
            .filter(|e| matches!(e, LogEntry::Refused { .. }))
            .collect::<Vec<_>>(),
    );
    Outcome { fell, breaks }
}

#[test]
#[ignore]
fn probe_island() {
    let pushes = [0.0, 2000.0, 2500.0, 3000.0, 6000.0];
    for (name, floors, bays) in MEMBERS {
        for level in [0, 2] {
            for push in pushes {
                let o = run(rest_off(c_setup()), name, floors, bays, level, push, false);
                println!(
                    "PROBE island_summary member={name} level={level} push={push} fell_m={:.3} breaks={}",
                    o.fell, o.breaks
                );
            }
        }
    }
}

/// The shipped push and the collapse alone at a ladder of contact-constraint buffers.
#[test]
#[ignore]
fn probe_island_contacts() {
    for contacts in [256, 512, 1024, 2048, 4096] {
        for (name, floors, bays) in MEMBERS {
            let mut setup = rest_off(c_setup());
            setup.physics.max_contact_constraints = contacts;
            let push = setup.destruction.hit.push_acceleration;
            run(setup, name, floors, bays, 0, push, false);
        }
    }
}

/// Debris below the ground: the corpus at the pushes that sever, with and without `Ccd` on the
/// zone bodies.
#[test]
#[ignore]
fn probe_island_tunnel() {
    for (name, floors, bays) in MEMBERS {
        for push in [3000.0, 6000.0] {
            for ccd in [false, true] {
                let mut setup = rest_off(c_setup());
                setup.destruction.max_islands_in_flight = 64;
                run(setup, name, floors, bays, 0, push, ccd);
            }
        }
    }
}
