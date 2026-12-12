//! P1: the cost of the city as static compounds (TASK-024). Prints `PROBE ...` lines and asserts
//! only harness conditions; the numbers set `compound_blocks_per_step` and `max_bodies`.
//!
//! Run in release, alone:
//! `cargo test -p game --release --test probes -- --ignored --nocapture --test-threads 1 model_c_city_probe::<name>`
//! and extract with `grep -o "PROBE .*"`.

use crate::common;

use bevy::prelude::*;
use common::model_c::{city_app, compounds, failures, run_until_compounds};
use common::{c_setup, steps};
use game::city::City;
use game::destruction::CompoundBlock;
use game::perf::percentiles;
use game::proving_ground::{ProvingGroundAction, StandIn, StandInIntent};
use oxijolt_bevy::{JoltDiagnostics, JoltWorld, PhysicsStep, PhysicsSystems, Teleport};
use std::time::Instant;

/// One `PROBE` line.
fn out(line: String) {
    println!("PROBE {line}");
}

/// Working set and private bytes of this process, MiB (Windows, via PowerShell).
fn memory() -> (f64, f64) {
    let pid = std::process::id();
    let script = format!(
        "$p = Get-Process -Id {pid}; Write-Output $p.WorkingSet64; Write-Output $p.PrivateMemorySize64"
    );
    let output = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Command", &script])
        .output()
        .expect("GATE BROKEN: powershell");
    let text = String::from_utf8_lossy(&output.stdout);
    let mut values = text
        .lines()
        .filter_map(|l| l.trim().parse::<f64>().ok())
        .map(|b| b / (1024.0 * 1024.0));
    (
        values.next().unwrap_or(f64::NAN),
        values.next().unwrap_or(f64::NAN),
    )
}

/// Wall time of whole fixed ticks, of each `Prepare`, and the native step, per tick.
#[derive(Resource, Default)]
struct Clock {
    tick: Option<Instant>,
    prepare: Option<Instant>,
    ticks_ms: Vec<f32>,
    prepares_ms: Vec<f32>,
    steps_ms: Vec<f32>,
}

fn tick_start(mut c: ResMut<Clock>) {
    c.tick = Some(Instant::now());
}
fn tick_end(mut c: ResMut<Clock>) {
    if let Some(t) = c.tick.take() {
        c.ticks_ms.push(t.elapsed().as_secs_f32() * 1e3);
    }
}
fn prepare_start(mut c: ResMut<Clock>) {
    c.prepare = Some(Instant::now());
}
fn prepare_end(mut c: ResMut<Clock>) {
    if let Some(t) = c.prepare.take() {
        c.prepares_ms.push(t.elapsed().as_secs_f32() * 1e3);
    }
}
fn native_step(mut c: ResMut<Clock>, d: Res<JoltDiagnostics>, step: Res<PhysicsStep>) {
    if step.get() > 0 {
        c.steps_ms.push(d.last_step_duration().as_secs_f32() * 1e3);
    }
}

fn add_clock(app: &mut App) {
    app.init_resource::<Clock>()
        .add_systems(FixedFirst, tick_start)
        .add_systems(FixedLast, tick_end)
        .add_systems(
            FixedPostUpdate,
            (
                prepare_start.before(PhysicsSystems::Prepare),
                prepare_end
                    .after(PhysicsSystems::Prepare)
                    .before(PhysicsSystems::SyncToPhysics),
                native_step.after(PhysicsSystems::Breakables),
            ),
        );
}

fn reset_clock(app: &mut App) {
    *app.world_mut().resource_mut::<Clock>() = Clock::default();
}

fn stats(v: &[f32]) -> String {
    if v.is_empty() {
        return "n=0".into();
    }
    let s = percentiles(v);
    format!(
        "n={} p50={:.3} p95={:.3} max={:.3}",
        v.len(),
        s.p50,
        s.p95,
        s.max
    )
}

/// `updates` updates; the step, tick, `Prepare` and update wall times of the window.
fn window(app: &mut App, what: &str, updates: u32) {
    reset_clock(app);
    let mut update_ms = Vec::new();
    for _ in 0..updates {
        let t = Instant::now();
        app.update();
        update_ms.push(t.elapsed().as_secs_f32() * 1e3);
    }
    let c = app.world().resource::<Clock>();
    let bodies = app.world().resource::<JoltWorld>().body_count();
    let incomplete = app.world().resource::<JoltDiagnostics>().incomplete_steps();
    out(format!(
        "window {what}: bodies={bodies} incomplete_steps={incomplete} | step {} | tick {} | prepare {} | update {}",
        stats(&c.steps_ms),
        stats(&c.ticks_ms),
        stats(&c.prepares_ms),
        stats(&update_ms)
    ));
}

/// City app `seed` with `per_step` (or the shipped value), the clock added before the start.
fn app_with(seed: u64, per_step: Option<u32>, compounds_on: bool) -> App {
    let mut setup = c_setup();
    setup.seed = seed;
    if let Some(n) = per_step {
        setup.destruction.compound_blocks_per_step = n;
    }
    setup.destruction.city_compounds = compounds_on;
    let mut app = city_app(setup, 1);
    add_clock(&mut app);
    app
}

/// Spawns the compounds and prints how long it took; returns the app ready.
fn create(seed: u64, per_step: Option<u32>) -> App {
    let (ws0, pb0) = memory();
    let t0 = Instant::now();
    let mut app = app_with(seed, per_step, true);
    let structures_s = t0.elapsed().as_secs_f64();
    let (ws1, pb1) = memory();
    let t = Instant::now();
    let mut worst = 0f32;
    let mut updates = 0u32;
    while !compounds(&app).done() && !compounds(&app).refused {
        let u = Instant::now();
        app.update();
        worst = worst.max(u.elapsed().as_secs_f32() * 1e3);
        updates += 1;
        assert!(updates < 100_000, "GATE BROKEN: compounds never done");
    }
    let wall = t.elapsed().as_secs_f64() * 1e3;
    let (ws2, pb2) = memory();
    let p = compounds(&app).clone();
    let late = app
        .world()
        .resource::<JoltDiagnostics>()
        .late_compound_builds();
    let max_children = {
        let world = app.world_mut();
        let mut per_root = std::collections::BTreeMap::<Entity, u32>::new();
        let mut q = world.query::<(&CompoundBlock, &ChildOf)>();
        for (_, c) in q.iter(world) {
            *per_root.entry(c.parent()).or_default() += 1;
        }
        per_root.values().copied().max().unwrap_or(0)
    };
    let c = app.world().resource::<Clock>();
    let mut worst_ticks: Vec<(usize, f32, f32)> = c
        .ticks_ms
        .iter()
        .zip(&c.prepares_ms)
        .enumerate()
        .map(|(i, (&t, &p))| (i + 1, t, p))
        .collect();
    worst_ticks.sort_by(|a, b| b.1.total_cmp(&a.1));
    worst_ticks.truncate(6);
    let worst_ticks: Vec<String> = worst_ticks
        .iter()
        .map(|(s, t, p)| format!("step{s}:tick{t:.1}/prepare{p:.1}"))
        .collect();
    out(format!(
        "create-worst seed={seed} per_step={per_step:?} {}",
        worst_ticks.join(" ")
    ));
    out(format!(
        "create seed={seed} per_step={} roots={} blocks={} max_children={max_children} refused={} \
         structures_s={structures_s:.2} compounds_ms={wall:.0} steps={}..{} updates={updates} \
         worst_update_ms={worst:.1} worst_tick_ms={:.1} worst_prepare_ms={:.1} late_builds={late} \
         failures={:?}",
        per_step.map_or("shipped".into(), |n| n.to_string()),
        p.spawned,
        p.blocks,
        p.refused,
        p.started_step.unwrap_or(0),
        p.done_step.unwrap_or(0),
        c.ticks_ms.iter().copied().fold(0.0, f32::max),
        c.prepares_ms.iter().copied().fold(0.0, f32::max),
        failures(&app),
    ));
    out(format!(
        "memory seed={seed} MiB working_set before={ws0:.0} structures={ws1:.0} compounds={ws2:.0} | \
         private before={pb0:.0} structures={pb1:.0} compounds={pb2:.0}"
    ));
    app
}

/// Footprints (as world AABB of the oriented rectangle) of the buildings that intersect the square
/// of half side `half` around `center`.
fn buildings_near(app: &App, center: Vec2, half: f32) -> Vec<(usize, u32, f32)> {
    let layout = &app.world().resource::<City>().layout;
    layout
        .buildings
        .iter()
        .enumerate()
        .filter(|(_, b)| {
            let r = b.half_extents.length();
            (b.center.x - center.x).abs() < half + r && (b.center.y - center.y).abs() < half + r
        })
        .map(|(i, b)| (i, b.floors, b.height))
        .collect()
}

/// A ground point whose square of half side `half` meets no building, nearest to the origin.
fn clear_point(app: &App, half: f32) -> Vec2 {
    let g = app.world().resource::<City>().layout.ground_size / 2.0 - half;
    let mut best: Option<Vec2> = None;
    let mut z = -g;
    while z <= g {
        let mut x = -g;
        while x <= g {
            let p = Vec2::new(x, z);
            if best.is_none_or(|b| p.length() < b.length())
                && buildings_near(app, p, half).is_empty()
            {
                best = Some(p);
            }
            x += 4.0;
        }
        z += 4.0;
    }
    best.expect("GATE BROKEN: no clear ground")
}

fn drop_pile(app: &mut App, center: Vec2) {
    for _ in 0..32 {
        app.world_mut().write_message(ProvingGroundAction::Spawn {
            center,
            count: Some(64),
        });
        for _ in 0..82 {
            app.update();
        }
    }
}

#[test]
#[ignore = "probe: run on demand, see the module docs"]
fn probe_city_cost() {
    let _lock = common::model_c::city_lock();
    // Creation at several slice sizes (seed 42).
    for per_step in [4096, 16384, 65536, u32::MAX] {
        let app = create(42, Some(per_step));
        drop(app);
    }
    // Shipped slice size, then the steady costs.
    let mut app = create(42, None);
    window(&mut app, "seed=42 intact city", 640);
    // Spawn points of the S2a proving ground and of the perf run against the city footprints.
    let pg = c_setup().proving_ground;
    let start = Vec2::new(pg.stand_in.start.0, pg.stand_in.start.1);
    let building_at = start + Vec2::new(pg.building.offset.0, pg.building.offset.1);
    out(format!(
        "spawn stand_in {start}: buildings within 2 m {:?}; proving building at {building_at}: within 10 m {:?}; perf boxes (500, 56 m square) at {start}: {:?}",
        buildings_near(&app, start, 2.0),
        buildings_near(&app, building_at, 10.0),
        buildings_near(&app, start, 28.0)
    ));
    let boxes = {
        let s = c_setup();
        game::proving_ground::box_layout(
            &s.proving_ground.boxes,
            start,
            s.session.perf.physics_boxes,
        )
    };
    let half_box = pg.boxes.size * 0.87;
    let inside: Vec<(usize, usize)> = {
        let layout = &app.world().resource::<City>().layout;
        boxes
            .iter()
            .enumerate()
            .flat_map(|(k, t)| {
                let p = t.translation.xz();
                layout
                    .buildings
                    .iter()
                    .enumerate()
                    .filter_map(move |(i, b)| {
                        let d = p - b.center;
                        let side = Vec2::new(-b.axis.y, b.axis.x);
                        let inside = d.dot(b.axis).abs() < b.half_extents.x + half_box
                            && d.dot(side).abs() < b.half_extents.y + half_box;
                        inside.then_some((k, i))
                    })
            })
            .collect()
    };
    out(format!(
        "spawn perf boxes inside footprints (box, building): {} {:?}",
        inside.len(),
        inside.iter().take(12).collect::<Vec<_>>()
    ));
    // 2048 boxes beside a building: 32 batches of 64 on a clear 20 m square.
    let beside = clear_point(&app, 12.0);
    drop_pile(&mut app, beside);
    window(
        &mut app,
        &format!("seed=42 city + 2048 boxes beside at {beside}"),
        640,
    );
    app.world_mut().write_message(ProvingGroundAction::Clear);
    for _ in 0..4 {
        app.update();
    }
    // 2048 boxes onto a low building (at most 2 floors).
    let low = {
        let layout = &app.world().resource::<City>().layout;
        let (i, b) = layout
            .buildings
            .iter()
            .enumerate()
            .filter(|(_, b)| b.floors <= 2)
            .min_by(|a, b| a.1.center.length().total_cmp(&b.1.center.length()))
            .expect("GATE BROKEN: no low building");
        (i, b.center, b.height)
    };
    drop_pile(&mut app, low.1);
    window(
        &mut app,
        &format!(
            "seed=42 city + 2048 boxes onto building {} (h {} m)",
            low.0, low.2
        ),
        640,
    );
    app.world_mut().write_message(ProvingGroundAction::Clear);
    for _ in 0..4 {
        app.update();
    }
    // The stand-in walking through the nearest tall building.
    let target = {
        let layout = &app.world().resource::<City>().layout;
        layout
            .buildings
            .iter()
            .filter(|b| b.floors >= 5)
            .min_by(|a, b| a.center.length().total_cmp(&b.center.length()))
            .expect("GATE BROKEN: no 5-floor building")
            .center
    };
    {
        let world = app.world_mut();
        let mut q = world.query_filtered::<(Entity, &mut Transform), With<StandIn>>();
        let (e, mut t) = q.single_mut(world).expect("GATE BROKEN: stand-in");
        t.translation.x = target.x;
        t.translation.z = target.y + 20.0;
        world.entity_mut(e).insert(Teleport);
    }
    app.update();
    // Yaw 0 walks along -Z: through the building's center.
    app.insert_resource(StandInIntent {
        axis: Vec2::Y,
        yaw: 0.0,
        ..Default::default()
    });
    window(&mut app, "seed=42 city + stand-in through a building", 448);
    app.insert_resource(StandInIntent::default());
    out(format!(
        "after seed=42 steps={} failures={:?}",
        steps(&app),
        failures(&app)
    ));
    drop(app);
    // City off, same windows for the baseline.
    let (ws0, pb0) = memory();
    let mut app = app_with(42, None, false);
    for _ in 0..64 {
        app.update();
    }
    let (ws1, pb1) = memory();
    out(format!(
        "memory seed=42 city_compounds=false MiB working_set before={ws0:.0} after={ws1:.0} | private before={pb0:.0} after={pb1:.0}"
    ));
    window(&mut app, "seed=42 city off", 640);
    drop(app);
    // Counts and creation on the other golden seeds.
    for seed in [1, 2] {
        let mut app = create(seed, None);
        window(&mut app, &format!("seed={seed} intact city"), 320);
        let _ = run_until_compounds(&mut app);
    }
}
