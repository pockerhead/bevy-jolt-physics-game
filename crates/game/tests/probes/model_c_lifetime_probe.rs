//! P0: what the debris lifetime rule builds on (TASK-027). A static rubble compound root gets
//! new collider children while it lives; these probes measure whether the plugin rebuilds it,
//! when the new geometry is live, whether the first creation leaves a support gap, which sleeping
//! bodies the rebuild wakes, and the extent limit. Prints `PROBE ...` lines and asserts only
//! harness conditions.
//!
//! Run in release, alone:
//! `cargo test -p game --release --test probes model_c_lifetime_probe:: -- --ignored --nocapture --test-threads 1`
//! and extract with `grep -o "PROBE .*"`.

use crate::common;
use crate::model_c_gates;

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use common::model_c::{failures, open_app, seen};
use common::{body_of, c_setup, steps};
use oxijolt_bevy::{
    Collider, CompoundRebuildFailed, Friction, JoltDiagnostics, JoltWorld, Mass, RigidBody,
};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

const HALF: f32 = 0.25;

/// Zone and island bodies.
type LiveBody = Or<(
    With<game::destruction::ZoneBlock>,
    With<game::destruction::IslandRoot>,
)>;

fn out(line: String) {
    println!("PROBE {line}");
}

fn cube() -> Collider {
    Collider::cuboid(Vec3::splat(HALF)).expect("GATE BROKEN: cube collider")
}

fn rebuilds(app: &App) -> (u64, u64) {
    let d = app.world().resource::<JoltDiagnostics>();
    (d.compound_rebuilds(), d.late_compound_builds())
}

fn native_bodies(app: &App) -> u32 {
    app.world().resource::<JoltWorld>().body_count()
}

fn active(app: &mut App, e: Entity) -> Option<bool> {
    let id = body_of(app, e)?;
    app.world()
        .resource::<JoltWorld>()
        .body(id)
        .ok()
        .map(|b| b.is_active())
}

fn y_of(app: &App, e: Entity) -> f32 {
    app.world()
        .get::<Transform>(e)
        .expect("GATE BROKEN: no transform")
        .translation
        .y
}

/// A static root at the world origin with one cube child at each of `at`, spawned in one World
/// call. The root has no body until the next `Prepare`.
fn spawn_root(app: &mut App, at: &[Vec3]) -> Entity {
    let world = app.world_mut();
    let root = world
        .spawn((RigidBody::Static, Friction(0.6), Transform::IDENTITY))
        .id();
    add_children(app, root, at);
    root
}

fn add_children(app: &mut App, root: Entity, at: &[Vec3]) {
    let bundles: Vec<_> = at
        .iter()
        .map(|&p| (cube(), Transform::from_translation(p), ChildOf(root)))
        .collect();
    app.world_mut().spawn_batch(bundles);
}

fn dynamic_cube(app: &mut App, at: Vec3) -> Entity {
    app.world_mut()
        .spawn((
            RigidBody::Dynamic,
            cube(),
            Mass(100.0),
            Friction(0.6),
            Transform::from_translation(at),
        ))
        .id()
}

fn until_body(app: &mut App, e: Entity) -> u32 {
    for n in 1..=16 {
        app.update();
        if body_of(app, e).is_some() {
            return n;
        }
    }
    panic!("GATE BROKEN: no body after 16 updates");
}

fn until_asleep(app: &mut App, bodies: &[Entity]) {
    for _ in 0..2000 {
        app.update();
        if bodies.iter().all(|&e| active(app, e) == Some(false)) {
            return;
        }
    }
    panic!("GATE BROKEN: cubes never sleep");
}

fn grid(n: usize, origin: Vec3, spacing: f32) -> Vec<Vec3> {
    let side = (n as f32).sqrt().ceil() as usize;
    (0..n)
        .map(|i| {
            origin
                + Vec3::new(
                    (i % side) as f32 * spacing,
                    0.0,
                    (i / side) as f32 * spacing,
                )
        })
        .collect()
}

/// (a) Children added to a live static root: rebuild count, timing, when the geometry is live.
#[test]
#[ignore = "probe"]
fn probe_live_root_add() {
    for n in [1024usize, 4096, 16384] {
        let mut app = open_app(c_setup(), 1);
        let t = Instant::now();
        let root = spawn_root(&mut app, &grid(n, Vec3::new(100.0, HALF, 100.0), 1.0));
        let spawn_ms = t.elapsed().as_secs_f64() * 1e3;
        let t = Instant::now();
        let updates = until_body(&mut app, root);
        let first_ms = t.elapsed().as_secs_f64() * 1e3;
        for _ in 0..4 {
            app.update();
        }
        let before = native_bodies(&app);
        // 64 new children floating at y = 5 in a row; a probe cube 5 cm above the first one.
        let new: Vec<Vec3> = (0..64)
            .map(|i| Vec3::new(-100.0 - 2.0 * i as f32, 5.0, -100.0))
            .collect();
        let rest_y = new[0].y + 2.0 * HALF;
        let (r0, l0) = rebuilds(&app);
        add_children(&mut app, root, &new);
        let probe = dynamic_cube(&mut app, new[0] + Vec3::Y * (2.0 * HALF + 0.05));
        let mut lines = Vec::new();
        let mut landed = None;
        for u in 1..=40u32 {
            let t = Instant::now();
            app.update();
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let (r, l) = rebuilds(&app);
            let y = y_of(&app, probe);
            if u <= 6 {
                lines.push(format!(
                    "u{u}:step={} ms={ms:.2} rebuilds+{} late+{} y={y:.4}",
                    steps(&app),
                    r - r0,
                    l - l0
                ));
            }
            if landed.is_none() && active(&mut app, probe) == Some(false) {
                landed = Some((u, y));
            }
        }
        let y_end = y_of(&app, probe);
        out(format!(
            "a n={n} spawn_ms={spawn_ms:.1} first_body_updates={updates} first_ms={first_ms:.1} \
             bodies_before={before} bodies_after={} (probe cube +1) rebuilds_total={} \
             late_total={} rebuild_failed={} probe_y_end={y_end:.4} rest_y={:.4} \
             probe_asleep={landed:?} {}",
            native_bodies(&app),
            rebuilds(&app).0 - r0,
            rebuilds(&app).1 - l0,
            seen::<CompoundRebuildFailed>(&app).len(),
            rest_y + HALF,
            lines.join(" ")
        ));
        out(format!("a n={n} failures={:?}", failures(&app)));
    }
}

/// (b) The first merge: the root and its children appear in the same update as the despawn of a
/// sleeping cube that supports another one; then the same against a root that has a body.
#[test]
#[ignore = "probe"]
fn probe_creation_gap() {
    for live_root in [false, true] {
        let mut app = open_app(c_setup(), 1);
        let base = Vec3::new(150.0, HALF, 150.0);
        let bottom = dynamic_cube(&mut app, base);
        let top = dynamic_cube(&mut app, base + Vec3::Y * 2.0 * HALF);
        let existing = live_root.then(|| {
            let r = spawn_root(&mut app, &[Vec3::new(160.0, HALF, 160.0)]);
            until_body(&mut app, r);
            r
        });
        until_asleep(&mut app, &[bottom, top]);
        let rest = y_of(&app, top);
        let pose = *app.world().get::<Transform>(bottom).unwrap();
        let mut at: Vec<Vec3> = vec![pose.translation];
        at.extend((1..64).map(|i| Vec3::new(170.0 + 2.0 * i as f32, HALF, 170.0)));
        app.world_mut().entity_mut(bottom).despawn();
        let (r0, _) = rebuilds(&app);
        match existing {
            Some(root) => {
                let bundles: Vec<_> = at
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| {
                        let t = if i == 0 {
                            pose
                        } else {
                            Transform::from_translation(p)
                        };
                        (cube(), t, ChildOf(root))
                    })
                    .collect();
                app.world_mut().spawn_batch(bundles);
            }
            None => {
                spawn_root(&mut app, &at);
            }
        }
        let mut ys = Vec::new();
        let mut lowest = rest;
        for u in 1..=8 {
            app.update();
            let y = y_of(&app, top);
            lowest = lowest.min(y);
            ys.push(format!("u{u}:y={y:.5} rebuilds+{}", rebuilds(&app).0 - r0));
        }
        for _ in 0..64 {
            app.update();
            lowest = lowest.min(y_of(&app, top));
        }
        out(format!(
            "b live_root={live_root} rest_y={rest:.5} lowest={lowest:.5} drop_mm={:.2} end_y={:.5} \
             top_active={:?} {} failures={:?}",
            (rest - lowest) * 1e3,
            y_of(&app, top),
            active(&mut app, top),
            ys.join(" "),
            failures(&app)
        ));
    }
}

/// (c) Which sleeping bodies a rebuild wakes: inside the root's bounds vs outside.
#[test]
#[ignore = "probe"]
fn probe_wake_reach() {
    let mut app = open_app(c_setup(), 1);
    let c = Vec3::new(300.0, HALF, 300.0);
    let corners: Vec<Vec3> = [(-20.0, -20.0), (20.0, -20.0), (-20.0, 20.0), (20.0, 20.0)]
        .iter()
        .map(|&(x, z)| c + Vec3::new(x, 0.0, z))
        .collect();
    let root = spawn_root(&mut app, &corners);
    until_body(&mut app, root);
    let inside: Vec<Entity> = grid(32, c + Vec3::new(-12.0, 0.0, -12.0), 3.0)
        .into_iter()
        .map(|p| dynamic_cube(&mut app, p))
        .collect();
    let outside: Vec<Entity> = grid(32, Vec3::new(400.0, HALF, 300.0), 3.0)
        .into_iter()
        .map(|p| dynamic_cube(&mut app, p))
        .collect();
    let all: Vec<Entity> = inside.iter().chain(&outside).copied().collect();
    until_asleep(&mut app, &all);
    add_children(&mut app, root, &[c + Vec3::new(0.0, 0.0, 15.0)]);
    let mut lines = Vec::new();
    for u in 1..=3 {
        app.update();
        let woke_in = inside
            .iter()
            .filter(|&&e| active(&mut app, e) == Some(true))
            .count();
        let woke_out = outside
            .iter()
            .filter(|&&e| active(&mut app, e) == Some(true))
            .count();
        lines.push(format!("u{u}:inside={woke_in}/32 outside={woke_out}/32"));
    }
    out(format!(
        "c {} failures={:?}",
        lines.join(" "),
        failures(&app)
    ));
}

/// (d) The extent limit of a compound child position.
#[test]
#[ignore = "probe"]
fn probe_extent() {
    for x in [1990.0f32, 2001.0] {
        let mut app = open_app(c_setup(), 1);
        let root = spawn_root(
            &mut app,
            &[Vec3::new(0.0, -0.5, 0.0), Vec3::new(x, HALF, 0.0)],
        );
        for _ in 0..4 {
            app.update();
        }
        let first = body_of(&mut app, root).is_some();
        // The same child added to a live root.
        let live = spawn_root(&mut app, &[Vec3::new(0.0, -0.5, 10.0)]);
        until_body(&mut app, live);
        add_children(&mut app, live, &[Vec3::new(x, HALF, 10.0)]);
        for _ in 0..4 {
            app.update();
        }
        out(format!(
            "d x={x} first_creation_body={first} failures={:?}",
            failures(&app)
        ));
    }
}

/// (a2) Cost of repeated adds of 64 children against the root size, and how large one building's
/// rubble can get (block counts of the seed-42 buildings).
#[test]
#[ignore = "probe"]
fn probe_add_scaling() {
    for n in [1024usize, 2048, 4096, 8192, 16384] {
        let mut app = open_app(c_setup(), 1);
        let root = spawn_root(&mut app, &grid(n, Vec3::new(100.0, HALF, 100.0), 1.0));
        until_body(&mut app, root);
        let mut adds = Vec::new();
        for k in 0..3 {
            let new: Vec<Vec3> = (0..64)
                .map(|i| Vec3::new(-100.0 - 2.0 * i as f32, 5.0, -100.0 - 4.0 * k as f32))
                .collect();
            add_children(&mut app, root, &new);
            let mut ms = Vec::new();
            for _ in 0..3 {
                let t = Instant::now();
                app.update();
                ms.push(format!("{:.2}", t.elapsed().as_secs_f64() * 1e3));
            }
            adds.push(ms.join("/"));
        }
        let t = Instant::now();
        for _ in 0..64 {
            app.update();
        }
        let idle = t.elapsed().as_secs_f64() * 1e3 / 64.0;
        out(format!(
            "a2 n={n} add_update_ms(add,landing,next)=[{}] idle_update_ms={idle:.3} failures={:?}",
            adds.join(" "),
            failures(&app)
        ));
    }
    let (_, structures) = common::oracle(&c_setup());
    let mut counts: Vec<usize> = structures.iter().map(|s| s.blocks().len()).collect();
    counts.sort_unstable();
    let n = counts.len();
    out(format!(
        "a2 seed-42 blocks per building: n={n} p50={} p95={} p99={} max={} top5={:?}",
        counts[n / 2],
        counts[n * 95 / 100],
        counts[n * 99 / 100],
        counts[n - 1],
        &counts[n.saturating_sub(5)..]
    ));
}

/// Smoke: the shipped lifetime on the island corpus (shipped push, k = 1, 20 s watch): merged and
/// killed blocks, rubble children, live bodies at the end, plugin failures.
#[test]
#[ignore = "probe"]
fn probe_lifetime_smoke() {
    use game::destruction::{BlockHome, LogEntry, RubbleBlock};
    use model_c_gates::island::{CORPUS, shipped_island_scene};
    for member in &CORPUS {
        let mut scene = shipped_island_scene(*member, true);
        let app = &mut scene.app;
        let (mut rubble, mut killed, mut merges) = (0usize, 0usize, 0usize);
        for entry in common::model_c::log(app) {
            match entry {
                LogEntry::Rubble { blocks, .. } => {
                    merges += 1;
                    rubble += blocks.len();
                }
                LogEntry::Killed { blocks, .. } => killed += blocks.len(),
                _ => {}
            }
        }
        let world = app.world_mut();
        let children = world.query::<&RubbleBlock>().iter(world).count();
        let d = common::model_c::damage(app, scene.root).expect("GATE BROKEN: no damage");
        let mut homes = [0usize; 5];
        for h in &d.home {
            homes[match h {
                BlockHome::Static => 0,
                BlockHome::Zone(_) => 1,
                BlockHome::Island(_) => 2,
                BlockHome::Rubble(_) => 3,
                BlockHome::Gone => 4,
            }] += 1;
        }
        out(format!(
            "smoke member={} step={} merges={merges} rubble_logged={rubble} rubble_children={children} \
             killed_logged={killed} homes(static,zone,island,rubble,gone)={homes:?} welds={} \
             native_bodies={} failures={:?}",
            member.name,
            steps(app),
            d.welds.len(),
            native_bodies(app),
            failures(app)
        ));
    }
}

/// Wall time of whole fixed ticks and the native step, per tick.
#[derive(Resource, Default)]
struct Clock {
    tick: Option<Instant>,
    ticks_ms: Vec<f32>,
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

fn native_step(mut c: ResMut<Clock>, d: Res<JoltDiagnostics>) {
    c.steps_ms.push(d.last_step_duration().as_secs_f32() * 1e3);
}

fn stats(v: &[f32]) -> String {
    if v.is_empty() {
        return "n=0".into();
    }
    let s = game::perf::percentiles(v);
    format!(
        "n={} p50={:.3} p95={:.3} max={:.3}",
        v.len(),
        s.p50,
        s.p95,
        s.max
    )
}

/// `updates` updates (k = 1): tick and native step percentiles, bodies, rubble children.
fn window(app: &mut App, what: &str, updates: u32) {
    *app.world_mut().resource_mut::<Clock>() = Clock::default();
    for _ in 0..updates {
        app.update();
    }
    let rubble = {
        let world = app.world_mut();
        world
            .query::<&game::destruction::RubbleBlock>()
            .iter(world)
            .count()
    };
    let c = app.world().resource::<Clock>();
    out(format!(
        "perf window {what}: bodies={} rubble_children={rubble} incomplete_steps={} | tick {} | step {}",
        native_bodies(app),
        app.world().resource::<JoltDiagnostics>().incomplete_steps(),
        stats(&c.ticks_ms),
        stats(&c.steps_ms)
    ));
}

/// Step 6: tick cost with the rubble of up to 10 collapse hits present (seed 42, shipped config,
/// k = 1). Each hit waits until its debris that no weld ties to a building merged or was killed
/// (harness cap 8192 steps), printing the merge updates' wall times and rebuild counts.
#[test]
#[ignore = "probe"]
fn probe_rubble_perf() {
    rubble_perf(10);
}

/// The first two hits of `probe_rubble_perf` only (the 626 wait that ends with awake debris).
#[test]
#[ignore = "probe"]
fn probe_awake_after_two_hits() {
    rubble_perf(2);
}

fn rubble_perf(n_hits: usize) {
    use common::model_c::{city_app, city_lock, log, run_until_compounds};
    use game::city::BuildingIndex;
    use game::destruction::{DamageHit, LogEntry};
    use model_c_gates::lifetime::{disjoint_collapse_hits, live_bodies, tied_now};
    use oxijolt_bevy::PhysicsSystems;
    let _lock = city_lock();
    let setup = c_setup();
    let (_, structures) = common::oracle(&setup);
    let hits: Vec<_> = disjoint_collapse_hits(&structures, 25)
        .into_iter()
        .take(n_hits)
        .collect();
    out(format!(
        "perf hits={} targets={:?}",
        hits.len(),
        hits.iter()
            .map(|h| (h.target, h.total()))
            .collect::<Vec<_>>()
    ));
    let mut app = city_app(setup, 1);
    app.init_resource::<Clock>()
        .add_systems(FixedFirst, tick_start)
        .add_systems(FixedLast, tick_end)
        .add_systems(
            FixedPostUpdate,
            native_step.after(PhysicsSystems::Breakables),
        );
    run_until_compounds(&mut app);
    window(&mut app, "intact", 640);
    let index = app.world().resource::<BuildingIndex>().0.clone();
    let mut roots: Vec<Entity> = Vec::new();
    for (i, h) in hits.iter().enumerate() {
        roots.extend(h.reached.iter().map(|&(j, _)| index[j as usize]));
        app.world_mut().write_message(DamageHit {
            center: h.center,
            direction: Vec3::X,
            radius: Some(h.radius),
        });
        let start = steps(&app);
        let mut merge_ms = Vec::new();
        let mut landing_ms = Vec::new();
        let mut merged = 0usize;
        let mut merges = 0usize;
        let mut landing_next = false;
        let (r0, l0) = rebuilds(&app);
        let mut residual = usize::MAX;
        let mut wakes = Wakes::default();
        let mut landing_bounds: Vec<(Vec3, Vec3)> = Vec::new();
        let mut merge_steps: Vec<u64> = Vec::new();
        while steps(&app) - start < 8192 {
            let from = log(&app).len();
            let was_landing = landing_next;
            let t = Instant::now();
            app.update();
            let ms = t.elapsed().as_secs_f32() * 1e3;
            if landing_next {
                landing_ms.push(ms);
                landing_next = false;
            }
            let merging: BTreeSet<u64> = log(&app)[from..]
                .iter()
                .filter_map(|e| match e {
                    LogEntry::Rubble { building, .. } => Some(*building),
                    _ => None,
                })
                .collect();
            wakes.observe(
                &mut app,
                !merging.is_empty(),
                was_landing.then_some(landing_bounds.as_slice()),
            );
            landing_bounds = merging
                .iter()
                .filter_map(|&b| {
                    common::model_c::damage(&app, index[b as usize]).and_then(|d| d.rubble_bounds)
                })
                .collect();
            if !merging.is_empty() {
                merge_steps.push(steps(&app));
            }
            let new: usize = log(&app)[from..]
                .iter()
                .map(|e| match e {
                    LogEntry::Rubble { blocks, .. } => blocks.len(),
                    _ => 0,
                })
                .sum();
            if new > 0 {
                merges += log(&app)[from..]
                    .iter()
                    .filter(|e| matches!(e, LogEntry::Rubble { .. }))
                    .count();
                merged += new;
                merge_ms.push(ms);
                landing_next = true;
            }
            if (steps(&app) - start).is_multiple_of(64) && steps(&app) - start > 256 {
                let mut untied = 0;
                for &r in &roots {
                    let tied = tied_now(&mut app, r);
                    untied += live_bodies(&mut app, r)
                        .iter()
                        .filter(|e| !tied.contains(e))
                        .count();
                }
                residual = untied;
                if untied == 0 {
                    break;
                }
            }
        }
        if residual > 0 {
            residual_detail(&mut app, &roots);
        }
        wakes.report(i, &mut app, &roots, &merge_steps);
        let (r1, l1) = rebuilds(&app);
        out(format!(
            "perf hit {i} building={} T={} steps={} merges={merges} merged_blocks={merged} residual_untied={residual} \
             merge_update_ms {} | landing_update_ms {} | compound_rebuilds +{} late_builds +{}",
            h.target,
            h.total(),
            steps(&app) - start,
            stats(&merge_ms),
            stats(&landing_ms),
            r1 - r0,
            l1 - l0
        ));
    }
    let killed: usize = log(&app)
        .iter()
        .map(|e| match e {
            LogEntry::Killed { blocks, .. } => blocks.len(),
            _ => 0,
        })
        .sum();
    let refused: Vec<String> = log(&app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Refused {
                building, reason, ..
            } => Some(format!("{building}:{reason:?}")),
            _ => None,
        })
        .collect();
    out(format!(
        "perf after {} hits: killed_blocks={killed} refused={refused:?} failures={:?}",
        hits.len(),
        failures(&app)
    ));
    window(&mut app, "rubble", 640);
}

/// Why debris is left after the wait: untied live bodies awake / asleep, and the buildings whose
/// state blocks a merge (`lifetime::idle`).
fn residual_detail(app: &mut App, roots: &[Entity]) {
    use model_c_gates::lifetime::{live_bodies, tied_now};
    let (mut awake, mut asleep) = (0, 0);
    let mut blocked = Vec::new();
    for &r in roots {
        let tied = tied_now(app, r);
        for e in live_bodies(app, r) {
            if tied.contains(&e) {
                continue;
            }
            match active(app, e) {
                Some(true) | None => awake += 1,
                Some(false) => asleep += 1,
            }
        }
        if let Some(d) = common::model_c::damage(app, r)
            && !game::destruction::lifetime::idle(d)
        {
            blocked.push(format!(
                "{r}: op={} pending={} withheld={} zones_unarmed={} pushing={}",
                d.op.is_some(),
                d.pending_islands.len(),
                d.withheld.len(),
                d.zones.iter().filter(|z| z.armed_at.is_none()).count(),
                d.zones.iter().filter(|z| z.push_until.is_some()).count()
            ));
        }
    }
    out(format!(
        "perf residual: untied awake={awake} asleep={asleep} blocked_buildings={blocked:?}"
    ));
    fastest(app, roots);
}

/// The fastest awake live bodies (speed, angular speed, position, kind, tied, blocks), and how many
/// awake live bodies move faster than 0.05 m/s or 0.05 rad/s.
fn fastest(app: &mut App, roots: &[Entity]) {
    use game::destruction::{BlockHome, IslandRoot};
    use model_c_gates::lifetime::tied_now;
    use oxijolt_bevy::JoltEntities;
    let mut tied = BTreeSet::new();
    for &r in roots {
        tied.extend(tied_now(app, r));
    }
    let mut blocks: BTreeMap<Entity, usize> = BTreeMap::new();
    for &r in roots {
        if let Some(d) = common::model_c::damage(app, r) {
            for h in &d.home {
                if let BlockHome::Zone(e) | BlockHome::Island(e) = *h {
                    *blocks.entry(e).or_default() += 1;
                }
            }
        }
    }
    let rows: Vec<(f32, f32, Vec3, bool, Entity)> = app
        .world_mut()
        .run_system_once(
            |bodies: JoltEntities,
             jolt: Res<JoltWorld>,
             q: Query<(Entity, &Transform, Has<IslandRoot>), LiveBody>| {
                q.iter()
                    .filter_map(|(e, t, island)| {
                        let body = jolt.body(bodies.body_of(e)?).ok()?;
                        if !body.is_active() {
                            return None;
                        }
                        let v = Vec3::from_array(body.linear_velocity().into()).length();
                        let w = Vec3::from_array(body.angular_velocity().into()).length();
                        Some((v, w, t.translation, island, e))
                    })
                    .collect::<Vec<_>>()
            },
        )
        .expect("GATE BROKEN: fastest");
    let moving = rows.iter().filter(|r| r.0 > 0.05 || r.1 > 0.05).count();
    let mut sorted = rows.clone();
    sorted.sort_by(|a, b| (b.0 + b.1).total_cmp(&(a.0 + a.1)));
    let top: Vec<String> = sorted
        .iter()
        .take(8)
        .map(|(v, w, p, island, e)| {
            format!(
                "{e} v={v:.3} w={w:.3} at=({:.1},{:.2},{:.1}) {} tied={} blocks={}",
                p.x,
                p.y,
                p.z,
                if *island { "island" } else { "zone" },
                tied.contains(e),
                blocks.get(e).copied().unwrap_or(0)
            )
        })
        .collect();
    out(format!(
        "perf awake detail: awake_live={} moving(>0.05)={moving} fastest={top:?}",
        rows.len()
    ));
    for (_, _, p, _, e) in sorted.iter().take(2) {
        nearest_static(app, *e, *p);
    }
}

/// The static geometry nearest to the body `e` at `p`: the closest rubble child and building
/// compound child (centre distance), and the body's position over the next 64 updates.
fn nearest_static(app: &mut App, e: Entity, p: Vec3) {
    use game::destruction::{CompoundBlock, RubbleBlock};
    let world = app.world_mut();
    let roots: BTreeMap<Entity, Transform> = world
        .query::<(Entity, &Transform)>()
        .iter(world)
        .map(|(e, t)| (e, *t))
        .collect();
    let mut rubble = f32::INFINITY;
    for (_, t) in world.query::<(&RubbleBlock, &Transform)>().iter(world) {
        rubble = rubble.min(t.translation.distance(p));
    }
    let mut compound = (f32::INFINITY, 0u32);
    for (b, t, c) in world
        .query::<(&CompoundBlock, &Transform, &ChildOf)>()
        .iter(world)
    {
        if let Some(rt) = roots.get(&c.parent()) {
            let d = rt.mul_transform(*t).translation.distance(p);
            if d < compound.0 {
                compound = (d, b.index);
            }
        }
    }
    let mut path = Vec::new();
    for i in 0..64 {
        app.update();
        if i % 16 == 15 {
            let t = app.world().get::<Transform>(e).map(|t| t.translation);
            path.push(t.map(|t| format!("({:.3},{:.3},{:.3})", t.x, t.y, t.z)));
        }
    }
    out(format!(
        "perf awake nearest {e}: rubble_child={rubble:.3} m compound_child={:.3} m (block {}) path={path:?}",
        compound.0, compound.1
    ));
}

/// Live destruction bodies of every building: active, world position, speed (m/s).
fn live_state(app: &mut App) -> BTreeMap<Entity, (bool, Vec3, f32)> {
    use oxijolt_bevy::JoltEntities;
    app.world_mut()
        .run_system_once(
            |bodies: JoltEntities,
             jolt: Res<JoltWorld>,
             q: Query<(Entity, &Transform), LiveBody>| {
                q.iter()
                    .filter_map(|(e, t)| {
                        let body = jolt.body(bodies.body_of(e)?).ok()?;
                        let v = Vec3::from_array(body.linear_velocity().into());
                        Some((e, (body.is_active(), t.translation, v.length())))
                    })
                    .collect::<BTreeMap<_, _>>()
            },
        )
        .expect("GATE BROKEN: live_state")
}

/// Sleeping -> awake transitions of live bodies per update kind during one wait, and how far a
/// woken body was from its previous sleeping pose when it fell asleep again.
#[derive(Default)]
struct Wakes {
    prev: BTreeMap<Entity, (bool, Vec3, f32)>,
    slept_at: BTreeMap<Entity, Vec3>,
    awake_since: BTreeMap<Entity, u64>,
    /// Wakes on an update that wrote `Rubble` entries and lands no earlier merge.
    merge: usize,
    /// Wakes on the update after a merge (removal of the merged bodies and the rubble rebuild land
    /// at its `Prepare`), inside / outside the merging roots' rubble bounds.
    landing_in: usize,
    landing_out: usize,
    /// Wakes on any other update.
    other: usize,
    /// Re-sleep displacement from the previous sleeping pose, m, per woken body.
    resleep: Vec<f32>,
}

impl Wakes {
    fn observe(&mut self, app: &mut App, merged: bool, landing: Option<&[(Vec3, Vec3)]>) {
        let step = steps(app);
        let now = live_state(app);
        for (&e, &(active, pos, _)) in &now {
            let before = self.prev.get(&e).map(|p| p.0);
            if active {
                self.awake_since.entry(e).or_insert(step);
            } else {
                self.awake_since.remove(&e);
            }
            if active && before == Some(false) {
                match landing {
                    Some(bounds) => {
                        if bounds
                            .iter()
                            .any(|(lo, hi)| pos.cmpge(*lo).all() && pos.cmple(*hi).all())
                        {
                            self.landing_in += 1;
                        } else {
                            self.landing_out += 1;
                        }
                    }
                    None if merged => self.merge += 1,
                    None => self.other += 1,
                }
            }
            if !active && before != Some(false) {
                if let Some(p0) = self.slept_at.get(&e)
                    && before == Some(true)
                {
                    self.resleep.push(pos.distance(*p0));
                }
                self.slept_at.insert(e, pos);
            }
        }
        self.slept_at.retain(|e, _| now.contains_key(e));
        self.awake_since.retain(|e, _| now.contains_key(e));
        self.prev = now;
    }

    fn report(&self, hit: usize, app: &mut App, roots: &[Entity], merge_steps: &[u64]) {
        use model_c_gates::lifetime::tied_now;
        let step = steps(app);
        let mut tied = BTreeSet::new();
        for &r in roots {
            tied.extend(tied_now(app, r));
        }
        let mut ages = Vec::new();
        let mut speeds = Vec::new();
        for (e, (active, _, v)) in &self.prev {
            if *active && !tied.contains(e) {
                ages.push(self.awake_since.get(e).map_or(0, |&s| step - s) as f32);
                speeds.push(*v);
            }
        }
        let gaps: Vec<f32> = merge_steps
            .windows(2)
            .map(|w| (w[1] - w[0]) as f32)
            .collect();
        let under = |m: f32| self.resleep.iter().filter(|&&d| d <= m).count();
        out(format!(
            "perf wakes hit {hit}: woken merge={} landing_in={} landing_out={} other={} | resleep n={} \
             <=1mm {} <=5mm {} <=20mm {} | merge_ticks={} gap {} | untied awake at end n={} awake_steps {} \
             speed_mps {}",
            self.merge,
            self.landing_in,
            self.landing_out,
            self.other,
            self.resleep.len(),
            under(1e-3),
            under(5e-3),
            under(2e-2),
            merge_steps.len(),
            stats(&gaps),
            ages.len(),
            stats(&ages),
            stats(&speeds)
        ));
    }
}
