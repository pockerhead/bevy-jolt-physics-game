//! Proving-ground gates on the shipped seed, headless, through the real `build_app`:
//! - dropped boxes come to rest on the ground collider (rest depth stated, whole motion checked)
//!   for the shipped config and a fixed corpus of tilts and drop heights (nothing between them);
//! - box mass, friction, restitution and the ground's friction from the config are the native values;
//! - a thrown box gets its native body with the throw config's values, its first step and its
//!   launch velocity, and `Clear` removes it with no orphan body;
//! - spawn/clear sequences leave no orphan Jolt bodies (plugin ownership report and body count);
//! - a pile at the box cap drops no contacts and no box sinks below the ground, with the shipped and
//!   with half the shipped contact capacity;
//! - the stand-in (a virtual character) covers the same distance whatever the number of fixed ticks
//!   per update, its native character too, and keeps its height;
//! - the stand-in stops at the city edge, its native character too.
//!
//! Run: `cargo test -p game --release --test proving_ground -- --nocapture`

mod common;

use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;
use common::{
    body_of, c_setup, character_of, clone_setup, physics_app_with, settle_one, single, steps,
};
use game::config::GameSetup;
use game::proving_ground::config::{FIXED_BODIES, MAX_DROP_HEIGHT, MAX_TILT_DEG};
use game::proving_ground::{
    GroundCollider, ProvingBox, ProvingGroundAction, StandIn, StandInIntent, ThrowRequest,
    ThrownBox, box_layout,
};
use oxijolt_bevy::oxijolt::{BodyId, GroundState};
use oxijolt_bevy::{
    CharacterStatus, JoltDiagnostics, JoltWorld, LinearVelocity, OwnershipReport, ownership_report,
};

/// Settle window of the box gate, seconds (harness bound).
const SETTLE_SECONDS: f32 = 6.0;
/// Rest-height tolerance on top of the solver's penetration slop, meters (harness bound).
const REST_MARGIN: f32 = 0.005;
/// Speed under which a box counts as at rest, m/s (harness bound).
const REST_SPEED: f32 = 0.05;
/// Largest tilt of a box face from the ground plane that counts as lying on it, degrees (harness bound).
const FACE_TOLERANCE_DEG: f32 = 2.0;
/// Edge lengths a settled box may lie outside its footprint (its spawn point when isolated, the
/// rectangle of the spawn centers in a batch), harness bound: `1 + (sqrt(3) + sqrt(2)) / 2`.
/// A tilted box lands on its lowest edge or corner and tips over it onto a face. Its center starts
/// at most `sqrt(3)/2` edges from that pivot horizontally (the circumradius) and ends at most
/// `sqrt(2)/2` past it (a bottom corner of the face it rests on). The bound allows one more roll
/// over an edge (one edge length) for the impact speed. Checked on the corpus only: off it, in the
/// band 25-31 degrees x 10.3-12 m, a box tilted about the diagonal is known to rest past it.
const REACH_EDGES: f32 = 2.573;
/// Boxes of an isolated drop, one per tilt axis of `box_layout` (X, Z, X+Z diagonal).
const ISOLATED_COUNT: u32 = 3;
/// Fixed ticks the stand-in gate moves for (harness bound; divisible by every chunk size).
const MOVE_TICKS: u32 = 48;

fn boxes(app: &mut App) -> Vec<(Entity, ProvingBox)> {
    let world = app.world_mut();
    let mut found: Vec<(Entity, ProvingBox)> = world
        .query::<(Entity, &ProvingBox)>()
        .iter(world)
        .map(|(e, b)| (e, *b))
        .collect();
    found.sort_by_key(|(e, _)| *e);
    found
}

fn report(app: &mut App) -> OwnershipReport {
    ownership_report(app.world_mut()).expect("GATE BROKEN: no JoltWorld")
}

fn physics_app(k: u32) -> App {
    physics_app_with(c_setup(), k)
}

/// Writes `actions` and runs one update: they apply in `Update`, after this update's fixed ticks.
fn act(app: &mut App, actions: &[ProvingGroundAction]) {
    for action in actions {
        app.world_mut().write_message(*action);
    }
    app.update();
}

/// Center of a batch of `count` boxes next to the stand-in, far enough that no box touches it.
fn beside_stand_in(setup: &GameSetup, count: u32) -> Vec2 {
    let pg = &setup.proving_ground;
    let side = (count as f32).sqrt().ceil();
    let half_grid = (side - 1.0) / 2.0 * pg.boxes.spacing;
    let start = Vec2::new(pg.stand_in.start.0, pg.stand_in.start.1);
    start
        + Vec2::new(
            half_grid + pg.boxes.spacing + pg.stand_in.radius + pg.boxes.size,
            0.0,
        )
}

/// How a settle scene drops its boxes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum DropMode {
    /// The shipped batch: `boxes.count` boxes at `boxes.spacing`.
    Batch,
    /// `ISOLATED_COUNT` boxes so far apart that they never touch (checked every tick).
    Isolated,
}

/// Worst values of one settle scene.
#[derive(Debug)]
struct SettleResult {
    scene: String,
    boxes: usize,
    /// Largest `size/2 - final y` over the boxes (penetration into the ground), meters.
    max_rest_depth: f32,
    /// Smallest box-center height over the whole window (every tick), meters.
    min_center_y: f32,
    /// Largest horizontal distance of a final box center from its spawn, per tilt axis of
    /// `box_layout` (box index % 3: X, Z, diagonal), meters.
    max_drift: [f32; 3],
    /// Largest distance of a final box center outside its footprint, meters.
    max_outside: f32,
    max_speed: f32,
}

fn settle_scene(scene: &str, mut setup: GameSetup, drop: DropMode) -> SettleResult {
    // One fixed tick per update: the box poses are sampled after every tick of the window.
    let k = 1;
    let size = setup.proving_ground.boxes.size;
    let reach = REACH_EDGES * size;
    // Two cubes can touch only with centers closer than `size * sqrt(3)` (their circumspheres).
    let contact = size * 3f32.sqrt();
    let n = match drop {
        DropMode::Batch => setup.proving_ground.boxes.count,
        DropMode::Isolated => {
            // Twice the spacing at which two boxes within reach of their spawns could touch.
            setup.proving_ground.boxes.spacing = 2.0 * (2.0 * reach + contact);
            ISOLATED_COUNT
        }
    };
    let cfg = setup.proving_ground.clone();
    let slop = setup.physics.penetration_slop;
    let g = -setup.physics.gravity.1;
    let center = beside_stand_in(&setup, n);
    let layout = box_layout(&cfg.boxes, center, n);
    let start = Vec2::new(cfg.stand_in.start.0, cfg.stand_in.start.1);
    let clearance = cfg.stand_in.radius + cfg.boxes.size * 3f32.sqrt() / 2.0;
    for t in &layout {
        assert!(
            t.translation.xz().distance(start) > clearance,
            "GATE BROKEN: {scene}: box at {} touches the stand-in",
            t.translation
        );
    }

    let mut app = physics_app_with(setup, k);
    act(
        &mut app,
        &[ProvingGroundAction::Spawn {
            center,
            count: Some(n),
        }],
    );
    let ids = boxes(&mut app);
    assert_eq!(
        ids.len(),
        n as usize,
        "GATE BROKEN: {scene}: boxes not spawned"
    );

    let dt = app
        .world()
        .resource::<Time<Fixed>>()
        .timestep()
        .as_secs_f32();
    let updates = (SETTLE_SECONDS / (k as f32 * dt)).ceil() as u32;
    let mut min_y = vec![f32::INFINITY; ids.len()];
    let mut min_gap = f32::INFINITY;
    for _ in 0..updates {
        settle_one(&mut app, k);
        let centers: Vec<Vec3> = ids
            .iter()
            .map(|(entity, _)| {
                app.world()
                    .get::<Transform>(*entity)
                    .unwrap_or_else(|| panic!("{scene}: box {entity} vanished"))
                    .translation
            })
            .collect();
        for (slot, c) in centers.iter().enumerate() {
            min_y[slot] = min_y[slot].min(c.y);
            if drop == DropMode::Isolated {
                for other in &centers[slot + 1..] {
                    min_gap = min_gap.min(c.distance(*other));
                }
            }
        }
    }
    assert!(
        min_gap > contact,
        "GATE BROKEN: {scene}: isolated boxes came {min_gap} m close (contact {contact})"
    );

    let half = cfg.boxes.size / 2.0;
    // A cube's center stays at least `size/2` (its inradius) above the plane it rests on or above,
    // in any orientation, less the penetration of its lowest point. In motion that penetration is
    // bounded by one tick of travel at impact speed (discrete steps): the lowest point falls at most
    // `height`, so it hits at <= sqrt(2 g height) and gains g dt in the tick, plus the solver slop.
    // Shipped values: D = (12.53 + 0.15) / 64 + 0.02 = 0.218 m; from `MAX_DROP_HEIGHT` 0.262 m,
    // measured worst 0.163 m (tilt 0 from 9 m, min center y 0.337 m, against D = 0.230 m there).
    let in_motion_depth = ((2.0 * g * cfg.boxes.height).sqrt() + g * dt) * dt + slop;
    let cos_face = FACE_TOLERANCE_DEG.to_radians().cos();
    // The footprint of a batch is the rectangle of its spawn centers: inner boxes may trade places.
    let (lo, hi) = layout.iter().fold(
        (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
        |(lo, hi), t| (lo.min(t.translation.xz()), hi.max(t.translation.xz())),
    );
    let mut result = SettleResult {
        scene: scene.to_string(),
        boxes: ids.len(),
        max_rest_depth: f32::NEG_INFINITY,
        min_center_y: f32::INFINITY,
        max_drift: [0.0; 3],
        max_outside: 0.0,
        max_speed: 0.0,
    };
    for (slot, (entity, b)) in ids.iter().enumerate() {
        let world = app.world();
        let t = world.get::<Transform>(*entity).expect("box transform");
        let v = world
            .get::<LinearVelocity>(*entity)
            .expect("box velocity")
            .0;
        let spawn = layout[b.index as usize].translation;
        let what = format!("{scene}: box {} (spawned at {spawn})", b.index);
        assert!(
            min_y[slot] >= half - in_motion_depth,
            "{what}: sank into the ground in motion, min y {} < size/2 - {in_motion_depth}",
            min_y[slot]
        );
        let depth = half - t.translation.y;
        assert!(
            depth.abs() <= slop + REST_MARGIN,
            "{what}: final y {} is not resting on the ground (depth {depth}, tolerance {})",
            t.translation.y,
            slop + REST_MARGIN
        );
        let drift = t.translation.xz().distance(spawn.xz());
        // Drift within one edge length is a law only for an untilted isolated box. A tilted box
        // tips over its landing edge or corner and how far it rolls on is dynamics: alone, tilted
        // about the diagonal, it drifts 1.48 m at 22 degrees from 7.5 m.
        if drop == DropMode::Isolated && cfg.boxes.tilt_deg == 0.0 {
            assert!(drift <= size, "{what}: drifted {drift} m untilted");
        }
        let outside = match drop {
            DropMode::Batch => t
                .translation
                .xz()
                .distance(t.translation.xz().clamp(lo, hi)),
            DropMode::Isolated => drift,
        };
        assert!(
            outside <= reach,
            "{what}: rests {outside} m outside its footprint (bound {reach})"
        );
        assert!(v.length() < REST_SPEED, "{what}: still moving at {v}");
        let up = [Vec3::X, Vec3::Y, Vec3::Z]
            .map(|axis| (t.rotation * axis).y.abs())
            .into_iter()
            .fold(0.0, f32::max);
        assert!(
            up >= cos_face,
            "{what}: not lying on a face (max |axis.y| {up})"
        );
        result.max_rest_depth = result.max_rest_depth.max(depth);
        result.min_center_y = result.min_center_y.min(min_y[slot]);
        let axis = (b.index % 3) as usize;
        result.max_drift[axis] = result.max_drift[axis].max(drift);
        result.max_outside = result.max_outside.max(outside);
        result.max_speed = result.max_speed.max(v.length());
    }
    result
}

/// Fractions of `MAX_TILT_DEG` the settle corpus samples, `0..=1` in eighths: tilted drift is not
/// monotone in tilt, so the grid is finer here (5 degrees at 40).
const CORPUS_TILT_STEPS: [f32; 9] = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0];
/// Fractions of `MAX_DROP_HEIGHT` the settle corpus samples, `0..=1` in quarters.
const CORPUS_HEIGHT_STEPS: [f32; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

/// The settle corpus: the shipped scene, then a fixed 9 x 5 grid of
/// `[0, MAX_TILT_DEG] x [0, MAX_DROP_HEIGHT]`, corners included. Only these scenes are proved.
fn settle_corpus(drop: DropMode) -> Vec<SettleResult> {
    let shipped = c_setup();
    let mut results = vec![settle_scene("shipped", clone_setup(&shipped), drop)];
    for tilt in CORPUS_TILT_STEPS.map(|f| f * MAX_TILT_DEG) {
        for height in CORPUS_HEIGHT_STEPS.map(|f| f * MAX_DROP_HEIGHT) {
            let mut setup = clone_setup(&shipped);
            setup.proving_ground.boxes.tilt_deg = tilt;
            setup.proving_ground.boxes.height = height;
            let scene = format!("tilt {tilt} height {height}");
            results.push(settle_scene(&scene, setup, drop));
        }
    }
    assert_eq!(
        results.len(),
        1 + CORPUS_TILT_STEPS.len() * CORPUS_HEIGHT_STEPS.len(),
        "GATE BROKEN: corpus size"
    );
    let corner = format!("tilt {MAX_TILT_DEG} height {MAX_DROP_HEIGHT}");
    assert!(
        results.iter().any(|r| r.scene == corner),
        "GATE BROKEN: corpus lacks the corner scene `{corner}`"
    );
    for r in &results {
        println!(
            "SETTLE scene={} boxes={} max_rest_depth_m={:.4} min_center_y_m={:.4} max_drift_xzd_m={:.4?} max_outside_m={:.4} max_speed={:.4}",
            r.scene,
            r.boxes,
            r.max_rest_depth,
            r.min_center_y,
            r.max_drift,
            r.max_outside,
            r.max_speed
        );
    }
    results
}

/// The shipped batch on the corpus: every box rests on a face at the stated depth,
/// never sank while moving, and lies within reach of the layout footprint.
#[test]
fn boxes_settle_on_the_ground() {
    let results = settle_corpus(DropMode::Batch);
    let n = c_setup().proving_ground.boxes.count as usize;
    assert!(
        results.iter().all(|r| r.boxes == n),
        "GATE BROKEN: batch size"
    );
}

/// Isolated boxes on all three tilt axes on the corpus: the settle laws, each box
/// within reach of its spawn, and an untilted box within one edge length of it.
#[test]
fn isolated_boxes_settle_near_their_spawn() {
    let results = settle_corpus(DropMode::Isolated);
    assert!(
        results.iter().all(|r| r.boxes == ISOLATED_COUNT as usize),
        "GATE BROKEN: batch size"
    );
}

/// Box mass, friction and restitution and the ground's friction reach the native bodies from the
/// config, read back through the read-only `JoltWorld`. The shipped values equal oxijolt's defaults
/// (1000 kg for a 1 m cube at 1000 kg/m³, friction 0.2, restitution 0), so the edited scene, whose
/// values differ from them, is what shows a component that is not applied.
#[test]
fn box_and_ground_properties_reach_the_native_bodies() {
    let shipped = c_setup();
    let mut edited = clone_setup(&shipped);
    edited.proving_ground.ground_friction = 0.9;
    edited.proving_ground.boxes.mass = 250.0;
    edited.proving_ground.boxes.friction = 0.7;
    edited.proving_ground.boxes.restitution = 0.3;
    for (scene, setup) in [("shipped", shipped), ("edited", edited)] {
        let pg = setup.proving_ground.clone();
        let center = beside_stand_in(&setup, ISOLATED_COUNT);
        let k = 1;
        let mut app = physics_app_with(setup, k);
        act(
            &mut app,
            &[ProvingGroundAction::Spawn {
                center,
                count: Some(ISOLATED_COUNT),
            }],
        );
        settle_one(&mut app, k);
        let ground = single::<With<GroundCollider>>(&mut app, "ground collider");
        let ground_id = body_of(&mut app, ground).expect("GATE BROKEN: ground body");
        let box_ids: Vec<BodyId> = boxes(&mut app)
            .into_iter()
            .map(|(e, _)| body_of(&mut app, e).expect("GATE BROKEN: box body"))
            .collect();
        assert_eq!(
            box_ids.len(),
            ISOLATED_COUNT as usize,
            "GATE BROKEN: box count"
        );
        let world = app.world().resource::<JoltWorld>();
        let ground_body = world.body(ground_id).expect("ground body");
        assert_eq!(
            ground_body.friction(),
            pg.ground_friction,
            "{scene}: ground friction"
        );
        for id in box_ids {
            let body = world.body(id).expect("box body");
            let mass = body.mass().expect("a dynamic box has a mass");
            // Jolt stores the inverse mass: `1 / (1 / m)` may round by an ulp.
            assert!(
                (mass - pg.boxes.mass).abs() <= pg.boxes.mass * 1e-6,
                "{scene}: box mass {mass} kg, config {} kg",
                pg.boxes.mass
            );
            assert_eq!(body.friction(), pg.boxes.friction, "{scene}: box friction");
            assert_eq!(
                body.restitution(),
                pg.boxes.restitution,
                "{scene}: box restitution"
            );
        }
    }
}

#[test]
fn a_thrown_box_reaches_the_native_world() {
    let setup = c_setup();
    let t = setup.proving_ground.throw.clone();
    let friction = setup.structure.materials.get(t.material).friction;
    let k = 1;
    let mut app = physics_app_with(setup, k);
    let direction = Vec3::new(1.0, 0.0, 0.0);
    app.world_mut().write_message(ThrowRequest {
        origin: Vec3::new(0.0, 40.0, 60.0),
        direction,
    });
    app.update(); // applied in Update, after this update's tick
    let spawned_at = steps(&app);
    settle_one(&mut app, k);
    let thrown = single::<With<ThrownBox>>(&mut app, "thrown box");
    let stamp = app.world().get::<ThrownBox>(thrown).unwrap().first_step;
    assert_eq!(stamp, Some(spawned_at + 1), "first step of the body");
    let id = body_of(&mut app, thrown).expect("thrown box body");
    let world = app.world().resource::<JoltWorld>();
    let body = world.body(id).expect("thrown box body");
    let mass = body.mass().expect("a dynamic box has a mass");
    assert!((mass - t.mass).abs() <= t.mass * 1e-6, "mass {mass}");
    assert_eq!(body.friction(), friction, "friction of throw.material");
    assert_eq!(body.restitution(), t.restitution, "restitution");
    let v = app.world().get::<LinearVelocity>(thrown).unwrap().0;
    // One tick of gravity and damping on the launch velocity.
    assert!((v.x - t.speed).abs() < 0.05 * t.speed, "velocity {v}");
    assert!(v.y < 0.0 && v.y > -1.0, "velocity {v}");
    act(&mut app, &[ProvingGroundAction::Clear]);
    settle_one(&mut app, k);
    let world = app.world_mut();
    assert_eq!(world.query::<&ThrownBox>().iter(world).count(), 0);
    let r = report(&mut app);
    assert!(r.is_consistent() && r.is_settled(), "{r:?}");
    let world = app.world().resource::<JoltWorld>();
    assert!(world.body(id).is_err(), "the native body is removed");
}

/// Presses of B in the owner's run of 2026-11-02 (91 batches, 5824 boxes; contacts dropped at about
/// 3500 boxes), harness input.
const OWNER_PRESSES: u32 = 91;
/// Seconds the pile gets to come to rest after the last press (harness bound).
const PILE_REST_SECONDS: f32 = 40.0;

/// The owner's 91 presses of B, all on one spot, one per landing time of a batch: the worst pile
/// the cap allows (`max_boxes`, 32 batches shipped), then every later press refused. Over the whole
/// motion no step may drop contacts (the plugin's step reports, all three buffers), no box center
/// may come below `size/2` less the in-motion depth bound of the settle gate, and the pile must
/// come to rest. Without the cap the 91 batches need about 17000 contact constraints and drop
/// contacts; with 5120 the capped pile does too.
#[test]
fn pile_at_the_box_cap_keeps_its_contacts() {
    check_pile_at_the_box_cap(c_setup());
}

/// The same pile with half the shipped `max_contact_constraints`: physics.ron sizes the capacity at
/// twice the measured need of the pile at `max_boxes`, and this keeps that margin a law. Lowering
/// the capacity below twice the need, or raising `max_boxes` past what half the capacity carries,
/// turns it red. About 11 s in release, like the gate above.
#[test]
fn pile_at_the_box_cap_fits_half_the_contact_capacity() {
    let mut setup = c_setup();
    setup.physics.max_contact_constraints /= 2;
    check_pile_at_the_box_cap(setup);
}

fn check_pile_at_the_box_cap(setup: GameSetup) {
    let pg = setup.proving_ground.clone();
    let count = pg.boxes.count;
    let batches_at_cap = pg.max_boxes / count;
    assert!(
        OWNER_PRESSES > batches_at_cap,
        "GATE BROKEN: {OWNER_PRESSES} presses do not reach the cap of {batches_at_cap} batches"
    );
    let g = -setup.physics.gravity.1;
    let slop = setup.physics.penetration_slop;
    let center = beside_stand_in(&setup, count);
    let k = 1;
    let mut app = physics_app_with(setup, k);
    let dt = app
        .world()
        .resource::<Time<Fixed>>()
        .timestep()
        .as_secs_f32();
    let half = pg.boxes.size / 2.0;
    // Same bound as `settle_scene`: one tick of travel at the impact speed of a drop from `height`.
    let in_motion_depth = ((2.0 * g * pg.boxes.height).sqrt() + g * dt) * dt + slop;
    // The previous batch has landed before the next one spawns over it.
    let interval = ((2.0 * pg.boxes.height / g).sqrt() / dt).ceil() as u32;

    let mut min_y = f32::INFINITY;
    let mut fastest = f32::INFINITY;
    let tick = |app: &mut App, min_y: &mut f32| -> f32 {
        settle_one(app, k);
        let world = app.world_mut();
        let mut fastest = 0.0f32;
        for (t, v) in world
            .query_filtered::<(&Transform, &LinearVelocity), With<ProvingBox>>()
            .iter(world)
        {
            *min_y = min_y.min(t.translation.y);
            fastest = fastest.max(v.0.length());
        }
        fastest
    };
    let mut live_after = Vec::new();
    for _ in 0..OWNER_PRESSES {
        app.world_mut().write_message(ProvingGroundAction::Spawn {
            center,
            count: None,
        });
        for _ in 0..interval {
            fastest = tick(&mut app, &mut min_y);
        }
        live_after.push(boxes(&mut app).len());
    }
    let mut rest_ticks = 0u32;
    while fastest >= REST_SPEED && rest_ticks < (PILE_REST_SECONDS / dt) as u32 {
        fastest = tick(&mut app, &mut min_y);
        rest_ticks += 1;
    }

    let diagnostics = app.world().resource::<JoltDiagnostics>();
    let last = diagnostics.last_step_report();
    let incomplete = diagnostics.incomplete_steps();
    let ys: Vec<f32> = boxes(&mut app)
        .into_iter()
        .map(|(e, _)| app.world().get::<Transform>(e).expect("box").translation.y)
        .collect();
    let top = ys.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    println!(
        "PILE boxes={} incomplete_steps={incomplete} min_center_y_m={min_y:.4} top_center_y_m={top:.3} \
         rest_after_last_press_s={:.2} final_max_speed={fastest:.4}",
        ys.len(),
        rest_ticks as f32 * dt
    );
    assert!(last.is_some(), "GATE BROKEN: no step report");
    assert_eq!(
        incomplete, 0,
        "{incomplete} steps dropped contacts (last report {last:?})"
    );
    assert!(
        min_y >= half - in_motion_depth,
        "a box came below the ground: min center y {min_y} < size/2 - {in_motion_depth}"
    );
    assert!(
        fastest < REST_SPEED,
        "the pile did not rest within {PILE_REST_SECONDS} s: {fastest} m/s"
    );
    let expected: Vec<usize> = (1..=OWNER_PRESSES)
        .map(|press| (press.min(batches_at_cap) * count) as usize)
        .collect();
    assert_eq!(live_after, expected, "live boxes after each press");
}

/// Native body count, settled ownership and the entity-to-body map against the ledger of live
/// boxes, one update after the actions.
fn check_after_settle(app: &mut App, live_boxes: usize, step: &str) {
    let jolt_bodies = app.world().resource::<JoltWorld>().body_count() as usize;
    assert_eq!(
        jolt_bodies,
        FIXED_BODIES as usize + live_boxes,
        "{step}: native bodies = ground + hero inner body + live boxes"
    );
    let r = report(app);
    assert!(r.is_settled(), "{step}: ownership not settled: {r:?}");
    let current = boxes(app);
    assert_eq!(current.len(), live_boxes, "{step}: ProvingBox entities");
    for (entity, b) in current {
        assert!(
            body_of(app, entity).is_some(),
            "{step}: box {} ({entity}) has no native body",
            b.index
        );
    }
}

#[test]
fn no_orphan_bodies_across_spawn_clear_cycles() {
    let k = 2;
    let mut app = physics_app(k);
    let spawn = |x: f32, count: u32| ProvingGroundAction::Spawn {
        center: Vec2::new(x, 40.0),
        count: Some(count),
    };
    let clear = ProvingGroundAction::Clear;
    // (actions of one update, live boxes afterwards); the counts are the law, written by hand.
    let mut sequence: Vec<(&str, Vec<ProvingGroundAction>, usize)> = vec![
        ("spawn 64", vec![spawn(40.0, 64)], 64),
        ("clear", vec![clear], 0),
        (
            "spawn 10 + spawn 5",
            vec![spawn(40.0, 10), spawn(70.0, 5)],
            15,
        ),
        ("clear + spawn 7", vec![clear, spawn(40.0, 7)], 7),
        ("spawn 3 + clear", vec![spawn(70.0, 3), clear], 0),
    ];
    for _ in 0..3 {
        sequence.push(("cycle spawn", vec![spawn(40.0, 20)], 20));
        sequence.push(("cycle clear", vec![clear], 0));
    }

    let mut lag_checked_spawn = false;
    let mut lag_checked_despawn = false;
    for (step, actions, live) in sequence {
        let before: Vec<Entity> = boxes(&mut app).into_iter().map(|(e, _)| e).collect();
        act(&mut app, &actions);
        let after: Vec<Entity> = boxes(&mut app).into_iter().map(|(e, _)| e).collect();
        let despawned: Vec<Entity> = before
            .iter()
            .copied()
            .filter(|e| !after.contains(e))
            .collect();
        let spawned: Vec<Entity> = after
            .iter()
            .copied()
            .filter(|e| !before.contains(e))
            .collect();
        // The plugin's one-update lag: despawned boxes stop mapping at once and wait for the next
        // `Prepare`; new boxes have no body yet.
        if !despawned.is_empty() && !lag_checked_despawn {
            lag_checked_despawn = true;
            for &e in &despawned {
                assert_eq!(
                    body_of(&mut app, e),
                    None,
                    "{step}: despawned {e} still maps"
                );
            }
            let r = report(&mut app);
            assert!(r.is_consistent(), "{step}: {r:?}");
            assert_eq!(
                r.pending_bodies.len(),
                despawned.len(),
                "{step}: pending removals"
            );
        }
        if !spawned.is_empty() && !lag_checked_spawn {
            lag_checked_spawn = true;
            for &e in &spawned {
                assert_eq!(
                    body_of(&mut app, e),
                    None,
                    "{step}: {e} mapped before Prepare"
                );
            }
        }
        settle_one(&mut app, k);
        check_after_settle(&mut app, live, step);
    }
    assert!(
        lag_checked_spawn && lag_checked_despawn,
        "GATE BROKEN: the lag checks did not run"
    );

    // Spawn in one update and clear in the next with no fixed tick between them (a fast windowed
    // frame often runs none): the boxes never reach `Prepare`, so no native body may appear.
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(0));
    let before = steps(&app);
    act(&mut app, &[spawn(40.0, 12)]);
    assert_eq!(
        boxes(&mut app).len(),
        12,
        "zero-tick spawn: ProvingBox entities"
    );
    act(&mut app, &[clear]);
    assert_eq!(steps(&app), before, "GATE BROKEN: a fixed tick ran");
    assert!(boxes(&mut app).is_empty(), "zero-tick clear: boxes left");
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(k));
    settle_one(&mut app, k);
    check_after_settle(&mut app, 0, "zero-tick spawn + clear");
}

/// Height spread of the walking character on flat ground, meters: `max(1e-4, the probe's spread)`
/// (`resting_pose_probe`: 4.8e-7 over 64 walking ticks; harness bound).
const HEIGHT_TOLERANCE: f32 = 1e-4;

/// The stand-in's native character position.
fn character_position(app: &mut App, stand_in: Entity) -> Vec3 {
    let id = character_of(app, stand_in).expect("GATE BROKEN: stand-in character");
    let p = app
        .world()
        .resource::<JoltWorld>()
        .character(id)
        .expect("stand-in character")
        .position();
    Vec3::new(p.x, p.y, p.z)
}

/// Updates until the stand-in has been `OnGround` at the end of updates covering 8 fixed ticks in a
/// row (harness bound: 64 updates).
fn stand_on_ground(app: &mut App, stand_in: Entity, k: u32) {
    let mut ticks = 0;
    for _ in 0..64 {
        app.update();
        let state = app
            .world()
            .get::<CharacterStatus>(stand_in)
            .expect("status")
            .ground_state();
        ticks = if state == GroundState::OnGround {
            ticks + k
        } else {
            0
        };
        if ticks >= 8 {
            return;
        }
    }
    panic!("GATE BROKEN: the stand-in never stood on the ground");
}

#[test]
fn stand_in_distance_is_independent_of_frame_chunking() {
    let intent = StandInIntent {
        axis: Vec2::new(0.3, 1.0),
        yaw: 0.6,
        ..Default::default()
    };
    // Independent of the game's basis helper: yaw 0 looks along -Z, right is +X.
    let (sin, cos) = intent.yaw.sin_cos();
    let forward = Vec3::new(-sin, 0.0, -cos);
    let right = Vec3::new(cos, 0.0, -sin);
    let dir = (forward * intent.axis.y + right * intent.axis.x).normalize();
    for k in [1u32, 4, 6] {
        let mut app = physics_app(k);
        let stand_in = single::<With<StandIn>>(&mut app, "stand-in");
        stand_on_ground(&mut app, stand_in, k);
        let speed = app
            .world()
            .resource::<game::proving_ground::ProvingGroundConfig>()
            .stand_in
            .speed;
        let dt = app
            .world()
            .resource::<Time<Fixed>>()
            .timestep()
            .as_secs_f32();
        let start = app
            .world()
            .get::<Transform>(stand_in)
            .expect("pose")
            .translation;
        let steps_before = steps(&app);

        app.insert_resource(intent);
        for _ in 0..MOVE_TICKS / k {
            app.update();
        }
        app.insert_resource(StandInIntent::default());

        assert_eq!(
            steps(&app),
            steps_before + u64::from(MOVE_TICKS),
            "k={k}: fixed ticks"
        );
        let expected = start + dir * speed * MOVE_TICKS as f32 * dt;
        let pose = app
            .world()
            .get::<Transform>(stand_in)
            .expect("pose")
            .translation;
        let native = character_position(&mut app, stand_in);
        assert!(
            pose.distance(expected) < 1e-3,
            "k={k}: Transform at {pose}, expected {expected}"
        );
        assert!(
            native.distance(expected) < 1e-3,
            "k={k}: native character at {native}, expected {expected}"
        );
        assert!(
            (pose.y - start.y).abs() < HEIGHT_TOLERANCE,
            "k={k}: height changed: {} vs {}",
            pose.y,
            start.y
        );
    }
}

#[test]
fn stand_in_is_clamped_at_the_city_edge() {
    // yaw 0: right is +X, forward is -Z. Each case starts 1 m inside the edge it drives into, so
    // removing the clamp on either side of either axis turns its case red.
    let cases = [
        ("+X", Vec2::X, Vec3::X),
        ("-X", Vec2::NEG_X, Vec3::NEG_X),
        ("-Z", Vec2::Y, Vec3::NEG_Z),
        ("+Z", Vec2::NEG_Y, Vec3::Z),
    ];
    let k = 4;
    for (edge, axis, outward) in cases {
        let mut setup = clone_setup(&c_setup());
        let half = setup.city.ground_size() / 2.0;
        let start = outward * (half - 1.0);
        setup.proving_ground.stand_in.start = (start.x, start.z);
        let speed = setup.proving_ground.stand_in.speed;
        let mut app = physics_app_with(setup, k);
        let stand_in = single::<With<StandIn>>(&mut app, "stand-in");
        let dt = app
            .world()
            .resource::<Time<Fixed>>()
            .timestep()
            .as_secs_f32();
        let updates = MOVE_TICKS / k;
        // Without the clamp the stand-in would end well past the edge.
        assert!(
            speed * (updates * k) as f32 * dt > 2.0,
            "GATE BROKEN: the move does not reach past the edge"
        );

        app.insert_resource(StandInIntent {
            axis,
            yaw: 0.0,
            ..Default::default()
        });
        for _ in 0..updates {
            app.update();
        }
        app.insert_resource(StandInIntent::default());

        // The character's pose is written in the tick: no catch-up update.
        let pose = app
            .world()
            .get::<Transform>(stand_in)
            .expect("pose")
            .translation;
        let native = character_position(&mut app, stand_in);
        let expected = outward * half;
        for (what, at) in [("Transform", pose), ("native character", native)] {
            let ground = Vec2::new(at.x, at.z);
            assert!(
                ground.distance(Vec2::new(expected.x, expected.z)) < 1e-3,
                "{edge}: {what} at {at}, expected on the city edge {expected}"
            );
        }
    }
}
