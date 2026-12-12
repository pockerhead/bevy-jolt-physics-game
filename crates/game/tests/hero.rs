//! Hero gates, headless, through the real `build_app` with model D (`open_d`):
//! - `layer_census_of_a_collapse`: every native body of a collapse sits on its object layer of
//!   `game::layers` for the whole motion: building compounds and fragment destinations on
//!   `BUILDING`, rubble roots and the ground on `STATIC`, islands on `MOVING`, fragment pieces on
//!   `DEBRIS`, the hero character's inner body on `HERO`. Picked on the shipped tuning (`stress.ron`,
//!   `destruction.ron`) with a t5x1x1 tower undermined on both level-0 column rows.
//! - `resting_pose_probe` (ignored, a measurement): the hero's resting height and its spread, its
//!   ground state on a 30 degree ramp and its stop distance at a wall.
//!
//! The hero character gates (`hero_gates`, each with its tuning and sabotages in its doc):
//! - `hero_stands_on_a_heap_and_walks_up_its_slope`: walks up a 30 degree heap to its top, does
//!   not climb a 60 degree one, stands on the rubble of a real collapse;
//! - `hero_is_blocked_by_a_rubble_wall`: stops at a static wall, never passes it;
//! - `hero_pushes_a_debris_stack`: pushes a concrete stack and the pieces of a collapse with the
//!   shipped strength; without its inner body and with strength 0 it pushes nothing;
//! - `hero_ploughs_through_a_building_compound`: passes through a tower's ground floor hitting its
//!   blocks (`DirectHit`), unhindered with a light plough, through it with the shipped one;
//! - `hero_ploughs_along_a_city_facade`: with the city on, walks along a facade column line, keeps
//!   its line and ploughs every column it passes (its own debris does not stop it);
//! - `own_debris_leaves_the_filter_after_its_window`: the character passes through exactly the
//!   parts of its own blows, in key order, until their window ends or they despawn;
//! - `hero_jumps_flies_and_lands`: jump, double jump into flight, hover, fly, land;
//! - `hero_path_is_deterministic`: bit-identical path for 1 and 3 Jolt workers and 1, 4, 6 ticks
//!   per update;
//! - `strength_ladder_probe` (ignored, a measurement): the push and the kick for a ladder of
//!   `max_strength` values;
//! - `plough_city_probe` (ignored, a measurement): the plough walking through a city building
//!   with the city compounds on: blows per 16 ticks, the overlaps it sees, bonds broken.
//!
//! Run: `cargo test -p game --release --test hero -- --nocapture`

mod common;
mod hero_gates;

use bevy::prelude::*;
use common::model_c::{failures, spawn_tower, tower};
use common::model_d::{d_setup, open_d, undermine, wait_precompute};
use game::destruction::islands::IslandRoot;
use game::destruction::stress::{FragmentBody, FragmentDestination};
use game::destruction::{DestructibleStructure, DestructionSystems, RubbleRoot, WakeDestination};
use game::layers::{BUILDING, DEBRIS, HERO, MOVING, STATIC};
use game::proving_ground::{GroundCollider, StandIn, StandInIntent};
use oxijolt_bevy::oxijolt::{GroundState, ObjectLayer};
use oxijolt_bevy::{
    CharacterStatus, Collider, JoltEntities, JoltWorld, PhysicsStep, PhysicsSystems, RigidBody,
};
use std::sync::Arc;

/// Standalone towers of the hero gates stand here, away from the hero's start at the origin.
const TOWER_SITE: Vec2 = Vec2::new(40.0, -20.0);

/// Fixed ticks the census watches a collapse (harness bound: the t5x1x1 rubble has formed by then).
const CENSUS_TICKS: u64 = 1280;

/// What the census saw: bodies on a wrong layer (first few), and its witnesses.
#[derive(Resource, Default)]
struct LayerCensus {
    wrong: Vec<String>,
    wrong_count: usize,
    ticks: u64,
    fragment_destinations: usize,
    rubble_roots: usize,
    hero_inner_bodies: usize,
    checked: usize,
}

type Markers = (
    Has<DestructibleStructure>,
    Has<FragmentDestination>,
    Has<WakeDestination>,
    Has<RubbleRoot>,
    Has<GroundCollider>,
    Has<IslandRoot>,
    Has<FragmentBody>,
);

/// The layer each marker's body must have; `None` for an entity without a census marker.
fn expected(m: (bool, bool, bool, bool, bool, bool, bool)) -> Option<(&'static str, ObjectLayer)> {
    let (structure, fragment_dest, wake_dest, rubble, ground, island, piece) = m;
    [
        (structure, "DestructibleStructure", BUILDING),
        (fragment_dest, "FragmentDestination", BUILDING),
        (wake_dest, "WakeDestination", BUILDING),
        (rubble, "RubbleRoot", STATIC),
        (ground, "GroundCollider", STATIC),
        (island, "IslandRoot", MOVING),
        (piece, "FragmentBody", DEBRIS),
    ]
    .into_iter()
    .find(|(has, _, _)| *has)
    .map(|(_, name, layer)| (name, layer))
}

/// `FixedPostUpdate`, after the break pass and before `Advance` (which despawns a fragment
/// destination at its commit, `stress/ops.rs` `commit_fragments`): reads the native layer of every
/// census entity that has a body, and of the hero character's inner body (which `JoltEntities`
/// does not list).
fn census(
    markers: Query<(Entity, Markers)>,
    heroes: Query<(Entity, &CharacterStatus), With<StandIn>>,
    bodies: JoltEntities,
    jolt: Res<JoltWorld>,
    mut out: ResMut<LayerCensus>,
) {
    out.ticks += 1;
    for (hero, status) in &heroes {
        let inner = status
            .character()
            .and_then(|id| jolt.character(id).ok())
            .and_then(|c| c.inner_body());
        let Some(body) = inner.and_then(|id| jolt.body(id).ok()) else {
            continue;
        };
        out.checked += 1;
        out.hero_inner_bodies += 1;
        let got = body.object_layer();
        if got != HERO {
            out.wrong_count += 1;
            if out.wrong.len() < 8 {
                let tick = out.ticks;
                out.wrong.push(format!(
                    "tick {tick}: hero inner body of {hero:?} on {got:?}, want {HERO:?}"
                ));
            }
        }
    }
    for (entity, m) in &markers {
        let Some((name, want)) = expected(m) else {
            continue;
        };
        let Some(id) = bodies.body_of(entity) else {
            continue;
        };
        let Ok(body) = jolt.body(id) else {
            continue;
        };
        out.checked += 1;
        if m.1 {
            out.fragment_destinations += 1;
        }
        if m.3 {
            out.rubble_roots += 1;
        }
        let got = body.object_layer();
        if got != want {
            out.wrong_count += 1;
            if out.wrong.len() < 8 {
                let tick = out.ticks;
                out.wrong.push(format!(
                    "tick {tick}: {name} {entity:?} on {got:?}, want {want:?}"
                ));
            }
        }
    }
}

/// A t5x1x1 tower undermined on both level-0 column rows, watched for `CENSUS_TICKS` ticks: every
/// body of a census marker and the hero's inner body are on their layers on every tick. Witnesses
/// (else "GATE broken"): a tick saw a `FragmentDestination` body, every tick saw the hero's inner
/// body, and the end has a `RubbleRoot` body. Sabotages: the fragment destination spawned without
/// its `BUILDING` layer (red: `FragmentDestination` on `STATIC`); the inner body on `MOVING` (red).
#[test]
fn layer_census_of_a_collapse() {
    let setup = d_setup();
    let s = tower(&setup, 5, (1, 1), TOWER_SITE);
    let mut app = open_d(setup, 1);
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    wait_precompute(&mut app, root);
    app.init_resource::<LayerCensus>().add_systems(
        FixedPostUpdate,
        census
            .after(PhysicsSystems::Breakables)
            .before(DestructionSystems::Advance),
    );
    let rows = undermine(&mut app, &s, 1.0) + undermine(&mut app, &s, -1.0);
    assert!(rows > 0, "GATE broken: no level-0 columns");
    let start = app.world().resource::<LayerCensus>().ticks;
    while app.world().resource::<LayerCensus>().ticks < start + CENSUS_TICKS {
        app.update();
    }
    let rubble_at_end = {
        let mut bodies = Vec::new();
        let world = app.world_mut();
        for e in world
            .query_filtered::<Entity, With<RubbleRoot>>()
            .iter(world)
        {
            bodies.push(e);
        }
        bodies
            .into_iter()
            .filter(|&e| common::body_of(&mut app, e).is_some())
            .count()
    };
    let c = app.world().resource::<LayerCensus>();
    println!(
        "GATE layer_census ticks={} checked={} fragment_destination_bodies={} rubble_root_bodies={} hero_inner_bodies={} rubble_at_end={} wrong={}",
        c.ticks - start,
        c.checked,
        c.fragment_destinations,
        c.rubble_roots,
        c.hero_inner_bodies,
        rubble_at_end,
        c.wrong_count
    );
    assert!(
        c.fragment_destinations > 0,
        "GATE broken: no tick saw a FragmentDestination body"
    );
    assert!(
        rubble_at_end > 0,
        "GATE broken: no RubbleRoot body at the end"
    );
    assert!(
        c.hero_inner_bodies as u64 >= c.ticks,
        "GATE broken: the hero inner body was seen on {} of {} ticks",
        c.hero_inner_bodies,
        c.ticks
    );
    assert!(
        c.wrong.is_empty(),
        "{} bodies on a wrong layer:\n{}",
        c.wrong_count,
        c.wrong.join("\n")
    );
    let f = failures(&app);
    assert!(f.is_empty(), "plugin failures:\n{}", f.join("\n"));
}

// ---- resting pose probe -------------------------------------------------------------------------

/// One tick of the probe: the hero's `Transform`, its native position and its status.
#[derive(Clone, Debug)]
struct PoseSample {
    step: u64,
    translation: Vec3,
    native: Vec3,
    ground: GroundState,
    normal: Vec3,
    contacts: usize,
    max_hits: bool,
}

#[derive(Resource, Default)]
struct PoseRecord(Vec<PoseSample>);

/// `FixedPostUpdate`, after the plugin's passes: the hero pose the character update wrote.
fn record_pose(
    hero: Query<(&Transform, &CharacterStatus), With<StandIn>>,
    jolt: Res<JoltWorld>,
    step: Res<PhysicsStep>,
    mut out: ResMut<PoseRecord>,
) {
    let Ok((transform, status)) = hero.single() else {
        return;
    };
    let native = status
        .character()
        .and_then(|id| jolt.character(id).ok())
        .map_or(Vec3::NAN, |c| {
            let p = c.position();
            Vec3::new(p.x, p.y, p.z)
        });
    out.0.push(PoseSample {
        step: step.get(),
        translation: transform.translation,
        native,
        ground: status.ground_state(),
        normal: status.ground_normal(),
        contacts: status.contacts().len(),
        max_hits: status.max_hits_exceeded(),
    });
}

/// The probe App: model D, 1 tick per update, the hero standing at the origin, the recorder on.
fn probe_app() -> (App, Entity) {
    let mut app = open_d(d_setup(), 1);
    app.init_resource::<PoseRecord>().add_systems(
        FixedPostUpdate,
        record_pose.after(PhysicsSystems::Breakables),
    );
    let hero = common::single::<With<StandIn>>(&mut app, "stand-in");
    (app, hero)
}

fn spawn_static(app: &mut App, half: Vec3, transform: Transform) {
    app.world_mut().spawn((
        RigidBody::Static,
        Collider::cuboid(half).expect("cuboid"),
        transform,
    ));
}

/// Runs `ticks` fixed ticks with `intent`; returns the samples of those ticks.
fn drive(app: &mut App, intent: StandInIntent, ticks: usize) -> Vec<PoseSample> {
    app.insert_resource(intent);
    let from = app.world().resource::<PoseRecord>().0.len();
    while app.world().resource::<PoseRecord>().0.len() < from + ticks {
        app.update();
    }
    app.insert_resource(StandInIntent::default());
    app.world().resource::<PoseRecord>().0[from..from + ticks].to_vec()
}

fn print_samples(scene: &str, samples: &[PoseSample]) {
    for s in samples {
        println!(
            "PROBE {scene} step={} y={:.6} x={:.6} z={:.6} native_y={:.6} native_off={:.2e} \
             ground={:?} normal=({:.3},{:.3},{:.3}) contacts={} max_hits={}",
            s.step,
            s.translation.y,
            s.translation.x,
            s.translation.z,
            s.native.y,
            (s.native - s.translation).length(),
            s.ground,
            s.normal.x,
            s.normal.y,
            s.normal.z,
            s.contacts,
            s.max_hits
        );
    }
}

/// Lowest and highest `y` and their difference.
fn spread(samples: &[PoseSample]) -> (f32, f32, f32) {
    let lo = samples
        .iter()
        .map(|s| s.translation.y)
        .fold(f32::INFINITY, f32::min);
    let hi = samples
        .iter()
        .map(|s| s.translation.y)
        .fold(f32::NEG_INFINITY, f32::max);
    (lo, hi, hi - lo)
}

fn count(samples: &[&PoseSample], state: GroundState) -> usize {
    samples.iter().filter(|s| s.ground == state).count()
}

/// The shipped hero on flat ground (64 still ticks, then 64 walking ticks with the chunking gate's
/// intent), walking +X up a 30 degree ramp, and walking +X into a static wall whose face is at
/// x = 5. Prints every tick (`PROBE`) and a summary (`PROBE_SUMMARY`).
#[test]
#[ignore]
fn resting_pose_probe() {
    let shipped = d_setup().proving_ground.stand_in;
    println!(
        "PROBE_SUMMARY reading half_height+radius={} radius+padding={}",
        shipped.half_height + shipped.radius,
        shipped.radius + shipped.controller().character_padding()
    );

    let (mut app, hero) = probe_app();
    let still = drive(&mut app, StandInIntent::default(), 64);
    print_samples("flat_still", &still);
    let walking = drive(
        &mut app,
        StandInIntent {
            axis: Vec2::new(0.3, 1.0),
            yaw: 0.6,
            ..Default::default()
        },
        64,
    );
    print_samples("flat_walk", &walking);
    let (lo, hi, d) = spread(&still);
    let (slo, shi, sd) = spread(&still[8..]);
    let (wlo, whi, wd) = spread(&walking);
    let still_refs: Vec<&PoseSample> = still.iter().collect();
    let walk_refs: Vec<&PoseSample> = walking.iter().collect();
    println!(
        "PROBE_SUMMARY flat_still y_min={lo:.7} y_max={hi:.7} spread={d:.3e} \
         after_8: y_min={slo:.7} y_max={shi:.7} spread={sd:.3e} on_ground={}",
        count(&still_refs, GroundState::OnGround)
    );
    println!(
        "PROBE_SUMMARY flat_walk y_min={wlo:.7} y_max={whi:.7} spread={wd:.3e} on_ground={}",
        count(&walk_refs, GroundState::OnGround)
    );
    assert!(
        common::body_of(&mut app, hero).is_none(),
        "the hero has a body"
    );
    let f = failures(&app);
    assert!(f.is_empty(), "plugin failures:\n{}", f.join("\n"));

    // A 30 degree ramp: the foot of its top face on the ground at x = 5, its top 4 m up.
    let (mut app, _) = probe_app();
    let angle = 30f32.to_radians();
    let half = Vec3::new(4.0, 0.25, 2.0);
    let centre = Vec3::new(
        5.0 + half.x * angle.cos() + half.y * angle.sin(),
        half.x * angle.sin() - half.y * angle.cos(),
        0.0,
    );
    spawn_static(
        &mut app,
        half,
        Transform::from_translation(centre).with_rotation(Quat::from_rotation_z(angle)),
    );
    drive(&mut app, StandInIntent::default(), 8);
    let ramp = drive(
        &mut app,
        StandInIntent {
            axis: Vec2::X,
            ..Default::default()
        },
        160,
    );
    print_samples("ramp30", &ramp);
    let on_slope: Vec<&PoseSample> = ramp
        .iter()
        .filter(|s| s.translation.x > 6.0 && s.translation.x < 10.5)
        .collect();
    println!(
        "PROBE_SUMMARY ramp30 ticks_on_slope={} on_ground={} steep={} not_supported={} in_air={} \
         max_y={:.4}",
        on_slope.len(),
        count(&on_slope, GroundState::OnGround),
        count(&on_slope, GroundState::OnSteepGround),
        count(&on_slope, GroundState::NotSupported),
        count(&on_slope, GroundState::InAir),
        ramp.iter()
            .map(|s| s.translation.y)
            .fold(f32::MIN, f32::max),
    );
    let f = failures(&app);
    assert!(f.is_empty(), "plugin failures:\n{}", f.join("\n"));

    // A wall 1 x 3 x 6 m, face at x = 5.
    let (mut app, _) = probe_app();
    spawn_static(
        &mut app,
        Vec3::new(0.5, 1.5, 3.0),
        Transform::from_xyz(5.5, 1.5, 0.0),
    );
    drive(&mut app, StandInIntent::default(), 8);
    let wall = drive(
        &mut app,
        StandInIntent {
            axis: Vec2::X,
            ..Default::default()
        },
        128,
    );
    print_samples("wall", &wall);
    let max_x = wall
        .iter()
        .map(|s| s.translation.x)
        .fold(f32::MIN, f32::max);
    let last = wall.last().expect("samples");
    println!(
        "PROBE_SUMMARY wall face=5 max_x={max_x:.6} stop_distance={:.6} last_x={:.6} \
         last_ground={:?}",
        5.0 - max_x,
        last.translation.x,
        last.ground
    );
    let f = failures(&app);
    assert!(f.is_empty(), "plugin failures:\n{}", f.join("\n"));
}
