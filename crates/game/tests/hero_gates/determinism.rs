//! The hero's path is bit-identical across Jolt workers and update chunk sizes, over a script that
//! walks a heap, falls off it into a debris stack, jumps, flies and lands on the heap top, and over
//! a plough walk through a building (its own debris enters and leaves the character's filter).

use super::{
    Blows, Plan, build_heap, centroid, concrete, drive, hero_app, place, ramp_parts, resting_y,
    spawn_stack, stand_in, walk,
};
use crate::common::body_of;
use crate::common::model_c::{run_to, tower};
use crate::common::model_d::d_setup;
use bevy::prelude::*;
use game::destruction::spawn_standalone;
use game::physics::Jobs;
use game::proving_ground::{StandIn, StandInIntent};
use oxijolt_bevy::oxijolt::GroundState;
use oxijolt_bevy::{CharacterFilter, PhysicsSystems};
use std::sync::Arc;
use structure::BlockKind;

/// The scene is built after this step and the script starts at `SCRIPT_FROM`: both are multiples
/// of every chunk size of the gate, so each run spawns and starts on the same fixed step.
const BUILD_AT: u64 = 12;
const SCRIPT_FROM: u64 = 72;
/// Ticks of the script (a multiple of every chunk size).
const SCRIPT_TICKS: usize = 384;
/// Script ticks: walk +X until `WALK_END`, jump there, a second press at the apex starts flight;
/// fly back (-X), climbing for `CLIMB` ticks, until `FLY_END`; then sink (Ctrl) onto the heap top.
const WALK_END: u64 = 250;
const CLIMB: u64 = 16;
const FLY_END: u64 = 330;
/// Stack face and wall face on the +X line, m.
const STACK_FACE: f32 = 18.0;
const WALL_FACE: f32 = 23.0;
/// The plough run's tower axis (x, z), the hero's run-up to its ground-floor -X face (m) and the
/// ticks it walks +X (through the 4 m tower and on; a multiple of every chunk size).
const PLOUGH_SITE: Vec2 = Vec2::new(12.0, 0.0);
const RUN_UP: f32 = 4.0;
const PLOUGH_TICKS: usize = 192;

fn script(apex: u64) -> Plan {
    Box::new(move |t| {
        let mut i = StandInIntent::default();
        if (8..WALK_END).contains(&t) {
            i.axis = Vec2::X;
        } else if t == WALK_END || t == WALK_END + apex {
            i.jump = true;
        } else if t > WALK_END + apex && t < FLY_END {
            i.axis = Vec2::NEG_X;
            i.up = t < WALK_END + apex + 1 + CLIMB;
        } else if t >= FLY_END {
            i.down = true;
        }
        i
    })
}

/// One tick of a run: the hero translation bits, its ground state, and the stack's pose bits.
type Tick = ([u32; 3], GroundState, Vec<[u32; 7]>);

fn bits(v: Vec3) -> [u32; 3] {
    [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()]
}

/// What a run recorded, and its witnesses: the stack moved (m), ticks on the heap, ticks flying.
fn run(workers: u32, k: u32) -> (Vec<Tick>, f32, usize, usize) {
    let mut setup = d_setup();
    setup.physics.jobs = Jobs::JoltPool { workers };
    let material = concrete(&setup);
    let (mut app, hero) = hero_app(setup, k);
    run_to(&mut app, BUILD_AT);
    let (parts, _) = ramp_parts(5.0, 30.0, 3.0, 4.0);
    let heap = build_heap(&mut app, &parts, None);
    build_heap(
        &mut app,
        &[(
            Vec3::new(0.5, 1.5, 3.0),
            Transform::from_xyz(WALL_FACE + 0.5, 1.5, 0.0),
        )],
        None,
    );
    let stack = spawn_stack(&mut app, STACK_FACE, 0, material);
    let rest = resting_y(&app);
    place(&mut app, hero, Vec3::new(2.0, rest, 0.0));
    run_to(&mut app, SCRIPT_FROM);
    assert!(
        body_of(&mut app, heap).is_some() && stack.iter().all(|&e| body_of(&mut app, e).is_some()),
        "GATE broken: the scene has no bodies at the script start"
    );
    let s = stand_in(&app);
    let apex = (s.jump_speed / s.fall_gravity / super::dt(&app)).round() as u64;
    let (track, bodies) = drive(&mut app, SCRIPT_TICKS, script(apex));
    assert_eq!(
        crate::common::steps(&app),
        SCRIPT_FROM + SCRIPT_TICKS as u64
    );
    super::check_quiet(&app, &format!("workers {workers} k {k}"));
    let record: Vec<Tick> = track
        .iter()
        .zip(&bodies)
        .map(|(h, b)| {
            let stack = b
                .iter()
                .map(|s| {
                    let [x, y, z] = bits(s.at);
                    let q = s.rotation;
                    [
                        x,
                        y,
                        z,
                        q.x.to_bits(),
                        q.y.to_bits(),
                        q.z.to_bits(),
                        q.w.to_bits(),
                    ]
                })
                .collect();
            (bits(h.at), h.ground, stack)
        })
        .collect();
    let moved = (centroid(bodies.last().expect("ticks")) - centroid(&bodies[0])).length();
    let on_heap = track
        .iter()
        .filter(|h| h.ground == GroundState::OnGround && h.ground_entity == Some(heap))
        .count();
    let flying = track.iter().filter(|h| h.flying).count();
    if workers == 1 && k == 1 {
        for (i, h) in track.iter().enumerate().step_by(8) {
            println!(
                "PATH t={i} x={:.3} y={:.3} ground={:?} heap={} flying={}",
                h.at.x,
                h.at.y,
                h.ground,
                h.ground_entity == Some(heap),
                h.flying
            );
        }
    }
    (record, moved, on_heap, flying)
}

/// The size of the hero's `CharacterFilter::excluded` on every tick (`FixedPostUpdate`).
#[derive(Resource, Default)]
struct Excluded(Vec<usize>);

fn record_excluded(hero: Query<&CharacterFilter, With<StandIn>>, mut out: ResMut<Excluded>) {
    if let Ok(filter) = hero.single() {
        out.0.push(filter.excluded.len());
    }
}

/// One tick of a plough run: the hero translation bits, its ground state, the filter's size.
type PloughTick = ([u32; 3], GroundState, usize);

/// A plough run: a t3x1x1 tower spawned at `BUILD_AT` at `PLOUGH_SITE`, the hero `RUN_UP` m before
/// its ground-floor -X face on the line of its -Z columns walks +X from `SCRIPT_FROM` for
/// `PLOUGH_TICKS`. Returns the record, the hero's blows, and the ticks its filter was not empty.
fn plough_run(workers: u32, k: u32) -> (Vec<PloughTick>, usize, usize) {
    let mut setup = d_setup();
    setup.physics.jobs = Jobs::JoltPool { workers };
    let s = tower(&setup, 3, (1, 1), PLOUGH_SITE);
    let (mut app, hero) = hero_app(setup, k);
    app.init_resource::<Excluded>().add_systems(
        FixedPostUpdate,
        record_excluded.after(PhysicsSystems::Breakables),
    );
    run_to(&mut app, BUILD_AT);
    spawn_standalone(app.world_mut(), Arc::clone(&s), 0);
    let ground_floor: Vec<_> = s.blocks().iter().filter(|b| b.level == 0).collect();
    let near = ground_floor
        .iter()
        .map(|b| s.frame().to_world(b.min()).x)
        .fold(f32::INFINITY, f32::min);
    let line = ground_floor
        .iter()
        .filter(|b| b.kind == BlockKind::Column)
        .map(|b| s.frame().to_world(b.center).z)
        .fold(f32::INFINITY, f32::min);
    let rest = resting_y(&app);
    place(&mut app, hero, Vec3::new(near - RUN_UP, rest, line));
    run_to(&mut app, SCRIPT_FROM);
    let from = app.world().resource::<Excluded>().0.len();
    let blows = app.world().resource::<Blows>().0;
    let (track, _) = drive(&mut app, PLOUGH_TICKS, walk(Vec2::X));
    assert_eq!(
        crate::common::steps(&app),
        SCRIPT_FROM + PLOUGH_TICKS as u64
    );
    super::check_quiet(&app, &format!("plough workers {workers} k {k}"));
    let excluded = &app.world().resource::<Excluded>().0[from..];
    assert_eq!(
        excluded.len(),
        PLOUGH_TICKS,
        "GATE broken: the filter record"
    );
    let record = track
        .iter()
        .zip(excluded)
        .map(|(h, &n)| (bits(h.at), h.ground, n))
        .collect();
    let filtered = excluded.iter().filter(|&&n| n > 0).count();
    (record, app.world().resource::<Blows>().0 - blows, filtered)
}

/// One scene (a 30 degree heap with a 4 m top, a debris stack, a wall) and one scripted intent
/// over 384 ticks, run with (1 worker, 1 tick per update), (3, 1), (1, 4), (3, 6): the hero's
/// translation bits, ground state and the stack's pose bits are equal on every tick. Witnesses
/// ("GATE broken" else): the stack moved, the hero stood on the heap, and it flew. A second scene,
/// a plough walk through a t3x1x1 tower over 192 ticks, with the same runs: the hero's translation
/// bits, ground state and the size of its filter of own debris are equal on every tick; witnesses:
/// the hero hit blocks and its filter was not empty on some tick. Picked on the shipped
/// `proving_ground.ron` and `physics.ron`. Sabotage: `move_stand_in` takes `dt` from
/// `Time<Virtual>` (red across chunk sizes).
#[test]
fn hero_path_is_deterministic() {
    let (reference, moved, on_heap, flying) = run(1, 1);
    println!(
        "GATE determinism stack_moved={moved:.3} on_heap_ticks={on_heap} flying_ticks={flying}"
    );
    assert!(moved > 0.1, "GATE broken: the stack moved {moved:.3} m");
    assert!(on_heap > 0, "GATE broken: the hero never stood on the heap");
    assert!(flying > 0, "GATE broken: the hero never flew");
    for (workers, k) in [(3, 1), (1, 4), (3, 6)] {
        let (got, ..) = run(workers, k);
        let first = reference.iter().zip(&got).position(|(a, b)| a != b);
        assert!(
            first.is_none() && got.len() == reference.len(),
            "workers {workers} k {k}: the record differs from (1, 1) first at tick {first:?} \
             (lengths {} / {}): {:?} vs {:?}",
            got.len(),
            reference.len(),
            first.map(|i| &reference[i].0),
            first.map(|i| &got[i].0)
        );
    }

    let (reference, blows, filtered) = plough_run(1, 1);
    println!("GATE determinism plough blows={blows} filtered_ticks={filtered}");
    assert!(blows > 0, "GATE broken: the plough hit nothing");
    assert!(
        filtered > 0,
        "GATE broken: the filter never held own debris"
    );
    for (workers, k) in [(3, 1), (1, 4), (3, 6)] {
        let (got, ..) = plough_run(workers, k);
        let first = reference.iter().zip(&got).position(|(a, b)| a != b);
        assert!(
            first.is_none() && got.len() == reference.len(),
            "plough workers {workers} k {k}: the record differs from (1, 1) first at tick {first:?}: {:?} vs {:?}",
            first.map(|i| &reference[i]),
            first.map(|i| &got[i])
        );
    }
}
