//! The laser perf scene does the same work whatever the frames: one model D tower, the scene armed
//! at a fixed step with `perf_scene::drive_laser` (the windowed run's system), the beam of every
//! fixed tick recorded for 128 ticks, once with one fixed tick per update and once with four. The
//! hero is placed and aimed on the fixed clock, so both records are equal; a placement in `Update`
//! would let the first update's ticks fire from the stand-in's old pose (a frame-dependent number).

use crate::common::model_c::{run_to, spawn_tower, tower};
use crate::common::model_d::{d_setup, open_d};
use crate::common::steps;
use bevy::prelude::*;
use game::perf_scene::{LaserScene, drive_laser};
use game::proving_ground::laser::LaserBeam;
use game::proving_ground::{StandInSystems, move_stand_in};
use oxijolt_bevy::PhysicsStep;

/// Step at which the scene is armed (a multiple of every chunk size used).
const ARM_STEP: u64 = 64;
/// Ticks recorded after arming.
const TICKS: u64 = 128;

#[derive(Resource, Default)]
struct Beams(Vec<(u64, LaserBeam)>);

fn record_beam(step: Res<PhysicsStep>, beam: Res<LaserBeam>, mut beams: ResMut<Beams>) {
    beams.0.push((step.get(), *beam));
}

fn beams(k: u32) -> Vec<(u64, LaserBeam)> {
    let setup = d_setup();
    let cfg = setup
        .destruction
        .perf
        .laser
        .expect("GATE BROKEN: shipped perf.laser");
    let structure = tower(&setup, 8, (2, 2), Vec2::new(40.0, -20.0));
    let mut app = open_d(setup, k);
    app.init_resource::<Beams>()
        .add_systems(
            FixedUpdate,
            drive_laser.in_set(StandInSystems).before(move_stand_in),
        )
        .add_systems(FixedPostUpdate, record_beam);
    let root = spawn_tower(&mut app, structure, 0);
    run_to(&mut app, ARM_STEP);
    app.insert_resource(LaserScene {
        target: Some(root),
        armed: true,
        ..LaserScene::new(cfg)
    });
    app.world_mut().resource_mut::<Beams>().0.clear();
    while steps(&app) < ARM_STEP + TICKS {
        app.update();
    }
    let scene = app.world().resource::<LaserScene>();
    assert!(
        !scene.blocked && scene.side.is_some(),
        "GATE BROKEN: k={k}: the laser found no side: {scene:?}"
    );
    std::mem::take(&mut app.world_mut().resource_mut::<Beams>().0)
}

#[test]
fn laser_scene_is_chunk_invariant() {
    let one = beams(1);
    let four = beams(4);
    assert_eq!(one.len() as u64, TICKS, "GATE BROKEN: ticks recorded");
    assert!(
        one.iter().filter(|(_, b)| b.burning).count() > 0,
        "GATE BROKEN: no beam burned the tower"
    );
    let first_diff = one.iter().zip(&four).position(|(a, b)| a != b);
    assert!(
        one == four,
        "the laser scene depends on the ticks per update: first difference at {first_diff:?}: {:?} vs {:?}",
        first_diff.map(|i| one[i]),
        first_diff.and_then(|i| four.get(i))
    );
}
