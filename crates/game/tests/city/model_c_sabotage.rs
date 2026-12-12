//! Sabotage of the model C gates: each test perturbs the world (never the code or a verdict) and
//! asserts that the named law of `tests/model_c_gates/mod.rs` goes red.
//!
//! Run: `cargo test -p game --release --test city model_c_sabotage::`

use crate::common;
use crate::model_c_gates;

use bevy::prelude::*;
use common::model_c::{city_app, city_lock, run_until_compounds};
use common::{c_setup, oracle};
use game::city::CityProgress;
use game::destruction::{CompoundBlock, respawn_city};
use model_c_gates::{BODY_LAW, COUNT_LAW, DYNAMIC_LAW, check_intact_city};
use oxijolt_bevy::{Collider, RigidBody};
use structure::Structure;

/// The shipped city with its compounds done, and the oracle structures.
fn intact_app() -> (App, Vec<Structure>) {
    let setup = c_setup();
    let (_, structures) = oracle(&setup);
    let mut app = city_app(setup, 1);
    run_until_compounds(&mut app);
    check_intact_city(&mut app, &structures)
        .unwrap_or_else(|e| panic!("GATE BROKEN: unsabotaged:\n{e}"));
    (app, structures)
}

fn assert_red(app: &mut App, structures: &[Structure], law: &str) {
    match check_intact_city(app, structures) {
        Err(e) => assert!(e.contains(law), "expected {law:?} red, got:\n{e}"),
        Ok(report) => panic!("sabotage stayed green on {law:?}: {report:?}"),
    }
}

#[test]
fn a_missing_compound_child_breaks_the_count_law() {
    let _lock = city_lock();
    let (mut app, structures) = intact_app();
    let world = app.world_mut();
    let child = world
        .query_filtered::<Entity, With<CompoundBlock>>()
        .iter(world)
        .next()
        .expect("GATE BROKEN: no compound child");
    world.despawn(child);
    for _ in 0..4 {
        app.update();
    }
    assert_red(&mut app, &structures, COUNT_LAW);
}

#[test]
fn a_dynamic_body_breaks_the_no_dynamic_law() {
    let _lock = city_lock();
    let (mut app, structures) = intact_app();
    app.world_mut().spawn((
        RigidBody::Dynamic,
        Collider::cuboid(Vec3::splat(0.5)).expect("cube"),
        Transform::from_xyz(0.0, 500.0, 0.0),
    ));
    for _ in 0..2 {
        app.update();
    }
    assert_red(&mut app, &structures, DYNAMIC_LAW);
}

#[test]
fn a_reload_without_the_despawn_breaks_the_body_count_law() {
    let _lock = city_lock();
    let (mut app, structures) = intact_app();
    respawn_city(app.world_mut());
    let start = std::time::Instant::now();
    while !app.world().resource::<CityProgress>().structures_terminal() {
        app.update();
        assert!(start.elapsed().as_secs() < 600, "GATE BROKEN: structures");
    }
    run_until_compounds(&mut app);
    app.update();
    assert_red(&mut app, &structures, BODY_LAW);
}
