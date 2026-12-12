//! `jobs: BevyCompute` builds and steps through the real `build_app`. Its own test binary with one
//! test, so Bevy's global `ComputeTaskPool` does not exist yet when `build_app` starts: the plugin
//! must be created after `TaskPoolPlugin`, or `JoltPlugin::new` fails with `NoComputeTaskPool`.

mod common;

use bevy::tasks::ComputeTaskPool;
use bevy::time::TimeUpdateStrategy;
use common::c_setup;
use game::physics::Jobs;
use game::{build_app, finish_headless};
use oxijolt_bevy::{JoltDiagnostics, PhysicsStep};

/// Fixed ticks per update (harness bound).
const TICKS: u32 = 4;

#[test]
fn bevy_compute_jobs_build_and_step() {
    assert!(
        ComputeTaskPool::try_get().is_none(),
        "GATE BROKEN: the compute pool exists before build_app"
    );
    let mut setup = c_setup();
    setup.physics.jobs = Jobs::BevyCompute;
    let mut app = build_app(setup);
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(TICKS));
    finish_headless(&mut app);
    app.update(); // the first update only starts the clock
    app.update();
    app.update();
    let world = app.world();
    assert_eq!(world.resource::<PhysicsStep>().get(), u64::from(2 * TICKS));
    let diagnostics = world.resource::<JoltDiagnostics>();
    assert_eq!(diagnostics.step_error(), None);
    assert_eq!(diagnostics.incomplete_steps(), 0);
}
