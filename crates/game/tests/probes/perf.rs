//! Headless startup of the default seed: `build_app(Headless)` to city-ready, then to the city
//! compounds done. Prints the numbers; it asserts readiness with zero failures only (no time
//! threshold until a baseline is recorded).
//! Run: `cargo test -p game --release --test probes perf::headless_startup_release -- --ignored --nocapture`

use crate::common;

use common::{c_setup, run_until_ready};
use game::building_mesh::MeshProgress;
use game::city::CityProgress;
use game::destruction::CompoundProgress;
use std::time::Instant;

#[test]
#[ignore = "measurement; run in release with --ignored --nocapture"]
fn headless_startup_release() {
    let setup = c_setup();
    let seed = setup.seed;
    let start = Instant::now();
    let mut app = game::build_app(setup);
    let frames = run_until_ready(&mut app, seed);
    let elapsed = start.elapsed();
    while !app.world().resource::<CompoundProgress>().done() {
        assert!(
            !app.world().resource::<CompoundProgress>().refused,
            "seed {seed}: compounds refused"
        );
        assert!(
            start.elapsed().as_secs() < 600,
            "seed {seed}: compounds not done"
        );
        app.update();
    }
    let world = app.world();
    let compounds = world.resource::<CompoundProgress>();
    let progress = world.resource::<CityProgress>();
    let meshes = world.resource::<MeshProgress>();
    assert_eq!(progress.failed, 0, "seed {seed}: failed structures");
    assert_eq!(
        meshes.landed, progress.buildings,
        "seed {seed}: buildings with meshes"
    );
    println!(
        "HEADLESS seed={seed} profile={} buildings={} blocks={} mesh_assets={} frames={frames} \
         structures_ms={:.1} meshes_ms={:.1} ready_ms={:.1} compounds={} compound_blocks={} \
         compounds_done_ms={:.1} compound_steps={}",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        progress.buildings,
        progress.blocks,
        meshes.mesh_ids.len(),
        progress
            .structures_landed_at
            .map_or(f64::NAN, |d| d.as_secs_f64() * 1e3),
        meshes
            .meshes_landed_at
            .map_or(f64::NAN, |d| d.as_secs_f64() * 1e3),
        elapsed.as_secs_f64() * 1e3,
        compounds.spawned,
        compounds.blocks,
        compounds
            .done_at
            .map_or(f64::NAN, |d| d.as_secs_f64() * 1e3),
        compounds.done_step.unwrap_or(0) - compounds.started_step.unwrap_or(0),
    );
}
