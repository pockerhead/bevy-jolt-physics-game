//! The light integration gates of the game in one test binary: one link of Bevy, Jolt and the game
//! instead of one per file. Each former `tests/<name>.rs` is the module `<name>`, so a test is
//! `cargo test -p game --release --test it <name>::<test>` and a whole former file is
//! `cargo test -p game --release --test it <name>::`.
//!
//! Former file -> module: boundary, cancel, city_app, model_c_debris, model_c_impact,
//! model_c_impact_sabotage, model_c_island, model_c_island_sabotage, model_c_kick,
//! model_c_kick_sabotage, model_c_zone_sabotage, progression, schedule, spider (`--test <name>` is
//! now `--test it <name>::`).
//!
//! Kept in other binaries: `city` (the gates behind `city_lock`, one city-on App per process),
//! `probes` (the `#[ignore]` measurement probes), `bevy_compute` (needs a process where Bevy's
//! global `ComputeTaskPool` does not exist yet), and the heavy gates `building`,
//! `building_determinism`, `building_sabotage`, `hero`, `model_c_lifetime_sabotage`, `model_d` and
//! `proving_ground`: each runs for tens of seconds on all cores, and in one process they share one
//! `AsyncComputeTaskPool` and oversubscribe the CPU (merged, the suite ran 550 s instead of the
//! 341 s of the files one after another).

#[path = "../common/mod.rs"]
mod common;
#[path = "../model_c_gates/mod.rs"]
mod model_c_gates;

mod boundary;
mod cancel;
mod city_app;
mod model_c_debris;
mod model_c_impact;
mod model_c_impact_sabotage;
mod model_c_island;
mod model_c_island_sabotage;
mod model_c_kick;
mod model_c_kick_sabotage;
mod model_c_zone_sabotage;
mod perf_scene;
mod progression;
mod schedule;
mod spider;
mod vfx_driver;
