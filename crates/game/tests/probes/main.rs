//! The `#[ignore]` measurement probes of the game in one test binary, apart from the gates so that
//! timings never share a process with them. Each former `tests/<name>.rs` is the module `<name>`;
//! run one probe alone, in release, with
//! `cargo test -p game --release --test probes <name>::<test> -- --ignored --nocapture
//! --test-threads 1`.
//!
//! Former file -> module: building_probe, model_c_cascade_probe, model_c_city_probe,
//! model_c_impact_probe, model_c_island_probe, model_c_kick_probe, model_c_lifetime_probe,
//! model_c_probe, model_c_zone_probe, model_d_collapse_probe, model_d_hit_probe, model_d_probe,
//! perf (`--test <name>` is now `--test probes <name>::`). Added since: model_d_hull_probe,
//! mesh_retire_probe.

#[path = "../common/mod.rs"]
mod common;
#[path = "../model_c_gates/mod.rs"]
mod model_c_gates;
#[path = "../model_d_gates/mod.rs"]
mod model_d_gates;

mod building_probe;
mod mesh_retire_probe;
mod model_c_cascade_probe;
mod model_c_city_probe;
mod model_c_impact_probe;
mod model_c_island_probe;
mod model_c_kick_probe;
mod model_c_lifetime_probe;
mod model_c_probe;
mod model_c_zone_probe;
mod model_d_collapse_probe;
mod model_d_hit_probe;
mod model_d_hull_probe;
mod model_d_probe;
mod perf;
