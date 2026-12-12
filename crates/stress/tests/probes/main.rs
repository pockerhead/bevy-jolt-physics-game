//! The `#[ignore]` measurement probes of the stress solver in one test binary, apart from the
//! gates. Each former `tests/<name>.rs` is the module `<name>`; run in release:
//! `cargo test -p stress --release --test probes <name>:: -- --ignored --nocapture`.
//!
//! Former file -> module: bench, calibrate, khop (`--test <name>` is now `--test probes <name>::`);
//! `impact_bench` times the shipped impact solve and hashes its bits.

#[path = "../common/mod.rs"]
mod common;

mod bench;
mod calibrate;
mod impact_bench;
mod khop;
