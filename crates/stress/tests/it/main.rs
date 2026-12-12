//! Integration gates of the stress solver in one test binary. Each former `tests/<name>.rs` is the
//! module `<name>`: `cargo test -p stress --release --test it <name>::<test>`.
//!
//! Former file -> module: direct, fracture, laws, patterns, precompute, scenes, static_margin
//! (and `whole`, S5a)
//! (`--test <name>` is now `--test it <name>::`). The `#[ignore]` probes of `direct` (`s1d_*`) and
//! `laws_full` stay with their gates: `--test it <name>::<probe> -- --ignored --nocapture`.
//!
//! Kept in `probes`: the measurement-only files.

#[path = "../common/mod.rs"]
mod common;

mod direct;
mod fracture;
mod laws;
mod patterns;
mod precompute;
mod scenes;
mod static_margin;
mod whole;
