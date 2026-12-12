//! The model C gates that run city-on Apps behind `city_lock`, in one test binary. The lock is one
//! static per process: all of its gate users share this binary so it keeps one city-on App (about
//! half a million compound children) at a time, apart from the gates in `it`. Each former
//! `tests/<name>.rs` is the module `<name>`:
//! `cargo test -p game --release --test city <name>::<test>`.
//!
//! Former file -> module: model_c, model_c_determinism, model_c_lifetime, model_c_sabotage,
//! model_c_zone (`--test <name>` is now `--test city <name>::`).

#[path = "../common/mod.rs"]
mod common;
#[path = "../model_c_gates/mod.rs"]
mod model_c_gates;

mod model_c;
mod model_c_determinism;
mod model_c_lifetime;
mod model_c_sabotage;
mod model_c_zone;
mod qa_model_d_reset;
