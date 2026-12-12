//! Shared checks of the model C gates. Each `check_*` returns every violated law, so a sabotage can
//! assert the law it breaks by name.
#![allow(dead_code)]

use crate::common::model_c::{compounds, failures};
use crate::common::{body_of, building::Laws};
use bevy::prelude::*;
use game::city::{Building, BuildingStructure};
use game::destruction::{CompoundBlock, CompoundSentinel};
use game::perf::percentiles;
use game::proving_ground::config::FIXED_BODIES;
use oxijolt_bevy::{JoltDiagnostics, JoltWorld, RigidBody, StableId, ownership_report};
use std::collections::BTreeMap;
use std::time::Instant;
use structure::Structure;

/// What the intact-city gate saw.
#[derive(Debug)]
pub struct IntactReport {
    pub roots: usize,
    pub blocks: usize,
    pub bodies: u32,
}

/// Law names, shared with the sabotage tests.
pub const ROOT_LAW: &str = "root static";
pub const COUNT_LAW: &str = "block count";
pub const SENTINEL_LAW: &str = "sentinel";
pub const DYNAMIC_LAW: &str = "no dynamic";
pub const BODY_LAW: &str = "body count";
pub const BUILDINGS_LAW: &str = "one root per building";
pub const QUIET_LAW: &str = "diagnostics quiet";
pub const COMPLETE_LAW: &str = "complete steps";
pub const OWNERSHIP_LAW: &str = "ownership";

/// The intact city against the oracle's structures (building-index order): every building is one
/// `RigidBody::Static` root with `StableId(index)` and a native body, its `CompoundBlock` children
/// are exactly the oracle's block ids, it has one `CompoundSentinel`; no dynamic body exists; the
/// native body count is the fixed bodies plus one per oracle building; no plugin failure message;
/// no incomplete step; the compounds are done and not refused.
pub fn check_intact_city(app: &mut App, oracle: &[Structure]) -> Result<IntactReport, String> {
    let mut laws = Laws::default();
    let progress = compounds(app).clone();
    laws.check(progress.done() && !progress.refused, || {
        format!("{ROOT_LAW}: compounds not done: {progress:?}")
    });
    let world = app.world_mut();
    let roots: Vec<(Entity, u32, Option<RigidBody>, Option<StableId>)> = world
        .query_filtered::<(Entity, &Building, Option<&RigidBody>, Option<&StableId>), With<BuildingStructure>>()
        .iter(world)
        .map(|(e, b, r, s)| (e, b.index, r.copied(), s.copied()))
        .collect();
    let mut blocks: BTreeMap<Entity, Vec<u32>> = BTreeMap::new();
    for (block, child_of) in world.query::<(&CompoundBlock, &ChildOf)>().iter(world) {
        blocks
            .entry(child_of.parent())
            .or_default()
            .push(block.index);
    }
    let mut sentinels: BTreeMap<Entity, u32> = BTreeMap::new();
    for child_of in world
        .query_filtered::<&ChildOf, With<CompoundSentinel>>()
        .iter(world)
    {
        *sentinels.entry(child_of.parent()).or_default() += 1;
    }
    let dynamic = world
        .query::<&RigidBody>()
        .iter(world)
        .filter(|&&r| r == RigidBody::Dynamic)
        .count();
    let buildings = world.query::<&Building>().iter(world).count();
    laws.check(
        roots.len() == oracle.len() && buildings == oracle.len(),
        || {
            format!(
                "{BUILDINGS_LAW}: {} landed roots, {buildings} buildings, oracle {}",
                roots.len(),
                oracle.len()
            )
        },
    );
    let mut total_blocks = 0;
    for &(root, index, rigid, stable) in &roots {
        laws.check(
            rigid == Some(RigidBody::Static) && stable == Some(StableId(u64::from(index))),
            || format!("{ROOT_LAW}: building {index}: {rigid:?} {stable:?}"),
        );
        laws.check(body_of(app, root).is_some(), || {
            format!("{ROOT_LAW}: building {index}: no native body")
        });
        let mut ids = blocks.get(&root).cloned().unwrap_or_default();
        ids.sort_unstable();
        total_blocks += ids.len();
        let want = oracle
            .get(index as usize)
            .map_or(0, |s| s.blocks().len() as u32);
        laws.check(ids.iter().copied().eq(0..want), || {
            format!(
                "{COUNT_LAW}: building {index}: {} children, oracle {want} blocks",
                ids.len()
            )
        });
        let n = sentinels.get(&root).copied().unwrap_or(0);
        laws.check(n == 1, || {
            format!("{SENTINEL_LAW}: building {index}: {n} sentinels")
        });
    }
    laws.check(dynamic == 0, || {
        format!("{DYNAMIC_LAW}: {dynamic} dynamic bodies")
    });
    let bodies = app.world().resource::<JoltWorld>().body_count();
    let want = FIXED_BODIES as usize + oracle.len();
    laws.check(bodies as usize == want, || {
        format!("{BODY_LAW}: {bodies} native bodies, want {want}")
    });
    let quiet = failures(app);
    laws.check(quiet.is_empty(), || format!("{QUIET_LAW}: {quiet:?}"));
    let incomplete = app.world().resource::<JoltDiagnostics>().incomplete_steps();
    laws.check(incomplete == 0, || {
        format!("{COMPLETE_LAW}: {incomplete} incomplete steps")
    });
    laws.result(IntactReport {
        roots: roots.len(),
        blocks: total_blocks,
        bodies,
    })
}

/// The ownership records are consistent and settled, and the native world holds `bodies` bodies.
pub fn check_ownership(app: &mut App, bodies: usize) -> Result<(), String> {
    let mut laws = Laws::default();
    let report = ownership_report(app.world_mut()).expect("GATE BROKEN: no JoltWorld");
    laws.check(report.is_settled(), || {
        format!("{OWNERSHIP_LAW}: not settled: {report:?}")
    });
    let count = app.world().resource::<JoltWorld>().body_count() as usize;
    laws.check(count == bodies, || {
        format!("{BODY_LAW}: {count} native bodies, want {bodies}")
    });
    laws.result(())
}

/// Native step, update wall time over `updates` updates: `(step p50, step p95, update p50, update
/// p95)` in ms, every value finite.
pub fn costs(app: &mut App, updates: u32) -> [f32; 4] {
    let mut step = Vec::new();
    let mut update = Vec::new();
    for _ in 0..updates {
        let t = Instant::now();
        app.update();
        update.push(t.elapsed().as_secs_f32() * 1e3);
        step.push(
            app.world()
                .resource::<JoltDiagnostics>()
                .last_step_duration()
                .as_secs_f32()
                * 1e3,
        );
    }
    let (s, u) = (percentiles(&step), percentiles(&update));
    let out = [s.p50, s.p95, u.p50, u.p95];
    assert!(
        out.iter().all(|v| v.is_finite()),
        "GATE BROKEN: costs {out:?}"
    );
    out
}
pub mod impact;
pub mod impact_scenes;
pub mod island;
pub mod kick;
pub mod lifetime;
pub mod lifetime_ops;
pub mod lifetime_scenes;
pub mod lifetime_still;
pub mod scenes;
pub mod zone;
