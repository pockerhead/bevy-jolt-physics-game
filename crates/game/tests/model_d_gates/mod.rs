//! Shared scenes and checks of the model D gates. Each scene returns every violated law, so a
//! sabotage can assert the law it breaks by name.
#![allow(dead_code)]

pub mod budget;
pub mod cues;
pub mod domino;
pub mod fold;
pub mod hinge;
pub mod hits;
pub mod islands;
pub mod patterns;
pub mod pieces;
pub mod pile_merge;
pub mod piles;
pub mod punch;
pub mod quiet;
pub mod rubble;
mod scenes;
pub mod support_cache;
pub mod walk;
pub mod whole;

use crate::common::model_c::{failures, run_until, seen, spawn_tower, tower};
use crate::common::model_d::*;
use crate::common::{body_of, steps};
use bevy::prelude::*;
use game::config::GameSetup;
use game::destruction::LogEntry;
use game::destruction::StaticMask;
use game::destruction::islands::IslandRoot;
use game::destruction::stress::FragmentBody;
use oxijolt_bevy::{DetachFailed, GravityScale, LinearVelocity};
use std::collections::BTreeSet;
use std::sync::Arc;
use structure::Structure;

#[allow(
    unused_imports,
    reason = "the probes binary uses none of the S3a scenes"
)]
pub use scenes::*;

/// Violated laws, one line each.
#[derive(Default, Debug)]
pub struct Laws(pub Vec<String>);

impl Laws {
    pub fn check(&mut self, ok: bool, law: impl FnOnce() -> String) {
        if !ok {
            self.0.push(law());
        }
    }

    pub fn result(self) -> Result<(), String> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(self.0.join(
                "
",
            ))
        }
    }
}

/// Standalone towers stand here, clear of the stand-in's start.
pub const SITE: Vec2 = Vec2::new(60.0, 60.0);

/// Fixed ticks a demolition scene runs after its hit (harness bound).
pub const SCENE_STEPS: u64 = 480;

/// A model D scene: the App, the tower root and its structure.
pub struct Scene {
    pub app: App,
    pub root: Entity,
    pub structure: Arc<Structure>,
}

/// The t30x2x2 tower (no facade) alone in a D App, its precompute landed.
pub fn tower_scene(setup: GameSetup, floors: u32, bays: (u32, u32)) -> Scene {
    let structure = tower(&setup, floors, bays, SITE);
    let mut app = open_d(setup, 1);
    let root = spawn_tower(&mut app, Arc::clone(&structure), 0);
    wait_precompute(&mut app, root);
    Scene {
        app,
        root,
        structure,
    }
}

/// The level-10 demolition: a hit at the tower axis whose radius covers the footprint takes every
/// level-10 column (and the slabs and columns it reaches), so the floors above leave as an island.
pub fn demolish_level(scene: &mut Scene, level: u32) {
    let at = level_point(&scene.structure, level);
    let r = footprint_radius(&scene.structure) + 0.5;
    let out = scene.structure.frame().rotation * Vec3::X;
    demolish(&mut scene.app, at, out, r);
}

/// What a watched scene saw, update by update.
#[derive(Default, Debug)]
pub struct Watch {
    pub laws: Vec<String>,
    /// Updates with a fragment decision and with an island commit.
    pub fragment_decisions: u32,
    pub island_commits: u32,
    /// Islands checked one update after their commit.
    pub islands_falling: u32,
}

/// Runs `steps` updates (one tick each) and checks after every update: visual conservation, mass
/// through entities, fragment latency (fragment blocks hidden and their pieces present in the
/// update of their decision; island blocks hidden in the update of their commit), and islands
/// without `GravityScale` that move down one update after their commit.
pub fn watch(scene: &mut Scene, steps_to_run: u64, every: impl FnMut(&mut App)) -> Watch {
    watch_until(scene, steps_to_run, every, |_| false)
}

/// [`watch`] that stops after the update in which `stop` holds.
pub fn watch_until(
    scene: &mut Scene,
    steps_to_run: u64,
    mut every: impl FnMut(&mut App),
    stop: impl Fn(&App) -> bool,
) -> Watch {
    let mut w = Watch::default();
    let mut laws = Laws::default();
    let mut seen_log = entries(&scene.app).len();
    let mut falling: Vec<Entity> = Vec::new();
    let id = stable_id(&scene.app, scene.root);
    // An island of the building committed before this watch (a scene watched in several parts):
    // the first island of this watch is then a later one, which may move any way.
    let earlier_island = entries(&scene.app)
        .iter()
        .any(|e| matches!(e, LogEntry::Island { building, .. } if *building == id));
    // The first commit step per piece collider (a hull's first sight in the world).
    let mut first_commit = std::collections::BTreeMap::new();
    // Fragment commits before this watch (a scene watched in several parts).
    let mut committed_at: std::collections::BTreeMap<u32, u64> = entries(&scene.app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Fragmented {
                step,
                building,
                block,
                ..
            } if *building == id => Some((*block, *step)),
            _ => None,
        })
        .collect();
    for _ in 0..steps_to_run {
        scene.app.update();
        every(&mut scene.app);
        let root = scene.root;
        if let Err(e) = check_vis(&mut scene.app, root) {
            laws.check(false, || e);
        }
        if let Err(e) = check_mass(&mut scene.app, root) {
            laws.check(false, || e);
        }
        for island in std::mem::take(&mut falling) {
            let world = scene.app.world();
            let v = world.get::<LinearVelocity>(island).map(|v| v.0);
            let held = world.get::<GravityScale>(island).is_some();
            // No island is held; the first (committed before any impact) moves down.
            let first = w.islands_falling == 0 && !earlier_island;
            laws.check(!held && (!first || v.is_some_and(|v| v.y < 0.0)), || {
                format!("{HOLD_LAW}: island {island:?} one update after its commit: velocity {v:?}, GravityScale present {held}")
            });
            w.islands_falling += 1;
        }
        let log = entries(&scene.app);
        let new = &log[seen_log..];
        seen_log = log.len();
        let mask = scene
            .app
            .world()
            .get::<StaticMask>(root)
            .map(|m| m.0.clone());
        let pieces: BTreeSet<u32> = {
            let world = scene.app.world_mut();
            world
                .query::<&FragmentBody>()
                .iter(world)
                .filter(|p| p.building == root)
                .map(|p| p.block)
                .collect()
        };
        let shown = |b: u32| mask.as_ref().is_none_or(|m| m[b as usize]);
        for law in pieces::check_native(
            &mut scene.app,
            root,
            id,
            new,
            &mut committed_at,
            &mut first_commit,
        ) {
            laws.check(false, || law);
        }
        for e in new {
            match e {
                LogEntry::Separated {
                    building,
                    fragments,
                    ..
                } if *building == id && !fragments.is_empty() => {
                    w.fragment_decisions += 1;
                    let late: Vec<u32> = fragments
                        .iter()
                        .copied()
                        .filter(|&b| shown(b) || !pieces.contains(&b))
                        .take(8)
                        .collect();
                    laws.check(late.is_empty(), || {
                        format!("{LAT_LAW}: step {}: fragment blocks not hidden or without pieces in their decision update: {late:?}", steps(&scene.app))
                    });
                }
                LogEntry::Island {
                    building, blocks, ..
                } if *building == id => {
                    w.island_commits += 1;
                    let late: Vec<u32> = blocks
                        .iter()
                        .copied()
                        .filter(|&b| shown(b))
                        .take(8)
                        .collect();
                    laws.check(late.is_empty(), || {
                        format!("{LAT_LAW}: step {}: island blocks still shown in their commit update: {late:?}", steps(&scene.app))
                    });
                    let world = scene.app.world_mut();
                    let dest = world
                        .query::<(Entity, &IslandRoot)>()
                        .iter(world)
                        .filter(|(_, i)| i.building == root)
                        .map(|(e, _)| e)
                        .max();
                    falling.extend(dest);
                }
                _ => {}
            }
        }
        if stop(&scene.app) {
            break;
        }
    }
    w.laws = laws.0;
    w
}

/// Every separated part ends in exactly one outcome, matched in log order to the earliest open part
/// with the same blocks (an island commit, a fragment commit of each of its blocks, or a revert),
/// no outcome is left without its part, the model D failures logged equal the plugin's
/// `DetachFailed` messages, and the counters agree.
pub fn check_detach(app: &App) -> Result<(), String> {
    struct Part {
        step: u64,
        blocks: Vec<u32>,
        fragments: bool,
        committed: BTreeSet<u32>,
        outcomes: u32,
    }
    let log = entries(app);
    let mut laws = Laws::default();
    let mut parts: Vec<Part> = Vec::new();
    let mut orphan_outcomes = 0u32;
    for e in &log {
        match e {
            LogEntry::Separated {
                step,
                islands,
                fragments,
                ..
            } => {
                for island in islands {
                    parts.push(Part {
                        step: *step,
                        blocks: island.clone(),
                        fragments: false,
                        committed: BTreeSet::new(),
                        outcomes: 0,
                    });
                }
                if !fragments.is_empty() {
                    parts.push(Part {
                        step: *step,
                        blocks: fragments.clone(),
                        fragments: true,
                        committed: BTreeSet::new(),
                        outcomes: 0,
                    });
                }
            }
            LogEntry::Island { blocks, .. } => {
                match parts
                    .iter_mut()
                    .find(|p| p.outcomes == 0 && !p.fragments && p.blocks == *blocks)
                {
                    Some(p) => p.outcomes += 1,
                    None => orphan_outcomes += 1,
                }
            }
            LogEntry::Reverted { blocks, .. } => {
                match parts
                    .iter_mut()
                    .find(|p| p.outcomes == 0 && p.committed.is_empty() && p.blocks == *blocks)
                {
                    Some(p) => p.outcomes += 1,
                    None => orphan_outcomes += 1,
                }
            }
            LogEntry::Fragmented { block, .. } => {
                match parts.iter_mut().find(|p| {
                    p.outcomes == 0
                        && p.fragments
                        && p.blocks.contains(block)
                        && !p.committed.contains(block)
                }) {
                    Some(p) => {
                        p.committed.insert(*block);
                        if p.committed.len() == p.blocks.len() {
                            p.outcomes += 1;
                        }
                    }
                    None => orphan_outcomes += 1,
                }
            }
            _ => {}
        }
    }
    for p in &parts {
        laws.check(p.outcomes == 1, || {
            format!(
                "{DETACH_LAW}: {} of step {} ({} blocks, {} committed) has {} outcomes",
                if p.fragments { "fragments" } else { "island" },
                p.step,
                p.blocks.len(),
                p.committed.len(),
                p.outcomes
            )
        });
    }
    laws.check(orphan_outcomes == 0, || {
        format!("{DETACH_LAW}: {orphan_outcomes} outcomes without a separated part")
    });
    let failed_log = log
        .iter()
        .filter(|e| matches!(e, LogEntry::Failed { .. }))
        .count();
    let failed_plugin = seen::<DetachFailed>(app).len();
    laws.check(failed_log == failed_plugin, || {
        format!("{DETACH_LAW}: {failed_log} failures logged, the plugin sent {failed_plugin}")
    });
    let s = stats(app);
    laws.check(
        s.detaches_queued as usize == parts.len()
            && s.detaches_queued == s.detaches_committed + s.detaches_failed,
        || {
            format!(
                "{DETACH_LAW}: {} parts separated, counters queued {} committed {} failed {}",
                parts.len(),
                s.detaches_queued,
                s.detaches_committed,
                s.detaches_failed
            )
        },
    );
    laws.result()
}

pub const GRAVITY_DUE_LAW: &str = "a gravity slice is taken at its fixed due step";

/// `GRAVITY_DUE_LAW` over every recorded slice: taken at its due step, due at least `slice_ticks`
/// after its start (later when its lane was busy), and every slice the counters saw recorded.
pub fn check_gravity_due(app: &App) -> Result<(), String> {
    use game::destruction::stress::{StressSetup, StressSlices};
    let Some(slices) = app.world().get_resource::<StressSlices>() else {
        return Err(format!(
            "{GRAVITY_DUE_LAW}: GATE broken: no StressSlices record"
        ));
    };
    let ticks = u64::from(app.world().resource::<StressSetup>().0.slice_ticks);
    let mut laws = Laws::default();
    for s in &slices.0 {
        laws.check(s.step == s.due && s.due >= s.started + ticks, || {
            format!(
                "{GRAVITY_DUE_LAW}: slice of building {} started at {} due {} (at least {}) taken at {}",
                s.building,
                s.started,
                s.due,
                s.started + ticks,
                s.step
            )
        });
    }
    let counted = stats(app).slices;
    laws.check(slices.0.len() as u64 == counted, || {
        format!(
            "{GRAVITY_DUE_LAW}: {} slices recorded, the counters saw {counted}",
            slices.0.len()
        )
    });
    laws.result()
}

/// The end-of-scene laws: detach outcomes, no welds, complete steps, gravity slices at their due
/// step, no plugin failure besides the detach failures the scene forced (`forced` of them).
pub fn check_end(app: &mut App, forced: usize) -> Vec<String> {
    let mut laws = Laws::default();
    for r in [
        check_detach(app),
        check_no_welds(app),
        check_steps(app),
        check_gravity_due(app),
    ] {
        if let Err(e) = r {
            laws.check(false, || e);
        }
    }
    let other: Vec<String> = failures(app)
        .into_iter()
        .filter(|f| !f.starts_with("DetachFailed"))
        .collect();
    laws.check(other.is_empty(), || format!("plugin failures: {other:?}"));
    let detach = seen::<DetachFailed>(app).len();
    laws.check(detach == forced, || {
        format!("{DETACH_LAW}: {detach} DetachFailed, the scene forced {forced}")
    });
    laws.0
}

/// Whether the root has a model D detach in flight (a part separated and not yet committed).
pub fn in_flight(app: &App, root: Entity) -> bool {
    stress(app, root).is_some_and(|s| {
        s.detaches.iter().any(|op| {
            op.islands.iter().any(|i| !i.done) || op.fragments.as_ref().is_some_and(|f| !f.done)
        })
    })
}

/// Whether the root has a body (spawned and created).
pub fn has_body(app: &mut App, e: Entity) -> bool {
    body_of(app, e).is_some()
}

/// Updates until `done` or `cap` steps; panics (GATE broken) if it never gets there.
pub fn run_or_broken(app: &mut App, cap: u64, what: &str, done: impl Fn(&App) -> bool) {
    assert!(
        run_until(app, cap, done),
        "GATE broken: {what} not reached in {cap} steps (at step {})",
        steps(app)
    );
}
