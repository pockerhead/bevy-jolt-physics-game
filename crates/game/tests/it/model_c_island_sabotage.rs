//! Sabotage of the island gates (`tests/it/model_c_island.rs`, debris bound in
//! `tests/it/model_c_debris.rs`): each test perturbs the world (never the code or a verdict) and
//! asserts that the named law of `tests/model_c_gates/island.rs` goes red.
//!
//! Run: `cargo test -p game --release --test it model_c_island_sabotage::`

use crate::common;
use crate::model_c_gates;

use bevy::prelude::*;
use common::c_setup;
use common::model_c::{damage, log, rest_off};
use game::destruction::{
    BlockHome, DestructionWeld, IslandDrop, IslandRoot, LogEntry, Op, ZoneBlock,
};
use model_c_gates::QUIET_LAW;
use model_c_gates::island::{
    CORPUS, FALL_LAW, HOLD_LAW, ISLAND_LAW, STAND_LAW, check_island_fall, check_island_stands,
    island_scene, without_bond_islands,
};
use oxijolt_bevy::{BreakableJoint, GravityScale, Mass};
use std::collections::BTreeSet;

/// The shipped setup with the rest merge off: the island laws read the island bodies at the end.
fn setup() -> game::config::GameSetup {
    rest_off(c_setup())
}

fn red<T: std::fmt::Debug>(result: Result<T, String>, law: &str, also: Option<&str>) {
    match result {
        Err(e) => {
            assert!(e.contains(law), "expected {law:?} red, got:\n{e}");
            let line = e.lines().find(|l| l.contains(law)).unwrap_or_default();
            println!("SABOTAGE red {law:?}: {line}");
            if let Some(also) = also {
                assert!(e.contains(also), "expected {also:?} in:\n{e}");
            }
        }
        Ok(report) => panic!("sabotage stayed green on {law:?}: {report:?}"),
    }
}

/// The island bodies and the zone bodies lose their gravity again after the ops finished: the
/// islands never fall. The zone bodies too, because a zone body that hangs only on an island is
/// no longer pushed and its weight alone would pull the island down.
#[test]
fn gravity_off_on_the_island_after_the_finish_breaks_the_fall() {
    let mut done = false;
    let mut sc = island_scene(setup(), CORPUS[0], true, 1, None, |app, root| {
        let idle = damage(app, root).is_some_and(|d| d.op.is_none() && d.hits.is_empty());
        if done || !idle {
            return;
        }
        let world = app.world_mut();
        let islands: Vec<Entity> = world
            .query_filtered::<Entity, With<IslandRoot>>()
            .iter(world)
            .collect();
        let zones: Vec<Entity> = world
            .query_filtered::<Entity, With<ZoneBlock>>()
            .iter(world)
            .collect();
        for e in islands.iter().chain(&zones) {
            world.entity_mut(*e).insert(GravityScale(0.0));
        }
        done = !islands.is_empty();
    });
    assert!(done, "GATE BROKEN: no island to hold");
    red(check_island_fall(&mut sc), FALL_LAW, None);
}

/// The first clamped island's destination of the batch gets its unclamped block-mass sum before
/// its detach is admitted: the plugin refuses that body (`DetachFailed`), that island stays in the
/// compound, the other islands of the batch commit. In the update of the failure the building is
/// consistent: no op, nothing withheld or held, no zone body left without gravity, the failed
/// destination gone and its blocks still static (a later break retries), every other island
/// committed.
#[test]
fn an_unclamped_island_mass_breaks_g3() {
    let member = CORPUS[0];
    let mut sabotaged: Option<(IslandDrop, Vec<IslandDrop>)> = None;
    let mut aborted: Option<Result<(), String>> = None;
    let mut sc = island_scene(setup(), member, true, 1, None, |app, root| {
        if let Some((failed, others)) = &sabotaged {
            if aborted.is_none()
                && log(app)
                    .iter()
                    .any(|e| matches!(e, LogEntry::Failed { .. }))
            {
                aborted = Some(after_abort(app, root, failed, others));
            }
            return;
        }
        let Some(Op::DropIslands { drops, .. }) = damage(app, root).and_then(|d| d.op.clone())
        else {
            return;
        };
        let max = f64::from(oxijolt_bevy::oxijolt::limits::MAX_MASS);
        let Some(i) = drops.iter().position(|d| d.mass_sum > max) else {
            panic!("GATE BROKEN: no island of the member is clamped");
        };
        app.world_mut()
            .entity_mut(drops[i].dest)
            .insert(Mass(drops[i].mass_sum as f32));
        let mut others = drops;
        let failed = others.remove(i);
        sabotaged = Some((failed, others));
    });
    assert!(sabotaged.is_some(), "GATE BROKEN: no island op seen");
    let aborted = aborted.expect("GATE BROKEN: no Failed entry after the sabotage");
    aborted.unwrap_or_else(|e| panic!("inconsistent building after the abort: {e}"));
    red(check_island_fall(&mut sc), QUIET_LAW, Some("DetachFailed"));
}

/// The building's state in the update of a failed island detach: `failed` stays static, `others`
/// committed.
fn after_abort(
    app: &mut App,
    root: Entity,
    failed: &IslandDrop,
    others: &[IslandDrop],
) -> Result<(), String> {
    let d = damage(app, root).expect("damage").clone();
    let world = app.world_mut();
    let unheld_zone = world
        .query::<(&ZoneBlock, Option<&GravityScale>)>()
        .iter(world)
        .filter(|(z, g)| z.building == root && g.is_some_and(|g| g.0 == 0.0))
        .count();
    let islands = world
        .query::<&IslandRoot>()
        .iter(world)
        .filter(|i| i.building == root)
        .count();
    let failed_static = failed
        .blocks
        .iter()
        .all(|&b| d.home[b as usize] == BlockHome::Static);
    let failed_dest = world.get_entity(failed.dest).is_ok();
    let uncommitted = others
        .iter()
        .filter(|o| {
            o.blocks
                .iter()
                .any(|&b| d.home[b as usize] != BlockHome::Island(o.dest))
        })
        .count();
    let ok = d.op.is_none()
        && d.pending_islands.is_empty()
        && d.withheld.is_empty()
        && d.held.is_empty()
        && unheld_zone == 0
        && islands == others.len()
        && failed_static
        && !failed_dest
        && uncommitted == 0;
    if ok {
        Ok(())
    } else {
        Err(format!(
            "op {:?}, {} pending islands, {} withheld, {} held, {unheld_zone} zone bodies at gravity 0, \
             {islands} island bodies (want {}), failed island static {failed_static}, failed \
             destination alive {failed_dest}, {uncommitted} other islands not committed",
            d.op,
            d.pending_islands.len(),
            d.withheld.len(),
            d.held.len(),
            others.len()
        ))
    }
}

/// One extra static bond broken in the damage state after the wake started: the island check after
/// the push's weld breaks cuts a part off that the oracle keeps grounded.
#[test]
fn an_extra_broken_bond_breaks_the_island_oracle() {
    let member = CORPUS[1];
    let mut done = false;
    let mut sc = island_scene(setup(), member, true, 1, None, |app, root| {
        if done {
            return;
        }
        let Some(Op::Wake { .. }) = damage(app, root).and_then(|d| d.op.clone()) else {
            return;
        };
        let d = damage(app, root).expect("damage");
        let structure = app
            .world()
            .get::<game::destruction::DestructibleStructure>(root)
            .expect("GATE BROKEN: no structure")
            .structure
            .clone();
        let zone: Vec<u32> = (0u32..)
            .zip(&d.home)
            .filter(|(_, h)| **h != BlockHome::Static)
            .map(|(b, _)| b)
            .collect();
        let (zone, pending) = match d.op.clone() {
            Some(Op::Wake { blocks, .. }) => (blocks, d.pending_islands.len()),
            _ => (zone, 0),
        };
        let bond = without_bond_islands(&structure, &zone, pending)
            .expect("GATE BROKEN: no bond cuts a static part off");
        app.world_mut()
            .get_mut::<game::destruction::BuildingDamage>(root)
            .expect("damage")
            .state
            .break_bond(bond);
        done = true;
    });
    assert!(done, "GATE BROKEN: no wake seen");
    red(check_island_fall(&mut sc), ISLAND_LAW, None);
}

/// Every island destination loses its `GravityScale(0)` before its detach reaches the plugin: the
/// island bodies are created with gravity and no weld, and drop off their rest poses before the
/// building's ops finish.
#[test]
fn an_unheld_island_destination_breaks_the_hold() {
    let mut seen = BTreeSet::new();
    let mut sc = island_scene(setup(), CORPUS[1], false, 1, None, |app, root| {
        let Some(Op::DropIslands { drops, .. }) = damage(app, root).and_then(|d| d.op.clone())
        else {
            return;
        };
        for drop in drops {
            if seen.insert(drop.dest) {
                app.world_mut()
                    .entity_mut(drop.dest)
                    .remove::<GravityScale>();
            }
        }
    });
    assert!(!seen.is_empty(), "GATE BROKEN: no island op seen");
    red(check_island_stands(&mut sc), HOLD_LAW, None);
}

/// Every armed weld of the building gets a hundredth of its force limit once the zone arms: the
/// island's weight breaks the welds that hold it.
#[test]
fn weak_island_welds_break_the_stand() {
    let mut done = false;
    let mut sc = island_scene(setup(), CORPUS[1], false, 1, None, |app, root| {
        let armed = damage(app, root)
            .is_some_and(|d| d.zones.first().is_some_and(|z| z.armed_at.is_some()));
        if done || !armed {
            return;
        }
        let world = app.world_mut();
        let weak: Vec<(Entity, BreakableJoint)> = world
            .query::<(Entity, &DestructionWeld, &BreakableJoint)>()
            .iter(world)
            .filter(|(_, w, _)| w.building == root)
            .map(|(e, _, b)| {
                let mut b = *b;
                b.max_force *= 0.01;
                (e, b)
            })
            .collect();
        for (e, b) in &weak {
            world.entity_mut(*e).insert(*b);
        }
        done = !weak.is_empty();
    });
    assert!(done, "GATE BROKEN: no armed weld seen");
    red(check_island_stands(&mut sc), STAND_LAW, None);
}
