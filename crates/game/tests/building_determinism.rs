//! Determinism gate of the breakable building: the sequence of weld breaks (step, bond, force and
//! torque bits) of the shipped building's triggered collapse is the same for 1 and 3 Jolt workers,
//! the single-threaded job system, and 1, 2 or 4 fixed ticks per update. The spawn and the trigger
//! happen after fixed steps, so every variant sees the same inputs at the same step.
//!
//! Run: `cargo test -p game --release --test building_determinism -- --nocapture`

mod common;

use bevy::prelude::*;
use common::building::{BuildingScene, SHIPPED, member_setup, roof_slabs};
use common::{c_setup, steps};
use game::physics::Jobs;
use game::proving_ground::building::{BuildingAction, BuildingBond, ProvingBuilding};
use oxijolt_bevy::{FixedJoint, JointSolverOverrides};

/// The spawn is applied after this step (a multiple of 1, 2 and 4, past the warm-up).
const SPAWN_AFTER_STEP: u64 = 8;
/// The trigger is applied after this step: the shipped building never sleeps (10-floor facade
/// tower, TASK-021 probe), so it is the no-sleep rule's 6 s after creation, rounded up to a
/// multiple of 4.
const DET_TRIGGER_STEP: u64 = 392;
/// Steps run after the trigger: 15 s.
const AFTER_TRIGGER: u64 = 960;

/// One break: step, bond, force bits, torque bits.
type Break = (u64, u32, u32, u32);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Sabotage {
    None,
    /// The weld entities are respawned in reverse bond order before their `Prepare` (native
    /// constraint ids reverse, so the solver and break-pass order change).
    ReversedWelds,
    /// One roof block is moved 1 mm before its `Prepare`.
    MovedRoofBlock,
}

/// Runs updates until `steps` reaches `target - k`, so the next update ends at `target`.
fn run_to(scene: &mut BuildingScene, target: u64) {
    let k = u64::from(scene.k);
    assert!(
        steps(&scene.app) + k <= target,
        "GATE BROKEN: step {} already past {target} - {k}",
        steps(&scene.app)
    );
    while steps(&scene.app) + k < target {
        scene.update();
    }
    assert_eq!(
        steps(&scene.app) + k,
        target,
        "GATE BROKEN: {target} is not reachable in chunks of {k}"
    );
}

fn reverse_welds(world: &mut World) {
    let mut live = world
        .resource_mut::<ProvingBuilding>()
        .live
        .take()
        .expect("GATE BROKEN: no live building");
    let mut parts: Vec<(BuildingBond, FixedJoint, Option<JointSolverOverrides>)> = live
        .bonds
        .iter()
        .map(|&e| {
            let entity = world.entity(e);
            (
                *entity.get::<BuildingBond>().expect("bond"),
                entity.get::<FixedJoint>().expect("weld").clone(),
                entity.get::<JointSolverOverrides>().cloned(),
            )
        })
        .collect();
    for &e in &live.bonds {
        world.despawn(e);
    }
    parts.reverse();
    for (bond, joint, solver) in parts {
        let mut entity = world.spawn((bond, joint));
        if let Some(solver) = solver {
            entity.insert(solver);
        }
        live.bonds[bond.index as usize] = entity.id();
    }
    world.resource_mut::<ProvingBuilding>().live = Some(live);
}

fn move_roof_block(world: &mut World) {
    let live = world
        .resource::<ProvingBuilding>()
        .live
        .clone()
        .expect("GATE BROKEN: no live building");
    let block = live.blocks[roof_slabs(&live)[0]];
    world
        .get_mut::<Transform>(block)
        .expect("GATE BROKEN: block without Transform")
        .translation
        .x += 0.001;
}

/// The break sequence of the shipped building with `jobs` and `k` ticks per update.
fn break_sequence(jobs: Jobs, k: u32, sabotage: Sabotage) -> Vec<Break> {
    let base = c_setup();
    let mut setup = member_setup(&base, SHIPPED);
    setup.physics.jobs = jobs;
    let mut scene = BuildingScene::empty(setup, k);
    run_to(&mut scene, SPAWN_AFTER_STEP);
    scene.spawn_building_with(|world| match sabotage {
        Sabotage::None => {}
        Sabotage::ReversedWelds => reverse_welds(world),
        Sabotage::MovedRoofBlock => move_roof_block(world),
    });
    run_to(&mut scene, DET_TRIGGER_STEP);
    scene.act(BuildingAction::Collapse);
    assert_eq!(
        steps(&scene.app),
        DET_TRIGGER_STEP,
        "GATE BROKEN: trigger step"
    );
    while steps(&scene.app) < DET_TRIGGER_STEP + AFTER_TRIGGER {
        scene.update();
    }
    if let Some(mismatch) = scene.break_record_mismatch() {
        panic!("{mismatch}");
    }
    let live = scene.live();
    assert!(
        !live.removed.is_empty(),
        "GATE BROKEN: the trigger removed nothing"
    );
    live.broken
        .iter()
        .map(|b| (b.step, b.bond, b.force.to_bits(), b.torque.to_bits()))
        .collect()
}

fn first_difference(a: &[Break], b: &[Break]) -> String {
    let i = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    format!(
        "lengths {} / {}, first difference at {i}: {:?} / {:?}",
        a.len(),
        b.len(),
        a.get(i),
        b.get(i)
    )
}

#[test]
fn break_sequence_is_equal_across_workers_and_chunking() {
    let reference = break_sequence(Jobs::JoltPool { workers: 3 }, 1, Sabotage::None);
    assert!(!reference.is_empty(), "GATE BROKEN: no weld broke");
    println!(
        "GATE determinism breaks={} first={:?} last={:?}",
        reference.len(),
        reference.first(),
        reference.last()
    );
    let variants = [
        ("JoltPool(1) k1", Jobs::JoltPool { workers: 1 }, 1),
        ("SingleThreaded k1", Jobs::SingleThreaded, 1),
        ("JoltPool(3) k2", Jobs::JoltPool { workers: 3 }, 2),
        ("JoltPool(3) k4", Jobs::JoltPool { workers: 3 }, 4),
    ];
    for (name, jobs, k) in variants {
        let got = break_sequence(jobs, k, Sabotage::None);
        assert!(
            got == reference,
            "{name} differs from JoltPool(3) k1: {}",
            first_difference(&got, &reference)
        );
    }
}

#[test]
fn sabotage_input_changes_alter_the_sequence() {
    let reference = break_sequence(Jobs::JoltPool { workers: 3 }, 1, Sabotage::None);
    assert!(!reference.is_empty(), "GATE BROKEN: no weld broke");
    for sabotage in [Sabotage::ReversedWelds, Sabotage::MovedRoofBlock] {
        let got = break_sequence(Jobs::JoltPool { workers: 3 }, 1, sabotage);
        println!(
            "GATE determinism_sabotage {sabotage:?} equal={} {}",
            got == reference,
            first_difference(&got, &reference)
        );
        assert!(got != reference, "{sabotage:?} left the sequence equal");
    }
}
