//! Sabotage tests of the breakable-building gates (`tests/building.rs`): each perturbs the input
//! and asserts the named law goes red.
//!
//! Run: `cargo test -p game --release --test building_sabotage -- --nocapture`

mod building_gates;
mod common;

use bevy::prelude::*;
use building_gates::{
    CollapseOptions, IntactSabotage, check_collapse, check_intact, check_ownership, check_spawn,
    gate_setup, pile_collapse,
};
use common::building::{INTACT_CORPUS, Member};
use common::c_setup;
use game::proving_ground::building::BuildingBlock;

// ---- gate 1: spawn mapping ----------------------------------------------------------------------

#[test]
fn sabotage_unrotated_blocks_break_the_pose_law() {
    let setup = gate_setup(&c_setup(), INTACT_CORPUS[6]);
    let err = check_spawn(setup, |world| {
        for mut t in world
            .query_filtered::<&mut Transform, With<BuildingBlock>>()
            .iter_mut(world)
        {
            t.rotation = Quat::IDENTITY;
        }
    })
    .err()
    .expect("identity rotations on a 30° tower must be red");
    assert!(err.contains("pose:"), "pose law not red:\n{err}");
}

// ---- gate 2: ownership --------------------------------------------------------------------------

#[test]
fn sabotage_blocks_only_clear_leaves_orphans() {
    let err = check_ownership(&c_setup(), true).expect_err("a clear without the welds must be red");
    assert!(err.contains("BuildingBond entities left"), "{err}");
    assert!(err.contains("JointOrphaned"), "{err}");
}

// ---- gate 3: intact corpus ----------------------------------------------------------------------

/// The cheapest member armed by the timeout (its welds are evaluated right after arming).
const SABOTAGE_MEMBER: Member = INTACT_CORPUS[3]; // t10x1x1

fn intact_sabotage(sabotage: IntactSabotage) -> String {
    check_intact(SABOTAGE_MEMBER, sabotage)
        .err()
        .unwrap_or_else(|| panic!("{sabotage:?} must be red"))
}

#[test]
fn sabotage_tiny_limits_break_the_intact_building() {
    let err = intact_sabotage(IntactSabotage::TinyLimits);
    assert!(err.contains("welds broke"), "{err}");
}

#[test]
fn sabotage_zero_force_is_rejected() {
    let err = intact_sabotage(IntactSabotage::ZeroForce);
    assert!(err.contains("BreakableJointRejected"), "{err}");
}

#[test]
fn sabotage_missing_welds_fail_visited_and_sag() {
    let err = intact_sabotage(IntactSabotage::NoWelds);
    assert!(err.contains("breakables_visited"), "{err}");
    assert!(err.contains("sag"), "{err}");
}

// ---- gate 4: collapse corpus --------------------------------------------------------------------

/// The cheapest falling member (it sleeps before the trigger).
const COLLAPSE_SABOTAGE_MEMBER: Member = INTACT_CORPUS[2]; // t5x3x3

#[test]
fn sabotage_unbreakable_welds_fail_min_breaks() {
    let base = c_setup();
    let o = CollapseOptions {
        unbreakable: true,
        ..Default::default()
    };
    let err = check_collapse(&base, gate_setup(&base, COLLAPSE_SABOTAGE_MEMBER), o)
        .expect_err("infinite limits must be red");
    assert!(err.contains("welds broke after the trigger"), "{err}");
}

#[test]
fn sabotage_small_contact_capacity_drops_contacts() {
    let base = c_setup();
    let mut setup = gate_setup(&base, COLLAPSE_SABOTAGE_MEMBER);
    setup.physics.max_contact_constraints = 256;
    let err = check_collapse(&base, setup, CollapseOptions::default())
        .expect_err("256 contact constraints must be red");
    assert!(err.contains("incomplete steps"), "{err}");
}

#[test]
fn sabotage_late_removal_fails_the_wake_law() {
    let base = c_setup();
    let o = CollapseOptions {
        late_removal: true,
        ..Default::default()
    };
    let err = check_collapse(&base, gate_setup(&base, COLLAPSE_SABOTAGE_MEMBER), o)
        .expect_err("a removal WAKE_STEPS late must be red");
    assert!(err.contains("not awake within"), "{err}");
}

#[test]
fn sabotage_sunk_column_fails_the_ground_law() {
    let base = c_setup();
    let o = CollapseOptions {
        sink_column: true,
        ..Default::default()
    };
    let err = check_collapse(&base, gate_setup(&base, COLLAPSE_SABOTAGE_MEMBER), o)
        .expect_err("a column 2 m under the ground must be red");
    assert!(err.contains("under the bound"), "{err}");
}

// ---- gate 5: half capacity ----------------------------------------------------------------------

/// A quarter of both buffers (3072 contacts) is under the measured need beside the pile (incomplete
/// at 5632, `probe_contact_capacity_pile`).
#[test]
fn sabotage_quarter_capacity_drops_contacts_beside_the_pile() {
    let err = pile_collapse(4).expect_err("a quarter of the capacity must be red");
    assert!(err.contains("incomplete steps"), "{err}");
}
