//! Sabotage of the debris lifetime gates (`tests/city/model_c_lifetime.rs`): each test perturbs the
//! world or a resource (never the code or a verdict) and asserts that the named law of
//! `tests/model_c_gates/lifetime.rs` goes red.
//!
//! Run: `cargo test -p game --release --test model_c_lifetime_sabotage`

mod common;
mod model_c_gates;

use model_c_gates::lifetime::{
    ANCHOR_LAW, BOOKKEEPING_LAW, HOLD_DROP_LAW, KILL_LAW, ORPHAN_LAW, POSE_LAW, REST_LAW, STATE_LAW,
};
use model_c_gates::lifetime_ops::rubble_despawn;
use model_c_gates::lifetime_scenes::{
    L1Sabotage, L2Member, L2Sabotage, hold_drop, l1, l2, l3, orphan_by_despawn,
};
use model_c_gates::lifetime_still::{StillSabotage, rested_by_no_move};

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

/// `kill_depth` 1e6 m: the body moved 15 m under the ground survives.
#[test]
fn deep_kill_plane_breaks_l1() {
    red(l1(L1Sabotage::Depth), KILL_LAW, None);
}

/// A 100 km ground square: the body moved off the square survives.
#[test]
fn wide_ground_square_breaks_l1() {
    red(l1(L1Sabotage::Square), KILL_LAW, None);
}

/// The live ground square 40 m wider after the bodies left it: the code keeps the body 1 m off the
/// shipped square, the witness's snapshot sees it out and unkilled.
#[test]
fn a_kill_square_wider_than_the_snapshot_breaks_the_witness() {
    red(
        l1(L1Sabotage::Square40),
        KILL_LAW,
        Some("seen out of the volume were not killed"),
    );
}

/// `rest_seconds` and `still_seconds` 1e9 s: nothing merges.
#[test]
fn no_rest_merge_breaks_l2() {
    red(
        l2(L2Member::WholeTower, Some(L2Sabotage::RestOff)),
        REST_LAW,
        None,
    );
}

/// `rest_seconds` and `still_seconds` 1e9 s on the city: the earlier debris never leaves room, a
/// hit is refused.
#[test]
fn no_rest_merge_breaks_l3() {
    red(l3(Some(1e9)), REST_LAW, Some("Cap"));
}

/// One rubble child despawned after the merges.
#[test]
fn a_lost_rubble_block_breaks_the_books() {
    red(
        l2(L2Member::WholeTower, Some(L2Sabotage::DespawnRubbleBlock)),
        BOOKKEEPING_LAW,
        None,
    );
}

/// A stray zone body for a rubble block: the record and the world disagree.
#[test]
fn a_stray_zone_block_breaks_the_state() {
    red(
        l2(L2Member::WholeTower, Some(L2Sabotage::StrayZoneBlock)),
        STATE_LAW,
        Some(BOOKKEEPING_LAW),
    );
}

/// The record forgets its rubble root before the building is despawned: the rubble outlives it.
#[test]
fn forgotten_rubble_breaks_the_despawn() {
    red(rubble_despawn(true), ORPHAN_LAW, None);
}

/// A welded zone body despawned directly: its welds are orphaned.
#[test]
fn a_despawned_welded_body_breaks_the_orphan_law() {
    red(orphan_by_despawn(), ORPHAN_LAW, None);
}

/// The bodies due to merge moved 5 mm before `Advance`: the rubble is not where the bodies were.
#[test]
fn moved_due_bodies_break_the_pose() {
    red(
        l2(L2Member::WholeTower, Some(L2Sabotage::OffsetDueBodies)),
        POSE_LAW,
        None,
    );
}

/// The facade zone's welds to the root despawned (the record keeps them): the world says the
/// rested zone is free, the code keeps it dynamic.
#[test]
fn despawned_root_welds_break_the_anchor() {
    red(
        l2(L2Member::FacadeZone, Some(L2Sabotage::DespawnRootWelds)),
        ANCHOR_LAW,
        None,
    );
}

/// Gravity back on the held bodies every tick: the first zone drops during the second op.
#[test]
fn unheld_bodies_break_the_hold_drop() {
    red(hold_drop(true), HOLD_DROP_LAW, None);
}

/// The driven body drifts (+v, +v, -v): it leaves `still_m` every few dozen ticks and never merges.
#[test]
fn a_drifting_body_breaks_the_no_move_rest() {
    red(
        rested_by_no_move(StillSabotage::Drift),
        REST_LAW,
        Some("not rubble"),
    );
}

/// `still_seconds` 1e9 s: the awake body never rests.
#[test]
fn no_still_rule_breaks_the_no_move_rest() {
    red(rested_by_no_move(StillSabotage::StillOff), REST_LAW, None);
}
