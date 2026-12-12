//! Impact gates (TASK-026), shipped config unless stated, standalone buildings at `SITE`:
//! - I1: the shipped thrown ball (mass, radius, speed), launched at the level-2 -Z facade of
//!   t10x1x1, t30x2x2, the 10-floor 3x3 tower and the seed-42 city tower 541: a box contact over
//!   `min_impulse` and `min_speed` is seen; an `Impact` names its block at its step; the first
//!   `Wake` contains the block and equals the oracle zone of the radius rule (from a snapshot of
//!   the loaded config); the logged push direction points along the throw; no impact from a box
//!   contact in its guard window.
//! - I2: the same corpus at `below_speed` (j ~ 0.4 `min_impulse`): the ball touches the building,
//!   every estimate is at most `min_impulse`, no `Impact`, no `Wake`, every block static.
//! - Guard: the box spawned 0.5 m inside the t10x1x1 facade at the shipped speed: an over-threshold
//!   contact inside the guard window is seen, and no impact comes from one. Guard next: the box
//!   spawned 0.75 ticks of flight out: its over-threshold contact is in the step after its first, and
//!   no impact comes from it (the oracle's window is its own literal: a code window of the spawn step
//!   alone is red).
//! - I5: a 1e6 kg box resting on the t10x2x2 roof, threshold 5e4 N·s; a debug hit (no push) wakes
//!   a level-2 facade zone and republishes the compound: the box gets an estimated start over the
//!   threshold (j = m·g·dt), and the speed floor keeps it from becoming an impact: no `Impact`, the
//!   debug wake is the only one, the roof stays static.
//! - R1 flood: 32 throws over 8 updates at t10x3x3 (cooldown 0, `max_live` 8): live zone count
//!   equals the world on every tick, caps and rates hold, at least one box evicted and one impact
//!   dropped by a cap.
//!
//! - Box kill: a thrown box leaving the city square sideways, and one falling under the kill plane
//!   off the physical ground (square widened), is removed on the step a witness sees it out of the
//!   volume, not earlier; a box thrown inwards stays; no orphan.
//!
//! Every scene also runs I3 (the `Impact` entries equal the watch's own selection), bookkeeping,
//! state, orphans (thrown boxes tracked) and quiet diagnostics. C1, I3 and R1 on the cascade are
//! in `tests/it/model_c_kick.rs`.
//!
//! Sabotage: `tests/it/model_c_impact_sabotage.rs`.
//! Run: `cargo test -p game --release --test it model_c_impact:: -- --nocapture`, then `grep -o "GATE .*"`.

use crate::common;
use crate::model_c_gates;

use common::c_setup;
use model_c_gates::impact_scenes::{
    BoxKill, BoxKillSabotage, FloodSabotage, Shot, ShotSabotage, below_speed, box_kill_scene,
    corpus, flood_scene, resting_scene, throw_scene,
};

fn run_corpus(shot: Shot, speed: f32) {
    let mut failed = Vec::new();
    for member in corpus() {
        match throw_scene(&member, shot, speed, ShotSabotage::None) {
            Ok(r) => println!("GATE {shot:?} {r:?}"),
            Err(e) => failed.push(format!("{}:\n{e}", member.name)),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
fn i1_thrown_box_wakes_the_impact_zone() {
    run_corpus(Shot::Wake, c_setup().proving_ground.throw.speed);
}

#[test]
fn i2_slow_box_wakes_nothing() {
    run_corpus(Shot::Below, below_speed(&c_setup()));
}

#[test]
fn guard_window_makes_no_impact() {
    let member = corpus().into_iter().next().expect("t10x1x1");
    let speed = c_setup().proving_ground.throw.speed;
    match throw_scene(&member, Shot::Guard, speed, ShotSabotage::None) {
        Ok(r) => println!("GATE guard {r:?}"),
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn guard_window_covers_the_next_step() {
    let member = corpus().into_iter().next().expect("t10x1x1");
    let speed = c_setup().proving_ground.throw.speed;
    match throw_scene(&member, Shot::GuardNext, speed, ShotSabotage::None) {
        Ok(r) => println!("GATE guard next {r:?}"),
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn i5_resting_impactor_makes_no_impact() {
    match resting_scene(None) {
        Ok(r) => println!("GATE I5 {r:?}"),
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn r1_caps_hold_under_a_flood() {
    match flood_scene(FloodSabotage::None) {
        Ok(r) => println!("GATE R1 {r:?}"),
        Err(e) => panic!("{e}"),
    }
}

#[test]
fn thrown_boxes_leave_with_the_volume() {
    for kind in [BoxKill::Square, BoxKill::Depth] {
        match box_kill_scene(kind, BoxKillSabotage::None) {
            Ok(r) => println!("GATE box kill {r}"),
            Err(e) => panic!("{e}"),
        }
    }
}
