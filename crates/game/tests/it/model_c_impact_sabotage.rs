//! Sabotage of the impact gates (`tests/it/model_c_impact.rs`), code inputs only; each asserts the
//! law it breaks:
//! - I1: `CompoundBlock` removed from the target's children before the throw: the code finds no hit
//!   block, the watch resolves it through `CompoundBlocks`: the impact record law and the impact
//!   law go red;
//! - I1: the live `impact.max_radius` set to `min_radius` (the watch keeps its snapshot; the
//!   shipped ball's zone is clamped at `max_radius`): the zone law goes red;
//! - I2: the I2 scene at the I1 speed: the no-wake law goes red;
//! - I5: `impact.min_speed` 0.01: the resting box's republish start becomes an impact, the floor
//!   law goes red;
//! - R1: a stray `ZoneBlock` with a body (live count law), the live `max_destruction_bodies`
//!   lowered below the world's zone bodies (cap law), the live `throw.max_live` lowered below the
//!   live boxes (cap law);
//! - orphans: `ThrownBox` removed from the live box (its body stays): the orphan law goes red;
//! - box kill: the live city `ground_size` widened by 40 m after the witness took its snapshot: the
//!   box kill law goes red.
//!
//! The guard window and the push sign are laws in code: their sabotages are hand mutations of
//! `src/destruction/impact.rs`, not tests here.
//! Run: `cargo test -p game --release --test it model_c_impact_sabotage:: -- --nocapture`

use crate::model_c_gates;

use model_c_gates::impact::{CAP_LAW, IMPACT_RECORD_LAW, LIVE_LAW};
use model_c_gates::impact_scenes::{
    BOX_KILL_LAW, BoxKill, BoxKillSabotage, FLOOR_LAW, FloodSabotage, IMPACT_LAW, NO_WAKE_LAW,
    Shot, ShotSabotage, ZONE_LAW, box_kill_scene, corpus, flood_scene, resting_scene, throw_scene,
};
use model_c_gates::lifetime::ORPHAN_LAW;

fn red<T: std::fmt::Debug>(name: &str, got: Result<T, String>, laws: &[&str]) {
    match got {
        Err(e) => {
            for law in laws {
                assert!(e.contains(law), "{name}: expected {law:?} red, got:\n{e}");
                let line = e.lines().find(|l| l.contains(law)).unwrap_or_default();
                println!("SABOTAGE red {name}: {line}");
            }
        }
        Ok(r) => panic!("{name}: sabotage stayed green: {r:?}"),
    }
}

/// The shipped throw speed, as the I1 gate throws.
fn speed() -> f32 {
    crate::common::c_setup().proving_ground.throw.speed
}

fn t10x1x1() -> model_c_gates::impact_scenes::Member {
    corpus().into_iter().next().expect("t10x1x1")
}

#[test]
fn stripped_blocks_break_i1() {
    red(
        "strip",
        throw_scene(&t10x1x1(), Shot::Wake, speed(), ShotSabotage::StripBlocks),
        &[IMPACT_RECORD_LAW, IMPACT_LAW],
    );
}

#[test]
fn live_max_radius_breaks_i1() {
    red(
        "radius",
        throw_scene(&t10x1x1(), Shot::Wake, speed(), ShotSabotage::NarrowRadius),
        &[ZONE_LAW],
    );
}

#[test]
fn fast_box_breaks_i2() {
    red(
        "fast",
        throw_scene(&t10x1x1(), Shot::Below, speed(), ShotSabotage::None),
        &[NO_WAKE_LAW],
    );
}

#[test]
fn low_floor_breaks_i5() {
    red("floor", resting_scene(Some(0.01)), &[FLOOR_LAW]);
}

#[test]
fn stray_zone_body_breaks_r1() {
    red("stray", flood_scene(FloodSabotage::StrayZone), &[LIVE_LAW]);
}

#[test]
fn lowered_body_cap_breaks_r1() {
    red(
        "body cap",
        flood_scene(FloodSabotage::LowerBodyCap),
        &[CAP_LAW],
    );
}

#[test]
fn lowered_throw_cap_breaks_r1() {
    red(
        "throw cap",
        flood_scene(FloodSabotage::LowerThrowCap),
        &[CAP_LAW],
    );
}

#[test]
fn untracked_thrown_box_breaks_orphans() {
    red(
        "untrack",
        throw_scene(&t10x1x1(), Shot::Wake, speed(), ShotSabotage::UntrackBox),
        &[ORPHAN_LAW],
    );
}

#[test]
fn wider_square_breaks_box_kill() {
    red(
        "box kill square",
        box_kill_scene(BoxKill::Square, BoxKillSabotage::WiderSquare),
        &[BOX_KILL_LAW],
    );
}
