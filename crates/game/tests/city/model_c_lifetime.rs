//! Debris lifetime gates of model C (TASK-027), headless, release:
//! - L1 kill plane: on the t30x1x1 level-0 island scene (shipped push, rest merge off) two zone
//!   bodies without a weld are moved under the kill plane and off the ground square; within two
//!   updates both are gone, logged `Killed` with their blocks, the books balance, nothing orphaned.
//! - L2 rest merge corpus (shipped lifetime, k = 1): a two-floor tower woken whole (welded to the
//!   ground only), t30x1x1 level 0 and level 2 with the shipped push (zones and islands), and the
//!   first facade zone of a 4-floor tower (welded to its building). Every body that no live weld
//!   ties to its building becomes rubble, at its native pose of the merge tick; no tied body
//!   merges; the books, the record and the world agree; nothing orphaned; nothing under the
//!   ground allowances.
//! - L3 four collapse hits in a row on the seed-42 city with a cap that fits two hits: every hit is
//!   accepted (no `Refused { Cap | Islands }`) once the earlier debris rests, every target wakes;
//!   killed blocks were out of the volume by the world on their step; then the city is reloaded over
//!   its rubble and no destruction entity or extra body is left.
//! - Rubble despawn: a collapsed tower whose rubble has a body is despawned; no destruction entity is
//!   left, the native world holds the fixed bodies only.
//! - Idle rule: a rested facade zone welded to its building stays dynamic while its root welds are
//!   withheld (forced: a real op wakes the zone in its first `Prepare` and ends a tick later).
//! - A1 hold drop: while a second op runs over a building, the first zone's bodies are held at
//!   `GravityScale(0)`: they drop at most 4 mm (7.2 mm without the hold).
//! - A2 refusal paths: a hit that reaches no block is `Refused { Empty }`; an island recheck after
//!   a failed island detach, with no island room left, is `Refused { Islands }`.
//! - No-move rest rule: a free zone body driven open loop to stay awake in place (+-0.1 m/s by step
//!   parity) never sleeps `rest_seconds` in a row and merges within `still_steps + 2` steps.
//!
//! Determinism with rubble: `tests/city/model_c_determinism.rs`. Sabotage:
//! `tests/model_c_lifetime_sabotage.rs`.
//! Run: `cargo test -p game --release --test city model_c_lifetime:: -- --nocapture`, then
//! `grep -o "GATE .*"`.

use crate::model_c_gates;

use model_c_gates::lifetime_ops::{idle_guard, rubble_despawn};
use model_c_gates::lifetime_scenes::{
    HoldDrop, L1, L1Sabotage, L2Member, L3, a2_empty, a2_islands, hold_drop, l1, l2, l3,
};
use model_c_gates::lifetime_still::{StillSabotage, rested_by_no_move};
use model_c_gates::scenes::profile;

#[test]
fn l1_kill_plane() {
    let r: L1 = l1(L1Sabotage::None).unwrap_or_else(|e| panic!("L1:\n{e}"));
    println!(
        "GATE kill_plane profile={} blocks={:?} killed_total={} updates={}",
        profile(),
        r.blocks,
        r.killed_total,
        r.updates
    );
}

#[test]
fn l2_rest_merge_corpus() {
    for m in L2Member::ALL {
        let r = l2(m, None).unwrap_or_else(|e| panic!("L2 {m:?}:\n{e}"));
        println!("GATE rest_merge profile={} member={m:?} {r}", profile());
    }
}

#[test]
fn l3_city_hits_in_a_row() {
    let r: L3 = l3(None).unwrap_or_else(|e| panic!("L3:\n{e}"));
    println!("GATE city_hits profile={} {r}", profile());
}

#[test]
fn rubble_despawn_leaves_nothing() {
    let r = rubble_despawn(false).unwrap_or_else(|e| {
        panic!(
            "rubble despawn:
{e}"
        )
    });
    println!("GATE rubble_despawn profile={} {r}", profile());
}

#[test]
fn rested_tied_zone_stays_while_root_welds_withheld() {
    let r = idle_guard().unwrap_or_else(|e| {
        panic!(
            "idle guard:
{e}"
        )
    });
    println!("GATE idle_guard profile={} {r}", profile());
}

#[test]
fn a1_held_zone_drop() {
    let r: HoldDrop = hold_drop(false).unwrap_or_else(|e| panic!("A1:\n{e}"));
    println!("GATE hold_drop profile={} {r:?}", profile());
}

#[test]
fn a2_empty_hit_is_refused() {
    let r = a2_empty().unwrap_or_else(|e| panic!("A2 Empty:\n{e}"));
    println!("GATE refused_empty profile={} {r}", profile());
}

#[test]
fn a2_island_recheck_is_refused() {
    let r = a2_islands().unwrap_or_else(|e| panic!("A2 Islands:\n{e}"));
    println!("GATE refused_islands profile={} {r}", profile());
}

#[test]
fn rested_by_no_move_while_awake() {
    let r = rested_by_no_move(StillSabotage::None).unwrap_or_else(|e| {
        panic!(
            "no-move rest:
{e}"
        )
    });
    println!("GATE rested_by_no_move profile={} {r}", profile());
}
