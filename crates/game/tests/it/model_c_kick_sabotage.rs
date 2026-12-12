//! Sabotage of K1 / C1 (`tests/it/model_c_kick.rs`), world perturbations only:
//! - a plain `FixedJoint` re-ties the two bodies of every released bond in the tick of its release:
//!   the pushed zone holds the island and kicks it, the kick law and the release law go red;
//! - every island body loses `CollisionEventsEnabled` every tick: the top's landing makes no
//!   impact, the cascade law goes red (on every synthetic member);
//! - `CompoundBlock` removed from every child of t30x1x1 before the sever: the code finds no hit
//!   block, the watch resolves it through `CompoundBlocks`, the impact record law (I3) goes red.
//!
//! Run: `cargo test -p game --release --test it model_c_kick_sabotage:: -- --nocapture`

use crate::model_c_gates;

use model_c_gates::impact::IMPACT_RECORD_LAW;
use model_c_gates::kick::{CASCADE_LAW, KICK_LAW, KickSabotage, RELEASE_LAW, corpus, kick_scene};

#[test]
fn kept_welds_break_k1() {
    let member = corpus().into_iter().next().expect("t30x1x1");
    match kick_scene(&member, KickSabotage::KeepWelds) {
        Err(e) => {
            assert!(e.contains(KICK_LAW), "expected {KICK_LAW:?} red, got:\n{e}");
            assert!(
                e.contains(RELEASE_LAW),
                "expected {RELEASE_LAW:?} red, got:\n{e}"
            );
            for line in e
                .lines()
                .filter(|l| l.contains(KICK_LAW) || l.contains(RELEASE_LAW))
            {
                println!("SABOTAGE red: {line}");
            }
        }
        Ok(r) => panic!("sabotage stayed green: {r:?}"),
    }
}

#[test]
fn muted_islands_break_c1() {
    for member in corpus().into_iter().filter(|m| m.lands) {
        match kick_scene(&member, KickSabotage::MuteIslands) {
            Err(e) => {
                assert!(
                    e.contains(CASCADE_LAW),
                    "{}: expected {CASCADE_LAW:?} red, got:
{e}",
                    member.name
                );
                let line = e
                    .lines()
                    .find(|l| l.contains(CASCADE_LAW))
                    .unwrap_or_default();
                println!("SABOTAGE red {}: {line}", member.name);
            }
            Ok(r) => panic!("sabotage stayed green: {r:?}"),
        }
    }
}

#[test]
fn stripped_blocks_break_i3() {
    let member = corpus().into_iter().next().expect("t30x1x1");
    match kick_scene(&member, KickSabotage::StripBlocks) {
        Err(e) => {
            assert!(
                e.contains(IMPACT_RECORD_LAW),
                "expected {IMPACT_RECORD_LAW:?} red, got:
{e}"
            );
            let line = e
                .lines()
                .find(|l| l.contains(IMPACT_RECORD_LAW))
                .unwrap_or_default();
            println!("SABOTAGE red: {line}");
        }
        Ok(r) => panic!("sabotage stayed green: {r:?}"),
    }
}
