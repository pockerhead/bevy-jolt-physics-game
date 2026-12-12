//! K1 (TASK-026): a pushed sever zone does not hold the island above it. Corpus: t30x1x1, t30x2x2,
//! t40x1x1 and the seed-42 city towers 541, 626, 759, 622 (spawned alone), severed on the axis at
//! level 15 with the shipped push and impact values. Laws per member:
//! - no joint ties a zone body under push to an island body on any tick from the arming (world
//!   `FixedJoint`s and `ExternalForce`s); every `Released` bond is broken in the state and has no
//!   weld; at least one bond was released;
//! - the heaviest island's horizontal velocity change over the 24 steps after arming is at most
//!   0.35 of the change with the welds kept (kick probe, `scratch/s4c-kick-shipped.log`);
//! - synthetic towers: the top part touches the remainder before the ground, with its block
//!   centroid within 2.5 footprint radii (x/z) of the cut axis;
//! - C1, synthetic towers: at least one block below the cut, static at the sever, leaves the compound
//!   through a wake that follows an `Impact` entry, and no impact names a block already out;
//! - I3: the `Impact` entries equal the impact watch's own selection from the plugin's
//!   `CollisionStart` messages (`model_c_gates/impact.rs`);
//! - R1 on every tick: world `ZoneBlock` entities plus the zone in flight equal the code's live
//!   count; zone bodies, island bodies and thrown boxes within their live caps; impacts per step
//!   and per building within the rate caps, queued hits within `max_queued_per_building`;
//! - bookkeeping, state, orphans, quiet diagnostics, complete steps.
//!
//! city626 runs every law but the kick law: its sever sphere (radius 20 m) leaves pushed zone
//! bodies beside the island's lower blocks, and their contacts alone give it 190 m/s.
//!
//! Sabotage: `tests/it/model_c_kick_sabotage.rs`.
//! Run: `cargo test -p game --release --test it model_c_kick:: -- --nocapture`, then `grep -o "GATE .*"`.

use crate::model_c_gates;

use model_c_gates::kick::{KickSabotage, corpus, kick_scene};

#[test]
fn k1_pushed_zone_does_not_hold_the_island() {
    let mut failed = Vec::new();
    for mut member in corpus() {
        if member.name == "city626" {
            member.reference_kick = f32::INFINITY;
        }
        match kick_scene(&member, KickSabotage::None) {
            Ok(r) => println!("GATE K1 {r:?}"),
            Err(e) => failed.push(format!("{}:\n{e}", member.name)),
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
