//! Island gates of model C (TASK-024), headless, release, synthetic towers (city compounds off):
//! - G3 island fall: a hit on the axis of a 30- or 40-floor tower (radius = footprint radius +
//!   0.5 m, shipped push) wakes the zone, and every static part it cuts off the ground leaves the
//!   compound as one dynamic body: exactly the oracle's static-only ungrounded components, one
//!   `Island` entry and one native dynamic body each, with the sum of its block masses clamped at
//!   `MAX_MASS` (the corpus has clamped and unclamped islands); the blocks are partitioned over the
//!   compound, the zone bodies and the islands, masses summing to the structure's; the largest
//!   island falls at least one floor and is settled 40 s after the arming; nothing on the ground
//!   square goes below its allowance; no plugin failure, no incomplete step, ownership consistent,
//!   the break record equals `JointBroken`; every island was held at its rest pose (block centroid
//!   within 0.1 mm) until the building's ops finished.
//! - G3b island stands: the same hits with no push: the islands are logged and dynamic, no weld
//!   breaks and no island moves more than 0.1 m in 40 s (the welds hold the island's weight with
//!   their x5 static margin).
//!
//! Sabotage: `tests/it/model_c_island_sabotage.rs`.
//! Run: `cargo test -p game --release --test it model_c_island:: -- --nocapture`, then
//! `grep -o "GATE .*"`.

use crate::model_c_gates;

use model_c_gates::island::{
    CORPUS, IslandReport, Member, check_island_fall, check_island_stands, shipped_island_scene,
};
use model_c_gates::scenes::profile;

fn line(kind: &str, m: Member, r: &IslandReport, armed: u64) {
    println!(
        "GATE {kind} profile={} member={} level={} zone={} islands={:?} fell_or_drift_m={:.3} \
         breaks={} island_low={:.3} zone_low={:.3} held_m={:.2e} killed={} armed_step={armed}",
        profile(),
        m.name,
        m.level,
        r.zone,
        r.islands,
        r.fell_m,
        r.breaks,
        r.island_low,
        r.zone_low,
        r.held_m,
        r.killed
    );
}

#[test]
fn g3_island_fall() {
    let mut clamped = (false, false);
    for m in CORPUS {
        let mut sc = shipped_island_scene(m, true);
        assert!(
            !sc.oracle.islands.is_empty(),
            "GATE BROKEN: {} level {}: the hit severs nothing",
            m.name,
            m.level
        );
        let r = check_island_fall(&mut sc)
            .unwrap_or_else(|e| panic!("G3 {} level {}:\n{e}", m.name, m.level));
        for &(_, _, c) in &r.islands {
            if c {
                clamped.0 = true;
            } else {
                clamped.1 = true;
            }
        }
        line("island_fall", m, &r, sc.armed_at);
    }
    assert!(
        clamped.0 && clamped.1,
        "GATE BROKEN: the corpus needs clamped and unclamped islands: {clamped:?}"
    );
}

#[test]
fn g3b_island_stands_without_push() {
    for m in CORPUS {
        let mut sc = shipped_island_scene(m, false);
        let r = check_island_stands(&mut sc)
            .unwrap_or_else(|e| panic!("G3b {} level {}:\n{e}", m.name, m.level));
        line("island_stands", m, &r, sc.armed_at);
    }
}
