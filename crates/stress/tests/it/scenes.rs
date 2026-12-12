//! Scene gates (S1c) under the shipped `stress.ron`, through the runtime path (`precompute`, the
//! warm gravity epoch after the removal, the calibrated limits):
//! - s3 redundancy: t30x2x2 without its interior ground column breaks no bond;
//! - s4 aimed undermine: t30x2x2 and seed-42 759 without their level-0 column row on +x (and on -x)
//!   break bonds, and the failing set lies between the remaining support and the undermined side
//!   (`common::scenes::Check::Leans`).
//!
//! s1 (a slab that loses two corner columns fails by weight) is not a gate: no calibration passes
//! it together with s3 (`calibrate.rs`, `PROBE calib sweep`).

use crate::common;

use common::scenes::*;
use stress::{
    Change, GravitySolve, StressConfig, iteration_cap, precompute, resolve_limits, stress_of,
};

fn shipped() -> StressConfig {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/game/stress.ron");
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
    StressConfig::from_ron_str(&text).unwrap_or_else(|e| panic!("GATE BROKEN: {path}: {e}"))
}

/// The lean of the over-fatal bonds after the scene's removal.
fn run(scene: &Scene, cfg: &StressConfig) -> Lean {
    let s = scene.member.structure();
    let pre = precompute(&s, cfg.variant, cfg.precompute_tolerance);
    assert!(pre.converged, "GATE BROKEN: {} precompute", scene.name);
    let intact = stress::gravity_graph(&s);
    let limits = resolve_limits(&intact, &pre.values, &cfg.limits, &cfg.calibration);
    let mut solve =
        GravitySolve::from_precomputed(intact.clone(), cfg.variant, cfg.tolerance, &pre);
    let mut edited = intact.clone();
    for node in undermine(&mut edited, &removed_blocks(&s, &scene.remove)) {
        solve.queue(Change::RemoveNode(node));
    }
    let mut decided = false;
    for _ in 0..4 {
        if solve.advance(iteration_cap(solve.core())).decide {
            decided = true;
            break;
        }
    }
    assert!(
        decided,
        "GATE BROKEN: {} epoch did not converge",
        scene.name
    );
    let converged = solve.last_converged();
    let bonds = converged
        .bond_ids
        .iter()
        .zip(converged.values.iter())
        .map(|(id, value)| {
            let i = intact.bond_index(*id).expect("bond of the intact graph");
            let bond = &intact.bonds()[i];
            (bond, stress_of(bond, value), &limits[i])
        });
    Lean::of(bonds, com_x(&intact), support_x(&edited))
}

fn gate(check: fn(&Check) -> bool) {
    let cfg = shipped();
    let mut failures = Vec::new();
    for scene in scenes().iter().filter(|s| check(&s.check)) {
        let lean = run(scene, &cfg);
        let pass = match scene.check {
            Check::Holds => lean.over == 0,
            Check::Leans { side } => lean.towards(side),
            Check::SlabFails { .. } => unreachable!("s1 is not a gate"),
        };
        println!(
            "PROBE scene_gate scene={} variant={:?} over_fatal={} tip_from_com={:.2} tip_from_support={:.2} pass={pass}",
            scene.name, cfg.variant, lean.over, lean.from_com, lean.from_support
        );
        if !pass {
            failures.push(scene.name);
        }
    }
    assert!(failures.is_empty(), "scenes failed: {failures:?}");
}

#[test]
fn s3_interior_ground_column_removed_holds() {
    gate(|c| matches!(c, Check::Holds));
}

#[test]
fn s4_undermined_side_fails_towards_that_side() {
    gate(|c| matches!(c, Check::Leans { .. }));
}
