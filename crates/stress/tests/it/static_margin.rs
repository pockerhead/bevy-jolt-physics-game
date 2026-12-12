//! Static margin gate (S1b): an intact building solved through the runtime path
//! (`stress::precompute`: `f32`, pruning, cold to `precompute_tolerance`) has no bond over its
//! elastic limit under the shipped `stress.ron`. The corpus holds the synthetic t10x2x2 and t30x2x2
//! and the seed-42 buildings that hold a kind/mode maximum of the calibration (`stress.ron`
//! comments, S1c): 626, 440, 509 (ground), 698, 1195, 542 (vertical), 697, 168 (lateral), 142
//! (attachment).

use crate::common;

use common::*;
use stress::{Mode, StressConfig, precompute, resolve_limits, stress_of};

fn shipped() -> StressConfig {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/game/stress.ron");
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
    StressConfig::from_ron_str(&text).unwrap_or_else(|e| panic!("GATE BROKEN: {path}: {e}"))
}

const CORPUS: [Member; 11] = [
    t(10, 2),
    t(30, 2),
    Member::Seed42(626),
    Member::Seed42(440),
    Member::Seed42(509),
    Member::Seed42(698),
    Member::Seed42(1195),
    Member::Seed42(542),
    Member::Seed42(697),
    Member::Seed42(168),
    Member::Seed42(142),
];

#[test]
fn intact_buildings_stay_under_the_elastic_limits() {
    let cfg = shipped();
    let mut failures = Vec::new();
    for member in CORPUS {
        let s = member.structure();
        let pre = precompute(&s, cfg.variant, cfg.precompute_tolerance);
        assert!(pre.converged, "GATE BROKEN: {} precompute", member.name());
        let graph = stress::gravity_graph(&s);
        let limits = resolve_limits(&graph, &pre.values, &cfg.limits, &cfg.calibration);
        let (mut worst, mut over) = (0.0f64, 0);
        for ((bond, value), l) in graph.bonds().iter().zip(pre.values.iter()).zip(&limits) {
            let st = stress_of(bond, value);
            for m in Mode::ALL {
                worst = worst.max(st.get(m) / l.get(m).elastic);
            }
            over += usize::from(l.over_elastic(&st));
        }
        println!(
            "PROBE static_margin member={} bonds={} iterations={} max_stress/elastic={worst:.4} over={over}",
            member.name(),
            graph.bonds().len(),
            pre.iterations
        );
        if over > 0 {
            failures.push(format!(
                "{}: {over} bonds over elastic, worst {worst:.4}",
                member.name()
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:?}");
}
