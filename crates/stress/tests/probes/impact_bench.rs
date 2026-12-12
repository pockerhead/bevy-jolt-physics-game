//! Impact-solve kernel bench (`#[ignore]`, release): the shipped impact solve (variant, tolerance,
//! iteration cap from `assets/game/stress.ron`) of one lateral point load on the k-hop subgraph of
//! a free and an anchored hit of seed-42 building 756, timed over repeats (whole solve, the
//! `Solver::new` setup, and per iteration without it). Each row carries an
//! FNV-1a hash of the solution's bits: a change to the solver that must keep its results (a pure
//! speed-up) leaves every hash equal.
//!
//! `cargo test -p stress --release --test probes impact_bench:: -- --ignored --nocapture`, extract
//! `grep -o "PROBE .*"`. Env: `STRESS_BENCH_REPEATS` (default 200).

use crate::common;

use common::*;
use glam::DVec3;
use std::time::Instant;
use stress::{ImpactClass, LoadKey, LoadSource, Solver, Start, StressConfig, StressGraph};
use structure::BlockKind;

fn shipped() -> StressConfig {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/game/stress.ron");
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
    StressConfig::from_ron_str(&text).unwrap_or_else(|e| panic!("GATE BROKEN: {path}: {e}"))
}

fn fnv1a(bits: impl Iterator<Item = u64>) -> u64 {
    bits.fold(0xcbf2_9ce4_8422_2325, |h, b| {
        b.to_le_bytes()
            .iter()
            .fold(h, |h, &x| (h ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3))
    })
}

#[test]
#[ignore = "probe: release, seconds"]
fn impact_kernel() {
    let cfg = shipped();
    let repeats: u32 = std::env::var("STRESS_BENCH_REPEATS")
        .ok()
        .map_or(200, |v| v.parse().expect("repeats"));
    let s = Member::Seed42(756).structure();
    let full = gravity_graph(&s);
    let gone = vec![false; s.blocks().len()];
    let bare = StressGraph::build(&s, &s.intact_state(), &gone);
    for (kind, level) in [(BlockKind::Column, 10), (BlockKind::Column, 0)] {
        let hit = node_of(&s, &full, kind, level);
        let class = full.impact_class(hit);
        let anchored = class == ImpactClass::Anchored;
        let hops = if anchored {
            cfg.impact.anchored_hops
        } else {
            cfg.impact.free_hops
        };
        let mut sub = bare.subgraph(&[hit], hops, anchored);
        let node = sub.node_of_block(full.block_of_node(hit)).unwrap();
        let com = sub.nodes()[node as usize].com;
        sub.set_load(
            LoadKey {
                node,
                source: LoadSource::Transient(0),
            },
            DVec3::new(2.0e5, 0.0, 5.0e4),
            DVec3::ZERO,
            com + DVec3::new(0.1, 0.2, 0.0),
        );
        let mut times = Vec::new();
        let mut setup = Vec::new();
        let mut first = None;
        for _ in 0..repeats {
            let t = Instant::now();
            let mut solver = Solver::<f32>::new(&sub, cfg.impact.variant);
            setup.push(t.elapsed().as_secs_f64() * 1e3);
            let report = solver.solve(
                &sub,
                Start::Cold,
                cfg.impact.max_iterations,
                cfg.impact.tolerance,
            );
            times.push(t.elapsed().as_secs_f64() * 1e3);
            let hash = fnv1a(
                solver
                    .impulses_f64()
                    .iter()
                    .flat_map(|v| v.iter().map(|x| x.to_bits())),
            );
            let row = (report.iterations, report.converged, hash);
            assert_eq!(*first.get_or_insert(row), row, "a repeat changed the solve");
        }
        times.sort_by(f64::total_cmp);
        setup.sort_by(f64::total_cmp);
        let (iterations, converged, hash) = first.unwrap();
        println!(
            "PROBE impact_kernel hit={kind:?}@{level} class={class:?} hops={hops} nodes={} bonds={} iterations={iterations} converged={converged} ms_p50={:.3} ms_min={:.3} new_ms_p50={:.3} us_per_iteration={:.1} hash={hash:016x}",
            sub.node_count(),
            sub.bonds().len(),
            times[times.len() / 2],
            times[0],
            setup[setup.len() / 2],
            (times[times.len() / 2] - setup[setup.len() / 2]) * 1e3 / f64::from(iterations.max(1)),
        );
    }
}
