//! The sparse direct gravity solve (S1d): its laws, the cascade gate on the undermine scenes, and
//! the `#[ignore]` probes behind the solver choice (release, `--nocapture`, `grep -o "PROBE .*"`).
//!
//! Laws (debug):
//! - `direct_matches_the_cgnr_reference`: the direct solution equals the `f64` CGNR solution of the
//!   same metric solved to 1e-10, anchored and with a free component, in both metrics;
//! - `symbolic_is_kept_while_bonds_only_go`: a graph that only lost bonds keeps its symbolic
//!   factorization and solves to the fresh graph's solution; a node removal builds a new one.
//!
//! Gate (release): `undermine_cascades_agree_with_the_reference`: every epoch of the s4 undermine
//! cascades (t30x2x2 and seed-42 759, +x) until terminal agrees with an `f64` CGNR reference.

use crate::common;

use common::cascade::{Cascade, agreement, cascade};
use common::scenes::ground_row;
use common::*;
use std::time::Instant;
use stress::{
    DirectSolver, GravitySolve, Solver, Start, StressConfig, StressGraph, Variant, iteration_cap,
};

fn shipped() -> StressConfig {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/game/stress.ron");
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
    StressConfig::from_ron_str(&text).unwrap_or_else(|e| panic!("GATE BROKEN: {path}: {e}"))
}

/// `elastic_margin = 1 + 2 × warm_bound` (S1b): the runtime error bound the limits allow for.
fn warm_bound(cfg: &StressConfig) -> f64 {
    (cfg.calibration.elastic_margin - 1.0) / 2.0
}

/// The CGNR variant whose `f64` solve is the reference of a metric.
fn cg_reference(stiffness: bool) -> Variant {
    if stiffness {
        Variant::StiffnessBlockJacobi
    } else {
        Variant::BlastJacobi
    }
}

/// `f64` CGNR cold solve to `tolerance` with a cap of `cap_factor × max(nodes, bonds)`:
/// `(values, iterations, converged, ms)`.
fn cgnr_f64(
    graph: &StressGraph,
    variant: Variant,
    tolerance: f64,
    cap_factor: usize,
) -> (Vec<[f64; 6]>, u32, bool, f64) {
    let t0 = Instant::now();
    let mut solver = Solver::<f64>::new(graph, variant);
    let cap = (cap_factor * graph.bonds().len().max(graph.node_count())) as u32;
    let report = solver.solve(graph, Start::Cold, cap, tolerance);
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    (
        solver.impulses_f64(),
        report.iterations,
        report.converged,
        ms,
    )
}

fn direct_f64(graph: &StressGraph, stiffness: bool) -> Vec<[f64; 6]> {
    let mut solver = DirectSolver::new(stiffness);
    solver.solve(graph);
    solver.impulses_f64().to_vec()
}

/// `max` that keeps a NaN.
fn worst(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// Largest bond force and moment difference over the largest of `reference`, on the bonds of
/// grounded components (`grounded_only`) or on all.
fn difference(
    graph: &StressGraph,
    values: &[[f64; 6]],
    reference: &[[f64; 6]],
    grounded_only: bool,
) -> (f64, f64) {
    let anchors: Vec<u32> = graph
        .bonds()
        .iter()
        .filter(|b| b.b.is_none())
        .map(|b| b.a)
        .collect();
    let hops = graph.hops(&anchors);
    let (mut ml, mut ma, mut el, mut ea) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for ((bond, v), r) in graph.bonds().iter().zip(values).zip(reference) {
        if grounded_only && hops[bond.a as usize] == u32::MAX {
            continue;
        }
        ml = worst(ml, lin(r).length());
        ma = worst(ma, ang(r).length());
        el = worst(el, (lin(v) - lin(r)).length());
        ea = worst(ea, (ang(v) - ang(r)).length());
    }
    (
        el / ml.max(f64::MIN_POSITIVE),
        ea / ma.max(f64::MIN_POSITIVE),
    )
}

/// The members of the direct laws: intact, without a level-0 corner column, and with a free
/// component (the top above level `floors / 2` cut off by removing that level's columns, kept in
/// the graph).
fn law_graphs() -> Vec<(String, StressGraph)> {
    let mut out = Vec::new();
    for member in [t(10, 2), t(30, 2), Member::Seed42(541)] {
        let s = member.structure();
        let intact = gravity_graph(&s);
        let mut corner = intact.clone();
        corner.remove_node(
            corner
                .node_of_block(grid_column(&s, 0, 0, 0))
                .expect("GATE BROKEN: corner column"),
        );
        let level = s.blocks().iter().map(|b| b.level).max().unwrap_or(0) / 2;
        let mut free = intact.clone();
        for (i, b) in s.blocks().iter().enumerate() {
            if b.kind == structure::BlockKind::Column && b.level == level {
                free.remove_node(free.node_of_block(i as u32).expect("column"));
            }
        }
        out.push((format!("{}_intact", member.name()), intact));
        out.push((format!("{}_corner", member.name()), corner));
        out.push((format!("{}_free", member.name()), free));
    }
    out
}

#[test]
fn direct_matches_the_cgnr_reference() {
    let mut failures = Vec::new();
    for (name, graph) in law_graphs() {
        for stiffness in [true, false] {
            let direct = direct_f64(&graph, stiffness);
            let (reference, iterations, converged, _) =
                cgnr_f64(&graph, cg_reference(stiffness), 1e-10, 200);
            assert!(
                converged,
                "GATE BROKEN: {name} reference did not converge in {iterations}"
            );
            let (el, ea) = difference(&graph, &direct, &reference, false);
            println!(
                "PROBE direct_law member={name} stiffness={stiffness} lin_err={el:.2e} ang_err={ea:.2e} reference_it={iterations}"
            );
            if el > 1e-6 || ea > 1e-6 {
                failures.push(format!("{name} stiffness={stiffness}: {el:.2e} / {ea:.2e}"));
            }
        }
    }
    assert!(failures.is_empty(), "direct != reference: {failures:?}");
}

#[test]
fn symbolic_is_kept_while_bonds_only_go() {
    let s = t(30, 2).structure();
    let mut graph = gravity_graph(&s);
    let mut solver = DirectSolver::new(true);
    assert!(solver.solve(&graph).symbolic, "the first solve builds one");
    // Bonds only: every bond of two slabs but one (the slabs stay connected).
    for level in [3, 12] {
        let slab = bay_slab(&s, level, 0, 0);
        for &(_, bond) in &s.neighbours(slab)[1..] {
            graph.remove_bond(bond);
        }
    }
    let report = solver.solve(&graph);
    assert!(
        !report.symbolic,
        "bond removals keep the symbolic factorization"
    );
    let kept = solver.impulses_f64().to_vec();
    let fresh = direct_f64(&graph, true);
    let (el, ea) = difference(&graph, &kept, &fresh, false);
    println!(
        "PROBE direct_symbolic lin_err={el:.2e} ang_err={ea:.2e} residual={:.2e} refined={:.2e}",
        report.residual, report.refined_residual
    );
    assert!(el < 1e-9 && ea < 1e-9, "kept {el:.2e} / {ea:.2e}");
    // A node removal builds a new one.
    let node = graph
        .node_of_block(grid_column(&s, 7, 1, 1))
        .expect("GATE BROKEN: column");
    graph.remove_node(node);
    assert!(solver.solve(&graph).symbolic, "a node removal rebuilds");
}

/// The s4 undermine cascades of the gate: `(name, member, side)`.
fn undermine_members() -> Vec<(&'static str, Member, f64)> {
    vec![
        ("t30x2x2_+x", t(30, 2), 1.0),
        ("s42b759_+x", Member::Seed42(759), 1.0),
    ]
}

/// Reference tolerance of the cascade gate (`s1d_reference` probe: CGNR at 1e-10 and 1e-12 agree
/// with the direct solve to 1e-6 on every epoch of the S3a failure).
const CASCADE_REFERENCE_TOLERANCE: f64 = 1e-10;

/// Checks every epoch of `c` against the `f64` CGNR reference; prints one line per epoch.
fn check_cascade(name: &str, c: &Cascade, bound: f64, stiffness: bool) -> Vec<String> {
    let mut failures = Vec::new();
    for e in c.epochs.iter().skip(1) {
        let (reference, iterations, converged, ref_ms) = cgnr_f64(
            &e.graph,
            cg_reference(stiffness),
            CASCADE_REFERENCE_TOLERANCE,
            400,
        );
        assert!(
            converged,
            "GATE BROKEN: {name} epoch {} reference did not converge in {iterations}",
            e.epoch
        );
        let a = agreement(e, &reference, c, bound);
        println!(
            "PROBE direct_cascade member={name} epoch={} bonds={} breaks={} unconfirmed={} missed={} force_error={:.2e} moment_error={:.2e} solve_ms={:.1} iterations={} reference_it={iterations} reference_ms={ref_ms:.0} direct={:?}",
            e.epoch,
            e.graph.bonds().len(),
            e.broken.len(),
            a.unconfirmed,
            a.missed,
            a.force_error,
            a.moment_error,
            e.ms,
            e.iterations,
            e.direct
        );
        if a.unconfirmed > 0 || a.missed > 0 || a.force_error > bound || a.moment_error > bound {
            failures.push(format!(
                "{name} epoch {}: unconfirmed {} missed {} force {:.4} moment {:.4}",
                e.epoch, a.unconfirmed, a.missed, a.force_error, a.moment_error
            ));
        }
    }
    failures
}

#[test]
fn undermine_cascades_agree_with_the_reference() {
    let cfg = shipped();
    let bound = warm_bound(&cfg);
    let mut failures = Vec::new();
    for (name, member, side) in undermine_members() {
        let s = member.structure();
        let c = cascade(
            &s,
            &cfg,
            cfg.variant,
            cfg.tolerance,
            &ground_row(&s, side),
            48,
        );
        assert!(
            c.terminal,
            "GATE BROKEN: {name} cascade did not end in 48 epochs"
        );
        let breaks: usize = c.epochs.iter().map(|e| e.broken.len()).sum();
        assert!(
            c.epochs.len() > 2 && breaks > 0,
            "GATE BROKEN: {name} undermine broke nothing past its first epoch"
        );
        println!(
            "PROBE direct_cascade_summary member={name} variant={:?} epochs={} breaks={breaks} precompute_ms={:.0}",
            cfg.variant,
            c.epochs.len(),
            c.precompute_ms
        );
        failures.extend(check_cascade(
            name,
            &c,
            bound,
            cfg.variant.stiffness_weighted(),
        ));
    }
    assert!(failures.is_empty(), "epochs disagree: {failures:#?}");
}

/// S1d reference check on the S3a failure: the cascade of t30x2x2 (+x) under the S1c variant
/// (`StiffnessBlockJacobi`, tolerance 3e-6); per epoch the direct solve of the epoch's full graph
/// against CGNR `f64` at 1e-6 .. 1e-12, and the decided values against the direct solve.
#[test]
#[ignore = "release probe: S1d reference"]
fn s1d_reference() {
    let cfg = shipped();
    for (name, member, side) in undermine_members() {
        let s = member.structure();
        let c = cascade(
            &s,
            &cfg,
            Variant::StiffnessBlockJacobi,
            3e-6,
            &ground_row(&s, side),
            48,
        );
        println!(
            "PROBE s1d_reference member={name} variant=StiffnessBlockJacobi epochs={} terminal={}",
            c.epochs.len(),
            c.terminal
        );
        for e in c.epochs.iter().skip(1) {
            let direct = direct_f64(&e.graph, true);
            let decided: Vec<[f64; 6]> = e.values.iter().map(|v| v.to_array()).collect();
            let (dl, da) = difference(&e.graph, &decided, &direct, true);
            let mut line = format!(
                "PROBE s1d_reference member={name} epoch={} bonds={} breaks={} decided_vs_direct_lin={dl:.2e} ang={da:.2e} decided_it={} decided_ms={:.0}",
                e.epoch,
                e.graph.bonds().len(),
                e.broken.len(),
                e.iterations,
                e.ms
            );
            for tol in [1e-6, 1e-8, 1e-10, 1e-12] {
                let (cg, it, conv, ms) =
                    cgnr_f64(&e.graph, Variant::StiffnessBlockJacobi, tol, 400);
                let (l, a) = difference(&e.graph, &cg, &direct, true);
                line +=
                    &format!(" cg{tol:e}=[it={it} conv={conv} ms={ms:.0} lin={l:.2e} ang={a:.2e}]");
            }
            println!("{line}");
        }
    }
}

/// S1d cost: the direct solve on 759, 876, t30x2x2 and the 15x15x40 synthetic, intact (cold,
/// symbolic + numeric) and after the +x ground row removal and the next epochs of its cascade
/// (numeric only, symbolic kept); the S1c variant's epochs for comparison.
#[test]
#[ignore = "release probe: S1d cost"]
fn s1d_cost() {
    let cfg = shipped();
    let members = match std::env::var("STRESS_BENCH_MEMBERS") {
        Ok(list) => list
            .split(',')
            .map(|n| match n {
                "t30x2x2" => t(30, 2),
                "t40x15x15" => Member::Tower {
                    floors: 40,
                    bays: 15,
                },
                other => Member::Seed42(other.trim_start_matches("s42b").parse().expect("index")),
            })
            .collect(),
        Err(_) => vec![
            t(30, 2),
            Member::Seed42(759),
            Member::Seed42(876),
            Member::Tower {
                floors: 40,
                bays: 15,
            },
        ],
    };
    for member in members {
        let s = member.structure();
        let intact = gravity_graph(&s);
        let t0 = Instant::now();
        let mut solve = GravitySolve::new(intact.clone(), Variant::StiffnessDirect, 0.0);
        let build_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        let outcome = solve.advance(1);
        let first_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(outcome.decide);
        let core = solve.core().clone();
        let mut again = DirectSolver::new(true);
        again.solve(&core);
        let t0 = Instant::now();
        let report = again.solve(&core);
        let numeric_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "PROBE s1d_cost member={} bonds={} core_bonds={} core_nodes={} prune_ms={build_ms:.1} cold_ms={first_ms:.1} numeric_ms={numeric_ms:.1} residual={:.2e} refined={:.2e}",
            member.name(),
            intact.bonds().len(),
            core.bonds().len(),
            (0..core.node_count() as u32)
                .filter(|&n| core.is_alive(n))
                .count(),
            report.residual,
            report.refined_residual
        );
        let row = ground_row(&s, 1.0);
        let mut variants = vec![(Variant::StiffnessDirect, cfg.tolerance)];
        if std::env::var("STRESS_S1D_DIRECT_ONLY").is_err() {
            variants.push((Variant::StiffnessBlockJacobi, 3e-6));
        }
        for (variant, tol) in variants {
            let c = cascade(&s, &cfg, variant, tol, &row, 48);
            for e in c.epochs.iter().skip(1) {
                let mut line = format!(
                    "PROBE s1d_cost_epoch member={} variant={variant:?} epoch={} bonds={} breaks={} calls={} iterations={} ms={:.1} direct={:?}",
                    member.name(),
                    e.epoch,
                    e.graph.bonds().len(),
                    e.broken.len(),
                    e.calls,
                    e.iterations,
                    e.ms,
                    e.direct
                );
                if variant.direct() {
                    // The same epoch on a fresh symbolic factorization of its own core.
                    let t0 = Instant::now();
                    let core = stress::prune(&e.graph).core;
                    let prune_ms = t0.elapsed().as_secs_f64() * 1e3;
                    let t0 = Instant::now();
                    DirectSolver::new(true).solve(&core);
                    let fresh_ms = t0.elapsed().as_secs_f64() * 1e3;
                    line += &format!(" prune_ms={prune_ms:.1} fresh_solve_ms={fresh_ms:.1}");
                }
                println!("{line}");
            }
            println!(
                "PROBE s1d_cost_cascade member={} variant={variant:?} epochs={} terminal={} precompute_ms={:.0} total_epoch_ms={:.0}",
                member.name(),
                c.epochs.len(),
                c.terminal,
                c.precompute_ms,
                c.epochs.iter().map(|e| e.ms).sum::<f64>()
            );
        }
    }
}

/// S1d candidate D2: CGNR (the S1c variant, `f32`, warm from the previous epoch as the runtime
/// runs it) stopped on the residual of the original equations `|b - B x| / |b|` instead of the
/// normal one, on every epoch of the S1c cascades: for each tolerance the iterations and the
/// error against the direct solve.
#[test]
#[ignore = "release probe: S1d candidate D2"]
fn s1d_d2() {
    let cfg = shipped();
    for (name, member, side) in undermine_members() {
        let s = member.structure();
        let c = cascade(
            &s,
            &cfg,
            Variant::StiffnessDirect,
            cfg.tolerance,
            &ground_row(&s, side),
            48,
        );
        for (k, e) in c.epochs.iter().enumerate().skip(1) {
            let direct = direct_f64(&e.graph, true);
            let prev = &c.epochs[k - 1];
            let mut line = format!(
                "PROBE s1d_d2 member={name} epoch={} bonds={}",
                e.epoch,
                e.graph.bonds().len()
            );
            // Warm start: the previous epoch's values restricted to this graph.
            let warm: Vec<stress::AngLin6> = e
                .graph
                .bonds()
                .iter()
                .map(|b| {
                    prev.graph
                        .bond_index(b.id)
                        .map_or_else(stress::AngLin6::default, |i| prev.values[i])
                })
                .collect();
            for tol in [1e-3, 1e-4, 1e-5, 1e-6, 1e-7] {
                let mut solver = Solver::<f32>::new(&e.graph, Variant::StiffnessBlockJacobi);
                let cap = 40 * iteration_cap(&e.graph);
                let t0 = Instant::now();
                solver.solve(&e.graph, Start::WarmFrom(&warm), 0, 0.0);
                let mut it = 0u32;
                while solver.residual_ratio() > tol && it < cap {
                    it += solver.solve(&e.graph, Start::Hot, 16, 0.0).iterations;
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let v: Vec<[f64; 6]> = solver.impulses().iter().map(|v| v.to_array()).collect();
                let (l, a) = difference(&e.graph, &v, &direct, true);
                line += &format!(" r{tol:e}=[it={it} ms={ms:.0} lin={l:.2e} ang={a:.2e}]");
            }
            println!("{line}");
        }
    }
}

/// S1d whole-city precompute: the direct intact solve of every seed-42 building on one thread:
/// total, per-building p50/p99/max, the largest flop estimate.
#[test]
#[ignore = "release probe: S1d city precompute"]
fn s1d_city() {
    let mut ms = Vec::new();
    let mut flops: Vec<(f64, usize)> = Vec::new();
    let total = Instant::now();
    for (i, building) in city(42).buildings.iter().enumerate() {
        let Ok(s) = structure::generate(building, &shipped_config()) else {
            continue;
        };
        let t0 = Instant::now();
        let pre = stress::precompute(&s, Variant::StiffnessDirect, 0.0);
        ms.push(t0.elapsed().as_secs_f64() * 1e3);
        assert!(pre.converged);
        flops.push((pre.flops, i));
    }
    let total_s = total.elapsed().as_secs_f64();
    ms.sort_by(f64::total_cmp);
    flops.sort_by(|a, b| a.0.total_cmp(&b.0));
    let at = |p: f64| ms[((ms.len() - 1) as f64 * p).round() as usize];
    let (max_flops, argmax) = *flops.last().expect("buildings");
    println!(
        "PROBE s1d_city seed=42 buildings={} total_s={total_s:.2} ms p50={:.1} p99={:.1} max={:.1} max_flops={max_flops:.3e} building={argmax}",
        ms.len(),
        at(0.5),
        at(0.99),
        ms.last().unwrap()
    );
}
