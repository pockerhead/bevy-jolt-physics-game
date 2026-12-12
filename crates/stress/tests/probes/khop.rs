//! k-hop probe (S1b, `#[ignore]`, release): impact solves on the k-hop subgraph around a hit node
//! against the global solve of the same class, for the impact rule's `free_hops` and
//! `anchored_hops`. Template: the plan review's `pr2-probe`. Prints `PROBE khop ...` lines.
//!
//! `cargo test -p stress --release --test probes khop:: -- --ignored --nocapture`

use crate::common;

use common::*;
use glam::DVec3;
use std::time::Instant;
use stress::{ImpactClass, LoadKey, LoadSource, Solver, Start, StressConfig, StressGraph, Variant};
use structure::BlockKind;

/// S1b's Blast, its Jacobi-row form and S1c's stiffness metric.
const VARIANTS: [Variant; 3] = [
    Variant::Blast,
    Variant::BlastJacobi,
    Variant::StiffnessBlockJacobi,
];
/// Lateral force of the probe, N.
const FORCE: f64 = 1.0e6;
const REFERENCE_TOLERANCE: f64 = 1e-8;
/// The rule's bound on the overestimate of a bond's force (over F) and moment (over F·1 m).
const OVERESTIMATE_BOUND: f64 = 0.02;

fn shipped() -> StressConfig {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/game/stress.ron");
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
    StressConfig::from_ron_str(&text).unwrap_or_else(|e| panic!("GATE BROKEN: {path}: {e}"))
}

fn with_force(mut graph: StressGraph, node: u32) -> StressGraph {
    let com = graph.nodes()[node as usize].com;
    graph.set_load(
        LoadKey {
            node,
            source: LoadSource::Transient(0),
        },
        DVec3::new(FORCE, 0.0, 0.0),
        DVec3::ZERO,
        com,
    );
    graph
}

struct Row {
    k: u32,
    bonds: usize,
    over_force: f64,
    over_moment: f64,
    own_force: f64,
    own_moment: f64,
    ground_sub: f64,
    ground_global: f64,
    iterations: u32,
    converged: bool,
    within_max_iterations: bool,
    ms: f64,
}

#[test]
#[ignore = "release probe: k-hop rule"]
fn khop() {
    let cfg = shipped();
    let hits = [
        (BlockKind::Column, 10),
        (BlockKind::Slab, 10),
        (BlockKind::Window, 10),
        (BlockKind::Column, 2),
        (BlockKind::Column, 0),
    ];
    for variant in VARIANTS {
        // Blast's metric at the shipped impact tolerance, the stiffness metric at the gravity one
        // (it stalls far off its solution at 1e-3).
        let tolerance = if variant.stiffness_weighted() {
            cfg.tolerance
        } else {
            cfg.impact.tolerance
        };
        // Worst overestimate per class and k over every hit and building.
        let mut worst: [[f64; 13]; 2] = [[0.0; 13]; 2];
        for building in [759usize, 876] {
            let s = Member::Seed42(building).structure();
            let full = gravity_graph(&s);
            for (kind, level) in hits {
                let hit = node_of(&s, &full, kind, level);
                let class = full.impact_class(hit);
                let anchored = class == ImpactClass::Anchored;
                // The global graph of the class, without gravity (superposition).
                let gone = vec![false; s.blocks().len()];
                let bare = StressGraph::build(&s, &s.intact_state(), &gone);
                let global_graph = if anchored {
                    bare.clone()
                } else {
                    bare.subgraph(&[hit], u32::MAX - 1, false)
                };
                let global_hit = global_graph.node_of_block(full.block_of_node(hit)).unwrap();
                let global_graph = with_force(global_graph, global_hit);
                let global = solve_f64(&global_graph, variant, REFERENCE_TOLERANCE);
                let ground_global: f64 = global_graph
                    .bonds()
                    .iter()
                    .zip(&global)
                    .filter(|(b, _)| b.b.is_none())
                    .map(|(_, v)| lin(v).length())
                    .sum::<f64>()
                    / FORCE;
                let mut rows = Vec::new();
                for k in 2..=12u32 {
                    let sub = bare.subgraph(&[hit], k, anchored);
                    let sub_hit = sub.node_of_block(full.block_of_node(hit)).unwrap();
                    let sub = with_force(sub, sub_hit);
                    let t = Instant::now();
                    let mut solver = Solver::<f32>::new(&sub, variant);
                    let report = solver.solve(&sub, Start::Cold, cap(&sub), tolerance);
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    let values = solver.impulses();
                    let (mut over_f, mut over_m) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
                    let (mut own_ef, mut own_mf, mut own_em, mut own_mm) =
                        (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    let mut ground_sub = 0.0;
                    for (bond, v) in sub.bonds().iter().zip(&values) {
                        let g = global[global_graph.bond_index(bond.id).unwrap()];
                        let (ls, lg) = (v.lin.as_dvec3(), lin(&g));
                        let (ts, tg) = (v.ang.as_dvec3(), ang(&g));
                        over_f = over_f.max((ls.length() - lg.length()) / FORCE);
                        over_m = over_m.max((ts.length() - tg.length()) / FORCE);
                        if bond.a == sub_hit || bond.b == Some(sub_hit) {
                            own_ef = own_ef.max((ls - lg).length());
                            own_mf = own_mf.max(lg.length());
                            own_em = own_em.max((ts - tg).length());
                            own_mm = own_mm.max(tg.length());
                        }
                        if bond.b.is_none() {
                            ground_sub += ls.length() / FORCE;
                        }
                    }
                    rows.push(Row {
                        k,
                        bonds: sub.bonds().len(),
                        over_force: over_f,
                        over_moment: over_m,
                        own_force: own_ef / own_mf.max(1e-9),
                        own_moment: own_em / own_mm.max(1e-9),
                        ground_sub,
                        ground_global,
                        iterations: report.iterations,
                        converged: report.converged,
                        within_max_iterations: report.converged
                            && report.iterations <= cfg.impact.max_iterations,
                        ms,
                    });
                }
                for r in &rows {
                    let c = usize::from(anchored);
                    let i = r.k as usize;
                    worst[c][i] = worst[c][i].max(r.over_force.max(r.over_moment));
                    println!(
                        "PROBE khop variant={variant:?} tolerance={tolerance:e} b={building} hit={kind:?}@{level} class={class:?} k={} sub_bonds={} over_force/F={:.4} over_moment/(F*1m)={:.4} own_force_err={:.4} own_moment_err={:.4} ground_sub/F={:.4} ground_global/F={:.4} it={} converged={} within_max_iterations={} ms={:.3}",
                        r.k,
                        r.bonds,
                        r.over_force,
                        r.over_moment,
                        r.own_force,
                        r.own_moment,
                        r.ground_sub,
                        r.ground_global,
                        r.iterations,
                        r.converged,
                        r.within_max_iterations,
                        r.ms
                    );
                }
            }
        }
        for (c, name) in ["free", "anchored"].iter().enumerate() {
            let pick = (2..=12usize).find(|&k| worst[c][k] <= OVERESTIMATE_BOUND);
            let fallback = (2..=12usize)
                .min_by(|&a, &b| worst[c][a].total_cmp(&worst[c][b]))
                .unwrap();
            let line: Vec<String> = (2..=12usize)
                .map(|k| format!("k{k}={:.4}", worst[c][k]))
                .collect();
            println!(
                "PROBE khop rule variant={variant:?} class={name} bound={OVERESTIMATE_BOUND} pick={pick:?} smallest_overestimate_k={fallback} worst_by_k=[{}]",
                line.join(" ")
            );
        }
    }
}
