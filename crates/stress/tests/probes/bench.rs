//! Solver candidates and their bench (S1c, `#[ignore]`, release). Prints `PROBE bench ...` lines
//! (`--nocapture`; extract with `grep -o "PROBE .*"`).
//!
//! - `accuracy`: per variant and runtime tolerance, the intact cold solve (the precompute path) and
//!   the warm epoch after one level-0 corner column removal, iterations, ms and bond-force error
//!   against the `f64` reference of the variant's solution.
//!
//! `cargo test -p stress --release --test probes bench:: -- --ignored --nocapture`

use crate::common;

use common::*;
use std::time::Instant;
use stress::{Change, GravitySolve, Mode, StressGraph, Variant, bond_stress, iteration_cap};

/// `f64` reference tolerance.
const REFERENCE_TOLERANCE: f64 = 1e-10;

fn host() -> String {
    format!(
        "threads={} profile={}",
        std::thread::available_parallelism().map_or(0, |n| n.get()),
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    )
}

/// The variant whose `f64` solve is the reference of `variant`: the Jacobi variants converge to the
/// same anchored solution and faster.
fn reference_variant(variant: Variant) -> Variant {
    if variant.stiffness_weighted() {
        Variant::StiffnessBlockJacobi
    } else {
        Variant::BlastJacobi
    }
}

/// `Variant::ALL`, or the comma-separated names in `STRESS_BENCH_VARIANTS`.
fn variants() -> Vec<Variant> {
    match std::env::var("STRESS_BENCH_VARIANTS") {
        Ok(list) => Variant::ALL
            .into_iter()
            .filter(|v| list.split(',').any(|name| name == format!("{v:?}")))
            .collect(),
        Err(_) => Variant::ALL.to_vec(),
    }
}

/// The default members, or the names in `STRESS_BENCH_MEMBERS` (`t30x2x2`, `s42b759`, ...).
fn members(default: &[Member]) -> Vec<Member> {
    match std::env::var("STRESS_BENCH_MEMBERS") {
        Ok(list) => list
            .split(',')
            .map(|name| {
                if let Some(i) = name.strip_prefix("s42b") {
                    Member::Seed42(i.parse().expect("building index"))
                } else {
                    let rest = name.strip_prefix('t').expect("t<floors>x<b>x<b>");
                    let mut parts = rest.split('x');
                    let floors = parts.next().unwrap().parse().unwrap();
                    let bays = parts.next().unwrap().parse().unwrap();
                    t(floors, bays)
                }
            })
            .collect(),
        Err(_) => default.to_vec(),
    }
}

/// `max |Δlin| / max |lin_ref|`, the same for moments, and the stress error: max over bonds and
/// modes of `|σ - σ_ref|` over the max reference stress of the bond's kind.
fn errors(graph: &StressGraph, values: &[[f64; 6]], reference: &[[f64; 6]]) -> (f64, f64, f64) {
    let max_l = reference
        .iter()
        .map(|r| lin(r).length())
        .fold(0.0, f64::max);
    let max_a = reference
        .iter()
        .map(|r| ang(r).length())
        .fold(0.0, f64::max);
    let mut e_l = 0.0f64;
    let mut e_a = 0.0f64;
    let mut kind_max = [0.0f64; 4];
    let mut kind_err = [0.0f64; 4];
    for ((bond, v), r) in graph.bonds().iter().zip(values).zip(reference) {
        e_l = e_l.max((lin(v) - lin(r)).length());
        e_a = e_a.max((ang(v) - ang(r)).length());
        let k = bond.kind as usize;
        let s = bond_stress(bond, ang(v), lin(v));
        let sr = bond_stress(bond, ang(r), lin(r));
        for m in Mode::ALL {
            kind_max[k] = kind_max[k].max(sr.get(m));
            kind_err[k] = kind_err[k].max((s.get(m) - sr.get(m)).abs());
        }
    }
    let stress = kind_err
        .iter()
        .zip(&kind_max)
        .filter(|(_, m)| **m > 0.0)
        .map(|(e, m)| e / m)
        .fold(0.0, f64::max);
    (e_l / max_l, e_a / max_a, stress)
}

fn of(values: &[stress::AngLin6]) -> Vec<[f64; 6]> {
    values.iter().map(|v| v.to_array()).collect()
}

/// Runs epochs until one converges (the cap is Blast's, per call); `None` past the wall cap.
fn converge(solve: &mut GravitySolve) -> Option<u32> {
    let start = Instant::now();
    let mut iterations = 0;
    for _ in 0..4 {
        let outcome = solve.advance(iteration_cap(solve.core()));
        iterations += outcome.iterations;
        if outcome.decide {
            return Some(iterations);
        }
        if start.elapsed().as_secs_f64() > 10.0 {
            break;
        }
    }
    None
}

#[test]
#[ignore = "release probe: solver candidates"]
fn accuracy() {
    println!("PROBE bench host {}", host());
    let members = members(&[
        t(10, 1),
        t(30, 2),
        Member::Seed42(759),
        Member::Seed42(876),
        Member::Seed42(698),
    ]);
    let tolerances: Vec<f64> = match std::env::var("STRESS_BENCH_TOLS") {
        Ok(list) => list
            .split(',')
            .map(|t| t.parse().expect("tolerance"))
            .collect(),
        Err(_) => vec![1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5],
    };
    for member in members {
        let s = member.structure();
        let intact = stress::gravity_graph(&s);
        let node = intact
            .node_of_block(grid_column(&s, 0, 0, 0))
            .expect("corner column");
        let mut edited = intact.clone();
        edited.remove_node(node);
        for variant in variants() {
            let rv = reference_variant(variant);
            let t0 = Instant::now();
            let ref_intact = solve_f64(&intact, rv, REFERENCE_TOLERANCE);
            let ref_edited = solve_f64(&edited, rv, REFERENCE_TOLERANCE);
            let ref_ms = t0.elapsed().as_secs_f64() * 1e3;
            for &tol in &tolerances {
                let t0 = Instant::now();
                let pre = stress::precompute(&s, variant, tol);
                let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
                let (cl, ca, cs) = errors(&intact, &of(&pre.values), &ref_intact);
                let mut solve = GravitySolve::from_precomputed(intact.clone(), variant, tol, &pre);
                solve.queue(Change::RemoveNode(node));
                let t0 = Instant::now();
                let warm_it = converge(&mut solve);
                let warm_ms = t0.elapsed().as_secs_f64() * 1e3;
                let (wl, wa, ws) = match warm_it {
                    Some(_) => errors(&edited, &of(&solve.last_converged().values), &ref_edited),
                    None => (f64::NAN, f64::NAN, f64::NAN),
                };
                println!(
                    "PROBE bench accuracy member={} bonds={} variant={variant:?} tol={tol:e} cold_it={} cold_converged={} cold_ms={cold_ms:.1} cold_lin={cl:.4} cold_ang={ca:.4} cold_stress={cs:.4} warm_it={} warm_ms={warm_ms:.1} warm_lin={wl:.4} warm_ang={wa:.4} warm_stress={ws:.4} ref_ms={ref_ms:.0}",
                    member.name(),
                    intact.bonds().len(),
                    pre.iterations,
                    pre.converged,
                    warm_it.map_or(-1, i64::from),
                );
            }
        }
    }
}

/// The candidates of the cost table at their tolerances: Blast's metric at S1b's (1e-3, 1e-4), the
/// stiffness metric at the shipped `stress.ron` ones.
fn cost_candidates(shipped: &stress::StressConfig) -> Vec<(Variant, f64, f64)> {
    vec![
        (Variant::Blast, 1e-3, 1e-4),
        (Variant::BlastJacobi, 1e-3, 1e-4),
        (
            shipped.variant,
            shipped.tolerance,
            shipped.precompute_tolerance,
        ),
    ]
}

fn shipped_config() -> stress::StressConfig {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/game/stress.ron");
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
    stress::StressConfig::from_ron_str(&text).unwrap_or_else(|e| panic!("GATE BROKEN: {e}"))
}

/// Cost table (S1c step 2-3): per candidate and graph the cold precompute, then a warm epoch after
/// (i) one level-0/10/20 column removed, (ii) every level-10 column removed (the top leaves as an
/// island), (iii) a 50 t dead load on a level-10 slab: iterations, ms, ns per bond-iteration, bond
/// force error against the `f64` reference, and for the shipped config the false breaks (runtime
/// over fatal, reference under fatal / (1 + warm_bound)) and the recall of the reference's breaks.
#[test]
#[ignore = "release probe: cost table"]
fn cost() {
    use common::scenes::undermine;
    use stress::{LoadKey, LoadSource, resolve_limits};
    use structure::BlockKind;
    let shipped = shipped_config();
    let warm_bound = (shipped.calibration.elastic_margin - 1.0) / 2.0;
    println!("PROBE bench host {}", host());
    let graphs = members(&[
        Member::Seed42(759),
        Member::Seed42(622),
        Member::Seed42(876),
        Member::Tower {
            floors: 40,
            bays: 15,
        },
    ]);
    for member in graphs {
        let s = member.structure();
        let intact = stress::gravity_graph(&s);
        let blocks_at = |kind: BlockKind, level: u32| -> Vec<u32> {
            s.blocks()
                .iter()
                .enumerate()
                .filter(|(_, b)| b.kind == kind && b.level == level)
                .map(|(i, _)| i as u32)
                .collect()
        };
        let changes: Vec<(&str, Vec<u32>, bool)> = vec![
            ("column@0", vec![grid_column(&s, 0, 0, 0)], false),
            ("column@10", vec![grid_column(&s, 10, 1, 1)], false),
            ("column@20", vec![grid_column(&s, 20, 1, 1)], false),
            ("level10_columns", blocks_at(BlockKind::Column, 10), false),
            ("dead50t@slab10", vec![bay_slab(&s, 10, 0, 0)], true),
        ];
        for (variant, tol, pre_tol) in cost_candidates(&shipped) {
            let t0 = Instant::now();
            let pre = stress::precompute(&s, variant, pre_tol);
            let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
            let bonds = intact.bonds().len();
            println!(
                "PROBE bench cost member={} bonds={bonds} variant={variant:?} tol={tol:e} precompute_tol={pre_tol:e} cold_it={} cold_converged={} cold_ms={cold_ms:.1} ns_per_bond_it={:.1}",
                member.name(),
                pre.iterations,
                pre.converged,
                cold_ms * 1e6 / (pre.iterations.max(1) as f64 * bonds as f64)
            );
            let limits =
                resolve_limits(&intact, &pre.values, &shipped.limits, &shipped.calibration);
            for (name, blocks, dead_load) in &changes {
                let mut solve = GravitySolve::from_precomputed(intact.clone(), variant, tol, &pre);
                let mut edited = intact.clone();
                if *dead_load {
                    let node = intact.node_of_block(blocks[0]).expect("slab");
                    let at = intact.nodes()[node as usize].com;
                    let key = LoadKey {
                        node,
                        source: LoadSource::Dead(1),
                    };
                    let force = glam::DVec3::new(0.0, -50.0e3 * structure::G, 0.0);
                    edited.set_load(key, force, glam::DVec3::ZERO, at);
                    solve.queue(Change::SetLoad {
                        key,
                        force,
                        torque: glam::DVec3::ZERO,
                        at,
                    });
                } else {
                    for node in undermine(&mut edited, blocks) {
                        solve.queue(Change::RemoveNode(node));
                    }
                }
                let t0 = Instant::now();
                let warm_it = converge(&mut solve);
                let warm_ms = t0.elapsed().as_secs_f64() * 1e3;
                let core_bonds = solve.core().bonds().len();
                let runtime = of(&solve.last_converged().values);
                let reference = solve_f64(&edited, reference_variant(variant), REFERENCE_TOLERANCE);
                let (e_lin, e_ang, _) = errors(&edited, &runtime, &reference);
                let mut line = format!(
                    "PROBE bench cost_change member={} variant={variant:?} change={name} warm_it={} warm_ms={warm_ms:.1} ns_per_bond_it={:.1} lin_err={e_lin:.4} ang_err={e_ang:.4}",
                    member.name(),
                    warm_it.map_or(-1, i64::from),
                    warm_ms * 1e6 / (warm_it.unwrap_or(0).max(1) as f64 * core_bonds as f64)
                );
                if variant == shipped.variant {
                    let (mut false_breaks, mut ref_breaks, mut found) = (0, 0, 0);
                    for ((bond, r), u) in edited.bonds().iter().zip(&reference).zip(&runtime) {
                        let l = &limits[intact.bond_index(bond.id).unwrap()];
                        let sr = bond_stress(bond, ang(r), lin(r));
                        let su = bond_stress(bond, ang(u), lin(u));
                        let ref_over = l.over_fatal(&sr);
                        let run_over = l.over_fatal(&su);
                        ref_breaks += usize::from(ref_over);
                        found += usize::from(ref_over && run_over);
                        false_breaks +=
                            usize::from(run_over && l.fatal_ratio(&sr) < 1.0 / (1.0 + warm_bound));
                    }
                    line += &format!(
                        " ref_breaks={ref_breaks} false_breaks={false_breaks} recall={}",
                        if ref_breaks > 0 {
                            format!("{:.3}", found as f64 / ref_breaks as f64)
                        } else {
                            "n/a".into()
                        }
                    );
                }
                println!("{line}");
            }
        }
    }
}
