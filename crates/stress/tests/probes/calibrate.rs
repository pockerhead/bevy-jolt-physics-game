//! Calibration probe (S1b, S1c; `#[ignore]`, release): the solved intact stress per bond kind and
//! mode over seeds 1, 2 and 42 (every building, runtime path), the warm/cold error after a corner
//! column removal (the `warm_bound` of the elastic margin), the named scenes s1, s3 and s4 under
//! the calibration rules (per kind, per bond over material floors, per bond over calibrated
//! per-kind floors) and a sweep of fatal margins, the runtime/reference agreement per candidate
//! solver and the cost line of the candidate choice. Prints `PROBE calib ...` lines
//! (`--nocapture`).
//!
//! Candidates: `STRESS_CALIB_VARIANTS` (comma-separated `Variant` names), default
//! [`DEFAULT_VARIANTS`]; each solved at its own tolerances ([`candidate_config`]).
//!
//! `cargo test -p stress --release --test probes calibrate:: -- --ignored --nocapture`

use crate::common;

use common::scenes::*;
use common::*;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use stress::{
    AngLin6, BondLimits, Calibration, CalibrationRule, Change, GravitySolve, LimitTable, Mode,
    ModeLimits, StressConfig, StressGraph, Variant, bond_stress, iteration_cap, precompute,
    resolve_limits, stress_of,
};
use structure::{BondKind, Structure};

/// The S1c candidates: Blast's metric (mass and Jacobi rows: the same solution) and the stiffness
/// metric (diagonal and block-Jacobi rows). `StiffnessWeighted` with mass rows is S1b's (a'),
/// 6-48% off its reference at the runtime tolerance (`scratch/s1c-bench-accuracy-1.log`).
const DEFAULT_VARIANTS: [Variant; 4] = [
    Variant::Blast,
    Variant::BlastJacobi,
    Variant::StiffnessJacobi,
    Variant::StiffnessBlockJacobi,
];

fn variants() -> Vec<Variant> {
    match std::env::var("STRESS_CALIB_VARIANTS") {
        Ok(list) => Variant::ALL
            .into_iter()
            .filter(|v| list.split(',').any(|name| name == format!("{v:?}")))
            .collect(),
        Err(_) => DEFAULT_VARIANTS.to_vec(),
    }
}

/// The shipped config with a candidate's variant and tolerances: Blast's metric at S1b's runtime
/// and precompute tolerances (1e-3, 1e-4); the stiffness metric at 3e-6 and 1e-6, where the `f32`
/// solve reaches its precision floor (0.4% bond force cold, 0.4-1.2% warm on 759, 698, t30x2x2;
/// at 1e-4 it stalls 6-20% off: `scratch/s1c-bench-accuracy-2.log`, `-3.log`).
fn candidate_config(shipped: &StressConfig, variant: Variant) -> StressConfig {
    let mut cfg = shipped.clone();
    cfg.variant = variant;
    (cfg.tolerance, cfg.precompute_tolerance) = if variant.stiffness_weighted() {
        (3e-6, 1e-6)
    } else {
        (1e-3, 1e-4)
    };
    cfg
}

const SEEDS: [u64; 3] = [1, 2, 42];
/// The plan's sweep {1.1, 1.25, 1.5, 2, 3}, extended upwards to locate the passing ranges.
const FATAL_MARGINS: [f64; 14] = [
    1.1, 1.25, 1.5, 2.0, 3.0, 5.0, 8.0, 10.0, 20.0, 30.0, 50.0, 75.0, 80.0, 100.0,
];
const KINDS: [BondKind; 4] = [
    BondKind::Ground,
    BondKind::Vertical,
    BondKind::Lateral,
    BondKind::Attachment,
];
/// `f64` reference tolerance (S1a: 1e-6 misses 17% of an overturning moment, 1e-8 0.7%).
const REFERENCE_TOLERANCE: f64 = 1e-10;

/// Material floors of [`CalibrationRule::PerBond`]: the data-sheet values cited in
/// `assets/world/structure.ron` (concrete 48.3 MPa compressive, 4.1 MPa splitting tensile, used for
/// shear too; joints 1.5 MPa, the weaker of mortar 1.65 and sealant 1.5), elastic = fatal.
fn material_floors() -> LimitTable {
    let concrete = BondLimits {
        compression: ModeLimits {
            elastic: 48.3e6,
            fatal: 48.3e6,
        },
        tension: ModeLimits {
            elastic: 4.1e6,
            fatal: 4.1e6,
        },
        shear: ModeLimits {
            elastic: 4.1e6,
            fatal: 4.1e6,
        },
    };
    let joint = BondLimits {
        tension: ModeLimits {
            elastic: 1.5e6,
            fatal: 1.5e6,
        },
        shear: ModeLimits {
            elastic: 1.5e6,
            fatal: 1.5e6,
        },
        ..concrete
    };
    LimitTable {
        ground: concrete,
        vertical: concrete,
        lateral: concrete,
        attachment: joint,
    }
}

fn shipped() -> StressConfig {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/game/stress.ron");
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
    StressConfig::from_ron_str(&text).unwrap_or_else(|e| panic!("GATE BROKEN: {path}: {e}"))
}

fn kind_index(kind: BondKind) -> usize {
    KINDS.iter().position(|&k| k == kind).unwrap()
}

fn mode_index(mode: Mode) -> usize {
    Mode::ALL.iter().position(|&m| m == mode).unwrap()
}

/// `f(i)` for `i in 0..n` on a thread pool, results in index order.
fn par_map<T: Send, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(12);
    let next = AtomicUsize::new(0);
    let out = Mutex::new(Vec::with_capacity(n));
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let value = f(i);
                    out.lock().unwrap().push((i, value));
                }
            });
        }
    });
    let mut out = out.into_inner().unwrap();
    out.sort_by_key(|(i, _)| *i);
    out.into_iter().map(|(_, v)| v).collect()
}

fn percentile(sorted: &[f32], p: f64) -> f32 {
    if sorted.is_empty() {
        return f32::NAN;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i]
}

/// Runs one epoch to convergence; returns its iterations.
fn converge(solve: &mut GravitySolve) -> u32 {
    let mut iterations = 0;
    for _ in 0..4 {
        let outcome = solve.advance(iteration_cap(solve.core()));
        iterations += outcome.iterations;
        if outcome.decide {
            return iterations;
        }
    }
    panic!("GATE BROKEN: gravity epoch did not converge");
}

fn lin_ang(values: &[[f64; 6]]) -> (Vec<glam::DVec3>, Vec<glam::DVec3>) {
    values.iter().map(|v| (lin(v), ang(v))).unzip()
}

fn of_anglin(values: &[AngLin6]) -> Vec<[f64; 6]> {
    values.iter().map(|v| v.to_array()).collect()
}

/// `max |Δlin| / max |lin_ref|` and the same for moments.
fn rel_error(values: &[[f64; 6]], reference: &[[f64; 6]]) -> (f64, f64) {
    let (l, a) = lin_ang(values);
    let (lr, ar) = lin_ang(reference);
    let max_l = lr.iter().map(|v| v.length()).fold(0.0, f64::max);
    let max_a = ar.iter().map(|v| v.length()).fold(0.0, f64::max);
    let e_l = l
        .iter()
        .zip(&lr)
        .map(|(x, r)| (*x - *r).length())
        .fold(0.0, f64::max);
    let e_a = a
        .iter()
        .zip(&ar)
        .map(|(x, r)| (*x - *r).length())
        .fold(0.0, f64::max);
    (e_l / max_l, e_a / max_a)
}

// ---------------------------------------------------------------------------------------------
// Part B: warm and cold error after one level-0 corner column removed.

struct WarmCold {
    warm_it: u32,
    cold_it: u32,
    warm: (f64, f64),
    cold: (f64, f64),
}

fn warm_cold(member: Member, variant: Variant, cfg: &StressConfig) -> WarmCold {
    let s = member.structure();
    let pre = precompute(&s, variant, cfg.precompute_tolerance);
    assert!(pre.converged, "GATE BROKEN: {} precompute", member.name());
    let intact = stress::gravity_graph(&s);
    let node = intact
        .node_of_block(grid_column(&s, 0, 0, 0))
        .expect("corner column");
    let mut warm = GravitySolve::from_precomputed(intact.clone(), variant, cfg.tolerance, &pre);
    warm.queue(Change::RemoveNode(node));
    let warm_it = converge(&mut warm);
    let mut edited = intact;
    edited.remove_node(node);
    let mut cold = GravitySolve::new(edited.clone(), variant, cfg.tolerance);
    let cold_it = converge(&mut cold);
    let reference = solve_f64(&edited, variant, REFERENCE_TOLERANCE);
    WarmCold {
        warm_it,
        cold_it,
        warm: rel_error(&of_anglin(&warm.last_converged().values), &reference),
        cold: rel_error(&of_anglin(&cold.last_converged().values), &reference),
    }
}

// ---------------------------------------------------------------------------------------------
// Part A: intact stresses, runtime path.

struct Rest {
    kinds: Vec<u8>,
    ids: Vec<u32>,
    stress: Vec<[f32; 3]>,
    /// `|lin| / static_load` (NaN where the static load is 0).
    ratio: Vec<f32>,
    iterations: u32,
    converged: bool,
    ms: f64,
}

fn rest_of(s: &Structure, variant: Variant, tolerance: f64) -> Rest {
    let t = Instant::now();
    let pre = precompute(s, variant, tolerance);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let graph = stress::gravity_graph(s);
    let mut rest = Rest {
        kinds: Vec::new(),
        ids: Vec::new(),
        stress: Vec::new(),
        ratio: Vec::new(),
        iterations: pre.iterations,
        converged: pre.converged,
        ms,
    };
    for (bond, value) in graph.bonds().iter().zip(pre.values.iter()) {
        let st = stress_of(bond, value);
        let static_load = f64::from(s.bonds()[bond.id as usize].static_load);
        rest.kinds.push(kind_index(bond.kind) as u8);
        rest.ids.push(bond.id);
        rest.stress
            .push([st.compression as f32, st.tension as f32, st.shear as f32]);
        rest.ratio.push(if static_load > 0.0 {
            (value.lin.as_dvec3().length() / static_load) as f32
        } else {
            f32::NAN
        });
    }
    rest
}

#[derive(Clone, Copy, Debug, Default)]
struct Max {
    value: f32,
    seed: u64,
    building: usize,
    bond: u32,
}

struct RestSummary {
    /// Per kind and mode, over every seed.
    max: [[Max; 3]; 4],
    /// Seed 42: per building, per kind and mode max.
    per_building42: Vec<[[f32; 3]; 4]>,
}

fn intact_survey(variant: Variant, cfg: &StressConfig) -> RestSummary {
    let mut values: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); 3]; 4];
    let mut ratios: Vec<Vec<f32>> = vec![Vec::new(); 4];
    let mut max = [[Max::default(); 3]; 4];
    let mut max42 = [[Max::default(); 3]; 4];
    let mut per_building42 = Vec::new();
    for seed in SEEDS {
        let n = city(seed).buildings.len();
        let t = Instant::now();
        let rests = par_map(n, |i| {
            seed_structure(seed, i).map(|s| rest_of(&s, variant, cfg.precompute_tolerance))
        });
        let wall = t.elapsed().as_secs_f64();
        let (mut refused, mut unconverged, mut bonds, mut it_sum, mut ms_sum) =
            (0, 0, 0usize, 0u64, 0.0);
        let mut ms_all = Vec::new();
        for (i, rest) in rests.iter().enumerate() {
            let Some(rest) = rest else {
                refused += 1;
                if seed == 42 {
                    per_building42.push([[f32::NEG_INFINITY; 3]; 4]);
                }
                continue;
            };
            unconverged += usize::from(!rest.converged);
            bonds += rest.ids.len();
            it_sum += u64::from(rest.iterations);
            ms_sum += rest.ms;
            ms_all.push(rest.ms as f32);
            let mut building = [[f32::NEG_INFINITY; 3]; 4];
            for (j, &k) in rest.kinds.iter().enumerate() {
                let k = k as usize;
                for m in 0..3 {
                    let v = rest.stress[j][m];
                    values[k][m].push(v);
                    building[k][m] = building[k][m].max(v);
                    let entry = Max {
                        value: v,
                        seed,
                        building: i,
                        bond: rest.ids[j],
                    };
                    if v > max[k][m].value {
                        max[k][m] = entry;
                    }
                    if seed == 42 && v > max42[k][m].value {
                        max42[k][m] = entry;
                    }
                }
                if rest.ratio[j].is_finite() {
                    ratios[k].push(rest.ratio[j]);
                }
            }
            if seed == 42 {
                per_building42.push(building);
            }
        }
        ms_all.sort_by(f32::total_cmp);
        println!(
            "PROBE calib intact_run variant={variant:?} seed={seed} buildings={n} refused={refused} unconverged={unconverged} bonds={bonds} iterations_sum={it_sum} solve_ms_sum={ms_sum:.0} solve_ms_p99={:.1} solve_ms_max={:.1} wall_s={wall:.1}",
            percentile(&ms_all, 0.99),
            ms_all.last().copied().unwrap_or(0.0)
        );
    }
    for (k, kind) in KINDS.iter().enumerate() {
        for (m, mode) in Mode::ALL.iter().enumerate() {
            let v = &mut values[k][m];
            v.sort_by(f32::total_cmp);
            let mx = max[k][m];
            let m42 = max42[k][m];
            println!(
                "PROBE calib rest variant={variant:?} kind={kind:?} mode={mode:?} bonds={} p50={:.4e} p99={:.4e} max={:.4e} at=seed{}/b{}/bond{} max42={:.4e} at42=b{}/bond{}",
                v.len(),
                percentile(v, 0.5),
                percentile(v, 0.99),
                mx.value,
                mx.seed,
                mx.building,
                mx.bond,
                m42.value,
                m42.building,
                m42.bond
            );
        }
        let r = &mut ratios[k];
        r.sort_by(f32::total_cmp);
        println!(
            "PROBE calib analytic variant={variant:?} kind={kind:?} bonds={} solved/analytic p01={:.3} p50={:.3} p99={:.3} max={:.3}",
            r.len(),
            percentile(r, 0.01),
            percentile(r, 0.5),
            percentile(r, 0.99),
            r.last().copied().unwrap_or(f32::NAN)
        );
    }
    RestSummary {
        max,
        per_building42,
    }
}

/// `PerKind` limits: margins over the max stress at rest per kind and mode; a mode never loaded at
/// rest (max <= 0) keeps the material floor.
fn per_kind_table(summary: &RestSummary, elastic_margin: f64, fatal_margin: f64) -> LimitTable {
    let floors = material_floors();
    let kind = |k: BondKind| {
        let floor = floors.get(k);
        let mode = |m: Mode| {
            let max = f64::from(summary.max[kind_index(k)][mode_index(m)].value);
            if max > 0.0 {
                ModeLimits {
                    elastic: elastic_margin * max,
                    fatal: fatal_margin * max,
                }
            } else {
                floor.get(m)
            }
        };
        BondLimits {
            compression: mode(Mode::Compression),
            tension: mode(Mode::Tension),
            shear: mode(Mode::Shear),
        }
    };
    LimitTable {
        ground: kind(BondKind::Ground),
        vertical: kind(BondKind::Vertical),
        lateral: kind(BondKind::Lateral),
        attachment: kind(BondKind::Attachment),
    }
}

/// A calibration rule of the sweep.
// Named after `CalibrationRule` (the probe logs print these names).
#[allow(clippy::enum_variant_names)]
#[derive(Clone, Copy, Debug, PartialEq)]
enum Rule {
    PerKind,
    /// Per bond over the material floors.
    PerBondMaterial,
    /// Per bond over calibrated per-kind floors: fatal floor = factor × the kind/mode max at rest,
    /// elastic floor = fatal floor × elastic_margin / fatal_margin.
    PerBondFloor(f64),
}

/// Floor factors of [`Rule::PerBondFloor`].
const FLOOR_FACTORS: [f64; 13] = [
    0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 1.75, 2.0, 2.5, 3.0,
];

impl Rule {
    fn calibration_rule(self) -> CalibrationRule {
        match self {
            Rule::PerKind => CalibrationRule::PerKind,
            Rule::PerBondMaterial | Rule::PerBondFloor(_) => CalibrationRule::PerBond,
        }
    }

    fn all() -> Vec<Rule> {
        let mut rules = vec![Rule::PerKind, Rule::PerBondMaterial];
        rules.extend(FLOOR_FACTORS.map(Rule::PerBondFloor));
        rules
    }
}

fn rule_table(
    rule: Rule,
    summary: &RestSummary,
    elastic_margin: f64,
    fatal_margin: f64,
) -> LimitTable {
    match rule {
        Rule::PerKind => per_kind_table(summary, elastic_margin, fatal_margin),
        Rule::PerBondMaterial => material_floors(),
        Rule::PerBondFloor(factor) => {
            per_kind_table(summary, factor * elastic_margin / fatal_margin, factor)
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Part C: scenes.

/// One scene solved for one candidate: the damaged graph, its rest values (by id, from the intact
/// precompute), the runtime warm epoch and the `f64` reference.
struct Solved {
    graph: StressGraph,
    /// Slab bonds (for s1), every bond otherwise.
    watched: Vec<bool>,
    rest_intact: (StressGraph, Vec<AngLin6>),
    runtime: Vec<[f64; 6]>,
    reference: Vec<[f64; 6]>,
    warm_it: u32,
    removed_nodes: usize,
    /// X of the intact building's centre of mass.
    com_x: f64,
    /// Mean X of the ground bonds left after the removal.
    support_x: f64,
}

/// `f64` reference solve of a candidate: the Jacobi variants converge to the same anchored
/// solution as their mass-row variant, faster.
fn reference(graph: &StressGraph, variant: Variant) -> Vec<[f64; 6]> {
    let reference_variant = if variant.stiffness_weighted() {
        Variant::StiffnessBlockJacobi
    } else {
        Variant::BlastJacobi
    };
    solve_f64(graph, reference_variant, REFERENCE_TOLERANCE)
}

fn solve_scene(scene: &Scene, variant: Variant, cfg: &StressConfig) -> Solved {
    let s = scene.member.structure();
    let pre = precompute(&s, variant, cfg.precompute_tolerance);
    assert!(pre.converged, "GATE BROKEN: {} precompute", scene.name);
    let intact = stress::gravity_graph(&s);
    let mut solve = GravitySolve::from_precomputed(intact.clone(), variant, cfg.tolerance, &pre);
    let mut edited = intact.clone();
    let removed = undermine(&mut edited, &removed_blocks(&s, &scene.remove));
    for &node in &removed {
        solve.queue(Change::RemoveNode(node));
    }
    let warm_it = converge(&mut solve);
    let runtime = of_anglin(&solve.last_converged().values);
    let reference = reference(&edited, variant);
    let watched = match scene.check {
        Check::SlabFails { level } => {
            let slab = bay_slab(&s, level, 0, 0);
            edited
                .bonds()
                .iter()
                .map(|b| {
                    edited.block_of_node(b.a) == slab
                        || b.b.is_some_and(|n| edited.block_of_node(n) == slab)
                })
                .collect()
        }
        Check::Holds | Check::Leans { .. } => vec![true; edited.bonds().len()],
    };
    let (com_x, support_x) = (com_x(&intact), support_x(&edited));
    Solved {
        graph: edited,
        watched,
        rest_intact: (intact, pre.values.to_vec()),
        runtime,
        reference,
        warm_it,
        removed_nodes: removed.len(),
        com_x,
        support_x,
    }
}

/// The lean of a solve's over-fatal bonds.
fn lean_of(sol: &Solved, values: &[[f64; 6]], limits: &[BondLimits]) -> Lean {
    let bonds = sol
        .graph
        .bonds()
        .iter()
        .zip(values)
        .zip(limits)
        .map(|((bond, v), l)| (bond, bond_stress(bond, ang(v), lin(v)), l));
    Lean::of(bonds, sol.com_x, sol.support_x)
}

/// A scene's pass for one solve (`over`: over-fatal watched bonds).
fn scene_pass(check: Check, over: usize, lean: &Lean) -> bool {
    match check {
        Check::SlabFails { .. } => over > 0,
        Check::Holds => over == 0,
        Check::Leans { side } => lean.towards(side),
    }
}

/// Limits per bond of the damaged graph from the intact graph's resolution.
fn scene_limits(solved: &Solved, table: &LimitTable, calibration: &Calibration) -> Vec<BondLimits> {
    let (intact, rest) = &solved.rest_intact;
    let limits = resolve_limits(intact, rest, table, calibration);
    solved
        .graph
        .bonds()
        .iter()
        .map(|b| limits[intact.bond_index(b.id).unwrap()])
        .collect()
}

/// Max `σ / fatal` over the watched bonds, the count at or over 1 and the argmax
/// (`kind/mode/level/bond`).
fn fatal_stats(
    graph: &StressGraph,
    values: &[[f64; 6]],
    limits: &[BondLimits],
    watched: &[bool],
) -> (f64, usize, String) {
    let mut max = f64::NEG_INFINITY;
    let mut over = 0;
    let mut at = String::new();
    for (((bond, v), l), &w) in graph.bonds().iter().zip(values).zip(limits).zip(watched) {
        if !w {
            continue;
        }
        let st = bond_stress(bond, ang(v), lin(v));
        for m in Mode::ALL {
            let r = st.get(m) / l.get(m).fatal;
            if r > max {
                max = r;
                at = format!(
                    "{:?}/{m:?}/n{}/bond{}",
                    bond.kind,
                    graph.block_of_node(bond.a),
                    bond.id
                );
            }
        }
        over += usize::from(l.over_fatal(&st));
    }
    (max, over, at)
}

/// s2: max `σ / elastic` over an intact solve and the count of bonds over elastic.
fn elastic_stats(
    graph: &StressGraph,
    values: &[AngLin6],
    table: &LimitTable,
    calibration: &Calibration,
) -> (f64, usize) {
    let limits = resolve_limits(graph, values, table, calibration);
    let mut max = f64::NEG_INFINITY;
    let mut over = 0;
    for ((bond, v), l) in graph.bonds().iter().zip(values).zip(&limits) {
        let st = stress_of(bond, v);
        for m in Mode::ALL {
            max = max.max(st.get(m) / l.get(m).elastic);
        }
        over += usize::from(l.over_elastic(&st));
    }
    (max, over)
}

// ---------------------------------------------------------------------------------------------
// Part D: cost line of the variant choice.

fn cost_line(member: Member, variant: Variant, cfg: &StressConfig) {
    let s = member.structure();
    let intact = stress::gravity_graph(&s);
    let node = intact
        .node_of_block(grid_column(&s, 0, 0, 0))
        .expect("corner column");
    let mut cold_ms = Vec::new();
    let mut warm_ms = Vec::new();
    let (mut cold_it, mut warm_it) = (0, 0);
    for _ in 0..3 {
        let t = Instant::now();
        let pre = precompute(&s, variant, cfg.precompute_tolerance);
        cold_ms.push(t.elapsed().as_secs_f64() * 1e3);
        cold_it = pre.iterations;
        let mut solve =
            GravitySolve::from_precomputed(intact.clone(), variant, cfg.tolerance, &pre);
        solve.queue(Change::RemoveNode(node));
        let t = Instant::now();
        warm_it = converge(&mut solve);
        warm_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    cold_ms.sort_by(f64::total_cmp);
    warm_ms.sort_by(f64::total_cmp);
    println!(
        "PROBE calib cost member={} variant={variant:?} bonds={} cold_it={cold_it} cold_ms={:.1} warm_it={warm_it} warm_ms={:.1}",
        member.name(),
        intact.bonds().len(),
        cold_ms[1],
        warm_ms[1]
    );
}

#[test]
#[ignore = "release probe: calibration"]
fn calibrate() {
    let cfg = shipped();
    println!(
        "PROBE calib config tolerance={} precompute_tolerance={} threads={}",
        cfg.tolerance,
        cfg.precompute_tolerance,
        std::thread::available_parallelism().map_or(0, |n| n.get())
    );

    let variants = variants();
    let candidates: Vec<StressConfig> = variants
        .iter()
        .map(|&v| candidate_config(&cfg, v))
        .collect();

    // Part D first, on an idle machine.
    for member in [Member::Seed42(759), Member::Seed42(876)] {
        for c in &candidates {
            cost_line(member, c.variant, c);
        }
    }

    // Part B.
    let members: Vec<Member> = CORPUS.iter().chain(&FULL_EXTRA).copied().collect();
    let jobs: Vec<(Member, usize)> = members
        .iter()
        .flat_map(|&m| (0..candidates.len()).map(move |v| (m, v)))
        .collect();
    let wc = par_map(jobs.len(), |i| {
        let c = &candidates[jobs[i].1];
        warm_cold(jobs[i].0, c.variant, c)
    });
    let mut warm_max = vec![0.0f64; candidates.len()];
    let mut cold_max = vec![0.0f64; candidates.len()];
    for ((member, v), r) in jobs.iter().zip(&wc) {
        warm_max[*v] = warm_max[*v].max(r.warm.0);
        cold_max[*v] = cold_max[*v].max(r.cold.0);
        println!(
            "PROBE calib warmcold member={} variant={:?} warm_it={} cold_it={} warm_lin={:.4} warm_ang={:.4} cold_lin={:.4} cold_ang={:.4}",
            member.name(),
            candidates[*v].variant,
            r.warm_it,
            r.cold_it,
            r.warm.0,
            r.warm.1,
            r.cold.0,
            r.cold.1
        );
    }
    let mut elastic_margins = vec![0.0; candidates.len()];
    for (v, c) in candidates.iter().enumerate() {
        let warm_bound = 1.25 * warm_max[v];
        let cold_bound = 1.25 * cold_max[v];
        elastic_margins[v] = (1.0 + 2.0 * warm_bound).max(1.1);
        println!(
            "PROBE calib bounds variant={:?} tolerance={:e} precompute_tolerance={:e} warm_max={:.4} cold_max={:.4} warm_bound={warm_bound:.4} cold_bound={cold_bound:.4} elastic_margin={:.4}",
            c.variant,
            c.tolerance,
            c.precompute_tolerance,
            warm_max[v],
            cold_max[v],
            elastic_margins[v]
        );
    }

    // Part A.
    let summaries: Vec<RestSummary> = candidates
        .iter()
        .map(|c| intact_survey(c.variant, c))
        .collect();

    // Part C.
    let scenes = scenes();
    for (v, c) in candidates.iter().enumerate() {
        let variant = c.variant;
        let solved: Vec<Solved> = par_map(scenes.len(), |i| solve_scene(&scenes[i], variant, c));
        for (scene, sol) in scenes.iter().zip(&solved) {
            let (e_lin, e_ang) = rel_error(&sol.runtime, &sol.reference);
            println!(
                "PROBE calib agreement variant={variant:?} scene={} bonds={} removed_nodes={} warm_it={} runtime_vs_ref lin={e_lin:.4} ang={e_ang:.4}",
                scene.name,
                sol.graph.bonds().len(),
                sol.removed_nodes,
                sol.warm_it
            );
        }
        let em = elastic_margins[v];
        let corpus_rest: Vec<(StressGraph, Vec<AngLin6>)> = par_map(members.len(), |i| {
            let s = members[i].structure();
            let pre = precompute(&s, variant, c.precompute_tolerance);
            assert!(
                pre.converged,
                "GATE BROKEN: {} precompute",
                members[i].name()
            );
            (stress::gravity_graph(&s), pre.values.to_vec())
        });
        // (fatal_margin, rule, s1 passes, robustness) of every combination passing s2, s3 and s4;
        // robustness = the smallest factor by which every limit could move before a scene flips
        // (s3: 1 / its max σ/fatal; s4: its max σ/fatal), reference and runtime.
        let mut passing: Vec<(f64, Rule, usize, f64)> = Vec::new();
        for rule in Rule::all() {
            for fm in FATAL_MARGINS {
                if fm < em {
                    continue;
                }
                let calibration = Calibration {
                    rule: rule.calibration_rule(),
                    elastic_margin: em,
                    fatal_margin: fm,
                };
                let table = rule_table(rule, &summaries[v], em, fm);
                let mut line = format!(
                    "PROBE calib sweep variant={variant:?} rule={rule:?} elastic_margin={em:.4} fatal_margin={fm}"
                );
                let (mut s1, mut s3, mut s4) = (0, true, true);
                let mut robustness = f64::INFINITY;
                for (scene, sol) in scenes.iter().zip(&solved) {
                    let limits = scene_limits(sol, &table, &calibration);
                    let watched_limits = |values: &[[f64; 6]]| {
                        fatal_stats(&sol.graph, values, &limits, &sol.watched)
                    };
                    let (r_max, r_over, r_at) = watched_limits(&sol.reference);
                    let (u_max, u_over, _) = watched_limits(&sol.runtime);
                    let r_lean = lean_of(sol, &sol.reference, &limits);
                    let u_lean = lean_of(sol, &sol.runtime, &limits);
                    let r_pass = scene_pass(scene.check, r_over, &r_lean);
                    let u_pass = scene_pass(scene.check, u_over, &u_lean);
                    let pass = r_pass && u_pass;
                    match scene.check {
                        Check::SlabFails { .. } => s1 += usize::from(pass),
                        Check::Holds => {
                            s3 &= pass;
                            robustness = robustness.min(1.0 / r_max).min(1.0 / u_max);
                        }
                        Check::Leans { .. } => {
                            s4 &= pass;
                            robustness = robustness.min(r_max).min(u_max);
                        }
                    }
                    line += &format!(
                        " {}:ref_max={r_max:.3},ref_over={r_over},ref_at={r_at},run_max={u_max:.3},run_over={u_over},ref_tip_com={:.2},ref_tip_support={:.2},run_tip_com={:.2},run_tip_support={:.2},pass={pass}",
                        scene.name,
                        r_lean.from_com,
                        r_lean.from_support,
                        u_lean.from_com,
                        u_lean.from_support
                    );
                }
                // s2: the corpus members and every seed-42 building.
                let (mut s2_max, mut s2_over, mut s2_worst) = (f64::NEG_INFINITY, 0, String::new());
                for (m, (graph, values)) in members.iter().zip(&corpus_rest) {
                    let (mx, over) = elastic_stats(graph, values, &table, &calibration);
                    s2_over += over;
                    if mx > s2_max {
                        s2_max = mx;
                        s2_worst = m.name();
                    }
                }
                let (s2_42_max, s2_42_over) = match rule {
                    Rule::PerKind => {
                        let mut over = 0;
                        let mut worst = f64::NEG_INFINITY;
                        for b in &summaries[v].per_building42 {
                            for (k, kind) in KINDS.iter().enumerate() {
                                for (mi, mode) in Mode::ALL.iter().enumerate() {
                                    let r =
                                        f64::from(b[k][mi]) / table.get(*kind).get(*mode).elastic;
                                    worst = worst.max(r);
                                    over += usize::from(r > 1.0);
                                }
                            }
                        }
                        (worst, over)
                    }
                    // elastic_i >= elastic_margin × σ_rest_i > σ_rest_i for σ > 0, else the floor.
                    Rule::PerBondMaterial | Rule::PerBondFloor(_) => (f64::NAN, 0),
                };
                let s2 = s2_over == 0 && s2_42_over == 0;
                line += &format!(
                    " s2_corpus_max={s2_max:.3}@{s2_worst} s2_corpus_over={s2_over} s2_seed42_max={s2_42_max:.3} s2_seed42_over={s2_42_over} s1_pass={s1}/2 s2_pass={s2} s3_pass={s3} s4_pass={s4}"
                );
                line += &format!(" robustness={robustness:.3}");
                if s2 && s3 && s4 {
                    passing.push((fm, rule, s1, robustness));
                }
                println!("{line}");
            }
        }
        // Pick: passes s2-s4, then the most s1 members, then the smallest fatal margin (loaded
        // bonds stay breakable by weight), then the largest robustness.
        for &(fm, rule, s1, robustness) in &passing {
            println!(
                "PROBE calib passing variant={variant:?} rule={rule:?} fatal_margin={fm} s1_pass={s1}/2 robustness={robustness:.3}"
            );
        }
        let pick = passing.iter().copied().max_by(|a, b| {
            a.2.cmp(&b.2)
                .then(b.0.total_cmp(&a.0))
                .then(a.3.total_cmp(&b.3))
        });
        match pick {
            Some((fm, rule, s1, robustness)) => {
                let table = rule_table(rule, &summaries[v], em, fm);
                println!(
                    "PROBE calib pick variant={variant:?} rule={rule:?} elastic_margin={em:.4} fatal_margin={fm} s1_pass={s1}/2 robustness={robustness:.3} passing_combinations={} table={table:?}",
                    passing.len()
                );
            }
            None => println!(
                "PROBE calib pick variant={variant:?} none: no rule and margin passes s2, s3 and s4"
            ),
        }
    }
}

/// Max `|σ - σ_ref|` over bonds and modes, over the max reference stress; and the two maxima.
fn stress_error(
    graph: &StressGraph,
    values: &[[f64; 6]],
    reference: &[[f64; 6]],
) -> (f64, f64, f64) {
    let (mut err, mut max, mut max_ref) = (0.0f64, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for ((bond, v), r) in graph.bonds().iter().zip(values).zip(reference) {
        let s = bond_stress(bond, ang(v), lin(v));
        let sr = bond_stress(bond, ang(r), lin(r));
        for m in Mode::ALL {
            err = err.max((s.get(m) - sr.get(m)).abs());
            max = max.max(s.get(m));
            max_ref = max_ref.max(sr.get(m));
        }
    }
    (err / max_ref, max, max_ref)
}

/// Accuracy and cost of the runtime path against the tolerance: intact cold (the precompute) and
/// warm after one level-0 corner column removed, `f32` vs the `f64` 1e-10 reference.
#[test]
#[ignore = "release probe: tolerance sweep"]
fn tolerance_sweep() {
    let members = [
        t(10, 1),
        t(30, 2),
        Member::Seed42(759),
        Member::Seed42(698),
        Member::Seed42(876),
    ];
    let jobs: Vec<(Member, Variant)> = members
        .iter()
        .flat_map(|&m| variants().into_iter().map(move |v| (m, v)))
        .collect();
    let lines = par_map(jobs.len(), |i| {
        let (member, variant) = jobs[i];
        let s = member.structure();
        let intact = stress::gravity_graph(&s);
        let node = intact
            .node_of_block(grid_column(&s, 0, 0, 0))
            .expect("corner column");
        let mut edited = intact.clone();
        edited.remove_node(node);
        let ref_intact = solve_f64(&intact, variant, REFERENCE_TOLERANCE);
        let ref_edited = solve_f64(&edited, variant, REFERENCE_TOLERANCE);
        let mut out = Vec::new();
        for tol in [1e-3, 1e-4, 1e-5, 1e-6] {
            let t0 = Instant::now();
            let pre = precompute(&s, variant, tol);
            let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
            let cold = of_anglin(&pre.values);
            let (cl, ca) = rel_error(&cold, &ref_intact);
            let (cs, cmax, cref) = stress_error(&intact, &cold, &ref_intact);
            let mut solve = GravitySolve::from_precomputed(intact.clone(), variant, tol, &pre);
            solve.queue(Change::RemoveNode(node));
            let t0 = Instant::now();
            let warm_it = converge(&mut solve);
            let warm_ms = t0.elapsed().as_secs_f64() * 1e3;
            let warm = of_anglin(&solve.last_converged().values);
            let (wl, wa) = rel_error(&warm, &ref_edited);
            let (ws, wmax, wref) = stress_error(&edited, &warm, &ref_edited);
            out.push(format!(
                "PROBE calib tol member={} variant={variant:?} tol={tol:e} cold_it={} cold_ms={cold_ms:.1} cold_lin={cl:.4} cold_ang={ca:.4} cold_stress={cs:.4} cold_max_stress={cmax:.4e} ref_max_stress={cref:.4e} warm_it={warm_it} warm_ms={warm_ms:.1} warm_lin={wl:.4} warm_ang={wa:.4} warm_stress={ws:.4} warm_max_stress={wmax:.4e} ref_warm_max_stress={wref:.4e}",
                member.name(),
                pre.iterations
            ));
        }
        out
    });
    for l in lines.iter().flatten() {
        println!("{l}");
    }
}
