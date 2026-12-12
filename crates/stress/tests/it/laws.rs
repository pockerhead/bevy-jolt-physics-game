//! Laws of the stress solver (S1a): equilibrium, determinate leaves, inertia relief, impact
//! classes, symmetry, warm and cold accuracy, hot resume, determinism, pruning and the epoch rules.
//! Each law prints `PROBE` lines with its measured numbers (`--nocapture`).
//! `laws_full` (`#[ignore]`, release) repeats the corpus laws on the full corpus.

use crate::common;

use common::*;
use glam::{DMat3, DVec3};
use stress::{
    Change, GravitySolve, ImpactClass, LoadKey, LoadSource, SolveState, Solver, Start, StressGraph,
    Variant, prune,
};
use structure::{BlockKind, BondKind, G, Structure};

const VARIANTS: [Variant; 2] = [Variant::Blast, Variant::StiffnessWeighted];
/// Runtime gravity tolerance (`|B^T r| / |b|`).
const RUNTIME_TOLERANCE: f64 = 1e-3;
/// Precompute tolerance of the intact solve.
const PRECOMPUTE_TOLERANCE: f64 = 1e-4;
/// Bounds of L7, of the max bond force: 1.25 x the S1b measured max over the S1a full corpus after a
/// level-0 corner column removal at the runtime tolerance (warm 0.1420, cold 0.1252, both t10x1x1,
/// `calibrate.rs` `PROBE calib bounds variant=Blast`).
const WARM_BOUND: f64 = 0.178;
const COLD_BOUND: f64 = 0.157;
/// Equilibrium and pruning laws solve in `f64` this far: at 1e-6 the overturning mode of a slender
/// tower under an off-centre load still misses 17% of its moment (t30x1x1); at 1e-8 the t40x1x1
/// pruned and unpruned solves differ by 0.7% in moment.
const EQUILIBRIUM_TOLERANCE: f64 = 1e-10;

fn ground_sum(graph: &StressGraph, values: &[[f64; 6]]) -> DVec3 {
    graph
        .bonds()
        .iter()
        .zip(values)
        .filter(|(b, _)| b.b.is_none())
        .map(|(_, v)| lin(v))
        .sum()
}

fn total_weight(graph: &StressGraph) -> f64 {
    (0..graph.node_count())
        .filter(|&i| graph.is_alive(i as u32))
        .map(|i| graph.nodes()[i].mass * G)
        .sum()
}

/// L1: the ground bonds carry the total weight.
fn force_equilibrium(member: Member) {
    let s = member.structure();
    let g = gravity_graph(&s);
    let weight = total_weight(&g);
    for variant in VARIANTS {
        let j = solve_f64(&g, variant, EQUILIBRIUM_TOLERANCE);
        let sum = ground_sum(&g, &j);
        let err = (sum - DVec3::new(0.0, weight, 0.0)).length() / weight;
        println!(
            "PROBE law=L1 member={} variant={variant:?} bonds={} ground_sum/weight={:.7} err={err:.2e}",
            member.name(),
            g.bonds().len(),
            sum.y / weight
        );
        assert!(
            err <= 1e-3,
            "{}: {variant:?} ground sum err {err}",
            member.name()
        );
    }
}

/// L2: the ground reaction moment about the origin balances the weight's moment.
fn moment_equilibrium(member: Member, dead_load: bool) {
    let s = member.structure();
    let mut g = gravity_graph(&s);
    if dead_load {
        // A corner column of level 1 carries 50 t: no symmetry left to cancel a coupling error.
        let corner = node_of(&s, &g, BlockKind::Column, 1);
        let com = g.nodes()[corner as usize].com;
        g.set_load(
            LoadKey {
                node: corner,
                source: LoadSource::Dead(1),
            },
            DVec3::new(0.0, -50_000.0 * G, 0.0),
            DVec3::ZERO,
            com,
        );
    }
    let loads = g.node_loads();
    let mut expected = DVec3::ZERO;
    let mut scale = 0.0;
    for (i, node) in g.nodes().iter().enumerate() {
        let m = node.com.cross(loads[i].force) + loads[i].torque;
        expected -= m;
        scale += m.length();
    }
    for variant in VARIANTS {
        let j = solve_f64(&g, variant, EQUILIBRIUM_TOLERANCE);
        let reaction: DVec3 = g
            .bonds()
            .iter()
            .zip(&j)
            .filter(|(b, _)| b.b.is_none())
            .map(|(b, v)| ang(v) + b.centroid.cross(lin(v)))
            .sum();
        let err = (reaction - expected).length();
        println!(
            "PROBE law=L2 member={} dead_load={dead_load} variant={variant:?} |expected|={:.4e} scale={scale:.4e} err/|expected|={:.2e} err/scale={:.2e}",
            member.name(),
            expected.length(),
            err / expected.length(),
            err / scale
        );
        // A symmetric scene balances to ~0 about the origin: judged against the moments it sums.
        let reference = if dead_load { expected.length() } else { scale };
        assert!(
            err <= 1e-3 * reference,
            "{}: {variant:?} moment err {err} vs {reference}",
            member.name()
        );
    }
}

/// L5 (i): a lateral hit on a level-0 column, anchored subgraph k = 6, loads its ground bonds.
fn anchored_impact(member: Member) {
    let s = member.structure();
    let g = gravity_graph(&s);
    let hit = node_of(&s, &g, BlockKind::Column, 0);
    assert_eq!(g.impact_class(hit), ImpactClass::Anchored);
    let mut sub = g.subgraph(&[hit], 6, true);
    let f = 1.0e6;
    let local = sub
        .node_of_block(g.block_of_node(hit))
        .expect("hit in subgraph");
    let com = sub.nodes()[local as usize].com;
    sub.set_load(
        LoadKey {
            node: local,
            source: LoadSource::Transient(0),
        },
        DVec3::new(f, 0.0, 0.0),
        DVec3::ZERO,
        com,
    );
    let j = solve_f32(&sub, Variant::Blast, RUNTIME_TOLERANCE);
    let ground: f64 = sub
        .bonds()
        .iter()
        .zip(&j)
        .filter(|(b, _)| b.b.is_none())
        .map(|(_, v)| f64::from(v.lin.length()))
        .sum();
    println!(
        "PROBE law=L5i member={} sub_bonds={} ground_sum/F={:.4}",
        member.name(),
        sub.bonds().len(),
        ground / f
    );
    assert!(ground >= 0.5 * f, "{}: ground {ground}", member.name());
}

/// L7: after removing a level-0 column, warm and cold `f32` solves at the runtime tolerance reach
/// the `f64` reference of a graph built fresh from the same state.
fn warm_cold_vs_reference(member: Member) {
    let s = member.structure();
    let mut g = gravity_graph(&s);
    let mut solver = Solver::<f32>::new(&g, Variant::Blast);
    let pre = solver.solve(&g, Start::Cold, cap(&g), PRECOMPUTE_TOLERANCE);
    assert!(pre.converged, "GATE BROKEN: intact solve {pre:?}");
    let column = node_of(&s, &g, BlockKind::Column, 0);
    let block = g.block_of_node(column);
    assert!(g.remove_node(column));

    let warm = solver.solve(&g, Start::Warm, cap(&g), RUNTIME_TOLERANCE);
    let j_warm = solver.impulses();
    let mut cold_solver = Solver::<f32>::new(&g, Variant::Blast);
    let cold = cold_solver.solve(&g, Start::Cold, cap(&g), RUNTIME_TOLERANCE);
    let j_cold = cold_solver.impulses();

    let mut state = s.intact_state();
    state.remove_block(&s, block);
    let mut gone = vec![false; s.blocks().len()];
    gone[block as usize] = true;
    let mut fresh = StressGraph::build_with_scales(&s, &state, &gone, g.scales());
    fresh.add_gravity();
    let j_ref = solve_f64(&fresh, Variant::Blast, 1e-7);
    let ids = |graph: &StressGraph| graph.bonds().iter().map(|b| b.id).collect::<Vec<_>>();
    assert_eq!(
        ids(&g),
        ids(&fresh),
        "edited and fresh graphs differ in bonds"
    );

    let max_ref = j_ref.iter().map(|v| lin(v).length()).fold(0.0, f64::max);
    let err = |j: &[stress::AngLin6]| {
        j.iter()
            .zip(&j_ref)
            .map(|(a, r)| (lin(&a.to_array()) - lin(r)).length())
            .fold(0.0, f64::max)
            / max_ref
    };
    let (e_warm, e_cold) = (err(&j_warm), err(&j_cold));
    println!(
        "PROBE law=L7 member={} bonds={} warm_it={} cold_it={} warm_err/max={e_warm:.4} cold_err/max={e_cold:.4}",
        member.name(),
        g.bonds().len(),
        warm.iterations,
        cold.iterations
    );
    assert!(warm.converged && cold.converged, "{warm:?} {cold:?}");
    assert!(g.same_content(&fresh), "edited graph differs from fresh");
    assert!(e_warm <= WARM_BOUND, "{}: warm err {e_warm}", member.name());
    assert!(e_cold <= COLD_BOUND, "{}: cold err {e_cold}", member.name());
}

/// L10: a pruned solve (core + closed-form leaves) equals the unpruned anchored solve.
fn pruning(member: Member) {
    let s = member.structure();
    let g = gravity_graph(&s);
    let full = solve_f64(&g, Variant::Blast, EQUILIBRIUM_TOLERANCE);
    let p = prune(&g);
    let core = solve_f64(&p.core, Variant::Blast, EQUILIBRIUM_TOLERANCE);
    let mut assembled = vec![None; g.bonds().len()];
    for (b, v) in p.core.bonds().iter().zip(&core) {
        assembled[g.bond_index(b.id).unwrap()] = Some(*v);
    }
    for leaf in &p.leaves {
        let i = g.bond_index(leaf.id).unwrap();
        assert!(assembled[i].is_none(), "bond {} twice", leaf.id);
        assembled[i] = Some(leaf.value);
    }
    let max_lin = full.iter().map(|v| lin(v).length()).fold(0.0, f64::max);
    let max_ang = full.iter().map(|v| ang(v).length()).fold(0.0, f64::max);
    let (mut e_lin, mut e_ang) = (0.0f64, 0.0f64);
    for (a, f) in assembled.iter().zip(&full) {
        let a = a.expect("every bond is in the core or pruned");
        e_lin = e_lin.max((lin(&a) - lin(f)).length());
        e_ang = e_ang.max((ang(&a) - ang(f)).length());
    }
    println!(
        "PROBE law=L10 member={} bonds={} pruned={} lin_err/max={:.2e} ang_err/max={:.2e}",
        member.name(),
        g.bonds().len(),
        p.leaves.len(),
        e_lin / max_lin,
        e_ang / max_ang
    );
    assert!(!p.leaves.is_empty(), "GATE BROKEN: nothing pruned");
    assert!(e_lin <= 1e-3 * max_lin, "{}: lin {e_lin}", member.name());
    assert!(e_ang <= 1e-3 * max_ang, "{}: ang {e_ang}", member.name());
}

#[test]
fn l1_force_equilibrium() {
    for member in CORPUS {
        force_equilibrium(member);
    }
}

#[test]
fn l2_moment_equilibrium() {
    for member in CORPUS {
        moment_equilibrium(member, false);
        moment_equilibrium(member, true);
    }
}

/// L3: a facade leaf's bond carries its weight `m g` and the moment `|(c - x) × m g|`.
#[test]
fn l3_determinate_leaf() {
    let s = t(10, 1).structure();
    let g = gravity_graph(&s);
    let j = solve_f64(&g, Variant::Blast, 1e-8);
    let (mut worst_f, mut worst_m, mut panels) = (0.0f64, 0.0f64, 0);
    for (bond, v) in g.bonds().iter().zip(&j) {
        if bond.kind != BondKind::Attachment {
            continue;
        }
        let (a, b) = (bond.a, bond.b.expect("attachment has two ends"));
        let panel = if s.blocks()[g.block_of_node(b) as usize].kind.is_facade() {
            b
        } else {
            a
        };
        let node = g.nodes()[panel as usize];
        let weight = DVec3::new(0.0, -node.mass * G, 0.0);
        let force = lin(v).length();
        let moment = ang(v).length();
        let expected_moment = (bond.centroid - node.com).cross(weight).length();
        worst_f = worst_f.max((force - weight.length()).abs() / weight.length());
        worst_m = worst_m.max((moment - expected_moment).abs() / expected_moment);
        panels += 1;
    }
    println!(
        "PROBE law=L3 member=t10x1x1 panels={panels} force_rel_err={worst_f:.2e} moment_rel_err={worst_m:.2e}"
    );
    assert!(panels > 0, "GATE BROKEN: no facade panels");
    assert!(worst_f <= 1e-4, "force {worst_f}");
    assert!(worst_m <= 1e-4, "moment {worst_m}");
}

/// L4: a free body under one lateral force: the force across every horizontal cut is the far
/// part's rigid inertial load `Σ m (a + α × (x - c))`, for Blast's mass rows and for the shipped
/// stiffness metric with Jacobi rows (explicit inertia relief).
#[test]
fn l4_inertia_relief() {
    for variant in [Variant::Blast, Variant::StiffnessBlockJacobi] {
        inertia_relief(variant);
    }
}

fn inertia_relief(variant: Variant) {
    let s = t(30, 2).structure();
    let g = gravity_graph(&s);
    let hit = node_of(&s, &g, BlockKind::Column, 20);
    let mut free = g.subgraph(&[hit], u32::MAX, false);
    assert!(free.bonds().iter().all(|b| b.b.is_some()));
    let hit = free.node_of_block(g.block_of_node(hit)).unwrap();
    let f = DVec3::new(1.0e6, 0.0, 0.0);
    let x_hit = free.nodes()[hit as usize].com;
    free.set_load(
        LoadKey {
            node: hit,
            source: LoadSource::Transient(0),
        },
        f,
        DVec3::ZERO,
        x_hit,
    );
    let j = solve_f64(&free, variant, 1e-7);
    let nodes = free.nodes();
    let m_total: f64 = nodes.iter().map(|n| n.mass).sum();
    let c: DVec3 = nodes.iter().map(|n| n.mass * n.com).sum::<DVec3>() / m_total;
    let mut inertia = DMat3::ZERO;
    for n in nodes {
        let r = n.com - c;
        inertia += DMat3::from_diagonal(DVec3::splat(n.inertia + n.mass * r.length_squared()))
            - n.mass * DMat3::from_cols(r * r.x, r * r.y, r * r.z);
    }
    let a = f / m_total;
    let alpha = inertia.inverse() * (x_hit - c).cross(f);
    let level_bottom = |level: u32| {
        s.blocks()
            .iter()
            .filter(|b| b.kind == BlockKind::Column && b.level == level)
            .map(|b| f64::from(b.center.y - b.half_extents.y))
            .fold(f64::MAX, f64::min)
            - 0.01
    };
    for level in [2u32, 10, 19, 21, 25] {
        let y_cut = level_bottom(level);
        let hit_below = x_hit.y < y_cut;
        let far = |node: u32| (nodes[node as usize].com.y < y_cut) != hit_below;
        let mut through = DVec3::ZERO;
        for (bond, v) in free.bonds().iter().zip(&j) {
            let b = bond.b.unwrap();
            if far(bond.a) && !far(b) {
                through += lin(v);
            } else if far(b) && !far(bond.a) {
                through -= lin(v);
            }
        }
        let expected: DVec3 = nodes
            .iter()
            .enumerate()
            .filter(|&(i, _)| far(i as u32))
            .map(|(_, n)| n.mass * (a + alpha.cross(n.com - c)))
            .sum();
        let err = (through - expected).length() / f.length();
        println!(
            "PROBE law=L4 variant={variant:?} member=t30x2x2 cut_below_level={level} through/F={:.4} expected/F={:.4} err/F={err:.2e}",
            through.x / f.x,
            expected.x / f.x
        );
        assert!(err <= 1e-3, "{variant:?} cut {level}: err {err}");
    }
}

/// L13: Jacobi and block-Jacobi rows keep the solution of their metric, on an anchored graph under
/// gravity and on a free graph under a lateral force (`f64`, 1e-10): the max bond-value difference
/// stays under 1e-6 of the max bond value.
#[test]
fn l13_jacobi_rows_keep_the_solution() {
    let s = t(10, 2).structure();
    let anchored = gravity_graph(&s);
    let hit = node_of(&s, &anchored, BlockKind::Column, 5);
    let mut free = anchored.subgraph(&[hit], u32::MAX, false);
    let hit = free.node_of_block(anchored.block_of_node(hit)).unwrap();
    let at = free.nodes()[hit as usize].com;
    free.set_load(
        LoadKey {
            node: hit,
            source: LoadSource::Transient(0),
        },
        DVec3::new(2.0e5, 0.0, 1.0e5),
        DVec3::ZERO,
        at + DVec3::new(0.0, 0.5, 0.0),
    );
    let pairs = [
        (Variant::Blast, Variant::BlastJacobi),
        (Variant::Blast, Variant::BlastBlockJacobi),
        (Variant::StiffnessWeighted, Variant::StiffnessJacobi),
        (Variant::StiffnessWeighted, Variant::StiffnessBlockJacobi),
    ];
    for (name, graph) in [("anchored", &anchored), ("free", &free)] {
        for (mass_rows, jacobi) in pairs {
            let reference = solve_f64(graph, mass_rows, 1e-10);
            let values = solve_f64(graph, jacobi, 1e-10);
            let max = reference
                .iter()
                .flat_map(|v| v.iter().map(|c| c.abs()))
                .fold(0.0, f64::max);
            let diff = reference
                .iter()
                .zip(&values)
                .flat_map(|(r, v)| (0..6).map(move |k| (r[k] - v[k]).abs()))
                .fold(0.0, f64::max);
            println!(
                "PROBE law=L13 graph={name} {mass_rows:?} vs {jacobi:?} max_diff/max={:.2e}",
                diff / max
            );
            assert!(diff <= 1e-6 * max, "{name} {jacobi:?}: {}", diff / max);
        }
    }
}

#[test]
fn l5_impact_class() {
    anchored_impact(t(30, 2));
    anchored_impact(Member::Seed42(541));
    // (ii) A level-2 column of 759 owns no ground bond: free class, no load on the ground.
    let s = Member::Seed42(759).structure();
    let g = gravity_graph(&s);
    let hit = node_of(&s, &g, BlockKind::Column, 2);
    let class = g.impact_class(hit);
    let mut sub = g.subgraph(&[hit], 4, class == ImpactClass::Anchored);
    let local = sub.node_of_block(g.block_of_node(hit)).unwrap();
    let com = sub.nodes()[local as usize].com;
    let f = 1.0e6;
    sub.set_load(
        LoadKey {
            node: local,
            source: LoadSource::Transient(0),
        },
        DVec3::new(f, 0.0, 0.0),
        DVec3::ZERO,
        com,
    );
    let j = solve_f32(&sub, Variant::Blast, RUNTIME_TOLERANCE);
    let ground: f64 = sub
        .bonds()
        .iter()
        .zip(&j)
        .filter(|(b, _)| b.b.is_none())
        .map(|(_, v)| f64::from(v.lin.length()))
        .sum();
    println!(
        "PROBE law=L5ii member=s42b759 class={class:?} sub_bonds={} ground_sum/F={:.4}",
        sub.bonds().len(),
        ground / f
    );
    assert_eq!(ground, 0.0, "free-class hit loads the ground");
}

/// L6: mirror-symmetric tower (no facade: facade leaves hang on one host column per bay, which
/// breaks the mirror), mirrored bonds carry equal force magnitudes.
#[test]
fn l6_mirror_symmetry() {
    let cfg = structure::StructureConfig {
        facade: None,
        ..shipped_config()
    };
    let s: Structure = tower_with(10, 2, &cfg);
    let g = gravity_graph(&s);
    let j = solve_f32(&g, Variant::Blast, PRECOMPUTE_TOLERANCE);
    let max = j.iter().map(|v| v.lin.length()).fold(0.0f32, f32::max);
    for axis in [0usize, 2] {
        let (mut worst, mut pairs) = (0.0f32, 0);
        for (i, bond) in g.bonds().iter().enumerate() {
            let mut mirrored = bond.centroid;
            mirrored[axis] = -mirrored[axis];
            let m = g
                .bonds()
                .iter()
                .position(|o| o.kind == bond.kind && (o.centroid - mirrored).length() < 1e-3)
                .unwrap_or_else(|| panic!("GATE BROKEN: bond {} has no mirror", bond.id));
            worst = worst.max((j[i].lin.length() - j[m].lin.length()).abs());
            pairs += 1;
        }
        println!(
            "PROBE law=L6 member=t10x2x2-nofacade axis={axis} pairs={pairs} worst/max={:.2e}",
            worst / max
        );
        assert!(worst <= 1e-4 * max, "axis {axis}: {worst} vs max {max}");
    }
}

#[test]
fn l7_warm_cold_vs_reference() {
    warm_cold_vs_reference(t(30, 2));
}

/// L8: 8 hot calls of 16 iterations equal one call of 128, bit for bit.
#[test]
fn l8_hot_resume() {
    let s = t(30, 2).structure();
    let g = gravity_graph(&s);
    let mut split = Solver::<f32>::new(&g, Variant::Blast);
    let first = split.solve(&g, Start::Cold, 16, 0.0);
    assert_eq!(first.iterations, 16);
    for _ in 0..7 {
        let report = split.solve(&g, Start::Hot, 16, 0.0);
        assert!(report.hot && report.iterations == 16, "{report:?}");
    }
    let mut whole = Solver::<f32>::new(&g, Variant::Blast);
    let report = whole.solve(&g, Start::Cold, 128, 0.0);
    assert_eq!(report.iterations, 128);
    let bits = |s: &Solver<f32>| {
        s.scaled()
            .iter()
            .flat_map(|e| e.map(f32::to_bits))
            .collect::<Vec<_>>()
    };
    let differing = bits(&split)
        .iter()
        .zip(bits(&whole))
        .filter(|(a, b)| **a != *b)
        .count();
    println!(
        "PROBE law=L8 member=t30x2x2 unknowns={} differing_bits_words={differing}",
        bits(&whole).len()
    );
    assert_eq!(differing, 0);
}

/// L8b: a call that ran no iteration from a fresh start leaves nothing to resume: the next hot
/// call restarts warm (bit-equal to a warm call), not from an unset search direction.
#[test]
fn l8b_hot_after_a_zero_iteration_call_restarts_warm() {
    let s = t(30, 2).structure();
    let g = gravity_graph(&s);
    let mut seeded = Solver::<f32>::new(&g, Variant::Blast);
    seeded.solve(&g, Start::Cold, 0, 0.0);
    let report = seeded.solve(&g, Start::Hot, 16, 0.0);
    assert!(!report.hot, "nothing to resume: {report:?}");
    let mut warm = Solver::<f32>::new(&g, Variant::Blast);
    warm.solve(&g, Start::Warm, 16, 0.0);
    let bits = |s: &Solver<f32>| {
        s.scaled()
            .iter()
            .flat_map(|e| e.map(f32::to_bits))
            .collect::<Vec<_>>()
    };
    assert!(
        seeded.scaled().iter().flatten().all(|v| v.is_finite()),
        "the resumed iterate is not finite"
    );
    assert_eq!(bits(&seeded), bits(&warm));
}

/// L9: bit-equal results over two runs and over a permuted load insertion order. The three loads
/// on one node sum differently in `f64` depending on order (2^-52 relative: 1e17 + 1 rounds away).
#[test]
fn l9_determinism() {
    let s = t(10, 1).structure();
    let run = |order: [usize; 3]| {
        let mut g = gravity_graph(&s);
        let slab = node_of(&s, &g, BlockKind::Slab, 3);
        let com = g.nodes()[slab as usize].com;
        let loads = [1.0e17, 1.0, -1.0e17];
        for i in order {
            g.set_load(
                LoadKey {
                    node: slab,
                    source: LoadSource::Dead(i as u64 + 1),
                },
                DVec3::new(0.0, loads[i], 0.0),
                DVec3::ZERO,
                com,
            );
        }
        let mut solver = Solver::<f32>::new(&g, Variant::Blast);
        solver.solve(&g, Start::Cold, 400, PRECOMPUTE_TOLERANCE);
        solver
            .impulses()
            .iter()
            .flat_map(|v| v.to_array())
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    let a = run([0, 1, 2]);
    let b = run([0, 1, 2]);
    let c = run([2, 0, 1]);
    let differing = a.iter().zip(&c).filter(|(x, y)| x != y).count();
    println!(
        "PROBE law=L9 member=t10x1x1 values={} differing_permuted={differing}",
        a.len()
    );
    assert_eq!(a, b, "two runs differ");
    assert_eq!(differing, 0, "insertion order changes the result");
}

#[test]
fn l10_pruning() {
    pruning(t(10, 1));
    pruning(t(30, 2));
    pruning(Member::Seed42(541));
}

fn converge(gs: &mut GravitySolve) {
    for _ in 0..1000 {
        if gs.advance(100_000).decide {
            return;
        }
    }
    panic!("GATE BROKEN: gravity solve never converged");
}

fn slab_nodes(s: &Structure, g: &StressGraph) -> Vec<u32> {
    s.blocks()
        .iter()
        .enumerate()
        .filter(|(_, b)| b.kind == BlockKind::Slab)
        .filter_map(|(i, _)| g.node_of_block(i as u32))
        .collect()
}

/// L11: with 1 iteration per tick and a 200 t load added every tick, the epoch scheduler still
/// converges.
#[test]
fn l11_epoch_convergence_under_churn() {
    let s = t(30, 2).structure();
    let g = gravity_graph(&s);
    let slabs = slab_nodes(&s, &g);
    let mut gs = GravitySolve::new(g, Variant::Blast, RUNTIME_TOLERANCE);
    converge(&mut gs);
    let (mut decided, mut first) = (0u32, None);
    for tick in 0..256u32 {
        let node = slabs[(tick as usize * 7) % slabs.len()];
        let com = gs.graph().nodes()[node as usize].com;
        gs.queue(Change::SetLoad {
            key: LoadKey {
                node,
                source: LoadSource::Dead(u64::from(tick)),
            },
            force: DVec3::new(0.0, -200_000.0 * G, 0.0),
            torque: DVec3::ZERO,
            at: com,
        });
        if gs.advance(1).decide {
            decided += 1;
            first.get_or_insert(tick);
        }
    }
    println!(
        "PROBE law=L11 member=t30x2x2 ticks=256 epochs_decided={decided} first_decide_tick={first:?}"
    );
    assert!(decided >= 1, "never converged under churn");
}

/// L12: breaks are decided only on converged epochs: after removing a 500 t dead load, no
/// iterate that still carries it is ever judged.
#[test]
fn l12_decisions_only_from_converged_epochs() {
    let s = t(30, 2).structure();
    let base = gravity_graph(&s);
    let slab = node_of(&s, &base, BlockKind::Slab, 10);
    let key = LoadKey {
        node: slab,
        source: LoadSource::Dead(1),
    };
    let mut loaded = base.clone();
    let com = base.nodes()[slab as usize].com;
    loaded.set_load(key, DVec3::new(0.0, -500_000.0 * G, 0.0), DVec3::ZERO, com);

    let mut without = GravitySolve::new(base, Variant::Blast, RUNTIME_TOLERANCE);
    converge(&mut without);
    let mut gs = GravitySolve::new(loaded, Variant::Blast, RUNTIME_TOLERANCE);
    converge(&mut gs);
    assert_eq!(gs.state(), SolveState::Converged);
    let with_load = gs.last_converged().clone();
    let free_load = without.last_converged().clone();
    assert_eq!(with_load.bond_ids, free_load.bond_ids);
    // Limits (test config) halfway between the slab's bond forces with and without the load.
    let mut limits = Vec::new();
    for (i, bond) in gs.graph().bonds().iter().enumerate() {
        if bond.a != slab && bond.b != Some(slab) {
            continue;
        }
        let (w, o) = (
            with_load.values[i].lin.length(),
            free_load.values[i].lin.length(),
        );
        if w > 1.2 * o {
            limits.push((i, (w + o) / 2.0));
        }
    }
    assert!(
        !limits.is_empty(),
        "GATE BROKEN: no slab bond changes with the load"
    );
    gs.queue(Change::ClearLoad(key));
    let (mut decided, mut broken, mut ticks_to_decide) = (0u32, 0u32, None);
    for tick in 0..4096u32 {
        let outcome = gs.advance(1);
        if outcome.decide {
            decided += 1;
            ticks_to_decide.get_or_insert(tick);
            let values = &gs.last_converged().values;
            broken += limits
                .iter()
                .filter(|&&(i, limit)| values[i].lin.length() > limit)
                .count() as u32;
        }
    }
    println!(
        "PROBE law=L12 member=t30x2x2 limited_bonds={} decided={decided} ticks_to_decide={ticks_to_decide:?} broken={broken}",
        limits.len()
    );
    assert!(
        decided >= 1,
        "GATE BROKEN: never converged after the load removal"
    );
    assert_eq!(
        broken, 0,
        "a bond broke on an iterate that still carried the load"
    );
}

/// The corpus laws on the full corpus (release).
#[test]
#[ignore = "release: full corpus"]
fn laws_full() {
    for member in CORPUS.iter().chain(&FULL_EXTRA).copied() {
        force_equilibrium(member);
        moment_equilibrium(member, false);
        moment_equilibrium(member, true);
        anchored_impact(member);
        pruning(member);
    }
    for member in [t(30, 2), Member::Seed42(759)] {
        warm_cold_vs_reference(member);
    }
}
