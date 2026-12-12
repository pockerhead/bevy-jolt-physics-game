//! The intact precompute and the gravity solve started from it.

use crate::common;

use common::*;
use stress::{Change, GravitySolve, SolveState, Variant, precompute};
use structure::BlockKind;

const TOLERANCE: f64 = 1e-3;
const PRECOMPUTE_TOLERANCE: f64 = 1e-4;

fn bits(values: &[stress::AngLin6]) -> Vec<[u32; 6]> {
    values
        .iter()
        .map(|v| {
            [
                v.ang.x.to_bits(),
                v.ang.y.to_bits(),
                v.ang.z.to_bits(),
                v.lin.x.to_bits(),
                v.lin.y.to_bits(),
                v.lin.z.to_bits(),
            ]
        })
        .collect()
}

/// The precompute is a pure function: bit-equal on this thread and on another one.
#[test]
fn precompute_is_bit_equal_across_threads() {
    let s = t(10, 2).structure();
    let here = precompute(&s, Variant::Blast, PRECOMPUTE_TOLERANCE);
    let there = std::thread::scope(|scope| {
        scope
            .spawn(|| precompute(&s, Variant::Blast, PRECOMPUTE_TOLERANCE))
            .join()
            .unwrap()
    });
    assert!(here.converged);
    assert_eq!(here.bond_ids, there.bond_ids);
    assert_eq!(bits(&here.values), bits(&there.values));
    assert_eq!(here.iterations, there.iterations);
}

/// Started from the precompute, the gravity solve is converged at epoch 1 with the precomputed
/// values, and its next epoch (after a column removal) converges on the same bonds as a cold solve
/// of the edited graph (warm is not always faster: t30x1x1 takes 342 warm vs 286 cold iterations,
/// `scratch/s1b-calibrate-2.log`).
#[test]
fn gravity_solve_from_the_precompute() {
    let s = t(10, 2).structure();
    let pre = precompute(&s, Variant::Blast, PRECOMPUTE_TOLERANCE);
    let graph = stress::gravity_graph(&s);
    let mut solve = GravitySolve::from_precomputed(graph.clone(), Variant::Blast, TOLERANCE, &pre);
    assert_eq!(solve.state(), SolveState::Converged);
    assert_eq!(solve.epoch(), 1);
    assert_eq!(bits(&solve.last_converged().values), bits(&pre.values));
    let idle = solve.advance(100);
    assert_eq!((idle.iterations, idle.decide), (0, false));

    let column = node_of(&s, &graph, BlockKind::Column, 0);
    solve.queue(Change::RemoveNode(column));
    let mut warm_iterations = 0;
    let mut decided = false;
    for _ in 0..100 {
        let outcome = solve.advance(50);
        warm_iterations += outcome.iterations;
        if outcome.decide {
            decided = true;
            break;
        }
    }
    assert!(decided, "the warm epoch did not converge");
    assert_eq!(solve.epoch(), 2);

    let mut edited = graph;
    edited.remove_node(column);
    let mut cold = GravitySolve::new(edited, Variant::Blast, TOLERANCE);
    let cold_outcome = cold.advance(100_000);
    assert!(cold_outcome.decide);
    println!(
        "PROBE precompute warm_it={warm_iterations} cold_it={}",
        cold_outcome.iterations
    );
    assert_eq!(
        solve.last_converged().bond_ids,
        cold.last_converged().bond_ids
    );
}
