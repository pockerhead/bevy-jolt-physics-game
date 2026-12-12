//! Whole-body loads (S5a): a free body loaded by d'Alembert's inertial forces and the contact
//! reaction that balances them is solved exactly by the direct solver.
//!
//! - `w1_dalembert_cut`: the top of t10x2x2 (every level-0 column removed: no ground bond) decelerated
//!   at 50 g against a reaction on its bottom slabs: the force across every horizontal cut is the
//!   load of the part above the cut, within 1e-6 of the total load, in both metrics.

use crate::common::*;
use glam::DVec3;
use stress::{DirectSolver, LoadKey, LoadSource};
use structure::BlockKind;

#[test]
fn w1_dalembert_cut() {
    for stiffness in [true, false] {
        dalembert_cut(stiffness);
    }
}

fn dalembert_cut(stiffness: bool) {
    let s = t(10, 2).structure();
    let mut g = gravity_graph(&s);
    for (i, b) in s.blocks().iter().enumerate() {
        if b.kind == BlockKind::Column && b.level == 0 {
            g.remove_node(g.node_of_block(i as u32).expect("column"));
        }
    }
    assert!(
        g.bonds().iter().all(|b| b.b.is_some()),
        "GATE BROKEN: a ground bond is left"
    );
    // Blocks the removed columns held alone (their own free components) are not part of the top.
    let mut bonded = vec![false; g.node_count()];
    for b in g.bonds() {
        bonded[b.a as usize] = true;
        bonded[b.b.expect("free") as usize] = true;
    }
    for n in 0..g.node_count() as u32 {
        if g.is_alive(n) && !bonded[n as usize] {
            g.remove_node(n);
        }
    }
    for (i, _) in g.loads().to_vec().iter().enumerate().rev() {
        let key = g.loads()[i].0;
        g.clear_load(key);
    }
    let a = DVec3::new(0.0, 50.0 * structure::G, 0.0);
    let gravity = DVec3::new(0.0, -structure::G, 0.0);
    let mut source = 0;
    let mut total = DVec3::ZERO;
    let live: Vec<u32> = (0..g.node_count() as u32)
        .filter(|&n| g.is_alive(n))
        .collect();
    for &n in &live {
        let node = g.nodes()[n as usize];
        let f = node.mass * (gravity - a);
        total += f;
        source += 1;
        g.set_load(
            LoadKey {
                node: n,
                source: LoadSource::Transient(source),
            },
            f,
            DVec3::ZERO,
            node.com,
        );
    }
    let bottom: Vec<u32> = live
        .iter()
        .copied()
        .filter(|&n| {
            let b = &s.blocks()[g.block_of_node(n) as usize];
            b.kind == BlockKind::Slab && b.level == 0
        })
        .collect();
    assert!(!bottom.is_empty(), "GATE BROKEN: no bottom slab");
    for &n in &bottom {
        source += 1;
        let node = g.nodes()[n as usize];
        g.set_load(
            LoadKey {
                node: n,
                source: LoadSource::Transient(source),
            },
            -total / bottom.len() as f64,
            DVec3::ZERO,
            node.com,
        );
    }
    let mut solver = DirectSolver::new(stiffness);
    solver.solve(&g);
    let j = solver.impulses_f64();
    let loads = g.node_loads();
    let nodes = g.nodes();
    for level in [1u32, 3, 6, 9] {
        let y_cut = s
            .blocks()
            .iter()
            .filter(|b| b.kind == BlockKind::Column && b.level == level)
            .map(|b| f64::from(b.center.y - b.half_extents.y))
            .fold(f64::MAX, f64::min)
            - 0.01;
        let above = |n: u32| nodes[n as usize].com.y > y_cut;
        let mut through = DVec3::ZERO;
        for (bond, v) in g.bonds().iter().zip(j) {
            let b = bond.b.expect("free");
            if above(bond.a) && !above(b) {
                through += lin(v);
            } else if above(b) && !above(bond.a) {
                through -= lin(v);
            }
        }
        // The bonds across the cut hold the part above against its loads.
        let expected: DVec3 = -live
            .iter()
            .filter(|&&n| g.is_alive(n) && above(n))
            .map(|&n| loads[n as usize].force)
            .sum::<DVec3>();
        let err = (through - expected).length() / total.length();
        println!(
            "PROBE law=W1 stiffness={stiffness} cut_below_level={level} through_y={:.4e} expected_y={:.4e} err={err:.2e}",
            through.y, expected.y
        );
        assert!(err <= 1e-6, "stiffness={stiffness} cut {level}: err {err}");
    }
}
