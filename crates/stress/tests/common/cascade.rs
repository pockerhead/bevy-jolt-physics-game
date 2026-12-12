//! A gravity cascade through the runtime path, the model D rule without the game: the intact
//! precompute, a removal, then epochs until one breaks nothing. Each epoch is decided as the game
//! decides it (`advance.rs` `decide`): Blast's damage rule on every bond of a grounded component;
//! the broken bonds and every node cut off the ground (it would leave as an island, no caps) leave
//! the graph at the next epoch.

use super::lin;
use std::time::Instant;
use stress::{
    AngLin6, BondLimits, Change, DirectReport, GravitySolve, Precomputed, StressConfig,
    StressGraph, Variant, damaged_health, iteration_cap, precompute, resolve_limits, stress_of,
};
use structure::Structure;

/// One decided epoch.
#[derive(Clone, Debug)]
pub struct Epoch {
    pub epoch: u64,
    /// The full graph the epoch was solved on (unpruned).
    pub graph: StressGraph,
    /// The decided values, one per graph bond.
    pub values: Vec<AngLin6>,
    /// Broken bonds with their health before the decision.
    pub broken: Vec<(u32, f64)>,
    /// Health of every structure bond before the decision.
    pub health: Vec<f64>,
    /// Solve calls and wall time of the epoch (apply, prune and solve).
    pub calls: u32,
    pub iterations: u64,
    pub ms: f64,
    pub direct: Option<DirectReport>,
}

pub struct Cascade {
    pub epochs: Vec<Epoch>,
    /// Limits per structure bond id (bonds outside the intact graph: none).
    pub limits: Vec<Option<BondLimits>>,
    /// The last epoch broke nothing.
    pub terminal: bool,
    pub precompute_ms: f64,
}

impl Cascade {
    pub fn limits(&self, id: u32) -> &BondLimits {
        self.limits[id as usize]
            .as_ref()
            .expect("a bond of the intact graph")
    }
}

/// The intact solve and the limits of `structure` under `cfg`, as the game's precompute.
pub fn rest(structure: &Structure, cfg: &StressConfig) -> (Precomputed, Vec<Option<BondLimits>>) {
    let pre = precompute(structure, cfg.variant, cfg.precompute_tolerance);
    assert!(
        pre.converged,
        "GATE BROKEN: the precompute did not converge"
    );
    let intact = stress::gravity_graph(structure);
    let resolved = resolve_limits(&intact, &pre.values, &cfg.limits, &cfg.calibration);
    let mut limits = vec![None; structure.bonds().len()];
    for (bond, l) in intact.bonds().iter().zip(resolved) {
        limits[bond.id as usize] = Some(l);
    }
    (pre, limits)
}

/// Nodes of `graph` (after the removal of `broken`) not connected to a ground bond.
fn cut_off(graph: &StressGraph, broken: &[u32]) -> Vec<u32> {
    let mut after = graph.clone();
    for &id in broken {
        after.remove_bond(id);
    }
    let anchors: Vec<u32> = after
        .bonds()
        .iter()
        .filter(|b| b.b.is_none())
        .map(|b| b.a)
        .collect();
    let hops = after.hops(&anchors);
    (0..after.node_count() as u32)
        .filter(|&n| after.is_alive(n) && hops[n as usize] == u32::MAX)
        .collect()
}

/// Decides the converged epoch of `solve`; returns the broken bonds with their health before.
fn decide(
    solve: &GravitySolve,
    health: &mut [f64],
    limits: &[Option<BondLimits>],
) -> Vec<(u32, f64)> {
    let converged = solve.last_converged();
    let graph = solve.graph();
    let anchors: Vec<u32> = graph
        .bonds()
        .iter()
        .filter(|b| b.b.is_none())
        .map(|b| b.a)
        .collect();
    let grounded = graph.hops(&anchors);
    let mut broken = Vec::new();
    for (bond, value) in graph.bonds().iter().zip(converged.values.iter()) {
        if grounded[bond.a as usize] == u32::MAX {
            continue;
        }
        let limits = limits[bond.id as usize]
            .as_ref()
            .expect("a bond of the intact graph");
        let before = health[bond.id as usize];
        let after = damaged_health(before, &stress_of(bond, value), limits);
        if after <= 0.0 {
            broken.push((bond.id, before));
            health[bond.id as usize] = 0.0;
        } else {
            health[bond.id as usize] = after;
        }
    }
    broken
}

/// Runs the cascade of `structure` after the removal of `blocks` (and of every node they cut off
/// the ground), at most `max_epochs` epochs after the intact one.
pub fn cascade(
    structure: &Structure,
    cfg: &StressConfig,
    variant: Variant,
    tolerance: f64,
    blocks: &[u32],
    max_epochs: usize,
) -> Cascade {
    let mut cfg_v = cfg.clone();
    cfg_v.variant = variant;
    let start = Instant::now();
    let (pre, limits) = rest(structure, &cfg_v);
    let precompute_ms = start.elapsed().as_secs_f64() * 1e3;
    let intact = stress::gravity_graph(structure);
    let mut solve = GravitySolve::from_precomputed(intact.clone(), variant, tolerance, &pre);
    let mut health = vec![1.0; structure.bonds().len()];
    let mut epochs = Vec::new();
    // Epoch 1 (the intact precompute) is decided before any change, as at first touch.
    let before = health.clone();
    let broken = decide(&solve, &mut health, &limits);
    epochs.push(Epoch {
        epoch: 1,
        graph: solve.graph().clone(),
        values: solve.last_converged().values.to_vec(),
        broken: broken.clone(),
        health: before,
        calls: 0,
        iterations: 0,
        ms: 0.0,
        direct: None,
    });
    let mut removed: Vec<u32> = blocks
        .iter()
        .map(|&b| {
            intact
                .node_of_block(b)
                .expect("GATE BROKEN: block is not a live node")
        })
        .collect();
    let ids: Vec<u32> = broken.iter().map(|b| b.0).collect();
    let mut probe = intact.clone();
    for &n in &removed {
        probe.remove_node(n);
    }
    removed.extend(cut_off(&probe, &ids));
    for &id in &ids {
        solve.queue(Change::RemoveBond(id));
    }
    for n in removed {
        solve.queue(Change::RemoveNode(n));
    }
    let mut terminal = false;
    for _ in 0..max_epochs {
        let start = Instant::now();
        let (mut calls, mut iterations) = (0u32, 0u64);
        loop {
            let outcome = solve.advance(iteration_cap(solve.core()));
            calls += 1;
            iterations += u64::from(outcome.iterations);
            if outcome.decide {
                break;
            }
            assert!(
                calls < 64,
                "GATE BROKEN: an epoch did not converge in 64 calls"
            );
        }
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let before = health.clone();
        let broken = decide(&solve, &mut health, &limits);
        let ids: Vec<u32> = broken.iter().map(|b| b.0).collect();
        let cut = cut_off(solve.graph(), &ids);
        epochs.push(Epoch {
            epoch: solve.last_converged().epoch,
            graph: solve.graph().clone(),
            values: solve.last_converged().values.to_vec(),
            broken,
            health: before,
            calls,
            iterations,
            ms,
            direct: solve.direct_report(),
        });
        if ids.is_empty() {
            terminal = true;
            break;
        }
        for &id in &ids {
            solve.queue(Change::RemoveBond(id));
        }
        for n in cut {
            solve.queue(Change::RemoveNode(n));
        }
    }
    Cascade {
        epochs,
        limits,
        terminal,
        precompute_ms,
    }
}

/// Agreement of an epoch's decided values with a reference solve of its graph.
#[derive(Clone, Copy, Debug, Default)]
pub struct Agreement {
    /// Largest bond-force (moment) error over the largest reference bond force (moment).
    pub force_error: f64,
    pub moment_error: f64,
    /// Breaks whose reference multiplier on the remaining area is under `1 / (1 + bound)`.
    pub unconfirmed: usize,
    /// Bonds the reference breaks (multiplier on the remaining area >= `1 + bound`, health as the
    /// epoch found it) that the epoch did not break.
    pub missed: usize,
}

/// Compares `epoch` with `reference` (one value per graph bond, physical) on bonds of grounded
/// components.
pub fn agreement(
    epoch: &Epoch,
    reference: &[[f64; 6]],
    cascade: &Cascade,
    bound: f64,
) -> Agreement {
    let graph = &epoch.graph;
    let anchors: Vec<u32> = graph
        .bonds()
        .iter()
        .filter(|b| b.b.is_none())
        .map(|b| b.a)
        .collect();
    let grounded = graph.hops(&anchors);
    let ang = |v: &[f64; 6]| glam::DVec3::new(v[0], v[1], v[2]);
    let (mut max_l, mut max_a, mut err_l, mut err_a) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut a = Agreement::default();
    for ((bond, value), r) in graph.bonds().iter().zip(&epoch.values).zip(reference) {
        if grounded[bond.a as usize] == u32::MAX {
            continue;
        }
        let v = value.to_array();
        max_l = max_l.max(lin(r).length());
        max_a = max_a.max(ang(r).length());
        err_l = err_l.max((lin(&v) - lin(r)).length());
        err_a = err_a.max((ang(&v) - ang(r)).length());
        let limits = cascade.limits(bond.id);
        let before = epoch.health[bond.id as usize];
        let on = stress_of(bond, &AngLin6::from_array(*r)).on_remaining(before);
        let multiplier = limits.multiplier(&on);
        let broke = epoch.broken.iter().any(|(id, _)| *id == bond.id);
        if broke && multiplier < 1.0 / (1.0 + bound) {
            a.unconfirmed += 1;
        }
        if !broke && multiplier >= 1.0 + bound {
            a.missed += 1;
        }
    }
    a.force_error = err_l / max_l.max(f64::MIN_POSITIVE);
    a.moment_error = err_a / max_a.max(f64::MIN_POSITIVE);
    a
}
