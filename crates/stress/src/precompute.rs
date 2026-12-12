//! The intact gravity solve of a building, run once at city load (on a task pool or inline): the
//! anchored graph with gravity, pruned, solved cold (CGNR in `f32` to the precompute tolerance, or
//! the direct solve of a direct variant). A pure function of its inputs, so a pool task and an
//! inline call give bit-equal values.

use crate::AngLin6;
use crate::cgnr::Variant;
use crate::epoch::GravitySolve;
use crate::graph::StressGraph;
use std::sync::Arc;
use structure::Structure;

/// The intact solve: one value per bond of [`gravity_graph`], ascending structure-bond id.
#[derive(Clone, Debug)]
pub struct Precomputed {
    pub bond_ids: Arc<[u32]>,
    pub values: Arc<[AngLin6]>,
    pub iterations: u32,
    /// False if the iteration cap ran out first (the values are the last iterate).
    pub converged: bool,
    /// The direct solve's flop estimate ([`crate::DirectReport::flops`]); 0 for CGNR variants.
    pub flops: f64,
}

/// The intact anchored graph of `structure` with gravity on every block.
pub fn gravity_graph(structure: &Structure) -> StressGraph {
    let gone = vec![false; structure.blocks().len()];
    let mut graph = StressGraph::build(structure, &structure.intact_state(), &gone);
    graph.add_gravity();
    graph
}

/// Blast's default iteration cap (`stress.cpp:224`): `6 × max(nodes, bonds)`.
pub fn iteration_cap(graph: &StressGraph) -> u32 {
    let n = graph.node_count().max(graph.bonds().len()).max(1);
    u32::try_from(6 * n).unwrap_or(u32::MAX)
}

/// Solves the intact building cold through the runtime path (`f32` CGNR to `tolerance`, or the
/// direct solve for a [`Variant::direct`] variant; pruning).
pub fn precompute(structure: &Structure, variant: Variant, tolerance: f64) -> Precomputed {
    let mut solve = GravitySolve::new(gravity_graph(structure), variant, tolerance);
    let cap = iteration_cap(solve.core());
    let outcome = solve.advance(cap);
    let flops = solve.direct_report().map_or(0.0, |r| r.flops);
    let converged = solve.last_converged();
    if outcome.decide {
        Precomputed {
            bond_ids: converged.bond_ids.clone(),
            values: converged.values.clone(),
            iterations: outcome.iterations,
            converged: true,
            flops,
        }
    } else {
        let (bond_ids, values) = solve.current_values();
        Precomputed {
            bond_ids: bond_ids.into(),
            values: values.into(),
            iterations: outcome.iterations,
            converged: false,
            flops,
        }
    }
}
