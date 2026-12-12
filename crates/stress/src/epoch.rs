//! The per-building gravity solve under a fixed per-tick iteration budget. Changes (removals, load
//! changes) are queued and applied together only once the solve in flight has converged: one batch
//! = one epoch. Restarting on every change starves the solve when changes come every tick (probe:
//! building 876, 6 iterations per tick, a change every tick: 0 converged ticks of 160 with a restart
//! on every change, 71 converged epochs with batching). Breaks are decided only on a converged
//! epoch, on a load case that existed when the epoch started.
//!
//! A [`Variant::direct`] variant solves each epoch in one call by the sparse direct solver
//! ([`DirectSolver`]); the iteration budget does not apply to it.

use crate::AngLin6;
use crate::cgnr::{Solver, Start, Variant};
use crate::direct::{DirectReport, DirectSolver};
use crate::graph::{LoadKey, StressGraph};
use crate::precompute::Precomputed;
use crate::prune::{LeafBond, Pruned, prune};
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Change {
    RemoveNode(u32),
    /// Structure bond id.
    RemoveBond(u32),
    SetLoad {
        key: LoadKey,
        force: DVec3,
        torque: DVec3,
        at: DVec3,
    },
    ClearLoad(LoadKey),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveState {
    Solving,
    Converged,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    pub iterations: u32,
    /// Pending changes were applied at the start of this call (a new epoch started).
    pub applied: bool,
    /// The solve converged in this call: decide breaks on [`GravitySolve::last_converged`].
    pub decide: bool,
    pub epoch: u64,
}

/// The bond values of the last converged epoch.
#[derive(Clone, Debug, Default)]
pub struct Converged {
    pub epoch: u64,
    /// Structure bond ids of the full graph at that epoch, ascending.
    pub bond_ids: Arc<[u32]>,
    /// One per id, physical units (core bonds from the solve, pruned bonds in closed form).
    pub values: Arc<[AngLin6]>,
}

#[derive(Clone, Debug, Default)]
struct Pending {
    nodes: BTreeSet<u32>,
    bonds: BTreeSet<u32>,
    /// `None` clears the load.
    loads: BTreeMap<LoadKey, Option<(DVec3, DVec3, DVec3)>>,
}

impl Pending {
    fn is_empty(&self) -> bool {
        self.nodes.is_empty() && self.bonds.is_empty() && self.loads.is_empty()
    }
}

#[derive(Clone, Debug)]
enum Backend {
    Cgnr(Solver<f32>),
    Direct {
        solver: DirectSolver,
        last: Option<DirectReport>,
    },
}

impl Backend {
    fn new(core: &StressGraph, variant: Variant) -> Self {
        if variant.direct() {
            Backend::Direct {
                solver: DirectSolver::new(variant.stiffness_weighted()),
                last: None,
            }
        } else {
            Backend::Cgnr(Solver::new(core, variant))
        }
    }
}

#[derive(Clone, Debug)]
pub struct GravitySolve {
    graph: StressGraph,
    core: StressGraph,
    leaves: Vec<LeafBond>,
    solver: Backend,
    state: SolveState,
    /// How the next solve call starts (cold at creation, warm after an epoch's changes).
    restart: Option<Restart>,
    pending: Pending,
    epoch: u64,
    tolerance: f64,
    last_converged: Converged,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Restart {
    Cold,
    Warm,
}

impl GravitySolve {
    /// Starts solving `graph` (anchored, loads set) cold.
    pub fn new(graph: StressGraph, variant: Variant, tolerance: f64) -> Self {
        let Pruned { core, leaves } = prune(&graph);
        let solver = Backend::new(&core, variant);
        Self {
            graph,
            core,
            leaves,
            solver,
            state: SolveState::Solving,
            restart: Some(Restart::Cold),
            pending: Pending::default(),
            epoch: 0,
            tolerance,
            last_converged: Converged::default(),
        }
    }

    /// Starts from a precomputed intact solve of `graph` (the same graph [`crate::precompute`]
    /// built): converged at epoch 1 with its values when it converged, else solving warm from them.
    /// The solver's iterate is set from the values, so the next epoch restarts warm.
    pub fn from_precomputed(
        graph: StressGraph,
        variant: Variant,
        tolerance: f64,
        precomputed: &Precomputed,
    ) -> Self {
        let ids: Vec<u32> = graph.bonds().iter().map(|b| b.id).collect();
        assert_eq!(
            &ids[..],
            &precomputed.bond_ids[..],
            "the precomputed solve belongs to another graph"
        );
        let Pruned { core, leaves } = prune(&graph);
        let core_values: Vec<AngLin6> = core
            .bonds()
            .iter()
            .map(|b| {
                let i = graph.bond_index(b.id).expect("core bonds are graph bonds");
                precomputed.values[i]
            })
            .collect();
        let mut solver = Backend::new(&core, variant);
        match &mut solver {
            Backend::Cgnr(cg) => {
                cg.solve(&core, Start::WarmFrom(&core_values), 0, tolerance);
            }
            Backend::Direct { solver, .. } => {
                solver.seed(core.bonds().iter().map(|b| b.id).collect(), &core_values);
            }
        }
        let (state, restart, epoch, last_converged) = if precomputed.converged {
            let converged = Converged {
                epoch: 1,
                bond_ids: precomputed.bond_ids.clone(),
                values: precomputed.values.clone(),
            };
            (SolveState::Converged, None, 1, converged)
        } else {
            (
                SolveState::Solving,
                Some(Restart::Warm),
                0,
                Converged::default(),
            )
        };
        Self {
            graph,
            core,
            leaves,
            solver,
            state,
            restart,
            pending: Pending::default(),
            epoch,
            tolerance,
            last_converged,
        }
    }

    pub fn graph(&self) -> &StressGraph {
        &self.graph
    }

    /// The pruned graph the solver runs on.
    pub fn core(&self) -> &StressGraph {
        &self.core
    }

    pub fn state(&self) -> SolveState {
        self.state
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn has_pending(&self) -> bool {
        !self.pending.is_empty()
    }

    /// The report of the last direct solve (`None` for CGNR variants or before the first).
    pub fn direct_report(&self) -> Option<DirectReport> {
        match &self.solver {
            Backend::Direct { last, .. } => *last,
            Backend::Cgnr(_) => None,
        }
    }

    /// Empty until the first epoch converges.
    pub fn last_converged(&self) -> &Converged {
        &self.last_converged
    }

    /// Queues a change for the next epoch; never touches the solve in flight.
    pub fn queue(&mut self, change: Change) {
        match change {
            Change::RemoveNode(node) => {
                self.pending.nodes.insert(node);
            }
            Change::RemoveBond(id) => {
                self.pending.bonds.insert(id);
            }
            Change::SetLoad {
                key,
                force,
                torque,
                at,
            } => {
                self.pending.loads.insert(key, Some((force, torque, at)));
            }
            Change::ClearLoad(key) => {
                self.pending.loads.insert(key, None);
            }
        }
    }

    /// One tick: if converged with changes pending, applies them all (removals ascending, then
    /// loads by key), prunes again and restarts warm; then runs up to `max_iterations`.
    pub fn advance(&mut self, max_iterations: u32) -> Outcome {
        let mut applied = false;
        if self.state == SolveState::Converged && !self.pending.is_empty() {
            self.apply_pending();
            applied = true;
        }
        if self.state == SolveState::Converged {
            return Outcome {
                iterations: 0,
                applied,
                decide: false,
                epoch: self.epoch,
            };
        }
        let start = match self.restart.take() {
            Some(Restart::Cold) => Start::Cold,
            Some(Restart::Warm) => Start::Warm,
            None => Start::Hot,
        };
        let (iterations, converged) = match &mut self.solver {
            Backend::Cgnr(cg) => {
                let report = cg.solve(&self.core, start, max_iterations, self.tolerance);
                (report.iterations, report.converged)
            }
            Backend::Direct { solver, last } => {
                *last = Some(solver.solve(&self.core));
                (1, true)
            }
        };
        let mut decide = false;
        if converged {
            self.state = SolveState::Converged;
            self.epoch += 1;
            let (ids, values) = self.current_values();
            self.last_converged = Converged {
                epoch: self.epoch,
                bond_ids: ids.into(),
                values: values.into(),
            };
            decide = true;
        }
        Outcome {
            iterations,
            applied,
            decide,
            epoch: self.epoch,
        }
    }

    fn apply_pending(&mut self) {
        let pending = std::mem::take(&mut self.pending);
        let nodes: Vec<u32> = pending.nodes.into_iter().collect();
        self.graph.remove_nodes(&nodes);
        for id in pending.bonds {
            self.graph.remove_bond(id);
        }
        for (key, load) in pending.loads {
            match load {
                Some((force, torque, at)) => self.graph.set_load(key, force, torque, at),
                None => {
                    self.graph.clear_load(key);
                }
            }
        }
        let Pruned { core, leaves } = prune(&self.graph);
        self.core = core;
        self.leaves = leaves;
        self.state = SolveState::Solving;
        self.restart = Some(Restart::Warm);
    }

    /// Full-graph bond ids and values of the current iterate: solved core bonds and closed-form
    /// leaves, ascending id. Equals [`Self::last_converged`] right after a converged call.
    pub fn current_values(&self) -> (Vec<u32>, Vec<AngLin6>) {
        let (core_ids, core_values) = match &self.solver {
            Backend::Cgnr(cg) => (cg.bond_ids(), cg.impulses()),
            Backend::Direct { solver, .. } => (solver.bond_ids(), solver.impulses()),
        };
        let mut leaves: Vec<(u32, [f64; 6])> =
            self.leaves.iter().map(|l| (l.id, l.value)).collect();
        leaves.sort_unstable_by_key(|&(id, _)| id);
        let ids: Vec<u32> = self.graph.bonds().iter().map(|b| b.id).collect();
        let mut values = Vec::with_capacity(ids.len());
        let (mut c, mut l) = (0, 0);
        for &id in &ids {
            if c < core_ids.len() && core_ids[c] == id {
                values.push(core_values[c]);
                c += 1;
            } else if l < leaves.len() && leaves[l].0 == id {
                values.push(AngLin6::from_array(leaves[l].1));
                l += 1;
            } else {
                unreachable!("bond {id} is neither in the core nor pruned");
            }
        }
        (ids, values)
    }
}
