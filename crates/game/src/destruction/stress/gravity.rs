//! The gravity solve of one touched building, run off the main thread in slices. A slice starts at
//! a fixed step on `AsyncComputeTaskPool` with `iterations_per_tick × slice_ticks / bonds` CG
//! iterations (at least one) and is taken `slice_ticks` steps later; a slice not finished by then
//! is waited for. A direct variant solves a whole epoch in one slice, taken
//! `max(slice_ticks, ceil(flops / direct_flops_per_tick))` steps later, `flops` the factorization
//! estimate of the building's last direct solve (or of its precompute). Its result is a pure
//! function of its input and the due step of the estimate, so every decision lands at the same step
//! on any machine and thread count. Changes that arrive while a slice runs wait for it; the solve
//! applies them at its next epoch (`stress::GravitySolve`).
//!
//! Direct slices of every building share `gravity_lanes` assumed lanes (`GravityLanes`): a slice
//! that starts while every lane is busy is due its own ticks after the earliest lane frees. The
//! lanes are game state (the slices started so far), not threads, so the due step stays the same
//! on any machine; several buildings collapsing at once get later decisions instead of a fixed
//! step that waits for an overloaded pool. A slice dropped by a rebuild or with its building gives
//! its booking back when it is still its lane's last one; despawning the city frees every lane.

use bevy::math::DVec3;
use bevy::prelude::Resource;
use bevy::tasks::{AsyncComputeTaskPool, Task, block_on, futures::check_ready};
use std::collections::BTreeMap;
use std::sync::Arc;
use stress::{
    Change, GravitySolve, LoadKey, Outcome, Precomputed, Scales, SolveState, StressConfig,
    StressGraph, Variant, gravity_graph,
};
use structure::{Structure, StructureState};

/// What a slice starts from.
enum Input {
    /// The intact precompute: the solve is built in the slice (converged at epoch 1).
    Fresh {
        structure: Arc<Structure>,
        rest: Precomputed,
    },
    Solve(Box<GravitySolve>),
    /// A cold restart on the graph of the current state (after a failed detach re-added blocks).
    Rebuild {
        structure: Arc<Structure>,
        state: StructureState,
        gone: Vec<bool>,
        scales: Option<Scales>,
        dead: Vec<(LoadKey, DVec3, DVec3)>,
    },
}

/// What a slice gives back: the solve, and whether it holds a converged epoch to decide.
pub struct SliceResult {
    solve: Box<GravitySolve>,
    pub outcome: Outcome,
}

struct Slice {
    task: Task<SliceResult>,
    started: u64,
    due: u64,
    /// Its lane booking (direct slices that solve an epoch), released if the slice is dropped.
    booking: Option<Booking>,
}

/// A slice taken at its due step: what it decided, whether its task had to be waited for, and the
/// steps it started at and was due.
pub struct Joined {
    pub outcome: Outcome,
    pub late: bool,
    pub started: u64,
    pub due: u64,
}

/// One lane booking: the lane, its busy-until step before the booking and the booked due step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Booking {
    lane: usize,
    before: u64,
    due: u64,
}

/// The parameters every slice takes from `stress.ron`.
#[derive(Clone, Copy, Debug)]
struct Params {
    variant: Variant,
    tolerance: f64,
    budget: u64,
    direct_flops_per_tick: f64,
}

fn run_slice(input: Input, changes: Vec<Change>, p: Params) -> SliceResult {
    let mut solve = match input {
        Input::Fresh { structure, rest } => {
            let mut solve = Box::new(GravitySolve::from_precomputed(
                gravity_graph(&structure),
                p.variant,
                p.tolerance,
                &rest,
            ));
            for change in changes {
                solve.queue(change);
            }
            if solve.state() == SolveState::Converged {
                // Epoch 1 is decided before any change is applied.
                let outcome = Outcome {
                    iterations: 0,
                    applied: false,
                    decide: true,
                    epoch: solve.epoch(),
                };
                return SliceResult { solve, outcome };
            }
            solve
        }
        Input::Solve(mut solve) => {
            for change in changes {
                solve.queue(change);
            }
            solve
        }
        Input::Rebuild {
            structure,
            state,
            gone,
            scales,
            dead,
        } => {
            let mut graph = match scales {
                Some(scales) => StressGraph::build_with_scales(&structure, &state, &gone, scales),
                None => StressGraph::build(&structure, &state, &gone),
            };
            graph.add_gravity();
            for (key, force, at) in dead {
                graph.set_load(key, force, DVec3::ZERO, at);
            }
            let mut solve = Box::new(GravitySolve::new(graph, p.variant, p.tolerance));
            for change in changes {
                solve.queue(change);
            }
            solve
        }
    };
    let bonds = solve.core().bonds().len().max(1) as u64;
    let iterations = u32::try_from((p.budget / bonds).max(1)).unwrap_or(u32::MAX);
    let outcome = solve.advance(iterations);
    SliceResult { solve, outcome }
}

/// Block id → node index of a graph built from `state` and `gone` (the rule of
/// `StressGraph::build`: present, not gone, in block order).
fn node_map(state: &StructureState, gone: &[bool]) -> Arc<[Option<u32>]> {
    let mut next = 0u32;
    (0u32..)
        .zip(gone)
        .map(|(block, &g)| {
            (state.present(block) && !g).then(|| {
                next += 1;
                next - 1
            })
        })
        .collect()
}

/// Busy-until step of each assumed gravity lane (module docs), shared by every building.
#[derive(Resource, Clone, Debug, PartialEq, Eq)]
pub struct GravityLanes(pub Vec<u64>);

impl GravityLanes {
    pub fn new(lanes: u32) -> Self {
        Self(vec![0; lanes.max(1) as usize])
    }

    /// The due step of a slice of `ticks` ticks started at `step`, booked on the lane that frees
    /// first (the lowest such lane).
    fn book(&mut self, step: u64, ticks: u64) -> Booking {
        let (lane, free) = self
            .0
            .iter()
            .copied()
            .enumerate()
            .min_by_key(|&(i, free)| (free, i))
            .expect("at least one lane");
        let due = step.max(free) + ticks;
        self.0[lane] = due;
        Booking {
            lane,
            before: free,
            due,
        }
    }

    /// Gives back the lane time of a dropped slice. Only the last booking of a lane can be undone:
    /// a later one already started from its due step.
    pub fn release(&mut self, booking: Booking) {
        if let Some(free) = self.0.get_mut(booking.lane)
            && *free == booking.due
        {
            *free = booking.before;
        }
    }

    /// Every lane free (no slice in flight anywhere: the city was despawned).
    pub fn reset(&mut self) {
        self.0.fill(0);
    }
}

/// The gravity solve of one building and its slice in flight.
pub struct Gravity {
    solve: Option<Box<GravitySolve>>,
    slice: Option<Slice>,
    input: Option<Input>,
    /// Changes waiting for the slice in flight.
    queued: Vec<Change>,
    rebuild: bool,
    node_of_block: Arc<[Option<u32>]>,
    scales: Option<Scales>,
    /// Dead loads (kept for a rebuild): force at a point, per (block, source).
    dead: BTreeMap<(u32, u64), (DVec3, DVec3)>,
    params: Params,
    slice_ticks: u64,
    /// Flop estimate of the next direct epoch: the last direct solve's, or the precompute's.
    flops: f64,
}

impl Gravity {
    /// The solve of the intact building from its precompute; the first slice builds it.
    pub fn fresh(structure: Arc<Structure>, rest: Precomputed, cfg: &StressConfig) -> Self {
        let blocks = structure.blocks().len();
        let state = structure.intact_state();
        let flops = rest.flops;
        Self {
            solve: None,
            slice: None,
            node_of_block: node_map(&state, &vec![false; blocks]),
            input: Some(Input::Fresh { structure, rest }),
            queued: Vec::new(),
            rebuild: false,
            scales: None,
            dead: BTreeMap::new(),
            params: Params {
                variant: cfg.variant,
                tolerance: cfg.tolerance,
                budget: cfg
                    .iterations_per_tick
                    .saturating_mul(u64::from(cfg.slice_ticks)),
                direct_flops_per_tick: cfg.direct_flops_per_tick,
            },
            slice_ticks: u64::from(cfg.slice_ticks),
            flops,
        }
    }

    /// The node of `block` in the solve's graph.
    pub fn node_of_block(&self, block: u32) -> Option<u32> {
        self.node_of_block[block as usize]
    }

    /// Queues a change for the solve's next epoch.
    pub fn queue(&mut self, change: Change) {
        match &mut self.solve {
            Some(solve) if self.slice.is_none() => solve.queue(change),
            _ => self.queued.push(change),
        }
    }

    /// Removes the node of `block` at the next epoch.
    pub fn remove_block(&mut self, block: u32) {
        if let Some(node) = self.node_of_block(block) {
            self.queue(Change::RemoveNode(node));
        }
    }

    /// A dead load: `force` (N) at `at` (structure frame) on the node of `block`, `source` its
    /// key; kept across a rebuild.
    pub fn set_dead_load(&mut self, block: u32, source: u64, force: DVec3, at: DVec3) {
        let Some(node) = self.node_of_block(block) else {
            return;
        };
        let key = LoadKey {
            node,
            source: stress::LoadSource::Dead(source),
        };
        self.dead.insert((block, source), (force, at));
        self.queue(Change::SetLoad {
            key,
            force,
            torque: DVec3::ZERO,
            at,
        });
    }

    pub fn clear_dead_load(&mut self, block: u32, source: u64) {
        let Some(node) = self.node_of_block(block) else {
            return;
        };
        let key = LoadKey {
            node,
            source: stress::LoadSource::Dead(source),
        };
        if self.dead.remove(&(block, source)).is_some() {
            self.queue(Change::ClearLoad(key));
        }
    }

    /// The next slice restarts cold on the graph of the state it is given (the slice in flight
    /// and every queued change are dropped: the new graph has them).
    pub fn request_rebuild(&mut self) {
        self.rebuild = true;
    }

    /// The solve on the main thread (between slices).
    pub fn solve(&self) -> Option<&GravitySolve> {
        self.solve.as_deref()
    }

    /// Whether the solve still has work: a slice in flight, an input waiting, an epoch solving or
    /// changes pending.
    pub fn busy(&self) -> bool {
        self.slice.is_some()
            || self.input.is_some()
            || self.rebuild
            || !self.queued.is_empty()
            || self
                .solve
                .as_ref()
                .is_some_and(|s| s.state() == SolveState::Solving || s.has_pending())
    }

    /// The lane booking of the slice in flight, if it has one.
    pub fn booking(&self) -> Option<Booking> {
        self.slice.as_ref().and_then(|s| s.booking)
    }

    /// Takes the slice due at `step` (waiting for it if it is late); `None` if no slice is due.
    pub fn join(&mut self, step: u64) -> Option<Joined> {
        if self.slice.as_ref().is_none_or(|s| step < s.due) {
            return None;
        }
        let mut slice = self.slice.take().expect("checked above");
        let (started, due) = (slice.started, slice.due);
        let (result, late) = match check_ready(&mut slice.task) {
            Some(result) => (result, false),
            None => (block_on(slice.task), true),
        };
        let SliceResult { mut solve, outcome } = result;
        if let Some(report) = solve.direct_report() {
            self.flops = report.flops;
        }
        for change in self.queued.drain(..) {
            solve.queue(change);
        }
        self.scales = Some(solve.graph().scales());
        self.solve = Some(solve);
        Some(Joined {
            outcome,
            late,
            started,
            due,
        })
    }

    /// Starts the next slice at `step` if there is work and none is in flight. A requested
    /// rebuild starts from `state` without the `gone` blocks.
    pub fn spawn(
        &mut self,
        step: u64,
        structure: &Arc<Structure>,
        state: &StructureState,
        gone: &[bool],
        lanes: &mut GravityLanes,
    ) {
        if self.rebuild {
            self.rebuild = false;
            if let Some(booking) = self.slice.take().and_then(|s| s.booking) {
                lanes.release(booking);
            }
            self.solve = None;
            self.queued.clear();
            self.node_of_block = node_map(state, gone);
            // Dead loads keep their block, keyed on the new node numbering.
            let dead = self
                .dead
                .iter()
                .filter_map(|(&(block, source), &(force, at))| {
                    let node = self.node_of_block(block)?;
                    let key = LoadKey {
                        node,
                        source: stress::LoadSource::Dead(source),
                    };
                    Some((key, force, at))
                })
                .collect();
            self.input = Some(Input::Rebuild {
                structure: Arc::clone(structure),
                state: state.clone(),
                gone: gone.to_vec(),
                scales: self.scales,
                dead,
            });
        }
        if self.slice.is_some() {
            return;
        }
        let input = match self.input.take() {
            Some(input) => input,
            None => match self.solve.take() {
                Some(solve) if solve.state() == SolveState::Solving || solve.has_pending() => {
                    Input::Solve(solve)
                }
                other => {
                    self.solve = other;
                    return;
                }
            },
        };
        // A direct slice that solves an epoch gets the ticks of its flop estimate; the first slice
        // of a converged precompute only builds the solve and decides epoch 1.
        let solves = !matches!(&input, Input::Fresh { rest, .. } if rest.converged);
        let booking = (self.params.variant.direct() && solves).then(|| {
            let estimate = (self.flops / self.params.direct_flops_per_tick).ceil();
            lanes.book(step, self.slice_ticks.max(estimate as u64))
        });
        let due = booking.map_or(step + self.slice_ticks, |b| b.due);
        let changes = std::mem::take(&mut self.queued);
        let params = self.params;
        let task =
            AsyncComputeTaskPool::get().spawn(async move { run_slice(input, changes, params) });
        self.slice = Some(Slice {
            task,
            started: step,
            due,
            booking,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::GravityLanes;

    #[test]
    fn lanes_book_the_earliest_free_lane() {
        let mut lanes = GravityLanes::new(2);
        // Two slices start at step 10: one per lane, due their own ticks later.
        assert_eq!(lanes.book(10, 20).due, 30);
        assert_eq!(lanes.book(10, 5).due, 15);
        // A third waits for the lane that frees first (15), then runs its 5 ticks.
        assert_eq!(lanes.book(10, 5).due, 20);
        // After every lane freed, a slice is due its own ticks after its start.
        assert_eq!(lanes.book(40, 2).due, 42);
        assert_eq!(lanes.0, vec![30, 42]);
    }

    #[test]
    fn a_dropped_slice_gives_its_lane_back() {
        let mut lanes = GravityLanes::new(2);
        let a = lanes.book(10, 20);
        let b = lanes.book(10, 5);
        let c = lanes.book(10, 5);
        assert_eq!((a.due, b.due, c.due), (30, 15, 20));
        // `b` is no longer the last booking of its lane: `c` started from its due step.
        lanes.release(b);
        assert_eq!(lanes.0, vec![30, 20]);
        lanes.release(c);
        assert_eq!(lanes.0, vec![30, 15]);
        lanes.release(a);
        assert_eq!(lanes.0, vec![0, 15]);
        // A slice started at 12 on the freed lane is due its own ticks later, not after 30.
        assert_eq!(lanes.book(12, 3).due, 15);
        lanes.reset();
        assert_eq!(lanes.0, vec![0, 0]);
    }
}
