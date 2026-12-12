//! The intact gravity solve of every building (`stress::precompute`) and its bond limits, run on
//! `AsyncComputeTaskPool` at city load, at most `precompute_in_flight` at a time, buildings in
//! `StableId` order (`Requested → InFlight(Task) → Ready`). A result lands only if its root still
//! holds the same structure and is not touched yet. A building touched before its result lands
//! waits for its task, or runs the same pure function inline if its task has not started: the
//! result does not depend on which path produced it.

use super::{BuildingStress, StressSetup, StressStats};
use crate::destruction::DestructibleStructure;
use bevy::prelude::*;
use bevy::tasks::{AsyncComputeTaskPool, Task, block_on, futures::check_ready};
use oxijolt_bevy::StableId;
use std::sync::Arc;
use stress::{BondLimits, Precomputed, StressConfig, gravity_graph, precompute, resolve_limits};
use structure::Structure;

/// The intact solve of a building and the limits of every structure bond (by bond id).
#[derive(Clone, Debug)]
pub struct PrecomputeResult {
    pub pre: Precomputed,
    pub limits: Arc<[BondLimits]>,
}

/// The pure precompute: the intact solve to `precompute_tolerance`, then the limits from the
/// calibration rule (bonds outside the gravity graph keep their kind's table entry).
pub fn precompute_building(structure: &Structure, cfg: &StressConfig) -> PrecomputeResult {
    let pre = precompute(structure, cfg.variant, cfg.precompute_tolerance);
    let graph = gravity_graph(structure);
    let resolved = resolve_limits(&graph, &pre.values, &cfg.limits, &cfg.calibration);
    let mut limits: Vec<BondLimits> = structure
        .bonds()
        .iter()
        .map(|b| *cfg.limits.get(b.kind))
        .collect();
    for (bond, l) in graph.bonds().iter().zip(resolved) {
        limits[bond.id as usize] = l;
    }
    PrecomputeResult {
        pre,
        limits: limits.into(),
    }
}

/// On a root before its first touch.
#[derive(Component)]
pub enum StressPrecompute {
    InFlight {
        source: Arc<Structure>,
        task: Task<PrecomputeResult>,
    },
    Ready(Arc<PrecomputeResult>),
}

type Waiting<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static StableId, &'static DestructibleStructure),
    (Without<StressPrecompute>, Without<BuildingStress>),
>;

/// Starts the precompute of the next untouched roots in `StableId` order while fewer than
/// `precompute_in_flight` run.
pub fn request_precomputes(
    mut commands: Commands,
    setup: Res<StressSetup>,
    waiting: Waiting,
    started: Query<&StressPrecompute>,
) {
    let running = started
        .iter()
        .filter(|p| matches!(p, StressPrecompute::InFlight { .. }))
        .count();
    let free = (setup.0.precompute_in_flight as usize).saturating_sub(running);
    if free == 0 || waiting.is_empty() {
        return;
    }
    let mut order: Vec<(u64, Entity, Arc<Structure>)> = waiting
        .iter()
        .map(|(e, id, d)| (id.0, e, Arc::clone(&d.structure)))
        .collect();
    order.sort_unstable_by_key(|(id, ..)| *id);
    let pool = AsyncComputeTaskPool::get();
    for (_, root, structure) in order.into_iter().take(free) {
        let cfg = setup.0.clone();
        let input = Arc::clone(&structure);
        let task = pool.spawn(async move { precompute_building(&input, &cfg) });
        commands
            .entity(root)
            .try_insert(StressPrecompute::InFlight {
                source: structure,
                task,
            });
    }
}

/// Lands the finished precomputes whose root still holds the same structure.
pub fn land_precomputes(
    mut commands: Commands,
    mut roots: Query<
        (Entity, &DestructibleStructure, &mut StressPrecompute),
        Without<BuildingStress>,
    >,
    mut stats: ResMut<StressStats>,
) {
    for (root, destructible, mut precompute) in &mut roots {
        let StressPrecompute::InFlight { source, task } = &mut *precompute else {
            continue;
        };
        let Some(result) = check_ready(task) else {
            continue;
        };
        if !Arc::ptr_eq(source, &destructible.structure) {
            commands.entity(root).try_remove::<StressPrecompute>();
            continue;
        }
        stats.pool_precomputes += 1;
        *precompute = StressPrecompute::Ready(Arc::new(result));
    }
}

/// The precompute of a root being touched now: the landed result, its task waited for, or the
/// pure function run inline.
pub fn take_precompute(
    precompute: Option<&mut StressPrecompute>,
    structure: &Arc<Structure>,
    cfg: &StressConfig,
    stats: &mut StressStats,
) -> Arc<PrecomputeResult> {
    let result = match precompute {
        Some(StressPrecompute::Ready(result)) => Arc::clone(result),
        Some(StressPrecompute::InFlight { source, task }) if Arc::ptr_eq(source, structure) => {
            stats.waited_precomputes += 1;
            let result = match check_ready(task) {
                Some(result) => result,
                None => block_on(task),
            };
            Arc::new(result)
        }
        _ => {
            stats.inline_precomputes += 1;
            Arc::new(precompute_building(structure, cfg))
        }
    };
    if !result.pre.converged {
        stats.unconverged_precomputes += 1;
    }
    result
}
