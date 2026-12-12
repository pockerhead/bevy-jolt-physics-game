//! Step 5 of `advance_stress`: the decision of a converged gravity epoch (Blast's damage rule on
//! every bond of its graph still intact between two static blocks connected to a ground bond).

use super::{BuildingStress, DecidedEpoch, StressDecisions, StressStats};
use crate::destruction::damage::{Advance, BlockHome, BreakCause, BuildingDamage, LogEntry};
use std::sync::Arc;
use stress::{Change, Mode, damaged_health, stress_of};
use structure::BondKind;

/// Decides the converged epoch held by the solve: Blast's damage rule on every bond of its graph
/// still intact between two static, non-leaving blocks. Returns the bonds broken and the columns
/// crushed.
#[expect(
    clippy::too_many_arguments,
    reason = "the decision reads the tick, the building's state, the recorder and the crush rule"
)]
pub(super) fn decide(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    stress: &mut BuildingStress,
    stats: &mut StressStats,
    decisions: Option<&mut StressDecisions>,
    building: u64,
    iterations: u32,
    crush: bool,
    structure: &structure::Structure,
) -> (usize, Vec<u32>) {
    let step = ctx.step.get();
    let solve = stress
        .gravity
        .solve()
        .expect("a joined slice leaves the solve");
    let converged = solve.last_converged();
    let graph = solve.graph();
    assert_eq!(
        graph.bonds().len(),
        converged.bond_ids.len(),
        "the decided epoch belongs to the solve's graph"
    );
    let standing = |block: u32| {
        damage.home[block as usize] == BlockHome::Static && !stress.leaving.contains_key(&block)
    };
    // A component without a ground bond is not held by the structure (an island the caps kept
    // static): its solve is inertia relief and its pruned leaves carry closed-form loads, neither
    // a support load. It is not decided.
    let anchors: Vec<u32> = graph
        .bonds()
        .iter()
        .filter(|b| b.b.is_none())
        .map(|b| b.a)
        .collect();
    let grounded = graph.hops(&anchors);
    let mut health = Vec::new();
    let mut broken = Vec::new();
    for (bond, value) in graph.bonds().iter().zip(converged.values.iter()) {
        let id = bond.id;
        let ends_standing = standing(graph.block_of_node(bond.a))
            && bond.b.is_none_or(|n| standing(graph.block_of_node(n)));
        if !damage.state.intact(id) || !ends_standing || grounded[bond.a as usize] == u32::MAX {
            continue;
        }
        let full = stress_of(bond, value);
        let before = stress.health[id as usize];
        let limits = stress.limits(id);
        let after = damaged_health(before, &full, limits);
        if after <= 0.0 {
            let on = full.on_remaining(before);
            let (mode, ratio) = Mode::ALL
                .iter()
                .map(|&m| (m, on.get(m) / limits.get(m).fatal))
                .fold((Mode::Compression, f64::NEG_INFINITY), |a, x| {
                    if x.1 > a.1 { x } else { a }
                });
            let crushed = (crush
                && mode == Mode::Compression
                && matches!(
                    bond_kind_of(structure, id),
                    BondKind::Vertical | BondKind::Ground
                ))
            .then(|| {
                let ends = [Some(bond.a), bond.b];
                ends.into_iter()
                    .flatten()
                    .map(|n| graph.block_of_node(n))
                    .filter(|&blk| {
                        structure.blocks()[blk as usize].kind == structure::BlockKind::Column
                    })
                    .min_by_key(|&blk| (structure.blocks()[blk as usize].level, blk))
            })
            .flatten();
            broken.push((id, before, mode, ratio, crushed));
        } else if after != before {
            health.push((id, after));
        }
    }
    let epoch = converged.epoch;
    let record = decisions
        .filter(|_| !broken.is_empty())
        .map(|d| (d, graph.clone(), Arc::clone(&converged.values)));
    for (id, after) in health {
        stress.health[id as usize] = after;
    }
    for (bond, value) in graph.bonds().iter().zip(converged.values.iter()) {
        stress.gravity_j[bond.id as usize] = *value;
    }
    for &(id, _, mode, ratio, _) in &broken {
        stress.health[id as usize] = 0.0;
        damage.state.break_bond(id);
        stress.gravity.queue(Change::RemoveBond(id));
        ctx.log.0.push(LogEntry::BondBroken {
            step,
            building,
            bond: id,
            mode,
            cause: BreakCause::Gravity { epoch },
            ratio_bits: ratio.to_bits(),
        });
    }
    if let Some((decisions, graph, values)) = record {
        decisions.0.push(DecidedEpoch {
            building,
            epoch,
            graph,
            values,
            broken: broken
                .iter()
                .map(|&(id, before, ..)| (id, before))
                .collect(),
        });
    }
    ctx.log.0.push(LogEntry::Epoch {
        step,
        building,
        epoch,
        iterations,
    });
    stats.decisions += 1;
    stats.bonds_broken += broken.len() as u64;
    let mut crushed: Vec<u32> = broken.iter().filter_map(|b| b.4).collect();
    crushed.sort_unstable();
    crushed.dedup();
    (broken.len(), crushed)
}

fn bond_kind_of(structure: &structure::Structure, bond: u32) -> structure::BondKind {
    structure.bonds()[bond as usize].kind
}
