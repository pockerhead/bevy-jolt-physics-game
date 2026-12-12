//! Model D islands after they left the compound (in `advance_stress`, after the building's own
//! separation). An island body carries its blocks at their structure poses, so its `Transform` is
//! the structure frame moved with it, and the bonds between its blocks stay in the building's
//! structure state.
//!
//! - **Hits**: a `DamageHit` takes the island blocks of its sphere (rest geometry in the island's
//!   frame) as fragment blocks, as it does static ones.
//! - **Impacts**: the island's contact loads of the tick are solved on its blocks and intact bonds
//!   (`impacts`, free body, no gravity value).
//! - **Split**: after its breaks the island's blocks that do not leave as fragments fall into the
//!   connected parts of its intact bonds. The largest part (most blocks, then the lowest block)
//!   stays the island; a part of more than `fragment.rubble_island_blocks` blocks leaves as a new
//!   island body, a smaller one as whole-block pieces (lowest level first), all in one detach from
//!   the moving island. The caps are the building's: the pieces' body cap and the islands cap, the
//!   heaviest new islands first, fragment blocks whole when they do not all fit as pieces
//!   (`budget::admit_fragments`); a part over a cap stays in the island and the split is retried
//!   every tick (`BuildingStress::split_retry`), its refusal logged once when the wait starts
//!   (small parts over the pieces' cap are debris that yields: they ride on in the moving island,
//!   counted in `StressStats::rubble_waits`, not refused). If every block would fragment, the
//!   lowest one stays. A split of a hinged island (`hinge`) takes its hinge with it: the joint
//!   blocks every detach from the body, so it goes in the tick the split is queued.

use super::budget::admit_fragments;
use super::fragments::FragmentBlock;
use super::impacts::Body;
use super::ops::queue_separation;
use super::{BuildingStress, StressStats};
use crate::destruction::damage::{Advance, BlockHome, Building, BuildingDamage, Refusal};
use crate::destruction::islands::island_mass;
use bevy::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use structure::{BondEnd, Frame, Structure, StructureState};

/// The island bodies of a building with their blocks (ascending), in the order of their first
/// block, and their frames (`None` while an island has no `Transform`).
pub(super) fn island_bodies(
    ctx: &Advance,
    damage: &BuildingDamage,
) -> Vec<(Entity, Vec<u32>, Option<Frame>)> {
    let mut index: BTreeMap<Entity, usize> = BTreeMap::new();
    let mut out: Vec<(Entity, Vec<u32>, Option<Frame>)> = Vec::new();
    for (block, home) in (0u32..).zip(&damage.home) {
        if let BlockHome::Island(e) = *home {
            let i = *index.entry(e).or_insert_with(|| {
                let frame = ctx.transforms.get(e).ok().map(|t| Frame {
                    translation: t.translation,
                    rotation: t.rotation,
                });
                out.push((e, Vec::new(), frame));
                out.len() - 1
            });
            out[i].1.push(block);
        }
    }
    out
}

/// The structure state of `members` alone: every other block removed (with its bonds).
pub fn state_of(
    structure: &Structure,
    state: &StructureState,
    members: &BTreeSet<u32>,
) -> StructureState {
    let mut only = state.clone();
    for block in 0..structure.blocks().len() as u32 {
        if !members.contains(&block) {
            only.remove_block(structure, block);
        }
    }
    only
}

/// The connected parts of `members` over the intact bonds between them, each ascending, in the
/// order of their first block.
fn parts(structure: &Structure, state: &StructureState, members: &BTreeSet<u32>) -> Vec<Vec<u32>> {
    let mut seen: BTreeSet<u32> = BTreeSet::new();
    let mut out = Vec::new();
    for &start in members {
        if !seen.insert(start) {
            continue;
        }
        let mut part = vec![start];
        let mut stack = vec![start];
        while let Some(block) = stack.pop() {
            for &(end, bond) in structure.neighbours(block) {
                if let BondEnd::Block(other) = end
                    && state.intact(bond)
                    && members.contains(&other)
                    && seen.insert(other)
                {
                    part.push(other);
                    stack.push(other);
                }
            }
        }
        part.sort_unstable();
        out.push(part);
    }
    out
}

/// Splits the island `body` after this tick's breaks (module docs). `fragments` are its blocks
/// that leave as pieces.
#[expect(
    clippy::too_many_arguments,
    reason = "the split reads the building, the island, its fragments, the caps' counters and the rule"
)]
pub(super) fn separate_island(
    ctx: &mut Advance,
    damage: &BuildingDamage,
    stress: &mut BuildingStress,
    stats: &mut StressStats,
    b: &Building,
    body: Body,
    mut fragments: Vec<FragmentBlock>,
    punches: Vec<(Entity, Option<Vec3>)>,
    (live_islands, live_pieces): (&mut usize, &mut usize),
    cfg: &stress::FragmentConfig,
) {
    let Some(island) = body.island else {
        return;
    };
    let retrying = stress.split_retry.remove(&island);
    let structure = &*b.structure;
    let members: BTreeSet<u32> = (0..structure.blocks().len() as u32)
        .filter(|&block| body.holds(damage, stress, block))
        .collect();
    if members.is_empty() {
        return;
    }
    fragments.retain(|f| members.contains(&f.block));
    let max_bodies = ctx.config.max_destruction_bodies as usize;
    let max_islands = ctx.config.max_islands_in_flight as usize;
    let per_block = cfg.max_pieces_per_block() as usize;
    let mut refusals: Vec<Refusal> = Vec::new();
    let room = max_bodies.saturating_sub(*live_pieces);
    let (admitted, fragment_bodies, waiting) =
        admit_fragments(structure, std::mem::take(&mut fragments), room, per_block);
    fragments = admitted;
    if !waiting.is_empty() {
        refusals.push(Refusal::Cap);
    }
    let leaving: BTreeSet<u32> = fragments.iter().map(|f| f.block).collect();
    let rest: BTreeSet<u32> = members.difference(&leaving).copied().collect();
    let mut parts = parts(structure, &damage.state, &rest);
    if parts.is_empty() {
        // Every block would fragment: the lowest stays the island (a body keeps one child).
        let keep = fragments
            .iter()
            .map(|f| f.block)
            .min_by_key(|&block| (structure.blocks()[block as usize].level, block))
            .expect("members is not empty");
        fragments.retain(|f| f.block != keep);
        parts.push(vec![keep]);
    }
    parts.sort_by(|x, y| y.len().cmp(&x.len()).then(x[0].cmp(&y[0])));
    parts.remove(0);
    let small = cfg.rubble_island_blocks as usize;
    let (rubble, mut big): (Vec<Vec<u32>>, Vec<Vec<u32>>) =
        parts.into_iter().partition(|part| part.len() <= small);
    let mut rubble: Vec<u32> = rubble.into_iter().flatten().collect();
    rubble.sort_by_key(|&block| (structure.blocks()[block as usize].level, block));
    let room = room.saturating_sub(fragment_bodies);
    // Small debris yields: rubble blocks over the pieces' cap ride on in the moving island (they
    // hang from nothing) and leave at a retry; counted, not refused.
    let rubble_waits = rubble.len() > room;
    rubble.truncate(room);
    let rubble_bodies = rubble.len();
    fragments.extend(rubble.into_iter().map(|block| {
        FragmentBlock {
            block,
            velocity: Vec3::ZERO,
            contact: body
                .frame
                .to_world(structure.blocks()[block as usize].center),
            whole: true,
        }
    }));
    if !big.is_empty() && *live_islands + big.len() > max_islands {
        refusals.push(Refusal::Islands);
        let room = max_islands.saturating_sub(*live_islands);
        let mass = |part: &Vec<u32>| island_mass(structure, part).0;
        let mut by_mass: Vec<usize> = (0..big.len()).collect();
        by_mass.sort_by(|&x, &y| mass(&big[y]).total_cmp(&mass(&big[x])).then(x.cmp(&y)));
        let keep: BTreeSet<usize> = by_mass.into_iter().take(room).collect();
        big = big
            .into_iter()
            .enumerate()
            .filter(|(i, _)| keep.contains(i))
            .map(|(_, part)| part)
            .collect();
    }
    if !refusals.is_empty() || rubble_waits {
        stress.split_retry.insert(island);
        stats.rubble_waits += u64::from(rubble_waits && !retrying);
        if !retrying {
            for reason in refusals {
                refuse(ctx, stats, b.id, reason);
            }
        }
    }
    if big.is_empty() && fragments.is_empty() {
        return;
    }
    *live_islands += big.len();
    *live_pieces += fragment_bodies + rubble_bodies;
    fragments.sort_by_key(|f| f.block);
    queue_separation(
        ctx,
        stress,
        stats,
        b,
        body,
        big,
        Vec::new(),
        fragments,
        punches,
        cfg,
    );
}

fn refuse(ctx: &mut Advance, stats: &mut StressStats, building: u64, reason: Refusal) {
    warn!(
        "island split of building {building} waits for room: {reason:?} (max_destruction_bodies / \
         max_islands_in_flight in destruction.ron); the part stays in its island and is retried \
         every tick"
    );
    stats.refused += 1;
    stats.refused_splits += 1;
    ctx.log
        .0
        .push(crate::destruction::damage::LogEntry::Refused {
            step: ctx.step.get(),
            building,
            reason,
        });
}
