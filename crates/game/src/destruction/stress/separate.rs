//! Step 6 of `advance_stress`: the separation of one building per tick (fragment blocks, rubble and
//! the static parts cut off the ground, within the caps) and the log of a wait for a cap.

use super::budget::admit_fragments;
use super::fragments::FragmentBlock;
use super::hinge;
use super::impacts::Body;
use super::ops::queue_separation;
use super::{BuildingStress, Deferred, StressStats};
use crate::destruction::damage::{Advance, BlockHome, Building, BuildingDamage, LogEntry, Refusal};
use crate::destruction::islands::{island_mass, ungrounded_static_islands};
use bevy::prelude::*;
use std::collections::BTreeMap;

/// Once per building per tick: the fragment blocks (this tick's and those waiting) and the static
/// parts cut off the ground leave in one detach, each kind within its cap (`budget`); what does not
/// fit stays static and waits, retried every tick while its cap has room.
#[expect(
    clippy::too_many_arguments,
    reason = "the separation reads the building, its parts, the caps' counters and the fragment rule"
)]
pub(super) fn separate(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    stress: &mut BuildingStress,
    stats: &mut StressStats,
    b: &Building,
    fragments: Vec<FragmentBlock>,
    punches: Vec<(Entity, Option<Vec3>)>,
    (live_islands, live_pieces): (&mut usize, &mut usize),
    stress_cfg: &stress::StressConfig,
) {
    let cfg = &stress_cfg.fragment;
    let max_bodies = ctx.config.max_destruction_bodies as usize;
    let max_islands = ctx.config.max_islands_in_flight as usize;
    // Each fragment block becomes up to `max_pieces_per_block` bodies: the cap counts bodies.
    let per_block = cfg.max_pieces_per_block() as usize;
    let standing = |block: u32| {
        damage.home[block as usize] == BlockHome::Static && !stress.leaving.contains_key(&block)
    };
    let mut all: BTreeMap<u32, FragmentBlock> = std::mem::take(&mut stress.pending_fragments)
        .into_iter()
        .filter(|(block, _)| standing(*block))
        .collect();
    for f in fragments {
        all.insert(f.block, f);
    }
    let room = max_bodies.saturating_sub(*live_pieces);
    let (mut fragments, fragment_bodies, waiting) =
        admit_fragments(&b.structure, all.into_values().collect(), room, per_block);
    let mut deferred = Deferred {
        pieces: !waiting.is_empty(),
        islands: false,
    };
    stress
        .pending_fragments
        .extend(waiting.into_iter().map(|f| (f.block, f)));
    let mut home = stress.effective_home(damage);
    for f in &fragments {
        home[f.block as usize] = BlockHome::Gone;
    }
    hinge::overturn(ctx, damage, stress, stats, b, &home, &stress_cfg.hinge);
    let mut islands = ungrounded_static_islands(&b.structure, &damage.state, &home);
    let ungrounded = islands.clone();
    // Small islands leave as pieces (resting, no launch), so they count against the pieces' cap
    // and never take the island slots a falling upper part needs.
    let small = cfg.rubble_island_blocks as usize;
    let (rubble, big): (Vec<Vec<u32>>, Vec<Vec<u32>>) = islands
        .into_iter()
        .partition(|island| island.len() <= small);
    islands = big;
    // Rubble leaves as whole-block bodies, lowest blocks first; what does not fit the pieces'
    // cap stays static and waits.
    let mut rubble: Vec<u32> = rubble.into_iter().flatten().collect();
    rubble.sort_by_key(|&block| (b.structure.blocks()[block as usize].level, block));
    let room = room.saturating_sub(fragment_bodies);
    if rubble.len() > room {
        rubble.truncate(room);
        deferred.pieces = true;
    }
    let rubble_bodies = rubble.len();
    let frame = *b.structure.frame();
    let rubble: Vec<FragmentBlock> = rubble
        .into_iter()
        .map(|block| FragmentBlock {
            block,
            velocity: Vec3::ZERO,
            contact: frame.to_world(b.structure.blocks()[block as usize].center),
            whole: true,
        })
        .collect();
    fragments.extend(rubble);
    if !islands.is_empty() && *live_islands + islands.len() > max_islands {
        deferred.islands = true;
        // The heaviest islands that fit leave (lowest first among them); the rest stay static.
        let room = max_islands.saturating_sub(*live_islands);
        let mass = |island: &Vec<u32>| island_mass(&b.structure, island).0;
        let mut by_mass: Vec<usize> = (0..islands.len()).collect();
        by_mass.sort_by(|&x, &y| {
            mass(&islands[y])
                .total_cmp(&mass(&islands[x]))
                .then(x.cmp(&y))
        });
        let keep: std::collections::BTreeSet<usize> = by_mass.into_iter().take(room).collect();
        islands = islands
            .into_iter()
            .enumerate()
            .filter(|(i, _)| keep.contains(i))
            .map(|(_, island)| island)
            .collect();
    }
    if deferred.pieces && !stress.deferred.pieces {
        refuse(ctx, stats, b.id, Refusal::Cap, *live_pieces, max_bodies);
    }
    if deferred.islands && !stress.deferred.islands {
        refuse(
            ctx,
            stats,
            b.id,
            Refusal::Islands,
            *live_islands,
            max_islands,
        );
    }
    stats.deferred_ticks += u64::from(deferred.any());
    stress.deferred = deferred;
    if islands.is_empty() && fragments.is_empty() {
        return;
    }
    *live_islands += islands.len();
    *live_pieces += fragment_bodies + rubble_bodies;
    let body = Body {
        island: None,
        frame: *b.structure.frame(),
    };
    let hinges = hinge::plans(
        &b.structure,
        &home,
        &ungrounded,
        &islands,
        &stress_cfg.hinge,
    );
    queue_separation(
        ctx, stress, stats, b, body, islands, hinges, fragments, punches, cfg,
    );
}

/// A wait for a cap starts: logged once (the separation is retried every tick until it fits).
fn refuse(
    ctx: &mut Advance,
    stats: &mut StressStats,
    building: u64,
    reason: Refusal,
    live: usize,
    cap: usize,
) {
    warn!(
        "separation of building {building} waits for room: {reason:?} ({live} live, cap {cap}, \
         max_destruction_bodies / max_islands_in_flight in destruction.ron); the parts stay static \
         and are retried every tick"
    );
    stats.refused += 1;
    ctx.log.0.push(LogEntry::Refused {
        step: ctx.step.get(),
        building,
        reason,
    });
}
