//! The demolition of a building's queued hits (`advance_stress`, step 3): the static, non-leaving
//! blocks of each hit's sphere leave as fragment blocks, launched along the hit direction.

use super::BuildingStress;
use super::fragments::FragmentBlock;
use super::split::state_of;
use crate::destruction::damage::{Advance, BlockHome, Building, BuildingDamage, LogEntry, Refusal};
use bevy::prelude::*;
use std::collections::BTreeMap;
use structure::Frame;

/// Fragment blocks of one body by block id.
type Fragments = BTreeMap<u32, FragmentBlock>;

/// The fragment blocks of the building's queued hits, launched along the hit direction and
/// crowded around the hit centre (ascending): those of the static compound, and those of each
/// island body (its blocks not leaving, rest geometry in the island's frame).
pub(super) fn demolish(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    stress: &mut BuildingStress,
    b: &Building,
    islands: &[(Entity, Vec<u32>, Option<Frame>)],
    speed: f64,
) -> (Vec<FragmentBlock>, BTreeMap<Entity, Vec<FragmentBlock>>) {
    if damage.hits.is_empty() {
        return (Vec::new(), BTreeMap::new());
    }
    let structure = &*b.structure;
    let mut statics = damage.state.clone();
    for (block, home) in (0u32..).zip(stress.effective_home(damage)) {
        if home != BlockHome::Static {
            statics.remove_block(structure, block);
        }
    }
    let island_states: Vec<(Entity, Frame, structure::StructureState)> = islands
        .iter()
        .filter_map(|(e, blocks, frame)| {
            let members = blocks
                .iter()
                .copied()
                .filter(|block| !stress.leaving.contains_key(block))
                .collect();
            Some((*e, (*frame)?, state_of(structure, &damage.state, &members)))
        })
        .collect();
    let mut out: Fragments = BTreeMap::new();
    let mut island_out: BTreeMap<Entity, Fragments> = BTreeMap::new();
    for hit in damage.hits.drain(..) {
        stress.hit_ordinal += 1;
        let blocks = structure
            .damage_zone_world(&statics, hit.center, hit.radius)
            .map(|zone| zone.blocks)
            .unwrap_or_default();
        let velocity = hit.direction.normalize_or_zero() * speed as f32;
        let fragment = |block| FragmentBlock {
            block,
            velocity,
            contact: hit.center,
            whole: false,
        };
        let mut reached = !blocks.is_empty();
        for block in blocks {
            out.entry(block).or_insert(fragment(block));
        }
        for (island, frame, state) in &island_states {
            let blocks = structure
                .damage_zone(state, frame.to_local(hit.center), hit.radius)
                .map(|zone| zone.blocks)
                .unwrap_or_default();
            reached |= !blocks.is_empty();
            let into = island_out.entry(*island).or_default();
            for block in blocks {
                into.entry(block).or_insert(fragment(block));
            }
        }
        if !reached {
            debug!("hit on building {} reached no static or island block", b.id);
            ctx.log.0.push(LogEntry::Refused {
                step: ctx.step.get(),
                building: b.id,
                reason: Refusal::Empty,
            });
        }
    }
    let islands = island_out
        .into_iter()
        .filter(|(_, f)| !f.is_empty())
        .map(|(e, f)| (e, f.into_values().collect()))
        .collect();
    (out.into_values().collect(), islands)
}
