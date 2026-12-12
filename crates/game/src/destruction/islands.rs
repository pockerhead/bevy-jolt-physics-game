//! Islands of a damaged building: the parts of the static compound that no longer reach the
//! ground through static blocks, and their detach as one dynamic compound body each.

use super::damage::{
    Advance, BlockHome, Building, BuildingDamage, IslandDrop, LogEntry, Op, StaticMask,
};
use super::welds::withhold_root_welds;
use bevy::prelude::*;
use oxijolt_bevy::oxijolt::limits::MAX_MASS;
use oxijolt_bevy::{
    CollisionEventsEnabled, DetachIsland, FixedChildPoses, Friction, GravityScale, Mass, RigidBody,
};
use std::collections::BTreeSet;
use structure::{Structure, StructureState};

/// The dynamic body of an island that left a building's compound; its blocks are its
/// `CompoundBlock` children.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct IslandRoot {
    pub building: Entity,
}

/// On a compound child that moved into an island body.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct IslandBlock {
    pub building: Entity,
    pub block: u32,
}

/// The `Mass` of an island body: the sum of its block masses (f64), clamped at oxijolt's
/// `MAX_MASS`, the largest mass a dynamic body may have.
pub fn island_mass(structure: &Structure, blocks: &[u32]) -> (f64, f32) {
    let sum: f64 = blocks
        .iter()
        .map(|&b| f64::from(structure.blocks()[b as usize].mass))
        .sum();
    (sum, sum.min(f64::from(MAX_MASS)) as f32)
}

/// Queues the detach of every island of `islands` (static, ungrounded, lowest first) into a new
/// dynamic island body each, all in one tick: the plugin runs all islands of a zone in one
/// `Prepare` with one rebuild of the compound, and each fails alone. Every weld naming the root is
/// withheld first. The bodies start at `GravityScale(0)` and are held: they are created inside
/// `Prepare`, and their welds can only reach Jolt one `Prepare` later.
pub fn start_drop_islands(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    b: &Building,
    islands: Vec<Vec<u32>>,
) {
    withhold_root_welds(ctx, damage, &b.structure, b.root, b.ground);
    let friction = ctx.setup.structure.materials.concrete.friction;
    let mut drops = Vec::with_capacity(islands.len());
    for blocks in islands {
        let (mass_sum, mass) = island_mass(&b.structure, &blocks);
        // Children are never moved in place; moving one needs `FixedChildPoses` re-inserted.
        // `CollisionEventsEnabled`: the island's landing on its building's static remainder (or on
        // another building) is an impact (`impact`).
        let dest = ctx
            .commands
            .spawn((
                IslandRoot { building: b.root },
                Mass(mass),
                Friction(friction),
                GravityScale(0.0),
                FixedChildPoses,
                CollisionEventsEnabled,
            ))
            .id();
        damage.held.insert(dest);
        let children = blocks.iter().map(|&i| b.compound.0[i as usize]).collect();
        ctx.commands.entity(dest).queue(DetachIsland {
            children,
            motion: RigidBody::Dynamic,
        });
        drops.push(IslandDrop {
            dest,
            blocks,
            mass_sum,
        });
    }
    damage.op = Some(Op::DropIslands {
        drops,
        done: BTreeSet::new(),
    });
}

/// The island left the compound as the body `dest`: its blocks move home and are marked, the
/// static mask shrinks, and the commit is logged.
pub fn finish_drop_island(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    b: &Building,
    dest: Entity,
    blocks: Vec<u32>,
    mass_sum: f64,
) {
    for &block in &blocks {
        damage.home[block as usize] = BlockHome::Island(dest);
        ctx.commands
            .entity(b.compound.0[block as usize])
            .try_insert(IslandBlock {
                building: b.root,
                block,
            });
    }
    ctx.commands
        .entity(b.root)
        .try_insert(StaticMask(damage.static_mask().into()));
    let mass = mass_sum.min(f64::from(MAX_MASS)) as f32;
    ctx.log.0.push(LogEntry::Island {
        step: ctx.step.get(),
        building: b.id,
        blocks,
        mass_sum,
        mass,
        clamped: mass_sum > f64::from(MAX_MASS),
    });
}

/// The ungrounded islands of the blocks whose home is `Static`, over the intact bonds of `state`:
/// every non-static block is removed first, so a static part that stands only on dynamic blocks is
/// ungrounded. Lowest first (smallest local min y of the island, then smallest block id); each
/// island's blocks ascending.
pub fn ungrounded_static_islands(
    structure: &Structure,
    state: &StructureState,
    home: &[BlockHome],
) -> Vec<Vec<u32>> {
    let mut statics = state.clone();
    for (block, h) in (0u32..).zip(home) {
        if *h != BlockHome::Static {
            statics.remove_block(structure, block);
        }
    }
    let mut islands: Vec<(f32, Vec<u32>)> = structure
        .islands(&statics)
        .islands
        .into_iter()
        .filter(|island| !island.grounded)
        .map(|island| {
            let low = island
                .blocks
                .iter()
                .map(|&b| structure.blocks()[b as usize].min().y)
                .fold(f32::INFINITY, f32::min);
            (low, island.blocks)
        })
        .collect();
    islands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1[0].cmp(&b.1[0])));
    islands.into_iter().map(|(_, blocks)| blocks).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::shipped_text;
    use crate::proving_ground::building::tower_building;
    use bevy::prelude::{Entity, Vec2};
    use structure::{BlockKind, StructureConfig};

    fn tower() -> Structure {
        let cfg = StructureConfig::from_ron_str(&shipped_text("world/structure.ron")).unwrap();
        let b = tower_building(
            3,
            (1, 1),
            3.6,
            0.0,
            cfg.bay_span,
            cfg.column.width,
            Vec2::ZERO,
        );
        structure::generate(&b, &cfg).unwrap()
    }

    #[test]
    fn intact_and_dynamic_ground_floor() {
        let s = tower();
        let state = s.intact_state();
        let mut home = vec![BlockHome::Static; s.blocks().len()];
        assert!(ungrounded_static_islands(&s, &state, &home).is_empty());
        // Every ground-floor column dynamic: the rest stands only on dynamic blocks.
        let zone = Entity::from_raw_u32(1).unwrap();
        for (i, b) in s.blocks().iter().enumerate() {
            if b.kind == BlockKind::Column && b.level == 0 {
                home[i] = BlockHome::Zone(zone);
            }
        }
        let islands = ungrounded_static_islands(&s, &state, &home);
        assert!(!islands.is_empty());
        let lows: Vec<f32> = islands
            .iter()
            .map(|i| {
                i.iter()
                    .map(|&b| s.blocks()[b as usize].min().y)
                    .fold(f32::INFINITY, f32::min)
            })
            .collect();
        assert!(
            lows.windows(2).all(|w| w[0] <= w[1]),
            "lowest first: {lows:?}"
        );
        for island in &islands {
            assert!(island.windows(2).all(|w| w[0] < w[1]));
            assert!(
                island
                    .iter()
                    .all(|&b| home[b as usize] == BlockHome::Static)
            );
        }
        // Every ground bond broken: the whole building is one ungrounded island.
        let mut broken = state.clone();
        for (i, bond) in s.bonds().iter().enumerate() {
            if bond.b == structure::BondEnd::Ground {
                broken.break_bond(i as u32);
            }
        }
        let all_static = vec![BlockHome::Static; s.blocks().len()];
        assert_eq!(ungrounded_static_islands(&s, &broken, &all_static).len(), 1);
    }
}
