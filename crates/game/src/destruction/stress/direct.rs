//! Direct blows (`FixedPostUpdate`, `DestructionSystems::Impacts`): a `DirectHit` names one block
//! collider, a world point on it, a direction into it and an impulse, and becomes a model D contact
//! load of this tick, next to the ones `collect_contacts` makes from Jolt's contacts.
//!
//! For blows that are no contact: the eye laser and the hero ploughing through a building (the
//! hero is a virtual character whose filter leaves out building compounds; Jolt does not touch
//! them). The same block checks apply as
//! for a contact: a block of the static compound still at home, or a block of a live island body,
//! and not leaving. A building hit for the first time gets its `BuildingDamage` here; its stress
//! state exists from the next tick, so the first blow on an untouched building is dropped, and a
//! held blow (the laser) lands from the second tick on.
//!
//! No normalisation and no filters: the writer owns the impulse.

use super::{BuildingStress, ContactLoad, StressContacts, StressStats};
use crate::destruction::damage::{BlockHome, BuildingDamage};
use crate::destruction::islands::IslandBlock;
use crate::destruction::{CompoundBlock, CompoundBlocks, DestructibleStructure};
use bevy::prelude::*;
use oxijolt_bevy::{PhysicsStep, StableId};

/// One blow on the block whose collider is `collider` (module docs). `impulse` in N·s over this
/// tick, `direction` a unit vector into the block.
#[derive(Message, Clone, Copy, Debug, PartialEq)]
pub struct DirectHit {
    pub collider: Entity,
    pub point: Vec3,
    pub direction: Vec3,
    pub impulse: f32,
    pub impactor: Entity,
}

type Roots<'w, 's> = Query<
    'w,
    's,
    (
        &'static StableId,
        &'static DestructibleStructure,
        &'static CompoundBlocks,
        Option<&'static BuildingDamage>,
        Option<&'static BuildingStress>,
    ),
>;

/// See the module docs. Drains every tick.
pub fn apply_direct_hits(
    mut reader: MessageReader<DirectHit>,
    mut commands: Commands,
    step: Res<PhysicsStep>,
    blocks: Query<(&CompoundBlock, &ChildOf, Option<&IslandBlock>)>,
    roots: Roots,
    mut contacts: ResMut<StressContacts>,
    mut stats: ResMut<StressStats>,
) {
    for hit in reader.read() {
        let direction = hit.direction.normalize_or_zero();
        let strong = hit.impulse.is_finite() && hit.impulse > 0.0;
        if direction == Vec3::ZERO || !strong || !hit.point.is_finite() {
            continue;
        }
        let Ok((block, parent, island_block)) = blocks.get(hit.collider) else {
            continue;
        };
        let (root, island) = match island_block {
            Some(i) => (i.building, Some(parent.parent())),
            None => (parent.parent(), None),
        };
        let Ok((id, destructible, compound, damage, stress)) = roots.get(root) else {
            continue;
        };
        let index = block.index as usize;
        let home = match island {
            None => BlockHome::Static,
            Some(e) => BlockHome::Island(e),
        };
        if compound.0.get(index) != Some(&hit.collider)
            || damage.is_some_and(|d| d.home[index] != home)
        {
            continue;
        }
        let Some(_) = damage else {
            if island.is_none() {
                commands
                    .entity(root)
                    .try_insert(BuildingDamage::new(&destructible.structure));
            }
            continue;
        };
        if stress.is_some_and(|s| s.leaving.contains_key(&block.index)) {
            stats.contacts_on_leaving += 1;
            continue;
        }
        contacts.loads.push(ContactLoad {
            building: id.0,
            root,
            island,
            block: block.index,
            impactor: hit.impactor,
            points: vec![(hit.point, hit.impulse)],
            direction,
            step: step.get(),
        });
    }
}
