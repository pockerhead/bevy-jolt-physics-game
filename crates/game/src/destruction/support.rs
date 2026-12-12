//! The support rule of model D's rest merge and debris budget (`lifetime`, "Support"): what
//! resting bodies rest on, asked of the physics world.

use super::lifetime::RubbleRoot;
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use oxijolt_bevy::{JoltWorld, SpatialQuery, SpatialQueryFilter};
use std::collections::BTreeMap;

/// A resting body the rest merge may take: the boxes of its colliders (half extents, world pose)
/// and the bodies it is made of.
#[derive(Clone, Debug)]
pub struct Resting {
    pub boxes: Vec<(Vec3, Transform)>,
    pub own: Vec<Entity>,
}

/// A support of a resting body that merges: the ground or rubble, or a body of the resting set.
enum Under {
    Fixed,
    Resting(usize),
}

/// The support rule of model D's rest merge (module docs): what resting bodies rest on, asked of
/// the physics world.
#[derive(SystemParam)]
pub struct RubbleSupport<'w, 's> {
    space: SpatialQuery<'w>,
    rubble: Query<'w, 's, (), With<RubbleRoot>>,
}

impl RubbleSupport<'_, '_> {
    /// Which of `resting` rest on the ground or rubble, directly or through others of `resting`
    /// that do. What a box rests on is what lies under its centre: the first hit of a ray down
    /// from it over its half height plus the penetration slop and the speculative contact distance
    /// (a resting support lies within that). A support that may move or go (a building's compound,
    /// an island, other debris), or none under the centre, does not count.
    pub fn grounded(
        &self,
        jolt: &JoltWorld,
        ground: Option<Entity>,
        resting: &[Resting],
    ) -> Vec<bool> {
        self.rounds(jolt, ground, resting)
            .into_iter()
            .map(|r| r.is_some())
            .collect()
    }

    /// [`Self::grounded`] with the round each grounded body is found in: 0 on the ground or
    /// rubble, `k + 1` on a body of round `k`. A set that takes every body up to a round takes the
    /// support of each.
    pub fn rounds(
        &self,
        jolt: &JoltWorld,
        ground: Option<Entity>,
        resting: &[Resting],
    ) -> Vec<Option<u32>> {
        let hits: Vec<Vec<Option<Entity>>> = resting
            .iter()
            .map(|r| {
                r.boxes
                    .iter()
                    .map(|&b| self.cast(jolt, b, &r.own))
                    .collect()
            })
            .collect();
        self.rounds_from(ground, &index_of(resting), &hits)
    }

    /// What lies under the centre of one box (half extents, world pose) of a body made of `own`:
    /// the first hit of its support ray ([`Self::grounded`]).
    pub fn cast(
        &self,
        jolt: &JoltWorld,
        (half, pose): (Vec3, Transform),
        own: &[Entity],
    ) -> Option<Entity> {
        let reach = jolt.penetration_slop() + jolt.speculative_contact_distance();
        let filter = SpatialQueryFilter::new().excluding(own);
        let depth = Mat3::from_quat(pose.rotation).row(1).abs().dot(half) + reach;
        let hit = self
            .space
            .cast_ray(pose.translation, Dir3::NEG_Y, depth, filter)
            .ok()
            .flatten()?;
        Some(hit.entity)
    }

    /// Whether `e` is a rubble compound.
    pub fn is_rubble(&self, e: Entity) -> bool {
        self.rubble.contains(e)
    }

    /// [`Self::rounds`] from the hits of every box of every body (`hits[i]`, [`Self::cast`]);
    /// `index` names the body each entity of the set belongs to.
    pub fn rounds_from(
        &self,
        ground: Option<Entity>,
        index: &BTreeMap<Entity, usize>,
        hits: &[Vec<Option<Entity>>],
    ) -> Vec<Option<u32>> {
        let under: Vec<Vec<Under>> = hits
            .iter()
            .map(|boxes| {
                boxes
                    .iter()
                    .filter_map(|&hit| {
                        let hit = hit?;
                        if Some(hit) == ground || self.rubble.contains(hit) {
                            Some(Under::Fixed)
                        } else {
                            index.get(&hit).map(|&j| Under::Resting(j))
                        }
                    })
                    .collect()
            })
            .collect();
        let mut round: Vec<Option<u32>> = under
            .iter()
            .map(|u| u.iter().any(|x| matches!(x, Under::Fixed)).then_some(0))
            .collect();
        for k in 1.. {
            let next: Vec<usize> = (0..hits.len())
                .filter(|&i| {
                    round[i].is_none()
                        && under[i]
                            .iter()
                            .any(|x| matches!(x, Under::Resting(j) if round[*j].is_some()))
                })
                .collect();
            if next.is_empty() {
                break;
            }
            for i in next {
                round[i] = Some(k);
            }
        }
        round
    }
}

/// The body of `resting` each of their entities belongs to.
pub fn index_of(resting: &[Resting]) -> BTreeMap<Entity, usize> {
    (0..)
        .zip(resting)
        .flat_map(|(i, r)| r.own.iter().map(move |&e| (e, i)))
        .collect()
}
