//! The island census of `advance_stress` (`profile::IslandCensus`): what keeps the island bodies
//! alive, counted under `StressProfile` every `ISLAND_CENSUS_EVERY` steps. No rule reads it.

use super::advance::Roots;
use super::piles::SleptPiles;
use super::profile::IslandCensus;
use super::whole;
use crate::destruction::damage::{Advance, Building};
use crate::destruction::lifetime::{Rest, idle, part_moving, rested, resting_of};
use bevy::prelude::*;
use std::collections::BTreeSet;
use std::sync::Arc;

/// Counts every `IslandRoot` entity of `all` against the buildings' homes and detaches; the rested
/// small islands by what holds them (`IslandCensus`). `large`: `fragment.rubble_island_blocks`.
pub(super) fn island_census(
    ctx: &Advance,
    roots: &Roots,
    all: impl Iterator<Item = Entity>,
    slept: Option<&SleptPiles>,
    rest: Rest,
    large: usize,
) -> IslandCensus {
    let step = ctx.step.get();
    let ground = ctx.ground.single().ok();
    let mut c = IslandCensus {
        step,
        ..IslandCensus::default()
    };
    let mut homed: BTreeSet<Entity> = BTreeSet::new();
    let mut in_flight: BTreeSet<Entity> = BTreeSet::new();
    for (root, id, destructible, compound, damage, stress) in roots.iter() {
        for op in &stress.detaches {
            in_flight.extend(op.islands.iter().filter(|i| !i.done).map(|i| i.dest));
        }
        let moving = !stress.hinges.is_empty() || part_moving(damage, step, rest, large);
        let b = Building {
            structure: Arc::clone(&destructible.structure),
            compound,
            root,
            id: id.0,
            ground,
        };
        for (island, blocks) in whole::island_homes(damage) {
            homed.insert(island);
            let small = blocks.len() <= large;
            c.small += u32::from(small);
            c.large += u32::from(!small);
            let asleep = ctx
                .bodies
                .body_of(island)
                .and_then(|b| ctx.jolt.body(b).ok())
                .is_some_and(|n| !n.is_active());
            c.asleep += u32::from(asleep);
            if !rested(damage, island, step, rest) {
                continue;
            }
            c.rested += 1;
            if !small {
                continue;
            }
            c.held_moving += u32::from(moving);
            c.held_not_idle += u32::from(!idle(damage));
            let body = [(island, blocks)];
            c.held_zone += u32::from(
                ctx.live_zones
                    .hold(&resting_of(ctx, damage, &b, &body).boxes),
            );
            c.held_slept += u32::from(slept.is_some_and(|s| s.holds(island)));
            let since = damage.rest.get(&island).copied().unwrap_or(u64::MAX);
            c.unsupported_seen += u32::from(since.saturating_add(2 * rest.asleep_steps) < step);
        }
    }
    for e in all {
        c.roots += 1;
        if homed.contains(&e) {
            c.homed += 1;
        } else if in_flight.contains(&e) {
            c.in_flight += 1;
        } else {
            c.orphans += 1;
        }
    }
    c
}
