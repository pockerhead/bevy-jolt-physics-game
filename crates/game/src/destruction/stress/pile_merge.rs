//! The whole-pile merge (model D, `pile_sleep.mode: Whole`; `advance_stress` calls it after its
//! building loop): a slept pile (`piles`) that has slept `lifetime.rest_seconds` goes into rubble
//! whole, in one tick, or stays a sleeping dynamic pile. All or none: taking part of a touching
//! pile wakes the rest through its contacts, and the rubble republish wakes its bounds again.
//! Slept piles are judged in id order:
//! - **Wait** (judged again next tick, no rays): a member gone or awake (`pile_sleep` ends the
//!   record), a member's building with a hinge, a part moving or not idle (`lifetime::idle`), a
//!   member in a live zone, or an island member with a hinge, a detach in flight or a refused
//!   split.
//! - **Large islands** (more than `fragment.rubble_island_blocks` blocks) never merge: model D keeps
//!   them as (sleeping) bodies, breakable by hits and by what lands on them. They are no part of
//!   the merge: the rest of the pile (its *mergeable* members) is judged without them, so a member
//!   that rests on one is unsupported. A pile of large islands alone is kept.
//! - **Kept** (not judged again while the record lives): an island block without a pose, a
//!   mergeable member resting on neither the ground, nor rubble, nor a mergeable member that does
//!   (one support judgement over the whole pile, across its buildings), or a building whose rubble
//!   would outgrow oxijolt's shape extent with all its members in it. That union fitting, every
//!   merge step fits, so no mergeable member stays behind.
//! - **Merge**: per building in `StableId` order its pieces in one `merge_pieces` (key order), then
//!   its islands one by one (key order), all in this tick. The record ends; a large island the
//!   pile touched is woken by the removal and sleeps again on its own (or as a new pile).

use super::BuildingStress;
use super::advance::Roots;
use super::fragments::{FragmentBody, FragmentPiece, PieceMerge, merge_pieces, piece_pose};
use super::piece_support::{PieceBox, SupportAudit, piece_rounds};
use super::piles::PileKey;
use super::piles_record::{Judge, PileEnd, PileSleepRecord, PileSleepStats, SleptPile, SleptPiles};
use super::profile::PieceCensus;
use crate::destruction::damage::{Advance, BlockHome, Building, BuildingDamage};
use crate::destruction::lifetime::{
    Rest, Resting, RubbleSupport, block_poses, fit_span, merge, resting_of,
};
use bevy::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// What the whole-pile merge writes: the slept piles, and the counters and record when present.
pub(super) type PileMerges<'a> = (
    &'a mut SleptPiles,
    Option<&'a mut PileSleepStats>,
    Option<&'a mut PileSleepRecord>,
);

/// The rules of the merge: the rest rule (`asleep_steps`: how long a pile sleeps before it is
/// judged) and the island size kept as a body.
#[derive(Clone, Copy, Debug)]
pub(super) struct MergeRules {
    pub rest: Rest,
    pub large_island: usize,
}

/// One member of a judged pile: its key, body, building root and what it is.
struct Member {
    key: PileKey,
    e: Entity,
    root: Entity,
    kind: Kind,
}

enum Kind {
    Piece(FragmentBody, Transform),
    /// An island body's blocks (ascending).
    Island(Vec<u32>),
}

/// Why a pile stays a sleeping dynamic pile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kept {
    /// Large islands only.
    Large,
    Unsupported,
    Fit,
}

/// The rubble bounds `rubble` grown by every sphere `(centre, radius)` of `add` (`fit_span` one at
/// a time); `None` once one does not fit. Bounds only grow, so `Some` means every step fits.
pub fn fit_all(
    rubble: Option<(Vec3, Vec3)>,
    add: impl IntoIterator<Item = (Vec3, f32)>,
) -> Option<Option<(Vec3, Vec3)>> {
    let mut bounds = rubble;
    for (c, r) in add {
        bounds = Some(fit_span(bounds, (c - Vec3::splat(r), c + Vec3::splat(r)))?);
    }
    Some(bounds)
}

/// The building of `root` as `Building`, and its damage and stress (`None`: not a model D root).
fn building<'a>(
    roots: &'a Roots,
    root: Entity,
    ground: Option<Entity>,
) -> Option<(Building<'a>, &'a BuildingDamage, &'a BuildingStress)> {
    let (_, id, destructible, compound, damage, stress) = roots.get(root).ok()?;
    let b = Building {
        structure: Arc::clone(&destructible.structure),
        compound,
        root,
        id: id.0,
        ground,
    };
    Some((b, damage, stress))
}

/// Whether island `e` of `stress`'s building has a hinge, a detach in flight or a refused split.
fn busy(stress: &BuildingStress, e: Entity) -> bool {
    let detaching = stress.detaches.iter().any(|op| {
        let islands = op.islands.iter().filter(|i| !i.done).map(|i| i.parent);
        let fragments = op.fragments.iter().filter(|f| !f.done).map(|f| f.parent);
        islands.chain(fragments).any(|p| p == Some(e))
    });
    detaching || stress.hinges.contains_key(&e) || stress.split_retry.contains(&e)
}

/// The members of `pile` with their buildings, or `None` while it waits (module docs).
fn gather(
    ctx: &Advance,
    roots: &Roots,
    pieces: &Query<(&FragmentBody, &FragmentPiece)>,
    (by_id, blocked): (&BTreeMap<u64, Entity>, &BTreeSet<Entity>),
    pile: &SleptPile,
) -> Option<Vec<Member>> {
    let ground = ctx.ground.single().ok();
    let mut out = Vec::with_capacity(pile.members.len());
    for (&e, &key) in pile.members.iter().zip(&pile.keys) {
        let id = ctx.bodies.body_of(e)?;
        if ctx.jolt.body(id).ok()?.is_active() {
            return None;
        }
        let (root, kind) = match pieces.get(e) {
            Ok((body, _)) => (
                body.building,
                Kind::Piece(*body, *ctx.transforms.get(e).ok()?),
            ),
            Err(_) => (*by_id.get(&key.0)?, Kind::Island(Vec::new())),
        };
        if blocked.contains(&root) {
            return None;
        }
        let (b, damage, stress) = building(roots, root, ground)?;
        let kind = match kind {
            Kind::Piece(body, pose) => {
                if ctx.live_zones.hold(&[(body.half_extents, pose)]) {
                    return None;
                }
                Kind::Piece(body, pose)
            }
            Kind::Island(_) => {
                let blocks: Vec<u32> = (0u32..)
                    .zip(&damage.home)
                    .filter(|(_, h)| **h == BlockHome::Island(e))
                    .map(|(block, _)| block)
                    .collect();
                let zone = || {
                    let boxes = resting_of(ctx, damage, &b, &[(e, blocks.clone())]).boxes;
                    ctx.live_zones.hold(&boxes)
                };
                if blocks.is_empty() || busy(stress, e) || zone() {
                    return None;
                }
                Kind::Island(blocks)
            }
        };
        out.push(Member { key, e, root, kind });
    }
    Some(out)
}

/// Why the mergeable `members` stay a sleeping dynamic pile, or `None`: they merge (module docs).
/// Fresh support rays of pieces are kept in their buildings' records.
fn kept(
    ctx: &Advance,
    roots: &mut Roots,
    pieces: &Query<(&FragmentBody, &FragmentPiece)>,
    (support, audit): (&RubbleSupport, Option<&SupportAudit>),
    members: &[Member],
    census: &mut PieceCensus,
) -> Option<Kept> {
    let ground = ctx.ground.single().ok();
    let step = ctx.step.get();
    // A missing block pose counts as unsupported: the support rays need every box.
    let posed = |m: &Member| match &m.kind {
        Kind::Piece(..) => true,
        Kind::Island(blocks) => building(roots, m.root, ground)
            .is_some_and(|(b, damage, _)| block_poses(ctx, damage, &b, m.e, blocks).is_some()),
    };
    if !members.iter().all(posed) {
        return Some(Kept::Unsupported);
    }
    let rounds = if members.iter().all(|m| matches!(m.kind, Kind::Piece(..))) {
        let boxes: Vec<PieceBox> = members
            .iter()
            .filter_map(|m| {
                let Kind::Piece(body, pose) = m.kind else {
                    return None;
                };
                let (_, _, stress) = building(roots, m.root, ground)?;
                let records = &stress.piece_rest;
                Some(PieceBox {
                    entity: m.e,
                    half: body.half_extents,
                    pose,
                    cached: records.hits.get(&m.e).copied(),
                    asleep: records.asleep.get(&m.e).copied(),
                })
            })
            .collect();
        let (rounds, fresh) = piece_rounds(
            support,
            &ctx.jolt,
            (step, ground),
            &|h| piece_pose(ctx, pieces, h),
            &boxes,
            audit,
        );
        census.pile_merge_rays += fresh.len() as u32;
        let root_of: BTreeMap<Entity, Entity> = members.iter().map(|m| (m.e, m.root)).collect();
        for (e, hit) in fresh {
            if let Ok((.., mut stress)) = roots.get_mut(root_of[&e]) {
                stress.piece_rest.hits.insert(e, hit);
            }
        }
        rounds
    } else {
        let resting: Vec<Resting> = members
            .iter()
            .map(|m| match &m.kind {
                Kind::Piece(body, pose) => Resting {
                    boxes: vec![(body.half_extents, *pose)],
                    own: vec![m.e],
                },
                Kind::Island(blocks) => building(roots, m.root, ground).map_or(
                    Resting {
                        boxes: Vec::new(),
                        own: vec![m.e],
                    },
                    |(b, damage, _)| resting_of(ctx, damage, &b, &[(m.e, blocks.clone())]),
                ),
            })
            .collect();
        census.pile_merge_rays += resting.iter().map(|r| r.boxes.len() as u32).sum::<u32>();
        support.rounds(&ctx.jolt, ground, &resting)
    };
    if rounds.len() != members.len() || rounds.iter().any(Option::is_none) {
        return Some(Kept::Unsupported);
    }
    for (root, list) in by_building(members) {
        let Some((b, damage, _)) = building(roots, root, ground) else {
            return Some(Kept::Fit);
        };
        let spheres = list.iter().flat_map(|m| spheres(ctx, damage, &b, m));
        if fit_all(damage.rubble_bounds, spheres).is_none() {
            return Some(Kept::Fit);
        }
    }
    None
}

/// The bounding spheres `merge_pieces` and `lifetime::merge` take for one member's rubble
/// children: centre and the length of the half extents.
fn spheres(ctx: &Advance, damage: &BuildingDamage, b: &Building, m: &Member) -> Vec<(Vec3, f32)> {
    match &m.kind {
        Kind::Piece(body, pose) => vec![(pose.translation, body.half_extents.length())],
        Kind::Island(blocks) => {
            let poses = block_poses(ctx, damage, b, m.e, blocks).unwrap_or_default();
            let half = |&block: &u32| b.structure.blocks()[block as usize].half_extents.length();
            poses
                .iter()
                .map(|t| t.translation)
                .zip(blocks.iter().map(half))
                .collect()
        }
    }
}

/// `members` by building root, in the order of the buildings' `StableId` (the key's first field),
/// each in key order.
fn by_building(members: &[Member]) -> Vec<(Entity, Vec<&Member>)> {
    let mut out: BTreeMap<(u64, Entity), Vec<&Member>> = BTreeMap::new();
    for m in members {
        out.entry((m.key.0, m.root)).or_default().push(m);
    }
    out.into_iter()
        .map(|((_, root), list)| (root, list))
        .collect()
}

/// Judges every due slept pile and merges those that go (module docs). `order`: the buildings
/// `(StableId, root)`; `blocked`: the roots with a hinge, a part moving or not idle this tick.
/// Returns the merged bodies (no longer eviction candidates) and the roots they merged into.
#[expect(
    clippy::too_many_arguments,
    reason = "the merge reads the buildings, the pieces, the support rule, the holds and the records"
)]
pub(super) fn merge_slept_piles(
    ctx: &mut Advance,
    roots: &mut Roots,
    pieces: &Query<(&FragmentBody, &FragmentPiece)>,
    support: (&RubbleSupport, Option<&SupportAudit>),
    (order, blocked): (&[(u64, Entity)], &BTreeSet<Entity>),
    (slept, mut stats, mut record): PileMerges,
    rules: MergeRules,
    census: &mut PieceCensus,
) -> (BTreeSet<Entity>, BTreeSet<Entity>) {
    let step = ctx.step.get();
    let ground = ctx.ground.single().ok();
    let by_id: BTreeMap<u64, Entity> = order.iter().copied().collect();
    let due: Vec<u64> = slept
        .piles
        .iter()
        .filter(|(_, p)| {
            p.judge == Judge::Due && step >= p.slept_at.saturating_add(rules.rest.asleep_steps)
        })
        .map(|(&id, _)| id)
        .collect();
    let (mut out, mut touched) = (BTreeSet::new(), BTreeSet::new());
    for id in due {
        let Some(members) = gather(ctx, roots, pieces, (&by_id, blocked), &slept.piles[&id]) else {
            continue;
        };
        let large = |m: &Member| matches!(&m.kind, Kind::Island(b) if b.len() > rules.large_island);
        let members: Vec<Member> = members.into_iter().filter(|m| !large(m)).collect();
        let verdict = if members.is_empty() {
            Some(Kept::Large)
        } else {
            kept(ctx, roots, pieces, support, &members, census)
        };
        if let Some(why) = verdict {
            if let Some(pile) = slept.piles.get_mut(&id) {
                pile.judge = Judge::Kept;
            }
            match why {
                Kept::Large => census.piles_kept_large += 1,
                Kept::Unsupported => census.piles_kept_unsupported += 1,
                Kept::Fit => census.piles_kept_fit += 1,
            }
            if let Some(s) = stats.as_deref_mut() {
                match why {
                    Kept::Large => s.kept_large += 1,
                    Kept::Unsupported => s.kept_unsupported += 1,
                    Kept::Fit => s.kept_fit += 1,
                }
            }
            continue;
        }
        for (root, list) in by_building(&members) {
            let Ok((_, sid, destructible, compound, mut damage, mut stress)) = roots.get_mut(root)
            else {
                continue;
            };
            touched.insert(root);
            let b = Building {
                structure: Arc::clone(&destructible.structure),
                compound,
                root,
                id: sid.0,
                ground,
            };
            let merged: Vec<PieceMerge> = list
                .iter()
                .filter_map(|m| {
                    let Kind::Piece(body, pose) = m.kind else {
                        return None;
                    };
                    let (_, geometry) = pieces.get(m.e).ok()?;
                    Some(PieceMerge {
                        entity: m.e,
                        body,
                        geometry: Arc::clone(&geometry.0),
                        pose,
                    })
                })
                .collect();
            let n = merged.len();
            let moved = merge_pieces(ctx, &mut damage, &mut stress, &b, merged);
            debug_assert_eq!(moved, n, "a pre-checked piece stayed out of the rubble");
            for m in &list {
                let Kind::Island(blocks) = &m.kind else {
                    continue;
                };
                merge(ctx, &mut damage, &b, &[(m.e, blocks.clone())]);
                if damage.home[blocks[0] as usize] != BlockHome::Island(m.e) {
                    stress.islands_mass.remove(&m.e);
                    stress.split_retry.remove(&m.e);
                }
                debug_assert!(
                    damage.home[blocks[0] as usize] != BlockHome::Island(m.e),
                    "a pre-checked island stayed out of the rubble"
                );
            }
            debug_assert!(list.iter().all(|m| !stress.piece_rest.live.contains(&m.e)));
        }
        out.extend(members.iter().map(|m| m.e));
        census.piles_merged += 1;
        census.pile_merge_bodies += members.len() as u32;
        let Some(pile) = slept.end(id) else {
            continue;
        };
        if let Some(s) = stats.as_deref_mut() {
            s.ended_merged += 1;
            s.merged_bodies += members.len() as u64;
        }
        if let Some(rec) = record.as_deref_mut() {
            let first = pile.keys.iter().take(4).copied().collect();
            rec.ends.push((step, id, first, PileEnd::Merged));
            rec.merges
                .push((step, id, members.iter().map(|m| m.key).collect()));
        }
    }
    (out, touched)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxijolt_bevy::oxijolt::limits::MAX_SHAPE_EXTENT;

    /// The fit pre-check: spheres whose union stays under the extent fit (every step); one that
    /// takes the union past it fails, wherever it comes in the list, and so does a union of two
    /// spheres that each fit the rubble alone.
    #[test]
    fn pile_merge_fit_precheck_unit() {
        let edge = MAX_SHAPE_EXTENT - 1.0;
        let rubble = Some((Vec3::ZERO, Vec3::splat(10.0)));
        let near = [(Vec3::splat(5.0), 1.0), (Vec3::splat(20.0), 1.0)];
        let grown = fit_all(rubble, near).expect("fits").expect("bounds");
        assert_eq!(grown, (Vec3::ZERO, Vec3::splat(21.0)));
        let far = (Vec3::new(edge - 1.0, 5.0, 5.0), 1.5);
        assert!(fit_all(rubble, [far]).is_none(), "past the extent");
        assert!(
            fit_all(rubble, [near[0], far, near[1]]).is_none(),
            "in the middle"
        );
        let west = (Vec3::new(-edge / 2.0 - 2.0, 5.0, 5.0), 1.0);
        let east = (Vec3::new(edge / 2.0 + 2.0, 5.0, 5.0), 1.0);
        assert!(fit_all(None, [west]).is_some() && fit_all(None, [east]).is_some());
        assert!(fit_all(rubble, [west]).is_some() && fit_all(rubble, [east]).is_some());
        assert!(
            fit_all(rubble, [west, east]).is_none(),
            "each fits alone, the union does not"
        );
        assert_eq!(fit_all(None, []), Some(None), "nothing to add");
    }
}
