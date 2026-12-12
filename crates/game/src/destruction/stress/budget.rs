//! The debris budget of model D. Fragment pieces (cut pieces and whole-block rubble) count against
//! `max_destruction_bodies`, island bodies against `max_islands_in_flight`, over every building.
//!
//! - **Eviction** (once per tick, after the lifetime): past `fragment.evict_above` of a cap, slow
//!   debris (asleep, or slower than `fragment.evict_speed`) leaves until the count is back at the
//!   mark (slow: under the speed for `fragment.evict_seconds`, so a part released at rest is not
//!   taken in its first ticks of fall). Oldest first: pieces by the step they got their body,
//!   islands asleep longest first (then the awake slow ones), each by building and block. An
//!   island with a detach in flight from it is never evicted. Eviction asks the rest merge's
//!   support rule (`lifetime::RubbleSupport`): debris on the ground or rubble merges into its
//!   building's rubble before its rest time, bottom round first, oldest first in a round; only when
//!   no such debris is left is the oldest unsupported debris removed (`LogEntry::PiecesKilled`,
//!   `LogEntry::Killed`), never frozen as rubble on what may still go. So the room a falling part
//!   or a crushed column needs comes from debris that already lies still.
//! - **Admission** (`admit_fragments`, at a separation): fragment blocks that do not all fit as
//!   pieces leave whole (one body each), lowest first; those that do not fit at all wait in
//!   `BuildingStress::pending_fragments` and still stand. A separation that left anything waiting
//!   (fragments, rubble, islands) is retried every tick while its cap has room; its refusal is
//!   logged once, when the wait starts.

use super::StressStats;
use super::advance::Roots;
use super::fragments::{
    Evictable, FragmentBlock, FragmentBody, FragmentPiece, PieceMerge, Slow, kill_pieces,
    merge_pieces, piece_pose,
};
use super::piece_support::{CachedHit, PieceBox, SupportAudit, piece_rounds};
use super::profile::{LoopCounts, PieceCensus};
use super::split::island_bodies;
use crate::destruction::damage::{Advance, BlockHome, Building, BuildingDamage};
use crate::destruction::lifetime::{RubbleSupport, kill, merge, resting_of};
use bevy::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use structure::Structure;

/// An island the budget may merge: asleep since `since` (`u64::MAX`: awake but slow), its body
/// and blocks.
pub(super) struct IslandEvictable {
    pub since: u64,
    pub island: Entity,
    pub blocks: Vec<u32>,
}

/// The slow island bodies of a building without a detach in flight from them (`slow` keeps since
/// when each island is under the speed).
pub(super) fn island_candidates(
    ctx: &Advance,
    damage: &BuildingDamage,
    splitting: &BTreeSet<Entity>,
    slow: &mut BTreeMap<Entity, u64>,
    rule: Slow,
) -> Vec<IslandEvictable> {
    let step = ctx.step.get();
    let mut out: Vec<IslandEvictable> = island_bodies(ctx, damage)
        .into_iter()
        .map(|(island, blocks, _)| IslandEvictable {
            since: 0,
            island,
            blocks,
        })
        .collect();
    let islands: BTreeSet<Entity> = out.iter().map(|c| c.island).collect();
    slow.retain(|e, _| islands.contains(e));
    out.retain_mut(|c| {
        let Some(native) = ctx
            .bodies
            .body_of(c.island)
            .and_then(|id| ctx.jolt.body(id).ok())
        else {
            return false;
        };
        let asleep = !native.is_active();
        let speed = Vec3::from(native.linear_velocity()).length();
        if !rule.track(slow, c.island, step, asleep, speed) || splitting.contains(&c.island) {
            return false;
        }
        c.since = if asleep {
            damage.rest.get(&c.island).copied().unwrap_or(u64::MAX - 1)
        } else {
            u64::MAX
        };
        true
    });
    out
}

/// A piece eviction candidate's key: (body step, building id, block, piece).
pub(super) type PieceKey = (u64, u64, u32, u32);

/// An island eviction candidate: its building's root, its body and its blocks.
pub(super) type SlowIsland = (Entity, Entity, Vec<u32>);

/// Drops the island candidates (key, (root, island, blocks)) a live zone holds (`live_zone`):
/// their rest boxes are built only when the budget reads them (past its mark), and a candidate's
/// boxes do not change between its building's lifetime and the eviction.
pub(super) fn outside_live_zones<K>(
    ctx: &Advance,
    roots: &Roots,
    ground: Option<Entity>,
    candidates: &mut Vec<(K, SlowIsland)>,
    loops: &mut LoopCounts,
) {
    candidates.retain(|(_, (root, island, blocks))| {
        let Ok((_, id, destructible, compound, damage, _)) = roots.get(*root) else {
            return true;
        };
        loops.island_boxes += 1;
        let b = Building {
            structure: Arc::clone(&destructible.structure),
            compound,
            root: *root,
            id: id.0,
            ground,
        };
        let body = [(*island, blocks.clone())];
        !ctx.live_zones
            .hold(&resting_of(ctx, damage, &b, &body).boxes)
    });
}

/// The candidates to evict so that `live` comes back to the mark `floor(share × cap)`; none while
/// `live` is at or under it (module docs). `judge` answers the support round of each candidate of
/// a slice (`lifetime::RubbleSupport::rounds`, `None`: unsupported); it is asked about the `need`
/// oldest candidates, then about all of them if too few of those are supported.
/// Returns those to merge (supported, by round, then oldest first) and those to remove (the
/// oldest unsupported, only when too few are supported).
pub(super) fn over_mark<K: Ord, T>(
    live: usize,
    cap: usize,
    share: f64,
    mut candidates: Vec<(K, T)>,
    mut judge: impl FnMut(&[T]) -> Vec<Option<u32>>,
) -> Evicted<T> {
    let mark = mark(cap, share);
    if live <= mark {
        return Evicted::default();
    }
    let need = live - mark;
    candidates.sort_by(|a, b| a.0.cmp(&b.0));
    let mut items: Vec<T> = candidates.into_iter().map(|(_, t)| t).collect();
    let mut n = need.min(items.len());
    let mut rounds = judge(&items[..n]);
    if rounds.iter().flatten().count() < need && n < items.len() {
        n = items.len();
        rounds = judge(&items);
    }
    let mut supported: Vec<(u32, usize)> = (0..)
        .zip(&rounds)
        .filter_map(|(i, r)| r.map(|r| (r, i)))
        .collect();
    supported.sort_unstable();
    supported.truncate(need);
    let short = need - supported.len();
    let unsupported = (0..).zip(&rounds).filter(|(_, r)| r.is_none());
    let remove: BTreeSet<usize> = unsupported.map(|(i, _)| i).take(short).collect();
    let merge: BTreeSet<usize> = supported.into_iter().map(|(_, i)| i).collect();
    items.truncate(n);
    let mut out = Evicted::default();
    for (i, t) in (0..).zip(items) {
        if merge.contains(&i) {
            out.merge.push(t);
        } else if remove.contains(&i) {
            out.remove.push(t);
        }
    }
    out
}

/// The mark of a cap: `floor(share × cap)`; the budget evicts only past it.
pub(super) fn mark(cap: usize, share: f64) -> usize {
    (share * cap as f64).floor() as usize
}

/// What the budget takes: debris merged into rubble and debris removed, oldest first.
pub(super) struct Evicted<T> {
    pub merge: Vec<T>,
    pub remove: Vec<T>,
}

impl<T> Default for Evicted<T> {
    fn default() -> Self {
        Self {
            merge: Vec::new(),
            remove: Vec::new(),
        }
    }
}

/// Splits the fragment blocks of a separation into those that leave now and those that wait,
/// within `room` bodies (module docs). Returns (leaving, their bodies, waiting).
pub(super) fn admit_fragments(
    structure: &Structure,
    mut fragments: Vec<FragmentBlock>,
    room: usize,
    per_block: usize,
) -> (Vec<FragmentBlock>, usize, Vec<FragmentBlock>) {
    if fragments.len() * per_block <= room {
        let bodies = fragments
            .iter()
            .map(|f| if f.whole { 1 } else { per_block })
            .sum();
        return (fragments, bodies, Vec::new());
    }
    fragments.sort_by_key(|f| (structure.blocks()[f.block as usize].level, f.block));
    for f in &mut fragments {
        f.whole = true;
    }
    let waiting = fragments.split_off(fragments.len().min(room));
    fragments.sort_by_key(|f| f.block);
    let bodies = fragments.len();
    (fragments, bodies, waiting)
}

/// Pieces and islands evicted from one building this tick.
#[derive(Default)]
pub(super) struct Evictions {
    pub pieces: Evicted<Evictable>,
    pub islands: Evicted<(Entity, Vec<u32>)>,
}

/// The pieces to evict this tick (`over_mark` over `slow`, (key, (root, piece))), judged by the
/// support rule. Pieces found unsupported that slept since are not cast again
/// (`PieceRest::known_unsupported`), the others' rays are cached (`piece_support`); a ray cast in
/// the first slice serves the second. Records the answers and the rays in their buildings.
#[expect(
    clippy::too_many_arguments,
    reason = "the eviction reads the buildings, the pieces, the support rule and the cap"
)]
pub(super) fn evict_pieces(
    ctx: &Advance,
    roots: &mut Roots,
    pieces: &Query<(&FragmentBody, &FragmentPiece)>,
    (support, support_audit): (&RubbleSupport, Option<&SupportAudit>),
    ground: Option<Entity>,
    (live_pieces, max_bodies, share): (usize, usize, f64),
    slow_pieces: Vec<(PieceKey, (Entity, Evictable))>,
    census: &mut PieceCensus,
) -> Evicted<(Entity, Evictable)> {
    let step = ctx.step.get();
    let mut judged: Vec<(Entity, Entity, bool)> = Vec::new();
    let mut cast_now: BTreeMap<Entity, (Entity, CachedHit)> = BTreeMap::new();
    let out = over_mark(live_pieces, max_bodies, share, slow_pieces, |slice| {
        let records = |root: Entity| roots.get(root).ok().map(|(.., stress)| &stress.piece_rest);
        let known = |(root, s): &(Entity, Evictable)| {
            records(*root).is_some_and(|r| r.known_unsupported(s.entity))
        };
        let judge: Vec<&(Entity, Evictable)> = slice.iter().filter(|p| !known(p)).collect();
        census.budget_judged += slice.len() as u32;
        let boxes: Vec<PieceBox> = judge
            .iter()
            .map(|(root, s)| {
                let r = records(*root);
                let kept = r.and_then(|r| r.hits.get(&s.entity).copied());
                PieceBox {
                    entity: s.entity,
                    half: s.body.half_extents,
                    pose: s.pose,
                    cached: cast_now.get(&s.entity).map(|c| c.1).or(kept),
                    asleep: r.and_then(|r| r.asleep.get(&s.entity).copied()),
                }
            })
            .collect();
        let (rounds, fresh) = piece_rounds(
            support,
            &ctx.jolt,
            (step, ground),
            &|h| piece_pose(ctx, pieces, h),
            &boxes,
            support_audit,
        );
        census.budget_rays += fresh.len() as u32;
        let root_of: BTreeMap<Entity, Entity> = judge.iter().map(|(r, s)| (s.entity, *r)).collect();
        for (e, hit) in fresh {
            cast_now.insert(e, (root_of[&e], hit));
        }
        let found: BTreeMap<Entity, Option<u32>> =
            judge.iter().map(|(_, s)| s.entity).zip(rounds).collect();
        judged.extend(
            judge
                .iter()
                .map(|(root, s)| (*root, s.entity, found[&s.entity].is_some())),
        );
        slice
            .iter()
            .map(|(_, s)| found.get(&s.entity).copied().flatten())
            .collect()
    });
    for (root, e, supported) in judged {
        if let Ok((.., mut stress)) = roots.get_mut(root) {
            stress.piece_rest.record_support(step, [(e, supported)]);
        }
    }
    for (e, (root, hit)) in cast_now {
        if let Ok((.., mut stress)) = roots.get_mut(root) {
            stress.piece_rest.hits.insert(e, hit);
        }
    }
    out
}

/// Applies the tick's evictions (`over_mark` of the pieces, (root, piece), and of the islands),
/// building by building in root order: merged into the building's rubble or removed, taken off
/// the live counts (islands, pieces). Returns the roots it took debris from.
pub(super) fn apply_evictions(
    ctx: &mut Advance,
    roots: &mut Roots,
    pieces: &Query<(&FragmentBody, &FragmentPiece)>,
    ground: Option<Entity>,
    (pieces_out, islands_out): (Evicted<(Entity, Evictable)>, Evicted<SlowIsland>),
    (live_islands, live_pieces): (&mut usize, &mut usize),
    (stats, census): (&mut StressStats, &mut PieceCensus),
) -> BTreeSet<Entity> {
    let mut evictions: BTreeMap<Entity, Evictions> = BTreeMap::new();
    for (root, m) in pieces_out.merge {
        evictions.entry(root).or_default().pieces.merge.push(m);
    }
    for (root, m) in pieces_out.remove {
        evictions.entry(root).or_default().pieces.remove.push(m);
    }
    for (root, island, blocks) in islands_out.merge {
        let e = evictions.entry(root).or_default();
        e.islands.merge.push((island, blocks));
    }
    for (root, island, blocks) in islands_out.remove {
        let e = evictions.entry(root).or_default();
        e.islands.remove.push((island, blocks));
    }
    let touched = evictions.keys().copied().collect();
    for (root, evicted) in evictions {
        let Ok((_, id, destructible, compound, mut damage, mut stress)) = roots.get_mut(root)
        else {
            continue;
        };
        let b = Building {
            structure: Arc::clone(&destructible.structure),
            compound,
            root,
            id: id.0,
            ground,
        };
        let merged: Vec<PieceMerge> = evicted
            .pieces
            .merge
            .iter()
            .filter_map(|e| e.merge(pieces))
            .collect();
        let n = merge_pieces(ctx, &mut damage, &mut stress, &b, merged);
        census.evicted_merged += n as u32;
        census.evicted_removed += evicted.pieces.remove.len() as u32;
        *live_pieces -= n;
        stats.pieces_evicted += n as u64;
        let removed: Vec<(Entity, FragmentBody)> = evicted
            .pieces
            .remove
            .iter()
            .map(|e| (e.entity, e.body))
            .collect();
        kill_pieces(ctx, &mut stress, &b, &removed);
        *live_pieces -= removed.len();
        stats.pieces_removed += removed.len() as u64;
        for (island, blocks) in evicted.islands.merge {
            merge(ctx, &mut damage, &b, &[(island, blocks.clone())]);
            if damage.home[blocks[0] as usize] != BlockHome::Island(island) {
                stress.islands_mass.remove(&island);
                stress.split_retry.remove(&island);
                *live_islands -= 1;
                stats.islands_evicted += 1;
            }
        }
        for (island, blocks) in evicted.islands.remove {
            kill(ctx, &mut damage, &b, &[(island, blocks)]);
            stress.islands_mass.remove(&island);
            stress.split_retry.remove(&island);
            *live_islands -= 1;
            stats.islands_removed += 1;
        }
    }
    touched
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::shipped_text;
    use crate::proving_ground::building::tower_building;
    use structure::StructureConfig;

    fn fragment(block: u32) -> FragmentBlock {
        FragmentBlock {
            block,
            velocity: Vec3::ZERO,
            contact: Vec3::ZERO,
            whole: false,
        }
    }

    /// What a test candidate lies on.
    #[derive(Clone, Copy)]
    enum On {
        Ground,
        Body(char),
        Nothing,
    }

    /// `over_mark` (cap 10, mark 7) with the support of `table` judged like the rule does, within
    /// each slice asked; also the slice sizes asked.
    fn evict(
        live: usize,
        candidates: &[(u32, char)],
        table: &[(char, On)],
    ) -> (Vec<char>, Vec<char>, Vec<usize>) {
        let mut asked = Vec::new();
        let out = over_mark(live, 10, 0.75, candidates.to_vec(), |items: &[char]| {
            asked.push(items.len());
            let on = |c: char| table.iter().find(|(x, _)| *x == c).expect("table").1;
            let mut round: Vec<Option<u32>> = items
                .iter()
                .map(|&c| matches!(on(c), On::Ground).then_some(0))
                .collect();
            for k in 1..=items.len() as u32 {
                for i in 0..items.len() {
                    if let On::Body(below) = on(items[i])
                        && round[i].is_none()
                        && let Some(j) = items.iter().position(|&x| x == below)
                        && round[j].is_some_and(|r| r < k)
                    {
                        round[i] = Some(k);
                    }
                }
            }
            round
        });
        (out.merge, out.remove, asked)
    }

    #[test]
    fn over_mark_takes_the_oldest_down_to_the_mark() {
        let candidates = [(3, 'c'), (1, 'a'), (2, 'b'), (4, 'd')];
        let all = [
            ('a', On::Ground),
            ('b', On::Ground),
            ('c', On::Ground),
            ('d', On::Ground),
        ];
        assert_eq!(evict(7, &candidates, &all), (vec![], vec![], vec![]));
        assert_eq!(
            evict(9, &candidates, &all),
            (vec!['a', 'b'], vec![], vec![2])
        );
        assert_eq!(
            evict(20, &candidates, &all),
            (vec!['a', 'b', 'c', 'd'], vec![], vec![4])
        );
    }

    #[test]
    fn over_mark_merges_supported_first_and_removes_only_the_rest() {
        let candidates = [(1, 'a'), (2, 'b'), (3, 'c'), (4, 'd'), (5, 'e')];
        // The two oldest lie on what may go; 'c' rests on 'e', which lies on the ground.
        let table = [
            ('a', On::Nothing),
            ('b', On::Nothing),
            ('c', On::Body('e')),
            ('d', On::Nothing),
            ('e', On::Ground),
        ];
        // One to take: none of the oldest one is supported, so all are asked ('c' counts only
        // with 'e' in the slice); the bottom round first.
        assert_eq!(
            evict(8, &candidates, &table),
            (vec!['e'], vec![], vec![1, 5])
        );
        // Two: 'e' and the body on it.
        assert_eq!(
            evict(9, &candidates, &table),
            (vec!['c', 'e'], vec![], vec![2, 5])
        );
        // Four: every supported one merges, the oldest unsupported are removed.
        assert_eq!(
            evict(11, &candidates, &table),
            (vec!['c', 'e'], vec!['a', 'b'], vec![4, 5])
        );
        // The oldest are supported: only they are asked.
        let ground_first = [
            ('a', On::Ground),
            ('b', On::Body('a')),
            ('c', On::Nothing),
            ('d', On::Nothing),
            ('e', On::Ground),
        ];
        assert_eq!(
            evict(9, &candidates, &ground_first),
            (vec!['a', 'b'], vec![], vec![2])
        );
    }

    #[test]
    fn fragments_leave_whole_lowest_first_and_the_rest_wait() {
        let config: StructureConfig = ron::from_str(&shipped_text("world/structure.ron")).unwrap();
        let building = tower_building(3, (1, 1), 3.6, 0.0, 4.0, 0.4, Vec2::ZERO);
        let s = structure::generate(&building, &config).unwrap();
        let column = |level: u32| {
            (0u32..)
                .zip(s.blocks())
                .filter(|(_, b)| b.kind == structure::BlockKind::Column && b.level == level)
                .map(|(i, _)| i)
                .next()
                .unwrap()
        };
        let (low, mid, high) = (column(0), column(1), column(2));
        let all = vec![fragment(high), fragment(low), fragment(mid)];
        // Room for every piece: unchanged.
        let (leave, bodies, wait) = admit_fragments(&s, all.clone(), 12, 4);
        assert_eq!((leave, bodies, wait.len()), (all.clone(), 12, 0));
        // Room for three bodies: all leave whole.
        let (leave, bodies, wait) = admit_fragments(&s, all.clone(), 3, 4);
        assert!(leave.iter().all(|f| f.whole) && bodies == 3 && wait.is_empty());
        // Room for two: the two lowest leave, the highest waits.
        let (leave, bodies, wait) = admit_fragments(&s, all, 2, 4);
        let mut left: Vec<u32> = leave.iter().map(|f| f.block).collect();
        left.sort_unstable();
        let mut want = vec![low, mid];
        want.sort_unstable();
        assert_eq!((left, bodies), (want, 2));
        assert_eq!(wait.iter().map(|f| f.block).collect::<Vec<_>>(), vec![high]);
    }
}
