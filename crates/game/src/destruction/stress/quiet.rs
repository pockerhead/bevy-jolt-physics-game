//! The quiet rule of a building: a tick leaves its model D state unchanged when nothing of it
//! moves, waits or is loaded, so a quiet building skips its per-building work between its
//! judgement ticks (`destruction.idle_skip`, on by default; `--idle-skip off` runs every building
//! every tick).
//!
//! A building is quiet when, in this order (the first failing condition is its reason):
//! 0. no block is home in a zone body;
//! 1. its damage has no op, pending island, withheld weld, held body, hit or weld, and is idle
//!    (`lifetime::idle`);
//! 2. its stress has no detach, leaving block, waiting fragment, split retry, whole-body solve,
//!    hinge or resting weight, waits for no cap, and its gravity solve has no work;
//! 3. no contact load names it this tick;
//! 4. every island body is asleep in Jolt, asleep since before this step and past the rest rule
//!    (`island_awake`); 5. no island's `Transform` changed this tick and none was struck, landed
//!    or has a whole-body set waiting (`island_changed`);
//! 6. none of its fragment pieces is awake and none is unsettled;
//! 7. no island of another building holds a contact on its blocks (a domino target).
//!
//! A quiet building is retired when nothing of it is left standing or flying: no static, zone or
//! island block and no live fragment piece.
//!
//! The rule is judged at the end of every building tick that ran (`Quiet`, kept on the building
//! with what its skipped ticks give the others). At the next tick start it wakes on (`wake`):
//! W1 its judgement tick (`support_due`; never for a retired building), W2 a queued hit, W3 a
//! contact load, W4 an island in Jolt's active list or with a changed `Transform`, struck or
//! landed, or an awake piece, W5 a domino target. A building that does not wake skips the
//! lifetime, the sets and the per-building loop of the tick; what they would give the others
//! comes from its `Quiet`: the piece walk's visit list (`step < support_due`: none visited), its
//! island eviction candidates (past the islands' mark), its live counts and island homes. A
//! building whose bodies the slept-pile merge or the budget takes this tick runs the rest of the
//! tick (`Skips::rest`). `QuietAudit` (gates) replays the full work instead and compares.

use super::BuildingStress;
use super::advance::Roots;
use super::budget::SlowIsland;
use super::contacts::ContactLoad;
use super::profile::{LoopCounts, PieceCensus};
use super::split::island_bodies;
use super::whole::{self, WholeBodyState};
use crate::destruction::damage::{Advance, BlockHome, BuildingDamage};
use crate::destruction::islands::IslandRoot;
use crate::destruction::lifetime::{Live, Rest, idle, rested};
use bevy::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

/// Every island body with its building and `Transform` (read-only).
pub(super) type IslandRoots<'w, 's> =
    Query<'w, 's, (Entity, &'static IslandRoot, Ref<'static, Transform>)>;

/// Per building root.
type ByRoot<T> = BTreeMap<Entity, Vec<T>>;

/// An island eviction candidate's key: (asleep since, building id, first block).
pub(super) type IslandKey = (u64, u64, u32);

/// A quiet building, as judged at the end of its last tick that ran: since when it is quiet,
/// whether it is retired, and what a skipped tick gives the others: its island homes (the
/// whole-body motion), its island eviction candidates (before the live-zone test) and its live
/// islands and pieces (the caps).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Quiet {
    pub since: u64,
    pub retired: bool,
    pub islands: Vec<(Entity, Vec<u32>)>,
    pub candidates: Vec<(IslandKey, SlowIsland)>,
    pub live_islands: usize,
    pub live_pieces: usize,
}

/// A building's quiet state (`BuildingStress::quiet_state`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuietState {
    Active,
    Quiet,
    Retired,
}

/// The quiet rule's inputs of one tick over every building: the island bodies in Jolt's active
/// list after the step and their roots, the roots of the islands whose `Transform` changed, and
/// the domino targets (roots of the blocks another building's island holds a contact on).
#[derive(Debug, Default)]
pub(super) struct TickSeen {
    pub active_islands: BTreeSet<Entity>,
    pub active_roots: BTreeSet<Entity>,
    pub changed_roots: BTreeSet<Entity>,
    pub targets: BTreeSet<Entity>,
}

/// What the tick knows of one building besides its state: its root, its StableId, whether a
/// contact load named it and whether one of its pieces is awake.
#[derive(Clone, Copy, Debug)]
pub(super) struct Named {
    pub root: Entity,
    pub id: u64,
    pub loaded: bool,
    pub awake_pieces: bool,
}

impl TickSeen {
    /// Records `e` of Jolt's active list if it is an island body.
    pub fn active(&mut self, islands: &IslandRoots, e: Entity) {
        if let Ok((_, island, _)) = islands.get(e) {
            self.active_islands.insert(e);
            self.active_roots.insert(island.building);
        }
    }

    /// Records the changed islands' roots and the domino targets.
    pub fn changes(&mut self, islands: &IslandRoots, state: &WholeBodyState) {
        self.changed_roots = islands
            .iter()
            .filter(|(_, _, t)| t.is_changed())
            .map(|(_, island, _)| island.building)
            .collect();
        self.targets = state.held().filter_map(|h| h.on.map(|(r, _)| r)).collect();
    }

    /// Judges one building at the end of its tick (module docs) and counts the verdict into
    /// `loops` (`quiet`, `retired`, `not_quiet`): its `Quiet` when quiet (quiet since its last
    /// `Quiet`'s start, if it had one).
    pub fn judge(
        &self,
        ctx: &Advance,
        n: Named,
        (damage, stress): (&BuildingDamage, &BuildingStress),
        at: (u64, Rest),
        state: &WholeBodyState,
        loops: &mut LoopCounts,
    ) -> Option<Quiet> {
        let islands: Vec<(Entity, Vec<u32>)> = whole::island_homes(damage).into_iter().collect();
        let touched =
            |i: Entity| state.struck().contains_key(&i) || state.landed(i) || state.is_pending(i);
        let seen = Seen {
            loaded: n.loaded,
            active: self.active_roots.contains(&n.root),
            changed: self.changed_roots.contains(&n.root)
                || islands.iter().any(|(i, _)| touched(*i)),
            awake_pieces: n.awake_pieces,
            target: self.targets.contains(&n.root),
        };
        let ids: Vec<Entity> = islands.iter().map(|(i, _)| *i).collect();
        let busy = stress.gravity.busy();
        let reason = quiet_reason(damage, stress, busy, at, &ids, seen)
            .or_else(|| (!asleep_in_jolt(ctx, &ids)).then_some(Reason::IslandAwake));
        if let Some(reason) = reason {
            loops.not_quiet[reason as usize] += 1;
            return None;
        }
        let retired = retired(damage, stress);
        loops.quiet += 1;
        loops.retired += u32::from(retired);
        Some(Quiet {
            since: stress.quiet.as_ref().map_or(at.0, |q| q.since),
            retired,
            islands,
            candidates: candidates(ctx, damage, n.id, n.root),
            live_islands: Live::of(damage).islands + stress.islands_in_flight(),
            live_pieces: stress.live_pieces(),
        })
    }

    /// The buildings in `order` whose `Quiet` does not wake this tick (module docs), counting the
    /// first wake input of every quiet building that wakes into `loops.w_reason`.
    pub fn would_skip(
        &self,
        (order, roots): (&[(u64, Entity)], &Roots),
        step: u64,
        (loads, awake): (&ByRoot<ContactLoad>, &ByRoot<Entity>),
        state: &WholeBodyState,
        loops: &mut LoopCounts,
    ) -> BTreeSet<Entity> {
        let mut out = BTreeSet::new();
        for &(_, root) in order {
            let Ok((.., damage, stress)) = roots.get(root) else {
                continue;
            };
            let Some(q) = &stress.quiet else {
                continue;
            };
            let inputs = WakeInputs {
                step,
                support_due: stress.support_due,
                retired: q.retired,
                hits: !damage.hits.is_empty(),
                loaded: loads.contains_key(&root),
                changed: self.changed_roots.contains(&root),
                active: self.active_roots.contains(&root),
                touched: q
                    .islands
                    .iter()
                    .any(|(i, _)| state.struck().contains_key(i) || state.landed(*i)),
                awake_pieces: awake.contains_key(&root),
                target: self.targets.contains(&root),
            };
            match wake(&inputs) {
                None => {
                    out.insert(root);
                }
                Some(w) => loops.w_reason[w as usize] += 1,
            }
        }
        out
    }
}

/// Whether every island body of `islands` with a native body is asleep in Jolt.
fn asleep_in_jolt(ctx: &Advance, islands: &[Entity]) -> bool {
    islands.iter().all(|&e| {
        ctx.bodies
            .body_of(e)
            .and_then(|id| ctx.jolt.body(id).ok())
            .is_none_or(|native| !native.is_active())
    })
}

/// The island eviction candidates the lifetime of a quiet building pushes (`budget`): every
/// island with a native body (all asleep), keyed by the step it fell asleep at, before the
/// live-zone test.
fn candidates(
    ctx: &Advance,
    damage: &BuildingDamage,
    id: u64,
    root: Entity,
) -> Vec<(IslandKey, SlowIsland)> {
    island_bodies(ctx, damage)
        .into_iter()
        .filter(|(island, ..)| {
            ctx.bodies
                .body_of(*island)
                .and_then(|b| ctx.jolt.body(b).ok())
                .is_some()
        })
        .map(|(island, blocks, _)| {
            let since = damage.rest.get(&island).copied().unwrap_or(u64::MAX - 1);
            ((since, id, blocks[0]), (root, island, blocks))
        })
        .collect()
}

/// Which buildings skip this tick: in the lifetime (`l1`), and in the sets and the per-building
/// loop (`rest`: `l1` without the roots the slept-pile merge or the budget touched). Without
/// `apply` (an audit, or the piece walk audit) nothing is skipped and the sets say what would be.
#[derive(Debug, Default)]
pub(super) struct Skips {
    apply: bool,
    pub l1: BTreeSet<Entity>,
    pub rest: BTreeSet<Entity>,
}

impl Skips {
    pub fn new(l1: BTreeSet<Entity>, apply: bool) -> Self {
        Self {
            apply,
            rest: l1.clone(),
            l1,
        }
    }

    /// Whether `root` skips its lifetime this tick.
    pub fn skips_lifetime(&self, root: Entity) -> bool {
        self.apply && self.l1.contains(&root)
    }

    /// Whether `root` skips its sets and its per-building loop this tick.
    pub fn skips_rest(&self, root: Entity) -> bool {
        self.apply && self.rest.contains(&root)
    }

    /// What a skipped building's lifetime gives the tick (module docs): its piece walk's visit
    /// list (none visited, while its support judgement is not due) and its live pieces' census.
    pub fn lifetime(
        stress: &BuildingStress,
        (id, root): (u64, Entity),
        step: u64,
        visited: &mut Vec<(u64, Entity, Vec<Entity>)>,
        census: &mut PieceCensus,
        loops: &mut LoopCounts,
    ) {
        if step < stress.support_due {
            visited.push((id, root, Vec::new()));
        }
        census.live += stress.piece_rest.live.len() as u32;
        loops.skipped += 1;
    }

    /// Counts the buildings that skipped the rest of the tick as quiet (and retired) into
    /// `loops`; the others were judged.
    pub fn count(&self, roots: &Roots, loops: &mut LoopCounts) {
        for &root in self.rest.iter().filter(|_| self.apply) {
            if let Ok((.., stress)) = roots.get(root) {
                loops.quiet += 1;
                loops.retired += u32::from(stress.quiet.as_ref().is_some_and(|q| q.retired));
            }
        }
    }

    /// The cached island eviction candidates of every building skipped in the lifetime, without
    /// the islands the slept-pile merge took (`merged`), in `order`.
    pub fn candidates(
        &self,
        (order, roots): (&[(u64, Entity)], &Roots),
        merged: &BTreeSet<Entity>,
        out: &mut Vec<(IslandKey, SlowIsland)>,
    ) {
        for &(_, root) in order {
            if !self.skips_lifetime(root) {
                continue;
            }
            let Ok((.., stress)) = roots.get(root) else {
                continue;
            };
            let cached = stress.quiet.iter().flat_map(|q| &q.candidates);
            out.extend(
                cached
                    .filter(|(_, (_, island, _))| !merged.contains(island))
                    .cloned(),
            );
        }
    }

    /// The roots the slept-pile merge or the budget took bodies from: they run the rest of the
    /// tick.
    pub fn touched(&mut self, roots: &BTreeSet<Entity>) {
        for root in roots {
            self.rest.remove(root);
        }
    }

    /// The live islands and pieces of a building: cached while it skips the rest of the tick.
    pub fn live(
        &self,
        root: Entity,
        damage: &BuildingDamage,
        stress: &BuildingStress,
    ) -> LiveCount {
        match stress.quiet.as_ref().filter(|_| self.skips_rest(root)) {
            Some(q) => (q.live_islands, q.live_pieces),
            None => (
                Live::of(damage).islands + stress.islands_in_flight(),
                stress.live_pieces(),
            ),
        }
    }

    /// The island homes of a building for the whole-body motion: cached while it skips.
    pub fn islands(
        &self,
        root: Entity,
        damage: &BuildingDamage,
        stress: &BuildingStress,
    ) -> Vec<(Entity, Vec<u32>)> {
        match stress.quiet.as_ref().filter(|_| self.skips_rest(root)) {
            Some(q) => q.islands.clone(),
            None => whole::island_homes(damage).into_iter().collect(),
        }
    }
}

/// Live islands and live pieces of a building.
pub(super) type LiveCount = (usize, usize);

/// The first failing condition of the quiet rule (module docs), as an index of
/// `profile::QUIET_REASON_NAMES`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reason {
    Zone,
    Damage,
    Stress,
    Load,
    IslandAwake,
    IslandChanged,
    Pieces,
    Target,
}

/// What the tick saw of the building besides its state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Seen {
    /// A contact load (compound or island) named the building this tick.
    pub loaded: bool,
    /// One of its island bodies is in Jolt's active list after this tick's step.
    pub active: bool,
    /// One of its island bodies' `Transform` changed this tick, or one was struck by a block of
    /// another building, landed, or has a whole-body set waiting.
    pub changed: bool,
    /// One of its fragment pieces was awake.
    pub awake_pieces: bool,
    /// An island of another building holds a contact on its blocks.
    pub target: bool,
}

/// The quiet rule's verdict: `None` when quiet, else the first failing condition. `busy`: the
/// gravity solve has work (`Gravity::busy`).
pub(super) fn quiet_reason(
    damage: &BuildingDamage,
    stress: &BuildingStress,
    busy: bool,
    (step, rest): (u64, Rest),
    islands: &[Entity],
    seen: Seen,
) -> Option<Reason> {
    if damage.home.iter().any(|h| matches!(h, BlockHome::Zone(_))) {
        return Some(Reason::Zone);
    }
    let damage_quiet = damage.op.is_none()
        && damage.pending_islands.is_empty()
        && damage.withheld.is_empty()
        && damage.held.is_empty()
        && damage.hits.is_empty()
        && damage.welds.is_empty()
        && idle(damage);
    if !damage_quiet {
        return Some(Reason::Damage);
    }
    let stress_quiet = stress.detaches.is_empty()
        && stress.leaving.is_empty()
        && stress.pending_fragments.is_empty()
        && stress.split_retry.is_empty()
        && stress.whole.is_empty()
        && stress.hinges.is_empty()
        && stress.resting.is_empty()
        && !stress.deferred.any()
        && !busy;
    if !stress_quiet {
        return Some(Reason::Stress);
    }
    if seen.loaded {
        return Some(Reason::Load);
    }
    let asleep = |&island: &Entity| {
        damage.rest.get(&island).is_some_and(|&s| s < step) && rested(damage, island, step, rest)
    };
    if seen.active || !islands.iter().all(asleep) {
        return Some(Reason::IslandAwake);
    }
    if seen.changed {
        return Some(Reason::IslandChanged);
    }
    if seen.awake_pieces || !stress.piece_rest.unsettled.is_empty() {
        return Some(Reason::Pieces);
    }
    if seen.target {
        return Some(Reason::Target);
    }
    None
}

/// Whether a quiet building is retired (module docs).
pub(super) fn retired(damage: &BuildingDamage, stress: &BuildingStress) -> bool {
    stress.piece_rest.live.is_empty()
        && damage.home.iter().all(|h| {
            !matches!(
                h,
                BlockHome::Static | BlockHome::Zone(_) | BlockHome::Island(_)
            )
        })
}

/// The first wake input of a quiet building (module docs), as an index of `LoopCounts::w_reason`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Wake {
    Judgement,
    Hit,
    Load,
    Moved,
    Target,
}

/// What a tick start knows of a quiet building.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct WakeInputs {
    pub step: u64,
    pub support_due: u64,
    pub retired: bool,
    /// A hit is queued (`BuildingDamage::hits`).
    pub hits: bool,
    /// A contact load names it this tick.
    pub loaded: bool,
    /// One of its islands' `Transform` changed, one is in Jolt's active list, one was struck or
    /// landed; one of its pieces is awake.
    pub changed: bool,
    pub active: bool,
    pub touched: bool,
    pub awake_pieces: bool,
    /// An island of another building holds a contact on its blocks.
    pub target: bool,
}

/// The first wake input of a quiet building this tick, `None`: it skips (module docs).
pub(super) fn wake(i: &WakeInputs) -> Option<Wake> {
    if !i.retired && i.step >= i.support_due {
        return Some(Wake::Judgement);
    }
    if i.hits {
        return Some(Wake::Hit);
    }
    if i.loaded {
        return Some(Wake::Load);
    }
    if i.changed || i.active || i.touched || i.awake_pieces {
        return Some(Wake::Moved);
    }
    if i.target {
        return Some(Wake::Target);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::shipped_text;
    use crate::destruction::damage::{Hit, HitSource, Op, Zone};
    use crate::destruction::stress::gravity::Gravity;
    use crate::destruction::stress::ops::DetachOp;
    use crate::destruction::stress::precompute::precompute_building;
    use crate::destruction::stress::{Deferred, fragments::FragmentBlock};
    use crate::proving_ground::building::tower_building;
    use std::sync::Arc;
    use stress::StressConfig;
    use structure::{Structure, StructureConfig};

    fn entity(n: u32) -> Entity {
        Entity::from_raw_u32(n).expect("entity")
    }

    fn tower() -> Arc<Structure> {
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
        Arc::new(structure::generate(&b, &cfg).unwrap())
    }

    fn hit() -> Hit {
        Hit {
            center: Vec3::ZERO,
            direction: Vec3::X,
            radius: 1.0,
            source: HitSource::Debug,
            block: None,
        }
    }

    const REST: Rest = Rest {
        asleep_steps: 128,
        still_steps: 256,
        still_m: 0.01,
        creep_m: 0.005,
    };
    const STEP: u64 = 1000;
    const ISLAND: u32 = 7;

    /// A quiet building: block 0 an island asleep since step 10, the rest static; nothing in
    /// flight.
    fn quiet_building(s: &Arc<Structure>) -> (BuildingDamage, BuildingStress) {
        let cfg = StressConfig::from_ron_str(&shipped_text("game/stress.ron")).unwrap();
        let rest = Arc::new(precompute_building(s, &cfg));
        let gravity = Gravity::fresh(Arc::clone(s), rest.pre.clone(), &cfg);
        let stress = BuildingStress::new(rest, gravity, s.blocks().len());
        let mut damage = BuildingDamage::new(s);
        damage.home[0] = BlockHome::Island(entity(ISLAND));
        damage.rest.insert(entity(ISLAND), 10);
        (damage, stress)
    }

    fn reason(d: &BuildingDamage, st: &BuildingStress, busy: bool, seen: Seen) -> Option<Reason> {
        quiet_reason(d, st, busy, (STEP, REST), &[entity(ISLAND)], seen)
    }

    /// Each condition alone flips the verdict to its reason (`lifetime::idle`'s own conditions
    /// are `idle_needs_every_condition`).
    #[test]
    fn quiet_needs_every_condition() {
        let s = tower();
        let (d0, st0) = quiet_building(&s);
        assert_eq!(
            reason(&d0, &st0, false, Seen::default()),
            None,
            "the base is quiet"
        );
        type Edit = Box<dyn Fn(&mut BuildingDamage, &mut BuildingStress, &mut bool, &mut Seen)>;
        let edits: Vec<(Reason, &str, Edit)> = vec![
            (
                Reason::Zone,
                "zone home",
                Box::new(|d, _, _, _| d.home[1] = BlockHome::Zone(entity(8))),
            ),
            (
                Reason::Damage,
                "op",
                Box::new(|d, _, _, _| {
                    d.op = Some(Op::Wake {
                        dest: entity(5),
                        blocks: vec![1],
                        hit: hit(),
                    })
                }),
            ),
            (
                Reason::Damage,
                "pending island",
                Box::new(|d, _, _, _| d.pending_islands.push_back(vec![1])),
            ),
            (
                Reason::Damage,
                "withheld",
                Box::new(|d, _, _, _| _ = d.withheld.insert(0, false)),
            ),
            (
                Reason::Damage,
                "held",
                Box::new(|d, _, _, _| _ = d.held.insert(entity(ISLAND))),
            ),
            (
                Reason::Damage,
                "hit",
                Box::new(|d, _, _, _| d.hits.push_back(hit())),
            ),
            (
                Reason::Damage,
                "weld",
                Box::new(|d, _, _, _| _ = d.welds.insert(0, entity(9))),
            ),
            (
                Reason::Damage,
                "not idle",
                Box::new(|d, _, _, _| {
                    d.zones.push(Zone {
                        blocks: vec![2],
                        hit: hit(),
                        armed_at: None,
                        push_until: None,
                        pushed: BTreeSet::new(),
                    })
                }),
            ),
            (
                Reason::Stress,
                "detach",
                Box::new(|_, st, _, _| {
                    st.detaches.push(DetachOp {
                        islands: Vec::new(),
                        fragments: None,
                    })
                }),
            ),
            (
                Reason::Stress,
                "leaving",
                Box::new(|_, st, _, _| {
                    _ = st.leaving.insert(
                        1,
                        crate::destruction::stress::Leaving {
                            dest: entity(5),
                            as_fragments: true,
                        },
                    )
                }),
            ),
            (
                Reason::Stress,
                "pending fragment",
                Box::new(|_, st, _, _| {
                    _ = st.pending_fragments.insert(
                        1,
                        FragmentBlock {
                            block: 1,
                            velocity: Vec3::ZERO,
                            contact: Vec3::ZERO,
                            whole: false,
                        },
                    )
                }),
            ),
            (
                Reason::Stress,
                "split retry",
                Box::new(|_, st, _, _| _ = st.split_retry.insert(entity(ISLAND))),
            ),
            (
                Reason::Stress,
                "resting weight",
                Box::new(|_, st, _, _| {
                    _ = st
                        .resting
                        .insert((1, entity(9)), (Default::default(), Default::default()))
                }),
            ),
            (
                Reason::Stress,
                "deferred",
                Box::new(|_, st, _, _| {
                    st.deferred = Deferred {
                        pieces: true,
                        islands: false,
                    }
                }),
            ),
            (
                Reason::Stress,
                "gravity busy",
                Box::new(|_, _, b, _| *b = true),
            ),
            (
                Reason::Load,
                "loaded",
                Box::new(|_, _, _, s| s.loaded = true),
            ),
            (
                Reason::IslandAwake,
                "active in Jolt",
                Box::new(|_, _, _, s| s.active = true),
            ),
            (
                Reason::IslandAwake,
                "awake",
                Box::new(|d, _, _, _| _ = d.rest.remove(&entity(ISLAND))),
            ),
            (
                Reason::IslandAwake,
                "asleep this step",
                Box::new(|d, _, _, _| _ = d.rest.insert(entity(ISLAND), STEP)),
            ),
            (
                Reason::IslandAwake,
                "not rested",
                Box::new(|d, _, _, _| _ = d.rest.insert(entity(ISLAND), STEP - 5)),
            ),
            (
                Reason::IslandChanged,
                "changed",
                Box::new(|_, _, _, s| s.changed = true),
            ),
            (
                Reason::Pieces,
                "awake piece",
                Box::new(|_, _, _, s| s.awake_pieces = true),
            ),
            (
                Reason::Pieces,
                "unsettled piece",
                Box::new(|_, st, _, _| _ = st.piece_rest.unsettled.insert(entity(11))),
            ),
            (
                Reason::Target,
                "target",
                Box::new(|_, _, _, s| s.target = true),
            ),
        ];
        for (want, name, edit) in edits {
            let (mut d, mut st) = quiet_building(&s);
            let (mut busy, mut seen) = (false, Seen::default());
            edit(&mut d, &mut st, &mut busy, &mut seen);
            assert_eq!(reason(&d, &st, busy, seen), Some(want), "{name}");
        }
    }

    /// Retired: nothing static, in a zone or an island, and no live piece; each alone keeps it.
    #[test]
    fn retired_needs_nothing_left() {
        let s = tower();
        let (mut d, mut st) = quiet_building(&s);
        d.home.fill(BlockHome::Gone);
        assert!(retired(&d, &st));
        let kept: [(&str, BlockHome); 3] = [
            ("static", BlockHome::Static),
            ("zone", BlockHome::Zone(entity(3))),
            ("island", BlockHome::Island(entity(3))),
        ];
        for (name, home) in kept {
            let mut d = d.clone();
            d.home[2] = home;
            assert!(!retired(&d, &st), "{name}");
        }
        d.home[2] = BlockHome::Rubble(entity(4));
        assert!(retired(&d, &st), "rubble");
        st.piece_rest.live.insert(entity(11));
        assert!(!retired(&d, &st), "a live piece");
    }

    /// Each wake input alone wakes a quiet building; a retired one has no judgement tick.
    #[test]
    fn wake_needs_one_input() {
        let base = WakeInputs {
            step: 50,
            support_due: 60,
            ..WakeInputs::default()
        };
        assert_eq!(wake(&base), None, "the base skips");
        let cases: [(Wake, &str, WakeInputs); 9] = [
            (
                Wake::Judgement,
                "W1 judgement due",
                WakeInputs { step: 60, ..base },
            ),
            (Wake::Hit, "W2 hit", WakeInputs { hits: true, ..base }),
            (
                Wake::Load,
                "W3 load",
                WakeInputs {
                    loaded: true,
                    ..base
                },
            ),
            (
                Wake::Moved,
                "W4 changed",
                WakeInputs {
                    changed: true,
                    ..base
                },
            ),
            (
                Wake::Moved,
                "W4 active",
                WakeInputs {
                    active: true,
                    ..base
                },
            ),
            (
                Wake::Moved,
                "W4 struck or landed",
                WakeInputs {
                    touched: true,
                    ..base
                },
            ),
            (
                Wake::Moved,
                "W4 awake piece",
                WakeInputs {
                    awake_pieces: true,
                    ..base
                },
            ),
            (
                Wake::Target,
                "W5 target",
                WakeInputs {
                    target: true,
                    ..base
                },
            ),
            (
                Wake::Hit,
                "a retired building wakes on a hit",
                WakeInputs {
                    step: 60,
                    retired: true,
                    hits: true,
                    ..base
                },
            ),
        ];
        for (want, name, inputs) in cases {
            assert_eq!(wake(&inputs), Some(want), "{name}");
        }
        let retired = WakeInputs {
            step: 600,
            retired: true,
            ..base
        };
        assert_eq!(
            wake(&retired),
            None,
            "a retired building has no judgement tick"
        );
    }
}
