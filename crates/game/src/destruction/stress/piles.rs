//! Pile sleep (model D, `FixedPostUpdate`, `DestructionSystems::Piles`, after `Advance`): Jolt
//! sleeps a contact island only when every body in it is slow, so a pile of debris with a few
//! rocking members stays awake whole. `pile_sleep` groups the debris (fragment pieces and island
//! bodies) into piles by their open contacts, and asks the plugin to put a pile to sleep
//! (`SleepBodies`) once every awake member stayed within `pile_sleep.still_m` of an anchor for
//! `pile_sleep.still_seconds`. A pile asleep is not asked again; it is armed again only when Jolt
//! wakes a member.
//!
//! Contacts come from the plugin's `CollisionStart` / `CollisionEnd` (Starts read before Ends: a
//! contact that begins and ends in one step gives both). Pairs with a static body are counted
//! but join nothing. A pile is not asked while any of its members is in flight (a request not
//! answered yet), touches a dynamic body that is no debris (a thrown ball), is an island with a
//! hinge, a detach in flight or a refused split, lies in a live zone (next to the hero), or
//! touches a body removed this tick.
//!
//! An answered request makes the pile a **slept pile** (`SleptPiles`). Its members, and those of
//! a request in flight, are held out of the rest merge (`hold_slept`, `lifetime::apply_lifetime`):
//! taking one member into rubble would wake the pile through its contacts. With `mode: Whole` a
//! slept pile goes into rubble whole, in one tick, or stays a sleeping dynamic pile
//! (`pile_merge`). A slept pile ends when a member wakes or leaves (eviction, kill plane, despawn)
//! or when it merges.
//!
//! Everything that reaches state or a request is ordered by piece keys, never by `Entity`.

use super::BuildingStress;
use super::fragments::{Evictable, FragmentBody, PieceMerge};
pub use super::piles_record::{
    Judge, PendingPile, PileEnd, PileSleepRecord, PileSleepStats, SleptPile, SleptPiles,
};
use super::profile::{PieceCensus, StressProfile};
use crate::destruction::config::{DestructionConfig, PileSleepMode};
use crate::destruction::islands::IslandRoot;
use crate::destruction::lifetime::{Rest, Still, rest_steps, track_still_in};
use crate::destruction::live_zone::LiveZones;
use crate::destruction::{CompoundBlock, DestructibleStructure};
use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use oxijolt_bevy::oxijolt::{ActivationEvent, BodyPose};
use oxijolt_bevy::{
    CollisionEnd, CollisionSide, CollisionStart, JoltEntities, JoltWorld, PhysicsStep, RigidBody,
    SleepBodies, SleepOutcome, StableId, StepEvents,
};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// Ticks a request's members stay in `PileSleep::recent` after its outcome: a member woken in them
/// counts as a bounce (a diagnostic window, no rule reads it).
const BOUNCE_TICKS: u64 = 4;

/// The order of piles and members: `(StableId of the building, block, piece)` for a fragment piece,
/// `(StableId of the building, lowest block, u32::MAX)` for an island body.
pub type PileKey = (u64, u32, u32);

/// Open contacts between two bodies (sub-shape pairs), and whether one of them is static.
#[derive(Clone, Copy, Debug)]
pub struct Pair {
    pub open: u32,
    pub fixed: bool,
}

/// The state of `pile_sleep`.
#[derive(Resource, Debug, Default)]
pub struct PileSleep {
    /// Open contacts per unordered owner pair `(min, max)`.
    pub pairs: BTreeMap<(Entity, Entity), Pair>,
    /// The still records of the awake members.
    pub still: BTreeMap<Entity, Still>,
    /// Members of answered requests and the step of the answer, for `BOUNCE_TICKS`.
    pub recent: BTreeMap<Entity, u64>,
}

/// The last activation record of each body over `records` (oldest first): `true` awake.
pub fn last_activation<I: Ord>(records: impl IntoIterator<Item = (I, bool)>) -> BTreeMap<I, bool> {
    let mut last = BTreeMap::new();
    for (id, awake) in records {
        last.insert(id, awake);
    }
    last
}

/// The connected components of `nodes` (ascending) over the non-static `pairs`; every node is in
/// one, a node without pairs alone. Pairs naming a non-node are skipped. Components come in the
/// order of their first node, each ascending.
pub fn components(nodes: &[Entity], pairs: &BTreeMap<(Entity, Entity), Pair>) -> Vec<Vec<Entity>> {
    let mut parent: Vec<usize> = (0..nodes.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let index = |e: &Entity| nodes.binary_search(e).ok();
    for (&(a, b), pair) in pairs {
        if pair.fixed {
            continue;
        }
        if let (Some(a), Some(b)) = (index(&a), index(&b)) {
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
            parent[ra.max(rb)] = ra.min(rb);
        }
    }
    let mut groups: BTreeMap<usize, Vec<Entity>> = BTreeMap::new();
    for (i, &e) in nodes.iter().enumerate() {
        let r = root(&mut parent, i);
        groups.entry(r).or_default().push(e);
    }
    groups.into_values().collect()
}

/// What one tick's contact messages left besides the pairs: the live partners of a removed body,
/// and the Ends without an open pair.
pub struct Contacts {
    pub near_gone: BTreeSet<Entity>,
    pub unpaired: u64,
}

/// Applies one tick's contact messages to `pairs`: every Start (+1 on its owner pair, new pairs
/// `fixed` when an owner is static), then every End (-1, the pair gone at 0). Starts go first: a
/// contact that begins and ends within one step gives both in the same tick, and its End read
/// first would find no pair while its Start left one open for good.
pub fn record_contacts(
    pairs: &mut BTreeMap<(Entity, Entity), Pair>,
    starts: impl IntoIterator<Item = (Entity, Entity)>,
    ends: impl IntoIterator<Item = (CollisionSide, CollisionSide)>,
    fixed: impl Fn(Entity) -> bool,
) -> Contacts {
    for (a, b) in starts {
        let key = (a.min(b), a.max(b));
        let pair = pairs.entry(key).or_insert(Pair {
            open: 0,
            fixed: fixed(key.0) || fixed(key.1),
        });
        pair.open += 1;
    }
    let mut out = Contacts {
        near_gone: BTreeSet::new(),
        unpaired: 0,
    };
    let side = |s: CollisionSide| match s {
        CollisionSide::Live(e) => (e, false),
        CollisionSide::Removed(e) => (e, true),
    };
    for (s1, s2) in ends {
        let ((a, gone_a), (b, gone_b)) = (side(s1), side(s2));
        if gone_a {
            out.near_gone.insert(b);
        }
        if gone_b {
            out.near_gone.insert(a);
        }
        let key = (a.min(b), a.max(b));
        match pairs.get_mut(&key) {
            Some(pair) if pair.open > 1 => pair.open -= 1,
            Some(_) => {
                pairs.remove(&key);
            }
            None => out.unpaired += 1,
        }
    }
    out
}

/// Moves the resting pieces that `held` holds (a slept pile or a request in flight) to `slow`:
/// they stay eviction candidates and do not merge by their rest. Returns the others.
pub fn hold_slept(
    resting: Vec<PieceMerge>,
    slow: &mut Vec<Evictable>,
    born: &BTreeMap<Entity, u64>,
    held: Option<&SleptPiles>,
    census: &mut PieceCensus,
) -> Vec<PieceMerge> {
    let Some(held) = held else {
        return resting;
    };
    let mut out = Vec::with_capacity(resting.len());
    for m in resting {
        if held.holds(m.entity) {
            census.slept_held += 1;
            if let Some(&b) = born.get(&m.entity) {
                slow.push(Evictable::of(b, &m));
            }
        } else {
            out.push(m);
        }
    }
    out
}

/// Pile members: fragment pieces and island bodies.
type Debris = Or<(With<FragmentBody>, With<IslandRoot>)>;

/// What `pile_sleep` reads of the world.
#[derive(SystemParam)]
pub struct PileWorld<'w, 's> {
    pub step: Res<'w, PhysicsStep>,
    pub jolt: Res<'w, JoltWorld>,
    pub bodies: JoltEntities<'w, 's>,
    pub config: Res<'w, DestructionConfig>,
    pub fixed: Res<'w, Time<Fixed>>,
    pub pieces: Query<'w, 's, &'static FragmentBody>,
    pub debris: Query<'w, 's, Entity, Debris>,
    pub islands: Query<'w, 's, (&'static IslandRoot, &'static Children)>,
    pub blocks: Query<'w, 's, &'static CompoundBlock>,
    pub transforms: Query<'w, 's, &'static Transform>,
    pub rigid: Query<'w, 's, &'static RigidBody>,
    pub ids: Query<'w, 's, &'static StableId>,
    pub structures: Query<'w, 's, &'static DestructibleStructure>,
    pub stress: Query<'w, 's, &'static BuildingStress>,
    pub live_zones: LiveZones<'w, 's>,
}

impl PileWorld<'_, '_> {
    /// Whether `e` is a member (a fragment piece or an island body) with a live body.
    fn member(&self, e: Entity) -> bool {
        (self.pieces.contains(e) || self.islands.contains(e)) && self.bodies.body_of(e).is_some()
    }

    fn key(&self, e: Entity) -> PileKey {
        let id = |building| self.ids.get(building).map_or(u64::MAX, |s| s.0);
        if let Ok(p) = self.pieces.get(e) {
            return (id(p.building), p.block, p.piece);
        }
        let Ok((island, children)) = self.islands.get(e) else {
            return (u64::MAX, u32::MAX, u32::MAX);
        };
        let first = children
            .iter()
            .filter_map(|c| self.blocks.get(c).ok().map(|b| b.index))
            .min()
            .unwrap_or(u32::MAX);
        (id(island.building), first, u32::MAX)
    }

    /// Whether a live zone holds `e`: a piece by its bounds, an island by its blocks' boxes.
    fn in_zone(&self, e: Entity) -> bool {
        let Ok(pose) = self.transforms.get(e) else {
            return false;
        };
        if let Ok(p) = self.pieces.get(e) {
            return self.live_zones.hold(&[(p.half_extents, *pose)]);
        }
        let Ok((island, children)) = self.islands.get(e) else {
            return false;
        };
        let Ok(structure) = self.structures.get(island.building) else {
            return false;
        };
        let blocks = structure.structure.blocks();
        let boxes: Vec<(Vec3, Transform)> = children
            .iter()
            .filter_map(|c| {
                let b = self.blocks.get(c).ok()?;
                let t = self.transforms.get(c).ok()?;
                let half = blocks.get(b.index as usize)?.half_extents;
                Some((half, pose.mul_transform(*t)))
            })
            .collect();
        self.live_zones.hold(&boxes)
    }
}

/// The messages `pile_sleep` drains every tick.
type Readers<'w, 's> = (
    MessageReader<'w, 's, SleepOutcome>,
    MessageReader<'w, 's, StepEvents>,
    MessageReader<'w, 's, CollisionStart>,
    MessageReader<'w, 's, CollisionEnd>,
);

/// What `pile_sleep` writes.
type State<'w> = (
    ResMut<'w, PileSleep>,
    ResMut<'w, SleptPiles>,
    ResMut<'w, PileSleepStats>,
    Option<ResMut<'w, PileSleepRecord>>,
    Option<ResMut<'w, StressProfile>>,
);

/// See the module docs. Readers drain every tick; with `pile_sleep.mode: Off` it does nothing else.
pub fn pile_sleep(
    mut commands: Commands,
    w: PileWorld,
    (mut outcomes, mut batches, mut starts, mut ends): Readers,
    (mut state, mut slept, mut stats, mut record, mut profile): State,
    mut poses: Local<Vec<BodyPose>>,
) {
    let started = profile.is_some().then(Instant::now);
    let cfg = w.config.pile_sleep;
    if cfg.mode == PileSleepMode::Off {
        outcomes.clear();
        batches.clear();
        starts.clear();
        ends.clear();
        return;
    }
    let step = w.step.get();
    let state = &mut *state;
    let mut census = PieceCensus::default();
    let mut ended: BTreeMap<u64, PileEnd> = BTreeMap::new();

    // (a) Outcomes, in command order.
    for outcome in outcomes.read() {
        stats.despawned += outcome.despawned.len() as u64;
        if let Some(rec) = record.as_deref_mut() {
            let ok = outcome.result.is_ok();
            let n = outcome.bodies.len();
            rec.outcomes.push((step, n, ok, outcome.despawned.len()));
        }
        let Some(pending) = slept.take_pending(&outcome.bodies) else {
            warn!("pile sleep: an outcome answers no request in flight");
            continue;
        };
        match &outcome.result {
            Ok(()) => {
                let mut members: Vec<(PileKey, Entity)> = pending
                    .members
                    .iter()
                    .filter(|e| w.member(**e))
                    .map(|&e| (w.key(e), e))
                    .collect();
                members.sort_unstable();
                let id = slept.next_id;
                slept.next_id += 1;
                for &(_, e) in &members {
                    // A member of an older slept pile joins this one: the older one ends.
                    if let Some(old) = slept.member_of.insert(e, id) {
                        ended.insert(old, PileEnd::Woken);
                    }
                    state.recent.insert(e, step);
                }
                let (keys, members) = members.into_iter().unzip();
                slept.piles.insert(
                    id,
                    SleptPile {
                        members,
                        keys,
                        slept_at: step,
                        judge: Judge::Due,
                    },
                );
            }
            Err(e) => {
                warn!("pile sleep: {e}");
                stats.refused += 1;
                for m in &pending.members {
                    state.still.remove(m);
                }
            }
        }
    }
    state.recent.retain(|_, at| *at + BOUNCE_TICKS > step);

    // (b) Activations: the last record of a body in this tick's batches wins.
    let records = batches.read().flat_map(|b| {
        b.events().activations.iter().map(|a| match a {
            ActivationEvent::Activated(id) => (*id, true),
            ActivationEvent::Deactivated(id) => (*id, false),
        })
    });
    for (id, awake) in last_activation(records) {
        let Some(e) = w.bodies.entity_of(id).filter(|_| awake) else {
            continue;
        };
        state.still.remove(&e);
        if let Some(&pile) = slept.member_of.get(&e) {
            ended.entry(pile).or_insert(PileEnd::Woken);
        }
        if state.recent.contains_key(&e) {
            stats.bounced += 1;
            census.sleep_bounced += 1;
        }
    }

    // (c) Contacts: every Start, then every End.
    let fixed = |e: Entity| matches!(w.rigid.get(e), Ok(RigidBody::Static));
    let starts = starts.read().map(|s| (s.entity1, s.entity2));
    let ends = ends.read().map(|e| (e.side1, e.side2));
    let contacts = record_contacts(&mut state.pairs, starts, ends, fixed);
    stats.unpaired_ends += contacts.unpaired;
    let near_gone = contacts.near_gone;

    // (d) Slept piles with a member gone.
    for (&id, pile) in &slept.piles {
        if pile.members.iter().any(|&e| !w.member(e)) {
            ended.entry(id).or_insert(PileEnd::Gone);
        }
    }

    // (e) Rest clocks of the awake members; an awake member of a slept pile ends it.
    let still_steps = rest_steps(cfg.still_seconds, w.fixed.timestep());
    let rule = Rest {
        asleep_steps: u64::MAX,
        still_steps,
        still_m: cfg.still_m,
        creep_m: cfg.still_m,
    };
    w.jolt.active_body_poses_into(&mut poses);
    let mut awake: BTreeSet<Entity> = BTreeSet::new();
    for pose in poses.iter() {
        if let Some(e) = w.bodies.entity_of(pose.id)
            && (w.pieces.contains(e) || w.islands.contains(e))
            && let Ok(t) = w.transforms.get(e)
        {
            track_still_in(&mut state.still, e, step, t.translation, rule);
            awake.insert(e);
            if let Some(&pile) = slept.member_of.get(&e) {
                ended.entry(pile).or_insert(PileEnd::Woken);
            }
        }
    }
    state.still.retain(|e, _| awake.contains(e));
    for (id, cause) in ended {
        let Some(pile) = slept.end(id) else {
            continue;
        };
        match cause {
            PileEnd::Woken => stats.ended_woken += 1,
            PileEnd::Gone => stats.ended_gone += 1,
            PileEnd::Merged => stats.ended_merged += 1,
        }
        if let Some(rec) = record.as_deref_mut() {
            let first = pile.keys.iter().take(4).copied().collect();
            rec.ends.push((step, id, first, cause));
        }
    }
    census.slept_piles = slept.piles.len() as u32;

    // (f) Nothing to ask unless an awake member is at rest.
    let at_rest = |e: &Entity| {
        state
            .still
            .get(e)
            .is_some_and(|s| s.since + still_steps <= step)
    };
    if awake.iter().any(at_rest) {
        // (g) Piles with an awake member.
        let mut nodes: Vec<Entity> = w
            .debris
            .iter()
            .filter(|&e| w.bodies.body_of(e).is_some())
            .collect();
        nodes.sort_unstable();
        let mut partners: BTreeMap<Entity, Vec<Entity>> = BTreeMap::new();
        for (&(a, b), pair) in &state.pairs {
            if !pair.fixed {
                partners.entry(a).or_default().push(b);
                partners.entry(b).or_default().push(a);
            }
        }
        let busy = busy_islands(&w.stress);
        let mut asks: Vec<(Vec<PileKey>, Vec<Entity>, Vec<Entity>)> = Vec::new();
        for pile in components(&nodes, &state.pairs) {
            if !pile.iter().any(|e| awake.contains(e)) {
                continue;
            }
            census.piles += 1;
            if !pile.iter().filter(|e| awake.contains(*e)).all(at_rest) {
                census.piles_moving += 1;
                continue;
            }
            let foreign = |e: &Entity| {
                partners.get(e).is_some_and(|list| {
                    list.iter().any(|p| match w.rigid.get(*p) {
                        // A partner that lost its body this tick.
                        Err(_) => true,
                        Ok(_) => nodes.binary_search(p).is_err(),
                    })
                })
            };
            let held = pile.iter().any(|e| {
                slept.pending_members.contains(e)
                    || foreign(e)
                    || busy.contains(e)
                    || near_gone.contains(e)
                    || w.in_zone(*e)
            });
            if held {
                census.piles_held += 1;
                continue;
            }
            let mut keyed: Vec<(PileKey, Entity)> = pile.iter().map(|&e| (w.key(e), e)).collect();
            keyed.sort_unstable();
            let bodies: Vec<Entity> = keyed
                .iter()
                .filter(|(_, e)| awake.contains(e))
                .map(|(_, e)| *e)
                .collect();
            let (keys, members) = keyed.into_iter().unzip();
            asks.push((keys, bodies, members));
        }
        // (h) Requests, in the order of their first key.
        asks.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        for (keys, bodies, members) in asks {
            stats.requests += 1;
            stats.bodies += bodies.len() as u64;
            census.sleep_requests += 1;
            census.sleep_bodies += bodies.len() as u32;
            if let Some(rec) = record.as_deref_mut() {
                rec.requests.push((step, keys));
            }
            commands.queue(SleepBodies {
                bodies: bodies.clone(),
            });
            slept.push_pending(PendingPile {
                step,
                bodies,
                members,
            });
        }
    }

    // (i) Census, next to the tick's `advance_stress` entry.
    if let (Some(profile), Some(started)) = (profile.as_deref_mut(), started)
        && let Some(last) = profile.0.last_mut()
        && last.step == step
    {
        census.pile_us = started.elapsed().as_micros() as u32;
        let c = &mut last.census;
        c.piles += census.piles;
        c.piles_moving += census.piles_moving;
        c.piles_held += census.piles_held;
        c.sleep_requests += census.sleep_requests;
        c.sleep_bodies += census.sleep_bodies;
        c.sleep_bounced += census.sleep_bounced;
        c.slept_piles = census.slept_piles;
        c.pile_us += census.pile_us;
    }
}

/// Island bodies of any building with a hinge, a detach in flight out of them, or a refused split.
fn busy_islands(stress: &Query<&BuildingStress>) -> BTreeSet<Entity> {
    let mut busy = BTreeSet::new();
    for s in stress {
        busy.extend(s.hinges.keys().copied());
        busy.extend(s.split_retry.iter().copied());
        for op in &s.detaches {
            let islands = op.islands.iter().filter(|i| !i.done).map(|i| i.parent);
            let fragments = op.fragments.iter().filter(|f| !f.done).map(|f| f.parent);
            busy.extend(islands.chain(fragments).flatten());
        }
    }
    busy
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(i: u32) -> Entity {
        Entity::from_raw_u32(i).unwrap()
    }

    fn pairs(list: &[(u32, u32, bool)]) -> BTreeMap<(Entity, Entity), Pair> {
        list.iter()
            .map(|&(a, b, fixed)| {
                let (a, b) = (e(a), e(b));
                ((a.min(b), a.max(b)), Pair { open: 1, fixed })
            })
            .collect()
    }

    /// The last record of a body wins, across batches applied in order and interleaved ids.
    #[test]
    fn pile_sleep_activation_order_unit() {
        assert!(!last_activation([(1, true), (1, false)])[&1]);
        assert!(last_activation([(1, false), (1, true)])[&1]);
        let first = [(1, true), (2, false), (1, false)];
        let second = [(2, true), (3, false), (1, true), (3, true), (2, false)];
        let last = last_activation(first.into_iter().chain(second));
        assert_eq!(
            last.into_iter().collect::<Vec<_>>(),
            [(1, true), (2, false), (3, true)]
        );
    }

    /// Starts before Ends: a contact begun and ended in one tick leaves no pair and no unpaired
    /// End; an End without a Start is counted; two Starts and one End leave one open; a removed
    /// side marks its partner; a static owner makes the pair fixed.
    #[test]
    fn pile_sleep_contact_order_unit() {
        let (a, b, c) = (e(1), e(2), e(3));
        let mut pairs = BTreeMap::new();
        let live = CollisionSide::Live;
        let one = record_contacts(&mut pairs, [(a, b)], [(live(a), live(b))], |_| false);
        assert!(pairs.is_empty(), "begun and ended in one tick: {pairs:?}");
        assert_eq!(one.unpaired, 0);
        let lone = record_contacts(&mut pairs, [], [(live(a), live(c))], |_| false);
        assert_eq!(lone.unpaired, 1);
        record_contacts(&mut pairs, [(b, a), (a, b)], [(live(a), live(b))], |_| {
            false
        });
        let key = (a.min(b), a.max(b));
        assert_eq!(pairs.get(&key).map(|p| p.open), Some(1));
        let gone = record_contacts(
            &mut pairs,
            [(c, a)],
            [(CollisionSide::Removed(b), live(a))],
            |x| x == c,
        );
        assert!(gone.near_gone.contains(&a) && gone.unpaired == 0);
        assert!(!pairs.contains_key(&key));
        assert!(pairs[&(a.min(c), a.max(c))].fixed);
    }

    /// Every node is in exactly one component; static pairs and pairs with non-nodes join nothing;
    /// a node without pairs is its own component.
    #[test]
    fn components_cover_every_node() {
        let mut nodes: Vec<Entity> = [1, 2, 3, 4, 5, 6].map(e).to_vec();
        nodes.sort_unstable();
        let p = pairs(&[
            (1, 2, false),
            (2, 3, false),
            (4, 5, true),
            (5, 9, false),
            (6, 4, false),
        ]);
        let got = components(&nodes, &p);
        let sorted = |v: &[u32]| {
            let mut v: Vec<Entity> = v.iter().map(|&i| e(i)).collect();
            v.sort_unstable();
            v
        };
        let mut want = vec![sorted(&[1, 2, 3]), sorted(&[4, 6]), sorted(&[5])];
        want.sort_unstable_by_key(|c| c[0]);
        assert_eq!(got, want);
        assert_eq!(components(&[e(7)], &BTreeMap::new()), vec![vec![e(7)]]);
    }
}
