//! The records of pile sleep (`piles`): the requests in flight, the slept piles, the counters and
//! the gates' record.

use super::piles::PileKey;
use bevy::prelude::*;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// A request in flight: the step it was queued at, the bodies it names and every live member of
/// its pile (awake and asleep).
#[derive(Clone, Debug)]
pub struct PendingPile {
    pub step: u64,
    pub bodies: Vec<Entity>,
    pub members: Vec<Entity>,
}

/// A pile put to sleep: its members and their keys in key order, the step of the answer, and
/// whether the whole-pile merge (`pile_merge`) still judges it.
#[derive(Clone, Debug)]
pub struct SleptPile {
    pub members: Vec<Entity>,
    pub keys: Vec<PileKey>,
    pub slept_at: u64,
    pub judge: Judge,
}

/// Whether the whole-pile merge judges a slept pile (once it slept `lifetime.rest_seconds`), or
/// keeps it a sleeping dynamic pile while its record lives (a large island, a member unsupported,
/// a missing pose, or a rubble that would not fit).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Judge {
    Due,
    Kept,
}

/// The requests in flight and the slept piles (read by the rest merge).
#[derive(Resource, Debug, Default)]
pub struct SleptPiles {
    pub pending: VecDeque<PendingPile>,
    pub(super) pending_members: BTreeSet<Entity>,
    pub piles: BTreeMap<u64, SleptPile>,
    pub member_of: BTreeMap<Entity, u64>,
    pub next_id: u64,
}

impl SleptPiles {
    /// Whether `e` belongs to a slept pile or to a request in flight: it must not merge by its
    /// rest.
    pub fn holds(&self, e: Entity) -> bool {
        self.member_of.contains_key(&e) || self.pending_members.contains(&e)
    }

    /// Records a request queued now.
    pub fn push_pending(&mut self, pile: PendingPile) {
        self.pending_members.extend(pile.members.iter().copied());
        self.pending.push_back(pile);
    }

    /// Takes the request answered by `bodies`: the oldest, or the first equal one.
    pub(super) fn take_pending(&mut self, bodies: &[Entity]) -> Option<PendingPile> {
        let at = match self.pending.front() {
            Some(p) if p.bodies == bodies => 0,
            _ => {
                warn!("pile sleep: an outcome does not answer the oldest request");
                self.pending.iter().position(|p| p.bodies == bodies)?
            }
        };
        let pile = self.pending.remove(at)?;
        for e in &pile.members {
            self.pending_members.remove(e);
        }
        Some(pile)
    }

    pub(super) fn end(&mut self, id: u64) -> Option<SleptPile> {
        let pile = self.piles.remove(&id)?;
        for e in &pile.members {
            self.member_of.remove(e);
        }
        Some(pile)
    }
}

/// Counters of `pile_sleep` (no rule reads them).
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PileSleepStats {
    pub requests: u64,
    pub bodies: u64,
    pub refused: u64,
    pub despawned: u64,
    pub bounced: u64,
    pub ended_woken: u64,
    pub ended_gone: u64,
    pub ended_merged: u64,
    /// Bodies merged by the whole-pile merge, and the piles it kept dynamic: with a large island,
    /// with a member unsupported (or a missing pose), with a rubble that would not fit.
    pub merged_bodies: u64,
    pub kept_large: u64,
    pub kept_unsupported: u64,
    pub kept_fit: u64,
    /// `CollisionEnd`s without an open pair (none expected).
    pub unpaired_ends: u64,
}

/// Why a slept pile ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PileEnd {
    Woken,
    Gone,
    /// Into rubble whole (`pile_merge`).
    Merged,
}

/// What `pile_sleep` and the whole-pile merge did, for gates (inserted only by them): requests
/// `(step, keys)`, outcomes `(step, bodies, ok, despawned)`, slept-pile ends `(step, id, first
/// keys, cause)`, whole merges `(step, id, keys)`.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct PileSleepRecord {
    pub requests: Vec<(u64, Vec<PileKey>)>,
    pub outcomes: Vec<(u64, usize, bool, usize)>,
    pub ends: Vec<(u64, u64, Vec<PileKey>, PileEnd)>,
    pub merges: Vec<(u64, u64, Vec<PileKey>)>,
}
