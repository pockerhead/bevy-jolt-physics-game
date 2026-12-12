//! A check of the quiet skip (`quiet`) against the full work, for gates: while `QuietAudit`
//! exists nothing is skipped (`quiet::Skips` without `apply`), and every building the skip would
//! skip this tick runs its full tick and is compared with what the skip gives the tick:
//! - its state (`BuildingDamage`, the piece records, the bond health and the plain fields of its
//!   `BuildingStress`; `support_due` not for a retired building) is the same after each segment
//!   the skip leaves out as before it: the lifetime, and, while it would skip the rest of the tick
//!   (`Skips::rest`), its sets and its per-building loop; no `StressStats` counter and no log
//!   entry comes from those segments, its sets are empty and it does not block the slept-pile
//!   merge;
//! - while it would skip the rest of the tick, nothing touched it between its lifetime and its
//!   sets (the same state, its piece records aside: the budget's support answers);
//! - its lifetime's visit list, piece census, slow pieces (none) and island candidates equal the
//!   skip's (`Skips::lifetime`, `Quiet::candidates`), its live counts and island homes equal its
//!   `Quiet` while it would skip the rest of the tick.
//!
//! The game never inserts it.

use super::budget::SlowIsland;
use super::profile::PieceCensus;
use super::quiet::{IslandKey, Skips};
use super::whole;
use super::{BuildingStress, StressStats};
use crate::destruction::damage::BuildingDamage;
use crate::destruction::lifetime::Live;
use bevy::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::sync::{Arc, Mutex};

/// The audit's counters, shared with the gate that inserted it.
#[derive(Resource, Clone, Debug, Default)]
pub struct QuietAudit(pub Arc<Mutex<QuietReport>>);

#[derive(Clone, Debug, Default)]
pub struct QuietReport {
    /// Building ticks the skip would have skipped, compared with the full work.
    pub audited: u64,
    /// Those that differed, and the first differences.
    pub mismatches: u64,
    pub first: Vec<String>,
    /// Audited building ticks past the pieces' eviction mark (the visit lists are read).
    pub audited_past_piece_mark: u64,
    /// Audited buildings whose bodies the budget evicted, or the slept-pile merge took, that tick.
    pub audited_evicted: u64,
    pub audited_pile_touched: u64,
}

/// The parts of a building's tick the skip leaves out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Segment {
    /// The detach outcomes, the lifetimes, the island candidates and the hinge strike.
    Lifetime,
    /// The whole-body sets.
    Sets,
    /// The per-building loop (impacts, gravity, separation, islands, mask).
    Building,
}

/// A segment's start.
struct Open {
    print: u64,
    stats: String,
    log: usize,
    support_due: u64,
}

/// What a building's lifetime gave the tick, for the comparison with the skip: the visit lists
/// it pushed, the slow pieces it pushed, the island candidates it pushed, the piece census before
/// and after it, and whether it blocked the slept-pile merge.
pub(super) struct Gave<'a> {
    pub visited: &'a [(u64, Entity, Vec<Entity>)],
    pub slow_pieces: usize,
    pub islands: &'a [(IslandKey, SlowIsland)],
    pub census: (PieceCensus, PieceCensus),
    pub blocked: bool,
}

/// One tick of the audit.
pub(super) struct QuietCheck {
    audit: QuietAudit,
    open: BTreeMap<Entity, Open>,
    /// Each building's state without its piece records at the end of its lifetime.
    after_lifetime: BTreeMap<Entity, u64>,
    errors: BTreeMap<Entity, Vec<String>>,
    evicted: u64,
    pile: u64,
}

impl QuietCheck {
    pub fn new(audit: &QuietAudit) -> Self {
        Self {
            audit: audit.clone(),
            open: BTreeMap::new(),
            after_lifetime: BTreeMap::new(),
            errors: BTreeMap::new(),
            evicted: 0,
            pile: 0,
        }
    }

    fn checks(segment: Segment, skips: &Skips, root: Entity) -> bool {
        match segment {
            Segment::Lifetime => skips.l1.contains(&root),
            Segment::Sets | Segment::Building => skips.rest.contains(&root),
        }
    }

    fn fail(&mut self, root: Entity, what: String) {
        self.errors.entry(root).or_default().push(what);
    }

    /// The start of `segment` for `root` (`log`: the log's length).
    pub fn open(
        &mut self,
        (segment, skips): (Segment, &Skips),
        root: Entity,
        (damage, stress): (&BuildingDamage, &BuildingStress),
        stats: &StressStats,
        log: usize,
    ) {
        if !Self::checks(segment, skips, root) {
            return;
        }
        if segment == Segment::Sets
            && self.after_lifetime.get(&root) != Some(&fingerprint(damage, stress, false))
        {
            self.fail(root, "touched after its lifetime".into());
        }
        let open = Open {
            print: fingerprint(damage, stress, true),
            stats: format!("{stats:?}"),
            log,
            support_due: stress.support_due,
        };
        self.open.insert(root, open);
    }

    /// The end of `segment` for `root`: its state as at its start, no counter, no entry.
    pub fn close(
        &mut self,
        (segment, skips): (Segment, &Skips),
        root: Entity,
        (damage, stress): (&BuildingDamage, &BuildingStress),
        stats: &StressStats,
        log: usize,
    ) {
        if !Self::checks(segment, skips, root) {
            return;
        }
        let Some(open) = self.open.get(&root) else {
            return;
        };
        let (print_before, stats_before, log_before) = (open.print, open.stats.clone(), open.log);
        if fingerprint(damage, stress, true) != print_before {
            self.fail(root, format!("{segment:?}: the state changed"));
        }
        let stats_after = format!("{stats:?}");
        if stats_after != stats_before {
            self.fail(
                root,
                format!("{segment:?}: counters {stats_before} -> {stats_after}"),
            );
        }
        if log != log_before {
            self.fail(
                root,
                format!("{segment:?}: {} log entries", log - log_before),
            );
        }
        if segment == Segment::Lifetime {
            let print = fingerprint(damage, stress, false);
            self.after_lifetime.insert(root, print);
        }
    }

    /// The lifetime of `root` (after `close`) against the skip's (`Skips::lifetime`, the cached
    /// candidates).
    pub fn lifetime(
        &mut self,
        (id, root): (u64, Entity),
        (step, skips): (u64, &Skips),
        stress: &BuildingStress,
        gave: Gave,
    ) {
        if !skips.l1.contains(&root) {
            return;
        }
        let Some(q) = stress.quiet.as_ref() else {
            self.fail(root, "no quiet state".into());
            return;
        };
        let due = self.open.get(&root).map_or(0, |o| o.support_due);
        let want: Vec<(u64, Entity, Vec<Entity>)> = if step < due {
            vec![(id, root, Vec::new())]
        } else {
            Vec::new()
        };
        if gave.visited != want.as_slice() {
            self.fail(root, format!("visited {:?}, skip {want:?}", gave.visited));
        }
        let mut census = gave.census.0;
        census.live += stress.piece_rest.live.len() as u32;
        if census != gave.census.1 {
            self.fail(root, format!("census {:?}, skip {census:?}", gave.census.1));
        }
        if gave.slow_pieces > 0 {
            self.fail(root, format!("{} slow pieces", gave.slow_pieces));
        }
        if gave.islands != q.candidates.as_slice() {
            self.fail(
                root,
                format!(
                    "island candidates {:?}, cached {:?}",
                    gave.islands, q.candidates
                ),
            );
        }
        if gave.blocked {
            self.fail(root, "blocks the slept-pile merge".into());
        }
    }

    /// Counts the roots of `skips.rest` whose bodies the slept-pile merge (`pile`) or the budget
    /// took (before `Skips::touched` takes them out).
    pub fn touched(&mut self, skips: &Skips, roots: &BTreeSet<Entity>, pile: bool) {
        let n = roots.iter().filter(|r| skips.rest.contains(r)).count() as u64;
        if pile {
            self.pile += n;
        } else {
            self.evicted += n;
        }
    }

    /// The live counts of `root` against its `Quiet`.
    pub fn live(
        &mut self,
        skips: &Skips,
        root: Entity,
        damage: &BuildingDamage,
        stress: &BuildingStress,
    ) {
        if !skips.rest.contains(&root) {
            return;
        }
        let live = (
            Live::of(damage).islands + stress.islands_in_flight(),
            stress.live_pieces(),
        );
        let cached = stress
            .quiet
            .as_ref()
            .map(|q| (q.live_islands, q.live_pieces));
        if cached != Some(live) {
            self.fail(root, format!("live {live:?}, cached {cached:?}"));
        }
    }

    /// The whole-body sets of `root` (`n` sets): none.
    pub fn sets(&mut self, skips: &Skips, root: Entity, n: usize) {
        if skips.rest.contains(&root) && n > 0 {
            self.fail(root, format!("{n} whole-body sets"));
        }
    }

    /// The island homes of `root` at the motion record against its `Quiet`.
    pub fn motion(
        &mut self,
        skips: &Skips,
        root: Entity,
        damage: &BuildingDamage,
        stress: &BuildingStress,
    ) {
        if !skips.rest.contains(&root) {
            return;
        }
        let homes: Vec<(Entity, Vec<u32>)> = whole::island_homes(damage).into_iter().collect();
        if stress.quiet.as_ref().map(|q| &q.islands) != Some(&homes) {
            self.fail(root, format!("island homes {homes:?}"));
        }
    }

    /// Adds the tick to the report (`past_piece_mark`: the budget read the visit lists).
    pub fn finish(self, step: u64, past_piece_mark: bool, skips: &Skips) {
        let mut report = self.audit.0.lock().expect("the quiet audit");
        let audited = skips.l1.len() as u64;
        report.audited += audited;
        report.audited_past_piece_mark += if past_piece_mark { audited } else { 0 };
        report.audited_evicted += self.evicted;
        report.audited_pile_touched += self.pile;
        for (root, errors) in self.errors {
            report.mismatches += 1;
            if report.first.len() < 8 {
                let mut text = format!("step {step} root {root}:");
                for e in errors {
                    _ = write!(text, " {e};");
                }
                report.first.push(text);
            }
        }
    }
}

/// FNV-1a 64 of a building's state (module docs), with or without its piece records.
fn fingerprint(damage: &BuildingDamage, stress: &BuildingStress, records: bool) -> u64 {
    let retired = stress.quiet.as_ref().is_some_and(|q| q.retired);
    let s = stress;
    let text = format!(
        "{damage:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{}|{:?}|{:?}|{}|{:?}|{:?}|{}|{:?}|{}|{}|{}|{:?}",
        records.then_some(&s.piece_rest),
        s.health,
        s.leaving,
        s.fragments,
        s.fragmented,
        s.islands_mass,
        s.split_retry,
        s.pending_fragments.len(),
        s.deferred,
        s.island_slow,
        s.hinges.len(),
        s.resting,
        s.rest_sources,
        s.hit_ordinal,
        (!retired).then_some(s.support_due),
        s.whole.len(),
        s.detaches.len(),
        s.gravity.busy(),
        s.mask,
    );
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}
