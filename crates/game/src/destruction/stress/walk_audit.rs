//! A check of the piece walk (`fragments::apply_piece_lifetime`) against visiting every committed
//! piece, for gates: while `PieceWalkAudit` exists, each building's tick also runs the full walk
//! on a copy of its records taken before the walk (the live pieces derived from its fragment
//! blocks, the records swept to them, every live piece visited in `Entity` order, the resting ones
//! of slept piles held (`piles::hold_slept`) and the others judged) and compares the live pieces,
//! the killed, merged and slow pieces (the walk's own and its settled candidates,
//! `fragments::dormant_slow`) and every record. Past the debris budget's
//! mark it also compares the candidates `advance::advance_stress` gives the budget with the full
//! walks' slow pieces over every building (`check_budget`). The game never inserts it.

use super::BuildingStress;
use super::fragments::{
    Evictable, FragmentBody, FragmentPiece, PieceMerge, PieceRest, PieceRules, dormant_slow, judge,
    keep_live, walk,
};
use super::piles::{SleptPiles, hold_slept};
use super::profile::PieceCensus;
use crate::destruction::damage::Advance;
use crate::destruction::lifetime::RubbleSupport;
use bevy::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::sync::{Arc, Mutex};

/// The audit's counters, shared with the gate that inserted it.
#[derive(Resource, Clone, Debug, Default)]
pub struct PieceWalkAudit(pub Arc<Mutex<WalkAudit>>);

#[derive(Clone, Debug, Default)]
pub struct WalkAudit {
    /// Building ticks compared.
    pub ticks: u64,
    /// Building ticks whose outcome or records differed, and the first differences.
    pub mismatches: u64,
    pub first: Vec<String>,
    /// Committed pieces the walk did not visit, summed over the ticks, and those of them a live
    /// zone held from the eviction candidates.
    pub skipped: u64,
    pub dormant_held: u64,
    /// Full-walk visits of a sleeping piece inside a live zone, and of a piece without a body
    /// after its commit tick.
    pub asleep_in_zone: u64,
    pub bodiless: u64,
    /// Ticks past the budget's mark whose candidates were compared (`check_budget`), and the
    /// settled candidates among them: those the full walks offered and the walks did not.
    pub budget_ticks: u64,
    pub budget_settled: u64,
    /// This tick so far: the full walks' slow pieces, and how many the walks offered themselves.
    want: BTreeSet<Candidate>,
    own: u64,
}

/// A piece eviction candidate as the budget sorts it: (body step, building, block, piece), and the
/// piece.
type Candidate = ((u64, u64, u32, u32), Entity);

/// The walk's outcome at one building tick, before its kills and merges apply.
pub(super) struct Outcome<'a> {
    pub records: &'a PieceRest,
    pub killed: &'a [(Entity, FragmentBody)],
    pub merged: &'a [PieceMerge],
    pub slow: &'a [Evictable],
    pub visited: Option<&'a [Entity]>,
}

/// The live pieces derived from the building's fragment blocks (ascending, once each).
pub(super) fn live_of(stress: &BuildingStress) -> Vec<Entity> {
    let mut live: Vec<Entity> = stress
        .fragmented
        .iter()
        .filter_map(|block| stress.fragments.get(block))
        .flatten()
        .copied()
        .collect();
    live.sort_unstable();
    live.dedup();
    live
}

/// Runs the full walk on `full` (the records before the walk) and compares it with `new`.
#[expect(
    clippy::too_many_arguments,
    reason = "the full walk reads what the walk reads, and the walk's outcome"
)]
pub(super) fn check(
    audit: &PieceWalkAudit,
    ctx: &Advance,
    pieces: &Query<(&FragmentBody, &FragmentPiece)>,
    support: &RubbleSupport,
    (rules, hold, slept): (PieceRules, bool, Option<&SleptPiles>),
    building: u64,
    (mut full, live): (PieceRest, Vec<Entity>),
    new: Outcome,
) {
    let step = ctx.step.get();
    let mut census = PieceCensus::default();
    keep_live(&mut full.asleep, &live);
    keep_live(&mut full.still, &live);
    keep_live(&mut full.born, &live);
    keep_live(&mut full.slow, &live);
    keep_live(&mut full.unsupported, &live);
    let walked = walk(ctx, &mut full, pieces, &live, (rules, hold), &mut census);
    let mut full_slow = walked.slow;
    let resting = hold_slept(
        walked.resting,
        &mut full_slow,
        &full.born,
        slept,
        &mut census,
    );
    let full_merged = judge(
        ctx,
        &mut full,
        (support, pieces, None),
        resting,
        &mut full_slow,
        &mut census,
    );
    let mut slow: Vec<(Entity, u64)> = new.slow.iter().map(|s| (s.entity, s.born)).collect();
    let (mut skipped, mut held) = (0, 0);
    if let Some(visited) = new.visited {
        let visited_set: BTreeSet<Entity> = visited.iter().copied().collect();
        for &e in new.records.live.iter().filter(|e| !visited_set.contains(e)) {
            skipped += 1;
            let at = (ctx.transforms.get(e), pieces.get(e));
            if let (Ok(pose), Ok((body, _))) = at {
                held += u64::from(ctx.live_zones.hold(&[(body.half_extents, *pose)]));
            }
        }
        let dormant = dormant_slow(ctx, new.records, pieces, visited);
        slow.extend(dormant.iter().map(|s| (s.entity, s.born)));
    }
    slow.sort_unstable();
    let mut want: Vec<(Entity, u64)> = full_slow.iter().map(|s| (s.entity, s.born)).collect();
    want.sort_unstable();
    let entities = |m: &[PieceMerge]| m.iter().map(|m| m.entity).collect::<Vec<_>>();
    let killed = |k: &[(Entity, FragmentBody)]| k.iter().map(|k| k.0).collect::<Vec<_>>();
    let mut diffs = Vec::new();
    let new_live: Vec<Entity> = new.records.live.iter().copied().collect();
    differ(&mut diffs, "live", &live, &new_live);
    differ(
        &mut diffs,
        "killed",
        &killed(&walked.killed),
        &killed(new.killed),
    );
    differ(
        &mut diffs,
        "merged",
        &entities(&full_merged),
        &entities(new.merged),
    );
    differ(&mut diffs, "slow", &want, &slow);
    differ_map(&mut diffs, "asleep", &full.asleep, &new.records.asleep);
    differ_map(&mut diffs, "still", &full.still, &new.records.still);
    differ_map(&mut diffs, "born", &full.born, &new.records.born);
    differ_map(&mut diffs, "slow record", &full.slow, &new.records.slow);
    differ_map(
        &mut diffs,
        "unsupported",
        &full.unsupported,
        &new.records.unsupported,
    );
    let mut a = audit.0.lock().expect("the walk audit");
    a.ticks += 1;
    a.skipped += skipped;
    a.dormant_held += held;
    a.asleep_in_zone += u64::from(walked.asleep_in_zone);
    a.bodiless += u64::from(walked.bodiless);
    let keys = full_slow.iter().map(|s| {
        let key = (s.born, building, s.body.block, s.body.piece);
        (key, s.entity)
    });
    a.want.extend(keys);
    a.own += new.slow.len() as u64;
    if !diffs.is_empty() {
        a.mismatches += 1;
        if a.first.len() < 8 {
            a.first.push(format!(
                "step {step} building {building} (hold {hold}): {}",
                diffs.join("; ")
            ));
        }
    }
}

/// Compares the candidates `fed` to the debris budget at `step` with the full walks' slow pieces
/// of the tick when `past_mark` (below it the budget reads none), then forgets the tick's pieces.
pub(super) fn check_budget(
    audit: &PieceWalkAudit,
    step: u64,
    past_mark: bool,
    fed: impl Iterator<Item = Candidate>,
) {
    let mut a = audit.0.lock().expect("the walk audit");
    let want: Vec<Candidate> = std::mem::take(&mut a.want).into_iter().collect();
    let own = std::mem::take(&mut a.own);
    if !past_mark {
        return;
    }
    let mut got: Vec<Candidate> = fed.collect();
    got.sort_unstable();
    a.budget_ticks += 1;
    a.budget_settled += (want.len() as u64).saturating_sub(own);
    let mut diffs = Vec::new();
    differ(&mut diffs, "budget candidates", &want, &got);
    if !diffs.is_empty() {
        a.mismatches += 1;
        if a.first.len() < 8 {
            a.first
                .push(format!("step {step} budget: {}", diffs.join("; ")));
        }
    }
}

/// Notes `name` when the full walk's `want` and the walk's `got` differ: the first entries of each
/// that the other lacks.
fn differ<T: Ord + Debug + Copy>(diffs: &mut Vec<String>, name: &str, want: &[T], got: &[T]) {
    if want == got {
        return;
    }
    let (w, g): (BTreeSet<T>, BTreeSet<T>) = (
        want.iter().copied().collect(),
        got.iter().copied().collect(),
    );
    let only = |a: &BTreeSet<T>, b: &BTreeSet<T>| a.difference(b).take(4).copied().collect();
    let (full_only, walk_only): (Vec<T>, Vec<T>) = (only(&w, &g), only(&g, &w));
    diffs.push(format!(
        "{name} (full {} vs walk {}): only full {full_only:?}, only walk {walk_only:?}",
        want.len(),
        got.len()
    ));
}

/// Notes `name` when two record maps differ: the first keys whose entries differ, with both.
fn differ_map<V: PartialEq + Debug>(
    diffs: &mut Vec<String>,
    name: &str,
    want: &BTreeMap<Entity, V>,
    got: &BTreeMap<Entity, V>,
) {
    if want == got {
        return;
    }
    let keys: BTreeSet<&Entity> = want.keys().chain(got.keys()).collect();
    let first: Vec<String> = keys
        .into_iter()
        .filter(|e| want.get(e) != got.get(e))
        .take(4)
        .map(|e| format!("{e}: full {:?} walk {:?}", want.get(e), got.get(e)))
        .collect();
    diffs.push(format!("{name}: {}", first.join(", ")));
}
