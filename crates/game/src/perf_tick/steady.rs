//! The `PERF steady*` lines of the steady scene (`perf_steady`), from the tick records.
//!
//! Buckets are the scene phases `settle`, `idle` and `walk`, each split by `quiet` (no
//! `Fragmented`, `Separated`, `Island`, `BondBroken` or `Refused` entry in the last `QUIET_TICKS`
//! ticks). Residuals are a lap minus the plugin spans inside it (`perf_spans`): the game systems and
//! command flushes between the plugin's sets. The two frame-level spans (`interpolation_restore`,
//! `interpolation_ease`) land in the first tick drained after them and are never in a residual.
//!
//! Each `steady_timeline` second has a `steady_loops` line: the mean per tick of every
//! `advance_stress` phase, of the `advance` lap and of pile sleep's time, and the loop sizes
//! (`LoopCounts`) as means per tick; a second with an island census adds a
//! `steady_islands_timeline` line, and each bucket's last census is its `steady_islands` line.

use super::stats::{quad, triple};
use super::{ADVANCE, LAPS, PREPARE, PerfTicks, STEP, SYNC_FROM, SYNC_TO, TickRecord};
use crate::destruction::stress::{LoopCounts, Phase, PieceCensus, PileSleepStats};
use crate::perf::percentiles;
use crate::perf_spans as spans;
use crate::perf_steady::SteadyPhase;
use crate::tick_split::{census_text, loops_text};
use bevy::prelude::*;
use std::collections::BTreeMap;

/// Ticks without a breaking log entry before a tick counts as quiet.
const QUIET_TICKS: u64 = 64;
/// Ticks after and before a rubble merge that the wake test sums activations over.
const WAKE_TICKS: u64 = 4;
/// Ticks after and before a rubble merge that the wake test averages awake pieces over.
const WAKE_AWAKE_TICKS: u64 = 64;
/// Steps per timeline line.
const SECOND: u64 = 64;
/// Phases with their own buckets.
const BUCKETS: [SteadyPhase; 3] = [SteadyPhase::Settle, SteadyPhase::Idle, SteadyPhase::Walk];

/// What the steady report needs besides the records.
pub(super) struct SteadyInputs {
    /// Step of the trigger (wave 0).
    pub hit: u64,
    /// `max_destruction_bodies`, the eviction mark (`floor(evict_above x cap)`) and the most
    /// pieces one fragment block admits.
    pub cap: u32,
    pub mark: u32,
    pub per_block: u32,
    /// The span layer is on (`SpanTimes` exists).
    pub spans_on: bool,
    /// The pile sleep totals at exit (model D).
    pub piles: Option<PileSleepStats>,
}

/// `p50/max`, or `n/a`.
fn pm(v: &[f32]) -> String {
    if v.is_empty() {
        return "n/a".into();
    }
    let s = percentiles(v);
    format!("{:.0}/{:.0}", s.p50, s.max)
}

fn span_ms(t: &TickRecord, slots: &[usize]) -> f32 {
    slots.iter().map(|&k| t.spans[k].0).sum()
}

/// The laps with plugin spans inside, as in `residuals`.
const RESIDUALS: [&str; 4] = ["prepare", "sync_to", "step_wall", "sync_from"];

/// The residuals of one tick (`RESIDUALS`): the lap minus the spans inside it.
fn residuals(t: &TickRecord) -> [f32; 4] {
    [
        t.laps[PREPARE] - span_ms(t, &[spans::PREPARE]),
        t.laps[SYNC_TO]
            - span_ms(
                t,
                &[
                    spans::SYNC_PROPERTIES,
                    spans::SYNC_TO,
                    spans::CHARACTERS_SYNC,
                    spans::CHARACTERS_UPDATE,
                    spans::SLEEP_BODIES,
                ],
            ),
        t.laps[STEP] - span_ms(t, &[spans::STEP]),
        t.laps[SYNC_FROM]
            - span_ms(
                t,
                &[
                    spans::SYNC_FROM,
                    spans::INTERPOLATION_RECONCILE,
                    spans::EVENTS,
                    spans::BREAKABLES,
                ],
            ),
    ]
}

/// The census field names, in the order of `census_values`.
const CENSUS: [&str; 29] = [
    "live",
    "visited",
    "rested",
    "rested_held",
    "live_zone",
    "known_unsupported",
    "slow",
    "no_body",
    "support_rays",
    "budget_rays",
    "budget_judged",
    "rest_merged",
    "evicted_merged",
    "evicted_removed",
    "slept_held",
    "piles",
    "piles_moving",
    "piles_held",
    "sleep_requests",
    "sleep_bodies",
    "sleep_bounced",
    "slept_piles",
    "pile_us",
    "piles_merged",
    "pile_merge_bodies",
    "piles_kept_large",
    "piles_kept_unsupported",
    "piles_kept_fit",
    "pile_merge_rays",
];

fn census_values(c: &PieceCensus) -> [u32; 29] {
    [
        c.live,
        c.visited,
        c.rested,
        c.rested_held,
        c.live_zone,
        c.known_unsupported,
        c.slow,
        c.no_body,
        c.support_rays,
        c.budget_rays,
        c.budget_judged,
        c.rest_merged,
        c.evicted_merged,
        c.evicted_removed,
        c.slept_held,
        c.piles,
        c.piles_moving,
        c.piles_held,
        c.sleep_requests,
        c.sleep_bodies,
        c.sleep_bounced,
        c.slept_piles,
        c.pile_us,
        c.piles_merged,
        c.pile_merge_bodies,
        c.piles_kept_large,
        c.piles_kept_unsupported,
        c.piles_kept_fit,
        c.pile_merge_rays,
    ]
}

fn slot_name(k: usize) -> &'static str {
    spans::SPANS
        .get(k)
        .map_or("other", |n| n.trim_start_matches("oxijolt_bevy_"))
}

/// Whether each tick is quiet, in record order.
fn quiet_flags(ticks: &[TickRecord]) -> Vec<bool> {
    let mut last: Option<u64> = None;
    ticks
        .iter()
        .map(|t| {
            if t.breaking {
                last = Some(t.step);
            }
            last.is_none_or(|l| t.step >= l + QUIET_TICKS)
        })
        .collect()
}

fn tick_line(bucket: &str, quiet: &str, ticks: &[&TickRecord]) -> String {
    let col = |f: &dyn Fn(&TickRecord) -> f32| ticks.iter().map(|t| f(t)).collect::<Vec<_>>();
    let laps: Vec<String> = LAPS
        .iter()
        .enumerate()
        .map(|(i, n)| format!("{n}={}", triple(&col(&|t| t.laps[i]))))
        .collect();
    let span_cols: Vec<String> = (0..spans::SLOTS)
        .map(|k| format!("span.{}={}", slot_name(k), triple(&col(&|t| t.spans[k].0))))
        .collect();
    let resid: Vec<String> = RESIDUALS
        .iter()
        .enumerate()
        .map(|(r, name)| {
            let v = col(&|t| residuals(t)[r]);
            let par = if !v.is_empty() && percentiles(&v).p50 < 0.0 {
                "(par)"
            } else {
                ""
            };
            format!("resid.{name}={}{par}", triple(&v))
        })
        .collect();
    format!(
        "PERF steady_tick bucket={bucket} quiet={quiet} n={} tick={} native={} {} {} {} (ms p50/p95/max; tick p50/p95/p99/max)",
        ticks.len(),
        quad(&col(&|t| t.total)),
        triple(&col(&|t| t.native)),
        laps.join(" "),
        span_cols.join(" "),
        resid.join(" "),
    )
}

fn advance_line(bucket: &str, quiet: &str, ticks: &[&TickRecord]) -> String {
    let stress: Vec<String> = Phase::ALL
        .iter()
        .map(|p| {
            let v: Vec<f32> = ticks.iter().map(|t| t.stress[*p as usize]).collect();
            format!("{p:?}={}", triple(&v))
        })
        .collect();
    format!(
        "PERF steady_advance bucket={bucket} quiet={quiet} n={} {} (ms p50/p95/max per tick, StressProfile)",
        ticks.len(),
        stress.join(" ")
    )
}

fn census_line(bucket: &str, quiet: &str, ticks: &[&TickRecord]) -> String {
    let col = |f: &dyn Fn(&TickRecord) -> f32| ticks.iter().map(|t| f(t)).collect::<Vec<_>>();
    let census: Vec<String> = CENSUS
        .iter()
        .enumerate()
        .map(|(i, name)| {
            format!(
                "{name}={}",
                pm(&col(&|t| census_values(&t.census)[i] as f32))
            )
        })
        .collect();
    let sampled: Vec<(u32, u32)> = ticks.iter().filter_map(|t| t.awake).collect();
    let bodies: Vec<f32> = sampled.iter().map(|a| a.0 as f32).collect();
    let pieces: Vec<f32> = sampled.iter().map(|a| a.1 as f32).collect();
    format!(
        "PERF steady_census bucket={bucket} quiet={quiet} n={} {} live_pieces={} live_islands={} awake_samples={} awake_bodies={} awake_pieces={} optimizations={} incomplete={} contact_starts={} contact_ends={} activated={} deactivated={} merges={} merged_pieces={} (p50/max per tick; awake every {} sampled ticks)",
        ticks.len(),
        census.join(" "),
        pm(&col(&|t| t.live_pieces as f32)),
        pm(&col(&|t| t.live_islands as f32)),
        sampled.len(),
        pm(&bodies),
        pm(&pieces),
        pm(&col(&|t| t.optimizations as f32)),
        pm(&col(&|t| t.incomplete as f32)),
        pm(&col(&|t| t.starts as f32)),
        pm(&col(&|t| t.ends as f32)),
        pm(&col(&|t| t.activated as f32)),
        pm(&col(&|t| t.deactivated as f32)),
        pm(&col(&|t| t.rubble_merges as f32)),
        pm(&col(&|t| t.rubble_pieces as f32)),
        super::AWAKE_EVERY,
    )
}

/// The oxijolt#14 test: activations right after a rubble merge against right before it, and the
/// awake pieces sampled after it against before it.
fn wake_line(bucket: &str, ticks: &[&TickRecord], by_step: &BTreeMap<u64, &TickRecord>) -> String {
    let (mut merges, mut after, mut before) = (0u32, 0u64, 0u64);
    let (mut awake_after, mut awake_before) = (Vec::new(), Vec::new());
    for t in ticks.iter().filter(|t| t.rubble_merges > 0) {
        merges += 1;
        let s = t.step;
        let sum = |lo: u64, hi: u64| -> u64 {
            by_step
                .range(lo..=hi)
                .map(|(_, r)| u64::from(r.activated))
                .sum()
        };
        after += sum(s + 1, s + WAKE_TICKS);
        before += sum(s.saturating_sub(WAKE_TICKS), s.saturating_sub(1));
        let awake = |lo: u64, hi: u64, out: &mut Vec<f32>| {
            out.extend(
                by_step
                    .range(lo..=hi)
                    .filter_map(|(_, r)| r.awake.map(|a| a.1 as f32)),
            )
        };
        awake(s + 1, s + WAKE_AWAKE_TICKS, &mut awake_after);
        awake(
            s.saturating_sub(WAKE_AWAKE_TICKS),
            s.saturating_sub(1),
            &mut awake_before,
        );
    }
    let mean = |v: &[f32]| {
        if v.is_empty() {
            f32::NAN
        } else {
            v.iter().sum::<f32>() / v.len() as f32
        }
    };
    format!(
        "PERF steady_wake bucket={bucket} merge_ticks={merges} activated_after{WAKE_TICKS}={after} activated_before{WAKE_TICKS}={before} awake_pieces_after{WAKE_AWAKE_TICKS}={:.0} awake_pieces_before{WAKE_AWAKE_TICKS}={:.0} (sums over merge ticks; awake means over samples {}/{})",
        mean(&awake_after),
        mean(&awake_before),
        awake_after.len(),
        awake_before.len(),
    )
}

/// Writes the `PERF steady*` lines; returns the failures (the run fails on any).
pub(super) fn report_steady(rec: &PerfTicks, i: &SteadyInputs) -> Vec<String> {
    let ticks: Vec<TickRecord> = rec
        .ticks
        .iter()
        .filter(|t| t.step > i.hit)
        .copied()
        .collect();
    let quiet = quiet_flags(&ticks);
    let by_step: BTreeMap<u64, &TickRecord> = ticks.iter().map(|t| (t.step, t)).collect();
    let mut failures = Vec::new();
    let in_phase = |p: SteadyPhase, q: Option<bool>| -> Vec<&TickRecord> {
        ticks
            .iter()
            .zip(&quiet)
            .filter(|(t, qt)| t.phase == Some(p) && q.is_none_or(|q| q == **qt))
            .map(|(t, _)| t)
            .collect()
    };
    for p in BUCKETS {
        let b = p.name();
        for (q, name) in [(true, "yes"), (false, "no")] {
            let set = in_phase(p, Some(q));
            info!("{}", tick_line(b, name, &set));
            info!("{}", advance_line(b, name, &set));
            info!("{}", census_line(b, name, &set));
        }
        info!("{}", wake_line(b, &in_phase(p, None), &by_step));
        if let Some(c) = in_phase(p, None)
            .iter()
            .rev()
            .find_map(|t| t.islands_census)
        {
            info!("PERF steady_islands bucket={b} {}", census_text(&c));
        }
        if p != SteadyPhase::Settle && in_phase(p, None).is_empty() {
            failures.push(format!("steady phase {b} has no sampled tick"));
        }
    }
    let peak = ticks.iter().map(|t| t.live_pieces).max().unwrap_or(0);
    let quiet_live: Vec<f32> = [SteadyPhase::Idle, SteadyPhase::Walk]
        .into_iter()
        .flat_map(|p| in_phase(p, Some(true)))
        .map(|t| t.live_pieces as f32)
        .collect();
    let saw_step = ticks.iter().any(|t| t.spans[spans::STEP].1 > 0);
    info!(
        "PERF steady peak_live={peak} quiet_live_p50={} mark={} cap={} per_block={} spans={} (live pieces; reached = no room left for one more fragment block)",
        if quiet_live.is_empty() {
            "n/a".into()
        } else {
            format!("{:.0}", percentiles(&quiet_live).p50)
        },
        i.mark,
        i.cap,
        i.per_block,
        if i.spans_on { "on" } else { "off" },
    );
    if let Some(piles) = i.piles {
        info!("PERF steady_piles {piles:?} (totals at exit)");
    }
    if u64::from(peak) + u64::from(i.per_block) <= u64::from(i.cap) {
        failures.push("steady scene never reached the cap".into());
    }
    if i.spans_on && !saw_step {
        failures.push("span layer saw no plugin span".into());
    }
    let mut at = i.hit + 1;
    while ticks.last().is_some_and(|l| l.step >= at) {
        let span = at..at + SECOND;
        let sec: Vec<(&TickRecord, bool)> = ticks
            .iter()
            .zip(quiet.iter().copied())
            .filter(|(t, _)| span.contains(&t.step))
            .collect();
        let col =
            |f: &dyn Fn(&TickRecord) -> f32| sec.iter().map(|(t, _)| f(t)).collect::<Vec<_>>();
        let p50 = |v: Vec<f32>| {
            if v.is_empty() {
                f32::NAN
            } else {
                percentiles(&v).p50
            }
        };
        let last = sec.last().map(|(t, _)| *t);
        info!(
            "PERF steady_timeline second={} phase={} quiet={}/{} live={} awake_pieces={} mark={} tick_p50={:.2} span_step_p50={:.2} span_prepare_p50={:.2} optimizations={} merges={} activated={} pieces_p50={:.2} budget_p50={:.2}",
            (at - i.hit - 1) / SECOND,
            last.and_then(|t| t.phase).map_or("-", SteadyPhase::name),
            sec.iter().filter(|(_, q)| *q).count(),
            sec.len(),
            last.map_or(0, |t| t.live_pieces),
            sec.iter()
                .rev()
                .find_map(|(t, _)| t.awake)
                .map_or("-".into(), |a| a.1.to_string()),
            i.mark,
            p50(col(&|t| t.total)),
            p50(col(&|t| t.spans[spans::STEP].0)),
            p50(col(&|t| t.spans[spans::PREPARE].0)),
            sec.iter().map(|(t, _)| t.optimizations).sum::<u32>(),
            sec.iter().map(|(t, _)| t.rubble_merges).sum::<u32>(),
            sec.iter().map(|(t, _)| t.activated).sum::<u32>(),
            p50(col(&|t| t.stress[Phase::Pieces as usize])),
            p50(col(&|t| t.stress[Phase::Budget as usize])),
        );
        let mean = |v: Vec<f32>| {
            if v.is_empty() {
                f32::NAN
            } else {
                v.iter().sum::<f32>() / v.len() as f32
            }
        };
        let phases: Vec<String> = Phase::ALL
            .iter()
            .map(|&ph| format!("{}={:.3}", ph.name(), mean(col(&|t| t.stress[ph as usize]))))
            .collect();
        let mut loops = LoopCounts::default();
        for (t, _) in &sec {
            loops.add(&t.loops);
        }
        info!(
            "PERF steady_loops second={} tick_mean={:.2} advance_p50={:.2} advance_mean={:.3} pile_mean={:.3} | {} | {} (phases: ms mean per tick)",
            (at - i.hit - 1) / SECOND,
            mean(col(&|t| t.total)),
            p50(col(&|t| t.laps[ADVANCE])),
            mean(col(&|t| t.laps[ADVANCE])),
            mean(col(&|t| t.census.pile_us as f32 / 1e3)),
            phases.join(" "),
            loops_text(&loops, sec.len().max(1) as f64),
        );
        if let Some(c) = sec.iter().rev().find_map(|(t, _)| t.islands_census) {
            info!(
                "PERF steady_islands_timeline second={} {}",
                (at - i.hit - 1) / SECOND,
                census_text(&c)
            );
        }
        at += SECOND;
    }
    failures
}
