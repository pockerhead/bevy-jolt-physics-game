//! The collapse hit of the windowed perf run (`destruction.perf.collapse`) and its `PERF collapse`
//! report; the sampling itself lives in `perf`.
//!
//! The hit is centred on the building's axis at the mid height of level `level`'s columns (the
//! severing hit of the island gates at level 15 drops the upper part onto the lower floors). The
//! report adds the impacts the collapse caused, the levels below `level` that lost a static block,
//! the impact counters, and the update wall times from the hit on with the updates that merged
//! rubble (and the next one, where the rubble rebuild lands).

use crate::city::{BuildingIndex, City};
use crate::destruction::config::PerfSceneKind;
use crate::destruction::{
    BlockHome, BuildingDamage, CompoundProgress, DamageHit, DestructibleStructure,
    DestructionConfig, DestructionLog, ImpactStats, LogEntry,
};
use crate::perf::{PerfState, Stats, percentiles};
use bevy::prelude::*;
use std::time::Duration;
use structure::BlockKind;

/// What the collapse hit reads.
pub(crate) type CollapseInputs<'w, 's> = (
    Option<Res<'w, DestructionConfig>>,
    Option<Res<'w, BuildingIndex>>,
    Query<'w, 's, &'static DestructibleStructure>,
    MessageWriter<'w, DamageHit>,
);

/// What the collapse report reads.
pub(crate) type CollapseReport<'w, 's> = (
    Res<'w, DestructionLog>,
    Res<'w, DestructionConfig>,
    Res<'w, ImpactStats>,
    Option<Res<'w, BuildingIndex>>,
    Query<
        'w,
        's,
        (
            &'static DestructibleStructure,
            Option<&'static BuildingDamage>,
        ),
    >,
);

/// Writes the collapse hit once `after_steps` ticks of sampling passed with the compounds done.
/// A `level` the building does not have is an error line and no hit.
pub(crate) fn collapse_hit(state: &mut PerfState, step: u64, inputs: CollapseInputs) {
    let (config, index, structures, mut hits) = inputs;
    let collapse = config.as_ref().and_then(|c| c.perf.collapse);
    let (Some(collapse), Some(start)) = (collapse, state.sampling_step) else {
        return;
    };
    if state.collapse_hit.is_some()
        || state.collapse_refused
        || step < start + u64::from(collapse.after_steps)
    {
        return;
    }
    let Some(root) = index
        .as_ref()
        .and_then(|i| i.0.get(collapse.building as usize).copied())
    else {
        return;
    };
    let Ok(building) = structures.get(root) else {
        return;
    };
    let s = &building.structure;
    let blocks = s.blocks();
    let floors = blocks.iter().map(|b| b.level).max().unwrap_or(0) + 1;
    if collapse.level >= floors {
        error!(
            "perf.collapse.level {} must be below the {floors} floors of building {}: no collapse hit",
            collapse.level, collapse.building
        );
        state.collapse_refused = true;
        return;
    }
    let config = config.expect("read above");
    if config.perf.scene == Some(PerfSceneKind::Laser) {
        // The laser scene's trigger: the hero fires from the next tick on (`perf_scene`).
        state.collapse_hit = Some((step, floors));
        return;
    }
    let on_level = || blocks.iter().filter(|b| b.level == collapse.level);
    let y = on_level()
        .find(|b| b.kind == BlockKind::Column)
        .map(|b| b.center.y)
        .unwrap_or_else(|| on_level().map(|b| b.center.y).fold(f32::INFINITY, f32::min));
    hits.write(DamageHit {
        center: s.frame().to_world(Vec3::new(0.0, y.max(0.0), 0.0)),
        direction: Vec3::X,
        radius: Some(building.reach + collapse.radius_margin),
    });
    for &other in &config.perf.undermine {
        let root = index
            .as_ref()
            .and_then(|i| i.0.get(other as usize).copied());
        match root.and_then(|root| structures.get(root).ok()) {
            Some(building) => undermine(&building.structure, &mut hits),
            None => error!("--perf-undermine: no city building {other}"),
        }
    }
    state.collapse_hit = Some((step, floors));
}

/// Demolishes the level-0 columns of `s` within 1 m of its extreme local +x column, the pieces
/// launched outwards (the undermining of the model D probes).
pub(crate) fn undermine(s: &structure::Structure, hits: &mut MessageWriter<DamageHit>) {
    let columns: Vec<&structure::Block> = s
        .blocks()
        .iter()
        .filter(|b| b.kind == BlockKind::Column && b.level == 0)
        .collect();
    let edge = columns
        .iter()
        .map(|b| b.center.x)
        .fold(f32::NEG_INFINITY, f32::max);
    let out = s.frame().rotation * Vec3::X;
    for b in columns.iter().filter(|b| b.center.x >= edge - 1.0) {
        hits.write(DamageHit {
            center: s.frame().to_world(b.center),
            direction: out,
            radius: Some(0.05),
        });
    }
}

/// `PERF city`: the compounds' creation and the intact-city bucket (skipped when the compounds are
/// off or not done while sampling).
pub(crate) fn report_city(
    city: &City,
    state: &PerfState,
    compounds: &CompoundProgress,
    structures_landed_at: Option<Duration>,
) {
    let (Some(done_at), Some(done_step)) = (compounds.done_at, compounds.done_step) else {
        info!(
            "PERF city seed={} compounds not done (refused={})",
            city.seed, compounds.refused
        );
        return;
    };
    if state.city_steps_ms.is_empty() || state.city_ticks_ms.is_empty() {
        return;
    }
    let (step, tick) = (
        percentiles(&state.city_steps_ms),
        percentiles(&state.city_ticks_ms),
    );
    let (update_p50, update_p95) = if state.city_updates_ms.is_empty() {
        (f32::NAN, f32::NAN)
    } else {
        let u = percentiles(&state.city_updates_ms);
        (u.p50, u.p95)
    };
    info!(
        "PERF city seed={} compounds={} blocks={} done_ms={:.0} created_ms={:.0} created_steps={} intact_steps={} step_p50={:.3} step_p95={:.3} tick_p50={:.2} tick_p95={:.2} update_p50={:.2} update_p95={:.2} (ms; done since process start, created since every structure landed)",
        city.seed,
        compounds.spawned,
        compounds.blocks,
        done_at.as_secs_f64() * 1e3,
        structures_landed_at.map_or(f64::NAN, |l| (done_at.saturating_sub(l)).as_secs_f64()
            * 1e3),
        done_step - compounds.started_step.unwrap_or(done_step),
        state.city_steps_ms.len(),
        step.p50,
        step.p95,
        tick.p50,
        tick.p95,
        update_p50,
        update_p95,
    );
}

/// `p50/p95/max`, or `n/a` without samples.
fn triple(samples: &[f32]) -> String {
    if samples.is_empty() {
        return "n/a".into();
    }
    let s: Stats = percentiles(samples);
    format!("{:.2}/{:.2}/{:.2}", s.p50, s.p95, s.max)
}

/// `PERF collapse`: the collapse bucket against the spike budget (skipped without a hit).
pub(crate) fn report_collapse(city: &City, state: &PerfState, inputs: &CollapseReport) {
    let (log, config, stats, index, structures) = inputs;
    let (Some((hit_step, floors)), Some(collapse)) = (state.collapse_hit, config.perf.collapse)
    else {
        return;
    };
    if state.collapse_city_steps_ms.is_empty() || state.collapse_city_ticks_ms.is_empty() {
        info!(
            "PERF collapse seed={} building={} no step sampled after the hit",
            city.seed, collapse.building
        );
        return;
    }
    let mut zone = 0;
    let (mut islands, mut island_blocks, mut clamped, mut breaks, mut impacts, mut merges) =
        (0, 0, 0, 0, 0, 0);
    for entry in &log.0 {
        match entry {
            LogEntry::Wake { blocks, .. } => zone += blocks.len(),
            LogEntry::Island {
                blocks, clamped: c, ..
            } => {
                islands += 1;
                island_blocks += blocks.len();
                clamped += usize::from(*c);
            }
            LogEntry::Break { .. } => breaks += 1,
            LogEntry::Impact { .. } => impacts += 1,
            LogEntry::Rubble { .. } => merges += 1,
            _ => {}
        }
    }
    // Levels below the hit level of the hit building that lost a static block.
    let mut down: Vec<u32> = index
        .as_ref()
        .and_then(|i| i.0.get(collapse.building as usize).copied())
        .and_then(|root| structures.get(root).ok())
        .and_then(|(b, d)| {
            Some(
                d?.home
                    .iter()
                    .zip(b.structure.blocks())
                    .filter(|(h, b)| **h != BlockHome::Static && b.level < collapse.level)
                    .map(|(_, b)| b.level)
                    .collect(),
            )
        })
        .unwrap_or_default();
    down.sort_unstable();
    down.dedup();
    let (step, tick) = (
        percentiles(&state.collapse_city_steps_ms),
        percentiles(&state.collapse_city_ticks_ms),
    );
    info!(
        "PERF collapse seed={} building={} floors={floors} level={} hit_step={hit_step} zone={zone} islands={islands} island_blocks={island_blocks} clamped={clamped} breaks={breaks} impacts={impacts} floors_down={} lowest_level={:?} merges={merges} steps={} p50={:.2} p95={:.2} max={:.2} tick_p50={:.2} tick_p95={:.2} tick_max={:.2} updates={} update_p50/p95/max={} merge_updates={} merge_update_p50/p95/max={} impact_stats={:?} (ms, native step, whole tick and update from the hit on, every building it reached; merge updates: a rubble merge and the next update; spike budget: one 30-floor collapse within ~4 ms)",
        city.seed,
        collapse.building,
        collapse.level,
        down.len(),
        down.first(),
        state.collapse_city_steps_ms.len(),
        step.p50,
        step.p95,
        step.max,
        tick.p50,
        tick.p95,
        tick.max,
        state.collapse_updates_ms.len(),
        triple(&state.collapse_updates_ms),
        state.merge_updates_ms.len(),
        triple(&state.merge_updates_ms),
        **stats,
    );
    let worst: Vec<String> = state
        .worst_updates
        .iter()
        .map(|w| {
            format!(
                "{:.1}ms/ticks{}/fragments{}/island_blocks{}/rubble_pieces{}/rubble_blocks{}",
                w.ms, w.ticks, w.fragment_blocks, w.island_blocks, w.rubble_pieces, w.rubble_blocks
            )
        })
        .collect();
    info!(
        "PERF collapse worst_updates seed={} {} (update wall time, fixed ticks run in it, blocks separated as fragments, island blocks committed, pieces and blocks merged into rubble)",
        city.seed,
        worst.join(" ")
    );
}
