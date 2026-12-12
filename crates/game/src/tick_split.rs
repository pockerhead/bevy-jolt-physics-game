//! Where the fixed tick of normal windowed play goes (`COLLAPSE_TICK_SPLIT=1`, not with
//! `--perf-frames`): once per second one `TICK` line with the mean per tick of each lap of the fixed
//! schedule, the phases of `advance_stress`, pile sleep's own time (`pile`), the rest of the
//! `advance` lap (`advance_rest`: the lap minus the phases and `pile`), and the counts the cost may
//! follow (bodies, live debris, islands, rubble roots and their blocks, and the loop sizes of
//! `advance_stress`, `LoopCounts`, as means per tick). Once per second, when the window held an
//! island census (`IslandCensus`), its last one on a `TICK islands` line.
//!
//! The laps are ordered only against the public sets, as in `perf_tick`, and add no sync point.

use crate::destruction::stress::{
    FragmentBody, IslandCensus, LoopCounts, Phase, QUIET_REASON_NAMES, RubbleFragment,
    StressProfile,
};
use crate::destruction::{DestructionSystems, IslandRoot, RubbleBlock, RubbleRoot};
use bevy::prelude::*;
use oxijolt_bevy::{JoltWorld, PhysicsSystems};
use std::time::Instant;

/// The environment variable that adds the plugin.
pub const ENV: &str = "COLLAPSE_TICK_SPLIT";

const LAPS: [&str; 8] = [
    "fixed_pre",
    "prepare",
    "sync_to",
    "step",
    "sync_from",
    "impacts",
    "advance",
    "post",
];
/// The `advance` lap.
const ADVANCE: usize = 6;
const PHASES: usize = Phase::ALL.len();

pub struct TickSplitPlugin;

impl Plugin for TickSplitPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Clock>()
            .init_resource::<StressProfile>()
            .add_systems(FixedFirst, open)
            .add_systems(
                FixedPostUpdate,
                (
                    lap::<0>.before_ignore_deferred(PhysicsSystems::Prepare),
                    lap::<1>
                        .after_ignore_deferred(PhysicsSystems::Prepare)
                        .before_ignore_deferred(PhysicsSystems::SyncToPhysics),
                    lap::<2>
                        .after_ignore_deferred(PhysicsSystems::Characters)
                        .before_ignore_deferred(PhysicsSystems::Step),
                    lap::<3>
                        .after_ignore_deferred(PhysicsSystems::Step)
                        .before_ignore_deferred(PhysicsSystems::SyncFromPhysics),
                    lap::<4>
                        .after_ignore_deferred(PhysicsSystems::Breakables)
                        .before_ignore_deferred(DestructionSystems::Impacts),
                    lap::<5>
                        .after_ignore_deferred(DestructionSystems::Impacts)
                        .before_ignore_deferred(DestructionSystems::Advance),
                    lap::<6>
                        .after_ignore_deferred(DestructionSystems::Advance)
                        .after_ignore_deferred(DestructionSystems::Piles),
                ),
            )
            .add_systems(FixedLast, close)
            .add_systems(Last, report);
    }
}

#[derive(Resource)]
struct Clock {
    last: Option<Instant>,
    tick_start: Option<Instant>,
    laps: [f32; 8],
    sum_laps: [f64; 8],
    sum_tick: f64,
    max_tick: f32,
    sum_phases: [f64; PHASES],
    sum_pile_us: f64,
    sum_loops: LoopCounts,
    islands: Option<IslandCensus>,
    ticks: u32,
    window_start: Instant,
}

impl Default for Clock {
    fn default() -> Self {
        Self {
            last: None,
            tick_start: None,
            laps: [0.0; 8],
            sum_laps: [0.0; 8],
            sum_tick: 0.0,
            max_tick: 0.0,
            sum_phases: [0.0; PHASES],
            sum_pile_us: 0.0,
            sum_loops: LoopCounts::default(),
            islands: None,
            ticks: 0,
            window_start: Instant::now(),
        }
    }
}

fn open(mut c: ResMut<Clock>) {
    let now = Instant::now();
    c.last = Some(now);
    c.tick_start = Some(now);
    c.laps = [0.0; 8];
}

fn lap<const P: usize>(mut c: ResMut<Clock>) {
    if let Some(last) = c.last {
        let now = Instant::now();
        c.laps[P] += (now - last).as_secs_f32() * 1e3;
        c.last = Some(now);
    }
}

fn close(mut c: ResMut<Clock>, mut profile: ResMut<StressProfile>) {
    let (Some(last), Some(start)) = (c.last.take(), c.tick_start.take()) else {
        return;
    };
    let now = Instant::now();
    c.laps[7] += (now - last).as_secs_f32() * 1e3;
    let tick = (now - start).as_secs_f32() * 1e3;
    for i in 0..8 {
        let v = f64::from(c.laps[i]);
        c.sum_laps[i] += v;
    }
    c.sum_tick += f64::from(tick);
    c.max_tick = c.max_tick.max(tick);
    c.ticks += 1;
    for t in profile.0.drain(..) {
        for (i, ms) in t.ms.iter().enumerate() {
            c.sum_phases[i] += f64::from(*ms);
        }
        c.sum_pile_us += f64::from(t.census.pile_us);
        c.sum_loops.add(&t.loops);
        if t.islands_census.is_some() {
            c.islands = t.islands_census;
        }
    }
}

/// The loop sizes of the window as means per tick over `d` ticks.
pub(crate) fn loops_text(l: &LoopCounts, d: f64) -> String {
    let m = |v: u32| format!("{:.0}", f64::from(v) / d);
    let list = |v: &[u32]| v.iter().map(|&x| m(x)).collect::<Vec<_>>().join(",");
    format!(
        "buildings={} blocks={} islands={}/{}/{} island_blocks={} held={} held_scanned={} snapshots={} domino={}/{} island_boxes={} quiet={} retired={} skipped={} not_quiet=[{}]({}) w=[{}]",
        m(l.buildings),
        m(l.blocks),
        m(l.islands),
        m(l.islands_asleep),
        m(l.islands_large),
        m(l.island_blocks),
        m(l.held),
        m(l.held_scanned),
        m(l.snapshots),
        m(l.domino_on),
        m(l.domino_roots),
        m(l.island_boxes),
        m(l.quiet),
        m(l.retired),
        m(l.skipped),
        list(&l.not_quiet),
        QUIET_REASON_NAMES.join(","),
        list(&l.w_reason),
    )
}

/// The island census as one line's fields.
pub(crate) fn census_text(c: &IslandCensus) -> String {
    format!(
        "step={} roots={} homed={} in_flight={} orphans={} small={} large={} asleep={} rested={} held_moving={} held_not_idle={} held_zone={} held_slept={} unsupported_seen={}",
        c.step,
        c.roots,
        c.homed,
        c.in_flight,
        c.orphans,
        c.small,
        c.large,
        c.asleep,
        c.rested,
        c.held_moving,
        c.held_not_idle,
        c.held_zone,
        c.held_slept,
        c.unsupported_seen,
    )
}

#[allow(clippy::too_many_arguments)]
fn report(
    mut c: ResMut<Clock>,
    world: Option<Res<JoltWorld>>,
    pieces: Query<(), With<FragmentBody>>,
    islands: Query<(), With<IslandRoot>>,
    rubble_roots: Query<(), With<RubbleRoot>>,
    rubble_blocks: Query<(), With<RubbleBlock>>,
    rubble_pieces: Query<(), With<RubbleFragment>>,
) {
    if c.window_start.elapsed().as_secs_f32() < 1.0 {
        return;
    }
    c.window_start = Instant::now();
    let n = c.ticks;
    if n == 0 {
        return;
    }
    let d = f64::from(n);
    let laps: Vec<String> = LAPS
        .iter()
        .zip(c.sum_laps.iter())
        .map(|(name, s)| format!("{name}={:.2}", s / d))
        .collect();
    let mut phases: Vec<(usize, f64)> = c
        .sum_phases
        .iter()
        .enumerate()
        .map(|(i, s)| (i, s / d))
        .filter(|(_, v)| *v >= 0.05)
        .collect();
    phases.sort_by(|a, b| b.1.total_cmp(&a.1));
    let phases: Vec<String> = phases
        .iter()
        .map(|(i, v)| format!("{}={v:.2}", Phase::ALL[*i].name()))
        .collect();
    let pile = c.sum_pile_us / 1e3 / d;
    let rest = (c.sum_laps[ADVANCE] - c.sum_phases.iter().sum::<f64>()) / d - pile;
    info!(
        "TICK n={n} mean={:.2} max={:.2} | {} | advance: {} pile={pile:.2} advance_rest={rest:.2} | bodies={} pieces={} islands={} rubble_roots={} rubble_blocks={} rubble_pieces={} | loops: {}",
        c.sum_tick / d,
        c.max_tick,
        laps.join(" "),
        phases.join(" "),
        world.map_or(0, |w| w.body_count()),
        pieces.iter().count(),
        islands.iter().count(),
        rubble_roots.iter().count(),
        rubble_blocks.iter().count(),
        rubble_pieces.iter().count(),
        loops_text(&c.sum_loops, d),
    );
    if let Some(census) = c.islands.take() {
        info!("TICK islands {}", census_text(&census));
    }
    c.sum_laps = [0.0; 8];
    c.sum_tick = 0.0;
    c.max_tick = 0.0;
    c.sum_phases = [0.0; PHASES];
    c.sum_pile_us = 0.0;
    c.sum_loops = LoopCounts::default();
    c.ticks = 0;
}
