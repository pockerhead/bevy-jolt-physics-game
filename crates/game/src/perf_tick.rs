//! Where a frame of the windowed perf run (`--perf-frames`) goes, while it samples: the fixed tick
//! per phase, the render thread, the draws, the debris and effects alive, and the collapse onsets.
//!
//! - Per fixed tick, laps ordered only against the public sets (`FixedFirst` to `FixedLast`):
//!   `fixed_pre` (to `PhysicsSystems::Prepare`), `prepare`, `sync_to` (the input sync and the
//!   character update), `step_wall` (next to the native `JoltDiagnostics::last_step_duration`),
//!   `sync_from` (the sync, events and break passes, to `DestructionSystems::Impacts`), `impacts`,
//!   `advance` (`DestructionSystems::Advance`) and `post` (to `FixedLast`: the cues and the command
//!   flush). The laps never add a sync point.
//!   With them the phases of `advance_stress` (`StressProfile`), the `JoltWorld` body count and its
//!   delta, the fragment pieces, separations and islands the `DestructionLog` got, and the cues.
//! - Per frame: the interval, the update wall time of the previous frame and the rest of that
//!   interval (`outside`: render-thread wait, present, OS), the ticks run, the render thread's
//!   CPU (extract commands to the graph, the graph to cleanup), the draws per phase (binned:
//!   multidraw batch sets + batchable bins + unbatchable and non-mesh entities; sorted: items), the
//!   debris entities, the effects that are ready and visible, the new mesh assets, the effect
//!   activations, and the size of the new fragment pieces.
//! - Onsets: the trigger window `[hit, hit + 24]` and, per target building (`perf.collapse` and
//!   `--perf-undermine`), its gravity onset (the first `BondBroken` of cause `Gravity` after the
//!   trigger) with the window `[onset - 4, onset + 24]`: every tick and the frames holding them.
//!
//! - Per fixed tick, after it closes: the physics plugin's span times (`perf_spans`), the piece
//!   census of `advance_stress`, the broad-phase optimizations, incomplete steps, contact messages
//!   and activations of the tick, the rubble merges the log got, and every `AWAKE_EVERY`th sampled
//!   tick the awake bodies and awake fragment pieces.
//!
//! On `AppExit` the `PERF scene|tick|advance|render_cpu|draws|counts|onset|worst` lines are written,
//! per bucket (`intact` before the trigger, `breakage` after it); the steady scene adds its
//! `PERF steady*` lines (`steady`).

mod stats;
mod steady;

use crate::PerfRequest;
use crate::destruction::config::DestructionConfig;
use crate::destruction::islands::IslandBlock;
use crate::destruction::stress::{
    FragmentBody, IslandCensus, LoopCounts, Phase, PieceCensus, PileSleepStats, RubbleFragment,
    StressProfile, StressSetup, StressStats,
};
use crate::destruction::{
    BreakCause, CueStats, DestructionLog, DestructionSystems, IslandRoot, LogEntry, RubbleBlock,
};
use crate::perf::{PerfState, fail, sample_tick, sample_update};
use crate::perf_scene::LaserScene;
use crate::perf_spans::{SLOTS, SpanTimes};
use crate::perf_steady::{SteadyPhase, SteadyScene};
use crate::vfx::VfxStats;
use bevy::core_pipeline::core_3d::{AlphaMask3d, Opaque3d, Transparent3d};
use bevy::light::NotShadowCaster;
use bevy::pbr::Shadow;
use bevy::prelude::*;
use bevy::render::render_phase::{
    BinnedPhaseItem, BinnedRenderPhase, ViewBinnedRenderPhases, ViewSortedRenderPhases,
};
use bevy::render::{Render, RenderApp, RenderSystems};
use bevy_hanabi::{CompiledParticleEffect, ParticleEffect};
use oxijolt_bevy::oxijolt::{ActivationEvent, BodyPose};
use oxijolt_bevy::{
    CollisionEnd, CollisionStart, JoltDiagnostics, JoltEntities, JoltWorld, PhysicsStep,
    PhysicsSystems, StepEvents,
};
use stats::{quad, triple};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Lap names of the fixed tick, in order.
const LAPS: [&str; 8] = [
    "fixed_pre",
    "prepare",
    "sync_to",
    "step_wall",
    "sync_from",
    "impacts",
    "advance",
    "post",
];
const FIXED_PRE: usize = 0;
const PREPARE: usize = 1;
const SYNC_TO: usize = 2;
const STEP: usize = 3;
const SYNC_FROM: usize = 4;
const IMPACTS: usize = 5;
const ADVANCE: usize = 6;
const POST: usize = 7;
/// Phases of `advance_stress` (`Phase::ALL`).
const STRESS: usize = Phase::ALL.len();
/// Ticks after the trigger in its window, and before / after a gravity onset in its window.
const AFTER: u64 = 24;
const BEFORE: u64 = 4;
/// Entries of the worst lists.
const WORST: usize = 10;
/// Bin width of the piece-size histogram, m.
const SIZE_BIN_M: f32 = 0.1;
/// Sampled ticks between two counts of the awake bodies.
const AWAKE_EVERY: u32 = 16;

#[derive(Clone, Copy, Debug, Default)]
struct TickRecord {
    step: u64,
    breakage: bool,
    total: f32,
    laps: [f32; 8],
    native: f32,
    stress: [f32; STRESS],
    bodies: u32,
    body_delta: i64,
    /// `Fragmented` blocks (of them `whole`, one piece) and their pieces, `Separated` and `Island`
    /// entries of this tick.
    fragmented: u32,
    whole: u32,
    pieces: u32,
    separated: u32,
    islands: u32,
    cues: u64,
    /// `StressStats::contacts` after the tick.
    contacts: u64,
    /// Plugin span busy ms and enters per `perf_spans` slot, drained at the tick's close.
    spans: [(f32, u32); SLOTS],
    /// The piece census and the live counters of `advance_stress` (`StressProfile`).
    census: PieceCensus,
    live_pieces: u32,
    live_islands: u32,
    /// The loop sizes and, on census steps, the island census (`StressProfile`).
    loops: LoopCounts,
    islands_census: Option<IslandCensus>,
    /// Broad-phase optimizations and incomplete steps in this tick.
    optimizations: u32,
    incomplete: u32,
    /// `CollisionStart` and `CollisionEnd` messages and the `Activated` / `Deactivated` records of
    /// this tick's `StepEvents`.
    starts: u32,
    ends: u32,
    activated: u32,
    deactivated: u32,
    /// `PiecesRubble` entries (rest and eviction merges) and their pieces.
    rubble_merges: u32,
    rubble_pieces: u32,
    /// Every `AWAKE_EVERY`th sampled tick: awake bodies and awake fragment pieces.
    awake: Option<(u32, u32)>,
    /// The steady scene's phase.
    phase: Option<SteadyPhase>,
    /// A `Fragmented`, `Separated`, `Island`, `BondBroken` or `Refused` entry this tick.
    breaking: bool,
}

/// Draws per phase of one render frame, summed over the views.
#[derive(Clone, Copy, Debug, Default)]
struct Draws {
    opaque: u32,
    /// Non-mesh items of the opaque phase (hanabi's chips and shards).
    opaque_non_mesh: u32,
    alpha: u32,
    shadow: u32,
    /// Sorted items (hanabi's dust lands here).
    transparent: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct RenderSample {
    /// Extract commands to the start of the render graph, and the graph to cleanup, ms.
    prepare_queue_ms: f32,
    graph_ms: f32,
    draws: Draws,
}

#[derive(Clone, Copy, Debug, Default)]
struct FrameRecord {
    breakage: bool,
    ms: f32,
    /// The previous frame's update and the rest of this interval.
    update_ms: f32,
    outside_ms: f32,
    ticks: u32,
    /// The steps run in this frame, `(first, last)`; `first > last` without a tick.
    steps: (u64, u64),
    render: Option<RenderSample>,
    new_meshes: u32,
    activations: u64,
    effects_ready: u32,
    effects_visible: u32,
    fragment_bodies: u32,
    rubble_fragments: u32,
    debris_meshes: u32,
    island_roots: u32,
    debris_casters: u32,
}

/// Render-world samples, shared with the main world.
#[derive(Resource, Clone, Default)]
struct RenderShared(Arc<Mutex<Vec<RenderSample>>>);

/// Render world: the stamps of the current frame.
#[derive(Resource, Default)]
struct RenderStamps {
    start: Option<Instant>,
    lap: Option<Instant>,
    prepare_queue_ms: f32,
    draws: Draws,
}

#[derive(Resource, Default)]
struct TickClock {
    start: Option<Instant>,
    last: Option<Instant>,
    laps: [f32; 8],
    log_seen: usize,
    bodies: u32,
    cues: u64,
    optimizations: u64,
    incomplete: u64,
    sampled: u32,
}

#[derive(Resource, Default)]
struct PerfTicks {
    ticks: Vec<TickRecord>,
    frames: Vec<FrameRecord>,
    /// Gravity onset step per target building.
    onsets: BTreeMap<u64, u64>,
    last_step: u64,
    activations: u64,
    /// New fragment pieces per largest-half-extent bin of `SIZE_BIN_M`.
    sizes: BTreeMap<u32, u32>,
}

pub struct PerfTickPlugin;

impl Plugin for PerfTickPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<TickClock>()
            .init_resource::<PerfTicks>()
            .init_resource::<RenderShared>()
            .init_resource::<StressProfile>()
            .add_systems(FixedFirst, tick_open)
            .add_systems(
                FixedPostUpdate,
                (
                    lap::<FIXED_PRE>.before_ignore_deferred(PhysicsSystems::Prepare),
                    lap::<PREPARE>
                        .after_ignore_deferred(PhysicsSystems::Prepare)
                        .before_ignore_deferred(PhysicsSystems::SyncToPhysics),
                    lap::<SYNC_TO>
                        .after_ignore_deferred(PhysicsSystems::Characters)
                        .before_ignore_deferred(PhysicsSystems::Step),
                    lap::<STEP>
                        .after_ignore_deferred(PhysicsSystems::Step)
                        .before_ignore_deferred(PhysicsSystems::SyncFromPhysics),
                    lap::<SYNC_FROM>
                        .after_ignore_deferred(PhysicsSystems::Breakables)
                        .before_ignore_deferred(DestructionSystems::Impacts),
                    lap::<IMPACTS>
                        .after_ignore_deferred(DestructionSystems::Impacts)
                        .before_ignore_deferred(DestructionSystems::Advance),
                    lap::<ADVANCE>
                        .after_ignore_deferred(DestructionSystems::Advance)
                        .after_ignore_deferred(DestructionSystems::Piles),
                ),
            )
            .add_systems(FixedLast, tick_close.after(sample_tick))
            .add_systems(Last, (sample_frame, report).chain().before(sample_update));
    }

    fn finish(&self, app: &mut App) {
        let shared = app.world().resource::<RenderShared>().clone();
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            warn!("perf tick: no render app, the render thread is not measured");
            return;
        };
        render_app
            .insert_resource(shared)
            .init_resource::<RenderStamps>()
            .add_systems(
                Render,
                (
                    render_start.in_set(RenderSystems::ExtractCommands),
                    count_draws
                        .after(RenderSystems::PhaseSort)
                        .before(RenderSystems::Render),
                    render_lap
                        .after(RenderSystems::Prepare)
                        .before(RenderSystems::Render),
                    render_end.in_set(RenderSystems::Cleanup),
                ),
            );
    }
}

fn tick_open(mut c: ResMut<TickClock>) {
    let now = Instant::now();
    c.start = Some(now);
    c.last = Some(now);
    c.laps = [0.0; 8];
}

fn lap<const P: usize>(mut c: ResMut<TickClock>) {
    if let Some(last) = c.last {
        let now = Instant::now();
        c.laps[P] += (now - last).as_secs_f32() * 1e3;
        c.last = Some(now);
    }
}

/// What the tick record reads besides the clock: the span sums, the steady scene, the tick's
/// messages, and the map from awake bodies to fragment pieces.
type CensusInputs<'w, 's> = (
    Option<Res<'w, SpanTimes>>,
    Option<Res<'w, SteadyScene>>,
    MessageReader<'w, 's, CollisionStart>,
    MessageReader<'w, 's, CollisionEnd>,
    MessageReader<'w, 's, StepEvents>,
    JoltEntities<'w, 's>,
    Query<'w, 's, (), With<FragmentBody>>,
    Local<'s, Vec<BodyPose>>,
);

/// Closes the tick: the `post` lap, the counts and, while sampling, the record.
#[expect(
    clippy::too_many_arguments,
    reason = "the tick record joins the clock, the physics, the destruction log, the stress counters and the census"
)]
fn tick_close(
    mut c: ResMut<TickClock>,
    mut rec: ResMut<PerfTicks>,
    state: Res<PerfState>,
    step: Res<PhysicsStep>,
    physics: (Res<JoltDiagnostics>, Res<JoltWorld>),
    log: Option<Res<DestructionLog>>,
    profile: Option<ResMut<StressProfile>>,
    counters: (Option<Res<StressStats>>, Option<Res<CueStats>>),
    config: Res<DestructionConfig>,
    census: CensusInputs,
) {
    let (diagnostics, world) = physics;
    let (span_times, scene, mut starts, mut ends, mut batches, entities, pieces, mut poses) =
        census;
    // Drained every tick, sampled or not, so a record holds only its own tick.
    let spans = span_times.as_ref().map(|t| t.drain());
    let starts = starts.read().count() as u32;
    let ends = ends.read().count() as u32;
    let (mut activated, mut deactivated) = (0u32, 0u32);
    for batch in batches.read() {
        for a in &batch.events().activations {
            match a {
                ActivationEvent::Activated(_) => activated += 1,
                ActivationEvent::Deactivated(_) => deactivated += 1,
            }
        }
    }
    let optimizations = diagnostics.broad_phase_optimizations();
    let incomplete = diagnostics.incomplete_steps();
    let new_optimizations = optimizations - c.optimizations.min(optimizations);
    let new_incomplete = incomplete - c.incomplete.min(incomplete);
    c.optimizations = optimizations;
    c.incomplete = incomplete;
    let (Some(start), Some(_)) = (c.start.take(), c.last) else {
        return;
    };
    let now = Instant::now();
    if let Some(last) = c.last.take() {
        c.laps[POST] += (now - last).as_secs_f32() * 1e3;
    }
    let mut stress = [0.0; STRESS];
    let mut last_phases = None;
    if let Some(mut profile) = profile {
        for p in profile.0.drain(..) {
            for (s, ms) in stress.iter_mut().zip(p.ms) {
                *s += ms;
            }
            last_phases = Some(p);
        }
    }
    let bodies = world.body_count();
    let body_delta = i64::from(bodies) - i64::from(c.bodies);
    c.bodies = bodies;
    let cues: u64 = counters
        .1
        .as_ref()
        .map_or(0, |s| s.kinds.iter().map(|k| k.cues).sum());
    let new_cues = cues - c.cues.min(cues);
    c.cues = cues;
    let mut record = TickRecord {
        step: step.get(),
        breakage: state.collapse_hit.is_some(),
        total: (now - start).as_secs_f32() * 1e3,
        laps: c.laps,
        native: diagnostics.last_step_duration().as_secs_f32() * 1e3,
        stress,
        bodies,
        body_delta,
        cues: new_cues,
        contacts: counters.0.as_ref().map_or(0, |s| s.contacts),
        spans: spans.map_or([(0.0, 0); SLOTS], |s| {
            s.map(|(ns, n)| ((ns as f64 / 1e6) as f32, n))
        }),
        census: last_phases.map_or_else(PieceCensus::default, |p| p.census),
        loops: last_phases.map_or_else(LoopCounts::default, |p| p.loops),
        islands_census: last_phases.and_then(|p| p.islands_census),
        live_pieces: last_phases.map_or(0, |p| p.live_pieces),
        live_islands: last_phases.map_or(0, |p| p.live_islands),
        optimizations: new_optimizations as u32,
        incomplete: new_incomplete as u32,
        starts,
        ends,
        activated,
        deactivated,
        phase: scene.as_ref().map(|s| s.phase),
        ..TickRecord::default()
    };
    let len = log.as_ref().map_or(0, |l| l.0.len());
    let seen = std::mem::replace(&mut c.log_seen, len);
    let targets: Vec<u64> = config
        .perf
        .collapse
        .iter()
        .map(|c| u64::from(c.building))
        .chain(config.perf.undermine.iter().map(|&b| u64::from(b)))
        .collect();
    for e in log
        .as_ref()
        .and_then(|l| l.0.get(seen..))
        .unwrap_or_default()
    {
        record.breaking |= matches!(
            e,
            LogEntry::Fragmented { .. }
                | LogEntry::Separated { .. }
                | LogEntry::Island { .. }
                | LogEntry::BondBroken { .. }
                | LogEntry::Refused { .. }
        );
        match e {
            LogEntry::Fragmented { pieces, .. } => {
                record.fragmented += 1;
                record.whole += u32::from(*pieces == 1);
                record.pieces += pieces;
            }
            LogEntry::Separated { .. } => record.separated += 1,
            LogEntry::Island { .. } => record.islands += 1,
            LogEntry::PiecesRubble { pieces, .. } => {
                record.rubble_merges += 1;
                record.rubble_pieces += pieces.len() as u32;
            }
            LogEntry::BondBroken {
                step,
                building,
                cause: BreakCause::Gravity { .. },
                ..
            } if targets.contains(building)
                && state.collapse_hit.is_some_and(|(hit, _)| *step > hit) =>
            {
                rec.onsets.entry(*building).or_insert(*step);
            }
            _ => {}
        }
    }
    if state.sampling() {
        if c.sampled.is_multiple_of(AWAKE_EVERY) {
            world.active_body_poses_into(&mut poses);
            let awake_pieces = poses
                .iter()
                .filter(|p| entities.entity_of(p.id).is_some_and(|e| pieces.contains(e)))
                .count();
            record.awake = Some((poses.len() as u32, awake_pieces as u32));
        }
        c.sampled += 1;
        rec.ticks.push(record);
    }
}

/// Debris meshes: fragment pieces (live or rubble), island and rubble blocks.
type DebrisMesh = Or<(
    With<FragmentBody>,
    With<RubbleFragment>,
    With<IslandBlock>,
    With<RubbleBlock>,
)>;

type Debris<'w, 's> = (
    Query<'w, 's, (), With<FragmentBody>>,
    Query<'w, 's, (), With<RubbleFragment>>,
    Query<'w, 's, Has<NotShadowCaster>, (With<Mesh3d>, DebrisMesh)>,
    Query<'w, 's, (), With<IslandRoot>>,
);

type Effects<'w, 's> = Query<
    'w,
    's,
    (
        Option<&'static CompiledParticleEffect>,
        &'static InheritedVisibility,
        &'static ViewVisibility,
    ),
    With<ParticleEffect>,
>;

/// One frame record while sampling (`Last`, before `perf::sample_update` replaces the update time).
#[expect(
    clippy::too_many_arguments,
    reason = "the frame record joins time, physics steps, render samples, debris, effects and meshes"
)]
fn sample_frame(
    time: Res<Time<Real>>,
    state: Res<PerfState>,
    step: Res<PhysicsStep>,
    shared: Res<RenderShared>,
    mut rec: ResMut<PerfTicks>,
    debris: Debris,
    effects: Effects,
    new_pieces: Query<&FragmentBody, Added<FragmentBody>>,
    mut meshes: MessageReader<AssetEvent<Mesh>>,
    vfx: Option<Res<VfxStats>>,
) {
    let new_meshes = meshes
        .read()
        .filter(|e| matches!(e, AssetEvent::Added { .. }))
        .count() as u32;
    let render = shared
        .0
        .lock()
        .expect("render samples lock")
        .drain(..)
        .next_back();
    let activations: u64 = vfx.map_or(0, |v| v.activations.iter().sum());
    let new_activations = activations - rec.activations.min(activations);
    rec.activations = activations;
    let now = step.get();
    let first = rec.last_step + 1;
    rec.last_step = now;
    if !state.sampling() {
        return;
    }
    for piece in &new_pieces {
        let largest = piece.half_extents.max_element();
        *rec.sizes.entry((largest / SIZE_BIN_M) as u32).or_default() += 1;
    }
    let (bodies, rubble, debris_meshes, islands) = debris;
    let (mut ready, mut visible) = (0, 0);
    for (compiled, inherited, view) in &effects {
        let r = compiled.is_some_and(CompiledParticleEffect::is_ready);
        ready += u32::from(r);
        visible += u32::from(r && inherited.get() && view.get());
    }
    let ms = time.delta_secs() * 1e3;
    rec.frames.push(FrameRecord {
        breakage: state.collapse_hit.is_some(),
        ms,
        update_ms: state.last_update_ms,
        outside_ms: ms - state.last_update_ms,
        ticks: (now + 1 - first) as u32,
        steps: (first, now),
        render,
        new_meshes,
        activations: new_activations,
        effects_ready: ready,
        effects_visible: visible,
        fragment_bodies: bodies.iter().count() as u32,
        rubble_fragments: rubble.iter().count() as u32,
        debris_meshes: debris_meshes.iter().count() as u32,
        island_roots: islands.iter().count() as u32,
        debris_casters: debris_meshes.iter().filter(|off| !off).count() as u32,
    });
}

fn render_start(mut s: ResMut<RenderStamps>) {
    s.start = Some(Instant::now());
}

fn render_lap(mut s: ResMut<RenderStamps>) {
    let now = Instant::now();
    s.prepare_queue_ms = s.start.map_or(0.0, |t| (now - t).as_secs_f32() * 1e3);
    s.lap = Some(now);
}

fn render_end(mut s: ResMut<RenderStamps>, shared: Res<RenderShared>) {
    let (Some(_), Some(lap)) = (s.start.take(), s.lap.take()) else {
        return;
    };
    let sample = RenderSample {
        prepare_queue_ms: s.prepare_queue_ms,
        graph_ms: lap.elapsed().as_secs_f32() * 1e3,
        draws: s.draws,
    };
    shared.0.lock().expect("render samples lock").push(sample);
}

/// Draw calls of one binned phase: multidraw batch sets, batchable bins, unbatchable entities;
/// and its non-mesh entities.
fn binned<BPI: BinnedPhaseItem>(phase: &BinnedRenderPhase<BPI>) -> (u32, u32) {
    let meshes = phase.multidrawable_meshes.len()
        + phase.batchable_meshes.len()
        + phase
            .unbatchable_meshes
            .values()
            .map(|u| u.entities.len())
            .sum::<usize>();
    let non_mesh = phase
        .non_mesh_items
        .values()
        .map(|n| n.entities.len())
        .sum::<usize>();
    (meshes as u32, non_mesh as u32)
}

/// After the phases are queued and sorted (the bins are retained and updated in `Queue`), before
/// the graph draws them.
fn count_draws(
    mut s: ResMut<RenderStamps>,
    opaque: Option<Res<ViewBinnedRenderPhases<Opaque3d>>>,
    alpha: Option<Res<ViewBinnedRenderPhases<AlphaMask3d>>>,
    shadow: Option<Res<ViewBinnedRenderPhases<Shadow>>>,
    transparent: Option<Res<ViewSortedRenderPhases<Transparent3d>>>,
) {
    let mut d = Draws::default();
    for phase in opaque.iter().flat_map(|p| p.0.values()) {
        let (m, n) = binned(phase);
        d.opaque += m;
        d.opaque_non_mesh += n;
    }
    for phase in alpha.iter().flat_map(|p| p.0.values()) {
        let (m, n) = binned(phase);
        d.alpha += m + n;
    }
    for phase in shadow.iter().flat_map(|p| p.0.values()) {
        let (m, n) = binned(phase);
        d.shadow += m + n;
    }
    for phase in transparent.iter().flat_map(|p| p.0.values()) {
        d.transparent += phase.items.len() as u32;
    }
    s.draws = d;
}

fn tick_line(t: &TickRecord) -> String {
    let laps: Vec<String> = LAPS
        .iter()
        .zip(t.laps)
        .map(|(n, ms)| format!("{n}={ms:.2}"))
        .collect();
    let stress: Vec<String> = Phase::ALL
        .iter()
        .map(|p| format!("{p:?}={:.2}", t.stress[*p as usize]))
        .collect();
    format!(
        "step={} ms={:.2} native={:.2} {} | {} | bodies={} body_delta={} fragmented={} pieces={} separated={} islands={} cues={}",
        t.step,
        t.total,
        t.native,
        laps.join(" "),
        stress.join(" "),
        t.bodies,
        t.body_delta,
        t.fragmented,
        t.pieces,
        t.separated,
        t.islands,
        t.cues
    )
}

fn frame_line(f: &FrameRecord) -> String {
    let (pq, graph, d) = f
        .render
        .map_or((f32::NAN, f32::NAN, Draws::default()), |r| {
            (r.prepare_queue_ms, r.graph_ms, r.draws)
        });
    format!(
        "steps={}..{} ms={:.2} update_prev={:.2} outside={:.2} ticks={} render_cpu={pq:.2}+{graph:.2} draws=o{}+n{}/a{}/s{}/t{} new_meshes={} activations={} effects_visible={}/{} pieces={} rubble={} debris_meshes={} islands={} debris_casters={}",
        f.steps.0,
        f.steps.1,
        f.ms,
        f.update_ms,
        f.outside_ms,
        f.ticks,
        d.opaque,
        d.opaque_non_mesh,
        d.alpha,
        d.shadow,
        d.transparent,
        f.new_meshes,
        f.activations,
        f.effects_visible,
        f.effects_ready,
        f.fragment_bodies,
        f.rubble_fragments,
        f.debris_meshes,
        f.island_roots,
        f.debris_casters
    )
}

/// The ticks of `[lo, hi]` and the frames that ran any of them.
fn window(rec: &PerfTicks, what: &str, lo: u64, hi: u64) {
    for t in rec.ticks.iter().filter(|t| (lo..=hi).contains(&t.step)) {
        info!("PERF onset {what} tick {}", tick_line(t));
    }
    for f in rec
        .frames
        .iter()
        .filter(|f| f.steps.0 <= hi && f.steps.1 >= lo && f.steps.0 <= f.steps.1)
    {
        info!("PERF onset {what} frame {}", frame_line(f));
    }
}

/// What the steady report reads: its scene, the span switch, the cap's config and what a failure
/// writes.
type SteadyReport<'w> = (
    Option<Res<'w, SteadyScene>>,
    Option<Res<'w, SpanTimes>>,
    Res<'w, StressSetup>,
    Res<'w, PerfRequest>,
    Option<Res<'w, PileSleepStats>>,
);

/// Writes the `PERF` lines once, on `AppExit`; a failed steady witness fails the run.
fn report(
    mut exits: ParamSet<(MessageReader<AppExit>, MessageWriter<AppExit>)>,
    rec: Res<PerfTicks>,
    mut state: ResMut<PerfState>,
    config: Res<DestructionConfig>,
    scene: Option<Res<LaserScene>>,
    steady: SteadyReport,
    mut reported: Local<bool>,
) {
    if exits.p0().read().count() == 0 || *reported {
        return;
    }
    *reported = true;
    let perf = &config.perf;
    let hit = state.collapse_hit.map(|(h, _)| h);
    let onsets: Vec<String> = rec
        .onsets
        .iter()
        .map(|(b, s)| format!("{b}:+{}", s - hit.unwrap_or(0)))
        .collect();
    info!(
        "PERF scene kind={:?} hit_step={hit:?} stop_steps={:?} ticks={} frames={} laser_side={:?} laser_ticks={:?} laser_blocked={:?} gravity_onsets=[{}] (building:steps after the trigger)",
        perf.scene,
        perf.stop_steps,
        rec.ticks.len(),
        rec.frames.len(),
        scene.as_ref().and_then(|s| s.side),
        scene.as_ref().map(|s| s.ticks),
        scene.as_ref().map(|s| s.blocked),
        onsets.join(" ")
    );
    if let (Some(laser), Some(hit)) = (perf.laser.filter(|_| scene.is_some()), hit) {
        // The burn in thirds: fragmented blocks and kept contacts.
        let third = u64::from(laser.fire_steps).div_ceil(3).max(1);
        let mut fragmented = [0u32; 3];
        let mut contacts = [0u64; 3];
        let mut last_contacts = rec
            .ticks
            .iter()
            .rev()
            .find(|t| t.step <= hit)
            .map_or(0, |t| t.contacts);
        for t in rec.ticks.iter().filter(|t| t.step > hit) {
            let i = ((t.step - hit - 1) / third) as usize;
            if i < 3 {
                fragmented[i] += t.fragmented;
                contacts[i] += t.contacts - last_contacts.min(t.contacts);
            }
            last_contacts = t.contacts;
        }
        info!(
            "PERF scene laser_thirds third_steps={third} fragmented={fragmented:?} contacts={contacts:?}"
        );
    }
    for (name, breakage) in [("intact", false), ("breakage", true)] {
        let ticks: Vec<&TickRecord> = rec
            .ticks
            .iter()
            .filter(|t| t.breakage == breakage)
            .collect();
        let frames: Vec<&FrameRecord> = rec
            .frames
            .iter()
            .filter(|f| f.breakage == breakage)
            .collect();
        let col = |f: &dyn Fn(&TickRecord) -> f32| ticks.iter().map(|t| f(t)).collect::<Vec<_>>();
        let laps: Vec<String> = LAPS
            .iter()
            .enumerate()
            .map(|(i, n)| format!("{n}={}", triple(&col(&|t| t.laps[i]))))
            .collect();
        info!(
            "PERF tick bucket={name} n={} tick={} native={} {} (ms p50/p95/max)",
            ticks.len(),
            quad(&col(&|t| t.total)),
            triple(&col(&|t| t.native)),
            laps.join(" ")
        );
        let stress: Vec<String> = Phase::ALL
            .iter()
            .map(|p| format!("{p:?}={}", triple(&col(&|t| t.stress[*p as usize]))))
            .collect();
        info!(
            "PERF advance bucket={name} {} (ms p50/p95/max per tick, StressProfile)",
            stress.join(" ")
        );
        let fcol =
            |f: &dyn Fn(&FrameRecord) -> f32| frames.iter().map(|r| f(r)).collect::<Vec<_>>();
        let rendered: Vec<RenderSample> = frames.iter().filter_map(|f| f.render).collect();
        let rcol = |f: &dyn Fn(&RenderSample) -> f32| rendered.iter().map(f).collect::<Vec<_>>();
        info!(
            "PERF render_cpu bucket={name} frames={} frame={} update_prev={} outside={} render_samples={} prepare_queue={} graph={} (ms; frame p50/p95/p99/max, others p50/p95/max)",
            frames.len(),
            quad(&fcol(&|f| f.ms)),
            triple(&fcol(&|f| f.update_ms)),
            triple(&fcol(&|f| f.outside_ms)),
            rendered.len(),
            triple(&rcol(&|r| r.prepare_queue_ms)),
            triple(&rcol(&|r| r.graph_ms)),
        );
        info!(
            "PERF draws bucket={name} opaque={} opaque_non_mesh={} alpha={} shadow={} transparent={} (draws per frame p50/p95/max, summed over views)",
            triple(&rcol(&|r| r.draws.opaque as f32)),
            triple(&rcol(&|r| r.draws.opaque_non_mesh as f32)),
            triple(&rcol(&|r| r.draws.alpha as f32)),
            triple(&rcol(&|r| r.draws.shadow as f32)),
            triple(&rcol(&|r| r.draws.transparent as f32)),
        );
        info!(
            "PERF counts bucket={name} fragment_bodies={} rubble_fragments={} debris_meshes={} island_roots={} debris_casters={} effects_visible={} effects_ready={} new_meshes={} new_meshes_sum={} activations_sum={} (per frame p50/p95/max)",
            triple(&fcol(&|f| f.fragment_bodies as f32)),
            triple(&fcol(&|f| f.rubble_fragments as f32)),
            triple(&fcol(&|f| f.debris_meshes as f32)),
            triple(&fcol(&|f| f.island_roots as f32)),
            triple(&fcol(&|f| f.debris_casters as f32)),
            triple(&fcol(&|f| f.effects_visible as f32)),
            triple(&fcol(&|f| f.effects_ready as f32)),
            triple(&fcol(&|f| f.new_meshes as f32)),
            frames.iter().map(|f| u64::from(f.new_meshes)).sum::<u64>(),
            frames.iter().map(|f| f.activations).sum::<u64>(),
        );
    }
    let sizes: Vec<String> = rec
        .sizes
        .iter()
        .map(|(bin, n)| format!("{:.1}:{n}", *bin as f32 * SIZE_BIN_M))
        .collect();
    info!(
        "PERF counts piece_sizes [{}] (new fragment pieces per largest half extent bin, m, lower edge)",
        sizes.join(" ")
    );
    if let Some(hit) = hit {
        info!("PERF onset building=all kind=trigger step={hit}");
        window(&rec, "trigger", hit, hit + AFTER);
        for (building, &onset) in &rec.onsets {
            info!(
                "PERF onset building={building} kind=gravity step={onset} after_trigger={}",
                onset - hit
            );
            window(
                &rec,
                &format!("gravity{building}"),
                onset.saturating_sub(BEFORE),
                onset + AFTER,
            );
        }
        // The tick that created the most bodies after the trigger: under a laser the first
        // gravity break is local, the mass separation comes later.
        let peak = rec
            .ticks
            .iter()
            .filter(|t| t.step > hit)
            .max_by_key(|t| (t.body_delta, std::cmp::Reverse(t.step)));
        if let Some(peak) = peak {
            info!(
                "PERF onset building=all kind=peak step={} after_trigger={} body_delta={}",
                peak.step,
                peak.step - hit,
                peak.body_delta
            );
            window(
                &rec,
                "peak",
                peak.step.saturating_sub(BEFORE),
                peak.step + AFTER,
            );
        }
        // One line per second of steps after the trigger.
        let second = 64;
        let mut at = hit + 1;
        while let Some(last) = rec.ticks.last().filter(|l| l.step >= at) {
            let span = at..at + second;
            let ticks: Vec<&TickRecord> = rec
                .ticks
                .iter()
                .filter(|t| span.contains(&t.step))
                .collect();
            let frames: Vec<f32> = rec
                .frames
                .iter()
                .filter(|f| span.contains(&f.steps.1))
                .map(|f| f.ms)
                .collect();
            let tick_ms: Vec<f32> = ticks.iter().map(|t| t.total).collect();
            info!(
                "PERF timeline second={} bodies={} fragmented={} whole={} pieces={} body_delta_max={} tick={} frame={} (ms p50/p95/max)",
                (at - hit - 1) / second,
                ticks.last().map_or(last.bodies, |t| t.bodies),
                ticks.iter().map(|t| t.fragmented).sum::<u32>(),
                ticks.iter().map(|t| t.whole).sum::<u32>(),
                ticks.iter().map(|t| t.pieces).sum::<u32>(),
                ticks.iter().map(|t| t.body_delta).max().unwrap_or(0),
                triple(&tick_ms),
                triple(&frames),
            );
            at += second;
        }
    }
    let mut worst: Vec<&TickRecord> = rec.ticks.iter().collect();
    worst.sort_by(|a, b| b.total.total_cmp(&a.total));
    for t in worst.iter().take(WORST) {
        info!("PERF worst tick {}", tick_line(t));
    }
    let mut worst: Vec<&FrameRecord> = rec.frames.iter().collect();
    worst.sort_by(|a, b| b.ms.total_cmp(&a.ms));
    for f in worst.iter().take(WORST) {
        info!("PERF worst frame {}", frame_line(f));
    }
    let (steady_scene, span_times, setup, perf_request, piles) = steady;
    if let (Some(_), Some(hit)) = (steady_scene, hit) {
        let fragment = &setup.0.fragment;
        let cap = config.max_destruction_bodies;
        let inputs = steady::SteadyInputs {
            hit,
            cap,
            mark: (fragment.evict_above * f64::from(cap)).floor() as u32,
            per_block: fragment.max_pieces_per_block(),
            spans_on: span_times.is_some(),
            piles: piles.map(|p| *p),
        };
        for failure in steady::report_steady(&rec, &inputs) {
            fail(&mut state, &mut exits.p1(), &perf_request, &failure);
        }
    }
}
