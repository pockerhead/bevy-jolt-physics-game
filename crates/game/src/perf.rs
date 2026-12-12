//! Startup and frame-time measurement (windowed only).
//!
//! CPU-ready: `ProcessStart` → every structure landed, → every mesh landed. Render-ready: a probe in
//! the render world sees every city mesh prepared and no pipeline waiting or failed for two
//! consecutive render frames. With `--perf-frames N` the main-loop frame intervals after
//! render-ready (and `warmup_frames`) are collected and summarized, then the App exits. When the
//! sampling starts, `physics_boxes` dynamic boxes drop at `perf.site`, and the native physics step
//! time of every step during the sampling is summarized next to the frame time, and so are the
//! spider's rig update (gait + IK, once per fixed tick) and its part posing (once per frame).
//! With `perf.building`, the proving-ground building spawns at `perf.site` (plus
//! `building.offset`) at the same time and its collapse trigger fires `collapse_after_steps` native
//! steps later; the native step time is also summarized per phase. The intact bucket holds the
//! steps from `intact_after_steps` to the trigger (after the spawn jolt, the arming and the box
//! batch landing); the collapse bucket includes the broken welds, which stay as disabled joints.
//! The `PERF physics` line then covers the building's bodies too, so it compares with runs without
//! the building only when `perf.building` is false.
//!
//! With the city compounds on, `PERF city` reports their creation (structures landed to every root
//! with a body) and the native step, whole fixed tick and update wall times while the intact city
//! stands (every step sampled after the compounds are done; no destruction hit yet). The tick and
//! update times include the plugin's per-`Prepare` scan of the compound children, which the native
//! step time does not.
//!
//! With `destruction.perf.collapse`, `PerfPlugin` hits that city building on its axis at the mid
//! height of level `level` (radius = footprint radius + `radius_margin`; the shipped 0.5 m is the
//! severing hit of the island gates) with the shipped push, `after_steps` fixed ticks after sampling
//! starts; the intact-city bucket ends there and `PERF collapse` reports the native step, whole tick
//! and update from the hit to the end of sampling (and the updates that merged rubble), with the
//! zone, island and impact counts from the `DestructionLog` (`perf_collapse`).
//!
//! The frame time is taken from the camera's start pose, the follow view behind the stand-in at
//! street level. Runs before the follow camera used an aerial whole-city pose ((0, 180, 320) looking
//! at (0, 40, 0)); the two frame-time series are different measurements.

use crate::building_mesh::{BuildingMeshSystems, MeshProgress, city_ready, city_terminal};
use crate::city::{City, CityProgress};
use crate::config::SessionConfig;
use crate::destruction::{CompoundProgress, DestructionLog, LogEntry};
use crate::perf_collapse::{
    CollapseInputs, CollapseReport, collapse_hit, report_city, report_collapse,
};
use crate::physics::PhysicsConfig;
use crate::proving_ground::building::{BuildingAction, BuildingBlock, ProvingBuilding};
use crate::proving_ground::{ProvingGroundAction, ProvingGroundConfig, ProvingGroundSystems};
use crate::spider::{SpiderDiagnostics, SpiderLookDiagnostics, SpiderLookSystems, SpiderSetup};
use crate::{PerfRequest, ProcessStart};
use bevy::prelude::*;
use bevy::render::mesh::RenderMesh;
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::{CachedPipelineState, PipelineCache};
use bevy::render::{Render, RenderApp, RenderSystems};
use oxijolt_bevy::{JoltDiagnostics, JoltEntities, JoltWorld, PhysicsStep, PhysicsSystems};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Consecutive render frames the ready condition must hold.
const READY_FRAMES: u32 = 2;

/// State shared between the main world and the render world.
#[derive(Debug, Default)]
pub struct ProbeShared {
    /// City mesh ids the render world must have prepared; set once the city is ready and kept
    /// in step with `MeshProgress::mesh_ids` until render-ready (a removed building shrinks it).
    pub expected: Mutex<Option<Vec<AssetId<Mesh>>>>,
    pub ready: AtomicBool,
    pub error: OnceLock<String>,
}

#[derive(Resource, Clone, Debug, Default)]
pub struct RenderProbe(pub Arc<ProbeShared>);

#[derive(Resource, Clone, Debug, Default)]
pub struct PerfState {
    pub render_ready_at: Option<Duration>,
    warmup_left: u32,
    samples_ms: Vec<f32>,
    failed: bool,
    /// Native step durations collected while `sampling`.
    step_samples_ms: Vec<f32>,
    /// `PhysicsStep` of the last collected step.
    last_step: u64,
    /// Spider rig update durations (one per fixed tick) collected while `sampling`.
    rig_samples_ms: Vec<f32>,
    /// `SpiderDiagnostics::rig_updates` of the last collected rig update.
    last_rig_update: u64,
    /// Spider part pose durations (one per frame) collected while `sampling`.
    pose_samples_ms: Vec<f32>,
    /// `SpiderLookDiagnostics::pose_updates` of the last collected pose.
    last_pose_update: u64,
    boxes_spawned: bool,
    sampling: bool,
    /// Phase of the proving-ground building that the next native steps belong to.
    building_phase: BuildingPhase,
    /// Native step durations while the building stands, from `intact_after_steps` to the trigger.
    intact_steps_ms: Vec<f32>,
    /// `perf.intact_after_steps`, copied at the spawn for the step sampler.
    intact_after_steps: usize,
    /// Native step durations after the collapse trigger.
    collapse_steps_ms: Vec<f32>,
    /// Incomplete steps after the trigger and the `StepReport` flags any of them set
    /// (manifold cache, body pairs, contact constraints).
    collapse_incomplete: (u64, [bool; 3]),
    /// Blocks asleep and blocks with a native body when the trigger was sent.
    asleep_at_trigger: (usize, usize),
    /// Native step durations while sampling with the city compounds done (intact city).
    pub(crate) city_steps_ms: Vec<f32>,
    /// Whole fixed tick wall times (`FixedFirst` to `FixedLast`) in the intact-city bucket.
    pub(crate) city_ticks_ms: Vec<f32>,
    /// Update wall times (`First` to `Last`) in the intact-city bucket.
    pub(crate) city_updates_ms: Vec<f32>,
    tick_started: Option<Instant>,
    update_started: Option<Instant>,
    /// `PhysicsStep` at which sampling started.
    pub(crate) sampling_step: Option<u64>,
    /// The collapse hit of `destruction.perf.collapse`: its step and the building's floor count.
    pub(crate) collapse_hit: Option<(u64, u32)>,
    /// Native step and whole tick durations from the collapse hit on.
    pub(crate) collapse_city_steps_ms: Vec<f32>,
    pub(crate) collapse_city_ticks_ms: Vec<f32>,
    /// The collapse `level` is not in the building: no hit (reported once).
    pub(crate) collapse_refused: bool,
    /// Update wall times from the collapse hit on, and those of the updates that merged rubble or
    /// came right after one (the rubble rebuild lands one `Prepare` later).
    pub(crate) collapse_updates_ms: Vec<f32>,
    pub(crate) merge_updates_ms: Vec<f32>,
    /// `DestructionLog` length at the last update, and whether the last update merged rubble.
    log_seen: usize,
    merged_last: bool,
    /// Fixed ticks run since the last update sample.
    ticks_this_update: u32,
    /// The slowest updates from the collapse hit on, with what they did.
    pub(crate) worst_updates: Vec<UpdateSample>,
    /// `--perf-steps` reached: the sampling ends at this frame (`perf_scene::stop_on_steps`).
    pub(crate) stop: bool,
    /// Wall time of the last finished update (`First` to `Last`), ms.
    pub(crate) last_update_ms: f32,
}

impl PerfState {
    /// Whether the frame sampling of `--perf-frames` is running.
    pub(crate) fn sampling(&self) -> bool {
        self.sampling
    }
}

/// One update of the collapse bucket: its wall time, the fixed ticks it ran and the destruction
/// it logged (fragment blocks separated, island blocks committed, pieces and blocks merged into
/// rubble).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct UpdateSample {
    pub ms: f32,
    pub ticks: u32,
    pub fragment_blocks: u32,
    pub island_blocks: u32,
    pub rubble_pieces: u32,
    pub rubble_blocks: u32,
}

/// Updates kept in `PerfState::worst_updates`.
const WORST_UPDATES: usize = 8;

/// Phase of the proving-ground building in a perf run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum BuildingPhase {
    #[default]
    Off,
    Intact,
    Collapsing,
}

/// Frame-interval summary in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stats {
    pub p50: f32,
    pub p95: f32,
    pub p99: f32,
    pub max: f32,
    pub mean: f32,
}

/// Nearest-rank percentiles of `samples` (non-empty).
pub fn percentiles(samples: &[f32]) -> Stats {
    assert!(!samples.is_empty(), "percentiles of an empty sample");
    let mut sorted = samples.to_vec();
    sorted.sort_by(f32::total_cmp);
    let rank = |p: f64| {
        let k = (p * sorted.len() as f64).ceil() as usize;
        sorted[k.clamp(1, sorted.len()) - 1]
    };
    let sum: f64 = sorted.iter().map(|&v| f64::from(v)).sum();
    Stats {
        p50: rank(0.50),
        p95: rank(0.95),
        p99: rank(0.99),
        max: sorted[sorted.len() - 1],
        mean: (sum / sorted.len() as f64) as f32,
    }
}

pub struct PerfPlugin;

impl Plugin for PerfPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<RenderProbe>()
            .init_resource::<PerfState>()
            .add_systems(
                Update,
                (arm_probe, watch_render_ready, sample_frames)
                    .chain()
                    .after(BuildingMeshSystems::Land)
                    // `sample_frames` requests the box batch and the building, as the camera
                    // keys may in the same frame.
                    .in_set(ProvingGroundSystems::Requests)
                    .after(crate::camera::proving_ground_keys)
                    // `sample_frames` reads the pose time of this frame.
                    .after(SpiderLookSystems)
                    .run_if(resource_exists::<City>),
            )
            .add_systems(
                FixedPostUpdate,
                (
                    // After the break pass, which writes `JoltDiagnostics` too.
                    sample_physics_steps.after(PhysicsSystems::Breakables),
                    sample_rig_updates.after(sample_physics_steps),
                ),
            )
            .add_systems(FixedFirst, stamp_tick)
            .add_systems(FixedLast, sample_tick)
            // Before the exclusive message update, so the stamp opens the update.
            .add_systems(
                First,
                stamp_update.before(bevy::ecs::message::MessageUpdateSystems),
            )
            .add_systems(Last, sample_update);
    }

    fn finish(&self, app: &mut App) {
        let probe = app.world().resource::<RenderProbe>().clone();
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            warn!("perf: no render app, render-ready is not measured");
            return;
        };
        render_app
            .insert_resource(probe)
            .add_systems(Render, probe_render_ready.in_set(RenderSystems::Cleanup));
    }
}

fn probe_render_ready(
    probe: Res<RenderProbe>,
    meshes: Res<RenderAssets<RenderMesh>>,
    pipelines: Res<PipelineCache>,
    mut streak: Local<u32>,
) {
    let shared = &probe.0;
    if shared.ready.load(Ordering::Acquire) || shared.error.get().is_some() {
        return;
    }
    let Some(prepared) = expected_prepared(shared, |id| meshes.get(id).is_some()) else {
        return;
    };
    for pipeline in pipelines.pipelines() {
        if let CachedPipelineState::Err(e) = &pipeline.state {
            let _ = shared.error.set(format!("pipeline failed: {e}"));
            return;
        }
    }
    if prepared && pipelines.waiting_pipelines().next().is_none() {
        *streak += 1;
    } else {
        *streak = 0;
    }
    if *streak >= READY_FRAMES {
        shared.ready.store(true, Ordering::Release);
    }
}

/// Whether every mesh of the probe's current set is prepared; `None` while the probe is not armed.
/// Reads the set on every call, so a set shrunk after arming is seen on the next render frame.
fn expected_prepared(
    shared: &ProbeShared,
    is_prepared: impl Fn(AssetId<Mesh>) -> bool,
) -> Option<bool> {
    let expected = shared.expected.lock().expect("probe lock poisoned");
    expected
        .as_ref()
        .map(|ids| ids.iter().all(|&id| is_prepared(id)))
}

pub(crate) fn fail(
    state: &mut PerfState,
    exit: &mut MessageWriter<AppExit>,
    perf: &PerfRequest,
    msg: &str,
) {
    error!("PERF failed: {msg}");
    state.failed = true;
    // Only a measurement run exits; a normal session keeps running for the owner.
    if perf.0.is_some() {
        exit.write(AppExit::error());
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "readiness reads city and mesh progress and drives the probe"
)]
fn arm_probe(
    probe: Res<RenderProbe>,
    progress: Option<Res<CityProgress>>,
    meshes: Res<MeshProgress>,
    city: Res<City>,
    perf: Res<PerfRequest>,
    mut state: ResMut<PerfState>,
    mut exit: MessageWriter<AppExit>,
    session: Res<SessionConfig>,
) {
    let Some(progress) = progress else {
        return;
    };
    if state.failed {
        return;
    }
    let mut expected = probe.0.expected.lock().expect("probe lock poisoned");
    if expected.is_some() {
        if meshes.is_changed() && !probe.0.ready.load(Ordering::Acquire) {
            *expected = Some(meshes.mesh_ids.clone());
        }
        return;
    }
    if city_ready(&progress, &meshes) {
        *expected = Some(meshes.mesh_ids.clone());
        state.warmup_left = session.perf.warmup_frames;
    } else if city_terminal(&progress, &meshes) {
        let msg = format!(
            "seed {}: city finished with {} failed structures, {} discarded mesh results",
            city.seed, progress.failed, meshes.discarded
        );
        fail(&mut state, &mut exit, &perf, &msg);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "the PERF line joins city, mesh and render progress"
)]
fn watch_render_ready(
    probe: Res<RenderProbe>,
    progress: Option<Res<CityProgress>>,
    meshes: Res<MeshProgress>,
    city: Res<City>,
    start: Res<ProcessStart>,
    session: Res<SessionConfig>,
    perf: Res<PerfRequest>,
    mut state: ResMut<PerfState>,
    mut exit: MessageWriter<AppExit>,
) {
    if state.failed || state.render_ready_at.is_some() {
        return;
    }
    let elapsed = start.0.elapsed();
    if let Some(e) = probe.0.error.get() {
        let msg = format!("seed {}: {e}", city.seed);
        fail(&mut state, &mut exit, &perf, &msg);
        return;
    }
    if !probe.0.ready.load(Ordering::Acquire) {
        if elapsed.as_secs_f32() > session.perf.render_ready_timeout_s {
            let msg = format!(
                "seed {}: not render-ready after {:.1} s",
                city.seed, session.perf.render_ready_timeout_s
            );
            fail(&mut state, &mut exit, &perf, &msg);
        }
        return;
    }
    state.render_ready_at = Some(elapsed);
    let ms = |d: Option<Duration>| d.map_or(f64::NAN, |d| d.as_secs_f64() * 1e3);
    let (buildings, blocks, structures) = progress.as_ref().map_or((0, 0, None), |p| {
        (p.buildings, p.blocks, p.structures_landed_at)
    });
    info!(
        "PERF seed={} buildings={} blocks={} structures_ms={:.0} meshes_ms={:.0} render_ready_ms={:.0}",
        city.seed,
        buildings,
        blocks,
        ms(structures),
        ms(meshes.meshes_landed_at),
        ms(Some(elapsed)),
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "the PERF lines join frame time, the box batch, the building, the physics and spider diagnostics"
)]
pub fn sample_frames(
    time: Res<Time<Real>>,
    perf: Res<PerfRequest>,
    city: Res<City>,
    session: Res<SessionConfig>,
    physics: (Res<JoltWorld>, Res<JoltDiagnostics>, Res<PhysicsConfig>),
    spider: (Option<Res<SpiderSetup>>, Option<Res<SpiderLookDiagnostics>>),
    building: (
        Res<ProvingBuilding>,
        Res<ProvingGroundConfig>,
        JoltEntities,
        Query<Entity, With<BuildingBlock>>,
        MessageWriter<BuildingAction>,
    ),
    compounds: (Res<CompoundProgress>, Option<Res<CityProgress>>),
    destruction: CollapseReport,
    mut state: ResMut<PerfState>,
    mut actions: MessageWriter<ProvingGroundAction>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(frames) = perf.0 else {
        return;
    };
    if state.failed || state.render_ready_at.is_none() {
        return;
    }
    let (live_building, proving_ground, bodies, blocks, mut building_actions) = building;
    // A scripted scene (`--perf-scene`) has neither the box batch nor the proving building.
    let scene = destruction.1.perf.scene;
    let legacy_building = scene.is_none() && session.perf.building;
    if legacy_building && session.perf.intact_after_steps >= session.perf.collapse_after_steps {
        let msg = format!(
            "perf.intact_after_steps {} must be below perf.collapse_after_steps {}",
            session.perf.intact_after_steps, session.perf.collapse_after_steps
        );
        fail(&mut state, &mut exit, &perf, &msg);
        return;
    }
    if state.warmup_left > 0 {
        state.warmup_left -= 1;
        return;
    }
    if !state.boxes_spawned {
        let center = Vec2::new(session.perf.site.0, session.perf.site.1);
        if scene.is_none() {
            actions.write(ProvingGroundAction::Spawn {
                center,
                count: Some(session.perf.physics_boxes),
            });
        }
        if legacy_building {
            building_actions.write(BuildingAction::Spawn { focus: center });
            state.building_phase = BuildingPhase::Intact;
            state.intact_after_steps = session.perf.intact_after_steps as usize;
        }
        state.boxes_spawned = true;
        state.sampling = true;
    }
    let target = frames as usize;
    if !state.sampling {
        return;
    }
    let (spider, look) = spider;
    if let Some(look) = &look
        && look.pose_updates > state.last_pose_update
    {
        state.last_pose_update = look.pose_updates;
        state
            .pose_samples_ms
            .push(look.last_pose_update.as_secs_f32() * 1e3);
    }
    state.samples_ms.push(time.delta_secs() * 1e3);
    let (jolt, diagnostics, config) = physics;
    if state.building_phase == BuildingPhase::Intact
        && state.step_samples_ms.len() >= session.perf.collapse_after_steps as usize
    {
        let native: Vec<_> = blocks
            .iter()
            .filter_map(|e| bodies.body_of(e))
            .filter_map(|id| jolt.body(id).ok())
            .collect();
        let asleep = native.iter().filter(|b| !b.is_active()).count();
        state.asleep_at_trigger = (asleep, native.len());
        building_actions.write(BuildingAction::Collapse);
        state.building_phase = BuildingPhase::Collapsing;
    }
    if state.samples_ms.len() < target && !state.stop {
        return;
    }
    state.sampling = false;
    if !state.stop && destruction.1.perf.stop_steps.is_some() {
        fail(
            &mut state,
            &mut exit,
            &perf,
            "perf frames ran out before --perf-steps",
        );
        return;
    }
    let s = percentiles(&state.samples_ms);
    info!(
        "PERF seed={} frames={} p50={:.2} p95={:.2} p99={:.2} max={:.2} mean={:.2} (ms, main-loop intervals)",
        city.seed,
        state.samples_ms.len(),
        s.p50,
        s.p95,
        s.p99,
        s.max,
        s.mean
    );
    if state.step_samples_ms.is_empty() {
        let msg = format!("seed {}: no physics step during sampling", city.seed);
        fail(&mut state, &mut exit, &perf, &msg);
        return;
    }
    let p = percentiles(&state.step_samples_ms);
    info!(
        "PERF physics seed={} boxes={} bodies={} steps={} jobs={:?} substeps={} p50={:.2} p95={:.2} p99={:.2} max={:.2} incomplete_steps={} (ms, native step)",
        city.seed,
        if scene.is_none() {
            session.perf.physics_boxes
        } else {
            0
        },
        jolt.body_count(),
        state.step_samples_ms.len(),
        config.jobs,
        config.substeps,
        p.p50,
        p.p95,
        p.p99,
        p.max,
        diagnostics.incomplete_steps(),
    );
    if legacy_building {
        let Some(live) = live_building.live.as_ref() else {
            let msg = format!("seed {}: no proving-ground building", city.seed);
            fail(&mut state, &mut exit, &perf, &msg);
            return;
        };
        if state.intact_steps_ms.is_empty() || state.collapse_steps_ms.is_empty() {
            let msg = format!(
                "seed {}: building: {} intact and {} collapse steps sampled (raise --perf-frames)",
                city.seed,
                state.intact_steps_ms.len(),
                state.collapse_steps_ms.len()
            );
            fail(&mut state, &mut exit, &perf, &msg);
            return;
        }
        let intact = percentiles(&state.intact_steps_ms);
        let collapse = percentiles(&state.collapse_steps_ms);
        let (incomplete, flags) = state.collapse_incomplete;
        info!(
            "PERF building seed={} blocks={} bonds={} trigger={:?} removed={} intact_steps={} intact_p50={:.2} intact_p95={:.2} collapse_steps={} collapse_p50={:.2} collapse_p95={:.2} broken={} incomplete_steps={} incomplete_flags=manifold:{},pairs:{},contacts:{} asleep_blocks_at_trigger={}/{} (ms, native step)",
            city.seed,
            live.blocks.len(),
            live.bonds.len(),
            proving_ground.building.trigger,
            live.removed.len(),
            state.intact_steps_ms.len(),
            intact.p50,
            intact.p95,
            state.collapse_steps_ms.len(),
            collapse.p50,
            collapse.p95,
            live.broken.len(),
            incomplete,
            flags[0],
            flags[1],
            flags[2],
            state.asleep_at_trigger.0,
            state.asleep_at_trigger.1,
        );
    }
    let (compounds, city_progress) = compounds;
    let landed_at = city_progress.and_then(|p| p.structures_landed_at);
    report_city(&city, &state, &compounds, landed_at);
    report_collapse(&city, &state, &destruction);
    if let Some(spider) = spider {
        if state.rig_samples_ms.is_empty() || state.pose_samples_ms.is_empty() {
            let msg = format!(
                "seed {}: spider seed {}: {} rig updates and {} part poses during sampling",
                city.seed,
                spider.walk.seed,
                state.rig_samples_ms.len(),
                state.pose_samples_ms.len()
            );
            fail(&mut state, &mut exit, &perf, &msg);
            return;
        }
        let rig = percentiles(&state.rig_samples_ms);
        let pose = percentiles(&state.pose_samples_ms);
        info!(
            "PERF spider seed={} legs={} rig_ticks={} rig_p50={:.3} rig_p95={:.3} pose_frames={} pose_p50={:.3} pose_p95={:.3} (ms, gait+IK per fixed tick; part transforms per frame)",
            spider.walk.seed,
            2 * spider.params.rig.legs_per_side,
            state.rig_samples_ms.len(),
            rig.p50,
            rig.p95,
            state.pose_samples_ms.len(),
            pose.p50,
            pose.p95,
        );
    }
    exit.write(AppExit::Success);
}

/// Whether the current step belongs to the intact-city bucket.
fn intact_city(state: &PerfState, compounds: &CompoundProgress) -> bool {
    state.sampling && compounds.done() && state.collapse_hit.is_none()
}

pub fn stamp_tick(mut state: ResMut<PerfState>) {
    state.tick_started = Some(Instant::now());
}

pub fn sample_tick(mut state: ResMut<PerfState>, compounds: Option<Res<CompoundProgress>>) {
    let Some(t) = state.tick_started.take() else {
        return;
    };
    let ms = t.elapsed().as_secs_f32() * 1e3;
    state.ticks_this_update += 1;
    if compounds.is_some_and(|c| intact_city(&state, &c)) {
        state.city_ticks_ms.push(ms);
    } else if state.sampling && state.collapse_hit.is_some() {
        state.collapse_city_ticks_ms.push(ms);
    }
}

pub fn stamp_update(mut state: ResMut<PerfState>) {
    state.update_started = Some(Instant::now());
}

pub fn sample_update(
    mut state: ResMut<PerfState>,
    compounds: Option<Res<CompoundProgress>>,
    log: Option<Res<DestructionLog>>,
) {
    let Some(t) = state.update_started.take() else {
        return;
    };
    let ms = t.elapsed().as_secs_f32() * 1e3;
    state.last_update_ms = ms;
    let seen = std::mem::replace(&mut state.log_seen, log.as_ref().map_or(0, |l| l.0.len()));
    let new = log
        .as_ref()
        .and_then(|l| l.0.get(seen..))
        .unwrap_or_default();
    let merged = new.iter().any(|e| matches!(e, LogEntry::Rubble { .. }));
    let ticks = std::mem::take(&mut state.ticks_this_update);
    if compounds.is_some_and(|c| intact_city(&state, &c)) {
        state.city_updates_ms.push(ms);
    } else if state.sampling && state.collapse_hit.is_some() {
        state.collapse_updates_ms.push(ms);
        if merged || state.merged_last {
            state.merge_updates_ms.push(ms);
        }
        let mut sample = UpdateSample {
            ms,
            ticks,
            ..UpdateSample::default()
        };
        for e in new {
            match e {
                LogEntry::Separated { fragments, .. } => {
                    sample.fragment_blocks += fragments.len() as u32
                }
                LogEntry::Island { blocks, .. } => sample.island_blocks += blocks.len() as u32,
                LogEntry::PiecesRubble { pieces, .. } => {
                    sample.rubble_pieces += pieces.len() as u32
                }
                LogEntry::Rubble { blocks, .. } => sample.rubble_blocks += blocks.len() as u32,
                _ => {}
            }
        }
        let worst = &mut state.worst_updates;
        if worst.len() < WORST_UPDATES || worst.last().is_some_and(|w| w.ms < ms) {
            worst.push(sample);
            worst.sort_by(|a, b| b.ms.total_cmp(&a.ms));
            worst.truncate(WORST_UPDATES);
        }
    }
    state.merged_last = merged;
}

/// While sampling, records the duration of every executed native step once, and writes the
/// collapse hit when it is due.
pub fn sample_physics_steps(
    step: Res<PhysicsStep>,
    diagnostics: Res<JoltDiagnostics>,
    compounds: Option<Res<CompoundProgress>>,
    mut state: ResMut<PerfState>,
    collapse: CollapseInputs,
) {
    if !state.sampling || step.get() <= state.last_step {
        return;
    }
    state.last_step = step.get();
    state.sampling_step.get_or_insert(step.get());
    let ms = diagnostics.last_step_duration().as_secs_f32() * 1e3;
    state.step_samples_ms.push(ms);
    if state.collapse_hit.is_some() {
        state.collapse_city_steps_ms.push(ms);
    } else if compounds.as_ref().is_some_and(|c| c.done()) {
        state.city_steps_ms.push(ms);
        collapse_hit(&mut state, step.get(), collapse);
    }
    match state.building_phase {
        BuildingPhase::Off => {}
        BuildingPhase::Intact => {
            if state.step_samples_ms.len() > state.intact_after_steps {
                state.intact_steps_ms.push(ms);
            }
        }
        BuildingPhase::Collapsing => {
            state.collapse_steps_ms.push(ms);
            if let Some(report) = diagnostics.last_step_report()
                && !report.is_complete()
            {
                let (count, flags) = &mut state.collapse_incomplete;
                *count += 1;
                flags[0] |= report.manifold_cache_full;
                flags[1] |= report.body_pair_cache_full;
                flags[2] |= report.contact_constraints_full;
            }
        }
    }
}

/// While sampling, records the duration of every spider rig update once.
pub fn sample_rig_updates(
    diagnostics: Option<Res<SpiderDiagnostics>>,
    mut state: ResMut<PerfState>,
) {
    let Some(diagnostics) = diagnostics else {
        return;
    };
    if !state.sampling || diagnostics.rig_updates <= state.last_rig_update {
        return;
    }
    state.last_rig_update = diagnostics.rig_updates;
    state
        .rig_samples_ms
        .push(diagnostics.last_rig_update.as_secs_f32() * 1e3);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AppMode;
    use crate::config::{ASSETS_ROOT, Cli, GameSetup};
    use crate::destruction::DamageHit;
    use bevy::asset::uuid::Uuid;
    use citygen::CityLayout;
    use std::path::Path;
    use std::time::Instant;

    fn id(n: u128) -> AssetId<Mesh> {
        AssetId::Uuid {
            uuid: Uuid::from_u128(n),
        }
    }

    fn expected(app: &App) -> Option<Vec<AssetId<Mesh>>> {
        let probe = app.world().resource::<RenderProbe>();
        probe.0.expected.lock().expect("probe lock").clone()
    }

    /// `arm_probe` over a one-building city that is ready with meshes `1, 2` and the ground `0`.
    fn armed_app() -> App {
        let setup = GameSetup::load(AppMode::Headless, Path::new(ASSETS_ROOT), &Cli::default())
            .expect("GATE BROKEN: shipped config must load");
        let layout: CityLayout = citygen::generate(setup.seed, &setup.city)
            .expect("GATE BROKEN: shipped seed must generate");
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<RenderProbe>()
            .init_resource::<PerfState>()
            .insert_resource(PerfRequest(None))
            .insert_resource(setup.session)
            .insert_resource(ProcessStart(Instant::now()))
            .insert_resource(City {
                seed: setup.seed,
                layout: Arc::new(layout),
            })
            .insert_resource(CityProgress {
                buildings: 1,
                landed: 1,
                ..default()
            })
            .insert_resource(MeshProgress {
                landed: 1,
                drained: 1,
                ground: true,
                mesh_ids: vec![id(0), id(1), id(2)],
                ..default()
            })
            .add_systems(Update, arm_probe);
        app.update();
        app
    }

    #[test]
    fn armed_probe_follows_a_shrinking_mesh_set_until_render_ready() {
        let mut app = armed_app();
        assert_eq!(expected(&app), Some(vec![id(0), id(1), id(2)]));
        app.world_mut().resource_mut::<MeshProgress>().mesh_ids = vec![id(0), id(2)];
        app.update();
        assert_eq!(
            expected(&app),
            Some(vec![id(0), id(2)]),
            "a removed building's mesh leaves the probe's set"
        );
        app.world()
            .resource::<RenderProbe>()
            .0
            .ready
            .store(true, Ordering::Release);
        app.world_mut().resource_mut::<MeshProgress>().mesh_ids = vec![id(0)];
        app.update();
        assert_eq!(
            expected(&app),
            Some(vec![id(0), id(2)]),
            "after render-ready the set is final"
        );
    }

    #[test]
    fn render_check_reads_the_shrunk_set_after_arming() {
        let shared = ProbeShared::default();
        // Mesh 1 belonged to a removed building: its asset is gone and never gets prepared.
        let prepared = |mesh: AssetId<Mesh>| mesh != id(1);
        assert_eq!(expected_prepared(&shared, prepared), None, "not armed");
        *shared.expected.lock().expect("probe lock") = Some(vec![id(0), id(1), id(2)]);
        assert_eq!(expected_prepared(&shared, prepared), Some(false));
        *shared.expected.lock().expect("probe lock") = Some(vec![id(0), id(2)]);
        assert_eq!(
            expected_prepared(&shared, prepared),
            Some(true),
            "the render check follows the shrunk set"
        );
    }

    /// The collector records one sample per executed native step while sampling, none before.
    #[test]
    fn physics_step_collector_records_every_step_once() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_plugins(
                oxijolt_bevy::JoltPlugin::new(oxijolt_bevy::JoltSettings::default())
                    .expect("default physics world"),
            )
            .insert_resource(bevy::time::TimeUpdateStrategy::FixedTimesteps(3))
            .insert_resource(PerfState {
                sampling: true,
                ..default()
            })
            .add_message::<DamageHit>()
            .add_systems(
                FixedPostUpdate,
                sample_physics_steps.after(PhysicsSystems::Events),
            );
        let count = |app: &App| app.world().resource::<PerfState>().step_samples_ms.len();
        app.update(); // the first update only starts the clock
        assert_eq!(count(&app), 0);
        app.update();
        assert_eq!(count(&app), 3);
        app.update();
        assert_eq!(count(&app), 6);
        app.world_mut().resource_mut::<PerfState>().sampling = false;
        app.update();
        assert_eq!(count(&app), 6, "no samples outside the sampling window");
        assert_eq!(app.world().resource::<PhysicsStep>().get(), 9);
    }

    /// The rig collector records one sample per advanced rig update while sampling, none before
    /// or after, whatever the number of fixed ticks per update.
    #[test]
    fn rig_update_collector_records_each_update_once() {
        fn bump(mut d: ResMut<SpiderDiagnostics>) {
            d.rig_updates += 1;
            d.last_rig_update = Duration::from_micros(250);
        }
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(bevy::time::TimeUpdateStrategy::FixedTimesteps(3))
            .init_resource::<SpiderDiagnostics>()
            .insert_resource(PerfState {
                sampling: true,
                ..default()
            })
            .add_systems(FixedUpdate, bump)
            .add_systems(FixedPostUpdate, sample_rig_updates);
        let count = |app: &App| app.world().resource::<PerfState>().rig_samples_ms.len();
        app.update(); // the first update only starts the clock
        assert_eq!(count(&app), 0);
        app.update();
        // Three fixed ticks, each followed by its `FixedPostUpdate`: one sample per tick.
        assert_eq!(count(&app), 3);
        app.world_mut().resource_mut::<PerfState>().sampling = false;
        app.update();
        assert_eq!(count(&app), 3, "no samples outside the sampling window");
        let state = app.world().resource::<PerfState>();
        assert!(state.rig_samples_ms.iter().all(|&ms| ms == 0.25));
    }

    #[test]
    fn percentiles_of_fixed_vector() {
        let samples: Vec<f32> = (1..=100).rev().map(|v| v as f32).collect();
        let s = percentiles(&samples);
        assert_eq!((s.p50, s.p95, s.p99, s.max), (50.0, 95.0, 99.0, 100.0));
        assert!((s.mean - 50.5).abs() < 1e-6);
    }

    #[test]
    fn percentiles_of_one_sample() {
        let s = percentiles(&[7.5]);
        assert_eq!(
            (s.p50, s.p95, s.p99, s.max, s.mean),
            (7.5, 7.5, 7.5, 7.5, 7.5)
        );
    }
}
