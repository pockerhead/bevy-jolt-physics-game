//! GPU cost of the collapse effects (`--perf-frames` only; `build_app` adds it).
//!
//! An outer GPU span `vfx_frame` brackets the whole `RenderGraphSystems::Render` set: an exclusive
//! system in `RenderGraphSystems::Begin` opens it and one after `camera_driver` closes it, each on
//! its own command encoder pushed to `PendingCommandBuffers`, as `camera_driver` does with its own
//! span. hanabi's simulation runs in that set before `camera_driver` and its draws run inside the
//! camera schedules, so the span holds both; the A/B runs over `--vfx full|bloom|off` separate the
//! effects from the rest of the frame (`RenderDiagnosticsPlugin`, timestamp queries).
//!
//! Every frame while the perf run samples, a main-world reader takes the newest measurement of
//! every `render/**/elapsed_gpu` path from the `DiagnosticsStore` (one batch per frame, read once)
//! into the intact or the collapse bucket (`PerfState::collapse_hit`); a sampled frame without a
//! new `vfx_frame` measurement counts as missing and is never averaged as 0 (the render world keeps
//! only the newest finished batch, so a frame whose batch was overwritten is lost). It also checks
//! that `vfx_frame` is at least the sum of its direct children and of the engine's top-level pass
//! spans (passes recorded on worker threads do not nest under it), counts `Changed<ParticleEffect>` after
//! the first frames (the driver must never write it) and times the driver. On `AppExit` it prints
//! `PERF gpu` and `PERF vfx`. With `--perf-view <name>` the camera is held at that view of
//! `vfx.ron`'s `measure.views` every frame.

use super::config::{VfxMode, VfxSetup, ViewTarget};
use super::driver::{VfxStats, activate_emitters};
use crate::camera::{CameraModeSystems, DebugCamera};
use crate::city::BuildingIndex;
use crate::destruction::{CueStats, DestructibleStructure, DestructionConfig};
use crate::perf::{PerfState, Stats, percentiles};
use bevy::core_pipeline::schedule::camera_driver;
use bevy::diagnostic::DiagnosticsStore;
use bevy::platform::time::Instant as PlatformInstant;
use bevy::prelude::*;
use bevy::render::RenderApp;
use bevy::render::diagnostic::{DiagnosticsRecorder, RecordDiagnostics, RenderDiagnosticsPlugin};
use bevy::render::render_resource::CommandEncoderDescriptor;
use bevy::render::renderer::{
    PendingCommandBuffers, RenderDevice, RenderGraph, RenderGraphSystems,
};
use bevy::window::PrimaryWindow;
use bevy_hanabi::ParticleEffect;
use std::collections::BTreeMap;
use std::time::Instant;

/// Name of the outer span.
pub const SPAN: &str = "vfx_frame";
/// Frames after startup before `Changed<ParticleEffect>` is counted (the pools spawn at
/// `Startup`, so their first frames see them added).
const SETTLE_FRAMES: u32 = 10;
/// Slack (ms) of the nesting check `vfx_frame >= Σ direct children` (timestamp resolution).
const NEST_SLACK_MS: f32 = 0.01;

pub struct VfxMeasurePlugin;

impl Plugin for VfxMeasurePlugin {
    fn build(&self, app: &mut App) {
        let full = app.world().resource::<VfxSetup>().mode == VfxMode::Full;
        app.add_plugins(RenderDiagnosticsPlugin)
            .init_resource::<GpuMeasure>()
            .add_systems(Update, hold_view.after(CameraModeSystems))
            .add_systems(
                Last,
                (sample_gpu, count_effect_changes, report_on_exit).chain(),
            );
        if full {
            app.add_systems(
                Update,
                (
                    stamp_driver.before(activate_emitters),
                    time_driver.after(activate_emitters),
                ),
            );
        }
    }

    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            warn!("vfx measure: no render app, the GPU span is not recorded");
            return;
        };
        render_app.init_resource::<SpanOpen>().add_systems(
            RenderGraph,
            (
                begin_span.in_set(RenderGraphSystems::Begin),
                end_span
                    .in_set(RenderGraphSystems::Render)
                    .after(camera_driver),
            ),
        );
    }
}

/// Render world: whether `begin_span` opened the span this frame.
#[derive(Resource, Default)]
struct SpanOpen(bool);

/// Pushes an encoder holding one timestamp of the outer span.
fn push_span_encoder(world: &mut World, open: bool) {
    let device = world.resource::<RenderDevice>().clone();
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("vfx_frame_span"),
    });
    let recorder = world.resource::<DiagnosticsRecorder>();
    if open {
        recorder.begin_time_span(&mut encoder, SPAN.into());
    } else {
        recorder.end_time_span(&mut encoder);
    }
    world
        .resource_mut::<PendingCommandBuffers>()
        .push_encoder(encoder, "vfx_frame_span");
}

fn begin_span(world: &mut World) {
    let open = world.contains_resource::<DiagnosticsRecorder>();
    if open {
        push_span_encoder(world, true);
    }
    world.resource_mut::<SpanOpen>().0 = open;
}

fn end_span(world: &mut World) {
    if std::mem::take(&mut world.resource_mut::<SpanOpen>().0) {
        push_span_encoder(world, false);
    }
}

/// Samples of one diagnostic path per bucket (0 intact, 1 collapse).
type Buckets = [Vec<f32>; 2];

#[derive(Resource, Default)]
struct GpuMeasure {
    /// Sampled frames per bucket.
    frames: [u64; 2],
    /// Sampled frames without a new `vfx_frame` measurement, per bucket.
    missing: [u64; 2],
    /// Every `render/**/elapsed_gpu` path seen with its samples.
    spans: BTreeMap<String, Buckets>,
    /// Time of the last batch taken from the store.
    last_batch: Option<PlatformInstant>,
    paths_logged: bool,
    /// Frames on which the nesting was checked, those where it failed, the largest excess (ms).
    nest_checked: u64,
    nest_failed: u64,
    nest_excess_ms: f32,
    /// Per checked frame, the sum of the top-level pass spans over `vfx_frame` (how much of the
    /// bracket the engine's own spans explain); and the frames where that sum exceeds it.
    cover: Vec<f32>,
    cover_failed: u64,
    frames_seen: u32,
    effect_changes: u64,
    driver_started: Option<Instant>,
    driver_ms: Vec<f32>,
}

fn bucket(state: &PerfState) -> usize {
    usize::from(state.collapse_hit.is_some())
}

/// Takes the newest diagnostics batch into the current bucket while the perf run samples.
fn sample_gpu(
    store: Option<Res<DiagnosticsStore>>,
    state: Res<PerfState>,
    mut m: ResMut<GpuMeasure>,
) {
    if !state.sampling() {
        return;
    }
    let b = bucket(&state);
    m.frames[b] += 1;
    let span_path = format!("render/{SPAN}/elapsed_gpu");
    let newest = store.as_ref().and_then(|s| {
        s.iter()
            .find(|d| d.path().as_str() == span_path)
            .and_then(|d| d.measurement())
            .map(|x| x.time)
    });
    let (Some(store), Some(time)) = (store, newest) else {
        m.missing[b] += 1;
        return;
    };
    if m.last_batch == Some(time) {
        m.missing[b] += 1;
        return;
    }
    m.last_batch = Some(time);
    if !m.paths_logged {
        m.paths_logged = true;
        let paths: Vec<&str> = store
            .iter()
            .map(|d| d.path().as_str())
            .filter(|p| p.starts_with("render/"))
            .collect();
        info!("PERF gpu paths {}", paths.join(", "));
    }
    let mut frame = 0.0;
    let mut children = 0.0;
    let mut top_level = 0.0;
    for d in store.iter() {
        let path = d.path().as_str();
        if !path.starts_with("render/") || !path.ends_with("/elapsed_gpu") {
            continue;
        }
        let Some(x) = d.measurement().filter(|x| x.time == time) else {
            continue;
        };
        let ms = x.value as f32;
        m.spans.entry(path.to_string()).or_default()[b].push(ms);
        let depth = path.split('/').count();
        if path == span_path {
            frame = ms;
        } else if path.starts_with(&format!("render/{SPAN}/")) && depth == 4 {
            children += ms;
        } else if depth == 3 {
            top_level += ms;
        }
    }
    if frame > 0.0 {
        m.cover.push(top_level / frame);
    }
    if top_level > frame + NEST_SLACK_MS {
        m.cover_failed += 1;
    }
    m.nest_checked += 1;
    if children > frame + NEST_SLACK_MS {
        m.nest_failed += 1;
        m.nest_excess_ms = m.nest_excess_ms.max(children - frame);
    }
}

fn count_effect_changes(changed: Query<(), Changed<ParticleEffect>>, mut m: ResMut<GpuMeasure>) {
    if m.frames_seen < SETTLE_FRAMES {
        m.frames_seen += 1;
        return;
    }
    m.effect_changes += changed.iter().count() as u64;
}

fn stamp_driver(mut m: ResMut<GpuMeasure>) {
    m.driver_started = Some(Instant::now());
}

fn time_driver(state: Res<PerfState>, mut m: ResMut<GpuMeasure>) {
    let Some(start) = m.driver_started.take() else {
        return;
    };
    if state.sampling() {
        m.driver_ms.push(start.elapsed().as_secs_f32() * 1e3);
    }
}

/// `p50/p95/p99/max n=<samples>`, or `n/a`.
fn quad(samples: &[f32]) -> String {
    if samples.is_empty() {
        return "n/a n=0".into();
    }
    let s: Stats = percentiles(samples);
    format!(
        "{:.3}/{:.3}/{:.3}/{:.3} n={}",
        s.p50,
        s.p95,
        s.p99,
        s.max,
        samples.len()
    )
}

fn report_on_exit(
    mut exits: MessageReader<AppExit>,
    m: Res<GpuMeasure>,
    setup: Res<VfxSetup>,
    windows: Query<&Window, With<PrimaryWindow>>,
    vfx: Option<Res<VfxStats>>,
    cues: Option<Res<CueStats>>,
    mut reported: Local<bool>,
) {
    if exits.read().count() == 0 || *reported {
        return;
    }
    *reported = true;
    let (w, h) = windows
        .single()
        .map_or((0, 0), |w| (w.physical_width(), w.physical_height()));
    let view = setup.view.as_deref().unwrap_or("start");
    let empty = Buckets::default();
    let span = m
        .spans
        .get(&format!("render/{SPAN}/elapsed_gpu"))
        .unwrap_or(&empty);
    info!(
        "PERF gpu mode={:?} view={view} window={w}x{h} {SPAN} intact={} collapse={} frames={}/{} missing={}/{} nest_checked={} nest_failed={} nest_excess_ms={:.3} top_level_cover={} cover_failed={} effect_changes={} (ms p50/p95/p99/max, GPU timestamps; frames and missing intact/collapse; cover: sum of the top-level pass spans over {SPAN}, p50/p95/p99/max)",
        setup.mode,
        quad(&span[0]),
        quad(&span[1]),
        m.frames[0],
        m.frames[1],
        m.missing[0],
        m.missing[1],
        m.nest_checked,
        m.nest_failed,
        m.nest_excess_ms,
        quad(&m.cover),
        m.cover_failed,
        m.effect_changes,
    );
    for (path, samples) in &m.spans {
        if path != &format!("render/{SPAN}/elapsed_gpu") {
            info!(
                "PERF gpu span {path} intact={} collapse={}",
                quad(&samples[0]),
                quad(&samples[1])
            );
        }
    }
    info!(
        "PERF vfx mode={:?} view={view} driver={} vfx_stats={:?} cue_stats={:?} (driver: ms p50/p95/p99/max wall time bracketing activate_emitters)",
        setup.mode,
        quad(&m.driver_ms),
        vfx.as_deref(),
        cues.as_deref(),
    );
}

/// Holds the camera at the `--perf-view` view of the perf collapse building every frame.
fn hold_view(
    setup: Res<VfxSetup>,
    config: Res<DestructionConfig>,
    index: Option<Res<BuildingIndex>>,
    structures: Query<&DestructibleStructure>,
    mut cameras: Query<&mut Transform, With<DebugCamera>>,
    mut warned: Local<bool>,
) {
    let Some(name) = setup.view.as_deref() else {
        return;
    };
    let view = setup
        .config
        .view(name)
        .expect("the loader checked --perf-view against measure.views");
    let Some(collapse) = config.perf.collapse else {
        if !*warned {
            *warned = true;
            error!("--perf-view {name}: no perf.collapse building in destruction.ron");
        }
        return;
    };
    let Some(building) = index
        .as_ref()
        .and_then(|i| i.0.get(collapse.building as usize).copied())
        .and_then(|root| structures.get(root).ok())
    else {
        return;
    };
    let s = &building.structure;
    let (lo, hi) = s.blocks().iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), b| (lo.min(b.min()), hi.max(b.center + b.half_extents)),
    );
    let centre = s.frame().to_world((lo + hi) * 0.5);
    let eye = s.frame().to_world(Vec3::ZERO) + Vec3::new(view.eye.0, view.eye.1, view.eye.2);
    let target = match view.target {
        ViewTarget::Toward => centre,
        ViewTarget::Away => 2.0 * eye - centre,
    };
    for mut camera in &mut cameras {
        *camera = Transform::from_translation(eye).looking_at(target, Vec3::Y);
    }
}
