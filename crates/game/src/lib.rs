//! Collapse: the game crate. `build_app` is the one composition point for the binary, headless
//! tests and headless measurements.

pub mod building_mesh;
pub mod camera;
pub mod city;
pub mod config;
pub mod destruction;
pub mod frame_hud;
pub mod layers;
pub mod perf;
mod perf_collapse;
pub mod perf_scene;
pub mod perf_spans;
pub mod perf_steady;
pub mod perf_tick;
pub mod physics;
pub mod progression;
pub mod proving_ground;
pub mod render;
pub mod reset_input;
pub mod session;
pub mod spider;
pub mod throw_input;
pub mod tick_split;
pub mod vfx;

use bevy::prelude::*;
use bevy::state::app::StatesPlugin;
use bevy::window::{PresentMode, WindowPosition, WindowResolution};
use bevy::winit::WinitSettings;
use building_mesh::BuildingMeshPlugin;
use camera::DebugCameraPlugin;
use city::{CityPlugin, CitySetup};
use config::{ASSETS_ROOT, CameraConfig, GameSetup, RenderConfig, SessionConfig};
use destruction::{DestructionLookPlugin, DestructionPlugin};
use oxijolt_bevy::JoltPlugin;
use perf::PerfPlugin;
use physics::PhysicsConfig;
use progression::ui::ProgressionUiPlugin;
use progression::{ProgressionKeysPlugin, ProgressionPlugin, SaveTarget};
use proving_ground::{ProvingGroundConfig, ProvingGroundLookPlugin, ProvingGroundPlugin};
use render::CityRenderPlugin;
use reset_input::ResetInputPlugin;
use spider::{SpiderLookPlugin, SpiderPlugin, SpiderSetup};
use std::time::Instant;
use throw_input::ThrowInputPlugin;
use vfx::measure::VfxMeasurePlugin;
use vfx::{CollapseVfxPlugin, VfxMode};

pub use config::{Cli, parse_cli};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppMode {
    /// `DefaultPlugins` with a window and the renderer.
    Windowed,
    /// `MinimalPlugins` plus transforms, assets and meshes: no window, no GPU.
    Headless,
}

/// Reference instant for startup measurements. `build_app` inserts the build time; the binary
/// overrides it with the process start.
#[derive(Resource, Clone, Copy, Debug)]
pub struct ProcessStart(pub Instant);

/// `--perf-frames N`: measure N frame intervals after render-ready, then exit.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct PerfRequest(pub Option<u32>);

/// Builds the game App for `setup.mode`; the App is returned unfinished.
pub fn build_app(setup: GameSetup) -> App {
    let GameSetup {
        mode,
        seed,
        city,
        structure,
        camera,
        render,
        session,
        physics,
        proving_ground,
        destruction,
        stress,
        spider,
        spider_walk,
        scoring,
        shop,
        save_path,
        perf_frames,
        vfx,
    } = setup;
    let vfx_mode = vfx.mode;
    let (perf_width, perf_height) = vfx.config.measure.window;
    let catch_up_ticks = physics.catch_up_ticks;
    let mut app = App::new();
    app.insert_resource(ProcessStart(Instant::now()))
        .insert_resource(CitySetup {
            seed,
            params: city,
            structure,
        })
        .insert_resource::<CameraConfig>(camera)
        .insert_resource::<RenderConfig>(render)
        .insert_resource::<SessionConfig>(session)
        .insert_resource::<PhysicsConfig>(physics)
        .insert_resource::<ProvingGroundConfig>(proving_ground)
        .insert_resource(destruction)
        .insert_resource(destruction::stress::StressSetup(stress))
        .insert_resource(SpiderSetup {
            params: spider,
            walk: spider_walk,
        })
        .insert_resource(scoring)
        .insert_resource(shop)
        .insert_resource(SaveTarget(save_path))
        .insert_resource(PerfRequest(perf_frames))
        .insert_resource(vfx);
    match mode {
        AppMode::Windowed => {
            let mut window = Window {
                title: format!("Collapse — seed {seed}"),
                ..default()
            };
            if perf_frames.is_some() {
                // The GPU measurement's fixed window: physical pixels, no decorations, no DPI scale.
                window.present_mode = PresentMode::AutoNoVsync;
                window.resolution =
                    WindowResolution::new(perf_width, perf_height).with_scale_factor_override(1.0);
                window.decorations = false;
                window.position = WindowPosition::At(IVec2::ZERO);
            }
            app.add_plugins(
                DefaultPlugins
                    .set(WindowPlugin {
                        primary_window: Some(window),
                        ..default()
                    })
                    .set(AssetPlugin {
                        file_path: ASSETS_ROOT.into(),
                        ..default()
                    })
                    .set(bevy::log::LogPlugin {
                        // The perf run sums the physics plugin's spans per tick (`perf_spans`).
                        custom_layer: if perf_frames.is_some() {
                            perf_spans::layer
                        } else {
                            |_| None
                        },
                        ..default()
                    }),
            );
            if perf_frames.is_some() {
                app.insert_resource(WinitSettings::continuous());
            }
            app.add_plugins((
                CityPlugin,
                BuildingMeshPlugin,
                CityRenderPlugin,
                DebugCameraPlugin,
                PerfPlugin,
            ));
            // Perf captures measure the same work as before the HUD existed.
            if perf_frames.is_none() {
                app.add_plugins(frame_hud::FrameHudPlugin);
            }
            app.add_plugins((
                jolt_plugin(&app),
                ProvingGroundPlugin,
                ThrowInputPlugin,
                ResetInputPlugin,
                DestructionPlugin,
                ProvingGroundLookPlugin,
                DestructionLookPlugin,
                SpiderPlugin,
                SpiderLookPlugin,
            ));
            app.add_plugins((
                ProgressionPlugin,
                ProgressionKeysPlugin,
                ProgressionUiPlugin,
            ));
            if vfx_mode == VfxMode::Full {
                app.add_plugins(CollapseVfxPlugin);
            }
            if perf_frames.is_some() {
                app.add_plugins((
                    VfxMeasurePlugin,
                    perf_scene::PerfScenePlugin,
                    perf_tick::PerfTickPlugin,
                ));
            }
            if perf_frames.is_none() && std::env::var_os(tick_split::ENV).is_some() {
                app.add_plugins(tick_split::TickSplitPlugin);
            }
            physics::cap_catch_up(app.world_mut(), catch_up_ticks);
        }
        AppMode::Headless => {
            app.add_plugins((
                MinimalPlugins,
                StatesPlugin,
                TransformPlugin,
                AssetPlugin::default(),
                bevy::mesh::MeshPlugin,
                CityPlugin,
                BuildingMeshPlugin,
            ));
            app.add_plugins((
                jolt_plugin(&app),
                ProvingGroundPlugin,
                DestructionPlugin,
                SpiderPlugin,
                ProgressionPlugin,
            ));
        }
    }
    app
}

/// The physics plugin from the App's `PhysicsConfig`, built after `TaskPoolPlugin` so that
/// `Jobs::BevyCompute` finds Bevy's `ComputeTaskPool`.
fn jolt_plugin(app: &App) -> JoltPlugin {
    physics::jolt_plugin(app.world().resource::<PhysicsConfig>())
}

/// Finishes plugin setup for a hand-driven headless App; call before the first `update()`.
pub fn finish_headless(app: &mut App) {
    app.finish();
    app.cleanup();
}
