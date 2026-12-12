//! Collapse effects (windowed only): dust billboards, concrete chips and glass shards bursting from
//! breaking buildings, driven by the model D cue stream (`destruction::cues`). Each class is a
//! pool of `bevy_hanabi` emitters spawned at startup, hidden while idle; the driver turns each
//! frame's cues into emitter activations (properties, spawn count, spawner reset, visibility).
//! Consumes cues; owns no gameplay data; never writes `ParticleEffect` or `Transform`. The headless composition never adds it.

pub mod config;
pub mod driver;
pub mod effects;
pub mod measure;
pub mod plan;
mod render_sweep;

use crate::camera::DebugCamera;
use bevy::prelude::*;
use bevy::render::{Render, RenderApp, RenderSystems};
use bevy_hanabi::prelude::*;
pub use config::{VfxConfig, VfxMode, VfxSetup};
pub use driver::{EmitterPools, VfxEmitter, VfxStats, activate_emitters};
pub use plan::EffectClass;

/// The cue driver alone (no hanabi plugin, no pools): the windowed plugin's driver, and the
/// headless driver gates.
pub struct CollapseVfxDriverPlugin;

impl Plugin for CollapseVfxDriverPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<EmitterPools>()
            .init_resource::<VfxStats>()
            .add_systems(Update, activate_emitters);
    }
}

/// `bevy_hanabi`, the three effect assets, the emitter pools, the main-camera tag and the driver.
pub struct CollapseVfxPlugin;

impl Plugin for CollapseVfxPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((HanabiPlugin, CollapseVfxDriverPlugin))
            .add_systems(Startup, spawn_pools)
            .add_systems(Update, tag_main_camera);
    }

    fn finish(&self, app: &mut App) {
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app.add_systems(
                Render,
                render_sweep::sweep_stale_effect_items
                    .in_set(RenderSystems::QueueSweep)
                    .after(EffectSystems::QueueEffects),
            );
        }
    }
}

/// The effect asset of each class, indexed by `EffectClass::index`.
#[derive(Resource, Clone, Debug)]
pub struct VfxEffects(pub [Handle<EffectAsset>; 3]);

fn spawn_pools(
    mut commands: Commands,
    setup: Res<VfxSetup>,
    mut effects: ResMut<Assets<EffectAsset>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let config = &setup.config;
    let handles = [
        effects.add(effects::dust_effect(config)),
        effects.add(effects::chips_effect(config)),
        effects.add(effects::shards_effect(config)),
    ];
    // Chips are unit cubes scaled by their particle size.
    let chip = meshes.add(Cuboid::from_length(1.0));
    let spawner = effects::spawner();
    for class in EffectClass::ALL {
        for slot in 0..plan::class_config(class, config).emitters {
            let mut emitter = commands.spawn((
                Name::new(format!("vfx {class:?} {slot}")),
                ParticleEffect::new(handles[class.index()].clone()),
                EffectProperties::default(),
                EffectSpawner::new(&spawner),
                VfxEmitter { class, slot },
                Transform::IDENTITY,
                // Idle until the driver activates it.
                Visibility::Hidden,
            ));
            if class == EffectClass::Chips {
                emitter.insert(EffectMesh(chip.clone()));
            }
        }
    }
    commands.insert_resource(VfxEffects(handles));
}

fn tag_main_camera(mut commands: Commands, cameras: Query<Entity, Added<DebugCamera>>) {
    for camera in &cameras {
        commands.entity(camera).try_insert(HanabiMainCamera);
    }
}
