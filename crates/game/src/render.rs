//! City look (windowed only): shared block and ground materials, sun, ambient light, clear color,
//! distance fog and bloom (HDR). Consumes city state; owns no gameplay data.

use crate::building_mesh::geometry::{MATERIAL_ORDER, material_slot};
use crate::building_mesh::{BuildingMesh, GroundSurface};
use crate::config::{Palette, RenderConfig, Rgb, cut_tint};
use bevy::light::{CascadeShadowConfigBuilder, GlobalAmbientLight};
use bevy::pbr::{DistanceFog, FogFalloff};
use bevy::post_process::bloom::Bloom;
use bevy::prelude::*;
use structure::Material;

/// The four materials of the city: one per block material (indexed by `material_slot`) and the
/// vertex-colored ground. Model D fragment pieces draw their cut faces on their block's material,
/// tinted per vertex by `cut_tints` (same index).
#[derive(Resource, Clone, Debug)]
pub struct CityMaterials {
    pub blocks: [Handle<StandardMaterial>; 3],
    pub ground: Handle<StandardMaterial>,
    /// Vertex colour of the cut faces per block material: `palette.fragment_cut` over the
    /// material's base colour (`config::cut_tint`).
    pub cut_tints: [[f32; 4]; 3],
}

pub struct CityRenderPlugin;

impl Plugin for CityRenderPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, setup_city_look)
            .add_systems(Update, (attach_materials, add_fog, add_bloom));
    }
}

fn srgb(c: Rgb) -> Color {
    Color::srgb(c.0, c.1, c.2)
}

fn base_rgb(material: Material, p: &Palette) -> Rgb {
    match material {
        Material::Concrete => p.concrete,
        Material::Steel => p.steel,
        Material::Glass => p.glass,
    }
}

fn block_material(material: Material, render: &RenderConfig) -> StandardMaterial {
    let base_color = srgb(base_rgb(material, &render.palette));
    match material {
        Material::Concrete | Material::Steel => StandardMaterial {
            base_color,
            ..default()
        },
        Material::Glass => StandardMaterial {
            base_color,
            perceptual_roughness: render.glass.perceptual_roughness,
            reflectance: render.glass.reflectance,
            ..default()
        },
    }
}

fn setup_city_look(
    mut commands: Commands,
    render: Res<RenderConfig>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    // `MATERIAL_ORDER[material_slot(m)] == m`, so this array is indexed by `material_slot`.
    let blocks = MATERIAL_ORDER.map(|m| materials.add(block_material(m, &render)));
    let ground = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        ..default()
    });
    let p = &render.palette;
    let cut_tints = MATERIAL_ORDER.map(|m| cut_tint(p.fragment_cut, base_rgb(m, p)));
    commands.insert_resource(CityMaterials {
        blocks,
        ground,
        cut_tints,
    });

    let sun = &render.sun;
    commands.spawn((
        DirectionalLight {
            illuminance: sun.illuminance,
            shadow_maps_enabled: sun.shadows,
            ..default()
        },
        Transform::from_rotation(Quat::from_euler(
            EulerRot::YXZ,
            sun.azimuth_deg.to_radians(),
            -sun.elevation_deg.to_radians(),
            0.0,
        )),
        CascadeShadowConfigBuilder {
            maximum_distance: sun.shadow_max_distance,
            ..default()
        }
        .build(),
    ));
    commands.insert_resource(GlobalAmbientLight {
        brightness: render.ambient_brightness,
        ..default()
    });
    commands.insert_resource(ClearColor(srgb(render.clear_color)));
}

fn attach_materials(
    mut commands: Commands,
    materials: Option<Res<CityMaterials>>,
    blocks: Query<(Entity, &BuildingMesh), Added<BuildingMesh>>,
    ground: Query<Entity, Added<GroundSurface>>,
) {
    let Some(materials) = materials else {
        return;
    };
    for (entity, mesh) in &blocks {
        let handle = materials.blocks[material_slot(mesh.material)].clone();
        commands.entity(entity).try_insert(MeshMaterial3d(handle));
    }
    for entity in &ground {
        commands
            .entity(entity)
            .try_insert(MeshMaterial3d(materials.ground.clone()));
    }
}

fn add_fog(
    mut commands: Commands,
    render: Res<RenderConfig>,
    cameras: Query<Entity, Added<Camera3d>>,
) {
    for entity in &cameras {
        commands.entity(entity).try_insert(DistanceFog {
            color: srgb(render.clear_color),
            falloff: FogFalloff::Linear {
                start: render.fog.start,
                end: render.fog.end,
            },
            ..default()
        });
    }
}

/// `Bloom` requires `Hdr`: the camera renders in HDR whenever bloom is on.
fn add_bloom(
    mut commands: Commands,
    render: Res<RenderConfig>,
    cameras: Query<Entity, Added<Camera3d>>,
) {
    let Some(bloom) = &render.bloom else {
        return;
    };
    for entity in &cameras {
        commands.entity(entity).try_insert(Bloom {
            intensity: bloom.intensity,
            ..Bloom::NATURAL
        });
    }
}
