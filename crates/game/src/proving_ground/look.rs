//! Proving-ground look (windowed only): a mesh and a material for every new box, thrown box,
//! stand-in and building block. Consumes proving-ground state; owns no gameplay data.

use super::building::BuildingBlock;
use super::{ProvingBox, ProvingGroundConfig, StandIn, ThrownBox};
use crate::building_mesh::BuildingMeshSystems;
use crate::building_mesh::geometry::material_slot;
use crate::config::{RenderConfig, Rgb};
use crate::render::CityMaterials;
use bevy::prelude::*;
use std::collections::BTreeMap;

pub struct ProvingGroundLookPlugin;

impl Plugin for ProvingGroundLookPlugin {
    fn build(&self, app: &mut App) {
        // Both write the mesh and material assets; the building meshes land first.
        app.add_systems(
            Update,
            (
                dress_boxes,
                dress_stand_ins,
                dress_building_blocks,
                dress_thrown_boxes,
            )
                .chain()
                .after(BuildingMeshSystems::Land),
        )
        .add_systems(Startup, super::laser::spawn_laser_look)
        .add_systems(Update, super::laser::pose_laser_look);
    }
}

/// One shared mesh and material per kind, created on first use.
#[derive(Resource, Clone, Debug)]
struct Look {
    mesh: Handle<Mesh>,
    material: Handle<StandardMaterial>,
}

#[derive(Resource, Clone, Debug)]
struct BoxLook(Look);

#[derive(Resource, Clone, Debug)]
struct StandInLook(Look);

fn material(color: Rgb) -> StandardMaterial {
    StandardMaterial {
        base_color: Color::srgb(color.0, color.1, color.2),
        ..default()
    }
}

fn dress_boxes(
    mut commands: Commands,
    added: Query<Entity, Added<ProvingBox>>,
    look: Option<Res<BoxLook>>,
    config: Res<ProvingGroundConfig>,
    render: Res<RenderConfig>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if added.is_empty() {
        return;
    }
    let look = look.map(|l| l.0.clone()).unwrap_or_else(|| {
        let look = Look {
            mesh: meshes.add(Cuboid::from_length(config.boxes.size)),
            material: materials.add(material(render.palette.proving_box)),
        };
        commands.insert_resource(BoxLook(look.clone()));
        look
    });
    for entity in &added {
        commands.entity(entity).try_insert((
            Mesh3d(look.mesh.clone()),
            MeshMaterial3d(look.material.clone()),
        ));
    }
}

fn dress_stand_ins(
    mut commands: Commands,
    added: Query<Entity, Added<StandIn>>,
    look: Option<Res<StandInLook>>,
    config: Res<ProvingGroundConfig>,
    render: Res<RenderConfig>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if added.is_empty() {
        return;
    }
    let s = &config.stand_in;
    let look = look.map(|l| l.0.clone()).unwrap_or_else(|| {
        let look = Look {
            mesh: meshes.add(Capsule3d::new(s.radius, 2.0 * s.half_height)),
            material: materials.add(material(render.palette.stand_in)),
        };
        commands.insert_resource(StandInLook(look.clone()));
        look
    });
    // The character's rendered pose is eased between its last two ticks; headless gates read the
    // authoritative pose.
    for entity in &added {
        commands.entity(entity).try_insert((
            Mesh3d(look.mesh.clone()),
            MeshMaterial3d(look.material.clone()),
            oxijolt_bevy::PhysicsInterpolation,
        ));
    }
}

/// Building blocks get the city's block material of their structure material and one cuboid
/// mesh per distinct size (keyed by the half-extent bits). Without the city look nothing is added.
pub(crate) fn dress_building_blocks(
    mut commands: Commands,
    added: Query<(Entity, &BuildingBlock), Added<BuildingBlock>>,
    materials: Option<Res<CityMaterials>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut cache: Local<BTreeMap<[u32; 3], Handle<Mesh>>>,
) {
    let Some(materials) = materials else {
        return;
    };
    for (entity, block) in &added {
        let h = block.half_extents;
        let mesh = cache
            .entry([h.x.to_bits(), h.y.to_bits(), h.z.to_bits()])
            .or_insert_with(|| meshes.add(Cuboid::new(2.0 * h.x, 2.0 * h.y, 2.0 * h.z)))
            .clone();
        commands.entity(entity).try_insert((
            Mesh3d(mesh),
            MeshMaterial3d(materials.blocks[material_slot(block.material)].clone()),
        ));
    }
}

/// Thrown balls get the city's block material of `throw.material` and one sphere mesh of
/// `throw.radius` (re-made when the radius changes). Without the city look nothing is added.
fn dress_thrown_boxes(
    mut commands: Commands,
    added: Query<Entity, Added<ThrownBox>>,
    materials: Option<Res<CityMaterials>>,
    config: Res<ProvingGroundConfig>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut mesh: Local<Option<(u32, Handle<Mesh>)>>,
) {
    let Some(materials) = materials else {
        return;
    };
    if added.is_empty() {
        return;
    }
    let t = &config.throw;
    let handle = match &*mesh {
        Some((bits, handle)) if *bits == t.radius.to_bits() => handle.clone(),
        _ => {
            let handle = meshes.add(Sphere::new(t.radius).mesh().uv(32, 18));
            *mesh = Some((t.radius.to_bits(), handle.clone()));
            handle
        }
    };
    let material = materials.blocks[material_slot(t.material)].clone();
    for entity in &added {
        commands
            .entity(entity)
            .try_insert((Mesh3d(handle.clone()), MeshMaterial3d(material.clone())));
    }
}
