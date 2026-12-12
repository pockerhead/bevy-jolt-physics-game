//! Static compounds of the city buildings: the spawn of one compound, the time-sliced spawn of the
//! whole city on the fixed clock, and the city reload.

use super::config::SENTINEL_HALF_EXTENT;
use super::stress::GravityLanes;
use super::{
    CompoundBlock, CompoundBlocks, CompoundProgress, CompoundQueue, CompoundSentinel,
    DestructibleStructure, DestructionConfig,
};
use crate::ProcessStart;
use crate::building_mesh::{MeshProgress, init_mesh_landing};
use crate::city::{
    Building, BuildingIndex, BuildingStructure, CityProgress, CitySetup, spawn_city,
};
use crate::physics::PhysicsConfig;
use crate::proving_ground::ProvingGroundConfig;
use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use oxijolt_bevy::{
    Collider, CollisionLayer, FixedChildPoses, Friction, JoltEntities, PhysicsStep, RigidBody,
    StableId,
};
use std::collections::BTreeMap;
use std::sync::Arc;
use structure::Structure;

/// One shared `Collider` per block size (keyed by the bits of the half extents).
#[derive(Resource, Default)]
pub struct CompoundShapes(BTreeMap<[u32; 3], Collider>);

impl CompoundShapes {
    /// The cuboid of `half_extents`, built once per size. Panics on a size oxijolt refuses: the
    /// structure generator only makes blocks with positive finite extents.
    pub fn cuboid(&mut self, half_extents: Vec3) -> Collider {
        self.0
            .entry(half_extents.to_array().map(f32::to_bits))
            .or_insert_with(|| {
                Collider::cuboid(half_extents).unwrap_or_else(|e| {
                    panic!("compound block {half_extents}: collider rejected: {e}")
                })
            })
            .clone()
    }
}

/// Makes `root` (an entity whose `Transform` is the structure frame) one static compound body:
/// `RigidBody::Static`, `CollisionLayer(BUILDING)`, `Friction(friction)`, `StableId(stable_id)`,
/// `FixedChildPoses`, one `Collider` child per block in block order (`CompoundBlock`) and one
/// sentinel child
/// `sentinel_depth` below the root (`CompoundSentinel`), and `DestructibleStructure` on the root.
/// Children carry no property components: they take the body's. Returns the block children, or
/// `None` (nothing spawned) if `root` no longer exists.
pub fn spawn_compound(
    world: &mut World,
    root: Entity,
    structure: &Arc<Structure>,
    shapes: &mut CompoundShapes,
    stable_id: u64,
    friction: f32,
    sentinel_depth: f32,
) -> Option<Vec<Entity>> {
    world.get_entity(root).ok()?;
    // Children are never moved in place; moving one needs `FixedChildPoses` re-inserted.
    world.entity_mut(root).insert((
        RigidBody::Static,
        CollisionLayer(crate::layers::BUILDING),
        Friction(friction),
        StableId(stable_id),
        FixedChildPoses,
    ));
    let all = vec![true; structure.blocks().len()];
    let bundles: Vec<_> = structure
        .compound_children(&all)
        .into_iter()
        .map(|child| {
            (
                CompoundBlock { index: child.block },
                shapes.cuboid(child.half_extents),
                Transform::from_translation(child.center),
                ChildOf(root),
            )
        })
        .collect();
    let blocks: Vec<Entity> = world.spawn_batch(bundles).collect();
    world.spawn((
        CompoundSentinel,
        shapes.cuboid(Vec3::splat(SENTINEL_HALF_EXTENT)),
        Transform::from_xyz(0.0, -sentinel_depth, 0.0),
        ChildOf(root),
    ));
    world.entity_mut(root).insert((
        CompoundBlocks(blocks.clone()),
        DestructibleStructure::new(Arc::clone(structure)),
    ));
    Some(blocks)
}

/// A compound building outside the city (test corpora, probes): a root at the structure's frame
/// with `StableId(STANDALONE_STABLE_ID_BASE + n)`, concrete friction and the shipped sentinel depth.
pub fn spawn_standalone(world: &mut World, structure: Arc<Structure>, n: u32) -> Entity {
    let frame = *structure.frame();
    let root = world
        .spawn(Transform::from_translation(frame.translation).with_rotation(frame.rotation))
        .id();
    let friction = world
        .resource::<CitySetup>()
        .structure
        .materials
        .concrete
        .friction;
    let depth = world.resource::<DestructionConfig>().sentinel_depth;
    world.resource_scope(|world, mut shapes: Mut<CompoundShapes>| {
        spawn_compound(
            world,
            root,
            &structure,
            &mut shapes,
            super::STANDALONE_STABLE_ID_BASE + u64::from(n),
            friction,
            depth,
        )
    });
    root
}

/// Spawns the city's compounds once every structure has an outcome: buildings in index order from
/// the cursor, `compound_blocks_per_step` blocks per fixed tick and at least one whole building.
/// Buildings without a structure are skipped. Before the first one, the body budget is checked:
/// the roots plus `DestructionConfig::bodies_without_roots` must fit `max_bodies`; otherwise
/// nothing is spawned and `CompoundProgress::refused` is set. When the cursor has passed every
/// building, the compounds are done at the first tick at which every live root has a native body.
#[expect(
    clippy::too_many_arguments,
    reason = "the cursor reads the city, the budget inputs and the native bodies"
)]
pub fn spawn_city_compounds(
    mut commands: Commands,
    configs: (
        Res<DestructionConfig>,
        Res<PhysicsConfig>,
        Res<ProvingGroundConfig>,
        Res<CitySetup>,
    ),
    city: Res<CityProgress>,
    index: Option<Res<BuildingIndex>>,
    buildings: Query<(&Building, &BuildingStructure)>,
    bodies: JoltEntities,
    step: Res<PhysicsStep>,
    start: Res<ProcessStart>,
    mut queue: ResMut<CompoundQueue>,
    mut progress: ResMut<CompoundProgress>,
) {
    let (config, physics, proving_ground, setup) = configs;
    if !config.city_compounds || progress.refused || progress.done() {
        return;
    }
    let Some(index) = index else {
        return;
    };
    if !city.structures_terminal() {
        return;
    }
    if progress.started_step.is_none() {
        // One compound root and at most one rubble root per building.
        let need =
            2 * u64::from(city.landed) + config.bodies_without_roots(proving_ground.box_bodies());
        if need > u64::from(physics.max_bodies) {
            error!(
                "city compounds refused: {} roots and up to {} rubble roots + {} other bodies exceed \
                 max_bodies {} (physics.ron)",
                city.landed,
                city.landed,
                config.bodies_without_roots(proving_ground.box_bodies()),
                physics.max_bodies
            );
            progress.refused = true;
            return;
        }
        progress.started_step = Some(step.get());
    }
    let total = u32::try_from(index.0.len()).expect("building count fits u32");
    if queue.next >= total {
        let all_bodies = queue
            .roots
            .iter()
            .filter(|&&root| buildings.contains(root))
            .all(|&root| bodies.body_of(root).is_some());
        if all_bodies {
            progress.done_step = Some(step.get());
            let at = start.0.elapsed();
            progress.done_at = Some(at);
            info!(
                "city compounds: {} roots, {} blocks, steps {}..{}, done at {:.0} ms",
                progress.spawned,
                progress.blocks,
                progress.started_step.unwrap_or_default(),
                step.get(),
                at.as_secs_f64() * 1e3
            );
        }
        return;
    }
    let budget = u64::from(config.compound_blocks_per_step);
    let friction = setup.structure.materials.concrete.friction;
    let depth = config.sentinel_depth;
    let mut spent = 0u64;
    while queue.next < total {
        let root = index.0[queue.next as usize];
        let Ok((building, structure)) = buildings.get(root) else {
            queue.next += 1;
            continue;
        };
        let blocks = structure.0.blocks().len() as u64;
        if spent > 0 && spent + blocks > budget {
            break;
        }
        spent += blocks;
        queue.next += 1;
        queue.roots.push(root);
        progress.spawned += 1;
        progress.blocks += blocks;
        let structure = Arc::clone(&structure.0);
        let stable_id = u64::from(building.index);
        commands.queue(move |world: &mut World| {
            world.resource_scope(|world, mut shapes: Mut<CompoundShapes>| {
                spawn_compound(
                    world,
                    root,
                    &structure,
                    &mut shapes,
                    stable_id,
                    friction,
                    depth,
                );
            });
        });
    }
}

/// Despawns every building with its meshes and compound children; the plugin removes their
/// bodies at the next `Prepare`. Model D's gravity lanes are freed with them.
pub fn despawn_city(world: &mut World) {
    let buildings: Vec<Entity> = world
        .query_filtered::<Entity, With<Building>>()
        .iter(world)
        .collect();
    for building in buildings {
        world.despawn(building);
    }
    if let Some(mut lanes) = world.get_resource_mut::<GravityLanes>() {
        lanes.reset();
    }
}

/// Spawns the city of `CitySetup` again (layout, building entities, structure tasks), a fresh mesh
/// landing (the mesh progress keeps the ground) and a fresh compound cursor; the compounds follow
/// on the fixed clock. Buildings still in the world are not touched.
pub fn respawn_city(world: &mut World) {
    world.insert_resource(CompoundQueue::default());
    world.insert_resource(CompoundProgress::default());
    world
        .run_system_once(spawn_city)
        .expect("spawn_city runs once");
    init_mesh_landing(world);
    let (ground, mesh_ids) = {
        let p = world.resource::<MeshProgress>();
        (p.ground, p.mesh_ids.clone())
    };
    world.insert_resource(MeshProgress {
        ground,
        mesh_ids,
        ..default()
    });
}

/// `despawn_city` then `respawn_city`.
pub fn reload_city(world: &mut World) {
    despawn_city(world);
    respawn_city(world);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AppMode;
    use crate::config::{ASSETS_ROOT, Cli, GameSetup};
    use crate::proving_ground::building::tower_building;
    use std::path::Path;

    #[test]
    fn a_standalone_root_is_on_the_building_layer() {
        let setup = GameSetup::load(AppMode::Headless, Path::new(ASSETS_ROOT), &Cli::default())
            .expect("GATE BROKEN: shipped config must load");
        let cfg = &setup.structure;
        let building = tower_building(
            2,
            (1, 1),
            3.6,
            0.0,
            cfg.bay_span,
            cfg.column.width,
            Vec2::ZERO,
        );
        let structure = Arc::new(structure::generate(&building, cfg).expect("tower generates"));
        let mut world = World::new();
        world.insert_resource(CitySetup {
            seed: setup.seed,
            params: Arc::clone(&setup.city),
            structure: Arc::clone(&setup.structure),
        });
        world.insert_resource(setup.destruction.clone());
        world.init_resource::<CompoundShapes>();
        let root = spawn_standalone(&mut world, structure, 0);
        assert_eq!(
            world.get::<CollisionLayer>(root),
            Some(&CollisionLayer(crate::layers::BUILDING))
        );
    }
}
