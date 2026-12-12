//! Building meshes: one `Mesh` per (building, material present), built on `AsyncComputeTaskPool`
//! from the landed structure and spawned as children of their building in building-index order.
//! Meshes are never merged across buildings. Also builds the single ground mesh.

pub mod geometry;
pub mod ground;

use crate::ProcessStart;
use crate::city::landing::OrderedLanding;
use crate::city::{
    Building, BuildingIndex, BuildingStructure, City, CityProgress, CitySetup, CitySystems,
    StructureFailed,
};
use crate::config::RenderConfig;
use crate::destruction::{DestructibleStructure, DestructionConfig, DestructionModel, StaticMask};
use bevy::prelude::*;
use bevy::tasks::{AsyncComputeTaskPool, Task, futures::check_ready};
use std::sync::Arc;
use std::time::Duration;
use structure::{Material, Structure};

pub type MaterialMeshes = Vec<(Material, u32, Mesh)>;

/// One material mesh of a building (child entity, identity local transform).
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildingMesh {
    pub material: Material,
    pub boxes: u32,
}

/// Mesh build in flight for the structure `source` of this building.
#[derive(Component)]
pub struct MeshTask {
    pub source: Arc<Structure>,
    pub task: Task<MaterialMeshes>,
}

/// Mesh rebuild in flight for the static blocks `mask` of a damaged building.
#[derive(Component)]
pub struct MeshRebuildTask {
    pub mask: Arc<[bool]>,
    pub task: Task<MaterialMeshes>,
}

/// The ground mesh entity.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct GroundSurface;

/// What lands for one building index.
pub enum MeshResult {
    /// Meshes built from `source`; accepted only if it is still the building's structure.
    Built {
        entity: Entity,
        source: Arc<Structure>,
        meshes: MaterialMeshes,
    },
    /// The building's structure failed: no meshes, the cursor advances.
    NoStructure,
    /// The building was removed before its meshes landed: nothing lands, the cursor advances.
    Cancelled,
}

#[derive(Resource)]
pub struct MeshLanding(pub OrderedLanding<MeshResult>);

#[derive(Resource, Clone, Debug, Default)]
pub struct MeshProgress {
    /// Buildings whose meshes were spawned.
    pub landed: u32,
    /// Mesh results dropped as stale (building gone or structure replaced).
    pub discarded: u32,
    /// Buildings removed before their meshes landed (never counted as landed or discarded).
    pub cancelled: u32,
    /// Building indices the mesh cursor has passed (landed, discarded, structure failed or
    /// cancelled).
    pub drained: u32,
    pub ground: bool,
    /// Time since `ProcessStart` when the cursor passed every building and the ground exists.
    pub meshes_landed_at: Option<Duration>,
    /// Asset ids of every city mesh in the world: building meshes in landing order, plus the
    /// ground. A building mesh leaving the world leaves this set.
    pub mesh_ids: Vec<AssetId<Mesh>>,
}

/// Nothing more will land, nothing failed or was discarded, and every building that was not
/// cancelled has its structure and its meshes. Cancelled buildings never count as landed.
pub fn city_ready(progress: &CityProgress, meshes: &MeshProgress) -> bool {
    city_terminal(progress, meshes)
        && progress.structures_ok()
        && meshes.landed + meshes.cancelled == progress.buildings
}

/// Nothing more will land: structures terminal, every building index passed by the mesh cursor,
/// ground built. True for a failed city too; check `city_ready` for success.
pub fn city_terminal(progress: &CityProgress, meshes: &MeshProgress) -> bool {
    progress.structures_terminal() && meshes.ground && meshes.drained == progress.buildings
}

#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BuildingMeshSystems {
    Request,
    Land,
}

pub struct BuildingMeshPlugin;

impl Plugin for BuildingMeshPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<MeshProgress>()
            .configure_sets(
                Update,
                (
                    CitySystems::Land,
                    BuildingMeshSystems::Request,
                    BuildingMeshSystems::Land,
                )
                    .chain(),
            )
            .add_observer(cancel_building_meshes)
            .add_observer(forget_removed_mesh)
            .add_systems(
                Startup,
                (
                    init_mesh_landing.run_if(resource_exists::<BuildingIndex>),
                    spawn_ground.run_if(resource_exists::<City>),
                )
                    .chain()
                    .after(CitySystems::Spawn),
            )
            .add_systems(
                Update,
                (
                    request_building_meshes.in_set(BuildingMeshSystems::Request),
                    land_building_meshes.in_set(BuildingMeshSystems::Land),
                )
                    .run_if(resource_exists::<MeshLanding>),
            )
            .add_systems(
                Update,
                (
                    request_mesh_rebuilds.in_set(BuildingMeshSystems::Request),
                    despawn_retired_meshes.before(BuildingMeshSystems::Request),
                    // Ordered for the shared assets only: no sync point inside `Land`, whose
                    // commands land in the same flush (`tests/it/cancel.rs`).
                    land_mesh_rebuilds
                        .in_set(BuildingMeshSystems::Land)
                        .after_ignore_deferred(land_building_meshes),
                    land_sync_rebuilds
                        .in_set(BuildingMeshSystems::Land)
                        .after_ignore_deferred(land_mesh_rebuilds),
                ),
            );
    }
}

/// Exclusive, so the landing exists before any later removal looks for it; buildings already gone
/// are cancelled here.
pub(crate) fn init_mesh_landing(world: &mut World) {
    let entities = world.resource::<BuildingIndex>().0.clone();
    let n = u32::try_from(entities.len()).expect("building count fits u32");
    let mut landing = OrderedLanding::new(n);
    for (index, entity) in (0..n).zip(entities) {
        if world.get::<Building>(entity).is_none() {
            landing.insert(index, MeshResult::Cancelled);
        }
    }
    world.insert_resource(MeshLanding(landing));
}

/// A building leaving the world cancels its meshes if they have not landed, replacing a pending
/// result. The structure cursor is cancelled by `Building`'s own `on_remove` hook.
fn cancel_building_meshes(
    remove: On<Remove<Building>>,
    buildings: Query<&Building>,
    landing: Option<ResMut<MeshLanding>>,
) {
    let (Ok(building), Some(mut landing)) = (buildings.get(remove.entity), landing) else {
        return;
    };
    landing.0.replace(building.index, MeshResult::Cancelled);
}

/// A building mesh leaving the world (its building despawned takes it along) leaves the set the
/// render-ready probe waits on, so readiness never waits for a dropped mesh.
fn forget_removed_mesh(
    remove: On<Remove<BuildingMesh>>,
    meshes: Query<&Mesh3d>,
    mut progress: ResMut<MeshProgress>,
) {
    let Ok(mesh) = meshes.get(remove.entity) else {
        return;
    };
    let id = mesh.id();
    progress.mesh_ids.retain(|&m| m != id);
}

fn spawn_ground(
    mut commands: Commands,
    city: Res<City>,
    setup: Res<CitySetup>,
    render: Res<RenderConfig>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut progress: ResMut<MeshProgress>,
) {
    let handle = meshes.add(ground::ground_mesh(&city.layout, &setup.params, &render));
    progress.mesh_ids.push(handle.id());
    commands.spawn((GroundSurface, Mesh3d(handle), Transform::IDENTITY));
    progress.ground = true;
}

fn request_building_meshes(
    mut commands: Commands,
    added: Query<(Entity, &BuildingStructure), Added<BuildingStructure>>,
    failed: Query<&Building, Added<StructureFailed>>,
    mut landing: ResMut<MeshLanding>,
) {
    let pool = AsyncComputeTaskPool::get();
    for (entity, structure) in &added {
        let source = Arc::clone(&structure.0);
        let input = Arc::clone(&source);
        let task = pool.spawn(async move { geometry::building_meshes(&input) });
        commands
            .entity(entity)
            .try_insert(MeshTask { source, task });
    }
    for building in &failed {
        if landing.0.is_open(building.index) {
            landing.0.insert(building.index, MeshResult::NoStructure);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "one system owns polling, re-validation and spawning of building meshes"
)]
fn land_building_meshes(
    mut commands: Commands,
    mut tasks: Query<(Entity, &Building, &mut MeshTask)>,
    structures: Query<&BuildingStructure, With<Building>>,
    mut landing: ResMut<MeshLanding>,
    mut assets: ResMut<Assets<Mesh>>,
    mut progress: ResMut<MeshProgress>,
    city_progress: Option<Res<CityProgress>>,
    start: Res<ProcessStart>,
) {
    for (entity, building, mut mesh_task) in &mut tasks {
        let Some(meshes) = check_ready(&mut mesh_task.task) else {
            continue;
        };
        commands.entity(entity).try_remove::<MeshTask>();
        let source = Arc::clone(&mesh_task.source);
        if landing.0.is_open(building.index) {
            landing.0.insert(
                building.index,
                MeshResult::Built {
                    entity,
                    source,
                    meshes,
                },
            );
        } else {
            // A second result for an index that already landed or is pending.
            warn!("building {}: late mesh result discarded", building.index);
            progress.discarded += 1;
        }
    }
    for (index, result) in landing.0.drain_ready(usize::MAX) {
        progress.drained += 1;
        let (entity, source, meshes) = match result {
            MeshResult::Built {
                entity,
                source,
                meshes,
            } => (entity, source, meshes),
            MeshResult::NoStructure => continue,
            MeshResult::Cancelled => {
                progress.cancelled += 1;
                continue;
            }
        };
        let current = structures.get(entity).ok();
        if !current.is_some_and(|s| Arc::ptr_eq(&s.0, &source)) {
            warn!("building {index}: stale mesh result discarded");
            progress.discarded += 1;
            continue;
        }
        let mut children = Vec::with_capacity(meshes.len());
        for (material, boxes, mesh) in meshes {
            let handle = assets.add(mesh);
            progress.mesh_ids.push(handle.id());
            children.push((BuildingMesh { material, boxes }, Mesh3d(handle)));
        }
        progress.landed += 1;
        commands.queue(move |world: &mut World| spawn_building_meshes(world, entity, children));
    }
    let Some(city_progress) = city_progress else {
        return;
    };
    if progress.meshes_landed_at.is_none() && city_terminal(&city_progress, &progress) {
        let elapsed = start.0.elapsed();
        progress.meshes_landed_at = Some(elapsed);
        // Queued after the mesh spawns, so the counts include their corrections.
        commands.queue(move |world: &mut World| {
            let progress = world.resource::<MeshProgress>();
            info!(
                "city meshes: {} buildings landed, {} discarded, {} cancelled, {} mesh assets, at {:.0} ms",
                progress.landed,
                progress.discarded,
                progress.cancelled,
                progress.mesh_ids.len(),
                elapsed.as_secs_f64() * 1e3
            );
        });
    }
}

/// Whether a building of `blocks` blocks rebuilds on the main thread: model D only, up to
/// `render.sync_rebuild_blocks`.
fn sync_rebuild(config: Option<&DestructionConfig>, render: &RenderConfig, blocks: usize) -> bool {
    config.is_some_and(|c| c.model == DestructionModel::D)
        && blocks <= render.sync_rebuild_blocks as usize
}

/// A damaged building's static blocks changed: rebuild its meshes from them off the main thread.
/// A newer mask replaces the build in flight. Model D buildings up to `sync_rebuild_blocks` are
/// rebuilt in `land_sync_rebuilds` instead.
pub fn request_mesh_rebuilds(
    mut commands: Commands,
    changed: Query<(Entity, &DestructibleStructure, &StaticMask), Changed<StaticMask>>,
    config: Option<Res<DestructionConfig>>,
    render: Res<RenderConfig>,
) {
    let pool = AsyncComputeTaskPool::get();
    for (entity, destructible, mask) in &changed {
        if sync_rebuild(
            config.as_deref(),
            &render,
            destructible.structure.blocks().len(),
        ) {
            continue;
        }
        let structure = Arc::clone(&destructible.structure);
        let mask = Arc::clone(&mask.0);
        let input = Arc::clone(&mask);
        let task = pool.spawn(async move { geometry::building_meshes_masked(&structure, &input) });
        commands
            .entity(entity)
            .try_insert(MeshRebuildTask { mask, task });
    }
}

/// Lands a finished rebuild if its mask is still the building's: replaces the `BuildingMesh`
/// children only (the root also holds its compound children).
pub fn land_mesh_rebuilds(
    mut commands: Commands,
    mut tasks: Query<(Entity, &mut MeshRebuildTask, &StaticMask, Option<&Children>)>,
    old: Query<(), With<BuildingMesh>>,
    mut assets: ResMut<Assets<Mesh>>,
    mut progress: ResMut<MeshProgress>,
) {
    for (entity, mut rebuild, mask, children) in &mut tasks {
        let Some(meshes) = check_ready(&mut rebuild.task) else {
            continue;
        };
        commands.entity(entity).try_remove::<MeshRebuildTask>();
        if !Arc::ptr_eq(&rebuild.mask, &mask.0) {
            continue;
        }
        land_rebuild(
            &mut commands,
            entity,
            children,
            &old,
            meshes,
            &mut assets,
            &mut progress,
        );
    }
}

type MaskChanged<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static DestructibleStructure,
        &'static StaticMask,
        Option<&'static Children>,
    ),
    Changed<StaticMask>,
>;

/// Model D: a changed static mask of a building up to `sync_rebuild_blocks` rebuilds its meshes
/// here, on the main thread, in the update it changed (a build in flight is dropped).
pub fn land_sync_rebuilds(
    mut commands: Commands,
    changed: MaskChanged,
    old: Query<(), With<BuildingMesh>>,
    (config, render): (Option<Res<DestructionConfig>>, Res<RenderConfig>),
    mut assets: ResMut<Assets<Mesh>>,
    mut progress: ResMut<MeshProgress>,
) {
    for (entity, destructible, mask, children) in &changed {
        let structure = &destructible.structure;
        if !sync_rebuild(config.as_deref(), &render, structure.blocks().len()) {
            continue;
        }
        commands.entity(entity).try_remove::<MeshRebuildTask>();
        let meshes = geometry::building_meshes_masked(structure, &mask.0);
        land_rebuild(
            &mut commands,
            entity,
            children,
            &old,
            meshes,
            &mut assets,
            &mut progress,
        );
    }
}

/// Frames an old building mesh is drawn from the update its replacement spawned in, that one
/// included (render law, not tuning). The replacement gets its material one update later
/// (`render::attach_materials` reads `Added<BuildingMesh>` before the landing's flush), so it is
/// first drawn in the next frame; the old one covers the landing frame only.
const RETIRED_MESH_FRAMES: u8 = 1;

/// An old building mesh that its replacement is about to cover: the frames it is still drawn.
#[derive(Component)]
pub struct RetiredMesh(u8);

/// Runs before the landing: a mesh retired in an earlier update has been drawn once per update
/// since; it goes once it was drawn `RETIRED_MESH_FRAMES` frames.
fn despawn_retired_meshes(mut commands: Commands, mut retired: Query<(Entity, &mut RetiredMesh)>) {
    for (entity, mut left) in &mut retired {
        left.0 = left.0.saturating_sub(1);
        if left.0 == 0 {
            commands.entity(entity).try_despawn();
        }
    }
}

/// Replaces the `BuildingMesh` children of `entity` by `meshes` (in the command flush; nothing
/// lands on an entity removed earlier in it).
fn land_rebuild(
    commands: &mut Commands,
    entity: Entity,
    children: Option<&Children>,
    old: &Query<(), With<BuildingMesh>>,
    meshes: MaterialMeshes,
    assets: &mut Assets<Mesh>,
    progress: &mut MeshProgress,
) {
    // The old meshes stay drawn until the new ones are (`RETIRED_MESH_FRAMES`): replacing them in
    // one flush blinked the whole building for a frame.
    for child in children.into_iter().flatten() {
        if old.contains(*child) {
            commands
                .entity(*child)
                .try_remove::<BuildingMesh>()
                .try_insert(RetiredMesh(RETIRED_MESH_FRAMES));
        }
    }
    let mut spawned = Vec::with_capacity(meshes.len());
    for (material, boxes, mesh) in meshes {
        let handle = assets.add(mesh);
        progress.mesh_ids.push(handle.id());
        spawned.push((BuildingMesh { material, boxes }, Mesh3d(handle)));
    }
    commands.queue(move |world: &mut World| {
        if world.get_entity(entity).is_err() {
            let mut progress = world.resource_mut::<MeshProgress>();
            progress
                .mesh_ids
                .retain(|id| !spawned.iter().any(|(_, mesh)| mesh.id() == *id));
            return;
        }
        for (mesh, handle) in spawned {
            world.spawn((mesh, handle, Transform::IDENTITY, ChildOf(entity)));
        }
    });
}

/// Runs in the command flush. A building removed earlier in the same flush gets no meshes: its
/// mesh ids leave the readiness set and it counts as cancelled instead of landed.
fn spawn_building_meshes(
    world: &mut World,
    building: Entity,
    children: Vec<(BuildingMesh, Mesh3d)>,
) {
    if world.get::<Building>(building).is_none() {
        let mut progress = world.resource_mut::<MeshProgress>();
        progress
            .mesh_ids
            .retain(|id| !children.iter().any(|(_, mesh)| mesh.id() == *id));
        progress.landed -= 1;
        progress.cancelled += 1;
        return;
    }
    for (mesh, handle) in children {
        world.spawn((mesh, handle, Transform::IDENTITY, ChildOf(building)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AppMode;
    use crate::city::tests::{Gate, wait_finished};
    use crate::config::{ASSETS_ROOT, Cli, GameSetup};
    use bevy::asset::AssetPlugin;
    use bevy::mesh::MeshPlugin;
    use citygen::{BuildingKind, Vec2};
    use std::path::Path;
    use std::time::Instant;

    fn structure() -> Arc<Structure> {
        let setup = GameSetup::load(AppMode::Headless, Path::new(ASSETS_ROOT), &Cli::default())
            .expect("GATE BROKEN: shipped config must load");
        let building = citygen::Building {
            lot: 0,
            center: Vec2::new(10.0, 20.0),
            axis: Vec2::new(1.0, 0.0),
            half_extents: Vec2::new(8.2, 4.2),
            height: 7.2,
            floors: 2,
            floor_height: 3.6,
            kind: BuildingKind::Generic,
            upper_tiers: Vec::new(),
        };
        Arc::new(
            structure::generate(&building, &setup.structure)
                .expect("GATE BROKEN: fixture building must generate"),
        )
    }

    /// App with only the mesh landing system and a one-building cursor.
    fn landing_app() -> App {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default(), MeshPlugin))
            .init_resource::<MeshProgress>()
            .insert_resource(ProcessStart(Instant::now()))
            .insert_resource(MeshLanding(OrderedLanding::new(1)))
            .add_systems(Update, land_building_meshes);
        app
    }

    /// A mesh task that has already completed (waited for, not timed).
    fn finished_task(source: &Arc<Structure>) -> Task<MaterialMeshes> {
        let input = Arc::clone(source);
        let task =
            AsyncComputeTaskPool::get().spawn(async move { geometry::building_meshes(&input) });
        while !task.is_finished() {
            std::thread::yield_now();
        }
        task
    }

    fn mesh_count(app: &mut App) -> usize {
        app.world_mut()
            .query::<&BuildingMesh>()
            .iter(app.world())
            .count()
    }

    fn run_with_task_source(task_source: &Arc<Structure>, building_source: &Arc<Structure>) -> App {
        let mut app = landing_app();
        let task = finished_task(task_source);
        app.world_mut().spawn((
            Building { index: 0 },
            BuildingStructure(Arc::clone(building_source)),
            MeshTask {
                source: Arc::clone(task_source),
                task,
            },
        ));
        app.update();
        app
    }

    #[test]
    fn current_mesh_result_lands() {
        let a = structure();
        let mut app = run_with_task_source(&a, &a);
        assert!(
            mesh_count(&mut app) > 0,
            "control: a current result must spawn meshes"
        );
        let progress = app.world().resource::<MeshProgress>();
        assert_eq!(
            (progress.landed, progress.discarded, progress.drained),
            (1, 0, 1)
        );
    }

    #[test]
    fn stale_mesh_result_is_discarded() {
        let (a, b) = (structure(), structure());
        assert!(!Arc::ptr_eq(&a, &b));
        let mut app = run_with_task_source(&b, &a);
        assert_eq!(
            mesh_count(&mut app),
            0,
            "a result for a replaced structure must not land"
        );
        let progress = app.world().resource::<MeshProgress>();
        assert_eq!(
            (progress.landed, progress.discarded, progress.drained),
            (0, 1, 1)
        );
    }

    #[test]
    fn result_for_despawned_building_is_discarded() {
        let a = structure();
        let mut app = landing_app();
        let entity = app
            .world_mut()
            .spawn((Building { index: 0 }, BuildingStructure(Arc::clone(&a))))
            .id();
        let meshes = geometry::building_meshes(&a);
        app.world_mut().resource_mut::<MeshLanding>().0.insert(
            0,
            MeshResult::Built {
                entity,
                source: Arc::clone(&a),
                meshes,
            },
        );
        app.world_mut().despawn(entity);
        app.update();
        assert_eq!(mesh_count(&mut app), 0);
        let progress = app.world().resource::<MeshProgress>();
        assert_eq!(
            (progress.landed, progress.discarded, progress.drained),
            (0, 1, 1)
        );
    }

    /// Building indices in the order their meshes were spawned (one entry per building).
    #[derive(Resource, Default)]
    struct Applied(Vec<u32>);

    fn record_applied(
        add: On<Add<BuildingMesh>>,
        parents: Query<&ChildOf>,
        buildings: Query<&Building>,
        mut applied: ResMut<Applied>,
    ) {
        let parent = parents
            .get(add.entity)
            .expect("a mesh has a parent")
            .parent();
        let index = buildings
            .get(parent)
            .expect("the parent is a building")
            .index;
        if applied.0.last() != Some(&index) {
            applied.0.push(index);
        }
    }

    /// `land_building_meshes` plus the cancel observer over `n` buildings with landed structures
    /// and gated mesh tasks.
    fn gated_mesh_app(n: u32) -> (App, Vec<Entity>, Vec<Gate>) {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default(), MeshPlugin))
            .init_resource::<MeshProgress>()
            .init_resource::<Applied>()
            .insert_resource(ProcessStart(Instant::now()))
            .insert_resource(MeshLanding(OrderedLanding::new(n)))
            .add_observer(record_applied)
            .add_observer(cancel_building_meshes)
            .add_systems(Update, land_building_meshes);
        let gates: Vec<Gate> = (0..n).map(|_| Gate::default()).collect();
        let entities = (0..n)
            .map(|index| {
                let source = structure();
                let task = gates[index as usize].task(geometry::building_meshes(&source));
                app.world_mut()
                    .spawn((
                        Building { index },
                        BuildingStructure(Arc::clone(&source)),
                        MeshTask { source, task },
                    ))
                    .id()
            })
            .collect();
        (app, entities, gates)
    }

    fn release(app: &mut App, entities: &[Entity], gates: &[Gate], indices: &[usize]) {
        for &i in indices {
            gates[i].open();
        }
        let released: Vec<Entity> = indices.iter().map(|&i| entities[i]).collect();
        wait_finished(app, &released, |world, e| {
            world
                .get::<MeshTask>(e)
                .is_some_and(|t| t.task.is_finished())
        });
    }

    #[test]
    fn meshes_spawn_in_index_order_whatever_finishes_first() {
        let (mut app, entities, gates) = gated_mesh_app(3);
        release(&mut app, &entities, &gates, &[2, 1]);
        app.update();
        assert_eq!(
            mesh_count(&mut app),
            0,
            "index 0 is in flight: nothing spawns"
        );
        release(&mut app, &entities, &gates, &[0]);
        app.update();
        assert_eq!(app.world().resource::<Applied>().0, vec![0, 1, 2]);
        let progress = app.world().resource::<MeshProgress>();
        assert_eq!(
            (progress.landed, progress.cancelled, progress.drained),
            (3, 0, 3)
        );
    }

    #[test]
    fn removed_buildings_cancel_meshes_and_the_cursor_drains() {
        let (mut app, entities, gates) = gated_mesh_app(4);
        release(&mut app, &entities, &gates, &[1, 2]);
        app.update();
        assert_eq!(mesh_count(&mut app), 0);
        // Index 0 is in flight; index 1 has a pending result behind it.
        assert!(app.world_mut().despawn(entities[0]));
        assert!(app.world_mut().despawn(entities[1]));
        app.update();
        assert_eq!(app.world().resource::<Applied>().0, vec![2]);
        let progress = app.world().resource::<MeshProgress>();
        assert_eq!(
            (
                progress.landed,
                progress.cancelled,
                progress.discarded,
                progress.drained
            ),
            (1, 2, 0, 3)
        );
        // Index 3 never finished: removing its building is the only way its cursor slot ends.
        assert!(app.world_mut().despawn(entities[3]));
        app.update();
        let progress = app.world().resource::<MeshProgress>();
        assert_eq!(
            (progress.landed, progress.cancelled, progress.drained),
            (1, 3, 4)
        );
    }

    #[test]
    fn mesh_landing_starts_with_buildings_already_gone_cancelled() {
        let mut world = World::new();
        let alive = world.spawn(Building { index: 0 }).id();
        let gone = world.spawn(Building { index: 1 }).id();
        assert!(world.despawn(gone));
        world.insert_resource(BuildingIndex(vec![alive, gone]));
        init_mesh_landing(&mut world);
        let landing = &world.resource::<MeshLanding>().0;
        assert!(landing.is_open(0) && !landing.is_open(1));
    }

    #[test]
    fn cancelled_buildings_neither_land_nor_block_readiness() {
        let progress = CityProgress {
            buildings: 3,
            landed: 2,
            cancelled: 1,
            ..default()
        };
        let mut meshes = MeshProgress {
            landed: 1,
            cancelled: 2,
            drained: 3,
            ground: true,
            ..default()
        };
        assert!(city_terminal(&progress, &meshes) && city_ready(&progress, &meshes));
        meshes.cancelled = 1;
        meshes.discarded = 1;
        assert!(city_terminal(&progress, &meshes) && !city_ready(&progress, &meshes));
        let failed = CityProgress {
            failed: 1,
            cancelled: 0,
            ..progress
        };
        let meshes = MeshProgress {
            landed: 2,
            cancelled: 0,
            discarded: 0,
            ..meshes
        };
        assert!(city_terminal(&failed, &meshes) && !city_ready(&failed, &meshes));
    }
}
