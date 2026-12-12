//! A building removed while its structure is still in flight is cancelled through the whole
//! pipeline: both cursors pass its index and every other building of the shipped seed lands.
//! The removed building's task never completes, so the case is forced by construction.
//! A building removed after its meshes landed leaves the render-readiness set, and the armed
//! performance probe waits on the shrunk set. A building removed in the same command flush that
//! spawns its meshes leaves no mesh behind.

use crate::common;

use bevy::prelude::*;
use bevy::tasks::AsyncComputeTaskPool;
use common::{c_setup, run_until_ready};
use game::building_mesh::{
    BuildingMesh, BuildingMeshSystems, GroundSurface, MeshProgress, MeshTask,
};
use game::city::{
    BlockCount, Building, BuildingIndex, CityProgress, CitySystems, StructureResult, StructureTask,
};
use game::perf::RenderProbe;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

#[test]
fn building_removed_in_flight_is_cancelled_and_the_city_lands() {
    let setup = c_setup();
    let seed = setup.seed;
    let mut app = game::build_app(setup);
    app.add_systems(
        Startup,
        (|world: &mut World| {
            let entity = world.resource::<BuildingIndex>().0[0];
            let never = AsyncComputeTaskPool::get()
                .spawn(async { std::future::pending::<StructureResult>().await });
            world.entity_mut(entity).insert(StructureTask(never));
            assert!(world.despawn(entity));
        })
        .after(CitySystems::Spawn),
    );
    run_until_ready(&mut app, seed);

    let world = app.world_mut();
    let progress = world.resource::<CityProgress>().clone();
    let meshes = world.resource::<MeshProgress>().clone();
    let buildings = world.query::<&Building>().iter(world).count();
    let with_blocks = world
        .query::<(&Building, &BlockCount)>()
        .iter(world)
        .count();
    let meshed: std::collections::BTreeSet<Entity> = world
        .query_filtered::<&ChildOf, With<BuildingMesh>>()
        .iter(world)
        .map(ChildOf::parent)
        .collect();
    let n = progress.buildings;
    assert!(
        n > 1,
        "GATE BROKEN: seed {seed}: city needs more than one building"
    );
    assert_eq!(
        (progress.landed, progress.failed, progress.cancelled),
        (n - 1, 0, 1),
        "seed {seed}: structure outcomes"
    );
    assert_eq!(
        (
            meshes.landed,
            meshes.discarded,
            meshes.cancelled,
            meshes.drained
        ),
        (n - 1, 0, 1, n),
        "seed {seed}: mesh outcomes"
    );
    assert_eq!(buildings as u32, n - 1, "seed {seed}: surviving buildings");
    assert_eq!(
        with_blocks as u32,
        n - 1,
        "seed {seed}: survivors with a structure"
    );
    assert_eq!(
        meshed.len() as u32,
        n - 1,
        "seed {seed}: survivors with meshes"
    );
}

fn mesh_ids<F: bevy::ecs::query::QueryFilter>(world: &mut World) -> Vec<AssetId<Mesh>> {
    world
        .query_filtered::<&Mesh3d, F>()
        .iter(world)
        .map(|m| m.id())
        .collect()
}

#[test]
fn building_removed_after_its_meshes_landed_leaves_the_readiness_set() {
    let setup = c_setup();
    let seed = setup.seed;
    let mut app = game::build_app(setup);
    run_until_ready(&mut app, seed);

    let world = app.world_mut();
    let before = world.resource::<MeshProgress>().mesh_ids.clone();
    let ground = mesh_ids::<With<GroundSurface>>(world);
    assert_eq!(ground.len(), 1, "GATE BROKEN: seed {seed}: one ground mesh");
    let removed_building = world.resource::<BuildingIndex>().0[0];
    let removed: Vec<AssetId<Mesh>> = world
        .query_filtered::<(&Mesh3d, &ChildOf), With<BuildingMesh>>()
        .iter(world)
        .filter(|(_, parent)| parent.parent() == removed_building)
        .map(|(m, _)| m.id())
        .collect();
    assert!(
        !removed.is_empty(),
        "GATE BROKEN: seed {seed}: building 0 has no meshes to remove"
    );
    assert!(
        removed.iter().all(|id| before.contains(id)),
        "GATE BROKEN: seed {seed}: building 0 meshes missing from the readiness set"
    );

    assert!(world.despawn(removed_building));
    app.update();

    let world = app.world_mut();
    let after = world.resource::<MeshProgress>().mesh_ids.clone();
    let survivors = mesh_ids::<With<BuildingMesh>>(world);
    assert!(
        !survivors.is_empty(),
        "GATE BROKEN: seed {seed}: no surviving building meshes"
    );
    let expected: Vec<AssetId<Mesh>> = before
        .iter()
        .copied()
        .filter(|id| !removed.contains(id))
        .collect();
    assert_eq!(
        after, expected,
        "seed {seed}: the set loses exactly the removed building's meshes, order kept"
    );
    assert!(after.len() < before.len(), "seed {seed}: the set shrinks");
    assert!(after.contains(&ground[0]), "seed {seed}: ground stays");
    let mut live: Vec<AssetId<Mesh>> = survivors.into_iter().chain(ground).collect();
    let mut set = after.clone();
    live.sort_unstable();
    set.sort_unstable();
    assert_eq!(
        set, live,
        "seed {seed}: the set is exactly the ground and the surviving buildings' meshes"
    );
}

#[test]
fn armed_probe_follows_a_building_removed_before_render_ready() {
    let setup = c_setup();
    let seed = setup.seed;
    let mut app = game::build_app(setup);
    app.add_plugins(game::perf::PerfPlugin);
    run_until_ready(&mut app, seed);

    let probe = app.world().resource::<RenderProbe>().0.clone();
    let expected = || probe.expected.lock().expect("probe lock").clone();
    let before = app.world().resource::<MeshProgress>().mesh_ids.clone();
    assert_eq!(
        expected(),
        Some(before.clone()),
        "GATE BROKEN: seed {seed}: probe not armed with the city's meshes at city-ready"
    );
    assert!(
        !probe.ready.load(Ordering::Acquire),
        "GATE BROKEN: seed {seed}: headless probe already render-ready"
    );

    let removed_building = app.world().resource::<BuildingIndex>().0[0];
    assert!(app.world_mut().despawn(removed_building));
    app.update();

    let after = app.world().resource::<MeshProgress>().mesh_ids.clone();
    assert!(
        after.len() < before.len(),
        "GATE BROKEN: seed {seed}: removing building 0 did not shrink the set"
    );
    assert_eq!(
        expected(),
        Some(after),
        "seed {seed}: the armed probe waits on the shrunk set"
    );
}

#[derive(Resource, Default)]
struct SameFlushRemoval {
    entity: Option<Entity>,
    /// `MeshProgress::landed` when the trigger queued the despawn.
    landed_at_trigger: u32,
    /// Seen right after Land in the removal frame, before the flush.
    after_land: Option<AfterLand>,
}

struct AfterLand {
    building_alive: bool,
    landed: u32,
}

/// Wall-clock cap of the wait for building 0's mesh task (harness bound, not tuning).
const MESH_TASK_CAP: Duration = Duration::from_secs(60);

/// Building 0's despawn is queued by a system ordered before `BuildingMeshSystems::Land` without a
/// sync point, in the first frame its mesh task exists. That system waits for the task to finish,
/// so Land lands its meshes in the same frame and both commands are applied in one flush, the
/// despawn first. Forced by construction: the task pool cannot finish the task between the two
/// systems, because it is finished before the trigger returns. A probe right after Land, also
/// without a sync point, witnesses that Land saw building 0 alive and landed it, so a sync point
/// added between the trigger and Land fails the test instead of letting it pass vacuously.
#[test]
fn building_removed_in_the_flush_that_spawns_its_meshes_leaves_no_mesh() {
    let setup = c_setup();
    let seed = setup.seed;
    let mut app = game::build_app(setup);
    app.init_resource::<SameFlushRemoval>().add_systems(
        Update,
        (|mut commands: Commands,
          mut removed: ResMut<SameFlushRemoval>,
          progress: Res<MeshProgress>,
          tasks: Query<(Entity, &Building, &MeshTask)>| {
            if removed.entity.is_some() {
                return;
            }
            for (entity, building, mesh_task) in &tasks {
                if building.index != 0 {
                    continue;
                }
                let start = Instant::now();
                while !mesh_task.task.is_finished() {
                    assert!(
                        start.elapsed() < MESH_TASK_CAP,
                        "GATE BROKEN: building 0 mesh task never finished"
                    );
                    std::thread::yield_now();
                }
                commands.entity(entity).despawn();
                removed.entity = Some(entity);
                removed.landed_at_trigger = progress.landed;
            }
        })
        .after(BuildingMeshSystems::Request)
        .before_ignore_deferred(BuildingMeshSystems::Land),
    );
    app.add_systems(
        Update,
        (|mut removed: ResMut<SameFlushRemoval>,
          progress: Res<MeshProgress>,
          buildings: Query<(), With<Building>>| {
            let Some(entity) = removed.entity else {
                return;
            };
            if removed.after_land.is_none() {
                removed.after_land = Some(AfterLand {
                    building_alive: buildings.contains(entity),
                    landed: progress.landed,
                });
            }
        })
        .after_ignore_deferred(BuildingMeshSystems::Land),
    );
    run_until_ready(&mut app, seed);
    app.update();

    let world = app.world_mut();
    let removal = world.resource::<SameFlushRemoval>();
    let removed = removal
        .entity
        .expect("GATE BROKEN: building 0 never got a mesh task");
    let after_land = removal
        .after_land
        .as_ref()
        .expect("GATE BROKEN: the probe after Land never ran in the removal frame");
    assert!(
        after_land.building_alive,
        "GATE BROKEN: building 0's despawn was applied before Land, no same-flush case"
    );
    // Index 0 drains first, so any landing in the removal frame is building 0's.
    assert!(
        after_land.landed > removal.landed_at_trigger,
        "GATE BROKEN: Land did not land building 0 in the removal frame"
    );
    assert!(
        world.get_entity(removed).is_err(),
        "GATE BROKEN: building 0 survived"
    );
    let mut set = world.resource::<MeshProgress>().mesh_ids.clone();
    let mut live = mesh_ids::<With<GroundSurface>>(world);
    let parents: Vec<(AssetId<Mesh>, Option<Entity>)> = world
        .query_filtered::<(&Mesh3d, Option<&ChildOf>), With<BuildingMesh>>()
        .iter(world)
        .map(|(m, c)| (m.id(), c.map(ChildOf::parent)))
        .collect();
    let mut orphans = 0;
    for (id, parent) in parents {
        match parent {
            Some(p) if world.get::<Building>(p).is_some() => live.push(id),
            _ => orphans += 1,
        }
    }
    assert_eq!(
        orphans, 0,
        "seed {seed}: building meshes without a live building"
    );
    set.sort_unstable();
    live.sort_unstable();
    assert_eq!(
        set, live,
        "seed {seed}: the set is exactly the ground and the live buildings' meshes"
    );
    let n = world.resource::<CityProgress>().buildings;
    let meshes = world.resource::<MeshProgress>();
    assert_eq!(
        (meshes.landed, meshes.cancelled, meshes.drained),
        (n - 1, 1, n),
        "seed {seed}: the removed building counts as cancelled, not landed"
    );
}
