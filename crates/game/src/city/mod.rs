//! City state: the citygen layout of the session seed, one `Building` entity per citygen building
//! and its block structure, built on `AsyncComputeTaskPool` and landed in building-index order.

pub mod landing;

use crate::ProcessStart;
use bevy::ecs::lifecycle::HookContext;
use bevy::ecs::world::DeferredWorld;
use bevy::prelude::*;
use bevy::tasks::{AsyncComputeTaskPool, Task, futures::check_ready};
use citygen::{CityLayout, CityParams};
use landing::OrderedLanding;
use std::sync::Arc;
use std::time::Duration;
use structure::{Structure, StructureConfig, StructureError};

/// Inputs of the city: seed and validated generator configs.
#[derive(Resource, Clone)]
pub struct CitySetup {
    pub seed: u64,
    pub params: Arc<CityParams>,
    pub structure: Arc<StructureConfig>,
}

/// The generated layout (inserted by `spawn_city`).
#[derive(Resource, Clone)]
pub struct City {
    pub seed: u64,
    pub layout: Arc<CityLayout>,
}

#[derive(Resource, Clone, Debug, Default)]
pub struct CityProgress {
    pub buildings: u32,
    pub landed: u32,
    pub failed: u32,
    /// Buildings removed before their structure landed (never counted as landed or failed).
    pub cancelled: u32,
    /// Sum of block counts of landed structures.
    pub blocks: u64,
    /// Time since `ProcessStart` when every structure result had landed.
    pub structures_landed_at: Option<Duration>,
}

impl CityProgress {
    /// Every building has a structure outcome (landed, failed or cancelled).
    pub fn structures_terminal(&self) -> bool {
        self.landed + self.failed + self.cancelled == self.buildings
    }

    /// Every building has a structure and none failed.
    pub fn structures_ok(&self) -> bool {
        self.structures_terminal() && self.failed == 0
    }
}

pub type StructureResult = Result<Structure, StructureError>;

/// What lands for one building index.
#[derive(Debug)]
pub enum StructureSlot {
    Generated(StructureResult),
    /// The building was removed before its structure landed: the cursor advances, nothing lands.
    Cancelled,
}

#[derive(Resource, Debug)]
pub struct StructureLanding(pub OrderedLanding<StructureSlot>);

/// `index` → entity, filled at spawn in index order.
#[derive(Resource, Clone, Debug, Default)]
pub struct BuildingIndex(pub Vec<Entity>);

/// One citygen building; `index` is its position in `CityLayout::buildings`.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
#[require(Transform, Visibility)]
#[component(on_remove = cancel_structure)]
pub struct Building {
    pub index: u32,
}

/// A building leaving the world (removal or despawn) cancels its structure if it has not landed,
/// replacing a pending result, so the cursor never waits on an index that has no producer left.
fn cancel_structure(mut world: DeferredWorld, ctx: HookContext) {
    let Some(index) = world.get::<Building>(ctx.entity).map(|b| b.index) else {
        return;
    };
    if let Some(mut landing) = world.get_resource_mut::<StructureLanding>() {
        landing.0.replace(index, StructureSlot::Cancelled);
    }
}

#[derive(Component)]
pub struct StructureTask(pub Task<StructureResult>);

#[derive(Component, Clone, Debug)]
pub struct BuildingStructure(pub Arc<Structure>);

#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockCount(pub u32);

#[derive(Component, Clone, Debug)]
pub struct StructureFailed(pub StructureError);

#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CitySystems {
    /// `Startup`: layout and building entities.
    Spawn,
    /// `Update`: structure results land.
    Land,
}

pub struct CityPlugin;

impl Plugin for CityPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Startup, spawn_city.in_set(CitySystems::Spawn))
            .add_systems(
                Update,
                land_structures
                    .in_set(CitySystems::Land)
                    .run_if(resource_exists::<StructureLanding>),
            );
    }
}

pub(crate) fn spawn_city(mut commands: Commands, setup: Res<CitySetup>) {
    let seed = setup.seed;
    let layout = citygen::generate(seed, &setup.params).unwrap_or_else(|e| {
        error!("city seed {seed}: generation failed: {e}");
        panic!("city seed {seed}: generation failed: {e}");
    });
    let n = u32::try_from(layout.buildings.len())
        .unwrap_or_else(|_| panic!("city seed {seed}: building count exceeds u32"));
    let pool = AsyncComputeTaskPool::get();
    let mut entities = Vec::with_capacity(layout.buildings.len());
    for (index, b) in (0..n).zip(&layout.buildings) {
        let building = b.clone();
        let config = Arc::clone(&setup.structure);
        let task = pool.spawn(async move { structure::generate(&building, &config) });
        entities.push(
            commands
                .spawn((Building { index }, StructureTask(task)))
                .id(),
        );
    }
    info!("city seed {seed}: {n} buildings");
    commands.insert_resource(BuildingIndex(entities));
    commands.insert_resource(StructureLanding(OrderedLanding::new(n)));
    commands.insert_resource(CityProgress {
        buildings: n,
        ..default()
    });
    commands.insert_resource(City {
        seed,
        layout: Arc::new(layout),
    });
}

fn land_structures(
    mut commands: Commands,
    mut tasks: Query<(Entity, &Building, &mut StructureTask)>,
    mut landing: ResMut<StructureLanding>,
    index: Res<BuildingIndex>,
    mut progress: ResMut<CityProgress>,
    city: Res<City>,
    start: Res<ProcessStart>,
) {
    for (entity, building, mut task) in &mut tasks {
        if let Some(result) = check_ready(&mut task.0) {
            landing
                .0
                .insert(building.index, StructureSlot::Generated(result));
            commands.entity(entity).try_remove::<StructureTask>();
        }
    }
    let seed = city.seed;
    for (i, slot) in landing.0.drain_ready(usize::MAX) {
        let entity = index.0[i as usize];
        let result = match slot {
            StructureSlot::Generated(result) => result,
            StructureSlot::Cancelled => {
                progress.cancelled += 1;
                continue;
            }
        };
        match result {
            Ok(s) => {
                let blocks = u32::try_from(s.blocks().len()).unwrap_or_else(|_| {
                    panic!("seed {seed} building {i}: block count exceeds u32")
                });
                let frame = *s.frame();
                commands.entity(entity).try_insert((
                    Transform::from_translation(frame.translation).with_rotation(frame.rotation),
                    BuildingStructure(Arc::new(s)),
                    BlockCount(blocks),
                ));
                progress.landed += 1;
                progress.blocks += u64::from(blocks);
            }
            Err(e) => {
                error!("seed {seed} building {i}: {e}");
                commands.entity(entity).try_insert(StructureFailed(e));
                progress.failed += 1;
            }
        }
    }
    if progress.structures_landed_at.is_none() && progress.structures_terminal() {
        let elapsed = start.0.elapsed();
        progress.structures_landed_at = Some(elapsed);
        info!(
            "city seed {seed}: {} structures, {} blocks, {} failed, {} cancelled, landed at {:.0} ms",
            progress.landed,
            progress.blocks,
            progress.failed,
            progress.cancelled,
            elapsed.as_secs_f64() * 1e3
        );
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::AppMode;
    use crate::config::{ASSETS_ROOT, Cli, GameSetup};
    use bevy::tasks::futures_lite::future::yield_now;
    use citygen::{BuildingKind, Vec2};
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;

    /// Wall-clock cap for a released task to finish (harness bound).
    const TASK_CAP: Duration = Duration::from_secs(30);

    /// Completion of a task the test controls: the task returns only once its gate is opened.
    #[derive(Clone, Default)]
    pub(crate) struct Gate(Arc<AtomicBool>);

    impl Gate {
        pub(crate) fn task<T: Send + 'static>(&self, value: T) -> Task<T> {
            let open = Arc::clone(&self.0);
            AsyncComputeTaskPool::get().spawn(async move {
                while !open.load(Ordering::Acquire) {
                    yield_now().await;
                }
                value
            })
        }

        pub(crate) fn open(&self) {
            self.0.store(true, Ordering::Release);
        }
    }

    /// Waits until `finished(world, entity)` holds for each of `entities`.
    pub(crate) fn wait_finished(
        app: &App,
        entities: &[Entity],
        finished: impl Fn(&World, Entity) -> bool,
    ) {
        let start = Instant::now();
        while !entities.iter().all(|&e| finished(app.world(), e)) {
            assert!(
                start.elapsed() < TASK_CAP,
                "GATE BROKEN: released task never finished"
            );
            std::thread::yield_now();
        }
    }

    pub(crate) fn fixture_setup() -> GameSetup {
        GameSetup::load(AppMode::Headless, Path::new(ASSETS_ROOT), &Cli::default())
            .expect("GATE BROKEN: shipped config must load")
    }

    pub(crate) fn fixture_structure(setup: &GameSetup) -> Structure {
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
        structure::generate(&building, &setup.structure)
            .expect("GATE BROKEN: fixture building must generate")
    }

    /// Building indices in the order their structures were applied.
    #[derive(Resource, Default)]
    struct Applied(Vec<u32>);

    fn record_applied(
        add: On<Add<BlockCount>>,
        buildings: Query<&Building>,
        mut applied: ResMut<Applied>,
    ) {
        applied.0.push(
            buildings
                .get(add.entity)
                .expect("applied to a building")
                .index,
        );
    }

    /// `land_structures` alone over `n` buildings, each with a gated structure task.
    fn structure_app(n: u32) -> (App, Vec<Entity>, Vec<Gate>) {
        let setup = fixture_setup();
        let layout = citygen::generate(setup.seed, &setup.city).expect("GATE BROKEN: citygen");
        let structure = fixture_structure(&setup);
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Applied>()
            .insert_resource(ProcessStart(Instant::now()))
            .insert_resource(City {
                seed: setup.seed,
                layout: Arc::new(layout),
            })
            .insert_resource(StructureLanding(OrderedLanding::new(n)))
            .insert_resource(CityProgress {
                buildings: n,
                ..default()
            })
            .add_observer(record_applied)
            .add_systems(Update, land_structures);
        let gates: Vec<Gate> = (0..n).map(|_| Gate::default()).collect();
        let entities: Vec<Entity> = (0..n)
            .map(|index| {
                let task = gates[index as usize].task(Ok(structure.clone()));
                app.world_mut()
                    .spawn((Building { index }, StructureTask(task)))
                    .id()
            })
            .collect();
        app.insert_resource(BuildingIndex(entities.clone()));
        (app, entities, gates)
    }

    fn release(app: &mut App, entities: &[Entity], gates: &[Gate], indices: &[usize]) {
        for &i in indices {
            gates[i].open();
        }
        let released: Vec<Entity> = indices.iter().map(|&i| entities[i]).collect();
        wait_finished(app, &released, |world, e| {
            world
                .get::<StructureTask>(e)
                .is_some_and(|t| t.0.is_finished())
        });
    }

    fn applied(app: &App) -> Vec<u32> {
        app.world().resource::<Applied>().0.clone()
    }

    #[test]
    fn structures_apply_in_index_order_whatever_finishes_first() {
        let (mut app, entities, gates) = structure_app(3);
        release(&mut app, &entities, &gates, &[2, 1]);
        app.update();
        assert_eq!(
            applied(&app),
            Vec::<u32>::new(),
            "index 0 is in flight: nothing applies"
        );
        release(&mut app, &entities, &gates, &[0]);
        app.update();
        assert_eq!(applied(&app), vec![0, 1, 2]);
        let progress = app.world().resource::<CityProgress>();
        assert_eq!((progress.landed, progress.cancelled), (3, 0));
        assert!(progress.structures_ok());
    }

    #[test]
    fn removed_buildings_cancel_and_the_cursor_drains() {
        let (mut app, entities, gates) = structure_app(4);
        release(&mut app, &entities, &gates, &[1, 2]);
        app.update();
        assert_eq!(applied(&app), Vec::<u32>::new());
        // Index 0 is still in flight; index 1 has a pending result behind it.
        assert!(app.world_mut().despawn(entities[0]));
        assert!(app.world_mut().despawn(entities[1]));
        app.update();
        assert_eq!(
            applied(&app),
            vec![2],
            "the cursor passes both cancelled indices"
        );
        let progress = app.world().resource::<CityProgress>();
        assert_eq!((progress.landed, progress.cancelled), (1, 2));
        assert!(
            !progress.structures_terminal(),
            "index 3 is still in flight"
        );
        release(&mut app, &entities, &gates, &[3]);
        app.update();
        assert_eq!(applied(&app), vec![2, 3]);
        let progress = app.world().resource::<CityProgress>();
        assert_eq!(
            (progress.landed, progress.failed, progress.cancelled),
            (2, 0, 2)
        );
        assert!(progress.structures_ok());
        // A building removed after its structure landed changes nothing.
        assert!(app.world_mut().despawn(entities[2]));
        app.update();
        assert_eq!(app.world().resource::<CityProgress>().cancelled, 2);
    }
}
