//! Retired building mesh probe (TASK-029), release, `#[ignore]`, needs a GPU adapter: a t6x1x1
//! tower drawn by the game's `BuildingMeshPlugin` and `CityRenderPlugin` into an image target. Its
//! static mask changes twice (model D sync rebuild): once with the old meshes despawned in the
//! landing flush (the behaviour before `RetiredMesh`), once with the shipped `RetiredMesh` rule.
//! Per frame around each landing: the share of pixels that differ from the clear colour in a
//! screenshot of that frame, and at the end of the update the retired meshes alive, the building
//! meshes alive and how many of those have their material.
//!
//! Run: `cargo test -p game --release --test probes mesh_retire_probe:: -- --ignored --nocapture
//! --test-threads 1`, extract `grep -o "PROBE .*"`.

use crate::common::model_c::tower;
use crate::common::shipped_setup;
use bevy::camera::RenderTarget;
use bevy::image::Image;
use bevy::prelude::*;
use bevy::render::render_resource::TextureFormat;
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured};
use bevy::window::ExitCondition;
use game::building_mesh::{BuildingMesh, BuildingMeshPlugin, BuildingMeshSystems, RetiredMesh};
use game::destruction::{DestructibleStructure, DestructionModel, StaticMask};
use game::render::CityRenderPlugin;
use std::sync::{Arc, Mutex};

#[derive(Resource, Default)]
struct Frame(u64);

/// Despawn the retired meshes in the landing flush.
#[derive(Resource)]
struct SameFlush(bool);

#[derive(Resource, Clone, Default)]
struct Shots(Arc<Mutex<Vec<(u64, f32)>>>);

#[derive(Resource)]
struct Target(Handle<Image>);

/// Per update: frame, retired meshes, building meshes, building meshes with a material.
#[derive(Resource, Default)]
struct Alive(Vec<(u64, usize, usize, usize)>);

fn count_frame(mut f: ResMut<Frame>) {
    f.0 += 1;
}

fn shoot(mut commands: Commands, frame: Res<Frame>, target: Res<Target>, shots: Res<Shots>) {
    let f = frame.0;
    let shots = shots.0.clone();
    commands.spawn(Screenshot::image(target.0.clone())).observe(
        move |c: On<ScreenshotCaptured>| {
            let image: &Image = &c.image;
            let data = image.data.as_ref().expect("screenshot bytes");
            let (pixels, _) = data.as_chunks::<4>();
            let clear = pixels[0];
            let differ = pixels.iter().filter(|&&p| p != clear).count();
            let n = pixels.len();
            shots.lock().unwrap().push((f, differ as f32 / n as f32));
        },
    );
}

fn same_flush(
    mut commands: Commands,
    on: Res<SameFlush>,
    retired: Query<Entity, With<RetiredMesh>>,
) {
    if on.0 {
        for e in &retired {
            commands.entity(e).despawn();
        }
    }
}

fn record(
    frame: Res<Frame>,
    retired: Query<(), With<RetiredMesh>>,
    meshes: Query<Has<MeshMaterial3d<StandardMaterial>>, With<BuildingMesh>>,
    mut alive: ResMut<Alive>,
) {
    let with = meshes.iter().filter(|&m| m).count();
    alive
        .0
        .push((frame.0, retired.iter().count(), meshes.iter().count(), with));
}

#[test]
#[ignore = "probe: needs a GPU, see the module docs"]
fn retire() {
    let mut setup = shipped_setup();
    setup.destruction.model = DestructionModel::D;
    let s = tower(&setup, 6, (1, 1), Vec2::ZERO);
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                close_when_requested: false,
                ..default()
            })
            .disable::<bevy::winit::WinitPlugin>(),
    )
    .insert_resource(setup.render.clone())
    .insert_resource(setup.destruction.clone())
    .add_plugins((BuildingMeshPlugin, CityRenderPlugin))
    .init_resource::<Frame>()
    .init_resource::<Shots>()
    .init_resource::<Alive>()
    .insert_resource(SameFlush(false))
    .add_systems(First, count_frame)
    .add_systems(Update, (shoot, same_flush.after(BuildingMeshSystems::Land)))
    .add_systems(Last, record);
    let image = Image::new_target_texture(256, 256, TextureFormat::Rgba8UnormSrgb, None);
    let handle = app.world_mut().resource_mut::<Assets<Image>>().add(image);
    app.insert_resource(Target(handle.clone()));
    let frame = *s.frame();
    let height = s
        .blocks()
        .iter()
        .map(|b| b.center.y + b.half_extents.y)
        .fold(0.0, f32::max);
    let look = frame.translation + Vec3::Y * height * 0.5;
    app.world_mut().spawn((
        Camera3d::default(),
        RenderTarget::Image(handle.into()),
        Transform::from_translation(look + Vec3::new(0.0, 0.0, 2.0 * height))
            .looking_at(look, Vec3::Y),
    ));
    let n = s.blocks().len();
    let root = app
        .world_mut()
        .spawn((
            DestructibleStructure::new(Arc::clone(&s)),
            StaticMask(Arc::from(vec![true; n])),
            Transform::from_translation(frame.translation).with_rotation(frame.rotation),
            Visibility::default(),
        ))
        .id();
    app.finish();
    app.cleanup();
    // Until the tower is in the last 8 screenshots that came back (pipelines compile first).
    let drawn = |app: &App| {
        let shots = app.world().resource::<Shots>().0.lock().unwrap().clone();
        shots.len() >= 8 && shots[shots.len() - 8..].iter().all(|s| s.1 > 0.0)
    };
    let mut warm = 0;
    while !drawn(&app) {
        app.update();
        warm += 1;
        assert!(warm < 4000, "GATE BROKEN: the tower is never drawn");
    }
    for _ in 0..8 {
        app.update();
    }
    let mut landings = Vec::new();
    for (same, block) in [(true, n / 2), (false, n / 2 + 1)] {
        app.world_mut().resource_mut::<SameFlush>().0 = same;
        let mut mask = app.world().get::<StaticMask>(root).unwrap().0.to_vec();
        mask[block] = false;
        app.world_mut()
            .entity_mut(root)
            .insert(StaticMask(Arc::from(mask)));
        let at = app.world().resource::<Frame>().0 + 1;
        landings.push((same, at));
        for _ in 0..12 {
            app.update();
        }
    }
    app.world_mut().resource_mut::<SameFlush>().0 = false;
    for _ in 0..60 {
        app.update();
    }
    let shots: Vec<(u64, f32)> = app.world().resource::<Shots>().0.lock().unwrap().clone();
    let alive = &app.world().resource::<Alive>().0;
    println!("PROBE retire warm_updates={warm}");
    for (same, at) in landings {
        for f in at - 2..at + 6 {
            let share = shots.iter().find(|s| s.0 == f).map(|s| s.1);
            let a = alive.iter().find(|a| a.0 == f);
            println!(
                "PROBE retire same_flush={same} frame={:+} drawn_share={share:?} retired={:?} building_meshes={:?} with_material={:?}",
                f as i64 - at as i64,
                a.map(|a| a.1),
                a.map(|a| a.2),
                a.map(|a| a.3)
            );
        }
    }
}
