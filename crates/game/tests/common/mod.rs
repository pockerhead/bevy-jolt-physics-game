//! Shared harness of the game integration tests: shipped setup, readiness loop, an independent
//! generator oracle and mesh readers.
#![allow(dead_code)]

use bevy::ecs::system::RunSystemOnce;
use bevy::math::Vec3;
use bevy::mesh::{Indices, Mesh, VertexAttributeValues};
use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;
use citygen::CityLayout;
use game::building_mesh::{MeshProgress, city_ready, city_terminal};
use game::city::{Building, CityProgress, StructureFailed};
use game::config::{ASSETS_ROOT, Cli, GameSetup};
use game::destruction::DestructionModel;
use game::proving_ground::{GroundCollider, StandIn};
use game::{AppMode, build_app, finish_headless};
use oxijolt_bevy::JoltEntities;
use oxijolt_bevy::PhysicsStep;
use oxijolt_bevy::oxijolt::{BodyId, CharacterId};
use std::path::Path;
use std::time::{Duration, Instant};
use structure::Structure;

pub mod building;
pub mod model_c;
pub mod model_d;

/// Wall-clock cap of the readiness loop (harness bound, not tuning).
const READY_CAP: Duration = Duration::from_secs(600);

pub fn shipped_setup() -> GameSetup {
    GameSetup::load(AppMode::Headless, Path::new(ASSETS_ROOT), &Cli::default())
        .unwrap_or_else(|e| panic!("GATE BROKEN: shipped config: {e}"))
}

/// The shipped setup with model C: the composition the model C, building, proving-ground, city,
/// progression and spider gates were measured on (D ships since TASK-031).
pub fn c_setup() -> GameSetup {
    let mut s = shipped_setup();
    s.destruction.model = DestructionModel::C;
    s
}

/// A headless copy of `s` (`GameSetup` is not `Clone`: the params are shared `Arc`s).
pub fn clone_setup(s: &GameSetup) -> GameSetup {
    GameSetup {
        mode: AppMode::Headless,
        seed: s.seed,
        city: s.city.clone(),
        structure: s.structure.clone(),
        camera: s.camera.clone(),
        render: s.render.clone(),
        session: s.session.clone(),
        physics: s.physics.clone(),
        proving_ground: s.proving_ground.clone(),
        destruction: s.destruction.clone(),
        stress: s.stress.clone(),
        spider: s.spider.clone(),
        spider_walk: s.spider_walk.clone(),
        scoring: s.scoring.clone(),
        shop: s.shop.clone(),
        save_path: s.save_path.clone(),
        perf_frames: s.perf_frames,
        vfx: s.vfx.clone(),
    }
}

/// Finishes the App and updates it until the city is ready; panics with the seed and progress if
/// the city ends with failures or the cap is hit. Returns the number of updates.
pub fn run_until_ready(app: &mut App, seed: u64) -> u32 {
    finish_headless(app);
    let start = Instant::now();
    let mut frames = 0u32;
    loop {
        app.update();
        frames += 1;
        let world = app.world();
        let (Some(progress), Some(meshes)) = (
            world.get_resource::<CityProgress>(),
            world.get_resource::<MeshProgress>(),
        ) else {
            assert!(
                start.elapsed() < READY_CAP,
                "seed {seed}: city never spawned"
            );
            continue;
        };
        if city_ready(progress, meshes) {
            return frames;
        }
        if city_terminal(progress, meshes) {
            let app_world = app.world_mut();
            let mut failed: Vec<u32> = app_world
                .query::<(&Building, &StructureFailed)>()
                .iter(app_world)
                .map(|(b, _)| b.index)
                .collect();
            failed.sort_unstable();
            panic!("seed {seed}: city terminal but not ready; failed building indices {failed:?}");
        }
        assert!(
            start.elapsed() < READY_CAP,
            "seed {seed}: not ready after {READY_CAP:?}: structures landed={} failed={} of {}, \
             meshes landed={} drained={} discarded={} ground={}",
            progress.landed,
            progress.failed,
            progress.buildings,
            meshes.landed,
            meshes.drained,
            meshes.discarded,
            meshes.ground
        );
    }
}

/// Independent reference: the layout and every building's structure, generated without the App,
/// in building-index order.
pub fn oracle(setup: &GameSetup) -> (CityLayout, Vec<Structure>) {
    let layout = citygen::generate(setup.seed, &setup.city)
        .unwrap_or_else(|e| panic!("GATE BROKEN: seed {}: citygen failed: {e}", setup.seed));
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let chunk = layout.buildings.len().div_ceil(threads).max(1);
    let cfg = &*setup.structure;
    let seed = setup.seed;
    let structures = std::thread::scope(|scope| {
        let handles: Vec<_> = layout
            .buildings
            .chunks(chunk)
            .enumerate()
            .map(|(c, buildings)| {
                scope.spawn(move || {
                    buildings
                        .iter()
                        .enumerate()
                        .map(|(k, b)| {
                            structure::generate(b, cfg).unwrap_or_else(|e| {
                                panic!("GATE BROKEN: seed {seed} building {}: {e}", c * chunk + k)
                            })
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().expect("oracle thread panicked"))
            .collect::<Vec<_>>()
    });
    (layout, structures)
}

pub fn positions(mesh: &Mesh) -> Vec<Vec3> {
    match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
        Some(VertexAttributeValues::Float32x3(v)) => v.iter().map(|p| Vec3::from(*p)).collect(),
        other => panic!("positions must be Float32x3, got {other:?}"),
    }
}

pub fn raw_positions(mesh: &Mesh) -> &[[f32; 3]] {
    match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
        Some(VertexAttributeValues::Float32x3(v)) => v,
        other => panic!("positions must be Float32x3, got {other:?}"),
    }
}

pub fn normals(mesh: &Mesh) -> Vec<Vec3> {
    match mesh.attribute(Mesh::ATTRIBUTE_NORMAL) {
        Some(VertexAttributeValues::Float32x3(v)) => v.iter().map(|p| Vec3::from(*p)).collect(),
        other => panic!("normals must be Float32x3, got {other:?}"),
    }
}

pub fn triangles(mesh: &Mesh) -> Vec<[usize; 3]> {
    match mesh.indices() {
        Some(Indices::U32(i)) => {
            let (tris, rest) = i.as_chunks::<3>();
            assert!(rest.is_empty(), "index count not a multiple of 3");
            tris.iter().map(|t| t.map(|v| v as usize)).collect()
        }
        other => panic!("indices must be U32, got {other:?}"),
    }
}

pub fn index_count(mesh: &Mesh) -> usize {
    mesh.indices().map_or(0, |i| i.len())
}

/// Geometric normal `(b - a) × (c - a)` of a triangle.
pub fn face_normal(p: &[Vec3], t: [usize; 3]) -> Vec3 {
    (p[t[1]] - p[t[0]]).cross(p[t[2]] - p[t[0]])
}

/// Every triangle is non-degenerate and agrees with its three vertex normals.
pub fn assert_wound_with_normals(what: &str, mesh: &Mesh) {
    let (p, n) = (positions(mesh), normals(mesh));
    for t in triangles(mesh) {
        let f = face_normal(&p, t);
        assert!(f.length() > 0.0, "{what}: degenerate triangle {t:?}");
        for &v in &t {
            assert!(
                f.dot(n[v]) > 0.0,
                "{what}: triangle {t:?} disagrees with normal of vertex {v}"
            );
        }
    }
}

// ---- physics harness (proving ground, building) ------------------------------------------------

pub fn steps(app: &App) -> u64 {
    app.world().resource::<PhysicsStep>().get()
}

pub fn body_of(app: &mut App, entity: Entity) -> Option<BodyId> {
    app.world_mut()
        .run_system_once(move |bodies: JoltEntities| bodies.body_of(entity))
        .expect("GATE BROKEN: JoltEntities not available")
}

pub fn character_of(app: &mut App, entity: Entity) -> Option<CharacterId> {
    app.world_mut()
        .run_system_once(move |bodies: JoltEntities| bodies.character_of(entity))
        .expect("GATE BROKEN: JoltEntities not available")
}

pub fn single<F: bevy::ecs::query::QueryFilter>(app: &mut App, what: &str) -> Entity {
    let world = app.world_mut();
    let found: Vec<Entity> = world.query_filtered::<Entity, F>().iter(world).collect();
    assert_eq!(
        found.len(),
        1,
        "GATE BROKEN: expected one {what}, found {found:?}"
    );
    found[0]
}

/// The headless game App stepping `k` fixed ticks per update, warmed up: the clock runs, the
/// ground collider has a native body and the stand-in a native character (its inner body is not
/// the entity's body).
///
/// The city compounds are off: these suites measure the boxes, the stand-in and the S2a building on
/// open ground, and with the compounds on the S2a spawn point lies inside city building 755 (seed
/// 42) and every parallel app holds about 1 GB more (TASK-024).
pub fn physics_app_with(mut setup: GameSetup, k: u32) -> App {
    setup.destruction.city_compounds = false;
    let mut app = build_app(setup);
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(k));
    finish_headless(&mut app);
    app.update(); // the first update only starts the clock
    app.update();
    assert_eq!(
        steps(&app),
        u64::from(k),
        "GATE BROKEN: {k} fixed ticks per update expected"
    );
    let ground = single::<With<GroundCollider>>(&mut app, "ground collider");
    let stand_in = single::<With<StandIn>>(&mut app, "stand-in");
    assert!(
        body_of(&mut app, ground).is_some(),
        "GATE BROKEN: the ground collider has no native body"
    );
    assert!(
        character_of(&mut app, stand_in).is_some(),
        "GATE BROKEN: the stand-in has no native character"
    );
    assert!(
        body_of(&mut app, stand_in).is_none(),
        "GATE BROKEN: the stand-in has a native body"
    );
    app
}

/// One more update: its first fixed tick's `Prepare` applies the previous update's spawns and
/// despawns natively.
pub fn settle_one(app: &mut App, k: u32) {
    let before = steps(app);
    app.update();
    assert_eq!(
        steps(app),
        before + u64::from(k),
        "GATE BROKEN: the update did not step"
    );
}
