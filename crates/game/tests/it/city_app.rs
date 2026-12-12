//! The shipped-seed city built through `build_app(Headless)` against an independent run of the
//! generators: one building entity per citygen building with its structure's block count and frame,
//! one mesh per (building, material) that never spans two buildings, and the ground.
//! One App in one test: the whole-city load dominates the cost.

use crate::common;

use bevy::math::{Vec2, Vec3};
use bevy::prelude::*;
use citygen::CityLayout;
use common::*;
use game::building_mesh::geometry::{BOX_INDICES, BOX_VERTICES, MATERIAL_ORDER, MeshBuilder};
use game::building_mesh::{BuildingMesh, GroundSurface};
use game::city::{BlockCount, Building, CityProgress, StructureFailed};
use std::collections::{BTreeMap, HashSet};
use structure::{Material, Structure};

#[test]
fn shipped_seed_city_matches_generators() {
    let setup = c_setup();
    let seed = setup.seed;
    let (layout, oracle) = oracle(&setup);
    assert!(
        !oracle.is_empty(),
        "GATE BROKEN: seed {seed}: oracle has no buildings"
    );
    let curb_height = setup.city.roads.curb_height;
    let gap = setup.structure.gap;
    let mut app = game::build_app(clone_setup(&setup));
    run_until_ready(&mut app, seed);
    // One more frame so transform propagation has seen every spawned mesh.
    app.update();

    let entities = buildings(&mut app, seed, &oracle);
    meshes_per_building(&mut app, seed, &layout, &oracle, &entities, gap);
    ground(&mut app, seed, &layout, curb_height);
}

/// Section `buildings`: returns the building entities in index order.
fn buildings(app: &mut App, seed: u64, oracle: &[Structure]) -> Vec<Entity> {
    let world = app.world_mut();
    let mut found: Vec<(u32, Entity, BlockCount, Transform)> = world
        .query::<(Entity, &Building, &BlockCount, &Transform)>()
        .iter(world)
        .map(|(e, b, c, t)| (b.index, e, *c, *t))
        .collect();
    found.sort_by_key(|f| f.0);
    let all = world.query::<&Building>().iter(world).count();
    assert_eq!(
        all,
        oracle.len(),
        "[buildings] seed {seed}: Building entities vs citygen buildings"
    );
    assert_eq!(
        found.len(),
        oracle.len(),
        "[buildings] seed {seed}: buildings carrying BlockCount"
    );
    for (i, ((index, _, count, transform), s)) in found.iter().zip(oracle).enumerate() {
        assert_eq!(
            *index as usize, i,
            "[buildings] seed {seed}: indices must be exactly 0..n"
        );
        assert_eq!(
            count.0 as usize,
            s.blocks().len(),
            "[buildings] seed {seed} building {i}: block count"
        );
        let f = s.frame();
        assert_eq!(
            transform.translation.to_array().map(f32::to_bits),
            f.translation.to_array().map(f32::to_bits),
            "[buildings] seed {seed} building {i}: translation"
        );
        assert_eq!(
            transform.rotation.to_array().map(f32::to_bits),
            f.rotation.to_array().map(f32::to_bits),
            "[buildings] seed {seed} building {i}: rotation"
        );
    }
    let failed = world.query::<&StructureFailed>().iter(world).count();
    assert_eq!(
        failed, 0,
        "[buildings] seed {seed}: StructureFailed entities"
    );
    assert_eq!(
        world.resource::<CityProgress>().failed,
        0,
        "[buildings] seed {seed}: CityProgress.failed"
    );
    found.into_iter().map(|f| f.1).collect()
}

/// Per material present in `s`, in `MATERIAL_ORDER`: the blocks' centers and the expected positions.
fn expected_meshes(s: &Structure) -> Vec<(Material, Vec<Vec3>, Vec<[f32; 3]>)> {
    MATERIAL_ORDER
        .iter()
        .filter_map(|&m| {
            let blocks: Vec<_> = s.blocks().iter().filter(|b| b.material == m).collect();
            if blocks.is_empty() {
                return None;
            }
            let mut builder = MeshBuilder::default();
            for b in &blocks {
                builder.push_box(b.center, b.half_extents);
            }
            Some((
                m,
                blocks.iter().map(|b| b.center).collect(),
                builder.positions,
            ))
        })
        .collect()
}

/// Building `i` is checked for winding: 16 fixed samples in debug, all in release.
fn winding_sampled(i: usize, n: usize) -> bool {
    !cfg!(debug_assertions) || (0..16).any(|k| k * n / 16 == i)
}

fn inside_footprint(v: Vec3, b: &citygen::Building, gap: f32) -> bool {
    const EPS: f32 = 1e-3;
    let axis = b.axis.normalize();
    let d = Vec2::new(v.x, v.z) - b.center;
    let (along, across) = (d.dot(axis), d.dot(axis.perp()));
    along.abs() <= b.half_extents.x + gap + EPS
        && across.abs() <= b.half_extents.y + gap + EPS
        && v.y >= -EPS
        && v.y <= b.height + EPS
}

/// Section `meshes_per_building`.
fn meshes_per_building(
    app: &mut App,
    seed: u64,
    layout: &CityLayout,
    oracle: &[Structure],
    entities: &[Entity],
    gap: f32,
) {
    let world = app.world_mut();
    let index_of: BTreeMap<Entity, usize> =
        entities.iter().enumerate().map(|(i, &e)| (e, i)).collect();
    let mut per_building: BTreeMap<usize, Vec<(BuildingMesh, Handle<Mesh>, GlobalTransform)>> =
        BTreeMap::new();
    let mut ids = HashSet::new();
    let mut rows: Vec<_> = world
        .query::<(
            Entity,
            &BuildingMesh,
            &Mesh3d,
            &ChildOf,
            &Transform,
            &GlobalTransform,
        )>()
        .iter(world)
        .map(|(e, m, h, c, t, g)| (e, *m, h.0.clone(), c.parent(), *t, *g))
        .collect();
    rows.sort_by_key(|r| r.0);
    let mesh_entities = world.query::<&BuildingMesh>().iter(world).count();
    assert_eq!(
        rows.len(),
        mesh_entities,
        "[meshes_per_building] seed {seed}: every BuildingMesh needs Mesh3d, ChildOf and transforms"
    );
    for (entity, mesh, handle, parent, local, global) in rows {
        let Some(&i) = index_of.get(&parent) else {
            panic!(
                "[meshes_per_building] seed {seed}: mesh {entity} is a child of non-building {parent}"
            );
        };
        assert!(
            ids.insert(handle.id()),
            "[meshes_per_building] seed {seed}: mesh asset of {entity} used by two entities"
        );
        assert_eq!(
            local,
            Transform::IDENTITY,
            "[meshes_per_building] seed {seed} building {i}: local transform"
        );
        per_building
            .entry(i)
            .or_default()
            .push((mesh, handle, global));
    }
    let assets = world.resource::<Assets<Mesh>>();
    for (i, s) in oracle.iter().enumerate() {
        let expected = expected_meshes(s);
        let mut got = per_building.remove(&i).unwrap_or_default();
        got.sort_by_key(|(m, _, _)| game::building_mesh::geometry::material_slot(m.material));
        let got_materials: Vec<Material> = got.iter().map(|(m, _, _)| m.material).collect();
        let want_materials: Vec<Material> = expected.iter().map(|(m, _, _)| *m).collect();
        assert_eq!(
            got_materials, want_materials,
            "[meshes_per_building] seed {seed} building {i}: materials present"
        );
        let citygen_building = &layout.buildings[i];
        for ((mesh, handle, global), (material, centers, want_positions)) in
            got.iter().zip(&expected)
        {
            let what = format!("[meshes_per_building] seed {seed} building {i} {material:?}");
            assert_eq!(mesh.boxes as usize, centers.len(), "{what}: box count");
            let asset = assets
                .get(handle)
                .unwrap_or_else(|| panic!("{what}: mesh asset missing"));
            let raw = raw_positions(asset);
            assert_eq!(
                raw.len(),
                BOX_VERTICES * centers.len(),
                "{what}: vertex count"
            );
            assert_eq!(
                index_count(asset),
                BOX_INDICES * centers.len(),
                "{what}: index count"
            );
            assert!(
                raw == want_positions.as_slice(),
                "{what}: positions differ from the oracle's blocks"
            );
            for &p in raw {
                let v = global.transform_point(Vec3::from(p));
                assert!(
                    inside_footprint(v, citygen_building, gap),
                    "{what}: vertex {v} outside the building's citygen box"
                );
            }
            if winding_sampled(i, oracle.len()) {
                let (p, n) = (positions(asset), normals(asset));
                for t in triangles(asset) {
                    let f = face_normal(&p, t);
                    assert!(f.length() > 0.0, "{what}: degenerate triangle {t:?}");
                    for &v in &t {
                        assert!(f.dot(n[v]) > 0.0, "{what}: triangle {t:?} vs normal of {v}");
                    }
                    let centroid = (p[t[0]] + p[t[1]] + p[t[2]]) / 3.0;
                    let center = centers[t[0] / BOX_VERTICES];
                    assert!(
                        f.dot(centroid - center) > 0.0,
                        "{what}: triangle {t:?} faces inward"
                    );
                }
            }
        }
    }
    assert!(
        per_building.is_empty(),
        "[meshes_per_building] seed {seed}: meshes on unknown building indices {:?}",
        per_building.keys().collect::<Vec<_>>()
    );
}

/// Section `ground`.
fn ground(app: &mut App, seed: u64, layout: &CityLayout, curb_height: f32) {
    const EPS: f32 = 1e-3;
    let world = app.world_mut();
    let handles: Vec<Handle<Mesh>> = world
        .query_filtered::<&Mesh3d, With<GroundSurface>>()
        .iter(world)
        .map(|m| m.0.clone())
        .collect();
    assert_eq!(
        handles.len(),
        1,
        "[ground] seed {seed}: GroundSurface entities"
    );
    let mesh = world
        .resource::<Assets<Mesh>>()
        .get(&handles[0])
        .unwrap_or_else(|| panic!("[ground] seed {seed}: ground mesh asset missing"));
    let p = positions(mesh);
    let (lo, hi) = p.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), v| {
        (lo.min(*v), hi.max(*v))
    });
    let half = layout.ground_size / 2.0;
    for (name, got, want) in [
        ("min x", lo.x, -half),
        ("max x", hi.x, half),
        ("min z", lo.z, -half),
        ("max z", hi.z, half),
        ("min y", lo.y, 0.0),
        ("max y", hi.y, curb_height),
    ] {
        assert!(
            (got - want).abs() <= EPS,
            "[ground] seed {seed}: {name} = {got}, want {want}"
        );
    }
    let tris = triangles(mesh);
    let up_at = |y: f32| {
        tris.iter().any(|&t| {
            let f = face_normal(&p, t).normalize_or_zero();
            f.dot(Vec3::Y) > 1.0 - 1e-4 && t.iter().all(|&v| (p[v].y - y).abs() <= EPS)
        })
    };
    assert!(up_at(0.0), "[ground] seed {seed}: no +Y triangle at y = 0");
    assert!(
        up_at(curb_height),
        "[ground] seed {seed}: no +Y triangle at curb height"
    );
    assert!(
        tris.iter()
            .any(|&t| face_normal(&p, t).normalize_or_zero().y.abs() < 1e-4),
        "[ground] seed {seed}: no vertical (curb) triangle"
    );
    assert_wound_with_normals(&format!("[ground] seed {seed}"), mesh);
}
