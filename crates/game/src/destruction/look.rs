//! Destruction look (windowed only): every woken block, every block of an island body and every
//! rubble block gets the cuboid mesh of its size and the city's block material. A model D fragment
//! piece is one mesh on its block's material: outer faces untinted, cut faces tinted per vertex
//! (`CityMaterials::cut_tints`). A whole-block piece shares its block's cuboid mesh; the pieces of
//! one pattern cell and material share one mesh (the piece's `Transform` scales it to its block).
//! Consumes destruction state; owns no gameplay data.

use super::DestructibleStructure;
use super::damage::ZoneBlock;
use super::islands::{IslandBlock, IslandRoot};
use super::lifetime::{RubbleBlock, RubbleRoot};
use super::stress::fragments::FragmentPiece;
use super::stress::{FragmentBody, PieceShape, RubbleFragment};
use crate::building_mesh::BuildingMeshSystems;
use crate::building_mesh::geometry::material_slot;
use crate::proving_ground::look::dress_building_blocks;
use crate::render::CityMaterials;
use bevy::asset::RenderAssetUsages;
use bevy::mesh::{Indices, PrimitiveTopology};
use bevy::prelude::*;
use std::collections::BTreeMap;
use stress::PieceMesh;

/// Fragment pieces spawned this frame: live (`FragmentBody`) or merged into the rubble.
type NewPieces<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static FragmentPiece,
        Option<&'static FragmentBody>,
        Option<&'static RubbleFragment>,
    ),
    Added<FragmentPiece>,
>;

/// One mesh of a fragment piece: its outer faces (vertex colour white) followed by its cut faces
/// (vertex colour `cut_tint`).
fn piece_mesh(arrays: &PieceMesh, cut_tint: [f32; 4]) -> Mesh {
    let (outer, cut) = (&arrays.outer, &arrays.cut);
    let base = outer.positions.len() as u32;
    let positions = [&outer.positions[..], &cut.positions].concat();
    let normals = [&outer.normals[..], &cut.normals].concat();
    let colors: Vec<[f32; 4]> = std::iter::repeat_n([1.0; 4], outer.positions.len())
        .chain(std::iter::repeat_n(cut_tint, cut.positions.len()))
        .collect();
    let indices = outer
        .indices
        .iter()
        .copied()
        .chain(cut.indices.iter().map(|i| base + i))
        .collect();
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, colors)
    .with_inserted_indices(Indices::U32(indices))
}

/// The cuboid mesh of a block of half extents `h`, one per size.
fn block_mesh(
    cache: &mut BTreeMap<[u32; 3], Handle<Mesh>>,
    meshes: &mut Assets<Mesh>,
    h: Vec3,
) -> Handle<Mesh> {
    cache
        .entry(h.to_array().map(f32::to_bits))
        .or_insert_with(|| meshes.add(Cuboid::new(2.0 * h.x, 2.0 * h.y, 2.0 * h.z)))
        .clone()
}

pub struct DestructionLookPlugin;

impl Plugin for DestructionLookPlugin {
    fn build(&self, app: &mut App) {
        // Both write the mesh assets; the proving-ground look is not in every composition.
        app.add_systems(
            Update,
            dress_zone_blocks
                .after(BuildingMeshSystems::Land)
                .after(dress_building_blocks),
        );
    }
}

/// One cuboid mesh per block size (keyed by the half-extent bits). Island bodies, rubble roots and
/// fragment pieces get a `Visibility` (block children inherit their root's). Without the city look
/// nothing is added.
///
/// Fragment pieces: a whole block (a cuboid piece without cut faces) takes its block's cuboid mesh;
/// pattern-cell pieces share one mesh per cell and block material; other cuboid pieces (the
/// unshipped `fragment.mode: Cuboid`) get their own.
#[expect(
    clippy::too_many_arguments,
    reason = "zone bodies, island and rubble children and their roots are dressed in one pass"
)]
pub fn dress_zone_blocks(
    mut commands: Commands,
    zone: Query<(Entity, &ZoneBlock), Added<ZoneBlock>>,
    island: Query<(Entity, &IslandBlock), Added<IslandBlock>>,
    island_roots: Query<Entity, (Added<IslandRoot>, Without<Visibility>)>,
    rubble: Query<(Entity, &RubbleBlock), Added<RubbleBlock>>,
    rubble_roots: Query<Entity, (Added<RubbleRoot>, Without<Visibility>)>,
    pieces: NewPieces,
    buildings: Query<&DestructibleStructure>,
    materials: Option<Res<CityMaterials>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut cache: Local<BTreeMap<[u32; 3], Handle<Mesh>>>,
    mut cells: Local<BTreeMap<(PieceShape, usize), Handle<Mesh>>>,
) {
    let Some(materials) = materials else {
        return;
    };
    for root in island_roots.iter().chain(&rubble_roots) {
        commands.entity(root).try_insert(Visibility::default());
    }
    for (entity, geometry, body, rubble) in &pieces {
        let Some((building, index, shape)) = body
            .map(|p| (p.building, p.block, p.shape))
            .or(rubble.map(|r| (r.building, r.block, r.shape)))
        else {
            continue;
        };
        let Ok(building) = buildings.get(building) else {
            continue;
        };
        let block = building.structure.blocks()[index as usize];
        let slot = material_slot(block.material);
        let mesh = match shape {
            PieceShape::Cuboid(_) if geometry.0.cut.indices.is_empty() => {
                block_mesh(&mut cache, &mut meshes, block.half_extents)
            }
            PieceShape::Cuboid(_) => meshes.add(piece_mesh(&geometry.0, materials.cut_tints[slot])),
            PieceShape::Cell { .. } => cells
                .entry((shape, slot))
                .or_insert_with(|| meshes.add(piece_mesh(&geometry.0, materials.cut_tints[slot])))
                .clone(),
        };
        commands.entity(entity).try_insert((
            Visibility::default(),
            Mesh3d(mesh),
            MeshMaterial3d(materials.blocks[slot].clone()),
        ));
    }
    let added = zone
        .iter()
        .map(|(e, z)| (e, z.building, z.block))
        .chain(island.iter().map(|(e, i)| (e, i.building, i.block)))
        .chain(rubble.iter().map(|(e, r)| (e, r.building, r.block)));
    for (entity, building, index) in added {
        let Ok(building) = buildings.get(building) else {
            continue;
        };
        let block = building.structure.blocks()[index as usize];
        let mesh = block_mesh(&mut cache, &mut meshes, block.half_extents);
        commands.entity(entity).try_insert((
            Mesh3d(mesh),
            MeshMaterial3d(materials.blocks[material_slot(block.material)].clone()),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proving_ground::building::tower_building;
    use bevy::mesh::{MeshPlugin, VertexAttributeValues};
    use std::sync::Arc;
    use stress::{FragmentConfig, StressConfig, fracture, piece_mesh as arrays_of};
    use structure::{Material, Structure, StructureConfig};

    const TINTS: [[f32; 4]; 3] = [
        [2.0, 3.0, 4.0, 1.0],
        [5.0, 6.0, 7.0, 1.0],
        [8.0, 9.0, 10.0, 1.0],
    ];

    fn asset_text(rel: &str) -> String {
        std::fs::read_to_string(std::path::Path::new(crate::config::ASSETS_ROOT).join(rel))
            .unwrap_or_else(|e| panic!("GATE BROKEN: {rel}: {e}"))
    }

    fn tower() -> Arc<Structure> {
        let cfg = StructureConfig::from_ron_str(&asset_text("world/structure.ron"))
            .expect("GATE BROKEN: structure.ron");
        let building = tower_building(
            4,
            (2, 2),
            3.6,
            0.4,
            cfg.bay_span,
            cfg.column.width,
            Vec2::ZERO,
        );
        Arc::new(structure::generate(&building, &cfg).expect("GATE BROKEN: tower generates"))
    }

    /// The arrays of the first piece of a block of half extents `h` cut into at most `pieces`
    /// cuboids (1 = the whole block).
    fn arrays(h: Vec3, pieces: u32) -> Arc<PieceMesh> {
        let cfg = FragmentConfig {
            pieces_per_block: pieces,
            ..StressConfig::from_ron_str(&asset_text("game/stress.ron"))
                .expect("GATE BROKEN: stress.ron")
                .fragment
        };
        Arc::new(arrays_of(&fracture(h, Vec3::ZERO, 7, &cfg)[0]))
    }

    struct Scene {
        app: App,
        building: Entity,
        structure: Arc<Structure>,
    }

    impl Scene {
        fn new() -> Self {
            let mut app = App::new();
            app.add_plugins((MinimalPlugins, AssetPlugin::default(), MeshPlugin));
            app.insert_resource(CityMaterials {
                blocks: default(),
                ground: default(),
                cut_tints: TINTS,
            })
            .add_systems(Update, dress_zone_blocks);
            let structure = tower();
            let building = app
                .world_mut()
                .spawn(DestructibleStructure::new(Arc::clone(&structure)))
                .id();
            Self {
                app,
                building,
                structure,
            }
        }

        /// The first block of `material`.
        fn block(&self, material: Material) -> u32 {
            let i = self
                .structure
                .blocks()
                .iter()
                .position(|b| b.material == material);
            i.expect("GATE BROKEN: the tower has a block of this material") as u32
        }

        fn half_extents(&self, block: u32) -> Vec3 {
            self.structure.blocks()[block as usize].half_extents
        }

        fn piece(
            &mut self,
            block: u32,
            shape: PieceShape,
            mesh: Arc<PieceMesh>,
            h: Vec3,
        ) -> Entity {
            let building = self.building;
            let body = FragmentBody {
                building,
                block,
                piece: 0,
                mass: 1.0,
                half_extents: h,
                shape,
            };
            self.app.world_mut().spawn((body, FragmentPiece(mesh))).id()
        }

        fn zone(&mut self, block: u32) -> Entity {
            let building = self.building;
            self.app
                .world_mut()
                .spawn(ZoneBlock { building, block })
                .id()
        }

        fn mesh(&self, entity: Entity) -> Handle<Mesh> {
            self.app
                .world()
                .get::<Mesh3d>(entity)
                .expect("dressed")
                .0
                .clone()
        }

        fn positions(&self, entity: Entity) -> Vec<[f32; 3]> {
            let meshes = self.app.world().resource::<Assets<Mesh>>();
            let mesh = meshes.get(&self.mesh(entity)).expect("mesh asset");
            match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
                Some(VertexAttributeValues::Float32x3(p)) => p.clone(),
                other => panic!("positions: {other:?}"),
            }
        }
    }

    fn cuboid(h: Vec3) -> PieceShape {
        PieceShape::Cuboid(h.to_array().map(f32::to_bits))
    }

    const CELL: PieceShape = PieceShape::Cell {
        pattern: 3,
        cell: 1,
    };

    #[test]
    fn a_whole_piece_shares_its_blocks_cuboid_mesh() {
        let mut s = Scene::new();
        let block = s.block(Material::Concrete);
        let h = s.half_extents(block);
        let whole = arrays(h, 1);
        assert!(
            whole.cut.indices.is_empty(),
            "GATE BROKEN: one piece has no cut"
        );
        let zone = s.zone(block);
        let piece = s.piece(block, cuboid(h), Arc::clone(&whole), h);
        s.app.update();
        assert_eq!(s.mesh(zone), s.mesh(piece));
        // The block cuboid has the corners of the whole piece's arrays.
        let set = |p: &[[f32; 3]]| {
            let mut v: Vec<[u32; 3]> = p.iter().map(|q| q.map(f32::to_bits)).collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        assert_eq!(set(&s.positions(zone)), set(&whole.outer.positions));
    }

    #[test]
    fn pattern_pieces_share_a_mesh_per_cell_and_material() {
        let mut s = Scene::new();
        let (concrete, glass) = (s.block(Material::Concrete), s.block(Material::Glass));
        let h = s.half_extents(concrete);
        let cell = arrays(h, 2);
        let a = s.piece(concrete, CELL, Arc::clone(&cell), h);
        let b = s.piece(concrete, CELL, Arc::clone(&cell), h);
        let c = s.piece(glass, CELL, Arc::clone(&cell), h);
        s.app.update();
        assert_eq!(s.mesh(a), s.mesh(b));
        assert_ne!(s.mesh(a), s.mesh(c));
        // A piece of the same cell and material in a later frame reuses it.
        let d = s.piece(concrete, CELL, cell, h);
        s.app.update();
        assert_eq!(s.mesh(a), s.mesh(d));
    }

    #[test]
    fn a_cut_piece_is_one_entity_with_its_cut_faces_tinted() {
        let mut s = Scene::new();
        let glass = s.block(Material::Glass);
        let h = s.half_extents(glass);
        let cut = arrays(h, 2);
        assert!(
            !cut.cut.indices.is_empty(),
            "GATE BROKEN: two pieces have a cut"
        );
        let piece = s.piece(glass, cuboid(h), Arc::clone(&cut), h);
        let entities = s.app.world().entities().count_spawned();
        s.app.update();
        assert!(s.app.world().get::<Children>(piece).is_none());
        assert_eq!(s.app.world().entities().count_spawned(), entities);
        let meshes = s.app.world().resource::<Assets<Mesh>>();
        let mesh = meshes.get(&s.mesh(piece)).expect("piece mesh");
        let Some(VertexAttributeValues::Float32x4(colors)) = mesh.attribute(Mesh::ATTRIBUTE_COLOR)
        else {
            panic!("piece colours");
        };
        let (outer, cuts) = (cut.outer.positions.len(), cut.cut.positions.len());
        assert_eq!(colors.len(), outer + cuts);
        let tint = TINTS[material_slot(Material::Glass)];
        assert!(colors[..outer].iter().all(|c| *c == [1.0; 4]));
        assert!(colors[outer..].iter().all(|c| *c == tint));
        assert_eq!(
            mesh.indices().expect("indices").len(),
            cut.outer.indices.len() + cut.cut.indices.len()
        );
    }
}
