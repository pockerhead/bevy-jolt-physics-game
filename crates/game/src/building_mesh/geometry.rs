//! Pure mesh geometry: block boxes per material and the vertex/index builder shared with the ground.

use bevy::asset::RenderAssetUsages;
use bevy::math::{Vec2, Vec3};
use bevy::mesh::{Indices, Mesh, PrimitiveTopology};
use structure::{Material, Structure};

/// Material order of a building's meshes (a law: `structure::Material` has no `Ord`).
pub const MATERIAL_ORDER: [Material; 3] = [Material::Concrete, Material::Steel, Material::Glass];

pub const BOX_VERTICES: usize = 24;
pub const BOX_INDICES: usize = 36;

/// Smallest sine of a fan triangle's corner angle that `MeshBuilder::flat` keeps (numeric
/// tolerance, far above f32 rounding of the cross product).
const SLIVER_SIN: f32 = 1e-4;

/// Position of `material` in `MATERIAL_ORDER`.
pub fn material_slot(material: Material) -> usize {
    match material {
        Material::Concrete => 0,
        Material::Steel => 1,
        Material::Glass => 2,
    }
}

/// Triangle-list builder; `colors` is `Some` for vertex-colored meshes (ground).
#[derive(Debug, Default)]
pub struct MeshBuilder {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Option<Vec<[f32; 4]>>,
    pub indices: Vec<u32>,
}

impl MeshBuilder {
    /// Uncolored builder with room for `boxes` boxes.
    ///
    /// # Panics
    /// If the vertex count of `boxes` boxes does not fit `u32`.
    pub fn with_box_capacity(boxes: usize) -> Self {
        let vertices = boxes
            .checked_mul(BOX_VERTICES)
            .filter(|&v| u32::try_from(v).is_ok())
            .unwrap_or_else(|| panic!("{boxes} boxes exceed u32 vertex indices"));
        Self {
            positions: Vec::with_capacity(vertices),
            normals: Vec::with_capacity(vertices),
            colors: None,
            indices: Vec::with_capacity(boxes * BOX_INDICES),
        }
    }

    /// Empty vertex-colored builder.
    pub fn colored() -> Self {
        Self {
            colors: Some(Vec::new()),
            ..Self::default()
        }
    }

    /// Index of the next vertex.
    fn base(&self) -> u32 {
        u32::try_from(self.positions.len()).expect("mesh vertex count exceeds u32")
    }

    fn vertex(&mut self, p: Vec3, normal: Vec3, color: Option<[f32; 4]>) {
        self.positions.push(p.to_array());
        self.normals.push(normal.to_array());
        match (&mut self.colors, color) {
            (Some(colors), Some(c)) => colors.push(c),
            (None, None) => {}
            _ => panic!("vertex color presence must match the builder"),
        }
    }

    /// Axis-aligned box: 6 faces × 4 vertices with outward normals, triangles counter-clockwise
    /// seen from outside (Bevy's front face).
    pub fn push_box(&mut self, center: Vec3, half_extents: Vec3) {
        let axes = [Vec3::X, Vec3::Y, Vec3::Z];
        let h = half_extents.to_array();
        for a in 0..3 {
            for sign in [1.0f32, -1.0] {
                let (mut u, mut v) = ((a + 1) % 3, (a + 2) % 3);
                // e_u × e_v = e_a; swapping them flips the face to −e_a.
                if sign < 0.0 {
                    std::mem::swap(&mut u, &mut v);
                }
                let normal = axes[a] * sign;
                let face = center + normal * h[a];
                let (du, dv) = (axes[u] * h[u], axes[v] * h[v]);
                let base = self.base();
                for p in [
                    face - du - dv,
                    face + du - dv,
                    face + du + dv,
                    face - du + dv,
                ] {
                    self.vertex(p, normal, None);
                }
                self.indices
                    .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
            }
        }
    }

    /// Counter-clockwise (positive area in layout x, y) convex polygon at height `y`, facing +Y.
    /// Sliver fan triangles (collinear corners, e.g. a sidewalk ring side of zero width) are
    /// skipped: they have no visible area and no reliable winding.
    pub fn flat(&mut self, poly: &[Vec2], y: f32, color: [f32; 4]) {
        let base = self.base();
        for p in poly {
            self.vertex(Vec3::new(p.x, y, p.y), Vec3::Y, Some(color));
        }
        // Positive area in (x, z) is clockwise seen from +Y, so the fan is (0, i + 1, i).
        let n = u32::try_from(poly.len()).expect("polygon vertex count exceeds u32");
        for i in 1..n.saturating_sub(1) {
            let (a, b, c) = (poly[0], poly[i as usize], poly[i as usize + 1]);
            let (ab, ac) = (b - a, c - a);
            if ab.perp_dot(ac) <= SLIVER_SIN * ab.length() * ac.length() {
                continue;
            }
            self.indices.extend([base, base + i + 1, base + i]);
        }
    }

    /// Vertical quad on edge `a -> b` of a counter-clockwise outline, facing outwards.
    pub fn wall(&mut self, a: Vec2, b: Vec2, y: (f32, f32), color: [f32; 4]) {
        let out = -(b - a).perp().normalize();
        let normal = Vec3::new(out.x, 0.0, out.y);
        let base = self.base();
        self.vertex(Vec3::new(a.x, y.0, a.y), normal, Some(color));
        self.vertex(Vec3::new(b.x, y.0, b.y), normal, Some(color));
        self.vertex(Vec3::new(b.x, y.1, b.y), normal, Some(color));
        self.vertex(Vec3::new(a.x, y.1, a.y), normal, Some(color));
        // A0, B1, B0, A0, A1, B1 with A0, B0, B1, A1 = base + 0, 1, 2, 3.
        self.indices
            .extend([base, base + 2, base + 1, base, base + 3, base + 2]);
    }

    pub fn into_mesh(self) -> Mesh {
        let mut mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.normals);
        if let Some(colors) = self.colors {
            mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
        }
        mesh.with_inserted_indices(Indices::U32(self.indices))
    }
}

/// One mesh per material present in `s`, in `MATERIAL_ORDER`, with its box count. Boxes follow
/// `s.blocks()` order; positions are in the building's local frame.
pub fn building_meshes(s: &Structure) -> Vec<(Material, u32, Mesh)> {
    building_meshes_masked(s, &vec![true; s.blocks().len()])
}

/// [`building_meshes`] of the blocks set in `mask` (per block id). Panics if the mask length is
/// not the block count.
pub fn building_meshes_masked(s: &Structure, mask: &[bool]) -> Vec<(Material, u32, Mesh)> {
    assert_eq!(mask.len(), s.blocks().len(), "mesh mask length");
    let kept = || s.blocks().iter().zip(mask).filter(|(_, keep)| **keep);
    let mut counts = [0usize; 3];
    for (block, _) in kept() {
        counts[material_slot(block.material)] += 1;
    }
    MATERIAL_ORDER
        .iter()
        .zip(counts)
        .filter(|&(_, count)| count > 0)
        .map(|(&material, count)| {
            let mut builder = MeshBuilder::with_box_capacity(count);
            for (block, _) in kept().filter(|(b, _)| b.material == material) {
                builder.push_box(block.center, block.half_extents);
            }
            let boxes = u32::try_from(count).expect("box count fits u32 (checked by capacity)");
            (material, boxes, builder.into_mesh())
        })
        .collect()
}

/// Test helpers shared by the geometry, ground and integration tests.
#[cfg(test)]
pub(crate) mod testing {
    use bevy::math::Vec3;
    use bevy::mesh::{Indices, Mesh, VertexAttributeValues};

    pub fn positions(mesh: &Mesh) -> Vec<Vec3> {
        match mesh.attribute(Mesh::ATTRIBUTE_POSITION) {
            Some(VertexAttributeValues::Float32x3(v)) => v.iter().map(|p| Vec3::from(*p)).collect(),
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

    /// Geometric normal `(b - a) × (c - a)` of a triangle.
    pub fn face_normal(p: &[Vec3], t: [usize; 3]) -> Vec3 {
        (p[t[1]] - p[t[0]]).cross(p[t[2]] - p[t[0]])
    }
}

#[cfg(test)]
mod tests {
    use super::testing::*;
    use super::*;
    use crate::AppMode;
    use crate::config::{ASSETS_ROOT, Cli, GameSetup};
    use std::path::Path;

    fn one_box(center: Vec3, half: Vec3) -> Mesh {
        let mut b = MeshBuilder::with_box_capacity(1);
        b.push_box(center, half);
        b.into_mesh()
    }

    /// Every triangle of box `k` (24 vertices each) is non-degenerate, agrees with its vertex
    /// normals and points away from the box center.
    fn assert_boxes_wound_outward(mesh: &Mesh, centers: &[Vec3]) {
        let (p, n) = (positions(mesh), normals(mesh));
        for t in triangles(mesh) {
            let f = face_normal(&p, t);
            assert!(f.length() > 0.0, "degenerate triangle {t:?}");
            for &v in &t {
                assert!(
                    f.dot(n[v]) > 0.0,
                    "triangle {t:?} disagrees with normal of {v}"
                );
            }
            let center = centers[t[0] / BOX_VERTICES];
            let centroid = (p[t[0]] + p[t[1]] + p[t[2]]) / 3.0;
            assert!(
                f.dot(centroid - center) > 0.0,
                "triangle {t:?} faces inward"
            );
        }
    }

    #[test]
    fn one_box_topology_bounds_and_normals() {
        let (c, h) = (Vec3::new(1.0, 2.0, -3.0), Vec3::new(0.5, 1.5, 2.0));
        let mesh = one_box(c, h);
        let (p, n) = (positions(&mesh), normals(&mesh));
        assert_eq!(p.len(), BOX_VERTICES);
        assert_eq!(triangles(&mesh).len() * 3, BOX_INDICES);
        let (lo, hi) = p.iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), v| {
            (lo.min(*v), hi.max(*v))
        });
        assert_eq!(lo, c - h);
        assert_eq!(hi, c + h);
        assert!(n.iter().all(|v| (v.length() - 1.0).abs() < 1e-6));
        // All six faces covered: each of ±X, ±Y, ±Z appears as a normal on exactly 4 vertices.
        for axis in [Vec3::X, Vec3::Y, Vec3::Z, -Vec3::X, -Vec3::Y, -Vec3::Z] {
            assert_eq!(n.iter().filter(|v| **v == axis).count(), 4, "{axis}");
            // And the face's vertices lie on that face plane.
            let plane = c + axis * h;
            for (v, _) in p.iter().zip(&n).filter(|(_, nv)| **nv == axis) {
                assert!((*v - plane).dot(axis).abs() < 1e-6);
            }
        }
        assert_boxes_wound_outward(&mesh, &[c]);
    }

    #[test]
    fn several_boxes_are_wound_outward() {
        let centers = [
            Vec3::ZERO,
            Vec3::new(10.0, 0.5, -4.0),
            Vec3::new(-3.0, 7.0, 2.0),
        ];
        let mut b = MeshBuilder::with_box_capacity(centers.len());
        for (i, c) in centers.iter().enumerate() {
            b.push_box(*c, Vec3::new(0.2 + i as f32, 0.1, 1.3));
        }
        let mesh = b.into_mesh();
        assert_eq!(positions(&mesh).len(), centers.len() * BOX_VERTICES);
        assert_boxes_wound_outward(&mesh, &centers);
    }

    #[test]
    fn flat_faces_up_and_skips_slivers() {
        let mut b = MeshBuilder::colored();
        let square = [Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y];
        b.flat(&square, 0.5, [1.0; 4]);
        // Zero-width ring side: four collinear corners give no triangle.
        let line = [
            Vec2::ZERO,
            Vec2::new(60.0, 2.0),
            Vec2::new(64.0, 2.0 + 4.0 / 30.0),
            Vec2::new(4.0, 4.0 / 30.0),
        ];
        b.flat(&line, 0.5, [1.0; 4]);
        let mesh = b.into_mesh();
        let p = positions(&mesh);
        let tris = triangles(&mesh);
        assert_eq!(
            tris.len(),
            2,
            "square gives 2 triangles, the collinear quad none"
        );
        for t in tris {
            assert!(face_normal(&p, t).y > 0.0, "{t:?} must face +Y");
        }
    }

    #[test]
    fn material_slot_matches_order() {
        for (i, m) in MATERIAL_ORDER.iter().enumerate() {
            assert_eq!(material_slot(*m), i);
        }
    }

    /// Shipped config with steel columns: every material is present, and each mesh holds exactly
    /// that material's blocks in block order.
    #[test]
    fn all_material_fixture() {
        let setup = GameSetup::load(AppMode::Headless, Path::new(ASSETS_ROOT), &Cli::default())
            .unwrap_or_else(|e| panic!("GATE BROKEN: {e}"));
        let mut cfg = (*setup.structure).clone();
        cfg.column.material = Material::Steel;
        let layout = citygen::generate(42, &setup.city).expect("seed 42 generates");
        let building = &layout.buildings[layout.landmarks.tower as usize];
        let s = structure::generate(building, &cfg).expect("tower structure generates");
        let meshes = building_meshes(&s);
        assert_eq!(
            meshes.iter().map(|(m, _, _)| *m).collect::<Vec<_>>(),
            MATERIAL_ORDER.to_vec(),
            "GATE BROKEN unless every material is present"
        );
        for (material, boxes, mesh) in &meshes {
            let blocks: Vec<_> = s
                .blocks()
                .iter()
                .filter(|b| b.material == *material)
                .collect();
            assert_eq!(*boxes as usize, blocks.len(), "{material:?}");
            let mut expected = MeshBuilder::with_box_capacity(blocks.len());
            for b in &blocks {
                expected.push_box(b.center, b.half_extents);
            }
            assert_eq!(
                positions(mesh),
                expected
                    .positions
                    .iter()
                    .map(|p| Vec3::from(*p))
                    .collect::<Vec<_>>(),
                "{material:?}"
            );
            assert_eq!(
                triangles(mesh).len() * 3,
                blocks.len() * BOX_INDICES,
                "{material:?}"
            );
        }
    }

    /// A masked mesh holds exactly the kept boxes of each material, in block order.
    #[test]
    fn masked_meshes_keep_only_the_mask() {
        let setup = GameSetup::load(AppMode::Headless, Path::new(ASSETS_ROOT), &Cli::default())
            .unwrap_or_else(|e| panic!("GATE BROKEN: {e}"));
        let layout = citygen::generate(42, &setup.city).expect("seed 42 generates");
        let s = structure::generate(&layout.buildings[0], &setup.structure)
            .expect("structure generates");
        let n = s.blocks().len();
        assert!(building_meshes_masked(&s, &vec![false; n]).is_empty());
        let mask: Vec<bool> = (0..n).map(|i| i % 3 != 0).collect();
        for (material, boxes, mesh) in building_meshes_masked(&s, &mask) {
            let mut expected = MeshBuilder::with_box_capacity(n);
            let mut kept = 0;
            for (b, _) in s
                .blocks()
                .iter()
                .zip(&mask)
                .filter(|(b, k)| **k && b.material == material)
            {
                expected.push_box(b.center, b.half_extents);
                kept += 1;
            }
            assert_eq!(boxes, kept, "{material:?}");
            assert_eq!(
                positions(&mesh),
                expected
                    .positions
                    .iter()
                    .map(|p| Vec3::from(*p))
                    .collect::<Vec<_>>(),
                "{material:?}"
            );
        }
    }
}
