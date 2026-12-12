//! Low-poly spider part meshes: flat-shaded tapered boxes for leg segments, boxes for the body.

use crate::building_mesh::geometry::MeshBuilder;
use bevy::asset::RenderAssetUsages;
use bevy::math::Vec3;
use bevy::mesh::{Indices, Mesh, PrimitiveTopology};

/// A leg segment along local +Y from `y = 0` to `y = length`: square cross-section of half side
/// `root_half` at the root, `tip_half` at the tip, one normal per face. A tip of zero closes the
/// segment to a point (no top face).
pub fn tapered_box(length: f32, root_half: f32, tip_half: f32) -> Mesh {
    let (r, t) = (root_half, tip_half);
    let square = |h: f32, y: f32| {
        [
            Vec3::new(-h, y, -h),
            Vec3::new(h, y, -h),
            Vec3::new(h, y, h),
            Vec3::new(-h, y, h),
        ]
    };
    let (bottom, top) = (square(r, 0.0), square(t, length));
    let center = Vec3::new(0.0, length / 2.0, 0.0);
    let mut faces: Vec<Vec<Vec3>> = vec![bottom.to_vec()];
    if t > 0.0 {
        faces.push(top.to_vec());
    }
    for i in 0..4 {
        let j = (i + 1) % 4;
        let mut side = vec![bottom[i], bottom[j], top[j]];
        if t > 0.0 {
            side.push(top[i]);
        }
        faces.push(side);
    }
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();
    for mut face in faces {
        // Newell normal; reversed when it points into the segment.
        let mut normal = Vec3::ZERO;
        for (k, a) in face.iter().enumerate() {
            let b = face[(k + 1) % face.len()];
            normal += a.cross(b);
        }
        let centroid = face.iter().sum::<Vec3>() / face.len() as f32;
        if normal.dot(centroid - center) < 0.0 {
            face.reverse();
            normal = -normal;
        }
        let normal = normal.normalize();
        let base = u32::try_from(positions.len()).expect("a part has few vertices");
        for p in &face {
            positions.push(p.to_array());
            normals.push(normal.to_array());
        }
        for k in 1..face.len() as u32 - 1 {
            indices.extend([base, base + k, base + k + 1]);
        }
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_indices(Indices::U32(indices))
}

/// A body segment: an axis-aligned box centred on the origin.
pub fn body_box(half_extents: Vec3) -> Mesh {
    let mut builder = MeshBuilder::with_box_capacity(1);
    builder.push_box(Vec3::ZERO, half_extents);
    builder.into_mesh()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::building_mesh::geometry::testing::{face_normal, normals, positions, triangles};

    fn assert_wound_with_normals(what: &str, mesh: &Mesh) {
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

    #[test]
    fn tapered_box_spans_its_length_and_is_wound_outward() {
        for (length, root, tip, vertices, tris) in [
            (8.0, 0.3, 0.2, 24, 12),
            (3.0, 0.1, 0.0, 16, 6),
            (2.0, 0.2, 0.2, 24, 12),
        ] {
            let what = format!("tapered_box({length}, {root}, {tip})");
            let mesh = tapered_box(length, root, tip);
            let p = positions(&mesh);
            assert_eq!(p.len(), vertices, "{what}");
            assert_eq!(triangles(&mesh).len(), tris, "{what}");
            let (min_y, max_y) = p.iter().fold((f32::MAX, f32::MIN), |(lo, hi), v| {
                (lo.min(v.y), hi.max(v.y))
            });
            assert_eq!((min_y, max_y), (0.0, length), "{what}");
            let max_x = p.iter().map(|v| v.x.abs()).fold(0.0, f32::max);
            assert_eq!(max_x, root.max(tip), "{what}");
            assert_wound_with_normals(&what, &mesh);
        }
    }

    #[test]
    fn body_box_is_wound_outward() {
        let mesh = body_box(Vec3::new(1.5, 1.0, 2.0));
        assert_eq!(positions(&mesh).len(), 24);
        assert_wound_with_normals("body_box", &mesh);
    }
}
