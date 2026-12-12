//! Ground mesh: asphalt over the whole ground, curbs, sidewalks and block interiors (park, plaza,
//! district lot), vertex colored. Ground is not a building, so one mesh is allowed.

use super::geometry::MeshBuilder;
use crate::config::{RenderConfig, Rgb};
use bevy::color::{Color, ColorToComponents};
use bevy::math::Vec2;
use bevy::mesh::Mesh;
use citygen::{CityLayout, CityParams};

fn linear((r, g, b): Rgb) -> [f32; 4] {
    Color::srgb(r, g, b).to_linear().to_f32_array()
}

pub fn ground_mesh(layout: &CityLayout, params: &CityParams, render: &RenderConfig) -> Mesh {
    let palette = &render.palette;
    let mut builder = MeshBuilder::colored();
    let half = layout.ground_size / 2.0;
    builder.flat(
        &[
            Vec2::new(-half, -half),
            Vec2::new(half, -half),
            Vec2::new(half, half),
            Vec2::new(-half, half),
        ],
        0.0,
        linear(palette.asphalt),
    );
    let curb_h = params.roads.curb_height;
    let (curb, sidewalk) = (linear(palette.curb), linear(palette.sidewalk));
    for (id, block) in layout.blocks.iter().enumerate() {
        if block.curb.len() < 3 {
            continue;
        }
        let n = block.curb.len();
        for k in 0..n {
            builder.wall(block.curb[k], block.curb[(k + 1) % n], (0.0, curb_h), curb);
        }
        if block.inner.is_empty() {
            builder.flat(&block.curb, curb_h, sidewalk);
            continue;
        }
        assert_eq!(
            block.inner.len(),
            n,
            "city block {id}: inner and curb outlines differ in length"
        );
        for k in 0..n {
            let next = (k + 1) % n;
            let ring = [
                block.curb[k],
                block.curb[next],
                block.inner[next],
                block.inner[k],
            ];
            builder.flat(&ring, curb_h, sidewalk);
        }
        let inner = if block.is_park {
            palette.park
        } else if id as u32 == layout.landmarks.plaza {
            palette.plaza
        } else {
            palette
                .lot
                .get(layout.districts[block.district as usize].kind)
        };
        builder.flat(&block.inner, curb_h, linear(inner));
    }
    builder.into_mesh()
}

#[cfg(test)]
mod tests {
    use super::super::geometry::testing::*;
    use super::*;
    use crate::AppMode;
    use crate::config::{ASSETS_ROOT, Cli, GameSetup};
    use bevy::math::Vec3;
    use std::path::Path;

    #[test]
    fn ground_faces_up_and_curbs_face_out() {
        let setup = GameSetup::load(AppMode::Headless, Path::new(ASSETS_ROOT), &Cli::default())
            .unwrap_or_else(|e| panic!("GATE BROKEN: {e}"));
        let layout = citygen::generate(setup.seed, &setup.city).expect("shipped seed generates");
        let mesh = ground_mesh(&layout, &setup.city, &setup.render);
        let (p, n) = (positions(&mesh), normals(&mesh));
        let tris = triangles(&mesh);
        let half = layout.ground_size / 2.0;
        // Asphalt quad: the first two triangles, at y = 0, facing +Y, spanning the ground.
        for &t in &tris[..2] {
            let f = face_normal(&p, t);
            assert!(f.y > 0.0 && f.x == 0.0 && f.z == 0.0, "asphalt {t:?}: {f}");
            assert!(t.iter().all(|&v| p[v].y == 0.0));
        }
        for v in &p[..4] {
            assert_eq!(v.x.abs(), half);
            assert_eq!(v.z.abs(), half);
        }
        // Every triangle agrees with its vertex normals; flats face +Y, walls are vertical.
        let curb_h = setup.city.roads.curb_height;
        let (mut flats_at_curb, mut walls) = (0, 0);
        for &t in &tris {
            let f = face_normal(&p, t);
            assert!(f.length() > 0.0, "degenerate {t:?}: {:?}", t.map(|v| p[v]));
            for &v in &t {
                assert!(f.dot(n[v]) > 0.0, "{t:?} disagrees with normal of {v}");
            }
            if f.y.abs() <= 1e-6 * f.length() {
                walls += 1;
            } else {
                assert!(f.y > 0.0, "flat triangle {t:?} faces down");
                if p[t[0]].y == curb_h {
                    flats_at_curb += 1;
                }
            }
        }
        assert!(
            flats_at_curb > 0 && walls > 0,
            "GATE BROKEN: no sidewalk or curb triangles"
        );
        // Curb walls of one sample block face away from the block centroid.
        let block = layout
            .blocks
            .iter()
            .find(|b| b.curb.len() >= 3)
            .expect("GATE BROKEN: no city block with a curb");
        let c = citygen::centroid(&block.curb);
        let centroid = Vec3::new(c.x, 0.0, c.y);
        let mut sample = MeshBuilder::colored();
        let k = block.curb.len();
        for i in 0..k {
            sample.wall(
                block.curb[i],
                block.curb[(i + 1) % k],
                (0.0, curb_h),
                [1.0; 4],
            );
        }
        let sample = sample.into_mesh();
        let sp = positions(&sample);
        for t in triangles(&sample) {
            let mid = (sp[t[0]] + sp[t[1]] + sp[t[2]]) / 3.0;
            assert!(
                face_normal(&sp, t).dot(mid - centroid) > 0.0,
                "curb wall {t:?} faces inward"
            );
        }
    }
}
