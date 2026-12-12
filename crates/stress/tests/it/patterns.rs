//! Pattern library laws: the cells of every pattern tile the cube (volume and sampling against
//! the nearest site), stay convex in the cube and after placement, keep their face flags; the
//! placement is a Transform (rotation after a permuted scale), deterministic, and brings a crowded
//! pattern's dense point nearest the contact.

use crate::common;

use common::{shipped_config, tower_with};
use glam::Vec3;
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};
use std::time::Instant;
use stress::{
    PatternConfig, PatternLibrary, Placement, StressConfig, cube_rotations, fragment_seed,
};
use structure::BlockKind;

fn pattern_config() -> PatternConfig {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/game/stress.ron");
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
    StressConfig::from_ron_str(&text)
        .unwrap_or_else(|e| panic!("GATE BROKEN: {path}: {e}"))
        .fragment
        .patterns
}

fn library() -> PatternLibrary {
    let cfg = pattern_config();
    let start = Instant::now();
    let lib = PatternLibrary::generate(&cfg);
    let cells: usize = lib.patterns.iter().map(|p| p.cells.len()).sum();
    println!(
        "PROBE patterns generate count={} cells={cells} ms={:.2}",
        lib.patterns.len(),
        start.elapsed().as_secs_f64() * 1e3
    );
    lib
}

fn unit(rng: &mut impl Rng) -> f32 {
    (rng.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// `p` is inside every face plane of the polygon list within `tol`.
fn inside(faces: &[(Vec<Vec3>, Vec3)], p: Vec3, tol: f32) -> bool {
    faces.iter().all(|(verts, n)| (p - verts[0]).dot(*n) <= tol)
}

/// Newell normal of a polygon (unit).
fn newell(verts: &[Vec3]) -> Vec3 {
    let mut n = Vec3::ZERO;
    for k in 0..verts.len() {
        let (a, b) = (verts[k], verts[(k + 1) % verts.len()]);
        n += Vec3::new(
            (a.y - b.y) * (a.z + b.z),
            (a.z - b.z) * (a.x + b.x),
            (a.x - b.x) * (a.y + b.y),
        );
    }
    n.normalize()
}

fn volume(faces: &[(Vec<Vec3>, Vec3)]) -> f64 {
    let o = faces[0].0[0].as_dvec3();
    let mut v = 0.0;
    for (verts, _) in faces {
        for k in 1..verts.len() - 1 {
            let (a, b, c) = (
                verts[0].as_dvec3() - o,
                verts[k].as_dvec3() - o,
                verts[k + 1].as_dvec3() - o,
            );
            v += a.dot(b.cross(c)) / 6.0;
        }
    }
    v
}

#[test]
fn library_follows_the_config() {
    let cfg = pattern_config();
    let lib = library();
    assert_eq!(lib.patterns.len(), cfg.count as usize);
    for (i, p) in lib.patterns.iter().enumerate() {
        assert_eq!(p.kind, cfg.kinds[i % cfg.kinds.len()]);
        let n = p.cells.len() as u32;
        assert!(
            (cfg.sites_min..=cfg.sites_max).contains(&n),
            "pattern {i}: {n} cells"
        );
        assert_eq!(
            p.dense_point.is_some(),
            p.kind != stress::PatternKind::Uniform
        );
    }
    assert_eq!(
        lib,
        PatternLibrary::generate(&cfg),
        "generation is not deterministic"
    );
}

#[test]
fn cells_tile_the_cube_by_volume() {
    // A site at least `g` from every other site and inside the cube holds a ball of radius
    // `g / 2` cut to at most an octant by the cube: its cell is at least (π / 48) g³.
    let g = pattern_config().min_site_gap;
    let floor = std::f64::consts::PI / 48.0 * g * g * g;
    for (i, p) in library().patterns.iter().enumerate() {
        let sum: f64 = p.cells.iter().map(|c| f64::from(c.volume)).sum();
        let smallest = p
            .cells
            .iter()
            .map(|c| c.volume)
            .fold(f32::INFINITY, f32::min);
        println!(
            "PROBE patterns volume pattern={i} kind={:?} cells={} sum={sum:.7} smallest={smallest:.6}",
            p.kind,
            p.cells.len()
        );
        assert!(
            (sum - 1.0).abs() <= 1e-5,
            "pattern {i}: cell volumes sum to {sum}"
        );
        for c in &p.cells {
            assert!(
                f64::from(c.volume) >= floor * (1.0 - 1e-4),
                "pattern {i}: cell of {} below the gap's floor {floor}",
                c.volume
            );
        }
    }
}

#[test]
fn sampled_points_lie_in_exactly_the_nearest_sites_cell() {
    let mut rng = ChaCha8Rng::seed_from_u64(29);
    for (i, p) in library().patterns.iter().enumerate() {
        let faces: Vec<Vec<(Vec<Vec3>, Vec3)>> = p
            .cells
            .iter()
            .map(|c| {
                c.faces
                    .iter()
                    .map(|f| (f.verts.clone(), f.normal))
                    .collect()
            })
            .collect();
        let mut checked = 0;
        while checked < 2000 {
            let x = Vec3::new(unit(&mut rng), unit(&mut rng), unit(&mut rng)) - 0.5;
            let mut d: Vec<(f32, usize)> = p
                .cells
                .iter()
                .enumerate()
                .map(|(k, c)| (c.site.distance(x), k))
                .collect();
            d.sort_by(|a, b| a.0.total_cmp(&b.0));
            if d[1].0 - d[0].0 < 1e-4 {
                continue;
            }
            let holders: Vec<usize> = (0..faces.len())
                .filter(|&k| inside(&faces[k], x, 1e-6))
                .collect();
            assert_eq!(
                holders,
                vec![d[0].1],
                "pattern {i}: point {x} held by {holders:?}"
            );
            checked += 1;
        }
    }
}

#[test]
fn cells_are_convex_and_keep_their_face_flags() {
    for (i, p) in library().patterns.iter().enumerate() {
        for (k, c) in p.cells.iter().enumerate() {
            assert!(c.hull_points.len() >= 4);
            for f in &c.faces {
                assert!(f.verts.len() >= 3);
                assert!(
                    newell(&f.verts).dot(f.normal) > 0.999,
                    "pattern {i} cell {k}: winding"
                );
                for g in &c.faces {
                    for &v in &g.verts {
                        let s = (v - f.verts[0]).dot(f.normal);
                        assert!(
                            s <= 1e-6,
                            "pattern {i} cell {k}: vertex {v} outside a face by {s}"
                        );
                    }
                }
                let on_cube = f.normal.abs().max_element() > 0.9999
                    && f.verts
                        .iter()
                        .all(|v| (v.abs().max_element() - 0.5).abs() <= 1e-6);
                assert_eq!(on_cube, !f.cut, "pattern {i} cell {k}: face {f:?}");
            }
            let mesh_tris = c.mesh.outer.indices.len() + c.mesh.cut.indices.len();
            let face_tris: usize = c.faces.iter().map(|f| 3 * (f.verts.len() - 2)).sum();
            assert_eq!(mesh_tris, face_tris);
        }
    }
}

fn blocks() -> Vec<(BlockKind, Vec3)> {
    let structure = tower_with(2, 2, &shipped_config());
    let mut out: Vec<(BlockKind, Vec3)> = Vec::new();
    for b in structure.blocks() {
        if !out
            .iter()
            .any(|(k, h)| *k == b.kind && *h == b.half_extents)
        {
            out.push((b.kind, b.half_extents));
        }
    }
    out
}

/// Random points on the block's surface.
fn surface_points(h: Vec3, rng: &mut impl Rng, n: usize) -> Vec<Vec3> {
    (0..n)
        .map(|_| {
            let mut p = (Vec3::new(unit(rng), unit(rng), unit(rng)) * 2.0 - 1.0) * h;
            let axis = (rng.next_u32() % 3) as usize;
            p[axis] = if rng.next_u32().is_multiple_of(2) {
                -h[axis]
            } else {
                h[axis]
            };
            p
        })
        .collect()
}

fn placements(lib: &PatternLibrary) -> Vec<(BlockKind, Vec3, Vec3, u64, Placement)> {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut out = Vec::new();
    for (b, (kind, h)) in blocks().into_iter().enumerate() {
        for (n, c) in surface_points(h, &mut rng, 48).into_iter().enumerate() {
            let seed = fragment_seed(756, b as u32, n as u64);
            out.push((kind, h, c, seed, lib.pick(h, c, seed)));
        }
    }
    out
}

#[test]
fn placement_is_a_transform_and_keeps_cells_convex() {
    let lib = library();
    for (kind, h, c, seed, pl) in placements(&lib) {
        assert_eq!(
            pl,
            lib.pick(h, c, seed),
            "{kind:?}: pick is not deterministic"
        );
        let size = 2.0 * h;
        let tol = 1e-5 * size.max_element();
        let mut total = 0.0;
        for cell in &lib.patterns[pl.pattern as usize].cells {
            let placed: Vec<(Vec<Vec3>, Vec3)> = cell
                .faces
                .iter()
                .map(|f| {
                    let verts: Vec<Vec3> = f.verts.iter().map(|&v| pl.place(v)).collect();
                    for (&v, &w) in f.verts.iter().zip(&verts) {
                        let t = pl.quat * (pl.scale * v);
                        assert!(
                            t.distance(w) <= tol,
                            "{kind:?} rot {}: {t} vs {w}",
                            pl.rotation
                        );
                    }
                    let n = newell(&verts);
                    (verts, n)
                })
                .collect();
            for (verts, n) in &placed {
                for (other, _) in &placed {
                    for &v in other {
                        let s = (v - verts[0]).dot(*n);
                        assert!(
                            s <= tol,
                            "{kind:?} rot {}: placed cell not convex ({s})",
                            pl.rotation
                        );
                    }
                }
            }
            for &v in placed.iter().flat_map(|(vs, _)| vs) {
                assert!(
                    (v.abs() - h).max_element() <= tol,
                    "{kind:?}: {v} leaves the block {h}"
                );
            }
            let v = volume(&placed);
            let share = v / (f64::from(size.x) * f64::from(size.y) * f64::from(size.z));
            assert!(
                (share - f64::from(cell.volume)).abs() <= 1e-5,
                "{kind:?}: share {share} vs {}",
                cell.volume
            );
            total += v;
        }
        let block = f64::from(size.x) * f64::from(size.y) * f64::from(size.z);
        assert!(
            ((total - block) / block).abs() <= 1e-5,
            "{kind:?}: placed volume {total} vs {block}"
        );
    }
}

#[test]
fn dense_point_is_placed_nearest_the_contact() {
    let lib = library();
    let mut crowded = 0;
    let (mut near, mut far) = ((0.0_f64, 0_u32), (0.0_f64, 0_u32));
    for (kind, h, c, _, pl) in placements(&lib) {
        let pattern = &lib.patterns[pl.pattern as usize];
        let size = 2.0 * h;
        if let Some(d) = pattern.dense_point {
            crowded += 1;
            let best = cube_rotations()
                .iter()
                .map(|r| (size * (*r * d)).distance(c))
                .fold(f32::INFINITY, f32::min);
            let got = pl.place(d).distance(c);
            assert!(
                got <= best + 1e-5 * size.length(),
                "{kind:?}: dense point at {got} m, best {best} m"
            );
            for cell in &pattern.cells {
                let slot = if pl.place(cell.centroid).distance(c) <= 0.25 * size.length() {
                    &mut near
                } else {
                    &mut far
                };
                slot.0 += f64::from(cell.volume);
                slot.1 += 1;
            }
        }
    }
    assert!(
        crowded >= 50,
        "GATE BROKEN: only {crowded} crowded placements"
    );
    let (mean_near, mean_far) = (near.0 / f64::from(near.1), far.0 / f64::from(far.1));
    println!(
        "PROBE patterns bias crowded={crowded} near={} mean_near={mean_near:.5} far={} mean_far={mean_far:.5}",
        near.1, far.1
    );
    assert!(mean_near < mean_far, "near {mean_near} vs far {mean_far}");
}

#[test]
fn picks_spread_over_patterns_and_rotations() {
    let lib = library();
    let all = placements(&lib);
    let mut patterns = vec![0_u32; lib.patterns.len()];
    let mut rotations = [0_u32; 24];
    for (.., pl) in &all {
        patterns[pl.pattern as usize] += 1;
        rotations[pl.rotation as usize] += 1;
    }
    println!(
        "PROBE patterns spread picks={} patterns={patterns:?} rotations={rotations:?}",
        all.len()
    );
    assert!(
        patterns.iter().all(|&n| n > 0),
        "unused pattern: {patterns:?}"
    );
    assert!(
        rotations.iter().filter(|&&n| n > 0).count() >= 20,
        "rotations: {rotations:?}"
    );
}
