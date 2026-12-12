//! Cuboid fracture laws: volume, containment, smallest side, determinism, bias towards the
//! contact, face flags, and the mesh groups.

use crate::common;

use common::{shipped_config, tower_with};
use stress::{FragmentConfig, Piece, StressConfig, fracture, fragment_seed, piece_mesh};
use structure::BlockKind;

use glam::Vec3;

fn fragment_config() -> FragmentConfig {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/game/stress.ron");
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
    StressConfig::from_ron_str(&text)
        .unwrap_or_else(|e| panic!("GATE BROKEN: {path}: {e}"))
        .fragment
}

/// One block shape per kind of the shipped structure (a 2x2-bay, 2-floor tower).
fn shapes() -> Vec<(BlockKind, Vec3)> {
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
    assert!(
        [
            BlockKind::Column,
            BlockKind::Slab,
            BlockKind::WallPanel,
            BlockKind::Window
        ]
        .iter()
        .all(|k| out.iter().any(|(o, _)| o == k)),
        "GATE BROKEN: corpus misses a block kind: {out:?}"
    );
    out
}

/// Contact points on the block's surface: the six face centres and points a quarter in from
/// the corners of the largest face.
fn contacts(h: Vec3) -> Vec<Vec3> {
    let mut out = Vec::new();
    for axis in 0..3 {
        for s in [-1.0, 1.0] {
            let mut p = Vec3::ZERO;
            p[axis] = s * h[axis];
            out.push(p);
        }
    }
    let thin = (0..3).min_by(|&a, &b| h[a].total_cmp(&h[b])).unwrap();
    let (u, v) = ((thin + 1) % 3, (thin + 2) % 3);
    for (su, sv) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let mut p = Vec3::ZERO;
        p[thin] = h[thin];
        p[u] = 0.5 * su * h[u];
        p[v] = 0.5 * sv * h[v];
        out.push(p);
    }
    out
}

/// Every (shape, contact, seed) case of the corpus with its pieces.
fn corpus(cfg: &FragmentConfig) -> Vec<(BlockKind, Vec3, Vec3, u64, Vec<Piece>)> {
    let mut out = Vec::new();
    for (block, (kind, h)) in shapes().into_iter().enumerate() {
        for c in contacts(h) {
            for ordinal in 0..8 {
                let seed = fragment_seed(1217, block as u32, ordinal);
                out.push((kind, h, c, seed, fracture(h, c, seed, cfg)));
            }
        }
    }
    out
}

#[test]
fn volume_sums_to_the_block() {
    let cfg = fragment_config();
    for (kind, h, c, seed, pieces) in corpus(&cfg) {
        let block = 8.0 * f64::from(h.x) * f64::from(h.y) * f64::from(h.z);
        let sum: f64 = pieces.iter().map(|p| f64::from(p.volume)).sum();
        let from_sides: f64 = pieces
            .iter()
            .map(|p| {
                8.0 * f64::from(p.half_extents.x)
                    * f64::from(p.half_extents.y)
                    * f64::from(p.half_extents.z)
            })
            .sum();
        for (what, v) in [("volume", sum), ("sides", from_sides)] {
            assert!(
                ((v - block) / block).abs() <= 1e-5,
                "{kind:?} {h} contact {c} seed {seed}: {what} sum {v} vs block {block}"
            );
        }
    }
}

#[test]
fn pieces_stay_inside_and_keep_the_smallest_side() {
    let cfg = fragment_config();
    let min = cfg.min_piece_m as f32;
    for (kind, h, c, seed, pieces) in corpus(&cfg) {
        for p in &pieces {
            for k in 0..3 {
                let (lo, hi) = (
                    p.center[k] - p.half_extents[k],
                    p.center[k] + p.half_extents[k],
                );
                assert!(
                    lo >= -h[k] - 1e-6 && hi <= h[k] + 1e-6,
                    "{kind:?} contact {c} seed {seed}: piece {p:?} leaves the box"
                );
                let side = 2.0 * p.half_extents[k];
                assert!(
                    side >= min.min(2.0 * h[k]) - 1e-5,
                    "{kind:?} contact {c} seed {seed}: side {side} below {min}"
                );
            }
        }
        // A block with a side of 2 x min_piece_m is split until the piece count is reached.
        if (0..3).any(|k| 2.0 * h[k] >= 2.0 * min * cfg.pieces_per_block as f32) {
            assert_eq!(pieces.len(), cfg.pieces_per_block as usize, "{kind:?} {h}");
        }
    }
}

#[test]
fn same_seed_same_pieces_other_ordinal_other_pieces() {
    let cfg = fragment_config();
    for (kind, h, c, seed, pieces) in corpus(&cfg) {
        let again = fracture(h, c, seed, &cfg);
        let bits = |ps: &[Piece]| -> Vec<u32> {
            ps.iter()
                .flat_map(|p| {
                    p.center
                        .to_array()
                        .into_iter()
                        .chain(p.half_extents.to_array())
                })
                .map(f32::to_bits)
                .collect()
        };
        assert_eq!(
            bits(&pieces),
            bits(&again),
            "{kind:?} contact {c} seed {seed}"
        );
        assert_eq!(pieces, again);
    }
    let (_, h) = shapes()
        .into_iter()
        .find(|(k, _)| *k == BlockKind::Column)
        .unwrap();
    let c = Vec3::new(h.x, 0.0, 0.0);
    let first = fracture(h, c, fragment_seed(5, 3, 0), &cfg);
    for ordinal in 1..16 {
        let other = fracture(h, c, fragment_seed(5, 3, ordinal), &cfg);
        assert_ne!(first, other, "hit ordinal {ordinal} repeats ordinal 0");
    }
}

#[test]
fn pieces_near_the_contact_are_smaller() {
    let cfg = fragment_config();
    let mut checked = 0;
    for (kind, h) in shapes() {
        let (mut near, mut far) = ((0.0, 0_u32), (0.0, 0_u32));
        // The piece holding the contact against the mean piece: below 1 only with a pull towards
        // the contact (an unbiased split puts a surface point in a larger piece more often).
        let (mut held_ratio, mut cases) = (0.0, 0_u32);
        for (k, hh, c, _, pieces) in corpus(&cfg) {
            if k != kind || hh != h {
                continue;
            }
            let held = pieces
                .iter()
                .filter(|p| ((c - p.center).abs() - p.half_extents).max_element() <= 1e-6)
                .map(|p| f64::from(p.volume))
                .fold(f64::INFINITY, f64::min);
            let mean =
                pieces.iter().map(|p| f64::from(p.volume)).sum::<f64>() / pieces.len() as f64;
            assert!(held.is_finite(), "GATE BROKEN: no piece holds contact {c}");
            held_ratio += held / mean;
            cases += 1;
            for p in &pieces {
                let slot = if p.center.distance(c) <= 1.0 {
                    &mut near
                } else {
                    &mut far
                };
                slot.0 += f64::from(p.volume);
                slot.1 += 1;
            }
        }
        if near.1 == 0 || far.1 == 0 {
            continue;
        }
        let (mean_near, mean_far) = (near.0 / f64::from(near.1), far.0 / f64::from(far.1));
        let held_ratio = held_ratio / f64::from(cases);
        println!(
            "PROBE fracture bias kind={kind:?} h={h} near={} mean_near={mean_near:.5} far={} mean_far={mean_far:.5} held_over_mean={held_ratio:.3}",
            near.1, far.1
        );
        assert!(
            mean_near < mean_far,
            "{kind:?} {h}: near {mean_near} vs far {mean_far}"
        );
        assert!(
            held_ratio < 1.0,
            "{kind:?} {h}: the contact's piece is {held_ratio} x the mean piece"
        );
        checked += 1;
    }
    assert!(
        checked >= 2,
        "GATE BROKEN: only {checked} shapes have pieces both near and far"
    );
}

#[test]
fn outer_faces_lie_on_the_box_and_cut_faces_on_a_split() {
    let cfg = fragment_config();
    for (kind, h, c, seed, pieces) in corpus(&cfg) {
        for (i, p) in pieces.iter().enumerate() {
            assert_eq!(p.faces.len(), 6);
            for f in &p.faces {
                let axis = (0..3).find(|&k| f.normal[k] != 0.0).unwrap();
                let coord = f.verts[0][axis];
                assert!(
                    f.verts.iter().all(|v| v[axis] == coord),
                    "{f:?} not axis-aligned"
                );
                let on_box = coord.abs() == h[axis];
                assert_eq!(
                    on_box, !f.cut,
                    "{kind:?} contact {c} seed {seed}: face {f:?} cut={} on_box={on_box}",
                    f.cut
                );
                if f.cut {
                    let covered = pieces.iter().enumerate().any(|(j, q)| {
                        j != i
                            && q.faces.iter().any(|g| {
                                g.cut
                                    && g.normal == -f.normal
                                    && g.verts[0][axis] == coord
                                    && overlaps(f, g, axis)
                            })
                    });
                    assert!(
                        covered,
                        "{kind:?} seed {seed}: cut face {f:?} has no piece across"
                    );
                }
            }
        }
    }
}

fn overlaps(f: &stress::Face, g: &stress::Face, axis: usize) -> bool {
    (0..3).filter(|&k| k != axis).all(|k| {
        let span = |x: &stress::Face| {
            let lo = x.verts.iter().map(|v| v[k]).fold(f32::INFINITY, f32::min);
            let hi = x
                .verts
                .iter()
                .map(|v| v[k])
                .fold(f32::NEG_INFINITY, f32::max);
            (lo, hi)
        };
        let ((a0, a1), (b0, b1)) = (span(f), span(g));
        a0.max(b0) < a1.min(b1)
    })
}

#[test]
fn mesh_groups_follow_the_face_flags() {
    let cfg = fragment_config();
    for (_, _, _, _, pieces) in corpus(&cfg) {
        for p in &pieces {
            let mesh = piece_mesh(p);
            let cut = p.faces.iter().filter(|f| f.cut).count();
            assert_eq!(mesh.cut.indices.len(), 6 * cut);
            assert_eq!(mesh.outer.indices.len(), 6 * (6 - cut));
            for group in [&mesh.outer, &mesh.cut] {
                assert_eq!(group.positions.len(), group.normals.len());
                for v in &group.positions {
                    let v = Vec3::from_array(*v);
                    assert!(
                        (v.abs() - p.half_extents).max_element() <= 1e-5,
                        "{v} outside {p:?}"
                    );
                }
            }
        }
    }
}
