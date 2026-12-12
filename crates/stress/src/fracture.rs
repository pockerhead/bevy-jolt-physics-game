//! Cuboid fracture of one block: the block box is split recursively, each split along the longest
//! side of the box nearest the contact, at a plane drawn from a ChaCha8 stream and pulled towards
//! the contact by `bias`. Pieces near the contact come out smaller than the far ones. Pure and
//! deterministic: the same box, contact, seed and config give bit-equal pieces.
//!
//! Frame: the block's local frame, centred on the block (the box is `-half_extents..half_extents`).

use crate::config::FragmentConfig;
use glam::{DVec3, Vec3};
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};

/// One quad face of a cuboid piece, vertices counter-clockwise seen from outside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    pub verts: [Vec3; 4],
    /// Outward unit normal.
    pub normal: Vec3,
    /// `true` on a split plane (a fresh cut), `false` on the block's own surface.
    pub cut: bool,
}

/// A cuboid piece of a fractured block.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    /// Centre in the block's local frame, m.
    pub center: Vec3,
    pub half_extents: Vec3,
    /// m³.
    pub volume: f32,
    /// The six faces, in the order -x, +x, -y, +y, -z, +z.
    pub faces: Vec<Face>,
}

/// Triangle mesh arrays: positions, per-vertex normals and counter-clockwise triangle indices.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MeshArrays {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

impl MeshArrays {
    /// Appends a convex polygon (counter-clockwise about `normal`) as a triangle fan.
    pub(crate) fn push_polygon(&mut self, verts: impl IntoIterator<Item = Vec3>, normal: Vec3) {
        let base = self.positions.len() as u32;
        let mut n = 0_u32;
        for v in verts {
            self.positions.push(v.to_array());
            self.normals.push(normal.to_array());
            n += 1;
        }
        for k in 1..n.saturating_sub(1) {
            self.indices.extend([base, base + k, base + k + 1]);
        }
    }
}

/// The mesh of a piece in two groups: faces on the block's surface (the block's material) and cut
/// faces (the fracture material). Positions are relative to the piece's centre.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PieceMesh {
    pub outer: MeshArrays,
    pub cut: MeshArrays,
}

/// Seed of one break: a fixed mixer (splitmix64) over the building's stable id, the block and
/// the hit ordinal, so it does not depend on Rust's hasher.
pub fn fragment_seed(building: u64, block: u32, hit_ordinal: u64) -> u64 {
    let h = splitmix64(building);
    let h = splitmix64(h ^ u64::from(block));
    splitmix64(h ^ hit_ordinal)
}

fn splitmix64(z: u64) -> u64 {
    let z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Uniform in `[0, 1)` from the top 53 bits.
pub(crate) fn unit_f64(rng: &mut impl Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
}

#[derive(Clone, Copy)]
struct Cell {
    lo: DVec3,
    hi: DVec3,
    /// Cut flags of the faces -x, +x, -y, +y, -z, +z.
    cut: [bool; 6],
}

impl Cell {
    fn volume(&self) -> f64 {
        let s = self.hi - self.lo;
        s.x * s.y * s.z
    }

    fn distance_to(&self, p: DVec3) -> f64 {
        p.clamp(self.lo, self.hi).distance(p)
    }
}

/// Splits the block box (`half_extents`) into at most `cfg.pieces_per_block` cuboid pieces.
///
/// Each split takes the splittable box nearest `contact_local` (ties: the larger, then the
/// earlier), cuts it across its longest side at `r + bias (c - r)`, with `r` uniform over the
/// positions that leave both halves at least `min_piece_m` thick and `c` the contact's
/// coordinate, and stops early once no box has a side of `2 min_piece_m`.
pub fn fracture(
    half_extents: Vec3,
    contact_local: Vec3,
    seed: u64,
    cfg: &FragmentConfig,
) -> Vec<Piece> {
    let h = half_extents.as_dvec3();
    let contact = contact_local.as_dvec3().clamp(-h, h);
    let min_side = cfg.min_piece_m;
    let target = cfg.pieces_per_block as usize;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut cells = vec![Cell {
        lo: -h,
        hi: h,
        cut: [false; 6],
    }];
    for _split in 1..target {
        let Some(i) = next_to_split(&cells, contact, min_side) else {
            break;
        };
        let cell = cells[i];
        let size = cell.hi - cell.lo;
        let axis = longest_axis(size);
        let lo = cell.lo[axis] + min_side;
        let hi = cell.hi[axis] - min_side;
        let random = lo + unit_f64(&mut rng) * (hi - lo);
        let plane = (random + cfg.bias * (contact[axis] - random)).clamp(lo, hi);
        let mut a = cell;
        a.hi[axis] = plane;
        a.cut[2 * axis + 1] = true;
        let mut b = cell;
        b.lo[axis] = plane;
        b.cut[2 * axis] = true;
        cells[i] = a;
        cells.push(b);
    }
    cells.iter().map(piece).collect()
}

fn longest_axis(size: DVec3) -> usize {
    let mut axis = 0;
    for k in 1..3 {
        if size[k] > size[axis] {
            axis = k;
        }
    }
    axis
}

fn next_to_split(cells: &[Cell], contact: DVec3, min_side: f64) -> Option<usize> {
    let mut best: Option<(usize, f64, f64)> = None;
    for (i, cell) in cells.iter().enumerate() {
        let size = cell.hi - cell.lo;
        if size[longest_axis(size)] < 2.0 * min_side {
            continue;
        }
        let (d, v) = (cell.distance_to(contact), cell.volume());
        let better = match best {
            None => true,
            Some((_, bd, bv)) => d < bd || (d == bd && v > bv),
        };
        if better {
            best = Some((i, d, v));
        }
    }
    best.map(|(i, _, _)| i)
}

fn piece(cell: &Cell) -> Piece {
    let center = (cell.lo + cell.hi) * 0.5;
    let half = (cell.hi - cell.lo) * 0.5;
    let mut faces = Vec::with_capacity(6);
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for (side, coord) in [(0, cell.lo[axis]), (1, cell.hi[axis])] {
            let corner = |su: f64, sv: f64| {
                let mut p = DVec3::ZERO;
                p[axis] = coord;
                p[u] = if su < 0.0 { cell.lo[u] } else { cell.hi[u] };
                p[v] = if sv < 0.0 { cell.lo[v] } else { cell.hi[v] };
                p.as_vec3()
            };
            // Counter-clockwise about +e_axis (= e_u × e_v); reversed for the -e_axis face.
            let verts = if side == 1 {
                [
                    corner(-1.0, -1.0),
                    corner(1.0, -1.0),
                    corner(1.0, 1.0),
                    corner(-1.0, 1.0),
                ]
            } else {
                [
                    corner(-1.0, -1.0),
                    corner(-1.0, 1.0),
                    corner(1.0, 1.0),
                    corner(1.0, -1.0),
                ]
            };
            let mut normal = Vec3::ZERO;
            normal[axis] = if side == 1 { 1.0 } else { -1.0 };
            faces.push(Face {
                verts,
                normal,
                cut: cell.cut[2 * axis + side],
            });
        }
    }
    Piece {
        center: center.as_vec3(),
        half_extents: half.as_vec3(),
        volume: cell.volume() as f32,
        faces,
    }
}

/// The mesh arrays of a piece, positions relative to its centre.
pub fn piece_mesh(piece: &Piece) -> PieceMesh {
    let mut mesh = PieceMesh::default();
    for face in &piece.faces {
        let group = if face.cut {
            &mut mesh.cut
        } else {
            &mut mesh.outer
        };
        group.push_polygon(face.verts.iter().map(|&v| v - piece.center), face.normal);
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faces_wind_outward() {
        let cfg =
            crate::StressConfig::from_ron_str(include_str!("../../../assets/game/stress.ron"))
                .unwrap()
                .fragment;
        for p in fracture(Vec3::new(0.2, 1.6, 0.2), Vec3::new(0.2, 0.3, 0.0), 7, &cfg) {
            for f in &p.faces {
                let n = (f.verts[1] - f.verts[0]).cross(f.verts[2] - f.verts[0]);
                assert!(n.normalize().dot(f.normal) > 0.999, "{f:?}");
            }
        }
    }
}
