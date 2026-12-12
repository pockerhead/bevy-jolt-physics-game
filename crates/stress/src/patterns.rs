//! The fracture pattern library: Voronoi cell sets of the unit cube `[-0.5, 0.5]³`, generated once
//! (at load) from a fixed seed, and the per-break placement of one pattern on a block.
//!
//! A cell is the cube clipped by the bisector half-spaces of the other sites (the Voro++ method);
//! it is convex and stays convex under the placement, which is one of the cube's 24 rotations
//! followed by the non-uniform scale to the block's sides. Hull points and meshes are built once
//! per cell; a break only picks a pattern and a rotation, so it costs no clipping or hull cooking.
//! A cell's volume is its share of the cube, and so of the block (the placement scales every
//! volume by the block's volume).
//!
//! Crowded patterns (`Corner`, `Face`) put part of their sites around a dense point; the
//! placement picks, among the rotations that bring the dense point nearest the contact, one by
//! the break's seed.

use crate::config::{PatternConfig, PatternKind};
use crate::fracture::{MeshArrays, PieceMesh, unit_f64};
use glam::{DVec3, Mat3, Quat, Vec3};
use rand_chacha::{
    ChaCha8Rng,
    rand_core::{Rng, SeedableRng},
};

/// Vertices closer than this are merged, in cube units (stated tolerance of the clipping).
pub const MERGE_TOLERANCE: f64 = 1e-6;
/// Sites keep this distance from the cube's faces, in cube units.
const SITE_MARGIN: f64 = 1e-3;
/// Retries of one site that lands closer than `min_site_gap` to another before it is dropped.
const SITE_ATTEMPTS: u32 = 64;

/// A convex polygon of a cell, vertices counter-clockwise about its outward normal.
#[derive(Clone, Debug, PartialEq)]
pub struct CellFace {
    /// In cube coordinates.
    pub verts: Vec<Vec3>,
    pub normal: Vec3,
    /// `true` on a bisector (a fresh cut), `false` on the cube's surface.
    pub cut: bool,
}

/// One convex cell of a pattern, in cube coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct PatternCell {
    pub site: Vec3,
    pub centroid: Vec3,
    /// Share of the cube's volume.
    pub volume: f32,
    pub faces: Vec<CellFace>,
    /// The distinct vertices relative to the centroid: the input of a convex hull shape.
    pub hull_points: Vec<Vec3>,
    /// Outer and cut faces, positions relative to the centroid.
    pub mesh: PieceMesh,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Pattern {
    pub kind: PatternKind,
    /// The point the crowded sites gather around (`None` for `Uniform`).
    pub dense_point: Option<Vec3>,
    pub cells: Vec<PatternCell>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PatternLibrary {
    pub patterns: Vec<Pattern>,
}

/// One break's choice: a pattern, a cube rotation and the scale that fit it to the block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    pub pattern: u32,
    /// Index into [`cube_rotations`].
    pub rotation: u8,
    /// The rotation as a quaternion, for a child `Transform`.
    pub quat: Quat,
    /// Scale applied before the rotation (a `Transform`'s order): `quat * (scale * p)` equals
    /// `block_size * (R p)`. A cube rotation permutes axes, so this is the block size permuted.
    pub scale: Vec3,
    /// The block's full sides, m.
    pub block_size: Vec3,
}

impl Placement {
    /// A cube point in the block's local frame: rotate, then scale to the block's sides.
    pub fn place(&self, p: Vec3) -> Vec3 {
        self.block_size * (cube_rotations()[self.rotation as usize] * p)
    }
}

/// The 24 proper rotations of the cube as signed permutation matrices, identity first, in a
/// fixed order.
pub fn cube_rotations() -> &'static [Mat3; 24] {
    static ROTATIONS: std::sync::OnceLock<[Mat3; 24]> = std::sync::OnceLock::new();
    ROTATIONS.get_or_init(|| {
        const PERMS: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        let mut out = Vec::with_capacity(24);
        for perm in PERMS {
            for signs in 0..8_u32 {
                let mut cols = [Vec3::ZERO; 3];
                for (k, col) in cols.iter_mut().enumerate() {
                    col[perm[k]] = if signs & (1 << k) == 0 { 1.0 } else { -1.0 };
                }
                let m = Mat3::from_cols(cols[0], cols[1], cols[2]);
                if m.determinant() > 0.0 {
                    out.push(m);
                }
            }
        }
        out.try_into().expect("24 proper cube rotations")
    })
}

impl PatternLibrary {
    /// Generates `cfg.count` patterns; pattern `i` draws from its own stream of `cfg.seed`.
    pub fn generate(cfg: &PatternConfig) -> Self {
        let patterns = (0..cfg.count).map(|i| generate_pattern(cfg, i)).collect();
        Self { patterns }
    }

    /// Picks a pattern and a rotation for a break of a block with `half_extents`, hit at
    /// `contact_local` (block frame), from the break's `seed`.
    pub fn pick(&self, half_extents: Vec3, contact_local: Vec3, seed: u64) -> Placement {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let pattern = (rng.next_u64() % self.patterns.len() as u64) as usize;
        let block_size = 2.0 * half_extents;
        let rotations = cube_rotations();
        let candidates: Vec<u8> = match self.patterns[pattern].dense_point {
            None => (0..24).collect(),
            Some(d) => {
                let dist: Vec<f32> = rotations
                    .iter()
                    .map(|r| (block_size * (*r * d)).distance(contact_local))
                    .collect();
                let min = dist.iter().copied().fold(f32::INFINITY, f32::min);
                let tie = min + MERGE_TOLERANCE as f32 * block_size.length();
                (0..24_u8).filter(|&k| dist[k as usize] <= tie).collect()
            }
        };
        let rotation = candidates[(rng.next_u64() % candidates.len() as u64) as usize];
        let r = rotations[rotation as usize];
        Placement {
            pattern: pattern as u32,
            rotation,
            quat: Quat::from_mat3(&r),
            scale: (r.transpose() * block_size).abs(),
            block_size,
        }
    }
}

fn generate_pattern(cfg: &PatternConfig, index: u32) -> Pattern {
    let mut rng =
        ChaCha8Rng::seed_from_u64(cfg.seed ^ u64::from(index).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let kind = cfg.kinds[index as usize % cfg.kinds.len()];
    let span = u64::from(cfg.sites_max - cfg.sites_min + 1);
    let n = cfg.sites_min + (rng.next_u64() % span) as u32;
    let lo = -0.5 + SITE_MARGIN;
    let hi = 0.5 - SITE_MARGIN;
    let dense_point = match kind {
        PatternKind::Uniform => None,
        PatternKind::Corner => Some(DVec3::splat(-0.5)),
        PatternKind::Face => {
            let reach = 0.5 * (1.0 - cfg.dense_radius);
            let mut along = || -reach + 2.0 * reach * unit_f64(&mut rng);
            Some(DVec3::new(along(), -0.5, along()))
        }
    };
    let dense_sites = match dense_point {
        None => 0,
        Some(_) => (cfg.dense_share * f64::from(n)).round() as u32,
    };
    let mut sites: Vec<DVec3> = Vec::with_capacity(n as usize);
    for s in 0..n {
        for _ in 0..SITE_ATTEMPTS {
            let site = match dense_point {
                Some(d) if s < dense_sites => {
                    let u = unit_f64(&mut rng);
                    let offset = unit_direction(&mut rng) * (cfg.dense_radius * u * u);
                    reflect_into_cube(d + offset).clamp(DVec3::splat(lo), DVec3::splat(hi))
                }
                _ => DVec3::new(
                    lo + (hi - lo) * unit_f64(&mut rng),
                    lo + (hi - lo) * unit_f64(&mut rng),
                    lo + (hi - lo) * unit_f64(&mut rng),
                ),
            };
            if sites.iter().all(|o| o.distance(site) >= cfg.min_site_gap) {
                sites.push(site);
                break;
            }
        }
    }
    let cells = (0..sites.len()).map(|i| build_cell(&sites, i)).collect();
    Pattern {
        kind,
        dense_point: dense_point.map(|d| d.as_vec3()),
        cells,
    }
}

/// A unit vector by rejection sampling of the ball.
fn unit_direction(rng: &mut impl Rng) -> DVec3 {
    loop {
        let v = DVec3::new(
            2.0 * unit_f64(rng) - 1.0,
            2.0 * unit_f64(rng) - 1.0,
            2.0 * unit_f64(rng) - 1.0,
        );
        let len2 = v.length_squared();
        if len2 > 1e-6 && len2 <= 1.0 {
            return v / len2.sqrt();
        }
    }
}

/// Mirrors a point that left the cube (by at most one cube side) back across the face it crossed.
fn reflect_into_cube(p: DVec3) -> DVec3 {
    let r = |x: f64| {
        if x < -0.5 {
            -1.0 - x
        } else if x > 0.5 {
            1.0 - x
        } else {
            x
        }
    };
    DVec3::new(r(p.x), r(p.y), r(p.z))
}

#[derive(Clone, Debug)]
struct Polygon {
    verts: Vec<DVec3>,
    normal: DVec3,
    cut: bool,
}

fn unit_cube() -> Vec<Polygon> {
    let mut faces = Vec::with_capacity(6);
    for axis in 0..3 {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for sign in [-1.0, 1.0] {
            let corner = |a: f64, b: f64| {
                let mut p = DVec3::ZERO;
                p[axis] = 0.5 * sign;
                p[u] = 0.5 * a;
                p[v] = 0.5 * b;
                p
            };
            let mut verts = vec![
                corner(-1.0, -1.0),
                corner(1.0, -1.0),
                corner(1.0, 1.0),
                corner(-1.0, 1.0),
            ];
            if sign < 0.0 {
                verts.reverse();
            }
            let mut normal = DVec3::ZERO;
            normal[axis] = sign;
            faces.push(Polygon {
                verts,
                normal,
                cut: false,
            });
        }
    }
    faces
}

/// The cell of site `i`: the cube clipped by the bisector of every other site, in ascending order.
fn build_cell(sites: &[DVec3], i: usize) -> PatternCell {
    let s = sites[i];
    let mut faces = unit_cube();
    for (j, &o) in sites.iter().enumerate() {
        if j == i {
            continue;
        }
        let n = (o - s).normalize();
        faces = clip(&faces, n, n.dot((s + o) * 0.5));
    }
    finish_cell(s, &faces)
}

/// Keeps the part of the convex polyhedron with `x · n <= d`, closing it with a cap on the plane.
fn clip(faces: &[Polygon], n: DVec3, d: f64) -> Vec<Polygon> {
    let side = |p: DVec3| p.dot(n) - d;
    let all = || faces.iter().flat_map(|f| f.verts.iter().copied());
    if all().all(|p| side(p) <= MERGE_TOLERANCE) {
        return faces.to_vec();
    }
    if all().all(|p| side(p) >= -MERGE_TOLERANCE) {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(faces.len() + 1);
    let mut cap: Vec<DVec3> = Vec::new();
    for face in faces {
        let mut verts: Vec<DVec3> = Vec::with_capacity(face.verts.len() + 1);
        let count = face.verts.len();
        for k in 0..count {
            let p = face.verts[k];
            let q = face.verts[(k + 1) % count];
            let (dp, dq) = (side(p), side(q));
            if dp <= MERGE_TOLERANCE {
                push_unique(&mut verts, p);
                if dp >= -MERGE_TOLERANCE {
                    push_unique(&mut cap, p);
                }
            }
            if (dp < -MERGE_TOLERANCE && dq > MERGE_TOLERANCE)
                || (dp > MERGE_TOLERANCE && dq < -MERGE_TOLERANCE)
            {
                let x = p + (q - p) * (dp / (dp - dq));
                push_unique(&mut verts, x);
                push_unique(&mut cap, x);
            }
        }
        if verts.len() > 2 && verts[0].distance(verts[verts.len() - 1]) <= MERGE_TOLERANCE {
            verts.pop();
        }
        if verts.len() >= 3 {
            out.push(Polygon {
                verts,
                normal: face.normal,
                cut: face.cut,
            });
        }
    }
    if cap.len() >= 3 {
        out.push(Polygon {
            verts: sort_about(&cap, n),
            normal: n,
            cut: true,
        });
    }
    out
}

fn push_unique(list: &mut Vec<DVec3>, p: DVec3) {
    if list.iter().all(|q| q.distance(p) > MERGE_TOLERANCE) {
        list.push(p);
    }
}

/// Orders coplanar points of a convex polygon counter-clockwise about `n`.
fn sort_about(points: &[DVec3], n: DVec3) -> Vec<DVec3> {
    let c = points.iter().copied().sum::<DVec3>() / points.len() as f64;
    let u = n.any_orthonormal_vector();
    let v = n.cross(u);
    let mut keyed: Vec<(f64, DVec3)> = points
        .iter()
        .map(|&p| ((p - c).dot(v).atan2((p - c).dot(u)), p))
        .collect();
    keyed.sort_by(|a, b| a.0.total_cmp(&b.0));
    keyed.into_iter().map(|(_, p)| p).collect()
}

fn finish_cell(site: DVec3, faces: &[Polygon]) -> PatternCell {
    // Volume and centroid from the fan tetrahedra of every face against a reference vertex.
    let origin = faces[0].verts[0];
    let mut volume = 0.0;
    let mut moment = DVec3::ZERO;
    for f in faces {
        for k in 1..f.verts.len() - 1 {
            let (a, b, c) = (
                f.verts[0] - origin,
                f.verts[k] - origin,
                f.verts[k + 1] - origin,
            );
            let v = a.dot(b.cross(c)) / 6.0;
            volume += v;
            moment += v * (a + b + c) / 4.0;
        }
    }
    let centroid = origin + moment / volume;
    let mut hull: Vec<DVec3> = Vec::new();
    for f in faces {
        for &p in &f.verts {
            push_unique(&mut hull, p);
        }
    }
    let mut mesh = PieceMesh::default();
    for f in faces {
        let group: &mut MeshArrays = if f.cut {
            &mut mesh.cut
        } else {
            &mut mesh.outer
        };
        group.push_polygon(
            f.verts.iter().map(|&p| (p - centroid).as_vec3()),
            f.normal.as_vec3(),
        );
    }
    PatternCell {
        site: site.as_vec3(),
        centroid: centroid.as_vec3(),
        volume: volume as f32,
        faces: faces
            .iter()
            .map(|f| CellFace {
                verts: f.verts.iter().map(|p| p.as_vec3()).collect(),
                normal: f.normal.as_vec3(),
                cut: f.cut,
            })
            .collect(),
        hull_points: hull.iter().map(|&p| (p - centroid).as_vec3()).collect(),
        mesh,
    }
}
