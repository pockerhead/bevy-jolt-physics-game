//! Pattern-library pieces of model D (TASK-029 S6b): a t10x2x2 demolished at a level-5 column with
//! the shipped `fragment.mode: Pattern`.
//! - TILE_LAW, in the update of the fragment decision (pieces posed, no body yet): per fragment
//!   block the piece masses sum to the block's, every placed cell (the library cell's faces under
//!   the piece's `Transform`) lies inside the block's box, and sampled points of the box lie in
//!   exactly one placed cell (no gap, no overlap).
//! - HULL_LAW, in the update each piece first has a native body: a ray at the centre of every face
//!   of its placed cell (but slivers, whose centre lies within `HULL_TOL` of an edge), cast from
//!   outside along the face's inward normal, enters the piece's native shape at the face plane (the
//!   collider is the cell's hull under the piece's scale).
//! - PICK_LAW (`pattern_pieces_determinism`): two runs of the scene place the same cells at the same
//!   poses.

use super::hits::synthetic;
use crate::common::model_c::spawn_tower;
use crate::common::model_d::*;
use crate::common::{body_of, steps};
use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use game::destruction::LogEntry;
use game::destruction::stress::{FragmentBody, PieceLibrary, PieceShape};
use oxijolt_bevy::{SpatialQuery, SpatialQueryFilter};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use structure::Structure;

pub const TILE_LAW: &str = "pattern pieces tile their block";
pub const HULL_LAW: &str = "pattern pieces are their cells natively";
pub const PICK_LAW: &str = "pattern picks are deterministic";

/// Sampled points per fragment block.
const SAMPLES: usize = 2048;
/// Distance from a cell face within which a sample counts on both sides, m.
const SAMPLE_TOL: f32 = 1e-4;
/// A ray enters the native shape within this distance of its placed face, m (Jolt's hull builder
/// drops points within 1e-3 cube units of the hull; the largest block side is 4 m).
const HULL_TOL: f32 = 0.01;
/// The ray starts this far outside the face, m.
const RAY_OUT: f32 = 0.3;

/// One placed piece: (block, piece, collider, `Transform` bits).
pub type PiecePose = (u32, u32, PieceShape, [u32; 10]);

pub struct PatternRun {
    pub laws: Vec<String>,
    /// The pieces at the decision, sorted.
    pub record: Vec<PiecePose>,
    pub blocks: usize,
    /// Fragment blocks cut into cells, and left whole.
    pub cell_blocks: usize,
    pub whole_blocks: usize,
    /// (samples, faces cast) checked.
    pub checked: (usize, usize),
    /// Faces skipped as slivers.
    pub slivers: usize,
    /// Largest distance of a ray's entry from its face plane, m.
    pub hull_err: f32,
    /// Updates from the decision to each piece's first native body: (fewest, most).
    pub native_after: (u64, u64),
}

fn bits(t: &Transform) -> [u32; 10] {
    let mut out = [0; 10];
    let v = [
        t.translation.x,
        t.translation.y,
        t.translation.z,
        t.rotation.x,
        t.rotation.y,
        t.rotation.z,
        t.rotation.w,
        t.scale.x,
        t.scale.y,
        t.scale.z,
    ];
    for (o, x) in out.iter_mut().zip(v) {
        *o = x.to_bits();
    }
    out
}

/// A placed cell in world space: its face planes (outward unit normal, a point) and vertices.
struct Placed {
    planes: Vec<(Vec3, Vec3)>,
    verts: Vec<Vec3>,
    /// Face centres with their outward normals and the centre's distance to the face's nearest
    /// edge (m).
    centres: Vec<(Vec3, Vec3, f32)>,
}

fn place(library: &PieceLibrary, shape: PieceShape, t: &Transform) -> Option<Placed> {
    let PieceShape::Cell { pattern, cell } = shape else {
        return None;
    };
    let cell = &library.patterns.patterns[pattern as usize].cells[cell as usize];
    let at = |p: Vec3| t.translation + t.rotation * (t.scale * (p - cell.centroid));
    let normal = |n: Vec3| (t.rotation * (n / t.scale)).normalize();
    let mut placed = Placed {
        planes: Vec::new(),
        verts: Vec::new(),
        centres: Vec::new(),
    };
    for f in &cell.faces {
        let n = normal(f.normal);
        placed.planes.push((n, at(f.verts[0])));
        let c = f.verts.iter().copied().sum::<Vec3>() / f.verts.len() as f32;
        let w: Vec<Vec3> = f.verts.iter().map(|&v| at(v)).collect();
        let centre = at(c);
        let inner = (0..w.len())
            .map(|k| {
                let (a, b) = (w[k], w[(k + 1) % w.len()]);
                let e = (b - a).normalize_or_zero();
                let d = centre - a;
                (d - e * d.dot(e)).length()
            })
            .fold(f32::INFINITY, f32::min);
        placed.centres.push((centre, n, inner));
        placed.verts.extend(f.verts.iter().map(|&v| at(v)));
    }
    Some(placed)
}

/// Signed distance of `x` outside the placed cell (the largest over its face planes), m.
fn outside(cell: &Placed, x: Vec3) -> f32 {
    cell.planes
        .iter()
        .map(|&(n, p)| n.dot(x - p))
        .fold(f32::NEG_INFINITY, f32::max)
}

/// A point of the unit cube `[-1, 1]^3` from a counter (splitmix64, deterministic).
fn sample(i: u64) -> Vec3 {
    let mut z = i
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(0x2545_F491_4F6C_DD1D);
    let mut next = || {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = z;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    };
    Vec3::new(next(), next(), next())
}

fn tile_laws(
    app: &mut App,
    s: &Structure,
    root: Entity,
    blocks: &[u32],
    run: &mut PatternRun,
) -> Vec<String> {
    let world = app.world_mut();
    let pieces: Vec<(FragmentBody, Transform)> = world
        .query::<(&FragmentBody, &Transform)>()
        .iter(world)
        .filter(|(p, _)| p.building == root)
        .map(|(p, t)| (*p, *t))
        .collect();
    let library = app.world().resource::<PieceLibrary>();
    let frame = s.frame();
    let mut laws = Vec::new();
    for &block in blocks {
        let b = &s.blocks()[block as usize];
        let mine: Vec<&(FragmentBody, Transform)> =
            pieces.iter().filter(|(p, _)| p.block == block).collect();
        // A block that leaves whole (rubble of a shattered part, or one that did not fit the pieces'
        // cap) is one cuboid of its own size in every mode.
        if let [(p, _)] = mine[..]
            && matches!(p.shape, PieceShape::Cuboid(_))
            && p.half_extents == b.half_extents
        {
            run.whole_blocks += 1;
            continue;
        }
        run.cell_blocks += 1;
        let mass: f64 = mine.iter().map(|(p, _)| p.mass).sum();
        if (mass - f64::from(b.mass)).abs() > 1e-9 * f64::from(b.mass) {
            laws.push(format!(
                "{TILE_LAW}: block {block}: pieces {mass} kg, block {} kg",
                b.mass
            ));
        }
        let cells: Vec<Placed> = mine
            .iter()
            .filter_map(|(p, t)| place(library, p.shape, t))
            .collect();
        if cells.len() != mine.len() {
            laws.push(format!(
                "{TILE_LAW}: block {block}: {} of {} pieces are not pattern cells",
                mine.len() - cells.len(),
                mine.len()
            ));
            continue;
        }
        let local = |x: Vec3| frame.to_local(x) - b.center;
        let worst = cells
            .iter()
            .flat_map(|c| &c.verts)
            .map(|&v| (local(v).abs() - b.half_extents).max_element())
            .fold(f32::NEG_INFINITY, f32::max);
        if worst > SAMPLE_TOL {
            laws.push(format!(
                "{TILE_LAW}: block {block}: a placed cell reaches {worst} m out of the block"
            ));
        }
        let mut bad = Vec::new();
        for i in 0..SAMPLES {
            let x = frame
                .to_world(b.center + b.half_extents * sample(i as u64 ^ (u64::from(block) << 32)));
            let near = cells.iter().filter(|c| outside(c, x) <= SAMPLE_TOL).count();
            let deep = cells
                .iter()
                .filter(|c| outside(c, x) <= -SAMPLE_TOL)
                .count();
            if near == 0 || deep > 1 {
                bad.push((i, near, deep));
            }
        }
        run.checked.0 += SAMPLES;
        if !bad.is_empty() {
            laws.push(format!(
                "{TILE_LAW}: block {block}: {} of {SAMPLES} samples not in exactly one cell (sample, cells within tol, cells deep): {:?}",
                bad.len(),
                &bad[..bad.len().min(6)]
            ));
        }
    }
    laws
}

/// HULL_LAW for `piece`, native in this update (whole-block cuboids are not checked).
fn hull_law(app: &mut App, piece: Entity, run: &mut PatternRun) -> Vec<String> {
    let world = app.world();
    let (Some(p), Some(t)) = (
        world.get::<FragmentBody>(piece),
        world.get::<Transform>(piece),
    ) else {
        return Vec::new();
    };
    let Some(cell) = place(world.resource::<PieceLibrary>(), p.shape, t) else {
        return Vec::new();
    };
    let (block, index, scale) = (p.block, p.piece, t.scale);
    let rays: Vec<(Vec3, Vec3, f32)> = cell.centres.clone();
    let hits = app
        .world_mut()
        .run_system_once(move |query: SpatialQuery| {
            rays.iter()
                .map(|&(c, n, _)| {
                    let origin = c + n * RAY_OUT;
                    let dir = Dir3::new(-n).expect("unit normal");
                    query
                        .ray_hits(origin, dir, 2.0 * RAY_OUT, SpatialQueryFilter::new())
                        .ok()
                        .and_then(|hits| hits.into_iter().find(|h| h.entity == piece))
                        .map(|h| h.distance)
                })
                .collect::<Vec<Option<f32>>>()
        })
        .expect("GATE BROKEN: spatial query system");
    run.checked.1 += hits.len();
    let mut laws = Vec::new();
    for (face, hit) in hits.into_iter().enumerate() {
        let inner = cell.centres[face].2;
        // A sliver face (its centre within the tolerance of an edge) is not hit reliably: Jolt's
        // hull builder merges it away or rounds it with the convex radius.
        if inner < HULL_TOL {
            run.slivers += 1;
            continue;
        }
        match hit {
            Some(d) => {
                let err = (d - RAY_OUT).abs();
                run.hull_err = run.hull_err.max(err);
                if err > HULL_TOL {
                    laws.push(format!(
                        "{HULL_LAW}: block {block} piece {index} face {face} (centre {inner} m from its edges): entered {err} m off its plane"
                    ));
                }
            }
            None => laws.push(format!(
                "{HULL_LAW}: block {block} piece {index} face {face} (centre {inner} m from its edges, scale {}): the ray misses the piece", scale
            )),
        }
    }
    laws
}

/// See the module docs.
pub fn pattern_scene() -> PatternRun {
    let setup = d_setup();
    assert_eq!(
        setup.stress.fragment.mode,
        stress::FragmentMode::Pattern,
        "GATE BROKEN: the shipped fragment mode is not Pattern"
    );
    let s = synthetic(&setup, 10, (2, 2));
    let mut app = open_d(setup, 1);
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    wait_precompute(&mut app, root);
    let id = stable_id(&app, root);
    demolish(&mut app, level_point(&s, 5), Vec3::X, 3.0);
    let mut run = PatternRun {
        laws: Vec::new(),
        record: Vec::new(),
        blocks: 0,
        cell_blocks: 0,
        whole_blocks: 0,
        checked: (0, 0),
        slivers: 0,
        hull_err: 0.0,
        native_after: (u64::MAX, 0),
    };
    let decided = |app: &App| {
        entries(app).iter().find_map(|e| match e {
            LogEntry::Separated {
                building,
                fragments,
                ..
            } if *building == id && !fragments.is_empty() => Some(fragments.clone()),
            _ => None,
        })
    };
    let mut blocks = None;
    for _ in 0..16 {
        app.update();
        blocks = decided(&app);
        if blocks.is_some() {
            break;
        }
    }
    let blocks = blocks.expect("GATE BROKEN: the demolition decided no fragment block");
    let decision = steps(&app);
    run.blocks = blocks.len();
    run.record = {
        let world = app.world_mut();
        let mut r: Vec<PiecePose> = world
            .query::<(&FragmentBody, &Transform)>()
            .iter(world)
            .filter(|(p, _)| p.building == root)
            .map(|(p, t)| (p.block, p.piece, p.shape, bits(t)))
            .collect();
        r.sort_unstable();
        r
    };
    assert!(
        run.record
            .iter()
            .any(|(.., shape, _)| matches!(shape, PieceShape::Cell { .. })),
        "GATE BROKEN: no pattern piece at the decision"
    );
    let laws = tile_laws(&mut app, &s, root, &blocks, &mut run);
    run.laws.extend(laws);
    assert!(
        run.cell_blocks >= 4,
        "GATE BROKEN: only {} blocks were cut into cells",
        run.cell_blocks
    );
    let mut pending: BTreeSet<Entity> = {
        let world = app.world_mut();
        world
            .query::<(Entity, &FragmentBody)>()
            .iter(world)
            .filter(|(_, p)| p.building == root)
            .map(|(e, _)| e)
            .collect()
    };
    let mut first_native: BTreeMap<Entity, u64> = BTreeMap::new();
    for _ in 0..8 {
        app.update();
        let now: Vec<Entity> = pending
            .iter()
            .copied()
            .filter(|&e| body_of(&mut app, e).is_some())
            .collect();
        for e in now {
            pending.remove(&e);
            first_native.insert(e, steps(&app) - decision);
            let laws = hull_law(&mut app, e, &mut run);
            run.laws.extend(laws);
        }
        if pending.is_empty() {
            break;
        }
    }
    if !pending.is_empty() {
        run.laws.push(format!(
            "{HULL_LAW}: {} pieces never got a native body",
            pending.len()
        ));
    }
    for &n in first_native.values() {
        run.native_after = (run.native_after.0.min(n), run.native_after.1.max(n));
    }
    for law in [check_no_welds(&mut app), check_steps(&app)] {
        if let Err(e) = law {
            run.laws.push(e);
        }
    }
    run
}
