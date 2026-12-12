//! Block layout: columns on a snapped grid shared by all levels, one slab per bay, optional facade
//! sill panels and windows on the perimeter lines. Every block is an axis-aligned box in the
//! building's local frame.

use crate::{Material, StructureConfig, StructureError};
use citygen::Building;
use glam::{Mat3, Quat, Vec3};
use std::ops::Range;

/// Rigid transform from the building's local frame to the world.
///
/// Local X = `(axis.x, 0, axis.y)`, Y = up, Z = `(−axis.y, 0, axis.x)` (citygen's `axis.perp()`), so
/// the frame is right-handed. Local X spans `±half_extents.x`, local Z spans `±half_extents.y`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub translation: Vec3,
    pub rotation: Quat,
}

impl Frame {
    pub fn to_world(&self, local: Vec3) -> Vec3 {
        self.rotation * local + self.translation
    }

    pub fn to_local(&self, world: Vec3) -> Vec3 {
        self.rotation.conjugate() * (world - self.translation)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    Column,
    Slab,
    WallPanel,
    Window,
}

impl BlockKind {
    pub fn is_facade(self) -> bool {
        matches!(self, Self::WallPanel | Self::Window)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Block {
    pub kind: BlockKind,
    pub level: u32,
    pub material: Material,
    /// Box center in the building's local frame, m.
    pub center: Vec3,
    pub half_extents: Vec3,
    /// kg.
    pub mass: f32,
    /// Host column of a facade block; `None` for columns and slabs.
    pub host: Option<u32>,
}

impl Block {
    pub fn min(&self) -> Vec3 {
        self.center - self.half_extents
    }

    pub fn max(&self) -> Vec3 {
        self.center + self.half_extents
    }
}

/// Tolerance of the tier snap, m: a line on the tier edge still counts as inside.
const SNAP_EPS: f32 = 1e-4;
/// Tolerance of `|axis| == 1`.
const AXIS_NORM_EPS: f32 = 1e-4;

fn invalid(field: &'static str, detail: String) -> StructureError {
    StructureError::InvalidBuilding { field, detail }
}

fn validate_building(b: &Building, cfg: &StructureConfig) -> Result<(), StructureError> {
    let tol = cfg.contact_tolerance;
    if b.floors < 1 {
        return Err(invalid("floors", format!("must be >= 1, got {}", b.floors)));
    }
    if !(b.floor_height.is_finite() && b.floor_height > 0.0) {
        return Err(invalid(
            "floor_height",
            format!("must be finite and > 0, got {}", b.floor_height),
        ));
    }
    if !b.center.is_finite() {
        return Err(invalid(
            "center",
            format!("must be finite, got {}", b.center),
        ));
    }
    if !(b.axis.is_finite() && (b.axis.length() - 1.0).abs() <= AXIS_NORM_EPS) {
        return Err(invalid(
            "axis",
            format!("must be a unit vector, got {}", b.axis),
        ));
    }
    if !(b.half_extents.is_finite() && b.half_extents.min_element() > 0.0) {
        return Err(invalid(
            "half_extents",
            format!("must be finite and > 0, got {}", b.half_extents),
        ));
    }
    let expected = b.floors as f32 * b.floor_height;
    if !(b.height.is_finite() && (b.height - expected).abs() <= tol) {
        return Err(invalid(
            "height",
            format!(
                "must equal floors × floor_height = {expected}, got {}",
                b.height
            ),
        ));
    }
    let (mut prev_floor, mut prev_half) = (0, b.half_extents);
    for (k, t) in b.upper_tiers.iter().enumerate() {
        if t.first_floor <= prev_floor || t.first_floor >= b.floors {
            return Err(invalid(
                "upper_tiers.first_floor",
                format!(
                    "tier {k}: must increase within 1..{}, got {}",
                    b.floors, t.first_floor
                ),
            ));
        }
        let bottom = t.first_floor as f32 * b.floor_height;
        if !(t.bottom.is_finite() && (t.bottom - bottom).abs() <= tol) {
            return Err(invalid(
                "upper_tiers.bottom",
                format!("tier {k}: must equal {bottom}, got {}", t.bottom),
            ));
        }
        let h = t.half_extents;
        if !(h.is_finite() && h.min_element() > 0.0 && h.x <= prev_half.x && h.y <= prev_half.y) {
            return Err(invalid(
                "upper_tiers.half_extents",
                format!("tier {k}: must be finite, > 0 and <= {prev_half}, got {h}"),
            ));
        }
        prev_floor = t.first_floor;
        prev_half = h;
    }
    Ok(())
}

fn frame_of(b: &Building) -> Frame {
    // Validation accepts axes within `AXIS_NORM_EPS` of unit length; `Quat::from_mat3` needs a
    // rotation matrix, so the basis is built from the normalized axis.
    let axis = b.axis.normalize();
    let x = Vec3::new(axis.x, 0.0, axis.y);
    let z = Vec3::new(-axis.y, 0.0, axis.x);
    Frame {
        translation: Vec3::new(b.center.x, 0.0, b.center.y),
        rotation: Quat::from_mat3(&Mat3::from_cols(x, Vec3::Y, z)),
    }
}

/// Column lines along one local axis of half extent `half`.
#[derive(Clone, Debug, PartialEq)]
struct AxisGrid {
    lines: Vec<f32>,
    pitch: f32,
}

fn axis_grid(half: f32, column_width: f32, bay_span: f32) -> AxisGrid {
    let span = 2.0 * half - column_width;
    let bays = ((span / bay_span).round() as u32).max(1);
    let pitch = span / bays as f32;
    let start = -half + column_width / 2.0;
    AxisGrid {
        lines: (0..=bays).map(|i| start + i as f32 * pitch).collect(),
        pitch,
    }
}

/// Indices of the base lines inside a tier of half extent `tier_half` (consecutive by construction).
fn tier_lines(grid: &AxisGrid, tier_half: f32, column_width: f32) -> Range<usize> {
    let limit = tier_half - column_width / 2.0 + SNAP_EPS;
    let first = grid.lines.iter().position(|x| x.abs() <= limit);
    match first {
        None => 0..0,
        Some(first) => {
            let count = grid.lines[first..]
                .iter()
                .take_while(|x| x.abs() <= limit)
                .count();
            first..first + count
        }
    }
}

/// Column line ranges in effect from `first_floor` up.
struct Footprint {
    first_floor: u32,
    x: Range<usize>,
    z: Range<usize>,
}

struct Emitter {
    blocks: Vec<Block>,
}

impl Emitter {
    fn push(&mut self, block: Block, density: f32) -> Result<u32, StructureError> {
        let id = u32::try_from(self.blocks.len()).map_err(|_| StructureError::TooManyBlocks)?;
        let h = block.half_extents;
        let mass =
            (f64::from(density) * 8.0 * f64::from(h.x) * f64::from(h.y) * f64::from(h.z)) as f32;
        if !mass.is_finite() {
            return Err(StructureError::NonFinite {
                what: "block mass",
                index: id,
            });
        }
        self.blocks.push(Block { mass, ..block });
        Ok(id)
    }
}

/// Generates the frame and the blocks of `b`, in the stable emission order: level by level,
/// columns (`z` line major), slabs (bay rows), then facades by side −Z, +X, +Z, −X.
pub(crate) fn layout(
    b: &Building,
    cfg: &StructureConfig,
) -> Result<(Frame, Vec<Block>), StructureError> {
    validate_building(b, cfg)?;
    let frame = frame_of(b);
    let w = cfg.column.width;
    let gap = cfg.gap;
    let gx = axis_grid(b.half_extents.x, w, cfg.bay_span);
    let gz = axis_grid(b.half_extents.y, w, cfg.bay_span);
    if gx.pitch <= gap || gz.pitch <= gap {
        return Err(StructureError::TierTooNarrow { floor: 0 });
    }

    let mut footprints = vec![Footprint {
        first_floor: 0,
        x: 0..gx.lines.len(),
        z: 0..gz.lines.len(),
    }];
    for t in &b.upper_tiers {
        let x = tier_lines(&gx, t.half_extents.x, w);
        let z = tier_lines(&gz, t.half_extents.y, w);
        if x.len() < 2 || z.len() < 2 {
            return Err(StructureError::TierTooNarrow {
                floor: t.first_floor,
            });
        }
        footprints.push(Footprint {
            first_floor: t.first_floor,
            x,
            z,
        });
    }

    let fh = b.floor_height;
    let slab_t = cfg.slab.thickness;
    let col_h = fh - slab_t - 2.0 * gap;
    if col_h < cfg.min_contact_overlap {
        return Err(StructureError::FloorTooLow { floor_height: fh });
    }
    if let Some(f) = &cfg.facade {
        if col_h - f.sill_height - gap < cfg.min_contact_overlap {
            return Err(StructureError::WindowDoesNotFit { floor_height: fh });
        }
        if gx.pitch - w - 2.0 * gap <= cfg.min_contact_overlap
            || gz.pitch - w - 2.0 * gap <= cfg.min_contact_overlap
        {
            return Err(StructureError::FacadeDoesNotFit { floor: 0 });
        }
    }

    let column_density = cfg.materials.get(cfg.column.material).density_kg_m3;
    let slab_density = cfg.materials.get(cfg.slab.material).density_kg_m3;
    let mut out = Emitter { blocks: Vec::new() };
    for level in 0..b.floors {
        let fp = footprints
            .iter()
            .rev()
            .find(|f| f.first_floor <= level)
            .expect("the base footprint has first_floor 0");
        let xs = &gx.lines[fp.x.clone()];
        let zs = &gz.lines[fp.z.clone()];
        let (nx, nz) = (xs.len(), zs.len());
        let base = level as f32 * fh;
        let block = |kind, material, center, half_extents| Block {
            kind,
            level,
            material,
            center,
            half_extents,
            mass: 0.0,
            host: None,
        };

        let column_y = base + gap + col_h / 2.0;
        let column_half = Vec3::new(w / 2.0, col_h / 2.0, w / 2.0);
        let first_column = out.blocks.len();
        for &z in zs {
            for &x in xs {
                let c = block(
                    BlockKind::Column,
                    cfg.column.material,
                    Vec3::new(x, column_y, z),
                    column_half,
                );
                out.push(c, column_density)?;
            }
        }
        let column_id = |i: usize, j: usize| (first_column + j * nx + i) as u32;

        let slab_y = base + 2.0 * gap + col_h + slab_t / 2.0;
        let slab_half = Vec3::new((gx.pitch - gap) / 2.0, slab_t / 2.0, (gz.pitch - gap) / 2.0);
        for bz in zs.windows(2) {
            for bx in xs.windows(2) {
                let center = Vec3::new((bx[0] + bx[1]) / 2.0, slab_y, (bz[0] + bz[1]) / 2.0);
                out.push(
                    block(BlockKind::Slab, cfg.slab.material, center, slab_half),
                    slab_density,
                )?;
            }
        }

        let Some(f) = &cfg.facade else { continue };
        let sill_h = f.sill_height;
        let window_h = col_h - sill_h - gap;
        let sill_y = base + gap + sill_h / 2.0;
        let window_y = base + 2.0 * gap + sill_h + window_h / 2.0;
        let along_x = (gx.pitch - w - 2.0 * gap) / 2.0;
        let along_z = (gz.pitch - w - 2.0 * gap) / 2.0;
        let depth = f.thickness / 2.0;
        // (plan center x, plan center z, half x, half z, host) per bay, in side order.
        let mut bays: Vec<(f32, f32, f32, f32, u32)> = Vec::new();
        for i in 0..nx - 1 {
            let x = (xs[i] + xs[i + 1]) / 2.0;
            bays.push((x, zs[0], along_x, depth, column_id(i, 0)));
        }
        for j in 0..nz - 1 {
            let z = (zs[j] + zs[j + 1]) / 2.0;
            bays.push((xs[nx - 1], z, depth, along_z, column_id(nx - 1, j)));
        }
        for i in 0..nx - 1 {
            let x = (xs[i] + xs[i + 1]) / 2.0;
            bays.push((x, zs[nz - 1], along_x, depth, column_id(i, nz - 1)));
        }
        for j in 0..nz - 1 {
            let z = (zs[j] + zs[j + 1]) / 2.0;
            bays.push((xs[0], z, depth, along_z, column_id(0, j)));
        }
        let panel_density = cfg.materials.get(f.panel_material).density_kg_m3;
        let window_density = cfg.materials.get(f.window_material).density_kg_m3;
        for (x, z, hx, hz, host) in bays {
            let panel = Block {
                host: Some(host),
                ..block(
                    BlockKind::WallPanel,
                    f.panel_material,
                    Vec3::new(x, sill_y, z),
                    Vec3::new(hx, sill_h / 2.0, hz),
                )
            };
            out.push(panel, panel_density)?;
            let window = Block {
                host: Some(host),
                ..block(
                    BlockKind::Window,
                    f.window_material,
                    Vec3::new(x, window_y, z),
                    Vec3::new(hx, window_h / 2.0, hz),
                )
            };
            out.push(window, window_density)?;
        }
    }
    Ok((frame, out.blocks))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use citygen::{BuildingKind, Tier, Vec2};

    pub(crate) fn shipped_config() -> StructureConfig {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/world/structure.ron"
        );
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
        StructureConfig::from_ron_str(&text).unwrap_or_else(|e| panic!("GATE BROKEN: {path}: {e}"))
    }

    pub(crate) fn tower(floors: u32, half: f32) -> Building {
        Building {
            lot: 0,
            center: Vec2::ZERO,
            axis: Vec2::X,
            half_extents: Vec2::splat(half),
            height: floors as f32 * 3.6,
            floors,
            floor_height: 3.6,
            kind: BuildingKind::Generic,
            upper_tiers: Vec::new(),
        }
    }

    fn no_facade() -> StructureConfig {
        StructureConfig {
            facade: None,
            ..shipped_config()
        }
    }

    #[test]
    fn grid_snaps_to_footprint() {
        let g = axis_grid(6.2, 0.4, 4.0);
        assert_eq!(g.lines.len(), 4);
        assert!((g.pitch - 4.0).abs() < 1e-6);
        for (x, e) in g.lines.iter().zip([-6.0, -2.0, 2.0, 6.0]) {
            assert!((x - e).abs() < 1e-5, "{x} vs {e}");
        }
        // A narrow axis still gets one bay.
        let narrow = axis_grid(1.0, 0.4, 4.0);
        assert_eq!(narrow.lines.len(), 2);
        assert!((narrow.pitch - 1.6).abs() < 1e-6);
    }

    #[test]
    fn tier_snaps_to_inner_lines() {
        let g = axis_grid(6.2, 0.4, 4.0);
        assert_eq!(tier_lines(&g, 2.5, 0.4), 1..3);
        // A tier edge exactly on a column's outer face keeps that line.
        assert_eq!(tier_lines(&g, 2.2, 0.4), 1..3);
        assert_eq!(tier_lines(&g, 2.19, 0.4), 0..0);
        assert_eq!(tier_lines(&g, 6.2, 0.4), 0..4);
    }

    #[test]
    fn spike_tower_layout() {
        let cfg = no_facade();
        let (frame, blocks) = layout(&tower(30, 6.2), &cfg).unwrap();
        assert!(frame.rotation.abs_diff_eq(Quat::IDENTITY, 1e-6));
        assert_eq!(blocks.len(), 750);
        for (level, chunk) in blocks.chunks(25).enumerate() {
            assert!(chunk.iter().all(|b| b.level == level as u32));
            assert!(chunk[..16].iter().all(|b| b.kind == BlockKind::Column));
            assert!(chunk[16..].iter().all(|b| b.kind == BlockKind::Slab));
        }
        // Column order: z line major, then x.
        assert!((blocks[1].center.x - blocks[0].center.x - 4.0).abs() < 1e-5);
        assert!((blocks[4].center.z - blocks[0].center.z - 4.0).abs() < 1e-5);
        let roof = blocks.last().unwrap();
        assert!((roof.max().y - 108.0).abs() < 1e-3);
        assert!((blocks[0].min().y - cfg.gap).abs() < 1e-6);
        let density = f64::from(cfg.materials.concrete.density_kg_m3);
        let slab_mass = density * 3.95 * 3.95 * 0.3;
        assert!((f64::from(blocks[16].mass) / slab_mass - 1.0).abs() < 1e-5);
    }

    #[test]
    fn facade_blocks_have_hosts_in_side_order() {
        let cfg = shipped_config();
        let (_, blocks) = layout(&tower(2, 6.2), &cfg).unwrap();
        // 16 columns + 9 slabs + 12 bays × 2 facade blocks per level.
        assert_eq!(blocks.len(), 2 * (25 + 24));
        let facades = &blocks[25..49];
        for pair in facades.chunks(2) {
            assert_eq!(pair[0].kind, BlockKind::WallPanel);
            assert_eq!(pair[1].kind, BlockKind::Window);
            assert_eq!(pair[0].host, pair[1].host);
            assert_eq!(pair[1].material, Material::Glass);
        }
        let hosts: Vec<u32> = facades.iter().step_by(2).map(|b| b.host.unwrap()).collect();
        assert_eq!(hosts, [0, 1, 2, 3, 7, 11, 12, 13, 14, 0, 4, 8]);
        // Second level hosts are on the second level.
        assert_eq!(blocks[49 + 25].host, Some(49));
        // −Z side panel sits on line z = −6 between x = −6 and x = −2.
        let first = facades[0];
        assert!(
            (first.center - Vec3::new(-4.0, first.center.y, -6.0))
                .abs()
                .max_element()
                < 1e-5
        );
        assert!((first.half_extents.x - (4.0 - 0.4 - 0.1) / 2.0).abs() < 1e-6);
    }

    #[test]
    fn tiered_levels_use_inner_lines() {
        let mut b = tower(4, 6.2);
        b.upper_tiers.push(Tier {
            first_floor: 2,
            bottom: 7.2,
            half_extents: Vec2::new(2.5, 6.2),
        });
        let (_, blocks) = layout(&b, &no_facade()).unwrap();
        let level2: Vec<&Block> = blocks.iter().filter(|b| b.level == 2).collect();
        // 2 × 4 columns + 1 × 3 slabs.
        assert_eq!(level2.len(), 11);
        assert!(
            level2
                .iter()
                .all(|b| b.max().x <= 2.5 + 1e-5 && b.min().x >= -2.5 - 1e-5)
        );
        assert_eq!(blocks.iter().filter(|b| b.level == 1).count(), 25);
    }

    #[test]
    fn frame_rotates_into_world() {
        let mut b = tower(1, 6.2);
        b.axis = Vec2::new(0.0, 1.0);
        b.center = Vec2::new(10.0, 20.0);
        let f = frame_of(&b);
        let p = f.to_world(Vec3::new(1.0, 2.0, 3.0));
        assert!(
            (p - Vec3::new(7.0, 2.0, 21.0)).abs().max_element() < 1e-5,
            "{p}"
        );
        let q = Vec3::new(-3.0, 4.0, 5.0);
        assert!((f.to_local(f.to_world(q)) - q).abs().max_element() < 1e-5);
    }

    #[test]
    fn near_unit_axis_gives_a_rigid_frame() {
        let mut b = tower(1, 6.2);
        // Accepted: |axis| - 1 = 9e-5 <= AXIS_NORM_EPS.
        b.axis = Vec2::new(0.0, 1.00009);
        assert!(validate_building(&b, &no_facade()).is_ok());
        let f = frame_of(&b);
        assert!((f.rotation.length() - 1.0).abs() < 1e-6, "{}", f.rotation);
        let q = Vec3::new(1.0, 2.0, 3.0);
        let p = f.to_world(q);
        assert!((p.length() - q.length()).abs() < 1e-5, "{p}");
        assert!((f.to_local(p) - q).abs().max_element() < 1e-5);
    }

    fn err(b: &Building, cfg: &StructureConfig) -> StructureError {
        layout(b, cfg).expect_err("must be rejected")
    }

    fn assert_invalid(b: &Building, field: &str) {
        match err(b, &no_facade()) {
            StructureError::InvalidBuilding { field: f, .. } => assert_eq!(f, field),
            other => panic!("{field}: got {other:?}"),
        }
    }

    #[test]
    fn invalid_buildings_rejected() {
        let mut b = tower(2, 6.2);
        b.floors = 0;
        b.height = 0.0;
        assert_invalid(&b, "floors");
        let mut b = tower(2, 6.2);
        b.floor_height = f32::NAN;
        assert_invalid(&b, "floor_height");
        let mut b = tower(2, 6.2);
        b.center = Vec2::new(f32::INFINITY, 0.0);
        assert_invalid(&b, "center");
        let mut b = tower(2, 6.2);
        b.axis = Vec2::new(2.0, 0.0);
        assert_invalid(&b, "axis");
        let mut b = tower(2, 6.2);
        b.half_extents.y = 0.0;
        assert_invalid(&b, "half_extents");
        let mut b = tower(2, 6.2);
        b.height += 0.01;
        assert_invalid(&b, "height");
        let tier = |first_floor: u32, half: f32| Tier {
            first_floor,
            bottom: first_floor as f32 * 3.6,
            half_extents: Vec2::splat(half),
        };
        for tiers in [
            vec![tier(0, 4.0)],
            vec![tier(4, 4.0)],
            vec![tier(2, 4.0), tier(2, 3.0)],
        ] {
            let mut b = tower(4, 6.2);
            b.upper_tiers = tiers;
            assert_invalid(&b, "upper_tiers.first_floor");
        }
        let mut b = tower(4, 6.2);
        b.upper_tiers = vec![Tier {
            bottom: 7.0,
            ..tier(2, 4.0)
        }];
        assert_invalid(&b, "upper_tiers.bottom");
        for tiers in [
            vec![tier(2, 7.0)],
            vec![tier(1, 3.0), tier(2, 4.0)],
            vec![tier(2, 0.0)],
        ] {
            let mut b = tower(4, 6.2);
            b.upper_tiers = tiers;
            assert_invalid(&b, "upper_tiers.half_extents");
        }
    }

    #[test]
    fn layout_errors() {
        let mut b = tower(4, 6.2);
        b.upper_tiers.push(Tier {
            first_floor: 3,
            bottom: 10.8,
            half_extents: Vec2::splat(1.0),
        });
        assert_eq!(
            err(&b, &no_facade()),
            StructureError::TierTooNarrow { floor: 3 }
        );

        let mut b = tower(2, 6.2);
        b.floor_height = 0.4;
        b.height = 0.8;
        assert_eq!(
            err(&b, &no_facade()),
            StructureError::FloorTooLow { floor_height: 0.4 }
        );

        let mut b = tower(2, 6.2);
        b.floor_height = 1.35;
        b.height = 2.7;
        assert_eq!(
            err(&b, &shipped_config()),
            StructureError::WindowDoesNotFit { floor_height: 1.35 }
        );
        assert!(layout(&b, &no_facade()).is_ok());

        // Facade width 0.54 − 0.4 − 0.1 = 0.04 <= min_contact_overlap.
        let b = tower(1, 0.47);
        assert_eq!(
            err(&b, &shipped_config()),
            StructureError::FacadeDoesNotFit { floor: 0 }
        );
        // Pitch 0.04 <= gap: slabs would vanish.
        let b = tower(1, 0.22);
        assert_eq!(
            err(&b, &no_facade()),
            StructureError::TierTooNarrow { floor: 0 }
        );

        let mut cfg = no_facade();
        cfg.materials.concrete.density_kg_m3 = f32::MAX;
        assert_eq!(
            err(&tower(1, 6.2), &cfg),
            // Columns (0.512 m³) stay finite; the first slab (4.68 m³) overflows f32.
            StructureError::NonFinite {
                what: "block mass",
                index: 16
            }
        );
    }
}
