//! The fracture pattern library of model D (`fragment.mode: Pattern`): the `stress` crate's
//! Voronoi cell sets of the unit cube, generated once when the plugin is built, with one convex
//! hull `Collider` and one mesh per cell. A break only picks a pattern and one of the cube's 24
//! rotations (`PatternLibrary::pick`); every piece of a cell clones the cell's collider and mesh,
//! and its `Transform` (rotation, then the block's sides as a non-unit scale) fits them to its
//! block. The plugin cooks each hull once and shares it between the bodies of every clone; the
//! hulls are cooked here, at load, so no break cooks one.

use bevy::prelude::*;
use oxijolt_bevy::Collider;
use std::sync::Arc;
use std::time::Instant;
use stress::{PatternConfig, PatternLibrary, PieceMesh};

/// One cell's shared shapes.
struct CellShapes {
    collider: Collider,
    mesh: Arc<PieceMesh>,
    /// Share of the block's mass: the cell's volume over the sum of its pattern's cell volumes.
    share: f64,
    /// Largest |coordinate| of the hull points (relative to the centroid) per axis, cube units.
    extent: Vec3,
}

/// The pattern library with its cells' hull colliders and meshes.
#[derive(Resource)]
pub struct PieceLibrary {
    pub patterns: PatternLibrary,
    cells: Vec<Vec<CellShapes>>,
    /// Wall time of the generation and of cooking every hull, ms (reported, never state).
    pub generate_ms: f64,
    pub cook_ms: f64,
}

impl PieceLibrary {
    /// Generates the library of `cfg` and cooks every cell's hull. Panics with the pattern and
    /// cell if oxijolt refuses a hull: the library is a pure function of `game/stress.ron`, so
    /// this is a config error found at load.
    pub fn new(cfg: &PatternConfig) -> Self {
        let start = Instant::now();
        let patterns = PatternLibrary::generate(cfg);
        let generate_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        let cells = patterns
            .patterns
            .iter()
            .enumerate()
            .map(|(p, pattern)| {
                let sum: f64 = pattern.cells.iter().map(|c| f64::from(c.volume)).sum();
                pattern
                    .cells
                    .iter()
                    .enumerate()
                    .map(|(c, cell)| {
                        let collider = Collider::convex_hull(cell.hull_points.clone())
                            .and_then(|collider| collider.cook().map(|()| collider))
                            .unwrap_or_else(|e| {
                                panic!("game/stress.ron fragment.patterns: pattern {p} cell {c}: hull refused: {e}")
                            });
                        let extent = cell
                            .hull_points
                            .iter()
                            .fold(Vec3::ZERO, |m, q| m.max(q.abs()));
                        CellShapes {
                            collider,
                            mesh: Arc::new(cell.mesh.clone()),
                            share: f64::from(cell.volume) / sum,
                            extent,
                        }
                    })
                    .collect()
            })
            .collect();
        Self {
            patterns,
            cells,
            generate_ms,
            cook_ms: start.elapsed().as_secs_f64() * 1e3,
        }
    }

    fn cell(&self, pattern: u32, cell: u32) -> &CellShapes {
        &self.cells[pattern as usize][cell as usize]
    }

    /// The hull collider of a cell, in cube units about its centroid (a clone shares the cook).
    pub fn collider(&self, pattern: u32, cell: u32) -> Collider {
        self.cell(pattern, cell).collider.clone()
    }

    /// The mesh of a cell (outer and cut faces), in cube units about its centroid.
    pub fn mesh(&self, pattern: u32, cell: u32) -> Arc<PieceMesh> {
        Arc::clone(&self.cell(pattern, cell).mesh)
    }

    /// The cell's share of its block's mass; the shares of a pattern sum to 1.
    pub fn share(&self, pattern: u32, cell: u32) -> f64 {
        self.cell(pattern, cell).share
    }

    /// Half extents of the cell's bounds in its own frame under `scale`, m.
    pub fn half_extents(&self, pattern: u32, cell: u32, scale: Vec3) -> Vec3 {
        self.cell(pattern, cell).extent * scale
    }

    /// Cells over every pattern.
    pub fn cell_count(&self) -> usize {
        self.cells.iter().map(Vec::len).sum()
    }
}
