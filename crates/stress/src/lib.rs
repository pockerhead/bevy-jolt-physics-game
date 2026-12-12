//! Structural stress of a block building for destruction model D: a bond graph built from a
//! [`structure::Structure`] (blocks = nodes, face contacts = bonds, one zero-mass ground anchor), a
//! conjugate-gradient bond solver after NVIDIA Blast's `StressProcessor`, a sparse direct solver of
//! the same minimum-norm problem for gravity epochs ([`DirectSolver`]), leaf pruning for the
//! gravity graph and an epoch scheduler that keeps the gravity solve converging under a fixed
//! per-tick iteration budget, bond stresses with elastic/fatal limits ([`stress`], [`limits`],
//! [`config`]), the intact precompute, and the fracture geometry of a broken block (cuboid pieces
//! and the Voronoi pattern library). Pure: no Bevy, no physics engine.
//!
//! # Units and frame
//! The structure's local frame (Y up, metres). Node loads are forces in N and torques in N·m about
//! the node's centre of mass; a bond's [`AngLin6`] is the force (N) and the moment about the bond
//! centroid (N·m) the bond applies to its `a` node (Blast calls them impulses).
//!
//! # Coupling (law)
//! Bond `j` between nodes `a` and `b` with centroid `c` applies force `lin` and torque
//! `ang + r_a × lin` to `a`, and `-lin`, `-(ang + r_b × lin)` to `b`, with `r_a = c - x_a`,
//! `r_b = c - x_b`. The solver finds bond values with `C J = -F` (anchored) or the least-squares
//! inertia-relief solution (free bodies), minimum-norm in its scaled metric.
//!
//! # Determinism
//! Fixed loop orders, `f64` dot products, loads summed in key order, bonds kept in ascending
//! structure-bond order (never swap-removed).

mod cgnr;
pub mod config;
mod direct;
mod epoch;
mod fracture;
mod graph;
pub mod limits;
mod patterns;
mod precompute;
mod prune;
mod rows;
pub mod stress;

pub use cgnr::{Scalar, SolveReport, Solver, Start, Variant};
pub use config::{
    Calibration, CalibrationRule, ConfigError, DominoConfig, FragmentConfig, FragmentMode,
    HingeConfig, ImpactConfig, LimitTable, PatternConfig, PatternKind, SectionRule, StressConfig,
    WholeBodyConfig,
};
pub use direct::{DirectReport, DirectSolver};
pub use epoch::{Change, Converged, GravitySolve, Outcome, SolveState};
pub use fracture::{Face, MeshArrays, Piece, PieceMesh, fracture, fragment_seed, piece_mesh};
pub use graph::{GraphBond, ImpactClass, Load, LoadKey, LoadSource, Node, Scales, StressGraph};
pub use limits::resolve_limits;
pub use patterns::{
    CellFace, MERGE_TOLERANCE, Pattern, PatternCell, PatternLibrary, Placement, cube_rotations,
};
pub use precompute::{Precomputed, gravity_graph, iteration_cap, precompute};
pub use prune::{LeafBond, Pruned, prune};
pub use stress::{
    BondLimits, BondStress, Mode, ModeLimits, bond_stress, damaged_health, stress_of,
};

use glam::Vec3;

/// One bond's force and moment, Blast's layout (angular part first).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AngLin6 {
    /// Moment about the bond centroid, N·m.
    pub ang: Vec3,
    /// Force, N.
    pub lin: Vec3,
}

impl AngLin6 {
    /// From `[ang.x, ang.y, ang.z, lin.x, lin.y, lin.z]`.
    pub fn from_array(v: [f64; 6]) -> Self {
        Self {
            ang: Vec3::new(v[0] as f32, v[1] as f32, v[2] as f32),
            lin: Vec3::new(v[3] as f32, v[4] as f32, v[5] as f32),
        }
    }

    pub fn to_array(self) -> [f64; 6] {
        [
            f64::from(self.ang.x),
            f64::from(self.ang.y),
            f64::from(self.ang.z),
            f64::from(self.lin.x),
            f64::from(self.lin.y),
            f64::from(self.lin.z),
        ]
    }
}
