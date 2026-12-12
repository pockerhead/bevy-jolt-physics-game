//! Block structure of a citygen building for the hybrid destruction model (GDD §5): blocks with box
//! extents, material and mass, breakable bonds between touching blocks, and the graph operations the
//! game runs after bonds break. Data and graph algorithms only: no physics engine, no Bevy.
//!
//! # Frame
//! Every block is an axis-aligned box in the building's local frame ([`Frame`]): local X is the
//! citygen `axis`, Y is up, Z is `axis.perp()`; the frame is right-handed and its origin is the
//! footprint center on the ground.
//!
//! # Ordering
//! [`generate`] is pure and seed-free. Blocks are emitted level by level: columns (z line major),
//! slabs (bay rows), then facade blocks by side −Z, +X, +Z, −X. That order is the static compound's
//! child order. Bonds are sorted by `(a, b)` with `a` the smaller block ID and `Ground` first.
//! Island, damage-zone and compound lists are ascending by ID.
//!
//! # Topology
//! Columns and slabs form the structural frame; only level-0 columns are bonded to the ground. Each
//! facade block (sill panel, window) is a leaf with exactly one attachment bond to its host column,
//! so it can never ground or bridge the frame: collapse goes through the columns.
//!
//! # Thresholds
//! `max_force = max(effective_strength × contact_area × strength_scale, static_margin × static_load)`
//! and `max_torque = max_force × ½ min(contact side)`, in N and N·m, with `static_load` from a
//! deterministic top-down weight pass and `static_margin >= MIN_STATIC_MARGIN`. Values and sources
//! live in `assets/world/structure.ron`.

mod bonds;
mod config;
mod graph;
mod hash;
mod layout;
mod loads;

pub use bonds::{Bond, BondEnd, BondKind, Contact};
pub use config::*;
pub use glam::{Quat, Vec2, Vec3};
pub use graph::{CompoundChild, DamageZone, Island, Islands, StructureState};
pub use hash::{Writer, corpus_hash, structure_hash};
pub use layout::{Block, BlockKind, Frame};

use bonds::Adjacency;
use std::fmt;

#[derive(Clone, Debug, PartialEq)]
pub enum StructureError {
    /// Invalid structure config; the message names the field.
    Config(String),
    InvalidBuilding {
        field: &'static str,
        detail: String,
    },
    /// A footprint (tier `floor`, or the base as floor 0) keeps fewer than two column lines on an axis.
    TierTooNarrow {
        floor: u32,
    },
    FloorTooLow {
        floor_height: f32,
    },
    WindowDoesNotFit {
        floor_height: f32,
    },
    FacadeDoesNotFit {
        floor: u32,
    },
    TooManyBlocks,
    /// Two blocks interpenetrate (generator bug).
    Overlap {
        a: u32,
        b: u32,
    },
    AttachmentMissing {
        block: u32,
    },
    Unsupported {
        block: u32,
    },
    NonFinite {
        what: &'static str,
        index: u32,
    },
    InvalidQuery(String),
}

impl fmt::Display for StructureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(msg) => write!(f, "structure config: {msg}"),
            Self::InvalidBuilding { field, detail } => write!(f, "building.{field}: {detail}"),
            Self::TierTooNarrow { floor } => {
                write!(
                    f,
                    "footprint from floor {floor} keeps fewer than 2 column lines"
                )
            }
            Self::FloorTooLow { floor_height } => {
                write!(f, "floor height {floor_height} leaves no room for columns")
            }
            Self::WindowDoesNotFit { floor_height } => {
                write!(f, "floor height {floor_height} leaves no room for windows")
            }
            Self::FacadeDoesNotFit { floor } => {
                write!(
                    f,
                    "facade blocks do not fit between columns on floor {floor}"
                )
            }
            Self::TooManyBlocks => write!(f, "block count exceeds u32"),
            Self::Overlap { a, b } => write!(f, "blocks {a} and {b} overlap"),
            Self::AttachmentMissing { block } => {
                write!(f, "facade block {block} does not touch its host column")
            }
            Self::Unsupported { block } => write!(f, "block {block} has no support"),
            Self::NonFinite { what, index } => write!(f, "non-finite {what} {index}"),
            Self::InvalidQuery(msg) => write!(f, "invalid query: {msg}"),
        }
    }
}

impl std::error::Error for StructureError {}

/// Generated structure of one building.
#[derive(Clone, Debug)]
pub struct Structure {
    frame: Frame,
    blocks: Vec<Block>,
    bonds: Vec<Bond>,
    adjacency: Adjacency,
    total_mass: f64,
}

impl Structure {
    /// Assembles a structure from canonically ordered bonds; builds the adjacency and total mass.
    pub(crate) fn from_parts(frame: Frame, blocks: Vec<Block>, bonds: Vec<Bond>) -> Self {
        let adjacency = Adjacency::new(blocks.len(), &bonds);
        let total_mass = blocks.iter().map(|b| f64::from(b.mass)).sum();
        Self {
            frame,
            blocks,
            bonds,
            adjacency,
            total_mass,
        }
    }

    pub fn frame(&self) -> &Frame {
        &self.frame
    }

    /// Blocks in stable emission order (also the compound child order).
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// Bonds sorted by `(a, b)`, `Ground` before blocks.
    pub fn bonds(&self) -> &[Bond] {
        &self.bonds
    }

    /// `(other end, bond id)` of every bond of `block`, in bond order.
    pub fn neighbours(&self, block: u32) -> &[(BondEnd, u32)] {
        self.adjacency.neighbours(block)
    }

    /// kg, f64 sum of block masses in block order.
    pub fn total_mass(&self) -> f64 {
        self.total_mass
    }
}

/// Deterministic, seed-free structure of `building` under `config`.
///
/// `config` is validated first ([`StructureConfig::validate`]): its fields are public, so a config
/// edited after loading must not bypass the loader's checks.
pub fn generate(
    building: &citygen::Building,
    config: &StructureConfig,
) -> Result<Structure, StructureError> {
    config.validate()?;
    let (frame, blocks) = layout::layout(building, config)?;
    let mut bonds = bonds::find_bonds(&blocks, config)?;
    loads::apply_loads_and_thresholds(&blocks, &mut bonds, config)?;
    Ok(Structure::from_parts(frame, blocks, bonds))
}

#[cfg(test)]
mod tests {
    use super::*;
    use layout::tests::{shipped_config, tower};

    #[test]
    fn spike_tower_counts() {
        let cfg = StructureConfig {
            facade: None,
            ..shipped_config()
        };
        let s = generate(&tower(30, 6.2), &cfg).unwrap();
        assert_eq!(s.blocks().len(), 750);
        assert_eq!(s.bonds().len(), 2500);
        let ground = s
            .bonds()
            .iter()
            .filter(|b| b.kind == BondKind::Ground)
            .count();
        assert_eq!(ground, 16);
        let mut per_level = [0usize; 30];
        for b in s.bonds().iter().filter(|b| b.kind != BondKind::Ground) {
            per_level[s.blocks()[b.a as usize].level as usize] += 1;
        }
        assert!(per_level[..29].iter().all(|&n| n == 84), "{per_level:?}");
        assert_eq!(per_level[29], 48);
        for (i, block) in s.blocks().iter().enumerate() {
            let listed = s.neighbours(i as u32).len();
            let counted = s
                .bonds()
                .iter()
                .filter(|b| b.a == i as u32 || b.b == BondEnd::Block(i as u32))
                .count();
            assert_eq!(listed, counted, "block {i} {block:?}");
        }
    }

    /// A config edited after loading cannot bypass validation through `generate`.
    #[test]
    fn generate_rejects_invalid_programmatic_config() {
        let rejected = |cfg: &StructureConfig, field: &str| match generate(&tower(10, 6.2), cfg) {
            Err(StructureError::Config(msg)) => assert!(msg.contains(field), "{msg}"),
            other => panic!("{field}: expected a config rejection, got {other:?}"),
        };
        let mut cfg = shipped_config();
        cfg.static_margin = 4.0;
        cfg.strength_scale = 1e-9;
        rejected(&cfg, "static_margin");
        let mut cfg = shipped_config();
        cfg.materials.concrete.density_kg_m3 = -1.0;
        rejected(&cfg, "materials.concrete.density_kg_m3");
        assert!(generate(&tower(10, 6.2), &shipped_config()).is_ok());
    }

    /// `generate` holds the same `static_margin >= 5.0` boundary as `validate`.
    #[test]
    fn generate_pins_static_margin_boundary() {
        let mut cfg = shipped_config();
        cfg.static_margin = 4.99;
        match generate(&tower(10, 6.2), &cfg) {
            Err(StructureError::Config(msg)) => assert!(msg.contains("static_margin"), "{msg}"),
            other => panic!("static_margin 4.99: expected a config rejection, got {other:?}"),
        }
        cfg.static_margin = 5.0;
        assert!(generate(&tower(10, 6.2), &cfg).is_ok());
    }

    /// Every building of the shipped city for the golden seeds generates.
    #[test]
    fn shipped_city_generates() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/world/city.ron");
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
        let params: citygen::CityParams =
            ron::from_str(&text).unwrap_or_else(|e| panic!("GATE BROKEN: {path}: {e}"));
        let cfg = shipped_config();
        let mut count = 0;
        for seed in [1u64, 2, 42] {
            let city = citygen::generate(seed, &params).unwrap();
            for (i, b) in city.buildings.iter().enumerate() {
                let s =
                    generate(b, &cfg).unwrap_or_else(|e| panic!("seed {seed} building {i}: {e}"));
                let ground: f64 = s
                    .bonds()
                    .iter()
                    .filter(|b| b.kind == BondKind::Ground)
                    .map(|b| f64::from(b.static_load))
                    .sum();
                let expected = G * s.total_mass();
                assert!(
                    (ground - expected).abs() <= 1e-4 * expected,
                    "seed {seed} building {i}: ground load {ground} vs {expected}"
                );
                count += 1;
            }
        }
        assert!(count > 0, "GATE BROKEN: no buildings");
    }
}
