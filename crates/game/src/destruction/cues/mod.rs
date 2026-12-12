//! Collapse cues (model D): the destruction facts of each fixed tick turned into a deterministic
//! stream of `CollapseCue` messages, each with a position, a direction and an energy, for the
//! presentation (dust, debris, glass). Two read-only `FixedPostUpdate` systems derive them; they
//! write no gameplay state and no `Commands`.
//!
//! - `stash_contact_cues` (in `DestructionSystems::Impacts`, after the contact collectors and
//!   before `advance_stress` drains them) keeps this tick's contact loads as facts, unmerged.
//! - `derive_cues` (after `DestructionSystems::Advance`) reads the new `DestructionLog` entries
//!   (`BondBroken`, `Separated` with its `DetachOp` in `BuildingStress.detaches`) and the stash,
//!   sorts every fact by stable data, merges them, applies the per-kind rules and writes the cues.
//!
//! | Kind | Facts | Merge key (after `kind`) | Position | Direction | Magnitude | Extent |
//! |---|---|---|---|---|---|---|
//! | Break | every `BondBroken` (all causes); H from the home of the bond's block `a` | H, material of `a`, cell of the anchor | mean of the anchors | outward | bonds | max anchor distance from the mean |
//! | Fragment | every block of `Separated.fragments`; pieces from the entry's `FragmentOp` | H, material, cell of the block centre | piece-mass-weighted mean of the piece centres | mass-weighted mean piece launch velocity (outward if ~0) | kg of the blocks | max block centre distance + half-extent length |
//! | Separation | each island part of `Separated { island: None }` | building, the part's smallest block | mean of the part's cut anchors | outward | `IslandOp.mass_sum` (kg) | max cut-anchor distance from the mean |
//! | Split | each island part of `Separated { island: Some(e) }` | as Separation | as Separation, in island e's frame | outward | as Separation | as Separation |
//! | Landing | contact loads of a landing (island on a static body or another island, or an island on a compound) | hit body, material of the hit block, cell of the impulse-weighted point | impulse-weighted mean of the points | out of the compound / into the island | N·s (normalised; a domino landing carries `domino.dynamic_factor` as the solver took it) | max point distance from the mean |
//! | Impact | the other contact loads | as Landing | as Landing | out of the hit body | N·s | as Landing |
//!
//! H is the body that held a fact's block before this tick's decision: the static compound, or an
//! island body (`BodyKey`, keyed by its smallest block id, never by `Entity`). Cells are
//! `floor(local / cell_m)` in H's frame (the structure frame for both: an island carries its blocks
//! at their structure poses). `outward` is the horizontal direction from H's local y axis through
//! the point, rotated to world (up when the point lies on the axis).
//!
//! **Rules.** A fact whose block is in a zone, the rubble or gone, or whose island body has no
//! `Transform`, is skipped and counted. A part's cut anchors are those of its bonds to blocks that
//! were attached to H before the decision (same home, not leaving in an earlier op) or that leave in
//! another part of the same entry, and of its ground bonds when H is the compound; a part with none
//! takes its mass-weighted block centre (`CueStats::no_cut`). A contact pair seen from both bodies
//! (two building bodies) keeps one side: the compound's against an island, the smaller `BodyKey`'s
//! between two islands; the dropped side is counted in `CueStats::mirrored`. Facts are sorted by
//! stable data (ids, material, cell, bits) and accumulated in `f64` in that order. Per kind, merges
//! below `min` are dropped, the `max_per_tick` largest are kept, every drop is counted in fact units;
//! the cues are emitted in merge-key order. `key` is the smallest bond (Break) or block id of a cue.

pub mod derive;
pub mod merge;

use bevy::prelude::*;
use serde::Deserialize;
use structure::Material;

pub use derive::{derive_cues, stash_contact_cues};

/// What a cue stands for (module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CueKind {
    Break,
    Fragment,
    Separation,
    Split,
    Landing,
    Impact,
}

impl CueKind {
    pub const ALL: [CueKind; 6] = [
        Self::Break,
        Self::Fragment,
        Self::Separation,
        Self::Split,
        Self::Landing,
        Self::Impact,
    ];

    pub fn index(self) -> usize {
        self as usize
    }
}

/// One collapse cue: `position` (world, m), unit `direction` (world), `magnitude` in the kind's
/// unit (bonds, kg or N·s), `extent` (m) the radius of the merged facts around `position`, `speed`
/// the mean launch speed of a Fragment cue (m/s, 0 for the other kinds). `building` is the root's
/// `StableId`, `key` the smallest bond (Break) or block id of its facts.
#[derive(Message, Clone, Debug, PartialEq)]
pub struct CollapseCue {
    pub step: u64,
    pub kind: CueKind,
    pub material: Material,
    pub building: u64,
    pub key: u32,
    pub position: Vec3,
    pub direction: Vec3,
    pub speed: f32,
    pub magnitude: f32,
    pub extent: f32,
}

/// A cue as bits, for equality across runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CueBits {
    pub step: u64,
    pub kind: CueKind,
    pub material: u8,
    pub building: u64,
    pub key: u32,
    pub position: [u32; 3],
    pub direction: [u32; 3],
    pub speed: u32,
    pub magnitude: u32,
    pub extent: u32,
}

impl CollapseCue {
    pub fn bits(&self) -> CueBits {
        CueBits {
            step: self.step,
            kind: self.kind,
            material: self.material as u8,
            building: self.building,
            key: self.key,
            position: self.position.to_array().map(f32::to_bits),
            direction: self.direction.to_array().map(f32::to_bits),
            speed: self.speed.to_bits(),
            magnitude: self.magnitude.to_bits(),
            extent: self.extent.to_bits(),
        }
    }
}

/// Every cue written, in order. Appended only while the resource exists (gates).
#[derive(Resource, Default)]
pub struct CueRecord(pub Vec<CollapseCue>);

/// Counters of one cue kind. `below_min` and `capped` are in fact units (bonds, kg or N·s),
/// `skipped` in facts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KindStats {
    pub cues: u64,
    pub facts: u64,
    pub below_min: f64,
    pub capped: f64,
    pub skipped: u64,
}

/// Counters of the cue stream (not state).
#[derive(Resource, Default, Debug, Clone)]
pub struct CueStats {
    /// Indexed by `CueKind::index`.
    pub kinds: [KindStats; 6],
    /// Contact loads dropped as the mirror side of a pair.
    pub mirrored: u64,
    /// Separation and Split parts without a cut bond.
    pub no_cut: u64,
    /// Wall time of the last `derive_cues` run, ns.
    pub derive_ns: u64,
}

impl CueStats {
    pub fn kind(&self, kind: CueKind) -> &KindStats {
        &self.kinds[kind.index()]
    }

    fn kind_mut(&mut self, kind: CueKind) -> &mut KindStats {
        &mut self.kinds[kind.index()]
    }
}

/// The cue systems' state: the log entries already read and this tick's contact facts.
#[derive(Resource, Default)]
pub struct CueState {
    log_seen: usize,
    stash: Vec<merge::ContactFact>,
    /// Mirror sides and skipped contact loads of the stash, folded into `CueStats` by `derive_cues`.
    mirrored: u64,
    skipped: [u64; 6],
}

/// `cues` in `destruction.ron`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CueConfig {
    /// Merge cell edge, m, `> 0`.
    pub cell_m: f32,
    pub breaks: CueRule,
    pub fragments: CueRule,
    pub separations: CueRule,
    pub splits: CueRule,
    pub landings: CueRule,
    pub impacts: CueRule,
}

/// A kind's rule: merges with a magnitude below `min` (kind units, `>= 0`) are dropped, at most
/// `max_per_tick` (`>= 1`) of the largest are kept.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CueRule {
    pub min: f32,
    pub max_per_tick: u32,
}

impl CueConfig {
    pub fn rule(&self, kind: CueKind) -> CueRule {
        match kind {
            CueKind::Break => self.breaks,
            CueKind::Fragment => self.fragments,
            CueKind::Separation => self.separations,
            CueKind::Split => self.splits,
            CueKind::Landing => self.landings,
            CueKind::Impact => self.impacts,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        crate::config::positive("cues.cell_m", self.cell_m)?;
        for (name, rule) in [
            ("breaks", self.breaks),
            ("fragments", self.fragments),
            ("separations", self.separations),
            ("splits", self.splits),
            ("landings", self.landings),
            ("impacts", self.impacts),
        ] {
            let min = crate::config::finite(&format!("cues.{name}.min"), rule.min)?;
            if min < 0.0 {
                return Err(format!("cues.{name}.min must be >= 0, got {min}"));
            }
            if rule.max_per_tick < 1 {
                return Err(format!(
                    "cues.{name}.max_per_tick must be >= 1, got {}",
                    rule.max_per_tick
                ));
            }
        }
        Ok(())
    }
}
