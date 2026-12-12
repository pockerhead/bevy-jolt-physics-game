//! The strict RON schema of `assets/game/stress.ron`: solver variant and tolerances, the per-tick
//! iteration budget, impact solves, bond limits and their calibration rule, fragments.
//!
//! Tuning lives in the RON file; laws (gravity `structure::G`, the anchor's zero mass, the
//! [`crate::AngLin6`] layout) stay `const` in code.

use crate::cgnr::Variant;
use crate::stress::{BondLimits, ModeLimits};
use serde::Deserialize;
use std::fmt;
use structure::BondKind;

#[derive(Clone, Debug, PartialEq)]
pub enum ConfigError {
    Parse(String),
    /// The field and what is wrong with it.
    Invalid {
        field: String,
        detail: String,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Parse(e) => write!(f, "stress config: parse: {e}"),
            ConfigError::Invalid { field, detail } => write!(f, "stress config: {field} {detail}"),
        }
    }
}

impl std::error::Error for ConfigError {}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImpactConfig {
    /// Solver metric of the impact subgraphs (the gravity solve uses the top-level `variant`; the
    /// two solutions superpose as equilibrium solutions of their loads).
    pub variant: Variant,
    /// Factor on the contact force put on the impact solve.
    pub force_scale: f64,
    /// An impact breaks only bonds whose contact centre lies within this distance of one of its
    /// contact points, m: a hit punches a local hole; farther bonds lose health only, and gravity
    /// decides what the hole does to the rest.
    pub break_radius: f64,
    /// `force_scale` and `break_radius` on a fallen part (island): its bonds keep the limits they
    /// were calibrated with while carrying the floors above, which a lying part no longer needs,
    /// so its hits and landings are scaled up instead.
    pub island_force_scale: f64,
    pub island_break_radius: f64,
    /// Hops of the free-body subgraph around hit nodes without a ground bond.
    pub free_hops: u32,
    /// Hops of the anchored subgraph around hit nodes that own a ground bond.
    pub anchored_hops: u32,
    /// `|B^T r| / |b|` of the impact solves.
    pub tolerance: f64,
    pub max_iterations: u32,
    pub max_subgraph_bonds: u32,
}

/// Whole-body loads of a moving island body (model D, `whole` in the game): every island with a
/// contact in a tick is solved as one free body over all its bonds, loaded by d'Alembert's inertial
/// forces of its measured motion and by its contact forces.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WholeBodyConfig {
    /// Factor on the fatal limits of an island's bonds in its whole-body solve (`0 < x <= 100`): a
    /// bond breaks when one mode reaches `limit_scale` x its fatal stress (on its remaining area).
    /// The limits are margins over each bond's stress at rest, so a factor over 1 is the share of a
    /// dynamic load a bond takes beyond its rest margin.
    pub limit_scale: f64,
    /// An island with only held contacts (no start this tick) is solved while its fastest block
    /// moves at least this fast, m/s (`> 0`): a resting island's loads do not change.
    pub min_speed: f64,
    /// Seconds over which the structure takes the velocity change of an impact tick (a tick with
    /// a contact start, `> 0`): Jolt stops a rigid body in one step, so its inertial and contact
    /// loads of that step are scaled by `min(1, dt / impact_seconds)`.
    pub impact_seconds: f64,
    /// Whole-body solves per fixed tick over every building (`>= 1`), most loaded first; the
    /// others wait for the next tick with their loads.
    pub max_solves_per_tick: u32,
    /// Blocks of the whole-body solves of one fixed tick over every building (`>= 1`): the most
    /// loaded set is always solved, the next ones only while the sum stays within this.
    pub max_blocks_per_tick: u32,
    /// A bond over its scaled limit breaks only if its ratio is at least this share of the
    /// solve's largest ratio (`0 < x <= 1`): failure starts where the elastic solution is worst;
    /// what it changes in the load paths is measured at the next ticks.
    pub break_band: f64,
    /// Held contact points spread over much less than this, m, take little of the moment a body
    /// needs from its contacts (`> 0`; damped least squares, `ε = n span²`): a part resting on
    /// two close points cannot stand on them; the free-body solve relieves that moment.
    pub moment_span_m: f64,
    /// Contact capacity (`> 0`): a block carrying contact forces passes at most this factor x
    /// Σ over its intact bonds of `limit_scale` x fatal compression x area x health; over it the
    /// block crushes (its bonds break) and the rest of the reaction stays in the body's momentum.
    pub crush_factor: f64,
    /// A whole-body solve runs on the task pool and is taken `max(solve_ticks, ceil(bonds /
    /// bonds_per_tick))` fixed ticks after it started (both `>= 1`): a fixed due step, so its
    /// breaks land at the same step on any machine.
    pub solve_ticks: u32,
    pub bonds_per_tick: u64,
    /// Section cuts of a whole-body decision ([`SectionRule`]).
    pub section: SectionRule,
}

/// Which storey section of an island a whole-body decision cuts through. A section is the cut
/// between two structure levels; its peak is the largest ratio (stress over the scaled fatal limit)
/// of the bonds crossing it, outside the crushed blocks. A cut section breaks every bond crossing
/// it, so the island separates there instead of keeping the partial breaks of its worst bonds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum SectionRule {
    /// No section cut: only the bonds over their limit within the band break.
    Off,
    /// In the solve of a landing tick (a start against a static body or another island whose load
    /// passed the impact filters, or a strike's hinge release; not the later ticks of its stop nor a
    /// slow re-touch), the section of the largest
    /// interior local maximum of the section peaks (a bending hump between the ends of the
    /// island, not at a contact end), if its peak is over 1.
    Hump,
}

/// Hinges of parts undermined on one side (model D): such a part leaves its stump as a dynamic
/// body pinned to it by a joint along the edge it leans over, so it rotates towards the side that
/// lost its support before it falls free.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HingeConfig {
    /// Off: every part cut off its stump falls free.
    pub enabled: bool,
    /// Parts of fewer blocks get no hinge (`>= 1`).
    pub min_blocks: u32,
    /// Smallest horizontal distance of the part's centre of mass past the edge, m (`> 0`); a part
    /// whose centre of mass lies over its stump gets no hinge.
    pub min_lever: f64,
    /// Contacts of the cut within this distance of its outermost one in the lean direction form
    /// the edge, m (`> 0`).
    pub edge_band: f64,
    /// The hinge releases once the part turned this far from its pose at the hinge, degrees
    /// (`0 < x <= 90`).
    pub release_angle_deg: f64,
    /// ... or once the joint's force passes this many times the body's weight (`> 0`).
    pub release_force_weights: f64,
    /// ... or this long after it formed, s (`> 0`).
    pub max_seconds: f64,
}

/// A falling part on another building (model D): what an island of one building puts on the
/// static compound of another while it lands and rests there, so a toppled tower brings part of
/// its neighbour down.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DominoConfig {
    /// Factor on the landing impulse of such an island on the other building's blocks
    /// (`1 <= x <= 10`): a load applied suddenly strains a structure about twice as much as the
    /// same load applied slowly.
    pub dynamic_factor: f64,
    /// Share of the island's weight carried by the blocks it rests on while the contacts hold
    /// (`0 <= x <= 1`): the weight over all its held contacts in equal parts, each part on the
    /// other building's block as a load of its gravity solve.
    pub weight_share: f64,
    /// A resting load is set again only once it changed by this fraction of itself or moved
    /// farther than `move_m` (`0 < x <= 1`): every change starts a gravity epoch.
    pub min_change: f64,
    /// ... m (`> 0`).
    pub move_m: f64,
}

/// Limits per bond kind, Pa.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimitTable {
    pub ground: BondLimits,
    pub vertical: BondLimits,
    pub lateral: BondLimits,
    pub attachment: BondLimits,
}

impl LimitTable {
    pub fn get(&self, kind: BondKind) -> &BondLimits {
        match kind {
            BondKind::Ground => &self.ground,
            BondKind::Vertical => &self.vertical,
            BondKind::Lateral => &self.lateral,
            BondKind::Attachment => &self.attachment,
        }
    }

    pub fn scaled(&self, factor: f64) -> Self {
        Self {
            ground: self.ground.scaled(factor),
            vertical: self.vertical.scaled(factor),
            lateral: self.lateral.scaled(factor),
            attachment: self.attachment.scaled(factor),
        }
    }
}

/// How the per-bond limits are resolved (see [`crate::limits`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum CalibrationRule {
    /// The `limits` table per bond kind, calibrated offline from the intact stresses.
    PerKind,
    /// Per bond: the larger of the `limits` table (material floors) and a margin over the bond's
    /// own stress at rest.
    PerBond,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Calibration {
    pub rule: CalibrationRule,
    /// Elastic limit over the stress at rest (`> 1`).
    pub elastic_margin: f64,
    /// Fatal limit over the stress at rest (`>= elastic_margin`).
    pub fatal_margin: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum FragmentMode {
    /// Recursive splits of the block box into cuboid pieces.
    Cuboid,
    /// A cell set of the pre-generated pattern library, rotated and scaled to the block (needs
    /// convex hull colliders).
    Pattern,
}

/// Where the sites of a library pattern crowd.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum PatternKind {
    /// Sites spread over the whole cube.
    Uniform,
    /// Part of the sites crowd around a corner of the cube.
    Corner,
    /// Part of the sites crowd around a point on a face of the cube.
    Face,
}

/// The fracture pattern library: Voronoi cell sets of the unit cube generated once at load.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PatternConfig {
    /// Patterns in the library.
    pub count: u32,
    /// Seed of the library (pattern `i` draws from its own stream of this seed).
    pub seed: u64,
    /// Fewest and most sites (cells) of one pattern.
    pub sites_min: u32,
    pub sites_max: u32,
    /// Share of a crowded pattern's sites placed around its dense point, 0 to 1.
    pub dense_share: f64,
    /// Largest distance of a crowded site from the dense point, in cube sides.
    pub dense_radius: f64,
    /// Smallest distance between two sites, in cube sides: bounds the smallest cell from below.
    pub min_site_gap: f64,
    /// Kinds assigned to the patterns in turn (pattern `i` gets `kinds[i % len]`).
    pub kinds: Vec<PatternKind>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FragmentConfig {
    pub mode: FragmentMode,
    /// Blocks whose centre lies within this distance of a contact point fragment, m.
    pub radius: f64,
    pub pieces_per_block: u32,
    /// Smallest piece side, m.
    pub min_piece_m: f64,
    /// Pull of the split planes towards the contact, 0 (uniform) to 1.
    pub bias: f64,
    /// Outward speed of the pieces away from the contact, m/s.
    pub spread_speed: f64,
    /// Islands of at most this many blocks leave as fragment pieces (counted against
    /// `max_destruction_bodies`), not as island bodies, so small debris never takes the island
    /// slots a falling upper part needs (`>= 1`).
    pub rubble_island_blocks: u32,
    /// A column whose vertical or ground bond breaks by gravity in compression is crushed: it
    /// leaves as resting pieces, so the part it carried loses its physical support too.
    pub crush_columns: bool,
    /// Debris budget: when the live pieces pass this share of `max_destruction_bodies` (or the
    /// live islands this share of `max_islands_in_flight`), the oldest slow ones (asleep, or
    /// slower than `evict_speed`) merge into their building's rubble before their rest time, so
    /// a new separation finds room (`0 < evict_above <= 1`).
    pub evict_above: f64,
    /// m/s, `> 0`.
    pub evict_speed: f64,
    /// Seconds a body must stay slower than `evict_speed` before it counts as slow (`> 0`): a
    /// part released at rest is slow for its first ticks of fall.
    pub evict_seconds: f64,
    pub patterns: PatternConfig,
}

impl FragmentConfig {
    /// The most pieces one block breaks into: `pieces_per_block` cuboids, or the most cells of a
    /// library pattern (`sites_max`; a pattern drops the sites it cannot place, never adds one).
    pub fn max_pieces_per_block(&self) -> u32 {
        match self.mode {
            FragmentMode::Cuboid => self.pieces_per_block.max(1),
            FragmentMode::Pattern => self.patterns.sites_max.max(1),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StressConfig {
    pub variant: Variant,
    /// `|B^T r| / |b|` of the gravity epochs (Blast's scaled units).
    pub tolerance: f64,
    /// Tolerance of the intact solve at city load (`<= tolerance`).
    pub precompute_tolerance: f64,
    /// Bond-iterations of one building's gravity epoch per fixed tick, solved on a task pool.
    pub iterations_per_tick: u64,
    /// Fixed ticks of one gravity slice: a slice starts at a fixed step and its result is taken
    /// `slice_ticks` steps later, whatever the thread timing (`>= 1`).
    pub slice_ticks: u32,
    /// Intact precomputes in flight on the task pool at once (`>= 1`).
    pub precompute_in_flight: u32,
    /// Floating-point operations of one building's direct gravity epoch per fixed tick (direct
    /// variants): a direct slice is taken `max(slice_ticks, ceil(flops / direct_flops_per_tick))`
    /// steps after it starts, `flops` the factorization estimate of its graph (`> 0`).
    pub direct_flops_per_tick: f64,
    /// Direct gravity epochs assumed to run at once (`>= 1`): a direct slice that starts while
    /// every lane is busy is due its own ticks after the earliest lane frees, so several buildings
    /// solving at once make the decisions later instead of the fixed step wait for the pool.
    pub gravity_lanes: u32,
    pub impact: ImpactConfig,
    pub whole_body: WholeBodyConfig,
    pub hinge: HingeConfig,
    pub domino: DominoConfig,
    pub max_break_rounds: u32,
    /// m/s.
    pub max_debris_speed: f64,
    /// Piece speed of the debug demolition hit along the hit direction, m/s.
    pub demolition_speed: f64,
    pub limits: LimitTable,
    pub calibration: Calibration,
    pub fragment: FragmentConfig,
}

/// Upper bound of `fragment.patterns.sites_max`: cell building is quadratic in the sites.
const MAX_PATTERN_SITES: u32 = 64;

fn invalid(field: impl Into<String>, detail: impl Into<String>) -> ConfigError {
    ConfigError::Invalid {
        field: field.into(),
        detail: detail.into(),
    }
}

fn positive(field: &str, value: f64) -> Result<(), ConfigError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(invalid(
            field,
            format!("must be finite and > 0, got {value}"),
        ))
    }
}

fn hops(field: &str, value: u32) -> Result<(), ConfigError> {
    if (1..=16).contains(&value) {
        Ok(())
    } else {
        Err(invalid(field, format!("must be in 1..=16, got {value}")))
    }
}

fn mode(field: &str, m: &ModeLimits) -> Result<(), ConfigError> {
    positive(&format!("{field}.elastic"), m.elastic)?;
    positive(&format!("{field}.fatal"), m.fatal)?;
    if m.elastic > m.fatal {
        return Err(invalid(
            field,
            format!("needs elastic <= fatal, got {} > {}", m.elastic, m.fatal),
        ));
    }
    Ok(())
}

impl StressConfig {
    /// Parses and validates a stress config (strict: unknown fields are rejected).
    pub fn from_ron_str(text: &str) -> Result<Self, ConfigError> {
        let config: Self = ron::from_str(text).map_err(|e| ConfigError::Parse(e.to_string()))?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        positive("precompute_tolerance", self.precompute_tolerance)?;
        if !(self.precompute_tolerance <= self.tolerance && self.tolerance <= 0.1) {
            return Err(invalid(
                "tolerance",
                format!(
                    "needs 0 < precompute_tolerance <= tolerance <= 0.1, got {} and {}",
                    self.precompute_tolerance, self.tolerance
                ),
            ));
        }
        if self.iterations_per_tick < 1 {
            return Err(invalid("iterations_per_tick", "must be >= 1, got 0"));
        }
        if self.slice_ticks < 1 {
            return Err(invalid("slice_ticks", "must be >= 1, got 0"));
        }
        if self.precompute_in_flight < 1 {
            return Err(invalid("precompute_in_flight", "must be >= 1, got 0"));
        }
        positive("direct_flops_per_tick", self.direct_flops_per_tick)?;
        if self.gravity_lanes < 1 {
            return Err(invalid("gravity_lanes", "must be >= 1, got 0"));
        }
        let i = &self.impact;
        positive("impact.force_scale", i.force_scale)?;
        positive("impact.break_radius", i.break_radius)?;
        positive("impact.island_force_scale", i.island_force_scale)?;
        positive("impact.island_break_radius", i.island_break_radius)?;
        hops("impact.free_hops", i.free_hops)?;
        hops("impact.anchored_hops", i.anchored_hops)?;
        positive("impact.tolerance", i.tolerance)?;
        if i.tolerance > 0.1 {
            return Err(invalid(
                "impact.tolerance",
                format!("must be <= 0.1, got {}", i.tolerance),
            ));
        }
        if i.max_iterations < 1 {
            return Err(invalid("impact.max_iterations", "must be >= 1, got 0"));
        }
        if i.max_subgraph_bonds < 1 {
            return Err(invalid("impact.max_subgraph_bonds", "must be >= 1, got 0"));
        }
        let w = &self.whole_body;
        if !(w.limit_scale.is_finite() && w.limit_scale > 0.0 && w.limit_scale <= 100.0) {
            return Err(invalid(
                "whole_body.limit_scale",
                format!("must be in (0, 100], got {}", w.limit_scale),
            ));
        }
        positive("whole_body.min_speed", w.min_speed)?;
        positive("whole_body.impact_seconds", w.impact_seconds)?;
        if w.max_solves_per_tick < 1 {
            return Err(invalid(
                "whole_body.max_solves_per_tick",
                "must be >= 1, got 0",
            ));
        }
        if w.max_blocks_per_tick < 1 {
            return Err(invalid(
                "whole_body.max_blocks_per_tick",
                "must be >= 1, got 0",
            ));
        }
        positive("whole_body.moment_span_m", w.moment_span_m)?;
        if !(w.break_band > 0.0 && w.break_band <= 1.0) {
            return Err(invalid(
                "whole_body.break_band",
                format!("must be in (0, 1], got {}", w.break_band),
            ));
        }
        positive("whole_body.crush_factor", w.crush_factor)?;
        if w.solve_ticks < 1 {
            return Err(invalid("whole_body.solve_ticks", "must be >= 1, got 0"));
        }
        if w.bonds_per_tick < 1 {
            return Err(invalid("whole_body.bonds_per_tick", "must be >= 1, got 0"));
        }
        let h = &self.hinge;
        if h.min_blocks < 1 {
            return Err(invalid("hinge.min_blocks", "must be >= 1, got 0"));
        }
        positive("hinge.min_lever", h.min_lever)?;
        positive("hinge.edge_band", h.edge_band)?;
        if !(h.release_angle_deg > 0.0 && h.release_angle_deg <= 90.0) {
            return Err(invalid(
                "hinge.release_angle_deg",
                format!("must be in (0, 90], got {}", h.release_angle_deg),
            ));
        }
        positive("hinge.release_force_weights", h.release_force_weights)?;
        positive("hinge.max_seconds", h.max_seconds)?;
        let d = &self.domino;
        if !(d.dynamic_factor >= 1.0 && d.dynamic_factor <= 10.0) {
            return Err(invalid(
                "domino.dynamic_factor",
                format!("must be in [1, 10], got {}", d.dynamic_factor),
            ));
        }
        if !(d.weight_share >= 0.0 && d.weight_share <= 1.0) {
            return Err(invalid(
                "domino.weight_share",
                format!("must be in [0, 1], got {}", d.weight_share),
            ));
        }
        if !(d.min_change > 0.0 && d.min_change <= 1.0) {
            return Err(invalid(
                "domino.min_change",
                format!("must be in (0, 1], got {}", d.min_change),
            ));
        }
        positive("domino.move_m", d.move_m)?;
        if self.max_break_rounds < 1 {
            return Err(invalid("max_break_rounds", "must be >= 1, got 0"));
        }
        positive("max_debris_speed", self.max_debris_speed)?;
        positive("demolition_speed", self.demolition_speed)?;
        for (name, kind) in [
            ("ground", &self.limits.ground),
            ("vertical", &self.limits.vertical),
            ("lateral", &self.limits.lateral),
            ("attachment", &self.limits.attachment),
        ] {
            mode(&format!("limits.{name}.compression"), &kind.compression)?;
            mode(&format!("limits.{name}.tension"), &kind.tension)?;
            mode(&format!("limits.{name}.shear"), &kind.shear)?;
        }
        let c = &self.calibration;
        if !(c.elastic_margin.is_finite() && c.elastic_margin > 1.0) {
            return Err(invalid(
                "calibration.elastic_margin",
                format!("must be > 1, got {}", c.elastic_margin),
            ));
        }
        if !(c.fatal_margin.is_finite() && c.fatal_margin >= c.elastic_margin) {
            return Err(invalid(
                "calibration.fatal_margin",
                format!(
                    "must be >= elastic_margin ({}), got {}",
                    c.elastic_margin, c.fatal_margin
                ),
            ));
        }
        let f = &self.fragment;
        positive("fragment.radius", f.radius)?;
        if f.rubble_island_blocks < 1 {
            return Err(invalid(
                "fragment.rubble_island_blocks",
                "must be >= 1, got 0",
            ));
        }
        if f.pieces_per_block < 1 {
            return Err(invalid("fragment.pieces_per_block", "must be >= 1, got 0"));
        }
        positive("fragment.min_piece_m", f.min_piece_m)?;
        if !(f.evict_above > 0.0 && f.evict_above <= 1.0) {
            return Err(invalid(
                "fragment.evict_above",
                format!("must be in (0, 1], got {}", f.evict_above),
            ));
        }
        positive("fragment.evict_speed", f.evict_speed)?;
        positive("fragment.evict_seconds", f.evict_seconds)?;
        if !(0.0..=1.0).contains(&f.bias) {
            return Err(invalid(
                "fragment.bias",
                format!("must be in [0, 1], got {}", f.bias),
            ));
        }
        if !(f.spread_speed.is_finite() && f.spread_speed >= 0.0) {
            return Err(invalid(
                "fragment.spread_speed",
                format!("must be finite and >= 0, got {}", f.spread_speed),
            ));
        }
        let p = &f.patterns;
        if p.count < 1 {
            return Err(invalid("fragment.patterns.count", "must be >= 1, got 0"));
        }
        if !(1 <= p.sites_min && p.sites_min <= p.sites_max && p.sites_max <= MAX_PATTERN_SITES) {
            return Err(invalid(
                "fragment.patterns.sites_min",
                format!(
                    "needs 1 <= sites_min <= sites_max <= {MAX_PATTERN_SITES}, got {} and {}",
                    p.sites_min, p.sites_max
                ),
            ));
        }
        if !(0.0..=1.0).contains(&p.dense_share) {
            return Err(invalid(
                "fragment.patterns.dense_share",
                format!("must be in [0, 1], got {}", p.dense_share),
            ));
        }
        if !(p.dense_radius > 0.0 && p.dense_radius <= 1.0) {
            return Err(invalid(
                "fragment.patterns.dense_radius",
                format!("must be in (0, 1], got {}", p.dense_radius),
            ));
        }
        if !(p.min_site_gap > 0.0 && p.min_site_gap <= 0.5) {
            return Err(invalid(
                "fragment.patterns.min_site_gap",
                format!("must be in (0, 0.5], got {}", p.min_site_gap),
            ));
        }
        if p.kinds.is_empty() {
            return Err(invalid("fragment.patterns.kinds", "must not be empty"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHIPPED: &str = include_str!("../../../assets/game/stress.ron");

    #[test]
    fn shipped_file_loads() {
        let config = StressConfig::from_ron_str(SHIPPED).expect("shipped stress.ron");
        assert!(config.precompute_tolerance <= config.tolerance);
    }

    fn rejected(text: &str) -> ConfigError {
        StressConfig::from_ron_str(text).expect_err("must be rejected")
    }

    #[test]
    fn unknown_field_is_rejected() {
        let text = SHIPPED.replacen("max_break_rounds:", "max_brake_rounds:", 1);
        assert!(matches!(rejected(&text), ConfigError::Parse(e) if e.contains("max_brake_rounds")));
    }

    #[test]
    fn max_pieces_per_block_follows_the_mode() {
        let mut f = StressConfig::from_ron_str(SHIPPED).unwrap().fragment;
        f.mode = FragmentMode::Pattern;
        assert_eq!(f.max_pieces_per_block(), f.patterns.sites_max);
        f.mode = FragmentMode::Cuboid;
        assert_eq!(f.max_pieces_per_block(), f.pieces_per_block);
    }

    #[test]
    fn section_rule_is_strict() {
        let config = StressConfig::from_ron_str(SHIPPED).unwrap();
        assert_eq!(config.whole_body.section, SectionRule::Hump);
        let text = SHIPPED.replacen("section: Hump", "section: Band", 1);
        assert!(matches!(rejected(&text), ConfigError::Parse(e) if e.contains("Band")));
    }

    #[test]
    fn elastic_margin_one_is_rejected() {
        let config = StressConfig::from_ron_str(SHIPPED).unwrap();
        let old = format!("elastic_margin: {:?}", config.calibration.elastic_margin);
        assert!(
            SHIPPED.contains(&old),
            "GATE BROKEN: {old} not in the shipped file"
        );
        let text = SHIPPED.replacen(&old, "elastic_margin: 1.0", 1);
        assert!(matches!(
            rejected(&text),
            ConfigError::Invalid { field, .. } if field == "calibration.elastic_margin"
        ));
    }

    #[test]
    fn elastic_over_fatal_is_rejected() {
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.limits.lateral.shear = ModeLimits {
            elastic: 2.0e6,
            fatal: 1.0e6,
        };
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "limits.lateral.shear"
        ));
    }

    #[test]
    fn zero_slice_ticks_are_rejected() {
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.slice_ticks = 0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "slice_ticks"
        ));
    }

    #[test]
    fn zero_direct_flops_per_tick_are_rejected() {
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.direct_flops_per_tick = 0.0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "direct_flops_per_tick"
        ));
    }

    #[test]
    fn debris_budget_fields_are_validated() {
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.gravity_lanes = 0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "gravity_lanes"
        ));
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.fragment.evict_above = 1.5;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "fragment.evict_above"
        ));
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.fragment.evict_speed = 0.0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "fragment.evict_speed"
        ));
    }

    #[test]
    fn whole_body_fields_are_validated() {
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.whole_body.limit_scale = 150.0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "whole_body.limit_scale"
        ));
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.whole_body.min_speed = 0.0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "whole_body.min_speed"
        ));
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.whole_body.max_solves_per_tick = 0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "whole_body.max_solves_per_tick"
        ));
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.whole_body.break_band = 0.0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "whole_body.break_band"
        ));
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.whole_body.moment_span_m = 0.0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "whole_body.moment_span_m"
        ));
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.whole_body.crush_factor = 0.0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "whole_body.crush_factor"
        ));
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.whole_body.solve_ticks = 0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "whole_body.solve_ticks"
        ));
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.whole_body.bonds_per_tick = 0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "whole_body.bonds_per_tick"
        ));
    }

    #[test]
    fn hinge_fields_are_validated() {
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.hinge.min_blocks = 0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "hinge.min_blocks"
        ));
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.hinge.release_angle_deg = 120.0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "hinge.release_angle_deg"
        ));
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        config.hinge.max_seconds = 0.0;
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "hinge.max_seconds"
        ));
    }

    #[test]
    fn domino_fields_are_validated() {
        for (field, edit) in [
            (
                "domino.dynamic_factor",
                (|c: &mut StressConfig| c.domino.dynamic_factor = 0.5) as fn(&mut StressConfig),
            ),
            ("domino.weight_share", |c| c.domino.weight_share = 1.5),
            ("domino.min_change", |c| c.domino.min_change = 0.0),
            ("domino.move_m", |c| c.domino.move_m = 0.0),
        ] {
            let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
            edit(&mut config);
            assert!(
                matches!(config.validate(), Err(ConfigError::Invalid { field: f, .. }) if f == field),
                "{field}"
            );
        }
    }

    #[test]
    fn pattern_sites_out_of_order_are_rejected() {
        let mut config = StressConfig::from_ron_str(SHIPPED).unwrap();
        let p = &mut config.fragment.patterns;
        (p.sites_min, p.sites_max) = (p.sites_max + 1, p.sites_max);
        assert!(matches!(
            config.validate(),
            Err(ConfigError::Invalid { field, .. }) if field == "fragment.patterns.sites_min"
        ));
    }
}
