//! Strict loader of `assets/game/destruction.ron`.

use super::cues::CueConfig;
use crate::config::{ConfigError, finite, load_ron, positive};
use crate::physics::PhysicsConfig;
use crate::proving_ground::ProvingGroundConfig;
use crate::proving_ground::config::{FIXED_BODIES, MAX_BUILDING_BLOCKS, WeldSolver};
use bevy::prelude::Resource;
use oxijolt_bevy::oxijolt::limits::{MAX_ACCELERATION, MAX_SHAPE_EXTENT};
use serde::Deserialize;
use std::path::Path;

/// Half extent of the sentinel child's cube, m. A law: the sentinel is an inert placeholder.
pub const SENTINEL_HALF_EXTENT: f32 = 0.05;

/// Which destruction model the App runs, fixed at plugin build (`model` in `destruction.ron`,
/// overridden by `--destruction-model`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum DestructionModel {
    /// Damage zones woken into welded dynamic blocks (`damage`, `welds`, `islands`).
    C,
    /// A bond graph per building with a stress solver; no welds (`stress`).
    D,
}

#[derive(Resource, Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DestructionConfig {
    pub model: DestructionModel,
    /// `false`: city buildings stay render-only.
    pub city_compounds: bool,
    /// Compound children spawned per fixed tick (at least one whole building), `>= 1`.
    pub compound_blocks_per_step: u32,
    /// Most live dynamic zone blocks, `>= 1`.
    pub max_destruction_bodies: u32,
    /// Most island bodies in flight, `>= 1`.
    pub max_islands_in_flight: u32,
    /// Depth of the sentinel child below the root, m.
    pub sentinel_depth: f32,
    pub hit: HitConfig,
    pub welds: WeldConfig,
    pub lifetime: LifetimeConfig,
    /// When piles of debris at rest are put to sleep (model D, `stress::piles`). Required: a
    /// missing block fails the load instead of turning the feature off.
    pub pile_sleep: PileSleepConfig,
    pub impact: ImpactConfig,
    pub perf: DestructionPerf,
    /// Merge cell, thresholds and per-tick caps of the collapse cues (model D, `cues`).
    pub cues: CueConfig,
    /// `--idle-skip` (not in the file, on by default): model D's indexed reads of held contacts,
    /// domino owners and lazy live-zone tests; off keeps the reference reads (`stress::advance`).
    #[serde(skip, default = "idle_skip_on")]
    pub idle_skip: bool,
}

fn idle_skip_on() -> bool {
    true
}

/// The debug hit.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HitConfig {
    /// Damage-zone radius, m.
    pub radius: f32,
    /// Distance of the hit point ahead of the camera focus, m.
    pub reach: f32,
    /// Height of the hit point above the ground, m.
    pub height: f32,
    /// m/s² given to every zone body while pushed.
    pub push_acceleration: f32,
    /// Fixed ticks of the push, `>= welds.confirm_steps`.
    pub push_steps: u32,
}

/// Breakable welds of woken zones.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeldConfig {
    /// Consecutive over-limit steps before a weld breaks, `>= 1`.
    pub confirm_steps: u16,
    /// Steps after the building's last op at which a zone arms if not asleep, `>= 1`.
    pub arm_after_steps: u32,
    /// Per-weld solver overrides; `None` keeps the world's solver.
    pub solver: Option<WeldSolver>,
}

/// Lifetime of destruction bodies (zone and island bodies).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LifetimeConfig {
    /// Seconds a body sleeps before it may merge into its building's static rubble, `> 0`.
    pub rest_seconds: f32,
    /// Depth below the ground plane under which a body is removed, m, `> ground_thickness`.
    pub kill_depth: f32,
    /// A body whose position stays within `still_m` (m, `> 0`) of an anchor for `still_seconds`
    /// (`> 0`) counts as resting even if Jolt keeps it awake. Its still clock restarts each time it
    /// gets `still_creep_m` (m, `0 < still_creep_m <= still_m`) farther from the anchor than at the
    /// last restart.
    pub still_m: f32,
    pub still_seconds: f32,
    pub still_creep_m: f32,
}

/// Pile sleep (model D, `stress::piles`): a pile (fragment pieces and island bodies touching each
/// other) whose awake members all stayed within `still_m` of an anchor for `still_seconds` is put
/// to sleep whole, once, until Jolt wakes it.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PileSleepConfig {
    pub mode: PileSleepMode,
    /// m, `> 0`; at most `0.5` (a sanity bound, not a measured limit).
    pub still_m: f32,
    /// s, `> 0`.
    pub still_seconds: f32,
}

/// What pile sleep does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum PileSleepMode {
    /// Nothing: no pile is put to sleep, the rest merge runs as before.
    Off,
    /// Piles at rest are put to sleep; a slept pile's members never merge by their rest, they
    /// leave only by eviction or once woken.
    Hold,
    /// `Hold`, and a slept pile that slept `lifetime.rest_seconds` goes into rubble whole, in one
    /// tick, or stays a sleeping dynamic pile (`stress::pile_merge`).
    Whole,
}

/// The sanity bound of `pile_sleep.still_m`, m.
const PILE_STILL_MAX_M: f32 = 0.5;

impl PileSleepConfig {
    fn validate(&self) -> Result<(), String> {
        positive("pile_sleep.still_m", self.still_m)?;
        positive("pile_sleep.still_seconds", self.still_seconds)?;
        if self.still_m > PILE_STILL_MAX_M {
            return Err(format!(
                "pile_sleep.still_m must be <= {PILE_STILL_MAX_M}, got {}",
                self.still_m
            ));
        }
        Ok(())
    }
}

/// Impact damage: a contact on a static compound block wakes a zone around the block when Jolt's
/// impulse estimate passes `min_impulse` and the speed change it gives the impactor
/// (impulse / impactor `Mass`) passes `min_speed`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImpactConfig {
    /// N·s, `> 0`.
    pub min_impulse: f32,
    /// m/s, `> 0`.
    pub min_speed: f32,
    /// Zone radius at `min_impulse`, m; `0 <= min_radius <= max_radius`.
    pub min_radius: f32,
    pub max_radius: f32,
    /// radius = `min_radius * (impulse / min_impulse)^radius_exponent`, clamped; in `[0, 1]`.
    pub radius_exponent: f32,
    /// m/s² given to an impact zone's bodies while pushed (0 = no push).
    pub push_acceleration: f32,
    /// Impacts queued per fixed tick over all buildings, `>= 1`.
    pub max_per_step: u32,
    /// Impacts queued per building per fixed tick, `>= 1`.
    pub max_per_building_per_step: u32,
    /// An impact is dropped while its building has this many hits waiting, `>= 1`.
    pub max_queued_per_building: u32,
}

impl ImpactConfig {
    fn validate(&self) -> Result<(), String> {
        positive("impact.min_impulse", self.min_impulse)?;
        positive("impact.min_speed", self.min_speed)?;
        finite("impact.min_radius", self.min_radius)?;
        finite("impact.max_radius", self.max_radius)?;
        if !(0.0 <= self.min_radius && self.min_radius <= self.max_radius) {
            return Err(format!(
                "impact.min_radius / impact.max_radius must satisfy 0 <= min_radius <= max_radius, got {} / {}",
                self.min_radius, self.max_radius
            ));
        }
        if !(0.0..=1.0).contains(&self.radius_exponent) {
            return Err(format!(
                "impact.radius_exponent must be in [0, 1], got {}",
                self.radius_exponent
            ));
        }
        if !(0.0..=MAX_ACCELERATION).contains(&self.push_acceleration) {
            return Err(format!(
                "impact.push_acceleration must be in [0, {MAX_ACCELERATION}], got {}",
                self.push_acceleration
            ));
        }
        at_least_one("impact.max_per_step", self.max_per_step)?;
        at_least_one(
            "impact.max_per_building_per_step",
            self.max_per_building_per_step,
        )?;
        at_least_one(
            "impact.max_queued_per_building",
            self.max_queued_per_building,
        )
    }
}

/// The windowed perf run's collapse.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DestructionPerf {
    pub collapse: Option<PerfCollapse>,
    /// The scripted laser of `--perf-scene laser`.
    pub laser: Option<PerfLaser>,
    /// The waves and phases of `--perf-scene steady`.
    pub steady: Option<PerfSteady>,
    /// The waves and phases of `--perf-scene many`.
    pub many: Option<PerfSteady>,
    /// City buildings whose level-0 column row on their local +x side the collapse hit also
    /// demolishes, in the same tick (`--perf-undermine`; not in the file).
    #[serde(skip)]
    pub undermine: Vec<u32>,
    /// `--perf-scene`: the scripted scene instead of the legacy box batch and proving building
    /// (not in the file).
    #[serde(skip)]
    pub scene: Option<PerfSceneKind>,
    /// `--perf-steps`: the run stops this many fixed steps after the trigger (not in the file).
    #[serde(skip)]
    pub stop_steps: Option<u32>,
}

/// The scripted scenes of the windowed perf run (`--perf-scene`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PerfSceneKind {
    /// The collapse hit of `perf.collapse` (and `--perf-undermine`) on the city alone.
    Burst,
    /// The hero sweeps the eye laser across the facade of `perf.collapse.building`.
    Laser,
    /// Collapses in waves up to the debris cap, then settle, idle and walk phases (`perf.steady`).
    Steady,
    /// The steady scene's waves over many buildings (`perf.many`).
    Many,
}

/// The laser scene (`perf_scene::laser_pose`): the hero stands `standoff_m` m beyond the building's
/// reach and sweeps the beam across the facade with period `sweep_seconds` s while the aim height
/// falls from `top_m` to `bottom_m` m over `descend_steps` ticks; it fires until `fire_steps`.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerfLaser {
    pub standoff_m: f32,
    pub top_m: f32,
    pub bottom_m: f32,
    pub sweep_seconds: f32,
    pub descend_steps: u32,
    pub fire_steps: u32,
}

impl PerfLaser {
    fn validate(&self) -> Result<(), String> {
        positive("perf.laser.standoff_m", self.standoff_m)?;
        positive("perf.laser.top_m", self.top_m)?;
        positive("perf.laser.bottom_m", self.bottom_m)?;
        positive("perf.laser.sweep_seconds", self.sweep_seconds)?;
        if self.top_m <= self.bottom_m {
            return Err(format!(
                "perf.laser.top_m must be > perf.laser.bottom_m {}, got {}",
                self.bottom_m, self.top_m
            ));
        }
        at_least_one("perf.laser.descend_steps", self.descend_steps)?;
        if self.fire_steps < self.descend_steps {
            return Err(format!(
                "perf.laser.fire_steps must be >= perf.laser.descend_steps {}, got {}",
                self.descend_steps, self.fire_steps
            ));
        }
        Ok(())
    }
}

/// The steady scene (`perf_steady`): after the trigger (wave 0, `perf.collapse` with
/// `--perf-undermine`) the `waves` undermine more buildings, then the scene runs `settle_steps`,
/// `idle_steps` and `walk_steps` fixed steps; the walk goes from `walk.from` to `walk.to` (world
/// x, z). Harness config, not tuning.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerfSteady {
    pub waves: Vec<PerfWave>,
    pub settle_steps: u32,
    pub idle_steps: u32,
    pub walk_steps: u32,
    pub walk: PerfWalk,
}

/// A wave of the steady scene: `after_steps` fixed steps after the trigger, the level-0 columns
/// of `buildings` (city indices) are undermined.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerfWave {
    pub after_steps: u32,
    pub buildings: Vec<u32>,
}

/// The hero's walk of the steady scene, world (x, z) in m.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerfWalk {
    pub from: (f32, f32),
    pub to: (f32, f32),
    pub sprint: bool,
}

impl PerfSteady {
    fn checked_total(&self) -> Option<u32> {
        let last = self.waves.last().map_or(0, |w| w.after_steps);
        last.checked_add(self.settle_steps)?
            .checked_add(self.idle_steps)?
            .checked_add(self.walk_steps)
    }

    /// Fixed steps from the trigger to the end of the walk (`u32::MAX` if that overflows, which
    /// `validate` rejects).
    pub fn total_steps(&self) -> u32 {
        self.checked_total().unwrap_or(u32::MAX)
    }

    /// The checks of a scene read from the file as `name` (`perf.steady`, `perf.many`); every
    /// message names it.
    fn validate_as(&self, name: &str) -> Result<(), String> {
        if self.waves.is_empty() {
            return Err(format!("{name}.waves must not be empty"));
        }
        let mut last = 0;
        for (i, w) in self.waves.iter().enumerate() {
            if w.buildings.is_empty() {
                return Err(format!("{name}.waves[{i}].buildings must not be empty"));
            }
            if w.after_steps <= last {
                return Err(format!(
                    "{name}.waves[{i}].after_steps must be > {last} (ascending, after the trigger), got {}",
                    w.after_steps
                ));
            }
            last = w.after_steps;
        }
        at_least_one(&format!("{name}.settle_steps"), self.settle_steps)?;
        at_least_one(&format!("{name}.idle_steps"), self.idle_steps)?;
        at_least_one(&format!("{name}.walk_steps"), self.walk_steps)?;
        let w = &self.walk;
        for (field, v) in [
            ("from.0", w.from.0),
            ("from.1", w.from.1),
            ("to.0", w.to.0),
            ("to.1", w.to.1),
        ] {
            finite(&format!("{name}.walk.{field}"), v)?;
        }
        if w.from == w.to {
            return Err(format!("{name}.walk.from must differ from {name}.walk.to"));
        }
        if self.checked_total().is_none() {
            return Err(format!(
                "{name}: the last wave's after_steps + settle_steps + idle_steps + walk_steps overflows u32"
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerfCollapse {
    /// City building index.
    pub building: u32,
    /// Fixed ticks after the frame sampling starts (with the compounds done).
    pub after_steps: u32,
    /// Margin of the hit radius over the building's footprint radius, m (finite).
    pub radius_margin: f32,
    /// Level whose column mid height the hit is centred on (checked against the building's floors
    /// at hit time).
    pub level: u32,
}

fn at_least_one(field: &str, value: u32) -> Result<(), String> {
    if value >= 1 {
        Ok(())
    } else {
        Err(format!("{field} must be >= 1, got {value}"))
    }
}

impl DestructionConfig {
    pub fn validate(&self) -> Result<(), String> {
        at_least_one("compound_blocks_per_step", self.compound_blocks_per_step)?;
        at_least_one("max_destruction_bodies", self.max_destruction_bodies)?;
        at_least_one("max_islands_in_flight", self.max_islands_in_flight)?;
        positive("sentinel_depth", self.sentinel_depth)?;
        let h = &self.hit;
        positive("hit.radius", h.radius)?;
        finite("hit.reach", h.reach)?;
        finite("hit.height", h.height)?;
        positive("hit.push_acceleration", h.push_acceleration)?;
        if h.push_acceleration > MAX_ACCELERATION {
            return Err(format!(
                "hit.push_acceleration must be <= {MAX_ACCELERATION}, got {}",
                h.push_acceleration
            ));
        }
        let w = &self.welds;
        if w.confirm_steps < 1 {
            return Err(format!(
                "welds.confirm_steps must be >= 1, got {}",
                w.confirm_steps
            ));
        }
        at_least_one("welds.arm_after_steps", w.arm_after_steps)?;
        if h.push_steps < u32::from(w.confirm_steps) {
            return Err(format!(
                "hit.push_steps must be >= welds.confirm_steps {}, got {}",
                w.confirm_steps, h.push_steps
            ));
        }
        positive("lifetime.rest_seconds", self.lifetime.rest_seconds)?;
        positive("lifetime.kill_depth", self.lifetime.kill_depth)?;
        positive("lifetime.still_m", self.lifetime.still_m)?;
        positive("lifetime.still_seconds", self.lifetime.still_seconds)?;
        positive("lifetime.still_creep_m", self.lifetime.still_creep_m)?;
        if self.lifetime.still_creep_m > self.lifetime.still_m {
            return Err(format!(
                "lifetime.still_creep_m must be <= lifetime.still_m {}, got {}",
                self.lifetime.still_m, self.lifetime.still_creep_m
            ));
        }
        self.pile_sleep.validate()?;
        self.impact.validate()?;
        if let Some(collapse) = &self.perf.collapse {
            finite("perf.collapse.radius_margin", collapse.radius_margin)?;
        }
        if let Some(laser) = &self.perf.laser {
            laser.validate()?;
        }
        if let Some(steady) = &self.perf.steady {
            steady.validate_as("perf.steady")?;
        }
        if let Some(many) = &self.perf.many {
            many.validate_as("perf.many")?;
        }
        self.cues.validate()
    }

    /// Bodies the world must hold besides the city's compound roots and rubble roots (at most one
    /// of each per building, counted with the roots): the proving ground's `box_bodies` (debug and
    /// thrown boxes, `ProvingGroundConfig::box_bodies`), fixed bodies and building, two per live
    /// zone block (a zone body and, during a wake, its detached child) and the islands in flight.
    pub fn bodies_without_roots(&self, box_bodies: u32) -> u64 {
        u64::from(box_bodies)
            + u64::from(FIXED_BODIES)
            + u64::from(MAX_BUILDING_BLOCKS)
            + 2 * u64::from(self.max_destruction_bodies)
            + u64::from(self.max_islands_in_flight)
    }

    /// Rules against other files: the sentinel lies inside the ground slab (`proving_ground.ron`),
    /// the kill plane lies under it, and the bodies besides the roots fit `max_bodies`
    /// (`physics.ron`). The root count depends on the seed and is checked when the compounds spawn.
    pub fn validate_against(
        &self,
        ground_thickness: f32,
        max_bodies: u32,
        box_bodies: u32,
    ) -> Result<(), String> {
        let (lo, hi) = (
            SENTINEL_HALF_EXTENT,
            ground_thickness - SENTINEL_HALF_EXTENT,
        );
        if !(self.sentinel_depth > lo && self.sentinel_depth < hi) {
            return Err(format!(
                "sentinel_depth must be in ({lo}, {hi}) (ground_thickness {ground_thickness} in \
                 proving_ground.ron), got {}",
                self.sentinel_depth
            ));
        }
        if self.lifetime.kill_depth <= ground_thickness {
            return Err(format!(
                "lifetime.kill_depth must be > ground_thickness {ground_thickness} \
                 (proving_ground.ron), got {}",
                self.lifetime.kill_depth
            ));
        }
        let bodies = self.bodies_without_roots(box_bodies);
        if bodies > u64::from(max_bodies) {
            return Err(format!(
                "box bodies {box_bodies} (max_boxes + throw.max_live) + {FIXED_BODIES} fixed bodies + {MAX_BUILDING_BLOCKS} building \
                 blocks + 2 x max_destruction_bodies {} + max_islands_in_flight {} = {bodies} must fit \
                 max_bodies {max_bodies} (physics.ron)",
                self.max_destruction_bodies, self.max_islands_in_flight
            ));
        }
        Ok(())
    }
}

/// The rubble of a building is one static compound rooted at the world origin, so its children
/// must stay within oxijolt's `MAX_SHAPE_EXTENT` of it: the city ground square (`world/city.ron`)
/// must be smaller. The exact guard is the merge-time span check (`lifetime`).
pub fn validate_ground_extent(ground_size: f32) -> Result<(), String> {
    if ground_size < MAX_SHAPE_EXTENT {
        Ok(())
    } else {
        Err(format!(
            "the city ground square ({ground_size} m, world/city.ron) must be smaller than \
             MAX_SHAPE_EXTENT {MAX_SHAPE_EXTENT} m: the rubble compounds of destruction.ron's \
             lifetime rule are rooted at the world origin"
        ))
    }
}

/// Loads and validates `game/destruction.ron`, then checks it against the files loaded before it.
pub fn load(
    game: &Path,
    proving_ground: &ProvingGroundConfig,
    physics: &PhysicsConfig,
) -> Result<DestructionConfig, ConfigError> {
    let path = game.join("destruction.ron");
    let config: DestructionConfig = load_ron(&path)?;
    config
        .validate()
        .and_then(|()| {
            config.validate_against(
                proving_ground.ground_thickness,
                physics.max_bodies,
                proving_ground.box_bodies(),
            )
        })
        .map_err(|error| ConfigError::Invalid { path, error })?;
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::{expect_err, rejects_unknown, shipped};

    fn base() -> DestructionConfig {
        shipped("game/destruction.ron")
    }

    #[test]
    fn shipped_file_validates() {
        let c = base();
        c.validate().unwrap();
        let pg: ProvingGroundConfig = shipped("game/proving_ground.ron");
        let physics: PhysicsConfig = shipped("game/physics.ron");
        c.validate_against(pg.ground_thickness, physics.max_bodies, pg.box_bodies())
            .unwrap();
    }

    #[test]
    fn validator_rules() {
        type Edit = Box<dyn Fn(&mut DestructionConfig)>;
        let cases: Vec<(&str, Edit)> = vec![
            (
                "compound_blocks_per_step",
                Box::new(|c| c.compound_blocks_per_step = 0),
            ),
            (
                "max_destruction_bodies",
                Box::new(|c| c.max_destruction_bodies = 0),
            ),
            (
                "max_islands_in_flight",
                Box::new(|c| c.max_islands_in_flight = 0),
            ),
            ("sentinel_depth", Box::new(|c| c.sentinel_depth = 0.0)),
            ("hit.radius", Box::new(|c| c.hit.radius = f32::NAN)),
            ("hit.reach", Box::new(|c| c.hit.reach = f32::INFINITY)),
            ("hit.height", Box::new(|c| c.hit.height = f32::NAN)),
            (
                "hit.push_acceleration",
                Box::new(|c| c.hit.push_acceleration = 0.0),
            ),
            (
                "hit.push_acceleration",
                Box::new(|c| c.hit.push_acceleration = MAX_ACCELERATION * 2.0),
            ),
            (
                "welds.confirm_steps",
                Box::new(|c| c.welds.confirm_steps = 0),
            ),
            (
                "welds.arm_after_steps",
                Box::new(|c| c.welds.arm_after_steps = 0),
            ),
            (
                "hit.push_steps",
                Box::new(|c| c.hit.push_steps = u32::from(c.welds.confirm_steps) - 1),
            ),
            (
                "lifetime.rest_seconds",
                Box::new(|c| c.lifetime.rest_seconds = 0.0),
            ),
            (
                "lifetime.rest_seconds",
                Box::new(|c| c.lifetime.rest_seconds = f32::NAN),
            ),
            (
                "lifetime.kill_depth",
                Box::new(|c| c.lifetime.kill_depth = -1.0),
            ),
            ("lifetime.still_m", Box::new(|c| c.lifetime.still_m = 0.0)),
            (
                "lifetime.still_m",
                Box::new(|c| c.lifetime.still_m = f32::INFINITY),
            ),
            (
                "lifetime.still_seconds",
                Box::new(|c| c.lifetime.still_seconds = -1.0),
            ),
            (
                "lifetime.still_seconds",
                Box::new(|c| c.lifetime.still_seconds = f32::NAN),
            ),
            (
                "pile_sleep.still_m",
                Box::new(|c| c.pile_sleep.still_m = 0.0),
            ),
            (
                "pile_sleep.still_m",
                Box::new(|c| c.pile_sleep.still_m = -0.01),
            ),
            (
                "pile_sleep.still_m",
                Box::new(|c| c.pile_sleep.still_m = f32::NAN),
            ),
            (
                "pile_sleep.still_m",
                Box::new(|c| c.pile_sleep.still_m = 0.6),
            ),
            (
                "pile_sleep.still_seconds",
                Box::new(|c| c.pile_sleep.still_seconds = 0.0),
            ),
            (
                "pile_sleep.still_seconds",
                Box::new(|c| c.pile_sleep.still_seconds = -1.0),
            ),
            (
                "pile_sleep.still_seconds",
                Box::new(|c| c.pile_sleep.still_seconds = f32::NAN),
            ),
            (
                "lifetime.still_creep_m",
                Box::new(|c| c.lifetime.still_creep_m = 0.0),
            ),
            (
                "lifetime.still_creep_m",
                Box::new(|c| c.lifetime.still_creep_m = c.lifetime.still_m * 2.0),
            ),
            (
                "impact.min_impulse",
                Box::new(|c| c.impact.min_impulse = 0.0),
            ),
            (
                "impact.min_impulse",
                Box::new(|c| c.impact.min_impulse = f32::INFINITY),
            ),
            ("impact.min_speed", Box::new(|c| c.impact.min_speed = -1.0)),
            (
                "impact.min_speed",
                Box::new(|c| c.impact.min_speed = f32::NAN),
            ),
            (
                "impact.min_radius",
                Box::new(|c| c.impact.min_radius = f32::NAN),
            ),
            (
                "impact.max_radius",
                Box::new(|c| c.impact.max_radius = f32::INFINITY),
            ),
            ("min_radius", Box::new(|c| c.impact.min_radius = -0.5)),
            (
                "min_radius",
                Box::new(|c| c.impact.min_radius = c.impact.max_radius + 1.0),
            ),
            (
                "impact.radius_exponent",
                Box::new(|c| c.impact.radius_exponent = 1.5),
            ),
            (
                "impact.radius_exponent",
                Box::new(|c| c.impact.radius_exponent = f32::NAN),
            ),
            (
                "impact.push_acceleration",
                Box::new(|c| c.impact.push_acceleration = -1.0),
            ),
            (
                "impact.push_acceleration",
                Box::new(|c| c.impact.push_acceleration = MAX_ACCELERATION * 2.0),
            ),
            (
                "impact.max_per_step",
                Box::new(|c| c.impact.max_per_step = 0),
            ),
            (
                "impact.max_per_building_per_step",
                Box::new(|c| c.impact.max_per_building_per_step = 0),
            ),
            (
                "impact.max_queued_per_building",
                Box::new(|c| c.impact.max_queued_per_building = 0),
            ),
            (
                "perf.collapse.radius_margin",
                Box::new(|c| c.perf.collapse.as_mut().unwrap().radius_margin = f32::NAN),
            ),
            (
                "perf.laser.standoff_m",
                Box::new(|c| c.perf.laser.as_mut().unwrap().standoff_m = 0.0),
            ),
            (
                "perf.laser.top_m",
                Box::new(|c| c.perf.laser.as_mut().unwrap().top_m = f32::INFINITY),
            ),
            (
                "perf.laser.bottom_m",
                Box::new(|c| c.perf.laser.as_mut().unwrap().bottom_m = -1.0),
            ),
            (
                "perf.laser.sweep_seconds",
                Box::new(|c| c.perf.laser.as_mut().unwrap().sweep_seconds = f32::NAN),
            ),
            (
                "perf.laser.top_m",
                Box::new(|c| {
                    let l = c.perf.laser.as_mut().unwrap();
                    l.top_m = l.bottom_m;
                }),
            ),
            (
                "perf.laser.descend_steps",
                Box::new(|c| c.perf.laser.as_mut().unwrap().descend_steps = 0),
            ),
            (
                "perf.laser.fire_steps",
                Box::new(|c| {
                    let l = c.perf.laser.as_mut().unwrap();
                    l.fire_steps = l.descend_steps - 1;
                }),
            ),
            (
                "perf.steady.waves",
                Box::new(|c| c.perf.steady.as_mut().unwrap().waves.clear()),
            ),
            (
                "perf.steady.waves[0].buildings",
                Box::new(|c| c.perf.steady.as_mut().unwrap().waves[0].buildings.clear()),
            ),
            (
                "perf.steady.waves[0].after_steps",
                Box::new(|c| c.perf.steady.as_mut().unwrap().waves[0].after_steps = 0),
            ),
            (
                "perf.steady.waves[1].after_steps",
                Box::new(|c| {
                    let s = c.perf.steady.as_mut().unwrap();
                    let again = s.waves[0].clone();
                    s.waves.push(again);
                }),
            ),
            (
                "perf.steady.settle_steps",
                Box::new(|c| c.perf.steady.as_mut().unwrap().settle_steps = 0),
            ),
            (
                "perf.steady.idle_steps",
                Box::new(|c| c.perf.steady.as_mut().unwrap().idle_steps = 0),
            ),
            (
                "perf.steady.walk_steps",
                Box::new(|c| c.perf.steady.as_mut().unwrap().walk_steps = 0),
            ),
            (
                "perf.steady.walk.from",
                Box::new(|c| {
                    let w = &mut c.perf.steady.as_mut().unwrap().walk;
                    w.from = w.to;
                }),
            ),
            (
                "perf.steady.walk.to.1",
                Box::new(|c| c.perf.steady.as_mut().unwrap().walk.to.1 = f32::NAN),
            ),
            (
                "overflows",
                Box::new(|c| c.perf.steady.as_mut().unwrap().walk_steps = u32::MAX),
            ),
            ("cues.cell_m", Box::new(|c| c.cues.cell_m = 0.0)),
            ("cues.cell_m", Box::new(|c| c.cues.cell_m = f32::INFINITY)),
            ("cues.breaks.min", Box::new(|c| c.cues.breaks.min = -1.0)),
            (
                "cues.fragments.min",
                Box::new(|c| c.cues.fragments.min = f32::NAN),
            ),
            (
                "cues.separations.max_per_tick",
                Box::new(|c| c.cues.separations.max_per_tick = 0),
            ),
            (
                "cues.splits.max_per_tick",
                Box::new(|c| c.cues.splits.max_per_tick = 0),
            ),
            (
                "cues.landings.min",
                Box::new(|c| c.cues.landings.min = f32::INFINITY),
            ),
            (
                "cues.impacts.max_per_tick",
                Box::new(|c| c.cues.impacts.max_per_tick = 0),
            ),
        ];
        for (field, edit) in cases {
            let mut c = base();
            edit(&mut c);
            expect_err(c.validate(), field);
        }
    }

    #[test]
    fn sentinel_lies_inside_the_ground_and_bodies_fit() {
        let c = base();
        let need = c.bodies_without_roots(100);
        let max = u32::try_from(need).unwrap();
        c.validate_against(2.0, max, 100).unwrap();
        expect_err(c.validate_against(2.0, max - 1, 100), "max_bodies");
        let mut deep = c.clone();
        for depth in [SENTINEL_HALF_EXTENT, 2.0 - SENTINEL_HALF_EXTENT, 5.0] {
            deep.sentinel_depth = depth;
            expect_err(deep.validate_against(2.0, max, 100), "sentinel_depth");
        }
        let mut shallow = c.clone();
        for depth in [2.0, 1.0] {
            shallow.lifetime.kill_depth = depth;
            expect_err(
                shallow.validate_against(2.0, max, 100),
                "lifetime.kill_depth",
            );
        }
    }

    #[test]
    fn ground_square_must_fit_the_rubble_extent() {
        validate_ground_extent(1400.0).unwrap();
        expect_err(validate_ground_extent(MAX_SHAPE_EXTENT), "world/city.ron");
    }

    #[test]
    fn unknown_keys_are_rejected() {
        let rel = "game/destruction.ron";
        rejects_unknown::<DestructionConfig>(rel, "\n(");
        rejects_unknown::<DestructionConfig>(rel, "hit: (");
        rejects_unknown::<DestructionConfig>(rel, "welds: (");
        rejects_unknown::<DestructionConfig>(rel, "lifetime: (");
        rejects_unknown::<DestructionConfig>(rel, "impact: (");
        rejects_unknown::<DestructionConfig>(rel, "perf: (");
        rejects_unknown::<DestructionConfig>(rel, "laser: Some((");
        rejects_unknown::<DestructionConfig>(rel, "steady: Some((");
        rejects_unknown::<DestructionConfig>(rel, "waves: [(");
        rejects_unknown::<DestructionConfig>(rel, "walk: (");
        rejects_unknown::<DestructionConfig>(rel, "cues: (");
        rejects_unknown::<DestructionConfig>(rel, "breaks: (");
        rejects_unknown::<DestructionConfig>(rel, "pile_sleep: (");
    }

    /// The shipped file's text after `cut`, parsed.
    fn parse_without(cut: impl Fn(&str) -> String) -> Result<DestructionConfig, String> {
        let rel = "game/destruction.ron";
        let text = crate::config::tests::shipped_text(rel);
        crate::config::parse_ron::<DestructionConfig>(&cut(&text), Path::new(rel))
            .map_err(|e| e.to_string())
    }

    #[test]
    fn pile_sleep_key_is_required() {
        let missing = parse_without(|text| {
            let lines: Vec<&str> = text.lines().collect();
            let at = lines
                .iter()
                .position(|l| l.trim_start().starts_with("pile_sleep:"))
                .expect("GATE BROKEN: no pile_sleep line in destruction.ron");
            let mut kept = lines.clone();
            kept.remove(at);
            kept.join(
                "
",
            )
        });
        let e = missing.expect_err("a destruction.ron without pile_sleep must be rejected");
        assert!(e.contains("pile_sleep"), "{e}");
        let inner = parse_without(|text| {
            let line = text
                .lines()
                .find(|l| l.trim_start().starts_with("pile_sleep:"))
                .expect("GATE BROKEN: no pile_sleep line in destruction.ron");
            let start = line
                .find("still_seconds:")
                .expect("GATE BROKEN: pile_sleep has no still_seconds");
            let end = start
                + line[start..]
                    .find(')')
                    .expect("GATE BROKEN: pile_sleep is not one line");
            let cut = format!(
                "{}{}",
                line[..start].trim_end_matches([' ', ',']),
                &line[end..]
            );
            text.replacen(line, &cut, 1)
        });
        let e = inner.expect_err("a pile_sleep without still_seconds must be rejected");
        assert!(e.contains("still_seconds"), "{e}");
    }
}
