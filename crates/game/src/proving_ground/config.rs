//! Strict loader of `assets/game/proving_ground.ron`.

use crate::config::{finite, positive};
use bevy::prelude::{Resource, Vec2, Vec3};
use oxijolt_bevy::oxijolt::limits::{
    MAX_FRICTION, MAX_LINEAR_VELOCITY, MAX_MASS, MAX_SHAPE_EXTENT, MIN_MASS,
};
use oxijolt_bevy::{Collider, Friction, Mass, Restitution};
use serde::Deserialize;
use structure::{Material, StructureConfig};

mod stand_in;

pub use stand_in::StandInConfig;

/// Largest accepted `boxes.tilt_deg`, degrees. A sanity limit of the debug tool, not a proved bound:
/// at 45° a box tilted about X or Z lands balanced on its edge and sleeps there.
///
/// What the settle gates prove, together with `MAX_DROP_HEIGHT`: the shipped config and a fixed
/// corpus of scenes (tilt at every eighth of this limit, height at every quarter of
/// `MAX_DROP_HEIGHT`, corner included), as isolated boxes on all three tilt axes of `box_layout` and
/// as the shipped 64-box batch, hold the settle laws: resting depth, at rest, on a face, no sinking
/// in motion, within the harness reach bound of the footprint, and an untilted isolated box within
/// one edge length of its spawn. Nothing between the corpus points is proved. Tumbling outcomes are
/// chaotic and not monotone: in the band 25-31° x 10.3-12 m a box tilted about the diagonal is
/// known to rest past the reach bound alone and to sleep on an edge in the batch.
pub const MAX_TILT_DEG: f32 = 40.0;

/// Largest accepted `boxes.height`, meters. A sanity limit of the debug tool, not a proved bound;
/// see `MAX_TILT_DEG` for what the corpus proves and the known unproven band.
pub const MAX_DROP_HEIGHT: f32 = 12.0;

#[derive(Resource, Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProvingGroundConfig {
    /// m; the ground collider's top face is the city ground plane `y = 0`.
    pub ground_thickness: f32,
    /// Friction coefficient of the ground collider, `0..=MAX_FRICTION` (oxijolt's limit).
    pub ground_friction: f32,
    pub boxes: BoxBatchConfig,
    /// Most live `ProvingBox`es, `>= boxes.count`; a spawn request that would exceed it is refused.
    pub max_boxes: u32,
    pub stand_in: StandInConfig,
    /// The one breakable building of the proving ground.
    pub building: BuildingConfig,
    /// Balls thrown from the camera (F).
    pub throw: ThrowConfig,
    /// The eye laser (LMB held).
    pub laser: LaserConfig,
}

/// The eye laser: a beam from the stand-in's eyes to the point under the screen centre that
/// burns into the first building block on its way.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LaserConfig {
    /// Impulse into the hit block each tick, N·s, `> 0`.
    pub impulse: f32,
    /// Longest beam, m, `> 0`.
    pub range: f32,
    /// Height of the eyes above the capsule centre, m.
    pub eye_height: f32,
    /// Radius of the drawn beam, m, `> 0`.
    pub beam_radius: f32,
    /// Emissive strength of the beam (HDR, bloom), `> 0`.
    pub glow: f32,
}

impl LaserConfig {
    pub fn validate(&self) -> Result<(), String> {
        positive("laser.impulse", self.impulse)?;
        positive("laser.range", self.range)?;
        finite("laser.eye_height", self.eye_height)?;
        positive("laser.beam_radius", self.beam_radius)?;
        positive("laser.glow", self.glow)
    }
}

/// One thrown ball: a dynamic sphere launched from the camera along the view.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThrowConfig {
    /// Radius, m.
    pub radius: f32,
    /// Launch speed, m/s, `(0, MAX_LINEAR_VELOCITY]` (oxijolt's limit).
    pub speed: f32,
    /// kg, `MIN_MASS..=MAX_MASS` (oxijolt's limits); independent of `radius`.
    pub mass: f32,
    /// Structure material: its friction (`world/structure.ron`) and its look.
    pub material: Material,
    /// Restitution (bounciness), `0..=1`.
    pub restitution: f32,
    /// Distance of the spawn point along the view past the follow camera's pivot (the camera
    /// itself in the other modes), m, `>= 0`.
    pub spawn_ahead: f32,
    /// Lowest height of the ball bottom above the ground plane at spawn, m, `>= 0`; a spawn point
    /// lower than that is lifted.
    pub ground_clearance: f32,
    /// Shortest time between two throws, seconds of real time, `>= 0`.
    pub cooldown_seconds: f32,
    /// Most live thrown balls, `>= 1`; a throw at the cap removes the oldest one.
    pub max_live: u32,
    /// Share of what the bonds a ball breaks could carry that is taken from its momentum, `>= 0`
    /// (model D punch-through, `destruction::stress::PunchThrough`): 1 is the physical rule, 0
    /// keeps the full speed through every break.
    pub absorption: f32,
}

impl ThrowConfig {
    /// The collider of one thrown ball.
    pub fn collider(&self) -> Result<Collider, String> {
        Collider::sphere(self.radius).map_err(|e| format!("throw.radius: collider rejected: {e}"))
    }

    pub fn validate(&self) -> Result<(), String> {
        positive("throw.radius", self.radius)?;
        if self.radius >= MAX_SHAPE_EXTENT {
            return Err(format!(
                "throw.radius must be < MAX_SHAPE_EXTENT {MAX_SHAPE_EXTENT}, got {}",
                self.radius
            ));
        }
        positive("throw.speed", self.speed)?;
        if self.speed > MAX_LINEAR_VELOCITY {
            return Err(format!(
                "throw.speed must be <= MAX_LINEAR_VELOCITY {MAX_LINEAR_VELOCITY}, got {}",
                self.speed
            ));
        }
        in_range("throw.mass", self.mass, MIN_MASS, MAX_MASS)?;
        in_range("throw.restitution", self.restitution, 0.0, 1.0)?;
        in_range("throw.spawn_ahead", self.spawn_ahead, 0.0, f32::MAX)?;
        in_range(
            "throw.ground_clearance",
            self.ground_clearance,
            0.0,
            f32::MAX,
        )?;
        in_range(
            "throw.cooldown_seconds",
            self.cooldown_seconds,
            0.0,
            f32::MAX,
        )?;
        if self.max_live < 1 {
            return Err("throw.max_live must be >= 1, got 0".to_string());
        }
        in_range("throw.absorption", self.absorption, 0.0, f32::MAX)?;
        self.collider().map(|_| ())
    }
}

/// Most floors of the proving-ground building. A law, not tuning: the destruction spike
/// (`docs/research/destruction-spike.md`, Conclusion 1) measured that a building of welded bodies
/// (variant A) holds its shape up to about 10 floors on the default solver.
pub const MAX_BUILDING_FLOORS: u32 = 10;

/// Most bays per axis of a generated tower: the spike's 4x4-column grid.
pub const MAX_BUILDING_BAYS: u32 = 3;

/// Blocks per floor of a `MAX_BUILDING_BAYS`-square tower with the facade of `structure::layout`:
/// `(B+1)^2` columns, `B^2` slabs and `8B` facade blocks (a sill panel and a window per perimeter
/// bay).
pub const BLOCKS_PER_FLOOR: u32 = (MAX_BUILDING_BAYS + 1) * (MAX_BUILDING_BAYS + 1)
    + MAX_BUILDING_BAYS * MAX_BUILDING_BAYS
    + 8 * MAX_BUILDING_BAYS;

/// Most blocks (bodies) of the proving-ground building; counted against `max_bodies`.
pub const MAX_BUILDING_BLOCKS: u32 = MAX_BUILDING_FLOORS * BLOCKS_PER_FLOOR;

/// The proving-ground building: every block a dynamic body, every bond a breakable weld.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuildingConfig {
    pub source: BuildingSource,
    /// `(x, z)` of the footprint center relative to the spawn focus, m.
    pub offset: (f32, f32),
    /// Consecutive over-limit steps before a weld breaks, `>= 1`.
    pub confirm_steps: u16,
    /// Steps after creation at which the welds are armed if the building has not fallen asleep
    /// before, `>= 1`.
    pub arm_after_steps: u32,
    /// Per-weld solver overrides; `None` keeps the world's solver settings.
    pub solver: Option<WeldSolver>,
    /// The support removed by the collapse action.
    pub trigger: CollapseTrigger,
}

/// Where the building comes from.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum BuildingSource {
    /// A generated rectangular tower: `bays` per local (x, z) axis, `axis_deg` the rotation of its
    /// local X from world X toward world Z, degrees.
    Tower {
        floors: u32,
        bays: (u32, u32),
        floor_height: f32,
        axis_deg: f32,
    },
    /// Building `index` of the generated city, moved to the spawn point.
    City { index: usize },
}

/// Solver overrides of every weld (`JointSolverOverrides`).
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WeldSolver {
    pub priority: u32,
    pub velocity_steps: u8,
    pub position_steps: u8,
}

/// Which ground-floor columns the collapse action removes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum CollapseTrigger {
    /// The level-0 column at the smallest local (x, z).
    CornerColumn,
    /// The level-0 columns on the `n` column lines of smallest local x (all lines past the count).
    GroundLines(u32),
}

/// One debug batch of dynamic cubes on a square grid.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoxBatchConfig {
    /// Boxes per batch when the request does not name a count.
    pub count: u32,
    /// Edge length, m.
    pub size: f32,
    /// Height of the bottom faces above the ground before the tilt, m. A tilted box reaches below it
    /// by up to `size/2 * (cos t + sqrt(2) sin t - 1)` for the diagonal axis (0.34 m for a 1 m box at
    /// 40°), so at small heights it starts partly inside the ground and the solver pushes it out.
    pub height: f32,
    /// Distance between neighbouring box centers, m.
    pub spacing: f32,
    /// Tilt of each box around a horizontal axis, degrees.
    pub tilt_deg: f32,
    /// Mass of one box, kg, `MIN_MASS..=MAX_MASS` (oxijolt's limits); independent of `size`.
    pub mass: f32,
    /// Friction coefficient of a box, `0..=MAX_FRICTION` (oxijolt's limit).
    pub friction: f32,
    /// Restitution (bounciness) of a box, `0..=1`.
    pub restitution: f32,
}

impl BoxBatchConfig {
    /// The collider of one box.
    pub fn collider(&self) -> Result<Collider, String> {
        Collider::cuboid(Vec3::splat(self.size / 2.0))
            .map_err(|e| format!("boxes.size: collider rejected: {e}"))
    }

    /// The plugin's body property components of one box.
    pub fn properties(&self) -> (Mass, Friction, Restitution) {
        (
            Mass(self.mass),
            Friction(self.friction),
            Restitution(self.restitution),
        )
    }
}

/// Bodies of the proving ground besides its boxes and its building: the ground collider and the
/// hero character's inner body. The building is counted through `MAX_BUILDING_BLOCKS`; a new body
/// kind (ragdolls) must be counted here or the `max_bodies` check under-counts without failing.
pub const FIXED_BODIES: u32 = 2;

impl ProvingGroundConfig {
    /// Most live box bodies: debug boxes and thrown boxes.
    pub fn box_bodies(&self) -> u32 {
        self.max_boxes.saturating_add(self.throw.max_live)
    }

    /// `max_boxes` debug boxes, `throw.max_live` thrown boxes, the fixed bodies and the largest
    /// building fit the physics world's `max_bodies`, and the perf run's batch of `perf_boxes` is
    /// not refused by the cap. Both come from other files (`physics.ron`, `session.ron`), so
    /// `GameSetup::load` checks them after the loads.
    pub fn validate_against(&self, max_bodies: u32, perf_boxes: u32) -> Result<(), String> {
        let bodies =
            u64::from(self.box_bodies()) + u64::from(FIXED_BODIES) + u64::from(MAX_BUILDING_BLOCKS);
        if bodies > u64::from(max_bodies) {
            return Err(format!(
                "max_boxes {} + throw.max_live {} + {FIXED_BODIES} fixed bodies + \
                 {MAX_BUILDING_BLOCKS} building blocks must fit max_bodies {max_bodies} (physics.ron)",
                self.max_boxes, self.throw.max_live
            ));
        }
        if perf_boxes > self.max_boxes {
            return Err(format!(
                "max_boxes {} must be >= perf.physics_boxes {perf_boxes} (session.ron)",
                self.max_boxes
            ));
        }
        Ok(())
    }
}

fn in_range(field: &str, value: f32, lo: f32, hi: f32) -> Result<(), String> {
    if (lo..=hi).contains(&finite(field, value)?) {
        Ok(())
    } else {
        Err(format!("{field} must be in [{lo}, {hi}], got {value}"))
    }
}

impl ProvingGroundConfig {
    pub fn validate(&self) -> Result<(), String> {
        positive("ground_thickness", self.ground_thickness)?;
        in_range("ground_friction", self.ground_friction, 0.0, MAX_FRICTION)?;
        let b = &self.boxes;
        if b.count < 1 {
            return Err(format!("boxes.count must be >= 1, got {}", b.count));
        }
        positive("boxes.size", b.size)?;
        if !(0.0..=MAX_DROP_HEIGHT).contains(&finite("boxes.height", b.height)?) {
            return Err(format!(
                "boxes.height must be in [0, {MAX_DROP_HEIGHT}], got {}",
                b.height
            ));
        }
        // A tilted cube spans at most its diagonal; closer centers could start interpenetrating.
        let min_spacing = b.size * 3.0f32.sqrt();
        if finite("boxes.spacing", b.spacing)? < min_spacing {
            return Err(format!(
                "boxes.spacing must be >= size * sqrt(3) = {min_spacing}, got {}",
                b.spacing
            ));
        }
        if !(0.0..=MAX_TILT_DEG).contains(&finite("boxes.tilt_deg", b.tilt_deg)?) {
            return Err(format!(
                "boxes.tilt_deg must be in [0, {MAX_TILT_DEG}], got {}",
                b.tilt_deg
            ));
        }
        b.collider()?;
        in_range("boxes.mass", b.mass, MIN_MASS, MAX_MASS)?;
        in_range("boxes.friction", b.friction, 0.0, MAX_FRICTION)?;
        in_range("boxes.restitution", b.restitution, 0.0, 1.0)?;
        if self.max_boxes < b.count {
            return Err(format!(
                "max_boxes must be >= boxes.count = {}, got {}",
                b.count, self.max_boxes
            ));
        }
        self.stand_in.validate()?;
        self.throw.validate()?;
        self.laser.validate()?;
        self.building.validate()
    }

    /// The building against the structure config (`world/structure.ron`, loaded after this file):
    /// material frictions within oxijolt's limit, and a `Tower` source generates within the block
    /// cap with block masses oxijolt accepts. A `City` source is checked at spawn: its building
    /// depends on the seed.
    pub fn validate_building(&self, structure: &StructureConfig) -> Result<(), String> {
        let m = &structure.materials;
        for (name, data) in [
            ("concrete", &m.concrete),
            ("steel", &m.steel),
            ("glass", &m.glass),
        ] {
            in_range(
                &format!("structure materials.{name}.friction"),
                data.friction,
                0.0,
                MAX_FRICTION,
            )?;
        }
        if let BuildingSource::Tower { .. } = self.building.source {
            let building =
                super::building::source_building(&self.building, None, structure, Vec2::ZERO)?;
            let generated = structure::generate(&building, structure)
                .map_err(|e| format!("building.source: {e}"))?;
            super::building::check_structure(&generated)
                .map_err(|e| format!("building.source: {e}"))?;
        }
        Ok(())
    }
}

impl BuildingConfig {
    pub fn validate(&self) -> Result<(), String> {
        if let BuildingSource::Tower {
            floors,
            bays,
            floor_height,
            axis_deg,
        } = self.source
        {
            if !(1..=MAX_BUILDING_FLOORS).contains(&floors) {
                return Err(format!(
                    "building.source.floors must be in 1..={MAX_BUILDING_FLOORS}, got {floors}"
                ));
            }
            for (axis, n) in [("x", bays.0), ("z", bays.1)] {
                if !(1..=MAX_BUILDING_BAYS).contains(&n) {
                    return Err(format!(
                        "building.source.bays.{axis} must be in 1..={MAX_BUILDING_BAYS}, got {n}"
                    ));
                }
            }
            positive("building.source.floor_height", floor_height)?;
            finite("building.source.axis_deg", axis_deg)?;
        }
        finite("building.offset.x", self.offset.0)?;
        finite("building.offset.z", self.offset.1)?;
        if self.confirm_steps < 1 {
            return Err("building.confirm_steps must be >= 1, got 0".to_string());
        }
        if self.arm_after_steps < 1 {
            return Err("building.arm_after_steps must be >= 1, got 0".to_string());
        }
        if self.trigger == CollapseTrigger::GroundLines(0) {
            return Err("building.trigger GroundLines must name >= 1 line, got 0".to_string());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::{expect_err, rejects_unknown, shipped};

    #[test]
    fn shipped_file_loads_and_validates() {
        let config: ProvingGroundConfig = shipped("game/proving_ground.ron");
        config.validate().unwrap();
    }

    #[test]
    fn proving_ground_validator_rules() {
        let base: ProvingGroundConfig = shipped("game/proving_ground.ron");
        type Edit = Box<dyn Fn(&mut ProvingGroundConfig)>;
        let cases: Vec<(&str, Edit)> = vec![
            ("ground_thickness", Box::new(|c| c.ground_thickness = 0.0)),
            ("ground_friction", Box::new(|c| c.ground_friction = -0.1)),
            (
                "ground_friction",
                Box::new(|c| c.ground_friction = MAX_FRICTION * 2.0),
            ),
            (
                "ground_friction",
                Box::new(|c| c.ground_friction = f32::NAN),
            ),
            ("boxes.mass", Box::new(|c| c.boxes.mass = MIN_MASS / 2.0)),
            ("boxes.mass", Box::new(|c| c.boxes.mass = MAX_MASS * 2.0)),
            ("boxes.mass", Box::new(|c| c.boxes.mass = f32::INFINITY)),
            ("boxes.friction", Box::new(|c| c.boxes.friction = -0.1)),
            (
                "boxes.friction",
                Box::new(|c| c.boxes.friction = MAX_FRICTION * 2.0),
            ),
            (
                "boxes.restitution",
                Box::new(|c| c.boxes.restitution = -0.1),
            ),
            ("boxes.restitution", Box::new(|c| c.boxes.restitution = 1.1)),
            (
                "boxes.restitution",
                Box::new(|c| c.boxes.restitution = f32::NAN),
            ),
            ("boxes.count", Box::new(|c| c.boxes.count = 0)),
            ("max_boxes", Box::new(|c| c.max_boxes = c.boxes.count - 1)),
            ("boxes.size", Box::new(|c| c.boxes.size = 0.0)),
            (
                "boxes.size: collider rejected",
                Box::new(|c| {
                    c.boxes.size = 5000.0;
                    c.boxes.spacing = 1.0e4;
                }),
            ),
            ("boxes.height", Box::new(|c| c.boxes.height = -0.1)),
            ("boxes.height", Box::new(|c| c.boxes.height = f32::NAN)),
            (
                "boxes.height",
                Box::new(|c| c.boxes.height = MAX_DROP_HEIGHT + 0.1),
            ),
            ("boxes.height", Box::new(|c| c.boxes.height = 20.0)),
            (
                "boxes.spacing",
                Box::new(|c| c.boxes.spacing = c.boxes.size),
            ),
            (
                "boxes.tilt_deg",
                Box::new(|c| c.boxes.tilt_deg = MAX_TILT_DEG + 0.1),
            ),
            ("boxes.tilt_deg", Box::new(|c| c.boxes.tilt_deg = 45.0)),
            ("boxes.tilt_deg", Box::new(|c| c.boxes.tilt_deg = f32::NAN)),
            ("boxes.tilt_deg", Box::new(|c| c.boxes.tilt_deg = -1.0)),
            (
                "building.source.floors",
                Box::new(|c| set_tower(c, |f, _, _| *f = 0)),
            ),
            (
                "building.source.floors",
                Box::new(|c| set_tower(c, |f, _, _| *f = MAX_BUILDING_FLOORS + 1)),
            ),
            (
                "building.source.bays.x",
                Box::new(|c| set_tower(c, |_, b, _| b.0 = MAX_BUILDING_BAYS + 1)),
            ),
            (
                "building.source.bays.z",
                Box::new(|c| set_tower(c, |_, b, _| b.1 = 0)),
            ),
            (
                "building.source.floor_height",
                Box::new(|c| set_tower(c, |_, _, h| *h = 0.0)),
            ),
            (
                "building.source.axis_deg",
                Box::new(|c| {
                    if let BuildingSource::Tower { axis_deg, .. } = &mut c.building.source {
                        *axis_deg = f32::NAN;
                    }
                }),
            ),
            (
                "building.offset.x",
                Box::new(|c| c.building.offset.0 = f32::NAN),
            ),
            (
                "building.confirm_steps",
                Box::new(|c| c.building.confirm_steps = 0),
            ),
            (
                "building.arm_after_steps",
                Box::new(|c| c.building.arm_after_steps = 0),
            ),
            (
                "building.trigger",
                Box::new(|c| c.building.trigger = CollapseTrigger::GroundLines(0)),
            ),
            ("throw.radius", Box::new(|c| c.throw.radius = 0.0)),
            ("throw.radius", Box::new(|c| c.throw.radius = f32::NAN)),
            (
                "MAX_SHAPE_EXTENT",
                Box::new(|c| c.throw.radius = MAX_SHAPE_EXTENT),
            ),
            ("throw.speed", Box::new(|c| c.throw.speed = 0.0)),
            (
                "throw.speed",
                Box::new(|c| c.throw.speed = MAX_LINEAR_VELOCITY + 1.0),
            ),
            ("throw.speed", Box::new(|c| c.throw.speed = f32::INFINITY)),
            ("throw.mass", Box::new(|c| c.throw.mass = MIN_MASS / 2.0)),
            ("throw.mass", Box::new(|c| c.throw.mass = MAX_MASS * 2.0)),
            (
                "throw.restitution",
                Box::new(|c| c.throw.restitution = -0.1),
            ),
            ("throw.restitution", Box::new(|c| c.throw.restitution = 1.1)),
            (
                "throw.spawn_ahead",
                Box::new(|c| c.throw.spawn_ahead = -1.0),
            ),
            (
                "throw.spawn_ahead",
                Box::new(|c| c.throw.spawn_ahead = f32::NAN),
            ),
            (
                "throw.ground_clearance",
                Box::new(|c| c.throw.ground_clearance = -0.1),
            ),
            (
                "throw.ground_clearance",
                Box::new(|c| c.throw.ground_clearance = f32::INFINITY),
            ),
            (
                "throw.cooldown_seconds",
                Box::new(|c| c.throw.cooldown_seconds = -0.1),
            ),
            (
                "throw.cooldown_seconds",
                Box::new(|c| c.throw.cooldown_seconds = f32::INFINITY),
            ),
            ("throw.max_live", Box::new(|c| c.throw.max_live = 0)),
            ("throw.absorption", Box::new(|c| c.throw.absorption = -0.1)),
            (
                "throw.absorption",
                Box::new(|c| c.throw.absorption = f32::NAN),
            ),
        ];
        for (field, edit) in cases {
            let mut c = base.clone();
            edit(&mut c);
            expect_err(c.validate(), field);
        }
    }

    /// Edits the shipped `Tower` source; a gate on a non-tower shipped source is broken.
    fn set_tower(c: &mut ProvingGroundConfig, edit: impl Fn(&mut u32, &mut (u32, u32), &mut f32)) {
        match &mut c.building.source {
            BuildingSource::Tower {
                floors,
                bays,
                floor_height,
                ..
            } => edit(floors, bays, floor_height),
            other => panic!("GATE BROKEN: shipped building source is not a Tower: {other:?}"),
        }
    }

    fn shipped_structure() -> StructureConfig {
        let text = crate::config::tests::shipped_text("world/structure.ron");
        StructureConfig::from_ron_str(&text).unwrap()
    }

    #[test]
    fn building_bounds_are_accepted_and_generate() {
        let mut c: ProvingGroundConfig = shipped("game/proving_ground.ron");
        let structure = shipped_structure();
        c.validate_building(&structure).unwrap();
        set_tower(&mut c, |f, b, _| {
            *f = MAX_BUILDING_FLOORS;
            *b = (MAX_BUILDING_BAYS, MAX_BUILDING_BAYS);
        });
        c.validate().unwrap();
        c.validate_building(&structure).unwrap();
        set_tower(&mut c, |f, b, _| {
            *f = 1;
            *b = (1, 1);
        });
        c.validate().unwrap();
        c.validate_building(&structure).unwrap();
    }

    #[test]
    fn building_against_the_structure_config() {
        let c: ProvingGroundConfig = shipped("game/proving_ground.ron");
        let mut low = c.clone();
        // 1 m leaves no room for the shipped facade windows.
        set_tower(&mut low, |_, _, h| *h = 1.0);
        low.validate().unwrap();
        expect_err(
            low.validate_building(&shipped_structure()),
            "building.source",
        );
        let mut structure = shipped_structure();
        structure.materials.steel.friction = MAX_FRICTION * 2.0;
        expect_err(
            c.validate_building(&structure),
            "structure materials.steel.friction",
        );
    }

    #[test]
    fn tilt_bounds_are_accepted() {
        let mut c: ProvingGroundConfig = shipped("game/proving_ground.ron");
        for tilt in [0.0, MAX_TILT_DEG] {
            c.boxes.tilt_deg = tilt;
            c.validate().unwrap();
        }
    }

    #[test]
    fn material_bounds_are_accepted() {
        let mut c: ProvingGroundConfig = shipped("game/proving_ground.ron");
        for (mass, friction, restitution) in [(MIN_MASS, 0.0, 0.0), (MAX_MASS, MAX_FRICTION, 1.0)] {
            c.boxes.mass = mass;
            c.boxes.friction = friction;
            c.boxes.restitution = restitution;
            c.ground_friction = friction;
            c.validate().unwrap();
        }
    }

    #[test]
    fn height_bounds_are_accepted() {
        let mut c: ProvingGroundConfig = shipped("game/proving_ground.ron");
        for height in [0.0, MAX_DROP_HEIGHT] {
            c.boxes.height = height;
            c.validate().unwrap();
        }
    }

    #[test]
    fn max_boxes_bounds() {
        let mut c: ProvingGroundConfig = shipped("game/proving_ground.ron");
        c.max_boxes = c.boxes.count;
        c.validate().unwrap();
        let n = c.max_boxes;
        let all = n + c.throw.max_live + FIXED_BODIES + MAX_BUILDING_BLOCKS;
        assert_eq!(c.box_bodies(), n + c.throw.max_live);
        c.validate_against(all, n).unwrap();
        expect_err(c.validate_against(all - 1, n), "max_bodies");
        expect_err(c.validate_against(all, n + 1), "perf.physics_boxes");
        // The thrown boxes count against the budget.
        c.throw.max_live += 1;
        expect_err(c.validate_against(all, n), "throw.max_live");
    }

    #[test]
    fn throw_bounds_are_accepted() {
        let mut c: ProvingGroundConfig = shipped("game/proving_ground.ron");
        for (speed, mass, restitution, ahead, cooldown, live) in [
            (MAX_LINEAR_VELOCITY, MIN_MASS, 0.0, 0.0, 0.0, 1),
            (1.0e-3, MAX_MASS, 1.0, 100.0, 10.0, 4096),
        ] {
            let t = &mut c.throw;
            (t.speed, t.mass, t.restitution) = (speed, mass, restitution);
            (t.spawn_ahead, t.cooldown_seconds, t.max_live) = (ahead, cooldown, live);
            c.validate().unwrap();
        }
    }

    #[test]
    fn unknown_keys_are_rejected() {
        let rel = "game/proving_ground.ron";
        rejects_unknown::<ProvingGroundConfig>(rel, "\n(");
        rejects_unknown::<ProvingGroundConfig>(rel, "boxes: (");
        rejects_unknown::<ProvingGroundConfig>(rel, "stand_in: (");
        rejects_unknown::<ProvingGroundConfig>(rel, "building: (");
        rejects_unknown::<ProvingGroundConfig>(rel, "throw: (");
        rejects_unknown::<ProvingGroundConfig>(rel, "laser: (");
    }
}
