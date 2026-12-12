//! Physics world settings: the strict loader of `assets/game/physics.ron` and the `JoltPlugin` built
//! from it. The game reaches Jolt only through `oxijolt-bevy`; it never creates or removes Jolt
//! objects itself, it spawns and despawns entities with the plugin's components.

use crate::config::{Point, finite, finite_point};
use bevy::prelude::{Fixed, Resource, Time, Virtual, World};
use oxijolt_bevy::oxijolt::{PhysicsWorld, WorldSettings, limits};
use oxijolt_bevy::{JobSystemChoice, JoltPlugin, JoltSettings};
use serde::Deserialize;
use std::time::Duration;

/// The physics world, as loaded from `physics.ron`.
#[derive(Resource, Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicsConfig {
    pub jobs: Jobs,
    /// m/s², Y up.
    pub gravity: Point,
    /// Collision steps per fixed tick.
    pub substeps: u32,
    pub velocity_steps: u32,
    pub position_steps: u32,
    /// m.
    pub penetration_slop: f32,
    pub max_bodies: u32,
    pub max_body_pairs: u32,
    pub max_contact_constraints: u32,
    /// Most breakable welds one physics step breaks, the most severe first; `>= 1`.
    pub max_breaks_per_step: u32,
    /// Most fixed ticks one windowed frame catches up (`cap_catch_up`), `1..=16`.
    pub catch_up_ticks: u32,
}

/// Caps the fixed loop's catch-up: `Time<Virtual>` advances at most `ticks` fixed timesteps per
/// frame, so a frame slower than that plays as brief slow motion instead of a hitch of catch-up
/// ticks. Applied to the windowed App only: headless runs drive the clock themselves and keep
/// Bevy's 250 ms. Call after `TimePlugin` and after whatever sets `Time<Fixed>`'s timestep.
pub fn cap_catch_up(world: &mut World, ticks: u32) {
    let timestep = world.resource::<Time<Fixed>>().timestep();
    world
        .resource_mut::<Time<Virtual>>()
        .set_max_delta(timestep * ticks);
}

/// Where Jolt runs its jobs; mirrors the plugin's [`JobSystemChoice`].
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Jobs {
    /// Jolt's thread pool with `workers` worker threads (plus the stepping thread).
    JoltPool { workers: u32 },
    /// Jolt's thread pool with `percent` of this machine's logical CPU threads as workers
    /// (at least one), the rest left to the stepping, render and Bevy threads.
    JoltPoolShare { percent: u32 },
    /// Jolt's jobs as tasks on Bevy's `ComputeTaskPool`.
    BevyCompute,
    /// Everything on the stepping thread.
    SingleThreaded,
}

impl Jobs {
    /// The plugin's job system for this RON choice.
    pub fn choice(self) -> JobSystemChoice {
        match self {
            Self::JoltPool { workers } => JobSystemChoice::JoltPool { workers },
            Self::JoltPoolShare { percent } => JobSystemChoice::JoltPool {
                workers: share_workers(available_threads(), percent),
            },
            Self::BevyCompute => JobSystemChoice::BevyCompute,
            Self::SingleThreaded => JobSystemChoice::SingleThreaded,
        }
    }
}

/// Logical CPU threads of this machine (1 if the OS does not say).
fn available_threads() -> u32 {
    std::thread::available_parallelism().map_or(1, |n| n.get() as u32)
}

/// Workers for `percent` of `threads` logical threads, within oxijolt's limits.
fn share_workers(threads: u32, percent: u32) -> u32 {
    (threads * percent / 100).clamp(1, WorldSettings::MAX_WORKER_THREADS)
}

fn in_range(field: &str, value: u32, lo: u32, hi: u32) -> Result<(), String> {
    if (lo..=hi).contains(&value) {
        Ok(())
    } else {
        Err(format!("{field} must be in {lo}..={hi}, got {value}"))
    }
}

impl PhysicsConfig {
    /// Bounds are oxijolt's own limits, so a file that validates also creates a world.
    pub fn validate(&self) -> Result<(), String> {
        if let Jobs::JoltPool { workers } = self.jobs {
            in_range(
                "jobs.workers",
                workers,
                1,
                WorldSettings::MAX_WORKER_THREADS,
            )?;
        }
        if let Jobs::JoltPoolShare { percent } = self.jobs {
            in_range("jobs.percent", percent, 1, 100)?;
        }
        finite_point("gravity", self.gravity)?;
        let (x, y, z) = self.gravity;
        let length = (x * x + y * y + z * z).sqrt();
        if length > limits::MAX_ACCELERATION {
            return Err(format!(
                "gravity length must be <= {}, got {length}",
                limits::MAX_ACCELERATION
            ));
        }
        in_range(
            "substeps",
            self.substeps,
            1,
            PhysicsWorld::MAX_COLLISION_STEPS,
        )?;
        in_range(
            "velocity_steps",
            self.velocity_steps,
            WorldSettings::MIN_VELOCITY_STEPS,
            WorldSettings::MAX_SOLVER_STEPS,
        )?;
        in_range(
            "position_steps",
            self.position_steps,
            0,
            WorldSettings::MAX_SOLVER_STEPS,
        )?;
        let slop = finite("penetration_slop", self.penetration_slop)?;
        if !(0.0..=limits::MAX_SHAPE_EXTENT).contains(&slop) {
            return Err(format!(
                "penetration_slop must be in [0, {}], got {slop}",
                limits::MAX_SHAPE_EXTENT
            ));
        }
        in_range("max_bodies", self.max_bodies, 1, WorldSettings::MAX_BODIES)?;
        in_range("max_body_pairs", self.max_body_pairs, 1, u32::MAX)?;
        in_range(
            "max_contact_constraints",
            self.max_contact_constraints,
            1,
            WorldSettings::MAX_CONTACT_CONSTRAINTS,
        )?;
        in_range("max_breaks_per_step", self.max_breaks_per_step, 1, u32::MAX)?;
        in_range("catch_up_ticks", self.catch_up_ticks, 1, 16)
    }

    /// The longest `Time<Virtual>` frame of the windowed App: `catch_up_ticks` fixed timesteps
    /// (`cap_catch_up`) at Bevy's default `Time<Fixed>` timestep, which the game keeps.
    pub fn windowed_max_frame(&self) -> Duration {
        Time::<Fixed>::default().timestep() * self.catch_up_ticks
    }

    /// The plugin settings this file describes.
    pub fn jolt_settings(&self) -> JoltSettings {
        let (x, y, z) = self.gravity;
        let world = WorldSettings::default()
            .gravity([x, y, z].into())
            .velocity_steps(self.velocity_steps)
            .position_steps(self.position_steps)
            .penetration_slop(self.penetration_slop)
            .max_bodies(self.max_bodies)
            .max_body_pairs(self.max_body_pairs)
            .max_contact_constraints(self.max_contact_constraints);
        JoltSettings::new(world)
            .with_substeps(self.substeps)
            .with_jobs(self.jobs.choice())
            .with_layers(crate::layers::table())
            .with_max_breaks_per_step(self.max_breaks_per_step)
    }
}

/// The plugin for a validated config. `JoltPlugin::new` creates the native world (and its worker
/// threads) at once; a rejection here means `validate` missed a rule of oxijolt's, or `BevyCompute`
/// was chosen before `TaskPoolPlugin` built Bevy's `ComputeTaskPool`.
pub fn jolt_plugin(config: &PhysicsConfig) -> JoltPlugin {
    JoltPlugin::new(config.jolt_settings())
        .unwrap_or_else(|e| panic!("assets/game/physics.ron: physics world rejected: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::{expect_err, rejects_unknown, shipped, shipped_text};
    use crate::config::{ConfigError, parse_ron};
    use std::path::Path;

    #[test]
    fn shipped_file_loads_validates_and_creates_a_world() {
        let config: PhysicsConfig = shipped("game/physics.ron");
        config.validate().unwrap();
        if let Err(e) = JoltPlugin::new(config.jolt_settings()) {
            panic!("shipped physics.ron rejected by oxijolt: {e}");
        }
    }

    #[test]
    fn physics_validator_rules() {
        let base: PhysicsConfig = shipped("game/physics.ron");
        type Edit = Box<dyn Fn(&mut PhysicsConfig)>;
        let cases: Vec<(&str, Edit)> = vec![
            ("substeps", Box::new(|c| c.substeps = 0)),
            ("substeps", Box::new(|c| c.substeps = 5)),
            (
                "jobs.workers",
                Box::new(|c| c.jobs = Jobs::JoltPool { workers: 0 }),
            ),
            (
                "jobs.workers",
                Box::new(|c| c.jobs = Jobs::JoltPool { workers: 65 }),
            ),
            (
                "jobs.percent",
                Box::new(|c| c.jobs = Jobs::JoltPoolShare { percent: 0 }),
            ),
            (
                "jobs.percent",
                Box::new(|c| c.jobs = Jobs::JoltPoolShare { percent: 101 }),
            ),
            ("gravity.y", Box::new(|c| c.gravity.1 = f32::NAN)),
            ("gravity length", Box::new(|c| c.gravity.0 = 1.0e9)),
            ("penetration_slop", Box::new(|c| c.penetration_slop = -0.01)),
            ("velocity_steps", Box::new(|c| c.velocity_steps = 1)),
            ("position_steps", Box::new(|c| c.position_steps = 256)),
            ("max_bodies", Box::new(|c| c.max_bodies = 0)),
            ("max_body_pairs", Box::new(|c| c.max_body_pairs = 0)),
            (
                "max_contact_constraints",
                Box::new(|c| c.max_contact_constraints = 0),
            ),
            (
                "max_breaks_per_step",
                Box::new(|c| c.max_breaks_per_step = 0),
            ),
            ("catch_up_ticks", Box::new(|c| c.catch_up_ticks = 0)),
            ("catch_up_ticks", Box::new(|c| c.catch_up_ticks = 17)),
        ];
        for (field, edit) in cases {
            let mut c = base.clone();
            edit(&mut c);
            expect_err(c.validate(), field);
        }
        for jobs in [Jobs::SingleThreaded, Jobs::BevyCompute] {
            let mut c = base.clone();
            c.jobs = jobs;
            c.validate().unwrap();
        }
    }

    #[test]
    fn jobs_map_to_the_plugin_choice() {
        assert_eq!(
            Jobs::JoltPool { workers: 3 }.choice(),
            JobSystemChoice::JoltPool { workers: 3 }
        );
        assert_eq!(Jobs::BevyCompute.choice(), JobSystemChoice::BevyCompute);
        assert_eq!(
            Jobs::SingleThreaded.choice(),
            JobSystemChoice::SingleThreaded
        );
    }

    /// The `JoltPool` case uses a worker count unlike the plugin's default, so a dropped
    /// `.with_jobs(..)` shows here.
    #[test]
    fn jolt_settings_carry_the_jobs_choice() {
        let base: PhysicsConfig = shipped("game/physics.ron");
        let default_workers = match JobSystemChoice::default() {
            JobSystemChoice::JoltPool { workers } => workers,
            other => panic!("GATE BROKEN: plugin default is not JoltPool: {other:?}"),
        };
        let workers = if default_workers == 1 { 2 } else { 1 };
        for jobs in [
            Jobs::JoltPool { workers },
            Jobs::BevyCompute,
            Jobs::SingleThreaded,
        ] {
            let config = PhysicsConfig {
                jobs,
                ..base.clone()
            };
            assert_eq!(config.jolt_settings().jobs(), jobs.choice(), "{jobs:?}");
        }
    }

    /// The shipped cap is not the plugin's default `u32::MAX`, so a dropped
    /// `.with_max_breaks_per_step(..)` shows here.
    #[test]
    fn jolt_settings_carry_the_break_cap() {
        let config: PhysicsConfig = shipped("game/physics.ron");
        assert_ne!(
            config.max_breaks_per_step,
            u32::MAX,
            "GATE BROKEN: shipped cap equals the plugin default"
        );
        assert_eq!(
            config.jolt_settings().max_breaks_per_step(),
            config.max_breaks_per_step
        );
    }

    /// A frame one second long runs the shipped `catch_up_ticks` fixed ticks with the cap (Bevy's
    /// own 250 ms would run 16), and a short frame is not slowed.
    #[test]
    fn catch_up_cap_bounds_the_fixed_ticks_of_one_frame() {
        use bevy::prelude::*;
        use bevy::time::TimeUpdateStrategy;
        use std::time::Duration;

        #[derive(Resource, Default)]
        struct Ticks(u32);
        fn count(mut t: ResMut<Ticks>) {
            t.0 += 1;
        }
        let config: PhysicsConfig = shipped("game/physics.ron");
        assert!(
            config.catch_up_ticks < 16,
            "GATE BROKEN: shipped cap {} does not bound below Bevy's 250 ms",
            config.catch_up_ticks
        );
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<Ticks>()
            .add_systems(FixedUpdate, count)
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
        cap_catch_up(app.world_mut(), config.catch_up_ticks);
        assert_eq!(
            app.world().resource::<Time<Virtual>>().max_delta(),
            config.windowed_max_frame(),
            "the clamp the loader checks is the one the App gets"
        );
        app.update(); // starts the clock
        let frame = |app: &mut App, d: Duration| {
            app.insert_resource(TimeUpdateStrategy::ManualDuration(d));
            let before = app.world().resource::<Ticks>().0;
            app.update();
            app.world().resource::<Ticks>().0 - before
        };
        assert_eq!(
            frame(&mut app, Duration::from_secs(1)),
            config.catch_up_ticks,
            "a 1 s frame"
        );
        let timestep = app.world().resource::<Time<Fixed>>().timestep();
        // The overstep left over from the long frame is below one tick, so two ticks' time runs two.
        assert_eq!(frame(&mut app, timestep * 2), 2, "a two-tick frame");
    }

    #[test]
    fn share_workers_take_their_percent() {
        assert_eq!(share_workers(16, 50), 8);
        assert_eq!(share_workers(12, 50), 6);
        assert_eq!(share_workers(1, 50), 1, "never below one worker");
        assert_eq!(share_workers(200, 100), WorldSettings::MAX_WORKER_THREADS);
    }

    #[test]
    fn unknown_jobs_variant_is_rejected() {
        let text = shipped_text("game/physics.ron");
        let anchor = "jobs: JoltPoolShare(";
        assert!(
            text.contains(anchor),
            "GATE BROKEN: physics.ron lacks {anchor:?}"
        );
        // `ThreadPool` is the name before the plugin's `JobSystemChoice`.
        for variant in ["ThreadPool", "Bogus"] {
            let bad = text.replacen(anchor, &format!("jobs: {variant}("), 1);
            match parse_ron::<PhysicsConfig>(&bad, Path::new("game/physics.ron")) {
                Err(ConfigError::Parse { error, .. }) => {
                    assert!(error.contains(variant), "{variant}: {error}")
                }
                other => panic!("{variant}: expected a parse error, got {other:?}"),
            }
        }
    }

    #[test]
    fn unknown_keys_are_rejected() {
        rejects_unknown::<PhysicsConfig>("game/physics.ron", "\n(");
        rejects_unknown::<PhysicsConfig>("game/physics.ron", "JoltPoolShare(");
    }
}
