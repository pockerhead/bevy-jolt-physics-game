//! The hero capsule's part of `proving_ground.ron` (`stand_in`).

use super::in_range;
use crate::config::{finite, positive};
use crate::destruction::KeepDebrisLive;
use bevy::prelude::Vec3;
use oxijolt_bevy::oxijolt::limits::{MAX_MASS, MIN_MASS};
use oxijolt_bevy::{CharacterController, Collider};
use serde::Deserialize;

/// The hero capsule, a virtual character of the plugin.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StandInConfig {
    pub radius: f32,
    /// Half length of the cylinder part, m.
    pub half_height: f32,
    /// m/s on the ground plane.
    pub speed: f32,
    /// `(x, z)` of the foot, m.
    pub start: (f32, f32),
    /// Speed factor while Shift is held, on foot and in flight, `>= 1`.
    pub sprint_factor: f32,
    /// Speed factor in flight, `>= 1`.
    pub flight_factor: f32,
    /// Upward speed of a jump, m/s, `> 0`.
    pub jump_speed: f32,
    /// Downward acceleration while falling, m/s², `> 0`.
    pub fall_gravity: f32,
    /// Vertical speed in flight (Space up, Ctrl down), m/s, `> 0`; Shift scales it too.
    pub climb_speed: f32,
    /// The plough's mass, kg, `> 0`, not the character's: a block the capsule moves into takes
    /// `mass × speed` N·s each tick.
    pub mass: f32,
    /// The largest force, N, `>= 0`, with which the character pushes dynamic bodies (debris,
    /// islands, boxes).
    pub max_strength: f32,
    /// Mass of the character, kg, `MIN_MASS..=MAX_MASS` (oxijolt's limits), with which it presses on
    /// a dynamic ground it stands on.
    pub character_mass: f32,
    /// The steepest floor the character stands on and walks up, degrees, `(0, 90]`.
    pub max_slope_deg: f32,
    /// Seconds, `0..=10`, the character passes through the islands and pieces of its own plough
    /// blows (`BlowDebris`) after they are spawned; 0 turns it off.
    pub own_debris_ignore_s: f32,
    /// Meters, `0..=20`, around the capsule (horizontally, from its feet up) in which resting
    /// debris stays dynamic instead of merging into static rubble, so a buried hero can dig out
    /// (`destruction::live_zone`); 0 turns it off.
    pub no_merge_radius_m: f32,
}

impl StandInConfig {
    /// The collider of the stand-in.
    pub fn collider(&self) -> Result<Collider, String> {
        Collider::capsule(self.half_height, self.radius)
            .map_err(|e| format!("stand_in.radius/half_height: collider rejected: {e}"))
    }

    /// The character controller of the stand-in.
    ///
    /// The supporting plane is `(+Y, half_height)`: Jolt measures it in the character frame from
    /// the position (`CharacterVirtual.cpp:1093,1119`), so only contacts on the lower hemisphere of
    /// this centred capsule hold it up (Jolt's sample uses `(+Y, -radius)` with a feet origin).
    /// The capsule stays centred (no `shape_offset`), so `Transform` keeps its meaning for the
    /// camera, the laser eye, the look mesh and the spider.
    ///
    /// A kinematic inner body on `layers::HERO` follows the character, so islands, boxes and debris
    /// collide with it (and are stopped and shoved by it regardless of `max_strength`).
    pub fn controller(&self) -> CharacterController {
        CharacterController::default()
            .with_max_slope_angle(self.max_slope_deg.to_radians())
            .with_mass(self.character_mass)
            .with_max_strength(self.max_strength)
            .with_supporting_volume((Vec3::Y, self.half_height))
            .with_inner_body(Some(crate::layers::HERO))
    }

    /// The hero's live debris zone: `no_merge_radius_m` around the capsule, from its feet (the
    /// capsule is centred on the origin) up; `None` with a radius of 0.
    pub fn keep_debris_live(&self) -> Option<KeepDebrisLive> {
        (self.no_merge_radius_m > 0.0).then_some(KeepDebrisLive {
            radius: self.radius + self.no_merge_radius_m,
            floor: self.half_height + self.radius,
        })
    }
}

impl StandInConfig {
    /// `start` lies on the city ground square of edge `ground_size` (the square `move_stand_in`
    /// clamps to). The square comes from `city.ron`, so `GameSetup::load` checks it after both loads.
    pub fn validate_start(&self, ground_size: f32) -> Result<(), String> {
        let half = ground_size / 2.0;
        let (x, z) = self.start;
        if x.abs() > half || z.abs() > half {
            return Err(format!(
                "stand_in.start ({x}, {z}) must lie on the city ground square [-{half}, {half}]²"
            ));
        }
        Ok(())
    }

    /// The stand-in's own rules; `start` against the ground square is `validate_start`.
    pub fn validate(&self) -> Result<(), String> {
        let s = self;
        positive("stand_in.radius", s.radius)?;
        positive("stand_in.half_height", s.half_height)?;
        positive("stand_in.speed", s.speed)?;
        in_range("stand_in.sprint_factor", s.sprint_factor, 1.0, 100.0)?;
        in_range("stand_in.flight_factor", s.flight_factor, 1.0, 100.0)?;
        positive("stand_in.jump_speed", s.jump_speed)?;
        positive("stand_in.fall_gravity", s.fall_gravity)?;
        positive("stand_in.climb_speed", s.climb_speed)?;
        positive("stand_in.mass", s.mass)?;
        in_range("stand_in.max_strength", s.max_strength, 0.0, f32::MAX)?;
        // Stricter than oxijolt's `0..=MAX_MASS`: mass 0 silently drops the ground press.
        in_range(
            "stand_in.character_mass",
            s.character_mass,
            MIN_MASS,
            MAX_MASS,
        )?;
        // `90f32.to_radians()` has the bits of `FRAC_PI_2`, which oxijolt accepts.
        in_range("stand_in.max_slope_deg", s.max_slope_deg, 0.0, 90.0)?;
        positive("stand_in.max_slope_deg", s.max_slope_deg)?;
        in_range(
            "stand_in.own_debris_ignore_s",
            s.own_debris_ignore_s,
            0.0,
            10.0,
        )?;
        in_range("stand_in.no_merge_radius_m", s.no_merge_radius_m, 0.0, 20.0)?;
        finite("stand_in.start.x", s.start.0)?;
        finite("stand_in.start.z", s.start.1)?;
        s.collider()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::{expect_err, shipped};
    use crate::proving_ground::config::ProvingGroundConfig;

    fn shipped_stand_in() -> StandInConfig {
        shipped::<ProvingGroundConfig>("game/proving_ground.ron").stand_in
    }

    #[test]
    fn stand_in_validator_rules() {
        let base = shipped_stand_in();
        base.validate().unwrap();
        type Edit = Box<dyn Fn(&mut StandInConfig)>;
        let cases: Vec<(&str, Edit)> = vec![
            ("stand_in.radius", Box::new(|s| s.radius = 0.0)),
            ("stand_in.half_height", Box::new(|s| s.half_height = -1.0)),
            ("stand_in.speed", Box::new(|s| s.speed = f32::NAN)),
            ("stand_in.start.z", Box::new(|s| s.start.1 = f32::INFINITY)),
            (
                "stand_in.radius/half_height",
                Box::new(|s| s.radius = 5000.0),
            ),
            ("stand_in.max_strength", Box::new(|s| s.max_strength = -1.0)),
            (
                "stand_in.max_strength",
                Box::new(|s| s.max_strength = f32::NAN),
            ),
            (
                "stand_in.character_mass",
                Box::new(|s| s.character_mass = MIN_MASS / 2.0),
            ),
            (
                "stand_in.character_mass",
                Box::new(|s| s.character_mass = f32::NAN),
            ),
            (
                "stand_in.character_mass",
                Box::new(|s| s.character_mass = MAX_MASS * 2.0),
            ),
            (
                "stand_in.max_slope_deg",
                Box::new(|s| s.max_slope_deg = 0.0),
            ),
            (
                "stand_in.max_slope_deg",
                Box::new(|s| s.max_slope_deg = 91.0),
            ),
            (
                "stand_in.max_slope_deg",
                Box::new(|s| s.max_slope_deg = f32::NAN),
            ),
            (
                "stand_in.own_debris_ignore_s",
                Box::new(|s| s.own_debris_ignore_s = -1.0),
            ),
            (
                "stand_in.own_debris_ignore_s",
                Box::new(|s| s.own_debris_ignore_s = f32::NAN),
            ),
            (
                "stand_in.own_debris_ignore_s",
                Box::new(|s| s.own_debris_ignore_s = 11.0),
            ),
            (
                "stand_in.no_merge_radius_m",
                Box::new(|s| s.no_merge_radius_m = -0.1),
            ),
            (
                "stand_in.no_merge_radius_m",
                Box::new(|s| s.no_merge_radius_m = 20.1),
            ),
            (
                "stand_in.no_merge_radius_m",
                Box::new(|s| s.no_merge_radius_m = f32::NAN),
            ),
        ];
        for (field, edit) in cases {
            let mut s = base.clone();
            edit(&mut s);
            expect_err(s.validate(), field);
            let mut c = shipped::<ProvingGroundConfig>("game/proving_ground.ron");
            c.stand_in = s;
            expect_err(c.validate(), field);
        }
    }

    /// `controller()` carries the config's mass, strength, slope and the inner body's layer; two
    /// value sets, neither the plugin's default.
    #[test]
    fn controller_carries_the_character_fields() {
        let mut s = shipped_stand_in();
        for (mass, strength, slope) in [(123.5, 4.5e4, 35.0), (MAX_MASS, 0.0, 90.0)] {
            (s.character_mass, s.max_strength, s.max_slope_deg) = (mass, strength, slope);
            let c = s.controller();
            assert_eq!(c.mass(), mass, "character_mass");
            assert_eq!(c.max_strength(), strength, "max_strength");
            assert_eq!(c.max_slope_angle(), slope.to_radians(), "max_slope_deg");
            assert_eq!(c.inner_body(), Some(crate::layers::HERO), "inner body");
        }
    }

    /// The live debris zone is `no_merge_radius_m` around the capsule from its feet up; off at 0.
    #[test]
    fn keep_debris_live_follows_the_radius() {
        let mut s = shipped_stand_in();
        s.no_merge_radius_m = 1.25;
        assert_eq!(
            s.keep_debris_live(),
            Some(KeepDebrisLive {
                radius: s.radius + 1.25,
                floor: s.half_height + s.radius,
            })
        );
        s.no_merge_radius_m = 0.0;
        assert_eq!(s.keep_debris_live(), None);
    }

    /// The bounds of the character fields pass the validator, and oxijolt creates a character
    /// from them: no `CharacterCreationFailed` after two stepping updates over a static box.
    #[test]
    fn character_bounds_are_accepted_and_create() {
        use bevy::prelude::*;
        use bevy::time::TimeUpdateStrategy;
        use oxijolt_bevy::{CharacterCreationFailed, JoltPlugin, JoltSettings, RigidBody};

        let mut c: ProvingGroundConfig = shipped("game/proving_ground.ron");
        let s = &mut c.stand_in;
        (s.max_strength, s.character_mass, s.max_slope_deg) = (0.0, MAX_MASS, 90.0);
        s.no_merge_radius_m = 20.0;
        c.validate().unwrap();
        let s = &c.stand_in;

        #[derive(Resource, Default)]
        struct Failed(usize);
        fn count(mut reader: MessageReader<CharacterCreationFailed>, mut failed: ResMut<Failed>) {
            failed.0 += reader.read().count();
        }
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_plugins(
                JoltPlugin::new(JoltSettings::default().with_layers(crate::layers::table()))
                    .expect("the layer table"),
            )
            .insert_resource(TimeUpdateStrategy::FixedTimesteps(1))
            .init_resource::<Failed>()
            .add_systems(FixedPostUpdate, count);
        app.world_mut().spawn((
            RigidBody::Static,
            Collider::cuboid(Vec3::new(5.0, 0.5, 5.0)).expect("cuboid"),
            Transform::from_xyz(0.0, -0.5, 0.0),
        ));
        let hero = app
            .world_mut()
            .spawn((
                s.controller(),
                s.collider().unwrap(),
                Transform::from_xyz(0.0, s.half_height + s.radius + 0.1, 0.0),
            ))
            .id();
        for _ in 0..3 {
            app.update();
        }
        assert_eq!(app.world().resource::<Failed>().0, 0, "creation failed");
        let status = app
            .world()
            .get::<oxijolt_bevy::CharacterStatus>(hero)
            .expect("status");
        assert!(status.character().is_some(), "no native character");
    }

    #[test]
    fn stand_in_start_lies_on_the_ground_square() {
        let mut s = shipped::<ProvingGroundConfig>("game/proving_ground.ron").stand_in;
        for (start, ok) in [
            ((0.0, 0.0), true),
            ((700.0, -700.0), true),
            ((700.1, 0.0), false),
            ((0.0, -700.1), false),
        ] {
            s.start = start;
            let result = s.validate_start(1400.0);
            if ok {
                result.unwrap();
            } else {
                expect_err(result, "stand_in.start");
            }
        }
    }
}
