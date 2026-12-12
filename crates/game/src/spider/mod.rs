//! Spider (S6): the first monster, a building-sized spider whose procedural legs step over the
//! ground. The rig, IK and gait are the pure `monster` crate; this domain spawns one spider from
//! `monsters/spider.ron` and `game/spider_walk.ron` and walks it on the fixed clock, in headless
//! and windowed Apps alike. `look` (windowed only) poses its low-poly parts.
//!
//! The spider has no collider in S6: it walks through buildings and boxes (ragdoll and collision
//! are S7).

pub mod config;
pub mod look;
pub mod mesh;

use crate::proving_ground::{StandIn, StandInSystems};
use bevy::prelude::*;
use monster::{
    BodyCommand, BodyPose, FlatGround, Gait, LoopPath, PathFollower, SpiderParams, SpiderRig,
    generate_spider, yaw_of,
};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub use config::{SpiderDriver, SpiderWalkConfig};
pub use look::{SpiderLookDiagnostics, SpiderLookPlugin, SpiderLookSystems, SpiderPart};

/// Height of the ground plane the feet stand on, m (law: the top face of the proving-ground
/// collider, `proving_ground::spawn_ground_collider`).
pub const GROUND_PLANE_Y: f32 = 0.0;

/// Species params and the walk, inserted by `build_app`.
#[derive(Resource, Clone, Debug)]
pub struct SpiderSetup {
    pub params: Arc<SpiderParams>,
    pub walk: SpiderWalkConfig,
}

/// Fixed ticks the gait has run and the wall time of the last one (gait + IK of every spider).
/// Measurement only: never read back into gameplay state.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct SpiderDiagnostics {
    pub rig_updates: u64,
    pub last_rig_update: Duration,
}

/// The spider root; its `Transform` is the body pose. The look parts are visible children, so the
/// root carries `Visibility` as well.
#[derive(Component, Clone, Copy, Debug, Default)]
#[require(Transform, Visibility)]
pub struct Spider;

#[derive(Component, Clone, Debug)]
pub struct SpiderRigData(pub Arc<SpiderRig>);

#[derive(Component, Clone, Debug)]
pub struct SpiderGait(pub Gait);

/// The driver's own state.
#[derive(Component, Clone, Debug)]
pub enum SpiderDriverState {
    Path {
        path: LoopPath,
        follower: PathFollower,
    },
    FollowStandIn {
        distance: f32,
    },
}

/// `FixedUpdate`: the spider walks, after the stand-in moved (the follow driver reads its pose).
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpiderSystems;

pub struct SpiderPlugin;

impl Plugin for SpiderPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<SpiderDiagnostics>()
            .configure_sets(FixedUpdate, SpiderSystems.after(StandInSystems))
            .add_systems(PostStartup, spawn_spider)
            .add_systems(FixedUpdate, walk_spider.in_set(SpiderSystems));
    }
}

/// The ground under the feet. The flat probe is replaced by the plugin's `SpatialQuery` from M11
/// (a `SystemParam` wrapped in a `GroundProbe` impl here); the raw `JoltWorld` hatch is not used
/// because it lacks the M11 contract (pending removals visible, no entity mapping, no
/// worker-count guarantee). Walking over buildings or debris is out of scope until then.
fn ground_probe() -> FlatGround {
    FlatGround { y: GROUND_PLANE_Y }
}

/// The root transform of a body pose; the one conversion the walk and the look share.
pub fn body_transform(pose: &BodyPose) -> Transform {
    Transform::from_translation(pose.position).with_rotation(pose.rotation())
}

/// Command of the follow driver for one tick: turn toward `target` and walk at most `step`
/// toward it while it is farther than `distance`, never closer than `distance`. Holds still
/// without a target or on top of it.
pub fn follow_command(
    body: &BodyPose,
    target: Option<Vec2>,
    distance: f32,
    step: f32,
) -> BodyCommand {
    let hold = BodyCommand {
        delta_xz: Vec2::ZERO,
        yaw: body.yaw,
    };
    let Some(target) = target else {
        return hold;
    };
    let to = target - body.xz();
    let d = to.length();
    if d <= monster::ik::EPS_LEN {
        return hold;
    }
    let dir = to / d;
    let delta_xz = if d > distance {
        dir * step.min(d - distance)
    } else {
        Vec2::ZERO
    };
    BodyCommand {
        delta_xz,
        yaw: yaw_of(dir),
    }
}

/// Spawns the spider of `spider_walk.ron` with all feet planted at the driver's start: a `Path`
/// walk at its first point facing along it, a follow walk at `start` facing `heading_deg`.
/// Generating the rig takes microseconds, so it runs inline rather than as an async task.
pub fn spawn_spider(mut commands: Commands, setup: Res<SpiderSetup>) {
    let walk = &setup.walk;
    // `GameSetup::load` generated this rig as a dry run, so an error here is a broken invariant.
    let rig = generate_spider(walk.seed, &setup.params)
        .unwrap_or_else(|e| panic!("spider seed {}: {e}", walk.seed));
    let (driver, start, yaw) = match &walk.driver {
        SpiderDriver::Path { .. } => {
            let path = walk
                .driver
                .path()
                .expect("a Path driver has a path")
                .unwrap_or_else(|e| panic!("spider_walk.ron: driver.points: {e}"));
            let (start, yaw) = (path.point_at(0.0), yaw_of(path.tangent_at(0.0)));
            let follower = PathFollower::default();
            (SpiderDriverState::Path { path, follower }, start, yaw)
        }
        SpiderDriver::FollowStandIn {
            start,
            heading_deg,
            distance,
        } => (
            SpiderDriverState::FollowStandIn {
                distance: *distance,
            },
            Vec2::new(start.0, start.1),
            heading_deg.to_radians(),
        ),
    };
    let gait = Gait::new(&rig, &setup.params, start, yaw, &ground_probe());
    info!(
        "spider: seed {}, {} legs, span {:.1} m",
        walk.seed,
        rig.leg_count(),
        rig.leg_span()
    );
    commands.spawn((
        Spider,
        body_transform(&gait.body),
        SpiderRigData(Arc::new(rig)),
        SpiderGait(gait),
        driver,
    ));
}

/// One gait tick per fixed tick (`Time` is `Time<Fixed>` in `FixedUpdate`), then the root
/// `Transform` follows the body pose. The wall time goes to `SpiderDiagnostics` only.
pub fn walk_spider(
    time: Res<Time>,
    setup: Res<SpiderSetup>,
    stand_ins: Query<&Transform, (With<StandIn>, Without<Spider>)>,
    mut spiders: Query<
        (
            &mut Transform,
            &mut SpiderGait,
            &mut SpiderDriverState,
            &SpiderRigData,
        ),
        With<Spider>,
    >,
    mut diagnostics: ResMut<SpiderDiagnostics>,
) {
    let dt = time.delta_secs();
    if dt <= 0.0 || spiders.is_empty() {
        return;
    }
    let started = Instant::now();
    let probe = ground_probe();
    let params = &*setup.params;
    let speed = setup.walk.speed;
    let target = stand_ins.iter().next().map(|t| t.translation.xz());
    for (mut transform, mut gait, mut driver, rig) in &mut spiders {
        let gait = &mut gait.0;
        match &mut *driver {
            SpiderDriverState::Path { path, follower } => {
                let (delta_xz, yaw) = follower.command(path, speed, dt);
                let report = gait.tick(&rig.0, params, BodyCommand { delta_xz, yaw }, dt, &probe);
                follower.advance(report.accepted, speed, dt);
            }
            SpiderDriverState::FollowStandIn { distance } => {
                let command = follow_command(&gait.body, target, *distance, speed * dt);
                gait.tick(&rig.0, params, command, dt, &probe);
            }
        }
        *transform = body_transform(&gait.body);
    }
    diagnostics.rig_updates += 1;
    diagnostics.last_rig_update = started.elapsed();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::shipped;
    use bevy::time::TimeUpdateStrategy;

    fn setup(driver: Option<SpiderDriver>) -> SpiderSetup {
        let mut walk: SpiderWalkConfig = shipped("game/spider_walk.ron");
        if let Some(driver) = driver {
            walk.driver = driver;
        }
        SpiderSetup {
            params: Arc::new(shipped("monsters/spider.ron")),
            walk,
        }
    }

    /// One fixed tick per update after the first (which only starts the clock).
    fn app(setup: SpiderSetup) -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(setup)
            .insert_resource(TimeUpdateStrategy::FixedTimesteps(1))
            .add_plugins(SpiderPlugin);
        app.update();
        app
    }

    fn spider_xz(app: &mut App) -> Vec2 {
        let world = app.world_mut();
        let mut q = world.query_filtered::<&Transform, With<Spider>>();
        q.single(world).expect("one spider").translation.xz()
    }

    #[test]
    fn path_walk_spawns_at_the_first_point_and_advances_by_speed() {
        let s = setup(None);
        let path = s.walk.driver.path().unwrap().unwrap();
        let speed = s.walk.speed;
        let mut app = app(s);
        assert!(
            spider_xz(&mut app).distance(path.point_at(0.0)) < 1e-5,
            "spawn at {}",
            spider_xz(&mut app)
        );
        let dt = 1.0 / 64.0;
        let mut expected = 0.0f32;
        for _ in 0..64 {
            app.update();
            expected += speed * dt;
        }
        let world = app.world_mut();
        let mut q = world.query::<&SpiderDriverState>();
        let SpiderDriverState::Path { follower, .. } = q.single(world).unwrap() else {
            panic!("GATE BROKEN: shipped driver is not a Path");
        };
        assert!(
            (follower.s - expected).abs() < 1e-4,
            "s {} vs {expected}",
            follower.s
        );
        assert_eq!(app.world().resource::<SpiderDiagnostics>().rig_updates, 64);
    }

    #[test]
    fn follow_walk_stops_inside_the_distance_and_resumes_outside() {
        let distance = 25.0;
        let mut app = app(setup(Some(SpiderDriver::FollowStandIn {
            start: (0.0, 0.0),
            heading_deg: 0.0,
            distance,
        })));
        assert!(spider_xz(&mut app).length() < 1e-5);
        // Straight ahead (−Z) and inside the distance: no turn, no move.
        let stand_in = app
            .world_mut()
            .spawn((StandIn, Transform::from_xyz(0.0, 1.0, -10.0)))
            .id();
        for _ in 0..32 {
            app.update();
        }
        assert_eq!(spider_xz(&mut app), Vec2::ZERO, "held inside the distance");
        // Far ahead: it walks toward the stand-in and never closer than the distance.
        app.world_mut()
            .get_mut::<Transform>(stand_in)
            .unwrap()
            .translation
            .z = -60.0;
        for _ in 0..64 * 20 {
            app.update();
        }
        let xz = spider_xz(&mut app);
        let gap = xz.distance(Vec2::new(0.0, -60.0));
        assert!(xz.y < -20.0, "walked toward the stand-in: {xz}");
        assert!(gap >= distance - 1e-3, "closer than the distance: {gap}");
        assert!(gap <= distance + 0.5, "stopped short: {gap}");
    }

    /// Distance law of the follow driver, with the bounds of the pure crate's distance law
    /// (`crates/monster/tests/gait_laws.rs`): with the stand-in far ahead the command is a full
    /// `speed * dt` step every tick, so the summed body displacement over `T` is `speed * T` within
    /// [0.99, 1] plus 1 mm and the f32 rounding allowance (3 ε · max |coord| per tick).
    #[test]
    fn follow_walk_covers_speed_times_time_while_far() {
        const TICKS: u32 = 64 * 5;
        let s = setup(Some(SpiderDriver::FollowStandIn {
            start: (0.0, 0.0),
            heading_deg: 0.0,
            distance: 25.0,
        }));
        let speed = s.walk.speed;
        let mut app = app(s);
        let dt = app
            .world()
            .resource::<Time<Fixed>>()
            .timestep()
            .as_secs_f32();
        // Straight ahead (−Z), so far that the gap never comes near the distance.
        app.world_mut()
            .spawn((StandIn, Transform::from_xyz(0.0, 1.0, -1000.0)));
        let (mut previous, mut covered, mut max_coord) = (spider_xz(&mut app), 0.0f64, 0.0f32);
        for _ in 0..TICKS {
            app.update();
            let xz = spider_xz(&mut app);
            covered += f64::from(xz.distance(previous));
            max_coord = max_coord.max(xz.abs().max_element());
            previous = xz;
        }
        assert_eq!(
            app.world().resource::<SpiderDiagnostics>().rig_updates,
            u64::from(TICKS),
            "GATE BROKEN: one gait tick per update"
        );
        let expected = f64::from(speed) * f64::from(dt) * f64::from(TICKS);
        assert!(expected > 10.0, "GATE BROKEN: short walk {expected} m");
        let rounding = 3.0 * f64::from(f32::EPSILON) * f64::from(max_coord) * f64::from(TICKS);
        let (lo, hi) = (0.99 * expected, expected + 1e-3 + rounding);
        assert!(
            lo <= covered && covered <= hi,
            "covered {covered} m outside [{lo}, {hi}] (speed {speed}, {TICKS} ticks)"
        );
    }

    #[test]
    fn follow_command_holds_without_a_target_and_on_top_of_it() {
        let body = BodyPose {
            position: Vec3::new(1.0, 6.0, 2.0),
            yaw: 0.3,
            pitch: 0.0,
            roll: 0.0,
        };
        for target in [None, Some(Vec2::new(1.0, 2.0))] {
            let c = follow_command(&body, target, 5.0, 0.1);
            assert_eq!((c.delta_xz, c.yaw), (Vec2::ZERO, 0.3), "{target:?}");
        }
        let c = follow_command(&body, Some(Vec2::new(1.0, 2.0 + 5.05)), 5.0, 0.1);
        assert!((c.delta_xz - Vec2::new(0.0, 0.05)).length() < 1e-5, "{c:?}");
    }
}
