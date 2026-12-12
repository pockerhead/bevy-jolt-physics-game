//! The scripted scenes of the windowed perf run (`--perf-scene burst|laser|steady`, `--perf-steps n`).
//! The steady scene lives in `perf_steady`; its systems are added here.
//!
//! Both scenes use the trigger of `destruction.perf.collapse` (`PerfState::collapse_hit`, set in
//! `FixedPostUpdate` by `perf::sample_physics_steps`). The burst scene is the collapse hit itself
//! (with `--perf-undermine`) on the city alone. In the laser scene the trigger writes no hit; from
//! the next fixed tick on the hero stands `perf.laser.standoff_m` beyond the target building and
//! fires the eye laser across its facade (`laser_pose`), for `perf.laser.fire_steps` ticks. The
//! hero is placed and aimed in `FixedUpdate` before the stand-in moves, by the scene's own tick
//! counter, so the work does not depend on how many ticks a frame runs. The run stops
//! `--perf-steps` fixed steps after the trigger (`PerfState::stop`).
//!
//! With `COLLAPSE_PERF_SHOTS=<path prefix>` the game window is saved at `SHOT_STEPS` steps after
//! the trigger and `ONSET_SHOT_STEPS` after the target building's gravity onset.

use crate::PerfRequest;
use crate::camera::{CameraModeSystems, DebugCamera, FollowCamera};
use crate::city::BuildingIndex;
use crate::config::CameraConfig;
use crate::destruction::config::{DestructionConfig, PerfLaser, PerfSceneKind};
use crate::destruction::{
    BreakCause, CompoundBlock, DestructibleStructure, DestructionLog, LogEntry,
};
use crate::perf::{PerfState, fail, sample_frames, sample_physics_steps, sample_rig_updates};
use crate::perf_steady::{SteadyScene, drive_walk, fire_waves};
use crate::proving_ground::laser::LaserAim;
use crate::proving_ground::{ProvingGroundConfig, StandIn, StandInSystems, move_stand_in};
use bevy::prelude::*;
use bevy::render::view::screenshot::{Screenshot, save_to_disk};
use oxijolt_bevy::{PhysicsStep, SpatialQuery, SpatialQueryFilter, Teleport};
use std::f32::consts::TAU;
use structure::Structure;

/// The facade sides of a building frame, in the order the scene tries them.
const SIDES: [Vec3; 4] = [Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z, Vec3::X];
/// Steps after the trigger at which a screenshot is saved (harness, not tuning).
const SHOT_STEPS: [u64; 3] = [192, 960, 1920];
/// Steps after the target building's gravity onset at which a screenshot is saved.
const ONSET_SHOT_STEPS: u64 = 32;
/// Environment variable naming the screenshot path prefix.
const SHOTS_ENV: &str = "COLLAPSE_PERF_SHOTS";

/// The laser scene's state; inserted only for `--perf-scene laser`, so every system here does
/// nothing without it.
#[derive(Resource, Clone, Debug)]
pub struct LaserScene {
    /// The compound root of the target building.
    pub target: Option<Entity>,
    /// The trigger passed: the hero fires from the next tick on.
    pub armed: bool,
    /// The facade side the hero stands on (an index of `SIDES`), once placed.
    pub side: Option<usize>,
    /// Fixed ticks the scene ran since it was armed.
    pub ticks: u32,
    /// No side reaches the building: the scene fires nothing and the run fails.
    pub blocked: bool,
    pub cfg: PerfLaser,
}

impl LaserScene {
    pub fn new(cfg: PerfLaser) -> Self {
        Self {
            target: None,
            armed: false,
            side: None,
            ticks: 0,
            blocked: false,
            cfg,
        }
    }
}

/// Bounds of the blocks of `s` in its frame.
fn bounds(s: &Structure) -> (Vec3, Vec3) {
    s.blocks().iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), b| (lo.min(b.min()), hi.max(b.center + b.half_extents)),
    )
}

/// The hero's centre and the laser aim at scene tick `t` (ticks of `dt` s) on facade `side`
/// (`+Z`, `-X`, `-Z`, `+X` of the building frame).
///
/// The hero stands on the ground (`y = stand_half`) `standoff_m` beyond `reach` from the frame's
/// origin. The aim point lies on the facade's plane: its horizontal offset from the facade's middle
/// is `reach * sin(2 pi t dt / sweep_seconds)` clamped to the facade's half width, its height falls
/// linearly from `top_m` to `bottom_m` over `descend_steps` and stays there, clamped to the centre
/// of the top block. The beam leaves the eyes, `eye_height` above the hero's centre.
#[expect(
    clippy::too_many_arguments,
    reason = "a pure pose of the building, the scene config, the hero's dimensions and the tick"
)]
pub fn laser_pose(
    structure: &Structure,
    reach: f32,
    cfg: &PerfLaser,
    eye_height: f32,
    stand_half: f32,
    side: usize,
    t: u32,
    dt: f32,
) -> (Vec3, LaserAim) {
    let frame = structure.frame();
    let normal = SIDES[side % SIDES.len()];
    let tangent = Vec3::Y.cross(normal);
    let (lo, hi) = bounds(structure);
    let face = hi.dot(normal).max(lo.dot(normal));
    let (a, b) = (lo.dot(tangent), hi.dot(tangent));
    let (middle, half_width) = ((a + b) / 2.0, (a - b).abs() / 2.0);
    let offset =
        (reach * (TAU * t as f32 * dt / cfg.sweep_seconds).sin()).clamp(-half_width, half_width);
    let top = structure
        .blocks()
        .iter()
        .map(|b| b.center.y)
        .fold(f32::NEG_INFINITY, f32::max);
    let height = if t >= cfg.descend_steps {
        cfg.bottom_m
    } else {
        let k = t as f32 / cfg.descend_steps as f32;
        (cfg.top_m + (cfg.bottom_m - cfg.top_m) * k).max(cfg.bottom_m)
    }
    .min(top);
    let mut hero = frame.to_world(normal * (reach + cfg.standoff_m));
    hero.y = stand_half;
    let eye = hero + Vec3::Y * eye_height;
    let aim = frame.to_world(normal * face + tangent * (middle + offset) + Vec3::Y * height);
    let aim = LaserAim {
        on: true,
        origin: eye,
        direction: (aim - eye).normalize(),
    };
    (hero, aim)
}

pub struct PerfScenePlugin;

impl Plugin for PerfScenePlugin {
    fn build(&self, app: &mut App) {
        let perf = app.world().resource::<DestructionConfig>().perf.clone();
        if perf.scene == Some(PerfSceneKind::Laser)
            && let Some(cfg) = perf.laser
        {
            app.insert_resource(LaserScene::new(cfg));
        }
        if perf.scene == Some(PerfSceneKind::Steady)
            && let Some(cfg) = perf.steady
        {
            app.insert_resource(SteadyScene::new(cfg));
        }
        if perf.scene == Some(PerfSceneKind::Many)
            && let Some(cfg) = perf.many
        {
            app.insert_resource(SteadyScene::new(cfg));
        }
        // Every scene's systems are added whatever the scene, so the schedule gates check them;
        // each does nothing without its scene's resource.
        app.add_systems(
            FixedUpdate,
            (drive_laser, drive_walk)
                .chain_ignore_deferred()
                .in_set(StandInSystems)
                .before(move_stand_in),
        )
        .add_systems(
            FixedPostUpdate,
            (arm_laser_scene, fire_waves, stop_on_steps)
                .chain()
                .after(sample_physics_steps)
                .after(sample_rig_updates),
        )
        .add_systems(
            Update,
            (
                check_laser_scene.before(sample_frames),
                aim_follow_camera.before(CameraModeSystems),
                capture_shots.after(sample_frames),
            ),
        );
    }
}

/// The first static body on the eye ray of `aim` (the hero excluded): its collider, the compound
/// root when it is a building block, and the distance.
fn first_hit(
    space: &SpatialQuery,
    hero: Entity,
    aim: &LaserAim,
    range: f32,
    blocks: &Query<&ChildOf, With<CompoundBlock>>,
) -> Option<(Entity, Option<Entity>, f32)> {
    let dir = Dir3::new(aim.direction).ok()?;
    let layers = [crate::layers::STATIC, crate::layers::BUILDING];
    let me = [hero];
    let filter = SpatialQueryFilter::new()
        .with_layers(&layers)
        .excluding(&me);
    let h = space.cast_ray(aim.origin, dir, range, filter).ok()??;
    let root = blocks.get(h.collider).ok().map(ChildOf::parent);
    Some((h.collider, root, h.distance))
}

/// Places the hero on its first armed tick and aims the laser every tick (see the module docs).
/// `FixedUpdate`, before the stand-in moves and the laser fires.
#[expect(
    clippy::too_many_arguments,
    reason = "the scene reads the building, the hero and the physics world and writes the aim"
)]
pub fn drive_laser(
    scene: Option<ResMut<LaserScene>>,
    fixed: Res<Time<Fixed>>,
    config: Res<ProvingGroundConfig>,
    space: Option<SpatialQuery>,
    structures: Query<&DestructibleStructure>,
    blocks: Query<&ChildOf, With<CompoundBlock>>,
    mut stand_ins: Query<(Entity, &mut Transform), With<StandIn>>,
    mut aim: ResMut<LaserAim>,
    mut commands: Commands,
) {
    let Some(mut scene) = scene else {
        return;
    };
    if !scene.armed || scene.blocked {
        return;
    }
    let (Some(space), Ok((hero, mut transform))) = (space, stand_ins.single_mut()) else {
        return;
    };
    let building = scene
        .target
        .and_then(|t| structures.get(t).ok().map(|b| (t, b)));
    let Some((target, building)) = building else {
        scene.blocked = true;
        error!("PERF failed: laser target building missing");
        return;
    };
    let (l, s) = (&config.laser, &config.stand_in);
    let dt = fixed.timestep().as_secs_f32();
    let cfg = scene.cfg;
    let pose = |side, t| {
        laser_pose(
            &building.structure,
            building.reach,
            &cfg,
            l.eye_height,
            s.half_height + s.radius,
            side,
            t,
            dt,
        )
    };
    let side = match scene.side {
        Some(side) => side,
        None => {
            let hit = |side, t| first_hit(&space, hero, &pose(side, t).1, l.range, &blocks);
            let ends = [0, cfg.descend_steps];
            let open = |side: &usize| {
                ends.iter()
                    .all(|&t| hit(*side, t).is_some_and(|(_, root, _)| root == Some(target)))
            };
            let Some(side) = (0..SIDES.len()).find(open) else {
                for side in 0..SIDES.len() {
                    for t in ends {
                        warn!(
                            "PERF scene laser side={side} t={t} hero={:.1} first hit (collider, root, m) {:?}, target {target:?}",
                            pose(side, t).0,
                            hit(side, t)
                        );
                    }
                }
                scene.blocked = true;
                error!("PERF failed: laser blocked");
                return;
            };
            scene.side = Some(side);
            transform.translation = pose(side, 0).0;
            commands.entity(hero).insert(Teleport);
            info!(
                "PERF scene laser side={side} hero={:.1} target={target:?}",
                transform.translation
            );
            side
        }
    };
    let next = if scene.ticks < cfg.fire_steps {
        pose(side, scene.ticks).1
    } else {
        LaserAim::default()
    };
    aim.set_if_neq(next);
    scene.ticks += 1;
}

/// Arms the laser scene at the trigger: its target is the root of `perf.collapse.building`.
fn arm_laser_scene(
    scene: Option<ResMut<LaserScene>>,
    state: Res<PerfState>,
    config: Res<DestructionConfig>,
    index: Option<Res<BuildingIndex>>,
) {
    let Some(mut scene) = scene else {
        return;
    };
    if scene.armed || state.collapse_hit.is_none() {
        return;
    }
    let building = config.perf.collapse.map(|c| c.building as usize);
    scene.target = index.and_then(|i| building.and_then(|b| i.0.get(b).copied()));
    scene.armed = true;
}

/// Ends the sampling once `--perf-steps` steps passed after the trigger.
fn stop_on_steps(
    config: Res<DestructionConfig>,
    step: Res<PhysicsStep>,
    mut state: ResMut<PerfState>,
) {
    let (Some(stop), Some((hit, _))) = (config.perf.stop_steps, state.collapse_hit) else {
        return;
    };
    if state.sampling() && step.get() >= hit + u64::from(stop) {
        state.stop = true;
    }
}

/// A blocked laser scene fails the run like every other `PERF failed`.
fn check_laser_scene(
    scene: Option<Res<LaserScene>>,
    perf: Res<PerfRequest>,
    mut state: ResMut<PerfState>,
    mut exit: MessageWriter<AppExit>,
    mut done: Local<bool>,
) {
    if *done || !scene.is_some_and(|s| s.blocked) {
        return;
    }
    *done = true;
    fail(&mut state, &mut exit, &perf, "laser blocked");
}

/// Once the hero is placed, turns the follow camera behind it toward the building, its focus on
/// the point `follow_update` chases, so the camera does not glide with the frame time.
fn aim_follow_camera(
    scene: Option<Res<LaserScene>>,
    camera: Res<CameraConfig>,
    proving: Res<ProvingGroundConfig>,
    structures: Query<&DestructibleStructure>,
    stand_ins: Query<&Transform, With<StandIn>>,
    mut cameras: Query<&mut FollowCamera, With<DebugCamera>>,
    mut done: Local<bool>,
) {
    let Some(scene) = scene else {
        return;
    };
    if *done || scene.side.is_none() {
        return;
    }
    let (Some(building), Ok(hero)) = (
        scene.target.and_then(|t| structures.get(t).ok()),
        stand_ins.single(),
    ) else {
        return;
    };
    *done = true;
    let f = &camera.follow;
    let rest = proving.stand_in.half_height + proving.stand_in.radius;
    let h = hero.translation;
    let focus = Vec3::new(h.x, f.focus_height + (h.y - rest).max(0.0), h.z);
    let s = &building.structure;
    let (lo, hi) = bounds(s);
    let centre = s.frame().to_world((lo + hi) / 2.0);
    let to = centre - focus;
    let flat = to.xz().length();
    let look_at = (scene.cfg.top_m + scene.cfg.bottom_m) / 2.0 - focus.y;
    let pitch = look_at
        .atan2(flat)
        .clamp(f.min_pitch_deg.to_radians(), f.max_pitch_deg.to_radians());
    for mut follow in &mut cameras {
        *follow = FollowCamera {
            yaw: (-to.x).atan2(-to.z),
            pitch,
            distance: follow.target_distance,
            focus,
            ..*follow
        };
    }
}

/// What `capture_shots` keeps: the path prefix (read once), the steps already shot, and the log
/// entries read and the target's gravity onset.
#[derive(Default)]
struct Shots {
    prefix: Option<Option<String>>,
    taken: Vec<u64>,
    onset: (usize, Option<u64>),
}

/// Saves the game window at the scene's screenshot steps (`COLLAPSE_PERF_SHOTS`).
fn capture_shots(
    mut commands: Commands,
    state: Res<PerfState>,
    step: Res<PhysicsStep>,
    config: Res<DestructionConfig>,
    log: Option<Res<DestructionLog>>,
    mut shots: Local<Shots>,
) {
    let Shots {
        prefix,
        taken,
        onset,
    } = &mut *shots;
    let prefix = prefix
        .get_or_insert_with(|| std::env::var(SHOTS_ENV).ok().filter(|p| !p.is_empty()))
        .clone();
    let (Some(prefix), Some((hit, _)), Some(collapse)) =
        (prefix, state.collapse_hit, config.perf.collapse)
    else {
        return;
    };
    if let Some(log) = &log
        && onset.1.is_none()
    {
        let target = u64::from(collapse.building);
        let found = log
            .0
            .get(onset.0..)
            .unwrap_or_default()
            .iter()
            .find_map(|e| match e {
                LogEntry::BondBroken {
                    step,
                    building,
                    cause: BreakCause::Gravity { .. },
                    ..
                } if *building == target && *step > hit => Some(*step),
                _ => None,
            });
        *onset = (log.0.len(), found);
    }
    let now = step.get();
    let mut due: Vec<(u64, String)> = SHOT_STEPS
        .iter()
        .map(|&s| (hit + s, format!("t{s}")))
        .collect();
    if let Some(o) = onset.1 {
        due.push((o + ONSET_SHOT_STEPS, format!("onset{ONSET_SHOT_STEPS}")));
    }
    for (at, label) in due {
        if now >= at && !taken.contains(&at) {
            taken.push(at);
            let path = format!("{prefix}-{label}.png");
            info!("PERF shot {path} step={} (trigger {hit})", now);
            commands
                .spawn(Screenshot::primary_window())
                .observe(save_to_disk(path));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::shipped;
    use crate::proving_ground::building::tower_building;
    use std::sync::Arc;
    use structure::StructureConfig;

    fn tower() -> Arc<Structure> {
        let text = std::fs::read_to_string(
            std::path::Path::new(crate::config::ASSETS_ROOT).join("world/structure.ron"),
        )
        .expect("GATE BROKEN: structure.ron");
        let cfg = StructureConfig::from_ron_str(&text).expect("GATE BROKEN: structure.ron");
        let building = tower_building(
            12,
            (3, 2),
            3.6,
            0.4,
            cfg.bay_span,
            cfg.column.width,
            Vec2::new(30.0, -12.0),
        );
        Arc::new(structure::generate(&building, &cfg).expect("GATE BROKEN: tower generates"))
    }

    #[test]
    fn laser_pose_sweeps_inside_the_facade_and_descends() {
        let s = tower();
        let reach = crate::destruction::DestructibleStructure::new(Arc::clone(&s)).reach;
        let cfg = shipped::<DestructionConfig>("game/destruction.ron")
            .perf
            .laser
            .expect("GATE BROKEN: shipped perf.laser");
        let dt = 1.0 / 64.0;
        let (lo, hi) = bounds(&s);
        let top = s
            .blocks()
            .iter()
            .map(|b| b.center.y)
            .fold(f32::MIN, f32::max);
        for (side, &normal) in SIDES.iter().enumerate() {
            let tangent = Vec3::Y.cross(normal);
            let mut last_height = f32::INFINITY;
            for t in (0..cfg.fire_steps + 64)
                .step_by(7)
                .chain([cfg.descend_steps])
            {
                let (hero, aim) = laser_pose(&s, reach, &cfg, 0.7, 1.0, side, t, dt);
                let again = laser_pose(&s, reach, &cfg, 0.7, 1.0, side, t, dt);
                assert_eq!(
                    (
                        hero.to_array().map(f32::to_bits),
                        aim.direction.to_array().map(f32::to_bits)
                    ),
                    (
                        again.0.to_array().map(f32::to_bits),
                        again.1.direction.to_array().map(f32::to_bits)
                    ),
                    "same inputs, same bits"
                );
                assert!(aim.on && (aim.origin - hero - Vec3::Y * 0.7).length() < 1e-5);
                assert!((hero.y - 1.0).abs() < 1e-6, "{hero}");
                // The aim point back in the frame: where the ray meets the facade plane.
                let frame = s.frame();
                let o = frame.rotation.inverse() * (aim.origin - frame.translation);
                let d = frame.rotation.inverse() * aim.direction;
                let face = hi.dot(normal).max(lo.dot(normal));
                let k = (face - o.dot(normal)) / d.dot(normal);
                let p = o + d * k;
                let (a, b) = (lo.dot(tangent), hi.dot(tangent));
                let along = p.dot(tangent);
                assert!(
                    along >= a.min(b) - 1e-3 && along <= a.max(b) + 1e-3,
                    "side {side} t {t}: {along} outside [{a}, {b}]"
                );
                assert!(
                    p.y <= top + 1e-3 && p.y >= cfg.bottom_m - 1e-3,
                    "t {t}: {}",
                    p.y
                );
                assert!(p.y <= last_height + 1e-3, "t {t}: height rose to {}", p.y);
                if t >= cfg.descend_steps {
                    assert!((p.y - cfg.bottom_m).abs() < 1e-3, "t {t}: {}", p.y);
                }
                if t < cfg.descend_steps {
                    last_height = p.y;
                }
            }
        }
    }
}
