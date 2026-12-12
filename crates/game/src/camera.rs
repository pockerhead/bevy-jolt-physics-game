//! Debug and third-person cameras (windowed only). Tab cycles follow → free → orbit → follow; the
//! camera starts in follow mode.
//!
//! - Follow (default): a third-person camera over the proving-ground stand-in's shoulder
//!   (`pose`). RMB drag rotates, the wheel zooms, WASD moves the stand-in relative to the camera
//!   yaw (through `StandInIntent`).
//! - Free: `FreeCameraPlugin` (WASD/QE, Shift, RMB hold or M to look).
//! - Orbit: RMB drag rotates around a ground focus, the wheel zooms, WASD pans the focus.
//! - B drops a batch of proving-ground boxes above the camera focus, X clears them.
//! - G spawns the proving-ground building at the camera focus plus `building.offset`, H clears it,
//!   K removes its collapse-trigger columns.
//!
//! The free controller and `follow_input` run in `RunFixedMainLoop` before the fixed loop, so the
//! stand-in moves on this frame's input and the `Update` systems below see the controller's result.

use crate::city::City;
use crate::config::{CameraConfig, FollowConfig, OrbitConfig};
use crate::destruction::{DamageHit, DestructionConfig};
use crate::proving_ground::building::BuildingAction;
use crate::proving_ground::{
    ProvingGroundAction, ProvingGroundConfig, ProvingGroundSystems, StandIn, StandInIntent,
};
use bevy::app::RunFixedMainLoopSystems;
use bevy::camera_controller::free_camera::{FreeCamera, FreeCameraPlugin, FreeCameraState};
use bevy::input::mouse::{
    AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollPixelsPerLine,
};
use bevy::prelude::*;

mod pose;
pub use pose::{camera_right, follow_pivot, follow_transform};

/// The debug camera entity.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct DebugCamera;

/// Orbit state; present only while the camera is in orbit mode. Angles in radians, YXZ order
/// (the free camera's convention); negative pitch looks down.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct OrbitCamera {
    pub focus: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
}

/// Follow state; present only while the camera is in follow mode. `focus` and `distance` chase
/// the stand-in and `target_distance` with the smoothing rates of `follow` in `camera.ron`.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct FollowCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target_distance: f32,
    pub focus: Vec3,
}

impl FollowCamera {
    fn orbit(&self) -> OrbitCamera {
        OrbitCamera {
            focus: self.focus,
            yaw: self.yaw,
            pitch: self.pitch,
            distance: self.distance,
        }
    }
}

/// `Update`: mode toggle, then the orbit and follow cameras, chained.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CameraModeSystems;

/// Free camera, orbit and follow modes, and the camera entity.
pub struct DebugCameraPlugin;

impl Plugin for DebugCameraPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins((FreeCameraPlugin, CameraModesPlugin))
            .add_systems(Startup, spawn_debug_camera);
    }
}

/// Mode systems, follow input and the proving-ground keys (no window types needed); part of
/// `DebugCameraPlugin`.
pub struct CameraModesPlugin;

impl Plugin for CameraModesPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            Update,
            (toggle_mode, orbit_update, follow_update)
                .chain()
                .in_set(CameraModeSystems),
        )
        .add_systems(
            Update,
            proving_ground_keys
                .in_set(ProvingGroundSystems::Requests)
                .after(CameraModeSystems),
        )
        .add_systems(
            RunFixedMainLoop,
            follow_input.in_set(RunFixedMainLoopSystems::BeforeFixedMainLoop),
        );
    }
}

/// Spawns the camera in follow mode behind the stand-in's start: the free controller starts
/// disabled and the first frame already has the follow pose.
fn spawn_debug_camera(
    mut commands: Commands,
    config: Res<CameraConfig>,
    proving_ground: Res<ProvingGroundConfig>,
) {
    let free = &config.free;
    let f = &config.follow;
    let (sx, sz) = proving_ground.stand_in.start;
    let follow = FollowCamera {
        yaw: 0.0,
        pitch: f.start_pitch_deg.to_radians(),
        distance: f.start_distance,
        target_distance: f.start_distance,
        focus: Vec3::new(sx, f.focus_height, sz),
    };
    let mut state = FreeCameraState::default();
    state.enabled = false;
    commands.spawn((
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: config.fov_deg.to_radians(),
            ..default()
        }),
        DebugCamera,
        follow_transform(&follow, f),
        follow,
        FreeCamera {
            walk_speed: free.walk_speed,
            run_speed: free.run_speed,
            sensitivity: free.sensitivity,
            ..default()
        },
        state,
    ));
}

/// Camera transform of an orbit: at `distance` from `focus`, looking at it.
pub fn orbit_transform(orbit: &OrbitCamera) -> Transform {
    let rotation = Quat::from_euler(EulerRot::YXZ, orbit.yaw, orbit.pitch, 0.0);
    let forward = rotation * Vec3::NEG_Z;
    Transform {
        translation: orbit.focus - forward * orbit.distance,
        rotation,
        ..default()
    }
}

/// Yaw and pitch of `rotation` in YXZ order (roll dropped).
pub fn yaw_pitch_from_rotation(rotation: Quat) -> (f32, f32) {
    let (yaw, pitch, _roll) = rotation.to_euler(EulerRot::YXZ);
    (yaw, pitch)
}

/// Where the camera looks on the ground plane y = 0, or `fallback` meters ahead when the view ray
/// misses it (horizon, sky); x and z are clamped to `±half_ground`.
pub fn ground_focus(transform: &Transform, fallback: f32, half_ground: f32) -> Vec3 {
    let origin = transform.translation;
    let forward = *transform.forward();
    let t = -origin.y / forward.y;
    let hit = if t.is_finite() && t > 0.0 {
        Vec3::new(origin.x + forward.x * t, 0.0, origin.z + forward.z * t)
    } else {
        origin + forward * fallback
    };
    Vec3::new(
        hit.x.clamp(-half_ground, half_ground),
        hit.y,
        hit.z.clamp(-half_ground, half_ground),
    )
}

/// Orbit around `focus` that keeps the camera's position, with pitch and distance clamped to
/// `config`.
pub fn orbit_from(transform: &Transform, focus: Vec3, config: &OrbitConfig) -> OrbitCamera {
    let offset = transform.translation - focus;
    let distance = offset.length();
    let (yaw, pitch) = if distance > 0.0 {
        let dir = -offset / distance;
        ((-dir.x).atan2(-dir.z), dir.y.clamp(-1.0, 1.0).asin())
    } else {
        yaw_pitch_from_rotation(transform.rotation)
    };
    clamp_orbit(
        OrbitCamera {
            focus,
            yaw,
            pitch,
            distance,
        },
        config,
    )
}

fn clamp_orbit(mut orbit: OrbitCamera, config: &OrbitConfig) -> OrbitCamera {
    orbit.pitch = orbit.pitch.clamp(
        config.min_pitch_deg.to_radians(),
        config.max_pitch_deg.to_radians(),
    );
    orbit.distance = orbit
        .distance
        .clamp(config.min_distance, config.max_distance);
    orbit
}

fn clamp_follow(mut follow: FollowCamera, config: &FollowConfig) -> FollowCamera {
    follow.pitch = follow.pitch.clamp(
        config.min_pitch_deg.to_radians(),
        config.max_pitch_deg.to_radians(),
    );
    follow.target_distance = follow
        .target_distance
        .clamp(config.min_distance, config.max_distance);
    follow
}

/// Follow state entered from an orbit: same yaw and distance, and the pivot on the orbit focus,
/// so the first frame does not jump; the pitch is clamped to the follow limits, then the distance
/// and the focus glide to the clamped target distance and the stand-in.
pub fn follow_from_orbit(orbit: &OrbitCamera, config: &FollowConfig) -> FollowCamera {
    clamp_follow(
        FollowCamera {
            yaw: orbit.yaw,
            pitch: orbit.pitch,
            distance: orbit.distance,
            target_distance: orbit.distance,
            focus: orbit.focus - camera_right(orbit.yaw) * config.shoulder_offset,
        },
        config,
    )
}

type CameraModeQuery<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Transform,
        &'static mut FreeCameraState,
        Option<&'static OrbitCamera>,
        Has<FollowCamera>,
    ),
    With<DebugCamera>,
>;

/// Tab cycles follow → free → orbit → follow.
pub fn toggle_mode(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    config: Res<CameraConfig>,
    city: Option<Res<City>>,
    mut cameras: CameraModeQuery,
) {
    if !keys.just_pressed(KeyCode::Tab) {
        return;
    }
    let half_ground = city.map_or(f32::MAX, |c| c.layout.ground_size / 2.0);
    for (entity, transform, mut state, orbit, following) in &mut cameras {
        if following {
            let (yaw, pitch) = yaw_pitch_from_rotation(transform.rotation);
            state.yaw = yaw;
            state.pitch = pitch;
            state.velocity = Vec3::ZERO;
            state.rotation_curve = None;
            state.enabled = true;
            commands.entity(entity).try_remove::<FollowCamera>();
            info!("camera: free");
        } else if let Some(orbit) = orbit {
            state.enabled = false;
            commands
                .entity(entity)
                .try_remove::<OrbitCamera>()
                .try_insert(follow_from_orbit(orbit, &config.follow));
            info!("camera: follow");
        } else {
            let focus = ground_focus(transform, config.orbit.fallback_focus_distance, half_ground);
            state.enabled = false;
            commands
                .entity(entity)
                .try_insert(orbit_from(transform, focus, &config.orbit));
            info!("camera: orbit around {focus}");
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "one system reads every orbit input and writes the camera"
)]
/// Orbit mode: RMB drag rotates, the wheel zooms, WASD pans the focus.
pub fn orbit_update(
    time: Res<Time<Real>>,
    keys: Res<ButtonInput<KeyCode>>,
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    pixels_per_line: Res<MouseScrollPixelsPerLine>,
    config: Res<CameraConfig>,
    city: Option<Res<City>>,
    mut cameras: Query<(&mut Transform, &mut OrbitCamera), With<DebugCamera>>,
) {
    let o = &config.orbit;
    let half_ground = city.map_or(f32::MAX, |c| c.layout.ground_size / 2.0);
    for (mut transform, mut orbit) in &mut cameras {
        if buttons.pressed(MouseButton::Right) {
            orbit.yaw -= motion.delta.x * o.rotate_sensitivity;
            orbit.pitch -= motion.delta.y * o.rotate_sensitivity;
        }
        let lines = scroll.to_lines(&pixels_per_line).delta.y;
        orbit.distance *= (-o.zoom_step * lines).exp();
        let mut pan = Vec2::ZERO;
        for (key, dir) in [
            (KeyCode::KeyW, Vec2::Y),
            (KeyCode::KeyS, Vec2::NEG_Y),
            (KeyCode::KeyD, Vec2::X),
            (KeyCode::KeyA, Vec2::NEG_X),
        ] {
            if keys.pressed(key) {
                pan += dir;
            }
        }
        if pan != Vec2::ZERO {
            let (sin, cos) = orbit.yaw.sin_cos();
            let forward = Vec3::new(-sin, 0.0, -cos);
            let right = Vec3::new(cos, 0.0, -sin);
            let step = o.pan_speed * orbit.distance * time.delta_secs();
            let delta = (forward * pan.y + right * pan.x).normalize() * step;
            orbit.focus.x = (orbit.focus.x + delta.x).clamp(-half_ground, half_ground);
            orbit.focus.z = (orbit.focus.z + delta.z).clamp(-half_ground, half_ground);
        }
        *orbit = clamp_orbit(*orbit, o);
        *transform = orbit_transform(&orbit);
    }
}

/// Follow mode, before the fixed loop: RMB drag turns the camera, the wheel sets the target
/// distance, WASD becomes the stand-in's intent relative to the camera yaw. Without a follow
/// camera the intent is idle.
#[expect(
    clippy::too_many_arguments,
    reason = "one system reads every follow input and writes the camera and the intent"
)]
pub fn follow_input(
    keys: Res<ButtonInput<KeyCode>>,
    buttons: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    pixels_per_line: Res<MouseScrollPixelsPerLine>,
    config: Res<CameraConfig>,
    mut intent: ResMut<StandInIntent>,
    mut cameras: Query<&mut FollowCamera, With<DebugCamera>>,
) {
    let f = &config.follow;
    let mut next = StandInIntent::default();
    for mut follow in &mut cameras {
        if buttons.pressed(MouseButton::Right) {
            follow.yaw -= motion.delta.x * f.rotate_sensitivity;
            follow.pitch -= motion.delta.y * f.rotate_sensitivity;
        }
        let lines = scroll.to_lines(&pixels_per_line).delta.y;
        follow.target_distance *= (-f.zoom_step * lines).exp();
        *follow = clamp_follow(*follow, f);
        let mut axis = Vec2::ZERO;
        for (key, dir) in [
            (KeyCode::KeyW, Vec2::Y),
            (KeyCode::KeyS, Vec2::NEG_Y),
            (KeyCode::KeyD, Vec2::X),
            (KeyCode::KeyA, Vec2::NEG_X),
        ] {
            if keys.pressed(key) {
                axis += dir;
            }
        }
        let held = |a: KeyCode, b: KeyCode| keys.pressed(a) || keys.pressed(b);
        next = StandInIntent {
            axis,
            yaw: follow.yaw,
            sprint: held(KeyCode::ShiftLeft, KeyCode::ShiftRight),
            up: keys.pressed(KeyCode::Space),
            down: held(KeyCode::ControlLeft, KeyCode::ControlRight),
            // Latched until a fixed tick takes it: a frame may run no tick.
            jump: intent.jump || keys.just_pressed(KeyCode::Space),
        };
    }
    intent.set_if_neq(next);
}

/// One smoothing step of the follow camera toward `target` (the stand-in's focus point) over
/// `dt` seconds: exponential decay, so the result does not depend on how `dt` is chunked.
pub fn follow_step(follow: &mut FollowCamera, target: Vec3, dt: f32, config: &FollowConfig) {
    let focus_a = 1.0 - (-config.focus_smoothing * dt).exp();
    let zoom_a = 1.0 - (-config.zoom_smoothing * dt).exp();
    follow.focus = follow.focus.lerp(target, focus_a);
    follow.distance += (follow.target_distance - follow.distance) * zoom_a;
}

/// Follow cameras; disjoint from the stand-in, whose pose `follow_update` reads.
type FollowCameraQuery<'w, 's> = Query<
    'w,
    's,
    (&'static mut Transform, &'static mut FollowCamera),
    (With<DebugCamera>, Without<StandIn>),
>;

/// Follow mode: the focus and distance chase the stand-in and the wheel target, the camera looks
/// over the shoulder from above the ground (`follow_transform`). Without a stand-in the focus stays.
pub fn follow_update(
    time: Res<Time<Real>>,
    config: Res<CameraConfig>,
    mut cameras: FollowCameraQuery,
    stand_ins: Query<&Transform, With<StandIn>>,
    proving: Option<Res<ProvingGroundConfig>>,
) {
    let f = &config.follow;
    // The focus rises with the stand-in's foot above the ground (jumps, flight, heaps). The pose is
    // the character's eased one (`PhysicsInterpolation`, windowed); `rest` is its resting height.
    let rest = proving.map_or(0.0, |p| p.stand_in.half_height + p.stand_in.radius);
    let target = stand_ins.iter().next().map(|t| {
        let lift = (t.translation.y - rest).max(0.0);
        Vec3::new(t.translation.x, f.focus_height + lift, t.translation.z)
    });
    for (mut transform, mut follow) in &mut cameras {
        let goal = target.unwrap_or(follow.focus);
        follow_step(&mut follow, goal, time.delta_secs(), f);
        *transform = follow_transform(&follow, f);
    }
}

/// Ground point (x, z) the camera looks at: the stand-in in follow mode, the orbit focus in orbit
/// mode, the view ray's ground hit in free mode.
pub fn camera_focus(
    transform: &Transform,
    orbit: Option<&OrbitCamera>,
    following: bool,
    stand_in: Option<Vec3>,
    fallback: f32,
    half_ground: f32,
) -> Vec2 {
    match (following, stand_in, orbit) {
        (true, Some(s), _) => s.xz(),
        (_, _, Some(o)) => o.focus.xz(),
        _ => ground_focus(transform, fallback, half_ground).xz(),
    }
}

/// B drops a batch of boxes above the camera focus, X clears them; G spawns the building at the
/// camera focus (plus `building.offset`), H clears it, K triggers its collapse. J hits the city:
/// a `DamageHit` `hit.reach` ahead of the focus along the horizontal camera forward, `hit.height`
/// above the ground, pushing along that forward.
#[expect(
    clippy::type_complexity,
    clippy::too_many_arguments,
    reason = "the camera query reads the mode components next to the pose; one writer per domain"
)]
pub fn proving_ground_keys(
    keys: Res<ButtonInput<KeyCode>>,
    config: Res<CameraConfig>,
    destruction: Res<DestructionConfig>,
    city: Option<Res<City>>,
    mut actions: MessageWriter<ProvingGroundAction>,
    mut building: MessageWriter<BuildingAction>,
    mut hits: MessageWriter<DamageHit>,
    cameras: Query<(&Transform, Option<&OrbitCamera>, Has<FollowCamera>), With<DebugCamera>>,
    stand_ins: Query<&Transform, (With<StandIn>, Without<DebugCamera>)>,
) {
    let half_ground = city.map_or(f32::MAX, |c| c.layout.ground_size / 2.0);
    let stand_in = stand_ins.iter().next().map(|t| t.translation);
    let fallback = config.orbit.fallback_focus_distance;
    let focuses = || {
        cameras.iter().map(move |(transform, orbit, following)| {
            camera_focus(transform, orbit, following, stand_in, fallback, half_ground)
        })
    };
    if keys.just_pressed(KeyCode::KeyB) {
        for center in focuses() {
            actions.write(ProvingGroundAction::Spawn {
                center,
                count: None,
            });
        }
    }
    if keys.just_pressed(KeyCode::KeyG) {
        for focus in focuses() {
            building.write(BuildingAction::Spawn { focus });
        }
    }
    if keys.just_pressed(KeyCode::KeyH) {
        building.write(BuildingAction::Clear);
        info!("proving ground: building clear");
    }
    if keys.just_pressed(KeyCode::KeyK) {
        building.write(BuildingAction::Collapse);
        info!("proving ground: building collapse trigger");
    }
    if keys.just_pressed(KeyCode::KeyX) {
        actions.write(ProvingGroundAction::Clear);
        info!("proving ground: clear");
    }
    if keys.just_pressed(KeyCode::KeyJ) {
        let hit = &destruction.hit;
        for ((transform, ..), focus) in cameras.iter().zip(focuses()) {
            let forward = transform.forward().xz().normalize_or_zero();
            let at = focus + forward * hit.reach;
            let center = Vec3::new(at.x, hit.height, at.y);
            hits.write(DamageHit {
                center,
                direction: Vec3::new(forward.x, 0.0, forward.y),
                radius: None,
            });
            info!("destruction: hit at {center}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AppMode;
    use crate::config::{ASSETS_ROOT, Cli, GameSetup};
    use crate::spider::GROUND_PLANE_Y;
    use std::path::Path;

    fn shipped_setup() -> GameSetup {
        GameSetup::load(AppMode::Headless, Path::new(ASSETS_ROOT), &Cli::default())
            .expect("GATE BROKEN: shipped config must load")
    }

    fn shipped_camera() -> CameraConfig {
        shipped_setup().camera
    }

    fn assert_looks_at(t: &Transform, focus: Vec3) {
        let to_focus = (focus - t.translation).normalize();
        assert!(
            to_focus.dot(*t.forward()) > 1.0 - 1e-5,
            "camera at {} does not look at {focus}",
            t.translation
        );
    }

    #[test]
    fn orbit_transform_keeps_distance_and_looks_at_focus() {
        let orbit = OrbitCamera {
            focus: Vec3::new(10.0, 0.0, -20.0),
            yaw: 0.7,
            pitch: -0.5,
            distance: 120.0,
        };
        let t = orbit_transform(&orbit);
        assert!((t.translation.distance(orbit.focus) - 120.0).abs() < 1e-3);
        assert_looks_at(&t, orbit.focus);
        let (yaw, pitch) = yaw_pitch_from_rotation(t.rotation);
        assert!((yaw - 0.7).abs() < 1e-5 && (pitch + 0.5).abs() < 1e-5);
    }

    #[test]
    fn orbit_from_round_trips_and_clamps_pitch() {
        let config = shipped_camera().orbit;
        let start = OrbitCamera {
            focus: Vec3::new(-50.0, 0.0, 30.0),
            yaw: -2.0,
            pitch: -0.6,
            distance: 300.0,
        };
        let back = orbit_from(&orbit_transform(&start), start.focus, &config);
        assert!((back.yaw - start.yaw).abs() < 1e-4, "{back:?}");
        assert!((back.pitch - start.pitch).abs() < 1e-4, "{back:?}");
        assert!((back.distance - start.distance).abs() < 1e-2, "{back:?}");

        // Looking up (pitch above max) is clamped to max_pitch.
        let up =
            Transform::from_xyz(0.0, 10.0, 0.0).looking_at(Vec3::new(0.0, 50.0, -100.0), Vec3::Y);
        let orbit = orbit_from(&up, Vec3::new(0.0, 50.0, -100.0), &config);
        assert_eq!(orbit.pitch, config.max_pitch_deg.to_radians());
        let below = Transform::from_xyz(0.0, 100.0, 0.001).looking_at(Vec3::ZERO, Vec3::Z);
        let orbit = orbit_from(&below, Vec3::ZERO, &config);
        assert_eq!(orbit.pitch, config.min_pitch_deg.to_radians());
        let far = orbit_from(&up, Vec3::new(0.0, 0.0, -1e6), &config);
        assert_eq!(far.distance, config.max_distance);
    }

    #[test]
    fn ground_focus_hits_plane_or_falls_back() {
        let down = Transform::from_xyz(0.0, 100.0, 100.0).looking_at(Vec3::ZERO, Vec3::Y);
        let hit = ground_focus(&down, 200.0, 1000.0);
        assert!(hit.distance(Vec3::ZERO) < 1e-3, "{hit}");

        // Horizon and sky views miss the plane: focus is `fallback` ahead.
        for target in [Vec3::new(0.0, 100.0, 0.0), Vec3::new(0.0, 150.0, 0.0)] {
            let t = Transform::from_xyz(0.0, 100.0, 100.0).looking_at(target, Vec3::Y);
            let f = ground_focus(&t, 200.0, 1000.0);
            let expected = t.translation + *t.forward() * 200.0;
            assert!(f.distance(expected) < 1e-3, "{f} vs {expected}");
        }

        // Clamped to the ground extent.
        let edge = ground_focus(&down, 200.0, 0.0);
        assert_eq!((edge.x, edge.z), (0.0, 0.0));
        let far =
            Transform::from_xyz(0.0, 1.0, 0.0).looking_at(Vec3::new(1000.0, 0.0, 0.0), Vec3::Y);
        let clamped = ground_focus(&far, 200.0, 50.0);
        assert_eq!(clamped.x, 50.0);
    }

    fn press_tab(app: &mut App) {
        press(app, KeyCode::Tab);
    }

    fn press(app: &mut App, key: KeyCode) {
        let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keys.press(key);
        app.update();
        let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
        keys.release(key);
        keys.clear();
    }

    /// `CameraModesPlugin` without a window: the input resources are inserted directly so a pressed
    /// key survives until `Update`.
    fn modes_app(config: &CameraConfig) -> App {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, TransformPlugin, CameraModesPlugin))
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<AccumulatedMouseMotion>()
            .init_resource::<AccumulatedMouseScroll>()
            .init_resource::<MouseScrollPixelsPerLine>()
            .init_resource::<StandInIntent>()
            .add_message::<ProvingGroundAction>()
            .add_message::<BuildingAction>()
            .add_message::<DamageHit>()
            .insert_resource(shipped_setup().destruction)
            .insert_resource(config.clone());
        app
    }

    /// Free → orbit → follow → free on a camera with `FreeCamera` state.
    #[test]
    fn tab_cycles_free_orbit_follow() {
        let config = shipped_camera();
        let mut app = modes_app(&config);
        let start =
            Transform::from_xyz(30.0, 150.0, 250.0).looking_at(Vec3::new(10.0, 0.0, -5.0), Vec3::Y);
        let camera = app
            .world_mut()
            .spawn((DebugCamera, start, FreeCamera::default()))
            .id();
        app.update();

        press_tab(&mut app);
        let world = app.world();
        let state = world
            .get::<FreeCameraState>(camera)
            .expect("free camera state");
        assert!(
            !state.enabled,
            "orbit mode must disable the free controller"
        );
        let orbit = *world
            .get::<OrbitCamera>(camera)
            .expect("orbit mode inserts OrbitCamera");
        let t = *world.get::<Transform>(camera).expect("transform");
        assert!(
            orbit.focus.distance(Vec3::new(10.0, 0.0, -5.0)) < 1e-2,
            "{orbit:?}"
        );
        assert_looks_at(&t, orbit.focus);
        assert!(
            t.translation.distance(start.translation) < 1e-2,
            "no jump on entering orbit"
        );

        // Orbit → follow: same yaw, pivot and distance; pitch clamped to the follow limits.
        press_tab(&mut app);
        let world = app.world();
        assert!(world.get::<OrbitCamera>(camera).is_none());
        let follow = *world
            .get::<FollowCamera>(camera)
            .expect("follow mode inserts FollowCamera");
        let state = world
            .get::<FreeCameraState>(camera)
            .expect("free camera state");
        assert!(!state.enabled, "follow mode keeps the free controller off");
        let f = &config.follow;
        assert_eq!(follow.yaw, orbit.yaw);
        assert_eq!(
            follow.pitch,
            orbit
                .pitch
                .clamp(f.min_pitch_deg.to_radians(), f.max_pitch_deg.to_radians())
        );
        assert_eq!(
            follow.target_distance,
            orbit.distance.clamp(f.min_distance, f.max_distance)
        );
        assert!(
            follow_pivot(&follow, f).distance(orbit.focus) < 1e-3,
            "{follow:?}"
        );

        // Leave some free-camera motion behind to prove the hand-off clears it.
        app.world_mut()
            .get_mut::<FreeCameraState>(camera)
            .expect("free camera state")
            .velocity = Vec3::ONE;
        press_tab(&mut app);
        let world = app.world();
        assert!(world.get::<FollowCamera>(camera).is_none());
        assert!(world.get::<OrbitCamera>(camera).is_none());
        let state = world
            .get::<FreeCameraState>(camera)
            .expect("free camera state");
        assert!(state.enabled);
        assert_eq!(state.velocity, Vec3::ZERO);
        assert!(state.rotation_curve.is_none());
        let t = world.get::<Transform>(camera).expect("transform");
        let rebuilt = Quat::from_euler(EulerRot::YXZ, state.yaw, state.pitch, 0.0);
        assert!(
            rebuilt.angle_between(t.rotation) < 1e-4,
            "free yaw/pitch must reproduce the follow rotation"
        );
    }

    /// One second of smoothing in 60 or 240 steps lands on the same focus and distance.
    #[test]
    fn follow_smoothing_is_frame_rate_independent() {
        let config = shipped_camera().follow;
        let start = FollowCamera {
            yaw: 0.3,
            pitch: -0.4,
            distance: 30.0,
            target_distance: 5.0,
            focus: Vec3::new(-20.0, 1.6, 40.0),
        };
        let target = Vec3::new(15.0, 1.6, -8.0);
        let run = |steps: u32| {
            let mut f = start;
            for _ in 0..steps {
                follow_step(&mut f, target, 1.0 / steps as f32, &config);
            }
            f
        };
        let (a, b) = (run(60), run(240));
        assert!(a.focus.distance(b.focus) < 1e-4, "{a:?} vs {b:?}");
        assert!((a.distance - b.distance).abs() < 1e-4, "{a:?} vs {b:?}");
        // And it actually moved toward the target.
        assert!(a.focus.distance(target) < start.focus.distance(target) * 0.01);
    }

    /// RMB drag up turns the follow camera up to `max_pitch_deg`, and `follow_update` places it
    /// above the ground there.
    #[test]
    fn follow_camera_looks_up_to_the_ron_maximum() {
        let config = shipped_camera();
        let f = &config.follow;
        assert!(
            f.max_pitch_deg > 0.0,
            "the shipped follow camera must look up"
        );
        let mut app = modes_app(&config);
        let follow = FollowCamera {
            yaw: 0.0,
            pitch: 0.0,
            distance: f.max_distance,
            target_distance: f.max_distance,
            focus: Vec3::new(0.0, GROUND_PLANE_Y + f.focus_height, 0.0),
        };
        let camera = app
            .world_mut()
            .spawn((DebugCamera, Transform::default(), follow))
            .id();
        app.world_mut()
            .resource_mut::<ButtonInput<MouseButton>>()
            .press(MouseButton::Right);
        app.world_mut()
            .resource_mut::<AccumulatedMouseMotion>()
            .delta = Vec2::new(0.0, -1e4);
        app.update();
        let world = app.world();
        let follow = *world.get::<FollowCamera>(camera).expect("follow camera");
        assert_eq!(follow.pitch, f.max_pitch_deg.to_radians());
        let t = world.get::<Transform>(camera).expect("transform");
        assert!(
            t.translation.y >= GROUND_PLANE_Y + f.ground_clearance - 1e-4,
            "camera at {} is below the clearance",
            t.translation
        );
        assert_looks_at(t, follow_pivot(&follow, f));
    }

    #[test]
    fn follow_input_writes_intent_only_in_follow_mode() {
        let config = shipped_camera();
        let mut app = modes_app(&config);
        let follow = FollowCamera {
            yaw: 0.8,
            pitch: -0.3,
            distance: 9.0,
            target_distance: 9.0,
            focus: Vec3::ZERO,
        };
        let camera = app
            .world_mut()
            .spawn((DebugCamera, Transform::default(), follow))
            .id();
        let hold = |app: &mut App, keys: &[KeyCode]| {
            let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            input.reset_all();
            for &k in keys {
                input.press(k);
            }
            app.update();
            *app.world().resource::<StandInIntent>()
        };
        assert_eq!(
            hold(&mut app, &[KeyCode::KeyW, KeyCode::KeyD]),
            StandInIntent {
                axis: Vec2::new(1.0, 1.0),
                yaw: 0.8,
                ..default()
            }
        );
        assert_eq!(
            hold(&mut app, &[]),
            StandInIntent {
                axis: Vec2::ZERO,
                yaw: 0.8,
                ..default()
            }
        );
        app.world_mut().entity_mut(camera).remove::<FollowCamera>();
        assert_eq!(
            hold(&mut app, &[KeyCode::KeyW]),
            StandInIntent::default(),
            "without a follow camera WASD does not move the stand-in"
        );
    }

    #[test]
    fn camera_focus_follows_the_mode() {
        let t = Transform::from_xyz(0.0, 100.0, 100.0).looking_at(Vec3::ZERO, Vec3::Y);
        let stand_in = Some(Vec3::new(4.0, 1.3, -6.0));
        let orbit = OrbitCamera {
            focus: Vec3::new(-7.0, 0.0, 9.0),
            yaw: 0.0,
            pitch: -0.5,
            distance: 50.0,
        };
        assert_eq!(
            camera_focus(&t, None, true, stand_in, 200.0, 1000.0),
            Vec2::new(4.0, -6.0)
        );
        assert_eq!(
            camera_focus(&t, Some(&orbit), false, stand_in, 200.0, 1000.0),
            Vec2::new(-7.0, 9.0)
        );
        let free = camera_focus(&t, None, false, stand_in, 200.0, 1000.0);
        assert!(free.length() < 1e-3, "{free}");
    }

    #[test]
    fn keys_request_spawn_clear_and_hit() {
        let config = shipped_camera();
        let mut app = modes_app(&config);
        let orbit = OrbitCamera {
            focus: Vec3::new(-7.0, 0.0, 9.0),
            yaw: 0.0,
            pitch: -0.5,
            distance: 50.0,
        };
        app.world_mut().spawn((
            DebugCamera,
            orbit_transform(&orbit),
            orbit,
            FreeCamera::default(),
        ));
        app.update();
        press(&mut app, KeyCode::KeyB);
        press(&mut app, KeyCode::KeyX);
        let messages = app.world().resource::<Messages<ProvingGroundAction>>();
        let mut cursor = messages.get_cursor();
        let sent: Vec<String> = cursor.read(messages).map(|a| format!("{a:?}")).collect();
        assert_eq!(
            sent,
            vec![
                format!(
                    "{:?}",
                    ProvingGroundAction::Spawn {
                        center: Vec2::new(-7.0, 9.0),
                        count: None
                    }
                ),
                format!("{:?}", ProvingGroundAction::Clear),
            ]
        );
        press(&mut app, KeyCode::KeyG);
        press(&mut app, KeyCode::KeyH);
        press(&mut app, KeyCode::KeyK);
        let messages = app.world().resource::<Messages<BuildingAction>>();
        let mut cursor = messages.get_cursor();
        let sent: Vec<BuildingAction> = cursor.read(messages).copied().collect();
        assert_eq!(
            sent,
            vec![
                BuildingAction::Spawn {
                    focus: Vec2::new(-7.0, 9.0)
                },
                BuildingAction::Clear,
                BuildingAction::Collapse,
            ]
        );
        press(&mut app, KeyCode::KeyJ);
        let hit = shipped_setup().destruction.hit;
        let forward = orbit_transform(&orbit).forward().xz().normalize();
        assert!(forward.length() > 0.99, "the orbit camera looks sideways");
        let at = Vec2::new(-7.0, 9.0) + forward * hit.reach;
        let messages = app.world().resource::<Messages<DamageHit>>();
        let mut cursor = messages.get_cursor();
        let sent: Vec<DamageHit> = cursor.read(messages).copied().collect();
        assert_eq!(
            sent,
            vec![DamageHit {
                center: Vec3::new(at.x, hit.height, at.y),
                direction: Vec3::new(forward.x, 0.0, forward.y),
                radius: None,
            }]
        );
    }
}
