//! Throw and laser input (windowed only). F throws one proving-ground ball from the camera along
//! the view (`ThrowRequest`); LMB held fires the eye laser along the screen centre (`LaserAim`). The ball starts on the screen centre `throw.spawn_ahead` m past the follow
//! camera's pivot at the distance the camera shows (shortened when looking up), or past the camera
//! itself in the other modes; a start that would put the ball bottom lower than
//! `throw.ground_clearance` above the ground is lifted. RMB (camera look) does not throw and does
//! not block a throw; neither F nor LMB acts while the pointer is over a UI node (a screen, a
//! button, the HUD).

use crate::camera::{CameraModeSystems, DebugCamera, FollowCamera};
use crate::proving_ground::laser::LaserAim;
use crate::proving_ground::{ProvingGroundConfig, ProvingGroundSystems, ThrowRequest};
use crate::spider::GROUND_PLANE_Y;
use bevy::picking::hover::HoverMap;
use bevy::picking::pointer::PointerId;
use bevy::prelude::*;

pub struct ThrowInputPlugin;

impl Plugin for ThrowInputPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            Update,
            (throw_input, laser_input)
                .in_set(ProvingGroundSystems::Requests)
                .after(CameraModeSystems),
        );
    }
}

fn over_ui(hover: Option<&HoverMap>, nodes: &Query<(), With<Node>>) -> bool {
    hover
        .and_then(|h| h.get(&PointerId::Mouse))
        .is_some_and(|hits| hits.keys().any(|e| nodes.contains(*e)))
}

/// Writes one `ThrowRequest` per debug camera on an F press while the pointer is not over a UI
/// node.
pub fn throw_input(
    keys: Res<ButtonInput<KeyCode>>,
    hover: Option<Res<HoverMap>>,
    nodes: Query<(), With<Node>>,
    config: Res<ProvingGroundConfig>,
    cameras: Query<(&Transform, Option<&FollowCamera>), With<DebugCamera>>,
    mut requests: MessageWriter<ThrowRequest>,
) {
    if !keys.just_pressed(KeyCode::KeyF) || over_ui(hover.as_deref(), &nodes) {
        return;
    }
    let throw = &config.throw;
    for (transform, follow) in &cameras {
        let forward = transform.forward().as_vec3();
        // The pivot is the focus moved along the camera's right, so both lie at the same depth on
        // the view: the camera's real distance to the pivot, after the ground clamp.
        let pivot_depth = follow.map_or(0.0, |f| (f.focus - transform.translation).dot(forward));
        let mut origin = transform.translation + forward * (pivot_depth + throw.spawn_ahead);
        let lowest = GROUND_PLANE_Y + throw.ground_clearance + throw.radius;
        origin.y = origin.y.max(lowest);
        requests.write(ThrowRequest {
            origin,
            direction: forward,
        });
    }
}

/// The laser fires while LMB is held off the UI, along the centre ray of the first debug camera.
pub fn laser_input(
    buttons: Res<ButtonInput<MouseButton>>,
    hover: Option<Res<HoverMap>>,
    nodes: Query<(), With<Node>>,
    cameras: Query<&Transform, With<DebugCamera>>,
    mut aim: ResMut<LaserAim>,
) {
    let held = buttons.pressed(MouseButton::Left) && !over_ui(hover.as_deref(), &nodes);
    let next = match cameras.iter().next() {
        Some(t) if held => LaserAim {
            on: true,
            origin: t.translation,
            direction: t.forward().as_vec3(),
        },
        _ => LaserAim::default(),
    };
    aim.set_if_neq(next);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::{follow_pivot, follow_transform};
    use crate::config::CameraConfig;
    use crate::config::tests::shipped;
    use bevy::picking::backend::HitData;

    fn input_app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_message::<ThrowRequest>()
            .insert_resource(shipped::<ProvingGroundConfig>("game/proving_ground.ron"))
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<HoverMap>()
            .add_systems(Update, throw_input);
        app
    }

    fn requests_after(app: &mut App, keys: &[KeyCode], press: &[MouseButton]) -> Vec<ThrowRequest> {
        {
            let mut buttons = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            buttons.reset_all();
            for b in press {
                buttons.press(*b);
            }
            let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            input.reset_all();
            for k in keys {
                input.press(*k);
            }
        }
        app.update();
        let messages = app.world().resource::<Messages<ThrowRequest>>();
        messages.iter_current_update_messages().copied().collect()
    }

    fn follow(distance: f32) -> FollowCamera {
        FollowCamera {
            yaw: 0.0,
            pitch: 0.0,
            distance,
            target_distance: distance,
            focus: Vec3::ZERO,
        }
    }

    #[test]
    fn f_throws_along_the_view_from_past_the_focus() {
        let mut app = input_app();
        let camera = Transform::from_xyz(1.0, 5.0, 2.0).looking_to(Vec3::X, Vec3::Y);
        let follow = FollowCamera {
            focus: Vec3::new(11.0, 5.0, 2.0),
            ..follow(10.0)
        };
        app.world_mut().spawn((DebugCamera, camera, follow));
        let ahead = app
            .world()
            .resource::<ProvingGroundConfig>()
            .throw
            .spawn_ahead;
        let sent = requests_after(&mut app, &[KeyCode::KeyF], &[]);
        assert_eq!(sent.len(), 1, "{sent:?}");
        assert!((sent[0].direction - Vec3::X).length() < 1e-5, "{sent:?}");
        let origin = Vec3::new(1.0 + 10.0 + ahead, 5.0, 2.0);
        assert!((sent[0].origin - origin).length() < 1e-4, "{sent:?}");
    }

    fn throw_from(follow: FollowCamera, pose: Transform) -> ThrowRequest {
        let mut app = input_app();
        app.world_mut().spawn((DebugCamera, pose, follow));
        let sent = requests_after(&mut app, &[KeyCode::KeyF], &[]);
        assert_eq!(sent.len(), 1, "{sent:?}");
        sent[0]
    }

    /// Over the shoulder the stand-in is off the screen centre; the throw still goes along the
    /// view and starts on the centre ray `spawn_ahead` past the pivot at the distance the camera
    /// shows, also when looking up has shortened it.
    #[test]
    fn over_the_shoulder_throw_follows_the_view_centre() {
        let config = shipped::<CameraConfig>("game/camera.ron").follow;
        assert!(
            config.shoulder_offset != 0.0,
            "GATE BROKEN: no shoulder offset"
        );
        let ahead = shipped::<ProvingGroundConfig>("game/proving_ground.ron")
            .throw
            .spawn_ahead;
        let mut clamped = 0;
        for (yaw, pitch) in [(0.0, -0.1), (1.1, 0.0), (-2.3, 0.5), (0.4, 1.0)] {
            for distance in [
                config.min_distance,
                config.start_distance,
                config.max_distance,
            ] {
                let follow = FollowCamera {
                    yaw,
                    pitch,
                    focus: Vec3::new(3.0, config.focus_height, -4.0),
                    ..follow(distance)
                };
                let pose = follow_transform(&follow, &config);
                let sent = throw_from(follow, pose);
                let forward = pose.forward().as_vec3();
                assert!((sent.direction - forward).length() < 1e-5, "{sent:?}");
                let pivot = follow_pivot(&follow, &config);
                let shown = pose.translation.distance(pivot);
                if shown < distance - 1e-3 {
                    clamped += 1;
                }
                let expected = pose.translation + forward * (shown + ahead);
                assert!(
                    sent.origin.distance(expected) < 1e-3,
                    "yaw {yaw}, pitch {pitch}, distance {distance}: the throw starts at {}                      instead of {expected}, {ahead} m past the pivot shown {shown} m away",
                    sent.origin
                );
                let stand_in_off = (follow.focus - pose.translation).cross(forward).length();
                assert!(
                    (stand_in_off - config.shoulder_offset.abs()).abs() < 1e-3,
                    "the stand-in is not off the centre by the offset: {stand_in_off}"
                );
            }
        }
        assert!(
            clamped >= 4,
            "GATE BROKEN: {clamped} poses shortened by the ground clamp"
        );
    }

    /// Over the follow pitch range and zoom, and from a free camera near the ground, the thrown ball
    /// never starts with its bottom lower than `throw.ground_clearance` above the ground; a start
    /// that is high enough stays on the centre ray, a lifted one sits on that floor.
    #[test]
    fn thrown_box_never_starts_below_the_ground() {
        let config = shipped::<CameraConfig>("game/camera.ron").follow;
        let throw = shipped::<ProvingGroundConfig>("game/proving_ground.ron").throw;
        let floor = GROUND_PLANE_Y + throw.ground_clearance;
        let mut lifted = 0;
        let mut checked = 0;
        let mut check = |follow: Option<FollowCamera>, pose: Transform| {
            let mut app = input_app();
            match follow {
                Some(f) => app.world_mut().spawn((DebugCamera, pose, f)),
                None => app.world_mut().spawn((DebugCamera, pose)),
            };
            let sent = requests_after(&mut app, &[KeyCode::KeyF], &[]);
            assert_eq!(sent.len(), 1, "{sent:?}");
            let sent = sent[0];
            let forward = pose.forward().as_vec3();
            let depth = follow.map_or(0.0, |f| (f.focus - pose.translation).dot(forward));
            let on_ray = pose.translation + forward * (depth + throw.spawn_ahead);
            let bottom = sent.origin.y - throw.radius;
            assert!(
                bottom >= floor - 1e-3,
                "{pose:?}: the ball bottom starts at y = {bottom}, below {floor}"
            );
            if sent.origin.distance(on_ray) > 1e-4 {
                lifted += 1;
                assert!(
                    (bottom - floor).abs() < 1e-3 && sent.origin.xz() == on_ray.xz(),
                    "{pose:?}: lifted to {} with the bottom at {bottom}, not onto {floor}",
                    sent.origin
                );
            }
            checked += 1;
        };
        let (lo, hi) = (
            config.min_pitch_deg.round() as i32,
            config.max_pitch_deg.round() as i32,
        );
        for pitch_deg in (lo..=hi).step_by(5) {
            for distance in [
                config.min_distance,
                config.start_distance,
                config.max_distance,
            ] {
                let follow = FollowCamera {
                    yaw: 0.3 * pitch_deg as f32,
                    pitch: (pitch_deg as f32).to_radians(),
                    focus: Vec3::new(3.0, GROUND_PLANE_Y + config.focus_height, -4.0),
                    ..follow(distance)
                };
                check(Some(follow), follow_transform(&follow, &config));
            }
        }
        for pitch_deg in [-89.0_f32, -45.0, 0.0] {
            let pose = Transform::from_xyz(0.0, GROUND_PLANE_Y + 0.5, 0.0).looking_to(
                Quat::from_rotation_x(pitch_deg.to_radians()) * Vec3::NEG_Z,
                Vec3::Y,
            );
            check(None, pose);
        }
        assert!(
            lifted > 0,
            "GATE BROKEN: no start was low enough to be lifted"
        );
        assert!(checked > lifted, "GATE BROKEN: every start was lifted");
    }

    #[test]
    fn f_over_a_ui_node_does_not_throw() {
        let mut app = input_app();
        app.world_mut().spawn((DebugCamera, Transform::default()));
        let camera = app.world_mut().spawn_empty().id();
        let node = app.world_mut().spawn(Node::default()).id();
        let hit = HitData::new(camera, 0.0, None, None);
        app.world_mut()
            .resource_mut::<HoverMap>()
            .entry(PointerId::Mouse)
            .or_default()
            .insert(node, hit);
        assert!(requests_after(&mut app, &[KeyCode::KeyF], &[]).is_empty());
    }

    #[test]
    fn rmb_alone_does_not_throw_and_does_not_block_f() {
        let mut app = input_app();
        app.world_mut().spawn((DebugCamera, Transform::default()));
        assert!(requests_after(&mut app, &[], &[MouseButton::Right]).is_empty());
        let sent = requests_after(&mut app, &[KeyCode::KeyF], &[MouseButton::Right]);
        assert_eq!(sent.len(), 1, "{sent:?}");
    }
}
