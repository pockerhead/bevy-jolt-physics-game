//! Pose of the follow camera: over the stand-in's shoulder and never below the ground.
//!
//! The camera looks at the pivot, the focus moved `shoulder_offset` along the camera's horizontal
//! right, from the orbit distance; looking up shortens that distance so the camera stays
//! `ground_clearance` above the ground plane. The screen centre is the ray through the pivot.

use super::{FollowCamera, OrbitCamera, orbit_transform};
use crate::config::FollowConfig;
use crate::spider::GROUND_PLANE_Y;
use bevy::prelude::*;

/// Horizontal right of a camera with this yaw (YXZ order, no roll).
pub fn camera_right(yaw: f32) -> Vec3 {
    let (sin, cos) = yaw.sin_cos();
    Vec3::new(cos, 0.0, -sin)
}

/// The point the follow camera looks at: the focus moved `shoulder_offset` to the camera's right.
pub fn follow_pivot(follow: &FollowCamera, config: &FollowConfig) -> Vec3 {
    follow.focus + camera_right(follow.yaw) * config.shoulder_offset
}

/// Camera transform of a follow state: an orbit around the pivot, with the distance shortened
/// along the view ray so the camera stays `ground_clearance` above the ground plane.
pub fn follow_transform(follow: &FollowCamera, config: &FollowConfig) -> Transform {
    let mut orbit = follow.orbit();
    orbit.focus = follow_pivot(follow, config);
    orbit.distance = ground_safe_distance(&orbit, config.ground_clearance);
    orbit_transform(&orbit)
}

/// The orbit distance, capped so the camera stays `clearance` above the ground plane. The camera
/// height is `focus.y - sin(pitch) * distance`, so only a pitch above the horizon needs the cap.
fn ground_safe_distance(orbit: &OrbitCamera, clearance: f32) -> f32 {
    let drop_per_meter = orbit.pitch.sin();
    if drop_per_meter <= 0.0 {
        return orbit.distance;
    }
    let headroom = orbit.focus.y - GROUND_PLANE_Y - clearance;
    orbit.distance.min((headroom / drop_per_meter).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::CameraConfig;
    use crate::config::tests::shipped;

    fn shipped_follow() -> FollowConfig {
        shipped::<CameraConfig>("game/camera.ron").follow
    }

    /// Distance from `point` to the camera's view ray (the screen centre).
    fn off_centre(pose: &Transform, point: Vec3) -> f32 {
        (point - pose.translation).cross(*pose.forward()).length()
    }

    /// Over the whole pitch range the loader accepts and every zoom, with the shipped shoulder
    /// offset and a larger one on either side, the follow camera stays `ground_clearance` above
    /// the ground, keeps the pivot in the screen centre and never moves away from it; looking down
    /// or level keeps the zoom distance as is.
    #[test]
    fn follow_camera_stays_above_ground_at_any_pitch_and_zoom() {
        let shipped = shipped_follow();
        assert!(
            shipped.shoulder_offset != 0.0,
            "the shipped follow camera must sit over the shoulder"
        );
        let floor = GROUND_PLANE_Y + shipped.ground_clearance;
        let mut checked = 0;
        for shoulder_offset in [shipped.shoulder_offset, 3.0, -3.0] {
            let config = FollowConfig {
                shoulder_offset,
                ..shipped.clone()
            };
            for focus_y in [config.focus_height, 1.0] {
                let focus = Vec3::new(12.0, GROUND_PLANE_Y + focus_y, -30.0);
                for pitch_deg in -89..=89 {
                    let pitch = (pitch_deg as f32).to_radians();
                    for step in 0..=40 {
                        let t = step as f32 / 40.0;
                        let distance =
                            config.min_distance + (config.max_distance - config.min_distance) * t;
                        let follow = FollowCamera {
                            yaw: 0.37 * step as f32,
                            pitch,
                            distance,
                            target_distance: distance,
                            focus,
                        };
                        let pose = follow_transform(&follow, &config);
                        let pivot = follow_pivot(&follow, &config);
                        let height = pose.translation.y;
                        assert!(
                            height >= floor - 1e-4,
                            "offset {shoulder_offset}, pitch {pitch_deg}°, distance {distance}: camera at y = {height} is below {floor}"
                        );
                        let shown = pose.translation.distance(pivot);
                        assert!(
                            shown <= distance + 1e-3,
                            "pitch {pitch_deg}°: {shown} > {distance}"
                        );
                        if pitch_deg <= 0 {
                            assert!(
                                (shown - distance).abs() < 1e-3,
                                "pitch {pitch_deg}°: zoom changed"
                            );
                        } else {
                            // The cap is tight: the camera keeps the zoom distance or sits on the floor.
                            assert!(
                                (shown - distance).abs() < 1e-3 || (height - floor).abs() < 1e-3,
                                "pitch {pitch_deg}°, distance {distance}: shown {shown} at y = {height}, floor {floor}: shortened too much"
                            );
                        }
                        assert!(
                            off_centre(&pose, pivot) < 1e-3,
                            "pitch {pitch_deg}°: the pivot is off the screen centre"
                        );
                        checked += 1;
                    }
                }
            }
        }
        assert_eq!(checked, 3 * 2 * 179 * 41);
    }

    /// The pivot is `shoulder_offset` to the camera's right of the focus, at the focus height:
    /// the stand-in sits that far left of the screen centre.
    #[test]
    fn pivot_is_over_the_right_shoulder() {
        let config = shipped_follow();
        for yaw in [0.0_f32, 0.9, -2.4] {
            let follow = FollowCamera {
                yaw,
                pitch: -0.3,
                distance: config.start_distance,
                target_distance: config.start_distance,
                focus: Vec3::new(4.0, GROUND_PLANE_Y + config.focus_height, -7.0),
            };
            let pose = follow_transform(&follow, &config);
            let pivot = follow_pivot(&follow, &config);
            assert_eq!(pivot.y, follow.focus.y);
            let to_pivot = pivot - follow.focus;
            assert!(
                (to_pivot.dot(*pose.right()) - config.shoulder_offset).abs() < 1e-4,
                "yaw {yaw}: {to_pivot} is not {} along {}",
                config.shoulder_offset,
                pose.right()
            );
            assert!(
                (off_centre(&pose, follow.focus) - config.shoulder_offset.abs()).abs() < 1e-3,
                "yaw {yaw}: the stand-in is not off the screen centre by the offset"
            );
        }
    }
}
