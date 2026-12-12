//! Spider look (windowed only): 26 rigid low-poly parts per spider (2 body boxes and 3 tapered
//! segments per leg), posed every frame from the solved gait. Consumes spider state; owns no
//! gameplay data.
//!
//! Rigid parts were chosen over skinning and over rebuilding a mesh per frame. The bones are rigid
//! and the segments are boxes, so no vertex blends between bones: skinning would add joints,
//! inverse bind poses and a skinning pass for the same picture, and a per-frame rebuild would
//! re-upload vertex buffers. Each part's mesh is built once from the rig's lengths and radii; only
//! part `Transform`s change. Bevy computes each part's `Aabb`, so the parts are frustum-culled.

use super::mesh::{body_box, tapered_box};
use super::{Spider, SpiderGait, SpiderRigData, body_transform};
use crate::building_mesh::BuildingMeshSystems;
use crate::camera::{CameraModeSystems, DebugCamera};
use crate::config::RenderConfig;
use crate::proving_ground::StandIn;
use bevy::prelude::*;
use std::time::{Duration, Instant};

/// Below this squared length a segment counts as parallel to the body's up axis (numeric law, far
/// above f32 rounding of a unit cross product).
const PARALLEL_EPS_SQ: f32 = 1e-12;

pub struct SpiderLookPlugin;

/// `Update`: parts are spawned, then posed in the same frame.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SpiderLookSystems;

/// Frames the parts were posed and the wall time of the last pose. Measurement only.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct SpiderLookDiagnostics {
    pub pose_updates: u64,
    pub last_pose_update: Duration,
}

/// One rigid part: `leg: None` is a body segment (0 cephalothorax, 1 abdomen), otherwise leg
/// `leg`'s segment 0 femur, 1 tibia, 2 tarsus.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpiderPart {
    pub leg: Option<u8>,
    pub segment: u8,
}

impl Plugin for SpiderLookPlugin {
    fn build(&self, app: &mut App) {
        // Asset writers land after the building meshes; the part poses after the camera modes,
        // whose `Transform` accesses the part query's filter keeps disjoint anyway.
        app.init_resource::<SpiderLookDiagnostics>().add_systems(
            Update,
            (dress_spiders, pose_spider_parts)
                .chain()
                .in_set(SpiderLookSystems)
                .after(BuildingMeshSystems::Land)
                .after(CameraModeSystems),
        );
    }
}

/// Spawns the parts of every new spider as its children, one material per call. Nothing despawns
/// spiders in S6, so a part cannot outlive its root in the same command flush.
pub fn dress_spiders(
    mut commands: Commands,
    spiders: Query<(Entity, &SpiderRigData), Added<Spider>>,
    render: Res<RenderConfig>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    if spiders.is_empty() {
        return;
    }
    let (r, g, b) = render.palette.spider;
    let material = materials.add(StandardMaterial {
        base_color: Color::srgb(r, g, b),
        ..default()
    });
    for (root, rig) in &spiders {
        let rig = &rig.0;
        for (segment, body) in (0u8..).zip(&rig.body) {
            commands.spawn((
                SpiderPart { leg: None, segment },
                Mesh3d(meshes.add(body_box(body.half_extents))),
                MeshMaterial3d(material.clone()),
                Transform::from_translation(body.center),
                Visibility::default(),
                ChildOf(root),
            ));
        }
        for (leg, l) in (0u8..).zip(&rig.legs) {
            for segment in 0..3usize {
                let tip = l.radii.get(segment + 1).copied().unwrap_or(0.0);
                commands.spawn((
                    SpiderPart {
                        leg: Some(leg),
                        segment: segment as u8,
                    },
                    Mesh3d(meshes.add(tapered_box(l.lengths[segment], l.radii[segment], tip))),
                    MeshMaterial3d(material.clone()),
                    Transform::default(),
                    Visibility::default(),
                    ChildOf(root),
                ));
            }
        }
    }
}

/// Rotation that takes local +Y to `a → b`, with local +X normal to the plane of the segment and
/// the body's `up` (the leg's bend plane), so the part does not spin about its axis.
pub fn segment_rotation(a: Vec3, b: Vec3, up: Vec3) -> Quat {
    let y = (b - a).normalize_or_zero();
    if y == Vec3::ZERO {
        return Quat::IDENTITY;
    }
    let side = y.cross(up);
    if side.length_squared() < PARALLEL_EPS_SQ {
        return Quat::from_rotation_arc(Vec3::Y, y);
    }
    let x = side.normalize();
    Quat::from_mat3(&Mat3::from_cols(x, y, x.cross(y)))
}

/// Poses every leg part from its spider's solved joints. The root pose comes from
/// `body_transform(&gait.body)`, not from the root's `Transform`, so the system has a single
/// `Transform` query. Its filter keeps it disjoint from the camera modes (`With<DebugCamera>`),
/// `proving_ground_keys` and `sample_frames` (`With<StandIn>`).
#[expect(
    clippy::type_complexity,
    reason = "the part query names the markers that keep it disjoint"
)]
pub fn pose_spider_parts(
    mut parts: Query<
        (&mut Transform, &SpiderPart, &ChildOf),
        (Without<DebugCamera>, Without<StandIn>),
    >,
    spiders: Query<&SpiderGait, With<Spider>>,
    mut diagnostics: ResMut<SpiderLookDiagnostics>,
) {
    if parts.is_empty() {
        return;
    }
    let started = Instant::now();
    for (mut transform, part, child_of) in &mut parts {
        let Some(leg) = part.leg else {
            continue;
        };
        let Ok(gait) = spiders.get(child_of.parent()) else {
            continue;
        };
        let root = body_transform(&gait.0.body);
        let pose = &gait.0.legs[usize::from(leg)].pose;
        let joints = [pose.hip, pose.knee, pose.ankle, pose.foot];
        let s = usize::from(part.segment);
        let (a, b) = (joints[s], joints[s + 1]);
        let world_rotation = segment_rotation(a, b, root.rotation * Vec3::Y);
        let inverse = root.rotation.inverse();
        *transform = Transform::from_translation(inverse * (a - root.translation))
            .with_rotation(inverse * world_rotation);
    }
    diagnostics.pose_updates += 1;
    diagnostics.last_pose_update = started.elapsed();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_rotation_maps_up_to_the_segment_and_keeps_x_in_the_ground_plane() {
        let up = Vec3::Y;
        for (a, b) in [
            (Vec3::ZERO, Vec3::new(3.0, 2.0, -1.0)),
            (Vec3::new(1.0, 5.0, 1.0), Vec3::new(1.0, 0.0, 4.0)),
            (Vec3::ZERO, Vec3::new(0.0, -2.0, 0.0)),
        ] {
            let q = segment_rotation(a, b, up);
            let dir = (b - a).normalize();
            assert!((q * Vec3::Y - dir).length() < 1e-5, "{a} -> {b}");
            assert!((q.length() - 1.0).abs() < 1e-5);
            if dir.cross(up).length() > 1e-3 {
                assert!((q * Vec3::X).dot(up).abs() < 1e-5, "{a} -> {b}: rolled");
            }
        }
        assert_eq!(segment_rotation(Vec3::ONE, Vec3::ONE, up), Quat::IDENTITY);
    }
}
