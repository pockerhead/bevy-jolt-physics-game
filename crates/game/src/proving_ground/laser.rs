//! The eye laser. While `LaserAim::on` (LMB held in the windowed game), every fixed tick a beam
//! leaves the stand-in's eyes (`laser.eye_height` above the capsule centre) toward the point under
//! the screen centre: the first hit of the aim ray (static, moving and debris bodies, at most
//! `laser.range` m), or the end of that ray. The beam stops at the first static or moving body on
//! its way; when that is a building block it takes `laser.impulse` N·s at the hit point along the
//! beam (`DirectHit`, model D). A block that breaks loose leaves the building, so a held beam
//! burns through, block after block. Debris does not stop the beam.
//!
//! The eyes are on the stand-in's pose before this tick's move: the character moves later in the
//! tick (`PhysicsSystems::Characters`), so the beam starts one tick behind the hero.
//!
//! `LaserBeam` is what the look draws; it is state of this tick, not gameplay data.

use super::{ProvingGroundConfig, StandIn};
use crate::destruction::CompoundBlock;
use crate::destruction::stress::DirectHit;
use crate::layers::{BUILDING, DEBRIS, MOVING, STATIC};
use bevy::prelude::*;
use oxijolt_bevy::{SpatialQuery, SpatialQueryFilter};

/// The aim of the laser: on or off, and the aim ray (the camera's centre ray).
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct LaserAim {
    pub on: bool,
    pub origin: Vec3,
    pub direction: Vec3,
}

/// The beam of the last fixed tick: from the eyes to its end, and whether it burns a block there.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct LaserBeam {
    pub on: bool,
    pub from: Vec3,
    pub to: Vec3,
    pub burning: bool,
}

/// See the module docs (`FixedUpdate`, after the stand-in's velocity is written).
pub fn fire_laser(
    aim: Res<LaserAim>,
    config: Res<ProvingGroundConfig>,
    space: SpatialQuery,
    stand_ins: Query<(Entity, &Transform), With<StandIn>>,
    blocks: Query<(), With<CompoundBlock>>,
    mut hits: MessageWriter<DirectHit>,
    mut beam: ResMut<LaserBeam>,
) {
    let l = &config.laser;
    let direction = aim.direction.normalize_or_zero();
    let Some((hero, transform)) = stand_ins.iter().next() else {
        beam.set_if_neq(LaserBeam::default());
        return;
    };
    let Ok(aim_dir) = Dir3::new(direction) else {
        beam.set_if_neq(LaserBeam::default());
        return;
    };
    if !aim.on || !aim.origin.is_finite() {
        beam.set_if_neq(LaserBeam::default());
        return;
    }
    let eye = transform.translation + Vec3::Y * l.eye_height;
    let all = [STATIC, BUILDING, MOVING, DEBRIS];
    let target = space
        .cast_ray(
            aim.origin,
            aim_dir,
            l.range,
            SpatialQueryFilter::new().with_layers(&all),
        )
        .ok()
        .flatten()
        .map_or(aim.origin + direction * l.range, |h| h.point);
    let Ok(beam_dir) = Dir3::new(target - eye) else {
        beam.set_if_neq(LaserBeam::default());
        return;
    };
    let solid = [STATIC, BUILDING, MOVING];
    let me = [hero];
    let filter = SpatialQueryFilter::new().with_layers(&solid).excluding(&me);
    let hit = space
        .cast_ray(eye, beam_dir, l.range, filter)
        .ok()
        .flatten();
    let (to, burning) = match hit {
        Some(h) => {
            let block = blocks.contains(h.collider);
            if block {
                hits.write(DirectHit {
                    collider: h.collider,
                    point: h.point,
                    direction: beam_dir.as_vec3(),
                    impulse: l.impulse,
                    impactor: hero,
                });
            }
            (h.point, block)
        }
        None => (eye + beam_dir.as_vec3() * l.range, false),
    };
    beam.set_if_neq(LaserBeam {
        on: true,
        from: eye,
        to,
        burning,
    });
}

/// The beam mesh, the hot spot and its light (windowed only).
#[derive(Component, Clone, Copy, Debug)]
pub struct BeamLook;

#[derive(Component, Clone, Copy, Debug)]
pub struct HotSpotLook;

/// Spawns the hidden beam and hot spot once.
pub fn spawn_laser_look(
    mut commands: Commands,
    config: Res<ProvingGroundConfig>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let l = &config.laser;
    let glow = LinearRgba::rgb(1.0, 0.05, 0.02) * l.glow;
    let material = materials.add(StandardMaterial {
        base_color: Color::srgb(1.0, 0.1, 0.05),
        emissive: glow,
        unlit: true,
        ..default()
    });
    commands.spawn((
        BeamLook,
        Mesh3d(meshes.add(Cylinder::new(l.beam_radius, 1.0))),
        MeshMaterial3d(material.clone()),
        Transform::default(),
        Visibility::Hidden,
        bevy::light::NotShadowCaster,
    ));
    commands.spawn((
        HotSpotLook,
        Mesh3d(meshes.add(Sphere::new(l.beam_radius * 4.0))),
        MeshMaterial3d(material),
        Transform::default(),
        Visibility::Hidden,
        bevy::light::NotShadowCaster,
        children![(
            PointLight {
                color: Color::srgb(1.0, 0.15, 0.05),
                intensity: 4.0e6,
                range: 25.0,
                shadow_maps_enabled: false,
                ..default()
            },
            Transform::default(),
        )],
    ));
}

type BeamOnly = (With<BeamLook>, Without<HotSpotLook>);
type SpotOnly = (With<HotSpotLook>, Without<BeamLook>);

/// Poses the beam between its ends and the hot spot at a burning end, with a flicker.
pub fn pose_laser_look(
    beam: Res<LaserBeam>,
    time: Res<Time<Real>>,
    mut beams: Query<(&mut Transform, &mut Visibility), BeamOnly>,
    mut spots: Query<(&mut Transform, &mut Visibility), SpotOnly>,
) {
    let flicker = 1.0 + 0.25 * (time.elapsed_secs() * 60.0).sin();
    for (mut transform, mut visibility) in &mut beams {
        let length = beam.from.distance(beam.to);
        if !beam.on || length <= 0.0 {
            *visibility = Visibility::Hidden;
            continue;
        }
        *visibility = Visibility::Visible;
        let dir = (beam.to - beam.from) / length;
        *transform = Transform {
            translation: (beam.from + beam.to) / 2.0,
            rotation: Quat::from_rotation_arc(Vec3::Y, dir),
            scale: Vec3::new(flicker, length, flicker),
        };
    }
    for (mut transform, mut visibility) in &mut spots {
        if !beam.on || !beam.burning {
            *visibility = Visibility::Hidden;
            continue;
        }
        *visibility = Visibility::Visible;
        *transform = Transform::from_translation(beam.to).with_scale(Vec3::splat(flicker));
    }
}
