//! Thrown balls: a `ThrowRequest` (the windowed LMB input, or a test) spawns one dynamic sphere of
//! `throw` in `proving_ground.ron` at the request's origin, moving at `throw.speed` along its
//! direction. `Ccd` keeps a fast ball from passing through a thin block (at 30 m/s it moves 0.47 m
//! per 64 Hz tick); `CollisionEventsEnabled` makes its contacts visible to impact damage, and
//! `PunchThrough` lets it go on through the blocks it breaks in model D.
//!
//! Requests apply in `Update` after the debug actions, so a `Clear` of the same frame lands first.
//! The cooldown runs on real time: it limits player input, not simulation state. At `max_live`
//! live thrown boxes a throw removes the oldest one (lowest serial) instead of being refused.
//! Removal below the kill plane and off the ground square runs on the fixed clock, so it does not
//! depend on how many ticks one update runs.

use super::ProvingGroundConfig;
use crate::city::{City, CitySetup};
use crate::destruction::DestructionConfig;
use crate::destruction::stress::PunchThrough;
use bevy::prelude::*;
use oxijolt_bevy::{
    Ccd, Collider, CollisionEventsEnabled, Friction, JoltEntities, LinearVelocity, Mass,
    PhysicsStep, Restitution, RigidBody,
};
use std::collections::BTreeMap;
use std::time::Duration;

/// Throw one ball from `origin` along `direction` (any length; zero is ignored).
#[derive(Message, Clone, Copy, Debug, PartialEq)]
pub struct ThrowRequest {
    pub origin: Vec3,
    pub direction: Vec3,
}

/// One thrown ball (the name predates the sphere). `serial` counts throws from 0 in spawn order; `first_step` is the physics step
/// at which the box first had a native body (`None` until then).
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThrownBox {
    pub serial: u64,
    pub first_step: Option<u64>,
}

/// Throw bookkeeping: the real time of the last accepted throw, the next serial and the number
/// of boxes removed by the `max_live` cap.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThrowState {
    pub last: Option<Duration>,
    pub serial: u64,
    pub evicted: u64,
}

/// Applies the requests of this run in order: a request inside the cooldown of the last accepted
/// throw is dropped; at `max_live` live boxes (counting the ones spawned in this run) the oldest is
/// despawned first. The native body is created at the next fixed tick's `PhysicsSystems::Prepare`.
#[expect(
    clippy::too_many_arguments,
    reason = "the spawn reads the throw config, the material table, the clock and the live boxes"
)]
pub fn apply_throws(
    mut reader: MessageReader<ThrowRequest>,
    mut commands: Commands,
    config: Res<ProvingGroundConfig>,
    setup: Res<CitySetup>,
    time: Res<Time<Real>>,
    mut state: ResMut<ThrowState>,
    boxes: Query<(Entity, &ThrownBox)>,
    mut collider: Local<Option<(u32, Collider)>>,
) {
    let requests: Vec<ThrowRequest> = reader.read().copied().collect();
    if requests.is_empty() {
        return;
    }
    let t = &config.throw;
    let shape = match &*collider {
        Some((bits, shape)) if *bits == t.radius.to_bits() => shape.clone(),
        _ => {
            let shape = t
                .collider()
                .unwrap_or_else(|e| panic!("proving_ground.ron: {e}"));
            *collider = Some((t.radius.to_bits(), shape.clone()));
            shape
        }
    };
    let friction = setup.structure.materials.get(t.material).friction;
    let cooldown = Duration::try_from_secs_f32(t.cooldown_seconds).unwrap_or(Duration::MAX);
    let now = time.elapsed();
    let mut live: BTreeMap<u64, Entity> = boxes.iter().map(|(e, b)| (b.serial, e)).collect();
    for request in requests {
        let direction = request.direction.normalize_or_zero();
        if direction == Vec3::ZERO || !request.origin.is_finite() {
            continue;
        }
        if state
            .last
            .is_some_and(|last| now.saturating_sub(last) < cooldown)
        {
            continue;
        }
        while live.len() >= t.max_live as usize {
            let Some((serial, oldest)) = live.pop_first() else {
                break;
            };
            commands.entity(oldest).try_despawn();
            state.evicted += 1;
            info!("throw: box {serial} removed at max_live {}", t.max_live);
        }
        let serial = state.serial;
        let entity = commands
            .spawn((
                ThrownBox {
                    serial,
                    first_step: None,
                },
                RigidBody::Dynamic,
                shape.clone(),
                Mass(t.mass),
                Friction(friction),
                Restitution(t.restitution),
                Ccd,
                CollisionEventsEnabled,
                PunchThrough {
                    absorption: t.absorption,
                },
                LinearVelocity(direction * t.speed),
                Transform::from_translation(request.origin).looking_to(direction, Vec3::Y),
            ))
            .id();
        live.insert(serial, entity);
        state.serial += 1;
        state.last = Some(now);
    }
}

/// Stamps `first_step` on thrown boxes that have a native body and no stamp yet.
pub fn stamp_thrown_boxes(
    step: Res<PhysicsStep>,
    bodies: JoltEntities,
    mut boxes: Query<(Entity, &mut ThrownBox)>,
) {
    for (entity, mut thrown) in &mut boxes {
        if thrown.first_step.is_none() && bodies.body_of(entity).is_some() {
            thrown.first_step = Some(step.get());
        }
    }
}

/// Despawns thrown boxes below the kill plane (`lifetime.kill_depth` in `destruction.ron`) or off
/// the city ground square.
pub fn kill_thrown_boxes(
    mut commands: Commands,
    destruction: Res<DestructionConfig>,
    city: Option<Res<City>>,
    boxes: Query<(Entity, &Transform), With<ThrownBox>>,
) {
    let depth = destruction.lifetime.kill_depth;
    let half = city.map_or(f32::INFINITY, |c| c.layout.ground_size / 2.0);
    for (entity, transform) in &boxes {
        let p = transform.translation;
        if p.y < -depth || p.x.abs() > half || p.z.abs() > half {
            commands.entity(entity).try_despawn();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::{shipped, shipped_text};
    use bevy::time::TimeUpdateStrategy;
    use std::sync::Arc;
    use structure::StructureConfig;

    fn throw_app(config: ProvingGroundConfig) -> App {
        let params: citygen::CityParams = shipped("world/city.ron");
        let structure =
            StructureConfig::from_ron_str(&shipped_text("world/structure.ron")).unwrap();
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_message::<ThrowRequest>()
            .init_resource::<ThrowState>()
            .insert_resource(config)
            .insert_resource(CitySetup {
                seed: 1,
                params: Arc::new(params),
                structure: Arc::new(structure),
            })
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
                100,
            )))
            .add_systems(Update, apply_throws);
        app
    }

    fn no_cooldown() -> ProvingGroundConfig {
        let mut config: ProvingGroundConfig = shipped("game/proving_ground.ron");
        config.throw.cooldown_seconds = 0.0;
        config
    }

    fn throw(app: &mut App, requests: &[ThrowRequest]) {
        for request in requests {
            app.world_mut().write_message(*request);
        }
        app.update();
    }

    fn serials(app: &mut App) -> Vec<u64> {
        let world = app.world_mut();
        let mut s: Vec<u64> = world
            .query::<&ThrownBox>()
            .iter(world)
            .map(|b| b.serial)
            .collect();
        s.sort_unstable();
        s
    }

    const FORWARD: ThrowRequest = ThrowRequest {
        origin: Vec3::new(0.0, 10.0, 0.0),
        direction: Vec3::new(0.0, 0.0, -2.0),
    };

    #[test]
    fn a_throw_at_max_live_removes_the_oldest() {
        let mut config = no_cooldown();
        config.throw.max_live = 3;
        let mut app = throw_app(config);
        throw(&mut app, &[FORWARD, FORWARD]);
        throw(&mut app, &[FORWARD]);
        assert_eq!(serials(&mut app), [0, 1, 2]);
        throw(&mut app, &[FORWARD]);
        assert_eq!(serials(&mut app), [1, 2, 3]);
        // Boxes spawned in the same run count against the cap.
        throw(&mut app, &[FORWARD, FORWARD, FORWARD, FORWARD]);
        assert_eq!(serials(&mut app), [5, 6, 7]);
        assert_eq!(app.world().resource::<ThrowState>().evicted, 5);
    }

    #[test]
    fn the_cooldown_refuses_inside_the_window_and_accepts_after_it() {
        let mut config = no_cooldown();
        // Updates advance real time by 100 ms.
        config.throw.cooldown_seconds = 0.25;
        let mut app = throw_app(config);
        app.update();
        throw(&mut app, &[FORWARD, FORWARD]);
        assert_eq!(
            serials(&mut app),
            [0],
            "the second of one run is inside the window"
        );
        throw(&mut app, &[FORWARD]);
        throw(&mut app, &[FORWARD]);
        assert_eq!(serials(&mut app), [0], "200 ms after the throw");
        throw(&mut app, &[FORWARD]);
        assert_eq!(serials(&mut app), [0, 1], "300 ms after the throw");
    }

    #[test]
    fn a_zero_direction_is_ignored() {
        let mut app = throw_app(no_cooldown());
        throw(
            &mut app,
            &[ThrowRequest {
                origin: Vec3::ZERO,
                direction: Vec3::ZERO,
            }],
        );
        assert!(serials(&mut app).is_empty());
        assert_eq!(*app.world().resource::<ThrowState>(), ThrowState::default());
    }

    #[test]
    fn a_thrown_box_moves_at_the_configured_speed_along_the_direction() {
        let config = no_cooldown();
        let t = config.throw.clone();
        let mut app = throw_app(config);
        throw(&mut app, &[FORWARD]);
        let world = app.world_mut();
        let (v, transform, mass, thrown) = world
            .query::<(&LinearVelocity, &Transform, &Mass, &ThrownBox)>()
            .single(world)
            .unwrap();
        let expected = Vec3::NEG_Z * t.speed;
        assert!((v.0 - expected).length() < 1e-4, "{:?}", v.0);
        assert_eq!(transform.translation, FORWARD.origin);
        assert!((transform.forward().as_vec3() - Vec3::NEG_Z).length() < 1e-5);
        assert_eq!(mass.0, t.mass);
        assert_eq!(thrown.first_step, None);
    }
}
