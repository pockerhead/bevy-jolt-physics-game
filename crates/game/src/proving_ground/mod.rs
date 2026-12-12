//! Proving ground: the first physics in the city. A static ground collider under the whole city,
//! debug batches of dynamic boxes spawned and cleared through `ProvingGroundAction`, the hero
//! capsule (the stand-in, a virtual character of the plugin) moved by `StandInIntent` on the fixed
//! clock, and one breakable building of welded block bodies (`building`, `BuildingAction`), and
//! boxes thrown from the camera (`throw`, `ThrowRequest`).
//!
//! Bodies and the character are entities with `oxijolt-bevy` components only; the plugin creates
//! and removes the native objects. The city's buildings are static compounds
//! (`crate::destruction`): boxes collide with them, the stand-in's character filter leaves them out
//! and it ploughs them by `DirectHit` in `FixedPostUpdate`. Curbs stay render-only.

pub mod building;
pub mod config;
pub mod laser;
pub mod look;
pub mod throw;

use crate::city::City;
use crate::destruction::CompoundBlock;
use crate::destruction::DestructionSystems;
use crate::destruction::stress::{BlowDebris, DebrisKey, DirectHit};
use bevy::prelude::*;
use building::{
    BuildingAction, ProvingBuilding, apply_building_actions, arm_breakables, record_breaks,
};
use oxijolt_bevy::oxijolt::GroundState;
use oxijolt_bevy::{
    CharacterFilter, CharacterStatus, CharacterVelocity, Collider, Friction, PhysicsStep,
    PhysicsSystems, RigidBody, SpatialQuery, SpatialQueryFilter,
};
use std::collections::BTreeMap;
use throw::{apply_throws, kill_thrown_boxes, stamp_thrown_boxes};

pub use config::{BoxBatchConfig, LaserConfig, ProvingGroundConfig, StandInConfig, ThrowConfig};
pub use look::ProvingGroundLookPlugin;
pub use throw::{ThrowRequest, ThrowState, ThrownBox};

/// The static ground collider of the city.
#[derive(Component, Clone, Copy, Debug)]
pub struct GroundCollider;

/// One debug box; `index` is its place among the boxes spawned in the same update (Spawn + Spawn
/// in one update numbers both batches continuously).
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProvingBox {
    pub index: u32,
}

/// The capsule standing in for the hero: a virtual character of the plugin with a kinematic inner
/// body (the plugin keeps it out of `JoltEntities`).
#[derive(Component, Clone, Copy, Debug)]
#[require(OwnDebris)]
pub struct StandIn;

/// The islands and pieces of the stand-in's own plough blows its character passes through, by
/// their `BlowDebris` key, with the step each leaves the filter.
#[derive(Component, Clone, Debug, Default, PartialEq)]
pub struct OwnDebris(pub BTreeMap<DebrisKey, (Entity, u64)>);

/// A debug request to the proving ground.
#[derive(Message, Clone, Copy, Debug)]
pub enum ProvingGroundAction {
    /// A batch of boxes centered on `center` (world x/z); `None` spawns `boxes.count`.
    Spawn { center: Vec2, count: Option<u32> },
    /// Despawn every `ProvingBox` and every `ThrownBox`.
    Clear,
}

/// Movement wish of the stand-in for the next fixed ticks: `axis.x` right, `axis.y` forward, both
/// relative to `yaw` (radians around +Y, the camera's YXZ convention: yaw 0 looks along −Z).
/// `sprint` (Shift), `up` (Space held) and `down` (Ctrl held) are held keys; `jump` is a Space
/// press, latched until a fixed tick takes it.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct StandInIntent {
    pub axis: Vec2,
    pub yaw: f32,
    pub sprint: bool,
    pub up: bool,
    pub down: bool,
    pub jump: bool,
}

/// The stand-in's motion state: its commanded vertical speed (m/s, up positive), whether it stands
/// on something, whether it flies, and its pose at the start of this tick's move (`from`, the
/// plough's motion).
#[derive(Component, Clone, Copy, Debug, Default, PartialEq)]
pub struct HeroMotion {
    pub vy: f32,
    pub grounded: bool,
    pub flying: bool,
    pub from: Vec3,
}

/// `Update` sets: requests are written before actions apply.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProvingGroundSystems {
    Requests,
    Actions,
}

/// `FixedUpdate`: the stand-in moves.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StandInSystems;

pub struct ProvingGroundPlugin;

impl Plugin for ProvingGroundPlugin {
    fn build(&self, app: &mut App) {
        app.add_message::<ProvingGroundAction>()
            .add_message::<BuildingAction>()
            .add_message::<ThrowRequest>()
            .add_message::<DirectHit>()
            .init_resource::<StandInIntent>()
            .init_resource::<laser::LaserAim>()
            .init_resource::<laser::LaserBeam>()
            .init_resource::<ThrowState>()
            .init_resource::<ProvingBuilding>()
            .configure_sets(
                Update,
                ProvingGroundSystems::Requests.before(ProvingGroundSystems::Actions),
            )
            // `PostStartup`: the city of `Startup` exists, and the spawns stay clear of the exclusive
            // startup systems of the other domains.
            .add_systems(
                PostStartup,
                (
                    spawn_ground_collider.run_if(resource_exists::<City>),
                    spawn_stand_in,
                ),
            )
            .add_systems(
                Update,
                (
                    apply_actions,
                    apply_building_actions,
                    apply_throws.after(apply_actions),
                )
                    .in_set(ProvingGroundSystems::Actions),
            )
            // After the plugin's last pass (the break pass writes the `JoltWorld` the stamp reads);
            // the stamp lands before destruction reads this tick's contacts.
            .add_systems(
                FixedPostUpdate,
                (stamp_thrown_boxes, kill_thrown_boxes)
                    .chain()
                    .after(PhysicsSystems::Breakables)
                    .before(DestructionSystems::Impacts),
            )
            // After the character update of this tick (the plugin writes its pose), before
            // destruction reads this tick's blows.
            .add_systems(
                FixedPostUpdate,
                plough_stand_in
                    .after(PhysicsSystems::Breakables)
                    .before(DestructionSystems::Impacts),
            )
            // No `run_if`: the reader drains every tick.
            .add_systems(
                FixedPostUpdate,
                (record_breaks, arm_breakables)
                    .chain()
                    .after(PhysicsSystems::Breakables),
            )
            .add_systems(
                FixedUpdate,
                (ignore_own_debris, move_stand_in)
                    .chain()
                    .in_set(StandInSystems),
            )
            .add_systems(
                FixedUpdate,
                laser::fire_laser
                    .in_set(StandInSystems)
                    .after(move_stand_in)
                    .run_if(resource_exists::<oxijolt_bevy::JoltWorld>),
            );
    }
}

/// Spawns one static box whose top face is the ground plane `y = 0` and which spans the city
/// ground square.
pub fn spawn_ground_collider(
    mut commands: Commands,
    city: Res<City>,
    config: Res<ProvingGroundConfig>,
) {
    let half = city.layout.ground_size / 2.0;
    let thickness = config.ground_thickness;
    let collider = Collider::cuboid(Vec3::new(half, thickness / 2.0, half)).unwrap_or_else(|e| {
        panic!(
            "city seed {}: ground collider {half} x {thickness} rejected: {e}",
            city.seed
        )
    });
    commands.spawn((
        GroundCollider,
        RigidBody::Static,
        collider,
        Friction(config.ground_friction),
        Transform::from_xyz(0.0, -thickness / 2.0, 0.0),
    ));
}

/// Spawns the hero capsule, a virtual character, standing on the ground at `stand_in.start`.
///
/// Its character filter is `layers::HERO_COLLIDES`: it passes through building compounds and
/// collides with the ground, rubble, islands, boxes and debris; its inner body is on
/// `layers::HERO`. The plugin creates the native character at the next `PhysicsSystems::Prepare`.
/// Resting debris around it stays dynamic (`stand_in.no_merge_radius_m`, `KeepDebrisLive`).
pub fn spawn_stand_in(mut commands: Commands, config: Res<ProvingGroundConfig>) {
    let s = &config.stand_in;
    let collider = s
        .collider()
        .unwrap_or_else(|e| panic!("proving_ground.ron: {e}"));
    let start = Vec3::new(s.start.0, s.half_height + s.radius, s.start.1);
    let mut hero = commands.spawn((
        StandIn,
        HeroMotion {
            grounded: true,
            from: start,
            ..default()
        },
        s.controller(),
        CharacterFilter::default().with_layers(crate::layers::HERO_COLLIDES),
        collider,
        Transform::from_translation(start),
    ));
    if let Some(zone) = s.keep_debris_live() {
        hero.insert(zone);
    }
}

/// Poses of a batch of `count` boxes: a row-major square grid of `ceil(sqrt(count))` columns
/// centered on `center` (world x/z), bottom faces at `height`. Box `i` is tilted by `tilt_deg`
/// around X, Z or their diagonal in turn (no randomness).
pub fn box_layout(config: &BoxBatchConfig, center: Vec2, count: u32) -> Vec<Transform> {
    let side = (count as f32).sqrt().ceil() as u32;
    let half_grid = (side.saturating_sub(1)) as f32 / 2.0 * config.spacing;
    let y = config.height + config.size / 2.0;
    let tilt = config.tilt_deg.to_radians();
    let axes = [Vec3::X, Vec3::Z, (Vec3::X + Vec3::Z).normalize()];
    let rows = count.div_ceil(side.max(1));
    // Centering on the occupied rows keeps the centroid of a partial last row close to `center`.
    let half_rows = (rows.saturating_sub(1)) as f32 / 2.0 * config.spacing;
    (0..count)
        .map(|i| {
            let (row, col) = (i / side, i % side);
            let x = center.x - half_grid + col as f32 * config.spacing;
            let z = center.y - half_rows + row as f32 * config.spacing;
            let axis = axes[(i % 3) as usize];
            Transform::from_xyz(x, y, z).with_rotation(Quat::from_axis_angle(axis, tilt))
        })
        .collect()
}

/// Folds the requests of this run, then acts: `Clear` drops existing boxes (debug and thrown) and
/// the batches requested before it in the same run (a query cannot see entities still queued in
/// `Commands`).
/// Spawn + Clear leaves nothing, Clear + Spawn the new batch, Spawn + Spawn both.
///
/// A `Spawn` that would take the live boxes (existing and folded so far) past `max_boxes` is
/// refused whole, with a warning; the oldest boxes are never removed to make room, so a resting
/// pile is not pulled from under.
///
/// The native bodies are created or removed by the plugin at the next executed fixed tick's
/// `PhysicsSystems::Prepare`, one update later.
pub fn apply_actions(
    mut reader: MessageReader<ProvingGroundAction>,
    mut commands: Commands,
    config: Res<ProvingGroundConfig>,
    boxes: Query<Entity, With<ProvingBox>>,
    thrown: Query<Entity, With<ThrownBox>>,
) {
    let mut clear_existing = false;
    let mut pending: Vec<Transform> = Vec::new();
    for action in reader.read() {
        match *action {
            ProvingGroundAction::Spawn { center, count } => {
                let count = count.unwrap_or(config.boxes.count);
                let existing = if clear_existing {
                    0
                } else {
                    boxes.iter().count()
                };
                let live = existing + pending.len();
                if live as u64 + u64::from(count) > u64::from(config.max_boxes) {
                    warn!(
                        "proving ground: {count} boxes refused, {live} live of max_boxes {}",
                        config.max_boxes
                    );
                    continue;
                }
                info!("proving ground: boxes at {center}");
                pending.extend(box_layout(&config.boxes, center, count));
            }
            ProvingGroundAction::Clear => {
                clear_existing = true;
                pending.clear();
            }
        }
    }
    if clear_existing {
        for entity in boxes.iter().chain(&thrown) {
            commands.entity(entity).try_despawn();
        }
    }
    if pending.is_empty() {
        return;
    }
    let collider = config
        .boxes
        .collider()
        .unwrap_or_else(|e| panic!("proving_ground.ron: {e}"));
    let properties = config.boxes.properties();
    for (index, transform) in (0u32..).zip(pending) {
        commands.spawn((
            ProvingBox { index },
            RigidBody::Dynamic,
            collider.clone(),
            properties,
            transform,
        ));
    }
}

/// Forward and right unit vectors on the ground plane for `yaw` (yaw 0 looks along −Z).
pub fn yaw_basis(yaw: f32) -> (Vec3, Vec3) {
    let (sin, cos) = yaw.sin_cos();
    (Vec3::new(-sin, 0.0, -cos), Vec3::new(cos, 0.0, -sin))
}

/// The velocity of the stand-in for one tick of `dt` seconds; updates `motion` (`vy`, `grounded`,
/// `flying`). `on_ground` is the character's `OnGround` state, `ground_vy` the vertical velocity of
/// its ground.
///
/// - It counts as grounded when the character is on ground and does not move up away from it
///   (Jolt's character sample rule, against the ground's velocity, so a rising piece or island
///   does not read as airborne). Landing ends flight; on the ground it moves with the ground.
/// - A jump press on the ground jumps at `jump_speed`, one in the air starts flight.
/// - On foot it falls under `fall_gravity` (the plugin integrates no gravity). In flight it moves
///   `flight_factor` times faster and climbs or sinks at `climb_speed` while Space or Ctrl is held.
/// - It moves at `speed` along the intent on the ground plane; Shift multiplies both speeds by
///   `sprint_factor`.
pub fn hero_velocity(
    s: &StandInConfig,
    intent: &StandInIntent,
    jump: bool,
    motion: &mut HeroMotion,
    on_ground: bool,
    ground_vy: f32,
    dt: f32,
) -> Vec3 {
    let mut grounded = on_ground && motion.vy - ground_vy < 0.1;
    let mut vy = motion.vy;
    if grounded {
        motion.flying = false;
        vy = ground_vy;
    }
    if jump {
        if grounded {
            vy += s.jump_speed;
            grounded = false;
        } else if !motion.flying {
            motion.flying = true;
            vy = 0.0;
        }
    }
    let sprint = if intent.sprint { s.sprint_factor } else { 1.0 };
    if motion.flying {
        let climb = f32::from(u8::from(intent.up)) - f32::from(u8::from(intent.down));
        vy = climb * s.climb_speed * sprint;
    } else {
        vy -= s.fall_gravity * dt;
    }
    let flight = if motion.flying { s.flight_factor } else { 1.0 };
    let (forward, right) = yaw_basis(intent.yaw);
    let dir = (forward * intent.axis.y + right * intent.axis.x).clamp_length_max(1.0);
    let horizontal = dir * s.speed * flight * sprint;
    motion.grounded = grounded;
    motion.vy = vy;
    Vec3::new(horizontal.x, vy, horizontal.z)
}

/// The stand-in on the fixed clock (`Time` is `Time<Fixed>` in `FixedUpdate`): writes the
/// character's `CharacterVelocity` from `hero_velocity`; the plugin moves the character in this
/// tick's `PhysicsSystems::Characters`. Clamped to the city ground square when a city exists.
/// Never writes the `Transform` (a write teleports the character).
pub fn move_stand_in(
    time: Res<Time>,
    mut intent: ResMut<StandInIntent>,
    config: Res<ProvingGroundConfig>,
    city: Option<Res<City>>,
    mut stand_ins: Query<
        (
            &Transform,
            &mut HeroMotion,
            &CharacterStatus,
            &mut CharacterVelocity,
        ),
        With<StandIn>,
    >,
) {
    let s = &config.stand_in;
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }
    let jump = std::mem::take(&mut intent.jump);
    let ground_half = city.map(|c| c.layout.ground_size / 2.0);
    for (transform, mut motion, status, mut velocity) in &mut stand_ins {
        let p = transform.translation;
        motion.from = p;
        let on_ground = status.ground_state() == GroundState::OnGround;
        let ground_vy = status.ground_velocity().y;
        let mut v = hero_velocity(s, &intent, jump, &mut motion, on_ground, ground_vy, dt);
        if let Some(half) = ground_half {
            v.x = ((p.x + v.x * dt).clamp(-half, half) - p.x) / dt;
            v.z = ((p.z + v.z * dt).clamp(-half, half) - p.z) / dt;
        }
        velocity.set_if_neq(CharacterVelocity(v));
    }
}

/// The stand-in's character passes through the islands and pieces of its own plough blows
/// (`BlowDebris` naming it) for `stand_in.own_debris_ignore_s` after they are spawned, so the
/// debris of a blow does not stop or deflect the plough; its inner body still shoves them. A part
/// leaves the filter when its window ends or it despawns. The filter's `excluded` is exactly this
/// set, in key order.
pub fn ignore_own_debris(
    time: Res<Time>,
    step: Option<Res<PhysicsStep>>,
    config: Res<ProvingGroundConfig>,
    born: Query<(Entity, &BlowDebris), Added<BlowDebris>>,
    alive: Query<(), With<BlowDebris>>,
    mut stand_ins: Query<(Entity, &mut OwnDebris, &mut CharacterFilter), With<StandIn>>,
) {
    let dt = time.delta_secs();
    let Some(step) = step.filter(|_| dt > 0.0) else {
        return;
    };
    let now = step.get();
    let ticks = (config.stand_in.own_debris_ignore_s / dt).round() as u64;
    for (me, mut own, mut filter) in &mut stand_ins {
        for (part, debris) in &born {
            if ticks > 0 && debris.impactors.contains(&me) {
                own.0.insert(debris.key, (part, now + ticks));
            }
        }
        own.0
            .retain(|_, &mut (part, until)| until > now && alive.contains(part));
        let excluded: Vec<Entity> = own.0.values().map(|&(part, _)| part).collect();
        if filter.excluded != excluded {
            filter.excluded = excluded;
        }
    }
}

/// Ploughing (`FixedPostUpdate`, after the character update, before `DestructionSystems::Impacts`):
/// every static building block the capsule overlaps ahead of this tick's motion takes
/// `mass × speed` N·s along it (`DirectHit`, model D). The motion is the pose the plugin wrote this
/// tick minus `HeroMotion::from`.
pub fn plough_stand_in(
    time: Res<Time>,
    config: Res<ProvingGroundConfig>,
    space: Option<SpatialQuery>,
    blocks: Query<(), With<CompoundBlock>>,
    hits: Option<MessageWriter<DirectHit>>,
    stand_ins: Query<(Entity, &Transform, &HeroMotion, &Collider), With<StandIn>>,
) {
    let dt = time.delta_secs();
    let (Some(space), Some(mut hits)) = (space, hits) else {
        return;
    };
    if dt <= 0.0 {
        return;
    }
    let mass = config.stand_in.mass;
    for (entity, transform, motion, collider) in &stand_ins {
        let centre = transform.translation;
        let moved = (centre - motion.from) / dt;
        plough(
            &space, &blocks, &mut hits, entity, collider, centre, moved, mass,
        );
    }
}

/// Writes a `DirectHit` for every static building block the capsule at `centre` overlaps on the
/// side it moves toward.
#[expect(
    clippy::too_many_arguments,
    reason = "the query, the block filter, the writer and the capsule's pose and motion"
)]
fn plough(
    space: &SpatialQuery,
    blocks: &Query<(), With<CompoundBlock>>,
    hits: &mut MessageWriter<DirectHit>,
    me: Entity,
    collider: &Collider,
    centre: Vec3,
    velocity: Vec3,
    mass: f32,
) {
    let speed = velocity.length();
    if speed < 0.5 {
        return;
    }
    let direction = velocity / speed;
    let layers = [crate::layers::BUILDING];
    let me = [me];
    let filter = SpatialQueryFilter::new()
        .with_layers(&layers)
        .excluding(&me);
    let Ok(overlaps) = space.overlaps(collider, centre, Quat::IDENTITY, filter) else {
        return;
    };
    for hit in overlaps {
        if !blocks.contains(hit.collider) || (hit.point_on_body - centre).dot(direction) <= 0.0 {
            continue;
        }
        hits.write(DirectHit {
            collider: hit.collider,
            point: hit.point_on_body,
            direction,
            impulse: mass * speed,
            impactor: me[0],
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::shipped;

    fn shipped_config() -> ProvingGroundConfig {
        shipped("game/proving_ground.ron")
    }

    #[test]
    fn box_layout_is_a_spaced_grid_around_the_center() {
        let cfg = shipped_config().boxes;
        let center = Vec2::new(12.0, -7.0);
        for count in [1, 5, 10, 64] {
            let poses = box_layout(&cfg, center, count);
            assert_eq!(poses.len(), count as usize);
            let y = cfg.height + cfg.size / 2.0;
            assert!(poses.iter().all(|t| t.translation.y == y), "count {count}");
            for (i, a) in poses.iter().enumerate() {
                for b in &poses[i + 1..] {
                    let d = a.translation.distance(b.translation);
                    assert!(d >= cfg.spacing - 1e-4, "count {count}: distance {d}");
                }
            }
            let side = (count as f32).sqrt().ceil();
            let centroid = poses.iter().map(|t| t.translation.xz()).sum::<Vec2>() / count as f32;
            // A partial last row shifts the centroid by less than one spacing.
            let bound = if (side * side) as u32 == count {
                1e-3
            } else {
                cfg.spacing
            };
            assert!(
                centroid.distance(center) <= bound,
                "count {count}: centroid {centroid}"
            );
        }
        let full = box_layout(&cfg, center, 64);
        let centroid = full.iter().map(|t| t.translation.xz()).sum::<Vec2>() / 64.0;
        assert!(centroid.distance(center) < 1e-3, "{centroid}");
    }

    const DT: f32 = 1.0 / 64.0;

    fn stand_in() -> StandInConfig {
        shipped_config().stand_in
    }

    /// A grounded hero at rest, as after a tick on flat ground.
    fn on_foot() -> HeroMotion {
        HeroMotion {
            grounded: true,
            ..default()
        }
    }

    /// One call on flat ground (`on_ground`, still ground) from `motion`.
    fn step(intent: StandInIntent, motion: &mut HeroMotion, on_ground: bool) -> Vec3 {
        let jump = intent.jump;
        hero_velocity(&stand_in(), &intent, jump, motion, on_ground, 0.0, DT)
    }

    fn walk(intent: StandInIntent) -> Vec3 {
        let v = step(intent, &mut on_foot(), true);
        Vec3::new(v.x, 0.0, v.z)
    }

    #[test]
    fn walking_moves_at_speed_and_shift_multiplies_it() {
        let s = stand_in();
        let forward = StandInIntent {
            axis: Vec2::Y,
            ..default()
        };
        let walked = walk(forward);
        assert!((walked.length() - s.speed).abs() < 1e-5, "{walked}");
        let run = walk(StandInIntent {
            sprint: true,
            ..forward
        });
        assert!(
            (run.length() - s.speed * s.sprint_factor).abs() < 1e-4,
            "{run}"
        );
    }

    #[test]
    fn diagonal_input_is_not_faster_and_yaw_zero_forward_is_minus_z() {
        let forward = walk(StandInIntent {
            axis: Vec2::Y,
            ..default()
        });
        assert!(forward.x.abs() < 1e-6 && forward.z < 0.0, "{forward}");
        let diagonal = walk(StandInIntent {
            axis: Vec2::ONE,
            ..default()
        });
        assert!(
            (diagonal.length() - forward.length()).abs() < 1e-4,
            "{diagonal} vs {forward}"
        );
        assert_eq!(walk(StandInIntent::default()), Vec3::ZERO);
    }

    #[test]
    fn a_jump_on_the_ground_and_a_second_press_in_the_air_starts_flight() {
        let s = stand_in();
        let mut motion = on_foot();
        let press = StandInIntent {
            jump: true,
            ..default()
        };
        let v = step(press, &mut motion, true);
        assert!(
            (v.y - (s.jump_speed - s.fall_gravity * DT)).abs() < 1e-5,
            "{v}"
        );
        assert!(!motion.grounded && !motion.flying, "{motion:?}");
        // The next tick the character is still on the ground, but moves up away from it.
        let v = step(StandInIntent::default(), &mut motion, true);
        assert!(!motion.grounded, "a rising jump reads as grounded");
        assert!(
            (v.y - (s.jump_speed - 2.0 * s.fall_gravity * DT)).abs() < 1e-4,
            "{v}"
        );
        let v = step(press, &mut motion, false);
        assert!(motion.flying && v.y == 0.0, "{motion:?} {v}");
    }

    #[test]
    fn in_the_air_without_flight_it_falls_under_fall_gravity() {
        let s = stand_in();
        let mut motion = HeroMotion::default();
        let mut last = 0.0;
        for _ in 0..8 {
            let v = step(StandInIntent::default(), &mut motion, false);
            assert!((last - v.y - s.fall_gravity * DT).abs() < 1e-5, "{v}");
            last = v.y;
        }
        assert!(!motion.grounded && !motion.flying);
    }

    fn flying() -> HeroMotion {
        HeroMotion {
            flying: true,
            ..default()
        }
    }

    #[test]
    fn flight_is_faster_climbs_sinks_and_hovers() {
        let s = stand_in();
        let forward = StandInIntent {
            axis: Vec2::Y,
            ..default()
        };
        let v = step(forward, &mut flying(), false);
        let flat = Vec3::new(v.x, 0.0, v.z).length();
        assert!((flat - s.speed * s.flight_factor).abs() < 1e-4, "{v}");
        assert_eq!(v.y, 0.0, "a hover holds its height");
        let v = step(
            StandInIntent {
                sprint: true,
                ..forward
            },
            &mut flying(),
            false,
        );
        let flat = Vec3::new(v.x, 0.0, v.z).length();
        let fast = s.speed * s.flight_factor * s.sprint_factor;
        assert!((flat - fast).abs() < 1e-3, "{v}");
        let up = StandInIntent {
            up: true,
            ..default()
        };
        assert_eq!(step(up, &mut flying(), false).y, s.climb_speed);
        let down = StandInIntent {
            down: true,
            ..default()
        };
        assert_eq!(step(down, &mut flying(), false).y, -s.climb_speed);
        let mut motion = flying();
        for _ in 0..8 {
            assert_eq!(step(StandInIntent::default(), &mut motion, false).y, 0.0);
        }
        assert!(motion.flying);
    }

    #[test]
    fn landing_ends_a_flight_but_climbing_off_the_ground_does_not() {
        let mut motion = flying();
        let v = step(StandInIntent::default(), &mut motion, true);
        assert!(motion.grounded && !motion.flying, "{motion:?}");
        assert!(v.y < 0.0, "{v}");
        // Space held: the commanded speed of the last tick is up and away from the ground.
        let up = StandInIntent {
            up: true,
            ..default()
        };
        let mut motion = flying();
        step(up, &mut motion, false);
        for _ in 0..4 {
            step(up, &mut motion, true);
            assert!(motion.flying && !motion.grounded, "{motion:?}");
        }
    }

    #[test]
    fn on_a_rising_ground_the_hero_stays_grounded() {
        let s = stand_in();
        let mut motion = on_foot();
        for call in 0..8 {
            let v = hero_velocity(
                &s,
                &StandInIntent::default(),
                false,
                &mut motion,
                true,
                1.0,
                DT,
            );
            assert!(motion.grounded, "call {call}: {motion:?}");
            assert!((v.y - (1.0 - s.fall_gravity * DT)).abs() < 1e-5, "{v}");
        }
    }

    /// `move_stand_in` in an App with a city: a hero 0.05 m inside the +X edge, walking +X, gets a
    /// velocity that lands on the edge after one tick.
    #[test]
    fn move_stand_in_clamps_the_velocity_at_the_city_edge() {
        use crate::config::{ASSETS_ROOT, Cli, GameSetup};
        use std::sync::Arc;
        use std::time::Duration;

        let setup = GameSetup::load(
            crate::AppMode::Headless,
            std::path::Path::new(ASSETS_ROOT),
            &Cli::default(),
        )
        .expect("shipped config");
        let layout = citygen::generate(setup.seed, &setup.city).expect("citygen");
        let half = layout.ground_size / 2.0;
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(shipped_config())
            .insert_resource(City {
                seed: setup.seed,
                layout: Arc::new(layout),
            })
            .insert_resource(StandInIntent {
                axis: Vec2::X,
                ..default()
            })
            .add_systems(Update, move_stand_in);
        let start = Vec3::new(half - 0.05, 1.3, 0.0);
        let hero = app
            .world_mut()
            .spawn((
                StandIn,
                HeroMotion::default(),
                CharacterStatus::default(),
                CharacterVelocity::default(),
                Transform::from_translation(start),
            ))
            .id();
        app.update(); // first update: zero delta
        let dt = 0.1;
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
            Duration::from_secs_f32(dt),
        ));
        app.update();
        let v = app.world().get::<CharacterVelocity>(hero).unwrap().0;
        let dt = app.world().resource::<Time>().delta_secs();
        assert!(v.x > 0.0, "{v}");
        let end = start.x + v.x * dt;
        assert!((end - half).abs() < 1e-5, "lands at {end}, edge {half}");
        assert_eq!(v.z, 0.0, "{v}");
    }

    fn box_count_after(actions: &[ProvingGroundAction]) -> usize {
        box_count_with(shipped_config(), actions)
    }

    fn box_count_with(config: ProvingGroundConfig, actions: &[ProvingGroundAction]) -> usize {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_message::<ProvingGroundAction>()
            .insert_resource(config)
            .add_systems(Update, apply_actions);
        // A previous batch, so `Clear` has something to remove.
        app.world_mut().write_message(ProvingGroundAction::Spawn {
            center: Vec2::ZERO,
            count: Some(2),
        });
        app.update();
        for action in actions {
            app.world_mut().write_message(*action);
        }
        app.update();
        let world = app.world_mut();
        world.query::<&ProvingBox>().iter(world).count()
    }

    #[test]
    fn apply_actions_folds_the_requests_of_one_run() {
        let n = 3;
        let spawn = ProvingGroundAction::Spawn {
            center: Vec2::new(5.0, 5.0),
            count: Some(n),
        };
        let clear = ProvingGroundAction::Clear;
        let n = n as usize;
        assert_eq!(box_count_after(&[spawn, spawn]), 2 + 2 * n);
        assert_eq!(box_count_after(&[spawn, clear]), 0);
        assert_eq!(box_count_after(&[clear, spawn]), n);
        assert_eq!(box_count_after(&[clear]), 0);
    }

    #[test]
    fn clear_removes_thrown_boxes() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_message::<ProvingGroundAction>()
            .insert_resource(shipped_config())
            .add_systems(Update, apply_actions);
        let thrown = ThrownBox {
            serial: 0,
            first_step: None,
        };
        app.world_mut().spawn(thrown);
        app.world_mut().write_message(ProvingGroundAction::Clear);
        app.update();
        let world = app.world_mut();
        assert_eq!(world.query::<&ThrownBox>().iter(world).count(), 0);
    }

    /// `box_count_with` starts from 2 live boxes; the cap here is 10.
    #[test]
    fn spawns_past_max_boxes_are_refused_whole() {
        let mut config = shipped_config();
        config.max_boxes = 10;
        let spawn = |n| ProvingGroundAction::Spawn {
            center: Vec2::new(5.0, 5.0),
            count: Some(n),
        };
        let clear = ProvingGroundAction::Clear;
        let count = |actions: &[ProvingGroundAction]| box_count_with(config.clone(), actions);
        assert_eq!(count(&[spawn(8)]), 10, "exactly at the cap");
        assert_eq!(count(&[spawn(9)]), 2, "one past the cap");
        assert_eq!(count(&[spawn(5), spawn(5)]), 7, "the second of one run");
        assert_eq!(
            count(&[spawn(9), spawn(3)]),
            5,
            "a smaller one after a refusal"
        );
        assert_eq!(count(&[clear, spawn(10)]), 10, "clear frees the cap");
        assert_eq!(count(&[spawn(8), clear, spawn(10)]), 10, "cleared pending");
        assert_eq!(count(&[clear, spawn(11)]), 0, "a batch over the cap alone");
    }
}
