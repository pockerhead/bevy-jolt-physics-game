//! Harness of the hero gates: the model D App with the hero (`hero_app`), an open-loop intent
//! script on the fixed clock, a per-tick recorder of the hero and of tracked bodies, static heaps,
//! a debris stack, and readers of the plough's blows and of the kick pieces get when their bodies
//! appear next to the hero.

pub mod determinism;
pub mod dig;
pub mod flight;
pub mod ground;
pub mod plough;
pub mod push;

use crate::common::model_c::failures;
use crate::common::model_d::open_d;
use crate::common::{body_of, character_of, single, steps};
use bevy::prelude::*;
use game::config::GameSetup;
use game::destruction::stress::{DirectHit, FragmentBody};
use game::layers::{DEBRIS, HERO_COLLIDES};
use game::proving_ground::{HeroMotion, StandIn, StandInIntent, StandInSystems, plough_stand_in};
use oxijolt_bevy::oxijolt::{GroundState, ObjectLayer};
use oxijolt_bevy::{
    CharacterController, CharacterFilter, CharacterStatus, Collider, CollisionLayer, Friction,
    JoltEntities, LinearVelocity, Mass, PhysicsStep, PhysicsSystems, RigidBody, Teleport,
};
use std::collections::BTreeMap;

/// The hero's resting `Transform.y` on flat ground: `half_height + radius` (`resting_pose_probe`,
/// `scratch/s3a-probe.md`: 1.3 on every still tick).
pub fn resting_y(app: &App) -> f32 {
    let s = &stand_in(app);
    s.half_height + s.radius
}

/// The hero's stop distance from a static face it walks into: `radius + character_padding`
/// (`resting_pose_probe`: 0.420).
pub fn stop_distance(app: &App) -> f32 {
    let s = stand_in(app);
    s.radius + s.controller().character_padding()
}

pub fn stand_in(app: &App) -> game::proving_ground::StandInConfig {
    app.world()
        .resource::<game::proving_ground::ProvingGroundConfig>()
        .stand_in
        .clone()
}

pub fn dt(app: &App) -> f32 {
    app.world()
        .resource::<Time<Fixed>>()
        .timestep()
        .as_secs_f32()
}

/// An intent by tick of the script (tick 0 is the first fixed tick after `Script::from`).
pub type Plan = Box<dyn Fn(u64) -> StandInIntent + Send + Sync>;

/// The open-loop driver: sets `StandInIntent` from `PhysicsStep` alone, so every chunk size sees
/// the same intent on the same step.
#[derive(Resource, Default)]
pub struct Script {
    pub from: u64,
    pub plan: Option<Plan>,
}

/// `FixedUpdate`, before the hero moves.
fn drive_script(step: Res<PhysicsStep>, script: Res<Script>, mut intent: ResMut<StandInIntent>) {
    if let Some(plan) = &script.plan {
        *intent = plan(step.get().saturating_sub(script.from));
    }
}

/// One tick of the hero, read after the plugin's passes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeroSample {
    pub step: u64,
    pub at: Vec3,
    pub ground: GroundState,
    pub ground_entity: Option<Entity>,
    pub max_hits: bool,
    pub grounded: bool,
    pub flying: bool,
}

/// A tracked body (`Tracked(i)`) on one tick: translation, rotation, linear velocity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodySample {
    pub at: Vec3,
    pub rotation: Quat,
    pub velocity: Vec3,
}

/// A body the recorder samples every tick, in index order.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Tracked(pub u32);

/// Every recorded tick: the hero and the tracked bodies (index order).
#[derive(Resource, Default)]
pub struct Track {
    pub hero: Vec<HeroSample>,
    pub bodies: Vec<Vec<BodySample>>,
}

/// `FixedPostUpdate`, after the break pass.
fn record(
    step: Res<PhysicsStep>,
    hero: Query<(&Transform, &CharacterStatus, &HeroMotion), With<StandIn>>,
    bodies: Query<(&Tracked, &Transform, &LinearVelocity)>,
    mut out: ResMut<Track>,
) {
    let Ok((transform, status, motion)) = hero.single() else {
        return;
    };
    out.hero.push(HeroSample {
        step: step.get(),
        at: transform.translation,
        ground: status.ground_state(),
        ground_entity: status.ground().and_then(|g| g.entity),
        max_hits: status.max_hits_exceeded(),
        grounded: motion.grounded,
        flying: motion.flying,
    });
    let mut tick: Vec<(Tracked, BodySample)> = bodies
        .iter()
        .map(|(i, t, v)| {
            (
                *i,
                BodySample {
                    at: t.translation,
                    rotation: t.rotation,
                    velocity: v.0,
                },
            )
        })
        .collect();
    tick.sort_by_key(|(i, _)| *i);
    out.bodies.push(tick.into_iter().map(|(_, s)| s).collect());
}

/// `DirectHit`s whose impactor is the hero, counted after the plough and before destruction
/// reads them.
#[derive(Resource, Default)]
pub struct Blows(pub usize);

fn count_blows(
    mut reader: MessageReader<DirectHit>,
    heroes: Query<(), With<StandIn>>,
    mut out: ResMut<Blows>,
) {
    out.0 += reader
        .read()
        .filter(|h| heroes.contains(h.impactor))
        .count();
}

/// Fragment pieces whose native body appeared within `radius + 0.5 m` of the hero's capsule axis
/// (Jolt's penetration kick, `CharacterVirtual.cpp:776-779`) and the other pieces: their fastest
/// speed over their first 8 ticks with a body, and the most that speed exceeds the launch speed the
/// game gave them (`LinearVelocity` before the body exists; a plough blow launches at up to
/// `stress.ron` `max_debris_speed`).
#[derive(Resource, Default)]
pub struct Kicks {
    /// Entity -> launch speed, while the piece has no body.
    pub launch: BTreeMap<Entity, f32>,
    /// Entity -> (first step with a body, born next to the hero, launch speed).
    pub seen: BTreeMap<Entity, (u64, bool, f32)>,
    pub near: usize,
    pub fastest: f32,
    pub gain: f32,
    pub far: usize,
    pub far_fastest: f32,
    pub far_gain: f32,
}

/// Ticks a newborn piece is watched (the kick lands in its first ticks).
const KICK_TICKS: u64 = 8;
/// Distance from the hero's capsule surface within which a newborn piece counts as next to it, m.
const KICK_NEAR: f32 = 0.5;

/// `FixedUpdate`: the launch speed of every piece still without a body.
fn capture_launch(
    pieces: Query<(Entity, &LinearVelocity), With<FragmentBody>>,
    bodies: JoltEntities,
    mut out: ResMut<Kicks>,
) {
    for (e, v) in &pieces {
        if bodies.body_of(e).is_none() {
            out.launch.insert(e, v.0.length());
        }
    }
}

fn watch_kicks(
    step: Res<PhysicsStep>,
    config: Res<game::proving_ground::ProvingGroundConfig>,
    hero: Query<&Transform, With<StandIn>>,
    pieces: Query<(Entity, &Transform, &LinearVelocity), With<FragmentBody>>,
    bodies: JoltEntities,
    mut out: ResMut<Kicks>,
) {
    let Ok(hero) = hero.single() else {
        return;
    };
    let s = &config.stand_in;
    let now = step.get();
    let centre = hero.translation;
    for (e, t, v) in &pieces {
        if bodies.body_of(e).is_none() {
            continue;
        }
        let launch = out.launch.get(&e).copied().unwrap_or(0.0);
        let (first, near, launch) = *out.seen.entry(e).or_insert_with(|| {
            let y = t
                .translation
                .y
                .clamp(centre.y - s.half_height, centre.y + s.half_height);
            let axis = Vec3::new(centre.x, y, centre.z);
            (
                now,
                t.translation.distance(axis) <= s.radius + KICK_NEAR,
                launch,
            )
        });
        if now >= first + KICK_TICKS {
            continue;
        }
        let speed = v.0.length();
        if near {
            out.near += usize::from(first == now);
            out.fastest = out.fastest.max(speed);
            out.gain = out.gain.max(speed - launch);
        } else {
            out.far += usize::from(first == now);
            out.far_fastest = out.far_fastest.max(speed);
            out.far_gain = out.far_gain.max(speed - launch);
        }
    }
}

/// `open_d(setup, k)` with the script, the recorder, the blow counter and the kick watcher; the
/// hero has a native character.
pub fn hero_app(setup: GameSetup, k: u32) -> (App, Entity) {
    let mut app = open_d(setup, k);
    instrument(&mut app);
    let hero = single::<With<StandIn>>(&mut app, "stand-in");
    assert!(
        character_of(&mut app, hero).is_some(),
        "GATE broken: the stand-in has no native character"
    );
    (app, hero)
}

/// Adds the script, the recorder, the blow counter and the kick watcher to `app`.
pub fn instrument(app: &mut App) {
    app.init_resource::<Script>()
        .init_resource::<Track>()
        .init_resource::<Blows>()
        .init_resource::<Kicks>()
        .add_systems(
            FixedUpdate,
            (drive_script.before(StandInSystems), capture_launch),
        )
        .add_systems(
            FixedPostUpdate,
            (
                record.after(PhysicsSystems::Breakables),
                watch_kicks.after(PhysicsSystems::Breakables),
                count_blows
                    .after(plough_stand_in)
                    .before(game::destruction::DestructionSystems::Impacts),
            ),
        );
}

/// Replaces the hero by one with `controller` (every setting but the penetration speed is read at
/// creation only), standing at its current pose; updates until it has a native character.
pub fn respawn_hero(app: &mut App, controller: CharacterController) -> Entity {
    let old = single::<With<StandIn>>(app, "stand-in");
    let at = app.world().get::<Transform>(old).expect("pose").translation;
    let collider = stand_in(app).collider().expect("stand-in collider");
    app.world_mut().despawn(old);
    let hero = app
        .world_mut()
        .spawn((
            StandIn,
            HeroMotion {
                grounded: true,
                from: at,
                ..default()
            },
            controller,
            CharacterFilter::default().with_layers(HERO_COLLIDES),
            collider,
            Transform::from_translation(at),
        ))
        .id();
    for _ in 0..8 {
        app.update();
        if character_of(app, hero).is_some() {
            return hero;
        }
    }
    panic!("GATE broken: the respawned hero has no native character");
}

/// Teleports the hero to `at` (its centre) with a fresh motion state.
pub fn place(app: &mut App, hero: Entity, at: Vec3) {
    let mut e = app.world_mut().entity_mut(hero);
    e.get_mut::<Transform>().expect("pose").translation = at;
    *e.get_mut::<HeroMotion>().expect("motion") = HeroMotion {
        from: at,
        ..default()
    };
    e.insert(Teleport);
}

/// Updates until the hero was `OnGround` on the last 8 recorded ticks (harness bound: 128 ticks).
pub fn stand(app: &mut App) {
    let start = app.world().resource::<Track>().hero.len();
    while app.world().resource::<Track>().hero.len() < start + 128 {
        app.update();
        let track = &app.world().resource::<Track>().hero;
        if track.len() >= start + 8
            && track[track.len() - 8..]
                .iter()
                .all(|s| s.ground == GroundState::OnGround)
        {
            return;
        }
    }
    panic!("GATE broken: the hero never stood on the ground");
}

/// Runs `ticks` fixed ticks under `plan`; returns the hero samples of those ticks and the tracked
/// bodies' samples (one row per tick). The intent goes back to idle after.
pub fn drive(app: &mut App, ticks: usize, plan: Plan) -> (Vec<HeroSample>, Vec<Vec<BodySample>>) {
    let from = app.world().resource::<Track>().hero.len();
    let at = steps(app);
    *app.world_mut().resource_mut::<Script>() = Script {
        from: at,
        plan: Some(plan),
    };
    while app.world().resource::<Track>().hero.len() < from + ticks {
        app.update();
    }
    *app.world_mut().resource_mut::<Script>() = Script::default();
    app.insert_resource(StandInIntent::default());
    let track = app.world().resource::<Track>();
    (
        track.hero[from..from + ticks].to_vec(),
        track.bodies[from..from + ticks].to_vec(),
    )
}

/// Walking along `axis` (yaw 0: `x` is +X, `y` is -Z) every tick.
pub fn walk(axis: Vec2) -> Plan {
    Box::new(move |_| StandInIntent { axis, ..default() })
}

/// A static compound of cuboid children `(half extents, pose)`; on `layer` if given (else the
/// plugin's default, `STATIC`). Updates until its body exists.
pub fn spawn_heap(
    app: &mut App,
    parts: &[(Vec3, Transform)],
    layer: Option<ObjectLayer>,
) -> Entity {
    let root = build_heap(app, parts, layer);
    for _ in 0..16 {
        app.update();
        if body_of(app, root).is_some() {
            return root;
        }
    }
    panic!("GATE broken: the heap has no body");
}

/// `spawn_heap` without the updates: the body comes with a later `Prepare`.
pub fn build_heap(
    app: &mut App,
    parts: &[(Vec3, Transform)],
    layer: Option<ObjectLayer>,
) -> Entity {
    let world = app.world_mut();
    let mut root = world.spawn((RigidBody::Static, Transform::IDENTITY));
    if let Some(layer) = layer {
        root.insert(CollisionLayer(layer));
    }
    let root = root.id();
    for &(half, pose) in parts {
        world.spawn((Collider::cuboid(half).expect("cuboid"), pose, ChildOf(root)));
    }
    root
}

/// The parts of a heap on the +X line z = 0: a ramp of `angle_deg` whose top face starts on the
/// ground at x = `foot` and rises to `height`, then a flat top `top_len` long at that height, 4 m
/// wide. Returns the parts and the x where the top ends.
pub fn ramp_parts(
    foot: f32,
    angle_deg: f32,
    height: f32,
    top_len: f32,
) -> (Vec<(Vec3, Transform)>, f32) {
    let a = angle_deg.to_radians();
    let half = Vec3::new(height / 2.0 / a.sin(), 0.25, 2.0);
    let centre = Vec3::new(
        foot + half.x * a.cos() + half.y * a.sin(),
        half.x * a.sin() - half.y * a.cos(),
        0.0,
    );
    let run = 2.0 * half.x * a.cos();
    let top = Vec3::new(top_len / 2.0, height / 2.0, 2.0);
    let parts = vec![
        (
            half,
            Transform::from_translation(centre).with_rotation(Quat::from_rotation_z(a)),
        ),
        (top, Transform::from_xyz(foot + run + top.x, top.y, 0.0)),
    ];
    (parts, foot + run + top_len)
}

/// The edge of a stack cube, m.
pub const CUBE: f32 = 0.8;

/// Density (kg/m³) and friction of the shipped concrete (`world/structure.ron`).
pub fn concrete(setup: &GameSetup) -> (f32, f32) {
    let c = &setup.structure.materials.concrete;
    (c.density_kg_m3, c.friction)
}

/// A 2 x 2 x 2 stack of `CUBE` m dynamic `DEBRIS` cuboids of `concrete` (density, friction), its
/// -X face at x = `face`, centred on z = 0, indices `first..first + 8`.
pub fn spawn_stack(app: &mut App, face: f32, first: u32, concrete: (f32, f32)) -> Vec<Entity> {
    let (density, friction) = concrete;
    let mass = density * CUBE.powi(3);
    let half = Vec3::splat(CUBE / 2.0);
    let gap = 1e-3;
    let mut out = Vec::new();
    let mut i = first;
    for layer in 0..2 {
        for col in 0..2 {
            for row in 0..2 {
                let at = Vec3::new(
                    face + half.x + col as f32 * (CUBE + gap),
                    half.y + gap + layer as f32 * (CUBE + gap),
                    (row as f32 - 0.5) * (CUBE + gap),
                );
                let e = app
                    .world_mut()
                    .spawn((
                        Tracked(i),
                        RigidBody::Dynamic,
                        Collider::cuboid(half).expect("cuboid"),
                        Mass(mass),
                        Friction(friction),
                        CollisionLayer(DEBRIS),
                        LinearVelocity::default(),
                        Transform::from_translation(at),
                    ))
                    .id();
                out.push(e);
                i += 1;
            }
        }
    }
    out
}

/// The mean of the tracked bodies' translations on one tick.
pub fn centroid(tick: &[BodySample]) -> Vec3 {
    tick.iter().map(|b| b.at).sum::<Vec3>() / tick.len() as f32
}

/// The failed laws of a gate's members, asserted together at the end so a sabotage shows every
/// member it turns red.
#[derive(Default)]
pub struct Verdict(Vec<String>);

impl Verdict {
    pub fn check(&mut self, ok: bool, law: impl FnOnce() -> String) {
        if !ok {
            self.0.push(law());
        }
    }

    pub fn assert(self, gate: &str) {
        assert!(
            self.0.is_empty(),
            "{gate}:
{}",
            self.0.join(
                "
"
            )
        );
    }
}

/// Every gate's end: no plugin failure, and no tick dropped character contacts (Jolt drops them
/// in no guaranteed order, which breaks determinism).
pub fn check_quiet(app: &App, what: &str) {
    let f = failures(app);
    assert!(f.is_empty(), "{what}: plugin failures:\n{}", f.join("\n"));
    let track = &app.world().resource::<Track>().hero;
    let dropped: Vec<u64> = track
        .iter()
        .filter(|s| s.max_hits)
        .map(|s| s.step)
        .take(8)
        .collect();
    assert!(
        dropped.is_empty(),
        "GATE broken: {what}: character contacts dropped (max_hits_exceeded) at steps {dropped:?}"
    );
}
