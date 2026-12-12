//! Constructed members of the pieces' cached support rays (`stress::piece_support`), each judged
//! with its cached ray against a fresh judgement of the same boxes (`RubbleSupport::rounds`), on
//! static cubes placed by hand (1 m, on the ground unless said; the sleeper is a bare entity: the
//! ray starts at its pose and excludes it). Each member's world changes between two judgements in a
//! way no contact would report to a sleeper:
//! - "moved piece": sleeper A is cached at step 10 resting through fragment piece B, whose top lies
//!   0.03 m under A (no contact); B moves 3 m away; at step 20 A (asleep since 5) must be cast
//!   again (rule (c): B's pose changed) and is unsupported;
//! - "re-slept": the same, but B stays and A sleeps from step 15 at a pose 3 m away (rule (a));
//! - "moved body": A is cached over a static cube X that is neither a piece nor rubble (unsupported);
//!   X moves 3 m away and a rubble cube takes its place: A must be cast again (rule (b)) and rests
//!   on the rubble.

use super::{Laws, SITE};
use crate::common::model_d::{d_setup, open_d};
use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use game::destruction::RubbleRoot;
use game::destruction::lifetime::{Resting, RubbleSupport};
use game::destruction::stress::piece_support::{CachedHit, PieceBox, piece_rounds};
use game::destruction::stress::{FragmentBody, PieceShape};
use game::proving_ground::GroundCollider;
use oxijolt_bevy::{Collider, JoltWorld, RigidBody};

pub const CACHE_LAW: &str = "a cached support ray answers as a fresh cast";

const HALF: Vec3 = Vec3::splat(0.5);
/// The gap between a sleeper's bottom and the top under it, m: inside the ray's reach (penetration
/// slop + speculative distance, 0.04 m), outside contact (0.02 m).
const GAP: f32 = 0.03;

fn cube(world: &mut World, at: Vec3) -> Entity {
    world
        .spawn((
            RigidBody::Static,
            Collider::cuboid(HALF).expect("cube"),
            Transform::from_translation(at),
        ))
        .id()
}

fn piece_cube(world: &mut World, at: Vec3) -> Entity {
    let e = cube(world, at);
    world.entity_mut(e).insert(FragmentBody {
        building: Entity::PLACEHOLDER,
        block: 0,
        piece: 0,
        mass: 1.0,
        half_extents: HALF,
        shape: PieceShape::Cuboid(HALF.to_array().map(f32::to_bits)),
    });
    e
}

/// One judgement at `step`: the cached answers, the rays cast, and the fresh answers.
type Judged = (Vec<Option<u32>>, Vec<(Entity, CachedHit)>, Vec<Option<u32>>);

fn judge(app: &mut App, ground: Option<Entity>, step: u64, boxes: Vec<PieceBox>) -> Judged {
    app.world_mut()
        .run_system_once(
            move |support: RubbleSupport,
                  jolt: Res<JoltWorld>,
                  poses: Query<&Transform>,
                  pieces: Query<(), With<FragmentBody>>| {
                let pose = |e: Entity| {
                    pieces.contains(e).then_some(())?;
                    let t = poses.get(e).ok()?;
                    Some((t.translation, t.rotation))
                };
                let (cached, cast) =
                    piece_rounds(&support, &jolt, (step, ground), &pose, &boxes, None);
                let resting: Vec<Resting> = boxes
                    .iter()
                    .map(|b| Resting {
                        boxes: vec![(b.half, b.pose)],
                        own: vec![b.entity],
                    })
                    .collect();
                (cached, cast, support.rounds(&jolt, ground, &resting))
            },
        )
        .expect("the rule runs")
}

fn boxed(e: Entity, at: Vec3, cached: Option<CachedHit>, asleep: u64) -> PieceBox {
    PieceBox {
        entity: e,
        half: HALF,
        pose: Transform::from_translation(at),
        cached,
        asleep: Some(asleep),
    }
}

fn settle(app: &mut App) {
    // Spawns and moves reach the native world in the next tick's `Prepare`.
    app.update();
    app.update();
}

/// The three members (module docs); every violated law.
pub fn cache_cases() -> Vec<String> {
    let mut app = open_d(d_setup(), 1);
    let world = app.world_mut();
    let ground = world
        .query_filtered::<Entity, With<GroundCollider>>()
        .iter(world)
        .next();
    assert!(ground.is_some(), "GATE broken: no ground collider");
    let site = Vec3::new(SITE.x, 0.0, SITE.y);
    let on_b = |b: Vec3| b + Vec3::new(0.0, 1.0 + GAP, 0.0);
    let away = Vec3::new(3.0, 0.0, 0.0);
    let (b1, b2, x) = (
        site + Vec3::new(0.0, 0.5, 0.0),
        site + Vec3::new(10.0, 0.5, 0.0),
        site + Vec3::new(20.0, 0.5, 0.0),
    );
    let piece1 = piece_cube(world, b1);
    let piece2 = piece_cube(world, b2);
    let body_x = cube(world, x);
    let (a1, a2, a3) = (
        world.spawn_empty().id(),
        world.spawn_empty().id(),
        world.spawn_empty().id(),
    );
    settle(&mut app);
    let mut laws = Laws::default();
    let first = |app: &mut App, a, b: Vec3, piece| {
        let (got, cast, _) = judge(
            app,
            ground,
            10,
            vec![boxed(a, on_b(b), None, 5), boxed(piece, b, None, 5)],
        );
        let hit = cast.iter().find(|(e, _)| *e == a).map(|(_, h)| *h);
        (got, hit)
    };
    let (m1, hit1) = first(&mut app, a1, b1, piece1);
    let (m2, hit2) = first(&mut app, a2, b2, piece2);
    let (m3, cast3, _) = judge(&mut app, ground, 10, vec![boxed(a3, on_b(x), None, 5)]);
    let hit3 = cast3.first().map(|(_, h)| *h);
    laws.check(
        m1[0] == Some(1) && m2[0] == Some(1) && m3[0].is_none(),
        || format!("{CACHE_LAW}: GATE broken: first answers {m1:?} {m2:?} {m3:?}"),
    );
    laws.check(
        hit1.is_some_and(|h| h.hit == Some(piece1) && h.pose.is_some())
            && hit3.is_some_and(|h| h.hit == Some(body_x)),
        || format!("{CACHE_LAW}: GATE broken: first rays {hit1:?} {hit3:?}"),
    );
    // Member 1 moves its piece, member 3 moves its body and puts rubble in its place.
    let world = app.world_mut();
    world
        .get_mut::<Transform>(piece1)
        .expect("piece")
        .translation = b1 + away;
    world
        .get_mut::<Transform>(body_x)
        .expect("body")
        .translation = x + away;
    let rubble = cube(world, x);
    world.entity_mut(rubble).insert(RubbleRoot {
        building: Entity::PLACEHOLDER,
    });
    settle(&mut app);
    let members = [
        (
            "moved piece",
            vec![
                boxed(a1, on_b(b1), hit1, 5),
                boxed(piece1, b1 + away, None, 15),
            ],
        ),
        (
            "re-slept",
            vec![
                boxed(a2, on_b(b2) + away, hit2, 15),
                boxed(piece2, b2, None, 5),
            ],
        ),
        ("moved body", vec![boxed(a3, on_b(x), hit3, 5)]),
    ];
    let want = [None, None, Some(0)];
    for ((name, boxes), want) in members.into_iter().zip(want) {
        let (got, _, fresh) = judge(&mut app, ground, 20, boxes);
        laws.check(got == fresh, || {
            format!("{CACHE_LAW}: {name}: cached {got:?}, fresh {fresh:?}")
        });
        laws.check(fresh[0] == want, || {
            format!("{CACHE_LAW}: GATE broken: {name}: fresh {fresh:?}, built for {want:?}")
        });
    }
    laws.0
}
