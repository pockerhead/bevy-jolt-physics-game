//! The hero pushes debris: a stack of concrete cubes and the pieces of a real collapse, with the
//! shipped `max_strength`; without its inner body and with strength 0 it pushes nothing. The
//! strength ladder (`strength_ladder_probe`, ignored) measured the shipped default.

use super::{
    BodySample, Tracked, Verdict, centroid, concrete, drive, hero_app, place, respawn_hero,
    resting_y, spawn_stack, stand, stand_in, walk,
};
use crate::TOWER_SITE;
use crate::common::model_c::{rest_off, spawn_tower, tower};
use crate::common::model_d::{d_setup, undermine, wait_precompute};
use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use game::config::GameSetup;
use game::destruction::stress::FragmentBody;
use oxijolt_bevy::JoltEntities;
use std::sync::Arc;

/// The -X face of the gate's stack; the hero's centre starts at x = 0, 2 m in front of it.
pub const STACK_FACE: f32 = 2.0;
/// Ticks the stack settles before the hero walks in.
const SETTLE_TICKS: usize = 64;
/// Ticks the hero walks into the stack.
const PUSH_TICKS: usize = 192;
/// Ticks the collapse of the pile scene settles.
const PILE_SETTLE_TICKS: usize = 640;
/// Pieces within this distance of the hero's path (x/z) form the pushed set, m.
const PATH_BAND: f32 = 2.0;

/// What the hero did to the stack.
#[derive(Debug)]
pub struct StackOutcome {
    /// Centroid motion along +X over the walk, m.
    pub travel: f32,
    /// Horizontal centroid motion over the walk, m.
    pub moved: f32,
    pub hero_travel: f32,
    pub hero_max_x: f32,
    /// Fastest stack body over the settle and the walk, m/s.
    pub fastest: f32,
    pub radius: f32,
    pub speed: f32,
}

/// The stack scene on `setup`: the stack settles `SETTLE_TICKS`, then the hero walks +X into it
/// for `PUSH_TICKS`. `bare` replaces the hero by one without an inner body (same config otherwise).
pub fn stack_scene(setup: GameSetup, bare: bool) -> StackOutcome {
    let material = concrete(&setup);
    let (mut app, mut hero) = hero_app(setup, 1);
    if bare {
        let bare = stand_in(&app).controller().with_inner_body(None);
        hero = respawn_hero(&mut app, bare);
    }
    let rest = resting_y(&app);
    place(&mut app, hero, Vec3::new(0.0, rest, 0.0));
    spawn_stack(&mut app, STACK_FACE, 0, material);
    let (_, settle) = drive(&mut app, SETTLE_TICKS, Box::new(|_| default()));
    stand(&mut app);
    let (track, bodies) = drive(&mut app, PUSH_TICKS, walk(Vec2::X));
    super::check_quiet(&app, "stack");
    let before = centroid(settle.last().expect("ticks"));
    let after = centroid(bodies.last().expect("ticks"));
    assert_eq!(
        bodies.first().map(Vec::len),
        Some(8),
        "GATE broken: the stack has no 8 bodies"
    );
    let fastest = settle
        .iter()
        .chain(&bodies)
        .flatten()
        .map(|b: &BodySample| b.velocity.length())
        .fold(0.0, f32::max);
    let s = stand_in(&app);
    StackOutcome {
        travel: after.x - before.x,
        moved: (after - before).xz().length(),
        hero_travel: track.last().expect("ticks").at.x - track[0].at.x,
        hero_max_x: track.iter().map(|h| h.at.x).fold(f32::MIN, f32::max),
        fastest,
        radius: s.radius,
        speed: s.speed,
    }
}

/// What the hero did to the pieces of a real collapse.
#[derive(Debug)]
pub struct PileOutcome {
    /// Pieces with a body at the walk's start.
    pub total: usize,
    /// Pieces within `PATH_BAND` of the path at the walk's start.
    pub set: usize,
    /// Horizontal motion of their centroid over the walk (pieces still alive at the end), m.
    pub travel: f32,
    /// Fastest piece of the set over the walk, m/s.
    pub fastest: f32,
    pub lost: usize,
}

/// `rest_off(setup)`, a t3x1x1 tower at `TOWER_SITE` undermined on both level-0 rows and settled
/// `PILE_SETTLE_TICKS` (the pieces fly out along ±X); the hero walks +X along the centroid's z from
/// 3 m outside the outermost -X piece toward the centroid, and on 2 m past it.
pub fn pile_scene(setup: GameSetup) -> PileOutcome {
    let setup = rest_off(setup);
    let s = tower(&setup, 3, (1, 1), TOWER_SITE);
    let (mut app, hero) = hero_app(setup, 1);
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    wait_precompute(&mut app, root);
    let rows = undermine(&mut app, &s, 1.0) + undermine(&mut app, &s, -1.0);
    assert!(rows > 0, "GATE broken: no level-0 columns");
    for _ in 0..PILE_SETTLE_TICKS {
        app.update();
    }
    let pieces = live_pieces(&mut app);
    assert!(
        !pieces.is_empty(),
        "GATE broken: the collapse left no pieces"
    );
    let mid = pieces.iter().map(|p| p.1).sum::<Vec3>() / pieces.len() as f32;
    let total = pieces.len();
    let near_x = pieces.iter().map(|p| p.1.x).fold(f32::INFINITY, f32::min);
    let rest = resting_y(&app);
    let start = Vec3::new(near_x - 3.0, rest, mid.z);
    let step = stand_in(&app).speed * super::dt(&app);
    let ticks = ((mid.x + 2.0 - start.x) / step).ceil() as usize;
    let end = start + Vec3::X * step * ticks as f32;
    let in_band = |p: Vec3| {
        let along = p.x.clamp(start.x, end.x);
        Vec2::new(p.x - along, p.z - start.z).length() <= PATH_BAND
    };
    let set: Vec<(Entity, Vec3)> = pieces.into_iter().filter(|p| in_band(p.1)).collect();
    for (i, (e, _)) in set.iter().enumerate() {
        app.world_mut().entity_mut(*e).insert(Tracked(i as u32));
    }
    place(&mut app, hero, start);
    stand(&mut app);
    let before: Vec<(Entity, Vec3)> = set
        .iter()
        .map(|(e, _)| {
            (
                *e,
                app.world().get::<Transform>(*e).expect("piece").translation,
            )
        })
        .collect();
    let (_, bodies) = drive(&mut app, ticks, walk(Vec2::X));
    super::check_quiet(&app, "pile");
    let mut from = Vec3::ZERO;
    let mut to = Vec3::ZERO;
    let mut alive = 0;
    for (e, p) in &before {
        if let Some(t) = app.world().get::<Transform>(*e) {
            from += *p;
            to += t.translation;
            alive += 1;
        }
    }
    let travel = if alive > 0 {
        ((to - from) / alive as f32).xz().length()
    } else {
        0.0
    };
    let fastest = bodies
        .iter()
        .flatten()
        .map(|b| b.velocity.length())
        .fold(0.0, f32::max);
    PileOutcome {
        total,
        set: set.len(),
        travel,
        fastest,
        lost: set.len() - alive,
    }
}

/// Every fragment piece with a native body and its translation.
fn live_pieces(app: &mut App) -> Vec<(Entity, Vec3)> {
    let all: Vec<(Entity, Vec3)> = {
        let world = app.world_mut();
        world
            .query_filtered::<(Entity, &Transform), With<FragmentBody>>()
            .iter(world)
            .map(|(e, t)| (e, t.translation))
            .collect()
    };
    all.into_iter()
        .filter(|(e, _)| {
            let e = *e;
            app.world_mut()
                .run_system_once(move |b: JoltEntities| b.body_of(e).is_some())
                .expect("JoltEntities")
        })
        .collect()
}

/// A: the shipped hero walks into a 2 x 2 x 2 stack of 0.8 m concrete cubes (1165 kg each, the
/// shipped density and friction): the centroid moves at least 1 m along +X, and no cube is ever
/// faster than twice the commanded speed (a sanity law). B: a hero without its inner body and with
/// `max_strength` 0 does not move the stack (< 0.05 m) and stays behind its face: the push of A
/// comes from the character's strength. C: the pieces of a real t3x1x1 collapse (rest merge off)
/// within 2 m of the hero's path move at least 0.5 m (at least 8 pieces in that set). Picked on
/// the shipped `stand_in` (`max_strength` from the strength ladder, `scratch/s3b-strength-ladder.md`).
/// Sabotages: `controller()` without `.with_max_strength` (A and C red); `controller()` with a
/// fixed strength instead of the config's (B red).
#[test]
fn hero_pushes_a_debris_stack() {
    let mut v = Verdict::default();
    let a = stack_scene(d_setup(), false);
    println!("GATE push A {a:?}");
    v.check(a.travel >= 1.0, || {
        format!("A: the stack moved {:.3} m along +X, want >= 1", a.travel)
    });
    v.check(a.fastest <= 2.0 * a.speed, || {
        format!(
            "A: a cube reached {:.2} m/s, over twice the commanded {}",
            a.fastest, a.speed
        )
    });

    let mut setup = d_setup();
    setup.proving_ground.stand_in.max_strength = 0.0;
    let b = stack_scene(setup, true);
    println!("GATE push B {b:?}");
    v.check(b.moved < 0.05, || {
        format!(
            "B: strength 0 without the inner body moved the stack {:.4} m",
            b.moved
        )
    });
    v.check(b.hero_max_x + b.radius <= STACK_FACE + 0.01, || {
        format!(
            "B: the hero reached x {:.4}, past the stack face {STACK_FACE}",
            b.hero_max_x
        )
    });

    let c = pile_scene(d_setup());
    println!("GATE push C {c:?}");
    assert!(c.set >= 8, "GATE broken: C: {} pieces on the path", c.set);
    v.check(c.travel >= 0.5, || {
        format!(
            "C: the pieces on the path moved {:.3} m, want >= 0.5",
            c.travel
        )
    });
    v.assert("hero_pushes_a_debris_stack");
}

/// The strength ladder: for each `max_strength`, the stack scene (A), the pile scene (C) and the
/// plough scene's kick (pieces born next to the hero). Prints `LADDER` lines.
#[test]
#[ignore]
fn strength_ladder_probe() {
    for strength in [3e3f32, 1e4, 3e4, 1e5, 3e5, 9e5] {
        let mut setup = d_setup();
        setup.proving_ground.stand_in.max_strength = strength;
        let a = stack_scene(setup, false);
        let mut setup = d_setup();
        setup.proving_ground.stand_in.max_strength = strength;
        let b = pile_scene(setup);
        let mut setup = d_setup();
        setup.proving_ground.stand_in.max_strength = strength;
        let c = super::plough::plough_scene(setup, None);
        println!(
            "LADDER strength={strength:e} a_travel={:.3} a_hero_travel={:.3} a_fastest={:.3} b_total={} b_set={} b_travel={:.3} b_fastest={:.3} b_lost={}",
            a.travel, a.hero_travel, a.fastest, b.total, b.set, b.travel, b.fastest, b.lost
        );
        println!("LADDER strength={strength:e} c {c:?}");
    }
    // Strength 0 with the inner body: what the inner body alone does to the stack.
    let mut setup = d_setup();
    setup.proving_ground.stand_in.max_strength = 0.0;
    let a = stack_scene(setup, false);
    println!(
        "LADDER strength=0 inner_body a_travel={:.3} a_hero_travel={:.3} a_fastest={:.3}",
        a.travel, a.hero_travel, a.fastest
    );
}
