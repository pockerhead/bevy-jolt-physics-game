//! The hero stands on and is blocked by static ground: a heap's walkable and steep slopes, the
//! rubble of a real collapse, and a rubble wall. Picked on the shipped `proving_ground.ron`
//! stand-in (`max_slope_deg` 50, step-up 0.4 m from oxijolt's defaults).

use super::{
    HeroSample, Verdict, drive, hero_app, place, ramp_parts, resting_y, spawn_heap, stand,
    stop_distance, walk,
};
use crate::common::model_c::{spawn_tower, tower};
use crate::common::model_d::{d_setup, structure_of, undermine, wait_precompute};
use crate::{CENSUS_TICKS, TOWER_SITE};
use bevy::prelude::*;
use game::destruction::stress::{FragmentBody, RubbleFragment};
use game::destruction::{RubbleBlock, RubbleRoot};
use oxijolt_bevy::oxijolt::{GroundState, ObjectLayer};
use std::sync::Arc;

/// The x of a heap ramp's foot; the hero starts 3 m before it.
const FOOT: f32 = 5.0;
/// Height of the heap tops, m.
const HEAP_HEIGHT: f32 = 3.0;
/// Ticks the hero walks at a heap or a wall (commanded 18 m at the shipped 6 m/s).
const WALK_TICKS: usize = 192;
/// Rise over the start the steep ramp allows: the 0.4 m step-up (oxijolt
/// `character/settings.rs:492`) plus 0.05 m.
const STEEP_RISE: f32 = 0.45;

/// The hero walks +X from 3 m before the foot of a `angle_deg` ramp up to a flat top; returns the
/// heap and the hero's ticks.
fn walk_at_heap(angle_deg: f32, top_len: f32) -> (App, Entity, Vec<HeroSample>, f32) {
    let (mut app, hero) = hero_app(d_setup(), 1);
    let (parts, _) = ramp_parts(FOOT, angle_deg, HEAP_HEIGHT, top_len);
    let heap = spawn_heap(&mut app, &parts, None);
    let rest = resting_y(&app);
    place(&mut app, hero, Vec3::new(FOOT - 3.0, rest, 0.0));
    stand(&mut app);
    let (track, _) = drive(&mut app, WALK_TICKS, walk(Vec2::X));
    (app, heap, track, rest)
}

/// The census scene (`layer_census_of_a_collapse`) run to its end, every fragment body despawned:
/// returns the App, the hero, and the centre and AABB top of the highest rubble child.
fn rubble_scene() -> (App, Entity, Vec3, f32) {
    let setup = d_setup();
    let s = tower(&setup, 5, (1, 1), TOWER_SITE);
    let (mut app, hero) = hero_app(setup, 1);
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    wait_precompute(&mut app, root);
    let rows = undermine(&mut app, &s, 1.0) + undermine(&mut app, &s, -1.0);
    assert!(rows > 0, "GATE broken: no level-0 columns");
    for _ in 0..CENSUS_TICKS {
        app.update();
    }
    let pieces: Vec<Entity> = {
        let world = app.world_mut();
        world
            .query_filtered::<Entity, With<FragmentBody>>()
            .iter(world)
            .collect()
    };
    for e in pieces {
        app.world_mut().despawn(e);
    }
    app.update();
    let structure = structure_of(&app, root);
    let world = app.world_mut();
    let roots: Vec<Entity> = world
        .query_filtered::<Entity, With<RubbleRoot>>()
        .iter(world)
        .collect();
    let mut best: Option<(Vec3, f32)> = None;
    for (parent, t, fragment, block) in world
        .query::<(
            &ChildOf,
            &Transform,
            Option<&RubbleFragment>,
            Option<&RubbleBlock>,
        )>()
        .iter(world)
    {
        if !roots.contains(&parent.parent()) {
            continue;
        }
        let half = match (fragment, block) {
            (Some(f), _) => f.half_extents,
            (None, Some(b)) => structure.blocks()[b.block as usize].half_extents,
            (None, None) => continue,
        } * t.scale.abs();
        let r = Mat3::from_quat(t.rotation);
        let top = t.translation.y
            + r.x_axis.y.abs() * half.x
            + r.y_axis.y.abs() * half.y
            + r.z_axis.y.abs() * half.z;
        if best.is_none_or(|(_, b)| top > b) {
            best = Some((t.translation, top));
        }
    }
    let (centre, top) = best.expect("GATE broken: the collapse left no rubble child");
    (app, hero, centre, top)
}

/// A: a 30 degree ramp to a flat top 3 m up (both children of one static root; the top is 12 m
/// long so the 18 m walk ends on it): the hero ends `OnGround` on the heap, its top's height plus
/// the resting y. B: a 60 degree ramp (over the 50 degree `max_slope_deg`) to the same height: the
/// hero never rises more than the step-up. C: the rubble of the census collapse (pieces
/// despawned): dropped 1 m above its highest child, the hero stands on the rubble root.
/// Sabotages: `max_slope_deg` 15 (A red), 70 (B red: the 60 degree ramp is walkable); the rubble
/// root spawned on `BUILDING` (C red).
#[test]
fn hero_stands_on_a_heap_and_walks_up_its_slope() {
    let mut v = Verdict::default();

    let (app, heap, track, rest) = walk_at_heap(30.0, 12.0);
    let last = *track.last().expect("ticks");
    println!(
        "GATE heap A end x={:.3} y={:.4} ground={:?} on_heap={}",
        last.at.x,
        last.at.y,
        last.ground,
        last.ground_entity == Some(heap)
    );
    v.check(
        last.ground == GroundState::OnGround && last.ground_entity == Some(heap),
        || {
            format!(
                "A: at the end the hero is {:?} on {:?}, not OnGround on the heap {heap:?} (x {:.3})",
                last.ground, last.ground_entity, last.at.x
            )
        },
    );
    v.check(last.at.y >= HEAP_HEIGHT + rest - 0.01, || {
        format!(
            "A: the hero ends at y {:.4}, the top is at {}",
            last.at.y,
            HEAP_HEIGHT + rest
        )
    });
    super::check_quiet(&app, "A");

    let (app, _, track, rest) = walk_at_heap(60.0, 4.0);
    let (worst, at) = track
        .iter()
        .map(|s| (s.at.y - rest, s.step))
        .fold((f32::MIN, 0), |a, b| if b.0 > a.0 { b } else { a });
    println!("GATE heap B max_rise={worst:.4} at step {at}");
    v.check(worst <= STEEP_RISE, || {
        format!(
            "B: the hero rose {worst:.4} m on the 60 degree ramp (step {at}), allowed {STEEP_RISE}"
        )
    });
    super::check_quiet(&app, "B");

    let (mut app, hero, centre, top) = rubble_scene();
    let s = super::stand_in(&app);
    let at = Vec3::new(centre.x, top + 1.0 + s.radius + s.half_height, centre.z);
    place(&mut app, hero, at);
    let (track, _) = drive(&mut app, 64, Box::new(|_| default()));
    let last = *track.last().expect("ticks");
    let on_rubble = last
        .ground_entity
        .is_some_and(|e| app.world().get::<RubbleRoot>(e).is_some());
    println!(
        "GATE heap C child_top={top:.3} dropped_from={:.3} end y={:.4} ground={:?} on_rubble={on_rubble}",
        at.y, last.at.y, last.ground
    );
    v.check(last.ground == GroundState::OnGround && on_rubble, || {
        format!(
            "C: at the end the hero is {:?} on {:?} (y {:.4}), not OnGround on a rubble root",
            last.ground, last.ground_entity, last.at.y
        )
    });
    super::check_quiet(&app, "C");
    v.assert("hero_stands_on_a_heap_and_walks_up_its_slope");
}

/// The layer of the gate's wall: none (`STATIC`). Sabotage: `Some(game::layers::BUILDING)`.
const WALL_LAYER: Option<ObjectLayer> = None;

/// A static 1 x 3 x 6 m wall with its face at x = 5; the hero walks +X from x = 0 for 192 ticks
/// (commanded 18 m): on no tick does it pass the stop distance (radius + padding, measured 0.420 by
/// `resting_pose_probe`), and it ends `OnGround`. Sabotage: the wall on `BUILDING` (red: the hero
/// passes).
#[test]
fn hero_is_blocked_by_a_rubble_wall() {
    let (mut app, hero) = hero_app(d_setup(), 1);
    let face = 5.0;
    spawn_heap(
        &mut app,
        &[(
            Vec3::new(0.5, 1.5, 3.0),
            Transform::from_xyz(face + 0.5, 1.5, 0.0),
        )],
        WALL_LAYER,
    );
    let rest = resting_y(&app);
    place(&mut app, hero, Vec3::new(0.0, rest, 0.0));
    stand(&mut app);
    let (track, _) = drive(&mut app, WALK_TICKS, walk(Vec2::X));
    let stop = stop_distance(&app);
    let max_x = track.iter().map(|s| s.at.x).fold(f32::MIN, f32::max);
    let last = track.last().expect("ticks");
    println!(
        "GATE wall max_x={max_x:.6} bound={:.6} end ground={:?}",
        face - stop + 0.01,
        last.ground
    );
    assert!(
        max_x <= face - stop + 0.01,
        "the hero reached x {max_x:.4}, the wall face is at {face} (stop distance {stop})"
    );
    assert_eq!(
        last.ground,
        GroundState::OnGround,
        "not on ground at the end"
    );
    super::check_quiet(&app, "wall");
}
