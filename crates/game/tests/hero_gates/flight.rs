//! Jump, double jump into flight, hover, fly and land on open ground, on the shipped
//! `proving_ground.ron` stand-in (`jump_speed` 9, `fall_gravity` 20, `flight_factor` 2,
//! `climb_speed` 8).

use super::{HeroSample, Plan, drive, hero_app, stand, stand_in};
use crate::common::model_d::d_setup;
use bevy::prelude::*;
use game::proving_ground::StandInIntent;
use oxijolt_bevy::oxijolt::GroundState;

/// A jump press on tick `at` of the script, idle otherwise.
fn press_at(ticks: &'static [u64]) -> Plan {
    Box::new(move |t| StandInIntent {
        jump: ticks.contains(&t),
        ..default()
    })
}

fn landed(s: &HeroSample) -> bool {
    s.ground == GroundState::OnGround && s.grounded
}

/// A jump: within 8 ticks the hero is 0.3 m up and not grounded; it lands within the arc's time
/// plus 16 ticks. A jump then a second press at the apex: flight; 32 idle ticks hover (y within
/// 1e-4); 32 forward ticks cover `speed * flight_factor` per second within 1e-3 m; Ctrl held, it
/// is `OnGround` and no longer flying within 200 ticks. Sabotage: `hero_velocity` without "landing
/// ends flight" (red: still flying on the ground).
#[test]
fn hero_jumps_flies_and_lands() {
    let (mut app, _) = hero_app(d_setup(), 1);
    stand(&mut app);
    let s = stand_in(&app);
    let dt = super::dt(&app);
    let start = app
        .world()
        .resource::<super::Track>()
        .hero
        .last()
        .expect("ticks")
        .at;
    let arc = (2.0 * s.jump_speed / s.fall_gravity / dt).ceil() as usize + 16;
    let (jump, _) = drive(&mut app, arc, press_at(&[0]));
    let up = jump[..8]
        .iter()
        .any(|h| h.at.y >= start.y + 0.3 && !h.grounded);
    assert!(up, "jump: not 0.3 m up and airborne within 8 ticks");
    let airborne = jump.iter().position(|h| !h.grounded).expect("airborne");
    let land = jump[airborne..].iter().position(landed);
    println!("GATE flight jump airborne_at={airborne} landed_after={land:?} of {arc}");
    assert!(land.is_some(), "jump: did not land within {arc} ticks");
    stand(&mut app);

    let apex = (s.jump_speed / s.fall_gravity / dt).round() as u64;
    let presses: &'static [u64] = Box::leak(vec![0, apex].into_boxed_slice());
    let (rise, _) = drive(&mut app, apex as usize + 1, press_at(presses));
    let top = *rise.last().expect("ticks");
    assert!(top.flying, "double jump: not flying after the second press");
    let (hover, _) = drive(&mut app, 32, Box::new(|_| default()));
    let drift = hover
        .iter()
        .map(|h| (h.at.y - top.at.y).abs())
        .fold(0.0, f32::max);
    assert!(drift <= 1e-4, "hover: y drifted {drift:.2e} m");
    let from = hover.last().expect("ticks").at;
    let (fly, _) = drive(&mut app, 32, super::walk(Vec2::Y));
    let covered = (fly.last().expect("ticks").at - from).xz().length();
    let want = s.speed * s.flight_factor * 32.0 * dt;
    assert!(
        (covered - want).abs() <= 1e-3,
        "flight: covered {covered:.5} m in 32 ticks, want {want:.5}"
    );
    assert!(
        fly.iter().all(|h| h.flying),
        "flight: flight ended in the air"
    );
    let (descend, _) = drive(
        &mut app,
        200,
        Box::new(|_| StandInIntent {
            down: true,
            ..default()
        }),
    );
    let ended = descend
        .iter()
        .position(|h| h.ground == GroundState::OnGround && !h.flying);
    println!(
        "GATE flight apex={apex} top_y={:.4} drift={drift:.2e} covered={covered:.5} landed_at={ended:?}",
        top.at.y
    );
    assert!(
        ended.is_some(),
        "landing: still flying or off the ground after 200 ticks of Ctrl"
    );
    super::check_quiet(&app, "flight");
}
