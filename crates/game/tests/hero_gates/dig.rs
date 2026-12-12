//! The hero digs out of a pile: debris that comes to rest next to it stays dynamic
//! (`stand_in.no_merge_radius_m`, `destruction::live_zone`), so it walks out of a collapse that
//! buried it.

use super::{Verdict, drive, hero_app, place, resting_y, stand, walk};
use crate::TOWER_SITE;
use crate::common::model_c::{spawn_tower, tower};
use crate::common::model_d::{
    d_setup, undermine, wait_precompute, walk_audit_laws, with_piece_audit,
};
use bevy::prelude::*;
use game::config::GameSetup;
use game::destruction::RubbleBlock;
use game::destruction::stress::{FragmentBody, RubbleFragment};
use oxijolt_bevy::LinearVelocity;
use std::sync::Arc;

/// Ticks the collapse settles over the hero (harness bound: every piece has come to rest and the
/// rest merge has run).
const SETTLE_TICKS: usize = 1920;
/// Ticks the hero walks out.
const WALK_TICKS: usize = 256;
/// Ticks the scene settles after the walk (harness bound: what the hero left comes to rest and the
/// rest merge has run).
const AFTER_TICKS: usize = 640;

/// What the collapse did around the hero, and how far the hero got out.
#[derive(Debug)]
pub struct DigOutcome {
    /// Radius of the law's cylinder around the hero's axis (capsule radius plus the shipped
    /// `no_merge_radius_m`), m.
    pub zone: f32,
    /// Pieces still dynamic at the end of the settle within the cylinder.
    pub live_in_zone: usize,
    /// Fastest live piece at the end of the settle, m/s.
    pub fastest: f32,
    /// Rubble children (pieces and blocks) in the whole scene, and those whose centre lies within
    /// the cylinder above the hero's feet (first few listed).
    pub rubble: usize,
    pub rubble_in_zone: usize,
    pub first_in_zone: Vec<String>,
    /// The hero's horizontal drift over the settle, m.
    pub drift: f32,
    /// The hero's horizontal travel over the walk, m.
    pub out: f32,
    /// Pieces still dynamic in the cylinder `AFTER_TICKS` after the walk (the hero is gone).
    pub left_live: usize,
}

/// A t3x1x1 tower (a 4 x 4 m box of corner columns, wall panels and windows) stands at
/// `TOWER_SITE` around the hero, which stands `offset` (x, z) from its axis (the hero passes
/// through building compounds); both level-0 column rows are demolished, the walls come down
/// around the hero and the scene settles `SETTLE_TICKS` with the shipped rest merge; then the hero
/// walks along `axis` (a `StandInIntent::axis`, yaw 0) for `WALK_TICKS`. `no_merge_radius_m` is
/// set to `radius` (the shipped value with `None`).
pub fn dig_scene(
    mut setup: GameSetup,
    radius: Option<f32>,
    offset: Vec2,
    axis: Vec2,
) -> DigOutcome {
    let shipped = setup.proving_ground.stand_in.clone();
    if let Some(r) = radius {
        setup.proving_ground.stand_in.no_merge_radius_m = r;
    }
    let s = tower(&setup, 3, (1, 1), TOWER_SITE);
    let (mut app, hero) = hero_app(setup, 1);
    let rest = resting_y(&app);
    let site = TOWER_SITE + offset;
    place(&mut app, hero, Vec3::new(site.x, rest, site.y));
    stand(&mut app);
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    wait_precompute(&mut app, root);
    let rows = undermine(&mut app, &s, 1.0) + undermine(&mut app, &s, -1.0);
    assert!(rows > 0, "GATE broken: no level-0 columns");
    let start = app
        .world()
        .get::<Transform>(hero)
        .expect("hero")
        .translation;
    for _ in 0..SETTLE_TICKS {
        app.update();
    }
    super::check_quiet(&app, "dig settle");
    let at = app
        .world()
        .get::<Transform>(hero)
        .expect("hero")
        .translation;
    let zone = shipped.radius + shipped.no_merge_radius_m;
    let foot = at.y - shipped.half_height - shipped.radius;
    let inside = |p: Vec3| p.y > foot && (p - at).xz().length() < zone;
    let world = app.world_mut();
    let pieces: Vec<(Vec3, f32)> = world
        .query_filtered::<(&Transform, &LinearVelocity), With<FragmentBody>>()
        .iter(world)
        .map(|(t, v)| (t.translation, v.0.length()))
        .collect();
    let mut rubble: Vec<(String, Vec3)> = world
        .query::<(&RubbleFragment, &Transform)>()
        .iter(world)
        .map(|(r, t)| (format!("piece {}/{}", r.block, r.piece), t.translation))
        .collect();
    rubble.extend(
        world
            .query::<(&RubbleBlock, &Transform)>()
            .iter(world)
            .map(|(r, t)| (format!("block {}", r.block), t.translation)),
    );
    rubble.sort_by(|a, b| a.0.cmp(&b.0));
    let in_zone: Vec<String> = rubble
        .iter()
        .filter(|(_, p)| inside(*p))
        .map(|(n, p)| format!("{n} at {p:.2}"))
        .collect();
    let (track, _) = drive(&mut app, WALK_TICKS, walk(axis));
    super::check_quiet(&app, "dig walk");
    let end = track.last().expect("ticks").at;
    for _ in 0..AFTER_TICKS {
        app.update();
    }
    super::check_quiet(&app, "dig after");
    let world = app.world_mut();
    let left_live = world
        .query_filtered::<&Transform, With<FragmentBody>>()
        .iter(world)
        .filter(|t| inside(t.translation))
        .count();
    DigOutcome {
        zone,
        live_in_zone: pieces.iter().filter(|(p, _)| inside(*p)).count(),
        fastest: pieces.iter().map(|p| p.1).fold(0.0, f32::max),
        rubble: rubble.len(),
        rubble_in_zone: in_zone.len(),
        first_in_zone: in_zone.into_iter().take(4).collect(),
        drift: (at - start).xz().length(),
        out: (end - at).xz().length(),
        left_live,
    }
}

/// Members: the hero at the tower's axis walks out along -Z, the hero 0.9 m toward the -X wall
/// walks out along -X. Each: the walls (centres 1.1-2.0 m from the hero) come to rest, every
/// piece left dynamic is slower than 0.05 m/s, at least one of them within the cylinder of the
/// capsule radius plus the shipped `no_merge_radius_m` around the hero, from its feet up; no
/// rubble child (piece or block) has its centre in that cylinder; and the hero gets at least 6 m
/// away within `WALK_TICKS`. The -X member: `AFTER_TICKS` later no piece is dynamic in that
/// cylinder any more (what the hero left merged). Not the axis member: the hero shoves a column
/// and a window into a leaning pair that the rest merge's support rule (a ray down from each
/// centre) does not find on the ground; they sleep dynamic 16 m from the hero, out of its zone
/// (2 pieces, still there after 60 s). Witness: with `no_merge_radius_m` 0 the walls in the
/// cylinder merge and the hero at the axis stays within 2 m (the walls cage it). Picked on the
/// shipped `no_merge_radius_m` 2 (`dig_radius_probe`: 0, 0.5 and 1 leave the hero caged 1.47 m
/// from its start, 1.5, 2 and 3 let it out 16.2 m) and the shipped `destruction.ron` lifetime.
/// Sabotages: `no_merge_radius_m` 0 in `proving_ground.ron` (red: caged, nothing held in the
/// cylinder); the piece rest merge without the zone check (red: 8 and 6 walls merged in the
/// cylinder, caged). The -X member's merge after the walk has no sabotage: recording a held piece
/// as unsupported stays green there, the walk wakes the pieces and they are judged again. Both
/// members run with the piece walk audit (`stress::walk_audit`): the walk equals the full walk at
/// every building tick and skips settled pieces.
#[test]
fn hero_digs_out_of_a_collapse() {
    let mut v = Verdict::default();
    for (name, offset, axis, merges_after) in [
        ("axis", Vec2::ZERO, Vec2::Y, false),
        ("near -X wall", Vec2::new(-0.9, 0.0), Vec2::NEG_X, true),
    ] {
        let (o, audit) = with_piece_audit(|| dig_scene(d_setup(), None, offset, axis));
        println!("GATE dig {name} {o:?} piece_walk {audit:?}");
        for law in walk_audit_laws(name, &audit) {
            v.check(false, || law);
        }
        assert!(
            o.rubble > 0,
            "GATE broken: {name}: the collapse merged nothing"
        );
        // The cylinder law is read at the hero's pose after the settle: the hero stood still.
        assert!(
            o.drift < 0.01,
            "GATE broken: {name}: the hero drifted {} m",
            o.drift
        );
        v.check(o.live_in_zone > 0, || {
            format!("{name}: no piece rests in the {:.2} m cylinder", o.zone)
        });
        v.check(o.fastest < 0.05, || {
            format!("{name}: a live piece moves at {:.3} m/s", o.fastest)
        });
        v.check(o.rubble_in_zone == 0, || {
            format!(
                "{name}: {} rubble children in the cylinder: {:?}",
                o.rubble_in_zone, o.first_in_zone
            )
        });
        v.check(o.out >= 6.0, || {
            format!("{name}: the hero got {:.2} m out, want >= 6", o.out)
        });
        v.check(!merges_after || o.left_live == 0, || {
            format!(
                "{name}: {} pieces still dynamic in the cylinder after the hero left",
                o.left_live
            )
        });
    }
    let w = dig_scene(d_setup(), Some(0.0), Vec2::ZERO, Vec2::Y);
    println!("GATE dig witness {w:?}");
    v.check(w.rubble_in_zone > 0 && w.out < 2.0, || {
        format!(
            "witness: with radius 0, {} rubble children in the cylinder and {:.2} m out: the scene does not cage the hero",
            w.rubble_in_zone, w.out
        )
    });
    v.assert("hero_digs_out_of_a_collapse");
}

/// Prints `DIG` lines for several `no_merge_radius_m`, the hero at the tower's axis walking -Z.
#[test]
#[ignore]
fn dig_radius_probe() {
    for r in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0] {
        let o = dig_scene(d_setup(), Some(r), Vec2::ZERO, Vec2::Y);
        println!("DIG radius {r} {o:?}");
    }
}
