//! Zone-wake gates of model C (TASK-024), headless, release:
//! - G2 zone wake (city on, seed 42, the deterministic start): one building per height class hit
//!   at its facade on the ground floor and on a middle floor, radius 3 and 6 m, no push. The
//!   corpus is the non-severing cases of the oracle (a zone that cuts the static part from the
//!   ground waits for the island slice). Per case the oracle zone is dynamic with its block masses,
//!   the rest stays in the compound, one wake per hit, the oracle weld count, other buildings
//!   untouched; armed and left 10 s: no weld breaks and the break record equals `JointBroken`;
//!   the building's meshes hold its static blocks only.
//! - G2b whole building: a hit covering a small standalone tower wakes every block; the root keeps
//!   only its sentinel; no plugin failure.
//! - G2c whole building after a first hit: the welds of the first zone that named the root come
//!   back between the bonds' current ends, armed; no plugin failure.
//! - G4 second hit overlapping the first zone's edge: both zones dynamic, two wakes, the first
//!   zone's root welds back and armed, no weld names a despawned entity, gravity back on every
//!   zone body; no `UsedByConstraint` or other plugin failure.
//!
//! Sabotage: `tests/it/model_c_zone_sabotage.rs`.
//! Run: `cargo test -p game --release --test city model_c_zone:: -- --nocapture`, then `grep -o "GATE .*"`.

use crate::common;
use crate::model_c_gates;

use bevy::prelude::*;
use common::model_c::{
    city_app, city_lock, facade_point, hit, rest_off, run_until, run_until_compounds,
};
use common::{c_setup, oracle, steps};
use game::building_mesh::BuildingMesh;
use game::city::{Building, BuildingIndex};
use model_c_gates::scenes::{
    HOLD_STEPS, finish, first_zone, g2b_scene, g4_hits, g4_scene, outs, profile, root_bonds, scene,
    set_radius, severs, union, wait_armed,
};
use model_c_gates::zone::{
    Case, check_rewelded, check_whole, check_zones, oracle_zone, weld_count,
};
use std::sync::Arc;
use structure::{BlockKind, Structure};

// ---- G2: city corpus ----------------------------------------------------------------------------

/// A name and a floor-count predicate.
type HeightClass = (&'static str, fn(u32) -> bool);

/// The first building (index order) of each height class with a hit at local x 0 on its ground or
/// middle level, at the smallest distance outside the facade, that wakes a non-empty, non-severing
/// zone with `radius` and reaches no other building: (index, center, oracle zone blocks). Close to
/// the facade a zone takes a slab or a host column without all it carries and severs.
fn city_corpus(structures: &[Structure], middle: bool, radius: f32) -> Vec<(u32, Vec3, Vec<u32>)> {
    let reach = |s: &Structure| {
        s.blocks()
            .iter()
            .map(|b| b.center.xz().length() + b.half_extents.xz().length())
            .fold(0.0f32, f32::max)
    };
    let floors = |s: &Structure| s.blocks().iter().map(|b| b.level).max().unwrap_or(0) + 1;
    let classes: [HeightClass; 4] = [
        ("low", |f| f <= 4),
        ("mid", |f| (5..=12).contains(&f)),
        ("high", |f| (13..=29).contains(&f)),
        ("tower", |f| f >= 30),
    ];
    let mut out = Vec::new();
    for (name, class) in classes {
        let found = structures.iter().enumerate().find_map(|(i, s)| {
            let f = floors(s);
            if !class(f) {
                return None;
            }
            let level = if middle { f / 2 } else { 0 };
            let intact = s.intact_state();
            outs(radius).find_map(|out| {
                let center = facade_point(s, level, 0.0, out);
                let lonely = structures.iter().enumerate().all(|(j, o)| {
                    j == i || o.frame().translation.xz().distance(center.xz()) > reach(o) + radius
                });
                let zone = oracle_zone(s, &intact, center, radius).blocks;
                (lonely && !zone.is_empty() && !severs(s, &zone))
                    .then_some((i as u32, center, zone))
            })
        });
        let found = found.unwrap_or_else(|| {
            panic!("GATE BROKEN: no {name} building for middle={middle} radius={radius}")
        });
        out.push(found);
    }
    out
}

fn g2_city(middle: bool, radius: f32) {
    let _lock = city_lock();
    let mut setup = rest_off(c_setup());
    setup.destruction.hit.radius = radius;
    let (_, structures) = oracle(&setup);
    let corpus = city_corpus(&structures, middle, radius);
    let mut app = city_app(setup, 1);
    run_until_compounds(&mut app);
    let index = app.world().resource::<BuildingIndex>().0.clone();
    let mut cases = Vec::new();
    for &(i, center, ref zone) in &corpus {
        hit(&mut app, center, Vec3::ZERO);
        let root = index[i as usize];
        assert!(
            app.world().get::<Building>(root).is_some(),
            "GATE BROKEN: building {i}"
        );
        cases.push(Case {
            root,
            structure: Arc::new(structures[i as usize].clone()),
            woken: zone.clone(),
            hits: 1,
            welds: weld_count(&structures[i as usize], zone),
        });
    }
    let roots: Vec<Entity> = cases.iter().map(|c| c.root).collect();
    let start = steps(&app);
    app.update();
    wait_armed(&mut app, &roots, "G2");
    let armed_at = steps(&app);
    check_zones(&mut app, &cases, true).unwrap_or_else(|e| panic!("G2 at arming:\n{e}"));
    run_until(&mut app, HOLD_STEPS, |_| false);
    check_zones(&mut app, &cases, true).unwrap_or_else(|e| panic!("G2 after 10 s:\n{e}"));
    // The render consumes the state: each hit building's meshes hold its static blocks only.
    for case in &cases {
        let world = app.world_mut();
        let boxes: u32 = world
            .query::<(&BuildingMesh, &ChildOf)>()
            .iter(world)
            .filter(|(_, c)| c.parent() == case.root)
            .map(|(m, _)| m.boxes)
            .sum();
        let want = case.structure.blocks().len() - case.woken.len();
        assert_eq!(boxes as usize, want, "G2 meshes: static boxes");
    }
    for (&(i, _, ref zone), case) in corpus.iter().zip(&cases) {
        let floors = case
            .structure
            .blocks()
            .iter()
            .map(|b| b.level)
            .max()
            .unwrap_or(0)
            + 1;
        println!(
            "GATE zone profile={} building={i} floors={floors} middle={middle} radius={radius} \
             blocks={} welds={} hit_step={start} armed_step={armed_at} held_steps={HOLD_STEPS}",
            profile(),
            zone.len(),
            case.welds
        );
    }
}

#[test]
fn g2_zone_wake_ground_floor_radius_3() {
    g2_city(false, 3.0);
}

#[test]
fn g2_zone_wake_middle_floor_radius_3() {
    g2_city(true, 3.0);
}

#[test]
fn g2_zone_wake_ground_floor_radius_6() {
    g2_city(false, 6.0);
}

#[test]
fn g2_zone_wake_middle_floor_radius_6() {
    g2_city(true, 6.0);
}

#[test]
fn g2b_whole_building() {
    let mut sc = g2b_scene();
    finish(&mut sc, "G2b");
    check_whole(&mut sc.app, sc.root, &sc.s).unwrap_or_else(|e| panic!("G2b:\n{e}"));
    println!(
        "GATE whole profile={} blocks={} bonds={}",
        profile(),
        sc.s.blocks().len(),
        sc.s.bonds().len()
    );
}

#[test]
fn g2c_whole_building_after_a_first_hit() {
    let mut sc = scene(3, (2, 1));
    let a = first_zone(&mut sc);
    let named = root_bonds(&sc.s, &a);
    set_radius(&mut sc.app, 40.0);
    let center = sc.s.frame().translation + Vec3::Y * 5.0;
    hit(&mut sc.app, center, Vec3::ZERO);
    finish(&mut sc, "G2c");
    check_whole(&mut sc.app, sc.root, &sc.s).unwrap_or_else(|e| panic!("G2c whole:\n{e}"));
    check_rewelded(&mut sc.app, sc.root, &sc.s, &named)
        .unwrap_or_else(|e| panic!("G2c re-welded:\n{e}"));
    println!(
        "GATE whole_after_hit profile={} first_zone={} rewelded={}",
        profile(),
        a.len(),
        named.len()
    );
}

#[test]
fn g4_second_hit_on_the_same_building() {
    let mut sc = g4_scene();
    let (a, b, named) = g4_hits(&mut sc);
    finish(&mut sc, "G4");
    let woken = union(&a, &b);
    let case = Case {
        root: sc.root,
        structure: Arc::clone(&sc.s),
        welds: weld_count(&sc.s, &woken),
        woken,
        hits: 2,
    };
    check_zones(&mut sc.app, &[case], false).unwrap_or_else(|e| panic!("G4 zones:\n{e}"));
    check_rewelded(&mut sc.app, sc.root, &sc.s, &named)
        .unwrap_or_else(|e| panic!("G4 re-welded:\n{e}"));
    let kinds = |z: &[u32]| {
        z.iter()
            .filter(|&&i| sc.s.blocks()[i as usize].kind == BlockKind::Column)
            .count()
    };
    println!(
        "GATE second_hit profile={} a={} (columns {}) b={} (columns {}) rewelded={}",
        profile(),
        a.len(),
        kinds(&a),
        b.len(),
        kinds(&b),
        named.len()
    );
}

/// Despawning a damaged root takes its zone bodies and welds along (the `BuildingDamage` hook);
/// the native world keeps only the fixed bodies, settled.
#[test]
fn g4_despawned_building_leaves_no_orphans() {
    let mut sc = g4_scene();
    g4_hits(&mut sc);
    finish(&mut sc, "G4");
    sc.app.world_mut().despawn(sc.root);
    sc.app.update();
    sc.app.update();
    let world = sc.app.world_mut();
    let zone = world
        .query::<&game::destruction::ZoneBlock>()
        .iter(world)
        .count();
    let welds = world
        .query::<&game::destruction::DestructionWeld>()
        .iter(world)
        .count();
    assert_eq!((zone, welds), (0, 0), "zone bodies and welds left");
    model_c_gates::check_ownership(
        &mut sc.app,
        game::proving_ground::config::FIXED_BODIES as usize,
    )
    .unwrap_or_else(|e| panic!("after the despawn:\n{e}"));
}
