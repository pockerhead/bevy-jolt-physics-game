//! Sabotage of the zone-wake gates (`tests/city/model_c_zone.rs`): each test perturbs the world (never
//! the code or a verdict) and asserts that the named law of `tests/model_c_gates/zone.rs` goes red.
//! The synthetic scenes stand in for the city corpus of G2: the laws are the same functions.
//!
//! Run: `cargo test -p game --release --test it model_c_zone_sabotage::`

use crate::common;
use crate::model_c_gates;

use bevy::prelude::*;
use common::model_c::{damage, run_until};
use common::{body_of, steps};
use game::destruction::{CompoundSentinel, DestructionLog, DestructionWeld, LogEntry, ZoneBlock};
use model_c_gates::QUIET_LAW;
use model_c_gates::scenes::{
    HOLD_STEPS, Scene, finish, first_zone, g2b_scene, g4_hits, g4_scene, scene, union,
};
use model_c_gates::zone::{
    BREAK_LAW, Case, MASS_LAW, RECORD_LAW, REWELD_LAW, check_rewelded, check_whole, check_zones,
    weld_count,
};
use oxijolt_bevy::oxijolt::{FixedConstraintSettings, RVec3, Vec3 as JoltVec3};
use oxijolt_bevy::{BreakableJoint, ExternalImpulse, FixedJoint, Mass};
use std::sync::Arc;

fn red<T: std::fmt::Debug>(result: Result<T, String>, law: &str, also: Option<&str>) {
    match result {
        Err(e) => {
            assert!(e.contains(law), "expected {law:?} red, got:\n{e}");
            if let Some(also) = also {
                assert!(e.contains(also), "expected {also:?} in:\n{e}");
            }
        }
        Ok(report) => panic!("sabotage stayed green on {law:?}: {report:?}"),
    }
}

fn case(sc: &Scene, woken: Vec<u32>, hits: usize) -> Case {
    Case {
        root: sc.root,
        structure: Arc::clone(&sc.s),
        welds: weld_count(&sc.s, &woken),
        woken,
        hits,
    }
}

/// A weld naming the root spawned right after B's op starts blocks B's detach
/// (`UsedByConstraint`).
#[test]
fn a_weld_on_the_root_during_the_second_wake_breaks_g4() {
    let mut sc = g4_scene();
    let (a, b, _) = g4_hits(&mut sc);
    let root = sc.root;
    assert!(
        run_until(&mut sc.app, 64, |app| damage(app, root)
            .is_some_and(|d| d.op.is_some())),
        "GATE BROKEN: B's op never started"
    );
    let world = sc.app.world_mut();
    let zone_body = world
        .query::<(Entity, &ZoneBlock)>()
        .iter(world)
        .find(|(_, z)| z.building == root)
        .map(|(e, _)| e)
        .expect("GATE BROKEN: no zone body of A");
    let settings = FixedConstraintSettings::new(
        RVec3::new(60.0, 1.0, 60.0),
        JoltVec3::new(1.0, 0.0, 0.0),
        JoltVec3::new(0.0, 1.0, 0.0),
    );
    world.spawn((
        DestructionWeld {
            building: root,
            bond: u32::MAX,
        },
        FixedJoint::new(root, zone_body, settings),
    ));
    finish(&mut sc, "sabotaged G4");
    let c = case(&sc, union(&a, &b), 2);
    red(
        check_zones(&mut sc.app, &[c], false),
        QUIET_LAW,
        Some("UsedByConstraint"),
    );
}

/// One re-added weld despawned after B finishes.
#[test]
fn a_missing_re_added_weld_breaks_g4() {
    let mut sc = g4_scene();
    let (_, _, named) = g4_hits(&mut sc);
    finish(&mut sc, "G4");
    check_rewelded(&mut sc.app, sc.root, &sc.s, &named)
        .unwrap_or_else(|e| panic!("GATE BROKEN: unsabotaged:\n{e}"));
    let world = sc.app.world_mut();
    let weld = world
        .query::<(Entity, &DestructionWeld)>()
        .iter(world)
        .find(|(_, w)| w.bond == named[0])
        .map(|(e, _)| e)
        .expect("GATE BROKEN: re-added weld");
    world.despawn(weld);
    sc.app.update();
    red(
        check_rewelded(&mut sc.app, sc.root, &sc.s, &named),
        REWELD_LAW,
        None,
    );
}

/// The sentinel despawned before a whole-building hit: the detach would empty the root.
#[test]
fn a_missing_sentinel_breaks_g2b() {
    let mut sc = g2b_scene();
    let world = sc.app.world_mut();
    let sentinel = world
        .query_filtered::<Entity, With<CompoundSentinel>>()
        .iter(world)
        .next()
        .expect("GATE BROKEN: sentinel");
    world.despawn(sentinel);
    finish(&mut sc, "sabotaged G2b");
    red(
        check_whole(&mut sc.app, sc.root, &sc.s),
        QUIET_LAW,
        Some("EmptyParent"),
    );
}

/// A first zone, armed (asleep), then every weld's `max_force` scaled by `scale` and every zone
/// body woken by a 1 mN·s impulse (a sleeping body loads no weld); held 10 s.
fn weakened(scale: f32) -> (Scene, Vec<u32>) {
    let mut sc = scene(4, (3, 1));
    let a = first_zone(&mut sc);
    let world = sc.app.world_mut();
    let mut n = 0;
    for mut joint in world
        .query_filtered::<&mut BreakableJoint, With<DestructionWeld>>()
        .iter_mut(world)
    {
        joint.max_force *= scale;
        n += 1;
    }
    assert!(n > 0, "GATE BROKEN: no armed weld");
    let bodies: Vec<Entity> = world
        .query_filtered::<Entity, With<ZoneBlock>>()
        .iter(world)
        .collect();
    for e in bodies {
        world.entity_mut(e).insert(ExternalImpulse(Vec3::Y * 1e-3));
    }
    run_until(&mut sc.app, HOLD_STEPS, |_| false);
    (sc, a)
}

/// Every armed zone weld at 1e-4 of its threshold breaks under the zone's weight; the same wake
/// impulse without the scaling breaks nothing.
#[test]
fn weak_welds_break_the_no_break_law() {
    let (mut control, a) = weakened(1.0);
    let c = case(&control, a, 1);
    check_zones(&mut control.app, &[c], true).unwrap_or_else(|e| {
        panic!(
            "GATE BROKEN: the wake impulse alone:
{e}"
        )
    });
    let (mut sc, a) = weakened(1e-4);
    let c = case(&sc, a, 1);
    red(check_zones(&mut sc.app, &[c], true), BREAK_LAW, None);
}

/// With breaks, the record law holds; dropping every odd `Break` entry breaks it.
#[test]
fn a_dropped_break_record_breaks_the_record_law() {
    let (mut sc, a) = weakened(1e-4);
    let c = case(&sc, a, 1);
    if let Err(e) = check_zones(&mut sc.app, std::slice::from_ref(&c), false) {
        assert!(
            !e.contains(RECORD_LAW),
            "GATE BROKEN: record law red unsabotaged:\n{e}"
        );
    }
    let mut log = sc.app.world_mut().resource_mut::<DestructionLog>();
    let mut odd = false;
    log.0.retain(|e| {
        if matches!(e, LogEntry::Break { .. }) {
            odd = !odd;
            odd
        } else {
            true
        }
    });
    red(check_zones(&mut sc.app, &[c], false), RECORD_LAW, None);
}

/// `Mass` removed from the zone bodies before their `Prepare`: they get the shape's default mass.
#[test]
fn zone_bodies_without_mass_break_the_mass_law() {
    let mut sc = scene(4, (3, 1));
    let root = sc.root;
    let start = steps(&sc.app);
    let mut removed = 0;
    let woken = loop {
        let a = {
            let world = sc.app.world_mut();
            world
                .query::<(Entity, &ZoneBlock)>()
                .iter(world)
                .filter(|(_, z)| z.building == root)
                .map(|(e, z)| (e, z.block))
                .collect::<Vec<_>>()
        };
        if !a.is_empty() {
            for &(e, _) in &a {
                assert!(
                    body_of(&mut sc.app, e).is_none(),
                    "GATE BROKEN: zone body already created"
                );
                sc.app.world_mut().entity_mut(e).remove::<Mass>();
                removed += 1;
            }
            let mut blocks: Vec<u32> = a.iter().map(|&(_, b)| b).collect();
            blocks.sort_unstable();
            break blocks;
        }
        if steps(&sc.app) == start {
            // The first zone's hit, as `first_zone` would choose it, without waiting.
            first_hit(&mut sc);
        }
        sc.app.update();
        assert!(steps(&sc.app) < start + 64, "GATE BROKEN: no wake");
    };
    assert!(removed > 0);
    finish(&mut sc, "sabotaged mass");
    let c = case(&sc, woken, 1);
    red(check_zones(&mut sc.app, &[c], false), MASS_LAW, None);
}

/// Hits the first non-severing facade zone of `first_zone` without waiting for it.
fn first_hit(sc: &mut Scene) {
    let intact = sc.s.intact_state();
    let (center, _) = model_c_gates::scenes::spots(&sc.s)
        .into_iter()
        .map(|(x, out)| model_c_gates::scenes::facade_zone(&sc.s, &intact, 1, x, out))
        .find(|(_, z)| !z.is_empty() && !model_c_gates::scenes::severs(&sc.s, z))
        .expect("GATE BROKEN: no non-severing facade zone");
    common::model_c::hit(&mut sc.app, center, Vec3::ZERO);
}
