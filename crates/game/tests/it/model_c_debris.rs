//! Debris bound of model C (TASK-024), headless, release, synthetic towers (city compounds off):
//! nine 10-floor 3x3-bay towers (490 blocks each) are woken whole, one hit each; the live zone bodies never exceed
//! the shipped `max_destruction_bodies`, and the hit that would pass it is refused (`Refused { Cap }`)
//! with nothing woken.
//!
//! Sabotage: raising the cap in the app's resource after the load lets the ninth tower wake, and
//! the never-exceed law against the shipped cap goes red.
//!
//! Island bound: with `max_islands_in_flight` lowered to 1 in the app's resource, a level-2 axis
//! hit on a 30-floor 1x1-bay tower (it cuts 5 islands off) is refused (`Refused { Islands }`) with
//! nothing woken and every block still static. Sabotage: the shipped cap (64) admits the hit.
//! Run: `cargo test -p game --release --test it model_c_debris:: -- --nocapture`, then
//! `grep -o "GATE .*"`.

use crate::common;
use crate::model_c_gates;

use bevy::prelude::*;
use common::building::Laws;
use common::model_c::{hit, idle, log, open_app, rest_off, spawn_tower, tower};
use common::{c_setup, steps};
use game::destruction::{BlockHome, DestructionConfig, IslandRoot, LogEntry, Refusal, ZoneBlock};
use model_c_gates::island::{CORPUS, axis_point, island_oracle, reach};
use model_c_gates::scenes::{SITE, profile};
use std::sync::Arc;

const BOUND_LAW: &str = "debris bound";
/// The shipped cap (4096) lies between 8 and 9 towers of 490 blocks.
const TOWERS: u32 = 9;

/// Wakes `TOWERS` towers whole, one hit per update pair, and returns the most live zone bodies
/// seen after any update, the refusals and the blocks per tower. `raise` sets the app's cap first.
fn wake_all(raise: Option<u32>) -> (usize, Vec<Refusal>, usize) {
    let setup = rest_off(c_setup());
    let mut app = open_app(setup, 1);
    if let Some(cap) = raise {
        app.world_mut()
            .resource_mut::<DestructionConfig>()
            .max_destruction_bodies = cap;
    }
    app.world_mut()
        .resource_mut::<DestructionConfig>()
        .hit
        .radius = 40.0;
    let mut roots = Vec::new();
    let mut blocks = 0;
    for n in 0..TOWERS {
        let center = SITE + Vec2::new(60.0 * n as f32, 0.0);
        let s = tower(&c_setup(), 10, (3, 3), center);
        blocks = s.blocks().len();
        roots.push((spawn_tower(&mut app, Arc::clone(&s), n), s));
    }
    let mut most = 0;
    let count = |app: &mut App| {
        let world = app.world_mut();
        world.query::<&ZoneBlock>().iter(world).count()
    };
    for (root, s) in &roots {
        hit(&mut app, s.frame().translation + Vec3::Y * 18.0, Vec3::ZERO);
        let end = steps(&app) + 256;
        while steps(&app) < end {
            app.update();
            most = most.max(count(&mut app));
            if idle(&app, &[*root]) && steps(&app) + 200 < end {
                break;
            }
        }
    }
    let refusals = log(&app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Refused { reason, .. } => Some(*reason),
            _ => None,
        })
        .collect();
    (most, refusals, blocks)
}

fn check(most: usize, refusals: &[Refusal], shipped: usize) -> Result<(), String> {
    let mut laws = Laws::default();
    laws.check(most <= shipped, || {
        format!("{BOUND_LAW}: {most} live zone bodies, shipped cap {shipped}")
    });
    laws.check(refusals == [Refusal::Cap], || {
        format!("{BOUND_LAW}: refusals {refusals:?}, want one Cap")
    });
    laws.result(())
}

#[test]
fn debris_bound_refuses_the_hit_over_the_cap() {
    let shipped = c_setup().destruction.max_destruction_bodies as usize;
    let (most, refusals, blocks) = wake_all(None);
    assert!(
        blocks * (TOWERS as usize - 1) <= shipped && blocks * TOWERS as usize > shipped,
        "GATE BROKEN: {blocks} blocks per tower do not straddle the cap {shipped}"
    );
    check(most, &refusals, shipped).unwrap_or_else(|e| panic!("debris bound:\n{e}"));
    println!(
        "GATE debris profile={} cap={shipped} blocks_per_tower={blocks} most_live={most} refusals={refusals:?}",
        profile()
    );
}

#[test]
fn sabotage_raised_cap_breaks_the_debris_bound() {
    let shipped = c_setup().destruction.max_destruction_bodies as usize;
    let (most, refusals, _) = wake_all(Some(1 << 20));
    match check(most, &refusals, shipped) {
        Err(e) => assert!(e.contains(BOUND_LAW), "{e}"),
        Ok(()) => panic!("sabotage stayed green: {most} live, refusals {refusals:?}"),
    }
}

const ISLAND_BOUND_LAW: &str = "island bound";

/// Hits `CORPUS[1]` (5 islands) with `max_islands_in_flight` set to `cap`, runs 64 steps, and
/// checks that the hit was refused for its islands with nothing woken.
fn island_bound(cap: u32) -> Result<usize, String> {
    let member = CORPUS[1];
    let mut setup = rest_off(c_setup());
    let s = tower(&setup, member.floors, member.bays, SITE);
    let radius = reach(&s) + 0.5;
    setup.destruction.hit.radius = radius;
    let mut app = open_app(setup, 1);
    app.world_mut()
        .resource_mut::<DestructionConfig>()
        .max_islands_in_flight = cap;
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    let center = axis_point(&s, member.level);
    let islands = island_oracle(&s, center, radius).islands.len();
    assert!(
        islands > 1,
        "GATE BROKEN: the hit cuts {islands} islands, the bound needs more than 1"
    );
    hit(&mut app, center, Vec3::ZERO);
    let end = steps(&app) + 64;
    while steps(&app) < end {
        app.update();
    }
    let refusals: Vec<Refusal> = log(&app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Refused { reason, .. } => Some(*reason),
            _ => None,
        })
        .collect();
    let world = app.world_mut();
    let zone = world.query::<&ZoneBlock>().iter(world).count();
    let island_bodies = world.query::<&IslandRoot>().iter(world).count();
    let moved = world
        .get::<game::destruction::BuildingDamage>(root)
        .map_or(0, |d| {
            d.home.iter().filter(|h| **h != BlockHome::Static).count()
        });
    let mut laws = Laws::default();
    laws.check(
        refusals == [Refusal::Islands] && zone == 0 && island_bodies == 0 && moved == 0,
        || {
            format!(
                "{ISLAND_BOUND_LAW}: refusals {refusals:?} (want one Islands), {zone} zone bodies, \
                 {island_bodies} island bodies, {moved} blocks out of the compound"
            )
        },
    );
    laws.result(islands)
}

#[test]
fn island_bound_refuses_the_hit_over_the_cap() {
    let islands = island_bound(1).unwrap_or_else(|e| panic!("island bound:\n{e}"));
    println!(
        "GATE island_bound profile={} cap=1 islands_cut={islands} refusals=[Islands]",
        profile()
    );
}

#[test]
fn sabotage_shipped_island_cap_breaks_the_island_bound() {
    let shipped = c_setup().destruction.max_islands_in_flight;
    match island_bound(shipped) {
        Err(e) => assert!(e.contains(ISLAND_BOUND_LAW), "{e}"),
        Ok(n) => panic!("sabotage stayed green: {n} islands admitted under cap {shipped}"),
    }
}
