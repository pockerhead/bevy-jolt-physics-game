//! Synthetic zone scenes (standalone towers, city compounds off) and the oracle helpers shared by
//! the zone gates and their sabotage.

use crate::common::c_setup;
use crate::common::model_c::{
    armed, damage, facade_point, hit, idle, open_app, rest_off, run_until, spawn_tower, tower,
};
use crate::model_c_gates::zone::{oracle_zone, without};
use bevy::prelude::*;
use game::config::GameSetup;
use game::destruction::DestructionConfig;
use std::sync::Arc;
use structure::{BondEnd, Structure, StructureState};

/// Steps a gate waits for an op and its arming (harness bound).
pub const ARM_CAP: u64 = 4096;
/// 10 s at 64 Hz.
pub const HOLD_STEPS: u64 = 640;

pub fn profile() -> &'static str {
    if cfg!(debug_assertions) {
        "debug"
    } else {
        "release"
    }
}

/// The oracle cuts a static part off the ground when `woken` leave the compound.
pub fn severs(s: &Structure, woken: &[u32]) -> bool {
    let state = without(s, &s.intact_state(), woken);
    s.islands(&state).islands.iter().any(|i| !i.grounded)
}

pub fn union(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out: Vec<u32> = a.iter().chain(b).copied().collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Bonds from `zone` blocks to blocks outside it: the welds that name the root after its wake.
pub fn root_bonds(s: &Structure, zone: &[u32]) -> Vec<u32> {
    (0u32..)
        .zip(s.bonds())
        .filter(|(_, b)| {
            let inside = |x: u32| zone.binary_search(&x).is_ok();
            match b.b {
                BondEnd::Ground => false,
                BondEnd::Block(o) => inside(b.a) != inside(o),
            }
        })
        .map(|(i, _)| i)
        .collect()
}

pub fn wait_armed(app: &mut App, roots: &[Entity], what: &str) {
    assert!(
        run_until(app, ARM_CAP, |a| armed(a, roots)),
        "GATE BROKEN: {what}: not armed after {ARM_CAP} steps: {:?}",
        roots
            .iter()
            .map(|&r| damage(app, r).map(|d| (d.op.clone(), d.zones.len())))
            .collect::<Vec<_>>()
    );
}

/// Distances of the hit point outside the facade, nearest first, every 0.25 m up to `radius`.
pub fn outs(radius: f32) -> impl Iterator<Item = f32> {
    (0..)
        .map(|i| 0.25 * i as f32)
        .take_while(move |&d| d <= radius)
}

// ---- synthetic towers (city compounds off) ------------------------------------------------------

/// Standalone towers stand here, clear of the stand-in's start.
pub const SITE: Vec2 = Vec2::new(60.0, 60.0);

pub struct Scene {
    pub app: App,
    pub root: Entity,
    pub s: Arc<Structure>,
}

/// A standalone tower scene with the rest merge off (the zone gates watch the dynamic phase).
pub fn scene(floors: u32, bays: (u32, u32)) -> Scene {
    scene_with(rest_off(c_setup()), floors, bays)
}

pub fn scene_with(setup: GameSetup, floors: u32, bays: (u32, u32)) -> Scene {
    let s = tower(&setup, floors, bays, SITE);
    let mut app = open_app(setup, 1);
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    Scene { app, root, s }
}

pub fn set_radius(app: &mut App, radius: f32) {
    app.world_mut()
        .resource_mut::<DestructionConfig>()
        .hit
        .radius = radius;
}

/// Hits the whole of a two-floor tower.
pub fn g2b_scene() -> Scene {
    g2b_scene_with(rest_off(c_setup()))
}

pub fn g2b_scene_with(setup: GameSetup) -> Scene {
    let mut sc = scene_with(setup, 2, (1, 1));
    set_radius(&mut sc.app, 30.0);
    let center = sc.s.frame().translation + Vec3::Y * 3.0;
    hit(&mut sc.app, center, Vec3::ZERO);
    sc
}

pub fn finish(sc: &mut Scene, what: &str) {
    sc.app.update();
    let root = sc.root;
    assert!(
        run_until(&mut sc.app, ARM_CAP, |a| idle(a, &[root])),
        "GATE BROKEN: {what}: op not finished"
    );
    sc.app.update();
    sc.app.update();
}

/// Local x positions tried for a facade hit, every 0.25 m across the tower.
pub fn xs(s: &Structure) -> impl Iterator<Item = f32> {
    let w = s.blocks().iter().map(|b| b.max().x).fold(0.0f32, f32::max);
    (0..)
        .map(move |i| -w + 0.25 * i as f32)
        .take_while(move |&x| x <= w)
}

/// The oracle zone of a radius-3 facade hit on `level` at local x `x`, `out` m outside the facade,
/// over `statics`.
pub fn facade_zone(
    s: &Structure,
    statics: &StructureState,
    level: u32,
    x: f32,
    out: f32,
) -> (Vec3, Vec<u32>) {
    let center = facade_point(s, level, x, out);
    (center, oracle_zone(s, statics, center, 3.0).blocks)
}

/// Every (x, out) of a radius-3 facade hit, x first.
pub fn spots(s: &Structure) -> Vec<(f32, f32)> {
    let xs: Vec<f32> = xs(s).collect();
    outs(3.0)
        .flat_map(|o| xs.iter().map(move |&x| (x, o)))
        .collect()
}

/// Hits the first zone, waits until it is armed and returns it.
pub fn wake_first(sc: &mut Scene, center: Vec3, zone: Vec<u32>) -> Vec<u32> {
    hit(&mut sc.app, center, Vec3::ZERO);
    sc.app.update();
    let root = sc.root;
    wait_armed(&mut sc.app, &[root], "first zone");
    zone
}

/// The first zone of G2c: the first radius-3 facade hit on level 1 (nearest the facade, then
/// smallest local x) whose zone is non-empty and non-severing.
pub fn first_zone(sc: &mut Scene) -> Vec<u32> {
    let intact = sc.s.intact_state();
    let (center, zone) = spots(&sc.s)
        .into_iter()
        .map(|(x, out)| facade_zone(&sc.s, &intact, 1, x, out))
        .find(|(_, z)| !z.is_empty() && !severs(&sc.s, z))
        .expect("GATE BROKEN: no non-severing facade zone");
    wake_first(sc, center, zone)
}

/// Whether a bond joins a block of `a` to a block of `b`.
pub fn touching(s: &Structure, a: &[u32], b: &[u32]) -> bool {
    let (ina, inb) = (
        |x: u32| a.binary_search(&x).is_ok(),
        |x: u32| b.binary_search(&x).is_ok(),
    );
    s.bonds().iter().any(|bond| match bond.b {
        BondEnd::Block(o) => (ina(bond.a) && inb(o)) || (inb(bond.a) && ina(o)),
        BondEnd::Ground => false,
    })
}

/// G4's two radius-3 hits on level 1, in `spots` order: the first A and B (B over the static
/// blocks left by A) such that A, B and A + B are non-empty and non-severing and B touches A's
/// edge. Hits A, waits until armed, hits B. Returns A, B and the bonds that named the root after A.
pub fn g4_hits(sc: &mut Scene) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let s = Arc::clone(&sc.s);
    let intact = s.intact_state();
    let spots = spots(&s);
    let found = spots.iter().find_map(|&(xa, oa)| {
        let (ca, a) = facade_zone(&s, &intact, 1, xa, oa);
        if a.is_empty() || severs(&s, &a) {
            return None;
        }
        let statics = without(&s, &intact, &a);
        spots.iter().find_map(|&(xb, ob)| {
            let (cb, b) = facade_zone(&s, &statics, 1, xb, ob);
            (!b.is_empty() && touching(&s, &a, &b) && !severs(&s, &union(&a, &b)))
                .then(|| (ca, a.clone(), cb, b))
        })
    });
    let (ca, a, cb, b) = found.expect("GATE BROKEN: no G4 hit pair");
    let a = wake_first(sc, ca, a);
    let named = root_bonds(&s, &a);
    hit(&mut sc.app, cb, Vec3::ZERO);
    (a, b, named)
}

pub fn g4_scene() -> Scene {
    scene(4, (3, 1))
}

pub fn g4_scene_with(setup: GameSetup) -> Scene {
    scene_with(setup, 4, (3, 1))
}
