//! Checks of the zone-wake gates (G2, G2b, G2c, G4). Every law reads the world (bodies, children,
//! joints, plugin messages) against an oracle computed from the structure, not the damage record.

use crate::common::body_of;
use crate::common::building::Laws;
use crate::common::model_c::{failures, log, seen};
use crate::model_c_gates::{COMPLETE_LAW, OWNERSHIP_LAW, QUIET_LAW};
use bevy::prelude::*;
use game::destruction::{
    BuildingDamage, CompoundBlock, CompoundSentinel, DestructionWeld, LogEntry, ZoneBlock,
};
use game::proving_ground::GroundCollider;
use oxijolt_bevy::{
    BreakableJoint, FixedJoint, GravityScale, JointBroken, JoltDiagnostics, JoltWorld, RigidBody,
    StableId, ownership_report,
};
use std::collections::{BTreeMap, BTreeSet};
use structure::{BondEnd, DamageZone, Structure, StructureState};

pub const ZONE_LAW: &str = "zone dynamic";
pub const MASS_LAW: &str = "zone mass";
pub const REST_LAW: &str = "rest static";
pub const OTHERS_LAW: &str = "others untouched";
pub const WAKE_LAW: &str = "one wake per hit";
pub const WELD_LAW: &str = "weld count";
pub const BREAK_LAW: &str = "no break";
pub const RECORD_LAW: &str = "break record";
pub const REWELD_LAW: &str = "re-welded";
pub const ENDS_LAW: &str = "weld ends";
pub const GRAVITY_LAW: &str = "gravity back";
pub const SENTINEL_ONLY_LAW: &str = "sentinel only";

/// The oracle zone of a hit: `damage_zone_world` over the blocks of `statics` (the intact state for
/// a first hit).
pub fn oracle_zone(
    s: &Structure,
    statics: &StructureState,
    center: Vec3,
    radius: f32,
) -> DamageZone {
    s.damage_zone_world(statics, center, radius)
        .expect("GATE BROKEN: oracle zone query")
}

/// `state` with `blocks` removed.
pub fn without(s: &Structure, state: &StructureState, blocks: &[u32]) -> StructureState {
    let mut out = state.clone();
    for &b in blocks {
        out.remove_block(s, b);
    }
    out
}

/// The blocks of `root` that are `ZoneBlock` bodies, by block id.
pub fn zone_bodies(app: &mut App, root: Entity) -> BTreeMap<u32, Entity> {
    let world = app.world_mut();
    world
        .query::<(Entity, &ZoneBlock)>()
        .iter(world)
        .filter(|(_, z)| z.building == root)
        .map(|(e, z)| (z.block, e))
        .collect()
}

/// The block ids still `CompoundBlock` children of `root`, ascending.
pub fn static_children(app: &mut App, root: Entity) -> Vec<u32> {
    let world = app.world_mut();
    let mut out: Vec<u32> = world
        .query::<(&CompoundBlock, &ChildOf)>()
        .iter(world)
        .filter(|(_, c)| c.parent() == root)
        .map(|(b, _)| b.index)
        .collect();
    out.sort_unstable();
    out
}

/// The destruction welds of `root`: bond id → (entity, joint, armed).
pub fn welds(app: &mut App, root: Entity) -> BTreeMap<u32, Vec<(Entity, FixedJoint, bool)>> {
    let world = app.world_mut();
    let mut out: BTreeMap<u32, Vec<(Entity, FixedJoint, bool)>> = BTreeMap::new();
    for (e, w, j, armed) in world
        .query::<(Entity, &DestructionWeld, &FixedJoint, Has<BreakableJoint>)>()
        .iter(world)
    {
        if w.building == root {
            out.entry(w.bond).or_default().push((e, j.clone(), armed));
        }
    }
    out
}

fn wakes(app: &App, stable: u64) -> usize {
    log(app)
        .iter()
        .filter(|e| matches!(e, LogEntry::Wake { building, .. } if *building == stable))
        .count()
}

/// One hit building of a zone gate.
pub struct Case {
    pub root: Entity,
    pub structure: std::sync::Arc<Structure>,
    /// Blocks woken so far by the oracle, ascending.
    pub woken: Vec<u32>,
    /// Hits that woke a zone.
    pub hits: usize,
    /// Destruction welds the oracle expects now.
    pub welds: usize,
}

/// The zone-wake laws for every case: the woken blocks are dynamic `ZoneBlock` bodies with their
/// block mass, the rest are still compound children of the root, one `Wake` per hit, the expected
/// weld count; no other building damaged; no plugin failure, no incomplete step, ownership
/// consistent; the break record equals the plugin's `JointBroken` messages; with `no_breaks`, none.
pub fn check_zones(app: &mut App, cases: &[Case], no_breaks: bool) -> Result<(), String> {
    let mut laws = Laws::default();
    for case in cases {
        let s = &case.structure;
        let stable = app
            .world()
            .get::<StableId>(case.root)
            .map(|id| id.0)
            .expect("GATE BROKEN: case root without StableId");
        let zone = zone_bodies(app, case.root);
        let got: Vec<u32> = zone.keys().copied().collect();
        laws.check(got == case.woken, || {
            format!(
                "{ZONE_LAW}: building {stable}: zone bodies {got:?}, oracle {:?}",
                case.woken
            )
        });
        for (&block, &e) in &zone {
            let rigid = app.world().get::<RigidBody>(e).copied();
            laws.check(rigid == Some(RigidBody::Dynamic), || {
                format!("{ZONE_LAW}: building {stable} block {block}: {rigid:?}")
            });
            let want = s.blocks()[block as usize].mass;
            let native = body_of(app, e).and_then(|id| {
                app.world()
                    .resource::<JoltWorld>()
                    .body(id)
                    .ok()
                    .and_then(|b| b.mass())
            });
            laws.check(
                native.is_some_and(|m| (m - want).abs() <= want * 1e-6),
                || format!("{MASS_LAW}: building {stable} block {block}: native {native:?}, block {want}"),
            );
        }
        let rest = static_children(app, case.root);
        let want_rest: Vec<u32> = (0..s.blocks().len() as u32)
            .filter(|b| case.woken.binary_search(b).is_err())
            .collect();
        laws.check(rest == want_rest, || {
            format!(
                "{REST_LAW}: building {stable}: {} static children, oracle {}",
                rest.len(),
                want_rest.len()
            )
        });
        let n = wakes(app, stable);
        laws.check(n == case.hits, || {
            format!(
                "{WAKE_LAW}: building {stable}: {n} wakes, {} hits",
                case.hits
            )
        });
        let count: usize = welds(app, case.root).values().map(Vec::len).sum();
        laws.check(count == case.welds, || {
            format!(
                "{WELD_LAW}: building {stable}: {count} welds, oracle {}",
                case.welds
            )
        });
    }
    let roots: BTreeSet<Entity> = cases.iter().map(|c| c.root).collect();
    let world = app.world_mut();
    let others: Vec<Entity> = world
        .query_filtered::<Entity, With<BuildingDamage>>()
        .iter(world)
        .filter(|e| !roots.contains(e))
        .collect();
    let stray = world
        .query::<&ZoneBlock>()
        .iter(world)
        .filter(|z| !roots.contains(&z.building))
        .count();
    laws.check(others.is_empty() && stray == 0, || {
        format!("{OTHERS_LAW}: damaged {others:?}, {stray} zone bodies of other buildings")
    });
    common_laws(app, &mut laws, no_breaks);
    laws.result(())
}

/// Diagnostics quiet, complete steps, ownership consistent, break record = `JointBroken`.
fn common_laws(app: &mut App, laws: &mut Laws, no_breaks: bool) {
    let quiet = failures(app);
    laws.check(quiet.is_empty(), || format!("{QUIET_LAW}: {quiet:?}"));
    let incomplete = app.world().resource::<JoltDiagnostics>().incomplete_steps();
    laws.check(incomplete == 0, || {
        format!("{COMPLETE_LAW}: {incomplete} incomplete steps")
    });
    let report = ownership_report(app.world_mut()).expect("GATE BROKEN: no JoltWorld");
    laws.check(report.is_consistent(), || {
        format!("{OWNERSHIP_LAW}: {report:?}")
    });
    let broken = seen::<JointBroken>(app).len();
    let recorded = log(app)
        .iter()
        .filter(|e| matches!(e, LogEntry::Break { .. }))
        .count();
    laws.check(recorded == broken, || {
        format!("{RECORD_LAW}: {recorded} Break entries, {broken} JointBroken")
    });
    if no_breaks {
        laws.check(broken == 0, || format!("{BREAK_LAW}: {broken} welds broke"));
    }
}

/// The body block `b` belongs to in the world now: its zone body, else the root if it is still a
/// compound child.
fn home_body(app: &mut App, root: Entity, block: u32) -> Option<Entity> {
    if let Some(&e) = zone_bodies(app, root).get(&block) {
        return Some(e);
    }
    static_children(app, root)
        .binary_search(&block)
        .is_ok()
        .then_some(root)
}

/// After a later op on the building: every bond of `bonds` (welds that named the root before it)
/// has exactly one weld again, armed, between the bond's current ends; every destruction weld of
/// the root names live entities; every zone body has its gravity back.
pub fn check_rewelded(
    app: &mut App,
    root: Entity,
    s: &Structure,
    bonds: &[u32],
) -> Result<(), String> {
    let mut laws = Laws::default();
    let all = welds(app, root);
    let ground = {
        let world = app.world_mut();
        world
            .query_filtered::<Entity, With<GroundCollider>>()
            .single(world)
            .ok()
    };
    for &bond in bonds {
        let b = &s.bonds()[bond as usize];
        let end_a = home_body(app, root, b.a);
        let end_b = match b.b {
            BondEnd::Ground => ground,
            BondEnd::Block(o) => home_body(app, root, o),
        };
        let found = all.get(&bond).cloned().unwrap_or_default();
        let ok = match found.as_slice() {
            [(_, joint, armed)] => {
                let got: BTreeSet<Entity> = [joint.body1, joint.body2].into();
                let want: BTreeSet<Entity> = [end_a, end_b].into_iter().flatten().collect();
                *armed && got == want
            }
            _ => false,
        };
        laws.check(ok, || {
            format!(
                "{REWELD_LAW}: bond {bond}: {} welds {:?}, ends want {end_a:?} {end_b:?}",
                found.len(),
                found
                    .iter()
                    .map(|(_, j, a)| (j.body1, j.body2, *a))
                    .collect::<Vec<_>>()
            )
        });
    }
    for (bond, list) in &all {
        for (weld, joint, _) in list {
            let live = [joint.body1, joint.body2]
                .iter()
                .all(|&e| app.world().get_entity(e).is_ok());
            laws.check(live, || {
                format!("{ENDS_LAW}: bond {bond} weld {weld}: a despawned end")
            });
        }
    }
    let world = app.world_mut();
    let held: Vec<(u32, f32)> = world
        .query::<(&ZoneBlock, Option<&GravityScale>)>()
        .iter(world)
        .filter(|(z, g)| z.building == root && g.is_some_and(|g| g.0 != 1.0))
        .map(|(z, g)| (z.block, g.map_or(1.0, |g| g.0)))
        .collect();
    laws.check(held.is_empty(), || format!("{GRAVITY_LAW}: held {held:?}"));
    laws.result(())
}

/// The whole building woke: every block a dynamic zone body, the root keeps only its sentinel;
/// the common laws.
pub fn check_whole(app: &mut App, root: Entity, s: &Structure) -> Result<(), String> {
    let mut laws = Laws::default();
    let zone = zone_bodies(app, root);
    laws.check(zone.len() == s.blocks().len(), || {
        format!(
            "{ZONE_LAW}: {} zone bodies, {} blocks",
            zone.len(),
            s.blocks().len()
        )
    });
    let rest = static_children(app, root);
    let world = app.world_mut();
    let sentinels = world
        .query_filtered::<&ChildOf, With<CompoundSentinel>>()
        .iter(world)
        .filter(|c| c.parent() == root)
        .count();
    laws.check(rest.is_empty() && sentinels == 1, || {
        format!(
            "{SENTINEL_ONLY_LAW}: {} block children, {sentinels} sentinels",
            rest.len()
        )
    });
    common_laws(app, &mut laws, false);
    laws.result(())
}

/// Welds the oracle expects with no break: one per bond with a woken block end (`woken`
/// ascending). For a single zone, its inner and edge bonds (ground included).
pub fn weld_count(s: &Structure, woken: &[u32]) -> usize {
    let woke = |b: u32| woken.binary_search(&b).is_ok();
    s.bonds()
        .iter()
        .filter(|b| woke(b.a) || matches!(b.b, BondEnd::Block(o) if woke(o)))
        .count()
}
