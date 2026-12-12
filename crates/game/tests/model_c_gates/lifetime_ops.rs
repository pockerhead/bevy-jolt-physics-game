//! Lifetime scenes around a building's ops: despawning a damaged building that owns rubble, and a
//! second op over a building whose first zone rested past `rest_steps` (the `idle` rule).

use crate::common::building::Laws;
use crate::common::model_c::{damage, hit, run_until};
use crate::common::{body_of, c_setup, steps};
use crate::model_c_gates::check_ownership;
use crate::model_c_gates::lifetime::{ANCHOR_LAW, ORPHAN_LAW, tied_now};
use crate::model_c_gates::lifetime_scenes::{L2Member, WAIT_CAP, hit_pair, l2_scene};
use crate::model_c_gates::scenes::{Scene, scene_with, wait_armed};
use bevy::prelude::*;
use game::destruction::lifetime::rest_steps;
use game::destruction::{
    BuildingDamage, DestructionWeld, IslandBlock, IslandRoot, RubbleBlock, RubbleRoot, ZoneBlock,
};
use game::proving_ground::config::FIXED_BODIES;
use oxijolt_bevy::FixedJoint;
use std::collections::BTreeSet;

/// Destruction entities left in the world: rubble roots, rubble blocks, zone bodies, island
/// bodies, island blocks, welds.
pub fn leftovers(app: &mut App) -> [usize; 6] {
    let world = app.world_mut();
    [
        world.query::<&RubbleRoot>().iter(world).count(),
        world.query::<&RubbleBlock>().iter(world).count(),
        world.query::<&ZoneBlock>().iter(world).count(),
        world.query::<&IslandRoot>().iter(world).count(),
        world.query::<&IslandBlock>().iter(world).count(),
        world.query::<&DestructionWeld>().iter(world).count(),
    ]
}

/// The t30x1x1 level-0 collapse (shipped lifetime) until its rubble compound has a body, then the
/// building root is despawned: two updates later no destruction entity is left and the native
/// world holds only the fixed bodies. `forget` clears the record's rubble root before the despawn
/// (sabotage: the rubble outlives its building).
pub fn rubble_despawn(forget: bool) -> Result<String, String> {
    let Scene { mut app, root, .. } = l2_scene(L2Member::Collapse0, c_setup());
    let rubble_body = |a: &mut App| {
        let r = damage(a, root).and_then(|d| d.rubble)?;
        body_of(a, r).map(|_| r)
    };
    let mut rubble = None;
    for _ in 0..WAIT_CAP {
        rubble = rubble_body(&mut app);
        if rubble.is_some() {
            break;
        }
        app.update();
    }
    let rubble = rubble.expect("GATE BROKEN: rubble despawn: no rubble body");
    let children = {
        let world = app.world_mut();
        world
            .query::<(&RubbleBlock, &ChildOf)>()
            .iter(world)
            .filter(|(_, c)| c.parent() == rubble)
            .count()
    };
    assert!(children > 0, "GATE BROKEN: rubble despawn: no rubble child");
    let before = leftovers(&mut app);
    if forget {
        app.world_mut()
            .get_mut::<BuildingDamage>(root)
            .expect("GATE BROKEN: no BuildingDamage")
            .rubble = None;
    }
    app.world_mut().despawn(root);
    app.update();
    app.update();
    let mut laws = Laws::default();
    let left = leftovers(&mut app);
    laws.check(left == [0; 6], || {
        format!(
            "{ORPHAN_LAW}: after the despawn (rubble roots, rubble blocks, zone bodies, island \
             bodies, island blocks, welds) = {left:?}"
        )
    });
    if let Err(e) = check_ownership(&mut app, FIXED_BODIES as usize) {
        laws.check(false, || format!("{ORPHAN_LAW}: {e}"));
    }
    laws.result(format!(
        "step={} rubble_children={children} before={before:?}",
        steps(&app)
    ))
}

/// Shipped lifetime, 4-floor (3, 1) tower: a facade zone on level 1 (welded to its building) rests
/// past `rest_steps`; then its welds to the root are withheld the way an op withholds them (weld
/// entities despawned, bonds moved to `withheld`) and kept withheld for `2 * rest_steps + 64`
/// steps. The world now shows the zone untied, and its bodies fall asleep again and come due, but
/// the building is not idle: none of them may merge.
///
/// By construction, because the shipped flow cannot reach it: a real second op wakes the tied
/// bodies in its first `Prepare` (the same tick the withheld state is first visible to the lifetime
/// pass) and ends one tick later, so no withheld body is ever due.
pub fn idle_guard() -> Result<String, String> {
    let mut sc = scene_with(c_setup(), 4, (3, 1));
    let root = sc.root;
    let (ca, a, _, _) = hit_pair(&sc.s, 1);
    hit(&mut sc.app, ca, Vec3::ZERO);
    sc.app.update();
    wait_armed(&mut sc.app, &[root], "idle guard zone");
    let tied: BTreeSet<Entity> = tied_now(&mut sc.app, root);
    assert!(!tied.is_empty(), "GATE BROKEN: idle guard: zone not tied");
    let rest = rest_steps(
        c_setup().destruction.lifetime.rest_seconds,
        sc.app.world().resource::<Time<Fixed>>().timestep(),
    );
    let due_now = |app: &App| {
        let step = steps(app);
        damage(app, root).map_or(0, |d| {
            tied.iter()
                .filter(|e| d.rest.get(e).is_some_and(|&since| since + rest <= step))
                .count()
        })
    };
    assert!(
        run_until(&mut sc.app, WAIT_CAP, |app| due_now(app) == tied.len()),
        "GATE BROKEN: idle guard: zone never rested"
    );
    let world = sc.app.world_mut();
    let rooted: Vec<(Entity, u32)> = world
        .query::<(Entity, &DestructionWeld, &FixedJoint)>()
        .iter(world)
        .filter(|(_, w, j)| w.building == root && (j.body1 == root || j.body2 == root))
        .map(|(e, w, _)| (e, w.bond))
        .collect();
    assert!(
        !rooted.is_empty(),
        "GATE BROKEN: idle guard: no weld to the root"
    );
    for &(weld, bond) in &rooted {
        world.despawn(weld);
        let mut d = world
            .get_mut::<BuildingDamage>(root)
            .expect("GATE BROKEN: no BuildingDamage");
        d.welds.remove(&bond);
        let armed = d.armed.remove(&bond);
        d.withheld.insert(bond, armed);
    }
    let mut due_withheld = 0;
    for _ in 0..2 * rest + 64 {
        sc.app.update();
        // A body that left (merged) was due when it left.
        let left = tied
            .iter()
            .filter(|&&e| sc.app.world().get::<ZoneBlock>(e).is_none())
            .count();
        due_withheld = due_withheld.max(due_now(&sc.app) + left);
    }
    let untied = tied
        .iter()
        .filter(|&e| !tied_now(&mut sc.app, root).contains(e))
        .count();
    assert!(
        untied > 0 && due_withheld > 0,
        "GATE BROKEN: idle guard: withheld zone not untied ({untied}) or never due ({due_withheld})"
    );
    let gone: Vec<Entity> = tied
        .iter()
        .copied()
        .filter(|&e| sc.app.world().get::<ZoneBlock>(e).is_none())
        .collect();
    let mut laws = Laws::default();
    laws.check(gone.is_empty(), || {
        format!(
            "{ANCHOR_LAW}: {} of {} root-tied zone bodies merged or left while their root welds \
             were withheld",
            gone.len(),
            tied.len()
        )
    });
    laws.result(format!(
        "zone={} tied={} withheld_welds={} untied_while_withheld={untied} \
         due_while_withheld={due_withheld} step={}",
        a.len(),
        tied.len(),
        rooted.len(),
        steps(&sc.app)
    ))
}
