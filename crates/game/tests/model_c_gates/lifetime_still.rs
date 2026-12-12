//! The no-move rest rule gate (TASK-026): a zone body that Jolt keeps awake but that does not move
//! merges into rubble. On the t30x1x1 level-0 island scene (shipped push, shipped lifetime) one
//! zone body that no weld names, asleep with its building idle, is driven open loop: a
//! `FixedUpdate` system sets its `LinearVelocity` to a fixed pattern by step (never reading its
//! pose). The shipped pattern (+0.1, -0.1 m/s along x) keeps it awake in place: its ~1.5 mm swing
//! stays inside Jolt's sleep sphere (point velocity threshold x time before sleep, 15 mm), so Jolt
//! puts it to sleep for one tick every 32 and the next drive tick wakes it; the sleep rule never
//! sees `rest_seconds` of sleep, only the no-move rule can merge it.

use crate::common::building::Laws;
use crate::common::model_c::{armed, damage, run_until};
use crate::common::{body_of, c_setup, steps};
use crate::model_c_gates::island::{CORPUS, HIT_STEP, island_scene};
use crate::model_c_gates::lifetime::{
    REST_LAW, add_sampler, check_bookkeeping, check_merges, check_orphans, check_quiet, check_state,
};
use crate::model_c_gates::lifetime_scenes::WAIT_CAP;
use bevy::prelude::*;
use game::destruction::lifetime::{idle, rest_steps};
use game::destruction::{DestructionWeld, RubbleBlock, ZoneBlock};
use oxijolt_bevy::{FixedJoint, JoltWorld, LinearVelocity, PhysicsStep};
use std::collections::BTreeSet;

/// Drive speed, m/s: one tick moves the body ~1.5 mm, under the shipped `still_m`.
const DRIVE_MPS: f32 = 0.1;
/// Drift sabotage speed, m/s: well over what friction stops within a tick (~0.09 m/s).
const DRIFT_MPS: f32 = 0.4;
/// Steps the chosen body's sleep and still clocks must still have to run when the drive starts,
/// so neither rule merges it before the drive decides.
const PICK_MARGIN: u64 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StillSabotage {
    None,
    /// The pattern (+v, +v, -v) at `DRIFT_MPS`: the body drifts out of `still_m` within dozens of
    /// ticks.
    Drift,
    /// `still_seconds` = 1e9 s.
    StillOff,
}

#[derive(Resource)]
struct Drive {
    body: Entity,
    pattern: Vec<f32>,
}

fn drive(step: Res<PhysicsStep>, drive: Option<Res<Drive>>, mut commands: Commands) {
    let Some(d) = drive else {
        return;
    };
    let v = d.pattern[(step.get() % d.pattern.len() as u64) as usize];
    commands
        .entity(d.body)
        .try_insert(LinearVelocity(Vec3::X * v));
}

fn active(app: &mut App, e: Entity) -> Option<bool> {
    let id = body_of(app, e)?;
    app.world()
        .resource::<JoltWorld>()
        .body(id)
        .ok()
        .map(|b| b.is_active())
}

/// A zone body of `root` that no destruction weld names, natively asleep, whose sleep and still
/// clocks both have more than `PICK_MARGIN` steps left, with the building idle; lowest block first.
fn pick(app: &mut App, root: Entity, asleep_steps: u64, still_steps: u64) -> Option<(Entity, u32)> {
    let d = damage(app, root)?.clone();
    if !idle(&d) {
        return None;
    }
    let step = steps(app);
    let world = app.world_mut();
    let welded: BTreeSet<Entity> = world
        .query_filtered::<&FixedJoint, With<DestructionWeld>>()
        .iter(world)
        .flat_map(|j| [j.body1, j.body2])
        .collect();
    let mut free: Vec<(Entity, u32)> = world
        .query::<(Entity, &ZoneBlock)>()
        .iter(world)
        .filter(|(e, z)| z.building == root && !welded.contains(e))
        .map(|(e, z)| (e, z.block))
        .collect();
    free.sort_by_key(|(_, b)| *b);
    free.into_iter().find(|&(e, _)| {
        let fresh = |since: Option<u64>, n: u64| {
            since.is_some_and(|s| s.saturating_add(n) > step + PICK_MARGIN)
        };
        active(app, e) == Some(false)
            && fresh(d.rest.get(&e).copied(), asleep_steps)
            && fresh(d.still.get(&e).map(|s| s.since), still_steps)
    })
}

/// Runs the scene. Laws: the driven body never sleeps `rest_seconds` in a row (`REST_LAW`), it
/// stays within `still_m` of its start pose, it is a rubble child within `still_steps + 2` steps
/// of the drive start, its rubble pose is its native pose of the merge tick (`check_merges`), and
/// the books, the state, the orphans and the diagnostics hold.
pub fn rested_by_no_move(sabotage: StillSabotage) -> Result<String, String> {
    let mut setup = c_setup();
    if sabotage == StillSabotage::StillOff {
        setup.destruction.lifetime.still_seconds = 1e9;
    }
    let shipped = c_setup().destruction.lifetime;
    let sc = island_scene(setup, CORPUS[0], true, 1, Some(HIT_STEP), |_, _| {});
    let (mut app, root, s) = (sc.app, sc.root, sc.s);
    let tick = app.world().resource::<Time<Fixed>>().timestep();
    let asleep_steps = rest_steps(shipped.rest_seconds, tick);
    let still_steps = rest_steps(shipped.still_seconds, tick);
    assert!(
        run_until(&mut app, WAIT_CAP, |a| armed(a, &[root])),
        "GATE BROKEN: still scene: not armed"
    );
    add_sampler(&mut app);
    let mut picked = None;
    for _ in 0..WAIT_CAP {
        picked = pick(&mut app, root, asleep_steps, still_steps);
        if picked.is_some() {
            break;
        }
        app.update();
    }
    let (body, block) = picked.expect("GATE BROKEN: still scene: no free sleeping zone body");
    let pattern = match sabotage {
        StillSabotage::Drift => vec![DRIFT_MPS, DRIFT_MPS, -DRIFT_MPS],
        _ => vec![DRIVE_MPS, -DRIVE_MPS],
    };
    app.insert_resource(Drive { body, pattern })
        .add_systems(FixedUpdate, drive);
    let start = steps(&app);
    let from = app
        .world()
        .get::<Transform>(body)
        .expect("GATE BROKEN: driven body without Transform")
        .translation;
    let mut laws = Laws::default();
    let (mut asleep_ticks, mut ticks, mut far) = (0u64, 0u64, 0.0f32);
    let (mut run, mut longest) = (0u64, 0u64);
    let mut merged_at = None;
    let mut poses = 0;
    while steps(&app) < start + still_steps + 2 {
        let log_from = crate::common::model_c::log(&app).len();
        app.update();
        poses += check_merges(&mut app, log_from, &mut laws);
        if app.world().get_entity(body).is_err() {
            merged_at = Some(steps(&app));
            break;
        }
        ticks += 1;
        if active(&mut app, body) == Some(true) {
            run = 0;
        } else {
            asleep_ticks += 1;
            run += 1;
            longest = longest.max(run);
        }
        let at = app.world().get::<Transform>(body).map(|t| t.translation);
        far = far.max(at.map_or(f32::INFINITY, |p| p.distance(from)));
    }
    app.world_mut().remove_resource::<Drive>();
    let world = app.world_mut();
    let rubble = world
        .query::<&RubbleBlock>()
        .iter(world)
        .any(|r| r.building == root && r.block == block);
    laws.check(longest < asleep_steps, || {
        format!(
            "{REST_LAW}: the driven body slept {longest} ticks in a row (asleep on {asleep_ticks} of              {ticks}; the sleep rule needs {asleep_steps})"
        )
    });
    laws.check(far < shipped.still_m, || {
        format!(
            "{REST_LAW}: the driven body moved up to {far} m from its start (still_m {})",
            shipped.still_m
        )
    });
    laws.check(merged_at.is_some() && rubble, || {
        format!(
            "{REST_LAW}: block {block} not rubble within {} steps of the drive start (merged at \
             {merged_at:?}, rubble child {rubble})",
            still_steps + 2
        )
    });
    app.update();
    app.update();
    let sets = check_bookkeeping(&mut app, root, &s, &mut laws);
    check_state(&app, root, &s, &sets, &mut laws);
    check_orphans(&mut app, &mut laws);
    check_quiet(&app, &mut laws);
    laws.result(format!(
        "block={block} drive_start={start} merged_after={:?} ticks={ticks} max_offset={far:.4} \
         poses_checked={poses} still_steps={still_steps} asleep_ticks={asleep_ticks}          longest_sleep={longest}",
        merged_at.map(|m| m - start)
    ))
}
