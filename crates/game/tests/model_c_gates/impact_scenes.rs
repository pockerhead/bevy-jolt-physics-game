//! Scenes of the impact gates (TASK-026): one thrown box at a standalone building (I1 wake, I2
//! below the threshold, the spawn guard), a resting heavy box on a roof whose building is
//! republished (I5), and a flood of throws at one building (R1). Every scene runs the impact
//! watch (`impact.rs`), the bookkeeping, state, orphan and quiet laws. The box kill scene throws
//! boxes out of the playable volume and inside it, with no building.

use crate::common::building::Laws;
use crate::common::model_c::{damage, facade_point, hit, idle, log, open_app, tower};
use crate::common::{body_of, c_setup, steps};
use crate::model_c_gates::impact::{
    GUARD_WINDOW_STEPS, add_impact_watch, check_caps, check_impact_record, logged_impacts, radius,
    watch,
};
use crate::model_c_gates::lifetime::{
    add_kill_witness, check_bookkeeping, check_orphans, check_quiet, check_state,
};
use crate::model_c_gates::scenes::SITE;
use crate::model_c_gates::zone::oracle_zone;
use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use game::config::GameSetup;
use game::destruction::{CompoundBlock, CompoundBlocks, DestructionConfig, LogEntry, ZoneBlock};
use game::proving_ground::throw::kill_thrown_boxes;
use game::proving_ground::{ProvingGroundConfig, ThrowRequest, ThrowState, ThrownBox};
use oxijolt_bevy::{
    Collider, JoltEntities, JoltWorld, PhysicsStep, PhysicsSystems, RigidBody, ownership_report,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use structure::Structure;

pub const IMPACT_SEEN_LAW: &str = "over-threshold box contact";
pub const IMPACT_LAW: &str = "impact logged";
pub const WAKE_LAW: &str = "impact wakes its block";
pub const ZONE_LAW: &str = "impact zone equals oracle";
pub const DIRECTION_LAW: &str = "push into the building";
pub const GUARD_LAW: &str = "no impact in the guard window";
pub const BELOW_LAW: &str = "estimates below the threshold";
pub const NO_WAKE_LAW: &str = "no wake below the threshold";
pub const FLOOR_LAW: &str = "no impact from a resting impactor";
pub const BOX_KILL_LAW: &str = "thrown boxes leave with the volume";

/// The I2 throw speed, m/s, for the shipped thrown body: j ~ m·v = 0.4 `min_impulse` (TASK-026
/// P1: the estimate is the impactor mass times its normal approach speed), so 0.67 m/s for the
/// shipped 60 t ball and `min_impulse` 1e5 N·s.
pub fn below_speed(setup: &GameSetup) -> f32 {
    0.4 * setup.destruction.impact.min_impulse / setup.proving_ground.throw.mass
}
/// Steps a throw scene runs after the request (the push lasts 8 steps; 4 s).
const SHOT_STEPS: u64 = 256;
/// Harness bounds, steps.
const SETTLE_CAP: u32 = 512;
const WAIT_CAP: u64 = 2048;

/// One building of the throw corpus and the local x of its level-2 target on the -Z facade.
pub struct Member {
    pub name: String,
    pub structure: Arc<Structure>,
    pub x: f32,
}

/// The local x of a block on the outer -Z face of level 2, nearest the face's middle.
fn face_x(s: &Structure) -> f32 {
    let level: Vec<_> = s.blocks().iter().filter(|b| b.level == 2).collect();
    let z = level
        .iter()
        .map(|b| b.min().z)
        .fold(f32::INFINITY, f32::min);
    let face: Vec<_> = level.iter().filter(|b| b.min().z < z + 0.05).collect();
    let mid = face.iter().map(|b| b.center.x).sum::<f32>() / face.len().max(1) as f32;
    face.iter()
        .map(|b| b.center.x)
        .min_by(|a, b| (a - mid).abs().total_cmp(&(b - mid).abs()))
        .expect("GATE BROKEN: no level-2 face")
}

/// t10x1x1, t30x2x2, the 10-floor 3x3 proving-ground tower and the seed-42 city tower 541 (28
/// floors, spawned alone).
pub fn corpus() -> Vec<Member> {
    let setup = c_setup();
    let mut out: Vec<Member> = [
        ("t10x1x1", 10, (1, 1)),
        ("t30x2x2", 30, (2, 2)),
        ("t10x3x3", 10, (3, 3)),
    ]
    .into_iter()
    .map(|(name, floors, bays)| {
        let s = tower(&setup, floors, bays, SITE);
        Member {
            name: name.into(),
            x: face_x(&s),
            structure: s,
        }
    })
    .collect();
    let (_, structures) = crate::common::oracle(&setup);
    let s = Arc::new(structures[541].clone());
    out.push(Member {
        name: "city541".into(),
        x: face_x(&s),
        structure: s,
    });
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shot {
    /// I1: launched from `clamp(0.5 s · v, 4, 30)` m out.
    Wake,
    /// I2: launched 0.3 m out, or 4 ticks of flight if that is more.
    Below,
    /// The box spawns 0.5 m inside the facade.
    Guard,
    /// The box spawns 0.75 ticks of flight out: its first contact is in the step after its first.
    GuardNext,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShotSabotage {
    None,
    /// `CompoundBlock` removed from the target's children before the throw.
    StripBlocks,
    /// The live `impact.max_radius` set to `min_radius` (the shipped ball's zone is clamped at
    /// `max_radius`, so a wider `min_radius` would change nothing).
    NarrowRadius,
    /// `ThrownBox` removed from the box once it has a body (the body stays).
    UntrackBox,
}

#[derive(Debug)]
pub struct ShotReport {
    pub name: String,
    pub speed: f32,
    pub first_step: Option<u64>,
    /// Strongest over-threshold box contact at the first step with one: block, impulse, j / m.
    pub best: Option<(u64, u32, f32, f32)>,
    /// Largest estimate of any box contact on the building, N·s.
    pub max_estimate: Option<f32>,
    pub impacts: usize,
    pub wakes: usize,
    pub zone: usize,
}

/// Launch from the -Z side at the level-2 target, horizontal, raised by the fall over the gap.
pub fn launch(s: &Structure, x: f32, shot: Shot, speed: f32, half: f32) -> (Vec3, Vec3) {
    let target = facade_point(s, 2, x, 0.0);
    let dir = (target - facade_point(s, 2, x, 1.0)).normalize();
    let gap = match shot {
        Shot::Wake => (0.5 * speed).clamp(4.0, 30.0),
        // 0.3 m at `below_speed`; a faster box (the I2 sabotage) starts out of its guard window.
        Shot::Below => (speed * 4.0 / 64.0).max(0.3),
        Shot::Guard => -0.5,
        Shot::GuardNext => speed * 0.75 / 64.0,
    };
    let t = gap.max(0.0) / speed;
    (
        target - dir * (half + gap) + Vec3::Y * (0.5 * 9.81 * t * t),
        dir,
    )
}

/// Updates until `root` is idle and the ownership records settled (the end laws read that moment).
fn settle(app: &mut App, root: Entity, name: &str) {
    for _ in 0..SETTLE_CAP {
        if idle(app, &[root]) && ownership_report(app.world_mut()).is_some_and(|r| r.is_settled()) {
            return;
        }
        app.update();
    }
    panic!("GATE BROKEN: {name}: never quiet");
}

fn wakes(app: &App) -> Vec<Vec<u32>> {
    log(app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Wake { blocks, .. } => Some(blocks.clone()),
            _ => None,
        })
        .collect()
}

/// Every block of `s` is still a child of `root`, through `CompoundBlocks` and `ChildOf`.
fn all_static(app: &App, root: Entity, s: &Structure) -> bool {
    let world = app.world();
    let Some(blocks) = world.get::<CompoundBlocks>(root) else {
        return false;
    };
    blocks.0.len() == s.blocks().len()
        && blocks
            .0
            .iter()
            .all(|&c| world.get::<ChildOf>(c).is_some_and(|p| p.parent() == root))
}

fn end_laws(app: &mut App, root: Entity, s: &Structure, laws: &mut Laws) {
    check_impact_record(app, laws);
    check_caps(app, laws);
    let sets = check_bookkeeping(app, root, s, laws);
    if damage(app, root).is_some() {
        check_state(app, root, s, &sets, laws);
    }
    check_orphans(app, laws);
    check_quiet(app, laws);
}

/// One shipped thrown body at `member`'s level-2 target at `speed`.
pub fn throw_scene(
    member: &Member,
    shot: Shot,
    speed: f32,
    sabotage: ShotSabotage,
) -> Result<ShotReport, String> {
    let s = &member.structure;
    let mut setup = c_setup();
    setup.proving_ground.throw.speed = speed;
    let half = setup.proving_ground.throw.radius;
    let mut app = open_app(setup, 1);
    add_impact_watch(&mut app);
    add_kill_witness(&mut app);
    let root = crate::common::model_c::spawn_tower(&mut app, Arc::clone(s), 0);
    match sabotage {
        ShotSabotage::StripBlocks => {
            let children = app.world().get::<CompoundBlocks>(root).unwrap().0.clone();
            for c in children {
                app.world_mut().entity_mut(c).remove::<CompoundBlock>();
            }
        }
        ShotSabotage::NarrowRadius => {
            let mut c = app.world_mut().resource_mut::<DestructionConfig>();
            c.impact.max_radius = c.impact.min_radius;
        }
        _ => {}
    }
    let (origin, dir) = launch(s, member.x, shot, speed, half);
    app.world_mut().write_message(ThrowRequest {
        origin,
        direction: dir,
    });
    let end = steps(&app) + SHOT_STEPS;
    let mut untracked = false;
    while steps(&app) < end {
        app.update();
        if sabotage == ShotSabotage::UntrackBox && !untracked {
            let b = box_entity(&mut app);
            if let Some(b) = b.filter(|&b| body_of(&mut app, b).is_some()) {
                app.world_mut().entity_mut(b).remove::<ThrownBox>();
                untracked = true;
            }
        }
    }
    settle(&mut app, root, &member.name);
    let mut laws = Laws::default();
    let w = watch(&app);
    let c = w.config.clone();
    let first_step = w.first_steps.values().next().copied();
    let mine = |x: &&crate::model_c_gates::impact::Contact| x.thrown && x.root == root;
    let qualifying: Vec<_> = w
        .contacts
        .iter()
        .filter(mine)
        .filter(|x| {
            !x.guarded
                && matches!((x.impulse, x.mass), (Some(j), Some(m)) if j > c.min_impulse && j / m >= c.min_speed)
        })
        .copied()
        .collect();
    let best = qualifying.iter().map(|x| x.step).min().and_then(|at| {
        qualifying
            .iter()
            .filter(|x| x.step == at)
            .max_by(|a, b| a.impulse.unwrap().total_cmp(&b.impulse.unwrap()))
            .copied()
    });
    let estimated: Vec<f32> = w
        .contacts
        .iter()
        .filter(mine)
        .filter_map(|x| x.impulse)
        .collect();
    let guarded_over_at: Vec<u64> = w
        .contacts
        .iter()
        .filter(mine)
        .filter(|x| {
            x.guarded
                && matches!((x.impulse, x.mass), (Some(j), Some(m)) if j > c.min_impulse && j / m >= c.min_speed)
        })
        .map(|x| x.step)
        .collect();
    let guarded_over = !guarded_over_at.is_empty();
    let impacts = logged_impacts(&app);
    let all_wakes = wakes(&app);
    let in_window: Vec<u64> = impacts
        .iter()
        .map(|e| e.step)
        .filter(|&at| first_step.is_none_or(|f| at <= f + GUARD_WINDOW_STEPS))
        .collect();
    laws.check(in_window.is_empty(), || {
        format!("{GUARD_LAW}: impacts at steps {in_window:?}, box first step {first_step:?}")
    });
    let mut zone = 0;
    match shot {
        Shot::Wake => {
            laws.check(best.is_some(), || {
                format!(
                    "{IMPACT_SEEN_LAW}: no box contact over {} N·s and {} m/s ({} estimated, max {:?})",
                    c.min_impulse,
                    c.min_speed,
                    estimated.len(),
                    estimated.iter().copied().reduce(f32::max)
                )
            });
            if let Some(b) = best {
                let entry = impacts
                    .iter()
                    .find(|e| e.step == b.step && e.block == b.block);
                laws.check(entry.is_some(), || {
                    format!(
                        "{IMPACT_LAW}: no Impact on block {} at step {} (logged {impacts:?})",
                        b.block, b.step
                    )
                });
                if let Some(e) = entry {
                    let d = Vec3::from_array(e.direction_bits.map(f32::from_bits));
                    laws.check(d.dot(dir) > 0.0, || {
                        format!("{DIRECTION_LAW}: logged direction {d} against the throw {dir}")
                    });
                }
                let first = all_wakes.first();
                laws.check(first.is_some_and(|z| z.contains(&b.block)), || {
                    format!("{WAKE_LAW}: first wake {first:?} lacks block {}", b.block)
                });
                let centre = s.frame().to_world(s.blocks()[b.block as usize].center);
                let want =
                    oracle_zone(s, &s.intact_state(), centre, radius(b.impulse.unwrap(), &c))
                        .blocks;
                let mut want = want;
                want.sort_unstable();
                let mut got = first.cloned().unwrap_or_default();
                got.sort_unstable();
                zone = got.len();
                laws.check(got == want, || {
                    format!(
                        "{ZONE_LAW}: woke {} blocks, oracle {} (radius {})",
                        got.len(),
                        want.len(),
                        radius(b.impulse.unwrap(), &c)
                    )
                });
            }
        }
        Shot::Below => {
            assert!(
                !estimated.is_empty(),
                "GATE BROKEN: {}: the slow box never touched the building",
                member.name
            );
            let over: Vec<f32> = estimated
                .iter()
                .copied()
                .filter(|&j| j > c.min_impulse)
                .collect();
            laws.check(over.is_empty(), || {
                format!("{BELOW_LAW}: estimates over {}: {over:?}", c.min_impulse)
            });
            laws.check(
                impacts.is_empty() && all_wakes.is_empty() && all_static(&app, root, s),
                || {
                    format!(
                        "{NO_WAKE_LAW}: {} impacts, {} wakes, all static {}",
                        impacts.len(),
                        all_wakes.len(),
                        all_static(&app, root, s)
                    )
                },
            );
        }
        Shot::Guard => {
            assert!(
                guarded_over,
                "GATE BROKEN: {}: no over-threshold box contact inside the guard window",
                member.name
            );
        }
        Shot::GuardNext => {
            let next = first_step.map(|f| f + 1);
            let box_contacts: Vec<(u64, bool, Option<f32>)> = w
                .contacts
                .iter()
                .filter(mine)
                .map(|x| (x.step, x.guarded, x.impulse))
                .collect();
            assert!(
                next.is_some_and(|n| guarded_over_at.contains(&n)),
                "GATE BROKEN: {}: no over-threshold box contact in the step after the first \
                 ({next:?}; box contacts (step, guarded, impulse) {box_contacts:?})",
                member.name
            );
        }
    }
    end_laws(&mut app, root, s, &mut laws);
    laws.result(ShotReport {
        name: member.name.clone(),
        speed,
        first_step,
        best: best.map(|b| {
            let j = b.impulse.unwrap();
            (b.step, b.block, j, j / b.mass.unwrap())
        }),
        max_estimate: estimated.iter().copied().reduce(f32::max),
        impacts: impacts.len(),
        wakes: all_wakes.len(),
        zone,
    })
}

fn box_entity(app: &mut App) -> Option<Entity> {
    let world = app.world_mut();
    world
        .query_filtered::<Entity, With<ThrownBox>>()
        .iter(world)
        .next()
}

// ---- I5: a resting heavy impactor ------------------------------------------------------------

/// I5 inputs: a 1e6 kg box (a resting body gets j = m·g·dt = 1.53e5 N·s after a republish) and a
/// threshold under that, so the speed floor is the only filter.
pub const REST_MASS: f32 = 1.0e6;
pub const REST_MIN_IMPULSE: f32 = 5.0e4;
/// Throw speed and drop height of the I5 box, m/s and m: lands at sqrt(v² + 2 g h) = 0.33 m/s.
const REST_SPEED: f32 = 0.1;
const REST_DROP_M: f32 = 0.005;

#[derive(Debug)]
pub struct RestReport {
    pub landing_speed: f32,
    pub slept_at: u64,
    pub wake_step: u64,
    /// The box contacts on the tower after the wake commit: (step, impulse, j / m).
    pub republish: Vec<(u64, f32, f32)>,
}

/// I5 on t10x2x2: the box is dropped onto the roof centre, sleeps, then a debug hit (no push) wakes
/// a level-2 facade zone, which republishes the compound under the box. `min_speed` overrides the
/// shipped floor (the sabotage).
pub fn resting_scene(min_speed: Option<f32>) -> Result<RestReport, String> {
    let mut setup = c_setup();
    setup.proving_ground.throw.mass = REST_MASS;
    setup.proving_ground.throw.speed = REST_SPEED;
    setup.destruction.impact.min_impulse = REST_MIN_IMPULSE;
    if let Some(v) = min_speed {
        setup.destruction.impact.min_speed = v;
    }
    let floor = c_setup().destruction.impact.min_speed;
    let landing_speed = (REST_SPEED * REST_SPEED + 2.0 * 9.81 * REST_DROP_M).sqrt();
    assert!(
        landing_speed < floor / 2.0,
        "GATE BROKEN: the landing is not slow"
    );
    let s = tower(&setup, 10, (2, 2), SITE);
    let half = setup.proving_ground.throw.radius;
    let mut app = open_app(setup, 1);
    add_impact_watch(&mut app);
    add_kill_witness(&mut app);
    let root = crate::common::model_c::spawn_tower(&mut app, Arc::clone(&s), 0);
    let top = s
        .blocks()
        .iter()
        .filter(|b| b.min().x <= 0.0 && b.max().x >= 0.0 && b.min().z <= 0.0 && b.max().z >= 0.0)
        .map(|b| b.max().y)
        .fold(f32::NEG_INFINITY, f32::max);
    let origin = s
        .frame()
        .to_world(Vec3::new(0.0, top + half + REST_DROP_M, 0.0));
    app.world_mut().write_message(ThrowRequest {
        origin,
        direction: Vec3::NEG_Y,
    });
    let asleep = |app: &mut App| {
        let Some(b) = box_entity(app) else {
            return false;
        };
        app.world_mut()
            .run_system_once(move |bodies: JoltEntities, jolt: Res<JoltWorld>| {
                bodies
                    .body_of(b)
                    .and_then(|id| jolt.body(id).ok())
                    .is_some_and(|body| !body.is_active())
            })
            .unwrap_or(false)
    };
    let cap = steps(&app) + WAIT_CAP;
    while !asleep(&mut app) {
        assert!(steps(&app) < cap, "GATE BROKEN: the box never slept");
        app.update();
    }
    let slept_at = steps(&app);
    let roof_level = s.blocks().iter().map(|b| b.level).max().unwrap_or(0);
    hit(&mut app, facade_point(&s, 2, 0.0, 0.0), Vec3::ZERO);
    let cap = steps(&app) + WAIT_CAP;
    while wakes(&app).is_empty() {
        assert!(steps(&app) < cap, "GATE BROKEN: the debug hit woke nothing");
        app.update();
    }
    let wake_step = log(&app)
        .iter()
        .find_map(|e| match e {
            LogEntry::Wake { step, .. } => Some(*step),
            _ => None,
        })
        .unwrap();
    let end = steps(&app) + 128;
    while steps(&app) < end {
        app.update();
    }
    settle(&mut app, root, "t10x2x2");
    let w = watch(&app);
    let republish: Vec<(u64, f32, f32)> = w
        .contacts
        .iter()
        .filter(|x| x.thrown && x.root == root && x.step > wake_step)
        .filter_map(|x| Some((x.step, x.impulse?, x.impulse? / x.mass?)))
        .collect();
    assert!(
        republish.iter().any(|&(_, j, _)| j > REST_MIN_IMPULSE),
        "GATE BROKEN: no estimated box start over {REST_MIN_IMPULSE} N·s after the wake commit: {republish:?}"
    );
    let mut laws = Laws::default();
    let impacts = logged_impacts(&app);
    let n_wakes = wakes(&app).len();
    let roof_static = s
        .blocks()
        .iter()
        .enumerate()
        .filter(|(_, b)| b.level == roof_level)
        .all(|(i, _)| {
            let c = app.world().get::<CompoundBlocks>(root).unwrap().0[i];
            app.world()
                .get::<ChildOf>(c)
                .is_some_and(|p| p.parent() == root)
        });
    laws.check(impacts.is_empty() && n_wakes == 1 && roof_static, || {
        format!(
            "{FLOOR_LAW}: {} impacts ({impacts:?}), {n_wakes} wakes, roof static {roof_static}",
            impacts.len()
        )
    });
    end_laws(&mut app, root, &s, &mut laws);
    laws.result(RestReport {
        landing_speed,
        slept_at,
        wake_step,
        republish,
    })
}

// ---- R1: a flood of throws ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloodSabotage {
    None,
    /// One stray `ZoneBlock` with a body, spawned before the throws.
    StrayZone,
    /// The live `max_destruction_bodies` lowered below the world's zone bodies once zones exist.
    LowerBodyCap,
    /// The live `throw.max_live` lowered below the live boxes after the last throw.
    LowerThrowCap,
}

/// Flood inputs: throws per update, updates, the live cap and the launch gap (m).
pub const FLOOD_PER_UPDATE: usize = 4;
pub const FLOOD_UPDATES: usize = 8;
pub const FLOOD_MAX_LIVE: u32 = 8;
const FLOOD_GAP: f32 = 2.0;

#[derive(Debug)]
pub struct FloodReport {
    pub impacts: usize,
    pub dropped: u64,
    pub evicted: u64,
    pub most_zone_bodies: usize,
    pub most_thrown: usize,
}

fn flood_setup() -> GameSetup {
    let mut setup = c_setup();
    setup.proving_ground.throw.cooldown_seconds = 0.0;
    setup.proving_ground.throw.max_live = FLOOD_MAX_LIVE;
    setup
}

/// R1 flood: `FLOOD_UPDATES` updates of `FLOOD_PER_UPDATE` shipped throws each at the -Z facade
/// of t10x3x3, one level per update, four columns of boxes.
pub fn flood_scene(sabotage: FloodSabotage) -> Result<FloodReport, String> {
    let setup = flood_setup();
    let s = tower(&setup, 10, (3, 3), SITE);
    let speed = setup.proving_ground.throw.speed;
    let half = setup.proving_ground.throw.radius;
    let mut app = open_app(setup, 1);
    add_impact_watch(&mut app);
    add_kill_witness(&mut app);
    let root = crate::common::model_c::spawn_tower(&mut app, Arc::clone(&s), 0);
    if sabotage == FloodSabotage::StrayZone {
        app.world_mut().spawn((
            ZoneBlock {
                building: root,
                block: 0,
            },
            RigidBody::Dynamic,
            Collider::cuboid(Vec3::splat(0.5)).expect("cuboid"),
            Transform::from_xyz(SITE.x + 40.0, 2.0, SITE.y + 40.0),
        ));
    }
    let xs = [-4.6, -1.55, 1.55, 4.6];
    for u in 0..FLOOD_UPDATES {
        let level = 1 + u as u32;
        for &x in &xs[..FLOOD_PER_UPDATE] {
            let target = facade_point(&s, level, x, 0.0);
            let dir = (target - facade_point(&s, level, x, 1.0)).normalize();
            let t = FLOOD_GAP / speed;
            app.world_mut().write_message(ThrowRequest {
                origin: target - dir * (half + FLOOD_GAP) + Vec3::Y * (0.5 * 9.81 * t * t),
                direction: dir,
            });
        }
        app.update();
    }
    if sabotage == FloodSabotage::LowerThrowCap {
        let live = {
            let world = app.world_mut();
            world.query::<&ThrownBox>().iter(world).count() as u32
        };
        app.world_mut()
            .resource_mut::<ProvingGroundConfig>()
            .throw
            .max_live = live.saturating_sub(1);
    }
    let end = steps(&app) + SHOT_STEPS;
    let mut lowered = false;
    while steps(&app) < end {
        app.update();
        if sabotage == FloodSabotage::LowerBodyCap && !lowered {
            let n = {
                let world = app.world_mut();
                world.query::<&ZoneBlock>().iter(world).count() as u32
            };
            if n >= 2 {
                app.world_mut()
                    .resource_mut::<DestructionConfig>()
                    .max_destruction_bodies = n - 1;
                lowered = true;
            }
        }
    }
    settle(&mut app, root, "flood t10x3x3");
    let evicted = app.world().resource::<ThrowState>().evicted;
    let (dropped, most_zone_bodies, most_thrown) = {
        let w = watch(&app);
        (w.dropped, w.most_zone_bodies, w.most_thrown)
    };
    assert!(
        evicted >= 1 && dropped >= 1,
        "GATE BROKEN: the flood evicted {evicted} boxes and dropped {dropped} impacts"
    );
    let mut laws = Laws::default();
    end_laws(&mut app, root, &s, &mut laws);
    laws.result(FloodReport {
        impacts: logged_impacts(&app).len(),
        dropped,
        evicted,
        most_zone_bodies,
        most_thrown,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoxKill {
    /// The out box leaves the ground square sideways.
    Square,
    /// The city square widened by `DEEP_WIDEN` m (code and witness) before the throw: the out box
    /// flies off the physical ground and falls under the kill plane inside the square.
    Depth,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoxKillSabotage {
    None,
    /// The live city `ground_size` widened by 40 m after the witness took its snapshot.
    WiderSquare,
}

/// Widening of the city square in `BoxKill::Depth`, m.
const DEEP_WIDEN: f32 = 400.0;
/// Steps the box kill scene runs: the out box at 30 m/s leaves the square within ~5 and falls
/// 15 m in ~112.
const BOX_KILL_STEPS: u64 = 320;

/// The kill volume of the box witness, a snapshot of the config and the city when it is added.
#[derive(Resource, Clone, Copy)]
struct BoxVolume {
    depth: f32,
    half: f32,
}

/// Every thrown box the witness saw out of `BoxVolume`, by step, with its translation.
#[derive(Resource, Default)]
struct BoxWitness {
    out: BTreeMap<(u64, Entity), Vec3>,
}

fn witness_boxes(
    step: Res<PhysicsStep>,
    volume: Res<BoxVolume>,
    boxes: Query<(Entity, &Transform), With<ThrownBox>>,
    mut witness: ResMut<BoxWitness>,
) {
    for (e, t) in &boxes {
        let p = t.translation;
        if p.y < -volume.depth || p.x.abs() > volume.half || p.z.abs() > volume.half {
            witness.out.insert((step.get(), e), p);
        }
    }
}

fn thrown(app: &mut App) -> BTreeSet<Entity> {
    let world = app.world_mut();
    world
        .query_filtered::<Entity, With<ThrownBox>>()
        .iter(world)
        .collect()
}

fn widen(app: &mut App, by: f32) {
    let mut city = app.world_mut().resource_mut::<game::city::City>();
    Arc::make_mut(&mut city.layout).ground_size += by;
}

/// Two boxes thrown at the +X edge of the city square (no building, no cooldown): the out box from
/// 2 m inside the edge outwards, the in box from 40 m inside inwards. A witness ordered before
/// `kill_thrown_boxes` on every fixed step (one per update) records the boxes out of its snapshot
/// of the kill volume. Laws (`BOX_KILL_LAW`): every box seen out on a step is gone after that
/// update, every box that disappeared was seen out on that step, the out box is removed (in
/// `Depth` below the kill plane, inside the square), the in box is live at the end; plus the
/// orphan and quiet laws.
pub fn box_kill_scene(kind: BoxKill, sabotage: BoxKillSabotage) -> Result<String, String> {
    let mut setup = c_setup();
    setup.proving_ground.throw.cooldown_seconds = 0.0;
    let mut app = open_app(setup, 1);
    let edge = app
        .world()
        .resource::<game::city::City>()
        .layout
        .ground_size
        / 2.0;
    if kind == BoxKill::Depth {
        widen(&mut app, DEEP_WIDEN);
    }
    let volume = BoxVolume {
        depth: app
            .world()
            .resource::<DestructionConfig>()
            .lifetime
            .kill_depth,
        half: app
            .world()
            .resource::<game::city::City>()
            .layout
            .ground_size
            / 2.0,
    };
    app.insert_resource(volume)
        .init_resource::<BoxWitness>()
        .add_systems(
            FixedPostUpdate,
            witness_boxes
                .after(PhysicsSystems::Breakables)
                .before(kill_thrown_boxes),
        );
    if sabotage == BoxKillSabotage::WiderSquare {
        widen(&mut app, 40.0);
    }
    for (x, dir) in [(edge - 2.0, Vec3::X), (edge - 40.0, Vec3::NEG_X)] {
        app.world_mut().write_message(ThrowRequest {
            origin: Vec3::new(x, 5.0, 0.0),
            direction: dir,
        });
    }
    app.update();
    let boxes = thrown(&mut app);
    assert_eq!(
        boxes.len(),
        2,
        "GATE BROKEN: box kill: {} boxes thrown",
        boxes.len()
    );
    let x_of = |app: &App, e: Entity| {
        app.world()
            .get::<Transform>(e)
            .map_or(f32::NAN, |t| t.translation.x)
    };
    let mut by_x: Vec<Entity> = boxes.iter().copied().collect();
    by_x.sort_by(|&a, &b| x_of(&app, b).total_cmp(&x_of(&app, a)));
    let (out_box, in_box) = (by_x[0], by_x[1]);
    let mut laws = Laws::default();
    let mut live = boxes;
    let mut removed: Option<(u64, Vec3)> = None;
    let end = steps(&app) + BOX_KILL_STEPS;
    while steps(&app) < end {
        app.update();
        let step = steps(&app);
        let now = thrown(&mut app);
        let w = app.world().resource::<BoxWitness>();
        for &e in live.difference(&now) {
            let seen = w.out.get(&(step, e)).copied();
            laws.check(seen.is_some(), || {
                format!("{BOX_KILL_LAW}: box {e} removed at step {step} while inside the volume")
            });
            if e == out_box {
                removed = seen.map(|p| (step, p));
            }
        }
        let spared: Vec<Entity> = w
            .out
            .keys()
            .filter(|&&(s, e)| s == step && now.contains(&e))
            .map(|&(_, e)| e)
            .collect();
        laws.check(spared.is_empty(), || {
            format!("{BOX_KILL_LAW}: boxes {spared:?} out of the volume at step {step} not removed")
        });
        live = now;
    }
    laws.check(removed.is_some(), || {
        format!("{BOX_KILL_LAW}: the out box was never removed")
    });
    if kind == BoxKill::Depth {
        laws.check(
            removed.is_some_and(|(_, p)| p.y < -volume.depth && p.x.abs() <= volume.half),
            || format!("{BOX_KILL_LAW}: the out box was not removed by depth: {removed:?}"),
        );
    }
    laws.check(live.contains(&in_box), || {
        format!("{BOX_KILL_LAW}: the in box was removed")
    });
    check_orphans(&mut app, &mut laws);
    check_quiet(&app, &mut laws);
    laws.result(format!(
        "{kind:?} edge={edge} half={} depth={} removed={removed:?} live={}",
        volume.half,
        volume.depth,
        live.len()
    ))
}
