//! Quiet building scenes (TASK-047, `model_d_cases/quiet.rs`), on the shipped fragment tuning of
//! `game/stress.ron` (pattern pieces) with 1 Jolt worker unless named: a quiet building skips its
//! per-building work between its judgement ticks (`destruction::stress::quiet`), and each scene
//! runs with `idle_skip` on and off, or under the test-only `QuietAudit`, which replays the full
//! work of every building the skip would skip.
//!
//! - `quiet_tower`: t30x2x2 demolished at level 10; the floors above lie on the ground as one
//!   large island, the stump stands; quiet about 3600 steps after the hit.
//! - The wake acts (`Act`) on that scene, between two judgement ticks of the quiet building.
//! - `retire_scene`: t3x1x1 demolished whole by one 9 m hit; once quiet, both caps are set to 1
//!   (marks 0) so that the debris budget takes every piece and island left (merged on the ground,
//!   or removed) and the building retires (the shipped caps leave 18-126 pieces that the rest
//!   merge does not take: known unsupported, or members of a kept slept pile).
//! - `two_towers`: t10x2x2 A at `SITE` and B at `SITE + (40, 0)`, each demolished at level 4, with
//!   `max_destruction_bodies: 220` (mark 165) and `max_islands_in_flight: 2` (mark 1), picked by a
//!   scan (caps 180, 220, 267, 320; scratch `s3-probe-scan.txt`): A settles under both marks
//!   (89 pieces, 1 island) and B's collapse pushes both past them (212 pieces, 2 islands), so the
//!   budget evicts A's oldest pieces and its island while A is quiet.

use super::hits::{Target, aim};
use super::islands::islands_of;
use super::{SITE, Scene, demolish_level, tower_scene};
use crate::common::model_c::{spawn_tower, tower};
use crate::common::model_d::*;
use crate::common::steps;
use bevy::prelude::*;
use game::config::GameSetup;
use game::destruction::config::DestructionConfig;
use game::destruction::stress::{QuietAudit, QuietReport, QuietState, StressProfile, TickPhases};
use game::destruction::{CollapseCue, CompoundBlocks, KeepDebrisLive, LogEntry};
use game::proving_ground::{ThrowRequest, ThrownBox};
use oxijolt_bevy::LinearVelocity;
use std::sync::Arc;
use structure::Structure;

/// Steps a scene may take to reach a quiet state (harness bound).
pub const QUIET_BOUND: u64 = 6144;

/// Steps a gate watches a quiet building.
pub const WINDOW: u64 = 1024;

/// Steps between two judgement ticks of a quiet building (`lifetime.rest_seconds` = 2 s at 64 Hz).
pub const JUDGEMENT_STEPS: u64 = 128;

/// The shipped model D setup with `idle_skip` `on` and `workers` Jolt workers.
pub fn quiet_setup(on: bool, workers: u32) -> GameSetup {
    let mut setup = d_setup();
    setup.destruction.idle_skip = on;
    setup.physics.jobs = game::physics::Jobs::JoltPool { workers };
    setup
}

/// The quiet state of `root` (`Active` before its model D state exists).
pub fn quiet_of(app: &App, root: Entity) -> QuietState {
    stress(app, root).map_or(QuietState::Active, |s| s.quiet_state())
}

/// Updates until `root`'s quiet state is `want`, at most `bound` steps (else GATE broken).
pub fn until_state(app: &mut App, root: Entity, want: QuietState, bound: u64, what: &str) {
    for _ in 0..bound {
        if quiet_of(app, root) == want {
            return;
        }
        app.update();
    }
    assert_eq!(
        quiet_of(app, root),
        want,
        "GATE broken: {what}: not {want:?} within {bound} steps"
    );
}

/// Updates until `root` has been quiet (or retired) for `steps` updates in a row and its next
/// judgement tick is `JUDGEMENT_STEPS / 2` steps away, at most `QUIET_BOUND` steps.
pub fn until_settled_quiet(app: &mut App, root: Entity, quiet_for: u64, what: &str) {
    let mut run = 0;
    for _ in 0..QUIET_BOUND {
        run = if quiet_of(app, root) == QuietState::Active {
            0
        } else {
            run + 1
        };
        let due = stress(app, root).map_or(0, |s| s.support_due);
        if run >= quiet_for && due == steps(app) + JUDGEMENT_STEPS / 2 {
            return;
        }
        app.update();
    }
    panic!("GATE broken: {what}: not quiet for {quiet_for} steps within {QUIET_BOUND}");
}

/// Runs `n` updates.
pub fn run(app: &mut App, n: u64) {
    for _ in 0..n {
        app.update();
    }
}

/// Inserts a fresh `QuietAudit` into `app` and returns it.
pub fn insert_audit(app: &mut App) -> QuietAudit {
    let audit = QuietAudit::default();
    app.insert_resource(audit.clone());
    audit
}

/// The report of `audit` so far.
pub fn report(audit: &QuietAudit) -> QuietReport {
    audit.0.lock().expect("the quiet audit").clone()
}

/// The audit's verdict: it compared some building ticks and none differed.
pub fn audit_laws(name: &str, r: &QuietReport) -> Vec<String> {
    let mut laws = Vec::new();
    if r.audited == 0 {
        laws.push(format!(
            "{name}: GATE broken: the quiet audit compared nothing"
        ));
    }
    if r.mismatches > 0 {
        laws.push(format!(
            "{name}: {} of {} audited building ticks differ from the full work: {:#?}",
            r.mismatches, r.audited, r.first
        ));
    }
    laws
}

/// What a run gives for an on/off comparison: its log and cues, the step its steps count from
/// (the first hit: the precompute wait before it depends on the pool) and the building's id.
pub struct Record {
    pub log: Vec<LogEntry>,
    pub cues: Vec<CollapseCue>,
    pub origin: u64,
    pub id: u64,
}

pub fn record(app: &App, root: Entity, origin: u64) -> Record {
    Record {
        log: entries(app),
        cues: cues(app),
        origin,
        id: stable_id(app, root),
    }
}

/// a1's scene with `idle_skip` `on`: the tower demolished at level 10; returns the scene and the
/// hit's step. With `ball`, a thrown ball parked on the ground 25 m from the tower before the hit
/// (its body is older than the island's).
pub fn quiet_tower(on: bool, workers: u32, ball: bool) -> (Scene, u64) {
    let mut scene = tower_scene(quiet_setup(on, workers), 30, (2, 2));
    if ball {
        let origin = Vec3::new(SITE.x + 25.0, 1.0, SITE.y + 25.0);
        scene.app.world_mut().write_message(ThrowRequest {
            origin,
            direction: Vec3::NEG_Y,
        });
        run(&mut scene.app, 4);
        assert!(
            ball_of(&mut scene.app).is_some(),
            "GATE broken: no parked ball"
        );
    }
    let hit = steps(&scene.app);
    demolish_level(&mut scene, 10);
    (scene, hit)
}

/// The thrown ball, if one exists.
pub fn ball_of(app: &mut App) -> Option<Entity> {
    let world = app.world_mut();
    world
        .query_filtered::<Entity, With<ThrownBox>>()
        .iter(world)
        .next()
}

/// The world poses of `root`'s island `island` blocks (`blocks`), with their half extents.
pub fn island_boxes(
    app: &App,
    root: Entity,
    s: &Structure,
    island: Entity,
    blocks: &[u32],
) -> Vec<(Vec3, Transform)> {
    let pose = *app.world().get::<Transform>(island).expect("island pose");
    let children = &app.world().get::<CompoundBlocks>(root).expect("blocks").0;
    blocks
        .iter()
        .filter_map(|&b| {
            let child = app.world().get::<Transform>(children[b as usize])?;
            Some((
                s.blocks()[b as usize].half_extents,
                pose.mul_transform(*child),
            ))
        })
        .collect()
}

/// The island of `root` with the most blocks, and its blocks.
pub fn largest_island(app: &App, root: Entity) -> (Entity, Vec<u32>) {
    islands_of(app, root)
        .into_iter()
        .max_by_key(|(e, b)| (b.len(), *e))
        .expect("GATE broken: the building has no island")
}

/// What a wake gate does to the quiet building of `quiet_tower`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    /// A 1.5 m `DamageHit` on the stump at level 5 (W2).
    Hit,
    /// The parked ball, 6 m over the island's highest block, falling at 15 m/s (W3 + W4).
    BallOnIsland,
    /// The shipped ball thrown at a level-5 column of the stump (W3).
    BallOnStump,
    /// 0.3 m/s up written on the largest island's `LinearVelocity` (W4), after the budget took
    /// every piece (`max_destruction_bodies` set to 1 once quiet): no piece wakes with the island
    /// and no contact starts in the nudge's tick, so only its own motion can wake the building.
    Nudge,
}

/// One arm of a wake gate.
pub struct WakeRun {
    pub record: Record,
    /// Steps from the hit to the act's preparation and to the act (the on arm picks them, the
    /// off arm takes them).
    pub prep: u64,
    pub at: u64,
    /// The building's live pieces when the act was written.
    pub pieces_before: usize,
    /// The building was quiet when the act was written.
    pub quiet_before: bool,
    /// The profiled ticks from the act on (on arm).
    pub ticks: Vec<TickPhases>,
    pub audit: Option<QuietReport>,
}

/// A wake gate's arm: `quiet_tower`, settled quiet (on arm, `at: None`) or at the given steps
/// after the hit (off arm), the act's preparation, the act, then `after` steps; with `audit` the
/// audit runs from the act on.
pub fn wake_run(on: bool, act: Act, at: Option<(u64, u64)>, after: u64, audit: bool) -> WakeRun {
    let (mut scene, hit) = quiet_tower(on, 1, act == Act::BallOnIsland);
    let root = scene.root;
    let to = |app: &mut App, rel: u64| {
        while steps(app) < hit + rel {
            app.update();
        }
    };
    let (prep, at) = match at {
        Some((prep, at)) => {
            to(&mut scene.app, prep);
            prepare(&mut scene.app, act);
            to(&mut scene.app, at);
            (prep, at)
        }
        None => {
            until_settled_quiet(&mut scene.app, root, 512, "wake gate");
            let prep = steps(&scene.app) - hit;
            if prepare(&mut scene.app, act) {
                until_settled_quiet(&mut scene.app, root, 512, "wake gate, prepared");
            }
            (prep, steps(&scene.app) - hit)
        }
    };
    let quiet_before = quiet_of(&scene.app, root) == QuietState::Quiet;
    let pieces_before = stress(&scene.app, root).map_or(0, |s| s.live_pieces());
    let audit = audit.then(|| insert_audit(&mut scene.app));
    if on {
        scene.app.insert_resource(StressProfile::default());
    }
    act_on(&mut scene, act);
    run(&mut scene.app, after);
    let ticks = scene
        .app
        .world()
        .get_resource::<StressProfile>()
        .map(|p| p.0.clone())
        .unwrap_or_default();
    WakeRun {
        record: record(&scene.app, root, hit),
        prep,
        at,
        pieces_before,
        quiet_before,
        ticks,
        audit: audit.as_ref().map(report),
    }
}

/// The act's preparation (`Act::Nudge`: the pieces' cap set to 1); whether there was one.
fn prepare(app: &mut App, act: Act) -> bool {
    if act != Act::Nudge {
        return false;
    }
    let mut config = app.world_mut().resource_mut::<DestructionConfig>();
    config.max_destruction_bodies = 1;
    true
}

fn act_on(scene: &mut Scene, act: Act) {
    let (root, s) = (scene.root, Arc::clone(&scene.structure));
    let app = &mut scene.app;
    match act {
        Act::Hit => demolish(app, level_point(&s, 5), s.frame().rotation * Vec3::X, 1.5),
        Act::BallOnIsland => {
            let (island, blocks) = largest_island(app, root);
            let top = island_boxes(app, root, &s, island, &blocks)
                .into_iter()
                .map(|(_, t)| t.translation)
                .max_by(|a, b| a.y.total_cmp(&b.y))
                .expect("island blocks");
            let ball = ball_of(app).expect("GATE broken: the parked ball is gone");
            let world = app.world_mut();
            world.entity_mut(ball).insert((
                Transform::from_translation(top + Vec3::Y * 6.0),
                LinearVelocity(Vec3::NEG_Y * 15.0),
            ));
        }
        Act::BallOnStump => {
            // `punch::punch_scene`'s aim: the shipped ball 0.5 s of flight out, gravity made up.
            let throw = d_setup().proving_ground.throw;
            let (_, point) = aim(&s, Target::Column(5)).expect("GATE broken: no column");
            let direction = s.frame().rotation * Vec3::Z;
            let gap = (0.5 * throw.speed).clamp(0.5, 30.0);
            let t = gap / throw.speed;
            let origin = point - direction * (throw.radius + gap) + Vec3::Y * (0.5 * 9.81 * t * t);
            app.world_mut()
                .write_message(ThrowRequest { origin, direction });
        }
        Act::Nudge => {
            let (island, _) = largest_island(app, root);
            app.world_mut()
                .entity_mut(island)
                .insert(LinearVelocity(Vec3::new(0.0, 0.3, 0.0)));
        }
    }
}

/// The retire scene (module docs) with `idle_skip` `on`: returns the scene, the hit's step and
/// the step (from the hit) at which the pieces' cap was set to 1. `top_only`: the hit takes only
/// the top floor (a 4 m hit at level 2), so the stump stays standing.
pub fn retire_scene(on: bool, cap_at: Option<u64>, top_only: bool) -> (Scene, u64, u64) {
    let mut scene = tower_scene(quiet_setup(on, 1), 3, (1, 1));
    let s = Arc::clone(&scene.structure);
    let hit = steps(&scene.app);
    let (at, r) = if top_only {
        (level_point(&s, 2), 2.0)
    } else {
        (level_point(&s, 1), 9.0)
    };
    demolish(&mut scene.app, at, Vec3::X, r);
    let root = scene.root;
    let cap_at = match cap_at {
        Some(c) => {
            while steps(&scene.app) < hit + c {
                scene.app.update();
            }
            c
        }
        None => {
            until_state(
                &mut scene.app,
                root,
                QuietState::Quiet,
                QUIET_BOUND,
                "retire",
            );
            steps(&scene.app) - hit
        }
    };
    let mut config = scene.app.world_mut().resource_mut::<DestructionConfig>();
    config.max_destruction_bodies = 1;
    config.max_islands_in_flight = 1;
    (scene, hit, cap_at)
}

/// The two-tower scene (module docs) with `idle_skip` `on`: both towers, A demolished; returns
/// the App, the roots (A, B), the structures and the hit's step.
pub fn two_towers(on: bool) -> (App, [Entity; 2], [Arc<Structure>; 2], u64) {
    let mut setup = quiet_setup(on, 1);
    setup.destruction.max_destruction_bodies = 220;
    setup.destruction.max_islands_in_flight = 2;
    let mut app = open_d(crate::common::clone_setup(&setup), 1);
    let sa = tower(&setup, 10, (2, 2), SITE);
    let sb = tower(&setup, 10, (2, 2), SITE + Vec2::new(40.0, 0.0));
    let a = spawn_tower(&mut app, Arc::clone(&sa), 0);
    let b = spawn_tower(&mut app, Arc::clone(&sb), 1);
    wait_precompute(&mut app, a);
    wait_precompute(&mut app, b);
    let hit = steps(&app);
    demolish_tower(&mut app, &sa);
    (app, [a, b], [sa, sb], hit)
}

/// The level-4 demolition of a t10x2x2.
pub fn demolish_tower(app: &mut App, s: &Structure) {
    let r = footprint_radius(s) + 0.5;
    demolish(app, level_point(s, 4), s.frame().rotation * Vec3::X, r);
}

/// A bare live zone (no body) at `at` (as `piles::zone`).
pub fn zone_at(app: &mut App, at: Vec3) -> (Entity, KeepDebrisLive) {
    let zone = KeepDebrisLive {
        radius: 2.5,
        floor: 2.0,
    };
    let e = app
        .world_mut()
        .spawn((Transform::from_translation(at), zone))
        .id();
    (e, zone)
}

/// The steps (after `from`) at which a `LogEntry` of building `id` removed or merged blocks of
/// `blocks` (`Rubble`, `Killed`), and pieces (`PiecesRubble`, `PiecesKilled`) at the steps of
/// `evicting`.
pub fn evicted_of(
    log: &[LogEntry],
    id: u64,
    from: u64,
    blocks: &[u32],
    evicting: &std::collections::BTreeSet<u64>,
) -> (usize, usize) {
    let (mut pieces, mut islands) = (0, 0);
    for e in log {
        match e {
            LogEntry::PiecesRubble {
                step,
                building,
                pieces: p,
            } if *building == id && *step > from && evicting.contains(step) => pieces += p.len(),
            LogEntry::PiecesKilled {
                step,
                building,
                pieces: p,
            } if *building == id && *step > from && evicting.contains(step) => pieces += p.len(),
            LogEntry::Rubble {
                step,
                building,
                blocks: b,
            }
            | LogEntry::Killed {
                step,
                building,
                blocks: b,
            } if *building == id && *step > from && b.iter().any(|x| blocks.contains(x)) => {
                islands += 1
            }
            _ => {}
        }
    }
    (pieces, islands)
}
