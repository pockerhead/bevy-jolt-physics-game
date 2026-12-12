//! Model C harness: city-on apps behind one process-wide lock, the deterministic start (no fixed
//! tick until every structure has an outcome), and readers of every plugin failure message.

use super::{body_of, steps};
use bevy::ecs::message::Message;
use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;
use game::city::CityProgress;
use game::config::GameSetup;
use game::destruction::{
    BuildingDamage, CompoundProgress, DamageHit, DestructionLog, LogEntry, spawn_standalone,
};
use game::proving_ground::building::tower_building;
use game::{build_app, finish_headless};
use oxijolt_bevy::{
    BodyCreationFailed, BodyInputRejected, BodyRemovalFailed, BreakableJointRejected,
    CharacterCreationFailed, CharacterInputRejected, CharacterLiveChangeUnsupported,
    CompoundRebuildFailed, DetachFailed, JointBroken, JointCreationFailed,
    JointLiveChangeUnsupported, JointOrphaned, JointRemovalFailed, PhysicsStep, PhysicsSystems,
    UnsupportedBreakable,
};
use std::fmt::Debug;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use structure::Structure;

/// Wall-clock cap of the harness loops (harness bound, not tuning).
const CAP: Duration = Duration::from_secs(600);

/// One city-on App at a time per test process: each holds about half a million compound children.
static CITY: Mutex<()> = Mutex::new(());

pub fn city_lock() -> MutexGuard<'static, ()> {
    CITY.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Every `M` read after the physics sets of each tick, with the step it was read at.
#[derive(Resource)]
pub struct Seen<M: Message>(pub Vec<(u64, M)>);

fn collect<M: Message + Clone>(
    mut reader: MessageReader<M>,
    step: Res<PhysicsStep>,
    mut seen: ResMut<Seen<M>>,
) {
    let at = step.get();
    seen.0.extend(reader.read().cloned().map(|m| (at, m)));
}

fn add_collector<M: Message + Clone>(app: &mut App) {
    app.insert_resource(Seen::<M>(Vec::new())).add_systems(
        FixedPostUpdate,
        collect::<M>.after(PhysicsSystems::Breakables),
    );
}

pub fn seen<M: Message>(app: &App) -> &[(u64, M)] {
    &app.world()
        .get_resource::<Seen<M>>()
        .expect("GATE BROKEN: message collectors not added")
        .0
}

/// Collects every failure message of the plugin and `JointBroken`.
pub fn add_diagnostics(app: &mut App) {
    add_collector::<BodyCreationFailed>(app);
    add_collector::<BodyRemovalFailed>(app);
    add_collector::<BodyInputRejected>(app);
    add_collector::<JointCreationFailed>(app);
    add_collector::<JointRemovalFailed>(app);
    add_collector::<JointOrphaned>(app);
    add_collector::<JointLiveChangeUnsupported>(app);
    add_collector::<UnsupportedBreakable>(app);
    add_collector::<BreakableJointRejected>(app);
    add_collector::<CompoundRebuildFailed>(app);
    add_collector::<DetachFailed>(app);
    add_collector::<CharacterCreationFailed>(app);
    add_collector::<CharacterInputRejected>(app);
    add_collector::<CharacterLiveChangeUnsupported>(app);
    add_collector::<JointBroken>(app);
}

fn describe<M: Message + Debug>(app: &App, name: &str, out: &mut Vec<String>) {
    let all = seen::<M>(app);
    if let Some((step, first)) = all.first() {
        out.push(format!(
            "{name}: {} (first at step {step}: {first:?})",
            all.len()
        ));
    }
}

/// Every plugin failure message seen so far, one line per kind; empty when the diagnostics are
/// quiet. `JointBroken` is not a failure and is not listed.
pub fn failures(app: &App) -> Vec<String> {
    let mut out = Vec::new();
    describe::<BodyCreationFailed>(app, "BodyCreationFailed", &mut out);
    describe::<BodyRemovalFailed>(app, "BodyRemovalFailed", &mut out);
    describe::<BodyInputRejected>(app, "BodyInputRejected", &mut out);
    describe::<JointCreationFailed>(app, "JointCreationFailed", &mut out);
    describe::<JointRemovalFailed>(app, "JointRemovalFailed", &mut out);
    describe::<JointOrphaned>(app, "JointOrphaned", &mut out);
    describe::<JointLiveChangeUnsupported>(app, "JointLiveChangeUnsupported", &mut out);
    describe::<UnsupportedBreakable>(app, "UnsupportedBreakable", &mut out);
    describe::<BreakableJointRejected>(app, "BreakableJointRejected", &mut out);
    describe::<CompoundRebuildFailed>(app, "CompoundRebuildFailed", &mut out);
    describe::<DetachFailed>(app, "DetachFailed", &mut out);
    describe::<CharacterCreationFailed>(app, "CharacterCreationFailed", &mut out);
    describe::<CharacterInputRejected>(app, "CharacterInputRejected", &mut out);
    describe::<CharacterLiveChangeUnsupported>(app, "CharacterLiveChangeUnsupported", &mut out);
    out
}

/// The headless game App with the failure collectors, started deterministically: updates with a
/// zero time step (no fixed tick) until every structure has an outcome, then `k` fixed ticks per
/// update. The compounds then start at the same `PhysicsStep` in every run.
pub fn city_app(setup: GameSetup, k: u32) -> App {
    let seed = setup.seed;
    let mut app = build_app(setup);
    app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
    add_diagnostics(&mut app);
    finish_headless(&mut app);
    let start = Instant::now();
    loop {
        app.update();
        if app
            .world()
            .get_resource::<CityProgress>()
            .is_some_and(CityProgress::structures_terminal)
        {
            break;
        }
        assert!(
            start.elapsed() < CAP,
            "GATE BROKEN: seed {seed}: structures not terminal"
        );
        std::thread::yield_now();
    }
    assert_eq!(steps(&app), 0, "GATE BROKEN: a fixed tick before the start");
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(k));
    app
}

pub fn compounds(app: &App) -> &CompoundProgress {
    app.world().resource::<CompoundProgress>()
}

/// Updates until the compounds are done (or refused); returns the updates taken.
pub fn run_until_compounds(app: &mut App) -> u32 {
    let start = Instant::now();
    let mut updates = 0;
    while !compounds(app).done() && !compounds(app).refused {
        app.update();
        updates += 1;
        assert!(
            start.elapsed() < CAP,
            "GATE BROKEN: compounds not done after {updates} updates: {:?}",
            compounds(app)
        );
    }
    updates
}

/// Updates until `PhysicsStep` reaches `step` (the step must be reachable in whole updates).
pub fn run_to(app: &mut App, step: u64) {
    while steps(app) < step {
        app.update();
    }
    assert_eq!(
        steps(app),
        step,
        "GATE BROKEN: step {step} not aligned to k"
    );
}

// ---- damage scenes ------------------------------------------------------------------------------

/// `setup` with the rest merge off: resting debris stays dynamic (`rest_seconds` and
/// `still_seconds` = 1e9 s); the kill plane stays on. For gates about the dynamic phase.
pub fn rest_off(mut setup: GameSetup) -> GameSetup {
    setup.destruction.lifetime.rest_seconds = 1e9;
    setup.destruction.lifetime.still_seconds = 1e9;
    setup
}

/// `setup` with impact damage off (`impact.min_impulse` = `f32::MAX`): only debug hits wake zones.
/// For gates whose premise is the debug-hit path alone.
pub fn impacts_off(mut setup: GameSetup) -> GameSetup {
    setup.destruction.impact.min_impulse = f32::MAX;
    setup
}

/// The headless game App with the city compounds off, the failure collectors and `k` fixed ticks
/// per update, warmed up (the clock runs). Standalone compounds are spawned into it.
pub fn open_app(mut setup: GameSetup, k: u32) -> App {
    setup.destruction.city_compounds = false;
    let mut app = build_app(setup);
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(k));
    add_diagnostics(&mut app);
    finish_headless(&mut app);
    app.update();
    app.update();
    assert_eq!(steps(&app), u64::from(k), "GATE BROKEN: the clock");
    app
}

/// A rectangular tower without facade tiers centered on `center` (world x/z), shipped structure
/// config, 3.6 m floors, axis 0.
pub fn tower(setup: &GameSetup, floors: u32, bays: (u32, u32), center: Vec2) -> Arc<Structure> {
    let cfg = &setup.structure;
    let building = tower_building(
        floors,
        bays,
        3.6,
        0.0,
        cfg.bay_span,
        cfg.column.width,
        center,
    );
    Arc::new(structure::generate(&building, cfg).expect("GATE BROKEN: tower generates"))
}

/// Spawns `structure` as standalone compound `n` and updates until its root has a body.
pub fn spawn_tower(app: &mut App, structure: Arc<Structure>, n: u32) -> Entity {
    let root = spawn_standalone(app.world_mut(), structure, n);
    for _ in 0..8 {
        app.update();
        if body_of(app, root).is_some() {
            return root;
        }
    }
    panic!("GATE BROKEN: standalone root {n} has no body");
}

pub fn hit(app: &mut App, center: Vec3, direction: Vec3) {
    app.world_mut().write_message(DamageHit {
        center,
        direction,
        radius: None,
    });
}

pub fn damage(app: &App, root: Entity) -> Option<&BuildingDamage> {
    app.world().get::<BuildingDamage>(root)
}

pub fn log(app: &App) -> &[LogEntry] {
    &app.world().resource::<DestructionLog>().0
}

/// No op in flight and no hit waiting on any of `roots`.
pub fn idle(app: &App, roots: &[Entity]) -> bool {
    roots
        .iter()
        .all(|&r| damage(app, r).is_none_or(|d| d.op.is_none() && d.hits.is_empty()))
}

/// Every zone of every damaged root in `roots` armed, no op in flight, and no push running.
pub fn armed(app: &App, roots: &[Entity]) -> bool {
    idle(app, roots)
        && roots.iter().all(|&r| {
            damage(app, r).is_some_and(|d| {
                d.zones
                    .iter()
                    .all(|z| z.armed_at.is_some() && z.push_until.is_none())
            })
        })
}

/// Updates until `done(app)` or `cap` steps passed; returns whether it got there.
pub fn run_until(app: &mut App, cap: u64, done: impl Fn(&App) -> bool) -> bool {
    let end = steps(app) + cap;
    while steps(app) < end {
        if done(app) {
            return true;
        }
        app.update();
    }
    done(app)
}

/// World point `out` m outside the outer -Z face of level `level` of `s` (local x = `x`), at the
/// mid height of the level's columns.
pub fn facade_point(s: &Structure, level: u32, x: f32, out: f32) -> Vec3 {
    let column = s
        .blocks()
        .iter()
        .find(|b| b.kind == structure::BlockKind::Column && b.level == level)
        .expect("GATE BROKEN: no column on the level");
    let z = s
        .blocks()
        .iter()
        .filter(|b| b.level == level)
        .map(|b| b.min().z)
        .fold(f32::INFINITY, f32::min);
    s.frame().to_world(Vec3::new(x, column.center.y, z - out))
}
