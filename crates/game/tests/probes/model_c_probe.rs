//! Measurement probes of model C (static compound buildings, detach to bodies and islands). They
//! print `PROBE ...` lines and assert only harness conditions; the numbers they measure decide the
//! design of the destruction systems and their gates.
//!
//! Run one at a time, in release:
//! `cargo test -p game --release --test probes -- --ignored --nocapture --test-threads 1 model_c_probe::<name>`
//! and extract with `grep -o "PROBE .*"`.

use bevy::ecs::message::Message;
use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;
use bevy::transform::TransformPlugin;
use oxijolt_bevy::oxijolt::limits::MAX_MASS;
use oxijolt_bevy::oxijolt::{
    self, FixedConstraintSettings, RVec3, Real, Vec3 as JoltVec3, WorldSettings,
};
use oxijolt_bevy::{
    BodyCreationFailed, BodyRemovalFailed, Collider, CompoundRebuildFailed, DetachError,
    DetachFailed, DetachIsland, FixedJoint, GravityScale, JointCreationFailed, JointOrphaned,
    JoltDiagnostics, JoltEntities, JoltPlugin, JoltSettings, JoltWorld, Mass, PhysicsStep,
    PhysicsSystems, RigidBody, ownership_report,
};

/// The fixed rate: Bevy's default, 64 Hz.
const HZ: f64 = 64.0;
/// Half extent of a block cube, m.
const HALF: f32 = 0.5;
/// Columns of the probe compound along x.
const COLUMNS: u32 = 4;
/// Levels of the probe compound along y.
const LEVELS: u32 = 6;
/// Half extent of the buried sentinel cube, m.
const SENTINEL_HALF: f32 = 0.05;
/// Depth of the sentinel below the root, m.
const SENTINEL_DEPTH: f32 = 1.0;
/// Height of the compound root, m.
const ROOT_Y: f32 = 5.0;
/// Ticks a body or a commit may take before the harness gives up.
const WAIT_LIMIT: u32 = 16;

/// Every `M` seen after the physics sets of each tick, with the step it was read at.
#[derive(Resource)]
struct Seen<M: Message>(Vec<(u64, M)>);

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

fn seen<M: Message>(app: &App) -> &[(u64, M)] {
    &app.world().resource::<Seen<M>>().0
}

/// The first step at whose end, in `FixedPostUpdate` after the break pass, `target` has a body.
#[derive(Resource, Default)]
struct Watch {
    target: Option<Entity>,
    first_body_step: Option<u64>,
}

fn watch(mut w: ResMut<Watch>, step: Res<PhysicsStep>, bodies: JoltEntities) {
    if let (Some(target), None) = (w.target, w.first_body_step)
        && bodies.body_of(target).is_some()
    {
        w.first_body_step = Some(step.get());
    }
}

/// A headless app with the plugin at 64 Hz and default settings; the first update runs no tick.
fn app(gravity: bool) -> App {
    let world = if gravity {
        WorldSettings::default()
    } else {
        WorldSettings::default().gravity(oxijolt::Vec3::ZERO)
    };
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, TransformPlugin))
        .add_plugins(JoltPlugin::new(JoltSettings::new(world)).expect("default settings are valid"))
        .insert_resource(Time::<Fixed>::from_hz(HZ))
        .insert_resource(TimeUpdateStrategy::FixedTimesteps(1))
        .init_resource::<Watch>()
        .add_systems(FixedPostUpdate, watch.after(PhysicsSystems::Breakables));
    add_collector::<DetachFailed>(&mut app);
    add_collector::<BodyCreationFailed>(&mut app);
    add_collector::<BodyRemovalFailed>(&mut app);
    add_collector::<JointOrphaned>(&mut app);
    add_collector::<JointCreationFailed>(&mut app);
    add_collector::<CompoundRebuildFailed>(&mut app);
    app.update();
    app
}

fn step(app: &App) -> u64 {
    app.world().resource::<PhysicsStep>().get()
}

/// One update; it must run exactly one physics step.
fn tick(app: &mut App) {
    let before = step(app);
    app.update();
    assert_eq!(step(app), before + 1, "GATE broken: an update ran no step");
}

fn ticks(app: &mut App, n: u32) {
    for _ in 0..n {
        tick(app);
    }
}

fn body_of(app: &mut App, entity: Entity) -> Option<oxijolt::BodyId> {
    app.world_mut()
        .run_system_once(move |bodies: JoltEntities| bodies.body_of(entity))
        .expect("JoltEntities is available")
}

fn joint_live(app: &mut App, entity: Entity) -> bool {
    app.world_mut()
        .run_system_once(move |joints: JoltEntities| joints.joint_of(entity))
        .expect("JoltEntities is available")
        .is_some()
}

/// Native position, linear speed and mass of the body of `entity`.
fn native(app: &mut App, entity: Entity) -> Option<(RVec3, f32, Option<f32>)> {
    let id = body_of(app, entity)?;
    let body = app.world().resource::<JoltWorld>().body(id).ok()?;
    let v = body.linear_velocity();
    let speed = Vec3::new(v.x, v.y, v.z).length();
    Some((body.position(), speed, body.mass()))
}

/// Ticks until `entity` has a body; returns the ticks it took.
fn until_body(app: &mut App, entity: Entity) -> u32 {
    for n in 0..WAIT_LIMIT {
        if body_of(app, entity).is_some() {
            return n;
        }
        tick(app);
    }
    panic!("GATE broken: {entity} never got a body");
}

fn watch_for(app: &mut App, target: Entity) {
    *app.world_mut().resource_mut::<Watch>() = Watch {
        target: Some(target),
        first_body_step: None,
    };
}

fn watched(app: &App) -> Option<u64> {
    app.world().resource::<Watch>().first_body_step
}

/// The failure messages every scenario must not produce, as one line.
fn failures(app: &App) -> String {
    format!(
        "detach_failed={} body_creation_failed={} body_removal_failed={} joint_orphaned={} \
         joint_creation_failed={} compound_rebuild_failed={} incomplete_steps={}",
        seen::<DetachFailed>(app).len(),
        seen::<BodyCreationFailed>(app).len(),
        seen::<BodyRemovalFailed>(app).len(),
        seen::<JointOrphaned>(app).len(),
        seen::<JointCreationFailed>(app).len(),
        seen::<CompoundRebuildFailed>(app).len(),
        app.world().resource::<JoltDiagnostics>().incomplete_steps(),
    )
}

fn ownership(app: &mut App) -> String {
    match ownership_report(app.world_mut()) {
        Some(r) => format!(
            "ownership_consistent={} ownership_settled={}",
            r.is_consistent(),
            r.is_settled()
        ),
        None => "ownership=none".into(),
    }
}

/// A static compound of `COLUMNS` x `LEVELS` cubes, block spacing `2 HALF + gap`, plus a sentinel.
struct Scene {
    app: App,
    root: Entity,
    /// Block children, index `level * COLUMNS + column`.
    blocks: Vec<Entity>,
    sentinel: Entity,
    gap: f32,
}

impl Scene {
    fn new(gravity: bool, gap: f32) -> Self {
        let mut app = app(gravity);
        let cube = Collider::cuboid(Vec3::splat(HALF)).expect("valid cube");
        let world = app.world_mut();
        let root = world
            .spawn((RigidBody::Static, Transform::from_xyz(0.0, ROOT_Y, 0.0)))
            .id();
        let blocks = (0..LEVELS)
            .flat_map(|level| (0..COLUMNS).map(move |column| (level, column)))
            .map(|(level, column)| {
                world
                    .spawn((
                        cube.clone(),
                        Transform::from_translation(local(column, level, gap)),
                        ChildOf(root),
                    ))
                    .id()
            })
            .collect();
        let sentinel = world
            .spawn((
                Collider::cuboid(Vec3::splat(SENTINEL_HALF)).expect("valid sentinel"),
                Transform::from_xyz(0.0, -SENTINEL_DEPTH, 0.0),
                ChildOf(root),
            ))
            .id();
        let mut scene = Self {
            app,
            root,
            blocks,
            sentinel,
            gap,
        };
        until_body(&mut scene.app, root);
        ticks(&mut scene.app, 2);
        scene
    }

    fn block(&self, column: u32, level: u32) -> Entity {
        self.blocks[(level * COLUMNS + column) as usize]
    }

    fn levels(&self, levels: std::ops::Range<u32>) -> Vec<Entity> {
        levels
            .flat_map(|level| (0..COLUMNS).map(move |column| (column, level)))
            .map(|(column, level)| self.block(column, level))
            .collect()
    }

    /// World centre of block `(column, level)` (the root does not rotate).
    fn world_center(&self, column: u32, level: u32) -> Vec3 {
        Vec3::new(0.0, ROOT_Y, 0.0) + local(column, level, self.gap)
    }

    fn queue_island(&mut self, destination: Entity, children: Vec<Entity>, motion: RigidBody) {
        let world = self.app.world_mut();
        world
            .commands()
            .entity(destination)
            .queue(DetachIsland { children, motion });
        world.flush();
    }

    fn root_children(&self) -> usize {
        self.app
            .world()
            .get::<Children>(self.root)
            .map_or(0, |c| c.len())
    }
}

fn local(column: u32, level: u32, gap: f32) -> Vec3 {
    let pitch = 2.0 * HALF + gap;
    Vec3::new(column as f32 * pitch, level as f32 * pitch, 0.0)
}

/// A world-space weld at `at` with the world axes.
fn weld_at(at: Vec3) -> FixedConstraintSettings {
    FixedConstraintSettings::new(
        RVec3::new(at.x as Real, at.y as Real, at.z as Real),
        JoltVec3::new(1.0, 0.0, 0.0),
        JoltVec3::new(0.0, 1.0, 0.0),
    )
}

fn out(lines: &mut Vec<String>, line: String) {
    println!("PROBE {line}");
    lines.push(line);
}

/// (a) `DetachIsland{Static}` timing; (b) the destination despawned and the zone respawned as
/// dynamic bodies in one update.
fn static_island_then_respawn(lines: &mut Vec<String>, gravity: bool, gap: f32) {
    let tag = format!("p0b gravity={gravity} gap={gap}");
    let mut s = Scene::new(gravity, gap);
    // The zone: levels 2..4, resting on level 1 and carrying levels 4..6.
    let zone = s.levels(2..4);
    let z = s.app.world_mut().spawn_empty().id();
    watch_for(&mut s.app, z);
    let queued_after = step(&s.app);
    s.queue_island(z, zone.clone(), RigidBody::Static);
    let mut updates = 0;
    while watched(&s.app).is_none() {
        assert!(
            updates < WAIT_LIMIT,
            "GATE broken: the static island never committed"
        );
        tick(&mut s.app);
        updates += 1;
    }
    let commit_step = watched(&s.app).expect("watched");
    let reparented = zone
        .iter()
        .all(|&c| s.app.world().get::<ChildOf>(c).map(ChildOf::parent) == Some(z));
    if gravity && gap == 0.0 {
        out(
            lines,
            format!(
                "p0a queued_after_step={queued_after} body_of_z_visible_in_fixed_post_update_at_step={commit_step} \
                 updates_to_commit={updates} children_reparented={reparented} root_children_after={} {}",
                s.root_children(),
                failures(&s.app)
            ),
        );
    }
    // (b) Same update: despawn Z (with its children), spawn one dynamic body per zone block.
    let cube = Collider::cuboid(Vec3::splat(HALF)).expect("valid cube");
    let centers: Vec<Vec3> = (2..4)
        .flat_map(|level| (0..COLUMNS).map(move |column| (column, level)))
        .map(|(column, level)| s.world_center(column, level))
        .collect();
    let world = s.app.world_mut();
    world.entity_mut(z).despawn();
    let bodies: Vec<Entity> = centers
        .iter()
        .map(|&c| {
            world
                .spawn((
                    RigidBody::Dynamic,
                    cube.clone(),
                    Transform::from_translation(c),
                ))
                .id()
        })
        .collect();
    let respawn_step = step(&s.app);
    let mut max_speed = 0.0f32;
    let mut max_drift = 0.0f32;
    let mut first_all_bodies = None;
    for n in 0..10u32 {
        tick(&mut s.app);
        let mut all = true;
        for (i, &b) in bodies.iter().enumerate() {
            match native(&mut s.app, b) {
                Some((p, v, _)) => {
                    max_speed = max_speed.max(v);
                    let d = Vec3::new(p.x, p.y, p.z) - centers[i];
                    max_drift = max_drift.max(d.length());
                }
                None => all = false,
            }
        }
        if all && first_all_bodies.is_none() {
            first_all_bodies = Some(n + 1);
        }
    }
    let z_gone = s.app.world().get_entity(z).is_err();
    let ownership = ownership(&mut s.app);
    out(
        lines,
        format!(
            "{tag} respawn_after_step={respawn_step} ticks_to_all_bodies={first_all_bodies:?} \
             z_despawned={z_gone} max_speed_10_steps={max_speed:.6} max_drift_10_steps={max_drift:.6} \
             root_children={} {} {ownership}",
            s.root_children(),
            failures(&s.app)
        ),
    );
}

/// (c) A weld on the root removed and a `DetachIsland{Dynamic}` queued in the same update; the weld
/// re-added in that update (`same_update`) or after the commit.
fn root_weld_readd(lines: &mut Vec<String>, same_update: bool) {
    let mut s = Scene::new(false, 0.02);
    let top = s.world_center(0, LEVELS - 1) + Vec3::Y * (2.0 * HALF + s.gap);
    let cube = Collider::cuboid(Vec3::splat(HALF)).expect("valid cube");
    let world = s.app.world_mut();
    let hanger = world
        .spawn((RigidBody::Dynamic, cube, Transform::from_translation(top)))
        .id();
    let anchor = top - Vec3::Y * (HALF + s.gap * 0.5);
    let weld = world
        .spawn(FixedJoint::new(s.root, hanger, weld_at(anchor)))
        .id();
    until_body(&mut s.app, hanger);
    ticks(&mut s.app, 2);
    assert!(
        joint_live(&mut s.app, weld),
        "GATE broken: the root weld never went live"
    );
    // One update: the weld goes, the detach is queued, and maybe the weld comes back.
    let d = s.app.world_mut().spawn_empty().id();
    watch_for(&mut s.app, d);
    s.app.world_mut().entity_mut(weld).despawn();
    let island = s.levels(0..2);
    s.queue_island(d, island, RigidBody::Dynamic);
    let mut readded = None;
    if same_update {
        readded = Some(
            s.app
                .world_mut()
                .spawn(FixedJoint::new(s.root, hanger, weld_at(anchor)))
                .id(),
        );
    }
    for _ in 0..WAIT_LIMIT {
        tick(&mut s.app);
        if watched(&s.app).is_some() || !seen::<DetachFailed>(&s.app).is_empty() {
            break;
        }
    }
    let commit = watched(&s.app);
    if !same_update && commit.is_some() {
        readded = Some(
            s.app
                .world_mut()
                .spawn(FixedJoint::new(s.root, hanger, weld_at(anchor)))
                .id(),
        );
    }
    ticks(&mut s.app, 4);
    let live = match readded {
        Some(j) => joint_live(&mut s.app, j),
        None => false,
    };
    let errors: Vec<String> = seen::<DetachFailed>(&s.app)
        .iter()
        .map(|(at, f)| format!("step{at}:{:?}", f.error))
        .collect();
    let ownership = ownership(&mut s.app);
    out(
        lines,
        format!(
            "p0c readd={} commit_step={commit:?} readded_weld_live={live} detach_errors={errors:?} {} {ownership}",
            if same_update {
                "same_update"
            } else {
                "after_commit"
            },
            failures(&s.app)
        ),
    );
}

/// (d) A dynamic island 2 cm above the static rest, held by `GravityScale(0)` until its weld
/// exists, then gravity restored together with the weld spawn; `hold == false` is the control
/// without the hold.
fn held_island(lines: &mut Vec<String>, hold: bool) {
    let mut s = Scene::new(true, 0.02);
    let d = if hold {
        s.app.world_mut().spawn(GravityScale(0.0)).id()
    } else {
        s.app.world_mut().spawn_empty().id()
    };
    watch_for(&mut s.app, d);
    let island = s.levels(4..LEVELS);
    s.queue_island(d, island, RigidBody::Dynamic);
    for _ in 0..WAIT_LIMIT {
        tick(&mut s.app);
        if watched(&s.app).is_some() {
            break;
        }
    }
    let commit = watched(&s.app).expect("GATE broken: the island never committed");
    let y_at_commit = native(&mut s.app, d).expect("island body").0.y;
    // Hold for a few steps without a weld.
    ticks(&mut s.app, 4);
    let y_held = native(&mut s.app, d).expect("island body").0.y;
    // One update: gravity back and the weld spawned.
    let anchor = s.world_center(0, 3) + Vec3::Y * (HALF + 0.5 * s.gap);
    let world = s.app.world_mut();
    world.entity_mut(d).insert(GravityScale(1.0));
    let weld = world
        .spawn(FixedJoint::new(s.root, d, weld_at(anchor)))
        .id();
    tick(&mut s.app);
    let weld_live_after_one = joint_live(&mut s.app, weld);
    let y_after_one = native(&mut s.app, d).expect("island body").0.y;
    ticks(&mut s.app, 63);
    let y_after_64 = native(&mut s.app, d).expect("island body").0.y;
    let ownership = ownership(&mut s.app);
    out(
        lines,
        format!(
            "p0d hold={hold} commit_step={commit} y_at_commit={y_at_commit:.6} drop_held_4_steps={:.6} \
             weld_live_after_one_update={weld_live_after_one} drop_first_step_after_restore={:.6} \
             drop_64_steps_after_restore={:.6} {} {ownership}",
            y_at_commit - y_held,
            y_held - y_after_one,
            y_held - y_after_64,
            failures(&s.app)
        ),
    );
}

/// (e) An island destination's `Mass` at `MAX_MASS` and 1 % above it.
fn mass_bound(lines: &mut Vec<String>, mass: f32) {
    let mut s = Scene::new(false, 0.02);
    let d = s.app.world_mut().spawn(Mass(mass)).id();
    watch_for(&mut s.app, d);
    let island = s.levels(4..LEVELS);
    s.queue_island(d, island, RigidBody::Dynamic);
    for _ in 0..WAIT_LIMIT {
        tick(&mut s.app);
        if watched(&s.app).is_some() || !seen::<DetachFailed>(&s.app).is_empty() {
            break;
        }
    }
    let native_mass = native(&mut s.app, d).and_then(|n| n.2);
    let errors: Vec<String> = seen::<DetachFailed>(&s.app)
        .iter()
        .map(|(at, f)| format!("step{at}:target_is_dest={}:{:?}", f.target == d, f.error))
        .collect();
    out(
        lines,
        format!(
            "p0e mass={mass} max_mass={MAX_MASS} committed={} native_mass={native_mass:?} \
             detach_errors={errors:?} {}",
            watched(&s.app).is_some(),
            failures(&s.app)
        ),
    );
}

/// (f) Every real block detached in two islands queued in one update; with the sentinel or without.
fn detach_all(lines: &mut Vec<String>, keep_sentinel: bool) {
    let mut s = Scene::new(false, 0.02);
    if !keep_sentinel {
        let sentinel = s.sentinel;
        s.app.world_mut().entity_mut(sentinel).despawn();
        ticks(&mut s.app, 4);
    }
    let lower = s.levels(0..3);
    let upper = s.levels(3..LEVELS);
    let a = s.app.world_mut().spawn_empty().id();
    let b = s.app.world_mut().spawn_empty().id();
    let queued_after = step(&s.app);
    s.queue_island(a, lower, RigidBody::Dynamic);
    s.queue_island(b, upper, RigidBody::Dynamic);
    let mut commit = [None, None];
    for _ in 0..WAIT_LIMIT {
        tick(&mut s.app);
        let now = step(&s.app);
        for (slot, e) in commit.iter_mut().zip([a, b]) {
            if slot.is_none() && body_of(&mut s.app, e).is_some() {
                *slot = Some(now);
            }
        }
        let failed = seen::<DetachFailed>(&s.app).len();
        if commit.iter().flatten().count() + failed >= 2 {
            break;
        }
    }
    ticks(&mut s.app, 2);
    let errors: Vec<String> = seen::<DetachFailed>(&s.app)
        .iter()
        .map(|(at, f)| {
            let which = if f.target == a {
                "a"
            } else if f.target == b {
                "b"
            } else {
                "?"
            };
            format!("step{at}:{which}:{:?}", f.error)
        })
        .collect();
    let empty_parent = seen::<DetachFailed>(&s.app)
        .iter()
        .any(|(_, f)| matches!(f.error, DetachError::EmptyParent));
    let sentinel_child = s
        .app
        .world()
        .get::<ChildOf>(s.sentinel)
        .map(ChildOf::parent)
        == Some(s.root);
    let root_body = body_of(&mut s.app, s.root).is_some();
    let ownership = ownership(&mut s.app);
    out(
        lines,
        format!(
            "p0f sentinel={keep_sentinel} queued_after_step={queued_after} commit_steps={commit:?} \
             root_children={} sentinel_still_child={sentinel_child} root_has_body={root_body} \
             empty_parent={empty_parent} detach_errors={errors:?} {} {ownership}",
            s.root_children(),
            failures(&s.app)
        ),
    );
}

/// P0: the plugin semantics model C rests on (static island then respawn, root weld re-add,
/// gravity-held island, the mass bound, the sentinel against `EmptyParent`).
#[test]
#[ignore = "probe: run on demand, see the module docs"]
fn probe_plugin_semantics() {
    let mut lines = Vec::new();
    static_island_then_respawn(&mut lines, true, 0.0);
    static_island_then_respawn(&mut lines, false, 0.02);
    root_weld_readd(&mut lines, true);
    root_weld_readd(&mut lines, false);
    held_island(&mut lines, true);
    held_island(&mut lines, false);
    mass_bound(&mut lines, MAX_MASS);
    mass_bound(&mut lines, MAX_MASS * 1.01);
    detach_all(&mut lines, true);
    detach_all(&mut lines, false);
    assert_eq!(lines.len(), 11, "GATE broken: a scenario printed nothing");
}
