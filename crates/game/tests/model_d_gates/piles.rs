//! Pile sleep gates (`stress::piles`). Constructed piles are fragment pieces (`FragmentBody`) of a
//! placeholder root: a `StableId` and nothing else, so no building's lifetime walks them. The
//! held-awake pile is the plugin's (`tests/sleep_support`, 898b642): three unit cubes in a row on
//! the ground, a cube on the middle one and a ball on top spinning about +Y without damping, which
//! never falls asleep on its own.

use super::Scene;
use crate::common::model_c::failures;
use crate::common::model_d::*;
use crate::common::steps;
use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use game::destruction::config::PileSleepMode;
use game::destruction::islands::IslandRoot;
use game::destruction::stress::{
    FragmentBody, PieceShape, PileKey, PileSleep, PileSleepRecord, PileSleepStats, SleptPiles,
};
use game::destruction::{CompoundBlock, KeepDebrisLive, LogEntry, STANDALONE_STABLE_ID_BASE};
use oxijolt_bevy::oxijolt::ActivationEvent;
use oxijolt_bevy::{
    AngularVelocity, Collider, CollisionEnd, CollisionEventsEnabled, CollisionLayer, CollisionSide,
    CollisionStart, Damping, JoltEntities, JoltWorld, LinearVelocity, Mass, PhysicsSystems,
    RigidBody, StableId, StepEvents,
};
use std::collections::{BTreeMap, BTreeSet};

/// The steps of `pile_sleep.still_seconds` at 64 Hz (shipped 0.5 s).
pub const STILL_STEPS: u64 = 32;
/// Ticks a constructed scene waits at most for a request (harness bound).
const REQUEST_CAP: u64 = 600;
/// Where the constructed piles stand: clear of the stand-in at the origin and of the towers.
pub const PILE_SITE: Vec3 = Vec3::new(-60.0, 0.0, 60.0);

/// One batch's activation records: the step it was read at, and per record the body's entity (if
/// it still has one) and whether it woke.
pub type Batch = (u64, Vec<(Option<Entity>, bool)>);

/// Each tick's activation records (entity when the body still has one, awake), batch by batch,
/// and the contact messages, recorded after the plugin's events.
#[derive(Resource, Default, Debug)]
pub struct Seen {
    pub batches: Vec<Batch>,
    pub starts: Vec<(u64, Entity, Entity)>,
    pub ends: Vec<(u64, Entity, Entity)>,
}

fn record_seen(
    mut batches: MessageReader<StepEvents>,
    mut starts: MessageReader<CollisionStart>,
    mut ends: MessageReader<CollisionEnd>,
    bodies: JoltEntities,
    step: Res<oxijolt_bevy::PhysicsStep>,
    mut seen: ResMut<Seen>,
) {
    let at = step.get();
    for b in batches.read() {
        let list = b
            .events()
            .activations
            .iter()
            .map(|a| match a {
                ActivationEvent::Activated(id) => (bodies.entity_of(*id), true),
                ActivationEvent::Deactivated(id) => (bodies.entity_of(*id), false),
            })
            .collect();
        seen.batches.push((at, list));
    }
    for s in starts.read() {
        seen.starts.push((at, s.entity1, s.entity2));
    }
    let entity = |s: CollisionSide| match s {
        CollisionSide::Live(e) | CollisionSide::Removed(e) => e,
    };
    for e in ends.read() {
        seen.ends.push((at, entity(e.side1), entity(e.side2)));
    }
}

/// A model D App (no tower) with `mode`, the pile record and `Seen`, and the placeholder root.
pub struct Rig {
    pub app: App,
    pub root: Entity,
    next_block: u32,
}

impl Rig {
    pub fn new(mode: PileSleepMode) -> Self {
        Self::with_setup(with_pile_sleep(mode, d_setup), 1)
    }

    pub fn with_setup(setup: game::config::GameSetup, k: u32) -> Self {
        let mut app = open_d(setup, k);
        add_pile_record(&mut app);
        let root = app
            .world_mut()
            .spawn(StableId(STANDALONE_STABLE_ID_BASE + 900))
            .id();
        Self {
            app,
            root,
            next_block: 0,
        }
    }

    /// A dynamic fragment piece of the placeholder at `at` (world) with `collider` and bounds
    /// `half`, and `extra`.
    pub fn piece(
        &mut self,
        at: Vec3,
        collider: Collider,
        half: Vec3,
        extra: impl Bundle,
    ) -> Entity {
        let block = self.next_block;
        self.next_block += 1;
        self.app
            .world_mut()
            .spawn((
                FragmentBody {
                    building: self.root,
                    block,
                    piece: 0,
                    mass: 1000.0,
                    half_extents: half,
                    shape: PieceShape::Cuboid(half.to_array().map(f32::to_bits)),
                },
                RigidBody::Dynamic,
                collider,
                Mass(1000.0),
                CollisionEventsEnabled,
                CollisionLayer(game::layers::DEBRIS),
                Transform::from_translation(PILE_SITE + at),
                extra,
            ))
            .id()
    }

    pub fn cube(&mut self, at: Vec3) -> Entity {
        let collider = Collider::cuboid(Vec3::splat(0.5)).expect("a unit cube");
        self.piece(at, collider, Vec3::splat(0.5), ())
    }

    /// A ball of radius 0.5 at `at` spinning at 5 rad/s about +Y without damping.
    pub fn spinner(&mut self, at: Vec3) -> Entity {
        let collider = Collider::sphere(0.5).expect("a ball");
        self.piece(
            at,
            collider,
            Vec3::splat(0.5),
            (AngularVelocity(Vec3::new(0.0, 5.0, 0.0)), Damping::ZERO),
        )
    }

    /// The held-awake pile with its row centred on `x` (module docs); members row first, the
    /// spinner last.
    pub fn pile(&mut self, x: f32) -> Vec<Entity> {
        let mut m: Vec<Entity> = [-1.0, 0.0, 1.0]
            .map(|dx| self.cube(Vec3::new(x + dx, 0.5, 0.0)))
            .to_vec();
        m.push(self.cube(Vec3::new(x, 1.5, 0.0)));
        m.push(self.spinner(Vec3::new(x, 2.5, 0.0)));
        m
    }

    pub fn update(&mut self) {
        self.app.update();
    }

    pub fn record(&self) -> &PileSleepRecord {
        self.app.world().resource::<PileSleepRecord>()
    }

    pub fn stats(&self) -> PileSleepStats {
        pile_stats(&self.app)
    }

    pub fn key(&self, e: Entity) -> PileKey {
        let b = self.app.world().get::<FragmentBody>(e).expect("a piece");
        (STANDALONE_STABLE_ID_BASE + 900, b.block, b.piece)
    }

    /// Whether `e`'s native body is awake.
    pub fn awake(&mut self, e: Entity) -> bool {
        awake(&mut self.app, e)
    }
}

/// Inserts the pile record and the `Seen` recorder into a model D App.
pub fn add_pile_record(app: &mut App) {
    app.init_resource::<PileSleepRecord>()
        .init_resource::<Seen>()
        .add_systems(FixedPostUpdate, record_seen.after(PhysicsSystems::Events));
}

/// Whether each of `members` has an awake native body.
pub fn awake_of(app: &mut App, members: &[Entity]) -> Vec<bool> {
    let members = members.to_vec();
    app.world_mut()
        .run_system_once(move |bodies: JoltEntities, jolt: Res<JoltWorld>| {
            members
                .iter()
                .map(|&e| {
                    bodies
                        .body_of(e)
                        .and_then(|id| jolt.body(id).ok())
                        .is_some_and(|b| b.is_active())
                })
                .collect::<Vec<bool>>()
        })
        .expect("the query runs")
}

/// Whether `e` has an awake native body.
pub fn awake(app: &mut App, e: Entity) -> bool {
    awake_of(app, &[e])[0]
}

/// The pile laws every gate checks: no refused request, every End paired, no plugin failure.
pub fn pile_gate_laws(name: &str, app: &App) -> Vec<String> {
    let mut laws = pile_laws(name, &pile_stats(app));
    laws.extend(failures(app).into_iter().map(|f| format!("{name}: {f}")));
    laws
}

/// The test's own rest clock (independent of `pile_sleep`): per awake member an anchor and the
/// step it was set; leaving 0.02 m of the anchor or an `Activated` record restarts it, a sleeping
/// member has none.
#[derive(Default, Debug)]
pub struct Clock {
    anchors: BTreeMap<Entity, (Vec3, u64)>,
    batches_seen: usize,
}

impl Clock {
    /// Reads the tick that just ran; returns whether every awake member rests (and one is awake).
    pub fn tick(&mut self, app: &mut App, members: &[Entity]) -> bool {
        let step = steps(app);
        let on = awake_of(app, members);
        let seen = app.world().resource::<Seen>();
        for (_, batch) in &seen.batches[self.batches_seen..] {
            for (e, on) in batch {
                if let Some(e) = e
                    && *on
                {
                    self.anchors.remove(e);
                }
            }
        }
        self.batches_seen = seen.batches.len();
        let mut any = false;
        let mut all = true;
        for (&e, &on) in members.iter().zip(&on) {
            let Some(t) = app.world().get::<Transform>(e) else {
                self.anchors.remove(&e);
                continue;
            };
            if !on {
                self.anchors.remove(&e);
                continue;
            }
            any = true;
            let at = t.translation;
            let a = self.anchors.entry(e).or_insert((at, step));
            if a.0.distance(at) > 0.02 {
                *a = (at, step);
            }
            all &= a.1 + STILL_STEPS <= step;
        }
        any && all
    }
}

/// The requests whose keys include `key`.
pub fn requests_naming(record: &PileSleepRecord, key: PileKey) -> Vec<u64> {
    record
        .requests
        .iter()
        .filter(|(_, keys)| keys.contains(&key))
        .map(|(s, _)| *s)
        .collect()
}

/// What a held pile run saw.
#[derive(Debug)]
pub struct Slept {
    pub rig: Rig,
    pub members: Vec<Entity>,
    /// The test clock's first "all at rest" step and the request's step.
    pub clock_step: Option<u64>,
    pub request_step: Option<u64>,
}

/// The held pile under `Hold`, run until its first request is answered (one more tick).
pub fn slept_pile() -> Slept {
    let mut rig = Rig::new(PileSleepMode::Hold);
    let members = rig.pile(0.0);
    let mut clock = Clock::default();
    let (mut clock_step, mut request_step) = (None, None);
    let start = steps(&rig.app);
    while steps(&rig.app) < start + REQUEST_CAP {
        rig.update();
        if clock.tick(&mut rig.app, &members) && clock_step.is_none() {
            clock_step = Some(steps(&rig.app));
        }
        if let Some((s, _)) = rig.record().requests.first() {
            request_step = Some(*s);
            break;
        }
    }
    rig.update();
    Slept {
        rig,
        members,
        clock_step,
        request_step,
    }
}

impl std::fmt::Debug for Rig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Rig(step {})", steps(&self.app))
    }
}

/// Runs `ticks` updates and returns every member found awake after one of them.
pub fn awake_during(rig: &mut Rig, members: &[Entity], ticks: u64) -> BTreeSet<Entity> {
    let mut out = BTreeSet::new();
    for _ in 0..ticks {
        rig.update();
        let on = awake_of(&mut rig.app, members);
        out.extend(members.iter().zip(on).filter(|(_, a)| *a).map(|(e, _)| *e));
    }
    out
}

/// A unit cube that is no debris (no `FragmentBody`): a dynamic body touching a pile is foreign.
pub fn foreign_cube(rig: &mut Rig, at: Vec3) -> Entity {
    rig.app
        .world_mut()
        .spawn((
            RigidBody::Dynamic,
            Collider::cuboid(Vec3::splat(0.5)).expect("a unit cube"),
            Mass(1000.0),
            CollisionLayer(game::layers::DEBRIS),
            Transform::from_translation(PILE_SITE + at),
        ))
        .id()
}

/// A static unit cube at `at`.
pub fn static_cube(rig: &mut Rig, at: Vec3) -> Entity {
    rig.app
        .world_mut()
        .spawn((
            RigidBody::Static,
            Collider::cuboid(Vec3::splat(0.5)).expect("a unit cube"),
            Transform::from_translation(PILE_SITE + at),
        ))
        .id()
}

/// A bare live zone (no body) at `at`.
pub fn zone(rig: &mut Rig, at: Vec3) -> Entity {
    rig.app
        .world_mut()
        .spawn((
            Transform::from_translation(PILE_SITE + at),
            KeepDebrisLive {
                radius: 2.5,
                floor: 2.0,
            },
        ))
        .id()
}

/// The driven member's velocity at `step`: ±0.2 m/s along x, period 64 ticks (1 s).
fn drive(step: u64) -> Vec3 {
    let sign = if (step / 32).is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    Vec3::new(0.2 * sign, 0.0, 0.0)
}

/// The member a test drives (open loop, every tick before the step).
#[derive(Resource)]
pub struct Driven(pub Entity);

fn drive_member(
    driven: Res<Driven>,
    step: Res<oxijolt_bevy::PhysicsStep>,
    mut v: Query<&mut LinearVelocity>,
) {
    if let Ok(mut v) = v.get_mut(driven.0) {
        v.0 = drive(step.get());
    }
}

/// Installs `drive_member` on `e`.
pub fn drive_open_loop(rig: &mut Rig, e: Entity) {
    rig.app.insert_resource(Driven(e)).add_systems(
        FixedPostUpdate,
        drive_member.before(PhysicsSystems::Prepare),
    );
}

/// Ticks the real debris scene runs after its hit (harness bound: piles sleep from ~250 ticks,
/// rest merges start at ~1250, `pile_sleep_debris_probe`).
pub const DEBRIS_TICKS: u64 = 1920;

/// The real debris scene of the hold and determinism gates: t30x2x2 at `SITE` demolished at level
/// 10 (hit centre moved by `nudge` m along x), `k` ticks per update, the pile record on; with
/// `scramble` the entity free list is permuted before the hit (`cues::burst_run`). Returns the
/// scene and the step after which the hit lands.
pub fn debris_scene(
    setup: game::config::GameSetup,
    k: u32,
    scramble: bool,
    nudge: f32,
) -> (Scene, u64) {
    let structure = crate::common::model_c::tower(&setup, 30, (2, 2), super::SITE);
    let mut app = open_d(setup, k);
    let root = crate::common::model_c::spawn_tower(&mut app, std::sync::Arc::clone(&structure), 0);
    wait_precompute(&mut app, root);
    add_pile_record(&mut app);
    if scramble {
        let world = app.world_mut();
        let spare: Vec<Entity> = (0..16384).map(|_| world.spawn_empty().id()).collect();
        // 4097 is odd: the stride visits every index of the power-of-two count once.
        for i in 0..16384 {
            world.despawn(spare[i * 4097 % 16384]);
        }
    }
    let mut scene = Scene {
        app,
        root,
        structure,
    };
    // The hit is read in the next update's `Update`, after its `k` ticks (`enqueue_hits`): the step
    // after which it lands is the same for every `k`.
    let hit = steps(&scene.app) + u64::from(k);
    let at = level_point(&scene.structure, 10) + Vec3::new(nudge, 0.0, 0.0);
    let r = footprint_radius(&scene.structure) + 0.5;
    let out = scene.structure.frame().rotation * Vec3::X;
    demolish(&mut scene.app, at, out, r);
    (scene, hit)
}

/// The pile record of a run with steps counted from `hit`, cut at `hit + ticks`.
pub fn relative_record(app: &App, hit: u64, ticks: u64) -> PileSleepRecord {
    let r = app.world().resource::<PileSleepRecord>();
    let keep = |s: u64| s <= hit + ticks;
    PileSleepRecord {
        requests: r
            .requests
            .iter()
            .filter(|x| keep(x.0))
            .map(|(s, k)| (s - hit, k.clone()))
            .collect(),
        outcomes: r
            .outcomes
            .iter()
            .filter(|x| keep(x.0))
            .map(|&(s, n, ok, d)| (s - hit, n, ok, d))
            .collect(),
        ends: r
            .ends
            .iter()
            .filter(|x| keep(x.0))
            .map(|(s, id, k, c)| (s - hit, *id, k.clone(), *c))
            .collect(),
        merges: r
            .merges
            .iter()
            .filter(|x| keep(x.0))
            .map(|(s, id, k)| (s - hit, *id, k.clone()))
            .collect(),
    }
}

/// Ticks the determinism arms run after the hit: before the scene's first rest merge (at ~1153
/// with `Hold`). A rest merge lists its pieces, and spawns their rubble children, in `Entity`
/// order (`fragments::merge_pieces`), so from it on a scrambled free list changes the rubble
/// compound and the run (with `Off` too); that is outside pile sleep.
pub const DETERMINISM_TICKS: u64 = 1088;

/// The debris scene's pile record (`relative_record`) over `ticks` with `mode` and `workers` Jolt
/// workers.
pub fn pile_run(
    mode: PileSleepMode,
    workers: u32,
    k: u32,
    scramble: bool,
    nudge: f32,
    ticks: u64,
) -> PileSleepRecord {
    let mut setup = with_pile_sleep(mode, d_setup);
    setup.physics.jobs = game::physics::Jobs::JoltPool { workers };
    let (mut scene, hit) = debris_scene(setup, k, scramble, nudge);
    while steps(&scene.app) < hit + ticks {
        scene.app.update();
    }
    relative_record(&scene.app, hit, ticks)
}

/// A relative record cut at `ticks`.
pub fn cut_record(r: &PileSleepRecord, ticks: u64) -> PileSleepRecord {
    PileSleepRecord {
        requests: r
            .requests
            .iter()
            .filter(|x| x.0 <= ticks)
            .cloned()
            .collect(),
        outcomes: r
            .outcomes
            .iter()
            .filter(|x| x.0 <= ticks)
            .copied()
            .collect(),
        ends: r.ends.iter().filter(|x| x.0 <= ticks).cloned().collect(),
        merges: r.merges.iter().filter(|x| x.0 <= ticks).cloned().collect(),
    }
}

/// What the hold watch saw over the debris scene.
#[derive(Debug, Default)]
pub struct MergeWatch {
    /// Rest merges that took a strict subset of a contact component of pieces (the witness).
    pub subset_merges: usize,
    /// Rubble entries naming a member of a slept pile or a request in flight (must be none).
    pub held_merged: Vec<String>,
    /// Members of a slept pile woken in the 4 ticks after a rest merge of the scene (reported: a
    /// rubble republish wakes the bodies around it, oxijolt#14).
    pub woken_after_merge: usize,
    pub most_slept_piles: usize,
    pub slept_held: u64,
    /// Debris the budget evicted or removed (none expected in this scene).
    pub evicted: u64,
    pub stats: PileSleepStats,
}

fn piece_key(app: &App, e: Entity) -> Option<PileKey> {
    let b = app.world().get::<FragmentBody>(e)?;
    let id = app.world().get::<StableId>(b.building)?.0;
    Some((id, b.block, b.piece))
}

/// The contact components of the live pieces (by key) over `pairs`.
fn piece_components(
    app: &mut App,
    pairs: &BTreeMap<(Entity, Entity), u32>,
) -> Vec<BTreeSet<PileKey>> {
    let nodes: Vec<Entity> = app
        .world_mut()
        .query_filtered::<Entity, (With<FragmentBody>, With<RigidBody>)>()
        .iter(app.world())
        .collect();
    let mut parent: BTreeMap<Entity, Entity> = nodes.iter().map(|&e| (e, e)).collect();
    fn find(p: &BTreeMap<Entity, Entity>, mut e: Entity) -> Entity {
        while p[&e] != e {
            e = p[&e];
        }
        e
    }
    for &(a, b) in pairs.keys() {
        if parent.contains_key(&a) && parent.contains_key(&b) {
            let (ra, rb) = (find(&parent, a), find(&parent, b));
            parent.insert(ra.max(rb), ra.min(rb));
        }
    }
    let mut groups: BTreeMap<Entity, BTreeSet<PileKey>> = BTreeMap::new();
    for &e in &nodes {
        let r = find(&parent, e);
        if let Some(k) = piece_key(app, e) {
            groups.entry(r).or_default().insert(k);
        }
    }
    groups.into_values().collect()
}

/// The debris scene under `mode`, watched tick by tick: the rest merges against the contact
/// components and the held members of the tick before.
pub fn merge_watch(mode: PileSleepMode) -> MergeWatch {
    let (mut scene, hit) = debris_scene(with_pile_sleep(mode, d_setup), 1, false, 0.0);
    let app = &mut scene.app;
    let mut w = MergeWatch::default();
    let mut pairs: BTreeMap<(Entity, Entity), u32> = BTreeMap::new();
    let (mut starts_seen, mut ends_seen, mut batches_seen) = (0, 0, 0);
    let mut comps = piece_components(app, &pairs);
    let mut held = held_keys(app);
    // Members of slept piles at a merge tick, watched for wakes until the step given.
    let mut watched: BTreeMap<Entity, u64> = BTreeMap::new();
    while steps(app) < hit + DEBRIS_TICKS {
        app.update();
        let step = steps(app);
        let log = entries(app);
        let merged: BTreeSet<PileKey> = rest_merged_at(&log, step).into_iter().collect();
        let island_merged: Vec<(u64, u32)> = log
            .iter()
            .filter_map(|e| match e {
                LogEntry::Rubble {
                    step: s,
                    building,
                    blocks,
                } if *s == step => blocks.iter().min().map(|&b| (*building, b)),
                _ => None,
            })
            .collect();
        for k in merged.iter().filter(|k| held.contains(k)) {
            w.held_merged.push(format!("step {step}: piece {k:?}"));
        }
        for &(id, first) in &island_merged {
            if held.contains(&(id, first, u32::MAX)) {
                w.held_merged
                    .push(format!("step {step}: island ({id}, {first})"));
            }
        }
        if !merged.is_empty() {
            let partial = |c: &&BTreeSet<PileKey>| {
                c.iter().any(|k| merged.contains(k)) && !c.iter().all(|k| merged.contains(k))
            };
            w.subset_merges += comps.iter().filter(partial).count();
            let slept = app.world().resource::<SleptPiles>();
            for pile in slept.piles.values() {
                for &e in &pile.members {
                    watched.insert(e, step + 4);
                }
            }
        }
        let seen = app.world().resource::<Seen>();
        let world = app.world();
        let piece = |e: Entity| world.get::<FragmentBody>(e).is_some();
        for &(_, a, b) in &seen.starts[starts_seen..] {
            if piece(a) && piece(b) {
                *pairs.entry((a.min(b), a.max(b))).or_default() += 1;
            }
        }
        for &(_, a, b) in &seen.ends[ends_seen..] {
            let key = (a.min(b), a.max(b));
            if let Some(n) = pairs.get_mut(&key) {
                *n -= 1;
                if *n == 0 {
                    pairs.remove(&key);
                }
            }
        }
        for (_, batch) in &seen.batches[batches_seen..] {
            for (e, on) in batch {
                if let Some(e) = e
                    && *on
                    && watched.get(e).is_some_and(|&until| step <= until)
                {
                    w.woken_after_merge += 1;
                }
            }
        }
        (starts_seen, ends_seen, batches_seen) =
            (seen.starts.len(), seen.ends.len(), seen.batches.len());
        watched.retain(|_, until| *until >= step);
        comps = piece_components(app, &pairs);
        held = held_keys(app);
        let slept_now = app.world().resource::<SleptPiles>().piles.len();
        w.most_slept_piles = w.most_slept_piles.max(slept_now);
    }
    let st = stats(app);
    w.slept_held = st.slept_held;
    w.evicted = st.pieces_evicted + st.islands_evicted + st.pieces_removed + st.islands_removed;
    w.stats = pile_stats(app);
    w
}

/// The keys of the slept and pending members now.
pub fn held_keys(app: &App) -> BTreeSet<(u64, u32, u32)> {
    let slept = app.world().resource::<SleptPiles>();
    let mut out = BTreeSet::new();
    for pile in slept.piles.values() {
        out.extend(pile.keys.iter().copied());
    }
    let w = app.world();
    for p in &slept.pending {
        for &e in &p.members {
            if let Some(k) = piece_key(app, e) {
                out.insert(k);
            } else if let (Some(island), Some(children)) =
                (w.get::<IslandRoot>(e), w.get::<Children>(e))
            {
                let id = w.get::<StableId>(island.building).map_or(u64::MAX, |s| s.0);
                let first = children
                    .iter()
                    .filter_map(|c| w.get::<CompoundBlock>(c).map(|b| b.index))
                    .min()
                    .unwrap_or(u32::MAX);
                out.insert((id, first, u32::MAX));
            }
        }
    }
    out
}

/// The open non-static contact pairs of the pile system now (its own record).
pub fn open_pairs(app: &App) -> usize {
    app.world()
        .resource::<PileSleep>()
        .pairs
        .values()
        .filter(|p| !p.fixed)
        .count()
}

/// Rubble entries of the log at `step`: (building, block, piece) of every piece merged by rest.
pub fn rest_merged_at(log: &[LogEntry], step: u64) -> Vec<(u64, u32, u32)> {
    log.iter()
        .filter_map(|e| match e {
            LogEntry::PiecesRubble {
                step: s,
                building,
                pieces,
            } if *s == step => Some(pieces.iter().map(move |&(bl, p)| (*building, bl, p))),
            _ => None,
        })
        .flatten()
        .collect()
}
