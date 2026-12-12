//! Whole-pile merge gates (`stress::pile_merge`, `pile_sleep.mode: Whole`): scenes and the watch
//! that checks every merge of a run.

use super::piles::{PILE_SITE, Seen, add_pile_record};
use crate::common::model_c::{spawn_tower, tower};
use crate::common::model_d::*;
use crate::common::steps;
use bevy::prelude::*;
use game::destruction::LogEntry;
use game::destruction::config::PileSleepMode;
use game::destruction::islands::IslandRoot;
use game::destruction::stress::{
    BuildingStress, FragmentBody, FragmentPiece, PieceShape, PileKey, PileSleepRecord,
    PileSleepStats, RubbleFragment, SleptPiles,
};
use oxijolt_bevy::{
    AngularVelocity, Collider, CollisionEventsEnabled, CollisionLayer, Damping, Mass, RigidBody,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// What a watched run saw of the whole-pile merges.
#[derive(Debug, Default)]
pub struct WholeWatch {
    /// Merged piles, their bodies, the piles with members of two or more buildings, and the
    /// merged island bodies.
    pub merges: usize,
    pub merged_bodies: usize,
    pub multi_building: usize,
    pub islands_merged: usize,
    /// Members of other slept piles `Activated` 1, 2, 3 and 4 ticks after a merge tick.
    pub woken_after: [usize; 4],
    /// Every law a merge broke: a member left live, a member not logged at the merge step, a
    /// building's island records naming a body that is no live island.
    pub laws: Vec<String>,
    pub stats: PileSleepStats,
}

/// The rubble entries of `log` at `step` as keys: pieces `(building, block, piece)`, the blocks of
/// an island merge `(building, block, u32::MAX)`.
fn rubble_keys_at(log: &[LogEntry], step: u64) -> BTreeSet<PileKey> {
    let mut out = BTreeSet::new();
    for e in log {
        match e {
            LogEntry::PiecesRubble {
                step: s,
                building,
                pieces,
            } if *s == step => out.extend(pieces.iter().map(|&(b, p)| (*building, b, p))),
            LogEntry::Rubble {
                step: s,
                building,
                blocks,
            } if *s == step => out.extend(blocks.iter().map(|&b| (*building, b, u32::MAX))),
            _ => {}
        }
    }
    out
}

/// Island records (`islands_mass`, `split_retry`) naming a body that is no live island now.
fn stale_island_records(app: &mut App) -> Vec<String> {
    let world = app.world_mut();
    let live: BTreeSet<Entity> = world
        .query_filtered::<Entity, With<IslandRoot>>()
        .iter(world)
        .collect();
    let mut out = Vec::new();
    for s in world.query::<&BuildingStress>().iter(world) {
        for e in s.islands_mass.keys().chain(s.split_retry.iter()) {
            if !live.contains(e) {
                out.push(format!("island record names {e}, no live island"));
            }
        }
    }
    out
}

/// Runs `app` (one tick per update, the pile record on) until step `until` and checks every merge
/// (`WholeWatch`).
pub fn whole_watch(app: &mut App, until: u64) -> WholeWatch {
    let mut w = WholeWatch::default();
    let mut merges_seen = app.world().resource::<PileSleepRecord>().merges.len();
    let mut batches_seen = app.world().resource::<Seen>().batches.len();
    // Members of the other slept piles at a merge step, watched for 4 ticks: entity -> merge step.
    let mut watched: BTreeMap<Entity, u64> = BTreeMap::new();
    while steps(app) < until {
        let before: BTreeMap<u64, Vec<(Entity, PileKey)>> = app
            .world()
            .resource::<SleptPiles>()
            .piles
            .iter()
            .map(|(&id, p)| {
                (
                    id,
                    p.members
                        .iter()
                        .copied()
                        .zip(p.keys.iter().copied())
                        .collect(),
                )
            })
            .collect();
        app.update();
        let step = steps(app);
        let rec = app.world().resource::<PileSleepRecord>();
        let new: Vec<(u64, u64, Vec<PileKey>)> = rec.merges[merges_seen..].to_vec();
        merges_seen = rec.merges.len();
        let log = entries(app);
        let mut merged_ids = BTreeSet::new();
        for (s, id, keys) in &new {
            merged_ids.insert(*id);
            w.merges += 1;
            w.merged_bodies += keys.len();
            let buildings: BTreeSet<u64> = keys.iter().map(|k| k.0).collect();
            w.multi_building += usize::from(buildings.len() > 1);
            let logged = rubble_keys_at(&log, *s);
            for k in keys {
                w.islands_merged += usize::from(k.2 == u32::MAX);
                if !logged.contains(k) {
                    w.laws.push(format!(
                        "step {s}: pile {id} member {k:?} not in the rubble log"
                    ));
                }
            }
            let merged = before
                .get(id)
                .into_iter()
                .flatten()
                .filter(|(_, k)| keys.contains(k));
            for &(e, _) in merged {
                if app.world().get_entity(e).is_ok() {
                    w.laws
                        .push(format!("step {s}: pile {id} member {e} still live"));
                }
            }
        }
        if !new.is_empty() {
            for (id, members) in &before {
                if !merged_ids.contains(id) {
                    watched.extend(members.iter().map(|&(e, _)| (e, step)));
                }
            }
        }
        let seen = app.world().resource::<Seen>();
        for (at, batch) in &seen.batches[batches_seen..] {
            for (e, on) in batch {
                if let Some(e) = e
                    && *on
                    && let Some(after) = watched.get(e).and_then(|from| at.checked_sub(*from))
                    && (1..=4).contains(&after)
                {
                    w.woken_after[(after - 1) as usize] += 1;
                }
            }
        }
        batches_seen = seen.batches.len();
        watched.retain(|_, from| *from + 4 > step);
        w.laws.extend(
            stale_island_records(app)
                .into_iter()
                .map(|l| format!("step {step}: {l}")),
        );
    }
    w.stats = pile_stats(app);
    w
}

/// Two `floors`-floor 1x1-bay towers side by side along x, centre to centre `spacing` m, both
/// demolished from level `level` by one hit at their midpoint (radius `radius` m, pieces launched
/// along +z turned by `turn` rad about +y), in an App of `setup` with `k` ticks per update, the
/// pile record on; with `scramble` the entity free list is permuted before the towers spawn.
/// Returns the App, the roots and the step after which the hit lands.
pub fn pair_scene(
    setup: game::config::GameSetup,
    (floors, spacing, level, radius): (u32, f32, u32, f32),
    k: u32,
    (scramble, turn): (bool, f32),
) -> (App, [Entity; 2], u64) {
    let half = Vec2::new(spacing / 2.0, 0.0);
    let a = tower(&setup, floors, (1, 1), super::SITE - half);
    let b = tower(&setup, floors, (1, 1), super::SITE + half);
    let mut app = open_d(setup, k);
    if scramble {
        let world = app.world_mut();
        let spare: Vec<Entity> = (0..16384).map(|_| world.spawn_empty().id()).collect();
        // 4097 is odd: the stride visits every index of the power-of-two count once.
        for i in 0..16384 {
            world.despawn(spare[i * 4097 % 16384]);
        }
    }
    let ra = spawn_tower(&mut app, Arc::clone(&a), 0);
    let rb = spawn_tower(&mut app, Arc::clone(&b), 1);
    wait_precompute(&mut app, ra);
    wait_precompute(&mut app, rb);
    add_pile_record(&mut app);
    // The hit is read in the next update's `Update`, after its `k` ticks (`enqueue_hits`).
    let hit = steps(&app) + u64::from(k);
    let at = (level_point(&a, level) + level_point(&b, level)) / 2.0;
    demolish(&mut app, at, Quat::from_rotation_y(turn) * Vec3::Z, radius);
    (app, [ra, rb], hit)
}

/// Two intact t3x1x1 towers 12 m apart at `SITE`, touched (their model D state built, idle), the
/// pile record on. Pieces are adopted by one of them (`Adopt::piece`): built like a demolition
/// piece and committed to its records, at `PILE_SITE`, far from both.
pub struct Adopt {
    pub app: App,
    pub roots: [Entity; 2],
    next: u32,
}

impl Adopt {
    pub fn new(mode: PileSleepMode) -> Self {
        let setup = with_pile_sleep(mode, d_setup);
        let a = tower(&setup, 3, (1, 1), super::SITE - Vec2::X * 6.0);
        let b = tower(&setup, 3, (1, 1), super::SITE + Vec2::X * 6.0);
        let mut app = open_d(setup, 1);
        let roots = [
            spawn_tower(&mut app, Arc::clone(&a), 0),
            spawn_tower(&mut app, Arc::clone(&b), 1),
        ];
        for root in roots {
            wait_precompute(&mut app, root);
            touch(&mut app, root);
        }
        for _ in 0..8 {
            app.update();
        }
        assert!(
            roots.iter().all(|&r| stress(&app, r).is_some()),
            "GATE broken: a tower has no model D state after its touch"
        );
        add_pile_record(&mut app);
        Self {
            app,
            roots,
            next: 0,
        }
    }

    /// A dynamic piece of building `i` at `at` (from `PILE_SITE`) with a collider and its half
    /// extents, and `extra`, committed now (block 0, piece 1000 + n).
    pub fn piece(
        &mut self,
        i: usize,
        at: Vec3,
        (collider, half): (Collider, Vec3),
        extra: impl Bundle,
    ) -> Entity {
        let root = self.roots[i];
        let piece = 1000 + self.next;
        self.next += 1;
        let e = self
            .app
            .world_mut()
            .spawn((
                FragmentBody {
                    building: root,
                    block: 0,
                    piece,
                    mass: 1000.0,
                    half_extents: half,
                    shape: PieceShape::Cuboid(half.to_array().map(f32::to_bits)),
                },
                FragmentPiece(Arc::default()),
                RigidBody::Dynamic,
                collider,
                Mass(1000.0),
                CollisionEventsEnabled,
                CollisionLayer(game::layers::DEBRIS),
                Transform::from_translation(PILE_SITE + at),
                extra,
            ))
            .id();
        let step = steps(&self.app);
        let mut s = self
            .app
            .world_mut()
            .get_mut::<BuildingStress>(root)
            .expect("a touched tower");
        s.piece_rest.commit(e, step);
        s.fragments.entry(0).or_default().push(e);
        e
    }

    pub fn cube(&mut self, i: usize, at: Vec3) -> Entity {
        let c = Collider::cuboid(Vec3::splat(0.5)).expect("a unit cube");
        self.piece(i, at, (c, Vec3::splat(0.5)), ())
    }

    /// A ball of radius 0.5 spinning at 5 rad/s about +Y without damping.
    pub fn spinner(&mut self, i: usize, at: Vec3) -> Entity {
        let c = Collider::sphere(0.5).expect("a ball");
        let spin = (AngularVelocity(Vec3::new(0.0, 5.0, 0.0)), Damping::ZERO);
        self.piece(i, at, (c, Vec3::splat(0.5)), spin)
    }

    /// The held-awake pile (`piles` module docs) at `x`, member `j` owned by building
    /// `owners[j]`: the row (left, middle, right), the cube on the middle one, the ball on top.
    pub fn pile(&mut self, x: f32, owners: [usize; 5]) -> Vec<Entity> {
        let at = [
            Vec3::new(x - 1.0, 0.5, 0.0),
            Vec3::new(x, 0.5, 0.0),
            Vec3::new(x + 1.0, 0.5, 0.0),
            Vec3::new(x, 1.5, 0.0),
        ];
        let mut m: Vec<Entity> = (0..4).map(|j| self.cube(owners[j], at[j])).collect();
        m.push(self.spinner(owners[4], Vec3::new(x, 2.5, 0.0)));
        m
    }

    /// The held-awake pile of building 0 at `x` whose right row cube stands on a static cube
    /// instead of the ground (a support that is neither the ground nor rubble, as a building's
    /// compound): the row (left, middle), the cube on the middle one, the raised cube beside it,
    /// the ball on top.
    pub fn raised_pile(&mut self, x: f32) -> Vec<Entity> {
        self.app.world_mut().spawn((
            RigidBody::Static,
            Collider::cuboid(Vec3::splat(0.5)).expect("a unit cube"),
            Transform::from_translation(PILE_SITE + Vec3::new(x + 1.0, 0.5, 0.0)),
        ));
        let mut m: Vec<Entity> = [
            Vec3::new(x - 1.0, 0.5, 0.0),
            Vec3::new(x, 0.5, 0.0),
            Vec3::new(x, 1.5, 0.0),
            Vec3::new(x + 1.0, 1.5, 0.0),
        ]
        .map(|at| self.cube(0, at))
        .to_vec();
        m.push(self.spinner(0, Vec3::new(x, 2.5, 0.0)));
        m
    }

    pub fn key(&self, e: Entity) -> PileKey {
        let b = self.app.world().get::<FragmentBody>(e).expect("a piece");
        (stable_id(&self.app, b.building), b.block, b.piece)
    }

    pub fn update(&mut self) {
        self.app.update();
    }

    pub fn record(&self) -> &PileSleepRecord {
        self.app.world().resource::<PileSleepRecord>()
    }
}

/// Runs `adopt` until its first request is answered (bounded); returns the answer's step (the
/// pile's `slept_at`).
pub fn until_slept(adopt: &mut Adopt) -> u64 {
    let start = steps(&adopt.app);
    while adopt.record().outcomes.is_empty() && steps(&adopt.app) < start + 600 {
        adopt.update();
    }
    let Some(&(at, _, ok, _)) = adopt.record().outcomes.first() else {
        panic!("GATE broken: the pile was not requested");
    };
    assert!(ok, "GATE broken: the request was refused");
    at
}

/// Whether each of `members` is still spawned.
pub fn live_of(app: &App, members: &[Entity]) -> Vec<bool> {
    members
        .iter()
        .map(|&e| app.world().get_entity(e).is_ok())
        .collect()
}

/// The piece numbers of building `root`'s rubble fragments.
pub fn rubble_pieces(app: &mut App, root: Entity) -> BTreeSet<u32> {
    let world = app.world_mut();
    world
        .query::<&RubbleFragment>()
        .iter(world)
        .filter(|r| r.building == root)
        .map(|r| r.piece)
        .collect()
}

/// The pair scene of the determinism gate (`pair_scene`): two t3x1x1 towers 6 m apart demolished
/// at level 1 by one 8 m hit. Picked by `pile_merge_scan_probe` / `pile_merge_chunk_probe` on the
/// shipped tuning: whole merges from 283 ticks after the hit, a rest merge of many pieces at 385.
pub const PAIR: (u32, f32, u32, f32) = (3, 6.0, 1, 8.0);
/// Ticks the pair determinism arms run after the hit.
pub const PAIR_TICKS: u64 = 900;
/// Ticks the pair's scramble arm runs: before its rest merge at 385, whose rubble children come in
/// `Entity` order (`fragments::merge_pieces`), which a scrambled free list changes with any mode.
pub const PAIR_SCRAMBLE_TICKS: u64 = 384;

/// The pair scene's pile record (`relative_record`) over `ticks` under `Whole`, the launch turned
/// by `turn` rad.
pub fn pair_run(
    workers: u32,
    k: u32,
    (scramble, turn): (bool, f32),
    ticks: u64,
) -> PileSleepRecord {
    let mut setup = with_pile_sleep(PileSleepMode::Whole, d_setup);
    setup.physics.jobs = game::physics::Jobs::JoltPool { workers };
    let (mut app, _, hit) = pair_scene(setup, PAIR, k, (scramble, turn));
    while steps(&app) < hit + ticks {
        app.update();
    }
    super::piles::relative_record(&app, hit, ticks)
}
