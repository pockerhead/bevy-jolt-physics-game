//! Island scenes of model D: an island body keeps its bonds and breaks after it left the compound.
//! The scene: a tower at the site with the rest merge off (`rest_off`, so a resting island stays
//! an island), every level-0 column demolished by its own small hit; the floors above leave as one
//! island that falls the ground floor's height onto the ground.
//! - `LAND_LAW`: the landing breaks island bonds and the island ends as more than one body.
//! - `NEAR_LAW`: the shipped box thrown at the resting island's largest body breaks island bonds,
//!   every one of them within `impact.island_break_radius` + the ball diameter of the aimed point
//!   (the island landed without the section cut, `box_scene`).
//! - `HIT_LAW`: a `DamageHit` on the resting island takes every island block of its sphere (rest
//!   geometry in the island's frame) in its update, and besides them only the small parts they cut
//!   off, as whole blocks; the sphere's blocks are gone from the island once their pieces have
//!   bodies.
//! - The watch laws (visual conservation, mass, latency, detach outcomes) hold over every update,
//!   and despawning the root with an island split in flight leaves no model D entity.

use crate::common::model_c::{rest_off, spawn_tower, tower};
use crate::common::model_d::*;
use crate::common::steps;
use crate::model_d_gates::{Laws, SITE, Scene, check_end, run_or_broken, watch_until};
use bevy::prelude::*;
use game::config::GameSetup;
use game::destruction::islands::IslandBlock;
use game::destruction::stress::{FragmentBody, split};
use game::destruction::{BlockHome, BreakCause, BuildingDamage, CollapseCue, CueStats, LogEntry};
use game::proving_ground::ThrowRequest;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use structure::{BlockKind, Frame};

pub const LAND_LAW: &str = "an island landing on the ground breaks it";
pub const NEAR_LAW: &str = "a box breaks island bonds near its hit";
pub const HIT_LAW: &str = "a hit takes the island blocks of its sphere";

/// The step the determinism scene undermines its tower at.
pub const DETERMINISM_START: u64 = 64;

/// Floors of the determinism and cue drop scene ([`drop_run`]). With pattern pieces of 4-6 cells
/// t10x2x2's island lands without a split (no Split cue for `cue_parts`, `cue_outward` and
/// `cue_determinism`); t11x2x2 splits into five parts (scan of 8, 9, 11-14 floors: 0, 2, 5, 1, 6,
/// 5 splits; t13x2x2 fails `cue_landing`).
pub const DROP_RUN_FLOORS: u32 = 11;

/// Radius of the gates' `DamageHit` on an island, m.
pub const HIT_RADIUS: f32 = 3.0;

/// Steps from the undermining to a rested landing (harness bound).
pub const LAND_STEPS: u64 = 400;

/// A dropped island: the scene, the first island body, its blocks, the height its lowest block
/// fell from (m) and the laws seen so far.
pub struct Dropped {
    pub scene: Scene,
    pub island: Entity,
    pub blocks: Vec<u32>,
    pub drop_m: f32,
    pub laws: Laws,
}

/// The island bodies of the root with their blocks (ascending).
pub fn islands_of(app: &App, root: Entity) -> BTreeMap<Entity, Vec<u32>> {
    let mut out: BTreeMap<Entity, Vec<u32>> = BTreeMap::new();
    if let Some(d) = app.world().get::<BuildingDamage>(root) {
        for (block, home) in (0u32..).zip(&d.home) {
            if let BlockHome::Island(e) = *home {
                out.entry(e).or_default().push(block);
            }
        }
    }
    out
}

/// The bodies that hold `blocks` now: island bodies and fragment pieces.
pub fn bodies_holding(app: &mut App, root: Entity, blocks: &[u32]) -> usize {
    let set: BTreeSet<u32> = blocks.iter().copied().collect();
    let islands = islands_of(app, root)
        .values()
        .filter(|b| b.iter().any(|x| set.contains(x)))
        .count();
    let world = app.world_mut();
    let pieces = world
        .query::<&FragmentBody>()
        .iter(world)
        .filter(|p| p.building == root && set.contains(&p.block))
        .count();
    islands + pieces
}

/// The island's frame: its pose (it carries its blocks at their structure poses).
pub fn frame_of(app: &App, island: Entity) -> Frame {
    let t = app
        .world()
        .get::<Transform>(island)
        .expect("GATE BROKEN: island without Transform");
    Frame {
        translation: t.translation,
        rotation: t.rotation,
    }
}

/// The tower `floors`x2x2 in a D App with `setup` (rest merge off), every level-0 column
/// demolished (at step `start` if given, else once its precompute landed);
/// runs until the first island committed, then `land` more steps under the watch, calling `hook`
/// after every watched update.
pub fn drop_scene(
    setup: GameSetup,
    floors: u32,
    land: u64,
    start: Option<u64>,
    hook: &mut dyn FnMut(&mut App),
) -> Dropped {
    let setup = rest_off(setup);
    let structure = tower(&setup, floors, (2, 2), SITE);
    let mut app = open_d(setup, 1);
    let root = spawn_tower(&mut app, Arc::clone(&structure), 0);
    match start {
        // The touch takes the precompute whether it landed, is in flight or never started: the
        // same result at the same step.
        Some(start) => {
            while steps(&app) < start {
                app.update();
            }
        }
        None => wait_precompute(&mut app, root),
    }
    let mut scene = Scene {
        app,
        root,
        structure,
    };
    let s = Arc::clone(&scene.structure);
    for b in s
        .blocks()
        .iter()
        .filter(|b| b.kind == BlockKind::Column && b.level == 0)
    {
        demolish(
            &mut scene.app,
            s.frame().to_world(b.center),
            Vec3::ZERO,
            0.05,
        );
    }
    let committed = |app: &App| {
        entries(app)
            .iter()
            .any(|e| matches!(e, LogEntry::Island { .. }))
    };
    let mut laws = Laws::default();
    let w = watch_until(&mut scene, 16, &mut *hook, committed);
    laws.0.extend(w.laws);
    assert!(
        committed(&scene.app),
        "GATE BROKEN: the undermined tower left no island"
    );
    let blocks = entries(&scene.app)
        .iter()
        .find_map(|e| match e {
            LogEntry::Island { blocks, .. } => Some(blocks.clone()),
            _ => None,
        })
        .expect("committed");
    let island = match scene
        .app
        .world()
        .get::<BuildingDamage>(root)
        .expect("damage")
        .home[blocks[0] as usize]
    {
        BlockHome::Island(e) => e,
        other => panic!("GATE BROKEN: the first island block is {other:?}"),
    };
    let low = |set: &mut dyn Iterator<Item = u32>| {
        set.map(|b| s.blocks()[b as usize].min().y)
            .fold(f32::INFINITY, f32::min)
    };
    let drop_m = low(&mut blocks.iter().copied()) - low(&mut (0..s.blocks().len() as u32));
    let w = watch_until(&mut scene, land, &mut *hook, |_| false);
    laws.0.extend(w.laws);
    Dropped {
        scene,
        island,
        blocks,
        drop_m,
        laws,
    }
}

fn island_breaks(app: &App, id: u64, from: u64) -> Vec<(u64, u32)> {
    entries(app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::BondBroken {
                step,
                building,
                bond,
                cause: BreakCause::IslandImpact | BreakCause::IslandBody,
                ..
            } if *building == id && *step >= from => Some((*step, *bond)),
            _ => None,
        })
        .collect()
}

/// The landing gate: island bonds break and the island ends as more than one body.
pub fn landing_scene() -> Vec<String> {
    let mut d = drop_scene(d_setup(), 10, LAND_STEPS, None, &mut |_| {});
    let root = d.scene.root;
    let id = stable_id(&d.scene.app, root);
    let breaks = island_breaks(&d.scene.app, id, 0);
    let bodies = bodies_holding(&mut d.scene.app, root, &d.blocks);
    let splits = entries(&d.scene.app)
        .iter()
        .filter(|e| {
            matches!(
                e,
                LogEntry::Separated {
                    island: Some(_),
                    ..
                }
            )
        })
        .count();
    d.laws.check(!breaks.is_empty() && bodies > 1, || {
        format!(
            "{LAND_LAW}: island of {} blocks dropped {:.2} m: {} island bonds broken, {splits} splits, it ends as {bodies} bodies",
            d.blocks.len(),
            d.drop_m,
            breaks.len()
        )
    });
    d.laws.0.extend(check_end(&mut d.scene.app, 0));
    println!(
        "GATE island_landing blocks={} drop_m={:.2} island_breaks={} first_break_step={:?} splits={splits} bodies={bodies} islands_now={} stats={:?}",
        d.blocks.len(),
        d.drop_m,
        breaks.len(),
        breaks.first().map(|b| b.0),
        islands_of(&d.scene.app, root).len(),
        stats(&d.scene.app)
    );
    d.laws.0
}

/// The largest island body of the root (most blocks, then the lowest first block).
fn largest(app: &App, root: Entity) -> (Entity, Vec<u32>) {
    islands_of(app, root)
        .into_iter()
        .max_by(|x, y| x.1.len().cmp(&y.1.len()).then(y.1[0].cmp(&x.1[0])))
        .expect("GATE BROKEN: no island left")
}

/// The box gate: the shipped box at the -Z face of the resting island's largest body, aimed at
/// its lowest-level face block nearest the face's middle, thrown level along the island's local +Z.
pub fn box_scene() -> Vec<String> {
    let mut setup = d_setup();
    setup.proving_ground.throw.cooldown_seconds = 0.0;
    // The resting island of the S5a-S5d premise: with the section cut (S5e) the 3.25 m landing
    // also cuts a storey and the box meets a 208-block part, where the next whole-body solve breaks
    // bonds up to 9.17 m from the hit (ratios 1.0-1.4; S5b saw the same on a 94-block part).
    setup.stress.whole_body.section = stress::SectionRule::Off;
    let speed = setup.proving_ground.throw.speed;
    let radius = setup.proving_ground.throw.radius;
    let reach = setup.stress.impact.island_break_radius as f32 + 2.0 * radius;
    let mut d = drop_scene(setup, 10, LAND_STEPS, None, &mut |_| {});
    let root = d.scene.root;
    let id = stable_id(&d.scene.app, root);
    let s = Arc::clone(&d.scene.structure);
    let (island, blocks) = largest(&d.scene.app, root);
    let level = blocks
        .iter()
        .map(|&b| s.blocks()[b as usize].level)
        .min()
        .expect("blocks");
    let face_z = blocks
        .iter()
        .map(|&b| s.blocks()[b as usize].min().z)
        .fold(f32::INFINITY, f32::min);
    let face: Vec<u32> = blocks
        .iter()
        .copied()
        .filter(|&b| {
            let blk = &s.blocks()[b as usize];
            blk.level == level && blk.min().z < face_z + 0.6
        })
        .collect();
    let mid = face
        .iter()
        .map(|&b| s.blocks()[b as usize].center.x)
        .sum::<f32>()
        / face.len().max(1) as f32;
    let aimed = *face
        .iter()
        .min_by(|&&x, &&y| {
            let d = |b: u32| (s.blocks()[b as usize].center.x - mid).abs();
            d(x).total_cmp(&d(y)).then(x.cmp(&y))
        })
        .expect("GATE BROKEN: no face block on the island");
    let b = &s.blocks()[aimed as usize];
    let local = Vec3::new(b.center.x, b.center.y, b.min().z);
    let frame = frame_of(&d.scene.app, island);
    let point = frame.to_world(local);
    // Level: an island resting tilted on debris (18 degrees on pattern-library pieces, S6b) turned
    // the island-local throw into the ground under its face.
    let dir = (frame.rotation * Vec3::Z).with_y(0.0).normalize();
    let gap = (0.5 * speed).clamp(4.0, 30.0);
    let t = gap / speed;
    let origin = point - dir * (radius + gap) + Vec3::Y * (0.5 * 9.81 * t * t);
    let from = steps(&d.scene.app);
    d.scene.app.world_mut().write_message(ThrowRequest {
        origin,
        direction: dir,
    });
    let hit = |app: &App| !island_breaks(app, id, from).is_empty();
    let w = watch_until(&mut d.scene, 96, |_| {}, hit);
    d.laws.0.extend(w.laws);
    let breaks = island_breaks(&d.scene.app, id, from);
    let far: Vec<(u32, f32)> = breaks
        .iter()
        .map(|&(_, bond)| {
            (
                bond,
                s.bonds()[bond as usize].contact.anchor.distance(local),
            )
        })
        .filter(|&(_, dist)| dist > reach)
        .collect();
    d.laws.check(!breaks.is_empty() && far.is_empty(), || {
        format!(
            "{NEAR_LAW}: island of {} blocks, block {aimed}: {} island bonds broken, beyond {reach} m of the hit: {far:?}",
            blocks.len(),
            breaks.len()
        )
    });
    let w = watch_until(&mut d.scene, 64, |_| {}, |_| false);
    d.laws.0.extend(w.laws);
    d.laws.0.extend(check_end(&mut d.scene.app, 0));
    println!(
        "GATE island_box island_blocks={} block={aimed} breaks={} at_step={:?} (throw at {from}) farthest_m={:.2} bodies_after={}",
        blocks.len(),
        breaks.len(),
        breaks.first().map(|b| b.0),
        breaks
            .iter()
            .map(|&(_, bond)| s.bonds()[bond as usize].contact.anchor.distance(local))
            .fold(0.0, f32::max),
        bodies_holding(&mut d.scene.app, root, &blocks)
    );
    d.laws.0
}

/// The island block nearest the centroid of the largest island's blocks (local), its world
/// point, and the blocks a hit of `radius` there takes (rest geometry in the island's frame).
fn hit_target(d: &Dropped, radius: f32) -> (Entity, Vec3, BTreeSet<u32>) {
    let app = &d.scene.app;
    let root = d.scene.root;
    let s = &d.scene.structure;
    let (island, blocks) = largest(app, root);
    let centroid = blocks
        .iter()
        .map(|&b| s.blocks()[b as usize].center)
        .sum::<Vec3>()
        / blocks.len() as f32;
    let target = *blocks
        .iter()
        .min_by(|&&x, &&y| {
            let d = |b: u32| s.blocks()[b as usize].center.distance(centroid);
            d(x).total_cmp(&d(y)).then(x.cmp(&y))
        })
        .expect("blocks");
    let local = s.blocks()[target as usize].center;
    let damage = app.world().get::<BuildingDamage>(root).expect("damage");
    let members: BTreeSet<u32> = blocks.iter().copied().collect();
    let state = split::state_of(s, &damage.state, &members);
    let expected = s
        .damage_zone(&state, local, radius)
        .expect("zone")
        .blocks
        .into_iter()
        .collect();
    (island, frame_of(app, island).to_world(local), expected)
}

/// The hit gate: a `DamageHit` of `HIT_RADIUS` at the largest island's middle block.
pub fn hit_scene() -> Vec<String> {
    let mut d = drop_scene(d_setup(), 10, LAND_STEPS, None, &mut |_| {});
    let root = d.scene.root;
    let (island, center, expected) = hit_target(&d, HIT_RADIUS);
    let from = steps(&d.scene.app);
    demolish(&mut d.scene.app, center, Vec3::Y, HIT_RADIUS);
    let decided = |app: &App| {
        entries(app).iter().any(|e| {
            matches!(e, LogEntry::Separated { step, island: Some(i), fragments, .. }
                if *step > from && *i == island && !fragments.is_empty())
        })
    };
    let w = watch_until(&mut d.scene, 4, |_| {}, decided);
    d.laws.0.extend(w.laws);
    let at = steps(&d.scene.app);
    let taken: BTreeSet<u32> = entries(&d.scene.app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Separated {
                step,
                island: Some(i),
                fragments,
                ..
            } if *step > from && *i == island => Some(fragments.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    let w = watch_until(&mut d.scene, 8, |_| {}, |_| false);
    d.laws.0.extend(w.laws);
    let world = d.scene.app.world_mut();
    let left: Vec<u32> = world
        .query::<&IslandBlock>()
        .iter(world)
        .filter(|b| b.building == root && expected.contains(&b.block))
        .map(|b| b.block)
        .collect();
    let mut pieces: BTreeMap<u32, usize> = BTreeMap::new();
    for p in world.query::<&FragmentBody>().iter(world) {
        if p.building == root {
            *pieces.entry(p.block).or_default() += 1;
        }
    }
    // Besides the sphere, only the small parts it cut off leave, as whole blocks.
    let extra: Vec<u32> = taken.difference(&expected).copied().collect();
    let cut: Vec<u32> = extra
        .iter()
        .copied()
        .filter(|b| pieces.get(b) != Some(&1))
        .collect();
    d.laws.check(
        !expected.is_empty() && expected.is_subset(&taken) && left.is_empty() && cut.is_empty(),
        || {
            format!(
                "{HIT_LAW}: expected {expected:?}, taken {taken:?} (decided at step {at}, hit after {from}), still island blocks {left:?}, taken outside the sphere not as whole blocks {cut:?}"
            )
        },
    );
    d.laws.0.extend(check_end(&mut d.scene.app, 0));
    println!(
        "GATE island_hit blocks_in_sphere={} taken={} whole_blocks_cut_off={} decided_step={at} hit_after={from} left={}",
        expected.len(),
        taken.len(),
        extra.len(),
        left.len()
    );
    d.laws.0
}

/// The orphan gate: the root despawned in the update of an island split's decision.
pub fn orphan_scene() -> Vec<String> {
    let mut d = drop_scene(d_setup(), 10, LAND_STEPS, None, &mut |_| {});
    let root = d.scene.root;
    let (island, center, _) = hit_target(&d, HIT_RADIUS);
    demolish(&mut d.scene.app, center, Vec3::Y, HIT_RADIUS);
    let from = steps(&d.scene.app);
    let decided = |app: &App| {
        entries(app).iter().any(|e| {
            matches!(e, LogEntry::Separated { step, island: Some(i), .. } if *step > from && *i == island)
        })
    };
    run_or_broken(&mut d.scene.app, 4, "the island split decision", decided);
    let in_flight = stress(&d.scene.app, root).map_or(0, |s| s.detaches.len());
    assert!(in_flight > 0, "GATE BROKEN: no split in flight");
    d.scene.app.world_mut().despawn(root);
    for _ in 0..6 {
        d.scene.app.update();
    }
    let (pieces, dests, islands) = d_entities(&mut d.scene.app);
    let ground_only = d
        .scene
        .app
        .world()
        .resource::<oxijolt_bevy::JoltWorld>()
        .body_count();
    d.laws.check(pieces + dests + islands == 0, || {
        format!("ownership: after the root left mid-split: {pieces} pieces, {dests} fragment destinations, {islands} island bodies")
    });
    println!(
        "GATE island_orphan in_flight_ops={in_flight} left pieces={pieces} dests={dests} islands={islands} native_bodies={ground_only}"
    );
    d.laws.0
}

/// The record of a drop scene for the determinism gate: the log, and the pose bits of every
/// island body (by first block) and of every fragment piece (by block and piece).
pub type Record = (
    Vec<LogEntry>,
    Vec<(u32, [u32; 7])>,
    Vec<(u32, u32, [u32; 7])>,
);

fn bits(t: &Transform) -> [u32; 7] {
    let (p, r) = (t.translation, t.rotation);
    [p.x, p.y, p.z, r.x, r.y, r.z, r.w].map(f32::to_bits)
}

/// The drop scene with `workers` Jolt workers to a fixed step; `moved` shifts the first island
/// body by 1 mm after its commit (the sabotage).
pub fn drop_record(workers: u32, moved: bool) -> Record {
    drop_run(workers, moved).record
}

/// Where a block lived after a step, without entity ids: an island by its smallest block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HomeKey {
    Static,
    Island(u32),
    Rubble,
    Gone,
    Zone,
}

/// A drop scene's record with its collapse cues and, after every update (one step each) from the
/// demolition on: the pose bits of every island body by (step, smallest block), the homes and the
/// leaving blocks of the building by step, the cue counters and `derive_cues`' wall time.
pub struct DropRun {
    pub record: Record,
    pub cues: Vec<CollapseCue>,
    pub poses: BTreeMap<(u64, u32), [u32; 7]>,
    pub homes: BTreeMap<u64, Vec<HomeKey>>,
    pub leaving: BTreeMap<u64, BTreeSet<u32>>,
    pub stats: BTreeMap<u64, CueStats>,
    pub derive_ns: Vec<u64>,
    pub id: u64,
    pub structure: Arc<structure::Structure>,
    /// Building ticks the quiet rule skipped (`StressStats::quiet_skipped`).
    pub quiet_skipped: u64,
}

/// The rows of `DropRun` after one update.
#[derive(Default)]
struct DropRows {
    poses: BTreeMap<(u64, u32), [u32; 7]>,
    homes: BTreeMap<u64, Vec<HomeKey>>,
    leaving: BTreeMap<u64, BTreeSet<u32>>,
    stats: BTreeMap<u64, CueStats>,
    derive_ns: Vec<u64>,
}

impl DropRows {
    fn take(&mut self, app: &mut App) {
        let step = steps(app);
        let world = app.world_mut();
        let root = world
            .query_filtered::<Entity, With<game::destruction::DestructibleStructure>>()
            .single(world)
            .expect("GATE BROKEN: one tower");
        let firsts: BTreeMap<Entity, u32> = islands_of(app, root)
            .into_iter()
            .map(|(e, b)| (e, b[0]))
            .collect();
        for (&e, &first) in &firsts {
            if let Some(t) = app.world().get::<Transform>(e) {
                self.poses.insert((step, first), bits(t));
            }
        }
        if let Some(d) = app.world().get::<BuildingDamage>(root) {
            let homes = d
                .home
                .iter()
                .map(|h| match *h {
                    BlockHome::Static => HomeKey::Static,
                    BlockHome::Island(e) => HomeKey::Island(firsts[&e]),
                    BlockHome::Rubble(_) => HomeKey::Rubble,
                    BlockHome::Gone => HomeKey::Gone,
                    BlockHome::Zone(_) => HomeKey::Zone,
                })
                .collect();
            self.homes.insert(step, homes);
        }
        if let Some(s) = stress(app, root) {
            self.leaving
                .insert(step, s.leaving.keys().copied().collect());
        }
        let stats = cue_stats(app);
        self.derive_ns.push(stats.derive_ns);
        self.stats.insert(step, stats);
    }
}

/// [`drop_record`] with the cue rows of [`DropRun`].
pub fn drop_run(workers: u32, moved: bool) -> DropRun {
    let mut setup = d_setup();
    setup.physics.jobs = game::physics::Jobs::JoltPool { workers };
    let mut rows = DropRows::default();
    let mut d = drop_scene(
        setup,
        DROP_RUN_FLOORS,
        0,
        Some(DETERMINISM_START),
        &mut |app| rows.take(app),
    );
    if moved && let Some(mut t) = d.scene.app.world_mut().get_mut::<Transform>(d.island) {
        t.translation.x += 1e-3;
    }
    let end = DETERMINISM_START + 1024;
    while steps(&d.scene.app) < end {
        d.scene.app.update();
        rows.take(&mut d.scene.app);
    }
    let root = d.scene.root;
    DropRun {
        record: record_of(&mut d.scene.app, root),
        cues: cues(&d.scene.app),
        poses: rows.poses,
        homes: rows.homes,
        leaving: rows.leaving,
        stats: rows.stats,
        derive_ns: rows.derive_ns,
        id: stable_id(&d.scene.app, root),
        structure: Arc::clone(&d.scene.structure),
        quiet_skipped: stats(&d.scene.app).quiet_skipped,
    }
}

/// The record of a scene: its log without entity ids, island and piece pose bits.
pub fn record_of(app: &mut App, root: Entity) -> Record {
    let mut islands: Vec<(u32, [u32; 7])> = islands_of(app, root)
        .into_iter()
        .map(|(e, blocks)| {
            (
                blocks[0],
                bits(app.world().get::<Transform>(e).expect("island pose")),
            )
        })
        .collect();
    islands.sort_unstable();
    let world = app.world_mut();
    let mut pieces: Vec<(u32, u32, [u32; 7])> = world
        .query::<(&FragmentBody, &Transform)>()
        .iter(world)
        .filter(|(p, _)| p.building == root)
        .map(|(p, t)| (p.block, p.piece, bits(t)))
        .collect();
    pieces.sort_unstable();
    // Entity ids depend on what else was spawned (tasks, the pool's timing); the record keeps
    // everything else.
    let log = entries(app)
        .into_iter()
        .map(|e| match e {
            LogEntry::ImpactScaled {
                step,
                building,
                pairs,
                raw_bits,
                budget_bits,
                scale_bits,
                ..
            } => LogEntry::ImpactScaled {
                step,
                building,
                impactor: Entity::PLACEHOLDER,
                pairs,
                raw_bits,
                budget_bits,
                scale_bits,
            },
            LogEntry::Separated {
                step,
                building,
                island,
                islands,
                fragments,
            } => LogEntry::Separated {
                step,
                building,
                island: island.map(|_| Entity::PLACEHOLDER),
                islands,
                fragments,
            },
            other => other,
        })
        .collect();
    (log, islands, pieces)
}
