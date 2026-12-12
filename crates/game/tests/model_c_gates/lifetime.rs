//! Laws of the debris lifetime gates (TASK-027): kill plane, rest merge into rubble, block
//! bookkeeping, orphans, merge poses and anchoring. Every law reads the world (children, bodies,
//! joints, native poses, plugin messages); the damage record is read only to pick moments and for
//! the state law, which checks the record against the world.

use crate::common::building::Laws;
use crate::common::model_c::{damage, failures, log, seen};
use crate::common::{body_of, steps};
use crate::model_c_gates::{COMPLETE_LAW, OWNERSHIP_LAW, QUIET_LAW};
use bevy::prelude::*;
use game::destruction::{
    BlockHome, BuildingDamage, CompoundBlock, CompoundBlocks, DestructibleStructure,
    DestructionSystems, DestructionWeld, IslandBlock, IslandRoot, LogEntry, RubbleBlock,
    RubbleRoot, StaticMask, ZoneBlock,
};
use game::proving_ground::config::FIXED_BODIES;
use game::proving_ground::{GroundCollider, ThrownBox};
use oxijolt_bevy::{
    FixedJoint, JointOrphaned, JoltDiagnostics, JoltEntities, JoltWorld, PhysicsStep,
    PhysicsSystems, StableId, ownership_report,
};
use std::collections::{BTreeMap, BTreeSet};
use structure::Structure;

pub const BOOKKEEPING_LAW: &str = "bookkeeping";
pub const STATE_LAW: &str = "state consistent";
pub const ORPHAN_LAW: &str = "no orphans";
pub const POSE_LAW: &str = "rubble pose";
pub const ANCHOR_LAW: &str = "anchor";
pub const REST_LAW: &str = "rest merged";
pub const KILL_LAW: &str = "kill plane";
pub const HOLD_DROP_LAW: &str = "hold drop";
pub const BELOW_LAW: &str = "above ground";

/// Largest offset of a merged block's rubble pose from its body's native pose on the merge tick.
pub const POSE_M: f32 = 1e-3;
pub const POSE_RAD: f32 = 1e-3;
/// Largest drop of a held zone body while a second op runs over its building, m (TASK-024 measurement:
/// 1.1-2.1 mm with the hold, 7.2 mm without).
pub const HOLD_DROP_M: f32 = 4e-3;

pub fn stable(app: &App, root: Entity) -> u64 {
    app.world()
        .get::<StableId>(root)
        .expect("GATE BROKEN: root without StableId")
        .0
}

/// The blocks the kill plane removed from the building with `StableId` `building`, ascending.
pub fn killed_blocks(app: &App, building: u64) -> Vec<u32> {
    let mut out: Vec<u32> = log(app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Killed {
                building: b,
                blocks,
                ..
            } if *b == building => Some(blocks.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    out.sort_unstable();
    out
}

/// The rubble blocks of the building with `StableId` `building` by the record, ascending.
pub fn logged_rubble(app: &App, building: u64) -> Vec<u32> {
    let mut out: Vec<u32> = log(app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Rubble {
                building: b,
                blocks,
                ..
            } if *b == building => Some(blocks.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    out.sort_unstable();
    out
}

/// The four homes of a building's blocks as the world shows them, each ascending: compound
/// children of the root, live bodies (zone bodies and island children), rubble children, and the
/// blocks of the `Killed` entries.
#[derive(Debug, Default, Clone)]
pub struct Sets {
    pub building: Vec<u32>,
    pub live: Vec<u32>,
    pub rubble: Vec<u32>,
    pub removed: Vec<u32>,
}

pub fn sets(app: &mut App, root: Entity) -> Sets {
    let removed = killed_blocks(app, stable(app, root));
    let world = app.world_mut();
    let islands: BTreeSet<Entity> = world
        .query::<(Entity, &IslandRoot)>()
        .iter(world)
        .filter(|(_, i)| i.building == root)
        .map(|(e, _)| e)
        .collect();
    let rubble_roots: BTreeSet<Entity> = world
        .query::<(Entity, &RubbleRoot)>()
        .iter(world)
        .filter(|(_, r)| r.building == root)
        .map(|(e, _)| e)
        .collect();
    let mut building: Vec<u32> = world
        .query::<(&CompoundBlock, &ChildOf)>()
        .iter(world)
        .filter(|(_, c)| c.parent() == root)
        .map(|(b, _)| b.index)
        .collect();
    let mut live: Vec<u32> = world
        .query::<&ZoneBlock>()
        .iter(world)
        .filter(|z| z.building == root)
        .map(|z| z.block)
        .collect();
    live.extend(
        world
            .query::<(&IslandBlock, &ChildOf)>()
            .iter(world)
            .filter(|(b, c)| b.building == root && islands.contains(&c.parent()))
            .map(|(b, _)| b.block),
    );
    let mut rubble: Vec<u32> = world
        .query::<(&RubbleBlock, &ChildOf)>()
        .iter(world)
        .filter(|(b, c)| b.building == root && rubble_roots.contains(&c.parent()))
        .map(|(b, _)| b.block)
        .collect();
    building.sort_unstable();
    live.sort_unstable();
    rubble.sort_unstable();
    Sets {
        building,
        live,
        rubble,
        removed,
    }
}

/// Every block of `s` is in exactly one of the four sets, and their masses add up to the
/// structure's (relative 1e-9); the kill witness agrees with the `Killed` entries both ways
/// (`check_kills`). Returns the sets.
pub fn check_bookkeeping(app: &mut App, root: Entity, s: &Structure, laws: &mut Laws) -> Sets {
    let sets = sets(app, root);
    check_kills(app, root, laws);
    let mut all: Vec<u32> = [&sets.building, &sets.live, &sets.rubble, &sets.removed]
        .into_iter()
        .flatten()
        .copied()
        .collect();
    all.sort_unstable();
    let n = s.blocks().len() as u32;
    let mass: f64 = all
        .iter()
        .filter(|&&b| b < n)
        .map(|&b| f64::from(s.blocks()[b as usize].mass))
        .sum();
    let partition = all.iter().copied().eq(0..n);
    laws.check(
        partition && (mass - s.total_mass()).abs() <= s.total_mass() * 1e-9,
        || {
            format!(
                "{BOOKKEEPING_LAW}: {} homes for {n} blocks (partition {partition}; building {}, live {}, \
                 rubble {}, removed {}), mass {mass} vs {}",
                all.len(),
                sets.building.len(),
                sets.live.len(),
                sets.rubble.len(),
                sets.removed.len(),
                s.total_mass()
            )
        },
    );
    sets
}

/// The damage record agrees with the world: a block is present in the structure state iff it is in
/// the building or live, and in the `StaticMask` iff it is in the building.
pub fn check_state(app: &App, root: Entity, s: &Structure, sets: &Sets, laws: &mut Laws) {
    let Some(d) = damage(app, root) else {
        laws.check(false, || format!("{STATE_LAW}: no BuildingDamage"));
        return;
    };
    let mask = app.world().get::<StaticMask>(root);
    let building: BTreeSet<u32> = sets.building.iter().copied().collect();
    let live: BTreeSet<u32> = sets.live.iter().copied().collect();
    let mut wrong = Vec::new();
    for b in 0..s.blocks().len() as u32 {
        let present = building.contains(&b) || live.contains(&b);
        let masked = mask.is_none_or(|m| m.0[b as usize]);
        if d.state.present(b) != present || masked != building.contains(&b) {
            wrong.push(b);
        }
    }
    laws.check(wrong.is_empty(), || {
        format!(
            "{STATE_LAW}: {} blocks disagree (first {:?})",
            wrong.len(),
            &wrong[..wrong.len().min(8)]
        )
    });
}

/// No `JointOrphaned`; every destruction weld names live entities; every rubble and island block
/// has a live parent; the ownership records are settled; the native bodies are the fixed bodies
/// plus every compound root, zone body, island body, rubble root and thrown box, each with a body.
pub fn check_orphans(app: &mut App, laws: &mut Laws) {
    let orphaned = seen::<JointOrphaned>(app).len();
    laws.check(orphaned == 0, || {
        format!("{ORPHAN_LAW}: {orphaned} JointOrphaned")
    });
    let world = app.world_mut();
    let dead_ends = world
        .query_filtered::<&FixedJoint, With<DestructionWeld>>()
        .iter(world)
        .filter(|j| world.get_entity(j.body1).is_err() || world.get_entity(j.body2).is_err())
        .count();
    let parentless = world
        .query_filtered::<Option<&ChildOf>, Or<(With<RubbleBlock>, With<IslandBlock>)>>()
        .iter(world)
        .filter(|c| c.is_none_or(|c| world.get_entity(c.parent()).is_err()))
        .count();
    let tracked: Vec<Entity> = world
        .query_filtered::<Entity, Or<(
            With<DestructibleStructure>,
            With<ZoneBlock>,
            With<IslandRoot>,
            With<RubbleRoot>,
            With<ThrownBox>,
        )>>()
        .iter(world)
        .collect();
    laws.check(dead_ends == 0 && parentless == 0, || {
        format!("{ORPHAN_LAW}: {dead_ends} welds name a dead entity, {parentless} blocks lost their parent")
    });
    let with_body = tracked
        .iter()
        .filter(|&&e| body_of(app, e).is_some())
        .count();
    let report = ownership_report(app.world_mut()).expect("GATE BROKEN: no JoltWorld");
    laws.check(report.is_settled(), || {
        format!("{OWNERSHIP_LAW}: not settled: {report:?}")
    });
    let native = app.world().resource::<JoltWorld>().body_count() as usize;
    let want = FIXED_BODIES as usize + tracked.len();
    laws.check(native == want && with_body == tracked.len(), || {
        format!(
            "{ORPHAN_LAW}: {native} native bodies, want {want} ({} tracked, {with_body} with a body)",
            tracked.len()
        )
    });
}

/// Diagnostics quiet and every step complete.
pub fn check_quiet(app: &App, laws: &mut Laws) {
    let quiet = failures(app);
    laws.check(quiet.is_empty(), || format!("{QUIET_LAW}: {quiet:?}"));
    let incomplete = app.world().resource::<JoltDiagnostics>().incomplete_steps();
    laws.check(incomplete == 0, || {
        format!("{COMPLETE_LAW}: {incomplete} incomplete steps")
    });
}

/// The bodies tied to `root` through destruction welds of the building (`joints`: body pairs);
/// the ground ends a path, the root starts it.
pub fn tied(joints: &[(Entity, Entity)], root: Entity, ground: Option<Entity>) -> BTreeSet<Entity> {
    let mut edges: BTreeMap<Entity, Vec<Entity>> = BTreeMap::new();
    for &(a, b) in joints {
        edges.entry(a).or_default().push(b);
        edges.entry(b).or_default().push(a);
    }
    let mut out = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(e) = stack.pop() {
        for &n in edges.get(&e).into_iter().flatten() {
            if n != root && Some(n) != ground && out.insert(n) {
                stack.push(n);
            }
        }
    }
    out
}

/// The live bodies of `root` (zone bodies and island bodies) tied to it by the world's welds now.
pub fn tied_now(app: &mut App, root: Entity) -> BTreeSet<Entity> {
    let world = app.world_mut();
    let ground = world
        .query_filtered::<Entity, With<GroundCollider>>()
        .iter(world)
        .next();
    let joints: Vec<(Entity, Entity)> = world
        .query::<(&DestructionWeld, &FixedJoint)>()
        .iter(world)
        .filter(|(w, _)| w.building == root)
        .map(|(_, j)| (j.body1, j.body2))
        .collect();
    tied(&joints, root, ground)
}

/// The live bodies of `root`: zone bodies and island bodies.
pub fn live_bodies(app: &mut App, root: Entity) -> Vec<Entity> {
    let world = app.world_mut();
    let mut out: Vec<Entity> = world
        .query::<(Entity, &ZoneBlock)>()
        .iter(world)
        .filter(|(_, z)| z.building == root)
        .map(|(e, _)| e)
        .collect();
    out.extend(
        world
            .query::<(Entity, &IslandRoot)>()
            .iter(world)
            .filter(|(_, i)| i.building == root)
            .map(|(e, _)| e),
    );
    out.sort_unstable();
    out
}

// ---- kill witness ------------------------------------------------------------------------------

/// Slack of the witness's volume test over the kill rule's, m (same inputs, f32 sums).
const KILL_SLACK_M: f32 = 1e-3;

/// The playable volume as the scene set it up: the kill depth and the half ground square, read
/// when the witness is added. Later changes to the live resources (a sabotage, a code defect that
/// reads them) do not move it.
#[derive(Resource, Clone, Copy, Debug)]
pub struct KillVolume {
    pub depth: f32,
    pub half: Option<f32>,
}

/// Per fixed tick before `Advance`, by the world's poses: `out`, every (step, building root,
/// block) whose live body had its block centroid under the kill depth or off the ground square
/// (the volume shrunk by the slack: kills must lie in it); `must`, the same for bodies outside the
/// volume grown by the slack whose `GravityScale` is not 0 (not held: those must be killed).
#[derive(Resource, Default, Debug)]
pub struct KillWitness {
    pub out: BTreeSet<(u64, Entity, u32)>,
    pub must: BTreeSet<(u64, Entity, u32)>,
}

#[allow(clippy::type_complexity)]
fn witness_kills(
    step: Res<PhysicsStep>,
    volume: Res<KillVolume>,
    roots: Query<(Entity, &BuildingDamage, &CompoundBlocks)>,
    transforms: Query<&Transform>,
    gravity: Query<&oxijolt_bevy::GravityScale>,
    mut out: ResMut<KillWitness>,
) {
    let outside = |c: Vec3, slack: f32| {
        c.y < -(volume.depth + slack)
            || volume
                .half
                .is_some_and(|h| c.x.abs() > h + slack || c.z.abs() > h + slack)
    };
    for (root, d, compound) in &roots {
        let mut bodies: BTreeMap<Entity, Vec<(u32, Vec3)>> = BTreeMap::new();
        for (block, home) in (0u32..).zip(&d.home) {
            let (BlockHome::Zone(e) | BlockHome::Island(e)) = *home else {
                continue;
            };
            let Ok(pose) = transforms.get(e) else {
                continue;
            };
            let at = match home {
                BlockHome::Island(_) => {
                    let Ok(child) = transforms.get(compound.0[block as usize]) else {
                        continue;
                    };
                    pose.mul_transform(*child).translation
                }
                _ => pose.translation,
            };
            bodies.entry(e).or_default().push((block, at));
        }
        for (&body, blocks) in &bodies {
            let c = blocks.iter().map(|(_, p)| *p).sum::<Vec3>() / blocks.len() as f32;
            let tag = blocks.iter().map(|&(b, _)| (step.get(), root, b));
            if outside(c, -KILL_SLACK_M) {
                out.out.extend(tag.clone());
            }
            let held = gravity.get(body).is_ok_and(|g| g.0 == 0.0);
            if outside(c, KILL_SLACK_M) && !held {
                out.must.extend(tag);
            }
        }
    }
}

/// The kill witness in `FixedPostUpdate`, after the plugin's break pass and before `Advance`, with
/// its `KillVolume` snapshot of the app's config and city now. Idempotent; kills before it are
/// unwitnessed (`KILL_LAW` red).
pub fn add_kill_witness(app: &mut App) {
    if app.world().contains_resource::<KillWitness>() {
        return;
    }
    let volume = KillVolume {
        depth: app
            .world()
            .resource::<game::destruction::DestructionConfig>()
            .lifetime
            .kill_depth,
        half: Some(
            app.world()
                .get_resource::<game::city::City>()
                .expect("GATE BROKEN: kill witness added before the city")
                .layout
                .ground_size
                / 2.0,
        ),
    };
    app.insert_resource(volume);
    app.init_resource::<KillWitness>().add_systems(
        FixedPostUpdate,
        witness_kills
            .after(PhysicsSystems::Breakables)
            .before(DestructionSystems::Advance),
    );
}

/// `KILL_LAW` both ways: every block of a `Killed` entry of `root` was out of the volume by the
/// witness on the entry's step, and every block the witness saw out of the volume on a body that
/// was not held has a `Killed` entry at that step.
pub fn check_kills(app: &App, root: Entity, laws: &mut Laws) {
    let id = stable(app, root);
    let entries: Vec<(u64, Vec<u32>)> = log(app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Killed {
                step,
                building,
                blocks,
            } if *building == id => Some((*step, blocks.clone())),
            _ => None,
        })
        .collect();
    let Some(witness) = app.world().get_resource::<KillWitness>() else {
        assert!(
            entries.is_empty(),
            "GATE BROKEN: kills logged without a kill witness"
        );
        return;
    };
    let killed: BTreeSet<(u64, u32)> = entries
        .iter()
        .flat_map(|(step, blocks)| blocks.iter().map(|&b| (*step, b)))
        .collect();
    let wrong: Vec<(u64, u32)> = killed
        .iter()
        .copied()
        .filter(|&(step, b)| !witness.out.contains(&(step, root, b)))
        .collect();
    laws.check(wrong.is_empty(), || {
        format!(
            "{KILL_LAW}: {} killed blocks were inside the volume on their step (first (step, block) {:?})",
            wrong.len(),
            &wrong[..wrong.len().min(8)]
        )
    });
    let spared: Vec<(u64, u32)> = witness
        .must
        .iter()
        .filter(|&&(_, r, _)| r == root)
        .map(|&(step, _, b)| (step, b))
        .filter(|key| !killed.contains(key))
        .collect();
    laws.check(spared.is_empty(), || {
        format!(
            "{KILL_LAW}: {} blocks seen out of the volume were not killed on that step (first (step, \
             block) {:?})",
            spared.len(),
            &spared[..spared.len().min(8)]
        )
    });
}

// ---- merge-tick sampler ------------------------------------------------------------------------

/// What the sampler saw on the last tick, before `DestructionSystems::Advance`: the native world
/// pose of every block of a live zone or island body (by building and block, with its body; a
/// body may merge by the no-move rule while awake), and the bodies the world's welds tie to their
/// building.
#[derive(Resource, Default, Debug)]
pub struct Sampled {
    pub step: u64,
    pub poses: BTreeMap<(Entity, u32), (Entity, Transform)>,
    pub tied: BTreeSet<Entity>,
}

fn native_pose(bodies: &JoltEntities, jolt: &JoltWorld, e: Entity) -> Option<Transform> {
    let id = bodies.body_of(e)?;
    let body = jolt.body(id).ok()?;
    let (p, r) = (body.position(), body.rotation());
    Some(Transform {
        translation: Vec3::new(p.x, p.y, p.z),
        rotation: Quat::from_xyzw(r.x, r.y, r.z, r.w),
        scale: Vec3::ONE,
    })
}

#[allow(clippy::type_complexity)]
fn sample(
    step: Res<PhysicsStep>,
    (bodies, jolt): (JoltEntities, Res<JoltWorld>),
    roots: Query<(Entity, &BuildingDamage, &CompoundBlocks)>,
    transforms: Query<&Transform>,
    welds: Query<(&DestructionWeld, &FixedJoint)>,
    ground: Query<Entity, With<GroundCollider>>,
    mut out: ResMut<Sampled>,
) {
    out.step = step.get();
    out.poses.clear();
    out.tied.clear();
    let ground = ground.iter().next();
    for (root, d, compound) in &roots {
        for (block, home) in (0u32..).zip(&d.home) {
            let (BlockHome::Zone(e) | BlockHome::Island(e)) = *home else {
                continue;
            };
            let Some(pose) = native_pose(&bodies, &jolt, e) else {
                continue;
            };
            let world = match home {
                BlockHome::Island(_) => {
                    let Ok(child) = transforms.get(compound.0[block as usize]) else {
                        continue;
                    };
                    pose.mul_transform(*child)
                }
                _ => pose,
            };
            out.poses.insert((root, block), (e, world));
        }
        let joints: Vec<(Entity, Entity)> = welds
            .iter()
            .filter(|(w, _)| w.building == root)
            .map(|(_, j)| (j.body1, j.body2))
            .collect();
        out.tied.extend(tied(&joints, root, ground));
    }
}

/// The sampler system in `FixedPostUpdate`, after the plugin's break pass and before `Advance`.
pub fn add_sampler(app: &mut App) {
    app.init_resource::<Sampled>().add_systems(
        FixedPostUpdate,
        sample
            .in_set(SamplerSet)
            .after(PhysicsSystems::Breakables)
            .before(DestructionSystems::Advance),
    );
}

/// The sampler's set, for perturbations that run after it.
#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SamplerSet;

/// Checks the `Rubble` entries written at the sampler's step (k = 1): every merged block's rubble
/// child sits at its body's native pose of that tick, and no merged body was tied to its building.
/// Returns the blocks checked.
pub fn check_merges(app: &mut App, from: usize, laws: &mut Laws) -> usize {
    let sampled = app.world().resource::<Sampled>();
    assert_eq!(
        sampled.step,
        steps(app),
        "GATE BROKEN: the merge check needs one tick per update"
    );
    let at = sampled.step;
    let entries: Vec<(u64, Vec<u32>)> = log(app)[from..]
        .iter()
        .filter_map(|e| match e {
            LogEntry::Rubble {
                step,
                building,
                blocks,
            } if *step == at => Some((*building, blocks.clone())),
            _ => None,
        })
        .collect();
    if entries.is_empty() {
        return 0;
    }
    let world = app.world_mut();
    let roots: BTreeMap<u64, Entity> = world
        .query::<(Entity, &StableId, &BuildingDamage)>()
        .iter(world)
        .map(|(e, id, _)| (id.0, e))
        .collect();
    let children: BTreeMap<(Entity, u32), Transform> = world
        .query::<(&RubbleBlock, &Transform)>()
        .iter(world)
        .map(|(r, t)| ((r.building, r.block), *t))
        .collect();
    let sampled = world.resource::<Sampled>();
    let mut n = 0;
    for (building, blocks) in entries {
        let root = roots[&building];
        for block in blocks {
            n += 1;
            let native = sampled.poses.get(&(root, block));
            let child = children.get(&(root, block));
            let off = match (native, child) {
                (Some((_, a)), Some(b)) => Some((
                    a.translation.distance(b.translation),
                    a.rotation.angle_between(b.rotation),
                )),
                _ => None,
            };
            laws.check(off.is_some_and(|(d, r)| d <= POSE_M && r <= POSE_RAD), || {
                format!(
                    "{POSE_LAW}: building {building} block {block}: offset {off:?} (law {POSE_M} m, \
                     {POSE_RAD} rad), native {native:?}, rubble {child:?}"
                )
            });
            let body = native.map(|(e, _)| *e);
            laws.check(body.is_none_or(|e| !sampled.tied.contains(&e)), || {
                format!(
                    "{ANCHOR_LAW}: building {building} block {block}: merged while tied to the root"
                )
            });
        }
    }
    n
}

// ---- watch: rest merge until every untied body left ---------------------------------------------

/// What a rest watch saw.
#[derive(Debug, Default)]
pub struct WatchReport {
    pub steps: u64,
    pub merges: usize,
    pub merged_blocks: usize,
    pub killed: usize,
    pub poses_checked: usize,
    /// Live bodies tied to their building at the end.
    pub tied_left: usize,
    /// Whether every live body had slept `2 * rest_steps` with its building idle at some point.
    pub anchor_checked: bool,
    pub zone_low: f32,
    pub island_low: f32,
    pub rubble_low: f32,
}

/// Lowest world y of the corners of a box with `half` extents under `t`.
pub fn lowest(t: &Transform, half: Vec3) -> f32 {
    crate::model_c_gates::island::lowest(t, half)
}

/// Lowest corners of zone bodies, island blocks and rubble blocks of `root` over the ground square.
fn lows(app: &mut App, root: Entity, s: &Structure, half: f32) -> [f32; 3] {
    let on = |p: Vec3| p.x.abs() < half && p.z.abs() < half;
    let world = app.world_mut();
    let mut out = [f32::INFINITY; 3];
    for (z, t) in world.query::<(&ZoneBlock, &Transform)>().iter(world) {
        if z.building == root && on(t.translation) {
            out[0] = out[0].min(lowest(t, s.blocks()[z.block as usize].half_extents));
        }
    }
    let islands: BTreeMap<Entity, Transform> = world
        .query::<(Entity, &IslandRoot, &Transform)>()
        .iter(world)
        .filter(|(_, i, _)| i.building == root)
        .map(|(e, _, t)| (e, *t))
        .collect();
    for (b, c, t) in world
        .query::<(&IslandBlock, &ChildOf, &Transform)>()
        .iter(world)
    {
        if let Some(rt) = islands.get(&c.parent()) {
            let w = rt.mul_transform(*t);
            if on(w.translation) {
                out[1] = out[1].min(lowest(&w, s.blocks()[b.block as usize].half_extents));
            }
        }
    }
    for (b, t) in world.query::<(&RubbleBlock, &Transform)>().iter(world) {
        if b.building == root && on(t.translation) {
            out[2] = out[2].min(lowest(t, s.blocks()[b.block as usize].half_extents));
        }
    }
    out
}

/// Updates (k = 1, the sampler added) until every building of `roots` is idle with its zones armed,
/// no live body is untied and the anchor check ran (or no live body is left), or `cap` steps
/// passed. Checks every merge (`POSE_LAW`,
/// `ANCHOR_LAW`), tracks the lowest corners, and once every live body has slept
/// `2 * rest_steps` with its building idle, requires every untied one to be rubble already
/// (`ANCHOR_LAW`). `REST_LAW` is red when the cap ends the watch with an untied body left.
pub fn watch(
    app: &mut App,
    roots: &[(Entity, &Structure)],
    rest_steps: u64,
    cap: u64,
    laws: &mut Laws,
) -> WatchReport {
    let half = app
        .world()
        .resource::<game::city::City>()
        .layout
        .ground_size
        / 2.0;
    let mut report = WatchReport {
        zone_low: f32::INFINITY,
        island_low: f32::INFINITY,
        rubble_low: f32::INFINITY,
        ..default()
    };
    let start = steps(app);
    let mut asleep: BTreeMap<Entity, u64> = BTreeMap::new();
    loop {
        let from = log(app).len();
        app.update();
        report.poses_checked += check_merges(app, from, laws);
        let step = steps(app);
        let mut untied = 0;
        let mut all_rested = true;
        let mut any_live = false;
        let mut settled = true;
        for &(root, s) in roots {
            let l = lows(app, root, s, half);
            report.zone_low = report.zone_low.min(l[0]);
            report.island_low = report.island_low.min(l[1]);
            report.rubble_low = report.rubble_low.min(l[2]);
            let live = live_bodies(app, root);
            let tied = tied_now(app, root);
            any_live |= !live.is_empty();
            for &e in &live {
                let active = body_of(app, e).and_then(|id| {
                    let jolt = app.world().resource::<JoltWorld>();
                    jolt.body(id).ok().map(|b| b.is_active())
                });
                if active == Some(false) {
                    asleep.entry(e).or_insert(step);
                } else {
                    asleep.remove(&e);
                }
                all_rested &= asleep
                    .get(&e)
                    .is_some_and(|&since| since + 2 * rest_steps <= step);
                if !tied.contains(&e) {
                    untied += 1;
                }
            }
            let idle = damage(app, root).is_some_and(|d| {
                d.op.is_none()
                    && d.hits.is_empty()
                    && d.pending_islands.is_empty()
                    && d.withheld.is_empty()
                    && !d.zones.is_empty()
                    && d.zones
                        .iter()
                        .all(|z| z.armed_at.is_some() && z.push_until.is_none())
            });
            all_rested &= idle;
            settled &= idle;
        }
        if any_live && all_rested && !report.anchor_checked {
            report.anchor_checked = true;
            laws.check(untied == 0, || {
                format!(
                    "{ANCHOR_LAW}: {untied} live bodies untied from their building and asleep for \
                     {} steps, not rubble",
                    2 * rest_steps
                )
            });
        }
        report.steps = step - start;
        if settled && untied == 0 && (report.anchor_checked || !any_live) {
            break;
        }
        if report.steps >= cap {
            laws.check(false, || {
                format!("{REST_LAW}: {untied} untied live bodies after {cap} steps")
            });
            break;
        }
    }
    for &(root, _) in roots {
        let id = stable(app, root);
        report.tied_left += tied_now(app, root).len();
        report.killed += killed_blocks(app, id).len();
        report.merged_blocks += logged_rubble(app, id).len();
        report.merges += log(app)
            .iter()
            .filter(|e| matches!(e, LogEntry::Rubble { building, .. } if *building == id))
            .count();
    }
    report
}

// ---- city collapse hits --------------------------------------------------------------------------

/// One collapse hit of the city gates: a building hit on its axis at level 0 with radius = its
/// footprint radius + 0.5 m, and every building that hit reaches (the `enqueue_hits` rule).
#[derive(Clone, Debug)]
pub struct CityHit {
    pub target: u32,
    pub center: Vec3,
    pub radius: f32,
    /// Reached buildings with their oracle zone sizes over the intact structure, target included.
    pub reached: Vec<(u32, usize)>,
}

impl CityHit {
    /// All blocks the hit wakes by the oracle.
    pub fn total(&self) -> usize {
        self.reached.iter().map(|(_, n)| n).sum()
    }
    /// The blocks it wakes outside the target (dents that may stay welded to their building).
    pub fn dents(&self) -> usize {
        self.reached
            .iter()
            .filter(|(i, _)| *i != self.target)
            .map(|(_, n)| n)
            .sum()
    }
}

/// Seed-42 buildings of at least `min_floors` floors sorted by footprint radius then index, taken
/// greedily while the sets of buildings their collapse hits reach are pairwise disjoint.
pub fn disjoint_collapse_hits(structures: &[Structure], min_floors: u32) -> Vec<CityHit> {
    use crate::model_c_gates::island::{axis_point, reach};
    use crate::model_c_gates::zone::oracle_zone;
    let floors = |s: &Structure| s.blocks().iter().map(|b| b.level).max().unwrap_or(0) + 1;
    let mut tall: Vec<(f32, u32)> = (0u32..)
        .zip(structures)
        .filter(|(_, s)| floors(s) >= min_floors)
        .map(|(i, s)| (reach(s), i))
        .collect();
    tall.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let reaches: Vec<f32> = structures.iter().map(reach).collect();
    let mut taken: BTreeSet<u32> = BTreeSet::new();
    let mut out = Vec::new();
    for (r, i) in tall {
        let s = &structures[i as usize];
        let center = axis_point(s, 0);
        let radius = r + 0.5;
        let reached: Vec<u32> = (0u32..)
            .zip(structures)
            .filter(|(j, t)| {
                t.frame().translation.xz().distance(center.xz()) <= reaches[*j as usize] + radius
            })
            .map(|(j, _)| j)
            .collect();
        if reached.iter().any(|j| taken.contains(j)) {
            continue;
        }
        taken.extend(reached.iter().copied());
        let reached = reached
            .into_iter()
            .map(|j| {
                let t = &structures[j as usize];
                (
                    j,
                    oracle_zone(t, &t.intact_state(), center, radius)
                        .blocks
                        .len(),
                )
            })
            .collect();
        out.push(CityHit {
            target: i,
            center,
            radius,
            reached,
        });
    }
    out
}
