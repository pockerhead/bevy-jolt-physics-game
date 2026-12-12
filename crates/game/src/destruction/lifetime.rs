//! Lifetime of a damaged building's destruction bodies (zone and island bodies), applied every
//! tick before the caps are counted:
//! - **Kill plane**: a body whose centre falls `lifetime.kill_depth` m under the ground plane, or
//!   leaves the city ground square, is despawned with its welds; its blocks are `Gone`.
//! - **Rest merge**: with no op in flight and every zone armed and unpushed, each weld component
//!   of resting bodies that no live weld ties to the building's static root becomes collider
//!   children of the building's one static rubble compound (`RubbleRoot`, at the world origin,
//!   identity rotation), at the bodies' current poses.
//!   The bodies and their welds are despawned in the same flush; the plugin rebuilds the rubble
//!   one `Prepare` later. Its blocks are `Rubble`. A body rests once it has slept for
//!   `lifetime.rest_seconds`, or once its position stayed within `lifetime.still_m` of one anchor
//!   for `lifetime.still_seconds` (no-move rule): Jolt sleeps whole contact islands, so one body
//!   jittering in place keeps a pile awake, and the pose, not the velocity, says it does not move.
//!   The still clock restarts whenever the body gets `lifetime.still_creep_m` farther from its
//!   anchor than at the last restart: a still body that starts to move (pushed, or its support
//!   gone) waits `still_seconds` again, while a jitter inside a fixed envelope restarts it at most
//!   `still_m / still_creep_m` times per anchor. Model D holds the merge of a building while one of
//!   its parts turns on a hinge or a large part has not come to rest ([`part_moving`]): debris it
//!   would come down on stays dynamic.
//! - **Support** (model D, [`RubbleSupport`]): static rubble never moves, so a body merges by its
//!   rest only when it rests on something that never moves either: the ground, rubble, or a
//!   resting body of the same merge that does. A body that rests only on a building's compound,
//!   an island or other debris stays dynamic; it falls with its support when that goes (a later
//!   gravity decision, a hit, an island leaving), instead of hanging in the air as rubble. Model D
//!   runs the rule at most once per `rest_seconds` per building, over all its resting bodies at
//!   once, so a pile merges in one tick. Its debris budget asks the same rule before it merges
//!   (`stress::budget`).
//! - **Live zones** ([`crate::destruction::live_zone`]): a component with a body in a zone (next
//!   to the hero) does not merge; it is judged again at the next merge.
//!
//! Killed and merged blocks leave the building's structure state. The caps count live bodies
//! (`Live::of`): those left in `BuildingDamage::home` plus the ops in flight.

use super::damage::{Advance, BlockHome, Building, BuildingDamage, LogEntry, Op};
use super::stress::piles::SleptPiles;
use bevy::prelude::*;
use oxijolt_bevy::oxijolt::limits::MAX_SHAPE_EXTENT;
use oxijolt_bevy::{FixedChildPoses, Friction, RigidBody};
use std::collections::{BTreeMap, BTreeSet};
use structure::Structure;

pub use super::support::{Resting, RubbleSupport};

/// Margin of the rubble span under oxijolt's `MAX_SHAPE_EXTENT`, m. A law: it keeps the compound's
/// bounds (measured around its centre of mass) and child positions strictly inside the limit.
const SPAN_MARGIN: f32 = 1.0;

/// The static rubble compound of one building; its blocks are `RubbleBlock` children.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct RubbleRoot {
    pub building: Entity,
}

/// A block that came to rest and merged into its building's rubble compound.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct RubbleBlock {
    pub building: Entity,
    pub block: u32,
}

/// Live destruction bodies counted against the caps: zone bodies (and zones being detached), and
/// island bodies (and islands pending or being detached).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Live {
    pub zone_bodies: usize,
    pub islands: usize,
}

impl Live {
    /// The live bodies of one building. A `DropIslands` destination still waiting is counted here:
    /// its blocks get their `Island` home only at the commit.
    pub fn of(damage: &BuildingDamage) -> Self {
        let mut zone_bodies = 0;
        let mut islands = BTreeSet::new();
        for home in &damage.home {
            match *home {
                BlockHome::Zone(_) => zone_bodies += 1,
                BlockHome::Island(e) => {
                    islands.insert(e);
                }
                _ => {}
            }
        }
        let mut live = Self {
            zone_bodies,
            islands: islands.len() + damage.pending_islands.len(),
        };
        match &damage.op {
            Some(Op::Wake { blocks, .. }) => live.zone_bodies += blocks.len(),
            Some(Op::DropIslands { drops, done }) => live.islands += drops.len() - done.len(),
            None => {}
        }
        live
    }

    pub fn add(&mut self, other: Self) {
        self.zone_bodies += other.zone_bodies;
        self.islands += other.islands;
    }
}

/// The steps a body must sleep (or stay still) before it may merge: `rest_seconds` over the fixed
/// timestep, rounded up.
pub fn rest_steps(rest_seconds: f32, timestep: std::time::Duration) -> u64 {
    (f64::from(rest_seconds) / timestep.as_secs_f64()).ceil() as u64
}

/// The rest rule in steps: asleep for `asleep_steps`, or within `still_m` of its still anchor for
/// `still_steps` with no creep of `creep_m` in that time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rest {
    pub asleep_steps: u64,
    pub still_steps: u64,
    pub still_m: f32,
    pub creep_m: f32,
}

/// The still record of one body: its anchor, the step its still clock last (re)started at, and its
/// distance from the anchor at that restart.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Still {
    pub since: u64,
    pub anchor: Vec3,
    pub reach: f32,
}

/// Moves the still anchor of `body` to `at` (clock at `step`) when `at` lies farther than
/// `rest.still_m` from it; restarts the clock at `step` when `at` lies more than `rest.creep_m`
/// farther from the anchor than at the last restart.
pub fn track_still(damage: &mut BuildingDamage, body: Entity, step: u64, at: Vec3, rest: Rest) {
    track_still_in(&mut damage.still, body, step, at, rest);
}

/// [`track_still`] on a still record of its own (model D fragment pieces); returns the start of
/// the still clock.
pub fn track_still_in(
    still: &mut BTreeMap<Entity, Still>,
    body: Entity,
    step: u64,
    at: Vec3,
    rest: Rest,
) -> u64 {
    match still.get_mut(&body) {
        Some(s) if s.anchor.distance(at) <= rest.still_m => {
            let d = s.anchor.distance(at);
            if d > s.reach + rest.creep_m {
                s.since = step;
                s.reach = d;
            }
            s.since
        }
        _ => {
            still.insert(
                body,
                Still {
                    since: step,
                    anchor: at,
                    reach: 0.0,
                },
            );
            step
        }
    }
}

/// Whether `body` rests at `step`: asleep for `asleep_steps`, or still for `still_steps`.
pub fn rested(damage: &BuildingDamage, body: Entity, step: u64, rest: Rest) -> bool {
    let still = damage.still.get(&body).map(|s| s.since);
    rested_in(damage.rest.get(&body).copied(), still, step, rest)
}

/// [`rested`] on the starts of a body's clocks (model D fragment pieces): the step it fell asleep
/// at and the start of its still clock.
pub fn rested_in(asleep: Option<u64>, still: Option<u64>, step: u64, rest: Rest) -> bool {
    let since = |s: Option<u64>, n: u64| s.is_some_and(|s| s.saturating_add(n) <= step);
    since(asleep, rest.asleep_steps) || since(still, rest.still_steps)
}

/// Whether an island body of the building with more than `over` blocks has not come to rest
/// ([`rested`]): a part still falling, turning or sliding.
pub fn part_moving(damage: &BuildingDamage, step: u64, rest: Rest, over: usize) -> bool {
    bodies(damage).iter().any(|(e, blocks)| {
        blocks.len() > over
            && damage.home[blocks[0] as usize] == BlockHome::Island(*e)
            && !rested(damage, *e, step, rest)
    })
}

/// Every zone and island body of the building with its blocks (ascending), in the order of their
/// first block.
fn bodies(damage: &BuildingDamage) -> Vec<(Entity, Vec<u32>)> {
    let mut index: BTreeMap<Entity, usize> = BTreeMap::new();
    let mut out: Vec<(Entity, Vec<u32>)> = Vec::new();
    for (block, home) in (0u32..).zip(&damage.home) {
        if let BlockHome::Zone(e) | BlockHome::Island(e) = *home {
            let i = *index.entry(e).or_insert_with(|| {
                out.push((e, Vec::new()));
                out.len() - 1
            });
            out[i].1.push(block);
        }
    }
    out
}

/// No op in flight or pending, nothing withheld, every zone armed and no push running: the only
/// state in which bodies may leave for the rubble.
pub fn idle(damage: &BuildingDamage) -> bool {
    damage.op.is_none()
        && damage.pending_islands.is_empty()
        && damage.withheld.is_empty()
        && damage
            .zones
            .iter()
            .all(|z| z.armed_at.is_some() && z.push_until.is_none())
}

/// One weld component of destruction bodies: its bodies with their blocks, in the order of their
/// first block, and whether one of its welds names the building's static root.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeldComponent {
    pub bodies: Vec<(Entity, Vec<u32>)>,
    pub rooted: bool,
}

/// The weld components of the building's bodies over its live welds. The root and the ground end
/// welds but are never walked through; a weld to the ground does not mark a component.
pub fn weld_components(
    damage: &BuildingDamage,
    structure: &Structure,
    root: Entity,
    ground: Option<Entity>,
) -> Vec<WeldComponent> {
    let mut edges: BTreeMap<Entity, Vec<Entity>> = BTreeMap::new();
    let mut rooted: BTreeSet<Entity> = BTreeSet::new();
    for &bond in damage.welds.keys() {
        let Some((a, b)) = damage.weld_ends(structure, bond, root, ground) else {
            continue;
        };
        for (x, y) in [(a, b), (b, a)] {
            if y == root {
                rooted.insert(x);
            } else if x != root && Some(x) != ground && Some(y) != ground {
                edges.entry(x).or_default().push(y);
            }
        }
    }
    let all = bodies(damage);
    let blocks: BTreeMap<Entity, &Vec<u32>> = all.iter().map(|(e, b)| (*e, b)).collect();
    let mut seen: BTreeSet<Entity> = BTreeSet::new();
    let mut out = Vec::new();
    for (start, _) in &all {
        if !seen.insert(*start) {
            continue;
        }
        let mut members = vec![*start];
        let mut stack = vec![*start];
        while let Some(e) = stack.pop() {
            for &n in edges.get(&e).into_iter().flatten() {
                if blocks.contains_key(&n) && seen.insert(n) {
                    members.push(n);
                    stack.push(n);
                }
            }
        }
        members.sort_by_key(|e| blocks[e][0]);
        out.push(WeldComponent {
            rooted: members.iter().any(|e| rooted.contains(e)),
            bodies: members
                .into_iter()
                .map(|e| (e, blocks[&e].clone()))
                .collect(),
        });
    }
    out
}

/// The union of the rubble bounds with `add` if every axis span stays under
/// `MAX_SHAPE_EXTENT - SPAN_MARGIN` and every corner within it of the origin; `None` otherwise.
pub fn fit_span(rubble: Option<(Vec3, Vec3)>, add: (Vec3, Vec3)) -> Option<(Vec3, Vec3)> {
    let (min, max) = match rubble {
        Some((lo, hi)) => (lo.min(add.0), hi.max(add.1)),
        None => add,
    };
    let limit = MAX_SHAPE_EXTENT - SPAN_MARGIN;
    let fits = (max - min).max_element() < limit
        && min.abs().max_element() < limit
        && max.abs().max_element() < limit;
    fits.then_some((min, max))
}

/// The world pose of every block of one body: a zone body's own pose, or an island body's pose
/// applied to its block children's local poses (a detach keeps them). `None` while a pose is
/// missing.
pub(super) fn block_poses(
    ctx: &Advance,
    damage: &BuildingDamage,
    b: &Building,
    body: Entity,
    blocks: &[u32],
) -> Option<Vec<Transform>> {
    let pose = *ctx.transforms.get(body).ok()?;
    blocks
        .iter()
        .map(|&block| match damage.home[block as usize] {
            BlockHome::Zone(_) => Some(pose),
            BlockHome::Island(_) => {
                let child = b.compound.0[block as usize];
                ctx.transforms
                    .get(child)
                    .ok()
                    .map(|t| pose.mul_transform(*t))
            }
            BlockHome::Static | BlockHome::Rubble(_) | BlockHome::Gone => None,
        })
        .collect()
}

/// Applies the kill plane and the rest merge to one building (see the module docs); with `hold`
/// nothing merges this tick (the rest clocks run on); with `support` a resting component merges
/// only on the ground and rubble ([`RubbleSupport::grounded`]); a component with a member of a
/// slept pile or of a sleep request in flight (`slept`, model D) does not merge by its rest.
#[expect(
    clippy::too_many_arguments,
    reason = "the lifetime reads the building, the rest rule, the ground and model D's holds"
)]
pub(super) fn apply_lifetime(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    b: &Building,
    rest: Rest,
    ground_half: Option<f32>,
    keep_islands_over: Option<usize>,
    hold: bool,
    (support, slept): (Option<&RubbleSupport>, Option<&SleptPiles>),
) {
    let step = ctx.step.get();
    let all = bodies(damage);
    let live: BTreeSet<Entity> = all.iter().map(|(e, _)| *e).collect();
    damage.rest.retain(|e, _| live.contains(e));
    damage.still.retain(|e, _| live.contains(e));
    for (e, _) in &all {
        let asleep = ctx
            .bodies
            .body_of(*e)
            .and_then(|id| ctx.jolt.body(id).ok())
            .is_some_and(|body| !body.is_active());
        if asleep {
            damage.rest.entry(*e).or_insert(step);
        } else {
            damage.rest.remove(e);
        }
        if let Ok(t) = ctx.transforms.get(*e) {
            track_still(damage, *e, step, t.translation, rest);
        }
    }

    let depth = ctx.config.lifetime.kill_depth;
    let victims: Vec<(Entity, Vec<u32>)> = all
        .into_iter()
        .filter(|(e, blocks)| {
            if damage.held.contains(e) {
                return false;
            }
            let Some(poses) = block_poses(ctx, damage, b, *e, blocks) else {
                return false;
            };
            let centre = poses.iter().map(|t| t.translation).sum::<Vec3>() / poses.len() as f32;
            centre.y < -depth
                || ground_half.is_some_and(|h| centre.x.abs() > h || centre.z.abs() > h)
        })
        .collect();
    if !victims.is_empty() {
        let blocks = kill(ctx, damage, b, &victims);
        info!(
            "debris left the playable volume and was removed: building {}, {} blocks, {} so far",
            b.id, blocks, damage.killed
        );
    }

    if hold || !idle(damage) {
        return;
    }
    let mut take: Vec<Vec<(Entity, Vec<u32>)>> = Vec::new();
    for component in weld_components(damage, &b.structure, b.root, b.ground) {
        let resting = component
            .bodies
            .iter()
            .all(|(e, _)| rested(damage, *e, step, rest));
        if component.rooted || !resting {
            continue;
        }
        // Taking a slept pile's member would wake the pile (`stress::piles`).
        if slept.is_some_and(|s| component.bodies.iter().any(|(e, _)| s.holds(*e))) {
            continue;
        }
        // Model D keeps large islands as (sleeping) bodies: they stay breakable by hits and by
        // what lands on them; only small debris becomes static rubble.
        let large_island = keep_islands_over.is_some_and(|n| {
            component.bodies.iter().any(|(e, blocks)| {
                blocks.len() > n
                    && blocks
                        .first()
                        .is_some_and(|&bl| damage.home[bl as usize] == BlockHome::Island(*e))
            })
        });
        if large_island {
            continue;
        }
        take.push(component.bodies);
    }
    // Debris next to the hero stays dynamic (`live_zone`).
    take.retain(|bodies| {
        !ctx.live_zones
            .hold(&resting_of(ctx, damage, b, bodies).boxes)
    });
    if let Some(support) = support {
        let resting: Vec<Resting> = take
            .iter()
            .map(|bodies| resting_of(ctx, damage, b, bodies))
            .collect();
        let grounded = support.grounded(&ctx.jolt, ctx.ground.single().ok(), &resting);
        take = take
            .into_iter()
            .zip(grounded)
            .filter_map(|(bodies, g)| g.then_some(bodies))
            .collect();
    }
    for bodies in take {
        merge(ctx, damage, b, &bodies);
    }
}

/// Removes `bodies` for good: their blocks are `Gone` (`LogEntry::Killed`, counted in
/// `BuildingDamage::killed`). Returns how many blocks went.
pub(super) fn kill(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    b: &Building,
    bodies: &[(Entity, Vec<u32>)],
) -> usize {
    let mut blocks: Vec<u32> = bodies.iter().flat_map(|(_, bl)| bl.clone()).collect();
    blocks.sort_unstable();
    remove_bodies(ctx, damage, b, bodies, BlockHome::Gone);
    damage.killed += blocks.len() as u64;
    let n = blocks.len();
    ctx.log.0.push(LogEntry::Killed {
        step: ctx.step.get(),
        building: b.id,
        blocks,
    });
    n
}

/// The boxes of the blocks of `bodies` at their current poses (none while a pose is missing).
pub(super) fn resting_of(
    ctx: &Advance,
    damage: &BuildingDamage,
    b: &Building,
    bodies: &[(Entity, Vec<u32>)],
) -> Resting {
    let mut boxes = Vec::new();
    for (e, blocks) in bodies {
        let poses = block_poses(ctx, damage, b, *e, blocks).unwrap_or_default();
        let half = |&block: &u32| b.structure.blocks()[block as usize].half_extents;
        boxes.extend(blocks.iter().map(half).zip(poses));
    }
    Resting {
        boxes,
        own: bodies.iter().map(|(e, _)| *e).collect(),
    }
}

/// Moves the blocks of `bodies` into the building's rubble compound at their current poses, unless
/// the rubble would outgrow oxijolt's shape extent (then they stay dynamic, warned once).
pub(super) fn merge(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    b: &Building,
    bodies: &[(Entity, Vec<u32>)],
) {
    let structure = &*b.structure;
    let mut children: Vec<(u32, Transform)> = Vec::new();
    for (e, blocks) in bodies {
        let Some(poses) = block_poses(ctx, damage, b, *e, blocks) else {
            return;
        };
        children.extend(blocks.iter().copied().zip(poses));
    }
    children.sort_by_key(|(block, _)| *block);
    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for (block, pose) in &children {
        let r = structure.blocks()[*block as usize].half_extents.length();
        lo = lo.min(pose.translation - Vec3::splat(r));
        hi = hi.max(pose.translation + Vec3::splat(r));
    }
    let Some(bounds) = fit_span(damage.rubble_bounds, (lo, hi)) else {
        if !std::mem::replace(&mut damage.rubble_full, true) {
            warn!(
                "rubble of building {} is full (span would reach MAX_SHAPE_EXTENT {MAX_SHAPE_EXTENT} \
                 m): resting debris stays dynamic",
                b.id
            );
        }
        return;
    };
    damage.rubble_bounds = Some(bounds);
    let root = rubble_root(ctx, damage, b);
    remove_bodies(ctx, damage, b, bodies, BlockHome::Rubble(root));
    let building = b.root;
    let spawned: Vec<_> = children
        .iter()
        .map(|&(block, pose)| {
            (
                RubbleBlock { building, block },
                ctx.shapes
                    .cuboid(structure.blocks()[block as usize].half_extents),
                pose,
                ChildOf(root),
            )
        })
        .collect();
    // Checked at apply time: a child of a root despawned earlier in the flush would be an orphan.
    ctx.commands.queue(move |world: &mut World| {
        if world.get_entity(root).is_ok() {
            world.spawn_batch(spawned);
        }
    });
    ctx.log.0.push(LogEntry::Rubble {
        step: ctx.step.get(),
        building: b.id,
        blocks: children.iter().map(|(block, _)| *block).collect(),
    });
}

/// The building's static rubble compound, spawned on first use.
pub(super) fn rubble_root(ctx: &mut Advance, damage: &mut BuildingDamage, b: &Building) -> Entity {
    if let Some(root) = damage.rubble {
        return root;
    }
    let friction = ctx.setup.structure.materials.concrete.friction;
    let root = ctx
        .commands
        // Children are never moved in place; moving one needs `FixedChildPoses` re-inserted.
        .spawn((
            RubbleRoot { building: b.root },
            RigidBody::Static,
            Friction(friction),
            FixedChildPoses,
            Transform::IDENTITY,
        ))
        .id();
    damage.rubble = Some(root);
    root
}

/// Despawns `bodies` and every weld (live or withheld) that touches one, and moves their blocks
/// `to` their new home, out of the building's structure state.
fn remove_bodies(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    b: &Building,
    bodies: &[(Entity, Vec<u32>)],
    to: BlockHome,
) {
    let structure = &*b.structure;
    let gone: BTreeSet<Entity> = bodies.iter().map(|(e, _)| *e).collect();
    let touches = |damage: &BuildingDamage, bond: u32| {
        damage
            .weld_ends(structure, bond, b.root, b.ground)
            .is_some_and(|(x, y)| gone.contains(&x) || gone.contains(&y))
    };
    let welds: Vec<(u32, Entity)> = damage
        .welds
        .iter()
        .filter(|&(&bond, _)| touches(damage, bond))
        .map(|(&bond, &weld)| (bond, weld))
        .collect();
    let withheld: Vec<u32> = damage
        .withheld
        .keys()
        .copied()
        .filter(|&bond| touches(damage, bond))
        .collect();
    for (bond, weld) in welds {
        ctx.commands.entity(weld).try_despawn();
        damage.welds.remove(&bond);
        damage.armed.remove(&bond);
    }
    for bond in withheld {
        damage.withheld.remove(&bond);
    }
    for (e, blocks) in bodies {
        for &block in blocks {
            damage.home[block as usize] = to;
            damage.state.remove_block(structure, block);
        }
        damage.rest.remove(e);
        damage.still.remove(e);
        damage.held.remove(e);
        for zone in &mut damage.zones {
            zone.pushed.remove(e);
        }
        // An island body takes its block children with it.
        ctx.commands.entity(*e).try_despawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::shipped_text;
    use crate::destruction::damage::{Hit, HitSource, IslandDrop, Zone};
    use crate::proving_ground::building::tower_building;
    use bevy::prelude::Vec2;
    use std::time::Duration;
    use structure::{BondEnd, StructureConfig};

    fn tower() -> Structure {
        let cfg = StructureConfig::from_ron_str(&shipped_text("world/structure.ron")).unwrap();
        let b = tower_building(
            3,
            (1, 1),
            3.6,
            0.0,
            cfg.bay_span,
            cfg.column.width,
            Vec2::ZERO,
        );
        structure::generate(&b, &cfg).unwrap()
    }

    fn entity(n: u32) -> Entity {
        Entity::from_raw_u32(n).unwrap()
    }

    fn hit() -> Hit {
        Hit {
            center: Vec3::ZERO,
            direction: Vec3::X,
            radius: 1.0,
            source: HitSource::Debug,
            block: None,
        }
    }

    /// A ground-welded body, a welded pair and a root-welded body over distinct blocks.
    #[test]
    fn components_split_by_root_welds_only() {
        let s = tower();
        let (root, ground) = (entity(1), entity(2));
        let mut d = BuildingDamage::new(&s);
        let bonds = s.bonds();
        let (g_bond, g) = (0u32..)
            .zip(bonds)
            .find(|(_, b)| b.b == BondEnd::Ground)
            .map(|(i, b)| (i, b.a))
            .unwrap();
        let block_pair = |taken: &[u32]| {
            (0u32..)
                .zip(bonds)
                .find_map(|(i, b)| match b.b {
                    BondEnd::Block(y) if !taken.contains(&b.a) && !taken.contains(&y) => {
                        Some((i, b.a, y))
                    }
                    _ => None,
                })
                .unwrap()
        };
        let (pair_bond, a, b) = block_pair(&[g]);
        let (root_bond, r, _static_end) = block_pair(&[g, a, b]);
        d.home[g as usize] = BlockHome::Zone(entity(10));
        d.home[a as usize] = BlockHome::Zone(entity(11));
        d.home[b as usize] = BlockHome::Zone(entity(12));
        d.home[r as usize] = BlockHome::Zone(entity(13));
        for (bond, weld) in [(g_bond, 20), (pair_bond, 21), (root_bond, 22)] {
            d.welds.insert(bond, entity(weld));
        }
        let components = weld_components(&d, &s, root, Some(ground));
        assert_eq!(components.len(), 3, "{components:?}");
        let firsts: Vec<u32> = components.iter().map(|c| c.bodies[0].1[0]).collect();
        assert!(
            firsts.windows(2).all(|w| w[0] < w[1]),
            "block order: {firsts:?}"
        );
        let find = |e: Entity| {
            components
                .iter()
                .find(|c| c.bodies.iter().any(|(x, _)| *x == e))
                .unwrap()
        };
        assert!(!find(entity(10)).rooted, "a ground weld does not root");
        assert_eq!(find(entity(10)).bodies.len(), 1);
        assert!(!find(entity(11)).rooted);
        assert_eq!(
            find(entity(11)),
            find(entity(12)),
            "welded pair is one component"
        );
        assert!(find(entity(13)).rooted, "root-welded body");
    }

    #[test]
    fn idle_needs_every_condition() {
        let s = tower();
        let base = || {
            let mut d = BuildingDamage::new(&s);
            d.zones.push(Zone {
                blocks: vec![0],
                hit: hit(),
                armed_at: Some(1),
                push_until: None,
                pushed: BTreeSet::new(),
            });
            d
        };
        assert!(idle(&base()));
        type Edit = Box<dyn Fn(&mut BuildingDamage)>;
        let edits: Vec<(&str, Edit)> = vec![
            (
                "op",
                Box::new(|d| {
                    d.op = Some(Op::Wake {
                        dest: entity(5),
                        blocks: vec![1],
                        hit: hit(),
                    })
                }),
            ),
            (
                "pending",
                Box::new(|d| d.pending_islands.push_back(vec![1])),
            ),
            ("withheld", Box::new(|d| _ = d.withheld.insert(0, false))),
            ("unarmed", Box::new(|d| d.zones[0].armed_at = None)),
            ("pushed", Box::new(|d| d.zones[0].push_until = Some(9))),
        ];
        for (name, edit) in edits {
            let mut d = base();
            edit(&mut d);
            assert!(!idle(&d), "{name}");
        }
    }

    #[test]
    fn span_guard_keeps_a_far_block_out() {
        let near = (Vec3::splat(-1.0), Vec3::splat(1.0));
        let fitted = fit_span(None, near).unwrap();
        assert_eq!(fitted, near);
        let far = (Vec3::new(1300.0, 0.0, 0.0), Vec3::new(1302.0, 1.0, 1.0));
        let west = Some((Vec3::new(-700.0, 0.0, 0.0), Vec3::new(-690.0, 1.0, 1.0)));
        assert!(fit_span(west, far).is_none(), "span 2002 m");
        assert!(
            fit_span(
                None,
                (Vec3::new(1999.5, 0.0, 0.0), Vec3::new(2000.5, 1.0, 1.0))
            )
            .is_none(),
            "a corner past the extent"
        );
        assert!(fit_span(Some(near), (Vec3::new(500.0, 0.0, 0.0), Vec3::splat(501.0))).is_some());
    }

    #[test]
    fn live_counts_homes_and_ops() {
        let s = tower();
        let mut d = BuildingDamage::new(&s);
        d.home[0] = BlockHome::Zone(entity(10));
        d.home[1] = BlockHome::Zone(entity(11));
        d.home[2] = BlockHome::Island(entity(12));
        d.home[3] = BlockHome::Island(entity(12));
        d.home[4] = BlockHome::Rubble(entity(13));
        d.home[5] = BlockHome::Gone;
        d.pending_islands.push_back(vec![6]);
        let drop = |dest: u32, blocks: Vec<u32>| IslandDrop {
            dest: entity(dest),
            blocks,
            mass_sum: 1.0,
        };
        d.op = Some(Op::DropIslands {
            drops: vec![drop(14, vec![7, 8]), drop(16, vec![10]), drop(17, vec![11])],
            done: BTreeSet::from([entity(17)]),
        });
        assert_eq!(
            Live::of(&d),
            Live {
                zone_bodies: 2,
                islands: 4
            }
        );
        d.op = Some(Op::Wake {
            dest: entity(15),
            blocks: vec![7, 8, 9],
            hit: hit(),
        });
        assert_eq!(
            Live::of(&d),
            Live {
                zone_bodies: 5,
                islands: 2
            }
        );
    }

    const REST: Rest = Rest {
        asleep_steps: 128,
        still_steps: 256,
        still_m: 0.01,
        creep_m: 0.0025,
    };

    fn still(d: &BuildingDamage, body: Entity) -> (u64, Vec3) {
        let s = d.still[&body];
        (s.since, s.anchor)
    }

    #[test]
    fn rested_by_sleep_or_by_staying_still() {
        let s = tower();
        let body = entity(10);
        let rest = REST;
        let mut d = BuildingDamage::new(&s);
        assert!(!rested(&d, body, 1000, rest), "no record");
        // Awake, within creep_m of its anchor: rested once still_steps passed.
        let at = Vec3::new(1.0, 2.0, 3.0);
        track_still(&mut d, body, 100, at, rest);
        track_still(&mut d, body, 200, at + Vec3::X * 0.002, rest);
        assert_eq!(still(&d, body), (100, at), "within: anchor and clock kept");
        assert!(!rested(&d, body, 355, rest));
        assert!(rested(&d, body, 356, rest));
        // Outside still_m: the anchor resets, not rested.
        track_still(&mut d, body, 357, at + Vec3::X * 0.02, rest);
        assert_eq!(still(&d, body), (357, at + Vec3::X * 0.02), "anchor reset");
        assert!(!rested(&d, body, 400, rest));
        // Asleep long enough rests whatever the anchor says.
        d.rest.insert(body, 200);
        assert!(!rested(&d, body, 327, rest));
        assert!(rested(&d, body, 328, rest));
    }

    /// A body still for longer than `still_steps` that starts to creep (0.6 mm per step, under
    /// `still_m` in total) is not rested until it has been still for `still_steps` again; a jitter
    /// of +-1.5 mm restarts the clock once and then keeps it.
    #[test]
    fn a_creeping_body_waits_still_steps_again() {
        let s = tower();
        let rest = REST;
        let mut d = BuildingDamage::new(&s);
        let (creeper, jitterer) = (entity(10), entity(11));
        let at = Vec3::new(1.0, 2.0, 3.0);
        for step in 100..=400 {
            track_still(&mut d, creeper, step, at, rest);
            let swing = if step % 2 == 0 { 0.0015 } else { -0.0015 };
            track_still(&mut d, jitterer, step, at + Vec3::Z * swing, rest);
        }
        assert!(rested(&d, creeper, 400, rest) && rested(&d, jitterer, 400, rest));
        // 3 mm in five steps: 2.4 mm at step 404, past creep_m at step 405.
        for i in 1..=5u64 {
            track_still(
                &mut d,
                creeper,
                400 + i,
                at + Vec3::X * 0.0006 * i as f32,
                rest,
            );
        }
        let moved = at + Vec3::X * 0.003;
        assert_eq!(
            still(&d, creeper),
            (405, at),
            "clock restarted, anchor kept"
        );
        assert!(
            !rested(&d, creeper, 405, rest),
            "a creeping body is not rested"
        );
        for step in 406..=700 {
            track_still(&mut d, creeper, step, moved, rest);
        }
        assert!(!rested(&d, creeper, 660, rest));
        assert!(
            rested(&d, creeper, 661, rest),
            "still again for still_steps"
        );
        // The jitter spans its 3 mm envelope at step 101 (one restart), then keeps the clock.
        assert_eq!(
            still(&d, jitterer).0,
            101,
            "the jitter restarted the clock once"
        );
    }

    #[test]
    fn rest_steps_round_up_and_never_overflow() {
        let tick = Duration::from_secs_f64(1.0 / 64.0);
        assert_eq!(rest_steps(2.0, tick), 128);
        assert_eq!(rest_steps(0.01, tick), 1);
        assert_eq!(rest_steps(1e9, tick), 64_000_000_000);
    }
}
