//! Model D detaches: one op per building per tick carries every part a separation lets go, so the
//! plugin runs them in one `Prepare` with one rebuild of the compound (a command accepted while a
//! batch is built waits for the next). Ungrounded islands leave as dynamic compound bodies
//! (`DetachIsland { Dynamic }`, mass clamped at `MAX_MASS`, no `GravityScale`: no welds hold
//! anything in model D); fragment blocks leave by `DetachIsland { Static }` into one destination
//! that is despawned at its commit, when their pieces get their bodies. Each part commits or fails
//! alone; a failed part's blocks are static and visible again.
//!
//! The same ops split an island body (`parent`): its leaving parts go by the same commands from the
//! moving island (the plugin gives a new island body the island's velocity at its centre of mass);
//! a fragment block is hidden at the decision, and at the commit its pieces are posed where the
//! island let it go, moved one step along the island's velocity at their centre, and launched with
//! that velocity plus their own. The island's `Mass` follows the blocks it keeps. A failed part
//! stays in the island, shown again.
//!
//! A fragment op carries the punch-through velocities of the bodies whose contacts broke its blocks
//! (`contacts`): they are set at its commit, when the blocks have left the body they belonged to.
//! Every island and piece a separation lets go carries `BlowDebris`: the impactors whose blows
//! broke the bonds of that separation (the hero's character passes through its own for a while).

use super::fragments::{
    FragmentBlock, FragmentDestination, PendingPiece, give_bodies, spawn_pieces,
};
use super::hinge::{self, HingePlan};
use super::impacts::Body;
use super::{BuildingStress, Leaving, StressStats};
use crate::destruction::damage::{Advance, BlockHome, Building, BuildingDamage, LogEntry};
use crate::destruction::islands::{IslandBlock, IslandRoot, island_mass};
use bevy::prelude::*;
use oxijolt_bevy::oxijolt::limits::{MAX_MASS, MIN_MASS};
use oxijolt_bevy::{
    AngularVelocity, CollisionEventsEnabled, CollisionLayer, DetachError, DetachIsland,
    FixedChildPoses, Friction, LinearVelocity, Mass, RigidBody,
};
use std::collections::BTreeMap;
use structure::Frame;

/// An island or a fragment piece let go by a separation whose bonds the blows of `impactors` broke
/// (the impact solve's carry per impactor, ascending), with its key: the building's `StableId`, the
/// step of the separation, the block (an island's smallest) and the piece (`None` for an island).
/// Spawned with the part. The step keeps the key unique: an island split off a moving island may
/// hold the block that keyed its parent, but parts of one step hold distinct blocks.
#[derive(Component, Clone, Debug, PartialEq, Eq)]
pub struct BlowDebris {
    pub impactors: Vec<Entity>,
    pub key: DebrisKey,
}

/// The key of a `BlowDebris` part: building `StableId`, separation step, block, piece.
pub type DebrisKey = (u64, u64, u32, Option<u32>);

/// One island of a detach: its blocks (total structure mass `mass_sum`, kg), its destination, the
/// island body it leaves (`None`: the static compound) and its hinge to the stump, if any.
#[derive(Clone, Debug, PartialEq)]
pub struct IslandOp {
    pub parent: Option<Entity>,
    pub dest: Entity,
    pub blocks: Vec<u32>,
    pub mass_sum: f64,
    pub hinge: Option<HingePlan>,
    pub done: bool,
}

/// The fragment blocks of a detach, their destination, the pieces waiting for their bodies, the
/// island body they leave (`None`: the static compound) and the punch-through velocities set at
/// the commit (by body, ascending).
#[derive(Clone, Debug, PartialEq)]
pub struct FragmentOp {
    pub parent: Option<Entity>,
    pub dest: Entity,
    pub blocks: Vec<u32>,
    pub pieces: BTreeMap<u32, Vec<PendingPiece>>,
    pub punches: Vec<(Entity, Vec3)>,
    pub done: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct DetachOp {
    pub islands: Vec<IslandOp>,
    pub fragments: Option<FragmentOp>,
}

impl DetachOp {
    fn done(&self) -> bool {
        self.islands.iter().all(|i| i.done) && self.fragments.as_ref().is_none_or(|f| f.done)
    }
}

/// Queues the detach of `islands` (with their `hinges`, by index; missing ones are `None`) and of
/// the `fragments` blocks (ascending) out of `body` in one op; from the static compound their nodes
/// leave the gravity graph at its next epoch. `punches` go with the fragments (dropped without
/// any).
#[expect(
    clippy::too_many_arguments,
    reason = "the separation reads the building, the body it splits, its parts and the fragment rule"
)]
pub(super) fn queue_separation(
    ctx: &mut Advance,
    stress: &mut BuildingStress,
    stats: &mut StressStats,
    b: &Building,
    body: Body,
    islands: Vec<Vec<u32>>,
    hinges: Vec<Option<HingePlan>>,
    fragments: Vec<FragmentBlock>,
    punches: Vec<(Entity, Option<Vec3>)>,
    cfg: &stress::FragmentConfig,
) {
    let parent = body.island;
    let impactors: Vec<Entity> = punches.iter().map(|&(e, _)| e).collect();
    let punches: Vec<(Entity, Vec3)> = punches
        .into_iter()
        .filter_map(|(e, v)| Some((e, v?)))
        .collect();
    let step = ctx.step.get();
    let blown = |(building, block, piece)| BlowDebris {
        impactors: impactors.clone(),
        key: (building, step, block, piece),
    };
    let mut op = DetachOp::default();
    let friction = ctx.setup.structure.materials.concrete.friction;
    for (i, blocks) in islands.iter().enumerate() {
        let (mass_sum, mass) = island_mass(&b.structure, blocks);
        // Children are never moved in place; moving one needs `FixedChildPoses` re-inserted.
        // `CollisionEventsEnabled`: an island's landing is an impact.
        let dest = ctx
            .commands
            .spawn((
                IslandRoot { building: b.root },
                Mass(mass),
                Friction(friction),
                FixedChildPoses,
                CollisionEventsEnabled,
            ))
            .id();
        if !impactors.is_empty() {
            let first = blocks.iter().copied().min().unwrap_or_default();
            ctx.commands.entity(dest).insert(blown((b.id, first, None)));
        }
        let children = blocks.iter().map(|&i| b.compound.0[i as usize]).collect();
        ctx.commands.entity(dest).queue(DetachIsland {
            children,
            motion: RigidBody::Dynamic,
        });
        for &block in blocks {
            stress.leaving.insert(
                block,
                Leaving {
                    dest,
                    as_fragments: false,
                },
            );
            if parent.is_none() {
                stress.gravity.remove_block(block);
            }
        }
        op.islands.push(IslandOp {
            parent,
            dest,
            blocks: blocks.clone(),
            mass_sum,
            hinge: hinges.get(i).cloned().flatten(),
            done: false,
        });
    }
    if !fragments.is_empty() {
        let dest = ctx
            .commands
            .spawn((
                FragmentDestination { building: b.root },
                CollisionLayer(crate::layers::BUILDING),
            ))
            .id();
        let children = fragments
            .iter()
            .map(|f| b.compound.0[f.block as usize])
            .collect();
        ctx.commands.entity(dest).queue(DetachIsland {
            children,
            motion: RigidBody::Static,
        });
        let mut pieces = BTreeMap::new();
        let gap = ctx.setup.structure.gap;
        for &f in &fragments {
            let block = f.block;
            let spawned = spawn_pieces(
                &mut ctx.commands,
                b.root,
                b.id,
                stress.hit_ordinal,
                &b.structure,
                body.frame,
                f,
                cfg,
                gap,
                ctx.library.as_deref(),
            );
            if !impactors.is_empty() {
                for (piece, p) in (0u32..).zip(&spawned) {
                    ctx.commands
                        .entity(p.entity)
                        .insert(blown((b.id, block, Some(piece))));
                }
            }
            stress
                .fragments
                .insert(block, spawned.iter().map(|p| p.entity).collect());
            pieces.insert(block, spawned);
            stress.leaving.insert(
                block,
                Leaving {
                    dest,
                    as_fragments: true,
                },
            );
            match parent {
                None => stress.gravity.remove_block(block),
                // The island block is hidden while its pieces show (the static mask does this for
                // the compound).
                Some(_) => {
                    ctx.commands
                        .entity(b.compound.0[block as usize])
                        .try_insert(Visibility::Hidden);
                }
            }
        }
        op.fragments = Some(FragmentOp {
            parent,
            dest,
            blocks: fragments.iter().map(|f| f.block).collect(),
            pieces,
            punches,
            done: false,
        });
    }
    stats.detaches_queued += islands.len() as u64 + u64::from(op.fragments.is_some());
    ctx.log.0.push(LogEntry::Separated {
        step: ctx.step.get(),
        building: b.id,
        island: parent,
        islands,
        fragments: fragments.iter().map(|f| f.block).collect(),
    });
    stress.detaches.push(op);
}

/// The failures first, then the commits of every op in flight, in op order; an op leaves once
/// every part has an outcome. A failure reverts its blocks and restarts the gravity solve cold on
/// the graph of the current state (re-added blocks break the argument that makes a warm start
/// sound after removals).
pub fn settle_detaches(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    stress: &mut BuildingStress,
    stats: &mut StressStats,
    b: &Building,
    failures: &BTreeMap<Entity, DetachError>,
) {
    let mut ops = std::mem::take(&mut stress.detaches);
    for op in &mut ops {
        for island in op.islands.iter_mut().filter(|i| !i.done) {
            if let Some(error) = failures.get(&island.dest) {
                fail(
                    ctx,
                    stress,
                    stats,
                    b,
                    island.parent,
                    island.dest,
                    &island.blocks,
                    error,
                );
                island.done = true;
            }
        }
        if let Some(f) = op.fragments.as_mut().filter(|f| !f.done)
            && let Some(error) = failures.get(&f.dest)
        {
            for pieces in f.pieces.values() {
                for piece in pieces {
                    ctx.commands.entity(piece.entity).try_despawn();
                }
            }
            for block in &f.blocks {
                // Only uncommitted blocks: their pieces are not live (`PieceRest::live`).
                debug_assert!(!stress.fragmented.contains(block));
                stress.fragments.remove(block);
                if f.parent.is_some() {
                    ctx.commands
                        .entity(b.compound.0[*block as usize])
                        .try_insert(Visibility::Inherited);
                }
            }
            fail(ctx, stress, stats, b, f.parent, f.dest, &f.blocks, error);
            f.done = true;
        }
        for island in op.islands.iter_mut().filter(|i| !i.done) {
            if ctx.bodies.body_of(island.dest).is_some() {
                commit_island(ctx, damage, stress, b, island);
                stats.detaches_committed += 1;
                island.done = true;
            }
        }
        if let Some(f) = op.fragments.as_mut().filter(|f| !f.done)
            && ctx.bodies.body_of(f.dest).is_some()
        {
            commit_fragments(ctx, damage, stress, b, f);
            stats.detaches_committed += 1;
            f.done = true;
        }
    }
    ops.retain(|op| !op.done());
    stress.detaches = ops;
}

#[expect(
    clippy::too_many_arguments,
    reason = "a failure reverts the part's blocks in the building's state"
)]
fn fail(
    ctx: &mut Advance,
    stress: &mut BuildingStress,
    stats: &mut StressStats,
    b: &Building,
    parent: Option<Entity>,
    dest: Entity,
    blocks: &[u32],
    error: &DetachError,
) {
    let step = ctx.step.get();
    ctx.log.0.push(LogEntry::Failed {
        step,
        building: b.id,
        error: error.clone(),
    });
    ctx.commands.entity(dest).try_despawn();
    for block in blocks {
        stress.leaving.remove(block);
    }
    let mut reverted = blocks.to_vec();
    reverted.sort_unstable();
    warn!(
        "building {}: detach of {} blocks failed ({error:?}); they stay in their body until its next break",
        b.id,
        blocks.len()
    );
    ctx.log.0.push(LogEntry::Reverted {
        step,
        building: b.id,
        blocks: reverted,
    });
    stats.detaches_failed += 1;
    match parent {
        None => stress.gravity.request_rebuild(),
        // Retried at the island's next separation.
        Some(island) => {
            stress.split_retry.insert(island);
        }
    }
}

/// The island left the compound as the body `island.dest`: its blocks move home and are marked,
/// and the commit is logged. The visual mask follows in the same tick (`advance`).
pub fn commit_island(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    stress: &mut BuildingStress,
    b: &Building,
    island: &IslandOp,
) {
    for &block in &island.blocks {
        damage.home[block as usize] = BlockHome::Island(island.dest);
        stress.leaving.remove(&block);
        ctx.commands
            .entity(b.compound.0[block as usize])
            .try_insert(IslandBlock {
                building: b.root,
                block,
            });
    }
    stress.islands_mass.insert(island.dest, island.mass_sum);
    if let Some(parent) = island.parent {
        lose_mass(ctx, stress, parent, island.mass_sum);
    }
    if let Some(plan) = island.hinge.clone() {
        hinge::form(ctx, stress, b, island.dest, island.blocks[0], plan);
    }
    let mass = island.mass_sum.min(f64::from(MAX_MASS)) as f32;
    ctx.log.0.push(LogEntry::Island {
        step: ctx.step.get(),
        building: b.id,
        blocks: island.blocks.clone(),
        mass_sum: island.mass_sum,
        mass,
        clamped: island.mass_sum > f64::from(MAX_MASS),
    });
}

/// The fragment blocks left the compound: the destination goes with their moved children, and
/// their pieces get bodies in the same flush.
pub fn commit_fragments(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    stress: &mut BuildingStress,
    b: &Building,
    f: &FragmentOp,
) {
    ctx.commands.entity(f.dest).try_despawn();
    for &(body, velocity) in &f.punches {
        ctx.commands
            .entity(body)
            .try_insert(LinearVelocity(velocity));
    }
    let step = ctx.step.get();
    let moved: BTreeMap<u32, Vec<PendingPiece>> = match f.parent {
        None => BTreeMap::new(),
        Some(parent) => {
            let mass: f64 = f
                .blocks
                .iter()
                .map(|&block| f64::from(b.structure.blocks()[block as usize].mass))
                .sum();
            lose_mass(ctx, stress, parent, mass);
            follow_island(ctx, f, parent)
        }
    };
    for &block in &f.blocks {
        damage.home[block as usize] = BlockHome::Gone;
        stress.leaving.remove(&block);
        stress.fragmented.insert(block);
        let pieces = moved
            .get(&block)
            .or_else(|| f.pieces.get(&block))
            .map(Vec::as_slice)
            .unwrap_or_default();
        for piece in pieces {
            stress.piece_rest.commit(piece.entity, step);
        }
        give_bodies(
            &mut ctx.commands,
            &mut ctx.shapes,
            ctx.library.as_deref(),
            &ctx.setup.structure.materials,
            &b.structure,
            block,
            pieces,
        );
        ctx.log.0.push(LogEntry::Fragmented {
            step,
            building: b.id,
            block,
            pieces: pieces.len() as u32,
        });
    }
}

/// The island `parent` lost blocks of structure mass `mass` (kg): its mass record and its `Mass`.
fn lose_mass(ctx: &mut Advance, stress: &mut BuildingStress, parent: Entity, mass: f64) {
    let Some(sum) = stress.islands_mass.get_mut(&parent) else {
        return;
    };
    *sum -= mass;
    let clamped = sum.clamp(f64::from(MIN_MASS), f64::from(MAX_MASS)) as f32;
    ctx.commands.entity(parent).try_insert(Mass(clamped));
}

/// The pieces of a fragment op that left the island `parent`, posed where the island let their
/// blocks go (the static destination's pose), moved one step along the island's velocity at
/// their centre (the island stepped once since), and launched with that velocity plus their own.
/// They also take the island's spin.
fn follow_island(
    ctx: &mut Advance,
    f: &FragmentOp,
    parent: Entity,
) -> BTreeMap<u32, Vec<PendingPiece>> {
    let pose = ctx
        .transforms
        .get(f.dest)
        .or_else(|_| ctx.transforms.get(parent))
        .ok()
        .copied();
    let Some(pose) = pose else {
        return f.pieces.clone();
    };
    let frame = Frame {
        translation: pose.translation,
        rotation: pose.rotation,
    };
    let (linear, angular, centre) = ctx
        .bodies
        .body_of(parent)
        .and_then(|id| ctx.jolt.body(id).ok())
        .map_or((Vec3::ZERO, Vec3::ZERO, pose.translation), |native| {
            (
                native.linear_velocity().into(),
                native.angular_velocity().into(),
                native.center_of_mass_position().into(),
            )
        });
    let dt = ctx.fixed.timestep().as_secs_f32();
    let mut out = BTreeMap::new();
    for (&block, pieces) in &f.pieces {
        let moved = pieces
            .iter()
            .map(|piece| {
                let at = frame.to_world(piece.local);
                let carried = linear + angular.cross(at - centre);
                ctx.commands.entity(piece.entity).try_insert((
                    Transform {
                        translation: at + carried * dt,
                        rotation: frame.rotation * piece.rotation,
                        scale: piece.scale,
                    },
                    AngularVelocity(angular),
                ));
                PendingPiece {
                    velocity: piece.velocity + carried,
                    ..*piece
                }
            })
            .collect();
        out.insert(block, moved);
    }
    out
}
