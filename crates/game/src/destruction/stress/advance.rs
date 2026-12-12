//! The model D state machine (`FixedPostUpdate`, `DestructionSystems::Advance`): buildings in
//! `StableId` order, each tick:
//! 1. **First touch** (`touch_buildings`): a root with `BuildingDamage` and no `BuildingStress`
//!    gets one from its precompute (landed, waited for, or inline); its first slice builds the
//!    gravity solve, converged at epoch 1, and decides it.
//! 2. **Outcomes** (every building, then the debris lifetime): failed detaches revert their blocks,
//!    committed ones move their blocks home (`ops`); `lifetime::apply_lifetime` (model C's rule,
//!    unchanged) kills and merges debris, `fragments::apply_piece_lifetime` the fragment pieces;
//!    neither merges a building's debris by its rest while one of its parts is hinged or has not
//!    come to rest (`lifetime::part_moving`), nor debris that rests neither on the ground nor on
//!    rubble (`lifetime::RubbleSupport`, judged at most once per rest time per building), nor
//!    debris next to the hero (`live_zone`), nor the members of slept piles (`piles`). After every
//!    building, with `pile_sleep.mode: Whole`, a slept pile due goes into rubble whole or stays
//!    asleep (`pile_merge`). Then the debris budget evicts the oldest slow debris
//!    of every building past its mark: what rests on the ground or rubble merges, the rest is
//!    removed (`budget`); debris next to the hero is no candidate.
//! 3. **Demolition**: the queued hits take the static, non-leaving blocks of their sphere as
//!    fragment blocks, launched at `demolition_speed` along the hit direction.
//! 4. **Impacts** (`impacts`): this tick's contact loads are solved over the last gravity solution;
//!    the bonds they break are gone at once, the blocks near a contact that lost a bond fragment.
//!    A punch-through impactor gets its velocity through the hole with the fragment op
//!    (`contacts`); island impacts the same.
//! 5. **Gravity**: the slice due at this step is taken; a converged epoch is decided: every bond
//!    of the epoch's graph still intact between two static blocks and connected to a ground bond
//!    takes Blast's damage rule (`damaged_health`) on its stress, and breaks at health <= 0.
//! 6. **Separation** (after every break of the tick, and every tick while a part waits for room):
//!    the fragment blocks and the static parts cut off the ground leave in one detach, within the
//!    caps (`max_destruction_bodies` against the live and in-flight pieces, `max_islands_in_flight`
//!    against the live and in-flight islands, the heaviest islands first; `budget`); a part that
//!    does not fit stays static and waits. Their nodes leave the graph at its next epoch.
//! 7. **Islands** (`split`, `whole`): each island body of the building takes the hits and contact
//!    loads on its blocks, then its whole-body solve if it was picked this tick (the picks are made
//!    over every building before the loop), and splits along the bonds they broke (and retries a
//!    refused split). After the loop every island's motion is recorded for the next tick.
//! 8. Hinges (`hinge`) that are due go, after every change of the tick to the island bodies (a
//!    hinged island that struck another building lets go before the whole-body picks); the
//!    resting weights of other buildings' islands on the compound are set (`domino`); the next
//!    slice starts if the solve has work; the visual mask is written if it changed.
//!
//! An island with a detach in flight does not rest (its rest records are dropped every tick), so
//! the lifetime never merges it into the rubble under its own detach.

use super::budget::{
    SlowIsland, apply_evictions, evict_pieces, island_candidates, mark, outside_live_zones,
    over_mark,
};
use super::census::island_census;
use super::contacts::{ContactLoad, StressContacts};
use super::decide::decide;
use super::demolish::demolish;
use super::domino;
use super::fragments::{
    Evictable, FragmentBlock, FragmentBody, FragmentPiece, PieceRules, Slow, apply_piece_lifetime,
    dormant_slow,
};
use super::gravity::{Gravity, GravityLanes};
use super::hinge;
use super::impacts::{Body, StressImpacts, apply_impacts};
use super::ops::settle_detaches;
use super::piece_support::SupportAudit;
use super::pile_merge::{self, MergeRules};
use super::piles::{PileSleepRecord, PileSleepStats, SleptPiles};
use super::precompute::{StressPrecompute, take_precompute};
use super::profile::{Clock, ISLAND_CENSUS_EVERY, LoopCounts, Phase, PieceCensus, StressProfile};
use super::quiet::{IslandRoots, Named, Skips, TickSeen};
use super::quiet_audit::{Gave, QuietAudit, QuietCheck, Segment};
use super::separate::separate;
use super::split::{island_bodies, separate_island};
use super::walk_audit::{self, PieceWalkAudit};
use super::whole::{self, WholeBody};
use super::whole_solve;
use super::{BuildingStress, SliceRecord, StressDecisions, StressSetup, StressSlices, StressStats};
use crate::destruction::config::PileSleepMode;
use crate::destruction::damage::{Advance, BlockHome, Building, BuildingDamage, StaticMask};
use crate::destruction::lifetime::{
    Rest, Resting, RubbleSupport, apply_lifetime, idle, part_moving, rest_steps, resting_of,
};
use crate::destruction::{CompoundBlocks, DestructibleStructure};
use crate::physics::PhysicsConfig;
use bevy::prelude::*;
use oxijolt_bevy::oxijolt::BodyPose;
use oxijolt_bevy::{DetachError, DetachFailed, JointImpulses, StableId};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

type Untouched<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static DestructibleStructure,
        Option<&'static mut StressPrecompute>,
    ),
    (With<BuildingDamage>, Without<BuildingStress>),
>;

/// Gives every damaged root without model D state its `BuildingStress` (first touch).
pub fn touch_buildings(
    mut commands: Commands,
    setup: Res<StressSetup>,
    mut stats: ResMut<StressStats>,
    mut roots: Untouched,
) {
    for (root, destructible, precompute) in &mut roots {
        let structure = &destructible.structure;
        let rest = take_precompute(
            precompute.map(|p| p.into_inner()),
            structure,
            &setup.0,
            &mut stats,
        );
        let gravity = Gravity::fresh(Arc::clone(structure), rest.pre.clone(), &setup.0);
        let stress = BuildingStress::new(rest, gravity, structure.blocks().len());
        commands
            .entity(root)
            .try_remove::<StressPrecompute>()
            .try_insert(stress);
    }
}

pub(super) type Roots<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static StableId,
        &'static DestructibleStructure,
        &'static CompoundBlocks,
        &'static mut BuildingDamage,
        &'static mut BuildingStress,
    ),
>;

/// See the module docs. Readers drain every tick.
#[expect(
    clippy::too_many_arguments,
    reason = "the state machine reads the failures, the contacts, the config and the recorders"
)]
pub fn advance_stress(
    mut ctx: Advance,
    mut failed: MessageReader<DetachFailed>,
    mut roots: Roots,
    setup: Res<StressSetup>,
    mut contacts: ResMut<StressContacts>,
    mut stats: ResMut<StressStats>,
    mut decisions: Option<ResMut<StressDecisions>>,
    mut slices: Option<ResMut<StressSlices>>,
    mut impacts: Option<ResMut<StressImpacts>>,
    mut profile: Option<ResMut<StressProfile>>,
    mut lanes: ResMut<GravityLanes>,
    pieces: Query<(&FragmentBody, &FragmentPiece)>,
    mut whole: WholeBody,
    (joints, physics, support): (JointImpulses, Res<PhysicsConfig>, RubbleSupport),
    (
        mut awake_poses,
        audit,
        support_audit,
        (mut slept, mut pile_stats, mut pile_record),
        (island_roots, quiet_audit),
    ): Walking,
) {
    let step = ctx.step.get();
    // `--idle-skip off`: the reference reads (`WholeBodyState::legacy`).
    whole.state.legacy = !ctx.config.idle_skip;
    let legacy = whole.state.legacy;
    let profiled = profile.is_some();
    // The quiet rule (`quiet`) is judged with `idle_skip` on or under the profile; nothing is
    // skipped while an audit replays the full work.
    let quiet_rule = ctx.config.idle_skip || profiled;
    let skip_on = ctx.config.idle_skip && audit.is_none() && quiet_audit.is_none();
    let mut clock = Clock::new(profiled);
    let mut census = PieceCensus::default();
    let mut loops = LoopCounts::default();
    let cfg = &setup.0;
    let mut loads: BTreeMap<Entity, Vec<ContactLoad>> = BTreeMap::new();
    for load in contacts.loads.drain(..) {
        loads.entry(load.root).or_default().push(load);
    }
    let failures: BTreeMap<Entity, DetachError> =
        failed.read().map(|m| (m.target, m.error.clone())).collect();
    let mut order: Vec<(u64, Entity)> = roots.iter().map(|(e, id, ..)| (id.0, e)).collect();
    order.sort_unstable();
    loops.buildings = order.len() as u32;
    let ground = ctx.ground.single().ok();
    let rest = Rest {
        asleep_steps: rest_steps(ctx.config.lifetime.rest_seconds, ctx.fixed.timestep()),
        still_steps: rest_steps(ctx.config.lifetime.still_seconds, ctx.fixed.timestep()),
        still_m: ctx.config.lifetime.still_m,
        creep_m: ctx.config.lifetime.still_creep_m,
    };
    let ground_half = ctx.city.as_ref().map(|c| c.layout.ground_size / 2.0);
    let slow_rule = Slow {
        speed: cfg.fragment.evict_speed as f32,
        steps: rest_steps(cfg.fragment.evict_seconds as f32, ctx.fixed.timestep()),
    };
    let piece_rules = PieceRules {
        rest,
        ground_half,
        depth: ctx.config.lifetime.kill_depth,
        slow: slow_rule,
    };
    // The awake fragment pieces by building, ascending: the piece walk visits them
    // (`fragments`, "Visits").
    ctx.jolt.active_body_poses_into(&mut awake_poses);
    let mut awake: BTreeMap<Entity, Vec<Entity>> = BTreeMap::new();
    // The quiet rule's inputs of the tick (`quiet`).
    let mut seen = TickSeen::default();
    for pose in awake_poses.iter() {
        let Some(e) = ctx.bodies.entity_of(pose.id) else {
            continue;
        };
        if let Ok((body, _)) = pieces.get(e) {
            awake.entry(body.building).or_default().push(e);
        } else if quiet_rule {
            seen.active(&island_roots, e);
        }
    }
    for list in awake.values_mut() {
        list.sort_unstable();
    }
    if quiet_rule {
        seen.changes(&island_roots, &whole.state);
    }
    let would = match ctx.config.idle_skip {
        true => seen.would_skip(
            (&order, &roots),
            step,
            (&loads, &awake),
            &whole.state,
            &mut loops,
        ),
        false => BTreeSet::new(),
    };
    let mut check = quiet_audit.as_deref().map(QuietCheck::new);
    let mut skips = Skips::new(would, skip_on);
    clock.skip();
    // The pieces each building's walk visited, when not every one (`fragments::dormant_slow`).
    let mut visited: Vec<(u64, Entity, Vec<Entity>)> = Vec::new();
    // Eviction candidates over every building, keyed oldest first: (body step, building, block,
    // piece) for pieces, (asleep since, building, first block) for islands.
    let mut slow_pieces: Vec<((u64, u64, u32, u32), SlowPiece)> = Vec::new();
    let mut slow_islands: Vec<((u64, u64, u32), SlowIsland)> = Vec::new();
    // Buildings whose slept piles wait (`pile_merge`): a hinge, a part moving, or not idle.
    let mut blocked: BTreeSet<Entity> = BTreeSet::new();
    for &(id, root) in &order {
        if skips.skips_lifetime(root) {
            if let Ok((.., stress)) = roots.get(root) {
                Skips::lifetime(
                    stress,
                    (id, root),
                    step,
                    &mut visited,
                    &mut census,
                    &mut loops,
                );
                stats.quiet_skipped += 1;
            }
            continue;
        }
        let Ok((_, _, destructible, compound, mut damage, mut stress)) = roots.get_mut(root) else {
            continue;
        };
        let gave = (visited.len(), slow_pieces.len(), slow_islands.len(), census);
        if let Some(c) = check.as_mut() {
            let log = ctx.log.0.len();
            c.open(
                (Segment::Lifetime, &skips),
                root,
                (&damage, &stress),
                &stats,
                log,
            );
        }
        loops.blocks += destructible.structure.blocks().len() as u32;
        let b = Building {
            structure: Arc::clone(&destructible.structure),
            compound,
            root,
            id,
            ground,
        };
        settle_detaches(
            &mut ctx,
            &mut damage,
            &mut stress,
            &mut stats,
            &b,
            &failures,
        );
        let splitting: BTreeSet<Entity> = stress
            .detaches
            .iter()
            .flat_map(|op| {
                let islands = op.islands.iter().filter(|i| !i.done).map(|i| i.parent);
                let fragments = op.fragments.iter().filter(|f| !f.done).map(|f| f.parent);
                islands.chain(fragments)
            })
            .flatten()
            .collect();
        for island in &splitting {
            damage.rest.remove(island);
            damage.still.remove(island);
        }
        clock.lap(Phase::Settle);
        // While a part of the building turns on its hinge or is still moving, its debris stays
        // dynamic (`fragments`). Otherwise the support rule judges its resting debris together,
        // once per rest time (`lifetime::RubbleSupport`).
        let moving = !stress.hinges.is_empty()
            || part_moving(
                &damage,
                step,
                rest,
                cfg.fragment.rubble_island_blocks as usize,
            );
        if moving || !idle(&damage) {
            blocked.insert(root);
        }
        let hold = moving || step < stress.support_due || !idle(&damage);
        if !hold {
            stress.support_due = step + rest.asleep_steps.max(1);
        }
        apply_lifetime(
            &mut ctx,
            &mut damage,
            &b,
            rest,
            ground_half,
            Some(cfg.fragment.rubble_island_blocks as usize),
            hold,
            (Some(&support), slept.as_deref()),
        );
        clock.lap(Phase::Lifetime);
        let walk = apply_piece_lifetime(
            &mut ctx,
            &mut damage,
            &mut stress,
            &b,
            &pieces,
            piece_rules,
            (hold, &support),
            awake.get(&root).map_or(&[][..], Vec::as_slice),
            (audit.as_deref(), support_audit.as_deref(), slept.as_deref()),
            &mut census,
        );
        clock.lap(Phase::Pieces);
        slow_pieces.extend(walk.slow.into_iter().map(|e| {
            let key = (e.born, id, e.body.block, e.body.piece);
            (key, (root, e))
        }));
        if let Some(v) = walk.visited {
            visited.push((id, root, v));
        }
        let candidates = island_candidates(
            &ctx,
            &damage,
            &splitting,
            &mut stress.island_slow,
            slow_rule,
        );
        for c in candidates {
            // An island next to the hero is no eviction candidate (`live_zone`): tested here with
            // `legacy`, else once the budget reads the candidates (`budget::outside_live_zones`).
            let body = [(c.island, c.blocks)];
            if legacy {
                loops.island_boxes += 1;
                if ctx
                    .live_zones
                    .hold(&resting_of(&ctx, &damage, &b, &body).boxes)
                {
                    continue;
                }
            }
            let [(island, blocks)] = body;
            slow_islands.push(((c.since, id, blocks[0]), (root, island, blocks)));
        }
        let islands: BTreeSet<Entity> = damage
            .home
            .iter()
            .filter_map(|h| match h {
                BlockHome::Island(e) => Some(*e),
                _ => None,
            })
            .collect();
        stress.islands_mass.retain(|e, _| islands.contains(e));
        stress.split_retry.retain(|e| islands.contains(e));
        let before = stress.whole.len();
        stress.whole.retain(|e, _| islands.contains(e));
        stats.whole_dropped += (before - stress.whole.len()) as u64;
        hinge::strike(
            &mut ctx,
            &mut stress,
            &b,
            &mut whole.state,
            &joints,
            physics.substeps,
        );
        clock.lap(Phase::Budget);
        if let Some(c) = check.as_mut() {
            c.close(
                (Segment::Lifetime, &skips),
                root,
                (&damage, &stress),
                &stats,
                ctx.log.0.len(),
            );
            let gave = Gave {
                visited: &visited[gave.0..],
                slow_pieces: slow_pieces.len() - gave.1,
                islands: &slow_islands[gave.2..],
                census: (gave.3, census),
                blocked: blocked.contains(&root),
            };
            c.lifetime((id, root), (step, &skips), &stress, gave);
        }
    }
    // Slept piles due go into rubble whole or stay asleep; what merged is no eviction candidate,
    // and a skipped building it took runs the rest of the tick.
    let mut pile_merged = BTreeSet::new();
    if ctx.config.pile_sleep.mode == PileSleepMode::Whole
        && let Some(slept) = slept.as_deref_mut()
    {
        let rules = MergeRules {
            rest,
            large_island: cfg.fragment.rubble_island_blocks as usize,
        };
        let (merged, touched) = pile_merge::merge_slept_piles(
            &mut ctx,
            &mut roots,
            &pieces,
            (&support, support_audit.as_deref()),
            (&order, &blocked),
            (slept, pile_stats.as_deref_mut(), pile_record.as_deref_mut()),
            rules,
            &mut census,
        );
        slow_pieces.retain(|(_, (_, e))| !merged.contains(&e.entity));
        slow_islands.retain(|(_, (_, island, _))| !merged.contains(island));
        if let Some(c) = check.as_mut() {
            c.touched(&skips, &touched, true);
        }
        skips.touched(&touched);
        pile_merged = merged;
        clock.lap(Phase::Pieces);
    }
    let (mut live_islands, mut live_pieces) = (0usize, 0usize);
    for (root, .., damage, stress) in &roots {
        if let Some(c) = check.as_mut() {
            c.live(&skips, root, damage, stress);
        }
        let (islands, pieces) = skips.live(root, damage, stress);
        live_islands += islands;
        live_pieces += pieces;
    }
    clock.lap(Phase::Count);
    let max_bodies = ctx.config.max_destruction_bodies as usize;
    let max_islands = ctx.config.max_islands_in_flight as usize;
    let share = cfg.fragment.evict_above;
    if !legacy && live_islands > mark(max_islands, share) {
        skips.candidates((&order, &roots), &pile_merged, &mut slow_islands);
        outside_live_zones(&ctx, &roots, ground, &mut slow_islands, &mut loops);
    }
    // Past the mark the budget reads every slow piece: the settled ones the walks did not visit.
    let past_piece_mark = live_pieces > mark(max_bodies, share);
    if past_piece_mark {
        for (id, root, visited) in &visited {
            let Ok((.., stress)) = roots.get(*root) else {
                continue;
            };
            let dormant = dormant_slow(&ctx, &stress.piece_rest, &pieces, visited);
            census.slow += dormant.len() as u32;
            slow_pieces.extend(dormant.into_iter().map(|e| {
                let key = (e.born, *id, e.body.block, e.body.piece);
                (key, (*root, e))
            }));
        }
    }
    if let Some(audit) = audit.as_deref() {
        let fed = slow_pieces.iter().map(|(key, (_, e))| (*key, e.entity));
        walk_audit::check_budget(audit, step, past_piece_mark, fed);
    }
    // Eviction asks the support rule (`budget`): pieces and islands are judged apart, each set
    // alone, so nothing merges onto a body that stays dynamic.
    let pieces_out = evict_pieces(
        &ctx,
        &mut roots,
        &pieces,
        (&support, support_audit.as_deref()),
        ground,
        (live_pieces, max_bodies, share),
        slow_pieces,
        &mut census,
    );
    let islands_out = over_mark(live_islands, max_islands, share, slow_islands, |slice| {
        let resting: Vec<Resting> = slice
            .iter()
            .map(|(root, island, blocks)| {
                let Ok((_, id, destructible, compound, damage, _)) = roots.get(*root) else {
                    return Resting {
                        boxes: Vec::new(),
                        own: vec![*island],
                    };
                };
                let b = Building {
                    structure: Arc::clone(&destructible.structure),
                    compound,
                    root: *root,
                    id: id.0,
                    ground,
                };
                resting_of(&ctx, damage, &b, &[(*island, blocks.clone())])
            })
            .collect();
        support.rounds(&ctx.jolt, ground, &resting)
    });
    let evicted = apply_evictions(
        &mut ctx,
        &mut roots,
        &pieces,
        ground,
        (pieces_out, islands_out),
        (&mut live_islands, &mut live_pieces),
        (&mut stats, &mut census),
    );
    if let Some(c) = check.as_mut() {
        c.touched(&skips, &evicted, false);
    }
    skips.touched(&evicted);
    clock.lap(Phase::Budget);
    let supports = domino::resting_supports(&ctx, &whole, &roots, step, cfg, &mut loops);
    clock.lap(Phase::Domino);
    let mut fresh = Vec::new();
    for &(id, root) in &order {
        if skips.skips_rest(root) {
            continue;
        }
        let Ok((_, _, destructible, compound, damage, stress)) = roots.get(root) else {
            continue;
        };
        if let Some(c) = check.as_mut() {
            c.open(
                (Segment::Sets, &skips),
                root,
                (damage, stress),
                &stats,
                ctx.log.0.len(),
            );
        }
        let before = fresh.len();
        let b = Building {
            structure: Arc::clone(&destructible.structure),
            compound,
            root,
            id,
            ground,
        };
        let building_loads = loads.get(&root).map_or(&[][..], Vec::as_slice);
        fresh.extend(whole::building_sets(
            &ctx,
            &whole,
            &mut stats,
            &b,
            damage,
            stress,
            building_loads,
            cfg,
            &mut loops,
        ));
        if let Some(c) = check.as_mut() {
            c.close(
                (Segment::Sets, &skips),
                root,
                (damage, stress),
                &stats,
                ctx.log.0.len(),
            );
            c.sets(&skips, root, fresh.len() - before);
        }
    }
    let max_solves = (
        cfg.whole_body.max_solves_per_tick,
        cfg.whole_body.max_blocks_per_tick,
    );
    let mut chosen = {
        let WholeBody {
            state, velocities, ..
        } = &mut whole;
        whole::select(
            state,
            fresh,
            &|e| velocities.contains(e),
            max_solves,
            &mut stats,
        )
    };
    clock.lap(Phase::Sets);
    for &(id, root) in &order {
        if skips.skips_rest(root) {
            continue;
        }
        let Ok((_, _, destructible, compound, mut damage, mut stress)) = roots.get_mut(root) else {
            continue;
        };
        let b = Building {
            structure: Arc::clone(&destructible.structure),
            compound,
            root,
            id,
            ground,
        };
        let damage = &mut *damage;
        let stress = &mut *stress;
        if let Some(c) = check.as_mut() {
            c.open(
                (Segment::Building, &skips),
                root,
                (damage, stress),
                &stats,
                ctx.log.0.len(),
            );
        }
        let islands = island_bodies(&ctx, damage);
        let (mut fragments, mut island_fragments) =
            demolish(&mut ctx, damage, stress, &b, &islands, cfg.demolition_speed);
        let (compound_loads, island_loads): (Vec<ContactLoad>, Vec<ContactLoad>) = loads
            .remove(&root)
            .unwrap_or_default()
            .into_iter()
            .partition(|load| load.island.is_none());
        let loaded = !compound_loads.is_empty() || !island_loads.is_empty();
        let mut broke = 0;
        let mut punches = Vec::new();
        if !compound_loads.is_empty() {
            stress.hit_ordinal += 1;
            let skip = fragments.iter().map(|f| f.block).collect();
            let body = Body {
                island: None,
                frame: *b.structure.frame(),
            };
            let hit = apply_impacts(
                &mut ctx,
                damage,
                stress,
                &mut stats,
                impacts.as_deref_mut(),
                &b,
                body,
                &compound_loads,
                &skip,
                cfg,
            );
            broke += hit.broken;
            punches = punch_velocities(&contacts, &hit.carry);
            let mut all: BTreeMap<u32, FragmentBlock> =
                fragments.into_iter().map(|f| (f.block, f)).collect();
            for f in hit.fragments {
                all.entry(f.block).or_insert(f);
            }
            fragments = all.into_values().collect();
        }
        clock.lap(Phase::Impacts);
        let joined = stress.gravity.join(step);
        clock.lap(Phase::Join);
        if let Some(joined) = joined {
            let (outcome, late) = (joined.outcome, joined.late);
            if let Some(slices) = slices.as_deref_mut() {
                slices.0.push(SliceRecord {
                    building: id,
                    started: joined.started,
                    due: joined.due,
                    step,
                });
            }
            stats.slices += 1;
            stats.slice_iterations += u64::from(outcome.iterations);
            stats.late_slices += u64::from(late);
            if outcome.decide {
                let (n, crushed) = decide(
                    &mut ctx,
                    damage,
                    stress,
                    &mut stats,
                    decisions.as_deref_mut(),
                    id,
                    outcome.iterations,
                    cfg.fragment.crush_columns,
                    &b.structure,
                );
                broke += n;
                let frame = *b.structure.frame();
                for block in crushed {
                    if fragments.iter().any(|f| f.block == block)
                        || damage.home[block as usize] != BlockHome::Static
                        || stress.leaving.contains_key(&block)
                    {
                        continue;
                    }
                    fragments.push(FragmentBlock {
                        block,
                        velocity: Vec3::ZERO,
                        contact: frame.to_world(b.structure.blocks()[block as usize].center),
                        whole: false,
                    });
                }
                clock.lap(Phase::Decide);
            }
        }
        let retry = (stress.deferred.pieces && live_pieces < max_bodies)
            || (stress.deferred.islands && live_islands < max_islands);
        if broke > 0 || !fragments.is_empty() || retry {
            separate(
                &mut ctx,
                damage,
                stress,
                &mut stats,
                &b,
                fragments,
                punches,
                (&mut live_islands, &mut live_pieces),
                cfg,
            );
        }
        clock.lap(Phase::Separate);
        if !island_loads.is_empty() {
            stress.hit_ordinal += 1;
        }
        for (island, members, frame) in islands {
            let Some(frame) = frame else {
                continue;
            };
            let body = Body {
                island: Some(island),
                frame,
            };
            let mut fragments = island_fragments.remove(&island).unwrap_or_default();
            // Landings (against static bodies and islands) are the whole-body solve's; the rest
            // (thrown bodies, debris) are hits for the impact solve.
            let loads: Vec<ContactLoad> = island_loads
                .iter()
                .filter(|load| {
                    load.island == Some(island) && !whole.state.is_landing(island, load.impactor)
                })
                .cloned()
                .collect();
            let mut broke = 0;
            let mut punches = Vec::new();
            // A whole-body solve due now breaks first (an island with a detach in flight waits
            // for its commit); a picked set starts from the bonds the tick's step saw: a punch
            // that cut the contact blocks off would leave their reaction outside the body.
            if let Some(task) = stress.whole.remove(&island) {
                let waiting = members
                    .iter()
                    .any(|block| stress.leaving.contains_key(block));
                match whole_solve::join(task, step, waiting, &mut stats) {
                    Ok(outcome) => {
                        broke = whole_solve::apply(
                            &mut ctx,
                            damage,
                            stress,
                            &mut stats,
                            whole.recorder.as_deref_mut(),
                            &b,
                            body,
                            outcome,
                        );
                    }
                    Err(task) => {
                        stress.whole.insert(island, task);
                    }
                }
            }
            if let Some(set) = chosen.remove(&island) {
                let task = whole_solve::spawn(
                    step,
                    damage,
                    stress,
                    &b,
                    body,
                    set,
                    cfg,
                    whole.recorder.is_some(),
                );
                stress.whole.insert(island, task);
            }
            if !loads.is_empty() {
                let skip = fragments.iter().map(|f| f.block).collect();
                let hit = apply_impacts(
                    &mut ctx,
                    damage,
                    stress,
                    &mut stats,
                    impacts.as_deref_mut(),
                    &b,
                    body,
                    &loads,
                    &skip,
                    cfg,
                );
                broke += hit.broken;
                punches = punch_velocities(&contacts, &hit.carry);
                let mut all: BTreeMap<u32, FragmentBlock> =
                    fragments.into_iter().map(|f| (f.block, f)).collect();
                for f in hit.fragments {
                    all.entry(f.block).or_insert(f);
                }
                fragments = all.into_values().collect();
            }
            if broke > 0 || !fragments.is_empty() || stress.split_retry.contains(&island) {
                separate_island(
                    &mut ctx,
                    damage,
                    stress,
                    &mut stats,
                    &b,
                    body,
                    fragments,
                    punches,
                    (&mut live_islands, &mut live_pieces),
                    &cfg.fragment,
                );
            }
        }
        hinge::tend(
            &mut ctx,
            damage,
            stress,
            &b,
            &joints,
            &cfg.hinge,
            physics.substeps,
        );
        clock.lap(Phase::Islands);
        domino::rest_loads(damage, stress, &b, &supports, &cfg.domino);
        let gone: Vec<bool> = stress
            .effective_home(damage)
            .iter()
            .map(|h| *h != BlockHome::Static)
            .collect();
        stress
            .gravity
            .spawn(step, &b.structure, &damage.state, &gone, &mut lanes);
        clock.lap(Phase::Slices);
        let mask = stress.visual_mask(damage);
        if *stress.mask != mask[..] {
            stress.mask = mask.into();
            ctx.commands
                .entity(root)
                .try_insert(StaticMask(Arc::clone(&stress.mask)));
        }
        clock.lap(Phase::Mask);
        if let Some(c) = check.as_mut() {
            c.close(
                (Segment::Building, &skips),
                root,
                (damage, stress),
                &stats,
                ctx.log.0.len(),
            );
        }
        if quiet_rule {
            let awake_pieces = awake.contains_key(&root);
            let n = Named {
                root,
                id,
                loaded,
                awake_pieces,
            };
            let at = (step, rest);
            stress.quiet = seen.judge(&ctx, n, (damage, stress), at, &whole.state, &mut loops);
            clock.skip();
        }
    }
    skips.count(&roots, &mut loops);
    let islands: Vec<(Entity, Vec<u32>)> = roots
        .iter()
        .flat_map(|(root, .., damage, stress)| {
            if let Some(c) = check.as_mut() {
                c.motion(&skips, root, damage, stress);
            }
            skips.islands(root, damage, stress)
        })
        .collect();
    let large = cfg.fragment.rubble_island_blocks as usize;
    for (island, blocks) in &islands {
        loops.islands += 1;
        loops.island_blocks += blocks.len() as u32;
        loops.islands_large += u32::from(blocks.len() > large);
        loops.islands_asleep += u32::from(profiled && !seen.active_islands.contains(island));
    }
    whole::record_motion(&mut whole, step, islands.into_iter());
    clock.lap(Phase::Motion);
    stats.slept_held += u64::from(census.slept_held);
    let mut islands_census = None;
    if profiled {
        loops.held = whole.state.held().count() as u32;
        if step.is_multiple_of(ISLAND_CENSUS_EVERY) {
            let all = island_roots.iter().map(|(e, ..)| e);
            islands_census = Some(island_census(
                &ctx,
                &roots,
                all,
                slept.as_deref(),
                rest,
                large,
            ));
        }
    }
    if let Some(c) = check {
        c.finish(step, past_piece_mark, &skips);
    }
    clock.finish(
        profile.as_deref_mut(),
        step,
        (live_islands, live_pieces),
        (census, loops, islands_census),
    );
}

/// Every impactor whose contacts broke bonds carrying `carry`, with its punch-through velocity
/// (`None` for an impactor without a body to slow, the hero's plough), by impactor (ascending).
fn punch_velocities(
    contacts: &StressContacts,
    carry: &BTreeMap<Entity, f64>,
) -> Vec<(Entity, Option<Vec3>)> {
    carry
        .iter()
        .map(|(&body, &c)| (body, contacts.punch_velocity(body, c)))
        .collect()
}

/// The piece walk's reused buffer of awake bodies, the test-only audits (`walk_audit`,
/// `piece_support`), pile sleep's state, counters and gate record (`piles`, `pile_merge`), every
/// island body with its `Transform` (the quiet rule and the profile's island census) and the
/// quiet skip's test-only audit (`quiet_audit`).
type Walking<'w, 's> = (
    Local<'s, Vec<BodyPose>>,
    Option<Res<'w, PieceWalkAudit>>,
    Option<Res<'w, SupportAudit>>,
    (
        Option<ResMut<'w, SleptPiles>>,
        Option<ResMut<'w, PileSleepStats>>,
        Option<ResMut<'w, PileSleepRecord>>,
    ),
    (IslandRoots<'w, 's>, Option<Res<'w, QuietAudit>>),
);

/// A piece eviction candidate: its building's root and the piece.
type SlowPiece = (Entity, Evictable);
