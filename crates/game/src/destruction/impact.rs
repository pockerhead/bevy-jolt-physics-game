//! Impact damage: a contact on a static block of a building wakes a damage zone around the block.
//!
//! `queue_impacts` (`FixedPostUpdate`, after the plugin's passes, before `advance_destruction`)
//! reads the plugin's `CollisionStart`. Only contacts of a flagged body (`CollisionEventsEnabled`:
//! thrown boxes and island bodies) are reported; building roots, zone bodies and rubble are not
//! flagged. A start becomes a candidate on each of its sides whose collider is a `CompoundBlock`
//! child of a building root still holding that block in its static compound. It is kept when:
//! - it carries Jolt's estimate (`ImpactEstimate::normal_impulse`; restarts of a republished
//!   compound have none);
//! - no side is a thrown box in its spawn step or the next one (`THROW_GUARD_STEPS`): a box spawned
//!   overlapping a block would otherwise hit it with the overlap's push-out;
//! - the speed change the impulse gives the impactor (the other side's `Mass`) is at least
//!   `impact.min_speed`: a resting body gets a native start with `j = m·g·dt` whenever the
//!   compound under it is republished (Jolt drops its contact cache and the sub-shape keys shift),
//!   which would re-wake the block under every resting island after every op on its building;
//! - it is the strongest start on its block this tick, its impulse exceeds `impact.min_impulse`,
//!   and its block is neither named by a queued impact hit nor woken by the op in flight.
//!
//! The rest are taken strongest first (ties by building and block) within
//! `max_per_building_per_step` per building and `max_per_step` per tick, and queued unless the
//! building has `max_queued_per_building` hits waiting. Each becomes a `Hit { source: Impact }`
//! centred on the hit block (the zone then always contains it) with radius `impact_radius`, pushed
//! away from the impactor, and a `LogEntry::Impact`. The fixed clock makes the sequence the same
//! for every number of ticks per update.

use super::config::{DestructionConfig, ImpactConfig};
use super::damage::{BlockHome, BuildingDamage, DestructionLog, Hit, HitSource, LogEntry, Op};
use super::{CompoundBlock, CompoundBlocks, DestructibleStructure};
use crate::proving_ground::ThrownBox;
use bevy::prelude::*;
use oxijolt_bevy::{CollisionStart, Mass, StableId};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

/// Steps after a thrown box's first step whose contacts make no impact (its spawn step and the
/// next one). A law: the spawn point has no overlap query yet.
pub const THROW_GUARD_STEPS: u64 = 1;

/// Counters of `queue_impacts` since the app started (probe and perf output, not law inputs).
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImpactStats {
    /// `CollisionStart` messages read.
    pub starts: u64,
    /// Starts with an impulse estimate.
    pub estimated: u64,
    /// Estimated starts of a thrown box inside its guard window.
    pub guarded: u64,
    /// Candidates whose impactor has no `Mass`.
    pub unmassed: u64,
    /// Candidates under `min_speed`.
    pub slow: u64,
    /// Strongest candidates per block over `min_impulse`.
    pub over_threshold: u64,
    /// Of those, dropped because the block is already named by a queued hit or woken.
    pub duplicate: u64,
    /// Queued as hits.
    pub queued: u64,
    /// Dropped by `max_per_building_per_step` or `max_per_step`.
    pub dropped_rate: u64,
    /// Dropped because the building had `max_queued_per_building` hits waiting.
    pub dropped_queue: u64,
}

/// One start on one static block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    /// The root's `StableId`.
    pub building: u64,
    pub root: Entity,
    pub block: u32,
    /// Estimated normal impulse, N·s.
    pub impulse: f32,
    /// `Mass` of the body on the other side, kg.
    pub impactor_mass: Option<f32>,
    /// Unit push direction: away from the impactor, into the building.
    pub direction: Vec3,
    /// `CollisionStart::step`.
    pub step: u64,
}

impl Candidate {
    /// A total order: strongest first, then building, block and the remaining fields.
    fn order(&self, other: &Self) -> Ordering {
        other
            .impulse
            .total_cmp(&self.impulse)
            .then(self.building.cmp(&other.building))
            .then(self.block.cmp(&other.block))
            .then(self.step.cmp(&other.step))
            .then_with(|| bits(self.direction).cmp(&bits(other.direction)))
            .then_with(|| {
                let m = |c: &Self| c.impactor_mass.map(f32::to_bits);
                m(self).cmp(&m(other))
            })
    }
}

fn bits(v: Vec3) -> [u32; 3] {
    v.to_array().map(f32::to_bits)
}

/// What `select` kept and why it dropped the rest.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Selection {
    /// In queue order.
    pub chosen: Vec<Candidate>,
    pub unmassed: u64,
    pub slow: u64,
    pub over_threshold: u64,
    pub duplicate: u64,
    pub dropped_rate: u64,
    pub dropped_queue: u64,
}

/// Zone radius of an impact: `min_radius * (impulse / min_impulse)^radius_exponent`, clamped to
/// `[min_radius, max_radius]`.
pub fn impact_radius(impulse: f32, config: &ImpactConfig) -> f32 {
    let r = config.min_radius * (impulse / config.min_impulse).powf(config.radius_exponent);
    r.clamp(config.min_radius, config.max_radius)
}

/// The candidates of one tick that become hits, in queue order. `busy` holds (building, block)
/// pairs already named by a queued impact hit or woken by the op in flight; `waiting` the hits
/// each building has queued. Independent of the candidates' order.
pub fn select(
    candidates: &[Candidate],
    busy: &BTreeSet<(u64, u32)>,
    waiting: &BTreeMap<u64, usize>,
    config: &ImpactConfig,
) -> Selection {
    let mut out = Selection::default();
    let mut fast: Vec<Candidate> = Vec::with_capacity(candidates.len());
    for c in candidates {
        match c.impactor_mass {
            Some(m) if m.is_finite() && m > 0.0 => {
                if c.impulse / m >= config.min_speed {
                    fast.push(*c);
                } else {
                    out.slow += 1;
                }
            }
            _ => out.unmassed += 1,
        }
    }
    // The strongest start per block.
    fast.sort_by(|a, b| {
        (a.building, a.block)
            .cmp(&(b.building, b.block))
            .then_with(|| a.order(b))
    });
    fast.dedup_by_key(|c| (c.building, c.block));
    fast.retain(|c| c.impulse > config.min_impulse);
    out.over_threshold = fast.len() as u64;
    let before = fast.len();
    fast.retain(|c| !busy.contains(&(c.building, c.block)));
    out.duplicate = (before - fast.len()) as u64;
    fast.sort_by(Candidate::order);
    let mut taken: BTreeMap<u64, usize> = BTreeMap::new();
    for c in fast {
        let n = taken.entry(c.building).or_default();
        if *n >= config.max_per_building_per_step as usize
            || out.chosen.len() >= config.max_per_step as usize
        {
            out.dropped_rate += 1;
        } else if waiting.get(&c.building).copied().unwrap_or(0) + *n
            >= config.max_queued_per_building as usize
        {
            out.dropped_queue += 1;
        } else {
            *n += 1;
            out.chosen.push(c);
        }
    }
    out
}

/// A side of a start is a thrown box inside its guard window (or not yet stamped).
pub(super) fn guarded(thrown: &Query<&ThrownBox>, body: Entity, step: u64) -> bool {
    thrown
        .get(body)
        .is_ok_and(|t| t.first_step.is_none_or(|f| step <= f + THROW_GUARD_STEPS))
}

/// Queues the impacts of this tick's `CollisionStart` messages as hits (module doc). Drains every
/// tick.
#[expect(
    clippy::too_many_arguments,
    reason = "the selection reads the starts, the blocks, the roots, the impactors and the boxes"
)]
pub fn queue_impacts(
    mut reader: MessageReader<CollisionStart>,
    mut commands: Commands,
    config: Res<DestructionConfig>,
    blocks: Query<(&CompoundBlock, &ChildOf)>,
    mut roots: Query<(
        &StableId,
        &DestructibleStructure,
        &CompoundBlocks,
        Option<&mut BuildingDamage>,
    )>,
    masses: Query<&Mass>,
    thrown: Query<&ThrownBox>,
    mut log: ResMut<DestructionLog>,
    mut stats: ResMut<ImpactStats>,
) {
    let mut candidates = Vec::new();
    for start in reader.read() {
        stats.starts += 1;
        let Some(impulse) = start.impact.normal_impulse() else {
            continue;
        };
        stats.estimated += 1;
        if guarded(&thrown, start.entity1, start.step)
            || guarded(&thrown, start.entity2, start.step)
        {
            stats.guarded += 1;
            continue;
        }
        // `normal` points from body 1 to body 2: a block of body 1 is pushed along -normal.
        let sides = [
            (start.collider1, start.entity2, -1.0),
            (start.collider2, start.entity1, 1.0),
        ];
        for (collider, impactor, sign) in sides {
            let Ok((block, parent)) = blocks.get(collider) else {
                continue;
            };
            let root = parent.parent();
            let Ok((id, _, compound, damage)) = roots.get(root) else {
                continue;
            };
            let index = block.index as usize;
            if compound.0.get(index) != Some(&collider)
                || damage.is_some_and(|d| d.home[index] != BlockHome::Static)
            {
                continue;
            }
            candidates.push(Candidate {
                building: id.0,
                root,
                block: block.index,
                impulse,
                impactor_mass: masses.get(impactor).ok().map(|m| m.0),
                direction: sign * start.normal,
                step: start.step,
            });
        }
    }
    if candidates.is_empty() {
        return;
    }
    let mut busy = BTreeSet::new();
    let mut waiting = BTreeMap::new();
    let targets: BTreeSet<(u64, Entity)> =
        candidates.iter().map(|c| (c.building, c.root)).collect();
    for &(building, root) in &targets {
        let Ok((.., Some(damage))) = roots.get(root) else {
            continue;
        };
        waiting.insert(building, damage.hits.len());
        busy.extend(
            damage
                .hits
                .iter()
                .filter_map(|h| h.block)
                .map(|b| (building, b)),
        );
        if let Some(Op::Wake { blocks, .. }) = &damage.op {
            busy.extend(blocks.iter().map(|&b| (building, b)));
        }
    }
    let selection = select(&candidates, &busy, &waiting, &config.impact);
    stats.unmassed += selection.unmassed;
    stats.slow += selection.slow;
    stats.over_threshold += selection.over_threshold;
    stats.duplicate += selection.duplicate;
    stats.dropped_rate += selection.dropped_rate;
    stats.dropped_queue += selection.dropped_queue;
    stats.queued += selection.chosen.len() as u64;
    let mut fresh: BTreeMap<u64, (Entity, BuildingDamage)> = BTreeMap::new();
    for c in selection.chosen {
        let Ok((_, destructible, _, damage)) = roots.get_mut(c.root) else {
            continue;
        };
        let structure = &destructible.structure;
        let radius = impact_radius(c.impulse, &config.impact);
        let hit = Hit {
            center: structure
                .frame()
                .to_world(structure.blocks()[c.block as usize].center),
            direction: c.direction,
            radius,
            source: HitSource::Impact,
            block: Some(c.block),
        };
        match damage {
            Some(mut damage) => damage.hits.push_back(hit),
            None => fresh
                .entry(c.building)
                .or_insert_with(|| (c.root, BuildingDamage::new(structure)))
                .1
                .hits
                .push_back(hit),
        }
        log.0.push(LogEntry::Impact {
            step: c.step,
            building: c.building,
            block: c.block,
            impulse_bits: c.impulse.to_bits(),
            radius_bits: radius.to_bits(),
            direction_bits: bits(c.direction),
        });
    }
    for (_, (root, damage)) in fresh {
        commands.entity(root).try_insert(damage);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::shipped;

    fn config() -> ImpactConfig {
        let c: DestructionConfig = shipped("game/destruction.ron");
        ImpactConfig {
            min_impulse: 1000.0,
            min_speed: 1.0,
            min_radius: 1.0,
            max_radius: 4.0,
            radius_exponent: 0.5,
            max_per_step: 3,
            max_per_building_per_step: 2,
            max_queued_per_building: 4,
            ..c.impact
        }
    }

    fn candidate(building: u64, block: u32, impulse: f32) -> Candidate {
        Candidate {
            building,
            root: Entity::from_raw_u32(building as u32 + 1).unwrap(),
            block,
            impulse,
            impactor_mass: Some(100.0),
            direction: Vec3::X,
            step: 7,
        }
    }

    #[test]
    fn radius_grows_from_the_threshold_and_is_clamped() {
        let c = config();
        assert_eq!(impact_radius(c.min_impulse, &c), c.min_radius);
        assert_eq!(impact_radius(c.min_impulse * 4.0, &c), 2.0);
        assert!(impact_radius(2000.0, &c) < impact_radius(3000.0, &c));
        assert_eq!(impact_radius(1e12, &c), c.max_radius);
        assert_eq!(impact_radius(1.0, &c), c.min_radius);
        let flat = ImpactConfig {
            radius_exponent: 0.0,
            ..c
        };
        assert_eq!(impact_radius(1e9, &flat), flat.min_radius);
    }

    #[test]
    fn selection_ignores_input_order() {
        let c = config();
        let mut all = vec![
            candidate(1, 3, 5000.0),
            candidate(1, 3, 9000.0),
            candidate(2, 0, 9000.0),
            candidate(1, 4, 2000.0),
            candidate(3, 1, 800.0),
            candidate(2, 5, 9000.0),
        ];
        let reference = select(&all, &BTreeSet::new(), &BTreeMap::new(), &c);
        assert_eq!(reference.over_threshold, 4);
        assert_eq!(reference.chosen[0], candidate(1, 3, 9000.0));
        for _ in 0..all.len() {
            all.rotate_left(1);
            assert_eq!(
                select(&all, &BTreeSet::new(), &BTreeMap::new(), &c),
                reference
            );
            all.reverse();
            assert_eq!(
                select(&all, &BTreeSet::new(), &BTreeMap::new(), &c),
                reference
            );
        }
    }

    #[test]
    fn rate_caps_hold_per_building_and_per_step() {
        let c = config();
        let all: Vec<Candidate> = (0..4)
            .map(|b| candidate(1, b, 2000.0 + b as f32))
            .chain((0..4).map(|b| candidate(2, b, 1500.0 + b as f32)))
            .collect();
        let s = select(&all, &BTreeSet::new(), &BTreeMap::new(), &c);
        assert_eq!(s.chosen.len(), 3);
        assert_eq!(s.dropped_rate, 5);
        assert_eq!(
            s.chosen
                .iter()
                .map(|c| (c.building, c.block))
                .collect::<Vec<_>>(),
            vec![(1, 3), (1, 2), (2, 3)]
        );
        let waiting = BTreeMap::from([(1, 3usize)]);
        let s = select(&all, &BTreeSet::new(), &waiting, &c);
        assert_eq!(s.dropped_queue, 3, "one slot left on building 1");
        assert_eq!(s.chosen.iter().filter(|c| c.building == 1).count(), 1);
    }

    #[test]
    fn speed_floor_reads_the_impactor_mass() {
        let c = config();
        let light = Candidate {
            impactor_mass: Some(1000.0),
            ..candidate(1, 0, 2000.0)
        };
        let heavy = Candidate {
            impactor_mass: Some(1.0e4),
            ..candidate(1, 1, 2000.0)
        };
        let none = Candidate {
            impactor_mass: None,
            ..candidate(1, 2, 2000.0)
        };
        let s = select(
            &[light, heavy, none],
            &BTreeSet::new(),
            &BTreeMap::new(),
            &c,
        );
        assert_eq!(s.chosen, vec![light]);
        assert_eq!((s.slow, s.unmassed), (1, 1));
    }

    #[test]
    fn a_busy_block_is_skipped() {
        let c = config();
        let all = [candidate(1, 0, 2000.0), candidate(1, 1, 2000.0)];
        let busy = BTreeSet::from([(1, 0)]);
        let s = select(&all, &busy, &BTreeMap::new(), &c);
        assert_eq!(s.duplicate, 1);
        assert_eq!(s.chosen, vec![all[1]]);
    }
}
