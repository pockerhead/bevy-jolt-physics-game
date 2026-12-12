//! The cue systems (module docs of `cues`): the contact stash and the derivation of the tick's facts.

use super::merge::{
    BodyKey, ContactFact, Fact, Heading, MergeKey, Sample, Side, Slot, attached_before,
    canonical_sides, cell_of, cut_bonds, finish, merge,
};
use super::{CollapseCue, CueKind, CueRecord, CueState, CueStats};
use crate::destruction::DestructibleStructure;
use crate::destruction::config::DestructionConfig;
use crate::destruction::damage::{BlockHome, BuildingDamage, DestructionLog, LogEntry};
use crate::destruction::islands::IslandRoot;
use crate::destruction::stress::{BuildingStress, DetachOp, StressContacts, WholeBodyState};
use bevy::math::DVec3;
use bevy::prelude::*;
use oxijolt_bevy::StableId;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;
use structure::{Frame, Material, Structure};

/// A root's data the derivation reads.
struct Root<'a> {
    entity: Entity,
    id: u64,
    structure: &'a Structure,
    damage: Option<&'a BuildingDamage>,
    stress: Option<&'a BuildingStress>,
}

impl Root<'_> {
    /// A root without `BuildingDamage` (its first hit's insert not applied yet) is all static.
    fn home(&self, block: u32) -> BlockHome {
        self.damage
            .map_or(BlockHome::Static, |d| d.home[block as usize])
    }

    fn material(&self, block: u32) -> Material {
        self.structure.blocks()[block as usize].material
    }
}

/// The smallest block of every island body of `damage`.
fn island_firsts(damage: Option<&BuildingDamage>) -> BTreeMap<Entity, u32> {
    let mut out = BTreeMap::new();
    for (block, home) in (0u32..).zip(damage.map_or(&[][..], |d| &d.home)) {
        if let BlockHome::Island(e) = *home {
            out.entry(e).or_insert(block);
        }
    }
    out
}

/// H of a block home: its key and frame; `None` for a zone, rubble or gone block, or an island
/// body without a pose.
fn holder(
    root: &Root,
    firsts: &BTreeMap<Entity, u32>,
    home: BlockHome,
    pose: impl Fn(Entity) -> Option<Frame>,
) -> Option<(BodyKey, Frame)> {
    match home {
        BlockHome::Static => Some((
            BodyKey {
                building: root.id,
                island_first: None,
            },
            *root.structure.frame(),
        )),
        BlockHome::Island(e) => Some((
            BodyKey {
                building: root.id,
                island_first: Some(*firsts.get(&e)?),
            },
            pose(e)?,
        )),
        BlockHome::Zone(_) | BlockHome::Rubble(_) | BlockHome::Gone => None,
    }
}

/// The op a `Separated` entry pushed: same parent, same parts, not done.
fn op_of<'a>(
    stress: &'a BuildingStress,
    parent: Option<Entity>,
    islands: &[Vec<u32>],
    fragments: &[u32],
) -> Option<&'a DetachOp> {
    stress.detaches.iter().find(|op| {
        op.islands.len() == islands.len()
            && op
                .islands
                .iter()
                .zip(islands)
                .all(|(i, b)| !i.done && i.parent == parent && i.blocks == *b)
            && match &op.fragments {
                None => fragments.is_empty(),
                Some(f) => !f.done && f.parent == parent && f.blocks == fragments,
            }
    })
}

/// The facts of one tick's log entries; skipped facts are counted in `skipped` by kind.
fn log_facts(
    entries: &[LogEntry],
    roots: &BTreeMap<u64, Root>,
    pose: &dyn Fn(Entity) -> Option<Frame>,
    cell_m: f32,
    stats: &mut CueStats,
) -> Vec<Fact> {
    let mut facts = Vec::new();
    let mut firsts: BTreeMap<Entity, BTreeMap<Entity, u32>> = BTreeMap::new();
    for entry in entries {
        match entry {
            LogEntry::BondBroken {
                step,
                building,
                bond,
                ..
            } => {
                stats.kind_mut(CueKind::Break).facts += 1;
                let Some(root) = roots.get(building) else {
                    stats.kind_mut(CueKind::Break).skipped += 1;
                    continue;
                };
                let firsts = firsts
                    .entry(root.entity)
                    .or_insert_with(|| island_firsts(root.damage));
                let b = &root.structure.bonds()[*bond as usize];
                let Some((body, frame)) = holder(root, firsts, root.home(b.a), pose) else {
                    stats.kind_mut(CueKind::Break).skipped += 1;
                    continue;
                };
                let anchor = b.contact.anchor;
                let material = root.material(b.a);
                facts.push(Fact {
                    key: MergeKey {
                        step: *step,
                        kind: CueKind::Break,
                        body,
                        material: material as u8,
                        slot: Slot::Cell(cell_of(anchor, cell_m)),
                    },
                    id: *bond,
                    tie: Vec::new(),
                    material,
                    frame: Some(frame),
                    heading: Heading::Outward,
                    magnitude: 1.0,
                    samples: vec![Sample {
                        p: anchor,
                        w: 1.0,
                        h: Vec3::ZERO,
                    }],
                    spread: vec![(anchor, 0.0)],
                });
            }
            LogEntry::Separated {
                step,
                building,
                island,
                islands,
                fragments,
            } => {
                let part_kind = if island.is_some() {
                    CueKind::Split
                } else {
                    CueKind::Separation
                };
                stats.kind_mut(part_kind).facts += islands.len() as u64;
                stats.kind_mut(CueKind::Fragment).facts += fragments.len() as u64;
                let skip_all = |stats: &mut CueStats| {
                    stats.kind_mut(part_kind).skipped += islands.len() as u64;
                    stats.kind_mut(CueKind::Fragment).skipped += fragments.len() as u64;
                };
                let Some(root) = roots.get(building) else {
                    skip_all(stats);
                    continue;
                };
                let firsts = firsts
                    .entry(root.entity)
                    .or_insert_with(|| island_firsts(root.damage));
                let h_home = island.map_or(BlockHome::Static, BlockHome::Island);
                let (Some(stress), Some((body, frame))) =
                    (root.stress, holder(root, firsts, h_home, pose))
                else {
                    skip_all(stats);
                    continue;
                };
                let op = op_of(stress, *island, islands, fragments);
                let entry_blocks: BTreeSet<u32> =
                    islands.iter().flatten().chain(fragments).copied().collect();
                let attached = |c: u32| {
                    attached_before(
                        root.home(c),
                        h_home,
                        stress.leaving.contains_key(&c),
                        entry_blocks.contains(&c),
                    )
                };
                for (i, part) in islands.iter().enumerate() {
                    let ok = op.is_some()
                        && !part.is_empty()
                        && part.iter().all(|&b| root.home(b) == h_home);
                    let Some(island_op) = op.filter(|_| ok).map(|op| &op.islands[i]) else {
                        stats.kind_mut(part_kind).skipped += 1;
                        continue;
                    };
                    let set: BTreeSet<u32> = part.iter().copied().collect();
                    let s = root.structure;
                    let cut = cut_bonds(|b| s.neighbours(b), &set, attached, island.is_none());
                    let (samples, spread): (Vec<Sample>, Vec<(Vec3, f32)>) = if cut.is_empty() {
                        stats.no_cut += 1;
                        part.iter()
                            .map(|&b| {
                                let blk = &s.blocks()[b as usize];
                                let sample = Sample {
                                    p: blk.center,
                                    w: f64::from(blk.mass),
                                    h: Vec3::ZERO,
                                };
                                (sample, (blk.center, blk.half_extents.length()))
                            })
                            .unzip()
                    } else {
                        cut.iter()
                            .map(|&bond| {
                                let p = s.bonds()[bond as usize].contact.anchor;
                                (
                                    Sample {
                                        p,
                                        w: 1.0,
                                        h: Vec3::ZERO,
                                    },
                                    (p, 0.0),
                                )
                            })
                            .unzip()
                    };
                    let material = root.material(part[0]);
                    facts.push(Fact {
                        key: MergeKey {
                            step: *step,
                            kind: part_kind,
                            body,
                            material: material as u8,
                            slot: Slot::Part(part[0]),
                        },
                        id: part[0],
                        tie: Vec::new(),
                        material,
                        frame: Some(frame),
                        heading: Heading::Outward,
                        magnitude: island_op.mass_sum,
                        samples,
                        spread,
                    });
                }
                let pieces = op.and_then(|op| op.fragments.as_ref());
                for &block in fragments {
                    let Some(pieces) = pieces
                        .filter(|_| root.home(block) == h_home)
                        .and_then(|f| f.pieces.get(&block))
                    else {
                        stats.kind_mut(CueKind::Fragment).skipped += 1;
                        continue;
                    };
                    let blk = &root.structure.blocks()[block as usize];
                    facts.push(Fact {
                        key: MergeKey {
                            step: *step,
                            kind: CueKind::Fragment,
                            body,
                            material: blk.material as u8,
                            slot: Slot::Cell(cell_of(blk.center, cell_m)),
                        },
                        id: block,
                        tie: Vec::new(),
                        material: blk.material,
                        frame: Some(frame),
                        heading: Heading::Velocity,
                        magnitude: f64::from(blk.mass),
                        samples: pieces
                            .iter()
                            .map(|p| Sample {
                                p: p.local,
                                w: p.mass,
                                h: p.velocity,
                            })
                            .collect(),
                        spread: vec![(blk.center, blk.half_extents.length())],
                    });
                }
            }
            _ => {}
        }
    }
    facts
}

/// Keeps this tick's contact loads as facts (module docs: mirror rule, kinds). `FixedPostUpdate`,
/// in `DestructionSystems::Impacts` after the collectors, before `advance_stress` drains them.
pub fn stash_contact_cues(
    contacts: Res<StressContacts>,
    whole: Res<WholeBodyState>,
    config: Res<DestructionConfig>,
    roots: Query<(&StableId, &DestructibleStructure, Option<&BuildingDamage>)>,
    islands: Query<Option<&Transform>, With<IslandRoot>>,
    mut state: ResMut<CueState>,
) {
    let loads = &contacts.loads;
    if loads.is_empty() {
        return;
    }
    let mut firsts: BTreeMap<Entity, BTreeMap<Entity, u32>> = BTreeMap::new();
    let mut key_of = |root: Entity, island: Option<Entity>| -> Option<BodyKey> {
        let (id, _, damage) = roots.get(root).ok()?;
        let island_first = match island {
            None => None,
            Some(e) => Some(
                *firsts
                    .entry(root)
                    .or_insert_with(|| island_firsts(damage))
                    .get(&e)?,
            ),
        };
        Some(BodyKey {
            building: id.0,
            island_first,
        })
    };
    let sides: Vec<Side> = loads
        .iter()
        .map(|l| Side {
            hit: l.island.unwrap_or(l.root),
            impactor: l.impactor,
            key: key_of(l.root, l.island).unwrap_or(BodyKey {
                building: l.building,
                island_first: None,
            }),
            compound: l.island.is_none(),
            impactor_building: roots.contains(l.impactor) || islands.contains(l.impactor),
        })
        .collect();
    let keep = canonical_sides(&sides);
    let cell_m = config.cues.cell_m;
    for ((l, side), keep) in loads.iter().zip(&sides).zip(keep) {
        if !keep {
            state.mirrored += 1;
            continue;
        }
        let landing = match l.island {
            Some(i) => whole.is_landing(i, l.impactor),
            None => islands.contains(l.impactor),
        };
        let (kind, sign) = match (landing, l.island.is_some()) {
            (true, true) => (CueKind::Landing, 1.0),
            (true, false) => (CueKind::Landing, -1.0),
            (false, _) => (CueKind::Impact, -1.0),
        };
        let structure = roots.get(l.root).ok().map(|r| &r.1.structure);
        let frame = match l.island {
            None => structure.map(|s| *s.frame()),
            Some(e) => islands.get(e).ok().flatten().map(|t| Frame {
                translation: t.translation,
                rotation: t.rotation,
            }),
        };
        let (Some(structure), Some(frame)) = (structure, frame) else {
            state.skipped[kind.index()] += 1;
            continue;
        };
        if side.key.island_first.is_none() && l.island.is_some() {
            state.skipped[kind.index()] += 1;
            continue;
        }
        let total: f64 = l.points.iter().map(|p| f64::from(p.1)).sum();
        let point = if total > 0.0 {
            let s: DVec3 = l
                .points
                .iter()
                .map(|&(p, j)| p.as_dvec3() * f64::from(j))
                .sum();
            (s / total).as_vec3()
        } else {
            l.points.iter().map(|p| p.0).sum::<Vec3>() / l.points.len().max(1) as f32
        };
        state.stash.push(ContactFact {
            step: l.step,
            kind,
            body: side.key,
            material: structure.blocks()[l.block as usize].material,
            block: l.block,
            cell: cell_of(frame.to_local(point), cell_m),
            points: l.points.clone(),
            direction: l.direction,
            sign,
        });
    }
}

/// The roots `derive_cues` reads.
type CueRoots<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static StableId,
        &'static DestructibleStructure,
        Option<&'static BuildingDamage>,
        Option<&'static BuildingStress>,
    ),
>;

/// Derives this tick's cues (module docs) and writes them. `FixedPostUpdate`, after
/// `DestructionSystems::Advance`. Reads only; the stash is emptied.
#[expect(
    clippy::too_many_arguments,
    reason = "the log, the rule, the buildings, the island poses, the stash, the writer and the recorders"
)]
pub fn derive_cues(
    log: Res<DestructionLog>,
    config: Res<DestructionConfig>,
    roots: CueRoots,
    poses: Query<&Transform, With<IslandRoot>>,
    mut state: ResMut<CueState>,
    mut writer: MessageWriter<CollapseCue>,
    record: Option<ResMut<CueRecord>>,
    mut stats: ResMut<CueStats>,
) {
    let start = Instant::now();
    let state = &mut *state;
    let stats = &mut *stats;
    if log.0.len() < state.log_seen {
        state.log_seen = 0;
    }
    let new = &log.0[state.log_seen..];
    state.log_seen = log.0.len();
    let relevant = new
        .iter()
        .any(|e| matches!(e, LogEntry::BondBroken { .. } | LogEntry::Separated { .. }));
    let mut facts = Vec::new();
    if relevant {
        let by_id: BTreeMap<u64, Root> = roots
            .iter()
            .map(|(entity, id, d, damage, stress)| {
                let root = Root {
                    entity,
                    id: id.0,
                    structure: &d.structure,
                    damage,
                    stress,
                };
                (id.0, root)
            })
            .collect();
        let pose = |e: Entity| {
            poses.get(e).ok().map(|t| Frame {
                translation: t.translation,
                rotation: t.rotation,
            })
        };
        facts = log_facts(new, &by_id, &pose, config.cues.cell_m, stats);
    }
    stats.mirrored += std::mem::take(&mut state.mirrored);
    for kind in CueKind::ALL {
        let skipped = std::mem::take(&mut state.skipped[kind.index()]);
        let s = stats.kind_mut(kind);
        s.facts += skipped;
        s.skipped += skipped;
    }
    for c in state.stash.drain(..) {
        stats.kind_mut(c.kind).facts += 1;
        facts.push(c.into_fact());
    }
    let cues = if facts.is_empty() {
        Vec::new()
    } else {
        finish(merge(facts), &config.cues, stats)
    };
    for c in &cues {
        stats.kind_mut(c.kind).cues += 1;
    }
    if let Some(mut record) = record {
        record.0.extend(cues.iter().cloned());
    }
    writer.write_batch(cues);
    stats.derive_ns = start.elapsed().as_nanos() as u64;
}
