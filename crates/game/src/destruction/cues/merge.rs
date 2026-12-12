//! The pure part of the cue derivation: merge keys, facts, their stable sort, the merges, the
//! per-kind rules, and the cut and mirror rules (module docs of `cues`).

use super::{CollapseCue, CueConfig, CueKind, CueStats};
use crate::destruction::damage::BlockHome;
use bevy::math::DVec3;
use bevy::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use structure::{BondEnd, Frame, Material};

/// A body of a building that holds blocks: the static compound (`island_first` `None`) or an island
/// body, keyed by its smallest block id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BodyKey {
    pub building: u64,
    pub island_first: Option<u32>,
}

/// The last field of a merge key: a cell of H's frame, or a part's smallest block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Slot {
    Cell([i32; 3]),
    Part(u32),
}

/// The full merge key; unique per merge, so it orders the emission totally.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct MergeKey {
    pub(super) step: u64,
    pub(super) kind: CueKind,
    pub(super) body: BodyKey,
    pub(super) material: u8,
    pub(super) slot: Slot,
}

/// How a merge's direction is found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Heading {
    /// `outward` of the mean position in H's frame.
    Outward,
    /// The weighted mean velocity (`outward` if it is shorter than 1e-3 m/s).
    Velocity,
    /// The weighted mean of the samples' signed directions (up if it vanishes).
    Along,
}

/// One weighted position of a fact (H's frame if the fact is local, else world) and its heading
/// vector (a velocity, a signed direction or zero).
#[derive(Clone, Copy, Debug)]
pub(super) struct Sample {
    pub(super) p: Vec3,
    pub(super) w: f64,
    pub(super) h: Vec3,
}

/// One contact load kept by the stash: its kind, hit body, the hit block's material, the cell of its
/// impulse-weighted point in H's frame, its points (world, N·s) and its direction into the hit body
/// with the sign the cue takes.
#[derive(Clone, Debug, PartialEq)]
pub struct ContactFact {
    pub step: u64,
    pub kind: CueKind,
    pub body: BodyKey,
    pub material: Material,
    pub block: u32,
    pub cell: [i32; 3],
    pub points: Vec<(Vec3, f32)>,
    pub direction: Vec3,
    pub sign: f32,
}

impl ContactFact {
    /// The stable tie-break of facts with the same merge key and block: direction and point bits.
    fn bits(&self) -> Vec<u32> {
        let mut out: Vec<u32> = self.direction.to_array().map(f32::to_bits).to_vec();
        for (p, j) in &self.points {
            out.extend(p.to_array().map(f32::to_bits));
            out.push(j.to_bits());
        }
        out
    }

    pub(super) fn into_fact(self) -> Fact {
        let samples = self
            .points
            .iter()
            .map(|&(p, j)| Sample {
                p,
                w: f64::from(j),
                h: self.direction * self.sign,
            })
            .collect();
        Fact {
            key: MergeKey {
                step: self.step,
                kind: self.kind,
                body: self.body,
                material: self.material as u8,
                slot: Slot::Cell(self.cell),
            },
            id: self.block,
            tie: self.bits(),
            material: self.material,
            frame: None,
            heading: Heading::Along,
            magnitude: self.points.iter().map(|p| f64::from(p.1)).sum(),
            spread: self.points.iter().map(|&(p, _)| (p, 0.0)).collect(),
            samples,
        }
    }
}

/// One fact before the merge. `frame` is H's frame when the positions are in it (`None`: world).
#[derive(Clone, Debug)]
pub(super) struct Fact {
    pub(super) key: MergeKey,
    /// Bond (Break) or block id.
    pub(super) id: u32,
    pub(super) tie: Vec<u32>,
    pub(super) material: Material,
    pub(super) frame: Option<Frame>,
    pub(super) heading: Heading,
    pub(super) magnitude: f64,
    pub(super) samples: Vec<Sample>,
    /// Points with a pad (m) whose distance from the mean, plus the pad, bounds the extent.
    pub(super) spread: Vec<(Vec3, f32)>,
}

impl Fact {
    fn order(&self) -> (MergeKey, u32, &[u32]) {
        (self.key, self.id, &self.tie)
    }
}

/// The facts of one merge key, accumulated in `f64` in the facts' sorted order.
#[derive(Clone, Debug)]
pub(super) struct Merge {
    material: Material,
    frame: Option<Frame>,
    heading: Heading,
    facts: u64,
    key: u32,
    magnitude: f64,
    weight: f64,
    sum: DVec3,
    heading_sum: DVec3,
    speed_sum: f64,
    spread: Vec<(Vec3, f32)>,
}

impl Merge {
    fn new(f: &Fact) -> Self {
        Self {
            material: f.material,
            frame: f.frame,
            heading: f.heading,
            facts: 0,
            key: f.id,
            magnitude: 0.0,
            weight: 0.0,
            sum: DVec3::ZERO,
            heading_sum: DVec3::ZERO,
            speed_sum: 0.0,
            spread: Vec::new(),
        }
    }

    fn add(&mut self, f: Fact) {
        self.facts += 1;
        self.key = self.key.min(f.id);
        self.magnitude += f.magnitude;
        for s in &f.samples {
            self.weight += s.w;
            self.sum += s.p.as_dvec3() * s.w;
            self.heading_sum += s.h.as_dvec3() * s.w;
            self.speed_sum += f64::from(s.h.length()) * s.w;
        }
        self.spread.extend(f.spread);
    }

    /// The cue of this merge.
    fn cue(&self, key: &MergeKey) -> CollapseCue {
        let mean = if self.weight > 0.0 {
            (self.sum / self.weight).as_vec3()
        } else {
            let n = self.spread.len().max(1) as f32;
            self.spread.iter().map(|s| s.0).sum::<Vec3>() / n
        };
        let extent = self
            .spread
            .iter()
            .map(|&(p, pad)| p.distance(mean) + pad)
            .fold(0.0, f32::max);
        let (position, local) = match self.frame {
            Some(frame) => (frame.to_world(mean), mean),
            None => (mean, mean),
        };
        let frame = self.frame.unwrap_or(Frame {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
        });
        let mean_heading = if self.weight > 0.0 {
            (self.heading_sum / self.weight).as_vec3()
        } else {
            Vec3::ZERO
        };
        let direction = match self.heading {
            Heading::Outward => outward(&frame, local),
            Heading::Velocity if mean_heading.length() < 1e-3 => outward(&frame, local),
            Heading::Velocity => mean_heading.normalize(),
            Heading::Along => mean_heading.try_normalize().unwrap_or(Vec3::Y),
        };
        let speed = if key.kind == CueKind::Fragment && self.weight > 0.0 {
            (self.speed_sum / self.weight) as f32
        } else {
            0.0
        };
        CollapseCue {
            step: key.step,
            kind: key.kind,
            material: self.material,
            building: key.body.building,
            key: self.key,
            position,
            direction,
            speed,
            magnitude: self.magnitude as f32,
            extent,
        }
    }
}

/// The cell of `local` (H's frame) for cells of edge `cell_m`.
pub fn cell_of(local: Vec3, cell_m: f32) -> [i32; 3] {
    (local / cell_m).floor().to_array().map(|c| c as i32)
}

/// The horizontal direction from H's local y axis through `local`, in world; up if `local` lies on
/// the axis.
pub fn outward(frame: &Frame, local: Vec3) -> Vec3 {
    let h = Vec3::new(local.x, 0.0, local.z);
    if h.length() < 1e-3 {
        Vec3::Y
    } else {
        frame.rotation * h.normalize()
    }
}

/// Whether block `c` (home `c_home`) counts as attached to H (home `h_home`) for the cut rule: it
/// leaves in the same `Separated` entry (`in_entry`), or it was in H and is not leaving in an
/// earlier op (blocks keep their home until their commit).
pub fn attached_before(
    c_home: BlockHome,
    h_home: BlockHome,
    leaving: bool,
    in_entry: bool,
) -> bool {
    in_entry || (c_home == h_home && !leaving)
}

/// The cut bonds of `part` (ascending ids): its bonds to blocks outside it that `attached` names
/// (attached to H before the decision, or leaving in another part of the same entry), and its
/// ground bonds when H is the compound.
pub fn cut_bonds<'a>(
    neighbours: impl Fn(u32) -> &'a [(BondEnd, u32)],
    part: &BTreeSet<u32>,
    attached: impl Fn(u32) -> bool,
    h_is_compound: bool,
) -> Vec<u32> {
    let mut out = BTreeSet::new();
    for &p in part {
        for &(end, bond) in neighbours(p) {
            let cut = match end {
                BondEnd::Ground => h_is_compound,
                BondEnd::Block(c) => !part.contains(&c) && attached(c),
            };
            if cut {
                out.insert(bond);
            }
        }
    }
    out.into_iter().collect()
}

/// One side of a contact pair: the hit body, the impactor, the hit body's key, whether the hit
/// body is a static compound and whether the impactor is a building body.
#[derive(Clone, Copy, Debug)]
pub struct Side {
    pub hit: Entity,
    pub impactor: Entity,
    pub key: BodyKey,
    pub compound: bool,
    pub impactor_building: bool,
}

/// Which sides to keep (module docs, mirror rule): a side whose impactor is a building body and
/// whose reverse side is present is dropped unless it is the compound's side of a compound/island
/// pair, or the smaller key's side of an island/island pair.
pub fn canonical_sides(sides: &[Side]) -> Vec<bool> {
    let by_pair: BTreeMap<(Entity, Entity), (BodyKey, bool)> = sides
        .iter()
        .map(|s| ((s.hit, s.impactor), (s.key, s.compound)))
        .collect();
    sides
        .iter()
        .map(|s| {
            if !s.impactor_building {
                return true;
            }
            let Some(&(reverse_key, reverse_compound)) = by_pair.get(&(s.impactor, s.hit)) else {
                return true;
            };
            match (s.compound, reverse_compound) {
                (true, _) => true,
                (false, true) => false,
                (false, false) => s.key < reverse_key,
            }
        })
        .collect()
}

/// Sorts `facts` by stable data and merges them in that order.
pub(super) fn merge(mut facts: Vec<Fact>) -> BTreeMap<MergeKey, Merge> {
    facts.sort_by(|a, b| a.order().cmp(&b.order()));
    let mut merges: BTreeMap<MergeKey, Merge> = BTreeMap::new();
    for f in facts {
        merges.entry(f.key).or_insert_with(|| Merge::new(&f)).add(f);
    }
    merges
}

/// The per-kind rules (module docs): drops below `min`, keeps the `max_per_tick` largest, counts
/// every drop in fact units; returns the cues in merge-key order.
pub(super) fn finish(
    merges: BTreeMap<MergeKey, Merge>,
    rules: &CueConfig,
    stats: &mut CueStats,
) -> Vec<CollapseCue> {
    let mut kept: Vec<(MergeKey, Merge)> = Vec::new();
    for kind in CueKind::ALL {
        let rule = rules.rule(kind);
        let s = stats.kind_mut(kind);
        let mut over: Vec<(MergeKey, &Merge)> = Vec::new();
        for (k, m) in merges.iter().filter(|(k, _)| k.kind == kind) {
            if m.magnitude < f64::from(rule.min) {
                s.below_min += m.magnitude;
            } else {
                over.push((*k, m));
            }
        }
        over.sort_by(|a, b| b.1.magnitude.total_cmp(&a.1.magnitude).then(a.0.cmp(&b.0)));
        for (i, (k, m)) in over.into_iter().enumerate() {
            if i < rule.max_per_tick as usize {
                kept.push((k, m.clone()));
            } else {
                s.capped += m.magnitude;
            }
        }
    }
    kept.sort_by_key(|k| k.0);
    kept.iter().map(|(k, m)| m.cue(k)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::destruction::cues::{CueBits, CueRule};

    fn rules(max_per_tick: u32, min: f32) -> CueConfig {
        let rule = CueRule { min, max_per_tick };
        CueConfig {
            cell_m: 2.0,
            breaks: rule,
            fragments: rule,
            separations: rule,
            splits: rule,
            landings: rule,
            impacts: rule,
        }
    }

    fn body() -> BodyKey {
        BodyKey {
            building: 7,
            island_first: None,
        }
    }

    fn frame() -> Frame {
        Frame {
            translation: Vec3::new(10.0, 0.0, -4.0),
            rotation: Quat::from_rotation_y(0.7),
        }
    }

    /// A Break fact of `bond` at `anchor` in cell `cell`.
    fn bond(bond: u32, cell: i32, anchor: Vec3) -> Fact {
        Fact {
            key: MergeKey {
                step: 3,
                kind: CueKind::Break,
                body: body(),
                material: Material::Concrete as u8,
                slot: Slot::Cell([cell, 0, 0]),
            },
            id: bond,
            tie: Vec::new(),
            material: Material::Concrete,
            frame: Some(frame()),
            heading: Heading::Outward,
            magnitude: 1.0,
            samples: vec![Sample {
                p: anchor,
                w: 1.0,
                h: Vec3::ZERO,
            }],
            spread: vec![(anchor, 0.0)],
        }
    }

    fn contact(points: Vec<(Vec3, f32)>, direction: Vec3) -> ContactFact {
        ContactFact {
            step: 3,
            kind: CueKind::Landing,
            body: body(),
            material: Material::Concrete,
            block: 5,
            cell: [1, 2, 3],
            points,
            direction,
            sign: -1.0,
        }
    }

    fn bits(cues: &[CollapseCue]) -> Vec<CueBits> {
        cues.iter().map(CollapseCue::bits).collect()
    }

    #[test]
    fn finish_keeps_the_largest_and_counts_the_rest_in_fact_units() {
        // Cells 0, 1, 2 with 1, 2, 3 bonds.
        let mut facts = Vec::new();
        let mut id = 0;
        for cell in 0..3 {
            for _ in 0..=cell {
                facts.push(bond(id, cell, Vec3::new(cell as f32, 1.0, 0.5)));
                id += 1;
            }
        }
        let mut stats = CueStats::default();
        let cues = finish(merge(facts.clone()), &rules(1, 1.5), &mut stats);
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].magnitude, 3.0);
        assert_eq!(cues[0].key, 3, "the smallest bond of the merge");
        let s = stats.kind(CueKind::Break);
        assert_eq!((s.below_min, s.capped), (1.0, 2.0));
        // Emitted in merge-key order, not by size.
        let mut stats = CueStats::default();
        let cues = finish(merge(facts), &rules(8, 0.0), &mut stats);
        let mags: Vec<f32> = cues.iter().map(|c| c.magnitude).collect();
        assert_eq!(mags, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn reversed_facts_give_bit_equal_cues() {
        let facts: Vec<Fact> = (0..9)
            .map(|i| {
                let p = Vec3::new(0.1 * i as f32, 3.3, -0.7 * i as f32);
                bond(i, (i % 2) as i32, p)
            })
            .collect();
        let mut reversed = facts.clone();
        reversed.reverse();
        let mut stats = CueStats::default();
        let a = finish(merge(facts), &rules(64, 0.0), &mut stats);
        let b = finish(merge(reversed), &rules(64, 0.0), &mut stats);
        assert_eq!(a.len(), 2);
        assert_eq!(bits(&a), bits(&b));
    }

    #[test]
    fn facts_in_any_order_give_bit_equal_cues() {
        // Anchors whose f64 sum depends on the order: 1e16 + 1 rounds back to 1e16, 1 + 1 + 1e16
        // does not.
        let xs = [1.0e16, 1.0, 1.0, -1.0e16];
        let facts: Vec<Fact> = (0u32..)
            .zip(xs)
            .map(|(i, x)| bond(i, 0, Vec3::new(x, 0.0, 0.0)))
            .collect();
        let mut stats = CueStats::default();
        let first = bits(&finish(merge(facts.clone()), &rules(64, 0.0), &mut stats));
        assert_eq!(first.len(), 1);
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    let d = 6 - a - b - c;
                    if a == b || a == c || b == c || !(0..4).contains(&d) {
                        continue;
                    }
                    let order = [a, b, c, d].map(|i| facts[i as usize].clone()).to_vec();
                    let cues = finish(merge(order), &rules(64, 0.0), &mut stats);
                    assert_eq!(bits(&cues), first, "order {a}{b}{c}{d}");
                }
            }
        }
    }

    #[test]
    fn two_impactors_in_one_merge_give_the_same_bits_in_either_order() {
        // Values whose sums depend on the order.
        let x = contact(
            vec![
                (Vec3::new(1.0e-3, 2.0, 3.0), 1.0e7),
                (Vec3::new(0.3, 2.1, 3.0), 0.1),
            ],
            Vec3::new(0.0, -1.0, 0.0),
        );
        let y = contact(
            vec![
                (Vec3::new(0.7, 1.9, 2.9), 3.3),
                (Vec3::new(0.2, 2.2, 3.1), 1.0e-3),
            ],
            Vec3::new(0.1, -0.99, 0.0).normalize(),
        );
        let mut stats = CueStats::default();
        let a = finish(
            merge(vec![x.clone().into_fact(), y.clone().into_fact()]),
            &rules(64, 0.0),
            &mut stats,
        );
        let b = finish(
            merge(vec![y.into_fact(), x.into_fact()]),
            &rules(64, 0.0),
            &mut stats,
        );
        assert_eq!(a.len(), 1, "one merge");
        assert_eq!(bits(&a), bits(&b));
        assert!(
            a[0].direction.y > 0.9,
            "out of the hit body: {:?}",
            a[0].direction
        );
    }

    /// Blocks 0-1-2 stacked on the ground: bonds 0 (0, ground), 1 (0, 1), 2 (1, 2).
    fn column() -> Vec<Vec<(BondEnd, u32)>> {
        vec![
            vec![(BondEnd::Ground, 0), (BondEnd::Block(1), 1)],
            vec![(BondEnd::Block(0), 1), (BondEnd::Block(2), 2)],
            vec![(BondEnd::Block(1), 2)],
        ]
    }

    #[test]
    fn a_two_block_part_of_a_column_has_one_cut_bond() {
        let adj = column();
        let part: BTreeSet<u32> = [1, 2].into();
        let cut = cut_bonds(|b| &adj[b as usize], &part, |_| true, true);
        assert_eq!(cut, vec![1]);
        let low: BTreeSet<u32> = [0].into();
        let ground = cut_bonds(|b| &adj[b as usize], &low, |_| true, true);
        assert_eq!(ground, vec![0, 1]);
        let island = cut_bonds(|b| &adj[b as usize], &low, |_| true, false);
        assert_eq!(island, vec![1]);
    }

    #[test]
    fn the_cut_ignores_gone_and_earlier_leaving_blocks() {
        let adj = column();
        let part: BTreeSet<u32> = [1, 2].into();
        let h = BlockHome::Static;
        let cut = |home: BlockHome, leaving: bool, in_entry: bool| {
            cut_bonds(
                |b| &adj[b as usize],
                &part,
                |_| attached_before(home, h, leaving, in_entry),
                true,
            )
        };
        assert!(cut(BlockHome::Gone, false, false).is_empty());
        assert!(cut(BlockHome::Static, true, false).is_empty());
        assert_eq!(cut(BlockHome::Static, true, true), vec![1]);
        assert_eq!(cut(BlockHome::Static, false, false), vec![1]);
    }

    fn side(hit: u32, impactor: u32, key: (u64, Option<u32>), compound: bool) -> Side {
        Side {
            hit: Entity::from_raw_u32(hit).unwrap(),
            impactor: Entity::from_raw_u32(impactor).unwrap(),
            key: BodyKey {
                building: key.0,
                island_first: key.1,
            },
            compound,
            impactor_building: true,
        }
    }

    #[test]
    fn mirror_sides_keep_one_canonical_side() {
        // Compound 1 / island 2: the compound side; islands 3 (first block 4) / 5 (first block 9):
        // the smaller key; a lone island side on the ground (6) stays; a thrown ball (8) stays.
        let mut ball = side(1, 8, (1, None), true);
        ball.impactor_building = false;
        let sides = [
            side(1, 2, (1, None), true),
            side(2, 1, (1, Some(0)), false),
            side(3, 5, (1, Some(4)), false),
            side(5, 3, (1, Some(9)), false),
            side(2, 6, (1, Some(0)), false),
            ball,
        ];
        assert_eq!(
            canonical_sides(&sides),
            vec![true, false, true, false, true, true]
        );
    }

    #[test]
    fn cells_and_outward() {
        assert_eq!(cell_of(Vec3::new(-0.1, 3.9, 4.0), 2.0), [-1, 1, 2]);
        let f = frame();
        let out = outward(&f, Vec3::new(3.0, 7.0, 0.0));
        assert!((out - f.rotation * Vec3::X).length() < 1e-6);
        assert_eq!(outward(&f, Vec3::new(0.0, 5.0, 0.0)), Vec3::Y);
    }
}
