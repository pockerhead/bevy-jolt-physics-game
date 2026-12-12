//! Graph operations on a structure after damage: block removal, bond breaking, connected islands
//! with a grounded flag, the damage zone of a sphere, and compound child lists.
//!
//! A [`StructureState`] belongs to the structure it was built from. Passing it to another structure
//! (length mismatch) or an out-of-range ID is a programmer error and panics.

use crate::bonds::BondEnd;
use crate::{Structure, StructureError};
use glam::Vec3;

/// Mutable damage state: which blocks are still present and which bonds are still intact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructureState {
    present: Vec<bool>,
    intact: Vec<bool>,
}

impl StructureState {
    pub fn present(&self, block: u32) -> bool {
        self.present[block as usize]
    }

    pub fn intact(&self, bond: u32) -> bool {
        self.intact[bond as usize]
    }

    /// Removes `block` and breaks every bond incident to it. Idempotent.
    pub fn remove_block(&mut self, structure: &Structure, block: u32) {
        self.check(structure);
        self.present[block as usize] = false;
        for &(_, bond) in structure.neighbours(block) {
            self.intact[bond as usize] = false;
        }
    }

    /// Breaks `bond`. Idempotent.
    pub fn break_bond(&mut self, bond: u32) {
        self.intact[bond as usize] = false;
    }

    fn check(&self, structure: &Structure) {
        assert!(
            self.present.len() == structure.blocks.len()
                && self.intact.len() == structure.bonds.len(),
            "StructureState of {} blocks / {} bonds used with a structure of {} blocks / {} bonds",
            self.present.len(),
            self.intact.len(),
            structure.blocks.len(),
            structure.bonds.len()
        );
    }
}

/// One connected component of present blocks over intact block–block bonds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Island {
    /// Ascending block IDs.
    pub blocks: Vec<u32>,
    /// Some member still has an intact ground bond.
    pub grounded: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Islands {
    /// Island index per block; `None` for removed blocks.
    pub island_of: Vec<Option<u32>>,
    /// Numbered by their smallest block ID, ascending.
    pub islands: Vec<Island>,
}

/// Blocks hit by a damage sphere and the intact bonds that touch them, all lists ascending.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DamageZone {
    pub blocks: Vec<u32>,
    /// Bonds with both ends in the zone.
    pub inner_bonds: Vec<u32>,
    /// Bonds with exactly one end in the zone; the ground counts as outside.
    pub edge_bonds: Vec<u32>,
}

/// One child shape of the building's static compound. `block` is the original block ID, kept
/// across holes, so it can serve as the child's user data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompoundChild {
    pub block: u32,
    /// Local frame.
    pub center: Vec3,
    pub half_extents: Vec3,
}

impl Structure {
    /// Every block present, every bond intact.
    pub fn intact_state(&self) -> StructureState {
        StructureState {
            present: vec![true; self.blocks.len()],
            intact: vec![true; self.bonds.len()],
        }
    }

    /// Connected islands of the present blocks over intact block–block bonds. The ground is not a
    /// shared vertex: two components that both stand on the ground stay two islands.
    pub fn islands(&self, state: &StructureState) -> Islands {
        state.check(self);
        let n = self.blocks.len();
        let mut island_of: Vec<Option<u32>> = vec![None; n];
        let mut grounded = Vec::new();
        let mut stack = Vec::new();
        for seed in 0..n {
            if !state.present[seed] || island_of[seed].is_some() {
                continue;
            }
            let id = grounded.len() as u32;
            let mut on_ground = false;
            island_of[seed] = Some(id);
            stack.push(seed as u32);
            while let Some(block) = stack.pop() {
                for &(end, bond) in self.neighbours(block) {
                    if !state.intact[bond as usize] {
                        continue;
                    }
                    match end {
                        BondEnd::Ground => on_ground = true,
                        BondEnd::Block(other) => {
                            let o = other as usize;
                            if state.present[o] && island_of[o].is_none() {
                                island_of[o] = Some(id);
                                stack.push(other);
                            }
                        }
                    }
                }
            }
            grounded.push(on_ground);
        }
        let mut islands: Vec<Island> = grounded
            .into_iter()
            .map(|grounded| Island {
                blocks: Vec::new(),
                grounded,
            })
            .collect();
        for (block, island) in island_of.iter().enumerate() {
            if let Some(island) = island {
                islands[*island as usize].blocks.push(block as u32);
            }
        }
        Islands { island_of, islands }
    }

    /// Present blocks whose box is within `radius` of `center_local` (closest-point distance,
    /// touching included, radius 0 allowed), and the intact bonds inside and on the edge of that set.
    ///
    /// Boxes are the rest geometry of the structure; debris that has moved is a physics-layer concern.
    pub fn damage_zone(
        &self,
        state: &StructureState,
        center_local: Vec3,
        radius: f32,
    ) -> Result<DamageZone, StructureError> {
        state.check(self);
        if !center_local.is_finite() {
            return Err(StructureError::InvalidQuery(format!(
                "center must be finite, got {center_local}"
            )));
        }
        if !(radius.is_finite() && radius >= 0.0) {
            return Err(StructureError::InvalidQuery(format!(
                "radius must be finite and >= 0, got {radius}"
            )));
        }
        // f64: squares of finite f32 distances and radii can overflow f32 to infinity.
        let r2 = f64::from(radius) * f64::from(radius);
        let distance_squared = |b: &crate::Block| -> f64 {
            let (lo, hi) = (b.min(), b.max());
            (0..3)
                .map(|k| {
                    let c = f64::from(center_local[k]);
                    let d = c - c.clamp(f64::from(lo[k]), f64::from(hi[k]));
                    d * d
                })
                .sum()
        };
        let mut in_zone = vec![false; self.blocks.len()];
        let mut zone = DamageZone::default();
        for (i, b) in self.blocks.iter().enumerate() {
            if state.present[i] && distance_squared(b) <= r2 {
                in_zone[i] = true;
                zone.blocks.push(i as u32);
            }
        }
        for &block in &zone.blocks {
            for &(end, bond) in self.neighbours(block) {
                if !state.intact[bond as usize] {
                    continue;
                }
                match end {
                    BondEnd::Block(other) if in_zone[other as usize] => zone.inner_bonds.push(bond),
                    _ => zone.edge_bonds.push(bond),
                }
            }
        }
        zone.inner_bonds.sort_unstable();
        zone.inner_bonds.dedup();
        zone.edge_bonds.sort_unstable();
        Ok(zone)
    }

    /// [`Self::damage_zone`] with the center given in the world frame.
    pub fn damage_zone_world(
        &self,
        state: &StructureState,
        center_world: Vec3,
        radius: f32,
    ) -> Result<DamageZone, StructureError> {
        self.damage_zone(state, self.frame.to_local(center_world), radius)
    }

    /// Children of the static compound for the blocks set in `in_compound`, in ascending block ID.
    /// The consumer combines the mask with presence. Panics if the mask length is not the block count.
    pub fn compound_children(&self, in_compound: &[bool]) -> Vec<CompoundChild> {
        assert_eq!(
            in_compound.len(),
            self.blocks.len(),
            "compound mask length must equal the block count"
        );
        self.blocks
            .iter()
            .zip(in_compound)
            .enumerate()
            .filter(|&(_, (_, &keep))| keep)
            .map(|(i, (b, _))| CompoundChild {
                block: i as u32,
                center: b.center,
                half_extents: b.half_extents,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bonds::tests::boxed;
    use crate::{BlockKind, Quat, Vec2};
    use crate::{Bond, BondKind, Contact, Frame};

    /// A structure of `n` unit blocks spaced along X and the given bonds; geometry is irrelevant.
    fn graph(n: u32, edges: &[(u32, BondEnd)]) -> Structure {
        let blocks = (0..n)
            .map(|i| {
                boxed(
                    BlockKind::Column,
                    0,
                    Vec3::new(3.0 * i as f32, 0.0, 0.0),
                    Vec3::ONE,
                )
            })
            .collect();
        let contact = Contact {
            normal_axis: 0,
            size: Vec2::ONE,
            area: 1.0,
            anchor: Vec3::ZERO,
        };
        let mut bonds: Vec<Bond> = edges
            .iter()
            .map(|&(a, b)| Bond {
                a,
                b,
                kind: if b == BondEnd::Ground {
                    BondKind::Ground
                } else {
                    BondKind::Vertical
                },
                contact,
                static_load: 0.0,
                max_force: 0.0,
                max_torque: 0.0,
            })
            .collect();
        bonds.sort_by_key(|b| (b.a, b.b));
        let frame = Frame {
            translation: Vec3::ZERO,
            rotation: Quat::IDENTITY,
        };
        Structure::from_parts(frame, blocks, bonds)
    }

    fn partition(s: &Structure, state: &StructureState) -> Vec<(Vec<u32>, bool)> {
        s.islands(state)
            .islands
            .into_iter()
            .map(|i| (i.blocks, i.grounded))
            .collect()
    }

    const G: BondEnd = BondEnd::Ground;
    const fn b(i: u32) -> BondEnd {
        BondEnd::Block(i)
    }

    #[test]
    fn empty_and_all_removed() {
        let s = graph(0, &[]);
        assert_eq!(partition(&s, &s.intact_state()), vec![]);
        let s = graph(3, &[(0, G), (0, b(1)), (1, b(2))]);
        let mut st = s.intact_state();
        for i in 0..3 {
            st.remove_block(&s, i);
        }
        let islands = s.islands(&st);
        assert!(islands.islands.is_empty());
        assert_eq!(islands.island_of, vec![None; 3]);
        assert!((0..3).all(|i| !st.intact(i)));
    }

    #[test]
    fn isolated_node_and_chain() {
        // 0–1–2 chain on the ground through 0; 3 isolated.
        let s = graph(4, &[(0, G), (0, b(1)), (1, b(2))]);
        assert_eq!(
            partition(&s, &s.intact_state()),
            vec![(vec![0, 1, 2], true), (vec![3], false)]
        );
        let mut st = s.intact_state();
        st.remove_block(&s, 1);
        assert_eq!(
            partition(&s, &st),
            vec![(vec![0], true), (vec![2], false), (vec![3], false)]
        );
        assert_eq!(
            s.islands(&st).island_of,
            vec![Some(0), None, Some(1), Some(2)]
        );
    }

    #[test]
    fn cycle_keeps_alternate_route() {
        // Ring 0–1–2–3–0, grounded through 0.
        let s = graph(4, &[(0, G), (0, b(1)), (1, b(2)), (2, b(3)), (0, b(3))]);
        let mut st = s.intact_state();
        // Bond order: 0–G, 0–1, 0–3, 1–2, 2–3.
        st.break_bond(3); // 1–2
        assert_eq!(partition(&s, &st), vec![(vec![0, 1, 2, 3], true)]);
        st.break_bond(4); // 2–3
        assert_eq!(
            partition(&s, &st),
            vec![(vec![0, 1, 3], true), (vec![2], false)]
        );
    }

    #[test]
    fn two_grounded_components_stay_two_islands() {
        let s = graph(4, &[(0, G), (0, b(1)), (2, G), (2, b(3))]);
        assert_eq!(
            partition(&s, &s.intact_state()),
            vec![(vec![0, 1], true), (vec![2, 3], true)]
        );
    }

    #[test]
    fn broken_ground_bond_ungrounds() {
        let s = graph(2, &[(0, G), (0, b(1))]);
        let mut st = s.intact_state();
        st.break_bond(0);
        assert_eq!(partition(&s, &st), vec![(vec![0, 1], false)]);
    }

    #[test]
    fn repeated_removals_are_idempotent() {
        let s = graph(3, &[(0, G), (0, b(1)), (1, b(2)), (2, G)]);
        let mut st = s.intact_state();
        st.remove_block(&s, 1);
        let once = st.clone();
        st.remove_block(&s, 1);
        st.break_bond(1);
        assert_eq!(st, once);
        assert!(!st.present(1) && st.present(0) && st.intact(0));
        assert_eq!(partition(&s, &st), vec![(vec![0], true), (vec![2], true)]);
    }

    #[test]
    #[should_panic(expected = "StructureState of")]
    fn foreign_state_panics() {
        let s = graph(2, &[(0, G)]);
        let other = graph(3, &[]);
        s.islands(&other.intact_state());
    }

    #[test]
    fn damage_zone_on_a_chain() {
        // Blocks are unit boxes at x = 0, 3, 6, 9 (faces at ±1).
        let s = graph(4, &[(0, G), (0, b(1)), (1, b(2)), (2, b(3))]);
        let st = s.intact_state();
        let z = s.damage_zone(&st, Vec3::new(4.5, 0.0, 0.0), 0.5).unwrap();
        assert_eq!(z.blocks, vec![1, 2]); // both touched exactly at x = 4 and x = 5
        assert_eq!(z.inner_bonds, vec![2]);
        assert_eq!(z.edge_bonds, vec![1, 3]);
        let z = s.damage_zone(&st, Vec3::new(0.0, 0.0, 0.0), 0.0).unwrap();
        assert_eq!(z.blocks, vec![0]);
        assert_eq!(z.edge_bonds, vec![0, 1]); // ground counts as outside
        assert!(s.damage_zone(&st, Vec3::ZERO, -1.0).is_err());
        assert!(s.damage_zone(&st, Vec3::NAN, 1.0).is_err());
    }

    #[test]
    fn damage_zone_far_sphere_does_not_overflow() {
        // In f32 both squares are infinite and `inf <= inf` would take every block.
        let s = graph(4, &[(0, G), (0, b(1)), (1, b(2)), (2, b(3))]);
        let st = s.intact_state();
        let z = s.damage_zone(&st, Vec3::new(1e30, 0.0, 0.0), 1e20).unwrap();
        assert!(z.blocks.is_empty(), "{:?}", z.blocks);
        let z = s.damage_zone(&st, Vec3::new(1e30, 0.0, 0.0), 1e30).unwrap();
        assert_eq!(z.blocks, vec![0, 1, 2, 3]);
    }

    #[test]
    fn compound_children_keep_ids() {
        let s = graph(3, &[]);
        let ids: Vec<u32> = s
            .compound_children(&[true, false, true])
            .iter()
            .map(|c| c.block)
            .collect();
        assert_eq!(ids, vec![0, 2]);
        assert!(s.compound_children(&[false; 3]).is_empty());
    }

    #[test]
    #[should_panic(expected = "compound mask length")]
    fn compound_short_mask_panics() {
        graph(3, &[]).compound_children(&[true; 2]);
    }

    #[test]
    #[should_panic(expected = "compound mask length")]
    fn compound_long_mask_panics() {
        graph(3, &[]).compound_children(&[true; 4]);
    }
}
