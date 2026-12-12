//! Bonds between touching blocks: face contacts filtered by an exhaustive kind-eligibility table.
//!
//! Columns and slabs form the structural frame; level-0 columns are the only blocks bonded to the
//! ground. Each facade block is a leaf with exactly one attachment bond to its host column, so it can
//! never ground or bridge the frame.

use crate::layout::{Block, BlockKind};
use crate::{StructureConfig, StructureError};
use glam::{Vec2, Vec3};

/// The other end of a bond. `Ground < Block(_)` in the derived order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BondEnd {
    Ground,
    Block(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BondKind {
    /// Level-0 column on the ground.
    Ground,
    /// Column–slab, one on top of the other.
    Vertical,
    /// Slab–slab on the same level, side by side.
    Lateral,
    /// Facade block to its host column.
    Attachment,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    /// Local axis of the contact normal: 0 = X, 1 = Y, 2 = Z.
    pub normal_axis: u8,
    /// Contact rectangle on the two other axes, in ascending axis order, m.
    pub size: Vec2,
    /// m².
    pub area: f32,
    /// Rectangle center at mid-separation, local frame.
    pub anchor: Vec3,
}

/// A breakable bond. `a` is the smaller block ID; thresholds are in N and N·m.
///
/// The thresholds carry no timestep factor. Jolt 5.6 ("Breakable Constraints") leaves the
/// impulse-to-force conversion to the application: the physics consumer divides the constraint's
/// lambda by the collision-substep duration before comparing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bond {
    pub a: u32,
    pub b: BondEnd,
    pub kind: BondKind,
    pub contact: Contact,
    /// Deterministic weight-above estimate carried by this bond, N.
    pub static_load: f32,
    pub max_force: f32,
    pub max_torque: f32,
}

/// Per-axis box separation: the gap when positive, minus the overlap length when negative.
pub(crate) fn separation(a: &Block, b: &Block) -> Vec3 {
    a.min().max(b.min()) - a.max().min(b.max())
}

/// Face contact of two blocks: on exactly one axis the separation lies in `[0, gap + tolerance]`
/// and on both other axes the overlap is at least `min_contact_overlap`.
pub(crate) fn face_contact(a: &Block, b: &Block, cfg: &StructureConfig) -> Option<Contact> {
    let sep = separation(a, b);
    let reach = cfg.gap + cfg.contact_tolerance;
    let axis = (0..3).find(|&k| (0.0..=reach).contains(&sep[k]))?;
    let others = match axis {
        0 => [1, 2],
        1 => [0, 2],
        _ => [0, 1],
    };
    if others.iter().any(|&k| -sep[k] < cfg.min_contact_overlap) {
        return None;
    }
    let lo = a.min().max(b.min());
    let hi = a.max().min(b.max());
    // On the normal axis lo/hi are the two faces, so the midpoint is at mid-separation.
    let anchor = (lo + hi) / 2.0;
    let size = Vec2::new(-sep[others[0]], -sep[others[1]]);
    Some(Contact {
        normal_axis: axis as u8,
        size,
        area: size.x * size.y,
        anchor,
    })
}

/// Bond kind a pair of blocks may form when their faces touch (`None` = never bonded).
fn eligibility(ia: u32, a: &Block, ib: u32, b: &Block) -> Option<BondKind> {
    use BlockKind::*;
    match (a.kind, b.kind) {
        (Column, Slab) | (Slab, Column) => Some(BondKind::Vertical),
        (Slab, Slab) if a.level == b.level => Some(BondKind::Lateral),
        (Slab, Slab) | (Column, Column) => None,
        (WallPanel | Window, Column) if a.host == Some(ib) => Some(BondKind::Attachment),
        (Column, WallPanel | Window) if b.host == Some(ia) => Some(BondKind::Attachment),
        (WallPanel | Window, _) | (_, WallPanel | Window) => None,
    }
}

/// Index range of each level; blocks are level-major.
fn level_ranges(blocks: &[Block]) -> Vec<std::ops::Range<usize>> {
    let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
    for (i, b) in blocks.iter().enumerate() {
        let level = b.level as usize;
        assert!(
            level + 1 >= ranges.len(),
            "blocks must be level-major (block {i})"
        );
        while ranges.len() <= level {
            ranges.push(i..i);
        }
        ranges[level].end = i + 1;
    }
    ranges
}

/// Geometric bonds of `blocks` in canonical `(a, b)` order, loads and thresholds still zero.
pub(crate) fn find_bonds(
    blocks: &[Block],
    cfg: &StructureConfig,
) -> Result<Vec<Bond>, StructureError> {
    let ranges = level_ranges(blocks);
    let reach = cfg.gap + cfg.contact_tolerance;
    let mut bonds = Vec::new();
    let mut attachments = vec![0u32; blocks.len()];
    for (level, range) in ranges.iter().enumerate() {
        let end = ranges.get(level + 1).map_or(range.end, |next| next.end);
        for ia in range.clone() {
            let a = &blocks[ia];
            let id_a = ia as u32;
            if a.kind == BlockKind::Column && a.level == 0 && a.min().y <= reach {
                let size = Vec2::new(2.0 * a.half_extents.x, 2.0 * a.half_extents.z);
                bonds.push(zero_bond(
                    id_a,
                    BondEnd::Ground,
                    BondKind::Ground,
                    Contact {
                        normal_axis: 1,
                        size,
                        area: size.x * size.y,
                        anchor: Vec3::new(a.center.x, a.min().y / 2.0, a.center.z),
                    },
                ));
            }
            for (ib, b) in blocks.iter().enumerate().take(end).skip(ia + 1) {
                let id_b = ib as u32;
                if separation(a, b).max_element() < 0.0 {
                    return Err(StructureError::Overlap { a: id_a, b: id_b });
                }
                let Some(kind) = eligibility(id_a, a, id_b, b) else {
                    continue;
                };
                let Some(contact) = face_contact(a, b, cfg) else {
                    continue;
                };
                if kind == BondKind::Attachment {
                    attachments[ia] += 1;
                    attachments[ib] += 1;
                }
                bonds.push(zero_bond(id_a, BondEnd::Block(id_b), kind, contact));
            }
        }
    }
    for (i, b) in blocks.iter().enumerate() {
        if b.kind.is_facade() && attachments[i] != 1 {
            return Err(StructureError::AttachmentMissing { block: i as u32 });
        }
    }
    bonds.sort_by_key(|bond| (bond.a, bond.b));
    debug_assert!(
        bonds
            .windows(2)
            .all(|w| (w[0].a, w[0].b) < (w[1].a, w[1].b)),
        "duplicate bond"
    );
    Ok(bonds)
}

fn zero_bond(a: u32, b: BondEnd, kind: BondKind, contact: Contact) -> Bond {
    Bond {
        a,
        b,
        kind,
        contact,
        static_load: 0.0,
        max_force: 0.0,
        max_torque: 0.0,
    }
}

/// Per-block bond lists in CSR form: block `i`'s entries are
/// `entries[offsets[i]..offsets[i + 1]]`, each `(other end, bond id)`, in bond order.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Adjacency {
    offsets: Vec<u32>,
    entries: Vec<(BondEnd, u32)>,
}

impl Adjacency {
    pub(crate) fn new(block_count: usize, bonds: &[Bond]) -> Self {
        let mut counts = vec![0u32; block_count + 1];
        for bond in bonds {
            counts[bond.a as usize + 1] += 1;
            if let BondEnd::Block(b) = bond.b {
                counts[b as usize + 1] += 1;
            }
        }
        for i in 1..counts.len() {
            counts[i] += counts[i - 1];
        }
        let offsets = counts;
        let mut cursor: Vec<u32> = offsets[..block_count].to_vec();
        let mut entries = vec![(BondEnd::Ground, 0u32); offsets[block_count] as usize];
        for (id, bond) in bonds.iter().enumerate() {
            let id = id as u32;
            let mut put = |block: u32, other: BondEnd| {
                entries[cursor[block as usize] as usize] = (other, id);
                cursor[block as usize] += 1;
            };
            put(bond.a, bond.b);
            if let BondEnd::Block(b) = bond.b {
                put(b, BondEnd::Block(bond.a));
            }
        }
        Self { offsets, entries }
    }

    pub(crate) fn neighbours(&self, block: u32) -> &[(BondEnd, u32)] {
        let i = block as usize;
        &self.entries[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Material;
    use crate::layout::tests::shipped_config;

    pub(crate) fn boxed(kind: BlockKind, level: u32, center: Vec3, half: Vec3) -> Block {
        Block {
            kind,
            level,
            material: Material::Concrete,
            center,
            half_extents: half,
            mass: 1000.0,
            host: None,
        }
    }

    #[test]
    fn face_contact_on_unequal_boxes() {
        let cfg = shipped_config();
        let column = boxed(
            BlockKind::Column,
            0,
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.2, 1.0, 0.2),
        );
        // Slab above, offset so it covers 0.1 × 0.4 of the column top.
        let slab = boxed(
            BlockKind::Slab,
            0,
            Vec3::new(2.1, 2.2, 0.0),
            Vec3::new(2.0, 0.15, 2.0),
        );
        let c = face_contact(&column, &slab, &cfg).expect("contact");
        assert_eq!(c.normal_axis, 1);
        assert!(
            (c.size - Vec2::new(0.1, 0.4)).abs().max_element() < 1e-6,
            "{c:?}"
        );
        assert!((c.area - 0.04).abs() < 1e-6);
        assert!((c.anchor - Vec3::new(0.15, 2.025, 0.0)).abs().max_element() < 1e-6);
        // Too far apart: no contact.
        let far = Block {
            center: slab.center + Vec3::Y * 0.01,
            ..slab
        };
        assert!(face_contact(&column, &far, &cfg).is_none());
        // Overlap below min_contact_overlap: no contact.
        let edge = Block {
            center: Vec3::new(2.17, 2.2, 0.0),
            ..slab
        };
        assert!(face_contact(&column, &edge, &cfg).is_none());
    }

    #[test]
    fn eligibility_table() {
        let c = boxed(BlockKind::Column, 0, Vec3::ZERO, Vec3::ONE);
        let s = boxed(BlockKind::Slab, 0, Vec3::ZERO, Vec3::ONE);
        let s1 = Block { level: 1, ..s };
        let host = |kind| Block {
            host: Some(0),
            ..boxed(kind, 0, Vec3::ZERO, Vec3::ONE)
        };
        let (p, w) = (host(BlockKind::WallPanel), host(BlockKind::Window));
        assert_eq!(eligibility(0, &c, 1, &s), Some(BondKind::Vertical));
        assert_eq!(eligibility(1, &s, 0, &c), Some(BondKind::Vertical));
        assert_eq!(eligibility(1, &s, 2, &s), Some(BondKind::Lateral));
        assert_eq!(eligibility(1, &s, 2, &s1), None);
        assert_eq!(eligibility(0, &c, 1, &c), None);
        assert_eq!(eligibility(0, &c, 1, &p), Some(BondKind::Attachment));
        assert_eq!(eligibility(1, &w, 0, &c), Some(BondKind::Attachment));
        assert_eq!(eligibility(5, &c, 1, &p), None);
        assert_eq!(eligibility(1, &p, 2, &w), None);
        assert_eq!(eligibility(1, &p, 2, &s), None);
    }

    #[test]
    fn overlapping_blocks_rejected() {
        let cfg = shipped_config();
        let a = boxed(
            BlockKind::Column,
            0,
            Vec3::new(0.0, 1.05, 0.0),
            Vec3::new(0.2, 1.0, 0.2),
        );
        let b = Block {
            center: Vec3::new(0.3, 1.05, 0.0),
            ..a
        };
        assert_eq!(
            find_bonds(&[a, b], &cfg),
            Err(StructureError::Overlap { a: 0, b: 1 })
        );
    }

    #[test]
    fn adjacency_lists_every_end_in_bond_order() {
        let contact = Contact {
            normal_axis: 1,
            size: Vec2::ONE,
            area: 1.0,
            anchor: Vec3::ZERO,
        };
        let bonds = [
            zero_bond(0, BondEnd::Ground, BondKind::Ground, contact),
            zero_bond(0, BondEnd::Block(2), BondKind::Vertical, contact),
            zero_bond(1, BondEnd::Block(2), BondKind::Vertical, contact),
        ];
        let adj = Adjacency::new(3, &bonds);
        assert_eq!(
            adj.neighbours(0),
            [(BondEnd::Ground, 0), (BondEnd::Block(2), 1)]
        );
        assert_eq!(adj.neighbours(1), [(BondEnd::Block(2), 2)]);
        assert_eq!(
            adj.neighbours(2),
            [(BondEnd::Block(0), 1), (BondEnd::Block(1), 2)]
        );
    }
}
