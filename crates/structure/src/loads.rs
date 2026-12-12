//! Static loads (top-down weight pass) and bond break thresholds.
//!
//! Threshold rule (owner, TASK-002; `docs/research/destruction-spike.md` §2.1, Conclusion 3):
//! `max_force = max(effective_strength × contact_area × strength_scale, static_margin × static_load)`,
//! `max_torque = max_force × ½ min(contact side)`.

use crate::bonds::{Bond, BondEnd, BondKind};
use crate::layout::{Block, BlockKind};
use crate::{G, StructureConfig, StructureError};

/// Fills `static_load`, `max_force` and `max_torque` of every bond.
///
/// A facade block hangs on its attachment bond and adds its mass to the host column. A structural
/// block (column, slab) spreads what it carries evenly over its supports: its ground bond, or the
/// vertical bonds to blocks whose top is not above its bottom. Blocks are processed top-down, so a
/// support has received everything above it before it is processed. Lateral bonds carry no load.
pub(crate) fn apply_loads_and_thresholds(
    blocks: &[Block],
    bonds: &mut [Bond],
    cfg: &StructureConfig,
) -> Result<(), StructureError> {
    let mass = |i: u32| f64::from(blocks[i as usize].mass);
    let mut received = vec![0f64; blocks.len()];
    let mut loads = vec![0f64; bonds.len()];
    // (bond id, lower block or None for the ground) per supported block.
    let mut supports: Vec<Vec<(usize, Option<u32>)>> = vec![Vec::new(); blocks.len()];
    for (id, bond) in bonds.iter().enumerate() {
        let a = bond.a;
        match (bond.kind, bond.b) {
            (BondKind::Ground, BondEnd::Ground) => supports[a as usize].push((id, None)),
            (BondKind::Vertical, BondEnd::Block(b)) => {
                let (ba, bb) = (&blocks[a as usize], &blocks[b as usize]);
                if bb.max().y <= ba.min().y {
                    supports[a as usize].push((id, Some(b)));
                } else if ba.max().y <= bb.min().y {
                    supports[b as usize].push((id, Some(a)));
                }
            }
            (BondKind::Attachment, BondEnd::Block(b)) => {
                let (facade, host) = if blocks[a as usize].kind.is_facade() {
                    (a, b)
                } else {
                    (b, a)
                };
                loads[id] = G * mass(facade);
                received[host as usize] += mass(facade);
            }
            (BondKind::Lateral, BondEnd::Block(_)) => {}
            (kind, end) => panic!("bond {id}: kind {kind:?} cannot end at {end:?}"),
        }
    }

    let mut order: Vec<u32> = (0..blocks.len() as u32)
        .filter(|&i| !blocks[i as usize].kind.is_facade())
        .collect();
    order.sort_by(|&i, &j| {
        let (bi, bj) = (blocks[i as usize].min().y, blocks[j as usize].min().y);
        bj.total_cmp(&bi).then(i.cmp(&j))
    });
    for i in order {
        let own = &supports[i as usize];
        if own.is_empty() {
            return Err(StructureError::Unsupported { block: i });
        }
        let share = (mass(i) + received[i as usize]) / own.len() as f64;
        for &(bond, lower) in own {
            loads[bond] = G * share;
            if let Some(lower) = lower {
                received[lower as usize] += share;
            }
        }
    }

    for (id, bond) in bonds.iter_mut().enumerate() {
        let strength = effective_strength(blocks, bond, cfg);
        let material_force =
            strength * f64::from(bond.contact.area) * f64::from(cfg.strength_scale);
        let max_force = material_force.max(f64::from(cfg.static_margin) * loads[id]);
        let lever_arm = 0.5 * f64::from(bond.contact.size.min_element());
        bond.static_load = loads[id] as f32;
        bond.max_force = max_force as f32;
        bond.max_torque = (max_force * lever_arm) as f32;
        if !(bond.static_load.is_finite()
            && bond.max_force.is_finite()
            && bond.max_torque.is_finite())
        {
            return Err(StructureError::NonFinite {
                what: "bond",
                index: id as u32,
            });
        }
    }
    Ok(())
}

/// Pa. Structural: the weaker block; ground: the column; attachment: the weakest of facade block,
/// host column and joint.
fn effective_strength(blocks: &[Block], bond: &Bond, cfg: &StructureConfig) -> f64 {
    let strength = |i: u32| {
        f64::from(
            cfg.materials
                .get(blocks[i as usize].material)
                .failure_strength_pa,
        )
    };
    let a = bond.a;
    match bond.b {
        BondEnd::Ground => strength(a),
        BondEnd::Block(b) => {
            let pair = strength(a).min(strength(b));
            if bond.kind != BondKind::Attachment {
                return pair;
            }
            let facade = if blocks[a as usize].kind.is_facade() {
                a
            } else {
                b
            };
            let f = cfg
                .facade
                .as_ref()
                .expect("facade blocks exist only with a facade config");
            let joint = match blocks[facade as usize].kind {
                BlockKind::WallPanel => f.panel_joint,
                _ => f.window_joint,
            };
            pair.min(f64::from(cfg.joints.get(joint).strength_pa))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bonds::find_bonds;
    use crate::bonds::tests::boxed;
    use crate::layout::layout;
    use crate::layout::tests::{shipped_config, tower};
    use crate::{Material, StructureConfig};
    use glam::Vec3;

    fn bonds_of(blocks: &[Block], cfg: &StructureConfig) -> Result<Vec<Bond>, StructureError> {
        let mut bonds = find_bonds(blocks, cfg)?;
        apply_loads_and_thresholds(blocks, &mut bonds, cfg)?;
        Ok(bonds)
    }

    /// One 0.4 × 2 × 0.4 column on the ground under the center of one 4 × 0.3 × 4 slab.
    fn column_and_slab(cfg: &StructureConfig) -> Vec<Block> {
        let column = boxed(
            BlockKind::Column,
            0,
            Vec3::new(0.0, cfg.gap + 1.0, 0.0),
            Vec3::new(0.2, 1.0, 0.2),
        );
        let slab = boxed(
            BlockKind::Slab,
            0,
            Vec3::new(0.0, 2.0 * cfg.gap + 2.0 + 0.15, 0.0),
            Vec3::new(2.0, 0.15, 2.0),
        );
        vec![column, slab]
    }

    fn rel(a: f64, b: f64) -> f64 {
        (a - b).abs() / b.abs()
    }

    #[test]
    fn ground_and_vertical_thresholds() {
        let cfg = shipped_config();
        let bonds = bonds_of(&column_and_slab(&cfg), &cfg).unwrap();
        assert_eq!(bonds.len(), 2);
        let (ground, vertical) = (bonds[0], bonds[1]);
        assert_eq!(
            (ground.a, ground.b, ground.kind),
            (0, BondEnd::Ground, BondKind::Ground)
        );
        assert_eq!(vertical.kind, BondKind::Vertical);
        assert!((ground.contact.area - 0.16).abs() < 1e-6);
        assert!(rel(f64::from(ground.static_load), G * 2000.0) < 1e-6);
        assert!(rel(f64::from(vertical.static_load), G * 1000.0) < 1e-6);
        // Material dominates: 4.1 MPa × 0.16 m² = 656 kN ≫ 5 × 19.6 kN.
        let concrete = 4.1e6 * 0.16;
        assert!(rel(f64::from(ground.max_force), concrete) < 1e-5);
        assert!(rel(f64::from(ground.max_torque), concrete * 0.2) < 1e-5);
        assert!(rel(f64::from(vertical.max_force), concrete) < 1e-5);
    }

    #[test]
    fn mixed_materials_take_the_weaker() {
        let cfg = shipped_config();
        let mut blocks = column_and_slab(&cfg);
        blocks[0].material = Material::Steel;
        let bonds = bonds_of(&blocks, &cfg).unwrap();
        // Ground bond is the column's (steel); the column–slab bond is concrete's.
        assert!(rel(f64::from(bonds[0].max_force), 355.0e6 * 0.16) < 1e-5);
        assert!(rel(f64::from(bonds[1].max_force), 4.1e6 * 0.16) < 1e-5);
    }

    #[test]
    fn unequal_contact_area_sets_material_force() {
        let cfg = shipped_config();
        let mut blocks = column_and_slab(&cfg);
        // Slab shifted so it covers 0.1 × 0.4 of the column top.
        blocks[1].center.x = 2.1;
        let bonds = bonds_of(&blocks, &cfg).unwrap();
        let v = bonds[1];
        assert!((v.contact.area - 0.04).abs() < 1e-6);
        assert!(rel(f64::from(v.max_force), 4.1e6 * 0.04) < 1e-5);
        assert!(rel(f64::from(v.max_torque), 4.1e6 * 0.04 * 0.05) < 1e-5);
    }

    #[test]
    fn strength_scale_matters_only_where_material_dominates() {
        let cfg = shipped_config();
        let mut blocks = column_and_slab(&cfg);
        blocks[1].mass = 1.0e6; // static load 9.81 MN on the column top: ×5 dominates.
        let base = bonds_of(&blocks, &cfg).unwrap();
        let doubled = StructureConfig {
            strength_scale: 2.0 * cfg.strength_scale,
            ..cfg.clone()
        };
        let scaled = bonds_of(&blocks, &doubled).unwrap();
        let static_force = 5.0 * G * 1.0e6;
        assert!(rel(f64::from(base[1].max_force), static_force) < 1e-5);
        assert_eq!(base[1].max_force, scaled[1].max_force);
        assert!(rel(f64::from(base[1].max_torque), static_force * 0.2) < 1e-5);
        // Ground bond, steel column: material dominates and doubles.
        blocks[0].material = Material::Steel;
        let base = bonds_of(&blocks, &cfg).unwrap();
        let scaled = bonds_of(&blocks, &doubled).unwrap();
        assert!(
            rel(
                f64::from(scaled[0].max_force),
                2.0 * f64::from(base[0].max_force)
            ) < 1e-6
        );
    }

    #[test]
    fn facade_mass_enters_host_exactly_once() {
        let cfg = shipped_config();
        let (_, blocks) = layout(&tower(3, 6.2), &cfg).unwrap();
        let bonds = bonds_of(&blocks, &cfg).unwrap();
        let total: f64 = blocks.iter().map(|b| f64::from(b.mass)).sum();
        let ground: f64 = bonds
            .iter()
            .filter(|b| b.kind == BondKind::Ground)
            .map(|b| f64::from(b.static_load))
            .sum();
        assert!(rel(ground, G * total) < 1e-5, "{ground} vs {}", G * total);
        for bond in bonds.iter().filter(|b| b.kind == BondKind::Attachment) {
            let BondEnd::Block(b) = bond.b else {
                panic!("attachment to ground")
            };
            let facade = &blocks[b as usize];
            assert!(facade.kind.is_facade() && facade.host == Some(bond.a));
            assert!(rel(f64::from(bond.static_load), G * f64::from(facade.mass)) < 1e-6);
            // Window attachment: min(glass 41 MPa, concrete 4.1 MPa, sealant 1.5 MPa).
            let joint = if facade.kind == BlockKind::Window {
                1.5e6
            } else {
                1.65e6
            };
            let material = joint * f64::from(bond.contact.area);
            assert!(
                rel(
                    f64::from(bond.max_force),
                    material.max(5.0 * f64::from(bond.static_load))
                ) < 1e-5
            );
        }
        let facades = blocks.iter().filter(|b| b.kind.is_facade()).count();
        assert_eq!(
            bonds
                .iter()
                .filter(|b| b.kind == BondKind::Attachment)
                .count(),
            facades
        );
        assert!(
            bonds
                .iter()
                .all(|b| b.kind != BondKind::Lateral || b.static_load == 0.0)
        );
    }

    #[test]
    fn missing_host_contact_rejected() {
        let cfg = shipped_config();
        let (_, mut blocks) = layout(&tower(1, 6.2), &cfg).unwrap();
        let facade = blocks.iter().position(|b| b.kind.is_facade()).unwrap();
        // Re-host the first sill panel on the far corner column: it no longer touches its host.
        blocks[facade].host = Some(15);
        assert_eq!(
            bonds_of(&blocks, &cfg),
            Err(StructureError::AttachmentMissing {
                block: facade as u32
            })
        );
    }

    #[test]
    fn floating_slab_is_unsupported() {
        let cfg = shipped_config();
        let mut blocks = column_and_slab(&cfg);
        // A level-1 slab far above with no column under it.
        blocks.push(boxed(
            BlockKind::Slab,
            1,
            Vec3::new(0.0, 10.0, 0.0),
            Vec3::new(2.0, 0.15, 2.0),
        ));
        assert_eq!(
            bonds_of(&blocks, &cfg),
            Err(StructureError::Unsupported { block: 2 })
        );
    }
}
