//! Corpus laws over every building of citygen seeds 1, 2, 42 with the shipped configs. Every message
//! names the seed and the building index.

mod common;

use common::{
    CorpusEntry, aabb_separation, assert_ground_load_conserved, bond_set, corpus,
    cut_ground_columns, grounded_by_bfs, oracle_bonds, oracle_contact, oracle_kind,
    oracle_threshold, rel, shipped_config,
};
use structure::{BlockKind, BondEnd, BondKind, Material};

fn tag(e: &CorpusEntry) -> String {
    format!("seed {} building {}", e.seed, e.index)
}

#[test]
fn corpus_is_not_vacuous() {
    let c = corpus();
    assert!(
        c.iter()
            .any(|e| e.building.kind == citygen::BuildingKind::Tower
                && !e.building.upper_tiers.is_empty()),
        "GATE BROKEN: no tiered tower in the corpus"
    );
    assert!(
        c.iter()
            .any(|e| e.building.axis.x.abs() > 1e-3 && e.building.axis.y.abs() > 1e-3),
        "GATE BROKEN: no building with a non-cardinal axis"
    );
}

#[test]
fn boxes_are_finite_and_do_not_penetrate() {
    let cfg = shipped_config();
    for e in corpus() {
        let blocks = e.structure.blocks();
        for (i, a) in blocks.iter().enumerate() {
            assert!(
                a.center.is_finite()
                    && a.half_extents.is_finite()
                    && a.half_extents.min_element() > 0.0,
                "{}: block {i} {a:?}",
                tag(e)
            );
            for (j, b) in blocks.iter().enumerate().skip(i + 1) {
                // Blocks are level-major (asserted in `laws.rs`), so later blocks are higher still.
                if b.level > a.level + 1 {
                    break;
                }
                let sep = aabb_separation(a, b);
                let largest = sep.into_iter().fold(f32::MIN, f32::max);
                assert!(
                    largest >= cfg.gap - cfg.contact_tolerance,
                    "{}: blocks {i} and {j} separated by only {largest}",
                    tag(e)
                );
            }
        }
    }
}

#[test]
fn blocks_lie_inside_their_footprint_and_roof_matches_height() {
    for e in corpus() {
        let b = &e.building;
        for (i, block) in e.structure.blocks().iter().enumerate() {
            let half = b
                .upper_tiers
                .iter()
                .rev()
                .find(|t| t.first_floor <= block.level)
                .map_or(b.half_extents, |t| t.half_extents);
            for (limit, lo, hi) in [
                (
                    half.x,
                    block.center.x - block.half_extents.x,
                    block.center.x + block.half_extents.x,
                ),
                (
                    half.y,
                    block.center.z - block.half_extents.z,
                    block.center.z + block.half_extents.z,
                ),
            ] {
                assert!(
                    lo >= -limit - 1e-4 && hi <= limit + 1e-4,
                    "{}: block {i} [{lo}, {hi}] outside ±{limit}",
                    tag(e)
                );
            }
            assert!(
                half.x <= b.half_extents.x && half.y <= b.half_extents.y,
                "{}: tier wider than base",
                tag(e)
            );
        }
        let roof = e
            .structure
            .blocks()
            .iter()
            .filter(|x| x.kind == BlockKind::Slab && x.level + 1 == b.floors)
            .map(|x| x.center.y + x.half_extents.y)
            .collect::<Vec<_>>();
        assert!(!roof.is_empty(), "{}: no roof slab", tag(e));
        for top in roof {
            assert!(
                (top - b.height).abs() <= 1e-3,
                "{}: roof {top} vs height {}",
                tag(e),
                b.height
            );
        }
    }
}

#[test]
fn bonds_are_valid_contacts_and_cover_every_eligible_pair() {
    let cfg = shipped_config();
    for e in corpus() {
        let s = &e.structure;
        let blocks = s.blocks();
        for (id, bond) in s.bonds().iter().enumerate() {
            let BondEnd::Block(ib) = bond.b else { continue };
            let (a, b) = (&blocks[bond.a as usize], &blocks[ib as usize]);
            let (axis, size) = oracle_contact(a, b, &cfg)
                .unwrap_or_else(|| panic!("{}: bond {id} is not a face contact", tag(e)));
            assert_eq!(
                usize::from(bond.contact.normal_axis),
                axis,
                "{}: bond {id}",
                tag(e)
            );
            assert!(
                (bond.contact.size.x - size[0]).abs() < 1e-5
                    && (bond.contact.size.y - size[1]).abs() < 1e-5,
                "{}: bond {id} size {} vs {size:?}",
                tag(e),
                bond.contact.size
            );
            assert_eq!(
                oracle_kind(bond.a, a, ib, b),
                Some(bond.kind),
                "{}: bond {id} kind",
                tag(e)
            );
        }
        assert_eq!(
            bond_set(s),
            oracle_bonds(blocks, &cfg),
            "{}: bond set",
            tag(e)
        );
        for (i, block) in blocks.iter().enumerate() {
            if matches!(block.kind, BlockKind::WallPanel | BlockKind::Window) {
                let host = block.host.expect("facade host");
                assert_eq!(
                    s.neighbours(i as u32)
                        .iter()
                        .map(|n| n.0)
                        .collect::<Vec<_>>(),
                    vec![BondEnd::Block(host)],
                    "{}: facade {i}",
                    tag(e)
                );
            } else {
                assert_eq!(block.host, None, "{}: block {i}", tag(e));
            }
        }
    }
}

#[test]
fn intact_building_is_one_grounded_island() {
    for e in corpus() {
        let s = &e.structure;
        let reached = grounded_by_bfs(s.blocks().len(), s.bonds(), |_| true);
        assert!(reached.iter().all(|&r| r), "{}: unreachable block", tag(e));
        let islands = s.islands(&s.intact_state());
        assert_eq!(islands.islands.len(), 1, "{}", tag(e));
        assert!(islands.islands[0].grounded, "{}", tag(e));
    }
}

#[test]
fn masses_and_ground_loads_are_conserved() {
    let cfg = shipped_config();
    for e in corpus() {
        let s = &e.structure;
        let mut sum = 0f64;
        for (i, b) in s.blocks().iter().enumerate() {
            let density = match b.material {
                Material::Concrete => cfg.materials.concrete.density_kg_m3,
                Material::Steel => cfg.materials.steel.density_kg_m3,
                Material::Glass => cfg.materials.glass.density_kg_m3,
            };
            let h = b.half_extents;
            let volume = 8.0 * f64::from(h.x) * f64::from(h.y) * f64::from(h.z);
            assert!(
                rel(f64::from(b.mass), f64::from(density) * volume) <= 1e-6,
                "{}: block {i} mass",
                tag(e)
            );
            sum += f64::from(b.mass);
        }
        assert!(rel(s.total_mass(), sum) <= 1e-9, "{}: total mass", tag(e));
        assert_ground_load_conserved(s, &tag(e));
    }
}

#[test]
fn thresholds_follow_the_owner_rule() {
    let cfg = shipped_config();
    for e in corpus() {
        let s = &e.structure;
        for (id, bond) in s.bonds().iter().enumerate() {
            let (force, torque) = oracle_threshold(s.blocks(), bond, &cfg);
            assert!(
                rel(f64::from(bond.max_force), force) <= 1e-5,
                "{}: bond {id} max_force {} vs {force}",
                tag(e),
                bond.max_force
            );
            assert!(
                rel(f64::from(bond.max_torque), torque) <= 1e-5,
                "{}: bond {id} max_torque {} vs {torque}",
                tag(e),
                bond.max_torque
            );
            assert!(
                f64::from(bond.max_force) >= 5.0 * f64::from(bond.static_load) * (1.0 - 1e-6),
                "{}: bond {id} margin",
                tag(e)
            );
            if bond.kind == BondKind::Lateral {
                assert_eq!(
                    bond.static_load,
                    0.0,
                    "{}: lateral bond {id} carries load",
                    tag(e)
                );
            }
        }
    }
}

#[test]
fn bond_order_is_canonical_and_csr_matches() {
    for e in corpus() {
        let s = &e.structure;
        assert!(
            s.blocks().windows(2).all(|w| w[0].level <= w[1].level),
            "{}: blocks are not level-major",
            tag(e)
        );
        for (id, b) in s.bonds().iter().enumerate() {
            if let BondEnd::Block(x) = b.b {
                assert!(b.a < x, "{}: bond {id} not a < b", tag(e));
            }
        }
        assert!(
            s.bonds()
                .windows(2)
                .all(|w| (w[0].a, w[0].b) < (w[1].a, w[1].b)),
            "{}: bonds not strictly sorted",
            tag(e)
        );
        // Expected per-block lists in bond order, from one pass over the bond list.
        let mut expected: Vec<Vec<(BondEnd, u32)>> = vec![Vec::new(); s.blocks().len()];
        for (id, b) in s.bonds().iter().enumerate() {
            expected[b.a as usize].push((b.b, id as u32));
            if let BondEnd::Block(x) = b.b {
                expected[x as usize].push((BondEnd::Block(b.a), id as u32));
            }
        }
        for (i, list) in expected.iter().enumerate() {
            assert_eq!(
                s.neighbours(i as u32),
                list.as_slice(),
                "{}: block {i}",
                tag(e)
            );
        }
    }
}

#[test]
fn cutting_ground_columns_leaves_no_grounded_island() {
    for e in corpus() {
        let s = &e.structure;
        let st = cut_ground_columns(s);
        let islands = s.islands(&st);
        assert!(
            islands.islands.iter().all(|i| !i.grounded),
            "{}: grounded island after the level-0 cut",
            tag(e)
        );
        let reached = grounded_by_bfs(s.blocks().len(), s.bonds(), |id| st.intact(id as u32));
        assert!(
            reached.iter().all(|&r| !r),
            "{}: BFS reaches the ground",
            tag(e)
        );
        let mut seen = vec![false; s.blocks().len()];
        for (k, island) in islands.islands.iter().enumerate() {
            assert!(
                island.blocks.windows(2).all(|w| w[0] < w[1]),
                "{}: island {k} unsorted",
                tag(e)
            );
            for &b in &island.blocks {
                assert!(!seen[b as usize], "{}: block {b} in two islands", tag(e));
                seen[b as usize] = true;
                assert_eq!(islands.island_of[b as usize], Some(k as u32), "{}", tag(e));
            }
        }
        for i in 0..s.blocks().len() as u32 {
            assert_eq!(
                seen[i as usize],
                st.present(i),
                "{}: block {i} coverage",
                tag(e)
            );
        }
        for (id, b) in s.bonds().iter().enumerate() {
            let BondEnd::Block(x) = b.b else { continue };
            if st.intact(id as u32) {
                assert_eq!(
                    islands.island_of[b.a as usize],
                    islands.island_of[x as usize],
                    "{}: intact bond {id} crosses islands",
                    tag(e)
                );
            }
        }
    }
}
