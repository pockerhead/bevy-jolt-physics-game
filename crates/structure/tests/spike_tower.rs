//! Regression against the spike's executed layout (`crates/destruction_spike/src/main.rs`, `layout`):
//! a 4 × 4-column tower, 3.6 m floors, configured like the spike.

mod common;

use common::{kind_code, rel, spike_config, spike_tower};
use std::collections::BTreeSet;
use structure::{BlockKind, BondEnd, BondKind, Structure, generate};

const K: u32 = 4; // column lines per axis

/// Column `(i, j)` of `level` in this crate's order: per level 16 columns (z line major), 9 slabs.
fn col(level: u32, i: u32, j: u32) -> u32 {
    level * 25 + j * K + i
}

fn slab(level: u32, a: u32, b: u32) -> u32 {
    level * 25 + 16 + b * (K - 1) + a
}

type Key = (u32, BondEnd, u8);

fn key(x: u32, y: BondEnd, kind: BondKind) -> Key {
    match y {
        BondEnd::Block(y) if y < x => (y, BondEnd::Block(x), kind_code(kind)),
        _ => (x, y, kind_code(kind)),
    }
}

/// The spike's bond rule, re-indexed: ground bonds under level 0, each slab bonded to the four
/// columns under it and (below the roof) the four columns above, and to its +x and +z neighbour slab.
fn spike_bonds(floors: u32) -> BTreeSet<Key> {
    let mut out = BTreeSet::new();
    for level in 0..floors {
        if level == 0 {
            for i in 0..K {
                for j in 0..K {
                    out.insert(key(col(0, i, j), BondEnd::Ground, BondKind::Ground));
                }
            }
        }
        for a in 0..K - 1 {
            for b in 0..K - 1 {
                let s = slab(level, a, b);
                for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let c = col(level, a + di, b + dj);
                    out.insert(key(c, BondEnd::Block(s), BondKind::Vertical));
                    if level + 1 < floors {
                        let up = col(level + 1, a + di, b + dj);
                        out.insert(key(s, BondEnd::Block(up), BondKind::Vertical));
                    }
                }
                if a + 1 < K - 1 {
                    let n = slab(level, a + 1, b);
                    out.insert(key(s, BondEnd::Block(n), BondKind::Lateral));
                }
                if b + 1 < K - 1 {
                    let n = slab(level, a, b + 1);
                    out.insert(key(s, BondEnd::Block(n), BondKind::Lateral));
                }
            }
        }
    }
    out
}

fn tower(floors: u32) -> Structure {
    generate(&spike_tower(floors), &spike_config()).expect("spike tower generates")
}

fn actual_bonds(s: &Structure) -> BTreeSet<Key> {
    s.bonds()
        .iter()
        .map(|b| (b.a, b.b, kind_code(b.kind)))
        .collect()
}

#[test]
fn thirty_floors_match_spike_counts() {
    let s = tower(30);
    assert_eq!(s.blocks().len(), 750);
    assert_eq!(s.bonds().len(), 2500);
    let ground = s
        .bonds()
        .iter()
        .filter(|b| b.kind == BondKind::Ground)
        .count();
    assert_eq!(ground, 16);
    for (level, chunk) in s.blocks().chunks(25).enumerate() {
        assert!(chunk.iter().all(|b| b.level == level as u32));
        assert!(chunk[..16].iter().all(|b| b.kind == BlockKind::Column));
        assert!(chunk[16..].iter().all(|b| b.kind == BlockKind::Slab));
    }
    let mut per_level = [0usize; 30];
    for b in s.bonds().iter().filter(|b| b.kind != BondKind::Ground) {
        // `a` is the smaller ID, so it is on the lower level.
        per_level[s.blocks()[b.a as usize].level as usize] += 1;
    }
    assert!(per_level[..29].iter().all(|&n| n == 84), "{per_level:?}");
    assert_eq!(per_level[29], 48);
}

#[test]
fn endpoint_pairs_match_spike_rule() {
    for floors in [30, 10] {
        let s = tower(floors);
        let expected = spike_bonds(floors);
        assert_eq!(actual_bonds(&s), expected, "{floors} floors");
        assert_eq!(s.bonds().len(), expected.len());
    }
}

#[test]
fn ten_floors_counts() {
    let s = tower(10);
    assert_eq!(s.blocks().len(), 250);
    assert_eq!(s.bonds().len(), 820);
}

#[test]
fn spike_masses() {
    let s = tower(30);
    let column = s.blocks()[0];
    let slab = s.blocks()[16];
    assert!(
        rel(f64::from(column.mass), 1228.8) < 1e-5,
        "{}",
        column.mass
    );
    assert!(rel(f64::from(slab.mass), 11233.8) < 1e-5, "{}", slab.mass);
    assert!(
        rel(s.total_mass(), 3_622_950.0) < 1e-6,
        "{}",
        s.total_mass()
    );
}

#[test]
fn cutting_all_ground_columns_leaves_one_ungrounded_island() {
    let s = tower(30);
    let mut st = s.intact_state();
    for j in 0..K {
        for i in 0..K {
            st.remove_block(&s, col(0, i, j));
        }
    }
    let islands = s.islands(&st);
    assert_eq!(islands.islands.len(), 1);
    assert_eq!(islands.islands[0].blocks.len(), 734);
    assert!(!islands.islands[0].grounded);
}

#[test]
fn cutting_one_column_keeps_tower_grounded() {
    let s = tower(30);
    // Corner, edge and interior level-0 columns, then one level-10 column.
    for c in [col(0, 0, 0), col(0, 1, 0), col(0, 1, 1), col(10, 2, 1)] {
        let mut st = s.intact_state();
        st.remove_block(&s, c);
        let islands = s.islands(&st);
        assert_eq!(islands.islands.len(), 1, "column {c}");
        assert!(islands.islands[0].grounded, "column {c}");
        assert_eq!(islands.islands[0].blocks.len(), 749);
    }
}
