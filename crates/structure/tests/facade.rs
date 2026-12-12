//! Facades are non-structural: every sill panel and window is a leaf hung on one host column, and
//! the frame collapses through its columns with facades on.

mod common;

use common::{cut_ground_columns, spike_facade_config, spike_tower};
use structure::{Block, BlockKind, BondEnd, BondKind, Structure, generate};

fn tower() -> Structure {
    generate(&spike_tower(10), &spike_facade_config()).expect("facade tower generates")
}

fn is_facade(b: &Block) -> bool {
    matches!(b.kind, BlockKind::WallPanel | BlockKind::Window)
}

/// Host recomputed from geometry: the column of the same level on the facade's own perimeter line,
/// at the lower bay coordinate along that line.
fn expected_host(blocks: &[Block], facade: &Block) -> u32 {
    // The facade is thin across its perimeter line.
    let on_x_line = facade.half_extents.x < facade.half_extents.z;
    let (line_axis, along_axis) = if on_x_line { (0, 2) } else { (2, 0) };
    let line = facade.center[line_axis];
    let candidates = blocks.iter().enumerate().filter(|(_, c)| {
        c.kind == BlockKind::Column
            && c.level == facade.level
            && (c.center[line_axis] - line).abs() < 1e-4
            && c.center[along_axis] < facade.center[along_axis]
    });
    candidates
        .max_by(|(_, p), (_, q)| p.center[along_axis].total_cmp(&q.center[along_axis]))
        .map(|(i, _)| i as u32)
        .expect("a column below the bay on the facade's line")
}

#[test]
fn every_facade_is_a_leaf_on_its_host() {
    let s = tower();
    let facades: Vec<u32> = (0..s.blocks().len() as u32)
        .filter(|&i| is_facade(&s.blocks()[i as usize]))
        .collect();
    assert_eq!(
        facades.len(),
        10 * 12 * 2,
        "12 bays × panel + window per level"
    );
    for &f in &facades {
        let block = &s.blocks()[f as usize];
        let bonds = s.neighbours(f);
        assert_eq!(bonds.len(), 1, "facade {f} has {} bonds", bonds.len());
        let (other, bond) = bonds[0];
        let bond = &s.bonds()[bond as usize];
        assert_eq!(bond.kind, BondKind::Attachment, "facade {f}");
        assert_ne!(other, BondEnd::Ground, "facade {f} bonded to the ground");
        let host = expected_host(s.blocks(), block);
        assert_eq!(block.host, Some(host), "facade {f}");
        assert_eq!(other, BondEnd::Block(host), "facade {f}");
    }
    assert!(
        s.bonds()
            .iter()
            .filter(|b| b.b == BondEnd::Ground)
            .all(|b| s.blocks()[b.a as usize].kind == BlockKind::Column)
    );
}

#[test]
fn cutting_ground_columns_grounds_nothing() {
    let s = tower();
    let islands = s.islands(&cut_ground_columns(&s));
    assert!(islands.islands.iter().all(|i| !i.grounded));
    let structural: Vec<_> = islands
        .islands
        .iter()
        .filter(|i| {
            i.blocks
                .iter()
                .any(|&b| !is_facade(&s.blocks()[b as usize]))
        })
        .collect();
    assert_eq!(structural.len(), 1, "the frame above level 0 is one island");
    let frame_blocks = s
        .blocks()
        .iter()
        .filter(|b| !(is_facade(b) || (b.level == 0 && b.kind == BlockKind::Column)))
        .count();
    let frame_in_island = structural[0]
        .blocks
        .iter()
        .filter(|&&b| !is_facade(&s.blocks()[b as usize]))
        .count();
    assert_eq!(frame_in_island, frame_blocks);
}

#[test]
fn cutting_one_ground_column_keeps_the_frame_grounded() {
    let s = tower();
    for (i, b) in s.blocks().iter().enumerate() {
        if !(b.level == 0 && b.kind == BlockKind::Column) {
            continue;
        }
        let mut st = s.intact_state();
        st.remove_block(&s, i as u32);
        let islands = s.islands(&st);
        for (j, block) in s.blocks().iter().enumerate() {
            if j == i || is_facade(block) {
                continue;
            }
            let island = islands.island_of[j].expect("present");
            assert!(
                islands.islands[island as usize].grounded,
                "cut column {i}: block {j} ungrounded"
            );
        }
    }
}
