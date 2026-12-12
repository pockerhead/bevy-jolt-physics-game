//! Frame convention on hand-built rotated buildings, the damage-zone query against an independent
//! sphere–box oracle, and compound child lists.

mod common;

use citygen::{Building, BuildingKind, Tier, Vec2};
use common::{shipped_config, sphere_box_hit};
use structure::{
    BlockKind, BondEnd, DamageZone, Structure, StructureError, StructureState, Vec3, generate,
};

fn building(axis: Vec2, floors: u32) -> Building {
    Building {
        lot: 0,
        center: Vec2::new(10.0, 20.0),
        axis,
        half_extents: Vec2::new(8.2, 4.2),
        height: floors as f32 * 3.6,
        floors,
        floor_height: 3.6,
        kind: BuildingKind::Generic,
        upper_tiers: Vec::new(),
    }
}

const AXES: [Vec2; 3] = [
    Vec2::new(1.0, 0.0),
    Vec2::new(0.0, 1.0),
    Vec2::new(0.6, 0.8),
];

fn close(a: Vec3, b: Vec3) -> bool {
    (a - b).abs().max_element() < 1e-4
}

#[test]
fn frame_maps_local_axes_to_world() {
    for axis in AXES {
        let s = generate(&building(axis, 2), &shipped_config()).unwrap();
        let f = s.frame();
        let x = Vec3::new(axis.x, 0.0, axis.y);
        let y = Vec3::Y;
        let z = Vec3::new(-axis.y, 0.0, axis.x);
        let center = Vec3::new(10.0, 0.0, 20.0);
        let p = f.to_world(Vec3::new(1.0, 2.0, 3.0));
        assert!(close(p, center + x + 2.0 * y + 3.0 * z), "axis {axis}: {p}");
        assert!(x.cross(y).dot(z) > 0.0, "axis {axis}: left-handed");
        for q in [Vec3::new(1.0, 2.0, 3.0), Vec3::new(-7.5, 30.0, 4.1)] {
            assert!(
                close(f.to_local(f.to_world(q)), q),
                "axis {axis}: round trip {q}"
            );
        }
        for (sx, sz) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
            let corner = f.to_world(Vec3::new(sx * 8.2, 0.0, sz * 4.2));
            assert!(
                close(corner, center + sx * 8.2 * x + sz * 4.2 * z),
                "axis {axis}: corner {corner}"
            );
        }
    }
    // Hand-computed: axis (0, 1) gives X = (0, 0, 1), Z = (−1, 0, 0).
    let s = generate(&building(Vec2::new(0.0, 1.0), 1), &shipped_config()).unwrap();
    assert!(close(
        s.frame().to_world(Vec3::new(1.0, 2.0, 3.0)),
        Vec3::new(7.0, 2.0, 21.0)
    ));
    assert!(close(
        s.frame().to_world(Vec3::new(8.2, 0.0, 4.2)),
        Vec3::new(5.8, 0.0, 28.2)
    ));
}

#[test]
fn one_storey_building_generates() {
    let s = generate(&building(Vec2::new(0.6, 0.8), 1), &shipped_config()).unwrap();
    // 5 × 3 column lines: 15 columns, 8 slabs, 12 perimeter bays × (panel + window).
    assert_eq!(s.blocks().len(), 15 + 8 + 24);
    let islands = s.islands(&s.intact_state());
    assert_eq!(islands.islands.len(), 1);
    assert!(islands.islands[0].grounded);
    let top = s
        .blocks()
        .iter()
        .map(|b| b.center.y + b.half_extents.y)
        .fold(0.0, f32::max);
    assert!((top - 3.6).abs() < 1e-3);
}

#[test]
fn tiered_building_generates() {
    let mut b = building(Vec2::new(0.6, 0.8), 6);
    b.upper_tiers.push(Tier {
        first_floor: 3,
        bottom: 3.0 * 3.6,
        half_extents: Vec2::new(4.2, 4.2),
    });
    let s = generate(&b, &shipped_config()).unwrap();
    for level in 0..6 {
        let n = s.blocks().iter().filter(|x| x.level == level).count();
        // Base 5 × 3 lines; tier keeps 3 × 3: 9 columns, 4 slabs, 8 bays × 2.
        let expected = if level < 3 { 47 } else { 29 };
        assert_eq!(n, expected, "level {level}");
    }
    let islands = s.islands(&s.intact_state());
    assert_eq!(islands.islands.len(), 1);
    assert!(islands.islands[0].grounded);
}

fn rotated() -> Structure {
    generate(&building(Vec2::new(0.6, 0.8), 12), &shipped_config()).unwrap()
}

/// Zone computed by brute force from the oracle and the bond list.
fn oracle_zone(s: &Structure, st: &StructureState, center: Vec3, radius: f32) -> DamageZone {
    let in_zone: Vec<bool> = s
        .blocks()
        .iter()
        .enumerate()
        .map(|(i, b)| st.present(i as u32) && sphere_box_hit(b, center, radius))
        .collect();
    let mut zone = DamageZone {
        blocks: (0..s.blocks().len() as u32)
            .filter(|&i| in_zone[i as usize])
            .collect(),
        ..DamageZone::default()
    };
    for (id, b) in s.bonds().iter().enumerate() {
        if !st.intact(id as u32) {
            continue;
        }
        let a_in = in_zone[b.a as usize];
        let b_in = match b.b {
            BondEnd::Ground => false,
            BondEnd::Block(x) => in_zone[x as usize],
        };
        if a_in && b_in {
            zone.inner_bonds.push(id as u32);
        } else if a_in || b_in {
            zone.edge_bonds.push(id as u32);
        }
    }
    zone
}

fn first(s: &Structure, kind: BlockKind, level: u32) -> u32 {
    s.blocks()
        .iter()
        .position(|b| b.kind == kind && b.level == level)
        .expect("block exists") as u32
}

#[test]
fn damage_zone_matches_the_oracle() {
    let s = rotated();
    let st = s.intact_state();
    let corner = s.blocks()[first(&s, BlockKind::Column, 10) as usize].center;
    for radius in [4.0, 6.0, 10.0, 15.0] {
        let zone = s.damage_zone(&st, corner, radius).unwrap();
        assert_eq!(
            zone,
            oracle_zone(&s, &st, corner, radius),
            "radius {radius}"
        );
        assert!(!zone.blocks.is_empty() && !zone.edge_bonds.is_empty());
        for list in [&zone.blocks, &zone.inner_bonds, &zone.edge_bonds] {
            assert!(
                list.windows(2).all(|w| w[0] < w[1]),
                "radius {radius}: not ascending"
            );
        }
    }
}

#[test]
fn damage_zone_boundaries() {
    let s = rotated();
    let st = s.intact_state();
    let slab_id = first(&s, BlockKind::Slab, 10);
    let slab = s.blocks()[slab_id as usize];
    let edge_x = slab.center.x + slab.half_extents.x;
    // Touches the slab's +X face, far from its center.
    let near = Vec3::new(edge_x + 0.5, slab.center.y, slab.center.z);
    assert!((near - slab.center).length() > 1.0);
    assert!(
        s.damage_zone(&st, near, 0.6)
            .unwrap()
            .blocks
            .contains(&slab_id)
    );
    // Exact tangency.
    let tangent = Vec3::new(edge_x + 0.25, slab.center.y, slab.center.z);
    let r = tangent.x - edge_x;
    assert!(
        s.damage_zone(&st, tangent, r)
            .unwrap()
            .blocks
            .contains(&slab_id)
    );
    // Radius 0 inside the block.
    assert!(
        s.damage_zone(&st, slab.center, 0.0)
            .unwrap()
            .blocks
            .contains(&slab_id)
    );
    // Far miss.
    assert_eq!(
        s.damage_zone(&st, Vec3::new(1000.0, 0.0, 1000.0), 1.0)
            .unwrap(),
        DamageZone::default()
    );
}

#[test]
fn damage_zone_respects_damage_and_ground() {
    let s = rotated();
    let column = first(&s, BlockKind::Column, 0);
    let center = s.blocks()[column as usize].center;
    let st = s.intact_state();
    let zone = s.damage_zone(&st, center, 0.5).unwrap();
    let ground = s
        .neighbours(column)
        .iter()
        .find(|n| n.0 == BondEnd::Ground)
        .expect("ground bond")
        .1;
    assert!(zone.blocks.contains(&column));
    assert!(
        zone.edge_bonds.contains(&ground),
        "ground bond of a zone column is an edge"
    );

    let mut damaged = s.intact_state();
    damaged.break_bond(ground);
    let other = first(&s, BlockKind::Slab, 0);
    damaged.remove_block(&s, other);
    let zone = s.damage_zone(&damaged, center, 6.0).unwrap();
    assert!(!zone.blocks.contains(&other));
    assert!(!zone.edge_bonds.contains(&ground) && !zone.inner_bonds.contains(&ground));
    assert_eq!(zone, oracle_zone(&s, &damaged, center, 6.0));
}

#[test]
fn damage_zone_world_uses_the_frame() {
    let s = rotated();
    let st = s.intact_state();
    let local =
        s.blocks()[first(&s, BlockKind::Column, 5) as usize].center + Vec3::new(0.3, 0.1, -0.2);
    let world = s.frame().to_world(local);
    assert!(
        (world - local).length() > 1.0,
        "the frame must actually move the point"
    );
    assert_eq!(
        s.damage_zone_world(&st, world, 5.0).unwrap(),
        s.damage_zone(&st, s.frame().to_local(world), 5.0).unwrap()
    );
}

#[test]
fn invalid_queries_rejected() {
    let s = rotated();
    let st = s.intact_state();
    for (center, radius) in [
        (Vec3::ZERO, -0.1),
        (Vec3::ZERO, f32::NAN),
        (Vec3::ZERO, f32::INFINITY),
        (Vec3::new(f32::NAN, 0.0, 0.0), 1.0),
        (Vec3::new(0.0, f32::INFINITY, 0.0), 1.0),
    ] {
        assert!(
            matches!(
                s.damage_zone(&st, center, radius),
                Err(StructureError::InvalidQuery(_))
            ),
            "{center} {radius}"
        );
    }
}

#[test]
fn compound_children_follow_the_mask() {
    let s = rotated();
    let n = s.blocks().len();
    let full = s.compound_children(&vec![true; n]);
    assert_eq!(full.len(), n);
    for (i, c) in full.iter().enumerate() {
        assert_eq!(c.block, i as u32);
        assert_eq!(c.center, s.blocks()[i].center);
        assert_eq!(c.half_extents, s.blocks()[i].half_extents);
    }
    let sparse: Vec<bool> = (0..n).map(|i| i % 3 == 1).collect();
    let ids: Vec<u32> = s
        .compound_children(&sparse)
        .iter()
        .map(|c| c.block)
        .collect();
    assert_eq!(
        ids,
        (0..n as u32).filter(|i| i % 3 == 1).collect::<Vec<_>>()
    );
    assert!(s.compound_children(&vec![false; n]).is_empty());
}
