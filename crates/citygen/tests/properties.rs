mod common;

use citygen::{
    BuildingKind, CityLayout, RoadClass, Vec2, centroid, contains_convex, convex_overlap,
    dist_point_segment,
};
use common::{layouts, shipped_params};

fn reached(count: usize, start: usize, next: &[Vec<usize>]) -> Vec<bool> {
    let mut seen = vec![false; count];
    let mut stack = vec![start];
    seen[start] = true;
    while let Some(at) = stack.pop() {
        for &n in &next[at] {
            if !seen[n] {
                seen[n] = true;
                stack.push(n);
            }
        }
    }
    seen
}

fn undirected(count: usize, edges: impl Iterator<Item = (u32, u32)>) -> Vec<Vec<usize>> {
    let mut next = vec![Vec::new(); count];
    for (a, b) in edges {
        next[a as usize].push(b as usize);
        next[b as usize].push(a as usize);
    }
    next
}

fn aabb(poly: &[Vec2]) -> (Vec2, Vec2) {
    poly.iter().fold(
        (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY)),
        |(lo, hi), &p| (lo.min(p), hi.max(p)),
    )
}

fn district_of_building(layout: &CityLayout, building: usize) -> u32 {
    let lot = layout.buildings[building].lot as usize;
    layout.blocks[layout.lots[lot].block as usize].district
}

#[test]
fn road_graph_connected() {
    for (seed, layout) in layouts() {
        let roads = &layout.roads;
        assert_eq!(
            roads.nodes[roads.center as usize],
            Vec2::ZERO,
            "seed {seed}: centre node"
        );
        let next = undirected(roads.nodes.len(), roads.edges.iter().map(|e| (e.a, e.b)));
        let seen = reached(roads.nodes.len(), roads.center as usize, &next);
        let missing = seen.iter().filter(|s| !**s).count();
        assert_eq!(missing, 0, "seed {seed}: {missing} road nodes unreachable");
    }
}

#[test]
fn lane_graph_strongly_connected() {
    for (seed, layout) in layouts() {
        let lanes = &layout.lanes;
        let n = lanes.lanes.len();
        assert!(n > 0, "seed {seed}: no lanes");
        let mut forward = vec![Vec::new(); n];
        let mut backward = vec![Vec::new(); n];
        for c in &lanes.connectors {
            forward[c.from as usize].push(c.to as usize);
            backward[c.to as usize].push(c.from as usize);
        }
        for (name, next) in [("forward", &forward), ("backward", &backward)] {
            let missing = reached(n, 0, next).iter().filter(|s| !**s).count();
            assert_eq!(
                missing, 0,
                "seed {seed}: {missing} lanes unreachable {name} from lane 0"
            );
        }
    }
}

#[test]
fn sidewalk_graph_connected() {
    for (seed, layout) in layouts() {
        let walk = &layout.sidewalks;
        assert!(!walk.nodes.is_empty(), "seed {seed}: no sidewalk nodes");
        let next = undirected(walk.nodes.len(), walk.edges.iter().copied());
        let missing = reached(walk.nodes.len(), 0, &next)
            .iter()
            .filter(|s| !**s)
            .count();
        assert_eq!(
            missing, 0,
            "seed {seed}: {missing} sidewalk nodes unreachable"
        );
    }
}

#[test]
fn lots_do_not_overlap() {
    for (seed, layout) in layouts() {
        let boxes = layout
            .lots
            .iter()
            .map(|l| aabb(&l.polygon))
            .collect::<Vec<_>>();
        for (i, lot) in layout.lots.iter().enumerate() {
            let inner = &layout.blocks[lot.block as usize].inner;
            for &p in &lot.polygon {
                assert!(
                    contains_convex(inner, p, 1e-3),
                    "seed {seed}: lot {i} leaves its block at {p}"
                );
            }
            for j in i + 1..layout.lots.len() {
                let (a, b) = (boxes[i], boxes[j]);
                if a.1.x <= b.0.x || b.1.x <= a.0.x || a.1.y <= b.0.y || b.1.y <= a.0.y {
                    continue;
                }
                let depth = convex_overlap(&lot.polygon, &layout.lots[j].polygon);
                assert!(
                    depth <= 1e-3,
                    "seed {seed}: lots {i} and {j} overlap by {depth} m"
                );
            }
        }
    }
}

fn street_sides(layout: &CityLayout, block: usize) -> Vec<(Vec2, Vec2, RoadClass)> {
    let b = &layout.blocks[block];
    let n = b.inner.len();
    (0..n)
        .map(|k| {
            (
                b.inner[k],
                b.inner[(k + 1) % n],
                layout.roads.edges[b.sides[k] as usize].class,
            )
        })
        .collect()
}

#[test]
fn lots_face_a_street() {
    let params = shipped_params();
    for (seed, layout) in layouts() {
        for (id, block) in layout.blocks.iter().enumerate() {
            if block.is_park || block.inner.is_empty() {
                continue;
            }
            assert_eq!(
                block.inner.len(),
                block.sides.len(),
                "seed {seed}: block {id} inner/sides"
            );
            for (k, &side) in block.sides.iter().enumerate() {
                assert!(
                    (side as usize) < layout.roads.edges.len(),
                    "seed {seed}: block {id} side {k} dead edge"
                );
                let edge = layout.roads.edges[side as usize];
                let (p, q) = (
                    layout.roads.nodes[edge.a as usize],
                    layout.roads.nodes[edge.b as usize],
                );
                let dir = (q - p).normalize();
                let (s0, s1) = (block.inner[k], block.inner[(k + 1) % block.inner.len()]);
                let parallel = (s1 - s0).normalize().perp_dot(dir).abs();
                assert!(
                    parallel <= 1e-3,
                    "seed {seed}: block {id} side {k} not parallel ({parallel})"
                );
                let expected = params.half_carriageway(edge.class) + params.sidewalk(edge.class);
                for s in [s0, s1] {
                    let distance = (s - p).perp_dot(dir).abs();
                    assert!(
                        (distance - expected).abs() <= 1e-2,
                        "seed {seed}: block {id} side {k} at {distance} m from its road, expected {expected}"
                    );
                }
            }
        }
        for (i, lot) in layout.lots.iter().enumerate() {
            let block = &layout.blocks[lot.block as usize];
            let min_frontage = params
                .district(layout.districts[block.district as usize].kind)
                .min_frontage;
            let streets = street_sides(layout, lot.block as usize);
            let n = lot.polygon.len();
            let faces = (0..n).any(|k| {
                let (a, b) = (lot.polygon[k], lot.polygon[(k + 1) % n]);
                (b - a).length() >= min_frontage - 1e-3
                    && streets.iter().any(|&(s0, s1, class)| {
                        class != RoadClass::Alley
                            && dist_point_segment(a, s0, s1) <= 1e-3
                            && dist_point_segment(b, s0, s1) <= 1e-3
                    })
            });
            assert!(
                faces,
                "seed {seed}: lot {i} has no frontage of {min_frontage} m on a street"
            );
        }
    }
}

#[test]
fn buildings_inside_lots() {
    for (seed, layout) in layouts() {
        assert!(!layout.buildings.is_empty(), "seed {seed}: no buildings");
        for (i, b) in layout.buildings.iter().enumerate() {
            assert!(
                b.height > 0.0,
                "seed {seed}: building {i} height {}",
                b.height
            );
            let (u, v) = (b.axis, b.axis.perp());
            let lot = &layout.lots[b.lot as usize].polygon;
            for (su, sv) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                let corner = b.center + u * (su * b.half_extents.x) + v * (sv * b.half_extents.y);
                assert!(
                    contains_convex(lot, corner, 1e-3),
                    "seed {seed}: building {i} corner {corner} outside lot"
                );
            }
        }
    }
}

#[test]
fn player_spawn_on_sidewalk() {
    let params = shipped_params();
    for (seed, layout) in layouts() {
        let spawn = layout.player_spawn;
        let on_sidewalk = layout.roads.edges.iter().any(|e| {
            let half = params.half_carriageway(e.class);
            let (p, q) = (
                layout.roads.nodes[e.a as usize],
                layout.roads.nodes[e.b as usize],
            );
            let d = dist_point_segment(spawn, p, q);
            e.class != RoadClass::Alley && d >= half && d <= half + params.sidewalk(e.class)
        });
        assert!(
            on_sidewalk,
            "seed {seed}: spawn {spawn} is not on a sidewalk"
        );
        for (i, lot) in layout.lots.iter().enumerate() {
            assert!(
                !contains_convex(&lot.polygon, spawn, 0.0),
                "seed {seed}: spawn inside lot {i}"
            );
        }
    }
}

#[test]
fn landmarks_exist() {
    let params = shipped_params();
    for (seed, layout) in layouts() {
        let lm = layout.landmarks;
        let tower = &layout.buildings[lm.tower as usize];
        assert_eq!(tower.kind, BuildingKind::Tower, "seed {seed}: tower kind");
        let towers = layout
            .buildings
            .iter()
            .filter(|b| b.kind == BuildingKind::Tower)
            .count();
        assert_eq!(towers, 1, "seed {seed}: tower count");
        for (i, b) in layout.buildings.iter().enumerate() {
            assert!(
                i == lm.tower as usize || b.height < tower.height,
                "seed {seed}: building {i} height {} not below tower {}",
                b.height,
                tower.height
            );
        }
        let plaza_lots = (0..layout.lots.len())
            .filter(|&l| layout.lots[l].block == lm.plaza)
            .collect::<Vec<_>>();
        assert_eq!(
            plaza_lots.len(),
            1,
            "seed {seed}: plaza lots {plaza_lots:?}"
        );
        let on_plaza = (0..layout.buildings.len())
            .filter(|&b| layout.buildings[b].lot as usize == plaza_lots[0])
            .collect::<Vec<_>>();
        assert_eq!(
            on_plaza,
            [lm.tower as usize],
            "seed {seed}: plaza buildings"
        );
        let park = &layout.blocks[lm.park as usize];
        assert!(park.is_park, "seed {seed}: park block not a park");
        assert_ne!(lm.park, lm.plaza, "seed {seed}: park == plaza");
        let r = centroid(&park.inner).length();
        assert!(
            r <= params.landmarks.park_radius,
            "seed {seed}: park at {r} m from the centre"
        );
    }
}

#[test]
fn setback_tiers_nested() {
    let params = shipped_params();
    let m = &params.massing;
    let mut tiered_non_tower_on_seed_1 = false;
    for (seed, layout) in layouts() {
        for (i, b) in layout.buildings.iter().enumerate() {
            let floor_h = if b.kind == BuildingKind::Tower {
                params.districts.downtown.floor_height
            } else {
                params
                    .district(layout.districts[district_of_building(layout, i) as usize].kind)
                    .floor_height
            };
            if ((b.height / floor_h).round() as u32) < m.setback_min_floors {
                assert!(
                    b.upper_tiers.is_empty(),
                    "seed {seed}: low building {i} has tiers"
                );
                continue;
            }
            let (mut prev_bottom, mut prev_half) = (0.0, b.half_extents);
            for (k, tier) in b.upper_tiers.iter().enumerate() {
                assert!(
                    tier.bottom > prev_bottom && tier.bottom < b.height,
                    "seed {seed}: building {i} tier {k} bottom {}",
                    tier.bottom
                );
                let floors = tier.bottom / floor_h;
                assert!(
                    (floors - floors.round()).abs() < 1e-3,
                    "seed {seed}: building {i} tier {k} bottom {} is not on a floor",
                    tier.bottom
                );
                let expected = prev_half - Vec2::splat(m.setback_inset);
                assert!(
                    (tier.half_extents - expected).length() < 1e-4,
                    "seed {seed}: building {i} tier {k} half {} expected {expected}",
                    tier.half_extents
                );
                assert!(
                    tier.half_extents.min_element() >= m.setback_min_half,
                    "seed {seed}: building {i} tier {k} too thin"
                );
                (prev_bottom, prev_half) = (tier.bottom, tier.half_extents);
            }
            if *seed == 1 && b.kind != BuildingKind::Tower && !b.upper_tiers.is_empty() {
                tiered_non_tower_on_seed_1 = true;
            }
        }
    }
    assert!(
        tiered_non_tower_on_seed_1,
        "seed 1: no building besides the tower has setback tiers"
    );
}

#[test]
fn floor_structure_consistent() {
    let params = shipped_params();
    let tier_floors = params.massing.setback_tier_floors;
    let (mut tiered_generic, mut untiered_generic) = (false, false);
    for (seed, layout) in layouts() {
        let mut towers = 0;
        for (i, b) in layout.buildings.iter().enumerate() {
            let expected = if b.kind == BuildingKind::Tower {
                assert_eq!(
                    b.floors, params.landmarks.tower_floors,
                    "seed {seed}: tower {i} floors"
                );
                assert!(
                    !b.upper_tiers.is_empty(),
                    "seed {seed}: tower {i} has no setback tiers"
                );
                towers += 1;
                &params.districts.downtown
            } else {
                let d = params
                    .district(layout.districts[district_of_building(layout, i) as usize].kind);
                assert!(
                    (d.floors.0..=d.floors.1).contains(&b.floors),
                    "seed {seed}: building {i} floors {} outside {:?}",
                    b.floors,
                    d.floors
                );
                if b.upper_tiers.is_empty() {
                    untiered_generic = true;
                } else {
                    tiered_generic = true;
                }
                d
            };
            assert!(b.floors > 0, "seed {seed}: building {i} has no floors");
            assert!(
                b.floor_height.is_finite() && b.floor_height > 0.0,
                "seed {seed}: building {i} floor height {}",
                b.floor_height
            );
            assert_eq!(
                b.floor_height, expected.floor_height,
                "seed {seed}: building {i} floor height"
            );
            let height = b.floors as f32 * b.floor_height;
            assert!(
                (height - b.height).abs() <= 1e-3,
                "seed {seed}: building {i}: {} floors x {} m = {height} m, height {} m",
                b.floors,
                b.floor_height,
                b.height
            );
            let mut prev = 0;
            for (k, tier) in b.upper_tiers.iter().enumerate() {
                assert_eq!(
                    tier.first_floor,
                    (k as u32 + 1) * tier_floors,
                    "seed {seed}: building {i} tier {k} first floor"
                );
                assert!(
                    tier.first_floor > prev && tier.first_floor < b.floors,
                    "seed {seed}: building {i} tier {k} first floor {} not in ({prev}, {})",
                    tier.first_floor,
                    b.floors
                );
                let bottom = tier.first_floor as f32 * b.floor_height;
                assert!(
                    (bottom - tier.bottom).abs() <= 1e-3,
                    "seed {seed}: building {i} tier {k}: floor {} at {bottom} m, bottom {} m",
                    tier.first_floor,
                    tier.bottom
                );
                prev = tier.first_floor;
            }
            // Base, tiers and top form contiguous nonempty half-open floor ranges.
            let bounds = std::iter::once(0)
                .chain(b.upper_tiers.iter().map(|t| t.first_floor))
                .chain(std::iter::once(b.floors))
                .collect::<Vec<_>>();
            for (k, pair) in bounds.windows(2).enumerate() {
                assert!(
                    pair[0] < pair[1],
                    "seed {seed}: building {i} floor range {k} is {}..{}",
                    pair[0],
                    pair[1]
                );
            }
        }
        assert_eq!(towers, 1, "seed {seed}: tower count");
    }
    assert!(
        tiered_generic,
        "no non-tower building with tiers in the corpus"
    );
    assert!(
        untiered_generic,
        "no non-tower building without tiers in the corpus"
    );
}
