#![allow(dead_code)]

//! Corpus and reference solves shared by the stress laws.

pub mod cascade;
pub mod scenes;

use citygen::{Building, BuildingKind, CityLayout, CityParams, Vec2};
use std::sync::OnceLock;
use stress::{AngLin6, Solver, Start, StressGraph, Variant};
use structure::{BlockKind, Structure, StructureConfig, generate};

pub fn shipped_config() -> StructureConfig {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/world/structure.ron"
    );
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
    StructureConfig::from_ron_str(&text)
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot load {path}: {e}"))
}

fn shipped_params() -> CityParams {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/world/city.ron");
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
    ron::from_str(&text).unwrap_or_else(|e| panic!("GATE BROKEN: cannot parse {path}: {e}"))
}

fn city42() -> &'static CityLayout {
    city(42)
}

/// The shipped city of `seed` (1, 2 or 42: the golden seeds).
pub fn city(seed: u64) -> &'static CityLayout {
    static CITIES: [OnceLock<CityLayout>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    let slot = match seed {
        1 => 0,
        2 => 1,
        42 => 2,
        _ => panic!("GATE BROKEN: seed {seed} is not a golden seed"),
    };
    CITIES[slot].get_or_init(|| {
        citygen::generate(seed, &shipped_params())
            .unwrap_or_else(|e| panic!("GATE BROKEN: seed {seed} city: {e:?}"))
    })
}

/// Structure of building `index` of `seed`'s city (`None` if the generator refuses it).
pub fn seed_structure(seed: u64, index: usize) -> Option<Structure> {
    generate(&city(seed).buildings[index], &shipped_config()).ok()
}

/// The column at grid position (`i`, `j`) of `level` (`i` along X, `j` along Z, from the minimum).
pub fn grid_column(structure: &Structure, level: u32, i: usize, j: usize) -> u32 {
    grid_block(structure, BlockKind::Column, level, i, j)
}

/// The slab of bay (`i`, `j`) of `level`.
pub fn bay_slab(structure: &Structure, level: u32, i: usize, j: usize) -> u32 {
    grid_block(structure, BlockKind::Slab, level, i, j)
}

fn grid_block(structure: &Structure, kind: BlockKind, level: u32, i: usize, j: usize) -> u32 {
    let of_kind: Vec<(usize, glam::Vec3)> = structure
        .blocks()
        .iter()
        .enumerate()
        .filter(|(_, b)| b.kind == kind && b.level == level)
        .map(|(k, b)| (k, b.center))
        .collect();
    let lines = |axis: usize| {
        let mut v: Vec<f32> = of_kind.iter().map(|(_, c)| c[axis]).collect();
        v.sort_by(f32::total_cmp);
        v.dedup_by(|a, b| (*a - *b).abs() < 1e-3);
        v
    };
    let (xs, zs) = (lines(0), lines(2));
    let (x, z) = (xs[i], zs[j]);
    of_kind
        .iter()
        .find(|(_, c)| (c.x - x).abs() < 1e-3 && (c.z - z).abs() < 1e-3)
        .map(|(k, _)| *k as u32)
        .unwrap_or_else(|| panic!("GATE BROKEN: no {kind:?} at ({i}, {j}) on level {level}"))
}

/// A synthetic square tower of `bays` x `bays` 4 m bays and 3.6 m floors (the probes' towers).
pub fn tower_with(floors: u32, bays: u32, cfg: &StructureConfig) -> Structure {
    let half = bays as f32 * 2.0;
    let building = Building {
        lot: 0,
        center: Vec2::ZERO,
        axis: Vec2::X,
        half_extents: Vec2::splat(half),
        height: floors as f32 * 3.6,
        floors,
        floor_height: 3.6,
        kind: BuildingKind::Generic,
        upper_tiers: Vec::new(),
    };
    generate(&building, cfg).expect("GATE BROKEN: synthetic tower")
}

/// A named member of the corpus: `t<floors>x<bays>x<bays>` or a seed-42 building index.
#[derive(Clone, Copy, Debug)]
pub enum Member {
    Tower { floors: u32, bays: u32 },
    Seed42(usize),
}

impl Member {
    pub fn name(self) -> String {
        match self {
            Member::Tower { floors, bays } => format!("t{floors}x{bays}x{bays}"),
            Member::Seed42(i) => format!("s42b{i}"),
        }
    }

    pub fn structure(self) -> Structure {
        match self {
            Member::Tower { floors, bays } => tower_with(floors, bays, &shipped_config()),
            Member::Seed42(i) => {
                let building = city42()
                    .buildings
                    .get(i)
                    .unwrap_or_else(|| panic!("GATE BROKEN: seed 42 has no building {i}"));
                generate(building, &shipped_config()).expect("GATE BROKEN: seed 42 structure")
            }
        }
    }
}

pub const fn t(floors: u32, bays: u32) -> Member {
    Member::Tower { floors, bays }
}

/// Debug corpus of the laws.
pub const CORPUS: [Member; 5] = [t(10, 1), t(10, 2), t(30, 1), t(30, 2), Member::Seed42(541)];

/// Additions of the full corpus (release, `laws_full`).
pub const FULL_EXTRA: [Member; 6] = [
    t(40, 1),
    Member::Seed42(626),
    Member::Seed42(759),
    Member::Seed42(622),
    Member::Seed42(756),
    Member::Seed42(876),
];

/// Intact anchored graph with gravity.
pub fn gravity_graph(structure: &Structure) -> StressGraph {
    stress::gravity_graph(structure)
}

/// Generous iteration cap for reference solves.
pub fn cap(graph: &StressGraph) -> u32 {
    (40 * graph.bonds().len().max(graph.node_count())) as u32
}

/// `f64` cold solve to `tolerance`; panics if it does not converge.
pub fn solve_f64(graph: &StressGraph, variant: Variant, tolerance: f64) -> Vec<[f64; 6]> {
    let mut solver = Solver::<f64>::new(graph, variant);
    let report = solver.solve(graph, Start::Cold, cap(graph), tolerance);
    assert!(
        report.converged,
        "GATE BROKEN: f64 reference did not converge: {report:?}"
    );
    solver.impulses_f64()
}

/// `f32` cold solve to `tolerance` (the runtime type); panics if it does not converge.
pub fn solve_f32(graph: &StressGraph, variant: Variant, tolerance: f64) -> Vec<AngLin6> {
    let mut solver = Solver::<f32>::new(graph, variant);
    let report = solver.solve(graph, Start::Cold, cap(graph), tolerance);
    assert!(report.converged, "f32 solve did not converge: {report:?}");
    solver.impulses()
}

/// First block of `kind` on `level`, as a node of `graph`.
pub fn node_of(structure: &Structure, graph: &StressGraph, kind: BlockKind, level: u32) -> u32 {
    let block = structure
        .blocks()
        .iter()
        .position(|b| b.kind == kind && b.level == level)
        .unwrap_or_else(|| panic!("GATE BROKEN: no {kind:?} on level {level}"));
    graph
        .node_of_block(block as u32)
        .expect("GATE BROKEN: block is not a live node")
}

pub fn lin(v: &[f64; 6]) -> glam::DVec3 {
    glam::DVec3::new(v[3], v[4], v[5])
}

pub fn ang(v: &[f64; 6]) -> glam::DVec3 {
    glam::DVec3::new(v[0], v[1], v[2])
}
