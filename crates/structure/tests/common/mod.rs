#![allow(dead_code)]

//! Shared fixtures and independent oracles. The oracles re-derive contacts, eligibility,
//! reachability and thresholds from block data and config, without calling the crate's internals.

use citygen::{Building, BuildingKind, CityParams, Vec2};
use std::collections::BTreeSet;
use std::sync::OnceLock;
use structure::{
    Block, BlockKind, Bond, BondEnd, BondKind, G, Material, Structure, StructureConfig, Vec3,
    generate,
};

pub const SEEDS: [u64; 3] = [1, 2, 42];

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

pub fn shipped_params() -> CityParams {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/world/city.ron");
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
    let params: CityParams =
        ron::from_str(&text).unwrap_or_else(|e| panic!("GATE BROKEN: cannot parse {path}: {e}"));
    params
        .validate()
        .unwrap_or_else(|e| panic!("GATE BROKEN: {path} fails validate: {e}"));
    params
}

/// Shipped config shaped like the spike: no facade, concrete at the spike's 2400 kg/m³.
pub fn spike_config() -> StructureConfig {
    let mut cfg = StructureConfig {
        facade: None,
        ..shipped_config()
    };
    cfg.materials.concrete.density_kg_m3 = 2400.0;
    cfg
}

pub fn spike_facade_config() -> StructureConfig {
    StructureConfig {
        facade: shipped_config().facade,
        ..spike_config()
    }
}

/// The spike's 4 × 4-column tower footprint, 3.6 m floors.
pub fn spike_tower(floors: u32) -> Building {
    Building {
        lot: 0,
        center: Vec2::ZERO,
        axis: Vec2::X,
        half_extents: Vec2::splat(6.2),
        height: floors as f32 * 3.6,
        floors,
        floor_height: 3.6,
        kind: BuildingKind::Generic,
        upper_tiers: Vec::new(),
    }
}

pub struct CorpusEntry {
    pub seed: u64,
    pub index: usize,
    pub building: Building,
    pub structure: Structure,
}

/// Generates the structure of every building of `seed`; any failure names seed and index.
pub fn structures_of(seed: u64, params: &CityParams, cfg: &StructureConfig) -> Vec<CorpusEntry> {
    let city = citygen::generate(seed, params).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
    city.buildings
        .into_iter()
        .enumerate()
        .map(|(index, building)| {
            let structure = generate(&building, cfg)
                .unwrap_or_else(|e| panic!("seed {seed} building {index}: {e}"));
            CorpusEntry {
                seed,
                index,
                building,
                structure,
            }
        })
        .collect()
}

/// Every building of the golden seeds, generated once per test binary.
pub fn corpus() -> &'static [CorpusEntry] {
    static CORPUS: OnceLock<Vec<CorpusEntry>> = OnceLock::new();
    CORPUS.get_or_init(|| {
        let (params, cfg) = (shipped_params(), shipped_config());
        let all: Vec<CorpusEntry> = SEEDS
            .iter()
            .flat_map(|&seed| structures_of(seed, &params, &cfg))
            .collect();
        for seed in SEEDS {
            assert!(
                all.iter().any(|e| e.seed == seed),
                "GATE BROKEN: seed {seed} has no buildings"
            );
        }
        all
    })
}

pub fn rel(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        a.abs()
    } else {
        (a - b).abs() / b.abs()
    }
}

/// Per-axis separation of two boxes: the gap when apart, minus the overlap length when overlapping.
pub fn aabb_separation(a: &Block, b: &Block) -> [f32; 3] {
    let (amin, amax, bmin, bmax) = (
        a.center - a.half_extents,
        a.center + a.half_extents,
        b.center - b.half_extents,
        b.center + b.half_extents,
    );
    let mut out = [0.0; 3];
    for k in 0..3 {
        out[k] = if amax[k] <= bmin[k] {
            bmin[k] - amax[k]
        } else if bmax[k] <= amin[k] {
            amin[k] - bmax[k]
        } else {
            -(amax[k].min(bmax[k]) - amin[k].max(bmin[k]))
        };
    }
    out
}

/// Sphere–box membership by closest point, touching included; f64 so squares cannot overflow.
pub fn sphere_box_hit(block: &Block, center: Vec3, radius: f32) -> bool {
    let lo = block.center - block.half_extents;
    let hi = block.center + block.half_extents;
    let mut d2 = 0.0f64;
    for k in 0..3 {
        let (c, lo, hi) = (f64::from(center[k]), f64::from(lo[k]), f64::from(hi[k]));
        let d = if c < lo {
            lo - c
        } else if c > hi {
            c - hi
        } else {
            0.0
        };
        d2 += d * d;
    }
    d2 <= f64::from(radius) * f64::from(radius)
}

/// Oracle face contact: `(normal axis, size on the two other axes)`.
pub fn oracle_contact(a: &Block, b: &Block, cfg: &StructureConfig) -> Option<(usize, [f32; 2])> {
    let sep = aabb_separation(a, b);
    let reach = cfg.gap + cfg.contact_tolerance;
    let normals: Vec<usize> = (0..3)
        .filter(|&k| sep[k] >= 0.0 && sep[k] <= reach)
        .collect();
    let &[axis] = normals.as_slice() else {
        return None;
    };
    let others: Vec<usize> = (0..3).filter(|&k| k != axis).collect();
    if others.iter().any(|&k| -sep[k] < cfg.min_contact_overlap) {
        return None;
    }
    Some((axis, [-sep[others[0]], -sep[others[1]]]))
}

/// Oracle eligibility table, written independently of the crate's.
pub fn oracle_kind(ia: u32, a: &Block, ib: u32, b: &Block) -> Option<BondKind> {
    let facade = |k: BlockKind| matches!(k, BlockKind::WallPanel | BlockKind::Window);
    if facade(a.kind) || facade(b.kind) {
        let hosted = (facade(a.kind) && b.kind == BlockKind::Column && a.host == Some(ib))
            || (facade(b.kind) && a.kind == BlockKind::Column && b.host == Some(ia));
        return hosted.then_some(BondKind::Attachment);
    }
    match (a.kind, b.kind) {
        (BlockKind::Column, BlockKind::Slab) | (BlockKind::Slab, BlockKind::Column) => {
            Some(BondKind::Vertical)
        }
        (BlockKind::Slab, BlockKind::Slab) if a.level == b.level => Some(BondKind::Lateral),
        _ => None,
    }
}

/// Bond set `(a, b, kind)` the oracle expects: eligible contacting pairs within adjacent levels plus
/// ground bonds of level-0 columns standing within reach of the ground.
pub fn oracle_bonds(blocks: &[Block], cfg: &StructureConfig) -> BTreeSet<(u32, BondEnd, u8)> {
    let mut out = BTreeSet::new();
    let reach = cfg.gap + cfg.contact_tolerance;
    for (i, a) in blocks.iter().enumerate() {
        let ia = i as u32;
        if a.kind == BlockKind::Column && a.level == 0 && a.center.y - a.half_extents.y <= reach {
            out.insert((ia, BondEnd::Ground, kind_code(BondKind::Ground)));
        }
        for (j, b) in blocks.iter().enumerate().skip(i + 1) {
            // Blocks are level-major (asserted in `laws.rs`), so later blocks are higher still.
            if b.level > a.level + 1 {
                break;
            }
            let ib = j as u32;
            if let (Some(kind), Some(_)) = (oracle_kind(ia, a, ib, b), oracle_contact(a, b, cfg)) {
                out.insert((ia, BondEnd::Block(ib), kind_code(kind)));
            }
        }
    }
    out
}

pub fn kind_code(kind: BondKind) -> u8 {
    match kind {
        BondKind::Ground => 0,
        BondKind::Vertical => 1,
        BondKind::Lateral => 2,
        BondKind::Attachment => 3,
    }
}

pub fn bond_set(s: &Structure) -> BTreeSet<(u32, BondEnd, u8)> {
    s.bonds()
        .iter()
        .map(|b| (b.a, b.b, kind_code(b.kind)))
        .collect()
}

/// Blocks reachable from the ground over the given bonds (independent BFS on the bond list).
pub fn grounded_by_bfs(
    block_count: usize,
    bonds: &[Bond],
    usable: impl Fn(usize) -> bool,
) -> Vec<bool> {
    let mut adj = vec![Vec::new(); block_count];
    let mut reached = vec![false; block_count];
    let mut queue = std::collections::VecDeque::new();
    for (id, bond) in bonds.iter().enumerate() {
        if !usable(id) {
            continue;
        }
        match bond.b {
            BondEnd::Ground => {
                if !reached[bond.a as usize] {
                    reached[bond.a as usize] = true;
                    queue.push_back(bond.a as usize);
                }
            }
            BondEnd::Block(b) => {
                adj[bond.a as usize].push(b as usize);
                adj[b as usize].push(bond.a as usize);
            }
        }
    }
    while let Some(v) = queue.pop_front() {
        for &u in &adj[v] {
            if !reached[u] {
                reached[u] = true;
                queue.push_back(u);
            }
        }
    }
    reached
}

fn strength(cfg: &StructureConfig, m: Material) -> f64 {
    f64::from(match m {
        Material::Concrete => cfg.materials.concrete.failure_strength_pa,
        Material::Steel => cfg.materials.steel.failure_strength_pa,
        Material::Glass => cfg.materials.glass.failure_strength_pa,
    })
}

/// `(max_force, max_torque)` the owner's rule gives for `bond`, with its contact recomputed from
/// block geometry and its static load taken from the bond.
pub fn oracle_threshold(blocks: &[Block], bond: &Bond, cfg: &StructureConfig) -> (f64, f64) {
    let a = &blocks[bond.a as usize];
    let (effective, size) = match bond.b {
        BondEnd::Ground => (
            strength(cfg, a.material),
            [2.0 * a.half_extents.x, 2.0 * a.half_extents.z],
        ),
        BondEnd::Block(ib) => {
            let b = &blocks[ib as usize];
            let (_, size) = oracle_contact(a, b, cfg).expect("bond without oracle contact");
            let mut s = strength(cfg, a.material).min(strength(cfg, b.material));
            let facade = [a, b]
                .into_iter()
                .find(|x| matches!(x.kind, BlockKind::WallPanel | BlockKind::Window));
            if let Some(f) = facade {
                let fc = cfg.facade.as_ref().expect("facade config");
                let joint = if f.kind == BlockKind::WallPanel {
                    fc.panel_joint
                } else {
                    fc.window_joint
                };
                let joint_pa = match joint {
                    structure::Joint::Mortar => cfg.joints.mortar.strength_pa,
                    structure::Joint::GlazingSealant => cfg.joints.glazing_sealant.strength_pa,
                };
                s = s.min(f64::from(joint_pa));
            }
            (s, size)
        }
    };
    let area = f64::from(size[0]) * f64::from(size[1]);
    let material_force = effective * area * f64::from(cfg.strength_scale);
    let force = material_force.max(f64::from(cfg.static_margin) * f64::from(bond.static_load));
    let lever = 0.5 * f64::from(size[0].min(size[1]));
    (force, force * lever)
}

pub fn ground_load(s: &Structure) -> f64 {
    s.bonds()
        .iter()
        .filter(|b| b.kind == BondKind::Ground)
        .map(|b| f64::from(b.static_load))
        .sum()
}

pub fn assert_ground_load_conserved(s: &Structure, tag: &str) {
    let expected = G * s.total_mass();
    let got = ground_load(s);
    assert!(
        rel(got, expected) <= 1e-4,
        "{tag}: ground load {got} vs G·M {expected}"
    );
}

/// State with every level-0 column removed.
pub fn cut_ground_columns(s: &Structure) -> structure::StructureState {
    let mut st = s.intact_state();
    for (i, b) in s.blocks().iter().enumerate() {
        if b.level == 0 && b.kind == BlockKind::Column {
            st.remove_block(s, i as u32);
        }
    }
    st
}
