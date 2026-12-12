//! Collapse cue laws (TASK-031). Each returns the violated laws; a missing input is a loud
//! `GATE BROKEN` panic. The scenes: the island drop scene (`islands::drop_run`), the punch scene
//! (`punch::punch_scene`), G-NORM's landing (`hits::landing`) and the level-10 demolition of
//! t30x2x2 with its facade (`material_scene`).

use super::hits::Landing;
use super::islands::{DropRun, HomeKey};
use super::punch::PunchReport;
use super::{SCENE_STEPS, demolish_level, tower_scene, watch};
use crate::common::model_d::*;
use bevy::prelude::*;
use game::destruction::{CollapseCue, CueKind, CueStats, LogEntry};
use std::collections::{BTreeMap, BTreeSet};
use structure::{BondEnd, Frame, Material};

pub const DET_LAW: &str = "cue determinism";
pub const BREAK_COUNT_LAW: &str = "break cues conserve the broken bonds";
pub const BREAK_POS_LAW: &str = "break cues lie at their bonds";
pub const PART_LAW: &str = "one part cue per separated part";
pub const PART_POS_LAW: &str = "part cues lie at their cut anchors";
pub const FRAG_LAW: &str = "fragment cues conserve the fragment mass";
pub const FRAG_DIR_LAW: &str = "fragment cues follow the throw";
pub const FRAG_POS_LAW: &str = "fragment cues lie in their key block's cell";
pub const LANDING_LAW: &str = "landing cues carry the landing impulse";
pub const LANDING_POS_LAW: &str = "landing cues lie on the stump";
pub const LANDING_DIR_LAW: &str = "landing cues point up, away from what was hit";
pub const OUTWARD_LAW: &str = "break and part cues point away from their body's axis";
pub const IMPACT_LAW: &str = "an impact cue at the ball";
pub const MATERIAL_LAW: &str = "cue materials are their blocks'";

/// Cue derivation wall time over updates: (p95, max), ms.
pub fn wall_ms(ns: &[u64]) -> (f64, f64) {
    if ns.is_empty() {
        return (0.0, 0.0);
    }
    let mut v = ns.to_vec();
    v.sort_unstable();
    let p95 = v[((v.len() - 1) as f64 * 0.95).round() as usize];
    (p95 as f64 / 1e6, v[v.len() - 1] as f64 / 1e6)
}

/// The kinds present in `cues`.
pub fn kinds(cues: &[CollapseCue]) -> BTreeSet<CueKind> {
    cues.iter().map(|c| c.kind).collect()
}

/// Cues per kind, for the gate lines.
pub fn count(cues: &[CollapseCue]) -> BTreeMap<CueKind, usize> {
    let mut out = BTreeMap::new();
    for c in cues {
        *out.entry(c.kind).or_default() += 1;
    }
    out
}

/// Two cue streams are equal by bits.
pub fn determinism_laws(what: &str, a: &[CollapseCue], b: &[CollapseCue]) -> Vec<String> {
    let (x, y): (Vec<_>, Vec<_>) = (
        a.iter().map(CollapseCue::bits).collect(),
        b.iter().map(CollapseCue::bits).collect(),
    );
    if x == y {
        return Vec::new();
    }
    let first = x.iter().zip(&y).position(|(p, q)| p != q);
    vec![format!(
        "{DET_LAW}: {what}: {} vs {} cues, first difference {:?}",
        x.len(),
        y.len(),
        first.map(|i| (&a[i], &b[i]))
    )]
}

/// Steps the burst is watched after its hit. With pattern pieces of 4-6 cells the towers make at
/// most two islands each in 480 steps, which the scramble leaves in their order (also with the
/// demolition at level 5, 6, 8, 12, 15, 18 or 20); in 960 steps they make 3-8 each (22 Split cues)
/// and the scramble reorders them.
const BURST_STEPS: u64 = 960;

/// Four t30x2x2 demolished at level 10 in one update.
pub struct BurstRun {
    /// The cues, steps counted from the hit (the precompute wait before it depends on the pool).
    pub cues: Vec<CollapseCue>,
    /// Per building, the smallest block of each island body when first seen, in the order of the
    /// bodies' entities.
    pub island_order: BTreeMap<u64, Vec<u32>>,
    /// The `DestructionLog` at the end (absolute steps) and the hit's step.
    pub log: Vec<LogEntry>,
    pub hit: u64,
    /// Building ticks the quiet rule skipped (`StressStats::quiet_skipped`).
    pub quiet_skipped: u64,
}

/// Empty entities spawned and freed before the hit of a scrambled burst.
const SCRAMBLE_ENTITIES: usize = 16384;

/// The four-tower burst with `workers` Jolt workers, watched `BURST_STEPS` from the hit. With
/// `scramble`, `SCRAMBLE_ENTITIES` empty entities are spawned and freed in a stride permutation
/// before the hit: the entity free list then hands their indices out in that permuted order, so
/// the bodies made after the hit get entities whose order has nothing to do with the order they
/// were made in.
pub fn burst_run(workers: u32, scramble: bool) -> BurstRun {
    let mut setup = d_setup();
    setup.physics.jobs = game::physics::Jobs::JoltPool { workers };
    let sites = [(60.0, 60.0), (110.0, 60.0), (60.0, 110.0), (110.0, 110.0)];
    let mut app = open_d(crate::common::clone_setup(&setup), 1);
    let towers: Vec<_> = (0u32..)
        .zip(sites)
        .map(|(n, (x, z))| {
            let s = crate::common::model_c::tower(&setup, 30, (2, 2), Vec2::new(x, z));
            (
                crate::common::model_c::spawn_tower(&mut app, s.clone(), n),
                s,
            )
        })
        .collect();
    for (root, _) in &towers {
        wait_precompute(&mut app, *root);
    }
    if scramble {
        let world = app.world_mut();
        let spare: Vec<Entity> = (0..SCRAMBLE_ENTITIES)
            .map(|_| world.spawn_empty().id())
            .collect();
        // 4097 is odd, so the stride visits every index of the power-of-two count once.
        for i in 0..SCRAMBLE_ENTITIES {
            world.despawn(spare[i * 4097 % SCRAMBLE_ENTITIES]);
        }
    }
    let hit = crate::common::steps(&app);
    for (_, s) in &towers {
        let rad = footprint_radius(s) + 0.5;
        demolish(
            &mut app,
            level_point(s, 10),
            s.frame().rotation * Vec3::X,
            rad,
        );
    }
    let mut seen: BTreeMap<u64, BTreeMap<Entity, u32>> = BTreeMap::new();
    while crate::common::steps(&app) < hit + BURST_STEPS {
        app.update();
        for (root, _) in &towers {
            let by_entity = seen.entry(stable_id(&app, *root)).or_default();
            for (e, blocks) in super::islands::islands_of(&app, *root) {
                by_entity.entry(e).or_insert(blocks[0]);
            }
        }
    }
    BurstRun {
        cues: cues(&app)
            .into_iter()
            .map(|mut c| {
                c.step -= hit;
                c
            })
            .collect(),
        island_order: seen
            .into_iter()
            .map(|(id, by_entity)| (id, by_entity.into_values().collect()))
            .collect(),
        log: entries(&app),
        hit,
        quiet_skipped: stats(&app).quiet_skipped,
    }
}

/// The counters of `kind` at the end of `step` minus those at the end of `step - 1` (zero before
/// the first recorded step: nothing happened before the demolition).
fn delta(stats: &BTreeMap<u64, CueStats>, step: u64, kind: CueKind) -> (f64, u64) {
    let at = |s: u64| stats.get(&s).map(|x| *x.kind(kind)).unwrap_or_default();
    let (now, before) = (at(step), at(step - 1));
    (
        (now.below_min - before.below_min) + (now.capped - before.capped),
        now.skipped - before.skipped,
    )
}

fn frame_at(run: &DropRun, step: u64, home: HomeKey) -> Option<Frame> {
    match home {
        HomeKey::Static => Some(*run.structure.frame()),
        HomeKey::Island(first) => run.poses.get(&(step, first)).map(|b| {
            let f = b.map(f32::from_bits);
            Frame {
                translation: Vec3::new(f[0], f[1], f[2]),
                rotation: Quat::from_xyzw(f[3], f[4], f[5], f[6]),
            }
        }),
        HomeKey::Rubble | HomeKey::Gone | HomeKey::Zone => None,
    }
}

fn home_at(run: &DropRun, step: u64, block: u32) -> HomeKey {
    run.homes
        .get(&step)
        .map_or(HomeKey::Static, |h| h[block as usize])
}

/// `cue_breaks`: per step the Break magnitudes plus the dropped and skipped facts equal the bonds
/// broken; every Break cue lies within its extent (+1 mm) of its key bond's anchor.
pub fn break_laws(run: &DropRun) -> (Vec<String>, usize, usize) {
    let mut laws = Vec::new();
    let mut broken: BTreeMap<u64, u64> = BTreeMap::new();
    for e in &run.record.0 {
        if let LogEntry::BondBroken { step, building, .. } = e
            && *building == run.id
        {
            *broken.entry(*step).or_default() += 1;
        }
    }
    let mut cued: BTreeMap<u64, f64> = BTreeMap::new();
    for c in run.cues.iter().filter(|c| c.kind == CueKind::Break) {
        *cued.entry(c.step).or_default() += f64::from(c.magnitude);
    }
    let steps: BTreeSet<u64> = broken.keys().chain(cued.keys()).copied().collect();
    for step in steps {
        let (dropped, skipped) = delta(&run.stats, step, CueKind::Break);
        let sum = cued.get(&step).copied().unwrap_or(0.0) + dropped + skipped as f64;
        let n = broken.get(&step).copied().unwrap_or(0) as f64;
        if sum != n {
            laws.push(format!(
                "{BREAK_COUNT_LAW}: step {step}: cues {:?} + dropped {dropped} + skipped {skipped} != {n} bonds broken",
                cued.get(&step)
            ));
        }
    }
    let s = &run.structure;
    let (mut checked, mut island_checked) = (0, 0);
    for c in run.cues.iter().filter(|c| c.kind == CueKind::Break) {
        let bond = &s.bonds()[c.key as usize];
        let home = home_at(run, c.step, bond.a);
        let Some(frame) = frame_at(run, c.step, home) else {
            continue;
        };
        checked += 1;
        island_checked += usize::from(matches!(home, HomeKey::Island(_)));
        let at = frame.to_world(bond.contact.anchor);
        let d = at.distance(c.position);
        if d > c.extent + 1e-3 {
            laws.push(format!(
                "{BREAK_POS_LAW}: step {} bond {} ({home:?}): cue {:?} is {d:.4} m from the anchor {at:?}, extent {}",
                c.step, c.key, c.position, c.extent
            ));
        }
    }
    // The caller asserts the laws first, then the precondition (`island_checked > 0`).
    (laws, checked, island_checked)
}

/// `cue_parts`: every island part of every `Separated` has exactly one Separation (from the
/// compound) or Split (from an island) cue at its step, unless that step dropped one; its magnitude
/// is the part's mass; it lies in the box of the part's cut anchors (computed here from the
/// structure, the previous step's homes and leaving blocks and the entry's parts) and within 1 mm
/// of their mean, and every cut anchor lies within its extent.
pub fn part_laws(run: &DropRun) -> (Vec<String>, usize, usize) {
    let mut laws = Vec::new();
    let s = &run.structure;
    let (mut checked, mut splits) = (0, 0);
    let empty = BTreeSet::new();
    for e in &run.record.0 {
        let LogEntry::Separated {
            step,
            building,
            island,
            islands,
            fragments,
        } = e
        else {
            continue;
        };
        if *building != run.id {
            continue;
        }
        let step = *step;
        let kind = if island.is_some() {
            CueKind::Split
        } else {
            CueKind::Separation
        };
        let entry: BTreeSet<u32> = islands.iter().flatten().chain(fragments).copied().collect();
        let prev = step - 1;
        let prev_leaving = run.leaving.get(&prev).unwrap_or(&empty);
        for part in islands {
            let found: Vec<&CollapseCue> = run
                .cues
                .iter()
                .filter(|c| c.step == step && c.kind == kind && c.building == run.id)
                .filter(|c| c.key == part[0])
                .collect();
            let (dropped, skipped) = delta(&run.stats, step, kind);
            let excused = dropped > 0.0 || skipped > 0;
            if found.len() != 1 {
                if !(found.is_empty() && excused) {
                    laws.push(format!(
                        "{PART_LAW}: step {step} {kind:?} part {:?}: {} cues",
                        &part[..part.len().min(6)],
                        found.len()
                    ));
                }
                continue;
            }
            let cue = found[0];
            let mass: f64 = part
                .iter()
                .map(|&b| f64::from(s.blocks()[b as usize].mass))
                .sum();
            if (f64::from(cue.magnitude) - mass).abs() > 1e-6 * mass {
                laws.push(format!(
                    "{PART_LAW}: step {step} part {}: magnitude {} kg, the blocks weigh {mass} kg",
                    part[0], cue.magnitude
                ));
            }
            let h = home_at(run, prev, part[0]);
            let set: BTreeSet<u32> = part.iter().copied().collect();
            let mut anchors = Vec::new();
            for &p in part {
                for &(end, bond) in s.neighbours(p) {
                    let cut = match end {
                        BondEnd::Ground => h == HomeKey::Static,
                        BondEnd::Block(c) => {
                            !set.contains(&c)
                                && (entry.contains(&c)
                                    || (home_at(run, prev, c) == h && !prev_leaving.contains(&c)))
                        }
                    };
                    if cut {
                        anchors.push(s.bonds()[bond as usize].contact.anchor);
                    }
                }
            }
            let Some(frame) = frame_at(run, step, home_at(run, step, part[0])) else {
                continue;
            };
            if anchors.is_empty() {
                continue;
            }
            checked += 1;
            splits += usize::from(kind == CueKind::Split);
            let world: Vec<Vec3> = anchors.iter().map(|&a| frame.to_world(a)).collect();
            let lo = world.iter().fold(Vec3::INFINITY, |m, &p| m.min(p)) - 1e-3;
            let hi = world.iter().fold(Vec3::NEG_INFINITY, |m, &p| m.max(p)) + 1e-3;
            let p = cue.position;
            if p.cmplt(lo).any() || p.cmpgt(hi).any() {
                laws.push(format!(
                    "{PART_POS_LAW}: step {step} {kind:?} part {}: cue {p:?} outside the cut anchors' box {lo:?}..{hi:?}",
                    part[0]
                ));
            }
            let mean = world.iter().sum::<Vec3>() / world.len() as f32;
            if mean.distance(p) > 1e-3 {
                laws.push(format!(
                    "{PART_POS_LAW}: step {step} {kind:?} part {}: cue {p:?} is {:.4} m from the mean {mean:?} of its {} cut anchors",
                    part[0],
                    mean.distance(p),
                    world.len()
                ));
            }
            let far = world.iter().map(|a| a.distance(p)).fold(0.0, f32::max);
            if far > cue.extent + 1e-3 {
                laws.push(format!(
                    "{PART_POS_LAW}: step {step} {kind:?} part {}: a cut anchor {far:.4} m from the cue, extent {}",
                    part[0], cue.extent
                ));
            }
        }
    }
    // The caller asserts the laws first, then the precondition (`splits > 0`).
    (laws, checked, splits)
}

/// `cue_fragments` (drop scene): per step the Fragment magnitudes plus the dropped mass equal the
/// structure mass of the step's fragment blocks (rel 1e-5), and no fragment fact is skipped.
pub fn fragment_laws(run: &DropRun) -> (Vec<String>, usize) {
    let mut laws = Vec::new();
    let s = &run.structure;
    let mut mass: BTreeMap<u64, f64> = BTreeMap::new();
    for e in &run.record.0 {
        if let LogEntry::Separated {
            step,
            building,
            fragments,
            ..
        } = e
            && *building == run.id
        {
            *mass.entry(*step).or_default() += fragments
                .iter()
                .map(|&b| f64::from(s.blocks()[b as usize].mass))
                .sum::<f64>();
        }
    }
    let mut cued: BTreeMap<u64, f64> = BTreeMap::new();
    for c in run.cues.iter().filter(|c| c.kind == CueKind::Fragment) {
        *cued.entry(c.step).or_default() += f64::from(c.magnitude);
    }
    let steps: BTreeSet<u64> = mass.keys().chain(cued.keys()).copied().collect();
    let n = steps.len();
    for step in steps {
        let (dropped, skipped) = delta(&run.stats, step, CueKind::Fragment);
        let sum = cued.get(&step).copied().unwrap_or(0.0) + dropped;
        let want = mass.get(&step).copied().unwrap_or(0.0);
        if skipped > 0 || (sum - want).abs() > 1e-5 * want.max(1.0) {
            laws.push(format!(
                "{FRAG_LAW}: step {step}: cues {:?} kg + dropped {dropped} kg (skipped {skipped}) vs {want} kg",
                cued.get(&step)
            ));
        }
    }
    (laws, n)
}

/// `cue_fragments` (drop scene): every Fragment cue's key block is a fragment block of its step,
/// and the cue lies, in its holder's frame, in the box of its key block's merge cell (edge
/// `cell_m`) grown by the largest half extents of the blocks centred in that cell (+1 mm): the
/// cue merges blocks of that cell only and each piece lies inside its block. Returns the laws and
/// the cues checked on the compound and on islands.
pub fn fragment_position_laws(run: &DropRun, cell_m: f32) -> (Vec<String>, usize, usize) {
    let mut laws = Vec::new();
    let s = &run.structure;
    let mut fragments: BTreeSet<(u64, u32)> = BTreeSet::new();
    for e in &run.record.0 {
        if let LogEntry::Separated {
            step,
            building,
            fragments: f,
            ..
        } = e
            && *building == run.id
        {
            fragments.extend(f.iter().map(|&b| (*step, b)));
        }
    }
    let cell = |p: Vec3| (p / cell_m).floor();
    let (mut on_static, mut on_island) = (0, 0);
    for c in run
        .cues
        .iter()
        .filter(|c| c.kind == CueKind::Fragment && c.building == run.id)
    {
        if !fragments.contains(&(c.step, c.key)) {
            laws.push(format!(
                "{FRAG_POS_LAW}: step {} block {} is no fragment block of its step",
                c.step, c.key
            ));
            continue;
        }
        let home = home_at(run, c.step, c.key);
        let Some(frame) = frame_at(run, c.step, home) else {
            continue;
        };
        let key_cell = cell(s.blocks()[c.key as usize].center);
        let half = s
            .blocks()
            .iter()
            .filter(|b| cell(b.center) == key_cell)
            .fold(Vec3::ZERO, |m, b| m.max(b.half_extents));
        let lo = key_cell * cell_m - half - 1e-3;
        let hi = (key_cell + 1.0) * cell_m + half + 1e-3;
        let p = frame.to_local(c.position);
        if p.cmplt(lo).any() || p.cmpgt(hi).any() {
            laws.push(format!(
                "{FRAG_POS_LAW}: step {} block {} ({home:?}): cue at {p:?} in its holder's frame, outside {lo:?}..{hi:?}",
                c.step, c.key
            ));
        }
        on_static += usize::from(home == HomeKey::Static);
        on_island += usize::from(matches!(home, HomeKey::Island(_)));
    }
    (laws, on_static, on_island)
}

/// `cue_fragments` (punch scene): every Fragment cue of the building faster than `min_speed`
/// points along the throw (`direction · throw >= min_dot`). Returns the laws, the cues checked and
/// the smallest dot seen.
pub fn fragment_direction_laws(
    r: &PunchReport,
    min_speed: f32,
    min_dot: f32,
) -> (Vec<String>, usize, f32) {
    let mut laws = Vec::new();
    let mut lowest = f32::INFINITY;
    let mut checked = 0;
    for c in r
        .cues
        .iter()
        .filter(|c| c.kind == CueKind::Fragment && c.building == r.id && c.speed > min_speed)
    {
        checked += 1;
        let dot = c.direction.dot(r.throw);
        lowest = lowest.min(dot);
        if dot < min_dot {
            laws.push(format!(
                "{FRAG_DIR_LAW}: step {} block {}: direction {:?} · throw {:?} = {dot:.3} < {min_dot} (speed {:.2} m/s)",
                c.step, c.key, c.direction, r.throw, c.speed
            ));
        }
    }
    assert!(
        checked > 0,
        "GATE BROKEN: no Fragment cue faster than {min_speed} m/s in the punch scene"
    );
    (laws, checked, lowest)
}

/// `cue_landing`: every Landing cue direction in `directions` has `y >= min_up`. Returns the laws
/// and the lowest `y` seen; no direction is a loud `GATE BROKEN`.
pub fn landing_direction_laws(what: &str, directions: &[Vec3], min_up: f32) -> (Vec<String>, f32) {
    assert!(
        !directions.is_empty(),
        "GATE BROKEN: no Landing cue in {what}"
    );
    let mut laws = Vec::new();
    let mut lowest = f32::INFINITY;
    for d in directions {
        lowest = lowest.min(d.y);
        if d.y < min_up {
            laws.push(format!(
                "{LANDING_DIR_LAW}: {what}: direction {d:?}, y below {min_up}"
            ));
        }
    }
    (laws, lowest)
}

/// The direction a cue at `position` (world) takes in a body of `frame`: the horizontal direction
/// from the body's y axis through it, in world, and up on the axis (`OUTWARD_UP_M`). `None` in
/// between, where float round trips can tip the code's 1 mm switch either way.
fn outward_at(frame: &Frame, position: Vec3) -> Option<Vec3> {
    let local = frame.to_local(position);
    let h = Vec3::new(local.x, 0.0, local.z);
    if h.length() < OUTWARD_UP_M {
        Some(Vec3::Y)
    } else if h.length() >= OUTWARD_AXIS_M {
        Some(frame.rotation * h.normalize())
    } else {
        None
    }
}

/// A cue nearer than this to its body's y axis (m) must point up; one between this and
/// `OUTWARD_AXIS_M` is not checked; farther, it must point away from the axis.
const OUTWARD_UP_M: f32 = 5e-4;
const OUTWARD_AXIS_M: f32 = 0.05;
/// Least `direction · outward`: the two are the same vector up to the cue position's round trip.
const OUTWARD_MIN_DOT: f32 = 0.99;

/// Per kind, the cues `outward_laws` checked away from their body's axis and on it (up).
pub type OutwardCounts = (BTreeMap<CueKind, usize>, BTreeMap<CueKind, usize>);

/// `cue_outward`: every Break, Separation and Split cue of building `id` whose body frame (at the
/// cue's step) `frame_of` gives takes the direction `outward_at` gives (module docs of
/// `destruction::cues`: `outward`).
pub fn outward_laws(
    cues: &[CollapseCue],
    id: u64,
    frame_of: impl Fn(&CollapseCue) -> Option<Frame>,
) -> (Vec<String>, OutwardCounts) {
    let mut laws = Vec::new();
    let (mut away, mut up): OutwardCounts = Default::default();
    let kinds = [CueKind::Break, CueKind::Separation, CueKind::Split];
    for c in cues
        .iter()
        .filter(|c| c.building == id && kinds.contains(&c.kind))
    {
        let Some(out) = frame_of(c).and_then(|f| outward_at(&f, c.position)) else {
            continue;
        };
        let count = if out == Vec3::Y { &mut up } else { &mut away };
        *count.entry(c.kind).or_default() += 1;
        let dot = c.direction.dot(out);
        if dot < OUTWARD_MIN_DOT {
            laws.push(format!(
                "{OUTWARD_LAW}: step {} {:?} key {}: direction {:?} · outward {out:?} = {dot:.3}",
                c.step, c.kind, c.key, c.direction
            ));
        }
    }
    (laws, (away, up))
}

/// The frame of a drop-scene cue's body at its step: the home of the key bond's block `a` at the
/// step (Break, as `break_laws`), the compound (Separation), the key block's island before the step
/// (Split).
pub fn drop_cue_frame(run: &DropRun, c: &CollapseCue) -> Option<Frame> {
    let home = match c.kind {
        CueKind::Break => home_at(run, c.step, run.structure.bonds()[c.key as usize].a),
        CueKind::Separation => HomeKey::Static,
        CueKind::Split => home_at(run, c.step - 1, c.key),
        _ => return None,
    };
    frame_at(run, c.step, home)
}

/// `cue_landing`: over G-NORM's window the Landing magnitudes plus what the rules dropped equal the
/// island's normalised `ImpactScaled` sum (rel 1e-3) and lie within 25% of the measured momentum;
/// every Landing cue lies within 1 m of the stump's top face.
pub fn landing_laws(l: &Landing) -> Vec<String> {
    let mut laws = Vec::new();
    assert!(l.first.is_some(), "GATE BROKEN: no landing: {l:?}");
    assert!(
        l.mirrored >= 1,
        "GATE BROKEN: no mirror side in the landing window (mirrored {})",
        l.mirrored
    );
    let total = l.cue_landing + l.cue_dropped;
    if (total - l.normalised).abs() > 1e-3 * l.normalised {
        laws.push(format!(
            "{LANDING_LAW}: cues {:.0} + dropped {:.0} N s vs the island's normalised {:.0} N s",
            l.cue_landing, l.cue_dropped, l.normalised
        ));
    }
    if (l.cue_landing - l.measured).abs() > 0.25 * l.measured {
        laws.push(format!(
            "{LANDING_LAW}: cues {:.0} N s vs measured {:.0} N s (over 25%)",
            l.cue_landing, l.measured
        ));
    }
    for &y in &l.cue_heights {
        if (y - l.stump_top).abs() > 1.0 {
            laws.push(format!(
                "{LANDING_POS_LAW}: a Landing cue at y {y:.3}, the stump's top at {:.3}",
                l.stump_top
            ));
        }
    }
    laws
}

/// `cue_impact`: an Impact cue of the building at the ball's contact step within the ball's radius
/// + 0.25 m of its centre, pointing back against the throw (`direction · throw <= -0.5`).
pub fn impact_laws(r: &PunchReport) -> Vec<String> {
    let step = r
        .contact_step
        .expect("GATE BROKEN: the ball has no ImpactScaled");
    let ball = *r
        .path_by_step
        .get(&step)
        .expect("GATE BROKEN: no ball position at the contact step");
    let at: Vec<&CollapseCue> = r
        .cues
        .iter()
        .filter(|c| c.kind == CueKind::Impact && c.building == r.id && c.step == step)
        .collect();
    let ok = at
        .iter()
        .any(|c| c.position.distance(ball) <= r.radius + 0.25 && c.direction.dot(r.throw) <= -0.5);
    if ok {
        Vec::new()
    } else {
        vec![format!(
            "{IMPACT_LAW}: step {step}, ball at {ball:?} (radius {}), throw {:?}: impact cues {:?}",
            r.radius,
            r.throw,
            at.iter()
                .map(|c| (c.position, c.direction, c.magnitude))
                .collect::<Vec<_>>()
        )]
    }
}

/// The level-10 demolition of t30x2x2 (facade on), watched `SCENE_STEPS`.
pub struct MaterialRun {
    pub cues: Vec<CollapseCue>,
    pub log: Vec<LogEntry>,
    pub stats: BTreeMap<u64, CueStats>,
    pub structure: std::sync::Arc<structure::Structure>,
    pub id: u64,
}

pub fn material_scene() -> MaterialRun {
    let mut scene = tower_scene(d_setup(), 30, (2, 2));
    demolish_level(&mut scene, 10);
    let mut stats = BTreeMap::new();
    let w = watch(&mut scene, SCENE_STEPS, |app| {
        stats.insert(crate::common::steps(app), cue_stats(app));
    });
    assert!(w.laws.is_empty(), "GATE BROKEN: {}", w.laws.join("\n"));
    MaterialRun {
        cues: cues(&scene.app),
        log: entries(&scene.app),
        stats,
        id: stable_id(&scene.app, scene.root),
        structure: scene.structure,
    }
}

/// `cue_materials`: each Fragment and Break cue's material is its key block's (Break: block `a` of
/// its key bond), and per step and material the Fragment magnitudes equal the mass of the step's
/// fragment blocks of that material (rel 1e-5; steps whose fragment facts were dropped or skipped
/// are not checked). Returns the laws, the Glass Fragment cues and the steps with glass checked.
pub fn material_laws(r: &MaterialRun) -> (Vec<String>, usize, usize) {
    let (cues, s, id) = (&r.cues, &*r.structure, r.id);
    let mut laws = Vec::new();
    let mut glass = 0;
    let mut want: BTreeMap<(u64, u8), f64> = BTreeMap::new();
    for e in &r.log {
        if let LogEntry::Separated {
            step,
            building,
            fragments,
            ..
        } = e
            && *building == id
        {
            for &b in fragments {
                let blk = &s.blocks()[b as usize];
                *want.entry((*step, blk.material as u8)).or_default() += f64::from(blk.mass);
            }
        }
    }
    let mut got: BTreeMap<(u64, u8), f64> = BTreeMap::new();
    for c in cues
        .iter()
        .filter(|c| c.building == id && c.kind == CueKind::Fragment)
    {
        *got.entry((c.step, c.material as u8)).or_default() += f64::from(c.magnitude);
    }
    let mut glass_steps = 0;
    let keys: BTreeSet<(u64, u8)> = want.keys().chain(got.keys()).copied().collect();
    for (step, m) in keys {
        let (dropped, skipped) = delta(&r.stats, step, CueKind::Fragment);
        if dropped > 0.0 || skipped > 0 {
            continue;
        }
        let (w, g) = (
            want.get(&(step, m)).copied().unwrap_or(0.0),
            got.get(&(step, m)).copied().unwrap_or(0.0),
        );
        glass_steps += usize::from(m == Material::Glass as u8);
        if (w - g).abs() > 1e-5 * w.max(1.0) {
            laws.push(format!(
                "{MATERIAL_LAW}: step {step} material {m}: Fragment cues {g} kg, the step's fragment blocks {w} kg"
            ));
        }
    }
    assert!(
        glass_steps > 0,
        "GATE BROKEN: no step with glass fragments checked"
    );
    for c in cues.iter().filter(|c| c.building == id) {
        let block = match c.kind {
            CueKind::Fragment => c.key,
            CueKind::Break => s.bonds()[c.key as usize].a,
            _ => continue,
        };
        let want = s.blocks()[block as usize].material;
        glass += usize::from(c.kind == CueKind::Fragment && c.material == Material::Glass);
        if c.material != want {
            laws.push(format!(
                "{MATERIAL_LAW}: step {} {:?} key {}: {:?}, the block is {want:?}",
                c.step, c.kind, c.key, c.material
            ));
        }
    }
    assert!(glass > 0, "GATE BROKEN: no Glass Fragment cue");
    (laws, glass, glass_steps)
}
