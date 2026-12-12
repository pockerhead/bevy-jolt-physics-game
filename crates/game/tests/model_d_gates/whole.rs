//! Whole-body island scenes of model D (S5a): a moving island is loaded by its own inertia and all
//! its contacts, not only near a contact. Each scene severs a tower at its ground floor (every
//! level-0 column demolished, rest merge off), and at the island's commit places the island:
//! - **Chimney** (`chimney_scene`): the slender upper part stands on the ground clear of its stump,
//!   tilted `tilt` degrees towards its local +x about its bottom +x edge, at rest, its edge
//!   `CLEARANCE` above the ground. It topples about that edge.
//!   `CHIMNEY_LAW`: the first whole-body break comes while the part still rotates on its base
//!   (before its top lands) and cuts it at a fraction of its height in [0.25, 0.6] (the falling
//!   chimney bends most at a third of its height: Varieschi & Kamiya, physics/0210033).
//! - **High drop** (`high_drop_scene`): the part is lifted so its lowest block is `height` above
//!   the ground, at rest, and falls flat. `DROP_LAW`: it ends as at least `DROP_BODIES` bodies.
//! - `DUE_LAW` (S5d, high drop): every whole-body solve started on the task pool lands at its
//!   fixed due step (`whole_solve`).
//! - The watch laws (visual conservation, mass, latency, detach outcomes) hold over every update.

use crate::common::model_c::{rest_off, spawn_tower, tower};
use crate::common::model_d::*;
use crate::model_d_gates::islands::{Record, bodies_holding, islands_of, record_of};
use crate::model_d_gates::{Laws, SITE, Scene, check_end, watch_until};
use bevy::prelude::*;
use game::config::GameSetup;
use game::destruction::stress::{StressWhole, WholeSolve};
use game::destruction::{BlockHome, BreakCause, BuildingDamage, LogEntry};
use oxijolt_bevy::{AngularVelocity, LinearVelocity};
use std::sync::Arc;
use structure::{BlockKind, Structure};

pub const CHIMNEY_LAW: &str =
    "a toppling slender part breaks first at a fraction of its height in [0.25, 0.6]";
pub const DROP_LAW: &str = "a part dropped from height lands as several bodies";

/// Height range of the chimney law, fractions of the part's height above its base.
pub const CHIMNEY_RANGE: (f32, f32) = (0.25, 0.6);

/// Bodies a high drop must end as (the island and what split off it).
pub const DROP_BODIES: usize = 3;

/// Gap between the placed part's lowest point and the ground, m (it falls onto it).
pub const CLEARANCE: f32 = 0.02;

/// A severed part at its commit: the scene, the island body and its blocks, and the part's
/// extent in its own frame (structure frame) along x and y.
pub struct Severed {
    pub scene: Scene,
    pub island: Entity,
    pub blocks: Vec<u32>,
    pub x: (f32, f32),
    pub y: (f32, f32),
    pub laws: Laws,
}

/// The tower `floors` x `bays` in a D App with `setup` (rest merge off, whole-body solves
/// recorded), every column of `level` demolished at step `start` (else once its precompute
/// landed); runs until the first island committed. The severed part is the island with the most blocks.
pub fn sever(
    setup: GameSetup,
    floors: u32,
    bays: (u32, u32),
    level: u32,
    start: Option<u64>,
) -> Severed {
    let setup = rest_off(setup);
    let structure = tower(&setup, floors, bays, SITE);
    let mut app = open_d(setup, 1);
    app.init_resource::<StressWhole>();
    let root = spawn_tower(&mut app, Arc::clone(&structure), 0);
    match start {
        // The demolition takes the precompute whether it landed, is in flight or never started:
        // the same result at the same step.
        Some(start) => {
            while crate::common::steps(&app) < start {
                app.update();
            }
        }
        None => wait_precompute(&mut app, root),
    }
    let mut scene = Scene {
        app,
        root,
        structure,
    };
    let s = Arc::clone(&scene.structure);
    for b in s
        .blocks()
        .iter()
        .filter(|b| b.kind == BlockKind::Column && b.level == level)
    {
        demolish(
            &mut scene.app,
            s.frame().to_world(b.center),
            Vec3::ZERO,
            0.05,
        );
    }
    let committed = |app: &App| {
        entries(app)
            .iter()
            .any(|e| matches!(e, LogEntry::Island { .. }))
    };
    let mut laws = Laws::default();
    let w = watch_until(&mut scene, 16, |_| {}, committed);
    laws.0.extend(w.laws);
    assert!(
        committed(&scene.app),
        "GATE BROKEN: the undermined tower left no island"
    );
    let (island, blocks) = islands_of(&scene.app, root)
        .into_iter()
        .max_by(|x, y| x.1.len().cmp(&y.1.len()).then(y.1[0].cmp(&x.1[0])))
        .expect("GATE BROKEN: no island body");
    let ext = |f: &dyn Fn(&structure::Block) -> (f32, f32)| {
        blocks
            .iter()
            .map(|&b| f(&s.blocks()[b as usize]))
            .fold((f32::INFINITY, f32::NEG_INFINITY), |a, x| {
                (a.0.min(x.0), a.1.max(x.1))
            })
    };
    let x = ext(&|b| (b.center.x - b.half_extents.x, b.center.x + b.half_extents.x));
    let y = ext(&|b| (b.center.y - b.half_extents.y, b.center.y + b.half_extents.y));
    Severed {
        scene,
        island,
        blocks,
        x,
        y,
        laws,
    }
}

/// World height of the ground the tower stood on (its lowest block's bottom).
pub fn ground_y(s: &Structure) -> f32 {
    s.blocks()
        .iter()
        .map(|b| s.frame().to_world(b.center).y - b.half_extents.y)
        .fold(f32::INFINITY, f32::min)
}

/// Poses the island so that its local point `pivot` sits at world `target` after turning it by
/// `turn` (world), and stops it.
pub fn place(app: &mut App, island: Entity, turn: Quat, pivot: Vec3, target: Vec3) {
    let world = app.world_mut();
    let mut e = world.entity_mut(island);
    let mut t = e
        .get_mut::<Transform>()
        .expect("GATE BROKEN: island without Transform");
    t.rotation = turn * t.rotation;
    t.translation = target - t.rotation * pivot;
    e.insert((LinearVelocity(Vec3::ZERO), AngularVelocity(Vec3::ZERO)));
}

/// The island's whole-body breaks after `from`: (step, bond).
pub fn body_breaks(app: &App, id: u64, from: u64) -> Vec<(u64, u32)> {
    entries(app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::BondBroken {
                step,
                building,
                bond,
                cause: BreakCause::IslandBody,
                ..
            } if *building == id && *step >= from => Some((*step, *bond)),
            _ => None,
        })
        .collect()
}

pub fn solves(app: &App) -> &[WholeSolve] {
    &app.world().resource::<StressWhole>().0
}

pub const DUE_LAW: &str = "a whole-body solve lands at its fixed due step";

/// `DUE_LAW` over every recorded solve: due = start + max(solve_ticks, ceil(bonds /
/// bonds_per_tick)), and its breaks landed at due + the ticks it was held for a detach.
pub fn check_due(app: &App) -> Vec<String> {
    let cfg = &app
        .world()
        .resource::<game::destruction::stress::StressSetup>()
        .0
        .whole_body;
    let mut laws = Laws::default();
    for w in solves(app) {
        let ticks = u64::from(cfg.solve_ticks).max((w.bonds as u64).div_ceil(cfg.bonds_per_tick));
        laws.check(w.due == w.started + ticks && w.step == w.due + w.held, || {
            format!(
                "{DUE_LAW}: island solve of {} bonds started at {} due {} (want {}) landed at {} (held {})",
                w.bonds,
                w.started,
                w.due,
                w.started + ticks,
                w.step,
                w.held
            )
        });
    }
    laws.0
}

/// Prints every whole-body solve and the model D counters (probe output, `STRESS_WHOLE_DUMP`).
pub fn dump(app: &App, what: &str) {
    if std::env::var("STRESS_WHOLE_DUMP").is_err() {
        return;
    }
    for w in solves(app) {
        println!(
            "PROBE whole solve {what} step={} loads_step={} blocks={} bonds={} impact={} broken={} crushed={} passed_n={:.3e} peak={:?} max_bond_n={:.3e} contact_n={:.3e} inertial_n={:.3e} starts={} held_points={} ms={:.2}",
            w.step,
            w.loads_step,
            w.blocks,
            w.bonds,
            w.impact,
            w.broken.len(),
            w.crushed.len(),
            w.passed,
            w.peak,
            w.max_bond_force,
            w.contact_load,
            w.inertial_load,
            w.starts,
            w.held_points,
            w.ms
        );
        if let Some((bond, _)) = w.peak
            && std::env::var("STRESS_WHOLE_BONDS").is_ok()
        {
            let s = structure_of(app, s_root(app));
            let b = &s.bonds()[bond as usize];
            let kind = |i: u32| {
                let blk = &s.blocks()[i as usize];
                format!(
                    "{:?}@{} c={:?} h={:?}",
                    blk.kind, blk.level, blk.center, blk.half_extents
                )
            };
            let other = match b.b {
                structure::BondEnd::Block(o) => kind(o),
                structure::BondEnd::Ground => "ground".into(),
            };
            println!(
                "PROBE whole peak {what} step={} bond={bond} {:?} anchor={:?} size={:?} a={} b={other}",
                w.step,
                b.kind,
                b.contact.anchor,
                b.contact.size,
                kind(b.a)
            );
        }
        if std::env::var("STRESS_WHOLE_LEVELS").is_ok() {
            let l: Vec<String> = w.level_peaks.iter().map(|r| format!("{r:.2}")).collect();
            println!("PROBE whole levels {what} step={} {}", w.step, l.join(" "));
            if !w.broken.is_empty() {
                let s = structure_of(app, s_root(app));
                let mut at = vec![0usize; l.len().max(1)];
                for &bond in &w.broken {
                    let b = &s.bonds()[bond as usize];
                    let level = |i: u32| s.blocks()[i as usize].level as usize;
                    let lv = match b.b {
                        structure::BondEnd::Block(o) => level(b.a).min(level(o)),
                        structure::BondEnd::Ground => level(b.a),
                    };
                    if at.len() <= lv {
                        at.resize(lv + 1, 0);
                    }
                    at[lv] += 1;
                }
                let at: Vec<String> = at.iter().map(usize::to_string).collect();
                println!(
                    "PROBE whole broken_levels {what} step={} {}",
                    w.step,
                    at.join(" ")
                );
            }
        }
    }
    println!("PROBE whole stats {what} {:?}", stats(app));
}

/// What the chimney scene saw.
#[derive(Debug, Default)]
pub struct Chimney {
    pub height_m: f32,
    pub blocks: usize,
    /// Fractions of the height of the bonds of the first whole-body break step.
    pub first_fractions: Vec<f32>,
    /// The part's tilt from vertical at that step, degrees, and the step.
    pub first_tilt: Option<f32>,
    pub first_step: Option<u64>,
    /// The step the part's top first touched the ground (its highest block within 1 m of it).
    pub top_landed: Option<u64>,
    /// Fraction of the height of the first-round peak bond of each solve before the first break,
    /// the last one, and that solve's peak ratio.
    pub peak_fraction: Option<(f32, f64)>,
    pub solves: usize,
    pub bodies: usize,
    pub laws: Vec<String>,
}

/// The chimney scene: `floors`x1x1 severed at its ground floor, the part placed tilted by `tilt`
/// degrees about its bottom +x edge on clear ground, then `steps` updates.
pub fn chimney_scene(setup: GameSetup, floors: u32, level: u32, tilt: f32, steps: u64) -> Chimney {
    let mut sv = sever(setup, floors, (1, 1), level, None);
    let s = Arc::clone(&sv.scene.structure);
    let id = stable_id(&sv.scene.app, sv.scene.root);
    let from = crate::common::steps(&sv.scene.app);
    let pivot = Vec3::new(sv.x.1, sv.y.0, 0.0);
    let frame = super::islands::frame_of(&sv.scene.app, sv.island);
    let axis = s.frame().rotation * Vec3::Z;
    let along = s.frame().rotation * Vec3::X;
    let shift = (sv.x.1 - sv.x.0) + 3.0;
    let base = frame.to_world(pivot);
    let target = Vec3::new(base.x, ground_y(&s) + CLEARANCE, base.z) + along * shift;
    place(
        &mut sv.scene.app,
        sv.island,
        Quat::from_axis_angle(axis, -tilt.to_radians()),
        pivot,
        target,
    );
    let height = sv.y.1 - sv.y.0;
    let fraction = |bond: u32| (s.bonds()[bond as usize].contact.anchor.y - sv.y.0) / height;
    let island = sv.island;
    let ground = ground_y(&s);
    let top: Vec<u32> = sv
        .blocks
        .iter()
        .copied()
        .filter(|&b| {
            s.blocks()[b as usize].center.y + s.blocks()[b as usize].half_extents.y >= sv.y.1 - 0.5
        })
        .collect();
    let mut tilts: Vec<(u64, f32)> = Vec::new();
    let mut top_landed = None;
    let w = watch_until(
        &mut sv.scene,
        steps,
        |app| {
            let step = crate::common::steps(app);
            if let Some(t) = app.world().get::<Transform>(island) {
                let up = t.rotation * Vec3::Y;
                tilts.push((step, up.dot(Vec3::Y).clamp(-1.0, 1.0).acos().to_degrees()));
                if std::env::var("STRESS_WHOLE_TRACE").is_ok()
                    && (step.is_multiple_of(8) || step < 220)
                {
                    let held = app
                        .world()
                        .resource::<game::destruction::stress::WholeBodyState>()
                        .held_of(island)
                        .count();
                    let v = app.world().get::<LinearVelocity>(island).map(|v| v.0);
                    let w = app.world().get::<AngularVelocity>(island).map(|w| w.0);
                    println!(
                        "PROBE whole trace step={step} tilt={:.2} held={held} v={v:?} w={w:?}",
                        tilts.last().map_or(0.0, |t| t.1)
                    );
                }
            }
            if top_landed.is_none() {
                let low = top_height(app, &s, &top) - ground;
                if low < 1.0 {
                    top_landed = Some(step);
                }
            }
        },
        |_| false,
    );
    sv.laws.0.extend(w.laws);
    let breaks = body_breaks(&sv.scene.app, id, from);
    let first_step = breaks.first().map(|b| b.0);
    let first_fractions: Vec<f32> = breaks
        .iter()
        .filter(|b| Some(b.0) == first_step)
        .map(|b| fraction(b.1))
        .collect();
    let first_tilt = first_step.and_then(|f| tilts.iter().find(|t| t.0 == f).map(|t| t.1));
    let peak_fraction = solves(&sv.scene.app)
        .iter()
        .filter(|w| w.island == island && first_step.is_none_or(|f| w.step <= f))
        .filter_map(|w| w.peak)
        .next_back()
        .map(|(bond, ratio)| (fraction(bond), ratio));
    let n_solves = solves(&sv.scene.app).len();
    dump(&sv.scene.app, "chimney");
    if std::env::var("STRESS_WHOLE_SERIES").is_ok() {
        let base_level = s.blocks()[sv.blocks[0] as usize].level as usize;
        for w in solves(&sv.scene.app).iter().filter(|w| w.island == island) {
            let tilt = tilts
                .iter()
                .find(|t| t.0 == w.step)
                .map_or(f32::NAN, |t| t.1);
            let at = |range: std::ops::Range<usize>| {
                range
                    .filter_map(|l| w.level_peaks.get(l).map(|r| (l, *r)))
                    .fold((0, 0.0f64), |a, x| if x.1 > a.1 { x } else { a })
            };
            let base = at(base_level..base_level + 2);
            let body = at(base_level + 2..w.level_peaks.len());
            let levels = (floors as usize - base_level) as f32;
            println!(
                "PROBE whole series step={} tilt={tilt:.1} impact={} base={:.3} body={:.3} body_fraction={:.2} broken={}",
                w.step,
                w.impact,
                base.1,
                body.1,
                (body.0 - base_level) as f32 / levels,
                w.broken.len()
            );
        }
    }
    let root = sv.scene.root;
    let bodies = bodies_holding(&mut sv.scene.app, root, &sv.blocks);
    let mut laws = sv.laws;
    let rotating = first_step.is_some_and(|f| top_landed.is_none_or(|t| f < t));
    let within = !first_fractions.is_empty()
        && first_fractions
            .iter()
            .all(|f| (CHIMNEY_RANGE.0..=CHIMNEY_RANGE.1).contains(f));
    laws.check(rotating && within, || {
        format!(
            "{CHIMNEY_LAW}: first whole-body break at step {first_step:?} (top landed at {top_landed:?}), tilt {first_tilt:?} deg, fractions {first_fractions:?}"
        )
    });
    laws.0.extend(check_end(&mut sv.scene.app, 0));
    Chimney {
        height_m: height,
        blocks: sv.blocks.len(),
        first_fractions,
        first_tilt,
        first_step,
        top_landed,
        peak_fraction,
        solves: n_solves,
        bodies,
        laws: laws.0,
    }
}

/// World height of the lowest point of `blocks` still in an island body (the part's top while it
/// is one body).
fn top_height(app: &App, s: &Structure, blocks: &[u32]) -> f32 {
    let Some(d) = app.world().get::<BuildingDamage>(s_root(app)) else {
        return f32::INFINITY;
    };
    blocks
        .iter()
        .filter_map(|&b| match d.home[b as usize] {
            BlockHome::Island(e) => {
                let t = app.world().get::<Transform>(e)?;
                let blk = &s.blocks()[b as usize];
                Some(
                    (t.rotation * blk.center + t.translation).y
                        - blk.half_extents.y.max(blk.half_extents.x),
                )
            }
            _ => None,
        })
        .fold(f32::INFINITY, f32::min)
}

/// The only building root of a standalone scene.
fn s_root(app: &App) -> Entity {
    let world = app.world();
    world
        .iter_entities()
        .find(|e| e.contains::<BuildingDamage>())
        .map(|e| e.id())
        .expect("GATE BROKEN: no damaged root")
}

/// What the high drop saw.
#[derive(Debug, Default)]
pub struct HighDrop {
    pub blocks: usize,
    pub height_m: f32,
    pub body_breaks: usize,
    pub impact_breaks: usize,
    pub bodies: usize,
    pub islands: usize,
    pub solves: usize,
    pub max_solve_ms: f64,
    pub laws: Vec<String>,
}

/// The high drop: `floors`x`bays` severed at its ground floor, the part lifted so its lowest block
/// is `height` m above the ground, at rest, then `steps` updates.
pub fn high_drop_scene(
    setup: GameSetup,
    floors: u32,
    bays: (u32, u32),
    height: f32,
    steps: u64,
) -> HighDrop {
    high_drop(setup, floors, bays, height, steps, None).0
}

/// The step the determinism record severs its tower at.
pub const RECORD_START: u64 = 64;

/// Steps of the determinism record after the lift.
pub const RECORD_STEPS: u64 = 400;

/// The high drop's record (log without entity ids, island and piece poses) with `workers` Jolt
/// workers, t10x2x2 lifted `height` m, and its whole-body breaks.
pub fn high_drop_record(workers: u32, height: f32) -> (Record, usize) {
    let mut setup = d_setup();
    setup.physics.jobs = game::physics::Jobs::JoltPool { workers };
    let (d, mut scene) = high_drop(setup, 10, (2, 2), height, RECORD_STEPS, Some(RECORD_START));
    let root = scene.root;
    (record_of(&mut scene.app, root), d.body_breaks)
}

fn high_drop(
    setup: GameSetup,
    floors: u32,
    bays: (u32, u32),
    height: f32,
    steps: u64,
    start: Option<u64>,
) -> (HighDrop, Scene) {
    let mut sv = sever(setup, floors, bays, 0, start);
    let s = Arc::clone(&sv.scene.structure);
    let id = stable_id(&sv.scene.app, sv.scene.root);
    let from = crate::common::steps(&sv.scene.app);
    let frame = super::islands::frame_of(&sv.scene.app, sv.island);
    let pivot = Vec3::new(0.0, sv.y.0, 0.0);
    let base = frame.to_world(pivot);
    let target = Vec3::new(base.x, ground_y(&s) + height, base.z);
    place(&mut sv.scene.app, sv.island, Quat::IDENTITY, pivot, target);
    let w = watch_until(&mut sv.scene, steps, |_| {}, |_| false);
    sv.laws.0.extend(w.laws);
    let body_breaks = body_breaks(&sv.scene.app, id, from).len();
    let impact_breaks = entries(&sv.scene.app)
        .iter()
        .filter(|e| {
            matches!(e, LogEntry::BondBroken { building, cause: BreakCause::IslandImpact, step, .. }
                if *building == id && *step >= from)
        })
        .count();
    let root = sv.scene.root;
    let bodies = bodies_holding(&mut sv.scene.app, root, &sv.blocks);
    let islands = islands_of(&sv.scene.app, root).len();
    dump(&sv.scene.app, "drop");
    let all = solves(&sv.scene.app);
    let max_solve_ms = all.iter().map(|w| w.ms).fold(0.0, f64::max);
    let n_solves = all.len();
    let mut laws = sv.laws;
    laws.check(bodies >= DROP_BODIES, || {
        format!(
            "{DROP_LAW}: {} blocks dropped {height} m end as {bodies} bodies (want >= {DROP_BODIES}), {body_breaks} whole-body and {impact_breaks} impact breaks",
            sv.blocks.len()
        )
    });
    laws.0.extend(check_due(&sv.scene.app));
    laws.0.extend(check_end(&mut sv.scene.app, 0));
    let d = HighDrop {
        blocks: sv.blocks.len(),
        height_m: height,
        body_breaks,
        impact_breaks,
        bodies,
        islands,
        solves: n_solves,
        max_solve_ms,
        laws: laws.0,
    };
    (d, sv.scene)
}
