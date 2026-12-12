//! Aimed collapse scenes of model D (S5b): a tower undermined on one side (its level-0 column row
//! on its local `sign` x side demolished) must fall towards that side.
//! - `AZIMUTH_LAW`: once the scene ran, the mass-weighted mean horizontal displacement of the
//!   tower's upper half (blocks at or above half its levels, killed blocks left out) is at least
//!   `MIN_TRAVEL` of the tower's height and points within `MAX_AZIMUTH_DEG` of the undermined side.
//! - The share of that mass inside a target circle (`TARGET_RADIUS` m around the point half the
//!   tower's height out from its centre on the undermined side) is reported (criterion 5).
//! - The watch laws (visual conservation, mass, latency, detach outcomes) and the end laws hold.
//! - `MERGE_LAW` ([`check_merge`]): with the shipped lifetime (resting debris merges into static
//!   rubble) the upper half travels at least `MERGE_KEEP` of what it travels with the merge off
//!   ([`rest_off`]): debris a hinged or still moving part comes down on must stay dynamic.

use crate::common::model_c::{rest_off, spawn_tower, tower};
use crate::common::model_d::*;
use crate::model_d_gates::{Laws, SITE, Scene, check_end, in_flight, watch, watch_until};
use bevy::prelude::*;
use game::config::GameSetup;
use game::destruction::lifetime::RubbleBlock;
use game::destruction::stress::hinge::HingeEvent;
use game::destruction::stress::{FragmentBody, RubbleFragment, StressWhole};
use game::destruction::{BlockHome, BuildingDamage, LogEntry};
use std::collections::BTreeMap;
use std::sync::Arc;
use structure::Structure;

pub const AZIMUTH_LAW: &str = "an undermined tower falls towards the undermined side";

/// Travel the upper half must make, as a fraction of the tower's height. Hinged, the corpus of
/// `hinge_azimuth` travels 0.18-0.68 of its height; without the joint 0.02-0.05 (or the wrong
/// way), without the hinge the wrong way. Toppling is chaotic: the bound keeps a margin.
pub const MIN_TRAVEL: f32 = 0.05;

/// Largest angle between the upper half's travel and the undermined side, degrees.
pub const MAX_AZIMUTH_DEG: f32 = 45.0;

pub const MERGE_LAW: &str = "the debris rest merge does not stop an aimed collapse";

/// Share of the merge-off run's travel the shipped lifetime must keep. With the merge held while a
/// part is hinged or moving, the `hinge_azimuth` corpus travels the same to 0.1 m; merged under the
/// hinge, t30x2x2 +x slid 81.5 degrees sideways; merged once the hinge went, 756 -x stopped at 29 m
/// of 84 (0.35).
pub const MERGE_KEEP: f32 = 0.5;

/// Radius of the target circle, m.
pub const TARGET_RADIUS: f32 = 15.0;

/// Fixed ticks an aimed collapse runs after its undermine (15 s).
pub const AIM_STEPS: u64 = 960;

/// A member of the aimed-collapse corpus: a synthetic tower at the site or a seed-42 building at
/// its city place.
#[derive(Clone, Debug)]
pub enum Member {
    Tower { floors: u32, bays: (u32, u32) },
    City(usize),
}

/// How much of the base a scene undermines on its side.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Undermine {
    /// The outermost level-0 column row (`common::model_d::undermine`).
    #[default]
    Row,
    /// Every level-0 column on the side's half of the footprint, the centre row included.
    Half,
}

impl Undermine {
    pub fn parse(name: &str) -> Undermine {
        match name {
            "row" => Undermine::Row,
            "half" => Undermine::Half,
            other => panic!("an undermine: row or half, got {other}"),
        }
    }

    /// Demolishes the level-0 columns of `s` this undermine takes on the `sign` side (pieces
    /// launched outwards); returns how many.
    pub fn apply(self, app: &mut App, s: &Structure, sign: f32) -> usize {
        match self {
            Undermine::Row => undermine(app, s, sign),
            Undermine::Half => self.apply_towards(app, s, Vec2::new(sign, 0.0)),
        }
    }

    /// [`Self::apply`] on the side of the local horizontal axis `dir` (x, z), a unit axis.
    pub fn apply_towards(self, app: &mut App, s: &Structure, dir: Vec2) -> usize {
        let along = |c: Vec3| c.x * dir.x + c.z * dir.y;
        let level0: Vec<&structure::Block> = s
            .blocks()
            .iter()
            .filter(|b| b.kind == structure::BlockKind::Column && b.level == 0)
            .collect();
        let edge = level0
            .iter()
            .map(|b| along(b.center))
            .fold(f32::NEG_INFINITY, f32::max);
        let out = s.frame().rotation * Vec3::new(dir.x, 0.0, dir.y);
        let columns: Vec<Vec3> = level0
            .iter()
            .filter(|b| match self {
                Undermine::Row => along(b.center) >= edge - 1.0,
                Undermine::Half => along(b.center) >= -0.5,
            })
            .map(|b| s.frame().to_world(b.center))
            .collect();
        for &c in &columns {
            demolish(app, c, out, 0.05);
        }
        columns.len()
    }
}

impl Member {
    pub fn name(&self) -> String {
        match self {
            Member::Tower { floors, bays } => format!("t{floors}x{}x{}", bays.0, bays.1),
            Member::City(i) => format!("s42b{i}"),
        }
    }

    pub fn structure(&self, setup: &GameSetup) -> Arc<Structure> {
        match *self {
            Member::Tower { floors, bays } => tower(setup, floors, bays, SITE),
            Member::City(i) => Arc::new(crate::common::oracle(setup).1[i].clone()),
        }
    }

    /// `t30x2x2` or `s42b<i>`.
    pub fn parse(name: &str) -> Member {
        if let Some(i) = name.strip_prefix("s42b") {
            return Member::City(i.parse().expect("a building index"));
        }
        let dims: Vec<u32> = name
            .trim_start_matches('t')
            .split('x')
            .map(|v| v.parse().expect("t<floors>x<bx>x<bz>"))
            .collect();
        Member::Tower {
            floors: dims[0],
            bays: (dims[1], dims[2]),
        }
    }
}

/// What an aimed collapse did.
#[derive(Debug, Default)]
pub struct Aim {
    pub member: String,
    pub how: Undermine,
    pub sign: f32,
    pub height_m: f32,
    pub removed: usize,
    /// Mean horizontal travel of the upper half, local frame (x towards +x), m.
    pub travel: Vec2,
    /// Angle between the travel and the undermined side, degrees.
    pub azimuth_deg: f32,
    /// Share of the upper half's mass inside the target circle.
    pub target_share: f32,
    /// Share of the upper half's mass that travelled more than 2 m.
    pub moved_share: f32,
    pub islands: usize,
    pub hinges: usize,
    pub steps: u64,
    /// Whole-body solves, and the longest one (ms).
    pub whole_solves: usize,
    pub whole_max_ms: f64,
    pub laws: Vec<String>,
}

/// World position of every block of the root now: static (its rest pose), island (its body's
/// pose), rubble (its own pose: rubble roots sit at the identity), pieces (their mass-weighted
/// mean). Killed blocks and blocks without a representation are `None`.
pub fn block_positions(app: &mut App, root: Entity) -> Vec<Option<Vec3>> {
    let s = structure_of(app, root);
    let n = s.blocks().len();
    let mut out: Vec<Option<Vec3>> = vec![None; n];
    let world = app.world_mut();
    let home = world
        .get::<BuildingDamage>(root)
        .map(|d| d.home.clone())
        .unwrap_or_else(|| vec![BlockHome::Static; n]);
    for (block, h) in home.iter().enumerate() {
        let c = s.blocks()[block].center;
        out[block] = match *h {
            BlockHome::Static => Some(s.frame().to_world(c)),
            BlockHome::Island(e) => world
                .get::<Transform>(e)
                .map(|t| t.rotation * c + t.translation),
            _ => None,
        };
    }
    for (r, t) in world.query::<(&RubbleBlock, &Transform)>().iter(world) {
        if r.building == root {
            out[r.block as usize] = Some(t.translation);
        }
    }
    let mut pieces: BTreeMap<u32, (Vec3, f64)> = BTreeMap::new();
    for (p, t) in world.query::<(&FragmentBody, &Transform)>().iter(world) {
        if p.building == root {
            let e = pieces.entry(p.block).or_default();
            e.0 += t.translation * p.mass as f32;
            e.1 += p.mass;
        }
    }
    for (p, t) in world.query::<(&RubbleFragment, &Transform)>().iter(world) {
        if p.building == root {
            let e = pieces.entry(p.block).or_default();
            e.0 += t.translation * p.mass as f32;
            e.1 += p.mass;
        }
    }
    for (block, (sum, mass)) in pieces {
        if mass > 0.0 {
            out[block as usize] = Some(sum / mass as f32);
        }
    }
    out
}

/// The aimed collapse: `member` alone in a D App with `setup` (the lifetime as given: the shipped
/// one merges resting debris, which a hinged part must not come down on), its level-0 column
/// row on its local `sign` x side demolished once its precompute landed, then `steps` updates under
/// the watch.
pub fn aim_scene(setup: GameSetup, member: &Member, how: Undermine, sign: f32, steps: u64) -> Aim {
    aim(setup, member, how, sign, steps, None).0
}

/// The step the determinism record undermines its tower at.
pub const RECORD_START: u64 = 64;

/// Steps of the determinism record after the undermine (the hinge forms and goes in them).
pub const RECORD_STEPS: u64 = 720;

/// The aimed collapse of t30x2x2 on its +x row from step `start` with `workers` Jolt workers: its
/// record (log without entity ids, island and piece poses) and the hinges it formed.
pub fn aim_record(workers: u32, start: u64) -> (crate::model_d_gates::islands::Record, usize) {
    let mut setup = d_setup();
    setup.physics.jobs = game::physics::Jobs::JoltPool { workers };
    let member = Member::Tower {
        floors: 30,
        bays: (2, 2),
    };
    let (a, mut scene) = aim(
        setup,
        &member,
        Undermine::Row,
        1.0,
        RECORD_STEPS,
        Some(start),
    );
    let root = scene.root;
    (
        crate::model_d_gates::islands::record_of(&mut scene.app, root),
        a.hinges,
    )
}

/// [`aim_scene`], undermined at step `start` if given (the precompute is taken whether it landed or
/// not: the same result at the same step), and the scene.
fn aim(
    setup: GameSetup,
    member: &Member,
    how: Undermine,
    sign: f32,
    steps: u64,
    start: Option<u64>,
) -> (Aim, Scene) {
    let structure = member.structure(&setup);
    let mut app = open_d(setup, 1);
    app.init_resource::<StressWhole>();
    let root = spawn_tower(&mut app, Arc::clone(&structure), 0);
    match start {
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
    let removed = how.apply(&mut scene.app, &s, sign);
    let from = crate::common::steps(&scene.app);
    let id = stable_id(&scene.app, root);
    let mut seen_log = 0;
    let w = watch(&mut scene, steps, |app| {
        let log = entries(app);
        trace(app, &s, root, id, &log[seen_log..]);
        seen_log = log.len();
    });
    let mut laws = Laws(w.laws);
    // The parts separated in the last updates reach their outcome (the end laws need one).
    let drain = watch_until(&mut scene, 32, |_| {}, |app| !in_flight(app, root));
    laws.0.extend(drain.laws);
    let positions = block_positions(&mut scene.app, root);
    let top = s.blocks().iter().map(|b| b.level).max().unwrap_or(0);
    let bottom = s
        .blocks()
        .iter()
        .map(|b| b.center.y - b.half_extents.y)
        .fold(f32::INFINITY, f32::min);
    let height = s
        .blocks()
        .iter()
        .map(|b| b.center.y + b.half_extents.y)
        .fold(f32::NEG_INFINITY, f32::max)
        - bottom;
    let inverse = s.frame().rotation.conjugate();
    let side = Vec2::new(sign, 0.0);
    let centre = s.frame().translation;
    let target = centre + s.frame().rotation * Vec3::new(sign * height / 2.0, 0.0, 0.0);
    let (mut sum, mut mass, mut in_target, mut moved) = (Vec2::ZERO, 0.0f64, 0.0f64, 0.0f64);
    for (block, at) in positions.iter().enumerate() {
        let b = &s.blocks()[block];
        let Some(at) = *at else {
            continue;
        };
        if 2 * b.level < top {
            continue;
        }
        let m = f64::from(b.mass);
        let d = inverse * (at - s.frame().to_world(b.center));
        sum += Vec2::new(d.x, d.z) * m as f32;
        mass += m;
        if (at - target).xz().length() <= TARGET_RADIUS {
            in_target += m;
        }
        if d.xz().length() > 2.0 {
            moved += m;
        }
    }
    let travel = if mass > 0.0 {
        sum / mass as f32
    } else {
        Vec2::ZERO
    };
    let azimuth = travel.angle_to(side).to_degrees().abs();
    let min_travel = MIN_TRAVEL * height;
    laws.check(
        travel.length() >= min_travel && azimuth <= MAX_AZIMUTH_DEG,
        || {
            format!(
                "{AZIMUTH_LAW}: {} undermined ({how:?}) on {sign:+} x: upper half travelled {travel:?} m ({:.1} m, want >= {min_travel:.1}) at {azimuth:.1} deg from the side (want <= {MAX_AZIMUTH_DEG})",
                member.name(),
                travel.length()
            )
        },
    );
    laws.0.extend(check_end(&mut scene.app, 0));
    let islands = crate::model_d_gates::islands::islands_of(&scene.app, root).len();
    let hinges = hinge_count(&scene.app, stable_id(&scene.app, root));
    let aim = Aim {
        member: member.name(),
        how,
        sign,
        height_m: height,
        removed,
        travel,
        azimuth_deg: azimuth,
        target_share: if mass > 0.0 {
            (in_target / mass) as f32
        } else {
            0.0
        },
        moved_share: if mass > 0.0 {
            (moved / mass) as f32
        } else {
            0.0
        },
        islands,
        hinges,
        steps: crate::common::steps(&scene.app) - from,
        whole_solves: scene.app.world().resource::<StressWhole>().0.len(),
        whole_max_ms: scene
            .app
            .world()
            .resource::<StressWhole>()
            .0
            .iter()
            .map(|w| w.ms)
            .fold(0.0, f64::max),
        laws: laws.0,
    };
    (aim, scene)
}

/// [`MERGE_LAW`] on the same scene run with the shipped lifetime and with the merge off.
pub fn check_merge(shipped: &Aim, merge_off: &Aim) -> Option<String> {
    let (on, off) = (shipped.travel.length(), merge_off.travel.length());
    (on < MERGE_KEEP * off).then(|| {
        format!(
            "{MERGE_LAW}: {} undermined ({:?}) on {:+} x: upper half travelled {on:.1} m with the shipped lifetime, {off:.1} m with the merge off (want >= {MERGE_KEEP} of it)",
            shipped.member, shipped.how, shipped.sign
        )
    })
}

/// [`aim_scene`] with the merge off ([`rest_off`]).
pub fn aim_scene_merge_off(
    setup: GameSetup,
    member: &Member,
    how: Undermine,
    sign: f32,
    steps: u64,
) -> Aim {
    aim_scene(rest_off(setup), member, how, sign, steps)
}

/// Hinges formed in the building `id` (log).
pub fn hinge_count(app: &App, id: u64) -> usize {
    entries(app)
        .iter()
        .filter(|e| {
            matches!(e, LogEntry::Hinge { building, event: HingeEvent::Formed { .. }, .. } if *building == id)
        })
        .count()
}

/// Probe trace (`STRESS_AIM_TRACE`): the island commits, hinge events and rest merges of the
/// building `id` in `new`, and every 32 steps the pose of its largest island.
fn trace(app: &App, s: &Structure, root: Entity, id: u64, new: &[LogEntry]) {
    if std::env::var("STRESS_AIM_TRACE").is_err() {
        return;
    }
    let step = crate::common::steps(app);
    // Gravity breaks of the update by (level, mode, x of the bond's anchor rounded to 1 m).
    let mut breaks: BTreeMap<(u32, String, i32), u32> = BTreeMap::new();
    for e in new {
        if let LogEntry::BondBroken {
            building,
            bond,
            mode,
            cause: game::destruction::BreakCause::Gravity { .. },
            ..
        } = e
            && *building == id
        {
            let b = &s.bonds()[*bond as usize];
            let level = s.blocks()[b.a as usize].level;
            *breaks
                .entry((
                    level,
                    format!("{mode:?}"),
                    b.contact.anchor.x.round() as i32,
                ))
                .or_default() += 1;
        }
    }
    if !breaks.is_empty() {
        println!("PROBE aim trace step={step} gravity breaks (level, mode, x) {breaks:?}");
    }
    for e in new {
        match e {
            LogEntry::Island {
                building, blocks, ..
            } if *building == id => {
                let levels = blocks
                    .iter()
                    .map(|&b| s.blocks()[b as usize].level)
                    .fold((u32::MAX, 0), |a, l| (a.0.min(l), a.1.max(l)));
                println!(
                    "PROBE aim trace step={step} island blocks={} levels={levels:?}",
                    blocks.len()
                );
            }
            LogEntry::Hinge {
                building, event, ..
            } if *building == id => {
                println!("PROBE aim trace step={step} hinge {event:?}");
            }
            LogEntry::Rubble {
                building, blocks, ..
            } if *building == id => {
                let levels = blocks
                    .iter()
                    .map(|&b| s.blocks()[b as usize].level)
                    .fold((u32::MAX, 0), |a, l| (a.0.min(l), a.1.max(l)));
                println!(
                    "PROBE aim trace step={step} rubble blocks={} levels={levels:?}",
                    blocks.len()
                );
            }
            LogEntry::PiecesRubble {
                building, pieces, ..
            } if *building == id => {
                println!("PROBE aim trace step={step} rubble pieces={}", pieces.len());
            }
            _ => {}
        }
    }
    if step.is_multiple_of(32)
        && let Some((island, blocks)) = crate::model_d_gates::islands::islands_of(app, root)
            .into_iter()
            .max_by_key(|(_, b)| b.len())
        && let Some(t) = app.world().get::<Transform>(island)
    {
        let inverse = s.frame().rotation.conjugate();
        let d = inverse * (t.translation - s.frame().translation);
        let tilt = (t.rotation * s.frame().rotation.conjugate())
            .angle_between(Quat::IDENTITY)
            .to_degrees();
        println!(
            "PROBE aim trace step={step} largest blocks={} shift=({:.2}, {:.2}, {:.2}) tilt={tilt:.1}",
            blocks.len(),
            d.x,
            d.y,
            d.z
        );
    }
}

/// What the hinged chimney saw: a `floors`x1x1 tower undermined on its +x row overturns on its -x
/// columns and turns about the hinge.
#[derive(Debug, Default)]
pub struct HingedChimney {
    /// The hinged part's height (its blocks' extent), m, and blocks.
    pub height_m: f32,
    pub blocks: usize,
    pub formed: Option<u64>,
    pub released: Option<(u64, String)>,
    /// The first whole-body break of the part after the hinge formed: its step, the part's tilt
    /// then (degrees) and the fractions of the part's height of its bonds.
    pub first_step: Option<u64>,
    pub first_tilt: Option<f32>,
    pub first_fractions: Vec<f32>,
    /// The step the part's top first came within 1 m of the ground.
    pub top_landed: Option<u64>,
    /// The fraction of the height of the peak bond of the last solve before the first break, and
    /// its ratio.
    pub peak_fraction: Option<(f32, f64)>,
    /// The largest ratio per level of that solve (its tilt), and of the last solve while hinged.
    pub levels: Option<(f32, Vec<f64>)>,
    pub hinged_levels: Option<(f32, Vec<f64>)>,
    pub solves: usize,
    pub laws: Vec<String>,
}

/// The hinged chimney (`HingedChimney`), `steps` updates after the undermine. The chimney law of
/// `whole` is checked on the part's first whole-body break after the hinge formed.
pub fn hinged_chimney_scene(setup: GameSetup, floors: u32, steps: u64) -> HingedChimney {
    use crate::model_d_gates::whole::{CHIMNEY_LAW, CHIMNEY_RANGE, body_breaks, ground_y, solves};
    let setup = rest_off(setup);
    let s = tower(&setup, floors, (1, 1), SITE);
    let mut app = open_d(setup, 1);
    app.init_resource::<StressWhole>();
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    wait_precompute(&mut app, root);
    let mut scene = Scene {
        app,
        root,
        structure: Arc::clone(&s),
    };
    let id = stable_id(&scene.app, root);
    Undermine::Row.apply(&mut scene.app, &s, 1.0);
    let ground = ground_y(&s);
    let mut out = HingedChimney::default();
    let mut part: Option<(Entity, Vec<u32>, Quat)> = None;
    let mut tilts: Vec<(u64, f32)> = Vec::new();
    let mut seen_log = 0;
    let w = watch(&mut scene, steps, |app| {
        let step = crate::common::steps(app);
        let log = entries(app);
        for e in &log[seen_log..] {
            let LogEntry::Hinge {
                building,
                first_block,
                event,
                ..
            } = e
            else {
                continue;
            };
            if *building != id {
                continue;
            }
            match event {
                HingeEvent::Formed { .. } if part.is_none() => {
                    let home = app
                        .world()
                        .get::<BuildingDamage>(root)
                        .map(|d| d.home[*first_block as usize]);
                    let Some(BlockHome::Island(island)) = home else {
                        continue;
                    };
                    let blocks = crate::model_d_gates::islands::islands_of(app, root)
                        .remove(&island)
                        .unwrap_or_default();
                    let rotation = app
                        .world()
                        .get::<Transform>(island)
                        .map_or(Quat::IDENTITY, |t| t.rotation);
                    out.formed = Some(step);
                    part = Some((island, blocks, rotation));
                }
                HingeEvent::Released { reason, .. } if out.released.is_none() => {
                    out.released = Some((step, format!("{reason:?}")));
                }
                _ => {}
            }
        }
        seen_log = log.len();
        let Some((island, blocks, rotation)) = &part else {
            return;
        };
        if let Some(t) = app.world().get::<Transform>(*island) {
            tilts.push((step, t.rotation.angle_between(*rotation).to_degrees()));
        }
        if out.top_landed.is_none() {
            let top = blocks
                .iter()
                .filter_map(|&b| {
                    let y = s.blocks()[b as usize].center.y;
                    Some((y, block_position(app, &s, root, b)?.y))
                })
                .max_by(|x, y| x.0.total_cmp(&y.0))
                .map(|x| x.1);
            if top.is_some_and(|y| y - ground < 1.0) {
                out.top_landed = Some(step);
            }
        }
    });
    let mut laws = Laws(w.laws);
    let Some((island, blocks, _)) = part else {
        laws.check(false, || {
            format!("{CHIMNEY_LAW}: GATE broken: the undermined t{floors}x1x1 formed no hinge")
        });
        out.laws = laws.0;
        return out;
    };
    let (lo, hi) = blocks
        .iter()
        .map(|&b| {
            let blk = &s.blocks()[b as usize];
            (
                blk.center.y - blk.half_extents.y,
                blk.center.y + blk.half_extents.y,
            )
        })
        .fold((f32::INFINITY, f32::NEG_INFINITY), |a, x| {
            (a.0.min(x.0), a.1.max(x.1))
        });
    out.height_m = hi - lo;
    out.blocks = blocks.len();
    let fraction = |bond: u32| (s.bonds()[bond as usize].contact.anchor.y - lo) / (hi - lo);
    let formed = out.formed.unwrap_or(0);
    let members: std::collections::BTreeSet<u32> = blocks.iter().copied().collect();
    let breaks: Vec<(u64, u32)> = body_breaks(&scene.app, id, formed)
        .into_iter()
        .filter(|&(_, bond)| members.contains(&s.bonds()[bond as usize].a))
        .collect();
    out.first_step = breaks.first().map(|b| b.0);
    out.first_fractions = breaks
        .iter()
        .filter(|b| Some(b.0) == out.first_step)
        .map(|b| fraction(b.1))
        .collect();
    out.first_tilt = out
        .first_step
        .and_then(|f| tilts.iter().find(|t| t.0 == f).map(|t| t.1));
    out.peak_fraction = solves(&scene.app)
        .iter()
        .filter(|w| w.island == island && out.first_step.is_none_or(|f| w.step <= f))
        .filter_map(|w| w.peak)
        .next_back()
        .map(|(bond, ratio)| (fraction(bond), ratio));
    out.solves = solves(&scene.app)
        .iter()
        .filter(|w| w.island == island)
        .count();
    let tilt_at = |step: u64| tilts.iter().find(|t| t.0 == step).map_or(f32::NAN, |t| t.1);
    out.levels = solves(&scene.app)
        .iter()
        .rfind(|w| w.island == island && out.first_step.is_none_or(|f| w.step <= f))
        .map(|w| (tilt_at(w.step), w.level_peaks.clone()));
    let released = out.released.as_ref().map_or(u64::MAX, |r| r.0);
    out.hinged_levels = solves(&scene.app)
        .iter()
        .rfind(|w| w.island == island && w.step < released)
        .map(|w| (tilt_at(w.step), w.level_peaks.clone()));
    let rotating = out
        .first_step
        .is_some_and(|f| out.top_landed.is_none_or(|t| f < t));
    let within = !out.first_fractions.is_empty()
        && out
            .first_fractions
            .iter()
            .all(|f| (CHIMNEY_RANGE.0..=CHIMNEY_RANGE.1).contains(f));
    laws.check(rotating && within, || {
        format!(
            "{CHIMNEY_LAW}: hinged t{floors}x1x1: first whole-body break at step {:?} (hinge at {:?}, top landed at {:?}), tilt {:?} deg, fractions {:?}",
            out.first_step, out.formed, out.top_landed, out.first_tilt, out.first_fractions
        )
    });
    laws.0.extend(check_end(&mut scene.app, 0));
    out.laws = laws.0;
    out
}

/// World position of one static or island block of the root now.
fn block_position(app: &App, s: &Structure, root: Entity, block: u32) -> Option<Vec3> {
    let c = s.blocks()[block as usize].center;
    match app.world().get::<BuildingDamage>(root)?.home[block as usize] {
        BlockHome::Static => Some(s.frame().to_world(c)),
        BlockHome::Island(e) => app
            .world()
            .get::<Transform>(e)
            .map(|t| t.rotation * c + t.translation),
        _ => None,
    }
}
