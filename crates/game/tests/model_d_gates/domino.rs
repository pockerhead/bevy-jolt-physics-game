//! Domino scenes of model D (S5c): a seed-42 tower A undermined on the side facing a neighbour B
//! overturns on its hinge into B.
//! - `DOMINO_LAW`: B loses static blocks below the contact: at the end, at least `MIN_LOST_BELOW`
//!   of B's blocks whose top lies `BELOW_M` or more under the lowest point of A's first contact
//!   on B are no longer in B's static compound.
//! - The fold (`fold::FOLD_LAW`, S5d): the falling part (A's largest island at its first contact on
//!   B) ends as at least two island bodies with 15% or more of its blocks each. Reported: the
//!   bodies A's blocks end in, A's whole-body breaks after the contact and the largest part's share
//!   of A.
//! - `whole::DUE_LAW`: every whole-body solve lands at its fixed due step.
//! - The watch laws (on A; visual conservation and mass also on B) and the end laws hold.

use crate::common::model_c::{rest_off, spawn_tower};
use crate::common::model_d::*;
use crate::model_d_gates::fold::{check_fold, fold_parts};
use crate::model_d_gates::hinge::Undermine;
use crate::model_d_gates::{Laws, Scene, check_end, in_flight, watch, watch_until};
use bevy::prelude::*;
use game::config::GameSetup;
use game::destruction::stress::hinge::HingeEvent;
use game::destruction::stress::{StressWhole, WholeBodyState};
use game::destruction::{BlockHome, BreakCause, BuildingDamage, LogEntry};
use std::sync::Arc;
use structure::Structure;

pub const DOMINO_LAW: &str = "a tower toppled into a neighbour brings part of it down";

/// Blocks of B under the contact that must leave its static compound.
pub const MIN_LOST_BELOW: usize = 100;

/// How far under the lowest point of A's first contact a lost block's top must lie, m (one floor:
/// the contact's own punch takes blocks within `impact.break_radius` of it).
pub const BELOW_M: f32 = 3.6;

/// Fixed ticks a domino runs after the undermine (25 s).
pub const DOMINO_STEPS: u64 = 1600;

/// A pair of seed-42 buildings: A falls along its local `dir` (a unit axis, x/z) onto B.
#[derive(Clone, Debug)]
pub struct Pair {
    pub a: usize,
    pub b: usize,
    pub dir: Vec2,
    pub height_a: f32,
    /// Horizontal gap from A's face to B's nearest block in the fall corridor, m.
    pub gap_m: f32,
    /// B's blocks within A's height of A's hinge edge in the corridor.
    pub reach_blocks: usize,
    pub levels_a: u32,
    pub levels_b: u32,
}

fn extent(s: &Structure) -> (Vec3, Vec3) {
    s.blocks().iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), b| (lo.min(b.min()), hi.max(b.max())),
    )
}

/// The seed-42 pairs within reach: A of at least `min_levels` levels, B a building with blocks in
/// the corridor of A's footprint along one of its four local axes, within A's height of the edge
/// it would hinge on (the far face). Sorted by blocks in reach, most first.
pub fn pairs(setup: &GameSetup, min_levels: u32) -> Vec<Pair> {
    let (_, city) = crate::common::oracle(setup);
    let mut out = Vec::new();
    for (a, sa) in city.iter().enumerate() {
        let levels_a = sa.blocks().iter().map(|b| b.level).max().unwrap_or(0) + 1;
        if levels_a < min_levels {
            continue;
        }
        let (lo, hi) = extent(sa);
        let height = hi.y - lo.y;
        let fa = *sa.frame();
        for dir in [Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y] {
            let perp = Vec2::new(-dir.y, dir.x);
            let along = |p: Vec2| p.dot(dir);
            let span = |p: Vec2| p.dot(perp);
            let corners = [
                Vec2::new(lo.x, lo.z),
                Vec2::new(hi.x, lo.z),
                Vec2::new(lo.x, hi.z),
                Vec2::new(hi.x, hi.z),
            ];
            let face = corners.iter().map(|&c| along(c)).fold(f32::MIN, f32::max);
            let hinge = corners.iter().map(|&c| along(c)).fold(f32::MAX, f32::min);
            let (s_lo, s_hi) = corners
                .iter()
                .map(|&c| span(c))
                .fold((f32::MAX, f32::MIN), |(l, h), s| (l.min(s), h.max(s)));
            for (b, sb) in city.iter().enumerate() {
                if b == a || sb.frame().translation.distance(fa.translation) > 2.0 * height + 80.0 {
                    continue;
                }
                let mut reach = 0;
                let mut gap = f32::INFINITY;
                for blk in sb.blocks() {
                    let p = fa.to_local(sb.frame().to_world(blk.center));
                    let q = Vec2::new(p.x, p.z);
                    let (u, v) = (along(q), span(q));
                    if u <= face || v < s_lo || v > s_hi {
                        continue;
                    }
                    let r = Vec2::new(u - hinge, p.y - lo.y).length();
                    if r < height {
                        reach += 1;
                        gap = gap.min(u - face);
                    }
                }
                if reach > 0 {
                    let levels_b = sb.blocks().iter().map(|b| b.level).max().unwrap_or(0) + 1;
                    out.push(Pair {
                        a,
                        b,
                        dir,
                        height_a: height,
                        gap_m: gap,
                        reach_blocks: reach,
                        levels_a,
                        levels_b,
                    });
                }
            }
        }
    }
    out.sort_by(|x, y| {
        y.reach_blocks
            .cmp(&x.reach_blocks)
            .then(x.a.cmp(&y.a))
            .then(x.b.cmp(&y.b))
    });
    out
}

/// What a domino did.
#[derive(Debug, Default)]
pub struct Domino {
    pub a: usize,
    pub b: usize,
    pub dir: Vec2,
    pub removed: usize,
    pub hinges: usize,
    /// Hinges formed on B (a part of B overturned under A).
    pub b_hinges: usize,
    /// How the hinge went (the first release's reason).
    pub released: Option<String>,
    /// The step of A's first held contact on B (after the undermine), and the lowest point of that contact (B's
    /// structure frame y, m).
    pub contact_step: Option<u64>,
    pub contact_y: Option<f32>,
    /// B's blocks no longer static at the end, and those of them under the contact (`BELOW_M`).
    pub lost: usize,
    pub lost_below: usize,
    /// B's bonds broken by gravity (decided epochs) and by impacts, and its resting loads at the
    /// largest.
    pub b_gravity_breaks: usize,
    pub b_impact_breaks: usize,
    pub b_resting_max: usize,
    /// A's whole-body breaks from its first contact on B on, the bodies A's blocks end in and the
    /// largest island's share of A's blocks.
    pub a_body_breaks: usize,
    pub a_bodies: usize,
    pub a_largest_share: f32,
    /// The three largest island shares of A's blocks at the end (descending).
    pub a_parts: Vec<f32>,
    /// The falling part's blocks (A's largest island at the first contact) and the shares of them
    /// each island body holds at the end (descending).
    pub falling: usize,
    pub fold: Vec<f32>,
    pub steps: u64,
    pub whole_max_ms: f64,
    pub laws: Vec<String>,
}

/// Bond breaks of building `id` from step `from` on whose cause matches.
fn breaks(app: &App, id: u64, from: u64, cause: impl Fn(&BreakCause) -> bool) -> usize {
    entries(app)
        .iter()
        .filter(|e| {
            matches!(e, LogEntry::BondBroken { step, building, cause: c, .. }
                if *building == id && *step >= from && cause(c))
        })
        .count()
}

/// The domino of `pair`: A and B at their city places in a D App with `setup` (rest merge off), A's
/// base undermined (`how`) on the side facing B once both precomputes landed, then `steps` updates
/// under the watch (on A; visual conservation and mass also on B).
pub fn domino_scene(setup: GameSetup, pair: &Pair, how: Undermine, steps: u64) -> Domino {
    let setup = rest_off(setup);
    let (_, city) = crate::common::oracle(&setup);
    let (sa, sb) = (
        Arc::new(city[pair.a].clone()),
        Arc::new(city[pair.b].clone()),
    );
    let mut app = open_d(setup, 1);
    app.init_resource::<StressWhole>();
    let root = spawn_tower(&mut app, Arc::clone(&sa), 0);
    let other = spawn_tower(&mut app, Arc::clone(&sb), 1);
    wait_precompute(&mut app, root);
    wait_precompute(&mut app, other);
    let mut scene = Scene {
        app,
        root,
        structure: Arc::clone(&sa),
    };
    let removed = how.apply_towards(&mut scene.app, &sa, pair.dir);
    let from = crate::common::steps(&scene.app);
    let mut contact: Option<(u64, f32)> = None;
    let mut falling: Vec<u32> = Vec::new();
    let mut resting_max = 0;
    let mut laws = Laws::default();
    let tracing = std::env::var("STRESS_DOMINO_TRACE").is_ok();
    let (ia, ib) = (stable_id(&scene.app, root), stable_id(&scene.app, other));
    let mut seen_log = entries(&scene.app).len();
    let mut seen_whole = 0;
    let w = watch(&mut scene, steps, |app| {
        if tracing {
            trace(app, (ia, ib), other, from, &mut seen_log, &mut seen_whole);
        }
        for r in [check_vis(app, other), check_mass(app, other)] {
            if let Err(e) = r {
                laws.check(false, || format!("B: {e}"));
            }
        }
        resting_max = resting_max.max(stress(app, other).map_or(0, |s| s.resting.len()));
        if contact.is_some() {
            return;
        }
        let world = app.world();
        let lowest = world
            .resource::<WholeBodyState>()
            .held()
            .filter(|h| h.root == root && h.on.is_some_and(|(r, _)| r == other))
            .filter_map(|h| {
                let t = world.get::<Transform>(h.island)?;
                h.points
                    .iter()
                    .map(|&p| sb.frame().to_local(t.rotation * p + t.translation).y)
                    .reduce(f32::min)
            })
            .reduce(f32::min);
        if let Some(y) = lowest {
            contact = Some((crate::common::steps(app), y));
            falling = crate::model_d_gates::islands::islands_of(app, root)
                .into_values()
                .max_by(|x, y| x.len().cmp(&y.len()).then(y[0].cmp(&x[0])))
                .unwrap_or_default();
        }
    });
    laws.0.extend(w.laws);
    // The parts separated in the last updates reach their outcome (the end laws need one).
    let drain = watch_until(
        &mut scene,
        32,
        |_| {},
        |app| !in_flight(app, root) && !in_flight(app, other),
    );
    laws.0.extend(drain.laws);
    let app = &mut scene.app;
    let home_b = app
        .world()
        .get::<BuildingDamage>(other)
        .map(|d| d.home.clone());
    let lost_blocks: Vec<u32> = home_b.map_or(Vec::new(), |h| {
        (0u32..)
            .zip(h)
            .filter(|(_, h)| *h != BlockHome::Static)
            .map(|(b, _)| b)
            .collect()
    });
    let lost_below = contact.map_or(0, |(_, y)| {
        lost_blocks
            .iter()
            .filter(|&&b| sb.blocks()[b as usize].max().y <= y - BELOW_M)
            .count()
    });
    let contact_step = contact.map(|c| c.0 - from);
    let a_body_breaks = contact.map(|c| c.0).map_or(0, |s| {
        breaks(app, ia, s, |c| matches!(c, BreakCause::IslandBody))
    });
    let all: Vec<u32> = (0..sa.blocks().len() as u32).collect();
    let a_bodies = crate::model_d_gates::islands::bodies_holding(app, root, &all);
    let mut parts: Vec<usize> = crate::model_d_gates::islands::islands_of(app, root)
        .values()
        .map(Vec::len)
        .collect();
    parts.sort_unstable_by(|x, y| y.cmp(x));
    let largest = parts.first().copied().unwrap_or(0);
    let released = entries(app).iter().find_map(|e| match e {
        LogEntry::Hinge {
            building,
            event: HingeEvent::Released { reason, .. },
            ..
        } if *building == ia => Some(format!("{reason:?}")),
        _ => None,
    });
    laws.check(contact.is_some(), || {
        format!(
            "{DOMINO_LAW}: GATE broken: s42b{} undermined towards ({:+.0}, {:+.0}) never touched s42b{}",
            pair.a, pair.dir.x, pair.dir.y, pair.b
        )
    });
    laws.check(contact.is_none() || lost_below >= MIN_LOST_BELOW, || {
        format!(
            "{DOMINO_LAW}: s42b{} into s42b{}: {lost_below} of B's {} lost blocks lie {BELOW_M} m under the contact at y {:?} (want >= {MIN_LOST_BELOW})",
            pair.a,
            pair.b,
            lost_blocks.len(),
            contact.map(|c| c.1)
        )
    });
    let fold = fold_parts(app, root, &falling);
    if contact.is_some() {
        check_fold(
            &mut laws,
            &format!("s42b{} into s42b{}", pair.a, pair.b),
            falling.len(),
            &fold,
        );
    }
    laws.0.extend(crate::model_d_gates::whole::check_due(app));
    laws.0.extend(check_end(app, 0));
    let whole = &app.world().resource::<StressWhole>().0;
    Domino {
        a: pair.a,
        b: pair.b,
        dir: pair.dir,
        removed,
        hinges: crate::model_d_gates::hinge::hinge_count(app, ia),
        b_hinges: crate::model_d_gates::hinge::hinge_count(app, ib),
        released,
        contact_step,
        contact_y: contact.map(|c| c.1),
        lost: lost_blocks.len(),
        lost_below,
        b_gravity_breaks: breaks(app, ib, 0, |c| matches!(c, BreakCause::Gravity { .. })),
        b_impact_breaks: breaks(app, ib, 0, |c| matches!(c, BreakCause::Impact)),
        b_resting_max: resting_max,
        a_body_breaks,
        a_bodies,
        a_largest_share: largest as f32 / sa.blocks().len() as f32,
        a_parts: parts
            .iter()
            .take(3)
            .map(|&n| n as f32 / sa.blocks().len() as f32)
            .collect(),
        falling: falling.len(),
        fold,
        steps: crate::common::steps(app) - from,
        whole_max_ms: whole.iter().map(|w| w.ms).fold(0.0, f64::max),
        laws: laws.0,
    }
}

/// Probe trace (`STRESS_DOMINO_TRACE`): B's impact scales and breaks, A's hinge events and its
/// whole-body solves, per update.
fn trace(
    app: &App,
    (ia, ib): (u64, u64),
    other: Entity,
    from: u64,
    seen_log: &mut usize,
    seen_whole: &mut usize,
) {
    let step = crate::common::steps(app) - from;
    if let Some(s) = stress(app, other)
        && !s.resting.is_empty()
        && step.is_multiple_of(8)
    {
        let total: f64 = s.resting.values().map(|r| r.0.length()).sum();
        println!(
            "PROBE domino trace step={step} B resting loads={} total_n={total:.3e}",
            s.resting.len()
        );
    }
    let log = entries(app);
    let mut b_breaks: std::collections::BTreeMap<String, usize> = Default::default();
    for e in &log[*seen_log..] {
        match e {
            LogEntry::ImpactScaled {
                building,
                pairs,
                raw_bits,
                budget_bits,
                scale_bits,
                ..
            } if *building == ib => println!(
                "PROBE domino trace step={step} B impact pairs={pairs} raw={:.3e} budget={:?} scale={:.3}",
                f32::from_bits(*raw_bits),
                budget_bits.map(f32::from_bits),
                f32::from_bits(*scale_bits)
            ),
            LogEntry::BondBroken {
                building, cause, ..
            } if *building == ib => {
                *b_breaks.entry(format!("{cause:?}")).or_default() += 1;
            }
            LogEntry::Hinge {
                building, event, ..
            } if *building == ia => println!("PROBE domino trace step={step} A hinge {event:?}"),
            _ => {}
        }
    }
    *seen_log = log.len();
    if !b_breaks.is_empty() {
        println!("PROBE domino trace step={step} B breaks {b_breaks:?}");
    }
    let whole = &app.world().resource::<StressWhole>().0;
    for w in &whole[*seen_whole..] {
        if w.building == ia {
            println!(
                "PROBE domino trace step={step} A whole blocks={} bonds={} broken={} impact={} starts={} held_points={} contact_load={:.3e} inertial_load={:.3e} peak={:?} ms={:.1}",
                w.blocks,
                w.bonds,
                w.broken.len(),
                w.impact,
                w.starts,
                w.held_points,
                w.contact_load,
                w.inertial_load,
                w.peak,
                w.ms
            );
            if w.blocks > 500 {
                let l: Vec<String> = w.level_peaks.iter().map(|r| format!("{r:.1}")).collect();
                println!(
                    "PROBE domino trace step={step} A whole levels {}",
                    l.join(" ")
                );
            }
        }
    }
    *seen_whole = whole.len();
}
