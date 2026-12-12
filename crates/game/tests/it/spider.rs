//! Spider gates through the real headless `build_app` with the shipped config:
//! - the walk does not depend on how fixed ticks are chunked into updates (1, 4 or 6 per update
//!   give bit-equal body and joints after the same number of gait ticks);
//! - over a 30 s shipped walk, read from the spider's gait state after every tick: feet in the
//!   air within the budget, no two neighbours swinging, planted feet fixed in world space, body
//!   height within the band; the walk starts at the path's first point;
//! - the look (windowed-only plugin added to the headless App): every spider has one part per body
//!   segment and three per leg, and after transform propagation every leg part's `GlobalTransform`
//!   maps its mesh's local `(0, 0, 0)` and `(0, length, 0)` onto the segment's solved joints.
//!
//! The pure crate proves the same laws over its corpus (`crates/monster/tests/gait_laws.rs`); this
//! file proves the game wiring (fixed clock, driver, probe) keeps them.
//!
//! Run: `cargo test -p game --release --test it spider:: -- --nocapture`

use crate::common;

use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;
use common::c_setup;
use game::spider::{
    GROUND_PLANE_Y, Spider, SpiderDiagnostics, SpiderDriver, SpiderGait, SpiderLookPlugin,
    SpiderPart, SpiderRigData,
};
use game::{build_app, finish_headless};
use monster::{Gait, Phase, SpiderRig, neighbours};
use std::sync::Arc;

/// Gait ticks of the chunking gate (harness bound; a multiple of every chunk size).
const CHUNK_TICKS: u64 = 480;
/// Seconds of the shipped-walk gate (harness bound).
const WALK_SECONDS: u32 = 30;
/// Largest drift of a planted foot from its touchdown point, m (harness bound, as the pure gate).
const SLIP_TOL: f32 = 1e-3;
/// Height band slack, m (harness bound, as the pure gate).
const BAND_TOL: f32 = 1e-3;
/// Frames of the look gate (harness bound: long enough for several steps).
const LOOK_FRAMES: u32 = 192;
/// Largest distance of a part's end from its joint, m (harness bound; f32 at tens of metres).
const JOINT_TOL: f32 = 1e-3;

/// The shipped headless App, `k` fixed ticks per update after the first (which only starts the
/// clock), finished and not yet updated.
fn spider_app(k: u32) -> App {
    let mut app = build_app(c_setup());
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(k));
    finish_headless(&mut app);
    app
}

fn spider_state(app: &mut App) -> (Gait, Arc<SpiderRig>, Vec3) {
    let world = app.world_mut();
    let mut q = world.query_filtered::<(&SpiderGait, &SpiderRigData, &Transform), With<Spider>>();
    let (gait, rig, transform) = q
        .single(world)
        .unwrap_or_else(|e| panic!("GATE BROKEN: expected one spider: {e}"));
    (gait.0.clone(), rig.0.clone(), transform.translation)
}

fn rig_updates(app: &App) -> u64 {
    app.world().resource::<SpiderDiagnostics>().rig_updates
}

/// Every float of the body pose and the solved joints, as bits.
fn bits(gait: &Gait) -> Vec<u32> {
    let b = &gait.body;
    let mut out: Vec<u32> = [
        b.position.x,
        b.position.y,
        b.position.z,
        b.yaw,
        b.pitch,
        b.roll,
    ]
    .iter()
    .map(|v| v.to_bits())
    .collect();
    for leg in &gait.legs {
        let p = &leg.pose;
        for joint in [p.hip, p.knee, p.ankle, p.foot] {
            out.extend(joint.to_array().map(f32::to_bits));
        }
    }
    out
}

struct ChunkRun {
    bits: Vec<u32>,
    swings_seen: bool,
    moved: f32,
}

fn chunk_run(k: u32) -> ChunkRun {
    let mut app = spider_app(k);
    app.update();
    let start = spider_state(&mut app).0.body.position;
    let mut swings_seen = false;
    let bound = CHUNK_TICKS / u64::from(k) + 2;
    for _ in 0..bound {
        app.update();
        swings_seen |= spider_state(&mut app).0.swinging_count() > 0;
        if rig_updates(&app) >= CHUNK_TICKS {
            break;
        }
    }
    assert_eq!(
        rig_updates(&app),
        CHUNK_TICKS,
        "GATE BROKEN: k={k}: gait ticks did not land on {CHUNK_TICKS}"
    );
    let gait = spider_state(&mut app).0;
    ChunkRun {
        bits: bits(&gait),
        swings_seen,
        moved: (gait.body.position - start).with_y(0.0).length(),
    }
}

#[test]
fn walk_is_independent_of_frame_chunking() {
    let runs: Vec<(u32, ChunkRun)> = [1, 4, 6].into_iter().map(|k| (k, chunk_run(k))).collect();
    for (k, run) in &runs {
        assert!(
            run.swings_seen,
            "GATE BROKEN: k={k}: no step during the walk"
        );
        assert!(
            run.moved > 10.0,
            "GATE BROKEN: k={k}: moved {} m",
            run.moved
        );
        println!(
            "SPIDER chunking k={k} ticks={CHUNK_TICKS} moved_m={:.2}",
            run.moved
        );
    }
    let reference = &runs[0].1.bits;
    for (k, run) in &runs[1..] {
        let differing = reference
            .iter()
            .zip(&run.bits)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            differing,
            0,
            "k={k}: {differing} of {} pose floats differ from k=1",
            reference.len()
        );
    }
}

#[test]
fn shipped_walk_holds_the_gait_laws() {
    let setup = c_setup();
    let budget = setup.spider.gait.max_feet_in_air as usize;
    let bob = setup.spider.gait.body_bob;
    let SpiderDriver::Path { points, .. } = &setup.spider_walk.driver else {
        panic!("GATE BROKEN: the shipped driver is not a Path");
    };
    let first = Vec2::new(points[0].0, points[0].1);

    let mut app = spider_app(1);
    app.update(); // starts the clock, no gait tick
    assert_eq!(rig_updates(&app), 0);
    let (gait, rig, root) = spider_state(&mut app);
    assert!(
        root.xz().distance(first) < 1e-5 && gait.body.xz().distance(first) < 1e-5,
        "spawn at {root}, path starts at {first}"
    );
    let ride = rig.ride_height;
    let mut anchors: Vec<Option<Vec3>> = gait
        .legs
        .iter()
        .map(|l| matches!(l.phase, Phase::Planted { .. }).then_some(l.pose.foot))
        .collect();
    let (mut max_in_air, mut worst_slip, mut touchdowns) = (0usize, 0.0f32, 0u32);
    let (mut low, mut high) = (f32::MAX, f32::MIN);
    let ticks = u64::from(WALK_SECONDS) * 64;
    for tick in 1..=ticks {
        app.update();
        assert_eq!(
            rig_updates(&app),
            tick,
            "GATE BROKEN: one gait tick per update"
        );
        let (gait, _, _) = spider_state(&mut app);
        let in_air = gait.swinging_count();
        max_in_air = max_in_air.max(in_air);
        assert!(
            in_air <= budget,
            "tick {tick}: {in_air} feet in the air > {budget}"
        );
        let swinging = |i: usize| matches!(gait.legs[i].phase, Phase::Swing { .. });
        for (leg, anchor) in anchors.iter_mut().enumerate() {
            if swinging(leg) {
                for n in neighbours(&rig, leg) {
                    assert!(
                        !swinging(n),
                        "tick {tick}: neighbours {leg} and {n} both swing"
                    );
                }
                *anchor = None;
                continue;
            }
            let pose = &gait.legs[leg].pose;
            assert!(pose.reached, "tick {tick}: planted leg {leg} out of reach");
            let anchor = *anchor.get_or_insert_with(|| {
                touchdowns += 1;
                pose.foot
            });
            let slip = pose.foot.distance(anchor);
            worst_slip = worst_slip.max(slip);
            assert!(slip <= SLIP_TOL, "tick {tick}: leg {leg} slipped {slip} m");
        }
        let height = gait.body.position.y - GROUND_PLANE_Y;
        low = low.min(height);
        high = high.max(height);
        assert!(
            height >= ride - bob - BAND_TOL && height <= ride + BAND_TOL,
            "tick {tick}: body height {height} outside [{}, {ride}]",
            ride - bob
        );
    }
    assert!(touchdowns > 0, "GATE BROKEN: no foot ever touched down");
    assert_eq!(
        max_in_air, budget,
        "GATE BROKEN: the walk never used the budget"
    );
    println!(
        "SPIDER walk seed={} speed={} secs={WALK_SECONDS} max_in_air={max_in_air} \
         touchdowns={touchdowns} worst_slip_m={worst_slip:.2e} height_m=[{low:.3}, {high:.3}]",
        setup.spider_walk.seed, setup.spider_walk.speed
    );
}

#[test]
fn look_parts_sit_on_the_solved_joints() {
    let mut app = build_app(c_setup());
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1))
        .init_asset::<StandardMaterial>()
        .add_plugins(SpiderLookPlugin);
    finish_headless(&mut app);
    let (mut checked, mut swing_frames) = (0usize, 0u32);
    for frame in 0..LOOK_FRAMES {
        app.update();
        let world = app.world_mut();
        let mut spiders =
            world.query_filtered::<(Entity, &SpiderGait, &SpiderRigData), With<Spider>>();
        let (root, gait, rig) = spiders
            .single(world)
            .map(|(e, g, r)| (e, g.0.clone(), r.0.clone()))
            .unwrap_or_else(|e| panic!("GATE BROKEN: expected one spider: {e}"));
        swing_frames += u32::from(gait.swinging_count() > 0);
        let mut parts = world.query::<(&SpiderPart, &ChildOf, &GlobalTransform)>();
        let parts: Vec<(SpiderPart, GlobalTransform)> = parts
            .iter(world)
            .filter(|(_, c, _)| c.parent() == root)
            .map(|(p, _, g)| (*p, *g))
            .collect();
        assert_eq!(
            parts.len(),
            rig.body.len() + 3 * rig.legs.len(),
            "frame {frame}: part count"
        );
        assert_eq!(
            parts.len(),
            26,
            "frame {frame}: the shipped spider has 26 parts"
        );
        for (part, global) in parts {
            let Some(leg) = part.leg else {
                continue;
            };
            let (leg, s) = (usize::from(leg), usize::from(part.segment));
            let pose = &gait.legs[leg].pose;
            let joints = [pose.hip, pose.knee, pose.ankle, pose.foot];
            let length = rig.legs[leg].lengths[s];
            for (local, joint) in [(Vec3::ZERO, joints[s]), (Vec3::Y * length, joints[s + 1])] {
                let got = global.transform_point(local);
                assert!(
                    got.distance(joint) <= JOINT_TOL,
                    "frame {frame}: leg {leg} segment {s}: local {local} lands at {got}, joint at {joint}"
                );
            }
            checked += 1;
        }
    }
    assert!(
        swing_frames > 0,
        "GATE BROKEN: no leg swung during the look gate"
    );
    assert_eq!(
        checked,
        LOOK_FRAMES as usize * 24,
        "GATE BROKEN: leg parts checked"
    );
}
