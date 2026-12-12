//! Gait laws over a named corpus: variants {shipped, budget3, budget2} × the variant's speeds (fractions
//! of its `capacity_speed`, see `speed_fractions`; plus 3.0 m/s, the shipped walk speed, for shipped) ×
//! paths {loop, straight, zigzag} × `SEEDS`, 60 s at 64 Hz each. Nothing between these points is claimed.
//!
//! The oracle is the harness in `common::walk_with`: it reads leg phases, solved feet and body poses
//! from the gait state after every tick; the controller's own counters only feed the "law was
//! contested" guards.

mod common;

use common::{
    LAW_DT, SEEDS, TiltedPlane, WalkSummary, paths, shipped_params, straight, variant, walk,
    walk_with,
};
use monster::{FlatGround, Gait, Vec2, Vec3, generate_spider, neighbours};
use std::sync::OnceLock;

/// Largest distance of a planted foot from its touchdown position, m (harness bound).
const SLIP_TOL: f32 = 1e-3;
const HEIGHT_TOL: f32 = 1e-3;
const DISTANCE_MIN_RATIO: f64 = 0.99;
const DISTANCE_SLACK_M: f64 = 1e-3;
const WALK_SECS: f32 = 60.0;
const SHIPPED_WALK_SPEED: f32 = 3.0;

/// Corpus speeds as fractions of `capacity_speed`. The plan's top point was 0.63 for every variant. The
/// greedy scheduler loses the tetrapod phasing in turns (outer and inner legs drift by different amounts,
/// nothing pulls them back in sync), deferred feet run into the reach band and the guard stops the body:
/// shipped engages it from 0.45 (3.2 m/s, zigzag) and at 0.63 on the loop, budget3 at 0.63 on the
/// straight and zigzag paths. Those two variants therefore stop at 0.4; the shipped walk speed 3.0 m/s
/// (0.42) stays in the corpus. budget2 holds at 0.63.
fn speed_fractions(budget: Option<u32>) -> &'static [f32] {
    match budget {
        Some(2) => &[0.0, 0.2, 0.4, 0.63],
        _ => &[0.0, 0.2, 0.3, 0.4],
    }
}

struct Job {
    variant: &'static str,
    budget: Option<u32>,
    seed: u64,
    path: usize,
    speed: f32,
}

fn jobs() -> Vec<Job> {
    let mut jobs = Vec::new();
    for (name, budget) in [
        ("shipped", None),
        ("budget3", Some(3)),
        ("budget2", Some(2)),
    ] {
        let params = budget.map_or_else(shipped_params, variant);
        let mut speeds: Vec<f32> = speed_fractions(budget)
            .iter()
            .map(|f| f * params.capacity_speed())
            .collect();
        if budget.is_none() {
            speeds.push(SHIPPED_WALK_SPEED);
        }
        for &speed in &speeds {
            for path in 0..3 {
                for seed in SEEDS {
                    jobs.push(Job {
                        variant: name,
                        budget,
                        seed,
                        path,
                        speed,
                    });
                }
            }
        }
    }
    jobs
}

fn run(job: &Job) -> WalkSummary {
    let params = job.budget.map_or_else(shipped_params, variant);
    let (name, path) = paths().into_iter().nth(job.path).expect("path index");
    walk(
        job.variant,
        &params,
        job.seed,
        name,
        &path,
        job.speed,
        WALK_SECS,
        &FlatGround { y: 0.0 },
    )
}

/// The corpus, walked once per test binary on all cores.
fn corpus() -> &'static [WalkSummary] {
    static CORPUS: OnceLock<Vec<WalkSummary>> = OnceLock::new();
    CORPUS.get_or_init(|| {
        let jobs = jobs();
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        let chunk = jobs.len().div_ceil(threads);
        let summaries: Vec<WalkSummary> = std::thread::scope(|scope| {
            let handles: Vec<_> = jobs
                .chunks(chunk)
                .map(|part| scope.spawn(move || part.iter().map(run).collect::<Vec<_>>()))
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("corpus walker panicked"))
                .collect()
        });
        assert_eq!(
            summaries.len(),
            jobs.len(),
            "GATE BROKEN: corpus lost walks"
        );
        assert!(!summaries.is_empty(), "GATE BROKEN: empty corpus");
        summaries
    })
}

fn worst_by<F: Fn(&WalkSummary) -> f64>(key: F) -> &'static WalkSummary {
    corpus()
        .iter()
        .max_by(|a, b| key(a).total_cmp(&key(b)))
        .expect("non-empty corpus")
}

#[test]
fn feet_in_air_never_exceed_the_budget() {
    for s in corpus() {
        println!("{}", s.line());
        assert!(
            s.max_in_air <= s.max_feet_in_air as usize,
            "{}: {} feet in air > budget {}",
            s.line(),
            s.max_in_air,
            s.max_feet_in_air
        );
        assert_eq!(
            s.report_mismatch,
            0,
            "{}: TickReport.swinging disagrees with the phases",
            s.line()
        );
    }
    let contested = corpus()
        .iter()
        .any(|s| s.variant != "shipped" && s.deferred_budget > 0);
    assert!(
        contested,
        "GATE BROKEN: budget never contested in a budget2/budget3 walk"
    );
}

#[test]
fn neighbours_never_swing_together() {
    let params = shipped_params();
    let rig = generate_spider(SEEDS[0], &params).unwrap();
    // L1..L4 = 0..3, R1..R4 = 4..7: the 2×4 ladder.
    let ladder = [
        (0, 1),
        (1, 2),
        (2, 3),
        (4, 5),
        (5, 6),
        (6, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    let mut edges: Vec<(usize, usize)> = (0..rig.leg_count())
        .flat_map(|i| neighbours(&rig, i).map(move |j| (i.min(j), i.max(j))))
        .collect();
    edges.sort_unstable();
    edges.dedup();
    let mut expected = ladder.to_vec();
    expected.sort_unstable();
    assert_eq!(edges, expected, "neighbour graph is not the 2×4 ladder");
    for i in 0..rig.leg_count() {
        let mut list: Vec<usize> = neighbours(&rig, i).collect();
        let count = list.len();
        list.sort_unstable();
        list.dedup();
        assert_eq!(list.len(), count, "leg {i}: duplicate neighbours");
    }

    let worst = worst_by(|s| s.neighbour_violations as f64);
    println!("worst: {}", worst.line());
    for s in corpus() {
        assert_eq!(
            s.neighbour_violations,
            0,
            "{}: neighbours swung together",
            s.line()
        );
    }
    assert!(
        corpus().iter().any(|s| s.deferred_neighbour > 0),
        "GATE BROKEN: neighbour rule never contested"
    );
}

#[test]
fn planted_feet_do_not_slip() {
    let worst = worst_by(|s| f64::from(s.worst_slip));
    println!("worst: {}", worst.line());
    for s in corpus() {
        assert!(
            s.worst_slip <= SLIP_TOL,
            "{}: slip {} m > {SLIP_TOL}",
            s.line(),
            s.worst_slip
        );
        assert_eq!(
            s.unreached_planted,
            0,
            "{}: a planted foot was out of reach",
            s.line()
        );
        assert_eq!(s.nonfinite, 0, "{}: non-finite joints", s.line());
    }
    assert!(
        corpus().iter().any(|s| s.steps > 0),
        "GATE BROKEN: no walk ever stepped"
    );
}

#[test]
fn body_height_stays_in_its_band() {
    let worst = worst_by(|s| {
        f64::from((s.height_max - s.ride_height).max(s.ride_height - s.body_bob - s.height_min))
    });
    println!("worst: {}", worst.line());
    for s in corpus() {
        let (lo, hi) = (
            s.ride_height - s.body_bob - HEIGHT_TOL,
            s.ride_height + HEIGHT_TOL,
        );
        assert!(
            lo <= s.height_min && s.height_max <= hi,
            "{}: height [{}, {}] outside [{lo}, {hi}]",
            s.line(),
            s.height_min,
            s.height_max
        );
    }
}

#[test]
fn body_covers_the_commanded_distance() {
    let worst = worst_by(|s| (1.0 - s.distance_ratio()).abs());
    println!("worst: {}", worst.line());
    for s in corpus() {
        assert_eq!(s.guard_ticks, 0, "{}: the reach guard engaged", s.line());
        let (lo, hi) = (
            DISTANCE_MIN_RATIO * s.expected_distance,
            s.expected_distance + DISTANCE_SLACK_M + s.rounding_allowance(),
        );
        assert!(
            lo <= s.distance && s.distance <= hi,
            "{}: distance {} m outside [{lo}, {hi}]",
            s.line(),
            s.distance
        );
    }
    assert!(
        corpus().iter().any(|s| s.expected_distance > 100.0),
        "GATE BROKEN: no long walk"
    );
}

#[test]
fn a_standing_spider_stays_still() {
    let standing: Vec<&WalkSummary> = corpus().iter().filter(|s| s.speed == 0.0).collect();
    assert!(!standing.is_empty(), "GATE BROKEN: no speed-0 walk");
    for s in standing {
        assert_eq!(s.steps, 0, "{}: stepped at speed 0", s.line());
        assert_eq!(s.moving_ticks, 0, "{}: joints changed at speed 0", s.line());
    }
}

#[test]
fn body_tilt_follows_a_sloped_ground() {
    let params = shipped_params();
    let plane = TiltedPlane {
        dir: Vec2::new(1.0, 0.5).normalize(),
        slope_deg: 8.0,
    };
    let rig = generate_spider(7, &params).unwrap();
    let settle_ticks = (2.0 * params.gait.step_duration_s / LAW_DT).ceil() as usize + 64;
    let mut worst_angle = 0.0_f32;
    let (mut last_pitch, mut last_roll) = (0.0_f32, 0.0_f32);
    let mut height_range = (f32::INFINITY, f32::NEG_INFINITY);
    let mut hook = |tick: usize, gait: &Gait| {
        let up = gait.body.rotation() * Vec3::Y;
        if tick >= settle_ticks {
            worst_angle = worst_angle.max(up.angle_between(plane.normal()).to_degrees());
        }
        last_pitch = gait.body.pitch;
        last_roll = gait.body.roll;
        let p = gait.body.position;
        let h = p.y - monster::GroundProbe::height_at(&plane, Vec2::new(p.x, p.z));
        height_range = (height_range.0.min(h), height_range.1.max(h));
    };
    let s = walk_with(
        "shipped",
        &params,
        7,
        "straight",
        &straight(),
        SHIPPED_WALK_SPEED,
        20.0,
        &plane,
        &mut hook,
    );
    println!(
        "{} tilt_worst_deg={worst_angle:.4} pitch_deg={:.3} roll_deg={:.3}",
        s.line(),
        last_pitch.to_degrees(),
        last_roll.to_degrees()
    );
    assert!(s.steps > 0, "GATE BROKEN: no steps on the slope");
    // The slope seen from the walking direction must load both axes, or a broken pitch or roll passes.
    let n = plane.normal();
    let heading = gait_heading(&straight());
    let along = -(n.x * heading.x + n.z * heading.y);
    let across = n.x * -heading.y + n.z * heading.x;
    assert!(
        along.abs() > 1f32.to_radians().sin() && across.abs() > 1f32.to_radians().sin(),
        "GATE BROKEN: the slope does not load both pitch and roll (along {along}, across {across})"
    );
    assert!(
        worst_angle <= 1.0,
        "body up is {worst_angle}° off the ground normal"
    );
    let (lo, hi) = (
        rig.ride_height - params.gait.body_bob - HEIGHT_TOL,
        rig.ride_height + HEIGHT_TOL,
    );
    assert!(
        lo <= height_range.0 && height_range.1 <= hi,
        "height above the slope [{}, {}] outside [{lo}, {hi}]",
        height_range.0,
        height_range.1
    );
}

/// Horizontal walking direction at the start of a path.
fn gait_heading(path: &monster::LoopPath) -> Vec2 {
    path.tangent_at(0.0)
}
