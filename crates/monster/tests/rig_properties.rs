mod common;

use common::{all_seeds, shipped_params};
use monster::{BodySegment, LegPose, SpiderRig, Vec3, generate_spider, solve_leg};

/// Least clearance between capsules of different legs and between distal segments and the body, m
/// (harness bound).
const CLEARANCE: f32 = 0.25;
const RIDE_EPS: f32 = 1e-5;

/// Closest distance between segments `p1q1` and `p2q2` (Ericson, Real-Time Collision Detection 5.1.9).
fn segment_segment(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> f32 {
    let (d1, d2, r) = (q1 - p1, q2 - p2, p1 - p2);
    let (a, e, f) = (d1.dot(d1), d2.dot(d2), d2.dot(r));
    let (s, t);
    if a <= f32::EPSILON && e <= f32::EPSILON {
        return p1.distance(p2);
    }
    if a <= f32::EPSILON {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = d1.dot(r);
        if e <= f32::EPSILON {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s0 = if denom > 0.0 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t0 = (b * s0 + f) / e;
            if t0 < 0.0 {
                t0 = 0.0;
                s0 = (-c / a).clamp(0.0, 1.0);
            } else if t0 > 1.0 {
                t0 = 1.0;
                s0 = ((b - c) / a).clamp(0.0, 1.0);
            }
            s = s0;
            t = t0;
        }
    }
    (p1 + d1 * s).distance(p2 + d2 * t)
}

fn point_box(p: Vec3, b: &BodySegment) -> f32 {
    let q = (p - b.center).abs() - b.half_extents;
    q.max(Vec3::ZERO).length()
}

/// Closest distance from segment `pq` to a box: the distance is convex along the segment, so a ternary
/// search converges to the minimum.
fn segment_box(p: Vec3, q: Vec3, b: &BodySegment) -> f32 {
    let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
    for _ in 0..100 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if point_box(p.lerp(q, m1), b) <= point_box(p.lerp(q, m2), b) {
            hi = m2;
        } else {
            lo = m1;
        }
    }
    point_box(p.lerp(q, 0.5 * (lo + hi)), b)
        .min(point_box(p, b))
        .min(point_box(q, b))
}

fn segments(pose: &LegPose) -> [(Vec3, Vec3); 3] {
    [
        (pose.hip, pose.knee),
        (pose.knee, pose.ankle),
        (pose.ankle, pose.foot),
    ]
}

struct Clearances {
    legs: f32,
    body: f32,
    /// Where the worst leg-leg and leg-body gaps are: `(leg, segment, other leg or box, segment)`.
    legs_at: (usize, usize, usize, usize),
    body_at: (usize, usize, usize),
}

fn rest_clearances(rig: &SpiderRig, poses: &[LegPose]) -> Clearances {
    let mut legs = f32::INFINITY;
    let mut legs_at = (0, 0, 0, 0);
    for i in 0..poses.len() {
        for j in i + 1..poses.len() {
            for (si, (a0, a1)) in segments(&poses[i]).into_iter().enumerate() {
                for (sj, (b0, b1)) in segments(&poses[j]).into_iter().enumerate() {
                    let gap = segment_segment(a0, a1, b0, b1)
                        - rig.legs[i].radii[si]
                        - rig.legs[j].radii[sj];
                    if gap < legs {
                        legs = gap;
                        legs_at = (i, si, j, sj);
                    }
                }
            }
        }
    }
    // Femurs start on the cephalothorax, so only the abdomen is checked for them.
    let mut body = f32::INFINITY;
    let mut body_at = (0, 0, 0);
    for (i, (leg, pose)) in rig.legs.iter().zip(poses).enumerate() {
        for (s, (a, b)) in segments(pose).into_iter().enumerate() {
            let first_box = usize::from(s == 0);
            for (k, segment) in rig.body.iter().enumerate().skip(first_box) {
                let gap = segment_box(a, b, segment) - leg.radii[s];
                if gap < body {
                    body = gap;
                    body_at = (i, s, k);
                }
            }
        }
    }
    Clearances {
        legs,
        body,
        legs_at,
        body_at,
    }
}

#[test]
fn rigs_hold_their_properties_over_the_seed_corpus() {
    let params = shipped_params();
    let (mut worst_legs, mut worst_body) = ((f32::INFINITY, 0), (f32::INFINITY, 0));
    for seed in all_seeds() {
        let rig =
            generate_spider(seed, &params).unwrap_or_else(|e| panic!("seed {seed}: rig error {e}"));
        assert_eq!(
            rig.leg_count(),
            2 * params.rig.legs_per_side as usize,
            "seed {seed}"
        );
        assert_eq!(rig.seed, seed);
        let mut poses = Vec::new();
        for (i, leg) in rig.legs.iter().enumerate() {
            for v in leg.lengths.iter().chain(&leg.radii) {
                assert!(v.is_finite() && *v > 0.0, "seed {seed} leg {i}: {leg:?}");
            }
            assert!(
                (leg.rest_foot.y + rig.ride_height).abs() <= RIDE_EPS,
                "seed {seed} leg {i}: rest foot y {} vs ride height {}",
                leg.rest_foot.y,
                rig.ride_height
            );
            let (lo, hi) = leg.shrunk_band(&params.ik, params.gait.reach_margin);
            let ankle = leg.rest_foot + Vec3::Y * leg.lengths[2];
            let d = ankle.distance(leg.hip);
            assert!(
                lo <= d && d <= hi,
                "seed {seed} leg {i}: rest reach {d} outside [{lo}, {hi}]"
            );
            let pose = solve_leg(leg, &params.ik, leg.rest_foot);
            assert!(pose.reached, "seed {seed} leg {i}: rest pose not reached");
            assert!(
                pose.foot.distance(leg.rest_foot) < 1e-3,
                "seed {seed} leg {i}"
            );
            poses.push(pose);
        }
        let c = rest_clearances(&rig, &poses);
        if c.legs < worst_legs.0 {
            worst_legs = (c.legs, seed);
        }
        if c.body < worst_body.0 {
            worst_body = (c.body, seed);
        }
        assert!(
            c.legs >= CLEARANCE,
            "seed {seed}: leg-leg clearance {:.3} m < {CLEARANCE} at (leg, segment, leg, segment) {:?}",
            c.legs,
            c.legs_at
        );
        assert!(
            c.body >= CLEARANCE,
            "seed {seed}: leg-body clearance {:.3} m < {CLEARANCE} at (leg, segment, box) {:?}",
            c.body,
            c.body_at
        );
    }
    println!(
        "RIG worst leg-leg clearance {:.3} m (seed {}), worst leg-body clearance {:.3} m (seed {})",
        worst_legs.0, worst_legs.1, worst_body.0, worst_body.1
    );
    for seed in common::SEEDS {
        let rig = generate_spider(seed, &params).unwrap();
        let [ceph, abd] = rig.body;
        println!(
            "RIG seed={seed} span={:.2} m body_length={:.2} m ride_height={:.2} m ceph={:?} abd={:?} femur/tibia/tarsus(L1)={:?}",
            rig.leg_span(),
            rig.body_length(),
            rig.ride_height,
            ceph.half_extents * 2.0,
            abd.half_extents * 2.0,
            rig.legs[0].lengths
        );
    }
}

#[test]
fn geometry_helpers_agree_with_hand_cases() {
    let d = segment_segment(
        Vec3::ZERO,
        Vec3::X,
        Vec3::new(0.5, 1.0, -1.0),
        Vec3::new(0.5, 1.0, 1.0),
    );
    assert!((d - 1.0).abs() < 1e-6);
    let unit = BodySegment {
        center: Vec3::ZERO,
        half_extents: Vec3::ONE,
    };
    assert!(
        (segment_box(Vec3::new(-5.0, 3.0, 0.0), Vec3::new(5.0, 3.0, 0.0), &unit) - 2.0).abs()
            < 1e-4
    );
    assert!(segment_box(Vec3::new(-5.0, 0.0, 0.0), Vec3::new(5.0, 0.0, 0.0), &unit) < 1e-5);
}
