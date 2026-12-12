mod common;

use common::shipped_params;
use monster::ik::EPS_LEN;
use monster::spider::yaw_dir;
use monster::{LegPose, Vec3, generate_spider, solve_leg};

const LENGTH_REL: f32 = 1e-4;
const REACH_TOL: f32 = 1e-3;
const ANGLE_TOL: f32 = 1e-3;
const NUDGE: f32 = 1e-4;

fn directions() -> Vec<Vec3> {
    let mut dirs = Vec::new();
    for x in -1..=1 {
        for y in -1..=1 {
            for z in -1..=1 {
                if (x, y, z) != (0, 0, 0) {
                    dirs.push(Vec3::new(x as f32, y as f32, z as f32).normalize());
                }
            }
        }
    }
    dirs.extend([Vec3::Y, Vec3::NEG_Y]);
    dirs
}

fn finite(p: &LegPose) -> bool {
    [p.hip, p.knee, p.ankle, p.foot]
        .iter()
        .all(|v| v.is_finite())
}

fn interior_knee_angle(p: &LegPose) -> f32 {
    (p.hip - p.knee).angle_between(p.ankle - p.knee)
}

#[test]
fn ik_laws_hold_over_the_target_corpus() {
    let params = shipped_params();
    let rig = generate_spider(7, &params).expect("seed 7 rig");
    let (k_min, k_max) = (
        params.ik.knee_min_deg.to_radians(),
        params.ik.knee_max_deg.to_radians(),
    );
    let mut cases = 0;
    let mut worst_reach_error = 0.0_f32;
    for (leg_index, leg) in rig.legs.iter().enumerate() {
        let [l1, l2, l3] = leg.lengths;
        let (d_min, d_max) = leg.reach_band(&params.ik);
        let radii = [
            0.0,
            1e-7,
            d_min / 2.0,
            d_min,
            (d_min + d_max) / 2.0,
            d_max,
            1.5 * d_max,
            1e4,
        ];
        for &r in &radii {
            for dir in directions() {
                cases += 1;
                let ctx = format!("leg {leg_index} r {r} dir {dir}");
                let target = leg.hip + dir * r - Vec3::Y * l3;
                let pose = solve_leg(leg, &params.ik, target);

                assert!(finite(&pose), "{ctx}: non-finite {pose:?}");
                assert_eq!(
                    pose,
                    solve_leg(leg, &params.ik, target),
                    "{ctx}: not repeatable"
                );
                for (got, want, name) in [
                    (pose.knee.distance(pose.hip), l1, "femur"),
                    (pose.ankle.distance(pose.knee), l2, "tibia"),
                    (pose.foot.distance(pose.ankle), l3, "tarsus"),
                ] {
                    assert!(
                        (got - want).abs() <= LENGTH_REL * want,
                        "{ctx}: {name} {got} vs {want}"
                    );
                }
                let knee = interior_knee_angle(&pose);
                assert!(
                    k_min - ANGLE_TOL <= knee && knee <= k_max + ANGLE_TOL,
                    "{ctx}: knee {knee} outside [{k_min}, {k_max}]"
                );

                let inside = r > d_min * 1.001 && r < d_max * 0.999;
                let outside = r < d_min * 0.999 || r > d_max * 1.001;
                assert!(
                    !inside || pose.reached,
                    "{ctx}: inside the band but not reached"
                );
                assert!(
                    !outside || !pose.reached,
                    "{ctx}: outside the band but reached"
                );
                let reach = pose.ankle.distance(pose.hip);
                if pose.reached {
                    let error = pose.foot.distance(target);
                    worst_reach_error = worst_reach_error.max(error);
                    assert!(error <= REACH_TOL, "{ctx}: reached but {error} m off");
                } else {
                    let on_edge = (reach - d_min).abs() <= LENGTH_REL * d_min
                        || (reach - d_max).abs() <= LENGTH_REL * d_max;
                    assert!(
                        on_edge,
                        "{ctx}: clamped reach {reach} not at a band edge [{d_min}, {d_max}]"
                    );
                    let ray = if r > EPS_LEN {
                        dir
                    } else {
                        let u = yaw_dir(leg.rest_yaw);
                        Vec3::new(u.x, 0.0, u.y)
                    };
                    let along = (pose.ankle - pose.hip).normalize().dot(ray);
                    assert!(
                        along >= 1.0 - 1e-5,
                        "{ctx}: ankle off the hip→target ray ({along})"
                    );
                }

                // Knee on the up side of the hip→ankle line; outward for a line straight down.
                let line = (pose.ankle - pose.hip).normalize();
                let k = pose.knee - pose.hip;
                if line.y.abs() < 0.999 {
                    let off_line = k - line * k.dot(line);
                    assert!(off_line.y >= -1e-4, "{ctx}: knee below the hip→ankle line");
                } else if line.y < 0.0 {
                    let u = yaw_dir(leg.rest_yaw);
                    assert!(k.x * u.x + k.z * u.y >= -1e-4, "{ctx}: knee not outward");
                }

                if r >= d_min / 2.0 {
                    for nudge in [Vec3::X, Vec3::Z, Vec3::Y] {
                        let moved = solve_leg(leg, &params.ik, target + nudge * NUDGE);
                        let shift = moved.foot.distance(pose.foot);
                        assert!(
                            shift <= REACH_TOL,
                            "{ctx}: a {NUDGE} m nudge moved the foot {shift} m"
                        );
                    }
                }
            }
        }
    }
    println!("IK cases={cases} worst_reach_error_m={worst_reach_error:.2e}");
    assert!(cases > 0, "GATE BROKEN: empty IK corpus");
}
