//! Event-driven stepping gait (chosen over a fixed phase clock).
//!
//! Each planted leg asks to step when its foot drifts more than `step_trigger` from its home (the rest
//! foot under the current body pose). A central scheduler grants requests, farthest first, under two
//! structural laws:
//! - **budget:** at most `max_feet_in_air` feet swing at once;
//! - **neighbours:** a leg never swings together with a neighbour (same side ±1 pair, or the opposite
//!   leg of its pair; see [`neighbours`]).
//!
//! The neighbour graph is a 2×N ladder whose largest independent set is N = legs / 2, so the neighbour
//! rule alone caps swings at legs / 2 and the budget binds only when `max_feet_in_air < legs / 2`. At
//! speed the grants pack into the alternating tetrapod; at low speed they degrade to a wave.
//! `SpiderParams::capacity_speed` is a sanity bound (necessary, not sufficient); the laws are claimed for
//! the named test corpus only, not for every speed below it.
//!
//! Fixed order inside [`Gait::tick`]:
//! 1. body yaw (rate-limited) and xz, with a reach guard that shortens the move so no planted foot leaves
//!    the shrunk reach band (or, if it already is outside, gets worse than at the start of the move);
//! 2. swing legs advance along an arc toward a landing target re-planned every tick (home under the body
//!    pose extrapolated to touchdown with this tick's velocity and yaw rate, plus a lead along the
//!    velocity);
//! 3. step requests and grants, farthest first (a leg that touched down in step 2 does not ask again in the same tick:
//!    it lands `step_trigger` ahead of home, and without the rule a rounding error above the trigger
//!    relifts it at once and starves its neighbours);
//! 4. body height and tilt from a least-squares plane through the planted feet;
//! 5. IK for every leg.

use crate::ground::GroundProbe;
use crate::ik::{LegPose, solve_leg};
use crate::params::SpiderParams;
use crate::spider::SpiderRig;
use glam::{Mat3, Quat, Vec2, Vec3};

/// Landing lead ahead of home, in units of `step_trigger` along the velocity (law: with lead 1 the
/// stance travel is `2 · step_trigger`, the figure `capacity_speed` assumes).
pub const LEAD: f32 = 1.0;
/// Bisection steps of the reach guard (numeric law: resolves the accepted fraction to 2⁻¹⁶).
pub const GUARD_ITERATIONS: u32 = 16;

/// Body pose: origin at the cephalothorax centre, rotation `yaw` about Y, then `pitch` about X, then
/// `roll` about Z (yaw 0 looks along −Z; positive pitch raises the front, positive roll the right side).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyPose {
    pub position: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
}

impl BodyPose {
    pub fn rotation(&self) -> Quat {
        Quat::from_rotation_y(self.yaw)
            * Quat::from_rotation_x(self.pitch)
            * Quat::from_rotation_z(self.roll)
    }

    pub fn to_world(&self, local: Vec3) -> Vec3 {
        self.position + self.rotation() * local
    }

    pub fn to_local(&self, world: Vec3) -> Vec3 {
        self.rotation().inverse() * (world - self.position)
    }

    pub fn xz(&self) -> Vec2 {
        Vec2::new(self.position.x, self.position.z)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Phase {
    Planted { at: Vec3 },
    Swing { liftoff: Vec3, t: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LegState {
    pub phase: Phase,
    /// Solved joints in world space.
    pub pose: LegPose,
}

/// What the driver asks for this tick: a world xz displacement and a target yaw.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyCommand {
    pub delta_xz: Vec2,
    pub yaw: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TickReport {
    /// Legs in swing after the tick.
    pub swinging: usize,
    /// Requests refused because the swing budget was full.
    pub deferred_budget: u32,
    /// Requests refused because a neighbour was swinging.
    pub deferred_neighbour: u32,
    pub steps_started: u32,
    /// Fraction of `delta_xz` applied, in [0, 1].
    pub accepted: f32,
    pub guard_engaged: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Gait {
    pub body: BodyPose,
    pub legs: Vec<LegState>,
}

/// Neighbours of `leg`: same side ±1 pair and the opposite leg of the same pair.
pub fn neighbours(rig: &SpiderRig, leg: usize) -> impl Iterator<Item = usize> {
    let n = rig.leg_count() / 2;
    let (side, pair) = (leg / n, leg % n);
    let before = (pair > 0).then(|| side * n + pair - 1);
    let after = (pair + 1 < n).then(|| side * n + pair + 1);
    let across = Some((1 - side) * n + pair);
    [before, after, across].into_iter().flatten()
}

fn rotate_xz(v: Vec2, yaw: f32) -> Vec2 {
    let (s, c) = yaw.sin_cos();
    Vec2::new(v.x * c + v.y * s, -v.x * s + v.y * c)
}

fn wrap_angle(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    (a + PI).rem_euclid(TAU) - PI
}

/// Home of a leg: its rest foot under a body at `xz` with `yaw`, on the ground.
fn home(rig: &SpiderRig, leg: usize, xz: Vec2, yaw: f32, probe: &impl GroundProbe) -> Vec3 {
    let rest = rig.legs[leg].rest_foot;
    let p = xz + rotate_xz(Vec2::new(rest.x, rest.z), yaw);
    Vec3::new(p.x, probe.height_at(p), p.y)
}

fn horizontal(v: Vec3) -> Vec2 {
    Vec2::new(v.x, v.z)
}

impl Gait {
    /// All feet planted at home under a body at `start_xz` facing `start_yaw`.
    pub fn new(
        rig: &SpiderRig,
        params: &SpiderParams,
        start_xz: Vec2,
        start_yaw: f32,
        probe: &impl GroundProbe,
    ) -> Self {
        let body = BodyPose {
            position: Vec3::new(start_xz.x, 0.0, start_xz.y),
            yaw: wrap_angle(start_yaw),
            pitch: 0.0,
            roll: 0.0,
        };
        let rest = LegPose {
            hip: Vec3::ZERO,
            knee: Vec3::ZERO,
            ankle: Vec3::ZERO,
            foot: Vec3::ZERO,
            reached: true,
        };
        let legs = (0..rig.leg_count())
            .map(|i| LegState {
                phase: Phase::Planted {
                    at: home(rig, i, start_xz, body.yaw, probe),
                },
                pose: rest,
            })
            .collect();
        let mut gait = Self { body, legs };
        let feet = gait.planted_feet_or_swing(&[]);
        gait.fit_body(rig, params, 0);
        gait.solve(rig, params, &feet);
        gait
    }

    /// Legs in swing, counted from the phases.
    pub fn swinging_count(&self) -> usize {
        self.legs
            .iter()
            .filter(|l| matches!(l.phase, Phase::Swing { .. }))
            .count()
    }

    fn planted_feet_or_swing(&self, swing_feet: &[Option<Vec3>]) -> Vec<Vec3> {
        self.legs
            .iter()
            .enumerate()
            .map(|(i, l)| match l.phase {
                Phase::Planted { at } => at,
                Phase::Swing { liftoff, .. } => {
                    swing_feet.get(i).copied().flatten().unwrap_or(liftoff)
                }
            })
            .collect()
    }

    /// Reach-band excess of every leg for a body at `pose`: negative inside the band, `-inf` for a
    /// swinging leg.
    fn reach_excesses(&self, rig: &SpiderRig, params: &SpiderParams, pose: &BodyPose) -> Vec<f32> {
        rig.legs
            .iter()
            .zip(&self.legs)
            .map(|(leg, state)| match state.phase {
                Phase::Planted { at } => {
                    let (lo, hi) = leg.shrunk_band(&params.ik, params.gait.reach_margin);
                    let ankle = pose.to_local(at) + Vec3::Y * leg.lengths[2];
                    let d = ankle.distance(leg.hip);
                    (lo - d).max(d - hi)
                }
                Phase::Swing { .. } => f32::NEG_INFINITY,
            })
            .collect()
    }

    /// One fixed tick of length `dt` (> 0) toward `desired`, in the order of the module docs.
    pub fn tick(
        &mut self,
        rig: &SpiderRig,
        params: &SpiderParams,
        desired: BodyCommand,
        dt: f32,
        probe: &impl GroundProbe,
    ) -> TickReport {
        debug_assert!(
            dt.is_finite() && dt > 0.0,
            "gait tick needs dt > 0, got {dt}"
        );
        let g = &params.gait;
        let mut report = TickReport::default();

        // 1. Body yaw and xz with the reach guard.
        let max_turn = g.turn_rate_deg_s.to_radians() * dt;
        let turn = wrap_angle(desired.yaw - self.body.yaw).clamp(-max_turn, max_turn);
        self.body.yaw = wrap_angle(self.body.yaw + turn);
        let start = self.body;
        let at_fraction = |f: f32| {
            let mut pose = start;
            pose.position.x += f * desired.delta_xz.x;
            pose.position.z += f * desired.delta_xz.y;
            pose
        };
        let allowed: Vec<f32> = self
            .reach_excesses(rig, params, &start)
            .into_iter()
            .map(|e| e.max(0.0))
            .collect();
        let fits = |pose: &BodyPose| {
            self.reach_excesses(rig, params, pose)
                .iter()
                .zip(&allowed)
                .all(|(e, a)| e <= a)
        };
        let accepted = if fits(&at_fraction(1.0)) {
            1.0
        } else {
            let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
            for _ in 0..GUARD_ITERATIONS {
                let mid = 0.5 * (lo + hi);
                if fits(&at_fraction(mid)) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        self.body = at_fraction(accepted);
        report.accepted = accepted;
        report.guard_engaged = accepted < 1.0;
        let velocity = desired.delta_xz * (accepted / dt);
        let yaw_rate = turn / dt;
        let lead = velocity.normalize_or_zero() * g.step_trigger * LEAD;

        // 2. Swing legs.
        let mut swing_feet = vec![None; self.legs.len()];
        let mut landed = vec![false; self.legs.len()];
        for i in 0..self.legs.len() {
            let Phase::Swing { liftoff, t } = self.legs[i].phase else {
                continue;
            };
            let t = t + dt;
            let remaining = (g.step_duration_s - t).max(0.0);
            let landing = horizontal(home(
                rig,
                i,
                self.body.xz() + velocity * remaining,
                self.body.yaw + yaw_rate * remaining,
                probe,
            )) + lead;
            let target = Vec3::new(landing.x, probe.height_at(landing), landing.y);
            if t >= g.step_duration_s {
                self.legs[i].phase = Phase::Planted { at: target };
                landed[i] = true;
            } else {
                let s = t / g.step_duration_s;
                swing_feet[i] =
                    Some(liftoff.lerp(target, s) + Vec3::Y * (g.step_height * 4.0 * s * (1.0 - s)));
                self.legs[i].phase = Phase::Swing { liftoff, t };
            }
        }

        // 3. Requests and grants.
        let mut requests: Vec<(f32, usize)> = self
            .legs
            .iter()
            .enumerate()
            .filter_map(|(i, l)| match l.phase {
                Phase::Planted { at } if !landed[i] => {
                    let distance = horizontal(at).distance(horizontal(home(
                        rig,
                        i,
                        self.body.xz(),
                        self.body.yaw,
                        probe,
                    )));
                    (distance > g.step_trigger).then_some((distance, i))
                }
                _ => None,
            })
            .collect();
        requests.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut in_air = self.swinging_count();
        for (_, i) in requests {
            let neighbour_swinging =
                neighbours(rig, i).any(|j| matches!(self.legs[j].phase, Phase::Swing { .. }));
            if neighbour_swinging {
                report.deferred_neighbour += 1;
            } else if in_air >= g.max_feet_in_air as usize {
                report.deferred_budget += 1;
            } else {
                let Phase::Planted { at } = self.legs[i].phase else {
                    unreachable!("requests come from planted legs");
                };
                self.legs[i].phase = Phase::Swing {
                    liftoff: at,
                    t: 0.0,
                };
                in_air += 1;
                report.steps_started += 1;
            }
        }

        // 4. Body height and tilt; 5. IK.
        let feet = self.planted_feet_or_swing(&swing_feet);
        self.fit_body(rig, params, in_air);
        self.solve(rig, params, &feet);
        report.swinging = self.swinging_count();
        report
    }

    /// Body height and tilt from a least-squares plane `y = a·dx + b·dz + c` through the planted feet
    /// (`dx, dz` relative to the body); a near-singular fit keeps the mean height and no tilt.
    fn fit_body(&mut self, rig: &SpiderRig, params: &SpiderParams, in_air: usize) {
        let origin = self.body.xz();
        let (mut sxx, mut sxz, mut szz, mut sx, mut sz, mut n) = (0.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut sxy, mut szy, mut sy) = (0.0_f32, 0.0, 0.0);
        for state in &self.legs {
            if let Phase::Planted { at } = state.phase {
                let (x, z, y) = (at.x - origin.x, at.z - origin.y, at.y);
                sxx += x * x;
                sxz += x * z;
                szz += z * z;
                sx += x;
                sz += z;
                n += 1.0;
                sxy += x * y;
                szy += z * y;
                sy += y;
            }
        }
        let normal = Mat3::from_cols(
            Vec3::new(sxx, sxz, sx),
            Vec3::new(sxz, szz, sz),
            Vec3::new(sx, sz, n),
        );
        let det = normal.determinant();
        let (a, b, c) = if n >= 3.0 && det.abs() > 1e-6 * (sxx * szz * n).max(f32::MIN_POSITIVE) {
            let solution = normal.inverse() * Vec3::new(sxy, szy, sy);
            (solution.x, solution.y, solution.z)
        } else {
            (0.0, 0.0, if n > 0.0 { sy / n } else { 0.0 })
        };
        let bob = params.gait.body_bob * in_air as f32 / params.gait.max_feet_in_air as f32;
        self.body.position.y = c + rig.ride_height - bob;
        let up = Vec3::new(-a, 1.0, -b).normalize();
        let local = rotate_xz(Vec2::new(up.x, up.z), -self.body.yaw);
        self.body.roll = (-local.x).clamp(-1.0, 1.0).asin();
        self.body.pitch = local.y.atan2(up.y);
    }

    fn solve(&mut self, rig: &SpiderRig, params: &SpiderParams, feet: &[Vec3]) {
        let body = self.body;
        for ((leg, state), &foot) in rig.legs.iter().zip(&mut self.legs).zip(feet) {
            let local = solve_leg(leg, &params.ik, body.to_local(foot));
            state.pose = LegPose {
                hip: body.to_world(local.hip),
                knee: body.to_world(local.knee),
                ankle: body.to_world(local.ankle),
                foot: body.to_world(local.foot),
                reached: local.reached,
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotate_xz_matches_the_body_rotation() {
        let pose = BodyPose {
            position: Vec3::ZERO,
            yaw: 0.7,
            pitch: 0.0,
            roll: 0.0,
        };
        let v = Vec3::new(1.5, 0.0, -2.0);
        let world = pose.to_world(v);
        let flat = rotate_xz(Vec2::new(v.x, v.z), 0.7);
        assert!((Vec2::new(world.x, world.z) - flat).length() < 1e-5);
    }

    #[test]
    fn pitch_and_roll_raise_front_and_right() {
        let pose = BodyPose {
            position: Vec3::ZERO,
            yaw: 0.0,
            pitch: 0.2,
            roll: 0.3,
        };
        assert!(pose.to_world(Vec3::NEG_Z).y > 0.0);
        assert!(pose.to_world(Vec3::X).y > 0.0);
    }

    #[test]
    fn wrap_angle_stays_in_range() {
        for a in [-10.0_f32, -3.2, 0.0, 3.2, 10.0] {
            let w = wrap_angle(a);
            assert!((-std::f32::consts::PI..std::f32::consts::PI).contains(&w));
            let turns = ((w - a) / std::f32::consts::TAU).round();
            assert!((w - a - turns * std::f32::consts::TAU).abs() < 1e-4);
        }
    }
}
