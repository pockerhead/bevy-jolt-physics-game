//! Analytic leg IK: hip yaw, planar two-bone femur/tibia, vertical tarsus.
//!
//! Chosen over FABRIK: closed form, no iteration count or tolerance, a pure function of its inputs,
//! joint limits without projection passes. A spider leg bends in one vertical plane, so the bend plane
//! is the vertical plane through the hip at the target's yaw: no cross product, no pole degeneracy.
//! Reach band `[|l1 − l2|, l1 + l2]` narrowed by the knee limits (Ryan Juckett, "Analytic Two-Bone IK
//! in 2D"); the distance is clamped to the band (Godot `SkeletonModification2DTwoBoneIK`), the knee
//! cosine is clamped to [-1, 1] and the sine comes from `sqrt(max(0, 1 - cos²))`, so no `acos` is
//! taken.

use crate::params::IkParams;
use crate::spider::{LegRig, yaw_dir};
use glam::{Vec2, Vec3};

/// Below this length a direction is undefined and the leg's rest direction is used, m (numeric law).
pub const EPS_LEN: f32 = 1e-6;
/// Hip→ankle distance error still counted as reaching the target, m (numeric law).
pub const REACH_EPS: f32 = 1e-4;

/// Solved joints in the frame of the target (body-local from `solve_leg`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LegPose {
    pub hip: Vec3,
    pub knee: Vec3,
    pub ankle: Vec3,
    pub foot: Vec3,
    /// The foot is on the target (the hip→ankle distance was inside the knee-limited band).
    pub reached: bool,
}

/// Solves one leg for a foot target in body-local coordinates.
///
/// 1. `ankle_target = foot + Y · l3` (the tarsus hangs straight down in the body frame).
/// 2. Yaw from the horizontal hip→ankle_target direction, the rest yaw below `EPS_LEN`.
/// 3. Hip→ankle distance clamped to the knee-limited band; `reached` when the clamp moved it by at most
///    `REACH_EPS`. The knee limit `knee_max < 180°` makes full stretch a limit, not a singularity.
/// 4. Hip angle by the law of cosines (cosine clamped to [−1, 1]), knee on the up side of the
///    hip→ankle line (outward when the line is vertical).
pub fn solve_leg(leg: &LegRig, limits: &IkParams, target_foot_local: Vec3) -> LegPose {
    let [l1, l2, l3] = leg.lengths;
    let hip = leg.hip;
    let to = target_foot_local + Vec3::Y * l3 - hip;
    let horizontal = Vec2::new(to.x, to.z);
    let h_len = horizontal.length();
    let u = if h_len > EPS_LEN {
        horizontal / h_len
    } else {
        yaw_dir(leg.rest_yaw)
    };
    let u3 = Vec3::new(u.x, 0.0, u.y);
    let d = to.length();
    let dir = if d > EPS_LEN { to / d } else { u3 };
    let (d_min, d_max) = leg.reach_band(limits);
    let d_c = d.clamp(d_min, d_max);
    let reached = (d - d_c).abs() <= REACH_EPS;

    // In-plane perpendicular to `dir` toward up (toward `u3` when `dir` points straight down).
    let perp_raw = u3 * -dir.y + Vec3::Y * dir.dot(u3);
    let perp = (perp_raw - dir * perp_raw.dot(dir)).normalize_or(u3);
    let cos_a = ((l1 * l1 + d_c * d_c - l2 * l2) / (2.0 * l1 * d_c)).clamp(-1.0, 1.0);
    let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
    let knee = hip + (dir * cos_a + perp * sin_a) * l1;
    let ankle = hip + dir * d_c;
    LegPose {
        hip,
        knee,
        ankle,
        foot: ankle - Vec3::Y * l3,
        reached,
    }
}
