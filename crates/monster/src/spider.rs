//! Seeded spider rig: body boxes, hips on the cephalothorax rim, three-segment legs and rest feet.

use crate::params::{IkParams, SpiderParams, knee_distance, rest_reach_ok};
use crate::rng::{BODY, LEGS, range_f32, stream};
use glam::{Vec2, Vec3};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

/// A body box in the body frame: centre and half extents, m.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodySegment {
    pub center: Vec3,
    pub half_extents: Vec3,
}

/// One leg in the body frame (+X right, +Y up, −Z forward; origin at the cephalothorax centre).
#[derive(Clone, Debug, PartialEq)]
pub struct LegRig {
    pub side: Side,
    /// Pair index, 0 at the front.
    pub pair: u32,
    /// Hip joint on the cephalothorax rim (y = 0).
    pub hip: Vec3,
    /// Outward direction of the leg's bend plane at rest, radians; yaw 0 points along −Z,
    /// direction `(−sin yaw, −cos yaw)` in `(x, z)`.
    pub rest_yaw: f32,
    /// Femur, tibia, tarsus, m.
    pub lengths: [f32; 3],
    /// Root half-thickness of each segment, m (linear taper from the femur root to zero at the foot).
    pub radii: [f32; 3],
    /// Rest foot, y = −ride_height.
    pub rest_foot: Vec3,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpiderRig {
    pub seed: u64,
    /// Body origin above the ground at rest, m.
    pub ride_height: f32,
    /// Cephalothorax, abdomen.
    pub body: [BodySegment; 2],
    /// Left pairs front→back, then right pairs front→back.
    pub legs: Vec<LegRig>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum RigError {
    /// A leg's rest pose cannot keep its trigger circle inside the shrunk reach band.
    Reach { leg: usize, detail: String },
}

impl fmt::Display for RigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RigError::Reach { leg, detail } => write!(f, "leg {leg}: {detail}"),
        }
    }
}

impl std::error::Error for RigError {}

/// Horizontal direction `(x, z)` of a yaw (yaw 0 → −Z).
pub fn yaw_dir(yaw: f32) -> Vec2 {
    Vec2::new(-yaw.sin(), -yaw.cos())
}

impl LegRig {
    /// Knee-limited hip→ankle distance band `[d_min, d_max]`, m.
    pub fn reach_band(&self, ik: &IkParams) -> (f32, f32) {
        let [l1, l2, _] = self.lengths;
        (
            knee_distance(l1, l2, ik.knee_min_deg.to_radians()),
            knee_distance(l1, l2, ik.knee_max_deg.to_radians()),
        )
    }

    /// Reach band with `margin · width` removed at both ends.
    pub fn shrunk_band(&self, ik: &IkParams, margin: f32) -> (f32, f32) {
        let (lo, hi) = self.reach_band(ik);
        let w = hi - lo;
        (lo + margin * w, hi - margin * w)
    }
}

impl SpiderRig {
    pub fn leg_count(&self) -> usize {
        self.legs.len()
    }

    /// Largest horizontal distance between two rest feet, m.
    pub fn leg_span(&self) -> f32 {
        let mut span = 0.0_f32;
        for a in &self.legs {
            for b in &self.legs {
                span = span.max(
                    Vec2::new(a.rest_foot.x - b.rest_foot.x, a.rest_foot.z - b.rest_foot.z)
                        .length(),
                );
            }
        }
        span
    }

    /// Body length from the cephalothorax front to the abdomen back, m.
    pub fn body_length(&self) -> f32 {
        let [ceph, abd] = self.body;
        (abd.center.z + abd.half_extents.z) - (ceph.center.z - ceph.half_extents.z)
    }
}

fn sample(rng: &mut impl rand_chacha::rand_core::Rng, (lo, hi): (f32, f32)) -> f32 {
    range_f32(rng, lo, hi)
}

/// Generates the rig. A pure function of `seed` and `params`; `params` must have passed
/// `SpiderParams::validate`, whose corner rule makes the per-leg reach check below a second line.
pub fn generate_spider(seed: u64, params: &SpiderParams) -> Result<SpiderRig, RigError> {
    let r = &params.rig;
    let mut body_rng = stream(seed, BODY, 0);
    let mut half = |s: &crate::params::SegmentRanges| {
        let length = sample(&mut body_rng, s.length);
        let width = sample(&mut body_rng, s.width);
        let height = sample(&mut body_rng, s.height);
        Vec3::new(width, height, length) * 0.5
    };
    let ceph_half = half(&r.cephalothorax);
    let abd_half = half(&r.abdomen);
    let gap = sample(&mut body_rng, r.abdomen_gap);
    let ride_height = sample(&mut body_rng, r.ride_height);
    let body = [
        BodySegment {
            center: Vec3::ZERO,
            half_extents: ceph_half,
        },
        BodySegment {
            center: Vec3::new(0.0, 0.0, ceph_half.z + gap + abd_half.z),
            half_extents: abd_half,
        },
    ];

    let n = r.legs_per_side;
    let mut legs = Vec::with_capacity(2 * n as usize);
    for (side_index, side) in [Side::Left, Side::Right].into_iter().enumerate() {
        for pair in 0..n {
            let index = side_index * n as usize + pair as usize;
            let mut rng = stream(seed, LEGS, index as u64);
            let jitter = 1.0 + range_f32(&mut rng, -r.leg_jitter, r.leg_jitter);
            let scale = r.pair_scale[pair as usize] * jitter;
            let lengths = [
                sample(&mut rng, r.femur) * scale,
                sample(&mut rng, r.tibia) * scale,
                sample(&mut rng, r.tarsus) * scale,
            ];
            let root = sample(&mut rng, r.leg_radius);
            let total: f32 = lengths.iter().sum();
            let radii = [
                root,
                root * (lengths[1] + lengths[2]) / total,
                root * lengths[2] / total,
            ];

            let t = pair as f32 / (n - 1) as f32;
            let theta = (r.hip_front_deg + (r.hip_back_deg - r.hip_front_deg) * t).to_radians();
            let sign = match side {
                Side::Left => -1.0,
                Side::Right => 1.0,
            };
            let hip = Vec3::new(
                sign * ceph_half.x * theta.sin(),
                0.0,
                -ceph_half.z * theta.cos(),
            );
            let rest_yaw = -sign * theta;
            let horizontal = rest_reach_ok(lengths, ride_height, r, &params.ik, &params.gait)
                .map_err(|detail| RigError::Reach { leg: index, detail })?;
            let dir = yaw_dir(rest_yaw);
            let rest_foot = Vec3::new(
                hip.x + dir.x * horizontal,
                -ride_height,
                hip.z + dir.y * horizontal,
            );
            legs.push(LegRig {
                side,
                pair,
                hip,
                rest_yaw,
                lengths,
                radii,
                rest_foot,
            });
        }
    }
    Ok(SpiderRig {
        seed,
        ride_height,
        body,
        legs,
    })
}
