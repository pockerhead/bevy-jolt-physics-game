//! Strict spider species parameters (`assets/monsters/spider.ron`). Lengths in metres, angles in degrees,
//! times in seconds. `(lo, hi)` pairs are seeded ranges sampled per rig or per leg.

use serde::Deserialize;

#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SpiderParams {
    pub rig: RigParams,
    pub ik: IkParams,
    pub gait: GaitParams,
}

/// Full sizes of a body segment box, m: `length` along Z, `width` along X, `height` along Y.
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SegmentRanges {
    pub length: (f32, f32),
    pub width: (f32, f32),
    pub height: (f32, f32),
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct RigParams {
    /// Leg pairs; the rig has `2 · legs_per_side` legs.
    pub legs_per_side: u32,
    pub cephalothorax: SegmentRanges,
    pub abdomen: SegmentRanges,
    /// Gap between the cephalothorax and the abdomen boxes along Z (the pedicel), m.
    pub abdomen_gap: (f32, f32),
    /// Body origin (hip plane) above the ground at rest, m.
    pub ride_height: (f32, f32),
    pub femur: (f32, f32),
    pub tibia: (f32, f32),
    pub tarsus: (f32, f32),
    /// Length multiplier per pair, front to back; `len == legs_per_side`.
    pub pair_scale: Vec<f32>,
    /// Per-leg length multiplier drawn from `1 ± leg_jitter`.
    pub leg_jitter: f32,
    /// Hip angle of the front pair, measured from forward (−Z) toward the side, degrees.
    pub hip_front_deg: f32,
    /// Hip angle of the back pair, degrees.
    pub hip_back_deg: f32,
    /// Rest hip→ankle distance as a fraction of the knee-limited reach band `[d_min, d_max]`.
    pub rest_reach: f32,
    /// Femur root half-thickness, m; the leg tapers linearly to zero at the foot.
    pub leg_radius: (f32, f32),
}

/// Knee interior angle limits, degrees.
#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct IkParams {
    pub knee_min_deg: f32,
    pub knee_max_deg: f32,
}

#[derive(Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GaitParams {
    /// Swing time of one step, s.
    pub step_duration_s: f32,
    /// Apex of the swing arc above the straight liftoff→landing line, m.
    pub step_height: f32,
    /// Most feet off the ground at once.
    pub max_feet_in_air: u32,
    /// A planted foot farther than this from its home (horizontal) asks to step, m.
    pub step_trigger: f32,
    /// Body drop at a full swing budget, m (scaled by `in_air / max_feet_in_air`).
    pub body_bob: f32,
    /// Body yaw rate limit, degrees per second.
    pub turn_rate_deg_s: f32,
    /// Fraction of the reach band width kept free at both ends for planted feet.
    pub reach_margin: f32,
}

fn positive(name: &str, value: f32) -> Result<(), String> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(format!("{name} must be finite and positive"))
    }
}

fn range(name: &str, (lo, hi): (f32, f32)) -> Result<(), String> {
    positive(name, lo)?;
    positive(name, hi)?;
    if lo <= hi {
        Ok(())
    } else {
        Err(format!("{name} must satisfy lo <= hi"))
    }
}

fn segment(name: &str, s: &SegmentRanges) -> Result<(), String> {
    range(&format!("{name}.length"), s.length)?;
    range(&format!("{name}.width"), s.width)?;
    range(&format!("{name}.height"), s.height)
}

/// Hip→ankle distance at knee interior angle `knee_rad` for segments `l1`, `l2` (law of cosines).
pub(crate) fn knee_distance(l1: f32, l2: f32, knee_rad: f32) -> f32 {
    (l1 * l1 + l2 * l2 - 2.0 * l1 * l2 * knee_rad.cos())
        .max(0.0)
        .sqrt()
}

/// Whether every point of the `trigger` circle around a rest foot keeps the ankle inside the reach band
/// shrunk by `margin`. Returns the rest horizontal hip→foot distance on success.
pub(crate) fn rest_reach_ok(
    lengths: [f32; 3],
    ride_height: f32,
    rig: &RigParams,
    ik: &IkParams,
    gait: &GaitParams,
) -> Result<f32, String> {
    let [l1, l2, l3] = lengths;
    let d_min = knee_distance(l1, l2, ik.knee_min_deg.to_radians());
    let d_max = knee_distance(l1, l2, ik.knee_max_deg.to_radians());
    let width = d_max - d_min;
    let (lo, hi) = (
        d_min + gait.reach_margin * width,
        d_max - gait.reach_margin * width,
    );
    let drop = ride_height - l3;
    let d_rest = d_min + rig.rest_reach * width;
    if d_rest <= drop.abs() {
        return Err(format!(
            "rest hip→ankle distance {d_rest:.3} m does not exceed the hip→ankle drop {drop:.3} m"
        ));
    }
    let horizontal = (d_rest * d_rest - drop * drop).sqrt();
    let near = (horizontal - gait.step_trigger).max(0.0).hypot(drop);
    let far = (horizontal + gait.step_trigger).hypot(drop);
    if near < lo || far > hi {
        return Err(format!(
            "trigger circle reaches [{near:.3}, {far:.3}] m, outside the shrunk band [{lo:.3}, {hi:.3}] m"
        ));
    }
    Ok(horizontal)
}

impl SpiderParams {
    /// Checks every rule; the error names the field path.
    pub fn validate(&self) -> Result<(), String> {
        let r = &self.rig;
        if !(3..=8).contains(&r.legs_per_side) {
            return Err("rig.legs_per_side must be in [3, 8]".into());
        }
        segment("rig.cephalothorax", &r.cephalothorax)?;
        segment("rig.abdomen", &r.abdomen)?;
        range("rig.abdomen_gap", r.abdomen_gap)?;
        range("rig.ride_height", r.ride_height)?;
        range("rig.femur", r.femur)?;
        range("rig.tibia", r.tibia)?;
        range("rig.tarsus", r.tarsus)?;
        range("rig.leg_radius", r.leg_radius)?;
        if r.pair_scale.len() != r.legs_per_side as usize {
            return Err("rig.pair_scale must have legs_per_side entries".into());
        }
        for (i, &s) in r.pair_scale.iter().enumerate() {
            positive(&format!("rig.pair_scale[{i}]"), s)?;
        }
        if !(r.leg_jitter.is_finite() && (0.0..0.5).contains(&r.leg_jitter)) {
            return Err("rig.leg_jitter must be in [0, 0.5)".into());
        }
        if !(r.hip_front_deg.is_finite()
            && r.hip_back_deg.is_finite()
            && 0.0 < r.hip_front_deg
            && r.hip_front_deg < r.hip_back_deg
            && r.hip_back_deg < 180.0)
        {
            return Err(
                "rig.hip_front_deg / rig.hip_back_deg must satisfy 0 < front < back < 180".into(),
            );
        }
        if !(r.rest_reach.is_finite() && 0.0 < r.rest_reach && r.rest_reach < 1.0) {
            return Err("rig.rest_reach must be in (0, 1)".into());
        }

        let ik = &self.ik;
        if !(ik.knee_min_deg.is_finite()
            && ik.knee_max_deg.is_finite()
            && 0.0 < ik.knee_min_deg
            && ik.knee_min_deg < ik.knee_max_deg
            && ik.knee_max_deg < 180.0)
        {
            return Err(
                "ik.knee_min_deg / ik.knee_max_deg must satisfy 0 < min < max < 180".into(),
            );
        }

        let g = &self.gait;
        positive("gait.step_duration_s", g.step_duration_s)?;
        positive("gait.step_height", g.step_height)?;
        positive("gait.step_trigger", g.step_trigger)?;
        positive("gait.turn_rate_deg_s", g.turn_rate_deg_s)?;
        if !(1..=r.legs_per_side).contains(&g.max_feet_in_air) {
            return Err("gait.max_feet_in_air must be in [1, rig.legs_per_side]".into());
        }
        if !(g.body_bob.is_finite() && 0.0 <= g.body_bob && g.body_bob < r.ride_height.0 / 4.0) {
            return Err("gait.body_bob must be in [0, rig.ride_height.0 / 4)".into());
        }
        if !(g.reach_margin.is_finite() && (0.0..0.5).contains(&g.reach_margin)) {
            return Err("gait.reach_margin must be in [0, 0.5)".into());
        }
        self.validate_reach_corners()
    }

    /// Seed-independent reach rule: every corner of the length, scale and ride-height ranges keeps the
    /// trigger circle around the rest foot inside the shrunk reach band.
    fn validate_reach_corners(&self) -> Result<(), String> {
        let r = &self.rig;
        let scale_min = r.pair_scale.iter().copied().fold(f32::INFINITY, f32::min);
        let scale_max = r.pair_scale.iter().copied().fold(0.0, f32::max);
        let scales = [
            scale_min * (1.0 - r.leg_jitter),
            scale_max * (1.0 + r.leg_jitter),
        ];
        let pick = |(lo, hi): (f32, f32), bit: u32| if bit == 0 { lo } else { hi };
        for corner in 0..32_u32 {
            let s = scales[(corner & 1) as usize];
            let lengths = [
                pick(r.femur, (corner >> 1) & 1) * s,
                pick(r.tibia, (corner >> 2) & 1) * s,
                pick(r.tarsus, (corner >> 3) & 1) * s,
            ];
            let ride = pick(r.ride_height, (corner >> 4) & 1);
            rest_reach_ok(lengths, ride, r, &self.ik, &self.gait).map_err(|e| {
                format!(
                    "rig.rest_reach / gait.step_trigger: at lengths {lengths:?} m, ride height {ride} m: {e}"
                )
            })?;
        }
        Ok(())
    }

    /// Top body speed the swing budget can sustain, m/s: with `k = min(max_feet_in_air, legs / 2)`,
    /// `v_cap = 2 · step_trigger · k / (step_duration_s · (legs − k))` (air fraction per leg
    /// `dur / (dur + 2 · trigger / v)` times legs ≤ k). Necessary, not sufficient: deferrals lengthen
    /// stance, so the reach guard may engage below it. A sanity bound for drivers, not a law.
    pub fn capacity_speed(&self) -> f32 {
        let legs = 2 * self.rig.legs_per_side;
        let k = self.gait.max_feet_in_air.min(legs / 2);
        2.0 * self.gait.step_trigger * k as f32 / (self.gait.step_duration_s * (legs - k) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shipped_text() -> String {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/monsters/spider.ron"
        );
        std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"))
    }

    fn shipped() -> SpiderParams {
        let params: SpiderParams =
            ron::from_str(&shipped_text()).expect("shipped spider.ron parses");
        params.validate().expect("shipped spider.ron validates");
        params
    }

    #[test]
    fn shipped_capacity_speed() {
        assert!((shipped().capacity_speed() - 50.0 / 7.0).abs() < 1e-4);
    }

    #[test]
    fn validate_rejects_bad_params() {
        type Mutation = (&'static str, fn(&mut SpiderParams));
        let cases: &[Mutation] = &[
            ("rig.legs_per_side", |p| p.rig.legs_per_side = 2),
            ("rig.legs_per_side", |p| p.rig.legs_per_side = 9),
            ("rig.cephalothorax.length", |p| {
                p.rig.cephalothorax.length = (0.0, 1.0)
            }),
            ("rig.cephalothorax.width", |p| {
                p.rig.cephalothorax.width = (3.0, 2.0)
            }),
            ("rig.abdomen.height", |p| {
                p.rig.abdomen.height = (f32::NAN, 1.0)
            }),
            ("rig.abdomen_gap", |p| p.rig.abdomen_gap = (-1.0, 1.0)),
            ("rig.ride_height", |p| p.rig.ride_height = (7.0, 6.0)),
            ("rig.femur", |p| p.rig.femur = (0.0, 8.0)),
            ("rig.tibia", |p| p.rig.tibia = (9.0, f32::INFINITY)),
            ("rig.tarsus", |p| p.rig.tarsus = (-2.0, 3.0)),
            ("rig.leg_radius", |p| p.rig.leg_radius = (0.3, 0.2)),
            ("rig.pair_scale", |p| {
                p.rig.pair_scale.pop();
            }),
            ("rig.pair_scale[1]", |p| p.rig.pair_scale[1] = 0.0),
            ("rig.leg_jitter", |p| p.rig.leg_jitter = 0.5),
            ("rig.hip_front_deg", |p| {
                p.rig.hip_front_deg = p.rig.hip_back_deg
            }),
            ("rig.hip_back_deg", |p| p.rig.hip_back_deg = 180.0),
            ("rig.rest_reach", |p| p.rig.rest_reach = 1.0),
            ("ik.knee_min_deg", |p| p.ik.knee_min_deg = 0.0),
            ("ik.knee_max_deg", |p| p.ik.knee_max_deg = 180.0),
            ("gait.step_duration_s", |p| p.gait.step_duration_s = 0.0),
            ("gait.step_height", |p| p.gait.step_height = -1.0),
            ("gait.step_trigger", |p| p.gait.step_trigger = f32::NAN),
            ("gait.turn_rate_deg_s", |p| p.gait.turn_rate_deg_s = 0.0),
            ("gait.max_feet_in_air", |p| p.gait.max_feet_in_air = 0),
            ("gait.max_feet_in_air", |p| p.gait.max_feet_in_air = 5),
            ("gait.body_bob", |p| {
                p.gait.body_bob = p.rig.ride_height.0 / 4.0
            }),
            ("gait.reach_margin", |p| p.gait.reach_margin = 0.5),
            ("gait.step_trigger", |p| p.gait.step_trigger = 6.0),
            ("rig.rest_reach", |p| p.rig.rest_reach = 0.97),
        ];
        let base = shipped();
        for (field, mutate) in cases {
            let mut p = base.clone();
            mutate(&mut p);
            let err = p.validate().expect_err(field);
            assert!(
                err.contains(field),
                "expected an error naming {field}, got {err:?}"
            );
        }
    }

    #[test]
    fn unknown_keys_rejected_in_every_section() {
        let text = shipped_text();
        let injections = [
            ("(\n    rig:", "(\n    bogus: 1.0,\n    rig:"),
            ("rig: (", "rig: (bogus: 1.0, "),
            ("cephalothorax: (", "cephalothorax: (bogus: 1.0, "),
            ("abdomen: (", "abdomen: (bogus: 1.0, "),
            ("ik: (", "ik: (bogus: 1.0, "),
            ("gait: (", "gait: (bogus: 1.0, "),
        ];
        for (anchor, replacement) in injections {
            assert!(
                text.contains(anchor),
                "GATE BROKEN: spider.ron lacks {anchor:?}"
            );
            let bad = text.replacen(anchor, replacement, 1);
            let err = ron::from_str::<SpiderParams>(&bad)
                .expect_err(anchor)
                .to_string();
            assert!(err.contains("bogus"), "{anchor}: {err}");
        }
    }
}
