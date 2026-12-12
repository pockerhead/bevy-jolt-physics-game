#![allow(dead_code)]

use monster::{
    BodyCommand, Gait, GroundProbe, LoopPath, PathFollower, Phase, SpiderParams, Vec2, Vec3,
    generate_spider, neighbours, yaw_of,
};

pub const SEEDS: [u64; 4] = [1, 2, 7, 42];
pub const SWEEP: std::ops::Range<u64> = 0..64;
pub const LAW_DT: f32 = 1.0 / 64.0;

pub fn shipped_params() -> SpiderParams {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../assets/monsters/spider.ron"
    );
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {path}: {e}"));
    let params: SpiderParams =
        ron::from_str(&text).unwrap_or_else(|e| panic!("GATE BROKEN: cannot parse {path}: {e}"));
    params
        .validate()
        .unwrap_or_else(|e| panic!("GATE BROKEN: {path} fails validate: {e}"));
    params
}

/// Shipped params with only `max_feet_in_air` changed.
pub fn variant(budget: u32) -> SpiderParams {
    let shipped = shipped_params();
    let mut params = shipped.clone();
    params.gait.max_feet_in_air = budget;
    params
        .validate()
        .unwrap_or_else(|e| panic!("GATE BROKEN: budget {budget} variant fails validate: {e}"));
    let mut back = params.clone();
    back.gait.max_feet_in_air = shipped.gait.max_feet_in_air;
    assert_eq!(
        back, shipped,
        "GATE BROKEN: variant differs in more than max_feet_in_air"
    );
    params
}

/// Seeds `SEEDS` then `SWEEP` without repeats.
pub fn all_seeds() -> Vec<u64> {
    let mut seeds = SEEDS.to_vec();
    seeds.extend(SWEEP.filter(|s| !SEEDS.contains(s)));
    seeds
}

/// 16-gon of radius 30 m around (0, −50), first point (30, −50): the shipped walk path of the game
/// (`assets/game/spider_walk.ron`), rebuilt here because this crate never reads game files.
pub fn corpus_loop() -> LoopPath {
    let points: Vec<Vec2> = (0..16)
        .map(|k| {
            let a = k as f32 * std::f32::consts::TAU / 16.0;
            Vec2::new(30.0 * a.cos(), -50.0 + 30.0 * a.sin())
        })
        .collect();
    LoopPath::new(&points, true).expect("corpus loop")
}

/// 400 m straight line along +X.
pub fn straight() -> LoopPath {
    LoopPath::new(&[Vec2::new(-200.0, 10.0), Vec2::new(200.0, 10.0)], false).expect("straight")
}

/// Ten 40 m segments alternating ±30° from +X: 60° corners, 400 m.
pub fn zigzag() -> LoopPath {
    let mut points = vec![Vec2::new(-180.0, -20.0)];
    for k in 0..10 {
        let a = if k % 2 == 0 { 30.0_f32 } else { -30.0 }.to_radians();
        let last = *points.last().unwrap();
        points.push(last + Vec2::new(a.cos(), a.sin()) * 40.0);
    }
    LoopPath::new(&points, false).expect("zigzag")
}

pub fn paths() -> [(&'static str, LoopPath); 3] {
    [
        ("loop", corpus_loop()),
        ("straight", straight()),
        ("zigzag", zigzag()),
    ]
}

/// Ground tilted by `slope_deg` along the horizontal unit direction `dir`.
pub struct TiltedPlane {
    pub dir: Vec2,
    pub slope_deg: f32,
}

impl TiltedPlane {
    pub fn normal(&self) -> Vec3 {
        let k = self.slope_deg.to_radians().tan();
        Vec3::new(-k * self.dir.x, 1.0, -k * self.dir.y).normalize()
    }
}

impl GroundProbe for TiltedPlane {
    fn height_at(&self, xz: Vec2) -> f32 {
        self.slope_deg.to_radians().tan() * self.dir.dot(xz)
    }
}

/// Per-walk observations, taken by the harness from the gait state after every tick (not from the
/// controller's own counters, except where a field says so).
#[derive(Clone, Debug)]
pub struct WalkSummary {
    pub variant: String,
    pub seed: u64,
    pub speed: f32,
    pub path: &'static str,
    pub max_feet_in_air: u32,
    pub ticks: usize,
    /// Largest `swinging_count()` seen.
    pub max_in_air: usize,
    /// Ticks where `TickReport.swinging` disagreed with `swinging_count()`.
    pub report_mismatch: usize,
    /// Ticks with two neighbours both in swing.
    pub neighbour_violations: usize,
    /// Largest distance of a planted solved foot from its touchdown position, m.
    pub worst_slip: f32,
    /// Planted-leg ticks whose IK did not reach the target.
    pub unreached_planted: usize,
    /// Body height above the ground under the body, min and max over the walk, m.
    pub height_min: f32,
    pub height_max: f32,
    pub ride_height: f32,
    pub body_bob: f32,
    /// Sum of per-tick body xz displacements from the recorded poses, m.
    pub distance: f64,
    /// `speed · ticks · dt`, m.
    pub expected_distance: f64,
    /// Largest |x| or |z| of the body over the walk, m (sets the f32 rounding allowance of the distance).
    pub max_coord: f32,
    pub guard_ticks: usize,
    /// Controller counters (used only for the "law was contested" guards).
    pub deferred_budget: u64,
    pub deferred_neighbour: u64,
    pub steps: u64,
    /// Ticks where any joint or the body pose changed bits.
    pub moving_ticks: usize,
    pub nonfinite: usize,
}

impl WalkSummary {
    pub fn distance_ratio(&self) -> f64 {
        if self.expected_distance > 0.0 {
            self.distance / self.expected_distance
        } else {
            1.0
        }
    }

    /// f32 rounding allowance of the summed distance, m: per tick the command (a difference of two path
    /// points) and the position update each round by at most one ulp per component, so a tick's measured
    /// step is off by at most `2 · √2 · ulp(max_coord) ≤ 3 · ε · max_coord`. Systematic, not random: within
    /// a binade the position grid is fixed, so the same increment rounds the same way every tick.
    pub fn rounding_allowance(&self) -> f64 {
        3.0 * f64::from(f32::EPSILON) * f64::from(self.max_coord) * self.ticks as f64
    }

    pub fn line(&self) -> String {
        format!(
            "GAIT variant={} seed={} speed={:.3} path={} max_in_air={}/{} worst_slip_m={:.2e} height_band_m=[{:.4},{:.4}] distance_ratio={:.6} deferred_budget={} deferred_neighbour={} steps={} guard_ticks={}",
            self.variant,
            self.seed,
            self.speed,
            self.path,
            self.max_in_air,
            self.max_feet_in_air,
            self.worst_slip,
            self.height_min,
            self.height_max,
            self.distance_ratio(),
            self.deferred_budget,
            self.deferred_neighbour,
            self.steps,
            self.guard_ticks
        )
    }
}

fn joints_bits(gait: &Gait) -> Vec<u32> {
    let b = gait.body;
    let mut bits = vec![
        b.position.x.to_bits(),
        b.position.y.to_bits(),
        b.position.z.to_bits(),
        b.yaw.to_bits(),
        b.pitch.to_bits(),
        b.roll.to_bits(),
    ];
    for leg in &gait.legs {
        for p in [leg.pose.hip, leg.pose.knee, leg.pose.ankle, leg.pose.foot] {
            bits.extend([p.x.to_bits(), p.y.to_bits(), p.z.to_bits()]);
        }
    }
    bits
}

/// Walks `path` at `speed` for `secs` with the open-loop path command, observing every tick.
/// `hook` sees the gait after each tick (tick index from 1).
#[allow(clippy::too_many_arguments)]
pub fn walk_with(
    variant: &str,
    params: &SpiderParams,
    seed: u64,
    path_name: &'static str,
    path: &LoopPath,
    speed: f32,
    secs: f32,
    probe: &impl GroundProbe,
    hook: &mut dyn FnMut(usize, &Gait),
) -> WalkSummary {
    let rig =
        generate_spider(seed, params).unwrap_or_else(|e| panic!("GATE BROKEN: seed {seed}: {e}"));
    let mut gait = Gait::new(
        &rig,
        params,
        path.point_at(0.0),
        yaw_of(path.tangent_at(0.0)),
        probe,
    );
    let mut follower = PathFollower::default();
    let ticks = (secs / LAW_DT).round() as usize;
    let mut summary = WalkSummary {
        variant: variant.to_string(),
        seed,
        speed,
        path: path_name,
        max_feet_in_air: params.gait.max_feet_in_air,
        ticks,
        max_in_air: 0,
        report_mismatch: 0,
        neighbour_violations: 0,
        worst_slip: 0.0,
        unreached_planted: 0,
        height_min: f32::INFINITY,
        height_max: f32::NEG_INFINITY,
        ride_height: rig.ride_height,
        body_bob: params.gait.body_bob,
        distance: 0.0,
        expected_distance: f64::from(speed) * ticks as f64 * f64::from(LAW_DT),
        max_coord: 0.0,
        guard_ticks: 0,
        deferred_budget: 0,
        deferred_neighbour: 0,
        steps: 0,
        moving_ticks: 0,
        nonfinite: 0,
    };
    let mut anchors: Vec<Option<Vec3>> = gait.legs.iter().map(|l| Some(l.pose.foot)).collect();
    let mut previous_bits = joints_bits(&gait);
    for tick in 1..=ticks {
        let before = gait.body.position;
        let (delta_xz, yaw) = follower.command(path, speed, LAW_DT);
        let report = gait.tick(&rig, params, BodyCommand { delta_xz, yaw }, LAW_DT, probe);
        follower.advance(report.accepted, speed, LAW_DT);
        let after = gait.body.position;

        let swinging: Vec<bool> = gait
            .legs
            .iter()
            .map(|l| matches!(l.phase, Phase::Swing { .. }))
            .collect();
        let in_air = swinging.iter().filter(|&&s| s).count();
        assert_eq!(
            in_air,
            gait.swinging_count(),
            "GATE BROKEN: swinging_count disagrees with phases"
        );
        summary.max_in_air = summary.max_in_air.max(in_air);
        summary.report_mismatch += usize::from(report.swinging != in_air);
        let violation =
            (0..swinging.len()).any(|i| swinging[i] && neighbours(&rig, i).any(|j| swinging[j]));
        summary.neighbour_violations += usize::from(violation);

        for (i, leg) in gait.legs.iter().enumerate() {
            match leg.phase {
                Phase::Planted { .. } => {
                    match anchors[i] {
                        None => anchors[i] = Some(leg.pose.foot),
                        Some(anchor) => {
                            summary.worst_slip =
                                summary.worst_slip.max(leg.pose.foot.distance(anchor));
                        }
                    }
                    summary.unreached_planted += usize::from(!leg.pose.reached);
                }
                Phase::Swing { .. } => anchors[i] = None,
            }
        }

        let ground = probe.height_at(Vec2::new(after.x, after.z));
        let height = after.y - ground;
        summary.height_min = summary.height_min.min(height);
        summary.height_max = summary.height_max.max(height);
        summary.distance += f64::from(Vec2::new(after.x - before.x, after.z - before.z).length());
        summary.max_coord = summary.max_coord.max(after.x.abs()).max(after.z.abs());
        summary.guard_ticks += usize::from(report.guard_engaged);
        summary.deferred_budget += u64::from(report.deferred_budget);
        summary.deferred_neighbour += u64::from(report.deferred_neighbour);
        summary.steps += u64::from(report.steps_started);

        let bits = joints_bits(&gait);
        summary.nonfinite += usize::from(bits.iter().any(|&b| !f32::from_bits(b).is_finite()));
        summary.moving_ticks += usize::from(bits != previous_bits);
        previous_bits = bits;
        hook(tick, &gait);
    }
    summary
}

#[allow(clippy::too_many_arguments)]
pub fn walk(
    variant: &str,
    params: &SpiderParams,
    seed: u64,
    path_name: &'static str,
    path: &LoopPath,
    speed: f32,
    secs: f32,
    probe: &impl GroundProbe,
) -> WalkSummary {
    walk_with(
        variant,
        params,
        seed,
        path_name,
        path,
        speed,
        secs,
        probe,
        &mut |_, _| {},
    )
}
