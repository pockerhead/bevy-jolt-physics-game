//! `assets/game/vfx.ron` (strict) and the `--vfx` / `--perf-view` arguments.

use crate::config::{Point, Rgb, color, finite, finite_point, positive};
use bevy::prelude::Resource;
use serde::Deserialize;
use std::collections::BTreeSet;

/// `(lo, hi)`, `lo <= hi`.
pub type Range = (f32, f32);
/// Particles per activation `(lo, hi)`, `lo <= hi`.
pub type Counts = (u32, u32);

/// Sanity bound of one class's particle buffers, `emitters * capacity`: every emitter allocates
/// its full capacity on the GPU (a 1024-particle dust emitter is ~0.1 MB), so 2^18 particles per
/// class stays far below the budgets of the target GPUs.
pub const MAX_CLASS_PARTICLES: u32 = 1 << 18;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VfxConfig {
    pub dust: DustConfig,
    pub chips: ClassConfig,
    pub shards: ShardsConfig,
    pub pool: PoolConfig,
    /// How each cue kind drives the classes.
    pub kinds: KindScales,
    /// Chips and shards below this world height (m, `< 0`) are removed.
    pub kill_below: f32,
    pub measure: MeasureConfig,
}

/// The pool and particle ranges of one effect class. Per particle: `lifetime` (s), `size` (m,
/// times the activation's scale), `spread` (m/s, isotropic) and the colour (sRGB, mixed between
/// `colours.0` and `colours.1`) are drawn at random; `speed` (m/s, along the cue direction) is
/// picked by the cue's intensity (a Fragment cue brings its own launch speed). `drag` is linear
/// (1/s). `live_budget` (`capacity..=emitters * capacity`) caps the class's particles in flight (an
/// estimate: each activation counts until its mean lifetime has passed); an activation that would
/// pass it is dropped.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClassConfig {
    pub emitters: u32,
    pub capacity: u32,
    pub live_budget: u32,
    pub lifetime: Range,
    pub size: Range,
    pub speed: Range,
    pub spread: Range,
    pub drag: f32,
    pub colours: (Rgb, Rgb),
}

/// Dust: billboards that rise (`rise`, m/s^2), grow to `grow` times their size by the end of
/// their life, fade in over the first `fade_in` of their life to `alpha` and out to 0. Each is a
/// disc whose alpha falls to 0 over the outer `softness` of its radius (0 a hard edge, 1 from the
/// centre).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DustConfig {
    pub particles: ClassConfig,
    pub rise: f32,
    pub grow: f32,
    pub alpha: f32,
    pub fade_in: f32,
    pub softness: f32,
}

/// How the driver packs activations onto the pools. An activation without a free emitter merges
/// into the nearest burst kept the same frame within `merge_m` (m, `> 0`). An emitter stays
/// visible (simulated and drawn) until `idle_margin_s` (s, at least the longest windowed frame:
/// `VfxConfig::validate_frame`) after its class's longest lifetime has passed since its last
/// activation, then it is hidden and costs no simulation.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoolConfig {
    pub merge_m: f32,
    pub idle_margin_s: f32,
}

/// Glass shards: their colour is multiplied by `glint` (`>= 1`, HDR) so bloom catches them.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShardsConfig {
    pub particles: ClassConfig,
    pub glint: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KindScales {
    pub breaks: KindScale,
    pub fragments: KindScale,
    pub separations: KindScale,
    pub splits: KindScale,
    pub landings: KindScale,
    pub impacts: KindScale,
}

/// A cue's intensity is `log10(m / min) / log10(full / min)` clamped to `[0, 1]` (m in the kind's
/// unit, `0 < min < full`); it picks the size scale in `scale` and the particle counts of each
/// class in `dust`, `chips`, `shards` (Glass cues fire shards and no chips, the others chips and
/// no shards).
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KindScale {
    pub min: f32,
    pub full: f32,
    pub scale: Range,
    pub dust: Counts,
    pub chips: Counts,
    pub shards: Counts,
}

/// The GPU measurement (`--perf-frames`): the window's physical size and the named views.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeasureConfig {
    pub window: (u32, u32),
    pub views: Vec<PerfView>,
}

/// A fixed camera view: `eye` is an offset (m, world axes) from the perf collapse building's
/// footprint centre on the ground; the camera looks at the centre of the building's box (`Toward`)
/// or the opposite way (`Away`).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerfView {
    pub name: String,
    pub eye: Point,
    pub target: ViewTarget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub enum ViewTarget {
    Toward,
    Away,
}

fn range(field: &str, (lo, hi): Range, positive_lo: bool) -> Result<(), String> {
    let lo = finite(&format!("{field}.lo"), lo)?;
    let hi = finite(&format!("{field}.hi"), hi)?;
    if positive_lo && lo <= 0.0 {
        return Err(format!("{field}.lo must be > 0, got {lo}"));
    }
    if lo < 0.0 {
        return Err(format!("{field}.lo must be >= 0, got {lo}"));
    }
    if lo > hi {
        return Err(format!("{field}: lo must be <= hi, got {lo} > {hi}"));
    }
    Ok(())
}

fn counts(field: &str, (lo, hi): Counts, capacity: u32) -> Result<(), String> {
    if lo > hi {
        return Err(format!("{field}: lo must be <= hi, got {lo} > {hi}"));
    }
    if hi > capacity {
        return Err(format!(
            "{field}.hi must be <= the class capacity {capacity}, got {hi}"
        ));
    }
    Ok(())
}

impl ClassConfig {
    fn validate(&self, name: &str) -> Result<(), String> {
        if self.emitters < 1 {
            return Err(format!("{name}.emitters must be >= 1, got 0"));
        }
        if self.capacity < 1 {
            return Err(format!("{name}.capacity must be >= 1, got 0"));
        }
        let total = u64::from(self.emitters) * u64::from(self.capacity);
        if total > u64::from(MAX_CLASS_PARTICLES) {
            return Err(format!(
                "{name}: emitters * capacity must be <= {MAX_CLASS_PARTICLES}, got {total}"
            ));
        }
        // At least one full emitter, so any single activation fits an empty budget.
        if self.live_budget < self.capacity || u64::from(self.live_budget) > total {
            return Err(format!(
                "{name}.live_budget must be in [capacity {}, emitters * capacity {total}], got {}",
                self.capacity, self.live_budget
            ));
        }
        range(&format!("{name}.lifetime"), self.lifetime, true)?;
        range(&format!("{name}.size"), self.size, true)?;
        range(&format!("{name}.speed"), self.speed, false)?;
        range(&format!("{name}.spread"), self.spread, false)?;
        let drag = finite(&format!("{name}.drag"), self.drag)?;
        if drag < 0.0 {
            return Err(format!("{name}.drag must be >= 0, got {drag}"));
        }
        color(&format!("{name}.colours.0"), self.colours.0)?;
        color(&format!("{name}.colours.1"), self.colours.1)
    }
}

impl KindScale {
    fn validate(&self, name: &str, config: &VfxConfig) -> Result<(), String> {
        let min = finite(&format!("kinds.{name}.min"), self.min)?;
        let full = finite(&format!("kinds.{name}.full"), self.full)?;
        if !(0.0 < min && min < full) {
            return Err(format!(
                "kinds.{name}: 0 < min < full must hold, got min {min}, full {full}"
            ));
        }
        range(&format!("kinds.{name}.scale"), self.scale, true)?;
        counts(
            &format!("kinds.{name}.dust"),
            self.dust,
            config.dust.particles.capacity,
        )?;
        counts(
            &format!("kinds.{name}.chips"),
            self.chips,
            config.chips.capacity,
        )?;
        counts(
            &format!("kinds.{name}.shards"),
            self.shards,
            config.shards.particles.capacity,
        )
    }
}

impl KindScales {
    pub fn all(&self) -> [(&'static str, &KindScale); 6] {
        [
            ("breaks", &self.breaks),
            ("fragments", &self.fragments),
            ("separations", &self.separations),
            ("splits", &self.splits),
            ("landings", &self.landings),
            ("impacts", &self.impacts),
        ]
    }
}

impl VfxConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.dust.particles.validate("dust.particles")?;
        self.chips.validate("chips")?;
        self.shards.particles.validate("shards.particles")?;
        let d = &self.dust;
        finite("dust.rise", d.rise)?;
        positive("dust.grow", d.grow)?;
        let alpha = finite("dust.alpha", d.alpha)?;
        if !(0.0 < alpha && alpha <= 1.0) {
            return Err(format!("dust.alpha must be in (0, 1], got {alpha}"));
        }
        let fade_in = finite("dust.fade_in", d.fade_in)?;
        if !(0.0 < fade_in && fade_in < 1.0) {
            return Err(format!("dust.fade_in must be in (0, 1), got {fade_in}"));
        }
        let softness = finite("dust.softness", d.softness)?;
        if !(0.0..=1.0).contains(&softness) {
            return Err(format!("dust.softness must be in [0, 1], got {softness}"));
        }
        let merge_m = finite("pool.merge_m", self.pool.merge_m)?;
        if merge_m <= 0.0 {
            return Err(format!("pool.merge_m must be > 0, got {merge_m}"));
        }
        let margin = finite("pool.idle_margin_s", self.pool.idle_margin_s)?;
        if margin < 0.0 {
            return Err(format!("pool.idle_margin_s must be >= 0, got {margin}"));
        }
        let glint = finite("shards.glint", self.shards.glint)?;
        if glint < 1.0 {
            return Err(format!("shards.glint must be >= 1, got {glint}"));
        }
        for (name, kind) in self.kinds.all() {
            kind.validate(name, self)?;
        }
        let kill_below = finite("kill_below", self.kill_below)?;
        if kill_below >= 0.0 {
            return Err(format!("kill_below must be < 0, got {kill_below}"));
        }
        let (w, h) = self.measure.window;
        if w < 1 || h < 1 {
            return Err(format!("measure.window must be >= 1 x 1, got {w} x {h}"));
        }
        let mut names = BTreeSet::new();
        for view in &self.measure.views {
            if view.name.is_empty() {
                return Err("measure.views: a view name is empty".into());
            }
            if !names.insert(view.name.as_str()) {
                return Err(format!("measure.views: view {:?} given twice", view.name));
            }
            finite_point(&format!("measure.views.{}.eye", view.name), view.eye)?;
        }
        Ok(())
    }

    /// Checks `pool.idle_margin_s` against the longest frame of the App that draws the effects
    /// (`max_frame_s`, the windowed `Time<Virtual>` clamp). hanabi ages a particle by each frame's
    /// delta and kills it once its age reaches its lifetime. The driver hides an emitter on the
    /// first frame at or past `awake_until`, so the last frame that simulates it ends up to one
    /// frame's delta earlier: the margin must cover that frame, or the last burst's longest-lived
    /// particles freeze in the hidden effect and come back mid-life on its next activation.
    pub fn validate_frame(&self, max_frame_s: f64) -> Result<(), String> {
        let margin = f64::from(self.pool.idle_margin_s);
        if margin < max_frame_s {
            return Err(format!(
                "pool.idle_margin_s must be >= the longest windowed frame ({max_frame_s} s, \
                 physics.catch_up_ticks fixed ticks), got {margin}"
            ));
        }
        Ok(())
    }

    pub fn view(&self, name: &str) -> Option<&PerfView> {
        self.measure.views.iter().find(|v| v.name == name)
    }
}

/// `--vfx`: `full` (effects and bloom, the default), `bloom` (bloom, no effects) or `off`
/// (neither): the A/B arms of the GPU measurement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VfxMode {
    #[default]
    Full,
    Bloom,
    Off,
}

pub fn parse_vfx_mode(v: &str) -> Result<VfxMode, String> {
    match v {
        "full" => Ok(VfxMode::Full),
        "bloom" => Ok(VfxMode::Bloom),
        "off" => Ok(VfxMode::Off),
        _ => Err(format!("--vfx expects full, bloom or off, got {v:?}")),
    }
}

/// `--perf-view <name>`: a non-empty name; the loader checks it against `measure.views`.
pub fn parse_perf_view(v: &str) -> Result<String, String> {
    if v.trim().is_empty() {
        return Err("--perf-view expects a view name".into());
    }
    Ok(v.to_string())
}

/// The loaded `vfx.ron`, the mode and the measured view.
#[derive(Resource, Clone, Debug)]
pub struct VfxSetup {
    pub config: VfxConfig,
    pub mode: VfxMode,
    pub view: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::{expect_err, load_error_with, rejects_unknown, shipped};

    type Case = (&'static str, Box<dyn Fn(&mut VfxConfig)>);

    #[test]
    fn shipped_vfx_validates() {
        let c: VfxConfig = shipped("game/vfx.ron");
        c.validate().unwrap();
        assert!(!c.measure.views.is_empty());
    }

    /// The idle margin covers one windowed frame: the shipped clamp and the widest one
    /// `physics.ron` allows (16 ticks) pass, a margin of exactly one frame passes, and one just
    /// under it is rejected.
    #[test]
    fn idle_margin_covers_the_longest_windowed_frame() {
        use crate::physics::PhysicsConfig;
        let base: VfxConfig = shipped("game/vfx.ron");
        let mut physics: PhysicsConfig = shipped("game/physics.ron");
        let shipped_frame = physics.windowed_max_frame().as_secs_f64();
        physics.catch_up_ticks = 16;
        physics.validate().unwrap();
        let widest = physics.windowed_max_frame().as_secs_f64();
        for frame in [shipped_frame, widest] {
            base.validate_frame(frame).unwrap();
            let at = frame as f32;
            assert_eq!(f64::from(at), frame, "GATE BROKEN: {frame} s is not an f32");
            let mut c = base.clone();
            c.pool.idle_margin_s = at;
            c.validate_frame(frame).unwrap();
            c.pool.idle_margin_s = f32::from_bits(at.to_bits() - 1);
            c.validate().unwrap();
            expect_err(c.validate_frame(frame), "pool.idle_margin_s");
        }
    }

    /// The loader applies it: 50 ms passes `validate` but is under the shipped windowed frame.
    #[test]
    fn loader_rejects_an_idle_margin_under_the_windowed_frame() {
        let msg = load_error_with(
            "vfx-margin",
            "game/vfx.ron",
            "idle_margin_s: 0.3",
            "idle_margin_s: 0.05",
        );
        assert!(msg.contains("vfx.ron"), "{msg}");
        assert!(msg.contains("pool.idle_margin_s"), "{msg}");
    }

    #[test]
    fn vfx_validator_rules() {
        let base: VfxConfig = shipped("game/vfx.ron");
        let cases: Vec<Case> = vec![
            (
                "dust.particles.emitters",
                Box::new(|c| c.dust.particles.emitters = 0),
            ),
            ("chips.capacity", Box::new(|c| c.chips.capacity = 0)),
            (
                "emitters * capacity",
                Box::new(|c| c.shards.particles.capacity = MAX_CLASS_PARTICLES),
            ),
            (
                "dust.particles.lifetime.lo",
                Box::new(|c| c.dust.particles.lifetime.0 = 0.0),
            ),
            ("chips.size: lo", Box::new(|c| c.chips.size = (0.3, 0.2))),
            ("chips.speed.lo", Box::new(|c| c.chips.speed.0 = -1.0)),
            (
                "shards.particles.spread.hi",
                Box::new(|c| c.shards.particles.spread.1 = f32::NAN),
            ),
            ("chips.drag", Box::new(|c| c.chips.drag = -0.1)),
            (
                "chips.live_budget",
                Box::new(|c| c.chips.live_budget = c.chips.capacity - 1),
            ),
            (
                "dust.particles.live_budget",
                Box::new(|c| {
                    let p = &mut c.dust.particles;
                    p.live_budget = p.emitters * p.capacity + 1;
                }),
            ),
            ("pool.merge_m", Box::new(|c| c.pool.merge_m = 0.0)),
            ("pool.merge_m", Box::new(|c| c.pool.merge_m = f32::NAN)),
            (
                "pool.idle_margin_s",
                Box::new(|c| c.pool.idle_margin_s = -0.1),
            ),
            (
                "dust.particles.colours.1.g",
                Box::new(|c| c.dust.particles.colours.1.1 = 1.5),
            ),
            ("dust.grow", Box::new(|c| c.dust.grow = 0.0)),
            ("dust.rise", Box::new(|c| c.dust.rise = f32::INFINITY)),
            ("dust.alpha", Box::new(|c| c.dust.alpha = 0.0)),
            ("dust.fade_in", Box::new(|c| c.dust.fade_in = 1.0)),
            ("dust.softness", Box::new(|c| c.dust.softness = 1.5)),
            ("shards.glint", Box::new(|c| c.shards.glint = 0.5)),
            (
                "kinds.breaks: 0 < min < full",
                Box::new(|c| c.kinds.breaks.min = 0.0),
            ),
            (
                "kinds.landings: 0 < min < full",
                Box::new(|c| c.kinds.landings.full = c.kinds.landings.min),
            ),
            (
                "kinds.impacts.scale.lo",
                Box::new(|c| c.kinds.impacts.scale.0 = 0.0),
            ),
            (
                "kinds.splits.dust: lo",
                Box::new(|c| c.kinds.splits.dust = (5, 4)),
            ),
            (
                "kinds.fragments.chips.hi must be <= the class capacity",
                Box::new(|c| c.kinds.fragments.chips.1 = c.chips.capacity + 1),
            ),
            (
                "kinds.separations.shards.hi",
                Box::new(|c| c.kinds.separations.shards.1 = c.shards.particles.capacity + 1),
            ),
            ("kill_below", Box::new(|c| c.kill_below = 0.0)),
            ("measure.window", Box::new(|c| c.measure.window.1 = 0)),
            (
                "given twice",
                Box::new(|c| {
                    let v = c.measure.views[0].clone();
                    c.measure.views.push(v);
                }),
            ),
            (
                "a view name is empty",
                Box::new(|c| c.measure.views[0].name.clear()),
            ),
            (".eye.y", Box::new(|c| c.measure.views[0].eye.1 = f32::NAN)),
        ];
        for (field, edit) in cases {
            let mut c = base.clone();
            edit(&mut c);
            expect_err(c.validate(), field);
        }
    }

    #[test]
    fn vfx_unknown_keys_are_rejected() {
        rejects_unknown::<VfxConfig>("game/vfx.ron", "\n(");
        rejects_unknown::<VfxConfig>("game/vfx.ron", "chips: (");
        rejects_unknown::<VfxConfig>("game/vfx.ron", "dust: (");
        rejects_unknown::<VfxConfig>("game/vfx.ron", "landings: (");
        rejects_unknown::<VfxConfig>("game/vfx.ron", "measure: (");
        rejects_unknown::<VfxConfig>("game/vfx.ron", "pool: (");
    }

    #[test]
    fn vfx_arguments_parse_and_reject() {
        assert_eq!(parse_vfx_mode("full"), Ok(VfxMode::Full));
        assert_eq!(parse_vfx_mode("bloom"), Ok(VfxMode::Bloom));
        assert_eq!(parse_vfx_mode("off"), Ok(VfxMode::Off));
        assert!(
            parse_vfx_mode("on")
                .unwrap_err()
                .contains("full, bloom or off")
        );
        assert_eq!(parse_perf_view("mid"), Ok("mid".to_string()));
        assert!(parse_perf_view(" ").is_err());
    }
}
