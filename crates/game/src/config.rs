//! Strict loaders for the game's RON files (`assets/game/*.ron`, `assets/world/*.ron`) and the
//! command line. Every root validates its values and names the failing field path.

use crate::AppMode;
use crate::physics::PhysicsConfig;
use crate::progression::score::ScoringConfig;
use crate::progression::shop::ShopConfig;
use crate::proving_ground::ProvingGroundConfig;
use crate::spider::SpiderWalkConfig;
use crate::vfx::config::{VfxConfig, VfxMode, VfxSetup};
use bevy::prelude::{Resource, Vec3};
use citygen::{CityParams, DistrictKind};
use monster::SpiderParams;
use serde::Deserialize;
use serde::de::DeserializeOwned;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use stress::StressConfig;
use structure::StructureConfig;

mod cli;
mod perf;
mod render_debris;
pub use cli::{Cli, parse_cli};
pub use render_debris::cut_tint;

/// Compile-time assets root (the owner accepted it until packaging brings `--assets`).
pub const ASSETS_ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets");

/// sRGB color `(r, g, b)`, each in `[0, 1]`.
pub type Rgb = (f32, f32, f32);
/// World point `(x, y, z)` in meters.
pub type Point = (f32, f32, f32);

pub fn point(p: Point) -> Vec3 {
    Vec3::new(p.0, p.1, p.2)
}

#[derive(Debug)]
pub enum ConfigError {
    Io {
        path: PathBuf,
        error: std::io::Error,
    },
    Parse {
        path: PathBuf,
        error: String,
    },
    Invalid {
        path: PathBuf,
        error: String,
    },
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, error } => write!(f, "{}: cannot read: {error}", path.display()),
            Self::Parse { path, error } => write!(f, "{}: {error}", path.display()),
            Self::Invalid { path, error } => write!(f, "{}: {error}", path.display()),
        }
    }
}

impl std::error::Error for ConfigError {}

/// Reads and parses a RON file (no validation).
pub fn load_ron<T: DeserializeOwned>(path: &Path) -> Result<T, ConfigError> {
    let text = std::fs::read_to_string(path).map_err(|error| ConfigError::Io {
        path: path.to_path_buf(),
        error,
    })?;
    parse_ron(&text, path)
}

/// Parses RON text; `path` only labels errors.
pub fn parse_ron<T: DeserializeOwned>(text: &str, path: &Path) -> Result<T, ConfigError> {
    ron::from_str(text).map_err(|e| ConfigError::Parse {
        path: path.to_path_buf(),
        error: e.to_string(),
    })
}

fn invalid(path: &Path, error: String) -> ConfigError {
    ConfigError::Invalid {
        path: path.to_path_buf(),
        error,
    }
}

// ---- validation helpers -------------------------------------------------------------------------

pub(crate) fn finite(field: &str, value: f32) -> Result<f32, String> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(format!("{field} must be finite, got {value}"))
    }
}

pub(crate) fn positive(field: &str, value: f32) -> Result<(), String> {
    if finite(field, value)? > 0.0 {
        Ok(())
    } else {
        Err(format!("{field} must be > 0, got {value}"))
    }
}

fn unit(field: &str, value: f32) -> Result<(), String> {
    if (0.0..=1.0).contains(&finite(field, value)?) {
        Ok(())
    } else {
        Err(format!("{field} must be in [0, 1], got {value}"))
    }
}

pub(crate) fn color(field: &str, (r, g, b): Rgb) -> Result<(), String> {
    unit(&format!("{field}.r"), r)?;
    unit(&format!("{field}.g"), g)?;
    unit(&format!("{field}.b"), b)
}

pub(crate) fn finite_point(field: &str, (x, y, z): Point) -> Result<(), String> {
    finite(&format!("{field}.x"), x)?;
    finite(&format!("{field}.y"), y)?;
    finite(&format!("{field}.z"), z)?;
    Ok(())
}

pub use crate::session::{PerfConfig, SessionConfig};

// ---- camera.ron ---------------------------------------------------------------------------------

#[derive(Resource, Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraConfig {
    /// Vertical field of view of the camera, degrees.
    pub fov_deg: f32,
    pub free: FreeCameraConfig,
    pub orbit: OrbitConfig,
    pub follow: FollowConfig,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FreeCameraConfig {
    pub walk_speed: f32,
    pub run_speed: f32,
    pub sensitivity: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrbitConfig {
    pub rotate_sensitivity: f32,
    pub zoom_step: f32,
    pub pan_speed: f32,
    pub min_distance: f32,
    pub max_distance: f32,
    pub min_pitch_deg: f32,
    pub max_pitch_deg: f32,
    pub fallback_focus_distance: f32,
}

/// The third-person camera around the stand-in.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FollowConfig {
    pub rotate_sensitivity: f32,
    pub zoom_step: f32,
    pub min_distance: f32,
    pub max_distance: f32,
    pub start_distance: f32,
    pub min_pitch_deg: f32,
    pub max_pitch_deg: f32,
    pub start_pitch_deg: f32,
    /// Height of the focus point above the ground plane, meters.
    pub focus_height: f32,
    /// Lowest camera height above the ground plane, meters; looking up shortens the distance.
    pub ground_clearance: f32,
    /// Over-the-shoulder offset, meters: the camera looks at the focus moved this far along its
    /// horizontal right (negative: the left shoulder); `|shoulder_offset| <= min_distance`.
    pub shoulder_offset: f32,
    /// Exponential decay rate (1/s) of the focus toward the stand-in.
    pub focus_smoothing: f32,
    /// Exponential decay rate (1/s) of the distance toward the wheel target.
    pub zoom_smoothing: f32,
}

impl CameraConfig {
    pub fn validate(&self) -> Result<(), String> {
        positive("free.walk_speed", self.free.walk_speed)?;
        positive("free.run_speed", self.free.run_speed)?;
        positive("free.sensitivity", self.free.sensitivity)?;
        let o = &self.orbit;
        positive("orbit.rotate_sensitivity", o.rotate_sensitivity)?;
        positive("orbit.zoom_step", o.zoom_step)?;
        positive("orbit.pan_speed", o.pan_speed)?;
        positive("orbit.min_distance", o.min_distance)?;
        positive("orbit.max_distance", o.max_distance)?;
        positive("orbit.fallback_focus_distance", o.fallback_focus_distance)?;
        if o.min_distance >= o.max_distance {
            return Err(format!(
                "orbit.min_distance must be < orbit.max_distance, got {} >= {}",
                o.min_distance, o.max_distance
            ));
        }
        let (lo, hi) = (
            finite("orbit.min_pitch_deg", o.min_pitch_deg)?,
            finite("orbit.max_pitch_deg", o.max_pitch_deg)?,
        );
        if !(-89.0 <= lo && lo < hi && hi <= 89.0) {
            return Err(format!(
                "orbit.min_pitch_deg/max_pitch_deg must satisfy -89 <= min < max <= 89, got {lo}, {hi}"
            ));
        }
        let fov = finite("fov_deg", self.fov_deg)?;
        if !(10.0 < fov && fov < 120.0) {
            return Err(format!("fov_deg must be in (10, 120), got {fov}"));
        }
        self.follow.validate()
    }
}

impl FollowConfig {
    fn validate(&self) -> Result<(), String> {
        positive("follow.rotate_sensitivity", self.rotate_sensitivity)?;
        positive("follow.zoom_step", self.zoom_step)?;
        positive("follow.min_distance", self.min_distance)?;
        positive("follow.max_distance", self.max_distance)?;
        positive("follow.start_distance", self.start_distance)?;
        positive("follow.focus_height", self.focus_height)?;
        positive("follow.ground_clearance", self.ground_clearance)?;
        if self.ground_clearance >= self.focus_height {
            return Err(format!(
                "follow.ground_clearance must be < follow.focus_height, got {} >= {}",
                self.ground_clearance, self.focus_height
            ));
        }
        let offset = finite("follow.shoulder_offset", self.shoulder_offset)?;
        if offset.abs() > self.min_distance {
            return Err(format!(
                "|follow.shoulder_offset| must be <= follow.min_distance, got {offset} > {}",
                self.min_distance
            ));
        }
        positive("follow.focus_smoothing", self.focus_smoothing)?;
        positive("follow.zoom_smoothing", self.zoom_smoothing)?;
        let (near, start, far) = (self.min_distance, self.start_distance, self.max_distance);
        if !(near < start && start < far) {
            return Err(format!(
                "follow distances must satisfy min_distance < start_distance < max_distance, got {near}, {start}, {far}"
            ));
        }
        let (lo, hi, start) = (
            finite("follow.min_pitch_deg", self.min_pitch_deg)?,
            finite("follow.max_pitch_deg", self.max_pitch_deg)?,
            finite("follow.start_pitch_deg", self.start_pitch_deg)?,
        );
        if !(-89.0 <= lo && lo < hi && hi <= 89.0) {
            return Err(format!(
                "follow.min_pitch_deg/max_pitch_deg must satisfy -89 <= min < max <= 89, got {lo}, {hi}"
            ));
        }
        if !(lo <= start && start <= hi) {
            return Err(format!(
                "follow.start_pitch_deg must be within [min_pitch_deg, max_pitch_deg], got {start}"
            ));
        }
        Ok(())
    }
}

// ---- render.ron ---------------------------------------------------------------------------------

#[derive(Resource, Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RenderConfig {
    pub clear_color: Rgb,
    pub palette: Palette,
    pub glass: GlassConfig,
    pub sun: SunConfig,
    pub ambient_brightness: f32,
    pub fog: FogConfig,
    /// Model D: a damaged building of at most this many blocks rebuilds its meshes on the main
    /// thread in the update its static mask changed (larger ones keep the async rebuild).
    pub sync_rebuild_blocks: u32,
    /// HDR + Bloom on the game camera; `None` (or `--vfx off`) renders without both.
    #[serde(default)]
    pub bloom: Option<BloomConfig>,
}

/// Bloom on the HDR game camera (Bevy's `Bloom::NATURAL` with this intensity, in `[0, 1]`).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BloomConfig {
    pub intensity: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Palette {
    pub asphalt: Rgb,
    pub curb: Rgb,
    pub sidewalk: Rgb,
    pub park: Rgb,
    pub plaza: Rgb,
    pub lot: LotPalette,
    pub concrete: Rgb,
    pub steel: Rgb,
    pub glass: Rgb,
    /// The proving-ground stand-in capsule.
    pub stand_in: Rgb,
    /// The proving-ground debug boxes.
    pub proving_box: Rgb,
    /// The spider's body and legs.
    pub spider: Rgb,
    /// Model D: the cut faces of fragment pieces, the source of their vertex tint
    /// (`render_debris::cut_tint`).
    pub fragment_cut: Rgb,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LotPalette {
    pub downtown: Rgb,
    pub commercial: Rgb,
    pub residential: Rgb,
    pub industrial: Rgb,
}

impl LotPalette {
    pub fn get(&self, kind: DistrictKind) -> Rgb {
        match kind {
            DistrictKind::Downtown => self.downtown,
            DistrictKind::Commercial => self.commercial,
            DistrictKind::Residential => self.residential,
            DistrictKind::Industrial => self.industrial,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GlassConfig {
    pub perceptual_roughness: f32,
    pub reflectance: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SunConfig {
    pub illuminance: f32,
    pub elevation_deg: f32,
    pub azimuth_deg: f32,
    pub shadows: bool,
    pub shadow_max_distance: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FogConfig {
    pub start: f32,
    pub end: f32,
}

impl RenderConfig {
    pub fn validate(&self) -> Result<(), String> {
        color("clear_color", self.clear_color)?;
        let p = &self.palette;
        for (field, c) in [
            ("palette.asphalt", p.asphalt),
            ("palette.curb", p.curb),
            ("palette.sidewalk", p.sidewalk),
            ("palette.park", p.park),
            ("palette.plaza", p.plaza),
            ("palette.lot.downtown", p.lot.downtown),
            ("palette.lot.commercial", p.lot.commercial),
            ("palette.lot.residential", p.lot.residential),
            ("palette.lot.industrial", p.lot.industrial),
            ("palette.concrete", p.concrete),
            ("palette.steel", p.steel),
            ("palette.glass", p.glass),
            ("palette.stand_in", p.stand_in),
            ("palette.proving_box", p.proving_box),
            ("palette.spider", p.spider),
            ("palette.fragment_cut", p.fragment_cut),
        ] {
            color(field, c)?;
        }
        render_debris::validate_tint_bases(p)?;
        unit(
            "glass.perceptual_roughness",
            self.glass.perceptual_roughness,
        )?;
        unit("glass.reflectance", self.glass.reflectance)?;
        positive("sun.illuminance", self.sun.illuminance)?;
        finite("sun.elevation_deg", self.sun.elevation_deg)?;
        finite("sun.azimuth_deg", self.sun.azimuth_deg)?;
        positive("sun.shadow_max_distance", self.sun.shadow_max_distance)?;
        finite("ambient_brightness", self.ambient_brightness)?;
        let (start, end) = (
            finite("fog.start", self.fog.start)?,
            finite("fog.end", self.fog.end)?,
        );
        if start >= end {
            return Err(format!("fog.start must be < fog.end, got {start} >= {end}"));
        }
        if let Some(bloom) = &self.bloom {
            unit("bloom.intensity", bloom.intensity)?;
        }
        Ok(())
    }
}

// ---- setup --------------------------------------------------------------------------------------

/// Everything `build_app` needs, loaded and validated before any App exists.
pub struct GameSetup {
    pub mode: AppMode,
    pub seed: u64,
    pub city: Arc<CityParams>,
    pub structure: Arc<StructureConfig>,
    pub camera: CameraConfig,
    pub render: RenderConfig,
    pub session: SessionConfig,
    pub physics: PhysicsConfig,
    pub proving_ground: ProvingGroundConfig,
    pub destruction: crate::destruction::DestructionConfig,
    /// `game/stress.ron` (model D), loaded for both models so a broken file fails at startup.
    pub stress: StressConfig,
    pub spider: Arc<SpiderParams>,
    pub spider_walk: SpiderWalkConfig,
    pub scoring: ScoringConfig,
    pub shop: ShopConfig,
    /// `None` = progress lives in memory; only the binary sets the platform path, so tests never
    /// write the user's save.
    pub save_path: Option<PathBuf>,
    pub perf_frames: Option<u32>,
    /// `game/vfx.ron` with the `--vfx` mode and `--perf-view`.
    pub vfx: VfxSetup,
}

fn validated<T: DeserializeOwned>(
    path: &Path,
    validate: impl FnOnce(&T) -> Result<(), String>,
) -> Result<T, ConfigError> {
    let value: T = load_ron(path)?;
    validate(&value).map_err(|e| invalid(path, e))?;
    Ok(value)
}

impl GameSetup {
    /// Loads `game/{session,camera,render,physics,proving_ground,destruction,spider_walk,scoring,shop,vfx}.ron`,
    /// `world/{city,structure}.ron` and `monsters/spider.ron` under `assets_root`; the CLI seed
    /// overrides `session.seed`. The walk's rig is generated once as a dry run, so a seed the
    /// generator rejects fails here, naming the file and the seed.
    pub fn load(mode: AppMode, assets_root: &Path, cli: &Cli) -> Result<Self, ConfigError> {
        let game = assets_root.join("game");
        let world = assets_root.join("world");
        let session: SessionConfig = validated(&game.join("session.ron"), SessionConfig::validate)?;
        let camera = validated(&game.join("camera.ron"), CameraConfig::validate)?;
        let mut render: RenderConfig = validated(&game.join("render.ron"), RenderConfig::validate)?;
        let vfx_path = game.join("vfx.ron");
        let vfx_config: VfxConfig = validated(&vfx_path, VfxConfig::validate)?;
        if let Some(name) = &cli.perf_view
            && vfx_config.view(name).is_none()
        {
            return Err(invalid(
                &vfx_path,
                format!("--perf-view {name:?} is not in measure.views"),
            ));
        }
        let vfx_mode = cli.vfx.unwrap_or_default();
        if vfx_mode == VfxMode::Off {
            render.bloom = None;
        }
        let physics = validated(&game.join("physics.ron"), PhysicsConfig::validate)?;
        vfx_config
            .validate_frame(physics.windowed_max_frame().as_secs_f64())
            .map_err(|e| invalid(&vfx_path, e))?;
        let proving_ground = validated(
            &game.join("proving_ground.ron"),
            ProvingGroundConfig::validate,
        )?;
        let city: CityParams = validated(&world.join("city.ron"), CityParams::validate)?;
        proving_ground
            .stand_in
            .validate_start(city.ground_size())
            .map_err(|e| invalid(&game.join("proving_ground.ron"), e))?;
        crate::destruction::config::validate_ground_extent(city.ground_size())
            .map_err(|e| invalid(&world.join("city.ron"), e))?;
        proving_ground
            .validate_against(physics.max_bodies, session.perf.physics_boxes)
            .map_err(|e| invalid(&game.join("proving_ground.ron"), e))?;
        let mut destruction = crate::destruction::config::load(&game, &proving_ground, &physics)?;
        if let Some(model) = cli.destruction_model {
            destruction.model = model;
        }
        if let Some(mode) = cli.pile_sleep {
            destruction.pile_sleep.mode = mode;
            destruction
                .validate()
                .map_err(|e| invalid(&game.join("destruction.ron"), e))?;
        }
        if let Some(on) = cli.idle_skip {
            destruction.idle_skip = on;
        }
        destruction.perf.undermine = cli.perf_undermine.clone();
        let model = destruction.model;
        perf::apply_perf_cli(cli, &mut destruction, model, cli.perf_view.as_deref())
            .map_err(|e| invalid(&game.join("destruction.ron"), e))?;
        let stress_path = game.join("stress.ron");
        let text = std::fs::read_to_string(&stress_path).map_err(|error| ConfigError::Io {
            path: stress_path.clone(),
            error,
        })?;
        let stress =
            StressConfig::from_ron_str(&text).map_err(|e| invalid(&stress_path, e.to_string()))?;
        let structure_path = world.join("structure.ron");
        let text = std::fs::read_to_string(&structure_path).map_err(|error| ConfigError::Io {
            path: structure_path.clone(),
            error,
        })?;
        let structure = StructureConfig::from_ron_str(&text)
            .map_err(|e| invalid(&structure_path, e.to_string()))?;
        proving_ground
            .validate_building(&structure)
            .map_err(|e| invalid(&game.join("proving_ground.ron"), e))?;
        let spider_path = assets_root.join("monsters").join("spider.ron");
        let spider: SpiderParams = validated(&spider_path, SpiderParams::validate)?;
        let walk_path = game.join("spider_walk.ron");
        let spider_walk: SpiderWalkConfig = validated(&walk_path, SpiderWalkConfig::validate)?;
        spider_walk
            .validate_against(&spider, city.ground_size())
            .map_err(|e| invalid(&walk_path, e))?;
        let scoring = validated(&game.join("scoring.ron"), ScoringConfig::validate)?;
        let shop = validated(&game.join("shop.ron"), ShopConfig::validate)?;
        monster::generate_spider(spider_walk.seed, &spider).map_err(|e| {
            invalid(
                &spider_path,
                format!("rig seed {} (spider_walk.ron): {e}", spider_walk.seed),
            )
        })?;
        Ok(Self {
            mode,
            seed: cli.seed.unwrap_or(session.seed),
            city: Arc::new(city),
            structure: Arc::new(structure),
            camera,
            render,
            session,
            physics,
            proving_ground,
            destruction,
            stress,
            spider: Arc::new(spider),
            spider_walk,
            scoring,
            shop,
            save_path: None,
            perf_frames: cli.perf_frames,
            vfx: VfxSetup {
                config: vfx_config,
                mode: vfx_mode,
                view: cli.perf_view.clone(),
            },
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn root() -> &'static Path {
        Path::new(ASSETS_ROOT)
    }

    pub(crate) fn shipped_text(rel: &str) -> String {
        let path = root().join(rel);
        std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("GATE BROKEN: cannot read {}: {e}", path.display()))
    }

    pub(crate) fn shipped<T: DeserializeOwned>(rel: &str) -> T {
        load_ron(&root().join(rel)).unwrap_or_else(|e| panic!("GATE BROKEN: {e}"))
    }

    #[test]
    fn shipped_files_load_and_validate() {
        let setup = GameSetup::load(AppMode::Headless, root(), &Cli::default())
            .unwrap_or_else(|e| panic!("GATE BROKEN: {e}"));
        assert_eq!(setup.seed, setup.session.seed);
        assert_eq!(setup.seed, 42);
        assert_eq!(setup.perf_frames, None);
    }

    #[test]
    fn loader_rejects_an_invalid_stress_file() {
        let msg = load_error_with(
            "stress",
            "game/stress.ron",
            "max_break_rounds: 3",
            "max_break_rounds: 0",
        );
        assert!(msg.contains("stress.ron"), "{msg}");
        assert!(msg.contains("max_break_rounds"), "{msg}");
    }

    /// Injects `bogus: 1,` right after the first occurrence of `anchor` and expects a parse error
    /// naming the unknown field.
    pub(crate) fn rejects_unknown<T: DeserializeOwned + fmt::Debug>(rel: &str, anchor: &str) {
        let text = shipped_text(rel);
        assert!(text.contains(anchor), "GATE BROKEN: {rel} lacks {anchor:?}");
        let bad = text.replacen(anchor, &format!("{anchor}bogus: 1, "), 1);
        match parse_ron::<T>(&bad, Path::new(rel)) {
            Err(ConfigError::Parse { error, .. }) => {
                assert!(error.contains("bogus"), "{rel} at {anchor:?}: {error}")
            }
            other => panic!("{rel} at {anchor:?}: expected unknown-field error, got {other:?}"),
        }
    }

    #[test]
    fn unknown_keys_are_rejected() {
        rejects_unknown::<SessionConfig>("game/session.ron", "\n(");
        rejects_unknown::<SessionConfig>("game/session.ron", "perf: (");
        rejects_unknown::<CameraConfig>("game/camera.ron", "\n(");
        rejects_unknown::<CameraConfig>("game/camera.ron", "free: (");
        rejects_unknown::<CameraConfig>("game/camera.ron", "follow: (");
        rejects_unknown::<RenderConfig>("game/render.ron", "\n(");
        rejects_unknown::<RenderConfig>("game/render.ron", "sun: (");
        rejects_unknown::<RenderConfig>("game/render.ron", "lot: (");
    }

    /// A named field edit that must make `validate` fail.
    type Case<T> = (&'static str, Box<dyn Fn(&mut T)>);

    pub(crate) fn expect_err(result: Result<(), String>, field: &str) {
        match result {
            Err(e) => assert!(e.contains(field), "expected {field}, got {e}"),
            Ok(()) => panic!("expected rejection naming {field}"),
        }
    }

    #[test]
    fn session_validator_rules() {
        let base: SessionConfig = shipped("game/session.ron");
        base.validate().unwrap();
        let mut c = base.clone();
        c.perf.warmup_frames = 0;
        expect_err(c.validate(), "perf.warmup_frames");
        let mut c = base.clone();
        c.perf.physics_boxes = 0;
        expect_err(c.validate(), "perf.physics_boxes");
        let mut c = base.clone();
        c.perf.render_ready_timeout_s = 0.0;
        expect_err(c.validate(), "perf.render_ready_timeout_s");
        let mut c = base;
        c.perf.render_ready_timeout_s = f32::NAN;
        expect_err(c.validate(), "perf.render_ready_timeout_s");
    }

    #[test]
    fn camera_validator_rules() {
        let base: CameraConfig = shipped("game/camera.ron");
        base.validate().unwrap();
        let cases: Vec<Case<CameraConfig>> = vec![
            ("free.walk_speed", Box::new(|c| c.free.walk_speed = 0.0)),
            ("free.run_speed", Box::new(|c| c.free.run_speed = -1.0)),
            (
                "free.sensitivity",
                Box::new(|c| c.free.sensitivity = f32::NAN),
            ),
            (
                "orbit.rotate_sensitivity",
                Box::new(|c| c.orbit.rotate_sensitivity = 0.0),
            ),
            ("orbit.zoom_step", Box::new(|c| c.orbit.zoom_step = 0.0)),
            ("orbit.pan_speed", Box::new(|c| c.orbit.pan_speed = 0.0)),
            (
                "orbit.min_distance",
                Box::new(|c| c.orbit.min_distance = 0.0),
            ),
            (
                "orbit.fallback_focus_distance",
                Box::new(|c| c.orbit.fallback_focus_distance = 0.0),
            ),
            (
                "orbit.min_distance must be <",
                Box::new(|c| c.orbit.min_distance = c.orbit.max_distance),
            ),
            (
                "orbit.min_pitch_deg",
                Box::new(|c| c.orbit.min_pitch_deg = -90.0),
            ),
            (
                "orbit.min_pitch_deg",
                Box::new(|c| c.orbit.max_pitch_deg = 89.5),
            ),
            (
                "orbit.min_pitch_deg",
                Box::new(|c| c.orbit.min_pitch_deg = c.orbit.max_pitch_deg),
            ),
            ("fov_deg", Box::new(|c| c.fov_deg = 10.0)),
            ("fov_deg", Box::new(|c| c.fov_deg = f32::NAN)),
            (
                "follow.rotate_sensitivity",
                Box::new(|c| c.follow.rotate_sensitivity = 0.0),
            ),
            ("follow.zoom_step", Box::new(|c| c.follow.zoom_step = -1.0)),
            (
                "follow.min_distance",
                Box::new(|c| c.follow.min_distance = 0.0),
            ),
            (
                "follow distances",
                Box::new(|c| c.follow.start_distance = c.follow.max_distance),
            ),
            (
                "follow distances",
                Box::new(|c| c.follow.min_distance = c.follow.start_distance),
            ),
            (
                "follow.focus_height",
                Box::new(|c| c.follow.focus_height = 0.0),
            ),
            (
                "follow.ground_clearance",
                Box::new(|c| c.follow.ground_clearance = 0.0),
            ),
            (
                "follow.ground_clearance must be <",
                Box::new(|c| c.follow.ground_clearance = c.follow.focus_height),
            ),
            (
                "follow.shoulder_offset",
                Box::new(|c| c.follow.shoulder_offset = f32::NAN),
            ),
            (
                "|follow.shoulder_offset| must be <=",
                Box::new(|c| c.follow.shoulder_offset = -1.01 * c.follow.min_distance),
            ),
            (
                "follow.focus_smoothing",
                Box::new(|c| c.follow.focus_smoothing = 0.0),
            ),
            (
                "follow.zoom_smoothing",
                Box::new(|c| c.follow.zoom_smoothing = f32::INFINITY),
            ),
            (
                "follow.min_pitch_deg",
                Box::new(|c| c.follow.min_pitch_deg = -90.0),
            ),
            (
                "follow.min_pitch_deg",
                Box::new(|c| c.follow.max_pitch_deg = 89.5),
            ),
            (
                "follow.start_pitch_deg",
                Box::new(|c| c.follow.start_pitch_deg = c.follow.max_pitch_deg + 1.0),
            ),
        ];
        for (field, edit) in cases {
            let mut c = base.clone();
            edit(&mut c);
            expect_err(c.validate(), field);
        }
        // Looking up is allowed to the 89° bound.
        let mut c = base.clone();
        c.follow.max_pitch_deg = 89.0;
        c.validate().unwrap();
        // The shoulder offset is allowed up to the shortest zoom distance, on either side.
        for side in [1.0, -1.0] {
            let mut c = base.clone();
            c.follow.shoulder_offset = side * c.follow.min_distance;
            c.validate().unwrap();
        }
    }

    #[test]
    fn render_validator_rules() {
        let base: RenderConfig = shipped("game/render.ron");
        base.validate().unwrap();
        let cases: Vec<Case<RenderConfig>> = vec![
            ("clear_color.r", Box::new(|c| c.clear_color.0 = 1.5)),
            (
                "palette.sidewalk.g",
                Box::new(|c| c.palette.sidewalk.1 = -0.1),
            ),
            (
                "palette.lot.industrial.b",
                Box::new(|c| c.palette.lot.industrial.2 = f32::NAN),
            ),
            ("palette.glass.r", Box::new(|c| c.palette.glass.0 = 2.0)),
            (
                "palette.stand_in.g",
                Box::new(|c| c.palette.stand_in.1 = -0.2),
            ),
            (
                "palette.proving_box.b",
                Box::new(|c| c.palette.proving_box.2 = 1.5),
            ),
            ("palette.spider.r", Box::new(|c| c.palette.spider.0 = -0.1)),
            (
                "glass.perceptual_roughness",
                Box::new(|c| c.glass.perceptual_roughness = 1.1),
            ),
            (
                "glass.reflectance",
                Box::new(|c| c.glass.reflectance = -0.5),
            ),
            ("sun.illuminance", Box::new(|c| c.sun.illuminance = 0.0)),
            (
                "sun.elevation_deg",
                Box::new(|c| c.sun.elevation_deg = f32::NAN),
            ),
            (
                "sun.azimuth_deg",
                Box::new(|c| c.sun.azimuth_deg = f32::INFINITY),
            ),
            (
                "sun.shadow_max_distance",
                Box::new(|c| c.sun.shadow_max_distance = 0.0),
            ),
            (
                "ambient_brightness",
                Box::new(|c| c.ambient_brightness = f32::NAN),
            ),
            ("fog.start must be <", Box::new(|c| c.fog.start = c.fog.end)),
            ("fog.end", Box::new(|c| c.fog.end = f32::INFINITY)),
            (
                "bloom.intensity",
                Box::new(|c| c.bloom = Some(BloomConfig { intensity: 1.5 })),
            ),
        ];
        for (field, edit) in cases {
            let mut c = base.clone();
            edit(&mut c);
            expect_err(c.validate(), field);
        }
    }

    /// Loads the shipped files from a temporary copy in which `edited` has `from` replaced by `to`,
    /// and returns the loader's error message.
    pub(crate) fn load_error_with(tag: &str, edited: &str, from: &str, to: &str) -> String {
        let dir =
            std::env::temp_dir().join(format!("collapse-config-test-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("game")).unwrap();
        std::fs::create_dir_all(dir.join("world")).unwrap();
        std::fs::create_dir_all(dir.join("monsters")).unwrap();
        for rel in [
            "game/session.ron",
            "game/camera.ron",
            "game/render.ron",
            "game/physics.ron",
            "game/proving_ground.ron",
            "game/destruction.ron",
            "game/stress.ron",
            "game/spider_walk.ron",
            "game/scoring.ron",
            "game/shop.ron",
            "game/vfx.ron",
            "world/city.ron",
            "world/structure.ron",
            "monsters/spider.ron",
        ] {
            let text = shipped_text(rel);
            let text = if rel == edited {
                assert!(text.contains(from), "GATE BROKEN: {rel} has no {from:?}");
                text.replace(from, to)
            } else {
                text
            };
            std::fs::write(dir.join(rel), text).unwrap();
        }
        let err = GameSetup::load(AppMode::Headless, &dir, &Cli::default())
            .err()
            .unwrap_or_else(|| panic!("{edited} with {to:?} must be rejected"));
        std::fs::remove_dir_all(&dir).ok();
        err.to_string()
    }

    #[test]
    fn invalid_file_error_names_path_and_field() {
        let msg = load_error_with(
            "session",
            "game/session.ron",
            "warmup_frames: 120",
            "warmup_frames: 0",
        );
        assert!(msg.contains("session.ron"), "{msg}");
        assert!(msg.contains("perf.warmup_frames"), "{msg}");
    }

    #[test]
    fn stand_in_start_off_the_city_ground_is_rejected() {
        let msg = load_error_with(
            "stand-in",
            "game/proving_ground.ron",
            "start: (0.0, 0.0)",
            "start: (0.0, 700.5)",
        );
        assert!(msg.contains("proving_ground.ron"), "{msg}");
        assert!(msg.contains("stand_in.start"), "{msg}");
    }

    #[test]
    fn box_cap_over_the_body_capacity_or_under_the_perf_batch_is_rejected() {
        let msg = load_error_with(
            "box-cap-bodies",
            "game/physics.ron",
            "max_bodies: 16384",
            "max_bodies: 2049",
        );
        assert!(msg.contains("proving_ground.ron"), "{msg}");
        assert!(msg.contains("max_bodies"), "{msg}");
        let msg = load_error_with(
            "box-cap-perf",
            "game/session.ron",
            "physics_boxes: 500",
            "physics_boxes: 2049",
        );
        assert!(msg.contains("proving_ground.ron"), "{msg}");
        assert!(msg.contains("perf.physics_boxes"), "{msg}");
    }

    #[test]
    fn spider_speed_over_the_capacity_is_rejected() {
        let msg = load_error_with(
            "spider-speed",
            "game/spider_walk.ron",
            "speed: 3.0",
            "speed: 50.0",
        );
        assert!(msg.contains("spider_walk.ron"), "{msg}");
        assert!(msg.contains("speed"), "{msg}");
    }

    #[test]
    fn loader_rejects_non_monotone_scoring_file() {
        let msg = load_error_with("grades", "game/scoring.ron", "ss: 820", "ss: 650");
        assert!(msg.contains("scoring.ron"), "{msg}");
        assert!(msg.contains("grades"), "{msg}");
    }
}
