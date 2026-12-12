//! The steady-after-collapses scene of the windowed perf run (`--perf-scene steady`,
//! `destruction.perf.steady`): the debris cap filled by collapses in waves, then quiet phases.
//!
//! Wave 0 is the trigger of `perf.collapse` (with `--perf-undermine`), written by
//! `perf::sample_physics_steps` as in the burst scene. Wave `i >= 1` undermines its buildings
//! (`perf_collapse::undermine`) `after_steps` fixed steps after the trigger. After the last wave the
//! scene runs `settle_steps` (debris comes to rest), `idle_steps` (the hero stands still) and
//! `walk_steps` (the hero walks from `walk.from` to `walk.to` across the debris and stops there).
//! `perf_tick` buckets its tick records by `SteadyPhase` and writes the `PERF steady*` lines.

use crate::PerfRequest;
use crate::city::BuildingIndex;
use crate::destruction::config::{DestructionConfig, PerfSteady};
use crate::destruction::stress::{FragmentBody, RubbleFragment};
use crate::destruction::{DamageHit, DestructibleStructure};
use crate::perf::{PerfState, fail};
use crate::perf_collapse::undermine;
use crate::proving_ground::{ProvingGroundConfig, StandIn, StandInIntent};
use bevy::prelude::*;
use oxijolt_bevy::{PhysicsStep, Teleport};
use std::collections::BTreeMap;

/// Distance to `walk.to` at which the walk ends, m (harness, not tuning).
const ARRIVE_M: f32 = 0.5;

/// Where the steady scene is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum SteadyPhase {
    /// Up to the last wave (the trigger included).
    #[default]
    Waves,
    Settle,
    Idle,
    Walk,
    /// After the walk, until `--perf-steps` ends the run.
    Done,
}

impl SteadyPhase {
    pub fn name(self) -> &'static str {
        match self {
            Self::Waves => "waves",
            Self::Settle => "settle",
            Self::Idle => "idle",
            Self::Walk => "walk",
            Self::Done => "done",
        }
    }
}

/// The steady scene's state; inserted only for `--perf-scene steady`, so every system here does
/// nothing without it.
#[derive(Resource, Clone, Debug)]
pub struct SteadyScene {
    pub cfg: PerfSteady,
    /// Waves of `cfg.waves` fired.
    pub fired: usize,
    /// The phase of the last fixed step (`fire_waves`).
    pub phase: SteadyPhase,
    /// The building centres were logged at the trigger.
    logged: bool,
    /// The hero stands at `walk.from`; it reached `walk.to`; its intent was reset after the walk.
    placed: bool,
    arrived: bool,
    stopped: bool,
}

impl SteadyScene {
    pub fn new(cfg: PerfSteady) -> Self {
        Self {
            cfg,
            fired: 0,
            phase: SteadyPhase::Waves,
            logged: false,
            placed: false,
            arrived: false,
            stopped: false,
        }
    }

    /// The phase of step `step` with the trigger at step `hit`: `Waves` up to the last wave, then
    /// `Settle` for steps `(w, w + settle]`, `Idle`, `Walk`, and `Done`.
    pub fn phase_at(&self, hit: u64, step: u64) -> SteadyPhase {
        let c = &self.cfg;
        let w = hit + c.waves.last().map_or(0, |w| u64::from(w.after_steps));
        let settle = w + u64::from(c.settle_steps);
        let idle = settle + u64::from(c.idle_steps);
        let walk = idle + u64::from(c.walk_steps);
        match step {
            s if s <= w => SteadyPhase::Waves,
            s if s <= settle => SteadyPhase::Settle,
            s if s <= idle => SteadyPhase::Idle,
            s if s <= walk => SteadyPhase::Walk,
            _ => SteadyPhase::Done,
        }
    }
}

/// What a wave reads to find and undermine its buildings.
pub(crate) type WaveTargets<'w, 's> = (
    Res<'w, DestructionConfig>,
    Option<Res<'w, BuildingIndex>>,
    Query<'w, 's, &'static DestructibleStructure>,
    MessageWriter<'w, DamageHit>,
);

/// The debris on the ground: live fragment pieces and rubble pieces (rubble roots sit at the world
/// origin, so a rubble child's `Transform` is its world pose).
pub(crate) type DebrisPoses<'w, 's> = (
    Query<'w, 's, (&'static Transform, &'static FragmentBody)>,
    Query<'w, 's, (&'static Transform, &'static RubbleFragment)>,
);

/// Logs the debris field per building (count, centre and x/z bounds of live and rubble pieces), so
/// the walk of `perf.steady` can be laid across it.
fn log_debris(debris: &DebrisPoses, ids: &BTreeMap<Entity, String>) {
    let (live, rubble) = debris;
    // Per building: live count, rubble count, sum, min, max of the x/z centres.
    let mut field: BTreeMap<Entity, (u32, u32, Vec2, Vec2, Vec2)> = BTreeMap::new();
    let points = live
        .iter()
        .map(|(t, b)| (b.building, t.translation, true))
        .chain(
            rubble
                .iter()
                .map(|(t, r)| (r.building, t.translation, false)),
        );
    for (building, p, is_live) in points {
        let xz = p.xz();
        let f = field.entry(building).or_insert((
            0,
            0,
            Vec2::ZERO,
            Vec2::splat(f32::INFINITY),
            Vec2::splat(f32::NEG_INFINITY),
        ));
        if is_live {
            f.0 += 1;
        } else {
            f.1 += 1;
        }
        f.2 += xz;
        f.3 = f.3.min(xz);
        f.4 = f.4.max(xz);
    }
    for (building, (n_live, n_rubble, sum, lo, hi)) in field {
        let n = (n_live + n_rubble).max(1) as f32;
        info!(
            "PERF steady debris building={} live={n_live} rubble={n_rubble} centre={:.1} x=[{:.1}, {:.1}] z=[{:.1}, {:.1}]",
            ids.get(&building).map_or("?", String::as_str),
            sum / n,
            lo.x,
            hi.x,
            lo.y,
            hi.y
        );
    }
}

/// Fires the waves due at this step and sets the phase; logs the debris field when the settle
/// ends. `FixedPostUpdate`, after `perf::sample_physics_steps` (which writes the trigger, wave 0).
pub fn fire_waves(
    scene: Option<ResMut<SteadyScene>>,
    mut state: ResMut<PerfState>,
    step: Res<PhysicsStep>,
    targets: WaveTargets,
    debris: DebrisPoses,
    perf: Res<PerfRequest>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(mut scene) = scene else {
        return;
    };
    let Some((hit, _)) = state.collapse_hit else {
        return;
    };
    let (config, index, structures, mut hits) = targets;
    let root = |b: u32| index.as_ref().and_then(|i| i.0.get(b as usize).copied());
    let centre = |b: u32| {
        root(b)
            .and_then(|r| structures.get(r).ok())
            .map(|s| s.structure.frame().translation)
    };
    if !std::mem::replace(&mut scene.logged, true) {
        let trigger = config.perf.collapse.map(|c| c.building);
        let waves = scene.cfg.waves.iter().flat_map(|w| w.buildings.iter());
        for b in trigger
            .iter()
            .chain(&config.perf.undermine)
            .chain(waves)
            .copied()
        {
            info!("PERF steady building={b} centre={:?}", centre(b));
        }
    }
    let now = step.get();
    while let Some(wave) = scene.cfg.waves.get(scene.fired).cloned()
        && now >= hit + u64::from(wave.after_steps)
    {
        scene.fired += 1;
        let i = scene.fired;
        for &b in &wave.buildings {
            match root(b).and_then(|r| structures.get(r).ok()) {
                Some(building) => undermine(&building.structure, &mut hits),
                None => fail(
                    &mut state,
                    &mut exit,
                    &perf,
                    &format!("steady wave {i}: no city building {b}"),
                ),
            }
        }
        info!(
            "PERF steady wave={i} step={now} after_trigger={} buildings={:?}",
            now - hit,
            wave.buildings
        );
    }
    let phase = scene.phase_at(hit, now);
    if phase != scene.phase && matches!(phase, SteadyPhase::Idle | SteadyPhase::Done) {
        let ids: BTreeMap<Entity, String> = index
            .as_ref()
            .map(|i| {
                (0..)
                    .zip(&i.0)
                    .map(|(n, &e): (u32, &Entity)| (e, n.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        info!("PERF steady debris at {phase:?} step={now}");
        log_debris(&debris, &ids);
    }
    scene.phase = phase;
}

/// The walk: on the first `Walk` tick the hero stands at `walk.from` on the ground; every `Walk`
/// tick its intent points at `walk.to` until it is within `ARRIVE_M`; then, and once after the
/// walk, the intent is idle. Written every tick because the camera rewrites the intent every frame.
/// `FixedUpdate`, before the stand-in moves.
pub fn drive_walk(
    scene: Option<ResMut<SteadyScene>>,
    config: Res<ProvingGroundConfig>,
    mut stand_ins: Query<(Entity, &mut Transform), With<StandIn>>,
    mut intent: ResMut<StandInIntent>,
    mut commands: Commands,
) {
    let Some(mut scene) = scene else {
        return;
    };
    let Ok((hero, mut transform)) = stand_ins.single_mut() else {
        return;
    };
    let walk = scene.cfg.walk;
    if scene.phase != SteadyPhase::Walk {
        if scene.placed && !std::mem::replace(&mut scene.stopped, true) {
            *intent = StandInIntent::default();
        }
        return;
    }
    if !std::mem::replace(&mut scene.placed, true) {
        let s = &config.stand_in;
        transform.translation = Vec3::new(walk.from.0, s.half_height + s.radius, walk.from.1);
        commands.entity(hero).insert(Teleport);
        info!(
            "PERF steady walk from={:?} to={:?} sprint={}",
            walk.from, walk.to, walk.sprint
        );
    }
    let p = transform.translation;
    let d = Vec2::new(walk.to.0 - p.x, walk.to.1 - p.z);
    if scene.arrived || d.length() <= ARRIVE_M {
        if !std::mem::replace(&mut scene.arrived, true) {
            info!("PERF steady walk arrived at {p:.1}");
        }
        *intent = StandInIntent::default();
        return;
    }
    // Yaw 0 looks along -Z (`StandInIntent`); forward is `axis.y`.
    *intent = StandInIntent {
        axis: Vec2::Y,
        yaw: (-d.x).atan2(-d.y),
        sprint: walk.sprint,
        ..StandInIntent::default()
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::shipped;

    #[test]
    fn phases_follow_the_last_wave_and_the_phase_lengths() {
        let cfg = shipped::<DestructionConfig>("game/destruction.ron")
            .perf
            .steady
            .expect("GATE BROKEN: shipped perf.steady");
        let scene = SteadyScene::new(cfg.clone());
        let hit = 1000;
        let w = hit + u64::from(cfg.waves.last().unwrap().after_steps);
        let (s, i, k) = (
            u64::from(cfg.settle_steps),
            u64::from(cfg.idle_steps),
            u64::from(cfg.walk_steps),
        );
        for (step, phase) in [
            (hit, SteadyPhase::Waves),
            (w, SteadyPhase::Waves),
            (w + 1, SteadyPhase::Settle),
            (w + s, SteadyPhase::Settle),
            (w + s + 1, SteadyPhase::Idle),
            (w + s + i, SteadyPhase::Idle),
            (w + s + i + 1, SteadyPhase::Walk),
            (w + s + i + k, SteadyPhase::Walk),
            (w + s + i + k + 1, SteadyPhase::Done),
        ] {
            assert_eq!(scene.phase_at(hit, step), phase, "step {step}");
        }
        assert_eq!(
            u64::from(cfg.total_steps()),
            w + s + i + k - hit,
            "the scene ends with the walk"
        );
    }
}
