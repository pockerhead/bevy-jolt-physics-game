//! The perf-scene flags of the command line (`--perf-scene`, `--perf-steps`) applied to
//! `destruction.perf`, with the checks between them and the files.

use super::Cli;
use crate::destruction::config::{DestructionConfig, DestructionModel, PerfSceneKind, PerfSteady};

/// Copies `--perf-scene` and `--perf-steps` into `destruction.perf`. Both need `--perf-frames` and
/// the trigger of `perf.collapse`; the laser scene needs `perf.laser`, model D (the beam burns
/// blocks through `DirectHit`) and the follow camera (no `--perf-view`, whose camera hold would
/// fight it); the steady scene needs `perf.steady`, model D and `--perf-steps` covering its steps,
/// and the many-building scene the same of `perf.many`.
pub(crate) fn apply_perf_cli(
    cli: &Cli,
    destruction: &mut DestructionConfig,
    model: DestructionModel,
    vfx_view: Option<&str>,
) -> Result<(), String> {
    if cli.perf_scene.is_none() && cli.perf_steps.is_none() {
        return Ok(());
    }
    if cli.perf_frames.is_none() {
        return Err("--perf-scene and --perf-steps need --perf-frames".into());
    }
    if destruction.perf.collapse.is_none() {
        return Err(
            "--perf-scene and --perf-steps need perf.collapse (their trigger) in destruction.ron"
                .into(),
        );
    }
    if cli.perf_scene == Some(PerfSceneKind::Laser) {
        if destruction.perf.laser.is_none() {
            return Err("--perf-scene laser needs perf.laser in destruction.ron".into());
        }
        if model == DestructionModel::C {
            return Err("--perf-scene laser needs model D (the laser burns model D blocks)".into());
        }
        if let Some(view) = vfx_view {
            return Err(format!(
                "--perf-scene laser follows the hero; --perf-view {view:?} would hold the camera"
            ));
        }
    }
    if cli.perf_scene == Some(PerfSceneKind::Steady) {
        steady_checks(destruction.perf.steady.as_ref(), "steady", cli, model)?;
    }
    if cli.perf_scene == Some(PerfSceneKind::Many) {
        steady_checks(destruction.perf.many.as_ref(), "many", cli, model)?;
    }
    destruction.perf.scene = cli.perf_scene;
    destruction.perf.stop_steps = cli.perf_steps;
    Ok(())
}

/// The checks of a steady-type scene read from `perf.<name>` for `--perf-scene <name>`: the file
/// holds it, model D, and `--perf-steps` covering its steps.
fn steady_checks(
    scene: Option<&PerfSteady>,
    name: &str,
    cli: &Cli,
    model: DestructionModel,
) -> Result<(), String> {
    let Some(scene) = scene else {
        return Err(format!(
            "--perf-scene {name} needs perf.{name} in destruction.ron"
        ));
    };
    if model == DestructionModel::C {
        return Err(format!(
            "--perf-scene {name} needs model D (the census reads the model D piece lifetime)"
        ));
    }
    let total = scene.total_steps();
    if cli.perf_steps.is_none_or(|n| n < total) {
        return Err(format!(
            "--perf-steps <n> must cover the {name} scene's {total} steps, got {:?}",
            cli.perf_steps
        ));
    }
    Ok(())
}
