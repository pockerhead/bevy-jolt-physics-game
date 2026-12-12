//! The command line: `parse_cli` and the `Cli` that `GameSetup::load` applies.

use crate::destruction::config::{DestructionModel, PerfSceneKind, PileSleepMode};
use crate::vfx::config::{VfxMode, parse_perf_view, parse_vfx_mode};

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cli {
    pub seed: Option<u64>,
    pub perf_frames: Option<u32>,
    /// Overrides `model` of `destruction.ron`.
    pub destruction_model: Option<DestructionModel>,
    /// City buildings the windowed perf run undermines with its collapse hit.
    pub perf_undermine: Vec<u32>,
    /// `--vfx`: collapse effects and bloom (`full`, the default), bloom only, or neither.
    pub vfx: Option<VfxMode>,
    /// `--perf-view`: a view of `vfx.ron`'s `measure.views` the perf run holds the camera at.
    pub perf_view: Option<String>,
    /// `--perf-scene`: the scripted perf scene (`burst`, `laser`, `steady` or `many`).
    pub perf_scene: Option<PerfSceneKind>,
    /// `--perf-steps`: fixed steps after the scene's trigger at which the perf run stops.
    pub perf_steps: Option<u32>,
    /// `--pile-sleep`: overrides `pile_sleep.mode` of `destruction.ron`.
    pub pile_sleep: Option<PileSleepMode>,
    /// `--idle-skip <on|off>`: sets `destruction.idle_skip` (the A/B arm of perf runs).
    pub idle_skip: Option<bool>,
}

/// Parses the arguments after the program name: `--seed <u64>`, `--perf-frames <u32 >= 1>`,
/// `--destruction-model <c|d>`, `--perf-undermine <i,j,...>`, `--vfx <full|bloom|off>`,
/// `--perf-view <name>`, `--perf-scene <burst|laser|steady|many>`, `--perf-steps <u32 >= 1>`,
/// `--pile-sleep <off|hold|whole>`, `--idle-skip <on|off>`.
pub fn parse_cli(args: impl Iterator<Item = String>) -> Result<Cli, String> {
    let mut cli = Cli::default();
    let mut args = args;
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--seed" => {
                let v = value()?;
                if cli.seed.is_some() {
                    return Err("--seed given twice".into());
                }
                cli.seed = Some(
                    v.parse()
                        .map_err(|_| format!("--seed expects a u64, got {v:?}"))?,
                );
            }
            "--perf-frames" => {
                let v = value()?;
                if cli.perf_frames.is_some() {
                    return Err("--perf-frames given twice".into());
                }
                let n: u32 = v
                    .parse()
                    .map_err(|_| format!("--perf-frames expects a u32, got {v:?}"))?;
                if n == 0 {
                    return Err("--perf-frames must be >= 1".into());
                }
                cli.perf_frames = Some(n);
            }
            "--destruction-model" => {
                let v = value()?;
                if cli.destruction_model.is_some() {
                    return Err("--destruction-model given twice".into());
                }
                cli.destruction_model = Some(match v.as_str() {
                    "c" | "C" => DestructionModel::C,
                    "d" | "D" => DestructionModel::D,
                    _ => {
                        return Err(format!("--destruction-model expects c or d, got {v:?}"));
                    }
                });
            }
            "--perf-undermine" => {
                let v = value()?;
                if !cli.perf_undermine.is_empty() {
                    return Err("--perf-undermine given twice".into());
                }
                cli.perf_undermine = v
                    .split(',')
                    .map(|i| i.trim().parse::<u32>())
                    .collect::<Result<_, _>>()
                    .map_err(|_| {
                        format!("--perf-undermine expects building indices i,j,..., got {v:?}")
                    })?;
            }
            "--vfx" => {
                let v = value()?;
                if cli.vfx.is_some() {
                    return Err("--vfx given twice".into());
                }
                cli.vfx = Some(parse_vfx_mode(&v)?);
            }
            "--perf-view" => {
                let v = value()?;
                if cli.perf_view.is_some() {
                    return Err("--perf-view given twice".into());
                }
                cli.perf_view = Some(parse_perf_view(&v)?);
            }
            "--perf-scene" => {
                let v = value()?;
                if cli.perf_scene.is_some() {
                    return Err("--perf-scene given twice".into());
                }
                cli.perf_scene = Some(match v.as_str() {
                    "burst" => PerfSceneKind::Burst,
                    "laser" => PerfSceneKind::Laser,
                    "steady" => PerfSceneKind::Steady,
                    "many" => PerfSceneKind::Many,
                    _ => {
                        return Err(format!(
                            "--perf-scene expects burst, laser, steady or many, got {v:?}"
                        ));
                    }
                });
            }
            "--perf-steps" => {
                let v = value()?;
                if cli.perf_steps.is_some() {
                    return Err("--perf-steps given twice".into());
                }
                let n: u32 = v
                    .parse()
                    .map_err(|_| format!("--perf-steps expects a u32, got {v:?}"))?;
                if n == 0 {
                    return Err("--perf-steps must be >= 1".into());
                }
                cli.perf_steps = Some(n);
            }
            "--pile-sleep" => {
                let v = value()?;
                if cli.pile_sleep.is_some() {
                    return Err("--pile-sleep given twice".into());
                }
                cli.pile_sleep = Some(match v.as_str() {
                    "off" => PileSleepMode::Off,
                    "hold" => PileSleepMode::Hold,
                    "whole" => PileSleepMode::Whole,
                    _ => {
                        return Err(format!(
                            "--pile-sleep expects off, hold or whole, got {v:?}"
                        ));
                    }
                });
            }
            "--idle-skip" => {
                let v = value()?;
                if cli.idle_skip.is_some() {
                    return Err("--idle-skip given twice".into());
                }
                cli.idle_skip = Some(match v.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => return Err(format!("--idle-skip expects on or off, got {v:?}")),
                });
            }
            other => {
                return Err(format!(
                    "unknown argument {other:?} (accepted: --seed <u64>, --perf-frames <n>, \
                     --destruction-model <c|d>, --perf-undermine <i,j,...>, \
                     --vfx <full|bloom|off>, --perf-view <name>, --perf-scene <burst|laser|steady|many>, \
                     --perf-steps <n>, --pile-sleep <off|hold|whole>, --idle-skip <on|off>)"
                ));
            }
        }
    }
    Ok(cli)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AppMode;
    use crate::config::{ASSETS_ROOT, GameSetup};
    use std::path::Path;

    fn root() -> &'static Path {
        Path::new(ASSETS_ROOT)
    }

    fn args(list: &[&str]) -> impl Iterator<Item = String> {
        list.iter()
            .map(|s| (*s).to_string())
            .collect::<Vec<_>>()
            .into_iter()
    }

    #[test]
    fn cli_seed_overrides_session_seed() {
        let cli = Cli {
            seed: Some(7),
            perf_frames: Some(600),
            ..Cli::default()
        };
        let setup = GameSetup::load(AppMode::Headless, root(), &cli).unwrap();
        assert_eq!(setup.session.seed, 42);
        assert_eq!(setup.seed, 7);
        assert_eq!(setup.perf_frames, Some(600));
        assert_eq!(
            setup.destruction.model,
            DestructionModel::D,
            "shipped default"
        );
    }

    #[test]
    fn cli_destruction_model_overrides_the_file() {
        let cli = Cli {
            destruction_model: Some(DestructionModel::C),
            ..Cli::default()
        };
        let setup = GameSetup::load(AppMode::Headless, root(), &cli).unwrap();
        assert_eq!(setup.destruction.model, DestructionModel::C);
    }

    #[test]
    fn cli_pile_sleep_overrides_the_file() {
        let load = |mode| {
            let cli = Cli {
                pile_sleep: Some(mode),
                ..Cli::default()
            };
            GameSetup::load(AppMode::Headless, root(), &cli)
        };
        let shipped = GameSetup::load(AppMode::Headless, root(), &Cli::default()).unwrap();
        assert_eq!(
            shipped.destruction.pile_sleep.mode,
            PileSleepMode::Whole,
            "shipped default"
        );
        for mode in [PileSleepMode::Off, PileSleepMode::Hold] {
            assert_eq!(load(mode).unwrap().destruction.pile_sleep.mode, mode);
        }
    }

    #[test]
    fn cli_idle_skip_overrides_the_default() {
        let load = |idle_skip| {
            let cli = Cli {
                idle_skip,
                ..Cli::default()
            };
            GameSetup::load(AppMode::Headless, root(), &cli).unwrap()
        };
        assert!(load(None).destruction.idle_skip, "shipped default");
        assert!(!load(Some(false)).destruction.idle_skip);
        assert!(load(Some(true)).destruction.idle_skip);
    }

    #[test]
    fn vfx_arguments_reach_the_setup() {
        let setup = GameSetup::load(AppMode::Headless, root(), &Cli::default()).unwrap();
        assert_eq!(setup.vfx.mode, VfxMode::Full, "shipped default");
        assert!(setup.render.bloom.is_some(), "bloom ships on");
        let cli = Cli {
            vfx: Some(VfxMode::Off),
            perf_view: Some("mid".into()),
            ..Cli::default()
        };
        let setup = GameSetup::load(AppMode::Headless, root(), &cli).unwrap();
        assert_eq!(setup.vfx.mode, VfxMode::Off);
        assert_eq!(setup.vfx.view.as_deref(), Some("mid"));
        assert!(setup.render.bloom.is_none(), "--vfx off turns bloom off");
        let cli = Cli {
            vfx: Some(VfxMode::Bloom),
            ..Cli::default()
        };
        let setup = GameSetup::load(AppMode::Headless, root(), &cli).unwrap();
        assert!(setup.render.bloom.is_some(), "--vfx bloom keeps bloom");
        let cli = Cli {
            perf_view: Some("nowhere".into()),
            ..Cli::default()
        };
        let msg = GameSetup::load(AppMode::Headless, root(), &cli)
            .err()
            .expect("an unknown --perf-view must be rejected")
            .to_string();
        assert!(msg.contains("vfx.ron") && msg.contains("nowhere"), "{msg}");
    }

    #[test]
    fn perf_scene_flags_reach_the_setup_and_are_checked() {
        let load = |cli: &Cli| GameSetup::load(AppMode::Headless, root(), cli);
        let perf = |scene| Cli {
            perf_frames: Some(100),
            perf_scene: Some(scene),
            perf_steps: Some(2560),
            ..Cli::default()
        };
        let setup = load(&perf(PerfSceneKind::Laser)).unwrap();
        assert_eq!(setup.destruction.perf.scene, Some(PerfSceneKind::Laser));
        assert_eq!(setup.destruction.perf.stop_steps, Some(2560));
        let total = setup
            .destruction
            .perf
            .steady
            .as_ref()
            .expect("GATE BROKEN: shipped perf.steady")
            .total_steps();
        let steady = Cli {
            perf_steps: Some(total),
            perf_view: Some("mid".into()),
            ..perf(PerfSceneKind::Steady)
        };
        let setup = load(&steady).unwrap();
        assert_eq!(setup.destruction.perf.scene, Some(PerfSceneKind::Steady));
        assert_eq!(setup.destruction.perf.stop_steps, Some(total));
        let many_total = setup
            .destruction
            .perf
            .many
            .as_ref()
            .expect("GATE BROKEN: shipped perf.many")
            .total_steps();
        let many = Cli {
            perf_steps: Some(many_total),
            perf_view: Some("inside".into()),
            ..perf(PerfSceneKind::Many)
        };
        let setup = load(&many).unwrap();
        assert_eq!(setup.destruction.perf.scene, Some(PerfSceneKind::Many));
        assert_eq!(setup.destruction.perf.stop_steps, Some(many_total));
        let legacy = load(&Cli {
            perf_frames: Some(100),
            ..Cli::default()
        })
        .unwrap();
        assert_eq!(legacy.destruction.perf.scene, None, "the legacy run");
        assert_eq!(legacy.destruction.perf.stop_steps, None);
        let model_c = Cli {
            destruction_model: Some(DestructionModel::C),
            ..perf(PerfSceneKind::Laser)
        };
        let held = Cli {
            perf_view: Some("mid".into()),
            ..perf(PerfSceneKind::Laser)
        };
        let no_frames = |c: Cli| Cli {
            perf_frames: None,
            ..c
        };
        for (cli, needle) in [
            (no_frames(perf(PerfSceneKind::Burst)), "--perf-frames"),
            (
                no_frames(Cli {
                    perf_scene: None,
                    ..perf(PerfSceneKind::Burst)
                }),
                "--perf-frames",
            ),
            (model_c, "model D"),
            (held, "--perf-view"),
        ] {
            let msg = load(&cli)
                .err()
                .unwrap_or_else(|| panic!("{cli:?} accepted"))
                .to_string();
            assert!(
                msg.contains(needle) && msg.contains("destruction.ron"),
                "{msg}"
            );
        }
        let shipped = load(&Cli::default()).unwrap().destruction;
        let laser = perf(PerfSceneKind::Laser);
        let mut no_laser = shipped.clone();
        no_laser.perf.laser = None;
        let mut no_collapse = shipped.clone();
        no_collapse.perf.collapse = None;
        let mut no_steady = shipped.clone();
        no_steady.perf.steady = None;
        let mut no_many = shipped.clone();
        no_many.perf.many = None;
        let many_short = Cli {
            perf_steps: Some(many_total - 1),
            ..perf(PerfSceneKind::Many)
        };
        let short = Cli {
            perf_steps: Some(total - 1),
            ..perf(PerfSceneKind::Steady)
        };
        let unbounded = Cli {
            perf_steps: None,
            ..perf(PerfSceneKind::Steady)
        };
        for (mut d, cli, model, needle) in [
            (no_laser, &laser, DestructionModel::D, "perf.laser"),
            (
                no_collapse.clone(),
                &laser,
                DestructionModel::D,
                "perf.collapse",
            ),
            (
                no_collapse,
                &perf(PerfSceneKind::Burst),
                DestructionModel::D,
                "perf.collapse",
            ),
            (no_steady, &steady, DestructionModel::D, "perf.steady"),
            (no_many, &many, DestructionModel::D, "perf.many"),
            (shipped.clone(), &many, DestructionModel::C, "model D"),
            (
                shipped.clone(),
                &many_short,
                DestructionModel::D,
                "--perf-steps",
            ),
            (shipped.clone(), &steady, DestructionModel::C, "model D"),
            (shipped.clone(), &short, DestructionModel::D, "--perf-steps"),
            (
                shipped.clone(),
                &unbounded,
                DestructionModel::D,
                "--perf-steps",
            ),
        ] {
            let e = super::super::perf::apply_perf_cli(cli, &mut d, model, None).expect_err(needle);
            assert!(e.contains(needle), "{e}");
        }
    }

    #[test]
    fn cli_parses_and_rejects() {
        assert_eq!(parse_cli(args(&[])).unwrap(), Cli::default());
        assert_eq!(
            parse_cli(args(&["--seed", "7", "--perf-frames", "600"])).unwrap(),
            Cli {
                seed: Some(7),
                perf_frames: Some(600),
                ..Cli::default()
            }
        );
        assert_eq!(
            parse_cli(args(&["--perf-undermine", "759,819"]))
                .unwrap()
                .perf_undermine,
            vec![759, 819]
        );
        assert_eq!(
            parse_cli(args(&["--destruction-model", "d"]))
                .unwrap()
                .destruction_model,
            Some(DestructionModel::D)
        );
        assert_eq!(
            parse_cli(args(&["--vfx", "bloom", "--perf-view", "mid"])).unwrap(),
            Cli {
                vfx: Some(VfxMode::Bloom),
                perf_view: Some("mid".into()),
                ..Cli::default()
            }
        );
        assert_eq!(
            parse_cli(args(&["--perf-scene", "laser", "--perf-steps", "2560"])).unwrap(),
            Cli {
                perf_scene: Some(PerfSceneKind::Laser),
                perf_steps: Some(2560),
                ..Cli::default()
            }
        );
        assert_eq!(
            parse_cli(args(&["--perf-scene", "burst"]))
                .unwrap()
                .perf_scene,
            Some(PerfSceneKind::Burst)
        );
        assert_eq!(
            parse_cli(args(&["--perf-scene", "steady"]))
                .unwrap()
                .perf_scene,
            Some(PerfSceneKind::Steady)
        );
        assert_eq!(
            parse_cli(args(&["--perf-scene", "many"]))
                .unwrap()
                .perf_scene,
            Some(PerfSceneKind::Many)
        );
        assert_eq!(
            parse_cli(args(&["--pile-sleep", "off"]))
                .unwrap()
                .pile_sleep,
            Some(PileSleepMode::Off)
        );
        assert_eq!(
            parse_cli(args(&["--idle-skip", "off"])).unwrap().idle_skip,
            Some(false)
        );
        assert_eq!(
            parse_cli(args(&["--idle-skip", "on"])).unwrap().idle_skip,
            Some(true)
        );
        assert_eq!(
            parse_cli(args(&["--pile-sleep", "hold"]))
                .unwrap()
                .pile_sleep,
            Some(PileSleepMode::Hold)
        );
        assert_eq!(
            parse_cli(args(&["--pile-sleep", "whole"]))
                .unwrap()
                .pile_sleep,
            Some(PileSleepMode::Whole)
        );
        assert_eq!(
            parse_cli(args(&["--seed", "18446744073709551615"]))
                .unwrap()
                .seed,
            Some(u64::MAX)
        );
        for (bad, needle) in [
            (&["--bogus"][..], "unknown argument"),
            (&["--seed"][..], "needs a value"),
            (&["--perf-frames"][..], "needs a value"),
            (&["--seed", "x"][..], "expects a u64"),
            (&["--seed", "-1"][..], "expects a u64"),
            (&["--perf-frames", "1.5"][..], "expects a u32"),
            (&["--perf-frames", "0"][..], ">= 1"),
            (&["--seed", "1", "--seed", "2"][..], "twice"),
            (&["--perf-frames", "1", "--perf-frames", "2"][..], "twice"),
            (&["--destruction-model", "e"][..], "expects c or d"),
            (&["--destruction-model"][..], "needs a value"),
            (&["--perf-undermine", "759,x"][..], "building indices"),
            (
                &["--destruction-model", "c", "--destruction-model", "d"][..],
                "twice",
            ),
            (&["--vfx", "on"][..], "full, bloom or off"),
            (&["--vfx"][..], "needs a value"),
            (&["--vfx", "off", "--vfx", "full"][..], "twice"),
            (&["--perf-view", ""][..], "view name"),
            (&["--perf-view", "mid", "--perf-view", "four"][..], "twice"),
            (
                &["--perf-scene", "tower"][..],
                "burst, laser, steady or many",
            ),
            (&["--perf-scene"][..], "needs a value"),
            (
                &["--perf-scene", "burst", "--perf-scene", "laser"][..],
                "twice",
            ),
            (&["--perf-steps", "x"][..], "expects a u32"),
            (&["--perf-steps", "0"][..], ">= 1"),
            (&["--perf-steps"][..], "needs a value"),
            (&["--perf-steps", "1", "--perf-steps", "2"][..], "twice"),
            (&["--pile-sleep", "on"][..], "off, hold or whole"),
            (&["--pile-sleep"][..], "needs a value"),
            (
                &["--pile-sleep", "off", "--pile-sleep", "hold"][..],
                "twice",
            ),
            (&["--idle-skip", "yes"][..], "on or off"),
            (&["--idle-skip"][..], "needs a value"),
            (&["--idle-skip", "on", "--idle-skip", "off"][..], "twice"),
        ] {
            match parse_cli(args(bad)) {
                Err(e) => assert!(e.contains(needle), "{bad:?}: {e}"),
                Ok(cli) => panic!("{bad:?} accepted as {cli:?}"),
            }
        }
    }
}
