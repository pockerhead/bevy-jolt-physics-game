//! Shared machinery of the breakable-building gates (`tests/building.rs`) and their sabotage tests
//! (`tests/building_sabotage.rs`): the gate bounds and the `check_*` functions, each returning every
//! violated law.
#![allow(dead_code)]

use crate::common::building::{
    BuildingScene, Laws, Member, SHIPPED, build_pile, centroid_y, design_pose, expected_trigger,
    lowest_corner_y, member_setup, roof_slabs, wait_asleep, wake_set,
};
use crate::common::{c_setup, single, steps};
use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use game::config::GameSetup;
use game::proving_ground::building::{
    ArmReason, BuildingAction, BuildingBlock, BuildingBond, ProvingBuilding, trigger_columns,
};
use game::proving_ground::config::{BuildingSource, FIXED_BODIES};
use game::proving_ground::{GroundCollider, ProvingGroundConfig};
use oxijolt_bevy::{
    BreakableJoint, FixedJoint, JoltEntities, JoltWorld, PhysicsPaused, ownership_report,
};
use std::collections::BTreeSet;
use structure::{BlockKind, BondEnd};

/// Intact window of the corpus: 10 s at 64 Hz. t10x1x1 and t10x1x3 sleep at 10-20 s and stay
/// unchanged to 120 s (`probe_intact_long`).
const INTACT_STEPS: u64 = 640;
/// Intact window of the shipped tower: 60 s at 64 Hz. Not a lifetime either: the measured lifetime
/// of the shipped 10x3x3 tower is ~103 s. Left alone it never sleeps, its top-floor windows creep
/// (largest drift 35 mm at 10 s, 76 mm at 60 s, 258 mm at 100 s; largest sag 57.6 mm, in the first
/// 10 s) and its first facade welds break at step 6614 (103 s). This is the creep of variant A,
/// recorded for S2b, where model C (static compound) replaces this building.
const SHIPPED_INTACT_STEPS: u64 = 3840;
/// Largest sag of any block below its design height in the intact window, m. Measured worst
/// 74.7 mm (t10x1x1, shipped weld solver 40/2) x 1.5, rounded up to 5 mm.
const SAG_BOUND: f32 = 0.115;
/// Largest horizontal displacement of any block in the intact window, m. Measured worst 229.7 mm
/// (t10x1x1, the slender tower leans) x 1.5, rounded up to 5 mm.
const DRIFT_BOUND: f32 = 0.345;
/// Step of the spike's readout (t = 5 s) and its bounds: the spike's own sag max 78.7 mm and drift
/// 43.6 mm (`docs/research/destruction-spike.md`, solver 10/2) x 1.25 for 60 -> 64 Hz, oxijolt 1.4
/// -> 1.5 and density 2400 -> 2274.6 kg/m³. Measured here 73.1 / 45.9 mm.
const SPIKE_STEP: u64 = 320;
const SPIKE_SAG_MAX: f32 = 0.0787 * 1.25;
const SPIKE_DRIFT: f32 = 0.0436 * 1.25;
/// Trigger time when the building never sleeps first: 6 s after creation.
const NO_SLEEP_TRIGGER: u64 = 384;
/// Longest run after the trigger: 30 s (the slowest member settles at 19.8 s or keeps creeping).
const AFTER_TRIGGER_CAP: u64 = 1920;
/// Every block bonded (block to block) to a removed column wakes within this many steps of the
/// trigger's `Prepare`. Measured worst 7 steps (t5x3x3) x 2.
const WAKE_STEPS: u64 = 14;
/// "Removing the support breaks joints".
const MIN_BREAKS: usize = 1;
/// Smallest mass-weighted centroid drop of a collapse, in floor heights (harness bound: a quarter
/// floor, about ten times the intact sag). Measured 2.0-17.6 m on the falling members.
const CENTROID_DROP_FLOORS: f32 = 0.25;
/// Most welds the standing member may break under the trigger: measured 56 (t3x2x2) x 1.5.
const STANDING_MAX_BREAKS: usize = 84;
/// Depth past the contact bound a block reaches in motion, m, x 1.5 the measured worst
/// (`probe_trigger_ladder_lines3` in `tests/probes/building_probe.rs`): welded blocks 0.175 m (weld error under the falling
/// mass, t10x3x3_axis30), free blocks 0.232 m (debris crushed under the mass, t10x1x3).
const WELDED_ALLOWANCE: f32 = 0.263;
const FREE_ALLOWANCE: f32 = 0.348;
/// Depth past the rest bound of a sleeping block at the end, m: measured 0.0015 m (shipped) x 1.5.
const REST_ALLOWANCE: f32 = 0.00225;
/// Rest margin on top of the penetration slop, m (the box gate's `REST_MARGIN`).
const REST_MARGIN: f32 = 0.005;

fn floors_and_height(setup: &GameSetup) -> (u32, f32) {
    match setup.proving_ground.building.source {
        BuildingSource::Tower {
            floors,
            floor_height,
            ..
        } => (floors, floor_height),
        BuildingSource::City { .. } => panic!("GATE BROKEN: the corpus needs towers"),
    }
}

/// Sleep within the window was measured for towers of at most 5 floors and for the spike geometry
/// (no facade); the 10-floor facade towers keep creeping.
fn expects_sleep(setup: &GameSetup) -> bool {
    floors_and_height(setup).0 <= 5 || setup.structure.facade.is_none()
}

/// The setup of a corpus member as the gates run it: the spike geometry gets the world solver,
/// the spike's own (its anchor compares like with like).
pub fn gate_setup(base: &GameSetup, member: Member) -> GameSetup {
    let mut setup = member_setup(base, member);
    if !member.facade {
        setup.proving_ground.building.solver = None;
    }
    setup
}

/// Sets every armed weld whose limits differ from `to` to `to`.
pub fn set_limits(world: &mut World, to: BreakableJoint) {
    for mut joint in world
        .query_filtered::<&mut BreakableJoint, With<BuildingBond>>()
        .iter_mut(world)
    {
        if *joint != to {
            *joint = to;
        }
    }
}

fn despawn_bonds(world: &mut World) {
    let bonds: Vec<Entity> = world
        .query_filtered::<Entity, With<BuildingBond>>()
        .iter(world)
        .collect();
    for bond in bonds {
        world.despawn(bond);
    }
}

// ---- gate 1: spawn mapping ----------------------------------------------------------------------

pub struct SpawnReport {
    pub blocks: usize,
    pub bonds: usize,
    pub reason: ArmReason,
}

/// Paused spawn: bodies exist natively but have not stepped, so the pose law is exact. Then the
/// welds arm and their limits are checked.
pub fn check_spawn(
    setup: GameSetup,
    sabotage: impl FnOnce(&mut World),
) -> Result<SpawnReport, String> {
    let structure_cfg = setup.structure.clone();
    let confirm_steps = setup.proving_ground.building.confirm_steps;
    let mut scene = BuildingScene::empty(setup, 1);
    scene.app.insert_resource(PhysicsPaused(true));
    let (prepares, step) = (scene.diagnostics().prepares(), scene.steps());
    let (sx, sz) = scene
        .app
        .world()
        .resource::<ProvingGroundConfig>()
        .stand_in
        .start;
    scene.app.world_mut().write_message(BuildingAction::Spawn {
        focus: Vec2::new(sx, sz),
    });
    scene.update_paused();
    sabotage(scene.app.world_mut());
    scene.update_paused();
    scene.created_step = scene.steps() + 1;
    let mut laws = Laws::default();
    laws.check(
        scene.diagnostics().prepares() > prepares && scene.steps() == step,
        || "GATE BROKEN: the paused updates did not prepare without stepping".into(),
    );
    let live = scene.live().clone();
    let (blocks, bonds) = (live.structure.blocks(), live.structure.bonds());
    for (i, native) in scene.natives().into_iter().enumerate() {
        let Some(n) = native else {
            laws.check(false, || format!("block {i}: no native body"));
            continue;
        };
        let b = &blocks[i];
        let (center, rotation) = design_pose(&live, i);
        let mass = n.mass.unwrap_or(f32::NAN);
        laws.check((mass - b.mass).abs() <= 1e-6 * b.mass, || {
            format!("block {i}: native mass {mass} != {}", b.mass)
        });
        let friction = structure_cfg.materials.get(b.material).friction;
        laws.check(n.friction == friction, || {
            format!("block {i}: native friction {} != {friction}", n.friction)
        });
        laws.check(n.position.distance(center) <= 1e-4, || {
            format!("pose: block {i} at {} != {center}", n.position)
        });
        laws.check(n.rotation.dot(rotation).abs() >= 1.0 - 1e-5, || {
            format!("pose: block {i} rotation {} != {rotation}", n.rotation)
        });
    }
    let ground = single::<With<GroundCollider>>(&mut scene.app, "ground collider");
    let entities = live.bonds.clone();
    let handles = scene
        .app
        .world_mut()
        .run_system_once(move |j: JoltEntities| {
            entities
                .iter()
                .map(|&e| j.joint_of(e).is_some())
                .collect::<Vec<_>>()
        })
        .expect("GATE BROKEN: JoltEntities");
    laws.check(live.bonds.len() == bonds.len(), || {
        format!(
            "{} bond entities for {} bonds",
            live.bonds.len(),
            bonds.len()
        )
    });
    let world = scene.app.world();
    for (i, (bond, &entity)) in bonds.iter().zip(&live.bonds).enumerate() {
        let joint = world.get::<FixedJoint>(entity);
        let ground_ok = match bond.b {
            BondEnd::Ground => joint.is_some_and(|j| j.body1 == ground),
            BondEnd::Block(_) => joint.is_some(),
        };
        laws.check(ground_ok, || {
            format!("bond {i}: weld missing or not on the ground")
        });
        laws.check(handles[i], || format!("bond {i}: no native constraint"));
        laws.check(world.get::<BreakableJoint>(entity).is_none(), || {
            format!("bond {i}: armed before the building settled")
        });
    }
    laws.check(scene.creation_failed_count == 0, || {
        format!("{} JointCreationFailed", scene.creation_failed_count)
    });
    // Unpaused: the welds arm once the building sleeps or after `arm_after_steps`.
    scene.app.insert_resource(PhysicsPaused(false));
    let cap = u64::from(
        scene
            .app
            .world()
            .resource::<ProvingGroundConfig>()
            .building
            .arm_after_steps,
    );
    while scene.live().armed.is_none() && scene.stepped() <= cap + 1 {
        scene.update();
    }
    let Some(armed) = scene.live().armed else {
        laws.check(false, || "never armed".into());
        return laws.result(SpawnReport {
            blocks: blocks.len(),
            bonds: bonds.len(),
            reason: ArmReason::Collapse,
        });
    };
    let world = scene.app.world();
    for (i, (bond, &entity)) in bonds.iter().zip(&live.bonds).enumerate() {
        let got = world.get::<BreakableJoint>(entity).copied();
        let ok = got.is_some_and(|j| {
            j.max_force.to_bits() == bond.max_force.to_bits()
                && j.max_torque == f32::INFINITY
                && j.confirm_steps == confirm_steps
        });
        laws.check(ok, || {
            format!("bond {i}: limits {got:?}, want force {}", bond.max_force)
        });
    }
    scene.update();
    if armed.reason == ArmReason::Timeout {
        let visited = scene.diagnostics().breakables_visited();
        laws.check(visited == bonds.len(), || {
            format!(
                "breakables_visited {visited} != {} after a timeout arming",
                bonds.len()
            )
        });
    }
    laws.result(SpawnReport {
        blocks: blocks.len(),
        bonds: bonds.len(),
        reason: armed.reason,
    })
}

// ---- gate 2: ownership --------------------------------------------------------------------------

/// Spawn, clear, spawn, spawn (replace), clear; one update after each. `blocks_only_clear` is
/// the sabotage: the clears despawn only the block entities (test-side).
pub fn check_ownership(base: &GameSetup, blocks_only_clear: bool) -> Result<(), String> {
    let mut scene = BuildingScene::empty(member_setup(base, SHIPPED), 2);
    let (sx, sz) = base.proving_ground.stand_in.start;
    let spawn = BuildingAction::Spawn {
        focus: Vec2::new(sx, sz),
    };
    let mut laws = Laws::default();
    for (label, action) in [
        ("spawn", spawn),
        ("clear", BuildingAction::Clear),
        ("spawn", spawn),
        ("replace", spawn),
        ("clear", BuildingAction::Clear),
    ] {
        let orphaned = scene.orphaned_count;
        if blocks_only_clear && action == BuildingAction::Clear {
            let world = scene.app.world_mut();
            let live = world.resource_mut::<ProvingBuilding>().live.take();
            for block in live.map(|l| l.blocks).unwrap_or_default() {
                world.despawn(block);
            }
            scene.update();
        } else {
            scene.act(action);
        }
        scene.update();
        let live_blocks = scene
            .app
            .world()
            .resource::<ProvingBuilding>()
            .live
            .as_ref()
            .map_or(0, |l| l.blocks.len());
        let report = ownership_report(scene.app.world_mut()).expect("GATE BROKEN: no JoltWorld");
        laws.check(report.is_settled(), || {
            format!("{label}: ownership not settled: {report:?}")
        });
        let bodies = scene.app.world().resource::<JoltWorld>().body_count() as usize;
        laws.check(bodies == FIXED_BODIES as usize + live_blocks, || {
            format!("{label}: {bodies} native bodies, want {FIXED_BODIES} + {live_blocks}")
        });
        let world = scene.app.world_mut();
        let bond_entities = world.query::<&BuildingBond>().iter(world).count();
        let block_entities = world.query::<&BuildingBlock>().iter(world).count();
        laws.check(block_entities == live_blocks, || {
            format!("{label}: {block_entities} BuildingBlock entities, want {live_blocks}")
        });
        if label != "spawn" {
            laws.check(scene.orphaned_count == orphaned, || {
                format!("{label}: {} JointOrphaned", scene.orphaned_count - orphaned)
            });
        }
        if label == "clear" {
            laws.check(bond_entities == 0, || {
                format!("{label}: {bond_entities} BuildingBond entities left")
            });
        }
    }
    laws.result(())
}

// ---- gate 3: intact corpus ----------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub enum IntactSabotage {
    None,
    /// Every armed weld gets `{ 1 N, 1 N·m, 1 step }`.
    TinyLimits,
    /// Every armed weld gets `max_force: 0` (invalid: rejected, never breaks).
    ZeroForce,
    /// Every weld is despawned before the building's `Prepare`.
    NoWelds,
}

pub struct IntactReport {
    /// Roof sag max and drift at t = 5 s of the spike geometry, m.
    pub spike: Option<(f32, f32)>,
    pub sag: f32,
    pub drift: f32,
    pub asleep: bool,
    pub reason: ArmReason,
}

pub fn intact_steps(member: Member) -> u64 {
    if member.name == SHIPPED.name {
        SHIPPED_INTACT_STEPS
    } else {
        INTACT_STEPS
    }
}

pub fn check_intact(member: Member, sabotage: IntactSabotage) -> Result<IntactReport, String> {
    let (setup, window) = (gate_setup(&c_setup(), member), intact_steps(member));
    let facade = setup.structure.facade.is_some();
    let sleeps = expects_sleep(&setup);
    let mut scene = BuildingScene::spawn_with(setup, 1, |world| {
        if let IntactSabotage::NoWelds = sabotage {
            despawn_bonds(world);
        }
    });
    let live = scene.live().clone();
    let n = live.blocks.len();
    let design: Vec<(Vec3, Quat)> = (0..n).map(|i| design_pose(&live, i)).collect();
    let roof = roof_slabs(&live);
    let mut laws = Laws::default();
    let (mut sag, mut drift) = (0.0f32, 0.0f32);
    let mut visited = None;
    let mut asleep;
    let mut spike = None;
    loop {
        match sabotage {
            IntactSabotage::TinyLimits => set_limits(
                scene.app.world_mut(),
                BreakableJoint {
                    max_force: 1.0,
                    max_torque: 1.0,
                    confirm_steps: 1,
                },
            ),
            IntactSabotage::ZeroForce => set_limits(
                scene.app.world_mut(),
                BreakableJoint {
                    max_force: 0.0,
                    max_torque: f32::INFINITY,
                    confirm_steps: 1,
                },
            ),
            _ => {}
        }
        if visited.is_none()
            && let Some(a) = scene.live().armed
            && scene.steps() > a.step
        {
            visited = Some((a.reason, scene.diagnostics().breakables_visited()));
        }
        let natives = scene.natives();
        let stepped = scene.stepped();
        let mut all_asleep = true;
        let mut spike_drift = 0.0f32;
        for (i, native) in natives.iter().enumerate() {
            let Some(b) = native else {
                laws.check(false, || format!("block {i} lost its native body"));
                continue;
            };
            all_asleep &= !b.active;
            sag = sag.max(design[i].0.y - b.position.y);
            let shift = (b.position - design[i].0).xz().length();
            drift = drift.max(shift);
            spike_drift = spike_drift.max(shift);
        }
        asleep = all_asleep;
        if !facade && stepped == SPIKE_STEP {
            let roof_sag = roof
                .iter()
                .filter_map(|&i| natives[i].map(|b| design[i].0.y - b.position.y))
                .fold(0.0f32, f32::max);
            laws.check(roof_sag <= SPIKE_SAG_MAX, || {
                format!("spike anchor: roof sag {roof_sag} m > {SPIKE_SAG_MAX} at t = 5 s")
            });
            laws.check(spike_drift <= SPIKE_DRIFT, || {
                format!("spike anchor: drift {spike_drift} m > {SPIKE_DRIFT} at t = 5 s")
            });
            spike = Some((roof_sag, spike_drift));
        }
        if stepped >= window {
            break;
        }
        scene.update();
    }
    if let Some(mismatch) = scene.break_record_mismatch() {
        laws.check(false, || mismatch);
    }
    let live = scene.live();
    laws.check(live.broken.is_empty(), || {
        format!(
            "{} welds broke, first {:?}",
            live.broken.len(),
            live.broken.first()
        )
    });
    laws.check(scene.rejected_count == 0, || {
        format!("{} BreakableJointRejected", scene.rejected_count)
    });
    laws.check(scene.creation_failed_count == 0, || {
        format!("{} JointCreationFailed", scene.creation_failed_count)
    });
    let incomplete = scene.diagnostics().incomplete_steps();
    laws.check(incomplete == 0, || format!("{incomplete} incomplete steps"));
    let Some((reason, visited)) = visited else {
        laws.check(false, || "never armed in the window".into());
        return laws.result(IntactReport {
            spike,
            sag,
            drift,
            asleep,
            reason: ArmReason::Collapse,
        });
    };
    // A building armed asleep has no evaluated weld until something wakes it.
    if reason == ArmReason::Timeout {
        laws.check(visited == live.bonds.len(), || {
            format!(
                "breakables_visited {visited} != {} bonds after arming",
                live.bonds.len()
            )
        });
    }
    if facade {
        laws.check(sag <= SAG_BOUND, || format!("sag {sag} m > {SAG_BOUND}"));
        laws.check(drift <= DRIFT_BOUND, || {
            format!("drift {drift} m > {DRIFT_BOUND}")
        });
    }
    if sleeps {
        laws.check(asleep, || "not every block asleep at the end".into());
    }
    if !facade {
        laws.check(spike.is_some(), || {
            "GATE broken: no spike readout at t = 5 s".into()
        });
    }
    laws.result(IntactReport {
        spike,
        sag,
        drift,
        asleep,
        reason,
    })
}

// ---- gate 4: collapse corpus --------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
pub struct CollapseOptions {
    /// Sabotage: every weld limit infinite.
    pub unbreakable: bool,
    /// The box-cap pile is built beside the building before the trigger.
    pub pile: bool,
    /// The member is expected to stay up (`STANDING`).
    pub stands: bool,
    /// Sabotage: the trigger's columns are recorded as removed at once but despawned (with their
    /// welds) only `WAKE_STEPS` steps later.
    pub late_removal: bool,
    /// Sabotage: right after the trigger one remaining ground-floor column is teleported 2 m down.
    pub sink_column: bool,
}

#[derive(Debug)]
pub struct CollapseReport {
    pub removed: usize,
    pub broken: usize,
    pub drop: f32,
    pub wake: u64,
    pub min_margin: f32,
    pub settled: Option<u64>,
}

pub fn check_collapse(
    base: &GameSetup,
    setup: GameSetup,
    o: CollapseOptions,
) -> Result<CollapseReport, String> {
    let (_, floor_height) = floors_and_height(&setup);
    let sleeps = expects_sleep(&setup) && !o.pile;
    let trigger = setup.proving_ground.building.trigger;
    let slop = setup.physics.penetration_slop;
    let g = -setup.physics.gravity.1;
    let mut scene = BuildingScene::empty(setup, 1);
    scene.unbreakable = o.unbreakable;
    scene.spawn_building();
    let dt = scene
        .app
        .world()
        .resource::<Time<Fixed>>()
        .timestep()
        .as_secs_f32();
    if o.pile {
        build_pile(&mut scene, base);
    }
    let mut laws = Laws::default();
    let cap = scene.stepped() + NO_SLEEP_TRIGGER;
    let slept = wait_asleep(&mut scene, if o.pile { cap } else { NO_SLEEP_TRIGGER });
    laws.check(!sleeps || slept.is_some(), || {
        "did not sleep before the trigger".into()
    });
    let before = scene.natives();
    let p = if o.late_removal {
        let world = scene.app.world_mut();
        let mut building = world.resource_mut::<ProvingBuilding>();
        let live = building
            .live
            .as_mut()
            .expect("GATE BROKEN: no live building");
        live.removed = trigger_columns(&live.structure, trigger);
        scene.steps() + 1
    } else {
        scene.trigger()
    };
    let live = scene.live().clone();
    if o.sink_column {
        let column = (0..live.blocks.len())
            .find(|&i| {
                let b = &live.structure.blocks()[i];
                b.kind == BlockKind::Column && b.level == 0 && !live.removed.contains(&(i as u32))
            })
            .expect("GATE BROKEN: no remaining ground-floor column");
        let world = scene.app.world_mut();
        world
            .get_mut::<Transform>(live.blocks[column])
            .unwrap()
            .translation
            .y -= 2.0;
    }
    let removed = live.removed.clone();
    let expected = expected_trigger(&live, trigger);
    laws.check(removed == expected, || {
        format!("removed {removed:?}, want the trigger's columns {expected:?}")
    });
    let start_y = centroid_y(&live, &before, &removed);
    let wake = wake_set(&live, &removed);
    let blocks = live.structure.blocks();
    let reach: Vec<f32> = blocks.iter().map(|b| b.half_extents.length()).collect();
    let gone: BTreeSet<u32> = removed
        .iter()
        .flat_map(|&b| live.structure.neighbours(b).iter().map(|&(_, bond)| bond))
        .collect();
    let mut first_active: Vec<Option<u64>> = vec![None; blocks.len()];
    let mut prev_speed = vec![0.0f32; blocks.len()];
    let mut min_margin = f32::INFINITY;
    let mut settled = None;
    let mut last = Vec::new();
    let mut record_ok = true;
    while steps(&scene.app) < p + AFTER_TRIGGER_CAP {
        if o.late_removal && steps(&scene.app) == p + WAKE_STEPS {
            let world = scene.app.world_mut();
            for &c in &removed {
                for &(_, bond) in live.structure.neighbours(c) {
                    world.try_despawn(live.bonds[bond as usize]).ok();
                }
                world.despawn(live.blocks[c as usize]);
            }
        }
        scene.update();
        let step = scene.steps();
        let natives = scene.natives();
        if record_ok && let Some(mismatch) = scene.break_record_mismatch() {
            record_ok = false;
            laws.check(false, || format!("step {step}: {mismatch}"));
        }
        let broken: BTreeSet<u32> = scene.live().broken.iter().map(|b| b.bond).collect();
        let mut all_asleep = true;
        for (i, n) in natives.iter().enumerate() {
            let Some(n) = n else {
                laws.check(removed.contains(&(i as u32)), || {
                    format!("block {i} lost its body")
                });
                continue;
            };
            laws.check(!removed.contains(&(i as u32)), || {
                format!("removed block {i} has a body")
            });
            all_asleep &= !n.active;
            if n.active && first_active[i].is_none() {
                first_active[i] = Some(step - p);
            }
            let speed = n.linear.length() + n.angular.length() * reach[i];
            let s = speed.max(prev_speed[i]);
            prev_speed[i] = speed;
            let corner = lowest_corner_y(n.position, n.rotation, blocks[i].half_extents);
            let welded = live
                .structure
                .neighbours(i as u32)
                .iter()
                .any(|&(_, bond)| !broken.contains(&bond) && !gone.contains(&bond));
            let allowance = if welded {
                WELDED_ALLOWANCE
            } else {
                FREE_ALLOWANCE
            };
            let margin = corner + slop + s * dt + g * dt * dt + REST_MARGIN + allowance;
            min_margin = min_margin.min(margin);
            laws.check(margin >= 0.0, || {
                format!("step {step}: block {i} (welded {welded}) lowest corner {corner} m under the bound")
            });
        }
        if step == p + WAKE_STEPS {
            for &i in &wake {
                laws.check(first_active[i].is_some(), || {
                    format!(
                        "block {i} bonded to a removed column not awake within {WAKE_STEPS} steps"
                    )
                });
            }
        }
        last = natives;
        if all_asleep && step > p + WAKE_STEPS {
            settled = Some(step - p);
            break;
        }
    }
    for (i, (n, b)) in last.iter().zip(blocks).enumerate() {
        if let Some(n) = n.filter(|n| !n.active) {
            let corner = lowest_corner_y(n.position, n.rotation, b.half_extents);
            laws.check(corner + slop + REST_MARGIN + REST_ALLOWANCE >= 0.0, || {
                format!("block {i} rests at lowest corner {corner} m under the rest bound")
            });
        }
    }
    if record_ok && let Some(mismatch) = scene.break_record_mismatch() {
        laws.check(false, || mismatch);
    }
    let live = scene.live();
    let broken = live.broken.iter().filter(|b| b.step >= p).count();
    let drop = start_y - centroid_y(live, &last, &removed);
    let bound = CENTROID_DROP_FLOORS * floor_height;
    if o.stands {
        laws.check(drop <= bound, || {
            format!("centroid dropped {drop} m > {bound} (expected to stand)")
        });
        laws.check(broken <= STANDING_MAX_BREAKS, || {
            format!("{broken} welds broke > {STANDING_MAX_BREAKS} (expected to stand)")
        });
    } else {
        laws.check(broken >= MIN_BREAKS, || {
            format!("{broken} welds broke after the trigger < {MIN_BREAKS}")
        });
        laws.check(drop >= bound, || {
            format!("centroid dropped {drop} m < {bound}")
        });
    }
    let incomplete = scene.diagnostics().incomplete_steps();
    laws.check(incomplete == 0, || {
        format!("{incomplete} incomplete steps (dropped contacts)")
    });
    let wake_max = wake
        .iter()
        .filter_map(|&i| first_active[i])
        .max()
        .unwrap_or(0);
    laws.result(CollapseReport {
        removed: removed.len(),
        broken,
        drop,
        wake: wake_max,
        min_margin,
        settled,
    })
}

// ---- gate 5: half capacity ----------------------------------------------------------------------

/// The shipped building collapsing beside the box-cap pile with both buffers divided by `divisor`.
pub fn pile_collapse(divisor: u32) -> Result<CollapseReport, String> {
    let base = c_setup();
    let mut setup = gate_setup(&base, SHIPPED);
    setup.physics.max_contact_constraints /= divisor;
    setup.physics.max_body_pairs /= divisor;
    let o = CollapseOptions {
        pile: true,
        ..Default::default()
    };
    check_collapse(&base, setup, o)
}
