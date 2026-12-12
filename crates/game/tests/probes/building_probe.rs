//! Measurement probes of the proving-ground building (variant A of the destruction spike). They
//! print `PROBE ...` lines and assert only harness conditions; the numbers they measure go into the
//! RON comments and the gate constants of `tests/building.rs`.
//!
//! Run one at a time, in release:
//! `cargo test -p game --release --test probes -- --ignored --nocapture --test-threads 1 building_probe::<name>`
//! and extract with `grep -o "PROBE .*"`. Step times are only meaningful with `--test-threads 1`.

use crate::common;

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use common::building::{
    BuildingScene, COLLAPSE_CORPUS, INTACT_CORPUS, Member, Native, SHIPPED, SPIKE, SolverVariant,
    centroid_y, design_pose, lowest_corner_y, member_setup, pile_center, roof_slabs, wait_asleep,
    wake_set,
};
use common::c_setup;
use game::config::GameSetup;
use game::perf::percentiles;
use game::proving_ground::building::source_building;
use game::proving_ground::config::{CollapseTrigger, WeldSolver};
use game::proving_ground::{ProvingBox, ProvingGroundAction};
use oxijolt_bevy::{JointImpulse, JointImpulses};
use std::collections::BTreeSet;
use std::time::Instant;
use structure::BondKind;

/// Steps of the intact window: 10 s at 64 Hz.
const INTACT_STEPS: u64 = 640;
/// Step of the spike's sag and drift readout: t = 5 s at 64 Hz.
const SPIKE_STEP: u64 = 320;
/// Trigger step when the building never sleeps: 6 s.
const NO_SLEEP_TRIGGER: u64 = 384;
/// Steps run after the trigger: 20 s.
const AFTER_TRIGGER_STEPS: u64 = 1280;
/// Rest margin on top of the penetration slop, m (the box gate's `REST_MARGIN`).
const REST_MARGIN: f32 = 0.005;
/// Box speed under which the pile counts as resting, m/s (the box gate's `REST_SPEED`).
const REST_SPEED: f32 = 0.05;
/// Batches of the worst pile at the box cap (32 x 64 = 2048 boxes, `max_boxes`).
const PILE_BATCHES: u32 = 32;
/// Rest window of the pile after the last batch, s (the box gate's `PILE_REST_SECONDS`).
const PILE_REST_SECONDS: f32 = 40.0;

const SHIPPED_SOLVER: SolverVariant = SolverVariant {
    name: "shipped",
    weld: None,
    substeps: None,
};
const fn weld(name: &'static str, velocity_steps: u8, position_steps: u8) -> SolverVariant {
    SolverVariant {
        name,
        weld: Some(WeldSolver {
            priority: 0,
            velocity_steps,
            position_steps,
        }),
        substeps: None,
    }
}

/// Solver variants, cheapest first (substeps stay 1: facade towers go unstable with substeps,
/// slice-2 load probe).
const VARIANTS: [SolverVariant; 5] = [
    SHIPPED_SOLVER,
    weld("weld_vel20_pos2", 20, 2),
    weld("weld_vel20_pos10", 20, 10),
    weld("weld_vel40_pos2", 40, 2),
    weld("weld_vel40_pos10", 40, 10),
];

fn mm(m: f32) -> f32 {
    m * 1e3
}

fn all_natives(scene: &mut BuildingScene) -> Vec<Native> {
    scene
        .natives()
        .into_iter()
        .enumerate()
        .map(|(i, n)| n.unwrap_or_else(|| panic!("GATE BROKEN: block {i} has no native body")))
        .collect()
}

fn generate_us(setup: &GameSetup) -> f64 {
    let building = source_building(
        &setup.proving_ground.building,
        None,
        &setup.structure,
        Vec2::ZERO,
    )
    .expect("GATE BROKEN: source");
    let start = Instant::now();
    let s = structure::generate(&building, &setup.structure).expect("GATE BROKEN: generate");
    let us = start.elapsed().as_secs_f64() * 1e6;
    assert!(!s.blocks().is_empty());
    us
}

// ---- intact corpus ------------------------------------------------------------------------------

fn intact_run(base: &GameSetup, member: Member, variant: SolverVariant) {
    let mut setup = member_setup(base, member);
    variant.apply(&mut setup);
    let generate_us = generate_us(&setup);
    let mut scene = BuildingScene::spawn(setup, 1);
    let live = scene.live().clone();
    let n = live.blocks.len();
    let design: Vec<(Vec3, Quat)> = (0..n).map(|i| design_pose(&live, i)).collect();
    let roof = roof_slabs(&live);
    let blocks = live.structure.blocks();
    let (mut sag_roof, mut sag_all, mut drift, mut tilt) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let mut asleep_at = None;
    let mut spike = None;
    let mut step_ms = Vec::new();
    let mut visited_after_arm = None;
    loop {
        if visited_after_arm.is_none()
            && let Some(a) = scene.live().armed
            && scene.steps() > a.step
        {
            visited_after_arm = Some(scene.diagnostics().breakables_visited());
        }
        let natives = all_natives(&mut scene);
        let stepped = scene.stepped();
        let sag = |i: usize| design[i].0.y - natives[i].position.y;
        let shift = |i: usize| (natives[i].position - design[i].0).xz().length();
        for i in 0..n {
            sag_all = sag_all.max(sag(i));
            drift = drift.max(shift(i));
            if blocks[i].kind.is_facade() {
                tilt = tilt.max(natives[i].rotation.angle_between(design[i].1).to_degrees());
            }
        }
        for &i in &roof {
            sag_roof = sag_roof.max(sag(i));
        }
        if stepped == SPIKE_STEP {
            let roof_sags: Vec<f32> = roof.iter().map(|&i| sag(i)).collect();
            let max = roof_sags.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mean = roof_sags.iter().sum::<f32>() / roof_sags.len() as f32;
            let d = (0..n).map(shift).fold(0.0, f32::max);
            spike = Some((max, mean, d));
        }
        if asleep_at.is_none() && natives.iter().all(|b| !b.active) {
            asleep_at = Some(stepped);
        }
        step_ms.push(scene.diagnostics().last_step_duration().as_secs_f32() * 1e3);
        if stepped >= INTACT_STEPS {
            break;
        }
        scene.update();
    }
    let live = scene.live();
    let armed = live
        .armed
        .expect("GATE BROKEN: not armed within the window");
    let first_break = live.broken.first().map(|b| {
        let bond = &live.structure.bonds()[b.bond as usize];
        format!("{}:{:?}", b.step + 1 - scene.created_step, bond.kind)
    });
    let p = percentiles(&step_ms);
    let (spike_max, spike_mean, spike_drift) = spike.expect("GATE BROKEN: no step 320 readout");
    println!(
        "PROBE intact member={} variant={} blocks={} bonds={} armed_at_step={} armed_reason={:?} \
         visited_after_arm={} broken={} first_break={} rejected={} creation_failed={} incomplete={} max_sag_roof_mm={:.1} max_sag_all_mm={:.1} \
         max_drift_mm={:.1} max_facade_tilt_deg={:.3} asleep_at_step={} step_p50_ms={:.3} step_p95_ms={:.3} \
         generate_us={:.0} t5_roof_sag_max_mm={:.1} t5_roof_sag_mean_mm={:.1} t5_drift_mm={:.1}",
        member.name,
        variant.name,
        n,
        live.bonds.len(),
        armed.step + 1 - scene.created_step,
        armed.reason,
        visited_after_arm.map_or("-".into(), |v| v.to_string()),
        live.broken.len(),
        first_break.unwrap_or_else(|| "-".into()),
        scene.rejected_count,
        scene.creation_failed_count,
        scene.diagnostics().incomplete_steps(),
        mm(sag_roof),
        mm(sag_all),
        mm(drift),
        tilt,
        asleep_at.map_or("never".into(), |s| s.to_string()),
        p.p50,
        p.p95,
        generate_us,
        mm(spike_max),
        mm(spike_mean),
        mm(spike_drift),
    );
}

#[test]
#[ignore = "measurement; release, --ignored --nocapture --test-threads 1"]
fn probe_intact_corpus() {
    let base = c_setup();
    for variant in VARIANTS {
        for member in INTACT_CORPUS {
            intact_run(&base, member, variant);
        }
    }
}

/// The spike-geometry member alone, shipped solver (a quick anchor check).
#[test]
#[ignore = "measurement; release, --ignored --nocapture --test-threads 1"]
fn probe_intact_spike() {
    let base = c_setup();
    intact_run(&base, SPIKE, SHIPPED_SOLVER);
    intact_run(&base, SHIPPED, SHIPPED_SOLVER);
}

// ---- collapse trigger ladder --------------------------------------------------------------------

struct CollapseResult {
    sleep: Option<u64>,
    trigger_step: u64,
    removed: usize,
    broken: usize,
    drop: f32,
    wake_max: Option<u64>,
    woke: usize,
    wake_set: usize,
    settled: Option<u64>,
    incomplete: u64,
    min_margin: f32,
    welded_margin: f32,
    rest_margin: f32,
    min_corner: f32,
}

/// Collapse run of `setup`: settle, trigger at a multiple of 4, run `AFTER_TRIGGER_STEPS`.
fn collapse_run(setup: GameSetup, infinite: bool) -> CollapseResult {
    collapse_run_at(setup, infinite, NO_SLEEP_TRIGGER)
}

/// `collapse_run` with the trigger at the latest at stepped `cap`.
fn collapse_run_at(setup: GameSetup, infinite: bool, cap: u64) -> CollapseResult {
    let slop = setup.physics.penetration_slop;
    let g = -setup.physics.gravity.1;
    let mut scene = BuildingScene::empty(setup, 1);
    scene.unbreakable = infinite;
    scene.spawn_building();
    let dt = scene
        .app
        .world()
        .resource::<Time<Fixed>>()
        .timestep()
        .as_secs_f32();
    let sleep = wait_asleep(&mut scene, cap);
    let before = scene.natives();
    let p = scene.trigger();
    let live = scene.live().clone();
    let removed = live.removed.clone();
    let start_y = centroid_y(&live, &before, &removed);
    let wake = wake_set(&live, &removed);
    let blocks = live.structure.blocks();
    let reach: Vec<f32> = blocks.iter().map(|b| b.half_extents.length()).collect();
    // Bonds despawned with the removed columns.
    let gone: BTreeSet<u32> = removed
        .iter()
        .flat_map(|&b| live.structure.neighbours(b).iter().map(|&(_, bond)| bond))
        .collect();
    let mut welded_margin = f32::INFINITY;
    let mut first_active: Vec<Option<u64>> = vec![None; blocks.len()];
    let mut prev_speed = vec![0.0f32; blocks.len()];
    let (mut min_margin, mut min_corner) = (f32::INFINITY, f32::INFINITY);
    let mut settled = None;
    let mut last = Vec::new();
    while scene.steps() < p + AFTER_TRIGGER_STEPS {
        scene.update();
        let step = scene.steps();
        let natives = scene.natives();
        let broken: BTreeSet<u32> = scene.live().broken.iter().map(|b| b.bond).collect();
        let mut all_asleep = true;
        for (i, n) in natives.iter().enumerate() {
            let Some(n) = n else { continue };
            all_asleep &= !n.active;
            if n.active && first_active[i].is_none() {
                first_active[i] = Some(step - p);
            }
            let speed = n.linear.length() + n.angular.length() * reach[i];
            let s = speed.max(prev_speed[i]);
            prev_speed[i] = speed;
            let corner = lowest_corner_y(n.position, n.rotation, blocks[i].half_extents);
            min_corner = min_corner.min(corner);
            let margin = corner + slop + s * dt + g * dt * dt + REST_MARGIN;
            // Welded: the block still has an unbroken weld (to the ground or another block).
            let welded = live
                .structure
                .neighbours(i as u32)
                .iter()
                .any(|&(_, bond)| !broken.contains(&bond) && !gone.contains(&bond));
            if welded {
                welded_margin = welded_margin.min(margin);
            } else {
                min_margin = min_margin.min(margin);
            }
        }
        if settled.is_none() && all_asleep && step > p {
            settled = Some(step - p);
        }
        last = natives;
    }
    let rest_margin = last
        .iter()
        .zip(blocks)
        .filter_map(|(n, b)| n.map(|n| (n, b)))
        .filter(|(n, _)| !n.active)
        .map(|(n, b)| lowest_corner_y(n.position, n.rotation, b.half_extents) + slop + REST_MARGIN)
        .fold(f32::INFINITY, f32::min);
    let live = scene.live();
    let woke: Vec<u64> = wake.iter().filter_map(|&i| first_active[i]).collect();
    CollapseResult {
        sleep,
        trigger_step: p,
        removed: removed.len(),
        broken: live.broken.iter().filter(|b| b.step >= p).count(),
        drop: start_y - centroid_y(live, &last, &removed),
        wake_max: (woke.len() == wake.len()).then(|| woke.iter().copied().max().unwrap_or(0)),
        woke: woke.len(),
        wake_set: wake.len(),
        settled,
        incomplete: scene.diagnostics().incomplete_steps(),
        min_margin,
        welded_margin,
        rest_margin,
        min_corner,
    }
}

fn ladder(trigger: CollapseTrigger) {
    let base = c_setup();
    for member in COLLAPSE_CORPUS {
        for infinite in [false, true] {
            let mut setup = member_setup(&base, member);
            setup.proving_ground.building.trigger = trigger;
            let floor_height = match setup.proving_ground.building.source {
                game::proving_ground::config::BuildingSource::Tower { floor_height, .. } => {
                    floor_height
                }
                _ => f32::NAN,
            };
            let r = collapse_run(setup, infinite);
            println!(
                "PROBE ladder member={} trigger={trigger:?} limits={} floor_height={floor_height} \
                 asleep_at_step={} trigger_prepare_step={} removed={} broken={} centroid_drop_m={:.3} \
                 wake_steps={} woke={}/{} settled_s={} incomplete={} min_margin_free_m={:.4} \
                 min_margin_welded_m={:.4} rest_margin_m={:.4} \
                 min_corner_y_m={:.4}",
                member.name,
                if infinite { "infinite" } else { "shipped" },
                r.sleep.map_or("never".into(), |s| s.to_string()),
                r.trigger_step,
                r.removed,
                r.broken,
                r.drop,
                r.wake_max.map_or("incomplete".into(), |s| s.to_string()),
                r.woke,
                r.wake_set,
                r.settled
                    .map_or("never".into(), |s| format!("{:.2}", s as f32 / 64.0)),
                r.incomplete,
                r.min_margin,
                r.welded_margin,
                r.rest_margin,
                r.min_corner,
            );
        }
    }
}

#[test]
#[ignore = "measurement; release, --ignored --nocapture"]
fn probe_trigger_ladder_corner() {
    ladder(CollapseTrigger::CornerColumn);
}

#[test]
#[ignore = "measurement; release, --ignored --nocapture"]
fn probe_trigger_ladder_lines1() {
    ladder(CollapseTrigger::GroundLines(1));
}

#[test]
#[ignore = "measurement; release, --ignored --nocapture"]
fn probe_trigger_ladder_lines2() {
    ladder(CollapseTrigger::GroundLines(2));
}

#[test]
#[ignore = "measurement; release, --ignored --nocapture"]
fn probe_trigger_ladder_lines3() {
    ladder(CollapseTrigger::GroundLines(3));
}

#[test]
#[ignore = "measurement; release, --ignored --nocapture"]
fn probe_trigger_ladder_all() {
    ladder(CollapseTrigger::GroundLines(u32::MAX));
}

// ---- contact capacity ---------------------------------------------------------------------------

/// Outcome of one capacity run: complete over the whole motion, or the flags of the first
/// incomplete step (manifold cache, body pairs, contact constraints).
type Flags = Option<[bool; 3]>;

fn first_incomplete(scene: &BuildingScene, flags: &mut Flags) -> bool {
    if flags.is_none()
        && let Some(r) = scene.diagnostics().last_step_report()
        && !r.is_complete()
    {
        *flags = Some([
            r.manifold_cache_full,
            r.body_pair_cache_full,
            r.contact_constraints_full,
        ]);
    }
    flags.is_some()
}

/// The shipped building collapsing alone or beside the box-cap pile, with the given capacities.
/// Stops at the first incomplete step.
fn capacity_run(base: &GameSetup, contacts: u32, pairs: u32, pile: bool) -> Flags {
    let mut setup = member_setup(base, SHIPPED);
    setup.physics.max_contact_constraints = contacts;
    setup.physics.max_body_pairs = pairs;
    let g = -setup.physics.gravity.1;
    let height = setup.proving_ground.boxes.height;
    let mut scene = BuildingScene::spawn(setup, 1);
    let mut flags = None;
    if pile {
        let center = pile_center(base, scene.live());
        let interval = ((2.0 * height / g).sqrt() * 64.0).ceil() as u32;
        for _ in 0..PILE_BATCHES {
            scene
                .app
                .world_mut()
                .write_message(ProvingGroundAction::Spawn {
                    center,
                    count: None,
                });
            for _ in 0..interval {
                scene.update();
                if first_incomplete(&scene, &mut flags) {
                    return flags;
                }
            }
        }
        let mut rest = 0u32;
        loop {
            let world = scene.app.world_mut();
            let fastest = world
                .query_filtered::<&oxijolt_bevy::LinearVelocity, With<ProvingBox>>()
                .iter(world)
                .map(|v| v.0.length())
                .fold(0.0f32, f32::max);
            if fastest < REST_SPEED || rest as f32 / 64.0 >= PILE_REST_SECONDS {
                break;
            }
            scene.update();
            rest += 1;
            if first_incomplete(&scene, &mut flags) {
                return flags;
            }
        }
    }
    let start = scene.steps();
    while scene.steps() < start + NO_SLEEP_TRIGGER {
        let asleep = scene.natives().iter().all(|n| n.is_some_and(|n| !n.active));
        if asleep {
            break;
        }
        scene.update();
        if first_incomplete(&scene, &mut flags) {
            return flags;
        }
    }
    while !scene.steps().is_multiple_of(4) {
        scene.update();
    }
    let p = scene.trigger();
    while scene.steps() < p + AFTER_TRIGGER_STEPS {
        scene.update();
        if first_incomplete(&scene, &mut flags) {
            return flags;
        }
    }
    assert_eq!(scene.diagnostics().incomplete_steps(), 0);
    None
}

/// Smallest `max_contact_constraints` (a power of two, then a multiple of 256) with every step
/// complete, and the flags of the run just below it.
fn bisect(base: &GameSetup, pairs: u32, pile: bool, scene: &str) -> u32 {
    let mut lo = 0u32; // largest known incomplete
    let mut lo_flags = None;
    let mut hi = 512u32;
    loop {
        let flags = capacity_run(base, hi, pairs, pile);
        println!("PROBE capacity_try scene={scene} contacts={hi} pairs={pairs} flags={flags:?}");
        if flags.is_none() {
            break;
        }
        lo = hi;
        lo_flags = flags;
        hi *= 2;
        assert!(
            hi <= 1 << 20,
            "GATE BROKEN: no complete capacity up to 2^20"
        );
    }
    while hi - lo > 256 {
        let mid = (lo + (hi - lo) / 2).div_ceil(256) * 256;
        let flags = capacity_run(base, mid, pairs, pile);
        println!("PROBE capacity_try scene={scene} contacts={mid} pairs={pairs} flags={flags:?}");
        if flags.is_none() {
            hi = mid;
        } else {
            lo = mid;
            lo_flags = flags;
        }
    }
    println!(
        "PROBE capacity scene={scene} pairs={pairs} need={hi} incomplete_at={lo} \
         flags_below=manifold,pairs,contacts:{lo_flags:?}"
    );
    hi
}

#[test]
#[ignore = "measurement; release, --ignored --nocapture"]
fn probe_contact_capacity_alone() {
    let base = c_setup();
    bisect(&base, base.physics.max_body_pairs, false, "building_alone");
}

#[test]
#[ignore = "measurement; release, --ignored --nocapture"]
fn probe_contact_capacity_pile() {
    let base = c_setup();
    bisect(
        &base,
        base.physics.max_body_pairs,
        true,
        "building_and_pile",
    );
}

/// Scene (ii) at the shipped contact capacity with half the shipped body pairs, and at half
/// of both (the half-capacity gate's scene).
#[test]
#[ignore = "measurement; release, --ignored --nocapture"]
fn probe_pile_half_capacity() {
    let base = c_setup();
    let (c, p) = (
        base.physics.max_contact_constraints,
        base.physics.max_body_pairs,
    );
    for (contacts, pairs) in [(c, p / 2), (c / 2, p / 2)] {
        let flags = capacity_run(&base, contacts, pairs, true);
        println!(
            "PROBE half_capacity scene=building_and_pile contacts={contacts} pairs={pairs} \
             complete={} flags={flags:?}",
            flags.is_none()
        );
    }
}

// ---- weld load readout ----------------------------------------------------------------------

/// Steps after creation that count as the start transient of the load probe (1 s).
const TRANSIENT_STEPS: u64 = 64;

/// Largest load ratios of one bond kind: force / max_force and torque / max_torque, over the start
/// transient and over the rest of the window.
#[derive(Clone, Copy, Debug, Default)]
struct KindLoad {
    force_transient: f32,
    torque_transient: f32,
    force_steady: f32,
    torque_steady: f32,
}

/// Every limit infinite (nothing breaks); per step the plugin's joint impulses turned into force
/// and torque exactly as the break pass does (`impulse / (dt / substeps)`), compared with the
/// structure thresholds. Prints the largest ratios per bond kind.
fn load_run(base: &GameSetup, member: Member, variant: SolverVariant) {
    let mut setup = member_setup(base, member);
    variant.apply(&mut setup);
    let substeps = setup.physics.substeps as f32;
    let mut scene = BuildingScene::empty(setup, 1);
    scene.unbreakable = true;
    scene.spawn_building();
    let dt = scene
        .app
        .world()
        .resource::<Time<Fixed>>()
        .timestep()
        .as_secs_f32()
        / substeps;
    let live = scene.live().clone();
    let bonds = live.structure.bonds();
    let roof = roof_slabs(&live);
    let kinds = [
        BondKind::Ground,
        BondKind::Vertical,
        BondKind::Lateral,
        BondKind::Attachment,
    ];
    let mut loads = [KindLoad::default(); 4];
    let mut worst = (0.0f32, 0usize, 0u64);
    let mut max_sag = 0.0f32;
    loop {
        let entities = live.bonds.clone();
        let readouts: Vec<Option<JointImpulse>> = scene
            .app
            .world_mut()
            .run_system_once(move |impulses: JointImpulses| {
                entities
                    .iter()
                    .map(|&e| impulses.get(e))
                    .collect::<Vec<_>>()
            })
            .expect("GATE BROKEN: JointImpulses");
        let stepped = scene.stepped();
        for (i, r) in readouts.iter().enumerate() {
            let Some(JointImpulse::Fixed { position, rotation }) = r else {
                panic!("GATE BROKEN: bond {i} has no fixed-joint readout");
            };
            let force = Vec3::new(position.x, position.y, position.z).length() / dt;
            let torque = Vec3::new(rotation.x, rotation.y, rotation.z).length() / dt;
            let (fr, tr) = (force / bonds[i].max_force, torque / bonds[i].max_torque);
            let k = kinds
                .iter()
                .position(|&k| k == bonds[i].kind)
                .expect("known bond kind");
            let l = &mut loads[k];
            if stepped <= TRANSIENT_STEPS {
                l.force_transient = l.force_transient.max(fr);
                l.torque_transient = l.torque_transient.max(tr);
            } else {
                l.force_steady = l.force_steady.max(fr);
                l.torque_steady = l.torque_steady.max(tr);
            }
            if fr.max(tr) > worst.0 {
                worst = (fr.max(tr), i, stepped);
            }
        }
        let natives = all_natives(&mut scene);
        let sag = roof
            .iter()
            .map(|&i| design_pose(&live, i).0.y - natives[i].position.y)
            .fold(0.0f32, f32::max);
        max_sag = max_sag.max(sag);
        if stepped >= INTACT_STEPS {
            break;
        }
        scene.update();
    }
    let per_kind: Vec<String> = kinds
        .iter()
        .zip(loads)
        .filter(|(k, _)| bonds.iter().any(|b| b.kind == **k))
        .map(|(k, l)| {
            format!(
                "{k:?}:F{:.2}/T{:.2}|F{:.2}/T{:.2}",
                l.force_transient, l.torque_transient, l.force_steady, l.torque_steady
            )
        })
        .collect();
    println!(
        "PROBE load member={} variant={} worst_ratio={:.3} at_step={} kind={:?} level={} max_roof_sag_mm={:.1} ratios(transient_le{TRANSIENT_STEPS}|steady)={}",
        member.name,
        variant.name,
        worst.0,
        worst.2,
        bonds[worst.1].kind,
        live.structure.blocks()[bonds[worst.1].a as usize].level,
        mm(max_sag),
        per_kind.join(","),
    );
}

#[test]
#[ignore = "measurement; release, --ignored --nocapture"]
fn probe_weld_loads() {
    let base = c_setup();
    for variant in VARIANTS {
        for member in INTACT_CORPUS {
            load_run(&base, member, variant);
        }
    }
}

/// The shipped building triggered at different times after its creation (stepped cap; it never
/// sleeps first): does the shipped trigger bring it down whenever K is pressed?
#[test]
#[ignore = "measurement; release, --ignored --nocapture"]
fn probe_trigger_timing() {
    let base = c_setup();
    let triggers = [
        CollapseTrigger::GroundLines(2),
        CollapseTrigger::GroundLines(3),
        CollapseTrigger::GroundLines(u32::MAX),
    ];
    for trigger in triggers {
        for cap in [16, 64, 100, 128, 200, 256, 320, 384, 448, 512] {
            let mut setup = member_setup(&base, SHIPPED);
            setup.proving_ground.building.trigger = trigger;
            let r = collapse_run_at(setup, false, cap);
            println!(
                "PROBE timing member=shipped trigger={trigger:?} trigger_cap_stepped={cap} trigger_prepare_step={} broken={} centroid_drop_m={:.3} incomplete={}",
                r.trigger_step, r.broken, r.drop, r.incomplete
            );
        }
    }
}

// ---- long intact run ----------------------------------------------------------------------------

/// Length of the long intact run: 120 s at 64 Hz, reported per 10 s window.
const LONG_STEPS: u64 = 7680;
const LONG_WINDOW: u64 = 640;

/// The 10-floor members still awake at the end of the gate's 10 s window, RON solver and limits:
/// per 10 s window the largest sag and drift in it, both at its end, the welds broken so far and
/// the bodies still active, plus the block that drifts most. Shows whether they settle, keep
/// creeping or break later.
#[test]
#[ignore = "measurement; release, --ignored --nocapture"]
fn probe_intact_long() {
    let base = c_setup();
    for member in [SHIPPED, INTACT_CORPUS[3], INTACT_CORPUS[4]] {
        long_run(&base, member, None);
    }
}

/// The shipped building's long run under every solver variant.
#[test]
#[ignore = "measurement; release, --ignored --nocapture"]
fn probe_intact_long_solvers() {
    let base = c_setup();
    for variant in VARIANTS {
        long_run(&base, SHIPPED, Some(variant));
    }
}

/// `variant: None` keeps the RON solver (named `ron`).
fn long_run(base: &GameSetup, member: Member, variant: Option<SolverVariant>) {
    let mut setup = member_setup(base, member);
    if let Some(v) = variant {
        v.apply(&mut setup);
    }
    let variant = variant.map_or("ron", |v| v.name);
    let mut scene = BuildingScene::spawn(setup, 1);
    let live = scene.live().clone();
    let n = live.blocks.len();
    let design: Vec<Vec3> = (0..n).map(|i| design_pose(&live, i).0).collect();
    let (mut sag_w, mut drift_w) = (0.0f32, 0.0f32);
    loop {
        let natives = all_natives(&mut scene);
        let stepped = scene.stepped();
        let sag = |i: usize| design[i].y - natives[i].position.y;
        let shift = |i: usize| (natives[i].position - design[i]).xz().length();
        let (sag_now, drift_now) = (0..n).fold((0.0f32, 0.0f32), |(s, d), i| {
            (s.max(sag(i)), d.max(shift(i)))
        });
        sag_w = sag_w.max(sag_now);
        drift_w = drift_w.max(drift_now);
        if stepped.is_multiple_of(LONG_WINDOW) {
            let live = scene.live();
            let blocks = live.structure.blocks();
            let top = (0..n)
                .max_by(|&a, &b| shift(a).total_cmp(&shift(b)))
                .expect("blocks");
            let over_50mm = (0..n).filter(|&i| shift(i) > 0.05).count();
            let broke: Vec<String> = live
                .broken
                .iter()
                .map(|b| format!("{:?}", live.structure.bonds()[b.bond as usize].kind))
                .collect();
            println!(
                "PROBE long_drift member={} variant={} t_s={} top_kind={:?} top_level={} top_drift_mm={:.1} blocks_over_50mm={over_50mm} broke={broke:?}",
                member.name,
                variant,
                stepped / 64,
                blocks[top].kind,
                blocks[top].level,
                mm(shift(top)),
            );
            println!(
                "PROBE long member={} variant={} t_s={} window_sag_max_mm={:.1} window_drift_max_mm={:.1} sag_end_mm={:.1} drift_end_mm={:.1} broken={} first_break_step={} active={} incomplete={}",
                member.name,
                variant,
                stepped / 64,
                mm(sag_w),
                mm(drift_w),
                mm(sag_now),
                mm(drift_now),
                live.broken.len(),
                live.broken
                    .first()
                    .map_or("-".into(), |b| (b.step + 1 - scene.created_step)
                        .to_string()),
                natives.iter().filter(|b| b.active).count(),
                scene.diagnostics().incomplete_steps(),
            );
            (sag_w, drift_w) = (0.0, 0.0);
        }
        if stepped >= LONG_STEPS {
            break;
        }
        scene.update();
    }
}
