//! Breakable-building gates (variant A of the destruction spike) on the proving ground, headless,
//! through the real `build_app`, over named corpora of towers (`tests/common/building.rs`):
//! - the spawn maps every block to a body with its material mass and friction at the design pose,
//!   every bond to a weld (ground bonds on the ground collider) armed with the structure's force
//!   threshold and torque off;
//! - spawn, clear and replace leave no orphan bodies or joints;
//! - the intact corpus stands 10 s, the shipped tower 60 s: no weld breaks after arming, sag and
//!   drift bounded, the spike geometry within the spike's own numbers. The shipped 10x3x3 tower is
//!   an interim variant-A building with a measured lifetime of ~103 s: it never sleeps, its facade
//!   creeps and its first welds break at 103 s (a known limit of variant A; model C replaces it in
//!   S2b and does not creep);
//! - the shipped trigger brings the collapse corpus down (breaks, mass moved, the support's
//!   neighbours wake, no block under the ground, no dropped contacts), and a 3-floor 2x2 tower is
//!   the stated exception that stays up;
//! - the shipped building collapsing beside the box-cap pile fits half the contact capacity.
//!
//! Each gate is a `check_*` (`tests/building_gates/mod.rs`) returning every violated law; the
//! sabotage tests (`tests/building_sabotage.rs`) perturb the input and assert the named law goes
//! red. Numbers come from the TASK-021 probes (`tests/probes/building_probe.rs`;
//! release, i9-11900K, JoltPool(workers: 3), 64 Hz, substeps 1) and hold for these corpora only.
//!
//! Run: `cargo test -p game --release --test building -- --nocapture`

mod building_gates;
mod common;

use bevy::prelude::*;
use building_gates::{
    CollapseOptions, CollapseReport, IntactSabotage, check_collapse, check_intact, check_ownership,
    check_spawn, gate_setup, intact_steps, pile_collapse, set_limits,
};
use common::building::{BuildingScene, INTACT_CORPUS, Member, SHIPPED, member_setup};
use common::c_setup;
use game::config::GameSetup;
use game::proving_ground::building::BuildingAction;
use oxijolt_bevy::BreakableJoint;
use std::sync::Arc;
use structure::StructureConfig;

/// The collapse corpus: the 5- and 10-floor members with the shipped trigger.
const COLLAPSE_CORPUS: [Member; 5] = [
    INTACT_CORPUS[2], // t5x3x3
    INTACT_CORPUS[4], // t10x1x3
    INTACT_CORPUS[5], // t10x3x3
    INTACT_CORPUS[6], // t10x3x3_axis30
    SHIPPED,
];
/// Stays up under the shipped trigger: its ground-floor facade carries the first slab.
const STANDING: Member = INTACT_CORPUS[1]; // t3x2x2

// ---- gate 1: spawn mapping ----------------------------------------------------------------------

/// A friction table unlike the shipped one, every material distinct.
fn edited_frictions(setup: &mut GameSetup) {
    let mut s: StructureConfig = (*setup.structure).clone();
    s.materials.concrete.friction = 0.31;
    s.materials.steel.friction = 0.52;
    s.materials.glass.friction = 0.13;
    setup.structure = Arc::new(s);
}

#[test]
fn building_bodies_and_welds_match_the_structure() {
    let base = c_setup();
    let mut edited = gate_setup(&base, STANDING);
    edited_frictions(&mut edited);
    let cases = [
        ("shipped", gate_setup(&base, SHIPPED)),
        ("t10x3x3_axis30", gate_setup(&base, INTACT_CORPUS[6])),
        ("t3x2x2_edited_friction", edited),
    ];
    for (name, setup) in cases {
        let r = check_spawn(setup, |_| {}).unwrap_or_else(|e| panic!("{name}:\n{e}"));
        println!(
            "GATE spawn member={name} blocks={} bonds={} armed={:?}",
            r.blocks, r.bonds, r.reason
        );
    }
}

// ---- gate 2: ownership --------------------------------------------------------------------------

#[test]
fn clear_and_respawn_leave_no_orphans() {
    check_ownership(&c_setup(), false).unwrap_or_else(|e| panic!("{e}"));
}

/// The harness break reference follows the live building: breaks of a replaced building do not
/// count against the new one's (empty) record.
#[test]
fn replaced_building_restarts_the_break_reference() {
    let mut scene = BuildingScene::spawn(member_setup(&c_setup(), SHIPPED), 1);
    scene.act(BuildingAction::Collapse);
    let tiny = BreakableJoint {
        max_force: 1.0,
        max_torque: 1.0,
        confirm_steps: 1,
    };
    for _ in 0..4 {
        set_limits(scene.app.world_mut(), tiny);
        scene.update();
    }
    assert!(
        !scene.plugin_breaks.is_empty(),
        "GATE BROKEN: no weld broke"
    );
    assert_eq!(scene.break_record_mismatch(), None);
    scene.spawn_building();
    assert!(scene.live().broken.is_empty() && scene.plugin_breaks.is_empty());
    assert_eq!(scene.break_record_mismatch(), None);
}

// ---- gate 3: intact corpus ----------------------------------------------------------------------

#[test]
fn intact_corpus_stands() {
    let mut failures = Vec::new();
    for member in INTACT_CORPUS {
        match check_intact(member, IntactSabotage::None) {
            Ok(r) => println!(
                "GATE intact member={} window_steps={} sag_mm={:.1} drift_mm={:.1} asleep={} armed={:?}                  spike_t5_sag_drift_m={:?}",
                member.name,
                intact_steps(member),
                r.sag * 1e3,
                r.drift * 1e3,
                r.asleep,
                r.reason,
                r.spike
            ),
            Err(e) => failures.push(format!("{}:\n{e}", member.name)),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ---- gate 4: collapse corpus --------------------------------------------------------------------

fn print_collapse(name: &str, r: &CollapseReport) {
    println!(
        "GATE collapse member={name} removed={} broken={} drop_m={:.3} wake_steps={} \
         min_margin_m={:.4} settled_steps={:?}",
        r.removed, r.broken, r.drop, r.wake, r.min_margin, r.settled
    );
}

#[test]
fn collapse_corpus_falls() {
    let base = c_setup();
    let mut failures = Vec::new();
    for member in COLLAPSE_CORPUS {
        match check_collapse(&base, gate_setup(&base, member), CollapseOptions::default()) {
            Ok(r) => print_collapse(member.name, &r),
            Err(e) => failures.push(format!("{}:\n{e}", member.name)),
        }
    }
    let stands = CollapseOptions {
        stands: true,
        ..Default::default()
    };
    match check_collapse(&base, gate_setup(&base, STANDING), stands) {
        Ok(r) => print_collapse(STANDING.name, &r),
        Err(e) => failures.push(format!("{} (standing):\n{e}", STANDING.name)),
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

// ---- gate 5: half capacity ----------------------------------------------------------------------

#[test]
fn collapse_fits_half_the_contact_capacity() {
    let r = pile_collapse(2).unwrap_or_else(|e| panic!("{e}"));
    print_collapse("shipped_beside_pile_half_capacity", &r);
}
