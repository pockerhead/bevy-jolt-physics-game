//! F9 in the middle of a model D multi-collapse (TASK-029 QA): seed-42 759 undermined on half of
//! its base towards 758, then 697 and 756, and `reload_city` in the first update where a hinge is
//! live, a whole-body solve is in flight and an island rests on another building (or, if that
//! never happens, the first with a hinge and a whole-body solve). Afterwards nothing of model D is
//! left (entities, joints, states, lanes, plugin failures), the city is intact, and 759 undermined
//! again takes its first gravity slices at the same steps after the undermine as in the fresh city.
//!
//! Run: `cargo test -p game --release --test city qa_model_d_reset:: -- --nocapture`.

use crate::common;
use crate::model_c_gates;

use bevy::prelude::*;
use common::model_c::{city_app, city_lock, failures, run_until_compounds};
use common::model_d::demolish;
use common::{oracle, shipped_setup, steps};
use game::city::BuildingIndex;
use game::destruction::reload_city;
use game::destruction::stress::{
    BuildingStress, GravityLanes, SliceRecord, StressSlices, StressWhole,
};
use game::proving_ground::config::FIXED_BODIES;
use model_c_gates::{check_intact_city, check_ownership};
use oxijolt_bevy::HingeJoint;
use structure::{BlockKind, Structure};

fn undermine_half(app: &mut App, s: &Structure, sign: f32) {
    let out = s.frame().rotation * Vec3::X * sign;
    for b in s
        .blocks()
        .iter()
        .filter(|b| b.kind == BlockKind::Column && b.level == 0 && sign * b.center.x >= -0.5)
    {
        demolish(app, s.frame().to_world(b.center), out, 0.05);
    }
}

/// (hinges live, whole-body solves in flight, resting loads, gravity slices busy) over every state.
fn d_state(app: &mut App) -> (usize, usize, usize, usize) {
    let w = app.world_mut();
    let mut out = (0, 0, 0, 0);
    for s in w.query::<&BuildingStress>().iter(w) {
        out.0 += s.hinges.len();
        out.1 += s.whole.len();
        out.2 += s.resting.len();
        out.3 += usize::from(s.gravity.busy());
    }
    out
}

fn hinge_entities(app: &mut App) -> Vec<Entity> {
    let w = app.world_mut();
    w.query::<&BuildingStress>()
        .iter(w)
        .flat_map(|s| {
            s.hinges
                .values()
                .flat_map(|h| [h.joint, h.anchor])
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The first `n` slices of building `id` taken from step `from` on, relative to `from`.
fn slices_of(app: &App, id: u64, from: u64, n: usize) -> Vec<(u64, u64, u64)> {
    app.world()
        .resource::<StressSlices>()
        .0
        .iter()
        .filter(|s: &&SliceRecord| s.building == id && s.started >= from)
        .take(n)
        .map(|s| (s.started - from, s.due - from, s.step - from))
        .collect()
}

#[test]
fn qa_reload_mid_multi_collapse() {
    let _lock = city_lock();
    let mut setup = shipped_setup();
    setup.destruction.model = game::destruction::DestructionModel::D;
    let (_, structures) = oracle(&setup);
    let mut app = city_app(setup, 1);
    app.init_resource::<StressSlices>();
    app.init_resource::<StressWhole>();
    run_until_compounds(&mut app);
    let id759 = 759u64;
    let t0 = steps(&app);
    undermine_half(&mut app, &structures[759], 1.0);
    let mut extra_done = false;
    let mut chosen = None;
    let mut fallback = None;
    for _ in 0..1600 {
        app.update();
        if !extra_done && steps(&app) >= t0 + 300 {
            undermine_half(&mut app, &structures[697], 1.0);
            undermine_half(&mut app, &structures[756], -1.0);
            extra_done = true;
        }
        let st = d_state(&mut app);
        if st.0 > 0 && st.1 > 0 {
            fallback.get_or_insert((steps(&app), st));
            if st.2 > 0 {
                chosen = Some((steps(&app), st));
                break;
            }
        }
    }
    let (at, state) = chosen
        .or(fallback)
        .expect("GATE BROKEN: never a live hinge with a whole-body solve in flight");
    // With the fallback the loop ran on: the state is the one at the end.
    let state_now = d_state(&mut app);
    let fresh_slices = slices_of(&app, id759, t0, 6);
    let hinges = hinge_entities(&mut app);
    let before_fail = failures(&app);
    let (pieces, dests, islands) = common::model_d::d_entities(&mut app);
    println!(
        "GATE qa_reset chosen={} at_step={at} state_then={state:?} state_now={state_now:?} hinge_entities={} pieces={pieces} dests={dests} islands={islands} failures_before={before_fail:?}",
        chosen.is_some(),
        hinges.len()
    );
    assert!(
        before_fail.is_empty(),
        "QA: plugin failures before the reload: {before_fail:?}"
    );
    reload_city(app.world_mut());
    crate::model_c::run_respawned(&mut app);
    app.update();
    app.update();
    let mut laws: Vec<String> = Vec::new();
    let left: Vec<Entity> = hinges
        .iter()
        .copied()
        .filter(|&e| app.world().get_entity(e).is_ok())
        .collect();
    if !left.is_empty() {
        laws.push(format!("hinge joints or anchors left: {left:?}"));
    }
    let joints = {
        let w = app.world_mut();
        w.query_filtered::<Entity, With<HingeJoint>>()
            .iter(w)
            .count()
    };
    if joints > 0 {
        laws.push(format!("{joints} hinge joints after the reload"));
    }
    let after = common::model_d::d_entities(&mut app);
    if after != (0, 0, 0) {
        laws.push(format!("pieces, destinations, islands left: {after:?}"));
    }
    let states = {
        let w = app.world_mut();
        w.query::<&BuildingStress>().iter(w).count()
    };
    if states > 0 {
        laws.push(format!("{states} model D states after the reload"));
    }
    let lanes = app.world().resource::<GravityLanes>().0.clone();
    if lanes.iter().any(|&l| l != 0) {
        laws.push(format!("gravity lanes booked after the reload: {lanes:?}"));
    }
    let held = app
        .world()
        .resource::<game::destruction::stress::WholeBodyState>()
        .held()
        .count();
    if held > 0 {
        laws.push(format!("{held} held contacts after the reload"));
    }
    let fail = failures(&app);
    if !fail.is_empty() {
        laws.push(format!("plugin failures after the reload: {fail:?}"));
    }
    if let Err(e) = check_ownership(&mut app, FIXED_BODIES as usize + structures.len()) {
        laws.push(format!("ownership: {e}"));
    }
    if let Err(e) = check_intact_city(&mut app, &structures) {
        laws.push(format!("intact: {e}"));
    }
    // 759 again in the reloaded city.
    let root = app.world().resource::<BuildingIndex>().0[759];
    let t1 = steps(&app);
    undermine_half(&mut app, &structures[759], 1.0);
    let mut hinged_after = None;
    for _ in 0..600 {
        app.update();
        if hinged_after.is_none()
            && app
                .world()
                .get::<BuildingStress>(root)
                .is_some_and(|s| !s.hinges.is_empty())
        {
            hinged_after = Some(steps(&app) - t1);
        }
    }
    let again_slices = slices_of(&app, id759, t1, 6);
    let fresh_hinge = {
        // The step 759's first hinge formed in the fresh city, relative to its undermine.
        common::model_c::log(&app).iter().find_map(|e| match e {
            game::destruction::LogEntry::Hinge {
                step,
                building,
                event: game::destruction::stress::hinge::HingeEvent::Formed { .. },
                ..
            } if *building == id759 && *step >= t0 && *step < t1 => Some(*step - t0),
            _ => None,
        })
    };
    let fail = failures(&app);
    if !fail.is_empty() {
        laws.push(format!(
            "plugin failures after the second undermine: {fail:?}"
        ));
    }
    let ticks = u64::from(
        app.world()
            .resource::<game::destruction::stress::StressSetup>()
            .0
            .slice_ticks,
    );
    let off_due: Vec<SliceRecord> = app
        .world()
        .resource::<StressSlices>()
        .0
        .iter()
        .copied()
        .filter(|s| s.step != s.due || s.due < s.started + ticks)
        .collect();
    if !off_due.is_empty() {
        laws.push(format!(
            "gravity slices off their due step: {} first {:?}",
            off_due.len(),
            off_due.first()
        ));
    }
    println!(
        "GATE qa_reset fresh_slices={fresh_slices:?} again_slices={again_slices:?} fresh_hinge_after={fresh_hinge:?} again_hinge_after={hinged_after:?} lanes={lanes:?} laws={}",
        laws.len()
    );
    if fresh_slices != again_slices {
        laws.push(format!(
            "759's first slices after its undermine differ: fresh {fresh_slices:?}, reloaded {again_slices:?}"
        ));
    }
    if hinged_after.is_none() {
        laws.push("759 formed no hinge after the reload".into());
    }
    assert!(laws.is_empty(), "QA reset laws:\n{}", laws.join("\n"));
}
