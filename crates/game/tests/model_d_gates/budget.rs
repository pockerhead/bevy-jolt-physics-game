//! The debris budget (S6): three t10x1x1 towers lose every level-0 column in the same tick under
//! caps too small for all at once (`max_destruction_bodies` 10, `max_islands_in_flight` 1), with
//! the rest merge off, so only the budget's eviction frees room. The first tower's demolished
//! blocks leave whole (one body each, not four pieces) and fill the pieces' cap, and its upper part
//! takes the one island slot; the other towers' blocks wait and leave as the slow pieces are
//! evicted, then their upper parts wait for the slot, freed when the first island lies still. The
//! scene ends when no tower has a part waiting, or at its harness cap. The pieces' wait is forced
//! by the demolition; the islands' wait follows once the budget frees pieces, so a scene stuck
//! before it fails on the laws, not on coverage.
//!
//! Laws: nothing hangs (no static block without a grounded path), no fragment block or part still
//! waiting, a wait is logged once (its `Refused` entries equal the waits started, fewer than the
//! ticks spent waiting), the watch laws (visual conservation, mass through entities) on every tower
//! after every update, and the end laws (detach outcomes, welds, complete steps, plugin failures).

use super::{Laws, SITE, check_end};
use crate::common::model_c::{rest_off, spawn_tower, tower};
use crate::common::model_d::*;
use crate::common::steps;
use bevy::prelude::*;
use game::destruction::{LogEntry, Refusal};
use std::sync::Arc;
use structure::{BlockKind, Structure};

pub const WAIT_LAW: &str = "nothing waits at the end";
pub const LOG_LAW: &str = "a wait is logged once";

/// Harness cap of the scene, fixed ticks.
const BUDGET_STEPS: u64 = 4000;

fn demolish_ground_floor(app: &mut App, s: &Structure) {
    let out = s.frame().rotation * Vec3::X;
    for b in s
        .blocks()
        .iter()
        .filter(|b| b.kind == BlockKind::Column && b.level == 0)
    {
        demolish(app, s.frame().to_world(b.center), out, 0.05);
    }
}

fn waiting(app: &App, root: Entity) -> bool {
    stress(app, root).is_none_or(|s| {
        s.deferred.any() || !s.pending_fragments.is_empty() || !s.detaches.is_empty()
    })
}

pub fn budget_scene() -> Vec<String> {
    let mut setup = rest_off(d_setup());
    setup.destruction.max_destruction_bodies = 10;
    setup.destruction.max_islands_in_flight = 1;
    // The upper parts land whole (whole-body breaks off): the scene is about the caps, and a part
    // that shatters on landing frees its island slot before the next one waits for it.
    setup.stress.whole_body.limit_scale = 100.0;
    let a = tower(&setup, 10, (1, 1), SITE);
    let b = tower(&setup, 10, (1, 1), SITE + Vec2::new(40.0, 0.0));
    let c = tower(&setup, 10, (1, 1), SITE + Vec2::new(80.0, 0.0));
    let mut app = open_d(setup, 1);
    let roots = [
        spawn_tower(&mut app, Arc::clone(&a), 0),
        spawn_tower(&mut app, Arc::clone(&b), 1),
        spawn_tower(&mut app, Arc::clone(&c), 2),
    ];
    for &root in &roots {
        wait_precompute(&mut app, root);
    }
    for s in [&a, &b, &c] {
        demolish_ground_floor(&mut app, s);
    }
    let mut laws = Laws::default();
    let start = steps(&app);
    let mut waited = 0u64;
    loop {
        app.update();
        for &root in &roots {
            if let Err(e) = check_vis(&mut app, root) {
                laws.check(false, || e);
            }
            if let Err(e) = check_mass(&mut app, root) {
                laws.check(false, || e);
            }
        }
        let busy = roots.iter().any(|&r| waiting(&app, r));
        waited += u64::from(busy);
        if !busy && waited > 0 || steps(&app) >= start + BUDGET_STEPS {
            break;
        }
    }
    let log = entries(&app);
    let refused = |reason: Refusal| {
        log.iter()
            .filter(|e| matches!(e, LogEntry::Refused { reason: r, .. } if *r == reason))
            .count()
    };
    let (cap, islands) = (refused(Refusal::Cap), refused(Refusal::Islands));
    let trace: Vec<String> = log
        .iter()
        .filter_map(|e| match e {
            LogEntry::Refused {
                step,
                building,
                reason,
            } => Some(format!("{step}:b{building}:refused:{reason:?}")),
            LogEntry::Separated {
                step,
                building,
                island,
                islands,
                fragments,
            } => Some(format!(
                "{step}:b{building}:separated:from={}:islands={}:fragments={}",
                island.is_some(),
                islands.len(),
                fragments.len()
            )),
            LogEntry::Island { step, building, .. } => Some(format!("{step}:b{building}:island")),
            _ => None,
        })
        .take(24)
        .collect();
    println!("GATE budget trace {trace:?}");
    let st = stats(&app).clone();
    println!(
        "GATE budget steps={} waited={waited} refused cap={cap} islands={islands} deferred_ticks={} evicted pieces={} islands={}",
        steps(&app) - start,
        st.deferred_ticks,
        st.pieces_evicted,
        st.islands_evicted
    );
    // The demolition asks for more bodies than the cap holds: a wait by construction.
    assert!(
        cap >= 1,
        "GATE broken: the demolition never made a part wait for the pieces' cap"
    );
    if let Err(e) = check_hang(&app, &roots) {
        laws.check(false, || e);
    }
    for &root in &roots {
        let s = stress(&app, root).expect("GATE broken: a tower was never touched");
        laws.check(!waiting(&app, root), || {
            format!(
                "{WAIT_LAW}: building {}: deferred {:?}, {} fragment blocks waiting, {} detaches in flight after {} steps",
                stable_id(&app, root),
                s.deferred,
                s.pending_fragments.len(),
                s.detaches.len(),
                steps(&app) - start
            )
        });
    }
    laws.check(
        (cap + islands) as u64 == st.refused && st.refused < st.deferred_ticks,
        || {
            format!(
                "{LOG_LAW}: {} refusals logged, {} waits started, {} ticks waited",
                cap + islands,
                st.refused,
                st.deferred_ticks
            )
        },
    );
    laws.0.extend(check_end(&mut app, 0));
    // A green scene must also have covered the islands' wait (an upper part waiting for the slot).
    assert!(
        !laws.0.is_empty() || islands >= 1,
        "GATE broken: no upper part waited for the island slot"
    );
    laws.0
}
