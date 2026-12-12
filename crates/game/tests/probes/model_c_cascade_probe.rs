//! City cascade probe (TASK-026): does the upper part of a tower pancake onto its lower floors when
//! the sever does not throw it? A demolition sever: the K1 corpus (t30x1x1, t30x2x2, t40x1x1 and
//! the seed-42 city towers 541, 626, 759, 622 spawned alone) is hit on its axis at level 15
//! (radius = reach + 0.5 m) with a push of 1e-3 m/s² along +X, so the zone's welds to the islands
//! are released (a pushed zone holds no island) but nothing is thrown. Once the zone armed, every
//! zone body of that wake is teleported 20 m under the kill depth and the kill path removes it; the
//! upper part then falls straight onto the remainder. Shipped impact values, watched 20 s after the
//! kill.
//!
//! Per member: the steps of the arming and the kill, blocks killed, the heaviest island's mass,
//! island↔remainder starts (estimated, largest impulse and impulse / island mass), impacts with the
//! level of their block, wakes after the first impact, levels below the cut that lost a static
//! block, the lowest, static blocks left below the cut, `Refused` entries, the zone-body peak,
//! plugin failures, incomplete steps and step / update p50/p95.
//!
//! Prints `PROBE ...` lines and asserts only harness conditions. Reported, not gated.
//! Run: `cargo test -p game --release --test probes model_c_cascade_probe:: -- --ignored --nocapture
//! --test-threads 1`, then `grep -o "PROBE .*"`.

use crate::common;
use crate::model_c_gates;

use bevy::prelude::*;
use common::model_c::{damage, failures, hit, log, open_app, run_until, spawn_tower};
use common::{c_setup, steps};
use game::destruction::{BlockHome, IslandRoot, LogEntry, ZoneBlock};
use game::perf::percentiles;
use model_c_gates::island::{axis_point, reach};
use model_c_gates::kick::{CUT, Member, corpus};
use oxijolt_bevy::{CollisionStart, JoltDiagnostics, Mass, PhysicsSystems, Teleport};
use std::sync::Arc;
use std::time::Instant;

/// Push of the demolition sever, m/s²: non-zero, so the push starts and releases the zone's
/// island welds, and too small to move a block.
const DEMOLITION_PUSH: f32 = 1e-3;
/// 20 s at 64 Hz after the kill.
const WATCH_STEPS: u64 = 1280;
/// Harness bound of a wait, steps.
const CAP: u64 = 4096;

#[derive(Resource, Default)]
struct Starts(Vec<CollisionStart>);

fn collect(mut r: MessageReader<CollisionStart>, mut s: ResMut<Starts>) {
    s.0.extend(r.read().cloned());
}

fn run(member: &Member) {
    let s = &member.structure;
    let mut setup = c_setup();
    setup.destruction.hit.radius = reach(s) + 0.5;
    setup.destruction.hit.push_acceleration = DEMOLITION_PUSH;
    let kill_y = -(setup.destruction.lifetime.kill_depth + 20.0);
    let mut app = open_app(setup, 1);
    app.init_resource::<Starts>()
        .add_systems(FixedPostUpdate, collect.after(PhysicsSystems::Breakables));
    let root = spawn_tower(&mut app, Arc::clone(s), 0);
    hit(&mut app, axis_point(s, CUT), Vec3::X);
    assert!(
        run_until(&mut app, CAP, |a| damage(a, root)
            .and_then(|d| d.zones.first())
            .is_some_and(|z| z.armed_at.is_some())),
        "GATE BROKEN: {}: the sever zone did not arm",
        member.name
    );
    let armed = steps(&app);
    let sever: Vec<u32> = log(&app)
        .iter()
        .find_map(|e| match e {
            LogEntry::Wake { blocks, .. } => Some(blocks.clone()),
            _ => None,
        })
        .expect("GATE BROKEN: no sever wake");
    let bodies: Vec<Entity> = {
        let world = app.world_mut();
        world
            .query::<(Entity, &ZoneBlock)>()
            .iter(world)
            .filter(|(_, z)| z.building == root && sever.contains(&z.block))
            .map(|(e, _)| e)
            .collect()
    };
    for &e in &bodies {
        let mut t = *app.world().get::<Transform>(e).expect("zone transform");
        t.translation.y = kill_y;
        app.world_mut().entity_mut(e).insert((t, Teleport));
    }
    let killed_at = steps(&app);
    let island_mass = {
        let world = app.world_mut();
        world
            .query_filtered::<&Mass, With<IslandRoot>>()
            .iter(world)
            .map(|m| m.0)
            .fold(0.0, f32::max)
    };
    let (mut step_ms, mut update_ms, mut most_zone) = (Vec::new(), Vec::new(), 0usize);
    let mut seen_islands: std::collections::BTreeSet<Entity> = std::collections::BTreeSet::new();
    while steps(&app) < killed_at + WATCH_STEPS {
        let t = Instant::now();
        app.update();
        update_ms.push(t.elapsed().as_secs_f32() * 1e3);
        step_ms.push(
            app.world()
                .resource::<JoltDiagnostics>()
                .last_step_duration()
                .as_secs_f32()
                * 1e3,
        );
        let world = app.world_mut();
        most_zone = most_zone.max(world.query::<&ZoneBlock>().iter(world).count());
        seen_islands.extend(
            world
                .query_filtered::<Entity, With<IslandRoot>>()
                .iter(world),
        );
    }
    let entries = log(&app).to_vec();
    let killed: usize = entries
        .iter()
        .filter_map(|e| match e {
            LogEntry::Killed { blocks, .. } => Some(blocks.len()),
            _ => None,
        })
        .sum();
    let impacts: Vec<(u64, u32)> = entries
        .iter()
        .filter_map(|e| match e {
            LogEntry::Impact { step, block, .. } => {
                Some((*step, s.blocks()[*block as usize].level))
            }
            _ => None,
        })
        .collect();
    let wakes_after = entries
        .iter()
        .skip_while(|e| !matches!(e, LogEntry::Impact { .. }))
        .filter(|e| matches!(e, LogEntry::Wake { .. }))
        .count();
    let refused = entries
        .iter()
        .filter(|e| matches!(e, LogEntry::Refused { .. }))
        .count();
    let islands = &seen_islands;
    let starts = &app.world().resource::<Starts>().0;
    let remainder: Vec<(u64, Option<f32>)> = starts
        .iter()
        .filter(|st| {
            (st.entity1 == root && islands.contains(&st.entity2))
                || (st.entity2 == root && islands.contains(&st.entity1))
        })
        .map(|st| (st.step, st.impact.normal_impulse()))
        .collect();
    let first_remainder = remainder.iter().map(|r| r.0).min();
    let max_j = remainder.iter().filter_map(|r| r.1).fold(0.0, f32::max);
    let d = damage(&app, root).expect("GATE BROKEN: no damage");
    let below: Vec<usize> = (0..s.blocks().len())
        .filter(|&i| s.blocks()[i].level < CUT)
        .collect();
    let mut down: Vec<u32> = below
        .iter()
        .filter(|&&i| d.home[i] != BlockHome::Static)
        .map(|&i| s.blocks()[i].level)
        .collect();
    down.sort_unstable();
    down.dedup();
    let left = below
        .iter()
        .filter(|&&i| d.home[i] == BlockHome::Static)
        .count();
    let sever_below: std::collections::BTreeSet<u32> = sever
        .iter()
        .map(|&b| s.blocks()[b as usize].level)
        .filter(|&l| l < CUT)
        .collect();
    let (st, up) = (percentiles(&step_ms), percentiles(&update_ms));
    let incomplete = app.world().resource::<JoltDiagnostics>().incomplete_steps();
    println!(
        "PROBE cascade member={} reach={:.1} sever_blocks={} sever_levels_below_cut={:?} zone_bodies_killed={} armed={armed} \
         killed_at={killed_at} killed_blocks={killed} island_mass={island_mass:.3e} islands_seen={} remainder_starts={} \
         first_remainder_after_kill={:?} max_remainder_j={max_j:.3e} max_remainder_j_over_m={:.2} impacts={} impact_levels={:?} \
         wakes_after_first_impact={wakes_after} floors_down={} floors_down_list={down:?} lowest={:?} below_demolition={:?} static_below_left={left}/{} \
         refused={refused} most_zone_bodies={most_zone} failures={:?} incomplete={incomplete} step_p50={:.2} step_p95={:.2} \
         update_p50={:.2} update_p95={:.2}",
        member.name,
        reach(s),
        sever.len(),
        sever_below,
        bodies.len(),
        islands.len(),
        remainder.len(),
        first_remainder.map(|f| f.saturating_sub(killed_at)),
        if island_mass > 0.0 {
            max_j / island_mass
        } else {
            0.0
        },
        impacts.len(),
        impacts,
        down.len(),
        down.first(),
        down.iter()
            .filter(|&&l| sever_below.first().is_some_and(|&f| l < f))
            .collect::<Vec<_>>(),
        below.len(),
        failures(&app),
        st.p50,
        st.p95,
        up.p50,
        up.p95,
    );
}

#[test]
#[ignore]
fn probe_demolition_cascade() {
    for member in corpus() {
        run(&member);
    }
}
