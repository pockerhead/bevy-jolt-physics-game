//! P2 `probe_zone_loads` (TASK-024): loads on the welds of a woken, non-severing damage zone with
//! no push, per solver variant. Synthetic towers (city compounds off): 30 floors 1x1 and 2x2 bays,
//! hit at the facade on the ground floor and the middle floor, radius 3 and 6 m, at the smallest
//! distance outside the facade whose oracle zone does not sever. Per case: wake and commit steps,
//! the wall time of the commit update and the next one, per bond kind the largest weld force over
//! `max_force` in the first 64 steps after the commit and after them, the step of the last ratio
//! above 0.5, the arming step and reason (asleep or timeout), the first step at which every zone
//! body sleeps, the largest zone-body drift from its design pose, and the weld breaks over 20 s.
//!
//! Prints `PROBE ...` lines and asserts only harness conditions.
//! Run: `cargo test -p game --release --test probes model_c_zone_probe:: -- --ignored --nocapture
//! --test-threads 1`, then `grep -o "PROBE .*"`.

use crate::common;
use crate::model_c_gates;

use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use common::model_c::{facade_point, hit, open_app, rest_off, seen, spawn_tower, tower};
use common::{body_of, c_setup, steps};
use game::destruction::{BuildingDamage, DestructionWeld, ZoneBlock};
use game::proving_ground::config::WeldSolver;
use model_c_gates::scenes::{outs, severs};
use model_c_gates::zone::oracle_zone;
use oxijolt_bevy::{JointBroken, JointImpulse, JointImpulses, JoltWorld};
use std::time::Instant;
use structure::{BondKind, Structure};

const TRANSIENT_STEPS: u64 = 64;
/// 20 s at 64 Hz.
const RUN_STEPS: u64 = 1280;
const KINDS: [BondKind; 4] = [
    BondKind::Ground,
    BondKind::Vertical,
    BondKind::Lateral,
    BondKind::Attachment,
];

#[derive(Clone, Copy, Default)]
struct KindLoad {
    transient: f32,
    steady: f32,
}

fn zone_case(s: &Structure, level: u32, radius: f32) -> Option<(Vec3, Vec<u32>, f32)> {
    let intact = s.intact_state();
    outs(radius).find_map(|out| {
        let center = facade_point(s, level, 0.0, out);
        let zone = oracle_zone(s, &intact, center, radius).blocks;
        (!zone.is_empty() && !severs(s, &zone)).then_some((center, zone, out))
    })
}

fn run_case(
    name: &str,
    floors: u32,
    bays: (u32, u32),
    level: u32,
    radius: f32,
    solver: Option<WeldSolver>,
) {
    let mut setup = rest_off(c_setup());
    setup.destruction.hit.radius = radius;
    setup.destruction.welds.solver = solver;
    let substeps = setup.physics.substeps as f32;
    let s = tower(&setup, floors, bays, Vec2::new(60.0, 60.0));
    let Some((center, zone, out)) = zone_case(&s, level, radius) else {
        println!("PROBE zone_loads case={name} level={level} radius={radius} no_non_severing_zone");
        return;
    };
    let mut app = open_app(setup, 1);
    let dt = app
        .world()
        .resource::<Time<Fixed>>()
        .timestep()
        .as_secs_f32()
        / substeps;
    let root = spawn_tower(&mut app, std::sync::Arc::clone(&s), 0);
    hit(&mut app, center, Vec3::ZERO);
    let hit_step = steps(&app);
    let mut commit = None;
    let mut created = None;
    let mut commit_ms = 0.0f32;
    let mut next_ms = 0.0f32;
    let mut loads = [KindLoad::default(); 4];
    let mut last_half = None;
    let mut asleep_at = None;
    let mut drift = 0.0f32;
    let end = hit_step + RUN_STEPS;
    while steps(&app) < end {
        let t = Instant::now();
        app.update();
        let ms = t.elapsed().as_secs_f32() * 1e3;
        let step = steps(&app);
        let bodies: Vec<(Entity, u32)> = {
            let world = app.world_mut();
            world
                .query::<(Entity, &ZoneBlock)>()
                .iter(world)
                .map(|(e, z)| (e, z.block))
                .collect()
        };
        if bodies.is_empty() {
            continue;
        }
        if commit.is_none() {
            commit = Some(step);
            commit_ms = ms;
            continue;
        }
        if created.is_none() {
            created = Some(step);
            next_ms = ms;
        }
        let since = step - commit.unwrap_or(step);
        let welds: Vec<(Entity, u32)> = {
            let world = app.world_mut();
            world
                .query::<(Entity, &DestructionWeld)>()
                .iter(world)
                .map(|(e, w)| (e, w.bond))
                .collect()
        };
        let entities: Vec<Entity> = welds.iter().map(|w| w.0).collect();
        let readouts: Vec<Option<JointImpulse>> = app
            .world_mut()
            .run_system_once(move |impulses: JointImpulses| {
                entities
                    .iter()
                    .map(|&e| impulses.get(e))
                    .collect::<Vec<_>>()
            })
            .expect("GATE BROKEN: JointImpulses");
        for ((_, bond), r) in welds.iter().zip(readouts) {
            let Some(JointImpulse::Fixed { position, .. }) = r else {
                continue;
            };
            let b = &s.bonds()[*bond as usize];
            let ratio = Vec3::new(position.x, position.y, position.z).length() / dt / b.max_force;
            let k = KINDS.iter().position(|&k| k == b.kind).expect("bond kind");
            let l = &mut loads[k];
            if since <= TRANSIENT_STEPS {
                l.transient = l.transient.max(ratio);
            } else {
                l.steady = l.steady.max(ratio);
            }
            if ratio > 0.5 {
                last_half = Some(since);
            }
        }
        let mut all_asleep = true;
        for &(e, block) in &bodies {
            let Some(id) = body_of(&mut app, e) else {
                all_asleep = false;
                continue;
            };
            let jolt = app.world().resource::<JoltWorld>();
            let Ok(body) = jolt.body(id) else { continue };
            all_asleep &= !body.is_active();
            let p = body.position();
            let want = s.frame().to_world(s.blocks()[block as usize].center);
            let d = Vec3::new(p.x, p.y, p.z).distance(want);
            drift = drift.max(d);
        }
        if all_asleep && asleep_at.is_none() {
            asleep_at = Some(since);
        }
    }
    let damage = app
        .world()
        .get::<BuildingDamage>(root)
        .expect("GATE BROKEN: no damage");
    let armed = damage.zones.first().and_then(|z| z.armed_at);
    let clock = damage.clock;
    let breaks = seen::<JointBroken>(&app).len();
    let welds = damage.welds.len();
    let fmt = |l: KindLoad| format!("{:.3}/{:.3}", l.transient, l.steady);
    println!(
        "PROBE zone_loads case={name} level={level} radius={radius} out={out} solver={} blocks={} \
         welds={welds} hit_step={hit_step} commit_step={:?} created_step={:?} commit_update_ms={commit_ms:.2} \
         next_update_ms={next_ms:.2} ground={} vertical={} lateral={} attachment={} \
         last_ratio_above_half={last_half:?} armed_step={armed:?} op_finish_step={clock} \
         all_asleep_after={asleep_at:?} max_drift_m={drift:.5} breaks_20s={breaks}",
        solver.map_or("none".to_string(), |v| format!(
            "{}/{}",
            v.velocity_steps, v.position_steps
        )),
        zone.len(),
        commit,
        created,
        fmt(loads[0]),
        fmt(loads[1]),
        fmt(loads[2]),
        fmt(loads[3]),
    );
}

#[test]
#[ignore]
fn probe_zone_loads() {
    let solvers = [
        None,
        Some(WeldSolver {
            priority: 0,
            velocity_steps: 40,
            position_steps: 2,
        }),
    ];
    for (name, bays) in [("t30x1x1", (1, 1)), ("t30x2x2", (2, 2))] {
        for level in [0, 15] {
            for radius in [3.0, 6.0] {
                for solver in solvers {
                    run_case(name, 30, bays, level, radius, solver);
                }
            }
        }
    }
}
