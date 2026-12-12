//! P1b (TASK-026): why a tower severed at level 15 with the shipped push 3000 drops its upper part
//! beside the remainder. Standalone towers (city compounds off): t30x1x1, t30x2x2, t40x1x1 and the
//! seed-42 city towers 541, 626, 759, 622 (structures from the oracle, spawned alone). Axis hit at
//! level 15, radius = reach + 0.5 m, shipped push along +X.
//!
//! - Mechanism runs (impacts off, every zone body opted in to contact messages, probe only): per
//!   step around arming, the heaviest island's velocity, its momentum change along x, the x impulse
//!   its live welds put on it (the plugin's `JointImpulses`), the rest (contacts), zone↔island
//!   contact starts and weld breaks on the island, the fastest zone body.
//! - Cascade runs (shipped impact values, no opt-in): island↔remainder starts, impacts, floors lost
//!   below the cut, the heaviest island's block-centroid x/z offset from the cut axis at its first
//!   ground contact and at the end, the fastest zone body.
//!
//! Prints `PROBE ...` lines and asserts only harness conditions.
//! Run: `cargo test -p game --release --test probes model_c_kick_probe:: -- --ignored --nocapture
//! --test-threads 1`, then `grep -o "PROBE .*"`.

use crate::common;
use crate::model_c_gates;

use bevy::prelude::*;
use common::model_c::{damage, impacts_off, log, open_app, run_until, spawn_tower, tower};
use common::{c_setup, steps};
use game::destruction::{
    BlockHome, BuildingDamage, DestructionSystems, IslandBlock, IslandRoot, LogEntry, ZoneBlock,
};
use game::proving_ground::GroundCollider;
use model_c_gates::island::{axis_point, reach};
use model_c_gates::scenes::SITE;
use oxijolt_bevy::{
    CollisionEventsEnabled, CollisionStart, JointBroken, JointImpulse, JointImpulses, JoltEntities,
    JoltWorld, Mass, PhysicsStep, PhysicsSystems,
};
use std::collections::BTreeSet;
use std::sync::Arc;
use structure::Structure;

const WATCH_STEPS: u64 = 1280;
const CAP: u64 = 4096;
const CUT: u32 = 15;
/// Steps around arming printed per step.
const WINDOW: u64 = 24;
const DT: f32 = 1.0 / 64.0;
const G: f32 = 9.81;
const CITY: [usize; 4] = [541, 626, 759, 622];

#[derive(Clone, Copy, Debug)]
struct Island {
    entity: Entity,
    mass: f32,
    v: Vec3,
    w: Vec3,
    centroid: Vec3,
}

#[derive(Clone, Debug)]
struct Row {
    step: u64,
    island: Option<Island>,
    /// Sum of the impulses the live welds put on the island this step, N·s.
    weld: Vec3,
    welds: u32,
    zone_max_speed: f32,
}

#[derive(Resource, Default)]
struct Kick {
    root: Option<Entity>,
    structure: Option<Arc<Structure>>,
    opt_in: bool,
    rows: Vec<Row>,
    starts: Vec<CollisionStart>,
    broken: Vec<JointBroken>,
}

#[allow(clippy::too_many_arguments)]
fn sample(
    mut kick: ResMut<Kick>,
    step: Res<PhysicsStep>,
    mut starts: MessageReader<CollisionStart>,
    mut broken: MessageReader<JointBroken>,
    bodies: JoltEntities,
    jolt: Res<JoltWorld>,
    joints: JointImpulses,
    damages: Query<&BuildingDamage>,
    islands: Query<(Entity, &Mass, &Transform), With<IslandRoot>>,
    blocks: Query<(&ChildOf, &Transform), With<IslandBlock>>,
    zones: Query<Entity, With<ZoneBlock>>,
    ground: Query<Entity, With<GroundCollider>>,
) {
    kick.starts.extend(starts.read().cloned());
    kick.broken.extend(broken.read().cloned());
    let (Some(root), Some(s)) = (kick.root, kick.structure.clone()) else {
        return;
    };
    let native = |e: Entity| {
        bodies
            .body_of(e)
            .and_then(|id| jolt.body(id).ok())
            .map(|b| {
                let v = b.linear_velocity();
                let w = b.angular_velocity();
                (Vec3::new(v.x, v.y, v.z), Vec3::new(w.x, w.y, w.z))
            })
    };
    let island = islands
        .iter()
        .max_by(|a, b| a.1.0.total_cmp(&b.1.0))
        .and_then(|(e, m, t)| {
            let (v, w) = native(e)?;
            let (sum, n) = blocks
                .iter()
                .filter(|(c, _)| c.parent() == e)
                .fold((Vec3::ZERO, 0u32), |(s, n), (_, l)| {
                    (s + t.transform_point(l.translation), n + 1)
                });
            Some(Island {
                entity: e,
                mass: m.0,
                v,
                w,
                centroid: sum / n.max(1) as f32,
            })
        });
    let (mut weld, mut welds) = (Vec3::ZERO, 0);
    if let (Some(i), Ok(d)) = (island, damages.get(root)) {
        let ground = ground.iter().next();
        for (&bond, &joint) in &d.welds {
            let Some((a, b)) = d.weld_ends(&s, bond, root, ground) else {
                continue;
            };
            let sign = if b == i.entity {
                1.0
            } else if a == i.entity {
                -1.0
            } else {
                continue;
            };
            if let Some(JointImpulse::Fixed { position, .. }) = joints.get(joint) {
                weld += sign * position;
                welds += 1;
            }
        }
    }
    let zone_max_speed = zones
        .iter()
        .filter_map(|e| native(e).map(|(v, _)| v.length()))
        .fold(0.0, f32::max);
    kick.rows.push(Row {
        step: step.get(),
        island,
        weld,
        welds,
        zone_max_speed,
    });
}

fn opt_in(kick: Res<Kick>, added: Query<Entity, Added<ZoneBlock>>, mut commands: Commands) {
    if kick.opt_in {
        for e in &added {
            commands.entity(e).try_insert(CollisionEventsEnabled);
        }
    }
}

fn floors(s: &Structure) -> u32 {
    s.blocks().iter().map(|b| b.level).max().unwrap_or(0) + 1
}

fn run(name: &str, s: &Arc<Structure>, mech: bool) {
    let mut setup = c_setup();
    if mech {
        setup = impacts_off(setup);
    }
    setup.destruction.hit.radius = reach(s) + 0.5;
    let mut app = open_app(setup, 1);
    app.init_resource::<Kick>().add_systems(
        FixedPostUpdate,
        (
            sample
                .after(PhysicsSystems::Breakables)
                .before(DestructionSystems::Impacts),
            opt_in.after(DestructionSystems::Advance),
        ),
    );
    app.world_mut().resource_mut::<Kick>().opt_in = mech;
    let root = spawn_tower(&mut app, Arc::clone(s), 0);
    {
        let mut k = app.world_mut().resource_mut::<Kick>();
        k.root = Some(root);
        k.structure = Some(Arc::clone(s));
    }
    let axis = axis_point(s, CUT);
    common::model_c::hit(&mut app, axis, Vec3::X);
    assert!(
        run_until(&mut app, CAP, |a| damage(a, root)
            .and_then(|d| d.zones.first())
            .is_some_and(|z| z.armed_at.is_some())),
        "GATE BROKEN: {name}: the sever zone did not arm"
    );
    let armed = steps(&app);
    while steps(&app) < armed + WATCH_STEPS {
        app.update();
    }
    let ground = {
        let world = app.world_mut();
        world
            .query_filtered::<Entity, With<GroundCollider>>()
            .iter(world)
            .next()
    };
    let kick = app.world().resource::<Kick>();
    let rows = &kick.rows;
    let heavy = rows
        .iter()
        .filter_map(|r| r.island)
        .max_by(|a, b| a.mass.total_cmp(&b.mass))
        .expect("GATE BROKEN: no island");
    let islands: BTreeSet<Entity> = rows
        .iter()
        .filter_map(|r| r.island.map(|i| i.entity))
        .collect();
    let mine = |r: &Row| r.island.filter(|i| i.entity == heavy.entity);
    let zone_peak = rows.iter().map(|r| r.zone_max_speed).fold(0.0, f32::max);
    let zone_at_8 = rows
        .iter()
        .find(|r| r.step == armed + 8)
        .map_or(f32::NAN, |r| r.zone_max_speed);
    let peak_h = rows
        .iter()
        .filter_map(|r| mine(r).map(|i| (r.step, i.v.xz().length())))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0, f32::NAN));
    // Momentum change along x of the heaviest island vs the x impulse of its welds.
    let (mut dp, mut weld, mut lines) = (0.0f32, 0.0f32, Vec::new());
    let island_starts = |from: u64, to: u64, what: &dyn Fn(Entity) -> bool| {
        let mut n = 0;
        let mut j = 0.0;
        for st in &kick.starts {
            if st.step < from || st.step > to {
                continue;
            }
            for (me, o) in [(st.entity1, st.entity2), (st.entity2, st.entity1)] {
                if islands.contains(&me) && what(o) {
                    n += 1;
                    j += st.impact.normal_impulse().unwrap_or(0.0);
                }
            }
        }
        (n, j)
    };
    let is_zone = |e: Entity| !islands.contains(&e) && Some(e) != ground && e != root;
    for pair in rows.windows(2) {
        let (Some(a), Some(b)) = (mine(&pair[0]), mine(&pair[1])) else {
            continue;
        };
        let step = pair[1].step;
        if step + 2 < armed || step > armed + WINDOW {
            continue;
        }
        let dpx = heavy.mass * (b.v.x - a.v.x);
        let dpy = heavy.mass * (b.v.y - a.v.y + G * DT);
        dp += dpx;
        weld += pair[1].weld.x;
        let (zn, zj) = island_starts(step, step, &is_zone);
        let br = kick
            .broken
            .iter()
            .filter(|x| x.step == step && x.bodies.contains(&heavy.entity))
            .count();
        if mech {
            lines.push(format!(
                "PROBE kickstep member={name} step={step} rel={} vx={:.3} vy={:.3} \
                 w={:.4} dpx={dpx:.0} weld_x={:.0} rest_x={:.0} dpy_nongrav={dpy:.0} weld_y={:.0} \
                 welds={} broken_on_island={br} zone_island_starts={zn} zone_island_j={zj:.0} \
                 zone_max_speed={:.1}",
                step as i64 - armed as i64,
                b.v.x,
                b.v.y,
                b.w.length(),
                pair[1].weld.x,
                dpx - pair[1].weld.x,
                pair[1].weld.y,
                pair[1].welds,
                pair[1].zone_max_speed,
            ));
        }
    }
    for l in lines {
        println!("{l}");
    }
    let (rem_n, rem_j) = island_starts(0, u64::MAX, &|o| o == root);
    let (zone_n, zone_j) = island_starts(0, u64::MAX, &is_zone);
    let first_ground = kick
        .starts
        .iter()
        .filter(|st| {
            (st.entity1 == heavy.entity && Some(st.entity2) == ground)
                || (st.entity2 == heavy.entity && Some(st.entity1) == ground)
        })
        .map(|st| st.step)
        .min();
    let offset_at = |step: Option<u64>| {
        step.and_then(|t| rows.iter().find(|r| r.step == t).and_then(mine))
            .map(|i| i.centroid.xz() - axis.xz())
    };
    let last = rows
        .iter()
        .rev()
        .find_map(mine)
        .map(|i| i.centroid.xz() - axis.xz());
    let impacts = log(&app)
        .iter()
        .filter(|e| matches!(e, LogEntry::Impact { .. }))
        .count();
    let released = log(&app)
        .iter()
        .filter(|e| matches!(e, LogEntry::Released { .. }))
        .count();
    let d = damage(&app, root).expect("damage");
    let lost: BTreeSet<u32> = (0..s.blocks().len())
        .filter(|&i| d.home[i] != BlockHome::Static && s.blocks()[i].level < CUT)
        .map(|i| s.blocks()[i].level)
        .collect();
    let below = s.blocks().iter().filter(|b| b.level < CUT).count();
    let left = (0..s.blocks().len())
        .filter(|&i| d.home[i] == BlockHome::Static && s.blocks()[i].level < CUT)
        .count();
    let broken_island: Vec<u64> = kick
        .broken
        .iter()
        .filter(|x| x.bodies.contains(&heavy.entity))
        .map(|x| x.step)
        .collect();
    println!(
        "PROBE kick member={name} mech={mech} floors={} reach={:.2} armed={armed} \
         island_mass={:.0} window_dpx={dp:.0} window_weld_x={weld:.0} window_rest_x={:.0} \
         peak_island_hspeed={:.2}@{} zone_peak_speed={zone_peak:.1} zone_speed_at_arm+8={zone_at_8:.1} \
         island_weld_breaks={} first_island_break={:?} zone_island_starts={zone_n} zone_island_j={zone_j:.0} \
         remainder_starts={rem_n} remainder_j={rem_j:.0} impacts={impacts} released={released} floors_down={} \
         floors_down_list={lost:?} static_below_cut={left}/{below} first_ground={first_ground:?} \
         offset_at_ground={:?} offset_end={last:?}",
        floors(s),
        reach(s),
        heavy.mass,
        dp - weld,
        peak_h.1,
        peak_h.0 as i64 - armed as i64,
        broken_island.len(),
        broken_island.first().map(|&t| t as i64 - armed as i64),
        lost.len(),
        offset_at(first_ground),
    );
}

fn members() -> Vec<(String, Arc<Structure>)> {
    let setup = c_setup();
    let mut out: Vec<(String, Arc<Structure>)> = vec![
        ("t30x1x1".into(), tower(&setup, 30, (1, 1), SITE)),
        ("t30x2x2".into(), tower(&setup, 30, (2, 2), SITE)),
        ("t40x1x1".into(), tower(&setup, 40, (1, 1), SITE)),
    ];
    let (_, structures) = common::oracle(&setup);
    for i in CITY {
        let s = structures[i].clone();
        assert!(
            floors(&s) > CUT + 2,
            "GATE BROKEN: city {i} has {} floors",
            floors(&s)
        );
        out.push((format!("city{i}"), Arc::new(s)));
    }
    out
}

#[test]
#[ignore]
fn probe_kick_mechanism() {
    for (name, s) in members() {
        run(&name, &s, true);
    }
}

#[test]
#[ignore]
fn probe_kick_cascade() {
    for (name, s) in members() {
        run(&name, &s, false);
    }
}
