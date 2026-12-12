//! Probe C1/C2 of model D (TASK-029 S3c), release, `#[ignore]`: the shipped thrown box at a window,
//! a sill panel, a slab edge and columns at levels 0, 2, 10, 20 of t30x1x1, t30x2x2, t40x1x1 and
//! the seed-42 buildings 541, 626, 759, 622 (each alone), over `impact.force_scale`. Per shot: the
//! steps contact -> first break -> fragment decision -> mask change -> pieces shown -> commit ->
//! native piece -> moving piece; bonds broken by impact (slab bonds, ground bonds, levels 0-2),
//! by gravity; fragment blocks (slabs), island blocks (slabs), pieces; the impact solves (class,
//! hops, bonds, iterations, ms); gravity epochs; max piece speed; contacts dropped on leaving
//! blocks; updates with a blink.
//!
//!
//! `undermine_probe`: the level-0 column row of one side of seed-42 759, 622, 626 (each alone,
//! `STRESS_UNDERMINE_MEMBERS`) struck by thrown boxes until it left, then 10 s: gravity breaks, the
//! decision delay, islands and their fall direction (mass-weighted local-x displacement).
//!
//! Env: `STRESS_HIT_SCALES` (comma list, default the sweep), `STRESS_HIT_MEMBERS` (names),
//! `STRESS_HIT_TARGETS` (window,panel,slab,c0,c2,c10,c20).
//! Run: `cargo test -p game --release --test probes model_d_hit_probe:: -- --ignored --nocapture
//! --test-threads 1`, extract `grep -o "PROBE .*"`.

use crate::common;
use crate::model_d_gates;

use common::model_d::d_setup;
use common::oracle;
use model_d_gates::hits::{ShotReport, Target, shot, synthetic};
use std::sync::Arc;
use structure::Structure;

const RUN_STEPS: u64 = 192;

fn env_list(name: &str) -> Option<Vec<String>> {
    std::env::var(name)
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_string()).collect())
}

fn members() -> Vec<(String, Arc<Structure>)> {
    let setup = d_setup();
    let mut out: Vec<(String, Arc<Structure>)> = [
        ("t30x1x1", 30, (1, 1)),
        ("t30x2x2", 30, (2, 2)),
        ("t40x1x1", 40, (1, 1)),
    ]
    .into_iter()
    .map(|(n, f, b)| (n.to_string(), synthetic(&setup, f, b)))
    .collect();
    let (_, city) = oracle(&setup);
    for i in [541usize, 626, 759, 622] {
        out.push((format!("s42b{i}"), Arc::new(city[i].clone())));
    }
    out
}

fn targets() -> Vec<(&'static str, Target)> {
    vec![
        ("window", Target::Window(10)),
        ("panel", Target::Panel(10)),
        ("slab", Target::SlabEdge(10)),
        ("c0", Target::Column(0)),
        ("c2", Target::Column(2)),
        ("c10", Target::Column(10)),
        ("c20", Target::Column(20)),
    ]
}

fn line(member: &str, target: &str, scale: f64, r: &ShotReport) -> String {
    let d = |a: Option<u64>| match (r.contact_step, a) {
        (Some(c), Some(x)) => format!("{}", x as i64 - c as i64),
        _ => "-".into(),
    };
    let classes: Vec<String> = r
        .solves
        .iter()
        .map(|s| {
            format!(
                "{:?}/r{}/k{}/b{}/it{}/{}/{:.2}ms/g{:.2}",
                s.class,
                s.round,
                s.hops,
                s.bonds,
                s.iterations,
                if s.converged { "ok" } else { "unconv" },
                s.ms,
                if s.applied > 0.0 {
                    s.ground / s.applied
                } else {
                    0.0
                }
            )
        })
        .collect();
    format!(
        "PROBE hit member={member} target={target} scale={scale} block={} contact={:?} \
         d_break={} d_fragment={} d_mask={} d_piece={} d_commit={} d_native={} d_moving={} d_island={} \
         broken_impact={} slab={} ground={} base={} gravity={} fragments={} fragment_slabs={} \
         island_blocks={} island_slabs={} pieces={} epochs={} max_piece_speed={:.2} blinks={} \
         floor_lost={:.2} on_leaving={} scaled={:?} solves=[{}]",
        r.block,
        r.contact_step,
        d(r.first_break_step),
        d(r.fragment_step),
        d(r.mask_step),
        d(r.piece_step),
        d(r.commit_step),
        d(r.native_step),
        d(r.moving_step),
        d(r.island_step),
        r.broken_impact,
        r.broken_slab,
        r.broken_ground,
        r.broken_base,
        r.broken_gravity,
        r.fragment_blocks.len(),
        r.fragment_slabs,
        r.island_blocks,
        r.island_slabs,
        r.pieces,
        r.epochs,
        r.max_piece_speed,
        r.blinks,
        r.floor_lost,
        r.contacts_on_leaving,
        r.scaled,
        classes.join(" ")
    )
}

#[test]
#[ignore]
fn hit_probe() {
    let scales: Vec<f64> = env_list("STRESS_HIT_SCALES").map_or_else(
        || vec![0.01, 0.03, 0.1, 0.3, 1.0],
        |v| v.iter().map(|s| s.parse().expect("scale")).collect(),
    );
    let names = env_list("STRESS_HIT_MEMBERS");
    let wanted = env_list("STRESS_HIT_TARGETS");
    for (name, s) in members() {
        if names.as_ref().is_some_and(|n| !n.contains(&name)) {
            continue;
        }
        for (tname, target) in targets() {
            if wanted
                .as_ref()
                .is_some_and(|w| !w.iter().any(|x| x == tname))
            {
                continue;
            }
            for &scale in &scales {
                let mut setup = d_setup();
                setup.stress.impact.force_scale = scale;
                let start = std::time::Instant::now();
                match shot(setup, &s, target, false, RUN_STEPS) {
                    Some(r) => println!(
                        "{} wall_s={:.1}",
                        line(&name, tname, scale, &r),
                        start.elapsed().as_secs_f64()
                    ),
                    None => println!("PROBE hit member={name} target={tname} absent"),
                }
            }
        }
    }
}

/// Every level-0 column of the `sign` row (local ±x) of `s`, struck by the shipped box from outside
/// until it left the compound (up to 3 throws each, 48 steps apart), then 10 s of watching. Fall
/// direction: the mass-weighted local-x displacement of every island body of the building from its
/// first pose to its last (or its merge), and the share of island mass that moved towards `sign`.
/// Depth of the undermined band from the tower's edge, m (`STRESS_UNDERMINE_DEPTH`, default one
/// column row).
fn undermine_depth() -> f32 {
    std::env::var("STRESS_UNDERMINE_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0)
}

fn undermine_by_throws(name: &str, s: &Arc<Structure>, sign: f32) {
    use bevy::prelude::*;
    use common::model_c::spawn_tower;
    use common::model_d::*;
    use common::steps;
    use game::destruction::stress::BuildingStress;
    use game::destruction::{BlockHome, BreakCause, BuildingDamage, CompoundBlocks, LogEntry};
    use game::proving_ground::ThrowRequest;
    use std::collections::BTreeMap;
    let mut setup = d_setup();
    setup.proving_ground.throw.cooldown_seconds = 0.0;
    let speed = setup.proving_ground.throw.speed;
    let half = setup.proving_ground.throw.radius;
    let mut app = open_d(setup, 1);
    let root = spawn_tower(&mut app, Arc::clone(s), 0);
    wait_precompute(&mut app, root);
    let id = stable_id(&app, root);
    let frame = *s.frame();
    let out = frame.rotation * Vec3::X * sign;
    let columns: Vec<(u32, f32)> = (0u32..)
        .zip(s.blocks())
        .filter(|(_, b)| b.kind == structure::BlockKind::Column && b.level == 0)
        .map(|(i, b)| (i, sign * b.center.x))
        .collect();
    let edge = columns
        .iter()
        .map(|c| c.1)
        .fold(f32::NEG_INFINITY, f32::max);
    let row: Vec<u32> = columns
        .iter()
        .filter(|c| c.1 >= edge - undermine_depth())
        .map(|c| c.0)
        .collect();
    let standing = |app: &App, block: u32| {
        let d = app.world().get::<BuildingDamage>(root);
        let st = app.world().get::<BuildingStress>(root);
        d.is_none_or(|d| d.home[block as usize] == BlockHome::Static)
            && st.is_none_or(|st| !st.leaving.contains_key(&block))
    };
    // Island poses: entity -> (mass, first COM, last COM).
    let mut islands: BTreeMap<Entity, (f64, Vec3, Vec3)> = BTreeMap::new();
    let com = |app: &App, e: Entity| -> Option<(f64, Vec3)> {
        let d = app.world().get::<BuildingDamage>(root)?;
        let compound = app.world().get::<CompoundBlocks>(root)?;
        let pose = *app.world().get::<Transform>(e)?;
        let (mut m, mut p) = (0.0f64, Vec3::ZERO);
        for (block, home) in (0u32..).zip(&d.home) {
            if *home == BlockHome::Island(e) {
                let child = app.world().get::<Transform>(compound.0[block as usize])?;
                let mass = f64::from(s.blocks()[block as usize].mass);
                m += mass;
                p += pose.mul_transform(*child).translation * mass as f32;
            }
        }
        (m > 0.0).then(|| (m, p / m as f32))
    };
    let observe = |app: &App, islands: &mut BTreeMap<Entity, (f64, Vec3, Vec3)>| {
        let live: Vec<Entity> = app
            .world()
            .get::<BuildingStress>(root)
            .map(|st| st.islands_mass.keys().copied().collect())
            .unwrap_or_default();
        for e in live {
            if let Some((m, p)) = com(app, e) {
                islands
                    .entry(e)
                    .and_modify(|x| {
                        x.0 = m;
                        x.2 = p
                    })
                    .or_insert((m, p, p));
            }
        }
    };
    let mut throws = 0;
    let start = steps(&app);
    for &c in &row {
        for _ in 0..3 {
            if !standing(&app, c) {
                break;
            }
            let b = &s.blocks()[c as usize];
            let face = frame.to_world(b.center) + out * b.half_extents.x;
            let gap = (0.5 * speed).clamp(4.0, 30.0);
            let t = gap / speed;
            let origin = face + out * (half + gap) + Vec3::Y * (0.5 * 9.81 * t * t);
            if std::env::var("STRESS_UNDERMINE_HIT").is_ok() {
                app.world_mut().write_message(game::destruction::DamageHit {
                    center: frame.to_world(b.center),
                    direction: -out,
                    radius: Some(0.3),
                });
            } else {
                app.world_mut().write_message(ThrowRequest {
                    origin,
                    direction: -out,
                });
            }
            throws += 1;
            for _ in 0..48 {
                app.update();
                observe(&app, &mut islands);
            }
        }
    }
    let removed = row.iter().filter(|&&c| !standing(&app, c)).count();
    let undermined_at = steps(&app);
    for _ in 0..640 {
        app.update();
        observe(&app, &mut islands);
    }
    let log = entries(&app);
    let first_gravity = log.iter().find_map(|e| match e {
        LogEntry::BondBroken {
            step,
            building,
            cause: BreakCause::Gravity { .. },
            ..
        } if *building == id && *step >= start => Some(*step),
        _ => None,
    });
    let gravity = log
        .iter()
        .filter(|e| {
            matches!(e, LogEntry::BondBroken { building, cause: BreakCause::Gravity { .. }, .. } if *building == id)
        })
        .count();
    let impact = log
        .iter()
        .filter(|e| matches!(e, LogEntry::BondBroken { building, cause: BreakCause::Impact, .. } if *building == id))
        .count();
    let island_impact = log
        .iter()
        .filter(|e| matches!(e, LogEntry::BondBroken { building, cause: BreakCause::IslandImpact, .. } if *building == id))
        .count();
    let splits = log
        .iter()
        .filter(|e| matches!(e, LogEntry::Separated { building, island: Some(_), .. } if *building == id))
        .count();
    // What the building ends as: island bodies (and their blocks), live pieces, rubble.
    let end_islands: BTreeMap<Entity, usize> = {
        let mut m = BTreeMap::new();
        if let Some(d) = app.world().get::<BuildingDamage>(root) {
            for h in &d.home {
                if let BlockHome::Island(e) = *h {
                    *m.entry(e).or_insert(0usize) += 1;
                }
            }
        }
        m
    };
    let (live_pieces, rubble_pieces) = {
        let world = app.world_mut();
        let live = world
            .query::<&game::destruction::stress::FragmentBody>()
            .iter(world)
            .filter(|p| p.building == root)
            .count();
        let rubble = world
            .query::<&game::destruction::stress::RubbleFragment>()
            .iter(world)
            .filter(|p| p.building == root)
            .count();
        (live, rubble)
    };
    let rubble_blocks = app.world().get::<BuildingDamage>(root).map_or(0, |d| {
        d.home
            .iter()
            .filter(|h| matches!(h, BlockHome::Rubble(_)))
            .count()
    });
    let mut sizes: Vec<usize> = end_islands.values().copied().collect();
    sizes.sort_unstable_by(|a, b| b.cmp(a));
    sizes.truncate(8);
    let total: f64 = islands.values().map(|x| x.0).sum();
    let local_dx =
        |x: &(f64, Vec3, Vec3)| sign * frame.to_local(x.2).x - sign * frame.to_local(x.1).x;
    let lean: f64 = islands
        .values()
        .map(|x| x.0 * f64::from(local_dx(x)))
        .sum::<f64>()
        / total.max(1.0);
    let toward: f64 = islands
        .values()
        .filter(|x| local_dx(x) > 0.0)
        .map(|x| x.0)
        .sum::<f64>()
        / total.max(1.0);
    let heaviest = islands
        .values()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|x| (x.0, local_dx(x), x.2.y - x.1.y));
    println!(
        "PROBE undermine member={name} side={sign} row={} throws={throws} removed={removed} \
         steps_throwing={} first_gravity_break_after_first_throw={:?} impact_breaks={impact} gravity_breaks={gravity} \
         islands={} island_mass={total:.0} structure_mass={:.0} lean_m={lean:.2} share_toward={toward:.2} \
         heaviest=(mass {:.0}, dx {:.2}, dy {:.2}) refused={} static_left={} island_impact_breaks={island_impact}          island_splits={splits} end_island_bodies={} end_island_sizes={sizes:?} end_live_pieces={live_pieces}          end_rubble_blocks={rubble_blocks} end_rubble_pieces={rubble_pieces} end_bodies={}",
        row.len(),
        undermined_at - start,
        first_gravity.map(|f| f as i64 - start as i64),
        islands.len(),
        s.total_mass(),
        heaviest.map_or(0.0, |h| h.0),
        heaviest.map_or(0.0, |h| h.1),
        heaviest.map_or(0.0, |h| h.2),
        stats(&app).refused,
        app.world().get::<BuildingDamage>(root).map_or(0, |d| d
            .home
            .iter()
            .filter(|h| **h == BlockHome::Static)
            .count()),
        end_islands.len(),
        end_islands.len() + live_pieces
    );
}

#[test]
#[ignore]
fn undermine_probe() {
    let setup = d_setup();
    let (_, city) = oracle(&setup);
    let names = env_list("STRESS_UNDERMINE_MEMBERS")
        .unwrap_or_else(|| vec!["759".into(), "622".into(), "626".into()]);
    for n in names {
        let i: usize = n.parse().expect("building index");
        let s = Arc::new(city[i].clone());
        for sign in [1.0, -1.0] {
            undermine_by_throws(&format!("s42b{i}"), &s, sign);
        }
    }
}
