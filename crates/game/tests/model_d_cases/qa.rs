// Adversarial model D scenes (TASK-029 QA): `include!`d by `model_d.rs` (items only, the root's
// imports). A hinged island hit by the shipped ball, and two towers toppled onto one neighbour.

/// Hinge joints no live model D state owns, and hinges whose island or joint is gone.
fn qa_hinge_orphans(app: &mut bevy::prelude::App) -> (usize, usize) {
    use bevy::prelude::*;
    use game::destruction::stress::BuildingStress;
    use oxijolt_bevy::HingeJoint;
    let world = app.world_mut();
    let hinges: Vec<(Entity, Entity, Entity)> = world
        .query::<&BuildingStress>()
        .iter(world)
        .flat_map(|s| {
            s.hinges
                .iter()
                .map(|(&island, h)| (island, h.joint, h.anchor))
                .collect::<Vec<_>>()
        })
        .collect();
    let owned: std::collections::BTreeSet<Entity> = hinges.iter().map(|h| h.1).collect();
    let stray = world
        .query_filtered::<Entity, With<HingeJoint>>()
        .iter(world)
        .filter(|e| !owned.contains(e))
        .count();
    let dangling = hinges
        .iter()
        .filter(|(island, joint, anchor)| {
            world.get_entity(*island).is_err()
                || world.get_entity(*joint).is_err()
                || world.get_entity(*anchor).is_err()
        })
        .count();
    (stray, dangling)
}

/// The shipped ball thrown at an island while it hangs on its hinge (t30x2x2, +x column row
/// undermined): the hit breaks island bonds, the hinge goes no later than the tick the island's
/// split is queued, no joint is ever left without its owner or its island, and the watch and end
/// laws hold.
#[test]
fn qa_ball_on_hinged_island() {
    qa_hinged_island_hit(false);
}

/// [`qa_ball_on_hinged_island`] with a 1.5 m demolition hit (`DamageHit`, the J key) at the same
/// face block instead of the ball: a split of the hinged island without a push on its joint.
#[test]
fn qa_demolition_on_hinged_island() {
    qa_hinged_island_hit(true);
}

fn qa_hinged_island_hit(demolition: bool) {
    use bevy::prelude::*;
    use game::destruction::stress::StressWhole;
    use game::destruction::stress::hinge::{HingeEvent, HingeRelease};
    use game::destruction::{BreakCause, LogEntry};
    use game::proving_ground::ThrowRequest;
    let mut setup = d_setup();
    setup.proving_ground.throw.cooldown_seconds = 0.0;
    let speed = setup.proving_ground.throw.speed;
    let radius = setup.proving_ground.throw.radius;
    let mut scene = tower_scene(setup, 30, (2, 2));
    scene.app.init_resource::<StressWhole>();
    let root = scene.root;
    let id = stable_id(&scene.app, root);
    let s = std::sync::Arc::clone(&scene.structure);
    hinge::Undermine::Row.apply(&mut scene.app, &s, 1.0);
    // Until the island hangs on its hinge.
    let mut hinged = None;
    for _ in 0..960 {
        scene.app.update();
        if let Some(st) = stress(&scene.app, root)
            && let Some((&island, _)) = st.hinges.iter().next()
        {
            hinged = Some(island);
            break;
        }
    }
    let island = hinged.expect("GATE BROKEN: no hinge formed on t30x2x2");
    let formed_at = common::steps(&scene.app);
    let blocks = model_d_gates::islands::islands_of(&scene.app, root)
        .remove(&island)
        .expect("GATE BROKEN: the hinged island holds no block");
    // A block of the island's -z face at its middle level.
    let levels: Vec<u32> = blocks
        .iter()
        .map(|&b| s.blocks()[b as usize].level)
        .collect();
    let mid = (levels.iter().min().unwrap() + levels.iter().max().unwrap()) / 2;
    let face_z = blocks
        .iter()
        .map(|&b| s.blocks()[b as usize].min().z)
        .fold(f32::INFINITY, f32::min);
    let aimed = blocks
        .iter()
        .copied()
        .filter(|&b| {
            let blk = &s.blocks()[b as usize];
            blk.level == mid && blk.min().z < face_z + 0.6
        })
        .min_by(|&x, &y| {
            let d = |b: u32| s.blocks()[b as usize].center.x.abs();
            d(x).total_cmp(&d(y)).then(x.cmp(&y))
        })
        .expect("GATE BROKEN: no face block at the island's middle level");
    let b = &s.blocks()[aimed as usize];
    let frame = model_d_gates::islands::frame_of(&scene.app, island);
    let point = frame.to_world(Vec3::new(b.center.x, b.center.y, b.min().z));
    let dir = (frame.rotation * Vec3::Z).with_y(0.0).normalize();
    let gap = 3.0;
    let t = gap / speed;
    let origin = point - dir * (radius + gap) + Vec3::Y * (0.5 * 9.81 * t * t);
    if demolition {
        demolish(&mut scene.app, point + dir * b.half_extents.z, dir, 1.5);
    } else {
        scene.app.world_mut().write_message(ThrowRequest {
            origin,
            direction: dir,
        });
    }
    let from = common::steps(&scene.app);
    let mut orphan_updates = Vec::new();
    let w = watch(&mut scene, 480, |app| {
        let (stray, dangling) = qa_hinge_orphans(app);
        if stray + dangling > 0 {
            orphan_updates.push((common::steps(app), stray, dangling));
        }
    });
    let mut laws = w.laws;
    let settle = watch_until(&mut scene, 32, |_| {}, |app| !in_flight(app, root));
    laws.extend(settle.laws);
    laws.extend(model_d_gates::whole::check_due(&scene.app));
    laws.extend(check_end(&mut scene.app, 0));
    let log = entries(&scene.app);
    let hit_breaks: Vec<u64> = log
        .iter()
        .filter_map(|e| match e {
            LogEntry::BondBroken {
                step,
                building,
                cause: BreakCause::IslandImpact,
                ..
            } if *building == id && *step >= from => Some(*step),
            LogEntry::Separated { step, building, .. }
                if demolition && *building == id && *step >= from =>
            {
                Some(*step)
            }
            _ => None,
        })
        .collect();
    let released = log.iter().find_map(|e| match e {
        LogEntry::Hinge {
            step,
            building,
            event: HingeEvent::Released { reason, .. },
            ..
        } if *building == id => Some((*step, *reason)),
        _ => None,
    });
    let first_hit = hit_breaks.first().copied();
    println!(
        "GATE qa_hinged demolition={demolition} formed_at={formed_at} thrown_at={from} island_blocks={} aimed={aimed} first_hit={first_hit:?} hit_breaks={} released={released:?} orphans={orphan_updates:?} laws={}",
        blocks.len(),
        hit_breaks.len(),
        laws.len()
    );
    let (hit, (released_at, reason)) = (
        first_hit.expect("GATE BROKEN: the hit broke or took nothing of the hinged island"),
        released.expect("GATE BROKEN: the hinge never went"),
    );
    assert!(
        hit <= released_at,
        "GATE BROKEN: the hinge went at {released_at} ({reason:?}) before the ball's first break at {hit}"
    );
    assert!(
        orphan_updates.is_empty(),
        "QA hinge orphans (step, stray joints, hinges with a gone island/joint/anchor): {orphan_updates:?}"
    );
    let split_after_hit = log.iter().any(|e| {
        matches!(e, LogEntry::Separated { step, building, .. } | LogEntry::Island { step, building, .. }
            if *building == id && *step >= hit && *step <= released_at)
    });
    println!(
        "GATE qa_hinged demolition={demolition} split_between_hit_and_release={split_after_hit} reason={reason:?}"
    );
    if reason != HingeRelease::Split {
        assert!(
            !split_after_hit || released_at == hit,
            "QA: the hinged island split after the hit at {hit} but its hinge went only at {released_at} ({reason:?})"
        );
    }
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// Two seed-42 towers toppled onto one neighbour in the same tick: 541 (towards local +z) and 542
/// (towards local -x) onto 540. Laws on all three: visual conservation and mass every update,
/// no joint left without its owner, nothing hangs at the end, every resting load on 540 names a
/// live island, whole-body and gravity slices at their due steps, the end laws.
#[test]
fn qa_two_towers_onto_one_neighbour() {
    use bevy::prelude::*;
    use game::destruction::stress::StressWhole;
    let setup = common::model_c::rest_off(d_setup());
    let all = domino::pairs(&setup, 25);
    let find = |a: usize, b: usize| {
        all.iter()
            .find(|p| p.a == a && p.b == b)
            .cloned()
            .unwrap_or_else(|| panic!("GATE BROKEN: {a} -> {b} is no pair within reach"))
    };
    let (p1, p2) = (find(541, 540), find(542, 540));
    let (_, city) = common::oracle(&setup);
    let (s1, s2, sb) = (
        std::sync::Arc::new(city[541].clone()),
        std::sync::Arc::new(city[542].clone()),
        std::sync::Arc::new(city[540].clone()),
    );
    let mut app = open_d(setup, 1);
    app.init_resource::<StressWhole>();
    let r1 = common::model_c::spawn_tower(&mut app, std::sync::Arc::clone(&s1), 0);
    let r2 = common::model_c::spawn_tower(&mut app, std::sync::Arc::clone(&s2), 1);
    let rb = common::model_c::spawn_tower(&mut app, std::sync::Arc::clone(&sb), 2);
    for r in [r1, r2, rb] {
        wait_precompute(&mut app, r);
    }
    let removed = hinge::Undermine::Half.apply_towards(&mut app, &s1, p1.dir)
        + hinge::Undermine::Half.apply_towards(&mut app, &s2, p2.dir);
    let from = common::steps(&app);
    let mut scene = model_d_gates::Scene {
        app,
        root: rb,
        structure: sb,
    };
    let mut other_laws = model_d_gates::Laws::default();
    let mut orphans = Vec::new();
    let mut resting_max = 0;
    let mut sources_on_b: std::collections::BTreeSet<Entity> = Default::default();
    let mut stale_resting = Vec::new();
    let w = watch(&mut scene, 1600, |app| {
        for r in [r1, r2] {
            for res in [check_vis(app, r), check_mass(app, r)] {
                if let Err(e) = res {
                    other_laws.check(false, || format!("A {r:?}: {e}"));
                }
            }
        }
        let (stray, dangling) = qa_hinge_orphans(app);
        if stray + dangling > 0 {
            orphans.push((common::steps(app), stray, dangling));
        }
        if let Some(st) = stress(app, rb) {
            resting_max = resting_max.max(st.resting.len());
            for &(_, island) in st.resting.keys() {
                sources_on_b.insert(island);
                if app.world().get_entity(island).is_err() {
                    stale_resting.push((common::steps(app), island));
                }
            }
        }
    });
    let mut laws = w.laws;
    laws.extend(other_laws.0);
    let settle = watch_until(
        &mut scene,
        32,
        |_| {},
        |app| !in_flight(app, r1) && !in_flight(app, r2) && !in_flight(app, rb),
    );
    laws.extend(settle.laws);
    let app = &mut scene.app;
    if let Err(e) = check_hang(app, &[r1, r2, rb]) {
        laws.push(e);
    }
    laws.extend(model_d_gates::whole::check_due(app));
    laws.extend(check_end(app, 0));
    let sources_of = |r: Entity| -> std::collections::BTreeSet<Entity> {
        model_d_gates::islands::islands_of(app, r)
            .into_keys()
            .collect()
    };
    let (i1, i2) = (sources_of(r1), sources_of(r2));
    let from_1 = sources_on_b.iter().filter(|e| i1.contains(e)).count();
    let from_2 = sources_on_b.iter().filter(|e| i2.contains(e)).count();
    let b_lost = app
        .world()
        .get::<game::destruction::BuildingDamage>(rb)
        .map_or(0, |d| {
            d.home
                .iter()
                .filter(|h| **h != game::destruction::BlockHome::Static)
                .count()
        });
    println!(
        "GATE qa_two_onto_one removed={removed} steps={} b_lost={b_lost} resting_max={resting_max} rest_sources_seen={} live_sources_from_541={from_1} from_542={from_2} stale_resting={} orphans={} hinges_541={} hinges_542={} laws={}",
        common::steps(app) - from,
        sources_on_b.len(),
        stale_resting.len(),
        orphans.len(),
        hinge::hinge_count(app, stable_id(app, r1)),
        hinge::hinge_count(app, stable_id(app, r2)),
        laws.len()
    );
    assert!(
        orphans.is_empty(),
        "QA hinge orphans (step, stray joints, hinges with a gone island/joint/anchor): {orphans:?}"
    );
    assert!(
        stale_resting.is_empty(),
        "QA resting loads on 540 naming a gone island (step, island), first: {:?}",
        &stale_resting[..stale_resting.len().min(8)]
    );
    assert!(b_lost > 0, "GATE BROKEN: 540 lost nothing");
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// QA probe: the aim corpus of `hinge_probe` with the shipped lifetime (rest merge on; when QA
/// wrote it `hinge_probe` and `hinge_azimuth` ran with it off, now `hinge_probe` takes
/// `STRESS_AIM_REST_OFF` for that), travel and azimuth of the upper half's centre of mass;
/// `QA_REST_OFF` turns the merge off.
#[test]
#[ignore = "QA probe"]
fn qa_aim_rest_on_probe() {
    use bevy::prelude::*;
    let rest_off = std::env::var("QA_REST_OFF").is_ok();
    for (name, how, sign) in [
        ("t30x2x2", hinge::Undermine::Row, 1.0f32),
        ("t30x2x2", hinge::Undermine::Row, -1.0),
        ("t30x1x1", hinge::Undermine::Row, 1.0),
        ("t30x1x1", hinge::Undermine::Row, -1.0),
        ("s42b759", hinge::Undermine::Half, 1.0),
        ("s42b759", hinge::Undermine::Half, -1.0),
        ("s42b756", hinge::Undermine::Half, 1.0),
        ("s42b756", hinge::Undermine::Half, -1.0),
        ("s42b697", hinge::Undermine::Half, 1.0),
        ("s42b697", hinge::Undermine::Half, -1.0),
        ("s42b691", hinge::Undermine::Half, 1.0),
        ("s42b691", hinge::Undermine::Half, -1.0),
    ] {
        let setup = if rest_off {
            common::model_c::rest_off(d_setup())
        } else {
            d_setup()
        };
        let member = hinge::Member::parse(name);
        let s = member.structure(&setup);
        let mut app = open_d(setup, 1);
        let root = common::model_c::spawn_tower(&mut app, std::sync::Arc::clone(&s), 0);
        wait_precompute(&mut app, root);
        how.apply(&mut app, &s, sign);
        for _ in 0..960 {
            app.update();
        }
        let pos = hinge::block_positions(&mut app, root);
        let top = s.blocks().iter().map(|b| b.level).max().unwrap_or(0);
        let inv = s.frame().rotation.conjugate();
        let (mut sum, mut mass) = (Vec2::ZERO, 0.0f32);
        for (i, at) in pos.iter().enumerate() {
            let b = &s.blocks()[i];
            let Some(at) = *at else { continue };
            if 2 * b.level < top {
                continue;
            }
            let d = inv * (at - s.frame().to_world(b.center));
            sum += Vec2::new(d.x, d.z) * b.mass;
            mass += b.mass;
        }
        let t = if mass > 0.0 { sum / mass } else { Vec2::ZERO };
        let az = t.angle_to(Vec2::new(sign, 0.0)).to_degrees().abs();
        let fail = common::model_c::failures(&app);
        println!(
            "PROBE qa_aim rest_off={rest_off} member={name} how={how:?} sign={sign:+} travel=({:.2}, {:.2}) azimuth_deg={az:.1} failures={fail:?}",
            t.x, t.y
        );
    }
}
