// Pile sleep gates (TASK-045, `model_d_gates::piles`): `include!`d by `model_d.rs` (items only,
// the root's imports).

use bevy::prelude::*;
use common::steps;
use game::destruction::LogEntry;
use game::destruction::config::PileSleepMode as Mode;
use game::destruction::stress::{FragmentBody, SleptPiles};
use oxijolt_bevy::{AngularVelocity, LinearVelocity};
use model_d_gates::piles as pg;
use std::collections::BTreeMap;

/// Prints the pile counters with a gate's name and fails on the laws.
fn pile_verdict(name: &str, app: &App, mut laws: Vec<String>) {
    println!("GATE {name} piles {:?}", pile_stats(app));
    laws.extend(pg::pile_gate_laws(name, app));
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// The held-awake pile (`model_d_gates::piles`). Witness: with `mode: Off` a member is still awake
/// after 300 ticks. With `Hold` exactly one request names the 5 members, at the tick the test's own
/// rest clock (0.02 m / 32 ticks, restarted on `Activated`) first says "all at rest" (± 1); its
/// outcome is `Ok`, no member wakes in the next 640 ticks, no second request, no bounce.
#[test]
fn pile_sleep_held_pile() {
    let mut off = pg::Rig::new(Mode::Off);
    let members = off.pile(0.0);
    let awake = pg::awake_during(&mut off, &members, 300);
    let still_awake = pg::awake_of(&mut off.app, &members).into_iter().any(|a| a);
    assert!(
        !awake.is_empty() && still_awake,
        "GATE broken: the held pile fell asleep on its own"
    );
    assert!(off.record().requests.is_empty(), "Off made a request");

    let mut s = pg::slept_pile();
    let mut laws = Vec::new();
    let (clock, request) = (s.clock_step, s.request_step);
    println!("GATE pile_sleep_held_pile clock {clock:?} request {request:?}");
    let (Some(clock), Some(request)) = (clock, request) else {
        panic!("GATE broken: no request or no rest by the test clock ({clock:?}, {request:?})");
    };
    if clock.abs_diff(request) > 1 {
        laws.push(format!(
            "request at {request}, the test clock rests at {clock}"
        ));
    }
    let rec = s.rig.record().clone();
    let mut keys: Vec<_> = s.members.iter().map(|&e| s.rig.key(e)).collect();
    keys.sort_unstable();
    if rec.requests.first().map(|r| &r.1) != Some(&keys) {
        laws.push(format!("the request names {:?}, want {keys:?}", rec.requests.first()));
    }
    if rec.outcomes.first().is_none_or(|o| !o.2) {
        laws.push(format!("outcome {:?}", rec.outcomes.first()));
    }
    let woken = pg::awake_during(&mut s.rig, &s.members, 640);
    if !woken.is_empty() {
        laws.push(format!("{} members woke after the sleep", woken.len()));
    }
    let rec = s.rig.record();
    if rec.requests.len() != 1 {
        laws.push(format!("{} requests, want 1", rec.requests.len()));
    }
    if s.rig.stats().bounced > 0 {
        laws.push(format!("{} bounces", s.rig.stats().bounced));
    }
    pile_verdict("pile_sleep_held_pile", &s.rig.app, laws);
}

/// After the sleep, a wake without motion: the left row cube is despawned and the ball spun up
/// again (Jolt zeroed its spin, so without it Jolt would put the pile to sleep itself). The others
/// are `Activated`; no request comes before `still_steps` after that, and exactly one after it
/// (`Ok`); the pile sleeps again. Then a wake with motion: a debris cube dropped from 1 m onto the
/// right row cube (the ball spun up again). No request comes while the test clock says a member
/// moves, and one comes after.
#[test]
fn pile_sleep_wakes_and_rearms() {
    let mut s = pg::slept_pile();
    let mut laws = Vec::new();
    assert!(
        s.request_step.is_some(),
        "GATE broken: the held pile was not requested"
    );
    let rig = &mut s.rig;
    rig.update();
    let removed = s.members[0];
    let rest: Vec<Entity> = s.members[1..].to_vec();
    rig.app.world_mut().despawn(removed);
    let spinner = *s.members.last().expect("the ball");
    let spin = AngularVelocity(Vec3::new(0.0, 5.0, 0.0));
    rig.app.world_mut().entity_mut(spinner).insert(spin);
    let batches = rig.app.world().resource::<pg::Seen>().batches.len();
    let before = rig.record().requests.len();
    let mut clock = pg::Clock::default();
    let mut woken_at = None;
    let start = steps(&rig.app);
    while steps(&rig.app) < start + 200 && rig.record().requests.len() == before {
        rig.update();
        clock.tick(&mut rig.app, &rest);
        let seen = rig.app.world().resource::<pg::Seen>();
        if woken_at.is_none()
            && seen.batches[batches..]
                .iter()
                .any(|(_, b)| b.iter().any(|(e, on)| *on && e.is_some_and(|e| rest.contains(&e))))
        {
            woken_at = Some(steps(&rig.app));
        }
    }
    let Some(woken) = woken_at else {
        panic!("GATE broken: the removal woke no member");
    };
    let rec = rig.record().clone();
    let again: Vec<u64> = rec.requests[before..].iter().map(|r| r.0).collect();
    println!("GATE pile_sleep_wakes_and_rearms removal woke at {woken}, requests {again:?}");
    match again.as_slice() {
        [at] if *at >= woken + pg::STILL_STEPS => {}
        other => laws.push(format!(
            "after the removal (woken at {woken}): requests at {other:?}, want one at >= {}",
            woken + pg::STILL_STEPS
        )),
    }
    rig.update();
    let asleep = pg::awake_during(rig, &rest, 64);
    if !asleep.is_empty() {
        laws.push(format!("{} members awake after the second sleep", asleep.len()));
    }
    // A wake with motion.
    let dropped = rig.cube(Vec3::new(1.0, 2.5, 0.0));
    rig.app.world_mut().entity_mut(spinner).insert(spin);
    let mut members = rest.clone();
    members.push(dropped);
    let before = rig.record().requests.len();
    let mut clock = pg::Clock::default();
    let mut moving_until = None;
    let start = steps(&rig.app);
    while steps(&rig.app) < start + 600 && rig.record().requests.len() == before {
        rig.update();
        if !clock.tick(&mut rig.app, &members) {
            moving_until = Some(steps(&rig.app));
        }
    }
    let rec = rig.record().clone();
    let third: Vec<u64> = rec.requests[before..].iter().map(|r| r.0).collect();
    println!("GATE pile_sleep_wakes_and_rearms drop: moving until {moving_until:?}, requests {third:?}");
    match (third.as_slice(), moving_until) {
        ([at], Some(m)) if *at + 1 >= m => {}
        _ => laws.push(format!(
            "after the drop: requests at {third:?}, last moving tick {moving_until:?}"
        )),
    }
    pile_verdict("pile_sleep_wakes_and_rearms", &rig.app, laws);
}

/// Two held piles 5 m apart; a test system drives pile B's top cube at ±0.2 m/s along x (period
/// 1 s, open loop, ~10 cm travel). A is requested once, B never, no bounce.
#[test]
fn pile_sleep_moving_member() {
    let mut rig = pg::Rig::new(Mode::Hold);
    let a = rig.pile(0.0);
    let b = rig.pile(5.0);
    pg::drive_open_loop(&mut rig, b[3]);
    for _ in 0..600 {
        rig.update();
    }
    let rec = rig.record().clone();
    let mut laws = Vec::new();
    let a_req = pg::requests_naming(&rec, rig.key(a[0]));
    let b_req: Vec<u64> = b
        .iter()
        .flat_map(|&e| pg::requests_naming(&rec, rig.key(e)))
        .collect();
    println!("GATE pile_sleep_moving_member A {a_req:?} B {b_req:?}");
    if a_req.len() != 1 {
        laws.push(format!("pile A requested {a_req:?}, want once"));
    }
    if !b_req.is_empty() {
        laws.push(format!("pile B (a driven member) requested at {b_req:?}"));
    }
    if rig.stats().bounced > 0 {
        laws.push(format!("{} bounces", rig.stats().bounced));
    }
    pile_verdict("pile_sleep_moving_member", &rig.app, laws);
}

/// A pile touching a dynamic body that is no debris is never requested. A pile with a member in a
/// live zone is never requested; once the zone moves 200 m away it is requested once.
#[test]
fn pile_sleep_foreign_and_zone() {
    let mut rig = pg::Rig::new(Mode::Hold);
    let foreign_pile = rig.pile(0.0);
    let foreign = pg::foreign_cube(&mut rig, Vec3::new(2.0, 0.5, 0.0));
    let zone_pile = rig.pile(10.0);
    let zone = pg::zone(&mut rig, Vec3::new(10.0, 0.0, 0.0));
    for _ in 0..400 {
        rig.update();
    }
    let touching = rig
        .app
        .world()
        .resource::<game::destruction::stress::PileSleep>()
        .pairs
        .keys()
        .any(|&(x, y)| x == foreign || y == foreign);
    assert!(touching, "GATE broken: the foreign cube touches no member");
    let rec = rig.record().clone();
    let mut laws = Vec::new();
    let f = pg::requests_naming(&rec, rig.key(foreign_pile[0]));
    let z = pg::requests_naming(&rec, rig.key(zone_pile[0]));
    if !f.is_empty() {
        laws.push(format!("the pile touching a foreign body was requested at {f:?}"));
    }
    if !z.is_empty() {
        laws.push(format!("the pile in a live zone was requested at {z:?}"));
    }
    rig.app
        .world_mut()
        .get_mut::<Transform>(zone)
        .expect("zone")
        .translation += Vec3::new(200.0, 0.0, 0.0);
    for _ in 0..200 {
        rig.update();
    }
    let rec = rig.record().clone();
    let z = pg::requests_naming(&rec, rig.key(zone_pile[0]));
    let f = pg::requests_naming(&rec, rig.key(foreign_pile[0]));
    println!("GATE pile_sleep_foreign_and_zone foreign {f:?} zone away {z:?}");
    if z.len() != 1 {
        laws.push(format!("the pile out of the zone was requested at {z:?}, want once"));
    }
    if !f.is_empty() {
        laws.push(format!("the pile touching a foreign body was requested at {f:?}"));
    }
    pile_verdict("pile_sleep_foreign_and_zone", &rig.app, laws);
}

/// A lone spinning ball on the ground (only a static contact): with `Off` it stays awake; with
/// `Hold` it is requested once, alone.
#[test]
fn pile_sleep_singleton() {
    let mut off = pg::Rig::new(Mode::Off);
    let ball = off.spinner(Vec3::new(0.0, 0.5, 0.0));
    for _ in 0..300 {
        off.update();
    }
    assert!(off.awake(ball), "GATE broken: the lone spinner fell asleep");
    let mut rig = pg::Rig::new(Mode::Hold);
    let ball = rig.spinner(Vec3::new(0.0, 0.5, 0.0));
    for _ in 0..300 {
        rig.update();
    }
    let rec = rig.record().clone();
    println!("GATE pile_sleep_singleton requests {:?}", rec.requests);
    let mut laws = Vec::new();
    if rec.requests.len() != 1 || rec.requests[0].1 != [rig.key(ball)] {
        laws.push(format!("requests {:?}, want one naming the ball", rec.requests));
    }
    if rig.awake(ball) {
        laws.push("the ball is awake after its request".into());
    }
    pile_verdict("pile_sleep_singleton", &rig.app, laws);
}

/// In the update right after the request is queued, the top cube gets a velocity: the input wakes
/// it in `SyncToPhysics` after the request put it to sleep, so its apply batch holds
/// `Deactivated` then `Activated` (witness). The last record wins: the slept pile ends that tick
/// (woken, a bounce), and the pile (its ball spun up again) is requested again once it rests.
/// (The other order, a `Prepare` wake before the request's sleep, never reaches a requested
/// member: the request names bodies awake after the step before, which a `Prepare` cannot wake
/// again; the lib unit law `pile_sleep_activation_order_unit` covers it.)
#[test]
fn pile_sleep_activation_order() {
    let mut rig = pg::Rig::new(Mode::Hold);
    let members = rig.pile(0.0);
    let start = steps(&rig.app);
    while rig.record().requests.is_empty() && steps(&rig.app) < start + 600 {
        rig.update();
    }
    assert!(
        !rig.record().requests.is_empty(),
        "GATE broken: the pile was not requested"
    );
    rig.app
        .world_mut()
        .entity_mut(members[3])
        .insert(LinearVelocity(Vec3::new(0.0, 1.0, 0.0)));
    // The request zeroes the ball's spin: spun up again, it keeps the pile awake after the bump.
    rig.app
        .world_mut()
        .entity_mut(members[4])
        .insert(AngularVelocity(Vec3::new(0.0, 5.0, 0.0)));
    let from = rig.app.world().resource::<pg::Seen>().batches.len();
    rig.update();
    let apply = steps(&rig.app);
    let seen = rig.app.world().resource::<pg::Seen>();
    let mut order: BTreeMap<Entity, Vec<bool>> = BTreeMap::new();
    for (_, batch) in &seen.batches[from..] {
        for (e, on) in batch {
            if let Some(e) = e.filter(|e| members.contains(e)) {
                order.entry(e).or_default().push(*on);
            }
        }
    }
    let witnessed = order.get(&members[3]).is_some_and(|v| {
        let slept = v.iter().position(|&a| !a);
        slept.is_some_and(|d| v[d..].contains(&true))
    });
    println!("GATE pile_sleep_activation_order apply {apply} records {order:?}");
    assert!(
        witnessed,
        "GATE broken: the driven member was not Deactivated then Activated in the apply batch"
    );
    let mut laws = Vec::new();
    let st = rig.stats();
    if st.ended_woken == 0 || st.bounced == 0 {
        laws.push(format!("the woken slept pile did not end as woken: {st:?}"));
    }
    if !rig.app.world().resource::<SleptPiles>().piles.is_empty() {
        laws.push("a slept pile survived its member's wake".into());
    }
    let before = rig.record().requests.len();
    for _ in 0..200 {
        rig.update();
    }
    let again = rig.record().requests.len() - before;
    if again != 1 {
        laws.push(format!("{again} requests after the wake, want 1"));
    }
    pile_verdict("pile_sleep_activation_order", &rig.app, laws);
}

/// `hold_slept`: a member of a request in flight (no slept pile yet) is held, a member of a slept
/// pile is held, a piece of neither is returned; held pieces become eviction candidates.
#[test]
fn pile_sleep_hold_in_flight() {
    use game::destruction::stress::fragments::PieceMerge;
    use game::destruction::stress::piles::{PendingPile, SleptPile, hold_slept};
    let e = |i: u32| Entity::from_raw_u32(i).unwrap();
    let merge = |i: u32| PieceMerge {
        entity: e(i),
        body: FragmentBody {
            building: e(99),
            block: i,
            piece: 0,
            mass: 1.0,
            half_extents: Vec3::splat(0.5),
            shape: game::destruction::stress::PieceShape::Cuboid([0; 3]),
        },
        geometry: std::sync::Arc::default(),
        pose: Transform::default(),
    };
    let mut held = SleptPiles::default();
    held.push_pending(PendingPile {
        step: 1,
        bodies: vec![e(1)],
        members: vec![e(1)],
    });
    held.piles.insert(
        0,
        SleptPile {
            members: vec![e(2)],
            keys: vec![(0, 2, 0)],
            slept_at: 1,
            judge: game::destruction::stress::Judge::Due,
        },
    );
    held.member_of.insert(e(2), 0);
    let born: BTreeMap<Entity, u64> = [1, 2, 3].map(|i| (e(i), 5)).into_iter().collect();
    let mut slow = Vec::new();
    let mut census = game::destruction::stress::PieceCensus::default();
    let out = hold_slept(
        vec![merge(1), merge(2), merge(3)],
        &mut slow,
        &born,
        Some(&held),
        &mut census,
    );
    let out: Vec<Entity> = out.iter().map(|m| m.entity).collect();
    let slow: Vec<Entity> = slow.iter().map(|s| s.entity).collect();
    assert_eq!(out, [e(3)], "returned");
    assert_eq!(slow, [e(1), e(2)], "held as eviction candidates");
    assert_eq!(census.slept_held, 2);
    let mut none = Vec::new();
    let all = hold_slept(vec![merge(1)], &mut none, &born, None, &mut census);
    assert_eq!(all.len(), 1, "no pile state holds nothing");
}

/// The real debris scene (`model_d_gates::piles::debris_scene`, t30x2x2 demolished at level 10,
/// shipped tuning, 1920 ticks). Witness: with `Off` a rest merge takes a strict subset of a
/// contact component of pieces (the test's own pairs from `CollisionStart`/`End`). With `Hold`
/// no rubble entry names a member of a slept pile or a request in flight (as of the tick before),
/// piles are slept and their resting members held. Members of slept piles woken in the 4 ticks
/// after a rest merge are reported (a rubble republish wakes its bounds, oxijolt#14), not
/// asserted.
#[test]
fn pile_sleep_no_piecewise_merge() {
    let off = pg::merge_watch(Mode::Off);
    println!(
        "GATE pile_sleep_no_piecewise_merge off subset_merges={} evicted={}",
        off.subset_merges, off.evicted
    );
    assert!(
        off.subset_merges > 0,
        "GATE broken: no rest merge took part of a contact component under Off"
    );
    let hold = pg::merge_watch(Mode::Hold);
    println!(
        "GATE pile_sleep_no_piecewise_merge hold slept_piles_max={} slept_held={} woken_after_merge={} subset_merges={} evicted={} piles {:?}",
        hold.most_slept_piles,
        hold.slept_held,
        hold.woken_after_merge,
        hold.subset_merges,
        hold.evicted,
        hold.stats
    );
    assert!(
        off.evicted == 0 && hold.evicted == 0,
        "GATE broken: the debris budget evicted in the hold scene"
    );
    let mut laws = Vec::new();
    if !hold.held_merged.is_empty() {
        laws.push(format!(
            "{} rubble entries took held members: {:?}",
            hold.held_merged.len(),
            &hold.held_merged[..hold.held_merged.len().min(8)]
        ));
    }
    if hold.most_slept_piles == 0 || hold.slept_held == 0 {
        laws.push(format!(
            "GATE broken: no slept pile ({}) or no held member ({})",
            hold.most_slept_piles, hold.slept_held
        ));
    }
    laws.extend(pile_laws("hold", &hold.stats));
    laws.extend(pile_laws("off", &off.stats));
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// The debris scene's pile record (requests with keys, outcomes, slept-pile ends; steps from the
/// hit, over `DETERMINISM_TICKS`, before the scene's first rest merge: see there) under `Hold` is
/// equal for 1 and 3 Jolt workers, for 1 and 4 ticks per update, and with the entity free list
/// scrambled before the hit. Power: the hit moved 1 mm changes it. Witness: requests.
#[test]
fn pile_sleep_determinism() {
    let ticks = pg::DETERMINISM_TICKS;
    let reference = pile_determinism(
        "pile_sleep_determinism",
        (ticks, ticks, 0.001),
        |workers, k, (scramble, nudge), ticks| {
            pg::pile_run(Mode::Hold, workers, k, scramble, nudge, ticks)
        },
    );
    assert!(
        !reference.requests.is_empty(),
        "GATE broken: no request in the debris scene"
    );
}

/// The determinism arms of a scene's pile record, `run(workers, k, (scramble, power), ticks)`:
/// 3 workers and 4 ticks per update over `ticks`, the scrambled free list over `scramble_ticks`,
/// against 1 worker and 1 tick; the hit changed by `power` (the scene's own input) must differ. Fails on a difference and
/// returns the reference record.
fn pile_determinism(
    name: &str,
    (ticks, scramble_ticks, power): (u64, u64, f32),
    run: impl Fn(u32, u32, (bool, f32), u64) -> game::destruction::stress::PileSleepRecord,
) -> game::destruction::stress::PileSleepRecord {
    let reference = run(1, 1, (false, 0.0), ticks);
    println!(
        "GATE {name} requests={} outcomes={} ends={} merges={}",
        reference.requests.len(),
        reference.outcomes.len(),
        reference.ends.len(),
        reference.merges.len()
    );
    let first_difference = |a: &game::destruction::stress::PileSleepRecord,
                            r: &game::destruction::stress::PileSleepRecord| {
        let req = a.requests.iter().zip(&r.requests).position(|(x, y)| x != y);
        let end = a.ends.iter().zip(&r.ends).position(|(x, y)| x != y);
        let merge = a.merges.iter().zip(&r.merges).position(|(x, y)| x != y);
        format!(
            "requests {} vs {} (first difference {req:?}), ends {} vs {} (first difference {end:?}), merges {} vs {} (first difference {merge:?})",
            a.requests.len(),
            r.requests.len(),
            a.ends.len(),
            r.ends.len(),
            a.merges.len(),
            r.merges.len()
        )
    };
    let mut laws = Vec::new();
    for (arm, workers, k, scramble) in [
        ("3 workers", 3, 1, false),
        ("4 ticks per update", 1, 4, false),
        ("scrambled entities", 1, 1, true),
    ] {
        let arm_ticks = if scramble { scramble_ticks } else { ticks };
        let got = run(workers, k, (scramble, 0.0), arm_ticks);
        let want = pg::cut_record(&reference, arm_ticks);
        println!("GATE {name} {arm} ticks={arm_ticks} equal={}", got == want);
        if got != want {
            laws.push(format!("{arm}: {}", first_difference(&got, &want)));
        }
    }
    let moved = run(1, 1, (false, power), ticks);
    println!("GATE {name} power {power} equal={}", moved == reference);
    assert!(moved != reference, "GATE broken: the hit changed by {power} left the record equal");
    assert!(laws.is_empty(), "{}", laws.join("
"));
    reference
}

/// Probe: the real debris scene under `Hold` and `Off`, pile counters every 128 ticks.
#[test]
#[ignore = "probe: release, minutes"]
fn pile_sleep_debris_probe() {
    let ticks: u64 = std::env::var("PILE_PROBE_TICKS").map_or(1920, |v| v.parse().expect("ticks"));
    for mode in [Mode::Hold, Mode::Off] {
        let (mut scene, hit) = pg::debris_scene(with_pile_sleep(mode, d_setup), 1, false, 0.0);
        while steps(&scene.app) < hit + ticks {
            scene.app.update();
            let at = steps(&scene.app) - hit;
            if at.is_multiple_of(128) {
                let slept = scene.app.world().resource::<SleptPiles>();
                println!(
                    "PROBE {mode:?} t={at} piles={} pending={} stats={:?} slept_held={} rubble_entries={}",
                    slept.piles.len(),
                    slept.pending.len(),
                    pile_stats(&scene.app),
                    stats(&scene.app).slept_held,
                    entries(&scene.app)
                        .iter()
                        .filter(|e| matches!(e, LogEntry::PiecesRubble { .. }))
                        .count()
                );
            }
        }
    }
}

/// Probe: the debris scene with and without the entity scramble, `Off` and `Hold`: the first log
/// entry and the first pile record entry that differ.
#[test]
#[ignore = "probe: release, minutes"]
fn pile_sleep_scramble_probe() {
    for mode in [Mode::Off, Mode::Hold] {
        let run = |scramble| {
            let (mut scene, hit) =
                pg::debris_scene(with_pile_sleep(mode, d_setup), 1, scramble, 0.0);
            while steps(&scene.app) < hit + pg::DEBRIS_TICKS {
                scene.app.update();
            }
            let log: Vec<String> = digest_log(&entries(&scene.app))
                .iter()
                .map(|e| canonical(&format!("{e:?}"), hit))
                .collect();
            (log, pg::relative_record(&scene.app, hit, pg::DEBRIS_TICKS), hit)
        };
        let (a, ra, ha) = run(false);
        let (b, rb, hb) = run(true);
        let first = a.iter().zip(&b).position(|(x, y)| x != y);
        let cut = |t: &String| t.chars().take(300).collect::<String>();
        println!(
            "PROBE {mode:?} hits {ha} {hb} log {} vs {} first {:?}",
            a.len(),
            b.len(),
            first.map(|i| (i, cut(&a[i]), cut(&b[i])))
        );
        let req = ra.requests.iter().zip(&rb.requests).position(|(x, y)| x != y);
        let end = ra.ends.iter().zip(&rb.ends).position(|(x, y)| x != y);
        println!(
            "PROBE {mode:?} requests first {:?} ends first {:?}",
            req.map(|i| (&ra.requests[i], &rb.requests[i])),
            end.map(|i| (&ra.ends[i], &rb.ends[i]))
        );
    }
}
