// Whole-pile merge gates (TASK-045 S3, `model_d_gates::pile_merge`): `include!`d by `model_d.rs`
// (items only, the root's imports).

use game::destruction::KeepDebrisLive;
use game::destruction::stress::PileKey;
use model_d_gates::pile_merge as pm;
use std::collections::BTreeSet;

/// Steps of the shipped `lifetime.rest_seconds` (2 s at 64 Hz): how long a slept pile sleeps
/// before the whole-pile merge judges it.
const REST_STEPS: u64 = 128;

fn rest_steps_shipped() -> u64 {
    let s = d_setup();
    (f64::from(s.destruction.lifetime.rest_seconds) * 64.0).ceil() as u64
}

/// Prints a watch and returns its laws with the gate's name.
fn whole_laws(name: &str, w: &pm::WholeWatch) -> Vec<String> {
    println!(
        "GATE {name} merges={} bodies={} multi_building={} islands={} woken_after={:?} piles {:?}",
        w.merges, w.merged_bodies, w.multi_building, w.islands_merged, w.woken_after, w.stats
    );
    let mut laws: Vec<String> = w.laws.iter().map(|l| format!("{name}: {l}")).collect();
    laws.extend(pile_laws(name, &w.stats));
    laws
}

/// Whole merge. A constructed pile of two buildings (two intact touched towers adopt the held-awake
/// pile's members, alternating, `model_d_gates::pile_merge::Adopt`): it is slept once and, exactly
/// `rest_seconds` after the answer, goes into rubble whole in one tick: every member despawned and
/// in its own building's rubble, logged at that step (`WholeWatch` laws, among them the island
/// records). The real debris scene (`model_d_gates::piles::debris_scene`, shipped tuning, 1920
/// ticks, `Whole`): every merge keeps the same laws; witness: merges. Members of other slept piles
/// woken 1-4 ticks after a merge tick are reported, not asserted: the rubble republish in the next
/// `Prepare` wakes every body in its bounds (oxijolt#14).
#[test]
fn pile_merge_whole() {
    assert_eq!(rest_steps_shipped(), REST_STEPS, "GATE broken: rest_seconds moved");
    let mut a = pm::Adopt::new(Mode::Whole);
    let owners = [0, 1, 0, 1, 0];
    let members = a.pile(0.0, owners);
    let mut keys: Vec<PileKey> = members.iter().map(|&e| a.key(e)).collect();
    let slept_at = pm::until_slept(&mut a);
    let mut w = pm::whole_watch(&mut a.app, slept_at + REST_STEPS + 32);
    let mut laws = whole_laws("pile_merge_whole pair", &w);
    let rec = a.record().clone();
    println!(
        "GATE pile_merge_whole pair slept_at {slept_at} merges {:?}",
        rec.merges.iter().map(|m| (m.0, m.2.len())).collect::<Vec<_>>()
    );
    let pieces_of = |i: usize| -> BTreeSet<u32> {
        keys.iter()
            .zip(owners)
            .filter(|(_, o)| *o == i)
            .map(|(k, _)| k.2)
            .collect()
    };
    let want = [pieces_of(0), pieces_of(1)];
    keys.sort_unstable();
    match rec.merges.as_slice() {
        [(at, _, got)] if *at == slept_at + REST_STEPS && *got == keys => {}
        other => laws.push(format!(
            "pair: merges {other:?}, want one at {} naming {keys:?}",
            slept_at + REST_STEPS
        )),
    }
    if w.multi_building != 1 {
        laws.push(format!("pair: {} merges of two buildings, want 1", w.multi_building));
    }
    if pm::live_of(&a.app, &members).into_iter().any(|l| l) {
        laws.push("pair: a member is live after the merge".into());
    }
    for (i, (root, want)) in a.roots.into_iter().zip(want).enumerate() {
        let got = pm::rubble_pieces(&mut a.app, root);
        if got != want {
            laws.push(format!("pair: building {i} rubble pieces {got:?}, want {want:?}"));
        }
    }
    if a.record().requests.len() != 1 {
        laws.push(format!("pair: {} requests, want 1", a.record().requests.len()));
    }
    laws.extend(pg::pile_gate_laws("pile_merge_whole pair", &a.app));

    let (mut scene, hit) = pg::debris_scene(with_pile_sleep(Mode::Whole, d_setup), 1, false, 0.0);
    w = pm::whole_watch(&mut scene.app, hit + pg::DEBRIS_TICKS);
    laws.extend(whole_laws("pile_merge_whole debris", &w));
    assert!(w.merges > 0, "GATE broken: no whole merge in the debris scene");
    laws.extend(pg::pile_gate_laws("pile_merge_whole debris", &scene.app));
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// Kept. The held-awake pile of one building whose right row cube stands on a static cube (no
/// ground, no rubble: as on a building's compound). Witness: with `Off` its rest merge takes a
/// strict subset (the raised cube stays). With `Whole` it is slept once; when it falls due the
/// support judgement over the whole pile finds the raised cube unsupported, the pile is kept: for
/// 3 x `rest_seconds` no member merges or wakes, no second request, `kept_unsupported` 1.
#[test]
fn pile_merge_kept() {
    let mut off = pm::Adopt::new(Mode::Off);
    let members = off.raised_pile(0.0);
    let ours: BTreeSet<u32> = members.iter().map(|&e| off.key(e).2).collect();
    for _ in 0..640 {
        off.update();
    }
    let root = off.roots[0];
    let merged = pm::rubble_pieces(&mut off.app, root);
    println!("GATE pile_merge_kept off merged {merged:?} of {ours:?}");
    assert!(
        !merged.is_empty() && merged.is_subset(&ours) && merged.len() < ours.len(),
        "GATE broken: the rest merge under Off took no strict subset of the raised pile"
    );

    let mut a = pm::Adopt::new(Mode::Whole);
    let members = a.raised_pile(0.0);
    let slept_at = pm::until_slept(&mut a);
    while steps(&a.app) < slept_at + REST_STEPS {
        a.update();
    }
    let mut laws = Vec::new();
    let mut woke = BTreeSet::new();
    for _ in 0..3 * REST_STEPS {
        a.update();
        let on = pg::awake_of(&mut a.app, &members);
        woke.extend(members.iter().zip(on).filter(|(_, x)| *x).map(|(e, _)| *e));
    }
    let st = pile_stats(&a.app);
    let merged = pm::rubble_pieces(&mut a.app, a.roots[0]);
    println!(
        "GATE pile_merge_kept whole slept_at {slept_at} merged {merged:?} woke {} piles {st:?}",
        woke.len()
    );
    if !merged.is_empty() || !a.record().merges.is_empty() {
        laws.push(format!("members merged: {merged:?}, merges {:?}", a.record().merges));
    }
    if pm::live_of(&a.app, &members).into_iter().any(|l| !l) {
        laws.push("a member of the kept pile is gone".into());
    }
    if !woke.is_empty() {
        laws.push(format!("{} members of the kept pile woke", woke.len()));
    }
    if st.kept_unsupported != 1 || a.record().requests.len() != 1 {
        laws.push(format!(
            "kept_unsupported {}, requests {}, want 1 and 1",
            st.kept_unsupported,
            a.record().requests.len()
        ));
    }
    laws.extend(pg::pile_gate_laws("pile_merge_kept", &a.app));
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// Live zone. The held-awake pile of one building is slept; then a `KeepDebrisLive` zone is moved
/// onto it (a zone has no body: nothing wakes). While it holds a member, no member merges past the
/// pile's due step. Moved away (no wake), the pile goes into rubble whole in the next tick.
#[test]
fn pile_merge_zone() {
    let mut a = pm::Adopt::new(Mode::Whole);
    let members = a.pile(0.0, [0; 5]);
    let zone = a
        .app
        .world_mut()
        .spawn((
            Transform::from_translation(pg::PILE_SITE + Vec3::new(200.0, 0.0, 0.0)),
            KeepDebrisLive {
                radius: 2.5,
                floor: 2.0,
            },
        ))
        .id();
    let slept_at = pm::until_slept(&mut a);
    a.app.world_mut().get_mut::<Transform>(zone).expect("zone").translation = pg::PILE_SITE;
    let mut laws = Vec::new();
    while steps(&a.app) < slept_at + REST_STEPS + 64 {
        a.update();
    }
    let held = a.record().merges.clone();
    let asleep = pg::awake_of(&mut a.app, &members).into_iter().all(|x| !x);
    if !held.is_empty() || pm::live_of(&a.app, &members).into_iter().any(|l| !l) {
        laws.push(format!("merged inside the zone: {held:?}"));
    }
    if !asleep {
        laws.push("the pile woke while the zone held it".into());
    }
    a.app.world_mut().get_mut::<Transform>(zone).expect("zone").translation +=
        Vec3::new(200.0, 0.0, 0.0);
    let moved = steps(&a.app);
    a.update();
    let rec = a.record().clone();
    println!(
        "GATE pile_merge_zone slept_at {slept_at} zone away after {moved} merges {:?}",
        rec.merges.iter().map(|m| (m.0, m.2.len())).collect::<Vec<_>>()
    );
    match rec.merges.as_slice() {
        [(at, _, keys)] if *at == moved + 1 && keys.len() == members.len() => {}
        other => laws.push(format!("after the zone left: merges {other:?}, want one at {}", moved + 1)),
    }
    if pm::live_of(&a.app, &members).into_iter().any(|l| l) {
        laws.push("a member is live after the merge".into());
    }
    laws.extend(pg::pile_gate_laws("pile_merge_zone", &a.app));
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// The pair scene (`model_d_gates::pile_merge::PAIR`, two demolished towers, shipped tuning,
/// `Whole`): the pile record (whole merges with their steps and keys included) over 900 ticks is
/// equal for 1 and 3 Jolt workers and 1 and 4 ticks per update, and over 384 ticks with the entity
/// free list scrambled (before the scene's first rest merge of many pieces, which orders its
/// rubble children by `Entity`); the launch turned by `POWER_TURN` rad changes it (a move of the
/// hit by 0.1 m does not: the 8 m hit takes every block either way). Witness: whole merges in both
/// windows.
#[test]
fn pile_merge_determinism() {
    const POWER_TURN: f32 = 0.01;
    let reference = pile_determinism(
        "pile_merge_determinism",
        (pm::PAIR_TICKS, pm::PAIR_SCRAMBLE_TICKS, POWER_TURN),
        pm::pair_run,
    );
    let early = pg::cut_record(&reference, pm::PAIR_SCRAMBLE_TICKS).merges.len();
    println!(
        "GATE pile_merge_determinism merges={} in the scramble window={early}",
        reference.merges.len()
    );
    assert!(
        early > 0,
        "GATE broken: no whole merge in the scramble window"
    );
}

/// Probe: the whole-pile merges of the debris scene (`PILE_PROBE_DEBRIS`) and of tower pairs
/// (`PILE_PAIRS`: `floors,spacing,level,radius;...`), `Whole`.
#[test]
#[ignore = "probe: release, minutes"]
fn pile_merge_scan_probe() {
    let ticks: u64 = std::env::var("PILE_PROBE_TICKS").map_or(2560, |v| v.parse().expect("ticks"));
    let line = |name: &str, w: &pm::WholeWatch| {
        println!(
            "PROBE {name} merges={} bodies={} multi={} islands={} woken_after={:?} laws={:?} stats={:?}",
            w.merges,
            w.merged_bodies,
            w.multi_building,
            w.islands_merged,
            w.woken_after,
            &w.laws[..w.laws.len().min(6)],
            w.stats
        );
    };
    if std::env::var("PILE_PROBE_DEBRIS").is_ok() {
        let (mut scene, hit) =
            pg::debris_scene(with_pile_sleep(Mode::Whole, d_setup), 1, false, 0.0);
        let w = pm::whole_watch(&mut scene.app, hit + ticks);
        line("debris", &w);
    }
    let pairs = std::env::var("PILE_PAIRS").unwrap_or_default();
    for p in pairs.split(';').filter(|s| !s.is_empty()) {
        let v: Vec<f32> = p.split(',').map(|x| x.parse().expect("number")).collect();
        let setup = with_pile_sleep(Mode::Whole, d_setup);
        let spec = (v[0] as u32, v[1], v[2] as u32, v[3]);
        let (mut app, _, hit) = pm::pair_scene(setup, spec, 1, (false, 0.0));
        let w = pm::whole_watch(&mut app, hit + ticks);
        let rec = app.world().resource::<game::destruction::stress::PileSleepRecord>();
        let req: Vec<(u64, usize)> = rec.requests.iter().map(|(s, k)| (s - hit, k.len())).collect();
        let ends: Vec<(u64, game::destruction::stress::PileEnd)> =
            rec.ends.iter().map(|(s, _, _, c)| (s - hit, *c)).collect();
        println!("PROBE pair {p} requests {req:?}\nPROBE ends {ends:?}");
        line(&format!("pair {p}"), &w);
    }
}

/// Probe: the debris scene's record for 1 and 4 ticks per update (`PILE_PROBE_MODE`: off, hold,
/// whole) over `PILE_PROBE_TICKS`: the first differing request, end and merge, and the first
/// differing log entry.
#[test]
#[ignore = "probe: release, minutes"]
fn pile_merge_chunk_probe() {
    let ticks: u64 = std::env::var("PILE_PROBE_TICKS").map_or(1920, |v| v.parse().expect("ticks"));
    let mode = match std::env::var("PILE_PROBE_MODE").as_deref() {
        Ok("off") => Mode::Off,
        Ok("hold") => Mode::Hold,
        _ => Mode::Whole,
    };
    let pair: Option<Vec<f32>> = std::env::var("PILE_PROBE_PAIR")
        .ok()
        .map(|p| p.split(',').map(|x| x.parse().expect("number")).collect());
    let run = |k: u32, scramble: bool| {
        let setup = with_pile_sleep(mode, d_setup);
        let (mut app, hit) = match &pair {
            Some(v) => {
                let spec = (v[0] as u32, v[1], v[2] as u32, v[3]);
                let (app, _, hit) = pm::pair_scene(setup, spec, k, (scramble, 0.0));
                (app, hit)
            }
            None => {
                let (scene, hit) = pg::debris_scene(setup, k, scramble, 0.0);
                (scene.app, hit)
            }
        };
        while steps(&app) < hit + ticks {
            app.update();
        }
        let rec = pg::relative_record(&app, hit, ticks);
        let merge_steps: BTreeSet<u64> = rec.merges.iter().map(|m| m.0 + hit).collect();
        let rest_merges: Vec<u64> = entries(&app)
            .iter()
            .filter_map(|e| match e {
                LogEntry::PiecesRubble { step, .. } | LogEntry::Rubble { step, .. }
                    if !merge_steps.contains(step) =>
                {
                    Some(step - hit)
                }
                _ => None,
            })
            .collect();
        println!(
            "PROBE k={k} scramble={scramble} merges at {:?} rest merges at {:?}",
            rec.merges.iter().map(|m| (m.0, m.2.len())).collect::<Vec<_>>(),
            &rest_merges[..rest_merges.len().min(12)]
        );
        let log: Vec<String> = digest_log(&entries(&app))
            .iter()
            .map(|e| canonical(&format!("{e:?}"), hit))
            .collect();
        (rec, log)
    };
    let (a, la) = run(1, false);
    let scramble = std::env::var("PILE_PROBE_SCRAMBLE").is_ok();
    let (b, lb) = if scramble { run(1, true) } else { run(4, false) };
    let req = a.requests.iter().zip(&b.requests).position(|(x, y)| x != y);
    let end = a.ends.iter().zip(&b.ends).position(|(x, y)| x != y);
    println!("PROBE {mode:?} records equal={}", a == b);
    let first = la.iter().zip(&lb).position(|(x, y)| x != y);
    let cut = |t: &String| t.chars().take(240).collect::<String>();
    println!(
        "PROBE {mode:?} requests {} {} first {:?}",
        a.requests.len(),
        b.requests.len(),
        req.map(|i| (&a.requests[i], &b.requests[i]))
    );
    println!(
        "PROBE {mode:?} ends first {:?}",
        end.map(|i| (&a.ends[i], &b.ends[i]))
    );
    println!(
        "PROBE {mode:?} log {} {} first {:?}",
        la.len(),
        lb.len(),
        first.map(|i| (i, cut(&la[i]), cut(&lb[i])))
    );
}
