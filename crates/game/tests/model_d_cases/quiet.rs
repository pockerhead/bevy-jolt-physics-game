// Quiet building gates (TASK-047, `model_d_gates::quiet`): `include!`d by `model_d.rs` (items
// only, the root's imports).

use game::destruction::stress::{QuietState, StressProfile};
use model_d_gates::quiet as qg;

/// The two arms of a run are the same: the log (steps from the first hit, entities by first
/// appearance, whole-body ratios masked as in the digest) and the cues (steps from the hit).
fn same_run(name: &str, on: &qg::Record, off: &qg::Record) -> Vec<String> {
    let text = |r: &qg::Record| canonical(&format!("{:?}", digest_log(&r.log)), r.origin);
    let cues = |r: &qg::Record| {
        let mut c = r.cues.clone();
        for cue in &mut c {
            cue.step -= r.origin;
        }
        format!("{c:?}")
    };
    let mut laws = Vec::new();
    if text(on) != text(off) {
        laws.push(format!(
            "{name}: the log differs between idle_skip on ({} entries) and off ({})",
            on.log.len(),
            off.log.len()
        ));
    }
    if cues(on) != cues(off) {
        laws.push(format!(
            "{name}: the cues differ between idle_skip on ({}) and off ({})",
            on.cues.len(),
            off.cues.len()
        ));
    }
    laws
}

fn assert_laws(laws: Vec<String>) {
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// a1. The quiet tower (`qg::quiet_tower`) once quiet, 1024 steps under `QuietAudit`: every
/// building tick the skip would skip equals the full work (state, counters, log, the lifetime's
/// visit list, census and candidates, live counts, island homes).
#[test]
fn quiet_audit() {
    let (mut scene, _) = qg::quiet_tower(true, 1, false);
    let root = scene.root;
    qg::until_state(
        &mut scene.app,
        root,
        QuietState::Quiet,
        qg::QUIET_BOUND,
        "quiet_audit",
    );
    let audit = qg::insert_audit(&mut scene.app);
    qg::run(&mut scene.app, qg::WINDOW);
    let r = qg::report(&audit);
    println!("GATE quiet_audit {r:?}");
    assert_laws(qg::audit_laws("quiet_audit", &r));
}

/// a2. `pile_merge_whole`'s scenes (the adopted pair of two towers, the real debris scene) under
/// `QuietAudit`: no mismatch; precondition: the slept-pile merge took the bodies of a building the
/// skip would skip (`audited_pile_touched`).
#[test]
fn quiet_audit_pile_merge() {
    let ((), r) = with_quiet_audit(pile_merge_whole);
    println!("GATE quiet_audit_pile_merge {r:?}");
    let mut laws = qg::audit_laws("quiet_audit_pile_merge", &r);
    if r.audited_pile_touched == 0 {
        laws.push("quiet_audit_pile_merge: GATE broken: no audited building pile-merged".into());
    }
    assert_laws(laws);
}

/// b. The quiet tower settled quiet (512 steps in a row), 1024 steps: the building is skipped on
/// every tick but its judgement ticks (W1) and ticks it was woken by its own bodies (W4), and
/// those are at most 10% of the window.
#[test]
fn quiet_skips() {
    let (mut scene, _) = qg::quiet_tower(true, 1, false);
    let root = scene.root;
    qg::until_settled_quiet(&mut scene.app, root, 512, "quiet_skips");
    scene.app.insert_resource(StressProfile::default());
    qg::run(&mut scene.app, qg::WINDOW);
    let ticks = scene.app.world().resource::<StressProfile>().0.clone();
    let (mut skipped, mut judged, mut moved, mut other) = (0, 0, 0, Vec::new());
    for t in &ticks {
        match (t.loops.skipped, t.loops.w_reason) {
            (1, _) => skipped += 1,
            (0, [1, 0, 0, 0, 0]) => judged += 1,
            (0, [0, 0, 0, 1, 0]) => moved += 1,
            _ => other.push((t.step, t.loops.not_quiet, t.loops.w_reason)),
        }
    }
    println!(
        "GATE quiet_skips ticks={} skipped={skipped} judged={judged} moved={moved} other={}",
        ticks.len(),
        other.len()
    );
    let mut laws = Vec::new();
    if ticks.len() as u64 != qg::WINDOW || judged < qg::WINDOW / qg::JUDGEMENT_STEPS - 1 {
        laws.push(format!(
            "quiet_skips: GATE broken: {} ticks, {judged} judgement ticks",
            ticks.len()
        ));
    }
    if !other.is_empty() {
        laws.push(format!(
            "quiet_skips: {} ticks neither skipped nor a judgement or W4 wake: {:?}",
            other.len(),
            &other[..other.len().min(8)]
        ));
    }
    if moved * 10 > qg::WINDOW {
        laws.push(format!(
            "quiet_skips: {moved} W4 wakes in {} ticks",
            qg::WINDOW
        ));
    }
    assert_laws(laws);
}

/// A wake gate: the on arm acts on the settled quiet tower between two judgement ticks, the off
/// arm at the same step; both run 512 steps more. Law: the same log and cues; precondition: the
/// building was quiet when the act was written.
fn wake_gate(name: &str, act: qg::Act) -> (qg::WakeRun, qg::WakeRun, Vec<String>) {
    let on = qg::wake_run(true, act, None, 512, false);
    let off = qg::wake_run(false, act, Some((on.prep, on.at)), 512, false);
    let mut laws = same_run(name, &on.record, &off.record);
    if !on.quiet_before {
        laws.push(format!("{name}: GATE broken: not quiet before the act"));
    }
    (on, off, laws)
}

/// Whether the arm logged an entry of the building after the act that `want` accepts.
fn logged_after(r: &qg::WakeRun, want: impl Fn(&LogEntry) -> Option<(u64, u64)>) -> bool {
    let after = r.record.origin + r.at;
    r.record
        .log
        .iter()
        .filter_map(want)
        .any(|(step, building)| building == r.record.id && step > after)
}

/// The wake inputs of the first profiled tick of the on arm in which the building was woken.
fn first_wake(r: &qg::WakeRun) -> Option<[u32; 5]> {
    r.ticks
        .iter()
        .map(|t| t.loops.w_reason)
        .find(|w| w.iter().any(|&n| n > 0))
}

/// c1. A 1.5 m `DamageHit` on the quiet tower's stump (W2): the same outcome with the skip on and
/// off; precondition: the off arm separates blocks after the hit.
#[test]
fn quiet_wake_hit() {
    let (on, off, mut laws) = wake_gate("quiet_wake_hit", qg::Act::Hit);
    let separated = logged_after(&off, |e| match e {
        LogEntry::Separated { step, building, .. } => Some((*step, *building)),
        _ => None,
    });
    println!(
        "GATE quiet_wake_hit at={} separated={separated} wake={:?}",
        on.at,
        first_wake(&on)
    );
    if !separated {
        laws.push("quiet_wake_hit: GATE broken: the hit separated nothing".into());
    }
    assert_laws(laws);
}

/// c2. The parked ball (its body older than the island's) dropped onto the quiet tower's
/// sleeping island (W3 + W4): the same outcome; precondition: the off arm scales an impact of the
/// building after the act.
#[test]
fn quiet_wake_ball_on_island() {
    let (on, off, mut laws) = wake_gate("quiet_wake_ball_on_island", qg::Act::BallOnIsland);
    let hit = logged_after(&off, |e| match e {
        LogEntry::ImpactScaled { step, building, .. } => Some((*step, *building)),
        _ => None,
    });
    println!(
        "GATE quiet_wake_ball_on_island at={} impact={hit} wake={:?}",
        on.at,
        first_wake(&on)
    );
    if !hit {
        laws.push("quiet_wake_ball_on_island: GATE broken: no impact on the island".into());
    }
    assert_laws(laws);
}

/// c3. The shipped ball thrown at a level-5 column of the quiet tower's stump (W3): the same
/// outcome; preconditions: the off arm logs an impact of the building after the act, and the
/// on arm's first wake is the contact load alone.
#[test]
fn quiet_wake_ball_on_stump() {
    let (on, off, mut laws) = wake_gate("quiet_wake_ball_on_stump", qg::Act::BallOnStump);
    let hit = logged_after(&off, |e| match e {
        LogEntry::ImpactScaled { step, building, .. }
        | LogEntry::BondBroken { step, building, .. } => Some((*step, *building)),
        _ => None,
    });
    let wake = first_wake(&on);
    println!(
        "GATE quiet_wake_ball_on_stump at={} impact={hit} wake={wake:?}",
        on.at
    );
    if !hit || wake != Some([0, 0, 1, 0, 0]) {
        laws.push(format!(
            "quiet_wake_ball_on_stump: GATE broken: impact {hit}, first wake {wake:?} (want the load alone)"
        ));
    }
    assert_laws(laws);
}

/// c4. The quiet tower without pieces (the budget took them), 0.3 m/s up written on its largest
/// island (Jolt wakes it; no piece, no contact start): the same outcome; preconditions: no live
/// piece, and the on arm's first wake is W4 without a contact load. Once more under `QuietAudit`
/// from the nudge on: no mismatch.
#[test]
fn quiet_wake_nudge() {
    let (on, _, mut laws) = wake_gate("quiet_wake_nudge", qg::Act::Nudge);
    let wake = first_wake(&on);
    if wake != Some([0, 0, 0, 1, 0]) || on.pieces_before > 0 {
        laws.push(format!(
            "quiet_wake_nudge: GATE broken: first wake {wake:?} (want W4 alone), {} live pieces",
            on.pieces_before
        ));
    }
    let audited = qg::wake_run(true, qg::Act::Nudge, Some((on.prep, on.at)), 512, true);
    let r = audited.audit.expect("the audit");
    println!(
        "GATE quiet_wake_nudge at={} wake={wake:?} audit={r:?}",
        on.at
    );
    laws.extend(qg::audit_laws("quiet_wake_nudge audit", &r));
    assert_laws(laws);
}

/// One arm of `quiet_retired`: from `at` steps after the hit, 1024 steps with 3 hits on the
/// footprint at 256, 512 and 768; the quiet state after every update, and the building's
/// `Refused { Empty }` per hit.
fn retired_window(
    scene: &mut model_d_gates::Scene,
    hit: u64,
    at: u64,
) -> (Vec<QuietState>, Vec<usize>) {
    while steps(&scene.app) < hit + at {
        scene.app.update();
    }
    let (root, s) = (scene.root, std::sync::Arc::clone(&scene.structure));
    let id = stable_id(&scene.app, root);
    let refused = |app: &App| {
        entries(app)
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    LogEntry::Refused {
                        building,
                        reason: game::destruction::Refusal::Empty,
                        ..
                    } if *building == id
                )
            })
            .count()
    };
    let (mut states, mut per_hit) = (Vec::new(), Vec::new());
    let mut k = 0;
    while k < qg::WINDOW {
        if k > 0 && k % 256 == 0 && per_hit.len() < 3 {
            let before = refused(&scene.app);
            demolish(&mut scene.app, level_point(&s, 0), Vec3::X, 3.0);
            for _ in 0..4 {
                scene.app.update();
                states.push(qg::quiet_of(&scene.app, root));
            }
            per_hit.push(refused(&scene.app) - before);
            k += 4;
            continue;
        }
        scene.app.update();
        states.push(qg::quiet_of(&scene.app, root));
        k += 1;
    }
    (states, per_hit)
}

/// d. A t3x1x1 demolished whole (`qg::retire_scene`): it retires (bound), and over 1024 steps with
/// 3 hits on its footprint it stays retired after every update; each hit is refused as empty in
/// both arms; the log equals the off arm's. A t3x1x1 that lost only its top floor, every piece
/// and island taken by the budget, is quiet and never retired (its stump stands).
#[test]
fn quiet_retired() {
    let (mut on, hit, cap_at) = qg::retire_scene(true, None, false);
    let root = on.root;
    qg::until_state(
        &mut on.app,
        root,
        QuietState::Retired,
        qg::QUIET_BOUND,
        "quiet_retired",
    );
    let at = steps(&on.app) - hit;
    let (states, on_hits) = retired_window(&mut on, hit, at);
    let (mut off, off_hit, _) = qg::retire_scene(false, Some(cap_at), false);
    let (_, off_hits) = retired_window(&mut off, off_hit, at);
    let not_retired = states.iter().filter(|s| **s != QuietState::Retired).count();
    let mut laws = same_run(
        "quiet_retired",
        &qg::record(&on.app, root, hit),
        &qg::record(&off.app, off.root, off_hit),
    );
    if on_hits.iter().chain(&off_hits).any(|&n| n == 0) || on_hits.len() != 3 {
        laws.push(format!(
            "quiet_retired: GATE broken: refused per hit on {on_hits:?}, off {off_hits:?}"
        ));
    }
    if not_retired > 0 {
        laws.push(format!(
            "quiet_retired: not retired after {not_retired} updates"
        ));
    }
    let (mut stump, _, _) = qg::retire_scene(true, None, true);
    let stump_root = stump.root;
    let mut retired = 0;
    for _ in 0..qg::WINDOW {
        stump.app.update();
        retired += usize::from(qg::quiet_of(&stump.app, stump_root) == QuietState::Retired);
    }
    let left = stress(&stump.app, stump_root).map(|s| (s.live_pieces(), s.quiet_state()));
    let statics = stump
        .app
        .world()
        .get::<game::destruction::BuildingDamage>(stump_root)
        .map_or(0, |d| {
            d.home
                .iter()
                .filter(|h| **h == game::destruction::BlockHome::Static)
                .count()
        });
    let islands = model_d_gates::islands::islands_of(&stump.app, stump_root).len();
    println!(
        "GATE quiet_retired at={at} not_retired={not_retired} refused on={on_hits:?} off={off_hits:?} stump left={left:?} statics={statics} islands={islands} retired={retired}"
    );
    if left != Some((0, QuietState::Quiet)) || statics == 0 || islands > 0 {
        laws.push(format!(
            "quiet_retired stump: GATE broken: (pieces, state) {left:?}, {statics} static blocks, {islands} islands"
        ));
    }
    if retired > 0 {
        laws.push(format!(
            "quiet_retired stump: retired after {retired} updates"
        ));
    }
    assert_laws(laws);
}

/// The quiet tower's record for `quiet_determinism`: the log text (steps from the hit, entities
/// by first appearance) and every change of the quiet state (steps from the hit).
fn quiet_record(workers: u32) -> (String, Vec<(u64, QuietState)>) {
    let (mut scene, hit) = qg::quiet_tower(true, workers, false);
    let root = scene.root;
    let (mut changes, mut last) = (Vec::new(), QuietState::Active);
    for _ in 0..qg::QUIET_BOUND {
        scene.app.update();
        let q = qg::quiet_of(&scene.app, root);
        if q != last {
            changes.push((steps(&scene.app) - hit, q));
            last = q;
        }
    }
    let text = canonical(&format!("{:?}", digest_log(&entries(&scene.app))), hit);
    (text, changes)
}

/// e. The quiet tower's record (log, quiet entries and clears) is equal for 1 and 3 Jolt workers;
/// witness: the building went quiet. No scrambled entity arm: the rest merge takes a building's
/// pieces in `Entity` order (`PiecesRubble` order), so a scrambled free list changes this scene's
/// log from the first rest merge on (+1154 steps, with `idle_skip` off too), long before the
/// tower is quiet (+3574); `pile_sleep_determinism` stops its scrambled arm there for the same
/// reason. The skip itself reads its sets for membership only and emits in `StableId` order.
#[test]
fn quiet_determinism() {
    let one = quiet_record(1);
    let three = quiet_record(3);
    println!(
        "GATE quiet_determinism changes={} first={:?}",
        one.1.len(),
        one.1.first()
    );
    let mut laws = Vec::new();
    if !one.1.iter().any(|(_, q)| *q == QuietState::Quiet) {
        laws.push("quiet_determinism: GATE broken: the tower never went quiet".into());
    }
    if three.0 != one.0 {
        laws.push("quiet_determinism: the log differs with 3 workers".into());
    }
    if three.1 != one.1 {
        laws.push(format!(
            "quiet_determinism: the quiet changes differ with 3 workers: {:?} vs {:?}",
            &one.1[..one.1.len().min(6)],
            &three.1[..three.1.len().min(6)]
        ));
    }
    assert_laws(laws);
}

/// One arm of the eviction gates (`qg::two_towers`): A quiet (on arm, `at: None`) or `at` steps
/// after the hit, then (`zone`: a bare live zone at the first block of A's largest island) B
/// demolished and 2048 steps; the steps at which the budget evicted.
struct Evicted {
    record: qg::Record,
    at: u64,
    quiet_before: bool,
    b_hit: u64,
    island: Vec<u32>,
    evicting: std::collections::BTreeSet<u64>,
    zone_holds: bool,
    audit: Option<game::destruction::stress::QuietReport>,
}

fn evicted_run(on: bool, at: Option<u64>, audit: bool, zone: bool) -> Evicted {
    let (mut app, [a, _], [sa, sb], hit) = qg::two_towers(on);
    let at = match at {
        Some(at) => {
            while steps(&app) < hit + at {
                app.update();
            }
            at
        }
        None => {
            qg::until_state(
                &mut app,
                a,
                QuietState::Quiet,
                qg::QUIET_BOUND,
                "quiet_evicted",
            );
            steps(&app) - hit
        }
    };
    let quiet_before = qg::quiet_of(&app, a) == QuietState::Quiet;
    let (island, blocks) = qg::largest_island(&app, a);
    let zone_holds = zone && {
        let boxes = qg::island_boxes(&app, a, &sa, island, &blocks);
        let origin = boxes[0].1.translation;
        let (_, z) = qg::zone_at(&mut app, origin);
        boxes
            .iter()
            .any(|(half, pose)| z.holds(origin, *half, pose))
    };
    let audit = audit.then(|| qg::insert_audit(&mut app));
    let b_hit = steps(&app);
    qg::demolish_tower(&mut app, &sb);
    let count = |app: &App| {
        let s = stats(app);
        s.pieces_evicted + s.pieces_removed + s.islands_evicted + s.islands_removed
    };
    let (mut evicting, mut before) = (std::collections::BTreeSet::new(), count(&app));
    for _ in 0..2048 {
        app.update();
        let now = count(&app);
        if now > before {
            evicting.insert(steps(&app));
        }
        before = now;
    }
    Evicted {
        record: qg::record(&app, a, hit),
        at,
        quiet_before,
        b_hit,
        island: blocks,
        evicting,
        zone_holds,
        audit: audit.as_ref().map(qg::report),
    }
}

/// g1. Two towers (`qg::two_towers`): A quiet, then B's collapse pushes the live pieces and
/// islands past the budget's marks: the same outcome with the skip on and off; preconditions in
/// the off arm: the budget evicted pieces of A and A's island. Once more under `QuietAudit` from
/// B's hit on: no mismatch, with audited ticks past the pieces' mark and a quiet A evicted.
#[test]
fn quiet_evicted() {
    let on = evicted_run(true, None, false, false);
    let off = evicted_run(false, Some(on.at), false, false);
    let mut laws = same_run("quiet_evicted", &on.record, &off.record);
    let (pieces, islands) = qg::evicted_of(
        &off.record.log,
        off.record.id,
        off.b_hit,
        &off.island,
        &off.evicting,
    );
    let audited = evicted_run(true, Some(on.at), true, false);
    let r = audited.audit.expect("the audit");
    println!(
        "GATE quiet_evicted at={} a_pieces_evicted={pieces} a_island_evicted={islands} audit={r:?}",
        on.at
    );
    if !on.quiet_before || pieces == 0 || islands == 0 {
        laws.push(format!(
            "quiet_evicted: GATE broken: quiet {}, A's pieces evicted {pieces}, A's island {islands}",
            on.quiet_before
        ));
    }
    laws.extend(qg::audit_laws("quiet_evicted audit", &r));
    if r.audited_past_piece_mark == 0 || r.audited_evicted == 0 {
        laws.push(format!(
            "quiet_evicted audit: GATE broken: past the mark {}, evicted {}",
            r.audited_past_piece_mark, r.audited_evicted
        ));
    }
    assert_laws(laws);
}

/// g2. `quiet_evicted` with a bare live zone at A's quiet island (before B's hit): in both arms
/// A's island is not evicted while the zone stands, and the outcome is the same; precondition:
/// the zone holds one of the island's blocks. Witness: `quiet_evicted` evicts the island.
#[test]
fn quiet_evicted_zone() {
    let on = evicted_run(true, None, false, true);
    let off = evicted_run(false, Some(on.at), false, true);
    let mut laws = same_run("quiet_evicted_zone", &on.record, &off.record);
    let island =
        |e: &Evicted| qg::evicted_of(&e.record.log, e.record.id, e.b_hit, &e.island, &e.evicting).1;
    let (i_on, i_off) = (island(&on), island(&off));
    println!(
        "GATE quiet_evicted_zone at={} holds=({}, {}) island_evicted=({i_on}, {i_off})",
        on.at, on.zone_holds, off.zone_holds
    );
    if !on.quiet_before || !on.zone_holds || !off.zone_holds {
        laws.push("quiet_evicted_zone: GATE broken: not quiet or the zone holds no block".into());
    }
    if i_on + i_off > 0 {
        laws.push(format!(
            "quiet_evicted_zone: A's island evicted inside the live zone (on {i_on}, off {i_off})"
        ));
    }
    assert_laws(laws);
}

/// One arm of `quiet_evicted_cached`: the quiet tower settled quiet (on arm) or `at` steps after
/// the hit (off arm), then `max_islands_in_flight` set to 1 (mark 0) and 256 steps; the record,
/// whether it was quiet, its islands before and after.
fn cached_arm(on: bool, at: Option<u64>) -> (qg::Record, u64, bool, usize, usize) {
    let (mut scene, hit) = qg::quiet_tower(on, 1, false);
    let root = scene.root;
    let at = match at {
        Some(at) => {
            while steps(&scene.app) < hit + at {
                scene.app.update();
            }
            at
        }
        None => {
            qg::until_settled_quiet(&mut scene.app, root, 512, "quiet_evicted_cached");
            steps(&scene.app) - hit
        }
    };
    let quiet = qg::quiet_of(&scene.app, root) == QuietState::Quiet;
    let islands = |app: &App| model_d_gates::islands::islands_of(app, root).len();
    let before = islands(&scene.app);
    scene
        .app
        .world_mut()
        .resource_mut::<game::destruction::config::DestructionConfig>()
        .max_islands_in_flight = 1;
    qg::run(&mut scene.app, 256);
    let after = islands(&scene.app);
    (qg::record(&scene.app, root, hit), at, quiet, before, after)
}

/// g3. The quiet tower, its islands' cap set to 1 (mark 0) half way between two judgement ticks:
/// the building skips the next ticks, so its islands are eviction candidates only through its
/// cached candidates (`quiet::Skips::candidates`). The same outcome with the skip on and off;
/// preconditions: quiet at the cap change, the off arm evicts an island.
#[test]
fn quiet_evicted_cached() {
    let on = cached_arm(true, None);
    let off = cached_arm(false, Some(on.1));
    let mut laws = same_run("quiet_evicted_cached", &on.0, &off.0);
    println!(
        "GATE quiet_evicted_cached at={} quiet={} islands on {}->{} off {}->{}",
        on.1, on.2, on.3, on.4, off.3, off.4
    );
    if !on.2 || off.4 >= off.3 {
        laws.push(format!(
            "quiet_evicted_cached: GATE broken: quiet {}, off arm islands {} -> {}",
            on.2, off.3, off.4
        ));
    }
    assert_laws(laws);
}
