// Collapse cue gates (TASK-031, `model_d_gates::cues`): `include!`d by `model_d.rs` (items only,
// the root's imports).

/// FNV-1a 64 of `bytes`.
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// `text` with every `step: N` written as `step: N - origin` (a log whose absolute steps include a
/// precompute wait that depends on the pool) and every entity (`<index>v<generation>`) named by
/// its order of first appearance (the wait spawns a pool-dependent number of entities).
fn canonical(text: &str, origin: u64) -> String {
    let mut entities: std::collections::BTreeMap<&str, usize> = Default::default();
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if text[i..].starts_with("step: ") {
            let from = i + "step: ".len();
            let digits = bytes[from..]
                .iter()
                .take_while(|b| b.is_ascii_digit())
                .count();
            let n: u64 = text[from..from + digits].parse().expect("a step number");
            out.push_str("step: ");
            out.push_str(&(n as i64 - origin as i64).to_string());
            i = from + digits;
            continue;
        }
        let starts_word = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        if starts_word && bytes[i].is_ascii_digit() {
            let index = bytes[i..].iter().take_while(|b| b.is_ascii_digit()).count();
            let v = i + index;
            if bytes.get(v) == Some(&b'v') {
                let generation = bytes[v + 1..]
                    .iter()
                    .take_while(|b| b.is_ascii_digit())
                    .count();
                let end = v + 1 + generation;
                let ends_word = bytes.get(end).is_none_or(|b| !b.is_ascii_alphanumeric());
                if generation > 0 && ends_word {
                    let next = entities.len();
                    let ordinal = *entities.entry(&text[i..end]).or_insert(next);
                    out.push_str(&format!("e{ordinal}"));
                    i = end;
                    continue;
                }
            }
            out.push_str(&text[i..v]);
            i = v;
            continue;
        }
        let ch = text[i..].chars().next().expect("in bounds");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// `log` with the ratio of every whole-body break zeroed: the whole-body solve's ratios vary in
/// their last bits between runs of one binary (1e-9 relative, the same bonds break; seen on the
/// four-tower burst, 16 breaks of one tick), so they are not part of the digest.
fn digest_log(log: &[game::destruction::LogEntry]) -> Vec<game::destruction::LogEntry> {
    use game::destruction::{BreakCause, LogEntry};
    log.iter()
        .cloned()
        .map(|mut e| {
            if let LogEntry::BondBroken {
                cause: BreakCause::IslandBody,
                ratio_bits,
                ..
            } = &mut e
            {
                *ratio_bits = 0;
            }
            e
        })
        .collect()
}

/// The gameplay digest: the drop scene's record and the punch scene's ball path, the four-tower
/// burst's cues and log, and the capped stump scene's log and eviction counters (1 Jolt worker
/// each), hashed (steps from the hit, entities by first appearance, whole-body ratios masked). Run before and after a change that must not touch gameplay; the lines must be
/// equal. `StressStats` is not hashed whole: some of its counters depend on thread timing.
#[test]
#[ignore]
fn gameplay_digest() {
    println!("GATE digest {}", digest_line());
}

/// `gameplay_digest` with `pile_sleep.mode: Off`: equal to the digest before pile sleep existed
/// (the system runs in `Off` too, as a no-op), so the sleep alone changes the shipped digest.
#[test]
#[ignore]
fn gameplay_digest_pile_sleep_off() {
    let line = common::model_d::with_pile_sleep(
        game::destruction::config::PileSleepMode::Off,
        digest_line,
    );
    println!("GATE digest_off {line}");
}

/// `gameplay_digest` with `pile_sleep.mode: Hold`: slept piles held out of the rest merge, none
/// merged whole; differs from `digest_off` by the sleep and from the shipped digest (`Whole`) by
/// the whole-pile merge.
#[test]
#[ignore]
fn gameplay_digest_pile_sleep_hold() {
    let line = common::model_d::with_pile_sleep(
        game::destruction::config::PileSleepMode::Hold,
        digest_line,
    );
    println!("GATE digest_hold {line}");
}

/// The three digests above with `idle_skip` off (the reference reads): each line equal to its
/// `idle_skip` on line.
#[test]
#[ignore]
fn gameplay_digest_idle_skip_off() {
    use game::destruction::config::PileSleepMode;
    let off = |f: &dyn Fn() -> String| common::model_d::with_idle_skip(false, f);
    println!("GATE digest_skip_off {}", off(&digest_line));
    let pile = |mode| off(&|| common::model_d::with_pile_sleep(mode, digest_line));
    println!("GATE digest_off_skip_off {}", pile(PileSleepMode::Off));
    println!("GATE digest_hold_skip_off {}", pile(PileSleepMode::Hold));
}

/// The building ticks the quiet rule skipped in each scene of the digest (and its `pile_sleep`
/// modes), reported: a scene with 0 gives the digest no evidence of the skip.
#[test]
#[ignore]
fn gameplay_digest_quiet_skipped() {
    use game::destruction::config::PileSleepMode;
    for (name, mode) in [
        ("digest", None),
        ("digest_off", Some(PileSleepMode::Off)),
        ("digest_hold", Some(PileSleepMode::Hold)),
    ] {
        let counts = || {
            let drop = islands::drop_run(1, false).quiet_skipped;
            let punch = punch::punch_scene(None, None, Some(1), punch::PUNCH_STEPS).quiet_skipped;
            let burst = cues::burst_run(1, false).quiet_skipped;
            let stump = capped_stump().stats.quiet_skipped;
            format!("drop={drop} punch={punch} burst={burst} stump={stump}")
        };
        let line = match mode {
            Some(mode) => common::model_d::with_pile_sleep(mode, counts),
            None => counts(),
        };
        println!("GATE quiet_skipped {name} {line}");
    }
}

/// The digest's capped stump scene (1 Jolt worker).
fn capped_stump() -> rubble::Stump {
    let mut setup = d_setup();
    setup.destruction.max_destruction_bodies = rubble::CAPPED_PIECES;
    setup.destruction.max_islands_in_flight = rubble::CAPPED_ISLANDS;
    setup.physics.jobs = game::physics::Jobs::JoltPool { workers: 1 };
    rubble::stump_scene(
        setup,
        30,
        (2, 2),
        10,
        5,
        rubble::STUMP_SETTLE,
        rubble::STUMP_AFTER,
    )
}

/// The digest's hashes, `drop=… punch=… burst=… stump=…`.
fn digest_line() -> String {
    let drop = fnv1a(format!("{:?}", islands::drop_record(1, false)).as_bytes());
    let punch = fnv1a(
        format!(
            "{:?}",
            punch::punch_scene(None, None, Some(1), punch::PUNCH_STEPS).path
        )
        .as_bytes(),
    );
    let run = cues::burst_run(1, false);
    let burst = fnv1a(
        format!(
            "{:?}{}",
            run.cues,
            canonical(&format!("{:?}", digest_log(&run.log)), run.hit)
        )
        .as_bytes(),
    );
    let s = capped_stump();
    assert!(
        s.stats.pieces_evicted + s.stats.pieces_removed > 0,
        "GATE broken: the capped stump scene evicted no piece"
    );
    assert!(
        s.log
            .iter()
            .any(|e| matches!(e, game::destruction::LogEntry::PiecesRubble { .. })),
        "GATE broken: the capped stump scene merged no piece into rubble"
    );
    let counters = (
        s.stats.pieces_evicted,
        s.stats.pieces_removed,
        s.stats.islands_evicted,
        s.stats.islands_removed,
    );
    let stump =
        fnv1a(canonical(&format!("{:?}{counters:?}", digest_log(&s.log)), s.start).as_bytes());
    // `GATE_DIGEST_DUMP=<dir>`: the hashed burst and stump texts, pretty-printed, for a diff.
    if let Ok(dir) = std::env::var("GATE_DIGEST_DUMP") {
        let burst_text = format!(
            "{:#?}
{}",
            run.cues,
            canonical(&format!("{:#?}", digest_log(&run.log)), run.hit)
        );
        let stump_text = canonical(
            &format!(
                "{:#?}
{counters:?}",
                s.log
            ),
            s.start,
        );
        std::fs::write(format!("{dir}/burst.txt"), burst_text).expect("dump");
        std::fs::write(format!("{dir}/stump.txt"), stump_text).expect("dump");
    }
    format!("drop={drop:016x} punch={punch:016x} burst={burst:016x} stump={stump:016x}")
}

/// The last cue counters of a drop run.
fn last_stats(run: &islands::DropRun) -> game::destruction::CueStats {
    run.stats
        .last_key_value()
        .map(|(_, s)| s.clone())
        .unwrap_or_default()
}

/// The punch scene's cues with their steps counted from the throw.
fn from_throw(r: &punch::PunchReport) -> Vec<game::destruction::CollapseCue> {
    r.cues
        .iter()
        .cloned()
        .map(|mut c| {
            c.step -= r.throw_step;
            c
        })
        .collect()
}

/// The punch scene with 1 Jolt worker.
fn punch_one() -> punch::PunchReport {
    punch::punch_scene(None, None, Some(1), punch::PUNCH_STEPS)
}

/// The cue streams of the drop scene and the punch scene (steps from the throw) are equal by bits
/// for 1 and 3 Jolt workers; the two 1-worker streams hold every cue kind. The four-tower burst
/// (steps from the hit) is equal by bits for 1 worker and for 4 workers with the entity free list
/// scrambled before the hit: its island bodies get their entities in another order in the two runs
/// (checked), so an order keyed by `Entity` shows here.
#[test]
fn cue_determinism() {
    let one = islands::drop_run(1, false);
    let three = islands::drop_run(3, false);
    let p1 = punch_one();
    let p3 = punch::punch_scene(None, None, Some(3), punch::PUNCH_STEPS);
    let (b1, b4) = (cues::burst_run(1, false), cues::burst_run(4, true));
    let mut all = cues::kinds(&one.cues);
    all.extend(cues::kinds(&p1.cues));
    println!(
        "GATE cue_determinism drop={:?} punch={:?} burst={:?} burst_islands(1,4)=({:?},{:?}) drop_derive_ms(p95,max)={:?} punch_derive_ms(p95,max)={:?} stats={:?}",
        cues::count(&one.cues),
        cues::count(&p1.cues),
        cues::count(&b1.cues),
        b1.island_order.values().collect::<Vec<_>>(),
        b4.island_order.values().collect::<Vec<_>>(),
        cues::wall_ms(&one.derive_ns),
        cues::wall_ms(&p1.derive_ns),
        last_stats(&one)
    );
    assert!(
        all.len() == game::destruction::CueKind::ALL.len(),
        "GATE BROKEN: the scenes give only the kinds {all:?}"
    );
    let mut laws = cues::determinism_laws("drop, 1 vs 3 workers", &one.cues, &three.cues);
    // The throw follows the precompute wait, whose length depends on the pool: steps from the throw.
    laws.extend(cues::determinism_laws(
        "punch, 1 vs 3 workers",
        &from_throw(&p1),
        &from_throw(&p3),
    ));
    laws.extend(cues::determinism_laws(
        "four-tower burst, 1 vs 4 workers (entities scrambled)",
        &b1.cues,
        &b4.cues,
    ));
    assert!(laws.is_empty(), "{}", laws.join("\n"));
    assert!(
        b1.island_order != b4.island_order,
        "GATE BROKEN: the burst's island entities come in the same order in both runs"
    );
}

/// Sabotage: the first island moved 1 mm after its commit: the cue stream changes.
#[test]
fn cue_determinism_sees_a_moved_island() {
    let one = islands::drop_run(1, false);
    let moved = islands::drop_run(1, true);
    assert!(
        !cues::determinism_laws("moved", &one.cues, &moved.cues).is_empty(),
        "sabotage stayed green: a moved island left the cue stream unchanged"
    );
}

#[test]
fn cue_breaks() {
    let run = islands::drop_run(1, false);
    let (laws, checked, island) = cues::break_laws(&run);
    println!(
        "GATE cue_breaks cues={checked} island_cues={island} derive_ms(p95,max)={:?} stats={:?}",
        cues::wall_ms(&run.derive_ns),
        last_stats(&run)
    );
    assert!(laws.is_empty(), "{}", laws.join("\n"));
    assert!(
        island > 0,
        "GATE BROKEN: no island Break cue was checked ({checked} checked)"
    );
}

#[test]
fn cue_parts() {
    let run = islands::drop_run(1, false);
    let (laws, checked, splits) = cues::part_laws(&run);
    println!(
        "GATE cue_parts checked={checked} splits={splits} derive_ms(p95,max)={:?} stats={:?}",
        cues::wall_ms(&run.derive_ns),
        last_stats(&run)
    );
    assert!(laws.is_empty(), "{}", laws.join("\n"));
    assert!(
        splits > 0,
        "GATE BROKEN: no Split cue was checked ({checked} part cues checked)"
    );
}

/// Ball speeds (m/s) of the punch scenes whose Fragment cues `cue_fragments` checks: the shipped
/// one (`None`, 45) and three more, so the direction law does not rest on one scene's two cues.
const FRAGMENT_SPEEDS: [Option<f32>; 4] = [Some(30.0), None, Some(60.0), Some(80.0)];
/// Least `direction · throw` of those scenes' Fragment cues faster than the spread + 0.5 m/s:
/// the corpus minimum measured 2026-11-04 (release, 1 Jolt worker; 2, 2, 5 and 5 cues at 30, 45, 60
/// and 80 m/s, minima 0.990, 1.000, 0.789, 0.508) is 0.508, minus 0.1.
const FRAGMENT_MIN_DOT: f32 = 0.4;

#[test]
fn cue_fragments() {
    let run = islands::drop_run(1, false);
    let (mut laws, steps) = cues::fragment_laws(&run);
    let setup = d_setup();
    let (pos_laws, on_static, on_island) =
        cues::fragment_position_laws(&run, setup.destruction.cues.cell_m);
    laws.extend(pos_laws);
    // 0.5 m/s over the spread: a harness bound against pieces whose launch is the spread alone.
    let min_speed = setup.stress.fragment.spread_speed as f32 + 0.5;
    let mut per_speed = Vec::new();
    for speed in FRAGMENT_SPEEDS {
        let r = punch::punch_scene(speed, None, Some(1), punch::PUNCH_STEPS);
        let (dir, checked, lowest) = cues::fragment_direction_laws(&r, min_speed, FRAGMENT_MIN_DOT);
        laws.extend(dir);
        per_speed.push((speed, checked, lowest));
    }
    println!(
        "GATE cue_fragments drop_steps={steps} positions(compound,island)=({on_static},{on_island}) punch(speed,checked,min_dot)={per_speed:?} derive_ms(p95,max)={:?} stats={:?}",
        cues::wall_ms(&run.derive_ns),
        last_stats(&run)
    );
    assert!(laws.is_empty(), "{}", laws.join("\n"));
    assert!(
        on_static > 0 && on_island > 0,
        "GATE BROKEN: Fragment positions checked on the compound {on_static}, on islands {on_island}"
    );
}

/// Least `direction.y` of a Landing cue: G-NORM's top lands flat on the stump (kept side: the
/// compound's), the drop scene's island lands on the ground (kept side: the island's). The corpus
/// minimum measured 2026-11-04 (release, 1 cue on the stump, 3 on the ground) is 1.0000, minus 0.1.
const LANDING_MIN_UP: f32 = 0.9;

#[test]
fn cue_landing() {
    let (_, floors, bays, level) = hits::WIDE;
    let l = hits::landing(floors, bays, level);
    let drop = islands::drop_run(1, false);
    let drop_dirs: Vec<bevy::math::Vec3> = drop
        .cues
        .iter()
        .filter(|c| c.kind == game::destruction::CueKind::Landing && c.building == drop.id)
        .map(|c| c.direction)
        .collect();
    let (stump_laws, stump_low) =
        cues::landing_direction_laws("G-NORM stump", &l.cue_directions, LANDING_MIN_UP);
    let (ground_laws, ground_low) =
        cues::landing_direction_laws("drop scene ground", &drop_dirs, LANDING_MIN_UP);
    println!(
        "GATE cue_landing first={:?} cues={:.0} dropped={:.0} normalised={:.0} measured={:.0} heights={:?} stump_top={:.3} mirrored={} stump_dirs={:?} drop_dirs={drop_dirs:?} min_up(stump,drop)=({stump_low:.4},{ground_low:.4}) derive_ms(p95,max)={:?}",
        l.first,
        l.cue_landing,
        l.cue_dropped,
        l.normalised,
        l.measured,
        l.cue_heights,
        l.stump_top,
        l.mirrored,
        l.cue_directions,
        cues::wall_ms(&l.derive_ns)
    );
    let mut laws = cues::landing_laws(&l);
    laws.extend(stump_laws);
    laws.extend(ground_laws);
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// Break, Separation and Split cues point away from their body's axis (up on it): the drop scene
/// (every kind) and the level-10 demolition (Separation, the compound's frame). Break and Split are
/// checked away from the axis at least once; both scenes' Separation cuts a whole floor, so its
/// cue lies on the axis and is checked up (its sign shares `outward` with Break and Split).
#[test]
fn cue_outward() {
    use game::destruction::CueKind;
    let run = islands::drop_run(1, false);
    let (mut laws, (mut away, mut up)) =
        cues::outward_laws(&run.cues, run.id, |c| cues::drop_cue_frame(&run, c));
    let m = cues::material_scene();
    let frame = *m.structure.frame();
    let (m_laws, (m_away, m_up)) = cues::outward_laws(&m.cues, m.id, |c| {
        (c.kind == CueKind::Separation).then_some(frame)
    });
    println!(
        "GATE cue_outward drop away={away:?} up={up:?} demolition away={m_away:?} up={m_up:?}"
    );
    laws.extend(m_laws);
    for (k, n) in m_away {
        *away.entry(k).or_default() += n;
    }
    for (k, n) in m_up {
        *up.entry(k).or_default() += n;
    }
    assert!(laws.is_empty(), "{}", laws.join("\n"));
    let n = |m: &std::collections::BTreeMap<CueKind, usize>, k| m.get(&k).copied().unwrap_or(0);
    assert!(
        n(&away, CueKind::Break) > 0
            && n(&away, CueKind::Split) > 0
            && n(&away, CueKind::Separation) + n(&up, CueKind::Separation) > 0,
        "GATE BROKEN: Break and Split away from the axis and Separation not all checked (away {away:?}, up {up:?})"
    );
}

#[test]
fn cue_impact() {
    let r = punch_one();
    println!(
        "GATE cue_impact contact_step={:?} cues={:?} derive_ms(p95,max)={:?}",
        r.contact_step,
        cues::count(&r.cues),
        cues::wall_ms(&r.derive_ns)
    );
    let laws = cues::impact_laws(&r);
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

#[test]
fn cue_materials() {
    let r = cues::material_scene();
    let (laws, glass, glass_steps) = cues::material_laws(&r);
    println!(
        "GATE cue_materials cues={:?} glass_fragment_cues={glass} glass_steps={glass_steps} stats={:?}",
        cues::count(&r.cues),
        r.stats.last_key_value().map(|s| s.1)
    );
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}
