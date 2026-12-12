// Rubble support (TASK-032, `model_d_gates::rubble`): `include!`d by `model_d.rs`, so the tests keep
// their names (items only, the root's imports).

/// The stump scene: t30x2x2 demolished at level 10 drops its upper part on its own lower floors,
/// the debris rests on and in them for 25 s, then a level-5 demolition takes the stump's middle
/// floors (the floors the debris lies on): no rubble child is left without support
/// (`rubble::SUPPORT_LAW`); the watch and end laws hold. Without the support rule (f4eac93) 60 of
/// 1713 rubble children hang at 20-28 m at the end; sabotage `RubbleSupport::grounded` answering
/// true for every body: 56 of 1712.
#[test]
fn rubble_support() {
    let s = rubble::stump_scene(
        d_setup(),
        30,
        (2, 2),
        10,
        5,
        rubble::STUMP_SETTLE,
        rubble::STUMP_AFTER,
    );
    println!(
        "GATE rubble_support before_on_stump=(rubble {}, pieces {}) stump_top={:.2} stump_islands={} rubble={} unsupported={}",
        s.before.0,
        s.before.1,
        s.stump_top,
        s.stump_islands,
        s.rubble,
        s.unsupported.len()
    );
    assert!(s.laws.is_empty(), "{}", s.laws.join("\n"));
}

/// The stump scene under the debris budget: caps lowered (`rubble::CAPPED_PIECES`,
/// `CAPPED_ISLANDS`) so the budget evicts while the debris rests on the stump. Eviction asks the
/// support rule (`stress::budget`): no rubble child is left without support (`rubble::SUPPORT_LAW`),
/// the watch and end laws hold with the debris it removes. Sabotage: the pieces' eviction counting
/// every candidate as supported (eviction without the rule, as before): red. With the piece walk
/// audit (`piece_walk.rs`): the walk equals the full walk at every building tick, past the mark
/// too, and skips settled pieces; past the mark the budget's candidates equal the full walks' slow
/// pieces, settled ones among them (sabotage: no settled candidates fed to the budget, red). With
/// the support audit (`stress::piece_support`): every cached support ray used equals a fresh cast.
/// With pile sleep (`Hold`) the debris here sleeps in piles that are not judged, so the scene may
/// use no cached ray; `piece_walk_burst` keeps the "cached rays are used" witness.
#[test]
fn rubble_support_capped() {
    let mut setup = d_setup();
    setup.destruction.max_destruction_bodies = rubble::CAPPED_PIECES;
    setup.destruction.max_islands_in_flight = rubble::CAPPED_ISLANDS;
    let ((s, audit), rays) = with_support_audit(|| {
        with_piece_audit(|| {
            rubble::stump_scene(
                setup,
                30,
                (2, 2),
                10,
                5,
                rubble::STUMP_SETTLE,
                rubble::STUMP_AFTER,
            )
        })
    });
    println!("GATE rubble_support_capped piece_walk {audit:?} support_rays {rays:?}");
    println!(
        "GATE rubble_support_capped before_on_stump=(rubble {}, pieces {}) evicted=(pieces {}, islands {}) removed=(pieces {}, islands {}) rubble={} unsupported={}",
        s.before.0,
        s.before.1,
        s.stats.pieces_evicted,
        s.stats.islands_evicted,
        s.stats.pieces_removed,
        s.stats.islands_removed,
        s.rubble,
        s.unsupported.len()
    );
    assert!(
        s.stats.pieces_evicted + s.stats.pieces_removed > 0,
        "GATE broken: the debris budget never evicted a piece"
    );
    assert!(
        audit.budget_settled > 0,
        "GATE broken: no settled candidate reached the budget past the mark ({} ticks)",
        audit.budget_ticks
    );
    let mut laws = s.laws;
    laws.extend(walk_audit_laws("capped stump", &audit));
    if rays.mismatches > 0 {
        laws.push(format!(
            "capped stump: {} of {} cached support rays differ from a fresh cast: {:#?}",
            rays.mismatches, rays.cached, rays.first
        ));
    }
    println!(
        "GATE rubble_support_capped piles {:?} slept_held={}",
        s.piles, s.stats.slept_held
    );
    laws.extend(pile_laws("capped stump", &s.piles));
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// The stump scene over members (probe). Env: `STRESS_STUMP_MEMBERS` (default `t30x2x2:10:5`, a
/// member is `t<floors>x<bx>x<bz>:<level>:<undermine level>`), `STRESS_STUMP_SETTLE`, `STRESS_STUMP_AFTER` (ticks),
/// `STRESS_STUMP_TRACE` (debris on the stump every 64 ticks).
#[test]
#[ignore = "probe: release, minutes"]
fn rubble_support_probe() {
    let members = std::env::var("STRESS_STUMP_MEMBERS").unwrap_or("t30x2x2:10:5".into());
    let ticks = |name: &str, default: u64| {
        std::env::var(name).map_or(default, |v| v.parse().expect("ticks"))
    };
    let settle = ticks("STRESS_STUMP_SETTLE", rubble::STUMP_SETTLE);
    let after = ticks("STRESS_STUMP_AFTER", rubble::STUMP_AFTER);
    let setup = || {
        let mut setup = d_setup();
        if let Ok(cap) = std::env::var("STRESS_STUMP_CAP") {
            setup.destruction.max_destruction_bodies = cap.parse().expect("cap");
        }
        if let Ok(cap) = std::env::var("STRESS_STUMP_ISLAND_CAP") {
            setup.destruction.max_islands_in_flight = cap.parse().expect("island cap");
        }
        setup
    };
    for m in members.split(',') {
        let parts: Vec<&str> = m.trim().split(':').collect();
        let (name, level, undermine) = (parts[0], parts[1], parts[2]);
        let dims: Vec<u32> = name
            .trim_start_matches('t')
            .split('x')
            .map(|v| v.parse().expect("dims"))
            .collect();
        let start = std::time::Instant::now();
        let s = rubble::stump_scene(
            setup(),
            dims[0],
            (dims[1], dims[2]),
            level.parse().expect("level"),
            undermine.parse().expect("undermine level"),
            settle,
            after,
        );
        println!(
            "PROBE stump member={name} level={level} undermine={undermine} settle={settle} after={after} before_on_stump=(rubble {}, pieces {}) stump_top={:.2} stump_islands={} rubble={} unsupported={} pieces_end=(all {}, on ground {}) bottoms={:?} evicted=(pieces {}, islands {}) removed=(pieces {}, islands {}) wall_s={:.1} laws={:?}",
            s.before.0,
            s.before.1,
            s.stump_top,
            s.stump_islands,
            s.rubble,
            s.unsupported.len(),
            s.pieces.0,
            s.pieces.1,
            s.unsupported
                .iter()
                .map(|u| (u.bottom * 10.0).round() / 10.0)
                .take(12)
                .collect::<Vec<_>>(),
            s.stats.pieces_evicted,
            s.stats.islands_evicted,
            s.stats.pieces_removed,
            s.stats.islands_removed,
            start.elapsed().as_secs_f64(),
            s.laws
        );
    }
}

/// The support rule on hand-placed cubes (`rubble::support_rule_cases`): on the ground, on rubble
/// and a stack on the ground merge; on a building block, a stack on it and a cube on a body outside
/// the resting set do not. Sabotage: `grounded` answering true for every body is red.
#[test]
fn rubble_support_rule() {
    let laws = rubble::support_rule_cases();
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// The pieces' cached support rays on constructed members (`support_cache::cache_cases`): a piece
/// under a sleeper moved out of contact, a sleeper woken and asleep again elsewhere, and a body
/// (neither a piece nor rubble) under a sleeper replaced by rubble; each cached judgement equals a
/// fresh one. Sabotages (recorded red): the cache without the sleep rule (a) ("re-slept"), without
/// the pose rule (c) ("moved piece"), accepting any live entity in (b) ("moved body").
#[test]
fn cached_hit_on_a_moved_piece_is_recast() {
    let laws = support_cache::cache_cases();
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}
