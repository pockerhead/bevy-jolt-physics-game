// Domino (S5c): `include!`d by `model_d.rs`, so the tests keep their names (items only, the root's
// imports).

/// The domino pair list (S5c): seed-42 towers of at least `STRESS_DOMINO_MIN_LEVELS` (default 20)
/// levels and the neighbours in their fall corridor along a local axis.
#[test]
#[ignore = "probe: release"]
fn domino_pairs_probe() {
    let min: u32 =
        std::env::var("STRESS_DOMINO_MIN_LEVELS").map_or(20, |s| s.parse().expect("levels"));
    for p in domino::pairs(&d_setup(), min) {
        println!(
            "PROBE domino pair a={} b={} dir=({:+.0}, {:+.0}) levels_a={} levels_b={} height_a={:.1} gap_m={:.1} reach_blocks={}",
            p.a, p.b, p.dir.x, p.dir.y, p.levels_a, p.levels_b, p.height_a, p.gap_m, p.reach_blocks
        );
    }
}

/// A seed-42 domino pair: `a` falling along its local `dir` onto `b`.
fn pair(a: usize, b: usize, dir: bevy::math::Vec2) -> domino::Pair {
    domino::pairs(&d_setup(), 25)
        .into_iter()
        .find(|p| p.a == a && p.b == b && p.dir == dir)
        .unwrap_or_else(|| panic!("GATE BROKEN: {a} -> {b} along {dir} is no pair within reach"))
}

/// The gated domino pair (S6b): seed-42 821 undermined on half of its base towards local +z falls
/// onto 820 (5.3 m away). Until S5d the gate ran 759 into 758, which with the section cut
/// (`whole_body.section`) breaks into one part of 29% and smaller ones: not a fold; until S6b 691
/// into 690, which with pattern-library pieces strikes 690 at step 378 instead of 901, lets go of
/// its hinge on the strike and leaves 690 standing below the contact. Over the S5e corpus with them
/// 821 into 820 folds with the largest margin of the pairs that also pass the domino law
/// (`[0.652, 0.270]`, 1308 blocks lost below; scratch/s6b-domino-all-pattern-1.summary.txt).
fn gated_pair() -> domino::Pair {
    pair(821, 820, bevy::math::Vec2::Y)
}

fn print_domino(tag: &str, d: &domino::Domino) {
    println!(
        "{tag} a={} b={} dir=({:+.0}, {:+.0}) removed={} hinges={} b_hinges={} released={:?} contact_step={:?} contact_y={:?} lost={} lost_below={} b_gravity_breaks={} b_impact_breaks={} b_resting_max={} a_body_breaks={} a_bodies={} a_largest_share={:.3} a_parts={:.3?} falling={} fold={:.3?} steps={} whole_max_ms={:.1} laws={}",
        d.a,
        d.b,
        d.dir.x,
        d.dir.y,
        d.removed,
        d.hinges,
        d.b_hinges,
        d.released,
        d.contact_step,
        d.contact_y,
        d.lost,
        d.lost_below,
        d.b_gravity_breaks,
        d.b_impact_breaks,
        d.b_resting_max,
        d.a_body_breaks,
        d.a_bodies,
        d.a_largest_share,
        d.a_parts,
        d.falling,
        &d.fold[..d.fold.len().min(6)],
        d.steps,
        d.whole_max_ms,
        d.laws.len()
    );
}

/// S5c domino: 821 toppled into 820 makes 820 lose static blocks below the contact, and folds
/// (S5d); the watch and end laws hold.
#[test]
fn domino_topples_neighbour() {
    let d = domino::domino_scene(
        d_setup(),
        &gated_pair(),
        hinge::Undermine::Half,
        domino::DOMINO_STEPS,
    );
    print_domino("GATE domino", &d);
    assert!(
        d.laws.is_empty(),
        "{}",
        d.laws.join(
            "
"
        )
    );
}

/// The domino probe (S5c): each pair (`STRESS_DOMINO_PAIRS`, `a:b` items; default the gated pair,
/// `all` every pair of at least 25 levels with a gap under 10 m, the most blocks in reach per A)
/// undermined on half its base towards its neighbour. Env: `STRESS_DOMINO_STEPS` (default 1600),
/// `STRESS_DOMINO_WEIGHT`, `STRESS_DOMINO_FACTOR`, `STRESS_DOMINO_BAND` and `STRESS_CRUSH` (override
/// `domino.weight_share`, `domino.dynamic_factor`, `whole_body.break_band` and
/// `whole_body.crush_factor`), `STRESS_SECTION` (`section_override`).
#[test]
#[ignore = "probe: release, minutes per pair"]
fn domino_probe() {
    let steps: u64 = std::env::var("STRESS_DOMINO_STEPS")
        .map_or(domino::DOMINO_STEPS, |s| s.parse().expect("steps"));
    let spec = std::env::var("STRESS_DOMINO_PAIRS").unwrap_or("759:758".into());
    let all = domino::pairs(&d_setup(), 25);
    let chosen: Vec<domino::Pair> = if spec == "all" {
        let mut seen = std::collections::BTreeSet::new();
        all.into_iter()
            .filter(|p| p.gap_m < 10.0 && seen.insert(p.a))
            .collect()
    } else {
        spec.split(',')
            .map(|item| {
                let (a, b) = item.trim().split_once(':').expect("a:b");
                let (a, b): (usize, usize) = (a.parse().expect("a"), b.parse().expect("b"));
                all.iter()
                    .find(|p| p.a == a && p.b == b)
                    .cloned()
                    .unwrap_or_else(|| panic!("{a}:{b} is no pair within reach"))
            })
            .collect()
    };
    for pair in &chosen {
        let mut setup = d_setup();
        if let Ok(v) = std::env::var("STRESS_DOMINO_WEIGHT") {
            setup.stress.domino.weight_share = v.parse().expect("share");
        }
        if let Ok(v) = std::env::var("STRESS_DOMINO_FACTOR") {
            setup.stress.domino.dynamic_factor = v.parse().expect("factor");
        }
        if let Ok(v) = std::env::var("STRESS_DOMINO_BAND") {
            setup.stress.whole_body.break_band = v.parse().expect("band");
        }
        if let Ok(v) = std::env::var("STRESS_CRUSH") {
            setup.stress.whole_body.crush_factor = v.parse().expect("factor");
        }
        section_override(&mut setup);
        let start = std::time::Instant::now();
        let d = domino::domino_scene(setup, pair, hinge::Undermine::Half, steps);
        print_domino("PROBE domino", &d);
        println!(
            "PROBE domino wall a={} b={} gap_m={:.1} wall_s={:.1} laws={:?}",
            pair.a,
            pair.b,
            pair.gap_m,
            start.elapsed().as_secs_f64(),
            d.laws
        );
    }
}
