// Whole-body loads (S5a) and the fold on a drop (S5e): `include!`d by `model_d.rs`, so the tests
// keep their names (items only, the root's imports).

/// S5a: a t10x2x2 top lifted so its lowest block is 30 m above the ground lands as at least
/// `DROP_BODIES` bodies (its landing loads the whole body: d'Alembert's inertial loads and the
/// contact reaction); the watch and end laws hold.
#[test]
fn whole_body_high_drop() {
    let d = whole::high_drop_scene(d_setup(), 10, (2, 2), 30.0, 600);
    println!(
        "GATE whole_body_high_drop blocks={} height_m={} body_breaks={} impact_breaks={} bodies={} islands={} solves={} max_ms={:.2}",
        d.blocks,
        d.height_m,
        d.body_breaks,
        d.impact_breaks,
        d.bodies,
        d.islands,
        d.solves,
        d.max_solve_ms
    );
    assert!(
        d.laws.is_empty(),
        "{}",
        d.laws.join(
            "
"
        )
    );
}

/// S5a determinism: the high drop's record (log without entity ids, island and piece poses) is
/// equal for 1 and 3 Jolt workers, with whole-body breaks in it.
#[test]
fn whole_body_determinism() {
    let (one, breaks) = whole::high_drop_record(1, 30.0);
    let (three, _) = whole::high_drop_record(3, 30.0);
    println!(
        "GATE whole_body_determinism entries={} islands={} pieces={} body_breaks={breaks} equal={}",
        one.0.len(),
        one.1.len(),
        one.2.len(),
        one == three
    );
    assert!(
        breaks > 0,
        "GATE BROKEN: the drop broke no bond by its whole-body solve"
    );
    let first = one.0.iter().zip(&three.0).position(|(a, b)| a != b);
    assert!(
        one == three,
        "whole-body determinism: the records of 1 and 3 workers differ: log {} vs {} entries, first difference {:?}",
        one.0.len(),
        three.0.len(),
        first.map(|i| (&one.0[i], &three.0[i]))
    );
}

/// Sabotage of the determinism gate: the part lifted 1 mm higher in one run changes the record.
#[test]
fn whole_body_determinism_sees_a_higher_drop() {
    let (one, _) = whole::high_drop_record(1, 30.0);
    let (higher, _) = whole::high_drop_record(1, 30.001);
    assert!(
        one != higher,
        "sabotage stayed green: a higher drop left the record unchanged"
    );
}

/// S5a calibration probe (release): the chimney and the high drop over `limit_scale` values
/// (`STRESS_WHOLE_SCALES`, comma-separated; default 1,0.5,0.25,0.1).
#[test]
#[ignore]
fn whole_body_probe() {
    let scales: Vec<f64> = std::env::var("STRESS_WHOLE_SCALES")
        .unwrap_or_else(|_| "1,0.5,0.25,0.1".into())
        .split(',')
        .map(|x| x.trim().parse().expect("a number"))
        .collect();
    let tilt: f32 = std::env::var("STRESS_WHOLE_TILT").map_or(5.0, |t| t.parse().expect("deg"));
    for scale in scales {
        let setup = || {
            let mut setup = d_setup();
            setup.stress.whole_body.limit_scale = scale;
            if let Ok(t) = std::env::var("STRESS_WHOLE_IMPACT_S") {
                setup.stress.whole_body.impact_seconds = t.parse().expect("seconds");
            }
            setup
        };
        let scenes = std::env::var("STRESS_WHOLE_SCENES").unwrap_or_else(|_| "chimney,drop".into());
        if !scenes.contains("chimney") {
            for (floors, bays) in [(10, (2, 2)), (6, (2, 2))] {
                let d = whole::high_drop_scene(setup(), floors, bays, 30.0, 600);
                println!(
                    "PROBE whole drop scale={scale} t{floors}x{}x{} blocks={} height_m={} body_breaks={} impact_breaks={} bodies={} islands={} solves={} max_ms={:.2} laws={:?}",
                    bays.0,
                    bays.1,
                    d.blocks,
                    d.height_m,
                    d.body_breaks,
                    d.impact_breaks,
                    d.bodies,
                    d.islands,
                    d.solves,
                    d.max_solve_ms,
                    d.laws
                );
            }
            continue;
        }
        let level: u32 =
            std::env::var("STRESS_WHOLE_LEVEL").map_or(0, |l| l.parse().expect("level"));
        let c = whole::chimney_scene(setup(), 30, level, tilt, 900);
        let (lo, hi) = c
            .first_fractions
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |a, &f| {
                (a.0.min(f), a.1.max(f))
            });
        println!(
            "PROBE whole chimney scale={scale} level={level} tilt0={tilt} height_m={:.1} blocks={} first_step={:?} top_landed={:?} first_tilt={:?} first_breaks={} fraction_range=({lo:.3}, {hi:.3}) peak={:?} solves={} bodies={} laws={}",
            c.height_m,
            c.blocks,
            c.first_step,
            c.top_landed,
            c.first_tilt,
            c.first_fractions.len(),
            c.peak_fraction,
            c.solves,
            c.bodies,
            c.laws.len()
        );
        if !scenes.contains("drop") {
            continue;
        }
        for (floors, bays) in [(10, (2, 2)), (6, (2, 2))] {
            let d = whole::high_drop_scene(setup(), floors, bays, 30.0, 600);
            println!(
                "PROBE whole drop scale={scale} t{floors}x{}x{} blocks={} height_m={} body_breaks={} impact_breaks={} bodies={} islands={} solves={} max_ms={:.2} laws={:?}",
                bays.0,
                bays.1,
                d.blocks,
                d.height_m,
                d.body_breaks,
                d.impact_breaks,
                d.bodies,
                d.islands,
                d.solves,
                d.max_solve_ms,
                d.laws
            );
        }
    }
}

/// `STRESS_SECTION` (`off`, `hump`) overrides `whole_body.section` in the probes.
fn section_override(setup: &mut game::config::GameSetup) {
    if let Ok(v) = std::env::var("STRESS_SECTION") {
        setup.stress.whole_body.section = match v.as_str() {
            "off" => stress::SectionRule::Off,
            "hump" => stress::SectionRule::Hump,
            other => panic!("STRESS_SECTION {other}: off or hump"),
        };
    }
}

/// S5e fold on a drop: t20x2x2 severed at its ground floor, turned 80 degrees and dropped 30 m
/// onto its lower edge folds (`fold::FOLD_LAW`: two island bodies with 15% or more of its blocks
/// each) and does not turn to dust (`fold::DUST_LAW`); the watch and end laws hold. Until S6b the
/// member was t20x1x1, which with pattern-library pieces under the drop folds into parts of 0.214
/// and 0.153 but leaves 0.63 of its blocks as dust; t20x2x2 at 75 degrees then passed both laws
/// (scratch/s6b-fold-pattern-1.log). With pieces of 4-6 cells that drop folds into one large part
/// (0.573, 0.146). Of t20x2x2 at 30 m and 60-90 degrees, at 20-40 m and 75 degrees, and t16x2x2,
/// t24x2x2 and t20x3x2 at 30 m and 75 degrees, three pass both laws: 80 degrees at 30 m (0.640,
/// 0.205), 75 degrees at 20 m and at 25 m.
#[test]
fn fold_tilted_drop() {
    let mut d = fold::tilted_drop_scene(d_setup(), 20, (2, 2), 30.0, 80.0, 600);
    print_fold("GATE", "t20x2x2", &d);
    let mut dust = Laws::default();
    fold::check_dust(&mut dust, "t20x2x2 dropped 30 m at 80 deg", &d.parts);
    d.laws.extend(dust.0);
    assert!(d.laws.is_empty(), "{:#?}", d.laws);
}

fn print_fold(tag: &str, what: &str, d: &fold::TiltedDrop) {
    println!(
        "{tag} fold {what} blocks={} height_m={} tilt_deg={} body_breaks={} bodies={} parts={:.3?} solves={} max_ms={:.1} laws={}",
        d.blocks,
        d.height_m,
        d.tilt_deg,
        d.body_breaks,
        d.bodies,
        &d.parts[..d.parts.len().min(6)],
        d.solves,
        d.max_solve_ms,
        d.laws.len()
    );
}

/// S5d fold probe: the tilted drop over `STRESS_FOLD_MEMBERS` (`floors:bx:bz:height:tilt` items,
/// comma-separated; default t20x1x1, t10x2x2, t30x1x1, t20x2x2). Env: `STRESS_CRUSH`
/// and `STRESS_DOMINO_BAND` override `whole_body.crush_factor` and `whole_body.break_band`,
/// `STRESS_SECTION` `whole_body.section`.
#[test]
#[ignore = "probe: release"]
fn fold_probe() {
    let spec = std::env::var("STRESS_FOLD_MEMBERS")
        .unwrap_or("20:1:1:30:30,10:2:2:30:30,30:1:1:30:20,20:2:2:30:30".into());
    for item in spec.split(',') {
        let f: Vec<f32> = item
            .split(':')
            .map(|x| x.trim().parse().expect("a number"))
            .collect();
        let (floors, bays) = (f[0] as u32, (f[1] as u32, f[2] as u32));
        let mut setup = d_setup();
        if let Ok(v) = std::env::var("STRESS_CRUSH") {
            setup.stress.whole_body.crush_factor = v.parse().expect("factor");
        }
        if let Ok(v) = std::env::var("STRESS_DOMINO_BAND") {
            setup.stress.whole_body.break_band = v.parse().expect("band");
        }
        section_override(&mut setup);
        let d = fold::tilted_drop_scene(setup, floors, bays, f[3], f[4], 600);
        print_fold("PROBE", &format!("t{floors}x{}x{}", bays.0, bays.1), &d);
        for l in &d.laws {
            println!("PROBE fold law {l}");
        }
    }
}
