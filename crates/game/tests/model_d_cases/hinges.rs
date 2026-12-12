// Hinges (S5b) and the hinge frame regression (S5e): `include!`d by `model_d.rs`, so the tests keep
// their names (items only, the root's imports).

/// Aimed collapse (S5b, `model_d_gates::hinge`): t30x2x2 undermined on its +x and on its -x column
/// row, seed-42 759 on the +x half of its base and 756 on the -x half, with the shipped lifetime:
/// the upper half of each falls towards the undermined side (travel >= 0.05 of the height, within
/// 45 degrees), with the watch and end laws, and travels at least `MERGE_KEEP` of what it travels
/// with the rest merge off (`MERGE_LAW`).
#[test]
fn hinge_azimuth() {
    use hinge::{Member, Undermine};
    let corpus = [
        (
            Member::Tower {
                floors: 30,
                bays: (2, 2),
            },
            Undermine::Row,
            1.0,
        ),
        (
            Member::Tower {
                floors: 30,
                bays: (2, 2),
            },
            Undermine::Row,
            -1.0,
        ),
        (Member::City(759), Undermine::Half, 1.0),
        (Member::City(756), Undermine::Half, -1.0),
    ];
    let mut laws = Vec::new();
    for (member, how, sign) in &corpus {
        let a = hinge::aim_scene(d_setup(), member, *how, *sign, hinge::AIM_STEPS);
        let off = hinge::aim_scene_merge_off(d_setup(), member, *how, *sign, hinge::AIM_STEPS);
        println!(
            "GATE hinge_azimuth member={} how={:?} sign={:+} travel=({:.2}, {:.2}) azimuth_deg={:.1} target_share={:.3} hinges={} islands={} merge_off_travel=({:.2}, {:.2})",
            a.member,
            a.how,
            a.sign,
            a.travel.x,
            a.travel.y,
            a.azimuth_deg,
            a.target_share,
            a.hinges,
            a.islands,
            off.travel.x,
            off.travel.y
        );
        laws.extend(hinge::check_merge(&a, &off));
        laws.extend(a.laws);
        laws.extend(off.laws);
    }
    assert!(laws.is_empty(), "{}", laws.join("\n"));
}

/// S5b determinism: the aimed collapse of t30x2x2 (its hinge formed and gone) has the same record
/// for 1 and 6 Jolt workers (the shipped count).
#[test]
fn hinge_determinism() {
    let (one, hinges) = hinge::aim_record(1, hinge::RECORD_START);
    let (six, _) = hinge::aim_record(6, hinge::RECORD_START);
    println!(
        "GATE hinge_determinism entries={} islands={} pieces={} hinges={hinges} equal={}",
        one.0.len(),
        one.1.len(),
        one.2.len(),
        one == six
    );
    assert!(
        hinges > 0,
        "GATE BROKEN: the aimed collapse formed no hinge"
    );
    let first = one.0.iter().zip(&six.0).position(|(a, b)| a != b);
    assert!(
        one == six,
        "hinge determinism: the records of 1 and 6 workers differ: log {} vs {} entries, first difference {:?}",
        one.0.len(),
        six.0.len(),
        first.map(|i| (&one.0[i], &six.0[i]))
    );
}

/// Sabotage of the hinge determinism gate: the undermine one step later changes the record.
#[test]
fn hinge_determinism_sees_a_later_undermine() {
    let (one, _) = hinge::aim_record(1, hinge::RECORD_START);
    let (later, _) = hinge::aim_record(1, hinge::RECORD_START + 1);
    assert!(
        one != later,
        "sabotage stayed green: a later undermine left the record unchanged"
    );
}

/// The aimed-collapse probe (S5b): each member undermined on each side, the upper half's travel,
/// azimuth and target share. Env: `STRESS_AIM_MEMBERS` (default `t30x2x2,s42b759:half,s42b756:half`;
/// a member is `<name>[:row|:half]`, how much of the base is undermined),
/// `STRESS_AIM_SIGNS` (default `1,-1`), `STRESS_AIM_STEPS` (default 960),
/// `STRESS_AIM_DEMOLITION_SPEED` (overrides `demolition_speed`, m/s), `STRESS_AIM_RELEASE_WEIGHTS`
/// (overrides `hinge.release_force_weights`).
#[test]
#[ignore = "probe: release, minutes"]
fn hinge_probe() {
    let members =
        std::env::var("STRESS_AIM_MEMBERS").unwrap_or("t30x2x2,s42b759:half,s42b756:half".into());
    let signs = std::env::var("STRESS_AIM_SIGNS").unwrap_or("1,-1".into());
    let steps: u64 = std::env::var("STRESS_AIM_STEPS").map_or(960, |s| s.parse().expect("steps"));
    if std::env::var("STRESS_AIM_LIST").is_ok() {
        let (_, city) = common::oracle(&d_setup());
        for (i, s) in city.iter().enumerate() {
            let top = s.blocks().iter().map(|b| b.level).max().unwrap_or(0);
            if top < 24 {
                continue;
            }
            let rows = |f: &dyn Fn(bevy::math::Vec3) -> f32| {
                let mut v: Vec<i32> = s
                    .blocks()
                    .iter()
                    .filter(|b| b.level == 0 && b.kind == structure::BlockKind::Column)
                    .map(|b| f(b.center).round() as i32)
                    .collect();
                v.sort_unstable();
                v.dedup();
                v
            };
            println!(
                "PROBE aim list building={i} levels={} blocks={} x_rows={:?} z_rows={:?}",
                top + 1,
                s.blocks().len(),
                rows(&|c| c.x),
                rows(&|c| c.z)
            );
        }
        return;
    }
    for name in members.split(',') {
        let (name, how) = name.trim().split_once(':').unwrap_or((name.trim(), "row"));
        let (member, how) = (hinge::Member::parse(name), hinge::Undermine::parse(how));
        for sign in signs.split(',') {
            let sign: f32 = sign.trim().parse().expect("a sign");
            let start = std::time::Instant::now();
            let mut setup = d_setup();
            if std::env::var("STRESS_AIM_REST_OFF").is_ok() {
                setup = common::model_c::rest_off(setup);
            }
            if let Ok(v) = std::env::var("STRESS_AIM_DEMOLITION_SPEED") {
                setup.stress.demolition_speed = v.parse().expect("m/s");
            }
            if let Ok(v) = std::env::var("STRESS_AIM_RELEASE_WEIGHTS") {
                setup.stress.hinge.release_force_weights = v.parse().expect("weights");
            }
            let a = hinge::aim_scene(setup, &member, how, sign, steps);
            println!(
                "PROBE aim member={} how={:?} sign={:+} height_m={:.1} removed={} travel=({:.2}, {:.2}) azimuth_deg={:.1} target_share={:.3} moved_share={:.3} islands={} hinges={} steps={} whole_solves={} whole_max_ms={:.1} wall_s={:.1} laws={:?}",
                a.member,
                a.how,
                a.sign,
                a.height_m,
                a.removed,
                a.travel.x,
                a.travel.y,
                a.azimuth_deg,
                a.target_share,
                a.moved_share,
                a.islands,
                a.hinges,
                a.steps,
                a.whole_solves,
                a.whole_max_ms,
                start.elapsed().as_secs_f64(),
                a.laws
            );
        }
    }
}

/// The hinged chimney probe (S5b): t30x1x1 undermined on its +x row overturns on its hinge; where
/// and when its first whole-body break comes (the chimney law of `whole`). Env:
/// `STRESS_CHIMNEY_STEPS` (default 900).
#[test]
#[ignore = "probe: release"]
fn hinged_chimney_probe() {
    let steps: u64 =
        std::env::var("STRESS_CHIMNEY_STEPS").map_or(900, |s| s.parse().expect("steps"));
    let c = hinge::hinged_chimney_scene(d_setup(), 30, steps);
    let (lo, hi) = c
        .first_fractions
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |a, &f| {
            (a.0.min(f), a.1.max(f))
        });
    println!(
        "PROBE hinged chimney height_m={:.1} blocks={} formed={:?} released={:?} first_step={:?} first_tilt={:?} first_breaks={} fraction_range=({lo:.3}, {hi:.3}) top_landed={:?} peak={:?} solves={} laws={:?}",
        c.height_m,
        c.blocks,
        c.formed,
        c.released,
        c.first_step,
        c.first_tilt,
        c.first_fractions.len(),
        c.top_landed,
        c.peak_fraction,
        c.solves,
        c.laws
    );
    for (what, levels) in [("first", &c.levels), ("hinged", &c.hinged_levels)] {
        if let Some((tilt, l)) = levels {
            let l: Vec<String> = l.iter().map(|r| format!("{r:.2}")).collect();
            println!(
                "PROBE hinged chimney levels {what} tilt={tilt:.1} {}",
                l.join(" ")
            );
        }
    }
}

/// S5e regression of the hinge frame: in the seed-42 domino 623 into 622 (S5d corpus) a part of
/// 622 overturned under 623 and its hinge, turned in `f32` by 622's frame, missed the plugin's unit
/// rule (`JointCreationFailed`). That scene no longer makes that plan (the S5e loads change how 622
/// breaks), so the gate builds the joint itself: the plan's lean of that run in 622's frame, a
/// `HingeJoint` from `hinge::world_frame` between a static anchor and a dynamic body, run through
/// the plugin: no failure message, and the body hangs on the joint.
#[test]
fn hinge_frame_joint() {
    use bevy::prelude::{Transform, Vec3};
    use game::destruction::stress::hinge::{HingePlan, world_frame};
    use oxijolt_bevy::oxijolt::{HingeConstraintSettings, RVec3, Real, Vec3 as JoltVec3};
    use oxijolt_bevy::{Collider, HingeJoint, RigidBody};
    let setup = d_setup();
    let (_, city) = common::oracle(&setup);
    let frame = *city[622].frame();
    let lean = Vec3::new(0.005_924_666_8, 0.0, -0.999_982_4);
    let plan = HingePlan {
        // That run's hinge point, raised 30 m off the ground (the frame's axes do not depend on it).
        point: Vec3::new(-7.683_918, 30.0, 10.968_311),
        axis: Vec3::Y.cross(lean).normalize(),
        lean,
        lever: 2.0,
        edge: Vec::new(),
    };
    let turned = frame.rotation * plan.axis;
    assert!(
        (turned.dot(turned) - 1.0).abs() > 5.0e-7,
        "GATE broken: 622's frame turns the witness axis to a unit vector in f32"
    );
    let world = world_frame(&frame, &plan).expect("a frame");
    let mut app = open_d(setup, 1);
    let anchor = app
        .world_mut()
        .spawn((
            RigidBody::Static,
            Collider::sphere(0.25).expect("sphere"),
            Transform::from_translation(world.point - Vec3::Y * 20.0),
        ))
        .id();
    // The body hangs 2 m off the hinge axis, along the lean.
    let start = world.point + frame.rotation * lean * 2.0;
    let body = app
        .world_mut()
        .spawn((
            RigidBody::Dynamic,
            Collider::cuboid(Vec3::splat(0.5)).expect("cuboid"),
            Transform::from_translation(start),
        ))
        .id();
    let jolt = |v: Vec3| JoltVec3::new(v.x, v.y, v.z);
    let p = world.point;
    app.world_mut().spawn(HingeJoint::new(
        anchor,
        body,
        HingeConstraintSettings::new(
            RVec3::new(p.x as Real, p.y as Real, p.z as Real),
            jolt(world.axis),
            jolt(world.normal),
        ),
    ));
    for _ in 0..64 {
        app.update();
    }
    let f = common::model_c::failures(&app);
    assert!(f.is_empty(), "{f:#?}");
    let end = app
        .world()
        .get::<Transform>(body)
        .expect("body")
        .translation;
    let radius = end.distance(world.point);
    println!(
        "GATE hinge_frame_joint axis_err={:e} turned_err={:e} radius={radius:.3} drop={:.3}",
        world.axis.dot(world.axis) - 1.0,
        turned.dot(turned) - 1.0,
        start.y - end.y
    );
    assert!(
        (radius - 2.0).abs() < 0.05 && start.y - end.y > 0.5,
        "the body swings on the hinge 2 m off its axis: radius {radius}, drop {}",
        start.y - end.y
    );
}
