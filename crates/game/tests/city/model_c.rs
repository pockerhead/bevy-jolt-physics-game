//! Model C gates (TASK-024), headless, through the real `build_app` with the city compounds on and
//! the deterministic start (`common::model_c::city_app`):
//! - G1 intact city (seeds 42, 1, 2): every landed building is one static compound root with its
//!   oracle block count, one sentinel, a native body; no dynamic body; native bodies are the fixed
//!   bodies plus the buildings; no plugin failure message; no incomplete step. The step and update
//!   costs of the intact city are printed (`GATE intact ...`).
//! - G1b reload: despawning the city leaves only the fixed bodies, settled; respawning it, then
//!   `reload_city` (both halves at once), bring back a city that passes G1, settled.
//!
//! Each gate is a `check_*` in `tests/model_c_gates/mod.rs`; `tests/city/model_c_sabotage.rs` shows each
//! law red. City-on apps run one at a time (`city_lock`): each holds ~0.5 M compound children and
//! about 1 GB.
//!
//! Run: `cargo test -p game --release --test city model_c:: -- --nocapture`, extract `grep -o "GATE .*"`.

use crate::common;
use crate::model_c_gates;

use bevy::math::Vec3Swizzles;
use common::model_c::{city_app, city_lock, run_until_compounds};
use common::{c_setup, oracle, shipped_setup};
use game::city::CityProgress;
use game::destruction::{despawn_city, reload_city, respawn_city};
use game::proving_ground::config::FIXED_BODIES;
use model_c_gates::{check_intact_city, check_ownership, costs};

fn intact(seed: u64) {
    let _lock = city_lock();
    let mut setup = c_setup();
    setup.seed = seed;
    let (_, structures) = oracle(&setup);
    let mut app = city_app(setup, 1);
    let updates = run_until_compounds(&mut app);
    let [s50, s95, u50, u95] = costs(&mut app, 64);
    let report =
        check_intact_city(&mut app, &structures).unwrap_or_else(|e| panic!("seed {seed}:\n{e}"));
    println!(
        "GATE intact seed={seed} profile={} roots={} blocks={} bodies={} compound_updates={updates} \
         step_p50={s50:.3} step_p95={s95:.3} update_p50={u50:.2} update_p95={u95:.2} (ms)",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        report.roots,
        report.blocks,
        report.bodies,
    );
}

#[test]
fn g1_intact_city_seed_42() {
    intact(42);
}

#[test]
fn g1_intact_city_seed_1() {
    intact(1);
}

#[test]
fn g1_intact_city_seed_2() {
    intact(2);
}

/// Updates until the respawned city's structures are terminal and its compounds done.
pub fn run_respawned(app: &mut bevy::prelude::App) {
    let start = std::time::Instant::now();
    while !app.world().resource::<CityProgress>().structures_terminal() {
        app.update();
        assert!(start.elapsed().as_secs() < 600, "GATE BROKEN: structures");
    }
    run_until_compounds(app);
}

#[test]
fn g1b_reload_leaves_no_orphans() {
    let _lock = city_lock();
    let setup = c_setup();
    let (_, structures) = oracle(&setup);
    let mut app = city_app(setup, 1);
    run_until_compounds(&mut app);
    check_intact_city(&mut app, &structures).unwrap_or_else(|e| panic!("before reload:\n{e}"));
    despawn_city(app.world_mut());
    app.update();
    app.update();
    check_ownership(&mut app, FIXED_BODIES as usize)
        .unwrap_or_else(|e| panic!("city despawned:\n{e}"));
    respawn_city(app.world_mut());
    run_respawned(&mut app);
    app.update();
    check_intact_city(&mut app, &structures).unwrap_or_else(|e| panic!("after respawn:\n{e}"));
    check_ownership(&mut app, FIXED_BODIES as usize + structures.len())
        .unwrap_or_else(|e| panic!("after respawn:\n{e}"));
    // The composed reload.
    reload_city(app.world_mut());
    run_respawned(&mut app);
    app.update();
    check_intact_city(&mut app, &structures).unwrap_or_else(|e| panic!("after reload:\n{e}"));
    check_ownership(&mut app, FIXED_BODIES as usize + structures.len())
        .unwrap_or_else(|e| panic!("after reload:\n{e}"));
}

// ---- perf site ----------------------------------------------------------------------------------

/// Footprint circles (world x/z center, radius) of the city buildings of `setup`'s seed.
fn footprints(setup: &game::config::GameSetup) -> Vec<(bevy::math::Vec2, f32)> {
    oracle(setup)
        .1
        .iter()
        .map(|s| (s.frame().translation.xz(), model_c_gates::island::reach(s)))
        .collect()
}

/// Footprint circles of what the perf run drops at `site`: every box of the batch and the
/// proving-ground building at `site + building.offset`.
fn perf_drops(
    setup: &game::config::GameSetup,
    site: bevy::math::Vec2,
) -> Vec<(bevy::math::Vec2, f32)> {
    use game::proving_ground::config::BuildingSource;
    let pg = &setup.proving_ground;
    let half = 0.5 * pg.boxes.size * 3f32.sqrt();
    let mut out: Vec<(bevy::math::Vec2, f32)> =
        game::proving_ground::box_layout(&pg.boxes, site, setup.session.perf.physics_boxes)
            .iter()
            .map(|t| (t.translation.xz(), half))
            .collect();
    let BuildingSource::Tower { floors, bays, .. } = pg.building.source else {
        panic!("GATE BROKEN: the perf site check needs a Tower building source");
    };
    let center = site + bevy::math::Vec2::new(pg.building.offset.0, pg.building.offset.1);
    let s = common::model_c::tower(setup, floors, bays, center);
    out.push((center, model_c_gates::island::reach(&s)));
    out
}

fn overlaps(a: &[(bevy::math::Vec2, f32)], b: &[(bevy::math::Vec2, f32)]) -> usize {
    a.iter()
        .filter(|(p, r)| b.iter().any(|(q, s)| p.distance(*q) < r + s))
        .count()
}

/// The perf run's box batch and proving-ground building land clear of every city building of the
/// session seed (`session.perf.site`).
#[test]
fn perf_site_is_clear_of_the_city() {
    let setup = c_setup();
    let site = bevy::math::Vec2::new(setup.session.perf.site.0, setup.session.perf.site.1);
    let n = overlaps(&perf_drops(&setup, site), &footprints(&setup));
    assert_eq!(
        n, 0,
        "seed {}: {n} perf drops inside city footprints at {site}",
        setup.seed
    );
    println!("GATE perf_site seed={} site={site} clear", setup.seed);
}

/// Scans sites every 10 m for the one nearest the origin whose drops are clear of the city.
#[test]
#[ignore]
fn probe_perf_site() {
    let setup = c_setup();
    let city = footprints(&setup);
    let half = setup.city.ground_size() / 2.0 - 60.0;
    let mut sites: Vec<bevy::math::Vec2> = (-70..=70)
        .flat_map(|i| {
            (-70..=70).map(move |j| bevy::math::Vec2::new(10.0 * i as f32, 10.0 * j as f32))
        })
        .filter(|p| p.x.abs() < half && p.y.abs() < half)
        .collect();
    sites.sort_by(|a, b| a.length().total_cmp(&b.length()));
    let site = sites
        .into_iter()
        .find(|&p| overlaps(&perf_drops(&setup, p), &city) == 0);
    println!("PROBE perf_site seed={} site={site:?}", setup.seed);
}

/// F9 / `reload_city` under model D after a real collapse: every level-0 column of tower 759 is
/// demolished, the collapse runs, then the city reloads. Afterwards: no fragment piece, piece
/// destination or island is left, the native bodies are the fixed ones plus one root per building
/// (no rubble root, no stray body), the city is intact, and a new hit on the reloaded tower breaks.
#[test]
fn g1d_model_d_reload_after_collapse() {
    use bevy::prelude::*;
    use game::destruction::DamageHit;
    use game::destruction::stress::{FragmentBody, FragmentDestination};
    use game::destruction::{DestructibleStructure, IslandRoot};
    use structure::BlockKind;
    let _lock = city_lock();
    let mut setup = shipped_setup();
    setup.destruction.model = game::destruction::DestructionModel::D;
    let (_, structures) = oracle(&setup);
    let target = &structures[759];
    let mut app = city_app(setup, 1);
    run_until_compounds(&mut app);
    let hit_all = |app: &mut App, s: &structure::Structure| {
        for b in s
            .blocks()
            .iter()
            .filter(|b| b.kind == BlockKind::Column && b.level == 0)
        {
            app.world_mut().write_message(DamageHit {
                center: s.frame().to_world(b.center),
                direction: Vec3::Y,
                radius: Some(0.05),
            });
        }
    };
    let leftovers = |app: &mut App| {
        let w = app.world_mut();
        (
            w.query::<&FragmentBody>().iter(w).count(),
            w.query::<&FragmentDestination>().iter(w).count(),
            w.query::<&IslandRoot>().iter(w).count(),
        )
    };
    hit_all(&mut app, target);
    for _ in 0..400 {
        app.update();
    }
    let during = leftovers(&mut app);
    assert!(
        during.0 + during.2 > 0,
        "GATE BROKEN: the collapse left no pieces or islands to clean up: {during:?}"
    );
    reload_city(app.world_mut());
    run_respawned(&mut app);
    app.update();
    app.update();
    let after = leftovers(&mut app);
    assert_eq!(
        after,
        (0, 0, 0),
        "RESET_LAW: pieces, destinations, islands left: {after:?}"
    );
    check_ownership(&mut app, FIXED_BODIES as usize + structures.len())
        .unwrap_or_else(|e| panic!("RESET_LAW after reload:\n{e}"));
    check_intact_city(&mut app, &structures).unwrap_or_else(|e| panic!("RESET_LAW intact:\n{e}"));
    // The reloaded tower breaks again.
    let roots: Vec<Entity> = {
        let w = app.world_mut();
        w.query::<(Entity, &DestructibleStructure)>()
            .iter(w)
            .map(|(e, _)| e)
            .collect()
    };
    assert!(!roots.is_empty(), "GATE BROKEN: no building after reload");
    hit_all(&mut app, target);
    for _ in 0..200 {
        app.update();
    }
    let again = leftovers(&mut app);
    assert!(
        again.0 + again.2 > 0,
        "RESET_LAW: demolishing the reloaded tower's ground floor left no piece or island: {again:?}"
    );
}

/// Root despawn and F9 under model D while a hinge is live: tower 759 undermined on half of its
/// base until its falling part hangs on a hinge, then its root is despawned; tower 756 likewise,
/// then the city reloads. After each: the hinge joints and anchors seen live are gone, and no
/// joint is left that a live building's model D state does not own. After the reload: no model D
/// state, every gravity lane free, the native bodies are the fixed ones plus one root per
/// building, settled, and the city is intact. Sabotage (hand mutation): dropping the hinges from
/// `BuildingStress::owned` leaves 759's joint and anchor and the gate goes red.
#[test]
fn g1d_model_d_hinge_despawn_and_reload() {
    use bevy::prelude::*;
    use common::model_d::demolish;
    use game::city::BuildingIndex;
    use game::destruction::stress::{BuildingStress, GravityLanes};
    use oxijolt_bevy::HingeJoint;
    use structure::BlockKind;
    let _lock = city_lock();
    let mut setup = shipped_setup();
    setup.destruction.model = game::destruction::DestructionModel::D;
    let (_, structures) = oracle(&setup);
    let mut app = city_app(setup, 1);
    run_until_compounds(&mut app);
    // Every level-0 column on the local +x half of the footprint (the centre row included).
    let undermine_half = |app: &mut App, s: &structure::Structure| {
        let out = s.frame().rotation * Vec3::X;
        for b in s
            .blocks()
            .iter()
            .filter(|b| b.kind == BlockKind::Column && b.level == 0 && b.center.x >= -0.5)
        {
            demolish(app, s.frame().to_world(b.center), out, 0.05);
        }
    };
    // Updates until the root has a live hinge; its joints and anchors, and whether a gravity slice
    // or whole-body solve was in flight then.
    let until_hinged = |app: &mut App, root: Entity| {
        for _ in 0..1920 {
            app.update();
            if let Some(s) = app.world().get::<BuildingStress>(root)
                && !s.hinges.is_empty()
            {
                let owned: Vec<Entity> = s
                    .hinges
                    .values()
                    .flat_map(|h| [h.joint, h.anchor])
                    .collect();
                return (owned, s.gravity.busy(), s.whole.len());
            }
        }
        panic!("GATE BROKEN: no hinge formed on {root:?}");
    };
    // Joints no live model D state owns.
    let stray_joints = |app: &mut App| {
        let w = app.world_mut();
        let owned: std::collections::BTreeSet<Entity> = w
            .query::<&BuildingStress>()
            .iter(w)
            .flat_map(|s| s.hinges.values().map(|h| h.joint).collect::<Vec<_>>())
            .collect();
        w.query_filtered::<Entity, With<HingeJoint>>()
            .iter(w)
            .filter(|e| !owned.contains(e))
            .count()
    };
    let mut reports = Vec::new();
    for (index, reload) in [(759usize, false), (756, true)] {
        let root = app.world().resource::<BuildingIndex>().0[index];
        undermine_half(&mut app, &structures[index]);
        let (hinge, slice, whole) = until_hinged(&mut app, root);
        if reload {
            reload_city(app.world_mut());
            run_respawned(&mut app);
        } else {
            app.world_mut().despawn(root);
        }
        app.update();
        app.update();
        let left: Vec<Entity> = hinge
            .iter()
            .copied()
            .filter(|&e| app.world().get_entity(e).is_ok())
            .collect();
        assert!(
            left.is_empty(),
            "HINGE_RESET_LAW: {index} ({}): hinge joints or anchors left: {left:?} of {hinge:?}",
            if reload { "reload" } else { "root despawn" }
        );
        let stray = stray_joints(&mut app);
        assert_eq!(
            stray, 0,
            "HINGE_RESET_LAW: {index}: {stray} joints no building owns"
        );
        reports.push(format!(
            "{index}:{}:hinge_entities={} slice_in_flight={slice} whole_solves={whole}",
            if reload { "reload" } else { "despawn" },
            hinge.len()
        ));
    }
    let states = {
        let w = app.world_mut();
        w.query::<&BuildingStress>().iter(w).count()
    };
    assert_eq!(
        states, 0,
        "HINGE_RESET_LAW: {states} model D states after the reload"
    );
    let lanes = app.world().resource::<GravityLanes>().0.clone();
    assert!(
        lanes.iter().all(|&l| l == 0),
        "HINGE_RESET_LAW: gravity lanes still booked after the reload: {lanes:?}"
    );
    check_ownership(&mut app, FIXED_BODIES as usize + structures.len())
        .unwrap_or_else(|e| panic!("HINGE_RESET_LAW after reload:\n{e}"));
    check_intact_city(&mut app, &structures)
        .unwrap_or_else(|e| panic!("HINGE_RESET_LAW intact:\n{e}"));
    println!("GATE hinge_reset {}", reports.join(" "));
}
