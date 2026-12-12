//! The hero passes through a building compound and ploughs it: its character filter leaves
//! `BUILDING` out, and `plough_stand_in` hits the blocks it overlaps (`DirectHit`, model D).

use super::{Blows, Kicks, Verdict, drive, hero_app, place, resting_y, stand, stand_in, walk};
use crate::TOWER_SITE;
use crate::common::model_c::{log, spawn_tower, tower};
use crate::common::model_d::{d_setup, wait_precompute};
use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;
use game::config::GameSetup;
use game::destruction::LogEntry;
use game::destruction::islands::IslandRoot;
use oxijolt_bevy::PhysicsInterpolation;
use std::sync::Arc;
use std::time::Duration;
use structure::BlockKind;

/// Ticks the hero walks at and through the tower (commanded 24 m at the shipped 6 m/s).
const PLOUGH_TICKS: usize = 256;
/// Distance of the hero's start from the ground-floor face, m.
const RUN_UP: f32 = 4.0;

/// What the plough did.
#[derive(Debug)]
pub struct PloughOutcome {
    /// `DirectHit`s of the hero.
    pub blows: usize,
    /// Largest |x - open-loop x| over the walk, m.
    pub off_path: f32,
    /// First walk tick whose capsule is wholly past the far face.
    pub cross_tick: Option<usize>,
    /// Ticks an unhindered walk takes to that point.
    pub unhindered: f32,
    pub bonds_broken: usize,
    pub separations: usize,
    pub islands_at_end: usize,
    pub kick_near: usize,
    pub kick_fastest: f32,
    pub kick_gain: f32,
    pub other_pieces: usize,
    pub other_fastest: f32,
    pub other_gain: f32,
}

/// A t3x1x1 tower at `TOWER_SITE`; the hero starts `RUN_UP` m before its ground-floor -X face on
/// the line of its -Z level-0 columns and walks +X through it for `PLOUGH_TICKS`. With `frame`
/// the run is the windowed game's: the hero carries `PhysicsInterpolation` (as `look.rs` dresses
/// it) and each update advances the clock by `frame`, so updates run 0, 1 or 2 fixed ticks and
/// the eased pose is written and restored around them.
pub fn plough_scene(setup: GameSetup, frame: Option<Duration>) -> PloughOutcome {
    let s = tower(&setup, 3, (1, 1), TOWER_SITE);
    let (mut app, hero) = hero_app(setup, 1);
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    wait_precompute(&mut app, root);
    let ground_floor: Vec<_> = s.blocks().iter().filter(|b| b.level == 0).collect();
    let near = ground_floor
        .iter()
        .map(|b| s.frame().to_world(b.min()).x)
        .fold(f32::INFINITY, f32::min);
    let far = ground_floor
        .iter()
        .map(|b| s.frame().to_world(b.center + b.half_extents).x)
        .fold(f32::NEG_INFINITY, f32::max);
    let line = ground_floor
        .iter()
        .filter(|b| b.kind == BlockKind::Column)
        .map(|b| s.frame().to_world(b.center).z)
        .fold(f32::INFINITY, f32::min);
    if let Some(frame) = frame {
        app.world_mut()
            .entity_mut(hero)
            .insert(PhysicsInterpolation);
        app.insert_resource(TimeUpdateStrategy::ManualDuration(frame));
    }
    let rest = resting_y(&app);
    let start = Vec3::new(near - RUN_UP, rest, line);
    place(&mut app, hero, start);
    stand(&mut app);
    let x0 = app
        .world()
        .get::<Transform>(hero)
        .expect("pose")
        .translation
        .x;
    let log_from = log(&app).len();
    let cfg = stand_in(&app);
    let step = cfg.speed * super::dt(&app);
    let (track, _) = drive(&mut app, PLOUGH_TICKS, walk(Vec2::X));
    super::check_quiet(&app, "plough");
    let off_path = track
        .iter()
        .enumerate()
        .map(|(i, h)| (h.at.x - (x0 + step * (i + 1) as f32)).abs())
        .fold(0.0, f32::max);
    let cross_tick = track.iter().position(|h| h.at.x - cfg.radius > far);
    let entries = &log(&app)[log_from..];
    let bonds_broken = entries
        .iter()
        .filter(|e| matches!(e, LogEntry::BondBroken { .. }))
        .count();
    let separations = entries
        .iter()
        .filter(|e| matches!(e, LogEntry::Separated { .. }))
        .count();
    let islands_at_end = {
        let world = app.world_mut();
        world.query::<&IslandRoot>().iter(world).count()
    };
    let kicks = app.world().resource::<Kicks>();
    PloughOutcome {
        blows: app.world().resource::<Blows>().0,
        off_path,
        cross_tick,
        unhindered: (far + cfg.radius - x0) / step,
        bonds_broken,
        separations,
        islands_at_end,
        kick_near: kicks.near,
        kick_fastest: kicks.fastest,
        kick_gain: kicks.gain,
        other_pieces: kicks.far,
        other_fastest: kicks.far_fastest,
        other_gain: kicks.far_gain,
    }
}

/// A t3x1x1 tower; the hero walks through its ground floor along a column line. "light" (plough
/// mass 1 kg, no bond breaks): the hero hits blocks and follows the open-loop path within 0.01 m
/// on every tick (nothing stops it). "shipped" (the shipped plough mass): it hits blocks and is
/// wholly past the far face within twice the unhindered time; the islands it made and the kick of
/// pieces born next to it are printed. "shipped 60 Hz / 144 Hz interpolated": the windowed game's
/// hero (`PhysicsInterpolation`) on a 60 Hz and a 144 Hz frame clock: it hits blocks and breaks
/// bonds. Picked on the shipped `proving_ground.ron` and `stress.ron`. Sabotages: `HERO_COLLIDES`
/// with `BUILDING` (light red: stopped at the face); the plough's layers `[STATIC]` (every member
/// red: no hits).
#[test]
fn hero_ploughs_through_a_building_compound() {
    let mut v = Verdict::default();
    let mut setup = d_setup();
    setup.proving_ground.stand_in.mass = 1.0;
    let light = plough_scene(setup, None);
    println!("GATE plough light {light:?}");
    assert_eq!(light.bonds_broken, 0, "GATE broken: light: bonds broke");
    v.check(light.blows > 0, || {
        "light: the hero hit no block".to_string()
    });
    v.check(light.off_path <= 0.01, || {
        format!(
            "light: the hero left the open-loop path by {:.4} m",
            light.off_path
        )
    });

    let shipped = plough_scene(d_setup(), None);
    println!("GATE plough shipped {shipped:?}");
    println!(
        "GATE plough kick near={} fastest={:.3} gain={:.3} other={} other_fastest={:.3} other_gain={:.3}",
        shipped.kick_near,
        shipped.kick_fastest,
        shipped.kick_gain,
        shipped.other_pieces,
        shipped.other_fastest,
        shipped.other_gain
    );
    v.check(shipped.blows > 0, || {
        "shipped: the hero hit no block".to_string()
    });
    let bound = 2.0 * shipped.unhindered;
    v.check(shipped.cross_tick.is_some_and(|t| t as f32 <= bound), || {
        format!(
            "shipped: the hero crossed the far face at tick {:?}, bound {bound:.1} ({} separations, {} islands at the end)",
            shipped.cross_tick, shipped.separations, shipped.islands_at_end
        )
    });
    // The windowed game's clock and eased hero pose: a 60 Hz and a 144 Hz display.
    for (name, hz) in [
        ("shipped 60 Hz interpolated", 60.0),
        ("shipped 144 Hz interpolated", 144.0),
    ] {
        let w = plough_scene(d_setup(), Some(Duration::from_secs_f64(1.0 / hz)));
        println!("GATE plough {name} {w:?}");
        v.check(w.blows > 0, || format!("{name}: the hero hit no block"));
        v.check(w.bonds_broken > 0, || format!("{name}: no bond broke"));
    }
    v.assert("hero_ploughs_through_a_building_compound");
}

/// Per tick of the city probe: what the hero's `[BUILDING]` overlap reports, by the kind of the
/// collider entity.
#[derive(Resource, Default)]
struct OverlapCensus(Vec<(u64, usize, usize, usize, usize)>);

/// `FixedPostUpdate`, after the plough: (step, hits, on `CompoundBlock`, on a building root, other).
fn overlap_census(
    step: Res<oxijolt_bevy::PhysicsStep>,
    space: oxijolt_bevy::SpatialQuery,
    hero: Query<(Entity, &Transform, &oxijolt_bevy::Collider), With<game::proving_ground::StandIn>>,
    blocks: Query<(), With<game::destruction::CompoundBlock>>,
    roots: Query<(), With<game::destruction::DestructibleStructure>>,
    mut out: ResMut<OverlapCensus>,
) {
    let Ok((me, t, collider)) = hero.single() else {
        return;
    };
    let layers = [game::layers::BUILDING];
    let me = [me];
    let filter = oxijolt_bevy::SpatialQueryFilter::new()
        .with_layers(&layers)
        .excluding(&me);
    let Ok(hits) = space.overlaps(collider, t.translation, Quat::IDENTITY, filter) else {
        out.0.push((step.get(), usize::MAX, 0, 0, 0));
        return;
    };
    let (mut b, mut r, mut o) = (0, 0, 0);
    for h in &hits {
        if blocks.contains(h.collider) {
            b += 1;
        } else if roots.contains(h.collider) {
            r += 1;
        } else {
            o += 1;
        }
    }
    out.0.push((step.get(), hits.len(), b, r, o));
}

/// The state of a city building: its body and native layer, its live `CompoundBlock` children,
/// and what an unfiltered overlap of the hero's capsule finds at the mid of its level-0 facade
/// line (local x = 0, z = the -Z column line, 1.3 m up).
fn diagnose(app: &mut App, root: Entity, s: &structure::Structure, case: &str, when: &str) {
    use bevy::ecs::system::RunSystemOnce;
    let body = crate::common::body_of(app, root);
    let layer = body.and_then(|id| {
        app.world()
            .resource::<oxijolt_bevy::JoltWorld>()
            .body(id)
            .ok()
            .map(|b| b.object_layer())
    });
    let children = {
        let world = app.world_mut();
        world
            .query::<(&game::destruction::CompoundBlock, &ChildOf)>()
            .iter(world)
            .filter(|(_, p)| p.parent() == root)
            .count()
    };
    let line = s
        .blocks()
        .iter()
        .filter(|b| b.level == 0 && b.kind == BlockKind::Column)
        .map(|b| b.center.z)
        .fold(f32::INFINITY, f32::min);
    let mut at = s.frame().to_world(Vec3::new(0.0, 0.0, line));
    at.y = 1.3;
    let collider = stand_in(app).collider().expect("collider");
    let found = app
        .world_mut()
        .run_system_once(
            move |space: oxijolt_bevy::SpatialQuery,
                  blocks: Query<(), With<game::destruction::CompoundBlock>>,
                  parents: Query<&ChildOf>| {
                space
                    .overlaps(
                        &collider,
                        at,
                        Quat::IDENTITY,
                        oxijolt_bevy::SpatialQueryFilter::new(),
                    )
                    .map(|hits| {
                        hits.iter()
                            .map(|h| {
                                (
                                    h.collider,
                                    blocks.contains(h.collider),
                                    parents.get(h.collider).ok().map(|p| p.parent()),
                                )
                            })
                            .take(6)
                            .collect::<Vec<_>>()
                    })
                    .map_err(|e| format!("{e:?}"))
            },
        )
        .expect("query");
    println!(
        "PROBE diagnose {case} {when}: root={root:?} body={body:?} layer={layer:?} children={children}          of {} overlap_at={at} found={found:?}",
        s.blocks().len()
    );
}

/// One walk of the hero through a city building.
struct CityWalk {
    app: App,
    root: Entity,
    structure: Arc<structure::Structure>,
    /// Blows per 16 ticks.
    blows: Vec<usize>,
    bonds: usize,
    track: Vec<super::HeroSample>,
    /// Largest horizontal distance of the hero from its commanded line, m.
    off_line: f32,
}

/// The windowed game's case: the city compounds on (`city_app`, model D); the hero goes through
/// the city building nearest the origin along its local +X from `RUN_UP` m outside, for
/// `PLOUGH_TICKS`: walking on the -Z column line (`walk_column_line`), walking on the centre line
/// (`walk_centre_line`), or flying on the centre line at the second floor's mid height.
fn city_walk(case: &str) -> CityWalk {
    use crate::common::model_c::{city_app, run_until_compounds};
    use crate::common::{character_of, single};
    use game::destruction::DestructibleStructure;
    use game::proving_ground::{HeroMotion, StandIn, StandInIntent};

    let mut app = city_app(d_setup(), 1);
    super::instrument(&mut app);
    app.init_resource::<OverlapCensus>().add_systems(
        FixedPostUpdate,
        overlap_census.after(game::proving_ground::plough_stand_in),
    );
    run_until_compounds(&mut app);
    let hero = single::<With<StandIn>>(&mut app, "stand-in");
    assert!(
        character_of(&mut app, hero).is_some(),
        "GATE broken: no character"
    );
    let (root, s) = {
        let world = app.world_mut();
        world
            .query::<(Entity, &DestructibleStructure)>()
            .iter(world)
            .map(|(e, d)| (e, Arc::clone(&d.structure)))
            .min_by(|a, b| {
                let da = a.1.frame().translation.xz().length();
                let db = b.1.frame().translation.xz().length();
                da.total_cmp(&db)
            })
            .expect("GATE broken: no city building")
    };
    let ground_floor: Vec<_> = s.blocks().iter().filter(|b| b.level == 0).collect();
    let near = ground_floor
        .iter()
        .map(|b| b.min().x)
        .fold(f32::INFINITY, f32::min);
    let line = ground_floor
        .iter()
        .filter(|b| b.kind == BlockKind::Column)
        .map(|b| b.center.z)
        .fold(f32::INFINITY, f32::min);
    let rest = resting_y(&app);
    let (z, y, fly) = match case {
        "walk_column_line" => (line, rest, false),
        "walk_centre_line" => (0.0, rest, false),
        _ => (0.0, 3.6 + 1.8, true),
    };
    let mut start = s.frame().to_world(Vec3::new(near - RUN_UP, 0.0, z));
    start.y = y;
    let dir = s.frame().rotation * Vec3::X;
    place(&mut app, hero, start);
    if fly {
        // The teleport's tick still reads the old ground state; flight starts after it.
        drive(&mut app, 1, Box::new(|_| StandInIntent::default()));
        app.world_mut()
            .get_mut::<HeroMotion>(hero)
            .expect("motion")
            .flying = true;
        drive(&mut app, 8, Box::new(|_| StandInIntent::default()));
    } else {
        stand(&mut app);
    }
    let origin = app
        .world()
        .get::<Transform>(hero)
        .expect("pose")
        .translation;
    let log_from = log(&app).len();
    let mut blows = Vec::new();
    let mut track = Vec::new();
    for _ in 0..PLOUGH_TICKS / 16 {
        let before = app.world().resource::<Blows>().0;
        let (t, _) = drive(&mut app, 16, walk(Vec2::new(dir.x, -dir.z)));
        blows.push(app.world().resource::<Blows>().0 - before);
        track.extend(t);
    }
    let bonds = log(&app)[log_from..]
        .iter()
        .filter(|e| matches!(e, LogEntry::BondBroken { .. }))
        .count();
    let off_line = track
        .iter()
        .map(|h| {
            let d = (h.at - origin).xz();
            (d.x * dir.z - d.y * dir.x).abs()
        })
        .fold(0.0, f32::max);
    CityWalk {
        app,
        root,
        structure: s,
        blows,
        bonds,
        track,
        off_line,
    }
}

/// `city_walk` in its three cases. Prints `PROBE` lines: blows and hero speed per 16 ticks, what
/// the plough's overlap sees, the building's state after, bonds broken.
#[test]
#[ignore]
fn plough_city_probe() {
    let _lock = crate::common::model_c::city_lock();
    for case in ["walk_column_line", "walk_centre_line", "fly_second_floor"] {
        let CityWalk {
            mut app,
            root,
            structure: s,
            blows,
            bonds,
            track,
            off_line,
        } = city_walk(case);
        let dt = super::dt(&app);
        for (w, chunk) in track.chunks(16).enumerate() {
            let speed = (chunk[15].at - chunk[0].at).length() / (15.0 * dt);
            println!(
                "PROBE city {case} ticks={}..{} blows={} speed={speed:.2} at={} ground={:?}",
                w * 16,
                w * 16 + 15,
                blows[w],
                chunk[15].at,
                chunk[15].ground
            );
        }
        diagnose(&mut app, root, &s, case, "after");
        let census = &app.world().resource::<OverlapCensus>().0;
        for (w, chunk) in census[census.len() - PLOUGH_TICKS..].chunks(16).enumerate() {
            let sum = |f: fn(&(u64, usize, usize, usize, usize)) -> usize| {
                chunk.iter().map(f).sum::<usize>()
            };
            println!(
                "PROBE overlaps {case} ticks={}.. hits={} blocks={} roots={} other={}",
                w * 16,
                sum(|c| c.1),
                sum(|c| c.2),
                sum(|c| c.3),
                sum(|c| c.4)
            );
        }
        println!(
            "PROBE_SUMMARY city {case} blows={} bonds_broken={bonds} off_line={off_line:.4} failures={:?}",
            blows.iter().sum::<usize>(),
            crate::common::model_c::failures(&app)
        );
    }
}

/// Blows and broken bonds of the facade walk: about 80 % of the measured 23 and 43, which is the
/// S2 kinematic stand-in's count on the same walk (`scratch/s3b-plough-stall.md`); without the own
/// debris window it is 8 and 8.
const FACADE_BLOWS: usize = 20;
const FACADE_BONDS: usize = 35;
/// Largest distance from the commanded line on the facade walk, m.
const FACADE_LINE: f32 = 0.1;

/// The city on (seed 42, model D): the hero walks along the -Z facade column line of the city
/// building nearest the origin for 256 ticks. It keeps its line within 0.1 m and ploughs the
/// facade's columns as it passes them: at least 20 blows and 35 broken bonds (measured 23 and 43
/// with the shipped `own_debris_ignore_s` 1 s, the S2 kinematic stand-in's count). Picked on the
/// shipped `proving_ground.ron` (`max_strength` 9e5, `mass` 200000, `own_debris_ignore_s` 1) and
/// `stress.ron`. Sabotage: `own_debris_ignore_s` 0 (red: 8 blows, 8 bonds, pushed off the line by
/// its own debris).
#[test]
fn hero_ploughs_along_a_city_facade() {
    let _lock = crate::common::model_c::city_lock();
    let walk = city_walk("walk_column_line");
    let blows: usize = walk.blows.iter().sum();
    println!(
        "GATE facade blows={blows} bonds_broken={} off_line={:.4}",
        walk.bonds, walk.off_line
    );
    let mut v = Verdict::default();
    v.check(walk.off_line <= FACADE_LINE, || {
        format!(
            "the hero left its line by {:.3} m (allowed {FACADE_LINE})",
            walk.off_line
        )
    });
    v.check(blows >= FACADE_BLOWS, || {
        format!("{blows} blows on the facade, want >= {FACADE_BLOWS}")
    });
    v.check(walk.bonds >= FACADE_BONDS, || {
        format!("{} bonds broken, want >= {FACADE_BONDS}", walk.bonds)
    });
    super::check_quiet(&walk.app, "facade");
    v.assert("hero_ploughs_along_a_city_facade");
}

/// The hero's filter excludes exactly its own blow debris, in key order, for
/// `own_debris_ignore_s` from the first tick that sees it: parts of another impactor never, a
/// despawned part at once, every part after its window; with a window of 0 nothing. A split child
/// that holds its parent's keying block (a later step) and its parent both stay for their full
/// windows. Sabotage: the filter's map keyed without the step (red: the parent leaves at the
/// child's birth).
#[test]
fn own_debris_leaves_the_filter_after_its_window() {
    use game::destruction::stress::BlowDebris;
    use oxijolt_bevy::CharacterFilter;

    let excluded = |app: &App, hero: Entity| {
        app.world()
            .get::<CharacterFilter>(hero)
            .expect("filter")
            .excluded
            .clone()
    };
    let (mut app, hero) = hero_app(d_setup(), 1);
    let window = (stand_in(&app).own_debris_ignore_s / super::dt(&app)).round() as usize;
    assert!(window > 2, "GATE broken: window of {window} ticks");
    let other = app.world_mut().spawn_empty().id();
    // Spawned against key order, so entity order and key order differ.
    let late = app
        .world_mut()
        .spawn(BlowDebris {
            impactors: vec![hero],
            key: (7, 3, 5, Some(1)),
        })
        .id();
    let early = app
        .world_mut()
        .spawn(BlowDebris {
            impactors: vec![other, hero],
            key: (7, 3, 2, None),
        })
        .id();
    app.world_mut().spawn(BlowDebris {
        impactors: vec![other],
        key: (7, 3, 1, None),
    });
    app.update();
    assert_eq!(excluded(&app, hero), vec![early, late], "key order");
    app.world_mut().despawn(early);
    app.update();
    assert_eq!(excluded(&app, hero), vec![late], "a despawned part leaves");
    for update in 3..=window {
        app.update();
        assert_eq!(excluded(&app, hero), vec![late], "update {update}");
    }
    app.update();
    assert!(
        excluded(&app, hero).is_empty(),
        "still excluded after {window} ticks"
    );

    let mut setup = d_setup();
    setup.proving_ground.stand_in.own_debris_ignore_s = 0.0;
    let (mut app, hero) = hero_app(setup, 1);
    app.world_mut().spawn(BlowDebris {
        impactors: vec![hero],
        key: (7, 3, 2, None),
    });
    app.update();
    assert!(excluded(&app, hero).is_empty(), "window 0 excluded a part");

    // An island split off a moving island may hold the block that keyed its parent; a later
    // separation step keeps both in the filter for their full windows.
    let (mut app, hero) = hero_app(d_setup(), 1);
    let blown = |step| BlowDebris {
        impactors: vec![hero],
        key: (7, step, 2, None),
    };
    let parent = app.world_mut().spawn(blown(3)).id();
    for _ in 0..3 {
        app.update();
    }
    let child = app.world_mut().spawn(blown(9)).id();
    for update in 4..=window + 3 {
        app.update();
        let want = if update <= window {
            vec![parent, child]
        } else {
            vec![child]
        };
        assert_eq!(excluded(&app, hero), want, "split, update {update}");
    }
    app.update();
    assert!(
        excluded(&app, hero).is_empty(),
        "the split child still excluded after its window"
    );
}
