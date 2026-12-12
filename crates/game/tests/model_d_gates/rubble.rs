//! Rubble support (TASK-032): static rubble must not hang in the air once what it lay on is gone.
//! - `SUPPORT_LAW` ([`unsupported_rubble`]): at the end of a scene every rubble child (`RubbleBlock`,
//!   `RubbleFragment`) of its building touches the ground or a solid below it, the rubble counted
//!   bottom up (a rubble child counts as a support only once it is supported itself). A solid is a
//!   static block of the compound, an island block, a fragment piece or a supported rubble child;
//!   "touches below" is measured on world bounding boxes: the solid's centre lies lower, its top
//!   reaches within `SUPPORT_TOL` of the child's bottom and the boxes, grown by `SUPPORT_TOL`,
//!   overlap in x and z.
//! - The stump scene ([`stump_scene`]): a tower demolished at a middle level drops its upper part on
//!   its own lower floors (the stump); the debris rests on and in them for `settle` ticks; then a
//!   demolition at a lower level takes the floors under it, and the scene runs `after` more ticks.
//!   Capped ([`CAPPED_PIECES`], [`CAPPED_ISLANDS`]), the debris budget evicts debris in it.
//! - `RULE_LAW` ([`support_rule_cases`]): the support rule of the rest merge on hand-placed cubes.

use crate::common::model_d::*;
use crate::model_d_gates::whole::ground_y;
use crate::model_d_gates::{
    Laws, SITE, Scene, check_end, demolish_level, in_flight, tower_scene, watch, watch_until,
};
use bevy::prelude::*;
use game::config::GameSetup;
use game::destruction::lifetime::RubbleBlock;
use game::destruction::stress::{FragmentBody, RubbleFragment};
use game::destruction::{BlockHome, BuildingDamage, StaticMask};
use structure::Structure;

pub const SUPPORT_LAW: &str = "rubble rests on something";

/// Contact tolerance of the support law, m: a resting body's box sits within Jolt's penetration
/// slop of its support; a floor of drop (3.6 m) is far outside it.
pub const SUPPORT_TOL: f32 = 0.25;

/// Ticks the debris of the demolished top rests on the stump before the stump is undermined (25 s:
/// the upper part's islands rest, then the debris rests and merges).
pub const STUMP_SETTLE: u64 = 1600;

/// Ticks after the undermine (10 s).
pub const STUMP_AFTER: u64 = 640;

/// Caps of the capped stump scene: the pieces' cap puts the debris budget past its mark while the
/// debris rests on the stump (the shipped caps never reach it in this scene), one island in flight
/// makes it evict islands too. With pattern pieces of 4-6 cells a pieces' cap of 1400 never reaches
/// the mark (no eviction); 1000 evicts 117 pieces.
pub const CAPPED_PIECES: u32 = 1000;
pub const CAPPED_ISLANDS: u32 = 1;

/// One solid of the support law: its world bounding box and, for a rubble child, its block.
#[derive(Clone, Copy, Debug)]
struct Solid {
    lo: Vec3,
    hi: Vec3,
    rubble: Option<u32>,
}

impl Solid {
    fn new(center: Vec3, rotation: Quat, half: Vec3, rubble: Option<u32>) -> Self {
        let m = Mat3::from_quat(rotation);
        let ext = Vec3::new(
            m.row(0).abs().dot(half),
            m.row(1).abs().dot(half),
            m.row(2).abs().dot(half),
        );
        Self {
            lo: center - ext,
            hi: center + ext,
            rubble,
        }
    }

    fn centre_y(&self) -> f32 {
        (self.lo.y + self.hi.y) / 2.0
    }

    /// Whether `self` holds `up` from below.
    fn holds(&self, up: &Solid) -> bool {
        self.centre_y() < up.centre_y()
            && self.hi.y >= up.lo.y - SUPPORT_TOL
            && self.lo.x <= up.hi.x + SUPPORT_TOL
            && up.lo.x <= self.hi.x + SUPPORT_TOL
            && self.lo.z <= up.hi.z + SUPPORT_TOL
            && up.lo.z <= self.hi.z + SUPPORT_TOL
    }
}

/// A rubble child without support: its block and the bottom of its box (m, world).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Unsupported {
    pub block: u32,
    pub bottom: f32,
}

/// The solids of the root now: shown static blocks, island blocks, fragment pieces and rubble.
fn solids(app: &mut App, root: Entity, s: &Structure) -> Vec<Solid> {
    let world = app.world_mut();
    let mut out = Vec::new();
    let home = world
        .get::<BuildingDamage>(root)
        .map(|d| d.home.clone())
        .unwrap_or_else(|| vec![BlockHome::Static; s.blocks().len()]);
    let mask = world.get::<StaticMask>(root).map(|m| m.0.clone());
    for (block, h) in home.iter().enumerate() {
        let b = &s.blocks()[block];
        match *h {
            BlockHome::Static if mask.as_ref().is_none_or(|m| m[block]) => out.push(Solid::new(
                s.frame().to_world(b.center),
                s.frame().rotation,
                b.half_extents,
                None,
            )),
            BlockHome::Island(e) => {
                if let Some(t) = world.get::<Transform>(e) {
                    out.push(Solid::new(
                        t.rotation * b.center + t.translation,
                        t.rotation,
                        b.half_extents,
                        None,
                    ));
                }
            }
            _ => {}
        }
    }
    for (p, t) in world.query::<(&FragmentBody, &Transform)>().iter(world) {
        if p.building == root {
            out.push(Solid::new(t.translation, t.rotation, p.half_extents, None));
        }
    }
    for (r, t) in world.query::<(&RubbleBlock, &Transform)>().iter(world) {
        if r.building == root {
            let half = s.blocks()[r.block as usize].half_extents;
            out.push(Solid::new(t.translation, t.rotation, half, Some(r.block)));
        }
    }
    for (r, t) in world.query::<(&RubbleFragment, &Transform)>().iter(world) {
        if r.building == root {
            out.push(Solid::new(
                t.translation,
                t.rotation,
                r.half_extents,
                Some(r.block),
            ));
        }
    }
    out
}

/// The rubble children of the root that touch neither the ground nor a supported solid below them
/// (module docs), and how many rubble children there are.
pub fn unsupported_rubble(app: &mut App, root: Entity, s: &Structure) -> (Vec<Unsupported>, usize) {
    let ground = ground_y(s);
    let all = solids(app, root, s);
    let (mut rubble, mut held): (Vec<Solid>, Vec<Solid>) =
        all.into_iter().partition(|x| x.rubble.is_some());
    let n = rubble.len();
    rubble.sort_by(|a, b| a.lo.y.total_cmp(&b.lo.y));
    let mut out = Vec::new();
    for r in rubble {
        if r.lo.y <= ground + SUPPORT_TOL || held.iter().any(|x| x.holds(&r)) {
            held.push(r);
        } else {
            out.push(Unsupported {
                block: r.rubble.unwrap_or(u32::MAX),
                bottom: r.lo.y,
            });
        }
    }
    (out, n)
}

/// Debris above the stump's first floor inside its footprint: rubble children and fragment
/// pieces.
pub fn on_stump(app: &mut App, root: Entity, s: &Structure) -> (usize, usize) {
    let ground = ground_y(s);
    let radius = footprint_radius(s);
    let centre = s.frame().translation;
    let above =
        |x: &Solid| x.lo.y > ground + 3.6 && ((x.lo + x.hi) / 2.0 - centre).xz().length() <= radius;
    let all = solids(app, root, s);
    let rubble = all
        .iter()
        .filter(|x| x.rubble.is_some() && above(x))
        .count();
    let pieces = {
        let world = app.world_mut();
        world
            .query::<(&FragmentBody, &Transform)>()
            .iter(world)
            .filter(|(p, t)| {
                p.building == root
                    && t.translation.y > ground + 3.6
                    && (t.translation - centre).xz().length() <= radius
            })
            .count()
    };
    (rubble, pieces)
}

/// What the stump scene saw.
#[derive(Debug, Default)]
pub struct Stump {
    /// Debris above the first floor in the footprint before the undermine: rubble, pieces.
    pub before: (usize, usize),
    /// The stump's top (bottom of the demolished level, world), m.
    pub stump_top: f32,
    /// Rubble children at the end, and those without support.
    pub rubble: usize,
    pub unsupported: Vec<Unsupported>,
    /// Island commits after the undermine (the stump left the static compound).
    pub stump_islands: usize,
    /// Fragment pieces left at the end, and those on the ground (their box within `SUPPORT_TOL`).
    pub pieces: (usize, usize),
    /// Model D's counters at the end (the debris budget's evictions).
    pub stats: game::destruction::stress::StressStats,
    /// Pile sleep's counters at the end.
    pub piles: game::destruction::stress::PileSleepStats,
    /// The `DestructionLog` at the end and the step of the first demolition.
    pub log: Vec<game::destruction::LogEntry>,
    pub start: u64,
    pub laws: Vec<String>,
}

/// The stump scene (module docs): t`floors`x`bays` demolished at `level`, `settle` ticks, the
/// stump demolished at level `undermine`, `after` ticks; the support law, the watch and end laws.
pub fn stump_scene(
    setup: GameSetup,
    floors: u32,
    bays: (u32, u32),
    level: u32,
    undermine: u32,
    settle: u64,
    after: u64,
) -> Stump {
    let mut scene: Scene = tower_scene(setup, floors, bays);
    let root = scene.root;
    let s = std::sync::Arc::clone(&scene.structure);
    let id = stable_id(&scene.app, root);
    let trace = std::env::var("STRESS_STUMP_TRACE").is_ok();
    let start = crate::common::steps(&scene.app);
    demolish_level(&mut scene, level);
    let w = watch(&mut scene, settle, |app| {
        let step = crate::common::steps(app);
        if trace && step.is_multiple_of(64) {
            let (rubble, pieces) = on_stump(app, root, &s);
            println!("PROBE stump trace step={step} on_stump rubble={rubble} pieces={pieces}");
        }
    });
    let mut laws = Laws(w.laws);
    let before = on_stump(&mut scene.app, root, &s);
    let stump_top = s
        .blocks()
        .iter()
        .filter(|b| b.level == level)
        .map(|b| s.frame().to_world(b.center).y - b.half_extents.y)
        .fold(f32::INFINITY, f32::min);
    let islands_before = island_commits(&scene.app, id);
    demolish_level(&mut scene, undermine);
    let w = watch(&mut scene, after, |app| {
        let step = crate::common::steps(app);
        if trace && step.is_multiple_of(64) {
            let (rubble, pieces) = on_stump(app, root, &s);
            let (unsupported, _) = unsupported_rubble(app, root, &s);
            println!(
                "PROBE stump trace after step={step} on_stump rubble={rubble} pieces={pieces} unsupported={}",
                unsupported.len()
            );
        }
    });
    laws.0.extend(w.laws);
    let drain = watch_until(&mut scene, 32, |_| {}, |app| !in_flight(app, root));
    laws.0.extend(drain.laws);
    let stump_islands = island_commits(&scene.app, id) - islands_before;
    laws.check(stump_islands > 0, || {
        format!("{SUPPORT_LAW}: GATE broken: the undermined stump made no island")
    });
    laws.check(before.0 + before.1 > 0, || {
        format!("{SUPPORT_LAW}: GATE broken: no debris rested on the stump before the undermine")
    });
    let (unsupported, rubble) = unsupported_rubble(&mut scene.app, root, &s);
    laws.check(unsupported.is_empty(), || {
        let (lo, hi) = unsupported.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, u| {
            (a.0.min(u.bottom), a.1.max(u.bottom))
        });
        format!(
            "{SUPPORT_LAW}: {} of {rubble} rubble children without support at the end, bottoms {lo:.2}..{hi:.2} m (stump top was {stump_top:.2} m), first {:?}",
            unsupported.len(),
            &unsupported[..unsupported.len().min(6)]
        )
    });
    laws.0.extend(check_end(&mut scene.app, 0));
    let pieces = {
        let ground = ground_y(&s);
        let world = scene.app.world_mut();
        let all: Vec<Solid> = world
            .query::<(&FragmentBody, &Transform)>()
            .iter(world)
            .filter(|(p, _)| p.building == root)
            .map(|(p, t)| Solid::new(t.translation, t.rotation, p.half_extents, None))
            .collect();
        let low = all
            .iter()
            .filter(|x| x.lo.y <= ground + SUPPORT_TOL)
            .count();
        (all.len(), low)
    };
    Stump {
        pieces,
        stats: stats(&scene.app).clone(),
        piles: pile_stats(&scene.app),
        log: entries(&scene.app),
        start,
        before,
        stump_top,
        rubble,
        unsupported,
        stump_islands,
        laws: laws.0,
    }
}

fn island_commits(app: &App, id: u64) -> usize {
    entries(app)
        .iter()
        .filter(|e| matches!(e, game::destruction::LogEntry::Island { building, .. } if *building == id))
        .count()
}

pub const RULE_LAW: &str = "the support rule takes what rests on the ground or rubble";

/// The support rule on hand-placed boxes (`RubbleSupport::grounded`, one world): 1 m cubes resting
/// on the ground, on a rubble root, on a plain static block (a building's stand-in), a stack of two
/// on the ground, a stack of two on the block, and a cube on a cube left out of the resting set.
/// Each case is judged alone; each answer must match the case's.
pub fn support_rule_cases() -> Vec<String> {
    use bevy::ecs::system::RunSystemOnce;
    use game::destruction::RubbleRoot;
    use game::destruction::lifetime::{Resting, RubbleSupport};
    use game::proving_ground::GroundCollider;
    use oxijolt_bevy::{Collider, JoltWorld, RigidBody};
    let mut app = open_d(d_setup(), 1);
    let world = app.world_mut();
    let ground = world
        .query_filtered::<Entity, With<GroundCollider>>()
        .iter(world)
        .next();
    assert!(ground.is_some(), "GATE broken: no ground collider");
    let half = Vec3::splat(0.5);
    // Clear of the stand-in's start, like the standalone towers.
    let site = Vec3::new(SITE.x, 0.0, SITE.y);
    let cube = |world: &mut World, at: Vec3| {
        world
            .spawn((
                RigidBody::Dynamic,
                Collider::cuboid(half).expect("cube"),
                Transform::from_translation(at),
            ))
            .id()
    };
    let block = |world: &mut World, at: Vec3, rubble: bool| {
        let mut e = world.spawn((
            RigidBody::Static,
            Collider::cuboid(Vec3::new(1.0, 0.5, 1.0)).expect("block"),
            Transform::from_translation(at),
        ));
        if rubble {
            e.insert(RubbleRoot {
                building: Entity::PLACEHOLDER,
            });
        }
    };
    // Blocks with their tops at y = 3; cubes resting on the ground at y = 0.5, on a block at 3.5.
    block(world, site + Vec3::new(10.0, 2.5, 0.0), true);
    block(world, site + Vec3::new(20.0, 2.5, 0.0), false);
    block(world, site + Vec3::new(30.0, 2.5, 0.0), false);
    let on_ground = cube(world, site + Vec3::new(0.0, 0.5, 0.0));
    let on_rubble = cube(world, site + Vec3::new(10.0, 3.5, 0.0));
    let on_block = cube(world, site + Vec3::new(20.0, 3.5, 0.0));
    let stack_low = cube(world, site + Vec3::new(40.0, 0.5, 0.0));
    let stack_high = cube(world, site + Vec3::new(40.0, 1.5, 0.0));
    let block_low = cube(world, site + Vec3::new(30.0, 3.5, 0.0));
    let block_high = cube(world, site + Vec3::new(30.0, 4.5, 0.0));
    let _outside_low = cube(world, site + Vec3::new(50.0, 0.5, 0.0));
    let outside_high = cube(world, site + Vec3::new(50.0, 1.5, 0.0));
    // Created in the next tick's `Prepare`; queried after it.
    app.update();
    app.update();
    let cases: Vec<(&str, Vec<Entity>, Vec<bool>)> = vec![
        ("on the ground", vec![on_ground], vec![true]),
        ("on rubble", vec![on_rubble], vec![true]),
        ("on a building block", vec![on_block], vec![false]),
        (
            "a stack on the ground",
            vec![stack_high, stack_low],
            vec![true, true],
        ),
        (
            "a stack on a building block",
            vec![block_high, block_low],
            vec![false, false],
        ),
        ("on a cube outside the set", vec![outside_high], vec![false]),
    ];
    let mut laws = Laws::default();
    for (name, bodies, want) in cases {
        let resting: Vec<Resting> = bodies
            .iter()
            .map(|&e| Resting {
                boxes: vec![(half, *app.world().get::<Transform>(e).expect("pose"))],
                own: vec![e],
            })
            .collect();
        let got = app
            .world_mut()
            .run_system_once(move |support: RubbleSupport, jolt: Res<JoltWorld>| {
                support.grounded(&jolt, ground, &resting)
            })
            .expect("the rule runs");
        laws.check(got == want, || {
            format!("{RULE_LAW}: {name}: got {got:?}, want {want:?}")
        });
    }
    laws.0
}
