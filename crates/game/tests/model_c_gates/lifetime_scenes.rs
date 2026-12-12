//! Scenes of the debris lifetime gates (L1-L3, A1, A2) with their sabotage hooks. Every hook
//! perturbs the world or a resource, never the code or a verdict.

use crate::common::building::Laws;
use crate::common::model_c::{
    armed, city_app, city_lock, damage, hit, impacts_off, log, rest_off, run_until,
    run_until_compounds,
};
use crate::common::{c_setup, oracle, steps};
use crate::model_c_gates::island::{CORPUS, HIT_STEP, ISLAND_BELOW_M, ZONE_BELOW_M, island_scene};
use crate::model_c_gates::lifetime::{
    BELOW_LAW, BOOKKEEPING_LAW, CityHit, HOLD_DROP_LAW, HOLD_DROP_M, KILL_LAW, ORPHAN_LAW,
    REST_LAW, SamplerSet, add_kill_witness, add_sampler, check_bookkeeping, check_orphans,
    check_quiet, check_state, disjoint_collapse_hits, killed_blocks, live_bodies, logged_rubble,
    stable, tied_now, watch,
};
use crate::model_c_gates::scenes::{
    Scene, facade_zone, first_zone, g2b_scene_with, g4_scene_with, scene, severs, spots, touching,
    union, wait_armed,
};
use crate::model_c_gates::zone::without;
use bevy::prelude::*;
use game::city::{BuildingIndex, City};
use game::config::GameSetup;
use game::destruction::lifetime::rest_steps;
use game::destruction::{
    BlockHome, BuildingDamage, DamageHit, DestructionConfig, DestructionSystems, DestructionWeld,
    IslandDrop, LogEntry, Op, Refusal, RubbleBlock, ZoneBlock,
};
use oxijolt_bevy::{FixedJoint, GravityScale, PhysicsStep};
use std::fmt;
use std::sync::Arc;
use structure::Structure;

/// Steps a lifetime scene waits for its ops, arming or debris (harness bound).
pub const WAIT_CAP: u64 = 4096;
/// Steps a city hit waits for the earlier debris to leave room (harness bound; city collapse
/// debris sleeps 40-60 s after the hit).
pub const CITY_WAIT_CAP: u64 = 8192;

fn shipped_rest_steps(app: &App) -> u64 {
    rest_steps(
        c_setup().destruction.lifetime.rest_seconds,
        app.world().resource::<Time<Fixed>>().timestep(),
    )
}

fn ground_half(app: &App) -> f32 {
    app.world().resource::<City>().layout.ground_size / 2.0
}

// ---- L1: kill plane ------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L1Sabotage {
    None,
    /// `kill_depth` raised to 1e6 m in the app's resource before the bodies are moved.
    Depth,
    /// The city's ground square widened to 100 km after the bodies are placed.
    Square,
    /// The city's ground square widened by 40 m after the bodies are placed: the body 1 m off the
    /// square is inside the live square, outside the witness's snapshot.
    Square40,
}

#[derive(Debug)]
pub struct L1 {
    pub blocks: Vec<u32>,
    pub killed_total: usize,
    pub updates: u32,
}

/// Zone bodies of `root` that no destruction weld names and that are not held, in block order.
fn free_zone_bodies(app: &mut App, root: Entity) -> Vec<(Entity, u32)> {
    let held = damage(app, root)
        .map(|d| d.held.clone())
        .unwrap_or_default();
    let world = app.world_mut();
    let welded: std::collections::BTreeSet<Entity> = world
        .query_filtered::<&FixedJoint, With<DestructionWeld>>()
        .iter(world)
        .flat_map(|j| [j.body1, j.body2])
        .collect();
    let mut out: Vec<(Entity, u32)> = world
        .query::<(Entity, &ZoneBlock)>()
        .iter(world)
        .filter(|(e, z)| z.building == root && !welded.contains(e) && !held.contains(e))
        .map(|(e, z)| (e, z.block))
        .collect();
    out.sort_by_key(|(_, b)| *b);
    out
}

pub fn l1(sabotage: L1Sabotage) -> Result<L1, String> {
    let setup = rest_off(c_setup());
    let depth = setup.destruction.lifetime.kill_depth;
    let sc = island_scene(setup, CORPUS[0], true, 1, Some(HIT_STEP), |_, _| {});
    let (mut app, root, s) = (sc.app, sc.root, sc.s);
    assert!(
        run_until(&mut app, WAIT_CAP, |a| armed(a, &[root])),
        "GATE BROKEN: L1: not armed"
    );
    let half = ground_half(&app);
    let mut picked = Vec::new();
    for _ in 0..WAIT_CAP {
        let free = free_zone_bodies(&mut app, root);
        if free.len() >= 2 {
            picked = free[..2].to_vec();
            break;
        }
        app.update();
    }
    assert!(
        picked.len() == 2,
        "GATE BROKEN: L1: no two free zone bodies"
    );
    if sabotage == L1Sabotage::Depth {
        app.world_mut()
            .resource_mut::<DestructionConfig>()
            .lifetime
            .kill_depth = 1e6;
    }
    for (i, &(e, _)) in picked.iter().enumerate() {
        let mut t = app
            .world_mut()
            .get_mut::<Transform>(e)
            .expect("GATE BROKEN: zone body transform");
        // 1 m off the square: a kill square widened by less than 2 m keeps it.
        t.translation = if i == 0 {
            Vec3::new(t.translation.x, -(depth + 5.0), t.translation.z)
        } else {
            Vec3::new(half + 1.0, 5.0, t.translation.z)
        };
    }
    if matches!(sabotage, L1Sabotage::Square | L1Sabotage::Square40) {
        let mut city = app.world_mut().resource_mut::<City>();
        let layout = Arc::make_mut(&mut city.layout);
        layout.ground_size = if sabotage == L1Sabotage::Square {
            1e5
        } else {
            layout.ground_size + 40.0
        };
    }
    let updates = 2;
    for _ in 0..updates {
        app.update();
    }
    let mut laws = Laws::default();
    let killed = killed_blocks(&app, stable(&app, root));
    for &(e, block) in &picked {
        let gone = app.world().get_entity(e).is_err();
        laws.check(gone && killed.binary_search(&block).is_ok(), || {
            format!("{KILL_LAW}: block {block}: body gone {gone}, logged Killed {killed:?}")
        });
    }
    check_bookkeeping(&mut app, root, &s, &mut laws);
    check_orphans(&mut app, &mut laws);
    check_quiet(&app, &mut laws);
    laws.result(L1 {
        blocks: picked.iter().map(|(_, b)| *b).collect(),
        killed_total: killed.len(),
        updates,
    })
}

// ---- L2: rest merge corpus -----------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L2Member {
    /// A two-floor tower woken whole, no push: welded to the ground only.
    WholeTower,
    /// t30x1x1 level 0 / level 2, shipped push: zones and islands.
    Collapse0,
    Collapse2,
    /// The first radius-3 facade zone of a 4-floor tower, no push: welded to its building.
    FacadeZone,
}

impl L2Member {
    pub const ALL: [Self; 4] = [
        Self::WholeTower,
        Self::Collapse0,
        Self::Collapse2,
        Self::FacadeZone,
    ];
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L2Sabotage {
    /// `rest_seconds` = 1e9 s.
    RestOff,
    /// One rubble child despawned after the merges.
    DespawnRubbleBlock,
    /// A stray `ZoneBlock` entity spawned for a rubble block.
    StrayZoneBlock,
    /// The bodies whose rest is due this tick moved 5 mm up before `Advance`.
    OffsetDueBodies,
    /// The building's welds to the root despawned once armed (the record keeps them).
    DespawnRootWelds,
}

fn offset_due(
    step: Res<PhysicsStep>,
    config: Res<DestructionConfig>,
    fixed: Res<Time<Fixed>>,
    roots: Query<&BuildingDamage>,
    mut transforms: Query<&mut Transform>,
) {
    let rest = rest_steps(config.lifetime.rest_seconds, fixed.timestep());
    for d in &roots {
        for (&e, &since) in &d.rest {
            if since.saturating_add(rest) == step.get()
                && let Ok(mut t) = transforms.get_mut(e)
            {
                t.translation.y += 5e-3;
            }
        }
    }
}

pub fn l2_scene(member: L2Member, setup: GameSetup) -> Scene {
    match member {
        L2Member::WholeTower => g2b_scene_with(setup),
        L2Member::Collapse0 | L2Member::Collapse2 => {
            let m = CORPUS[if member == L2Member::Collapse0 { 0 } else { 1 }];
            let sc = island_scene(setup, m, true, 1, Some(HIT_STEP), |_, _| {});
            Scene {
                app: sc.app,
                root: sc.root,
                s: sc.s,
            }
        }
        L2Member::FacadeZone => {
            let mut sc = g4_scene_with(setup);
            first_zone(&mut sc);
            sc
        }
    }
}

pub fn l2(member: L2Member, sabotage: Option<L2Sabotage>) -> Result<String, String> {
    let mut setup = c_setup();
    if sabotage == Some(L2Sabotage::RestOff) {
        setup = rest_off(setup);
    }
    let Scene { mut app, root, s } = l2_scene(member, setup);
    add_kill_witness(&mut app);
    let rest = shipped_rest_steps(&app);
    if sabotage == Some(L2Sabotage::DespawnRootWelds) {
        wait_armed(&mut app, &[root], "L2 root welds");
        let world = app.world_mut();
        let rooted: Vec<Entity> = world
            .query::<(Entity, &DestructionWeld, &FixedJoint)>()
            .iter(world)
            .filter(|(_, w, j)| w.building == root && (j.body1 == root || j.body2 == root))
            .map(|(e, ..)| e)
            .collect();
        assert!(!rooted.is_empty(), "GATE BROKEN: no weld to the root");
        for e in rooted {
            world.despawn(e);
        }
    }
    add_sampler(&mut app);
    if sabotage == Some(L2Sabotage::OffsetDueBodies) {
        app.add_systems(
            FixedPostUpdate,
            offset_due
                .after(SamplerSet)
                .before(DestructionSystems::Advance),
        );
    }
    let mut laws = Laws::default();
    let r = watch(&mut app, &[(root, &s)], rest, WAIT_CAP, &mut laws);
    app.update();
    app.update();
    let world = app.world_mut();
    let rubble: Vec<(Entity, u32)> = world
        .query::<(Entity, &RubbleBlock)>()
        .iter(world)
        .filter(|(_, b)| b.building == root)
        .map(|(e, b)| (e, b.block))
        .collect();
    match sabotage {
        Some(L2Sabotage::DespawnRubbleBlock) => {
            let (e, _) = *rubble.first().expect("GATE BROKEN: no rubble block");
            app.world_mut().despawn(e);
        }
        Some(L2Sabotage::StrayZoneBlock) => {
            let (_, block) = *rubble.first().expect("GATE BROKEN: no rubble block");
            app.world_mut().spawn((
                ZoneBlock {
                    building: root,
                    block,
                },
                Transform::default(),
            ));
        }
        _ => {}
    }
    let sets = check_bookkeeping(&mut app, root, &s, &mut laws);
    let logged = logged_rubble(&app, stable(&app, root));
    laws.check(logged == sets.rubble, || {
        format!(
            "{BOOKKEEPING_LAW}: {} rubble blocks logged, {} rubble children",
            logged.len(),
            sets.rubble.len()
        )
    });
    check_state(&app, root, &s, &sets, &mut laws);
    check_orphans(&mut app, &mut laws);
    check_quiet(&app, &mut laws);
    laws.check(
        r.zone_low >= -ZONE_BELOW_M && r.island_low >= -ISLAND_BELOW_M && r.rubble_low >= -ISLAND_BELOW_M,
        || {
            format!(
                "{BELOW_LAW}: zone bodies down to {}, island blocks {}, rubble blocks {} (allowances \
                 {ZONE_BELOW_M}, {ISLAND_BELOW_M}, {ISLAND_BELOW_M})",
                r.zone_low, r.island_low, r.rubble_low
            )
        },
    );
    let result = laws.result(format!(
        "blocks={} steps={} merges={} rubble={} killed={} live={} tied_left={} poses_checked={} \
         anchor_checked={} zone_low={:.3} island_low={:.3} rubble_low={:.3}",
        s.blocks().len(),
        r.steps,
        r.merges,
        r.merged_blocks,
        r.killed,
        sets.live.len(),
        r.tied_left,
        r.poses_checked,
        r.anchor_checked,
        r.zone_low,
        r.island_low,
        r.rubble_low
    ));
    // The harness checks run only on passing laws: a code defect shows as a law, not GATE BROKEN.
    if result.is_ok() && sabotage.is_none() {
        if member == L2Member::FacadeZone {
            assert!(
                r.tied_left > 0,
                "GATE BROKEN: L2 facade zone: no body welded to the root"
            );
        } else {
            assert!(
                r.merged_blocks > 0 && r.poses_checked > 0,
                "GATE BROKEN: L2 {member:?}: nothing merged"
            );
        }
    }
    result
}

// ---- L3: collapse hits in a row on the city ------------------------------------------------------

#[derive(Debug)]
pub struct L3 {
    pub cap: usize,
    pub totals: Vec<usize>,
    pub lines: Vec<String>,
}

impl fmt::Display for L3 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "cap={} totals={:?} | {}",
            self.cap,
            self.totals,
            self.lines.join(" | ")
        )
    }
}

fn ops_idle(app: &App, roots: &[Entity]) -> bool {
    roots.iter().all(|&r| {
        damage(app, r)
            .is_none_or(|d| d.op.is_none() && d.hits.is_empty() && d.pending_islands.is_empty())
    })
}

fn zone_count(app: &mut App) -> usize {
    let world = app.world_mut();
    world.query::<&ZoneBlock>().iter(world).count()
}

/// The first `n` disjoint collapse hits of seed 42 and the cap that fits two consecutive hits and
/// every possible leftover dent: `min_i(T_i + T_{i+1}) - 1`.
pub fn city_hits(structures: &[Structure], n: usize) -> (Vec<CityHit>, usize) {
    let hits: Vec<CityHit> = disjoint_collapse_hits(structures, 25)
        .into_iter()
        .take(n)
        .collect();
    assert!(
        hits.len() == n,
        "GATE BROKEN: {} disjoint collapse hits, want {n}",
        hits.len()
    );
    let t: Vec<usize> = hits.iter().map(CityHit::total).collect();
    let cap = (0..n - 1)
        .map(|i| t[i] + t[i + 1])
        .min()
        .expect("GATE BROKEN: one hit")
        - 1;
    (hits, cap)
}

/// Runs the L3 hits with `max_destruction_bodies` = `cap` (`rest_seconds` and `still_seconds`
/// replaced when given). `impacts_off`: the cap is computed from the debug hits' zones, and the
/// falling parts' impact zones would take its room.
pub fn l3(rest_seconds: Option<f32>) -> Result<L3, String> {
    let _lock = city_lock();
    let mut setup = impacts_off(c_setup());
    if let Some(r) = rest_seconds {
        setup.destruction.lifetime.rest_seconds = r;
        setup.destruction.lifetime.still_seconds = r;
    }
    let (_, structures) = oracle(&setup);
    let (hits, cap) = city_hits(&structures, 4);
    let t: Vec<usize> = hits.iter().map(CityHit::total).collect();
    assert!(
        t.iter().all(|&x| x <= cap),
        "GATE BROKEN: a single hit passes the cap {cap}: {t:?}"
    );
    let mut dents = 0;
    for i in 0..hits.len() - 1 {
        dents += hits[i].dents();
        assert!(
            t[i + 1] + dents <= cap,
            "GATE BROKEN: hit {} has no room for the earlier dents: {} + {dents} > {cap}",
            i + 1,
            t[i + 1]
        );
    }
    let mut app = city_app(setup, 1);
    add_kill_witness(&mut app);
    app.world_mut()
        .resource_mut::<DestructionConfig>()
        .max_destruction_bodies = cap as u32;
    run_until_compounds(&mut app);
    let index = app.world().resource::<BuildingIndex>().0.clone();
    let mut laws = Laws::default();
    let mut lines = Vec::new();
    let mut roots: Vec<Entity> = Vec::new();
    for (i, h) in hits.iter().enumerate() {
        let start = steps(&app);
        loop {
            let live = zone_count(&mut app);
            if ops_idle(&app, &roots) && live + t[i] <= cap {
                break;
            }
            if steps(&app) - start >= CITY_WAIT_CAP {
                laws.check(false, || {
                    format!(
                        "{REST_LAW}: hit {i}: {live} live zone bodies + {} > cap {cap} after \
                         {CITY_WAIT_CAP} steps",
                        t[i]
                    )
                });
                break;
            }
            app.update();
        }
        let live = zone_count(&mut app);
        let mut tied = 0;
        for &r in &roots {
            tied += tied_now(&mut app, r).len();
        }
        let merges = log(&app)
            .iter()
            .filter(|e| matches!(e, LogEntry::Rubble { .. }))
            .count();
        let killed: usize = log(&app)
            .iter()
            .map(|e| match e {
                LogEntry::Killed { blocks, .. } => blocks.len(),
                _ => 0,
            })
            .sum();
        lines.push(format!(
            "hit {i} building={} T={} dents={} waited={} live={live} tied={tied} merges={merges} killed={killed}",
            h.target,
            t[i],
            h.dents(),
            steps(&app) - start
        ));
        roots.extend(h.reached.iter().map(|&(j, _)| index[j as usize]));
        app.world_mut().write_message(DamageHit {
            center: h.center,
            direction: Vec3::X,
            radius: Some(h.radius),
        });
        app.update();
    }
    let done = run_until(&mut app, CITY_WAIT_CAP, |a| ops_idle(a, &roots));
    assert!(done, "GATE BROKEN: L3: ops not finished after the last hit");
    app.update();
    app.update();
    let refused: Vec<(u64, Refusal)> = log(&app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Refused {
                building, reason, ..
            } if *reason != Refusal::Empty => Some((*building, *reason)),
            _ => None,
        })
        .collect();
    laws.check(refused.is_empty(), || {
        format!("{REST_LAW}: refused {refused:?}")
    });
    for h in &hits {
        let woke = log(&app).iter().any(
            |e| matches!(e, LogEntry::Wake { building, .. } if *building == u64::from(h.target)),
        );
        laws.check(woke, || {
            format!("{REST_LAW}: building {} never woke", h.target)
        });
    }
    for &r in &roots {
        if damage(&app, r).is_some() {
            let s = app
                .world()
                .get::<game::destruction::DestructibleStructure>(r)
                .expect("GATE BROKEN: no structure")
                .structure
                .clone();
            let sets = check_bookkeeping(&mut app, r, &s, &mut laws);
            check_state(&app, r, &s, &sets, &mut laws);
        }
    }
    check_orphans(&mut app, &mut laws);
    check_quiet(&app, &mut laws);
    let live = live_bodies_all(&mut app, &roots);
    lines.push(format!("end live={live} step={}", steps(&app)));
    if rest_seconds.is_none() {
        lines.push(reload_after_rubble(&mut app, structures.len(), &mut laws));
    }
    laws.result(L3 {
        cap,
        totals: t,
        lines,
    })
}

/// Reloads the city over its rubble: once the respawned compounds are done, no destruction entity
/// of the old city is left (`leftovers`) and the native world holds the fixed bodies and one
/// compound per building.
fn reload_after_rubble(app: &mut App, buildings: usize, laws: &mut Laws) -> String {
    use crate::model_c_gates::lifetime_ops::leftovers;
    let before = leftovers(app);
    assert!(
        before[0] > 0 && before[1] > 0,
        "GATE BROKEN: L3 reload: no rubble before the reload: {before:?}"
    );
    game::destruction::reload_city(app.world_mut());
    let start = std::time::Instant::now();
    while !app
        .world()
        .resource::<game::city::CityProgress>()
        .structures_terminal()
    {
        app.update();
        assert!(
            start.elapsed().as_secs() < 600,
            "GATE BROKEN: L3 reload: structures"
        );
    }
    run_until_compounds(app);
    app.update();
    let left = leftovers(app);
    laws.check(left == [0; 6], || {
        format!(
            "{ORPHAN_LAW}: after the reload (rubble roots, rubble blocks, zone bodies, island bodies, \
             island blocks, welds) = {left:?}"
        )
    });
    if let Err(e) = crate::model_c_gates::check_ownership(
        app,
        game::proving_ground::config::FIXED_BODIES as usize + buildings,
    ) {
        laws.check(false, || format!("{ORPHAN_LAW}: reload: {e}"));
    }
    format!("reload before={before:?} after={left:?}")
}

fn live_bodies_all(app: &mut App, roots: &[Entity]) -> usize {
    roots.iter().map(|&r| live_bodies(app, r).len()).sum()
}

// ---- A1: hold drop -------------------------------------------------------------------------------

#[derive(Debug)]
pub struct HoldDrop {
    /// (floors, bays, level, worst drop m).
    pub scenes: Vec<(u32, (u32, u32), u32, f32)>,
}

fn unhold(roots: Query<&BuildingDamage>, mut commands: Commands) {
    for d in &roots {
        for &e in &d.held {
            commands.entity(e).try_insert(GravityScale(1.0));
        }
    }
}

/// Two touching facade zones on `level` (hit points and oracle blocks), neither nor both severing:
/// the first found over `spots`.
pub fn hit_pair(s: &Structure, level: u32) -> (Vec3, Vec<u32>, Vec3, Vec<u32>) {
    let intact = s.intact_state();
    let spots = spots(s);
    spots
        .iter()
        .find_map(|&(xa, oa)| {
            let (ca, a) = facade_zone(s, &intact, level, xa, oa);
            if a.is_empty() || severs(s, &a) {
                return None;
            }
            let statics = without(s, &intact, &a);
            spots.iter().find_map(|&(xb, ob)| {
                let (cb, b) = facade_zone(s, &statics, level, xb, ob);
                (!b.is_empty() && touching(s, &a, &b) && !severs(s, &union(&a, &b)))
                    .then(|| (ca, a.clone(), cb, b))
            })
        })
        .expect("GATE BROKEN: no hit pair")
}

/// The three G4-style scenes measured in TASK-024: the first zone's bodies are watched from the
/// second hit until 72 updates after it and its op are done; their worst drop.
pub fn hold_drop(sabotage: bool) -> Result<HoldDrop, String> {
    let mut laws = Laws::default();
    let mut out = Vec::new();
    for (floors, bays, level) in [(4u32, (3u32, 1u32), 1u32), (8, (3, 1), 3), (8, (2, 2), 2)] {
        let mut sc = scene(floors, bays);
        if sabotage {
            sc.app.add_systems(FixedUpdate, unhold);
        }
        let (ca, _a, cb, _b) = hit_pair(&sc.s, level);
        let root = sc.root;
        hit(&mut sc.app, ca, Vec3::ZERO);
        sc.app.update();
        wait_armed(&mut sc.app, &[root], "A1 first zone");
        let ys = |app: &mut App| -> std::collections::BTreeMap<u32, f32> {
            let w = app.world_mut();
            w.query::<(&ZoneBlock, &Transform)>()
                .iter(w)
                .filter(|(z, _)| z.building == root)
                .map(|(z, t)| (z.block, t.translation.y))
                .collect()
        };
        let start = ys(&mut sc.app);
        hit(&mut sc.app, cb, Vec3::ZERO);
        let mut worst = 0.0f32;
        let mut held = false;
        for i in 0..96 {
            sc.app.update();
            held |= damage(&sc.app, root).is_some_and(|d| !d.held.is_empty());
            let now = ys(&mut sc.app);
            for (k, y0) in &start {
                if let Some(y) = now.get(k) {
                    worst = worst.max(y0 - y);
                }
            }
            if i > 72 && ops_idle(&sc.app, &[root]) {
                break;
            }
        }
        assert!(held, "GATE BROKEN: A1 {floors} floors: nothing held");
        laws.check(worst <= HOLD_DROP_M, || {
            format!(
                "{HOLD_DROP_LAW}: {floors} floors {bays:?} level {level}: first zone dropped {worst} m \
                 (law {HOLD_DROP_M})"
            )
        });
        out.push((floors, bays, level, worst));
    }
    laws.result(HoldDrop { scenes: out })
}

// ---- A2: refusal paths ---------------------------------------------------------------------------

fn refusals(app: &App) -> Vec<Refusal> {
    log(app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Refused { reason, .. } => Some(*reason),
            _ => None,
        })
        .collect()
}

/// A hit on a small tower's axis `radius + 1` m above its roof reaches the building (its footprint
/// circle) and no block: one `Refused { Empty }`, nothing woken.
pub fn a2_empty() -> Result<String, String> {
    let mut sc = scene(2, (1, 1));
    let radius = sc.app.world().resource::<DestructionConfig>().hit.radius;
    let top =
        sc.s.blocks()
            .iter()
            .map(|b| b.max().y)
            .fold(f32::NEG_INFINITY, f32::max);
    let center =
        sc.s.frame()
            .to_world(Vec3::new(0.0, top + radius + 1.0, 0.0));
    hit(&mut sc.app, center, Vec3::ZERO);
    for _ in 0..8 {
        sc.app.update();
    }
    let root = sc.root;
    let refused = refusals(&sc.app);
    let wakes = log(&sc.app)
        .iter()
        .filter(|e| matches!(e, LogEntry::Wake { .. }))
        .count();
    let statics = damage(&sc.app, root).map(|d| d.home.iter().all(|h| *h == BlockHome::Static));
    let zone = {
        let world = sc.app.world_mut();
        world.query::<&ZoneBlock>().iter(world).count()
    };
    let mut laws = Laws::default();
    laws.check(
        refused == [Refusal::Empty] && wakes == 0 && zone == 0 && statics == Some(true),
        || {
            format!(
                "refused empty: refusals {refused:?}, {wakes} wakes, {zone} zone bodies, all static {statics:?}"
            )
        },
    );
    check_quiet(&sc.app, &mut laws);
    laws.result(format!(
        "refusals={refused:?} height_over_roof={}",
        radius + 1.0
    ))
}

/// t30x1x1 level 2 (five islands), shipped push, rest merge off: the first island destination of
/// the batch is despawned while its detach is in flight (the plugin answers `DetachFailed` for it,
/// its island stays static, the other islands of the batch commit) and `max_islands_in_flight`
/// drops to 0; the armed push breaks a weld, and the recheck refuses the islands: `Failed`, then a
/// `Break`, then `Refused { Islands }`; every other island of the batch has its `Island` entry and
/// no `Island` entry names a block of the failed island.
pub fn a2_islands() -> Result<String, String> {
    let mut drops: Vec<IslandDrop> = Vec::new();
    let sc = island_scene(
        rest_off(c_setup()),
        CORPUS[1],
        true,
        1,
        None,
        |app, root| {
            if !drops.is_empty() {
                return;
            }
            let Some(Op::DropIslands { drops: batch, .. }) =
                damage(app, root).and_then(|d| d.op.clone())
            else {
                return;
            };
            app.world_mut().despawn(batch[0].dest);
            app.world_mut()
                .resource_mut::<DestructionConfig>()
                .max_islands_in_flight = 0;
            drops = batch;
        },
    );
    assert!(!drops.is_empty(), "GATE BROKEN: A2: no island op seen");
    let entries = log(&sc.app);
    let failed = entries
        .iter()
        .position(|e| matches!(e, LogEntry::Failed { .. }));
    let broke = failed.and_then(|f| {
        entries[f..]
            .iter()
            .position(|e| matches!(e, LogEntry::Break { .. }))
            .map(|i| f + i)
    });
    let refused = broke.and_then(|b| {
        entries[b..]
            .iter()
            .position(|e| {
                matches!(
                    e,
                    LogEntry::Refused {
                        reason: Refusal::Islands,
                        ..
                    }
                )
            })
            .map(|i| b + i)
    });
    let islands: Vec<&Vec<u32>> = entries
        .iter()
        .filter_map(|e| match e {
            LogEntry::Island { blocks, .. } => Some(blocks),
            _ => None,
        })
        .collect();
    let failed_blocks = &drops[0].blocks;
    let failed_island = islands
        .iter()
        .any(|blocks| blocks.iter().any(|b| failed_blocks.contains(b)));
    let others_missing: Vec<&Vec<u32>> = drops[1..]
        .iter()
        .map(|d| &d.blocks)
        .filter(|blocks| !islands.contains(blocks))
        .collect();
    let mut laws = Laws::default();
    laws.check(
        refused.is_some() && !failed_island && others_missing.is_empty(),
        || {
            format!(
                "refused islands: Failed at {failed:?}, Break at {broke:?}, Refused{{Islands}} at \
                 {refused:?}, Island entry for the failed island {failed_island}, other islands of \
                 the batch without an Island entry {others_missing:?}"
            )
        },
    );
    let quiet = crate::common::model_c::failures(&sc.app);
    laws.check(
        quiet.len() == 1 && quiet[0].starts_with("DetachFailed: 1 "),
        || format!("diagnostics: want one DetachFailed, got {quiet:?}"),
    );
    laws.result(format!(
        "failed_at={failed:?} break_at={broke:?} refused_at={refused:?} entries={}",
        entries.len()
    ))
}

// ---- orphan sabotage -----------------------------------------------------------------------------

/// The ORPHAN law on a two-floor tower woken whole (rest merge off) after one welded zone body was
/// despawned directly, bypassing the building's record.
pub fn orphan_by_despawn() -> Result<(), String> {
    let mut sc = crate::model_c_gates::scenes::g2b_scene();
    let root = sc.root;
    sc.app.update();
    wait_armed(&mut sc.app, &[root], "orphan scene");
    let world = sc.app.world_mut();
    let victim = world
        .query_filtered::<&FixedJoint, With<DestructionWeld>>()
        .iter(world)
        .flat_map(|j| [j.body1, j.body2])
        .find(|&e| world.get::<ZoneBlock>(e).is_some())
        .expect("GATE BROKEN: no welded zone body");
    world.despawn(victim);
    sc.app.update();
    sc.app.update();
    let mut laws = Laws::default();
    check_orphans(&mut sc.app, &mut laws);
    laws.result(())
}
