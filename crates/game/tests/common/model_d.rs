//! Model D harness: the D composition with the city compounds off, standalone towers, demolition
//! hits, the representation and mass laws read through entities, and readers of the model D state.

use super::model_c::{log, open_app};
use super::{shipped_setup, steps};
use bevy::prelude::*;
use game::config::GameSetup;
use game::destruction::config::PileSleepMode;
use game::destruction::islands::{IslandBlock, IslandRoot};
use game::destruction::lifetime::RubbleBlock;
use game::destruction::stress::{
    BuildingStress, FragmentBody, FragmentDestination, PieceWalkAudit, PileSleepStats, QuietAudit,
    QuietReport, RubbleFragment, StressDecisions, StressPrecompute, StressSlices, StressStats,
    SupportAudit, SupportCounts, WalkAudit,
};
use game::destruction::{
    CollapseCue, CompoundBlock, CueRecord, CueStats, DamageHit, DestructibleStructure,
    DestructionModel, DestructionWeld, LogEntry, StaticMask,
};
use oxijolt_bevy::{FixedJoint, JoltDiagnostics, RigidBody, StableId};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use structure::{BlockKind, Structure};

thread_local! {
    /// The piece walk audit `open_d` inserts into every App it opens on this thread
    /// (`with_piece_audit`).
    static PIECE_AUDIT: RefCell<Option<PieceWalkAudit>> = const { RefCell::new(None) };
    /// The support ray audit `open_d` inserts likewise (`with_support_audit`).
    static SUPPORT_AUDIT: RefCell<Option<SupportAudit>> = const { RefCell::new(None) };
    /// The `pile_sleep.mode` `d_setup` gives every setup it makes on this thread
    /// (`with_pile_sleep`); `None`: the shipped one.
    static PILE_SLEEP: RefCell<Option<PileSleepMode>> = const { RefCell::new(None) };
    static IDLE_SKIP: RefCell<Option<bool>> = const { RefCell::new(None) };
    /// The quiet skip audit `open_d` inserts likewise (`with_quiet_audit`).
    static QUIET_AUDIT: RefCell<Option<QuietAudit>> = const { RefCell::new(None) };
}

/// Runs `f` with `destruction.idle_skip` set to `on` in every setup `d_setup` makes on this thread.
pub fn with_idle_skip<T>(on: bool, f: impl FnOnce() -> T) -> T {
    let before = IDLE_SKIP.with(|m| m.borrow_mut().replace(on));
    let out = f();
    IDLE_SKIP.with(|m| *m.borrow_mut() = before);
    out
}

/// Runs `f` with `pile_sleep.mode` set to `mode` in every setup `d_setup` makes on this thread.
pub fn with_pile_sleep<T>(mode: PileSleepMode, f: impl FnOnce() -> T) -> T {
    let before = PILE_SLEEP.with(|m| m.borrow_mut().replace(mode));
    let out = f();
    PILE_SLEEP.with(|m| *m.borrow_mut() = before);
    out
}

/// Runs `f` with the support ray audit (`game::destruction::stress::piece_support`) in every model
/// D App it opens on this thread; returns what `f` returned and the audit's counters.
pub fn with_support_audit<T>(f: impl FnOnce() -> T) -> (T, SupportCounts) {
    let audit = SupportAudit::default();
    SUPPORT_AUDIT.with(|a| *a.borrow_mut() = Some(audit.clone()));
    let out = f();
    SUPPORT_AUDIT.with(|a| *a.borrow_mut() = None);
    let counts = audit.0.lock().expect("the support audit").clone();
    (out, counts)
}

/// The support audit's verdict: cached rays were used, and each equals a fresh cast.
pub fn support_audit_laws(name: &str, a: &SupportCounts) -> Vec<String> {
    let mut laws = Vec::new();
    if a.cached == 0 {
        laws.push(format!("{name}: GATE broken: no cached hit used"));
    }
    if a.mismatches > 0 {
        laws.push(format!(
            "{name}: {} of {} cached support rays differ from a fresh cast: {:#?}",
            a.mismatches, a.cached, a.first
        ));
    }
    laws
}

/// Runs `f` with the piece walk audit (`game::destruction::stress::walk_audit`) in every model D App
/// it opens on this thread; returns what `f` returned and the audit's counters.
pub fn with_piece_audit<T>(f: impl FnOnce() -> T) -> (T, WalkAudit) {
    let audit = PieceWalkAudit::default();
    PIECE_AUDIT.with(|a| *a.borrow_mut() = Some(audit.clone()));
    let out = f();
    PIECE_AUDIT.with(|a| *a.borrow_mut() = None);
    let counts = audit.0.lock().expect("the walk audit").clone();
    (out, counts)
}

/// Runs `f` with the quiet skip audit (`game::destruction::stress::quiet_audit`) in every model D
/// App it opens on this thread; returns what `f` returned and the audit's report.
pub fn with_quiet_audit<T>(f: impl FnOnce() -> T) -> (T, QuietReport) {
    let audit = QuietAudit::default();
    QUIET_AUDIT.with(|a| *a.borrow_mut() = Some(audit.clone()));
    let out = f();
    QUIET_AUDIT.with(|a| *a.borrow_mut() = None);
    let report = audit.0.lock().expect("the quiet audit").clone();
    (out, report)
}

/// The audit's verdict: no mismatch, the walk skipped settled pieces, and every compared tick.
pub fn walk_audit_laws(name: &str, a: &WalkAudit) -> Vec<String> {
    let mut laws = Vec::new();
    if a.ticks == 0 || a.skipped == 0 {
        laws.push(format!(
            "{name}: GATE broken: the walk audit compared {} ticks and skipped {} pieces",
            a.ticks, a.skipped
        ));
    }
    if a.mismatches > 0 {
        laws.push(format!(
            "{name}: the piece walk differs from the full walk in {} of {} building ticks: {:#?}",
            a.mismatches, a.ticks, a.first
        ));
    }
    laws
}

/// The shipped setup with model D (and the `pile_sleep.mode` of `with_pile_sleep`, the
/// `idle_skip` of `with_idle_skip`).
pub fn d_setup() -> GameSetup {
    let mut setup = shipped_setup();
    setup.destruction.model = DestructionModel::D;
    if let Some(mode) = PILE_SLEEP.with(|m| *m.borrow()) {
        setup.destruction.pile_sleep.mode = mode;
    }
    if let Some(on) = IDLE_SKIP.with(|m| *m.borrow()) {
        setup.destruction.idle_skip = on;
    }
    setup
}

/// The headless D App (city compounds off, failure collectors, `k` ticks per update) recording
/// every decided epoch that broke bonds, every gravity slice taken and every collapse cue.
pub fn open_d(setup: GameSetup, k: u32) -> App {
    assert_eq!(
        setup.destruction.model,
        DestructionModel::D,
        "GATE BROKEN: not a model D setup"
    );
    let mut app = open_app(setup, k);
    app.init_resource::<StressDecisions>();
    app.init_resource::<StressSlices>();
    app.init_resource::<CueRecord>();
    if let Some(audit) = PIECE_AUDIT.with(|a| a.borrow().clone()) {
        app.insert_resource(audit);
    }
    if let Some(audit) = SUPPORT_AUDIT.with(|a| a.borrow().clone()) {
        app.insert_resource(audit);
    }
    if let Some(audit) = QUIET_AUDIT.with(|a| a.borrow().clone()) {
        app.insert_resource(audit);
    }
    app
}

/// Pile sleep's counters (`stress::piles`).
pub fn pile_stats(app: &App) -> PileSleepStats {
    *app.world().resource::<PileSleepStats>()
}

/// Pile sleep's own laws over its counters: no refused request, every `CollisionEnd` paired.
pub fn pile_laws(name: &str, s: &PileSleepStats) -> Vec<String> {
    let mut laws = Vec::new();
    if s.refused > 0 {
        laws.push(format!("{name}: {} sleep requests refused", s.refused));
    }
    if s.unpaired_ends > 0 {
        laws.push(format!(
            "{name}: {} CollisionEnd without a Start",
            s.unpaired_ends
        ));
    }
    laws
}

/// Every collapse cue written so far.
pub fn cues(app: &App) -> Vec<CollapseCue> {
    app.world()
        .get_resource::<CueRecord>()
        .expect("GATE BROKEN: no CueRecord")
        .0
        .clone()
}

pub fn cue_stats(app: &App) -> CueStats {
    app.world().resource::<CueStats>().clone()
}

pub fn stress(app: &App, root: Entity) -> Option<&BuildingStress> {
    app.world().get::<BuildingStress>(root)
}

pub fn stats(app: &App) -> &StressStats {
    app.world().resource::<StressStats>()
}

/// Updates until the root's intact precompute landed from the pool.
pub fn wait_precompute(app: &mut App, root: Entity) {
    let start = std::time::Instant::now();
    while !matches!(
        app.world().get::<StressPrecompute>(root),
        Some(StressPrecompute::Ready(_))
    ) {
        app.update();
        assert!(
            start.elapsed().as_secs() < 600,
            "GATE BROKEN: precompute of {root:?} never landed"
        );
    }
}

/// The `StableId` of a root.
pub fn stable_id(app: &App, root: Entity) -> u64 {
    app.world()
        .get::<StableId>(root)
        .expect("GATE BROKEN: root without StableId")
        .0
}

pub fn structure_of(app: &App, root: Entity) -> Arc<Structure> {
    Arc::clone(
        &app.world()
            .get::<DestructibleStructure>(root)
            .expect("GATE BROKEN: not a compound root")
            .structure,
    )
}

/// A demolition hit of radius `radius` at `center` (world), pieces launched along `direction`.
pub fn demolish(app: &mut App, center: Vec3, direction: Vec3, radius: f32) {
    app.world_mut().write_message(DamageHit {
        center,
        direction,
        radius: Some(radius),
    });
}

/// A hit that reaches the root's building (within its footprint circle) but no block: the
/// building is touched (its model D state is built) and nothing breaks.
pub fn touch(app: &mut App, root: Entity) {
    let s = structure_of(app, root);
    let at = s.frame().translation + Vec3::Y * 10_000.0;
    demolish(app, at, Vec3::ZERO, 0.01);
}

/// World centres of the level-0 columns of `s` on its local +x (`sign` 1) or -x (`sign` -1) side:
/// the columns within 1 m of the extreme column x.
pub fn ground_row(s: &Structure, sign: f32) -> Vec<Vec3> {
    let columns: Vec<_> = s
        .blocks()
        .iter()
        .filter(|b| b.kind == BlockKind::Column && b.level == 0)
        .collect();
    let edge = columns
        .iter()
        .map(|b| sign * b.center.x)
        .fold(f32::NEG_INFINITY, f32::max);
    columns
        .iter()
        .filter(|b| sign * b.center.x >= edge - 1.0)
        .map(|b| s.frame().to_world(b.center))
        .collect()
}

/// Demolishes the level-0 column row of `s` on its `sign` side, the pieces launched outwards.
pub fn undermine(app: &mut App, s: &Structure, sign: f32) -> usize {
    let out = s.frame().rotation * Vec3::X * sign;
    let row = ground_row(s, sign);
    for &c in &row {
        demolish(app, c, out, 0.05);
    }
    row.len()
}

/// World centre of the mid height of the level-`level` columns on the tower axis.
pub fn level_point(s: &Structure, level: u32) -> Vec3 {
    let y = s
        .blocks()
        .iter()
        .find(|b| b.kind == BlockKind::Column && b.level == level)
        .expect("GATE BROKEN: no column on the level")
        .center
        .y;
    s.frame().to_world(Vec3::new(0.0, y, 0.0))
}

/// Radius of the circle around the frame origin (local x/z) that holds every block of `s`.
pub fn footprint_radius(s: &Structure) -> f32 {
    s.blocks()
        .iter()
        .map(|b| b.center.xz().length() + b.half_extents.xz().length())
        .fold(0.0, f32::max)
}

pub fn entries(app: &App) -> Vec<LogEntry> {
    log(app).to_vec()
}

// ---- laws read through entities -------------------------------------------------------------

/// Law names, shared with the sabotage runner.
pub const VIS_LAW: &str = "visual conservation";
pub const MASS_LAW: &str = "mass through entities";
pub const LAT_LAW: &str = "fragment latency";
pub const DETACH_LAW: &str = "detach outcomes";
pub const WELD_LAW: &str = "no welds";
pub const STEPS_LAW: &str = "complete steps";
pub const HOLD_LAW: &str = "islands fall";
pub const NATIVE_LAW: &str = "pieces native after their commit";

/// Per block of the root: how many representations it has now (visual mask, shown island block,
/// rubble block, fragment pieces, killed) and the mass found through entities.
pub struct Census {
    pub count: Vec<u32>,
    pub mass: f64,
}

pub fn killed_blocks(app: &App, id: u64) -> BTreeSet<u32> {
    log(app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Killed {
                building, blocks, ..
            } if *building == id => Some(blocks.clone()),
            _ => None,
        })
        .flatten()
        .collect()
}

/// Fragment pieces of building `id` removed by the kill plane: (block, piece, mass).
pub fn killed_pieces(app: &App, id: u64) -> Vec<(u32, u32, f64)> {
    log(app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::PiecesKilled {
                building, pieces, ..
            } if *building == id => Some(pieces.clone()),
            _ => None,
        })
        .flatten()
        .collect()
}

pub fn census(app: &mut App, root: Entity) -> Census {
    let s = structure_of(app, root);
    let id = stable_id(app, root);
    let n = s.blocks().len();
    let mass_of = |b: u32| f64::from(s.blocks()[b as usize].mass);
    let world = app.world_mut();
    let mask: Vec<bool> = world
        .get::<StaticMask>(root)
        .map_or_else(|| vec![true; n], |m| m.0.to_vec());
    let mut count: Vec<u32> = mask.iter().map(|&m| u32::from(m)).collect();
    let mut mass = 0.0;
    // Blocks still children of the root (static and leaving alike).
    let children: Vec<u32> = world
        .query_filtered::<(&CompoundBlock, &ChildOf), Without<IslandBlock>>()
        .iter(world)
        .filter(|(_, parent)| parent.parent() == root)
        .map(|(c, _)| c.index)
        .collect();
    for b in children {
        mass += mass_of(b);
    }
    // Island blocks: shown unless hidden while their pieces show (a fragment decision on an island);
    // their mass counts until their pieces have bodies.
    let islands: Vec<(u32, bool)> = world
        .query::<(&IslandBlock, Option<&Visibility>)>()
        .iter(world)
        .filter(|(i, _)| i.building == root)
        .map(|(i, v)| (i.block, v != Some(&Visibility::Hidden)))
        .collect();
    for (b, shown) in islands {
        count[b as usize] += u32::from(shown);
        mass += mass_of(b);
    }
    let rubble: Vec<u32> = world
        .query::<&RubbleBlock>()
        .iter(world)
        .filter(|r| r.building == root)
        .map(|r| r.block)
        .collect();
    for b in rubble {
        count[b as usize] += 1;
        mass += mass_of(b);
    }
    // Fragment pieces: live (counted in mass once they have a body), in the rubble, or killed.
    let mut pieces: BTreeMap<u32, (u32, f64)> = BTreeMap::new();
    for (p, body) in world
        .query::<(&FragmentBody, Option<&RigidBody>)>()
        .iter(world)
    {
        if p.building != root {
            continue;
        }
        let e = pieces.entry(p.block).or_default();
        e.0 += 1;
        if body.is_some() {
            e.1 += p.mass;
        }
    }
    for r in world.query::<&RubbleFragment>().iter(world) {
        if r.building != root {
            continue;
        }
        let e = pieces.entry(r.block).or_default();
        e.0 += 1;
        e.1 += r.mass;
    }
    for (block, _, m) in killed_pieces(app, id) {
        let e = pieces.entry(block).or_default();
        e.1 += m;
    }
    let all_killed: BTreeSet<u32> = killed_pieces(app, id).iter().map(|k| k.0).collect();
    for (&b, &(n, m)) in &pieces {
        if n > 0 || all_killed.contains(&b) {
            count[b as usize] += 1;
        }
        mass += m;
    }
    for b in killed_blocks(app, id) {
        count[b as usize] += 1;
        mass += mass_of(b);
    }
    Census { count, mass }
}

/// Every block in exactly one representation.
pub fn check_vis(app: &mut App, root: Entity) -> Result<(), String> {
    let c = census(app, root);
    let bad: Vec<(usize, u32)> = c
        .count
        .iter()
        .enumerate()
        .filter(|&(_, &n)| n != 1)
        .map(|(b, &n)| (b, n))
        .take(8)
        .collect();
    if bad.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{VIS_LAW}: step {}: blocks with != 1 representation (block, count): {bad:?}",
            steps(app)
        ))
    }
}

/// The block masses found through entities equal the structure's total mass.
pub fn check_mass(app: &mut App, root: Entity) -> Result<(), String> {
    let total = structure_of(app, root).total_mass();
    let found = census(app, root).mass;
    if (found - total).abs() <= 1e-6 * total {
        Ok(())
    } else {
        Err(format!(
            "{MASS_LAW}: step {}: found {found} kg, structure {total} kg",
            steps(app)
        ))
    }
}

/// No destruction weld and no fixed joint exist.
pub fn check_no_welds(app: &mut App) -> Result<(), String> {
    let world = app.world_mut();
    let welds = world.query::<&DestructionWeld>().iter(world).count();
    let joints = world.query::<&FixedJoint>().iter(world).count();
    if welds + joints == 0 {
        Ok(())
    } else {
        Err(format!("{WELD_LAW}: {welds} welds, {joints} fixed joints"))
    }
}

pub fn check_steps(app: &App) -> Result<(), String> {
    let n = app.world().resource::<JoltDiagnostics>().incomplete_steps();
    if n == 0 {
        Ok(())
    } else {
        Err(format!("{STEPS_LAW}: {n} incomplete steps"))
    }
}

pub const HANG_LAW: &str = "nothing hangs";

/// The static blocks of the root (home `Static`, not leaving) with no grounded path over intact
/// bonds between static blocks: parts left hanging in the static compound.
pub fn hanging_blocks(app: &App, root: Entity) -> Vec<u32> {
    let (Some(damage), Some(st)) = (
        app.world().get::<game::destruction::BuildingDamage>(root),
        stress(app, root),
    ) else {
        return Vec::new();
    };
    let s = structure_of(app, root);
    let home = st.effective_home(damage);
    let mut out: Vec<u32> = game::destruction::ungrounded_static_islands(&s, &damage.state, &home)
        .into_iter()
        .flatten()
        .collect();
    out.sort_unstable();
    out
}

/// No static block of any of `roots` hangs.
pub fn check_hang(app: &App, roots: &[Entity]) -> Result<(), String> {
    let bad: Vec<(u64, usize, Vec<u32>)> = roots
        .iter()
        .map(|&r| (stable_id(app, r), hanging_blocks(app, r)))
        .filter(|(_, h)| !h.is_empty())
        .map(|(id, h)| (id, h.len(), h.into_iter().take(6).collect()))
        .collect();
    if bad.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{HANG_LAW}: step {}: static blocks without a grounded path (building, count, first): {bad:?}",
            steps(app)
        ))
    }
}

/// Entities of model D that outlive their building: pieces, destinations, island bodies.
pub fn d_entities(app: &mut App) -> (usize, usize, usize) {
    let world = app.world_mut();
    (
        world.query::<&FragmentBody>().iter(world).count(),
        world.query::<&FragmentDestination>().iter(world).count(),
        world.query::<&IslandRoot>().iter(world).count(),
    )
}
