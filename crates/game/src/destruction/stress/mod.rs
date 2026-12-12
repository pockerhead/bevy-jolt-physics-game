//! Model D destruction: structure logic outside the rigid-body solver. Every city building stays
//! one static compound (as in model C); a bond graph of its blocks (`stress` crate) carries the
//! gravity solve, and what the solve breaks leaves the compound through the plugin's detach:
//! - **Precompute** (`precompute`): the intact gravity solve of every building, on the task pool at
//!   city load, a few at a time; a building touched before its result lands waits for its task or
//!   runs the same pure function inline.
//! - **Gravity epochs** (`gravity`): a touched building's solve runs off the main thread in slices
//!   that start at a fixed step and are taken a fixed number of steps later, so decisions land at
//!   the same step whatever the thread timing. Bonds break only on converged epochs.
//! - **Separation** (`advance`, `ops`): once per building per tick, after the breaks, the static
//!   parts cut off the ground leave as dynamic islands (`DetachIsland { Dynamic }`, no gravity
//!   hold, no welds) and the demolished blocks leave as fragment pieces (`fragments`: their blocks
//!   leave by `DetachIsland { Static }` into a destination despawned at its commit, the pieces get
//!   their bodies in the same flush).
//! - **Visual** (`StaticMask`): a fragment block is hidden in the tick that decided it, when its
//!   pieces are shown; an island block stays in the static mesh until its island commits, when
//!   its island body shows it. A failed detach reverts its blocks to static and visible.
//!
//! - **Impacts** (`contacts`, `impacts`): this tick's contact starts on static blocks, normalised
//!   per impactor to its momentum, are solved on local subgraphs over the last gravity solution in
//!   the same tick; the bonds they break and the blocks they fragment separate with the rest.
//!
//! - **Islands** (`split`): an island body keeps the bonds between its blocks. Its hits (thrown
//!   bodies, debris) are solved on its own blocks as a free body, `DamageHit`s take its blocks too,
//!   and the bonds that break split it: the largest part stays the island, the other parts leave
//!   the moving body as islands or as pieces, within the same caps.
//!
//! - **Whole-body loads** (`whole`): an island with a landing (a start against a static body or
//!   another island this tick, or such a contact still held) is solved as one free body over all
//!   its bonds with d'Alembert's inertial loads of its measured motion and its contact forces, so a
//!   part landing from height breaks along its body; what breaks splits it as above. A contact
//!   block passes at most what its bonds carry before it crushes (the rest stays in the body's
//!   momentum), so a part striking another building folds at the hit. The solve runs on the task
//!   pool and lands at a fixed due step (`whole_solve`).
//!
//! - **Hinges** (`hinge`): a large part cut off its stump on one side leaves pinned to the stump
//!   by a joint along the edge it leans over, and rotates towards the side that lost its support
//!   until the joint goes (an angle, a load, a time).
//!
//! - **Domino** (`domino`): a falling part of one building landing on another loads the other's
//!   blocks with its landing impulse (times a dynamic factor) and, while it rests there, with its
//!   weight through the other's gravity solve; a hinged part lets go of its hinge when it strikes.
//!
//! - **Debris budget** (`budget`): past a share of a cap the oldest slow debris merges into the
//!   rubble early; fragment blocks that do not fit leave whole or wait, and a separation that left
//!   anything waiting is retried every tick with room, so nothing stays hanging in the compound.
//!
//! - **Pile sleep** (`piles`, after `Advance`): debris touching debris forms piles; a pile whose
//!   awake members all stayed still for `pile_sleep.still_seconds` is put to sleep whole through
//!   the plugin's `SleepBodies`, once, until Jolt wakes it. Jolt alone keeps a whole pile awake
//!   while a few members rock in it. The rest merge holds a slept pile's members (and those of a
//!   request in flight): taking one would wake the pile. With `pile_sleep.mode: Whole` a slept
//!   pile goes into rubble whole, in one tick, or stays a sleeping dynamic pile (`pile_merge`).
//!
//! - **Quiet buildings** (`quiet`): a building whose tick leaves its state unchanged (nothing in
//!   flight, every body asleep, no load) skips its per-building work between its judgement ticks;
//!   one with nothing left standing or flying retires and skips those too. A hit, a load, a body
//!   of its own that moves or a domino contact wakes it (`destruction.idle_skip`, on).
//!
//! Hits (`DamageHit`, queued in `BuildingDamage.hits` by `enqueue_hits`) demolish the static and
//! island blocks of their sphere. `BuildingDamage` keeps the homes, the structure state, the lifetime
//! and the rubble (reused from model C unchanged); its `op` stays `None`, so the lifetime runs
//! every tick, and D's detaches live in `BuildingStress.detaches`.

pub mod advance;
mod budget;
mod census;
pub mod contacts;
mod decide;
mod demolish;
pub mod direct;
pub mod domino;
pub mod fragments;
mod gravity;
pub mod hinge;
pub mod impacts;
pub mod library;
pub mod ops;
pub mod piece_support;
pub mod pile_merge;
pub mod piles;
mod piles_record;
pub mod precompute;
pub mod profile;
mod quiet;
mod quiet_audit;
mod separate;
pub mod split;
pub mod statics;
pub mod walk_audit;
pub mod whole;
pub mod whole_solve;

use super::damage::{BlockHome, BuildingDamage};
use bevy::ecs::lifecycle::HookContext;
use bevy::ecs::world::DeferredWorld;
use bevy::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use stress::{BondLimits, StressConfig, StressGraph};

pub use advance::advance_stress;
pub use contacts::{ContactLoad, PunchThrough, StressContacts, collect_contacts, record_punchers};
pub use direct::{DirectHit, apply_direct_hits};
pub use fragments::{FragmentBody, FragmentDestination, FragmentPiece, PieceShape, RubbleFragment};
pub use gravity::{Gravity, GravityLanes};
pub use impacts::{ImpactSolve, StressImpacts};
pub use library::PieceLibrary;
pub use ops::{BlowDebris, DebrisKey, DetachOp, FragmentOp, IslandOp};
pub use piece_support::{SupportAudit, SupportCounts};
pub use piles::{
    Judge, PileEnd, PileKey, PileSleep, PileSleepRecord, PileSleepStats, SleptPile, SleptPiles,
    pile_sleep,
};
pub use precompute::{
    PrecomputeResult, StressPrecompute, land_precomputes, precompute_building, request_precomputes,
};
pub use profile::{
    IslandCensus, LoopCounts, Phase, PieceCensus, QUIET_REASON_NAMES, StressProfile, TickPhases,
};
pub use quiet::QuietState;
pub use quiet_audit::{QuietAudit, QuietReport};
pub use walk_audit::{PieceWalkAudit, WalkAudit};
pub use whole::{
    HeldContact, Snapshot, StressWhole, WholeBody, WholeBodyState, WholeSolve,
    track_island_contacts,
};

/// `game/stress.ron`.
#[derive(Resource, Clone, Debug)]
pub struct StressSetup(pub StressConfig);

/// A block on its way out of the static compound: the destination of its detach, and whether it
/// leaves as fragment pieces (else as part of a dynamic island).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Leaving {
    pub dest: Entity,
    pub as_fragments: bool,
}

/// The model D state of a touched building, on its root next to its `BuildingDamage`. Despawning
/// the root (or removing this) despawns every destination in flight, every fragment piece and
/// every hinge joint and anchor, and gives back the gravity slice's lane booking.
#[derive(Component)]
#[component(on_remove = despawn_stress_owned)]
pub struct BuildingStress {
    pub gravity: Gravity,
    /// The intact solve and the limits per structure bond id.
    pub rest: Arc<PrecomputeResult>,
    /// The last decided gravity value per structure bond id (zero for bonds outside the graph),
    /// on the main thread for the impact solves.
    pub gravity_j: Vec<stress::AngLin6>,
    /// Remaining area fraction per structure bond id (1 intact).
    pub health: Vec<f64>,
    /// Blocks leaving the compound, by block id. Their home stays `Static` until the commit.
    pub leaving: BTreeMap<u32, Leaving>,
    pub detaches: Vec<DetachOp>,
    /// Piece entities per fragment block (in flight or committed).
    pub fragments: BTreeMap<u32, Vec<Entity>>,
    /// Blocks whose fragment detach committed.
    pub fragmented: BTreeSet<u32>,
    /// Structure mass sum per island body of this building.
    pub islands_mass: BTreeMap<Entity, f64>,
    /// Island bodies whose split was refused (a cap or a failed detach), separated again every
    /// tick until it goes through.
    pub split_retry: BTreeSet<Entity>,
    /// Fragment blocks of the compound waiting for room under the pieces' cap (still standing).
    pub pending_fragments: BTreeMap<u32, fragments::FragmentBlock>,
    /// The compound's last separation left parts waiting for room under a cap: retried every
    /// tick while that cap has room.
    pub deferred: Deferred,
    /// Since when each island body is slower than `fragment.evict_speed` (debris budget).
    pub island_slow: BTreeMap<Entity, u64>,
    /// Live hinges by island body.
    pub hinges: BTreeMap<Entity, hinge::Hinge>,
    /// Resting weights of other buildings' islands on this compound's blocks, by (block, island),
    /// as set in the gravity solve (`domino`), and the dead-load source of each island.
    pub resting: BTreeMap<(u32, Entity), domino::Resting>,
    pub rest_sources: BTreeMap<Entity, u64>,
    /// Hits demolished and impact ticks so far (seeds the fragment pieces).
    pub hit_ordinal: u64,
    /// Rest records of the committed fragment pieces.
    pub piece_rest: fragments::PieceRest,
    /// The step from which the rest merge may judge the building's resting debris again
    /// (`lifetime::RubbleSupport`).
    pub support_due: u64,
    /// The visual mask last written to `StaticMask`.
    pub mask: Arc<[bool]>,
    /// Whole-body solves in flight, by island body (`whole_solve`).
    pub whole: BTreeMap<Entity, whole_solve::WholeTask>,
    /// What a quiet building's skipped ticks give the others (`quiet`); `None` while it is not
    /// quiet, and with `idle_skip` off.
    quiet: Option<quiet::Quiet>,
}

impl BuildingStress {
    pub fn new(rest: Arc<PrecomputeResult>, gravity: Gravity, blocks: usize) -> Self {
        let bonds = rest.limits.len();
        let mut gravity_j = vec![stress::AngLin6::default(); bonds];
        for (&id, &value) in rest.pre.bond_ids.iter().zip(rest.pre.values.iter()) {
            gravity_j[id as usize] = value;
        }
        Self {
            gravity,
            rest,
            gravity_j,
            health: vec![1.0; bonds],
            leaving: BTreeMap::new(),
            detaches: Vec::new(),
            fragments: BTreeMap::new(),
            fragmented: BTreeSet::new(),
            islands_mass: BTreeMap::new(),
            split_retry: BTreeSet::new(),
            pending_fragments: BTreeMap::new(),
            deferred: Deferred::default(),
            island_slow: BTreeMap::new(),
            hinges: BTreeMap::new(),
            resting: BTreeMap::new(),
            rest_sources: BTreeMap::new(),
            hit_ordinal: 0,
            piece_rest: fragments::PieceRest::default(),
            support_due: 0,
            mask: vec![true; blocks].into(),
            whole: BTreeMap::new(),
            quiet: None,
        }
    }

    pub fn limits(&self, bond: u32) -> &BondLimits {
        &self.rest.limits[bond as usize]
    }

    /// The homes the separation sees: leaving blocks are `Gone`.
    pub fn effective_home(&self, damage: &BuildingDamage) -> Vec<BlockHome> {
        let mut home = damage.home.clone();
        for &block in self.leaving.keys() {
            home[block as usize] = BlockHome::Gone;
        }
        home
    }

    /// The visual mask: static blocks not leaving as fragments (island-leaving blocks stay shown
    /// until their island commits).
    pub fn visual_mask(&self, damage: &BuildingDamage) -> Vec<bool> {
        (0u32..)
            .zip(&damage.home)
            .map(|(block, home)| {
                *home == BlockHome::Static
                    && !self.leaving.get(&block).is_some_and(|l| l.as_fragments)
            })
            .collect()
    }

    /// Fragment pieces alive or in flight.
    pub fn live_pieces(&self) -> usize {
        self.fragments.values().map(Vec::len).sum()
    }

    /// Whether the quiet rule found the building quiet or retired at its last full tick
    /// (`quiet`).
    pub fn quiet_state(&self) -> QuietState {
        match &self.quiet {
            None => QuietState::Active,
            Some(q) if q.retired => QuietState::Retired,
            Some(_) => QuietState::Quiet,
        }
    }

    /// Island destinations still waiting for their detach.
    pub fn islands_in_flight(&self) -> usize {
        self.detaches
            .iter()
            .flat_map(|op| &op.islands)
            .filter(|island| !island.done)
            .count()
    }

    /// Every entity this state owns: the destinations in flight, the fragment pieces and the hinge
    /// joints.
    fn owned(&self) -> Vec<Entity> {
        let mut out: BTreeSet<Entity> = self.fragments.values().flatten().copied().collect();
        out.extend(self.hinges.values().flat_map(|h| [h.joint, h.anchor]));
        for op in &self.detaches {
            out.extend(op.islands.iter().filter(|i| !i.done).map(|i| i.dest));
            out.extend(op.fragments.iter().filter(|f| !f.done).map(|f| f.dest));
        }
        out.into_iter().collect()
    }
}

/// Which caps a building's separation is waiting for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Deferred {
    /// Fragment blocks or rubble wait for room under `max_destruction_bodies`.
    pub pieces: bool,
    /// Islands wait for room under `max_islands_in_flight`.
    pub islands: bool,
}

impl Deferred {
    pub fn any(self) -> bool {
        self.pieces || self.islands
    }
}

fn despawn_stress_owned(mut world: DeferredWorld, ctx: HookContext) {
    let Some((owned, booking)) = world
        .get::<BuildingStress>(ctx.entity)
        .map(|s| (s.owned(), s.gravity.booking()))
    else {
        return;
    };
    if let Some(booking) = booking
        && let Some(mut lanes) = world.get_resource_mut::<GravityLanes>()
    {
        lanes.release(booking);
    }
    let mut commands = world.commands();
    for entity in owned {
        commands.entity(entity).try_despawn();
    }
}

/// Counters of model D (not state: some depend on thread timing).
#[derive(Resource, Clone, Debug, Default)]
pub struct StressStats {
    /// Intact precomputes that landed from the pool.
    pub pool_precomputes: u64,
    /// Buildings touched while their precompute was in flight (waited for the task).
    pub waited_precomputes: u64,
    /// Buildings touched before their precompute started (run inline).
    pub inline_precomputes: u64,
    /// Precomputes that spent the iteration cap without converging.
    pub unconverged_precomputes: u64,
    pub slices: u64,
    /// Slices not finished when due (the fixed step waited for them).
    pub late_slices: u64,
    pub slice_iterations: u64,
    /// Converged epochs decided.
    pub decisions: u64,
    pub bonds_broken: u64,
    /// Waits for a cap started (a refusal is logged once per wait, then retried every tick), and
    /// those of island splits among them.
    pub refused: u64,
    pub refused_splits: u64,
    /// Island splits whose small parts rode on in the island over the pieces' cap (waits started).
    pub rubble_waits: u64,
    /// Ticks in which a separation left parts waiting for a cap.
    pub deferred_ticks: u64,
    /// Slow pieces and islands merged into rubble early by the debris budget.
    pub pieces_evicted: u64,
    pub islands_evicted: u64,
    /// Slow pieces and islands the debris budget removed: they rested on neither the ground nor
    /// rubble (`budget`).
    pub pieces_removed: u64,
    pub islands_removed: u64,
    /// Resting pieces held out of the rest merge as members of a slept pile or of a sleep request
    /// in flight (`piles::hold_slept`), summed over the ticks.
    pub slept_held: u64,
    /// Detaches queued (islands and fragment groups).
    pub detaches_queued: u64,
    pub detaches_committed: u64,
    pub detaches_failed: u64,
    /// Impact contacts kept by the selection.
    pub contacts: u64,
    /// Contacts on blocks already leaving the compound (dropped).
    pub contacts_on_leaving: u64,
    /// Hit blocks dropped from a class subgraph by `impact.max_subgraph_bonds`.
    pub impact_hits_dropped: u64,
    pub impact_solves: u64,
    /// Impact solves that spent `impact.max_iterations` (they break nothing).
    pub impact_unconverged: u64,
    pub impact_iterations: u64,
    pub impact_bonds_broken: u64,
    /// Whole-body solves of islands (`whole`), their breaks, the sets that waited for a later
    /// tick and the candidates skipped without a measured motion of the same blocks.
    pub whole_solves: u64,
    pub whole_bonds_broken: u64,
    pub whole_deferred: u64,
    pub whole_no_motion: u64,
    /// Whole-body solves waited for at their due step, dropped with their island, and the blocks
    /// they crushed by contact force (`whole_solve`).
    pub whole_late: u64,
    pub whole_dropped: u64,
    pub whole_crushed: u64,
    /// Building ticks skipped by the quiet rule (`quiet`).
    pub quiet_skipped: u64,
}

/// One decided epoch that broke bonds: the graph it was solved on (loads included) and the health
/// of every broken bond before the decision. Recorded only while the resource exists (gates).
#[derive(Clone, Debug)]
pub struct DecidedEpoch {
    pub building: u64,
    pub epoch: u64,
    pub graph: StressGraph,
    /// The decided values, one per graph bond.
    pub values: Arc<[stress::AngLin6]>,
    pub broken: Vec<(u32, f64)>,
}

#[derive(Resource, Clone, Debug, Default)]
pub struct StressDecisions(pub Vec<DecidedEpoch>);

/// One gravity slice taken: the step it started at, its due step and the step it was taken at.
/// Recorded only while the resource exists (gates).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceRecord {
    pub building: u64,
    pub started: u64,
    pub due: u64,
    pub step: u64,
}

#[derive(Resource, Clone, Debug, Default)]
pub struct StressSlices(pub Vec<SliceRecord>);
