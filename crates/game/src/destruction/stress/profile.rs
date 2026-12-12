//! Wall time of the phases of `advance_stress` per fixed tick, recorded only while the
//! `StressProfile` resource exists (inserted by probes; the game never reads it).

use bevy::prelude::*;
use std::time::Instant;

/// The phases of `advance_stress`, in the order a building runs them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// Detach outcomes and the blocks of islands that split or fragment.
    Settle,
    /// The debris lifetime (`lifetime::apply_lifetime`).
    Lifetime,
    /// The piece lifetime (`fragments::apply_piece_lifetime`).
    Pieces,
    /// Island eviction candidates, the per-building retains, the hinge strike and the debris
    /// budget's eviction.
    Budget,
    /// Demolition and the compound's impact solves.
    Impacts,
    /// Taking the gravity slice due now (blocks while the task is late).
    Join,
    /// Deciding a converged epoch.
    Decide,
    /// The compound's separation (piece spawns included).
    Separate,
    /// The island bodies' impacts and splits.
    Islands,
    /// Starting the next gravity slice.
    Slices,
    /// The visual mask.
    Mask,
    /// The live debris count over every building (`Live::of`, the live pieces).
    Count,
    /// The resting-weight supports of islands on other buildings (`domino::resting_supports`).
    Domino,
    /// The whole-body candidate sets of every building and their pick (`whole::building_sets`,
    /// `whole::select`).
    Sets,
    /// Every island body's motion for the next tick (`whole::island_homes`, `record_motion`).
    Motion,
}

impl Phase {
    pub const ALL: [Phase; 15] = [
        Phase::Settle,
        Phase::Lifetime,
        Phase::Pieces,
        Phase::Budget,
        Phase::Impacts,
        Phase::Join,
        Phase::Decide,
        Phase::Separate,
        Phase::Islands,
        Phase::Slices,
        Phase::Mask,
        Phase::Count,
        Phase::Domino,
        Phase::Sets,
        Phase::Motion,
    ];

    /// The variant's name.
    pub fn name(self) -> &'static str {
        match self {
            Phase::Settle => "Settle",
            Phase::Lifetime => "Lifetime",
            Phase::Pieces => "Pieces",
            Phase::Budget => "Budget",
            Phase::Impacts => "Impacts",
            Phase::Join => "Join",
            Phase::Decide => "Decide",
            Phase::Separate => "Separate",
            Phase::Islands => "Islands",
            Phase::Slices => "Slices",
            Phase::Mask => "Mask",
            Phase::Count => "Count",
            Phase::Domino => "Domino",
            Phase::Sets => "Sets",
            Phase::Motion => "Motion",
        }
    }
}

/// Phases of a tick.
const PHASES: usize = Phase::ALL.len();

/// Conditions of the quiet rule (`quiet::Reason`), in its order.
pub const QUIET_REASONS: usize = 8;

/// The names of the quiet rule's conditions, by index (`quiet::Reason`).
pub const QUIET_REASON_NAMES: [&str; QUIET_REASONS] = [
    "zone",
    "damage",
    "stress",
    "load",
    "island_awake",
    "island_changed",
    "pieces",
    "target",
];

/// The sizes of the loops of one tick of `advance_stress`, recorded only with `StressProfile`; no
/// rule reads them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoopCounts {
    /// Buildings with model D state, and their blocks.
    pub buildings: u32,
    pub blocks: u32,
    /// Island bodies (by home), those asleep in Jolt, those over `fragment.rubble_island_blocks`,
    /// and their blocks.
    pub islands: u32,
    pub islands_asleep: u32,
    pub islands_large: u32,
    pub island_blocks: u32,
    /// Held island contacts (`WholeBodyState::held`), and the entries the per-island reads of
    /// them visited.
    pub held: u32,
    pub held_scanned: u32,
    /// Whole-body snapshots taken (`whole::snapshot` calls).
    pub snapshots: u32,
    /// Islands with a contact on another building's block, and the roots whose islands the
    /// domino supports walked.
    pub domino_on: u32,
    pub domino_roots: u32,
    /// Island eviction candidates whose rest boxes were built for the live-zone test.
    pub island_boxes: u32,
    /// Buildings the quiet rule finds quiet, those of them retired, and buildings skipped.
    pub quiet: u32,
    pub retired: u32,
    pub skipped: u32,
    /// Buildings not quiet, by the first failing condition (`QUIET_REASON_NAMES`).
    pub not_quiet: [u32; QUIET_REASONS],
    /// Quiet buildings woken, by their first wake input (W1..W5).
    pub w_reason: [u32; 5],
}

impl LoopCounts {
    /// Adds `other` field by field.
    pub fn add(&mut self, other: &LoopCounts) {
        self.buildings += other.buildings;
        self.blocks += other.blocks;
        self.islands += other.islands;
        self.islands_asleep += other.islands_asleep;
        self.islands_large += other.islands_large;
        self.island_blocks += other.island_blocks;
        self.held += other.held;
        self.held_scanned += other.held_scanned;
        self.snapshots += other.snapshots;
        self.domino_on += other.domino_on;
        self.domino_roots += other.domino_roots;
        self.island_boxes += other.island_boxes;
        self.quiet += other.quiet;
        self.retired += other.retired;
        self.skipped += other.skipped;
        for (s, o) in self.not_quiet.iter_mut().zip(other.not_quiet) {
            *s += o;
        }
        for (s, o) in self.w_reason.iter_mut().zip(other.w_reason) {
            *s += o;
        }
    }
}

/// Steps between two island censuses.
pub const ISLAND_CENSUS_EVERY: u64 = 64;

/// What keeps the island bodies alive, counted on profiled ticks whose step is a multiple of
/// `ISLAND_CENSUS_EVERY` (`census`); no rule reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IslandCensus {
    pub step: u64,
    /// Every `IslandRoot` entity; those some building names as a block home; destinations of
    /// detaches not done; the rest (`roots - homed - in_flight`).
    pub roots: u32,
    pub homed: u32,
    pub in_flight: u32,
    pub orphans: u32,
    /// Homed islands with at most / more than `fragment.rubble_island_blocks` blocks.
    pub small: u32,
    pub large: u32,
    /// Homed islands asleep in Jolt, and those past the rest rule (`lifetime::rested`).
    pub asleep: u32,
    pub rested: u32,
    /// Rested small islands: their building has a part moving; is not idle; inside a live zone;
    /// a member of a slept pile or of a request in flight; rested for more than twice the rest
    /// time (at least one support judgement passed them over).
    pub held_moving: u32,
    pub held_not_idle: u32,
    pub held_zone: u32,
    pub held_slept: u32,
    pub unsupported_seen: u32,
}

/// One tick of `advance_stress`: ms per phase (indexed by `Phase as usize`), the live debris
/// counters after it, the piece census, the loop sizes and, on census ticks, the island census.
#[derive(Clone, Copy, Debug, Default)]
pub struct TickPhases {
    pub step: u64,
    pub ms: [f32; PHASES],
    pub live_pieces: u32,
    pub live_islands: u32,
    pub census: PieceCensus,
    pub loops: LoopCounts,
    pub islands_census: Option<IslandCensus>,
}

/// What the piece lifetime and the debris budget did with the fragment pieces in one tick, over
/// every building. Counted on every tick (integer adds), recorded only with `StressProfile`; no
/// rule reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PieceCensus {
    /// Committed pieces, and those the piece lifetime visited (`fragments`, "Visits").
    pub live: u32,
    pub visited: u32,
    /// Visited pieces past their rest rule outside every live zone, and of them those whose
    /// building held its rest merge (a part moving, a hinge, or the support judgement not due).
    pub rested: u32,
    pub rested_held: u32,
    /// Visited pieces skipped inside a live zone (`live_zone`).
    pub live_zone: u32,
    /// Resting pieces not cast again (`PieceRest::known_unsupported`).
    pub known_unsupported: u32,
    /// Slow pieces handed to the debris budget (the settled ones only past its mark).
    pub slow: u32,
    /// Visited pieces without a native body this tick.
    pub no_body: u32,
    /// Support rays cast by the rest judgement and by the budget's judge (one per piece), and the
    /// pieces the budget's judge was asked about.
    pub support_rays: u32,
    pub budget_rays: u32,
    pub budget_judged: u32,
    /// Pieces merged into rubble by their rest, merged by the budget, removed by the budget.
    pub rest_merged: u32,
    pub evicted_merged: u32,
    pub evicted_removed: u32,
    /// Resting pieces kept out of the rest merge as members of a slept pile or a request in flight
    /// (`piles::hold_slept`).
    pub slept_held: u32,
    /// Written by `piles::pile_sleep` on ticks it groups: piles with an awake member, those with a
    /// member not at rest, those held (in flight, foreign, busy, live zone, gone neighbour), the
    /// requests and the bodies they name; every tick: members woken right after their request,
    /// the slept piles and the system's time (µs).
    pub piles: u32,
    pub piles_moving: u32,
    pub piles_held: u32,
    pub sleep_requests: u32,
    pub sleep_bodies: u32,
    pub sleep_bounced: u32,
    pub slept_piles: u32,
    pub pile_us: u32,
    /// Written by the whole-pile merge (`pile_merge`): piles merged and their bodies, piles kept
    /// dynamic (a large island; a member unsupported or without a pose; a rubble that would not
    /// fit), and the support rays it cast.
    pub piles_merged: u32,
    pub pile_merge_bodies: u32,
    pub piles_kept_large: u32,
    pub piles_kept_unsupported: u32,
    pub piles_kept_fit: u32,
    pub pile_merge_rays: u32,
}

#[derive(Resource, Clone, Debug, Default)]
pub struct StressProfile(pub Vec<TickPhases>);

/// Laps of one tick; a no-op unless the profile is recorded.
pub(super) struct Clock {
    last: Option<Instant>,
    ms: [f32; PHASES],
}

impl Clock {
    pub fn new(on: bool) -> Self {
        Self {
            last: on.then(Instant::now),
            ms: [0.0; PHASES],
        }
    }

    /// Charges the time since the last lap to `phase`.
    pub fn lap(&mut self, phase: Phase) {
        if let Some(last) = self.last {
            let now = Instant::now();
            self.ms[phase as usize] += (now - last).as_secs_f32() * 1e3;
            self.last = Some(now);
        }
    }

    /// Restarts the lap without charging a phase: the profile's own counting is no phase.
    pub fn skip(&mut self) {
        if self.last.is_some() {
            self.last = Some(Instant::now());
        }
    }

    pub fn finish(
        self,
        profile: Option<&mut StressProfile>,
        step: u64,
        live: (usize, usize),
        (census, loops, islands_census): (PieceCensus, LoopCounts, Option<IslandCensus>),
    ) {
        if let Some(profile) = profile {
            profile.0.push(TickPhases {
                step,
                ms: self.ms,
                live_islands: live.0 as u32,
                live_pieces: live.1 as u32,
                census,
                loops,
                islands_census,
            });
        }
    }
}
