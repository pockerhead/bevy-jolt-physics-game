//! Model C destruction in the city: every landed city building becomes one `RigidBody::Static`
//! compound body whose children are its structure blocks (`compound`). The compounds are spawned
//! on the fixed clock, a bounded number of blocks per tick, after every structure has landed.
//! A `DamageHit` wakes a damage zone of a building into welded dynamic blocks (`damage`, `welds`);
//! the static parts it cuts off the ground fall as one dynamic compound body each (`islands`).
//! Impacts of thrown boxes and falling islands on static blocks wake zones through the same path
//! (`impact`, on the fixed clock; `DamageHit` is read in `Update`), so a severed upper part landing
//! on its building's remainder damages the floors below.
//! Debris has a lifetime (`lifetime`): bodies that leave the playable volume are removed, and
//! resting debris no longer welded to its building merges into the building's static rubble
//! compound, so the caps count only live debris.
//!
//! Model D (`stress`) replaces the zones and welds by a bond graph with a stress solver; the model
//! (`model` in `destruction.ron`, `--destruction-model`) is read once when the plugin is built.
//!
//! Collapse cues (`cues`, model D only): two read-only systems turn each tick's destruction facts
//! (bond breaks, separations, fragment blocks, landings and impacts) into a deterministic stream of
//! `CollapseCue` messages for the presentation; they change no gameplay state. The message and its
//! counters are registered in both models, so a reader runs either way.

pub mod compound;
pub mod config;
pub mod cues;
pub mod damage;
pub mod impact;
pub mod islands;
pub mod lifetime;
pub mod live_zone;
pub mod look;
pub mod stress;
pub mod support;
pub mod welds;

use crate::city::CityProgress;
use crate::proving_ground::building::arm_breakables;
use crate::proving_ground::{ProvingGroundSystems, StandInSystems};
use bevy::prelude::*;
use oxijolt_bevy::PhysicsSystems;
use std::sync::Arc;
use std::time::Duration;
use structure::Structure;

pub use compound::{
    CompoundShapes, despawn_city, reload_city, respawn_city, spawn_city_compounds, spawn_compound,
    spawn_standalone,
};
pub use config::{DestructionConfig, DestructionModel};
pub use cues::{
    CollapseCue, CueConfig, CueKind, CueRecord, CueStats, derive_cues, stash_contact_cues,
};
pub use damage::{
    BlockHome, BreakCause, BuildingDamage, DamageHit, DestructionLog, Hit, HitSource, IslandDrop,
    LogEntry, Op, Refusal, StaticMask, WakeDestination, Zone, ZoneBlock, advance_destruction,
    enqueue_hits,
};
pub use impact::{ImpactStats, THROW_GUARD_STEPS, impact_radius, queue_impacts};
pub use islands::{IslandBlock, IslandRoot, island_mass, ungrounded_static_islands};
pub use lifetime::{RubbleBlock, RubbleRoot};
pub use live_zone::KeepDebrisLive;
pub use look::DestructionLookPlugin;
pub use welds::DestructionWeld;

/// `StableId` of the compound root of a building outside the city (test corpora, probes): this
/// base plus the caller's own number. A law: city roots use their building index, below it.
pub const STANDALONE_STABLE_ID_BASE: u64 = 1 << 32;

/// One block of a building's static compound: a `Collider` child of the root, `index` its
/// structure block id.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompoundBlock {
    pub index: u32,
}

/// The inert child every compound root keeps under the ground, so no detach can empty the root.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct CompoundSentinel;

/// On a compound root: block id → its child entity, in block order.
#[derive(Component, Clone, Debug, Default)]
pub struct CompoundBlocks(pub Vec<Entity>);

/// On a compound root: its structure and the radius of its footprint around the frame origin
/// (world x/z), for hit selection.
#[derive(Component, Clone, Debug)]
pub struct DestructibleStructure {
    pub structure: Arc<Structure>,
    /// m.
    pub reach: f32,
}

impl DestructibleStructure {
    pub fn new(structure: Arc<Structure>) -> Self {
        let reach = structure
            .blocks()
            .iter()
            .map(|b| b.center.xz().length() + b.half_extents.xz().length())
            .fold(0.0, f32::max);
        Self { structure, reach }
    }
}

/// Cursor of the compound spawn over the building index.
#[derive(Resource, Clone, Debug, Default)]
pub struct CompoundQueue {
    /// Next building index to spawn.
    pub next: u32,
    /// Roots spawned so far, in index order.
    pub roots: Vec<Entity>,
}

/// Progress of the city compounds.
#[derive(Resource, Clone, Debug, Default)]
pub struct CompoundProgress {
    /// Compound roots spawned.
    pub spawned: u32,
    /// Blocks (children without the sentinels) spawned.
    pub blocks: u64,
    /// `PhysicsStep` when the first compound was spawned.
    pub started_step: Option<u64>,
    /// `PhysicsStep` when every spawned root still alive had a native body.
    pub done_step: Option<u64>,
    /// Time since `ProcessStart` at `done_step`.
    pub done_at: Option<Duration>,
    /// The body budget check refused the compounds: none were spawned.
    pub refused: bool,
}

impl CompoundProgress {
    pub fn done(&self) -> bool {
        self.done_step.is_some()
    }
}

#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DestructionSystems {
    /// `FixedUpdate`: city compounds spawn.
    Compounds,
    /// `Update`: hits are queued on the buildings they reach.
    Input,
    /// `FixedPostUpdate`, after the plugin's break pass, before `Advance`: impacts of this tick's
    /// contacts are queued as hits.
    Impacts,
    /// `FixedPostUpdate`, after the plugin's break pass: the destruction state machine.
    Advance,
    /// `FixedPostUpdate`, after `Advance` and its command flush: debris piles at rest are put to
    /// sleep (model D).
    Piles,
}

pub struct DestructionPlugin;

impl Plugin for DestructionPlugin {
    fn build(&self, app: &mut App) {
        let model = app
            .world()
            .get_resource::<DestructionConfig>()
            .expect("DestructionPlugin needs the DestructionConfig of game/destruction.ron")
            .model;
        app.init_resource::<CompoundQueue>()
            .init_resource::<CompoundProgress>()
            .init_resource::<CompoundShapes>()
            .init_resource::<DestructionLog>()
            .init_resource::<ImpactStats>()
            .add_message::<DamageHit>()
            .add_message::<stress::DirectHit>()
            .add_message::<CollapseCue>()
            .init_resource::<CueStats>()
            .init_resource::<cues::CueState>()
            .configure_sets(
                FixedUpdate,
                DestructionSystems::Compounds.before(StandInSystems),
            )
            .configure_sets(
                Update,
                DestructionSystems::Input.after(ProvingGroundSystems::Requests),
            )
            .configure_sets(
                FixedPostUpdate,
                DestructionSystems::Impacts
                    .after(PhysicsSystems::Breakables)
                    .before(DestructionSystems::Advance),
            )
            .configure_sets(
                FixedPostUpdate,
                DestructionSystems::Advance
                    .after(PhysicsSystems::Breakables)
                    .after(arm_breakables),
            )
            .add_systems(
                FixedUpdate,
                spawn_city_compounds
                    .in_set(DestructionSystems::Compounds)
                    .run_if(resource_exists::<CityProgress>),
            )
            // No `run_if`: the readers drain every frame and tick.
            .add_systems(Update, enqueue_hits.in_set(DestructionSystems::Input));
        match model {
            DestructionModel::C => {
                app.add_systems(
                    FixedPostUpdate,
                    (
                        queue_impacts.in_set(DestructionSystems::Impacts),
                        advance_destruction.in_set(DestructionSystems::Advance),
                    ),
                );
            }
            DestructionModel::D => {
                assert!(
                    app.world().contains_resource::<stress::StressSetup>(),
                    "model D needs the StressSetup of game/stress.ron"
                );
                let cfg = &app.world().resource::<stress::StressSetup>().0;
                let lanes = cfg.gravity_lanes;
                // Generated and cooked once here: no break builds or cooks a hull.
                let library = (cfg.fragment.mode == ::stress::FragmentMode::Pattern)
                    .then(|| stress::PieceLibrary::new(&cfg.fragment.patterns));
                if let Some(library) = library {
                    info!(
                        "fracture patterns: {} patterns, {} cells, generated in {:.1} ms, hulls cooked in {:.1} ms",
                        library.patterns.patterns.len(),
                        library.cell_count(),
                        library.generate_ms,
                        library.cook_ms
                    );
                    app.insert_resource(library);
                }
                app.init_resource::<stress::StressStats>()
                    .insert_resource(stress::GravityLanes::new(lanes))
                    .init_resource::<stress::StressContacts>()
                    .init_resource::<stress::WholeBodyState>()
                    .add_systems(
                        FixedPostUpdate,
                        (
                            stress::record_punchers.before(PhysicsSystems::Prepare),
                            stress::collect_contacts.in_set(DestructionSystems::Impacts),
                            stress::apply_direct_hits
                                .in_set(DestructionSystems::Impacts)
                                .after(stress::collect_contacts)
                                .after(stress::track_island_contacts),
                            stress::track_island_contacts.in_set(DestructionSystems::Impacts),
                            stash_contact_cues
                                .in_set(DestructionSystems::Impacts)
                                .after_ignore_deferred(stress::collect_contacts)
                                .after_ignore_deferred(stress::track_island_contacts)
                                .after_ignore_deferred(stress::apply_direct_hits),
                            derive_cues.after_ignore_deferred(DestructionSystems::Advance),
                        ),
                    )
                    .add_systems(
                        Update,
                        (stress::request_precomputes, stress::land_precomputes)
                            .chain()
                            .after(DestructionSystems::Input),
                    )
                    .add_systems(
                        FixedPostUpdate,
                        (stress::advance::touch_buildings, stress::advance_stress)
                            .chain()
                            .in_set(DestructionSystems::Advance),
                    )
                    // Every model D App, `pile_sleep.mode: Off` included (a no-op then), so the
                    // schedule is the same in every mode.
                    .init_resource::<stress::PileSleep>()
                    .init_resource::<stress::SleptPiles>()
                    .init_resource::<stress::PileSleepStats>()
                    .configure_sets(
                        FixedPostUpdate,
                        DestructionSystems::Piles.after(DestructionSystems::Advance),
                    )
                    .add_systems(
                        FixedPostUpdate,
                        stress::pile_sleep.in_set(DestructionSystems::Piles),
                    );
            }
        }
    }
}
