//! The game schedules have no ambiguous systems: every pair of systems with conflicting access is
//! ordered. Checked for both destruction models on the headless composition (with the progression flow) plus the camera modes
//! (window-free part of the windowed camera), the throw input, the progression debug keys and
//! screens, the spider look, the collapse effect driver and the performance probe, with Bevy's
//! ambiguity detection raised to an error.
//! The listed game systems must be in a checked schedule.
//!
//! Pairs that already conflict in the engine-only App (the same Bevy and `oxijolt-bevy` plugins,
//! no game plugin) are not the game's: they are compared by system type and reported, not failed.
//! None of them may involve an `oxijolt-bevy` system: since 76433b3 the plugin's systems pass
//! ambiguity detection on their own (at 55cfa7f they paired with Bevy's message updates in `First`
//! and `FixedPostUpdate`).

use crate::common;

use bevy::ecs::schedule::{
    InternedScheduleLabel, LogLevel, ScheduleBuildError, ScheduleBuildSettings,
    ScheduleBuildWarning, ScheduleLabel, Schedules,
};
use bevy::input::mouse::{
    AccumulatedMouseMotion, AccumulatedMouseScroll, MouseScrollPixelsPerLine,
};
use bevy::prelude::*;
use common::{c_setup, shipped_setup};
use game::building_mesh::{land_mesh_rebuilds, land_sync_rebuilds, request_mesh_rebuilds};
use game::camera::{
    CameraModesPlugin, follow_input, follow_update, orbit_update, proving_ground_keys, toggle_mode,
};
use game::destruction::look::dress_zone_blocks;
use game::destruction::stress::advance::touch_buildings;
use game::destruction::stress::{
    advance_stress, collect_contacts, land_precomputes, record_punchers, request_precomputes,
};
use game::destruction::{
    DestructionModel, advance_destruction, derive_cues, enqueue_hits, queue_impacts,
    spawn_city_compounds, stash_contact_cues,
};
use game::perf::{
    sample_frames, sample_physics_steps, sample_rig_updates, sample_tick, sample_update,
    stamp_tick, stamp_update,
};
use game::progression::ui::{
    ProgressionUiPlugin, refresh_shop, spawn_flow_hud, spawn_results_screen, spawn_shop_screen,
    update_flow_hud,
};
use game::progression::{
    ProgressionKeysPlugin, advance_flow, apply_purchases, load_progress, progression_keys,
    record_score_events, write_save,
};
use game::proving_ground::building::{apply_building_actions, arm_breakables, record_breaks};
use game::proving_ground::throw::{apply_throws, kill_thrown_boxes, stamp_thrown_boxes};
use game::proving_ground::{
    apply_actions, move_stand_in, plough_stand_in, spawn_ground_collider, spawn_stand_in,
};
use game::spider::look::{dress_spiders, pose_spider_parts};
use game::spider::{spawn_spider, walk_spider};
use game::throw_input::{ThrowInputPlugin, throw_input};
use game::vfx::{CollapseVfxDriverPlugin, activate_emitters};
use std::any::TypeId;
use std::collections::{BTreeSet, HashSet};

/// Systems `PerfPlugin` (3) and `PerfScenePlugin` (3) add to `Update`.
const PERF_UPDATE_SYSTEMS: usize = 6;

/// One ambiguous pair: schedule and the two system types, ordered.
type Pair = (String, TypeId, TypeId);

#[test]
fn game_schedules_have_no_ambiguities() {
    let mut engine_app = engine_only_app(true);
    let (engine_pairs, engine_errors, _, engine_types) = initialize_all(&mut engine_app);
    let engine_pairs: BTreeSet<Pair> = engine_pairs.into_iter().collect();
    if !engine_errors.is_empty() {
        println!(
            "engine-only ambiguities (not the game's):\n{}",
            engine_errors.join("\n")
        );
    }
    // The plugin's systems: in the engine-only App, not in the same App without the plugin.
    let (_, _, _, bevy_types) = initialize_all(&mut engine_only_app(false));
    let plugin_types: HashSet<TypeId> = engine_types.difference(&bevy_types).copied().collect();
    assert!(
        !plugin_types.is_empty(),
        "GATE BROKEN: no oxijolt-bevy system in the engine-only App"
    );
    let plugin_pairs = engine_pairs
        .iter()
        .filter(|(_, a, b)| plugin_types.contains(a) || plugin_types.contains(b))
        .count();
    assert!(
        plugin_pairs == 0,
        "{plugin_pairs} engine-only ambiguous pairs involve oxijolt-bevy systems:\n{}",
        engine_errors.join("\n")
    );

    // Both compositions: with the probe its chain orders requests transitively, so a missing
    // order of the camera keys only shows without it.
    let (pairs, errors, update_systems, types) =
        initialize_all(&mut game_app(DestructionModel::C, true));
    assert_no_game_pairs("with perf", &pairs, &errors, &engine_pairs);
    let (pairs, errors, without_perf, _) =
        initialize_all(&mut game_app(DestructionModel::C, false));
    assert_no_game_pairs("without perf", &pairs, &errors, &engine_pairs);
    let (pairs, errors, _, d_types) = initialize_all(&mut game_app(DestructionModel::D, true));
    assert_no_game_pairs("model D with perf", &pairs, &errors, &engine_pairs);
    let (pairs, errors, _, _) = initialize_all(&mut game_app(DestructionModel::D, false));
    assert_no_game_pairs("model D without perf", &pairs, &errors, &engine_pairs);
    let d_required = [
        (
            "touch_buildings",
            IntoSystem::<(), (), _>::system_type_id(&touch_buildings),
        ),
        (
            "advance_stress",
            IntoSystem::<(), (), _>::system_type_id(&advance_stress),
        ),
        (
            "collect_contacts",
            IntoSystem::<(), (), _>::system_type_id(&collect_contacts),
        ),
        (
            "record_punchers",
            IntoSystem::<(), (), _>::system_type_id(&record_punchers),
        ),
        (
            "request_precomputes",
            IntoSystem::<(), (), _>::system_type_id(&request_precomputes),
        ),
        (
            "land_precomputes",
            IntoSystem::<(), (), _>::system_type_id(&land_precomputes),
        ),
        (
            "enqueue_hits",
            IntoSystem::<(), (), _>::system_type_id(&enqueue_hits),
        ),
        (
            "land_sync_rebuilds",
            IntoSystem::<(), (), _>::system_type_id(&land_sync_rebuilds),
        ),
        (
            "dress_zone_blocks",
            IntoSystem::<(), (), _>::system_type_id(&dress_zone_blocks),
        ),
        (
            "stash_contact_cues",
            IntoSystem::<(), (), _>::system_type_id(&stash_contact_cues),
        ),
        (
            "derive_cues",
            IntoSystem::<(), (), _>::system_type_id(&derive_cues),
        ),
    ];
    let d_missing: Vec<&str> = d_required
        .iter()
        .filter(|(_, id)| !d_types.contains(id))
        .map(|(label, _)| *label)
        .collect();
    assert!(
        d_missing.is_empty(),
        "GATE BROKEN: {d_missing:?} not in any checked model D schedule"
    );
    for (label, c_only) in [
        (
            "advance_destruction",
            IntoSystem::<(), (), _>::system_type_id(&advance_destruction),
        ),
        (
            "queue_impacts",
            IntoSystem::<(), (), _>::system_type_id(&queue_impacts),
        ),
    ] {
        assert!(
            !d_types.contains(&c_only),
            "GATE BROKEN: the model D composition runs {label}"
        );
    }
    // The check covers the performance readers it is about.
    assert_eq!(
        update_systems,
        without_perf + PERF_UPDATE_SYSTEMS,
        "GATE BROKEN: the performance systems are not in the checked Update schedule"
    );
    let required = [
        (
            "move_stand_in",
            IntoSystem::<(), (), _>::system_type_id(&move_stand_in),
        ),
        (
            "plough_stand_in",
            IntoSystem::<(), (), _>::system_type_id(&plough_stand_in),
        ),
        (
            "apply_actions",
            IntoSystem::<(), (), _>::system_type_id(&apply_actions),
        ),
        (
            "spawn_ground_collider",
            IntoSystem::<(), (), _>::system_type_id(&spawn_ground_collider),
        ),
        (
            "spawn_stand_in",
            IntoSystem::<(), (), _>::system_type_id(&spawn_stand_in),
        ),
        (
            "follow_input",
            IntoSystem::<(), (), _>::system_type_id(&follow_input),
        ),
        (
            "follow_update",
            IntoSystem::<(), (), _>::system_type_id(&follow_update),
        ),
        (
            "toggle_mode",
            IntoSystem::<(), (), _>::system_type_id(&toggle_mode),
        ),
        (
            "orbit_update",
            IntoSystem::<(), (), _>::system_type_id(&orbit_update),
        ),
        (
            "proving_ground_keys",
            IntoSystem::<(), (), _>::system_type_id(&proving_ground_keys),
        ),
        (
            "apply_throws",
            IntoSystem::<(), (), _>::system_type_id(&apply_throws),
        ),
        (
            "stamp_thrown_boxes",
            IntoSystem::<(), (), _>::system_type_id(&stamp_thrown_boxes),
        ),
        (
            "kill_thrown_boxes",
            IntoSystem::<(), (), _>::system_type_id(&kill_thrown_boxes),
        ),
        (
            "throw_input",
            IntoSystem::<(), (), _>::system_type_id(&throw_input),
        ),
        (
            "apply_building_actions",
            IntoSystem::<(), (), _>::system_type_id(&apply_building_actions),
        ),
        (
            "record_breaks",
            IntoSystem::<(), (), _>::system_type_id(&record_breaks),
        ),
        (
            "arm_breakables",
            IntoSystem::<(), (), _>::system_type_id(&arm_breakables),
        ),
        (
            "sample_physics_steps",
            IntoSystem::<(), (), _>::system_type_id(&sample_physics_steps),
        ),
        (
            "sample_frames",
            IntoSystem::<(), (), _>::system_type_id(&sample_frames),
        ),
        (
            "sample_rig_updates",
            IntoSystem::<(), (), _>::system_type_id(&sample_rig_updates),
        ),
        (
            "stamp_tick",
            IntoSystem::<(), (), _>::system_type_id(&stamp_tick),
        ),
        (
            "sample_tick",
            IntoSystem::<(), (), _>::system_type_id(&sample_tick),
        ),
        (
            "stamp_update",
            IntoSystem::<(), (), _>::system_type_id(&stamp_update),
        ),
        (
            "sample_update",
            IntoSystem::<(), (), _>::system_type_id(&sample_update),
        ),
        (
            "spawn_city_compounds",
            IntoSystem::<(), (), _>::system_type_id(&spawn_city_compounds),
        ),
        (
            "enqueue_hits",
            IntoSystem::<(), (), _>::system_type_id(&enqueue_hits),
        ),
        (
            "queue_impacts",
            IntoSystem::<(), (), _>::system_type_id(&queue_impacts),
        ),
        (
            "advance_destruction",
            IntoSystem::<(), (), _>::system_type_id(&advance_destruction),
        ),
        (
            "request_mesh_rebuilds",
            IntoSystem::<(), (), _>::system_type_id(&request_mesh_rebuilds),
        ),
        (
            "land_mesh_rebuilds",
            IntoSystem::<(), (), _>::system_type_id(&land_mesh_rebuilds),
        ),
        (
            "land_sync_rebuilds",
            IntoSystem::<(), (), _>::system_type_id(&land_sync_rebuilds),
        ),
        (
            "dress_zone_blocks",
            IntoSystem::<(), (), _>::system_type_id(&dress_zone_blocks),
        ),
        (
            "spawn_spider",
            IntoSystem::<(), (), _>::system_type_id(&spawn_spider),
        ),
        (
            "walk_spider",
            IntoSystem::<(), (), _>::system_type_id(&walk_spider),
        ),
        (
            "dress_spiders",
            IntoSystem::<(), (), _>::system_type_id(&dress_spiders),
        ),
        (
            "pose_spider_parts",
            IntoSystem::<(), (), _>::system_type_id(&pose_spider_parts),
        ),
        (
            "load_progress",
            IntoSystem::<(), (), _>::system_type_id(&load_progress),
        ),
        (
            "record_score_events",
            IntoSystem::<(), (), _>::system_type_id(&record_score_events),
        ),
        (
            "advance_flow",
            IntoSystem::<(), (), _>::system_type_id(&advance_flow),
        ),
        (
            "apply_purchases",
            IntoSystem::<(), (), _>::system_type_id(&apply_purchases),
        ),
        (
            "write_save",
            IntoSystem::<(), (), _>::system_type_id(&write_save),
        ),
        (
            "progression_keys",
            IntoSystem::<(), (), _>::system_type_id(&progression_keys),
        ),
        (
            "spawn_results_screen",
            IntoSystem::<(), (), _>::system_type_id(&spawn_results_screen),
        ),
        (
            "spawn_shop_screen",
            IntoSystem::<(), (), _>::system_type_id(&spawn_shop_screen),
        ),
        (
            "refresh_shop",
            IntoSystem::<(), (), _>::system_type_id(&refresh_shop),
        ),
        (
            "spawn_flow_hud",
            IntoSystem::<(), (), _>::system_type_id(&spawn_flow_hud),
        ),
        (
            "update_flow_hud",
            IntoSystem::<(), (), _>::system_type_id(&update_flow_hud),
        ),
        (
            "activate_emitters",
            IntoSystem::<(), (), _>::system_type_id(&activate_emitters),
        ),
    ];
    let missing: Vec<&str> = required
        .iter()
        .filter(|(_, id)| !types.contains(id))
        .map(|(label, _)| *label)
        .collect();
    assert!(
        missing.is_empty(),
        "GATE BROKEN: {missing:?} not in any checked schedule"
    );
}

fn assert_no_game_pairs(
    what: &str,
    pairs: &[Pair],
    errors: &[String],
    engine_pairs: &BTreeSet<Pair>,
) {
    let own = pairs
        .iter()
        .filter(|pair| !engine_pairs.contains(*pair))
        .count();
    assert!(
        own == 0,
        "{what}: {own} ambiguous pairs involve game systems; all ambiguities:
{}",
        errors.join(
            "
"
        )
    );
}

/// The headless game App plus the camera modes and their input resources, the progression keys and
/// screens, the spider look, the destruction look and their material assets, the collapse effect
/// driver (optionally with `PerfPlugin` and the perf scene and tick plugins).
fn game_app(model: DestructionModel, with_perf: bool) -> App {
    let mut setup = shipped_setup();
    setup.destruction.model = model;
    let mut app = game::build_app(setup);
    app.init_asset::<StandardMaterial>()
        .add_plugins((
            CameraModesPlugin,
            ThrowInputPlugin,
            ProgressionKeysPlugin,
            ProgressionUiPlugin,
            game::spider::SpiderLookPlugin,
            game::destruction::DestructionLookPlugin,
            CollapseVfxDriverPlugin,
        ))
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .init_resource::<AccumulatedMouseMotion>()
        .init_resource::<AccumulatedMouseScroll>()
        .init_resource::<MouseScrollPixelsPerLine>();
    if with_perf {
        app.add_plugins((
            game::perf::PerfPlugin,
            game::perf_scene::PerfScenePlugin,
            game::perf_tick::PerfTickPlugin,
        ));
    }
    app
}

/// The engine plugins of the headless `build_app` and the material assets of the spider look,
/// without any game plugin; `oxijolt-bevy` only `with_physics`.
fn engine_only_app(with_physics: bool) -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        bevy::state::app::StatesPlugin,
        TransformPlugin,
        AssetPlugin::default(),
        bevy::mesh::MeshPlugin,
    ))
    .init_asset::<StandardMaterial>()
    // Bevy's transition systems for the game's state are exclusive and unordered among
    // themselves (`run_exit` vs `despawn_entities_on_exit_state`): engine pairs, not the game's.
    .init_state::<game::progression::FightFlow>();
    if with_physics {
        app.add_plugins(game::physics::jolt_plugin(&c_setup().physics));
    }
    app
}

/// Finishes `app` and initializes every main-world schedule with ambiguity detection at error
/// level; returns the ambiguous pairs, the rendered errors, the `Update` system count and the type
/// of every system in any schedule.
fn initialize_all(app: &mut App) -> (Vec<Pair>, Vec<String>, usize, HashSet<TypeId>) {
    game::finish_headless(app);
    app.configure_schedules(ScheduleBuildSettings {
        ambiguity_detection: LogLevel::Error,
        ..default()
    });
    let world = app.world_mut();
    let labels: Vec<InternedScheduleLabel> = world
        .resource::<Schedules>()
        .iter()
        .map(|(_, schedule)| schedule.label())
        .collect();
    let mut pairs = Vec::new();
    let mut errors = Vec::new();
    let mut update_systems = 0;
    let mut types = HashSet::new();
    for label in labels {
        world.schedule_scope(label, |world, schedule| {
            types.extend(
                schedule
                    .graph()
                    .systems
                    .iter()
                    .map(|(_, system, _)| system.system_type()),
            );
            if label == Update.intern() {
                // Before initialization: the added systems, without inserted sync points.
                update_systems = schedule.systems_len();
            }
            let Err(e) = schedule.initialize(world) else {
                return;
            };
            let ScheduleBuildError::Elevated(ScheduleBuildWarning::Ambiguity(ref warning)) = e
            else {
                panic!(
                    "GATE BROKEN: {label:?}: {}",
                    e.to_string(schedule.graph(), world)
                );
            };
            let systems = &schedule.graph().systems;
            let type_of = |key| {
                systems
                    .get(key)
                    .map(|s| s.system().system_type())
                    .unwrap_or_else(|| panic!("GATE BROKEN: {label:?}: unknown system key"))
            };
            for &(a, b, _) in &warning.0.0 {
                let (ta, tb) = (type_of(a), type_of(b));
                pairs.push((format!("{label:?}"), ta.min(tb), ta.max(tb)));
            }
            errors.push(format!(
                "{label:?}: {}",
                e.to_string(schedule.graph(), world)
            ));
        });
    }
    (pairs, errors, update_systems, types)
}
