//! The boss loop headless: the flow under a scripted message sequence, no stale or leaked input,
//! the save written after Results and after successful purchases only, startup load and recovery,
//! and the shipped composition.
//!
//! The App runs on a zero-duration clock, so no fixed tick ever runs and message buffers never swap
//! (`TimePlugin` starts the message registry `Waiting`): a reader that stops early or is
//! state-gated sees stale messages on every later run. `assert_buffers_never_swapped` proves the
//! condition held.

use crate::common;

use bevy::prelude::*;
use bevy::state::app::StatesPlugin;
use bevy::time::TimeUpdateStrategy;
// Shadows the deprecated `bevy::ui::Button` of the prelude.
use bevy::ui_widgets::{Activate, Button};
use common::c_setup;
use game::finish_headless;
use game::progression::save;
use game::progression::score::{FightLedger, ScoreEvent, ScoringConfig};
use game::progression::shop::{BuyError, HeroId, Progress, ShopConfig};
use game::progression::ui::{ProgressionUiPlugin, ShopText};
use game::progression::{
    BossDefeated, FightFlow, FlowRequest, LastResult, ProgressionKeysPlugin, ProgressionPlugin,
    RecoveredSave, SaveDirty, SaveStatus, SaveTarget, ShopFeedback, ShopRequest,
};
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

fn app(target: Option<PathBuf>) -> App {
    let mut app = unfinished_app(target);
    finish_headless(&mut app);
    app
}

fn unfinished_app(target: Option<PathBuf>) -> App {
    let setup = c_setup();
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, StatesPlugin))
        // No fixed tick runs, so message buffers never swap (TimePlugin starts `Waiting`): a reader
        // that stops early or is state-gated sees stale messages on every later run.
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO))
        .insert_resource(setup.scoring)
        .insert_resource(setup.shop)
        .insert_resource(SaveTarget(target))
        .add_plugins(ProgressionPlugin);
    app
}

/// Writes messages, then runs the input frame and the `StateTransition` frame.
fn step(app: &mut App, write: impl FnOnce(&mut World)) {
    write(app.world_mut());
    app.update();
    app.update();
}

fn flow(app: &App) -> FightFlow {
    *app.world().resource::<State<FightFlow>>().get()
}

fn progress(app: &App) -> Progress {
    app.world().resource::<Progress>().clone()
}

fn technician_price(app: &App) -> u64 {
    app.world()
        .resource::<ShopConfig>()
        .price(HeroId::Technician)
        .expect("GATE BROKEN: Technician has no price")
}

fn assert_buffers_never_swapped(app: &App, sent_flow_requests: usize) {
    assert_eq!(
        app.world().resource::<Messages<FlowRequest>>().len(),
        sent_flow_requests,
        "GATE BROKEN: message buffers swapped; the stale-message checks lost their power"
    );
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("collapse-progression-{tag}-{}", std::process::id()));
    fs::remove_dir_all(&dir).ok();
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn decode_file(path: &PathBuf) -> Progress {
    let text = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("save {} unreadable: {e}", path.display()));
    save::decode(&text).unwrap_or_else(|e| panic!("save does not decode: {e:?}"))
}

#[test]
fn scripted_flow_sequence() {
    let mut app = app(None);
    app.update();
    assert_eq!(flow(&app), FightFlow::Sandbox);

    step(&mut app, |w| {
        w.write_message(BossDefeated);
    });
    assert_eq!(flow(&app), FightFlow::Sandbox, "BossDefeated in Sandbox");

    step(&mut app, |w| {
        w.write_message(FlowRequest::StartFight);
    });
    assert_eq!(flow(&app), FightFlow::BossFight);

    step(&mut app, |w| {
        w.write_message(ScoreEvent::KillByCollapse);
        w.write_message(ScoreEvent::BuildingCollapsed {
            mass_moved_fraction: 1.0,
        });
        w.write_message(BossDefeated);
    });
    assert_eq!(flow(&app), FightFlow::Results);
    let result = app.world().resource::<LastResult>().0.clone();
    assert_eq!(result.map(|r| r.points), Some(1500 + 1000));
    assert_eq!(progress(&app).points(), 2500);
    assert_eq!(progress(&app).bosses_defeated(), 1);

    step(&mut app, |w| {
        w.write_message(FlowRequest::NextBoss);
    });
    assert_eq!(flow(&app), FightFlow::Results, "NextBoss in Results");

    step(&mut app, |w| {
        w.write_message(FlowRequest::OpenShop);
    });
    assert_eq!(flow(&app), FightFlow::Shop);

    step(&mut app, |w| {
        w.write_message(FlowRequest::NextBoss);
    });
    assert_eq!(flow(&app), FightFlow::BossFight);
    assert_eq!(app.world().resource::<FightLedger>().total(), 0);

    step(&mut app, |w| {
        w.write_message(FlowRequest::OpenShop);
    });
    assert_eq!(flow(&app), FightFlow::BossFight, "OpenShop in BossFight");

    step(&mut app, |w| {
        w.write_message(BossDefeated);
    });
    assert_eq!(flow(&app), FightFlow::Results);
    assert_eq!(progress(&app).bosses_defeated(), 2);

    step(&mut app, |w| {
        w.write_message(FlowRequest::OpenShop);
    });
    step(&mut app, |w| {
        w.write_message(FlowRequest::NextBoss);
    });
    assert_eq!(flow(&app), FightFlow::BossFight);

    // Two inputs in one frame: the first accepted wins, the other must not leak into Results.
    app.world_mut().write_message(BossDefeated);
    app.world_mut().write_message(FlowRequest::OpenShop);
    for _ in 0..3 {
        app.update();
    }
    assert_eq!(
        flow(&app),
        FightFlow::Results,
        "OpenShop leaked past Results"
    );
    assert_buffers_never_swapped(&app, 8);
}

#[test]
fn score_events_outside_a_fight_are_not_counted() {
    let mut app = app(None);
    app.update();
    step(&mut app, |w| {
        w.write_message(ScoreEvent::KillByCollapse);
    });
    step(&mut app, |w| {
        w.write_message(ScoreEvent::KillByCollapse);
        w.write_message(FlowRequest::StartFight);
    });
    app.update();
    assert_eq!(flow(&app), FightFlow::BossFight);
    step(&mut app, |w| {
        w.write_message(BossDefeated);
    });
    assert_eq!(flow(&app), FightFlow::Results);
    let result = app.world().resource::<LastResult>().0.clone();
    assert_eq!(
        result.map(|r| r.points),
        Some(0),
        "score events sent outside the fight were counted"
    );

    // A purchase sent in Results must not apply once the shop opens, though the points suffice.
    let price = technician_price(&app);
    app.insert_resource(Progress::new(price, 1, 1).unwrap());
    step(&mut app, |w| {
        w.write_message(ShopRequest::Buy(HeroId::Technician));
    });
    step(&mut app, |w| {
        w.write_message(FlowRequest::OpenShop);
    });
    app.update();
    assert_eq!(flow(&app), FightFlow::Shop);
    let p = progress(&app);
    assert!(
        !p.is_unlocked(HeroId::Technician),
        "Buy from Results leaked"
    );
    assert_eq!(p.points(), price);
    assert_eq!(app.world().resource::<ShopFeedback>().0, None);

    // Sanity: the same request in the shop buys, so the points did suffice.
    step(&mut app, |w| {
        w.write_message(ShopRequest::Buy(HeroId::Technician));
    });
    let p = progress(&app);
    assert!(p.is_unlocked(HeroId::Technician));
    assert_eq!(p.points(), 0);
    assert_buffers_never_swapped(&app, 2);
}

#[test]
fn results_and_purchases_are_saved() {
    let dir = temp_dir("saved");
    let target = dir.join(save::SAVE_FILE);
    let mut app = app(Some(target.clone()));
    app.update();
    assert_eq!(*app.world().resource::<SaveStatus>(), SaveStatus::Fresh);
    assert!(!target.exists());

    step(&mut app, |w| {
        w.write_message(FlowRequest::StartFight);
    });
    step(&mut app, |w| {
        w.write_message(ScoreEvent::KillByCollapse);
        w.write_message(BossDefeated);
    });
    assert_eq!(flow(&app), FightFlow::Results);
    assert_eq!(decode_file(&target), progress(&app));
    assert_eq!(progress(&app).points(), 1500);
    assert_eq!(*app.world().resource::<SaveStatus>(), SaveStatus::Saved);

    let price = technician_price(&app);
    app.insert_resource(Progress::new(price + 7, 1, 1).unwrap());
    step(&mut app, |w| {
        w.write_message(FlowRequest::OpenShop);
    });
    step(&mut app, |w| {
        w.write_message(ShopRequest::Buy(HeroId::Technician));
    });
    let saved = decode_file(&target);
    assert_eq!(saved, progress(&app));
    assert!(saved.is_unlocked(HeroId::Technician));
    assert_eq!(saved.points(), 7);

    // A failing purchase changes nothing and writes nothing.
    fs::remove_file(&target).unwrap();
    step(&mut app, |w| {
        w.write_message(ShopRequest::Buy(HeroId::Technician));
    });
    assert_eq!(
        app.world().resource::<ShopFeedback>().0,
        Some(Err(BuyError::AlreadyUnlocked))
    );
    assert!(!target.exists(), "a failed purchase wrote the save");
    assert_eq!(*app.world().resource::<SaveStatus>(), SaveStatus::Saved);
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn unprotected_status_blocks_writes() {
    let dir = temp_dir("unprotected");
    let target = dir.join(save::SAVE_FILE);
    let mut app = app(Some(target.clone()));
    app.update();
    app.insert_resource(SaveStatus::Unprotected {
        reason: "test".into(),
    });
    step(&mut app, |w| {
        w.write_message(FlowRequest::StartFight);
    });
    step(&mut app, |w| {
        w.write_message(BossDefeated);
    });
    assert_eq!(flow(&app), FightFlow::Results);
    assert!(!target.exists(), "an unprotected session wrote the save");
    assert!(!app.world().resource::<SaveDirty>().0);
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn startup_loads_existing_save() {
    let dir = temp_dir("load");
    let target = dir.join(save::SAVE_FILE);
    let stored = Progress::new(1234, 2, 3).unwrap();
    save::write_atomic_with(&target, &save::encode(&stored), |_| Ok(())).unwrap();
    let mut app = app(Some(target));
    app.update();
    assert_eq!(progress(&app), stored);
    assert_eq!(*app.world().resource::<SaveStatus>(), SaveStatus::Loaded);
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn startup_with_corrupt_save_keeps_backup() {
    let dir = temp_dir("corrupt");
    let target = dir.join(save::SAVE_FILE);
    let garbage = b"(version: 1, points: banana)".to_vec();
    fs::write(&target, &garbage).unwrap();
    let mut app = app(Some(target.clone()));
    app.update();
    let SaveStatus::Recovered { backup } = app.world().resource::<SaveStatus>().clone() else {
        panic!(
            "expected Recovered, got {:?}",
            app.world().resource::<SaveStatus>()
        );
    };
    assert_eq!(fs::read(&backup).unwrap(), garbage);
    assert_eq!(progress(&app), Progress::fresh());
    assert_eq!(
        fs::read(&target).unwrap(),
        garbage,
        "original moved or changed"
    );
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn purchase_in_the_frame_that_leaves_the_shop_clears_feedback() {
    let mut app = app(None);
    app.update();
    step(&mut app, |w| {
        w.write_message(FlowRequest::StartFight);
    });
    step(&mut app, |w| {
        w.write_message(BossDefeated);
    });
    step(&mut app, |w| {
        w.write_message(FlowRequest::OpenShop);
    });
    assert_eq!(flow(&app), FightFlow::Shop);
    let price = technician_price(&app);
    app.insert_resource(Progress::new(price, 1, 1).unwrap());

    step(&mut app, |w| {
        w.write_message(ShopRequest::Buy(HeroId::Technician));
        w.write_message(FlowRequest::NextBoss);
    });
    assert_eq!(flow(&app), FightFlow::BossFight);
    assert!(
        progress(&app).is_unlocked(HeroId::Technician),
        "purchase lost"
    );
    assert_eq!(progress(&app).points(), 0);
    assert_eq!(
        app.world().resource::<ShopFeedback>().0,
        None,
        "shop feedback leaked into the fight"
    );
}

/// The texts of every UI line in the world.
fn ui_texts(app: &mut App) -> Vec<String> {
    let world = app.world_mut();
    let mut texts = world.query::<&Text>();
    texts.iter(world).map(|t| t.0.clone()).collect()
}

#[test]
fn recovered_save_is_replaced_and_reported_on_results() {
    let dir = temp_dir("recovered-results");
    let target = dir.join(save::SAVE_FILE);
    let garbage = b"(version: 1, points: banana)".to_vec();
    fs::write(&target, &garbage).unwrap();
    let mut app = unfinished_app(Some(target.clone()));
    app.add_plugins(ProgressionUiPlugin);
    finish_headless(&mut app);
    app.update();
    let SaveStatus::Recovered { backup } = app.world().resource::<SaveStatus>().clone() else {
        panic!(
            "GATE BROKEN: expected Recovered at startup, got {:?}",
            app.world().resource::<SaveStatus>()
        );
    };

    step(&mut app, |w| {
        w.write_message(FlowRequest::StartFight);
    });
    step(&mut app, |w| {
        w.write_message(ScoreEvent::KillByCollapse);
        w.write_message(BossDefeated);
    });
    assert_eq!(flow(&app), FightFlow::Results);
    assert_eq!(*app.world().resource::<SaveStatus>(), SaveStatus::Saved);
    assert_eq!(decode_file(&target), progress(&app), "save not replaced");
    assert_eq!(fs::read(&backup).unwrap(), garbage, "backup lost");
    let notice = format!("Save was unreadable; copy kept at {}", backup.display());
    let texts = ui_texts(&mut app);
    assert!(
        texts.contains(&notice),
        "results screen lacks the recovery notice: {texts:?}"
    );
    assert_eq!(
        *app.world().resource::<RecoveredSave>(),
        RecoveredSave(Some(backup.clone()))
    );
    fs::remove_dir_all(&dir).ok();
}

#[test]
fn build_app_has_the_flow_and_no_save_target() {
    let mut app = game::build_app(c_setup());
    finish_headless(&mut app);
    app.update();
    assert_eq!(flow(&app), FightFlow::Sandbox);
    assert_eq!(*app.world().resource::<SaveTarget>(), SaveTarget(None));
    assert_eq!(*app.world().resource::<SaveStatus>(), SaveStatus::Disabled);
}

/// An App with the results and shop screens, after its first frame.
fn ui_app(target: Option<PathBuf>) -> App {
    let mut app = unfinished_app(target);
    app.add_plugins(ProgressionUiPlugin);
    finish_headless(&mut app);
    app.update();
    app
}

fn fight_to_results(app: &mut App) {
    step(app, |w| {
        w.write_message(FlowRequest::StartFight);
    });
    step(app, |w| {
        w.write_message(ScoreEvent::KillByCollapse);
        w.write_message(BossDefeated);
    });
    assert_eq!(flow(app), FightFlow::Results);
}

#[test]
fn write_failure_is_shown_and_the_next_purchase_retries() {
    let dir = temp_dir("write-failed");
    let save_dir = dir.join("collapse");
    let target = save_dir.join(save::SAVE_FILE);
    let mut app = ui_app(Some(target.clone()));
    assert_eq!(*app.world().resource::<SaveStatus>(), SaveStatus::Fresh);
    // A file takes the save directory's name: creating the directory and the write fail.
    fs::write(&save_dir, b"not a dir").unwrap();

    fight_to_results(&mut app);
    let status = app.world().resource::<SaveStatus>().clone();
    let SaveStatus::WriteFailed(error) = status else {
        panic!("GATE BROKEN: expected WriteFailed after Results, got {status:?}");
    };
    let texts = ui_texts(&mut app);
    assert!(
        texts.contains(&format!("Save failed: {error}")),
        "results screen lacks the write failure: {texts:?}"
    );

    // The directory becomes writable; a successful purchase writes again.
    fs::remove_file(&save_dir).unwrap();
    let price = technician_price(&app);
    app.insert_resource(Progress::new(price, 1, 1).unwrap());
    step(&mut app, |w| {
        w.write_message(FlowRequest::OpenShop);
    });
    step(&mut app, |w| {
        w.write_message(ShopRequest::Buy(HeroId::Technician));
    });
    assert_eq!(
        *app.world().resource::<SaveStatus>(),
        SaveStatus::Saved,
        "a write failure turned saving off for the session"
    );
    let saved = decode_file(&target);
    assert!(saved.is_unlocked(HeroId::Technician));
    assert_eq!(saved, progress(&app));
    fs::remove_dir_all(&dir).ok();
}

/// The Buy button in `hero`'s card row.
fn buy_button(app: &mut App, hero: HeroId) -> Entity {
    let world = app.world_mut();
    let mut cards = world.query::<(&ShopText, &ChildOf)>();
    let row = cards
        .iter(world)
        .find(|(m, _)| matches!(m, ShopText::Card(h) if *h == hero))
        .map(|(_, c)| c.parent())
        .unwrap_or_else(|| panic!("GATE BROKEN: no card for {hero:?}"));
    let children: Vec<Entity> = world.get::<Children>(row).unwrap().iter().collect();
    children
        .into_iter()
        .find(|&e| world.get::<Button>(e).is_some())
        .unwrap_or_else(|| panic!("GATE BROKEN: no Buy button for {hero:?}"))
}

fn press(app: &mut App, button: Entity) {
    app.world_mut().trigger(Activate { entity: button });
    app.update();
}

#[test]
fn shop_buttons_buy_in_order_and_refresh_texts() {
    let mut app = ui_app(None);
    fight_to_results(&mut app);
    let shop_button = {
        let world = app.world_mut();
        let mut buttons = world.query_filtered::<Entity, With<Button>>();
        let all: Vec<Entity> = buttons.iter(world).collect();
        assert_eq!(all.len(), 1, "results screen should have one button");
        all[0]
    };
    press(&mut app, shop_button);
    app.update();
    assert_eq!(flow(&app), FightFlow::Shop);
    let shop = app.world().resource::<ShopConfig>().clone();
    let tech = shop.price(HeroId::Technician).unwrap();
    let flyer = shop.price(HeroId::Flyer).unwrap();
    app.insert_resource(Progress::new(tech + flyer, 1, 1).unwrap());
    app.update();

    let flyer_button = buy_button(&mut app, HeroId::Flyer);
    press(&mut app, flyer_button);
    let texts = ui_texts(&mut app);
    assert!(
        texts.contains(&"Cannot buy: buy Technician first".to_string()),
        "{texts:?}"
    );
    assert_eq!(progress(&app).points(), tech + flyer);

    let tech_button = buy_button(&mut app, HeroId::Technician);
    press(&mut app, tech_button);
    let texts = ui_texts(&mut app);
    for line in [
        "Unlocked Technician".to_string(),
        "Technician: Unlocked".to_string(),
        format!("Wallet: {flyer} points"),
        format!("Flyer: {flyer} points"),
    ] {
        assert!(texts.contains(&line), "shop lacks {line:?}: {texts:?}");
    }

    let flyer_button = buy_button(&mut app, HeroId::Flyer);
    press(&mut app, flyer_button);
    let p = progress(&app);
    assert!(p.is_unlocked(HeroId::Flyer));
    assert_eq!(p.points(), 0);
    press(&mut app, flyer_button);
    let texts = ui_texts(&mut app);
    assert!(
        texts.contains(&"Cannot buy: already unlocked".to_string()),
        "{texts:?}"
    );

    step(&mut app, |w| {
        w.write_message(FlowRequest::NextBoss);
    });
    assert_eq!(flow(&app), FightFlow::BossFight);
    let world = app.world_mut();
    let mut shop_texts = world.query::<&ShopText>();
    assert_eq!(shop_texts.iter(world).count(), 0, "shop texts survived");
    let mut buttons = world.query_filtered::<Entity, With<Button>>();
    assert_eq!(buttons.iter(world).count(), 0, "buttons survived");
}

/// Presses `key` for one frame. `MinimalPlugins` has no input plugin, so the test clears it.
fn tap(app: &mut App, key: KeyCode) {
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(key);
    app.update();
    let mut input = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
    input.release(key);
    input.clear();
}

#[test]
fn debug_keys_drive_their_flow_actions() {
    let mut app = unfinished_app(None);
    app.init_resource::<ButtonInput<KeyCode>>()
        .add_plugins(ProgressionKeysPlugin);
    finish_headless(&mut app);
    app.update();

    tap(&mut app, KeyCode::F6);
    app.update();
    assert_eq!(flow(&app), FightFlow::Sandbox, "F6 started a fight");
    tap(&mut app, KeyCode::F5);
    app.update();
    assert_eq!(flow(&app), FightFlow::BossFight, "F5 did not start a fight");

    tap(&mut app, KeyCode::F7);
    tap(&mut app, KeyCode::F8);
    tap(&mut app, KeyCode::F5);
    app.update();
    assert_eq!(flow(&app), FightFlow::BossFight, "F5 ended the fight");
    tap(&mut app, KeyCode::F6);
    app.update();
    assert_eq!(flow(&app), FightFlow::Results, "F6 did not end the fight");

    let cfg = app.world().resource::<ScoringConfig>();
    let points = |ev| cfg.points(ev).unwrap().1;
    let expected = points(ScoreEvent::BuildingCollapsed {
        mass_moved_fraction: 1.0,
    }) + points(ScoreEvent::DirectHit);
    let result = app.world().resource::<LastResult>().0.clone();
    assert_eq!(result.map(|r| r.points), Some(expected), "F7/F8 scores");
}
