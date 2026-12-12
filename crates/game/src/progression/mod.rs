//! Boss-fight progression: scoring and grade E–SSS (`score`), the hero shop (`shop`), saved
//! progress (`save`), the fight flow and its systems (here) and the windowed screens (`ui`).
//!
//! Coolness (exact integers, `assets/game/scoring.ron`): each score event becomes integer points;
//! with per-kind totals `p_k` and `cool_permille_k`, `N = sum p_k * cool_permille_k`,
//! `D = max(sum p_k, min_denominator)`. The grade is the highest of D..SSS with
//! `N >= threshold_permille * D`, else E. The raw sum is the wallet, not the grade.
//!
//! Flow (`next_flow`): Sandbox --StartFight--> BossFight --BossDefeated--> Results --OpenShop-->
//! Shop --NextBoss--> BossFight; every other input is ignored. Of the inputs of one frame the first
//! accepted one wins (`BossDefeated` before `FlowRequest`s); the rest are discarded.
//!
//! Every reader drains each frame and is scheduled each frame; a state `run_if` on a reader counts
//! stale messages. Score events count only in `BossFight`, purchases only in `Shop`.
//!
//! Save policy: the file is loaded in `PreStartup` and written atomically after Results and after
//! each successful purchase. Without a target (`SaveTarget(None)`, every test App) progress lives in
//! memory. A corrupt or newer file is backed up and the game continues fresh; if the backup fails,
//! saving stays off for the session (`SaveStatus::Unprotected`).

pub mod save;
pub mod score;
pub mod shop;
pub mod ui;

use bevy::prelude::*;
use save::LoadOutcome;
use score::{FightLedger, FightResult, ScoreEvent, ScoringConfig};
use shop::{BuyError, HeroId, Progress, ShopConfig};
use std::path::PathBuf;

/// Where the game is in the boss loop.
#[derive(States, Default, Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FightFlow {
    #[default]
    Sandbox,
    BossFight,
    Results,
    Shop,
}

/// The boss of the current fight fell. For now sent by a debug key or a test; monsters taking
/// damage send it later.
#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub struct BossDefeated;

/// A player request to move through the loop (UI buttons, debug keys).
#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowRequest {
    StartFight,
    OpenShop,
    NextBoss,
}

#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShopRequest {
    Buy(HeroId),
}

/// The settled result of the last fight, shown on the results screen.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct LastResult(pub Option<FightResult>);

/// The outcome of the last purchase request in this shop visit.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShopFeedback(pub Option<Result<HeroId, BuyError>>);

/// The save file; `None` keeps progress in memory. Only the binary sets the platform path.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct SaveTarget(pub Option<PathBuf>);

#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub enum SaveStatus {
    /// No save target.
    #[default]
    Disabled,
    /// No file at startup.
    Fresh,
    Loaded,
    /// The file at startup was unusable and was copied to `backup`.
    Recovered {
        backup: PathBuf,
    },
    /// The file at startup could not be read or backed up: no writes this session.
    Unprotected {
        reason: String,
    },
    Saved,
    WriteFailed(String),
}

/// The backup of an unusable save found at startup; kept for the whole session, unlike `SaveStatus`.
#[derive(Resource, Clone, Debug, Default, PartialEq, Eq)]
pub struct RecoveredSave(pub Option<PathBuf>);

/// Progress changed and must be written.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SaveDirty(pub bool);

#[derive(SystemSet, Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ProgressionSystems {
    /// Input that writes progression messages.
    Requests,
    /// The ordered chain that reads them.
    Apply,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FlowInput {
    StartFight,
    BossDefeated,
    OpenShop,
    NextBoss,
}

impl From<FlowRequest> for FlowInput {
    fn from(r: FlowRequest) -> Self {
        match r {
            FlowRequest::StartFight => FlowInput::StartFight,
            FlowRequest::OpenShop => FlowInput::OpenShop,
            FlowRequest::NextBoss => FlowInput::NextBoss,
        }
    }
}

/// The flow table: the state `input` leads to from `current`, or `None` if it is ignored there.
pub fn next_flow(current: FightFlow, input: FlowInput) -> Option<FightFlow> {
    match (current, input) {
        (FightFlow::Sandbox, FlowInput::StartFight) => Some(FightFlow::BossFight),
        (FightFlow::BossFight, FlowInput::BossDefeated) => Some(FightFlow::Results),
        (FightFlow::Results, FlowInput::OpenShop) => Some(FightFlow::Shop),
        (FightFlow::Shop, FlowInput::NextBoss) => Some(FightFlow::BossFight),
        _ => None,
    }
}

/// Flow, scoring, shop and save; headless and windowed. Needs `ScoringConfig`, `ShopConfig` and
/// `SaveTarget` resources and `StatesPlugin`.
pub struct ProgressionPlugin;

impl Plugin for ProgressionPlugin {
    fn build(&self, app: &mut App) {
        app.init_state::<FightFlow>()
            .add_message::<ScoreEvent>()
            .add_message::<BossDefeated>()
            .add_message::<FlowRequest>()
            .add_message::<ShopRequest>()
            .insert_resource(Progress::fresh())
            .init_resource::<FightLedger>()
            .init_resource::<SaveDirty>()
            .init_resource::<SaveStatus>()
            .init_resource::<RecoveredSave>()
            .init_resource::<LastResult>()
            .init_resource::<ShopFeedback>()
            .configure_sets(
                Update,
                ProgressionSystems::Requests.before(ProgressionSystems::Apply),
            )
            .add_systems(PreStartup, load_progress)
            .add_systems(
                Update,
                (
                    record_score_events,
                    // Before `advance_flow`: a purchase in the frame that leaves the shop lands
                    // in this visit and its feedback is cleared with the visit.
                    apply_purchases,
                    advance_flow,
                    write_save.run_if(|dirty: Res<SaveDirty>| dirty.0),
                )
                    .chain()
                    .in_set(ProgressionSystems::Apply),
            );
    }
}

/// Debug keys (window-free): F5 start a fight, F6 the boss falls, F7 a full building collapse,
/// F8 a direct hit. Debug bindings until heroes and monsters exist, not tuning.
pub struct ProgressionKeysPlugin;

impl Plugin for ProgressionKeysPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            Update,
            progression_keys.in_set(ProgressionSystems::Requests),
        );
    }
}

pub fn progression_keys(
    keys: Res<ButtonInput<KeyCode>>,
    mut flow: MessageWriter<FlowRequest>,
    mut defeated: MessageWriter<BossDefeated>,
    mut score: MessageWriter<ScoreEvent>,
) {
    if keys.just_pressed(KeyCode::F5) {
        flow.write(FlowRequest::StartFight);
    }
    if keys.just_pressed(KeyCode::F6) {
        defeated.write(BossDefeated);
    }
    if keys.just_pressed(KeyCode::F7) {
        score.write(ScoreEvent::BuildingCollapsed {
            mass_moved_fraction: 1.0,
        });
    }
    if keys.just_pressed(KeyCode::F8) {
        score.write(ScoreEvent::DirectHit);
    }
}

/// Reads the save file, if there is a target, into `Progress` and `SaveStatus`.
pub fn load_progress(
    target: Res<SaveTarget>,
    mut progress: ResMut<Progress>,
    mut status: ResMut<SaveStatus>,
    mut recovered: ResMut<RecoveredSave>,
) {
    let Some(path) = &target.0 else {
        *progress = Progress::fresh();
        *status = SaveStatus::Disabled;
        return;
    };
    let (loaded, new_status) = match save::load_save(path) {
        LoadOutcome::Fresh => (Progress::fresh(), SaveStatus::Fresh),
        LoadOutcome::Loaded(p) => (p, SaveStatus::Loaded),
        LoadOutcome::Recovered { reason, backup } => {
            warn!(
                "save {}: {reason}; kept a copy at {}, starting fresh",
                path.display(),
                backup.display()
            );
            recovered.0 = Some(backup.clone());
            (Progress::fresh(), SaveStatus::Recovered { backup })
        }
        LoadOutcome::Unprotected { reason } => {
            warn!(
                "save {}: {reason}; no backup possible, progress will not be saved this session",
                path.display()
            );
            (Progress::fresh(), SaveStatus::Unprotected { reason })
        }
    };
    *progress = loaded;
    *status = new_status;
}

/// Adds score events to the ledger during a fight; drops them in every other state.
pub fn record_score_events(
    state: Res<State<FightFlow>>,
    mut events: MessageReader<ScoreEvent>,
    mut ledger: ResMut<FightLedger>,
    cfg: Res<ScoringConfig>,
) {
    let fighting = *state.get() == FightFlow::BossFight;
    for &ev in events.read() {
        if !fighting {
            debug!("score event {ev:?} outside a fight, ignored");
            continue;
        }
        if let Err(e) = ledger.record(ev, &cfg) {
            warn!("score event {ev:?} rejected: {}", e.0);
        }
    }
}

/// Applies the first input of the frame the flow table accepts and discards the rest.
#[expect(
    clippy::too_many_arguments,
    reason = "one transition settles the fight, banks the points and resets the next one"
)]
pub fn advance_flow(
    state: Res<State<FightFlow>>,
    mut next: ResMut<NextState<FightFlow>>,
    mut defeated: MessageReader<BossDefeated>,
    mut requests: MessageReader<FlowRequest>,
    mut ledger: ResMut<FightLedger>,
    cfg: Res<ScoringConfig>,
    mut progress: ResMut<Progress>,
    mut last: ResMut<LastResult>,
    mut feedback: ResMut<ShopFeedback>,
    mut dirty: ResMut<SaveDirty>,
) {
    let current = *state.get();
    let inputs = defeated
        .read()
        .map(|_| FlowInput::BossDefeated)
        .chain(requests.read().map(|&r| FlowInput::from(r)));
    let mut target = None;
    for input in inputs {
        match (target, next_flow(current, input)) {
            (None, Some(to)) => target = Some(to),
            _ => debug!("flow input {input:?} in {current:?} ignored"),
        }
    }
    let Some(to) = target else {
        return;
    };
    match to {
        FightFlow::BossFight => {
            ledger.reset();
            feedback.0 = None;
        }
        FightFlow::Results => {
            let result = ledger.settle(&cfg);
            progress.add_fight(result.points);
            last.0 = Some(result);
            dirty.0 = true;
        }
        FightFlow::Sandbox | FightFlow::Shop => {}
    }
    next.set(to);
}

/// Applies purchase requests in the shop; drops them in every other state.
pub fn apply_purchases(
    state: Res<State<FightFlow>>,
    mut requests: MessageReader<ShopRequest>,
    shop_cfg: Res<ShopConfig>,
    mut progress: ResMut<Progress>,
    mut feedback: ResMut<ShopFeedback>,
    mut dirty: ResMut<SaveDirty>,
) {
    let in_shop = *state.get() == FightFlow::Shop;
    for &request in requests.read() {
        let ShopRequest::Buy(hero) = request;
        if !in_shop {
            debug!("purchase {request:?} outside the shop, ignored");
            continue;
        }
        let outcome = shop::buy(&mut progress, hero, &shop_cfg).map(|_| hero);
        if outcome.is_ok() {
            dirty.0 = true;
        }
        feedback.0 = Some(outcome);
    }
}

/// Writes `Progress` to the save target when it changed, unless saving is off.
pub fn write_save(
    target: Res<SaveTarget>,
    progress: Res<Progress>,
    mut status: ResMut<SaveStatus>,
    mut dirty: ResMut<SaveDirty>,
) {
    dirty.0 = false;
    let Some(path) = &target.0 else {
        return;
    };
    if matches!(
        *status,
        SaveStatus::Disabled | SaveStatus::Unprotected { .. }
    ) {
        return;
    }
    *status = match save::write_atomic_with(path, &save::encode(&progress), |_| Ok(())) {
        Ok(()) => SaveStatus::Saved,
        Err(e) => {
            warn!("save {}: write failed: {e}", path.display());
            SaveStatus::WriteFailed(e.to_string())
        }
    };
}
