//! Results and shop screens and a corner flow line (windowed; consumes progression state only).
//! Buttons write the same messages as the debug keys. Plain Bevy defaults: the look and layout
//! are the owner's call on a run. All strings are ASCII (the default font has no Cyrillic).

use super::shop::{HeroId, Progress, ShopConfig};
use super::{
    FightFlow, FlowRequest, LastResult, ProgressionSystems, RecoveredSave, SaveStatus,
    ShopFeedback, ShopRequest,
};
use bevy::prelude::*;
// Shadows the deprecated `bevy::ui::Button` of the prelude.
use bevy::ui_widgets::{Activate, Button};

/// Dim backdrop of the full-screen screens (look placeholder until the owner's run).
const OVERLAY: Color = Color::srgba(0.0, 0.0, 0.0, 0.75);

/// Shop texts that follow `Progress` and `ShopFeedback`.
#[derive(Component, Clone, Copy, Debug)]
pub enum ShopText {
    Card(HeroId),
    Wallet,
    Feedback,
}

/// The corner line with the flow state, the wallet and the debug keys.
#[derive(Component, Clone, Copy, Debug)]
pub struct FlowHudText;

pub struct ProgressionUiPlugin;

impl Plugin for ProgressionUiPlugin {
    fn build(&self, app: &mut App) {
        // `PostStartup`: clear of the exclusive startup systems of the other domains.
        app.add_systems(PostStartup, spawn_flow_hud)
            .add_systems(OnEnter(FightFlow::Results), spawn_results_screen)
            .add_systems(OnEnter(FightFlow::Shop), spawn_shop_screen)
            .add_systems(
                Update,
                (
                    refresh_shop
                        .run_if(in_state(FightFlow::Shop))
                        .run_if(shop_changed),
                    update_flow_hud,
                )
                    .chain()
                    .after(ProgressionSystems::Apply),
            );
    }
}

fn shop_changed(progress: Res<Progress>, feedback: Res<ShopFeedback>) -> bool {
    progress.is_changed() || feedback.is_changed()
}

fn screen_root(state: FightFlow) -> impl Bundle {
    (
        Node {
            width: Val::Percent(100.0),
            height: Val::Percent(100.0),
            flex_direction: FlexDirection::Column,
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            row_gap: Val::Px(8.0),
            ..default()
        },
        BackgroundColor(OVERLAY),
        DespawnOnExit(state),
    )
}

/// A button that writes `message` when activated (click, or Enter/Space while focused).
fn spawn_button<M: Message + Clone>(parent: &mut ChildSpawnerCommands, label: &str, message: M) {
    parent
        .spawn((
            Button,
            // The widget does not require a `Node`: without one there is no layout and no hit.
            Node {
                padding: UiRect::all(Val::Px(8.0)),
                ..default()
            },
            children![Text::new(label)],
        ))
        .observe(move |_: On<Activate>, mut writer: MessageWriter<M>| {
            writer.write(message.clone());
        });
}

pub fn spawn_results_screen(
    mut commands: Commands,
    last: Res<LastResult>,
    progress: Res<Progress>,
    status: Res<SaveStatus>,
    recovered: Res<RecoveredSave>,
) {
    let mut lines = Vec::new();
    match &last.0 {
        Some(result) => {
            lines.push(format!("Points: {}", result.points));
            lines.push(format!("Grade: {}", result.grade));
            lines.push(format!(
                "Coolness: {:.1} %",
                result.coolness.permille_f64() / 10.0
            ));
            lines.push("Top moments".to_string());
            if result.moments.is_empty() {
                lines.push("(none)".to_string());
            }
            for m in &result.moments {
                lines.push(format!("{} - {}", m.kind.label(), m.points));
            }
            lines.push("(replays arrive later)".to_string());
        }
        None => lines.push("No fight result".to_string()),
    }
    lines.push(format!("Wallet: {} points", progress.points()));
    if let Some(backup) = &recovered.0 {
        lines.push(format!(
            "Save was unreadable; copy kept at {}",
            backup.display()
        ));
    }
    if let Some(line) = save_line(&status) {
        lines.push(line);
    }
    commands
        .spawn(screen_root(FightFlow::Results))
        .with_children(|p| {
            for line in lines {
                p.spawn(Text::new(line));
            }
            spawn_button(p, "Shop", FlowRequest::OpenShop);
        });
}

/// The save status worth showing; none when the save is fine or off by design. A recovery is
/// shown from `RecoveredSave`, which outlives the first write.
fn save_line(status: &SaveStatus) -> Option<String> {
    match status {
        SaveStatus::Saved
        | SaveStatus::Loaded
        | SaveStatus::Disabled
        | SaveStatus::Fresh
        | SaveStatus::Recovered { .. } => None,
        SaveStatus::Unprotected { reason } => Some(format!("Progress is not saved: {reason}")),
        SaveStatus::WriteFailed(e) => Some(format!("Save failed: {e}")),
    }
}

pub fn spawn_shop_screen(mut commands: Commands, progress: Res<Progress>, shop: Res<ShopConfig>) {
    commands
        .spawn(screen_root(FightFlow::Shop))
        .with_children(|p| {
            p.spawn((Text::new(wallet_text(&progress)), ShopText::Wallet));
            for hero in HeroId::ORDER {
                p.spawn(Node {
                    column_gap: Val::Px(12.0),
                    align_items: AlignItems::Center,
                    ..default()
                })
                .with_children(|row| {
                    row.spawn((
                        Text::new(card_text(hero, &progress, &shop)),
                        ShopText::Card(hero),
                    ));
                    if shop.price(hero).is_some() {
                        spawn_button(row, "Buy", ShopRequest::Buy(hero));
                    }
                });
            }
            p.spawn((Text::new(""), ShopText::Feedback));
            spawn_button(p, "Next boss", FlowRequest::NextBoss);
        });
}

fn wallet_text(progress: &Progress) -> String {
    format!("Wallet: {} points", progress.points())
}

fn card_text(hero: HeroId, progress: &Progress, shop: &ShopConfig) -> String {
    let state = if progress.is_unlocked(hero) {
        "Unlocked".to_string()
    } else {
        let previous = HeroId::ORDER[hero.index() - 1];
        let price = shop.price(hero).unwrap_or_default();
        if progress.is_unlocked(previous) {
            format!("{price} points")
        } else {
            format!("{price} points, locked: buy {} first", previous.name())
        }
    };
    format!("{}: {state}", hero.name())
}

fn feedback_text(feedback: &ShopFeedback) -> String {
    match feedback.0 {
        None => String::new(),
        Some(Ok(hero)) => format!("Unlocked {}", hero.name()),
        Some(Err(e)) => format!("Cannot buy: {e}"),
    }
}

/// Rewrites the shop texts from `Progress` and `ShopFeedback`.
pub fn refresh_shop(
    mut texts: Query<(&mut Text, &ShopText), Without<FlowHudText>>,
    progress: Res<Progress>,
    shop: Res<ShopConfig>,
    feedback: Res<ShopFeedback>,
) {
    for (mut text, marker) in &mut texts {
        text.0 = match *marker {
            ShopText::Card(hero) => card_text(hero, &progress, &shop),
            ShopText::Wallet => wallet_text(&progress),
            ShopText::Feedback => feedback_text(&feedback),
        };
    }
}

pub fn spawn_flow_hud(mut commands: Commands) {
    commands.spawn((
        Text::new(""),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(8.0),
            right: Val::Px(8.0),
            ..default()
        },
        FlowHudText,
    ));
}

pub fn update_flow_hud(
    mut texts: Query<&mut Text, (With<FlowHudText>, Without<ShopText>)>,
    state: Res<State<FightFlow>>,
    progress: Res<Progress>,
) {
    let line = format!(
        "{:?} | {} points | F5 fight, F6 boss down, F7 collapse, F8 hit, F9 reset, LMB throw",
        state.get(),
        progress.points()
    );
    for mut text in &mut texts {
        if text.0 != line {
            text.0 = line.clone();
        }
    }
}
