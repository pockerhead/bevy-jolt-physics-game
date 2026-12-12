//! Reset input (windowed only): F9 clears every proving-ground and thrown box and reloads the city
//! (`destruction::reload_city`: every building, its damage, debris and rubble go, the city is
//! spawned again from its seed).

use crate::destruction::reload_city;
use crate::proving_ground::{ProvingGroundAction, ProvingGroundSystems};
use bevy::prelude::*;

pub struct ResetInputPlugin;

impl Plugin for ResetInputPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, reset_input.in_set(ProvingGroundSystems::Requests));
    }
}

/// On F9: one `ProvingGroundAction::Clear` and a queued city reload.
pub fn reset_input(
    keys: Res<ButtonInput<KeyCode>>,
    mut actions: MessageWriter<ProvingGroundAction>,
    mut commands: Commands,
) {
    if !keys.just_pressed(KeyCode::F9) {
        return;
    }
    actions.write(ProvingGroundAction::Clear);
    commands.queue(reload_city);
    info!("reset: boxes cleared, city reloading");
}
