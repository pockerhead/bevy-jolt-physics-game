//! Strict loader of `assets/game/session.ron`: the seed and the perf run.

use crate::config::{finite, positive};
use bevy::prelude::Resource;
use serde::Deserialize;

#[derive(Resource, Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionConfig {
    pub seed: u64,
    pub perf: PerfConfig,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PerfConfig {
    /// Frames skipped after render-ready before frame intervals are collected.
    pub warmup_frames: u32,
    /// Seconds from start until the render-ready probe gives up.
    pub render_ready_timeout_s: f32,
    /// Dynamic boxes dropped at `site` when frame sampling starts.
    pub physics_boxes: u32,
    /// Spawn the proving-ground building when sampling starts and report its step time per phase.
    pub building: bool,
    /// Native steps after the spawn before the intact bucket starts (spawn jolt, arming, box batch).
    pub intact_after_steps: u32,
    /// Native steps after the spawn at which the collapse trigger fires; above `intact_after_steps`.
    pub collapse_after_steps: u32,
    /// World (x, z) where the box batch drops and from which the building spawns (plus
    /// `building.offset` of `proving_ground.ron`), m.
    pub site: (f32, f32),
}

impl SessionConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.perf.warmup_frames < 1 {
            return Err(format!(
                "perf.warmup_frames must be >= 1, got {}",
                self.perf.warmup_frames
            ));
        }
        if self.perf.physics_boxes < 1 {
            return Err(format!(
                "perf.physics_boxes must be >= 1, got {}",
                self.perf.physics_boxes
            ));
        }
        finite("perf.site.x", self.perf.site.0)?;
        finite("perf.site.z", self.perf.site.1)?;
        positive(
            "perf.render_ready_timeout_s",
            self.perf.render_ready_timeout_s,
        )
    }
}
