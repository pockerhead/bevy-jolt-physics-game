//! On-screen and logged frame timing (windowed only).
//!
//! Every frame records three wall times: the frame (`Time<Real>` delta, the whole loop including
//! extract, render handoff and present), the update (`First` to `Last` of the main schedule) and the
//! fixed ticks run inside it (`FixedFirst` to `FixedLast`, summed). A frame over [`FRAME_BUDGET_MS`]
//! is a spike: it is logged at once with its split, and counted. Once per second the HUD (top left,
//! F3 hides it) and the log get the window's fps, average and worst frame, update and tick times,
//! and the debris: the fragment pieces that count against the cap and how many of them are awake
//! (counted once per summary).

use crate::destruction::stress::{BuildingStress, FragmentBody};
use bevy::prelude::*;
use oxijolt_bevy::oxijolt::BodyPose;
use oxijolt_bevy::{JoltEntities, JoltWorld};
use std::time::Instant;

/// The 60 Hz frame budget.
pub const FRAME_BUDGET_MS: f32 = 1000.0 / 60.0;
/// Length of one summary window.
const WINDOW_S: f32 = 1.0;

pub struct FrameHudPlugin;

impl Plugin for FrameHudPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<FrameClock>()
            .init_resource::<FrameWindow>()
            .add_systems(Startup, spawn_hud)
            .add_systems(First, open_update)
            .add_systems(FixedFirst, open_tick)
            .add_systems(FixedLast, close_tick)
            .add_systems(Last, (close_frame, toggle_hud));
    }
}

#[derive(Resource, Default)]
struct FrameClock {
    update_start: Option<Instant>,
    tick_start: Option<Instant>,
    ticks: u32,
    tick_ms: f32,
    /// The previous frame's update time, reported with the frame whose delta covers it.
    last_update_ms: f32,
    last_ticks: u32,
    last_tick_ms: f32,
}

/// One frame's split, in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameSample {
    pub frame_ms: f32,
    pub update_ms: f32,
    pub ticks: u32,
    pub tick_ms: f32,
}

/// The current summary window.
#[derive(Resource, Default, Debug)]
pub struct FrameWindow {
    elapsed_s: f32,
    samples: Vec<FrameSample>,
}

/// What one window shows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameSummary {
    pub fps: f32,
    pub frame_avg_ms: f32,
    pub frame_max_ms: f32,
    pub update_avg_ms: f32,
    pub update_max_ms: f32,
    pub tick_avg_ms: f32,
    pub tick_max_ms: f32,
    pub over_budget: usize,
    /// Fragment pieces against `max_destruction_bodies` and of them awake, at the summary.
    pub debris_live: u32,
    pub debris_awake: u32,
}

impl FrameWindow {
    /// Adds a frame; returns the summary when the window is full, and starts the next one.
    pub fn push(&mut self, s: FrameSample) -> Option<FrameSummary> {
        self.elapsed_s += s.frame_ms / 1000.0;
        self.samples.push(s);
        if self.elapsed_s < WINDOW_S {
            return None;
        }
        let summary = summarize(&self.samples, self.elapsed_s);
        self.samples.clear();
        self.elapsed_s = 0.0;
        Some(summary)
    }
}

fn summarize(samples: &[FrameSample], elapsed_s: f32) -> FrameSummary {
    let n = samples.len().max(1) as f32;
    let avg = |f: fn(&FrameSample) -> f32| samples.iter().map(f).sum::<f32>() / n;
    let max = |f: fn(&FrameSample) -> f32| samples.iter().map(f).fold(0.0, f32::max);
    // The tick average is per fixed tick, not per frame.
    let ticks: u32 = samples.iter().map(|s| s.ticks).sum();
    let tick_total: f32 = samples.iter().map(|s| s.tick_ms).sum();
    FrameSummary {
        fps: samples.len() as f32 / elapsed_s.max(f32::EPSILON),
        frame_avg_ms: avg(|s| s.frame_ms),
        frame_max_ms: max(|s| s.frame_ms),
        update_avg_ms: avg(|s| s.update_ms),
        update_max_ms: max(|s| s.update_ms),
        tick_avg_ms: if ticks == 0 {
            0.0
        } else {
            tick_total / ticks as f32
        },
        tick_max_ms: max(|s| {
            if s.ticks == 0 {
                0.0
            } else {
                s.tick_ms / s.ticks as f32
            }
        }),
        over_budget: samples
            .iter()
            .filter(|s| s.frame_ms > FRAME_BUDGET_MS)
            .count(),
        debris_live: 0,
        debris_awake: 0,
    }
}

fn summary_line(s: &FrameSummary) -> String {
    format!(
        "{:.0} fps | frame {:.1} / max {:.1} ms | update {:.1} / {:.1} ms | tick {:.1} / {:.1} ms | >16.6 ms: {} | debris {} live, {} awake",
        s.fps,
        s.frame_avg_ms,
        s.frame_max_ms,
        s.update_avg_ms,
        s.update_max_ms,
        s.tick_avg_ms,
        s.tick_max_ms,
        s.over_budget,
        s.debris_live,
        s.debris_awake
    )
}

#[derive(Component)]
struct FrameHudText;

fn spawn_hud(mut commands: Commands) {
    commands.spawn((
        Text::new(""),
        TextFont::from_font_size(14.0),
        Node {
            position_type: PositionType::Absolute,
            top: Val::Px(8.0),
            left: Val::Px(8.0),
            ..default()
        },
        FrameHudText,
    ));
}

fn open_update(mut c: ResMut<FrameClock>) {
    c.update_start = Some(Instant::now());
    c.ticks = 0;
    c.tick_ms = 0.0;
}

fn open_tick(mut c: ResMut<FrameClock>) {
    c.tick_start = Some(Instant::now());
}

fn close_tick(mut c: ResMut<FrameClock>) {
    if let Some(start) = c.tick_start.take() {
        c.ticks += 1;
        c.tick_ms += start.elapsed().as_secs_f32() * 1000.0;
    }
}

/// What the summary counts the debris from.
type DebrisCount<'w, 's> = (
    Query<'w, 's, &'static BuildingStress>,
    Option<Res<'w, JoltWorld>>,
    JoltEntities<'w, 's>,
    Query<'w, 's, (), With<FragmentBody>>,
    Local<'s, Vec<BodyPose>>,
);

/// Live fragment pieces (what counts against the cap) and the awake ones among them.
fn count_debris(debris: &mut DebrisCount) -> (u32, u32) {
    let (stresses, world, entities, pieces, poses) = debris;
    let live: usize = stresses.iter().map(BuildingStress::live_pieces).sum();
    let Some(world) = world else {
        return (live as u32, 0);
    };
    world.active_body_poses_into(poses);
    let awake = poses
        .iter()
        .filter(|p| entities.entity_of(p.id).is_some_and(|e| pieces.contains(e)))
        .count();
    (live as u32, awake as u32)
}

fn close_frame(
    time: Res<Time<Real>>,
    frame: Res<bevy::diagnostic::FrameCount>,
    mut c: ResMut<FrameClock>,
    mut window: ResMut<FrameWindow>,
    mut texts: Query<&mut Text, With<FrameHudText>>,
    mut debris: DebrisCount,
) {
    // This frame's delta spans the previous frame's update and render; report it with that update.
    let sample = FrameSample {
        frame_ms: time.delta_secs() * 1000.0,
        update_ms: c.last_update_ms,
        ticks: c.last_ticks,
        tick_ms: c.last_tick_ms,
    };
    if let Some(start) = c.update_start.take() {
        c.last_update_ms = start.elapsed().as_secs_f32() * 1000.0;
    }
    c.last_ticks = c.ticks;
    c.last_tick_ms = c.tick_ms;
    if sample.frame_ms <= 0.0 {
        return;
    }
    if sample.frame_ms > FRAME_BUDGET_MS {
        info!(
            "FRAME spike #{}: frame {:.1} ms = update {:.1} ms ({} ticks, {:.1} ms) + outside update {:.1} ms",
            frame.0,
            sample.frame_ms,
            sample.update_ms,
            sample.ticks,
            sample.tick_ms,
            (sample.frame_ms - sample.update_ms).max(0.0)
        );
    }
    if let Some(mut summary) = window.push(sample) {
        (summary.debris_live, summary.debris_awake) = count_debris(&mut debris);
        let line = summary_line(&summary);
        info!("FRAME {line}");
        for mut text in &mut texts {
            text.0 = line.replace(" | ", "\n");
        }
    }
}

fn toggle_hud(
    keys: Res<ButtonInput<KeyCode>>,
    mut huds: Query<&mut Visibility, With<FrameHudText>>,
) {
    if !keys.just_pressed(KeyCode::F3) {
        return;
    }
    for mut v in &mut huds {
        *v = match *v {
            Visibility::Hidden => Visibility::Inherited,
            _ => Visibility::Hidden,
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(frame_ms: f32, update_ms: f32, ticks: u32, tick_ms: f32) -> FrameSample {
        FrameSample {
            frame_ms,
            update_ms,
            ticks,
            tick_ms,
        }
    }

    #[test]
    fn a_window_closes_after_one_second_and_counts_spikes() {
        let mut w = FrameWindow::default();
        // 58 frames of 10 ms: 0.58 s, still open.
        for _ in 0..58 {
            assert!(w.push(frame(10.0, 4.0, 1, 2.0)).is_none());
        }
        // A 500 ms spike crosses one second and closes the window.
        let s = w
            .push(frame(500.0, 450.0, 4, 400.0))
            .expect("1.08 s closes the window");
        assert_eq!(s.over_budget, 1);
        assert_eq!(s.frame_max_ms, 500.0);
        assert_eq!(s.tick_max_ms, 100.0);
    }

    #[test]
    fn summary_reports_fps_worst_frame_and_per_tick_time() {
        let samples = [
            frame(10.0, 4.0, 1, 2.0),
            frame(10.0, 4.0, 0, 0.0),
            frame(30.0, 20.0, 3, 15.0),
        ];
        let s = summarize(&samples, 0.05);
        assert_eq!(s.fps, 60.0);
        assert_eq!(s.frame_max_ms, 30.0);
        assert_eq!(s.update_max_ms, 20.0);
        assert_eq!(s.over_budget, 1);
        // 17 ms over 4 ticks; the worst frame's ticks took 5 ms each.
        assert_eq!(s.tick_avg_ms, 17.0 / 4.0);
        assert_eq!(s.tick_max_ms, 5.0);
        let line = summary_line(&FrameSummary {
            debris_live: 4096,
            debris_awake: 312,
            ..s
        });
        assert!(line.ends_with("| debris 4096 live, 312 awake"), "{line}");
    }

    #[test]
    fn the_window_resets_after_a_summary() {
        let mut w = FrameWindow::default();
        let first = w
            .push(frame(1000.0, 1.0, 1, 1.0))
            .expect("one 1 s frame fills the window");
        assert_eq!(first.over_budget, 1);
        assert!(w.push(frame(10.0, 1.0, 1, 1.0)).is_none());
    }
}
