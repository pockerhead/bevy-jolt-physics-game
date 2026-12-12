//! Busy time of the physics plugin's `info` spans (`oxijolt_bevy_*`) in the windowed perf run.
//!
//! A tracing layer, added under `LogPlugin`'s filter only for `--perf-frames` runs, sums for every
//! known span name the time between each enter and exit and counts the enters. `perf_tick` drains
//! the sums once per fixed tick. `COLLAPSE_PERF_SPANS=off` leaves the layer out (the harness switch
//! that measures the layer's own cost); `RUST_LOG` must keep `info` for `oxijolt_bevy`.

use bevy::log::BoxedLayer;
use bevy::log::tracing::{Subscriber, span};
use bevy::log::tracing_subscriber::layer::{Context, Layer};
use bevy::log::tracing_subscriber::registry::LookupSpan;
use bevy::prelude::*;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// The span names the plugin emits (oxijolt-bevy 394b96f): the ten of the fixed loop in schedule
/// order, the compound build of the worker threads, the two that run around the fixed loop once
/// per frame, and the sleep requests first in `SyncToPhysics` (898b642, appended so the older
/// indices stay).
pub const SPANS: [&str; 14] = [
    "oxijolt_bevy_prepare",
    "oxijolt_bevy_sync_properties",
    "oxijolt_bevy_sync_to",
    "oxijolt_bevy_characters_sync",
    "oxijolt_bevy_characters_update",
    "oxijolt_bevy_step",
    "oxijolt_bevy_sync_from",
    "oxijolt_bevy_interpolation_reconcile",
    "oxijolt_bevy_events",
    "oxijolt_bevy_breakables",
    "oxijolt_bevy_compound_build",
    "oxijolt_bevy_interpolation_restore",
    "oxijolt_bevy_interpolation_ease",
    "oxijolt_bevy_sleep_bodies",
];
/// The slot of an `oxijolt_bevy_*` name that is not in `SPANS`.
pub const OTHER: usize = SPANS.len();
/// Slots: every name of `SPANS` and `OTHER`.
pub const SLOTS: usize = SPANS.len() + 1;
/// Indices into `SPANS` that the tick report uses.
pub const PREPARE: usize = 0;
pub const SYNC_PROPERTIES: usize = 1;
pub const SYNC_TO: usize = 2;
pub const CHARACTERS_SYNC: usize = 3;
pub const CHARACTERS_UPDATE: usize = 4;
pub const STEP: usize = 5;
pub const SYNC_FROM: usize = 6;
pub const INTERPOLATION_RECONCILE: usize = 7;
pub const EVENTS: usize = 8;
pub const BREAKABLES: usize = 9;
pub const COMPOUND_BUILD: usize = 10;
pub const INTERPOLATION_RESTORE: usize = 11;
pub const INTERPOLATION_EASE: usize = 12;
pub const SLEEP_BODIES: usize = 13;

/// The environment variable that turns the layer off (`off`).
const SWITCH_ENV: &str = "COLLAPSE_PERF_SPANS";
const PREFIX: &str = "oxijolt_bevy_";

/// Busy nanoseconds and enters per slot since the last drain.
pub type SpanSums = [(u64, u32); SLOTS];

/// The sums the layer writes, shared with the App.
#[derive(Resource, Clone, Debug, Default)]
pub struct SpanTimes(pub Arc<Mutex<SpanSums>>);

impl SpanTimes {
    /// The sums since the last drain, reset to zero.
    pub fn drain(&self) -> SpanSums {
        std::mem::replace(
            &mut *self.0.lock().expect("span sums lock"),
            [(0, 0); SLOTS],
        )
    }
}

/// The instant a span was entered, kept in its extensions (per span, so spans of worker threads
/// stay apart).
struct Entered(Instant);

/// Sums the busy time of `oxijolt_bevy_*` spans into its slots.
pub struct SpanLayer(Arc<Mutex<SpanSums>>);

fn slot(name: &str) -> usize {
    SPANS.iter().position(|&s| s == name).unwrap_or(OTHER)
}

impl<S> Layer<S> for SpanLayer
where
    S: Subscriber + for<'a> LookupSpan<'a>,
{
    fn on_enter(&self, id: &span::Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else {
            return;
        };
        if span.name().starts_with(PREFIX) {
            span.extensions_mut().replace(Entered(Instant::now()));
        }
    }

    fn on_exit(&self, id: &span::Id, ctx: Context<'_, S>) {
        let Some(span) = ctx.span(id) else {
            return;
        };
        let Some(Entered(at)) = span.extensions_mut().remove::<Entered>() else {
            return;
        };
        let ns = u64::try_from(at.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let mut sums = self.0.lock().expect("span sums lock");
        let s = &mut sums[slot(span.name())];
        s.0 = s.0.saturating_add(ns);
        s.1 = s.1.saturating_add(1);
    }
}

/// `LogPlugin::custom_layer` of the perf run: the layer, with its sums inserted as `SpanTimes`;
/// `None` with `COLLAPSE_PERF_SPANS=off`.
pub fn layer(app: &mut App) -> Option<BoxedLayer> {
    if std::env::var(SWITCH_ENV).is_ok_and(|v| v == "off") {
        return None;
    }
    let sums = Arc::new(Mutex::new([(0, 0); SLOTS]));
    app.insert_resource(SpanTimes(Arc::clone(&sums)));
    Some(Box::new(SpanLayer(sums)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::log::tracing::{info_span, subscriber};
    use bevy::log::tracing_subscriber::{layer::SubscriberExt, registry};
    use std::time::Duration;

    #[test]
    fn plugin_spans_are_summed_per_name_and_others_ignored() {
        let sums = Arc::new(Mutex::new([(0, 0); SLOTS]));
        let times = SpanTimes(Arc::clone(&sums));
        let subscriber = registry().with(SpanLayer(sums));
        subscriber::with_default(subscriber, || {
            for _ in 0..3 {
                let _span = info_span!("oxijolt_bevy_step").entered();
                std::thread::sleep(Duration::from_millis(2));
            }
            let _span = info_span!("game_other").entered();
            std::thread::sleep(Duration::from_millis(1));
        });
        let got = times.drain();
        assert_eq!(got[STEP].1, 3, "{got:?}");
        assert!(got[STEP].0 >= 6_000_000, "{got:?}");
        assert_eq!(got[OTHER], (0, 0), "a non-plugin span has no slot");
        let rest: u32 = got
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != STEP)
            .map(|(_, s)| s.1)
            .sum();
        assert_eq!(rest, 0, "{got:?}");
        assert_eq!(times.drain(), [(0, 0); SLOTS], "a drain resets the sums");
    }
}
