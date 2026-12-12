//! The cue driver: reads every `CollapseCue` each frame and activates pooled emitters. An
//! activation sets the emitter's properties, sets its spawner's count, resets it and makes it
//! visible; hanabi spawns the burst at its next spawner tick (`PostUpdate`), or at the first tick
//! once the effect is compiled. Every frame, an emitter whose last burst has run its longest
//! lifetime plus `pool.idle_margin_s` is hidden again (a hidden `WhenVisible` effect is neither
//! simulated nor drawn). It never writes `ParticleEffect` or `Transform`.
//!
//! Packing, per class and frame: activations largest first (stable). One is kept only while the
//! class's live estimate plus its count stays within `live_budget`. A kept one goes to the lowest
//! awake emitter not used this frame with room for it, else to the lowest idle emitter, else it
//! merges into the nearest burst kept this frame within `pool.merge_m`, else it is dropped.

use super::config::{ClassConfig, PoolConfig, VfxSetup};
use super::effects::{DIRECTION, EXTENT, ORIGIN, SCALE, SPEED};
use super::plan::{Activation, EffectClass, activations, class_config};
use crate::destruction::CollapseCue;
use bevy::prelude::*;
use bevy_hanabi::prelude::*;
use std::cmp::Reverse;

/// One pooled emitter: its class and its slot in the class's pool.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct VfxEmitter {
    pub class: EffectClass,
    pub slot: u32,
}

/// The driver's view of one emitter.
#[derive(Clone, Debug, Default)]
pub struct SlotState {
    /// `Time<Virtual>` elapsed (s; the clock hanabi's `Time<EffectSimulation>` follows) until which
    /// the emitter stays visible.
    pub awake_until: f64,
    /// Live estimate: `(expires_at, count)` of each burst still in flight. A burst counts until
    /// its mean lifetime has passed (its particles' lifetimes are uniform in the class range, so
    /// this keeps the expected particle-seconds); its longest lifetime sets `awake_until`.
    pub live: Vec<(f64, u32)>,
}

impl SlotState {
    fn load(&self) -> u32 {
        self.live.iter().map(|&(_, n)| n).sum()
    }
}

/// The emitters' state, indexed by `EffectClass::index`, then by `VfxEmitter::slot`.
#[derive(Resource, Default, Debug)]
pub struct EmitterPools {
    pub slots: [Vec<SlotState>; 3],
}

/// Counters of the driver (not state), indexed by `EffectClass::index`. Every activation a cue
/// asks for ends in exactly one of `activations` (an emitter written), `merged`, `dropped` and
/// `budget_dropped`.
#[derive(Resource, Default, Debug, Clone)]
pub struct VfxStats {
    pub cues: u64,
    pub activations: [u64; 3],
    /// Kept activations with neither a free emitter nor a burst to merge into.
    pub dropped: [u64; 3],
    /// Activations of an emitter whose effect was not compiled yet (kept; they fire once ready).
    pub not_ready: [u64; 3],
    /// Activations merged into a nearer burst kept the same frame.
    pub merged: [u64; 3],
    /// Activations dropped because the class's live estimate would pass `live_budget`.
    pub budget_dropped: [u64; 3],
    /// Largest live estimate after a frame's packing.
    pub peak_live: [u32; 3],
    /// Most emitters awake (visible) after a frame's packing.
    pub peak_awake: [u32; 3],
}

type Emitters<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static VfxEmitter,
        &'static mut EffectProperties,
        &'static mut EffectSpawner,
        &'static mut Visibility,
        Option<&'static CompiledParticleEffect>,
    ),
>;

pub fn activate_emitters(
    mut cues: MessageReader<CollapseCue>,
    setup: Res<VfxSetup>,
    time: Res<Time<Virtual>>,
    mut pools: ResMut<EmitterPools>,
    mut stats: ResMut<VfxStats>,
    mut emitters: Emitters,
) {
    let config = &setup.config;
    let now = time.elapsed_secs_f64();
    let mut wanted: [Vec<Activation>; 3] = Default::default();
    for cue in cues.read() {
        stats.cues += 1;
        for a in activations(cue, config).into_iter().flatten() {
            wanted[a.class.index()].push(a);
        }
    }
    let mut slots: [Vec<(u32, Entity)>; 3] = Default::default();
    for (entity, emitter, ..) in &emitters {
        slots[emitter.class.index()].push((emitter.slot, entity));
    }
    for class in EffectClass::ALL {
        let c = class.index();
        let pool = &mut slots[c];
        pool.sort_unstable();
        let states = &mut pools.slots[c];
        if let Some(&(last, _)) = pool.last()
            && states.len() <= last as usize
        {
            states.resize_with(last as usize + 1, SlotState::default);
        }
        for state in states.iter_mut() {
            state.live.retain(|&(expires_at, _)| expires_at > now);
        }
        let list = std::mem::take(&mut wanted[c]);
        let (kept, tally) = pack(
            list,
            pool,
            states,
            now,
            class_config(class, config),
            &config.pool,
        );
        stats.merged[c] += tally.merged;
        stats.dropped[c] += tally.dropped;
        stats.budget_dropped[c] += tally.budget_dropped;
        for (i, a) in kept {
            let Ok((_, _, mut properties, mut spawner, _, compiled)) = emitters.get_mut(pool[i].1)
            else {
                continue;
            };
            properties.set(ORIGIN, a.origin.into());
            properties.set(DIRECTION, a.direction.into());
            properties.set(EXTENT, a.extent.into());
            properties.set(SPEED, a.speed.into());
            properties.set(SCALE, a.scale.into());
            spawner.settings = spawner.settings.with_count((a.count as f32).into());
            spawner.reset();
            stats.activations[c] += 1;
            if !compiled.is_some_and(CompiledParticleEffect::is_ready) {
                stats.not_ready[c] += 1;
            }
        }
        let mut awake = 0;
        for &(slot, entity) in pool.iter() {
            let on = now < states[slot as usize].awake_until;
            awake += u32::from(on);
            if let Ok((.., mut visibility, _)) = emitters.get_mut(entity) {
                visibility.set_if_neq(if on {
                    Visibility::Visible
                } else {
                    Visibility::Hidden
                });
            }
        }
        let live: u32 = states.iter().map(SlotState::load).sum();
        stats.peak_live[c] = stats.peak_live[c].max(live);
        stats.peak_awake[c] = stats.peak_awake[c].max(awake);
    }
}

#[derive(Default)]
struct Tally {
    merged: u64,
    dropped: u64,
    budget_dropped: u64,
}

/// Packs one class's activations of a frame onto its pool (`pool` sorted by slot): returns the
/// activations to write, by index into `pool`, and updates the slots' wake deadlines and live
/// estimates.
fn pack(
    mut list: Vec<Activation>,
    pool: &[(u32, Entity)],
    states: &mut [SlotState],
    now: f64,
    class: &ClassConfig,
    rules: &PoolConfig,
) -> (Vec<(usize, Activation)>, Tally) {
    // Largest first; the sort is stable, so equal counts keep cue order.
    list.sort_by_key(|a| Reverse(a.count));
    let mut tally = Tally::default();
    let mut live: u32 = states.iter().map(SlotState::load).sum();
    let mut kept: Vec<(usize, Activation)> = Vec::new();
    let (shortest, longest) = (f64::from(class.lifetime.0), f64::from(class.lifetime.1));
    let mean = 0.5 * (shortest + longest);
    for a in list {
        if live + a.count > class.live_budget {
            tally.budget_dropped += 1;
            continue;
        }
        let state = |i: usize| &states[pool[i].0 as usize];
        let awake = |i: usize| now < state(i).awake_until;
        let room = |i: usize| state(i).load() + a.count <= class.capacity;
        let used = |i: usize| kept.iter().any(|&(k, _)| k == i);
        let target = (0..pool.len())
            .find(|&i| awake(i) && !used(i) && room(i))
            .or_else(|| (0..pool.len()).find(|&i| !awake(i) && room(i)));
        if let Some(i) = target {
            let s = &mut states[pool[i].0 as usize];
            s.awake_until = now + longest + f64::from(rules.idle_margin_s);
            s.live.push((now + mean, a.count));
            live += a.count;
            kept.push((i, a));
            continue;
        }
        let nearest = kept
            .iter_mut()
            .map(|(i, k)| (k.origin.distance(a.origin), *i, k))
            .filter(|&(d, ..)| d <= rules.merge_m)
            .min_by(|x, y| x.0.total_cmp(&y.0));
        let Some((d, i, k)) = nearest else {
            tally.dropped += 1;
            continue;
        };
        // This frame's burst is the slot's last live entry; the room excludes it.
        let s = &mut states[pool[i].0 as usize];
        let earlier = s.load() - k.count;
        let count = (k.count + a.count).min(class.capacity - earlier);
        live += count - k.count;
        if let Some(last) = s.live.last_mut() {
            last.1 = count;
        }
        k.count = count;
        k.extent = k.extent.max(d + a.extent);
        k.scale = k.scale.max(a.scale);
        tally.merged += 1;
    }
    (kept, tally)
}
