//! The collapse effect driver, headless: `MinimalPlugins`, the shipped `VfxSetup` (pool numbers
//! edited per law), the cue message and `CollapseVfxDriverPlugin`, with a pool of dust emitters
//! spawned by hand (no hanabi plugin, no GPU). Laws: (a) at most one activation per emitter per
//! frame, the largest bursts kept; (b) a later frame reuses the lowest awake emitter while it has
//! room and wakes the next one only when it is full; (c) without a free emitter a near burst merges
//! (counts summed) and a far one drops; (d) an emitter is hidden before any activation, visible
//! after it and hidden again once its deadline passes; (e) the driver never changes
//! `ParticleEffect` or `Transform`; (f) activations beyond the live budget are dropped and none of
//! their particles reach an emitter.

use crate::common::shipped_setup;
use bevy::ecs::change_detection::Tick;
use bevy::prelude::*;
use bevy::time::TimeUpdateStrategy;
use bevy_hanabi::prelude::*;
use game::destruction::{CollapseCue, CueKind};
use game::vfx::plan::activations;
use game::vfx::{
    CollapseVfxDriverPlugin, EffectClass, VfxConfig, VfxEmitter, VfxSetup, VfxStats, effects,
};
use std::time::Duration;
use structure::Material;

/// Dust emitters in the hand-built pool.
const POOL: u32 = 4;
const D: usize = 0;

fn app(edit: impl FnOnce(&mut VfxConfig)) -> (App, Vec<Entity>) {
    let mut setup = shipped_setup().vfx;
    edit(&mut setup.config);
    assert_eq!(EffectClass::Dust.index(), D, "GATE BROKEN");
    let mut app = App::new();
    app.add_plugins(MinimalPlugins)
        .insert_resource(setup)
        .add_message::<CollapseCue>()
        .add_plugins(CollapseVfxDriverPlugin);
    let spawner = effects::spawner();
    let pool = (0..POOL)
        .map(|slot| {
            app.world_mut()
                .spawn((
                    ParticleEffect::new(Handle::default()),
                    EffectProperties::default(),
                    EffectSpawner::new(&spawner),
                    VfxEmitter {
                        class: EffectClass::Dust,
                        slot,
                    },
                    Transform::IDENTITY,
                ))
                .id()
        })
        .collect();
    app.update();
    (app, pool)
}

fn config(app: &App) -> &VfxConfig {
    &app.world().resource::<VfxSetup>().config
}

/// A concrete Break cue at `position`; its bond count picks the burst size.
fn cue(key: u32, bonds: f32, position: Vec3) -> CollapseCue {
    CollapseCue {
        step: 10,
        kind: CueKind::Break,
        material: Material::Concrete,
        building: 1,
        key,
        position,
        direction: Vec3::X,
        speed: 0.0,
        magnitude: bonds,
        extent: 0.25 * (key + 1) as f32,
    }
}

/// Positions `merge_m` x 10 apart: never merged.
fn far(app: &App, i: u32) -> Vec3 {
    Vec3::new(i as f32 * config(app).pool.merge_m * 10.0, 20.0, -3.0)
}

fn send(app: &mut App, cues: &[CollapseCue]) {
    for c in cues {
        app.world_mut().write_message(c.clone());
    }
    app.update();
}

fn dust_count(app: &App, c: &CollapseCue) -> u32 {
    activations(c, config(app))[D]
        .expect("a Break cue fires dust")
        .count
}

fn origin(app: &App, e: Entity) -> Option<Value> {
    app.world()
        .get::<EffectProperties>(e)
        .unwrap()
        .get_stored(effects::ORIGIN)
}

fn count(app: &App, e: Entity) -> f32 {
    match app
        .world()
        .get::<EffectSpawner>(e)
        .unwrap()
        .settings
        .count()
    {
        CpuValue::Single(n) => n,
        other => panic!("count {other:?}"),
    }
}

fn fired(app: &App, e: Entity) -> bool {
    !app.world().get::<EffectSpawner>(e).unwrap().has_completed()
}

fn visible(app: &App, e: Entity) -> bool {
    match app.world().get::<Visibility>(e).unwrap() {
        Visibility::Visible => true,
        Visibility::Hidden => false,
        Visibility::Inherited => panic!("the driver leaves emitters Inherited"),
    }
}

fn stats(app: &App) -> VfxStats {
    app.world().resource::<VfxStats>().clone()
}

fn change_ticks(app: &App, pool: &[Entity]) -> Vec<(Tick, Tick)> {
    pool.iter()
        .map(|&e| {
            let entity = app.world().entity(e);
            (
                entity.get_change_ticks::<ParticleEffect>().unwrap().changed,
                entity.get_change_ticks::<Transform>().unwrap().changed,
            )
        })
        .collect()
}

/// (a) + (c) + (e): one activation per emitter, the largest kept with their cue's properties; a
/// near extra merges into its neighbour, a far one drops; effect and transform untouched.
#[test]
fn driver_packs_one_activation_per_emitter_merges_near_and_drops_far() {
    let (mut app, pool) = app(|_| {});
    let ticks = change_ticks(&app, &pool);
    for &e in &pool {
        assert!(!fired(&app, e), "GATE BROKEN: an idle emitter is pending");
    }
    let merge_m = config(&app).pool.merge_m;
    // POOL far cues of growing size, then a smaller one near cue 1 and a smaller one far away.
    let mut cues: Vec<CollapseCue> = (0..POOL)
        .map(|i| cue(i, 8.0 + 8.0 * i as f32, far(&app, i)))
        .collect();
    let near_at = far(&app, 1) + Vec3::new(0.0, 0.5 * merge_m, 0.0);
    cues.push(cue(POOL, 2.0, near_at));
    cues.push(cue(POOL + 1, 2.0, far(&app, POOL + 1)));
    let sizes: Vec<u32> = cues.iter().map(|c| dust_count(&app, c)).collect();
    assert!(
        sizes[..POOL as usize].windows(2).all(|w| w[0] < w[1]),
        "GATE BROKEN: the kept cues need distinct, growing dust counts: {sizes:?}"
    );
    assert!(
        sizes[POOL as usize] < sizes[0],
        "GATE BROKEN: the extras must be the smallest"
    );
    send(&mut app, &cues);
    let s = stats(&app);
    assert_eq!(s.cues, u64::from(POOL) + 2);
    assert_eq!(s.activations[D], u64::from(POOL), "{s:?}");
    assert_eq!((s.merged[D], s.dropped[D]), (1, 1), "{s:?}");
    assert_eq!(s.budget_dropped[D], 0, "GATE BROKEN: budget bound: {s:?}");
    assert_eq!(
        s.not_ready[D],
        u64::from(POOL),
        "no compiled effect headless"
    );
    let mut keys = Vec::new();
    for &e in &pool {
        assert!(fired(&app, e), "an activated spawner is reset");
        assert!(visible(&app, e));
        let at = origin(&app, e).expect("an activated emitter has an origin");
        let c = cues[..POOL as usize]
            .iter()
            .find(|c| Value::from(c.position) == at)
            .unwrap_or_else(|| panic!("origin {at:?} is no kept cue's position"));
        let props = app.world().get::<EffectProperties>(e).unwrap();
        let (want_count, want_extent) = if c.key == 1 {
            // The near cue merges into cue 1: counts summed, the sphere grown to cover it.
            let near = &cues[POOL as usize];
            (
                dust_count(&app, c) + sizes[POOL as usize],
                c.extent.max(near_at.distance(c.position) + near.extent),
            )
        } else {
            (dust_count(&app, c), c.extent)
        };
        assert_eq!(count(&app, e), want_count as f32, "cue {}", c.key);
        assert_eq!(
            props.get_stored(effects::EXTENT),
            Some(Value::from(want_extent)),
            "cue {}",
            c.key
        );
        assert_eq!(
            props.get_stored(effects::DIRECTION),
            Some(Value::from(c.direction))
        );
        keys.push(c.key);
    }
    keys.sort_unstable();
    assert_eq!(
        keys,
        (0..POOL).collect::<Vec<_>>(),
        "one emitter per kept cue"
    );
    assert_eq!(
        change_ticks(&app, &pool),
        ticks,
        "the driver changed ParticleEffect or Transform"
    );
}

/// (b): the lowest awake emitter takes later bursts while it has room; the next one wakes only
/// when it is full.
#[test]
fn driver_reuses_the_lowest_awake_emitter_until_it_is_full() {
    let (mut app, pool) = app(|c| {
        let d = &mut c.dust.particles;
        d.capacity = 64;
        d.live_budget = POOL * 64;
    });
    let ticks = change_ticks(&app, &pool);
    let c0 = cue(0, 64.0, far(&app, 0));
    let n = dust_count(&app, &c0);
    assert!(
        2 * n <= 64 && 3 * n > 64,
        "GATE BROKEN: two bursts of {n} must fit and three not"
    );
    for frame in 0..3u32 {
        let c = cue(frame, 64.0, far(&app, frame));
        send(&mut app, std::slice::from_ref(&c));
        let slot = if frame < 2 { 0 } else { 1 };
        assert_eq!(
            origin(&app, pool[slot]),
            Some(Value::from(c.position)),
            "frame {frame}: slot {slot}"
        );
        assert_eq!(count(&app, pool[slot]), n as f32);
        let awake: Vec<bool> = pool.iter().map(|&e| visible(&app, e)).collect();
        let want: Vec<bool> = (0..POOL as usize).map(|i| i <= slot).collect();
        assert_eq!(awake, want, "frame {frame}");
    }
    let s = stats(&app);
    assert_eq!(s.activations[D], 3);
    assert_eq!(s.peak_awake[D], 2);
    assert_eq!(s.peak_live[D], 3 * n);
    assert_eq!(change_ticks(&app, &pool), ticks);
}

/// (d): hidden before any activation, visible from it until the slot's deadline (`lifetime.1 +
/// idle_margin_s` after it), hidden from then on.
#[test]
fn emitters_are_hidden_while_idle() {
    let (mut app, pool) = app(|_| {});
    let step = Duration::from_millis(250);
    app.insert_resource(TimeUpdateStrategy::ManualDuration(step));
    app.update();
    for &e in &pool {
        assert!(!visible(&app, e), "hidden before any activation");
    }
    let c0 = cue(0, 32.0, far(&app, 0));
    send(&mut app, &[c0]);
    let woke = app.world().resource::<Time<Virtual>>().elapsed_secs_f64();
    assert!(woke > 0.0, "GATE BROKEN: virtual time does not advance");
    assert!(visible(&app, pool[0]), "visible once activated");
    assert!(pool[1..].iter().all(|&e| !visible(&app, e)));
    let c = config(&app);
    let deadline = woke + f64::from(c.dust.particles.lifetime.1 + c.pool.idle_margin_s);
    let (mut on, mut off) = (0, 0);
    while app.world().resource::<Time<Virtual>>().elapsed_secs_f64() < deadline + 1.0 {
        app.update();
        let now = app.world().resource::<Time<Virtual>>().elapsed_secs_f64();
        let want = now < deadline;
        assert_eq!(
            visible(&app, pool[0]),
            want,
            "at {now} (deadline {deadline})"
        );
        on += u32::from(want);
        off += u32::from(!want);
    }
    assert!(
        on >= 4 && off >= 2,
        "GATE BROKEN: frames on {on}, off {off}"
    );
}

/// (f): a frame's activations beyond `live_budget` are dropped and none of their particles reach
/// an emitter; a smaller one that still fits is kept.
#[test]
fn activations_beyond_the_live_budget_are_dropped() {
    let (mut app, pool) = app(|c| {
        let d = &mut c.dust.particles;
        d.capacity = 64;
        d.live_budget = 64;
    });
    let big: Vec<CollapseCue> = (0..3).map(|i| cue(i, 64.0, far(&app, i))).collect();
    let small = cue(3, 8.0, far(&app, 3));
    let (nb, ns) = (dust_count(&app, &big[0]), dust_count(&app, &small));
    assert!(
        2 * nb <= 64 && 3 * nb > 64 && 2 * nb + ns <= 64 && ns < nb,
        "GATE BROKEN: two big bursts and the small one must fit, three big not ({nb}, {ns})"
    );
    let mut cues = big.clone();
    cues.push(small);
    send(&mut app, &cues);
    let s = stats(&app);
    assert_eq!(s.budget_dropped[D], 1, "{s:?}");
    assert_eq!(s.activations[D], 3, "{s:?}");
    let total: f32 = pool
        .iter()
        .filter(|&&e| fired(&app, e))
        .map(|&e| count(&app, e))
        .sum();
    assert_eq!(
        total,
        (2 * nb + ns) as f32,
        "no dropped particle reaches an emitter"
    );
    assert!(s.peak_live[D] <= 64, "{s:?}");
    assert!(!fired(&app, pool[3]) && !visible(&app, pool[3]));
}
