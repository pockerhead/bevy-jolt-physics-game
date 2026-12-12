//! Punch-through scenes of model D: a thrown ball at a sill panel of seed-42 759 (alone), watched
//! every update (the watch and end laws hold). The ball's depth is its centre's distance past the
//! panel's outer face plane along the throw.

use super::hits::{Target, aim};
use super::{Scene, check_end, watch};
use crate::common::model_c::spawn_tower;
use crate::common::model_d::*;
use crate::common::oracle;
use bevy::prelude::*;
use game::destruction::{BreakCause, CollapseCue, LogEntry};
use game::proving_ground::{ThrowRequest, ThrownBox};
use std::collections::BTreeMap;
use std::sync::Arc;

pub const PUNCH_LAW: &str = "a ball that breaks the facade goes through it";
pub const REBOUND_LAW: &str = "a ball that breaks nothing stays out";

/// Updates a punch scene runs after the throw (the shipped ball reaches the face in ~32).
pub const PUNCH_STEPS: u64 = 160;

/// Updates the slow scene runs after the throw: the 1 m/s ball reaches the face in 32, and then
/// slides down it onto the sills below (a 12 m/s landing that breaks them) after about 1 s more.
pub const SLOW_STEPS: u64 = 64;

#[derive(Clone, Debug, Default)]
pub struct PunchReport {
    pub radius: f32,
    /// Impact-broken bonds and fragment blocks of the building.
    pub broken: usize,
    pub fragments: usize,
    /// Largest and last depth of the ball's centre past the face plane, m.
    pub max_depth: f32,
    pub end_depth: f32,
    /// The ball's position bits after every update.
    pub path: Vec<[u32; 3]>,
    pub laws: Vec<String>,
    /// The collapse cues of the run, the unit throw direction, the step of the ball's first
    /// `ImpactScaled` and the ball's position after every update by step.
    pub cues: Vec<CollapseCue>,
    pub throw: Vec3,
    pub contact_step: Option<u64>,
    pub path_by_step: BTreeMap<u64, Vec3>,
    /// `derive_cues`' wall time after every update, ns.
    pub derive_ns: Vec<u64>,
    pub id: u64,
    /// The step the throw was requested at (the precompute wait before it depends on the pool's
    /// timing).
    pub throw_step: u64,
    /// Building ticks the quiet rule skipped (`StressStats::quiet_skipped`).
    pub quiet_skipped: u64,
}

/// The shipped ball (speed, absorption and Jolt workers overridable) at the level-10 panel of 759.
pub fn punch_scene(
    speed: Option<f32>,
    absorption: Option<f32>,
    workers: Option<u32>,
    run: u64,
) -> PunchReport {
    let mut setup = d_setup();
    if let Some(v) = speed {
        setup.proving_ground.throw.speed = v;
    }
    if let Some(a) = absorption {
        setup.proving_ground.throw.absorption = a;
    }
    if let Some(workers) = workers {
        setup.physics.jobs = game::physics::Jobs::JoltPool { workers };
    }
    let (_, city) = oracle(&setup);
    let s = Arc::new(city[759].clone());
    let speed = setup.proving_ground.throw.speed;
    let radius = setup.proving_ground.throw.radius;
    let mut app = open_d(setup, 1);
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    wait_precompute(&mut app, root);
    let id = stable_id(&app, root);
    let (_, point) = aim(&s, Target::Panel(10)).expect("GATE BROKEN: no panel");
    // `launch_at`, with the gap down to 0.5 m: a slow ball from 4 m out would fall onto the face.
    let direction = s.frame().rotation * Vec3::Z;
    let gap = (0.5 * speed).clamp(0.5, 30.0);
    let t = gap / speed;
    let origin = point - direction * (radius + gap) + Vec3::Y * (0.5 * 9.81 * t * t);
    app.world_mut()
        .write_message(ThrowRequest { origin, direction });
    let throw_step = crate::common::steps(&app);
    let mut scene = Scene {
        app,
        root,
        structure: s,
    };
    let mut r = PunchReport {
        radius,
        max_depth: f32::NEG_INFINITY,
        ..Default::default()
    };
    let mut path = Vec::new();
    let mut path_by_step = BTreeMap::new();
    let mut ball = None;
    let mut derive_ns = Vec::new();
    let w = watch(&mut scene, run, |app| {
        let step = crate::common::steps(app);
        derive_ns.push(cue_stats(app).derive_ns);
        let world = app.world_mut();
        if let Ok((e, t)) = world
            .query_filtered::<(Entity, &Transform), With<ThrownBox>>()
            .single(world)
        {
            path.push(t.translation);
            path_by_step.insert(step, t.translation);
            ball = Some(e);
        }
    });
    r.laws = w.laws;
    r.laws.extend(check_end(&mut scene.app, 0));
    assert!(!path.is_empty(), "GATE BROKEN: the ball never existed");
    let depth = |p: Vec3| (p - point).dot(direction);
    r.max_depth = path.iter().map(|&p| depth(p)).fold(r.max_depth, f32::max);
    r.end_depth = depth(*path.last().expect("path"));
    r.path = path
        .iter()
        .map(|p| p.to_array().map(f32::to_bits))
        .collect();
    r.cues = cues(&scene.app);
    r.throw = direction;
    r.path_by_step = path_by_step;
    r.derive_ns = derive_ns;
    r.id = id;
    r.throw_step = throw_step;
    r.quiet_skipped = stats(&scene.app).quiet_skipped;
    r.contact_step = entries(&scene.app).iter().find_map(|e| match e {
        LogEntry::ImpactScaled { step, impactor, .. } if Some(*impactor) == ball => Some(*step),
        _ => None,
    });
    for e in entries(&scene.app) {
        match e {
            LogEntry::BondBroken {
                building,
                cause: BreakCause::Impact,
                ..
            } if building == id => r.broken += 1,
            LogEntry::Separated {
                building,
                fragments,
                ..
            } if building == id => r.fragments += fragments.len(),
            _ => {}
        }
    }
    println!(
        "GATE punch speed={speed} broken={} fragments={} max_depth={:.2} end_depth={:.2} radius={}",
        r.broken, r.fragments, r.max_depth, r.end_depth, r.radius
    );
    r
}

/// The punch law: the ball broke bonds and fragmented blocks, and its whole body went past the
/// face plane (centre more than a radius past it) instead of stopping at it.
pub fn punch_laws(r: &PunchReport) -> Vec<String> {
    let mut laws = r.laws.clone();
    assert!(
        r.broken > 0 && r.fragments > 0,
        "GATE BROKEN: the ball broke nothing: {r:?}"
    );
    if r.max_depth <= r.radius {
        laws.push(format!(
            "{PUNCH_LAW}: the centre got {:.2} m past the face plane (needs > {})",
            r.max_depth, r.radius
        ));
    }
    laws
}

/// The rebound law: a ball that breaks nothing never gets its centre closer than a radius minus
/// 0.1 m to the face plane.
pub fn rebound_laws(r: &PunchReport) -> Vec<String> {
    let mut laws = r.laws.clone();
    assert!(
        r.max_depth > -r.radius - 0.05,
        "GATE BROKEN: the slow ball never reached the face: {r:?}"
    );
    if r.broken > 0 || r.max_depth > -r.radius + 0.1 {
        laws.push(format!(
            "{REBOUND_LAW}: {} bonds broken, centre {:.2} m past the face plane",
            r.broken, r.max_depth
        ));
    }
    laws
}
