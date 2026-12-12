//! Fragment piece scenes of model D (TASK-029 S3b/S3c): an impact watched update by update (the
//! fragment latency of an impact, visual conservation, mass through entities, the native timing of
//! the pieces) and the kill plane of committed pieces with a two-way witness.

use super::hits::{Target, aim, launch_at};
use super::{Scene, check_end, in_flight, watch, watch_until};
use crate::common::model_c::spawn_tower;
use crate::common::model_d::*;
use crate::common::{oracle, steps};
use bevy::prelude::*;
use game::destruction::stress::{FragmentBody, PieceShape};
use game::destruction::{DestructionSystems, LogEntry};
use game::physics::PhysicsConfig;
use game::proving_ground::ThrowRequest;
use oxijolt_bevy::{LinearVelocity, PhysicsStep, PhysicsSystems, RigidBody, Teleport};
use std::collections::BTreeSet;
use std::sync::Arc;

pub const IMPACT_LAT_LAW: &str = "impact fragments in the contact tick";
pub const PIECE_KILL_LAW: &str = "pieces leave with the volume";

/// The shipped box at a level-10 sill panel of seed-42 759 (alone), watched every update: the
/// watch laws (visual conservation, mass through entities, fragment latency, piece native timing,
/// islands fall), the end laws, and the first fragment decision in the step of the first contact.
pub fn impact_watch_scene() -> Vec<String> {
    let setup = d_setup();
    let (_, city) = oracle(&setup);
    let s = Arc::new(city[759].clone());
    let speed = setup.proving_ground.throw.speed;
    let half = setup.proving_ground.throw.radius;
    let mut app = open_d(setup, 1);
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    wait_precompute(&mut app, root);
    let (_, point) = aim(&s, Target::Panel(10)).expect("GATE BROKEN: no panel");
    let (origin, direction) = launch_at(&s, point, speed, half);
    app.world_mut()
        .write_message(ThrowRequest { origin, direction });
    let mut scene = Scene {
        app,
        root,
        structure: s,
    };
    let w = watch(&mut scene, 320, |_| {});
    let mut laws = w.laws.clone();
    // The scene ends once nothing separated is still in flight (the detach laws need outcomes).
    let tail = watch_until(&mut scene, 32, |_| {}, |app| !in_flight(app, root));
    laws.extend(tail.laws);
    laws.extend(check_end(&mut scene.app, 0));
    let log = entries(&scene.app);
    let contact = log.iter().find_map(|e| match e {
        LogEntry::ImpactScaled { step, .. } => Some(*step),
        _ => None,
    });
    let fragment = log.iter().find_map(|e| match e {
        LogEntry::Separated {
            step, fragments, ..
        } if !fragments.is_empty() => Some(*step),
        _ => None,
    });
    println!(
        "GATE impact_watch contact={contact:?} fragment={fragment:?} fragment_decisions={} \
         island_commits={} stats={:?}",
        w.fragment_decisions,
        w.island_commits,
        stats(&scene.app)
    );
    assert!(
        contact.is_some() && w.fragment_decisions >= 1,
        "GATE broken: the box made no contact or no fragments: {w:?}"
    );
    if fragment != contact {
        laws.push(format!(
            "{IMPACT_LAT_LAW}: first contact at step {contact:?}, first fragment decision at {fragment:?}"
        ));
    }
    laws
}

/// The kill volume the witness checks against (the shipped one, read before any sabotage).
#[derive(Resource, Clone, Copy)]
struct PieceVolume {
    depth: f32,
}

/// Committed pieces seen out of the volume, per step: (step, block, piece).
#[derive(Resource, Default)]
struct PieceWitness {
    out: BTreeSet<(u64, u32, u32)>,
}

fn witness_pieces(
    step: Res<PhysicsStep>,
    volume: Res<PieceVolume>,
    mut witness: ResMut<PieceWitness>,
    pieces: Query<(&FragmentBody, &Transform), With<RigidBody>>,
) {
    for (p, t) in &pieces {
        if t.translation.y < -volume.depth {
            witness.out.insert((step.get(), p.block, p.piece));
        }
    }
}

/// t10x2x2 demolished at a level-5 column; once its pieces have bodies, one piece is teleported
/// 0.5 m under the kill plane and one 0.5 m over it. Two-way witness (`FixedPostUpdate`, before
/// `Advance`): every killed piece was out of the volume at its kill step, and every committed piece
/// seen out of the volume was killed at that step, and the piece over the plane outlives the kill
/// of the one under it. Precondition: the witness saw the piece under the plane out.
pub fn piece_kill_scene() -> Vec<String> {
    let setup = d_setup();
    let s = super::hits::synthetic(&setup, 10, (2, 2));
    let depth = setup.destruction.lifetime.kill_depth;
    let mut app = open_d(setup, 1);
    app.insert_resource(PieceVolume { depth })
        .init_resource::<PieceWitness>()
        .add_systems(
            FixedPostUpdate,
            witness_pieces
                .after(PhysicsSystems::Breakables)
                .before(DestructionSystems::Advance),
        );
    let root = spawn_tower(&mut app, Arc::clone(&s), 0);
    wait_precompute(&mut app, root);
    let at = level_point(&s, 5);
    demolish(&mut app, at, Vec3::X, 1.0);
    let id = stable_id(&app, root);
    let committed = |app: &App| {
        entries(app)
            .iter()
            .any(|e| matches!(e, LogEntry::Fragmented { building, .. } if *building == id))
    };
    for _ in 0..16 {
        app.update();
        if committed(&app) {
            break;
        }
    }
    app.update();
    let pieces: Vec<(Entity, u32, u32, Vec3)> = {
        let world = app.world_mut();
        world
            .query_filtered::<(Entity, &FragmentBody, &Transform), With<RigidBody>>()
            .iter(world)
            .map(|(e, p, t)| (e, p.block, p.piece, t.translation))
            .collect()
    };
    assert!(
        pieces.len() >= 2,
        "GATE BROKEN: fewer than two committed pieces: {pieces:?}"
    );
    let (under, over) = (pieces[0], pieces[1]);
    for (piece, y) in [(under, -depth - 0.5), (over, -depth + 0.5)] {
        let p = Vec3::new(piece.3.x + 30.0, y, piece.3.z);
        app.world_mut().entity_mut(piece.0).insert((
            Transform::from_translation(p),
            Teleport,
            LinearVelocity(Vec3::ZERO),
        ));
    }
    let start = steps(&app);
    let mut over_alive_after_kill = None;
    for _ in 0..48 {
        app.update();
        let killed: Vec<(u64, u32, u32)> = kills(&app, id);
        if over_alive_after_kill.is_none()
            && killed.iter().any(|k| (k.1, k.2) == (under.1, under.2))
        {
            over_alive_after_kill = Some(app.world().get_entity(over.0).is_ok());
        }
    }
    let killed = kills(&app, id);
    let witness = &app.world().resource::<PieceWitness>().out;
    let mut laws = Vec::new();
    let unseen: Vec<_> = killed.iter().filter(|k| !witness.contains(k)).collect();
    let missed: Vec<_> = witness.iter().filter(|w| !killed.contains(w)).collect();
    println!(
        "GATE piece_kill start={start} killed={killed:?} witnessed={witness:?} over_alive={over_alive_after_kill:?}"
    );
    // Precondition on the input, not the verdict: the teleported piece under the plane was seen out.
    assert!(
        witness.iter().any(|w| (w.1, w.2) == (under.1, under.2)),
        "GATE broken: the piece teleported under the plane was never seen out of the volume"
    );
    if !unseen.is_empty() || !missed.is_empty() || over_alive_after_kill != Some(true) {
        laws.push(format!(
            "{PIECE_KILL_LAW}: killed but not seen out {unseen:?}; seen out but not killed {missed:?}; piece over the plane alive after the kill under it: {over_alive_after_kill:?}"
        ));
    }
    laws
}

/// The pieces of building `id` killed so far: (step, block, piece).
fn kills(app: &App, id: u64) -> Vec<(u64, u32, u32)> {
    entries(app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::PiecesKilled {
                step,
                building,
                pieces,
            } if *building == id => {
                Some(pieces.iter().map(|p| (*step, p.0, p.1)).collect::<Vec<_>>())
            }
            _ => None,
        })
        .flatten()
        .collect()
}

/// NATIVE_LAW after one update: a piece has a native body only after its block's fragment commit
/// (its body components land in the commit's flush, natively one update later), and every piece has
/// one in the update after the commit; a pattern piece whose hull the world has not seen before
/// (no piece of its cell committed in an earlier step) waits the plugin's compound latency more
/// (the world's first sight of a hull). `new`: the log entries of this update; `committed_at`: the
/// commit step per block, and `first`: the first commit step per piece collider, kept by the caller.
pub fn check_native(
    app: &mut App,
    root: Entity,
    id: u64,
    new: &[LogEntry],
    committed_at: &mut std::collections::BTreeMap<u32, u64>,
    first: &mut std::collections::BTreeMap<PieceShape, u64>,
) -> Vec<String> {
    let step = steps(app);
    for e in new {
        if let LogEntry::Fragmented {
            building, block, ..
        } = e
            && *building == id
        {
            committed_at.insert(*block, step);
        }
    }
    let latency = u64::from(
        app.world()
            .resource::<PhysicsConfig>()
            .jolt_settings()
            .compound_latency()
            .get(),
    );
    let piece_entities: Vec<(Entity, u32, PieceShape)> = {
        let world = app.world_mut();
        world
            .query::<(Entity, &FragmentBody)>()
            .iter(world)
            .filter(|(_, p)| p.building == root)
            .map(|(e, p)| (e, p.block, p.shape))
            .collect()
    };
    for &(_, block, shape) in &piece_entities {
        if let Some(&c) = committed_at.get(&block) {
            first.entry(shape).or_insert(c);
        }
    }
    let mut out = Vec::new();
    for (e, block, shape) in piece_entities {
        let native = crate::common::body_of(app, e).is_some();
        let commit = committed_at.get(&block).copied();
        if native && !commit.is_some_and(|c| step > c) {
            out.push(format!(
                "{NATIVE_LAW}: step {step}: piece {e:?} of block {block} is native, block committed at {commit:?}"
            ));
        }
        let due = commit.map(|c| match (shape, first.get(&shape)) {
            (PieceShape::Cell { .. }, Some(&f)) if f == c => c + 1 + latency,
            _ => c + 1,
        });
        if !native && due == Some(step) {
            out.push(format!(
                "{NATIVE_LAW}: step {step}: piece {e:?} of block {block} ({shape:?}) has no native body at step {step}, its commit {commit:?}"
            ));
        }
    }
    out
}
