//! The support rule for fragment pieces with cached rays (`support::RubbleSupport`): the rest
//! judgement and the debris budget ask it about pieces, each its own resting body with one box. A
//! piece's last support ray is kept (`PieceRest::hits`: the step of the cast, the entity hit, and
//! the hit piece's pose then) and used again instead of a cast while its answer cannot have
//! changed:
//! - (a) the piece has slept since the cast (a sleeping body does not move);
//! - and (b) the ray hit nothing, the ground or a rubble compound (rubble only gains children; no
//!   game code removes one), or (c) it hit a fragment piece whose pose now equals, bit for bit, its
//!   pose at the cast (the ray reads only geometry). (c) assumes the hit piece keeps its native
//!   body: no game code removes a committed piece's `RigidBody`, only despawns it.
//!
//! Any other hit (a building's compound, an island, a despawned entity, a piece that moved or
//! changed kind) is cast again; so is every piece when its cache is older than its sleep. A ray
//! cast earlier in the same tick is always used (nothing moved). Residual risk, the same the rest
//! rule accepts for `PieceRest::known_unsupported`: a body entering the 0.04 m under a sleeping
//! piece without touching it (no contact wakes it) is not seen until the piece wakes.

use crate::destruction::support::RubbleSupport;
use bevy::prelude::*;
use oxijolt_bevy::JoltWorld;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// A piece's last support ray: the step it was cast at, what it hit and, for a fragment piece
/// hit, that piece's translation and rotation then.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CachedHit {
    pub step: u64,
    pub hit: Option<Entity>,
    pub pose: Option<(Vec3, Quat)>,
}

/// One piece to judge: its box (half extents, world pose), its cached ray and since when it sleeps.
#[derive(Clone, Copy, Debug)]
pub struct PieceBox {
    pub entity: Entity,
    pub half: Vec3,
    pub pose: Transform,
    pub cached: Option<CachedHit>,
    pub asleep: Option<u64>,
}

/// While it exists, every cached ray used from an earlier tick is also cast and compared; the
/// counters are shared with the gate that inserted it. The game never inserts it.
#[derive(Resource, Clone, Debug, Default)]
pub struct SupportAudit(pub Arc<Mutex<SupportCounts>>);

#[derive(Clone, Debug, Default)]
pub struct SupportCounts {
    /// Cached rays from an earlier tick used, and those a fresh cast contradicts (first few).
    pub cached: u64,
    pub mismatches: u64,
    pub first: Vec<String>,
}

/// The bits of a pose (translation, rotation).
fn bits((t, r): (Vec3, Quat)) -> ([u32; 3], [u32; 4]) {
    (
        t.to_array().map(f32::to_bits),
        r.to_array().map(f32::to_bits),
    )
}

/// Whether `c` still answers for a piece asleep since `asleep` at `step` (module docs).
/// `piece_pose`: the translation and rotation of a fragment piece, `None` for anything else.
pub fn cached_valid(
    c: &CachedHit,
    asleep: Option<u64>,
    (step, ground): (u64, Option<Entity>),
    is_rubble: &dyn Fn(Entity) -> bool,
    piece_pose: &dyn Fn(Entity) -> Option<(Vec3, Quat)>,
) -> bool {
    if c.step == step {
        return true;
    }
    let slept = asleep.is_some_and(|a| a <= c.step);
    let fixed = c.hit.is_none_or(|h| Some(h) == ground || is_rubble(h));
    let same = c
        .hit
        .zip(c.pose)
        .is_some_and(|(h, then)| piece_pose(h).map(bits) == Some(bits(then)));
    slept && (fixed || same)
}

/// The support rounds of `boxes` (each its own resting body, `RubbleSupport::rounds`), a cached
/// ray used where it still answers. Returns the rounds and the rays cast now (to keep).
pub fn piece_rounds(
    support: &RubbleSupport,
    jolt: &JoltWorld,
    (step, ground): (u64, Option<Entity>),
    piece_pose: &dyn Fn(Entity) -> Option<(Vec3, Quat)>,
    boxes: &[PieceBox],
    audit: Option<&SupportAudit>,
) -> (Vec<Option<u32>>, Vec<(Entity, CachedHit)>) {
    let is_rubble = |e| support.is_rubble(e);
    let mut fresh = Vec::new();
    let hits: Vec<Vec<Option<Entity>>> = boxes
        .iter()
        .map(|b| {
            let cast = || support.cast(jolt, (b.half, b.pose), &[b.entity]);
            let valid = b
                .cached
                .filter(|c| cached_valid(c, b.asleep, (step, ground), &is_rubble, piece_pose));
            let hit = match valid {
                Some(c) => {
                    if let Some(audit) = audit
                        && c.step < step
                    {
                        let now = cast();
                        let mut a = audit.0.lock().expect("the support audit");
                        a.cached += 1;
                        if now != c.hit {
                            a.mismatches += 1;
                            if a.first.len() < 8 {
                                a.first.push(format!(
                                    "step {step} piece {}: cached {c:?}, cast {now:?}",
                                    b.entity
                                ));
                            }
                        }
                    }
                    c.hit
                }
                None => {
                    let hit = cast();
                    let pose = hit.and_then(piece_pose);
                    fresh.push((b.entity, CachedHit { step, hit, pose }));
                    hit
                }
            };
            vec![hit]
        })
        .collect();
    let index: BTreeMap<Entity, usize> = (0..).zip(boxes).map(|(i, b)| (b.entity, i)).collect();
    (support.rounds_from(ground, &index, &hits), fresh)
}
