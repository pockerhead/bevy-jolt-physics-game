//! Fragment pieces of a model D block, seeded by the building's `StableId`, the block and the hit
//! ordinal. With `fragment.mode: Pattern` the pieces are the cells of one pattern of the library
//! (`library`), picked with one of the cube's rotations and placed so the pattern's dense region
//! lies at the contact: each piece's `Transform` is its cell's placement (rotation, then the
//! block's sides as its scale) and its collider the cell's shared convex hull. With `Cuboid` the
//! block is cut into cuboid pieces around the contact (`stress::fracture`), each collider shrunk
//! by a quarter of the structure gap per cut face. A block that leaves whole (rubble of a
//! shattered part) is one cuboid piece in either mode. A piece entity is spawned in the tick that
//! decides its block leaves (geometry and pose only, shown at once); it gets its body
//! (`RigidBody::Dynamic`, its collider, mass by volume share of its block, the block material's
//! friction, its launch velocity) in the flush in which its block's detach commits, so static and
//! dynamic geometry never coexist natively.
//!
//! **Lifetime** (`apply_piece_lifetime`, model C's rule per piece): a committed piece whose centre
//! falls `lifetime.kill_depth` m under the ground plane or leaves the city ground square is
//! despawned (`LogEntry::PiecesKilled`); a piece that slept for `lifetime.rest_seconds` or stayed
//! still for `lifetime.still_seconds` becomes a `RubbleFragment` child of the building's static
//! rubble compound at its current pose (`LogEntry::PiecesRubble`). A slow piece (asleep, or slower
//! than `fragment.evict_speed`) is an eviction candidate: the debris budget (`budget`) merges the
//! oldest candidates the same way before their rest time when the pieces near their cap, under the
//! same support rule, and removes those that rest on neither the ground nor rubble. While a
//! part of the building turns on a hinge or has not come to rest (`hold`, `lifetime::part_moving`)
//! no piece merges by its rest (a resting piece is an eviction candidate): a piece the part comes
//! down on would be an immovable prop under it. Merged under a hinged tower, the standing level-0
//! facade leaves of its undermined side took the joint's load past its release (the tower dropped
//! and slid instead of falling over its edge); merged when the hinge went, the debris under a
//! leaning tower held it at 10 degrees. Nor does a piece that rests neither on the ground, nor on
//! rubble, nor on a resting piece that merges with it (`lifetime::RubbleSupport`): it stays dynamic
//! (and an eviction candidate), so it falls when the building part it lies on goes. A piece in a
//! live zone (next to the hero, `destruction::live_zone`) neither merges nor is evicted.
//!
//! **Visits** (`apply_piece_lifetime`, the same outcome as visiting every committed piece each
//! tick): a piece that sleeps outside every live zone and was visited in this sleep reads the same
//! records at every later visit until it wakes. Its pose and velocity do not change while it sleeps
//! (Jolt zeroes the velocity when it puts a body to sleep, and the plugin syncs that last state; a
//! contact, a removal under it or a velocity change wakes it), so its still clock, its asleep and
//! slow records stay as they are; only its rest falls due, and a live zone may move onto it. So on
//! a tick its building judges its resting pieces (not held) every committed piece is visited, and
//! otherwise the awake ones and the unsettled ones: new at their commit, and those last found
//! awake, without a body or in a live zone (`PieceRest::unsettled`). A settled piece not visited is
//! an eviction candidate unless a live zone holds it (`dormant_slow`); the debris budget asks for
//! those only past its mark, where it reads them.

use super::BuildingStress;
use super::library::PieceLibrary;
use super::piece_support::{CachedHit, PieceBox, SupportAudit, piece_rounds};
use super::piles::{SleptPiles, hold_slept};
use super::profile::PieceCensus;
use super::walk_audit::{self, PieceWalkAudit};
use crate::destruction::CompoundShapes;
use crate::destruction::damage::{Advance, Building, BuildingDamage, LogEntry};
use crate::destruction::lifetime::{
    Rest, RubbleSupport, Still, fit_span, rested_in, rubble_root, track_still_in,
};
use bevy::prelude::*;
use oxijolt_bevy::{
    Collider, CollisionEventsEnabled, CollisionLayer, Friction, LinearVelocity, Mass, RigidBody,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use stress::{FragmentConfig, FragmentMode, Piece, PieceMesh, fracture, fragment_seed, piece_mesh};
use structure::{Frame, MaterialTable, Structure};

/// The collider of a fragment piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PieceShape {
    /// A cuboid of these half extents (bits of the `f32`s, m).
    Cuboid([u32; 3]),
    /// Cell `cell` of library pattern `pattern`: its convex hull, scaled by the piece's
    /// `Transform`.
    Cell { pattern: u32, cell: u32 },
}

impl PieceShape {
    fn cuboid(half_extents: Vec3) -> Self {
        Self::Cuboid(half_extents.to_array().map(f32::to_bits))
    }

    /// The collider: a cuboid shared per size, or the cell's shared hull.
    pub fn collider(self, shapes: &mut CompoundShapes, library: Option<&PieceLibrary>) -> Collider {
        match self {
            Self::Cuboid(bits) => shapes.cuboid(Vec3::from_array(bits.map(f32::from_bits))),
            Self::Cell { pattern, cell } => library
                .expect("a pattern piece needs the PieceLibrary")
                .collider(pattern, cell),
        }
    }
}

/// One fragment piece of block `block` of the building `building`: its mass (kg, structure units),
/// the half extents of its bounds in its own frame (m) and its collider.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct FragmentBody {
    pub building: Entity,
    pub block: u32,
    pub piece: u32,
    pub mass: f64,
    pub half_extents: Vec3,
    pub shape: PieceShape,
}

/// The mesh of a piece in its two groups (outer faces, cut faces), relative to its centre.
#[derive(Component, Clone, Debug)]
pub struct FragmentPiece(pub Arc<PieceMesh>);

/// The static destination the fragment blocks of one separation are detached into, on
/// `layers::BUILDING` (building matter in place until its pieces replace it); despawned with the
/// moved children at its commit.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct FragmentDestination {
    pub building: Entity,
}

/// One piece waiting for its body: its entity, centre, rotation and scale in the structure frame,
/// launch velocity (m/s, world), mass (kg) and collider.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PendingPiece {
    pub entity: Entity,
    pub local: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
    pub velocity: Vec3,
    pub mass: f64,
    pub shape: PieceShape,
}

/// A block a separation lets go as fragments: its launch velocity (world) and the contact point
/// (world) the pieces crowd around.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FragmentBlock {
    pub block: u32,
    pub velocity: Vec3,
    pub contact: Vec3,
    /// Leaves as one whole-block body (rubble of a shattered part), not cut into pieces.
    pub whole: bool,
}

/// Half extents of a piece's collider: each cut face is pulled in by a quarter of `gap` (the
/// structure's clearance keeps neighbouring blocks out of contact; a piece next to its building's
/// intact part gets the same).
fn collider_half_extents(piece: &Piece, gap: f32) -> Vec3 {
    let mut cuts = Vec3::ZERO;
    for face in piece.faces.iter().filter(|f| f.cut) {
        cuts += face.normal.abs();
    }
    (piece.half_extents - cuts * (gap / 4.0)).max(piece.half_extents * 0.5)
}

/// One piece of a block before it is spawned, in the block's frame: centre, rotation, scale, mass
/// (kg), bounds and collider, and its mesh about its centre.
struct Cut {
    center: Vec3,
    rotation: Quat,
    scale: Vec3,
    mass: f64,
    half_extents: Vec3,
    shape: PieceShape,
    mesh: Arc<PieceMesh>,
}

/// The cuboid pieces of `fracture`.
fn cuboid_cuts(pieces: &[Piece], block_mass: f32, half_extents: Vec3, gap: f32) -> Vec<Cut> {
    let volume = 8.0 * half_extents.x * half_extents.y * half_extents.z;
    pieces
        .iter()
        .map(|piece| Cut {
            center: piece.center,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            mass: f64::from(block_mass) * f64::from(piece.volume) / f64::from(volume),
            half_extents: piece.half_extents,
            shape: PieceShape::cuboid(collider_half_extents(piece, gap)),
            mesh: Arc::new(piece_mesh(piece)),
        })
        .collect()
}

/// The cells of one library pattern placed on the block.
fn pattern_cuts(
    library: &PieceLibrary,
    half_extents: Vec3,
    contact: Vec3,
    seed: u64,
    block_mass: f32,
) -> Vec<Cut> {
    let placement = library.patterns.pick(half_extents, contact, seed);
    let pattern = placement.pattern;
    (0u32..)
        .zip(&library.patterns.patterns[pattern as usize].cells)
        .map(|(cell, c)| Cut {
            center: placement.place(c.centroid),
            rotation: placement.quat,
            scale: placement.scale,
            mass: f64::from(block_mass) * library.share(pattern, cell),
            half_extents: library.half_extents(pattern, cell, placement.scale),
            shape: PieceShape::Cell { pattern, cell },
            mesh: library.mesh(pattern, cell),
        })
        .collect()
}

/// Spawns the pieces of `f` at their poses in `frame`: the structure frame for a block of the
/// static compound, the island body's pose for an island block.
#[expect(
    clippy::too_many_arguments,
    reason = "the pieces read the building's identity, the hit ordinal, the block, its frame, the rule and the library"
)]
pub fn spawn_pieces(
    commands: &mut Commands,
    building: Entity,
    stable_id: u64,
    hit_ordinal: u64,
    structure: &Structure,
    frame: Frame,
    f: FragmentBlock,
    cfg: &FragmentConfig,
    gap: f32,
    library: Option<&PieceLibrary>,
) -> Vec<PendingPiece> {
    let b = &structure.blocks()[f.block as usize];
    let contact = frame.to_local(f.contact) - b.center;
    let seed = fragment_seed(stable_id, f.block, hit_ordinal);
    let cuts = match (f.whole, cfg.mode) {
        (false, FragmentMode::Pattern) => pattern_cuts(
            library.expect("fragment.mode Pattern needs the PieceLibrary"),
            b.half_extents,
            contact,
            seed,
            b.mass,
        ),
        (false, FragmentMode::Cuboid) => cuboid_cuts(
            &fracture(b.half_extents, contact, seed, cfg),
            b.mass,
            b.half_extents,
            gap,
        ),
        (true, _) => {
            let one = FragmentConfig {
                pieces_per_block: 1,
                ..cfg.clone()
            };
            cuboid_cuts(
                &fracture(b.half_extents, contact, seed, &one),
                b.mass,
                b.half_extents,
                gap,
            )
        }
    };
    let spread = |center: Vec3| (center - contact).normalize_or_zero() * cfg.spread_speed as f32;
    (0u32..)
        .zip(cuts)
        .map(|(i, cut)| {
            let body = FragmentBody {
                building,
                block: f.block,
                piece: i,
                mass: cut.mass,
                half_extents: cut.half_extents,
                shape: cut.shape,
            };
            let local = b.center + cut.center;
            let entity = commands
                .spawn((
                    body,
                    FragmentPiece(cut.mesh),
                    Transform {
                        translation: frame.to_world(local),
                        rotation: frame.rotation * cut.rotation,
                        scale: cut.scale,
                    },
                ))
                .id();
            PendingPiece {
                entity,
                local,
                rotation: cut.rotation,
                scale: cut.scale,
                velocity: f.velocity + frame.rotation * spread(cut.center),
                mass: body.mass,
                shape: body.shape,
            }
        })
        .collect()
}

/// Gives the pieces of `block` their bodies.
pub fn give_bodies(
    commands: &mut Commands,
    shapes: &mut CompoundShapes,
    library: Option<&PieceLibrary>,
    materials: &MaterialTable,
    structure: &Structure,
    block: u32,
    pieces: &[PendingPiece],
) {
    let b = &structure.blocks()[block as usize];
    let friction = materials.get(b.material).friction;
    for piece in pieces {
        commands.entity(piece.entity).try_insert((
            RigidBody::Dynamic,
            piece.shape.collider(shapes, library),
            Mass(piece.mass as f32),
            Friction(friction),
            CollisionEventsEnabled,
            CollisionLayer(crate::layers::DEBRIS),
            LinearVelocity(piece.velocity),
        ));
    }
}

/// A fragment piece at rest in its building's rubble compound (a collider child of the
/// `RubbleRoot`, posed and scaled as the piece was): its block, piece, mass (kg), bounds (m) and
/// collider.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct RubbleFragment {
    pub building: Entity,
    pub block: u32,
    pub piece: u32,
    pub mass: f64,
    pub half_extents: Vec3,
    pub shape: PieceShape,
}

/// Rest records of a building's fragment pieces, the step each got its body, since when each is
/// slower than `fragment.evict_speed`, and the step each piece was last found on neither the ground
/// nor rubble (`lifetime::RubbleSupport`); the committed pieces, and those the walk visits next
/// tick besides the awake ones (module docs, "Visits"), and each piece's last support ray.
#[derive(Clone, Debug, Default)]
pub struct PieceRest {
    pub asleep: BTreeMap<Entity, u64>,
    pub still: BTreeMap<Entity, Still>,
    pub born: BTreeMap<Entity, u64>,
    pub slow: BTreeMap<Entity, u64>,
    pub unsupported: BTreeMap<Entity, u64>,
    pub live: BTreeSet<Entity>,
    pub unsettled: BTreeSet<Entity>,
    /// Each piece's last support ray (`piece_support`).
    pub hits: BTreeMap<Entity, CachedHit>,
}

impl PieceRest {
    /// Piece `e` got its body at `step` (its block's detach committed).
    pub fn commit(&mut self, e: Entity, step: u64) {
        self.born.insert(e, step);
        self.live.insert(e);
        self.unsettled.insert(e);
    }

    fn forget(&mut self, e: Entity) {
        self.asleep.remove(&e);
        self.still.remove(&e);
        self.born.remove(&e);
        self.slow.remove(&e);
        self.unsupported.remove(&e);
        self.live.remove(&e);
        self.unsettled.remove(&e);
        self.hits.remove(&e);
    }

    /// Whether `e` was found unsupported and has slept ever since, so it is not asked again:
    /// nothing under it changed, since a body removed under it or a compound rebuilt around it
    /// wakes it (oxijolt and the plugin wake the bodies there). Not "still": a body woken in
    /// place, its support replaced by rubble, may not move enough to restart its still clock.
    pub fn known_unsupported(&self, e: Entity) -> bool {
        let judged = self.unsupported.get(&e);
        let asleep = self.asleep.get(&e);
        judged.zip(asleep).is_some_and(|(j, a)| a <= j)
    }

    /// Records the answers of a judgement at `step`: the unsupported pieces are remembered.
    pub fn record_support(&mut self, step: u64, answers: impl IntoIterator<Item = (Entity, bool)>) {
        for (e, supported) in answers {
            if supported {
                self.unsupported.remove(&e);
            } else {
                self.unsupported.insert(e, step);
            }
        }
    }
}

/// The eviction rule: a body is slow once it stayed under `speed` (m/s) for `steps` ticks, or
/// asleep.
#[derive(Clone, Copy, Debug)]
pub struct Slow {
    pub speed: f32,
    pub steps: u64,
}

impl Slow {
    /// Updates `since` for `e` at `step` and says whether it counts as slow.
    pub fn track(
        self,
        since: &mut BTreeMap<Entity, u64>,
        e: Entity,
        step: u64,
        asleep: bool,
        speed: f32,
    ) -> bool {
        if speed < self.speed {
            let at = *since.entry(e).or_insert(step);
            asleep || step >= at + self.steps
        } else {
            since.remove(&e);
            asleep
        }
    }
}

/// A committed piece at its current pose, ready to become a rubble child.
#[derive(Clone, Debug)]
pub struct PieceMerge {
    pub entity: Entity,
    pub body: FragmentBody,
    pub geometry: Arc<PieceMesh>,
    pub pose: Transform,
}

/// A slow piece the debris budget may merge early: the step it got its body, the piece and its
/// pose (the rubble child's geometry is read only for the pieces the budget takes, `merge`).
#[derive(Clone, Copy, Debug)]
pub struct Evictable {
    pub born: u64,
    pub entity: Entity,
    pub body: FragmentBody,
    pub pose: Transform,
}

impl Evictable {
    pub(super) fn of(born: u64, m: &PieceMerge) -> Self {
        Self {
            born,
            entity: m.entity,
            body: m.body,
            pose: m.pose,
        }
    }

    /// The piece as a rubble child at its pose (`None`: no longer a piece).
    pub fn merge(&self, pieces: &Query<(&FragmentBody, &FragmentPiece)>) -> Option<PieceMerge> {
        let (_, geometry) = pieces.get(self.entity).ok()?;
        Some(PieceMerge {
            entity: self.entity,
            body: self.body,
            geometry: Arc::clone(&geometry.0),
            pose: self.pose,
        })
    }
}

/// The rules a piece walk applies: the rest rule, the city ground's half size (the kill square),
/// the kill depth and the eviction rule.
#[derive(Clone, Copy, Debug)]
pub(super) struct PieceRules {
    pub rest: Rest,
    pub ground_half: Option<f32>,
    pub depth: f32,
    pub slow: Slow,
}

/// What a visit found for one piece.
pub(super) enum Seen {
    /// Without its pose or piece: skipped.
    Missing,
    Killed(FragmentBody),
    /// In a live zone: left as it is.
    Held,
    Resting(PieceMerge),
    Slow(Evictable),
    Moving,
}

/// One visit: what it found, whether the piece has a body and whether it sleeps.
pub(super) struct Found {
    pub seen: Seen,
    pub body: bool,
    pub asleep: bool,
}

/// The kill plane, the rest records and the rest rule of piece `e` at `step` (module docs); with
/// `hold` a rested piece stays slow.
pub(super) fn visit(
    ctx: &Advance,
    records: &mut PieceRest,
    pieces: &Query<(&FragmentBody, &FragmentPiece)>,
    e: Entity,
    (rules, hold, step): (PieceRules, bool, u64),
    census: &mut PieceCensus,
) -> Found {
    let (Ok(pose), Ok((body, geometry))) = (ctx.transforms.get(e), pieces.get(e)) else {
        return Found {
            seen: Seen::Missing,
            body: false,
            asleep: false,
        };
    };
    let pose = *pose;
    let c = pose.translation;
    let found = |seen, body, asleep| Found { seen, body, asleep };
    if c.y < -rules.depth
        || rules
            .ground_half
            .is_some_and(|h| c.x.abs() > h || c.z.abs() > h)
    {
        return found(Seen::Killed(*body), false, false);
    }
    let native = ctx.bodies.body_of(e).and_then(|id| ctx.jolt.body(id).ok());
    census.no_body += u32::from(native.is_none());
    let has_body = native.is_some();
    let asleep = native.as_ref().is_some_and(|native| !native.is_active());
    let speed = native.as_ref().map_or(f32::INFINITY, |native| {
        Vec3::from(native.linear_velocity()).length()
    });
    let asleep_since = if asleep {
        Some(*records.asleep.entry(e).or_insert(step))
    } else {
        records.asleep.remove(&e);
        None
    };
    let still_since = track_still_in(&mut records.still, e, step, c, rules.rest);
    // Next to the hero a piece neither merges nor is evicted (`live_zone`).
    if ctx.live_zones.hold(&[(body.half_extents, pose)]) {
        census.live_zone += 1;
        return found(Seen::Held, has_body, asleep);
    }
    let merge = || PieceMerge {
        entity: e,
        body: *body,
        geometry: Arc::clone(&geometry.0),
        pose,
    };
    let rested = rested_in(asleep_since, Some(still_since), step, rules.rest);
    census.rested += u32::from(rested);
    census.rested_held += u32::from(rested && hold);
    let seen = if rested && !hold {
        Seen::Resting(merge())
    } else if (rested || rules.slow.track(&mut records.slow, e, step, asleep, speed))
        && let Some(&born) = records.born.get(&e)
    {
        Seen::Slow(Evictable {
            born,
            entity: e,
            body: *body,
            pose,
        })
    } else {
        Seen::Moving
    };
    found(seen, has_body, asleep)
}

/// What a walk over some pieces found, each list in the walk's order; `unsettled`: the visited
/// pieces that did not settle (module docs, "Visits").
#[derive(Default)]
pub(super) struct Walked {
    pub killed: Vec<(Entity, FragmentBody)>,
    pub resting: Vec<PieceMerge>,
    pub slow: Vec<Evictable>,
    pub unsettled: Vec<Entity>,
    /// Visits of a sleeping piece inside a live zone, and of a piece without a body after its
    /// commit tick (the audit's witnesses).
    pub asleep_in_zone: u32,
    pub bodiless: u32,
}

/// Visits `visits` in their order (`visit`).
pub(super) fn walk(
    ctx: &Advance,
    records: &mut PieceRest,
    pieces: &Query<(&FragmentBody, &FragmentPiece)>,
    visits: &[Entity],
    (rules, hold): (PieceRules, bool),
    census: &mut PieceCensus,
) -> Walked {
    let step = ctx.step.get();
    let mut out = Walked::default();
    for &e in visits {
        let f = visit(ctx, records, pieces, e, (rules, hold, step), census);
        let held = matches!(f.seen, Seen::Held);
        let missing = matches!(f.seen, Seen::Missing);
        out.asleep_in_zone += u32::from(held && f.asleep);
        let new = records.born.get(&e).is_none_or(|&born| born == step);
        let gone = missing || matches!(f.seen, Seen::Killed(_));
        out.bodiless += u32::from(!f.body && !new && !gone);
        // A piece settles asleep outside every live zone: this visit wrote its records.
        if !(f.asleep && !held && !missing) {
            out.unsettled.push(e);
        }
        match f.seen {
            Seen::Killed(body) => out.killed.push((e, body)),
            Seen::Resting(m) => out.resting.push(m),
            Seen::Slow(s) => out.slow.push(s),
            Seen::Missing | Seen::Held | Seen::Moving => {}
        }
    }
    out
}

/// The support judgement of the resting pieces: those on the ground or rubble merge (returned),
/// the others stay dynamic and slow. Those found unsupported that slept since are not cast again
/// (`PieceRest::known_unsupported`); the others' rays are cached (`piece_support`).
pub(super) fn judge(
    ctx: &Advance,
    records: &mut PieceRest,
    (support, pieces, audit): (
        &RubbleSupport,
        &Query<(&FragmentBody, &FragmentPiece)>,
        Option<&SupportAudit>,
    ),
    resting: Vec<PieceMerge>,
    slow: &mut Vec<Evictable>,
    census: &mut PieceCensus,
) -> Vec<PieceMerge> {
    let (known, cast): (Vec<PieceMerge>, Vec<PieceMerge>) = resting
        .into_iter()
        .partition(|m| records.known_unsupported(m.entity));
    census.known_unsupported += known.len() as u32;
    let boxes: Vec<PieceBox> = cast
        .iter()
        .map(|m| PieceBox {
            entity: m.entity,
            half: m.body.half_extents,
            pose: m.pose,
            cached: records.hits.get(&m.entity).copied(),
            asleep: records.asleep.get(&m.entity).copied(),
        })
        .collect();
    let step = ctx.step.get();
    let (rounds, fresh) = piece_rounds(
        support,
        &ctx.jolt,
        (step, ctx.ground.single().ok()),
        &|h| piece_pose(ctx, pieces, h),
        &boxes,
        audit,
    );
    // The rays cast now (one per piece without a cached answer).
    census.support_rays += fresh.len() as u32;
    records.hits.extend(fresh);
    let grounded: Vec<bool> = rounds.iter().map(Option::is_some).collect();
    let answers = cast.iter().zip(&grounded).map(|(m, &g)| (m.entity, g));
    records.record_support(step, answers);
    let known = known.into_iter().map(|m| (m, false));
    let mut merged = Vec::new();
    for (merge, grounded) in cast.into_iter().zip(grounded).chain(known) {
        if grounded {
            merged.push(merge);
        } else if let Some(&born) = records.born.get(&merge.entity) {
            slow.push(Evictable::of(born, &merge));
        }
    }
    merged
}

/// The translation and rotation of fragment piece `e` (`None`: not a piece).
pub(super) fn piece_pose(
    ctx: &Advance,
    pieces: &Query<(&FragmentBody, &FragmentPiece)>,
    e: Entity,
) -> Option<(Vec3, Quat)> {
    if !pieces.contains(e) {
        return None;
    }
    let t = ctx.transforms.get(e).ok()?;
    Some((t.translation, t.rotation))
}

/// The slow pieces a building's walk found (eviction candidates), and the pieces it visited
/// (ascending; `None`: every committed piece).
pub(super) struct PieceWalk {
    pub slow: Vec<Evictable>,
    pub visited: Option<Vec<Entity>>,
}

/// The kill plane and the rest merge for the committed pieces of one building (module docs); with
/// `hold` nothing merges by its rest, and a piece merges only on the ground or rubble (`support`).
/// `awake`: the building's awake pieces, ascending. Returns the slow pieces among those visited;
/// the settled ones are asked for with `dormant_slow`.
#[expect(
    clippy::too_many_arguments,
    reason = "the lifetime reads the building, its pieces, the rules, the awake pieces and the audit"
)]
pub(super) fn apply_piece_lifetime(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    stress: &mut BuildingStress,
    b: &Building,
    pieces: &Query<(&FragmentBody, &FragmentPiece)>,
    rules: PieceRules,
    (hold, support): (bool, &RubbleSupport),
    awake: &[Entity],
    (audit, support_audit, slept): (
        Option<&PieceWalkAudit>,
        Option<&SupportAudit>,
        Option<&SleptPiles>,
    ),
    census: &mut PieceCensus,
) -> PieceWalk {
    let records = &stress.piece_rest;
    census.live += records.live.len() as u32;
    let visits: Vec<Entity> = if hold {
        let awake = awake.iter().filter(|e| records.live.contains(*e));
        let mut visits: Vec<Entity> = records.unsettled.iter().chain(awake).copied().collect();
        visits.sort_unstable();
        visits.dedup();
        visits
    } else {
        records.live.iter().copied().collect()
    };
    census.visited += visits.len() as u32;
    let before = audit.map(|_| (stress.piece_rest.clone(), walk_audit::live_of(stress)));
    let walked = walk(
        ctx,
        &mut stress.piece_rest,
        pieces,
        &visits,
        (rules, hold),
        census,
    );
    stress.piece_rest.unsettled = walked.unsettled.iter().copied().collect();
    let mut slow = walked.slow;
    let born = &stress.piece_rest.born;
    let resting = hold_slept(walked.resting, &mut slow, born, slept, census);
    let merged = judge(
        ctx,
        &mut stress.piece_rest,
        (support, pieces, support_audit),
        resting,
        &mut slow,
        census,
    );
    let visited = hold.then_some(visits);
    if let (Some(audit), Some(before)) = (audit, before) {
        let new = walk_audit::Outcome {
            records: &stress.piece_rest,
            killed: &walked.killed,
            merged: &merged,
            slow: &slow,
            visited: visited.as_deref(),
        };
        walk_audit::check(
            audit,
            ctx,
            pieces,
            support,
            (rules, hold, slept),
            b.id,
            before,
            new,
        );
    }
    kill_pieces(ctx, stress, b, &walked.killed);
    census.rest_merged += merge_pieces(ctx, damage, stress, b, merged) as u32;
    census.slow += slow.len() as u32;
    PieceWalk { slow, visited }
}

/// The eviction candidates among the committed pieces a walk did not visit (`visited`, ascending):
/// each is settled (module docs, "Visits"), so a candidate unless a live zone holds it.
pub(super) fn dormant_slow(
    ctx: &Advance,
    records: &PieceRest,
    pieces: &Query<(&FragmentBody, &FragmentPiece)>,
    visited: &[Entity],
) -> Vec<Evictable> {
    let mut rest = visited;
    let mut out = Vec::new();
    for &e in &records.live {
        while let Some((first, tail)) = rest.split_first()
            && *first < e
        {
            rest = tail;
        }
        if rest.first() == Some(&e) {
            continue;
        }
        let (Ok(pose), Ok((body, _))) = (ctx.transforms.get(e), pieces.get(e)) else {
            continue;
        };
        if ctx.live_zones.hold(&[(body.half_extents, *pose)]) {
            continue;
        }
        if let Some(&born) = records.born.get(&e) {
            out.push(Evictable {
                born,
                entity: e,
                body: *body,
                pose: *pose,
            });
        }
    }
    out
}

/// Despawns committed pieces for good (`LogEntry::PiecesKilled`).
pub(super) fn kill_pieces(
    ctx: &mut Advance,
    stress: &mut BuildingStress,
    b: &Building,
    killed: &[(Entity, FragmentBody)],
) {
    if killed.is_empty() {
        return;
    }
    for &(e, body) in killed {
        ctx.commands.entity(e).try_despawn();
        forget(stress, e, body.block);
    }
    ctx.log.0.push(LogEntry::PiecesKilled {
        step: ctx.step.get(),
        building: b.id,
        pieces: killed
            .iter()
            .map(|(_, p)| (p.block, p.piece, p.mass))
            .collect(),
    });
}

fn forget(stress: &mut BuildingStress, e: Entity, block: u32) {
    if let Some(list) = stress.fragments.get_mut(&block) {
        list.retain(|&x| x != e);
    }
    stress.piece_rest.forget(e);
}

/// Drops the records of pieces not in `live` (sorted, no repeats) in one pass: `retain` visits the
/// keys in ascending order, so the cursor into `live` only moves forward.
pub(super) fn keep_live<V>(records: &mut BTreeMap<Entity, V>, live: &[Entity]) {
    let mut rest = live;
    records.retain(|e, _| {
        while let Some((first, tail)) = rest.split_first()
            && first < e
        {
            rest = tail;
        }
        rest.first() == Some(e)
    });
}

/// Moves committed pieces into the building's rubble compound at their poses
/// (`LogEntry::PiecesRubble`), unless the rubble would outgrow oxijolt's shape extent (then they
/// stay dynamic, warned once). Returns how many moved.
pub(super) fn merge_pieces(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    stress: &mut BuildingStress,
    b: &Building,
    merged: Vec<PieceMerge>,
) -> usize {
    let step = ctx.step.get();
    let mut into_rubble = Vec::new();
    for PieceMerge {
        entity: e,
        body,
        geometry,
        pose,
    } in merged
    {
        let r = body.half_extents.length();
        let add = (
            pose.translation - Vec3::splat(r),
            pose.translation + Vec3::splat(r),
        );
        let Some(bounds) = fit_span(damage.rubble_bounds, add) else {
            if !std::mem::replace(&mut damage.rubble_full, true) {
                warn!(
                    "rubble of building {} is full: resting fragment pieces stay dynamic",
                    b.id
                );
            }
            continue;
        };
        damage.rubble_bounds = Some(bounds);
        let root = rubble_root(ctx, damage, b);
        ctx.commands.entity(e).try_despawn();
        forget(stress, e, body.block);
        let child = (
            RubbleFragment {
                building: b.root,
                block: body.block,
                piece: body.piece,
                mass: body.mass,
                half_extents: body.half_extents,
                shape: body.shape,
            },
            FragmentPiece(geometry),
            body.shape.collider(&mut ctx.shapes, ctx.library.as_deref()),
            pose,
            ChildOf(root),
        );
        // Checked at apply time: a child of a root despawned earlier in the flush would be an
        // orphan.
        ctx.commands.queue(move |world: &mut World| {
            if world.get_entity(root).is_ok() {
                world.spawn(child);
            }
        });
        into_rubble.push((body.block, body.piece));
    }
    let n = into_rubble.len();
    if n > 0 {
        ctx.log.0.push(LogEntry::PiecesRubble {
            step,
            building: b.id,
            pieces: into_rubble,
        });
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `keep_live` keeps exactly the records `retain(live.contains)` keeps, for live lists that
    /// miss records, hold entities without records, and start or end on either side.
    #[test]
    fn keep_live_keeps_what_a_membership_retain_keeps() {
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        for _ in 0..200 {
            let records: BTreeMap<Entity, u64> = (0..next(40))
                .map(|i| (Entity::from_raw_u32(next(64) as u32 + 1).unwrap(), i))
                .collect();
            let live: BTreeSet<Entity> = (0..next(40))
                .map(|_| Entity::from_raw_u32(next(64) as u32 + 1).unwrap())
                .collect();
            let mut want = records.clone();
            want.retain(|e, _| live.contains(e));
            let mut got = records;
            keep_live(&mut got, &live.iter().copied().collect::<Vec<_>>());
            assert_eq!(got, want);
        }
    }
}
