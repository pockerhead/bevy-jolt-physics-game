//! Model D hinges: a tower undermined on one side leans and falls towards that side instead of
//! dropping onto its stump.
//!
//! - **Overturn** (at every separation of the static compound, before its ungrounded parts are
//!   found, [`overturn`]): a standing part grounded through its level-0 columns whose centre of
//!   mass lies at least `hinge.min_lever` past the outer edge of their ground contacts (the edge
//!   it leans over, from their centroid towards its centre of mass) cannot stand as a rigid body:
//!   the bonds between the part and those columns break (`BreakCause::Overturn`), the columns stay
//!   as its stump and the part (their facade leaves with it) leaves hinged on them. Undermining
//!   one side of a tower takes its columns there; the columns of the holding side that the
//!   gravity solve crushes leave the support too, so the tower overturns once its centre of mass
//!   is past what is left.
//! - **Plan** (at the separation of an island from the static compound): the cut is every frame
//!   bond (not a facade attachment) between the island and a block that keeps standing (static,
//!   not leaving, in no ungrounded part of the tick) or the ground. The island leans along the
//!   horizontal direction from the area-weighted centroid of the cut's contacts to its centre of
//!   mass; the cut's contacts within `hinge.edge_band` of the outermost one in that direction are
//!   the compression edge (the tension side behind it has broken). The hinge axis is horizontal,
//!   across the lean, through the outer face of the edge contacts. An island of at least
//!   `hinge.min_blocks` blocks whose centre of mass lies at least `hinge.min_lever` past the edge
//!   gets the hinge; any other part falls free or rests on its stump.
//! - **Joint** (at the island's commit): a `HingeJoint` at the edge between the island body and a
//!   static anchor body of its own, so Jolt rotates the part about the edge. Its world frame
//!   ([`world_frame`]) is the plan's axis turned by the building's frame and made orthonormal in
//!   `f64`: a building frame's rotation (`Quat::from_mat3`) is unit only to `f32` rounding, and the
//!   axis it turns can miss the plugin's unit rule (`|v·v − 1| <= 5e-7`, seed-42 622). A plan
//!   whose frame still fails the rule (non-finite) makes no joint: the part leaves as a free island
//!   and falls or rests on its stump, as without a plan. A joint naming a
//!   compound blocks every detach from it (`DetachError::UsedByConstraint`), so the joint names
//!   neither the building's root (the static compound keeps losing blocks) nor holds through a
//!   split of the island: the anchor is a small static sphere `2 × lifetime.kill_depth` under the
//!   building (static, it fixes the joint's world point; nothing reaches it), and the joint goes in
//!   the tick a split of the island is queued, before the `Prepare` that runs it.
//! - **Release** (every tick, [`tend`]): the joint is despawned once the part turned
//!   `hinge.release_angle_deg` from its pose at the hinge, once the joint's force passes
//!   `hinge.release_force_weights` × the body's weight, `hinge.max_seconds` after it formed, once a
//!   split of the island is queued or an edge block left it, or with the body (merged or killed in
//!   the same tick). A start of the island against a block of another building (it falls onto a
//!   neighbour) releases it at once ([`strike`], before the tick's whole-body picks), so the part
//!   takes that landing as a whole body (`whole`) instead of turning on rigidly. The joint and its
//!   anchor go together; a joint despawned with or before its body is never orphaned by the plugin.
//! - **Rigid turn** (`whole`): a hinged island is not a whole-body candidate while its joint holds.
//!   The joint's reaction enters the part at its base, whose shear is the largest along a turning
//!   chimney (Varieschi & Kamiya): solved there, a 30-floor part breaks at its base at ~12 degrees
//!   while its bending peak near half its height is at 0.78 of its limit. The part turns whole and
//!   breaks where it lands.

use super::whole::WholeBodyState;
use super::{BuildingStress, StressStats};
use crate::destruction::damage::{
    Advance, BlockHome, BreakCause, Building, BuildingDamage, LogEntry,
};
use bevy::prelude::*;
use oxijolt_bevy::oxijolt::limits::{MAX_MASS, MIN_MASS};
use oxijolt_bevy::oxijolt::{HingeConstraintSettings, RVec3, Real, Vec3 as JoltVec3};
use oxijolt_bevy::{Collider, HingeJoint, JointImpulse, JointImpulses, RigidBody};
use stress::{Change, HingeConfig, Mode};
use structure::{BondEnd, BondKind, Contact, Frame, Structure, StructureState};

/// Where a part hinges over its stump, in the structure frame of its building.
#[derive(Clone, Debug, PartialEq)]
pub struct HingePlan {
    /// A point of the hinge axis (on the edge's outer face).
    pub point: Vec3,
    /// The hinge axis: horizontal, across the lean.
    pub axis: Vec3,
    /// The lean: horizontal, unit.
    pub lean: Vec3,
    /// Horizontal distance of the part's centre of mass past the edge, m.
    pub lever: f32,
    /// The island blocks of the edge contacts and those contacts moved onto the hinge axis.
    pub edge: Vec<(u32, Vec3)>,
}

/// Radius of a hinge's anchor body, m (any valid sphere: the anchor only fixes the joint).
const ANCHOR_RADIUS: f32 = 0.25;

/// The plugin's rule for a constraint frame axis: finite and `|v·v − 1|` at most this, in `f32`
/// (oxijolt `f17f220` `math.rs` `UNIT_TOLERANCE`, checked by `constraint.rs` `validate_frame`).
const JOINT_UNIT_TOLERANCE: f32 = 5.0e-7;
/// The plugin's rule for the two axes of a constraint frame: `|a·n|` at most this (same source).
const JOINT_PERPENDICULAR_TOLERANCE: f32 = 1.0e-4;

/// A hinge's joint frame in world space: the point, the hinge axis and the normal axis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldFrame {
    pub point: Vec3,
    pub axis: Vec3,
    pub normal: Vec3,
}

impl WorldFrame {
    /// Whether the plugin accepts it as a constraint frame (`JOINT_UNIT_TOLERANCE`,
    /// `JOINT_PERPENDICULAR_TOLERANCE`, computed in `f32` as the plugin does).
    pub fn is_valid(&self) -> bool {
        let unit = |v: Vec3| v.is_finite() && (v.dot(v) - 1.0).abs() <= JOINT_UNIT_TOLERANCE;
        self.point.is_finite()
            && unit(self.axis)
            && unit(self.normal)
            && self.axis.dot(self.normal).abs() <= JOINT_PERPENDICULAR_TOLERANCE
    }
}

/// The joint frame of `plan` in a building of frame `frame` (module docs), or `None` when it
/// cannot be one the plugin accepts.
pub fn world_frame(frame: &Frame, plan: &HingePlan) -> Option<WorldFrame> {
    let rotation = frame.rotation.as_dquat().normalize();
    let normal = (rotation * bevy::math::DVec3::Y).normalize();
    let axis = rotation * plan.axis.as_dvec3();
    let axis = (axis - normal * axis.dot(normal)).normalize();
    let out = WorldFrame {
        point: frame.to_world(plan.point),
        axis: axis.as_vec3(),
        normal: normal.as_vec3(),
    };
    out.is_valid().then_some(out)
}

/// Why a hinge went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HingeRelease {
    Angle,
    Load,
    Time,
    /// A split of the body was queued, or an edge block left it.
    Split,
    /// The body is gone (merged into the rubble or killed).
    Gone,
    /// The body struck a block of another building.
    Struck,
}

/// A hinge's log event (`LogEntry::Hinge`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HingeEvent {
    Formed {
        lever_bits: u32,
    },
    Released {
        reason: HingeRelease,
        tilt_bits: u32,
    },
}

/// A live hinge of an island body.
#[derive(Clone, Debug)]
pub struct Hinge {
    pub joint: Entity,
    /// The static body the joint holds the island to.
    pub anchor: Entity,
    pub plan: HingePlan,
    /// The step it formed and the body's rotation then.
    pub step: u64,
    pub rotation: Quat,
    pub first_block: u32,
}

/// The extent of a contact rectangle along the horizontal unit `dir`, from its anchor (half its
/// projected length).
fn half_reach(contact: &Contact, dir: Vec3) -> f32 {
    let (x, z) = (dir.x.abs(), dir.z.abs());
    let s = contact.size;
    0.5 * match contact.normal_axis {
        // Sides on (y, z).
        0 => z * s.y,
        // Sides on (x, z).
        1 => x * s.x + z * s.y,
        // Sides on (x, y).
        _ => x * s.x,
    }
}

/// The standing parts of the compound that overturn (module docs), each with the bonds between it
/// and its ground columns: `home` are the homes the separation sees (leaving and this tick's
/// fragment blocks `Gone`).
pub fn overturns(
    structure: &Structure,
    state: &StructureState,
    home: &[BlockHome],
    cfg: &HingeConfig,
) -> Vec<(Vec<u32>, Vec<u32>)> {
    if !cfg.enabled {
        return Vec::new();
    }
    let mut statics = state.clone();
    for (block, h) in (0u32..).zip(home) {
        if *h != BlockHome::Static {
            statics.remove_block(structure, block);
        }
    }
    let mut out = Vec::new();
    for component in structure.islands(&statics).islands {
        if !component.grounded || component.blocks.len() <= cfg.min_blocks as usize {
            continue;
        }
        // The columns on the ground (an intact ground bond) and their ground contacts. Their facade
        // leaves leave with the part: a leaf spans its bay, so one kept standing would prop the
        // part as it turns.
        let mut support = vec![false; structure.blocks().len()];
        let mut contacts: Vec<&Contact> = Vec::new();
        for &block in &component.blocks {
            for &(end, bond) in structure.neighbours(block) {
                if end == BondEnd::Ground && statics.intact(bond) {
                    support[block as usize] = true;
                    contacts.push(&structure.bonds()[bond as usize].contact);
                }
            }
        }
        let part: Vec<u32> = component
            .blocks
            .iter()
            .copied()
            .filter(|&block| !support[block as usize])
            .collect();
        if part.len() < cfg.min_blocks as usize || contacts.is_empty() {
            continue;
        }
        let Some((_, _, lever)) = lean_over(structure, &part, &contacts) else {
            continue;
        };
        if f64::from(lever) < cfg.min_lever {
            continue;
        }
        let mut cut: Vec<u32> = part
            .iter()
            .flat_map(|&block| structure.neighbours(block))
            .filter_map(|&(end, bond)| match end {
                BondEnd::Block(o) if support[o as usize] && statics.intact(bond) => Some(bond),
                _ => None,
            })
            .collect();
        cut.sort_unstable();
        cut.dedup();
        out.push((part, cut));
    }
    out
}

/// Breaks the bonds of every overturning part of the compound (`overturns`); the parts then leave
/// as ungrounded islands, hinged on their columns. Returns the bonds broken.
pub(super) fn overturn(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    stress: &mut BuildingStress,
    stats: &mut StressStats,
    b: &Building,
    home: &[BlockHome],
    cfg: &HingeConfig,
) -> usize {
    let mut broken = 0;
    for (_, cut) in overturns(&b.structure, &damage.state, home, cfg) {
        for bond in cut {
            stress.health[bond as usize] = 0.0;
            damage.state.break_bond(bond);
            stress.gravity.queue(Change::RemoveBond(bond));
            ctx.log.0.push(LogEntry::BondBroken {
                step: ctx.step.get(),
                building: b.id,
                bond,
                mode: Mode::Compression,
                cause: BreakCause::Overturn,
                ratio_bits: 0f64.to_bits(),
            });
            broken += 1;
        }
    }
    stats.bonds_broken += broken as u64;
    broken
}

/// The mass-weighted centre of `blocks`, the lean (horizontal unit, from the area-weighted
/// centroid of `contacts` towards that centre), the outermost reach of the contacts along the lean
/// and the lever (the centre's distance past it); `None` without a lean.
fn lean_over(
    structure: &Structure,
    blocks: &[u32],
    contacts: &[&Contact],
) -> Option<(Vec3, f32, f32)> {
    let (mut com, mut mass) = (Vec3::ZERO, 0.0f32);
    for &block in blocks {
        let b = &structure.blocks()[block as usize];
        com += b.center * b.mass;
        mass += b.mass;
    }
    com /= mass;
    let (mut centroid, mut area) = (Vec3::ZERO, 0.0f32);
    for c in contacts {
        centroid += c.anchor * c.area;
        area += c.area;
    }
    centroid /= area;
    let lean = Vec3::new(com.x - centroid.x, 0.0, com.z - centroid.z).normalize_or_zero();
    if lean == Vec3::ZERO {
        return None;
    }
    let edge_at = contacts
        .iter()
        .map(|c| c.anchor.dot(lean) + half_reach(c, lean))
        .fold(f32::NEG_INFINITY, f32::max);
    Some((lean, edge_at, com.dot(lean) - edge_at))
}

/// The hinge of each island that leaves the compound (`leaving`), or `None` (module docs). `home`:
/// the homes after this tick's fragments (leaving blocks `Gone`); `ungrounded`: every part of the
/// tick cut off the ground (they hold nothing).
pub(super) fn plans(
    structure: &Structure,
    home: &[BlockHome],
    ungrounded: &[Vec<u32>],
    leaving: &[Vec<u32>],
    cfg: &HingeConfig,
) -> Vec<Option<HingePlan>> {
    if !cfg.enabled {
        return vec![None; leaving.len()];
    }
    let mut standing: Vec<bool> = home.iter().map(|h| *h == BlockHome::Static).collect();
    for &block in ungrounded.iter().flatten() {
        standing[block as usize] = false;
    }
    leaving
        .iter()
        .map(|island| plan(structure, island, &standing, cfg))
        .collect()
}

/// The hinge axis of a part leaning along the horizontal unit `lean`: horizontal, across it.
fn hinge_axis(lean: Vec3) -> Vec3 {
    Vec3::Y.cross(lean).normalize()
}

/// The hinge of one island (module docs).
pub fn plan(
    structure: &Structure,
    island: &[u32],
    standing: &[bool],
    cfg: &HingeConfig,
) -> Option<HingePlan> {
    if island.len() < cfg.min_blocks as usize {
        return None;
    }
    let mut inside = vec![false; structure.blocks().len()];
    for &block in island {
        inside[block as usize] = true;
    }
    // (island block, contact) of every frame bond (not a facade attachment) from the island to the
    // ground or a standing block.
    let mut cut: Vec<(u32, &Contact)> = Vec::new();
    for bond in structure.bonds() {
        if bond.kind == BondKind::Attachment {
            continue;
        }
        let a = bond.a;
        match bond.b {
            BondEnd::Ground if inside[a as usize] => cut.push((a, &bond.contact)),
            BondEnd::Block(o) if inside[a as usize] && standing[o as usize] => {
                cut.push((a, &bond.contact));
            }
            BondEnd::Block(o) if inside[o as usize] && standing[a as usize] => {
                cut.push((o, &bond.contact));
            }
            _ => {}
        }
    }
    if cut.is_empty() {
        return None;
    }
    let contacts: Vec<&Contact> = cut.iter().map(|c| c.1).collect();
    let (lean, edge_at, lever) = lean_over(structure, island, &contacts)?;
    if f64::from(lever) < cfg.min_lever {
        return None;
    }
    let axis = hinge_axis(lean);
    let outer = |c: &Contact| c.anchor.dot(lean) + half_reach(c, lean);
    let band = cfg.edge_band as f32;
    let edge: Vec<(u32, Vec3)> = cut
        .iter()
        .filter(|(_, c)| outer(c) >= edge_at - band)
        .map(|&(block, c)| (block, c.anchor + lean * (edge_at - c.anchor.dot(lean))))
        .collect();
    let n = edge.len() as f32;
    let along = edge.iter().map(|e| e.1.dot(axis)).sum::<f32>() / n;
    let y = edge.iter().map(|e| e.1.y).sum::<f32>() / n;
    Some(HingePlan {
        point: lean * edge_at + axis * along + Vec3::Y * y,
        axis,
        lean,
        lever,
        edge,
    })
}

/// The island `island` (lowest block `first_block`) committed with a hinge: its joint to the root.
pub(super) fn form(
    ctx: &mut Advance,
    stress: &mut BuildingStress,
    b: &Building,
    island: Entity,
    first_block: u32,
    plan: HingePlan,
) {
    let frame = b.structure.frame();
    let Some(world) = world_frame(frame, &plan) else {
        warn!("hinge frame of {plan:?} refused; the part falls free");
        return;
    };
    let at = world.point;
    let collider = match Collider::sphere(ANCHOR_RADIUS) {
        Ok(c) => c,
        Err(e) => {
            warn!("hinge anchor collider refused ({e}); the part falls free");
            return;
        }
    };
    let depth = 2.0 * ctx.config.lifetime.kill_depth;
    let anchor = ctx
        .commands
        .spawn((
            RigidBody::Static,
            collider,
            Transform::from_translation(Vec3::new(at.x, frame.translation.y - depth, at.z)),
        ))
        .id();
    let jolt = |v: Vec3| JoltVec3::new(v.x, v.y, v.z);
    let settings = HingeConstraintSettings::new(
        RVec3::new(at.x as Real, at.y as Real, at.z as Real),
        jolt(world.axis),
        jolt(world.normal),
    );
    let joint = ctx
        .commands
        .spawn(HingeJoint::new(anchor, island, settings))
        .id();
    let rotation = ctx
        .transforms
        .get(island)
        .map_or(frame.rotation, |t| t.rotation);
    ctx.log.0.push(LogEntry::Hinge {
        step: ctx.step.get(),
        building: b.id,
        first_block,
        event: HingeEvent::Formed {
            lever_bits: plan.lever.to_bits(),
        },
    });
    stress.hinges.insert(
        island,
        Hinge {
            joint,
            anchor,
            plan,
            step: ctx.step.get(),
            rotation,
            first_block,
        },
    );
}

/// Releases the hinges of the building that are due (module docs). Runs after every change of the
/// tick to the island bodies, so a joint goes in the same flush as its body.
pub(super) fn tend(
    ctx: &mut Advance,
    damage: &BuildingDamage,
    stress: &mut BuildingStress,
    b: &Building,
    joints: &JointImpulses,
    cfg: &HingeConfig,
    substeps: u32,
) {
    if stress.hinges.is_empty() {
        return;
    }
    let step = ctx.step.get();
    let dt = ctx.fixed.timestep().as_secs_f64();
    let mut released = Vec::new();
    for (&island, hinge) in &stress.hinges {
        let held = |block: u32| damage.home[block as usize] == BlockHome::Island(island);
        let splitting = stress.detaches.iter().any(|op| {
            op.islands
                .iter()
                .any(|i| !i.done && i.parent == Some(island))
                || op
                    .fragments
                    .as_ref()
                    .is_some_and(|f| !f.done && f.parent == Some(island))
        });
        let tilt = ctx
            .transforms
            .get(island)
            .map_or(0.0, |t| t.rotation.angle_between(hinge.rotation));
        let force = match joints.get(hinge.joint) {
            Some(JointImpulse::Hinge { position, .. }) => {
                f64::from(position.length()) / (dt / f64::from(substeps.max(1)))
            }
            _ => 0.0,
        };
        let mass = stress
            .islands_mass
            .get(&island)
            .copied()
            .unwrap_or(0.0)
            .clamp(f64::from(MIN_MASS), f64::from(MAX_MASS));
        let reason = if !damage.home.contains(&BlockHome::Island(island)) {
            Some(HingeRelease::Gone)
        } else if splitting || !hinge.plan.edge.iter().all(|&(block, _)| held(block)) {
            Some(HingeRelease::Split)
        } else if f64::from(tilt.to_degrees()) >= cfg.release_angle_deg {
            Some(HingeRelease::Angle)
        } else if force > cfg.release_force_weights * mass * structure::G {
            Some(HingeRelease::Load)
        } else if (step - hinge.step) as f64 * dt >= cfg.max_seconds {
            Some(HingeRelease::Time)
        } else {
            None
        };
        if let Some(reason) = reason {
            released.push((island, reason, tilt));
        }
    }
    for (island, reason, tilt) in released {
        release(ctx, stress, b, island, reason, tilt);
    }
}

/// Releases the hinges of the building's islands that struck a block of another building this
/// tick (module docs). The joint held the island through the step: its force on the island (the
/// last substep's `JointImpulse::Hinge` position impulse over the substep, negated: the impulse
/// acts on the anchor; a toppling part's reaction measured so points up and towards the fall) is
/// recorded for the island's whole-body solve of the tick, at the hinge point on its first edge
/// block.
pub(super) fn strike(
    ctx: &mut Advance,
    stress: &mut BuildingStress,
    b: &Building,
    state: &mut WholeBodyState,
    joints: &JointImpulses,
    substeps: u32,
) {
    let dt = ctx.fixed.timestep().as_secs_f32();
    let struck = state.struck().clone();
    let hit: Vec<(Entity, f32)> = stress
        .hinges
        .iter()
        .filter(|(island, _)| struck.contains_key(island))
        .map(|(&island, hinge)| {
            let tilt = ctx
                .transforms
                .get(island)
                .map_or(0.0, |t| t.rotation.angle_between(hinge.rotation));
            if let (Some(JointImpulse::Hinge { position, .. }), Some(&(block, _))) =
                (joints.get(hinge.joint), hinge.plan.edge.first())
            {
                // The impulse is the anchor's (body 1): the island takes its opposite.
                let force = -position / (dt / substeps.max(1) as f32);
                state.set_joint(island, block, hinge.plan.point, force);
            }
            (island, tilt)
        })
        .collect();
    for (island, tilt) in hit {
        release(ctx, stress, b, island, HingeRelease::Struck, tilt);
    }
}

/// Despawns the joint and anchor of `island`'s hinge and logs why.
fn release(
    ctx: &mut Advance,
    stress: &mut BuildingStress,
    b: &Building,
    island: Entity,
    reason: HingeRelease,
    tilt: f32,
) {
    let Some(hinge) = stress.hinges.remove(&island) else {
        return;
    };
    ctx.commands.entity(hinge.joint).try_despawn();
    ctx.commands.entity(hinge.anchor).try_despawn();
    ctx.log.0.push(LogEntry::Hinge {
        step: ctx.step.get(),
        building: b.id,
        first_block: hinge.first_block,
        event: HingeEvent::Released {
            reason,
            tilt_bits: tilt.to_bits(),
        },
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::shipped_text;
    use crate::proving_ground::building::tower_building;
    use structure::StructureConfig;

    fn cfg() -> HingeConfig {
        HingeConfig {
            enabled: true,
            min_blocks: 1,
            min_lever: 0.5,
            edge_band: 1.0,
            release_angle_deg: 25.0,
            release_force_weights: 4.0,
            max_seconds: 5.0,
        }
    }

    fn tower(floors: u32, bays: (u32, u32)) -> Structure {
        let cfg = StructureConfig::from_ron_str(&shipped_text("world/structure.ron")).unwrap();
        let b = tower_building(
            floors,
            bays,
            3.6,
            0.0,
            cfg.bay_span,
            cfg.column.width,
            Vec2::ZERO,
        );
        structure::generate(&b, &cfg).unwrap()
    }

    /// A tower without its +x level-0 columns overturns: its part above the -x columns leaves them
    /// as its stump, leaning towards +x over their outer face; the intact tower stands.
    #[test]
    fn a_tower_without_its_plus_x_columns_overturns_over_the_minus_x_edge() {
        let s = tower(10, (1, 1));
        let state = s.intact_state();
        let column0 = |b: &structure::Block| b.level == 0 && b.kind == structure::BlockKind::Column;
        let mut home = vec![BlockHome::Static; s.blocks().len()];
        assert!(
            overturns(&s, &state, &home, &cfg()).is_empty(),
            "the intact tower stands"
        );
        for (i, b) in s.blocks().iter().enumerate() {
            if column0(b) && b.center.x > 0.0 {
                home[i] = BlockHome::Gone;
            }
        }
        let over = overturns(&s, &state, &home, &cfg());
        assert_eq!(over.len(), 1, "one part overturns");
        let (part, cut) = &over[0];
        assert!(!cut.is_empty());
        let standing: Vec<bool> = s
            .blocks()
            .iter()
            .zip(&home)
            .map(|(b, h)| column0(b) && *h == BlockHome::Static)
            .collect();
        assert!(part.len() > 100 && part.iter().all(|&b| !standing[b as usize]));
        let plan = plan(&s, part, &standing, &cfg()).expect("a hinge");
        assert!(plan.lean.distance(Vec3::X) < 1e-4, "{plan:?}");
        assert!(plan.axis.cross(Vec3::Z).length() < 1e-4, "{plan:?}");
        assert!(plan.point.x < 0.0 && plan.lever >= 0.5, "{plan:?}");
        // Nothing standing under the part: no cut, no hinge.
        let none = vec![false; s.blocks().len()];
        assert_eq!(plan_of(&s, part, &none), None);
        // Fewer blocks than min_blocks: no hinge, no overturn.
        let mut c = cfg();
        c.min_blocks = part.len() as u32 + 1;
        assert_eq!(super::plan(&s, part, &standing, &c), None);
        assert!(overturns(&s, &state, &home, &c).is_empty());
    }

    fn plan_of(s: &Structure, island: &[u32], standing: &[bool]) -> Option<HingePlan> {
        plan(s, island, standing, &cfg())
    }

    fn lean_plan(lean: Vec3) -> HingePlan {
        HingePlan {
            point: Vec3::new(1.0, 0.0, -2.0),
            axis: hinge_axis(lean),
            lean,
            lever: 1.0,
            edge: Vec::new(),
        }
    }

    /// The frame the joint got before `world_frame`: the plan's axes turned by the building's
    /// `f32` rotation.
    fn turned(frame: &Frame, plan: &HingePlan) -> WorldFrame {
        WorldFrame {
            point: frame.to_world(plan.point),
            axis: frame.rotation * plan.axis,
            normal: frame.rotation * Vec3::Y,
        }
    }

    /// Every hinge plan makes a joint frame the plugin accepts: over the frame of every seed-42
    /// building and leans every 5 degrees (and along the local axes), `world_frame` is valid and is
    /// the turned plan up to rounding. Witness (the seed-42 domino 623 into 622, whose 622 hinge
    /// the plugin refused with `JointCreationFailed`): that plan turned by 622's frame in `f32`
    /// misses the unit rule.
    #[test]
    fn hinge_frames_meet_the_joint_rule() {
        use crate::AppMode;
        use crate::config::{ASSETS_ROOT, Cli, GameSetup};
        let witness = Frame {
            translation: Vec3::ZERO,
            rotation: Quat::from_xyzw(0.0, 0.713_012_5, 0.0, -0.701_151_43),
        };
        let plan = lean_plan(Vec3::new(0.005_924_666_8, 0.0, -0.999_982_4));
        assert!(
            !turned(&witness, &plan).is_valid(),
            "GATE broken: the witness frame passes the rule turned in f32"
        );
        assert!(world_frame(&witness, &plan).is_some());
        let setup = GameSetup::load(
            AppMode::Headless,
            std::path::Path::new(ASSETS_ROOT),
            &Cli::default(),
        )
        .unwrap_or_else(|e| panic!("GATE broken: {e}"));
        let layout = citygen::generate(42, &setup.city).expect("seed 42 generates");
        let one_bay = Vec2::splat((setup.structure.bay_span + setup.structure.column.width) / 2.0);
        let mut leans: Vec<Vec3> = (0..72)
            .map(|k| {
                let (sin, cos) = (k as f32 * 5.0).to_radians().sin_cos();
                Vec3::new(cos, 0.0, sin)
            })
            .collect();
        leans.extend([Vec3::X, Vec3::NEG_X, Vec3::Z, Vec3::NEG_Z, plan.lean]);
        let (mut checked, mut turned_invalid) = (0usize, 0usize);
        for building in &layout.buildings {
            // The frame depends only on the axis and the centre.
            let one = citygen::Building {
                half_extents: one_bay,
                floors: 1,
                height: building.floor_height,
                upper_tiers: Vec::new(),
                ..building.clone()
            };
            let s = structure::generate(&one, &setup.structure).expect("one bay generates");
            let frame = s.frame();
            for &lean in &leans {
                let plan = lean_plan(lean);
                let world = world_frame(frame, &plan)
                    .unwrap_or_else(|| panic!("lot {} lean {lean}: no frame", building.lot));
                let old = turned(frame, &plan);
                assert!(
                    world.axis.distance(old.axis) < 1e-5
                        && world.normal.distance(old.normal) < 1e-5
                        && world.point == old.point,
                    "lot {} lean {lean}: {world:?} is not the turned plan {old:?}",
                    building.lot
                );
                turned_invalid += usize::from(!old.is_valid());
                checked += 1;
            }
        }
        assert!(checked > 80_000, "GATE broken: {checked} frames");
        println!("hinge frames checked={checked} turned_f32_invalid={turned_invalid}");
        // A plan that cannot make a frame makes no joint.
        assert_eq!(world_frame(&witness, &lean_plan(Vec3::NAN)), None);
    }
}
