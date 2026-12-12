//! Destruction welds: force-only breakable fixed joints between the bodies of a damaged building
//! (zone bodies, the static root, the ground), their withholding around detaches, their arming and
//! the push of a woken zone.

use super::damage::{Advance, BlockHome, BuildingDamage, HitSource, LogEntry};
use crate::proving_ground::building::{weld_limits, weld_settings};
use bevy::prelude::*;
use oxijolt_bevy::{ExternalForce, FixedJoint, GravityScale, JointSolverOverrides};
use std::collections::{BTreeMap, BTreeSet};
use structure::{BondEnd, Structure};

/// One weld of a damaged building; `bond` is its bond id in the structure.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct DestructionWeld {
    pub building: Entity,
    pub bond: u32,
}

/// Spawns the unarmed weld of `bond` between `body1` and `body2` (world anchor and building axes,
/// as the proving-ground building), with the configured solver overrides.
pub fn spawn_weld(
    ctx: &mut Advance,
    structure: &Structure,
    root: Entity,
    bond: u32,
    body1: Entity,
    body2: Entity,
) -> Entity {
    let settings = weld_settings(structure.frame(), &structure.bonds()[bond as usize]);
    let mut weld = ctx.commands.spawn((
        DestructionWeld {
            building: root,
            bond,
        },
        FixedJoint::new(body1, body2, settings),
    ));
    if let Some(solver) = ctx.config.welds.solver {
        weld.insert(JointSolverOverrides {
            priority: Some(solver.priority),
            velocity_steps_override: Some(solver.velocity_steps),
            position_steps_override: Some(solver.position_steps),
        });
    }
    weld.id()
}

/// Whether some block end of `bond` is still in the static compound.
fn names_root(damage: &BuildingDamage, structure: &Structure, bond: u32) -> bool {
    let bond = &structure.bonds()[bond as usize];
    let is_static = |block: u32| damage.home[block as usize] == BlockHome::Static;
    is_static(bond.a) || matches!(bond.b, BondEnd::Block(b) if is_static(b))
}

/// Despawns every live weld naming the root and withholds its bond with its armed state; the
/// dynamic ends lose gravity until `release_withheld`. Welds between dynamic bodies and to the
/// ground stay.
pub fn withhold_root_welds(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    structure: &Structure,
    root: Entity,
    ground: Option<Entity>,
) {
    let named: Vec<(u32, Entity)> = damage
        .welds
        .iter()
        .filter(|&(&bond, _)| names_root(damage, structure, bond))
        .map(|(&bond, &weld)| (bond, weld))
        .collect();
    for (bond, weld) in named {
        if let Some((a, b)) = damage.weld_ends(structure, bond, root, ground) {
            for body in [a, b] {
                if body != root && Some(body) != ground && damage.held.insert(body) {
                    ctx.commands.entity(body).try_insert(GravityScale(0.0));
                }
            }
        }
        ctx.commands.entity(weld).try_despawn();
        damage.welds.remove(&bond);
        let armed = damage.armed.remove(&bond);
        damage.withheld.insert(bond, armed);
    }
}

/// Re-spawns every withheld weld whose bond is intact between the bond's current ends, armed if it
/// was, and gives every held body its gravity back. Both take effect at the next `Prepare`. A
/// weld between a pushed zone body and an island body is not re-added: its bond is released
/// (`release_bond`).
pub fn release_withheld(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    structure: &Structure,
    building: u64,
    root: Entity,
    ground: Option<Entity>,
) {
    let confirm = ctx.config.welds.confirm_steps;
    let (pushed, islands) = (pushed_bodies(damage), island_bodies(damage));
    for (bond, armed) in std::mem::take(&mut damage.withheld) {
        if !damage.state.intact(bond) {
            continue;
        }
        let Some((a, b)) = damage.weld_ends(structure, bond, root, ground) else {
            continue;
        };
        if holds_island(&pushed, &islands, a, b) {
            release_bond(ctx, damage, building, bond);
            continue;
        }
        let weld = spawn_weld(ctx, structure, root, bond, a, b);
        if armed {
            ctx.commands
                .entity(weld)
                .insert(weld_limits(&structure.bonds()[bond as usize], confirm));
            damage.armed.insert(bond);
        }
        damage.welds.insert(bond, weld);
    }
    for body in std::mem::take(&mut damage.held) {
        ctx.commands.entity(body).try_insert(GravityScale(1.0));
    }
}

/// Zone bodies still pushed, over every zone of the building.
fn pushed_bodies(damage: &BuildingDamage) -> BTreeSet<Entity> {
    damage
        .zones
        .iter()
        .flat_map(|z| z.pushed.iter().copied())
        .collect()
}

fn island_bodies(damage: &BuildingDamage) -> BTreeSet<Entity> {
    damage
        .home
        .iter()
        .filter_map(|h| match *h {
            BlockHome::Island(e) => Some(e),
            _ => None,
        })
        .collect()
}

/// Whether a weld between `a` and `b` would tie a pushed zone body to an island body.
fn holds_island(
    pushed: &BTreeSet<Entity>,
    islands: &BTreeSet<Entity>,
    a: Entity,
    b: Entity,
) -> bool {
    (pushed.contains(&a) && islands.contains(&b)) || (pushed.contains(&b) && islands.contains(&a))
}

/// Breaks `bond` in the state without a weld break: a pushed zone does not hold the island, or it
/// would hand the push to the island and throw it off its remainder (TASK-026 kick probe: the
/// island's momentum change in the push window is its welds' impulse, from the first push step).
fn release_bond(ctx: &mut Advance, damage: &mut BuildingDamage, building: u64, bond: u32) {
    damage.state.break_bond(bond);
    ctx.log.0.push(LogEntry::Released {
        step: ctx.step.get(),
        building,
        bond,
    });
}

/// Every tick, op or not: ends the pushes that are due, and the push of every pushed zone body that
/// no live weld path ties to the ground or the compound root any more. A freed block, a welded
/// cluster of freed blocks, or one that hangs only on a falling island is not accelerated further,
/// so a knocked-out zone does not drag the island off its remainder.
pub fn update_pushes(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    structure: &Structure,
    root: Entity,
    ground: Option<Entity>,
) {
    let step = ctx.step.get();
    if damage.zones.iter().all(|z| z.push_until.is_none()) {
        return;
    }
    let anchored = anchored(damage, structure, root, ground);
    for zone in &mut damage.zones {
        let Some(until) = zone.push_until else {
            continue;
        };
        let due = step >= until;
        if due {
            zone.push_until = None;
        }
        for &block in &zone.blocks {
            let BlockHome::Zone(e) = damage.home[block as usize] else {
                continue;
            };
            let freed = !anchored.contains(&e) && zone.pushed.remove(&e);
            if due || freed {
                ctx.commands.entity(e).try_insert(ExternalForce(Vec3::ZERO));
            }
        }
        if due {
            zone.pushed.clear();
        }
    }
}

/// The bodies a path of live welds ties to the ground or the root (a path may pass through an
/// island body; an island alone anchors nothing).
fn anchored(
    damage: &BuildingDamage,
    structure: &Structure,
    root: Entity,
    ground: Option<Entity>,
) -> BTreeSet<Entity> {
    let mut edges: BTreeMap<Entity, Vec<Entity>> = BTreeMap::new();
    for &bond in damage.welds.keys() {
        if let Some((a, b)) = damage.weld_ends(structure, bond, root, ground) {
            edges.entry(a).or_default().push(b);
            edges.entry(b).or_default().push(a);
        }
    }
    let mut seen: BTreeSet<Entity> = [root].into_iter().chain(ground).collect();
    let mut stack: Vec<Entity> = seen.iter().copied().collect();
    while let Some(e) = stack.pop() {
        for &n in edges.get(&e).into_iter().flatten() {
            if seen.insert(n) {
                stack.push(n);
            }
        }
    }
    seen
}

/// With no op in flight: arms every unarmed weld once all zone and island bodies of the building
/// sleep or `welds.arm_after_steps` steps after the last op finished, and starts the push of
/// every zone armed then (`hit.push_acceleration`, or `impact.push_acceleration` for an impact
/// zone, along the hit direction, for `hit.push_steps` steps, ended early per body by
/// `update_pushes`; a zero acceleration or direction gives no push). The welds between the pushed
/// zone bodies and island bodies are removed in the same flush (`release_bond`).
pub fn arm_and_push(
    ctx: &mut Advance,
    damage: &mut BuildingDamage,
    structure: &Structure,
    building: u64,
    root: Entity,
    ground: Option<Entity>,
) {
    let step = ctx.step.get();
    let bodies: Vec<Entity> = damage
        .home
        .iter()
        .filter_map(|h| match *h {
            BlockHome::Zone(e) | BlockHome::Island(e) => Some(e),
            _ => None,
        })
        .collect();
    if damage.zones.iter().all(|z| z.armed_at.is_some()) {
        return;
    }
    let asleep = bodies.iter().all(|&e| {
        ctx.bodies
            .body_of(e)
            .and_then(|id| ctx.jolt.body(id).ok())
            .is_some_and(|b| !b.is_active())
    });
    let timeout = step + 1 >= damage.clock + u64::from(ctx.config.welds.arm_after_steps);
    if !(asleep || timeout) {
        return;
    }
    let confirm = ctx.config.welds.confirm_steps;
    for (&bond, &weld) in &damage.welds {
        if damage.armed.insert(bond) {
            ctx.commands
                .entity(weld)
                .try_insert(weld_limits(&structure.bonds()[bond as usize], confirm));
        }
    }
    let push_steps = ctx.config.hit.push_steps;
    for zone in damage.zones.iter_mut().filter(|z| z.armed_at.is_none()) {
        zone.armed_at = Some(step);
        let acceleration = match zone.hit.source {
            HitSource::Debug => ctx.config.hit.push_acceleration,
            HitSource::Impact => ctx.config.impact.push_acceleration,
        };
        let direction = zone.hit.direction.normalize_or_zero();
        if direction == Vec3::ZERO || acceleration == 0.0 {
            continue;
        }
        zone.push_until = Some(step + u64::from(push_steps));
        for &block in &zone.blocks {
            let BlockHome::Zone(e) = damage.home[block as usize] else {
                continue;
            };
            let mass = structure.blocks()[block as usize].mass;
            ctx.commands
                .entity(e)
                .try_insert(ExternalForce(direction * mass * acceleration));
            zone.pushed.insert(e);
        }
    }
    // The welds between pushed zone bodies and island bodies go in the same flush as the push.
    let (pushed, islands) = (pushed_bodies(damage), island_bodies(damage));
    let held: Vec<(u32, Entity)> = damage
        .welds
        .iter()
        .filter(|&(&bond, _)| {
            damage
                .weld_ends(structure, bond, root, ground)
                .is_some_and(|(a, b)| holds_island(&pushed, &islands, a, b))
        })
        .map(|(&bond, &weld)| (bond, weld))
        .collect();
    for (bond, weld) in held {
        ctx.commands.entity(weld).try_despawn();
        damage.welds.remove(&bond);
        damage.armed.remove(&bond);
        release_bond(ctx, damage, building, bond);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::shipped_text;
    use crate::proving_ground::building::tower_building;
    use structure::StructureConfig;

    fn tower() -> Structure {
        let cfg = StructureConfig::from_ron_str(&shipped_text("world/structure.ron")).unwrap();
        let b = tower_building(
            3,
            (1, 1),
            3.6,
            0.0,
            cfg.bay_span,
            cfg.column.width,
            Vec2::ZERO,
        );
        structure::generate(&b, &cfg).unwrap()
    }

    fn entity(n: u32) -> Entity {
        Entity::from_raw_u32(n).unwrap()
    }

    /// The first block-block bond with neither block in `taken`: (bond, a, b); both blocks are
    /// added to `taken`.
    fn block_bond(s: &Structure, taken: &mut Vec<u32>) -> (u32, u32, u32) {
        let found = (0u32..)
            .zip(s.bonds())
            .find_map(|(i, b)| match b.b {
                BondEnd::Block(y) if !taken.contains(&b.a) && !taken.contains(&y) => {
                    Some((i, b.a, y))
                }
                _ => None,
            })
            .unwrap();
        taken.extend([found.1, found.2]);
        found
    }

    /// A zone body welded only to an island is not anchored; one welded to the root, or through
    /// an island that is welded to the root, is.
    #[test]
    fn an_island_alone_anchors_nothing() {
        let s = tower();
        let (root, ground) = (entity(1), entity(2));
        let (hanging, free_island) = (entity(10), entity(11));
        let (rooted, rooted_island, through) = (entity(12), entity(13), entity(14));
        let mut d = BuildingDamage::new(&s);
        let mut taken = Vec::new();
        let weld = |d: &mut BuildingDamage, bond: u32| {
            let n = 20 + u32::try_from(d.welds.len()).unwrap();
            d.welds.insert(bond, entity(n));
        };
        // hanging -- free_island
        let (bond, z, i) = block_bond(&s, &mut taken);
        d.home[z as usize] = BlockHome::Zone(hanging);
        d.home[i as usize] = BlockHome::Island(free_island);
        weld(&mut d, bond);
        // rooted -- static block
        let (bond, z, _static_end) = block_bond(&s, &mut taken);
        d.home[z as usize] = BlockHome::Zone(rooted);
        weld(&mut d, bond);
        // rooted_island -- static block
        let (bond, i, _static_end) = block_bond(&s, &mut taken);
        d.home[i as usize] = BlockHome::Island(rooted_island);
        weld(&mut d, bond);
        // through -- rooted_island (another of its blocks)
        let (bond, z, i) = block_bond(&s, &mut taken);
        d.home[z as usize] = BlockHome::Zone(through);
        d.home[i as usize] = BlockHome::Island(rooted_island);
        weld(&mut d, bond);

        let a = anchored(&d, &s, root, Some(ground));
        assert!(!a.contains(&hanging), "hangs on a free island only");
        assert!(!a.contains(&free_island), "an island alone anchors nothing");
        assert!(a.contains(&rooted), "welded to the root");
        assert!(a.contains(&rooted_island), "island welded to the root");
        assert!(
            a.contains(&through),
            "a path through an island to the root anchors"
        );
    }
}
