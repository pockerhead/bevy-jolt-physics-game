//! The breakable building of the proving ground (variant A of the destruction spike): one building
//! from the `structure` crate whose every block is a dynamic body and every bond a breakable weld.
//!
//! `BuildingAction::Spawn` generates the structure and spawns one body per block (box collider,
//! material mass and friction) and one `FixedJoint` per bond; ground bonds weld to the static
//! `GroundCollider`. The welds are armed (get their `BreakableJoint`) once the building has settled:
//! when every block sleeps, after `building.arm_after_steps` steps, or at the collapse trigger,
//! whichever comes first. The spawn jolt (gravity applied at once) is not a real load. Welds break on
//! force only: `max_force` is the structure's threshold, `max_torque` is infinite. The structure's
//! own `max_torque` (force x half the contact side) is ignored, because a welded frame carries larger
//! bending moments at rest and an intact building would break under its own weight. `Clear` removes
//! the building, `Collapse` arms it and removes the ground-floor columns of `building.trigger` with
//! their bonds. Every weld break of the building is recorded in `ProvingBuilding` as typed state.
//! Broken welds stay as disabled joint entities until the building is cleared.
//!
//! The native bodies and joints are created or removed by the plugin at the next executed fixed
//! tick's `PhysicsSystems::Prepare`, one update later.

use super::GroundCollider;
use super::config::{
    BuildingConfig, BuildingSource, CollapseTrigger, MAX_BUILDING_BLOCKS, MAX_BUILDING_FLOORS,
    ProvingGroundConfig,
};
use crate::city::{City, CitySetup};
use bevy::prelude::*;
use oxijolt_bevy::oxijolt::limits::{MAX_MASS, MIN_MASS};
use oxijolt_bevy::oxijolt::{FixedConstraintSettings, RVec3, Real, Vec3 as JoltVec3};
use oxijolt_bevy::{
    BreakableJoint, Collider, FixedJoint, Friction, JointBroken, JointSolverOverrides,
    JoltEntities, JoltWorld, Mass, PhysicsStep, RigidBody,
};
use std::sync::Arc;
use structure::{BlockKind, Bond, BondEnd, Frame, Structure, StructureConfig};

/// One block body of the proving-ground building; `index` is its block id in the structure.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct BuildingBlock {
    pub index: u32,
    pub material: structure::Material,
    pub half_extents: Vec3,
}

/// One weld of the proving-ground building; `index` is its bond id in the structure.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildingBond {
    pub index: u32,
}

/// A debug request about the proving-ground building.
#[derive(Message, Clone, Copy, Debug, PartialEq)]
pub enum BuildingAction {
    /// Replace the building by a new one at `focus + building.offset` (world x/z).
    Spawn { focus: Vec2 },
    /// Remove the building.
    Clear,
    /// Remove the ground-floor columns of `building.trigger` and their welds.
    Collapse,
}

/// The live proving-ground building, if any.
#[derive(Resource, Clone, Debug, Default)]
pub struct ProvingBuilding {
    pub live: Option<LiveBuilding>,
}

/// Entities and history of the live building. `blocks` and `bonds` are in structure order (index
/// = block or bond id); entities removed by `Collapse` stay listed.
#[derive(Clone, Debug)]
pub struct LiveBuilding {
    pub structure: Arc<Structure>,
    pub blocks: Vec<Entity>,
    pub bonds: Vec<Entity>,
    /// Block ids removed by `Collapse`, in removal order.
    pub removed: Vec<u32>,
    /// Weld breaks in message order.
    pub broken: Vec<BrokenBond>,
    /// `PhysicsStep` after the first step in which every block had a native body.
    pub created_step: Option<u64>,
    /// When the welds got their `BreakableJoint`; `None` while unarmed.
    pub armed: Option<Arming>,
}

/// The arming of the welds: the `PhysicsStep` it was decided at (the next step's `Prepare`
/// registers the breakables) and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arming {
    pub step: u64,
    pub reason: ArmReason,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmReason {
    /// Every block was asleep.
    Settled,
    /// `building.arm_after_steps` steps after creation.
    Timeout,
    /// The collapse trigger came first.
    Collapse,
}

/// One weld break of the building.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrokenBond {
    /// `PhysicsStep` of the breaking sample.
    pub step: u64,
    pub bond: u32,
    /// N.
    pub force: f32,
    /// N·m.
    pub torque: f32,
}

/// A rectangular tower without tiers centered on `center` (world x/z): `bays` per local (x, z)
/// axis at `bay_span`, so the structure's column grid snaps to exactly those bays; local X is
/// rotated `axis_deg` from world X toward world Z.
pub fn tower_building(
    floors: u32,
    bays: (u32, u32),
    floor_height: f32,
    axis_deg: f32,
    bay_span: f32,
    column_width: f32,
    center: Vec2,
) -> citygen::Building {
    let half = |n: u32| (n as f32 * bay_span + column_width) / 2.0;
    let (sin, cos) = axis_deg.to_radians().sin_cos();
    citygen::Building {
        lot: 0,
        center,
        axis: Vec2::new(cos, sin),
        half_extents: Vec2::new(half(bays.0), half(bays.1)),
        height: floors as f32 * floor_height,
        floors,
        floor_height,
        kind: citygen::BuildingKind::Generic,
        upper_tiers: Vec::new(),
    }
}

/// The citygen building of `cfg.source` centered on `center`. A `City` source needs the city.
pub fn source_building(
    cfg: &BuildingConfig,
    city: Option<&City>,
    structure: &StructureConfig,
    center: Vec2,
) -> Result<citygen::Building, String> {
    match cfg.source {
        BuildingSource::Tower {
            floors,
            bays,
            floor_height,
            axis_deg,
        } => Ok(tower_building(
            floors,
            bays,
            floor_height,
            axis_deg,
            structure.bay_span,
            structure.column.width,
            center,
        )),
        BuildingSource::City { index } => {
            let city = city.ok_or("building.source City: no city")?;
            let mut building = city.layout.buildings.get(index).cloned().ok_or_else(|| {
                format!(
                    "building.source City index {index}: city seed {} has {} buildings",
                    city.seed,
                    city.layout.buildings.len()
                )
            })?;
            if building.floors > MAX_BUILDING_FLOORS {
                return Err(format!(
                    "building.source City index {index}: {} floors, more than {MAX_BUILDING_FLOORS}",
                    building.floors
                ));
            }
            building.center = center;
            Ok(building)
        }
    }
}

/// The structure fits the body budget and every block mass is one oxijolt accepts.
pub fn check_structure(s: &Structure) -> Result<(), String> {
    let count = s.blocks().len();
    if count > MAX_BUILDING_BLOCKS as usize {
        return Err(format!(
            "{count} blocks, more than MAX_BUILDING_BLOCKS {MAX_BUILDING_BLOCKS}"
        ));
    }
    for (i, block) in s.blocks().iter().enumerate() {
        if !(MIN_MASS..=MAX_MASS).contains(&block.mass) {
            return Err(format!(
                "block {i} mass {} kg outside [{MIN_MASS}, {MAX_MASS}]",
                block.mass
            ));
        }
    }
    Ok(())
}

/// The world-space weld of `bond`: at its contact anchor, with the building's local X and Y axes.
pub fn weld_settings(frame: &Frame, bond: &Bond) -> FixedConstraintSettings {
    let at = frame.to_world(bond.contact.anchor);
    let axis = |v: Vec3| {
        let v = frame.rotation * v;
        JoltVec3::new(v.x, v.y, v.z)
    };
    FixedConstraintSettings::new(
        RVec3::new(at.x as Real, at.y as Real, at.z as Real),
        axis(Vec3::X),
        axis(Vec3::Y),
    )
}

/// Local x of two column lines closer than this is the same line, m (lines are a bay apart).
const LINE_EPS: f32 = 1e-3;

/// The level-0 columns `trigger` removes, in block order.
pub fn trigger_columns(s: &Structure, trigger: CollapseTrigger) -> Vec<u32> {
    let columns: Vec<(u32, Vec3)> = (0u32..)
        .zip(s.blocks())
        .filter(|(_, b)| b.kind == BlockKind::Column && b.level == 0)
        .map(|(i, b)| (i, b.center))
        .collect();
    match trigger {
        CollapseTrigger::CornerColumn => columns
            .iter()
            .min_by(|a, b| {
                (a.1.x, a.1.z)
                    .partial_cmp(&(b.1.x, b.1.z))
                    .expect("finite block centers")
            })
            .map(|c| vec![c.0])
            .unwrap_or_default(),
        CollapseTrigger::GroundLines(n) => {
            let mut lines: Vec<f32> = Vec::new();
            let mut xs: Vec<f32> = columns.iter().map(|c| c.1.x).collect();
            xs.sort_by(f32::total_cmp);
            for x in xs {
                if lines.last().is_none_or(|last| x - last > LINE_EPS) {
                    lines.push(x);
                }
            }
            let Some(&limit) = lines.get((n as usize).min(lines.len()).saturating_sub(1)) else {
                return Vec::new();
            };
            columns
                .iter()
                .filter(|c| c.1.x <= limit + LINE_EPS)
                .map(|c| c.0)
                .collect()
        }
    }
}

/// The footprint of half extents `half_xz` (local x, z) rotated by `rotation` around `center`
/// (world x/z) lies on the ground square `[-half_ground, half_ground]²`, edges included.
pub fn footprint_inside(center: Vec2, half_xz: Vec2, rotation: Quat, half_ground: f32) -> bool {
    [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)]
        .into_iter()
        .all(|(sx, sz)| {
            let corner = rotation * Vec3::new(sx * half_xz.x, 0.0, sz * half_xz.y);
            let p = center + corner.xz();
            p.x.abs() <= half_ground && p.y.abs() <= half_ground
        })
}

/// Everything a spawn needs, prepared before any entity changes so a refusal leaves the live
/// building as it was.
struct Prepared {
    structure: Structure,
    colliders: Vec<Collider>,
}

fn prepare(
    cfg: &BuildingConfig,
    city: Option<&City>,
    structure_cfg: &StructureConfig,
    center: Vec2,
) -> Result<Prepared, String> {
    let city = city.ok_or("no city: the ground needs one")?;
    let building = source_building(cfg, Some(city), structure_cfg, center)?;
    let structure = structure::generate(&building, structure_cfg).map_err(|e| e.to_string())?;
    check_structure(&structure)?;
    let half_ground = city.layout.ground_size / 2.0;
    if !footprint_inside(
        center,
        building.half_extents,
        structure.frame().rotation,
        half_ground,
    ) {
        return Err(format!(
            "footprint at {center} leaves the ground square of half size {half_ground}"
        ));
    }
    let colliders = structure
        .blocks()
        .iter()
        .enumerate()
        .map(|(i, b)| {
            Collider::cuboid(b.half_extents).map_err(|e| format!("block {i}: collider: {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Prepared {
        structure,
        colliders,
    })
}

fn despawn(commands: &mut Commands, live: &LiveBuilding) {
    for &bond in &live.bonds {
        commands.entity(bond).try_despawn();
    }
    for &block in &live.blocks {
        commands.entity(block).try_despawn();
    }
}

fn spawn(
    commands: &mut Commands,
    prepared: Prepared,
    cfg: &BuildingConfig,
    structure_cfg: &StructureConfig,
    ground: Entity,
) -> LiveBuilding {
    let Prepared {
        structure,
        colliders,
    } = prepared;
    let frame = *structure.frame();
    let blocks: Vec<Entity> = (0u32..)
        .zip(structure.blocks().iter().zip(colliders))
        .map(|(index, (block, collider))| {
            commands
                .spawn((
                    BuildingBlock {
                        index,
                        material: block.material,
                        half_extents: block.half_extents,
                    },
                    RigidBody::Dynamic,
                    collider,
                    Mass(block.mass),
                    Friction(structure_cfg.materials.get(block.material).friction),
                    Transform::from_translation(frame.to_world(block.center))
                        .with_rotation(frame.rotation),
                ))
                .id()
        })
        .collect();
    let bonds = (0u32..)
        .zip(structure.bonds())
        .map(|(index, bond)| {
            let body1 = match bond.b {
                BondEnd::Ground => ground,
                BondEnd::Block(_) => blocks[bond.a as usize],
            };
            let body2 = match bond.b {
                BondEnd::Ground => blocks[bond.a as usize],
                BondEnd::Block(b) => blocks[b as usize],
            };
            let mut entity = commands.spawn((
                BuildingBond { index },
                FixedJoint::new(body1, body2, weld_settings(&frame, bond)),
            ));
            if let Some(solver) = cfg.solver {
                entity.insert(JointSolverOverrides {
                    priority: Some(solver.priority),
                    velocity_steps_override: Some(solver.velocity_steps),
                    position_steps_override: Some(solver.position_steps),
                });
            }
            entity.id()
        })
        .collect();
    LiveBuilding {
        structure: Arc::new(structure),
        blocks,
        bonds,
        removed: Vec::new(),
        broken: Vec::new(),
        created_step: None,
        armed: None,
    }
}

/// The breakable limits of `bond`: the structure's force threshold, torque off (module doc).
pub fn weld_limits(bond: &Bond, confirm_steps: u16) -> BreakableJoint {
    BreakableJoint {
        max_force: bond.max_force,
        max_torque: f32::INFINITY,
        confirm_steps,
    }
}

/// Inserts the `BreakableJoint` of every weld still alive.
fn arm(commands: &mut Commands, live: &mut LiveBuilding, confirm_steps: u16, arming: Arming) {
    for (bond, &entity) in live.structure.bonds().iter().zip(&live.bonds) {
        commands
            .entity(entity)
            .try_insert(weld_limits(bond, confirm_steps));
    }
    live.armed = Some(arming);
}

/// Applies the building requests of this run in order. A refused spawn (no ground or city, an
/// invalid source, a structure over the body budget, a footprint off the ground) warns and leaves
/// the live building unchanged.
#[expect(
    clippy::too_many_arguments,
    reason = "the spawn reads config, city and ground; the collapse arms at the current step"
)]
pub fn apply_building_actions(
    mut reader: MessageReader<BuildingAction>,
    mut commands: Commands,
    config: Res<ProvingGroundConfig>,
    setup: Res<CitySetup>,
    city: Option<Res<City>>,
    ground: Query<Entity, With<GroundCollider>>,
    mut building: ResMut<ProvingBuilding>,
    step: Res<PhysicsStep>,
) {
    let cfg = &config.building;
    for action in reader.read() {
        match *action {
            BuildingAction::Spawn { focus } => {
                let Ok(ground) = ground.single() else {
                    warn!("proving ground: building refused, no single ground collider");
                    continue;
                };
                let center = focus + Vec2::new(cfg.offset.0, cfg.offset.1);
                let prepared = match prepare(cfg, city.as_deref(), &setup.structure, center) {
                    Ok(prepared) => prepared,
                    Err(e) => {
                        warn!("proving ground: building refused: {e}");
                        continue;
                    }
                };
                if let Some(live) = building.live.take() {
                    despawn(&mut commands, &live);
                }
                info!(
                    "proving ground: building of {} blocks and {} bonds at {center}",
                    prepared.structure.blocks().len(),
                    prepared.structure.bonds().len()
                );
                building.live = Some(spawn(
                    &mut commands,
                    prepared,
                    cfg,
                    &setup.structure,
                    ground,
                ));
            }
            BuildingAction::Clear => {
                if let Some(live) = building.live.take() {
                    despawn(&mut commands, &live);
                }
            }
            BuildingAction::Collapse => {
                let Some(live) = building.live.as_mut() else {
                    continue;
                };
                if live.armed.is_none() {
                    let arming = Arming {
                        step: step.get(),
                        reason: ArmReason::Collapse,
                    };
                    arm(&mut commands, live, cfg.confirm_steps, arming);
                }
                for block in trigger_columns(&live.structure, cfg.trigger) {
                    if live.removed.contains(&block) {
                        continue;
                    }
                    for &(_, bond) in live.structure.neighbours(block) {
                        commands.entity(live.bonds[bond as usize]).try_despawn();
                    }
                    commands.entity(live.blocks[block as usize]).try_despawn();
                    live.removed.push(block);
                }
            }
        }
    }
}

/// Records every weld break of the live building (`FixedPostUpdate`, after the break pass); breaks
/// of other joints are ignored.
pub fn record_breaks(
    mut broken: MessageReader<JointBroken>,
    bonds: Query<&BuildingBond>,
    mut building: ResMut<ProvingBuilding>,
) {
    for message in broken.read() {
        let Some(live) = building.live.as_mut() else {
            continue;
        };
        let Ok(bond) = bonds.get(message.joint) else {
            continue;
        };
        // A bond entity of a replaced building is not this building's.
        if live.bonds.get(bond.index as usize) != Some(&message.joint) {
            continue;
        }
        live.broken.push(BrokenBond {
            step: message.step,
            bond: bond.index,
            force: message.force,
            torque: message.torque,
        });
    }
}

/// Arms the welds of the live building once every block sleeps or `arm_after_steps` steps after
/// its creation (`FixedPostUpdate`, after `record_breaks`). Runs every tick until armed.
pub fn arm_breakables(
    mut commands: Commands,
    config: Res<ProvingGroundConfig>,
    step: Res<PhysicsStep>,
    bodies: JoltEntities,
    jolt: Res<JoltWorld>,
    mut building: ResMut<ProvingBuilding>,
) {
    let Some(live) = building.live.as_mut() else {
        return;
    };
    if live.armed.is_some() {
        return;
    }
    let mut asleep = true;
    for &entity in &live.blocks {
        let Some(body) = bodies.body_of(entity).and_then(|id| jolt.body(id).ok()) else {
            return; // not created yet
        };
        asleep &= !body.is_active();
    }
    let step = step.get();
    let created = *live.created_step.get_or_insert(step);
    let cfg = &config.building;
    let reason = if asleep {
        ArmReason::Settled
    } else if step - created + 1 >= u64::from(cfg.arm_after_steps) {
        ArmReason::Timeout
    } else {
        return;
    };
    arm(
        &mut commands,
        live,
        cfg.confirm_steps,
        Arming { step, reason },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::tests::{shipped, shipped_text};
    use crate::proving_ground::config::MAX_BUILDING_BAYS;

    fn structure_cfg() -> StructureConfig {
        StructureConfig::from_ron_str(&shipped_text("world/structure.ron")).unwrap()
    }

    fn tower(floors: u32, bays: (u32, u32), axis_deg: f32) -> Structure {
        let cfg = structure_cfg();
        let b = tower_building(
            floors,
            bays,
            3.6,
            axis_deg,
            cfg.bay_span,
            cfg.column.width,
            Vec2::new(3.0, -2.0),
        );
        structure::generate(&b, &cfg).unwrap()
    }

    fn level0_columns(s: &Structure) -> usize {
        s.blocks()
            .iter()
            .filter(|b| b.kind == BlockKind::Column && b.level == 0)
            .count()
    }

    #[test]
    fn tower_has_the_requested_bays_floors_and_frame() {
        for (bays, axis) in [((1, 1), 0.0), ((2, 3), 30.0), ((3, 1), -75.0)] {
            let s = tower(4, bays, axis);
            assert_eq!(
                level0_columns(&s),
                ((bays.0 + 1) * (bays.1 + 1)) as usize,
                "{bays:?}"
            );
            let levels = s.blocks().iter().map(|b| b.level).max().unwrap() + 1;
            assert_eq!(levels, 4);
            let expected = Quat::from_rotation_y(-axis.to_radians());
            assert!(
                s.frame().rotation.dot(expected).abs() >= 1.0 - 1e-6,
                "{axis}: {:?}",
                s.frame().rotation
            );
        }
    }

    /// `MAX_BUILDING_BLOCKS` is the block count of the largest tower the config accepts.
    #[test]
    fn largest_tower_has_max_building_blocks() {
        let s = tower(
            MAX_BUILDING_FLOORS,
            (MAX_BUILDING_BAYS, MAX_BUILDING_BAYS),
            0.0,
        );
        assert_eq!(s.blocks().len(), MAX_BUILDING_BLOCKS as usize);
        check_structure(&s).unwrap();
    }

    #[test]
    fn trigger_columns_on_a_three_by_three_tower() {
        let s = tower(2, (3, 3), 30.0);
        let count = |t| trigger_columns(&s, t).len();
        assert_eq!(count(CollapseTrigger::CornerColumn), 1);
        assert_eq!(count(CollapseTrigger::GroundLines(1)), 4);
        assert_eq!(count(CollapseTrigger::GroundLines(2)), 8);
        assert_eq!(count(CollapseTrigger::GroundLines(9)), 16);
        let corner = trigger_columns(&s, CollapseTrigger::CornerColumn)[0];
        let c = s.blocks()[corner as usize].center;
        for &i in &trigger_columns(&s, CollapseTrigger::GroundLines(9)) {
            let o = s.blocks()[i as usize];
            assert_eq!((o.kind, o.level), (BlockKind::Column, 0));
            assert!(
                (c.x, c.z) <= (o.center.x, o.center.z),
                "{c} vs {}",
                o.center
            );
        }
    }

    #[test]
    fn footprint_inside_cases() {
        let half = Vec2::new(2.0, 1.0);
        let id = Quat::IDENTITY;
        assert!(footprint_inside(Vec2::ZERO, half, id, 10.0));
        assert!(
            footprint_inside(Vec2::new(8.0, 9.0), half, id, 10.0),
            "edge"
        );
        assert!(!footprint_inside(Vec2::new(8.1, 0.0), half, id, 10.0));
        let turned = Quat::from_rotation_y(45f32.to_radians());
        // Unrotated the corner sits at x = 9.5; rotated 45° a corner reaches 7.5 + 3/sqrt(2) = 9.62.
        assert!(footprint_inside(Vec2::new(7.5, 0.0), half, id, 9.55));
        assert!(!footprint_inside(Vec2::new(7.5, 0.0), half, turned, 9.55));
    }

    fn city() -> City {
        let params: citygen::CityParams = shipped("world/city.ron");
        City {
            seed: 1,
            layout: Arc::new(citygen::generate(1, &params).unwrap()),
        }
    }

    fn actions_app(config: ProvingGroundConfig) -> App {
        let params: citygen::CityParams = shipped("world/city.ron");
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_message::<BuildingAction>()
            .init_resource::<ProvingBuilding>()
            .insert_resource(config)
            .insert_resource(CitySetup {
                seed: 1,
                params: Arc::new(params),
                structure: Arc::new(structure_cfg()),
            })
            .insert_resource(city())
            .init_resource::<PhysicsStep>()
            .add_systems(Update, apply_building_actions);
        app.world_mut().spawn(GroundCollider);
        app
    }

    fn act(app: &mut App, actions: &[BuildingAction]) {
        for action in actions {
            app.world_mut().write_message(*action);
        }
        app.update();
    }

    fn count<C: Component>(app: &mut App) -> usize {
        let world = app.world_mut();
        world.query::<&C>().iter(world).count()
    }

    #[test]
    fn spawn_clear_and_collapse_own_their_entities() {
        let config: ProvingGroundConfig = shipped("game/proving_ground.ron");
        let mut app = actions_app(config.clone());
        let spawn = BuildingAction::Spawn { focus: Vec2::ZERO };
        act(&mut app, &[spawn]);
        let live = app
            .world()
            .resource::<ProvingBuilding>()
            .live
            .clone()
            .unwrap();
        let (blocks, bonds) = (live.structure.blocks().len(), live.structure.bonds().len());
        assert!(blocks > 0 && bonds > 0);
        assert_eq!(count::<BuildingBlock>(&mut app), blocks);
        assert_eq!(count::<BuildingBond>(&mut app), bonds);
        // Ground bonds weld to the ground collider.
        let ground = app
            .world_mut()
            .query_filtered::<Entity, With<GroundCollider>>()
            .single(app.world())
            .unwrap();
        for (bond, &entity) in live.structure.bonds().iter().zip(&live.bonds) {
            let joint = app.world().get::<FixedJoint>(entity).unwrap();
            assert_eq!(joint.body1 == ground, bond.b == BondEnd::Ground);
        }

        act(&mut app, &[spawn, spawn]);
        assert_eq!(count::<BuildingBlock>(&mut app), blocks, "replace");
        assert_eq!(count::<BuildingBond>(&mut app), bonds, "replace");
        // Welds are spawned unarmed.
        assert_eq!(count::<BreakableJoint>(&mut app), 0);

        act(
            &mut app,
            &[BuildingAction::Collapse, BuildingAction::Collapse],
        );
        let live = app
            .world()
            .resource::<ProvingBuilding>()
            .live
            .clone()
            .unwrap();
        let removed = trigger_columns(&live.structure, config.building.trigger);
        assert_eq!(live.removed, removed);
        let removed_bonds: usize = removed
            .iter()
            .map(|&b| live.structure.neighbours(b).len())
            .sum();
        assert_eq!(count::<BuildingBlock>(&mut app), blocks - removed.len());
        assert_eq!(count::<BuildingBond>(&mut app), bonds - removed_bonds);
        // The collapse arms every remaining weld, force only.
        assert_eq!(live.armed.map(|a| a.reason), Some(ArmReason::Collapse));
        let world = app.world_mut();
        let armed: Vec<(BuildingBond, BreakableJoint)> = world
            .query::<(&BuildingBond, &BreakableJoint)>()
            .iter(world)
            .map(|(b, j)| (*b, *j))
            .collect();
        assert_eq!(armed.len(), bonds - removed_bonds);
        for (bond, joint) in armed {
            let expected = weld_limits(
                &live.structure.bonds()[bond.index as usize],
                config.building.confirm_steps,
            );
            assert_eq!(joint, expected);
            assert_eq!(joint.max_torque, f32::INFINITY);
        }

        act(&mut app, &[BuildingAction::Clear]);
        assert!(app.world().resource::<ProvingBuilding>().live.is_none());
        assert_eq!(count::<BuildingBlock>(&mut app), 0);
        assert_eq!(count::<BuildingBond>(&mut app), 0);
    }

    #[test]
    fn refused_spawn_leaves_the_live_building() {
        let config: ProvingGroundConfig = shipped("game/proving_ground.ron");
        let mut app = actions_app(config);
        act(&mut app, &[BuildingAction::Spawn { focus: Vec2::ZERO }]);
        let before = count::<BuildingBlock>(&mut app);
        let far = app.world().resource::<City>().layout.ground_size;
        act(
            &mut app,
            &[BuildingAction::Spawn {
                focus: Vec2::splat(far),
            }],
        );
        assert_eq!(count::<BuildingBlock>(&mut app), before);
        let mut city_config: ProvingGroundConfig = shipped("game/proving_ground.ron");
        city_config.building.source = BuildingSource::City { index: usize::MAX };
        app.insert_resource(city_config);
        act(&mut app, &[BuildingAction::Spawn { focus: Vec2::ZERO }]);
        assert_eq!(count::<BuildingBlock>(&mut app), before);
    }

    /// Every weld sits at its contact anchor in world space with the building's local X and Y axes
    /// (a local anchor or unrotated axes would only show in the torque readout).
    #[test]
    fn welds_are_at_world_anchors_with_building_axes() {
        let s = tower(2, (2, 2), 30.0);
        let frame = *s.frame();
        let jolt = |v: Vec3| JoltVec3::new(v.x, v.y, v.z);
        for (i, bond) in s.bonds().iter().enumerate() {
            let at = frame.rotation * bond.contact.anchor + frame.translation;
            let want = FixedConstraintSettings::new(
                RVec3::new(at.x as Real, at.y as Real, at.z as Real),
                jolt(frame.rotation * Vec3::X),
                jolt(frame.rotation * Vec3::Y),
            );
            assert_eq!(weld_settings(&frame, bond), want, "bond {i}");
            let a = bond.contact.anchor;
            let local = FixedConstraintSettings::new(
                RVec3::new(a.x as Real, a.y as Real, a.z as Real),
                jolt(Vec3::X),
                jolt(Vec3::Y),
            );
            assert_ne!(
                weld_settings(&frame, bond),
                local,
                "bond {i}: frame not applied"
            );
        }
    }

    /// A `City` source spawns the city's building moved to the spawn point.
    #[test]
    fn city_source_spawns_the_city_building() {
        let mut config: ProvingGroundConfig = shipped("game/proving_ground.ron");
        let center = Vec2::new(config.building.offset.0, config.building.offset.1);
        let (city, cfg) = (city(), structure_cfg());
        let (index, want) = (0..city.layout.buildings.len())
            .find_map(|index| {
                config.building.source = BuildingSource::City { index };
                let b = source_building(&config.building, Some(&city), &cfg, center).ok()?;
                let s = structure::generate(&b, &cfg).ok()?;
                check_structure(&s).ok()?;
                Some((index, s))
            })
            .expect("GATE BROKEN: no city building fits the building budget");
        let mut app = actions_app(config);
        act(&mut app, &[BuildingAction::Spawn { focus: Vec2::ZERO }]);
        let live = app.world().resource::<ProvingBuilding>().live.clone();
        let live = live.unwrap_or_else(|| panic!("city building {index} refused"));
        assert_eq!(
            live.structure.blocks(),
            want.blocks(),
            "city building {index}"
        );
        assert_eq!(live.structure.frame(), want.frame());
        assert_eq!(count::<BuildingBlock>(&mut app), want.blocks().len());
        assert_eq!(count::<BuildingBond>(&mut app), want.bonds().len());
    }
}
