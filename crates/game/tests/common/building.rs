//! Harness of the breakable-building probes and gates: corpus members, a scene that spawns the
//! proving-ground building through `BuildingAction` and steps it one update at a time, native
//! block states, drained plugin messages, the box-cap pile, the gates' law collector and the
//! independent trigger reference.

use super::{clone_setup, physics_app_with, settle_one, steps};
use bevy::ecs::message::MessageCursor;
use bevy::ecs::system::RunSystemOnce;
use bevy::prelude::*;
use game::config::GameSetup;
use game::proving_ground::building::{
    BrokenBond, BuildingAction, BuildingBond, LiveBuilding, ProvingBuilding,
};
use game::proving_ground::config::{BuildingSource, CollapseTrigger, WeldSolver};
use game::proving_ground::{ProvingBox, ProvingGroundAction, ProvingGroundConfig};
use oxijolt_bevy::{
    BreakableJoint, BreakableJointRejected, JointBroken, JointCreationFailed, JointOrphaned,
    JoltDiagnostics, JoltEntities, JoltWorld,
};
use std::collections::BTreeSet;
use std::sync::Arc;
use structure::{BlockKind, BondEnd, StructureConfig};

/// One building of a corpus. `tower: None` is the shipped `building.source`.
#[derive(Clone, Copy, Debug)]
pub struct Member {
    pub name: &'static str,
    /// `(floors, (bays_x, bays_z), axis_deg)`; the floor height is the shipped tower's.
    pub tower: Option<(u32, (u32, u32), f32)>,
    /// `false` removes the facade from the structure config (the spike geometry).
    pub facade: bool,
}

const fn tower(name: &'static str, floors: u32, bays: (u32, u32), axis_deg: f32) -> Member {
    Member {
        name,
        tower: Some((floors, bays, axis_deg)),
        facade: true,
    }
}

/// The shipped building.
pub const SHIPPED: Member = Member {
    name: "shipped",
    tower: None,
    facade: true,
};

/// The destruction spike's geometry: 10 floors of 4x4 columns at 4 m, no facade.
pub const SPIKE: Member = Member {
    name: "spike_10x3x3_no_facade",
    tower: Some((10, (3, 3), 0.0)),
    facade: false,
};

/// Intact corpus (plan step 9).
pub const INTACT_CORPUS: [Member; 9] = [
    tower("t1x1x1", 1, (1, 1), 0.0),
    tower("t3x2x2", 3, (2, 2), 0.0),
    tower("t5x3x3", 5, (3, 3), 0.0),
    tower("t10x1x1", 10, (1, 1), 0.0),
    tower("t10x1x3", 10, (1, 3), 0.0),
    tower("t10x3x3", 10, (3, 3), 0.0),
    tower("t10x3x3_axis30", 10, (3, 3), 30.0),
    SHIPPED,
    SPIKE,
];

/// Collapse corpus (plan step 9).
pub const COLLAPSE_CORPUS: [Member; 6] = [
    tower("t3x2x2", 3, (2, 2), 0.0),
    tower("t5x3x3", 5, (3, 3), 0.0),
    tower("t10x1x3", 10, (1, 3), 0.0),
    tower("t10x3x3", 10, (3, 3), 0.0),
    tower("t10x3x3_axis30", 10, (3, 3), 30.0),
    SHIPPED,
];

/// The shipped setup with `member` as the building source (and without facade when asked).
pub fn member_setup(base: &GameSetup, member: Member) -> GameSetup {
    let mut setup = clone_setup(base);
    if let Some((floors, bays, axis_deg)) = member.tower {
        let floor_height = match base.proving_ground.building.source {
            BuildingSource::Tower { floor_height, .. } => floor_height,
            BuildingSource::City { .. } => panic!("GATE BROKEN: the corpus needs a shipped Tower"),
        };
        setup.proving_ground.building.source = BuildingSource::Tower {
            floors,
            bays,
            floor_height,
            axis_deg,
        };
    }
    if !member.facade {
        let mut structure: StructureConfig = (*base.structure).clone();
        structure.facade = None;
        setup.structure = Arc::new(structure);
    }
    setup
}

/// A solver variant of the probes.
#[derive(Clone, Copy, Debug)]
pub struct SolverVariant {
    pub name: &'static str,
    pub weld: Option<WeldSolver>,
    /// `None` keeps the shipped `physics.substeps`.
    pub substeps: Option<u32>,
}

impl SolverVariant {
    pub fn apply(&self, setup: &mut GameSetup) {
        setup.proving_ground.building.solver = self.weld;
        if let Some(substeps) = self.substeps {
            setup.physics.substeps = substeps;
        }
    }
}

/// Native state of one block body.
#[derive(Clone, Copy, Debug)]
pub struct Native {
    pub position: Vec3,
    pub rotation: Quat,
    pub linear: Vec3,
    pub angular: Vec3,
    pub active: bool,
    pub mass: Option<f32>,
    pub friction: f32,
}

/// The spawned building, stepped one update at a time, with the plugin messages drained after
/// every update.
pub struct BuildingScene {
    pub app: App,
    pub k: u32,
    /// `PhysicsStep` after the update whose `Prepare` created the building (its first step).
    pub created_step: u64,
    rejected: MessageCursor<BreakableJointRejected>,
    creation_failed: MessageCursor<JointCreationFailed>,
    orphaned: MessageCursor<JointOrphaned>,
    broken: MessageCursor<JointBroken>,
    pub rejected_count: usize,
    pub creation_failed_count: usize,
    pub orphaned_count: usize,
    /// The plugin's `JointBroken` of the live building's bonds, in message order: the reference
    /// the building's own break record (`live.broken`) is checked against. Restarts when the live
    /// building is replaced or cleared, as the record does.
    pub plugin_breaks: Vec<BrokenBond>,
    /// The bond entities of the building `plugin_breaks` describes.
    plugin_bonds: Vec<Entity>,
    /// Every weld limit is set to infinity after each update, so an armed weld never breaks
    /// (`k == 1`: arming happens after the update's fixed ticks, before the next `Prepare`).
    pub unbreakable: bool,
}

impl BuildingScene {
    /// The warmed-up game App with `setup`, the building spawned at the stand-in start (plus
    /// `building.offset`) and created natively.
    pub fn spawn(setup: GameSetup, k: u32) -> Self {
        Self::spawn_with(setup, k, |_| {})
    }

    /// `spawn`, with `edit` applied to the world between the spawn and the update that creates
    /// the building natively (input sabotage before `Prepare`).
    pub fn spawn_with(setup: GameSetup, k: u32, edit: impl FnOnce(&mut World)) -> Self {
        let mut scene = Self::empty(setup, k);
        scene.spawn_building_with(edit);
        scene
    }

    /// The warmed-up game App with `setup` and no building.
    pub fn empty(setup: GameSetup, k: u32) -> Self {
        let app = physics_app_with(setup, k);
        let world = app.world();
        let rejected = world
            .resource::<Messages<BreakableJointRejected>>()
            .get_cursor();
        let creation_failed = world
            .resource::<Messages<JointCreationFailed>>()
            .get_cursor();
        let orphaned = world.resource::<Messages<JointOrphaned>>().get_cursor();
        let broken = world.resource::<Messages<JointBroken>>().get_cursor();
        Self {
            app,
            k,
            created_step: 0,
            rejected,
            creation_failed,
            orphaned,
            broken,
            rejected_count: 0,
            creation_failed_count: 0,
            orphaned_count: 0,
            plugin_breaks: Vec::new(),
            plugin_bonds: Vec::new(),
            unbreakable: false,
        }
    }

    /// Spawns the building at the stand-in start and runs the update that creates it.
    pub fn spawn_building(&mut self) {
        self.spawn_building_with(|_| {});
    }

    /// `spawn_building` with `edit` applied before the creating update.
    pub fn spawn_building_with(&mut self, edit: impl FnOnce(&mut World)) {
        let (sx, sz) = self
            .app
            .world()
            .resource::<ProvingGroundConfig>()
            .stand_in
            .start;
        self.act(BuildingAction::Spawn {
            focus: Vec2::new(sx, sz),
        });
        assert!(
            self.app
                .world()
                .resource::<ProvingBuilding>()
                .live
                .is_some(),
            "GATE BROKEN: the building spawn was refused"
        );
        edit(self.app.world_mut());
        self.update();
        self.created_step = steps(&self.app);
    }

    /// Writes `action` and runs one update (the action applies after this update's fixed ticks).
    pub fn act(&mut self, action: BuildingAction) {
        self.app.world_mut().write_message(action);
        self.update();
    }

    /// One update (`k` steps), then the messages are drained.
    pub fn update(&mut self) {
        settle_one(&mut self.app, self.k);
        self.after_update();
    }

    /// One update under `PhysicsPaused(true)`: no step runs, `Prepare` does; then the messages
    /// are drained.
    pub fn update_paused(&mut self) {
        let before = steps(&self.app);
        self.app.update();
        assert_eq!(
            steps(&self.app),
            before,
            "GATE BROKEN: a paused update stepped"
        );
        self.after_update();
    }

    fn after_update(&mut self) {
        if self.unbreakable {
            assert_eq!(
                self.k, 1,
                "GATE BROKEN: unbreakable scenes step one tick per update"
            );
            let world = self.app.world_mut();
            for mut joint in world
                .query_filtered::<&mut BreakableJoint, With<BuildingBond>>()
                .iter_mut(world)
            {
                if joint.max_force != f32::INFINITY || joint.max_torque != f32::INFINITY {
                    joint.max_force = f32::INFINITY;
                    joint.max_torque = f32::INFINITY;
                }
            }
        }
        let world = self.app.world();
        self.rejected_count += self
            .rejected
            .read(world.resource::<Messages<BreakableJointRejected>>())
            .count();
        self.creation_failed_count += self
            .creation_failed
            .read(world.resource::<Messages<JointCreationFailed>>())
            .count();
        self.orphaned_count += self
            .orphaned
            .read(world.resource::<Messages<JointOrphaned>>())
            .count();
        let bonds = world
            .resource::<ProvingBuilding>()
            .live
            .as_ref()
            .map_or(&[][..], |live| &live.bonds);
        if bonds != self.plugin_bonds {
            self.plugin_bonds = bonds.to_vec();
            self.plugin_breaks.clear();
        }
        for message in self.broken.read(world.resource::<Messages<JointBroken>>()) {
            let Some(bond) = bonds.iter().position(|&e| e == message.joint) else {
                continue;
            };
            self.plugin_breaks.push(BrokenBond {
                step: message.step,
                bond: bond as u32,
                force: message.force,
                torque: message.torque,
            });
        }
    }

    /// `Some` when the live building's break record differs from the plugin's `JointBroken` of
    /// its bonds (`plugin_breaks`).
    pub fn break_record_mismatch(&self) -> Option<String> {
        let (record, plugin) = (&self.live().broken, &self.plugin_breaks);
        if record == plugin {
            return None;
        }
        let i = record
            .iter()
            .zip(plugin)
            .take_while(|(a, b)| a == b)
            .count();
        Some(format!(
            "break record {} != {} JointBroken of building bonds, first difference at {i}: \
             {:?} / {:?}",
            record.len(),
            plugin.len(),
            record.get(i),
            plugin.get(i)
        ))
    }

    /// Steps the bodies have taken since their creation (1 right after it).
    pub fn stepped(&self) -> u64 {
        steps(&self.app) + 1 - self.created_step
    }

    pub fn steps(&self) -> u64 {
        steps(&self.app)
    }

    pub fn live(&self) -> &LiveBuilding {
        self.app
            .world()
            .resource::<ProvingBuilding>()
            .live
            .as_ref()
            .expect("GATE BROKEN: no live building")
    }

    pub fn diagnostics(&self) -> &JoltDiagnostics {
        self.app.world().resource::<JoltDiagnostics>()
    }

    /// Native state of every block in block order; `None` for a block without a native body.
    pub fn natives(&mut self) -> Vec<Option<Native>> {
        let blocks = self.live().blocks.clone();
        self.app
            .world_mut()
            .run_system_once(move |bodies: JoltEntities, jolt: Res<JoltWorld>| {
                blocks
                    .iter()
                    .map(|&entity| {
                        let body = jolt.body(bodies.body_of(entity)?).ok()?;
                        let p = body.position();
                        let q = body.rotation();
                        let v = body.linear_velocity();
                        let w = body.angular_velocity();
                        Some(Native {
                            position: Vec3::new(p.x, p.y, p.z),
                            rotation: Quat::from_xyzw(q.x, q.y, q.z, q.w),
                            linear: Vec3::new(v.x, v.y, v.z),
                            angular: Vec3::new(w.x, w.y, w.z),
                            active: body.is_active(),
                            mass: body.mass(),
                            friction: body.friction(),
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .expect("GATE BROKEN: JoltEntities or JoltWorld not available")
    }

    /// Writes `Collapse` and runs one update; returns the step whose `Prepare` removes the
    /// trigger's columns (the next update's first step).
    pub fn trigger(&mut self) -> u64 {
        self.act(BuildingAction::Collapse);
        steps(&self.app) + 1
    }
}

/// Design pose of block `i`: world center and rotation of the structure frame.
pub fn design_pose(live: &LiveBuilding, i: usize) -> (Vec3, Quat) {
    let frame = live.structure.frame();
    let block = &live.structure.blocks()[i];
    (frame.to_world(block.center), frame.rotation)
}

/// Lowest point of a box of `half` extents at `position`/`rotation`.
pub fn lowest_corner_y(position: Vec3, rotation: Quat, half: Vec3) -> f32 {
    let m = Mat3::from_quat(rotation);
    let reach = m.row(1).abs().dot(half);
    position.y - reach
}

/// Blocks of the top slab level (the roof slabs), in block order.
pub fn roof_slabs(live: &LiveBuilding) -> Vec<usize> {
    let blocks = live.structure.blocks();
    let top = blocks
        .iter()
        .filter(|b| b.kind == BlockKind::Slab)
        .map(|b| b.level)
        .max()
        .expect("GATE BROKEN: a building without slabs");
    (0..blocks.len())
        .filter(|&i| blocks[i].kind == BlockKind::Slab && blocks[i].level == top)
        .collect()
}

/// Blocks connected to a removed block through block-block bonds (ground bonds excluded), minus
/// the removed blocks, in block order.
pub fn wake_set(live: &LiveBuilding, removed: &[u32]) -> Vec<usize> {
    let s = &live.structure;
    let removed: BTreeSet<u32> = removed.iter().copied().collect();
    let mut seen: BTreeSet<u32> = removed.clone();
    let mut stack: Vec<u32> = removed.iter().copied().collect();
    while let Some(block) = stack.pop() {
        for &(end, _) in s.neighbours(block) {
            if let BondEnd::Block(other) = end
                && seen.insert(other)
            {
                stack.push(other);
            }
        }
    }
    seen.difference(&removed).map(|&b| b as usize).collect()
}

/// Mass-weighted center height of the blocks not in `removed`.
pub fn centroid_y(live: &LiveBuilding, natives: &[Option<Native>], removed: &[u32]) -> f32 {
    let (mut m, mut my) = (0.0f64, 0.0f64);
    for (i, (block, native)) in live.structure.blocks().iter().zip(natives).enumerate() {
        if removed.contains(&(i as u32)) {
            continue;
        }
        let n = native.expect("GATE BROKEN: a remaining block without a native body");
        m += f64::from(block.mass);
        my += f64::from(block.mass) * f64::from(n.position.y);
    }
    (my / m) as f32
}

/// Runs until every block sleeps (or `cap` steps after creation), then to the next step that is
/// a multiple of 4; returns the stepped count at which the building first slept.
pub fn wait_asleep(scene: &mut BuildingScene, cap: u64) -> Option<u64> {
    let mut asleep = None;
    loop {
        let natives = scene.natives();
        if natives.iter().all(|n| n.is_some_and(|n| !n.active)) {
            asleep = Some(scene.stepped());
            break;
        }
        if scene.stepped() >= cap {
            break;
        }
        scene.update();
    }
    while !scene.steps().is_multiple_of(4) {
        scene.update();
    }
    asleep
}

/// Where the box-cap pile goes: beside the building's local x-min side (where `GroundLines`
/// removes columns), one batch grid half plus 2 m away, so falling debris lands on it.
pub fn pile_center(setup: &GameSetup, live: &LiveBuilding) -> Vec2 {
    let pg = &setup.proving_ground;
    let side = (pg.boxes.count as f32).sqrt().ceil();
    let half_grid = (side - 1.0) / 2.0 * pg.boxes.spacing;
    let x_min = live
        .structure
        .blocks()
        .iter()
        .map(|b| b.center.x - b.half_extents.x)
        .fold(f32::INFINITY, f32::min);
    let local = Vec3::new(x_min - half_grid - 2.0, 0.0, 0.0);
    live.structure.frame().to_world(local).xz()
}

/// Fastest box speed, m/s.
pub fn fastest_box(scene: &mut BuildingScene) -> f32 {
    let world = scene.app.world_mut();
    world
        .query_filtered::<&oxijolt_bevy::LinearVelocity, With<ProvingBox>>()
        .iter(world)
        .map(|v| v.0.length())
        .fold(0.0f32, f32::max)
}

/// Box-cap pile of the half-capacity gate: 32 batches of 64 (`max_boxes`), rest window 40 s and
/// rest speed 0.05 m/s (the box gate's).
pub const PILE_BATCHES: u32 = 32;
pub const PILE_REST_SECONDS: f32 = 40.0;
pub const REST_SPEED: f32 = 0.05;

/// Builds the box-cap pile beside the building and runs until it rests (or the rest window ends).
pub fn build_pile(scene: &mut BuildingScene, base: &GameSetup) {
    let center = pile_center(base, scene.live());
    let height = base.proving_ground.boxes.height;
    let g = -base.physics.gravity.1;
    let interval = ((2.0 * height / g).sqrt() * 64.0).ceil() as u32;
    for _ in 0..PILE_BATCHES {
        scene
            .app
            .world_mut()
            .write_message(ProvingGroundAction::Spawn {
                center,
                count: None,
            });
        for _ in 0..interval {
            scene.update();
        }
    }
    let mut rest = 0u32;
    while fastest_box(scene) >= REST_SPEED && (rest as f32 / 64.0) < PILE_REST_SECONDS {
        scene.update();
        rest += 1;
    }
}

/// Laws collected by a gate; `Err` lists every violated one.
#[derive(Default)]
pub struct Laws(Vec<String>);

impl Laws {
    pub fn check(&mut self, ok: bool, law: impl FnOnce() -> String) {
        if !ok {
            self.0.push(law());
        }
    }
    pub fn result<T>(self, report: T) -> Result<T, String> {
        if self.0.is_empty() {
            Ok(report)
        } else {
            Err(self.0.join("\n"))
        }
    }
}

/// Independent reference of the trigger's columns: ground-floor columns whose local x lies on one
/// of the `n` smallest column lines (`CornerColumn`: the one of smallest local (x, z)).
pub fn expected_trigger(live: &LiveBuilding, t: CollapseTrigger) -> Vec<u32> {
    let blocks = live.structure.blocks();
    let columns: Vec<u32> = (0..blocks.len() as u32)
        .filter(|&i| blocks[i as usize].kind == BlockKind::Column && blocks[i as usize].level == 0)
        .collect();
    let x = |i: u32| blocks[i as usize].center.x;
    match t {
        CollapseTrigger::CornerColumn => {
            let z = |i: u32| blocks[i as usize].center.z;
            let min = columns
                .iter()
                .copied()
                .min_by(|&a, &b| x(a).total_cmp(&x(b)).then(z(a).total_cmp(&z(b))))
                .expect("GATE BROKEN: no ground-floor column");
            vec![min]
        }
        CollapseTrigger::GroundLines(n) => {
            let mut lines: Vec<f32> = columns.iter().map(|&i| x(i)).collect();
            lines.sort_by(f32::total_cmp);
            lines.dedup_by(|a, b| (*a - *b).abs() < 1e-3);
            let last = lines[(n as usize).min(lines.len()) - 1];
            columns
                .into_iter()
                .filter(|&i| x(i) <= last + 1e-3)
                .collect()
        }
    }
}
