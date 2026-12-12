//! K1 (TASK-026): a pushed sever zone does not hold the island above it. A tower is severed at
//! level 15 on its axis (radius = reach + 0.5 m, shipped push 3000 along +X, shipped impact
//! values); the scene samples every fixed tick from the arming of the sever zone. The impact watch
//! runs too: I3 (the `Impact` entries equal the watch's own selection) and R1 (live count, caps,
//! rates on every tick) are laws of every member.

use crate::common::building::Laws;
use crate::common::model_c::{
    add_diagnostics, damage, hit, idle, log, open_app, run_until, spawn_tower,
};
use crate::common::{c_setup, steps};
use crate::model_c_gates::impact::{add_impact_watch, check_caps, check_impact_record};
use crate::model_c_gates::island::{axis_point, reach};
use crate::model_c_gates::lifetime::{
    add_kill_witness, check_bookkeeping, check_orphans, check_state,
};
use crate::model_c_gates::{COMPLETE_LAW, QUIET_LAW};
use bevy::prelude::*;
use game::destruction::{
    BlockHome, BuildingDamage, DestructionSystems, IslandBlock, IslandRoot, LogEntry, ZoneBlock,
};
use game::proving_ground::GroundCollider;
use game::proving_ground::building::weld_settings;
use oxijolt_bevy::{
    CollisionEventsEnabled, CollisionStart, ExternalForce, FixedJoint, JoltDiagnostics,
    JoltEntities, JoltWorld, Mass, PhysicsStep, PhysicsSystems,
};
use std::sync::Arc;
use structure::Structure;

pub const RELEASE_LAW: &str = "pushed zone holds no island";
pub const KICK_LAW: &str = "island not kicked";
pub const LANDING_LAW: &str = "top lands on the remainder";
pub const CASCADE_LAW: &str = "impact takes blocks below the cut";

/// A perturbation of the K1 / C1 scene.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KickSabotage {
    None,
    /// A plain `FixedJoint` re-ties the two bodies of every released bond in its tick.
    KeepWelds,
    /// Every island body loses `CollisionEventsEnabled` every tick.
    MuteIslands,
    /// `CompoundBlock` removed from every child of the tower before the sever (I3).
    StripBlocks,
}

/// The cut level of every member.
pub const CUT: u32 = 15;
/// Steps after arming over which the island's horizontal velocity change is read (the push lasts
/// `hit.push_steps` = 8; the kick probe saw every weld and contact kick end by step 16).
pub const KICK_STEPS: u64 = 24;
/// Largest share of the pre-rule horizontal kick (`reference_kick`) the island may keep.
pub const KICK_SHARE: f32 = 0.35;
/// Largest x/z distance of the top part's block centroid from the cut axis at its first contact
/// with the remainder, in footprint radii (`reach`): t30x1x1 1.0, t40x1x1 0.77, t30x2x2 2.08
/// measured; with the welds kept the tops never touch the remainder.
pub const LANDING_REACHES: f32 = 2.5;
/// Watch after arming: 10 s at 64 Hz (every top part of the corpus has landed by step 480).
pub const WATCH_STEPS: u64 = 640;
const CAP: u64 = 4096;

/// One corpus member: a name, its structure, the island's horizontal velocity change over
/// `KICK_STEPS` with the welds kept (m/s, TASK-026 `scratch/s4c-kick-shipped.log`), and whether
/// its top lands on the remainder (the landing law applies).
pub struct Member {
    pub name: String,
    pub structure: Arc<Structure>,
    pub reference_kick: f32,
    pub lands: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub step: u64,
    /// Heaviest island: entity, mass, velocity, block centroid.
    pub island: Option<(Entity, f32, Vec3, Vec3)>,
    /// World `FixedJoint`s between a pushed zone body and an island body.
    pub holding: usize,
}

#[derive(Resource, Default)]
struct Watch {
    samples: Vec<Sample>,
    starts: Vec<CollisionStart>,
    sabotage: Option<KickSabotage>,
    released_seen: usize,
}

#[allow(clippy::too_many_arguments)]
fn sample(
    mut watch: ResMut<Watch>,
    step: Res<PhysicsStep>,
    mut starts: MessageReader<CollisionStart>,
    bodies: JoltEntities,
    jolt: Res<JoltWorld>,
    islands: Query<(Entity, &Mass, &Transform), With<IslandRoot>>,
    blocks: Query<(&ChildOf, &Transform), With<IslandBlock>>,
    joints: Query<&FixedJoint>,
    pushed: Query<&ExternalForce, With<ZoneBlock>>,
) {
    watch.starts.extend(starts.read().cloned());
    let island = islands
        .iter()
        .max_by(|a, b| a.1.0.total_cmp(&b.1.0))
        .and_then(|(e, m, t)| {
            let v = bodies
                .body_of(e)
                .and_then(|id| jolt.body(id).ok())?
                .linear_velocity();
            let (sum, n) = blocks
                .iter()
                .filter(|(c, _)| c.parent() == e)
                .fold((Vec3::ZERO, 0u32), |(s, n), (_, l)| {
                    (s + t.transform_point(l.translation), n + 1)
                });
            Some((e, m.0, Vec3::new(v.x, v.y, v.z), sum / n.max(1) as f32))
        });
    let is_pushed = |e: Entity| pushed.get(e).is_ok_and(|f| f.0 != Vec3::ZERO);
    let holding = joints
        .iter()
        .filter(|j| {
            (is_pushed(j.body1) && islands.contains(j.body2))
                || (is_pushed(j.body2) && islands.contains(j.body1))
        })
        .count();
    watch.samples.push(Sample {
        step: step.get(),
        island,
        holding,
    });
}

/// Sabotage hook: a plain `FixedJoint` (no break limit) re-ties the two bodies of every
/// `Released` bond, in the tick of the release.
fn reweld_released(
    mut watch: ResMut<Watch>,
    log: Res<game::destruction::DestructionLog>,
    roots: Query<(
        Entity,
        &BuildingDamage,
        &game::destruction::DestructibleStructure,
    )>,
    ground: Query<Entity, With<GroundCollider>>,
    mut commands: Commands,
) {
    let from = std::mem::replace(&mut watch.released_seen, log.0.len());
    if watch.sabotage != Some(KickSabotage::KeepWelds) {
        return;
    }
    let ground = ground.iter().next();
    for entry in &log.0[from..] {
        let LogEntry::Released { bond, .. } = *entry else {
            continue;
        };
        for (root, d, s) in &roots {
            let s = &s.structure;
            if let Some((a, b)) = d.weld_ends(s, bond, root, ground) {
                let settings = weld_settings(s.frame(), &s.bonds()[bond as usize]);
                commands.spawn(FixedJoint::new(a, b, settings));
            }
        }
    }
}

/// Sabotage hook: islands stop reporting contacts.
fn mute_islands(
    watch: Res<Watch>,
    islands: Query<Entity, (With<IslandRoot>, With<CollisionEventsEnabled>)>,
    mut commands: Commands,
) {
    if watch.sabotage == Some(KickSabotage::MuteIslands) {
        for e in &islands {
            commands.entity(e).remove::<CollisionEventsEnabled>();
        }
    }
}

/// What K1 saw on one member.
#[derive(Debug)]
pub struct KickReport {
    pub name: String,
    pub released: usize,
    pub kick: f32,
    pub reference_kick: f32,
    pub first_remainder: Option<u64>,
    pub first_ground: Option<u64>,
    pub landing_offset: Option<f32>,
    pub impacts: usize,
    /// Levels below the cut that lost a static block, and the lowest.
    pub floors_down: Vec<u32>,
    /// Blocks below the cut woken by zones that followed an impact.
    pub impact_woken: usize,
}

/// Runs K1 on `member`; `keep_welds` is the sabotage.
pub fn kick_scene(member: &Member, sabotage: KickSabotage) -> Result<KickReport, String> {
    let s = &member.structure;
    let mut setup = c_setup();
    setup.destruction.hit.radius = reach(s) + 0.5;
    let mut app = open_app(setup, 1);
    add_diagnostics(&mut app);
    add_kill_witness(&mut app);
    add_impact_watch(&mut app);
    app.insert_resource(Watch {
        sabotage: Some(sabotage),
        ..default()
    })
    .add_systems(
        FixedPostUpdate,
        (
            sample
                .after(PhysicsSystems::Breakables)
                .before(DestructionSystems::Impacts),
            reweld_released.after(DestructionSystems::Advance),
            mute_islands.after(DestructionSystems::Advance),
        ),
    );
    let root = spawn_tower(&mut app, Arc::clone(s), 0);
    if sabotage == KickSabotage::StripBlocks {
        let children = app
            .world()
            .get::<game::destruction::CompoundBlocks>(root)
            .expect("GATE BROKEN: no CompoundBlocks")
            .0
            .clone();
        for c in children {
            app.world_mut()
                .entity_mut(c)
                .remove::<game::destruction::CompoundBlock>();
        }
    }
    let axis = axis_point(s, CUT);
    hit(&mut app, axis, Vec3::X);
    assert!(
        run_until(&mut app, CAP, |a| damage(a, root)
            .and_then(|d| d.zones.first())
            .is_some_and(|z| z.armed_at.is_some())),
        "GATE BROKEN: {}: the sever zone did not arm",
        member.name
    );
    let armed = steps(&app);
    while steps(&app) < armed + WATCH_STEPS {
        app.update();
    }
    // The end laws read a quiet moment: every op done and no body or joint pending creation.
    let settled = |app: &mut App| {
        idle(app, &[root])
            && oxijolt_bevy::ownership_report(app.world_mut()).is_some_and(|r| r.is_settled())
    };
    let mut tries = 0;
    while !settled(&mut app) {
        assert!(
            tries < 256,
            "GATE BROKEN: {}: never quiet after the watch",
            member.name
        );
        app.update();
        tries += 1;
    }
    let ground = {
        let world = app.world_mut();
        world
            .query_filtered::<Entity, With<GroundCollider>>()
            .iter(world)
            .next()
    };
    let mut laws = Laws::default();
    let w = app.world().resource::<Watch>();
    let heavy = w
        .samples
        .iter()
        .filter_map(|x| x.island)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|i| i.0);
    assert!(heavy.is_some(), "GATE BROKEN: {}: no island", member.name);
    let at = |step: u64| {
        w.samples
            .iter()
            .find(|x| x.step == step)
            .and_then(|x| x.island)
            .filter(|i| Some(i.0) == heavy)
    };
    let (before, after) = (at(armed), at(armed + KICK_STEPS));
    assert!(
        before.is_some() && after.is_some(),
        "GATE BROKEN: {}: the island is not sampled over the push window",
        member.name
    );
    let kick = (after.unwrap().2 - before.unwrap().2).xz().length();
    let holding: Vec<u64> = w
        .samples
        .iter()
        .filter(|x| x.step >= armed && x.holding > 0)
        .map(|x| x.step)
        .collect();
    laws.check(holding.is_empty(), || {
        format!(
            "{RELEASE_LAW}: a joint ties a pushed zone body to an island at steps {:?}",
            &holding[..holding.len().min(8)]
        )
    });
    laws.check(kick <= KICK_SHARE * member.reference_kick, || {
        format!(
            "{KICK_LAW}: horizontal velocity change {kick:.2} m/s over {KICK_STEPS} steps, law {KICK_SHARE} x {:.2}",
            member.reference_kick
        )
    });
    let first = |other: &dyn Fn(Entity) -> bool| {
        w.starts
            .iter()
            .filter(|st| {
                (Some(st.entity1) == heavy && other(st.entity2))
                    || (Some(st.entity2) == heavy && other(st.entity1))
            })
            .map(|st| st.step)
            .min()
    };
    let first_remainder = first(&|e| e == root);
    let first_ground = first(&|e| Some(e) == ground);
    let landing_offset = first_remainder
        .and_then(at)
        .map(|i| i.3.xz().distance(axis.xz()));
    if member.lands {
        let before_ground = match (first_remainder, first_ground) {
            (Some(r), Some(g)) => r < g,
            (Some(_), None) => true,
            _ => false,
        };
        laws.check(
            before_ground && landing_offset.is_some_and(|d| d <= LANDING_REACHES * reach(s)),
            || {
                format!(
                    "{LANDING_LAW}: first remainder contact {first_remainder:?}, first ground contact \
                     {first_ground:?}, centroid offset {landing_offset:?} m, law {LANDING_REACHES} x {:.2}",
                    reach(s)
                )
            },
        );
    }
    // C1: a block below the cut, static at the sever, left the compound through a wake that
    // followed an `Impact` entry naming a block no earlier entry had taken out.
    let entries = log(&app).to_vec();
    let below = |b: &u32| s.blocks()[*b as usize].level < CUT;
    let mut taken: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
    let (mut impacts, mut bad_impacts, mut impact_woken, mut after_impact) = (0, 0, 0, false);
    for e in &entries {
        match e {
            LogEntry::Impact { block, .. } => {
                impacts += 1;
                if taken.contains(block) {
                    bad_impacts += 1;
                }
                after_impact = true;
            }
            LogEntry::Wake { blocks, .. } => {
                if after_impact {
                    impact_woken += blocks
                        .iter()
                        .filter(|b| below(b) && !taken.contains(b))
                        .count();
                }
                taken.extend(blocks.iter().copied());
            }
            LogEntry::Island { blocks, .. }
            | LogEntry::Rubble { blocks, .. }
            | LogEntry::Killed { blocks, .. } => {
                taken.extend(blocks.iter().copied());
            }
            _ => {}
        }
    }
    if member.lands {
        laws.check(impact_woken > 0 && bad_impacts == 0, || {
            format!(
                "{CASCADE_LAW}: {impacts} impacts ({bad_impacts} on blocks already out), {impact_woken} blocks below the cut woken after an impact"
            )
        });
    }
    let released = log(&app)
        .iter()
        .filter(|e| matches!(e, LogEntry::Released { .. }))
        .count();
    let d = damage(&app, root).expect("GATE BROKEN: no damage");
    let still_intact: Vec<u32> = log(&app)
        .iter()
        .filter_map(|e| match e {
            LogEntry::Released { bond, .. }
                if d.state.intact(*bond) || d.welds.contains_key(bond) =>
            {
                Some(*bond)
            }
            _ => None,
        })
        .collect();
    laws.check(still_intact.is_empty(), || {
        format!("{RELEASE_LAW}: released bonds still intact or welded: {still_intact:?}")
    });
    laws.check(released > 0, || {
        format!("{RELEASE_LAW}: no Released entry (the sever zone held no island weld)")
    });
    let mut floors_down: Vec<u32> = (0..s.blocks().len())
        .filter(|&i| d.home[i] != BlockHome::Static && below(&(i as u32)))
        .map(|i| s.blocks()[i].level)
        .collect();
    floors_down.sort_unstable();
    floors_down.dedup();
    let sets = check_bookkeeping(&mut app, root, s, &mut laws);
    check_state(&app, root, s, &sets, &mut laws);
    check_orphans(&mut app, &mut laws);
    check_impact_record(&app, &mut laws);
    check_caps(&app, &mut laws);
    let quiet = crate::common::model_c::failures(&app);
    laws.check(quiet.is_empty(), || format!("{QUIET_LAW}: {quiet:?}"));
    let incomplete = app.world().resource::<JoltDiagnostics>().incomplete_steps();
    laws.check(incomplete == 0, || {
        format!("{COMPLETE_LAW}: {incomplete} incomplete steps")
    });
    laws.result(KickReport {
        name: member.name.clone(),
        released,
        kick,
        reference_kick: member.reference_kick,
        first_remainder: first_remainder.map(|t| t - armed),
        first_ground: first_ground.map(|t| t - armed),
        landing_offset,
        impacts,
        floors_down,
        impact_woken,
    })
}

/// The K1 corpus: three synthetic towers and the seed-42 city towers 541, 626, 759, 622 (spawned
/// alone). Reference kicks with the welds kept, m/s (Δp_x / m over the window, kick probe).
pub fn corpus() -> Vec<Member> {
    use crate::common::model_c::tower;
    use crate::model_c_gates::scenes::SITE;
    let setup = c_setup();
    let mut out = vec![
        Member {
            name: "t30x1x1".into(),
            structure: tower(&setup, 30, (1, 1), SITE),
            reference_kick: 8.03,
            lands: true,
        },
        Member {
            name: "t30x2x2".into(),
            structure: tower(&setup, 30, (2, 2), SITE),
            reference_kick: 12.51,
            lands: true,
        },
        Member {
            name: "t40x1x1".into(),
            structure: tower(&setup, 40, (1, 1), SITE),
            reference_kick: 5.24,
            lands: true,
        },
    ];
    let (_, structures) = crate::common::oracle(&setup);
    for (i, reference_kick) in [(541usize, 95.9), (626, 249.4), (759, 185.6), (622, 180.8)] {
        out.push(Member {
            name: format!("city{i}"),
            structure: Arc::new(structures[i].clone()),
            reference_kick,
            lands: false,
        });
    }
    out
}
