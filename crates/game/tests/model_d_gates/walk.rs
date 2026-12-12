//! The piece walk's constructed member (`fragments::apply_piece_lifetime`, "Visits"; the audit
//! `stress::walk_audit` compares it with the full walk at every building tick). A t3x1x1 tower at
//! `SITE` loses both level-0 column rows under a live zone (a bare `KeepDebrisLive` entity, no
//! body, so it pushes nothing) of 3 m radius around the tower axis:
//! 1. a piece falls asleep inside the zone and has not rested when the zone moves 200 m away (its
//!    `slow` record is written at the next visit outside the zone);
//! 2. 32 ticks later that piece is woken slowly (0.2 m/s, under `fragment.evict_speed`);
//! 3. the zone comes back onto the settled pieces (the budget's candidates must leave them out);
//! 4. a settled piece outside the zone is woken and loses its `RigidBody` (no body, as a piece
//!    oxijolt refused).
//!
//! Each phase runs 64 ticks.

use super::SITE;
use crate::common::clone_setup;
use crate::common::model_c::{spawn_tower, tower};
use crate::common::model_d::*;
use crate::common::steps;
use bevy::prelude::*;
use game::destruction::KeepDebrisLive;
use game::destruction::lifetime::{Rest, rest_steps, rested_in};
use game::destruction::stress::{BuildingStress, FragmentBody, PieceWalkAudit, WalkAudit};
use oxijolt_bevy::{LinearVelocity, RigidBody};
use std::sync::Arc;

/// The zone of the member, around the tower axis.
const ZONE: KeepDebrisLive = KeepDebrisLive {
    radius: 3.0,
    floor: 2.0,
};
/// Ticks of each phase after the first (harness bound).
const PHASE_TICKS: usize = 64;
/// Ticks the first phase waits at most for a fresh sleeper in the zone (harness bound).
const SLEEP_CAP: usize = 1920;

/// What the member saw: the audit's counters, the fresh sleeper of phase 1 and the bodiless piece
/// of phase 4 (`None`: not found).
#[derive(Debug)]
pub struct ZoneMember {
    pub audit: WalkAudit,
    pub sleeper: Option<Entity>,
    pub bodiless: Option<Entity>,
}

/// The audit's counters so far.
fn counts(app: &App) -> WalkAudit {
    app.world()
        .resource::<PieceWalkAudit>()
        .0
        .lock()
        .expect("the walk audit")
        .clone()
}

/// A piece of `root` asleep for at most 8 ticks inside the zone at `origin`, not rested.
fn fresh_sleeper(app: &App, root: Entity, origin: Vec3, rest: Rest) -> Option<Entity> {
    let step = steps(app);
    let stress = app.world().get::<BuildingStress>(root)?;
    let records = &stress.piece_rest;
    records.asleep.iter().find_map(|(&e, &since)| {
        let still = records.still.get(&e).map(|s| s.since);
        let pose = app.world().get::<Transform>(e)?;
        let body = app.world().get::<FragmentBody>(e)?;
        (step - since <= 8
            && !rested_in(Some(since), still, step, rest)
            && ZONE.holds(origin, body.half_extents, pose))
        .then_some(e)
    })
}

/// A settled piece of `root` (asleep, not visited next tick) outside the zone at `origin`.
fn settled_outside(app: &App, root: Entity, origin: Vec3) -> Option<Entity> {
    let stress = app.world().get::<BuildingStress>(root)?;
    let records = &stress.piece_rest;
    records.asleep.keys().copied().find(|e| {
        let pose = app.world().get::<Transform>(*e);
        let body = app.world().get::<FragmentBody>(*e);
        !records.unsettled.contains(e)
            && pose
                .zip(body)
                .is_some_and(|(p, b)| !ZONE.holds(origin, b.half_extents, p))
    })
}

fn run(app: &mut App, ticks: usize) {
    for _ in 0..ticks {
        app.update();
    }
}

/// The member (module docs), with the walk audit on.
pub fn zone_member() -> ZoneMember {
    let setup = d_setup();
    let s = tower(&setup, 3, (1, 1), SITE);
    let ((sleeper, bodiless), audit) = with_piece_audit(|| {
        let mut app = open_d(clone_setup(&setup), 1);
        let origin = Vec3::new(SITE.x, 1.0, SITE.y);
        let zone = app
            .world_mut()
            .spawn((Transform::from_translation(origin), ZONE))
            .id();
        let root = spawn_tower(&mut app, Arc::clone(&s), 0);
        wait_precompute(&mut app, root);
        let rows = undermine(&mut app, &s, 1.0) + undermine(&mut app, &s, -1.0);
        assert!(rows > 0, "GATE broken: no level-0 columns");
        let timestep = app.world().resource::<Time<Fixed>>().timestep();
        let lifetime = &setup.destruction.lifetime;
        let rest = Rest {
            asleep_steps: rest_steps(lifetime.rest_seconds, timestep),
            still_steps: rest_steps(lifetime.still_seconds, timestep),
            still_m: lifetime.still_m,
            creep_m: lifetime.still_creep_m,
        };
        let mut sleeper = None;
        for _ in 0..SLEEP_CAP {
            app.update();
            sleeper = fresh_sleeper(&app, root, origin, rest);
            if sleeper.is_some() {
                break;
            }
        }
        let away = origin + Vec3::new(200.0, 0.0, 0.0);
        app.world_mut()
            .get_mut::<Transform>(zone)
            .expect("zone")
            .translation = away;
        run(&mut app, 32);
        if let Some(e) = sleeper {
            app.world_mut()
                .entity_mut(e)
                .insert(LinearVelocity(Vec3::new(0.2, 0.0, 0.0)));
        }
        run(&mut app, PHASE_TICKS);
        app.world_mut()
            .get_mut::<Transform>(zone)
            .expect("zone")
            .translation = origin;
        run(&mut app, PHASE_TICKS);
        let bodiless = settled_outside(&app, root, origin);
        if let Some(e) = bodiless {
            app.world_mut()
                .entity_mut(e)
                .insert(LinearVelocity(Vec3::new(0.2, 0.0, 0.0)));
            app.update();
            app.world_mut().entity_mut(e).remove::<RigidBody>();
        }
        run(&mut app, PHASE_TICKS);
        println!(
            "GATE piece_walk_zone_member counts so far {:?}",
            counts(&app)
        );
        (sleeper, bodiless)
    });
    ZoneMember {
        audit,
        sleeper,
        bodiless,
    }
}
