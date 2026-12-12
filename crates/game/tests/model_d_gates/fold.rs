//! Fold scenes of model D (S5d): a falling part that hits the ground or another building folds at
//! the hit instead of landing whole or turning to dust.
//! - `FOLD_LAW`: at the end, at least `FOLD_PARTS` island bodies each hold `FOLD_SHARE` or more of
//!   the falling part's blocks.
//! - **Tilted drop** (`tilted_drop_scene`): a tower severed at its ground floor, the part turned
//!   `tilt` degrees about its local z axis and lifted so its lowest point is `height` above the
//!   ground, at rest. It lands on its lower corner first, its far end still falling.
//! - `DUST_LAW` (the drop gate only): at most `DUST_SHARE` of the falling part's blocks end outside
//!   its large parts.
//! - The domino scene (`domino`) checks the fold law on the toppled tower.
//! - The watch laws and the end laws hold.

use crate::common::model_d::*;
use crate::model_d_gates::islands::{bodies_holding, islands_of};
use crate::model_d_gates::whole::{body_breaks, ground_y, place, sever, solves};
use crate::model_d_gates::{Laws, check_end, watch_until};
use bevy::prelude::*;
use game::config::GameSetup;
use std::collections::BTreeSet;
use std::sync::Arc;

pub const FOLD_LAW: &str =
    "a falling part folds at the hit: several large parts, not one, not dust";

/// Island bodies the falling part must end in, each with at least `FOLD_SHARE` of its blocks.
pub const FOLD_PARTS: usize = 2;
pub const FOLD_SHARE: f32 = 0.15;

/// The shares of `falling`'s blocks held by each island body of `root` at the end, descending.
pub fn fold_parts(app: &App, root: Entity, falling: &[u32]) -> Vec<f32> {
    let set: BTreeSet<u32> = falling.iter().copied().collect();
    let mut shares: Vec<f32> = islands_of(app, root)
        .values()
        .map(|blocks| blocks.iter().filter(|b| set.contains(b)).count())
        .filter(|&n| n > 0)
        .map(|n| n as f32 / set.len().max(1) as f32)
        .collect();
    shares.sort_by(|x, y| y.total_cmp(x));
    shares
}

pub const DUST_LAW: &str = "a folded part keeps most of its blocks in its large parts";

/// Share of the falling part that may end outside its large parts (`FOLD_SHARE` or more each).
pub const DUST_SHARE: f32 = 0.2;

/// Checks `DUST_LAW` on `shares` (descending), naming `what`.
pub fn check_dust(laws: &mut Laws, what: &str, shares: &[f32]) {
    let dust = 1.0 - shares.iter().filter(|&&s| s >= FOLD_SHARE).sum::<f32>();
    laws.check(dust <= DUST_SHARE, || {
        format!(
            "{DUST_LAW}: {what}: {dust:.3} of the falling blocks lie outside the parts of {FOLD_SHARE} or more (want <= {DUST_SHARE}), shares {:.3?}",
            &shares[..shares.len().min(6)]
        )
    });
}

/// Checks `FOLD_LAW` on `shares` (descending), naming `what`.
pub fn check_fold(laws: &mut Laws, what: &str, falling: usize, shares: &[f32]) {
    let large = shares.iter().filter(|&&s| s >= FOLD_SHARE).count();
    laws.check(large >= FOLD_PARTS, || {
        format!(
            "{FOLD_LAW}: {what}: {large} of the parts hold {FOLD_SHARE} or more of the {falling} falling blocks (want >= {FOLD_PARTS}), shares {:.3?}",
            &shares[..shares.len().min(6)]
        )
    });
}

/// What the tilted drop saw.
#[derive(Debug, Default)]
pub struct TiltedDrop {
    pub blocks: usize,
    pub height_m: f32,
    pub tilt_deg: f32,
    pub body_breaks: usize,
    pub bodies: usize,
    pub parts: Vec<f32>,
    pub solves: usize,
    pub max_solve_ms: f64,
    pub laws: Vec<String>,
}

/// The tilted drop: `floors`x`bays` severed at its ground floor, the part turned `tilt` degrees
/// about its local z axis (its +x side down) and lifted so its lowest point is `height` m above
/// the ground, at rest, then `steps` updates.
pub fn tilted_drop_scene(
    setup: GameSetup,
    floors: u32,
    bays: (u32, u32),
    height: f32,
    tilt: f32,
    steps: u64,
) -> TiltedDrop {
    let mut sv = sever(setup, floors, bays, 0, None);
    let s = Arc::clone(&sv.scene.structure);
    let id = stable_id(&sv.scene.app, sv.scene.root);
    let from = crate::common::steps(&sv.scene.app);
    // Turned about the part's bottom +x edge: that edge is the lowest point.
    let pivot = Vec3::new(sv.x.1, sv.y.0, 0.0);
    let frame = super::islands::frame_of(&sv.scene.app, sv.island);
    let base = frame.to_world(pivot);
    let axis = s.frame().rotation * Vec3::Z;
    let target = Vec3::new(base.x, ground_y(&s) + height, base.z);
    place(
        &mut sv.scene.app,
        sv.island,
        Quat::from_axis_angle(axis, -tilt.to_radians()),
        pivot,
        target,
    );
    let w = watch_until(&mut sv.scene, steps, |_| {}, |_| false);
    sv.laws.0.extend(w.laws);
    let root = sv.scene.root;
    let body_breaks = body_breaks(&sv.scene.app, id, from).len();
    let bodies = bodies_holding(&mut sv.scene.app, root, &sv.blocks);
    let parts = fold_parts(&sv.scene.app, root, &sv.blocks);
    crate::model_d_gates::whole::dump(&sv.scene.app, "tilted");
    let all = solves(&sv.scene.app);
    let max_solve_ms = all.iter().map(|w| w.ms).fold(0.0, f64::max);
    let n_solves = all.len();
    let mut laws = sv.laws;
    check_fold(
        &mut laws,
        &format!(
            "t{floors}x{}x{} dropped {height} m at {tilt} deg",
            bays.0, bays.1
        ),
        sv.blocks.len(),
        &parts,
    );
    laws.0.extend(check_end(&mut sv.scene.app, 0));
    TiltedDrop {
        blocks: sv.blocks.len(),
        height_m: height,
        tilt_deg: tilt,
        body_breaks,
        bodies,
        parts,
        solves: n_solves,
        max_solve_ms,
        laws: laws.0,
    }
}
