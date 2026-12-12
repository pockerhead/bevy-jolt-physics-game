//! Hull cost probe (TASK-029 S6b), release, `#[ignore]`: what the pattern library's convex hulls
//! cost. (1) The library at load: generation and the cook of every cell's hull (`PieceLibrary::new`,
//! repeated). (2) One hull cooked alone: a fresh `Collider::convex_hull` of each cell, cooked on
//! this thread. (3) Native creation in a headless model D App: one body per cell with fresh,
//! uncooked hulls (the world's first sight and the plugin's own cook), then one body per cell of
//! the pre-cooked library (first sight, cooked), then the same cells again (reused): steps from the
//! spawn to the native body and the wall time of the updates.
//!
//! Run: `cargo test -p game --release --test probes model_d_hull_probe:: -- --ignored --nocapture
//! --test-threads 1`, extract `grep -o "PROBE .*"`.

use crate::common;

use bevy::prelude::*;
use common::model_d::*;
use common::{body_of, steps};
use game::destruction::stress::PieceLibrary;
use oxijolt_bevy::{Collider, RigidBody};
use std::time::Instant;

fn out(line: String) {
    println!("PROBE {line}");
}

fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

fn quantiles(mut v: Vec<f64>) -> String {
    v.sort_by(f64::total_cmp);
    let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
    format!("p50={:.4} p95={:.4} max={:.4}", at(0.5), at(0.95), at(1.0))
}

/// Spawns one body per collider, `spacing` m apart on a grid 50 m up, scaled to a column, and
/// updates until every one is native: (updates, wall ms of each update).
fn create(app: &mut App, colliders: Vec<Collider>, row: f32) -> (u64, Vec<f64>) {
    let scale = Vec3::new(0.4, 3.2, 0.4);
    let entities: Vec<Entity> = colliders
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            let at = Vec3::new((i % 16) as f32 * 2.0, 50.0 + row, (i / 16) as f32 * 5.0);
            app.world_mut()
                .spawn((
                    RigidBody::Dynamic,
                    c,
                    Transform::from_translation(at).with_scale(scale),
                ))
                .id()
        })
        .collect();
    let start = steps(app);
    let mut walls = Vec::new();
    for _ in 0..16 {
        let t = Instant::now();
        app.update();
        walls.push(ms(t));
        if entities.iter().all(|&e| body_of(app, e).is_some()) {
            break;
        }
    }
    let native = entities
        .iter()
        .filter(|&&e| body_of(app, e).is_some())
        .count();
    assert_eq!(native, entities.len(), "GATE BROKEN: bodies never created");
    let n = steps(app) - start;
    for e in entities {
        app.world_mut().entity_mut(e).despawn();
    }
    app.update();
    (n, walls)
}

#[test]
#[ignore = "probe: run on demand, see the module docs"]
fn hull_cost() {
    let setup = d_setup();
    let cfg = setup.stress.fragment.patterns.clone();
    // (1) Load.
    let mut generate = Vec::new();
    let mut cook = Vec::new();
    let mut library = None;
    for _ in 0..5 {
        let l = PieceLibrary::new(&cfg);
        generate.push(l.generate_ms);
        cook.push(l.cook_ms);
        library = Some(l);
    }
    let library = library.expect("a library");
    let cells: Vec<(u32, u32)> = library
        .patterns
        .patterns
        .iter()
        .enumerate()
        .flat_map(|(p, pattern)| (0..pattern.cells.len() as u32).map(move |c| (p as u32, c)))
        .collect();
    out(format!(
        "hull load patterns={} cells={} generate_ms {} cook_all_ms {} cook_per_hull_us={:.1}",
        library.patterns.patterns.len(),
        cells.len(),
        quantiles(generate),
        quantiles(cook.clone()),
        cook.iter().copied().fold(f64::INFINITY, f64::min) * 1e3 / cells.len() as f64
    ));
    // (2) One fresh hull cooked alone.
    let fresh = |&(p, c): &(u32, u32)| {
        Collider::convex_hull(
            library.patterns.patterns[p as usize].cells[c as usize]
                .hull_points
                .clone(),
        )
        .expect("hull")
    };
    let mut one = Vec::new();
    let mut points = Vec::new();
    for cell in &cells {
        let collider = fresh(cell);
        let t = Instant::now();
        collider.cook().expect("cook");
        one.push(ms(t) * 1e3);
        points.push(
            library.patterns.patterns[cell.0 as usize].cells[cell.1 as usize]
                .hull_points
                .len() as f64,
        );
    }
    out(format!(
        "hull cook_one_us {} points {}",
        quantiles(one),
        quantiles(points)
    ));
    // (3) Native creation.
    let mut app = open_d(setup, 1);
    for _ in 0..8 {
        app.update();
    }
    let (n, walls) = create(&mut app, cells.iter().map(fresh).collect(), 0.0);
    out(format!(
        "hull create first_sight_uncooked bodies={} steps={n} update_ms {}",
        cells.len(),
        quantiles(walls)
    ));
    let lib = |&(p, c): &(u32, u32)| library.collider(p, c);
    let (n, walls) = create(&mut app, cells.iter().map(lib).collect(), 10.0);
    out(format!(
        "hull create first_sight_cooked bodies={} steps={n} update_ms {}",
        cells.len(),
        quantiles(walls)
    ));
    let (n, walls) = create(&mut app, cells.iter().map(lib).collect(), 20.0);
    out(format!(
        "hull create reused bodies={} steps={n} update_ms {}",
        cells.len(),
        quantiles(walls)
    ));
    let boxes: Vec<Collider> = cells
        .iter()
        .map(|_| Collider::cuboid(Vec3::splat(0.25)).expect("box"))
        .collect();
    let (n, walls) = create(&mut app, boxes, 30.0);
    out(format!(
        "hull create cuboids bodies={} steps={n} update_ms {}",
        cells.len(),
        quantiles(walls)
    ));
}
