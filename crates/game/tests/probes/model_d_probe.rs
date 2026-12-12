//! Model D probes (TASK-029 S3a), release, `#[ignore]`:
//! - `decision_delay_759`: seed-42 building 759 alone, its +x ground row demolished, updates paced
//!   at the 64 Hz tick (as a windowed frame would be): fixed ticks from the demolition to the first
//!   gravity decision of the undermined state and to its first break, iterations of that epoch,
//!   slices the fixed step had to wait for, main-thread update cost. The shipped variant (direct),
//!   and the S1c CGNR variant per `iterations_per_tick`.
//! - `sync_rebuild_timing`: `building_meshes_masked` on the largest seed-42 buildings, the cost of
//!   a main-thread mesh rebuild (sets `render.sync_rebuild_blocks`).
//!
//! Run: `cargo test -p game --release --test probes model_d_probe:: -- --ignored --nocapture --test-threads 1`,
//! extract `grep -o "PROBE .*"`.

use crate::common;

use bevy::prelude::*;
use common::model_c::spawn_tower;
use common::model_d::*;
use common::{oracle, steps};
use game::building_mesh::geometry::building_meshes_masked;
use game::destruction::LogEntry;
use std::sync::Arc;
use std::time::{Duration, Instant};

const TICK: Duration = Duration::from_micros(15_625);

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

#[test]
#[ignore]
fn decision_delay_759() {
    let base = d_setup();
    let (_, city) = oracle(&base);
    let s = Arc::new(city[759].clone());
    let shipped = base.stress.variant;
    for (variant, budget) in [
        (shipped, base.stress.iterations_per_tick),
        (stress::Variant::StiffnessBlockJacobi, 500_000u64),
        (stress::Variant::StiffnessBlockJacobi, 1_000_000),
    ] {
        let mut setup = d_setup();
        setup.stress.variant = variant;
        setup.stress.iterations_per_tick = budget;
        let mut app = open_d(setup, 1);
        let root = spawn_tower(&mut app, Arc::clone(&s), 0);
        wait_precompute(&mut app, root);
        touch(&mut app, root);
        let epoch1 = |app: &App| {
            entries(app)
                .iter()
                .any(|e| matches!(e, LogEntry::Epoch { epoch: 1, .. }))
        };
        while !epoch1(&app) {
            app.update();
        }
        let removed = undermine(&mut app, &s, 1.0);
        let start_step = steps(&app);
        let start = Instant::now();
        let (late0, slices0) = (stats(&app).late_slices, stats(&app).slices);
        let mut costs = Vec::new();
        let mut decided: Option<(u64, u64, u32)> = None;
        let mut first_break: Option<u64> = None;
        let mut n = 0u32;
        while steps(&app) < start_step + 2000 && (decided.is_none() || first_break.is_none()) {
            let t = Instant::now();
            app.update();
            costs.push(t.elapsed().as_secs_f64() * 1e3);
            n += 1;
            let log = entries(&app);
            if decided.is_none() {
                decided = log.iter().find_map(|e| match e {
                    LogEntry::Epoch {
                        step,
                        epoch,
                        iterations,
                        ..
                    } if *epoch >= 2 => Some((*step, *epoch, *iterations)),
                    _ => None,
                });
            }
            if first_break.is_none() {
                first_break = log.iter().find_map(|e| match e {
                    LogEntry::BondBroken { step, .. } => Some(*step),
                    _ => None,
                });
            }
            let due = start + TICK * n;
            if let Some(wait) = due.checked_duration_since(Instant::now()) {
                std::thread::sleep(wait);
            }
        }
        costs.sort_by(f64::total_cmp);
        let st = stats(&app);
        let bonds = stress(&app, root)
            .map(|s| s.rest.pre.bond_ids.len())
            .unwrap_or(0);
        let delay = |at: Option<u64>| at.map(|s| s - start_step);
        println!(
            "PROBE delay building=759 bonds={bonds} removed={removed} variant={variant:?} iterations_per_tick={budget} \
             decision_ticks={:?} decision_s={:?} epoch={:?} first_break_ticks={:?} slices={} late_slices={} \
             update_ms p50={:.2} p95={:.2} max={:.2} wall_s={:.2}",
            delay(decided.map(|d| d.0)),
            delay(decided.map(|d| d.0)).map(|t| t as f64 / 64.0),
            decided.map(|d| (d.1, d.2)),
            delay(first_break),
            st.slices - slices0,
            st.late_slices - late0,
            percentile(&costs, 0.5),
            percentile(&costs, 0.95),
            costs.last().copied().unwrap_or(0.0),
            start.elapsed().as_secs_f64(),
        );
    }
}

#[test]
#[ignore]
fn sync_rebuild_timing() {
    let setup = d_setup();
    let (_, city) = oracle(&setup);
    for i in [876usize, 759, 622, 626, 541] {
        let s = &city[i];
        let mut mask = vec![true; s.blocks().len()];
        mask[0] = false;
        let mut ms = Vec::new();
        for _ in 0..7 {
            let t = Instant::now();
            let meshes = building_meshes_masked(s, &mask);
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            assert!(!meshes.is_empty());
        }
        ms.sort_by(f64::total_cmp);
        println!(
            "PROBE sync_rebuild building={i} blocks={} ms p50={:.3} max={:.3}",
            s.blocks().len(),
            percentile(&ms, 0.5),
            ms.last().unwrap()
        );
    }
}
