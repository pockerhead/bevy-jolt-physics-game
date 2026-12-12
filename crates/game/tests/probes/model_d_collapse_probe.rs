//! Model D multi-collapse probe (TASK-029 S6), release, `#[ignore]`: several seed-42 towers of the
//! city (compounds on) undermined in the same tick, each by demolishing its level-0 column row on
//! its local +x side (the core verb). Then `STRESS_COLLAPSE_TICKS` fixed ticks (default 2560, 40 s),
//! one per update, timed per tick: the whole tick (`FixedFirst`..`FixedLast`), the plugin's
//! `Prepare` (body creation and compound rebuilds), the native step, the impact collection, model
//! D's `Advance` set and its phases (`StressProfile`), the rest of the tick (command flushes, other
//! game systems), the mesh landing in `Update` (sync rebuilds) and the whole update. Then the
//! debris counters and the static blocks left hanging per member.
//!
//! Env: `STRESS_COLLAPSE_MEMBERS` (city building indices, default 759,819,622,876),
//! `STRESS_COLLAPSE_TICKS`, `STRESS_COLLAPSE_CAP` (overrides `max_destruction_bodies`),
//! `STRESS_COLLAPSE_MODE` (`cuboid` or `pattern`, overrides `fragment.mode`),
//! `STRESS_COLLAPSE_PACE` (`0`: updates back to back; default: paced at the 64 Hz tick, as a
//! windowed frame is, so a gravity slice gets the wall time its due step assumes),
//! `STRESS_COLLAPSE_CLOCK` (`real`: from the undermine on the clock is the wall clock as in the
//! windowed game, `TimeUpdateStrategy::Automatic`, each frame starting a 60 Hz period after the
//! previous one or at once when that one ran over, so one update runs as many fixed ticks as the
//! wall time asks up to the catch-up cap; default: one fixed tick per update),
//! `STRESS_COLLAPSE_CATCH_UP` (the cap in fixed ticks under the real clock, default the shipped
//! `physics.catch_up_ticks`; 16 is Bevy's own 250 ms),
//! `STRESS_COLLAPSE_LASER` (`1`: the windowed laser scene instead of the undermining: the member is
//! `perf.collapse.building`, and at the trigger the game's own `perf_scene::drive_laser` places the
//! hero and sweeps the beam per `perf.laser`),
//! `STRESS_COLLAPSE_IMPACTS` (`1`: record the impact solves, `StressImpacts`, and print them against
//! the `Impacts`/`Islands` phases over the run and in the worst ticks).
//!
//! The onset windows follow the windowed run's `PERF onset`: the trigger window `[start, start +
//! 24]` and, per member, the ticks from 4 before to 24 after its first gravity break.
//!
//! Run: `cargo test -p game --release --test probes model_d_collapse_probe:: -- --ignored --nocapture
//! --test-threads 1`, extract `grep -o "PROBE .*"`.

use crate::common;

use bevy::prelude::*;
use common::model_c::{city_lock, failures, run_until_compounds};
use common::model_d::*;
use common::steps;
use game::building_mesh::BuildingMeshSystems;
use game::city::{BuildingIndex, City};
use game::destruction::stress::{
    ImpactSolve, Phase, StressImpacts, StressPrecompute, StressProfile,
};
use game::destruction::{DestructionSystems, LogEntry, Refusal};
use game::perf::percentiles;
use game::perf_scene::{LaserScene, drive_laser};
use game::proving_ground::{StandInSystems, move_stand_in};
use oxijolt_bevy::{JoltDiagnostics, JoltWorld, PhysicsStep, PhysicsSystems};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

fn out(line: String) {
    println!("PROBE {line}");
}

fn env_list(name: &str) -> Option<Vec<usize>> {
    std::env::var(name).ok().map(|v| {
        v.split(',')
            .map(|x| x.trim().parse().expect("a building index"))
            .collect()
    })
}

/// Per-tick wall times (ms) of the buckets around the physics and destruction sets.
#[derive(Resource, Default)]
struct Clock {
    tick: Option<Instant>,
    mark: Option<Instant>,
    ticks: Vec<f32>,
    prepare: Vec<f32>,
    step: Vec<f32>,
    impacts: Vec<f32>,
    advance: Vec<f32>,
    bodies: Vec<u32>,
    land: Vec<f32>,
}

fn tick_start(mut c: ResMut<Clock>) {
    c.tick = Some(Instant::now());
}
fn tick_end(mut c: ResMut<Clock>, world: Res<JoltWorld>) {
    if let Some(t) = c.tick.take() {
        c.ticks.push(t.elapsed().as_secs_f32() * 1e3);
        c.bodies.push(world.body_count());
    }
}
fn mark(mut c: ResMut<Clock>) {
    c.mark = Some(Instant::now());
}
fn lap(c: &mut Clock) -> f32 {
    c.mark
        .take()
        .map_or(0.0, |t| t.elapsed().as_secs_f32() * 1e3)
}
fn prepare_end(mut c: ResMut<Clock>) {
    let ms = lap(&mut c);
    c.prepare.push(ms);
}
fn impacts_end(mut c: ResMut<Clock>) {
    let ms = lap(&mut c);
    c.impacts.push(ms);
}
fn advance_end(mut c: ResMut<Clock>) {
    let ms = lap(&mut c);
    c.advance.push(ms);
}
fn land_end(mut c: ResMut<Clock>) {
    let ms = lap(&mut c);
    c.land.push(ms);
}
fn native_step(mut c: ResMut<Clock>, d: Res<JoltDiagnostics>, step: Res<PhysicsStep>) {
    if step.get() > 0 {
        c.step.push(d.last_step_duration().as_secs_f32() * 1e3);
    }
}

fn add_clock(app: &mut App) {
    app.init_resource::<Clock>()
        .init_resource::<StressProfile>()
        .add_systems(FixedFirst, tick_start)
        .add_systems(FixedLast, tick_end)
        .add_systems(
            FixedPostUpdate,
            (
                mark.before(PhysicsSystems::Prepare),
                prepare_end
                    .after(PhysicsSystems::Prepare)
                    .before(PhysicsSystems::SyncToPhysics),
                native_step.after(PhysicsSystems::Breakables),
                mark.after(PhysicsSystems::Breakables)
                    .after(native_step)
                    .before(DestructionSystems::Impacts),
                impacts_end
                    .after(DestructionSystems::Impacts)
                    .before(DestructionSystems::Advance),
                mark.after(impacts_end).before(DestructionSystems::Advance),
                advance_end.after(DestructionSystems::Advance),
            ),
        )
        .add_systems(
            Update,
            (
                mark.before(BuildingMeshSystems::Land)
                    .after(BuildingMeshSystems::Request),
                land_end.after(BuildingMeshSystems::Land),
            ),
        );
}

/// p50/p95/p99/max.
fn quad(v: &[f32]) -> String {
    if v.is_empty() {
        return "n/a".into();
    }
    let s = percentiles(v);
    format!("{:.2}/{:.2}/{:.2}/{:.2}", s.p50, s.p95, s.p99, s.max)
}

fn triple(v: &[f32]) -> String {
    if v.is_empty() {
        return "n/a".into();
    }
    let s = percentiles(v);
    let sum: f32 = v.iter().sum();
    format!("{:.2}/{:.2}/{:.2} sum={:.0}", s.p50, s.p95, s.max, sum)
}

/// `STRESS_COLLAPSE_IMPACTS=1`: the impact solves (`StressImpacts`) against the `Impacts` and
/// `Islands` phases, over the run and in the worst ticks.
fn report_impact_solves(
    solves: &[ImpactSolve],
    profile: &[game::destruction::stress::TickPhases],
    worst: &[usize],
    start: u64,
) {
    let mut by_step: BTreeMap<u64, Vec<&ImpactSolve>> = BTreeMap::new();
    for s in solves {
        by_step.entry(s.step).or_default().push(s);
    }
    let phase_sum = |ph: Phase| {
        profile
            .iter()
            .map(|p| f64::from(p.ms[ph as usize]))
            .sum::<f64>()
    };
    let solve_ms = |v: &[&ImpactSolve]| v.iter().map(|s| s.ms).sum::<f64>();
    let all: Vec<&ImpactSolve> = solves.iter().collect();
    let compound: Vec<&ImpactSolve> = solves.iter().filter(|s| s.island.is_none()).collect();
    let later: Vec<&ImpactSolve> = solves.iter().filter(|s| s.round > 0).collect();
    let per_tick: Vec<f32> = by_step.values().map(|v| solve_ms(v) as f32).collect();
    out(format!(
        "impacts run solves={} compound={} later_rounds={} solve_ms={:.0} compound_ms={:.0} later_ms={:.0} phase_impacts_ms={:.0} phase_islands_ms={:.0} ticks_with_solves={} per_tick_solve_ms {}",
        all.len(),
        compound.len(),
        later.len(),
        solve_ms(&all),
        solve_ms(&compound),
        solve_ms(&later),
        phase_sum(Phase::Impacts),
        phase_sum(Phase::Islands),
        by_step.len(),
        triple(&per_tick)
    ));
    for &i in worst.iter().take(10) {
        let p = &profile[i];
        let v = by_step.get(&p.step).map_or(&[][..], Vec::as_slice);
        let rows: Vec<String> = v
            .iter()
            .map(|s| {
                format!(
                    "r{}:{:?}{} hits={} nodes={} bonds={} it={} conv={} ms={:.2}",
                    s.round,
                    s.class,
                    if s.island.is_some() { "/island" } else { "" },
                    s.hit_blocks.len(),
                    s.nodes,
                    s.bonds,
                    s.iterations,
                    s.converged,
                    s.ms
                )
            })
            .collect();
        out(format!(
            "impacts worst tick={} Impacts={:.1} Islands={:.1} solves={} solve_ms={:.1} | {}",
            p.step - start,
            p.ms[Phase::Impacts as usize],
            p.ms[Phase::Islands as usize],
            v.len(),
            solve_ms(v),
            rows.join(" ; ")
        ));
    }
}

#[test]
#[ignore = "probe: run on demand, see the module docs"]
fn multi_collapse() {
    let _lock = city_lock();
    let laser = std::env::var("STRESS_COLLAPSE_LASER").is_ok_and(|v| v == "1");
    let mut members =
        env_list("STRESS_COLLAPSE_MEMBERS").unwrap_or_else(|| vec![759, 819, 622, 876]);
    let ticks: u64 = std::env::var("STRESS_COLLAPSE_TICKS")
        .ok()
        .map_or(2560, |v| v.parse().expect("ticks"));
    let mut setup = d_setup();
    setup.seed = 42;
    let laser_cfg = setup.destruction.perf.laser;
    if laser {
        let collapse = setup.destruction.perf.collapse.expect("perf.collapse");
        members = vec![collapse.building as usize];
    }
    if let Ok(cap) = std::env::var("STRESS_COLLAPSE_CAP") {
        setup.destruction.max_destruction_bodies = cap.parse().expect("cap");
    }
    if let Ok(mode) = std::env::var("STRESS_COLLAPSE_MODE") {
        setup.stress.fragment.mode = match mode.as_str() {
            "cuboid" => stress::FragmentMode::Cuboid,
            "pattern" => stress::FragmentMode::Pattern,
            other => panic!("STRESS_COLLAPSE_MODE {other}: cuboid or pattern"),
        };
    }
    if let Ok(workers) = std::env::var("STRESS_COLLAPSE_WORKERS") {
        setup.physics.jobs = game::physics::Jobs::JoltPool {
            workers: workers.parse().expect("workers"),
        };
    }
    let cap = setup.destruction.max_destruction_bodies;
    let record_impacts = std::env::var("STRESS_COLLAPSE_IMPACTS").is_ok_and(|v| v == "1");
    let real_clock = std::env::var("STRESS_COLLAPSE_CLOCK").is_ok_and(|v| v == "real");
    let catch_up: u32 = std::env::var("STRESS_COLLAPSE_CATCH_UP")
        .ok()
        .map_or(setup.physics.catch_up_ticks, |v| v.parse().expect("ticks"));
    let t0 = Instant::now();
    let mut app = common::model_c::city_app(setup, 1);
    add_clock(&mut app);
    if record_impacts {
        app.init_resource::<StressImpacts>();
    }
    if laser {
        app.add_systems(
            FixedUpdate,
            drive_laser.in_set(StandInSystems).before(move_stand_in),
        );
    }
    run_until_compounds(&mut app);
    let roots: Vec<Entity> = {
        let index = app.world().resource::<BuildingIndex>();
        members.iter().map(|&i| index.0[i]).collect()
    };
    for &root in &roots {
        if !matches!(
            app.world().get::<StressPrecompute>(root),
            Some(StressPrecompute::Ready(_))
        ) {
            wait_precompute(&mut app, root);
        }
    }
    {
        let layout = &app.world().resource::<City>().layout;
        let at: Vec<String> = members
            .iter()
            .map(|&i| {
                let b = &layout.buildings[i];
                format!(
                    "{i}:floors={} centre=({:.0},{:.0}) blocks={}",
                    b.floors,
                    b.center.x,
                    b.center.y,
                    structure_of(&app, roots[members.iter().position(|&m| m == i).unwrap()])
                        .blocks()
                        .len()
                )
            })
            .collect();
        out(format!(
            "collapse members {at:?} cap={cap} ready_s={:.1} step={}",
            t0.elapsed().as_secs_f64(),
            steps(&app)
        ));
    }
    // The intact window.
    for _ in 0..64 {
        app.update();
    }
    *app.world_mut().resource_mut::<Clock>() = Clock::default();
    app.world_mut().resource_mut::<StressProfile>().0.clear();
    if let Some(mut solves) = app.world_mut().get_resource_mut::<StressImpacts>() {
        solves.0.clear();
    }
    let log0 = entries(&app).len();
    let mut columns = 0;
    if laser {
        // Armed at the trigger: the hero fires from the next tick on, as in the windowed run.
        app.insert_resource(LaserScene {
            target: Some(roots[0]),
            armed: true,
            ..LaserScene::new(laser_cfg.expect("perf.laser"))
        });
    } else {
        for &root in &roots {
            let s = structure_of(&app, root);
            columns += undermine(&mut app, &s, 1.0);
        }
    }
    let start = steps(&app);
    let mut updates = Vec::new();
    let mut peak = (0u32, 0u32);
    let paced = std::env::var("STRESS_COLLAPSE_PACE").map_or(true, |v| v != "0");
    let tick = std::time::Duration::from_micros(15_625);
    if real_clock {
        app.insert_resource(bevy::time::TimeUpdateStrategy::Automatic);
        game::physics::cap_catch_up(app.world_mut(), catch_up);
    }
    let (mut frames, mut per_update): (Vec<f32>, BTreeMap<u64, usize>) = Default::default();
    let period = Duration::from_secs_f64(1.0 / 60.0);
    let wall = Instant::now();
    let mut n = 0u32;
    let mut last: Option<Instant> = None;
    while steps(&app) < start + ticks {
        let t = Instant::now();
        if let Some(l) = last {
            frames.push((t - l).as_secs_f32() * 1e3);
        }
        last = Some(t);
        let before = steps(&app);
        app.update();
        updates.push(t.elapsed().as_secs_f32() * 1e3);
        *per_update.entry(steps(&app) - before).or_default() += 1;
        n += 1;
        let next = if real_clock {
            t + period
        } else {
            wall + tick * n
        };
        if let Some(wait) = next.checked_duration_since(Instant::now())
            && paced
        {
            std::thread::sleep(wait);
        }
    }
    let wall_s = wall.elapsed().as_secs_f64();
    let max_delta = app
        .world()
        .resource::<Time<Virtual>>()
        .max_delta()
        .as_secs_f64();
    out(format!(
        "collapse frames clock={} catch_up_ticks={} max_delta_ms={:.1} frame {} update {} ticks_per_update={per_update:?} sim_over_wall={:.3} (ms p50/p95/p99/max)",
        if real_clock { "real" } else { "one_tick" },
        if real_clock { catch_up } else { 0 },
        max_delta * 1e3,
        quad(&frames),
        quad(&updates),
        (steps(&app) - start) as f64 * tick.as_secs_f64() / wall_s
    ));
    let c = app.world().resource::<Clock>();
    let profile = &app.world().resource::<StressProfile>().0;
    for p in profile {
        peak.0 = peak.0.max(p.live_pieces);
        peak.1 = peak.1.max(p.live_islands);
    }
    let n = c.ticks.len().min(profile.len()).min(c.prepare.len());
    let other: Vec<f32> = (0..n)
        .map(|i| {
            c.ticks[i]
                - c.prepare[i]
                - c.step.get(i).copied().unwrap_or(0.0)
                - c.impacts.get(i).copied().unwrap_or(0.0)
                - c.advance.get(i).copied().unwrap_or(0.0)
        })
        .collect();
    out(format!(
        "collapse undermined columns={columns} paced={paced} ticks={} updates={} wall_s={wall_s:.1}",
        c.ticks.len(),
        updates.len()
    ));
    out(format!("collapse bucket tick {}", triple(&c.ticks)));
    out(format!("collapse bucket update {}", triple(&updates)));
    out(format!("collapse bucket prepare {}", triple(&c.prepare)));
    out(format!("collapse bucket native_step {}", triple(&c.step)));
    out(format!(
        "collapse bucket impacts_set {}",
        triple(&c.impacts)
    ));
    out(format!(
        "collapse bucket advance_set {}",
        triple(&c.advance)
    ));
    for phase in Phase::ALL {
        let v: Vec<f32> = profile.iter().map(|p| p.ms[phase as usize]).collect();
        out(format!("collapse bucket advance.{phase:?} {}", triple(&v)));
    }
    out(format!("collapse bucket tick_other {}", triple(&other)));
    out(format!("collapse bucket mesh_land {}", triple(&c.land)));
    // One tick with its breakdown.
    let row = |i: usize| {
        let p = &profile[i];
        let phases: Vec<String> = Phase::ALL
            .iter()
            .map(|&ph| format!("{ph:?}={:.1}", p.ms[ph as usize]))
            .collect();
        let created = c.bodies[i] as i64 - if i > 0 { c.bodies[i - 1] as i64 } else { 0 };
        format!(
            "tick={} ms={:.1} prepare={:.1} step={:.1} impacts={:.1} advance={:.1} other={:.1} bodies={} body_delta={created} pieces={} islands={} | {}",
            p.step - start,
            c.ticks[i],
            c.prepare[i],
            c.step.get(i).copied().unwrap_or(0.0),
            c.impacts.get(i).copied().unwrap_or(0.0),
            c.advance.get(i).copied().unwrap_or(0.0),
            other[i],
            c.bodies[i],
            p.live_pieces,
            p.live_islands,
            phases.join(" ")
        )
    };
    let mut worst: Vec<usize> = (0..n).collect();
    worst.sort_by(|&a, &b| c.ticks[b].total_cmp(&c.ticks[a]));
    for &i in worst.iter().take(10) {
        out(format!("collapse worst {}", row(i)));
    }
    if let Some(solves) = app.world().get_resource::<StressImpacts>() {
        report_impact_solves(&solves.0, profile, &worst, start);
    }
    // The onset windows (steps after the trigger, as the windowed `PERF onset`).
    let window = |what: &str, lo: u64, hi: u64| {
        for i in (0..n).filter(|&i| (lo..=hi).contains(&(profile[i].step - start))) {
            out(format!("onset {what} {}", row(i)));
        }
    };
    out("onset building=all kind=trigger step=0".to_string());
    window("trigger", 0, 24);
    for (&i, &root) in members.iter().zip(&roots) {
        let id = app
            .world()
            .get::<oxijolt_bevy::StableId>(root)
            .expect("root StableId")
            .0;
        let onset = entries(&app)[log0..].iter().find_map(|e| match e {
            LogEntry::BondBroken {
                step,
                building,
                cause: game::destruction::BreakCause::Gravity { .. },
                ..
            } if *building == id && *step > start => Some(step - start),
            _ => None,
        });
        match onset {
            Some(o) => {
                out(format!("onset building={i} kind=gravity step={o}"));
                window(&format!("gravity{i}"), o.saturating_sub(4), o + 24);
            }
            None => out(format!("onset building={i} kind=gravity none")),
        }
    }
    // Debris counters.
    let log = entries(&app);
    let mut refused: BTreeMap<String, usize> = BTreeMap::new();
    let (mut islands, mut fragmented, mut rubble_pieces, mut killed, mut gravity, mut impact) =
        (0, 0, 0, 0, 0, 0);
    let mut per_block: Vec<u32> = Vec::new();
    for e in &log[log0..] {
        match e {
            LogEntry::Refused { reason, .. } => {
                let r = match reason {
                    Refusal::Cap => "cap",
                    Refusal::Islands => "islands",
                    Refusal::Empty => "empty",
                };
                *refused.entry(r.into()).or_default() += 1;
            }
            LogEntry::Island { .. } => islands += 1,
            LogEntry::Fragmented { pieces, .. } => {
                fragmented += 1;
                per_block.push(*pieces);
            }
            LogEntry::PiecesRubble { pieces, .. } => rubble_pieces += pieces.len(),
            LogEntry::PiecesKilled { pieces, .. } => killed += pieces.len(),
            LogEntry::BondBroken { cause, .. } => match cause {
                game::destruction::BreakCause::Gravity { .. } => gravity += 1,
                _ => impact += 1,
            },
            _ => {}
        }
    }
    let st = stats(&app).clone();
    out(format!(
        "collapse debris peak_live_pieces={} peak_live_islands={} islands={islands} fragmented_blocks={fragmented} pieces_to_rubble={rubble_pieces} pieces_killed={killed} gravity_breaks={gravity} impact_breaks={impact} refused={refused:?} stats_refused={} refused_splits={} rubble_waits={} late_slices={} slices={} decisions={} detaches q/c/f={}/{}/{} incomplete_steps={} failures={:?}",
        peak.0,
        peak.1,
        st.refused,
        st.refused_splits,
        st.rubble_waits,
        st.late_slices,
        st.slices,
        st.decisions,
        st.detaches_queued,
        st.detaches_committed,
        st.detaches_failed,
        app.world().resource::<JoltDiagnostics>().incomplete_steps(),
        failures(&app),
    ));
    // Pieces per fragmented block: whole blocks (one piece) apart from the cut ones.
    let cut: Vec<u32> = per_block.iter().copied().filter(|&n| n > 1).collect();
    out(format!(
        "collapse pieces_per_block mode={:?} whole={} cut={} pieces_cut={} mean={:.2} min={:?} max={:?}",
        app.world()
            .resource::<game::destruction::stress::StressSetup>()
            .0
            .fragment
            .mode,
        per_block.len() - cut.len(),
        cut.len(),
        cut.iter().sum::<u32>(),
        cut.iter().sum::<u32>() as f64 / cut.len().max(1) as f64,
        cut.iter().min(),
        cut.iter().max()
    ));
    out(format!(
        "collapse whole solves={} bonds_broken={} deferred={} no_motion={} late={} dropped={} crushed={}",
        st.whole_solves,
        st.whole_bonds_broken,
        st.whole_deferred,
        st.whole_no_motion,
        st.whole_late,
        st.whole_dropped,
        st.whole_crushed
    ));
    let hinges: Vec<String> = log[log0..]
        .iter()
        .filter_map(|e| match e {
            LogEntry::Hinge {
                step,
                building,
                event,
                ..
            } => Some(format!("{}@{}:{event:?}", building, step - start)),
            _ => None,
        })
        .collect();
    out(format!("collapse hinges {hinges:?}"));
    // Waits started per second of the run (Refused by cap or islands).
    let mut per_s: BTreeMap<u64, usize> = BTreeMap::new();
    for e in &log[log0..] {
        if let LogEntry::Refused { step, reason, .. } = e
            && !matches!(reason, Refusal::Empty)
        {
            *per_s.entry((step - start) / 64).or_default() += 1;
        }
    }
    out(format!("collapse refused_per_second {per_s:?}"));
    for (&i, &root) in members.iter().zip(&roots) {
        let hanging = hanging_blocks(&app, root);
        let (in_flight, leaving) =
            stress(&app, root).map_or((0, 0), |s| (s.detaches.len(), s.leaving.len()));
        out(format!(
            "collapse hang building={i} hanging_blocks={} detaches_in_flight={in_flight} leaving={leaving}",
            hanging.len()
        ));
    }
}
