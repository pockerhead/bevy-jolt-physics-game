//! Measurement spike for GDD В§5: towers of columns and floor slabs welded by fixed constraints,
//! stepped headless on oxijolt. Every subcommand prints `key=value` lines; nothing is rendered.
//!
//! Subcommands:
//! - `tower`    variant A settle: counts, step times, sag, rest jitter, blow-up check.
//! - `collapse` variant A: settle, remove the ground-floor columns, follow the collapse with
//!   breakable bonds whose limits are a multiple of each bond's settled load.
//! - `compound` variant C proxy: the tower as one static compound, then a damage sphere is
//!   turned into bodies with bonds; the switch is timed piece by piece.
//! - `multi`    several variant A towers in one world.

use std::error::Error;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use oxijolt::*;

type Res<T> = Result<T, Box<dyn Error>>;

const DT: f32 = 1.0 / 60.0;
const G: f32 = 9.81;
/// Column grid spacing, metres.
const SPAN: f32 = 4.0;
/// Column half width and height, slab thickness, metres.
const COL_HALF: f32 = 0.2;
const COL_H: f32 = 3.2;
const SLAB_T: f32 = 0.3;
/// Reinforced concrete, kg/mВі.
const DENSITY: f32 = 2400.0;
/// A body further than this from where it was built counts as blown up, metres (settle only).
const BLOWUP_DISTANCE: f32 = 2.0;
/// Collision steps per `step` call (`--substeps`); constraint readouts are per collision step.
static SUBSTEPS: AtomicU32 = AtomicU32::new(1);

/// The length of one collision step, s.
fn solve_dt() -> f32 {
    DT / SUBSTEPS.load(Ordering::Relaxed) as f32
}

#[derive(Clone, Debug)]
struct Opts {
    k: u32,
    floors: u32,
    gap: f32,
    vel: u32,
    pos: u32,
    threads: String,
    sleep: bool,
    settle_s: f32,
    mult: f32,
    mode: String,
    radius: f32,
    zone_level: u32,
    count: u32,
    collapse_s: f32,
    spacing: f32,
    which: String,
    substeps: u32,
    col_mass: f32,
}

impl Default for Opts {
    fn default() -> Self {
        Self {
            k: 4,
            floors: 10,
            gap: 0.05,
            vel: 10,
            pos: 2,
            threads: "1".into(),
            sleep: true,
            settle_s: 5.0,
            mult: 2.0,
            mode: "all".into(),
            radius: 6.0,
            zone_level: 10,
            count: 1,
            collapse_s: 10.0,
            spacing: 30.0,
            which: "all".into(),
            substeps: 1,
            col_mass: 1.0,
        }
    }
}

fn parse() -> Res<(String, Opts)> {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "tower".into());
    let mut o = Opts::default();
    while let Some(key) = args.next() {
        let value = args.next().ok_or(format!("missing value for {key}"))?;
        match key.as_str() {
            "--k" => o.k = value.parse()?,
            "--floors" => o.floors = value.parse()?,
            "--gap" => o.gap = value.parse()?,
            "--vel" => o.vel = value.parse()?,
            "--pos" => o.pos = value.parse()?,
            "--threads" => o.threads = value,
            "--sleep" => o.sleep = value == "on",
            "--settle" => o.settle_s = value.parse()?,
            "--mult" => o.mult = value.parse()?,
            "--mode" => o.mode = value,
            "--radius" => o.radius = value.parse()?,
            "--zone-level" => o.zone_level = value.parse()?,
            "--count" => o.count = value.parse()?,
            "--collapse" => o.collapse_s = value.parse()?,
            "--spacing" => o.spacing = value.parse()?,
            "--which" => o.which = value,
            "--substeps" => o.substeps = value.parse()?,
            "--col-mass" => o.col_mass = value.parse()?,
            _ => return Err(format!("unknown option {key}").into()),
        }
    }
    Ok((cmd, o))
}

// ---------------------------------------------------------------------------------------------
// Layout

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Column,
    Slab,
}

#[derive(Clone, Copy, Debug)]
struct Block {
    kind: Kind,
    level: u32,
    centre: [f32; 3],
    mass: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum End {
    Ground,
    Block(usize),
}

#[derive(Clone, Copy, Debug)]
struct BondDef {
    ends: [End; 2],
    at: [f32; 3],
}

struct Layout {
    blocks: Vec<Block>,
    bonds: Vec<BondDef>,
}

struct Dims {
    col_half: [f32; 3],
    slab_half: [f32; 3],
    level_h: f32,
}

fn dims(gap: f32) -> Dims {
    let s = (SPAN - gap) / 2.0;
    Dims {
        col_half: [COL_HALF, COL_H / 2.0, COL_HALF],
        slab_half: [s, SLAB_T / 2.0, s],
        level_h: COL_H + SLAB_T + 2.0 * gap,
    }
}

fn per_level(k: u32) -> usize {
    (k * k + (k - 1) * (k - 1)) as usize
}

fn col_index(k: u32, level: u32, i: u32, j: u32) -> usize {
    level as usize * per_level(k) + (i * k + j) as usize
}

fn slab_index(k: u32, level: u32, a: u32, b: u32) -> usize {
    level as usize * per_level(k) + (k * k + a * (k - 1) + b) as usize
}

/// A tower of `floors` levels, each `k`Г—`k` columns topped by `(k-1)ВІ` slabs (one per bay),
/// with `gap` metres between welded faces. Origin is the corner column's foot.
fn layout(k: u32, floors: u32, gap: f32, origin: [f32; 2], col_mass_mult: f32) -> Layout {
    let d = dims(gap);
    let col_mass = DENSITY * 8.0 * d.col_half[0] * d.col_half[1] * d.col_half[2] * col_mass_mult;
    let slab_mass = DENSITY * 8.0 * d.slab_half[0] * d.slab_half[1] * d.slab_half[2];
    let mut blocks = Vec::new();
    for level in 0..floors {
        let base = level as f32 * d.level_h;
        for i in 0..k {
            for j in 0..k {
                blocks.push(Block {
                    kind: Kind::Column,
                    level,
                    centre: [
                        origin[0] + i as f32 * SPAN,
                        base + gap + COL_H / 2.0,
                        origin[1] + j as f32 * SPAN,
                    ],
                    mass: col_mass,
                });
            }
        }
        for a in 0..k - 1 {
            for b in 0..k - 1 {
                blocks.push(Block {
                    kind: Kind::Slab,
                    level,
                    centre: [
                        origin[0] + (a as f32 + 0.5) * SPAN,
                        base + gap + COL_H + gap + SLAB_T / 2.0,
                        origin[1] + (b as f32 + 0.5) * SPAN,
                    ],
                    mass: slab_mass,
                });
            }
        }
    }
    let mut bonds = Vec::new();
    for level in 0..floors {
        let base = level as f32 * d.level_h;
        let col_top = base + gap + COL_H;
        let slab_top = col_top + gap + SLAB_T;
        if level == 0 {
            for i in 0..k {
                for j in 0..k {
                    let c = &blocks[col_index(k, 0, i, j)];
                    bonds.push(BondDef {
                        ends: [End::Ground, End::Block(col_index(k, 0, i, j))],
                        at: [c.centre[0], gap / 2.0, c.centre[2]],
                    });
                }
            }
        }
        for a in 0..k - 1 {
            for b in 0..k - 1 {
                let s = slab_index(k, level, a, b);
                for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    let (i, j) = (a + di, b + dj);
                    let c = col_index(k, level, i, j);
                    let cc = blocks[c].centre;
                    let sx = if di == 0 { 0.1 } else { -0.1 };
                    let sz = if dj == 0 { 0.1 } else { -0.1 };
                    bonds.push(BondDef {
                        ends: [End::Block(c), End::Block(s)],
                        at: [cc[0] + sx, col_top + gap / 2.0, cc[2] + sz],
                    });
                    if level + 1 < floors {
                        let up = col_index(k, level + 1, i, j);
                        bonds.push(BondDef {
                            ends: [End::Block(s), End::Block(up)],
                            at: [cc[0] + sx, slab_top + gap / 2.0, cc[2] + sz],
                        });
                    }
                }
                let sc = blocks[s].centre;
                if a + 1 < k - 1 {
                    bonds.push(BondDef {
                        ends: [End::Block(s), End::Block(slab_index(k, level, a + 1, b))],
                        at: [sc[0] + SPAN / 2.0, sc[1], sc[2]],
                    });
                }
                if b + 1 < k - 1 {
                    bonds.push(BondDef {
                        ends: [End::Block(s), End::Block(slab_index(k, level, a, b + 1))],
                        at: [sc[0], sc[1], sc[2] + SPAN / 2.0],
                    });
                }
            }
        }
    }
    Layout { blocks, bonds }
}

// ---------------------------------------------------------------------------------------------
// World

fn workers(o: &Opts) -> String {
    let ap = std::thread::available_parallelism().map_or(2, |n| n.get()) as u32;
    match o.threads.as_str() {
        "st" => "single_threaded".into(),
        "max" => format!("{}", ap.saturating_sub(1).max(1)),
        n => n.into(),
    }
}

fn new_world(o: &Opts, max_bodies: u32) -> Res<PhysicsWorld> {
    let mut s = WorldSettings::default()
        .max_bodies(max_bodies)
        .max_body_pairs(1 << 19)
        .max_contact_constraints(1 << 18)
        .temp_allocator_size(512 << 20)
        .velocity_steps(o.vel)
        .position_steps(o.pos);
    let w = workers(o);
    s = if w == "single_threaded" {
        s.single_threaded()
    } else {
        s.worker_threads(w.parse()?)
    };
    Ok(PhysicsWorld::new(s)?)
}

fn ground(world: &mut PhysicsWorld) -> Res<BodyId> {
    let shape = Shape::new_box(Vec3::new(400.0, 0.5, 400.0))?;
    Ok(world.create_body(
        &shape,
        &BodySettings::new_static().position(RVec3::new(0.0, -0.5, 0.0)),
    )?)
}

struct Shapes {
    column: Shape,
    slab: Shape,
}

fn shapes(gap: f32) -> Res<Shapes> {
    let d = dims(gap);
    Ok(Shapes {
        column: Shape::new_box(Vec3::from(d.col_half))?,
        slab: Shape::new_box(Vec3::from(d.slab_half))?,
    })
}

struct Tower {
    layout: Layout,
    bodies: Vec<Option<BodyId>>,
    bonds: Vec<Option<ConstraintId<FixedConstraint>>>,
}

fn rv(p: [f32; 3]) -> RVec3 {
    RVec3::new(p[0], p[1], p[2])
}

fn len(v: Vec3) -> f32 {
    (v.x * v.x + v.y * v.y + v.z * v.z).sqrt()
}

fn weld(
    world: &mut PhysicsWorld,
    a: BodyId,
    b: BodyId,
    at: [f32; 3],
) -> Res<ConstraintId<FixedConstraint>> {
    let s =
        FixedConstraintSettings::new(rv(at), Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0));
    Ok(world.create_constraint(a, b, &s)?)
}

fn spawn_tower(
    world: &mut PhysicsWorld,
    ground: BodyId,
    layout: Layout,
    sh: &Shapes,
    sleep: bool,
) -> Res<Tower> {
    let mut bodies = Vec::with_capacity(layout.blocks.len());
    for b in &layout.blocks {
        let shape = match b.kind {
            Kind::Column => &sh.column,
            Kind::Slab => &sh.slab,
        };
        let s = BodySettings::new_dynamic()
            .position(rv(b.centre))
            .mass(b.mass)
            .allow_sleeping(sleep);
        bodies.push(Some(world.create_body(shape, &s)?));
    }
    let mut bonds = Vec::with_capacity(layout.bonds.len());
    for bd in &layout.bonds {
        let id = |e: End| match e {
            End::Ground => ground,
            End::Block(i) => bodies[i].unwrap(),
        };
        bonds.push(Some(weld(world, id(bd.ends[0]), id(bd.ends[1]), bd.at)?));
    }
    Ok(Tower {
        layout,
        bodies,
        bonds,
    })
}

// ---------------------------------------------------------------------------------------------
// Measurement helpers

#[derive(Default)]
struct Times(Vec<f64>);

impl Times {
    fn push(&mut self, ms: f64) {
        self.0.push(ms);
    }
    fn mean(&self) -> f64 {
        if self.0.is_empty() {
            return 0.0;
        }
        self.0.iter().sum::<f64>() / self.0.len() as f64
    }
    fn pct(&self, p: f64) -> f64 {
        if self.0.is_empty() {
            return 0.0;
        }
        let mut v = self.0.clone();
        v.sort_by(|a, b| a.total_cmp(b));
        let i = ((p * v.len() as f64).ceil() as usize).clamp(1, v.len()) - 1;
        v[i]
    }
    fn max(&self) -> f64 {
        self.0.iter().cloned().fold(0.0, f64::max)
    }
    fn fmt(&self) -> String {
        format!(
            "mean={:.3} p95={:.3} max={:.3}",
            self.mean(),
            self.pct(0.95),
            self.max()
        )
    }
}

fn timed_step(world: &mut PhysicsWorld, times: &mut Times, incomplete: &mut u32) -> Res<()> {
    let t = Instant::now();
    let report = world.step_with_collision_steps(DT, SUBSTEPS.load(Ordering::Relaxed))?;
    times.push(t.elapsed().as_secs_f64() * 1e3);
    if !report.is_complete() {
        *incomplete += 1;
    }
    Ok(())
}

struct Sample {
    active: usize,
    max_speed: f32,
    max_disp: f32,
    non_finite: bool,
}

fn sample(world: &PhysicsWorld, t: &Tower) -> Res<Sample> {
    let mut s = Sample {
        active: 0,
        max_speed: 0.0,
        max_disp: 0.0,
        non_finite: false,
    };
    for (i, b) in t.bodies.iter().enumerate() {
        let Some(id) = b else { continue };
        let body = world.body(*id)?;
        let p = body.position();
        let v = body.linear_velocity();
        if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite() && len(v).is_finite()) {
            s.non_finite = true;
            continue;
        }
        if body.is_active() {
            s.active += 1;
        }
        s.max_speed = s.max_speed.max(len(v));
        let c = t.layout.blocks[i].centre;
        let d = ((p.x - c[0]).powi(2) + (p.y - c[1]).powi(2) + (p.z - c[2]).powi(2)).sqrt();
        s.max_disp = s.max_disp.max(d);
    }
    Ok(s)
}

/// Sag of the top level's slabs (design y - actual y), mean and max, mm; max horizontal drift of
/// any block, mm.
fn sag(world: &PhysicsWorld, t: &Tower) -> Res<(f32, f32, f32)> {
    let top = t.layout.blocks.iter().map(|b| b.level).max().unwrap_or(0);
    let (mut sum, mut n, mut max, mut drift) = (0.0, 0, 0.0_f32, 0.0_f32);
    for (i, b) in t.layout.blocks.iter().enumerate() {
        let Some(id) = t.bodies[i] else { continue };
        let p = world.body(id)?.position();
        drift = drift.max(((p.x - b.centre[0]).powi(2) + (p.z - b.centre[2]).powi(2)).sqrt());
        if b.level == top && b.kind == Kind::Slab {
            let s = b.centre[1] - p.y;
            sum += s;
            n += 1;
            max = max.max(s);
        }
    }
    Ok((sum / n.max(1) as f32 * 1e3, max * 1e3, drift * 1e3))
}

/// Force (N) and torque (NВ·m) of each bond over the last step; `None` for removed bonds.
fn bond_loads(world: &PhysicsWorld, t: &Tower) -> Res<Vec<Option<(f32, f32)>>> {
    let mut out = Vec::with_capacity(t.bonds.len());
    for b in &t.bonds {
        out.push(match b {
            Some(id) => {
                let c = world.constraint(*id)?;
                Some((
                    len(c.total_lambda_position()) / solve_dt(),
                    len(c.total_lambda_rotation()) / solve_dt(),
                ))
            }
            None => None,
        });
    }
    Ok(out)
}

/// Disables every intact bond whose force or torque exceeds its limit; returns how many.
fn break_overloaded(world: &mut PhysicsWorld, t: &Tower, limits: &[(f32, f32)]) -> Res<usize> {
    let mut broke = 0;
    for (i, b) in t.bonds.iter().enumerate() {
        let Some(id) = b else { continue };
        let c = world.constraint(*id)?;
        if !c.is_enabled() {
            continue;
        }
        let f = len(c.total_lambda_position()) / solve_dt();
        let tq = len(c.total_lambda_rotation()) / solve_dt();
        if f > limits[i].0 || tq > limits[i].1 {
            world.constraint_mut(*id)?.set_enabled(false);
            broke += 1;
        }
    }
    Ok(broke)
}

fn intact(world: &PhysicsWorld, t: &Tower) -> Res<usize> {
    let mut n = 0;
    for id in t.bonds.iter().flatten() {
        n += usize::from(world.constraint(*id)?.is_enabled());
    }
    Ok(n)
}

/// Removes block `i`: its bonds first, then its body.
fn remove_block(world: &mut PhysicsWorld, t: &mut Tower, i: usize) -> Res<()> {
    for (bi, bd) in t.layout.bonds.iter().enumerate() {
        if bd.ends.contains(&End::Block(i))
            && let Some(id) = t.bonds[bi].take()
        {
            world.remove_constraint(id)?;
        }
    }
    if let Some(id) = t.bodies[i].take() {
        world.remove_body(id)?;
    }
    Ok(())
}

fn print_header(cmd: &str, o: &Opts) {
    println!(
        "cmd={cmd} k={} floors={} gap={} vel={} pos={} workers={} sleep={} mult={} mode={} radius={} count={} which={} substeps={} col_mass={}",
        o.k,
        o.floors,
        o.gap,
        o.vel,
        o.pos,
        workers(o),
        o.sleep,
        o.mult,
        o.mode,
        o.radius,
        o.count,
        o.which,
        o.substeps,
        o.col_mass
    );
}

/// Settles `t` for `o.settle_s`; prints the settle metrics with `prefix`.
fn settle(world: &mut PhysicsWorld, towers: &[&Tower], o: &Opts, prefix: &str) -> Res<()> {
    let ticks = (o.settle_s * 60.0).round() as usize;
    let mut times = Times::default();
    let mut tail = Times::default();
    let mut incomplete = 0;
    let mut asleep_at = None;
    let mut tail_speed = 0.0_f32;
    let mut tail_active = 0;
    let mut non_finite = false;
    let mut max_disp = 0.0_f32;
    for tick in 0..ticks {
        let before = times.0.len();
        timed_step(world, &mut times, &mut incomplete)?;
        let mut active = 0;
        for t in towers {
            let s = sample(world, t)?;
            active += s.active;
            non_finite |= s.non_finite;
            max_disp = max_disp.max(s.max_disp);
            if tick + 60 >= ticks {
                tail_speed = tail_speed.max(s.max_speed);
            }
        }
        if tick + 60 >= ticks {
            tail.push(times.0[before]);
            tail_active = tail_active.max(active);
        }
        if active == 0 && asleep_at.is_none() {
            asleep_at = Some(tick + 1);
        }
        if active > 0 {
            asleep_at = None;
        }
    }
    let (sag_mean, sag_max, drift) = sag(world, towers[0])?;
    let mut max_f = 0.0_f32;
    let mut max_t = 0.0_f32;
    for t in towers {
        for (f, tq) in bond_loads(world, t)?.into_iter().flatten() {
            max_f = max_f.max(f);
            max_t = max_t.max(tq);
        }
    }
    println!("{prefix}settle_step_ms {}", times.fmt());
    println!(
        "{prefix}settle_last1s_step_ms {} max_active_last1s={tail_active}",
        tail.fmt()
    );
    println!(
        "{prefix}top_slab_sag_mm mean={sag_mean:.1} max={sag_max:.1} max_horizontal_drift_mm={drift:.1}"
    );
    println!(
        "{prefix}rest max_speed_last1s={tail_speed:.4} asleep_at_tick={} non_finite={non_finite} max_disp_m={max_disp:.3} blown_up={} incomplete_steps={incomplete}",
        asleep_at.map_or("never".to_string(), |t| t.to_string()),
        non_finite || max_disp > BLOWUP_DISTANCE
    );
    println!(
        "{prefix}bond_load_max force_kN={:.1} torque_kNm={:.1}",
        max_f / 1e3,
        max_t / 1e3
    );
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Scenarios

fn cmd_tower(o: &Opts) -> Res<()> {
    print_header("tower", o);
    let lay = layout(o.k, o.floors, o.gap, [0.0, 0.0], o.col_mass);
    let mut world = new_world(o, 65536)?;
    let g = ground(&mut world)?;
    let sh = shapes(o.gap)?;
    let t0 = Instant::now();
    let tower = spawn_tower(&mut world, g, lay, &sh, o.sleep)?;
    let build = t0.elapsed().as_secs_f64() * 1e3;
    let mass: f32 = tower.layout.blocks.iter().map(|b| b.mass).sum();
    println!(
        "bodies={} bonds={} mass_t={:.0} build_ms={build:.1} design_height_m={:.2}",
        tower.layout.blocks.len(),
        tower.layout.bonds.len(),
        mass / 1e3,
        o.floors as f32 * dims(o.gap).level_h
    );
    settle(&mut world, &[&tower], o, "")
}

/// Per-bond limits: `mult` Г— the settled load, with floors so lightly loaded bonds near the top
/// are not hair-trigger: a quarter of a slab's weight, and that force times one metre.
fn limits_from(loads: &[Option<(f32, f32)>], mult: f32, gap: f32) -> (Vec<(f32, f32)>, f32, f32) {
    let d = dims(gap);
    let slab_w = DENSITY * 8.0 * d.slab_half[0] * d.slab_half[1] * d.slab_half[2] * G;
    let f_floor = slab_w / 4.0;
    let t_floor = f_floor * 1.0;
    let l = loads
        .iter()
        .map(|x| match x {
            Some((f, t)) => (mult * f.max(f_floor), mult * t.max(t_floor)),
            None => (f32::INFINITY, f32::INFINITY),
        })
        .collect();
    (l, f_floor, t_floor)
}

fn removal_set(o: &Opts, t: &Tower) -> Vec<usize> {
    t.layout
        .blocks
        .iter()
        .enumerate()
        .filter(|(i, b)| {
            if o.mode == "none" || b.kind != Kind::Column || b.level != 0 {
                return false;
            }
            let i = (*i % per_level(o.k)) as u32 / o.k;
            o.mode == "all" || i < o.k / 2
        })
        .map(|(i, _)| i)
        .collect()
}

/// Follows the collapse for `o.collapse_s`; prints metrics with `prefix`.
fn follow(
    world: &mut PhysicsWorld,
    towers: &mut [Tower],
    limits: &[Vec<(f32, f32)>],
    o: &Opts,
    prefix: &str,
) -> Res<()> {
    let ticks = (o.collapse_s * 60.0).round() as usize;
    let mut times = Times::default();
    let mut check = Times::default();
    let mut incomplete = 0;
    let mut max_active = 0;
    let mut breaks = 0;
    let mut first_break = None;
    let mut peak_breaks = 0;
    let mut non_finite = false;
    let mut max_speed = 0.0_f32;
    let mut quiet_at = None;
    let mut worst_tick = (0, 0.0, 0);
    for tick in 0..ticks {
        timed_step(world, &mut times, &mut incomplete)?;
        if tick < 3 || tick == 30 || tick == 120 {
            // Diagnostics: the most loaded intact bond against its limit, before breaking.
            let mut worst = (0.0_f32, 0usize, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            let mut over = 0;
            for (t, l) in towers.iter().zip(limits) {
                for (i, x) in bond_loads(world, t)?.into_iter().enumerate() {
                    let Some((f, tq)) = x else { continue };
                    if !world.constraint(t.bonds[i].unwrap())?.is_enabled() {
                        continue;
                    }
                    let r = (f / l[i].0).max(tq / l[i].1);
                    over += usize::from(r > 1.0);
                    if r > worst.0 {
                        worst = (r, i, f, l[i].0, tq, l[i].1);
                    }
                }
            }
            println!(
                "{prefix}diag tick={} over_limit={over} worst_ratio={:.2} bond={} force_kN={:.1}/{:.1} torque_kNm={:.1}/{:.1}",
                tick + 1,
                worst.0,
                worst.1,
                worst.2 / 1e3,
                worst.3 / 1e3,
                worst.4 / 1e3,
                worst.5 / 1e3
            );
        }
        let c0 = Instant::now();
        let mut n = 0;
        for (t, l) in towers.iter().zip(limits) {
            n += break_overloaded(world, t, l)?;
        }
        check.push(c0.elapsed().as_secs_f64() * 1e3);
        if n > 0 && first_break.is_none() {
            first_break = Some(tick + 1);
        }
        breaks += n;
        peak_breaks = peak_breaks.max(n);
        let mut active = 0;
        for t in towers.iter() {
            let s = sample(world, t)?;
            active += s.active;
            non_finite |= s.non_finite;
            max_speed = max_speed.max(s.max_speed);
        }
        max_active = max_active.max(active);
        let last = *times.0.last().unwrap();
        if last > worst_tick.1 {
            worst_tick = (tick + 1, last, active);
        }
        if active == 0 && quiet_at.is_none() {
            quiet_at = Some(tick + 1);
        }
    }
    let mut left = 0;
    let mut total = 0;
    for t in towers.iter() {
        left += intact(world, t)?;
        total += t.bonds.iter().flatten().count();
    }
    println!("{prefix}collapse_step_ms {}", times.fmt());
    println!(
        "{prefix}collapse_worst_tick tick={} ms={:.3} active_then={}",
        worst_tick.0, worst_tick.1, worst_tick.2
    );
    println!("{prefix}break_check_ms {}", check.fmt());
    println!(
        "{prefix}collapse max_active={max_active} incomplete_steps={incomplete} non_finite={non_finite} max_speed={max_speed:.2} quiet_at_tick={}",
        quiet_at.map_or("never".to_string(), |t| t.to_string())
    );
    println!(
        "{prefix}breaks total={breaks} first_at_tick={} peak_per_step={peak_breaks} intact_after={left}/{total}",
        first_break.map_or("none".to_string(), |t| t.to_string())
    );
    Ok(())
}

fn cmd_collapse(o: &Opts) -> Res<()> {
    print_header("collapse", o);
    let lay = layout(o.k, o.floors, o.gap, [0.0, 0.0], o.col_mass);
    let mut world = new_world(o, 65536)?;
    let g = ground(&mut world)?;
    let sh = shapes(o.gap)?;
    let mut tower = spawn_tower(&mut world, g, lay, &sh, o.sleep)?;
    println!(
        "bodies={} bonds={}",
        tower.layout.blocks.len(),
        tower.layout.bonds.len()
    );
    settle(&mut world, &[&tower], o, "pre_")?;
    let loads = bond_loads(&world, &tower)?;
    let (limits, ff, tf) = limits_from(&loads, o.mult, o.gap);
    println!(
        "limit_floor force_kN={:.1} torque_kNm={:.1}",
        ff / 1e3,
        tf / 1e3
    );
    let remove = removal_set(o, &tower);
    let t0 = Instant::now();
    for &i in &remove {
        remove_block(&mut world, &mut tower, i)?;
    }
    for id in tower.bodies.iter().flatten() {
        world.body_mut(*id)?.activate();
    }
    println!(
        "removed_columns={} remove_and_wake_ms={:.3}",
        remove.len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    let mut towers = [tower];
    follow(&mut world, &mut towers, &[limits], o, "")
}

fn cmd_multi(o: &Opts) -> Res<()> {
    print_header("multi", o);
    let side = (o.count as f32).sqrt().ceil() as u32;
    let mut world = new_world(o, 1 << 20)?;
    let g = ground(&mut world)?;
    let sh = shapes(o.gap)?;
    let mut towers = Vec::new();
    let t0 = Instant::now();
    for n in 0..o.count {
        let origin = [
            (n % side) as f32 * o.spacing - side as f32 * o.spacing / 2.0,
            (n / side) as f32 * o.spacing - side as f32 * o.spacing / 2.0,
        ];
        towers.push(spawn_tower(
            &mut world,
            g,
            layout(o.k, o.floors, o.gap, origin, o.col_mass),
            &sh,
            o.sleep,
        )?);
    }
    let bodies: usize = towers.iter().map(|t| t.bodies.len()).sum();
    let bonds: usize = towers.iter().map(|t| t.bonds.len()).sum();
    println!(
        "towers={} bodies={bodies} bonds={bonds} build_ms={:.1}",
        o.count,
        t0.elapsed().as_secs_f64() * 1e3
    );
    let refs: Vec<&Tower> = towers.iter().collect();
    settle(&mut world, &refs, o, "pre_")?;
    let mut limits = Vec::new();
    for t in &towers {
        limits.push(limits_from(&bond_loads(&world, t)?, o.mult, o.gap).0);
    }
    let pick = if o.which == "one" { 1 } else { towers.len() };
    for t in towers.iter_mut().take(pick) {
        for i in removal_set(o, t) {
            remove_block(&mut world, t, i)?;
        }
        for id in t.bodies.iter().flatten() {
            world.body_mut(*id)?.activate();
        }
    }
    println!("collapsing_towers={pick}");
    follow(&mut world, &mut towers, &limits, o, "")
}

/// Variant C proxy: the tower is one static body with a mutable compound shape; a damage sphere
/// around a corner column at `zone_level` turns into dynamic bodies with bonds, welded to the
/// static remainder at its edge.
fn cmd_compound(o: &Opts) -> Res<()> {
    print_header("compound", o);
    let lay = layout(o.k, o.floors, o.gap, [0.0, 0.0], o.col_mass);
    let mut world = new_world(o, 65536)?;
    let g = ground(&mut world)?;
    let sh = shapes(o.gap)?;

    let t0 = Instant::now();
    let children: Vec<CompoundChild<'_>> = lay
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| CompoundChild {
            shape: match b.kind {
                Kind::Column => &sh.column,
                Kind::Slab => &sh.slab,
            },
            position: Vec3::from(b.centre),
            rotation: Quat::IDENTITY,
            user_data: i as u32,
        })
        .collect();
    let mut editor = MutableCompound::from_children(&children)?;
    let t_editor = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let shape = editor.to_shape()?;
    let t_publish = t1.elapsed().as_secs_f64() * 1e3;
    let t2 = Instant::now();
    let building = world.create_body(&shape, &BodySettings::new_static())?;
    let t_create = t2.elapsed().as_secs_f64() * 1e3;
    drop(children);
    println!(
        "children={} build_editor_ms={t_editor:.3} to_shape_ms={t_publish:.3} create_static_ms={t_create:.3}",
        lay.blocks.len()
    );

    let mut idle = Times::default();
    let mut incomplete = 0;
    for _ in 0..300 {
        timed_step(&mut world, &mut idle, &mut incomplete)?;
    }
    println!("static_step_ms {}", idle.fmt());

    // The damage zone.
    let d = dims(o.gap);
    let centre = [0.0, o.zone_level as f32 * d.level_h + COL_H / 2.0, 0.0];
    let in_zone: Vec<bool> = lay
        .blocks
        .iter()
        .map(|b| {
            let r2 = (0..3)
                .map(|a| (b.centre[a] - centre[a]).powi(2))
                .sum::<f32>();
            r2 <= o.radius * o.radius
        })
        .collect();
    let zone: Vec<usize> = (0..lay.blocks.len()).filter(|&i| in_zone[i]).collect();

    let s0 = Instant::now();
    for &i in zone.iter().rev() {
        editor.remove_shape(i as u32)?;
    }
    let t_remove = s0.elapsed().as_secs_f64() * 1e3;
    let s1 = Instant::now();
    let shape = editor.to_shape()?;
    let t_publish2 = s1.elapsed().as_secs_f64() * 1e3;
    let s2 = Instant::now();
    world
        .body_mut(building)?
        .set_shape(&shape, None, Activation::DontActivate)?;
    let t_set = s2.elapsed().as_secs_f64() * 1e3;
    let s3 = Instant::now();
    let mut bodies: Vec<Option<BodyId>> = vec![None; lay.blocks.len()];
    for &i in &zone {
        let b = &lay.blocks[i];
        let shape = match b.kind {
            Kind::Column => &sh.column,
            Kind::Slab => &sh.slab,
        };
        let s = BodySettings::new_dynamic()
            .position(rv(b.centre))
            .mass(b.mass)
            .allow_sleeping(o.sleep);
        bodies[i] = Some(world.create_body(shape, &s)?);
    }
    let t_bodies = s3.elapsed().as_secs_f64() * 1e3;
    let s4 = Instant::now();
    let mut zone_bonds = 0;
    let mut edge_bonds = 0;
    let mut bond_ids = Vec::new();
    let mut bond_defs = Vec::new();
    for bd in &lay.bonds {
        let zoned = |e: End| matches!(e, End::Block(i) if in_zone[i]);
        let (za, zb) = (zoned(bd.ends[0]), zoned(bd.ends[1]));
        if !za && !zb {
            continue;
        }
        let id = |e: End| match e {
            End::Ground => g,
            End::Block(i) => bodies[i].unwrap_or(building),
        };
        bond_ids.push(Some(weld(
            &mut world,
            id(bd.ends[0]),
            id(bd.ends[1]),
            bd.at,
        )?));
        bond_defs.push(*bd);
        if za && zb {
            zone_bonds += 1;
        } else {
            edge_bonds += 1;
        }
    }
    let t_bonds = s4.elapsed().as_secs_f64() * 1e3;
    println!(
        "zone radius={} blocks={} zone_bonds={zone_bonds} edge_bonds={edge_bonds} remaining_children={}",
        o.radius,
        zone.len(),
        editor.sub_shape_count()
    );
    println!(
        "switch_ms remove_children={t_remove:.3} to_shape={t_publish2:.3} set_shape={t_set:.3} create_bodies={t_bodies:.3} create_bonds={t_bonds:.3} total={:.3}",
        t_remove + t_publish2 + t_set + t_bodies + t_bonds
    );

    // The zone as a tower view for the samplers.
    let view = Tower {
        layout: Layout {
            blocks: lay.blocks.clone(),
            bonds: bond_defs,
        },
        bodies: bodies.clone(),
        bonds: bond_ids,
    };
    let mut after = Times::default();
    let mut first10_speed = 0.0_f32;
    let mut first_disp = 0.0_f32;
    let mut incomplete = 0;
    for tick in 0..120 {
        timed_step(&mut world, &mut after, &mut incomplete)?;
        let s = sample(&world, &view)?;
        if tick == 0 {
            first_disp = s.max_disp;
        }
        if tick < 10 {
            first10_speed = first10_speed.max(s.max_speed);
        }
    }
    let s = sample(&world, &view)?;
    println!(
        "after_switch_step_ms first={:.3} {}",
        after.0[0],
        after.fmt()
    );
    println!(
        "jerk first_step_disp_mm={:.2} max_speed_first10={:.4} disp_after_2s_mm={:.2} active_after_2s={} non_finite={} incomplete_steps={incomplete}",
        first_disp * 1e3,
        first10_speed,
        s.max_disp * 1e3,
        s.active,
        s.non_finite
    );

    // An island turned into one dynamic compound body (the "torn-off island" path).
    let i0 = Instant::now();
    let island: Vec<CompoundChild<'_>> = zone
        .iter()
        .map(|&i| {
            let b = &lay.blocks[i];
            CompoundChild {
                shape: match b.kind {
                    Kind::Column => &sh.column,
                    Kind::Slab => &sh.slab,
                },
                position: Vec3::from(b.centre),
                rotation: Quat::IDENTITY,
                user_data: i as u32,
            }
        })
        .collect();
    let island_shape = Shape::new_compound(&island)?;
    let mass: f32 = zone.iter().map(|&i| lay.blocks[i].mass).sum();
    let ib = world.create_body(
        &island_shape,
        &BodySettings::new_dynamic()
            .position(RVec3::new(200.0, 50.0, 200.0))
            .mass(mass),
    )?;
    println!(
        "island_compound children={} build_and_create_ms={:.3}",
        island.len(),
        i0.elapsed().as_secs_f64() * 1e3
    );
    world.remove_body(ib)?;
    Ok(())
}

fn main() -> Res<()> {
    let (cmd, o) = parse()?;
    SUBSTEPS.store(o.substeps, Ordering::Relaxed);
    match cmd.as_str() {
        "tower" => cmd_tower(&o),
        "collapse" => cmd_collapse(&o),
        "compound" => cmd_compound(&o),
        "multi" => cmd_multi(&o),
        _ => Err(format!("unknown command {cmd}").into()),
    }
}
