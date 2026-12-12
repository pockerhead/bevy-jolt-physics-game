//! Bond solver: conjugate gradient on the normal equations (CGNR) over 6-DOF bond unknowns.
//!
//! Method, operator and scaling follow NVIDIA Blast's stress solver (`stress.cpp` `prepare` and
//! `solve`, `math/cgnr.h`, `bond.h`; NVIDIA Blast, Copyright (c) 2022-2024 NVIDIA Corporation, BSD
//! 3-Clause licence: redistribution with or without modification is permitted provided the copyright
//! notice, the conditions and the disclaimer are retained; the names of NVIDIA and its contributors
//! may not be used to endorse derived products). It solves `B x = b` with `B = I^-1/2 C`, `C` the
//! bond-to-node coupling with offsets scaled by the length scale, `I` the node masses and scalar
//! inertias scaled by the mass scale, and `b = -I^-1/2 F` from the node loads. Differences from
//! Blast, all deliberate:
//! - real masses (`equalizeMasses = false`) and bond centroids (`centerBonds = false`): ExtStress
//!   turns both on (`NvBlastExtStressSolver.cpp:120-125`);
//! - the hot state (`x` in scaled units, `r`, `p`, `|z_last|²`) is never rescaled: Blast rescales `x`
//!   in and out on every call (`stress.cpp:197-209, 234-240`), which changes `f32` bits, so a resumed
//!   solve would differ from an uninterrupted one. Physical values are a derived output;
//! - dot products accumulate in `f64` for any storage scalar; loops run in a fixed order;
//! - [`Variant::StiffnessWeighted`] adds per-bond column weights so the minimum-norm solution is
//!   the minimum complementary energy one;
//! - the `*Jacobi` variants replace the mass rows `I^-1/2` by Jacobi rows: `diag(K)^-1/2` or,
//!   block-Jacobi, `L^-1` with `L Lᵀ` the node's 6x6 block of `K = C W² Cᵀ`. On a grounded
//!   component the system `C W y = -F` is consistent, so an invertible row scaling leaves its
//!   minimum-norm solution unchanged and only changes the convergence of CGNR. A free component's
//!   mass-row least-squares solution is the minimum-norm solution of `C W y = -F'`, `F'` the load
//!   minus the inertia of the component's rigid acceleration in the mass metric (inertia relief);
//!   the Jacobi variants subtract it explicitly ([`inertia_relief`]) and solve that consistent
//!   system.

use crate::AngLin6;
use crate::graph::StressGraph;
use crate::rows::{RowScale, inertia_relief, inverse_cholesky, packed_index, recip_sqrt};
use std::fmt::Debug;
use std::ops::{Add, Mul, Neg, Sub};

/// Storage scalar of the solver: `f32` at runtime, `f64` for references.
pub trait Scalar:
    Copy
    + Debug
    + Default
    + PartialEq
    + Send
    + Sync
    + 'static
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
{
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
}

impl Scalar for f32 {
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

impl Scalar for f64 {
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_f64(self) -> f64 {
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
pub enum Variant {
    /// Blast's metric: unit column weights.
    Blast,
    /// Column weights `K^1/2` per bond and mode (axial and shear `A/L`, bending `I/L`, torsion
    /// `J_p/L`, `L` the distance between the two node centres of mass): the weighted minimum norm is
    /// the minimum complementary energy.
    StiffnessWeighted,
    /// [`Variant::Blast`]'s solution with Jacobi rows on grounded components.
    BlastJacobi,
    /// [`Variant::StiffnessWeighted`]'s solution with Jacobi rows on grounded components.
    StiffnessJacobi,
    /// [`Variant::Blast`]'s solution with 6x6 block-Jacobi rows (per node) on grounded components.
    BlastBlockJacobi,
    /// [`Variant::StiffnessWeighted`]'s solution with 6x6 block-Jacobi rows on grounded components.
    StiffnessBlockJacobi,
    /// [`Variant::StiffnessWeighted`]'s solution by a sparse Cholesky factorization of the node
    /// stiffness matrix ([`crate::direct`]) where an epoch is solved ([`crate::GravitySolve`]);
    /// a CGNR [`Solver`] given this variant runs [`Variant::StiffnessBlockJacobi`].
    StiffnessDirect,
}

/// Row scaling of the nodes of grounded components.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rows {
    /// Blast's `I^-1/2` everywhere.
    Mass,
    /// `diag(C W² Cᵀ)^-1/2`.
    Jacobi,
    /// `L^-1` with `L Lᵀ` the node's 6x6 block of `C W² Cᵀ`.
    BlockJacobi,
}

impl Variant {
    pub const ALL: [Variant; 7] = [
        Variant::Blast,
        Variant::StiffnessWeighted,
        Variant::BlastJacobi,
        Variant::StiffnessJacobi,
        Variant::BlastBlockJacobi,
        Variant::StiffnessBlockJacobi,
        Variant::StiffnessDirect,
    ];

    /// Stiffness column weights (else unit weights).
    pub fn stiffness_weighted(self) -> bool {
        matches!(
            self,
            Variant::StiffnessWeighted
                | Variant::StiffnessJacobi
                | Variant::StiffnessBlockJacobi
                | Variant::StiffnessDirect
        )
    }

    /// Solved by the sparse direct solver.
    pub fn direct(self) -> bool {
        self == Variant::StiffnessDirect
    }

    /// Row scaling on grounded components (ungrounded ones always keep the mass rows).
    pub fn rows(self) -> Rows {
        match self {
            Variant::Blast | Variant::StiffnessWeighted => Rows::Mass,
            Variant::BlastJacobi | Variant::StiffnessJacobi => Rows::Jacobi,
            Variant::BlastBlockJacobi
            | Variant::StiffnessBlockJacobi
            | Variant::StiffnessDirect => Rows::BlockJacobi,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Start<'a> {
    /// `x = 0`.
    Cold,
    /// From the solver's current `x` (kept over removals, zero for new bonds).
    Warm,
    /// From given physical bond values, one per graph bond.
    WarmFrom(&'a [AngLin6]),
    /// Resume the previous call's iteration. Falls back to [`Start::Warm`] if the system changed
    /// since (Blast `m_can_resume`).
    Hot,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveReport {
    pub iterations: u32,
    /// `|B^T r| / |b|` at the last convergence check (0 if `b = 0`).
    pub relative_residual: f64,
    pub converged: bool,
    /// The call resumed the previous one.
    pub hot: bool,
}

/// `[ang.x, ang.y, ang.z, lin.x, lin.y, lin.z]`.
type E<S> = [S; 6];

#[derive(Clone, Debug)]
pub(crate) struct Coupling<S> {
    pub(crate) a: usize,
    /// Row of the other end; the anchor row is `node_count`.
    pub(crate) b: usize,
    /// Scaled offsets `(c - x) / length`.
    pub(crate) offset_a: [S; 3],
    pub(crate) offset_b: [S; 3],
    /// Column weights, angular per axis and linear.
    pub(crate) weight_ang: [S; 3],
    pub(crate) weight_lin: S,
}

/// The coupling of every bond of `graph` (ascending id) in the scaled units of its scales, with
/// stiffness column weights if `stiffness` (else unit weights).
pub(crate) fn couplings<S: Scalar>(graph: &StressGraph, stiffness: bool) -> Vec<Coupling<S>> {
    let scales = graph.scales();
    let anchor = graph.node_count();
    let recip_length = 1.0 / scales.length;
    let nodes = graph.nodes();
    graph
        .bonds()
        .iter()
        .map(|bond| {
            let xa = nodes[bond.a as usize].com;
            let offset_a = bond.centroid - xa;
            // Blast `prepare`: a zero-mass end takes the mirrored offset of the massive one.
            let (b, offset_b, xb) = match bond.b {
                Some(b) => {
                    let xb = nodes[b as usize].com;
                    (b as usize, bond.centroid - xb, xb)
                }
                None => (anchor, xa - bond.centroid, 2.0 * bond.centroid - xa),
            };
            let (weight_ang, weight_lin) = if stiffness {
                stiffness_weights(bond, (xb - xa).length(), scales)
            } else {
                ([1.0; 3], 1.0)
            };
            Coupling {
                a: bond.a as usize,
                b,
                offset_a: dvec(offset_a * recip_length),
                offset_b: dvec(offset_b * recip_length),
                weight_ang: weight_ang.map(S::from_f64),
                weight_lin: S::from_f64(weight_lin),
            }
        })
        .collect()
}

#[derive(Clone, Debug)]
pub struct Solver<S: Scalar> {
    variant: Variant,
    stamp: u64,
    ids: Vec<u32>,
    length: f64,
    mass: f64,
    /// Row scaling; zero for dead nodes and the anchor.
    rows: RowScale<S>,
    couplings: Vec<Coupling<S>>,
    rhs: Vec<E<S>>,
    rhs_sq: f64,
    x: Vec<E<S>>,
    r: Vec<E<S>>,
    p: Vec<E<S>>,
    z: Vec<E<S>>,
    s: Vec<E<S>>,
    scratch: Vec<E<S>>,
    z_last_sq: f64,
    can_resume: bool,
}

fn cross<S: Scalar>(a: [S; 3], b: [S; 3]) -> [S; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn length_sq<S: Scalar>(v: &[E<S>]) -> f64 {
    let mut sum = 0.0;
    for e in v {
        for &c in e {
            let c = c.to_f64();
            sum += c * c;
        }
    }
    sum
}

fn dvec<S: Scalar>(v: glam::DVec3) -> [S; 3] {
    [S::from_f64(v.x), S::from_f64(v.y), S::from_f64(v.z)]
}

impl<S: Scalar> Solver<S> {
    pub fn new(graph: &StressGraph, variant: Variant) -> Self {
        let mut solver = Self {
            variant,
            stamp: 0,
            ids: Vec::new(),
            length: 1.0,
            mass: 1.0,
            rows: RowScale {
                diag: Vec::new(),
                blocks: Vec::new(),
            },
            couplings: Vec::new(),
            rhs: Vec::new(),
            rhs_sq: 0.0,
            x: Vec::new(),
            r: Vec::new(),
            p: Vec::new(),
            z: Vec::new(),
            s: Vec::new(),
            scratch: Vec::new(),
            z_last_sq: 0.0,
            can_resume: false,
        };
        solver.update(graph);
        solver
    }

    pub fn variant(&self) -> Variant {
        self.variant
    }

    /// Structure bond ids of the unknowns, ascending.
    pub fn bond_ids(&self) -> &[u32] {
        &self.ids
    }

    /// Brings the operator and the right-hand side in line with `graph`. `x` keeps the values of
    /// bonds still present (a removal restricts it) and starts new bonds at zero. Any change ends
    /// the hot state. A no-op while `graph` is unchanged.
    pub fn update(&mut self, graph: &StressGraph) {
        if graph.stamp() == self.stamp {
            return;
        }
        self.stamp = graph.stamp();
        self.can_resume = false;
        let scales = graph.scales();
        self.length = scales.length;
        self.mass = scales.mass;
        let rows = graph.node_count() + 1;
        let anchor = graph.node_count();

        let inertia_scale = scales.mass * scales.length * scales.length;
        let mut mass_rows = Vec::with_capacity(rows);
        for (i, node) in graph.nodes().iter().enumerate() {
            let live = graph.is_alive(i as u32);
            let ang = if live && node.inertia > 0.0 {
                (inertia_scale / node.inertia).sqrt()
            } else {
                0.0
            };
            let lin = if live && node.mass > 0.0 {
                (scales.mass / node.mass).sqrt()
            } else {
                0.0
            };
            mass_rows.push([ang, lin]);
        }
        mass_rows.push([0.0; 2]);

        let recip_length = 1.0 / scales.length;
        self.couplings = couplings(graph, self.variant.stiffness_weighted());

        // Jacobi rows for the nodes of grounded components, mass rows for the others.
        let kind = self.variant.rows();
        // Jacobi rows on every live node (free components get their loads relieved below).
        let jacobi: Vec<bool> = (0..rows)
            .map(|i| kind != Rows::Mass && i < anchor && graph.is_alive(i as u32))
            .collect();
        let blocks = if kind == Rows::BlockJacobi {
            node_blocks(rows, &self.couplings)
        } else {
            Vec::new()
        };
        let diagonals = if kind == Rows::Jacobi {
            node_diagonals(rows, &self.couplings)
        } else {
            Vec::new()
        };
        self.rows.diag.clear();
        self.rows.blocks.clear();
        for (i, [ang, lin]) in mass_rows.iter().enumerate() {
            let mass = [*ang, *ang, *ang, *lin, *lin, *lin];
            match kind {
                Rows::Mass => self.rows.diag.push(mass.map(S::from_f64)),
                Rows::Jacobi => {
                    let row = if jacobi[i] {
                        diagonals[i].map(recip_sqrt)
                    } else {
                        mass
                    };
                    self.rows.diag.push(row.map(S::from_f64));
                }
                Rows::BlockJacobi => {
                    let packed = if jacobi[i] {
                        inverse_cholesky(&blocks[i])
                    } else {
                        let mut packed = [0.0; 21];
                        for (k, m) in mass.iter().enumerate() {
                            packed[packed_index(k, k)] = *m;
                        }
                        packed
                    };
                    self.rows.blocks.push(packed.map(S::from_f64));
                }
            }
        }

        // Restrict x to the bonds still present (both id lists ascending).
        let ids: Vec<u32> = graph.bonds().iter().map(|b| b.id).collect();
        let zero = [S::from_f64(0.0); 6];
        let mut x = Vec::with_capacity(ids.len());
        let mut old = 0;
        for &id in &ids {
            while old < self.ids.len() && self.ids[old] < id {
                old += 1;
            }
            if old < self.ids.len() && self.ids[old] == id {
                x.push(self.x[old]);
            } else {
                x.push(zero);
            }
        }
        self.ids = ids;
        self.x = x;

        // b = -(I^1/2) v with v = F / m (Blast `solve`), in scaled units; with Jacobi rows
        // b = -R F_s, F_s = (T / (M L²), F / (M L)) the scaled load (the same value for mass rows).
        let mut loads = graph.node_loads();
        if kind != Rows::Mass {
            inertia_relief(graph, &mut loads);
        }
        let torque_unit = 1.0 / (scales.mass * scales.length * scales.length);
        let force_unit = recip_length / scales.mass;
        self.rhs.clear();
        for (i, node) in graph.nodes().iter().enumerate() {
            let load = loads[i];
            let row = if jacobi[i] {
                let t = load.torque * torque_unit;
                let f = load.force * force_unit;
                let scaled = [-t.x, -t.y, -t.z, -f.x, -f.y, -f.z].map(S::from_f64);
                self.rows.apply(i, scaled)
            } else {
                let [rs_ang, rs_lin] = mass_rows[i];
                let ang = if rs_ang > 0.0 {
                    -(load.torque / node.inertia) / rs_ang
                } else {
                    glam::DVec3::ZERO
                };
                let lin = if rs_lin > 0.0 {
                    -(load.force / node.mass) * (recip_length / rs_lin)
                } else {
                    glam::DVec3::ZERO
                };
                let [a0, a1, a2] = dvec::<S>(ang);
                let [l0, l1, l2] = dvec::<S>(lin);
                [a0, a1, a2, l0, l1, l2]
            };
            self.rhs.push(row);
        }
        self.rhs.push(zero);
        self.rhs_sq = length_sq(&self.rhs);

        let bonds = self.ids.len();
        self.r.resize(rows, zero);
        self.scratch.resize(rows, zero);
        self.s.resize(rows, zero);
        self.p.resize(bonds, zero);
        self.z.resize(bonds, zero);
    }

    /// Solves the system of `graph` (synced first) from `start`, at most `max_iterations` CG
    /// iterations, stopping when `|B^T r|² <= tolerance² |b|²` (Blast `cgnr.h`). A convergence check
    /// precedes every iteration; a call that spends its iterations without passing one reports
    /// `converged = false` (the next call's first check may pass).
    pub fn solve(
        &mut self,
        graph: &StressGraph,
        start: Start<'_>,
        max_iterations: u32,
        tolerance: f64,
    ) -> SolveReport {
        self.update(graph);
        let zero = [S::from_f64(0.0); 6];
        let hot = matches!(start, Start::Hot) && self.can_resume;
        if !hot {
            match start {
                Start::Cold => self.x.fill(zero),
                Start::WarmFrom(values) => {
                    assert_eq!(values.len(), self.x.len(), "one value per graph bond");
                    for (j, v) in values.iter().enumerate() {
                        self.x[j] = self.to_scaled(j, v.to_array());
                    }
                }
                Start::Warm | Start::Hot => {}
            }
            self.r.copy_from_slice(&self.rhs);
            if !matches!(start, Start::Cold) {
                rmul(
                    &self.couplings,
                    &self.rows,
                    &mut self.x,
                    &mut self.s,
                    Fold::default(),
                );
                for (r, s) in self.r.iter_mut().zip(&self.s) {
                    for k in 0..6 {
                        r[k] = r[k] - s[k];
                    }
                }
            }
        }
        let delta_sq = tolerance * tolerance * self.rhs_sq;
        let mut fresh = !hot;
        let mut iterations = 0;
        let mut converged = false;
        let mut z_sq = f64::NAN;
        // The step `x += mu p`, `r -= mu s` of an iteration is applied inside the next one's
        // passes (`r` in `lmul`'s row loop, `x` in `rmul`'s coupling loop, element by element with
        // the same operations), or after the loop: one pass over each vector per iteration.
        let mut step_r: Option<S> = None;
        let mut step_x: Option<S> = None;
        while iterations < max_iterations {
            z_sq = lmul(
                &self.couplings,
                &self.rows,
                &mut self.r,
                step_r.take().map(|mu| (mu, &self.s[..])),
                &mut self.scratch,
                &mut self.z,
            );
            if z_sq <= delta_sq {
                converged = true;
                break;
            }
            let beta = if fresh {
                fresh = false;
                None
            } else {
                Some(S::from_f64(z_sq / self.z_last_sq))
            };
            self.z_last_sq = z_sq;
            let s_sq = rmul(
                &self.couplings,
                &self.rows,
                &mut self.p,
                &mut self.s,
                Fold {
                    direction: Some((&self.z, beta)),
                    step: step_x.take().map(|mu| (mu, &mut self.x[..])),
                },
            );
            if s_sq <= 0.0 {
                break;
            }
            let mu = S::from_f64(z_sq / s_sq);
            step_r = Some(mu);
            step_x = Some(mu);
            iterations += 1;
        }
        if let Some(mu) = step_x {
            for (x, p) in self.x.iter_mut().zip(&self.p) {
                for k in 0..6 {
                    x[k] = x[k] + mu * p[k];
                }
            }
        }
        if let Some(mu) = step_r {
            for (r, s) in self.r.iter_mut().zip(&self.s) {
                for k in 0..6 {
                    r[k] = r[k] - mu * s[k];
                }
            }
        }
        // Resumable only once an iteration set up `p` and `|z_last|²` (a call that ran none from a
        // fresh start leaves nothing to resume).
        self.can_resume = !fresh;
        let relative_residual = if self.rhs_sq > 0.0 && z_sq.is_finite() {
            (z_sq / self.rhs_sq).sqrt()
        } else if self.rhs_sq > 0.0 {
            f64::NAN
        } else {
            0.0
        };
        SolveReport {
            iterations,
            relative_residual,
            converged,
            hot,
        }
    }

    fn to_scaled(&self, j: usize, v: [f64; 6]) -> E<S> {
        let c = &self.couplings[j];
        let lin_scale = self.length * self.mass * c.weight_lin.to_f64();
        let mut out = [S::from_f64(0.0); 6];
        for k in 0..3 {
            let ang_scale = self.length * self.length * self.mass * c.weight_ang[k].to_f64();
            out[k] = S::from_f64(v[k] / ang_scale);
            out[3 + k] = S::from_f64(v[3 + k] / lin_scale);
        }
        out
    }

    fn to_physical(&self, j: usize) -> [f64; 6] {
        let c = &self.couplings[j];
        let x = &self.x[j];
        let lin_scale = self.length * self.mass * c.weight_lin.to_f64();
        let mut out = [0.0; 6];
        for k in 0..3 {
            let ang_scale = self.length * self.length * self.mass * c.weight_ang[k].to_f64();
            out[k] = x[k].to_f64() * ang_scale;
            out[3 + k] = x[3 + k].to_f64() * lin_scale;
        }
        out
    }

    /// Physical bond values, one per graph bond (ascending id), `[ang, lin]` in N·m and N.
    pub fn impulses_f64(&self) -> Vec<[f64; 6]> {
        (0..self.x.len()).map(|j| self.to_physical(j)).collect()
    }

    pub fn impulses(&self) -> Vec<AngLin6> {
        (0..self.x.len())
            .map(|j| AngLin6::from_array(self.to_physical(j)))
            .collect()
    }

    /// `|r| / |b|` of the current iterate, `r = b - B x` the residual of the original (not the
    /// normal) equations, which CGNR keeps up to date (0 if `b = 0`).
    pub fn residual_ratio(&self) -> f64 {
        if self.rhs_sq > 0.0 {
            (length_sq(&self.r) / self.rhs_sq).sqrt()
        } else {
            0.0
        }
    }

    /// The scaled unknowns (the hot state's `x`).
    pub fn scaled(&self) -> &[[S; 6]] {
        &self.x
    }
}

/// `(angular weights per axis, linear weight)` of a bond for [`Variant::StiffnessWeighted`]:
/// `sqrt(k / k_ref)` with `k` = `A/L` (axial, shear), `I_e/L` (bending about an in-plane axis `e`),
/// `J_p/L` (torsion); the angular reference carries the length scale squared, matching the scaled
/// unknowns.
fn stiffness_weights(
    bond: &crate::graph::GraphBond,
    span: f64,
    scales: crate::graph::Scales,
) -> ([f64; 3], f64) {
    let span = span.max(1e-6);
    let (s1, s2) = (bond.size.x, bond.size.y);
    let area = bond.area;
    let axis = usize::from(bond.normal_axis);
    let others = match axis {
        0 => [1, 2],
        1 => [0, 2],
        _ => [0, 1],
    };
    let l = scales.length;
    let lin = (area / (span * l)).sqrt();
    let mut ang = [0.0; 3];
    // Bending about e1 varies the stress along e2: I = s1 s2³ / 12, and the converse.
    ang[others[0]] = (s1 * s2 * s2 * s2 / 12.0 / (span * l * l * l)).sqrt();
    ang[others[1]] = (s2 * s1 * s1 * s1 / 12.0 / (span * l * l * l)).sqrt();
    ang[axis] = (area * (s1 * s1 + s2 * s2) / 12.0 / (span * l * l * l)).sqrt();
    (ang, lin)
}

/// The 6x6 diagonal blocks of `K = C W² Cᵀ`, one per row. A bond end with scaled offset `o` adds
/// `G Gᵀ`, `G = [[diag(w_ang), w_lin [o]×], [0, w_lin I]]`: `diag(w_ang²) + w_lin² (|o|² I - o oᵀ)`
/// (angular), `w_lin² [o]×` (angular-linear) and `w_lin² I` (linear).
fn node_blocks<S: Scalar>(rows: usize, couplings: &[Coupling<S>]) -> Vec<[[f64; 6]; 6]> {
    let mut blocks = vec![[[0.0f64; 6]; 6]; rows];
    for c in couplings {
        let wl = c.weight_lin.to_f64();
        let wl2 = wl * wl;
        for (row, offset) in [(c.a, c.offset_a), (c.b, c.offset_b)] {
            let o = offset.map(S::to_f64);
            let o2 = o[0] * o[0] + o[1] * o[1] + o[2] * o[2];
            let cross = [[0.0, -o[2], o[1]], [o[2], 0.0, -o[0]], [-o[1], o[0], 0.0]];
            let m = &mut blocks[row];
            for i in 0..3 {
                let wa = c.weight_ang[i].to_f64();
                for j in 0..3 {
                    let identity = if i == j { 1.0 } else { 0.0 };
                    m[i][j] += wl2 * (o2 * identity - o[i] * o[j]) + identity * wa * wa;
                    m[i][3 + j] += wl2 * cross[i][j];
                    m[3 + j][i] += wl2 * cross[i][j];
                    m[3 + i][3 + j] += wl2 * identity;
                }
            }
        }
    }
    blocks
}

/// What [`rmul`] folds into its coupling loop, per column `j` before `x_j` is read: first
/// `step.1_j += step.0 x_j` (the previous CG step on the iterate, with the old direction), then
/// `x_j = z_j` (`direction` `(z, None)`) or `x_j = z_j + beta x_j` (`(z, Some(beta))`).
#[derive(Default)]
struct Fold<'a, S> {
    direction: Option<(&'a [E<S>], Option<S>)>,
    step: Option<(S, &'a mut [E<S>])>,
}

/// The diagonals of [`node_blocks`] (the Jacobi rows), the same operations per entry:
/// `w_ang² + w_lin² (|o|² - o_k²)` angular, `w_lin²` linear.
fn node_diagonals<S: Scalar>(rows: usize, couplings: &[Coupling<S>]) -> Vec<[f64; 6]> {
    let mut diagonals = vec![[0.0f64; 6]; rows];
    for c in couplings {
        let wl = c.weight_lin.to_f64();
        let wl2 = wl * wl;
        for (row, offset) in [(c.a, c.offset_a), (c.b, c.offset_b)] {
            let o = offset.map(S::to_f64);
            let o2 = o[0] * o[0] + o[1] * o[1] + o[2] * o[2];
            let d = &mut diagonals[row];
            for i in 0..3 {
                let wa = c.weight_ang[i].to_f64();
                d[i] += wl2 * (o2 - o[i] * o[i]) + wa * wa;
                d[3 + i] += wl2;
            }
        }
    }
    diagonals
}

/// `y = B x` (after the [`Fold`] updates of `x`): apply the column weights, the coupling, then the
/// row scaling. Returns `|y|²`, summed in [`length_sq`]'s order (the same bits), inside the row
/// loop so the serial f64 sum overlaps the row work.
fn rmul<S: Scalar>(
    couplings: &[Coupling<S>],
    rows: &RowScale<S>,
    x: &mut [E<S>],
    y: &mut [E<S>],
    mut fold: Fold<'_, S>,
) -> f64 {
    let zero = [S::from_f64(0.0); 6];
    y.fill(zero);
    for (j, (c, xj)) in couplings.iter().zip(x.iter_mut()).enumerate() {
        if let Some((mu, iterate)) = &mut fold.step {
            let it = &mut iterate[j];
            for k in 0..6 {
                it[k] = it[k] + *mu * xj[k];
            }
        }
        match fold.direction {
            Some((z, None)) => *xj = z[j],
            Some((z, Some(beta))) => {
                for k in 0..6 {
                    xj[k] = z[j][k] + beta * xj[k];
                }
            }
            None => {}
        }
        let xj = &*xj;
        let ang = [
            c.weight_ang[0] * xj[0],
            c.weight_ang[1] * xj[1],
            c.weight_ang[2] * xj[2],
        ];
        let lin = [
            c.weight_lin * xj[3],
            c.weight_lin * xj[4],
            c.weight_lin * xj[5],
        ];
        let ta = cross(c.offset_a, lin);
        let ya = &mut y[c.a];
        for k in 0..3 {
            ya[k] = ya[k] + (ang[k] + ta[k]);
            ya[3 + k] = ya[3 + k] + lin[k];
        }
        let tb = cross(c.offset_b, lin);
        let yb = &mut y[c.b];
        for k in 0..3 {
            yb[k] = yb[k] - (ang[k] + tb[k]);
            yb[3 + k] = yb[3 + k] - lin[k];
        }
    }
    let mut sum = 0.0;
    for (i, row) in y.iter_mut().enumerate() {
        *row = rows.apply(i, *row);
        for &c in row.iter() {
            let c = c.to_f64();
            sum += c * c;
        }
    }
    sum
}

/// `z = B^T r`: the transposed row scaling into `scratch`, the transposed coupling, then the
/// column weights. Returns `|z|²` as [`rmul`] does. With `step` `(mu, s)`, each row first takes
/// the previous CG step `r_i -= mu s_i`.
fn lmul<S: Scalar>(
    couplings: &[Coupling<S>],
    rows: &RowScale<S>,
    r: &mut [E<S>],
    step: Option<(S, &[E<S>])>,
    scratch: &mut [E<S>],
    z: &mut [E<S>],
) -> f64 {
    for (i, (s, row)) in scratch.iter_mut().zip(r.iter_mut()).enumerate() {
        if let Some((mu, sv)) = step {
            for k in 0..6 {
                row[k] = row[k] - mu * sv[i][k];
            }
        }
        *s = rows.apply_transposed(i, row);
    }
    let mut sum = 0.0;
    for (c, zj) in couplings.iter().zip(z.iter_mut()) {
        let sa = &scratch[c.a];
        let sb = &scratch[c.b];
        let ang_a = [sa[0], sa[1], sa[2]];
        let ang_b = [sb[0], sb[1], sb[2]];
        // (o × lin)·s_ang = lin·(s_ang × o)
        let ga = cross(ang_a, c.offset_a);
        let gb = cross(ang_b, c.offset_b);
        for k in 0..3 {
            zj[k] = c.weight_ang[k] * (sa[k] - sb[k]);
            zj[3 + k] = c.weight_lin * ((sa[3 + k] + ga[k]) - (sb[3 + k] + gb[k]));
        }
        for &c in zj.iter() {
            let c = c.to_f64();
            sum += c * c;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `<B x, y> = <x, B^T y>` on a random-ish coupling: the transpose is consistent.
    #[test]
    fn lmul_is_the_transpose_of_rmul() {
        let couplings = vec![
            Coupling {
                a: 0,
                b: 1,
                offset_a: [0.3, -0.2, 0.5],
                offset_b: [-0.4, 0.1, 0.2],
                weight_ang: [1.5, 0.7, 1.1],
                weight_lin: 0.9,
            },
            Coupling {
                a: 1,
                b: 2,
                offset_a: [0.1, 0.6, -0.3],
                offset_b: [0.2, -0.5, 0.0],
                weight_ang: [1.0, 1.0, 1.0],
                weight_lin: 1.0,
            },
        ];
        let diag = RowScale {
            diag: vec![
                [0.8, 0.8, 0.8, 1.2, 1.2, 1.2],
                [1.1, 0.9, 1.3, 0.6, 0.7, 0.5],
                [0.0; 6],
            ],
            blocks: Vec::new(),
        };
        // The Jacobi diagonals are the blocks' diagonals, bit for bit.
        for (d, m) in node_diagonals(3, &couplings)
            .iter()
            .zip(node_blocks(3, &couplings))
        {
            for k in 0..6 {
                assert_eq!(d[k].to_bits(), m[k][k].to_bits());
            }
        }
        let block = RowScale {
            diag: Vec::new(),
            blocks: node_blocks(3, &couplings)
                .iter()
                .map(inverse_cholesky)
                .collect(),
        };
        let x: Vec<E<f64>> = vec![
            [0.1, 0.2, -0.3, 0.4, -0.5, 0.6],
            [-0.7, 0.8, 0.9, -1.0, 1.1, 0.2],
        ];
        let y: Vec<E<f64>> = vec![
            [0.3, -0.1, 0.4, 0.1, 0.5, -0.9],
            [0.2, 0.6, -0.5, 0.3, -0.5, 0.8],
            [9.0, 9.0, 9.0, 9.0, 9.0, 9.0],
        ];
        for rows in [&diag, &block] {
            let mut bx = vec![[0.0; 6]; 3];
            let bx_sq = rmul(&couplings, rows, &mut x.clone(), &mut bx, Fold::default());
            let mut scratch = vec![[0.0; 6]; 3];
            let mut bty = vec![[0.0; 6]; 2];
            let bty_sq = lmul(
                &couplings,
                rows,
                &mut y.clone(),
                None,
                &mut scratch,
                &mut bty,
            );
            // The fused squared norms are the bits of a separate `length_sq` pass.
            assert_eq!(bx_sq.to_bits(), length_sq(&bx).to_bits());
            assert_eq!(bty_sq.to_bits(), length_sq(&bty).to_bits());
            let left: f64 = bx
                .iter()
                .zip(&y)
                .map(|(a, b)| (0..6).map(|k| a[k] * b[k]).sum::<f64>())
                .sum();
            let right: f64 = x
                .iter()
                .zip(&bty)
                .map(|(a, b)| (0..6).map(|k| a[k] * b[k]).sum::<f64>())
                .sum();
            assert!((left - right).abs() < 1e-12, "{left} vs {right}");
        }
    }

    /// `L^-1` of a node block whitens it: `L^-1 M L^-T = I`.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn inverse_cholesky_whitens_the_block() {
        let couplings = vec![
            Coupling {
                a: 0,
                b: 1,
                offset_a: [0.3, -0.2, 0.5],
                offset_b: [-0.4, 0.1, 0.2],
                weight_ang: [1.5, 0.7, 1.1],
                weight_lin: 0.9,
            },
            Coupling {
                a: 0,
                b: 1,
                offset_a: [0.1, 0.6, -0.3],
                offset_b: [0.2, -0.5, 0.0],
                weight_ang: [0.2, 0.3, 0.1],
                weight_lin: 2.0,
            },
        ];
        let m = node_blocks(2, &couplings)[0];
        let l = inverse_cholesky(&m);
        let at = |i: usize, j: usize| if j <= i { l[packed_index(i, j)] } else { 0.0 };
        for i in 0..6 {
            for j in 0..6 {
                let mut v = 0.0;
                for a in 0..6 {
                    for b in 0..6 {
                        v += at(i, a) * m[a][b] * at(j, b);
                    }
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((v - expected).abs() < 1e-10, "({i},{j}) = {v}");
            }
        }
    }
}
