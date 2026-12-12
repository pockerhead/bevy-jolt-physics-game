//! Row scalings of the bond solver ([`crate::cgnr`]): diagonal (mass or Jacobi) and 6x6
//! block-Jacobi rows, the component analysis that tells grounded from free components, and the
//! explicit inertia relief that makes a free component's system consistent.

use crate::cgnr::Scalar;
use crate::graph::StressGraph;

/// `[ang.x, ang.y, ang.z, lin.x, lin.y, lin.z]`.
type E<S> = [S; 6];

/// Row scaling of the solver: a diagonal per row, or (block-Jacobi) a packed lower-triangular
/// `L^-1` per row.
#[derive(Clone, Debug)]
pub(crate) struct RowScale<S> {
    pub(crate) diag: Vec<E<S>>,
    /// Packed at [`packed_index`]; empty unless block-Jacobi.
    pub(crate) blocks: Vec<[S; 21]>,
}

impl<S: Scalar> RowScale<S> {
    /// `R v` for row `row`.
    pub(crate) fn apply(&self, row: usize, v: E<S>) -> E<S> {
        let zero = S::from_f64(0.0);
        if self.blocks.is_empty() {
            let d = &self.diag[row];
            return std::array::from_fn(|k| v[k] * d[k]);
        }
        let l = &self.blocks[row];
        let mut out = [zero; 6];
        for (i, o) in out.iter_mut().enumerate() {
            let mut sum = zero;
            for (j, vj) in v.iter().enumerate().take(i + 1) {
                sum = sum + l[packed_index(i, j)] * *vj;
            }
            *o = sum;
        }
        out
    }

    /// `Rᵀ v` for row `row`.
    pub(crate) fn apply_transposed(&self, row: usize, v: &E<S>) -> E<S> {
        let zero = S::from_f64(0.0);
        if self.blocks.is_empty() {
            let d = &self.diag[row];
            return std::array::from_fn(|k| v[k] * d[k]);
        }
        let l = &self.blocks[row];
        let mut out = [zero; 6];
        for (j, o) in out.iter_mut().enumerate() {
            let mut sum = zero;
            for (i, vi) in v.iter().enumerate().skip(j) {
                sum = sum + l[packed_index(i, j)] * *vi;
            }
            *o = sum;
        }
        out
    }
}

/// Index of `(i, j)`, `j <= i`, in a packed lower-triangular 6x6.
pub(crate) const fn packed_index(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

pub(crate) fn recip_sqrt(d: f64) -> f64 {
    if d > 0.0 { 1.0 / d.sqrt() } else { 0.0 }
}

/// Component root of every node (over block-block bonds) and whether the component owns a ground
/// bond, by root.
pub(crate) fn components(graph: &StressGraph) -> (Vec<usize>, Vec<bool>) {
    fn find(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let n = graph.node_count();
    let mut parent: Vec<usize> = (0..n).collect();
    for bond in graph.bonds() {
        if let Some(b) = bond.b {
            let ra = find(&mut parent, bond.a as usize);
            let rb = find(&mut parent, b as usize);
            if ra != rb {
                parent[ra.max(rb)] = ra.min(rb);
            }
        }
    }
    let mut grounded = vec![false; n];
    for bond in graph.bonds() {
        if bond.b.is_none() {
            let root = find(&mut parent, bond.a as usize);
            grounded[root] = true;
        }
    }
    let roots = (0..n).map(|i| find(&mut parent, i)).collect();
    (roots, grounded)
}

/// Subtracts from the loads of every live free component (no ground bond) the inertia of its
/// rigid acceleration in the mass metric: `a = ΣF / M`, `α = I_c⁻¹ Σ(T + r × F)` about the centre
/// of mass, `I_c = Σ(I_i 1 + m_i (|r|² 1 - r rᵀ))` with the scalar node inertias; node `i` keeps
/// `F - m (a + α × r)` and `T - I_i α`, a self-equilibrated load.
pub(crate) fn inertia_relief(graph: &StressGraph, loads: &mut [crate::graph::Load]) {
    use glam::{DMat3, DVec3};
    let (roots, grounded) = components(graph);
    let nodes = graph.nodes();
    let live = |i: usize| graph.is_alive(i as u32) && !grounded[roots[i]];
    // Per root: mass, mass moment, force.
    let n = nodes.len();
    let mut mass = vec![0.0f64; n];
    let mut moment = vec![DVec3::ZERO; n];
    let mut force = vec![DVec3::ZERO; n];
    for i in (0..n).filter(|&i| live(i)) {
        let r = roots[i];
        mass[r] += nodes[i].mass;
        moment[r] += nodes[i].mass * nodes[i].com;
        force[r] += loads[i].force;
    }
    let centre = |r: usize| moment[r] / mass[r];
    let mut torque = vec![DVec3::ZERO; n];
    let mut inertia = vec![DMat3::ZERO; n];
    for i in (0..n).filter(|&i| live(i)) {
        let root = roots[i];
        let r = nodes[i].com - centre(root);
        torque[root] += loads[i].torque + r.cross(loads[i].force);
        let m = nodes[i].mass;
        inertia[root] += DMat3::from_diagonal(DVec3::splat(nodes[i].inertia + m * r.dot(r)))
            - m * DMat3::from_cols(r * r.x, r * r.y, r * r.z);
    }
    // Per root with mass: its acceleration, angular acceleration and centre (once per component).
    let mut motion: Vec<Option<(DVec3, DVec3, DVec3)>> = vec![None; n];
    for i in (0..n).filter(|&i| live(i)) {
        let root = roots[i];
        if mass[root] <= 0.0 || motion[root].is_some() {
            continue;
        }
        let a = force[root] / mass[root];
        let det = inertia[root].determinant();
        let alpha = if det.abs() > 0.0 {
            inertia[root].inverse() * torque[root]
        } else {
            DVec3::ZERO
        };
        motion[root] = Some((a, alpha, centre(root)));
    }
    for i in (0..n).filter(|&i| live(i)) {
        let Some((a, alpha, centre)) = motion[roots[i]] else {
            continue;
        };
        let r = nodes[i].com - centre;
        loads[i].force -= nodes[i].mass * (a + alpha.cross(r));
        loads[i].torque -= nodes[i].inertia * alpha;
    }
}

/// `L^-1` (packed) with `L Lᵀ = m`; zero if `m` is not positive definite (a node without bonds).
// Triangular index arithmetic reads clearer with explicit indices.
#[allow(clippy::needless_range_loop)]
pub(crate) fn inverse_cholesky(m: &[[f64; 6]; 6]) -> [f64; 21] {
    let mut l = [[0.0f64; 6]; 6];
    for i in 0..6 {
        for j in 0..=i {
            let mut sum = m[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if sum <= 0.0 {
                    return [0.0; 21];
                }
                l[i][i] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    // Forward substitution column by column: L X = I.
    let mut inv = [[0.0f64; 6]; 6];
    for col in 0..6 {
        for i in col..6 {
            let mut sum = if i == col { 1.0 } else { 0.0 };
            for k in col..i {
                sum -= l[i][k] * inv[k][col];
            }
            inv[i][col] = sum / l[i][i];
        }
    }
    let mut packed = [0.0; 21];
    for i in 0..6 {
        for j in 0..=i {
            packed[packed_index(i, j)] = inv[i][j];
        }
    }
    packed
}
