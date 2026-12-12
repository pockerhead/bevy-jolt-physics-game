//! Direct solve of a bond graph in a column metric: the minimum-norm solution of `C W y = -F_s`
//! is `y = W Cᵀ λ` with `K λ = -F_s`, `K = C W² Cᵀ` the 6x6-block node matrix (in the stiffness
//! metric the stiffness matrix, `λ` the node displacements, a displacement-method frame solve).
//! `K` is factored by a sparse Cholesky (`faer`, AMD ordering, sequential, `f64`), followed by one
//! step of iterative refinement. Exact up to `f64` rounding: no stop rule, so a near-singular
//! damaged graph is solved as accurately as a healthy one (its error grows with `cond(K)·ε`, not
//! with a residual tolerance).
//!
//! The symbolic factorization is kept while the graph only loses bonds (the lost entries become
//! explicit zeros); a graph with fewer live nodes, another node count or a pair outside the kept
//! pattern builds a new one. Measured (`tests/it/direct.rs` `s1d_cost`): a fresh symbolic
//! factorization (node-level AMD) costs 10-20% of a numeric one, and a kept pattern of a graph
//! that lost many nodes costs up to 2.4x a fresh one (876, late cascade epochs: 104 vs 44 ms).
//!
//! A free component (no ground bond) is singular: its loads are relieved of the inertia of its
//! rigid acceleration in the mass metric ([`inertia_relief`], the CGNR variants' rule) and its
//! lowest node is pinned (its row and column replaced by the identity). The relieved system is
//! consistent, so the pinned node's equations hold too and `y` is the same minimum-norm solution.

use crate::AngLin6;
use crate::cgnr::{Coupling, couplings};
use crate::graph::StressGraph;
use crate::rows::{components, inertia_relief};
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::perm::PermRef;
use faer::sparse::linalg::amd;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, LltRef, SymbolicCholesky, SymmetricOrdering,
    factorize_symbolic_cholesky,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, MatMut, Par, Side};
use std::sync::Arc;

/// `[ang.x, ang.y, ang.z, lin.x, lin.y, lin.z]`.
type E = [f64; 6];
type Block = [[f64; 6]; 6];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectReport {
    /// A new symbolic factorization was built for this solve.
    pub symbolic: bool,
    /// Free components (one pinned node each).
    pub free_components: u32,
    /// `|K λ + F_s| / |F_s|` before and after the refinement step (0 if `F_s = 0`).
    pub residual: f64,
    pub refined_residual: f64,
    /// Floating-point operations of the numeric factorization, estimated from the AMD ordering
    /// of the node graph (`216 ×` its node-level count: 6x6 blocks), for scheduling.
    pub flops: f64,
}

/// The kept sparsity pattern (lower triangle, column-major) and its symbolic factorization.
#[derive(Clone, Debug)]
struct Pattern {
    nodes: usize,
    /// Live nodes of the graph it was built for.
    live: usize,
    flops: f64,
    /// Per column node `j`: the neighbour nodes `i > j`, ascending.
    lower: Vec<Vec<u32>>,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    symbolic: Arc<SymbolicCholesky<usize>>,
}

impl Pattern {
    /// The pattern of `pairs` over `nodes` and its symbolic factorization, ordered by AMD on the
    /// node graph (each node's six unknowns stay together).
    fn build(nodes: usize, live: usize, pairs: &[(u32, u32)]) -> Result<Self, String> {
        let mut lower: Vec<Vec<u32>> = vec![Vec::new(); nodes];
        let mut full: Vec<Vec<usize>> = vec![Vec::new(); nodes];
        for &(lo, hi) in pairs {
            lower[lo as usize].push(hi);
            full[lo as usize].push(hi as usize);
            full[hi as usize].push(lo as usize);
        }
        for list in &mut lower {
            list.sort_unstable();
            list.dedup();
        }
        for list in &mut full {
            list.sort_unstable();
            list.dedup();
        }
        let (node_fwd, node_inv, node_flops) = node_ordering(&full)?;
        let n = 6 * nodes;
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0);
        for (j, list) in lower.iter().enumerate() {
            for q in 0..6 {
                row_idx.extend((q..6).map(|p| 6 * j + p));
                for &i in list {
                    row_idx.extend((0..6).map(|p| 6 * i as usize + p));
                }
                col_ptr.push(row_idx.len());
            }
        }
        let fwd: Vec<usize> = node_fwd
            .iter()
            .flat_map(|&i| (0..6).map(move |p| 6 * i + p))
            .collect();
        let inv: Vec<usize> = node_inv
            .iter()
            .flat_map(|&k| (0..6).map(move |p| 6 * k + p))
            .collect();
        let structure = SymbolicSparseColMatRef::new_checked(n, n, &col_ptr, None, &row_idx);
        let symbolic = factorize_symbolic_cholesky(
            structure,
            Side::Lower,
            SymmetricOrdering::Custom(PermRef::new_checked(&fwd, &inv, n)),
            CholeskySymbolicParams::default(),
        )
        .map_err(|e| format!("symbolic Cholesky: {e:?}"))?;
        Ok(Self {
            nodes,
            live,
            flops: 216.0 * node_flops,
            lower,
            col_ptr,
            row_idx,
            symbolic: Arc::new(symbolic),
        })
    }

    fn holds(&self, nodes: usize, live: usize, pairs: &[(u32, u32)]) -> bool {
        self.nodes == nodes
            && self.live == live
            && pairs
                .iter()
                .all(|&(lo, hi)| self.lower[lo as usize].binary_search(&hi).is_ok())
    }

    /// Value position of entry `(p, q)` of block (row node `i`, column node `j`), `i >= j`
    /// (`p >= q` on the diagonal).
    fn at(&self, i: usize, j: usize, p: usize, q: usize) -> usize {
        let start = self.col_ptr[6 * j + q];
        if i == j {
            return start + p - q;
        }
        let rank = self.lower[j]
            .binary_search(&(i as u32))
            .expect("pair checked against the pattern");
        start + (6 - q) + 6 * rank + p
    }

    fn add_block(&self, values: &mut [f64], i: usize, j: usize, m: &Block) {
        if i == j {
            for q in 0..6 {
                for p in q..6 {
                    values[self.at(i, i, p, q)] += m[p][q];
                }
            }
        } else if i > j {
            for q in 0..6 {
                for p in 0..6 {
                    values[self.at(i, j, p, q)] += m[p][q];
                }
            }
        } else {
            // Block (i, j) with i < j is stored as its transpose at (j, i).
            for q in 0..6 {
                for p in 0..6 {
                    values[self.at(j, i, q, p)] += m[p][q];
                }
            }
        }
    }

    /// `y = K x` from the stored lower triangle.
    fn mul(&self, values: &[f64], x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        for (c, span) in self.col_ptr.windows(2).enumerate() {
            let range = span[0]..span[1];
            for (&r, &v) in self.row_idx[range.clone()].iter().zip(&values[range]) {
                y[r] += v * x[c];
                if r != c {
                    y[c] += v * x[r];
                }
            }
        }
    }
}

/// AMD ordering of the node graph (`full`: every node's neighbours, ascending, no self loops):
/// `(forward, inverse, LDLᵀ multiply-subtract count)`.
fn node_ordering(full: &[Vec<usize>]) -> Result<(Vec<usize>, Vec<usize>, f64), String> {
    let n = full.len();
    let mut col_ptr = Vec::with_capacity(n + 1);
    col_ptr.push(0);
    let mut row_idx = Vec::new();
    for list in full {
        row_idx.extend_from_slice(list);
        col_ptr.push(row_idx.len());
    }
    let mut fwd = vec![0usize; n];
    let mut inv = vec![0usize; n];
    let mut mem = MemBuffer::new(amd::order_scratch::<usize>(n, row_idx.len()));
    let count = amd::order(
        &mut fwd,
        &mut inv,
        SymbolicSparseColMatRef::new_checked(n, n, &col_ptr, None, &row_idx),
        amd::Control::default(),
        MemStack::new(&mut mem),
    )
    .map_err(|e| format!("AMD ordering: {e:?}"))?;
    Ok((fwd, inv, count.n_mult_subs_ldl))
}

/// `G` of a bond end: the node row contribution `G y` of the bond unknown `y`
/// (`[[diag(w_ang), w_lin [o]×], [0, w_lin I]]`, the end `b` takes `-G`).
fn end_matrix(c: &Coupling<f64>, offset: [f64; 3]) -> Block {
    let wl = c.weight_lin;
    let o = offset;
    let cross = [[0.0, -o[2], o[1]], [o[2], 0.0, -o[0]], [-o[1], o[0], 0.0]];
    let mut g = [[0.0; 6]; 6];
    for i in 0..3 {
        g[i][i] = c.weight_ang[i];
        for j in 0..3 {
            g[i][3 + j] = wl * cross[i][j];
        }
        g[3 + i][3 + i] = wl;
    }
    g
}

/// `sign · G_1 G_2ᵀ`.
fn outer(g1: &Block, g2: &Block, sign: f64) -> Block {
    let mut m = [[0.0; 6]; 6];
    for (p, row) in m.iter_mut().enumerate() {
        for (q, v) in row.iter_mut().enumerate() {
            *v = sign * (0..6).map(|k| g1[p][k] * g2[q][k]).sum::<f64>();
        }
    }
    m
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// The direct solver of one graph lineage (a graph edited by removals keeps its symbolic
/// factorization).
#[derive(Clone, Debug)]
pub struct DirectSolver {
    stiffness: bool,
    pattern: Option<Pattern>,
    /// Structure bond ids of the values, ascending.
    ids: Vec<u32>,
    values: Vec<E>,
}

impl DirectSolver {
    /// A solver in the stiffness metric (`stiffness`) or Blast's unit-weight metric.
    pub fn new(stiffness: bool) -> Self {
        Self {
            stiffness,
            pattern: None,
            ids: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Sets the values without solving (a converged precompute).
    pub fn seed(&mut self, ids: Vec<u32>, values: &[AngLin6]) {
        assert_eq!(ids.len(), values.len(), "one value per bond");
        self.values = values.iter().map(|v| v.to_array()).collect();
        self.ids = ids;
    }

    /// Structure bond ids of the values, ascending.
    pub fn bond_ids(&self) -> &[u32] {
        &self.ids
    }

    /// Physical bond values, `[ang, lin]` in N·m and N, one per id.
    pub fn impulses_f64(&self) -> &[E] {
        &self.values
    }

    pub fn impulses(&self) -> Vec<AngLin6> {
        self.values
            .iter()
            .map(|&v| AngLin6::from_array(v))
            .collect()
    }

    /// Solves `graph` (anchored or free components, loads set). Panics if `K` is not numerically
    /// positive definite after pinning (a graph with a zero-weight bond).
    pub fn solve(&mut self, graph: &StressGraph) -> DirectReport {
        let nodes = graph.node_count();
        let couplings: Vec<Coupling<f64>> = couplings(graph, self.stiffness);
        let anchor = nodes;
        let pairs: Vec<(u32, u32)> = couplings
            .iter()
            .filter(|c| c.b != anchor)
            .map(|c| (c.a.min(c.b) as u32, c.a.max(c.b) as u32))
            .collect();
        let live = (0..nodes as u32).filter(|&n| graph.is_alive(n)).count();
        let fresh = !self
            .pattern
            .as_ref()
            .is_some_and(|p| p.holds(nodes, live, &pairs));
        if fresh {
            self.pattern =
                Some(Pattern::build(nodes, live, &pairs).unwrap_or_else(|e| panic!("{e}")));
        }
        let pattern = self.pattern.as_ref().expect("built above");

        let (roots, grounded) = components(graph);
        let pinned: Vec<bool> = (0..nodes)
            .map(|i| !graph.is_alive(i as u32) || (!grounded[roots[i]] && roots[i] == i))
            .collect();
        let free_components = (0..nodes)
            .filter(|&i| graph.is_alive(i as u32) && !grounded[roots[i]] && roots[i] == i)
            .count() as u32;

        let mut values = vec![0.0; pattern.row_idx.len()];
        for c in &couplings {
            let ga = end_matrix(c, c.offset_a);
            if !pinned[c.a] {
                pattern.add_block(&mut values, c.a, c.a, &outer(&ga, &ga, 1.0));
            }
            if c.b == anchor {
                continue;
            }
            let gb = end_matrix(c, c.offset_b);
            if !pinned[c.b] {
                pattern.add_block(&mut values, c.b, c.b, &outer(&gb, &gb, 1.0));
            }
            if !pinned[c.a] && !pinned[c.b] {
                pattern.add_block(&mut values, c.a, c.b, &outer(&ga, &gb, -1.0));
            }
        }
        let identity: Block = std::array::from_fn(|p| std::array::from_fn(|q| f64::from(p == q)));
        for (i, _) in pinned.iter().enumerate().filter(|(_, p)| **p) {
            pattern.add_block(&mut values, i, i, &identity);
        }

        // rhs = -F_s, F_s = (T / (M L²), F / (M L)), relieved on free components.
        let scales = graph.scales();
        let mut loads = graph.node_loads();
        inertia_relief(graph, &mut loads);
        let torque_unit = 1.0 / (scales.mass * scales.length * scales.length);
        let force_unit = 1.0 / (scales.mass * scales.length);
        let mut rhs = vec![0.0; 6 * nodes];
        for (i, load) in loads.iter().enumerate() {
            if pinned[i] {
                continue;
            }
            let t = load.torque * torque_unit;
            let f = load.force * force_unit;
            rhs[6 * i..6 * i + 6].copy_from_slice(&[-t.x, -t.y, -t.z, -f.x, -f.y, -f.z]);
        }
        let rhs_norm = norm(&rhs);

        let n = 6 * nodes;
        let symbolic = &*pattern.symbolic;
        let matrix = SparseColMatRef::new(
            SymbolicSparseColMatRef::new_checked(n, n, &pattern.col_ptr, None, &pattern.row_idx),
            &values,
        );
        let mut factor = vec![0.0; symbolic.len_val()];
        let mut factor_mem = MemBuffer::new(
            symbolic.factorize_numeric_llt_scratch::<f64>(Par::Seq, Default::default()),
        );
        let llt: LltRef<'_, usize, f64> = symbolic
            .factorize_numeric_llt(
                &mut factor,
                matrix,
                Side::Lower,
                Default::default(),
                Par::Seq,
                MemStack::new(&mut factor_mem),
                Default::default(),
            )
            .unwrap_or_else(|e| panic!("the node matrix is not positive definite: {e:?}"));
        let mut solve_mem = MemBuffer::new(symbolic.solve_in_place_scratch::<f64>(1, Par::Seq));
        let mut lambda = rhs.clone();
        llt.solve_in_place_with_conj(
            Conj::No,
            MatMut::from_column_major_slice_mut(&mut lambda, n, 1),
            Par::Seq,
            MemStack::new(&mut solve_mem),
        );
        // One step of iterative refinement: λ += K⁻¹ (rhs - K λ).
        let mut product = vec![0.0; n];
        let mut residual = |lambda: &[f64], out: &mut Vec<f64>| {
            pattern.mul(&values, lambda, &mut product);
            *out = rhs.iter().zip(&product).map(|(b, k)| b - k).collect();
            norm(out)
        };
        let mut r = Vec::new();
        let first = residual(&lambda, &mut r);
        llt.solve_in_place_with_conj(
            Conj::No,
            MatMut::from_column_major_slice_mut(&mut r, n, 1),
            Par::Seq,
            MemStack::new(&mut solve_mem),
        );
        for (l, d) in lambda.iter_mut().zip(&r) {
            *l += d;
        }
        let refined = residual(&lambda, &mut r);

        // y = W Cᵀ λ (the anchor's λ is zero), then physical units.
        let lambda_of = |row: usize| -> E {
            if row == anchor {
                [0.0; 6]
            } else {
                std::array::from_fn(|k| lambda[6 * row + k])
            }
        };
        let (l, m) = (scales.length, scales.mass);
        self.values = couplings
            .iter()
            .map(|c| {
                let (sa, sb) = (lambda_of(c.a), lambda_of(c.b));
                let ga = cross3([sa[0], sa[1], sa[2]], c.offset_a);
                let gb = cross3([sb[0], sb[1], sb[2]], c.offset_b);
                let mut out = [0.0; 6];
                for k in 0..3 {
                    let wa = c.weight_ang[k];
                    out[k] = wa * (sa[k] - sb[k]) * (l * l * m * wa);
                    let wl = c.weight_lin;
                    out[3 + k] = wl * ((sa[3 + k] + ga[k]) - (sb[3 + k] + gb[k])) * (l * m * wl);
                }
                out
            })
            .collect();
        self.ids = graph.bonds().iter().map(|b| b.id).collect();
        let relative = |r: f64| if rhs_norm > 0.0 { r / rhs_norm } else { 0.0 };
        DirectReport {
            symbolic: fresh,
            free_components,
            residual: relative(first),
            refined_residual: relative(refined),
            flops: pattern.flops,
        }
    }
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
