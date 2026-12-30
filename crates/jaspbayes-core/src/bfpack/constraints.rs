//! Linear constraint algebra for `BFpack` / `bain` confirmatory hypotheses.
//!
//! Handles equality constraints `R_e * theta = b_e` and inequality constraints
//! `R_i * theta > b_i`, including RREF rank computation, `Bain.f90::mrank`
//! rank decomposition, interval-pair collapsing (`interval_RrStack`),
//! Moore–Penrose pseudoinverse common boundary location (`ginv(RStack) %*% rStack`),
//! parallel/antiparallel inequality merging into finite boxes `[a, b]`, and
//! hypothesis-set complement overlap classification.

use nalgebra::{DMatrix, DVector};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use serde::{Deserialize, Serialize};

use crate::error::{BfError, Result};

/// Tolerance used for rank and linear-dependence checks.
pub const RANK_TOL: f64 = 1e-10;

/// Structured specification of a single confirmatory hypothesis `H_m`:
/// `r_eq * theta = b_eq` AND `r_ineq * theta > b_ineq`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HypothesisSpec {
    /// Human-readable label (e.g. `"H1"` or `"mu1 > mu2 > mu3"`).
    pub label: String,
    /// Equality constraint rows (`q_e` rows, each of length `K`).
    pub r_eq: Vec<Vec<f64>>,
    /// Equality RHS constants (length `q_e`).
    pub b_eq: Vec<f64>,
    /// Inequality constraint rows (`q_i` rows, each of length `K`, representing `row . theta > b`).
    pub r_ineq: Vec<Vec<f64>>,
    /// Inequality RHS constants (length `q_i`).
    pub b_ineq: Vec<f64>,
}

impl HypothesisSpec {
    pub fn has_equalities(&self) -> bool {
        !self.r_eq.is_empty()
    }

    pub fn has_inequalities(&self) -> bool {
        !self.r_ineq.is_empty()
    }

    pub fn is_pure_inequality(&self) -> bool {
        self.r_eq.is_empty() && !self.r_ineq.is_empty()
    }

    /// Validate matrix dimensions against parameter count `k` and finite values.
    pub fn validate(&self, k: usize) -> Result<()> {
        if self.r_eq.len() != self.b_eq.len() {
            return Err(BfError::InvalidInput(format!(
                "Hypothesis '{}': r_eq rows ({}) != b_eq len ({})",
                self.label,
                self.r_eq.len(),
                self.b_eq.len()
            )));
        }
        if self.r_ineq.len() != self.b_ineq.len() {
            return Err(BfError::InvalidInput(format!(
                "Hypothesis '{}': r_ineq rows ({}) != b_ineq len ({})",
                self.label,
                self.r_ineq.len(),
                self.b_ineq.len()
            )));
        }
        if self.r_eq.is_empty() && self.r_ineq.is_empty() {
            return Err(BfError::InvalidInput(format!(
                "Hypothesis '{}' has neither equality nor inequality constraints",
                self.label
            )));
        }
        for (i, row) in self.r_eq.iter().enumerate() {
            if row.len() != k {
                return Err(BfError::InvalidInput(format!(
                    "Hypothesis '{}': r_eq row {} has {} cols, expected {}",
                    self.label,
                    i,
                    row.len(),
                    k
                )));
            }
            if row.iter().any(|v| !v.is_finite()) || !self.b_eq[i].is_finite() {
                return Err(BfError::InvalidInput(format!(
                    "Hypothesis '{}': non-finite value in equality constraint {}",
                    self.label, i
                )));
            }
        }
        for (i, row) in self.r_ineq.iter().enumerate() {
            if row.len() != k {
                return Err(BfError::InvalidInput(format!(
                    "Hypothesis '{}': r_ineq row {} has {} cols, expected {}",
                    self.label,
                    i,
                    row.len(),
                    k
                )));
            }
            if row.iter().any(|v| !v.is_finite()) || !self.b_ineq[i].is_finite() {
                return Err(BfError::InvalidInput(format!(
                    "Hypothesis '{}': non-finite value in inequality constraint {}",
                    self.label, i
                )));
            }
        }
        Ok(())
    }

    pub fn eq_matrix(&self, k: usize) -> (DMatrix<f64>, DVector<f64>) {
        rows_to_mat(&self.r_eq, &self.b_eq, k)
    }

    pub fn ineq_matrix(&self, k: usize) -> (DMatrix<f64>, DVector<f64>) {
        rows_to_mat(&self.r_ineq, &self.b_ineq, k)
    }
}

/// Convert row-major slices to `(DMatrix<f64>, DVector<f64>)`.
pub fn rows_to_mat(rows: &[Vec<f64>], rhs: &[f64], k: usize) -> (DMatrix<f64>, DVector<f64>) {
    let q = rows.len();
    let mut mat = DMatrix::zeros(q, k);
    let mut vec = DVector::zeros(q);
    for (i, row) in rows.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            mat[(i, j)] = val;
        }
        vec[i] = rhs[i];
    }
    (mat, vec)
}

/// Reduced Row Echelon Form (RREF) via Gauss–Jordan elimination with partial pivoting.
/// Returns `(rref_matrix, pivot_columns)`.
pub fn rref(a: &DMatrix<f64>, tol: f64) -> (DMatrix<f64>, Vec<usize>) {
    let (m, n) = a.shape();
    let mut out = a.clone();
    let mut pivots = Vec::new();
    let scale = out.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
    let eps = tol * scale;

    let mut row = 0usize;
    for col in 0..n {
        if row >= m {
            break;
        }
        // Partial pivot in column `col` at or below `row`
        let mut best_r = row;
        let mut best_v = out[(row, col)].abs();
        for r in (row + 1)..m {
            let v = out[(r, col)].abs();
            if v > best_v {
                best_v = v;
                best_r = r;
            }
        }
        if best_v <= eps {
            for r in row..m {
                out[(r, col)] = 0.0;
            }
            continue;
        }
        if best_r != row {
            out.swap_rows(row, best_r);
        }
        let piv = out[(row, col)];
        for c in col..n {
            out[(row, c)] /= piv;
        }
        out[(row, col)] = 1.0;

        for r in 0..m {
            if r != row {
                let factor = out[(r, col)];
                if factor.abs() > 0.0 {
                    for c in col..n {
                        out[(r, c)] -= factor * out[(row, c)];
                    }
                    out[(r, col)] = 0.0;
                }
            }
        }
        pivots.push(col);
        row += 1;
    }
    (out, pivots)
}

/// Numerical rank via SVD.
pub fn matrix_rank(a: &DMatrix<f64>) -> usize {
    if a.nrows() == 0 || a.ncols() == 0 {
        return 0;
    }
    let svd = a.clone().svd(false, false);
    let s_max = svd
        .singular_values
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    if s_max <= 0.0 {
        return 0;
    }
    let tol = (a.nrows().max(a.ncols()) as f64) * 1e-12 * s_max;
    svd.singular_values.iter().filter(|&&s| s > tol).count()
}

/// Result of reducing an equality constraint system `R_e * theta = b_e` to linearly
/// independent rows, detecting inconsistencies (`0 = nonzero`).
#[derive(Debug, Clone)]
pub enum ReducedEquality {
    /// System has no consistent solution (e.g. `a = 0 & a = 1`).
    Inconsistent,
    /// Full-row-rank equivalent system `(R_e, b_e)` (possibly 0 rows if `0 = 0` only).
    Consistent(DMatrix<f64>, DVector<f64>),
}

/// Reduce equality constraints `R_e * theta = b_e` to full row rank and check consistency.
pub fn reduce_equalities(r_eq: &DMatrix<f64>, b_eq: &DVector<f64>) -> ReducedEquality {
    let q = r_eq.nrows();
    let k = r_eq.ncols();
    if q == 0 {
        return ReducedEquality::Consistent(DMatrix::zeros(0, k), DVector::zeros(0));
    }
    let mut aug = DMatrix::zeros(q, k + 1);
    for i in 0..q {
        for j in 0..k {
            aug[(i, j)] = r_eq[(i, j)];
        }
        aug[(i, k)] = b_eq[i];
    }
    let (rr, _) = rref(&aug, RANK_TOL);
    let mut keep_rows = Vec::new();
    let scale = aug.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
    let eps = RANK_TOL * scale;
    for i in 0..q {
        let lhs_norm: f64 = (0..k).map(|j| rr[(i, j)].abs()).sum();
        let rhs = rr[(i, k)];
        if lhs_norm <= eps {
            if rhs.abs() > eps {
                return ReducedEquality::Inconsistent;
            }
        } else {
            keep_rows.push(i);
        }
    }
    let m = keep_rows.len();
    let mut r_out = DMatrix::zeros(m, k);
    let mut b_out = DVector::zeros(m);
    for (out_i, &src_i) in keep_rows.iter().enumerate() {
        for j in 0..k {
            r_out[(out_i, j)] = rr[(src_i, j)];
        }
        b_out[out_i] = rr[(src_i, k)];
    }
    ReducedEquality::Consistent(r_out, b_out)
}

/// Orthonormal basis `N_e` (`K x (K - q_e)`) for the null space of `R_e` (`q_e x K`).
pub fn null_space_basis(r_eq: &DMatrix<f64>) -> DMatrix<f64> {
    let q = r_eq.nrows();
    let k = r_eq.ncols();
    if q == 0 {
        return DMatrix::identity(k, k);
    }
    let rank = matrix_rank(r_eq);
    let null_dim = k.saturating_sub(rank);
    if null_dim == 0 {
        return DMatrix::zeros(k, 0);
    }
    // Pad to `max(q, k) x k` so nalgebra's thin SVD always produces the full `k x k` V^T!
    let mut padded = DMatrix::zeros(q.max(k), k);
    for i in 0..q {
        for j in 0..k {
            padded[(i, j)] = r_eq[(i, j)];
        }
    }
    let svd = padded.svd(false, true);
    let vt = svd.v_t.expect("SVD V^T requested");
    let mut basis = DMatrix::zeros(k, null_dim);
    for col in 0..null_dim {
        let row_idx = rank + col;
        for i in 0..k {
            basis[(i, col)] = vt[(row_idx, i)];
        }
    }
    basis
}

/// Collapse interval constraint pairs `(a, b_1)` and `(-a, b_2)` (representing `b_1 < a.theta < -b_2`)
/// into a single boundary row for prior-mean computation, matching `BFpack/R/helper_functions.R::interval_RrStack`.
pub fn interval_rr_stack(rows: &[(Vec<f64>, f64)]) -> Vec<(Vec<f64>, f64)> {
    if rows.len() <= 1 {
        return rows.to_vec();
    }
    let k = rows[0].0.len();
    let mut out: Vec<(Vec<f64>, f64)> = rows.to_vec();
    let mut row1 = 0usize;
    while row1 + 1 < out.len() {
        let mut matched: Option<usize> = None;
        for row2 in (row1 + 1)..out.len() {
            let sum_abs: f64 = (0..k)
                .map(|j| (out[row1].0[j] + out[row2].0[j]).abs())
                .sum();
            let norm1: f64 = out[row1].0.iter().map(|v| v.abs()).sum();
            if norm1 > RANK_TOL && sum_abs <= RANK_TOL * norm1.max(1.0) {
                matched = Some(row2);
                break;
            }
        }
        if let Some(row2) = matched {
            let nonzero_cols: Vec<usize> = (0..k)
                .filter(|&j| out[row1].0[j].abs() > RANK_TOL)
                .collect();
            if nonzero_cols.len() == 1 {
                let col = nonzero_cols[0];
                let (pos, neg) = if out[row1].0[col] > 0.0 {
                    (row1, row2)
                } else {
                    (row2, row1)
                };
                let lb = out[pos].1;
                let ub = -out[neg].1;
                let pos_vec = out[pos].0.clone();
                out[row1] = (pos_vec, 0.5 * (ub + lb));
            } else {
                out[row1].1 = 0.0;
            }
            out.remove(row2);
        }
        row1 += 1;
    }
    out
}

/// Result of computing the AFBF common boundary point across a set of hypotheses.
#[derive(Debug, Clone)]
pub struct BoundaryResult {
    /// Whether a consistent common boundary point exists across all stacked constraints.
    pub has_common_boundary: bool,
    /// Minimum-norm boundary point `R_stack^+ r_stack` (or zero vector if no common boundary).
    pub prior_mean: DVector<f64>,
}

/// Compute the AFBF common boundary prior location `mu_0 = R_stack^+ r_stack` across hypotheses,
/// matching `BFpack`'s `interval_RrStack` + `rref` consistency check + `MASS::ginv`.
// @method: bfpack-rref-boundary
pub fn compute_common_boundary(hyps: &[HypothesisSpec], k: usize) -> BoundaryResult {
    let mut stacked: Vec<(Vec<f64>, f64)> = Vec::new();
    for h in hyps {
        let mut h_rows: Vec<(Vec<f64>, f64)> = Vec::with_capacity(h.r_eq.len() + h.r_ineq.len());
        for (r, &b) in h.r_eq.iter().zip(h.b_eq.iter()) {
            h_rows.push((r.clone(), b));
        }
        for (r, &b) in h.r_ineq.iter().zip(h.b_ineq.iter()) {
            h_rows.push((r.clone(), b));
        }
        let collapsed = interval_rr_stack(&h_rows);
        stacked.extend(collapsed);
    }
    if hyps.len() > 1 {
        stacked = interval_rr_stack(&stacked);
    }
    if stacked.is_empty() {
        return BoundaryResult {
            has_common_boundary: true,
            prior_mean: DVector::zeros(k),
        };
    }

    let m = stacked.len();
    let mut aug = DMatrix::zeros(m, k + 1);
    let mut r_mat = DMatrix::zeros(m, k);
    let mut b_vec = DVector::zeros(m);
    for (i, (row, rhs)) in stacked.iter().enumerate() {
        for j in 0..k {
            aug[(i, j)] = row[j];
            r_mat[(i, j)] = row[j];
        }
        aug[(i, k)] = *rhs;
        b_vec[i] = *rhs;
    }

    // Consistency check via RREF of `[R_stack | r_stack]`
    let mut common_boundary = true;
    if m > 1 {
        let (rr, _) = rref(&aug, 1e-9);
        let scale = aug.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
        let eps = 1e-9 * scale;
        for i in 0..m {
            let lhs_abs: f64 = (0..k).map(|j| rr[(i, j)].abs()).sum();
            if lhs_abs <= eps && rr[(i, k)].abs() > eps {
                common_boundary = false;
                break;
            }
        }
    }

    if !common_boundary {
        return BoundaryResult {
            has_common_boundary: false,
            prior_mean: DVector::zeros(k),
        };
    }

    let svd = r_mat.svd(true, true);
    let s_max = svd
        .singular_values
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let pinv_tol = 1e-12 * s_max.max(1.0);
    let prior_mean = match svd.pseudo_inverse(pinv_tol) {
        Ok(pinv) => pinv * b_vec,
        Err(_) => DVector::zeros(k),
    };
    BoundaryResult {
        has_common_boundary: true,
        prior_mean,
    }
}

/// Result of merging parallel & antiparallel linear inequality rows `R_i * theta > b_i`
/// into finite/semi-infinite box constraints `lower < R_uniq * theta < upper`.
#[derive(Debug, Clone)]
pub enum MergedBoxConstraints {
    /// Constraints are trivially contradictory (e.g. `0 > 1` or `a < x < b` with `a >= b`).
    Infeasible,
    /// Constraints are vacuously satisfied (all rows were `0 > negative`).
    Trivial,
    /// Merged unique constraint directions `r_uniq` (`m x K`), with finite/infinite bounds
    /// `lower[i] < (r_uniq * theta)[i] < upper[i]`.
    Box {
        r_uniq: DMatrix<f64>,
        lower: DVector<f64>,
        upper: DVector<f64>,
        is_full_row_rank: bool,
    },
}

/// Collapse collinear & antiparallel inequality rows into two-sided box bounds
/// `lower < R_uniq * theta < upper`.
///
/// For example, range constraints `0 < theta_1 < 1` (`[1]*theta > 0` and `[-1]*theta > -1`)
/// merge into a single full-rank direction `[1]` with `lower = 0, upper = 1`, enabling
/// exact 1D/2D/Genz-SOV box integration instead of rank-deficient fallback!
pub fn merge_inequalities_to_box(
    r_ineq: &DMatrix<f64>,
    b_ineq: &DVector<f64>,
) -> MergedBoxConstraints {
    let q = r_ineq.nrows();
    let k = r_ineq.ncols();
    if q == 0 {
        return MergedBoxConstraints::Trivial;
    }

    let mut dirs: Vec<Vec<f64>> = Vec::new();
    let mut lowers: Vec<f64> = Vec::new();
    let mut uppers: Vec<f64> = Vec::new();

    for i in 0..q {
        let mut row: Vec<f64> = (0..k).map(|j| r_ineq[(i, j)]).collect();
        let rhs = b_ineq[i];
        let norm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm <= 1e-13 {
            // Degenerate row `0 > rhs`
            if rhs >= 0.0 {
                return MergedBoxConstraints::Infeasible;
            }
            continue;
        }
        // Normalize to unit vector with canonical sign (first significant component > 0)
        let mut sign = 1.0_f64;
        for &v in &row {
            if v.abs() > 1e-12 * norm {
                if v < 0.0 {
                    sign = -1.0;
                }
                break;
            }
        }
        for v in &mut row {
            *v = (*v / norm) * sign;
        }
        let scaled_rhs = rhs / norm;
        // Original constraint: (sign * unit_dir) . theta > scaled_rhs
        // If sign > 0: unit_dir . theta > scaled_rhs  (lower bound = scaled_rhs)
        // If sign < 0: -unit_dir . theta > scaled_rhs => unit_dir . theta < -scaled_rhs (upper bound)

        let mut found = None;
        for (idx, d) in dirs.iter().enumerate() {
            let diff: f64 = d
                .iter()
                .zip(row.iter())
                .map(|(a, b)| (a - b).abs())
                .sum();
            if diff <= 1e-10 {
                found = Some(idx);
                break;
            }
        }
        let idx = match found {
            Some(idx) => idx,
            None => {
                dirs.push(row);
                lowers.push(f64::NEG_INFINITY);
                uppers.push(f64::INFINITY);
                dirs.len() - 1
            }
        };
        if sign > 0.0 {
            if scaled_rhs > lowers[idx] {
                lowers[idx] = scaled_rhs;
            }
        } else {
            let ub = -scaled_rhs;
            if ub < uppers[idx] {
                uppers[idx] = ub;
            }
        }
        if lowers[idx] >= uppers[idx] {
            return MergedBoxConstraints::Infeasible;
        }
    }

    if dirs.is_empty() {
        return MergedBoxConstraints::Trivial;
    }

    let m = dirs.len();
    let mut r_uniq = DMatrix::zeros(m, k);
    for (i, d) in dirs.iter().enumerate() {
        for j in 0..k {
            r_uniq[(i, j)] = d[j];
        }
    }
    let rank = matrix_rank(&r_uniq);
    MergedBoxConstraints::Box {
        r_uniq,
        lower: DVector::from_vec(lowers),
        upper: DVector::from_vec(uppers),
        is_full_row_rank: rank == m,
    }
}

/// Rank decomposition of inequality matrix `R_i * theta > b_i` matching `Bain.f90::mrank`.
///
/// Permutes `rho = rank(R_i)` linearly independent rows to the top (`r_indep`, `b_indep`)
/// and expresses every remaining dependent row `j in 0..(q - rho)` as
/// `R_dep[j] = coeffs[j] * R_indep`, so that in transformed coordinates
/// `eta = R_indep * theta - b_indep`, the full system `R_i * theta > b_i` is equivalent to:
/// `eta > 0` AND `dep_a * eta > dep_c` where `dep_c = b_dep - dep_a * b_indep`.
#[derive(Debug, Clone)]
pub struct MrankDecomposition {
    pub row_rank: usize,
    pub r_indep: DMatrix<f64>,
    pub b_indep: DVector<f64>,
    /// `(q - rho) x rho` matrix expressing dependent rows in terms of `r_indep`.
    pub dep_a: DMatrix<f64>,
    /// Length `q - rho` shifted lower bounds `b_dep - dep_a * b_indep`.
    pub dep_c: DVector<f64>,
}

// @method: bfpack-mrank
pub fn mrank_decompose(r_ineq: &DMatrix<f64>, b_ineq: &DVector<f64>) -> MrankDecomposition {
    let q = r_ineq.nrows();
    let k = r_ineq.ncols();
    if q == 0 {
        return MrankDecomposition {
            row_rank: 0,
            r_indep: DMatrix::zeros(0, k),
            b_indep: DVector::zeros(0),
            dep_a: DMatrix::zeros(0, 0),
            dep_c: DVector::zeros(0),
        };
    }

    // Pivot columns of `R_ineq^T` (`k x q`) identify a maximal linearly independent subset of rows!
    let rt = r_ineq.transpose();
    let (_, indep_indices) = rref(&rt, RANK_TOL);
    let rho = indep_indices.len();

    let mut is_indep = vec![false; q];
    for &idx in &indep_indices {
        is_indep[idx] = true;
    }
    let dep_indices: Vec<usize> = (0..q).filter(|&i| !is_indep[i]).collect();

    let mut r_indep = DMatrix::zeros(rho, k);
    let mut b_indep = DVector::zeros(rho);
    for (out_i, &src_i) in indep_indices.iter().enumerate() {
        for j in 0..k {
            r_indep[(out_i, j)] = r_ineq[(src_i, j)];
        }
        b_indep[out_i] = b_ineq[src_i];
    }

    let n_dep = dep_indices.len();
    let mut dep_a = DMatrix::zeros(n_dep, rho);
    let mut dep_c = DVector::zeros(n_dep);
    if n_dep > 0 && rho > 0 {
        // Solve `r_indep^T * alpha = r_dep_row^T` in least squares (exact since r_dep_row in row space)
        let ri_t = r_indep.transpose();
        let svd = ri_t.svd(true, true);
        let s_max = svd
            .singular_values
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        let pinv = svd
            .pseudo_inverse(1e-12 * s_max.max(1.0))
            .unwrap_or_else(|_| DMatrix::zeros(rho, k));
        for (out_i, &src_i) in dep_indices.iter().enumerate() {
            let row_vec = DVector::from_fn(k, |j, _| r_ineq[(src_i, j)]);
            let coeffs = &pinv * row_vec;
            let shift = coeffs.dot(&b_indep);
            for j in 0..rho {
                dep_a[(out_i, j)] = coeffs[j];
            }
            dep_c[out_i] = b_ineq[src_i] - shift;
        }
    }

    MrankDecomposition {
        row_rank: rho,
        r_indep,
        b_indep,
        dep_a,
        dep_c,
    }
}

/// Classification of the union of pure-inequality hypotheses for complement calculation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComplementTopology {
    /// All hypotheses contain equalities -> complement equals unconstrained `H_u` (`c = f = 1`).
    Unconstrained,
    /// Single pure-inequality hypothesis at index `idx` -> `1 - p[idx]`.
    SingleInequality(usize),
    /// Multiple pure-inequality hypotheses that are mutually disjoint and do not cover R^K.
    DisjointNonCovering,
    /// Multiple pure-inequality hypotheses that cover all of R^K (empty complement -> omit).
    CoversAll,
    /// Multiple pure-inequality hypotheses with nonempty overlap and nonempty complement.
    OverlappingNonCovering,
}

/// Check whether a vector `x` satisfies all inequalities of hypothesis `h`.
#[inline]
pub fn satisfies_inequalities(h: &HypothesisSpec, x: &[f64]) -> bool {
    for (row, &rhs) in h.r_ineq.iter().zip(h.b_ineq.iter()) {
        let dot: f64 = row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        if !(dot > rhs) {
            return false;
        }
    }
    true
}

/// Classify the complement topology of `hyps` in `R^k` (using exact 1D interval algebra
/// when `k == 1` and wide multi-scale Gaussian probes when `k >= 2`).
pub fn classify_complement(
    hyps: &[HypothesisSpec],
    k: usize,
    rng: &mut ChaCha8Rng,
) -> ComplementTopology {
    let pure_ineq: Vec<usize> = hyps
        .iter()
        .enumerate()
        .filter(|(_, h)| h.is_pure_inequality())
        .map(|(i, _)| i)
        .collect();

    if pure_ineq.is_empty() {
        return ComplementTopology::Unconstrained;
    }
    if pure_ineq.len() == 1 {
        let idx = pure_ineq[0];
        let (ri, bi) = hyps[idx].ineq_matrix(k);
        if matches!(merge_inequalities_to_box(&ri, &bi), MergedBoxConstraints::Trivial) {
            return ComplementTopology::CoversAll;
        }
        return ComplementTopology::SingleInequality(idx);
    }

    // Exact 1D interval topology
    if k == 1 {
        let mut intervals: Vec<(f64, f64)> = Vec::new();
        for &idx in &pure_ineq {
            let (lb, ub) = ineq_1d_interval(&hyps[idx]);
            if lb < ub {
                intervals.push((lb, ub));
            }
        }
        if intervals.is_empty() {
            return ComplementTopology::Unconstrained;
        }
        intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut overlap = false;
        for w in intervals.windows(2) {
            if w[1].0 < w[0].1 - 1e-12 {
                overlap = true;
                break;
            }
        }
        // Merge intervals to check if they cover (-inf, +inf)
        let mut merged: Vec<(f64, f64)> = Vec::new();
        for (l, u) in intervals {
            if let Some(last) = merged.last_mut() {
                if l <= last.1 + 1e-12 {
                    if u > last.1 {
                        last.1 = u;
                    }
                    continue;
                }
            }
            merged.push((l, u));
        }
        let covers_all =
            merged.len() == 1 && merged[0].0.is_infinite() && merged[0].0 < 0.0 && merged[0].1.is_infinite() && merged[0].1 > 0.0;
        if covers_all {
            return ComplementTopology::CoversAll;
        }
        return if overlap {
            ComplementTopology::OverlappingNonCovering
        } else {
            ComplementTopology::DisjointNonCovering
        };
    }

    // Multi-dimensional multi-scale probe (both unit and wide scale so shifted regions are hit)
    let n_probe = 50_000usize;
    let mut x = vec![0.0_f64; k];
    let mut any_outside = false;
    let mut any_overlap = false;
    for s in 0..n_probe {
        let scale = if s < n_probe / 2 { 1.0 } else { 50.0 };
        for v in &mut x {
            let z: f64 = StandardNormal.sample(rng);
            *v = scale * z;
        }
        let mut count = 0usize;
        for &idx in &pure_ineq {
            if satisfies_inequalities(&hyps[idx], &x) {
                count += 1;
            }
        }
        if count == 0 {
            any_outside = true;
        } else if count > 1 {
            any_overlap = true;
        }
        if any_outside && any_overlap {
            break;
        }
    }

    if !any_outside {
        ComplementTopology::CoversAll
    } else if any_overlap {
        ComplementTopology::OverlappingNonCovering
    } else {
        ComplementTopology::DisjointNonCovering
    }
}

/// Extract exact 1D open interval `(lb, ub)` for a 1-parameter inequality hypothesis.
pub fn ineq_1d_interval(h: &HypothesisSpec) -> (f64, f64) {
    let mut lb = f64::NEG_INFINITY;
    let mut ub = f64::INFINITY;
    for (row, &rhs) in h.r_ineq.iter().zip(h.b_ineq.iter()) {
        let a = row[0];
        if a > 1e-13 {
            lb = lb.max(rhs / a);
        } else if a < -1e-13 {
            ub = ub.min(rhs / a);
        } else if rhs >= 0.0 {
            return (1.0, -1.0); // infeasible
        }
    }
    (lb, ub)
}

/// Exact union of open 1D intervals (disjoint sorted pieces).
pub fn merge_1d_intervals(mut intervals: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    intervals.retain(|&(l, u)| l < u);
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (l, u) in intervals {
        if let Some(last) = merged.last_mut() {
            if l <= last.1 {
                if u > last.1 {
                    last.1 = u;
                }
                continue;
            }
        }
        merged.push((l, u));
    }
    merged
}

/// Helper for drawing deterministic seed offsets.
pub fn next_seed<R: Rng>(rng: &mut R) -> u64 {
    rng.gen()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn rref_and_common_boundary() {
        // H1: mu1 = mu2 = mu3, H2: mu1 > mu2 > mu3
        let h1 = HypothesisSpec {
            label: "H1".into(),
            r_eq: vec![vec![1.0, -1.0, 0.0], vec![0.0, 1.0, -1.0]],
            b_eq: vec![0.0, 0.0],
            r_ineq: vec![],
            b_ineq: vec![],
        };
        let h2 = HypothesisSpec {
            label: "H2".into(),
            r_eq: vec![],
            b_eq: vec![],
            r_ineq: vec![vec![1.0, -1.0, 0.0], vec![0.0, 1.0, -1.0]],
            b_ineq: vec![0.0, 0.0],
        };
        let b = compute_common_boundary(&[h1, h2], 3);
        assert!(b.has_common_boundary);
        for i in 0..3 {
            assert!(b.prior_mean[i].abs() < 1e-12);
        }

        // Interval constraint: 1 < mu < 3 => boundary midpoint = 2
        let h_int = HypothesisSpec {
            label: "Hint".into(),
            r_eq: vec![],
            b_eq: vec![],
            r_ineq: vec![vec![1.0], vec![-1.0]],
            b_ineq: vec![1.0, -3.0],
        };
        let b2 = compute_common_boundary(&[h_int], 1);
        assert!(b2.has_common_boundary);
        assert!((b2.prior_mean[0] - 2.0).abs() < 1e-12);

        // Conflicting boundaries: mu = 1; mu = 2
        let ha = HypothesisSpec {
            label: "Ha".into(),
            r_eq: vec![vec![1.0]],
            b_eq: vec![1.0],
            r_ineq: vec![],
            b_ineq: vec![],
        };
        let hb = HypothesisSpec {
            label: "Hb".into(),
            r_eq: vec![vec![1.0]],
            b_eq: vec![2.0],
            r_ineq: vec![],
            b_ineq: vec![],
        };
        let b3 = compute_common_boundary(&[ha, hb], 1);
        assert!(!b3.has_common_boundary);
    }

    #[test]
    fn merge_box_and_mrank() {
        // 0 < x < 1 & 2 < y < 5 collapses from 4 rows to 2 full-rank rows
        let r = DMatrix::from_row_slice(4, 2, &[1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0]);
        let b = DVector::from_vec(vec![0.0, -1.0, 2.0, -5.0]);
        match merge_inequalities_to_box(&r, &b) {
            MergedBoxConstraints::Box {
                r_uniq,
                lower,
                upper,
                is_full_row_rank,
            } => {
                assert!(is_full_row_rank);
                assert_eq!(r_uniq.nrows(), 2);
                assert!((lower[0] - 0.0).abs() < 1e-12);
                assert!((upper[0] - 1.0).abs() < 1e-12);
                assert!((lower[1] - 2.0).abs() < 1e-12);
                assert!((upper[1] - 5.0).abs() < 1e-12);
            }
            other => panic!("Expected Box, got {other:?}"),
        }

        // Cyclical/redundant: x > y, y > z, x > z => rank 2, 1 dependent row = [1, 1]
        let r2 = DMatrix::from_row_slice(3, 3, &[1.0, -1.0, 0.0, 0.0, 1.0, -1.0, 1.0, 0.0, -1.0]);
        let b2 = DVector::from_vec(vec![0.0, 0.0, 0.0]);
        let dec = mrank_decompose(&r2, &b2);
        assert_eq!(dec.row_rank, 2);
        assert_eq!(dec.dep_a.nrows(), 1);
        assert!((dec.dep_a[(0, 0)] - 1.0).abs() < 1e-12);
        assert!((dec.dep_a[(0, 1)] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn complement_classification() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        // 1D exhaustive partition: x < 0 ; x > 0
        let h_neg = HypothesisSpec {
            label: "neg".into(),
            r_eq: vec![],
            b_eq: vec![],
            r_ineq: vec![vec![-1.0]],
            b_ineq: vec![0.0],
        };
        let h_pos = HypothesisSpec {
            label: "pos".into(),
            r_eq: vec![],
            b_eq: vec![],
            r_ineq: vec![vec![1.0]],
            b_ineq: vec![0.0],
        };
        assert_eq!(
            classify_complement(&[h_neg, h_pos], 1, &mut rng),
            ComplementTopology::CoversAll
        );
    }
}
