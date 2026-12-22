//! Precomputed sufficient statistics across the entire maximal design matrix,
//! merged Zellner continuous-block whitening (matching `BayesFactor::nWayAOV`),
//! streaming single-pass O(1)-memory accumulation, and exact block-diagonal
//! Schur-complement acceleration with pattern-cluster collapsing.

use std::collections::{BTreeMap, HashMap};

use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

use crate::design::contrasts::{
    build_term_block, kronecker_product, orthonormal_sum_to_zero, TermBlock, TermKind,
};
use crate::design::{Column, DataTable, FactorKind, RScaleConfig, Term};
use crate::error::{BfError, Result};

/// Symmetric upper-triangle pair index for `0 <= a <= b < k`.
///
/// Maps `(a, b)` bijectively onto `0..(k * (k + 1) / 2)`.
#[inline]
pub fn sym_pair_index(a: usize, b: usize, k: usize) -> usize {
    debug_assert!(a <= b && b < k);
    a * (2 * k - a - 1) / 2 + b
}

/// Canonical quantized key for grouping identical `k x k` symmetric `X_{R,s}^T X_{R,s}` blocks.
fn pattern_key_for_xtx(xtx: &DMatrix<f64>) -> Vec<i64> {
    let k = xtx.nrows();
    let mut key = Vec::with_capacity(k * (k + 1) / 2);
    for a in 0..k {
        for b in a..k {
            // Quantize to 1e-9 so floating-point summation order never splits identical patterns.
            key.push((xtx[(a, b)] * 1e9).round() as i64);
        }
    }
    key
}

/// Precomputed per-group submatrices for exact Schur-complement elimination of random effects.
#[derive(Debug, Clone)]
pub struct GroupBlock {
    /// `k x k` raw cross-product for group `s`.
    pub xtx_s: DMatrix<f64>,
    /// `k x (p_f + 1)` cross-product between group `s` and augmented fixed matrix `K = [X_F, Z_C, 1]`.
    pub u_s: DMatrix<f64>,
    /// `k` vector `X_{R,s}^T y_hat` (using unit-norm centered `y_hat`).
    pub r_s: DVector<f64>,
}

/// Exact sufficient-statistic cluster for all groups sharing the same `k x k` within-group
/// design cross-product `X_{R,s}^T X_{R,s} == xtx_0`.
///
/// - For `count == 1`, stays in lightweight `Single(GroupBlock)` form so unique unbalanced
///   patterns never incur tensor overhead.
/// - Once `count >= 2`, promotes to `Collapsed` form holding symmetrized outer-product sums
///   (`sym_rr`, `sym_ur`, `sym_uu`). In balanced RM-ANOVA (regardless of `N`, between-subject
///   factors, or covariates), ALL `N` subjects collapse into a single `Collapsed` cluster!
#[derive(Debug, Clone)]
pub enum PatternCluster {
    Single(GroupBlock),
    Collapsed {
        xtx_0: DMatrix<f64>,
        count: usize,
        k: usize,
        p_k: usize,
        /// Length `k_tri = k*(k+1)/2`:
        /// `a == b`: `sum_s r_s[a]^2`; `a < b`: `2 * sum_s r_s[a] * r_s[b]`.
        sym_rr: Vec<f64>,
        /// Length `k_tri * p_k`:
        /// `a == b`: `sum_s U_s[a,i] * r_s[a]`; `a < b`: `sum_s (U_s[a,i]*r_s[b] + U_s[b,i]*r_s[a])`.
        sym_ur: Vec<f64>,
        /// Length `k_tri * p_k * p_k` (each `p_k x p_k` slice is symmetric in `(i, j)`):
        /// `a == b`: `sum_s U_s[a,i] * U_s[a,j]`;
        /// `a < b`: `sum_s (U_s[a,i]*U_s[b,j] + U_s[b,i]*U_s[a,j])`.
        sym_uu: Vec<f64>,
    },
}

impl PatternCluster {
    /// Create a singleton cluster from one group's `(xtx_s, u_s, r_s)`.
    pub fn from_block(gb: GroupBlock) -> Self {
        Self::Single(gb)
    }

    /// Fold one group's `(u_s, r_s)` into collapsed symmetrized tensors.
    #[inline]
    fn fold_into_tensors(
        k: usize,
        p_k: usize,
        u_s: &DMatrix<f64>,
        r_s: &DVector<f64>,
        sym_rr: &mut [f64],
        sym_ur: &mut [f64],
        sym_uu: &mut [f64],
    ) {
        let pk2 = p_k * p_k;
        for a in 0..k {
            let ra = r_s[a];
            // Diagonal pair (a, a)
            let aa = sym_pair_index(a, a, k);
            sym_rr[aa] += ra * ra;
            let ur_off = aa * p_k;
            let uu_off = aa * pk2;
            for i in 0..p_k {
                let uai = u_s[(a, i)];
                sym_ur[ur_off + i] += uai * ra;
                let row_off = uu_off + i * p_k;
                for j in i..p_k {
                    let prod = uai * u_s[(a, j)];
                    sym_uu[row_off + j] += prod;
                    if j != i {
                        sym_uu[uu_off + j * p_k + i] += prod;
                    }
                }
            }
            // Off-diagonal pairs (a, b) with a < b
            for b in (a + 1)..k {
                let rb = r_s[b];
                let ab = sym_pair_index(a, b, k);
                sym_rr[ab] += 2.0 * ra * rb;
                let ur_off = ab * p_k;
                let uu_off = ab * pk2;
                for i in 0..p_k {
                    let uai = u_s[(a, i)];
                    let ubi = u_s[(b, i)];
                    sym_ur[ur_off + i] += uai * rb + ubi * ra;
                    let row_off = uu_off + i * p_k;
                    for j in i..p_k {
                        let prod = uai * u_s[(b, j)] + ubi * u_s[(a, j)];
                        sym_uu[row_off + j] += prod;
                        if j != i {
                            sym_uu[uu_off + j * p_k + i] += prod;
                        }
                    }
                }
            }
        }
    }

    fn promote_to_collapsed(&mut self) {
        if let Self::Single(gb) = self {
            let k = gb.xtx_s.nrows();
            let p_k = gb.u_s.ncols();
            let k_tri = k * (k + 1) / 2;
            let mut sym_rr = vec![0.0; k_tri];
            let mut sym_ur = vec![0.0; k_tri * p_k];
            let mut sym_uu = vec![0.0; k_tri * p_k * p_k];
            Self::fold_into_tensors(
                k,
                p_k,
                &gb.u_s,
                &gb.r_s,
                &mut sym_rr,
                &mut sym_ur,
                &mut sym_uu,
            );
            let xtx_0 = gb.xtx_s.clone();
            *self = Self::Collapsed {
                xtx_0,
                count: 1,
                k,
                p_k,
                sym_rr,
                sym_ur,
                sym_uu,
            };
        }
    }

    /// Add another subject with matching `xtx_0` into this cluster (promoting `Single -> Collapsed`).
    pub fn add_block(&mut self, u_s: &DMatrix<f64>, r_s: &DVector<f64>) {
        self.promote_to_collapsed();
        if let Self::Collapsed {
            count,
            k,
            p_k,
            sym_rr,
            sym_ur,
            sym_uu,
            ..
        } = self
        {
            *count += 1;
            Self::fold_into_tensors(*k, *p_k, u_s, r_s, sym_rr, sym_ur, sym_uu);
        }
    }

    /// Merge another `PatternCluster` with the same `xtx_0` into `self` (used in Rayon reduction).
    pub fn merge(&mut self, other: PatternCluster) {
        match other {
            PatternCluster::Single(gb) => {
                self.add_block(&gb.u_s, &gb.r_s);
            }
            PatternCluster::Collapsed {
                count: oc,
                sym_rr: orr,
                sym_ur: our,
                sym_uu: ouu,
                ..
            } => {
                self.promote_to_collapsed();
                if let Self::Collapsed {
                    count,
                    sym_rr,
                    sym_ur,
                    sym_uu,
                    ..
                } = self
                {
                    *count += oc;
                    for (dst, src) in sym_rr.iter_mut().zip(orr.iter()) {
                        *dst += *src;
                    }
                    for (dst, src) in sym_ur.iter_mut().zip(our.iter()) {
                        *dst += *src;
                    }
                    for (dst, src) in sym_uu.iter_mut().zip(ouu.iter()) {
                        *dst += *src;
                    }
                }
            }
        }
    }

    /// Slice `(kept_r, kept_f)` submodel indices from this cluster and optionally apply
    /// continuous covariate whitening `T_K` (`U_w = U * T_K`).
    pub fn slice_and_whiten(
        &self,
        kept_r: &[usize],
        kept_f: &[usize],
        t_k: Option<&DMatrix<f64>>,
    ) -> PatternCluster {
        let k_sub = kept_r.len();
        let pk_sub = kept_f.len();
        match self {
            PatternCluster::Single(gb) => {
                let mut xtx_s = DMatrix::zeros(k_sub, k_sub);
                let mut r_s = DVector::zeros(k_sub);
                let mut u_s = DMatrix::zeros(k_sub, pk_sub);
                for (a_sub, &ra) in kept_r.iter().enumerate() {
                    r_s[a_sub] = gb.r_s[ra];
                    for (b_sub, &rb) in kept_r.iter().enumerate() {
                        xtx_s[(a_sub, b_sub)] = gb.xtx_s[(ra, rb)];
                    }
                    for (i_sub, &fi) in kept_f.iter().enumerate() {
                        u_s[(a_sub, i_sub)] = gb.u_s[(ra, fi)];
                    }
                }
                if let Some(tk) = t_k {
                    u_s = u_s * tk;
                }
                PatternCluster::Single(GroupBlock { xtx_s, u_s, r_s })
            }
            PatternCluster::Collapsed {
                xtx_0,
                count,
                k: k_max,
                p_k: pk_max,
                sym_rr,
                sym_ur,
                sym_uu,
            } => {
                let mut xtx_sub = DMatrix::zeros(k_sub, k_sub);
                for (a_sub, &ra) in kept_r.iter().enumerate() {
                    for (b_sub, &rb) in kept_r.iter().enumerate() {
                        xtx_sub[(a_sub, b_sub)] = xtx_0[(ra, rb)];
                    }
                }

                let k_tri_sub = k_sub * (k_sub + 1) / 2;
                let pk_sub2 = pk_sub * pk_sub;
                let pk_max2 = pk_max * pk_max;
                let mut out_rr = vec![0.0; k_tri_sub];
                let mut out_ur = vec![0.0; k_tri_sub * pk_sub];
                let mut out_uu = vec![0.0; k_tri_sub * pk_sub2];

                let tk_t = t_k.map(|m| m.transpose());
                let mut tmp_vec = DVector::zeros(pk_sub);
                let mut tmp_mat = DMatrix::zeros(pk_sub, pk_sub);

                for a_sub in 0..k_sub {
                    let ra = kept_r[a_sub];
                    for b_sub in a_sub..k_sub {
                        let rb = kept_r[b_sub];
                        let (lo, hi) = if ra <= rb { (ra, rb) } else { (rb, ra) };
                        let src_ab = sym_pair_index(lo, hi, *k_max);
                        let dst_ab = sym_pair_index(a_sub, b_sub, k_sub);

                        out_rr[dst_ab] = sym_rr[src_ab];

                        let src_ur_off = src_ab * pk_max;
                        let src_uu_off = src_ab * pk_max2;
                        for (i_sub, &fi) in kept_f.iter().enumerate() {
                            tmp_vec[i_sub] = sym_ur[src_ur_off + fi];
                            let src_row = src_uu_off + fi * pk_max;
                            for (j_sub, &fj) in kept_f.iter().enumerate() {
                                tmp_mat[(i_sub, j_sub)] = sym_uu[src_row + fj];
                            }
                        }

                        if let (Some(tk), Some(tkt)) = (t_k, tk_t.as_ref()) {
                            let ur_w = tkt * &tmp_vec;
                            let uu_w = tkt * &tmp_mat * tk;
                            let dst_ur_off = dst_ab * pk_sub;
                            let dst_uu_off = dst_ab * pk_sub2;
                            for i in 0..pk_sub {
                                out_ur[dst_ur_off + i] = ur_w[i];
                                let dst_row = dst_uu_off + i * pk_sub;
                                for j in 0..pk_sub {
                                    out_uu[dst_row + j] = uu_w[(i, j)];
                                }
                            }
                        } else {
                            let dst_ur_off = dst_ab * pk_sub;
                            let dst_uu_off = dst_ab * pk_sub2;
                            for i in 0..pk_sub {
                                out_ur[dst_ur_off + i] = tmp_vec[i];
                                let dst_row = dst_uu_off + i * pk_sub;
                                for j in 0..pk_sub {
                                    out_uu[dst_row + j] = tmp_mat[(i, j)];
                                }
                            }
                        }
                    }
                }

                PatternCluster::Collapsed {
                    xtx_0: xtx_sub,
                    count: *count,
                    k: k_sub,
                    p_k: pk_sub,
                    sym_rr: out_rr,
                    sym_ur: out_ur,
                    sym_uu: out_uu,
                }
            }
        }
    }
}

/// Exact block-diagonal random-effects elimination plan.
#[derive(Debug, Clone)]
pub struct SchurRandomPlan {
    pub n_groups: usize,
    pub k_per_group: usize,
    pub p_f: usize,
    pub p_k: usize,
    pub ktk: DMatrix<f64>,
    /// `(p_f + 1)` vector `K^T y_hat` (with `r_k[p_f] = 0`).
    pub r_k: DVector<f64>,
    /// Maps fixed/continuous column `0..p_f` to its `g`-block index.
    pub fixed_col_to_g: Vec<usize>,
    /// Maps within-group column `0..k_per_group` to its `g`-block index.
    pub group_col_to_g: Vec<usize>,
    /// Pattern-collapsed clusters (1 cluster for balanced RM-ANOVA of any `N`!).
    pub clusters: Vec<PatternCluster>,
}

/// Precomputed maximal design and cross-products shared across ALL candidate models
/// (dense representation, used by Gibbs posterior sampling, diagnostics, and crossed random models).
#[derive(Debug, Clone)]
pub struct MaximalDesign {
    pub n: usize,
    pub y_raw: DVector<f64>,
    pub y_sum: f64,
    pub y_ss_centered: f64,
    pub rscale_cont: f64,
    pub blocks: Vec<TermBlock>,
    /// Column offset and width `(offset, width)` in the maximal matrix for each block.
    pub block_ranges: Vec<(usize, usize)>,
    /// Raw cross-product `X_max^T X_max`.
    pub xtx_raw: DMatrix<f64>,
    /// Centered cross-product `X_tilde^T X_tilde = X'X - (1/N) c c'`.
    pub xtx_centered: DMatrix<f64>,
    /// Centered `X_tilde^T y_tilde = X_max^T y_tilde` (computed directly without `y_bar` cancellation).
    pub xty_centered: DVector<f64>,
    /// Column sums `c = X_max^T 1`.
    pub x_col_sums: DVector<f64>,
}

impl MaximalDesign {
    pub fn build(data: &DataTable, terms: &[Term], rscales: &RScaleConfig) -> Result<Self> {
        let n = data.n_rows();
        if n < 2 {
            return Err(BfError::InsufficientData(
                "Response vector needs >= 2 rows".into(),
            ));
        }
        if data.y.iter().any(|v| !v.is_finite()) {
            return Err(BfError::InvalidInput(
                "Response vector y contains NaN or Inf".into(),
            ));
        }
        let y_raw = DVector::from_column_slice(&data.y);
        let y_sum = y_raw.sum();
        let y_mean = y_sum / (n as f64);
        let y_centered = DVector::from_iterator(n, data.y.iter().map(|&v| v - y_mean));
        let y_ss_centered = y_centered.norm_squared();
        if !y_ss_centered.is_finite() || y_ss_centered <= 0.0 {
            return Err(BfError::Design(
                "Dependent variable has zero variance".into(),
            ));
        }

        let mut blocks = Vec::with_capacity(terms.len());
        let mut block_ranges = Vec::with_capacity(terms.len());
        let mut total_cols = 0usize;

        for term in terms {
            let blk = build_term_block(data, term, rscales)?;
            let w = blk.x_raw.ncols();
            block_ranges.push((total_cols, w));
            total_cols += w;
            blocks.push(blk);
        }

        // Concatenate raw design columns
        let mut x_max = DMatrix::zeros(n, total_cols);
        for (blk, &(off, w)) in blocks.iter().zip(block_ranges.iter()) {
            x_max.columns_mut(off, w).copy_from(&blk.x_raw);
        }

        let xtx_raw = x_max.transpose() * &x_max;
        let ones = DVector::from_element(n, 1.0);
        let x_col_sums = x_max.transpose() * &ones;

        let inv_n = 1.0 / (n as f64);
        let xtx_centered = &xtx_raw - (&x_col_sums * x_col_sums.transpose()) * inv_n;
        // Exact identity: X_tilde^T y_tilde = (X - 1 x_bar^T)^T y_tilde = X^T y_tilde since 1^T y_tilde = 0.
        // Computing directly from `y_centered` eliminates catastrophic cancellation for large `y_mean`.
        let xty_centered = x_max.transpose() * &y_centered;

        Ok(Self {
            n,
            y_raw,
            y_sum,
            y_ss_centered,
            rscale_cont: rscales.rscale_cont,
            blocks,
            block_ranges,
            xtx_raw,
            xtx_centered,
            xty_centered,
            x_col_sums,
        })
    }

    /// Extract sufficient statistics for a specific subset of term indices.
    ///
    /// Matches R `BayesFactor::nWayAOV` (`jzs_sampler` / `jzs_Gibbs`) exactly:
    /// - Every non-continuous term (fixed or random) gets its own `g` block.
    /// - ALL continuous terms (including `factor:covariate` interactions) are merged into
    ///   a **single** Zellner `g`-prior block `g_cont` with prior precision
    ///   `(1/g_cont) * (X_{c,centered}^T X_{c,centered} / N)`, realized exactly by
    ///   whitening `Z_c = X_c * R_c^{-1}` where `R_c^T R_c = X_{c,centered}^T X_{c,centered} / N`.
    // @method: design-slice-submodel
    pub fn slice_submodel(&self, term_indices: &[usize]) -> SubModelSufficient {
        // Order: all non-continuous terms first, then all continuous terms merged into one block at the end
        let mut non_cont_terms = Vec::new();
        let mut cont_terms = Vec::new();
        for &ti in term_indices {
            if self.blocks[ti].kind == TermKind::Continuous {
                cont_terms.push(ti);
            } else {
                non_cont_terms.push(ti);
            }
        }

        let mut ordered_terms = Vec::with_capacity(term_indices.len());
        let mut g_block_sizes = Vec::new();
        let mut g_rscales = Vec::new();
        let mut g_kinds = Vec::new();
        let mut col_indices = Vec::new();

        for &ti in &non_cont_terms {
            let (off, w) = self.block_ranges[ti];
            ordered_terms.push(ti);
            g_block_sizes.push(w);
            g_rscales.push(self.blocks[ti].rscale);
            g_kinds.push(self.blocks[ti].kind);
            for c in off..(off + w) {
                col_indices.push(c);
            }
        }

        let p_non_cont = col_indices.len();
        let mut cont_col_indices = Vec::new();
        for &ti in &cont_terms {
            let (off, w) = self.block_ranges[ti];
            ordered_terms.push(ti);
            for c in off..(off + w) {
                col_indices.push(c);
                cont_col_indices.push(c);
            }
        }
        let p_cont = cont_col_indices.len();
        if p_cont > 0 {
            g_block_sizes.push(p_cont);
            g_rscales.push(self.rscale_cont);
            g_kinds.push(TermKind::Continuous);
        }

        let p = col_indices.len();
        let mut xtx_centered = DMatrix::zeros(p, p);
        let mut xty_centered = DVector::zeros(p);
        for (i, &ci) in col_indices.iter().enumerate() {
            xty_centered[i] = self.xty_centered[ci];
            for (j, &cj) in col_indices.iter().enumerate() {
                xtx_centered[(i, j)] = self.xtx_centered[(ci, cj)];
            }
        }

        // Compute whitening matrix `R_c^{-1}` for the merged continuous block if present.
        let cont_r_inv = if p_cont > 0 {
            let inv_n = 1.0 / (self.n as f64);
            let mut p_c = DMatrix::zeros(p_cont, p_cont);
            for (i, &ci) in cont_col_indices.iter().enumerate() {
                for (j, &cj) in cont_col_indices.iter().enumerate() {
                    p_c[(i, j)] = self.xtx_centered[(ci, cj)] * inv_n;
                }
            }
            if let Some(r_inv) = compute_cont_whitening(&p_c) {
                let r_inv_t = r_inv.transpose();

                let s_cc = xtx_centered
                    .view((p_non_cont, p_non_cont), (p_cont, p_cont))
                    .into_owned();
                let s_cc_w = &r_inv_t * s_cc * &r_inv;
                xtx_centered
                    .view_mut((p_non_cont, p_non_cont), (p_cont, p_cont))
                    .copy_from(&s_cc_w);

                if p_non_cont > 0 {
                    let s_nc = xtx_centered
                        .view((0, p_non_cont), (p_non_cont, p_cont))
                        .into_owned();
                    let s_nc_w = s_nc * &r_inv;
                    xtx_centered
                        .view_mut((0, p_non_cont), (p_non_cont, p_cont))
                        .copy_from(&s_nc_w);
                    xtx_centered
                        .view_mut((p_non_cont, 0), (p_cont, p_non_cont))
                        .copy_from(&s_nc_w.transpose());
                }

                let v_c = xty_centered.rows(p_non_cont, p_cont).into_owned();
                let v_c_w = &r_inv_t * v_c;
                xty_centered.rows_mut(p_non_cont, p_cont).copy_from(&v_c_w);

                Some(r_inv)
            } else {
                None
            }
        } else {
            None
        };

        // Build exact Schur-complement plan if random effects share a single grouping variable
        let schur =
            self.try_build_schur_plan(&non_cont_terms, &cont_col_indices, cont_r_inv.as_ref());

        SubModelSufficient {
            n: self.n,
            p,
            p_non_cont,
            p_cont,
            y_ss_centered: self.y_ss_centered,
            y_sum: self.y_sum,
            term_indices: ordered_terms,
            g_block_sizes,
            g_rscales,
            g_kinds,
            xtx_centered,
            xty_centered,
            cont_r_inv,
            schur,
        }
    }

    fn try_build_schur_plan(
        &self,
        non_cont_terms: &[usize],
        cont_col_indices: &[usize],
        cont_r_inv: Option<&DMatrix<f64>>,
    ) -> Option<SchurRandomPlan> {
        let mut random_local_blocks = Vec::new();
        let mut fixed_local_blocks = Vec::new();
        let mut shared_group_var: Option<&str> = None;
        let mut n_groups = 0usize;
        let mut total_random_cols = 0usize;

        for (local_g_idx, &ti) in non_cont_terms.iter().enumerate() {
            let blk = &self.blocks[ti];
            if blk.kind == TermKind::Random {
                let rg = blk.random_grouping.as_ref()?;
                match shared_group_var {
                    None => {
                        shared_group_var = Some(&rg.group_var);
                        n_groups = rg.n_groups;
                    }
                    Some(prev) if prev == rg.group_var => {}
                    Some(_) => return None, // Crossed random factors -> dense Cholesky
                }
                total_random_cols += blk.x_raw.ncols();
                random_local_blocks.push((local_g_idx, ti, rg.cols_per_group));
            } else {
                fixed_local_blocks.push((local_g_idx, ti));
            }
        }

        if random_local_blocks.is_empty() || total_random_cols < 8 {
            return None;
        }

        let k_per_group: usize = random_local_blocks.iter().map(|&(_, _, cpg)| cpg).sum();

        let mut fixed_raw_cols = Vec::new();
        let mut fixed_col_to_g = Vec::new();
        for &(local_g_idx, ti) in &fixed_local_blocks {
            let (off, w) = self.block_ranges[ti];
            for c in off..(off + w) {
                fixed_raw_cols.push(c);
                fixed_col_to_g.push(local_g_idx);
            }
        }
        let p_ff = fixed_raw_cols.len();
        let p_c = cont_col_indices.len();
        let cont_g_idx = non_cont_terms.len();
        for _ in 0..p_c {
            fixed_col_to_g.push(cont_g_idx);
        }

        let p_f = p_ff + p_c;
        let p_k = p_f + 1;

        let inv_y_norm = if self.y_ss_centered > 0.0 {
            1.0 / self.y_ss_centered.sqrt()
        } else {
            0.0
        };

        let mut all_f_cols = fixed_raw_cols.clone();
        all_f_cols.extend_from_slice(cont_col_indices);

        let mut ktk = DMatrix::zeros(p_k, p_k);
        let mut r_k = DVector::zeros(p_k);
        for (i, &ci) in all_f_cols.iter().enumerate() {
            r_k[i] = self.xty_centered[ci] * inv_y_norm;
            ktk[(i, p_f)] = self.x_col_sums[ci];
            ktk[(p_f, i)] = self.x_col_sums[ci];
            for (j, &cj) in all_f_cols.iter().enumerate() {
                ktk[(i, j)] = self.xtx_raw[(ci, cj)];
            }
        }
        ktk[(p_f, p_f)] = self.n as f64;
        r_k[p_f] = 0.0;

        let mut t_k = DMatrix::identity(p_k, p_k);
        if let Some(r_inv) = cont_r_inv {
            t_k.view_mut((p_ff, p_ff), (p_c, p_c)).copy_from(r_inv);
            ktk = t_k.transpose() * ktk * &t_k;
            r_k = t_k.transpose() * r_k;
        }

        let mut group_col_to_g = Vec::with_capacity(k_per_group);
        for &(local_g_idx, _, cpg) in &random_local_blocks {
            for _ in 0..cpg {
                group_col_to_g.push(local_g_idx);
            }
        }

        let mut cluster_map: HashMap<Vec<i64>, usize> = HashMap::new();
        let mut clusters: Vec<PatternCluster> = Vec::new();

        for s in 0..n_groups {
            let mut g_cols = Vec::with_capacity(k_per_group);
            for &(_, ti, cpg) in &random_local_blocks {
                let (off, _) = self.block_ranges[ti];
                let start = off + s * cpg;
                for c in start..(start + cpg) {
                    g_cols.push(c);
                }
            }

            let mut xtx_s = DMatrix::zeros(k_per_group, k_per_group);
            let mut r_s = DVector::zeros(k_per_group);
            let mut u_s = DMatrix::zeros(k_per_group, p_k);

            for (i, &ci) in g_cols.iter().enumerate() {
                r_s[i] = self.xty_centered[ci] * inv_y_norm;
                u_s[(i, p_f)] = self.x_col_sums[ci];
                for (j, &cj) in g_cols.iter().enumerate() {
                    xtx_s[(i, j)] = self.xtx_raw[(ci, cj)];
                }
                for (j, &fc) in all_f_cols.iter().enumerate() {
                    u_s[(i, j)] = self.xtx_raw[(ci, fc)];
                }
            }
            if cont_r_inv.is_some() {
                u_s = u_s * &t_k;
            }

            let key = pattern_key_for_xtx(&xtx_s);
            if let Some(&cid) = cluster_map.get(&key) {
                clusters[cid].add_block(&u_s, &r_s);
            } else {
                let cid = clusters.len();
                cluster_map.insert(key, cid);
                clusters.push(PatternCluster::from_block(GroupBlock { xtx_s, u_s, r_s }));
            }
        }

        Some(SchurRandomPlan {
            n_groups,
            k_per_group,
            p_f,
            p_k,
            ktk,
            r_k,
            fixed_col_to_g,
            group_col_to_g,
            clusters,
        })
    }
}

// ============================================================================
// Streaming O(1)-Memory Maximal Design (zero dense X_max / X'X)
// ============================================================================

/// Zero-copy borrowed wide repeated-measures dataset passed directly from Python/Polars.
pub struct WideRmData<'a> {
    pub n_subjects: usize,
    pub subject_col: String,
    /// One contiguous `f64` slice of length `n_subjects` per RM cell (in `itertools.product` order).
    pub cells: Vec<&'a [f64]>,
    /// `(name, n_levels)` for each within-subject RM factor (first varies slowest).
    pub rm_factors: Vec<(String, usize)>,
    /// `(name, n_levels, codes)` for each between-subject factor (`codes.len() == n_subjects`).
    pub between_factors: Vec<(String, usize, &'a [u32])>,
    /// `(name, values)` for each continuous covariate (`values.len() == n_subjects`).
    pub covariates: Vec<(String, &'a [f64])>,
    /// Optional human-readable level names for each RM or between-subject factor, matching
    /// code indices `0..n_levels` (if omitted for a factor, defaults to `"0"`, `"1"`, ...).
    pub factor_levels: BTreeMap<String, Vec<String>>,
}

/// Metadata for a single term inside `StreamingMaximalDesign`.
#[derive(Debug, Clone)]
pub struct StreamingTermMeta {
    pub term: Term,
    pub kind: TermKind,
    pub rscale: f64,
    /// For Fixed/Continuous: `(offset, width)` in `0..p_f_max`.
    /// For Random: `(offset, cols_per_group)` in `0..k_max`.
    pub offset: usize,
    pub width: usize,
    /// Total parameter count (`width` for Fixed/Continuous, `n_groups * width` for Random).
    pub total_params: usize,
    /// Full (unreduced) level names for Fixed/Continuous terms (empty for Random terms).
    pub level_names: Vec<String>,
    /// Optional `n_levels x width` un-reduction matrix mapping reduced `beta` -> full level effects.
    pub unreduce_matrix: Option<DMatrix<f64>>,
}

/// Internal per-row evaluator component for a term.
#[derive(Clone)]
enum EvalComp {
    /// Fixed factor: index into `fixed_contrasts`, with contrast matrix `Q` of shape `a x (a - 1)`.
    FixedFactor { var_idx: usize, q: DMatrix<f64> },
    /// Continuous covariate: index into `cov_indices` and precomputed `mean`.
    Continuous { cov_idx: usize, mean: f64 },
}

#[derive(Clone)]
struct CompiledTerm {
    offset: usize,
    width: usize,
    /// Non-random components in exact `build_term_block` order.
    comps: Vec<EvalComp>,
}

impl CompiledTerm {
    /// Evaluate this term's `width` column values for a single row into `out[offset..offset+width]`.
    #[inline]
    fn eval_row(
        &self,
        fixed_codes: &[usize],
        cov_vals: &[f64],
        out: &mut [f64],
        scratch_a: &mut Vec<f64>,
        scratch_b: &mut Vec<f64>,
    ) {
        if self.comps.is_empty() {
            // Pure random intercept (e.g. `subject` alone): single column = 1.0
            out[self.offset] = 1.0;
            return;
        }

        scratch_a.clear();
        scratch_a.push(1.0);

        for comp in &self.comps {
            scratch_b.clear();
            match comp {
                EvalComp::FixedFactor { var_idx, q } => {
                    let code = fixed_codes[*var_idx];
                    let nc = q.ncols();
                    for &prev in scratch_a.iter() {
                        for j in 0..nc {
                            scratch_b.push(prev * q[(code, j)]);
                        }
                    }
                }
                EvalComp::Continuous { cov_idx, mean } => {
                    let v = cov_vals[*cov_idx] - *mean;
                    for &prev in scratch_a.iter() {
                        scratch_b.push(prev * v);
                    }
                }
            }
            std::mem::swap(scratch_a, scratch_b);
        }

        debug_assert_eq!(scratch_a.len(), self.width);
        out[self.offset..(self.offset + self.width)].copy_from_slice(scratch_a);
    }
}

/// Thread-local accumulator merged across Rayon chunks.
struct ChunkAccum {
    ktk: DMatrix<f64>,
    r_k: DVector<f64>,
    cluster_map: HashMap<Vec<i64>, usize>,
    clusters: Vec<PatternCluster>,
}

impl ChunkAccum {
    fn new(p_k: usize) -> Self {
        Self {
            ktk: DMatrix::zeros(p_k, p_k),
            r_k: DVector::zeros(p_k),
            cluster_map: HashMap::new(),
            clusters: Vec::new(),
        }
    }

    #[inline]
    fn push_group(&mut self, xtx_s: DMatrix<f64>, u_s: DMatrix<f64>, r_s: DVector<f64>) {
        let key = pattern_key_for_xtx(&xtx_s);
        if let Some(&cid) = self.cluster_map.get(&key) {
            self.clusters[cid].add_block(&u_s, &r_s);
        } else {
            let cid = self.clusters.len();
            self.cluster_map.insert(key, cid);
            self.clusters
                .push(PatternCluster::from_block(GroupBlock { xtx_s, u_s, r_s }));
        }
    }

    fn merge(mut self, other: Self) -> Self {
        self.ktk += other.ktk;
        self.r_k += other.r_k;
        for cl in other.clusters {
            let key = match &cl {
                PatternCluster::Single(gb) => pattern_key_for_xtx(&gb.xtx_s),
                PatternCluster::Collapsed { xtx_0, .. } => pattern_key_for_xtx(xtx_0),
            };
            if let Some(&cid) = self.cluster_map.get(&key) {
                self.clusters[cid].merge(cl);
            } else {
                let cid = self.cluster_map.len();
                self.cluster_map.insert(key, cid);
                self.clusters.push(cl);
            }
        }
        self
    }
}

/// Streaming single-pass maximal design that NEVER allocates dense `N x N_groups` or
/// `N_groups x N_groups` matrices.
///
/// Supports:
/// - Pure fixed/continuous models (`k_max == 0`): O(1) RAM, parallel chunked accumulation.
/// - Single-group random-effects models (`k_max >= 1`, e.g., RM-ANOVA, mixed ANOVA/ANCOVA,
///   balanced or unbalanced): O(1) RAM for balanced/low-pattern designs via `PatternCluster`.
#[derive(Debug, Clone)]
pub struct StreamingMaximalDesign {
    pub n: usize,
    pub y_sum: f64,
    pub y_ss_centered: f64,
    pub rscale_cont: f64,
    pub n_groups: usize,
    pub k_max: usize,
    pub p_f_max: usize,
    pub p_k_max: usize,
    pub terms: Vec<StreamingTermMeta>,
    /// Raw `(p_f_max + 1) x (p_f_max + 1)` cross-product `K_max^T K_max` (intercept at `p_f_max`).
    pub ktk: DMatrix<f64>,
    /// `(p_f_max + 1)` vector `K_max^T y_hat` (with `r_k[p_f_max] == 0`).
    pub r_k: DVector<f64>,
    /// Collapsed clusters in maximal `(k_max, p_k_max)` coordinates (empty if `k_max == 0`).
    pub clusters: Vec<PatternCluster>,
}

impl StreamingMaximalDesign {
    /// Attempt to build a streaming design from a long-format `DataTable`.
    ///
    /// Returns `Ok(None)` ONLY when crossed random factors (`>= 2` distinct random variables)
    /// or `continuous:random` interactions are present (caller falls back to dense `MaximalDesign`).
    // @method: design-streaming-table
    pub fn try_build_from_table(
        data: &DataTable,
        terms: &[Term],
        rscales: &RScaleConfig,
    ) -> Result<Option<Self>> {
        let n = data.n_rows();
        if n < 2 {
            return Err(BfError::InsufficientData(
                "Response vector needs >= 2 rows".into(),
            ));
        }

        // 1. Classify variables & check streaming eligibility
        let mut shared_group_var: Option<String> = None;
        let mut n_groups = 0usize;

        // Collect all referenced fixed factors and continuous covariates
        let mut fixed_var_names: Vec<String> = Vec::new();
        let mut fixed_var_idx: HashMap<String, usize> = HashMap::new();
        let mut fixed_levels: Vec<usize> = Vec::new();
        let mut fixed_level_names: Vec<Vec<String>> = Vec::new();
        let mut cov_var_names: Vec<String> = Vec::new();
        let mut cov_var_idx: HashMap<String, usize> = HashMap::new();

        for term in terms {
            if term.components.is_empty() {
                return Err(BfError::Design("Empty term".into()));
            }
            let mut has_cont = false;
            let mut has_rand = false;
            for comp in &term.components {
                let col = data
                    .columns
                    .get(comp)
                    .ok_or_else(|| BfError::Design(format!("Unknown variable '{comp}'")))?;
                match col {
                    Column::Factor {
                        levels,
                        kind: FactorKind::Fixed,
                        ..
                    } => {
                        if !fixed_var_idx.contains_key(comp) {
                            let idx = fixed_var_names.len();
                            fixed_var_idx.insert(comp.clone(), idx);
                            fixed_var_names.push(comp.clone());
                            fixed_levels.push(levels.len());
                            fixed_level_names.push(levels.clone());
                        }
                    }
                    Column::Factor {
                        levels,
                        kind: FactorKind::Random,
                        ..
                    } => {
                        has_rand = true;
                        match &shared_group_var {
                            None => {
                                shared_group_var = Some(comp.clone());
                                n_groups = levels.len();
                            }
                            Some(prev) if prev == comp => {}
                            Some(_) => return Ok(None), // Crossed random factors -> dense
                        }
                    }
                    Column::RandomIndex { n_groups: ng, .. } => {
                        has_rand = true;
                        match &shared_group_var {
                            None => {
                                shared_group_var = Some(comp.clone());
                                n_groups = *ng;
                            }
                            Some(prev) if prev == comp => {}
                            Some(_) => return Ok(None), // Crossed random factors -> dense
                        }
                    }
                    Column::Continuous(_) => {
                        has_cont = true;
                        if !cov_var_idx.contains_key(comp) {
                            let idx = cov_var_names.len();
                            cov_var_idx.insert(comp.clone(), idx);
                            cov_var_names.push(comp.clone());
                        }
                    }
                }
            }
            if has_cont && has_rand {
                // `continuous:random` is treated as merged Zellner continuous in BayesFactor -> dense
                return Ok(None);
            }
        }

        // 2. Two-pass chunked statistics for `y` and continuous covariates (eliminates cancellation!)
        if data.y.iter().any(|v| !v.is_finite()) {
            return Err(BfError::InvalidInput(
                "Response vector y contains NaN or Inf".into(),
            ));
        }
        let (y_sum, y_mean, y_ss_centered) = two_pass_mean_ss(&data.y);
        if !y_ss_centered.is_finite() || y_ss_centered <= 0.0 {
            return Err(BfError::Design(
                "Dependent variable has zero variance".into(),
            ));
        }
        let inv_y_norm = 1.0 / y_ss_centered.sqrt();

        let mut cov_means = Vec::with_capacity(cov_var_names.len());
        let mut cov_slices: Vec<&[f64]> = Vec::with_capacity(cov_var_names.len());
        for cname in &cov_var_names {
            let Column::Continuous(vals) = &data.columns[cname] else {
                unreachable!()
            };
            let (_, mean, ss) = two_pass_mean_ss(vals);
            if ss <= 0.0 || !ss.is_finite() {
                return Err(BfError::Design(format!(
                    "Continuous covariate '{cname}' has zero variance"
                )));
            }
            cov_means.push(mean);
            cov_slices.push(vals.as_slice());
        }

        let fixed_slices: Vec<&[usize]> = fixed_var_names
            .iter()
            .map(|name| match &data.columns[name] {
                Column::Factor { codes, .. } => codes.as_slice(),
                _ => unreachable!(),
            })
            .collect();

        // 3. Compile terms into fixed/continuous (`0..p_f_max`) and random (`0..k_max`) evaluators
        let (term_metas, compiled_f, compiled_r, p_f_max, k_max) = compile_terms(
            terms,
            rscales,
            &fixed_var_idx,
            &fixed_levels,
            &fixed_level_names,
            &cov_var_idx,
            &cov_means,
            shared_group_var.as_deref(),
            n_groups,
        )?;
        let p_k_max = p_f_max + 1;

        // 4. Stream rows!
        let accum = if k_max == 0 {
            // Pure fixed / continuous design: parallelize directly over row chunks!
            const CHUNK: usize = 16_384;
            let n_chunks = (n + CHUNK - 1) / CHUNK;
            (0..n_chunks)
                .into_par_iter()
                .map(|ci| {
                    let start = ci * CHUNK;
                    let end = (start + CHUNK).min(n);
                    let mut acc = ChunkAccum::new(p_k_max);
                    let mut f_row = vec![0.0; p_k_max];
                    let mut f_codes = vec![0usize; fixed_slices.len()];
                    let mut c_vals = vec![0.0; cov_slices.len()];
                    let mut sa = Vec::with_capacity(p_f_max.max(4));
                    let mut sb = Vec::with_capacity(p_f_max.max(4));
                    for row in start..end {
                        for (j, sl) in fixed_slices.iter().enumerate() {
                            f_codes[j] = sl[row];
                        }
                        for (j, sl) in cov_slices.iter().enumerate() {
                            c_vals[j] = sl[row];
                        }
                        for ct in &compiled_f {
                            ct.eval_row(&f_codes, &c_vals, &mut f_row, &mut sa, &mut sb);
                        }
                        f_row[p_f_max] = 1.0;
                        let yh = (data.y[row] - y_mean) * inv_y_norm;
                        for i in 0..p_k_max {
                            let fi = f_row[i];
                            acc.r_k[i] += fi * yh;
                            for j in i..p_k_max {
                                let prod = fi * f_row[j];
                                acc.ktk[(i, j)] += prod;
                                if j != i {
                                    acc.ktk[(j, i)] += prod;
                                }
                            }
                        }
                    }
                    acc
                })
                .reduce(|| ChunkAccum::new(p_k_max), ChunkAccum::merge)
        } else {
            // Single-group random effects: build CSR index by group so we stream per subject!
            let gvar = shared_group_var.as_ref().unwrap();
            let mut counts = vec![0u32; n_groups];
            match &data.columns[gvar] {
                Column::Factor { codes, .. } => {
                    for &g in codes {
                        counts[g] += 1;
                    }
                }
                Column::RandomIndex { codes, .. } => {
                    for &g in codes {
                        counts[g as usize] += 1;
                    }
                }
                Column::Continuous(_) => unreachable!(),
            }
            let mut offsets = Vec::with_capacity(n_groups + 1);
            let mut total = 0usize;
            for &c in &counts {
                offsets.push(total);
                total += c as usize;
            }
            offsets.push(total);

            let mut cursor = offsets[..n_groups].to_vec();
            let mut row_order = vec![0u32; n];
            match &data.columns[gvar] {
                Column::Factor { codes, .. } => {
                    for (row, &g) in codes.iter().enumerate() {
                        row_order[cursor[g]] = row as u32;
                        cursor[g] += 1;
                    }
                }
                Column::RandomIndex { codes, .. } => {
                    for (row, &g) in codes.iter().enumerate() {
                        let gi = g as usize;
                        row_order[cursor[gi]] = row as u32;
                        cursor[gi] += 1;
                    }
                }
                Column::Continuous(_) => unreachable!(),
            }

            const SUBJ_CHUNK: usize = 4_096;
            let n_chunks = (n_groups + SUBJ_CHUNK - 1) / SUBJ_CHUNK;
            (0..n_chunks)
                .into_par_iter()
                .map(|ci| {
                    let s_start = ci * SUBJ_CHUNK;
                    let s_end = (s_start + SUBJ_CHUNK).min(n_groups);
                    let mut acc = ChunkAccum::new(p_k_max);
                    let mut f_row = vec![0.0; p_k_max];
                    let mut r_row = vec![0.0; k_max];
                    let mut f_codes = vec![0usize; fixed_slices.len()];
                    let mut c_vals = vec![0.0; cov_slices.len()];
                    let mut sa = Vec::with_capacity(p_f_max.max(k_max).max(4));
                    let mut sb = Vec::with_capacity(p_f_max.max(k_max).max(4));

                    for s in s_start..s_end {
                        let mut xtx_s = DMatrix::zeros(k_max, k_max);
                        let mut u_s = DMatrix::zeros(k_max, p_k_max);
                        let mut r_s = DVector::zeros(k_max);

                        for &row_u32 in &row_order[offsets[s]..offsets[s + 1]] {
                            let row = row_u32 as usize;
                            for (j, sl) in fixed_slices.iter().enumerate() {
                                f_codes[j] = sl[row];
                            }
                            for (j, sl) in cov_slices.iter().enumerate() {
                                c_vals[j] = sl[row];
                            }
                            for ct in &compiled_f {
                                ct.eval_row(&f_codes, &c_vals, &mut f_row, &mut sa, &mut sb);
                            }
                            f_row[p_f_max] = 1.0;
                            for ct in &compiled_r {
                                ct.eval_row(&f_codes, &c_vals, &mut r_row, &mut sa, &mut sb);
                            }
                            let yh = (data.y[row] - y_mean) * inv_y_norm;

                            // Accumulate K^T K and K^T y_hat
                            for i in 0..p_k_max {
                                let fi = f_row[i];
                                acc.r_k[i] += fi * yh;
                                for j in i..p_k_max {
                                    let prod = fi * f_row[j];
                                    acc.ktk[(i, j)] += prod;
                                    if j != i {
                                        acc.ktk[(j, i)] += prod;
                                    }
                                }
                            }
                            // Accumulate subject s blocks
                            for a in 0..k_max {
                                let ra = r_row[a];
                                r_s[a] += ra * yh;
                                for b in a..k_max {
                                    let prod = ra * r_row[b];
                                    xtx_s[(a, b)] += prod;
                                    if b != a {
                                        xtx_s[(b, a)] += prod;
                                    }
                                }
                                for i in 0..p_k_max {
                                    u_s[(a, i)] += ra * f_row[i];
                                }
                            }
                        }

                        acc.push_group(xtx_s, u_s, r_s);
                    }
                    acc
                })
                .reduce(|| ChunkAccum::new(p_k_max), ChunkAccum::merge)
        };

        let mut r_k = accum.r_k;
        r_k[p_f_max] = 0.0; // Exact: 1^T y_hat == 0

        Ok(Some(Self {
            n,
            y_sum,
            y_ss_centered,
            rscale_cont: rscales.rscale_cont,
            n_groups,
            k_max,
            p_f_max,
            p_k_max,
            terms: term_metas,
            ktk: accum.ktk,
            r_k,
            clusters: accum.clusters,
        }))
    }

    /// Build a streaming maximal design directly from wide repeated-measures columns
    /// with ZERO melting, ZERO string allocation, and < 1 MB working RAM even at 10M subjects!
    // @method: design-streaming-wide
    pub fn build_from_wide(
        wide: &WideRmData<'_>,
        terms: &[Term],
        rscales: &RScaleConfig,
    ) -> Result<Self> {
        let n_subj = wide.n_subjects;
        let n_cells = wide.cells.len();
        if n_subj < 2 {
            return Err(BfError::InsufficientData(
                "At least 2 subjects are required".into(),
            ));
        }
        if n_cells < 2 {
            return Err(BfError::Design(
                "Repeated measures design requires at least 2 cells".into(),
            ));
        }

        // Validate cell count matches product of RM factor levels
        let expected_cells: usize = wide.rm_factors.iter().map(|(_, nl)| *nl).product();
        if expected_cells != n_cells {
            return Err(BfError::InvalidInput(format!(
                "Expected {expected_cells} RM cells, got {n_cells}"
            )));
        }
        for (ci, cell) in wide.cells.iter().enumerate() {
            if cell.len() != n_subj {
                return Err(BfError::InvalidInput(format!(
                    "RM cell {ci} length {} != n_subjects {n_subj}",
                    cell.len()
                )));
            }
        }
        for (name, nl, codes) in &wide.between_factors {
            if *nl < 2 {
                return Err(BfError::Design(format!(
                    "Between-subject factor '{name}' must have >= 2 levels"
                )));
            }
            if codes.len() != n_subj {
                return Err(BfError::InvalidInput(format!(
                    "Between-subject factor '{name}' length {} != n_subjects {n_subj}",
                    codes.len()
                )));
            }
            if codes.iter().any(|&c| (c as usize) >= *nl) {
                return Err(BfError::InvalidInput(format!(
                    "Between-subject factor '{name}' has code out of range 0..{nl}"
                )));
            }
        }
        for (name, vals) in &wide.covariates {
            if vals.len() != n_subj {
                return Err(BfError::InvalidInput(format!(
                    "Covariate '{name}' length {} != n_subjects {n_subj}",
                    vals.len()
                )));
            }
        }

        let n_obs = n_subj * n_cells;

        // 1. Two-pass parallel chunked mean & SS over all cells (validating finiteness too!)
        let (y_sum, y_mean, y_ss_centered) = two_pass_wide_cells(&wide.cells)?;
        let inv_y_norm = if y_ss_centered > 0.0 {
            1.0 / y_ss_centered.sqrt()
        } else {
            return Err(BfError::Design(
                "Dependent variable has zero variance across all repeated measures cells".into(),
            ));
        };

        // 2. Two-pass mean & variance check for covariates (constant across cells per subject -> same mean!)
        let mut cov_var_idx: HashMap<String, usize> = HashMap::new();
        let mut cov_means: Vec<f64> = Vec::with_capacity(wide.covariates.len());
        for (idx, (name, vals)) in wide.covariates.iter().enumerate() {
            if vals.iter().any(|v| !v.is_finite()) {
                return Err(BfError::InvalidInput(format!(
                    "Covariate '{name}' contains NaN or Inf"
                )));
            }
            let (_, mean, ss) = two_pass_mean_ss(vals);
            if ss <= 0.0 || !ss.is_finite() {
                return Err(BfError::Design(format!(
                    "Continuous covariate '{name}' has zero variance"
                )));
            }
            cov_var_idx.insert(name.clone(), idx);
            cov_means.push(mean);
        }

        // 3. Map fixed factors: first all RM factors (0..n_rm), then all between-subject factors
        let n_rm = wide.rm_factors.len();
        let n_bs = wide.between_factors.len();
        let mut fixed_var_idx: HashMap<String, usize> = HashMap::new();
        let mut fixed_levels: Vec<usize> = Vec::with_capacity(n_rm + n_bs);
        let mut fixed_level_names: Vec<Vec<String>> = Vec::with_capacity(n_rm + n_bs);
        let resolve_level_names = |name: &str, nl: usize| -> Result<Vec<String>> {
            if let Some(lvls) = wide.factor_levels.get(name) {
                if lvls.len() != nl {
                    return Err(BfError::InvalidInput(format!(
                        "factor_levels['{name}'] length {} != expected {nl}",
                        lvls.len()
                    )));
                }
                Ok(lvls.clone())
            } else {
                Ok((0..nl).map(|i| i.to_string()).collect())
            }
        };
        for (idx, (name, nl)) in wide.rm_factors.iter().enumerate() {
            if *nl < 2 {
                return Err(BfError::Design(format!(
                    "RM factor '{name}' must have >= 2 levels"
                )));
            }
            fixed_var_idx.insert(name.clone(), idx);
            fixed_levels.push(*nl);
            fixed_level_names.push(resolve_level_names(name, *nl)?);
        }
        for (bi, (name, nl, _)) in wide.between_factors.iter().enumerate() {
            fixed_var_idx.insert(name.clone(), n_rm + bi);
            fixed_levels.push(*nl);
            fixed_level_names.push(resolve_level_names(name, *nl)?);
        }

        // Precompute RM level code tuple for each cell `c in 0..n_cells` (first RM factor varies slowest)
        let mut cell_rm_codes: Vec<Vec<usize>> = Vec::with_capacity(n_cells);
        for c in 0..n_cells {
            let mut rem = c;
            let mut tuple = vec![0usize; n_rm];
            for fi in (0..n_rm).rev() {
                let nl = wide.rm_factors[fi].1;
                tuple[fi] = rem % nl;
                rem /= nl;
            }
            cell_rm_codes.push(tuple);
        }

        // 4. Compile terms
        let (term_metas, compiled_f, compiled_r, p_f_max, k_max) = compile_terms(
            terms,
            rscales,
            &fixed_var_idx,
            &fixed_levels,
            &fixed_level_names,
            &cov_var_idx,
            &cov_means,
            Some(wide.subject_col.as_str()),
            n_subj,
        )?;
        let p_k_max = p_f_max + 1;

        // Validate that random terms in wide RM-ANOVA only interact with within-subject RM factors
        for meta in &term_metas {
            if meta.kind == TermKind::Random {
                for comp in &meta.term.components {
                    if comp != &wide.subject_col {
                        let is_rm = wide.rm_factors.iter().any(|(name, _)| name == comp);
                        if !is_rm {
                            return Err(BfError::Design(format!(
                                "Random term '{}' contains non-RM component '{}'",
                                meta.term.label(),
                                comp
                            )));
                        }
                    }
                }
            }
        }

        // Precompute within-subject random design matrix `X_0` (`n_cells x k_max`) AND `Xtx_0 = X_0^T X_0`
        // ONCE before scanning subjects! Every subject shares this exact `X_0` and `Xtx_0`!
        let mut x0_rows: Vec<Vec<f64>> = vec![vec![0.0; k_max]; n_cells];
        let mut xtx_0 = DMatrix::zeros(k_max, k_max);
        if k_max > 0 {
            let dummy_cov = vec![0.0; wide.covariates.len()];
            let mut f_codes = vec![0usize; n_rm + n_bs];
            let mut sa = Vec::with_capacity(k_max.max(4));
            let mut sb = Vec::with_capacity(k_max.max(4));
            for c in 0..n_cells {
                f_codes[..n_rm].copy_from_slice(&cell_rm_codes[c]);
                for ct in &compiled_r {
                    ct.eval_row(&f_codes, &dummy_cov, &mut x0_rows[c], &mut sa, &mut sb);
                }
                for a in 0..k_max {
                    let ra = x0_rows[c][a];
                    for b in a..k_max {
                        let prod = ra * x0_rows[c][b];
                        xtx_0[(a, b)] += prod;
                        if b != a {
                            xtx_0[(b, a)] += prod;
                        }
                    }
                }
            }
        }

        // 5. Parallel chunked single-pass scan over subjects `0..n_subj`!
        const SUBJ_CHUNK: usize = 8_192;
        let n_chunks = (n_subj + SUBJ_CHUNK - 1) / SUBJ_CHUNK;
        let k_tri = k_max * (k_max + 1) / 2;

        struct WideChunkAccum {
            ktk: DMatrix<f64>,
            r_k: DVector<f64>,
            count: usize,
            sym_rr: Vec<f64>,
            sym_ur: Vec<f64>,
            sym_uu: Vec<f64>,
        }

        let accum = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let s_start = ci * SUBJ_CHUNK;
                let s_end = (s_start + SUBJ_CHUNK).min(n_subj);
                let mut ktk = DMatrix::zeros(p_k_max, p_k_max);
                let mut r_k = DVector::zeros(p_k_max);
                let mut sym_rr = vec![0.0; k_tri];
                let mut sym_ur = vec![0.0; k_tri * p_k_max];
                let mut sym_uu = vec![0.0; k_tri * p_k_max * p_k_max];

                let mut f_row = vec![0.0; p_k_max];
                let mut f_codes = vec![0usize; n_rm + n_bs];
                let mut c_vals = vec![0.0; wide.covariates.len()];
                let mut sa = Vec::with_capacity(p_f_max.max(4));
                let mut sb = Vec::with_capacity(p_f_max.max(4));

                let mut u_s = DMatrix::zeros(k_max, p_k_max);
                let mut r_s = DVector::zeros(k_max);

                for s in s_start..s_end {
                    for bi in 0..n_bs {
                        f_codes[n_rm + bi] = wide.between_factors[bi].2[s] as usize;
                    }
                    for ci_cov in 0..wide.covariates.len() {
                        c_vals[ci_cov] = wide.covariates[ci_cov].1[s];
                    }
                    if k_max > 0 {
                        u_s.fill(0.0);
                        r_s.fill(0.0);
                    }

                    for c in 0..n_cells {
                        f_codes[..n_rm].copy_from_slice(&cell_rm_codes[c]);
                        for ct in &compiled_f {
                            ct.eval_row(&f_codes, &c_vals, &mut f_row, &mut sa, &mut sb);
                        }
                        f_row[p_f_max] = 1.0;
                        let yh = (wide.cells[c][s] - y_mean) * inv_y_norm;

                        for i in 0..p_k_max {
                            let fi = f_row[i];
                            r_k[i] += fi * yh;
                            for j in i..p_k_max {
                                let prod = fi * f_row[j];
                                ktk[(i, j)] += prod;
                                if j != i {
                                    ktk[(j, i)] += prod;
                                }
                            }
                        }

                        if k_max > 0 {
                            let x0 = &x0_rows[c];
                            for a in 0..k_max {
                                let ra = x0[a];
                                r_s[a] += ra * yh;
                                for i in 0..p_k_max {
                                    u_s[(a, i)] += ra * f_row[i];
                                }
                            }
                        }
                    }

                    if k_max > 0 {
                        PatternCluster::fold_into_tensors(
                            k_max,
                            p_k_max,
                            &u_s,
                            &r_s,
                            &mut sym_rr,
                            &mut sym_ur,
                            &mut sym_uu,
                        );
                    }
                }

                WideChunkAccum {
                    ktk,
                    r_k,
                    count: s_end - s_start,
                    sym_rr,
                    sym_ur,
                    sym_uu,
                }
            })
            .reduce(
                || WideChunkAccum {
                    ktk: DMatrix::zeros(p_k_max, p_k_max),
                    r_k: DVector::zeros(p_k_max),
                    count: 0,
                    sym_rr: vec![0.0; k_tri],
                    sym_ur: vec![0.0; k_tri * p_k_max],
                    sym_uu: vec![0.0; k_tri * p_k_max * p_k_max],
                },
                |mut a, b| {
                    a.ktk += b.ktk;
                    a.r_k += b.r_k;
                    a.count += b.count;
                    for (dst, src) in a.sym_rr.iter_mut().zip(b.sym_rr.iter()) {
                        *dst += *src;
                    }
                    for (dst, src) in a.sym_ur.iter_mut().zip(b.sym_ur.iter()) {
                        *dst += *src;
                    }
                    for (dst, src) in a.sym_uu.iter_mut().zip(b.sym_uu.iter()) {
                        *dst += *src;
                    }
                    a
                },
            );

        let mut r_k = accum.r_k;
        r_k[p_f_max] = 0.0;

        let clusters = if k_max > 0 {
            vec![PatternCluster::Collapsed {
                xtx_0,
                count: accum.count,
                k: k_max,
                p_k: p_k_max,
                sym_rr: accum.sym_rr,
                sym_ur: accum.sym_ur,
                sym_uu: accum.sym_uu,
            }]
        } else {
            Vec::new()
        };

        Ok(Self {
            n: n_obs,
            y_sum,
            y_ss_centered,
            rscale_cont: rscales.rscale_cont,
            n_groups: n_subj,
            k_max,
            p_f_max,
            p_k_max,
            terms: term_metas,
            ktk: accum.ktk,
            r_k,
            clusters,
        })
    }

    /// Slice exact sufficient statistics for any candidate subset of `term_indices` in O(1) time.
    pub fn slice_submodel(&self, term_indices: &[usize]) -> SubModelSufficient {
        let mut non_cont_terms = Vec::new();
        let mut cont_terms = Vec::new();
        for &ti in term_indices {
            if self.terms[ti].kind == TermKind::Continuous {
                cont_terms.push(ti);
            } else {
                non_cont_terms.push(ti);
            }
        }

        let mut ordered_terms = Vec::with_capacity(term_indices.len());
        let mut g_block_sizes = Vec::new();
        let mut g_rscales = Vec::new();
        let mut g_kinds = Vec::new();

        let mut fixed_k_cols = Vec::new();
        let mut fixed_col_to_g = Vec::new();
        let mut kept_r = Vec::new();
        let mut group_col_to_g = Vec::new();
        let mut p_non_cont = 0usize;

        for (local_g_idx, &ti) in non_cont_terms.iter().enumerate() {
            let meta = &self.terms[ti];
            ordered_terms.push(ti);
            g_block_sizes.push(meta.total_params);
            g_rscales.push(meta.rscale);
            g_kinds.push(meta.kind);
            p_non_cont += meta.total_params;

            match meta.kind {
                TermKind::Fixed => {
                    for c in meta.offset..(meta.offset + meta.width) {
                        fixed_k_cols.push(c);
                        fixed_col_to_g.push(local_g_idx);
                    }
                }
                TermKind::Random => {
                    for c in meta.offset..(meta.offset + meta.width) {
                        kept_r.push(c);
                        group_col_to_g.push(local_g_idx);
                    }
                }
                TermKind::Continuous => unreachable!(),
            }
        }

        let p_ff = fixed_k_cols.len();
        let mut cont_k_cols = Vec::new();
        let cont_g_idx = non_cont_terms.len();
        for &ti in &cont_terms {
            let meta = &self.terms[ti];
            ordered_terms.push(ti);
            for c in meta.offset..(meta.offset + meta.width) {
                fixed_k_cols.push(c);
                cont_k_cols.push(c);
                fixed_col_to_g.push(cont_g_idx);
            }
        }
        let p_cont = cont_k_cols.len();
        if p_cont > 0 {
            g_block_sizes.push(p_cont);
            g_rscales.push(self.rscale_cont);
            g_kinds.push(TermKind::Continuous);
        }

        let p_f = p_ff + p_cont;
        let p_k = p_f + 1;
        let p = p_non_cont + p_cont;

        // Append intercept column index `p_f_max` at the end of `fixed_k_cols`
        fixed_k_cols.push(self.p_f_max);

        // Compute continuous whitening `R_c^{-1}` if continuous covariates are present
        let inv_n = 1.0 / (self.n as f64);
        let cont_r_inv = if p_cont > 0 {
            let mut p_c = DMatrix::zeros(p_cont, p_cont);
            for (i, &ci) in cont_k_cols.iter().enumerate() {
                let sum_i = self.ktk[(ci, self.p_f_max)];
                for (j, &cj) in cont_k_cols.iter().enumerate() {
                    let sum_j = self.ktk[(cj, self.p_f_max)];
                    let xtx_c_ij = self.ktk[(ci, cj)] - sum_i * sum_j * inv_n;
                    p_c[(i, j)] = xtx_c_ij * inv_n;
                }
            }
            compute_cont_whitening(&p_c)
        } else {
            None
        };

        // Slice K^T K and r_K for this submodel
        let mut ktk = DMatrix::zeros(p_k, p_k);
        let mut r_k = DVector::zeros(p_k);
        for (i, &ci) in fixed_k_cols.iter().enumerate() {
            r_k[i] = self.r_k[ci];
            for (j, &cj) in fixed_k_cols.iter().enumerate() {
                ktk[(i, j)] = self.ktk[(ci, cj)];
            }
        }
        r_k[p_f] = 0.0;

        let t_k = cont_r_inv.as_ref().map(|r_inv| {
            let mut tk = DMatrix::identity(p_k, p_k);
            tk.view_mut((p_ff, p_ff), (p_cont, p_cont)).copy_from(r_inv);
            tk
        });
        if let Some(ref tk) = t_k {
            ktk = tk.transpose() * ktk * tk;
            r_k = tk.transpose() * r_k;
        }

        if kept_r.is_empty() {
            // Pure fixed/continuous submodel: form exact centered `p_f x p_f` matrices directly!
            let y_norm = self.y_ss_centered.sqrt();
            let mut xtx_centered = DMatrix::zeros(p_f, p_f);
            let mut xty_centered = DVector::zeros(p_f);
            for i in 0..p_f {
                xty_centered[i] = r_k[i] * y_norm;
                let si = ktk[(i, p_f)];
                for j in 0..p_f {
                    let sj = ktk[(j, p_f)];
                    xtx_centered[(i, j)] = ktk[(i, j)] - si * sj * inv_n;
                }
            }

            SubModelSufficient {
                n: self.n,
                p,
                p_non_cont,
                p_cont,
                y_ss_centered: self.y_ss_centered,
                y_sum: self.y_sum,
                term_indices: ordered_terms,
                g_block_sizes,
                g_rscales,
                g_kinds,
                xtx_centered,
                xty_centered,
                cont_r_inv,
                schur: None,
            }
        } else {
            // Random-effects submodel: slice & whiten collapsed clusters in O(1)!
            let k_per_group = kept_r.len();
            let clusters: Vec<PatternCluster> = self
                .clusters
                .iter()
                .map(|cl| cl.slice_and_whiten(&kept_r, &fixed_k_cols, t_k.as_ref()))
                .collect();

            let schur = SchurRandomPlan {
                n_groups: self.n_groups,
                k_per_group,
                p_f,
                p_k,
                ktk,
                r_k,
                fixed_col_to_g,
                group_col_to_g,
                clusters,
            };

            SubModelSufficient {
                n: self.n,
                p,
                p_non_cont,
                p_cont,
                y_ss_centered: self.y_ss_centered,
                y_sum: self.y_sum,
                term_indices: ordered_terms,
                g_block_sizes,
                g_rscales,
                g_kinds,
                xtx_centered: DMatrix::zeros(0, 0),
                xty_centered: DVector::zeros(0),
                cont_r_inv,
                schur: Some(schur),
            }
        }
    }

    /// Return the exact sample column means of `[X_F, Z_C]` (in `sub.term_indices` order,
    /// with continuous whitening `R_c^{-T}` applied) for a pure fixed/continuous submodel.
    pub fn fixed_column_means(&self, sub: &SubModelSufficient) -> DVector<f64> {
        let inv_n = 1.0 / (self.n as f64);
        let mut fixed_means = Vec::new();
        let mut cont_means = Vec::new();
        for &ti in &sub.term_indices {
            let meta = &self.terms[ti];
            match meta.kind {
                TermKind::Fixed => {
                    for c in meta.offset..(meta.offset + meta.width) {
                        fixed_means.push(self.ktk[(c, self.p_f_max)] * inv_n);
                    }
                }
                TermKind::Continuous => {
                    for c in meta.offset..(meta.offset + meta.width) {
                        cont_means.push(self.ktk[(c, self.p_f_max)] * inv_n);
                    }
                }
                TermKind::Random => {}
            }
        }
        let p_ff = fixed_means.len();
        let p_cont = cont_means.len();
        let mut out = DVector::zeros(p_ff + p_cont);
        for i in 0..p_ff {
            out[i] = fixed_means[i];
        }
        if p_cont > 0 {
            let raw_c = DVector::from_vec(cont_means);
            let w_c = if let Some(ref r_inv) = sub.cont_r_inv {
                r_inv.transpose() * raw_c
            } else {
                raw_c
            };
            for j in 0..p_cont {
                out[p_ff + j] = w_c[j];
            }
        }
        out
    }
}

/// Compile model terms into fixed/continuous and random per-row evaluators.
#[allow(clippy::too_many_arguments)]
fn compile_terms(
    terms: &[Term],
    rscales: &RScaleConfig,
    fixed_var_idx: &HashMap<String, usize>,
    fixed_levels: &[usize],
    fixed_level_names: &[Vec<String>],
    cov_var_idx: &HashMap<String, usize>,
    cov_means: &[f64],
    shared_group_var: Option<&str>,
    n_groups: usize,
) -> Result<(
    Vec<StreamingTermMeta>,
    Vec<CompiledTerm>,
    Vec<CompiledTerm>,
    usize,
    usize,
)> {
    let contrasts: Vec<DMatrix<f64>> = fixed_levels
        .iter()
        .map(|&a| orthonormal_sum_to_zero(a))
        .collect();

    let mut metas = Vec::with_capacity(terms.len());
    let mut compiled_f = Vec::new();
    let mut compiled_r = Vec::new();
    let mut p_f_cursor = 0usize;
    let mut k_cursor = 0usize;

    for term in terms {
        if term.components.is_empty() {
            return Err(BfError::Design("Empty term".into()));
        }
        let mut has_cont = false;
        let mut has_rand = false;
        let mut comps = Vec::with_capacity(term.components.len());
        let mut unreduce_parts: Vec<(Vec<String>, DMatrix<f64>)> = Vec::new();
        let mut width = 1usize;

        for comp in &term.components {
            if shared_group_var == Some(comp.as_str()) {
                has_rand = true;
            } else if let Some(&vidx) = fixed_var_idx.get(comp) {
                let q = contrasts[vidx].clone();
                width *= q.ncols();
                let names: Vec<String> = fixed_level_names[vidx]
                    .iter()
                    .map(|l| format!("{comp}-{l}"))
                    .collect();
                unreduce_parts.push((names, q.clone()));
                comps.push(EvalComp::FixedFactor { var_idx: vidx, q });
            } else if let Some(&cidx) = cov_var_idx.get(comp) {
                has_cont = true;
                unreduce_parts.push((vec![comp.clone()], DMatrix::from_element(1, 1, 1.0)));
                comps.push(EvalComp::Continuous {
                    cov_idx: cidx,
                    mean: cov_means[cidx],
                });
            } else {
                return Err(BfError::Design(format!("Unknown variable '{comp}'")));
            }
        }

        if has_cont && has_rand {
            return Err(BfError::Design(format!(
                "Random-continuous interaction '{}' is not supported in streaming designs",
                term.label()
            )));
        }

        let kind = if has_cont {
            TermKind::Continuous
        } else if has_rand {
            TermKind::Random
        } else {
            TermKind::Fixed
        };

        let rscale = rscales.lookup_effect(term).unwrap_or(match kind {
            TermKind::Fixed => rscales.rscale_fixed,
            TermKind::Random => rscales.rscale_random,
            TermKind::Continuous => rscales.rscale_cont,
        });

        match kind {
            TermKind::Fixed | TermKind::Continuous => {
                let mut level_names = unreduce_parts[0].0.clone();
                let mut unreduce = unreduce_parts[0].1.clone();
                for (part_names, part_q) in &unreduce_parts[1..] {
                    unreduce = kronecker_product(&unreduce, part_q);
                    let mut next_names = Vec::with_capacity(level_names.len() * part_names.len());
                    for n1 in &level_names {
                        for n2 in part_names {
                            next_names.push(format!("{n1}:{n2}"));
                        }
                    }
                    level_names = next_names;
                }
                let offset = p_f_cursor;
                p_f_cursor += width;
                metas.push(StreamingTermMeta {
                    term: term.clone(),
                    kind,
                    rscale,
                    offset,
                    width,
                    total_params: width,
                    level_names,
                    unreduce_matrix: Some(unreduce),
                });
                compiled_f.push(CompiledTerm {
                    offset,
                    width,
                    comps,
                });
            }
            TermKind::Random => {
                let offset = k_cursor;
                k_cursor += width;
                metas.push(StreamingTermMeta {
                    term: term.clone(),
                    kind,
                    rscale,
                    offset,
                    width,
                    total_params: n_groups * width,
                    level_names: Vec::new(),
                    unreduce_matrix: None,
                });
                compiled_r.push(CompiledTerm {
                    offset,
                    width,
                    comps,
                });
            }
        }
    }

    Ok((metas, compiled_f, compiled_r, p_f_cursor, k_cursor))
}

/// Compute Zellner whitening factor `T_c` for the merged continuous covariance `P_c = X_{c,c}^T X_{c,c} / N`.
///
/// Uses fast Cholesky `R_c^{-1}` when `P_c` is SPD, and falls back to the exact symmetric
/// Moore-Penrose inverse square root `V diag(lam^{-1/2}) V^T` when `P_c` is rank-deficient
/// (collinear covariates or empty interaction cells), so null directions drop out cleanly
/// instead of silently skipping Zellner whitening.
// @method: design-cont-whitening
fn compute_cont_whitening(p_c: &DMatrix<f64>) -> Option<DMatrix<f64>> {
    let p_cont = p_c.nrows();
    if p_cont == 0 {
        return None;
    }
    if let Some(chol_pc) = p_c.clone().cholesky() {
        let r_c = chol_pc.l().transpose();
        if let Some(r_inv) = r_c.solve_upper_triangular(&DMatrix::identity(p_cont, p_cont)) {
            if r_inv.iter().all(|v| v.is_finite()) {
                return Some(r_inv);
            }
        }
    }
    // Rank-deficient fallback: symmetric eigendecomposition pseudoinverse square root
    let mut sym = p_c.clone();
    for i in 0..p_cont {
        for j in (i + 1)..p_cont {
            let avg = 0.5 * (sym[(i, j)] + sym[(j, i)]);
            sym[(i, j)] = avg;
            sym[(j, i)] = avg;
        }
    }
    let eig = sym.symmetric_eigen();
    let max_ev = eig
        .eigenvalues
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    if !max_ev.is_finite() || max_ev <= 0.0 {
        return None;
    }
    let tol = 1e-12 * max_ev;
    let inv_sqrt: DVector<f64> = eig.eigenvalues.map(|ev| {
        if ev > tol {
            1.0 / ev.sqrt()
        } else {
            0.0
        }
    });
    let t_c = &eig.eigenvectors * DMatrix::from_diagonal(&inv_sqrt) * eig.eigenvectors.transpose();
    if t_c.iter().all(|v| v.is_finite()) {
        Some(t_c)
    } else {
        None
    }
}

/// Chunked two-pass `(sum, mean, ss_centered)` for high floating-point accuracy up to 10M+ elements.
fn two_pass_mean_ss(vals: &[f64]) -> (f64, f64, f64) {
    const CHUNK: usize = 32_768;
    let n = vals.len();
    let sum: f64 = vals
        .par_chunks(CHUNK)
        .map(|ch| {
            let mut s = 0.0;
            for &v in ch {
                s += v;
            }
            s
        })
        .sum();
    let mean = sum / (n as f64);
    let ss: f64 = vals
        .par_chunks(CHUNK)
        .map(|ch| {
            let mut s = 0.0;
            for &v in ch {
                let d = v - mean;
                s += d * d;
            }
            s
        })
        .sum();
    (sum, mean, ss)
}

/// Chunked two-pass `(sum, mean, ss_centered)` across wide RM cell slices, verifying finiteness.
fn two_pass_wide_cells(cells: &[&[f64]]) -> Result<(f64, f64, f64)> {
    const CHUNK: usize = 32_768;
    let n_obs: usize = cells.iter().map(|c| c.len()).sum();
    let mut total_sum = 0.0;
    for cell in cells {
        let cell_sum: Result<f64> = cell
            .par_chunks(CHUNK)
            .map(|ch| {
                let mut s = 0.0;
                for &v in ch {
                    if !v.is_finite() {
                        return Err(BfError::InvalidInput(
                            "Response cell contains NaN or Inf".into(),
                        ));
                    }
                    s += v;
                }
                Ok(s)
            })
            .try_reduce(|| 0.0, |a, b| Ok(a + b));
        total_sum += cell_sum?;
    }
    let mean = total_sum / (n_obs as f64);
    let mut total_ss = 0.0;
    for cell in cells {
        let cell_ss: f64 = cell
            .par_chunks(CHUNK)
            .map(|ch| {
                let mut s = 0.0;
                for &v in ch {
                    let d = v - mean;
                    s += d * d;
                }
                s
            })
            .sum();
        total_ss += cell_ss;
    }
    Ok((total_sum, mean, total_ss))
}

/// Sliced sufficient statistics for a single candidate model.
#[derive(Debug, Clone)]
pub struct SubModelSufficient {
    pub n: usize,
    pub p: usize,
    pub p_non_cont: usize,
    pub p_cont: usize,
    pub y_ss_centered: f64,
    pub y_sum: f64,
    /// Ordered term indices: all non-continuous terms followed by all continuous terms.
    pub term_indices: Vec<usize>,
    pub g_block_sizes: Vec<usize>,
    pub g_rscales: Vec<f64>,
    pub g_kinds: Vec<TermKind>,
    pub xtx_centered: DMatrix<f64>,
    pub xty_centered: DVector<f64>,
    /// Inverse Cholesky factor `R_c^{-1}` mapping whitened continuous parameters back to raw scale.
    pub cont_r_inv: Option<DMatrix<f64>>,
    /// Optional exact Schur-complement fast path for block-diagonal random effects.
    pub schur: Option<SchurRandomPlan>,
}
