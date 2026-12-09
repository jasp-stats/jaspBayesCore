//! Precomputed sufficient statistics across the entire maximal design matrix,
//! merged Zellner continuous-block whitening (matching `BayesFactor::nWayAOV`),
//! and automatic detection of block-diagonal random-effect structures for
//! exact Schur-complement acceleration.

use nalgebra::{DMatrix, DVector};

use crate::design::contrasts::{build_term_block, TermBlock, TermKind};
use crate::design::{DataTable, RScaleConfig, Term};
use crate::error::Result;

/// Precomputed maximal design and cross-products shared across ALL candidate models.
///
/// Computing `X'X`, `X'y_centered`, and `X'1` once for the maximal model turns sub-model
/// construction into an instant `O(p^2)` slice instead of repeating `O(N * p^2)` work
/// for every model. All response cross-products are formed directly from `y_centered = y - y_bar`
/// (and unit-normalized for the Schur path) to eliminate shift/scale floating-point cancellation.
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
        let y_raw = DVector::from_column_slice(&data.y);
        let y_sum = y_raw.sum();
        let y_mean = y_sum / (n as f64);
        let y_centered = DVector::from_iterator(n, data.y.iter().map(|&v| v - y_mean));
        let y_ss_centered = y_centered.norm_squared();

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

        // Compute whitening matrix `R_c^{-1}` for the merged continuous block if present:
        // `P_c = X_{c,centered}^T X_{c,centered} / N = L_c L_c^T = R_c^T R_c`, `R_c = L_c^T`.
        // Whitened centered columns `Z_c = X_{c,centered} * R_c^{-1}` satisfy `Z_c^T Z_c / N = I_{p_cont}`!
        // This matches R `BayesFactor`'s C++ `jzs_sampler` and `jzs_Gibbs` (which center all columns
        // of `X` before forming the Zellner prior precision `(1/g_c) * (CnX_c^T CnX_c / N)`).
        let cont_r_inv = if p_cont > 0 {
            let inv_n = 1.0 / (self.n as f64);
            let mut p_c = DMatrix::zeros(p_cont, p_cont);
            for (i, &ci) in cont_col_indices.iter().enumerate() {
                for (j, &cj) in cont_col_indices.iter().enumerate() {
                    p_c[(i, j)] = self.xtx_centered[(ci, cj)] * inv_n;
                }
            }
            if let Some(chol_pc) = p_c.cholesky() {
                // L_c L_c^T = P_c => R_c = L_c^T, so R_c^{-1} solves R_c * R_inv = I
                let r_c = chol_pc.l().transpose();
                let r_inv = r_c
                    .solve_upper_triangular(&DMatrix::identity(p_cont, p_cont))
                    .unwrap_or_else(|| DMatrix::identity(p_cont, p_cont));

                // Apply block transformation `T = diag(I_{p_non_cont}, R_inv)`:
                // xtx_centered <- T^T * xtx_centered * T, xty_centered <- T^T * xty_centered
                let r_inv_t = r_inv.transpose();

                // Continuous-continuous block
                let s_cc = xtx_centered
                    .view((p_non_cont, p_non_cont), (p_cont, p_cont))
                    .into_owned();
                let s_cc_w = &r_inv_t * s_cc * &r_inv;
                xtx_centered
                    .view_mut((p_non_cont, p_non_cont), (p_cont, p_cont))
                    .copy_from(&s_cc_w);

                // Cross blocks between non-continuous and continuous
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

                // RHS vector continuous slice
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

        // Build augmented fixed columns: `[fixed_factor_cols, whitened_cont_cols, intercept_1]`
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
        let cont_g_idx = non_cont_terms.len(); // merged continuous block is last g-index
        for _ in 0..p_c {
            fixed_col_to_g.push(cont_g_idx);
        }

        let p_f = p_ff + p_c;
        let p_k = p_f + 1;

        // Use unit-norm centered response `y_hat = (y - y_bar) / ||y - y_bar||` for the Schur RHS!
        // Because the unpenalized intercept `1` is in `K`, the augmented quadratic form with `y_hat`
        // equals `R^2(g)` directly (`1^T y_hat = 0`, `||y_hat||^2 = 1`), completely eliminating
        // shift/scale floating-point cancellation even when `y ~ 1e6 + 1e-3`.
        let inv_y_norm = if self.y_ss_centered > 0.0 {
            1.0 / self.y_ss_centered.sqrt()
        } else {
            0.0
        };

        // First assemble unwhitened K^T K and r_K on `[fixed_raw_cols, cont_col_indices, 1]`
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
        r_k[p_f] = 0.0; // Exact: 1^T y_hat == 0

        // Build block transformation T_K = diag(I_{p_ff}, R_inv, 1) if continuous block exists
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

        let mut group_blocks = Vec::with_capacity(n_groups);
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

            group_blocks.push(GroupBlock { xtx_s, u_s, r_s });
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
            group_blocks,
        })
    }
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
    pub group_blocks: Vec<GroupBlock>,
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
