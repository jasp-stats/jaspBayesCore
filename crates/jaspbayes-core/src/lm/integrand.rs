//! High-performance evaluator for the Rouder et al. (2012) conditional log-Bayes factor
//! `log h(g)` and full log-target `log h(exp(u)) + log p(u)` in `u = log(g)` space.
//!
//! Automatically selects the fastest exact mathematical path:
//! 1. **1D Eigendecomposition** (`m == 1`, no Schur plan): pre-eigendecomposes `X'X` once,
//!    reducing every `log h(g)` call from `O(p^3)` to `O(p)`.
//! 2. **Pattern-Collapsed Block-Diagonal Schur Complement** (random effects like RM-ANOVA
//!    `subject` + random slopes): collapses all groups sharing the same within-group design
//!    `X_{R,s}^T X_{R,s}` into O(1) sufficient tensors, reducing `O((S*k)^3)` down to
//!    `O(M*k^3 + p_f^3)` (where `M = 1` for balanced RM-ANOVA of ANY `N`!) with **exact**
//!    double precision.
//! 3. **Dense Cholesky**: general multi-factor / crossed-random models.

use nalgebra::{DMatrix, DVector};

use crate::design::sufficient::{
    sym_pair_index, PatternCluster, SchurRandomPlan, SubModelSufficient,
};
use crate::math::special::log_dinv_chisq_1_log_g;

/// Precomputed eigendecomposition for the 1D `O(p)` fast path.
#[derive(Debug, Clone)]
struct Eigen1DPlan {
    eigenvalues: Vec<f64>,
    z_sq: Vec<f64>,
}

/// Evaluator for a single candidate linear model's `log h(g)` integrand.
#[derive(Debug, Clone)]
pub struct SubModelEvaluator {
    pub suff: SubModelSufficient,
    eigen_1d: Option<Eigen1DPlan>,
}

impl SubModelEvaluator {
    pub fn new(suff: SubModelSufficient) -> Self {
        // IMPORTANT: if `suff.schur` is present (e.g., 1-block RM-ANOVA null model `y ~ subject`
        // with `N = 10M` subjects), NEVER attempt a dense `p x p` eigendecomposition!
        let eigen_1d = if suff.schur.is_none()
            && suff.g_block_sizes.len() == 1
            && suff.p > 0
            && suff.xtx_centered.nrows() == suff.p
        {
            let eig = suff.xtx_centered.clone().symmetric_eigen();
            let z = eig.eigenvectors.transpose() * &suff.xty_centered;
            let eigenvalues: Vec<f64> = eig.eigenvalues.iter().map(|&lam| lam.max(0.0)).collect();
            let z_sq: Vec<f64> = z.iter().map(|&zi| zi * zi).collect();
            Some(Eigen1DPlan { eigenvalues, z_sq })
        } else {
            None
        };

        Self { suff, eigen_1d }
    }

    /// Number of `g` hyperparameters (effect blocks).
    #[inline]
    pub fn dim(&self) -> usize {
        self.suff.g_block_sizes.len()
    }

    /// Name of the active linear-algebra fast path.
    pub fn backend_name(&self) -> &'static str {
        if self.dim() == 0 {
            "null"
        } else if self.eigen_1d.is_some() {
            "eigen-1d-quad"
        } else if self.suff.schur.is_some() {
            "schur-block-random"
        } else {
            "dense-cholesky"
        }
    }

    /// Evaluate conditional `log h(g)` where `g = exp(u)` (given `u = log(g)`).
    pub fn log_h_from_log_g(&self, u: &[f64]) -> f64 {
        let m = self.dim();
        debug_assert_eq!(u.len(), m);
        if m == 0 {
            return 0.0;
        }

        if let Some(ref eig) = self.eigen_1d {
            return self.eval_eigen_1d(eig, u[0]);
        }

        if let Some(ref schur) = self.suff.schur {
            return self.eval_schur(schur, u);
        }

        self.eval_dense(u)
    }

    /// Evaluate `log h(exp(u)) + sum_i log p_prior(u_i)` (the full unnormalized log-integrand in `u = log(g)`).
    #[inline]
    pub fn log_target(&self, u: &[f64]) -> f64 {
        let lh = self.log_h_from_log_g(u);
        if !lh.is_finite() {
            return f64::NEG_INFINITY;
        }
        let mut lp = 0.0;
        for (&ui, &r) in u.iter().zip(self.suff.g_rscales.iter()) {
            lp += log_dinv_chisq_1_log_g(ui, r);
        }
        lh + lp
    }

    /// O(p) exact evaluation for 1-block models via precomputed eigenvalues.
    #[inline]
    fn eval_eigen_1d(&self, eig: &Eigen1DPlan, u: f64) -> f64 {
        // Clamp extreme u to avoid 0/inf arithmetic artifacts
        if !(-700.0..=700.0).contains(&u) {
            return f64::NEG_INFINITY;
        }
        let g = u.exp();
        let inv_g = (-u).exp();

        let mut log_det_term = 0.0;
        let mut quad_form = 0.0;
        for (&lam, &z2) in eig.eigenvalues.iter().zip(eig.z_sq.iter()) {
            log_det_term += (g * lam).ln_1p();
            quad_form += z2 / (lam + inv_g);
        }

        let r2 = quad_form / self.suff.y_ss_centered;
        if r2 >= 1.0 {
            return f64::NEG_INFINITY;
        }
        let one_minus_r2 = (1.0 - r2).max(1e-300);
        -0.5 * log_det_term - 0.5 * ((self.suff.n - 1) as f64) * one_minus_r2.ln()
    }

    /// Exact `O(M * k^3 + p_f^3)` evaluation via pattern-collapsed Schur complement on
    /// block-diagonal random effects (`M = 1` for balanced RM-ANOVA of ANY `N`!).
    pub fn eval_schur(&self, schur: &SchurRandomPlan, u: &[f64]) -> f64 {
        if u.iter().any(|&ui| !(-700.0..=700.0).contains(&ui)) {
            return f64::NEG_INFINITY;
        }
        let inv_g: Vec<f64> = u.iter().map(|&ui| (-ui).exp()).collect();

        // log det(D_g) = sum_i p_i * u_i
        let mut log_det_dg = 0.0;
        for (&p_i, &ui) in self.suff.g_block_sizes.iter().zip(u.iter()) {
            log_det_dg += (p_i as f64) * ui;
        }

        // Accumulate Schur complement `S_K = W - sum_s U_s^T B_s^{-1} U_s`
        // and reduced RHS `d_K = r_K - sum_s U_s^T B_s^{-1} r_s`
        // and `quad_R = sum_s r_s^T B_s^{-1} r_s`.
        let p_k = schur.p_k;
        let k = schur.k_per_group;

        let mut s_k = schur.ktk.clone();
        for (i, &g_idx) in schur.fixed_col_to_g.iter().enumerate() {
            s_k[(i, i)] += inv_g[g_idx];
        }
        let mut d_k = schur.r_k.clone();
        let mut log_det_br = 0.0;
        let mut quad_r = 0.0;

        // Precompute diagonal penalty vector for each group block
        let group_inv_g: Vec<f64> = schur
            .group_col_to_g
            .iter()
            .map(|&g_idx| inv_g[g_idx])
            .collect();

        for cluster in &schur.clusters {
            match cluster {
                PatternCluster::Single(gb) => {
                    if k == 1 {
                        let b = gb.xtx_s[(0, 0)] + group_inv_g[0];
                        if b <= 0.0 || !b.is_finite() {
                            return f64::NEG_INFINITY;
                        }
                        let inv_b = 1.0 / b;
                        log_det_br += b.ln();
                        let rs = gb.r_s[0];
                        quad_r += rs * rs * inv_b;
                        for i in 0..p_k {
                            let ui = gb.u_s[(0, i)];
                            d_k[i] -= ui * rs * inv_b;
                            let ui_inv_b = ui * inv_b;
                            for j in i..p_k {
                                let dec = ui_inv_b * gb.u_s[(0, j)];
                                s_k[(i, j)] -= dec;
                                if j != i {
                                    s_k[(j, i)] -= dec;
                                }
                            }
                        }
                    } else {
                        let mut b_s = gb.xtx_s.clone();
                        for c in 0..k {
                            b_s[(c, c)] += group_inv_g[c];
                        }
                        let Some(chol_b) = b_s.cholesky() else {
                            return f64::NEG_INFINITY;
                        };
                        let l_mat = chol_b.l();
                        for c in 0..k {
                            log_det_br += 2.0 * l_mat[(c, c)].ln();
                        }
                        let w_s = chol_b.solve(&gb.r_s);
                        quad_r += gb.r_s.dot(&w_s);
                        d_k -= gb.u_s.transpose() * &w_s;

                        let z_s = chol_b.solve(&gb.u_s);
                        s_k -= gb.u_s.transpose() * &z_s;
                    }
                }
                PatternCluster::Collapsed {
                    xtx_0,
                    count,
                    k: ck,
                    p_k: cpk,
                    sym_rr,
                    sym_ur,
                    sym_uu,
                } => {
                    debug_assert_eq!(*ck, k);
                    debug_assert_eq!(*cpk, p_k);
                    if k == 1 {
                        let b = xtx_0[(0, 0)] + group_inv_g[0];
                        if b <= 0.0 || !b.is_finite() {
                            return f64::NEG_INFINITY;
                        }
                        let inv_b = 1.0 / b;
                        log_det_br += (*count as f64) * b.ln();
                        quad_r += inv_b * sym_rr[0];
                        for i in 0..p_k {
                            d_k[i] -= inv_b * sym_ur[i];
                            let row_off = i * p_k;
                            for j in i..p_k {
                                let dec = inv_b * sym_uu[row_off + j];
                                s_k[(i, j)] -= dec;
                                if j != i {
                                    s_k[(j, i)] -= dec;
                                }
                            }
                        }
                    } else {
                        let mut b_0 = xtx_0.clone();
                        for c in 0..k {
                            b_0[(c, c)] += group_inv_g[c];
                        }
                        let Some(chol_b) = b_0.cholesky() else {
                            return f64::NEG_INFINITY;
                        };
                        let l_mat = chol_b.l();
                        let mut log_det_b0 = 0.0;
                        for c in 0..k {
                            log_det_b0 += 2.0 * l_mat[(c, c)].ln();
                        }
                        log_det_br += (*count as f64) * log_det_b0;

                        let m_mat = chol_b.inverse();
                        let pk2 = p_k * p_k;
                        for a in 0..k {
                            for b in a..k {
                                let m_ab = m_mat[(a, b)];
                                if m_ab == 0.0 {
                                    continue;
                                }
                                let ab = sym_pair_index(a, b, k);
                                quad_r += m_ab * sym_rr[ab];
                                let ur_off = ab * p_k;
                                let uu_off = ab * pk2;
                                for i in 0..p_k {
                                    d_k[i] -= m_ab * sym_ur[ur_off + i];
                                    let row_off = uu_off + i * p_k;
                                    for j in i..p_k {
                                        let dec = m_ab * sym_uu[row_off + j];
                                        s_k[(i, j)] -= dec;
                                        if j != i {
                                            s_k[(j, i)] -= dec;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Factor tiny (p_f + 1) x (p_f + 1) Schur complement S_K
        let Some(chol_sk) = s_k.cholesky() else {
            return f64::NEG_INFINITY;
        };
        let mut log_det_sk = 0.0;
        let l_sk = chol_sk.l();
        for i in 0..p_k {
            log_det_sk += 2.0 * l_sk[(i, i)].ln();
        }

        let sol_k = chol_sk.solve(&d_k);
        // Because `r_k` and `r_s` were formed with unit-norm centered `y_hat = (y - y_bar) / ||y - y_bar||`,
        // `r2 = quad_r + d_k^T S_K^{-1} d_k` equals `R^2(g)` directly with zero shift/scale cancellation!
        let r2 = quad_r + d_k.dot(&sol_k);
        if !r2.is_finite() || r2 >= 1.0 {
            return f64::NEG_INFINITY;
        }
        let one_minus_r2 = (1.0 - r2).max(1e-300);

        let log_det_a = log_det_br + log_det_sk - (self.suff.n as f64).ln();
        -0.5 * (log_det_dg + log_det_a) - 0.5 * ((self.suff.n - 1) as f64) * one_minus_r2.ln()
    }

    /// General dense Cholesky evaluation of `log h(exp(u))`.
    pub fn eval_dense(&self, u: &[f64]) -> f64 {
        if u.iter().any(|&ui| !(-700.0..=700.0).contains(&ui)) {
            return f64::NEG_INFINITY;
        }
        let p = self.suff.p;
        let mut a = self.suff.xtx_centered.clone();

        let mut log_det_dg = 0.0;
        let mut col = 0usize;
        for (&p_i, &ui) in self.suff.g_block_sizes.iter().zip(u.iter()) {
            let inv_gi = (-ui).exp();
            log_det_dg += (p_i as f64) * ui;
            for _ in 0..p_i {
                a[(col, col)] += inv_gi;
                col += 1;
            }
        }

        let Some(chol) = a.cholesky() else {
            return f64::NEG_INFINITY;
        };
        let l = chol.l();
        let mut log_det_a = 0.0;
        for i in 0..p {
            log_det_a += 2.0 * l[(i, i)].ln();
        }

        let sol = chol.solve(&self.suff.xty_centered);
        let quad_form = self.suff.xty_centered.dot(&sol);
        let r2 = quad_form / self.suff.y_ss_centered;
        if r2 >= 1.0 {
            return f64::NEG_INFINITY;
        }
        let one_minus_r2 = (1.0 - r2).max(1e-300);

        -0.5 * (log_det_dg + log_det_a) - 0.5 * ((self.suff.n - 1) as f64) * one_minus_r2.ln()
    }

    /// Central-difference gradient and Hessian of `log_target(u)` at `u`.
    pub fn grad_and_hessian(&self, u: &[f64]) -> (DVector<f64>, DMatrix<f64>) {
        let m = self.dim();
        let f0 = self.log_target(u);
        // Scale step slightly when |f0| is huge (e.g., N = 10M) to avoid floating-point cancellation
        // in second differences `(fp - 2*f0 + fm) / h^2`.
        let h = if f0.abs() > 1e5 { 1e-3 } else { 1e-4 };
        let mut grad = DVector::zeros(m);
        let mut hess = DMatrix::zeros(m, m);
        let mut pt = u.to_vec();

        // Diagonal second derivatives & gradient
        for i in 0..m {
            let orig = pt[i];
            pt[i] = orig + h;
            let fp = self.log_target(&pt);
            pt[i] = orig - h;
            let fm = self.log_target(&pt);
            pt[i] = orig;

            grad[i] = (fp - fm) / (2.0 * h);
            hess[(i, i)] = (fp - 2.0 * f0 + fm) / (h * h);
        }

        // Off-diagonal mixed partial derivatives
        for i in 0..m {
            for j in (i + 1)..m {
                let (oi, oj) = (pt[i], pt[j]);
                pt[i] = oi + h;
                pt[j] = oj + h;
                let fpp = self.log_target(&pt);

                pt[j] = oj - h;
                let fpm = self.log_target(&pt);

                pt[i] = oi - h;
                let fmm = self.log_target(&pt);

                pt[j] = oj + h;
                let fmp = self.log_target(&pt);

                pt[i] = oi;
                pt[j] = oj;

                let hij = (fpp - fpm - fmp + fmm) / (4.0 * h * h);
                hess[(i, j)] = hij;
                hess[(j, i)] = hij;
            }
        }

        (grad, hess)
    }
}
