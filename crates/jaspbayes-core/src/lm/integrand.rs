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
    /// `w_i = z_i^2 / lam_i >= 0` for positive-sum `1 - R^2(g)` evaluation (zero cancellation).
    w_ols: Vec<f64>,
    /// Precomputed OLS residual sum of squares `(y_ss - sum w_i).max(0.0)`.
    rss_ols: f64,
}

/// Precomputed OLS residual info for cancellation-free `1 - R^2(g)` in dense multi-D models.
#[derive(Debug, Clone)]
struct DenseOlsPlan {
    beta_ols: DVector<f64>,
    rss_ols: f64,
}

/// Precomputed per-cluster SPD inverse of `Xtx_s` for cancellation-free Schur complement `S_K`.
#[derive(Debug, Clone)]
pub(crate) enum ClusterXtxInv {
    /// `k == 1` with `xtx > 0`: stores `inv_xtx = 1 / xtx`.
    ScalarSpd(f64),
    /// `k > 1` with SPD `Xtx_s`: stores `Xtx_s^{-1}`.
    DenseSpd(DMatrix<f64>),
    /// Singular or zero `Xtx_s`: fall back to direct subtraction for this cluster.
    Singular,
}

/// Cancellation-free PSD decomposition cache for `SchurRandomPlan`:
///
///   `S_K = ktk_perp + D_F^{-1} + sum_{s in SPD} U_s^T Delta_s U_s - sum_{s in sing} U_s^T B_s^{-1} U_s`
///   `d_K = r_k_perp + sum_{s in SPD} U_s^T Delta_s r_s - sum_{s in sing} U_s^T B_s^{-1} r_s`
///   `1 - quad_R = res_perp_r + sum_{s in SPD} r_s^T Delta_s r_s - sum_{s in sing} r_s^T B_s^{-1} r_s`
///
/// where `Delta_s = Xtx_s^{-1} - (Xtx_s + D_R^{-1})^{-1} = M D (C^2 + D M D)^{-1} D M` is
/// manifestly symmetric PSD for ALL `u in [-700, 700]` (zero cancellation at large `u_R`!).
#[derive(Debug, Clone)]
pub(crate) struct SchurPsdCache {
    pub ktk_perp: DMatrix<f64>,
    pub r_k_perp: DVector<f64>,
    pub res_perp_r: f64,
    pub cluster_invs: Vec<ClusterXtxInv>,
}

impl SchurPsdCache {
    pub(crate) fn build(schur: &SchurRandomPlan) -> Self {
        let p_k = schur.p_k;
        let k = schur.k_per_group;
        let mut ktk_perp = schur.ktk.clone();
        let mut r_k_perp = schur.r_k.clone();
        let mut quad_r_inf = 0.0;
        let mut cluster_invs = Vec::with_capacity(schur.clusters.len());
        let mut all_spd = true;

        for cluster in &schur.clusters {
            match cluster {
                PatternCluster::Single(gb) => {
                    if k == 1 {
                        let x = gb.xtx_s[(0, 0)];
                        if x > 0.0 && x.is_finite() {
                            let inv_x = 1.0 / x;
                            let rs = gb.r_s[0];
                            quad_r_inf += rs * rs * inv_x;
                            for i in 0..p_k {
                                let ui = gb.u_s[(0, i)];
                                r_k_perp[i] -= ui * rs * inv_x;
                                let ui_inv = ui * inv_x;
                                for j in i..p_k {
                                    let dec = ui_inv * gb.u_s[(0, j)];
                                    ktk_perp[(i, j)] -= dec;
                                    if j != i {
                                        ktk_perp[(j, i)] -= dec;
                                    }
                                }
                            }
                            cluster_invs.push(ClusterXtxInv::ScalarSpd(inv_x));
                        } else {
                            all_spd = false;
                            cluster_invs.push(ClusterXtxInv::Singular);
                        }
                    } else if let Some(chol_x) = gb.xtx_s.clone().cholesky() {
                        let x_inv = chol_x.inverse();
                        let w_s = &x_inv * &gb.r_s;
                        quad_r_inf += gb.r_s.dot(&w_s);
                        r_k_perp -= gb.u_s.transpose() * &w_s;
                        let z_s = &x_inv * &gb.u_s;
                        ktk_perp -= gb.u_s.transpose() * &z_s;
                        cluster_invs.push(ClusterXtxInv::DenseSpd(x_inv));
                    } else {
                        all_spd = false;
                        cluster_invs.push(ClusterXtxInv::Singular);
                    }
                }
                PatternCluster::Collapsed {
                    xtx_0,
                    sym_rr,
                    sym_ur,
                    sym_uu,
                    ..
                } => {
                    if k == 1 {
                        let x = xtx_0[(0, 0)];
                        if x > 0.0 && x.is_finite() {
                            let inv_x = 1.0 / x;
                            quad_r_inf += inv_x * sym_rr[0];
                            for i in 0..p_k {
                                r_k_perp[i] -= inv_x * sym_ur[i];
                                let row_off = i * p_k;
                                for j in i..p_k {
                                    let dec = inv_x * sym_uu[row_off + j];
                                    ktk_perp[(i, j)] -= dec;
                                    if j != i {
                                        ktk_perp[(j, i)] -= dec;
                                    }
                                }
                            }
                            cluster_invs.push(ClusterXtxInv::ScalarSpd(inv_x));
                        } else {
                            all_spd = false;
                            cluster_invs.push(ClusterXtxInv::Singular);
                        }
                    } else if let Some(chol_x) = xtx_0.clone().cholesky() {
                        let x_inv = chol_x.inverse();
                        let pk2 = p_k * p_k;
                        for a in 0..k {
                            for b in a..k {
                                let m_ab = x_inv[(a, b)];
                                if m_ab == 0.0 {
                                    continue;
                                }
                                let ab = sym_pair_index(a, b, k);
                                quad_r_inf += m_ab * sym_rr[ab];
                                let ur_off = ab * p_k;
                                let uu_off = ab * pk2;
                                for i in 0..p_k {
                                    r_k_perp[i] -= m_ab * sym_ur[ur_off + i];
                                    let row_off = uu_off + i * p_k;
                                    for j in i..p_k {
                                        let dec = m_ab * sym_uu[row_off + j];
                                        ktk_perp[(i, j)] -= dec;
                                        if j != i {
                                            ktk_perp[(j, i)] -= dec;
                                        }
                                    }
                                }
                            }
                        }
                        cluster_invs.push(ClusterXtxInv::DenseSpd(x_inv));
                    } else {
                        all_spd = false;
                        cluster_invs.push(ClusterXtxInv::Singular);
                    }
                }
            }
        }

        // Clean exact-zero kernel directions (intercept + between-subject fixed columns) in
        // scale-normalized coordinates so roundoff ~ -1e-15*N never makes S_K indefinite at huge u_R.
        if all_spd && p_k > 0 {
            let mut s_diag = vec![0.0; p_k];
            for i in 0..p_k {
                let d = schur.ktk[(i, i)];
                s_diag[i] = if d > 0.0 && d.is_finite() {
                    d.sqrt()
                } else {
                    1.0
                };
            }
            let mut norm_mat = DMatrix::zeros(p_k, p_k);
            let mut norm_rhs = DVector::zeros(p_k);
            for i in 0..p_k {
                norm_rhs[i] = r_k_perp[i] / s_diag[i];
                for j in i..p_k {
                    let avg = 0.5 * (ktk_perp[(i, j)] + ktk_perp[(j, i)]) / (s_diag[i] * s_diag[j]);
                    norm_mat[(i, j)] = avg;
                    norm_mat[(j, i)] = avg;
                }
            }
            let eig = norm_mat.symmetric_eigen();
            let tol = 1e-13;
            let mut clean_ev = DVector::zeros(p_k);
            let mut mask_ev = DVector::zeros(p_k);
            for i in 0..p_k {
                if eig.eigenvalues[i] > tol {
                    clean_ev[i] = eig.eigenvalues[i];
                    mask_ev[i] = 1.0;
                }
            }
            let norm_clean =
                &eig.eigenvectors * DMatrix::from_diagonal(&clean_ev) * eig.eigenvectors.transpose();
            // Project r_k_perp onto range(ktk_perp) so kernel roundoff is strictly 0.
            let proj_rhs = &eig.eigenvectors
                * (&eig.eigenvectors.transpose() * &norm_rhs).component_mul(&mask_ev);
            for i in 0..p_k {
                r_k_perp[i] = proj_rhs[i] * s_diag[i];
                for j in 0..p_k {
                    ktk_perp[(i, j)] = norm_clean[(i, j)] * s_diag[i] * s_diag[j];
                }
            }
        }

        let res_perp_r = (1.0 - quad_r_inf).max(0.0);
        Self {
            ktk_perp,
            r_k_perp,
            res_perp_r,
            cluster_invs,
        }
    }

    /// Compute the PSD difference `Delta = Xtx^{-1} - (Xtx + diag(e^{-u}))^{-1}` without
    /// cancellation or overflow for ALL `u in [-700, 700]`, via
    /// `Delta = M D (C^2 + D M D)^{-1} D M` where `c_i = sigmoid(u_i)^{1/2}`, `d_i = sigmoid(-u_i)^{1/2}`.
    // @method: lm-schur-psd-delta
    pub(crate) fn compute_dense_delta(x_inv: &DMatrix<f64>, group_u: &[f64]) -> Option<DMatrix<f64>> {
        let k = group_u.len();
        let mut c = vec![0.0; k];
        let mut d = vec![0.0; k];
        for i in 0..k {
            let ui = group_u[i];
            if ui >= 0.0 {
                let em = (-ui).exp();
                let ci = 1.0 / (1.0 + em).sqrt();
                c[i] = ci;
                d[i] = (-0.5 * ui).exp() * ci;
            } else {
                let ep = ui.exp();
                let di = 1.0 / (1.0 + ep).sqrt();
                d[i] = di;
                c[i] = (0.5 * ui).exp() * di;
            }
        }
        // Form H = C^2 + D * M * D (guaranteed SPD!)
        let mut h = DMatrix::zeros(k, k);
        for i in 0..k {
            for j in i..k {
                let v = d[i] * x_inv[(i, j)] * d[j];
                h[(i, j)] = v;
                h[(j, i)] = v;
            }
            h[(i, i)] += c[i] * c[i];
        }
        let chol_h = h.cholesky()?;
        // Form A = D * M (`k x k`), then Delta = A^T * H^{-1} * A
        let mut dm = DMatrix::zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                dm[(i, j)] = d[i] * x_inv[(i, j)];
            }
        }
        let h_inv_dm = chol_h.solve(&dm);
        let mut delta = dm.transpose() * h_inv_dm;
        for i in 0..k {
            for j in (i + 1)..k {
                let avg = 0.5 * (delta[(i, j)] + delta[(j, i)]);
                delta[(i, j)] = avg;
                delta[(j, i)] = avg;
            }
        }
        Some(delta)
    }
}

/// Evaluator for a single candidate linear model's `log h(g)` integrand.
#[derive(Debug, Clone)]
pub struct SubModelEvaluator {
    pub suff: SubModelSufficient,
    eigen_1d: Option<Eigen1DPlan>,
    dense_ols: Option<DenseOlsPlan>,
    pub(crate) schur_psd: Option<SchurPsdCache>,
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
            let max_lam = eig
                .eigenvalues
                .iter()
                .copied()
                .fold(0.0_f64, f64::max);
            let tol = 1e-12 * max_lam;
            let mut eigenvalues = Vec::with_capacity(suff.p);
            let mut w_ols = Vec::with_capacity(suff.p);
            let mut ss_ols = 0.0;
            for (&lam, &zi) in eig.eigenvalues.iter().zip(z.iter()) {
                if lam > tol {
                    let w = (zi * zi) / lam;
                    eigenvalues.push(lam);
                    w_ols.push(w);
                    ss_ols += w;
                }
            }
            let rss_ols = (suff.y_ss_centered - ss_ols).max(0.0);
            Some(Eigen1DPlan {
                eigenvalues,
                w_ols,
                rss_ols,
            })
        } else {
            None
        };

        let dense_ols = if suff.schur.is_none()
            && eigen_1d.is_none()
            && suff.p > 0
            && suff.xtx_centered.nrows() == suff.p
        {
            let eig = suff.xtx_centered.clone().symmetric_eigen();
            let z = eig.eigenvectors.transpose() * &suff.xty_centered;
            let max_lam = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
            let tol = 1e-12 * max_lam;
            let mut inv_z = DVector::zeros(suff.p);
            let mut ss_ols = 0.0;
            for i in 0..suff.p {
                let lam = eig.eigenvalues[i];
                if lam > tol {
                    inv_z[i] = z[i] / lam;
                    ss_ols += z[i] * inv_z[i];
                }
            }
            let beta_ols = &eig.eigenvectors * inv_z;
            let rss_ols = (suff.y_ss_centered - ss_ols).max(0.0);
            Some(DenseOlsPlan { beta_ols, rss_ols })
        } else {
            None
        };

        let schur_psd = suff.schur.as_ref().map(SchurPsdCache::build);

        Self {
            suff,
            eigen_1d,
            dense_ols,
            schur_psd,
        }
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
        if !self.suff.y_ss_centered.is_finite() || self.suff.y_ss_centered <= 0.0 {
            return f64::NEG_INFINITY;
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
    // @method: lm-log-target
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

    /// O(p) exact evaluation for 1-block models via precomputed eigenvalues, with
    /// positive-sum `1 - R^2(g)` and overflow-safe `ln(1 + g*lam)`.
    // @method: lm-eval-eigen-1d
    #[inline]
    fn eval_eigen_1d(&self, eig: &Eigen1DPlan, u: f64) -> f64 {
        if !(-700.0..=700.0).contains(&u) {
            return f64::NEG_INFINITY;
        }
        let mut log_det_term = 0.0;
        let mut rss_g = eig.rss_ols;
        for (&lam, &w) in eig.eigenvalues.iter().zip(eig.w_ols.iter()) {
            let log_glam = u + lam.ln();
            let log1p_glam = if log_glam > 37.0 {
                log_glam
            } else if log_glam < -37.0 {
                log_glam.exp()
            } else {
                log_glam.exp().ln_1p()
            };
            log_det_term += log1p_glam;
            // w / (1 + g*lam) computed without overflow even when u + ln(lam) > 700
            if w > 0.0 {
                let term = if log_glam > 37.0 {
                    (w.ln() - log_glam).exp()
                } else {
                    w / (1.0 + log_glam.exp())
                };
                rss_g += term;
            }
        }

        let one_minus_r2 = rss_g / self.suff.y_ss_centered;
        if !one_minus_r2.is_finite() || one_minus_r2 <= 0.0 {
            return f64::NEG_INFINITY;
        }
        -0.5 * log_det_term - 0.5 * ((self.suff.n - 1) as f64) * one_minus_r2.ln()
    }

    /// Exact `O(M * k^3 + p_f^3)` evaluation via pattern-collapsed Schur complement on
    /// block-diagonal random effects (`M = 1` for balanced RM-ANOVA of ANY `N`!), using
    /// cancellation-free PSD decomposition of `S_K` so `u_R` stays exact up to `±700`.
    // @method: lm-eval-schur
    pub fn eval_schur(&self, schur: &SchurRandomPlan, u: &[f64]) -> f64 {
        if u.iter().any(|&ui| !(-700.0..=700.0).contains(&ui)) {
            return f64::NEG_INFINITY;
        }
        if !self.suff.y_ss_centered.is_finite() || self.suff.y_ss_centered <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let inv_g: Vec<f64> = u.iter().map(|&ui| (-ui).exp()).collect();

        // log det(D_g) = sum_i p_i * u_i
        let mut log_det_dg = 0.0;
        for (&p_i, &ui) in self.suff.g_block_sizes.iter().zip(u.iter()) {
            log_det_dg += (p_i as f64) * ui;
        }

        let p_k = schur.p_k;
        let k = schur.k_per_group;

        let owned_cache;
        let cache = match self.schur_psd.as_ref() {
            Some(c) => c,
            None => {
                owned_cache = SchurPsdCache::build(schur);
                &owned_cache
            }
        };

        let mut s_k = cache.ktk_perp.clone();
        for (i, &g_idx) in schur.fixed_col_to_g.iter().enumerate() {
            s_k[(i, i)] += inv_g[g_idx];
        }
        let mut d_k = cache.r_k_perp.clone();
        let mut log_det_br = 0.0;
        let mut one_minus_quad_r = cache.res_perp_r;

        let group_u: Vec<f64> = schur.group_col_to_g.iter().map(|&g_idx| u[g_idx]).collect();
        let group_inv_g: Vec<f64> = schur
            .group_col_to_g
            .iter()
            .map(|&g_idx| inv_g[g_idx])
            .collect();

        for (cluster, xtx_inv) in schur.clusters.iter().zip(cache.cluster_invs.iter()) {
            match (cluster, xtx_inv) {
                (PatternCluster::Single(gb), ClusterXtxInv::ScalarSpd(inv_x)) => {
                    let x = gb.xtx_s[(0, 0)];
                    let ig = group_inv_g[0];
                    let b = x + ig;
                    if b <= 0.0 || !b.is_finite() {
                        return f64::NEG_INFINITY;
                    }
                    log_det_br += b.ln();
                    // delta = 1/x - 1/(x + ig) = ig / (x * (x + ig)) >= 0 (zero cancellation!)
                    let delta = (ig / b) * (*inv_x);
                    let rs = gb.r_s[0];
                    one_minus_quad_r += rs * rs * delta;
                    for i in 0..p_k {
                        let ui = gb.u_s[(0, i)];
                        d_k[i] += ui * rs * delta;
                        let ui_d = ui * delta;
                        for j in i..p_k {
                            let inc = ui_d * gb.u_s[(0, j)];
                            s_k[(i, j)] += inc;
                            if j != i {
                                s_k[(j, i)] += inc;
                            }
                        }
                    }
                }
                (PatternCluster::Single(gb), ClusterXtxInv::DenseSpd(x_inv)) => {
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
                    let Some(delta) = SchurPsdCache::compute_dense_delta(x_inv, &group_u) else {
                        return f64::NEG_INFINITY;
                    };
                    let w_s = &delta * &gb.r_s;
                    one_minus_quad_r += gb.r_s.dot(&w_s);
                    d_k += gb.u_s.transpose() * &w_s;
                    let z_s = &delta * &gb.u_s;
                    s_k += gb.u_s.transpose() * &z_s;
                }
                (PatternCluster::Single(gb), ClusterXtxInv::Singular) => {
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
                    one_minus_quad_r -= gb.r_s.dot(&w_s);
                    d_k -= gb.u_s.transpose() * &w_s;
                    let z_s = chol_b.solve(&gb.u_s);
                    s_k -= gb.u_s.transpose() * &z_s;
                }
                (
                    PatternCluster::Collapsed {
                        xtx_0,
                        count,
                        sym_rr,
                        sym_ur,
                        sym_uu,
                        ..
                    },
                    ClusterXtxInv::ScalarSpd(inv_x),
                ) => {
                    let x = xtx_0[(0, 0)];
                    let ig = group_inv_g[0];
                    let b = x + ig;
                    if b <= 0.0 || !b.is_finite() {
                        return f64::NEG_INFINITY;
                    }
                    log_det_br += (*count as f64) * b.ln();
                    let delta = (ig / b) * (*inv_x);
                    one_minus_quad_r += delta * sym_rr[0];
                    for i in 0..p_k {
                        d_k[i] += delta * sym_ur[i];
                        let row_off = i * p_k;
                        for j in i..p_k {
                            let inc = delta * sym_uu[row_off + j];
                            s_k[(i, j)] += inc;
                            if j != i {
                                s_k[(j, i)] += inc;
                            }
                        }
                    }
                }
                (
                    PatternCluster::Collapsed {
                        xtx_0,
                        count,
                        sym_rr,
                        sym_ur,
                        sym_uu,
                        ..
                    },
                    ClusterXtxInv::DenseSpd(x_inv),
                ) => {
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

                    let Some(delta) = SchurPsdCache::compute_dense_delta(x_inv, &group_u) else {
                        return f64::NEG_INFINITY;
                    };
                    let pk2 = p_k * p_k;
                    for a in 0..k {
                        for b in a..k {
                            let d_ab = delta[(a, b)];
                            if d_ab == 0.0 {
                                continue;
                            }
                            let ab = sym_pair_index(a, b, k);
                            one_minus_quad_r += d_ab * sym_rr[ab];
                            let ur_off = ab * p_k;
                            let uu_off = ab * pk2;
                            for i in 0..p_k {
                                d_k[i] += d_ab * sym_ur[ur_off + i];
                                let row_off = uu_off + i * p_k;
                                for j in i..p_k {
                                    let inc = d_ab * sym_uu[row_off + j];
                                    s_k[(i, j)] += inc;
                                    if j != i {
                                        s_k[(j, i)] += inc;
                                    }
                                }
                            }
                        }
                    }
                }
                (
                    PatternCluster::Collapsed {
                        xtx_0,
                        count,
                        sym_rr,
                        sym_ur,
                        sym_uu,
                        ..
                    },
                    ClusterXtxInv::Singular,
                ) => {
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
                            one_minus_quad_r -= m_ab * sym_rr[ab];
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
        let one_minus_r2 = one_minus_quad_r - d_k.dot(&sol_k);
        if !one_minus_r2.is_finite() || one_minus_r2 <= 0.0 {
            return f64::NEG_INFINITY;
        }

        let log_det_a = log_det_br + log_det_sk - (self.suff.n as f64).ln();
        -0.5 * (log_det_dg + log_det_a) - 0.5 * ((self.suff.n - 1) as f64) * one_minus_r2.ln()
    }

    /// General dense Cholesky evaluation of `log h(exp(u))`, with cancellation-free
    /// positive-sum `1 - R^2(g) = (rss_ols + diff^T X'X diff + beta^T D_g^{-1} beta) / y_ss`.
    // @method: lm-eval-dense
    pub fn eval_dense(&self, u: &[f64]) -> f64 {
        if u.iter().any(|&ui| !(-700.0..=700.0).contains(&ui)) {
            return f64::NEG_INFINITY;
        }
        if !self.suff.y_ss_centered.is_finite() || self.suff.y_ss_centered <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let p = self.suff.p;
        let mut a = self.suff.xtx_centered.clone();

        let mut inv_g_col = vec![0.0; p];
        let mut log_det_dg = 0.0;
        let mut col = 0usize;
        for (&p_i, &ui) in self.suff.g_block_sizes.iter().zip(u.iter()) {
            let inv_gi = (-ui).exp();
            log_det_dg += (p_i as f64) * ui;
            for _ in 0..p_i {
                a[(col, col)] += inv_gi;
                inv_g_col[col] = inv_gi;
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
        let one_minus_r2 = if let Some(ref ols) = self.dense_ols {
            // Exact cancellation-free identity:
            //   y_ss - xty^T beta_hat = rss_ols + diff^T X'X diff + beta_hat^T D_g^{-1} beta_hat
            // where diff = beta_ols - beta_hat = A^{-1} (D_g^{-1} beta_ols).
            let mut rhs_diff = DVector::zeros(p);
            let mut term3 = 0.0;
            for j in 0..p {
                rhs_diff[j] = inv_g_col[j] * ols.beta_ols[j];
                term3 += inv_g_col[j] * sol[j] * sol[j];
            }
            let diff = chol.solve(&rhs_diff);
            let term2 = diff.dot(&(&self.suff.xtx_centered * &diff)).max(0.0);
            (ols.rss_ols + term2 + term3) / self.suff.y_ss_centered
        } else {
            let quad_form = self.suff.xty_centered.dot(&sol);
            let r2 = quad_form / self.suff.y_ss_centered;
            if !r2.is_finite() || r2 >= 1.0 {
                return f64::NEG_INFINITY;
            }
            1.0 - r2
        };

        if !one_minus_r2.is_finite() || one_minus_r2 <= 0.0 {
            return f64::NEG_INFINITY;
        }

        -0.5 * (log_det_dg + log_det_a) - 0.5 * ((self.suff.n - 1) as f64) * one_minus_r2.ln()
    }

    /// Central-difference gradient and Hessian of `log_target(u)` at `u`,
    /// with adaptive step sizing for huge `|f0|` and non-finite probe guards.
    pub fn grad_and_hessian(&self, u: &[f64]) -> (DVector<f64>, DMatrix<f64>) {
        let m = self.dim();
        let f0 = self.log_target(u);
        let mut grad = DVector::zeros(m);
        let mut hess = DMatrix::zeros(m, m);
        if !f0.is_finite() {
            return (grad, hess);
        }

        // Scale step with |f0|^(1/4) so second-difference roundoff eps*|f0|/h^2 stays small
        // even for N = 10M (|f0| ~ 10^8 -> h ~ 1e-2).
        let base_h = (1e-4 * (1.0 + f0.abs().powf(0.25))).clamp(1e-4, 2e-2);
        let mut pt = u.to_vec();

        // Diagonal second derivatives & gradient
        for i in 0..m {
            let orig = pt[i];
            let mut h = base_h;
            let mut found = false;
            for _ in 0..6 {
                pt[i] = orig + h;
                let fp = self.log_target(&pt);
                pt[i] = orig - h;
                let fm = self.log_target(&pt);
                if fp.is_finite() && fm.is_finite() {
                    grad[i] = (fp - fm) / (2.0 * h);
                    hess[(i, i)] = (fp - 2.0 * f0 + fm) / (h * h);
                    found = true;
                    break;
                }
                h *= 0.25;
            }
            pt[i] = orig;
            if !found {
                grad[i] = 0.0;
                hess[(i, i)] = -1.0;
            }
        }

        // Off-diagonal mixed partial derivatives
        for i in 0..m {
            for j in (i + 1)..m {
                let (oi, oj) = (pt[i], pt[j]);
                let mut h = base_h;
                let mut hij = 0.0;
                for _ in 0..5 {
                    pt[i] = oi + h;
                    pt[j] = oj + h;
                    let fpp = self.log_target(&pt);

                    pt[j] = oj - h;
                    let fpm = self.log_target(&pt);

                    pt[i] = oi - h;
                    let fmm = self.log_target(&pt);

                    pt[j] = oj + h;
                    let fmp = self.log_target(&pt);

                    if fpp.is_finite() && fpm.is_finite() && fmm.is_finite() && fmp.is_finite() {
                        hij = (fpp - fpm - fmp + fmm) / (4.0 * h * h);
                        break;
                    }
                    h *= 0.25;
                }
                pt[i] = oi;
                pt[j] = oj;

                hess[(i, j)] = hij;
                hess[(j, i)] = hij;
            }
        }

        (grad, hess)
    }
}
