//! Deterministic reliability coefficients, implied covariance formulas, Bayesian SEM fit indices,
//! and eigenvalue posterior predictive checks (PPC).

use nalgebra::{Cholesky, DMatrix, SymmetricEigen};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use serde::{Deserialize, Serialize};

use crate::bma::sorted_quantile_type7;
use crate::error::{BfError, Result};
use crate::posterior::{equal_tailed_interval, hpd_interval, summarize_draws};

use super::{sample_cov_complete, sample_wishart_from_chol};

/// Scale a covariance matrix by its maximum finite diagonal magnitude when extreme (`< 1e-6` or `> 1e6`)
/// to prevent `1e±100` overflow/underflow in scale-invariant reliability ratios.
pub fn scale_cov_matrix(cov: &DMatrix<f64>) -> DMatrix<f64> {
    let k = cov.nrows();
    let mut max_diag = 0.0_f64;
    for i in 0..k {
        let d = cov[(i, i)];
        if d.is_finite() {
            max_diag = max_diag.max(d.abs());
        }
    }
    if !max_diag.is_finite() || max_diag <= 0.0 || (1e-6..=1e6).contains(&max_diag) {
        cov.clone()
    } else {
        cov / max_diag
    }
}

/// Convert a symmetric covariance matrix to its correlation matrix (`cov2cor`).
pub fn cov_to_cor(cov: &DMatrix<f64>) -> DMatrix<f64> {
    let c = scale_cov_matrix(cov);
    let k = c.nrows();
    let mut inv_sd = vec![f64::NAN; k];
    for i in 0..k {
        let v = c[(i, i)];
        if v.is_finite() && v > 0.0 {
            inv_sd[i] = 1.0 / v.sqrt();
        }
    }
    let mut cor = DMatrix::<f64>::zeros(k, k);
    for i in 0..k {
        cor[(i, i)] = if inv_sd[i].is_finite() { 1.0 } else { f64::NAN };
        for j in 0..i {
            let r = c[(i, j)] * inv_sd[i] * inv_sd[j];
            cor[(i, j)] = r;
            cor[(j, i)] = r;
        }
    }
    cor
}

/// Cronbach's alpha from a `k x k` covariance (or correlation, for standardized alpha) matrix.
///
/// Matches `Bayesrel:::alphaArma`:
/// `alpha = (k / (k - 1)) * (1 - tr(Sigma) / sum(Sigma))`.
// @method: rel-cronbach-alpha
pub fn cronbach_alpha_from_cov(cov: &DMatrix<f64>) -> f64 {
    let k = cov.nrows();
    if k < 2 || k != cov.ncols() {
        return f64::NAN;
    }
    let c = scale_cov_matrix(cov);
    let mut tr = 0.0;
    let mut total = 0.0;
    for i in 0..k {
        tr += c[(i, i)];
        for j in 0..k {
            total += c[(i, j)];
        }
    }
    if !total.is_finite() || total.abs() <= f64::EPSILON {
        return f64::NAN;
    }
    let kf = k as f64;
    (kf / (kf - 1.0)) * (1.0 - tr / total)
}

/// Guttman's lambda-2 from a `k x k` covariance (or correlation) matrix.
///
/// Matches `Bayesrel:::l2Arma`:
/// `lambda2 = (C1 + sqrt((k / (k - 1)) * C2)) / sum(Sigma)`,
/// where `C1 = sum_{i != j} Sigma_{ij}` and `C2 = sum_{i != j} Sigma_{ij}^2`.
// @method: rel-guttman-lambda2
pub fn guttman_lambda2_from_cov(cov: &DMatrix<f64>) -> f64 {
    let k = cov.nrows();
    if k < 2 || k != cov.ncols() {
        return f64::NAN;
    }
    let c = scale_cov_matrix(cov);
    let mut tr = 0.0;
    let mut total = 0.0;
    let mut c2 = 0.0;
    for i in 0..k {
        tr += c[(i, i)];
        total += c[(i, i)];
        for j in 0..i {
            let v = c[(i, j)];
            total += 2.0 * v;
            c2 += 2.0 * v * v;
        }
    }
    if !total.is_finite() || total.abs() <= f64::EPSILON {
        return f64::NAN;
    }
    let c1 = total - tr;
    let kf = k as f64;
    (c1 + ((kf / (kf - 1.0)) * c2).max(0.0).sqrt()) / total
}

/// Default odd-even split indices (`A = {0, 2, 4, ...}`, `B = {1, 3, 5, ...}`) matching `.odd_even_splits`.
pub fn odd_even_splits(k: usize) -> (Vec<usize>, Vec<usize>) {
    let mut a = Vec::with_capacity((k + 1) / 2);
    let mut b = Vec::with_capacity(k / 2);
    for i in 0..k {
        if i % 2 == 0 {
            a.push(i);
        } else {
            b.push(i);
        }
    }
    (a, b)
}

/// Split-half reliability coefficient from covariance matrix `cov` for partition `(split_a, split_b)`.
///
/// - Unstandardized (Flanagan-Rulon): `4 * Cov(X_A, X_B) / (Var(X_A) + Var(X_B) + 2 * Cov(X_A, X_B))`.
/// - Standardized (Spearman-Brown): `2 * r / (1 + r)` with `r = Cov(X_A, X_B) / sqrt(Var(X_A) * Var(X_B))`.
// @method: rel-splithalf
pub fn splithalf_from_cov(
    cov: &DMatrix<f64>,
    split_a: &[usize],
    split_b: &[usize],
    standardized: bool,
) -> f64 {
    let k = cov.nrows();
    if k < 2 || k != cov.ncols() || split_a.is_empty() || split_b.is_empty() {
        return f64::NAN;
    }
    let c = scale_cov_matrix(cov);
    let mut var_a = 0.0;
    for &i in split_a {
        for &j in split_a {
            var_a += c[(i, j)];
        }
    }
    let mut var_b = 0.0;
    for &i in split_b {
        for &j in split_b {
            var_b += c[(i, j)];
        }
    }
    let mut cov_ab = 0.0;
    for &i in split_a {
        for &j in split_b {
            cov_ab += c[(i, j)];
        }
    }
    if standardized {
        let prod = var_a * var_b;
        if !prod.is_finite() || prod <= 0.0 {
            return f64::NAN;
        }
        let denom = prod.sqrt();
        if denom <= f64::EPSILON {
            return f64::NAN;
        }
        let r = cov_ab / denom;
        let sb_denom = 1.0 + r;
        if !sb_denom.is_finite() || sb_denom.abs() <= f64::EPSILON {
            return f64::NAN;
        }
        (2.0 * r) / sb_denom
    } else {
        let var_x = var_a + var_b + 2.0 * cov_ab;
        if !var_x.is_finite() || var_x.abs() <= f64::EPSILON {
            return f64::NAN;
        }
        (4.0 * cov_ab) / var_x
    }
}

/// Average inter-item correlation from a `k x k` covariance or correlation matrix.
// @method: rel-avg-inter-item-cor
pub fn avg_inter_item_cor_from_cov(cov: &DMatrix<f64>) -> f64 {
    let k = cov.nrows();
    if k < 2 || k != cov.ncols() {
        return f64::NAN;
    }
    let cor = cov_to_cor(cov);
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for i in 1..k {
        for j in 0..i {
            sum += cor[(i, j)];
            cnt += 1;
        }
    }
    if cnt == 0 {
        f64::NAN
    } else {
        sum / (cnt as f64)
    }
}

/// Standardized single-factor loadings `lambda_i / sqrt(lambda_i^2 + psi_i)`.
pub fn standardize_loadings(lambda: &[f64], psi: &[f64]) -> Vec<f64> {
    lambda
        .iter()
        .zip(psi.iter())
        .map(|(&l, &p)| {
            let denom = (l * l + p).sqrt();
            if denom.is_finite() && denom > 0.0 {
                l / denom
            } else {
                f64::NAN
            }
        })
        .collect()
}

/// Unidimensional McDonald's omega from factor loadings `lambda` and residual variances `psi`.
///
/// - Unstandardized (`Bayesrel:::omegaBasic`): `(sum_i lambda_i)^2 / ((sum_i lambda_i)^2 + sum_i psi_i)`.
/// - Standardized: converts `lambda_std_i = lambda_i / sqrt(lambda_i^2 + psi_i)`,
///   `psi_std_i = 1 - lambda_std_i^2`, then applies the same formula.
// @method: rel-omega-unidimensional
pub fn omega_unidimensional(lambda: &[f64], psi: &[f64], standardized: bool) -> f64 {
    if lambda.is_empty() || lambda.len() != psi.len() {
        return f64::NAN;
    }
    let (sum_l, sum_e) = if standardized {
        let mut sl = 0.0;
        let mut se = 0.0;
        for (&l, &p) in lambda.iter().zip(psi.iter()) {
            let denom_sq = l * l + p;
            if !denom_sq.is_finite() || denom_sq <= 0.0 {
                return f64::NAN;
            }
            let ls = l / denom_sq.sqrt();
            sl += ls;
            se += 1.0 - ls * ls;
        }
        (sl, se)
    } else {
        let sl: f64 = lambda.iter().sum();
        let se: f64 = psi.iter().sum();
        (sl, se)
    };
    let num = sum_l * sum_l;
    let den = num + sum_e;
    if !den.is_finite() || den <= 0.0 {
        f64::NAN
    } else {
        num / den
    }
}

/// Unidimensional single-factor model-implied covariance `phi * lambda * lambda^T + diag(psi)`.
pub fn impl_cov_unidimensional(lambda: &[f64], psi: &[f64], phi: f64) -> DMatrix<f64> {
    let k = lambda.len();
    let mut out = DMatrix::<f64>::zeros(k, k);
    for i in 0..k {
        for j in 0..=i {
            let mut val = phi * lambda[i] * lambda[j];
            if i == j {
                val += psi[i];
            }
            out[(i, j)] = val;
            out[(j, i)] = val;
        }
    }
    out
}

/// Multidimensional McDonald's `(omega_h, omega_t)` for a second-order factor model.
///
/// Matches `Bayesrel:::omegasSeco`:
/// - `S_gen = (1^T Lambda beta)^2`
/// - `S_spec = sum_{m=1}^M psi_{w,m} * (sum_{i=1}^k Lambda_{im})^2`
/// - `omega_h = S_gen / (S_gen + S_spec + sum_i theta_i)`
/// - `omega_t = (S_gen + S_spec) / (S_gen + S_spec + sum_i theta_i)`.
// @method: rel-omega-multidim
pub fn omegas_second_order(
    lambda: &DMatrix<f64>,
    beta: &[f64],
    theta: &[f64],
    psi_w: &[f64],
) -> (f64, f64) {
    let k = lambda.nrows();
    let m = lambda.ncols();
    if k == 0 || m == 0 || beta.len() != m || theta.len() != k || psi_w.len() != m {
        return (f64::NAN, f64::NAN);
    }
    let mut col_sums = vec![0.0; m];
    for j in 0..m {
        let mut s = 0.0;
        for i in 0..k {
            s += lambda[(i, j)];
        }
        col_sums[j] = s;
    }
    let sum_gen: f64 = col_sums.iter().zip(beta.iter()).map(|(&c, &b)| c * b).sum();
    let s_gen = sum_gen * sum_gen;
    let s_spec: f64 = col_sums
        .iter()
        .zip(psi_w.iter())
        .map(|(&c, &p)| p * c * c)
        .sum();
    let s_theta: f64 = theta.iter().sum();
    let denom = s_gen + s_spec + s_theta;
    if !denom.is_finite() || denom <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    (s_gen / denom, (s_gen + s_spec) / denom)
}

/// Second-order model-implied covariance `Lambda (beta beta^T + diag(psi_w)) Lambda^T + diag(theta)`.
///
/// Algebraically identical to `Bayesrel:::implCovMultiSeco` since `(I - B)^{-1} = I + B`.
pub fn impl_cov_second_order(
    lambda: &DMatrix<f64>,
    beta: &[f64],
    theta: &[f64],
    psi_w: &[f64],
) -> DMatrix<f64> {
    let k = lambda.nrows();
    let m = lambda.ncols();
    let mut g = vec![0.0; k];
    for i in 0..k {
        let mut acc = 0.0;
        for j in 0..m {
            acc += lambda[(i, j)] * beta[j];
        }
        g[i] = acc;
    }
    let mut out = DMatrix::<f64>::zeros(k, k);
    for i in 0..k {
        for j in 0..=i {
            let mut val = g[i] * g[j];
            for f in 0..m {
                val += psi_w[f] * lambda[(i, f)] * lambda[(j, f)];
            }
            if i == j {
                val += theta[i];
            }
            out[(i, j)] = val;
            out[(j, i)] = val;
        }
    }
    out
}

/// Multidimensional McDonald's `(omega_h, omega_t)` for a bi-factor model (`Bayesrel:::omegasBif`).
///
/// - `S_gen = (sum_i beta_i)^2`
/// - `S_spec = sum_{m=1}^M (sum_{i=1}^k Lambda_{im})^2`
/// - `omega_h = S_gen / (S_gen + S_spec + sum_i theta_i)`
/// - `omega_t = (S_gen + S_spec) / (S_gen + S_spec + sum_i theta_i)`.
pub fn omegas_bifactor(lambda: &DMatrix<f64>, beta: &[f64], theta: &[f64]) -> (f64, f64) {
    let k = lambda.nrows();
    let m = lambda.ncols();
    if k == 0 || m == 0 || beta.len() != k || theta.len() != k {
        return (f64::NAN, f64::NAN);
    }
    let sum_g: f64 = beta.iter().sum();
    let s_gen = sum_g * sum_g;
    let mut s_spec = 0.0;
    for j in 0..m {
        let mut cs = 0.0;
        for i in 0..k {
            cs += lambda[(i, j)];
        }
        s_spec += cs * cs;
    }
    let s_theta: f64 = theta.iter().sum();
    let denom = s_gen + s_spec + s_theta;
    if !denom.is_finite() || denom <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    (s_gen / denom, (s_gen + s_spec) / denom)
}

/// Bi-factor model-implied covariance `beta beta^T + Lambda Lambda^T + diag(theta)` (`Bayesrel:::implCovMultiBif`).
pub fn impl_cov_bifactor(lambda: &DMatrix<f64>, beta: &[f64], theta: &[f64]) -> DMatrix<f64> {
    let k = lambda.nrows();
    let m = lambda.ncols();
    let mut out = DMatrix::<f64>::zeros(k, k);
    for i in 0..k {
        for j in 0..=i {
            let mut val = beta[i] * beta[j];
            for f in 0..m {
                val += lambda[(i, f)] * lambda[(j, f)];
            }
            if i == j {
                val += theta[i];
            }
            out[(i, j)] = val;
            out[(j, i)] = val;
        }
    }
    out
}

/// Multidimensional McDonald's `omega_t` for a correlated-factors model (`Bayesrel:::omegaCorr`).
///
/// With `c_m = sum_i Lambda_{im}`, `S_tot = c^T Phi c` and `omega_t = S_tot / (S_tot + sum_i theta_i)`.
pub fn omega_correlated(lambda: &DMatrix<f64>, phi: &DMatrix<f64>, theta: &[f64]) -> f64 {
    let k = lambda.nrows();
    let m = lambda.ncols();
    if k == 0 || m == 0 || phi.nrows() != m || phi.ncols() != m || theta.len() != k {
        return f64::NAN;
    }
    let mut c = vec![0.0; m];
    for j in 0..m {
        let mut s = 0.0;
        for i in 0..k {
            s += lambda[(i, j)];
        }
        c[j] = s;
    }
    let mut s_tot = 0.0;
    for a in 0..m {
        for b in 0..m {
            s_tot += c[a] * phi[(a, b)] * c[b];
        }
    }
    let s_theta: f64 = theta.iter().sum();
    let denom = s_tot + s_theta;
    if !denom.is_finite() || denom <= 0.0 {
        f64::NAN
    } else {
        s_tot / denom
    }
}

/// Correlated-factors model-implied covariance `Lambda Phi Lambda^T + diag(theta)` (`Bayesrel:::implCovCorr`).
pub fn impl_cov_correlated(
    lambda: &DMatrix<f64>,
    phi: &DMatrix<f64>,
    theta: &[f64],
) -> DMatrix<f64> {
    let k = lambda.nrows();
    let mut out = lambda * phi * lambda.transpose();
    for i in 0..k {
        out[(i, i)] += theta[i];
    }
    0.5 * (&out + out.transpose())
}

/// Standardized Root Mean Square Residual (`B-SRMR`) matching `Bayesrel:::SRMR` and `.srmr_calc`.
///
/// With `D_S = diag(S_{11}^{-1/2}, ..., S_{kk}^{-1/2})` and `R = D_S (S - Sigma) D_S`:
/// `SRMR = sqrt(sum_{i >= j} R_{ij}^2 / (k (k + 1) / 2))`.
// @method: rel-fit-indices
pub fn srmr_from_cov(obs_cov: &DMatrix<f64>, impl_cov: &DMatrix<f64>) -> f64 {
    let k = obs_cov.nrows();
    if k == 0 || k != obs_cov.ncols() || impl_cov.nrows() != k || impl_cov.ncols() != k {
        return f64::NAN;
    }
    let mut inv_sd = vec![0.0; k];
    for i in 0..k {
        let d = obs_cov[(i, i)];
        if !d.is_finite() || d <= 0.0 {
            return f64::NAN;
        }
        inv_sd[i] = 1.0 / d.sqrt();
    }
    let mut ss = 0.0;
    for i in 0..k {
        for j in 0..=i {
            let r_ij = inv_sd[i] * (obs_cov[(i, j)] - impl_cov[(i, j)]) * inv_sd[j];
            ss += r_ij * r_ij;
        }
    }
    let e = (k * (k + 1)) as f64 / 2.0;
    (ss / e).sqrt()
}

/// Exact Gaussian log-likelihood ratio deviance `D(Sigma) = 2 * (LL(Y; S) - LL(Y; Sigma))`
/// for column-centered complete data `Y` with sample covariance `S = Y^T Y / (n - 1)`.
///
/// Uses the sufficient-statistic identity:
/// `D(Sigma) = n * (ln |Sigma| - ln |S|) + (n - 1) * (tr(Sigma^{-1} S) - k)` in `O(k^3)`.
pub fn deviance_from_cov(
    obs_cov: &DMatrix<f64>,
    impl_cov: &DMatrix<f64>,
    n: usize,
) -> Result<f64> {
    let k = obs_cov.nrows();
    if k == 0 || n < 2 || obs_cov.ncols() != k || impl_cov.nrows() != k || impl_cov.ncols() != k {
        return Err(BfError::InvalidInput(
            "Invalid covariance dimensions or sample size for deviance".into(),
        ));
    }
    let obs_sym = 0.5 * (obs_cov + obs_cov.transpose());
    let chol_obs = Cholesky::new(obs_sym)
        .ok_or_else(|| BfError::Numerical("Observed covariance is not positive definite".into()))?;
    let logdet_obs = 2.0 * chol_obs.l().diagonal().iter().map(|v| v.ln()).sum::<f64>();
    deviance_from_cov_with_obs_logdet(obs_cov, logdet_obs, impl_cov, n)
}

#[inline]
fn deviance_from_cov_with_obs_logdet(
    obs_cov: &DMatrix<f64>,
    logdet_obs: f64,
    impl_cov: &DMatrix<f64>,
    n: usize,
) -> Result<f64> {
    let k = obs_cov.nrows();
    let impl_sym = 0.5 * (impl_cov + impl_cov.transpose());
    let chol_impl = Cholesky::new(impl_sym)
        .ok_or_else(|| BfError::Numerical("Implied covariance is not positive definite".into()))?;
    let logdet_impl = 2.0
        * chol_impl
            .l()
            .diagonal()
            .iter()
            .map(|v| v.ln())
            .sum::<f64>();
    // tr(Sigma^{-1} S) = sum_j (Sigma^{-1} S)_{jj}
    let sol = chol_impl.solve(obs_cov);
    let tr: f64 = (0..k).map(|i| sol[(i, i)]).sum();
    let nf = n as f64;
    let kf = k as f64;
    Ok(nf * (logdet_impl - logdet_obs) + (nf - 1.0) * (tr - kf))
}

/// Exact deviance for a diagonal implied covariance `Sigma = diag(psi)` in `O(k)`.
#[inline]
fn deviance_from_diag_with_obs_logdet(
    obs_diag: &[f64],
    logdet_obs: f64,
    psi: &[f64],
    n: usize,
) -> Result<f64> {
    let k = obs_diag.len();
    let mut logdet_impl = 0.0;
    let mut tr = 0.0;
    for i in 0..k {
        let p = psi[i];
        if !p.is_finite() || p <= 0.0 {
            return Err(BfError::Numerical(format!(
                "Non-positive null residual variance psi[{i}]={p}"
            )));
        }
        logdet_impl += p.ln();
        tr += obs_diag[i] / p;
    }
    let nf = n as f64;
    let kf = k as f64;
    Ok(nf * (logdet_impl - logdet_obs) + (nf - 1.0) * (tr - kf))
}

/// Bayesian RMSEA (`B-RMSEA`) from deviance `lr`, unique moments `p_star = k(k+1)/2`,
/// effective parameters `p_d`, and sample size `n` (Garnier-Villarreal & Jorgensen, 2020).
#[inline]
pub fn brmsea_from_deviance(lr: f64, p_star: f64, p_d: f64, n: usize) -> f64 {
    let df_eff = p_star - p_d;
    if !lr.is_finite() || !df_eff.is_finite() || df_eff <= 0.0 || n == 0 {
        return f64::NAN;
    }
    let d_chisq = (lr - p_star).max(0.0);
    (d_chisq / (df_eff * (n as f64))).sqrt()
}

/// Bayesian SEM fit measures result (`B-LR`, `B-SRMR`, `B-RMSEA`, and optional `B-CFI`/`B-TLI`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BayesianFitResult {
    pub pairwise: bool,
    pub lr: f64,
    pub p_d: f64,
    pub srmr_point: f64,
    pub srmr_draws: Vec<f64>,
    pub srmr_hpd: (f64, f64),
    pub rmsea_draws: Vec<f64>,
    pub rmsea_mean: f64,
    pub rmsea_median: f64,
    pub rmsea_hpd: (f64, f64),
    pub p_rmsea_below_cutoff: f64,
    pub cfi_draws: Option<Vec<f64>>,
    pub cfi_mean: Option<f64>,
    pub cfi_median: Option<f64>,
    pub cfi_hpd: Option<(f64, f64)>,
    pub p_cfi_above_cutoff: Option<f64>,
    pub tli_draws: Option<Vec<f64>>,
    pub tli_mean: Option<f64>,
    pub tli_median: Option<f64>,
    pub tli_hpd: Option<(f64, f64)>,
    pub p_tli_above_cutoff: Option<f64>,
}

/// Compute Bayesian SEM fit indices (`B-LR`, `B-SRMR`, `B-RMSEA`, and optional `B-CFI`/`B-TLI`).
///
/// - When `pairwise == true`, only `B-SRMR` (point estimate + draws + HPD) is computed against the
///   pairwise observed covariance matrix, matching `jaspReliabilityNg`.
/// - When `impl_cov_mean` is `Some`, uses that plug-in mean covariance (unidimensional JASP convention);
///   otherwise averages `impl_covs` elementwise (multidimensional `Bayesrel::multiFit` convention).
#[allow(clippy::too_many_arguments)]
pub fn compute_bayesian_fit_indices(
    obs_cov: &DMatrix<f64>,
    impl_covs: &[DMatrix<f64>],
    impl_cov_mean: Option<&DMatrix<f64>>,
    n: usize,
    pairwise: bool,
    null_psi_draws: Option<&[Vec<f64>]>,
    ci_level: f64,
    cutoff_rmsea: f64,
    cutoff_cfi_tli: f64,
) -> Result<BayesianFitResult> {
    if impl_covs.is_empty() {
        return Err(BfError::InvalidInput(
            "impl_covs must not be empty for Bayesian fit indices".into(),
        ));
    }
    let k = obs_cov.nrows();
    let p_star = (k * (k + 1)) as f64 / 2.0;

    let mean_cov = if let Some(m) = impl_cov_mean {
        m.clone()
    } else {
        let mut acc = DMatrix::<f64>::zeros(k, k);
        for c in impl_covs {
            acc += c;
        }
        acc / (impl_covs.len() as f64)
    };

    let srmr_point = srmr_from_cov(obs_cov, &mean_cov);
    let srmr_draws: Vec<f64> = impl_covs
        .iter()
        .map(|c| srmr_from_cov(obs_cov, c))
        .collect();
    let srmr_hpd = hpd_interval(&srmr_draws, ci_level);

    if pairwise {
        return Ok(BayesianFitResult {
            pairwise: true,
            lr: f64::NAN,
            p_d: f64::NAN,
            srmr_point,
            srmr_draws,
            srmr_hpd,
            rmsea_draws: Vec::new(),
            rmsea_mean: f64::NAN,
            rmsea_median: f64::NAN,
            rmsea_hpd: (f64::NAN, f64::NAN),
            p_rmsea_below_cutoff: f64::NAN,
            cfi_draws: None,
            cfi_mean: None,
            cfi_median: None,
            cfi_hpd: None,
            p_cfi_above_cutoff: None,
            tli_draws: None,
            tli_mean: None,
            tli_median: None,
            tli_hpd: None,
            p_tli_above_cutoff: None,
        });
    }

    let obs_sym = 0.5 * (obs_cov + obs_cov.transpose());
    let chol_obs = Cholesky::new(obs_sym)
        .ok_or_else(|| BfError::Numerical("Observed covariance is not positive definite".into()))?;
    let logdet_obs = 2.0 * chol_obs.l().diagonal().iter().map(|v| v.ln()).sum::<f64>();

    let mut lr_obs = Vec::with_capacity(impl_covs.len());
    for c in impl_covs {
        lr_obs.push(deviance_from_cov_with_obs_logdet(obs_cov, logdet_obs, c, n)?);
    }
    let d_tm = deviance_from_cov_with_obs_logdet(obs_cov, logdet_obs, &mean_cov, n)?;
    let d_m = lr_obs.iter().sum::<f64>() / (lr_obs.len() as f64);
    let p_d = d_m - d_tm;

    let rmsea_draws: Vec<f64> = lr_obs
        .iter()
        .map(|&d| brmsea_from_deviance(d, p_star, p_d, n))
        .collect();
    let rmsea_sum = summarize_draws(&rmsea_draws, ci_level);
    let rmsea_fin: Vec<f64> = rmsea_draws
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let p_rmsea_below_cutoff = if rmsea_fin.is_empty() {
        f64::NAN
    } else {
        rmsea_fin.iter().filter(|&&v| v < cutoff_rmsea).count() as f64 / (rmsea_fin.len() as f64)
    };

    let (
        cfi_draws,
        cfi_mean,
        cfi_median,
        cfi_hpd,
        p_cfi_above_cutoff,
        tli_draws,
        tli_mean,
        tli_median,
        tli_hpd,
        p_tli_above_cutoff,
    ) = if let Some(null_psis) = null_psi_draws {
        if null_psis.len() != lr_obs.len() {
            return Err(BfError::InvalidInput(format!(
                "null_psi_draws length {} does not match impl_covs length {}",
                null_psis.len(),
                lr_obs.len()
            )));
        }
        let obs_diag: Vec<f64> = (0..k).map(|i| obs_cov[(i, i)]).collect();
        let mut lr_null = Vec::with_capacity(null_psis.len());
        let mut psi_mean = vec![0.0; k];
        for psi in null_psis {
            lr_null.push(deviance_from_diag_with_obs_logdet(&obs_diag, logdet_obs, psi, n)?);
            for (j, &v) in psi.iter().enumerate() {
                psi_mean[j] += v;
            }
        }
        let ns_f = null_psis.len() as f64;
        for v in &mut psi_mean {
            *v /= ns_f;
        }
        let d_m_null = lr_null.iter().sum::<f64>() / ns_f;
        let d_tm_null = deviance_from_diag_with_obs_logdet(&obs_diag, logdet_obs, &psi_mean, n)?;
        let p_d_null = d_m_null - d_tm_null;

        let mut cfis = Vec::with_capacity(lr_obs.len());
        let mut tlis = Vec::with_capacity(lr_obs.len());
        for (&d_mod, &d_nul) in lr_obs.iter().zip(lr_null.iter()) {
            let cfi_raw = 1.0 - (d_mod - p_star) / (d_nul - p_star);
            let cfi = if cfi_raw.is_finite() {
                cfi_raw.clamp(0.0, 1.0)
            } else {
                f64::NAN
            };
            cfis.push(cfi);

            let num_null = (d_nul - p_d_null) / (p_star - p_d_null);
            let num_mod = (d_mod - p_d) / (p_star - p_d);
            let tli_raw = (num_null - num_mod) / (num_null - 1.0);
            let tli = if tli_raw.is_finite() {
                tli_raw.clamp(0.0, 1.0)
            } else {
                f64::NAN
            };
            tlis.push(tli);
        }
        let cfi_sum = summarize_draws(&cfis, ci_level);
        let tli_sum = summarize_draws(&tlis, ci_level);
        let cfi_fin: Vec<f64> = cfis.iter().copied().filter(|v| v.is_finite()).collect();
        let tli_fin: Vec<f64> = tlis.iter().copied().filter(|v| v.is_finite()).collect();
        let p_cfi = if cfi_fin.is_empty() {
            f64::NAN
        } else {
            cfi_fin.iter().filter(|&&v| v > cutoff_cfi_tli).count() as f64 / (cfi_fin.len() as f64)
        };
        let p_tli = if tli_fin.is_empty() {
            f64::NAN
        } else {
            tli_fin.iter().filter(|&&v| v > cutoff_cfi_tli).count() as f64 / (tli_fin.len() as f64)
        };
        (
            Some(cfis),
            Some(cfi_sum.mean),
            Some(cfi_sum.median),
            Some((cfi_sum.hpd_lower, cfi_sum.hpd_upper)),
            Some(p_cfi),
            Some(tlis),
            Some(tli_sum.mean),
            Some(tli_sum.median),
            Some((tli_sum.hpd_lower, tli_sum.hpd_upper)),
            Some(p_tli),
        )
    } else {
        (None, None, None, None, None, None, None, None, None, None)
    };

    Ok(BayesianFitResult {
        pairwise: false,
        lr: d_tm,
        p_d,
        srmr_point,
        srmr_draws,
        srmr_hpd,
        rmsea_draws,
        rmsea_mean: rmsea_sum.mean,
        rmsea_median: rmsea_sum.median,
        rmsea_hpd: (rmsea_sum.hpd_lower, rmsea_sum.hpd_upper),
        p_rmsea_below_cutoff,
        cfi_draws,
        cfi_mean,
        cfi_median,
        cfi_hpd,
        p_cfi_above_cutoff,
        tli_draws,
        tli_mean,
        tli_median,
        tli_hpd,
        p_tli_above_cutoff,
    })
}

/// Posterior predictive check eigenvalue intervals (observed vs. 95% model-implied).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PpcEigenvaluesResult {
    pub observed: Vec<f64>,
    pub lower_95: Vec<f64>,
    pub upper_95: Vec<f64>,
}

/// Compute descending eigenvalues of a symmetric matrix.
fn symmetric_eigenvalues_desc(mat: &DMatrix<f64>) -> Vec<f64> {
    let sym = 0.5 * (mat + mat.transpose());
    let eig = SymmetricEigen::new(sym);
    let mut vals: Vec<f64> = eig.eigenvalues.iter().copied().collect();
    vals.sort_by(|a, b| b.total_cmp(a));
    vals
}

/// Eigenvalue posterior predictive check comparing observed covariance eigenvalues against
/// 95% predictive intervals of replicated sample covariance matrices `S_rep ~ Wishart(n - 1, Sigma^{(s)}) / (n - 1)`.
///
/// By Cochran's theorem, for `n > k` drawing `S_rep` directly via Bartlett Wishart decomposition has
/// the exact distribution of `cov(mvrnorm(n, 0, Sigma^{(s)}))` in `O(k^3)` rather than `O(n k^2)`.
/// For `n <= k`, falls back to direct `n x k` Gaussian sample simulation.
// @method: rel-ppc-eigenvalues
pub fn compute_ppc_eigenvalues(
    obs_cov: &DMatrix<f64>,
    impl_covs: &[DMatrix<f64>],
    n: usize,
    seed: u64,
) -> Result<PpcEigenvaluesResult> {
    let k = obs_cov.nrows();
    if k == 0 || n < 2 || impl_covs.is_empty() {
        return Err(BfError::InvalidInput(
            "Invalid inputs for eigenvalue PPC".into(),
        ));
    }
    let observed = symmetric_eigenvalues_desc(obs_cov);
    let nsamp = impl_covs.len();
    let mut eig_cols: Vec<Vec<f64>> = (0..k).map(|_| Vec::with_capacity(nsamp)).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let df = (n - 1) as f64;

    for c in impl_covs {
        let sym = 0.5 * (c + c.transpose());
        let chol = Cholesky::new(sym).ok_or_else(|| {
            BfError::Numerical("Implied covariance is not positive definite during PPC".into())
        })?;
        let l_mat = chol.l();
        let rep_cov = if n > k {
            sample_wishart_from_chol(df, &l_mat, &mut rng)? / df
        } else {
            // Direct n x k simulation for n <= k
            let mut y = vec![0.0; n * k];
            for r in 0..n {
                let z = nalgebra::DVector::from_fn(k, |_, _| StandardNormal.sample(&mut rng));
                let x = &l_mat * z;
                for j in 0..k {
                    y[r * k + j] = x[j];
                }
            }
            sample_cov_complete(&y, n, k)
        };
        let ev = symmetric_eigenvalues_desc(&rep_cov);
        for j in 0..k {
            eig_cols[j].push(ev[j]);
        }
    }

    let mut lower_95 = Vec::with_capacity(k);
    let mut upper_95 = Vec::with_capacity(k);
    for mut col in eig_cols {
        col.sort_by(|a, b| a.total_cmp(b));
        lower_95.push(sorted_quantile_type7(&col, 0.025));
        upper_95.push(sorted_quantile_type7(&col, 0.975));
    }
    // Also sanity-check equal_tailed_interval import stays used if needed
    let _ = equal_tailed_interval;

    Ok(PpcEigenvaluesResult {
        observed,
        lower_95,
        upper_95,
    })
}

/// Deterministic summary of all covariance-derived reliability coefficients.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CovCoefficientsResult {
    pub alpha_unstd: f64,
    pub alpha_std: f64,
    pub lambda2_unstd: f64,
    pub lambda2_std: f64,
    pub splithalf_unstd: f64,
    pub splithalf_std: f64,
    pub avg_inter_item_cor: f64,
}

/// Compute all deterministic covariance-based reliability coefficients from `cov`.
pub fn compute_all_cov_coefficients(cov: &DMatrix<f64>) -> Result<CovCoefficientsResult> {
    let k = cov.nrows();
    if k < 2 || k != cov.ncols() {
        return Err(BfError::InvalidInput(
            "Covariance matrix must be square with dimension >= 2".into(),
        ));
    }
    let cor = cov_to_cor(cov);
    let (sa, sb) = odd_even_splits(k);
    Ok(CovCoefficientsResult {
        alpha_unstd: cronbach_alpha_from_cov(cov),
        alpha_std: cronbach_alpha_from_cov(&cor),
        lambda2_unstd: guttman_lambda2_from_cov(cov),
        lambda2_std: guttman_lambda2_from_cov(&cor),
        splithalf_unstd: splithalf_from_cov(cov, &sa, &sb, false),
        splithalf_std: splithalf_from_cov(cov, &sa, &sb, true),
        avg_inter_item_cor: avg_inter_item_cor_from_cov(cov),
    })
}

fn dmatrix_from_row_slice(flat: &[f64], nrows: usize, ncols: usize, name: &str) -> Result<DMatrix<f64>> {
    if flat.len() != nrows * ncols {
        return Err(BfError::InvalidInput(format!(
            "{name} length {} does not match {nrows} x {ncols} = {}",
            flat.len(),
            nrows * ncols
        )));
    }
    Ok(DMatrix::from_row_slice(nrows, ncols, flat))
}

fn dmatrix_to_row_vec(m: &DMatrix<f64>) -> Vec<f64> {
    let mut out = Vec::with_capacity(m.nrows() * m.ncols());
    for r in 0..m.nrows() {
        for c in 0..m.ncols() {
            out.push(m[(r, c)]);
        }
    }
    out
}

/// Slice-based wrapper around `compute_all_cov_coefficients` for row-major `k x k` slices.
pub fn compute_all_cov_coefficients_flat(cov: &[f64], k: usize) -> Result<CovCoefficientsResult> {
    let mat = dmatrix_from_row_slice(cov, k, k, "cov")?;
    compute_all_cov_coefficients(&mat)
}

/// Slice-based deterministic multidimensional `(omega_h, omega_t, impl_cov_flat)` evaluator.
#[allow(clippy::too_many_arguments)]
pub fn compute_multidim_omega_and_cov_flat(
    model_type: super::multidimensional::MultidimModelType,
    k: usize,
    m: usize,
    lambda_flat: &[f64],
    beta: Option<&[f64]>,
    theta: &[f64],
    psi_w: Option<&[f64]>,
    phi_flat: Option<&[f64]>,
) -> Result<(Option<f64>, f64, Vec<f64>)> {
    let lmat = dmatrix_from_row_slice(lambda_flat, k, m, "lambda_multi")?;
    match model_type {
        super::multidimensional::MultidimModelType::SecondOrder => {
            let b = beta.ok_or_else(|| {
                BfError::InvalidInput("beta is required for secondOrder model".into())
            })?;
            let pw = psi_w.ok_or_else(|| {
                BfError::InvalidInput("psi_w is required for secondOrder model".into())
            })?;
            let (oh, ot) = omegas_second_order(&lmat, b, theta, pw);
            let ic = impl_cov_second_order(&lmat, b, theta, pw);
            Ok((Some(oh), ot, dmatrix_to_row_vec(&ic)))
        }
        super::multidimensional::MultidimModelType::BiFactor => {
            let b = beta.ok_or_else(|| {
                BfError::InvalidInput("beta is required for biFactor model".into())
            })?;
            let (oh, ot) = omegas_bifactor(&lmat, b, theta);
            let ic = impl_cov_bifactor(&lmat, b, theta);
            Ok((Some(oh), ot, dmatrix_to_row_vec(&ic)))
        }
        super::multidimensional::MultidimModelType::Correlated => {
            let pf = phi_flat.ok_or_else(|| {
                BfError::InvalidInput("phi is required for correlated model".into())
            })?;
            let pmat = dmatrix_from_row_slice(pf, m, m, "phi")?;
            let ot = omega_correlated(&lmat, &pmat, theta);
            let ic = impl_cov_correlated(&lmat, &pmat, theta);
            Ok((None, ot, dmatrix_to_row_vec(&ic)))
        }
    }
}

/// Slice-based wrapper around `compute_bayesian_fit_indices` for row-major `k x k` matrices.
#[allow(clippy::too_many_arguments)]
pub fn compute_bayesian_fit_indices_flat(
    obs_cov: &[f64],
    k: usize,
    impl_covs: &[Vec<f64>],
    impl_cov_mean: Option<&[f64]>,
    n: usize,
    pairwise: bool,
    null_psi_draws: Option<&[Vec<f64>]>,
    ci_level: f64,
    cutoff_rmsea: f64,
    cutoff_cfi_tli: f64,
) -> Result<BayesianFitResult> {
    let obs_mat = dmatrix_from_row_slice(obs_cov, k, k, "obs_cov")?;
    let mut impl_mats = Vec::with_capacity(impl_covs.len());
    for (idx, flat) in impl_covs.iter().enumerate() {
        impl_mats.push(dmatrix_from_row_slice(flat, k, k, &format!("impl_covs[{idx}]"))?);
    }
    let mean_mat = match impl_cov_mean {
        Some(flat) => Some(dmatrix_from_row_slice(flat, k, k, "impl_cov_mean")?),
        None => None,
    };
    compute_bayesian_fit_indices(
        &obs_mat,
        &impl_mats,
        mean_mat.as_ref(),
        n,
        pairwise,
        null_psi_draws,
        ci_level,
        cutoff_rmsea,
        cutoff_cfi_tli,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cronbach_alpha_and_lambda2_match_bayesrel_exact() {
        let m = DMatrix::from_row_slice(
            4,
            4,
            &[
                2.0, 0.8, 0.6, 0.5, //
                0.8, 1.5, 0.7, 0.4, //
                0.6, 0.7, 1.8, 0.9, //
                0.5, 0.4, 0.9, 1.2,
            ],
        );
        let alpha = cronbach_alpha_from_cov(&m);
        let l2 = guttman_lambda2_from_cov(&m);
        assert!((alpha - 8.0 / 11.0).abs() < 1e-15, "alpha={alpha}");
        assert!(
            (l2 - 0.7334437776564657).abs() < 1e-14,
            "l2={l2}"
        );

        // Scale invariance at 1e100 and 1e-100
        let big = &m * 1e100;
        let tiny = &m * 1e-100;
        assert!((cronbach_alpha_from_cov(&big) - alpha).abs() < 1e-14);
        assert!((cronbach_alpha_from_cov(&tiny) - alpha).abs() < 1e-14);
        assert!((guttman_lambda2_from_cov(&big) - l2).abs() < 1e-14);
        assert!((guttman_lambda2_from_cov(&tiny) - l2).abs() < 1e-14);
    }

    #[test]
    fn omega_unidimensional_and_multidimensional_identities() {
        let lam = [0.8, 0.7, 0.6, 0.5];
        let psi = [0.36, 0.51, 0.64, 0.75];
        let om = omega_unidimensional(&lam, &psi, false);
        let expected = (2.6_f64 * 2.6) / (2.6 * 2.6 + 2.26);
        assert!((om - expected).abs() < 1e-15);

        let om_std = omega_unidimensional(&lam, &psi, true);
        assert!((om_std - expected).abs() < 1e-15); // already unit total variance items

        // Second-order: implied covariance sum equals S_gen + S_spec + S_theta
        let lmat = DMatrix::from_row_slice(
            6,
            2,
            &[
                0.8, 0.0, //
                0.7, 0.0, //
                0.6, 0.0, //
                0.0, 0.75, //
                0.0, 0.65, //
                0.0, 0.55,
            ],
        );
        let beta = [0.7, 0.8];
        let theta = [0.3, 0.4, 0.5, 0.35, 0.45, 0.55];
        let psi_w = [0.51, 0.36];
        let (om_h, om_t) = omegas_second_order(&lmat, &beta, &theta, &psi_w);
        let icov = impl_cov_second_order(&lmat, &beta, &theta, &psi_w);
        let total_var: f64 = icov.iter().sum();
        let err_var: f64 = theta.iter().sum();
        assert!((om_t - (total_var - err_var) / total_var).abs() < 1e-14);
        assert!(om_h > 0.0 && om_h < om_t && om_t < 1.0);
    }

    #[test]
    fn deviance_and_srmr_zero_when_impl_equals_obs() {
        let s = DMatrix::from_row_slice(
            3,
            3,
            &[
                1.5, 0.6, 0.4, //
                0.6, 1.2, 0.5, //
                0.4, 0.5, 1.0,
            ],
        );
        assert!(srmr_from_cov(&s, &s).abs() < 1e-15);
        assert!(deviance_from_cov(&s, &s, 100).unwrap().abs() < 1e-12);
    }
}
