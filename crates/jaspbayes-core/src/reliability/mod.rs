//! Pure-Rust Bayesian Reliability & Rater Agreement engine (`jaspReliability` / `Bayesrel`).
//!
//! Provides exact, parallel, panic-free implementations of:
//! - Deterministic reliability coefficients & Bayesian SEM fit indices (`coefficients`)
//! - Unidimensional Bayesian reliability: Inverse-Wishart covariance sampler & single-factor CFA
//!   Gibbs sampler with missing-data data augmentation (`unidimensional`)
//! - Multidimensional Bayesian reliability: second-order, bi-factor, and correlated-factors CFA
//!   Gibbs samplers with missing-data data augmentation (`multidimensional`)
//! - Bayesian Rater Agreement: Dirichlet-Multinomial posterior sampling for Cohen's, weighted, and
//!   Fleiss' kappa plus exact closed-form Dirichlet moments (`rater_agreement`)

pub mod coefficients;
pub mod multidimensional;
pub mod rater_agreement;
pub mod unidimensional;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nalgebra::{Cholesky, DMatrix, DVector};
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{ChiSquared, Distribution, Gamma, StandardNormal};
use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Normal};

use crate::bma::sorted_quantile_type7;
use crate::error::{BfError, Result};
use crate::posterior::hpd_interval_sorted;

pub use coefficients::{
    avg_inter_item_cor_from_cov, brmsea_from_deviance, compute_all_cov_coefficients,
    compute_all_cov_coefficients_flat, compute_bayesian_fit_indices,
    compute_bayesian_fit_indices_flat, compute_multidim_omega_and_cov_flat,
    compute_ppc_eigenvalues, cov_to_cor, cronbach_alpha_from_cov, deviance_from_cov,
    guttman_lambda2_from_cov, impl_cov_bifactor, impl_cov_correlated, impl_cov_second_order,
    impl_cov_unidimensional, odd_even_splits, omega_correlated, omega_unidimensional,
    omegas_bifactor, omegas_second_order, scale_cov_matrix, splithalf_from_cov, srmr_from_cov,
    standardize_loadings, BayesianFitResult, CovCoefficientsResult, PpcEigenvaluesResult,
};
pub use multidimensional::{
    sample_multidim_prior, sample_reliability_multidim, MultidimConfig, MultidimModelType,
    MultidimPriorResult, MultidimPriors, MultidimResult,
};
pub use rater_agreement::{
    build_weight_matrix, rater_agreement_exact_moments, sample_rater_agreement,
    RaterAgreementConfig, RaterAgreementExactMoments, RaterAgreementResult, RaterChanceScheme,
    RaterWeightScheme,
};
pub use unidimensional::{
    sample_cov_prior, sample_item_rest_correlation, sample_omega_uni_prior, sample_reliability_cov,
    sample_reliability_omega, sample_reliability_omega_null, CovPriorResult, CovSamplerConfig,
    CovSamplerResult, ItemRestResult, OmegaNullResult, OmegaUniConfig, OmegaUniResult,
};

/// Progress and cooperative-cancellation callback `(completed, total, phase_label) -> keep_going`.
pub type ReliabilityProgressCallback = Arc<dyn Fn(usize, usize, &str) -> bool + Send + Sync>;

/// Complete posterior & convergence diagnostic summary for a multi-chain scalar parameter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChainParamSummary {
    pub mean: f64,
    pub sd: f64,
    pub median: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub hpd_lower: f64,
    pub hpd_upper: f64,
    pub rhat: f64,
    pub ess_bulk: f64,
    pub ess_tail: f64,
}

impl ChainParamSummary {
    /// Summarize multi-chain posterior draws (`chains[c][d]`) at credible level `ci_level`.
    pub fn from_chains(chains: &[Vec<f64>], ci_level: f64) -> Self {
        let mut flat: Vec<f64> = chains
            .iter()
            .flat_map(|c| c.iter().copied())
            .filter(|v| v.is_finite())
            .collect();
        let n = flat.len();
        if n == 0 {
            return Self {
                mean: f64::NAN,
                sd: f64::NAN,
                median: f64::NAN,
                ci_lower: f64::NAN,
                ci_upper: f64::NAN,
                hpd_lower: f64::NAN,
                hpd_upper: f64::NAN,
                rhat: f64::NAN,
                ess_bulk: f64::NAN,
                ess_tail: f64::NAN,
            };
        }
        let n_f = n as f64;
        let mean = flat.iter().sum::<f64>() / n_f;
        let sd = if n > 1 {
            let ss: f64 = flat.iter().map(|&v| (v - mean) * (v - mean)).sum();
            (ss / (n_f - 1.0)).max(0.0).sqrt()
        } else {
            0.0
        };
        flat.sort_by(|a, b| a.total_cmp(b));
        let alpha = 0.5 * (1.0 - ci_level.clamp(0.0, 1.0));
        let median = sorted_quantile_type7(&flat, 0.5);
        let ci_lower = sorted_quantile_type7(&flat, alpha);
        let ci_upper = sorted_quantile_type7(&flat, 1.0 - alpha);
        let (hpd_lower, hpd_upper) = hpd_interval_sorted(&flat, ci_level);
        let (rhat, ess_bulk, ess_tail) = vehtari_rhat_ess(chains);
        Self {
            mean,
            sd,
            median,
            ci_lower,
            ci_upper,
            hpd_lower,
            hpd_upper,
            rhat,
            ess_bulk,
            ess_tail,
        }
    }
}

/// Deterministic per-chain seed derivation via SplitMix64 mixing.
#[inline]
pub(crate) fn chain_seed(base_seed: u64, stream: u64, chain_idx: usize) -> u64 {
    let mut z = base_seed
        .wrapping_add(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(stream.wrapping_add(1)))
        .wrapping_add(0xBF58_476D_1CE4_E5B9_u64.wrapping_mul((chain_idx as u64).wrapping_add(1)));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Throttled multi-thread progress & cancellation tracker (emits at most every 150 ms).
pub(crate) struct ProgressTracker {
    cb: Option<ReliabilityProgressCallback>,
    total: usize,
    phase: String,
    done: AtomicUsize,
    cancelled: AtomicBool,
    last_emit: Mutex<Instant>,
}

impl ProgressTracker {
    pub(crate) fn new(
        cb: Option<ReliabilityProgressCallback>,
        total: usize,
        phase: impl Into<String>,
    ) -> Self {
        Self {
            cb,
            total: total.max(1),
            phase: phase.into(),
            done: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            last_emit: Mutex::new(Instant::now() - Duration::from_secs(1)),
        }
    }

    #[inline]
    pub(crate) fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    pub(crate) fn tick(&self, delta: usize) -> Result<()> {
        if self.is_cancelled() {
            return Err(BfError::Cancelled);
        }
        let completed = self.done.fetch_add(delta, Ordering::Relaxed) + delta;
        let Some(ref cb) = self.cb else {
            return Ok(());
        };
        if let Ok(mut guard) = self.last_emit.try_lock() {
            if completed >= self.total || guard.elapsed() >= Duration::from_millis(150) {
                *guard = Instant::now();
                let keep_going = cb(completed.min(self.total), self.total, &self.phase);
                if !keep_going {
                    self.cancelled.store(true, Ordering::Relaxed);
                    return Err(BfError::Cancelled);
                }
            }
        }
        if self.is_cancelled() {
            Err(BfError::Cancelled)
        } else {
            Ok(())
        }
    }
}

/// Validate MCMC schedule `(samples, burnin, thinning, chains)` matching `Bayesrel` conventions.
///
/// In `Bayesrel`, `samples` is the total number of iterations per chain INCLUDING `burnin`, so the
/// number of retained post-burnin draws per chain is `ceil((samples - burnin) / thinning)`.
pub(crate) fn validate_mcmc_schedule(
    samples: usize,
    burnin: usize,
    thinning: usize,
    chains: usize,
) -> Result<usize> {
    if chains == 0 {
        return Err(BfError::InvalidInput("chains must be at least 1".into()));
    }
    if thinning == 0 {
        return Err(BfError::InvalidInput("thinning must be at least 1".into()));
    }
    if samples <= burnin {
        return Err(BfError::InvalidInput(format!(
            "samples ({samples}) must be strictly greater than burnin ({burnin})"
        )));
    }
    let post = samples - burnin;
    let retained = (post + thinning - 1) / thinning;
    if retained < 1 {
        return Err(BfError::InvalidInput(
            "Too few MCMC samples remain after burn-in and thinning".into(),
        ));
    }
    Ok(retained)
}

/// Sample `Gamma(shape, rate)` safely (converting rate parameterization to `rand_distr` scale).
#[inline]
pub(crate) fn sample_gamma_rate(shape: f64, rate: f64, rng: &mut ChaCha8Rng) -> Result<f64> {
    if !shape.is_finite() || shape <= 0.0 || !rate.is_finite() || rate <= 0.0 {
        return Err(BfError::Numerical(format!(
            "Invalid Gamma parameters: shape={shape}, rate={rate}"
        )));
    }
    let scale = 1.0 / rate;
    if !scale.is_finite() || scale <= 0.0 {
        return Err(BfError::Numerical(format!(
            "Gamma scale underflow/overflow for rate={rate}"
        )));
    }
    let dist = Gamma::new(shape, scale)
        .map_err(|e| BfError::Numerical(format!("Gamma distribution error: {e}")))?;
    Ok(dist.sample(rng))
}

/// Draw `Sigma ~ InvWishart(nu, scale_mat)` using the exact Bartlett lower-Cholesky decomposition.
///
/// If `scale_mat = L L^T` and `B` is lower-triangular with `B_{ii} ~ sqrt(ChiSquared(nu - i))`
/// and `B_{ij} ~ N(0, 1)` (`i > j`), then `B B^T ~ Wishart(nu, I_k)`, so
/// `Sigma = L (B B^T)^{-1} L^T = X X^T` where `B X^T = L^T` (exact match to `LaplacesDemon::rinvwishart`).
// @method: rel-inv-wishart
pub fn sample_inv_wishart(
    nu: f64,
    scale_mat: &DMatrix<f64>,
    rng: &mut ChaCha8Rng,
) -> Result<DMatrix<f64>> {
    let k = scale_mat.nrows();
    if k == 0 || k != scale_mat.ncols() {
        return Err(BfError::InvalidInput(
            "Inverse-Wishart scale matrix must be non-empty square".into(),
        ));
    }
    if !nu.is_finite() || nu < (k as f64) {
        return Err(BfError::InvalidInput(format!(
            "Inverse-Wishart degrees of freedom nu={nu} must be >= dimension k={k}"
        )));
    }
    // Fast exact 1x1 path
    if k == 1 {
        let s = scale_mat[(0, 0)];
        if !s.is_finite() || s <= 0.0 {
            return Err(BfError::Numerical(
                "Inverse-Wishart 1x1 scale must be strictly positive".into(),
            ));
        }
        let chi = ChiSquared::new(nu)
            .map_err(|e| BfError::Numerical(format!("ChiSquared({nu}) error: {e}")))?;
        let x = chi.sample(rng).max(1e-100);
        return Ok(DMatrix::from_element(1, 1, s / x));
    }

    let sym = 0.5 * (scale_mat + scale_mat.transpose());
    let chol = Cholesky::new(sym).ok_or_else(|| {
        BfError::Numerical("Inverse-Wishart scale matrix is not positive definite".into())
    })?;
    let l_mat = chol.l();
    sample_inv_wishart_from_chol(nu, &l_mat, rng)
}

/// Draw `Sigma ~ InvWishart(nu, L L^T)` directly from precomputed lower Cholesky `l_mat`.
pub(crate) fn sample_inv_wishart_from_chol(
    nu: f64,
    l_mat: &DMatrix<f64>,
    rng: &mut ChaCha8Rng,
) -> Result<DMatrix<f64>> {
    let k = l_mat.nrows();
    let mut b_mat = DMatrix::<f64>::zeros(k, k);
    for i in 0..k {
        let df = nu - (i as f64);
        if df <= 0.0 {
            return Err(BfError::Numerical(format!(
                "Invalid Bartlett chi-squared df={df}"
            )));
        }
        let chi = ChiSquared::new(df)
            .map_err(|e| BfError::Numerical(format!("ChiSquared({df}) error: {e}")))?;
        let x = chi.sample(rng).max(1e-100);
        b_mat[(i, i)] = x.sqrt();
        for j in 0..i {
            b_mat[(i, j)] = StandardNormal.sample(rng);
        }
    }
    // Solve B * Y = L^T for Y (k x k), so Y = B^{-1} L^T and X = Y^T = L B^{-T}, Sigma = X X^T = Y^T Y.
    let mut y = l_mat.transpose();
    if !b_mat.solve_lower_triangular_mut(&mut y) {
        return Err(BfError::Numerical(
            "Singular Bartlett factor during Inverse-Wishart draw".into(),
        ));
    }
    let sigma = y.transpose() * y;
    Ok(0.5 * (&sigma + sigma.transpose()))
}

/// Draw `W ~ Wishart(nu, L L^T)` using Bartlett lower-Cholesky decomposition (requires `nu >= k`).
pub(crate) fn sample_wishart_from_chol(
    nu: f64,
    l_mat: &DMatrix<f64>,
    rng: &mut ChaCha8Rng,
) -> Result<DMatrix<f64>> {
    let k = l_mat.nrows();
    let mut a = DMatrix::<f64>::zeros(k, k);
    for i in 0..k {
        let df = nu - (i as f64);
        let chi = ChiSquared::new(df)
            .map_err(|e| BfError::Numerical(format!("ChiSquared({df}) error: {e}")))?;
        a[(i, i)] = chi.sample(rng).max(1e-100).sqrt();
        for j in 0..i {
            a[(i, j)] = StandardNormal.sample(rng);
        }
    }
    let la = l_mat * a;
    let w = &la * la.transpose();
    Ok(0.5 * (&w + w.transpose()))
}

/// Draw a vector from `N(mean, L L^T)` where `chol_l` is lower-triangular.
#[inline]
pub(crate) fn sample_mvnormal_from_chol(
    mean: &DVector<f64>,
    chol_l: &DMatrix<f64>,
    rng: &mut ChaCha8Rng,
) -> DVector<f64> {
    let d = mean.len();
    let z = DVector::from_fn(d, |_, _| StandardNormal.sample(rng));
    mean + chol_l * z
}

/// Exact conditional Gaussian Gibbs sweep over all missing cells given covariance `sigma` and mean `mu`.
///
/// Exploits the precision-matrix block identity `Omega = Sigma^{-1}`:
/// `Var(Y_c | Y_{-c}) = 1 / Omega_{cc}` and `E[Y_c | Y_{-c}] = mu_c - sum_{j != c} (Omega_{cj} / Omega_{cc}) (Y_j - mu_j)`,
/// requiring only a single `O(k^3)` Cholesky inversion per Gibbs iteration instead of `k` separate `(k-1) x (k-1)` solves.
// @method: rel-missing-gibbs
pub(crate) fn impute_missing_cells(
    data_complete: &mut [f64],
    k: usize,
    missing_by_col: &[(usize, Vec<usize>)],
    sigma: &DMatrix<f64>,
    mu: &[f64],
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    if missing_by_col.is_empty() {
        return Ok(());
    }
    let sym = 0.5 * (sigma + sigma.transpose());
    let chol = Cholesky::new(sym).ok_or_else(|| {
        BfError::Numerical("Covariance matrix is not positive definite during imputation".into())
    })?;
    let omega = chol.inverse();

    for (col, rows) in missing_by_col {
        let c = *col;
        let prec_cc = omega[(c, c)];
        if !prec_cc.is_finite() || prec_cc <= 0.0 {
            return Err(BfError::Numerical(format!(
                "Non-positive conditional precision Omega[{c},{c}]={prec_cc}"
            )));
        }
        let cond_var = 1.0 / prec_cc;
        let cond_sd = cond_var.sqrt();
        let inv_prec = -1.0 / prec_cc;
        let mu_c = mu[c];
        for &r in rows {
            let row_slice = &data_complete[r * k..(r + 1) * k];
            let mut lin = 0.0;
            for j in 0..k {
                if j != c {
                    lin += omega[(c, j)] * (row_slice[j] - mu[j]);
                }
            }
            let cond_mean = mu_c + inv_prec * lin;
            let z: f64 = StandardNormal.sample(rng);
            data_complete[r * k + c] = cond_mean + cond_sd * z;
        }
    }
    Ok(())
}

/// Validate a row-major `n x k` matrix (checking dimensions, finite non-missing entries,
/// `>= 3` observed entries and strictly positive variance per column).
pub(crate) fn validate_data_matrix(
    data: &[f64],
    n: usize,
    k: usize,
    allow_missing: bool,
) -> Result<()> {
    if k < 2 {
        return Err(BfError::InvalidInput(
            "Reliability analysis requires at least 2 variables".into(),
        ));
    }
    if n < 3 {
        return Err(BfError::InsufficientData(format!(
            "Reliability analysis requires at least 3 observations (got {n})"
        )));
    }
    if data.len() != n * k {
        return Err(BfError::InvalidInput(format!(
            "Data length {} does not match n * k = {}",
            data.len(),
            n * k
        )));
    }
    for j in 0..k {
        let mut count = 0usize;
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for r in 0..n {
            let v = data[r * k + j];
            if v.is_nan() {
                if !allow_missing {
                    return Err(BfError::InvalidInput(format!(
                        "Missing value (NaN) at row {r}, col {j} with complete-case mode"
                    )));
                }
                continue;
            }
            if !v.is_finite() {
                return Err(BfError::InvalidInput(format!(
                    "Non-finite value at row {r}, col {j}"
                )));
            }
            count += 1;
            sum += v;
            sum_sq += v * v;
        }
        if count < 3 {
            return Err(BfError::InsufficientData(format!(
                "Variable index {j} has fewer than 3 valid observations ({count})"
            )));
        }
        let mean = sum / (count as f64);
        let var = (sum_sq - (count as f64) * mean * mean) / ((count - 1) as f64);
        if !var.is_finite() || var <= 0.0 {
            return Err(BfError::InvalidInput(format!(
                "Variable index {j} has zero variance"
            )));
        }
    }
    Ok(())
}

/// Filter out rows containing any `NaN` (listwise deletion).
pub(crate) fn drop_missing_rows(data: &[f64], n: usize, k: usize) -> (Vec<f64>, usize) {
    let mut out = Vec::with_capacity(data.len());
    let mut kept = 0usize;
    for r in 0..n {
        let row = &data[r * k..(r + 1) * k];
        if row.iter().all(|v| !v.is_nan()) {
            out.extend_from_slice(row);
            kept += 1;
        }
    }
    (out, kept)
}

/// Compute observed column means and optionally column-center `data` (ignoring `NaN`s).
pub(crate) fn prepare_centered_data(
    data: &[f64],
    n: usize,
    k: usize,
    center: bool,
) -> (Vec<f64>, Vec<f64>, Vec<(usize, Vec<usize>)>) {
    let mut col_means = vec![0.0; k];
    let mut missing_by_col: Vec<(usize, Vec<usize>)> = Vec::new();
    for j in 0..k {
        let mut s = 0.0;
        let mut cnt = 0usize;
        let mut miss_rows = Vec::new();
        for r in 0..n {
            let v = data[r * k + j];
            if v.is_nan() {
                miss_rows.push(r);
            } else {
                s += v;
                cnt += 1;
            }
        }
        if cnt > 0 {
            col_means[j] = s / (cnt as f64);
        }
        if !miss_rows.is_empty() {
            missing_by_col.push((j, miss_rows));
        }
    }
    let mut out = data.to_vec();
    if center {
        for r in 0..n {
            for j in 0..k {
                let v = out[r * k + j];
                if !v.is_nan() {
                    out[r * k + j] = v - col_means[j];
                }
            }
        }
    }
    (out, col_means, missing_by_col)
}

/// Sample covariance matrix (`1 / (n - 1)`) for complete row-major `n x k` data.
pub(crate) fn sample_cov_complete(data: &[f64], n: usize, k: usize) -> DMatrix<f64> {
    let mut means = vec![0.0; k];
    for r in 0..n {
        for j in 0..k {
            means[j] += data[r * k + j];
        }
    }
    for m in &mut means {
        *m /= n as f64;
    }
    let mut s = DMatrix::<f64>::zeros(k, k);
    for r in 0..n {
        for i in 0..k {
            let di = data[r * k + i] - means[i];
            for j in 0..=i {
                let dj = data[r * k + j] - means[j];
                s[(i, j)] += di * dj;
            }
        }
    }
    let denom = (n - 1) as f64;
    for i in 0..k {
        for j in 0..=i {
            let val = s[(i, j)] / denom;
            s[(i, j)] = val;
            s[(j, i)] = val;
        }
    }
    s
}

/// Pairwise-complete sample covariance matrix matching R's `stats::cov(x, use = "pairwise.complete.obs")`.
pub(crate) fn sample_cov_pairwise(data: &[f64], n: usize, k: usize) -> Result<DMatrix<f64>> {
    let mut cov = DMatrix::<f64>::zeros(k, k);
    for i in 0..k {
        for j in 0..=i {
            let mut cnt = 0usize;
            let mut sx = 0.0;
            let mut sy = 0.0;
            for r in 0..n {
                let x = data[r * k + i];
                let y = data[r * k + j];
                if !x.is_nan() && !y.is_nan() {
                    cnt += 1;
                    sx += x;
                    sy += y;
                }
            }
            if cnt < 2 {
                return Err(BfError::InsufficientData(format!(
                    "Pairwise covariance requires at least 2 paired observations for items ({i}, {j})"
                )));
            }
            let mx = sx / (cnt as f64);
            let my = sy / (cnt as f64);
            let mut sxy = 0.0;
            for r in 0..n {
                let x = data[r * k + i];
                let y = data[r * k + j];
                if !x.is_nan() && !y.is_nan() {
                    sxy += (x - mx) * (y - my);
                }
            }
            let val = sxy / ((cnt - 1) as f64);
            cov[(i, j)] = val;
            cov[(j, i)] = val;
        }
    }
    Ok(cov)
}

/// Sample standard deviation with denominator `n - 1` (matching R's `stats::sd`).
#[inline]
pub(crate) fn sample_sd(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n < 2 {
        return f64::NAN;
    }
    let mean = xs.iter().sum::<f64>() / (n as f64);
    let ss: f64 = xs.iter().map(|&v| (v - mean) * (v - mean)).sum();
    (ss / ((n - 1) as f64)).max(0.0).sqrt()
}

/// Standardize a vector in-place by its sample SD (`x / sd(x)`), guarded against zero SD.
#[inline]
pub(crate) fn normalize_by_sd(xs: &mut [f64]) {
    let sd = sample_sd(xs);
    if sd.is_finite() && sd > 1e-15 {
        for v in xs.iter_mut() {
            *v /= sd;
        }
    }
}

/// Self-contained Vehtari et al. (2021) rank-normalized folded split-R-hat, bulk-ESS, and tail-ESS.
///
/// Works independently of the `mixed` Cargo feature flag so `reliability` compiles under all feature sets.
pub fn vehtari_rhat_ess(chains: &[Vec<f64>]) -> (f64, f64, f64) {
    if chains.is_empty() || chains[0].len() < 4 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if chains.iter().any(|c| c.iter().any(|x| !x.is_finite())) {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let first = chains[0][0];
    if chains
        .iter()
        .all(|c| c.iter().all(|&x| (x - first).abs() == 0.0))
    {
        let total = (chains.len() * chains[0].len()) as f64;
        return (1.0, total, total);
    }

    let split = split_chains(chains);
    if split.len() < 2 || split[0].len() < 2 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }

    let z_bulk = rank_normalize(&split);
    let rhat_bulk = classic_rhat(&z_bulk);
    let ess_bulk = ess_from_split_chains(&z_bulk);

    let mut all_vals: Vec<f64> = split.iter().flat_map(|c| c.iter().copied()).collect();
    all_vals.sort_by(|a, b| a.total_cmp(b));
    let med = sorted_quantile_type7(&all_vals, 0.5);
    let folded: Vec<Vec<f64>> = split
        .iter()
        .map(|c| c.iter().map(|&x| (x - med).abs()).collect())
        .collect();
    let z_folded = rank_normalize(&folded);
    let rhat_folded = classic_rhat(&z_folded);
    let rhat = rhat_bulk.max(rhat_folded);

    let q05 = sorted_quantile_type7(&all_vals, 0.05);
    let q95 = sorted_quantile_type7(&all_vals, 0.95);
    let ind05: Vec<Vec<f64>> = split
        .iter()
        .map(|c| {
            c.iter()
                .map(|&x| if x <= q05 { 1.0 } else { 0.0 })
                .collect()
        })
        .collect();
    let ind95: Vec<Vec<f64>> = split
        .iter()
        .map(|c| {
            c.iter()
                .map(|&x| if x <= q95 { 1.0 } else { 0.0 })
                .collect()
        })
        .collect();
    let ess_tail = ess_from_split_chains(&ind05).min(ess_from_split_chains(&ind95));

    (rhat, ess_bulk, ess_tail)
}

fn split_chains(chains: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let min_len = chains.iter().map(|c| c.len()).min().unwrap_or(0);
    let half = min_len / 2;
    let mut out = Vec::with_capacity(chains.len() * 2);
    for c in chains {
        out.push(c[..half].to_vec());
        out.push(c[(min_len - half)..min_len].to_vec());
    }
    out
}

fn rank_normalize(chains: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let m = chains.len();
    let n = chains[0].len();
    let total = m * n;
    let mut indexed: Vec<(f64, usize, usize)> = Vec::with_capacity(total);
    for (ci, c) in chains.iter().enumerate() {
        for (di, &val) in c.iter().enumerate() {
            indexed.push((val, ci, di));
        }
    }
    indexed.sort_by(|a, b| a.0.total_cmp(&b.0));

    let std_norm = Normal::new(0.0, 1.0).unwrap();
    let mut out = vec![vec![0.0; n]; m];
    let s_f = total as f64;
    let mut i = 0;
    while i < total {
        let mut j = i + 1;
        while j < total && indexed[j].0 == indexed[i].0 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
        let u = ((avg_rank - 0.375) / (s_f + 0.25)).clamp(1e-12, 1.0 - 1e-12);
        let z = std_norm.inverse_cdf(u);
        for &(_, ci, di) in &indexed[i..j] {
            out[ci][di] = z;
        }
        i = j;
    }
    out
}

fn classic_rhat(chains: &[Vec<f64>]) -> f64 {
    let m = chains.len() as f64;
    let n = chains[0].len() as f64;
    let means: Vec<f64> = chains.iter().map(|c| c.iter().sum::<f64>() / n).collect();
    let grand_mean = means.iter().sum::<f64>() / m;
    let b = n
        * means
            .iter()
            .map(|&mu| (mu - grand_mean).powi(2))
            .sum::<f64>()
        / (m - 1.0);
    let w: f64 = chains
        .iter()
        .zip(&means)
        .map(|(c, &mu)| c.iter().map(|&x| (x - mu).powi(2)).sum::<f64>() / (n - 1.0))
        .sum::<f64>()
        / m;
    if w <= 0.0 {
        return if b > 0.0 { f64::INFINITY } else { 1.0 };
    }
    let var_hat = ((n - 1.0) / n) * w + b / n;
    (var_hat / w).sqrt()
}

fn ess_from_split_chains(chains: &[Vec<f64>]) -> f64 {
    let m = chains.len();
    let n = chains[0].len();
    let m_f = m as f64;
    let n_f = n as f64;

    let means: Vec<f64> = chains.iter().map(|c| c.iter().sum::<f64>() / n_f).collect();
    let grand_mean = means.iter().sum::<f64>() / m_f;
    let b = n_f
        * means
            .iter()
            .map(|&mu| (mu - grand_mean).powi(2))
            .sum::<f64>()
        / (m_f - 1.0);

    let mut chain_vars = Vec::with_capacity(m);
    let mut centered: Vec<Vec<f64>> = Vec::with_capacity(m);
    for (c, &mu) in chains.iter().zip(&means) {
        let c_cent: Vec<f64> = c.iter().map(|&x| x - mu).collect();
        let v = c_cent.iter().map(|&x| x * x).sum::<f64>() / (n_f - 1.0);
        chain_vars.push(v);
        centered.push(c_cent);
    }
    let w = chain_vars.iter().sum::<f64>() / m_f;
    let var_hat = ((n_f - 1.0) / n_f) * w + b / n_f;
    if var_hat <= 0.0 || !var_hat.is_finite() {
        return (m * n) as f64;
    }

    let max_lag = n - 1;
    let autocov_at = |lag: usize| -> f64 {
        let mut sum = 0.0;
        for c in &centered {
            let mut dot = 0.0;
            for i in 0..(n - lag) {
                dot += c[i] * c[i + lag];
            }
            sum += dot / n_f;
        }
        sum / m_f
    };

    let rho_at = |lag: usize| -> f64 {
        if lag == 0 {
            1.0
        } else {
            1.0 - (w - autocov_at(lag)) / var_hat
        }
    };

    let mut p_hat = Vec::new();
    let mut t = 0usize;
    while 2 * t + 1 <= max_lag {
        let pair = rho_at(2 * t) + rho_at(2 * t + 1);
        if pair <= 0.0 {
            break;
        }
        p_hat.push(pair);
        t += 1;
    }

    if p_hat.is_empty() {
        return (m * n) as f64;
    }

    for k in 1..p_hat.len() {
        if p_hat[k] > p_hat[k - 1] {
            p_hat[k] = p_hat[k - 1];
        }
    }

    let tau = (-1.0 + 2.0 * p_hat.iter().sum::<f64>()).max(1.0 / ((m * n) as f64).ln().max(1.0));
    let raw_ess = (m_f * n_f) / tau;
    raw_ess.min(m_f * n_f * (m_f * n_f).log10().max(1.0))
}

/// Draw a uniform random `f64` strictly inside `(0, 1)` for safe log-space sampling.
#[inline]
pub(crate) fn sample_open_unit_uniform(rng: &mut ChaCha8Rng) -> f64 {
    let u: f64 = rng.gen();
    u.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON)
}
