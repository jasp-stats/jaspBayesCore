//! Meng–Wong (1996) iterative bridge sampling (`"normal"` and `"warp3"` proposals)
//! and Frühwirth-Schnatter (2004) relative mean-squared error (`re2`) on unconstrained
//! posterior spaces, matching `bridgesampling::bridge_sampler` (Gronau et al., 2017, 2020).

use std::f64::consts::LN_2;

use nalgebra::{DMatrix, DVector};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use serde::{Deserialize, Serialize};

use crate::bma::{logaddexp, logsumexp};
use crate::error::{BfError, Result};
use crate::math::special::LN_SQRT_2PI;

/// Proposal distribution family for bridge sampling on unconstrained space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BridgeMethod {
    /// Multivariate Normal proposal `N(mu_hat, Sigma_hat)`.
    Normal,
    /// Warp-III symmetrized proposal matching mean, covariance, and eliminating skewness.
    Warp3,
}

impl BridgeMethod {
    pub fn from_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "normal" | "gaussian" => Ok(Self::Normal),
            "warp3" | "warp-3" | "warp_3" => Ok(Self::Warp3),
            other => Err(BfError::InvalidInput(format!(
                "Unknown bridge_method '{other}'. Expected 'normal' or 'warp3'."
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Warp3 => "warp3",
        }
    }
}

/// Output of the pure Meng–Wong (1996) fixed-point iteration.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BridgeIterResult {
    pub log_ml: f64,
    pub n_iter: usize,
    pub converged: bool,
}

/// Complete bridge sampling result including Frühwirth-Schnatter (2004) `re2` & `cv`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BridgeResult {
    pub log_ml: f64,
    pub re2: f64,
    pub cv: f64,
    pub n_iter: usize,
    pub converged: bool,
    pub method: BridgeMethod,
}

/// Pure log-space Meng–Wong (1996) iterative fixed-point solver given posterior
/// `(logp_post, logg_post)` and proposal `(logp_prop, logg_prop)` log-density evaluations.
///
/// Solves:
/// ```text
///   l^{(t+1)} = log( (1/N2) sum_j exp(l2_j) / (s1 exp(l2_j) + s2 exp(l^{(t)})) )
///             - log( (1/N1) sum_i    1      / (s1 exp(l1_i) + s2 exp(l^{(t)})) )
/// ```
/// strictly in log-space (overflow- and underflow-free for arbitrary log-ratio magnitudes).
// @method: robtt-bridge-iterate
pub fn meng_wong_iterate(
    logp_post: &[f64],
    logg_post: &[f64],
    logp_prop: &[f64],
    logg_prop: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<BridgeIterResult> {
    let n1 = logp_post.len();
    let n2 = logp_prop.len();
    if n1 == 0 || n2 == 0 || logg_post.len() != n1 || logg_prop.len() != n2 {
        return Err(BfError::InvalidInput(
            "Bridge sampling inputs must be non-empty with matching lengths.".into(),
        ));
    }
    if !tol.is_finite() || tol <= 0.0 || max_iter == 0 {
        return Err(BfError::InvalidInput(
            "Bridge sampling requires finite tol > 0 and max_iter >= 1.".into(),
        ));
    }

    let mut l1 = Vec::with_capacity(n1);
    for i in 0..n1 {
        let diff = logp_post[i] - logg_post[i];
        if !diff.is_finite() {
            return Err(BfError::Numerical(
                "Non-finite log-ratio encountered on posterior draws in bridge sampling.".into(),
            ));
        }
        l1.push(diff);
    }

    let mut l2 = Vec::with_capacity(n2);
    let mut n2_finite = 0usize;
    for j in 0..n2 {
        if !logg_prop[j].is_finite() {
            return Err(BfError::Numerical(
                "Non-finite proposal log-density encountered in bridge sampling.".into(),
            ));
        }
        let diff = if logp_prop[j].is_finite() {
            n2_finite += 1;
            logp_prop[j] - logg_prop[j]
        } else {
            // Target density is 0 outside domain -> contributes 0 to numerator sum
            f64::NEG_INFINITY
        };
        l2.push(diff);
    }
    if n2_finite == 0 {
        return Err(BfError::Numerical(
            "All proposal draws fell outside target support in bridge sampling.".into(),
        ));
    }

    // Initialize at median(l1) matching `bridgesampling`
    let mut l1_sorted = l1.clone();
    l1_sorted.sort_by(|a, b| a.total_cmp(b));
    let mut log_ml = if n1 % 2 == 1 {
        l1_sorted[n1 / 2]
    } else {
        0.5 * (l1_sorted[n1 / 2 - 1] + l1_sorted[n1 / 2])
    };

    let n1_f = n1 as f64;
    let n2_f = n2 as f64;
    let n_tot = n1_f + n2_f;
    let log_s1 = (n1_f / n_tot).ln();
    let log_s2 = (n2_f / n_tot).ln();
    let log_n1 = n1_f.ln();
    let log_n2 = n2_f.ln();

    let mut num_terms = vec![0.0; n2];
    let mut den_terms = vec![0.0; n1];

    let mut converged = false;
    let mut n_iter = 0usize;

    for iter in 1..=max_iter {
        n_iter = iter;
        for j in 0..n2 {
            let lj = l2[j];
            num_terms[j] = if lj.is_finite() {
                -logaddexp(log_s1, log_s2 + log_ml - lj)
            } else {
                f64::NEG_INFINITY
            };
        }
        for i in 0..n1 {
            den_terms[i] = -logaddexp(log_s1 + l1[i], log_s2 + log_ml);
        }

        let log_num = logsumexp(&num_terms) - log_n2;
        let log_den = logsumexp(&den_terms) - log_n1;
        let next_log_ml = log_num - log_den;
        if !next_log_ml.is_finite() {
            return Err(BfError::Numerical(
                "Bridge sampling iteration diverged to non-finite value.".into(),
            ));
        }
        let diff = (next_log_ml - log_ml).abs();
        log_ml = next_log_ml;
        if diff < tol {
            converged = true;
            break;
        }
    }

    Ok(BridgeIterResult {
        log_ml,
        n_iter,
        converged,
    })
}

/// Estimate integrated autocorrelation time `tau = 1 + 2 * sum rho_k` (spectral density at 0)
/// for a multi-chain sequence via Geyer's initial positive + monotone sequence.
fn geyer_iat_multichain(chains: &[&[f64]]) -> f64 {
    let m = chains.len();
    if m == 0 {
        return 1.0;
    }
    let min_len = chains.iter().map(|c| c.len()).min().unwrap_or(0);
    if min_len < 8 {
        return 1.0;
    }
    let n = min_len;
    let n_f = n as f64;
    let m_f = m as f64;

    let mut total_sum = 0.0;
    for c in chains {
        total_sum += c[..n].iter().sum::<f64>();
    }
    let grand_mean = total_sum / (m_f * n_f);

    let mut var_sum = 0.0;
    for c in chains {
        for &v in &c[..n] {
            let d = v - grand_mean;
            var_sum += d * d;
        }
    }
    let var = var_sum / (m_f * n_f);
    if !var.is_finite() || var <= 1e-30 {
        return 1.0;
    }

    let max_lag = (n / 2).min(200);
    let rho_at = |lag: usize| -> f64 {
        if lag == 0 {
            return 1.0;
        }
        let mut cov_sum = 0.0;
        for c in chains {
            let mut dot = 0.0;
            for i in 0..(n - lag) {
                dot += (c[i] - grand_mean) * (c[i + lag] - grand_mean);
            }
            cov_sum += dot / n_f;
        }
        (cov_sum / m_f) / var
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
        return 1.0;
    }
    for k in 1..p_hat.len() {
        if p_hat[k] > p_hat[k - 1] {
            p_hat[k] = p_hat[k - 1];
        }
    }
    (-1.0 + 2.0 * p_hat.iter().sum::<f64>()).max(1.0)
}

/// Frühwirth-Schnatter (2004) relative mean-squared error `RE^2` of the Meng–Wong
/// marginal likelihood estimator (matching `bridgesampling::error_measures`).
// @method: robtt-bridge-re2
pub fn compute_bridge_re2(
    l1: &[f64],
    chain_lens: &[usize],
    l2: &[f64],
    log_ml: f64,
) -> (f64, f64) {
    let n1 = l1.len();
    let n2 = l2.len();
    if n1 < 2 || n2 < 2 || !log_ml.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let n1_f = n1 as f64;
    let n2_f = n2 as f64;
    let n_tot = n1_f + n2_f;
    let log_s1 = (n1_f / n_tot).ln();
    let log_s2 = (n2_f / n_tot).ln();

    let f1: Vec<f64> = l1
        .iter()
        .map(|&li| (-logaddexp(log_s1 + li - log_ml, log_s2)).exp())
        .collect();
    let f2: Vec<f64> = l2
        .iter()
        .map(|&lj| {
            if lj.is_finite() {
                (-logaddexp(log_s1, log_s2 + log_ml - lj)).exp()
            } else {
                0.0
            }
        })
        .collect();

    let mean_f1 = f1.iter().sum::<f64>() / n1_f;
    let mean_f2 = f2.iter().sum::<f64>() / n2_f;
    if !(mean_f1 > 0.0 && mean_f2 > 0.0 && mean_f1.is_finite() && mean_f2.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    let var_f1 = f1.iter().map(|&v| (v - mean_f1).powi(2)).sum::<f64>() / (n1_f - 1.0);
    let var_f2 = f2.iter().map(|&v| (v - mean_f2).powi(2)).sum::<f64>() / (n2_f - 1.0);

    // Slice f1 back into chains for integrated autocorrelation time
    let mut chain_slices: Vec<&[f64]> = Vec::with_capacity(chain_lens.len());
    let mut offset = 0usize;
    for &cl in chain_lens {
        if offset + cl <= f1.len() && cl > 0 {
            chain_slices.push(&f1[offset..offset + cl]);
            offset += cl;
        }
    }
    let tau = if chain_slices.is_empty() {
        1.0
    } else {
        geyer_iat_multichain(&chain_slices)
    };

    let re2 = (var_f2 / (n2_f * mean_f2 * mean_f2)) + (tau * var_f1 / (n1_f * mean_f1 * mean_f1));
    let re2_clamped = re2.max(0.0);
    (re2_clamped, re2_clamped.sqrt())
}

/// Fit sample mean and Cholesky factor `L` (`Sigma = L L^T`) with minimal ridge safeguard.
fn fit_gaussian_proposal(samples: &[&[f64]], dim: usize) -> Result<(DVector<f64>, DMatrix<f64>)> {
    let n = samples.len();
    if n <= dim + 1 {
        return Err(BfError::InsufficientData(format!(
            "Need at least {} posterior draws for bridge proposal estimation (got {n}).",
            dim + 2
        )));
    }
    let n_f = n as f64;
    let mut mean = DVector::zeros(dim);
    for s in samples {
        for d in 0..dim {
            mean[d] += s[d];
        }
    }
    mean /= n_f;

    let mut cov = DMatrix::zeros(dim, dim);
    for s in samples {
        for i in 0..dim {
            let di = s[i] - mean[i];
            for j in i..dim {
                let dj = s[j] - mean[j];
                cov[(i, j)] += di * dj;
            }
        }
    }
    let denom = n_f - 1.0;
    for i in 0..dim {
        cov[(i, i)] /= denom;
        for j in (i + 1)..dim {
            let v = cov[(i, j)] / denom;
            cov[(i, j)] = v;
            cov[(j, i)] = v;
        }
    }

    if let Some(chol) = cov.clone().cholesky() {
        return Ok((mean, chol.l()));
    }

    // Minimal adaptive ridge if sample covariance is numerically semi-definite
    let avg_diag = (cov.trace() / (dim as f64)).max(1e-8);
    let mut jitter = 1e-10 * avg_diag;
    for _ in 0..12 {
        let mut reg = cov.clone();
        for d in 0..dim {
            reg[(d, d)] += jitter;
        }
        if let Some(chol) = reg.cholesky() {
            return Ok((mean, chol.l()));
        }
        jitter *= 10.0;
    }

    Err(BfError::Numerical(
        "Failed to compute Cholesky factorization of posterior covariance for bridge sampling."
            .into(),
    ))
}

/// Full unconstrained bridge sampling (`"normal"` or `"warp3"`) given multi-chain
/// unconstrained posterior draws `chains_u[chain][draw][param]` and target log-density `logp_fn`.
///
/// Splits every chain in half (first half fits proposal `(\hat{\mu}, L)`, second half
/// evaluates the Meng–Wong bridge alongside `N_2 = N_1` proposal draws), eliminating
/// in-sample upward bias identically to `bridgesampling::bridge_sampler`.
// @method: robtt-bridge-warp3
pub fn bridge_sample_unconstrained<F>(
    chains_u: &[Vec<Vec<f64>>],
    logp_fn: F,
    method: BridgeMethod,
    seed: u64,
    tol: f64,
    max_iter: usize,
) -> Result<BridgeResult>
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    if chains_u.is_empty() {
        return Err(BfError::InvalidInput("chains_u must not be empty.".into()));
    }
    let dim = chains_u[0]
        .first()
        .map(|v| v.len())
        .ok_or_else(|| BfError::InvalidInput("Chains must contain draws.".into()))?;
    if dim == 0 {
        return Err(BfError::InvalidInput("Parameter dimension must be >= 1.".into()));
    }

    let mut fit_samples: Vec<&[f64]> = Vec::new();
    let mut iter_samples: Vec<&[f64]> = Vec::new();
    let mut iter_chain_lens: Vec<usize> = Vec::with_capacity(chains_u.len());

    for chain in chains_u {
        let m = chain.len();
        if m < 4 {
            return Err(BfError::InsufficientData(
                "Each chain must have at least 4 draws for split bridge sampling.".into(),
            ));
        }
        let half = m / 2;
        for row in &chain[..half] {
            fit_samples.push(row.as_slice());
        }
        for row in &chain[half..] {
            iter_samples.push(row.as_slice());
        }
        iter_chain_lens.push(m - half);
    }

    let (mean, l_mat) = fit_gaussian_proposal(&fit_samples, dim)?;
    let log_det_l: f64 = (0..dim).map(|d| l_mat[(d, d)].ln()).sum();
    let norm_const_std = -(dim as f64) * LN_SQRT_2PI;

    let n1 = iter_samples.len();
    let n2 = n1;

    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x517c_c1b7_2722_0a95);
    let mut z_draws: Vec<DVector<f64>> = Vec::with_capacity(n2);
    for _ in 0..n2 {
        let mut z = DVector::zeros(dim);
        for d in 0..dim {
            z[d] = StandardNormal.sample(&mut rng);
        }
        z_draws.push(z);
    }

    let mut logp_post = Vec::with_capacity(n1);
    let mut logg_post = Vec::with_capacity(n1);
    let mut logp_prop = Vec::with_capacity(n2);
    let mut logg_prop = Vec::with_capacity(n2);

    match method {
        BridgeMethod::Normal => {
            let log_g_const = norm_const_std - log_det_l;
            let mut diff = DVector::zeros(dim);
            for &theta in &iter_samples {
                for d in 0..dim {
                    diff[d] = theta[d] - mean[d];
                }
                let z = l_mat
                    .solve_lower_triangular(&diff)
                    .ok_or_else(|| BfError::Numerical("Triangular solve failed.".into()))?;
                logp_post.push(logp_fn(theta));
                logg_post.push(log_g_const - 0.5 * z.norm_squared());
            }

            let mut theta_buf = vec![0.0; dim];
            for z in &z_draws {
                let offset = &l_mat * z;
                for d in 0..dim {
                    theta_buf[d] = mean[d] + offset[d];
                }
                logp_prop.push(logp_fn(&theta_buf));
                logg_prop.push(log_g_const - 0.5 * z.norm_squared());
            }
        }
        BridgeMethod::Warp3 => {
            // Warp-III symmetrized target:
            //   log q_tilde(z) = log|det L| - ln 2 + logaddexp(log q(mu + Lz), log q(mu - Lz))
            //   log g_tilde(z) = -D/2 ln(2*pi) - 0.5 * ||z||^2
            let mut diff = DVector::zeros(dim);
            let mut refl = vec![0.0; dim];
            for &theta in &iter_samples {
                for d in 0..dim {
                    diff[d] = theta[d] - mean[d];
                    refl[d] = 2.0 * mean[d] - theta[d];
                }
                let z = l_mat
                    .solve_lower_triangular(&diff)
                    .ok_or_else(|| BfError::Numerical("Triangular solve failed.".into()))?;
                let lp_pos = logp_fn(theta);
                let lp_neg = logp_fn(&refl);
                logp_post.push(log_det_l - LN_2 + logaddexp(lp_pos, lp_neg));
                logg_post.push(norm_const_std - 0.5 * z.norm_squared());
            }

            let mut theta_pos = vec![0.0; dim];
            let mut theta_neg = vec![0.0; dim];
            for z in &z_draws {
                let offset = &l_mat * z;
                for d in 0..dim {
                    theta_pos[d] = mean[d] + offset[d];
                    theta_neg[d] = mean[d] - offset[d];
                }
                let lp_pos = logp_fn(&theta_pos);
                let lp_neg = logp_fn(&theta_neg);
                logp_prop.push(log_det_l - LN_2 + logaddexp(lp_pos, lp_neg));
                logg_prop.push(norm_const_std - 0.5 * z.norm_squared());
            }
        }
    }

    let iter_res = meng_wong_iterate(&logp_post, &logg_post, &logp_prop, &logg_prop, tol, max_iter)?;

    let l1: Vec<f64> = logp_post
        .iter()
        .zip(logg_post.iter())
        .map(|(&p, &g)| p - g)
        .collect();
    let l2: Vec<f64> = logp_prop
        .iter()
        .zip(logg_prop.iter())
        .map(|(&p, &g)| if p.is_finite() { p - g } else { f64::NEG_INFINITY })
        .collect();
    let (re2, cv) = compute_bridge_re2(&l1, &iter_chain_lens, &l2, iter_res.log_ml);

    Ok(BridgeResult {
        log_ml: iter_res.log_ml,
        re2,
        cv,
        n_iter: iter_res.n_iter,
        converged: iter_res.converged,
        method,
    })
}
