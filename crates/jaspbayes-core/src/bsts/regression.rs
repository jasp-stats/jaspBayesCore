//! Static regression with exact `BoomSpikeSlab::SpikeSlabPrior` Zellner / diagonal-shrunk
//! slab prior and collapsed Stochastic Search Variable Selection (SSVS) Gibbs sampling.
//!
//! Prior hierarchy (matching `BoomSpikeSlab::SpikeSlabPrior` + `bsts:::.SetDefaultPrior`):
//! ```text
//! gamma_j              ~ind Bernoulli(pi_j),   j = 1, ..., K
//! 1 / sigma_obs^2      ~ TruncGamma(nu_0 / 2, SS_0 / 2;  1 / sigma_obs^2 >= 1 / sigma_max^2)
//! beta_gamma | gamma, sigma_obs^2 ~ N(b_gamma, sigma_obs^2 * (Omega^{-1})_{gamma,gamma}^{-1})
//! ```
//! where:
//! ```text
//! Omega^{-1} = kappa * ((1 - w) * (X^T X / T) + w * diag(X^T X / T)),
//! SS_0       = nu_0 * (1 - expected_r2) * sdy^2.
//! ```

use nalgebra::{Cholesky, DMatrix, DVector};
use rand::seq::SliceRandom;
use rand::Rng;
use statrs::function::gamma::ln_gamma;

use crate::bsts::distributions::{
    log_upper_inc_gamma_ratio, randn, sample_sd_from_chisq_posterior,
};
use crate::error::{BfError, Result};

const LN_2PI: f64 = 1.8378770664093453;

/// User-facing specification of `BoomSpikeSlab::SpikeSlabPrior` for static BSTS regression.
#[derive(Debug, Clone)]
pub struct SpikeSlabPriorSpec {
    pub expected_model_size: f64,
    pub expected_r2: f64,
    pub prior_df: f64,
    pub prior_information_weight: f64,
    pub diagonal_shrinkage: f64,
    pub sigma_upper_limit: Option<f64>,
    pub prior_inclusion_probabilities: Option<Vec<f64>>,
    pub prior_mean: Option<Vec<f64>>,
    pub max_flips: Option<usize>,
}

impl Default for SpikeSlabPriorSpec {
    fn default() -> Self {
        Self {
            expected_model_size: 1.0,
            expected_r2: 0.5,
            prior_df: 0.01,
            prior_information_weight: 0.01,
            diagonal_shrinkage: 0.5,
            sigma_upper_limit: None, // resolved to 1.2 * sdy by default in bsts
            prior_inclusion_probabilities: None,
            prior_mean: None,
            max_flips: None,
        }
    }
}

/// Precomputed static spike-and-slab prior and observed-row Gram matrix.
#[derive(Debug, Clone)]
pub struct CompiledSpikeSlabPrior {
    pub k: usize,
    pub n_total: usize,
    pub n_obs: usize,
    pub prior_inclusion_probs: Vec<f64>,
    pub prior_mean: DVector<f64>,
    pub prior_df: f64,
    pub prior_ss: f64,
    pub sigma_upper_limit: f64,
    /// Full prior precision matrix `Omega^{-1}` (`K x K`, symmetric PSD).
    pub omega_inv: DMatrix<f64>,
    /// Observed-row Gram matrix `X_obs^T X_obs` (`K x K`, symmetric PSD).
    pub xtx_obs: DMatrix<f64>,
    /// Observed design rows (`n_obs x K`) for computing `X_obs^T y^*`.
    pub x_obs: DMatrix<f64>,
    /// Indices of observed (non-missing) time points.
    pub obs_indices: Vec<usize>,
    /// Maximum number of inclusion indicators flipped per Gibbs sweep (`None` = all `K`).
    pub max_flips: Option<usize>,
}

/// Exact output of collapsed Zellner spike-and-slab marginal likelihood evaluation.
#[derive(Debug, Clone)]
pub struct SpikeSlabMarginalOutput {
    /// Exact log marginal likelihood `ln p(y | gamma)` (integrating out `beta_gamma` and `sigma^2`).
    pub log_marginal_likelihood: f64,
    /// Exact posterior mean `beta_hat_gamma` (length `|gamma|`).
    pub post_mean: Vec<f64>,
    /// Exact posterior sum of squares `SS_gamma`.
    pub post_ss: f64,
    /// Exact `ln |P_gamma|` (`0.0` when `gamma` is empty).
    pub log_det_prior_prec: f64,
    /// Exact `ln |V_gamma^{-1}|` (`0.0` when `gamma` is empty).
    pub log_det_post_prec: f64,
}

/// Build `BoomSpikeSlab::SpikeSlabPrior` matrices matching `bsts:::.SetDefaultPrior`.
///
/// `x_flat` is row-major `T * K`, `observed` has length `T`, and `sdy > 0` is the
/// sample SD of observed responses.
// @method: bsts-spike-slab-prior
pub fn build_spike_slab_prior(
    x_flat: &[f64],
    n_total: usize,
    k: usize,
    observed: &[bool],
    sdy: f64,
    spec: &SpikeSlabPriorSpec,
) -> Result<CompiledSpikeSlabPrior> {
    if k == 0 || n_total == 0 {
        return Err(BfError::InvalidInput(
            "Static regression requires n_total >= 1 and k >= 1".into(),
        ));
    }
    if x_flat.len() != n_total * k {
        return Err(BfError::InvalidInput(format!(
            "x_static length {} does not match n_total * k ({} * {})",
            x_flat.len(),
            n_total,
            k
        )));
    }
    if observed.len() != n_total {
        return Err(BfError::InvalidInput(
            "observed mask length does not match n_total".into(),
        ));
    }
    if x_flat.iter().any(|v| !v.is_finite()) {
        return Err(BfError::InvalidInput(
            "Static regression predictors contain missing or non-finite values".into(),
        ));
    }
    if !(0.0..1.0).contains(&spec.expected_r2) {
        return Err(BfError::InvalidInput(
            "expected_r2 must lie strictly in (0, 1)".into(),
        ));
    }
    if !spec.prior_df.is_finite() || spec.prior_df <= 0.0 {
        return Err(BfError::InvalidInput("prior_df must be > 0".into()));
    }
    if !spec.prior_information_weight.is_finite() || spec.prior_information_weight <= 0.0 {
        return Err(BfError::InvalidInput(
            "prior_information_weight must be > 0".into(),
        ));
    }
    if !(0.0..=1.0).contains(&spec.diagonal_shrinkage) {
        return Err(BfError::InvalidInput(
            "diagonal_shrinkage must lie in [0, 1]".into(),
        ));
    }
    if !sdy.is_finite() || sdy <= 0.0 {
        return Err(BfError::InvalidInput("sdy must be finite and > 0".into()));
    }

    let x_full = DMatrix::from_row_slice(n_total, k, x_flat);
    let obs_indices: Vec<usize> = observed
        .iter()
        .enumerate()
        .filter_map(|(t, &is_obs)| is_obs.then_some(t))
        .collect();
    let n_obs = obs_indices.len();
    if n_obs == 0 {
        return Err(BfError::InsufficientData(
            "No finite response observations available for regression".into(),
        ));
    }

    let mut x_obs = DMatrix::<f64>::zeros(n_obs, k);
    for (row_idx, &t) in obs_indices.iter().enumerate() {
        for j in 0..k {
            x_obs[(row_idx, j)] = x_full[(t, j)];
        }
    }

    // Prior inclusion probabilities: default expected_model_size / K (clamped to 1.0),
    // and force identically zero columns to 0.0 (exact match to bsts::bsts).
    let mut pis = match &spec.prior_inclusion_probabilities {
        Some(v) => {
            if v.len() != k {
                return Err(BfError::InvalidInput(format!(
                    "prior_inclusion_probabilities length {} != k ({})",
                    v.len(),
                    k
                )));
            }
            if v.iter().any(|p| !p.is_finite() || *p < 0.0 || *p > 1.0) {
                return Err(BfError::InvalidInput(
                    "prior_inclusion_probabilities must lie in [0, 1]".into(),
                ));
            }
            v.clone()
        }
        None => {
            if !spec.expected_model_size.is_finite() || spec.expected_model_size <= 0.0 {
                return Err(BfError::InvalidInput(
                    "expected_model_size must be finite and > 0".into(),
                ));
            }
            let p_default = (spec.expected_model_size / (k as f64)).min(1.0);
            vec![p_default; k]
        }
    };

    for j in 0..k {
        let all_zero_full = (0..n_total).all(|t| x_full[(t, j)] == 0.0);
        let all_zero_obs = (0..n_obs).all(|r| x_obs[(r, j)] == 0.0);
        if all_zero_full || all_zero_obs {
            pis[j] = 0.0;
        }
    }

    let prior_mean = match &spec.prior_mean {
        Some(v) => {
            if v.len() != k {
                return Err(BfError::InvalidInput(format!(
                    "prior_mean length {} != k ({})",
                    v.len(),
                    k
                )));
            }
            DVector::from_vec(v.clone())
        }
        None => DVector::zeros(k), // bsts:::.SetDefaultPrior uses optional.coefficient.estimate = 0
    };

    // Omega^{-1} = kappa * ((1 - w) * (X^T X / T) + w * diag(X^T X / T))
    let xtx_scaled = (x_full.transpose() * &x_full) / (n_total as f64);
    let w = spec.diagonal_shrinkage;
    let kappa = spec.prior_information_weight;
    let mut omega_inv = &xtx_scaled * (1.0 - w);
    for j in 0..k {
        omega_inv[(j, j)] += w * xtx_scaled[(j, j)];
    }
    omega_inv *= kappa;

    // Symmetrize omega_inv cleanly
    for i in 0..k {
        for j in (i + 1)..k {
            let avg = 0.5 * (omega_inv[(i, j)] + omega_inv[(j, i)]);
            omega_inv[(i, j)] = avg;
            omega_inv[(j, i)] = avg;
        }
    }

    let mut xtx_obs = x_obs.transpose() * &x_obs;
    for i in 0..k {
        for j in (i + 1)..k {
            let avg = 0.5 * (xtx_obs[(i, j)] + xtx_obs[(j, i)]);
            xtx_obs[(i, j)] = avg;
            xtx_obs[(j, i)] = avg;
        }
    }

    let prior_ss = spec.prior_df * (1.0 - spec.expected_r2) * sdy * sdy;
    let sigma_upper_limit = match spec.sigma_upper_limit {
        Some(lim) if lim > 0.0 => lim,
        Some(_) => f64::INFINITY, // Boom interprets non-positive sigma.upper.limit as Inf
        None => 1.2 * sdy,        // bsts:::.SetDefaultPrior default
    };

    Ok(CompiledSpikeSlabPrior {
        k,
        n_total,
        n_obs,
        prior_inclusion_probs: pis,
        prior_mean,
        prior_df: spec.prior_df,
        prior_ss,
        sigma_upper_limit,
        omega_inv,
        xtx_obs,
        x_obs,
        obs_indices,
        max_flips: spec.max_flips,
    })
}

/// Extract principal submatrix `M[active, active]`.
fn submatrix(mat: &DMatrix<f64>, active: &[usize]) -> DMatrix<f64> {
    let q = active.len();
    let mut out = DMatrix::<f64>::zeros(q, q);
    for (ii, &i) in active.iter().enumerate() {
        for (jj, &j) in active.iter().enumerate() {
            out[(ii, jj)] = mat[(i, j)];
        }
    }
    out
}

/// Attempt Cholesky factorization, adding minimal diagonal ridge only if strictly singular.
fn cholesky_spd(mat: &DMatrix<f64>) -> Result<Cholesky<f64, nalgebra::Dyn>> {
    if let Some(ch) = Cholesky::new(mat.clone()) {
        return Ok(ch);
    }
    let q = mat.nrows();
    let scale = (mat.trace().abs() / (q.max(1) as f64)).max(1.0);
    for exp in [-12, -10, -8, -6] {
        let mut reg = mat.clone();
        let eps = scale * 10.0_f64.powi(exp);
        for i in 0..q {
            reg[(i, i)] += eps;
        }
        if let Some(ch) = Cholesky::new(reg) {
            return Ok(ch);
        }
    }
    Err(BfError::Numerical(
        "Spike-and-slab precision matrix is not positive definite".into(),
    ))
}

#[inline]
fn cholesky_log_det(chol: &Cholesky<f64, nalgebra::Dyn>) -> f64 {
    let l = chol.l();
    2.0 * (0..l.nrows()).map(|i| l[(i, i)].ln()).sum::<f64>()
}

/// Exact collapsed Normal-Inverse-Gamma (with optional upper truncation on `sigma`)
/// log marginal likelihood `ln p(y | gamma)` for active predictor subset `active`.
///
/// Integrates out both `beta_gamma` and `sigma_obs^2` analytically:
/// ```text
/// ln p(y | gamma) = -(n/2) ln(2*pi) + (nu_0/2) ln(SS_0/2) - ln Gamma(nu_0/2)
///                 + ln Gamma((nu_0 + n)/2)
///                 + 0.5 ln |P_gamma| - 0.5 ln |V_gamma^{-1}|
///                 - ((nu_0 + n)/2) ln(SS_gamma / 2)
///                 + ln Q((nu_0 + n)/2, tau_min * SS_gamma / 2)
///                 - ln Q(nu_0 / 2,     tau_min * SS_0 / 2)
/// ```
/// where `tau_min = 1 / sigma_max^2` (and `0` when `sigma_max = +inf`).
// @method: bsts-spike-slab-marginal
pub fn spike_slab_log_marginal(
    prior: &CompiledSpikeSlabPrior,
    y_obs: &[f64],
    active: &[usize],
) -> Result<SpikeSlabMarginalOutput> {
    if y_obs.len() != prior.n_obs {
        return Err(BfError::InvalidInput(format!(
            "y_obs length {} != prior.n_obs {}",
            y_obs.len(),
            prior.n_obs
        )));
    }
    let y_vec = DVector::from_column_slice(y_obs);
    let yty = y_vec.dot(&y_vec);
    let xty = prior.x_obs.transpose() * &y_vec;
    eval_subset_marginal(prior, &xty, yty, active)
}

/// Internal evaluator given precomputed `xty = X_obs^T y^*` and `yty = y^{*T} y^*`.
fn eval_subset_marginal(
    prior: &CompiledSpikeSlabPrior,
    xty: &DVector<f64>,
    yty: f64,
    active: &[usize],
) -> Result<SpikeSlabMarginalOutput> {
    let n = prior.n_obs as f64;
    let nu0 = prior.prior_df;
    let ss0 = prior.prior_ss;
    let half_nu0 = 0.5 * nu0;
    let half_nun = 0.5 * (nu0 + n);

    let tau_min = if prior.sigma_upper_limit.is_finite() && prior.sigma_upper_limit > 0.0 {
        1.0 / (prior.sigma_upper_limit * prior.sigma_upper_limit)
    } else {
        0.0
    };

    let mut log_const = -0.5 * n * LN_2PI + half_nu0 * (0.5 * ss0).ln() - ln_gamma(half_nu0)
        + ln_gamma(half_nun);
    if tau_min > 0.0 {
        log_const -= log_upper_inc_gamma_ratio(half_nu0, 0.5 * tau_min * ss0);
    }

    if active.is_empty() {
        let ss_g = (ss0 + yty).max(1e-300);
        let mut lm = log_const - half_nun * (0.5 * ss_g).ln();
        if tau_min > 0.0 {
            lm += log_upper_inc_gamma_ratio(half_nun, 0.5 * tau_min * ss_g);
        }
        return Ok(SpikeSlabMarginalOutput {
            log_marginal_likelihood: lm,
            post_mean: Vec::new(),
            post_ss: ss_g,
            log_det_prior_prec: 0.0,
            log_det_post_prec: 0.0,
        });
    }

    let p_g = submatrix(&prior.omega_inv, active);
    let xtx_g = submatrix(&prior.xtx_obs, active);
    let v_inv = &xtx_g + &p_g;

    let chol_p = cholesky_spd(&p_g)?;
    let chol_v = cholesky_spd(&v_inv)?;

    let log_det_p = cholesky_log_det(&chol_p);
    let log_det_v = cholesky_log_det(&chol_v);

    let q = active.len();
    let mut b_g = DVector::<f64>::zeros(q);
    let mut xty_g = DVector::<f64>::zeros(q);
    for (ii, &j) in active.iter().enumerate() {
        b_g[ii] = prior.prior_mean[j];
        xty_g[ii] = xty[j];
    }

    let pb_g = &p_g * &b_g;
    let rhs = &xty_g + &pb_g;
    let beta_hat = chol_v.solve(&rhs);

    let quad_prior = b_g.dot(&pb_g);
    let quad_post = rhs.dot(&beta_hat);
    let ss_g = (ss0 + yty + quad_prior - quad_post).max(1e-300);

    let mut lm = log_const + 0.5 * (log_det_p - log_det_v) - half_nun * (0.5 * ss_g).ln();
    if tau_min > 0.0 {
        lm += log_upper_inc_gamma_ratio(half_nun, 0.5 * tau_min * ss_g);
    }

    Ok(SpikeSlabMarginalOutput {
        log_marginal_likelihood: lm,
        post_mean: beta_hat.as_slice().to_vec(),
        post_ss: ss_g,
        log_det_prior_prec: log_det_p,
        log_det_post_prec: log_det_v,
    })
}

/// One full collapsed SSVS Gibbs sweep for static regression `(gamma, sigma_obs, beta)`
/// given residualized response `y_star` (values at observed indices `prior.obs_indices`).
///
/// 1. Shuffles variable indices and performs single-variable collapsed inclusion/exclusion
///    updates (`gamma_j | gamma_{-j}, y^*`) using exact marginal log-odds.
/// 2. Draws `sigma_obs` from exact conjugate truncated Inverse-Gamma given `gamma`.
/// 3. Draws `beta_gamma | y^*, gamma, sigma_obs ~ N(beta_hat_gamma, sigma_obs^2 V_gamma)`.
// @method: bsts-spike-slab-gibbs
pub fn sample_spike_slab_step<R: Rng + ?Sized>(
    prior: &CompiledSpikeSlabPrior,
    y_star_obs: &[f64],
    gamma: &mut [bool],
    beta: &mut [f64],
    rng: &mut R,
) -> Result<f64> {
    let k = prior.k;
    let y_vec = DVector::from_column_slice(y_star_obs);
    let yty = y_vec.dot(&y_vec);
    let xty = prior.x_obs.transpose() * &y_vec;

    // Enforce deterministic boundary probabilities (0 or 1)
    for j in 0..k {
        let pj = prior.prior_inclusion_probs[j];
        if pj <= 0.0 {
            gamma[j] = false;
        } else if pj >= 1.0 {
            gamma[j] = true;
        }
    }

    // Collect stochastic indices (0 < pi_j < 1) and shuffle for random-scan Gibbs
    let mut sweep_order: Vec<usize> = (0..k)
        .filter(|&j| {
            let p = prior.prior_inclusion_probs[j];
            p > 0.0 && p < 1.0
        })
        .collect();
    sweep_order.shuffle(rng);
    if let Some(max_f) = prior.max_flips {
        sweep_order.truncate(max_f);
    }

    let mut active: Vec<usize> = (0..k).filter(|&j| gamma[j]).collect();
    let mut cur_eval = eval_subset_marginal(prior, &xty, yty, &active)?;

    for j in sweep_order {
        let pj = prior.prior_inclusion_probs[j];
        let log_prior_odds = (pj / (1.0 - pj)).ln();

        // Build toggled active set
        let was_in = gamma[j];
        let mut alt_active = Vec::with_capacity(if was_in { active.len() - 1 } else { active.len() + 1 });
        if was_in {
            for &idx in &active {
                if idx != j {
                    alt_active.push(idx);
                }
            }
        } else {
            let mut inserted = false;
            for &idx in &active {
                if !inserted && j < idx {
                    alt_active.push(j);
                    inserted = true;
                }
                alt_active.push(idx);
            }
            if !inserted {
                alt_active.push(j);
            }
        }

        let alt_eval = eval_subset_marginal(prior, &xty, yty, &alt_active)?;

        // log_odds for gamma_j = 1 vs 0
        let (lm_in, lm_out) = if was_in {
            (
                cur_eval.log_marginal_likelihood,
                alt_eval.log_marginal_likelihood,
            )
        } else {
            (
                alt_eval.log_marginal_likelihood,
                cur_eval.log_marginal_likelihood,
            )
        };
        let log_odds = log_prior_odds + (lm_in - lm_out);
        let prob_in = if log_odds >= 0.0 {
            1.0 / (1.0 + (-log_odds).exp())
        } else {
            let e = log_odds.exp();
            e / (1.0 + e)
        };

        let choose_in = rng.gen::<f64>() < prob_in;
        if choose_in != was_in {
            gamma[j] = choose_in;
            active = alt_active;
            cur_eval = alt_eval;
        }
    }

    // Draw sigma_obs | y^*, gamma from exact truncated Inverse-Gamma
    let sigma_obs = sample_sd_from_chisq_posterior(
        prior.prior_df,
        prior.prior_ss,
        prior.sigma_upper_limit,
        prior.n_obs,
        cur_eval.post_ss - prior.prior_ss, // sample_sd_from_chisq_posterior adds prior_ss back
        rng,
    );

    // Draw beta_gamma | y^*, gamma, sigma_obs ~ N(beta_hat, sigma_obs^2 V_gamma)
    for b in beta.iter_mut() {
        *b = 0.0;
    }
    if !active.is_empty() {
        let q = active.len();
        let p_g = submatrix(&prior.omega_inv, &active);
        let xtx_g = submatrix(&prior.xtx_obs, &active);
        let v_inv = &xtx_g + &p_g;
        let chol_v = cholesky_spd(&v_inv)?;
        let l_mat = chol_v.l(); // V_gamma^{-1} = L L^T => L^{-T} z ~ N(0, V_gamma)

        let mut z = DVector::<f64>::zeros(q);
        for i in 0..q {
            z[i] = sigma_obs * randn(rng);
        }
        // Solve L^T delta = z
        let delta = l_mat.transpose().solve_upper_triangular(&z).ok_or_else(|| {
            BfError::Numerical("Triangular solve failed during spike-and-slab beta draw".into())
        })?;
        for (ii, &j) in active.iter().enumerate() {
            beta[j] = cur_eval.post_mean[ii] + delta[ii];
        }
    }

    Ok(sigma_obs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_spike_slab_gibbs_matches_exact_enumeration() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let n = 40;
        let k = 4;
        let mut x_flat = vec![0.0; n * k];
        let mut y = vec![0.0; n];
        for t in 0..n {
            let x1 = randn(&mut rng);
            let x2 = 0.7 * x1 + 0.7 * randn(&mut rng);
            let x3 = randn(&mut rng);
            x_flat[t * k] = 1.0;
            x_flat[t * k + 1] = x1;
            x_flat[t * k + 2] = x2;
            x_flat[t * k + 3] = x3;
            y[t] = 2.0 + 1.5 * x1 - 0.8 * x3 + randn(&mut rng);
        }
        let mean_y = y.iter().sum::<f64>() / (n as f64);
        let sdy = (y.iter().map(|v| (v - mean_y).powi(2)).sum::<f64>() / ((n - 1) as f64)).sqrt();
        let observed = vec![true; n];
        let spec = SpikeSlabPriorSpec {
            expected_model_size: 2.0,
            sigma_upper_limit: Some(f64::INFINITY),
            ..Default::default()
        };
        let prior = build_spike_slab_prior(&x_flat, n, k, &observed, sdy, &spec).unwrap();

        // Exact 2^4 = 16 enumeration
        let mut log_post = vec![0.0; 16];
        let mut post_means = vec![vec![0.0; k]; 16];
        for mask in 0..16usize {
            let mut active = Vec::new();
            let mut lp = 0.0;
            for j in 0..k {
                let pj = prior.prior_inclusion_probs[j];
                if (mask & (1 << j)) != 0 {
                    active.push(j);
                    lp += pj.ln();
                } else {
                    lp += (1.0 - pj).ln();
                }
            }
            let ev = spike_slab_log_marginal(&prior, &y, &active).unwrap();
            log_post[mask] = lp + ev.log_marginal_likelihood;
            for (ii, &j) in active.iter().enumerate() {
                post_means[mask][j] = ev.post_mean[ii];
            }
        }
        let max_lp = log_post.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = log_post.iter().map(|v| (v - max_lp).exp()).collect();
        let wsum: f64 = weights.iter().sum();
        let exact_pip: Vec<f64> = (0..k)
            .map(|j| {
                weights
                    .iter()
                    .enumerate()
                    .filter(|&(m, _)| (m & (1 << j)) != 0)
                    .map(|(_, &w)| w)
                    .sum::<f64>()
                    / wsum
            })
            .collect();
        let exact_mean: Vec<f64> = (0..k)
            .map(|j| {
                weights
                    .iter()
                    .enumerate()
                    .map(|(m, &w)| w * post_means[m][j])
                    .sum::<f64>()
                    / wsum
            })
            .collect();

        // Collapsed Gibbs sampler
        let mut gamma = vec![false; k];
        let mut beta = vec![0.0; k];
        let n_burn = 1000;
        let n_keep = 8000;
        let mut pip_cnt = vec![0.0; k];
        let mut beta_sum = vec![0.0; k];
        for it in 0..(n_burn + n_keep) {
            sample_spike_slab_step(&prior, &y, &mut gamma, &mut beta, &mut rng).unwrap();
            if it >= n_burn {
                for j in 0..k {
                    if gamma[j] {
                        pip_cnt[j] += 1.0;
                    }
                    beta_sum[j] += beta[j];
                }
            }
        }
        for j in 0..k {
            let g_pip = pip_cnt[j] / (n_keep as f64);
            let g_mean = beta_sum[j] / (n_keep as f64);
            assert!(
                (g_pip - exact_pip[j]).abs() < 0.03,
                "col {j}: gibbs pip={g_pip} vs exact={}",
                exact_pip[j]
            );
            assert!(
                (g_mean - exact_mean[j]).abs() < 0.05,
                "col {j}: gibbs mean={g_mean} vs exact={}",
                exact_mean[j]
            );
        }
    }
}
