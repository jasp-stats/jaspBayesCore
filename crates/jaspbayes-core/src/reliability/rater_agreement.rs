//! Bayesian Rater Agreement (Dirichlet-Multinomial posterior for Cohen's, weighted, and Fleiss' kappa).
//!
//! Matches `jaspReliabilityNg/R/rater_agreement_bayesian.R` (and `jaspReliability::raterAgreementBayesian`):
//! - Joint rating contingency counts `n_{ij}` on a `K x K` table with symmetric `Dirichlet(alpha_0)` prior.
//! - Exact log-space stabilized Dirichlet sampling (immune to `f64` Gamma underflow for `alpha_0 = 0.001` or smaller).
//! - Unweighted, linear-weighted, and quadratic-weighted agreement schemes (supporting arbitrary ordinal
//!   category positions and total level counts `L >= K`).
//! - Both Cohen (rater-specific marginals) and pooled/Fleiss/Scott (average marginals) chance agreement.
//! - Exact closed-form Dirichlet posterior moments (`E[P_o]`, `Var(P_o)`, `E[P_e]`) for independent verification.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Gamma};
use serde::{Deserialize, Serialize};

use crate::error::{BfError, Result};
use crate::posterior::{summarize_draws, PosteriorDrawSummary};

use super::sample_open_unit_uniform;

/// Agreement weighting scheme across `K` categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RaterWeightScheme {
    /// Identity matrix `W = I_K`.
    Unweighted,
    /// Linear ordinal weights `W_{ij} = 1 - |c_i - c_j| / (L - 1)`.
    Linear,
    /// Quadratic ordinal weights `W_{ij} = 1 - (c_i - c_j)^2 / (L - 1)^2`.
    Quadratic,
}

/// Chance-agreement marginalization scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RaterChanceScheme {
    /// Cohen's kappa: `p_e = sum_{i,j} W_{ij} r_i c_j`.
    Cohen,
    /// Fleiss' kappa / Scott's pi (for 2 raters): `p_e = sum_{i,j} W_{ij} m_i m_j`, `m_i = (r_i + c_i) / 2`.
    Pooled,
}

/// Configuration for Bayesian rater agreement sampling on a single `K x K` rater-pair table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaterAgreementConfig {
    /// Row-major `K x K` contingency counts (`counts[i * k + j]`).
    pub counts: Vec<f64>,
    /// Number of observed categories `K >= 2`.
    pub k: usize,
    /// Optional numeric ordinal positions of the `K` observed categories (defaults to `0, 1, ..., K-1`).
    pub category_positions: Option<Vec<f64>>,
    /// Total number of ordinal scale levels `L >= 2` (defaults to `K`).
    pub n_levels: Option<usize>,
    /// Weighting scheme (`Unweighted`, `Linear`, `Quadratic`).
    pub weight_scheme: RaterWeightScheme,
    /// Chance agreement scheme (`Cohen` or `Pooled`).
    pub chance_scheme: RaterChanceScheme,
    /// Symmetric Dirichlet prior concentration `alpha_0 >= 0` added to every cell (default `0.001`).
    pub prior_concentration: f64,
    /// Number of posterior Dirichlet draws (default `5000`).
    pub samples: usize,
    /// Credible interval level in `(0, 1)` (default `0.95`).
    pub ci_level: f64,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

/// Exact closed-form Dirichlet posterior moments of observed and chance agreement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaterAgreementExactMoments {
    pub total_concentration: f64,
    pub observed_mean: f64,
    pub observed_var: f64,
    pub chance_mean: f64,
}

/// Posterior draws and summaries for Bayesian rater agreement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaterAgreementResult {
    pub kappa_draws: Vec<f64>,
    pub observed_draws: Vec<f64>,
    pub chance_draws: Vec<f64>,
    pub kappa_summary: PosteriorDrawSummary,
    pub observed_summary: PosteriorDrawSummary,
    pub chance_summary: PosteriorDrawSummary,
    pub n_dropped: usize,
    pub exact_moments: RaterAgreementExactMoments,
}

/// Build the `K x K` row-major weight matrix for the specified weight scheme.
pub fn build_weight_matrix(
    k: usize,
    category_positions: Option<&[f64]>,
    n_levels: Option<usize>,
    weight_scheme: RaterWeightScheme,
) -> Result<Vec<f64>> {
    if k < 2 {
        return Err(BfError::InvalidInput(
            "Rater agreement requires at least 2 categories".into(),
        ));
    }
    let mut w = vec![0.0; k * k];
    match weight_scheme {
        RaterWeightScheme::Unweighted => {
            for i in 0..k {
                w[i * k + i] = 1.0;
            }
        }
        RaterWeightScheme::Linear | RaterWeightScheme::Quadratic => {
            let l = n_levels.unwrap_or(k);
            if l < 2 {
                return Err(BfError::InvalidInput(format!(
                    "n_levels must be >= 2 for weighted kappa (got {l})"
                )));
            }
            let pos: Vec<f64> = match category_positions {
                Some(p) => {
                    if p.len() != k {
                        return Err(BfError::InvalidInput(format!(
                            "category_positions length {} does not match k = {k}",
                            p.len()
                        )));
                    }
                    if p.iter().any(|v| !v.is_finite()) {
                        return Err(BfError::InvalidInput(
                            "category_positions must be finite".into(),
                        ));
                    }
                    p.to_vec()
                }
                None => (0..k).map(|i| i as f64).collect(),
            };
            let denom = (l - 1) as f64;
            let p_exp = if matches!(weight_scheme, RaterWeightScheme::Quadratic) {
                2.0
            } else {
                1.0
            };
            let denom_pow = denom.powf(p_exp);
            for i in 0..k {
                for j in 0..k {
                    let diff = (pos[i] - pos[j]).abs();
                    w[i * k + j] = 1.0 - diff.powf(p_exp) / denom_pow;
                }
            }
        }
    }
    Ok(w)
}

fn validate_rater_config(cfg: &RaterAgreementConfig) -> Result<(Vec<f64>, Vec<f64>)> {
    let k = cfg.k;
    if k < 2 {
        return Err(BfError::InvalidInput(
            "Rater agreement requires at least 2 observed categories".into(),
        ));
    }
    if cfg.counts.len() != k * k {
        return Err(BfError::InvalidInput(format!(
            "counts length {} does not match k * k = {}",
            cfg.counts.len(),
            k * k
        )));
    }
    if !cfg.prior_concentration.is_finite() || cfg.prior_concentration < 0.0 {
        return Err(BfError::InvalidInput(format!(
            "prior_concentration must be finite and >= 0 (got {})",
            cfg.prior_concentration
        )));
    }
    if cfg.samples == 0 {
        return Err(BfError::InvalidInput("samples must be >= 1".into()));
    }
    let mut alphas = Vec::with_capacity(k * k);
    let mut total_alpha = 0.0;
    for &c in &cfg.counts {
        if !c.is_finite() || c < 0.0 {
            return Err(BfError::InvalidInput(format!(
                "Contingency table counts must be finite and >= 0 (got {c})"
            )));
        }
        let a = c + cfg.prior_concentration;
        alphas.push(a);
        total_alpha += a;
    }
    if total_alpha <= 0.0 {
        return Err(BfError::InsufficientData(
            "Total posterior Dirichlet concentration must be strictly positive".into(),
        ));
    }
    let weights = build_weight_matrix(
        k,
        cfg.category_positions.as_deref(),
        cfg.n_levels,
        cfg.weight_scheme,
    )?;
    Ok((alphas, weights))
}

/// Exact closed-form posterior moments of observed agreement `P_o` and chance agreement `P_e`
/// under `p ~ Dirichlet(n_{ij} + alpha_0)`.
///
/// With `S = sum_{i,j} alpha_{ij}`, `R_i = sum_j alpha_{ij}`, `C_j = sum_i alpha_{ij}`,
/// `M_i = (R_i + C_i) / 2`:
/// - `E[P_o] = (1 / S) * sum_{i,j} W_{ij} alpha_{ij}`
/// - `Var(P_o) = ((1 / S) * sum_{i,j} W_{ij}^2 alpha_{ij} - E[P_o]^2) / (S + 1)`
/// - `E[P_{e,Cohen}] = (1 / (S (S + 1))) * sum_{i,j} W_{ij} (R_i C_j + alpha_{ij})`
/// - `E[P_{e,Pooled}] = (1 / (S (S + 1))) * sum_{i,j} W_{ij} (M_i M_j + (delta_{ij}(R_i + C_i) + alpha_{ij} + alpha_{ji}) / 4)`.
// @method: rel-rater-exact-moments
pub fn rater_agreement_exact_moments(
    cfg: &RaterAgreementConfig,
) -> Result<RaterAgreementExactMoments> {
    let (alphas, weights) = validate_rater_config(cfg)?;
    let k = cfg.k;
    let s: f64 = alphas.iter().sum();

    let mut row_sums = vec![0.0; k];
    let mut col_sums = vec![0.0; k];
    let mut obs_num = 0.0;
    let mut obs_sq_num = 0.0;
    for i in 0..k {
        for j in 0..k {
            let a = alphas[i * k + j];
            let w = weights[i * k + j];
            row_sums[i] += a;
            col_sums[j] += a;
            obs_num += w * a;
            obs_sq_num += w * w * a;
        }
    }
    let observed_mean = obs_num / s;
    let observed_var = ((obs_sq_num / s) - observed_mean * observed_mean).max(0.0) / (s + 1.0);

    let mut chance_num = 0.0;
    match cfg.chance_scheme {
        RaterChanceScheme::Cohen => {
            for i in 0..k {
                for j in 0..k {
                    let w = weights[i * k + j];
                    let a_ij = alphas[i * k + j];
                    chance_num += w * (row_sums[i] * col_sums[j] + a_ij);
                }
            }
        }
        RaterChanceScheme::Pooled => {
            for i in 0..k {
                let m_i = 0.5 * (row_sums[i] + col_sums[i]);
                for j in 0..k {
                    let m_j = 0.5 * (row_sums[j] + col_sums[j]);
                    let w = weights[i * k + j];
                    let a_ij = alphas[i * k + j];
                    let a_ji = alphas[j * k + i];
                    let diag_term = if i == j { row_sums[i] + col_sums[i] } else { 0.0 };
                    chance_num += w * (m_i * m_j + 0.25 * (diag_term + a_ij + a_ji));
                }
            }
        }
    }
    let chance_mean = chance_num / (s * (s + 1.0));

    Ok(RaterAgreementExactMoments {
        total_concentration: s,
        observed_mean,
        observed_var,
        chance_mean,
    })
}

/// Sample one Dirichlet draw using log-space stabilization for small concentrations (`alpha < 1`).
///
/// For `alpha == 0`, the coordinate is deterministically `0.0`.
/// For `0 < alpha < 1`, uses the exact Ahrens-Dieter log-Gamma identity:
/// `ln G(alpha) = ln G(alpha + 1) + ln(U) / alpha` (`U ~ Uniform(0, 1)`),
/// preventing `f64` underflow when `alpha = 0.001` or smaller.
fn sample_dirichlet_into(alphas: &[f64], out: &mut [f64], log_buf: &mut [f64], rng: &mut ChaCha8Rng) -> Result<()> {
    let mut max_log = f64::NEG_INFINITY;
    for (idx, &a) in alphas.iter().enumerate() {
        if a <= 0.0 {
            log_buf[idx] = f64::NEG_INFINITY;
            continue;
        }
        let lg = if a < 1.0 {
            let g1 = Gamma::new(a + 1.0, 1.0)
                .map_err(|e| BfError::Numerical(format!("Gamma error: {e}")))?
                .sample(rng)
                .max(f64::MIN_POSITIVE);
            let u = sample_open_unit_uniform(rng);
            g1.ln() + u.ln() / a
        } else {
            let g = Gamma::new(a, 1.0)
                .map_err(|e| BfError::Numerical(format!("Gamma error: {e}")))?
                .sample(rng)
                .max(f64::MIN_POSITIVE);
            g.ln()
        };
        log_buf[idx] = lg;
        if lg > max_log {
            max_log = lg;
        }
    }
    if !max_log.is_finite() {
        return Err(BfError::Numerical(
            "Dirichlet draw produced no positive components".into(),
        ));
    }
    let mut sum_exp = 0.0;
    for (idx, &lg) in log_buf.iter().enumerate() {
        let v = if lg.is_finite() {
            let diff = lg - max_log;
            if diff < -745.0 {
                0.0
            } else {
                diff.exp()
            }
        } else {
            0.0
        };
        out[idx] = v;
        sum_exp += v;
    }
    for v in out.iter_mut() {
        *v /= sum_exp;
    }
    Ok(())
}

/// Sample posterior distributions of kappa, observed agreement, and chance agreement
/// from the conjugate `Dirichlet(counts + prior_concentration)` model.
///
/// Drops non-finite draws (e.g., all probability mass collapsing onto a single category so `1 - p_e = 0`)
/// and records the excluded count in `n_dropped`, matching `jaspReliabilityNg/R/rater_agreement_bayesian.R`.
// @method: rel-rater-dirichlet
pub fn sample_rater_agreement(cfg: &RaterAgreementConfig) -> Result<RaterAgreementResult> {
    let (alphas, weights) = validate_rater_config(cfg)?;
    let exact_moments = rater_agreement_exact_moments(cfg)?;
    let k = cfg.k;
    let m = k * k;

    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    let mut p_draw = vec![0.0; m];
    let mut log_buf = vec![0.0; m];
    let mut row_m = vec![0.0; k];
    let mut col_m = vec![0.0; k];

    let mut kappa_draws = Vec::with_capacity(cfg.samples);
    let mut observed_draws = Vec::with_capacity(cfg.samples);
    let mut chance_draws = Vec::with_capacity(cfg.samples);
    let mut n_dropped = 0usize;

    for _ in 0..cfg.samples {
        sample_dirichlet_into(&alphas, &mut p_draw, &mut log_buf, &mut rng)?;
        row_m.fill(0.0);
        col_m.fill(0.0);
        let mut obs = 0.0;
        for i in 0..k {
            for j in 0..k {
                let p = p_draw[i * k + j];
                row_m[i] += p;
                col_m[j] += p;
                obs += weights[i * k + j] * p;
            }
        }
        let mut exp_ag = 0.0;
        match cfg.chance_scheme {
            RaterChanceScheme::Cohen => {
                for i in 0..k {
                    let ri = row_m[i];
                    for j in 0..k {
                        exp_ag += weights[i * k + j] * ri * col_m[j];
                    }
                }
            }
            RaterChanceScheme::Pooled => {
                for i in 0..k {
                    let mi = 0.5 * (row_m[i] + col_m[i]);
                    for j in 0..k {
                        let mj = 0.5 * (row_m[j] + col_m[j]);
                        exp_ag += weights[i * k + j] * mi * mj;
                    }
                }
            }
        }
        let denom = 1.0 - exp_ag;
        let kappa = if denom.abs() > 0.0 {
            (obs - exp_ag) / denom
        } else {
            f64::NAN
        };
        if kappa.is_finite() {
            kappa_draws.push(kappa);
            observed_draws.push(obs);
            chance_draws.push(exp_ag);
        } else {
            n_dropped += 1;
        }
    }

    if kappa_draws.is_empty() {
        return Err(BfError::Numerical(
            "Rater agreement coefficient is not estimable (all posterior kappa draws were undefined)"
                .into(),
        ));
    }

    let kappa_summary = summarize_draws(&kappa_draws, cfg.ci_level);
    let observed_summary = summarize_draws(&observed_draws, cfg.ci_level);
    let chance_summary = summarize_draws(&chance_draws, cfg.ci_level);

    Ok(RaterAgreementResult {
        kappa_draws,
        observed_draws,
        chance_draws,
        kappa_summary,
        observed_summary,
        chance_summary,
        n_dropped,
        exact_moments,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirichlet_rater_matches_exact_moments_cohen_and_fleiss() {
        let counts = vec![
            18.0, 3.0, 1.0, //
            2.0, 15.0, 4.0, //
            0.0, 2.0, 15.0,
        ];
        for scheme in [RaterChanceScheme::Cohen, RaterChanceScheme::Pooled] {
            for weight in [
                RaterWeightScheme::Unweighted,
                RaterWeightScheme::Linear,
                RaterWeightScheme::Quadratic,
            ] {
                let cfg = RaterAgreementConfig {
                    counts: counts.clone(),
                    k: 3,
                    category_positions: None,
                    n_levels: Some(3),
                    weight_scheme: weight,
                    chance_scheme: scheme,
                    prior_concentration: 0.5,
                    samples: 20_000,
                    ci_level: 0.95,
                    seed: 42,
                };
                let res = sample_rater_agreement(&cfg).unwrap();
                assert_eq!(res.n_dropped, 0);
                let em = &res.exact_moments;
                assert!(
                    (res.observed_summary.mean - em.observed_mean).abs() < 0.005,
                    "obs mean mismatch: {} vs {}",
                    res.observed_summary.mean,
                    em.observed_mean
                );
                assert!(
                    (res.observed_summary.sd - em.observed_var.sqrt()).abs() < 0.005,
                    "obs sd mismatch: {} vs {}",
                    res.observed_summary.sd,
                    em.observed_var.sqrt()
                );
                assert!(
                    (res.chance_summary.mean - em.chance_mean).abs() < 0.005,
                    "chance mean mismatch: {} vs {}",
                    res.chance_summary.mean,
                    em.chance_mean
                );
            }
        }
    }

    #[test]
    fn tiny_prior_and_zero_prior_do_not_underflow() {
        let counts = vec![10.0, 2.0, 1.0, 12.0];
        for prior in [0.0, 1e-6, 0.001] {
            let cfg = RaterAgreementConfig {
                counts: counts.clone(),
                k: 2,
                category_positions: None,
                n_levels: Some(2),
                weight_scheme: RaterWeightScheme::Unweighted,
                chance_scheme: RaterChanceScheme::Cohen,
                prior_concentration: prior,
                samples: 3000,
                ci_level: 0.95,
                seed: 7,
            };
            let res = sample_rater_agreement(&cfg).unwrap();
            assert!(res.kappa_summary.mean > 0.6 && res.kappa_summary.mean < 0.9);
            assert!(res.kappa_summary.hpd_lower < res.kappa_summary.mean);
            assert!(res.kappa_summary.hpd_upper > res.kappa_summary.mean);
        }
    }
}
