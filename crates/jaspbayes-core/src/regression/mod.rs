//! Bayesian Linear & Logistic Regression with Bayesian Model Averaging (BMA),
//! matching `BAS::bas.lm` and `BAS::bas.glm` (Clyde et al., 2011; Liang et al., 2008;
//! Li & Clyde, 2018) as used in `jaspRegression`.

pub mod linear;
pub mod logistic;

use crate::error::{BfError, Result};
use crate::math::special::t_cdf;
use statrs::distribution::{ContinuousCDF, Normal};
use statrs::function::gamma::ln_gamma;

pub use linear::bas_lm;
pub use logistic::bas_glm_logistic;

/// Prior over the model space (identical to `BAS` & `jaspRegression`).
#[derive(Debug, Clone, Copy)]
pub enum BasModelPrior {
    /// Uniform prior: equal prior probability over all models.
    Uniform,
    /// Beta-binomial prior: `p(M_k) ∝ B(alpha + k, beta + p - k)` where `k` is the number of
    /// included free predictors out of `p` free predictors.
    /// JASP default is `BetaBinomial { alpha: 1.0, beta: 1.0 }`.
    BetaBinomial { alpha: f64, beta: f64 },
    /// Independent Bernoulli inclusion prior with probability `prob` per free predictor.
    Bernoulli { prob: f64 },
    /// Castillo et al. (2015) complexity prior: `BetaBinomial(1, p^u)`.
    Castillo { u: f64 },
    /// Wilson (2010) prior: `BetaBinomial(1, lambda * p)`.
    Wilson { lambda: f64 },
}

impl Default for BasModelPrior {
    fn default() -> Self {
        Self::BetaBinomial {
            alpha: 1.0,
            beta: 1.0,
        }
    }
}

impl BasModelPrior {
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Uniform => Ok(()),
            Self::BetaBinomial { alpha, beta } => {
                if !alpha.is_finite() || alpha <= 0.0 || !beta.is_finite() || beta <= 0.0 {
                    return Err(BfError::InvalidInput(
                        "BetaBinomial alpha and beta must be finite and > 0".into(),
                    ));
                }
                Ok(())
            }
            Self::Bernoulli { prob } => {
                if !prob.is_finite() || prob <= 0.0 || prob >= 1.0 {
                    return Err(BfError::InvalidInput(
                        "Bernoulli inclusion prob must be in (0, 1)".into(),
                    ));
                }
                Ok(())
            }
            Self::Castillo { u } => {
                if !u.is_finite() || u <= 0.0 {
                    return Err(BfError::InvalidInput(
                        "Castillo u must be finite and > 0".into(),
                    ));
                }
                Ok(())
            }
            Self::Wilson { lambda } => {
                if !lambda.is_finite() || lambda <= 0.0 {
                    return Err(BfError::InvalidInput(
                        "Wilson lambda must be finite and > 0".into(),
                    ));
                }
                Ok(())
            }
        }
    }

    /// Unnormalized log prior probability of a model with `k` included free predictors
    /// out of `p_free` total free predictors.
    pub fn log_prior(&self, k: usize, p_free: usize) -> f64 {
        if p_free == 0 {
            return 0.0;
        }
        let kf = k as f64;
        let pf = p_free as f64;
        match *self {
            Self::Uniform => 0.0,
            Self::BetaBinomial { alpha, beta } => ln_gamma(alpha + kf) + ln_gamma(beta + pf - kf),
            Self::Bernoulli { prob } => kf * prob.ln() + (pf - kf) * (1.0 - prob).ln(),
            Self::Castillo { u } => {
                let beta = pf.powf(u);
                ln_gamma(1.0 + kf) + ln_gamma(beta + pf - kf)
            }
            Self::Wilson { lambda } => {
                let beta = lambda * pf;
                ln_gamma(1.0 + kf) + ln_gamma(beta + pf - kf)
            }
        }
    }
}

/// Coefficient prior for Bayesian Linear Regression (`bas_lm`), matching `BAS::bas.lm`.
#[derive(Debug, Clone, Copy)]
pub enum BasLinearPrior {
    /// JZS (Zellner–Siow / Rouder–Morey) prior with `rscale` (JASP default `0.354`;
    /// corresponds to `BAS::bas.lm(..., prior = "JZS", alpha = rscale^2)`).
    Jzs { rscale: f64 },
    /// Zellner's g-prior with fixed `g = alpha` (if `alpha <= 0`, defaults to `n`).
    GPrior { alpha: f64 },
    /// Liang et al. (2008) hyper-g prior (`alpha > 2`, default `3.0`).
    HyperG { alpha: f64 },
    /// Liang et al. (2008) hyper-g/n prior (`alpha > 2`, default `3.0`).
    HyperGN { alpha: f64 },
    /// Laplace approximation to hyper-g prior (`alpha > 2`, default `3.0`, matching `BAS` `"hyper-g-laplace"`).
    HyperGLaplace { alpha: f64 },
    /// Local Empirical Bayes (`g_hat = max(F - 1, 0)`).
    EbLocal,
    /// Bayesian Information Criterion approximation.
    Bic,
    /// Akaike Information Criterion approximation.
    Aic,
}

impl Default for BasLinearPrior {
    fn default() -> Self {
        Self::Jzs { rscale: 0.354 }
    }
}

impl BasLinearPrior {
    pub fn is_ic(&self) -> bool {
        matches!(self, Self::Bic | Self::Aic)
    }

    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Jzs { rscale } => {
                if !rscale.is_finite() || rscale <= 0.0 {
                    return Err(BfError::InvalidInput("JZS rscale must be > 0".into()));
                }
                Ok(())
            }
            Self::GPrior { alpha } => {
                if !alpha.is_finite() {
                    return Err(BfError::InvalidInput("g-prior alpha must be finite".into()));
                }
                Ok(())
            }
            Self::HyperG { alpha } | Self::HyperGN { alpha } | Self::HyperGLaplace { alpha } => {
                if !alpha.is_finite() || alpha <= 2.0 {
                    return Err(BfError::InvalidInput(
                        "hyper-g alpha must be finite and > 2".into(),
                    ));
                }
                Ok(())
            }
            Self::EbLocal | Self::Bic | Self::Aic => Ok(()),
        }
    }
}

/// Coefficient prior for Bayesian Logistic Regression (`bas_glm_logistic`),
/// matching `BAS::bas.glm` (Li & Clyde, 2018).
#[derive(Debug, Clone, Copy)]
pub enum BasLogisticPrior {
    /// Compound Confluent Hypergeometric prior `CCH(alpha, beta, s)` (JASP default `1, 2, 0`).
    Cch { alpha: f64, beta: f64, s: f64 },
    /// Robust prior of Bayarri et al. (2012).
    Robust,
    /// Intrinsic prior of Womack et al. (2014).
    Intrinsic,
    /// Beta-Prime prior of Maruyama & George (2011).
    BetaPrime,
    /// Fixed g-prior (`g <= 0` defaults to `n`).
    GPrior { g: f64 },
    /// Local Empirical Bayes (`g_hat = max(Q / p - 1, 0)`).
    EbLocal,
    /// BIC approximation.
    Bic,
    /// AIC approximation.
    Aic,
}

impl Default for BasLogisticPrior {
    fn default() -> Self {
        Self::Cch {
            alpha: 1.0,
            beta: 2.0,
            s: 0.0,
        }
    }
}

impl BasLogisticPrior {
    pub fn is_ic(&self) -> bool {
        matches!(self, Self::Bic | Self::Aic)
    }

    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Cch { alpha, beta, s } => {
                if !alpha.is_finite()
                    || alpha <= 0.0
                    || !beta.is_finite()
                    || beta <= 0.0
                    || !s.is_finite()
                {
                    return Err(BfError::InvalidInput(
                        "CCH requires alpha > 0, beta > 0, finite s".into(),
                    ));
                }
                Ok(())
            }
            Self::GPrior { g } => {
                if !g.is_finite() {
                    return Err(BfError::InvalidInput("g-prior g must be finite".into()));
                }
                Ok(())
            }
            Self::Robust
            | Self::Intrinsic
            | Self::BetaPrime
            | Self::EbLocal
            | Self::Bic
            | Self::Aic => Ok(()),
        }
    }
}

/// Configuration for `bas_lm`.
#[derive(Debug, Clone)]
pub struct BasLinearConfig {
    pub prior: BasLinearPrior,
    pub model_prior: BasModelPrior,
    /// 0-based predictor indices forced into every model (nuisance terms).
    pub include_always: Vec<usize>,
    /// Optional positive observation weights (length `n`, matching `BAS::bas.lm(..., weights=...)`).
    pub weights: Option<Vec<f64>>,
    /// Optional grouped predictor indices (e.g. factor dummy columns entering/exiting together).
    pub groups: Option<Vec<Vec<usize>>>,
    /// Optional marginal heredity parents per predictor (`parents[j]` must be included whenever `j` is).
    pub parents: Option<Vec<Vec<usize>>>,
    /// Maximum number of free predictor units for exact enumeration (`2^p_free`). Default: `16`.
    pub exact_max_p: usize,
    /// Number of MC3 iterations per chain when sampling (default: `10_000`).
    pub mcmc_iterations: usize,
    /// Number of parallel MC3 chains when sampling (default: `4`).
    pub mcmc_chains: usize,
    /// Random seed for MC3 sampling.
    pub seed: u64,
    /// Credible interval width for BMA coefficients (default: `0.95`).
    pub credible_interval: f64,
}

impl Default for BasLinearConfig {
    fn default() -> Self {
        Self {
            prior: BasLinearPrior::default(),
            model_prior: BasModelPrior::default(),
            include_always: Vec::new(),
            weights: None,
            groups: None,
            parents: None,
            exact_max_p: 16,
            mcmc_iterations: 10_000,
            mcmc_chains: 4,
            seed: 42,
            credible_interval: 0.95,
        }
    }
}

/// Configuration for `bas_glm_logistic`.
#[derive(Debug, Clone)]
pub struct BasLogisticConfig {
    pub prior: BasLogisticPrior,
    pub model_prior: BasModelPrior,
    /// 0-based predictor indices forced into every model (nuisance terms).
    pub include_always: Vec<usize>,
    /// Optional non-negative observation weights (length `n`, matching `BAS::bas.glm(..., weights=...)`).
    pub weights: Option<Vec<f64>>,
    /// Optional grouped predictor indices (e.g. factor dummy columns entering/exiting together).
    pub groups: Option<Vec<Vec<usize>>>,
    /// Optional marginal heredity parents per predictor (`parents[j]` must be included whenever `j` is).
    pub parents: Option<Vec<Vec<usize>>>,
    /// Maximum number of free predictor units for exact enumeration (`2^p_free`). Default: `13`.
    pub exact_max_p: usize,
    /// Number of MC3 iterations per chain when sampling (default: `5_000`).
    pub mcmc_iterations: usize,
    /// Number of parallel MC3 chains when sampling (default: `4`).
    pub mcmc_chains: usize,
    /// Random seed for MC3 sampling.
    pub seed: u64,
    /// Credible interval width for BMA coefficients (default: `0.95`).
    pub credible_interval: f64,
}

impl Default for BasLogisticConfig {
    fn default() -> Self {
        Self {
            prior: BasLogisticPrior::default(),
            model_prior: BasModelPrior::default(),
            include_always: Vec::new(),
            weights: None,
            groups: None,
            parents: None,
            exact_max_p: 13,
            mcmc_iterations: 5_000,
            mcmc_chains: 4,
            seed: 42,
            credible_interval: 0.95,
        }
    }
}

/// One row of the BMA model comparison table.
#[derive(Debug, Clone)]
pub struct BasModelRow {
    /// 0-based indices of predictors included in this model.
    pub predictors: Vec<usize>,
    /// Names of predictors included in this model (`"Null model"` if empty).
    pub label: String,
    /// Normalized prior model probability `P(M)`.
    pub prior_prob: f64,
    /// Posterior model probability `P(M | data)`.
    pub post_prob: f64,
    /// Log marginal likelihood (as reported by `BAS`).
    pub log_marg: f64,
    /// Bayes factor of this model relative to the null model (`BF_10`).
    pub bf10: f64,
    /// Model odds update `BF_M = [P(M|D)/(1-P(M|D))] / [P(M)/(1-P(M))]`.
    pub bf_m: f64,
    /// `R^2` for linear regression, or deviance for logistic regression.
    pub fit_stat: f64,
    /// Shrinkage factor `E[g / (1 + g) | data, M]`.
    pub shrinkage: f64,
}

/// BMA posterior summary for one coefficient (intercept at index 0, then predictors `1..=p`).
#[derive(Debug, Clone)]
pub struct BasCoeffSummary {
    pub name: String,
    pub p_incl: f64,
    pub p_incl_given_data: f64,
    pub bf_incl: f64,
    pub post_mean: f64,
    pub post_sd: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
}

/// Output of Bayesian Linear Regression (`bas_lm`).
#[derive(Debug, Clone)]
pub struct BasLinearResult {
    pub n: usize,
    pub n_predictors: usize,
    pub n_models_evaluated: usize,
    pub exact: bool,
    pub models: Vec<BasModelRow>,
    pub coefficients: Vec<BasCoeffSummary>,
}

/// Output of Bayesian Logistic Regression (`bas_glm_logistic`).
#[derive(Debug, Clone)]
pub struct BasLogisticResult {
    pub n: usize,
    pub n_predictors: usize,
    pub n_models_evaluated: usize,
    pub exact: bool,
    pub models: Vec<BasModelRow>,
    pub coefficients: Vec<BasCoeffSummary>,
}

/// Internal per-model fit record used to build model tables and BMA coefficient summaries.
pub(crate) struct EvaluatedModel {
    pub mask: Vec<bool>,
    pub predictors: Vec<usize>,
    pub log_marg: f64,
    pub log_prior_raw: f64,
    pub fit_stat: f64,
    pub shrinkage: f64,
    /// Component residual degrees of freedom (`n - 1 - k` for linear Student-t CI; `f64::INFINITY` for normal).
    pub df_resid: f64,
    /// Conditional posterior mean for `[intercept, pred_0, ..., pred_{p-1}]` (0 if excluded).
    pub cond_mean: Vec<f64>,
    /// Conditional posterior SD for `[intercept, pred_0, ..., pred_{p-1}]` (0 if excluded).
    pub cond_sd: Vec<f64>,
}

/// Assemble sorted model rows and BMA coefficient summaries from evaluated models.
pub(crate) fn assemble_bma(
    evaluated: Vec<EvaluatedModel>,
    names: &[String],
    null_predictors: &[usize],
    ci_level: f64,
) -> (Vec<BasModelRow>, Vec<BasCoeffSummary>) {
    let m_count = evaluated.len();
    let p = names.len();

    // Normalize prior probabilities
    let max_lp = evaluated
        .iter()
        .map(|m| m.log_prior_raw)
        .fold(f64::NEG_INFINITY, f64::max);
    let prior_unnorm: Vec<f64> = evaluated
        .iter()
        .map(|m| (m.log_prior_raw - max_lp).exp())
        .collect();
    let prior_sum: f64 = prior_unnorm.iter().sum();
    let prior_probs: Vec<f64> = prior_unnorm.iter().map(|&v| v / prior_sum).collect();

    // Normalize posterior probabilities
    let log_post_unnorm: Vec<f64> = evaluated
        .iter()
        .zip(prior_probs.iter())
        .map(|(m, &pp)| m.log_marg + pp.ln())
        .collect();
    let max_lpost = log_post_unnorm
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let post_unnorm: Vec<f64> = log_post_unnorm
        .iter()
        .map(|&v| (v - max_lpost).exp())
        .collect();
    let post_sum: f64 = post_unnorm.iter().sum();
    let post_probs: Vec<f64> = post_unnorm.iter().map(|&v| v / post_sum).collect();

    // Reference null model log_marg (smallest model matching null_predictors, or first model)
    let null_log_marg = evaluated
        .iter()
        .find(|m| m.predictors == null_predictors)
        .map(|m| m.log_marg)
        .unwrap_or_else(|| evaluated.first().map(|m| m.log_marg).unwrap_or(0.0));

    // Build model rows
    let mut rows: Vec<BasModelRow> = evaluated
        .iter()
        .enumerate()
        .map(|(idx, m)| {
            let pp = prior_probs[idx];
            let postp = post_probs[idx];
            let bf10 = (m.log_marg - null_log_marg).exp();
            let bf_m = if m_count <= 1 || pp <= 0.0 || pp >= 1.0 {
                1.0
            } else if postp >= 1.0 - 1e-15 {
                f64::INFINITY
            } else if postp <= 0.0 {
                0.0
            } else {
                (postp / (1.0 - postp)) / (pp / (1.0 - pp))
            };
            let label = if m.predictors.is_empty() {
                "Null model".to_string()
            } else {
                m.predictors
                    .iter()
                    .map(|&j| names[j].as_str())
                    .collect::<Vec<_>>()
                    .join(" + ")
            };
            BasModelRow {
                predictors: m.predictors.clone(),
                label,
                prior_prob: pp,
                post_prob: postp,
                log_marg: m.log_marg,
                bf10,
                bf_m,
                fit_stat: m.fit_stat,
                shrinkage: m.shrinkage,
            }
        })
        .collect();

    // Sort by posterior probability descending (tie-break by log_marg descending)
    rows.sort_by(|a, b| {
        b.post_prob
            .partial_cmp(&a.post_prob)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                b.log_marg
                    .partial_cmp(&a.log_marg)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });

    // Build BMA coefficient summaries for [Intercept, pred_0, ..., pred_{p-1}]
    let alpha_tail = 0.5 * (1.0 - ci_level.clamp(0.01, 0.9999));
    let mut coeffs = Vec::with_capacity(p + 1);

    for col in 0..=p {
        let name = if col == 0 {
            "Intercept".to_string()
        } else {
            names[col - 1].clone()
        };

        let mut p_incl = 0.0;
        let mut p_incl_post = 0.0;
        let mut post_mean = 0.0;

        for (i, m) in evaluated.iter().enumerate() {
            let included = col == 0 || m.mask[col - 1];
            if included {
                p_incl += prior_probs[i];
                p_incl_post += post_probs[i];
            }
            post_mean += post_probs[i] * m.cond_mean[col];
        }

        let mut post_var = 0.0;
        for (i, m) in evaluated.iter().enumerate() {
            let diff = m.cond_mean[col] - post_mean;
            post_var += post_probs[i] * (m.cond_sd[col] * m.cond_sd[col] + diff * diff);
        }
        let post_sd = post_var.max(0.0).sqrt();

        let bf_incl = if col == 0 || p_incl >= 1.0 - 1e-14 || p_incl <= 1e-14 {
            1.0
        } else if p_incl_post >= 1.0 - 1e-15 {
            f64::INFINITY
        } else if p_incl_post <= 0.0 {
            0.0
        } else {
            (p_incl_post / (1.0 - p_incl_post)) / (p_incl / (1.0 - p_incl))
        };

        // Mixture quantile via bisection on Gaussian mixture CDF (with point mass at 0 for excluded models)
        let (ci_lower, ci_upper) =
            bma_mixture_ci(&evaluated, &post_probs, col, alpha_tail, post_mean, post_sd);

        coeffs.push(BasCoeffSummary {
            name,
            p_incl,
            p_incl_given_data: p_incl_post,
            bf_incl,
            post_mean,
            post_sd,
            ci_lower,
            ci_upper,
        });
    }

    (rows, coeffs)
}

/// Compute equal-tailed `[q_low, q_high]` of the BMA posterior mixture for column `col`.
fn bma_mixture_ci(
    evaluated: &[EvaluatedModel],
    post_probs: &[f64],
    col: usize,
    alpha_tail: f64,
    post_mean: f64,
    post_sd: f64,
) -> (f64, f64) {
    let std_norm = Normal::new(0.0, 1.0).unwrap();

    // Collect non-negligible mixture components (weight, mean, sd, df_resid)
    let mut point_mass_zero = 0.0;
    let mut comps: Vec<(f64, f64, f64, f64)> = Vec::new();
    for (i, m) in evaluated.iter().enumerate() {
        let w = post_probs[i];
        if w < 1e-14 {
            continue;
        }
        let included = col == 0 || m.mask[col - 1];
        if !included || m.cond_sd[col] <= 1e-15 {
            if !included {
                point_mass_zero += w;
            } else {
                comps.push((w, m.cond_mean[col], 1e-12, m.df_resid));
            }
        } else {
            comps.push((w, m.cond_mean[col], m.cond_sd[col], m.df_resid));
        }
    }

    if comps.is_empty() {
        return (0.0, 0.0);
    }

    // Left-continuous & right-continuous CDF at x:
    // uses Student-t(df_resid) for finite df (linear models, matching BAS::confint.coef.bas) or Normal.
    let cdf_cont = |x: f64| -> f64 {
        comps
            .iter()
            .map(|&(w, mu, sd, df)| {
                let z = (x - mu) / sd;
                let p = if df.is_finite() && df > 0.0 {
                    t_cdf(z, df)
                } else {
                    std_norm.cdf(z)
                };
                w * p
            })
            .sum()
    };

    let quantile = |q: f64| -> f64 {
        let c0 = cdf_cont(0.0);
        if point_mass_zero > 0.0 && q >= c0 && q <= c0 + point_mass_zero {
            return 0.0;
        }
        let cdf = |x: f64| -> f64 { cdf_cont(x) + if x >= 0.0 { point_mass_zero } else { 0.0 } };
        let scale = post_sd.max(1e-3);
        let mut lo = post_mean.min(0.0) - 6.0 * scale;
        let mut hi = post_mean.max(0.0) + 6.0 * scale;
        for _ in 0..30 {
            if cdf(lo) <= q {
                break;
            }
            lo -= 4.0 * (hi - lo);
        }
        for _ in 0..30 {
            if cdf(hi) >= q {
                break;
            }
            hi += 4.0 * (hi - lo);
        }
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            if cdf(mid) < q {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };

    (quantile(alpha_tail), quantile(1.0 - alpha_tail))
}

/// Generate all binary masks for exact enumeration (`2^p_free` models), fixing `include_always`.
#[allow(dead_code)]
pub(crate) fn enumerate_masks(p: usize, include_always: &[usize]) -> Vec<Vec<bool>> {
    let mut fixed = vec![false; p];
    for &idx in include_always {
        if idx < p {
            fixed[idx] = true;
        }
    }
    let free_indices: Vec<usize> = (0..p).filter(|&j| !fixed[j]).collect();
    let n_models = 1usize << free_indices.len();
    let mut masks = Vec::with_capacity(n_models);
    for bits in 0..n_models {
        let mut mask = fixed.clone();
        for (bit_pos, &col_idx) in free_indices.iter().enumerate() {
            if (bits >> bit_pos) & 1 == 1 {
                mask[col_idx] = true;
            }
        }
        masks.push(mask);
    }
    masks
}

/// Partition `0..p` into mutually exclusive selection units (preserving order), determine fixed vs free
/// units from `include_always` and optional `parents`, validate ranges, and enforce marginal heredity.
pub(crate) struct TermSpace {
    pub p: usize,
    pub free_units: Vec<Vec<usize>>,
    pub fixed_mask: Vec<bool>,
    pub parents: Vec<Vec<usize>>,
    /// Maps predictor index `0..p` -> unit index among `all_units` (optional use for unit counting).
    pub col_to_free_unit: Vec<Option<usize>>,
}

impl TermSpace {
    pub fn new(
        p: usize,
        include_always: &[usize],
        groups: Option<&[Vec<usize>]>,
        parents: Option<&[Vec<usize>]>,
    ) -> Result<Self> {
        let mut assigned = vec![false; p];
        let mut all_units: Vec<Vec<usize>> = Vec::new();
        if let Some(gs) = groups {
            for g in gs {
                if g.is_empty() {
                    return Err(BfError::InvalidInput("Predictor group cannot be empty".into()));
                }
                let mut clean = Vec::with_capacity(g.len());
                for &idx in g {
                    if idx >= p {
                        return Err(BfError::InvalidInput(format!(
                            "Group predictor index {idx} out of range 0..{p}"
                        )));
                    }
                    if assigned[idx] {
                        return Err(BfError::InvalidInput(format!(
                            "Predictor index {idx} appears in multiple groups"
                        )));
                    }
                    assigned[idx] = true;
                    clean.push(idx);
                }
                all_units.push(clean);
            }
        }
        for j in 0..p {
            if !assigned[j] {
                all_units.push(vec![j]);
            }
        }

        let clean_parents: Vec<Vec<usize>> = if let Some(ps) = parents {
            if ps.len() != p {
                return Err(BfError::InvalidInput(format!(
                    "parents length {} does not match predictor count {}",
                    ps.len(),
                    p
                )));
            }
            for (j, plist) in ps.iter().enumerate() {
                for &pidx in plist {
                    if pidx >= p || pidx == j {
                        return Err(BfError::InvalidInput(format!(
                            "Invalid parent index {pidx} for predictor {j}"
                        )));
                    }
                }
            }
            ps.to_vec()
        } else {
            vec![Vec::new(); p]
        };

        let mut fixed_mask = vec![false; p];
        for &idx in include_always {
            if idx >= p {
                return Err(BfError::InvalidInput(format!(
                    "include_always index {idx} out of range 0..{p}"
                )));
            }
            fixed_mask[idx] = true;
        }
        // Close fixed_mask under groups and transitive parents so fixed base is always valid.
        loop {
            let mut changed = false;
            for u in &all_units {
                if u.iter().any(|&j| fixed_mask[j]) {
                    for &j in u {
                        if !fixed_mask[j] {
                            fixed_mask[j] = true;
                            changed = true;
                        }
                    }
                }
            }
            for j in 0..p {
                if fixed_mask[j] {
                    for &pa in &clean_parents[j] {
                        if !fixed_mask[pa] {
                            fixed_mask[pa] = true;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let free_units: Vec<Vec<usize>> = all_units
            .into_iter()
            .filter(|u| !fixed_mask[u[0]])
            .collect();
        let mut col_to_free_unit = vec![None; p];
        for (ui, u) in free_units.iter().enumerate() {
            for &j in u {
                col_to_free_unit[j] = Some(ui);
            }
        }

        Ok(Self {
            p,
            free_units,
            fixed_mask,
            parents: clean_parents,
            col_to_free_unit,
        })
    }

    #[inline]
    pub fn p_free(&self) -> usize {
        self.free_units.len()
    }

    pub fn k_free(&self, mask: &[bool]) -> usize {
        self.free_units
            .iter()
            .filter(|u| mask[u[0]])
            .count()
    }

    #[inline]
    pub fn is_hereditary(&self, mask: &[bool]) -> bool {
        for j in 0..self.p {
            if mask[j] {
                for &pa in &self.parents[j] {
                    if !mask[pa] {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub fn close_heredity(&self, mask: &mut [bool]) {
        loop {
            let mut changed = false;
            for j in 0..self.p {
                if mask[j] {
                    for &pa in &self.parents[j] {
                        if !mask[pa] {
                            mask[pa] = true;
                            changed = true;
                        }
                    }
                    if let Some(ui) = self.col_to_free_unit[j] {
                        for &sib in &self.free_units[ui] {
                            if !mask[sib] {
                                mask[sib] = true;
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    pub fn enumerate_valid_masks(&self) -> Vec<Vec<bool>> {
        let nf = self.free_units.len();
        let n_models = 1usize << nf;
        let mut out = Vec::new();
        for bits in 0..n_models {
            let mut mask = self.fixed_mask.clone();
            for (bit_pos, unit) in self.free_units.iter().enumerate() {
                if (bits >> bit_pos) & 1 == 1 {
                    for &col_idx in unit {
                        mask[col_idx] = true;
                    }
                }
            }
            if self.is_hereditary(&mask) {
                out.push(mask);
            }
        }
        out
    }
}
