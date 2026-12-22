//! Bayesian Linear & Logistic Regression with Bayesian Model Averaging (BMA),
//! matching `BAS::bas.lm` and `BAS::bas.glm` (Clyde et al., 2011; Liang et al., 2008;
//! Li & Clyde, 2018) as used in `jaspRegression`.

pub mod linear;
pub mod logistic;

use crate::error::{BfError, Result};
use crate::math::special::{log1mexp, log_add_exp, log_complement_norm_prob, logsumexp};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use statrs::distribution::{ContinuousCDF, Normal};
use statrs::function::beta::beta_reg;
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
    // @method: reg-model-prior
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
    /// Component residual degrees of freedom (`n - 1 - k` for linear; `+inf` for logistic).
    pub df_resid: f64,
    /// Conditional posterior mean for `[intercept, pred_0, ..., pred_{p-1}]` (0 if excluded).
    pub cond_mean: Vec<f64>,
    /// Conditional posterior SD for `[intercept, pred_0, ..., pred_{p-1}]` (0 if excluded).
    pub cond_sd: Vec<f64>,
}

/// BMA posterior summary for one coefficient (intercept at index 0, then predictors `1..=p`).
#[derive(Debug, Clone)]
pub struct BasCoeffSummary {
    pub name: String,
    pub p_incl: f64,
    pub p_incl_given_data: f64,
    pub bf_incl: f64,
    /// Exact log inclusion Bayes factor `ln(BF_incl)` (finite even when `bf_incl` overflows `f64`).
    pub log_bf_incl: f64,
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
    /// Log marginal likelihood of the true null model (intercept + `include_always`).
    pub null_log_marg: f64,
    /// Full-space prior probability `P(M_0)` of the true null model.
    pub null_prior_prob: f64,
    /// Goodness-of-fit statistic (`R^2`) of the true null model (`0.0` for intercept-only).
    pub null_fit_stat: f64,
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
    /// Log marginal likelihood of the true null model (intercept + `include_always`).
    pub null_log_marg: f64,
    /// Full-space prior probability `P(M_0)` of the true null model.
    pub null_prior_prob: f64,
    /// Deviance of the true null model.
    pub null_fit_stat: f64,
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

/// Full-space model prior normalization and per-column log prior inclusion/exclusion probabilities.
pub(crate) struct FullPriorSummary {
    pub log_z: f64,
    pub col_log_prior: Vec<(f64, f64)>,
}

/// Reversible MC3 post-burn-in visit statistics and full-space prior summary.
pub(crate) struct McmcBmaInfo {
    pub visits: Vec<usize>,
    pub null_log_marg: f64,
    pub prior_summary: FullPriorSummary,
}

/// Assemble sorted model rows and BMA coefficient summaries from evaluated models.
///
/// When `mcmc` is `None` (exact enumeration), normalizes prior and posterior across all evaluated
/// models in log-space. When `mcmc` is `Some(info)` (reversible MC3 search), uses exact full-space
/// prior probabilities and unbiased post-burn-in MCMC visit frequencies so inclusion probabilities
/// and `BF_incl` are never distorted by subset renormalization.
// @method: reg-assemble-bma
pub(crate) fn assemble_bma(
    evaluated: Vec<EvaluatedModel>,
    names: &[String],
    null_predictors: &[usize],
    ci_level: f64,
    mcmc: Option<McmcBmaInfo>,
) -> (Vec<BasModelRow>, Vec<BasCoeffSummary>) {
    let m_count = evaluated.len();
    let p = names.len();

    let (
        log_prior_norm,
        log_prior_probs,
        prior_probs,
        log_post_norm,
        log_post_probs,
        post_probs,
        null_log_marg,
        mcmc_visits_and_prior,
    ) = if let Some(info) = mcmc {
        let log_z = info.prior_summary.log_z;
        let lpp: Vec<f64> = evaluated
            .iter()
            .map(|m| {
                if m.log_prior_raw.is_finite() && log_z.is_finite() {
                    (m.log_prior_raw - log_z).min(0.0)
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let pp: Vec<f64> = lpp.iter().map(|&v| v.exp()).collect();

        let total_visits: usize = info.visits.iter().sum();
        let tv_f = (total_visits.max(1)) as f64;
        let lpop: Vec<f64> = info
            .visits
            .iter()
            .map(|&v| {
                if v > 0 {
                    ((v as f64) / tv_f).ln()
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let pop: Vec<f64> = info.visits.iter().map(|&v| (v as f64) / tv_f).collect();
        (
            log_z,
            lpp,
            pp,
            0.0,
            lpop,
            pop,
            info.null_log_marg,
            Some((info.visits, total_visits, info.prior_summary)),
        )
    } else {
        // Normalize prior probabilities strictly in log-space (zero underflow!)
        let log_priors_raw: Vec<f64> = evaluated
            .iter()
            .map(|m| {
                if m.log_prior_raw.is_finite() {
                    m.log_prior_raw
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let lpn = logsumexp(&log_priors_raw);
        let lpp: Vec<f64> = log_priors_raw
            .iter()
            .map(|&lp| {
                if lp.is_finite() && lpn.is_finite() {
                    lp - lpn
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let pp: Vec<f64> = lpp.iter().map(|&lp| lp.exp()).collect();

        // Normalize posterior probabilities directly from log_marg + log_prior_probs (never pp.ln()!)
        let log_post_unnorm: Vec<f64> = evaluated
            .iter()
            .zip(lpp.iter())
            .map(|(m, &lpi)| {
                if m.log_marg.is_finite() && lpi.is_finite() {
                    m.log_marg + lpi
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let lpon = logsumexp(&log_post_unnorm);
        let lpop: Vec<f64> = log_post_unnorm
            .iter()
            .map(|&v| {
                if v.is_finite() && lpon.is_finite() {
                    v - lpon
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let pop: Vec<f64> = lpop.iter().map(|&lp| lp.exp()).collect();

        // Reference null model log_marg (smallest model matching null_predictors, or first model)
        let nlm = evaluated
            .iter()
            .find(|m| m.predictors == null_predictors)
            .map(|m| m.log_marg)
            .unwrap_or_else(|| evaluated.first().map(|m| m.log_marg).unwrap_or(0.0));

        (lpn, lpp, pp, lpon, lpop, pop, nlm, None)
    };

    // Build BMA coefficient summaries for [Intercept, pred_0, ..., pred_{p-1}] in parallel
    // BEFORE moving `evaluated` into sorted model rows (avoids cloning cond_mean/cond_sd).
    let alpha_tail = 0.5 * (1.0 - ci_level.clamp(0.01, 0.9999));
    let coeffs: Vec<BasCoeffSummary> = (0..=p)
        .into_par_iter()
        .map(|col| {
            let name = if col == 0 {
                "Intercept".to_string()
            } else {
                names[col - 1].clone()
            };

            let (log_p_in, log_p_ex, log_po_in, log_po_ex, post_mean) =
                if let Some((ref visits, total_visits, ref prior_sum)) = mcmc_visits_and_prior {
                    let (lpi, lpe) = if col == 0 {
                        (0.0, f64::NEG_INFINITY)
                    } else {
                        prior_sum.col_log_prior[col - 1]
                    };
                    let mut v_in: usize = 0;
                    let mut pm = 0.0;
                    for (i, m) in evaluated.iter().enumerate() {
                        let included = col == 0 || m.mask[col - 1];
                        if included {
                            v_in += visits[i];
                        }
                        if post_probs[i] > 0.0 && m.cond_mean[col].is_finite() {
                            pm += post_probs[i] * m.cond_mean[col];
                        }
                    }
                    let v_ex = total_visits.saturating_sub(v_in);
                    let tv_f = (total_visits.max(1)) as f64;
                    let lpoi = if v_in > 0 {
                        ((v_in as f64) / tv_f).ln()
                    } else {
                        f64::NEG_INFINITY
                    };
                    let lpoe = if v_ex > 0 {
                        ((v_ex as f64) / tv_f).ln()
                    } else {
                        f64::NEG_INFINITY
                    };
                    (lpi, lpe, lpoi, lpoe, pm)
                } else {
                    let mut lp_in = Vec::new();
                    let mut lp_ex = Vec::new();
                    let mut lpo_in = Vec::new();
                    let mut lpo_ex = Vec::new();
                    let mut pm = 0.0;
                    for (i, m) in evaluated.iter().enumerate() {
                        let included = col == 0 || m.mask[col - 1];
                        if included {
                            lp_in.push(log_prior_probs[i]);
                            lpo_in.push(log_post_probs[i]);
                        } else {
                            lp_ex.push(log_prior_probs[i]);
                            lpo_ex.push(log_post_probs[i]);
                        }
                        if post_probs[i] > 0.0 && m.cond_mean[col].is_finite() {
                            pm += post_probs[i] * m.cond_mean[col];
                        }
                    }
                    (
                        logsumexp(&lp_in),
                        logsumexp(&lp_ex),
                        logsumexp(&lpo_in),
                        logsumexp(&lpo_ex),
                        pm,
                    )
                };

            let p_incl = if log_p_in.is_finite() {
                log_p_in.exp().clamp(0.0, 1.0)
            } else {
                0.0
            };
            let p_incl_post = if log_po_in.is_finite() {
                log_po_in.exp().clamp(0.0, 1.0)
            } else {
                0.0
            };

            let mut post_var = 0.0;
            for (i, m) in evaluated.iter().enumerate() {
                if post_probs[i] > 0.0 && m.cond_mean[col].is_finite() && m.cond_sd[col].is_finite() {
                    let diff = m.cond_mean[col] - post_mean;
                    post_var += post_probs[i] * (m.cond_sd[col] * m.cond_sd[col] + diff * diff);
                }
            }
            let post_sd = post_var.max(0.0).sqrt();

            let log_bf_incl = if col == 0 || !log_p_in.is_finite() || !log_p_ex.is_finite() {
                0.0
            } else if !log_po_in.is_finite() {
                f64::NEG_INFINITY
            } else if !log_po_ex.is_finite() {
                f64::INFINITY
            } else {
                (log_po_in - log_po_ex) - (log_p_in - log_p_ex)
            };
            let bf_incl = log_bf_incl.exp();

            // Exact mixture quantile via safeguarded Newton-bisection on Student-t/Gaussian mixture CDF
            let (ci_lower, ci_upper) =
                bma_mixture_ci(&evaluated, &post_probs, col, alpha_tail, post_mean, post_sd);

            BasCoeffSummary {
                name,
                p_incl,
                p_incl_given_data: p_incl_post,
                bf_incl,
                log_bf_incl,
                post_mean,
                post_sd,
                ci_lower,
                ci_upper,
            }
        })
        .collect();

    let is_mcmc = mcmc_visits_and_prior.is_some();

    // Build model rows (using exact log-space odds for BF_M — no premature +Inf at 1 - 1e-15!)
    let mut indexed_rows: Vec<(f64, BasModelRow)> = evaluated
        .into_iter()
        .enumerate()
        .map(|(idx, m)| {
            let pp = prior_probs[idx];
            let postp = post_probs[idx];
            let bf10 = if m.log_marg == null_log_marg {
                1.0
            } else if m.log_marg.is_finite() && null_log_marg.is_finite() {
                (m.log_marg - null_log_marg).exp()
            } else if !m.log_marg.is_finite() && m.log_marg.is_sign_negative() {
                0.0
            } else {
                f64::NAN
            };
            let bf_m = if m_count <= 1 || !log_prior_probs[idx].is_finite() {
                1.0
            } else {
                let log_other_prior = if is_mcmc {
                    if log_prior_probs[idx] < 0.0 {
                        log1mexp(-log_prior_probs[idx])
                    } else {
                        f64::NEG_INFINITY
                    }
                } else {
                    log_complement_norm_prob(&log_prior_probs, idx, log_prior_norm.is_finite())
                };
                let log_other_post =
                    log_complement_norm_prob(&log_post_probs, idx, log_post_norm.is_finite());
                if !log_other_prior.is_finite() {
                    1.0
                } else if !log_post_probs[idx].is_finite() {
                    0.0
                } else if !log_other_post.is_finite() {
                    f64::INFINITY
                } else {
                    let log_prior_odds = log_prior_probs[idx] - log_other_prior;
                    let log_post_odds = log_post_probs[idx] - log_other_post;
                    (log_post_odds - log_prior_odds).exp()
                }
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
            (
                log_post_probs[idx],
                BasModelRow {
                    predictors: m.predictors,
                    label,
                    prior_prob: pp,
                    post_prob: postp,
                    log_marg: m.log_marg,
                    bf10,
                    bf_m,
                    fit_stat: m.fit_stat,
                    shrinkage: m.shrinkage,
                    df_resid: m.df_resid,
                    cond_mean: m.cond_mean,
                    cond_sd: m.cond_sd,
                },
            )
        })
        .collect();

    // Sort by log posterior probability descending (preserves ordering even when post_prob underflows)
    indexed_rows.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.log_marg.total_cmp(&a.1.log_marg))
    });
    let rows: Vec<BasModelRow> = indexed_rows.into_iter().map(|(_, r)| r).collect();

    (rows, coeffs)
}

/// Lentz continued fraction for the incomplete beta function `I_x(a, b)`.
/// Returns `Some(cf)` upon convergence, `None` if fallback to `beta_reg` is needed.
#[inline]
fn cf_beta_fast(a: f64, b: f64, x: f64) -> Option<f64> {
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < 1e-30 {
        d = 1e-30;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=120 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        c = 1.0 + aa / c;
        if c.abs() < 1e-30 {
            c = 1e-30;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < 1e-30 {
            c = 1e-30;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-13 {
            return Some(h);
        }
    }
    None
}

/// Exact Student-t `(cdf, pdf)` using precomputed `log_c = ln Gamma((df+1)/2) - ln Gamma(df/2) - 0.5*ln(df*pi)`.
/// Avoids all `ln_gamma` calls inside the inner mixture loop and reuses `pdf` directly as the beta prefactor!
#[inline]
fn fast_t_cdf_and_pdf(z: f64, df: f64, log_c: f64) -> (f64, f64) {
    if z == 0.0 {
        return (0.5, log_c.exp());
    }
    let az = z.abs();
    let z2_df = (z * z) / df;
    let lp = log_c - 0.5 * (df + 1.0) * z2_df.ln_1p();
    let pdf = if lp < -740.0 { 0.0 } else { lp.exp() };

    // Exact Mills-ratio upper bound for df >= 2: 1 - F_df(|z|) <= ((z^2 + df) / ((df - 1)*|z|)) * pdf
    if df >= 2.0 && az > 1.0 && ((z * z + df) / ((df - 1.0) * az)) * pdf < 1e-13 {
        return (if z > 0.0 { 1.0 } else { 0.0 }, pdf);
    }

    let cdf = if z * z < df.min(12.0) {
        let y = z2_df / (1.0 + z2_df);
        if let Some(cf) = cf_beta_fast(0.5, 0.5 * df, y) {
            let half_mid = az * pdf * cf;
            if z > 0.0 { 0.5 + half_mid } else { 0.5 - half_mid }
        } else {
            let half_tail = 0.5 * beta_reg(0.5 * df, 0.5, 1.0 / (1.0 + z2_df));
            if z > 0.0 { 1.0 - half_tail } else { half_tail }
        }
    } else {
        let x = 1.0 / (1.0 + z2_df);
        if let Some(cf) = cf_beta_fast(0.5 * df, 0.5, x) {
            let tail = (az / df) * pdf * cf;
            if z > 0.0 { 1.0 - tail } else { tail }
        } else {
            let half_tail = 0.5 * beta_reg(0.5 * df, 0.5, x);
            if z > 0.0 { 1.0 - half_tail } else { half_tail }
        }
    };
    (cdf.clamp(0.0, 1.0), pdf)
}

/// Compute equal-tailed `[q_low, q_high]` of the BMA posterior mixture for column `col`.
// @method: reg-bma-mixture-ci
fn bma_mixture_ci(
    evaluated: &[EvaluatedModel],
    post_probs: &[f64],
    col: usize,
    alpha_tail: f64,
    post_mean: f64,
    post_sd: f64,
) -> (f64, f64) {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    let std_norm = Normal::new(0.0, 1.0).unwrap();

    // Cache `log_c(df)` across the at-most `p + 1` distinct residual df values
    let mut df_cache: Vec<(f64, f64)> = Vec::with_capacity(16);
    let mut get_log_c = |df: f64| -> f64 {
        if !df.is_finite() || df <= 0.0 {
            return 0.0;
        }
        for &(cached_df, cached_c) in &df_cache {
            if cached_df == df {
                return cached_c;
            }
        }
        let lc = ln_gamma(0.5 * df + 0.5)
            - ln_gamma(0.5 * df)
            - 0.5 * (df * std::f64::consts::PI).ln();
        df_cache.push((df, lc));
        lc
    };

    // Collect non-negligible mixture components (weight, mean, inv_sd, df_resid, log_c)
    let mut point_mass_zero = 0.0;
    let mut comps: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
    for (i, m) in evaluated.iter().enumerate() {
        let w = post_probs[i];
        if !w.is_finite() || w < 1e-14 {
            continue;
        }
        let included = col == 0 || m.mask[col - 1];
        if !included {
            point_mass_zero += w;
        } else if m.cond_mean[col].is_finite() && m.cond_sd[col].is_finite() {
            let sd = if m.cond_sd[col] <= 1e-15 {
                1e-12
            } else {
                m.cond_sd[col]
            };
            let lc = get_log_c(m.df_resid);
            comps.push((w, m.cond_mean[col], 1.0 / sd, m.df_resid, lc));
        }
    }

    let kept_sum: f64 = point_mass_zero + comps.iter().map(|&(w, _, _, _, _)| w).sum::<f64>();
    if comps.is_empty() || !kept_sum.is_finite() || kept_sum <= 0.0 {
        return (0.0, 0.0);
    }
    // Prune negligible tail components whose cumulative weight is < 1e-10 (preserves 9+ digit CIs)
    if comps.len() > 64 {
        comps.sort_by(|a, b| b.0.total_cmp(&a.0));
        let target_mass = (kept_sum - point_mass_zero) * (1.0 - 1e-10);
        let mut acc = 0.0;
        let mut keep = comps.len();
        for (idx, &(w, _, _, _, _)) in comps.iter().enumerate() {
            acc += w;
            if acc >= target_mass {
                keep = idx + 1;
                break;
            }
        }
        comps.truncate(keep);
    }
    let final_sum: f64 = point_mass_zero + comps.iter().map(|&(w, _, _, _, _)| w).sum::<f64>();
    point_mass_zero /= final_sum;
    for c in &mut comps {
        c.0 /= final_sum;
    }

    let cdf_and_pdf_cont = |x: f64| -> (f64, f64) {
        let mut cdf_tot = 0.0;
        let mut pdf_tot = 0.0;
        for &(w, mu, inv_sd, df, log_c) in &comps {
            let z = (x - mu) * inv_sd;
            let (p, d) = if df.is_finite() && df > 0.0 {
                fast_t_cdf_and_pdf(z, df, log_c)
            } else if z < -9.5 {
                (0.0, 0.0)
            } else if z > 9.5 {
                (1.0, 0.0)
            } else {
                (std_norm.cdf(z), (-0.5 * z * z).exp() * INV_SQRT_2PI)
            };
            cdf_tot += w * p;
            pdf_tot += w * d * inv_sd;
        }
        (cdf_tot, pdf_tot)
    };

    let (c0, _) = cdf_and_pdf_cont(0.0);

    let quantile = |q: f64| -> f64 {
        if point_mass_zero > 0.0 && q >= c0 && q <= c0 + point_mass_zero {
            return 0.0;
        }
        // Solve smooth continuous equation `cdf_cont(x) == target` with ZERO jump discontinuity at x = 0!
        let (target, mut lo, mut hi, mut f_lo_known, mut f_hi_known) = if point_mass_zero > 0.0 {
            let scale = post_sd.max(1e-3);
            if q < c0 {
                // Root strictly in (-inf, 0)
                (q, post_mean.min(0.0) - 4.0 * scale, 0.0, None, Some(c0 - q))
            } else {
                // Root strictly in (0, +inf)
                let t = q - point_mass_zero;
                (t, 0.0, post_mean.max(0.0) + 4.0 * scale, Some(c0 - t), None)
            }
        } else {
            let scale = post_sd.max(1e-3);
            (q, post_mean - 4.0 * scale, post_mean + 4.0 * scale, None, None)
        };

        let scale = post_sd.max(1e-3);
        let mut f_lo = match f_lo_known.take() {
            Some(v) => v,
            None => cdf_and_pdf_cont(lo).0 - target,
        };
        for _ in 0..30 {
            if f_lo <= 0.0 {
                break;
            }
            lo -= 4.0 * (hi - lo).max(scale);
            f_lo = cdf_and_pdf_cont(lo).0 - target;
        }
        let mut f_hi = match f_hi_known.take() {
            Some(v) => v,
            None => cdf_and_pdf_cont(hi).0 - target,
        };
        for _ in 0..30 {
            if f_hi >= 0.0 {
                break;
            }
            hi += 4.0 * (hi - lo).max(scale);
            f_hi = cdf_and_pdf_cont(hi).0 - target;
        }

        // Safeguarded Newton-bisection (rtsafe) on smooth continuous mixture CDF (~3-5 iters to 1e-10!)
        let mut x = if (f_hi - f_lo).abs() > 1e-15 {
            let sec = (lo * f_hi - hi * f_lo) / (f_hi - f_lo);
            if sec > lo && sec < hi {
                sec
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        let mut prev_step = (hi - lo).abs();
        for iter in 0..40 {
            let tol = 1e-10 * (1.0 + lo.abs() + hi.abs());
            if (hi - lo) <= tol {
                return 0.5 * (lo + hi);
            }
            let (cx, px) = cdf_and_pdf_cont(x);
            let fx = cx - target;
            if fx.abs() <= 1e-10 {
                return x;
            }
            if fx < 0.0 {
                lo = x;
            } else {
                hi = x;
            }
            let cand = if px > 1e-15 {
                x - fx / px
            } else {
                f64::NAN
            };
            let step = (cand - x).abs();
            let next = if cand.is_finite()
                && cand > lo
                && cand < hi
                && (iter == 0 || 2.0 * step <= prev_step || step <= tol * 10.0)
            {
                cand
            } else {
                0.5 * (lo + hi)
            };
            prev_step = (next - x).abs().max(tol);
            x = next;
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
    // @method: reg-term-space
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

    /// Exact full-space model prior normalization `log_z` and per-column `(log_p_in, log_p_ex)`
    /// respecting grouped terms, forced predictors, and strong marginal heredity constraints.
    // @method: reg-exact-prior-summary
    pub fn exact_prior_summary(&self, model_prior: &BasModelPrior) -> FullPriorSummary {
        let pf = self.p_free();
        if pf == 0 {
            return FullPriorSummary {
                log_z: 0.0,
                col_log_prior: vec![(0.0, f64::NEG_INFINITY); self.p],
            };
        }

        #[inline]
        fn ln_binom(n: usize, k: usize) -> f64 {
            if k > n {
                return f64::NEG_INFINITY;
            }
            ln_gamma((n + 1) as f64) - ln_gamma((k + 1) as f64) - ln_gamma((n - k + 1) as f64)
        }

        fn convolve_log_poly(a: &[f64], b: &[f64]) -> Vec<f64> {
            let mut out = vec![f64::NEG_INFINITY; a.len() + b.len() - 1];
            for (i, &va) in a.iter().enumerate() {
                if !va.is_finite() {
                    continue;
                }
                for (j, &vb) in b.iter().enumerate() {
                    if !vb.is_finite() {
                        continue;
                    }
                    out[i + j] = log_add_exp(out[i + j], va + vb);
                }
            }
            out
        }

        // Build free-unit parent graph (parents among free units only; fixed parents are always included)
        let mut unit_parents: Vec<Vec<usize>> = vec![Vec::new(); pf];
        let mut has_free_edges = false;
        for (ui, unit) in self.free_units.iter().enumerate() {
            for &col in unit {
                for &pa_col in &self.parents[col] {
                    if let Some(pa_u) = self.col_to_free_unit[pa_col] {
                        if pa_u != ui && !unit_parents[ui].contains(&pa_u) {
                            unit_parents[ui].push(pa_u);
                            has_free_edges = true;
                        }
                    }
                }
            }
        }

        // Fast exact O(p_free) closed form when no heredity edges exist among free units
        if !has_free_edges {
            let mut tot_terms = Vec::with_capacity(pf + 1);
            let mut in_terms = Vec::with_capacity(pf);
            let mut ex_terms = Vec::with_capacity(pf);
            for k in 0..=pf {
                let lpk = model_prior.log_prior(k, pf);
                tot_terms.push(ln_binom(pf, k) + lpk);
                if k >= 1 {
                    in_terms.push(ln_binom(pf - 1, k - 1) + lpk);
                }
                if k < pf {
                    ex_terms.push(ln_binom(pf - 1, k) + lpk);
                }
            }
            let log_z = logsumexp(&tot_terms);
            let log_p_in_free = (logsumexp(&in_terms) - log_z).min(0.0);
            let log_p_ex_free = (logsumexp(&ex_terms) - log_z).min(0.0);
            let col_log_prior = (0..self.p)
                .map(|j| {
                    if self.col_to_free_unit[j].is_some() {
                        (log_p_in_free, log_p_ex_free)
                    } else {
                        (0.0, f64::NEG_INFINITY)
                    }
                })
                .collect();
            return FullPriorSummary {
                log_z,
                col_log_prior,
            };
        }

        // Connected-component exact hereditary subset DP convolution
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); pf];
        for (ui, pas) in unit_parents.iter().enumerate() {
            for &pa in pas {
                adj[ui].push(pa);
                adj[pa].push(ui);
            }
        }
        let mut comp_id = vec![usize::MAX; pf];
        let mut comps: Vec<Vec<usize>> = Vec::new();
        for start in 0..pf {
            if comp_id[start] != usize::MAX {
                continue;
            }
            let cid = comps.len();
            let mut stack = vec![start];
            comp_id[start] = cid;
            let mut nodes = Vec::new();
            while let Some(u) = stack.pop() {
                nodes.push(u);
                for &nb in &adj[u] {
                    if comp_id[nb] == usize::MAX {
                        comp_id[nb] = cid;
                        stack.push(nb);
                    }
                }
            }
            comps.push(nodes);
        }

        let max_comp = comps.iter().map(|c| c.len()).max().unwrap_or(0);
        if max_comp <= 18 {
            let n_comps = comps.len();
            let mut comp_tot: Vec<Vec<f64>> = Vec::with_capacity(n_comps);
            let mut comp_in: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n_comps);
            let mut comp_ex: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n_comps);

            for nodes in &comps {
                let mc = nodes.len();
                let mut local_idx = vec![usize::MAX; pf];
                for (li, &u) in nodes.iter().enumerate() {
                    local_idx[u] = li;
                }
                let mut local_pa_mask = vec![0usize; mc];
                for (li, &u) in nodes.iter().enumerate() {
                    let mut m = 0usize;
                    for &pa in &unit_parents[u] {
                        m |= 1usize << local_idx[pa];
                    }
                    local_pa_mask[li] = m;
                }
                let mut cnt_tot = vec![0usize; mc + 1];
                let mut cnt_in = vec![vec![0usize; mc + 1]; mc];
                let mut cnt_ex = vec![vec![0usize; mc + 1]; mc];
                for bits in 0..(1usize << mc) {
                    let mut ok = true;
                    for li in 0..mc {
                        if ((bits >> li) & 1 == 1) && (bits & local_pa_mask[li]) != local_pa_mask[li]
                        {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        let kc = bits.count_ones() as usize;
                        cnt_tot[kc] += 1;
                        for li in 0..mc {
                            if (bits >> li) & 1 == 1 {
                                cnt_in[li][kc] += 1;
                            } else {
                                cnt_ex[li][kc] += 1;
                            }
                        }
                    }
                }
                let to_log = |v: &[usize]| -> Vec<f64> {
                    v.iter()
                        .map(|&c| {
                            if c > 0 {
                                (c as f64).ln()
                            } else {
                                f64::NEG_INFINITY
                            }
                        })
                        .collect()
                };
                comp_tot.push(to_log(&cnt_tot));
                comp_in.push(cnt_in.iter().map(|v| to_log(v)).collect());
                comp_ex.push(cnt_ex.iter().map(|v| to_log(v)).collect());
            }

            // Prefix and suffix convolutions so each component's complement poly is O(n_comps)
            let mut prefix: Vec<Vec<f64>> = Vec::with_capacity(n_comps + 1);
            prefix.push(vec![0.0]);
            for c in 0..n_comps {
                let next = convolve_log_poly(&prefix[c], &comp_tot[c]);
                prefix.push(next);
            }
            let mut suffix: Vec<Vec<f64>> = vec![vec![0.0]; n_comps + 1];
            for c in (0..n_comps).rev() {
                suffix[c] = convolve_log_poly(&comp_tot[c], &suffix[c + 1]);
            }

            let tot_poly = &prefix[n_comps];
            let weight_poly = |poly: &[f64]| -> f64 {
                let terms: Vec<f64> = poly
                    .iter()
                    .enumerate()
                    .filter(|&(_, &lv)| lv.is_finite())
                    .map(|(k, &lv)| lv + model_prior.log_prior(k, pf))
                    .collect();
                logsumexp(&terms)
            };
            let log_z = weight_poly(tot_poly);

            let mut unit_lp = vec![(0.0, f64::NEG_INFINITY); pf];
            for c in 0..n_comps {
                let other = convolve_log_poly(&prefix[c], &suffix[c + 1]);
                for (li, &u) in comps[c].iter().enumerate() {
                    let pin_poly = convolve_log_poly(&other, &comp_in[c][li]);
                    let pex_poly = convolve_log_poly(&other, &comp_ex[c][li]);
                    let lpi = (weight_poly(&pin_poly) - log_z).min(0.0);
                    let lpe = (weight_poly(&pex_poly) - log_z).min(0.0);
                    unit_lp[u] = (lpi, lpe);
                }
            }
            let col_log_prior = (0..self.p)
                .map(|j| match self.col_to_free_unit[j] {
                    Some(u) => unit_lp[u],
                    None => (0.0, f64::NEG_INFINITY),
                })
                .collect();
            return FullPriorSummary {
                log_z,
                col_log_prior,
            };
        }

        // Fallback for giant (>18-unit) tightly coupled hereditary DAGs: pure-prior reversible MC3
        let n_chains = 4usize;
        let burnin = 1000usize;
        let steps = 5000usize;
        let mut counts = vec![0usize; pf];
        let total = n_chains * steps;
        for c in 0..n_chains {
            let mut rng = StdRng::seed_from_u64(0xB450_1337_u64.wrapping_add(c as u64));
            let mut cur = self.fixed_mask.clone();
            let mut cur_lp = model_prior.log_prior(0, pf);
            for step in 0..(burnin + steps) {
                let mut prop = cur.clone();
                let ui = rng.gen_range(0..pf);
                let on = !prop[self.free_units[ui][0]];
                for &col in &self.free_units[ui] {
                    prop[col] = on;
                }
                if self.is_hereditary(&prop) {
                    let prop_lp = model_prior.log_prior(self.k_free(&prop), pf);
                    let la = prop_lp - cur_lp;
                    if la >= 0.0 || rng.gen::<f64>().ln() < la {
                        cur = prop;
                        cur_lp = prop_lp;
                    }
                }
                if step >= burnin {
                    for (u, unit) in self.free_units.iter().enumerate() {
                        if cur[unit[0]] {
                            counts[u] += 1;
                        }
                    }
                }
            }
        }
        // Approximate log_z via unconstrained upper bound; col_log_prior directly from prior MC3
        let mut tot_terms = Vec::with_capacity(pf + 1);
        for k in 0..=pf {
            tot_terms.push(ln_binom(pf, k) + model_prior.log_prior(k, pf));
        }
        let log_z = logsumexp(&tot_terms);
        let col_log_prior = (0..self.p)
            .map(|j| match self.col_to_free_unit[j] {
                Some(u) => {
                    let vin = counts[u];
                    let vex = total.saturating_sub(vin);
                    let lpi = if vin > 0 { ((vin as f64) / (total as f64)).ln() } else { f64::NEG_INFINITY };
                    let lpe = if vex > 0 { ((vex as f64) / (total as f64)).ln() } else { f64::NEG_INFINITY };
                    (lpi, lpe)
                }
                None => (0.0, f64::NEG_INFINITY),
            })
            .collect();
        FullPriorSummary {
            log_z,
            col_log_prior,
        }
    }
}
