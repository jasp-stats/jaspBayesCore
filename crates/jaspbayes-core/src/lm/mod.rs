pub mod anova;
pub mod gibbs;
pub mod integrand;
pub mod integrate;

use serde::{Deserialize, Serialize};

/// Integration strategy for `lmBF` marginal likelihoods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IntegrationMethod {
    /// Automatic: 1D exact Gauss-Kronrod quadrature; multi-D Laplace-centered RQMC Student-t importance sampling.
    Auto,
    /// Fast Laplace approximation around the mode of `log h(g) + log p(g)`.
    Laplace,
}

/// Configuration for evaluating a single linear model Bayes factor (`lmBF`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LmBfConfig {
    pub method: IntegrationMethod,
    /// Number of importance sampling draws for multi-dimensional integrals (default: 10_000).
    pub iterations: usize,
    /// Deterministic RNG seed for RQMC shifts.
    pub seed: u64,
}

impl Default for LmBfConfig {
    fn default() -> Self {
        Self {
            method: IntegrationMethod::Auto,
            iterations: 10_000,
            seed: 42,
        }
    }
}

/// Result of computing a single linear model Bayes factor against the intercept-only null model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LmBfResult {
    /// Natural log of BF10 against the intercept-only null model.
    pub log_bf10: f64,
    /// Proportional (relative) error estimate (e.g., `0.01` means 1% error; `NaN` for Laplace).
    pub rel_error: f64,
    /// Which fast path / integration backend was used.
    pub backend: String,
}

/// Prior distribution over candidate models in Bayesian ANOVA.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ModelPrior {
    /// Equal prior probability `1 / M` for all models.
    Uniform,
    /// Beta-Binomial(alpha, beta) on the number of included non-nuisance terms.
    BetaBinomial { alpha: f64, beta: f64 },
    /// Independent Bernoulli(p) inclusion probability per term (renormalized over valid models).
    Bernoulli { p: f64 },
}

impl Default for ModelPrior {
    fn default() -> Self {
        Self::Uniform
    }
}

/// Configuration for a full Bayesian ANOVA / ANCOVA / RM-ANOVA analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnovaConfig {
    pub model_prior: ModelPrior,
    pub enforce_marginality: bool,
    pub lm_config: LmBfConfig,
}

impl Default for AnovaConfig {
    fn default() -> Self {
        Self {
            model_prior: ModelPrior::Uniform,
            enforce_marginality: true,
            lm_config: LmBfConfig::default(),
        }
    }
}

/// One row of the Bayesian ANOVA Model Comparison table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelComparisonRow {
    pub label: String,
    pub term_indices: Vec<usize>,
    pub prior_prob: f64,
    pub post_prob: f64,
    /// Model Bayes factor `BF_M = [P(M|data) / (1 - P(M|data))] / [P(M) / (1 - P(M))]`.
    pub bf_m: f64,
    /// Log BF10 relative to the null model (including nuisance terms).
    pub log_bf10: f64,
    pub bf10: f64,
    /// Relative integration error (percent = rel_error * 100).
    pub rel_error: f64,
}

/// One row of the Analysis of Effects table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EffectsRow {
    pub effect: String,
    pub p_incl: f64,
    pub p_excl: f64,
    pub p_incl_data: f64,
    pub p_excl_data: f64,
    pub bf_incl: f64,
}

/// One row of a Post-Hoc Comparisons table (with Westfall-Johnson-Utts multiplicity correction).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostHocRow {
    pub level_1: String,
    pub level_2: String,
    pub prior_odds: f64,
    pub post_odds: f64,
    pub log_bf10_uncorrected: f64,
    pub bf10_uncorrected: f64,
    pub rel_error: f64,
}

/// Complete output of a Bayesian ANOVA / ANCOVA / RM-ANOVA run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnovaResult {
    pub models: Vec<ModelComparisonRow>,
    pub effects_all_models: Vec<EffectsRow>,
    pub effects_matched_models: Vec<EffectsRow>,
}

/// Posterior summary for one parameter (mean, sd, median, equal-tailed credible interval).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParameterSummary {
    pub name: String,
    pub mean: f64,
    pub sd: f64,
    pub median: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
}

/// Posterior samples and summaries returned by the parallel Gibbs sampler.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PosteriorResult {
    pub summaries: Vec<ParameterSummary>,
    pub r_squared_mean: f64,
    pub r_squared_sd: f64,
    pub r_squared_ci_lower: f64,
    pub r_squared_ci_upper: f64,
    pub n_samples: usize,
    /// Sorted posterior `R^2` draws across all chains (used for exact empirical BMA mixing).
    #[serde(default)]
    pub r_squared_draws: Vec<f64>,
    /// Sorted posterior draws per parameter `(name, sorted_draws)` (used for exact empirical BMA mixing).
    #[serde(default)]
    pub param_draws: Vec<(String, Vec<f64>)>,
}
