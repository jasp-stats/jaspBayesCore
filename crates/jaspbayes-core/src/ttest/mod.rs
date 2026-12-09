pub mod equivalence;
pub mod informed;
pub mod jzs;
pub mod wilcoxon;

use serde::{Deserialize, Serialize};

/// Hypothesis direction for Bayesian t-tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Alternative {
    /// Two-sided: delta != 0
    TwoSided,
    /// One-sided right: delta > 0
    Greater,
    /// One-sided left: delta < 0
    Less,
}

/// Prior specification on standardized effect size `delta`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum EffectSizePrior {
    /// Default zero-centered Cauchy(0, r). Standard JASP default is `r = sqrt(2)/2 ≈ 0.70710678`.
    DefaultCauchy { rscale: f64 },
    /// Informed Cauchy(location, scale).
    InformedCauchy { location: f64, scale: f64 },
    /// Informed location-scale Student-t(location, scale, df).
    InformedT { location: f64, scale: f64, df: f64 },
    /// Informed Normal(mean, sd).
    InformedNormal { mean: f64, sd: f64 },
}

impl Default for EffectSizePrior {
    fn default() -> Self {
        Self::DefaultCauchy {
            rscale: std::f64::consts::FRAC_1_SQRT_2,
        }
    }
}

/// Result of a parametric Bayesian t-test.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TTestResult {
    /// Natural logarithm of BF10.
    pub log_bf10: f64,
    /// Bayes factor BF10 = exp(log_bf10).
    pub bf10: f64,
    /// Bayes factor BF01 = exp(-log_bf10).
    pub bf01: f64,
    /// Relative integration error estimate (e.g. 1e-10 for 1D quadrature).
    pub rel_error: f64,
    /// Classical Student t-statistic.
    pub t_stat: f64,
    /// Degrees of freedom.
    pub df: f64,
    /// Effective sample size (`n` for 1-sample/paired, `n1*n2/(n1+n2)` for independent).
    pub n_eff: f64,
}

/// Exact posterior summary for standardized effect size `delta`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PosteriorSummary {
    pub median: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub ci_level: f64,
}

/// Full prior & posterior density curve, Savage-Dickey densities at `delta = 0`,
/// and exact posterior median / equal-tailed credible interval for `delta`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PosteriorCurve {
    pub median: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub ci_level: f64,
    /// Prior density evaluated at `delta = 0` (renormalized for one-sided hypotheses).
    pub prior_at_zero: f64,
    /// Posterior density evaluated at `delta = 0` (renormalized for one-sided hypotheses).
    /// Satisfies the Savage-Dickey ratio `prior_at_zero / posterior_at_zero == BF10`.
    pub posterior_at_zero: f64,
    /// Evaluation grid over standardized effect size `delta`.
    pub x: Vec<f64>,
    /// Prior density values at `x`.
    pub prior_density: Vec<f64>,
    /// Posterior density values at `x`.
    pub posterior_density: Vec<f64>,
}

/// Result of a Bayesian Wilcoxon / Mann-Whitney rank test.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WilcoxonResult {
    pub log_bf10: f64,
    pub bf10: f64,
    pub bf01: f64,
    /// Mann-Whitney U / Wilcoxon W statistic.
    pub w_stat: f64,
    /// Gelman-Rubin convergence diagnostic across chains.
    pub r_hat: f64,
    pub median: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
}
