//! Bayesian Correlation Tests (`bstats` / `jaspRegression::CorrelationBayesian` equivalent):
//!
//! - Exact Bayesian Pearson's `r` (Jeffreys, 1961; Ly, Verhagen, & Wagenmakers, 2016)
//! - Exact Bayesian Kendall's `tau` (van Doorn, Ly, Marsman, & Wagenmakers, 2018)
//! - Parallel Latent-Normal Gibbs Bayesian Spearman's `rho` (van Doorn et al., 2020)

pub mod kendall;
pub mod pearson;
pub mod spearman;

use serde::{Deserialize, Serialize};

pub use kendall::{
    kendall_bf, kendall_bf_from_stat, kendall_robustness_curve, kendall_sequential_at,
    kendall_tau_b,
};
pub use pearson::{
    pearson_bf, pearson_bf_from_stat, pearson_r, pearson_robustness_curve, pearson_sequential,
    pearson_sequential_at,
};
pub use spearman::{spearman_bf, spearman_rho, SpearmanResult};

/// Result of a Bayesian Pearson or Kendall correlation test.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorrelationResult {
    /// Sample correlation statistic (`r` or `tau`).
    pub stat: f64,
    pub n: usize,
    /// Stretched-Beta prior width `kappa` (`alpha = beta = 1 / kappa`; `kappa = 1` is uniform on `(-1, 1)`).
    pub kappa: f64,
    pub log_bf10: f64,
    pub bf10: f64,
    pub bf01: f64,
    pub post_median: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub ci_level: f64,
}
