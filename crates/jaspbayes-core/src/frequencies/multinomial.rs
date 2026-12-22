//! Exact Bayesian Multinomial Test (Dirichlet-Multinomial conjugate model).
//!
//! Matches JASP's `jaspFrequencies::MultinomialTestBayesian` (`.multBayesBfEquality`).

use serde::{Deserialize, Serialize};
use statrs::distribution::{Beta, ContinuousCDF};
use statrs::function::gamma::ln_gamma;

use crate::error::{BfError, Result};

/// Marginal posterior summary for a single multinomial category.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultinomialCategorySummary {
    pub observed: usize,
    pub expected: f64,
    pub observed_prop: f64,
    pub expected_prop: f64,
    pub post_mean_prop: f64,
    pub ci_lower_prop: f64,
    pub ci_upper_prop: f64,
}

/// Result of an exact Bayesian Multinomial test.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultinomialResult {
    pub total_count: usize,
    pub log_bf10: f64,
    pub bf10: f64,
    pub bf01: f64,
    pub categories: Vec<MultinomialCategorySummary>,
    pub ci_level: f64,
}

/// Compute exact Bayesian Multinomial test `BF10` comparing point null `theta = thetas`
/// (automatically normalized to sum to 1) against `theta ~ Dirichlet(alphas)`.
// @method: freq-multinomial-bf
pub fn multinomial_bf(
    counts: &[usize],
    alphas: &[f64],
    thetas: &[f64],
    ci_level: f64,
) -> Result<MultinomialResult> {
    let k = counts.len();
    if k < 2 {
        return Err(BfError::InsufficientData(
            "Multinomial test requires at least 2 categories".into(),
        ));
    }
    if alphas.len() != k || thetas.len() != k {
        return Err(BfError::InvalidInput(
            "counts, alphas, and thetas must have the same length".into(),
        ));
    }
    if alphas.iter().any(|&a| a <= 0.0 || !a.is_finite()) {
        return Err(BfError::InvalidInput(
            "Dirichlet prior alphas must be positive and finite".into(),
        ));
    }
    let theta_sum: f64 = thetas.iter().sum();
    if theta_sum <= 0.0
        || !theta_sum.is_finite()
        || thetas.iter().any(|&t| t < 0.0 || !t.is_finite())
    {
        return Err(BfError::InvalidInput(
            "Null hypothesis weights thetas must be non-negative with positive sum".into(),
        ));
    }
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(BfError::InvalidInput("ci_level must be in (0, 1)".into()));
    }

    let probs: Vec<f64> = thetas.iter().map(|&t| t / theta_sum).collect();
    let total_count: usize = counts.iter().sum();
    if total_count == 0 {
        return Err(BfError::InsufficientData("Total count must be >= 1".into()));
    }
    let n = total_count as f64;

    let sum_a: f64 = alphas.iter().sum();
    let sum_xa: f64 = alphas
        .iter()
        .zip(counts.iter())
        .map(|(&a, &c)| a + c as f64)
        .sum();

    let lbeta_a: f64 = alphas.iter().map(|&a| ln_gamma(a)).sum::<f64>() - ln_gamma(sum_a);
    let lbeta_xa: f64 = alphas
        .iter()
        .zip(counts.iter())
        .map(|(&a, &c)| ln_gamma(a + c as f64))
        .sum::<f64>()
        - ln_gamma(sum_xa);

    let mut log_lik_h0 = 0.0;
    for (&c, &p) in counts.iter().zip(probs.iter()) {
        if c > 0 {
            if p <= 0.0 {
                log_lik_h0 = f64::NEG_INFINITY;
                break;
            }
            log_lik_h0 += (c as f64) * p.ln();
        }
    }

    let log_bf10 = (lbeta_xa - lbeta_a) - log_lik_h0;
    let alpha_tail = 0.5 * (1.0 - ci_level);

    let mut categories = Vec::with_capacity(k);
    for i in 0..k {
        let ai = alphas[i] + counts[i] as f64;
        let bi: f64 = (0..k)
            .filter(|&j| j != i)
            .map(|j| alphas[j] + counts[j] as f64)
            .sum();
        let dist = Beta::new(ai, bi)
            .map_err(|e| BfError::Numerical(format!("Invalid marginal Beta: {e}")))?;
        categories.push(MultinomialCategorySummary {
            observed: counts[i],
            expected: n * probs[i],
            observed_prop: (counts[i] as f64) / n,
            expected_prop: probs[i],
            post_mean_prop: ai / sum_xa,
            ci_lower_prop: dist.inverse_cdf(alpha_tail),
            ci_upper_prop: dist.inverse_cdf(1.0 - alpha_tail),
        });
    }

    Ok(MultinomialResult {
        total_count,
        log_bf10,
        bf10: log_bf10.exp(),
        bf01: (-log_bf10).exp(),
        categories,
        ci_level,
    })
}
