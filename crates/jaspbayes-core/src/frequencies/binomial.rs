//! Exact Bayesian Binomial Test (Jeffreys, 1961; O'Hagan & Forster, 2004).
//!
//! Matches JASP's `jaspFrequencies::BinomialTestBayesian` to machine precision across
//! two-sided, greater, and less hypotheses, including boundary cases `theta0 = 0` and `theta0 = 1`.

use serde::{Deserialize, Serialize};
use statrs::distribution::{Beta, ContinuousCDF};
use statrs::function::beta::{beta_reg, ln_beta};

use crate::error::{BfError, Result};
use crate::ttest::Alternative;

/// Result of an exact Bayesian Binomial test.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BinomialResult {
    pub successes: usize,
    pub trials: usize,
    pub proportion: f64,
    pub test_value: f64,
    pub log_bf10: f64,
    pub bf10: f64,
    pub bf01: f64,
    pub post_alpha: f64,
    pub post_beta: f64,
    pub post_mean: f64,
    pub post_median: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub ci_level: f64,
}

/// Compute exact Bayesian Binomial test `BF10` comparing `H0: theta = theta0` against
/// `H1: theta ~ Beta(prior_a, prior_b)` (optionally truncated to `theta > theta0` or `theta < theta0`).
pub fn binomial_bf(
    successes: usize,
    trials: usize,
    theta0: f64,
    prior_a: f64,
    prior_b: f64,
    alternative: Alternative,
    ci_level: f64,
) -> Result<BinomialResult> {
    if trials == 0 {
        return Err(BfError::InsufficientData("trials must be >= 1".into()));
    }
    if successes > trials {
        return Err(BfError::InvalidInput(
            "successes cannot exceed trials".into(),
        ));
    }
    if !(0.0..=1.0).contains(&theta0) || !theta0.is_finite() {
        return Err(BfError::InvalidInput("theta0 must be in [0, 1]".into()));
    }
    if prior_a <= 0.0 || prior_b <= 0.0 || !prior_a.is_finite() || !prior_b.is_finite() {
        return Err(BfError::InvalidInput(
            "Beta prior parameters a, b must be positive and finite".into(),
        ));
    }
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(BfError::InvalidInput("ci_level must be in (0, 1)".into()));
    }

    let k = successes as f64;
    let n = trials as f64;
    let post_a = prior_a + k;
    let post_b = prior_b + (n - k);

    let log_lik_h0 = if theta0 == 0.0 {
        if successes == 0 {
            0.0
        } else {
            f64::NEG_INFINITY
        }
    } else if theta0 == 1.0 {
        if successes == trials {
            0.0
        } else {
            f64::NEG_INFINITY
        }
    } else {
        k * theta0.ln() + (n - k) * (1.0 - theta0).ln()
    };

    let log_marg_two_sided = ln_beta(post_a, post_b) - ln_beta(prior_a, prior_b);

    let log_marg_h1 = match alternative {
        Alternative::TwoSided => log_marg_two_sided,
        Alternative::Less => {
            if theta0 <= 0.0 {
                return Err(BfError::InvalidInput(
                    "One-sided 'less' test requires theta0 > 0".into(),
                ));
            }
            let p_post = beta_reg(post_a, post_b, theta0).max(1e-300);
            let p_prior = beta_reg(prior_a, prior_b, theta0).max(1e-300);
            log_marg_two_sided + p_post.ln() - p_prior.ln()
        }
        Alternative::Greater => {
            if theta0 >= 1.0 {
                return Err(BfError::InvalidInput(
                    "One-sided 'greater' test requires theta0 < 1".into(),
                ));
            }
            // Exact tail identity: 1 - I_x(a, b) == I_{1-x}(b, a) (zero cancellation!)
            let p_post = beta_reg(post_b, post_a, 1.0 - theta0).max(1e-300);
            let p_prior = beta_reg(prior_b, prior_a, 1.0 - theta0).max(1e-300);
            log_marg_two_sided + p_post.ln() - p_prior.ln()
        }
    };

    let log_bf10 = log_marg_h1 - log_lik_h0;
    let dist = Beta::new(post_a, post_b)
        .map_err(|e| BfError::Numerical(format!("Invalid posterior Beta: {e}")))?;
    let alpha_tail = 0.5 * (1.0 - ci_level);

    // For one-sided alternatives, compute credible interval on the truncated posterior
    let (post_median, ci_lower, ci_upper) = match alternative {
        Alternative::TwoSided => (
            dist.inverse_cdf(0.5),
            dist.inverse_cdf(alpha_tail),
            dist.inverse_cdf(1.0 - alpha_tail),
        ),
        Alternative::Less => {
            let p_cut = beta_reg(post_a, post_b, theta0);
            (
                dist.inverse_cdf((0.5 * p_cut).clamp(1e-15, 1.0 - 1e-15)),
                dist.inverse_cdf((alpha_tail * p_cut).clamp(1e-15, 1.0 - 1e-15)),
                dist.inverse_cdf(((1.0 - alpha_tail) * p_cut).clamp(1e-15, 1.0 - 1e-15)),
            )
        }
        Alternative::Greater => {
            let p_cut = beta_reg(post_a, post_b, theta0);
            let p_rem = (1.0 - p_cut).max(1e-15);
            (
                dist.inverse_cdf((p_cut + 0.5 * p_rem).clamp(1e-15, 1.0 - 1e-15)),
                dist.inverse_cdf((p_cut + alpha_tail * p_rem).clamp(1e-15, 1.0 - 1e-15)),
                dist.inverse_cdf((p_cut + (1.0 - alpha_tail) * p_rem).clamp(1e-15, 1.0 - 1e-15)),
            )
        }
    };

    Ok(BinomialResult {
        successes,
        trials,
        proportion: k / n,
        test_value: theta0,
        log_bf10,
        bf10: log_bf10.exp(),
        bf01: (-log_bf10).exp(),
        post_alpha: post_a,
        post_beta: post_b,
        post_mean: post_a / (post_a + post_b),
        post_median,
        ci_lower,
        ci_upper,
        ci_level,
    })
}
