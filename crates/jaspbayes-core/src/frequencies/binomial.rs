//! Exact Bayesian Binomial Test (Jeffreys, 1961; O'Hagan & Forster, 2004).
//!
//! Matches JASP's `jaspFrequencies::BinomialTestBayesian` to machine precision across
//! two-sided, greater, and less hypotheses, including boundary cases `theta0 = 0` and `theta0 = 1`.

use serde::{Deserialize, Serialize};
use statrs::distribution::{Beta, ContinuousCDF};
use statrs::function::beta::ln_beta;

use crate::error::{BfError, Result};
use crate::math::special::{inv_log_beta_cdf, log_pbeta_pair};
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
// @method: freq-binomial-bf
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
        k * theta0.ln() + (n - k) * (-theta0).ln_1p()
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
            let log_p_post = log_pbeta_pair(theta0, 1.0 - theta0, post_a, post_b);
            let log_p_prior = log_pbeta_pair(theta0, 1.0 - theta0, prior_a, prior_b);
            log_marg_two_sided + log_p_post - log_p_prior
        }
        Alternative::Greater => {
            if theta0 >= 1.0 {
                return Err(BfError::InvalidInput(
                    "One-sided 'greater' test requires theta0 < 1".into(),
                ));
            }
            // Exact tail identity in log-space: 1 - I_x(a, b) == I_{1-x}(b, a)
            let log_p_post = log_pbeta_pair(1.0 - theta0, theta0, post_b, post_a);
            let log_p_prior = log_pbeta_pair(1.0 - theta0, theta0, prior_b, prior_a);
            log_marg_two_sided + log_p_post - log_p_prior
        }
    };

    let log_bf10 = log_marg_h1 - log_lik_h0;
    let dist = Beta::new(post_a, post_b)
        .map_err(|e| BfError::Numerical(format!("Invalid posterior Beta: {e}")))?;
    let alpha_tail = 0.5 * (1.0 - ci_level);
    let unc_mean = post_a / (post_a + post_b);

    // For one-sided alternatives, compute exact truncated posterior mean and credible interval in log-space
    let (post_mean, post_median, ci_lower, ci_upper) = match alternative {
        Alternative::TwoSided => (
            unc_mean,
            dist.inverse_cdf(0.5),
            dist.inverse_cdf(alpha_tail),
            dist.inverse_cdf(1.0 - alpha_tail),
        ),
        Alternative::Less => {
            let log_cut = log_pbeta_pair(theta0, 1.0 - theta0, post_a, post_b);
            let log_num = log_pbeta_pair(theta0, 1.0 - theta0, post_a + 1.0, post_b);
            let mean_t = (unc_mean.ln() + log_num - log_cut).exp().clamp(0.0, theta0);
            (
                mean_t,
                inv_log_beta_cdf(0.5_f64.ln() + log_cut, post_a, post_b).clamp(0.0, theta0),
                inv_log_beta_cdf(alpha_tail.ln() + log_cut, post_a, post_b).clamp(0.0, theta0),
                inv_log_beta_cdf((1.0 - alpha_tail).ln() + log_cut, post_a, post_b)
                    .clamp(0.0, theta0),
            )
        }
        Alternative::Greater => {
            // Solve for complement y = 1 - theta in [0, 1 - theta0] via reflected Beta(post_b, post_a)
            let log_rem = log_pbeta_pair(1.0 - theta0, theta0, post_b, post_a);
            let log_num = log_pbeta_pair(1.0 - theta0, theta0, post_b, post_a + 1.0);
            let mean_t = (unc_mean.ln() + log_num - log_rem).exp().clamp(theta0, 1.0);
            let q_gt = |q: f64| -> f64 {
                let y = inv_log_beta_cdf((1.0 - q).ln() + log_rem, post_b, post_a);
                (1.0 - y).clamp(theta0, 1.0)
            };
            (mean_t, q_gt(0.5), q_gt(alpha_tail), q_gt(1.0 - alpha_tail))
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
        post_mean,
        post_median,
        ci_lower,
        ci_upper,
        ci_level,
    })
}

/// Parallel sequential Bayesian binomial trajectory (`log_bf10` as Bernoulli trials arrive).
// @method: freq-binomial-sequential
pub fn binomial_sequential(
    is_success: &[bool],
    checkpoints: Option<&[usize]>,
    theta0: f64,
    prior_a: f64,
    prior_b: f64,
    alternative: Alternative,
) -> Result<Vec<(usize, f64)>> {
    use rayon::prelude::*;
    let n = is_success.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut cum_k = Vec::with_capacity(n);
    let mut acc = 0usize;
    for &flag in is_success {
        if flag {
            acc += 1;
        }
        cum_k.push(acc);
    }
    let pts: Vec<usize> = match checkpoints {
        Some(cp) => cp.iter().copied().filter(|&k| k >= 1 && k <= n).collect(),
        None => (1..=n).collect(),
    };
    pts.into_par_iter()
        .map(|k| {
            let res = binomial_bf(cum_k[k - 1], k, theta0, prior_a, prior_b, alternative, 0.95)?;
            Ok((k, res.log_bf10))
        })
        .collect()
}
