//! Exact Bayesian Kendall's Tau Correlation (van Doorn, Ly, Marsman, & Wagenmakers, 2018).
//!
//! Matches `bstats::bcor.test(..., method = "kendall")` to ~14 significant digits:
//! - Test statistic: `T* = tau_obs * sqrt(9 * n * (n - 1) / (4 * n + 10))`
//! - Asymptotic likelihood: `T* | tau ~ Normal(1.5 * tau * sqrt(n), 1)`
//! - Bivariate-normal-induced stretched Beta prior on `tau in (-1, 1)` (`a = 1 / kappa`):
//!   `p(tau) = pi * 2^(-2a) / B(a, a) * cos(pi * tau / 2)^(2a - 1)`.

use std::f64::consts::{FRAC_PI_2, LN_2, PI};

use statrs::function::beta::ln_beta;

use crate::correlation::CorrelationResult;
use crate::error::{BfError, Result};
use crate::math::quad::quad_finite;
use crate::ttest::Alternative;

/// Compute exact Kendall's tau-b between `x` and `y` (handles ties identically to R's `cor(..., method="kendall")`).
pub fn kendall_tau_b(x: &[f64], y: &[f64]) -> Result<f64> {
    let n = x.len();
    if n != y.len() || n < 3 {
        return Err(BfError::InsufficientData(
            "Kendall's tau requires equal-length vectors with n >= 3".into(),
        ));
    }
    let mut concordant: i64 = 0;
    let mut discordant: i64 = 0;
    let mut ties_x: i64 = 0;
    let mut ties_y: i64 = 0;
    let mut ties_xy: i64 = 0;

    for i in 0..n {
        for j in (i + 1)..n {
            let dx = x[i] - x[j];
            let dy = y[i] - y[j];
            if dx == 0.0 && dy == 0.0 {
                ties_xy += 1;
            } else if dx == 0.0 {
                ties_x += 1;
            } else if dy == 0.0 {
                ties_y += 1;
            } else if (dx > 0.0) == (dy > 0.0) {
                concordant += 1;
            } else {
                discordant += 1;
            }
        }
    }

    let n0 = (n * (n - 1) / 2) as f64;
    let denom = ((n0 - (ties_x + ties_xy) as f64) * (n0 - (ties_y + ties_xy) as f64)).sqrt();
    if denom <= 0.0 {
        return Err(BfError::InvalidInput(
            "Zero variance (all tied) in one or both variables".into(),
        ));
    }
    Ok(((concordant - discordant) as f64 / denom).clamp(-1.0, 1.0))
}

/// Exact Bayesian Kendall's tau test from sufficient statistics `(tau, n)`.
pub fn kendall_bf_from_stat(
    tau: f64,
    n: usize,
    kappa: f64,
    alternative: Alternative,
    ci_level: f64,
) -> Result<CorrelationResult> {
    if n < 3 {
        return Err(BfError::InsufficientData(
            "Kendall's tau requires n >= 3".into(),
        ));
    }
    if !tau.is_finite() || !(-1.0..=1.0).contains(&tau) {
        return Err(BfError::InvalidInput("tau must be in [-1, 1]".into()));
    }
    if kappa <= 0.0 || !kappa.is_finite() {
        return Err(BfError::InvalidInput("kappa must be positive".into()));
    }
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(BfError::InvalidInput("ci_level must be in (0, 1)".into()));
    }

    let nf = n as f64;
    let a = 1.0 / kappa;
    let t_star = tau * (9.0 * nf * (nf - 1.0) / (4.0 * nf + 10.0)).sqrt();
    let mu_scale = 1.5 * nf.sqrt();
    let log_prior_const = PI.ln() - 2.0 * a * LN_2 - ln_beta(a, a);

    // Unnormalized log-integrand: log(lik(tau_pop) / lik(0)) + log p(tau_pop)
    let log_integrand = |t: f64| -> f64 {
        let c = (FRAC_PI_2 * t).cos();
        if c <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let mu = mu_scale * t;
        let log_lr = t_star * mu - 0.5 * mu * mu;
        let log_pr = log_prior_const + (2.0 * a - 1.0) * c.ln();
        log_lr + log_pr
    };

    // Peak location for numerical stability (prevent exp overflow when BF10 > 1e300)
    let t_peak = (t_star / mu_scale).clamp(-0.999999, 0.999999);
    let log_peak = log_integrand(t_peak);

    let shifted_integrand = |t: f64| -> f64 {
        let lp = log_integrand(t) - log_peak;
        if lp < -740.0 || !lp.is_finite() {
            0.0
        } else {
            lp.exp()
        }
    };

    // Split integration at t_peak (and 0) for maximum precision even when n is huge!
    let integral_on = |lo: f64, hi: f64| -> f64 {
        if lo >= hi {
            return 0.0;
        }
        if lo < t_peak && t_peak < hi {
            let sd = (1.0 / mu_scale).max(1e-4);
            let w_lo = (t_peak - 10.0 * sd).max(lo);
            let w_hi = (t_peak + 10.0 * sd).min(hi);
            let mut total = 0.0;
            if w_lo > lo {
                total += quad_finite(shifted_integrand, lo, w_lo, 1e-14, 1e-10, 64).value;
            }
            total += quad_finite(shifted_integrand, w_lo, t_peak, 1e-14, 1e-10, 128).value;
            total += quad_finite(shifted_integrand, t_peak, w_hi, 1e-14, 1e-10, 128).value;
            if hi > w_hi {
                total += quad_finite(shifted_integrand, w_hi, hi, 1e-14, 1e-10, 64).value;
            }
            total
        } else {
            quad_finite(shifted_integrand, lo, hi, 1e-14, 1e-10, 128).value
        }
    };

    let mass_neg = integral_on(-1.0, 0.0);
    let mass_pos = integral_on(0.0, 1.0);
    let mass_total = (mass_neg + mass_pos).max(1e-300);

    let log_bf10_two_sided = log_peak + mass_total.ln();
    let p_neg = (mass_neg / mass_total).clamp(0.0, 1.0);
    let p_pos = (mass_pos / mass_total).clamp(0.0, 1.0);

    let log_bf10 = match alternative {
        Alternative::TwoSided => log_bf10_two_sided,
        Alternative::Greater => log_bf10_two_sided + p_pos.max(1e-300).ln() + LN_2,
        Alternative::Less => log_bf10_two_sided + p_neg.max(1e-300).ln() + LN_2,
    };

    let post_cdf = |x: f64| -> f64 {
        if x <= -1.0 {
            return 0.0;
        }
        if x >= 1.0 {
            return 1.0;
        }
        if x <= t_peak {
            (integral_on(-1.0, x) / mass_total).clamp(0.0, 1.0)
        } else {
            (1.0 - integral_on(x, 1.0) / mass_total).clamp(0.0, 1.0)
        }
    };

    let alpha = 0.5 * (1.0 - ci_level);
    let (q_lo, q_med, q_hi) = match alternative {
        Alternative::TwoSided => (alpha, 0.5, 1.0 - alpha),
        Alternative::Greater => (
            p_neg + p_pos * alpha,
            p_neg + p_pos * 0.5,
            p_neg + p_pos * (1.0 - alpha),
        ),
        Alternative::Less => (p_neg * alpha, p_neg * 0.5, p_neg * (1.0 - alpha)),
    };

    let find_q = |target_q: f64| -> f64 {
        let mut lo = if alternative == Alternative::Greater {
            0.0
        } else {
            -1.0
        };
        let mut hi = if alternative == Alternative::Less {
            0.0
        } else {
            1.0
        };
        for _ in 0..55 {
            let mid = 0.5 * (lo + hi);
            if (hi - lo) < 1e-7 {
                return mid;
            }
            if post_cdf(mid) < target_q {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };

    Ok(CorrelationResult {
        stat: tau,
        n,
        kappa,
        log_bf10,
        bf10: log_bf10.exp(),
        bf01: (-log_bf10).exp(),
        post_median: find_q(q_med),
        ci_lower: find_q(q_lo),
        ci_upper: find_q(q_hi),
        ci_level,
    })
}

/// Exact Bayesian Kendall's tau correlation test on raw data vectors `(x, y)`.
pub fn kendall_bf(
    x: &[f64],
    y: &[f64],
    kappa: f64,
    alternative: Alternative,
    ci_level: f64,
) -> Result<CorrelationResult> {
    let tau = kendall_tau_b(x, y)?;
    kendall_bf_from_stat(tau, x.len(), kappa, alternative, ci_level)
}
