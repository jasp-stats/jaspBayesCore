//! Rouder et al. (2009) JZS Bayesian t-tests (one-sample, paired, independent).
//!
//! Uses log-space peak-stabilized adaptive Gauss-Kronrod quadrature so even extreme
//! t-statistics (e.g. t = 100) compute accurately without overflow or underflow.

use rayon::prelude::*;

use crate::error::{BfError, Result};
use crate::math::quad::quad_log_inf;
use crate::math::special::{log_dinv_chisq_1_log_g, sample_mean_sd};
use crate::ttest::informed::{informed_posterior_curve, informed_posterior_summary, informed_ttest_bf_from_stat};
use crate::ttest::{Alternative, EffectSizePrior, PosteriorCurve, PosteriorSummary, TTestResult};

/// Compute the default JZS Bayes factor from sufficient statistics `(t, n1, n2_opt)`.
///
/// - If `n2_opt` is `None`: one-sample or paired t-test (`n_eff = n1`, `df = n1 - 1`).
/// - If `n2_opt` is `Some(n2)`: independent two-sample t-test (`n_eff = n1*n2/(n1+n2)`, `df = n1 + n2 - 2`).
/// - `rscale`: Cauchy prior scale on effect size `delta` (JASP default: `sqrt(2)/2`).
pub fn ttest_bf_from_stat(
    t: f64,
    n1: usize,
    n2_opt: Option<usize>,
    rscale: f64,
    alternative: Alternative,
) -> Result<TTestResult> {
    if !t.is_finite() {
        return Err(BfError::InvalidInput("t-statistic must be finite".into()));
    }
    if rscale <= 0.0 || !rscale.is_finite() {
        return Err(BfError::InvalidInput(
            "rscale must be positive and finite".into(),
        ));
    }

    let (n_eff, df) = match n2_opt {
        None => {
            if n1 < 2 {
                return Err(BfError::InsufficientData("n1 must be >= 2".into()));
            }
            (n1 as f64, (n1 - 1) as f64)
        }
        Some(n2) => {
            if n1 < 2 || n2 < 2 {
                return Err(BfError::InsufficientData("n1 and n2 must be >= 2".into()));
            }
            let (f1, f2) = (n1 as f64, n2 as f64);
            ((f1 * f2) / (f1 + f2), f1 + f2 - 2.0)
        }
    };

    // Two-sided JZS integral over u = ln(g) in (-inf, +inf):
    // log BF10(g) = -0.5 * ln(1 + n_eff * g)
    //               - 0.5 * (df + 1) * [ln(1 + t^2 / ((1 + n_eff * g) * df)) - ln(1 + t^2 / df)]
    // Plus log p(u) = ln(r) - 0.5*ln(2*pi) - 0.5*u - 0.5 * r^2 * exp(-u).
    let t2 = t * t;
    let log_null_denom = (t2 / df).ln_1p();

    let log_integrand = |u: f64| -> f64 {
        let g = u.exp();
        let ng = n_eff * g;
        let one_plus_ng = 1.0 + ng;
        let log_lik_ratio = -0.5 * ng.ln_1p()
            - 0.5 * (df + 1.0) * ((t2 / (one_plus_ng * df)).ln_1p() - log_null_denom);
        log_lik_ratio + log_dinv_chisq_1_log_g(u, rscale)
    };

    // Reasonable center for u = ln(g): around max(r^2, t^2/n_eff)
    let g_guess = (rscale * rscale).max((t2 / n_eff).max(1e-2));
    let (log_bf10_two_sided, rel_err) = quad_log_inf(log_integrand, g_guess.ln(), 2.0, 1e-10, 200);

    if alternative == Alternative::TwoSided {
        return Ok(TTestResult {
            log_bf10: log_bf10_two_sided,
            bf10: log_bf10_two_sided.exp(),
            bf01: (-log_bf10_two_sided).exp(),
            rel_error: rel_err,
            t_stat: t,
            df,
            n_eff,
        });
    }

    // One-sided JZS: use exact noncentral-t posterior mass P(delta > 0 | t) / 0.5
    // via our informed Cauchy(0, rscale) posterior CDF, keeping the exact JZS two-sided BF.
    let informed_res = informed_ttest_bf_from_stat(
        t,
        n1,
        n2_opt,
        EffectSizePrior::InformedCauchy {
            location: 0.0,
            scale: rscale,
        },
        alternative,
    )?;

    Ok(TTestResult {
        log_bf10: informed_res.log_bf10,
        bf10: informed_res.bf10,
        bf01: informed_res.bf01,
        rel_error: informed_res.rel_error.max(rel_err),
        t_stat: t,
        df,
        n_eff,
    })
}

/// One-sample Bayesian t-test against `mu0` (default 0.0).
pub fn one_sample_ttest_bf(
    x: &[f64],
    mu0: f64,
    prior: EffectSizePrior,
    alternative: Alternative,
) -> Result<TTestResult> {
    if x.len() < 2 {
        return Err(BfError::InsufficientData(
            "Need at least 2 observations".into(),
        ));
    }
    let (mean, sd) = sample_mean_sd(x);
    if sd == 0.0 || !sd.is_finite() {
        return Err(BfError::InvalidInput(
            "Sample variance is zero or non-finite".into(),
        ));
    }
    let t = (mean - mu0) / (sd / (x.len() as f64).sqrt());
    dispatch_prior_ttest(t, x.len(), None, prior, alternative)
}

/// Paired-samples Bayesian t-test on `(x, y)` (tests `x - y` against 0).
pub fn paired_ttest_bf(
    x: &[f64],
    y: &[f64],
    prior: EffectSizePrior,
    alternative: Alternative,
) -> Result<TTestResult> {
    if x.len() != y.len() {
        return Err(BfError::InvalidInput(
            "Paired samples must have equal length".into(),
        ));
    }
    if x.len() < 2 {
        return Err(BfError::InsufficientData("Need at least 2 pairs".into()));
    }
    let diffs: Vec<f64> = x.iter().zip(y.iter()).map(|(&a, &b)| a - b).collect();
    one_sample_ttest_bf(&diffs, 0.0, prior, alternative)
}

/// Independent two-sample Bayesian t-test (equal-variance Student t-statistic).
pub fn independent_ttest_bf(
    x: &[f64],
    y: &[f64],
    prior: EffectSizePrior,
    alternative: Alternative,
) -> Result<TTestResult> {
    let (n1, n2) = (x.len(), y.len());
    if n1 < 2 || n2 < 2 {
        return Err(BfError::InsufficientData(
            "Both groups need at least 2 observations".into(),
        ));
    }
    let (m1, sd1) = sample_mean_sd(x);
    let (m2, sd2) = sample_mean_sd(y);
    let df = (n1 + n2 - 2) as f64;
    let sp2 = (((n1 - 1) as f64) * sd1 * sd1 + ((n2 - 1) as f64) * sd2 * sd2) / df;
    if sp2 <= 0.0 || !sp2.is_finite() {
        return Err(BfError::InvalidInput(
            "Pooled variance is zero or non-finite".into(),
        ));
    }
    let se = (sp2 * (1.0 / (n1 as f64) + 1.0 / (n2 as f64))).sqrt();
    let t = (m1 - m2) / se;
    dispatch_prior_ttest(t, n1, Some(n2), prior, alternative)
}

fn dispatch_prior_ttest(
    t: f64,
    n1: usize,
    n2_opt: Option<usize>,
    prior: EffectSizePrior,
    alternative: Alternative,
) -> Result<TTestResult> {
    match prior {
        EffectSizePrior::DefaultCauchy { rscale } => {
            ttest_bf_from_stat(t, n1, n2_opt, rscale, alternative)
        }
        other => informed_ttest_bf_from_stat(t, n1, n2_opt, other, alternative),
    }
}

/// Exact posterior median and equal-tailed credible interval for standardized effect size `delta`.
pub fn ttest_posterior_summary(
    t: f64,
    n1: usize,
    n2_opt: Option<usize>,
    prior: EffectSizePrior,
    alternative: Alternative,
    ci_level: f64,
) -> Result<PosteriorSummary> {
    let eff_prior = match prior {
        EffectSizePrior::DefaultCauchy { rscale } => EffectSizePrior::InformedCauchy {
            location: 0.0,
            scale: rscale,
        },
        p => p,
    };
    informed_posterior_summary(t, n1, n2_opt, eff_prior, alternative, ci_level)
}

/// Full prior & posterior density curve, Savage-Dickey densities at `delta = 0`,
/// and exact posterior median / equal-tailed credible interval for `delta`.
pub fn ttest_posterior_curve(
    t: f64,
    n1: usize,
    n2_opt: Option<usize>,
    prior: EffectSizePrior,
    alternative: Alternative,
    ci_level: f64,
    n_points: usize,
) -> Result<PosteriorCurve> {
    let eff_prior = match prior {
        EffectSizePrior::DefaultCauchy { rscale } => EffectSizePrior::InformedCauchy {
            location: 0.0,
            scale: rscale,
        },
        p => p,
    };
    informed_posterior_curve(t, n1, n2_opt, eff_prior, alternative, ci_level, n_points)
}

/// Compute a Bayes factor robustness curve across a grid of Cauchy prior widths `r_values` in parallel.
pub fn robustness_curve(
    t: f64,
    n1: usize,
    n2_opt: Option<usize>,
    r_values: &[f64],
    alternative: Alternative,
) -> Result<Vec<(f64, f64)>> {
    r_values
        .par_iter()
        .map(|&r| {
            let res = ttest_bf_from_stat(t, n1, n2_opt, r, alternative)?;
            Ok((r, res.log_bf10))
        })
        .collect()
}

/// Compute a sequential analysis trajectory (`BF10` as observations arrive 1 by 1) in parallel
/// for a one-sample test.
pub fn sequential_one_sample(
    x: &[f64],
    mu0: f64,
    prior: EffectSizePrior,
    alternative: Alternative,
) -> Result<Vec<(usize, f64)>> {
    if x.len() < 2 {
        return Err(BfError::InsufficientData(
            "Need at least 2 observations".into(),
        ));
    }
    (2..=x.len())
        .into_par_iter()
        .map(|k| {
            let sub = &x[..k];
            let (mean, sd) = sample_mean_sd(sub);
            if sd == 0.0 || !sd.is_finite() {
                return Ok((k, 0.0));
            }
            let t = (mean - mu0) / (sd / (sub.len() as f64).sqrt());
            let res = dispatch_prior_ttest(t, sub.len(), None, prior, alternative)?;
            Ok((k, res.log_bf10))
        })
        .collect()
}
