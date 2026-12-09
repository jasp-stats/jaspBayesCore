//! Gronau, Ly, & Wagenmakers (2020) informed Bayesian t-tests.
//!
//! Matches JASP's `informedbayesianttestfunctions.R` for Cauchy, Student-t,
//! and Normal priors (two-sided and one-sided), including exact posterior
//! densities, CDFs, medians, and credible intervals.

use crate::error::{BfError, Result};
use crate::math::quad::{quad_log_inf, quad_semi_inf_lower, quad_semi_inf_upper};
use crate::math::special::{
    cauchy_cdf, log_dcauchy, log_dnct, log_dnorm, log_dt, log_dt_scaled, norm_cdf, t_cdf,
};
use crate::ttest::{Alternative, EffectSizePrior, PosteriorSummary, TTestResult};

pub(crate) fn eff_n_and_df(n1: usize, n2_opt: Option<usize>) -> Result<(f64, f64)> {
    match n2_opt {
        None => {
            if n1 < 2 {
                return Err(BfError::InsufficientData("n1 must be >= 2".into()));
            }
            Ok((n1 as f64, (n1 - 1) as f64))
        }
        Some(n2) => {
            if n1 < 2 || n2 < 2 {
                return Err(BfError::InsufficientData("n1 and n2 must be >= 2".into()));
            }
            let (f1, f2) = (n1 as f64, n2 as f64);
            Ok(((f1 * f2) / (f1 + f2), f1 + f2 - 2.0))
        }
    }
}

/// Evaluate the prior log-density of `delta` (untruncated).
pub(crate) fn log_prior_density(delta: f64, prior: EffectSizePrior) -> f64 {
    match prior {
        EffectSizePrior::DefaultCauchy { rscale } => log_dcauchy(delta, 0.0, rscale),
        EffectSizePrior::InformedCauchy { location, scale } => log_dcauchy(delta, location, scale),
        EffectSizePrior::InformedT {
            location,
            scale,
            df,
        } => log_dt_scaled(delta, location, scale, df),
        EffectSizePrior::InformedNormal { mean, sd } => log_dnorm(delta, mean, sd),
    }
}

/// Prior CDF `P(delta <= x)` under the untruncated prior.
pub(crate) fn prior_cdf_at(x: f64, prior: EffectSizePrior) -> f64 {
    if x.is_infinite() {
        return if x.is_sign_positive() { 1.0 } else { 0.0 };
    }
    match prior {
        EffectSizePrior::DefaultCauchy { rscale } => cauchy_cdf(x, 0.0, rscale),
        EffectSizePrior::InformedCauchy { location, scale } => cauchy_cdf(x, location, scale),
        EffectSizePrior::InformedT {
            location,
            scale,
            df,
        } => t_cdf((x - location) / scale, df),
        EffectSizePrior::InformedNormal { mean, sd } => norm_cdf(x, mean, sd),
    }
}

pub(crate) fn validate_prior(prior: EffectSizePrior) -> Result<()> {
    match prior {
        EffectSizePrior::DefaultCauchy { rscale } if rscale > 0.0 && rscale.is_finite() => Ok(()),
        EffectSizePrior::InformedCauchy { location, scale }
            if location.is_finite() && scale > 0.0 && scale.is_finite() =>
        {
            Ok(())
        }
        EffectSizePrior::InformedT {
            location,
            scale,
            df,
        } if location.is_finite()
            && scale > 0.0
            && scale.is_finite()
            && df > 0.0
            && df.is_finite() =>
        {
            Ok(())
        }
        EffectSizePrior::InformedNormal { mean, sd }
            if mean.is_finite() && sd > 0.0 && sd.is_finite() =>
        {
            Ok(())
        }
        _ => Err(BfError::InvalidInput("Invalid prior parameters".into())),
    }
}

/// Compute informed Bayesian t-test BF10 from sufficient statistics.
pub fn informed_ttest_bf_from_stat(
    t: f64,
    n1: usize,
    n2_opt: Option<usize>,
    prior: EffectSizePrior,
    alternative: Alternative,
) -> Result<TTestResult> {
    if !t.is_finite() {
        return Err(BfError::InvalidInput("t-statistic must be finite".into()));
    }
    validate_prior(prior)?;
    let (n_eff, df) = eff_n_and_df(n1, n2_opt)?;
    let sqrt_n = n_eff.sqrt();

    let log_denom_h0 = log_dt(t, df);

    // Closed-form marginal likelihood for Normal prior (Gronau et al., 2020)
    let (log_bf10_two_sided, log_marg_h1, rel_err) = match prior {
        EffectSizePrior::InformedNormal { mean, sd } => {
            let g = sd * sd;
            let s = (1.0 + n_eff * g).sqrt();
            let log_num = -s.ln() + log_dnct(t / s, df, (n_eff / (1.0 + n_eff * g)).sqrt() * mean);
            (log_num - log_denom_h0, log_num, 1e-12)
        }
        _ => {
            let delta_hat = t / sqrt_n;
            let scale = (1.0 / sqrt_n).max(0.25);
            let (log_num, r_err) = quad_log_inf(
                |delta| log_dnct(t, df, sqrt_n * delta) + log_prior_density(delta, prior),
                delta_hat,
                scale,
                1e-9,
                256,
            );
            (log_num - log_denom_h0, log_num, r_err)
        }
    };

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

    // One-sided correction: BF_dir_0 = BF_10 * (P(dir | data) / P(dir | prior))
    let post_area_le_0 = posterior_cdf_untruncated(0.0, t, n_eff, df, prior, log_marg_h1);
    let prior_area_le_0 = prior_cdf_at(0.0, prior);

    let log_bf_dir = match alternative {
        Alternative::Less => {
            let post_p = post_area_le_0.clamp(1e-300, 1.0);
            let prior_p = prior_area_le_0.clamp(1e-300, 1.0);
            log_bf10_two_sided + post_p.ln() - prior_p.ln()
        }
        Alternative::Greater => {
            let post_p = (1.0 - post_area_le_0).clamp(1e-300, 1.0);
            let prior_p = (1.0 - prior_area_le_0).clamp(1e-300, 1.0);
            log_bf10_two_sided + post_p.ln() - prior_p.ln()
        }
        Alternative::TwoSided => unreachable!(),
    };

    Ok(TTestResult {
        log_bf10: log_bf_dir,
        bf10: log_bf_dir.exp(),
        bf01: (-log_bf_dir).exp(),
        rel_error: rel_err,
        t_stat: t,
        df,
        n_eff,
    })
}

/// Evaluate untruncated posterior density `p(delta | t)` given precomputed `log_marg_h1`.
#[inline]
pub(crate) fn posterior_pdf_untruncated(
    delta: f64,
    t: f64,
    n_eff: f64,
    df: f64,
    prior: EffectSizePrior,
    log_marg_h1: f64,
) -> f64 {
    let lp = log_dnct(t, df, n_eff.sqrt() * delta) + log_prior_density(delta, prior) - log_marg_h1;
    if lp < -740.0 || !lp.is_finite() {
        0.0
    } else {
        lp.exp()
    }
}

/// Exact untruncated posterior CDF `P(delta <= x | t)`.
pub(crate) fn posterior_cdf_untruncated(
    x: f64,
    t: f64,
    n_eff: f64,
    df: f64,
    prior: EffectSizePrior,
    log_marg_h1: f64,
) -> f64 {
    if x.is_infinite() {
        return if x.is_sign_positive() { 1.0 } else { 0.0 };
    }
    let delta_hat = t / n_eff.sqrt();
    let pdf = |d: f64| posterior_pdf_untruncated(d, t, n_eff, df, prior, log_marg_h1);

    // Integrate on the side with smaller mass or split at delta_hat for optimal accuracy
    if x <= delta_hat {
        let r = quad_semi_inf_lower(pdf, x, 1e-10, 1e-9, 128);
        r.value.clamp(0.0, 1.0)
    } else {
        let r_upper = quad_semi_inf_upper(pdf, x, 1e-10, 1e-9, 128);
        (1.0 - r_upper.value).clamp(0.0, 1.0)
    }
}

/// Compute exact posterior median and credible interval for `delta`.
pub fn informed_posterior_summary(
    t: f64,
    n1: usize,
    n2_opt: Option<usize>,
    prior: EffectSizePrior,
    alternative: Alternative,
    ci_level: f64,
) -> Result<PosteriorSummary> {
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(BfError::InvalidInput("ci_level must be in (0, 1)".into()));
    }
    let res = informed_ttest_bf_from_stat(t, n1, n2_opt, prior, Alternative::TwoSided)?;
    let log_marg_h1 = res.log_bf10 + log_dt(t, res.df);
    let n_eff = res.n_eff;
    let df = res.df;

    let alpha = 0.5 * (1.0 - ci_level);
    let (mut q_lo, mut q_med, mut q_hi) = (alpha, 0.5, 1.0 - alpha);

    if alternative != Alternative::TwoSided {
        let p0 = posterior_cdf_untruncated(0.0, t, n_eff, df, prior, log_marg_h1);
        match alternative {
            Alternative::Greater => {
                q_lo = p0 + (1.0 - p0) * q_lo;
                q_med = p0 + (1.0 - p0) * q_med;
                q_hi = p0 + (1.0 - p0) * q_hi;
            }
            Alternative::Less => {
                q_lo *= p0;
                q_med *= p0;
                q_hi *= p0;
            }
            Alternative::TwoSided => {}
        }
    }

    let delta_hat = t / n_eff.sqrt();
    let step = (1.0 / n_eff.sqrt()).max(0.2);

    let find_quantile = |target_q: f64| -> f64 {
        // Bracket target_q robustly
        let mut lo = delta_hat - 4.0 * step;
        let mut hi = delta_hat + 4.0 * step;
        while posterior_cdf_untruncated(lo, t, n_eff, df, prior, log_marg_h1) > target_q
            && lo > -1e4
        {
            lo -= 4.0 * step.max(lo.abs() * 0.5);
        }
        while posterior_cdf_untruncated(hi, t, n_eff, df, prior, log_marg_h1) < target_q && hi < 1e4
        {
            hi += 4.0 * step.max(hi.abs() * 0.5);
        }

        // Bisection refinement to 1e-6
        let mut cur_lo = lo;
        let mut cur_hi = hi;
        for _ in 0..60 {
            let mid = 0.5 * (cur_lo + cur_hi);
            if (cur_hi - cur_lo) < 1e-6 {
                return mid;
            }
            let c = posterior_cdf_untruncated(mid, t, n_eff, df, prior, log_marg_h1);
            if c < target_q {
                cur_lo = mid;
            } else {
                cur_hi = mid;
            }
        }
        0.5 * (cur_lo + cur_hi)
    };

    Ok(PosteriorSummary {
        median: find_quantile(q_med),
        ci_lower: find_quantile(q_lo),
        ci_upper: find_quantile(q_hi),
        ci_level,
    })
}
