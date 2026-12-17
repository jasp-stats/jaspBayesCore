//! Gronau, Ly, & Wagenmakers (2020) informed Bayesian t-tests.
//!
//! Matches JASP's `informedbayesianttestfunctions.R` for Cauchy, Student-t,
//! and Normal priors (two-sided and one-sided), including exact posterior
//! densities, CDFs, medians, and credible intervals.

use std::f64::consts::{LN_2, PI};

use crate::error::{BfError, Result};
use crate::math::quad::{
    quad_finite, quad_log_inf, quad_log_semi_inf_lower, quad_log_semi_inf_upper,
};
use crate::math::special::{
    cauchy_cdf, log1mexp, log_dcauchy, log_dnct, log_dnorm, log_dt, log_dt_scaled, log_norm_cdf,
    log_norm_sf, log_pbeta, norm_cdf, t_cdf,
};
use crate::ttest::{Alternative, EffectSizePrior, PosteriorCurve, PosteriorSummary, TTestResult};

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

/// Prior CDF `P(delta <= x)` under the untruncated prior (kept for `equivalence.rs`).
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

/// Evaluate untruncated posterior density `p(delta | t)` given precomputed `log_marg_h1` (for `equivalence.rs`).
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

/// Exact untruncated posterior CDF `P(delta <= x | t)` computed via log-space quadrature (for `equivalence.rs`).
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
    let (d_mode, d_scale) = constrained_mode_and_scale(t, n_eff, df, prior, Alternative::TwoSided);
    constrained_posterior_cdf(
        x,
        t,
        n_eff,
        df,
        prior,
        Alternative::TwoSided,
        log_marg_h1,
        d_mode,
        d_scale,
    )
}

#[inline]
fn prior_location(prior: EffectSizePrior) -> f64 {
    match prior {
        EffectSizePrior::DefaultCauchy { .. } => 0.0,
        EffectSizePrior::InformedCauchy { location, .. }
        | EffectSizePrior::InformedT { location, .. } => location,
        EffectSizePrior::InformedNormal { mean, .. } => mean,
    }
}

/// Exact log-space half-space prior mass `ln P(delta <= 0)` (`Less`) or `ln P(delta > 0)` (`Greater`)
/// with zero cancellation or 1e-300 probability clamping.
pub(crate) fn log_prior_half_mass(prior: EffectSizePrior, alternative: Alternative) -> f64 {
    match alternative {
        Alternative::TwoSided => 0.0,
        Alternative::Less => match prior {
            EffectSizePrior::DefaultCauchy { .. } => -LN_2,
            EffectSizePrior::InformedCauchy { location, scale } => {
                let z = -location / scale;
                let p = if z < 0.0 {
                    (-1.0 / z).atan() / PI
                } else {
                    0.5 + z.atan() / PI
                };
                p.ln()
            }
            EffectSizePrior::InformedT {
                location,
                scale,
                df,
            } => {
                let z = -location / scale;
                if z == 0.0 {
                    -LN_2
                } else {
                    let x = df / (df + z * z);
                    let log_tail = -LN_2 + log_pbeta(x, 0.5 * df, 0.5);
                    if z < 0.0 {
                        log_tail
                    } else if log_tail < 0.0 {
                        log1mexp(-log_tail)
                    } else {
                        -LN_2
                    }
                }
            }
            EffectSizePrior::InformedNormal { mean, sd } => log_norm_cdf(0.0, mean, sd),
        },
        Alternative::Greater => match prior {
            EffectSizePrior::DefaultCauchy { .. } => -LN_2,
            EffectSizePrior::InformedCauchy { location, scale } => {
                let z = -location / scale;
                let p = if z > 0.0 {
                    (1.0 / z).atan() / PI
                } else {
                    0.5 - z.atan() / PI
                };
                p.ln()
            }
            EffectSizePrior::InformedT {
                location,
                scale,
                df,
            } => {
                let z = -location / scale;
                if z == 0.0 {
                    -LN_2
                } else {
                    let x = df / (df + z * z);
                    let log_tail = -LN_2 + log_pbeta(x, 0.5 * df, 0.5);
                    if z > 0.0 {
                        log_tail
                    } else if log_tail < 0.0 {
                        log1mexp(-log_tail)
                    } else {
                        -LN_2
                    }
                }
            }
            EffectSizePrior::InformedNormal { mean, sd } => log_norm_sf(0.0, mean, sd),
        },
    }
}

/// Integrate unnormalized joint log-posterior over full line (`TwoSided`) or constrained half-space.
fn compute_log_marginal_and_bf(
    t: f64,
    n_eff: f64,
    df: f64,
    prior: EffectSizePrior,
    alternative: Alternative,
) -> (f64, f64, f64) {
    let sqrt_n = n_eff.sqrt();
    let log_denom_h0 = log_dt(t, df);
    let log_f = |delta: f64| log_dnct(t, df, sqrt_n * delta) + log_prior_density(delta, prior);

    if alternative == Alternative::TwoSided {
        let (log_num, rel_err) = match prior {
            EffectSizePrior::InformedNormal { mean, sd } => {
                let g = sd * sd;
                let s = (1.0 + n_eff * g).sqrt();
                let log_num =
                    -s.ln() + log_dnct(t / s, df, (n_eff / (1.0 + n_eff * g)).sqrt() * mean);
                (log_num, 1e-12)
            }
            _ => {
                let delta_hat = t / sqrt_n;
                let scale = (1.0 / sqrt_n).max(0.25);
                quad_log_inf(log_f, delta_hat, scale, 1e-9, 256)
            }
        };
        return (log_num - log_denom_h0, log_num, rel_err);
    }

    // Direct log-space half-space integration over [0, +inf) or (-inf, 0]
    let hints = [t / sqrt_n, prior_location(prior)];
    let (log_num_half, rel_err) = match alternative {
        Alternative::Greater => quad_log_semi_inf_upper(log_f, 0.0, &hints, 1e-9, 256),
        Alternative::Less => quad_log_semi_inf_lower(log_f, 0.0, &hints, 1e-9, 256),
        Alternative::TwoSided => unreachable!(),
    };
    let log_prior_half = log_prior_half_mass(prior, alternative);
    let log_bf_dir = (log_num_half - log_prior_half) - log_denom_h0;
    (log_bf_dir, log_num_half, rel_err)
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
    let (log_bf10, _log_marg, rel_err) =
        compute_log_marginal_and_bf(t, n_eff, df, prior, alternative);

    Ok(TTestResult {
        log_bf10,
        bf10: log_bf10.exp(),
        bf01: (-log_bf10).exp(),
        rel_error: rel_err,
        t_stat: t,
        df,
        n_eff,
    })
}

/// Find mode and characteristic local scale of the constrained posterior inside `alternative` support.
fn constrained_mode_and_scale(
    t: f64,
    n_eff: f64,
    df: f64,
    prior: EffectSizePrior,
    alternative: Alternative,
) -> (f64, f64) {
    let sqrt_n = n_eff.sqrt();
    let log_f = |d: f64| log_dnct(t, df, sqrt_n * d) + log_prior_density(d, prior);
    let d_hat = t / sqrt_n;
    let p_loc = prior_location(prior);

    let clamp_domain = |d: f64| -> f64 {
        match alternative {
            Alternative::Greater => d.max(0.0),
            Alternative::Less => d.min(0.0),
            Alternative::TwoSided => d,
        }
    };

    let mut cands = vec![0.0, clamp_domain(d_hat), clamp_domain(p_loc)];
    let signs: &[f64] = match alternative {
        Alternative::Greater => &[1.0],
        Alternative::Less => &[-1.0],
        Alternative::TwoSided => &[-1.0, 1.0],
    };
    for &sgn in signs {
        for exp_i in -6..=2 {
            for &mult in &[1.0, 2.5, 5.0] {
                cands.push(sgn * mult * 10.0_f64.powi(exp_i));
            }
        }
    }

    let mut best_x = cands[0];
    let mut best_y = log_f(best_x);
    for &cx in &cands {
        let cy = log_f(cx);
        if cy.is_finite() && cy > best_y {
            best_y = cy;
            best_x = cx;
        }
    }

    // Golden section polish in neighborhood around best_x within constrained domain
    let span0 = (best_x.abs() * 0.5).max(0.5);
    let mut lo = clamp_domain(best_x - span0);
    let mut hi = clamp_domain(best_x + span0);
    if hi > lo {
        const INV_PHI: f64 = 0.618_033_988_749_894_9;
        let mut c = hi - INV_PHI * (hi - lo);
        let mut d = lo + INV_PHI * (hi - lo);
        let mut fc = log_f(c);
        let mut fd = log_f(d);
        for _ in 0..40 {
            if (hi - lo) < 1e-9 {
                break;
            }
            if fc > fd {
                hi = d;
                d = c;
                fd = fc;
                c = hi - INV_PHI * (hi - lo);
                fc = log_f(c);
            } else {
                lo = c;
                c = d;
                fc = fd;
                d = lo + INV_PHI * (hi - lo);
                fd = log_f(d);
            }
        }
        let mid = clamp_domain(0.5 * (lo + hi));
        let ym = log_f(mid);
        if ym.is_finite() && ym > best_y {
            best_y = ym;
            best_x = mid;
        }
    }

    // Estimate characteristic width (curvature inside domain or slope away from boundary at 0)
    let mut scale = (1.0 / sqrt_n).max(1e-5);
    let h = 1e-4_f64.min((best_x.abs() * 0.1).max(1e-5));
    if (alternative == Alternative::Greater && best_x <= 1e-7)
        || (alternative == Alternative::Less && best_x >= -1e-7)
    {
        let dir = if alternative == Alternative::Greater { 1.0 } else { -1.0 };
        let f0 = log_f(0.0);
        let fh = log_f(dir * h);
        let slope = (f0 - fh) / h;
        if slope > 1e-6 && slope.is_finite() {
            scale = (1.0 / slope).clamp(1e-6, 5.0);
        }
    } else {
        let fp = log_f(best_x + h);
        let fm = log_f(best_x - h);
        let neg_d2 = -(fp - 2.0 * best_y + fm) / (h * h);
        if neg_d2 > 1e-6 && neg_d2.is_finite() {
            scale = (1.0 / neg_d2.sqrt()).clamp(1e-6, 5.0);
        }
    }

    (best_x, scale)
}

/// Exact constrained posterior CDF `P(delta <= x | t, H_alt)` computed directly in log-space
/// normalized by `log_norm` (either full-line or constrained half-space log marginal likelihood).
fn constrained_posterior_cdf(
    x: f64,
    t: f64,
    n_eff: f64,
    df: f64,
    prior: EffectSizePrior,
    alternative: Alternative,
    log_norm: f64,
    d_mode: f64,
    d_scale: f64,
) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let sqrt_n = n_eff.sqrt();
    let log_f = |d: f64| log_dnct(t, df, sqrt_n * d) + log_prior_density(d, prior);
    let p_loc = prior_location(prior);
    let hints = [d_mode, t / sqrt_n, p_loc];

    match alternative {
        Alternative::TwoSided => {
            if x <= d_mode {
                let (li, _) = quad_log_semi_inf_lower(log_f, x, &hints, 1e-10, 128);
                (li - log_norm).exp().clamp(0.0, 1.0)
            } else {
                let (ui, _) = quad_log_semi_inf_upper(log_f, x, &hints, 1e-10, 128);
                (1.0 - (ui - log_norm).exp()).clamp(0.0, 1.0)
            }
        }
        Alternative::Greater => {
            if x <= 0.0 {
                return 0.0;
            }
            if x <= d_mode + 2.0 * d_scale {
                // Local finite integration on [0, x] avoids cancellation near boundary 0
                let mut peak = log_f(0.0).max(log_f(x)).max(log_f(0.5 * x));
                if d_mode > 0.0 && d_mode < x {
                    peak = peak.max(log_f(d_mode));
                }
                let res = quad_finite(
                    |u| {
                        let diff = log_f(u) - peak;
                        if diff < -740.0 || !diff.is_finite() {
                            0.0
                        } else {
                            diff.exp()
                        }
                    },
                    0.0,
                    x,
                    0.0,
                    1e-10,
                    128,
                );
                if res.value <= 0.0 {
                    0.0
                } else {
                    (peak - log_norm + res.value.ln()).exp().clamp(0.0, 1.0)
                }
            } else {
                let (ui, _) = quad_log_semi_inf_upper(log_f, x, &hints, 1e-10, 128);
                (1.0 - (ui - log_norm).exp()).clamp(0.0, 1.0)
            }
        }
        Alternative::Less => {
            if x >= 0.0 {
                return 1.0;
            }
            if x >= d_mode - 2.0 * d_scale {
                let mut peak = log_f(0.0).max(log_f(x)).max(log_f(0.5 * x));
                if d_mode < 0.0 && d_mode > x {
                    peak = peak.max(log_f(d_mode));
                }
                let res = quad_finite(
                    |u| {
                        let diff = log_f(u) - peak;
                        if diff < -740.0 || !diff.is_finite() {
                            0.0
                        } else {
                            diff.exp()
                        }
                    },
                    x,
                    0.0,
                    0.0,
                    1e-10,
                    128,
                );
                if res.value <= 0.0 {
                    1.0
                } else {
                    (1.0 - (peak - log_norm + res.value.ln()).exp()).clamp(0.0, 1.0)
                }
            } else {
                let (li, _) = quad_log_semi_inf_lower(log_f, x, &hints, 1e-10, 128);
                (li - log_norm).exp().clamp(0.0, 1.0)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn posterior_summary_from_precomputed(
    t: f64,
    n_eff: f64,
    df: f64,
    prior: EffectSizePrior,
    alternative: Alternative,
    ci_level: f64,
    log_norm: f64,
    d_mode: f64,
    d_scale: f64,
) -> PosteriorSummary {
    let alpha = 0.5 * (1.0 - ci_level);
    let cdf_at =
        |x: f64| constrained_posterior_cdf(x, t, n_eff, df, prior, alternative, log_norm, d_mode, d_scale);

    let tol = (d_scale * 1e-6).clamp(1e-12, 1e-7);

    let find_quantile = |target_q: f64| -> f64 {
        let mut lo = match alternative {
            Alternative::Greater => 0.0,
            _ => d_mode - 4.0 * d_scale,
        };
        let mut hi = match alternative {
            Alternative::Less => 0.0,
            _ => d_mode + 4.0 * d_scale,
        };

        if alternative != Alternative::Greater {
            let mut step = d_scale.max(1e-5);
            while cdf_at(lo) > target_q && lo > -1e4 {
                lo -= 4.0 * step.max(lo.abs() * 0.5);
                step *= 2.0;
            }
        }
        if alternative != Alternative::Less {
            let mut step = d_scale.max(1e-5);
            while cdf_at(hi) < target_q && hi < 1e4 {
                hi += 4.0 * step.max(hi.abs() * 0.5);
                step *= 2.0;
            }
        }

        let mut cur_lo = lo;
        let mut cur_hi = hi;
        for _ in 0..80 {
            let mid = 0.5 * (cur_lo + cur_hi);
            if (cur_hi - cur_lo) < tol {
                return mid;
            }
            if cdf_at(mid) < target_q {
                cur_lo = mid;
            } else {
                cur_hi = mid;
            }
        }
        0.5 * (cur_lo + cur_hi)
    };

    PosteriorSummary {
        median: find_quantile(0.5),
        ci_lower: find_quantile(alpha),
        ci_upper: find_quantile(1.0 - alpha),
        ci_level,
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
    if !t.is_finite() {
        return Err(BfError::InvalidInput("t-statistic must be finite".into()));
    }
    validate_prior(prior)?;
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(BfError::InvalidInput("ci_level must be in (0, 1)".into()));
    }
    let (n_eff, df) = eff_n_and_df(n1, n2_opt)?;
    let (_log_bf, log_norm, _rel) = compute_log_marginal_and_bf(t, n_eff, df, prior, alternative);
    let (d_mode, d_scale) = constrained_mode_and_scale(t, n_eff, df, prior, alternative);
    Ok(posterior_summary_from_precomputed(
        t,
        n_eff,
        df,
        prior,
        alternative,
        ci_level,
        log_norm,
        d_mode,
        d_scale,
    ))
}

/// Compute exact posterior summary, Savage-Dickey densities at `delta = 0`, and
/// prior/posterior density curves on an automatically chosen plotting grid.
pub fn informed_posterior_curve(
    t: f64,
    n1: usize,
    n2_opt: Option<usize>,
    prior: EffectSizePrior,
    alternative: Alternative,
    ci_level: f64,
    n_points: usize,
) -> Result<PosteriorCurve> {
    if !t.is_finite() {
        return Err(BfError::InvalidInput("t-statistic must be finite".into()));
    }
    validate_prior(prior)?;
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(BfError::InvalidInput("ci_level must be in (0, 1)".into()));
    }
    if n_points < 2 {
        return Err(BfError::InvalidInput("n_points must be >= 2".into()));
    }

    let (n_eff, df) = eff_n_and_df(n1, n2_opt)?;
    let sqrt_n = n_eff.sqrt();
    let (_log_bf, log_norm_post, _rel) =
        compute_log_marginal_and_bf(t, n_eff, df, prior, alternative);
    let log_prior_norm = log_prior_half_mass(prior, alternative);
    let (d_mode, d_scale) = constrained_mode_and_scale(t, n_eff, df, prior, alternative);

    let summary = posterior_summary_from_precomputed(
        t,
        n_eff,
        df,
        prior,
        alternative,
        ci_level,
        log_norm_post,
        d_mode,
        d_scale,
    );

    let eval_prior = |d: f64| -> f64 {
        if (alternative == Alternative::Greater && d < 0.0)
            || (alternative == Alternative::Less && d > 0.0)
        {
            return 0.0;
        }
        let lp = log_prior_density(d, prior) - log_prior_norm;
        if lp < -740.0 || !lp.is_finite() {
            0.0
        } else {
            lp.exp()
        }
    };

    let eval_post = |d: f64| -> f64 {
        if (alternative == Alternative::Greater && d < 0.0)
            || (alternative == Alternative::Less && d > 0.0)
        {
            return 0.0;
        }
        let lp = log_dnct(t, df, sqrt_n * d) + log_prior_density(d, prior) - log_norm_post;
        if lp < -740.0 || !lp.is_finite() {
            0.0
        } else {
            lp.exp()
        }
    };

    let prior_at_zero = eval_prior(0.0);
    let posterior_at_zero = eval_post(0.0);

    let span = (summary.ci_upper - summary.ci_lower).abs().max(d_scale * 2.0).max(1e-6);
    let (vis_lo, mut vis_hi) = match alternative {
        Alternative::Greater => {
            let hi = if summary.ci_upper < 0.5 && d_mode <= 1e-4 {
                (summary.ci_upper * 1.8).max(d_scale * 8.0).max(1e-5)
            } else {
                2.5_f64.max(summary.ci_upper + 0.5 * span.max(0.5))
            };
            (0.0, hi)
        }
        Alternative::Less => {
            let lo = if summary.ci_lower > -0.5 && d_mode >= -1e-4 {
                -((summary.ci_lower.abs() * 1.8).max(d_scale * 8.0).max(1e-5))
            } else {
                (-2.5_f64).min(summary.ci_lower - 0.5 * span.max(0.5))
            };
            (lo, 0.0)
        }
        Alternative::TwoSided => (
            (-2.5_f64).min(d_mode - 5.0 * d_scale).min(summary.ci_lower - 0.5),
            2.5_f64.max(d_mode + 5.0 * d_scale).max(summary.ci_upper + 0.5),
        ),
    };
    if vis_hi <= vis_lo {
        vis_hi = vis_lo + 1e-4;
    }

    let mut x = Vec::with_capacity(n_points);
    let mut prior_density = Vec::with_capacity(n_points);
    let mut posterior_density = Vec::with_capacity(n_points);
    let denom = (n_points - 1) as f64;
    for i in 0..n_points {
        let xi = vis_lo + (vis_hi - vis_lo) * (i as f64) / denom;
        x.push(xi);
        prior_density.push(eval_prior(xi));
        posterior_density.push(eval_post(xi));
    }

    Ok(PosteriorCurve {
        median: summary.median,
        ci_lower: summary.ci_lower,
        ci_upper: summary.ci_upper,
        ci_level: summary.ci_level,
        prior_at_zero,
        posterior_at_zero,
        x,
        prior_density,
        posterior_density,
    })
}
