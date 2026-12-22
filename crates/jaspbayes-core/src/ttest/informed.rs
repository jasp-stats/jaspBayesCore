//! Gronau, Ly, & Wagenmakers (2020) informed Bayesian t-tests.
//!
//! Matches JASP's `informedbayesianttestfunctions.R` for Cauchy, Student-t,
//! and Normal priors (two-sided and one-sided), including exact posterior
//! densities, CDFs, medians, and credible intervals.

use std::f64::consts::{LN_2, PI};

use statrs::function::gamma::ln_gamma;

use crate::error::{BfError, Result};
use crate::math::quad::{
    quad_log_finite, quad_log_inf, quad_log_semi_inf_lower, quad_log_semi_inf_upper,
};
use crate::math::special::{
    log1mexp, log_dcauchy, log_dnct, log_dnorm, log_dt, log_dt_scaled, log_norm_cdf, log_norm_sf,
    log_pbeta_pair, logsumexp,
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

#[inline]
pub(crate) fn prior_location(prior: EffectSizePrior) -> f64 {
    match prior {
        EffectSizePrior::DefaultCauchy { .. } => 0.0,
        EffectSizePrior::InformedCauchy { location, .. }
        | EffectSizePrior::InformedT { location, .. } => location,
        EffectSizePrior::InformedNormal { mean, .. } => mean,
    }
}

#[inline]
pub(crate) fn prior_scale(prior: EffectSizePrior) -> f64 {
    match prior {
        EffectSizePrior::DefaultCauchy { rscale } => rscale,
        EffectSizePrior::InformedCauchy { scale, .. }
        | EffectSizePrior::InformedT { scale, .. } => scale,
        EffectSizePrior::InformedNormal { sd, .. } => sd,
    }
}

/// Overflow-safe upper tail log-probability `ln P(T_df > z_abs)` for `z_abs >= 0`.
pub(crate) fn log_t_upper_tail(z_abs: f64, df: f64) -> f64 {
    if z_abs <= 0.0 {
        return -LN_2;
    }
    let x = if z_abs > 1e100 {
        (df / z_abs) / z_abs
    } else {
        df / (df + z_abs * z_abs)
    };
    if x > 0.0 && x.is_finite() {
        let y = if z_abs > 1e100 {
            1.0
        } else {
            (z_abs * z_abs) / (df + z_abs * z_abs)
        };
        let lp = log_pbeta_pair(x, y, 0.5 * df, 0.5);
        if lp.is_finite() {
            return -LN_2 + lp;
        }
    }
    // Exact power-law tail asymptote when df / z^2 underflows IEEE-754 subnormals:
    // P(T_df > z) ~ Gamma((df+1)/2) / (sqrt(pi) * Gamma(df/2) * df) * (df / z^2)^(df/2)
    ln_gamma(0.5 * (df + 1.0)) - ln_gamma(0.5 * df) - 0.5 * PI.ln() - df.ln()
        + 0.5 * df * (df.ln() - 2.0 * z_abs.ln())
}

/// Multi-mode log-space integrator over any interval `[a, b]` (`-inf <= a < b <= +inf`),
/// explicitly scanning around both data mode `delta_hat` and sharp/far prior mode `(p_loc, p_scale)`.
pub(crate) fn integrate_log_delta_interval<F: Fn(f64) -> f64>(
    log_f: F,
    a: f64,
    b: f64,
    delta_hat: f64,
    data_scale: f64,
    p_loc: f64,
    p_scale: f64,
    eps_rel: f64,
    max_subdivisions: usize,
) -> (f64, f64) {
    if a >= b {
        return (f64::NEG_INFINITY, 0.0);
    }

    // Collect compact candidate scan points inside (a, b) covering BOTH data mode and prior mode
    let mut grid: Vec<f64> = Vec::with_capacity(24);
    let mut push_in = |x: f64| {
        if x.is_finite() && x > a && x < b {
            grid.push(x);
        }
    };
    let same_region = (delta_hat - p_loc).abs() <= 2.5 * (data_scale + p_scale);
    let offsets: &[f64] = if same_region {
        &[-6.0, -2.0, -0.5, 0.5, 2.0, 6.0]
    } else {
        &[-8.0, -2.5, -0.7, 0.7, 2.5, 8.0]
    };
    push_in(delta_hat);
    let sd = data_scale.max(1e-6);
    for &m in offsets {
        push_in(delta_hat + m * sd);
    }
    if !same_region || (p_scale < 0.25 * data_scale) {
        push_in(p_loc);
        let sp = p_scale.max(1e-6);
        for &m in offsets {
            push_in(p_loc + m * sp);
        }
        if delta_hat.is_finite() && p_loc.is_finite() {
            for &w in &[0.25, 0.5, 0.75] {
                push_in(w * delta_hat + (1.0 - w) * p_loc);
            }
        }
    } else {
        push_in(p_loc);
    }
    if a.is_finite() && b.is_finite() {
        let span = b - a;
        for &frac in &[0.1, 0.5, 0.9] {
            push_in(a + frac * span);
        }
    } else if a.is_finite() {
        for &step in &[1e-3, 0.1, 1.0, 8.0] {
            push_in(a + step * data_scale.min(p_scale).max(1e-3));
        }
    } else if b.is_finite() {
        for &step in &[1e-3, 0.1, 1.0, 8.0] {
            push_in(b - step * data_scale.min(p_scale).max(1e-3));
        }
    }
    grid.sort_by(|x, y| x.total_cmp(y));
    grid.dedup_by(|x, y| (*x - *y).abs() <= 1e-6 * (1.0 + x.abs()));

    // Detect distinct local maxima inside (a, b) and refine each via golden section
    let vals: Vec<f64> = grid.iter().map(|&x| log_f(x)).collect();
    let mut modes: Vec<(f64, f64)> = Vec::new();
    for i in 0..grid.len() {
        let vi = vals[i];
        if !vi.is_finite() {
            continue;
        }
        let left_ok = i == 0 || !vals[i - 1].is_finite() || vi >= vals[i - 1];
        let right_ok = i + 1 == grid.len() || !vals[i + 1].is_finite() || vi >= vals[i + 1];
        if left_ok && right_ok {
            let mut lo = if i > 0 {
                grid[i - 1]
            } else if a.is_finite() {
                a
            } else {
                grid[i] - 2.0 * data_scale.min(p_scale).max(1e-3)
            };
            let mut hi = if i + 1 < grid.len() {
                grid[i + 1]
            } else if b.is_finite() {
                b
            } else {
                grid[i] + 2.0 * data_scale.min(p_scale).max(1e-3)
            };
            const INV_PHI: f64 = 0.618_033_988_749_894_9;
            let mut c = hi - INV_PHI * (hi - lo);
            let mut d = lo + INV_PHI * (hi - lo);
            let mut fc = log_f(c);
            let mut fd = log_f(d);
            for _ in 0..16 {
                if (hi - lo) <= 1e-4 * (1.0 + lo.abs() + hi.abs()) {
                    break;
                }
                if fc >= fd {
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
            let xm = 0.5 * (lo + hi);
            let fm = log_f(xm);
            if fm.is_finite()
                && !modes
                    .iter()
                    .any(|&(px, _)| (px - xm).abs() <= 1e-3 * data_scale.min(p_scale).max(1e-4))
            {
                modes.push((xm, fm));
            }
        }
    }

    // Keep modes within 45 log-units of the highest mode (up to 3 distinct peaks)
    modes.sort_by(|x, y| y.1.total_cmp(&x.1));
    let best_v = modes.first().map(|&(_, v)| v).unwrap_or(f64::NEG_INFINITY);
    modes.retain(|&(_, v)| v.is_finite() && (best_v - v) < 45.0);
    modes.truncate(3);
    modes.sort_by(|x, y| x.0.total_cmp(&y.0));

    let local_sc = data_scale.min(p_scale).clamp(1e-5, 2.0);
    let hints: Vec<f64> = {
        let mut h: Vec<f64> = modes.iter().map(|&(x, _)| x).collect();
        if delta_hat.is_finite() && delta_hat >= a && delta_hat <= b {
            h.push(delta_hat);
        }
        if p_loc.is_finite() && p_loc >= a && p_loc <= b {
            h.push(p_loc);
        }
        h
    };
    let finite_hints: Vec<(f64, f64)> = hints.iter().map(|&x| (x, local_sc)).collect();

    // Finite interval [a, b]
    if a.is_finite() && b.is_finite() {
        return quad_log_finite(&log_f, a, b, &finite_hints, eps_rel, max_subdivisions);
    }

    // If <= 1 mode, dispatch directly to semi-inf / full-line integrator with sharp local scale
    if modes.len() <= 1 {
        if a.is_infinite() && b.is_infinite() {
            let center = modes.first().map(|&(x, _)| x).unwrap_or(delta_hat);
            let sc = data_scale.min(p_scale).clamp(1e-4, 2.0);
            return quad_log_inf(&log_f, center, sc, eps_rel, max_subdivisions);
        } else if a.is_infinite() {
            return quad_log_semi_inf_lower(&log_f, b, &hints, eps_rel, max_subdivisions);
        } else {
            return quad_log_semi_inf_upper(&log_f, a, &hints, eps_rel, max_subdivisions);
        }
    }

    // Multi-modal: split at midpoints between adjacent modes and combine in log-space!
    let mut splits: Vec<f64> = Vec::with_capacity(modes.len() + 1);
    splits.push(a);
    for w in modes.windows(2) {
        splits.push(0.5 * (w[0].0 + w[1].0));
    }
    splits.push(b);

    let mut log_parts = Vec::with_capacity(modes.len());
    let mut err_parts = Vec::with_capacity(modes.len());
    for (idx, seg) in splits.windows(2).enumerate() {
        let (lo, hi) = (seg[0], seg[1]);
        let mh = [modes[idx].0];
        let (lv, ev) = if lo.is_infinite() && hi.is_finite() {
            quad_log_semi_inf_lower(&log_f, hi, &mh, eps_rel, max_subdivisions)
        } else if lo.is_finite() && hi.is_infinite() {
            quad_log_semi_inf_upper(&log_f, lo, &mh, eps_rel, max_subdivisions)
        } else {
            quad_log_finite(&log_f, lo, hi, &[(modes[idx].0, local_sc)], eps_rel, max_subdivisions)
        };
        if lv.is_finite() {
            log_parts.push(lv);
            err_parts.push(ev);
        }
    }
    if log_parts.is_empty() {
        return (f64::NEG_INFINITY, f64::NAN);
    }
    let total = logsumexp(&log_parts);
    let mut rel_err = 0.0;
    for (&lv, &ev) in log_parts.iter().zip(err_parts.iter()) {
        let w = (lv - total).exp();
        if ev.is_finite() {
            rel_err += w * ev.abs();
        }
    }
    (total, rel_err)
}

/// Exact log-space half-space prior mass `ln P(delta <= 0)` (`Less`) or `ln P(delta > 0)` (`Greater`)
/// with zero cancellation, zero overflow for huge `|location/scale|`, and zero `1e-300` clamping.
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
                    let log_tail = log_t_upper_tail(z.abs(), df);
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
                    let log_tail = log_t_upper_tail(z.abs(), df);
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
) -> Result<(f64, f64, f64)> {
    let sqrt_n = n_eff.sqrt();
    let log_denom_h0 = log_dt(t, df);
    let log_f = |delta: f64| log_dnct(t, df, sqrt_n * delta) + log_prior_density(delta, prior);
    let delta_hat = t / sqrt_n;
    let data_scale = (1.0 / sqrt_n).max(1e-5);
    let p_loc = prior_location(prior);
    let p_scale = prior_scale(prior);

    if alternative == Alternative::TwoSided {
        let (log_num, rel_err) = match prior {
            EffectSizePrior::InformedNormal { mean, sd } => {
                let g = sd * sd;
                let s = (1.0 + n_eff * g).sqrt();
                let log_num =
                    -s.ln() + log_dnct(t / s, df, (n_eff / (1.0 + n_eff * g)).sqrt() * mean);
                (log_num, 1e-12)
            }
            _ => integrate_log_delta_interval(
                log_f,
                f64::NEG_INFINITY,
                f64::INFINITY,
                delta_hat,
                data_scale,
                p_loc,
                p_scale,
                1e-9,
                256,
            ),
        };
        if !log_num.is_finite() {
            return Err(BfError::Numerical(format!(
                "Informed two-sided t-test integration failed (t={t}, n_eff={n_eff})"
            )));
        }
        return Ok((log_num - log_denom_h0, log_num, rel_err));
    }

    // Direct log-space half-space integration over [0, +inf) or (-inf, 0]
    let (a, b) = match alternative {
        Alternative::Greater => (0.0, f64::INFINITY),
        Alternative::Less => (f64::NEG_INFINITY, 0.0),
        Alternative::TwoSided => unreachable!(),
    };
    let (log_num_half, rel_err) = integrate_log_delta_interval(
        log_f,
        a,
        b,
        delta_hat,
        data_scale,
        p_loc,
        p_scale,
        1e-9,
        256,
    );
    let log_prior_half = log_prior_half_mass(prior, alternative);
    let log_bf_dir = (log_num_half - log_prior_half) - log_denom_h0;
    if !log_num_half.is_finite() || !log_bf_dir.is_finite() {
        return Err(BfError::Numerical(format!(
            "Informed one-sided t-test integration failed (t={t}, n_eff={n_eff}, log_num_half={log_num_half})"
        )));
    }
    Ok((log_bf_dir, log_num_half, rel_err))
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
// @method: informed-ttest-bf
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
        compute_log_marginal_and_bf(t, n_eff, df, prior, alternative)?;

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
    let p_sc = prior_scale(prior);
    let d_sc = (1.0 / sqrt_n).max(1e-5);

    let clamp_domain = |d: f64| -> f64 {
        match alternative {
            Alternative::Greater => d.max(0.0),
            Alternative::Less => d.min(0.0),
            Alternative::TwoSided => d,
        }
    };

    let mut cands = vec![0.0, clamp_domain(d_hat), clamp_domain(p_loc)];
    for &mult in &[-3.0, -1.0, 1.0, 3.0] {
        cands.push(clamp_domain(d_hat + mult * d_sc));
        cands.push(clamp_domain(p_loc + mult * p_sc));
    }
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
        if cy.is_finite() && (!best_y.is_finite() || cy > best_y) {
            best_y = cy;
            best_x = cx;
        }
    }

    // Golden section polish in neighborhood around best_x within constrained domain
    let span0 = d_sc.min(p_sc).max(best_x.abs() * 0.25).max(1e-3);
    let mut lo = clamp_domain(best_x - 2.0 * span0);
    let mut hi = clamp_domain(best_x + 2.0 * span0);
    if hi > lo {
        const INV_PHI: f64 = 0.618_033_988_749_894_9;
        let mut c = hi - INV_PHI * (hi - lo);
        let mut d = lo + INV_PHI * (hi - lo);
        let mut fc = log_f(c);
        let mut fd = log_f(d);
        for _ in 0..45 {
            if (hi - lo) < 1e-10 * (1.0 + best_x.abs()) {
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

    // Estimate characteristic width without FD cancellation at huge |best_y|
    let mut scale = d_sc.min(p_sc).max(1e-6);
    let h = (scale * 1e-2 * (1.0 + best_y.abs().powf(0.25)))
        .clamp(1e-6, (best_x.abs() * 0.1).max(1e-2));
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

    let finite_hints = [
        (d_mode, d_scale),
        (t / sqrt_n, (1.0 / sqrt_n).max(1e-5)),
        (p_loc, prior_scale(prior)),
    ];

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
                let (li, _) = quad_log_finite(log_f, 0.0, x, &finite_hints, 1e-10, 128);
                if li.is_finite() {
                    (li - log_norm).exp().clamp(0.0, 1.0)
                } else {
                    0.0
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
                let (ui, _) = quad_log_finite(log_f, x, 0.0, &finite_hints, 1e-10, 128);
                if ui.is_finite() {
                    (1.0 - (ui - log_norm).exp()).clamp(0.0, 1.0)
                } else {
                    1.0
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
            for _ in 0..80 {
                if cdf_at(lo) <= target_q || lo <= -1e12 {
                    break;
                }
                lo -= 4.0 * step.max(lo.abs() * 0.5);
                step *= 2.0;
            }
        }
        if alternative != Alternative::Less {
            let mut step = d_scale.max(1e-5);
            for _ in 0..80 {
                if cdf_at(hi) >= target_q || hi >= 1e12 {
                    break;
                }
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
// @method: informed-ttest-posterior-summary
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
    let (_log_bf, log_norm, _rel) =
        compute_log_marginal_and_bf(t, n_eff, df, prior, alternative)?;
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
// @method: informed-ttest-posterior-curve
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
        compute_log_marginal_and_bf(t, n_eff, df, prior, alternative)?;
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
