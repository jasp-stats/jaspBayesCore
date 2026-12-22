//! Bayesian Equivalence T-Tests (Morey & Rouder, 2011; Linde et al., 2023).
//!
//! Matches JASP's `jaspEquivalenceTTests` module (`.equivalence_bf_t` and
//! `.equivalence_bf_normal`) across default Cauchy, informed Cauchy, informed
//! Student-t, and informed Normal priors for one-sample, paired, and independent
//! designs, both two-sided and one-sided — evaluated 100% in log-space with zero
//! `1 - cdf` cancellation and zero `1e-300` clamping.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use serde::{Deserialize, Serialize};
use statrs::function::erf::erf;

use crate::error::{BfError, Result};
use crate::math::quad::quad_log_finite;
use crate::math::special::{log1mexp, log_add_exp, log_dnct, log_dt_scaled, log_ndtr};
use crate::ttest::informed::{
    eff_n_and_df, informed_ttest_bf_from_stat, integrate_log_delta_interval, log_prior_density,
    log_t_upper_tail, prior_location, prior_scale, validate_prior,
};
use crate::ttest::{Alternative, EffectSizePrior};

/// Result of a Bayesian equivalence interval t-test for region `[lower, upper]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EquivalenceTTestResult {
    /// Prior probability mass inside `[lower, upper]` (conditioned on `alternative`).
    pub prior_prob_in: f64,
    /// Prior probability mass outside `[lower, upper]` (conditioned on `alternative`).
    pub prior_prob_out: f64,
    /// Posterior probability mass inside `[lower, upper]` (conditioned on `alternative`).
    pub post_prob_in: f64,
    /// Posterior probability mass outside `[lower, upper]` (conditioned on `alternative`).
    pub post_prob_out: f64,
    /// Overlapping Bayes factor `BF(inside vs all) = P(delta in I | data) / P(delta in I)`.
    pub bf_in_all: f64,
    /// Overlapping Bayes factor `BF(outside vs all) = P(delta not in I | data) / P(delta not in I)`.
    pub bf_out_all: f64,
    /// Non-overlapping equivalence Bayes factor `BF(inside vs outside) = bf_in_all / bf_out_all`.
    pub bf_in_out: f64,
    /// Natural log of `bf_in_out`.
    pub log_bf_in_out: f64,
    /// Underlying point-null BF10 (for reference).
    pub log_bf10: f64,
    pub t_stat: f64,
    pub df: f64,
    pub n_eff: f64,
}

/// Exact cancellation-free `ln P(a <= delta <= b)` for any `-inf <= a < b <= +inf`.
fn log_prior_interval(a: f64, b: f64, prior: EffectSizePrior) -> f64 {
    if a >= b {
        return f64::NEG_INFINITY;
    }
    if a.is_infinite() && a.is_sign_negative() && b.is_infinite() && b.is_sign_positive() {
        return 0.0;
    }
    match prior {
        EffectSizePrior::DefaultCauchy { rscale } => log_cauchy_interval(a, b, 0.0, rscale),
        EffectSizePrior::InformedCauchy { location, scale } => {
            log_cauchy_interval(a, b, location, scale)
        }
        EffectSizePrior::InformedNormal { mean, sd } => log_normal_interval(a, b, mean, sd),
        EffectSizePrior::InformedT {
            location,
            scale,
            df,
        } => log_t_interval(a, b, location, scale, df),
    }
}

fn log_cauchy_interval(a: f64, b: f64, loc: f64, sc: f64) -> f64 {
    let za = if a.is_infinite() { a } else { (a - loc) / sc };
    let zb = if b.is_infinite() { b } else { (b - loc) / sc };

    let log_cdf = |z: f64| -> f64 {
        if z < 0.0 {
            ((-1.0 / z).atan() / PI).ln()
        } else {
            (0.5 + z.atan() / PI).ln()
        }
    };

    if za.is_infinite() {
        return log_cdf(zb);
    }
    if zb.is_infinite() {
        return log_cdf(-za);
    }
    if za >= 0.0 || zb <= 0.0 {
        // Exact trig identity: atan(zb) - atan(za) = atan((zb - za) / (1 + za*zb)) (zero cancellation!)
        let num = zb - za;
        let den = 1.0 + za * zb;
        let angle = if den.is_finite() {
            (num / den).atan()
        } else {
            ((num / za) / zb).atan()
        };
        (angle / PI).ln()
    } else {
        // za < 0 < zb: atan(zb) - atan(za) = atan(zb) + atan(-za) > 0 (sum of positive terms)
        ((zb.atan() + (-za).atan()) / PI).ln()
    }
}

fn log_normal_interval(a: f64, b: f64, mean: f64, sd: f64) -> f64 {
    let za = if a.is_infinite() { a } else { (a - mean) / sd };
    let zb = if b.is_infinite() { b } else { (b - mean) / sd };

    if za.is_infinite() {
        return log_ndtr(zb);
    }
    if zb.is_infinite() {
        return log_ndtr(-za);
    }
    if za >= 0.0 {
        let ls_a = log_ndtr(-za);
        let ls_b = log_ndtr(-zb);
        let diff = ls_a - ls_b;
        if diff > 1e-12 {
            ls_a + log1mexp(diff)
        } else {
            let (lv, _) = quad_log_finite(
                |z| -0.5 * z * z - 0.5 * (2.0 * PI).ln(),
                za,
                zb,
                &[(za, (zb - za).min(1.0))],
                1e-12,
                64,
            );
            lv
        }
    } else if zb <= 0.0 {
        let lc_b = log_ndtr(zb);
        let lc_a = log_ndtr(za);
        let diff = lc_b - lc_a;
        if diff > 1e-12 {
            lc_b + log1mexp(diff)
        } else {
            let (lv, _) = quad_log_finite(
                |z| -0.5 * z * z - 0.5 * (2.0 * PI).ln(),
                za,
                zb,
                &[(zb, (zb - za).min(1.0))],
                1e-12,
                64,
            );
            lv
        }
    } else {
        // za < 0 < zb: sum of two positive erf terms around 0, or 1 - outer tails if wide
        if za > -2.0 && zb < 2.0 {
            let mass = 0.5 * (erf(zb * FRAC_1_SQRT_2) + erf(-za * FRAC_1_SQRT_2));
            mass.ln()
        } else {
            let log_out = log_add_exp(log_ndtr(za), log_ndtr(-zb));
            if log_out < 0.0 {
                log1mexp(-log_out)
            } else {
                let mass = 0.5 * (erf(zb * FRAC_1_SQRT_2) + erf(-za * FRAC_1_SQRT_2));
                mass.ln()
            }
        }
    }
}

fn log_t_interval(a: f64, b: f64, loc: f64, sc: f64, df: f64) -> f64 {
    let za = if a.is_infinite() { a } else { (a - loc) / sc };
    let zb = if b.is_infinite() { b } else { (b - loc) / sc };

    let log_cdf = |z: f64| -> f64 {
        if z <= 0.0 {
            log_t_upper_tail(-z, df)
        } else {
            let lt = log_t_upper_tail(z, df);
            if lt < 0.0 {
                log1mexp(-lt)
            } else {
                0.0
            }
        }
    };

    if za.is_infinite() {
        return log_cdf(zb);
    }
    if zb.is_infinite() {
        return log_cdf(-za);
    }
    if za >= 0.0 {
        let ls_a = log_t_upper_tail(za, df);
        let ls_b = log_t_upper_tail(zb, df);
        let diff = ls_a - ls_b;
        if diff > 1e-10 {
            ls_a + log1mexp(diff)
        } else {
            quad_log_finite(
                |d| log_dt_scaled(d, loc, sc, df),
                a,
                b,
                &[(a, sc.min(b - a))],
                1e-11,
                128,
            )
            .0
        }
    } else if zb <= 0.0 {
        let lc_b = log_t_upper_tail(-zb, df);
        let lc_a = log_t_upper_tail(-za, df);
        let diff = lc_b - lc_a;
        if diff > 1e-10 {
            lc_b + log1mexp(diff)
        } else {
            quad_log_finite(
                |d| log_dt_scaled(d, loc, sc, df),
                a,
                b,
                &[(b, sc.min(b - a))],
                1e-11,
                128,
            )
            .0
        }
    } else {
        let log_out = log_add_exp(log_t_upper_tail(-za, df), log_t_upper_tail(zb, df));
        if log_out < -0.1 {
            log1mexp(-log_out)
        } else {
            quad_log_finite(
                |d| log_dt_scaled(d, loc, sc, df),
                a,
                b,
                &[(loc.clamp(a, b), sc)],
                1e-11,
                128,
            )
            .0
        }
    }
}

/// Compute Bayesian equivalence t-test Bayes factors from sufficient statistics
/// for equivalence interval `[lower, upper]` on standardized effect size `delta`.
// @method: equivalence-ttest-bf
pub fn equivalence_ttest_bf_from_stat(
    t: f64,
    n1: usize,
    n2_opt: Option<usize>,
    lower: f64,
    upper: f64,
    prior: EffectSizePrior,
    alternative: Alternative,
) -> Result<EquivalenceTTestResult> {
    if !t.is_finite() {
        return Err(BfError::InvalidInput("t-statistic must be finite".into()));
    }
    validate_prior(prior)?;
    if lower >= upper || lower.is_nan() || upper.is_nan() {
        return Err(BfError::InvalidInput(
            "Equivalence bounds must satisfy lower < upper".into(),
        ));
    }

    // Clip equivalence interval to the support `(sup_lo, sup_hi)` of `alternative`
    let (sup_lo, sup_hi) = match alternative {
        Alternative::TwoSided => (f64::NEG_INFINITY, f64::INFINITY),
        Alternative::Greater => (0.0, f64::INFINITY),
        Alternative::Less => (f64::NEG_INFINITY, 0.0),
    };
    let eff_lo = lower.max(sup_lo);
    let eff_hi = upper.min(sup_hi);
    if eff_lo >= eff_hi {
        return Err(BfError::InvalidInput(
            "Equivalence interval has zero overlap with the alternative hypothesis".into(),
        ));
    }
    if eff_lo == sup_lo && eff_hi == sup_hi {
        return Err(BfError::InvalidInput(
            "Equivalence interval covers the entire hypothesis support (outside region is empty)"
                .into(),
        ));
    }

    let (n_eff, df) = eff_n_and_df(n1, n2_opt)?;
    let base = informed_ttest_bf_from_stat(t, n1, n2_opt, prior, Alternative::TwoSided)?;

    // Build complement region `O = (sup_lo, sup_hi) \ [eff_lo, eff_hi]` (1 or 2 disjoint intervals)
    let mut out_intervals: Vec<(f64, f64)> = Vec::with_capacity(2);
    if eff_lo > sup_lo {
        out_intervals.push((sup_lo, eff_lo));
    }
    if eff_hi < sup_hi {
        out_intervals.push((eff_hi, sup_hi));
    }

    // 1. Exact log-space prior mass inside & outside
    let log_pr_in_raw = log_prior_interval(eff_lo, eff_hi, prior);
    let mut log_pr_out_raw = f64::NEG_INFINITY;
    for &(oa, ob) in &out_intervals {
        log_pr_out_raw = log_add_exp(log_pr_out_raw, log_prior_interval(oa, ob, prior));
    }
    if !log_pr_in_raw.is_finite() || !log_pr_out_raw.is_finite() {
        return Err(BfError::Numerical(
            "Equivalence prior interval mass is non-finite".into(),
        ));
    }
    let log_pr_norm = log_add_exp(log_pr_in_raw, log_pr_out_raw);
    let log_prior_prob_in = log_pr_in_raw - log_pr_norm;
    let log_prior_prob_out = log_pr_out_raw - log_pr_norm;

    // 2. Exact log-space unnormalized posterior mass inside & outside (zero 1 - cdf cancellation!)
    let sqrt_n = n_eff.sqrt();
    let delta_hat = t / sqrt_n;
    let data_scale = (1.0 / sqrt_n).max(1e-5);
    let p_loc = prior_location(prior);
    let p_scale = prior_scale(prior);
    let log_f = |d: f64| log_dnct(t, df, sqrt_n * d) + log_prior_density(d, prior);

    let (log_po_in_raw, _) = integrate_log_delta_interval(
        log_f,
        eff_lo,
        eff_hi,
        delta_hat,
        data_scale,
        p_loc,
        p_scale,
        1e-10,
        256,
    );
    let mut log_po_out_raw = f64::NEG_INFINITY;
    for &(oa, ob) in &out_intervals {
        let (lv, _) = integrate_log_delta_interval(
            log_f,
            oa,
            ob,
            delta_hat,
            data_scale,
            p_loc,
            p_scale,
            1e-10,
            256,
        );
        log_po_out_raw = log_add_exp(log_po_out_raw, lv);
    }
    if !log_po_in_raw.is_finite() && !log_po_out_raw.is_finite() {
        return Err(BfError::Numerical(
            "Equivalence posterior integration produced non-finite mass on both regions".into(),
        ));
    }

    let log_po_norm = log_add_exp(log_po_in_raw, log_po_out_raw);
    let log_post_prob_in = log_po_in_raw - log_po_norm;
    let log_post_prob_out = log_po_out_raw - log_po_norm;

    let prior_prob_in = log_prior_prob_in.exp().clamp(0.0, 1.0);
    let prior_prob_out = log_prior_prob_out.exp().clamp(0.0, 1.0);
    let post_prob_in = log_post_prob_in.exp().clamp(0.0, 1.0);
    let post_prob_out = log_post_prob_out.exp().clamp(0.0, 1.0);

    let bf_in_all = (log_post_prob_in - log_prior_prob_in).exp();
    let bf_out_all = (log_post_prob_out - log_prior_prob_out).exp();
    let log_bf_in_out = (log_po_in_raw - log_po_out_raw) - (log_pr_in_raw - log_pr_out_raw);
    let bf_in_out = log_bf_in_out.exp();

    Ok(EquivalenceTTestResult {
        prior_prob_in,
        prior_prob_out,
        post_prob_in,
        post_prob_out,
        bf_in_all,
        bf_out_all,
        bf_in_out,
        log_bf_in_out,
        log_bf10: base.log_bf10,
        t_stat: t,
        df,
        n_eff,
    })
}
