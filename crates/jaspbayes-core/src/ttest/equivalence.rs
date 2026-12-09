//! Bayesian Equivalence T-Tests (Morey & Rouder, 2011; Linde et al., 2023).
//!
//! Matches JASP's `jaspEquivalenceTTests` module (`.equivalence_bf_t` and
//! `.equivalence_bf_normal`) across default Cauchy, informed Cauchy, informed
//! Student-t, and informed Normal priors for one-sample, paired, and independent
//! designs, both two-sided and one-sided.

use serde::{Deserialize, Serialize};

use crate::error::{BfError, Result};
use crate::math::quad::quad_finite;
use crate::math::special::log_dt;
use crate::ttest::informed::{
    informed_ttest_bf_from_stat, posterior_cdf_untruncated, posterior_pdf_untruncated, prior_cdf_at,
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

/// Compute Bayesian equivalence t-test Bayes factors from sufficient statistics
/// for equivalence interval `[lower, upper]` on standardized effect size `delta`.
pub fn equivalence_ttest_bf_from_stat(
    t: f64,
    n1: usize,
    n2_opt: Option<usize>,
    lower: f64,
    upper: f64,
    prior: EffectSizePrior,
    alternative: Alternative,
) -> Result<EquivalenceTTestResult> {
    if lower >= upper || lower.is_nan() || upper.is_nan() {
        return Err(BfError::InvalidInput(
            "Equivalence bounds must satisfy lower < upper".into(),
        ));
    }

    // Clip equivalence interval to the support of `alternative`
    let (eff_lo, eff_hi) = match alternative {
        Alternative::TwoSided => (lower, upper),
        Alternative::Greater => (lower.max(0.0), upper),
        Alternative::Less => (lower, upper.min(0.0)),
    };
    if eff_lo >= eff_hi {
        return Err(BfError::InvalidInput(
            "Equivalence interval has zero overlap with the alternative hypothesis".into(),
        ));
    }

    let base = informed_ttest_bf_from_stat(t, n1, n2_opt, prior, Alternative::TwoSided)?;
    let log_marg_h1 = base.log_bf10 + log_dt(t, base.df);
    let n_eff = base.n_eff;
    let df = base.df;

    // 1. Exact prior mass in [eff_lo, eff_hi], normalized by support of `alternative`
    let prior_norm = match alternative {
        Alternative::TwoSided => 1.0,
        Alternative::Greater => (1.0 - prior_cdf_at(0.0, prior)).max(1e-300),
        Alternative::Less => prior_cdf_at(0.0, prior).max(1e-300),
    };
    let prior_in_raw = (prior_cdf_at(eff_hi, prior) - prior_cdf_at(eff_lo, prior)).clamp(0.0, 1.0);
    let prior_prob_in = (prior_in_raw / prior_norm).clamp(1e-300, 1.0 - 1e-16);
    let prior_prob_out = (1.0 - prior_prob_in).max(1e-300);

    // 2. Exact posterior mass in [eff_lo, eff_hi]
    // Use direct finite quadrature when both bounds are finite (avoids catastrophic cancellation
    // when posterior mass in [eff_lo, eff_hi] is very small!).
    let post_in_raw = if eff_lo.is_finite() && eff_hi.is_finite() {
        let pdf = |d: f64| posterior_pdf_untruncated(d, t, n_eff, df, prior, log_marg_h1);
        quad_finite(pdf, eff_lo, eff_hi, 1e-13, 1e-10, 128)
            .value
            .clamp(0.0, 1.0)
    } else if eff_lo.is_infinite() {
        posterior_cdf_untruncated(eff_hi, t, n_eff, df, prior, log_marg_h1)
    } else {
        1.0 - posterior_cdf_untruncated(eff_lo, t, n_eff, df, prior, log_marg_h1)
    };

    let post_norm = match alternative {
        Alternative::TwoSided => 1.0,
        Alternative::Greater => {
            (1.0 - posterior_cdf_untruncated(0.0, t, n_eff, df, prior, log_marg_h1)).max(1e-300)
        }
        Alternative::Less => {
            posterior_cdf_untruncated(0.0, t, n_eff, df, prior, log_marg_h1).max(1e-300)
        }
    };

    let post_prob_in = (post_in_raw / post_norm).clamp(0.0, 1.0);
    let post_prob_out = (1.0 - post_prob_in).clamp(0.0, 1.0);

    let bf_in_all = post_prob_in / prior_prob_in;
    let bf_out_all = post_prob_out / prior_prob_out;
    let log_bf_in_out = if post_prob_in <= 0.0 {
        f64::NEG_INFINITY
    } else if post_prob_out <= 0.0 {
        f64::INFINITY
    } else {
        post_prob_in.ln() - prior_prob_in.ln() - post_prob_out.ln() + prior_prob_out.ln()
    };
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
