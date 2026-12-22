//! Rouder et al. (2009) JZS Bayesian t-tests (one-sample, paired, independent).
//!
//! Uses log-space peak-stabilized adaptive Gauss-Kronrod quadrature so even extreme
//! t-statistics (e.g. t = 100) compute accurately without overflow or underflow.

use rayon::prelude::*;

use crate::error::{BfError, Result};
use crate::math::quad::{quad_log_inf, quad_log_semi_inf_lower, quad_log_semi_inf_upper};
use crate::math::special::{log_add_exp, log_dinv_chisq_1_log_g, sample_mean_sd};
use crate::ttest::informed::{informed_posterior_curve, informed_posterior_summary, informed_ttest_bf_from_stat};
use crate::ttest::{Alternative, EffectSizePrior, PosteriorCurve, PosteriorSummary, TTestResult};

#[inline]
fn softplus(x: f64) -> f64 {
    if x > 37.0 {
        x
    } else if x < -37.0 {
        x.exp()
    } else if x >= 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Compute the default JZS Bayes factor from sufficient statistics `(t, n1, n2_opt)`.
///
/// - If `n2_opt` is `None`: one-sample or paired t-test (`n_eff = n1`, `df = n1 - 1`).
/// - If `n2_opt` is `Some(n2)`: independent two-sample t-test (`n_eff = n1*n2/(n1+n2)`, `df = n1 + n2 - 2`).
/// - `rscale`: Cauchy prior scale on effect size `delta` (JASP default: `sqrt(2)/2`).
// @method: jzs-ttest-bf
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

    // One-sided JZS: skip the unused two-sided integral and directly integrate the exact
    // noncentral-t log-posterior over [0, +inf) or (-inf, 0].
    if alternative != Alternative::TwoSided {
        return informed_ttest_bf_from_stat(
            t,
            n1,
            n2_opt,
            EffectSizePrior::InformedCauchy {
                location: 0.0,
                scale: rscale,
            },
            alternative,
        );
    }

    // Two-sided JZS integral over u = ln(g) in (-inf, +inf):
    // log BF10(g) = -0.5 * ln(1 + n_eff * g)
    //               - 0.5 * (df + 1) * [ln(1 + t^2 / ((1 + n_eff * g) * df)) - ln(1 + t^2 / df)]
    // Plus log p(u) = ln(r) - 0.5*ln(2*pi) - 0.5*u - 0.5 * r^2 * exp(-u).
    let t2 = t * t;
    let ln_n = n_eff.ln();
    let log_t2_df = if t2 > 0.0 { (t2 / df).ln() } else { f64::NEG_INFINITY };
    let log_null_denom = if t2 > 0.0 { (t2 / df).ln_1p() } else { 0.0 };

    let log_integrand = |u: f64| -> f64 {
        if !u.is_finite() || u < -700.0 || u > 700.0 {
            return f64::NEG_INFINITY;
        }
        let log_1p_ng = softplus(u + ln_n);
        let log_lik_ratio = if t2 == 0.0 {
            -0.5 * log_1p_ng
        } else {
            -0.5 * log_1p_ng - 0.5 * (df + 1.0) * (softplus(log_t2_df - log_1p_ng) - log_null_denom)
        };
        log_lik_ratio + log_dinv_chisq_1_log_g(u, rscale)
    };

    // Multi-mode scan covering BOTH tiny rscale (e.g. rscale = 1e-20 -> u_prior = -92)
    // and large-signal / bimodal JZS peaks!
    let u_prior = 2.0 * rscale.ln();
    let mut grid: Vec<f64> = vec![
        -60.0, -40.0, -25.0, -15.0, -8.0, -4.0, -2.0, 0.0, 2.0, 4.0, 8.0, 15.0, 25.0, 40.0, 60.0,
    ];
    if u_prior.is_finite() {
        for off in [-4.0, -1.5, 0.0, 1.5, 4.0] {
            let p = u_prior + off;
            if (-680.0..=680.0).contains(&p) {
                grid.push(p);
            }
        }
    }
    if t2 > 0.0 {
        let u_data = (t2 / n_eff).ln();
        if u_data.is_finite() {
            for off in [-3.0, 0.0, 3.0] {
                let p = u_data + off;
                if (-680.0..=680.0).contains(&p) {
                    grid.push(p);
                }
            }
        }
    }
    grid.sort_by(|a, b| a.total_cmp(b));
    grid.dedup_by(|a, b| (*a - *b).abs() < 1e-6);

    let vals: Vec<f64> = grid.iter().map(|&u| log_integrand(u)).collect();
    let mut modes: Vec<(f64, f64)> = Vec::new();
    for i in 0..grid.len() {
        let vi = vals[i];
        if !vi.is_finite() {
            continue;
        }
        let left_ok = i == 0 || !vals[i - 1].is_finite() || vi >= vals[i - 1];
        let right_ok = i + 1 == grid.len() || !vals[i + 1].is_finite() || vi >= vals[i + 1];
        if left_ok && right_ok {
            let mut a = if i > 0 { grid[i - 1] } else { grid[i] - 4.0 };
            let mut b = if i + 1 < grid.len() {
                grid[i + 1]
            } else {
                grid[i] + 4.0
            };
            const INV_PHI: f64 = 0.618_033_988_749_894_9;
            let mut c = b - INV_PHI * (b - a);
            let mut d = a + INV_PHI * (b - a);
            let mut fc = log_integrand(c);
            let mut fd = log_integrand(d);
            for _ in 0..45 {
                if (b - a).abs() < 1e-10 * (1.0 + a.abs() + b.abs()) {
                    break;
                }
                if fc >= fd {
                    b = d;
                    d = c;
                    fd = fc;
                    c = b - INV_PHI * (b - a);
                    fc = log_integrand(c);
                } else {
                    a = c;
                    c = d;
                    fc = fd;
                    d = a + INV_PHI * (b - a);
                    fd = log_integrand(d);
                }
            }
            let um = 0.5 * (a + b);
            let fm = log_integrand(um);
            if fm.is_finite() && !modes.iter().any(|&(pu, _)| (pu - um).abs() < 1e-2) {
                modes.push((um, fm));
            }
        }
    }
    modes.sort_by(|a, b| b.1.total_cmp(&a.1));

    let (log_bf10_two_sided, rel_err) =
        if modes.len() >= 2 && (modes[0].1 - modes[1].1).abs() < 35.0 {
            let (u_lo, u_hi) = if modes[0].0 < modes[1].0 {
                (modes[0].0, modes[1].0)
            } else {
                (modes[1].0, modes[0].0)
            };
            let split = 0.5 * (u_lo + u_hi);
            let (l1, e1) = quad_log_semi_inf_lower(log_integrand, split, &[u_lo], 1e-10, 200);
            let (l2, e2) = quad_log_semi_inf_upper(log_integrand, split, &[u_hi], 1e-10, 200);
            let total = log_add_exp(l1, l2);
            let err = if total.is_finite() {
                let w1 = if l1.is_finite() { (l1 - total).exp() } else { 0.0 };
                let w2 = if l2.is_finite() { (l2 - total).exp() } else { 0.0 };
                w1 * e1.max(0.0) + w2 * e2.max(0.0)
            } else {
                f64::NAN
            };
            (total, err)
        } else {
            let center = modes.first().map(|&(u, _)| u).unwrap_or(u_prior.clamp(-600.0, 600.0));
            quad_log_inf(log_integrand, center, 2.0, 1e-10, 200)
        };

    if !log_bf10_two_sided.is_finite() {
        return Err(BfError::Numerical(format!(
            "JZS t-test quadrature produced non-finite log_bf10 (t={t}, n_eff={n_eff}, rscale={rscale})"
        )));
    }

    Ok(TTestResult {
        log_bf10: log_bf10_two_sided,
        bf10: log_bf10_two_sided.exp(),
        bf01: (-log_bf10_two_sided).exp(),
        rel_error: rel_err,
        t_stat: t,
        df,
        n_eff,
    })
}

/// One-sample Bayesian t-test against `mu0` (default 0.0).
// @method: jzs-ttest-one-sample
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
// @method: jzs-ttest-paired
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
// @method: jzs-ttest-independent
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
// @method: jzs-ttest-robustness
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
/// for a one-sample test, optionally at specific `checkpoints` using O(N) centered prefix sums.
pub fn sequential_one_sample(
    x: &[f64],
    mu0: f64,
    prior: EffectSizePrior,
    alternative: Alternative,
) -> Result<Vec<(usize, f64)>> {
    sequential_one_sample_at(x, mu0, None, prior, alternative)
}

/// Parallel one-sample / paired sequential analysis with optional checkpoint indices (`k` in `2..=x.len()`).
// @method: jzs-ttest-sequential-one-sample
pub fn sequential_one_sample_at(
    x: &[f64],
    mu0: f64,
    checkpoints: Option<&[usize]>,
    prior: EffectSizePrior,
    alternative: Alternative,
) -> Result<Vec<(usize, f64)>> {
    let n = x.len();
    if n < 2 {
        return Err(BfError::InsufficientData(
            "Need at least 2 observations".into(),
        ));
    }
    let shift = x.iter().map(|&v| v - mu0).sum::<f64>() / (n as f64);
    let mut csum = Vec::with_capacity(n);
    let mut csq = Vec::with_capacity(n);
    let mut s = 0.0;
    let mut sq = 0.0;
    for &v in x {
        let d = (v - mu0) - shift;
        s += d;
        sq += d * d;
        csum.push(s);
        csq.push(sq);
    }

    let pts: Vec<usize> = match checkpoints {
        Some(cp) => cp.iter().copied().filter(|&k| k >= 2 && k <= n).collect(),
        None => (2..=n).collect(),
    };

    pts.into_par_iter()
        .map(|k| {
            let sk = csum[k - 1];
            let ssk = (csq[k - 1] - (sk * sk) / (k as f64)).max(0.0);
            let sd = (ssk / ((k - 1) as f64)).sqrt();
            let se = sd / (k as f64).sqrt();
            if se <= 0.0 || !se.is_finite() {
                return Ok((k, 0.0));
            }
            let mean_k = shift + sk / (k as f64);
            let t = mean_k / se;
            let res = dispatch_prior_ttest(t, k, None, prior, alternative)?;
            Ok((k, res.log_bf10))
        })
        .collect()
}

/// Parallel independent two-sample sequential analysis using O(N) centered prefix sums.
///
/// `groups` marks each observation as `0` (group 1), `1` (group 2), or any other value (ignored).
/// Evaluates all valid indices where `n1 >= 2 && n2 >= 2`, or sub-sampled `max_points` checkpoints.
// @method: jzs-ttest-sequential-independent
pub fn sequential_independent(
    values: &[f64],
    groups: &[u8],
    max_points: Option<usize>,
    prior: EffectSizePrior,
    alternative: Alternative,
) -> Result<Vec<(usize, f64)>> {
    let n = values.len();
    if groups.len() != n {
        return Err(BfError::InvalidInput(
            "values and groups must have the same length".into(),
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut finite_sum = 0.0;
    let mut finite_cnt = 0usize;
    for (&v, &g) in values.iter().zip(groups.iter()) {
        if v.is_finite() && (g == 0 || g == 1) {
            finite_sum += v;
            finite_cnt += 1;
        }
    }
    if finite_cnt < 4 {
        return Ok(Vec::new());
    }
    let shift = finite_sum / (finite_cnt as f64);

    let mut c1_n = Vec::with_capacity(n);
    let mut c2_n = Vec::with_capacity(n);
    let mut c1_sum = Vec::with_capacity(n);
    let mut c2_sum = Vec::with_capacity(n);
    let mut c1_sq = Vec::with_capacity(n);
    let mut c2_sq = Vec::with_capacity(n);
    let mut valid_idx = Vec::new();

    let (mut n1, mut n2) = (0usize, 0usize);
    let (mut s1, mut s2) = (0.0, 0.0);
    let (mut q1, mut q2) = (0.0, 0.0);
    for (i, (&v, &g)) in values.iter().zip(groups.iter()).enumerate() {
        if v.is_finite() {
            let c = v - shift;
            if g == 0 {
                n1 += 1;
                s1 += c;
                q1 += c * c;
            } else if g == 1 {
                n2 += 1;
                s2 += c;
                q2 += c * c;
            }
        }
        c1_n.push(n1);
        c2_n.push(n2);
        c1_sum.push(s1);
        c2_sum.push(s2);
        c1_sq.push(q1);
        c2_sq.push(q2);
        if n1 >= 2 && n2 >= 2 {
            valid_idx.push(i);
        }
    }

    if valid_idx.is_empty() {
        return Ok(Vec::new());
    }

    let checkpoints: Vec<usize> = match max_points {
        Some(cap) if valid_idx.len() > cap && cap >= 2 => {
            let m = valid_idx.len();
            let mut picked = Vec::with_capacity(cap);
            let mut last = usize::MAX;
            for j in 0..cap {
                let pos = (j * (m - 1)) / (cap - 1);
                let idx = valid_idx[pos];
                if idx != last {
                    picked.push(idx);
                    last = idx;
                }
            }
            picked
        }
        _ => valid_idx,
    };

    checkpoints
        .into_par_iter()
        .map(|k| {
            let n1k = c1_n[k];
            let n2k = c2_n[k];
            let s1k = c1_sum[k];
            let s2k = c2_sum[k];
            let ss1 = (c1_sq[k] - (s1k * s1k) / (n1k as f64)).max(0.0);
            let ss2 = (c2_sq[k] - (s2k * s2k) / (n2k as f64)).max(0.0);
            let df = (n1k + n2k - 2) as f64;
            let sp = ((ss1 + ss2) / df).sqrt();
            let se = sp * (1.0 / (n1k as f64) + 1.0 / (n2k as f64)).sqrt();
            if se <= 0.0 || !se.is_finite() {
                return Ok((k + 1, 0.0));
            }
            let t = (s1k / (n1k as f64) - s2k / (n2k as f64)) / se;
            let res = dispatch_prior_ttest(t, n1k, Some(n2k), prior, alternative)?;
            Ok((k + 1, res.log_bf10))
        })
        .collect()
}
