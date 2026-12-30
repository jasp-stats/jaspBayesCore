//! Exact Student-t Fractional & Adjusted Fractional Bayes Factors (`BF.t_test`).
//!
//! Covers all 3 t-test designs in `jaspBfpack`:
//! 1. One-sample Student-t test (`y = None`)
//! 2. Paired-samples Student-t test (`y = Some`, `paired = true`)
//! 3. Independent two-sample Student-t test (`y = Some`, `paired = false`):
//!    - Equal variances (`var_equal = true`): exact closed-form Student-t FBF & AFBF
//!      matching `BFpack::BF.t_test` -> `BF.lm`, supporting both 1-parameter (`difference`)
//!      and 2-parameter (`[group1, group2]`) confirmatory hypotheses!
//!    - Unequal variances (`var_equal = false`, Welch / Behrens–Fisher): exact 1D
//!      Student-t convolution posterior + exact closed-form Cauchy(`mu_0`, `gamma_1 + gamma_2`)
//!      fractional prior (zero Monte Carlo noise, zero tail underflow!), plus 2-parameter
//!      independent `(mu1, mu2)` support!

use std::f64::consts::{FRAC_PI_2, LN_2};

use nalgebra::{DMatrix, DVector};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::bfpack::constraints::{
    classify_complement, compute_common_boundary, ineq_1d_interval, merge_1d_intervals,
    ComplementTopology, HypothesisSpec,
};
use crate::bfpack::gaussian::{
    build_confirmatory_result, normalize_prior_explo_3, ConfirmatoryResult, ExploratoryRow,
    ParamEstimate,
};
use crate::bfpack::lm::{student_complement_measure, student_measures, BfType};
use crate::bfpack::orthant::{log_t_cdf, log_t_interval_prob, log_t_sf};
use crate::error::{BfError, Result};
use crate::math::qmc::{random_shifts, shifted_halton_point};
use crate::math::quad::quad_finite;
use crate::math::special::{log1mexp, log_dcauchy, log_dt, log_dt_scaled, logsumexp, t_ppf};

/// Complete t-test FBF/AFBF result (`BF.t_test`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TTestBfResult {
    pub bf_type: BfType,
    pub test_kind: String,
    pub var_equal: bool,
    pub mu_null: f64,
    pub exploratory: ExploratoryRow,
    pub prior_hyp_explo: [f64; 3],
    pub estimates: Vec<ParamEstimate>,
    pub confirmatory: Option<ConfirmatoryResult>,
    pub log_bf: bool,
}

fn sample_mean_var(xs: &[f64]) -> Result<(f64, f64)> {
    let n = xs.len();
    if n < 2 {
        return Err(BfError::InsufficientData(
            "Each group requires at least 2 observations".into(),
        ));
    }
    if xs.iter().any(|v| !v.is_finite()) {
        return Err(BfError::InvalidInput(
            "Data contains non-finite (NaN/Inf) values".into(),
        ));
    }
    let nf = n as f64;
    let mean = xs.iter().sum::<f64>() / nf;
    let ss: f64 = xs.iter().map(|&v| (v - mean) * (v - mean)).sum();
    let var = ss / ((n - 1) as f64);
    if var <= 0.0 {
        return Err(BfError::InvalidInput(
            "Sample variance must be strictly positive".into(),
        ));
    }
    Ok((mean, var))
}

// ── Exact Behrens–Fisher 1D Convolution (Unequal-Variance Two-Sample) ────────

/// Exact log-PDF of `delta = diff_obs + c1 * T_{nu1} + c2 * T_{nu2}` evaluated at `x`,
/// where `T_{nu1}` and `T_{nu2}` are independent central Student-t random variables.
///
/// Exploits symmetry (`d = |x - diff_obs|`), exact peak confinement to `[0, d]`,
/// log-space max-factoring, and `u = tan(theta)` tail maps for `< 1e-13` precision
/// even at extreme `|t| = 50` without underflow!
pub fn behrens_fisher_log_pdf(x: f64, diff_obs: f64, c1: f64, nu1: f64, c2: f64, nu2: f64) -> f64 {
    let d = (x - diff_obs).abs();
    let log_g = |u: f64| -> f64 {
        log_dt_scaled(u, 0.0, c1, nu1) + log_dt_scaled(d - u, 0.0, c2, nu2)
    };

    // Global maximum lies strictly in [0, d] (both Student-t densities are unimodal around 0)
    let mut m_max = log_g(0.0).max(log_g(d));
    if d > 0.0 {
        let n_scan = 64usize;
        for i in 1..n_scan {
            let u = d * (i as f64) / (n_scan as f64);
            let val = log_g(u);
            if val > m_max {
                m_max = val;
            }
        }
        // Check close to both peaks when d is large
        for &offset in &[0.25, 0.5, 1.0, 2.0] {
            if offset * c1 < d {
                m_max = m_max.max(log_g(offset * c1));
            }
            if offset * c2 < d {
                m_max = m_max.max(log_g(d - offset * c2));
            }
        }
    }

    // Left tail (-inf, 0]: u = -c1 * tan(theta), theta in [0, pi/2)
    let left_int = quad_finite(
        |theta: f64| -> f64 {
            let (s, c) = theta.sin_cos();
            if c <= 1e-15 {
                return 0.0;
            }
            let u = -c1 * (s / c);
            let val = log_g(u) - m_max + c1.ln() - 2.0 * c.ln();
            if val < -740.0 || !val.is_finite() {
                0.0
            } else {
                val.exp()
            }
        },
        0.0,
        FRAC_PI_2,
        0.0,
        1e-12,
        128,
    )
    .value;

    // Right tail [d, +inf): u = d + c2 * tan(theta), theta in [0, pi/2)
    let right_int = quad_finite(
        |theta: f64| -> f64 {
            let (s, c) = theta.sin_cos();
            if c <= 1e-15 {
                return 0.0;
            }
            let u = d + c2 * (s / c);
            let val = log_g(u) - m_max + c2.ln() - 2.0 * c.ln();
            if val < -740.0 || !val.is_finite() {
                0.0
            } else {
                val.exp()
            }
        },
        0.0,
        FRAC_PI_2,
        0.0,
        1e-12,
        128,
    )
    .value;

    // Middle [0, d] with breakpoints near both peaks so narrow spikes are resolved exactly
    let mut mid_int = 0.0_f64;
    if d > 0.0 {
        let mut pts = vec![0.0, d];
        for &mult in &[2.0, 8.0] {
            if mult * c1 < d {
                pts.push(mult * c1);
            }
            if d - mult * c2 > 0.0 {
                pts.push(d - mult * c2);
            }
        }
        pts.push(0.5 * d);
        pts.sort_by(|a, b| a.total_cmp(b));
        pts.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * (1.0 + a.abs()));
        for w in pts.windows(2) {
            let r = quad_finite(
                |u: f64| -> f64 {
                    let val = log_g(u) - m_max;
                    if val < -740.0 || !val.is_finite() {
                        0.0
                    } else {
                        val.exp()
                    }
                },
                w[0],
                w[1],
                0.0,
                1e-12,
                128,
            );
            mid_int += r.value;
        }
    }

    let total = left_int + mid_int + right_int;
    if total > 0.0 && total.is_finite() {
        m_max + total.ln()
    } else {
        f64::NEG_INFINITY
    }
}

/// Exact log survival probability `ln P(c1 * T_{nu1} + c2 * T_{nu2} > d)` for `d >= 0`.
fn behrens_fisher_log_sf_nonneg(d: f64, c1: f64, nu1: f64, c2: f64, nu2: f64) -> f64 {
    if d <= 0.0 {
        return -LN_2;
    }
    if d.is_infinite() {
        return f64::NEG_INFINITY;
    }
    // P(c1 * T1 + c2 * T2 > d) = int_{-inf}^{inf} f_{t,nu1}(v) * S_{t,nu2}((d - c1*v) / c2) dv
    // Change variable v = tan(theta), theta in (-pi/2, pi/2)
    let log_h = |theta: f64| -> f64 {
        let (s, c) = theta.sin_cos();
        if c <= 1e-15 {
            return f64::NEG_INFINITY;
        }
        let v = s / c;
        log_dt(v, nu1) + log_t_sf((d - c1 * v) / c2, nu2) - 2.0 * c.ln()
    };

    let theta_d = (d / c1).atan();
    let mut pts = vec![-FRAC_PI_2, 0.0, theta_d, FRAC_PI_2];
    if theta_d > 0.1 {
        pts.push(0.5 * theta_d);
    }
    let eps_d = ((d + 2.0 * c2) / c1).atan();
    if eps_d < FRAC_PI_2 - 1e-8 {
        pts.push(eps_d);
    }
    let eps_m = ((d - 2.0 * c2) / c1).atan();
    if eps_m > -FRAC_PI_2 + 1e-8 && eps_m < FRAC_PI_2 - 1e-8 {
        pts.push(eps_m);
    }
    pts.sort_by(|a, b| a.total_cmp(b));
    pts.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

    // Find max of log_h across breakpoints and subinterval midpoints for log-space stability
    let mut m_max = f64::NEG_INFINITY;
    for w in pts.windows(2) {
        for i in 0..=16 {
            let th = w[0] + (w[1] - w[0]) * (i as f64) / 16.0;
            if th > -FRAC_PI_2 + 1e-14 && th < FRAC_PI_2 - 1e-14 {
                let val = log_h(th);
                if val.is_finite() && val > m_max {
                    m_max = val;
                }
            }
        }
    }
    if !m_max.is_finite() {
        return f64::NEG_INFINITY;
    }

    let mut total = 0.0_f64;
    for w in pts.windows(2) {
        let r = quad_finite(
            |th: f64| -> f64 {
                let val = log_h(th) - m_max;
                if val < -740.0 || !val.is_finite() {
                    0.0
                } else {
                    val.exp()
                }
            },
            w[0],
            w[1],
            0.0,
            1e-12,
            128,
        );
        total += r.value;
    }
    if total > 0.0 && total.is_finite() {
        (m_max + total.ln()).min(0.0)
    } else {
        f64::NEG_INFINITY
    }
}

/// Exact log-CDF `ln P(delta <= x)` for Behrens–Fisher `delta = diff_obs + c1*T_{nu1} + c2*T_{nu2}`.
pub fn behrens_fisher_log_cdf(x: f64, diff_obs: f64, c1: f64, nu1: f64, c2: f64, nu2: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    let delta = x - diff_obs;
    if delta == 0.0 {
        -LN_2
    } else if delta < 0.0 {
        behrens_fisher_log_sf_nonneg(-delta, c1, nu1, c2, nu2)
    } else {
        let log_s = behrens_fisher_log_sf_nonneg(delta, c1, nu1, c2, nu2);
        log1mexp(-log_s)
    }
}

/// Exact log-SF `ln P(delta > x)` for Behrens–Fisher `delta = diff_obs + c1*T_{nu1} + c2*T_{nu2}`.
pub fn behrens_fisher_log_sf(x: f64, diff_obs: f64, c1: f64, nu1: f64, c2: f64, nu2: f64) -> f64 {
    behrens_fisher_log_cdf(2.0 * diff_obs - x, diff_obs, c1, nu1, c2, nu2)
}

/// Exact log interval probability `ln P(lb < delta < ub)` for Behrens–Fisher distribution.
fn behrens_fisher_log_interval(
    lb: f64,
    ub: f64,
    diff_obs: f64,
    c1: f64,
    nu1: f64,
    c2: f64,
    nu2: f64,
) -> f64 {
    if lb >= ub {
        return f64::NEG_INFINITY;
    }
    if lb == f64::NEG_INFINITY && ub == f64::INFINITY {
        return 0.0;
    }
    if lb == f64::NEG_INFINITY {
        return behrens_fisher_log_cdf(ub, diff_obs, c1, nu1, c2, nu2);
    }
    if ub == f64::INFINITY {
        return behrens_fisher_log_sf(lb, diff_obs, c1, nu1, c2, nu2);
    }
    if lb >= diff_obs {
        let lsa = behrens_fisher_log_sf(lb, diff_obs, c1, nu1, c2, nu2);
        let lsb = behrens_fisher_log_sf(ub, diff_obs, c1, nu1, c2, nu2);
        if lsb >= lsa {
            f64::NEG_INFINITY
        } else {
            lsa + log1mexp(lsa - lsb)
        }
    } else if ub <= diff_obs {
        let lpa = behrens_fisher_log_cdf(lb, diff_obs, c1, nu1, c2, nu2);
        let lpb = behrens_fisher_log_cdf(ub, diff_obs, c1, nu1, c2, nu2);
        if lpa >= lpb {
            f64::NEG_INFINITY
        } else {
            lpb + log1mexp(lpb - lpa)
        }
    } else {
        let lt = logsumexp(&[
            behrens_fisher_log_cdf(lb, diff_obs, c1, nu1, c2, nu2),
            behrens_fisher_log_sf(ub, diff_obs, c1, nu1, c2, nu2),
        ]);
        if lt >= 0.0 {
            f64::NEG_INFINITY
        } else {
            log1mexp(-lt)
        }
    }
}

/// Exact upper quantile `q > 0` such that `P(c1 * T_{nu1} + c2 * T_{nu2} > q) = tail_p`
/// via bracketed bisection on `behrens_fisher_log_sf_nonneg`.
fn behrens_fisher_upper_quantile(tail_p: f64, c1: f64, nu1: f64, c2: f64, nu2: f64) -> f64 {
    let target = tail_p.ln();
    let scale = c1.hypot(c2);
    let mut lo = 0.0_f64;
    let mut hi = scale * t_ppf(1.0 - tail_p, nu1.min(nu2)).max(1.0);
    while behrens_fisher_log_sf_nonneg(hi, c1, nu1, c2, nu2) > target && hi < 1e12 * scale {
        hi *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if (hi - lo) <= 1e-13 * (1.0 + mid) {
            return mid;
        }
        if behrens_fisher_log_sf_nonneg(mid, c1, nu1, c2, nu2) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Exact equal-variance Student-t FBF & AFBF (`one_sample`, `paired`, or `two_sample_equal`).
// @method: bfpack-ttest-equal
#[allow(clippy::too_many_arguments)]
pub fn ttest_equal_var_bf(
    x: &[f64],
    y: Option<&[f64]>,
    paired: bool,
    mu: f64,
    bf_type: BfType,
    hypotheses: Option<&[HypothesisSpec]>,
    complement: bool,
    prior_hyp_explo: Option<[f64; 3]>,
    prior_hyp_conf: Option<&[f64]>,
    cov_prob: f64,
    iter: usize,
    log_bf: bool,
    seed: u64,
) -> Result<TTestBfResult> {
    if !mu.is_finite() {
        return Err(BfError::InvalidInput("mu must be finite".into()));
    }
    if !(cov_prob > 0.0 && cov_prob < 1.0) {
        return Err(BfError::InvalidInput(
            "cov_prob must lie strictly between 0 and 1".into(),
        ));
    }
    let prior_explo = normalize_prior_explo_3(prior_hyp_explo)?;
    let alpha_half = 0.5 * (1.0 - cov_prob);

    let is_one_pop = y.is_none() || paired;
    if is_one_pop {
        let data: Vec<f64> = match y {
            None => x.to_vec(),
            Some(yv) => {
                if x.len() != yv.len() {
                    return Err(BfError::InvalidInput(format!(
                        "Paired t-test requires equal lengths (got {} and {})",
                        x.len(),
                        yv.len()
                    )));
                }
                x.iter().zip(yv.iter()).map(|(&a, &b)| a - b).collect()
            }
        };
        let n = data.len();
        let (xbar, var) = sample_mean_var(&data)?;
        let nf = n as f64;
        let df_n = (n - 1) as f64;
        let df_0 = 1.0_f64;
        let scale_n = var / nf;
        let scale_0 = ((n - 1) as f64 / nf) * var;
        let sd_n = scale_n.sqrt();
        let sd_0 = scale_0.sqrt();
        let param_name = if y.is_none() { "mu" } else { "difference" };
        let test_kind = if y.is_none() {
            "one_sample"
        } else {
            "paired_samples"
        };

        // Exploratory test relative to `mu`
        let mu0_explo = match bf_type {
            BfType::Afbf => mu,
            BfType::Fbf => xbar,
        };
        let rf = [
            log_dt_scaled(mu, xbar, sd_n, df_n),
            log_t_cdf((mu - xbar) / sd_n, df_n),
            log_t_sf((mu - xbar) / sd_n, df_n),
        ];
        let rc = [
            log_dt_scaled(mu, mu0_explo, sd_0, df_0),
            log_t_cdf((mu - mu0_explo) / sd_0, df_0),
            log_t_sf((mu - mu0_explo) / sd_0, df_0),
        ];
        let lbf = [rf[0] - rc[0], rf[1] - rc[1], rf[2] - rc[2]];
        let lun = [
            if prior_explo[0] > 0.0 { lbf[0] + prior_explo[0].ln() } else { f64::NEG_INFINITY },
            if prior_explo[1] > 0.0 { lbf[1] + prior_explo[1].ln() } else { f64::NEG_INFINITY },
            if prior_explo[2] > 0.0 { lbf[2] + prior_explo[2].ln() } else { f64::NEG_INFINITY },
        ];
        let lse = logsumexp(&lun);
        let exploratory = ExploratoryRow {
            name: param_name.into(),
            bf_tu: if log_bf {
                lbf
            } else {
                [lbf[0].exp(), lbf[1].exp(), lbf[2].exp()]
            },
            php: [
                (lun[0] - lse).exp(),
                (lun[1] - lse).exp(),
                (lun[2] - lse).exp(),
            ],
        };

        let t_crit = t_ppf(1.0 - alpha_half, df_n);
        let estimates = vec![ParamEstimate {
            name: param_name.into(),
            mean: xbar,
            median: xbar,
            ci_lower: xbar - t_crit * sd_n,
            ci_upper: xbar + t_crit * sd_n,
            prob_gt_0: log_t_sf((mu - xbar) / sd_n, df_n).exp(),
        }];

        let confirmatory = if let Some(hyps) = hypotheses {
            if hyps.is_empty() {
                None
            } else {
                for h in hyps {
                    h.validate(1)?;
                }
                let mean0 = match bf_type {
                    BfType::Afbf => {
                        let bnd = compute_common_boundary(hyps, 1);
                        if !bnd.has_common_boundary {
                            return Err(BfError::InvalidInput(
                                "No common boundary point for prior location. Conflicting constraints."
                                    .into(),
                            ));
                        }
                        bnd.prior_mean
                    }
                    BfType::Fbf => DVector::from_element(1, xbar),
                };
                let mean_n = DVector::from_element(1, xbar);
                let s0_mat = DMatrix::from_element(1, 1, scale_0);
                let sn_mat = DMatrix::from_element(1, 1, scale_n);
                let mut log_relcomp = Vec::with_capacity(hyps.len() + 1);
                let mut log_relfit = Vec::with_capacity(hyps.len() + 1);
                let mut labels: Vec<String> = hyps.iter().map(|h| h.label.clone()).collect();
                for h in hyps {
                    log_relcomp.push(student_measures(&mean0, &s0_mat, df_0, h, iter, seed)?);
                    log_relfit.push(student_measures(&mean_n, &sn_mat, df_n, h, iter, seed)?);
                }
                let mut active_complement = false;
                if complement {
                    let mut rng = ChaCha8Rng::seed_from_u64(seed);
                    let topo = classify_complement(hyps, 1, &mut rng);
                    let cc = student_complement_measure(
                        &mean0,
                        &s0_mat,
                        df_0,
                        hyps,
                        &log_relcomp,
                        topo,
                        iter,
                        seed,
                    )?;
                    let cf = student_complement_measure(
                        &mean_n,
                        &sn_mat,
                        df_n,
                        hyps,
                        &log_relfit,
                        topo,
                        iter,
                        seed,
                    )?;
                    if let (Some(c_v), Some(f_v)) = (cc, cf) {
                        log_relcomp.push(c_v);
                        log_relfit.push(f_v);
                        labels.push("complement".into());
                        active_complement = true;
                    }
                }
                Some(build_confirmatory_result(
                    labels,
                    &log_relcomp,
                    &log_relfit,
                    active_complement,
                    complement,
                    prior_hyp_conf,
                    log_bf,
                ))
            }
        } else {
            None
        };

        return Ok(TTestBfResult {
            bf_type,
            test_kind: test_kind.into(),
            var_equal: true,
            mu_null: mu,
            exploratory,
            prior_hyp_explo: prior_explo,
            estimates,
            confirmatory,
            log_bf,
        });
    }

    // Independent two-sample equal-variance Student-t test (exact sufficient statistics)
    let yv = y.unwrap();
    let (m1, v1) = sample_mean_var(x)?;
    let (m2, v2) = sample_mean_var(yv)?;
    let n1 = x.len() as f64;
    let n2 = yv.len() as f64;
    let df_n = n1 + n2 - 2.0;
    let df_0 = 1.0_f64;

    let ss1 = (n1 - 1.0) * v1;
    let ss2 = (n2 - 1.0) * v2;
    let s_pooled = (ss1 + ss2) / df_n;
    let diff = m1 - m2;

    // Exact multi-group minimal training sample fractions: b_g = (P + K) / (J * n_g) = 3 / (2 * n_g)
    // Wait: if max(b_g) > 1 (i.e. n_g == 1, already prevented by n_g >= 2), b_g <= 0.75 <= 1 always!
    let b1 = 1.5 / n1;
    let b2 = 1.5 / n2;
    let s_b = b1 * ss1 + b2 * ss2;
    // Cell-means design X = [1_{g1}, 1_{g2}]: (X_b^T X_b)^{-1} = diag(2/3, 2/3)
    // Difference contrast c = [1, -1]: c^T (X_b^T X_b)^{-1} c = 4/3 => Scale0_diff = (4/3) * S_b
    let scale_n_diff = s_pooled * (1.0 / n1 + 1.0 / n2);
    let scale_0_diff = (4.0 / 3.0) * s_b;
    let sd_n = scale_n_diff.sqrt();
    let sd_0 = scale_0_diff.sqrt();

    let mu0_explo = match bf_type {
        BfType::Afbf => mu,
        BfType::Fbf => diff,
    };
    let rf = [
        log_dt_scaled(mu, diff, sd_n, df_n),
        log_t_cdf((mu - diff) / sd_n, df_n),
        log_t_sf((mu - diff) / sd_n, df_n),
    ];
    let rc = [
        log_dt_scaled(mu, mu0_explo, sd_0, df_0),
        log_t_cdf((mu - mu0_explo) / sd_0, df_0),
        log_t_sf((mu - mu0_explo) / sd_0, df_0),
    ];
    let lbf = [rf[0] - rc[0], rf[1] - rc[1], rf[2] - rc[2]];
    let lun = [
        if prior_explo[0] > 0.0 { lbf[0] + prior_explo[0].ln() } else { f64::NEG_INFINITY },
        if prior_explo[1] > 0.0 { lbf[1] + prior_explo[1].ln() } else { f64::NEG_INFINITY },
        if prior_explo[2] > 0.0 { lbf[2] + prior_explo[2].ln() } else { f64::NEG_INFINITY },
    ];
    let lse = logsumexp(&lun);
    let exploratory = ExploratoryRow {
        name: "difference".into(),
        bf_tu: if log_bf {
            lbf
        } else {
            [lbf[0].exp(), lbf[1].exp(), lbf[2].exp()]
        },
        php: [
            (lun[0] - lse).exp(),
            (lun[1] - lse).exp(),
            (lun[2] - lse).exp(),
        ],
    };

    let t_crit = t_ppf(1.0 - alpha_half, df_n);
    let estimates = vec![
        ParamEstimate {
            name: "difference".into(),
            mean: diff,
            median: diff,
            ci_lower: diff - t_crit * sd_n,
            ci_upper: diff + t_crit * sd_n,
            prob_gt_0: log_t_sf((mu - diff) / sd_n, df_n).exp(),
        },
        ParamEstimate {
            name: "group1".into(),
            mean: m1,
            median: m1,
            ci_lower: m1 - t_crit * (s_pooled / n1).sqrt(),
            ci_upper: m1 + t_crit * (s_pooled / n1).sqrt(),
            prob_gt_0: log_t_sf(-m1 / (s_pooled / n1).sqrt(), df_n).exp(),
        },
        ParamEstimate {
            name: "group2".into(),
            mean: m2,
            median: m2,
            ci_lower: m2 - t_crit * (s_pooled / n2).sqrt(),
            ci_upper: m2 + t_crit * (s_pooled / n2).sqrt(),
            prob_gt_0: log_t_sf(-m2 / (s_pooled / n2).sqrt(), df_n).exp(),
        },
    ];

    // Confirmatory hypotheses: auto-detect 1-param (`difference`) vs 2-param (`[group1, group2]`)
    let confirmatory = if let Some(hyps) = hypotheses {
        if hyps.is_empty() {
            None
        } else {
            let k_hyp = hyps
                .iter()
                .find_map(|h| {
                    h.r_eq
                        .first()
                        .or_else(|| h.r_ineq.first())
                        .map(|r| r.len())
                })
                .unwrap_or(1);
            if k_hyp != 1 && k_hyp != 2 {
                return Err(BfError::InvalidInput(format!(
                    "Two-sample t-test hypotheses must have 1 column (difference) or 2 columns ([group1, group2]), got {k_hyp}"
                )));
            }
            for h in hyps {
                h.validate(k_hyp)?;
            }

            let (mean_n, scale_n, mean_fbf, scale_0) = if k_hyp == 1 {
                (
                    DVector::from_element(1, diff),
                    DMatrix::from_element(1, 1, scale_n_diff),
                    DVector::from_element(1, diff),
                    DMatrix::from_element(1, 1, scale_0_diff),
                )
            } else {
                (
                    DVector::from_vec(vec![m1, m2]),
                    DMatrix::from_diagonal(&DVector::from_vec(vec![s_pooled / n1, s_pooled / n2])),
                    DVector::from_vec(vec![m1, m2]),
                    DMatrix::from_diagonal(&DVector::from_vec(vec![
                        (2.0 / 3.0) * s_b,
                        (2.0 / 3.0) * s_b,
                    ])),
                )
            };

            let mean0 = match bf_type {
                BfType::Afbf => {
                    let bnd = compute_common_boundary(hyps, k_hyp);
                    if !bnd.has_common_boundary {
                        return Err(BfError::InvalidInput(
                            "No common boundary point for prior location. Conflicting constraints."
                                .into(),
                        ));
                    }
                    bnd.prior_mean
                }
                BfType::Fbf => mean_fbf,
            };

            let mut log_relcomp = Vec::with_capacity(hyps.len() + 1);
            let mut log_relfit = Vec::with_capacity(hyps.len() + 1);
            let mut labels: Vec<String> = hyps.iter().map(|h| h.label.clone()).collect();
            for h in hyps {
                log_relcomp.push(student_measures(&mean0, &scale_0, df_0, h, iter, seed)?);
                log_relfit.push(student_measures(&mean_n, &scale_n, df_n, h, iter, seed)?);
            }
            let mut active_complement = false;
            if complement {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                let topo = classify_complement(hyps, k_hyp, &mut rng);
                let cc = student_complement_measure(
                    &mean0,
                    &scale_0,
                    df_0,
                    hyps,
                    &log_relcomp,
                    topo,
                    iter,
                    seed ^ 0x1111,
                )?;
                let cf = student_complement_measure(
                    &mean_n,
                    &scale_n,
                    df_n,
                    hyps,
                    &log_relfit,
                    topo,
                    iter,
                    seed ^ 0x2222,
                )?;
                if let (Some(c_v), Some(f_v)) = (cc, cf) {
                    log_relcomp.push(c_v);
                    log_relfit.push(f_v);
                    labels.push("complement".into());
                    active_complement = true;
                }
            }
            Some(build_confirmatory_result(
                labels,
                &log_relcomp,
                &log_relfit,
                active_complement,
                complement,
                prior_hyp_conf,
                log_bf,
            ))
        }
    } else {
        None
    };

    Ok(TTestBfResult {
        bf_type,
        test_kind: "independent_samples_equal_var".into(),
        var_equal: true,
        mu_null: mu,
        exploratory,
        prior_hyp_explo: prior_explo,
        estimates,
        confirmatory,
        log_bf,
    })
}

/// Evaluate exact 1D Behrens–Fisher Welch t-test FBF & AFBF (`var_equal = false`).
///
/// Exploits the exact closed-form identity that the fractional prior for
/// `delta = mu1 - mu2` under independent group variances (`b_g = 2 / n_g`) is
/// the sum of two independent Cauchy distributions:
/// `delta_prior ~ Cauchy(mu_0, gamma_1 + gamma_2)` with `gamma_g = sqrt((n_g - 1) / n_g) * s_g`,
/// paired with exact 1D Behrens–Fisher convolution for the posterior
/// `delta_post = (xbar_1 - xbar_2) + (s_1 / sqrt(n_1)) T_{n_1 - 1} + (s_2 / sqrt(n_2)) T_{n_2 - 1}`.
// @method: bfpack-ttest-welch
#[allow(clippy::too_many_arguments)]
pub fn ttest_welch_bf(
    x: &[f64],
    y: &[f64],
    mu: f64,
    bf_type: BfType,
    hypotheses: Option<&[HypothesisSpec]>,
    complement: bool,
    prior_hyp_explo: Option<[f64; 3]>,
    prior_hyp_conf: Option<&[f64]>,
    cov_prob: f64,
    iter: usize,
    log_bf: bool,
    seed: u64,
) -> Result<TTestBfResult> {
    if !mu.is_finite() {
        return Err(BfError::InvalidInput("mu must be finite".into()));
    }
    if !(cov_prob > 0.0 && cov_prob < 1.0) {
        return Err(BfError::InvalidInput(
            "cov_prob must lie strictly between 0 and 1".into(),
        ));
    }
    let (m1, v1) = sample_mean_var(x)?;
    let (m2, v2) = sample_mean_var(y)?;
    let n1 = x.len() as f64;
    let n2 = y.len() as f64;
    let nu1 = n1 - 1.0;
    let nu2 = n2 - 1.0;
    let c1 = (v1 / n1).sqrt();
    let c2 = (v2 / n2).sqrt();
    let diff = m1 - m2;

    // Exact fractional prior Cauchy scales: gamma_g = sqrt((n_g - 1)/n_g) * s_g
    let gamma1 = ((nu1 / n1) * v1).sqrt();
    let gamma2 = ((nu2 / n2) * v2).sqrt();
    let gamma_sum = gamma1 + gamma2;

    let prior_explo = normalize_prior_explo_3(prior_hyp_explo)?;
    let mu0_explo = match bf_type {
        BfType::Afbf => mu,
        BfType::Fbf => diff,
    };

    let rf = [
        behrens_fisher_log_pdf(mu, diff, c1, nu1, c2, nu2),
        behrens_fisher_log_cdf(mu, diff, c1, nu1, c2, nu2),
        behrens_fisher_log_sf(mu, diff, c1, nu1, c2, nu2),
    ];
    let rc = [
        log_dcauchy(mu, mu0_explo, gamma_sum),
        log_t_cdf((mu - mu0_explo) / gamma_sum, 1.0),
        log_t_sf((mu - mu0_explo) / gamma_sum, 1.0),
    ];
    let lbf = [rf[0] - rc[0], rf[1] - rc[1], rf[2] - rc[2]];
    let lun = [
        if prior_explo[0] > 0.0 { lbf[0] + prior_explo[0].ln() } else { f64::NEG_INFINITY },
        if prior_explo[1] > 0.0 { lbf[1] + prior_explo[1].ln() } else { f64::NEG_INFINITY },
        if prior_explo[2] > 0.0 { lbf[2] + prior_explo[2].ln() } else { f64::NEG_INFINITY },
    ];
    let lse = logsumexp(&lun);
    let exploratory = ExploratoryRow {
        name: "difference".into(),
        bf_tu: if log_bf {
            lbf
        } else {
            [lbf[0].exp(), lbf[1].exp(), lbf[2].exp()]
        },
        php: [
            (lun[0] - lse).exp(),
            (lun[1] - lse).exp(),
            (lun[2] - lse).exp(),
        ],
    };

    let alpha_half = 0.5 * (1.0 - cov_prob);
    let q_bf = behrens_fisher_upper_quantile(alpha_half, c1, nu1, c2, nu2);
    let t1_crit = t_ppf(1.0 - alpha_half, nu1);
    let t2_crit = t_ppf(1.0 - alpha_half, nu2);
    let estimates = vec![
        ParamEstimate {
            name: "difference".into(),
            mean: diff,
            median: diff,
            ci_lower: diff - q_bf,
            ci_upper: diff + q_bf,
            prob_gt_0: behrens_fisher_log_sf(mu, diff, c1, nu1, c2, nu2).exp(),
        },
        ParamEstimate {
            name: "group1".into(),
            mean: m1,
            median: m1,
            ci_lower: m1 - t1_crit * c1,
            ci_upper: m1 + t1_crit * c1,
            prob_gt_0: log_t_sf(-m1 / c1, nu1).exp(),
        },
        ParamEstimate {
            name: "group2".into(),
            mean: m2,
            median: m2,
            ci_lower: m2 - t2_crit * c2,
            ci_upper: m2 + t2_crit * c2,
            prob_gt_0: log_t_sf(-m2 / c2, nu2).exp(),
        },
    ];

    let confirmatory = if let Some(hyps) = hypotheses {
        if hyps.is_empty() {
            None
        } else {
            let k_hyp = hyps
                .iter()
                .find_map(|h| {
                    h.r_eq
                        .first()
                        .or_else(|| h.r_ineq.first())
                        .map(|r| r.len())
                })
                .unwrap_or(1);
            if k_hyp != 1 && k_hyp != 2 {
                return Err(BfError::InvalidInput(format!(
                    "Welch t-test hypotheses must have 1 column (difference) or 2 columns ([group1, group2]), got {k_hyp}"
                )));
            }
            for h in hyps {
                h.validate(k_hyp)?;
            }

            // Check if 2-column hypotheses depend solely on (mu1 - mu2), reducing directly to 1D exact!
            let reduces_to_1d = k_hyp == 1
                || hyps.iter().all(|h| {
                    h.r_eq
                        .iter()
                        .chain(h.r_ineq.iter())
                        .all(|r| (r[0] + r[1]).abs() <= 1e-12 * (r[0].abs() + r[1].abs()).max(1.0))
                });

            if reduces_to_1d {
                let hyps_1d: Vec<HypothesisSpec> = if k_hyp == 1 {
                    hyps.to_vec()
                } else {
                    hyps.iter()
                        .map(|h| HypothesisSpec {
                            label: h.label.clone(),
                            r_eq: h.r_eq.iter().map(|r| vec![r[0]]).collect(),
                            b_eq: h.b_eq.clone(),
                            r_ineq: h.r_ineq.iter().map(|r| vec![r[0]]).collect(),
                            b_ineq: h.b_ineq.clone(),
                        })
                        .collect()
                };

                let mu0_conf = match bf_type {
                    BfType::Afbf => {
                        let bnd = compute_common_boundary(&hyps_1d, 1);
                        if !bnd.has_common_boundary {
                            return Err(BfError::InvalidInput(
                                "No common boundary point for prior location. Conflicting constraints."
                                    .into(),
                            ));
                        }
                        bnd.prior_mean[0]
                    }
                    BfType::Fbf => diff,
                };

                let mut log_relcomp = Vec::with_capacity(hyps_1d.len() + 1);
                let mut log_relfit = Vec::with_capacity(hyps_1d.len() + 1);
                let mut labels: Vec<String> = hyps_1d.iter().map(|h| h.label.clone()).collect();

                for h in &hyps_1d {
                    if h.has_equalities() && h.has_inequalities() {
                        return Err(BfError::InvalidInput(
                            "1D hypothesis on 'difference' cannot mix equality and inequality constraints".into(),
                        ));
                    }
                    if h.has_equalities() {
                        // Single equality constraint a * diff = b => diff = b / a
                        let a = h.r_eq[0][0];
                        if a.abs() <= 1e-13 {
                            return Err(BfError::InvalidInput(
                                "Degenerate equality coefficient 0 on 'difference'".into(),
                            ));
                        }
                        let val = h.b_eq[0] / a;
                        // Verify all additional equalities agree
                        let mut consistent = true;
                        for (row, &b) in h.r_eq.iter().zip(h.b_eq.iter()) {
                            if (row[0] * val - b).abs() > 1e-10 {
                                consistent = false;
                                break;
                            }
                        }
                        if !consistent {
                            log_relcomp.push((f64::NEG_INFINITY, 0.0));
                            log_relfit.push((f64::NEG_INFINITY, 0.0));
                        } else {
                            // Include Jacobian -ln|a| matching R's dmvt(rE, RE * mu, RE * S * RE^T)
                            let ljac = -a.abs().ln();
                            let lc = log_dcauchy(val, mu0_conf, gamma_sum) + ljac;
                            let lf = behrens_fisher_log_pdf(val, diff, c1, nu1, c2, nu2) + ljac;
                            log_relcomp.push((lc, 0.0));
                            log_relfit.push((lf, 0.0));
                        }
                    } else {
                        let (lb, ub) = ineq_1d_interval(h);
                        let lc = log_t_interval_prob(
                            if lb.is_finite() { (lb - mu0_conf) / gamma_sum } else { f64::NEG_INFINITY },
                            if ub.is_finite() { (ub - mu0_conf) / gamma_sum } else { f64::INFINITY },
                            1.0,
                        );
                        let lf = behrens_fisher_log_interval(lb, ub, diff, c1, nu1, c2, nu2);
                        log_relcomp.push((0.0, lc));
                        log_relfit.push((0.0, lf));
                    }
                }

                let mut active_complement = false;
                if complement {
                    let mut rng = ChaCha8Rng::seed_from_u64(seed);
                    let topo = classify_complement(&hyps_1d, 1, &mut rng);
                    let pair = match topo {
                        ComplementTopology::Unconstrained => Some(((0.0, 0.0), (0.0, 0.0))),
                        ComplementTopology::CoversAll => None,
                        ComplementTopology::SingleInequality(idx) => {
                            let lc = log1mexp(-log_relcomp[idx].1);
                            let lf = log1mexp(-log_relfit[idx].1);
                            Some(((0.0, lc), (0.0, lf)))
                        }
                        ComplementTopology::DisjointNonCovering => {
                            let c_logs: Vec<f64> = hyps_1d
                                .iter()
                                .enumerate()
                                .filter(|(_, h)| h.is_pure_inequality())
                                .map(|(i, _)| log_relcomp[i].1)
                                .collect();
                            let f_logs: Vec<f64> = hyps_1d
                                .iter()
                                .enumerate()
                                .filter(|(_, h)| h.is_pure_inequality())
                                .map(|(i, _)| log_relfit[i].1)
                                .collect();
                            let sc = logsumexp(&c_logs);
                            let sf = logsumexp(&f_logs);
                            if sc >= -1e-14 {
                                None
                            } else {
                                Some(((0.0, log1mexp(-sc)), (0.0, log1mexp(-sf))))
                            }
                        }
                        ComplementTopology::OverlappingNonCovering => {
                            let intervals: Vec<(f64, f64)> = hyps_1d
                                .iter()
                                .filter(|h| h.is_pure_inequality())
                                .map(ineq_1d_interval)
                                .collect();
                            let merged = merge_1d_intervals(intervals);
                            let mut uc = Vec::with_capacity(merged.len());
                            let mut uf = Vec::with_capacity(merged.len());
                            for (lb, ub) in merged {
                                uc.push(log_t_interval_prob(
                                    if lb.is_finite() { (lb - mu0_conf) / gamma_sum } else { f64::NEG_INFINITY },
                                    if ub.is_finite() { (ub - mu0_conf) / gamma_sum } else { f64::INFINITY },
                                    1.0,
                                ));
                                uf.push(behrens_fisher_log_interval(lb, ub, diff, c1, nu1, c2, nu2));
                            }
                            let sc = logsumexp(&uc);
                            let sf = logsumexp(&uf);
                            if sc >= -1e-14 {
                                None
                            } else {
                                Some(((0.0, log1mexp(-sc)), (0.0, log1mexp(-sf))))
                            }
                        }
                    };
                    if let Some((cc, cf)) = pair {
                        log_relcomp.push(cc);
                        log_relfit.push(cf);
                        labels.push("complement".into());
                        active_complement = true;
                    }
                }

                Some(build_confirmatory_result(
                    labels,
                    &log_relcomp,
                    &log_relfit,
                    active_complement,
                    complement,
                    prior_hyp_conf,
                    log_bf,
                ))
            } else {
                // General 2-parameter independent (mu1, mu2) unequal-variance confirmatory test
                let mu0_2d = match bf_type {
                    BfType::Afbf => {
                        let bnd = compute_common_boundary(hyps, 2);
                        if !bnd.has_common_boundary {
                            return Err(BfError::InvalidInput(
                                "No common boundary point for prior location. Conflicting constraints."
                                    .into(),
                            ));
                        }
                        [bnd.prior_mean[0], bnd.prior_mean[1]]
                    }
                    BfType::Fbf => [m1, m2],
                };
                let eval_indep_2d = |h: &HypothesisSpec,
                                     mu_vec: [f64; 2],
                                     sc_vec: [f64; 2],
                                     df_vec: [f64; 2],
                                     s_seed: u64|
                 -> Result<(f64, f64)> {
                    if h.has_equalities() {
                        // Independent marginal equality density
                        let (r_e, b_e) = h.eq_matrix(2);
                        if r_e.nrows() == 2 {
                            let inv = r_e.clone().try_inverse().ok_or_else(|| {
                                BfError::InvalidInput("Singular 2x2 equality matrix".into())
                            })?;
                            let theta = &inv * &b_e;
                            let det_abs = r_e.determinant().abs();
                            let le = log_dt_scaled(theta[0], mu_vec[0], sc_vec[0], df_vec[0])
                                + log_dt_scaled(theta[1], mu_vec[1], sc_vec[1], df_vec[1])
                                - det_abs.ln();
                            let lo = if h.has_inequalities() {
                                let ok = h.r_ineq.iter().zip(h.b_ineq.iter()).all(|(r, &b)| {
                                    r[0] * theta[0] + r[1] * theta[1] > b
                                });
                                if ok { 0.0 } else { f64::NEG_INFINITY }
                            } else {
                                0.0
                            };
                            return Ok((le, lo));
                        }
                        // Single equality a0*mu1 + a1*mu2 = b0 via exact 1D convolution!
                        let a0 = r_e[(0, 0)];
                        let a1 = r_e[(0, 1)];
                        let b0 = b_e[0];
                        let le = if a0.abs() <= 1e-13 {
                            log_dt_scaled(b0 / a1, mu_vec[1], sc_vec[1], df_vec[1]) - a1.abs().ln()
                        } else if a1.abs() <= 1e-13 {
                            log_dt_scaled(b0 / a0, mu_vec[0], sc_vec[0], df_vec[0]) - a0.abs().ln()
                        } else {
                            behrens_fisher_log_pdf(
                                b0,
                                a0 * mu_vec[0] + a1 * mu_vec[1],
                                a0.abs() * sc_vec[0],
                                df_vec[0],
                                a1.abs() * sc_vec[1],
                                df_vec[1],
                            )
                        };
                        if !h.has_inequalities() {
                            return Ok((le, 0.0));
                        }
                        // Conditional 1D density along line a0*mu1 + a1*mu2 = b0
                        let n_pts = iter.clamp(10_000, 50_000);
                        let mut rng = ChaCha8Rng::seed_from_u64(s_seed);
                        let shifts = random_shifts(1, &mut rng);
                        let mut u = [0.0];
                        let mut log_w_all = Vec::with_capacity(n_pts);
                        let mut log_w_ok = Vec::new();
                        for idx in 0..n_pts {
                            shifted_halton_point(idx as u64, &shifts, &mut u);
                            let (t1, t2, lw) = if a1.abs() >= a0.abs() {
                                let x1 = mu_vec[0] + sc_vec[0] * t_ppf(u[0], df_vec[0]);
                                let x2 = (b0 - a0 * x1) / a1;
                                (x1, x2, log_dt_scaled(x2, mu_vec[1], sc_vec[1], df_vec[1]))
                            } else {
                                let x2 = mu_vec[1] + sc_vec[1] * t_ppf(u[0], df_vec[1]);
                                let x1 = (b0 - a1 * x2) / a0;
                                (x1, x2, log_dt_scaled(x1, mu_vec[0], sc_vec[0], df_vec[0]))
                            };
                            log_w_all.push(lw);
                            let ok = h
                                .r_ineq
                                .iter()
                                .zip(h.b_ineq.iter())
                                .all(|(r, &b)| r[0] * t1 + r[1] * t2 > b);
                            if ok {
                                log_w_ok.push(lw);
                            }
                        }
                        let lo = if log_w_ok.is_empty() {
                            f64::NEG_INFINITY
                        } else {
                            (logsumexp(&log_w_ok) - logsumexp(&log_w_all)).min(0.0)
                        };
                        return Ok((le, lo));
                    }

                    // Pure inequality in 2D: independent shifted-Halton RQMC
                    let n_draws = iter.clamp(20_000, 100_000);
                    let mut rng = ChaCha8Rng::seed_from_u64(s_seed);
                    let shifts = random_shifts(2, &mut rng);
                    let mut u = [0.0; 2];
                    let mut hits = 0usize;
                    for idx in 0..n_draws {
                        shifted_halton_point(idx as u64, &shifts, &mut u);
                        let t1 = mu_vec[0] + sc_vec[0] * t_ppf(u[0], df_vec[0]);
                        let t2 = mu_vec[1] + sc_vec[1] * t_ppf(u[1], df_vec[1]);
                        let ok = h
                            .r_ineq
                            .iter()
                            .zip(h.b_ineq.iter())
                            .all(|(r, &b)| r[0] * t1 + r[1] * t2 > b);
                        if ok {
                            hits += 1;
                        }
                    }
                    let p = (hits as f64) / (n_draws as f64);
                    Ok((0.0, if p > 0.0 { p.ln() } else { f64::NEG_INFINITY }))
                };

                let mut log_relcomp = Vec::with_capacity(hyps.len() + 1);
                let mut log_relfit = Vec::with_capacity(hyps.len() + 1);
                let mut labels: Vec<String> = hyps.iter().map(|h| h.label.clone()).collect();
                for (idx, h) in hyps.iter().enumerate() {
                    log_relcomp.push(eval_indep_2d(
                        h,
                        mu0_2d,
                        [gamma1, gamma2],
                        [1.0, 1.0],
                        seed.wrapping_add((idx as u64) + 1),
                    )?);
                    log_relfit.push(eval_indep_2d(
                        h,
                        [m1, m2],
                        [c1, c2],
                        [nu1, nu2],
                        seed.wrapping_add((idx as u64) + 101),
                    )?);
                }
                let mut active_complement = false;
                if complement {
                    let mut rng = ChaCha8Rng::seed_from_u64(seed);
                    let topo = classify_complement(hyps, 2, &mut rng);
                    match topo {
                        ComplementTopology::Unconstrained => {
                            log_relcomp.push((0.0, 0.0));
                            log_relfit.push((0.0, 0.0));
                            labels.push("complement".into());
                            active_complement = true;
                        }
                        ComplementTopology::CoversAll => {}
                        ComplementTopology::SingleInequality(idx) => {
                            log_relcomp.push((0.0, log1mexp(-log_relcomp[idx].1)));
                            log_relfit.push((0.0, log1mexp(-log_relfit[idx].1)));
                            labels.push("complement".into());
                            active_complement = true;
                        }
                        ComplementTopology::DisjointNonCovering => {
                            let c_logs: Vec<f64> = hyps
                                .iter()
                                .enumerate()
                                .filter(|(_, h)| h.is_pure_inequality())
                                .map(|(i, _)| log_relcomp[i].1)
                                .collect();
                            let f_logs: Vec<f64> = hyps
                                .iter()
                                .enumerate()
                                .filter(|(_, h)| h.is_pure_inequality())
                                .map(|(i, _)| log_relfit[i].1)
                                .collect();
                            let sc = logsumexp(&c_logs);
                            let sf = logsumexp(&f_logs);
                            if sc < -1e-14 {
                                log_relcomp.push((0.0, log1mexp(-sc)));
                                log_relfit.push((0.0, log1mexp(-sf)));
                                labels.push("complement".into());
                                active_complement = true;
                            }
                        }
                        ComplementTopology::OverlappingNonCovering => {
                            let pure_hyps: Vec<&HypothesisSpec> =
                                hyps.iter().filter(|h| h.is_pure_inequality()).collect();
                            let n_draws = iter.clamp(20_000, 100_000);
                            let eval_out = |mu_v: [f64; 2], sc_v: [f64; 2], df_v: [f64; 2], sd: u64| {
                                let mut r = ChaCha8Rng::seed_from_u64(sd);
                                let sh = random_shifts(2, &mut r);
                                let mut u = [0.0; 2];
                                let mut out = 0usize;
                                for idx in 0..n_draws {
                                    shifted_halton_point(idx as u64, &sh, &mut u);
                                    let pt = [
                                        mu_v[0] + sc_v[0] * t_ppf(u[0], df_v[0]),
                                        mu_v[1] + sc_v[1] * t_ppf(u[1], df_v[1]),
                                    ];
                                    if !pure_hyps.iter().any(|h| {
                                        h.r_ineq
                                            .iter()
                                            .zip(h.b_ineq.iter())
                                            .all(|(row, &b)| row[0] * pt[0] + row[1] * pt[1] > b)
                                    }) {
                                        out += 1;
                                    }
                                }
                                let p = (out as f64) / (n_draws as f64);
                                if p > 0.0 { p.ln() } else { f64::NEG_INFINITY }
                            };
                            log_relcomp.push((0.0, eval_out(mu0_2d, [gamma1, gamma2], [1.0, 1.0], seed ^ 0x5555)));
                            log_relfit.push((0.0, eval_out([m1, m2], [c1, c2], [nu1, nu2], seed ^ 0x6666)));
                            labels.push("complement".into());
                            active_complement = true;
                        }
                    }
                }

                Some(build_confirmatory_result(
                    labels,
                    &log_relcomp,
                    &log_relfit,
                    active_complement,
                    complement,
                    prior_hyp_conf,
                    log_bf,
                ))
            }
        }
    } else {
        None
    };

    Ok(TTestBfResult {
        bf_type,
        test_kind: "independent_samples_welch".into(),
        var_equal: false,
        mu_null: mu,
        exploratory,
        prior_hyp_explo: prior_explo,
        estimates,
        confirmatory,
        log_bf,
    })
}

/// Unified entry point for all t-test FBF/AFBF designs (`BF.t_test`).
#[allow(clippy::too_many_arguments)]
pub fn ttest_bf(
    x: &[f64],
    y: Option<&[f64]>,
    paired: bool,
    var_equal: bool,
    mu: f64,
    bf_type: BfType,
    hypotheses: Option<&[HypothesisSpec]>,
    complement: bool,
    prior_hyp_explo: Option<[f64; 3]>,
    prior_hyp_conf: Option<&[f64]>,
    cov_prob: f64,
    iter: usize,
    log_bf: bool,
    seed: u64,
) -> Result<TTestBfResult> {
    if let Some(yv) = y {
        if !paired && !var_equal {
            return ttest_welch_bf(
                x,
                yv,
                mu,
                bf_type,
                hypotheses,
                complement,
                prior_hyp_explo,
                prior_hyp_conf,
                cov_prob,
                iter,
                log_bf,
                seed,
            );
        }
    }
    ttest_equal_var_bf(
        x,
        y,
        paired,
        mu,
        bf_type,
        hypotheses,
        complement,
        prior_hyp_explo,
        prior_hyp_conf,
        cov_prob,
        iter,
        log_bf,
        seed,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn behrens_fisher_cauchy_convolution_exact_identity() {
        // When nu1 = nu2 = 1 (two independent Cauchy variables), c1*T1 + c2*T2 ~ Cauchy(0, c1 + c2) EXACTLY!
        let c1 = 0.7_f64;
        let c2 = 1.3_f64;
        for &x in &[-5.0, -0.8, 0.0, 1.5, 8.0] {
            let lpdf = behrens_fisher_log_pdf(x, 0.0, c1, 1.0, c2, 1.0);
            let exact_lpdf = log_dcauchy(x, 0.0, c1 + c2);
            assert!(
                (lpdf - exact_lpdf).abs() < 1e-11,
                "Cauchy conv pdf at x={x}: got {lpdf}, expected {exact_lpdf}"
            );
            let lcdf = behrens_fisher_log_cdf(x, 0.0, c1, 1.0, c2, 1.0);
            let exact_lcdf = log_t_cdf(x / (c1 + c2), 1.0);
            assert!(
                (lcdf - exact_lcdf).abs() < 1e-11,
                "Cauchy conv cdf at x={x}: got {lcdf}, expected {exact_lcdf}"
            );
        }
    }

    #[test]
    fn two_sample_equal_var_1param_and_2param_identical() {
        let x = vec![2.1, 2.5, 3.0, 2.8, 3.3, 2.9, 2.4, 3.1];
        let y = vec![1.2, 1.6, 1.1, 1.8, 1.5, 1.3, 1.9, 1.4, 1.7, 1.0];

        let h1_diff = HypothesisSpec {
            label: "diff = 0".into(),
            r_eq: vec![vec![1.0]],
            b_eq: vec![0.0],
            r_ineq: vec![],
            b_ineq: vec![],
        };
        let h2_diff = HypothesisSpec {
            label: "diff > 0".into(),
            r_eq: vec![],
            b_eq: vec![],
            r_ineq: vec![vec![1.0]],
            b_ineq: vec![0.0],
        };
        let h1_cell = HypothesisSpec {
            label: "g1 = g2".into(),
            r_eq: vec![vec![1.0, -1.0]],
            b_eq: vec![0.0],
            r_ineq: vec![],
            b_ineq: vec![],
        };
        let h2_cell = HypothesisSpec {
            label: "g1 > g2".into(),
            r_eq: vec![],
            b_eq: vec![],
            r_ineq: vec![vec![1.0, -1.0]],
            b_ineq: vec![0.0],
        };

        for bf_type in [BfType::Fbf, BfType::Afbf] {
            let r1 = ttest_bf(
                &x,
                Some(&y),
                false,
                true,
                0.0,
                bf_type,
                Some(&[h1_diff.clone(), h2_diff.clone()]),
                true,
                None,
                None,
                0.95,
                20_000,
                false,
                42,
            )
            .unwrap();
            let r2 = ttest_bf(
                &x,
                Some(&y),
                false,
                true,
                0.0,
                bf_type,
                Some(&[h1_cell.clone(), h2_cell.clone()]),
                true,
                None,
                None,
                0.95,
                20_000,
                false,
                42,
            )
            .unwrap();
            let c1 = r1.confirmatory.unwrap();
            let c2 = r2.confirmatory.unwrap();
            for i in 0..3 {
                assert!(
                    (c1.bf_tu_confirmatory[i] - c2.bf_tu_confirmatory[i]).abs() < 1e-11,
                    "1-col vs 2-col mismatch ({bf_type:?}) at H{i}: {} vs {}",
                    c1.bf_tu_confirmatory[i],
                    c2.bf_tu_confirmatory[i]
                );
            }
        }
    }

    #[test]
    fn welch_ttest_basic_sanity() {
        let x = vec![10.1, 10.5, 9.8, 10.2, 10.0, 9.9, 10.3, 10.4];
        let y = vec![5.0, 11.0, 2.0, 14.0, 8.0, 1.0, 15.0, 6.0, 9.0, 4.0];
        let r = ttest_bf(
            &x,
            Some(&y),
            false,
            false,
            0.0,
            BfType::Afbf,
            None,
            true,
            None,
            None,
            0.95,
            50_000,
            false,
            42,
        )
        .unwrap();
        assert!(!r.var_equal);
        assert!(r.exploratory.bf_tu[2] > r.exploratory.bf_tu[1]); // diff > 0 favored over diff < 0
        let sum_php: f64 = r.exploratory.php.iter().sum();
        assert!((sum_php - 1.0).abs() < 1e-14);
        let diff_est = &r.estimates[0];
        assert!(diff_est.ci_lower < diff_est.mean && diff_est.mean < diff_est.ci_upper);
    }
}
