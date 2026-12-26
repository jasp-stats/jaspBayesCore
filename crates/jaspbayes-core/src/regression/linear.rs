//! Bayesian Linear Regression / BMA matching `BAS::bas.lm` (Clyde et al., 2011;
//! Liang et al., 2008; Rouder & Morey, 2012).
//!
//! Uses a single `O(n p^2)` centered sufficient-statistics pass followed by parallel
//! `O(k^3)` Cholesky evaluations per candidate model via Rayon, with exact enumeration
//! for `p_free <= exact_max_p` and parallel multi-chain MC3 MCMC for high-dimensional spaces.

use std::collections::HashMap;

use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use statrs::function::gamma::ln_gamma;

use crate::error::{BfError, Result};
use crate::math::quad::{gk15_rule_pair, quad_finite_pair};
use crate::math::special::log_add_exp;
use crate::regression::{
    assemble_bma, BasLinearConfig, BasLinearPrior, BasLinearResult, EvaluatedModel, McmcBmaInfo,
    TermSpace,
};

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

#[inline]
fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// Overflow-safe `ln(1 + exp(tau) * scale)` for `scale > 0`.
#[inline]
fn log1p_exp_times(tau: f64, log_scale: f64) -> f64 {
    softplus(tau + log_scale)
}

/// Find all positive local maxima of a smooth log-integrand in `tau = ln(g)` using
/// safeguarded Newton-bisection (converges to 15 digits in ~5 iterations instead of 80).
fn find_all_tau_maxima<G>(grad_and_neg_hess: &G, extra_anchors: &[f64]) -> Vec<f64>
where
    G: Fn(f64) -> (f64, f64),
{
    let mut tau_lo = -20.0_f64;
    for &a in extra_anchors {
        if a.is_finite() {
            tau_lo = tau_lo.min(a - 5.0);
        }
    }
    for _ in 0..40 {
        if grad_and_neg_hess(tau_lo).0 > 0.0 {
            break;
        }
        tau_lo -= 25.0;
    }

    let mut tau_hi = 20.0_f64;
    for &a in extra_anchors {
        if a.is_finite() {
            tau_hi = tau_hi.max(a + 5.0);
        }
    }
    for _ in 0..40 {
        if grad_and_neg_hess(tau_hi).0 < 0.0 {
            break;
        }
        tau_hi += 25.0;
    }

    // Stack-allocated anchor list (at most 10 anchors) -> zero heap allocations
    let mut buf = [0.0_f64; 12];
    let mut len = 0usize;
    for &a in &[tau_lo, -10.0, 0.0, 10.0, tau_hi] {
        buf[len] = a;
        len += 1;
    }
    for &a in extra_anchors {
        if a.is_finite() && a > tau_lo && a < tau_hi && len < buf.len() {
            buf[len] = a;
            len += 1;
        }
    }
    let anchors = &mut buf[..len];
    anchors.sort_by(|a, b| a.total_cmp(b));

    // Evaluate grad once per unique anchor and locate all (+ -> -) zero crossings
    let mut uniq = [0.0_f64; 12];
    let mut grads = [0.0_f64; 12];
    let mut ulen = 0usize;
    for &a in anchors.iter() {
        if ulen == 0 || (a - uniq[ulen - 1]).abs() > 1e-12 {
            uniq[ulen] = a;
            grads[ulen] = grad_and_neg_hess(a).0;
            ulen += 1;
        }
    }

    let mut maxima = Vec::with_capacity(2);
    for i in 0..ulen.saturating_sub(1) {
        if grads[i] >= 0.0 && grads[i + 1] <= 0.0 {
            let mut lo = uniq[i];
            let mut hi = uniq[i + 1];
            let mut x = 0.5 * (lo + hi);
            for _ in 0..40 {
                let (g, nh2) = grad_and_neg_hess(x);
                if g >= 0.0 {
                    lo = x;
                } else {
                    hi = x;
                }
                if (hi - lo) <= 1e-12 * (1.0 + x.abs()) || g.abs() <= 1e-12 {
                    break;
                }
                let next = if nh2 > 1e-12 && nh2.is_finite() {
                    let cand = x + g / nh2;
                    if cand > lo && cand < hi {
                        cand
                    } else {
                        0.5 * (lo + hi)
                    }
                } else {
                    0.5 * (lo + hi)
                };
                x = next;
            }
            maxima.push(x);
        }
    }
    if maxima.is_empty() {
        maxima.push(0.5 * (tau_lo + tau_hi));
    }
    maxima
}

/// Push positive roots of quadratic `qa * g^2 + qb * g + qc = 0` as `ln(g)` anchors.
fn push_positive_quad_log_roots(qa: f64, qb: f64, qc: f64, out: &mut Vec<f64>) {
    let scale = qa.abs().max(qb.abs()).max(qc.abs());
    if scale == 0.0 || !scale.is_finite() {
        return;
    }
    let a = qa / scale;
    let b = qb / scale;
    let c = qc / scale;
    if a.abs() > 1e-15 {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let sd = disc.sqrt();
            let qv = -0.5 * (b + if b >= 0.0 { sd } else { -sd });
            if qv != 0.0 {
                let r1 = qv / a;
                let r2 = c / qv;
                if r1 > 0.0 && r1.is_finite() {
                    out.push(r1.ln());
                }
                if r2 > 0.0 && r2.is_finite() {
                    out.push(r2.ln());
                }
            }
        }
    } else if b.abs() > 1e-15 {
        let r = -c / b;
        if r > 0.0 && r.is_finite() {
            out.push(r.ln());
        }
    }
}

/// Exact multi-mode, dynamic-cutoff integration of
/// `I_0 = ∫ exp(log_h(tau)) dtau` and `I_1 = ∫ weight(tau) * exp(log_h(tau)) dtau`
/// over `(-inf, +inf)`, handling bimodality, ultra-narrow peaks (`k = 3000`), and heavy tails (`alpha = 2.01`).
///
/// Uses a zero-allocation, self-verifying 2-panel G7-K15 fast path computing `(I_0, I_1)` in a
/// single pass (~30 nodes total) whenever unimodal with certified Kronrod error `< 1e-9` and
/// tail decay `< exp(-32)`, falling back seamlessly to multi-panel adaptive GK15 otherwise.
// @method: reg-linear-g-quad
fn exact_log_g_integral_and_weight<F, G, W>(
    log_h: F,
    grad_and_neg_hess: G,
    weight: W,
    modes: &[f64],
) -> Result<(f64, f64)>
where
    F: Fn(f64) -> f64,
    G: Fn(f64) -> (f64, f64),
    W: Fn(f64) -> f64,
{
    let mut tau_star = modes[0];
    let mut peak = log_h(tau_star);
    for &tm in &modes[1..] {
        let vm = log_h(tm);
        if vm.is_finite() && (!peak.is_finite() || vm > peak) {
            peak = vm;
            tau_star = tm;
        }
    }
    if !peak.is_finite() {
        return Err(BfError::Numerical(
            "exact_log_g_integral_and_weight: non-finite global peak".into(),
        ));
    }

    let local_scale = |t: f64| -> f64 {
        let (_, nh2) = grad_and_neg_hess(t);
        if nh2.is_finite() && nh2 > 1e-12 {
            (1.0 / nh2.sqrt()).clamp(1e-5, 10.0)
        } else {
            1.5
        }
    };

    let f_pair = |t: f64| -> (f64, f64) {
        let diff = log_h(t) - peak;
        if diff < -740.0 || !diff.is_finite() {
            (0.0, 0.0)
        } else {
            let e = diff.exp();
            (e, weight(t) * e)
        }
    };

    // Fast path: unimodal peak with rapid tail decay -> single-pass 2-panel GK15 (0 heap allocs!)
    if modes.len() == 1 {
        let w = local_scale(tau_star);
        let lo = tau_star - 10.0 * w;
        let hi = tau_star + 10.0 * w;
        if log_h(lo) - peak < -32.0
            && grad_and_neg_hess(lo).0 > 0.0
            && log_h(hi) - peak < -32.0
            && grad_and_neg_hess(hi).0 < 0.0
        {
            let (v0_l, e0_l, v1_l, e1_l) = gk15_rule_pair(&f_pair, lo, tau_star);
            let (v0_r, e0_r, v1_r, e1_r) = gk15_rule_pair(&f_pair, tau_star, hi);
            let sum0 = v0_l + v0_r;
            let err0 = e0_l + e0_r;
            let sum1 = v1_l + v1_r;
            let err1 = e1_l + e1_r;
            if sum0 > 0.0
                && sum0.is_finite()
                && sum1.is_finite()
                && err0 <= 1e-9 * sum0
                && err1 <= 1e-8 * sum0
            {
                return Ok((peak + sum0.ln(), (sum1 / sum0).clamp(0.0, 1.0)));
            }
        }
    }

    // Exact multi-mode / heavy-tail / skewed fallback using single-pass adaptive `quad_finite_pair`
    let mode_min = modes.iter().copied().fold(tau_star, f64::min);
    let mode_max = modes.iter().copied().fold(tau_star, f64::max);
    let w_left = local_scale(mode_min);
    let w_right = local_scale(mode_max);

    let mut step_l = w_left;
    let mut lo = mode_min - step_l;
    for _ in 0..60 {
        let diff = log_h(lo) - peak;
        let (g, _) = grad_and_neg_hess(lo);
        if diff < -46.0 && g > 0.0 {
            break;
        }
        step_l *= 2.0;
        lo = mode_min - step_l;
    }

    let mut step_r = w_right;
    let mut hi = mode_max + step_r;
    for _ in 0..60 {
        let diff = log_h(hi) - peak;
        let (g, _) = grad_and_neg_hess(hi);
        if diff < -46.0 && g < 0.0 {
            break;
        }
        step_r *= 2.0;
        hi = mode_max + step_r;
    }

    let mut pts: Vec<f64> = vec![lo, hi];
    for &tm in modes {
        if tm > lo && tm < hi {
            pts.push(tm);
            let wm = local_scale(tm);
            let mut span = 6.0 * wm;
            while tm - span > lo {
                pts.push(tm - span);
                span *= 6.0;
            }
            let mut span = 6.0 * wm;
            while tm + span < hi {
                pts.push(tm + span);
                span *= 6.0;
            }
        }
    }
    pts.sort_by(|a, b| a.total_cmp(b));
    pts.dedup_by(|a, b| (*a - *b).abs() <= 1e-11 * (1.0 + a.abs()));

    let star_idx = pts
        .iter()
        .position(|&x| (x - tau_star).abs() <= 1e-11 * (1.0 + tau_star.abs()))
        .unwrap_or(1);

    let mut sum0 = 0.0_f64;
    let mut err0 = 0.0_f64;
    let mut sum1 = 0.0_f64;
    let mut core0 = 0.0_f64;

    if star_idx > 0 {
        let (v0, e0, v1, _) = quad_finite_pair(&f_pair, pts[star_idx - 1], pts[star_idx], 0.0, 1e-10, 128);
        core0 += v0;
        sum0 += v0;
        err0 += e0;
        sum1 += v1;
    }
    if star_idx + 1 < pts.len() {
        let (v0, e0, v1, _) = quad_finite_pair(&f_pair, pts[star_idx], pts[star_idx + 1], 0.0, 1e-10, 128);
        core0 += v0;
        sum0 += v0;
        err0 += e0;
        sum1 += v1;
    }

    let tail_abs_tol = (1e-12 * core0.abs()).max(1e-300);
    for i in 0..pts.len() - 1 {
        if (star_idx > 0 && i == star_idx - 1) || i == star_idx {
            continue;
        }
        let (v0, e0, v1, _) = quad_finite_pair(&f_pair, pts[i], pts[i + 1], tail_abs_tol, 1e-10, 128);
        sum0 += v0;
        err0 += e0;
        sum1 += v1;
    }

    if !sum0.is_finite() || sum0 <= 0.0 || !err0.is_finite() || err0 > 1e-6 * sum0 {
        return Err(BfError::Numerical(format!(
            "exact_log_g_integral_and_weight failed to converge (sum0={sum0}, err0={err0})"
        )));
    }
    let ratio = if sum1.is_finite() {
        (sum1 / sum0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    Ok((peak + sum0.ln(), ratio))
}

/// Precomputed centered (optionally weighted) sufficient statistics for `bas_lm`.
struct LinearSuffStats {
    n: usize,
    sum_w: f64,
    p: usize,
    y_mean: f64,
    sst: f64,
    xtx: DMatrix<f64>,
    xty: DVector<f64>,
}

impl LinearSuffStats {
    // @method: reg-linear-suff-stats
    fn from_data(y: &[f64], x_cols: &[Vec<f64>], weights: Option<&[f64]>) -> Result<Self> {
        let n = y.len();
        let p = x_cols.len();
        if n < 3 {
            return Err(BfError::InvalidInput(
                "bas_lm requires at least 3 observations".into(),
            ));
        }
        for (j, col) in x_cols.iter().enumerate() {
            if col.len() != n {
                return Err(BfError::InvalidInput(format!(
                    "predictor column {} has length {}, expected {}",
                    j,
                    col.len(),
                    n
                )));
            }
            if col.iter().any(|v| !v.is_finite()) {
                return Err(BfError::InvalidInput(format!(
                    "predictor column {} contains non-finite values",
                    j
                )));
            }
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(BfError::InvalidInput(
                "response y contains non-finite values".into(),
            ));
        }

        let w_buf: Vec<f64>;
        let w: &[f64] = match weights {
            Some(ws) => {
                if ws.len() != n {
                    return Err(BfError::InvalidInput(format!(
                        "weights length {} does not match observation count {}",
                        ws.len(),
                        n
                    )));
                }
                if ws.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                    return Err(BfError::InvalidInput(
                        "bas_lm weights must be finite and strictly positive".into(),
                    ));
                }
                ws
            }
            None => {
                w_buf = vec![1.0; n];
                &w_buf
            }
        };

        let sum_w: f64 = w.iter().sum();
        let y_mean = y.iter().zip(w).map(|(&yi, &wi)| wi * yi).sum::<f64>() / sum_w;
        let yc: Vec<f64> = y.iter().map(|&v| v - y_mean).collect();
        let sst: f64 = yc.iter().zip(w).map(|(&v, &wi)| wi * v * v).sum();
        if sst <= 0.0 {
            return Err(BfError::InvalidInput("response y has zero variance".into()));
        }

        let xc: Vec<Vec<f64>> = x_cols
            .iter()
            .map(|col| {
                let m = col.iter().zip(w).map(|(&xi, &wi)| wi * xi).sum::<f64>() / sum_w;
                col.iter().map(|&v| v - m).collect()
            })
            .collect();

        let mut xtx = DMatrix::zeros(p, p);
        let mut xty = DVector::zeros(p);
        for j in 0..p {
            let mut sy = 0.0;
            for i in 0..n {
                sy += w[i] * xc[j][i] * yc[i];
            }
            xty[j] = sy;
            for k in j..p {
                let mut s = 0.0;
                for i in 0..n {
                    s += w[i] * xc[j][i] * xc[k][i];
                }
                xtx[(j, k)] = s;
                xtx[(k, j)] = s;
            }
        }

        Ok(Self {
            n,
            sum_w,
            p,
            y_mean,
            sst,
            xtx,
            xty,
        })
    }
}

/// Evaluate exact `(log_marg, shrinkage)` for a linear model with `k` predictors and `r2`.
/// Matches `BAS::bas.lm` across all 8 priors.
// @method: reg-linear-log-marg
pub(crate) fn linear_log_marg_and_shrinkage(
    n: usize,
    k: usize,
    r2: f64,
    sst: f64,
    prior: BasLinearPrior,
) -> Result<(f64, f64)> {
    let nf = n as f64;
    let kf = k as f64;
    let one_minus_r2 = (1.0 - r2).clamp(1e-15, 1.0);
    let ln_omr = one_minus_r2.ln();

    // Null model (k = 0)
    if k == 0 {
        return Ok(match prior {
            BasLinearPrior::Bic => {
                let null_bic = -0.5 * nf * (sst / nf).ln() - 0.5 * nf.ln();
                (null_bic, 1.0)
            }
            BasLinearPrior::Aic => {
                let null_aic = -0.5 * nf * (sst / nf).ln() - 1.0;
                (null_aic, 1.0)
            }
            _ => (0.0, 1.0),
        });
    }

    let df_resid = nf - 1.0 - kf;
    if df_resid <= 0.0 {
        return Ok((f64::NEG_INFINITY, 0.0));
    }

    match prior {
        BasLinearPrior::GPrior { alpha } => {
            let g = if alpha > 0.0 { alpha } else { nf };
            let lm = 0.5 * df_resid * g.ln_1p()
                - 0.5 * (nf - 1.0) * (g * one_minus_r2).ln_1p();
            Ok((lm, g / (1.0 + g)))
        }
        BasLinearPrior::EbLocal => {
            let f_stat = (r2 / kf) / (one_minus_r2 / df_resid);
            let g = (f_stat - 1.0).max(0.0);
            let lm = 0.5 * df_resid * g.ln_1p()
                - 0.5 * (nf - 1.0) * (g * one_minus_r2).ln_1p();
            Ok((lm, g / (1.0 + g)))
        }
        BasLinearPrior::Bic => {
            let rss = sst * one_minus_r2;
            let lm = -0.5 * nf * (rss / nf).ln() - 0.5 * (kf + 1.0) * nf.ln();
            Ok((lm, 1.0))
        }
        BasLinearPrior::Aic => {
            let rss = sst * one_minus_r2;
            let lm = -0.5 * nf * (rss / nf).ln() - (kf + 1.0);
            Ok((lm, 1.0))
        }
        BasLinearPrior::Jzs { rscale } => {
            // Exact joint integral over tau = ln(g) in (-inf, +inf) (Jacobian dg = g dtau):
            //   log_h(tau) = log_const + 0.5*df_resid*ln(1+g) - 0.5*(n-1)*ln(1+g*(1-R^2)) - 0.5*tau - c/g
            let a = rscale * rscale;
            let c = 0.5 * a * nf;
            let log_const = 0.5 * c.ln() - ln_gamma(0.5);
            let half_df = 0.5 * df_resid;
            let half_nm1 = 0.5 * (nf - 1.0);

            let log_h = |tau: f64| -> f64 {
                if !tau.is_finite() || tau < -700.0 || tau > 700.0 {
                    return f64::NEG_INFINITY;
                }
                let log1p_g = softplus(tau);
                let log1p_gomr = log1p_exp_times(tau, ln_omr);
                let c_over_g = c * (-tau).exp();
                if !c_over_g.is_finite() {
                    return f64::NEG_INFINITY;
                }
                log_const + half_df * log1p_g - half_nm1 * log1p_gomr - 0.5 * tau - c_over_g
            };
            let grad_neg_hess = |tau: f64| -> (f64, f64) {
                let u1 = sigmoid(tau);
                let u1_c = sigmoid(-tau);
                let tau_omr = tau + ln_omr;
                let u2 = sigmoid(tau_omr);
                let u2_c = sigmoid(-tau_omr);
                let c_over_g = if tau < -650.0 {
                    1e300
                } else {
                    (c * (-tau).exp()).min(1e300)
                };
                let grad = half_df * u1 - half_nm1 * u2 - 0.5 + c_over_g;
                let h2 = half_df * u1 * u1_c - half_nm1 * u2 * u2_c - c_over_g;
                (grad, -h2)
            };

            // Turning points of cubic numerator P(g) = g*(1+g)*(1+g*omr)*grad(ln g):
            //   a3 = -0.5*(k + 1)*omr
            //   a2 = (half_df - 0.5) - (half_nm1 + 0.5)*omr + c*omr
            //   a1 = c*(1 + omr) - 0.5
            //   a0 = c
            let a3 = -0.5 * (kf + 1.0) * one_minus_r2;
            let a2 = (half_df - 0.5) - (half_nm1 + 0.5) * one_minus_r2 + c * one_minus_r2;
            let a1 = c * (1.0 + one_minus_r2) - 0.5;
            let mut extra = vec![c.ln()];
            let f_stat = (r2 / kf) / (one_minus_r2 / df_resid);
            if f_stat > 1.0 {
                extra.push((f_stat - 1.0).ln());
            }
            push_positive_quad_log_roots(3.0 * a3, 2.0 * a2, a1, &mut extra);
            let modes = find_all_tau_maxima(&grad_neg_hess, &extra);
            exact_log_g_integral_and_weight(log_h, grad_neg_hess, sigmoid, &modes)
        }
        BasLinearPrior::HyperG { alpha } => {
            // Exact substitution u = 1 / (1 + g) = sigmoid(z) in (0, 1), du = u*(1 - u) dz:
            //   BF10 = ((alpha - 2)/2) * ∫ u^(p0) * (1 - u) * (omr + r2*u)^(-half_nm1) dz
            // where p0 = 0.5 * (k + alpha - 2) > 0, and
            //   ln(omr + r2*u) = ln(omr*(1-u) + u) = log_add_exp(ln_omr, z) - softplus(z)
            // (zero cancellation for ALL R^2 up to 1 - 1e-15 and ALL N up to 10^9!).
            let log_c = (0.5 * (alpha - 2.0)).ln();
            let p0 = 0.5 * (kf + alpha - 2.0);
            let half_nm1 = 0.5 * (nf - 1.0);

            let log_h = |z: f64| -> f64 {
                if !z.is_finite() || z < -700.0 || z > 700.0 {
                    return f64::NEG_INFINITY;
                }
                let log_u = -softplus(-z);
                let log_1mu = -softplus(z);
                let log_denom = log_add_exp(ln_omr, z) - softplus(z);
                log_c + p0 * log_u + log_1mu - half_nm1 * log_denom
            };
            let grad_neg_hess = |z: f64| -> (f64, f64) {
                let u = sigmoid(z);
                let omu = sigmoid(-z);
                // w = u / (omr*(1 - u) + u) = sigmoid(z - ln_omr)
                let w = sigmoid(z - ln_omr);
                let omw = sigmoid(ln_omr - z);
                // d/dz log_denom = w - u; d^2/dz^2 log_denom = w*(1-w) - u*(1-u)
                let grad = p0 * omu - u - half_nm1 * (w - u);
                let h2 = -(p0 + 1.0) * u * omu - half_nm1 * (w * omw - u * omu);
                (grad, -h2)
            };

            // Closed-form unique mode in u in (0, 1): Q(0) = p0*omr > 0, Q(1) = -1 < 0 => provably unimodal!
            let qa = r2 * (half_nm1 - p0 - 1.0);
            let qb = (p0 - half_nm1) * r2 - (p0 + 1.0) * one_minus_r2;
            let qc = p0 * one_minus_r2;
            let z_mode = if let Some(u_star) = solve_unit_quadratic(qa, qb, qc) {
                let mut z = if u_star <= 0.5 {
                    u_star.ln() - (-u_star).ln_1p()
                } else {
                    u_star.ln() - (1.0 - u_star).ln()
                };
                // 2 Newton polish steps eliminate any float cancellation near u=0 or u=1
                for _ in 0..3 {
                    let (g, nh2) = grad_neg_hess(z);
                    if !g.is_finite() || !nh2.is_finite() || nh2 <= 1e-12 || g.abs() <= 1e-12 {
                        break;
                    }
                    z += (g / nh2).clamp(-2.0, 2.0);
                }
                if z.is_finite() && grad_neg_hess(z).0.abs() < 1e-6 {
                    Some(z)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(zm) = z_mode {
                exact_log_g_integral_and_weight(log_h, grad_neg_hess, |z| sigmoid(-z), &[zm])
            } else {
                let modes = find_all_tau_maxima(&grad_neg_hess, &[0.0, ln_omr]);
                exact_log_g_integral_and_weight(log_h, grad_neg_hess, |z| sigmoid(-z), &modes)
            }
        }
        BasLinearPrior::HyperGLaplace { alpha } => {
            // Exact Liang et al. (2008) / BAS Laplace approximation for hyper-g (tau = ln(g)):
            let log_c = (0.5 * (alpha - 2.0)).ln();
            let a_pow = 0.5 * (df_resid - alpha);
            let b_pow = -0.5 * (nf - 1.0);
            let h = |g: f64| -> f64 {
                let tau = g.ln();
                log_c + a_pow * softplus(tau) + b_pow * log1p_exp_times(tau, ln_omr) + tau
            };
            let neg_h2_at = |g: f64, a_p: f64| -> f64 {
                let tau = g.ln();
                let u1 = sigmoid(tau);
                let u1_c = sigmoid(-tau);
                let u2 = sigmoid(tau + ln_omr);
                let u2_c = sigmoid(-(tau + ln_omr));
                -(a_p * u1 * u1_c + b_pow * u2 * u2_c)
            };
            let qa = (a_pow + b_pow + 1.0) * one_minus_r2;
            let qb = a_pow + b_pow * one_minus_r2 + 1.0 + one_minus_r2;
            let qc = 1.0;
            let g_hat = solve_positive_quadratic(qa, qb, qc).unwrap_or(1.0);
            let neg_h2 = neg_h2_at(g_hat, a_pow).max(1e-12);
            let lm = h(g_hat) + 0.5 * (2.0 * std::f64::consts::PI / neg_h2).ln();
            let h_num = |g: f64| -> f64 {
                let tau = g.ln();
                h(g) + tau - softplus(tau)
            };
            let qa1 = (a_pow - 1.0 + b_pow + 2.0) * one_minus_r2;
            let qb1 = (a_pow - 1.0) + b_pow * one_minus_r2 + 2.0 * (1.0 + one_minus_r2);
            let qc1 = 2.0;
            let g1 = solve_positive_quadratic(qa1, qb1, qc1).unwrap_or(g_hat);
            let neg_h2_num = neg_h2_at(g1, a_pow - 1.0);
            let shrink = if neg_h2_num > 1e-12 {
                let lm_num = h_num(g1) + 0.5 * (2.0 * std::f64::consts::PI / neg_h2_num).ln();
                (lm_num - lm).exp().clamp(0.0, 1.0)
            } else {
                (g_hat / (1.0 + g_hat)).clamp(0.0, 1.0)
            };
            Ok((lm, shrink))
        }
        BasLinearPrior::HyperGN { alpha } => {
            // Exact joint integral for hyper-g/n over tau = ln(g) in (-inf, +inf):
            let log_c = (0.5 * (alpha - 2.0) / nf).ln();
            let ln_inv_n = -nf.ln();
            let half_df = 0.5 * df_resid;
            let half_nm1 = 0.5 * (nf - 1.0);
            let half_alpha = 0.5 * alpha;
            let log_h = |tau: f64| -> f64 {
                if !tau.is_finite() || tau < -700.0 || tau > 700.0 {
                    return f64::NEG_INFINITY;
                }
                let log1p_g = softplus(tau);
                let log1p_gomr = log1p_exp_times(tau, ln_omr);
                let log1p_gn = log1p_exp_times(tau, ln_inv_n);
                log_c + half_df * log1p_g - half_nm1 * log1p_gomr - half_alpha * log1p_gn + tau
            };
            let grad_neg_hess = |tau: f64| -> (f64, f64) {
                let u1 = sigmoid(tau);
                let u1_c = sigmoid(-tau);
                let u2 = sigmoid(tau + ln_omr);
                let u2_c = sigmoid(-(tau + ln_omr));
                let u3 = sigmoid(tau + ln_inv_n);
                let u3_c = sigmoid(-(tau + ln_inv_n));
                let grad = half_df * u1 - half_nm1 * u2 - half_alpha * u3 + 1.0;
                let h2 = half_df * u1 * u1_c - half_nm1 * u2 * u2_c - half_alpha * u3 * u3_c;
                (grad, -h2)
            };
            // Cubic numerator P(g) = (1+g)*(1+g*omr)*(n+g)*grad(ln g)
            let a3 = (half_df - half_nm1 - half_alpha + 1.0) * one_minus_r2;
            let a2 = (half_df - half_nm1 + 1.0) * nf * one_minus_r2
                + (half_df - half_alpha + 1.0)
                + (-half_nm1 - half_alpha + 1.0) * one_minus_r2;
            let a1 = (half_df + 1.0) * nf
                + (1.0 - half_nm1) * nf * one_minus_r2
                + (1.0 - half_alpha);
            let mut extra = vec![nf.ln()];
            let f_stat = (r2 / kf) / (one_minus_r2 / df_resid);
            if f_stat > 1.0 {
                extra.push((f_stat - 1.0).ln());
            }
            push_positive_quad_log_roots(3.0 * a3, 2.0 * a2, a1, &mut extra);
            let modes = find_all_tau_maxima(&grad_neg_hess, &extra);
            exact_log_g_integral_and_weight(log_h, grad_neg_hess, sigmoid, &modes)
        }
    }
}

/// Solve `a*u^2 + b*u + c = 0` for a root in `(0, 1)` using Citardauq's cancellation-free formula.
fn solve_unit_quadratic(a: f64, b: f64, c: f64) -> Option<f64> {
    let scale = a.abs().max(b.abs()).max(c.abs());
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let a = a / scale;
    let b = b / scale;
    let c = c / scale;
    if a.abs() < 1e-15 {
        if b.abs() > 1e-15 {
            let r = -c / b;
            if r > 0.0 && r < 1.0 {
                return Some(r);
            }
        }
        return None;
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let sd = disc.sqrt();
    let qv = -0.5 * (b + if b >= 0.0 { sd } else { -sd });
    let mut best = None;
    if qv != 0.0 {
        for r in [qv / a, c / qv] {
            if r.is_finite() && r > 0.0 && r < 1.0 {
                best = Some(r);
            }
        }
    }
    best
}

fn solve_positive_quadratic(a: f64, b: f64, c: f64) -> Option<f64> {
    let scale = a.abs().max(b.abs()).max(c.abs());
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    let a = a / scale;
    let b = b / scale;
    let c = c / scale;
    if a.abs() < 1e-15 {
        return if b.abs() > 1e-15 && -c / b > 0.0 {
            Some(-c / b)
        } else {
            None
        };
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let sd = disc.sqrt();
    let qv = -0.5 * (b + if b >= 0.0 { sd } else { -sd });
    if qv == 0.0 {
        return None;
    }
    let r1 = qv / a;
    let r2 = c / qv;
    if r1 > 0.0 && r2 > 0.0 {
        Some(r1.max(r2))
    } else if r1 > 0.0 {
        Some(r1)
    } else if r2 > 0.0 {
        Some(r2)
    } else {
        None
    }
}

// @method: reg-linear-eval-model
fn evaluate_linear_model(
    suff: &LinearSuffStats,
    mask: &[bool],
    space: &TermSpace,
    config: &BasLinearConfig,
) -> Result<EvaluatedModel> {
    let predictors: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(j, &inc)| if inc { Some(j) } else { None })
        .collect();
    let k = predictors.len();
    let k_free = space.k_free(mask);
    let p_free = space.p_free();
    let log_prior_raw = config.model_prior.log_prior(k_free, p_free);

    let mut cond_mean = vec![0.0; suff.p + 1];
    let mut cond_sd = vec![0.0; suff.p + 1];
    cond_mean[0] = suff.y_mean;

    if k == 0 {
        let df0 = suff.n as f64 - 1.0;
        let s2 = suff.sst / df0;
        cond_sd[0] = (s2 / suff.sum_w).sqrt();
        let (log_marg, shrinkage) =
            linear_log_marg_and_shrinkage(suff.n, 0, 0.0, suff.sst, config.prior)?;
        return Ok(EvaluatedModel {
            mask: mask.to_vec(),
            predictors,
            log_marg,
            log_prior_raw,
            fit_stat: 0.0,
            shrinkage,
            df_resid: df0,
            cond_mean,
            cond_sd,
        });
    }

    if k + 1 >= suff.n {
        return Ok(EvaluatedModel {
            mask: mask.to_vec(),
            predictors,
            log_marg: f64::NEG_INFINITY,
            log_prior_raw,
            fit_stat: 1.0,
            shrinkage: 0.0,
            df_resid: 0.0,
            cond_mean,
            cond_sd,
        });
    }

    // Extract k x k submatrix of XtX and k-vector of Xty
    let mut a = DMatrix::zeros(k, k);
    let mut b = DVector::zeros(k);
    for (r, &jr) in predictors.iter().enumerate() {
        b[r] = suff.xty[jr];
        for (c, &jc) in predictors.iter().enumerate() {
            a[(r, c)] = suff.xtx[(jr, jc)];
        }
    }

    let (beta_hat, xtx_inv_diag) = match a.clone().cholesky() {
        Some(chol) => {
            let beta = chol.solve(&b);
            let inv = chol.inverse();
            let diag: Vec<f64> = (0..k).map(|i| inv[(i, i)].max(0.0)).collect();
            (beta, diag)
        }
        None => {
            if !a.iter().all(|v| v.is_finite()) || !b.iter().all(|v| v.is_finite()) {
                return Err(BfError::Numerical(
                    "non-finite cross-product matrix in bas_lm (rescale extreme inputs)".into(),
                ));
            }
            let svd = a.svd(true, true);
            let max_sv = svd.singular_values.max();
            let tol = max_sv * 1e-12;
            let beta = svd.solve(&b, tol).unwrap_or_else(|_| DVector::zeros(k));
            let mut diag = vec![0.0; k];
            if let Some(vt) = svd.v_t {
                for i in 0..k {
                    let sv = svd.singular_values[i];
                    if sv > tol {
                        let inv_sv = 1.0 / sv;
                        for j in 0..k {
                            let v_ji = vt[(i, j)];
                            diag[j] += v_ji * v_ji * inv_sv;
                        }
                    }
                }
            }
            (beta, diag)
        }
    };

    let ss_reg = b.dot(&beta_hat).clamp(0.0, suff.sst);
    let r2 = (ss_reg / suff.sst).clamp(0.0, 1.0 - 1e-15);
    let rss = (suff.sst - ss_reg).max(0.0);
    let df_resid = (suff.n - k - 1) as f64;
    let s2 = rss / df_resid;
    cond_sd[0] = (s2 / suff.sum_w).sqrt();

    let (log_marg, shrinkage) =
        linear_log_marg_and_shrinkage(suff.n, k, r2, suff.sst, config.prior)?;

    let sd_scale = if config.prior.is_ic() {
        1.0
    } else {
        shrinkage.max(0.0).sqrt()
    };

    for (r, &jr) in predictors.iter().enumerate() {
        cond_mean[jr + 1] = shrinkage * beta_hat[r];
        let mle_se = (s2 * xtx_inv_diag[r]).max(0.0).sqrt();
        cond_sd[jr + 1] = sd_scale * mle_se;
    }

    Ok(EvaluatedModel {
        mask: mask.to_vec(),
        predictors,
        log_marg,
        log_prior_raw,
        fit_stat: r2,
        shrinkage,
        df_resid,
        cond_mean,
        cond_sd,
    })
}

/// Run Bayesian Linear Regression with Bayesian Model Averaging (BMA),
/// matching `BAS::bas.lm`.
// @method: reg-bas-lm
pub fn bas_lm(
    y: &[f64],
    x_cols: &[Vec<f64>],
    names: &[String],
    config: &BasLinearConfig,
) -> Result<BasLinearResult> {
    config.prior.validate()?;
    config.model_prior.validate()?;
    let p = x_cols.len();
    if names.len() != p {
        return Err(BfError::InvalidInput(format!(
            "names length {} does not match predictor count {}",
            names.len(),
            p
        )));
    }
    let suff = LinearSuffStats::from_data(y, x_cols, config.weights.as_deref())?;
    let space = TermSpace::new(
        p,
        &config.include_always,
        config.groups.as_deref(),
        config.parents.as_deref(),
    )?;
    let p_free = space.p_free();
    let mut null_predictors: Vec<usize> = (0..p).filter(|&j| space.fixed_mask[j]).collect();
    null_predictors.sort_unstable();

    let exact = p_free <= config.exact_max_p;
    let mut mcmc_null_meta: Option<(f64, f64, f64)> = None;
    let (evaluated, mcmc_info): (Vec<EvaluatedModel>, Option<McmcBmaInfo>) = if exact {
        let masks = space.enumerate_valid_masks();
        let evals = masks
            .par_iter()
            .map(|mask| evaluate_linear_model(&suff, mask, &space, config))
            .collect::<Result<Vec<_>>>()?;
        (evals, None)
    } else {
        let chains = config.mcmc_chains.max(1);
        let iters = config.mcmc_iterations.max(500);
        let burnin = (iters / 5).max(200);
        let null_eval = evaluate_linear_model(&suff, &space.fixed_mask, &space, config)?;
        let null_log_marg = null_eval.log_marg;

        let chain_visits: Vec<HashMap<Vec<bool>, usize>> = (0..chains)
            .into_par_iter()
            .map(|c| -> Result<HashMap<Vec<bool>, usize>> {
                let mut rng = StdRng::seed_from_u64(
                    config
                        .seed
                        .wrapping_add((c as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let mut current = space.fixed_mask.clone();
                if c > 0 {
                    for unit in &space.free_units {
                        if rng.gen_bool(0.3) {
                            for &col_idx in unit {
                                current[col_idx] = true;
                            }
                        }
                    }
                    space.close_heredity(&mut current);
                }
                let mut score_cache: HashMap<Vec<bool>, f64> = HashMap::new();
                let mut get_score = |mask: &[bool]| -> Result<f64> {
                    if let Some(&sc) = score_cache.get(mask) {
                        return Ok(sc);
                    }
                    let ev = evaluate_linear_model(&suff, mask, &space, config)?;
                    let sc = ev.log_marg + ev.log_prior_raw;
                    score_cache.insert(mask.to_vec(), sc);
                    Ok(sc)
                };
                let mut cur_score = get_score(&current)?;
                let mut visits: HashMap<Vec<bool>, usize> = HashMap::new();

                for step in 0..(burnin + iters) {
                    let mut prop = current.clone();
                    let mut propose_move = true;
                    // Strictly reversible MC3 proposal kernel:
                    // - Prob 0.75 (or 1.0 if p_free < 2): uniform single-unit flip (symmetric)
                    // - Prob 0.25: uniform included/excluded swap; self-loop at boundary k=0 or k=p_free
                    //   (no fallback to flip -> exact Hastings ratio = 1.0 everywhere, including heredity!)
                    if rng.gen_bool(0.75) || p_free < 2 {
                        let ui = rng.gen_range(0..p_free);
                        let target_on = !prop[space.free_units[ui][0]];
                        for &col_idx in &space.free_units[ui] {
                            prop[col_idx] = target_on;
                        }
                    } else {
                        let inc: Vec<usize> = (0..p_free)
                            .filter(|&ui| prop[space.free_units[ui][0]])
                            .collect();
                        let exc: Vec<usize> = (0..p_free)
                            .filter(|&ui| !prop[space.free_units[ui][0]])
                            .collect();
                        if !inc.is_empty() && !exc.is_empty() {
                            let i1 = inc[rng.gen_range(0..inc.len())];
                            let i2 = exc[rng.gen_range(0..exc.len())];
                            for &col_idx in &space.free_units[i1] {
                                prop[col_idx] = false;
                            }
                            for &col_idx in &space.free_units[i2] {
                                prop[col_idx] = true;
                            }
                        } else {
                            propose_move = false;
                        }
                    }
                    if propose_move && space.is_hereditary(&prop) {
                        let prop_score = get_score(&prop)?;
                        let log_acc = prop_score - cur_score;
                        if log_acc >= 0.0 || rng.gen::<f64>().ln() < log_acc {
                            current = prop;
                            cur_score = prop_score;
                        }
                    }
                    if step >= burnin {
                        *visits.entry(current.clone()).or_insert(0) += 1;
                    }
                }
                Ok(visits)
            })
            .collect::<Result<Vec<_>>>()?;

        let mut merged: HashMap<Vec<bool>, usize> = HashMap::new();
        for cv in chain_visits {
            for (mask, cnt) in cv {
                *merged.entry(mask).or_insert(0) += cnt;
            }
        }
        let mut pairs: Vec<(Vec<bool>, usize)> = merged.into_iter().collect();
        // Deterministic ordering before parallel evaluation
        pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let evals = pairs
            .par_iter()
            .map(|(mask, _)| evaluate_linear_model(&suff, mask, &space, config))
            .collect::<Result<Vec<_>>>()?;
        let visits: Vec<usize> = pairs.into_iter().map(|(_, cnt)| cnt).collect();
        let prior_summary = space.exact_prior_summary(&config.model_prior);
        let null_prior_prob = if null_eval.log_prior_raw.is_finite() && prior_summary.log_z.is_finite() {
            (null_eval.log_prior_raw - prior_summary.log_z).min(0.0).exp()
        } else {
            0.0
        };
        mcmc_null_meta = Some((null_log_marg, null_prior_prob, null_eval.fit_stat));
        (
            evals,
            Some(McmcBmaInfo {
                visits,
                null_log_marg,
                prior_summary,
            }),
        )
    };

    let n_models_evaluated = evaluated.len();
    let (models, coefficients) = assemble_bma(
        evaluated,
        names,
        &null_predictors,
        config.credible_interval,
        mcmc_info,
    );

    let (null_log_marg, null_prior_prob, null_fit_stat) = if let Some(meta) = mcmc_null_meta {
        meta
    } else if let Some(m0) = models.iter().find(|m| m.predictors == null_predictors) {
        (m0.log_marg, m0.prior_prob, m0.fit_stat)
    } else {
        (0.0, 0.0, 0.0)
    };

    Ok(BasLinearResult {
        n: suff.n,
        n_predictors: p,
        n_models_evaluated,
        exact,
        null_log_marg,
        null_prior_prob,
        null_fit_stat,
        models,
        coefficients,
    })
}
