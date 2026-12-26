//! Bayesian Logistic Regression / BMA matching `BAS::bas.glm` (Li & Clyde, 2018, JASA).
//!
//! Fits each candidate logistic model via damped IRLS / Newton-Raphson with Cholesky solves,
//! computes the exact Schur-complement Wald quadratic form `Q = b^T I_schur b`, and evaluates
//! exact marginal likelihoods & posterior shrinkage factors across all 8 `BAS::bas.glm` priors
//! (`CCH`, `robust`, `intrinsic`, `beta.prime`, `g.prior`, `EB.local`, `BIC`, `AIC`) in parallel.

use std::collections::HashMap;

use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use statrs::function::gamma::{gamma_lr, ln_gamma};

use crate::error::{BfError, Result};
use crate::math::quad::quad_finite;
use crate::regression::{
    assemble_bma, BasLogisticConfig, BasLogisticPrior, BasLogisticResult, EvaluatedModel,
    McmcBmaInfo, TermSpace,
};

struct LogisticFit {
    beta: DVector<f64>,
    se: Vec<f64>,
    deviance: f64,
    i00: f64,
    q_quad: f64,
}

/// Damped IRLS / Newton-Raphson solver for (optionally weighted) logistic regression `logit(p) = X * beta`.
/// Column 0 of design matrix is always the intercept `1.0`.
// @method: reg-logistic-irls
fn fit_logistic_irls(
    y: &[f64],
    x_cols: &[Vec<f64>],
    predictors: &[usize],
    weights: Option<&[f64]>,
) -> LogisticFit {
    let n = y.len();
    let k = predictors.len();
    let d = k + 1;

    let (sum_w, sum_wy) = match weights {
        Some(ws) => {
            let sw: f64 = ws.iter().sum();
            let swy: f64 = y.iter().zip(ws).map(|(&yi, &wi)| wi * yi).sum();
            (sw.max(1e-12), swy)
        }
        None => (n as f64, y.iter().sum::<f64>()),
    };
    let obs_w = |i: usize| -> f64 { weights.map_or(1.0, |ws| ws[i]) };

    let y_mean = (sum_wy / sum_w).clamp(1e-6, 1.0 - 1e-6);
    let mut beta = DVector::zeros(d);
    beta[0] = (y_mean / (1.0 - y_mean)).ln();

    let eval_deviance = |b: &DVector<f64>| -> f64 {
        let mut dev = 0.0;
        for i in 0..n {
            let wi = obs_w(i);
            if wi <= 0.0 {
                continue;
            }
            let mut eta = b[0];
            for (r, &jr) in predictors.iter().enumerate() {
                eta += b[r + 1] * x_cols[jr][i];
            }
            let log1p_exp = if eta > 0.0 {
                eta + (-eta).exp().ln_1p()
            } else {
                eta.exp().ln_1p()
            };
            dev += 2.0 * wi * (log1p_exp - y[i] * eta);
        }
        dev
    };

    let mut cur_dev = eval_deviance(&beta);

    let mut info = DMatrix::zeros(d, d);
    let mut grad = DVector::zeros(d);

    for _iter in 0..60 {
        info.fill(0.0);
        grad.fill(0.0);

        for i in 0..n {
            let wi = obs_w(i);
            if wi <= 0.0 {
                continue;
            }
            let mut eta = beta[0];
            for (r, &jr) in predictors.iter().enumerate() {
                eta += beta[r + 1] * x_cols[jr][i];
            }
            let p = if eta >= 0.0 {
                1.0 / (1.0 + (-eta).exp())
            } else {
                let e = eta.exp();
                e / (1.0 + e)
            };
            let w = wi * (p * (1.0 - p)).max(1e-14);
            let resid = wi * (y[i] - p);

            grad[0] += resid;
            info[(0, 0)] += w;
            for (r, &jr) in predictors.iter().enumerate() {
                let xr = x_cols[jr][i];
                grad[r + 1] += xr * resid;
                let wxr = w * xr;
                info[(0, r + 1)] += wxr;
                info[(r + 1, 0)] += wxr;
                for (c, &jc) in predictors.iter().enumerate().skip(r) {
                    let val = wxr * x_cols[jc][i];
                    info[(r + 1, c + 1)] += val;
                    if c != r {
                        info[(c + 1, r + 1)] += val;
                    }
                }
            }
        }

        let delta = match info.clone().cholesky() {
            Some(chol) => chol.solve(&grad),
            None => {
                let mut reg = info.clone();
                for j in 0..d {
                    reg[(j, j)] += 1e-8;
                }
                match reg.cholesky() {
                    Some(chol) => chol.solve(&grad),
                    None => break,
                }
            }
        };

        let mut step = 1.0;
        let mut next_beta = &beta + &delta;
        let mut next_dev = eval_deviance(&next_beta);
        let ls_tol = 1e-10 * (1.0 + cur_dev.abs());
        while (!next_dev.is_finite() || next_dev > cur_dev + ls_tol) && step > 1e-6 {
            step *= 0.5;
            next_beta = &beta + &delta * step;
            next_dev = eval_deviance(&next_beta);
        }

        if !next_dev.is_finite() || next_dev > cur_dev + ls_tol {
            // Line search could not improve deviance (e.g., complete separation or precision floor);
            // keep the last valid iterate rather than overwriting `beta` with a worse/non-finite step.
            break;
        }

        let max_delta = delta
            .iter()
            .map(|v| (v * step).abs())
            .fold(0.0_f64, f64::max);
        let dev_diff = (cur_dev - next_dev).abs();
        let dev_tol = 1e-12 * (1.0 + cur_dev.abs());
        beta = next_beta;
        cur_dev = next_dev;

        if max_delta < 1e-11 && dev_diff <= dev_tol {
            break;
        }
    }

    info.fill(0.0);
    for i in 0..n {
        let wi = obs_w(i);
        if wi <= 0.0 {
            continue;
        }
        let mut eta = beta[0];
        for (r, &jr) in predictors.iter().enumerate() {
            eta += beta[r + 1] * x_cols[jr][i];
        }
        let p = if eta >= 0.0 {
            1.0 / (1.0 + (-eta).exp())
        } else {
            let e = eta.exp();
            e / (1.0 + e)
        };
        let w = wi * (p * (1.0 - p)).max(1e-14);
        info[(0, 0)] += w;
        for (r, &jr) in predictors.iter().enumerate() {
            let xr = x_cols[jr][i];
            let wxr = w * xr;
            info[(0, r + 1)] += wxr;
            info[(r + 1, 0)] += wxr;
            for (c, &jc) in predictors.iter().enumerate().skip(r) {
                let val = wxr * x_cols[jc][i];
                info[(r + 1, c + 1)] += val;
                if c != r {
                    info[(c + 1, r + 1)] += val;
                }
            }
        }
    }

    let i00 = info[(0, 0)].max(1e-14);

    let se = match info.clone().cholesky() {
        Some(chol) => {
            let inv = chol.inverse();
            (0..d).map(|j| inv[(j, j)].max(0.0).sqrt()).collect()
        }
        None => {
            if !info.iter().all(|v| v.is_finite()) {
                vec![f64::NAN; d]
            } else {
                // Rank-deficient / separated Fisher info: use SVD pseudoinverse rather than
                // adding an arbitrary 1e-8 ridge that inflates SEs to ~1e4.
                let svd = info.clone().svd(true, true);
                let max_sv = svd.singular_values.max();
                let tol = max_sv * 1e-12;
                let mut diag = vec![0.0; d];
                if let Some(vt) = svd.v_t {
                    for i in 0..d {
                        let sv = svd.singular_values[i];
                        if sv > tol {
                            let inv_sv = 1.0 / sv;
                            for j in 0..d {
                                let v_ji = vt[(i, j)];
                                diag[j] += v_ji * v_ji * inv_sv;
                            }
                        }
                    }
                }
                diag.into_iter().map(|v| v.max(0.0).sqrt()).collect()
            }
        }
    };

    let q_quad = if k == 0 {
        0.0
    } else {
        let mut q = 0.0;
        let mut b_dot_ib0 = 0.0;
        for r in 0..k {
            b_dot_ib0 += beta[r + 1] * info[(r + 1, 0)];
            for c in 0..k {
                q += beta[r + 1] * info[(r + 1, c + 1)] * beta[c + 1];
            }
        }
        (q - (b_dot_ib0 * b_dot_ib0) / i00).max(0.0)
    };

    LogisticFit {
        beta,
        se,
        deviance: cur_dev,
        i00,
        q_quad,
    }
}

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

/// Exact `ln(∫_0^1 t^(p0 - 1) * exp(-c * t) dt)` for `p0 > 0, c >= 0`.
///
/// Uses the strictly positive lower incomplete gamma series when `c < p0` and `P(p0, c)` could
/// underflow, and the regularized incomplete gamma `gamma_lr(p0, c)` when `P(p0, c)` is O(1)
/// (always `> 0.5` for `c >= p0`), avoiding both underflow at tiny `c` and overflow at huge `c`.
// @method: reg-logistic-inc-gamma
fn log_incomplete_gamma_unit(p0: f64, c: f64) -> Result<f64> {
    if !p0.is_finite() || p0 <= 0.0 || !c.is_finite() || c < 0.0 {
        return Err(BfError::Numerical(format!(
            "log_incomplete_gamma_unit invalid args: p0={p0}, c={c}"
        )));
    }
    if c == 0.0 {
        return Ok(-p0.ln());
    }
    // Use the exact positive-term series:
    //   ∫_0^1 t^(p0-1) exp(-c*t) dt = (exp(-c) / p0) * sum_{m>=0} c^m / ((p0+1)...(p0+m))
    // whenever c < p0 and P(p0, c) could be small enough to lose precision or underflow.
    let use_series = c < p0 && (c <= 1.0 || c < 0.5 * p0 || (p0 - c) > 6.0 * p0.sqrt());
    if use_series {
        let mut term = 1.0_f64;
        let mut sum = 1.0_f64;
        let mut converged = false;
        for m in 1..=20_000 {
            term *= c / (p0 + m as f64);
            sum += term;
            if term <= sum * 1e-16 {
                converged = true;
                break;
            }
            if !sum.is_finite() {
                break;
            }
        }
        if converged && sum.is_finite() && sum > 0.0 {
            let val = -c - p0.ln() + sum.ln();
            if val.is_finite() {
                return Ok(val);
            }
        }
    }
    let p_reg = gamma_lr(p0, c);
    if p_reg.is_finite() && p_reg > 0.0 {
        let val = ln_gamma(p0) - p0 * c.ln() + p_reg.ln();
        if val.is_finite() {
            return Ok(val);
        }
    }
    // Fallback directly to logit-space quadrature (never recurses back into gamma closed form!).
    log_tcch_integral_logit_quad(p0, 1.0, 0.0, 1.0, c)
}

/// Exact `E[t]` for `p(t) ∝ t^(p0 - 1) * exp(-c * t)` on `(0, 1)` with `p0 > 0, c >= 0`,
/// computing `I(p0 + 1, c) / I(p0, c)` without catastrophic cancellation at huge `c`.
fn exp_t_gamma_unit(p0: f64, c: f64) -> Result<f64> {
    if c == 0.0 {
        return Ok(p0 / (p0 + 1.0));
    }
    let p1_next = p0 + 1.0;
    let both_reg = !(c < p1_next
        && (c <= 1.0 || c < 0.5 * p1_next || (p1_next - c) > 6.0 * p1_next.sqrt()));
    if both_reg {
        let p_num = gamma_lr(p1_next, c);
        let p_den = gamma_lr(p0, c);
        if p_num.is_finite() && p_den.is_finite() && p_num > 0.0 && p_den > 0.0 {
            let ratio = (p0 / c) * (p_num / p_den);
            if ratio.is_finite() {
                return Ok(ratio.clamp(0.0, 1.0));
            }
        }
    }
    let ln_num = log_incomplete_gamma_unit(p1_next, c)?;
    let ln_den = log_incomplete_gamma_unit(p0, c)?;
    let ratio = (ln_num - ln_den).exp();
    if !ratio.is_finite() {
        return Err(BfError::Numerical(format!(
            "exp_t_gamma_unit non-finite ratio for p0={p0}, c={c}"
        )));
    }
    Ok(ratio.clamp(0.0, 1.0))
}

/// Closed-form unique logit-space mode `z* = ln(t* / (1 - t*))` of
/// `t^p0 * (1 - t)^p1 * exp(-c * t)` for `p0 > 0, p1 > 0, c in R`.
fn logit_mode_r0(p0: f64, p1: f64, c: f64) -> f64 {
    if c == 0.0 {
        return (p0 / p1).ln();
    }
    if c < 0.0 {
        return -logit_mode_r0(p1, p0, -c);
    }
    // c > 0: unique root in (0, 1) of c*t^2 - (p0 + p1 + c)*t + p0 = 0
    let b = p0 + p1 + c;
    let disc = (p1 + c - p0).hypot(2.0 * (p0 * p1).sqrt());
    let t_star = (2.0 * p0) / (b + disc);
    let u = p0 + p1 - c;
    let one_minus_t_star = if u <= 0.0 {
        (-u + disc) / (2.0 * c)
    } else {
        (2.0 * p1) / (u + disc)
    };
    t_star.ln() - one_minus_t_star.ln()
}

/// Evaluate `ln ∫_0^1 t^(p0 - 1) * (1 - t)^(p1 - 1) * (1 + (theta - 1)*t)^(-r) * exp(-c*t) dt`
/// in logit coordinates `z = ln(t / (1 - t))`, eliminating both endpoint singularities and keeping
/// the peak width `O(1)` even for `c, p1 = 10^9`.
fn log_tcch_integral_logit(p0: f64, p1: f64, r: f64, theta: f64, c: f64) -> Result<f64> {
    if !p0.is_finite()
        || p0 <= 0.0
        || !p1.is_finite()
        || p1 <= 0.0
        || !r.is_finite()
        || !theta.is_finite()
        || theta <= 0.0
        || !c.is_finite()
    {
        return Err(BfError::Numerical(format!(
            "log_tcch_integral_logit invalid args: p0={p0}, p1={p1}, r={r}, theta={theta}, c={c}"
        )));
    }

    let has_r = r != 0.0 && (theta - 1.0).abs() > 0.0;

    // Exact closed forms when available.
    if !has_r && c == 0.0 {
        return Ok(ln_gamma(p0) + ln_gamma(p1) - ln_gamma(p0 + p1));
    }
    if !has_r && (p1 - 1.0).abs() == 0.0 && c >= 0.0 {
        return log_incomplete_gamma_unit(p0, c);
    }

    log_tcch_integral_logit_quad(p0, p1, r, theta, c)
}

/// Pure logit-space adaptive GK15 evaluator for the tCCH integral (no dispatch back to
/// `log_incomplete_gamma_unit`, guaranteeing zero mutual recursion).
// @method: reg-logistic-tcch-quad
fn log_tcch_integral_logit_quad(p0: f64, p1: f64, r: f64, theta: f64, c: f64) -> Result<f64> {
    let has_r = r != 0.0 && (theta - 1.0).abs() > 0.0;
    let log_theta = theta.ln();

    let phi_raw = |z: f64| -> f64 {
        let log_t = -softplus(-z);
        let log_1mt = -softplus(z);
        let t = sigmoid(z);
        let r_term = if has_r {
            -r * (softplus(z + log_theta) - softplus(z))
        } else {
            0.0
        };
        let ct = if t == 0.0 { 0.0 } else { c * t };
        p0 * log_t + p1 * log_1mt + r_term - ct
    };

    let phi_prime = |z: f64| -> f64 {
        let t = sigmoid(z);
        let omt = sigmoid(-z);
        let tt = t * omt;
        let ct = if tt == 0.0 { 0.0 } else { c * tt };
        let mut dp = p0 * omt - p1 * t - ct;
        if has_r {
            dp -= r * (sigmoid(z + log_theta) - t);
        }
        dp
    };

    let phi_second = |z: f64| -> f64 {
        let t = sigmoid(z);
        let omt = sigmoid(-z);
        let tt = t * omt;
        let c_term = if tt == 0.0 {
            0.0
        } else {
            c * tt * (omt - t)
        };
        let mut d2 = -(p0 + p1) * tt - c_term;
        if has_r {
            let z_th = z + log_theta;
            let s_th = sigmoid(z_th);
            let s_th_c = sigmoid(-z_th);
            d2 -= r * (s_th * s_th_c - tt);
        }
        d2
    };

    // Locate all local maxima in z-space to guarantee phi_star is the true global maximum.
    let mut local_maxima: Vec<f64> = Vec::with_capacity(3);
    if !has_r {
        let mut z = logit_mode_r0(p0, p1, c);
        for _ in 0..8 {
            let g = phi_prime(z);
            let h = phi_second(z);
            if !g.is_finite() || !h.is_finite() || h >= -1e-18 {
                break;
            }
            let step = (g / h).clamp(-2.0, 2.0);
            z -= step;
            if step.abs() < 1e-14 {
                break;
            }
        }
        local_maxima.push(z);
    } else {
        let delta = theta - 1.0;
        let z_est = logit_mode_r0(p0, p1, c);
        let mut z_lo_end = z_est.min(-20.0);
        for _ in 0..40 {
            if phi_prime(z_lo_end) > 0.0 {
                break;
            }
            z_lo_end -= 20.0;
        }
        let mut z_hi_end = z_est.max(20.0);
        for _ in 0..40 {
            if phi_prime(z_hi_end) < 0.0 {
                break;
            }
            z_hi_end += 20.0;
        }

        // Critical points of the cubic numerator P(t) = a3*t^3 + a2*t^2 + a1*t + a0
        // partition (0, 1) into monotone sub-intervals.
        let mut anchors: Vec<f64> = vec![z_lo_end, z_est, 0.0, z_hi_end];
        let a3 = c * delta;
        let a2 = c - (p0 + p1 + c) * delta + r * delta;
        let a1 = p0 * delta - (p0 + p1 + c) - r * delta;
        let q_scale = (3.0 * a3).abs().max((2.0 * a2).abs()).max(a1.abs());
        let push_t_anchor = |t: f64, out: &mut Vec<f64>| {
            if t.is_finite() && t > 0.0 && t < 1.0 {
                let z = if t <= 0.5 {
                    t.ln() - (-t).ln_1p()
                } else {
                    t.ln() - (1.0 - t).ln()
                };
                if z.is_finite() && z > z_lo_end && z < z_hi_end {
                    out.push(z);
                }
            }
        };
        if q_scale > 0.0 {
            let qa = (3.0 * a3) / q_scale;
            let qb = (2.0 * a2) / q_scale;
            let qc = a1 / q_scale;
            if qa.abs() > 1e-15 {
                let disc = qb * qb - 4.0 * qa * qc;
                if disc >= 0.0 {
                    let sdisc = disc.sqrt();
                    // Citardauq's formula avoids catastrophic cancellation when |4*qa*qc| << qb^2
                    let qv = -0.5 * (qb + if qb >= 0.0 { sdisc } else { -sdisc });
                    if qv != 0.0 {
                        push_t_anchor(qv / qa, &mut anchors);
                        push_t_anchor(qc / qv, &mut anchors);
                    } else {
                        push_t_anchor(0.0, &mut anchors);
                    }
                }
            } else if qb.abs() > 1e-15 {
                push_t_anchor(-qc / qb, &mut anchors);
            }
        }
        anchors.sort_by(|a, b| a.total_cmp(b));
        anchors.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

        for pair in anchors.windows(2) {
            let (mut lo, mut hi) = (pair[0], pair[1]);
            let f_lo = phi_prime(lo);
            let f_hi = phi_prime(hi);
            if f_lo >= 0.0 && f_hi <= 0.0 {
                for _ in 0..80 {
                    let mid = 0.5 * (lo + hi);
                    if (hi - lo) <= 1e-13 * (1.0 + mid.abs()) {
                        break;
                    }
                    if phi_prime(mid) >= 0.0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                local_maxima.push(0.5 * (lo + hi));
            }
        }
        if local_maxima.is_empty() {
            local_maxima.push(z_est);
        }
    }

    let mut z_star = local_maxima[0];
    let mut phi_star_raw = phi_raw(z_star);
    for &zm in &local_maxima[1..] {
        let pm = phi_raw(zm);
        if pm.is_finite() && (!phi_star_raw.is_finite() || pm > phi_star_raw) {
            phi_star_raw = pm;
            z_star = zm;
        }
    }
    if !phi_star_raw.is_finite() {
        return Err(BfError::Numerical(format!(
            "log_tcch_integral_logit non-finite peak: p0={p0}, p1={p1}, r={r}, theta={theta}, c={c}"
        )));
    }

    // Factor out `-c` when z_star > 0 (`t ≈ 1`) so `-c*t = -c + c*(1 - t)` avoids large-negative-s cancellation.
    let use_right_shift = z_star > 0.0 && c != 0.0;
    let c_shift = if use_right_shift { c } else { 0.0 };
    let phi = |z: f64| -> f64 {
        let log_t = -softplus(-z);
        let log_1mt = -softplus(z);
        let r_term = if has_r {
            -r * (softplus(z + log_theta) - softplus(z))
        } else {
            0.0
        };
        let exp_term = if use_right_shift {
            let omt = sigmoid(-z);
            if omt == 0.0 { 0.0 } else { c * omt }
        } else {
            let t = sigmoid(z);
            if t == 0.0 { 0.0 } else { -c * t }
        };
        p0 * log_t + p1 * log_1mt + r_term + exp_term
    };
    let phi_star = phi(z_star);

    let d2 = phi_second(z_star);
    let w = if d2.is_finite() && d2 < -1e-12 {
        (-1.0 / d2).sqrt()
    } else {
        1.0
    }
    .clamp(1e-6, 10.0);

    // Find left & right cutoffs where exp(phi(z) - phi_star) < exp(-50) ~ 2e-22.
    let mut step_l = w;
    let mut z_lo = z_star - step_l;
    for _ in 0..60 {
        let diff = phi(z_lo) - phi_star;
        if diff < -50.0 && phi_prime(z_lo) > 0.0 {
            break;
        }
        step_l *= 2.0;
        z_lo = z_star - step_l;
    }

    let mut step_r = w;
    let mut z_hi = z_star + step_r;
    for _ in 0..60 {
        let diff = phi(z_hi) - phi_star;
        if diff < -50.0 && phi_prime(z_hi) < 0.0 {
            break;
        }
        step_r *= 2.0;
        z_hi = z_star + step_r;
    }

    // Build geometric breakpoints around z_star (plus any secondary maxima) so GK15
    // resolves both narrow peaks and asymmetric heavy tails cleanly.
    let mut pts: Vec<f64> = vec![z_lo, z_star, z_hi];
    for &zm in &local_maxima {
        if zm > z_lo && zm < z_hi {
            pts.push(zm);
        }
    }
    let mut span = 8.0 * w;
    while z_star - span > z_lo {
        pts.push(z_star - span);
        span *= 8.0;
    }
    let mut span = 8.0 * w;
    while z_star + span < z_hi {
        pts.push(z_star + span);
        span *= 8.0;
    }
    pts.sort_by(|a, b| a.total_cmp(b));
    pts.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * (1.0 + a.abs()));

    let integrand = |z: f64| -> f64 {
        let diff = phi(z) - phi_star;
        if diff < -740.0 || !diff.is_finite() {
            0.0
        } else {
            diff.exp()
        }
    };

    // Integrate panels touching z_star first to establish the overall integral magnitude
    // for outer-tail absolute error tolerances.
    let star_idx = pts
        .iter()
        .position(|&x| (x - z_star).abs() <= 1e-12 * (1.0 + z_star.abs()))
        .unwrap_or(1);

    let mut total = 0.0_f64;
    let mut total_err = 0.0_f64;
    let mut core_sum = 0.0_f64;

    if star_idx > 0 {
        let r_l = quad_finite(integrand, pts[star_idx - 1], pts[star_idx], 0.0, 1e-12, 256);
        core_sum += r_l.value;
        total += r_l.value;
        total_err += r_l.abs_error;
    }
    if star_idx + 1 < pts.len() {
        let r_r = quad_finite(integrand, pts[star_idx], pts[star_idx + 1], 0.0, 1e-12, 256);
        core_sum += r_r.value;
        total += r_r.value;
        total_err += r_r.abs_error;
    }

    let tail_abs_tol = (1e-14 * core_sum.abs()).max(1e-300);
    for i in 0..pts.len() - 1 {
        if (star_idx > 0 && i == star_idx - 1) || i == star_idx {
            continue;
        }
        let r_p = quad_finite(integrand, pts[i], pts[i + 1], tail_abs_tol, 1e-12, 256);
        total += r_p.value;
        total_err += r_p.abs_error;
    }

    if !total.is_finite() || total <= 0.0 {
        return Err(BfError::Numerical(format!(
            "log_tcch_integral_logit failed to produce positive finite integral (total={total}) for p0={p0}, p1={p1}, r={r}, theta={theta}, c={c}"
        )));
    }
    if !total_err.is_finite() || total_err > 1e-6 * total {
        return Err(BfError::Numerical(format!(
            "log_tcch_integral_logit did not converge (total={total}, err={total_err}) for p0={p0}, p1={p1}, r={r}, theta={theta}, c={c}"
        )));
    }

    Ok((phi_star - c_shift) + total.ln())
}

/// Evaluate exact `(log_bf_g, shrinkage)` for a tCCH prior:
///
///   t = v * u in (0, 1), u = 1 / (1 + g) = t / v
///   p(t) ∝ t^(alpha/2 - 1) * (1 - t)^(beta/2 - 1) * (1 + (theta - 1) * t)^(-r) * exp(-s * t / (2v))
///
/// Uses exact analytical closed forms for `beta == 2, r == 0` (CCH default & Robust) and
/// `s == 0, r == 0` Beta normalizing constants, and singularity-free logit-space quadrature
/// around the exact global mode for all general tCCH priors.
// @method: reg-logistic-tcch-bf
fn tcch_log_bf_and_shrinkage(
    k: usize,
    q: f64,
    alpha: f64,
    beta: f64,
    s: f64,
    r: f64,
    v: f64,
    theta: f64,
) -> Result<(f64, f64)> {
    let kf = k as f64;
    let a_half = 0.5 * alpha;
    let b_half = 0.5 * beta;
    let c_prior = 0.5 * s / v;
    let c_post = 0.5 * (s + q) / v;
    let p0_post = a_half + 0.5 * kf;

    let has_r = r != 0.0 && (theta - 1.0).abs() > 0.0;

    // Fast exact closed-form branch for beta == 2 (p1 == 1) and r == 0 (or theta == 1)
    // with non-negative decay rates (covers JASP default CCH(1,2,0) and Robust prior).
    if !has_r && (b_half - 1.0).abs() == 0.0 && c_prior >= 0.0 && c_post >= 0.0 {
        let log_z = log_incomplete_gamma_unit(a_half, c_prior)?;
        let log_num = log_incomplete_gamma_unit(p0_post, c_post)?;
        let e_t = exp_t_gamma_unit(p0_post, c_post)?;
        let log_bf = log_num - log_z - 0.5 * kf * v.ln();
        if !log_bf.is_finite() {
            return Err(BfError::Numerical(format!(
                "tcch closed-form log_bf non-finite: k={k}, q={q}, alpha={alpha}, beta={beta}, s={s}, v={v}"
            )));
        }
        let shrinkage = (1.0 - e_t / v).clamp(0.0, 1.0);
        return Ok((log_bf, shrinkage));
    }

    let log_z = log_tcch_integral_logit(a_half, b_half, r, theta, c_prior)?;
    let log_num = log_tcch_integral_logit(p0_post, b_half, r, theta, c_post)?;
    let log_t_num = log_tcch_integral_logit(p0_post + 1.0, b_half, r, theta, c_post)?;

    let log_bf = log_num - log_z - 0.5 * kf * v.ln();
    let e_t = (log_t_num - log_num).exp();
    if !log_bf.is_finite() || !e_t.is_finite() {
        return Err(BfError::Numerical(format!(
            "tcch integral non-finite: log_z={log_z}, log_num={log_num}, log_t_num={log_t_num}"
        )));
    }
    let shrinkage = (1.0 - e_t / v).clamp(0.0, 1.0);
    Ok((log_bf, shrinkage))
}

/// Exact `(log_marg, shrinkage)` for `bas_glm_logistic` matching `BAS::bas.glm`.
// @method: reg-logistic-log-marg
pub(crate) fn logistic_log_marg_and_shrinkage(
    n: usize,
    k: usize,
    deviance: f64,
    i00: f64,
    q: f64,
    prior: BasLogisticPrior,
) -> Result<(f64, f64)> {
    let nf = n as f64;
    let kf = k as f64;

    if matches!(prior, BasLogisticPrior::Bic) {
        return Ok((-0.5 * deviance - 0.5 * kf * nf.ln(), 1.0));
    }
    if matches!(prior, BasLogisticPrior::Aic) {
        return Ok((-0.5 * deviance - kf, 1.0));
    }

    let base = -0.5 * deviance - 0.5 * i00.ln() + 0.5 * (2.0 * std::f64::consts::PI).ln();
    if k == 0 {
        return Ok((base, 1.0));
    }

    match prior {
        BasLogisticPrior::GPrior { g } => {
            let gv = if g > 0.0 { g } else { nf };
            let lm = base - 0.5 * kf * (1.0 + gv).ln() - 0.5 * q / (1.0 + gv);
            Ok((lm, gv / (1.0 + gv)))
        }
        BasLogisticPrior::EbLocal => {
            let g_hat = (q / kf - 1.0).max(0.0);
            let lm = base - 0.5 * kf * (1.0 + g_hat).ln() - 0.5 * q / (1.0 + g_hat);
            Ok((lm, g_hat / (1.0 + g_hat)))
        }
        BasLogisticPrior::Cch { alpha, beta, s } => {
            let (log_bf, shrink) = tcch_log_bf_and_shrinkage(k, q, alpha, beta, s, 0.0, 1.0, 1.0)?;
            Ok((base + log_bf, shrink))
        }
        BasLogisticPrior::Robust => {
            let v = (nf + 1.0) / (kf + 1.0);
            let (log_bf, shrink) = tcch_log_bf_and_shrinkage(k, q, 1.0, 2.0, 0.0, 0.0, v, 1.0)?;
            Ok((base + log_bf, shrink))
        }
        BasLogisticPrior::BetaPrime => {
            let beta = (nf - kf - 1.5).max(0.5);
            let (log_bf, shrink) = tcch_log_bf_and_shrinkage(k, q, 0.5, beta, 0.0, 0.0, 1.0, 1.0)?;
            Ok((base + log_bf, shrink))
        }
        BasLogisticPrior::Intrinsic => {
            let v = (nf + kf + 1.0) / (kf + 1.0);
            let theta = nf / (nf + kf + 1.0);
            let (log_bf, shrink) = tcch_log_bf_and_shrinkage(k, q, 1.0, 1.0, 0.0, 1.0, v, theta)?;
            Ok((base + log_bf, shrink))
        }
        BasLogisticPrior::Bic | BasLogisticPrior::Aic => unreachable!(),
    }
}

fn evaluate_logistic_model(
    y: &[f64],
    x_cols: &[Vec<f64>],
    mask: &[bool],
    space: &TermSpace,
    config: &BasLogisticConfig,
) -> Result<EvaluatedModel> {
    let p = x_cols.len();
    let predictors: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(j, &inc)| if inc { Some(j) } else { None })
        .collect();
    let k = predictors.len();
    let k_free = space.k_free(mask);
    let p_free = space.p_free();
    let log_prior_raw = config.model_prior.log_prior(k_free, p_free);

    if k + 1 >= y.len() {
        return Ok(EvaluatedModel {
            mask: mask.to_vec(),
            predictors,
            log_marg: f64::NEG_INFINITY,
            log_prior_raw,
            fit_stat: 0.0,
            shrinkage: 0.0,
            df_resid: f64::INFINITY,
            cond_mean: vec![0.0; p + 1],
            cond_sd: vec![0.0; p + 1],
        });
    }

    let fit = fit_logistic_irls(y, x_cols, &predictors, config.weights.as_deref());
    if !fit.deviance.is_finite() {
        return Err(BfError::Numerical(format!(
            "logistic IRLS produced non-finite deviance for model with {k} predictors"
        )));
    }
    let (log_marg, shrinkage) = logistic_log_marg_and_shrinkage(
        y.len(),
        k,
        fit.deviance,
        fit.i00,
        fit.q_quad,
        config.prior,
    )?;

    let mut cond_mean = vec![0.0; p + 1];
    let mut cond_sd = vec![0.0; p + 1];
    cond_mean[0] = fit.beta[0];
    cond_sd[0] = if fit.se[0].is_finite() {
        fit.se[0]
    } else {
        0.0
    };

    let sd_scale = if config.prior.is_ic() {
        1.0
    } else {
        shrinkage.max(0.0).sqrt()
    };

    for (r, &jr) in predictors.iter().enumerate() {
        cond_mean[jr + 1] = shrinkage * fit.beta[r + 1];
        let se = if fit.se[r + 1].is_finite() {
            fit.se[r + 1]
        } else {
            0.0
        };
        cond_sd[jr + 1] = sd_scale * se;
    }

    Ok(EvaluatedModel {
        mask: mask.to_vec(),
        predictors,
        log_marg,
        log_prior_raw,
        fit_stat: fit.deviance,
        shrinkage,
        df_resid: f64::INFINITY,
        cond_mean,
        cond_sd,
    })
}

/// Run Bayesian Logistic Regression with Bayesian Model Averaging (BMA),
/// matching `BAS::bas.glm(..., family = binomial())`.
// @method: reg-bas-glm-logistic
pub fn bas_glm_logistic(
    y: &[f64],
    x_cols: &[Vec<f64>],
    names: &[String],
    config: &BasLogisticConfig,
) -> Result<BasLogisticResult> {
    config.prior.validate()?;
    config.model_prior.validate()?;
    let n = y.len();
    let p = x_cols.len();
    if n < 3 {
        return Err(BfError::InvalidInput(
            "bas_glm_logistic requires at least 3 observations".into(),
        ));
    }
    if names.len() != p {
        return Err(BfError::InvalidInput(format!(
            "names length {} does not match predictor count {}",
            names.len(),
            p
        )));
    }
    if y.iter().any(|&v| !v.is_finite() || v < 0.0 || v > 1.0) {
        return Err(BfError::InvalidInput(
            "logistic response y must be in [0, 1]".into(),
        ));
    }
    if let Some(ws) = &config.weights {
        if ws.len() != n {
            return Err(BfError::InvalidInput(format!(
                "weights length {} does not match observation count {}",
                ws.len(),
                n
            )));
        }
        if ws.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(BfError::InvalidInput(
                "logistic weights must be finite and non-negative".into(),
            ));
        }
        let wy: f64 = y.iter().zip(ws).map(|(&yi, &wi)| wi * yi).sum();
        let w_tot: f64 = ws.iter().sum();
        if wy <= 0.0 || wy >= w_tot {
            return Err(BfError::InvalidInput(
                "weighted logistic response y must contain positive mass for both 0s and 1s".into(),
            ));
        }
    } else {
        let y_sum: f64 = y.iter().sum();
        if y_sum <= 0.0 || y_sum >= n as f64 {
            return Err(BfError::InvalidInput(
                "logistic response y must contain both 0s and 1s".into(),
            ));
        }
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
            .map(|mask| evaluate_logistic_model(y, x_cols, mask, &space, config))
            .collect::<Result<Vec<_>>>()?;
        (evals, None)
    } else {
        let chains = config.mcmc_chains.max(1);
        let iters = config.mcmc_iterations.max(500);
        let burnin = (iters / 5).max(200);
        let null_eval = evaluate_logistic_model(y, x_cols, &space.fixed_mask, &space, config)?;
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
                        if rng.gen_bool(0.25) {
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
                    let ev = evaluate_logistic_model(y, x_cols, mask, &space, config)?;
                    let sc = ev.log_marg + ev.log_prior_raw;
                    score_cache.insert(mask.to_vec(), sc);
                    Ok(sc)
                };
                let mut cur_score = get_score(&current)?;
                let mut visits: HashMap<Vec<bool>, usize> = HashMap::new();

                for step in 0..(burnin + iters) {
                    let mut prop = current.clone();
                    let mut propose_move = true;
                    // Strictly reversible MC3 proposal kernel (exact Hastings ratio = 1.0 everywhere)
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
        pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let evals = pairs
            .par_iter()
            .map(|(mask, _)| evaluate_logistic_model(y, x_cols, mask, &space, config))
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

    Ok(BasLogisticResult {
        n,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regression::BasModelPrior;

    #[test]
    fn tcch_matches_60digit_mpmath_across_extreme_regimes() {
        let cases: &[(&str, usize, f64, f64, f64, f64, f64, f64, f64, f64, f64)] = &[
            ("cch_q0", 3, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 1.0, -1.38629436111989, 0.33333333333333),
            ("cch_q1e-8", 3, 1e-8, 1.0, 2.0, 0.0, 0.0, 1.0, 1.0, -1.38629436445322, 0.33333333361111),
            ("cch_q1e6", 3, 1e6, 1.0, 2.0, 0.0, 0.0, 1.0, 1.0, -26.93787393536860, 0.99999600000000),
            ("cch_k20_q10", 20, 10.0, 1.0, 2.0, 0.0, 0.0, 1.0, 1.0, -7.51066431928862, 0.13131071787027),
            ("cch_neg_s", 3, 2.0, 1.0, 2.0, -20.0, 0.0, 1.0, 1.0, -1.07138482607863, 0.09723957645821),
            ("cch_big_s", 3, 1e5, 1.0, 2.0, 5000.0, 0.0, 1.0, 1.0, -18.39747883465598, 0.99996190476190),
            ("cch_b02_q1e5", 3, 1e5, 0.2, 0.2, 0.0, 0.0, 1.0, 1.0, -20.40556970078277, 0.99996799942396),
            ("robust_q1e6", 3, 1e6, 1.0, 2.0, 0.0, 0.0, 25000.25, 1.0, -21.87455342676090, 0.99999600000165),
            ("bp_q0_n1e5", 3, 0.0, 0.5, 99995.5, 0.0, 0.0, 1.0, 1.0, -17.60203857138396, 0.99996499965000),
            ("bp_q1e-8", 3, 1e-8, 0.5, 99995.5, 0.0, 0.0, 1.0, 1.0, -17.60203857138414, 0.99996499965000),
            ("bp_q1e6", 3, 1e6, 0.5, 99995.5, 0.0, 0.0, 1.0, 1.0, -21.79841098183984, 0.99999681816446),
            ("intr_q0", 3, 0.0, 1.0, 1.0, 0.0, 1.0, 25001.0, 100000.0 / 100004.0, -16.04704246826801, 0.99996800120681),
            ("intr_q1e-8", 3, 1e-8, 1.0, 1.0, 0.0, 1.0, 25001.0, 100000.0 / 100004.0, -16.04704246826817, 0.99996800120681),
            ("intr_q1e6", 3, 1e6, 1.0, 1.0, 0.0, 1.0, 25001.0, 100000.0 / 100004.0, -22.27083855676591, 0.99999587628143),
        ];
        for &(name, k, q, alpha, beta, s, r, v, theta, exp_lbf, exp_sh) in cases {
            let (lbf, sh) = tcch_log_bf_and_shrinkage(k, q, alpha, beta, s, r, v, theta)
                .unwrap_or_else(|e| panic!("{name} failed: {e}"));
            assert!(
                (lbf - exp_lbf).abs() < 1e-10 * (1.0 + exp_lbf.abs()),
                "{name} log_bf mismatch: got {lbf}, expected {exp_lbf}"
            );
            assert!(
                (sh - exp_sh).abs() < 1e-10,
                "{name} shrinkage mismatch: got {sh}, expected {exp_sh}"
            );
        }
    }

    #[test]
    fn finding_e_large_n_logistic_all_priors_no_neg_inf_reversal() {
        let priors = [
            BasLogisticPrior::Cch { alpha: 1.0, beta: 2.0, s: 0.0 },
            BasLogisticPrior::Robust,
            BasLogisticPrior::Intrinsic,
            BasLogisticPrior::BetaPrime,
            BasLogisticPrior::GPrior { g: 0.0 },
            BasLogisticPrior::EbLocal,
            BasLogisticPrior::Bic,
            BasLogisticPrior::Aic,
        ];
        for &n in &[10_000usize, 50_000, 100_000] {
            let half = n / 2;
            let mut g = vec![0.0; n];
            let mut y = vec![0.0; n];
            let mut x1 = vec![0.0; n];
            let mut x2 = vec![0.0; n];
            let n0_pos = half / 5;
            let n1_pos = (n - half) * 4 / 5;
            for i in 0..n {
                if i < half {
                    g[i] = 0.0;
                    y[i] = if i < n0_pos { 1.0 } else { 0.0 };
                } else {
                    g[i] = 1.0;
                    y[i] = if (i - half) < n1_pos { 1.0 } else { 0.0 };
                }
                // Deterministic zero-correlation nuisance covariates
                let fi = i as f64;
                x1[i] = (fi * 0.73).sin();
                x2[i] = (fi * 1.37).cos();
            }
            let x_cols = vec![g, x1, x2];
            let names = vec!["g".to_string(), "x1".to_string(), "x2".to_string()];

            for &prior in &priors {
                let cfg = BasLogisticConfig {
                    prior,
                    model_prior: BasModelPrior::Uniform,
                    ..Default::default()
                };
                let res = bas_glm_logistic(&y, &x_cols, &names, &cfg)
                    .unwrap_or_else(|e| panic!("n={n}, prior={prior:?} failed: {e}"));
                let null_m = res.models.iter().find(|m| m.predictors.is_empty()).unwrap();
                let full_m = res.models.iter().find(|m| m.predictors.len() == 3).unwrap();
                let log_bf10 = full_m.log_marg - null_m.log_marg;
                assert!(
                    log_bf10.is_finite() && log_bf10 > (n as f64) * 0.18,
                    "n={n}, prior={prior:?}: expected huge positive log_bf10, got {log_bf10}"
                );
                assert!(
                    full_m.shrinkage > 0.99 && full_m.shrinkage <= 1.0,
                    "n={n}, prior={prior:?}: unexpected shrinkage {}",
                    full_m.shrinkage
                );
            }
        }
    }
}
