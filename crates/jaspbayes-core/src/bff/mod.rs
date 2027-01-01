//! Exact log-space Bayes Factor Functions (BFF) math kernel.
//!
//! Implements the non-local normal-moment and Gamma prior Bayes Factor Functions from:
//! - Johnson, V. E., Pramanik, S., & Shudde, R. (2023). *Bayes factor functions for reporting
//!   outcomes of hypothesis tests.* PNAS, 120(8), e2217331120.
//! - Datta, S., Guha, R., Shudde, R., & Johnson, V. E. (2025). *Bayes factors functions based
//!   on test statistics and non-local moment prior densities.* Statistics & Probability Letters,
//!   219, 110330.
//!
//! Every kernel operates strictly in log space using cancellation-free transformations and
//! reuses [`crate::math::quad`] and [`crate::math::special`] primitives.

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, LN_2, PI};

use rayon::prelude::*;
use statrs::function::gamma::ln_gamma;

use crate::error::{BfError, Result};
use crate::math::quad::{quad_finite, quad_log_finite, quad_log_inf};
use crate::math::special::{log1p_minus_x, stirling_corr, LN_SQRT_2PI};
use crate::ttest::Alternative;

/// Threshold above which `bff_z_grid` / `bff_t_grid` / `bff_f_grid` / `bff_chi2_grid`
/// dispatch across Rayon worker threads (smaller grids such as the standard 300-point
/// sequence finish faster serially without pool wakeup overhead).
const RAYON_GRID_THRESHOLD: usize = 1024;

#[inline]
fn is_pos_int(x: f64) -> bool {
    x >= 1.0 && (x - x.round()).abs() <= 1e-12
}

#[inline]
fn validate_tau2(tau2: f64) -> Result<()> {
    if !tau2.is_finite() || tau2 <= 0.0 {
        return Err(BfError::InvalidInput(
            "tau2 must be finite and strictly positive.".to_string(),
        ));
    }
    Ok(())
}

#[inline]
fn validate_r(r: f64) -> Result<()> {
    if !r.is_finite() || r < 0.0 {
        return Err(BfError::InvalidInput(
            "Prior dispersion r must be finite and non-negative.".to_string(),
        ));
    }
    Ok(())
}

#[inline]
fn validate_df(df: f64, name: &str) -> Result<()> {
    if !df.is_finite() || df <= 0.0 {
        return Err(BfError::InvalidInput(format!(
            "{name} must be finite and strictly positive."
        )));
    }
    Ok(())
}

/// Cancellation-free `ln Gamma(v + delta) - ln Gamma(v)` for `v > 0`, `delta >= 0`.
#[inline]
fn log_gamma_diff(v: f64, delta: f64) -> f64 {
    if delta == 0.0 {
        return 0.0;
    }
    if v >= 20.0 {
        let ratio = delta / v;
        delta * v.ln()
            + v * log1p_minus_x(ratio)
            + (delta - 0.5) * ratio.ln_1p()
            + stirling_corr(v + delta)
            - stirling_corr(v)
    } else {
        ln_gamma(v + delta) - ln_gamma(v)
    }
}

/// Cancellation-free `ln(exp(-w) * 1F1(b + r; b; w))` for `b > 0`, `r >= 0`, `w >= 0`.
///
/// Branches:
/// - `w == 0` or `r == 0`: exact `0.0`.
/// - `r == 1`: exact `ln(1 + w / b)`.
/// - Integer `r >= 2`: Kummer finite strictly positive polynomial
///   `ln sum_{j=0}^r C(r, j) * w^j / (b)_j` (zero heap allocation).
/// - Fractional `r > 0` with large `w` (`w > 60` and `r*(b+r-1) < 0.25*w`):
///   Kummer large-`w` asymptotic series (accepted only when reaching `1e-15` relative
///   term size cleanly within 40 terms).
/// - General fractional `r > 0`: strictly positive power series summed outward from
///   the exact quadratic peak index `j0`, stabilized via Stirling's correction so
///   `Peak - w` never cancels.
fn log_hyp1f1_minus_w(b: f64, r: f64, w: f64) -> f64 {
    if w == 0.0 || r == 0.0 {
        return 0.0;
    }
    if (r - 1.0).abs() <= 1e-12 {
        return (w / b).ln_1p();
    }

    // Exact Kummer finite polynomial for integer r >= 2 (zero cancellation, zero alloc).
    if is_pos_int(r) {
        let ri = r.round() as usize;
        let log_w = w.ln();
        let mut max_lt = 0.0_f64;
        let mut cur = 0.0_f64;
        for j in 1..=ri {
            let jf = j as f64;
            let factor = (ri - (j - 1)) as f64 / (jf * (b + jf - 1.0));
            cur += factor.ln() + log_w;
            if cur > max_lt {
                max_lt = cur;
            }
        }
        let mut total = (-max_lt).exp();
        cur = 0.0;
        for j in 1..=ri {
            let jf = j as f64;
            let factor = (ri - (j - 1)) as f64 / (jf * (b + jf - 1.0));
            cur += factor.ln() + log_w;
            let diff = cur - max_lt;
            if diff > -740.0 {
                total += diff.exp();
            }
        }
        return max_lt + total.ln();
    }

    let a = b + r;

    // Large-w Kummer asymptotic expansion (DLMF 13.7.2):
    //   exp(-w) * 1F1(b + r; b; w) ~ (Gamma(b)/Gamma(b+r)) * w^r * sum_n (-r)_n (1-b-r)_n / (n! w^n)
    // Subdominant exp(-w) term is < 1e-26 for w > 60.
    if w > 60.0 && r * (a - 1.0).abs() < 0.25 * w {
        let mut sum = 1.0_f64;
        let mut term = 1.0_f64;
        let mut prev_abs = f64::INFINITY;
        let mut ok = false;
        for n in 1..=40 {
            let nm1 = (n - 1) as f64;
            let nf = n as f64;
            term *= (nm1 - r) * (nm1 + 1.0 - a) / (nf * w);
            if !term.is_finite() {
                break;
            }
            let ta = term.abs();
            if n >= 4 && ta > prev_abs * 1.01 {
                break;
            }
            sum += term;
            if sum <= 0.5 || !sum.is_finite() {
                break;
            }
            if ta <= 1e-15 * sum {
                ok = true;
                break;
            }
            prev_abs = ta;
        }
        if ok {
            return r * w.ln() - log_gamma_diff(b, r) + sum.ln();
        }
    }

    // Strictly positive power series summed outward from exact quadratic peak index j0.
    // Peak satisfies j*(b + j) ≈ w*(a + j) <=> j^2 + (b - w)*j - w*a = 0.
    let c = b - w;
    let disc = c.hypot(2.0 * (w * a).sqrt());
    let j0_f = if w >= b {
        0.5 * (-c + disc)
    } else {
        (2.0 * w * a) / (c + disc)
    };
    let mut j0 = j0_f.round().max(0.0) as usize;
    let log_w = w.ln();

    // Polish j0 strictly to the local maximum of the series term ratio.
    while j0 > 0 {
        let jf = j0 as f64;
        let step_down = jf.ln() + (b + jf - 1.0).ln() - log_w - (a + jf - 1.0).ln();
        if step_down > 0.0 {
            j0 -= 1;
        } else {
            break;
        }
    }
    loop {
        let jf = j0 as f64;
        let step_up = (a + jf).ln() + log_w - (b + jf).ln() - (jf + 1.0).ln();
        if step_up > 0.0 {
            j0 += 1;
        } else {
            break;
        }
    }

    let j0f = j0 as f64;
    let gamma_part = log_gamma_diff(b + j0f, r) - log_gamma_diff(b, r);
    let pois_part = if j0 >= 10 {
        let u = (w - j0f) / j0f;
        let core = if u.abs() < 0.1 {
            log1p_minus_x(u)
        } else {
            (w / j0f).ln() + 1.0 - w / j0f
        };
        j0f * core - 0.5 * (2.0 * PI * j0f).ln() - stirling_corr(j0f)
    } else {
        j0f * log_w - ln_gamma(j0f + 1.0) - w
    };
    let peak_minus_w = gamma_part + pois_part;

    let mut total = 1.0_f64;
    const CUTOFF: f64 = -42.0;
    const MAX_STEPS: usize = 1_000_000;

    // Sum upward from j0.
    let mut diff = 0.0_f64;
    let mut j = j0;
    for _ in 0..MAX_STEPS {
        let jf = j as f64;
        diff += (a + jf).ln() + log_w - (b + jf).ln() - (jf + 1.0).ln();
        j += 1;
        if diff < CUTOFF {
            break;
        }
        total += diff.exp();
    }

    // Sum downward from j0.
    diff = 0.0;
    j = j0;
    for _ in 0..MAX_STEPS {
        if j == 0 {
            break;
        }
        let jf = j as f64;
        diff += jf.ln() + (b + jf - 1.0).ln() - log_w - (a + jf - 1.0).ln();
        j -= 1;
        if diff < CUTOFF {
            break;
        }
        total += diff.exp();
    }

    peak_minus_w + total.ln()
}

#[inline]
fn log_hyp1f1_b_plus_r(b: f64, r: f64, w: f64) -> f64 {
    if w == 0.0 {
        return 0.0;
    }
    if r == 0.0 {
        return w;
    }
    w + log_hyp1f1_minus_w(b, r, w)
}

/// Compute `ln( int_0^inf y^(2r) * phi(y - t0) dy )` stably for any `t0 in R`, `r >= 0`.
fn log_int_pos_half_normal_moment(t0: f64, r: f64) -> f64 {
    if r == 0.0 {
        return crate::math::special::log_ndtr(t0);
    }
    // Exact closed form for r == 1 when t0 >= -2 (zero cancellation; full 53-bit libm::erfc).
    if (r - 1.0).abs() <= 1e-12 && t0 >= -2.0 {
        let phi = (-0.5 * t0 * t0 - LN_SQRT_2PI).exp();
        let cdf = 0.5 * libm::erfc(-t0 * FRAC_1_SQRT_2);
        let val = (1.0 + t0 * t0) * cdf + t0 * phi;
        if val > 0.0 && val.is_finite() {
            return val.ln();
        }
    }

    // Unique positive mode of g(y) = 2r*ln(y) - 0.5*(y - t0)^2 - 0.5*ln(2*pi)
    // solves y^2 - t0*y - 2r = 0.
    let two_r = 2.0 * r;
    let disc = t0.hypot((8.0 * r).sqrt());
    let y_star = if t0 >= 0.0 {
        0.5 * (t0 + disc)
    } else {
        (4.0 * r) / (disc - t0)
    };
    let g_star = two_r * y_star.ln() - 0.5 * (y_star - t0).powi(2) - LN_SQRT_2PI;

    // Cancellation-free shift: g(y* + d) - g(y*) = -0.5*d^2 + 2r*(ln(1 + d/y*) - d/y*).
    let eval_diff = |d: f64| -> f64 {
        let u = d / y_star;
        if u <= -1.0 {
            return f64::NEG_INFINITY;
        }
        -0.5 * d * d + two_r * log1p_minus_x(u)
    };
    let integrand = |d: f64| -> f64 {
        let diff = eval_diff(d);
        if diff < -740.0 || !diff.is_finite() {
            0.0
        } else {
            diff.exp()
        }
    };

    let sigma_eff = 1.0 / (two_r / (y_star * y_star) + 1.0).sqrt();
    let mut step_l = 16.0 * sigma_eff;
    let mut d_lo = (-step_l).max(-y_star);
    for _ in 0..20 {
        if d_lo <= -y_star || eval_diff(d_lo) < -45.0 {
            break;
        }
        step_l *= 1.5;
        d_lo = (-step_l).max(-y_star);
    }
    let mut step_r = 16.0 * sigma_eff;
    let mut d_hi = step_r;
    for _ in 0..20 {
        if eval_diff(d_hi) < -45.0 {
            break;
        }
        step_r *= 1.5;
        d_hi = step_r;
    }

    let r_left = quad_finite(integrand, d_lo, 0.0, 0.0, 1e-12, 128);
    let r_right = quad_finite(integrand, 0.0, d_hi, 0.0, 1e-12, 128);
    let total = r_left.value + r_right.value;
    if total <= 0.0 || !total.is_finite() {
        f64::NEG_INFINITY
    } else {
        g_star + total.ln()
    }
}

/// Exact log Bayes factor `ln BF10` for a z-statistic under a normal-moment prior `J(tau2, r)`.
///
/// - Two-sided: `-(r + 1/2) * ln(1 + tau2) + ln 1F1(1/2 + r; 1/2; w)` with `w = a * z^2 / 2`.
/// - One-sided (`Greater` / `Less`): exact closed form at `r = 1` when `t0 >= -2`, and
///   cancellation-free mode-centered adaptive G7-K15 quadrature of `int_0^inf y^(2r) phi(y - t0) dy`
///   for general `r >= 0` and deep opposing tails.
// @method: bff-z-logbf10
pub fn bff_z_logbf10(z_stat: f64, tau2: f64, r: f64, alternative: Alternative) -> Result<f64> {
    if !z_stat.is_finite() {
        return Err(BfError::InvalidInput("z_stat must be finite.".to_string()));
    }
    validate_tau2(tau2)?;
    validate_r(r)?;

    let a = tau2 / (1.0 + tau2);
    if matches!(alternative, Alternative::TwoSided) {
        let w = 0.5 * a * z_stat * z_stat;
        return Ok(-(r + 0.5) * tau2.ln_1p() + log_hyp1f1_b_plus_r(0.5, r, w));
    }

    let z_dir = match alternative {
        Alternative::Greater => z_stat,
        Alternative::Less => -z_stat,
        Alternative::TwoSided => unreachable!(),
    };
    let t0 = a.sqrt() * z_dir;
    let log_int = log_int_pos_half_normal_moment(t0, r);
    let log_const =
        (1.0 - r) * LN_2 + 0.5 * PI.ln() - (r + 0.5) * tau2.ln_1p() - ln_gamma(r + 0.5);
    Ok(log_const + 0.5 * t0 * t0 + log_int)
}

/// Exact log Bayes factor `ln BF10` for a chi-squared statistic `chi2(df)` under a
/// non-local Gamma prior `Gamma(df/2 + r, rate = 1 / (2*tau2))`.
// @method: bff-chi2-logbf10
pub fn bff_chi2_logbf10(chi2_stat: f64, df: f64, tau2: f64, r: f64) -> Result<f64> {
    if !chi2_stat.is_finite() || chi2_stat < 0.0 {
        return Err(BfError::InvalidInput(
            "chi2_stat must be finite and non-negative.".to_string(),
        ));
    }
    validate_df(df, "df")?;
    validate_tau2(tau2)?;
    validate_r(r)?;

    let a = tau2 / (1.0 + tau2);
    let w = 0.5 * a * chi2_stat;
    Ok(-(0.5 * df + r) * tau2.ln_1p() + log_hyp1f1_b_plus_r(0.5 * df, r, w))
}

/// Exact log Bayes factor `ln BF10` for an `F(df1, df2)` statistic under a non-local
/// Gamma prior `Gamma(df1/2 + r, rate = 1 / (2*tau2))`.
///
/// Branches:
/// - `f == 0`: exact `-(df1/2 + r) * ln(1 + tau2)`.
/// - `r == 0`: exact `-(df1/2) * ln(1 + tau2) - ((df1 + df2)/2) * ln(1 - q)`.
/// - `r == 1`: exact closed form with `ln(1 + (df2 / df1) * q)`.
/// - Terminating Euler polynomial when `(r in Z>=1 and r <= df2/2)` or
///   `(df2/2 in Z>=1 and df2/2 <= r)`: strictly positive finite sum.
/// - General fractional `r` (or odd `df2` with `r > df2/2`): exact cancellation-free
///   `chi2(df1 + df2)` mixture shifted to `delta = ln(W * (1 - q) / (df1 + df2))`
///   using [`log_hyp1f1_minus_w`] and [`quad_log_inf`].
// @method: bff-f-logbf10
pub fn bff_f_logbf10(f_stat: f64, df1: f64, df2: f64, tau2: f64, r: f64) -> Result<f64> {
    if !f_stat.is_finite() || f_stat < 0.0 {
        return Err(BfError::InvalidInput(
            "f_stat must be finite and non-negative.".to_string(),
        ));
    }
    validate_df(df1, "df1")?;
    validate_df(df2, "df2")?;
    validate_tau2(tau2)?;
    validate_r(r)?;

    let k = df1;
    let m = df2;
    if f_stat == 0.0 {
        return Ok(-(0.5 * k + r) * tau2.ln_1p());
    }

    // Cancellation-free x = k*f/(k*f + m), q = a*x, 1 - q = (m*(1+tau2) + k*f)/((1+tau2)*(k*f + m)).
    let kf = k * f_stat;
    let (x, one_minus_q) = if kf.is_finite() && kf < 1e150 && tau2 < 1e150 {
        let denom_x = kf + m;
        let one_p_t2 = 1.0 + tau2;
        (kf / denom_x, (m * one_p_t2 + kf) / (one_p_t2 * denom_x))
    } else {
        let r_mkf = m / kf;
        let inv_t2 = 1.0 / tau2;
        let x_val = 1.0 / (1.0 + r_mkf);
        let omq = (r_mkf * (1.0 + inv_t2) + inv_t2) / ((1.0 + inv_t2) * (1.0 + r_mkf));
        (x_val, omq)
    };
    let a = tau2 / (1.0 + tau2);
    let q = a * x;
    let log_one_minus_q = one_minus_q.ln();
    let log_one_plus_t2 = tau2.ln_1p();

    if r == 0.0 {
        return Ok(-0.5 * k * log_one_plus_t2 - 0.5 * (k + m) * log_one_minus_q);
    }

    if (r - 1.0).abs() <= 1e-12 {
        return Ok(
            -(0.5 * k + 1.0) * log_one_plus_t2 - (0.5 * (k + m) + 1.0) * log_one_minus_q
                + ((m / k) * q).ln_1p(),
        );
    }

    // Strictly positive finite Euler polynomial 2F1(-m/2, -r; k/2; q) whenever either
    // r is a positive integer <= m/2 OR m/2 is a positive integer <= r.
    let half_m = 0.5 * m;
    let half_k = 0.5 * k;
    let poly_terms = if is_pos_int(r) && r <= half_m + 1e-12 {
        Some(r.round() as usize)
    } else if is_pos_int(half_m) && half_m <= r + 1e-12 {
        Some(half_m.round() as usize)
    } else {
        None
    };
    if let Some(n_terms) = poly_terms {
        let log_q = q.ln();
        let mut max_lt = 0.0_f64;
        let mut cur = 0.0_f64;
        for j in 1..=n_terms {
            let jf = j as f64;
            let num = (half_m - (jf - 1.0)) * (r - (jf - 1.0));
            if num <= 0.0 {
                break;
            }
            cur += (num / ((half_k + (jf - 1.0)) * jf)).ln() + log_q;
            if cur > max_lt {
                max_lt = cur;
            }
        }
        let mut total = (-max_lt).exp();
        cur = 0.0;
        for j in 1..=n_terms {
            let jf = j as f64;
            let num = (half_m - (jf - 1.0)) * (r - (jf - 1.0));
            if num <= 0.0 {
                break;
            }
            cur += (num / ((half_k + (jf - 1.0)) * jf)).ln() + log_q;
            let diff = cur - max_lt;
            if diff > -740.0 {
                total += diff.exp();
            }
        }
        return Ok(
            -(half_k + r) * log_one_plus_t2 - (half_k + half_m + r) * log_one_minus_q
                + max_lt
                + total.ln(),
        );
    }

    // Fast exact strictly positive 2F1((k+m)/2, k/2+r; k/2; q) series for moderate q <= 0.5
    // (zero cancellation; converges in ~10-40 multiplies for typical ANOVA/F grids).
    if q <= 0.5 {
        let a1 = half_k + half_m;
        let a2 = half_k + r;
        let peak_est = ((half_m + r) * q / (1.0 - q)).max(0.0);
        let mut s = 1.0_f64;
        let mut term = 1.0_f64;
        let mut converged = false;
        for j in 1..=256 {
            let jm1 = (j - 1) as f64;
            term *= (a1 + jm1) * (a2 + jm1) * q / ((half_k + jm1) * (j as f64));
            if !term.is_finite() || term > 1e150 {
                break;
            }
            s += term;
            if !s.is_finite() || s > 1e150 {
                break;
            }
            if (j as f64) > peak_est && term <= 1e-16 * s {
                converged = true;
                break;
            }
        }
        if converged && s > 0.0 && s.is_finite() {
            return Ok(-(half_k + r) * log_one_plus_t2 + s.ln());
        }
    }

    // General fractional r (or odd df2 with r > df2/2, or large q > 0.5):
    // Exact chi2(k + m) mixture shifted by W = (2*d / (1 - q)) * exp(delta), d = (k + m)/2.
    // Combines -0.5*W + 0.5*q*W analytically into -d*(1 - q)*exp(delta)/ (1 - q) = -d*exp(delta)
    // leaving ZERO cancellation as q -> 1.
    let d = half_k + half_m;
    let ratio_q = q / one_minus_q;
    let log_pref = -(half_k + r) * log_one_plus_t2 - d * log_one_minus_q + 0.5 * d.ln()
        - LN_SQRT_2PI
        - stirling_corr(d);

    let log_integrand = |delta: f64| -> f64 {
        if delta < -700.0 || delta > 700.0 {
            return f64::NEG_INFINITY;
        }
        let g_term = if delta.abs() < 0.01 {
            let d2 = delta * delta;
            -d2 * (0.5
                + delta
                    * (1.0 / 6.0
                        + delta * (1.0 / 24.0 + delta * (1.0 / 120.0 + delta / 720.0))))
        } else {
            delta - delta.exp_m1()
        };
        let w = d * ratio_q * delta.exp();
        if !w.is_finite() {
            return f64::NEG_INFINITY;
        }
        d * g_term + log_hyp1f1_minus_w(half_k, r, w)
    };

    let delta_guess = (r / (d + 1.0)).ln_1p();
    let scale = (1.0 / (d + r)).sqrt().clamp(1e-5, 1.5);
    let (log_int, _) = quad_log_inf(log_integrand, delta_guess, scale, 1e-11, 200);
    if !log_int.is_finite() {
        return Ok(f64::NEG_INFINITY);
    }
    Ok(log_pref + log_int)
}

/// Exact log Bayes factor `ln BF10` for a `t(df)` statistic under a normal-moment prior
/// `J(tau2, r)`.
///
/// - Two-sided: delegates identically to [`bff_f_logbf10`]`(t^2, 1, df, tau2, r)`.
/// - Large `df > 1e7`: delegates asymptotically to [`bff_z_logbf10`].
/// - One-sided (`Greater` / `Less`): exact polar/ray substitution (`lambda = rho * s`,
///   integrating out `s > 0` analytically) collapsing the 2D integral to the single
///   elementary 1D integral
///   `2 * (1 + tau2)^(-(r+1/2)) * Gamma(df/2 + r + 1) / (Gamma(r + 1/2) Gamma((df+1)/2))`
///   `* int_0^inf u^(2r) (1 - 2*kappa*u + u^2)^(-(df/2 + r + 1)) du`,
///   where `kappa = (t_dir / sqrt(df + t^2)) * sqrt(tau2 / (1 + tau2)) in (-1, 1)`.
///   Evaluated in mode-centered `v = ln(u)` coordinates for `kappa <= 0.5` and via the
///   bounded trigonometric substitution `sinh(v/2) = sqrt(c) * tan(theta)` on `(-pi/2, pi/2)`
///   when `kappa > 0.5` so even razor-sharp peaks as `kappa -> 1` resolve to ~14 digits.
// @method: bff-t-logbf10
pub fn bff_t_logbf10(
    t_stat: f64,
    df: f64,
    tau2: f64,
    r: f64,
    alternative: Alternative,
) -> Result<f64> {
    if !t_stat.is_finite() {
        return Err(BfError::InvalidInput("t_stat must be finite.".to_string()));
    }
    validate_df(df, "df")?;
    validate_tau2(tau2)?;
    validate_r(r)?;

    if matches!(alternative, Alternative::TwoSided) {
        return bff_f_logbf10(t_stat * t_stat, 1.0, df, tau2, r);
    }
    if df > 1e7 {
        return bff_z_logbf10(t_stat, tau2, r, alternative);
    }

    let nu = df;
    let t2 = t_stat * t_stat;
    let t_dir = match alternative {
        Alternative::Greater => t_stat,
        Alternative::Less => -t_stat,
        Alternative::TwoSided => unreachable!(),
    };
    let a = tau2 / (1.0 + tau2);
    let kappa = (t_dir / (nu + t2).sqrt()) * a.sqrt();

    // Cancellation-free 1 - kappa^2 = (nu*(1 + tau2) + t^2) / ((1 + tau2)*(nu + t^2)).
    let one_m_k2 = if t2 < 1e150 && tau2 < 1e150 {
        let one_p_t2 = 1.0 + tau2;
        (nu * one_p_t2 + t2) / (one_p_t2 * (nu + t2))
    } else {
        let inv_t2 = 1.0 / tau2;
        let inv_t2_stat = 1.0 / t2;
        (nu * inv_t2_stat * (1.0 + inv_t2) + inv_t2) / ((1.0 + inv_t2) * (1.0 + nu * inv_t2_stat))
    };
    let one_m_k = if kappa >= 0.0 {
        one_m_k2 / (1.0 + kappa)
    } else {
        1.0 - kappa
    };
    let c = (0.5 * one_m_k).max(1e-300);
    let p = 0.5 * nu + r + 1.0;

    // Cancellation-free Gamma(nu/2 + r + 1) / (Gamma(r + 1/2) * Gamma((nu + 1)/2)).
    let log_gamma_term = log_gamma_diff(0.5 * (nu + 1.0), r + 0.5) - ln_gamma(r + 0.5);

    // Exact analytical mode u* > 0 of h(v) = (2r+1)v - p*ln(1 - 2*kappa*e^v + e^{2v}):
    //   (nu + 1) u^2 - kappa*(nu - 2r) u - (2r + 1) = 0.
    let coeff_a = nu + 1.0;
    let coeff_b = kappa * (nu - 2.0 * r);
    let coeff_c = 2.0 * r + 1.0;
    let disc = coeff_b.hypot(2.0 * (coeff_a * coeff_c).sqrt());
    let u_star = if coeff_b >= 0.0 {
        (coeff_b + disc) / (2.0 * coeff_a)
    } else {
        (2.0 * coeff_c) / (disc - coeff_b)
    };
    let v_star = if kappa > 0.9 {
        let du = (2.0 * (kappa - 1.0) * (nu - 2.0 * r)) / ((2.0 * coeff_a - coeff_b) + disc);
        du.ln_1p()
    } else {
        u_star.ln()
    };

    if kappa <= 0.5 {
        // Smooth, strictly unimodal bell curve in v = ln(u); reuse quad_log_inf directly.
        let sinh_half_v = (0.5 * v_star).sinh();
        let s_star_sq = sinh_half_v * sinh_half_v;
        let denom_star = c + s_star_sq;
        let neg_h2 = 0.5 * p * (c - kappa * s_star_sq) / (denom_star * denom_star);
        let sigma_v = if neg_h2 > 0.0 && neg_h2.is_finite() {
            (1.0 / neg_h2.sqrt()).clamp(1e-8, 4.0)
        } else {
            (1.0 / p.sqrt()).clamp(1e-8, 4.0)
        };

        let log_const = LN_2 - (r + 0.5) * tau2.ln_1p() + log_gamma_term - p * (4.0_f64.ln());
        let h_star = (r - 0.5 * nu) * v_star - p * denom_star.ln();

        let log_integrand = |d: f64| -> f64 {
            let v = v_star + d;
            if v.abs() < 300.0 && d.abs() < 300.0 {
                let ratio = (v_star + 0.5 * d).sinh() * (0.5 * d).sinh() / denom_star;
                if ratio > -1.0 && ratio.is_finite() {
                    return (r - 0.5 * nu) * d - p * ratio.ln_1p();
                }
            }
            // Extreme tail asymptotics (zero overflow):
            //   1 - 2*kappa*e^v + e^{2v} ~ e^{2v} (v >> 0) or ~ 1 (v << 0).
            let h_v = if v > 0.0 {
                -(nu + 1.0) * v - p * (-4.0_f64.ln())
            } else {
                (2.0 * r + 1.0) * v - p * (-4.0_f64.ln())
            };
            h_v - h_star
        };

        let (log_int, _) = quad_log_inf(log_integrand, 0.0, sigma_v, 1e-11, 200);
        if !log_int.is_finite() {
            return Ok(f64::NEG_INFINITY);
        }
        return Ok(log_const + h_star + log_int);
    }

    // kappa > 0.5: bounded substitution sinh(v/2) = sqrt(c) * tan(theta), theta in (-pi/2, pi/2).
    // Converts arbitrarily razor-sharp peaks as kappa -> 1 into smooth bell curves on (-pi/2, pi/2).
    let sqrt_c = c.sqrt();
    let th_star = ((0.5 * v_star).sinh() / sqrt_c).atan();
    let s_th = th_star.sin();
    let co_th = th_star.cos();
    let d_th = (co_th * co_th + c * s_th * s_th).sqrt();
    let sinh_half_v = (0.5 * v_star).sinh();
    let s_star_sq = sinh_half_v * sinh_half_v;
    let denom_star = c + s_star_sq;
    let neg_h2 = 0.5 * p * (c - kappa * s_star_sq) / (denom_star * denom_star);
    let sigma_v = if neg_h2 > 0.0 && neg_h2.is_finite() {
        1.0 / neg_h2.sqrt()
    } else {
        1.0 / p.sqrt()
    };
    let sigma_th = (sigma_v * co_th * d_th / (2.0 * sqrt_c)).clamp(1e-8, 0.5);

    let log_const = (1.5 - p) * LN_2 - (r + 0.5) * tau2.ln_1p() + log_gamma_term
        + (0.5 - p) * one_m_k.ln();

    let log_g = |theta: f64| -> f64 {
        if theta <= -FRAC_PI_2 || theta >= FRAC_PI_2 {
            return f64::NEG_INFINITY;
        }
        let s = theta.sin();
        let co = theta.cos();
        if co <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let d_val = if theta.abs() < 0.7 {
            (1.0 - (1.0 - c) * s * s).max(c).sqrt()
        } else {
            (co * co + c * s * s).max(c).sqrt()
        };
        let ln_co = if theta.abs() < 0.7 {
            0.5 * (-s * s).ln_1p()
        } else {
            co.ln()
        };
        if theta >= 0.0 {
            let ln_r_plus = if theta < 0.7 {
                let d_m1 = -(1.0 - c) * s * s / (1.0 + d_val);
                (d_m1 + sqrt_c * s).ln_1p()
            } else {
                (d_val + sqrt_c * s).ln()
            };
            (2.0 * r - nu) * ln_r_plus + (2.0 * nu + 1.0) * ln_co - d_val.ln()
        } else {
            let ln_r_minus = if theta > -0.7 {
                let d_m1 = -(1.0 - c) * s * s / (1.0 + d_val);
                (d_m1 - sqrt_c * s).ln_1p()
            } else {
                (d_val - sqrt_c * s).ln()
            };
            (nu - 2.0 * r) * ln_r_minus + (4.0 * r + 1.0) * ln_co - d_val.ln()
        }
    };

    let (log_int, _) = quad_log_finite(
        log_g,
        -FRAC_PI_2,
        FRAC_PI_2,
        &[(th_star, sigma_th)],
        1e-11,
        256,
    );
    if !log_int.is_finite() {
        return Ok(f64::NEG_INFINITY);
    }
    Ok(log_const + log_int)
}

/// Batch evaluation of [`bff_z_logbf10`] over a slice of `tau2` values.
/// Uses Rayon when `tau2.len() >= 1024`; evaluates serially otherwise to avoid pool overhead.
// @method: bff-grid-eval
pub fn bff_z_grid(
    z_stat: f64,
    tau2: &[f64],
    r: f64,
    alternative: Alternative,
) -> Result<Vec<f64>> {
    if !z_stat.is_finite() {
        return Err(BfError::InvalidInput("z_stat must be finite.".to_string()));
    }
    validate_r(r)?;
    for &t2 in tau2 {
        validate_tau2(t2)?;
    }
    if tau2.len() >= RAYON_GRID_THRESHOLD {
        tau2.par_iter()
            .map(|&t2| bff_z_logbf10(z_stat, t2, r, alternative))
            .collect()
    } else {
        tau2.iter()
            .map(|&t2| bff_z_logbf10(z_stat, t2, r, alternative))
            .collect()
    }
}

/// Batch evaluation of [`bff_t_logbf10`] over a slice of `tau2` values.
pub fn bff_t_grid(
    t_stat: f64,
    df: f64,
    tau2: &[f64],
    r: f64,
    alternative: Alternative,
) -> Result<Vec<f64>> {
    if !t_stat.is_finite() {
        return Err(BfError::InvalidInput("t_stat must be finite.".to_string()));
    }
    validate_df(df, "df")?;
    validate_r(r)?;
    for &t2 in tau2 {
        validate_tau2(t2)?;
    }
    if tau2.len() >= RAYON_GRID_THRESHOLD {
        tau2.par_iter()
            .map(|&t2| bff_t_logbf10(t_stat, df, t2, r, alternative))
            .collect()
    } else {
        tau2.iter()
            .map(|&t2| bff_t_logbf10(t_stat, df, t2, r, alternative))
            .collect()
    }
}

/// Batch evaluation of [`bff_f_logbf10`] over a slice of `tau2` values.
pub fn bff_f_grid(f_stat: f64, df1: f64, df2: f64, tau2: &[f64], r: f64) -> Result<Vec<f64>> {
    if !f_stat.is_finite() || f_stat < 0.0 {
        return Err(BfError::InvalidInput(
            "f_stat must be finite and non-negative.".to_string(),
        ));
    }
    validate_df(df1, "df1")?;
    validate_df(df2, "df2")?;
    validate_r(r)?;
    for &t2 in tau2 {
        validate_tau2(t2)?;
    }
    if tau2.len() >= RAYON_GRID_THRESHOLD {
        tau2.par_iter()
            .map(|&t2| bff_f_logbf10(f_stat, df1, df2, t2, r))
            .collect()
    } else {
        tau2.iter()
            .map(|&t2| bff_f_logbf10(f_stat, df1, df2, t2, r))
            .collect()
    }
}

/// Batch evaluation of [`bff_chi2_logbf10`] over a slice of `tau2` values.
pub fn bff_chi2_grid(chi2_stat: f64, df: f64, tau2: &[f64], r: f64) -> Result<Vec<f64>> {
    if !chi2_stat.is_finite() || chi2_stat < 0.0 {
        return Err(BfError::InvalidInput(
            "chi2_stat must be finite and non-negative.".to_string(),
        ));
    }
    validate_df(df, "df")?;
    validate_r(r)?;
    for &t2 in tau2 {
        validate_tau2(t2)?;
    }
    if tau2.len() >= RAYON_GRID_THRESHOLD {
        tau2.par_iter()
            .map(|&t2| bff_chi2_logbf10(chi2_stat, df, t2, r))
            .collect()
    } else {
        tau2.iter()
            .map(|&t2| bff_chi2_logbf10(chi2_stat, df, t2, r))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f64, b: f64, tol: f64, label: &str) {
        assert!(
            (a - b).abs() <= tol,
            "{label}: got {a:.15}, expected {b:.15}, diff = {:.3e} > tol = {tol:.3e}",
            (a - b).abs()
        );
    }

    #[test]
    fn z_matches_chi2_and_symmetry() {
        for &r in &[0.0, 1.0, 1.5, 2.0, 3.25] {
            let tau2 = 1.7;
            let z = 2.4;
            let lz2 = bff_z_logbf10(z, tau2, r, Alternative::TwoSided).unwrap();
            let lc = bff_chi2_logbf10(z * z, 1.0, tau2, r).unwrap();
            approx(lz2, lc, 1e-13, "z^2 == chi2_1");

            let lg = bff_z_logbf10(z, tau2, r, Alternative::Greater).unwrap();
            let ll = bff_z_logbf10(z, tau2, r, Alternative::Less).unwrap();
            let l_neg = bff_z_logbf10(-z, tau2, r, Alternative::Less).unwrap();
            approx(lg, l_neg, 1e-13, "z symmetry");

            let avg = (0.5 * (lg.exp() + ll.exp())).ln();
            approx(avg, lz2, 1e-12, "z average one-sided == two-sided");
        }
    }

    #[test]
    fn t_matches_f_symmetry_and_zero() {
        for &r in &[1.0, 1.5, 2.0, 2.5, 3.5] {
            let tau2 = 1.4;
            let t = 2.3;
            let nu = 17.0;
            let lt2 = bff_t_logbf10(t, nu, tau2, r, Alternative::TwoSided).unwrap();
            let lf = bff_f_logbf10(t * t, 1.0, nu, tau2, r).unwrap();
            approx(lt2, lf, 1e-12, "t^2 == F(1, nu)");

            let lg = bff_t_logbf10(t, nu, tau2, r, Alternative::Greater).unwrap();
            let ll = bff_t_logbf10(t, nu, tau2, r, Alternative::Less).unwrap();
            let l_neg = bff_t_logbf10(-t, nu, tau2, r, Alternative::Less).unwrap();
            approx(lg, l_neg, 1e-12, "t symmetry");

            let avg = (0.5 * (lg.exp() + ll.exp())).ln();
            approx(avg, lt2, 1e-11, "t average one-sided == two-sided");

            // At t = 0: BF10 = (1 + tau2)^(-(r + 0.5)) for both one- and two-sided.
            let exp0 = -(r + 0.5) * tau2.ln_1p();
            approx(
                bff_t_logbf10(0.0, nu, tau2, r, Alternative::Greater).unwrap(),
                exp0,
                1e-12,
                "t=0 one-sided",
            );
            approx(
                bff_t_logbf10(0.0, nu, tau2, r, Alternative::TwoSided).unwrap(),
                exp0,
                1e-13,
                "t=0 two-sided",
            );
        }
    }

    #[test]
    fn t_reference_values_and_extreme_kappa() {
        // Cross-checked against independent 40-digit mpmath polar integration.
        approx(
            bff_t_logbf10(2.8, 29.0, 0.8, 1.5, Alternative::Greater).unwrap(),
            2.935437378301,
            1e-11,
            "t=2.8, df=29, r=1.5, greater",
        );
        approx(
            bff_t_logbf10(-2.4, 41.0, 1.2, 2.5, Alternative::Less).unwrap(),
            2.508165117631,
            1e-11,
            "t=-2.4, df=41, r=2.5, less",
        );
        approx(
            bff_t_logbf10(-2.4, 41.0, 1.2, 2.5, Alternative::Greater).unwrap(),
            -5.649063629070,
            1e-11,
            "t=-2.4, df=41, r=2.5, greater",
        );
        approx(
            bff_t_logbf10(15.0, 1.0, 100.0, 1.5, Alternative::Greater).unwrap(),
            2.934657883801,
            1e-11,
            "t=15, df=1, tau2=100, r=1.5, greater",
        );
        approx(
            bff_t_logbf10(-15.0, 1.0, 100.0, 1.5, Alternative::Greater).unwrap(),
            -10.831473066509,
            1e-11,
            "t=-15, df=1, tau2=100, r=1.5, greater",
        );
        approx(
            bff_t_logbf10(2.5, 1000.0, 0.5, 3.0, Alternative::Greater).unwrap(),
            2.808283995398,
            1e-11,
            "t=2.5, df=1000, r=3, greater",
        );
        // Large-df limit matches z-test closely.
        approx(
            bff_t_logbf10(2.5, 1e6, 0.8, 1.5, Alternative::Greater).unwrap(),
            bff_z_logbf10(2.5, 0.8, 1.5, Alternative::Greater).unwrap(),
            1e-4,
            "t large df -> z",
        );
        // Very large df > 1e7 delegates to z-test identically.
        assert_eq!(
            bff_t_logbf10(2.5, 2e7, 0.8, 1.5, Alternative::Greater).unwrap(),
            bff_z_logbf10(2.5, 0.8, 1.5, Alternative::Greater).unwrap()
        );
    }

    #[test]
    fn f_chi2_limits_and_johnson_2023() {
        // Johnson (2005) scaled chi2 limit r = 0.
        approx(
            bff_chi2_logbf10(12.6462, 6.0, 1.1077, 0.0).unwrap().exp(),
            2.9633,
            2e-3,
            "Johnson 2005 r=0",
        );
        // Large df2 F -> chi2 limit.
        approx(
            bff_f_logbf10(12.65 / 6.0, 6.0, 1e6, 1.6, 2.5).unwrap(),
            bff_chi2_logbf10(12.65, 6.0, 1.6, 2.5).unwrap(),
            1e-4,
            "F large df2 -> chi2",
        );
        // Even df2 with r > df2/2 uses terminating polynomial and matches fractional neighbors.
        let l_r3 = bff_f_logbf10(2.5, 4.0, 4.0, 1.2, 3.0).unwrap();
        let l_r35 = bff_f_logbf10(2.5, 4.0, 4.0, 1.2, 3.5).unwrap();
        let l_r3001 = bff_f_logbf10(2.5, 4.0, 4.0, 1.2, 3.0001).unwrap();
        approx(l_r3, l_r3001, 5e-4, "F terminating poly continuity");
        assert!(l_r3.is_finite() && l_r35.is_finite());
        // Extreme F / q -> 1 remains finite and exact.
        let l_ext = bff_f_logbf10(80.0, 3.0, 116.0, 50.0, 2.5).unwrap();
        assert!(l_ext.is_finite() && l_ext > 50.0);
    }

    #[test]
    fn grid_matches_scalar_both_serial_and_rayon() {
        let small: Vec<f64> = (1..=300).map(|i| 0.01 * i as f64).collect();
        let large: Vec<f64> = (1..=1200).map(|i| 0.005 * i as f64).collect();
        for g in [small.as_slice(), large.as_slice()] {
            let zs = bff_z_grid(2.5, g, 1.5, Alternative::Greater).unwrap();
            let ts = bff_t_grid(2.5, 29.0, g, 1.5, Alternative::Greater).unwrap();
            let fs = bff_f_grid(0.5, 2.0, 47.0, g, 2.5).unwrap();
            let cs = bff_chi2_grid(6.25, 4.0, g, 2.5).unwrap();
            for &i in &[0usize, g.len() / 2, g.len() - 1] {
                approx(zs[i], bff_z_logbf10(2.5, g[i], 1.5, Alternative::Greater).unwrap(), 0.0, "z grid");
                approx(ts[i], bff_t_logbf10(2.5, 29.0, g[i], 1.5, Alternative::Greater).unwrap(), 0.0, "t grid");
                approx(fs[i], bff_f_logbf10(0.5, 2.0, 47.0, g[i], 2.5).unwrap(), 0.0, "f grid");
                approx(cs[i], bff_chi2_logbf10(6.25, 4.0, g[i], 2.5).unwrap(), 0.0, "chi2 grid");
            }
        }
    }

    #[test]
    fn validation_errors() {
        assert!(bff_z_logbf10(f64::NAN, 1.0, 1.0, Alternative::TwoSided).is_err());
        assert!(bff_z_logbf10(1.0, 0.0, 1.0, Alternative::TwoSided).is_err());
        assert!(bff_z_logbf10(1.0, 1.0, -0.5, Alternative::TwoSided).is_err());
        assert!(bff_chi2_logbf10(-1.0, 2.0, 1.0, 1.0).is_err());
        assert!(bff_f_logbf10(-0.1, 2.0, 10.0, 1.0, 1.0).is_err());
        assert!(bff_t_logbf10(1.0, 0.0, 1.0, 1.0, Alternative::TwoSided).is_err());
    }
}
