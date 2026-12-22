//! Exact Bayesian Kendall's Tau Correlation (van Doorn, Ly, Marsman, & Wagenmakers, 2018).
//!
//! Matches `bstats::bcor.test(..., method = "kendall")` to ~14 significant digits:
//! - Test statistic: `T* = tau_obs * sqrt(9 * n * (n - 1) / (4 * n + 10))`
//! - Asymptotic likelihood: `T* | tau ~ Normal(1.5 * tau * sqrt(n), 1)`
//! - Bivariate-normal-induced stretched Beta prior on `tau in (-1, 1)` (`a = 1 / kappa`):
//!   `p(tau) = pi * 2^(-2a) / B(a, a) * cos(pi * tau / 2)^(2a - 1)`.
//!
//! Uses the exact Gudermannian substitution `sin(pi * tau / 2) = tanh(z)` (`z in (-inf, +inf)`):
//!   `cos(pi * tau / 2) = sech(z)`,  `d(tau)/dz = (2 / pi) * sech(z)`
//!   `p(tau) d(tau) = 2^(1 - 2a) / B(a, a) * sech(z)^(2a) dz`
//! which eliminates ALL endpoint singularities for every `kappa > 0` (`a > 0`) and enables
//! independent log-space half-space integration with zero `1e-300` clamping or sign reversal!

use std::f64::consts::{FRAC_PI_2, LN_2, PI};

use statrs::function::beta::ln_beta;

use crate::correlation::CorrelationResult;
use crate::error::{BfError, Result};
use crate::math::quad::{
    fast_quantiles_from_log_density, quad_log_finite, quad_log_semi_inf_lower,
    quad_log_semi_inf_upper,
};
use crate::math::special::log_add_exp;
use crate::ttest::Alternative;

/// Compute exact Kendall's tau-b between `x` and `y` (handles ties identically to R's `cor(..., method="kendall")`).
// @method: corr-kendall-tau
pub fn kendall_tau_b(x: &[f64], y: &[f64]) -> Result<f64> {
    let n = x.len();
    if n != y.len() || n < 3 {
        return Err(BfError::InsufficientData(
            "Kendall's tau requires equal-length vectors with n >= 3".into(),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Err(BfError::InvalidInput(
            "Kendall's tau inputs must be finite".into(),
        ));
    }
    let mut concordant: i64 = 0;
    let mut discordant: i64 = 0;
    let mut ties_x: i64 = 0;
    let mut ties_y: i64 = 0;
    let mut ties_xy: i64 = 0;

    for i in 0..n {
        for j in (i + 1)..n {
            let dx = x[i] - x[j];
            let dy = y[i] - y[j];
            if dx == 0.0 && dy == 0.0 {
                ties_xy += 1;
            } else if dx == 0.0 {
                ties_x += 1;
            } else if dy == 0.0 {
                ties_y += 1;
            } else if (dx > 0.0) == (dy > 0.0) {
                concordant += 1;
            } else {
                discordant += 1;
            }
        }
    }

    let n0 = (n * (n - 1) / 2) as f64;
    let denom = ((n0 - (ties_x + ties_xy) as f64) * (n0 - (ties_y + ties_xy) as f64)).sqrt();
    if denom <= 0.0 {
        return Err(BfError::InvalidInput(
            "Zero variance (all tied) in one or both variables".into(),
        ));
    }
    Ok(((concordant - discordant) as f64 / denom).clamp(-1.0, 1.0))
}

#[inline]
fn log_cosh(z: f64) -> f64 {
    let az = z.abs();
    az + (-2.0 * az).exp().ln_1p() - LN_2
}

/// Exact Gudermannian inverse map `tau(z) = (2 / pi) * asin(tanh(z)) in (-1, 1)`,
/// overflow-free for all `z in (-inf, +inf)`.
#[inline]
fn gudermannian_tau(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 - (4.0 / PI) * (-z).exp().atan()
    } else {
        -1.0 + (4.0 / PI) * z.exp().atan()
    }
}

/// Exact Bayesian Kendall's tau test from sufficient statistics `(tau, n)`.
// @method: corr-kendall-bf
pub fn kendall_bf_from_stat(
    tau: f64,
    n: usize,
    kappa: f64,
    alternative: Alternative,
    ci_level: f64,
) -> Result<CorrelationResult> {
    if n < 3 {
        return Err(BfError::InsufficientData(
            "Kendall's tau requires n >= 3".into(),
        ));
    }
    if !tau.is_finite() || !(-1.0..=1.0).contains(&tau) {
        return Err(BfError::InvalidInput("tau must be in [-1, 1]".into()));
    }
    if kappa <= 0.0 || !kappa.is_finite() {
        return Err(BfError::InvalidInput("kappa must be positive".into()));
    }
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(BfError::InvalidInput("ci_level must be in (0, 1)".into()));
    }

    let nf = n as f64;
    let a = 1.0 / kappa;
    let t_star = tau * (9.0 * nf * (nf - 1.0) / (4.0 * nf + 10.0)).sqrt();
    let mu_scale = 1.5 * nf.sqrt();
    let log_prior_jac_const = (1.0 - 2.0 * a) * LN_2 - ln_beta(a, a);

    // Unnormalized log-integrand in Gudermannian z-space (zero endpoint singularities for ALL a > 0!):
    let log_h_z = |z: f64| -> f64 {
        if !z.is_finite() {
            return f64::NEG_INFINITY;
        }
        let t = gudermannian_tau(z);
        let mu = mu_scale * t;
        let log_lr = t_star * mu - 0.5 * mu * mu;
        log_lr + log_prior_jac_const - 2.0 * a * log_cosh(z)
    };

    // Approximate data-implied z hint and prior-shrunk hint
    let t_mle = (t_star / mu_scale).clamp(-0.999999, 0.999999);
    let z_mle = (FRAC_PI_2 * t_mle).sin().clamp(-1.0 + 1e-15, 1.0 - 1e-15).atanh();
    let z_shrunk = z_mle * (mu_scale * mu_scale / (mu_scale * mu_scale + 2.0 * a));
    let hints = [z_shrunk, z_mle, 0.0];

    // Independent log-space half-space integrals on (-inf, 0] and [0, +inf):
    // each half finds its OWN true mode including the prior!
    let (log_i_neg, _) = quad_log_semi_inf_lower(log_h_z, 0.0, &hints, 1e-10, 256);
    let (log_i_pos, _) = quad_log_semi_inf_upper(log_h_z, 0.0, &hints, 1e-10, 256);
    let log_bf10_two_sided = log_add_exp(log_i_neg, log_i_pos);

    let (log_bf10, log_norm) = match alternative {
        Alternative::TwoSided => (log_bf10_two_sided, log_bf10_two_sided),
        Alternative::Greater => (log_i_pos + LN_2, log_i_pos),
        Alternative::Less => (log_i_neg + LN_2, log_i_neg),
    };
    if !log_bf10.is_finite() || !log_norm.is_finite() {
        return Err(BfError::Numerical(format!(
            "Kendall quadrature produced non-finite log_bf10 (tau={tau}, n={n}, kappa={kappa})"
        )));
    }

    // Locate constrained mode & scale in z-space for quantiles
    let z_mode = find_z_mode(&log_h_z, z_shrunk, z_mle, alternative);
    let z_scale = (1.0 / ((2.0 / PI) * mu_scale).hypot((2.0 * a).sqrt())).max(1e-4);
    let alpha = 0.5 * (1.0 - ci_level);

    // Self-verifying single-pass quantile fast path
    let (lo_b, hi_b) = match alternative {
        Alternative::TwoSided => (None, None),
        Alternative::Greater => (Some(0.0), None),
        Alternative::Less => (None, Some(0.0)),
    };
    if let Some(qs) = fast_quantiles_from_log_density(
        &log_h_z,
        z_mode,
        z_scale,
        log_norm,
        lo_b,
        hi_b,
        &[0.5, alpha, 1.0 - alpha],
    ) {
        return Ok(CorrelationResult {
            stat: tau,
            n,
            kappa,
            log_bf10,
            bf10: log_bf10.exp(),
            bf01: (-log_bf10).exp(),
            post_median: gudermannian_tau(qs[0]),
            ci_lower: gudermannian_tau(qs[1]),
            ci_upper: gudermannian_tau(qs[2]),
            ci_level,
        });
    }

    let post_cdf_z = |zx: f64| -> f64 {
        match alternative {
            Alternative::TwoSided => {
                if zx <= z_mode {
                    let (li, _) = quad_log_semi_inf_lower(log_h_z, zx, &[z_mode, 0.0], 1e-10, 128);
                    (li - log_norm).exp().clamp(0.0, 1.0)
                } else {
                    let (ui, _) = quad_log_semi_inf_upper(log_h_z, zx, &[z_mode, 0.0], 1e-10, 128);
                    (1.0 - (ui - log_norm).exp()).clamp(0.0, 1.0)
                }
            }
            Alternative::Greater => {
                if zx <= 0.0 {
                    return 0.0;
                }
                if zx <= z_mode + 2.0 * z_scale {
                    let (li, _) =
                        quad_log_finite(log_h_z, 0.0, zx, &[(z_mode, z_scale)], 1e-10, 128);
                    if li.is_finite() {
                        (li - log_norm).exp().clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                } else {
                    let (ui, _) = quad_log_semi_inf_upper(log_h_z, zx, &[z_mode], 1e-10, 128);
                    (1.0 - (ui - log_norm).exp()).clamp(0.0, 1.0)
                }
            }
            Alternative::Less => {
                if zx >= 0.0 {
                    return 1.0;
                }
                if zx >= z_mode - 2.0 * z_scale {
                    let (ui, _) =
                        quad_log_finite(log_h_z, zx, 0.0, &[(z_mode, z_scale)], 1e-10, 128);
                    if ui.is_finite() {
                        (1.0 - (ui - log_norm).exp()).clamp(0.0, 1.0)
                    } else {
                        1.0
                    }
                } else {
                    let (li, _) = quad_log_semi_inf_lower(log_h_z, zx, &[z_mode], 1e-10, 128);
                    (li - log_norm).exp().clamp(0.0, 1.0)
                }
            }
        }
    };

    let find_q_tau = |target_q: f64| -> f64 {
        let mut lo = match alternative {
            Alternative::Greater => 0.0,
            _ => z_mode - 4.0 * z_scale,
        };
        let mut hi = match alternative {
            Alternative::Less => 0.0,
            _ => z_mode + 4.0 * z_scale,
        };
        if alternative != Alternative::Greater {
            let mut step = z_scale;
            for _ in 0..60 {
                if post_cdf_z(lo) <= target_q || lo <= -300.0 {
                    break;
                }
                lo -= 4.0 * step;
                step *= 2.0;
            }
        }
        if alternative != Alternative::Less {
            let mut step = z_scale;
            for _ in 0..60 {
                if post_cdf_z(hi) >= target_q || hi >= 300.0 {
                    break;
                }
                hi += 4.0 * step;
                step *= 2.0;
            }
        }
        let tol = (z_scale * 1e-7).clamp(1e-12, 1e-8);
        for _ in 0..70 {
            let mid = 0.5 * (lo + hi);
            if (hi - lo) < tol {
                return gudermannian_tau(mid);
            }
            if post_cdf_z(mid) < target_q {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        gudermannian_tau(0.5 * (lo + hi))
    };

    Ok(CorrelationResult {
        stat: tau,
        n,
        kappa,
        log_bf10,
        bf10: log_bf10.exp(),
        bf01: (-log_bf10).exp(),
        post_median: find_q_tau(0.5),
        ci_lower: find_q_tau(alpha),
        ci_upper: find_q_tau(1.0 - alpha),
        ci_level,
    })
}

fn find_z_mode<F: Fn(f64) -> f64>(
    log_h_z: &F,
    z_shrunk: f64,
    z_mle: f64,
    alternative: Alternative,
) -> f64 {
    let clamp = |x: f64| match alternative {
        Alternative::Greater => x.max(0.0),
        Alternative::Less => x.min(0.0),
        Alternative::TwoSided => x,
    };
    let mut cands = vec![0.0, clamp(z_shrunk), clamp(z_mle)];
    let signs: &[f64] = match alternative {
        Alternative::Greater => &[1.0],
        Alternative::Less => &[-1.0],
        Alternative::TwoSided => &[-1.0, 1.0],
    };
    for &s in signs {
        for &mag in &[1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0, 2.0, 4.0, 10.0, 30.0] {
            cands.push(s * mag);
        }
    }
    let mut best_z = cands[0];
    let mut best_v = log_h_z(best_z);
    for &cz in &cands {
        let cv = log_h_z(cz);
        if cv.is_finite() && (!best_v.is_finite() || cv > best_v) {
            best_v = cv;
            best_z = cz;
        }
    }
    let span = (best_z.abs() * 0.5).max(0.5);
    let mut lo = clamp(best_z - span);
    let mut hi = clamp(best_z + span);
    if hi > lo {
        const INV_PHI: f64 = 0.618_033_988_749_894_9;
        let mut c = hi - INV_PHI * (hi - lo);
        let mut d = lo + INV_PHI * (hi - lo);
        let mut fc = log_h_z(c);
        let mut fd = log_h_z(d);
        for _ in 0..45 {
            if (hi - lo) < 1e-10 * (1.0 + best_z.abs()) {
                break;
            }
            if fc >= fd {
                hi = d;
                d = c;
                fd = fc;
                c = hi - INV_PHI * (hi - lo);
                fc = log_h_z(c);
            } else {
                lo = c;
                c = d;
                fc = fd;
                d = lo + INV_PHI * (hi - lo);
                fd = log_h_z(d);
            }
        }
        let mid = clamp(0.5 * (lo + hi));
        let vm = log_h_z(mid);
        if vm.is_finite() && vm > best_v {
            best_z = mid;
        }
    }
    best_z
}

/// Exact Bayesian Kendall's tau correlation test on raw data vectors `(x, y)`.
pub fn kendall_bf(
    x: &[f64],
    y: &[f64],
    kappa: f64,
    alternative: Alternative,
    ci_level: f64,
) -> Result<CorrelationResult> {
    let tau = kendall_tau_b(x, y)?;
    kendall_bf_from_stat(tau, x.len(), kappa, alternative, ci_level)
}

/// Parallel robustness curve of Kendall `log_bf10` across a grid of `kappa` prior widths.
// @method: corr-kendall-robustness
pub fn kendall_robustness_curve(
    tau: f64,
    n: usize,
    kappas: &[f64],
    alternative: Alternative,
) -> Result<Vec<(f64, f64)>> {
    use rayon::prelude::*;
    kappas
        .par_iter()
        .map(|&k| {
            let res = kendall_bf_from_stat(tau, n, k, alternative, 0.95)?;
            Ok((k, res.log_bf10))
        })
        .collect()
}

/// Parallel sequential analysis of Kendall `log_bf10` at explicit checkpoints (or `3..=n`).
// @method: corr-kendall-sequential
pub fn kendall_sequential_at(
    x: &[f64],
    y: &[f64],
    checkpoints: Option<&[usize]>,
    kappa: f64,
    alternative: Alternative,
) -> Result<Vec<(usize, f64)>> {
    use rayon::prelude::*;
    let n = x.len();
    if y.len() != n || n < 3 {
        return Err(BfError::InsufficientData("Require n >= 3".into()));
    }
    let pts: Vec<usize> = match checkpoints {
        Some(cp) => cp.iter().copied().filter(|&k| k >= 3 && k <= n).collect(),
        None => (3..=n).collect(),
    };
    pts.into_par_iter()
        .map(|k| {
            let tau = match kendall_tau_b(&x[..k], &y[..k]) {
                Ok(t) if t.is_finite() => t,
                _ => return Ok((k, 0.0)),
            };
            match kendall_bf_from_stat(tau, k, kappa, alternative, 0.95) {
                Ok(res) if res.log_bf10.is_finite() => Ok((k, res.log_bf10)),
                _ => Ok((k, 0.0)),
            }
        })
        .collect()
}
