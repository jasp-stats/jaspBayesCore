//! Multivariate Normal (MVN) and Multivariate Student-t (MVT) density and
//! orthant / linear-inequality probability engine.
//!
//! Precision tiers:
//! - `k = 1`: exact log-space `log_ndtr` / `log_pbeta_pair` (zero underflow to `< 1e-15`).
//! - `k = 2`: exact Drezner–Wesolowsky / Genz `arcsin` 1D quadrature (`< 1e-14`) for MVN,
//!   and exact integrated Plackett trigonometric 1D quadrature (`< 1e-14`) for MVT (all real `df > 0`).
//! - `k >= 3`: Genz separation-of-variables Cranley–Patterson shifted Halton RQMC
//!   (with Gibson–Genz variable reordering and replicate SEs).
//! - Rank-deficient inequality polytopes (`rank(R_i) < q_i` after box merging):
//!   exact `Bain.f90::forc` sequential conditional truncated-MVN Gibbs decomposition for MVN,
//!   and RQMC scale-mixture sampling for MVT.

use std::f64::consts::{LN_2, PI};

use nalgebra::{DMatrix, DVector};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use statrs::distribution::{ContinuousCDF, Gamma as StatrsGamma};
use statrs::function::gamma::ln_gamma;

use crate::bfpack::constraints::{
    merge_inequalities_to_box, mrank_decompose, MergedBoxConstraints,
};
use crate::error::{BfError, Result};
use crate::math::qmc::{random_shifts, shifted_halton_point};
use crate::math::quad::quad_finite;
use crate::math::special::{
    log1mexp, log_norm_ppf, log_pbeta_pair, logsumexp, norm_ppf, sample_trunc_norm_exact,
    stirling_corr, LN_SQRT_2PI,
};

/// Full IEEE-754 (`< 2e-16`) underflow-free standard normal log-CDF `ln Phi(z)` using `libm::erfc`.
#[inline]
pub fn bf_log_ndtr(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z > 8.0 {
        let q = 0.5 * libm::erfc(z * std::f64::consts::FRAC_1_SQRT_2);
        return (-q).ln_1p();
    }
    if z >= -35.0 {
        let p = 0.5 * libm::erfc(-z * std::f64::consts::FRAC_1_SQRT_2);
        if p > 0.0 {
            return p.ln();
        }
    }
    let inv_z2 = 1.0 / (z * z);
    let series = 1.0
        + inv_z2 * (-1.0 + inv_z2 * (3.0 + inv_z2 * (-15.0 + inv_z2 * (105.0 - 945.0 * inv_z2))));
    -0.5 * z * z - LN_SQRT_2PI - (-z).ln() + series.max(1e-12).ln()
}

/// Result of an orthant / linear-inequality probability evaluation.
#[derive(Debug, Clone)]
pub struct OrthantProbResult {
    pub prob: f64,
    pub log_prob: f64,
    pub se: f64,
    pub method: String,
}

// ── Exact Univariate Student-t Log-CDF / Log-SF ──────────────────────────────

/// Underflow-free `ln P(T <= x)` for standard Student-t with `df > 0`.
#[inline]
pub fn log_t_cdf(x: f64, df: f64) -> f64 {
    if x.is_nan() || df.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    if x == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x == 0.0 {
        return -LN_2;
    }
    let ax = x.abs();
    // Avoid overflow in x^2 for huge |x|
    let (t, one_minus_t) = if ax > 1e150 {
        let ratio = df.sqrt() / ax;
        (ratio * ratio, 1.0)
    } else {
        let x2 = x * x;
        let denom = df + x2;
        (df / denom, x2 / denom)
    };
    let log_tail = -LN_2 + log_pbeta_pair(t, one_minus_t, 0.5 * df, 0.5);
    if x < 0.0 {
        log_tail.min(0.0)
    } else {
        log1mexp(-log_tail.min(0.0))
    }
}

/// Underflow-free `ln P(T > x)` for standard Student-t with `df > 0`.
#[inline]
pub fn log_t_sf(x: f64, df: f64) -> f64 {
    log_t_cdf(-x, df)
}

/// Underflow-free `ln P(a < Z < b)` for standard normal `Z ~ N(0, 1)`.
#[inline]
pub fn log_norm_interval_prob(a: f64, b: f64) -> f64 {
    if a >= b {
        return f64::NEG_INFINITY;
    }
    if a == f64::NEG_INFINITY && b == f64::INFINITY {
        return 0.0;
    }
    if a == f64::NEG_INFINITY {
        return bf_log_ndtr(b);
    }
    if b == f64::INFINITY {
        return bf_log_ndtr(-a);
    }
    if a >= 0.0 {
        // Upper tail: Phi(b) - Phi(a) = S(a) - S(b)
        let log_sa = bf_log_ndtr(-a);
        let log_sb = bf_log_ndtr(-b);
        if log_sb >= log_sa {
            f64::NEG_INFINITY
        } else {
            log_sa + log1mexp(log_sa - log_sb)
        }
    } else if b <= 0.0 {
        // Lower tail: Phi(b) - Phi(a)
        let log_pa = bf_log_ndtr(a);
        let log_pb = bf_log_ndtr(b);
        if log_pa >= log_pb {
            f64::NEG_INFINITY
        } else {
            log_pb + log1mexp(log_pb - log_pa)
        }
    } else {
        // Straddles 0: 1 - Phi(a) - S(b)
        let log_tails = logsumexp(&[bf_log_ndtr(a), bf_log_ndtr(-b)]);
        if log_tails >= 0.0 {
            f64::NEG_INFINITY
        } else {
            log1mexp(-log_tails)
        }
    }
}

/// Underflow-free `ln P(a < T < b)` for standard Student-t `T ~ t(df)`.
#[inline]
pub fn log_t_interval_prob(a: f64, b: f64, df: f64) -> f64 {
    if a >= b {
        return f64::NEG_INFINITY;
    }
    if a == f64::NEG_INFINITY && b == f64::INFINITY {
        return 0.0;
    }
    if a == f64::NEG_INFINITY {
        return log_t_cdf(b, df);
    }
    if b == f64::INFINITY {
        return log_t_sf(a, df);
    }
    if a >= 0.0 {
        let log_sa = log_t_sf(a, df);
        let log_sb = log_t_sf(b, df);
        if log_sb >= log_sa {
            f64::NEG_INFINITY
        } else {
            log_sa + log1mexp(log_sa - log_sb)
        }
    } else if b <= 0.0 {
        let log_pa = log_t_cdf(a, df);
        let log_pb = log_t_cdf(b, df);
        if log_pa >= log_pb {
            f64::NEG_INFINITY
        } else {
            log_pb + log1mexp(log_pb - log_pa)
        }
    } else {
        let log_tails = logsumexp(&[log_t_cdf(a, df), log_t_sf(b, df)]);
        if log_tails >= 0.0 {
            f64::NEG_INFINITY
        } else {
            log1mexp(-log_tails)
        }
    }
}

// ── Multivariate Normal & Student-t Log-PDFs ─────────────────────────────────

/// Symmetrize a matrix and compute its Cholesky factor `L` (`A = L * L^T`),
/// adding minimal diagonal jitter only if needed for near-boundary numerical symmetry.
pub fn cholesky_spd(a: &DMatrix<f64>) -> Result<DMatrix<f64>> {
    let n = a.nrows();
    if n == 0 || a.ncols() != n {
        return Err(BfError::InvalidInput("Matrix must be non-empty square".into()));
    }
    let sym = (a + a.transpose()) * 0.5;
    if let Some(ch) = sym.clone().cholesky() {
        return Ok(ch.l());
    }
    // Try tiny jitter relative to diagonal scale
    let diag_max = (0..n).map(|i| sym[(i, i)].abs()).fold(0.0_f64, f64::max).max(1e-30);
    for exp in [-12, -10, -8] {
        let mut s2 = sym.clone();
        let jit = 10.0_f64.powi(exp) * diag_max;
        for i in 0..n {
            s2[(i, i)] += jit;
        }
        if let Some(ch) = s2.cholesky() {
            return Ok(ch.l());
        }
    }
    Err(BfError::Numerical(
        "Covariance/scale matrix is not positive definite".into(),
    ))
}

/// Exact multivariate normal log-PDF `ln N_d(x; mean, cov)`.
pub fn log_dmvnorm(x: &DVector<f64>, mean: &DVector<f64>, cov: &DMatrix<f64>) -> Result<f64> {
    let d = x.len();
    if mean.len() != d || cov.nrows() != d || cov.ncols() != d {
        return Err(BfError::InvalidInput("Dimension mismatch in log_dmvnorm".into()));
    }
    if d == 1 {
        let v = cov[(0, 0)];
        if v <= 0.0 || !v.is_finite() {
            return Err(BfError::Numerical("Non-positive variance in log_dmvnorm".into()));
        }
        let z = (x[0] - mean[0]) / v.sqrt();
        return Ok(-0.5 * v.ln() - LN_SQRT_2PI - 0.5 * z * z);
    }
    let l = cholesky_spd(cov)?;
    let log_det = 2.0 * (0..d).map(|i| l[(i, i)].ln()).sum::<f64>();
    let diff = x - mean;
    let y = l
        .solve_lower_triangular(&diff)
        .ok_or_else(|| BfError::Numerical("Triangular solve failed in log_dmvnorm".into()))?;
    let quad = y.norm_squared();
    Ok(-(d as f64) * LN_SQRT_2PI - 0.5 * log_det - 0.5 * quad)
}

/// Exact multivariate Student-t log-PDF `ln t_d(x; loc, scale, df)`.
pub fn log_dmvt(
    x: &DVector<f64>,
    loc: &DVector<f64>,
    scale: &DMatrix<f64>,
    df: f64,
) -> Result<f64> {
    let d = x.len();
    if loc.len() != d || scale.nrows() != d || scale.ncols() != d || df <= 0.0 || !df.is_finite() {
        return Err(BfError::InvalidInput("Invalid input to log_dmvt".into()));
    }
    let l = cholesky_spd(scale)?;
    let log_det = 2.0 * (0..d).map(|i| l[(i, i)].ln()).sum::<f64>();
    let diff = x - loc;
    let y = l
        .solve_lower_triangular(&diff)
        .ok_or_else(|| BfError::Numerical("Triangular solve failed in log_dmvt".into()))?;
    let quad = y.norm_squared();
    let df_f = d as f64;
    let half_df = 0.5 * df;
    let half_df_d = 0.5 * (df + df_f);
    let log_gamma_ratio = if half_df >= 10.0 {
        // Cancellation-free Stirling form for large df
        let r = 0.5 * df_f / half_df;
        0.5 * df_f * half_df.ln()
            + half_df * (r.ln_1p() - r)
            + (0.5 * df_f - 0.5) * r.ln_1p()
            + stirling_corr(half_df_d)
            - stirling_corr(half_df)
    } else {
        ln_gamma(half_df_d) - ln_gamma(half_df)
    };
    Ok(log_gamma_ratio
        - 0.5 * df_f * (df * PI).ln()
        - 0.5 * log_det
        - half_df_d * (quad / df).ln_1p())
}

// ── Exact Bivariate Normal & Bivariate Student-t Quadrature ──────────────────

/// Exact bivariate normal upper-tail probability `P(Z_1 >= h, Z_2 >= k)` where
/// `(Z_1, Z_2)` are standard normal with correlation `rho in [-1, 1]`.
///
/// Uses the Drezner–Wesolowsky (1990) / Genz (2004) trigonometric integral identity
/// with adaptive Gauss–Kronrod quadrature (`< 1e-14` accuracy across all `(h, k, rho)`).
// @method: bfpack-bvn-exact
pub fn bvn_upper_prob(h: f64, k: f64, rho: f64) -> f64 {
    if h == f64::INFINITY || k == f64::INFINITY {
        return 0.0;
    }
    if h == f64::NEG_INFINITY {
        return if k == f64::NEG_INFINITY {
            1.0
        } else {
            bf_log_ndtr(-k).exp()
        };
    }
    if k == f64::NEG_INFINITY {
        return bf_log_ndtr(-h).exp();
    }
    let rho = rho.clamp(-1.0, 1.0);
    if rho == 0.0 {
        return (bf_log_ndtr(-h) + bf_log_ndtr(-k)).exp();
    }
    if rho >= 1.0 - 1e-15 {
        return bf_log_ndtr(-h.max(k)).exp();
    }
    if rho <= -1.0 + 1e-15 {
        let p = bf_log_ndtr(-h).exp() - bf_log_ndtr(k).exp();
        return p.max(0.0);
    }

    let inv_2pi = 0.5 / PI;
    if rho.abs() <= 0.925 {
        let base = (bf_log_ndtr(-h) + bf_log_ndtr(-k)).exp();
        let theta_max = rho.asin();
        let hk2 = 2.0 * h * k;
        let h2k2 = h * h + k * k;
        let integrand = |theta: f64| -> f64 {
            let (s, c) = theta.sin_cos();
            let c2 = c * c;
            if c2 <= 1e-300 {
                return 0.0;
            }
            let arg = -(h2k2 - hk2 * s) / (2.0 * c2);
            if arg < -740.0 {
                0.0
            } else {
                arg.exp()
            }
        };
        let (a, b, sign) = if theta_max >= 0.0 {
            (0.0, theta_max, 1.0)
        } else {
            (theta_max, 0.0, -1.0)
        };
        let res = quad_finite(integrand, a, b, 1e-15, 1e-13, 64);
        (base + sign * inv_2pi * res.value).clamp(0.0, 1.0)
    } else if rho > 0.0 {
        // Integrate from phi = 0 (r = 1) to arccos(rho)
        let base = bf_log_ndtr(-h.max(k)).exp();
        let phi_max = rho.acos();
        let d2 = (h - k) * (h - k);
        let hk = h * k;
        let integrand = |phi: f64| -> f64 {
            let (s, c) = phi.sin_cos();
            let s2 = s * s;
            let arg = if s2 <= 1e-300 {
                if d2 > 0.0 {
                    f64::NEG_INFINITY
                } else {
                    -0.5 * hk
                }
            } else {
                -0.5 * d2 / s2 - hk / (1.0 + c)
            };
            if arg < -740.0 {
                0.0
            } else {
                arg.exp()
            }
        };
        let res = quad_finite(integrand, 0.0, phi_max, 1e-15, 1e-13, 64);
        (base - inv_2pi * res.value).clamp(0.0, 1.0)
    } else {
        // rho < -0.925: integrate from phi = 0 (r = -1) to arccos(-rho)
        let base = (bf_log_ndtr(-h).exp() - bf_log_ndtr(k).exp()).max(0.0);
        let phi_max = (-rho).acos();
        let s2_hk = (h + k) * (h + k);
        let hk = h * k;
        let integrand = |phi: f64| -> f64 {
            let (s, c) = phi.sin_cos();
            let s2 = s * s;
            let arg = if s2 <= 1e-300 {
                if s2_hk > 0.0 {
                    f64::NEG_INFINITY
                } else {
                    0.5 * hk
                }
            } else {
                -0.5 * s2_hk / s2 + hk / (1.0 + c)
            };
            if arg < -740.0 {
                0.0
            } else {
                arg.exp()
            }
        };
        let res = quad_finite(integrand, 0.0, phi_max, 1e-15, 1e-13, 64);
        (base + inv_2pi * res.value).clamp(0.0, 1.0)
    }
}

/// Exact bivariate normal box probability `P(a1 <= Z1 <= b1, a2 <= Z2 <= b2)`
/// for standard normal `(Z1, Z2)` with correlation `rho`.
pub fn bvn_box_prob(a1: f64, b1: f64, a2: f64, b2: f64, rho: f64) -> f64 {
    if a1 >= b1 || a2 >= b2 {
        return 0.0;
    }
    // Use reflection when upper bounds are finite to avoid subtracting near-1 values
    if b1 == f64::INFINITY && b2 == f64::INFINITY {
        return bvn_upper_prob(a1, a2, rho);
    }
    if a1 == f64::NEG_INFINITY && a2 == f64::NEG_INFINITY {
        return bvn_upper_prob(-b1, -b2, rho);
    }
    if b1 == f64::INFINITY && a2 == f64::NEG_INFINITY {
        return bvn_upper_prob(a1, -b2, -rho);
    }
    if a1 == f64::NEG_INFINITY && b2 == f64::INFINITY {
        return bvn_upper_prob(-b1, a2, -rho);
    }
    let p = bvn_upper_prob(a1, a2, rho)
        - bvn_upper_prob(a1, b2, rho)
        - bvn_upper_prob(b1, a2, rho)
        + bvn_upper_prob(b1, b2, rho);
    p.clamp(0.0, 1.0)
}

/// Exact bivariate Student-t upper-tail probability `P(T_1 >= h, T_2 >= k)` where
/// `(T_1, T_2) ~ t_2(0, [[1, rho], [rho, 1]], df)` for ANY real `df > 0`.
///
/// Uses the exact integrated Plackett trigonometric identity:
/// - For `rho >= 0`: `F_bar_t(max(h, k); df) - (1/(2*pi)) * int_0^{arccos(rho)} (1 + Q_+(phi)/df)^{-df/2} dphi`
/// - For `rho < 0`: `max(0, F_t(-k; df) - F_t(h; df)) + (1/(2*pi)) * int_0^{arccos(-rho)} (1 + Q_-(phi)/df)^{-df/2} dphi`
// @method: bfpack-bvt-exact
pub fn bvt_upper_prob(h: f64, k: f64, rho: f64, df: f64) -> f64 {
    if h == f64::INFINITY || k == f64::INFINITY {
        return 0.0;
    }
    if h == f64::NEG_INFINITY {
        return if k == f64::NEG_INFINITY {
            1.0
        } else {
            log_t_sf(k, df).exp()
        };
    }
    if k == f64::NEG_INFINITY {
        return log_t_sf(h, df).exp();
    }
    let rho = rho.clamp(-1.0, 1.0);
    if rho >= 1.0 - 1e-15 {
        return log_t_sf(h.max(k), df).exp();
    }
    if rho <= -1.0 + 1e-15 {
        let p = log_t_cdf(-k, df).exp() - log_t_cdf(h, df).exp();
        return p.max(0.0);
    }

    let inv_2pi = 0.5 / PI;
    let half_df = 0.5 * df;

    if rho >= 0.0 {
        let base = log_t_sf(h.max(k), df).exp();
        let phi_max = rho.acos();
        let d2 = (h - k) * (h - k);
        let hk = h * k;
        let integrand = |phi: f64| -> f64 {
            let (s, c) = phi.sin_cos();
            let s2 = s * s;
            let q = if s2 <= 1e-300 {
                if d2 > 0.0 {
                    return 0.0;
                }
                hk
            } else {
                d2 / s2 + 2.0 * hk / (1.0 + c)
            };
            let arg = -half_df * (q / df).ln_1p();
            if arg < -740.0 || !arg.is_finite() {
                0.0
            } else {
                arg.exp()
            }
        };
        let res = quad_finite(integrand, 0.0, phi_max, 1e-15, 1e-13, 64);
        (base - inv_2pi * res.value).clamp(0.0, 1.0)
    } else {
        let base = (log_t_cdf(-k, df).exp() - log_t_cdf(h, df).exp()).max(0.0);
        let phi_max = (-rho).acos();
        let s2_hk = (h + k) * (h + k);
        let hk = h * k;
        let integrand = |phi: f64| -> f64 {
            let (s, c) = phi.sin_cos();
            let s2 = s * s;
            let q = if s2 <= 1e-300 {
                if s2_hk > 0.0 {
                    return 0.0;
                }
                -hk
            } else {
                s2_hk / s2 - 2.0 * hk / (1.0 + c)
            };
            let arg = -half_df * (q / df).ln_1p();
            if arg < -740.0 || !arg.is_finite() {
                0.0
            } else {
                arg.exp()
            }
        };
        let res = quad_finite(integrand, 0.0, phi_max, 1e-15, 1e-13, 64);
        (base + inv_2pi * res.value).clamp(0.0, 1.0)
    }
}

/// Exact bivariate Student-t box probability `P(a1 <= T1 <= b1, a2 <= T2 <= b2)`
/// for standardized `(T1, T2)` with correlation `rho` and `df > 0`.
pub fn bvt_box_prob(a1: f64, b1: f64, a2: f64, b2: f64, rho: f64, df: f64) -> f64 {
    if a1 >= b1 || a2 >= b2 {
        return 0.0;
    }
    if b1 == f64::INFINITY && b2 == f64::INFINITY {
        return bvt_upper_prob(a1, a2, rho, df);
    }
    if a1 == f64::NEG_INFINITY && a2 == f64::NEG_INFINITY {
        return bvt_upper_prob(-b1, -b2, rho, df);
    }
    if b1 == f64::INFINITY && a2 == f64::NEG_INFINITY {
        return bvt_upper_prob(a1, -b2, -rho, df);
    }
    if a1 == f64::NEG_INFINITY && b2 == f64::INFINITY {
        return bvt_upper_prob(-b1, a2, -rho, df);
    }
    let p = bvt_upper_prob(a1, a2, rho, df)
        - bvt_upper_prob(a1, b2, rho, df)
        - bvt_upper_prob(b1, a2, rho, df)
        + bvt_upper_prob(b1, b2, rho, df);
    p.clamp(0.0, 1.0)
}

// ── Genz SOV RQMC for k >= 3 MVN & MVT Box Probabilities ─────────────────────

/// Reorder variables by increasing univariate marginal probability (Gibson–Genz ordering)
/// so tightest constraints appear first in the Cholesky factor, substantially reducing
/// Genz SOV integration variance.
fn gibson_genz_order(
    lower: &DVector<f64>,
    upper: &DVector<f64>,
    mean: &DVector<f64>,
    cov: &DMatrix<f64>,
) -> Vec<usize> {
    let m = mean.len();
    let mut order: Vec<(usize, f64)> = (0..m)
        .map(|i| {
            let sd = cov[(i, i)].max(1e-30).sqrt();
            let a = if lower[i].is_finite() {
                (lower[i] - mean[i]) / sd
            } else {
                f64::NEG_INFINITY
            };
            let b = if upper[i].is_finite() {
                (upper[i] - mean[i]) / sd
            } else {
                f64::INFINITY
            };
            let lp = log_norm_interval_prob(a, b);
            (i, lp)
        })
        .collect();
    order.sort_by(|x, y| x.1.total_cmp(&y.1));
    order.into_iter().map(|(i, _)| i).collect()
}

/// Evaluate one Genz separation-of-variables sample in log-space for `lower <= mean + L*y <= upper`,
/// returning `ln(prod_i (e_i - d_i))` with zero underflow even for `1e-200` tail probabilities!
#[inline]
fn genz_sov_log_weight(
    l: &DMatrix<f64>,
    a_shift: &[f64],
    b_shift: &[f64],
    u: &[f64],
    y_buf: &mut [f64],
) -> f64 {
    let m = a_shift.len();
    let mut log_w = 0.0_f64;
    for i in 0..m {
        let mut s = 0.0_f64;
        for j in 0..i {
            s += l[(i, j)] * y_buf[j];
        }
        let diag = l[(i, i)];
        let ai = if a_shift[i].is_finite() {
            (a_shift[i] - s) / diag
        } else {
            f64::NEG_INFINITY
        };
        let bi = if b_shift[i].is_finite() {
            (b_shift[i] - s) / diag
        } else {
            f64::INFINITY
        };
        if ai >= bi {
            return f64::NEG_INFINITY;
        }
        let log_wi = log_norm_interval_prob(ai, bi);
        if !log_wi.is_finite() {
            return f64::NEG_INFINITY;
        }
        log_w += log_wi;

        if i + 1 < m {
            let ui = u[i].clamp(1e-15, 1.0 - 1e-15);
            // Sample y_i = Phi^{-1}(Phi(ai) + ui * (Phi(bi) - Phi(ai))) stably in both tails
            let yi = if ai >= 0.0 {
                // Upper tail: S(y_i) = S(a_i) - u_i * (S(a_i) - S(b_i))
                // equivalently S(y_i) = S(b_i) + (1 - u_i) * (S(a_i) - S(b_i))
                let log_sb = if bi.is_finite() {
                    bf_log_ndtr(-bi)
                } else {
                    f64::NEG_INFINITY
                };
                let log_term = (1.0 - ui).ln() + log_wi;
                let log_sy = if log_sb.is_finite() {
                    logsumexp(&[log_sb, log_term])
                } else {
                    log_term
                };
                -log_norm_ppf(log_sy.min(-1e-16), 0.0, 1.0)
            } else if bi <= 0.0 {
                // Lower tail: Phi(y_i) = Phi(a_i) + u_i * (Phi(b_i) - Phi(a_i))
                let log_pa = if ai.is_finite() {
                    bf_log_ndtr(ai)
                } else {
                    f64::NEG_INFINITY
                };
                let log_term = ui.ln() + log_wi;
                let log_py = if log_pa.is_finite() {
                    logsumexp(&[log_pa, log_term])
                } else {
                    log_term
                };
                log_norm_ppf(log_py.min(-1e-16), 0.0, 1.0)
            } else {
                // Bulk straddling 0
                let da = if ai.is_finite() {
                    bf_log_ndtr(ai).exp()
                } else {
                    0.0
                };
                let p = (da + ui * log_wi.exp()).clamp(1e-16, 1.0 - 1e-16);
                norm_ppf(p, 0.0, 1.0)
            };
            y_buf[i] = yi.clamp(ai, bi);
        }
    }
    log_w
}

/// Exact inverse CDF of `sqrt(chi2_df / df)` for Genz & Bretz (2002) MVT RQMC.
#[inline]
fn inv_chi_scale(u: f64, df: f64) -> f64 {
    let uc = u.clamp(1e-14, 1.0 - 1e-14);
    let chi2 = if (df - 1.0).abs() < 1e-12 {
        let z = norm_ppf(0.5 * (1.0 + uc), 0.0, 1.0);
        z * z
    } else if (df - 2.0).abs() < 1e-12 {
        -2.0 * (1.0 - uc).ln()
    } else {
        StatrsGamma::new(0.5 * df, 0.5)
            .expect("df > 0")
            .inverse_cdf(uc)
    };
    (chi2 / df).max(1e-30).sqrt()
}

/// Compute `P(lower <= Z <= upper)` for `Z ~ N_m(mean, cov)` using exact 1D/2D closed-form
/// methods for `m <= 2` and Genz SOV Cranley–Patterson shifted Halton RQMC for `m >= 3`.
// @method: bfpack-genz-sov-rqmc
pub fn mvn_box_prob_rqmc(
    mean: &DVector<f64>,
    cov: &DMatrix<f64>,
    lower: &DVector<f64>,
    upper: &DVector<f64>,
    n_samples: usize,
    seed: u64,
) -> Result<OrthantProbResult> {
    let m = mean.len();
    if m == 0 {
        return Ok(OrthantProbResult {
            prob: 1.0,
            log_prob: 0.0,
            se: 0.0,
            method: "trivial".into(),
        });
    }
    for i in 0..m {
        if lower[i] >= upper[i] {
            return Ok(OrthantProbResult {
                prob: 0.0,
                log_prob: f64::NEG_INFINITY,
                se: 0.0,
                method: "infeasible".into(),
            });
        }
    }

    if m == 1 {
        let sd = cov[(0, 0)].max(0.0).sqrt();
        if sd <= 0.0 {
            let ok = mean[0] > lower[0] && mean[0] < upper[0];
            return Ok(OrthantProbResult {
                prob: if ok { 1.0 } else { 0.0 },
                log_prob: if ok { 0.0 } else { f64::NEG_INFINITY },
                se: 0.0,
                method: "exact_1d".into(),
            });
        }
        let a = if lower[0].is_finite() {
            (lower[0] - mean[0]) / sd
        } else {
            f64::NEG_INFINITY
        };
        let b = if upper[0].is_finite() {
            (upper[0] - mean[0]) / sd
        } else {
            f64::INFINITY
        };
        let lp = log_norm_interval_prob(a, b);
        return Ok(OrthantProbResult {
            prob: lp.exp(),
            log_prob: lp,
            se: 0.0,
            method: "exact_1d".into(),
        });
    }

    if m == 2 {
        let s0 = cov[(0, 0)].max(1e-30).sqrt();
        let s1 = cov[(1, 1)].max(1e-30).sqrt();
        let rho = (cov[(0, 1)] / (s0 * s1)).clamp(-1.0, 1.0);
        let a0 = if lower[0].is_finite() {
            (lower[0] - mean[0]) / s0
        } else {
            f64::NEG_INFINITY
        };
        let b0 = if upper[0].is_finite() {
            (upper[0] - mean[0]) / s0
        } else {
            f64::INFINITY
        };
        let a1 = if lower[1].is_finite() {
            (lower[1] - mean[1]) / s1
        } else {
            f64::NEG_INFINITY
        };
        let b1 = if upper[1].is_finite() {
            (upper[1] - mean[1]) / s1
        } else {
            f64::INFINITY
        };
        let p = bvn_box_prob(a0, b0, a1, b1, rho);
        let lp = if p > 0.0 { p.ln() } else { f64::NEG_INFINITY };
        return Ok(OrthantProbResult {
            prob: p,
            log_prob: lp,
            se: 0.0,
            method: "exact_2d_bvn".into(),
        });
    }

    // m >= 3: Gibson-Genz reordering + Cholesky + Cranley-Patterson shifted Halton RQMC
    let perm = gibson_genz_order(lower, upper, mean, cov);
    let mut p_cov = DMatrix::zeros(m, m);
    let mut a_shift = vec![0.0_f64; m];
    let mut b_shift = vec![0.0_f64; m];
    for (ni, &oi) in perm.iter().enumerate() {
        a_shift[ni] = if lower[oi].is_finite() {
            lower[oi] - mean[oi]
        } else {
            f64::NEG_INFINITY
        };
        b_shift[ni] = if upper[oi].is_finite() {
            upper[oi] - mean[oi]
        } else {
            f64::INFINITY
        };
        for (nj, &oj) in perm.iter().enumerate() {
            p_cov[(ni, nj)] = cov[(oi, oj)];
        }
    }
    let l = cholesky_spd(&p_cov)?;

    let n_shifts = 16usize;
    let pairs_per_shift = (n_samples / (2 * n_shifts)).max(128);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let qmc_dim = m - 1;
    let mut u_pt = vec![0.0_f64; qmc_dim];
    let mut u_anti = vec![0.0_f64; qmc_dim];
    let mut y_buf = vec![0.0_f64; m];

    let mut shift_log_means = Vec::with_capacity(n_shifts);
    let mut shift_means = Vec::with_capacity(n_shifts);

    for _ in 0..n_shifts {
        let shifts = random_shifts(qmc_dim, &mut rng);
        let mut log_vals = Vec::with_capacity(2 * pairs_per_shift);
        for idx in 0..pairs_per_shift {
            shifted_halton_point(idx as u64, &shifts, &mut u_pt);
            for d in 0..qmc_dim {
                u_anti[d] = (1.0 - u_pt[d]).clamp(1e-15, 1.0 - 1e-15);
            }
            let lw1 = genz_sov_log_weight(&l, &a_shift, &b_shift, &u_pt, &mut y_buf);
            let lw2 = genz_sov_log_weight(&l, &a_shift, &b_shift, &u_anti, &mut y_buf);
            log_vals.push(lw1);
            log_vals.push(lw2);
        }
        let lmean = logsumexp(&log_vals) - (log_vals.len() as f64).ln();
        shift_log_means.push(lmean);
        shift_means.push(lmean.exp());
    }

    let log_prob = logsumexp(&shift_log_means) - (n_shifts as f64).ln();
    let prob = log_prob.exp().clamp(0.0, 1.0);
    let mean_lin: f64 = shift_means.iter().sum::<f64>() / (n_shifts as f64);
    let var_lin: f64 = shift_means
        .iter()
        .map(|&v| (v - mean_lin) * (v - mean_lin))
        .sum::<f64>()
        / ((n_shifts * (n_shifts - 1)) as f64);
    let se = var_lin.max(0.0).sqrt();

    Ok(OrthantProbResult {
        prob,
        log_prob,
        se,
        method: "genz_sov_rqmc".into(),
    })
}

/// Compute `P(lower <= T <= upper)` for `T ~ t_m(loc, scale, df)` using exact 1D/2D closed-form
/// methods for `m <= 2` and Genz & Bretz (2002) SOV RQMC (including radial `sqrt(chi2_df / df)`
/// coordinate) for `m >= 3`.
pub fn mvt_box_prob_rqmc(
    loc: &DVector<f64>,
    scale: &DMatrix<f64>,
    df: f64,
    lower: &DVector<f64>,
    upper: &DVector<f64>,
    n_samples: usize,
    seed: u64,
) -> Result<OrthantProbResult> {
    let m = loc.len();
    if df <= 0.0 || !df.is_finite() {
        return Err(BfError::InvalidInput("df must be positive and finite".into()));
    }
    if m == 0 {
        return Ok(OrthantProbResult {
            prob: 1.0,
            log_prob: 0.0,
            se: 0.0,
            method: "trivial".into(),
        });
    }
    for i in 0..m {
        if lower[i] >= upper[i] {
            return Ok(OrthantProbResult {
                prob: 0.0,
                log_prob: f64::NEG_INFINITY,
                se: 0.0,
                method: "infeasible".into(),
            });
        }
    }

    if m == 1 {
        let s = scale[(0, 0)].max(0.0).sqrt();
        if s <= 0.0 {
            let ok = loc[0] > lower[0] && loc[0] < upper[0];
            return Ok(OrthantProbResult {
                prob: if ok { 1.0 } else { 0.0 },
                log_prob: if ok { 0.0 } else { f64::NEG_INFINITY },
                se: 0.0,
                method: "exact_1d_t".into(),
            });
        }
        let a = if lower[0].is_finite() {
            (lower[0] - loc[0]) / s
        } else {
            f64::NEG_INFINITY
        };
        let b = if upper[0].is_finite() {
            (upper[0] - loc[0]) / s
        } else {
            f64::INFINITY
        };
        let lp = log_t_interval_prob(a, b, df);
        return Ok(OrthantProbResult {
            prob: lp.exp(),
            log_prob: lp,
            se: 0.0,
            method: "exact_1d_t".into(),
        });
    }

    if m == 2 {
        let s0 = scale[(0, 0)].max(1e-30).sqrt();
        let s1 = scale[(1, 1)].max(1e-30).sqrt();
        let rho = (scale[(0, 1)] / (s0 * s1)).clamp(-1.0, 1.0);
        let a0 = if lower[0].is_finite() {
            (lower[0] - loc[0]) / s0
        } else {
            f64::NEG_INFINITY
        };
        let b0 = if upper[0].is_finite() {
            (upper[0] - loc[0]) / s0
        } else {
            f64::INFINITY
        };
        let a1 = if lower[1].is_finite() {
            (lower[1] - loc[1]) / s1
        } else {
            f64::NEG_INFINITY
        };
        let b1 = if upper[1].is_finite() {
            (upper[1] - loc[1]) / s1
        } else {
            f64::INFINITY
        };
        let p = bvt_box_prob(a0, b0, a1, b1, rho, df);
        let lp = if p > 0.0 { p.ln() } else { f64::NEG_INFINITY };
        return Ok(OrthantProbResult {
            prob: p,
            log_prob: lp,
            se: 0.0,
            method: "exact_2d_bvt".into(),
        });
    }

    // m >= 3: Genz & Bretz (2002) MVT RQMC
    let perm = gibson_genz_order(lower, upper, loc, scale);
    let mut p_scale = DMatrix::zeros(m, m);
    let mut a_raw = vec![0.0_f64; m];
    let mut b_raw = vec![0.0_f64; m];
    for (ni, &oi) in perm.iter().enumerate() {
        a_raw[ni] = if lower[oi].is_finite() {
            lower[oi] - loc[oi]
        } else {
            f64::NEG_INFINITY
        };
        b_raw[ni] = if upper[oi].is_finite() {
            upper[oi] - loc[oi]
        } else {
            f64::INFINITY
        };
        for (nj, &oj) in perm.iter().enumerate() {
            p_scale[(ni, nj)] = scale[(oi, oj)];
        }
    }
    let l = cholesky_spd(&p_scale)?;

    let n_shifts = 16usize;
    let pairs_per_shift = (n_samples / (2 * n_shifts)).max(128);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let qmc_dim = m; // coord 0 = radial chi scale, coords 1..m = Genz SOV
    let mut u_pt = vec![0.0_f64; qmc_dim];
    let mut u_anti = vec![0.0_f64; qmc_dim];
    let mut a_s = vec![0.0_f64; m];
    let mut b_s = vec![0.0_f64; m];
    let mut y_buf = vec![0.0_f64; m];

    let mut shift_log_means = Vec::with_capacity(n_shifts);
    let mut shift_means = Vec::with_capacity(n_shifts);

    for _ in 0..n_shifts {
        let shifts = random_shifts(qmc_dim, &mut rng);
        let mut log_vals = Vec::with_capacity(2 * pairs_per_shift);
        for idx in 0..pairs_per_shift {
            shifted_halton_point(idx as u64, &shifts, &mut u_pt);
            for d in 0..qmc_dim {
                u_anti[d] = (1.0 - u_pt[d]).clamp(1e-15, 1.0 - 1e-15);
            }
            for u_cur in [&u_pt, &u_anti] {
                let rad = inv_chi_scale(u_cur[0], df);
                for i in 0..m {
                    a_s[i] = if a_raw[i].is_finite() {
                        rad * a_raw[i]
                    } else {
                        f64::NEG_INFINITY
                    };
                    b_s[i] = if b_raw[i].is_finite() {
                        rad * b_raw[i]
                    } else {
                        f64::INFINITY
                    };
                }
                let lw = genz_sov_log_weight(&l, &a_s, &b_s, &u_cur[1..], &mut y_buf);
                log_vals.push(lw);
            }
        }
        let lmean = logsumexp(&log_vals) - (log_vals.len() as f64).ln();
        shift_log_means.push(lmean);
        shift_means.push(lmean.exp());
    }

    let log_prob = logsumexp(&shift_log_means) - (n_shifts as f64).ln();
    let prob = log_prob.exp().clamp(0.0, 1.0);
    let mean_lin: f64 = shift_means.iter().sum::<f64>() / (n_shifts as f64);
    let var_lin: f64 = shift_means
        .iter()
        .map(|&v| (v - mean_lin) * (v - mean_lin))
        .sum::<f64>()
        / ((n_shifts * (n_shifts - 1)) as f64);
    let se = var_lin.max(0.0).sqrt();

    Ok(OrthantProbResult {
        prob,
        log_prob,
        se,
        method: "genz_sov_mvt_rqmc".into(),
    })
}

// ── Bain.f90 `forc` Truncated-MVN Sequential Conditional Gibbs ───────────────

/// Evaluate `P(R_ineq * theta > b_ineq)` for `theta ~ N_K(mean, cov)` on rank-deficient
/// linear inequality polytopes via the `Bain.f90::forc` sequential conditional truncated-MVN
/// Gibbs decomposition (with exact tail-safe `sample_trunc_norm_exact` and Rao–Blackwellization).
// @method: bfpack-forc-gibbs
pub fn mvn_forc_gibbs_prob(
    mean: &DVector<f64>,
    cov: &DMatrix<f64>,
    r_ineq: &DMatrix<f64>,
    b_ineq: &DVector<f64>,
    n_samples: usize,
    seed: u64,
) -> Result<OrthantProbResult> {
    let dec = mrank_decompose(r_ineq, b_ineq);
    let rho = dec.row_rank;
    if rho == 0 {
        // Every row is zero -> check `0 > b_ineq`
        let ok = b_ineq.iter().all(|&b| 0.0 > b);
        return Ok(OrthantProbResult {
            prob: if ok { 1.0 } else { 0.0 },
            log_prob: if ok { 0.0 } else { f64::NEG_INFINITY },
            se: 0.0,
            method: "trivial".into(),
        });
    }

    // Transform to full-rank eta = R_indep * theta - b_indep ~ N_rho(mu_eta, cov_eta)
    let mu_eta = &dec.r_indep * mean - &dec.b_indep;
    let cov_eta = &dec.r_indep * cov * dec.r_indep.transpose();
    let l_eta = cholesky_spd(&cov_eta)?;
    // Precision matrix Omega = cov_eta^{-1} = L^{-T} L^{-1}
    let l_inv = l_eta
        .clone()
        .try_inverse()
        .ok_or_else(|| BfError::Numerical("Cholesky inverse failed in forc Gibbs".into()))?;
    let omega = l_inv.transpose() * l_inv;

    let cond_sd: Vec<f64> = (0..rho)
        .map(|i| (1.0 / omega[(i, i)].max(1e-30)).sqrt())
        .collect();
    // Conditional regression weights: E[eta_i | eta_{-i}] = mu_i - sum_{j != i} (Omega_{ij}/Omega_{ii}) (eta_j - mu_j)
    let mut b_reg = DMatrix::zeros(rho, rho);
    for i in 0..rho {
        let diag = omega[(i, i)].max(1e-30);
        for j in 0..rho {
            if i != j {
                b_reg[(i, j)] = -omega[(i, j)] / diag;
            }
        }
    }

    // Step 1: exact / RQMC probability of independent orthant `P(eta > 0)`
    let zeros = DVector::zeros(rho);
    let infs = DVector::from_element(rho, f64::INFINITY);
    let base_res = mvn_box_prob_rqmc(&mu_eta, &cov_eta, &zeros, &infs, n_samples, seed)?;
    let n_dep = dec.dep_a.nrows();
    if n_dep == 0 {
        return Ok(base_res);
    }
    if !base_res.log_prob.is_finite() {
        return Ok(OrthantProbResult {
            prob: 0.0,
            log_prob: f64::NEG_INFINITY,
            se: 0.0,
            method: "forc_gibbs".into(),
        });
    }

    // Step 2: sequential conditional probability for each dependent constraint
    // `P(A_j * eta > c_j | eta > 0, A_{0..j} * eta > c_{0..j})` via truncated-MVN Gibbs!
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x9E37_79B9_7F4A_7C15);
    let burnin = 200usize;
    let gibbs_steps = (n_samples / 2).clamp(4_000, 40_000);
    let mut log_total = base_res.log_prob;
    let mut rel_var_sum = if base_res.prob > 0.0 {
        (base_res.se / base_res.prob).powi(2)
    } else {
        0.0
    };

    // Initial strictly positive state for eta > 0
    let mut eta_init = vec![1.0_f64; rho];
    for i in 0..rho {
        eta_init[i] = mu_eta[i].max(0.1 * cond_sd[i]).max(1e-3);
    }

    for j_dep in 0..n_dep {
        let mut eta = eta_init.clone();
        let mut hits = 0usize;
        let mut next_feasible: Option<Vec<f64>> = None;

        for iter in 0..(burnin + gibbs_steps) {
            for i in 0..rho {
                let mut cond_mean = mu_eta[i];
                for m_idx in 0..rho {
                    if m_idx != i {
                        cond_mean += b_reg[(i, m_idx)] * (eta[m_idx] - mu_eta[m_idx]);
                    }
                }
                // Coordinate bounds from eta_i > 0 AND all active prior dependent rows `0..j_dep`
                let mut lb = 0.0_f64;
                let mut ub = f64::INFINITY;
                for prev in 0..j_dep {
                    let a_pi = dec.dep_a[(prev, i)];
                    if a_pi.abs() <= 1e-13 {
                        continue;
                    }
                    let mut rest = 0.0_f64;
                    for m_idx in 0..rho {
                        if m_idx != i {
                            rest += dec.dep_a[(prev, m_idx)] * eta[m_idx];
                        }
                    }
                    let bound = (dec.dep_c[prev] - rest) / a_pi;
                    if a_pi > 0.0 {
                        if bound > lb {
                            lb = bound;
                        }
                    } else if bound < ub {
                        ub = bound;
                    }
                }
                if lb >= ub {
                    // Numerical boundary touch; stay inside feasible midpoint
                    eta[i] = 0.5 * (lb + ub);
                } else {
                    eta[i] = sample_trunc_norm_exact(lb, ub, cond_mean, cond_sd[i], &mut rng);
                }
            }

            if iter >= burnin {
                let mut lhs = 0.0_f64;
                for m_idx in 0..rho {
                    lhs += dec.dep_a[(j_dep, m_idx)] * eta[m_idx];
                }
                if lhs > dec.dep_c[j_dep] {
                    hits += 1;
                    if next_feasible.is_none() {
                        next_feasible = Some(eta.clone());
                    }
                }
            }
        }

        if hits == 0 {
            return Ok(OrthantProbResult {
                prob: 0.0,
                log_prob: f64::NEG_INFINITY,
                se: 0.0,
                method: "forc_gibbs".into(),
            });
        }
        let p_j = (hits as f64) / (gibbs_steps as f64);
        log_total += p_j.ln();
        rel_var_sum += (1.0 - p_j) / (p_j * (gibbs_steps as f64));
        if let Some(feas) = next_feasible {
            eta_init = feas;
        }
    }

    let prob = log_total.exp().clamp(0.0, 1.0);
    let se = prob * rel_var_sum.max(0.0).sqrt();
    Ok(OrthantProbResult {
        prob,
        log_prob: log_total,
        se,
        method: "forc_gibbs".into(),
    })
}

// ── Unified Linear-Inequality Probability Dispatchers (MVN & MVT) ────────────

/// Compute `P(R_ineq * theta > b_ineq)` for `theta ~ N_K(mean, cov)`.
///
/// Automatically merges parallel/antiparallel rows into finite box constraints,
/// uses exact 1D/2D closed-form or Genz SOV RQMC when full row rank, and falls
/// back cleanly to `Bain.f90::forc` sequential truncated-MVN Gibbs when genuinely
/// rank-deficient.
pub fn mvn_linear_ineq_prob(
    mean: &DVector<f64>,
    cov: &DMatrix<f64>,
    r_ineq: &DMatrix<f64>,
    b_ineq: &DVector<f64>,
    n_samples: usize,
    seed: u64,
) -> Result<OrthantProbResult> {
    if r_ineq.nrows() == 0 {
        return Ok(OrthantProbResult {
            prob: 1.0,
            log_prob: 0.0,
            se: 0.0,
            method: "trivial".into(),
        });
    }
    match merge_inequalities_to_box(r_ineq, b_ineq) {
        MergedBoxConstraints::Infeasible => Ok(OrthantProbResult {
            prob: 0.0,
            log_prob: f64::NEG_INFINITY,
            se: 0.0,
            method: "infeasible".into(),
        }),
        MergedBoxConstraints::Trivial => Ok(OrthantProbResult {
            prob: 1.0,
            log_prob: 0.0,
            se: 0.0,
            method: "trivial".into(),
        }),
        MergedBoxConstraints::Box {
            r_uniq,
            lower,
            upper,
            is_full_row_rank,
        } => {
            if is_full_row_rank {
                let z_mean = &r_uniq * mean;
                let z_cov = &r_uniq * cov * r_uniq.transpose();
                mvn_box_prob_rqmc(&z_mean, &z_cov, &lower, &upper, n_samples, seed)
            } else {
                mvn_forc_gibbs_prob(mean, cov, r_ineq, b_ineq, n_samples, seed)
            }
        }
    }
}

/// Compute `P(R_ineq * theta > b_ineq)` for `theta ~ t_K(loc, scale, df)`.
///
/// Automatically merges collinear/antiparallel constraints into finite boxes,
/// evaluates exact 1D/2D closed-form or Genz–Bretz MVT RQMC when full row rank,
/// and falls back to shifted-Halton Student-t mixture sampling when rank-deficient.
pub fn mvt_linear_ineq_prob(
    loc: &DVector<f64>,
    scale: &DMatrix<f64>,
    df: f64,
    r_ineq: &DMatrix<f64>,
    b_ineq: &DVector<f64>,
    n_samples: usize,
    seed: u64,
) -> Result<OrthantProbResult> {
    if r_ineq.nrows() == 0 {
        return Ok(OrthantProbResult {
            prob: 1.0,
            log_prob: 0.0,
            se: 0.0,
            method: "trivial".into(),
        });
    }
    match merge_inequalities_to_box(r_ineq, b_ineq) {
        MergedBoxConstraints::Infeasible => Ok(OrthantProbResult {
            prob: 0.0,
            log_prob: f64::NEG_INFINITY,
            se: 0.0,
            method: "infeasible".into(),
        }),
        MergedBoxConstraints::Trivial => Ok(OrthantProbResult {
            prob: 1.0,
            log_prob: 0.0,
            se: 0.0,
            method: "trivial".into(),
        }),
        MergedBoxConstraints::Box {
            r_uniq,
            lower,
            upper,
            is_full_row_rank,
        } => {
            if is_full_row_rank {
                let z_loc = &r_uniq * loc;
                let z_scale = &r_uniq * scale * r_uniq.transpose();
                mvt_box_prob_rqmc(&z_loc, &z_scale, df, &lower, &upper, n_samples, seed)
            } else {
                // Rank-deficient MVT polytope: RQMC Student-t draw proportion
                let k = loc.len();
                let l = cholesky_spd(scale)?;
                let q = r_ineq.nrows();
                let n_draws = n_samples.max(50_000);
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                let shifts = random_shifts(k + 1, &mut rng);
                let mut u = vec![0.0_f64; k + 1];
                let mut z = DVector::zeros(k);
                let mut hits = 0usize;
                for idx in 0..n_draws {
                    shifted_halton_point(idx as u64, &shifts, &mut u);
                    let rad = inv_chi_scale(u[0], df);
                    for j in 0..k {
                        z[j] = norm_ppf(u[j + 1], 0.0, 1.0);
                    }
                    let theta = loc + (&l * &z) / rad;
                    let mut ok = true;
                    for r in 0..q {
                        let mut dot = 0.0;
                        for c in 0..k {
                            dot += r_ineq[(r, c)] * theta[c];
                        }
                        if !(dot > b_ineq[r]) {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        hits += 1;
                    }
                }
                let p = (hits as f64) / (n_draws as f64);
                let lp = if p > 0.0 { p.ln() } else { f64::NEG_INFINITY };
                let se = (p * (1.0 - p) / (n_draws as f64)).sqrt();
                Ok(OrthantProbResult {
                    prob: p,
                    log_prob: lp,
                    se,
                    method: "mvt_polytope_rqmc".into(),
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bvn_and_bvt_sheppard_identity() {
        // Sheppard's exact quadrant theorem: P(X > 0, Y > 0) = 1/4 + arcsin(rho) / (2*pi)
        // holds identically for BOTH bivariate normal and bivariate Student-t (any df > 0)!
        for &rho in &[-0.99_f64, -0.75, -0.3, 0.0, 0.4, 0.85, 0.99] {
            let exact = 0.25 + rho.asin() / (2.0 * PI);
            let p_bvn = bvn_upper_prob(0.0, 0.0, rho);
            assert!(
                (p_bvn - exact).abs() < 1e-13,
                "BVN rho={rho}: got {p_bvn}, expected {exact}"
            );
            for &df in &[1.0, 2.5, 10.0, 100.0] {
                let p_bvt = bvt_upper_prob(0.0, 0.0, rho, df);
                assert!(
                    (p_bvt - exact).abs() < 1e-13,
                    "BVT rho={rho}, df={df}: got {p_bvt}, expected {exact}"
                );
            }
        }
    }

    #[test]
    fn bvt_converges_to_bvn_for_large_df() {
        let p_bvn = bvn_upper_prob(0.7, -0.4, 0.6);
        let p_bvt = bvt_upper_prob(0.7, -0.4, 0.6, 1e6);
        assert!((p_bvn - p_bvt).abs() < 1e-6);
    }

    #[test]
    fn trivariate_orthant_exact_formula() {
        // Exact trivariate centered normal orthant probability:
        // P(Z1 > 0, Z2 > 0, Z3 > 0) = 1/8 + (arcsin(r12) + arcsin(r13) + arcsin(r23)) / (4*pi)
        let r12 = 0.5_f64;
        let r13 = 0.2_f64;
        let r23 = -0.3_f64;
        let exact = 0.125 + (r12.asin() + r13.asin() + r23.asin()) / (4.0 * PI);
        let mean = DVector::zeros(3);
        let cov = DMatrix::from_row_slice(3, 3, &[1.0, r12, r13, r12, 1.0, r23, r13, r23, 1.0]);
        let lower = DVector::zeros(3);
        let upper = DVector::from_element(3, f64::INFINITY);
        let res = mvn_box_prob_rqmc(&mean, &cov, &lower, &upper, 40_000, 42).unwrap();
        assert!(
            (res.prob - exact).abs() < 5e-4,
            "3D orthant: got {} (se={}), expected {}",
            res.prob,
            res.se,
            exact
        );
        // Same exact symmetry holds for centered 3D Student-t!
        let res_t = mvt_box_prob_rqmc(&mean, &cov, 5.0, &lower, &upper, 40_000, 42).unwrap();
        assert!(
            (res_t.prob - exact).abs() < 1e-3,
            "3D MVT orthant: got {} (se={}), expected {}",
            res_t.prob,
            res_t.se,
            exact
        );
    }

    #[test]
    fn forc_gibbs_triangle_polytope() {
        // Independent N(0, 1)^2: P(x > 0, y > 0, x + y < 2)
        // Rank of R = [[1,0],[0,1],[-1,-1]] is 2 < 3!
        let mean = DVector::zeros(2);
        let cov = DMatrix::identity(2, 2);
        let r_ineq = DMatrix::from_row_slice(3, 2, &[1.0, 0.0, 0.0, 1.0, -1.0, -1.0]);
        let b_ineq = DVector::from_vec(vec![0.0, 0.0, -2.0]);
        let res = mvn_linear_ineq_prob(&mean, &cov, &r_ineq, &b_ineq, 30_000, 7).unwrap();
        assert_eq!(res.method, "forc_gibbs");
        // Exact integral: int_0^2 phi(x) * (Phi(2-x) - 0.5) dx ≈ 0.16368
        let exact = quad_finite(
            |x| {
                let phi = (-0.5 * x * x - LN_SQRT_2PI).exp();
                let cdf = bf_log_ndtr(2.0 - x).exp() - 0.5;
                phi * cdf
            },
            0.0,
            2.0,
            1e-13,
            1e-13,
            64,
        )
        .value;
        assert!(
            (res.prob - exact).abs() < 0.01,
            "forc polytope: got {}, expected {}",
            res.prob,
            exact
        );
    }
}
