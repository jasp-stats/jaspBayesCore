//! Prior calibration, exact conjugate error-variance Gibbs updates,
//! CGM tree-depth splitting prior, and Linero (2018) DART sparse Dirichlet
//! variable-selection updates.

use std::f64::consts::PI;

use nalgebra::DMatrix;
use rand::Rng;
use rand_distr::{Distribution, Gamma as RandGamma};
use statrs::distribution::{ChiSquared, ContinuousCDF};
use statrs::function::beta::ln_beta;
use statrs::function::gamma::{gamma_lr, ln_gamma};

use crate::error::{BfError, Result};
use crate::math::special::{logsumexp, stirling_corr};

/// Safe `ln Gamma(x)` for all `x > 0`, using `ln Gamma(x + 1) - ln(x)` for tiny `x`.
#[inline]
pub(crate) fn ln_gamma_pos(x: f64) -> f64 {
    if x < 0.5 {
        ln_gamma(x + 1.0) - x.ln()
    } else {
        ln_gamma(x)
    }
}

/// Machine-precision regularized lower incomplete gamma quantile `x` solving `P(a, x) = p`
/// for `a > 0`, `p in (0, 1)`.
fn inv_gamma_lr_exact(a: f64, p: f64) -> Result<f64> {
    if !(a.is_finite() && a > 0.0) {
        return Err(BfError::InvalidInput("gamma shape a must be > 0".into()));
    }
    if !(p.is_finite() && p > 0.0 && p < 1.0) {
        return Err(BfError::InvalidInput(
            "quantile probability must lie strictly in (0, 1)".into(),
        ));
    }

    // Initial guess from statrs ChiSquared (df = 2a) halved.
    let chi = ChiSquared::new(2.0 * a)
        .map_err(|e| BfError::Numerical(format!("ChiSquared init failed: {e}")))?;
    let mut x = (0.5 * chi.inverse_cdf(p)).max(1e-300);

    // Bracket [lo, hi] around the exact root for guaranteed monotonic convergence.
    let mut lo: f64;
    let mut hi = x;
    if gamma_lr(a, x) > p {
        let mut probe = x * 0.5;
        while probe > 1e-300 && gamma_lr(a, probe) > p {
            hi = probe;
            probe *= 0.5;
        }
        lo = probe;
    } else {
        lo = x;
        while gamma_lr(a, hi) < p {
            lo = hi;
            hi *= 2.0;
            if !hi.is_finite() {
                return Err(BfError::Numerical(
                    "ChiSquared quantile bracket overflowed".into(),
                ));
            }
        }
    }

    let lga = ln_gamma_pos(a);
    for _ in 0..32 {
        let f = gamma_lr(a, x) - p;
        if f.abs() <= 1e-15 * p.max(1e-15) {
            break;
        }
        if f < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let log_df = (a - 1.0) * x.ln() - x - lga;
        let df = log_df.exp();
        let next = if df.is_finite() && df > 0.0 {
            let cand = x - f / df;
            if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            }
        } else {
            0.5 * (lo + hi)
        };
        if (next - x).abs() <= 1e-15 * next.abs().max(1e-300) {
            x = next;
            break;
        }
        x = next;
    }
    Ok(x)
}

/// Calibrate the scaled inverse-chi-square scale parameter $\lambda$ for
/// $\sigma^2 \sim \mathrm{Inv}\text{-}\chi^2(\nu, \lambda) \equiv \mathrm{InvGamma}(\nu/2, \nu\lambda/2)$
/// so that $P(\sigma < \hat{\sigma}) = q$ (`sigquant`), matching `BART::wbart`:
///
/// ```text
/// lambda = sigest^2 * qchisq(1 - sigquant, df = sigdf) / sigdf
/// ```
// @method: bart-calibrate-lambda
pub fn bart_calibrate_lambda(sigest: f64, sigdf: f64, sigquant: f64) -> Result<f64> {
    if !(sigest.is_finite() && sigest > 0.0) {
        return Err(BfError::InvalidInput("sigest must be finite and > 0".into()));
    }
    if !(sigdf.is_finite() && sigdf > 0.0) {
        return Err(BfError::InvalidInput("sigdf must be finite and > 0".into()));
    }
    if !(sigquant.is_finite() && sigquant > 0.0 && sigquant < 1.0) {
        return Err(BfError::InvalidInput(
            "sigquant must lie strictly in (0, 1)".into(),
        ));
    }
    let p_lower = 1.0 - sigquant;
    // chi^2(nu) = 2 * Gamma(nu / 2, rate = 1)
    let qchi = 2.0 * inv_gamma_lr_exact(0.5 * sigdf, p_lower)?;
    Ok(sigest * sigest * qchi / sigdf)
}

/// Calibrate the leaf mean prior standard deviation
/// $\tau = \frac{y_{\max} - y_{\min}}{2 k \sqrt{m}}$ (Chipman, George & McCulloch 2010, Eq. 5).
///
/// When $y$ is constant ($y_{\max} = y_{\min}$), returns a tiny positive fallback
/// `1e-6 / (2 * k * sqrt(m))` so all conjugate updates remain strictly finite.
// @method: bart-calibrate-tau
pub fn bart_calibrate_tau(y_min: f64, y_max: f64, k: f64, ntree: usize) -> Result<f64> {
    if !(y_min.is_finite() && y_max.is_finite() && y_max >= y_min) {
        return Err(BfError::InvalidInput(
            "y_min and y_max must be finite with y_max >= y_min".into(),
        ));
    }
    if !(k.is_finite() && k > 0.0) {
        return Err(BfError::InvalidInput("k must be finite and > 0".into()));
    }
    if ntree == 0 {
        return Err(BfError::InvalidInput("ntree must be >= 1".into()));
    }
    let span = y_max - y_min;
    let denom = 2.0 * k * (ntree as f64).sqrt();
    if span <= 0.0 {
        Ok(1e-6 / denom)
    } else {
        Ok(span / denom)
    }
}

/// Estimate initial residual standard deviation $\hat{\sigma}$ for prior calibration:
///
/// - When $0 < p_{\mathrm{eff}} < n - 1$, computes the exact OLS residual SD via thin SVD
///   on the centered active design matrix $\tilde{X}$ and centered response $\tilde{y}$
///   (safely handling collinear / rank-deficient predictors by counting numerical rank $r$
///   and using $\mathrm{df} = n - 1 - r$).
/// - Otherwise ($p_{\mathrm{eff}} = 0$, $p_{\mathrm{eff}} \ge n - 1$, or $\mathrm{df} = 0$),
///   falls back to the sample standard deviation $s_y$ of $y$.
/// - For constant responses ($s_y = 0$) or exact noiseless linear fits, enforces a positive
///   floor so $\lambda > 0$ and the $\mathrm{Inv}\text{-}\chi^2$ prior remains proper.
// @method: bart-estimate-sigma
pub fn estimate_sigma_ols(
    x_train: &[f64],
    n_train: usize,
    n_features: usize,
    active_columns: &[usize],
    y_train: &[f64],
) -> Result<f64> {
    if n_train == 0 || y_train.len() != n_train {
        return Err(BfError::InvalidInput(
            "y_train length must equal n_train > 0".into(),
        ));
    }
    if x_train.len() != n_train * n_features {
        return Err(BfError::InvalidInput(
            "x_train length mismatch in estimate_sigma_ols".into(),
        ));
    }
    if n_train <= 1 {
        return Ok(1e-6);
    }

    let y_mean = y_train.iter().sum::<f64>() / (n_train as f64);
    let y_centered: Vec<f64> = y_train.iter().map(|&v| v - y_mean).collect();
    let ss_tot: f64 = y_centered.iter().map(|&v| v * v).sum();
    let s_y = (ss_tot / ((n_train - 1) as f64)).sqrt();
    if s_y <= 0.0 || !s_y.is_finite() {
        return Ok(1e-6);
    }

    let p_eff = active_columns.len();
    if p_eff == 0 || p_eff >= n_train - 1 {
        return Ok(s_y);
    }

    // Build centered active matrix X_tilde (n_train x p_eff).
    let mut mat = DMatrix::<f64>::zeros(n_train, p_eff);
    for (col_idx, &orig_col) in active_columns.iter().enumerate() {
        let mut mean_c = 0.0;
        for i in 0..n_train {
            mean_c += x_train[i * n_features + orig_col];
        }
        mean_c /= n_train as f64;
        for i in 0..n_train {
            mat[(i, col_idx)] = x_train[i * n_features + orig_col] - mean_c;
        }
    }

    // Thin SVD of X_tilde: X_tilde = U * S * V^T (U is n_train x p_eff).
    let svd = mat.svd(true, false);
    let Some(u) = svd.u else {
        return Ok(s_y);
    };
    let s_vals = svd.singular_values;
    let s_max = s_vals.iter().copied().fold(0.0_f64, f64::max);
    if s_max <= 0.0 || !s_max.is_finite() {
        return Ok(s_y);
    }
    let tol = (n_train.max(p_eff) as f64) * f64::EPSILON * 100.0 * s_max;

    let mut rank = 0usize;
    let mut ss_proj = 0.0_f64;
    for k in 0..s_vals.len() {
        if s_vals[k] > tol {
            rank += 1;
            let mut dot = 0.0;
            for i in 0..n_train {
                dot += u[(i, k)] * y_centered[i];
            }
            ss_proj += dot * dot;
        }
    }

    if n_train <= 1 + rank {
        return Ok(s_y);
    }
    let df = (n_train - 1 - rank) as f64;
    let rss = (ss_tot - ss_proj).max(0.0);
    let sig_ols = (rss / df).sqrt();
    if sig_ols.is_finite() && sig_ols > 1e-12 * s_y {
        Ok(sig_ols)
    } else {
        Ok((1e-6 * s_y).max(1e-6))
    }
}

/// Chipman, George & McCulloch (1998, 2010) tree splitting probability at depth $d$:
///
/// ```text
/// P(split | depth = d) = base * (1 + d)^(-power)
/// ```
// @method: bart-split-prior
#[inline]
pub fn tree_split_prior(depth: u16, base: f64, power: f64) -> f64 {
    base * ((1.0 + depth as f64).powf(-power))
}

/// Exact conjugate Inverse-Gamma Gibbs draw for $\sigma^2$ given weighted residual sum of squares
/// $\mathrm{RSS}_w = \sum_{i=1}^n w_i r_i^2$:
///
/// ```text
/// sigma^2 | r ~ InvGamma(shape = (nu + n) / 2, rate = (nu * lambda + RSS_w) / 2)
/// ```
// @method: bart-sigma-gibbs
pub fn sample_sigma2_posterior<R: Rng + ?Sized>(
    nu: f64,
    lambda: f64,
    n_obs: usize,
    weighted_rss: f64,
    rng: &mut R,
) -> f64 {
    let shape = 0.5 * (nu + n_obs as f64);
    let rate = 0.5 * (nu * lambda + weighted_rss.max(0.0));
    // rand_distr::Gamma::new(shape, scale = 1.0) draws G ~ Gamma(shape, rate=1),
    // so rate / G ~ InvGamma(shape, rate).
    let gamma = RandGamma::new(shape, 1.0).expect("InvGamma posterior shape must be > 0");
    let g = gamma.sample(rng).max(1e-300);
    (rate / g).max(1e-300)
}

/// Underflow-safe draw of $\ln G$ where $G \sim \mathrm{Gamma}(\alpha, \text{rate} = 1)$ for any $\alpha > 0$.
///
/// For $\alpha < 1$, uses the exact representation $G \stackrel{d}{=} G' U^{1/\alpha}$ with
/// $G' \sim \mathrm{Gamma}(\alpha + 1, 1)$ and $U \sim \mathrm{Uniform}(0, 1)$, yielding
/// $\ln G = \ln G' + \ln(U) / \alpha$ with zero floating-point underflow even at $\alpha = 10^{-4}$.
#[inline]
fn sample_log_gamma_unit<R: Rng + ?Sized>(alpha: f64, rng: &mut R) -> f64 {
    let a = alpha.max(1e-12);
    if a >= 1.0 {
        let g = RandGamma::new(a, 1.0)
            .expect("Gamma shape >= 1")
            .sample(rng)
            .max(1e-300);
        g.ln()
    } else {
        let g_plus = RandGamma::new(a + 1.0, 1.0)
            .expect("Gamma shape > 1")
            .sample(rng)
            .max(1e-300);
        let u: f64 = rng.gen::<f64>().clamp(1e-300, 1.0 - f64::EPSILON);
        g_plus.ln() + u.ln() / a
    }
}

/// Underflow-free log-space Dirichlet draw for DART variable selection (Linero 2018):
///
/// ```text
/// s | c, theta ~ Dirichlet(theta / p + c_1, ..., theta / p + c_p)
/// ```
///
/// Returns `(log_s, s)` where `log_s` contains exact finite log-probabilities $\ln s_j$
/// (avoiding $-\infty$ underflow when $\theta / p \ll 1$) and `s` contains normalized
/// probabilities summing to 1.
// @method: bart-dart-dirichlet
pub fn sample_log_dirichlet<R: Rng + ?Sized>(
    theta: f64,
    var_counts: &[usize],
    rng: &mut R,
) -> (Vec<f64>, Vec<f64>) {
    let p = var_counts.len();
    if p == 0 {
        return (Vec::new(), Vec::new());
    }
    if p == 1 {
        return (vec![0.0], vec![1.0]);
    }
    let alpha0 = theta / (p as f64);
    let mut log_g = Vec::with_capacity(p);
    for &c in var_counts {
        log_g.push(sample_log_gamma_unit(alpha0 + c as f64, rng));
    }
    let lse = logsumexp(&log_g);
    let mut log_s = Vec::with_capacity(p);
    let mut s = Vec::with_capacity(p);
    let mut sum_s = 0.0;
    for &lg in &log_g {
        let ls = lg - lse;
        log_s.push(ls);
        let prob = ls.exp();
        s.push(prob);
        sum_s += prob;
    }
    if sum_s > 0.0 && sum_s.is_finite() {
        for prob in &mut s {
            *prob /= sum_s;
        }
    } else {
        let inv_p = 1.0 / (p as f64);
        s.fill(inv_p);
    }
    (log_s, s)
}

/// Exact cancellation-free evaluation of $\ln\Gamma(\theta) - p\ln\Gamma(\theta / p)$ for
/// $\theta > 0$ and $p \ge 1$.
///
/// For $\theta / p \ge 10$, uses Stirling's series correction [`stirling_corr`] so the
/// $O(\theta \ln \theta)$ and $O(\theta)$ terms cancel analytically.
#[inline]
pub(crate) fn log_dirichlet_norm_sym(theta: f64, p: usize) -> f64 {
    let pf = p as f64;
    let alpha = theta / pf;
    if alpha >= 10.0 {
        let ln_2pi = (2.0 * PI).ln();
        theta * pf.ln()
            + 0.5 * (pf - 1.0) * theta.ln()
            - 0.5 * pf * pf.ln()
            - 0.5 * (pf - 1.0) * ln_2pi
            + stirling_corr(theta)
            - pf * stirling_corr(alpha)
    } else {
        ln_gamma_pos(theta) - pf * ln_gamma_pos(alpha)
    }
}

/// Exact Linero (2018) DART log joint posterior (density in $\theta > 0$) for the Dirichlet
/// concentration hyperparameter $\theta$ under the Beta-prime hyperprior
/// $\frac{\theta}{\theta + \rho} \sim \mathrm{Beta}(a, b)$ given $\ln s = (\ln s_1, \dots, \ln s_p)$:
///
/// ```text
/// ln p(s | theta) + ln p(theta)
///   = ln Gamma(theta) - p ln Gamma(theta / p) + (theta / p - 1) sum_j ln s_j
///     - ln B(a, b) + b ln rho + (a - 1) ln theta - (a + b) ln(theta + rho)
/// ```
// @method: bart-dart-theta
pub fn dart_theta_log_posterior(
    theta: f64,
    log_s: &[f64],
    a: f64,
    b: f64,
    rho: f64,
) -> Result<f64> {
    let p = log_s.len();
    if p == 0 {
        return Err(BfError::InvalidInput("log_s must be non-empty".into()));
    }
    if !(theta.is_finite() && theta > 0.0) {
        return Err(BfError::InvalidInput("theta must be finite and > 0".into()));
    }
    if !(a.is_finite() && a > 0.0 && b.is_finite() && b > 0.0 && rho.is_finite() && rho > 0.0) {
        return Err(BfError::InvalidInput(
            "DART hyperparameters a, b, rho must be finite and > 0".into(),
        ));
    }
    if log_s.iter().any(|v| !v.is_finite()) {
        return Err(BfError::InvalidInput("log_s must contain finite values".into()));
    }

    let sum_log_s: f64 = log_s.iter().sum();
    let log_lik = log_dirichlet_norm_sym(theta, p) + (theta / (p as f64) - 1.0) * sum_log_s;
    let log_prior = -ln_beta(a, b) + b * rho.ln() + (a - 1.0) * theta.ln()
        - (a + b) * (theta + rho).ln();
    Ok(log_lik + log_prior)
}

/// Exact univariate slice sampler (Neal 2003) for the DART concentration parameter $\theta > 0$
/// operating on the unconstrained log-odds coordinate $z = \ln(\theta / \rho) \in (-\infty, \infty)$
/// with Jacobian $|\mathrm{d}\theta / \mathrm{d}z| = \theta$.
pub fn sample_dart_theta_slice<R: Rng + ?Sized>(
    current_theta: f64,
    log_s: &[f64],
    a: f64,
    b: f64,
    rho: f64,
    rng: &mut R,
) -> f64 {
    let p = log_s.len();
    if p <= 1 {
        return current_theta;
    }
    let pf = p as f64;
    let sum_log_s: f64 = log_s.iter().sum();

    // Target log density in z = ln(theta / rho):
    // ln p(z | s) = ln Gamma(theta) - p ln Gamma(theta / p) + (theta / p) sum_log_s
    //               + a * ln u + b * ln(1 - u) + const,
    // where u = 1 / (1 + e^-z), 1 - u = 1 / (1 + e^z).
    let log_target_z = |z: f64| -> f64 {
        if !z.is_finite() || !(-40.0..=40.0).contains(&z) {
            return f64::NEG_INFINITY;
        }
        let theta = rho * z.exp();
        if !theta.is_finite() || theta <= 1e-18 {
            return f64::NEG_INFINITY;
        }
        // Stable log(u) = -softplus(-z), log(1 - u) = -softplus(z)
        let log_u = if z >= 0.0 {
            -(-z).exp().ln_1p()
        } else {
            z - z.exp().ln_1p()
        };
        let log_1mu = if z >= 0.0 {
            -z - (-z).exp().ln_1p()
        } else {
            -z.exp().ln_1p()
        };
        let val =
            log_dirichlet_norm_sym(theta, p) + (theta / pf) * sum_log_s + a * log_u + b * log_1mu;
        if val.is_finite() {
            val
        } else {
            f64::NEG_INFINITY
        }
    };

    let z0 = (current_theta.max(1e-12) / rho).ln().clamp(-30.0, 30.0);
    let f0 = log_target_z(z0);
    if !f0.is_finite() {
        return rho;
    }

    // Draw log slice height: y = f0 - Exp(1)
    let u_exp: f64 = rng.gen::<f64>().clamp(1e-300, 1.0 - f64::EPSILON);
    let log_y = f0 + u_exp.ln();

    // Stepping-out procedure (width w = 1.5 in log-theta space)
    let w = 1.5;
    let u_pos: f64 = rng.gen();
    let mut left = (z0 - w * u_pos).max(-35.0);
    let mut right = (left + w).min(35.0);

    let max_steps = 32;
    let mut j_left = rng.gen_range(0..max_steps);
    let mut k_right = max_steps - 1 - j_left;
    while j_left > 0 && left > -35.0 && log_target_z(left) > log_y {
        left = (left - w).max(-35.0);
        j_left -= 1;
    }
    while k_right > 0 && right < 35.0 && log_target_z(right) > log_y {
        right = (right + w).min(35.0);
        k_right -= 1;
    }

    // Shrinkage loop
    for _ in 0..128 {
        let z_prop = left + rng.gen::<f64>() * (right - left);
        if log_target_z(z_prop) >= log_y {
            return (rho * z_prop.exp()).clamp(1e-12, 1e12);
        }
        if z_prop < z0 {
            left = z_prop;
        } else {
            right = z_prop;
        }
        if (right - left) < 1e-12 {
            break;
        }
    }
    current_theta
}
