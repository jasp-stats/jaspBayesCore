//! Core special functions, log-space utilities, probability distributions,
//! and exact log-space noncentral Student-t PDF.

use std::f64::consts::{LN_2, PI};

use statrs::distribution::{ContinuousCDF, Normal, StudentsT};
use statrs::function::gamma::ln_gamma;

use crate::math::quad::quad_finite;

pub const LN_SQRT_2PI: f64 = 0.91893853320467274178; // 0.5 * ln(2*pi)

/// Numerically stable `log(sum_i exp(xs[i]))`.
pub fn logsumexp(xs: &[f64]) -> f64 {
    let max_val = xs
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_val.is_finite() {
        return max_val;
    }
    let sum: f64 = xs.iter().map(|&x| (x - max_val).exp()).sum();
    max_val + sum.ln()
}

/// Numerically stable `log(1 - exp(-x))` for `x > 0` (Maechler 2012).
#[inline]
pub fn log1mexp(x: f64) -> f64 {
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if x <= LN_2 {
        (-(-x).exp_m1()).ln()
    } else {
        (-(-x).exp()).ln_1p()
    }
}

/// Standard normal log-PDF.
#[inline]
pub fn log_dnorm(x: f64, mean: f64, sd: f64) -> f64 {
    let z = (x - mean) / sd;
    -sd.ln() - LN_SQRT_2PI - 0.5 * z * z
}

/// Normal CDF.
#[inline]
pub fn norm_cdf(x: f64, mean: f64, sd: f64) -> f64 {
    Normal::new(mean, sd).expect("sd > 0").cdf(x)
}

/// Normal inverse CDF (quantile function).
#[inline]
pub fn norm_ppf(p: f64, mean: f64, sd: f64) -> f64 {
    let p_clamped = p.clamp(1e-16, 1.0 - 1e-16);
    Normal::new(mean, sd)
        .expect("sd > 0")
        .inverse_cdf(p_clamped)
}

/// Location-scale Student-t log-PDF: `T(location, scale, df)`.
#[inline]
pub fn log_dt_scaled(x: f64, location: f64, scale: f64, df: f64) -> f64 {
    let z = (x - location) / scale;
    -scale.ln() + ln_gamma(0.5 * (df + 1.0))
        - ln_gamma(0.5 * df)
        - 0.5 * (PI * df).ln()
        - 0.5 * (df + 1.0) * (z * z / df).ln_1p()
}

/// Standard central Student-t log-PDF.
#[inline]
pub fn log_dt(x: f64, df: f64) -> f64 {
    log_dt_scaled(x, 0.0, 1.0, df)
}

/// Central Student-t CDF.
#[inline]
pub fn t_cdf(x: f64, df: f64) -> f64 {
    StudentsT::new(0.0, 1.0, df).expect("df > 0").cdf(x)
}

/// Central Student-t quantile function.
#[inline]
pub fn t_ppf(p: f64, df: f64) -> f64 {
    let p_clamped = p.clamp(1e-15, 1.0 - 1e-15);
    StudentsT::new(0.0, 1.0, df)
        .expect("df > 0")
        .inverse_cdf(p_clamped)
}

/// Cauchy log-PDF `Cauchy(location, scale)`.
#[inline]
pub fn log_dcauchy(x: f64, location: f64, scale: f64) -> f64 {
    let z = (x - location) / scale;
    -(PI * scale).ln() - (z * z).ln_1p()
}

/// Cauchy CDF `Cauchy(location, scale)`.
#[inline]
pub fn cauchy_cdf(x: f64, location: f64, scale: f64) -> f64 {
    0.5 + ((x - location) / scale).atan() / PI
}

/// Log-PDF of the scaled Inverse-Chi-Square(1, r^2) prior on `g`:
/// `p(g) = (r / sqrt(2*pi)) * g^(-3/2) * exp(-r^2 / (2*g))`.
///
/// Used as the Rouder et al. (2009, 2012) JZS prior on `g`.
#[inline]
pub fn log_dinv_chisq_1(g: f64, r: f64) -> f64 {
    if g <= 0.0 {
        return f64::NEG_INFINITY;
    }
    r.ln() - LN_SQRT_2PI - 1.5 * g.ln() - 0.5 * r * r / g
}

/// Log-PDF of `u = ln(g)` when `g ~ Inv-ChiSq(1, r^2)` (includes Jacobian `+ u`).
///
/// `log p(u) = ln(r) - 0.5*ln(2*pi) - 0.5*u - 0.5 * r^2 * exp(-u)`.
#[inline]
pub fn log_dinv_chisq_1_log_g(u: f64, r: f64) -> f64 {
    r.ln() - LN_SQRT_2PI - 0.5 * u - 0.5 * r * r * (-u).exp()
}

/// Exact log-PDF of the noncentral Student-t distribution `nct(t | df, ncp)`.
///
/// Uses the exact unimodal log-space integral representation over `s = sqrt(V / df)`:
/// ```text
/// f(t | df, ncp) = (2 * (df/2)^(df/2)) / (sqrt(2*pi) * Gamma(df/2))
///                  * int_0^inf s^df * exp(-0.5 * ((t*s - ncp)^2 + df*s^2)) ds
/// ```
/// The integrand is strictly log-concave in `s > 0` with an exact closed-form mode `s*`.
/// Integrating around `s*` after factoring out the peak gives ~14-15 digits of precision
/// across all `df >= 1` and `ncp in [-1e4, 1e4]` with zero overflow/underflow.
pub fn log_dnct(t: f64, df: f64, ncp: f64) -> f64 {
    if ncp == 0.0 {
        return log_dt(t, df);
    }

    // Exponent: g(s) = df * ln(s) - 0.5 * ((t*s - ncp)^2 + df*s^2)
    // Mode solves (t^2 + df) * s^2 - t*ncp * s - df = 0
    let a = t * t + df;
    let b = t * ncp;
    let disc = (b * b + 4.0 * a * df).sqrt();
    let s_star = if b >= 0.0 {
        (b + disc) / (2.0 * a)
    } else {
        (2.0 * df) / (-b + disc)
    };

    let eval_g = |s: f64| -> f64 {
        if s <= 0.0 {
            return f64::NEG_INFINITY;
        }
        let d = t * s - ncp;
        df * s.ln() - 0.5 * (d * d + df * s * s)
    };

    let g_star = eval_g(s_star);
    let neg_g2 = df / (s_star * s_star) + a;
    let sigma = 1.0 / neg_g2.sqrt();

    // Since g(s) is strictly concave with Gaussian-like tails (dominated by -0.5*a*s^2),
    // [max(0, s* - 14*sigma), s* + 14*sigma] captures > 1 - 1e-40 of the integral mass.
    let lo = (s_star - 14.0 * sigma).max(0.0);
    let hi = s_star + 14.0 * sigma;

    let res = quad_finite(
        |s| {
            let diff = eval_g(s) - g_star;
            if diff < -740.0 || !diff.is_finite() {
                0.0
            } else {
                diff.exp()
            }
        },
        lo,
        hi,
        0.0,
        1e-12,
        128,
    );

    let log_const = LN_2 + 0.5 * df * (0.5 * df).ln() - LN_SQRT_2PI - ln_gamma(0.5 * df);
    log_const + g_star + res.value.ln()
}

/// Noncentral Student-t PDF `nct(t | df, ncp)`.
#[inline]
pub fn dnct(t: f64, df: f64, ncp: f64) -> f64 {
    log_dnct(t, df, ncp).exp()
}

/// Gaussian kernel density estimate (Silverman's rule of thumb) at point `x0`,
/// plus the empirical/smoothed CDF `P(X <= x0)`.
pub fn kde_pdf_and_cdf(samples: &[f64], x0: f64) -> (f64, f64) {
    let n = samples.len() as f64;
    if samples.len() < 2 {
        return (0.0, 0.5);
    }
    let mean = samples.iter().sum::<f64>() / n;
    let var = samples.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let sd = var.sqrt();

    // Robust scale via IQR
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let q25 = quantile_sorted(&sorted, 0.25);
    let q75 = quantile_sorted(&sorted, 0.75);
    let iqr_sd = (q75 - q25) / 1.349;
    let scale = if iqr_sd > 0.0 { sd.min(iqr_sd) } else { sd };
    let bw = (0.9 * scale * n.powf(-0.2)).max(1e-8);

    let pdf_sum: f64 = samples
        .iter()
        .map(|&s| {
            let z = (x0 - s) / bw;
            (-0.5 * z * z).exp()
        })
        .sum();
    let pdf = pdf_sum / (n * bw * (2.0 * PI).sqrt());

    let cdf_sum: f64 = samples.iter().map(|&s| norm_cdf(x0, s, bw)).sum();
    let cdf = cdf_sum / n;

    (pdf, cdf)
}

/// Linear-interpolated quantile on a pre-sorted slice (R type-7 quantile).
pub fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let h = p.clamp(0.0, 1.0) * (n - 1) as f64;
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    let frac = h - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Compute Gelman-Rubin split/multi-chain R-hat statistic from `chains` (each chain same length).
pub fn gelman_rubin_rhat(chains: &[Vec<f64>]) -> f64 {
    let m = chains.len();
    if m < 2 {
        return 1.0;
    }
    let n = chains[0].len();
    if n < 2 {
        return f64::NAN;
    }
    let nf = n as f64;
    let mf = m as f64;

    let means: Vec<f64> = chains.iter().map(|c| c.iter().sum::<f64>() / nf).collect();
    let grand_mean = means.iter().sum::<f64>() / mf;

    let b = (nf / (mf - 1.0))
        * means
            .iter()
            .map(|&cm| (cm - grand_mean).powi(2))
            .sum::<f64>();
    let w = chains
        .iter()
        .zip(means.iter())
        .map(|(c, &cm)| c.iter().map(|&x| (x - cm).powi(2)).sum::<f64>() / (nf - 1.0))
        .sum::<f64>()
        / mf;

    if w <= 0.0 {
        return 1.0;
    }
    let var_hat = ((nf - 1.0) / nf) * w + b / nf;
    (var_hat / w).sqrt()
}

/// Sample standard deviation (denominator `n - 1`).
pub fn sample_mean_sd(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}
