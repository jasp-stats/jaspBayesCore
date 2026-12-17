//! Core special functions, log-space utilities, probability distributions,
//! and exact log-space noncentral Student-t PDF.

use std::f64::consts::{LN_2, PI, SQRT_2};

use statrs::distribution::{Beta as StatrsBeta, ContinuousCDF, Normal, StudentsT};
use statrs::function::beta::{beta_reg, ln_beta};
use statrs::function::erf::erfc;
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

/// Underflow-free `ln(Phi(z))` (standard normal log-CDF) accurate across all `z in R`.
#[inline]
pub fn log_ndtr(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z > 8.0 {
        let q = 0.5 * erfc(z / SQRT_2);
        if q == 0.0 {
            let z2 = z * z;
            let corr = 1.0 - 1.0 / z2 + 3.0 / (z2 * z2);
            let q_asym = (-0.5 * z2 - LN_SQRT_2PI - z.ln()).exp() * corr;
            return (-q_asym).ln_1p();
        }
        return (-q).ln_1p();
    }
    if z >= -25.0 {
        let p = 0.5 * erfc(-z / SQRT_2);
        if p > 0.0 {
            return p.ln();
        }
    }
    // Asymptotic continued-fraction/Mills series for z < -25 (zero underflow)
    let inv_z2 = 1.0 / (z * z);
    // Asymptotic expansion: 1 - 1/z^2 + 3/z^4 - 15/z^6 + 105/z^8 - 945/z^10
    let series = 1.0
        + inv_z2 * (-1.0 + inv_z2 * (3.0 + inv_z2 * (-15.0 + inv_z2 * (105.0 - 945.0 * inv_z2))));
    -0.5 * z * z - LN_SQRT_2PI - (-z).ln() + series.max(1e-12).ln()
}

/// Log-CDF `ln P(X <= x)` for `X ~ Normal(mean, sd)`.
#[inline]
pub fn log_norm_cdf(x: f64, mean: f64, sd: f64) -> f64 {
    log_ndtr((x - mean) / sd)
}

/// Log-SF `ln P(X > x)` for `X ~ Normal(mean, sd)`.
#[inline]
pub fn log_norm_sf(x: f64, mean: f64, sd: f64) -> f64 {
    log_ndtr(-(x - mean) / sd)
}

/// Log-space inverse normal CDF given `log_p <= 0`, handling extreme tails cleanly.
#[inline]
pub fn log_norm_ppf(log_p: f64, mean: f64, sd: f64) -> f64 {
    if log_p >= 0.0 {
        return f64::INFINITY;
    }
    if log_p == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if log_p > -30.0 {
        let p = log_p.exp();
        if p >= 1e-15 && p <= 1.0 - 1e-15 {
            return norm_ppf(p, mean, sd);
        }
    }
    // Asymptotic init for extreme left tail log_p <= -30, then Newton in log-space
    let t = (-2.0 * log_p).max(1.0);
    let mut z = -(t - (PI * t).ln()).max(1.0).sqrt();
    for _ in 0..8 {
        let cur = log_ndtr(z);
        let diff = cur - log_p;
        if diff.abs() < 1e-12 {
            break;
        }
        let log_slope = (-0.5 * z * z - LN_SQRT_2PI) - cur;
        let step = diff / log_slope.exp();
        z -= step.clamp(-5.0, 5.0);
    }
    mean + sd * z
}

/// Lower-tail continued fraction for `ln I_x(a, b)` valid without cancellation when `x <= (a+1)/(a+b+2)`.
fn log_pbeta_cf_lower(x: f64, a: f64, b: f64) -> f64 {
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < 1e-300 {
        d = 1e-300;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=2500 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < 1e-300 {
            d = 1e-300;
        }
        c = 1.0 + aa / c;
        if c.abs() < 1e-300 {
            c = 1e-300;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < 1e-300 {
            d = 1e-300;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < 1e-300 {
            c = 1e-300;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            break;
        }
    }
    a * x.ln() + b * (-x).ln_1p() - ln_beta(a, b) - a.ln() + h.ln()
}

/// Underflow-free regularized incomplete beta log-CDF `ln I_x(a, b)` matching R `pbeta(x, a, b, log.p = TRUE)`.
pub fn log_pbeta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if x >= 1.0 {
        return 0.0;
    }
    if x <= (a + 1.0) / (a + b + 2.0) {
        log_pbeta_cf_lower(x, a, b)
    } else {
        let log_q = log_pbeta_cf_lower(1.0 - x, b, a);
        if log_q >= 0.0 {
            f64::NEG_INFINITY
        } else {
            log1mexp(-log_q)
        }
    }
}

/// Underflow-free log upper-tail `ln(1 - I_x(a, b)) = ln I_{1-x}(b, a)`.
#[inline]
pub fn log_pbeta_upper(x: f64, a: f64, b: f64) -> f64 {
    log_pbeta(1.0 - x, b, a)
}

/// Invert `ln I_x(a, b) == log_p` on `x in (0, 1)` without 1e-15 probability clamping.
pub fn inv_log_beta_cdf(log_p: f64, a: f64, b: f64) -> f64 {
    if log_p >= 0.0 {
        return 1.0;
    }
    if log_p == f64::NEG_INFINITY {
        return 0.0;
    }
    if log_p > -32.0 {
        let p = log_p.exp();
        if p >= 1e-14 && p <= 1.0 - 1e-14 {
            if let Ok(dist) = StatrsBeta::new(a, b) {
                return dist.inverse_cdf(p);
            }
        }
    }
    // Bisection in logit space u = ln(x / (1 - x))
    let mut lo = -80.0_f64;
    let mut hi = 80.0_f64;
    let logit_to_x = |u: f64| -> f64 {
        if u >= 0.0 {
            1.0 / (1.0 + (-u).exp())
        } else {
            let e = u.exp();
            e / (1.0 + e)
        }
    };
    while log_pbeta(logit_to_x(lo), a, b) > log_p && lo > -1e5 {
        lo *= 2.0;
    }
    while log_pbeta(logit_to_x(hi), a, b) < log_p && hi < 1e5 {
        hi *= 2.0;
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let xm = logit_to_x(mid);
        if (hi - lo) < 1e-13 {
            return xm;
        }
        if log_pbeta(xm, a, b) < log_p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    logit_to_x(0.5 * (lo + hi))
}

/// Student-t CDF for arbitrary location, scale, df (used by `regression/mod.rs` BMA mixture CI).
#[inline]
pub fn t_cdf_scaled(x: f64, location: f64, scale: f64, df: f64) -> f64 {
    t_cdf((x - location) / scale, df)
}

#[allow(dead_code)]
#[inline]
fn _keep_beta_reg_imported(a: f64, b: f64, x: f64) -> f64 {
    beta_reg(a, b, x)
}
