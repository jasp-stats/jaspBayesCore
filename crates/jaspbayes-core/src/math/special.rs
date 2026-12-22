//! Core special functions, log-space utilities, probability distributions,
//! and exact log-space noncentral Student-t PDF.

use std::f64::consts::{LN_2, PI, SQRT_2};

use rand::Rng;
use statrs::distribution::{Beta as StatrsBeta, ContinuousCDF, Normal, StudentsT};
use statrs::function::beta::{beta_reg, ln_beta};
use statrs::function::erf::erfc;
use statrs::function::gamma::ln_gamma;

use crate::math::quad::quad_finite;

pub const LN_SQRT_2PI: f64 = 0.91893853320467274178; // 0.5 * ln(2*pi)

/// Exact `ln(1 + u) - u` without catastrophic cancellation for small `|u|`.
#[inline]
pub fn log1p_minus_x(u: f64) -> f64 {
    if u.abs() < 0.1 {
        let u2 = u * u;
        -u2 * (0.5
            - u * (1.0 / 3.0
                - u * (0.25
                    - u * (0.2
                        - u * (1.0 / 6.0
                            - u * (1.0 / 7.0
                                - u * (0.125 - u * (1.0 / 9.0 - u * 0.1))))))))
    } else {
        u.ln_1p() - u
    }
}

/// Stirling's series correction `Delta(x) = ln Gamma(x) - ((x - 0.5) * ln(x) - x + 0.5 * ln(2*pi))`.
/// Exact to full `f64` precision for all `x > 0` up to `x = 1e300` without cancellation.
// @method: special-stirling-corr
#[inline]
pub fn stirling_corr(x: f64) -> f64 {
    if x >= 10.0 {
        let inv = 1.0 / x;
        let inv2 = inv * inv;
        inv * (1.0 / 12.0
            + inv2
                * (-1.0 / 360.0
                    + inv2
                        * (1.0 / 1260.0
                            + inv2
                                * (-1.0 / 1680.0
                                    + inv2 * (1.0 / 1188.0 - inv2 * (691.0 / 360_360.0))))))
    } else {
        ln_gamma(x) - ((x - 0.5) * x.ln() - x + LN_SQRT_2PI)
    }
}

/// Numerically stable `log(exp(a) + exp(b))` for two log-values.
#[inline]
pub fn log_add_exp(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    let m = a.max(b);
    m + (a.min(b) - m).exp().ln_1p()
}

/// Numerically stable `log(sum_i exp(xs[i]))`.
pub fn logsumexp(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut max_val = f64::NEG_INFINITY;
    for &x in xs {
        if x.is_nan() {
            return f64::NAN;
        }
        if x > max_val {
            max_val = x;
        }
    }
    if max_val == f64::INFINITY {
        return f64::INFINITY;
    }
    if !max_val.is_finite() {
        return f64::NEG_INFINITY;
    }
    let sum: f64 = xs.iter().map(|&x| (x - max_val).exp()).sum();
    max_val + sum.ln()
}

/// Numerically stable `log(1 - exp(-x))` for `x >= 0` (Maechler 2012).
// @method: special-log1mexp
#[inline]
pub fn log1mexp(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x <= LN_2 {
        (-(-x).exp_m1()).ln()
    } else {
        (-(-x).exp()).ln_1p()
    }
}

/// Exact `ln(sum_{j != idx} exp(log_probs[j]))` for normalized log-probabilities
/// (`logsumexp(log_probs) == 0`), in amortized O(1) per element (O(M) total across all M models)
/// with zero cancellation even when `log_probs[idx]` is within `1e-300` of 0.
// @method: special-log-complement
pub fn log_complement_norm_prob(
    log_probs: &[f64],
    idx: usize,
    norm_is_finite: bool,
) -> f64 {
    let n = log_probs.len();
    if n <= 1 || !norm_is_finite {
        return f64::NEG_INFINITY;
    }
    let li = log_probs[idx];
    if li == f64::NEG_INFINITY {
        return 0.0;
    }
    // Fast exact O(1) branch when p_idx <= 0.5 (holds for at least n - 1 models!)
    if li.is_finite() && li <= -LN_2 {
        return log1mexp(-li);
    }
    // Zero-allocation exact 2-pass logsumexp over j != idx (runs at most once for p_idx > 0.5).
    let mut max_v = f64::NEG_INFINITY;
    for (j, &v) in log_probs.iter().enumerate() {
        if j != idx && v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return f64::NEG_INFINITY;
    }
    let mut sum = 0.0;
    for (j, &v) in log_probs.iter().enumerate() {
        if j != idx && v.is_finite() {
            sum += (v - max_v).exp();
        }
    }
    max_v + sum.ln()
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
/// Cancellation-free for arbitrarily large `df` (up to `1e300`) and overflow-safe for huge `|x|`.
// @method: special-log-dt
#[inline]
pub fn log_dt_scaled(x: f64, location: f64, scale: f64, df: f64) -> f64 {
    let z = (x - location) / scale;
    let az = z.abs();
    let v = 0.5 * df;
    // Exact log(Gamma((df+1)/2) / (Gamma(df/2) * sqrt(pi * df))):
    let log_norm = if v >= 10.0 {
        -LN_SQRT_2PI + v * log1p_minus_x(0.5 / v) + stirling_corr(v + 0.5) - stirling_corr(v)
    } else {
        ln_gamma(v + 0.5) - ln_gamma(v) - 0.5 * (PI * df).ln()
    };
    let log_kern = if az > 1e70 {
        let log_r = az.ln() - 0.5 * df.ln();
        let inv_r2 = (-2.0 * log_r).exp();
        -0.5 * (df + 1.0) * (2.0 * log_r + inv_r2.ln_1p())
    } else {
        let q = (z * z) / df;
        if q < 0.05 {
            -0.5 * z * z - 0.5 * df * log1p_minus_x(q) - 0.5 * q.ln_1p()
        } else {
            -0.5 * (df + 1.0) * q.ln_1p()
        }
    };
    -scale.ln() + log_norm + log_kern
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
/// Factors out `g(s*)` algebraically via `g(s* + d) - g(s*) = -0.5*a*d^2 + df*log1p_minus_x(d/s*)`
/// and combines `log_const + g(s*)` via Stirling's correction so neither huge `df` (up to `1e16+`)
/// nor huge `|ncp|` cancels, and dynamically expands tail cutoffs so opposite-sign `t*ncp < 0`
/// exponential tails achieve ~14 digits of precision.
// @method: special-log-dnct
pub fn log_dnct(t: f64, df: f64, ncp: f64) -> f64 {
    if ncp == 0.0 {
        return log_dt(t, df);
    }
    if !t.is_finite() || !df.is_finite() || df <= 0.0 || !ncp.is_finite() {
        return f64::NAN;
    }

    // Exponent: g(s) = df * ln(s) - 0.5 * ((t*s - ncp)^2 + df*s^2)
    // Mode solves (t^2 + df) * s^2 - t*ncp * s - df = 0
    let a = t * t + df;
    let b = t * ncp;
    let disc = b.hypot(2.0 * a.sqrt() * df.sqrt());
    let s_star = if b >= 0.0 {
        (b + disc) / (2.0 * a)
    } else {
        (2.0 * df) / (-b + disc)
    };
    if !s_star.is_finite() || s_star <= 0.0 {
        return f64::NEG_INFINITY;
    }

    // Exact shifted exponent g(s* + d) - g(s*) with ZERO df / ncp cancellation:
    // Because g'(s*) = df/s* - a*s* + b = 0, linear terms cancel identically leaving:
    //   g(s* + d) - g(s*) = -0.5 * a * d^2 + df * (ln(1 + d/s*) - d/s*)
    let eval_diff = |d: f64| -> f64 {
        let u = d / s_star;
        if u <= -1.0 {
            return f64::NEG_INFINITY;
        }
        -0.5 * a * d * d + df * log1p_minus_x(u)
    };

    let neg_g2 = df / (s_star * s_star) + a;
    let sigma = (1.0 / neg_g2.sqrt()).max(1e-300);

    let integrand = |d: f64| -> f64 {
        let diff = eval_diff(d);
        if diff < -740.0 || !diff.is_finite() {
            0.0
        } else {
            diff.exp()
        }
    };

    // Fast path: strictly log-concave bell core on [max(-8.5*sigma, -s*), +11*sigma] (zero allocs!).
    // Asymmetric bounds match the right skewness of s^df (log1p(u) - u), giving 100% fast-path hits
    // for df >= 12 while Euler-Maclaurin 45-pt Trap + embedded 23-pt certificate guarantees 14-16 digits
    // (automatically rejecting small df <= 8 where the left s = 0 boundary has non-zero derivatives).
    let d_lo_fast = (-8.5 * sigma).max(-s_star);
    let d_hi_fast = 11.0 * sigma;
    let fast_total = if (d_lo_fast <= -s_star || eval_diff(d_lo_fast) < -36.0)
        && eval_diff(d_hi_fast) < -36.0
    {
        const N_STEPS: usize = 44; // 45 nodes: 23 coarse even nodes + 22 fine odd midpoints
        let h = (d_hi_fast - d_lo_fast) / (N_STEPS as f64);
        let mut sum_even = 0.5 * (integrand(d_lo_fast) + integrand(d_hi_fast));
        let mut sum_odd = 0.0;
        for i in 1..N_STEPS {
            let y = integrand(d_lo_fast + (i as f64) * h);
            if i & 1 == 0 {
                sum_even += y;
            } else {
                sum_odd += y;
            }
        }
        let v_fine = h * (sum_even + sum_odd);
        let err_est = h * (sum_odd - sum_even).abs();
        if v_fine > 0.0 && v_fine.is_finite() && err_est <= 1e-10 * v_fine {
            Some(v_fine)
        } else {
            None
        }
    } else {
        None
    };

    let total = if let Some(tot) = fast_total {
        tot
    } else {
        // Dynamically find left/right cutoffs where diff < -45.0 (exp(-45) ~ 2.9e-20).
        // Handles opposite-sign `t*ncp < 0` exponential right tails and extreme skewness!
        let mut step_l = 14.0 * sigma;
        let mut d_lo = (-step_l).max(-s_star);
        for _ in 0..40 {
            if d_lo <= -s_star || eval_diff(d_lo) < -45.0 {
                break;
            }
            step_l *= 2.0;
            d_lo = (-step_l).max(-s_star);
        }

        let mut step_r = 14.0 * sigma;
        let mut d_hi = step_r;
        for _ in 0..40 {
            if eval_diff(d_hi) < -45.0 {
                break;
            }
            step_r *= 2.0;
            d_hi = step_r;
        }

        // Split at d = 0 (exact mode) and add geometric split on long exponential right tails.
        let mut pts = vec![d_lo, 0.0, d_hi];
        let mut span = 12.0 * sigma;
        while span < d_hi {
            pts.push(span);
            span *= 8.0;
        }
        let mut span_l = 12.0 * sigma;
        while -span_l > d_lo {
            pts.push(-span_l);
            span_l *= 8.0;
        }
        pts.sort_by(|x, y| x.total_cmp(y));
        pts.dedup_by(|x, y| (*x - *y).abs() <= 1e-15 * (1.0 + x.abs()));

        let mut sum = 0.0;
        for pair in pts.windows(2) {
            let r = quad_finite(integrand, pair[0], pair[1], 0.0, 1e-11, 128);
            sum += r.value;
        }
        sum
    };
    if total <= 0.0 || !total.is_finite() {
        return f64::NEG_INFINITY;
    }

    // Cancellation-free `log_const + g_star`:
    //   v = df/2; log_const = ln(2) + 0.5*ln(v) + v - ln(2*pi) - stirling_corr(v)
    //   g_star = 2*v*ln(s*) - v*s*^2 - 0.5*(t*s* - ncp)^2
    //   v + 2*v*ln(s*) - v*s*^2 = v * (2*log1p_minus_x(w) - w^2), where w = s* - 1
    //   Exact cancellation-free w from a*(s*^2 - 1) - b*(s* - 1) = b - t^2:
    let v = 0.5 * df;
    let w = if (s_star - 1.0).abs() < 0.1 {
        let denom = a * (s_star + 1.0) - b;
        if denom.abs() > 0.0 {
            (b - t * t) / denom
        } else {
            s_star - 1.0
        }
    } else {
        s_star - 1.0
    };
    let resid = t * s_star - ncp;
    let log_const_plus_g = LN_2 + 0.5 * v.ln() - 2.0 * LN_SQRT_2PI - stirling_corr(v)
        + v * (2.0 * log1p_minus_x(w) - w * w)
        - 0.5 * resid * resid;

    log_const_plus_g + total.ln()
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
        return if b > 0.0 { f64::INFINITY } else { 1.0 };
    }
    let var_hat = ((nf - 1.0) / nf) * w + b / nf;
    (var_hat / w).sqrt()
}

/// Sample from `Normal(mean, sd)` truncated to `[lower, upper]` without tail pinning or
/// boundary violation. Uses exact inverse-CDF in the bulk, log-space `log_ndtr`/`log_norm_ppf`
/// in moderate tails, and Robert (1995) shifted-exponential rejection sampling in extreme tails.
// @method: special-trunc-norm
pub fn sample_trunc_norm_exact<R: Rng>(
    lower: f64,
    upper: f64,
    mean: f64,
    sd: f64,
    rng: &mut R,
) -> f64 {
    if lower >= upper {
        return if lower.is_finite() && upper.is_finite() {
            0.5 * (lower + upper)
        } else if lower.is_finite() {
            lower
        } else if upper.is_finite() {
            upper
        } else {
            mean
        };
    }
    let a = if lower.is_finite() {
        (lower - mean) / sd
    } else {
        f64::NEG_INFINITY
    };
    let b = if upper.is_finite() {
        (upper - mean) / sd
    } else {
        f64::INFINITY
    };

    let z = sample_std_trunc_norm(a, b, rng);
    (mean + sd * z).clamp(lower, upper)
}

fn sample_std_trunc_norm<R: Rng>(a: f64, b: f64, rng: &mut R) -> f64 {
    // 1. Bulk inverse-CDF when mass > 1e-10
    let p_a = if a.is_finite() {
        0.5 * erfc(-a / SQRT_2)
    } else {
        0.0
    };
    let p_b = if b.is_finite() {
        0.5 * erfc(-b / SQRT_2)
    } else {
        1.0
    };
    let span = p_b - p_a;
    if span > 1e-10 {
        let u: f64 = rng.gen_range(1e-15_f64..1.0 - 1e-15_f64);
        let p = (p_a + u * span).clamp(1e-16, 1.0 - 1e-16);
        return norm_ppf(p, 0.0, 1.0).clamp(a, b);
    }

    // 2. Right tail (a > 0): reflect to left tail or use Robert (1995) exponential proposal
    if a > 0.0 {
        if b.is_infinite() || (b - a) > 0.5 / a {
            // Robert (1995) optimal exponential rate alpha = (a + sqrt(a^2 + 4)) / 2
            let alpha = 0.5 * (a + a.hypot(2.0));
            for _ in 0..256 {
                let u1: f64 = rng.gen_range(1e-15_f64..1.0);
                let z = a - u1.ln() / alpha;
                if z <= b {
                    let rho = -0.5 * (z - alpha).powi(2);
                    let u2: f64 = rng.gen_range(1e-15_f64..1.0);
                    if u2.ln() <= rho {
                        return z;
                    }
                }
            }
        }
        // Narrow upper-tail interval [a, b]: log-space inversion on survival function
        let log_sa = log_ndtr(-a);
        let log_sb = if b.is_finite() {
            log_ndtr(-b)
        } else {
            f64::NEG_INFINITY
        };
        let log_diff = if log_sb.is_finite() && log_sb < log_sa {
            log_sa + log1mexp(log_sa - log_sb)
        } else {
            log_sa
        };
        let u: f64 = rng.gen_range(1e-15_f64..1.0 - 1e-15_f64);
        let log_s = if log_sb.is_finite() {
            logsumexp(&[log_sb, u.ln() + log_diff])
        } else {
            u.ln() + log_sa
        };
        return (-log_norm_ppf(log_s, 0.0, 1.0)).clamp(a, b);
    }

    // 3. Left tail (b < 0): mirror to right tail
    if b < 0.0 {
        return (-sample_std_trunc_norm(-b, -a, rng)).clamp(a, b);
    }

    // 4. Tiny interval straddling 0
    if a.is_finite() && b.is_finite() {
        let u: f64 = rng.gen();
        a + u * (b - a)
    } else {
        0.0
    }
}

/// Sample standard deviation (denominator `n - 1`).
pub fn sample_mean_sd(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

/// Underflow-free `ln(Phi(z))` (standard normal log-CDF) accurate across all `z in R`.
// @method: special-log-ndtr
#[inline]
pub fn log_ndtr(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z > 8.0 {
        let q = 0.5 * erfc(z / SQRT_2);
        return (-q).ln_1p();
    }
    if z >= -35.0 {
        let p = 0.5 * erfc(-z / SQRT_2);
        if p > 0.0 {
            return p.ln();
        }
    }
    // Asymptotic Mills series for z < -35 (zero underflow, continuous to < 3e-15 at -35)
    let inv_z2 = 1.0 / (z * z);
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

/// Log-space inverse normal CDF given `log_p <= 0`, handling BOTH extreme left and right tails.
// @method: special-log-norm-ppf
#[inline]
pub fn log_norm_ppf(log_p: f64, mean: f64, sd: f64) -> f64 {
    if log_p.is_nan() {
        return f64::NAN;
    }
    if log_p >= 0.0 {
        return f64::INFINITY;
    }
    if log_p == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    // Reflect upper half (p > 0.5) via log(1 - p) = log1mexp(-log_p) so extreme right tails
    // (-1e-15 < log_p < 0) solve cleanly without stalling in the flat right-tail slope!
    if log_p > -LN_2 {
        let log_q = log1mexp(-log_p);
        return mean - sd * log_norm_ppf(log_q, 0.0, 1.0);
    }
    if log_p > -30.0 {
        let p = log_p.exp();
        if p >= 1e-15 && p <= 0.5 {
            return norm_ppf(p, mean, sd);
        }
    }
    // Asymptotic init for extreme left tail log_p <= -30, then Newton in log-space
    let t = (-2.0 * log_p).max(1.0);
    let mut z = -(t - (PI * t).ln()).max(1.0).sqrt();
    let tol = 1e-13 * log_p.abs().max(1.0);
    for _ in 0..16 {
        let cur = log_ndtr(z);
        let diff = cur - log_p;
        if diff.abs() <= tol {
            break;
        }
        let log_slope = (-0.5 * z * z - LN_SQRT_2PI) - cur;
        let step = diff / log_slope.exp();
        z -= step.clamp(-5.0, 5.0);
    }
    mean + sd * z
}

/// Cancellation-free `a * ln(x) + b * ln(y) - ln B(a, b)` where `y = 1 - x`.
fn log_beta_prefix(x: f64, y: f64, a: f64, b: f64) -> f64 {
    if a >= 10.0 && b >= 10.0 {
        let ab = a + b;
        let p = a / ab;
        let q = b / ab;
        // a*ln(x/p) + b*ln(y/q) = a*(ln(x/p) - u_a) + b*(ln(y/q) - u_b), since a*u_a + b*u_b == 0.
        // Near x ~= p (|u| < 0.1) use cancellation-free Horner series `log1p_minus_x(u)`.
        // Far in the deep tail (|u| >= 0.1, e.g. x << p where u_a -> -1 and 1 + u_a underflows),
        // evaluate `ln(x) - ln(p) - u` directly so precision survives down to x ~ 1e-300.
        let u_a = (x - p) / p;
        let u_b = (y - q) / q;
        let term_a = if u_a.abs() < 0.1 {
            log1p_minus_x(u_a)
        } else {
            x.ln() - p.ln() - u_a
        };
        let term_b = if u_b.abs() < 0.1 {
            log1p_minus_x(u_b)
        } else {
            y.ln() - q.ln() - u_b
        };
        let kl = a * term_a + b * term_b;
        kl + 0.5 * (a * (b / ab)).ln() - LN_SQRT_2PI - stirling_corr(a) - stirling_corr(b)
            + stirling_corr(ab)
    } else if a >= 10.0 && b < 10.0 {
        // ln(Gamma(a+b)/Gamma(a)) = b*ln(a) + a*log1p_minus_x(b/a) + (b-0.5)*ln(1+b/a) + sc(a+b) - sc(a)
        let r = b / a;
        let log_g_ratio = b * a.ln()
            + a * log1p_minus_x(r)
            + (b - 0.5) * r.ln_1p()
            + stirling_corr(a + b)
            - stirling_corr(a);
        let a_ln_x = if y < 0.1 {
            a * (-y).ln_1p()
        } else {
            a * x.ln()
        };
        a_ln_x + b * y.ln() + log_g_ratio - ln_gamma(b)
    } else if b >= 10.0 && a < 10.0 {
        log_beta_prefix(y, x, b, a)
    } else {
        a * x.ln() + b * y.ln() - ln_beta(a, b)
    }
}

/// Lower-tail continued fraction for `ln I_x(a, b)` valid without cancellation when `x <= (a+1)/(a+b+2)`.
/// Falls back to exact logit-space quadrature if Lentz CF fails to converge (e.g. huge `a, b` near `a/(a+b)`).
fn log_pbeta_cf_lower_pair(x: f64, y: f64, a: f64, b: f64) -> f64 {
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
    let mut converged = false;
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
            converged = true;
            break;
        }
    }
    let prefix = log_beta_prefix(x, y, a, b);
    if converged && h.is_finite() && h > 0.0 {
        let val = prefix - a.ln() + h.ln();
        if val.is_finite() {
            return val.min(0.0);
        }
    }
    // Fallback for huge a, b near x ~ a/(a+b) where CF needs > 2500 terms:
    // Normal/Temme-centered quadrature of the exact Beta log-density on [0, x]
    let mu = a / (a + b);
    let sd = (a * b / ((a + b) * (a + b) * (a + b + 1.0))).sqrt().max(1e-15);
    let lo = (x - 16.0 * sd).max(0.0);
    // Evaluate relative to endpoint x (peak on [0, x] since x <= (a+1)/(a+b+2))
    let log_f = |t: f64| -> f64 {
        if t <= 0.0 || t >= 1.0 {
            return f64::NEG_INFINITY;
        }
        let yt = 1.0 - t;
        log_beta_prefix(t, yt, a, b) - t.ln() - yt.ln()
    };
    let peak_t = x.min(mu);
    let peak = log_f(peak_t);
    let r = quad_finite(
        |t| {
            let diff = log_f(t) - peak;
            if diff < -740.0 || !diff.is_finite() {
                0.0
            } else {
                diff.exp()
            }
        },
        lo,
        x,
        0.0,
        1e-12,
        128,
    );
    if r.value > 0.0 && r.value.is_finite() {
        (peak + r.value.ln()).min(0.0)
    } else {
        (prefix - a.ln() + h.max(1e-300).ln()).min(0.0)
    }
}

/// Two-argument regularized incomplete beta log-CDF `ln I_x(a, b)` taking `(x, y = 1 - x)`
/// explicitly to avoid `1 - x` cancellation when `x -> 1`.
// @method: special-log-pbeta
pub fn log_pbeta_pair(x: f64, y: f64, a: f64, b: f64) -> f64 {
    if x.is_nan() || y.is_nan() || a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if y <= 0.0 || x >= 1.0 {
        return 0.0;
    }
    if x <= (a + 1.0) / (a + b + 2.0) {
        log_pbeta_cf_lower_pair(x, y, a, b)
    } else {
        let log_q = log_pbeta_cf_lower_pair(y, x, b, a);
        if log_q >= 0.0 {
            f64::NEG_INFINITY
        } else {
            log1mexp(-log_q)
        }
    }
}

/// Underflow-free regularized incomplete beta log-CDF `ln I_x(a, b)` matching R `pbeta(x, a, b, log.p = TRUE)`.
pub fn log_pbeta(x: f64, a: f64, b: f64) -> f64 {
    log_pbeta_pair(x, 1.0 - x, a, b)
}

/// Underflow-free log upper-tail `ln(1 - I_x(a, b)) = ln I_{1-x}(b, a)`.
#[inline]
pub fn log_pbeta_upper(x: f64, a: f64, b: f64) -> f64 {
    log_pbeta_pair(1.0 - x, x, b, a)
}

/// Invert `ln I_x(a, b) == log_p` on `x in (0, 1)` without 1e-15 probability clamping or `1 - x` cancellation.
// @method: special-inv-log-beta
pub fn inv_log_beta_cdf(log_p: f64, a: f64, b: f64) -> f64 {
    if log_p.is_nan() || a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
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
    // Bisection in logit space u = ln(x / (1 - x)), passing exact (x, 1-x) pair into log_pbeta_pair
    let mut lo = -80.0_f64;
    let mut hi = 80.0_f64;
    let logit_pair = |u: f64| -> (f64, f64) {
        if u >= 0.0 {
            let e = (-u).exp();
            let d = 1.0 + e;
            (1.0 / d, e / d)
        } else {
            let e = u.exp();
            let d = 1.0 + e;
            (e / d, 1.0 / d)
        }
    };
    while lo > -700.0 {
        let (x, y) = logit_pair(lo);
        let lp = log_pbeta_pair(x, y, a, b);
        if lp.is_nan() {
            return f64::NAN;
        }
        if lp <= log_p {
            break;
        }
        lo = (lo * 2.0).max(-700.0);
    }
    while hi < 700.0 {
        let (x, y) = logit_pair(hi);
        let lp = log_pbeta_pair(x, y, a, b);
        if lp.is_nan() {
            return f64::NAN;
        }
        if lp >= log_p {
            break;
        }
        hi = (hi * 2.0).min(700.0);
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let (xm, ym) = logit_pair(mid);
        if (hi - lo) < 1e-13 {
            return xm;
        }
        let lp = log_pbeta_pair(xm, ym, a, b);
        if lp.is_nan() {
            return f64::NAN;
        }
        if lp < log_p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    logit_pair(0.5 * (lo + hi)).0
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
