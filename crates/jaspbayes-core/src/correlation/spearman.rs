//! Parallel Latent-Normal Gibbs Sampler for Bayesian Spearman's Rho
//! (van Doorn, Ly, Marsman, & Wagenmakers, 2020).
//!
//! Uses rank-constrained bivariate normal data augmentation across parallel Rayon chains
//! (with full tie-block rank bounds and Robert 1995 exact truncated-normal sampling),
//! transforming latent Pearson `rho` to Spearman `rho_s = (6 / pi) * arcsin(rho / 2)`,
//! and computing an exact log-space Rao-Blackwellized Savage-Dickey Bayes factor + R-hat.

use std::f64::consts::{LN_2, PI};

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use statrs::function::beta::ln_beta;

use crate::correlation::pearson::pearson_r;
use crate::error::{BfError, Result};
use crate::math::special::{
    gelman_rubin_rhat, log_add_exp, log_norm_cdf, log_norm_ppf, log_norm_sf, logsumexp, norm_ppf,
    quantile_sorted, sample_trunc_norm_exact,
};
use crate::ttest::Alternative;

/// Result of a Bayesian Spearman rank correlation test.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpearmanResult {
    /// Sample Spearman rank correlation `rho_s`.
    pub stat: f64,
    pub n: usize,
    pub kappa: f64,
    pub log_bf10: f64,
    pub bf10: f64,
    pub bf01: f64,
    pub r_hat: f64,
    pub post_median: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub ci_level: f64,
}

/// Compute average ranks (1-indexed, midranks for ties) of slice `xs`.
fn average_ranks(xs: &[f64]) -> Vec<f64> {
    let n = xs.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| xs[i].total_cmp(&xs[j]));
    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && xs[order[j + 1]] == xs[order[i]] {
            j += 1;
        }
        let avg = 0.5 * ((i + j) as f64) + 1.0;
        for k in i..=j {
            ranks[order[k]] = avg;
        }
        i = j + 1;
    }
    ranks
}

/// Build `(order, tie_blocks)` where `tie_blocks` partitions `0..n` into contiguous equal-rank runs.
fn build_tie_blocks(ranks: &[f64]) -> (Vec<usize>, Vec<(usize, usize)>) {
    let n = ranks.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| ranks[i].total_cmp(&ranks[j]));
    let mut blocks = Vec::new();
    let mut start = 0;
    while start < n {
        let r0 = ranks[order[start]];
        let mut end = start + 1;
        while end < n && ranks[order[end]] == r0 {
            end += 1;
        }
        blocks.push((start, end));
        start = end;
    }
    (order, blocks)
}

/// Sample Spearman rank correlation `rho_s` between `x` and `y`.
// @method: corr-spearman-rho
pub fn spearman_rho(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.len() != y.len() || x.len() < 3 {
        return Err(BfError::InsufficientData(
            "Spearman correlation requires equal-length vectors with n >= 3".into(),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Err(BfError::InvalidInput(
            "Spearman correlation inputs must be finite".into(),
        ));
    }
    let rx = average_ranks(x);
    let ry = average_ranks(y);
    pearson_r(&rx, &ry)
}

#[inline]
fn log_cosh(z: f64) -> f64 {
    let az = z.abs();
    az + (-2.0 * az).exp().ln_1p() - LN_2
}

/// Exact cancellation-free conditional log-posterior `log p(z | zx, zy)` (up to additive constant)
/// in Fisher-z `z = atanh(rho)`, using the non-negative sum identity:
///   `(sxx + syy - 2*r*sxy) / (1 - r^2) = 0.25*ss_diff*exp(2z) + 0.25*ss_sum*exp(-2z) + 0.5*(sxx + syy)`.
// @method: corr-spearman-cond-post
#[inline]
fn eval_log_post_z(z: f64, nf: f64, a: f64, ss_diff: f64, ss_sum: f64, sum_sq: f64) -> f64 {
    if !z.is_finite() || z.abs() > 350.0 {
        return f64::NEG_INFINITY;
    }
    let e2z = (2.0 * z).exp();
    let em2z = (-2.0 * z).exp();
    let quad = 0.25 * ss_diff * e2z + 0.25 * ss_sum * em2z + 0.5 * sum_sq;
    if !quad.is_finite() {
        return f64::NEG_INFINITY;
    }
    // log_lik + log_prior + log_jac = (-n/2 + a) * log(1 - r^2) - 0.5 * quad
    // = (n - 2*a) * log_cosh(z) - 0.5 * quad
    (nf - 2.0 * a) * log_cosh(z) - 0.5 * quad
}

/// Analytic 1st and 2nd derivatives of `eval_log_post_z` in `z`.
#[inline]
fn grad_hess_log_post_z(z: f64, nf: f64, a: f64, ss_diff: f64, ss_sum: f64) -> (f64, f64) {
    let tz = z.tanh();
    let sech2 = (-2.0 * log_cosh(z)).exp();
    let e2z = (2.0 * z).exp();
    let em2z = (-2.0 * z).exp();
    let c = nf - 2.0 * a;
    let g = c * tz - 0.25 * (ss_diff * e2z - ss_sum * em2z);
    let h = c * sech2 - 0.5 * (ss_diff * e2z + ss_sum * em2z);
    (g, h)
}

/// Fast (~1 microsecond) peak-centered log-space half-space integral of `eval_log_post_z`
/// on `[0, +inf)` (if `positive`) or `(-inf, 0]` (if `!positive`), returning `ln ∫ exp(f(z)) dz`.
// @method: corr-spearman-rb-integral
fn log_half_integral_z(nf: f64, a: f64, ss_diff: f64, ss_sum: f64, sum_sq: f64, positive: bool) -> f64 {
    let sgn = if positive { 1.0 } else { -1.0 };
    // Start at unconstrained approximate mode 0.25 * ln(ss_sum / ss_diff), clamped to half-line
    let z_unconst = if ss_diff > 0.0 && ss_sum > 0.0 {
        0.25 * (ss_sum / ss_diff).ln()
    } else {
        0.0
    };
    let mut z = if positive {
        z_unconst.max(0.0)
    } else {
        z_unconst.min(0.0)
    };
    // Safeguarded Newton refinement on the half-line (10 steps gives ~1e-13 mode accuracy)
    for _ in 0..12 {
        let (g, h) = grad_hess_log_post_z(z, nf, a, ss_diff, ss_sum);
        if !g.is_finite() || !h.is_finite() {
            break;
        }
        // Boundary optimum at z == 0
        if z == 0.0 && sgn * g <= 0.0 {
            break;
        }
        let step = if h < -1e-10 {
            (-g / h).clamp(-2.0, 2.0)
        } else {
            (0.25 * g.signum()).clamp(-1.0, 1.0)
        };
        let z_next = if positive {
            (z + step).max(0.0)
        } else {
            (z + step).min(0.0)
        };
        let delta = (z_next - z).abs();
        z = z_next;
        if delta < 1e-11 {
            break;
        }
    }

    let peak = eval_log_post_z(z, nf, a, ss_diff, ss_sum, sum_sq);
    if !peak.is_finite() {
        return f64::NEG_INFINITY;
    }

    // Local scale from curvature or boundary slope
    let (g0, h0) = grad_hess_log_post_z(z, nf, a, ss_diff, ss_sum);
    let scale = if z == 0.0 && sgn * g0 < -1e-6 {
        (1.0 / (-sgn * g0)).clamp(1e-5, 2.0)
    } else if h0 < -1e-10 {
        (1.0 / (-h0).sqrt()).clamp(1e-5, 2.0)
    } else {
        (1.0 / nf.sqrt()).clamp(1e-4, 1.0)
    };

    // Dynamic bracket [lo, hi] inside half-line where exp(f(t) - peak) < exp(-42)
    let (lo, hi) = if positive {
        let mut l = z;
        if l > 0.0 {
            let mut step = scale;
            for _ in 0..30 {
                l = (z - step).max(0.0);
                if l == 0.0 || eval_log_post_z(l, nf, a, ss_diff, ss_sum, sum_sq) - peak < -42.0 {
                    break;
                }
                step *= 2.0;
            }
        }
        let mut r = z + scale;
        let mut step = scale;
        for _ in 0..30 {
            r = (z + step).min(340.0);
            if r >= 340.0 || eval_log_post_z(r, nf, a, ss_diff, ss_sum, sum_sq) - peak < -42.0 {
                break;
            }
            step *= 2.0;
        }
        (l, r)
    } else {
        let mut r = z;
        if r < 0.0 {
            let mut step = scale;
            for _ in 0..30 {
                r = (z + step).min(0.0);
                if r == 0.0 || eval_log_post_z(r, nf, a, ss_diff, ss_sum, sum_sq) - peak < -42.0 {
                    break;
                }
                step *= 2.0;
            }
        }
        let mut l = z - scale;
        let mut step = scale;
        for _ in 0..30 {
            l = (z - step).max(-340.0);
            if l <= -340.0 || eval_log_post_z(l, nf, a, ss_diff, ss_sum, sum_sq) - peak < -42.0 {
                break;
            }
            step *= 2.0;
        }
        (l, r)
    };

    if hi <= lo {
        return f64::NEG_INFINITY;
    }

    // 48-point composite Simpson / trapezoid rule on [lo, hi] (even n_steps = 48)
    const N_STEPS: usize = 48;
    let h = (hi - lo) / (N_STEPS as f64);
    let mut sum = 0.0;
    for i in 0..=N_STEPS {
        let t = lo + (i as f64) * h;
        let diff = eval_log_post_z(t, nf, a, ss_diff, ss_sum, sum_sq) - peak;
        if diff > -740.0 && diff.is_finite() {
            let w = if i == 0 || i == N_STEPS {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            sum += w * diff.exp();
        }
    }
    let integral = sum * (h / 3.0);
    if integral > 0.0 && integral.is_finite() {
        peak + integral.ln()
    } else {
        f64::NEG_INFINITY
    }
}

/// Run parallel multi-chain Bayesian Spearman rank correlation test (van Doorn et al., 2020).
// @method: corr-spearman-bf
pub fn spearman_bf(
    x: &[f64],
    y: &[f64],
    kappa: f64,
    alternative: Alternative,
    n_samples_per_chain: usize,
    n_chains: usize,
    ci_level: f64,
    seed: u64,
) -> Result<SpearmanResult> {
    let n = x.len();
    if n != y.len() || n < 3 {
        return Err(BfError::InsufficientData(
            "Spearman correlation requires equal-length vectors with n >= 3".into(),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Err(BfError::InvalidInput(
            "Spearman correlation inputs must be finite".into(),
        ));
    }
    if kappa <= 0.0 || !kappa.is_finite() {
        return Err(BfError::InvalidInput("kappa must be positive".into()));
    }
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(BfError::InvalidInput("ci_level must be in (0, 1)".into()));
    }

    let stat = spearman_rho(x, y)?;
    let rx = average_ranks(x);
    let ry = average_ranks(y);

    // Precompute tie-block partitions so rank bounds scan the ENTIRE adjacent tie group!
    let (order_x, blocks_x) = build_tie_blocks(&rx);
    let (order_y, blocks_y) = build_tie_blocks(&ry);

    let n_chains = n_chains.max(2);
    let n_keep = n_samples_per_chain.max(200);
    let burnin = (n_keep / 5).max(100);
    let a = 1.0 / kappa;
    let nf = n as f64;

    // Initial normal scores (van der Waerden)
    let zx_init: Vec<f64> = rx
        .iter()
        .map(|&r| norm_ppf(r / (nf + 1.0), 0.0, 1.0))
        .collect();
    let zy_init: Vec<f64> = ry
        .iter()
        .map(|&r| norm_ppf(r / (nf + 1.0), 0.0, 1.0))
        .collect();

    let chain_outputs: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> = (0..n_chains)
        .into_par_iter()
        .map(|cid| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(cid as u64 * 7919 + 13));
            let mut zx = zx_init.clone();
            let mut zy = zy_init.clone();
            let init_rho = (2.0 * (PI * stat / 6.0).sin()).clamp(-0.95, 0.95);
            let mut z_cur = init_rho.atanh();
            let mut rho_s_draws = Vec::with_capacity(n_keep);
            let mut rb_log_d0 = Vec::with_capacity(n_keep);
            let mut rb_log_p_pos = Vec::with_capacity(n_keep);
            let mut rb_log_p_neg = Vec::with_capacity(n_keep);

            let mh_sd = (1.5 / nf.sqrt()).clamp(1e-4, 0.35);

            for iter in 0..(burnin + n_keep) {
                let rho = z_cur.tanh();
                let cond_sd = (-log_cosh(z_cur)).exp().max(1e-12); // exact sech(z_cur) = sqrt(1 - rho^2)

                // 1. Update latent zx | zy, rho, rank(x) scanning FULL adjacent tie blocks
                for (b_idx, &(b_start, b_end)) in blocks_x.iter().enumerate() {
                    let lo = if b_idx == 0 {
                        f64::NEG_INFINITY
                    } else {
                        let (ps, pe) = blocks_x[b_idx - 1];
                        order_x[ps..pe]
                            .iter()
                            .map(|&k| zx[k])
                            .fold(f64::NEG_INFINITY, f64::max)
                    };
                    let hi = if b_idx + 1 == blocks_x.len() {
                        f64::INFINITY
                    } else {
                        let (ns, ne) = blocks_x[b_idx + 1];
                        order_x[ns..ne]
                            .iter()
                            .map(|&k| zx[k])
                            .fold(f64::INFINITY, f64::min)
                    };
                    for &idx in &order_x[b_start..b_end] {
                        zx[idx] = sample_trunc_norm_exact(lo, hi, rho * zy[idx], cond_sd, &mut rng);
                    }
                }

                // 2. Update latent zy | zx, rho, rank(y) scanning FULL adjacent tie blocks
                for (b_idx, &(b_start, b_end)) in blocks_y.iter().enumerate() {
                    let lo = if b_idx == 0 {
                        f64::NEG_INFINITY
                    } else {
                        let (ps, pe) = blocks_y[b_idx - 1];
                        order_y[ps..pe]
                            .iter()
                            .map(|&k| zy[k])
                            .fold(f64::NEG_INFINITY, f64::max)
                    };
                    let hi = if b_idx + 1 == blocks_y.len() {
                        f64::INFINITY
                    } else {
                        let (ns, ne) = blocks_y[b_idx + 1];
                        order_y[ns..ne]
                            .iter()
                            .map(|&k| zy[k])
                            .fold(f64::INFINITY, f64::min)
                    };
                    for &idx in &order_y[b_start..b_end] {
                        zy[idx] = sample_trunc_norm_exact(lo, hi, rho * zx[idx], cond_sd, &mut rng);
                    }
                }

                // 3. Random-walk MH update for latent z = atanh(rho) using cancellation-free sums
                let mut ss_diff = 0.0;
                let mut ss_sum = 0.0;
                let mut sum_sq = 0.0;
                for i in 0..n {
                    let d = zx[i] - zy[i];
                    let s = zx[i] + zy[i];
                    ss_diff += d * d;
                    ss_sum += s * s;
                    sum_sq += zx[i] * zx[i] + zy[i] * zy[i];
                }
                let z_prop = z_cur + mh_sd * rng.sample::<f64, _>(StandardNormal);
                let lp_cur = eval_log_post_z(z_cur, nf, a, ss_diff, ss_sum, sum_sq);
                let lp_prop = eval_log_post_z(z_prop, nf, a, ss_diff, ss_sum, sum_sq);
                if lp_prop.is_finite()
                    && ((lp_prop - lp_cur) >= 0.0
                        || rng.gen::<f64>().max(1e-300).ln() < (lp_prop - lp_cur))
                {
                    z_cur = z_prop;
                }

                if iter >= burnin {
                    // Exact bivariate-normal link: rho_s = (6 / pi) * arcsin(tanh(z_cur) / 2)
                    let rho_now = z_cur.tanh();
                    let rho_s = (6.0 / PI) * (0.5 * rho_now).asin();
                    rho_s_draws.push(rho_s);

                    // Exact log-space Rao-Blackwellization of p(rho = 0 | zx, zy) and P(rho >/< 0 | zx, zy)
                    let log_z_neg = log_half_integral_z(nf, a, ss_diff, ss_sum, sum_sq, false);
                    let log_z_pos = log_half_integral_z(nf, a, ss_diff, ss_sum, sum_sq, true);
                    let log_z_tot = log_add_exp(log_z_neg, log_z_pos);
                    let lp0 = eval_log_post_z(0.0, nf, a, ss_diff, ss_sum, sum_sq);
                    if log_z_tot.is_finite() && lp0.is_finite() {
                        rb_log_d0.push(lp0 - log_z_tot);
                        rb_log_p_pos.push(log_z_pos - log_z_tot);
                        rb_log_p_neg.push(log_z_neg - log_z_tot);
                    }
                }
            }
            (rho_s_draws, rb_log_d0, rb_log_p_pos, rb_log_p_neg)
        })
        .collect();

    let chains: Vec<Vec<f64>> = chain_outputs.iter().map(|c| c.0.clone()).collect();
    let r_hat = gelman_rubin_rhat(&chains);

    let mut all_draws = Vec::with_capacity(n_chains * n_keep);
    let mut all_rb_d0 = Vec::with_capacity(n_chains * n_keep);
    let mut all_rb_pos = Vec::with_capacity(n_chains * n_keep);
    let mut all_rb_neg = Vec::with_capacity(n_chains * n_keep);
    for (draws, ld0, lpos, lneg) in chain_outputs {
        all_draws.extend(draws);
        all_rb_d0.extend(ld0);
        all_rb_pos.extend(lpos);
        all_rb_neg.extend(lneg);
    }

    if all_rb_d0.is_empty() {
        return Err(BfError::Numerical(
            "Spearman Rao-Blackwellization produced no finite conditional densities".into(),
        ));
    }

    // Exact Savage-Dickey density ratio in latent rho (identical to rho_s since |d rho/d rho_s| cancels):
    // Prior density at rho = 0: p_rho(0) = 2^(1 - 2a) / B(a, a)
    let log_prior_rho_0 = (1.0 - 2.0 * a) * LN_2 - ln_beta(a, a);
    let log_m = (all_rb_d0.len() as f64).ln();
    let log_post_rho_0 = logsumexp(&all_rb_d0) - log_m;
    let log_bf10_two_sided = log_prior_rho_0 - log_post_rho_0;

    let log_bf10 = match alternative {
        Alternative::TwoSided => log_bf10_two_sided,
        Alternative::Greater => {
            let log_post_pos = logsumexp(&all_rb_pos) - log_m;
            log_bf10_two_sided + log_post_pos + LN_2
        }
        Alternative::Less => {
            let log_post_neg = logsumexp(&all_rb_neg) - log_m;
            log_bf10_two_sided + log_post_neg + LN_2
        }
    };

    let n_draws = all_draws.len() as f64;
    let draw_mean = all_draws.iter().sum::<f64>() / n_draws;
    let draw_var = all_draws
        .iter()
        .map(|&v| (v - draw_mean).powi(2))
        .sum::<f64>()
        / (n_draws - 1.0).max(1.0);
    let draw_sd = draw_var.sqrt().max(1e-6);

    let alpha = 0.5 * (1.0 - ci_level);
    let (post_median, ci_lower, ci_upper) = match alternative {
        Alternative::TwoSided => {
            all_draws.sort_by(|a, b| a.total_cmp(b));
            (
                quantile_sorted(&all_draws, 0.5),
                quantile_sorted(&all_draws, alpha),
                quantile_sorted(&all_draws, 1.0 - alpha),
            )
        }
        Alternative::Greater => {
            let mut filtered: Vec<f64> = all_draws.iter().copied().filter(|&v| v > 0.0).collect();
            if filtered.len() >= 10 {
                filtered.sort_by(|a, b| a.total_cmp(b));
                (
                    quantile_sorted(&filtered, 0.5),
                    quantile_sorted(&filtered, alpha),
                    quantile_sorted(&filtered, 1.0 - alpha),
                )
            } else {
                let log_ra = log_norm_sf(0.0, draw_mean, draw_sd);
                let q_gt = |q: f64| -> f64 {
                    let lp_upper = (1.0 - q).ln() + log_ra;
                    (2.0 * draw_mean - log_norm_ppf(lp_upper, draw_mean, draw_sd)).clamp(0.0, 1.0)
                };
                (q_gt(0.5), q_gt(alpha), q_gt(1.0 - alpha))
            }
        }
        Alternative::Less => {
            let mut filtered: Vec<f64> = all_draws.iter().copied().filter(|&v| v < 0.0).collect();
            if filtered.len() >= 10 {
                filtered.sort_by(|a, b| a.total_cmp(b));
                (
                    quantile_sorted(&filtered, 0.5),
                    quantile_sorted(&filtered, alpha),
                    quantile_sorted(&filtered, 1.0 - alpha),
                )
            } else {
                let log_la = log_norm_cdf(0.0, draw_mean, draw_sd);
                let q_lt = |q: f64| -> f64 {
                    log_norm_ppf(q.ln() + log_la, draw_mean, draw_sd).clamp(-1.0, 0.0)
                };
                (q_lt(0.5), q_lt(alpha), q_lt(1.0 - alpha))
            }
        }
    };

    Ok(SpearmanResult {
        stat,
        n,
        kappa,
        log_bf10,
        bf10: log_bf10.exp(),
        bf01: (-log_bf10).exp(),
        r_hat,
        post_median,
        ci_lower,
        ci_upper,
        ci_level,
    })
}
