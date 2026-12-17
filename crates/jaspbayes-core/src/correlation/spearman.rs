//! Parallel Latent-Normal Gibbs Sampler for Bayesian Spearman's Rho
//! (van Doorn, Ly, Marsman, & Wagenmakers, 2020).
//!
//! Uses rank-constrained bivariate normal data augmentation across parallel Rayon chains,
//! transforming latent Pearson `rho` to Spearman `rho_s = (6 / pi) * arcsin(rho / 2)`,
//! and computing the Savage-Dickey Bayes factor + Gelman-Rubin R-hat diagnostic.

use std::f64::consts::PI;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::StandardNormal;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use statrs::function::beta::ln_beta;

use crate::correlation::pearson::pearson_r;
use crate::error::{BfError, Result};
use crate::math::special::{
    gelman_rubin_rhat, kde_pdf_and_cdf, log_dnorm, log_norm_cdf, log_norm_ppf, log_norm_sf,
    norm_cdf, norm_ppf, quantile_sorted,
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

/// Sample Spearman rank correlation `rho_s` between `x` and `y`.
pub fn spearman_rho(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.len() != y.len() || x.len() < 3 {
        return Err(BfError::InsufficientData(
            "Spearman correlation requires equal-length vectors with n >= 3".into(),
        ));
    }
    let rx = average_ranks(x);
    let ry = average_ranks(y);
    pearson_r(&rx, &ry)
}

/// Sample from truncated `Normal(mean, sd)` on `[lo, hi]` via inverse-CDF (with tail fallback).
#[inline]
fn sample_trunc_norm<R: Rng>(rng: &mut R, mean: f64, sd: f64, lo: f64, hi: f64) -> f64 {
    let p_lo = if lo.is_finite() {
        norm_cdf(lo, mean, sd)
    } else {
        0.0
    };
    let p_hi = if hi.is_finite() {
        norm_cdf(hi, mean, sd)
    } else {
        1.0
    };
    let span = p_hi - p_lo;
    if span > 1e-12 {
        let u: f64 = rng.gen();
        let p = (p_lo + u * span).clamp(1e-15, 1.0 - 1e-15);
        return norm_ppf(p, mean, sd).clamp(lo, hi);
    }
    // Extreme tail fallback: midpoint or closest finite endpoint
    if lo.is_finite() && hi.is_finite() {
        0.5 * (lo + hi)
    } else if lo.is_finite() {
        lo
    } else if hi.is_finite() {
        hi
    } else {
        mean
    }
}

/// Run parallel multi-chain Bayesian Spearman rank correlation test (van Doorn et al., 2020).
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
    if kappa <= 0.0 || !kappa.is_finite() {
        return Err(BfError::InvalidInput("kappa must be positive".into()));
    }
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(BfError::InvalidInput("ci_level must be in (0, 1)".into()));
    }

    let stat = spearman_rho(x, y)?;
    let rx = average_ranks(x);
    let ry = average_ranks(y);

    // Precompute ordering indices for fast O(n) rank-bound lookup in Gibbs updates
    let mut order_x: Vec<usize> = (0..n).collect();
    order_x.sort_by(|&i, &j| rx[i].total_cmp(&rx[j]));
    let mut order_y: Vec<usize> = (0..n).collect();
    order_y.sort_by(|&i, &j| ry[i].total_cmp(&ry[j]));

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

    let chains: Vec<Vec<f64>> = (0..n_chains)
        .into_par_iter()
        .map(|cid| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(cid as u64 * 7919 + 13));
            let mut zx = zx_init.clone();
            let mut zy = zy_init.clone();
            let mut rho = (2.0 * (PI * stat / 6.0).sin()).clamp(-0.95, 0.95);
            let mut rho_s_draws = Vec::with_capacity(n_keep);

            let mh_sd = (1.5 / nf.sqrt()).clamp(0.05, 0.35);

            for iter in 0..(burnin + n_keep) {
                let cond_sd = (1.0 - rho * rho).max(1e-8).sqrt();

                // 1. Update latent zx | zy, rho, rank(x)
                for pos in 0..n {
                    let idx = order_x[pos];
                    let lo = if pos == 0 {
                        f64::NEG_INFINITY
                    } else {
                        let mut k = pos;
                        while k > 0 && rx[order_x[k - 1]] == rx[idx] {
                            k -= 1;
                        }
                        if k == 0 {
                            f64::NEG_INFINITY
                        } else {
                            zx[order_x[k - 1]]
                        }
                    };
                    let hi = if pos + 1 == n {
                        f64::INFINITY
                    } else {
                        let mut k = pos;
                        while k + 1 < n && rx[order_x[k + 1]] == rx[idx] {
                            k += 1;
                        }
                        if k + 1 == n {
                            f64::INFINITY
                        } else {
                            zx[order_x[k + 1]]
                        }
                    };
                    zx[idx] = sample_trunc_norm(&mut rng, rho * zy[idx], cond_sd, lo, hi);
                }

                // 2. Update latent zy | zx, rho, rank(y)
                for pos in 0..n {
                    let idx = order_y[pos];
                    let lo = if pos == 0 {
                        f64::NEG_INFINITY
                    } else {
                        let mut k = pos;
                        while k > 0 && ry[order_y[k - 1]] == ry[idx] {
                            k -= 1;
                        }
                        if k == 0 {
                            f64::NEG_INFINITY
                        } else {
                            zy[order_y[k - 1]]
                        }
                    };
                    let hi = if pos + 1 == n {
                        f64::INFINITY
                    } else {
                        let mut k = pos;
                        while k + 1 < n && ry[order_y[k + 1]] == ry[idx] {
                            k += 1;
                        }
                        if k + 1 == n {
                            f64::INFINITY
                        } else {
                            zy[order_y[k + 1]]
                        }
                    };
                    zy[idx] = sample_trunc_norm(&mut rng, rho * zx[idx], cond_sd, lo, hi);
                }

                // 3. Random-walk MH update for latent rho in Fisher-z space with stretched Beta(a, a) prior
                let mut sxx = 0.0;
                let mut syy = 0.0;
                let mut sxy = 0.0;
                for i in 0..n {
                    sxx += zx[i] * zx[i];
                    syy += zy[i] * zy[i];
                    sxy += zx[i] * zy[i];
                }
                let log_post_z = |z: f64| -> f64 {
                    let r = z.tanh();
                    let omr2 = 1.0 - r * r;
                    if omr2 <= 1e-15 {
                        return f64::NEG_INFINITY;
                    }
                    let log_lik = -0.5 * nf * omr2.ln() - 0.5 * (sxx + syy - 2.0 * r * sxy) / omr2;
                    let log_prior = (a - 1.0) * omr2.ln();
                    let log_jac = omr2.ln(); // d(tanh(z))/dz = 1 - r^2
                    log_lik + log_prior + log_jac
                };
                let z_cur = rho.atanh();
                let z_prop = z_cur + mh_sd * rng.sample::<f64, _>(StandardNormal);
                let lp_cur = log_post_z(z_cur);
                let lp_prop = log_post_z(z_prop);
                if (lp_prop - lp_cur) >= 0.0 || rng.gen::<f64>().ln() < (lp_prop - lp_cur) {
                    rho = z_prop.tanh().clamp(-0.9999, 0.9999);
                }

                if iter >= burnin {
                    // Exact bivariate-normal link: rho_s = (6 / pi) * arcsin(rho / 2)
                    let rho_s = (6.0 / PI) * (0.5 * rho).asin();
                    rho_s_draws.push(rho_s);
                }
            }
            rho_s_draws
        })
        .collect();

    let r_hat = gelman_rubin_rhat(&chains);
    let mut all_draws: Vec<f64> = chains.into_iter().flatten().collect();

    // Savage-Dickey density ratio at rho_s = 0:
    // Prior density at rho = 0: p_rho(0) = 2^(1 - 2a) / B(a, a)
    // Transformation d(rho)/d(rho_s) at 0 = pi / 3 -> p_{rho_s}(0) = (pi / 3) * 2^(1 - 2a) / B(a, a)
    let log_prior_0 = (PI / 3.0).ln() + (1.0 - 2.0 * a) * std::f64::consts::LN_2 - ln_beta(a, a);
    let n_draws = all_draws.len() as f64;
    let draw_mean = all_draws.iter().sum::<f64>() / n_draws;
    let draw_var = all_draws
        .iter()
        .map(|&v| (v - draw_mean).powi(2))
        .sum::<f64>()
        / (n_draws - 1.0).max(1.0);
    let draw_sd = draw_var.sqrt().max(1e-6);

    let (post_pdf_0, post_cdf_0) = kde_pdf_and_cdf(&all_draws, 0.0);
    let log_post_pdf_0 = if post_pdf_0 > 1e-30 {
        post_pdf_0.ln()
    } else {
        log_dnorm(0.0, draw_mean, draw_sd)
    };
    let log_bf10_two_sided = log_prior_0 - log_post_pdf_0;

    let log_bf10 = match alternative {
        Alternative::TwoSided => log_bf10_two_sided,
        Alternative::Greater => {
            let gt_prop = (all_draws.iter().filter(|&&v| v > 0.0).count() as f64) / n_draws;
            let log_post_pos = if gt_prop >= 1e-3 {
                (1.0 - post_cdf_0).max(gt_prop).ln()
            } else {
                log_norm_sf(0.0, draw_mean, draw_sd)
            };
            log_bf10_two_sided + log_post_pos + std::f64::consts::LN_2
        }
        Alternative::Less => {
            let lt_prop = (all_draws.iter().filter(|&&v| v < 0.0).count() as f64) / n_draws;
            let log_post_neg = if lt_prop >= 1e-3 {
                post_cdf_0.max(lt_prop).ln()
            } else {
                log_norm_cdf(0.0, draw_mean, draw_sd)
            };
            log_bf10_two_sided + log_post_neg + std::f64::consts::LN_2
        }
    };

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
