//! Parallel Rust Gibbs samplers for Bayesian non-parametric rank tests:
//! - Bayesian Mann-Whitney U (independent two-sample rank-sum)
//! - Bayesian Wilcoxon signed-rank (one-sample / paired)
//!
//! Algorithm: van Doorn, Ly, Marsman, & Wagenmakers (2020), matching JASP's
//! `ttestbayesianindependentsamples.R` and `ttestbayesianpairedsamples.R`,
//! accelerated with multi-chain Rayon parallelism.

use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Gamma, Normal};
use rayon::prelude::*;

use crate::error::{BfError, Result};
use crate::math::special::{
    cauchy_cdf, gelman_rubin_rhat, kde_pdf_and_cdf, log_dcauchy, norm_cdf, norm_ppf,
    quantile_sorted,
};
use crate::ttest::{Alternative, WilcoxonResult};

/// Sample from a truncated Normal(mu, sd) on `[lower, upper]` via inverse-CDF.
#[inline]
fn sample_trunc_norm<R: Rng>(lower: f64, upper: f64, mu: f64, sd: f64, rng: &mut R) -> f64 {
    let u_lo = if lower.is_infinite() && lower.is_sign_negative() {
        0.0
    } else {
        norm_cdf(lower, mu, sd)
    };
    let u_hi = if upper.is_infinite() && upper.is_sign_positive() {
        1.0
    } else {
        norm_cdf(upper, mu, sd)
    };

    if (u_hi - u_lo) < 1e-14 {
        // Fallback when bounds are extreme in the tails
        if lower.is_finite() && upper.is_finite() {
            return 0.5 * (lower + upper);
        } else if lower.is_finite() {
            return lower;
        } else if upper.is_finite() {
            return upper;
        } else {
            return mu;
        }
    }
    let u = rng.gen_range(u_lo..=u_hi);
    norm_ppf(u, mu, sd)
}

/// Compute average ranks (1-indexed, matching R's `rank()`).
fn compute_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));

    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && vals[order[j]] == vals[order[i]] {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for k in i..j {
            ranks[order[k]] = avg_rank;
        }
        i = j;
    }
    ranks
}

fn savage_dickey_bf(
    samples: &[f64],
    rscale: f64,
    alternative: Alternative,
) -> (f64, f64, f64, f64) {
    let (post_dens_0, post_cdf_0) = kde_pdf_and_cdf(samples, 0.0);
    let prior_dens_0 = log_dcauchy(0.0, 0.0, rscale).exp();

    let bf10 = match alternative {
        Alternative::TwoSided => prior_dens_0 / post_dens_0.max(1e-300),
        Alternative::Greater => {
            let cor_post = (1.0 - post_cdf_0).max(1e-300);
            let cor_prior = 1.0 - cauchy_cdf(0.0, 0.0, rscale);
            (prior_dens_0 / cor_prior) / (post_dens_0.max(1e-300) / cor_post)
        }
        Alternative::Less => {
            let cor_post = post_cdf_0.max(1e-300);
            let cor_prior = cauchy_cdf(0.0, 0.0, rscale);
            (prior_dens_0 / cor_prior) / (post_dens_0.max(1e-300) / cor_post)
        }
    };

    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = quantile_sorted(&sorted, 0.5);
    let ci_lo = quantile_sorted(&sorted, 0.025);
    let ci_hi = quantile_sorted(&sorted, 0.975);
    (bf10, median, ci_lo, ci_hi)
}

/// Bayesian Mann-Whitney U (independent two-sample rank-sum) test.
///
/// Runs `n_chains` chains of `n_samples` latent-normal Gibbs iterations in parallel.
pub fn mann_whitney_bf(
    x: &[f64],
    y: &[f64],
    rscale: f64,
    alternative: Alternative,
    n_samples: usize,
    n_chains: usize,
    seed: u64,
) -> Result<WilcoxonResult> {
    let (n1, n2) = (x.len(), y.len());
    if n1 < 2 || n2 < 2 {
        return Err(BfError::InsufficientData(
            "Both groups need at least 2 observations".into(),
        ));
    }
    if rscale <= 0.0 || !rscale.is_finite() {
        return Err(BfError::InvalidInput("rscale must be positive".into()));
    }
    let n_chains = n_chains.max(2);
    let n_samples = n_samples.max(50);
    let n_burnin = (n_samples / 4).max(200);
    let n_gibbs_inner = 10usize;

    let mut combined = Vec::with_capacity(n1 + n2);
    combined.extend_from_slice(x);
    combined.extend_from_slice(y);
    let all_ranks = compute_ranks(&combined);

    // Classical Mann-Whitney W statistic (sum of ranks of x minus n1*(n1+1)/2)
    let rank_sum_x: f64 = all_ranks[..n1].iter().sum();
    let w_stat = rank_sum_x - (n1 * (n1 + 1)) as f64 * 0.5;

    let min_rank = all_ranks.iter().copied().fold(f64::INFINITY, f64::min);
    let max_rank = all_ranks.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let chains: Vec<Vec<f64>> = (0..n_chains)
        .into_par_iter()
        .map(|chain_idx| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(chain_idx as u64 * 9973 + 1));
            let std_norm = Normal::new(0.0_f64, 1.0_f64).unwrap();
            let n_tot = n1 + n2;

            // Initialize latent z sorted according to observed ranks
            let mut z_init: Vec<f64> = (0..n_tot).map(|_| std_norm.sample(&mut rng)).collect();
            z_init.sort_by(|a, b| a.total_cmp(b));
            let mut z: Vec<f64> = all_ranks
                .iter()
                .map(|&r| z_init[(r.round() as usize).clamp(1, n_tot) - 1])
                .collect();

            let mut order: Vec<usize> = (0..n_tot).collect();
            let mut delta = 0.0f64;
            let mut out = Vec::with_capacity(n_samples);

            for iter in 0..(n_samples + n_burnin) {
                order.shuffle(&mut rng);
                for &i in &order {
                    let r_i = all_ranks[i];
                    let lower = if r_i == min_rank {
                        f64::NEG_INFINITY
                    } else {
                        all_ranks
                            .iter()
                            .zip(z.iter())
                            .filter(|&(&r, _)| r < r_i)
                            .map(|(_, &zv)| zv)
                            .fold(f64::NEG_INFINITY, f64::max)
                    };
                    let upper = if r_i == max_rank {
                        f64::INFINITY
                    } else {
                        all_ranks
                            .iter()
                            .zip(z.iter())
                            .filter(|&(&r, _)| r > r_i)
                            .map(|(_, &zv)| zv)
                            .fold(f64::INFINITY, f64::min)
                    };
                    let mu_i = if i < n1 { -0.5 * delta } else { 0.5 * delta };
                    z[i] = sample_trunc_norm(lower, upper, mu_i, 1.0, &mut rng);
                }

                // Inner Gibbs updates for (delta, g)
                let mean_x = z[..n1].iter().sum::<f64>() / (n1 as f64);
                let mean_y = z[n1..].iter().sum::<f64>() / (n2 as f64);
                let mut g = 1.0f64;
                for _ in 0..n_gibbs_inner {
                    let var_mu = (4.0 * g) / (4.0 + g * (n_tot as f64));
                    let mean_mu = (2.0 * g * ((n2 as f64) * mean_y - (n1 as f64) * mean_x))
                        / (g * (n_tot as f64) + 4.0);
                    let mu = Normal::new(mean_mu, var_mu.sqrt())
                        .unwrap()
                        .sample(&mut rng);
                    let beta_g = 0.5 * (mu * mu + rscale * rscale);
                    // Gamma(shape=1, scale=1/beta_g) -> rate = beta_g
                    let gam = Gamma::new(1.0, 1.0 / beta_g).unwrap().sample(&mut rng);
                    g = 1.0 / gam;
                    delta = mu;
                }

                if iter >= n_burnin {
                    // Sign convention matches JASP (x - y)
                    out.push(-delta);
                }
            }
            out
        })
        .collect();

    let r_hat = gelman_rubin_rhat(&chains);
    let all_samples: Vec<f64> = chains.into_iter().flatten().collect();
    let (bf10, median, ci_lower, ci_upper) = savage_dickey_bf(&all_samples, rscale, alternative);

    Ok(WilcoxonResult {
        log_bf10: bf10.ln(),
        bf10,
        bf01: 1.0 / bf10,
        w_stat,
        r_hat,
        median,
        ci_lower,
        ci_upper,
    })
}

/// Bayesian Wilcoxon signed-rank test (one-sample against `mu0`, or paired differences).
pub fn wilcoxon_signed_rank_bf(
    diffs: &[f64],
    rscale: f64,
    alternative: Alternative,
    n_samples: usize,
    n_chains: usize,
    seed: u64,
) -> Result<WilcoxonResult> {
    let nz: Vec<f64> = diffs.iter().copied().filter(|&d| d != 0.0).collect();
    let n = nz.len();
    if n < 2 {
        return Err(BfError::InsufficientData(
            "Need at least 2 non-zero differences".into(),
        ));
    }
    if rscale <= 0.0 || !rscale.is_finite() {
        return Err(BfError::InvalidInput("rscale must be positive".into()));
    }
    let n_chains = n_chains.max(2);
    let n_samples = n_samples.max(50);
    let n_burnin = (n_samples / 4).max(200);
    let n_gibbs_inner = 10usize;

    let abs_vals: Vec<f64> = nz.iter().map(|d| d.abs()).collect();
    let abs_ranks = compute_ranks(&abs_vals);
    let signs: Vec<f64> = nz
        .iter()
        .map(|&d| if d > 0.0 { 1.0 } else { -1.0 })
        .collect();

    let w_stat: f64 = abs_ranks
        .iter()
        .zip(signs.iter())
        .filter(|&(_, &s)| s > 0.0)
        .map(|(&r, _)| r)
        .sum();

    let min_rank = abs_ranks.iter().copied().fold(f64::INFINITY, f64::min);
    let max_rank = abs_ranks.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let chains: Vec<Vec<f64>> = (0..n_chains)
        .into_par_iter()
        .map(|chain_idx| {
            let mut rng =
                ChaCha8Rng::seed_from_u64(seed.wrapping_add(chain_idx as u64 * 9973 + 17));
            let std_norm = Normal::new(0.0_f64, 1.0_f64).unwrap();

            // Initialize latent z with matching signs and magnitude ordering
            let mut mags: Vec<f64> = (0..n).map(|_| std_norm.sample(&mut rng).abs()).collect();
            mags.sort_by(|a, b| a.total_cmp(b));
            let mut z: Vec<f64> = (0..n)
                .map(|i| signs[i] * mags[(abs_ranks[i].round() as usize).clamp(1, n) - 1])
                .collect();

            let mut order: Vec<usize> = (0..n).collect();
            let mut delta = 0.0f64;
            let mut out = Vec::with_capacity(n_samples);

            for iter in 0..(n_samples + n_burnin) {
                order.shuffle(&mut rng);
                for &i in &order {
                    let r_i = abs_ranks[i];
                    let abs_lo = if r_i == min_rank {
                        0.0
                    } else {
                        abs_ranks
                            .iter()
                            .zip(z.iter())
                            .filter(|&(&r, _)| r < r_i)
                            .map(|(_, &zv)| zv.abs())
                            .fold(0.0, f64::max)
                    };
                    let abs_hi = if r_i == max_rank {
                        f64::INFINITY
                    } else {
                        abs_ranks
                            .iter()
                            .zip(z.iter())
                            .filter(|&(&r, _)| r > r_i)
                            .map(|(_, &zv)| zv.abs())
                            .fold(f64::INFINITY, f64::min)
                    };

                    if signs[i] > 0.0 {
                        z[i] = sample_trunc_norm(abs_lo, abs_hi, delta, 1.0, &mut rng);
                    } else {
                        z[i] = sample_trunc_norm(-abs_hi, -abs_lo, delta, 1.0, &mut rng);
                    }
                }

                let mean_z = z.iter().sum::<f64>() / (n as f64);
                let mut g = 1.0f64;
                for _ in 0..n_gibbs_inner {
                    let var_mu = g / (1.0 + g * (n as f64));
                    let mean_mu = (g * (n as f64) * mean_z) / (1.0 + g * (n as f64));
                    let mu = Normal::new(mean_mu, var_mu.sqrt())
                        .unwrap()
                        .sample(&mut rng);
                    let beta_g = 0.5 * (mu * mu + rscale * rscale);
                    let gam = Gamma::new(1.0, 1.0 / beta_g).unwrap().sample(&mut rng);
                    g = 1.0 / gam;
                    delta = mu;
                }

                if iter >= n_burnin {
                    out.push(delta);
                }
            }
            out
        })
        .collect();

    let r_hat = gelman_rubin_rhat(&chains);
    let all_samples: Vec<f64> = chains.into_iter().flatten().collect();
    let (bf10, median, ci_lower, ci_upper) = savage_dickey_bf(&all_samples, rscale, alternative);

    Ok(WilcoxonResult {
        log_bf10: bf10.ln(),
        bf10,
        bf01: 1.0 / bf10,
        w_stat,
        r_hat,
        median,
        ci_lower,
        ci_upper,
    })
}
