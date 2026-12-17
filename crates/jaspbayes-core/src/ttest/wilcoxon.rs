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
    cauchy_cdf, gelman_rubin_rhat, log_dcauchy, log_dnorm, logsumexp, norm_cdf, norm_ppf,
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

/// Exact Rao-Blackwellized Savage-Dickey Bayes factor from full conditional
/// Normal(`mean_t`, `sd_t`) draws of `delta | z^(t), g^(t)`.
///
/// Using Gelfand & Smith (1990) Rao-Blackwellization:
/// - `log p(delta = 0 | data) = logsumexp_t(log_dnorm(0, mean_t, sd_t)) - ln(M)`
/// - `P(delta <= 0 | data)    = mean_t(Phi(-mean_t / sd_t))`
/// - `P(delta >  0 | data)    = mean_t(Phi(+mean_t / sd_t))`
///
/// Unlike Gaussian KDE (Silverman bandwidth), this has zero bandwidth bias,
/// never underflows in the tails (`log_bf10` stays exact even at >5 SD), and
/// strictly lowers Monte Carlo variance.
fn savage_dickey_rb_bf(
    samples: &[f64],
    rb_log_d0: &[f64],
    rb_p_le0: &[f64],
    rb_p_gt0: &[f64],
    rscale: f64,
    alternative: Alternative,
) -> (f64, f64, f64, f64, f64, f64) {
    let m = rb_log_d0.len().max(1) as f64;
    let log_post_dens_0 = logsumexp(rb_log_d0) - m.ln();
    let log_prior_dens_0 = log_dcauchy(0.0, 0.0, rscale);

    let log_bf10 = match alternative {
        Alternative::TwoSided => log_prior_dens_0 - log_post_dens_0,
        Alternative::Greater => {
            let cor_post = (rb_p_gt0.iter().sum::<f64>() / m).max(1e-300);
            let cor_prior = 1.0 - cauchy_cdf(0.0, 0.0, rscale);
            (log_prior_dens_0 - cor_prior.ln()) - (log_post_dens_0 - cor_post.ln())
        }
        Alternative::Less => {
            let cor_post = (rb_p_le0.iter().sum::<f64>() / m).max(1e-300);
            let cor_prior = cauchy_cdf(0.0, 0.0, rscale);
            (log_prior_dens_0 - cor_prior.ln()) - (log_post_dens_0 - cor_post.ln())
        }
    };

    let bf10 = log_bf10.exp();
    let bf01 = (-log_bf10).exp();

    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = quantile_sorted(&sorted, 0.5);
    let ci_lo = quantile_sorted(&sorted, 0.025);
    let ci_hi = quantile_sorted(&sorted, 0.975);
    (log_bf10, bf10, bf01, median, ci_lo, ci_hi)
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

    let chain_results: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> = (0..n_chains)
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
            let mut g = 1.0f64;
            let mut out = Vec::with_capacity(n_samples);
            let mut rb_log_d0 = Vec::with_capacity(n_samples);
            let mut rb_p_le0 = Vec::with_capacity(n_samples);
            let mut rb_p_gt0 = Vec::with_capacity(n_samples);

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
                let n_tot_f = n_tot as f64;
                let diff_sum = (n2 as f64) * mean_y - (n1 as f64) * mean_x;
                for _ in 0..n_gibbs_inner {
                    let var_mu = (4.0 * g) / (4.0 + g * n_tot_f);
                    let mean_mu = (2.0 * g * diff_sum) / (g * n_tot_f + 4.0);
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
                    // Sign convention matches JASP (x - y): delta_jasp = -delta
                    let sd_cond = ((4.0 * g) / (4.0 + g * n_tot_f)).sqrt();
                    let mean_cond_jasp = -((2.0 * g * diff_sum) / (g * n_tot_f + 4.0));
                    out.push(-delta);
                    rb_log_d0.push(log_dnorm(0.0, mean_cond_jasp, sd_cond));
                    rb_p_le0.push(norm_cdf(-mean_cond_jasp / sd_cond, 0.0, 1.0));
                    rb_p_gt0.push(norm_cdf(mean_cond_jasp / sd_cond, 0.0, 1.0));
                }
            }
            (out, rb_log_d0, rb_p_le0, rb_p_gt0)
        })
        .collect();

    let chains: Vec<Vec<f64>> = chain_results.iter().map(|c| c.0.clone()).collect();
    let r_hat = gelman_rubin_rhat(&chains);
    let mut all_samples = Vec::with_capacity(n_chains * n_samples);
    let mut all_log_d0 = Vec::with_capacity(n_chains * n_samples);
    let mut all_p_le0 = Vec::with_capacity(n_chains * n_samples);
    let mut all_p_gt0 = Vec::with_capacity(n_chains * n_samples);
    for (s, ld0, ple, pgt) in chain_results {
        all_samples.extend(s);
        all_log_d0.extend(ld0);
        all_p_le0.extend(ple);
        all_p_gt0.extend(pgt);
    }
    let (log_bf10, bf10, bf01, median, ci_lower, ci_upper) = savage_dickey_rb_bf(
        &all_samples,
        &all_log_d0,
        &all_p_le0,
        &all_p_gt0,
        rscale,
        alternative,
    );

    Ok(WilcoxonResult {
        log_bf10,
        bf10,
        bf01,
        w_stat,
        r_hat,
        median,
        ci_lower,
        ci_upper,
    })
}

/// Bayesian Wilcoxon signed-rank test (one-sample against `mu0`, or paired differences).
///
/// Follows van Doorn, Ly, Marsman, & Wagenmakers (2020) and Classic JASP's
/// `.signRankGibbsSampler`: retains zero differences in the latent rank augmentation
/// (`sign(0) = 0`, smallest `|z_i|` bounds, random `±1` sign drawn each Gibbs iteration)
/// so null-supporting zero differences contribute properly to the posterior around `delta = 0`.
pub fn wilcoxon_signed_rank_bf(
    diffs: &[f64],
    rscale: f64,
    alternative: Alternative,
    n_samples: usize,
    n_chains: usize,
    seed: u64,
) -> Result<WilcoxonResult> {
    let finite: Vec<f64> = diffs.iter().copied().filter(|d| d.is_finite()).collect();
    let n = finite.len();
    let nz: Vec<f64> = finite.iter().copied().filter(|&d| d != 0.0).collect();
    if n < 2 || nz.is_empty() {
        return Err(BfError::InsufficientData(
            "Need at least 2 finite differences with at least 1 non-zero difference".into(),
        ));
    }
    if rscale <= 0.0 || !rscale.is_finite() {
        return Err(BfError::InvalidInput("rscale must be positive".into()));
    }
    let n_chains = n_chains.max(2);
    let n_samples = n_samples.max(50);
    let n_burnin = (n_samples / 4).max(200);
    let n_gibbs_inner = 10usize;

    // Latent rank augmentation retains ALL `n` differences (including zeros), matching
    // van Doorn et al. (2020) & Classic JASP `ttestbayesianpairedsamples.R:263-299`.
    let abs_vals: Vec<f64> = finite.iter().map(|d| d.abs()).collect();
    let abs_ranks = compute_ranks(&abs_vals);
    let signs: Vec<f64> = finite
        .iter()
        .map(|&d| {
            if d > 0.0 {
                1.0
            } else if d < 0.0 {
                -1.0
            } else {
                0.0
            }
        })
        .collect();

    // Standard non-zero Wilcoxon signed-rank statistic W+ (consistent across all n).
    let nz_abs: Vec<f64> = nz.iter().map(|d| d.abs()).collect();
    let nz_ranks = compute_ranks(&nz_abs);
    let w_stat: f64 = nz_ranks
        .iter()
        .zip(nz.iter())
        .filter(|&(_, &d)| d > 0.0)
        .map(|(&r, _)| r)
        .sum();

    let min_rank = abs_ranks.iter().copied().fold(f64::INFINITY, f64::min);
    let max_rank = abs_ranks.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let chain_results: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> = (0..n_chains)
        .into_par_iter()
        .map(|chain_idx| {
            let mut rng =
                ChaCha8Rng::seed_from_u64(seed.wrapping_add(chain_idx as u64 * 9973 + 17));
            let std_norm = Normal::new(0.0_f64, 1.0_f64).unwrap();

            // Initialize latent z with matching signs (random ±1 for zero differences) and magnitude ordering
            let mut mags: Vec<f64> = (0..n).map(|_| std_norm.sample(&mut rng).abs()).collect();
            mags.sort_by(|a, b| a.total_cmp(b));
            let mut z: Vec<f64> = (0..n)
                .map(|i| {
                    let mag = mags[(abs_ranks[i].round() as usize).clamp(1, n) - 1];
                    if signs[i] == 0.0 {
                        if rng.r#gen::<bool>() { mag } else { -mag }
                    } else {
                        signs[i] * mag
                    }
                })
                .collect();

            let mut order: Vec<usize> = (0..n).collect();
            let mut delta = 0.0f64;
            let mut g = 1.0f64;
            let mut out = Vec::with_capacity(n_samples);
            let mut rb_log_d0 = Vec::with_capacity(n_samples);
            let mut rb_p_le0 = Vec::with_capacity(n_samples);
            let mut rb_p_gt0 = Vec::with_capacity(n_samples);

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
                    } else if signs[i] < 0.0 {
                        z[i] = sample_trunc_norm(-abs_hi, -abs_lo, delta, 1.0, &mut rng);
                    } else {
                        // Zero difference: smallest magnitude tier with symmetric ±1 sign
                        let mag = sample_trunc_norm(abs_lo, abs_hi, delta.abs(), 1.0, &mut rng);
                        z[i] = if rng.r#gen::<bool>() { mag } else { -mag };
                    }
                }

                let n_f = n as f64;
                let mean_z = z.iter().sum::<f64>() / n_f;
                for _ in 0..n_gibbs_inner {
                    let var_mu = g / (1.0 + g * n_f);
                    let mean_mu = (g * n_f * mean_z) / (1.0 + g * n_f);
                    let mu = Normal::new(mean_mu, var_mu.sqrt())
                        .unwrap()
                        .sample(&mut rng);
                    let beta_g = 0.5 * (mu * mu + rscale * rscale);
                    let gam = Gamma::new(1.0, 1.0 / beta_g).unwrap().sample(&mut rng);
                    g = 1.0 / gam;
                    delta = mu;
                }

                if iter >= n_burnin {
                    let sd_cond = (g / (1.0 + g * n_f)).sqrt();
                    let mean_cond = (g * n_f * mean_z) / (1.0 + g * n_f);
                    out.push(delta);
                    rb_log_d0.push(log_dnorm(0.0, mean_cond, sd_cond));
                    rb_p_le0.push(norm_cdf(-mean_cond / sd_cond, 0.0, 1.0));
                    rb_p_gt0.push(norm_cdf(mean_cond / sd_cond, 0.0, 1.0));
                }
            }
            (out, rb_log_d0, rb_p_le0, rb_p_gt0)
        })
        .collect();

    let chains: Vec<Vec<f64>> = chain_results.iter().map(|c| c.0.clone()).collect();
    let r_hat = gelman_rubin_rhat(&chains);
    let mut all_samples = Vec::with_capacity(n_chains * n_samples);
    let mut all_log_d0 = Vec::with_capacity(n_chains * n_samples);
    let mut all_p_le0 = Vec::with_capacity(n_chains * n_samples);
    let mut all_p_gt0 = Vec::with_capacity(n_chains * n_samples);
    for (s, ld0, ple, pgt) in chain_results {
        all_samples.extend(s);
        all_log_d0.extend(ld0);
        all_p_le0.extend(ple);
        all_p_gt0.extend(pgt);
    }
    let (log_bf10, bf10, bf01, median, ci_lower, ci_upper) = savage_dickey_rb_bf(
        &all_samples,
        &all_log_d0,
        &all_p_le0,
        &all_p_gt0,
        rscale,
        alternative,
    );

    Ok(WilcoxonResult {
        log_bf10,
        bf10,
        bf01,
        w_stat,
        r_hat,
        median,
        ci_lower,
        ci_upper,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wilcoxon_signed_rank_retains_zero_differences_toward_h0() {
        let nz_only = vec![
            1.0, 2.0, 1.5, 3.0, -0.5, 2.5, 1.0, 4.0, 2.0, 1.5, 3.5, -1.0, 2.0, 1.0, 2.5,
        ];
        let mut with_zeros = nz_only.clone();
        with_zeros.extend(std::iter::repeat(0.0).take(15));

        let r_nz = wilcoxon_signed_rank_bf(
            &nz_only,
            std::f64::consts::FRAC_1_SQRT_2,
            Alternative::TwoSided,
            1000,
            4,
            123,
        )
        .unwrap();
        let r_z = wilcoxon_signed_rank_bf(
            &with_zeros,
            std::f64::consts::FRAC_1_SQRT_2,
            Alternative::TwoSided,
            1000,
            4,
            123,
        )
        .unwrap();

        assert!(r_z.bf10.is_finite() && r_z.r_hat < 1.05);
        // Adding 15 null-supporting zero differences must substantially reduce BF10 vs dropping them.
        assert!(
            r_z.bf10 < r_nz.bf10 * 0.5,
            "expected zero diffs to pull BF10 toward H0 (with_zeros={} vs nz_only={})",
            r_z.bf10,
            r_nz.bf10
        );
    }

    #[test]
    fn mann_whitney_bf_matches_exact_analytical_n3_w1() {
        // Exact van Doorn et al. (2020) BF10 for n1=3, n2=3, W=1 (r=0.707) is 1.1380.
        // Classic JASP's `oldDeltaProp <- +-0.5 * oldDeltaProp` overwrite bug yields ~0.96 (< 1).
        let x = [1.0, 2.0, 4.0];
        let y = [3.0, 5.0, 6.0];
        let res = mann_whitney_bf(&x, &y, 0.707, Alternative::TwoSided, 3000, 4, 42).unwrap();
        assert!((res.w_stat - 1.0).abs() < 1e-12);
        assert!(
            (res.bf10 - 1.138).abs() < 0.12,
            "expected BF10 near exact 1.1380, got {}",
            res.bf10
        );
    }

    #[test]
    fn mann_whitney_bf_strong_effect_stable_under_rao_blackwell() {
        // Strong rank separation (n1=22, n2=22, W~66.5) where Silverman KDE explodes in tail.
        let x: Vec<f64> = (0..22).map(|i| (i as f64) * 0.1).collect();
        let y: Vec<f64> = (0..22).map(|i| 1.2 + (i as f64) * 0.1).collect();
        let res = mann_whitney_bf(
            &x,
            &y,
            std::f64::consts::FRAC_1_SQRT_2,
            Alternative::Less,
            1000,
            5,
            403,
        )
        .unwrap();
        assert!(res.log_bf10.is_finite() && res.bf10.is_finite());
        assert!(res.r_hat < 1.10, "r_hat={}", res.r_hat);
        // Must strongly favor H- without Gaussian KDE tail overflow to log(BF) > 20
        assert!(
            res.log_bf10 > 5.0 && res.log_bf10 < 18.0,
            "unexpected log_bf10={}",
            res.log_bf10
        );
    }
}
