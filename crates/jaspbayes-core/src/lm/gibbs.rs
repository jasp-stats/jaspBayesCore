//! Parallel conjugate-conditional Gibbs sampler for Rouder et al. (2012) JZS linear models.
//!
//! Draws from the exact joint posterior `p(mu, beta, sigma^2, g_1..g_m | y)`, un-whitens
//! continuous Zellner blocks back to original covariate units, and projects reduced
//! orthonormal contrast parameters `beta_i` back to full factor-level effects `Q_i * beta_i`.

use nalgebra::{DMatrix, DVector};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Gamma, Normal, StandardNormal};
use rayon::prelude::*;

use crate::design::sufficient::MaximalDesign;
use crate::error::{BfError, Result};
use crate::lm::{ParameterSummary, PosteriorResult};
use crate::math::special::quantile_sorted;

/// Sample posterior parameters of a single candidate model specified by `term_indices`
/// using parallel chains of the exact conjugate Gibbs sampler.
pub fn sample_posterior(
    design: &MaximalDesign,
    term_indices: &[usize],
    iterations: usize,
    n_chains: usize,
    ci_level: f64,
    seed: u64,
) -> Result<PosteriorResult> {
    let n_chains = n_chains.max(1);
    let per_chain = (iterations / n_chains).max(50);
    let burnin = (per_chain / 10).max(20);
    let total_per_chain = per_chain + burnin;

    let sub = design.slice_submodel(term_indices);
    let ordered_terms = &sub.term_indices;
    let n = sub.n;
    let p = sub.p;
    let m = sub.g_block_sizes.len();
    let y_mean = design.y_sum / (n as f64);

    // Build raw sub-design matrix in `ordered_terms` column order, then apply continuous whitening `R_c^{-1}`
    let mut x_raw_sub = DMatrix::zeros(n, p);
    let mut full_names = vec!["mu".to_string()];
    let mut col_cursor = 0usize;
    for &ti in ordered_terms {
        let blk = &design.blocks[ti];
        let w = blk.x_raw.ncols();
        x_raw_sub.columns_mut(col_cursor, w).copy_from(&blk.x_raw);
        full_names.extend(blk.level_names.iter().cloned());
        col_cursor += w;
    }
    full_names.push("sig2".to_string());

    if let Some(ref r_inv) = sub.cont_r_inv {
        let x_c = x_raw_sub.columns(sub.p_non_cont, sub.p_cont).into_owned();
        let z_c = x_c * r_inv;
        x_raw_sub
            .columns_mut(sub.p_non_cont, sub.p_cont)
            .copy_from(&z_c);
    }

    let mut x_means = DVector::zeros(p);
    let mut x_sub_centered = DMatrix::zeros(n, p);
    for j in 0..p {
        let mj = x_raw_sub.column(j).mean();
        x_means[j] = mj;
        for row in 0..n {
            x_sub_centered[(row, j)] = x_raw_sub[(row, j)] - mj;
        }
    }

    let n_full_params = full_names.len();

    let chain_outputs: Result<Vec<(Vec<Vec<f64>>, Vec<f64>)>> = (0..n_chains)
        .into_par_iter()
        .map(|chain_idx| {
            let mut rng =
                ChaCha8Rng::seed_from_u64(seed.wrapping_add(chain_idx as u64 * 104729 + 7));

            let mut sig2 = (sub.y_ss_centered / (n as f64)).max(1e-6);
            let mut g: Vec<f64> = sub.g_rscales.iter().map(|&r| r * r).collect();
            let mut beta = DVector::zeros(p);

            let mut draws: Vec<Vec<f64>> = vec![Vec::with_capacity(per_chain); n_full_params];
            let mut r2_draws = Vec::with_capacity(per_chain);

            for iter in 0..total_per_chain {
                // 1. Sample beta | sig2, g, y ~ N(A^{-1} X'y, sig2 * A^{-1})
                if p > 0 {
                    let mut a = sub.xtx_centered.clone();
                    let mut pos = 0usize;
                    for (&p_i, &gi) in sub.g_block_sizes.iter().zip(g.iter()) {
                        let inv_gi = 1.0 / gi;
                        for _ in 0..p_i {
                            a[(pos, pos)] += inv_gi;
                            pos += 1;
                        }
                    }
                    let chol = a.cholesky().ok_or_else(|| {
                        BfError::Numerical("Gibbs precision matrix not SPD".into())
                    })?;
                    let beta_mean = chol.solve(&sub.xty_centered);

                    let mut z = DVector::zeros(p);
                    let sd = sig2.sqrt();
                    for j in 0..p {
                        z[j] = sd * rng.sample::<f64, _>(StandardNormal);
                    }
                    let l_mat = chol.l();
                    let delta_beta =
                        l_mat
                            .transpose()
                            .solve_upper_triangular(&z)
                            .ok_or_else(|| {
                                BfError::Numerical("Triangular solve failed in Gibbs".into())
                            })?;
                    beta = beta_mean + delta_beta;
                }

                // 2. Sample mu | beta, sig2, y ~ N(y_mean - x_means' beta, sig2 / N)
                let mu_mean = y_mean - x_means.dot(&beta);
                let mu_sd = (sig2 / (n as f64)).sqrt();
                let mu = Normal::new(mu_mean, mu_sd).unwrap().sample(&mut rng);

                // 3. Sample sig2 | mu, beta, g, y
                let pred_centered = if p > 0 {
                    &x_sub_centered * &beta
                } else {
                    DVector::zeros(n)
                };
                let mut rss_centered = 0.0;
                for row in 0..n {
                    let y_t = design.y_raw[row] - y_mean;
                    let r = y_t - pred_centered[row];
                    rss_centered += r * r;
                }
                let rss = rss_centered + (n as f64) * (mu - mu_mean).powi(2);

                let mut prior_quad = 0.0;
                let mut pos = 0usize;
                for (&p_i, &gi) in sub.g_block_sizes.iter().zip(g.iter()) {
                    let mut b2 = 0.0;
                    for _ in 0..p_i {
                        b2 += beta[pos] * beta[pos];
                        pos += 1;
                    }
                    prior_quad += b2 / gi;
                }

                let shape_s = 0.5 * ((n + p) as f64);
                let rate_s = (0.5 * (rss + prior_quad)).max(1e-12);
                let prec = Gamma::new(shape_s, 1.0 / rate_s).unwrap().sample(&mut rng);
                sig2 = (1.0 / prec).max(1e-12);

                // 4. Sample each g_i | beta_i, sig2
                pos = 0;
                for i in 0..m {
                    let p_i = sub.g_block_sizes[i];
                    let r_i = sub.g_rscales[i];
                    let mut b2 = 0.0;
                    for _ in 0..p_i {
                        b2 += beta[pos] * beta[pos];
                        pos += 1;
                    }
                    let shape_g = 0.5 * ((p_i + 1) as f64);
                    let rate_g = (0.5 * (b2 / sig2 + r_i * r_i)).max(1e-12);
                    let inv_g = Gamma::new(shape_g, 1.0 / rate_g).unwrap().sample(&mut rng);
                    g[i] = (1.0 / inv_g).clamp(1e-12, 1e12);
                }

                if iter >= burnin {
                    // Un-whiten continuous parameters back to original covariate units: beta_c = R_c^{-1} * gamma_c
                    let mut beta_unwhitened = beta.clone();
                    if let Some(ref r_inv) = sub.cont_r_inv {
                        let gamma_c = beta.rows(sub.p_non_cont, sub.p_cont).into_owned();
                        let b_c = r_inv * gamma_c;
                        beta_unwhitened
                            .rows_mut(sub.p_non_cont, sub.p_cont)
                            .copy_from(&b_c);
                    }

                    draws[0].push(mu);
                    let mut out_idx = 1usize;
                    let mut b_pos = 0usize;
                    for &ti in ordered_terms {
                        let blk = &design.blocks[ti];
                        let w = blk.x_raw.ncols();
                        let b_slice = beta_unwhitened.rows(b_pos, w);
                        if let Some(ref q_mat) = blk.unreduce_matrix {
                            let full_eff = q_mat * b_slice;
                            for k in 0..full_eff.len() {
                                draws[out_idx].push(full_eff[k]);
                                out_idx += 1;
                            }
                        } else {
                            for k in 0..w {
                                draws[out_idx].push(b_slice[k]);
                                out_idx += 1;
                            }
                        }
                        b_pos += w;
                    }
                    draws[out_idx].push(sig2);

                    let var_fit = if p > 0 {
                        let mf = pred_centered.mean();
                        pred_centered.iter().map(|&v| (v - mf).powi(2)).sum::<f64>()
                            / ((n - 1) as f64)
                    } else {
                        0.0
                    };
                    let var_res = rss_centered / ((n - 1) as f64);
                    let r2 = if var_fit + var_res > 0.0 {
                        var_fit / (var_fit + var_res)
                    } else {
                        0.0
                    };
                    r2_draws.push(r2);
                }
            }

            Ok((draws, r2_draws))
        })
        .collect();

    let chain_outputs = chain_outputs?;
    let total_samples = per_chain * n_chains;

    let alpha = 0.5 * (1.0 - ci_level);
    let mut summaries = Vec::with_capacity(n_full_params);
    for p_idx in 0..n_full_params {
        let mut combined = Vec::with_capacity(total_samples);
        for (draws, _) in &chain_outputs {
            combined.extend_from_slice(&draws[p_idx]);
        }
        let n_f = combined.len() as f64;
        let mean = combined.iter().sum::<f64>() / n_f;
        let var = combined.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_f - 1.0);
        combined.sort_by(|a, b| a.total_cmp(b));
        summaries.push(ParameterSummary {
            name: full_names[p_idx].clone(),
            mean,
            sd: var.sqrt(),
            median: quantile_sorted(&combined, 0.5),
            ci_lower: quantile_sorted(&combined, alpha),
            ci_upper: quantile_sorted(&combined, 1.0 - alpha),
        });
    }

    let mut all_r2 = Vec::with_capacity(total_samples);
    for (_, r2s) in &chain_outputs {
        all_r2.extend_from_slice(r2s);
    }
    let r2_mean = all_r2.iter().sum::<f64>() / (all_r2.len() as f64);
    all_r2.sort_by(|a, b| a.total_cmp(b));

    Ok(PosteriorResult {
        summaries,
        r_squared_mean: r2_mean,
        r_squared_ci_lower: quantile_sorted(&all_r2, alpha),
        r_squared_ci_upper: quantile_sorted(&all_r2, 1.0 - alpha),
        n_samples: total_samples,
    })
}
