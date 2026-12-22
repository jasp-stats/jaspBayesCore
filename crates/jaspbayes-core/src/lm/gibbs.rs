//! Parallel posterior samplers for Rouder et al. (2012) JZS linear models:
//!
//! 1. **Dense conjugate-conditional Gibbs sampler (`sample_posterior`)**:
//!    Draws from the exact joint posterior `p(mu, beta, sigma^2, g_1..g_m | y)` on a dense
//!    `MaximalDesign`, including individual random-effect draws when requested.
//! 2. **Exact O(1)-in-`N` collapsed posterior sampler (`sample_posterior_streaming`,
//!    `sample_posterior_wide`, `sample_models_posterior_wide`)**:
//!    Draws from the EXACT marginal posterior `p(g, sigma^2, mu, beta_fixed, R^2 | y)` using:
//!    - Hybrid Metropolis-Hastings on `u = log(g)` (Laplace-centered Student-t(`df=5`) independence
//!      move + local Gaussian random-walk move) targeting the exact collapsed `log_target(u)`,
//!    - Exact conditional `sigma^2 | g, y ~ InvGamma((n-1)/2, 0.5 * y_ss * (1 - R^2(g)))`,
//!    - Exact conditional `theta_K = [beta_F; gamma_C; mu - y_bar] | sigma^2, g, y`,
//!    - Exact Gelman Bayesian `R^2` (including ALL `N` subject random effects & random slopes)
//!      in O(1) via Cochran's orthogonal-projection theorem over pattern-collapsed clusters!

use nalgebra::{DMatrix, DVector, Matrix3};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Gamma, StandardNormal};
use rayon::prelude::*;

use crate::design::contrasts::TermKind;
use crate::design::sufficient::{
    sym_pair_index, MaximalDesign, PatternCluster, SchurRandomPlan, StreamingMaximalDesign,
    SubModelSufficient, WideRmData,
};
use crate::design::{RScaleConfig, Term};
use crate::error::{BfError, Result};
use crate::lm::integrand::{ClusterXtxInv, SchurPsdCache, SubModelEvaluator};
use crate::lm::integrate::find_mode_and_covariance;
use crate::lm::{ParameterSummary, PosteriorResult};
use crate::math::special::quantile_sorted;

/// Safe Gamma(shape, scale) draw returning `BfError::Numerical` instead of panicking on extreme inputs.
#[inline]
fn sample_gamma_safe(shape: f64, scale: f64, rng: &mut ChaCha8Rng) -> Result<f64> {
    if !shape.is_finite() || shape <= 0.0 || !scale.is_finite() || scale <= 0.0 {
        return Err(BfError::Numerical(format!(
            "Invalid Gamma parameters in Gibbs sampler: shape={shape}, scale={scale}"
        )));
    }
    let dist = Gamma::new(shape, scale)
        .map_err(|e| BfError::Numerical(format!("Gamma::new failed: {e}")))?;
    let val = dist.sample(rng);
    if !val.is_finite() || val <= 0.0 {
        return Err(BfError::Numerical(
            "Gamma sampler produced non-positive or non-finite draw".into(),
        ));
    }
    Ok(val)
}

/// Sample posterior parameters of a single candidate model specified by `term_indices`
/// using parallel chains of the exact conjugate Gibbs sampler.
// @method: lm-gibbs-posterior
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

            let mut sig2 = (sub.y_ss_centered / (n as f64)).max(1e-300);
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
                let mu = mu_mean + mu_sd * rng.sample::<f64, _>(StandardNormal);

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
                let rate_s = (0.5 * (rss + prior_quad)).max(1e-300);
                // Sample InvGamma(shape_s, rate_s) via rate_s / Gamma(shape_s, 1.0) so rate_s never overflows 1/rate_s
                let std_g = sample_gamma_safe(shape_s, 1.0, &mut rng)?;
                sig2 = (rate_s / std_g).clamp(1e-300, 1e300);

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
                    let rate_g = (0.5 * (b2 / sig2 + r_i * r_i)).max(1e-300);
                    let std_g = sample_gamma_safe(shape_g, 1.0, &mut rng)?;
                    g[i] = (rate_g / std_g).clamp(1e-300, 1e300);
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

    summarize_chains(chain_outputs?, &full_names, per_chain * n_chains, ci_level)
}

// ============================================================================
// Exact O(1)-in-N Collapsed Posterior Sampler (Zero Melting, Zero Approximation)
// ============================================================================

/// Sample exact marginal posteriors for `mu`, all fixed/continuous factor-level effects,
/// `sig2`, and exact Gelman Bayesian `R^2` (including all `N` subject random effects & slopes)
/// directly from a `StreamingMaximalDesign` in **O(1) time and O(1) memory in `N`**.
// @method: lm-collapsed-posterior
pub fn sample_posterior_streaming(
    design: &StreamingMaximalDesign,
    term_indices: &[usize],
    iterations: usize,
    n_chains: usize,
    ci_level: f64,
    seed: u64,
) -> Result<PosteriorResult> {
    let n_chains = n_chains.max(1);
    let per_chain = (iterations / n_chains).max(50);
    let burnin = (per_chain / 4).max(100);

    let sub = design.slice_submodel(term_indices);
    let n = sub.n;
    let y_mean = sub.y_sum / (n as f64);
    let y_ss = sub.y_ss_centered;
    let y_norm = y_ss.sqrt();

    // Collect fixed & continuous terms in exact `[X_F, Z_C]` column order of `theta_k` / `beta`.
    let mut fixed_terms: Vec<usize> = Vec::new();
    let mut cont_terms: Vec<usize> = Vec::new();
    for &ti in &sub.term_indices {
        match design.terms[ti].kind {
            TermKind::Fixed => fixed_terms.push(ti),
            TermKind::Continuous => cont_terms.push(ti),
            TermKind::Random => {}
        }
    }
    let p_ff: usize = fixed_terms.iter().map(|&ti| design.terms[ti].width).sum();
    let p_cont = sub.p_cont;
    let p_f = p_ff + p_cont;

    let mut ordered_f_terms = Vec::with_capacity(fixed_terms.len() + cont_terms.len());
    ordered_f_terms.extend_from_slice(&fixed_terms);
    ordered_f_terms.extend_from_slice(&cont_terms);

    let mut full_names = vec!["mu".to_string()];
    for &ti in &ordered_f_terms {
        full_names.extend(design.terms[ti].level_names.iter().cloned());
    }
    full_names.push("sig2".to_string());
    let n_full_params = full_names.len();

    // Precompute whitened fixed/continuous column means for the pure-fixed (`schur.is_none()`) path.
    let fixed_means = if sub.schur.is_none() {
        Some(design.fixed_column_means(&sub))
    } else {
        None
    };

    let eval = SubModelEvaluator::new(sub);
    let m = eval.dim();

    // Laplace mode & covariance for Hybrid MH proposal in `u = log(g)` space (computed once).
    let mh_setup = if m > 0 {
        let (u_hat, f_hat, l_cov) = match find_mode_and_covariance(&eval) {
            Ok((u, f, l, _)) if f.is_finite() => (u, f, l),
            _ => {
                let u: Vec<f64> = eval.suff.g_rscales.iter().map(|&r| (r * r).ln()).collect();
                let f = eval.log_target(&u);
                (u, f, DMatrix::identity(m, m))
            }
        };
        let l_indep = &l_cov * 1.15;
        let l_indep_inv = l_indep
            .solve_lower_triangular(&DMatrix::identity(m, m))
            .unwrap_or_else(|| DMatrix::identity(m, m));
        Some((u_hat, f_hat, l_cov, l_indep, l_indep_inv))
    } else {
        None
    };

    let chain_outputs: Result<Vec<(Vec<Vec<f64>>, Vec<f64>)>> = (0..n_chains)
        .into_par_iter()
        .map(|chain_idx| {
            let mut rng =
                ChaCha8Rng::seed_from_u64(seed.wrapping_add(chain_idx as u64 * 104729 + 13));

            let mut draws: Vec<Vec<f64>> = vec![Vec::with_capacity(per_chain); n_full_params];
            let mut r2_draws = Vec::with_capacity(per_chain);

            if m == 0 {
                // Intercept-only null model: exact closed-form i.i.d. sampling!
                let shape_s = 0.5 * ((n - 1) as f64);
                let rate_s = (0.5 * y_ss).max(1e-300);
                for _ in 0..per_chain {
                    let std_g = sample_gamma_safe(shape_s, 1.0, &mut rng)?;
                    let sig2 = (rate_s / std_g).clamp(1e-300, 1e300);
                    let mu =
                        y_mean + (sig2 / (n as f64)).sqrt() * rng.sample::<f64, _>(StandardNormal);
                    draws[0].push(mu);
                    draws[1].push(sig2);
                    r2_draws.push(0.0);
                }
                return Ok((draws, r2_draws));
            }

            let (u_hat, f_hat, l_cov, l_indep, l_indep_inv) = mh_setup.as_ref().unwrap();
            let df_prop = 5.0;
            let mf = m as f64;
            let eval_log_q = |u: &[f64]| -> f64 {
                let mut diff = DVector::zeros(m);
                for i in 0..m {
                    diff[i] = u[i] - u_hat[i];
                }
                let v = l_indep_inv * diff;
                -0.5 * (df_prop + mf) * (v.norm_squared() / df_prop).ln_1p()
            };

            let mut u_curr = u_hat.clone();
            let mut log_f_curr = *f_hat;

            // Slightly disperse chain starting points around the mode
            if chain_idx > 0 {
                let mut z = DVector::zeros(m);
                for i in 0..m {
                    z[i] = rng.sample::<f64, _>(StandardNormal);
                }
                let step = (l_cov * &z) * 0.25;
                let u_try: Vec<f64> = (0..m).map(|i| u_hat[i] + step[i]).collect();
                let f_try = eval.log_target(&u_try);
                if f_try.is_finite() {
                    u_curr = u_try;
                    log_f_curr = f_try;
                }
            }
            let mut log_q_curr = eval_log_q(&u_curr);

            let chi2_df = Gamma::new(0.5 * df_prop, 2.0).unwrap();
            let rw_scale = 2.38 / mf.sqrt();
            let mut z_m = DVector::zeros(m);
            let mut u_prop = vec![0.0; m];

            // Burn-in on `u = log(g)` only (O(1), microseconds!)
            for _ in 0..burnin {
                mh_step_u(
                    &eval,
                    u_hat,
                    l_cov,
                    l_indep,
                    &eval_log_q,
                    df_prop,
                    rw_scale,
                    &chi2_df,
                    &mut z_m,
                    &mut u_prop,
                    &mut u_curr,
                    &mut log_f_curr,
                    &mut log_q_curr,
                    &mut rng,
                );
            }

            // Sampling phase: exact collapsed draw `(sig2, mu, beta_f, R^2) | u_curr, y`
            for _ in 0..per_chain {
                mh_step_u(
                    &eval,
                    u_hat,
                    l_cov,
                    l_indep,
                    &eval_log_q,
                    df_prop,
                    rw_scale,
                    &chi2_df,
                    &mut z_m,
                    &mut u_prop,
                    &mut u_curr,
                    &mut log_f_curr,
                    &mut log_q_curr,
                    &mut rng,
                );

                let (mu, beta_f, sig2, r2) = if let Some(ref schur) = eval.suff.schur {
                    draw_schur_conditional(
                        schur,
                        eval.schur_psd.as_ref(),
                        &u_curr,
                        n,
                        y_mean,
                        y_ss,
                        y_norm,
                        &mut rng,
                    )?
                } else {
                    draw_pure_fixed_conditional(
                        &eval.suff,
                        fixed_means.as_ref().unwrap(),
                        &u_curr,
                        n,
                        y_mean,
                        y_ss,
                        &mut rng,
                    )?
                };

                // Un-whiten continuous block back to original covariate units: beta_c = R_c^{-1} * gamma_c
                let mut beta_unwhitened = beta_f;
                if p_cont > 0 {
                    if let Some(ref r_inv) = eval.suff.cont_r_inv {
                        let gamma_c = beta_unwhitened.rows(p_ff, p_cont).into_owned();
                        let b_c = r_inv * gamma_c;
                        beta_unwhitened.rows_mut(p_ff, p_cont).copy_from(&b_c);
                    }
                }

                debug_assert_eq!(beta_unwhitened.len(), p_f);
                draws[0].push(mu);
                let mut out_idx = 1usize;
                let mut b_pos = 0usize;
                for &ti in &ordered_f_terms {
                    let meta = &design.terms[ti];
                    let w = meta.width;
                    let b_slice = beta_unwhitened.rows(b_pos, w);
                    if let Some(ref q_mat) = meta.unreduce_matrix {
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
                r2_draws.push(r2);
            }

            Ok((draws, r2_draws))
        })
        .collect();

    summarize_chains(chain_outputs?, &full_names, per_chain * n_chains, ci_level)
}

/// Zero-copy wide RM-ANOVA single-model collapsed posterior sampling (O(1) in `N` subjects!).
pub fn sample_posterior_wide(
    wide: &WideRmData<'_>,
    terms: &[Term],
    rscales: &RScaleConfig,
    iterations: usize,
    n_chains: usize,
    ci_level: f64,
    seed: u64,
) -> Result<PosteriorResult> {
    let design = StreamingMaximalDesign::build_from_wide(wide, terms, rscales)?;
    let idx: Vec<usize> = (0..terms.len()).collect();
    sample_posterior_streaming(&design, &idx, iterations, n_chains, ci_level, seed)
}

/// Zero-copy wide RM-ANOVA multi-model collapsed posterior sampling from ONE single-pass scan,
/// parallelized across all requested candidate models (used for BMA model-averaged posteriors).
///
/// Each tuple in `model_specs` is `(term_indices, iterations, n_chains, seed)`.
pub fn sample_models_posterior_wide(
    wide: &WideRmData<'_>,
    all_terms: &[Term],
    model_specs: &[(Vec<usize>, usize, usize, u64)],
    rscales: &RScaleConfig,
    ci_level: f64,
) -> Result<Vec<PosteriorResult>> {
    let design = StreamingMaximalDesign::build_from_wide(wide, all_terms, rscales)?;
    model_specs
        .par_iter()
        .map(|(idxs, iters, chains, s)| {
            sample_posterior_streaming(&design, idxs, *iters, *chains, ci_level, *s)
        })
        .collect()
}

/// One Hybrid MH transition targeting the exact collapsed `log_target(u)`:
/// Move A (Laplace-centered Student-t(`df=5`) independence proposal) +
/// Move B (local Gaussian random-walk proposal).
#[allow(clippy::too_many_arguments)]
#[inline]
fn mh_step_u<F>(
    eval: &SubModelEvaluator,
    u_hat: &[f64],
    l_cov: &DMatrix<f64>,
    l_indep: &DMatrix<f64>,
    eval_log_q: &F,
    df_prop: f64,
    rw_scale: f64,
    chi2_df: &Gamma<f64>,
    z_m: &mut DVector<f64>,
    u_prop: &mut [f64],
    u_curr: &mut [f64],
    log_f_curr: &mut f64,
    log_q_curr: &mut f64,
    rng: &mut ChaCha8Rng,
) where
    F: Fn(&[f64]) -> f64,
{
    let m = u_curr.len();
    let mf = m as f64;

    // Move A: Independence Student-t(df=5) proposal centered at u_hat
    for i in 0..m {
        z_m[i] = rng.sample::<f64, _>(StandardNormal);
    }
    let w = chi2_df.sample(rng).max(1e-12);
    let radial = (df_prop / w).sqrt();
    let step = l_indep * (&*z_m * radial);
    let mut in_bounds = true;
    for i in 0..m {
        let val = u_hat[i] + step[i];
        u_prop[i] = val;
        if !(-150.0..=150.0).contains(&val) {
            in_bounds = false;
        }
    }
    if in_bounds {
        let quad_prop = radial * radial * z_m.norm_squared();
        let log_q_prop = -0.5 * (df_prop + mf) * (quad_prop / df_prop).ln_1p();
        let log_f_prop = eval.log_target(u_prop);
        if log_f_prop.is_finite() {
            let log_alpha = (log_f_prop - log_q_prop) - (*log_f_curr - *log_q_curr);
            let accept = log_alpha >= 0.0 || rng.gen::<f64>().max(1e-300).ln() < log_alpha;
            if accept {
                u_curr.copy_from_slice(u_prop);
                *log_f_curr = log_f_prop;
                *log_q_curr = log_q_prop;
            }
        }
    }

    // Move B: Local symmetric Gaussian random-walk proposal
    for i in 0..m {
        z_m[i] = rng.sample::<f64, _>(StandardNormal);
    }
    let step_rw = (l_cov * &*z_m) * rw_scale;
    in_bounds = true;
    for i in 0..m {
        let val = u_curr[i] + step_rw[i];
        u_prop[i] = val;
        if !(-150.0..=150.0).contains(&val) {
            in_bounds = false;
        }
    }
    if in_bounds {
        let log_f_prop = eval.log_target(u_prop);
        if log_f_prop.is_finite() {
            let log_alpha = log_f_prop - *log_f_curr;
            let accept = log_alpha >= 0.0 || rng.gen::<f64>().max(1e-300).ln() < log_alpha;
            if accept {
                u_curr.copy_from_slice(u_prop);
                *log_f_curr = log_f_prop;
                *log_q_curr = eval_log_q(u_curr);
            }
        }
    }
}

/// Exact conditional draw `(mu, beta_f, sig2, r2) | u, y` for pure fixed/continuous models (`k == 0`).
fn draw_pure_fixed_conditional(
    sub: &SubModelSufficient,
    x_means: &DVector<f64>,
    u: &[f64],
    n: usize,
    y_mean: f64,
    y_ss: f64,
    rng: &mut ChaCha8Rng,
) -> Result<(f64, DVector<f64>, f64, f64)> {
    let p = sub.p;
    let mut a = sub.xtx_centered.clone();
    let mut pos = 0usize;
    for (&p_i, &ui) in sub.g_block_sizes.iter().zip(u.iter()) {
        let inv_gi = (-ui).exp();
        for _ in 0..p_i {
            a[(pos, pos)] += inv_gi;
            pos += 1;
        }
    }
    let chol = a
        .cholesky()
        .ok_or_else(|| BfError::Numerical("Collapsed fixed precision matrix not SPD".into()))?;
    let sol = chol.solve(&sub.xty_centered);
    let r2_g = (sub.xty_centered.dot(&sol) / y_ss).clamp(0.0, 1.0 - 1e-15);

    // Exact sig2 | g, y
    let shape_s = 0.5 * ((n - 1) as f64);
    let rate_s = (0.5 * y_ss * (1.0 - r2_g)).max(1e-300);
    let std_g = sample_gamma_safe(shape_s, 1.0, rng)?;
    let sig2 = (rate_s / std_g).clamp(1e-300, 1e300);
    let sd = sig2.sqrt();

    // Exact beta | sig2, g, y
    let mut z = DVector::zeros(p);
    for j in 0..p {
        z[j] = sd * rng.sample::<f64, _>(StandardNormal);
    }
    let delta_beta = chol
        .l()
        .transpose()
        .solve_upper_triangular(&z)
        .ok_or_else(|| BfError::Numerical("Triangular solve failed in collapsed sampler".into()))?;
    let beta = sol + delta_beta;

    // Exact mu | beta, sig2, y
    let mu_mean = y_mean - x_means.dot(&beta);
    let mu = mu_mean + (sig2 / (n as f64)).sqrt() * rng.sample::<f64, _>(StandardNormal);

    // Exact Gelman R^2
    let ss_fit = beta.dot(&(&sub.xtx_centered * &beta)).max(0.0);
    let ss_res = (y_ss - 2.0 * sub.xty_centered.dot(&beta) + ss_fit).max(0.0);
    let r2 = if ss_fit + ss_res > 0.0 {
        ss_fit / (ss_fit + ss_res)
    } else {
        0.0
    };

    Ok((mu, beta, sig2, r2))
}

/// Exact O(1)-in-`N` conditional draw `(mu, beta_f, sig2, r2) | u, y` for block-diagonal
/// random-effects models (`SchurRandomPlan`), using Cochran's orthogonal-projection theorem
/// on every collapsed pattern cluster so `R^2` includes ALL `N` subject random effects exactly!
#[allow(clippy::too_many_arguments)]
fn draw_schur_conditional(
    schur: &SchurRandomPlan,
    schur_psd: Option<&SchurPsdCache>,
    u: &[f64],
    n: usize,
    y_mean: f64,
    y_ss: f64,
    y_norm: f64,
    rng: &mut ChaCha8Rng,
) -> Result<(f64, DVector<f64>, f64, f64)> {
    let p_f = schur.p_f;
    let p_k = schur.p_k;
    let k = schur.k_per_group;

    let inv_g: Vec<f64> = u.iter().map(|&ui| (-ui).exp()).collect();
    let group_u: Vec<f64> = schur.group_col_to_g.iter().map(|&g_idx| u[g_idx]).collect();
    let group_inv_g: Vec<f64> = schur
        .group_col_to_g
        .iter()
        .map(|&g_idx| inv_g[g_idx])
        .collect();

    let owned_cache;
    let cache = match schur_psd {
        Some(c) => c,
        None => {
            owned_cache = SchurPsdCache::build(schur);
            &owned_cache
        }
    };

    // Pass 1: accumulate U^T B^{-1} U, U^T B^{-1} r, r^T B^{-1} r AND cancellation-free PSD S_K / d_K
    let mut u_binv_u = DMatrix::zeros(p_k, p_k);
    let mut u_binv_r = DVector::zeros(p_k);
    let mut quad_r = 0.0;

    let mut s_k = cache.ktk_perp.clone();
    for (i, &g_idx) in schur.fixed_col_to_g.iter().enumerate() {
        s_k[(i, i)] += inv_g[g_idx];
    }
    let mut d_k = cache.r_k_perp.clone();
    let mut one_minus_quad_r = cache.res_perp_r;

    enum ClusterFactor {
        Scalar {
            inv_b: f64,
        },
        Dense {
            l_b: DMatrix<f64>,
            b_inv: DMatrix<f64>,
        },
    }

    let mut factors: Vec<ClusterFactor> = Vec::with_capacity(schur.clusters.len());

    for (cluster, xtx_inv) in schur.clusters.iter().zip(cache.cluster_invs.iter()) {
        match cluster {
            PatternCluster::Single(gb) => {
                if k == 1 {
                    let x = gb.xtx_s[(0, 0)];
                    let ig = group_inv_g[0];
                    let b = x + ig;
                    if b <= 0.0 || !b.is_finite() {
                        return Err(BfError::Numerical("Single cluster B_s not SPD".into()));
                    }
                    let inv_b = 1.0 / b;
                    let rs = gb.r_s[0];
                    quad_r += rs * rs * inv_b;
                    for i in 0..p_k {
                        let ui = gb.u_s[(0, i)];
                        u_binv_r[i] += ui * rs * inv_b;
                        let ui_inv_b = ui * inv_b;
                        for j in i..p_k {
                            let inc = ui_inv_b * gb.u_s[(0, j)];
                            u_binv_u[(i, j)] += inc;
                            if j != i {
                                u_binv_u[(j, i)] += inc;
                            }
                        }
                    }
                    if let ClusterXtxInv::ScalarSpd(inv_x) = xtx_inv {
                        let delta = (ig / b) * (*inv_x);
                        one_minus_quad_r += rs * rs * delta;
                        for i in 0..p_k {
                            let ui = gb.u_s[(0, i)];
                            d_k[i] += ui * rs * delta;
                            let ui_d = ui * delta;
                            for j in i..p_k {
                                let inc = ui_d * gb.u_s[(0, j)];
                                s_k[(i, j)] += inc;
                                if j != i {
                                    s_k[(j, i)] += inc;
                                }
                            }
                        }
                    } else {
                        one_minus_quad_r -= rs * rs * inv_b;
                        for i in 0..p_k {
                            let ui = gb.u_s[(0, i)];
                            d_k[i] -= ui * rs * inv_b;
                            let ui_inv_b = ui * inv_b;
                            for j in i..p_k {
                                let dec = ui_inv_b * gb.u_s[(0, j)];
                                s_k[(i, j)] -= dec;
                                if j != i {
                                    s_k[(j, i)] -= dec;
                                }
                            }
                        }
                    }
                    factors.push(ClusterFactor::Scalar { inv_b });
                } else {
                    let mut b_s = gb.xtx_s.clone();
                    for c in 0..k {
                        b_s[(c, c)] += group_inv_g[c];
                    }
                    let chol_b = b_s
                        .cholesky()
                        .ok_or_else(|| BfError::Numerical("Single cluster B_s not SPD".into()))?;
                    let w_s = chol_b.solve(&gb.r_s);
                    quad_r += gb.r_s.dot(&w_s);
                    u_binv_r += gb.u_s.transpose() * &w_s;
                    let z_s = chol_b.solve(&gb.u_s);
                    u_binv_u += gb.u_s.transpose() * &z_s;

                    if let ClusterXtxInv::DenseSpd(x_inv) = xtx_inv {
                        let delta = SchurPsdCache::compute_dense_delta(x_inv, &group_u)
                            .ok_or_else(|| BfError::Numerical("Single cluster Delta not SPD".into()))?;
                        let wd = &delta * &gb.r_s;
                        one_minus_quad_r += gb.r_s.dot(&wd);
                        d_k += gb.u_s.transpose() * &wd;
                        let zd = &delta * &gb.u_s;
                        s_k += gb.u_s.transpose() * &zd;
                    } else {
                        one_minus_quad_r -= gb.r_s.dot(&w_s);
                        d_k -= gb.u_s.transpose() * &w_s;
                        s_k -= gb.u_s.transpose() * &z_s;
                    }
                    factors.push(ClusterFactor::Dense {
                        l_b: chol_b.l(),
                        b_inv: chol_b.inverse(),
                    });
                }
            }
            PatternCluster::Collapsed {
                xtx_0,
                sym_rr,
                sym_ur,
                sym_uu,
                ..
            } => {
                if k == 1 {
                    let x = xtx_0[(0, 0)];
                    let ig = group_inv_g[0];
                    let b = x + ig;
                    if b <= 0.0 || !b.is_finite() {
                        return Err(BfError::Numerical("Collapsed cluster B_0 not SPD".into()));
                    }
                    let inv_b = 1.0 / b;
                    quad_r += inv_b * sym_rr[0];
                    for i in 0..p_k {
                        u_binv_r[i] += inv_b * sym_ur[i];
                        let row_off = i * p_k;
                        for j in i..p_k {
                            let inc = inv_b * sym_uu[row_off + j];
                            u_binv_u[(i, j)] += inc;
                            if j != i {
                                u_binv_u[(j, i)] += inc;
                            }
                        }
                    }
                    if let ClusterXtxInv::ScalarSpd(inv_x) = xtx_inv {
                        let delta = (ig / b) * (*inv_x);
                        one_minus_quad_r += delta * sym_rr[0];
                        for i in 0..p_k {
                            d_k[i] += delta * sym_ur[i];
                            let row_off = i * p_k;
                            for j in i..p_k {
                                let inc = delta * sym_uu[row_off + j];
                                s_k[(i, j)] += inc;
                                if j != i {
                                    s_k[(j, i)] += inc;
                                }
                            }
                        }
                    } else {
                        one_minus_quad_r -= inv_b * sym_rr[0];
                        for i in 0..p_k {
                            d_k[i] -= inv_b * sym_ur[i];
                            let row_off = i * p_k;
                            for j in i..p_k {
                                let dec = inv_b * sym_uu[row_off + j];
                                s_k[(i, j)] -= dec;
                                if j != i {
                                    s_k[(j, i)] -= dec;
                                }
                            }
                        }
                    }
                    factors.push(ClusterFactor::Scalar { inv_b });
                } else {
                    let mut b_0 = xtx_0.clone();
                    for c in 0..k {
                        b_0[(c, c)] += group_inv_g[c];
                    }
                    let chol_b = b_0.cholesky().ok_or_else(|| {
                        BfError::Numerical("Collapsed cluster B_0 not SPD".into())
                    })?;
                    let b_inv = chol_b.inverse();
                    let pk2 = p_k * p_k;
                    for a in 0..k {
                        for b in a..k {
                            let m_ab = b_inv[(a, b)];
                            if m_ab == 0.0 {
                                continue;
                            }
                            let ab = sym_pair_index(a, b, k);
                            quad_r += m_ab * sym_rr[ab];
                            let ur_off = ab * p_k;
                            let uu_off = ab * pk2;
                            for i in 0..p_k {
                                u_binv_r[i] += m_ab * sym_ur[ur_off + i];
                                let row_off = uu_off + i * p_k;
                                for j in i..p_k {
                                    let inc = m_ab * sym_uu[row_off + j];
                                    u_binv_u[(i, j)] += inc;
                                    if j != i {
                                        u_binv_u[(j, i)] += inc;
                                    }
                                }
                            }
                        }
                    }
                    if let ClusterXtxInv::DenseSpd(x_inv) = xtx_inv {
                        let delta = SchurPsdCache::compute_dense_delta(x_inv, &group_u)
                            .ok_or_else(|| BfError::Numerical("Collapsed cluster Delta not SPD".into()))?;
                        for a in 0..k {
                            for b in a..k {
                                let d_ab = delta[(a, b)];
                                if d_ab == 0.0 {
                                    continue;
                                }
                                let ab = sym_pair_index(a, b, k);
                                one_minus_quad_r += d_ab * sym_rr[ab];
                                let ur_off = ab * p_k;
                                let uu_off = ab * pk2;
                                for i in 0..p_k {
                                    d_k[i] += d_ab * sym_ur[ur_off + i];
                                    let row_off = uu_off + i * p_k;
                                    for j in i..p_k {
                                        let inc = d_ab * sym_uu[row_off + j];
                                        s_k[(i, j)] += inc;
                                        if j != i {
                                            s_k[(j, i)] += inc;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for a in 0..k {
                            for b in a..k {
                                let m_ab = b_inv[(a, b)];
                                if m_ab == 0.0 {
                                    continue;
                                }
                                let ab = sym_pair_index(a, b, k);
                                one_minus_quad_r -= m_ab * sym_rr[ab];
                                let ur_off = ab * p_k;
                                let uu_off = ab * pk2;
                                for i in 0..p_k {
                                    d_k[i] -= m_ab * sym_ur[ur_off + i];
                                    let row_off = uu_off + i * p_k;
                                    for j in i..p_k {
                                        let dec = m_ab * sym_uu[row_off + j];
                                        s_k[(i, j)] -= dec;
                                        if j != i {
                                            s_k[(j, i)] -= dec;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    factors.push(ClusterFactor::Dense {
                        l_b: chol_b.l(),
                        b_inv,
                    });
                }
            }
        }
    }

    let chol_sk = s_k
        .cholesky()
        .ok_or_else(|| BfError::Numerical("Schur complement S_K not SPD".into()))?;
    let sol_k = chol_sk.solve(&d_k);
    let one_minus_r2_g = (one_minus_quad_r - d_k.dot(&sol_k)).max(1e-300);

    // Step 2: Exact sig2 | g, y
    let shape_s = 0.5 * ((n - 1) as f64);
    let rate_s = (0.5 * y_ss * one_minus_r2_g).max(1e-300);
    let std_g = sample_gamma_safe(shape_s, 1.0, rng)?;
    let sig2 = (rate_s / std_g).clamp(1e-300, 1e300);
    let sd = sig2.sqrt();

    // Step 3: Exact theta_K = [beta_F; gamma_C; mu - y_bar] | sig2, g, y
    let mut z_k = DVector::zeros(p_k);
    for i in 0..p_k {
        z_k[i] = sd * rng.sample::<f64, _>(StandardNormal);
    }
    let delta_theta = chol_sk
        .l()
        .transpose()
        .solve_upper_triangular(&z_k)
        .ok_or_else(|| BfError::Numerical("Schur triangular solve failed".into()))?;
    let theta_k = y_norm * &sol_k + delta_theta;
    let mu = y_mean + theta_k[p_f];
    let beta_f = theta_k.rows(0, p_f).into_owned();

    // Step 4: Exact Gelman Bayesian R^2 (including all N subject random effects!) in O(1)
    let f_hat_dot_y = y_norm * (y_norm * quad_r + theta_k.dot(&d_k));
    let sum_us_bhat = y_norm * &u_binv_r - &u_binv_u * &theta_k;
    let kt_f_hat = &schur.ktk * &theta_k + &sum_us_bhat;
    let f_hat_dot_1 = kt_f_hat[p_f];

    let mut sum_bhat_xtx_bhat = 0.0;
    let mut df_dot_y = 0.0;
    let mut df_dot_1 = 0.0;
    let mut df_dot_fhat = 0.0;
    let mut df_dot_df = 0.0;

    for (cluster, factor) in schur.clusters.iter().zip(factors.iter()) {
        match (cluster, factor) {
            (PatternCluster::Single(gb), ClusterFactor::Scalar { inv_b }) => {
                let xtx = gb.xtx_s[(0, 0)];
                let u_th: f64 = (0..p_k).map(|i| gb.u_s[(0, i)] * theta_k[i]).sum();
                let b_hat = inv_b * (y_norm * gb.r_s[0] - u_th);
                sum_bhat_xtx_bhat += b_hat * b_hat * xtx;

                let delta_b = sd * inv_b.sqrt() * rng.sample::<f64, _>(StandardNormal);
                df_dot_y += y_norm * gb.r_s[0] * delta_b;
                df_dot_1 += gb.u_s[(0, p_f)] * delta_b;
                df_dot_fhat += (u_th + xtx * b_hat) * delta_b;
                df_dot_df += xtx * delta_b * delta_b;
            }
            (PatternCluster::Single(gb), ClusterFactor::Dense { l_b, b_inv }) => {
                let u_th = &gb.u_s * &theta_k;
                let rhs = y_norm * &gb.r_s - &u_th;
                let b_hat = b_inv * &rhs;
                let xtx_bhat = &gb.xtx_s * &b_hat;
                sum_bhat_xtx_bhat += b_hat.dot(&xtx_bhat);

                let mut z_s = DVector::zeros(k);
                for c in 0..k {
                    z_s[c] = sd * rng.sample::<f64, _>(StandardNormal);
                }
                let delta_b = l_b
                    .transpose()
                    .solve_upper_triangular(&z_s)
                    .ok_or_else(|| BfError::Numerical("Single cluster L_b solve failed".into()))?;
                df_dot_y += y_norm * gb.r_s.dot(&delta_b);
                df_dot_1 += gb.u_s.column(p_f).dot(&delta_b);
                df_dot_fhat += (&u_th + &xtx_bhat).dot(&delta_b);
                df_dot_df += delta_b.dot(&(&gb.xtx_s * &delta_b));
            }
            (
                PatternCluster::Collapsed {
                    xtx_0,
                    count,
                    sym_rr,
                    sym_ur,
                    sym_uu,
                    ..
                },
                ClusterFactor::Scalar { inv_b },
            ) => {
                let xtx = xtx_0[(0, 0)];
                let lambda = (xtx * inv_b).clamp(0.0, 1.0);
                let ur_last = sym_ur[p_f];
                let mut ur_th = 0.0;
                let uu_last_last = sym_uu[p_f * p_k + p_f];
                let mut uu_last_th = 0.0;
                let mut uu_th_th = 0.0;
                for i in 0..p_k {
                    let ti = theta_k[i];
                    ur_th += sym_ur[i] * ti;
                    uu_last_th += sym_uu[p_f * p_k + i] * ti;
                    let row_off = i * p_k;
                    let mut row_dot = 0.0;
                    for j in 0..p_k {
                        row_dot += sym_uu[row_off + j] * theta_k[j];
                    }
                    uu_th_th += ti * row_dot;
                }

                let p11 = y_norm * y_norm * inv_b * sym_rr[0];
                let p12 = y_norm * inv_b * ur_last;
                let p13 = y_norm * inv_b * ur_th;
                let p22 = inv_b * uu_last_last;
                let p23 = inv_b * uu_last_th;
                let p33 = inv_b * uu_th_th;

                sum_bhat_xtx_bhat += lambda * (p11 - 2.0 * p13 + p33).max(0.0);

                let (a1, a2, a3, w_tot) = draw_cochran_3(*count, p11, p12, p13, p22, p23, p33, rng);
                df_dot_y += sd * a1;
                df_dot_1 += sd * a2;
                df_dot_fhat += sd * (lambda * a1 + (1.0 - lambda) * a3);
                df_dot_df += sig2 * lambda * w_tot;
            }
            (
                PatternCluster::Collapsed {
                    xtx_0,
                    count,
                    sym_rr,
                    sym_ur,
                    sym_uu,
                    ..
                },
                ClusterFactor::Dense { l_b, .. },
            ) => {
                // Pre-contract each symmetric pair `ab in 0..k_tri` with `theta_k` and `e_{p_f}` ONCE.
                let k_tri = k * (k + 1) / 2;
                let pk2 = p_k * p_k;
                let mut ur_last_ab = vec![0.0; k_tri];
                let mut ur_th_ab = vec![0.0; k_tri];
                let mut uu_ll_ab = vec![0.0; k_tri];
                let mut uu_lt_ab = vec![0.0; k_tri];
                let mut uu_tt_ab = vec![0.0; k_tri];

                for ab in 0..k_tri {
                    let ur_off = ab * p_k;
                    let uu_off = ab * pk2;
                    ur_last_ab[ab] = sym_ur[ur_off + p_f];
                    uu_ll_ab[ab] = sym_uu[uu_off + p_f * p_k + p_f];
                    let mut ut = 0.0;
                    let mut ult = 0.0;
                    let mut utt = 0.0;
                    for i in 0..p_k {
                        let ti = theta_k[i];
                        ut += sym_ur[ur_off + i] * ti;
                        ult += sym_uu[uu_off + p_f * p_k + i] * ti;
                        let row_off = uu_off + i * p_k;
                        let mut rdot = 0.0;
                        for j in 0..p_k {
                            rdot += sym_uu[row_off + j] * theta_k[j];
                        }
                        utt += ti * rdot;
                    }
                    ur_th_ab[ab] = ut;
                    uu_lt_ab[ab] = ult;
                    uu_tt_ab[ab] = utt;
                }

                // Simultaneous diagonalization of B_0^{-1} and Xtx_0:
                // M_0 = L_b^{-1} Xtx_0 L_b^{-T} = Q diag(lambda) Q^T,  T = L_b^{-T} Q
                // => T T^T = B_0^{-1},  T^T Xtx_0 T = diag(lambda),  B_0^{-1} Xtx_0 T = T diag(lambda).
                let l_b_inv = l_b
                    .solve_lower_triangular(&DMatrix::identity(k, k))
                    .ok_or_else(|| {
                        BfError::Numerical("Collapsed cluster L_b invert failed".into())
                    })?;
                let mut m_0 = &l_b_inv * xtx_0 * l_b_inv.transpose();
                for a in 0..k {
                    for b in (a + 1)..k {
                        let avg = 0.5 * (m_0[(a, b)] + m_0[(b, a)]);
                        m_0[(a, b)] = avg;
                        m_0[(b, a)] = avg;
                    }
                }
                let eig_m = m_0.symmetric_eigen();
                let t_mat = l_b_inv.transpose() * &eig_m.eigenvectors;

                for j in 0..k {
                    let lambda_j = eig_m.eigenvalues[j].clamp(0.0, 1.0);
                    let t_j = t_mat.column(j);

                    let mut c_rr = 0.0;
                    let mut c_ur_last = 0.0;
                    let mut c_ur_th = 0.0;
                    let mut c_uu_ll = 0.0;
                    let mut c_uu_lt = 0.0;
                    let mut c_uu_tt = 0.0;

                    for a in 0..k {
                        let ta = t_j[a];
                        for b in a..k {
                            let h_ab = ta * t_j[b];
                            let ab = sym_pair_index(a, b, k);
                            c_rr += h_ab * sym_rr[ab];
                            c_ur_last += h_ab * ur_last_ab[ab];
                            c_ur_th += h_ab * ur_th_ab[ab];
                            c_uu_ll += h_ab * uu_ll_ab[ab];
                            c_uu_lt += h_ab * uu_lt_ab[ab];
                            c_uu_tt += h_ab * uu_tt_ab[ab];
                        }
                    }

                    let p11 = y_norm * y_norm * c_rr;
                    let p12 = y_norm * c_ur_last;
                    let p13 = y_norm * c_ur_th;
                    let p22 = c_uu_ll;
                    let p23 = c_uu_lt;
                    let p33 = c_uu_tt;

                    // Exact identity: sum_j lambda_j H_j = T diag(lambda) T^T = B_0^{-1} Xtx_0 B_0^{-1} = Q_0!
                    sum_bhat_xtx_bhat += lambda_j * (p11 - 2.0 * p13 + p33).max(0.0);

                    let (a1, a2, a3, w_tot) =
                        draw_cochran_3(*count, p11, p12, p13, p22, p23, p33, rng);
                    df_dot_y += sd * a1;
                    df_dot_1 += sd * a2;
                    df_dot_fhat += sd * (lambda_j * a1 + (1.0 - lambda_j) * a3);
                    df_dot_df += sig2 * lambda_j * w_tot;
                }
            }
        }
    }

    let f_hat_dot_fhat = theta_k.dot(&(&kt_f_hat + &sum_us_bhat)) + sum_bhat_xtx_bhat;
    let f_dot_f = f_hat_dot_fhat + 2.0 * df_dot_fhat + df_dot_df;
    let f_dot_1 = f_hat_dot_1 + df_dot_1;
    let f_dot_y = f_hat_dot_y + df_dot_y;

    let ss_fit = (f_dot_f - f_dot_1 * f_dot_1 / (n as f64)).max(0.0);
    let ss_res = (y_ss - 2.0 * f_dot_y + ss_fit).max(0.0);
    let r2 = if ss_fit + ss_res > 0.0 {
        ss_fit / (ss_fit + ss_res)
    } else {
        0.0
    };

    Ok((mu, beta_f, sig2, r2))
}

/// Exact Cochran's theorem draw of `(Phi^T z, ||z||^2)` for `z ~ N(0, I_count)` given only the
/// `3 x 3` Gram matrix `P = Phi^T Phi` (`count >= 1`), in O(1) time regardless of `count`!
// @method: lm-cochran-r2
#[allow(clippy::too_many_arguments)]
#[inline]
fn draw_cochran_3(
    count: usize,
    p11: f64,
    p12: f64,
    p13: f64,
    p22: f64,
    p23: f64,
    p33: f64,
    rng: &mut ChaCha8Rng,
) -> (f64, f64, f64, f64) {
    // Normalize into correlation coordinates before eigendecomposition so wildly differing
    // component scales (e.g. y scaled by 1e6) never drop genuine lower-scale directions!
    let s = [
        p11.max(0.0).sqrt(),
        p22.max(0.0).sqrt(),
        p33.max(0.0).sqrt(),
    ];
    let c12 = if s[0] > 0.0 && s[1] > 0.0 {
        (p12 / (s[0] * s[1])).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let c13 = if s[0] > 0.0 && s[2] > 0.0 {
        (p13 / (s[0] * s[2])).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let c23 = if s[1] > 0.0 && s[2] > 0.0 {
        (p23 / (s[1] * s[2])).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let c3 = Matrix3::new(
        if s[0] > 0.0 { 1.0 } else { 0.0 },
        c12,
        c13,
        c12,
        if s[1] > 0.0 { 1.0 } else { 0.0 },
        c23,
        c13,
        c23,
        if s[2] > 0.0 { 1.0 } else { 0.0 },
    );
    let eig = c3.symmetric_eigen();
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| eig.eigenvalues[b].total_cmp(&eig.eigenvalues[a]));

    let tol = 1e-13;
    let mut a_corr = [0.0f64; 3];
    let mut r = 0usize;
    let mut u_in_sq = 0.0;

    for &idx in &order {
        if r >= count {
            break;
        }
        let d = eig.eigenvalues[idx];
        if d > tol {
            let u_draw: f64 = rng.sample(StandardNormal);
            u_in_sq += u_draw * u_draw;
            let scale = d.sqrt() * u_draw;
            let col = eig.eigenvectors.column(idx);
            a_corr[0] += scale * col[0];
            a_corr[1] += scale * col[1];
            a_corr[2] += scale * col[2];
            r += 1;
        }
    }

    let w_rem = if count > r {
        Gamma::new(0.5 * ((count - r) as f64), 2.0)
            .unwrap()
            .sample(rng)
    } else {
        0.0
    };

    (
        s[0] * a_corr[0],
        s[1] * a_corr[1],
        s[2] * a_corr[2],
        u_in_sq + w_rem,
    )
}

/// Aggregate multi-chain parameter draws and `R^2` draws into a `PosteriorResult`.
fn summarize_chains(
    chain_outputs: Vec<(Vec<Vec<f64>>, Vec<f64>)>,
    full_names: &[String],
    total_samples: usize,
    ci_level: f64,
) -> Result<PosteriorResult> {
    if !ci_level.is_finite() || ci_level <= 0.0 || ci_level >= 1.0 {
        return Err(BfError::InvalidInput(
            "ci_level must be strictly between 0 and 1".into(),
        ));
    }
    let n_full_params = full_names.len();
    let alpha = 0.5 * (1.0 - ci_level);
    let mut summaries = Vec::with_capacity(n_full_params);
    let mut param_draws = Vec::with_capacity(n_full_params);
    for p_idx in 0..n_full_params {
        let mut combined = Vec::with_capacity(total_samples);
        for (draws, _) in &chain_outputs {
            combined.extend_from_slice(&draws[p_idx]);
        }
        let n_f = combined.len() as f64;
        let mean = combined.iter().sum::<f64>() / n_f;
        let var = if combined.len() > 1 {
            combined.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n_f - 1.0)
        } else {
            0.0
        };
        combined.sort_by(|a, b| a.total_cmp(b));
        summaries.push(ParameterSummary {
            name: full_names[p_idx].clone(),
            mean,
            sd: var.sqrt(),
            median: quantile_sorted(&combined, 0.5),
            ci_lower: quantile_sorted(&combined, alpha),
            ci_upper: quantile_sorted(&combined, 1.0 - alpha),
        });
        param_draws.push((full_names[p_idx].clone(), combined));
    }

    let mut all_r2 = Vec::with_capacity(total_samples);
    for (_, r2s) in &chain_outputs {
        all_r2.extend_from_slice(r2s);
    }
    let n_r2 = all_r2.len() as f64;
    let r2_mean = all_r2.iter().sum::<f64>() / n_r2;
    let r2_var = if all_r2.len() > 1 {
        all_r2.iter().map(|&v| (v - r2_mean).powi(2)).sum::<f64>() / (n_r2 - 1.0)
    } else {
        0.0
    };
    all_r2.sort_by(|a, b| a.total_cmp(b));

    let r_squared_ci_lower = quantile_sorted(&all_r2, alpha);
    let r_squared_ci_upper = quantile_sorted(&all_r2, 1.0 - alpha);

    Ok(PosteriorResult {
        summaries,
        r_squared_mean: r2_mean,
        r_squared_sd: r2_var.sqrt(),
        r_squared_ci_lower,
        r_squared_ci_upper,
        n_samples: total_samples,
        r_squared_draws: all_r2,
        param_draws,
    })
}
