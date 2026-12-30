//! Unidimensional Bayesian Reliability samplers matching `Bayesrel` (`covSamp`, `omegaSampler`,
//! `omegaSamplerNull`, `priorSampUni`) and `jaspReliabilityNg/R/reliability_unidimensional_bayesian.R`.

use nalgebra::{Cholesky, DMatrix};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{ChiSquared, Distribution, StandardNormal};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{BfError, Result};
use crate::posterior::{summarize_draws, PosteriorDrawSummary};

use super::coefficients::{
    avg_inter_item_cor_from_cov, compute_bayesian_fit_indices, compute_ppc_eigenvalues, cov_to_cor,
    cronbach_alpha_from_cov, guttman_lambda2_from_cov, impl_cov_unidimensional, odd_even_splits,
    omega_unidimensional, splithalf_from_cov, standardize_loadings, BayesianFitResult,
    PpcEigenvaluesResult,
};
use super::{
    chain_seed, drop_missing_rows, impute_missing_cells, normalize_by_sd, prepare_centered_data,
    sample_cov_complete, sample_cov_pairwise, sample_gamma_rate, sample_inv_wishart_from_chol,
    validate_data_matrix, validate_mcmc_schedule, ChainParamSummary, ProgressTracker,
    ReliabilityProgressCallback,
};

/// Configuration for the conjugate Inverse-Wishart / missing-data Gibbs covariance sampler.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CovSamplerConfig {
    /// Row-major `n x k` data matrix (`f64::NAN` denotes missing entries).
    pub data: Vec<f64>,
    pub n: usize,
    pub k: usize,
    /// Total MCMC iterations per chain INCLUDING `burnin` (matching `Bayesrel:::covSamp`).
    pub samples: usize,
    pub burnin: usize,
    pub thinning: usize,
    pub chains: usize,
    /// If `true` and `NaN`s exist, run conditional Gaussian Gibbs imputation; if `false`, listwise delete.
    pub pairwise: bool,
    /// Column-center data before sampling (default `true` for scale reliability, `false` for raw 2x2 item-rest).
    pub center_data: bool,
    /// Prior Inverse-Wishart scale scalar `k0 >= 0` (`T0 = k0 * I_k`, default `1e-10`).
    pub k0: f64,
    /// Prior Inverse-Wishart degrees of freedom `df0` (effective `nu0 = max(df0, k)`, default `0.0`).
    pub df0: f64,
    /// Whether to compute standardized coefficients (correlation matrix for alpha/lambda2, Spearman-Brown for split-half).
    pub standardized: bool,
    pub ci_level: f64,
    pub compute_alpha: bool,
    pub compute_lambda2: bool,
    pub compute_splithalf: bool,
    pub compute_avg_cor: bool,
    pub compute_item_deleted_alpha: bool,
    pub compute_item_deleted_lambda2: bool,
    pub compute_item_deleted_splithalf: bool,
    pub compute_prior: bool,
    pub prior_samples: usize,
    /// If `true`, return all retained posterior covariance matrices (flattened row-major `k x k` per draw).
    pub return_cov_draws: bool,
    pub seed: u64,
}

/// Prior draws for covariance-derived reliability coefficients (`Bayesrel:::priorSampUni`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CovPriorResult {
    pub alpha: Vec<f64>,
    pub lambda2: Vec<f64>,
    pub splithalf: Vec<f64>,
    pub avg_inter_item_cor: Vec<f64>,
}

/// Result of `sample_reliability_cov`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CovSamplerResult {
    pub n_used: usize,
    pub k: usize,
    pub n_chains: usize,
    pub draws_per_chain: usize,
    pub used_imputation: bool,
    pub df0_effective: f64,
    /// Exact conjugate posterior mean `E[Sigma | Y] = Tn / (vn - k - 1)` when complete-case (`!used_imputation`).
    pub exact_posterior_mean_cov: Option<Vec<f64>>,
    pub alpha_chains: Option<Vec<Vec<f64>>>,
    pub alpha_summary: Option<ChainParamSummary>,
    pub lambda2_chains: Option<Vec<Vec<f64>>>,
    pub lambda2_summary: Option<ChainParamSummary>,
    pub splithalf_chains: Option<Vec<Vec<f64>>>,
    pub splithalf_summary: Option<ChainParamSummary>,
    pub avg_cor_chains: Option<Vec<Vec<f64>>>,
    pub avg_cor_summary: Option<ChainParamSummary>,
    /// Per-item (`len == k`) draws when item `i` is dropped.
    pub item_deleted_alpha_draws: Option<Vec<Vec<f64>>>,
    pub item_deleted_alpha_summaries: Option<Vec<PosteriorDrawSummary>>,
    pub item_deleted_lambda2_draws: Option<Vec<Vec<f64>>>,
    pub item_deleted_lambda2_summaries: Option<Vec<PosteriorDrawSummary>>,
    pub item_deleted_splithalf_draws: Option<Vec<Vec<f64>>>,
    pub item_deleted_splithalf_summaries: Option<Vec<PosteriorDrawSummary>>,
    pub prior: Option<CovPriorResult>,
    /// Optional flattened covariance draws (`cov_draws[draw_idx]` has length `k * k`).
    pub cov_draws: Option<Vec<Vec<f64>>>,
}

/// Precomputed conjugate Inverse-Wishart posterior parameters `(vn, Tn, L_T)`.
struct PrecompCovParams {
    vn: f64,
    tn: DMatrix<f64>,
    chol_l: DMatrix<f64>,
}

/// Exact `Bayesrel:::preCompCovParams`:
/// `vn = df0_eff + n`, `Tn = diag(k0) + S + (k0 * n / (k0 + n)) * ym * ym^T`, where `S = sum_r (y_r - ym)(y_r - ym)^T`.
fn precomp_cov_params(
    data: &[f64],
    n: usize,
    k: usize,
    k0: f64,
    df0_eff: f64,
) -> Result<PrecompCovParams> {
    let nf = n as f64;
    let mut ym = vec![0.0; k];
    for r in 0..n {
        for j in 0..k {
            ym[j] += data[r * k + j];
        }
    }
    for m in &mut ym {
        *m /= nf;
    }

    let mut tn = DMatrix::<f64>::zeros(k, k);
    for r in 0..n {
        for i in 0..k {
            let di = data[r * k + i] - ym[i];
            for j in 0..=i {
                let dj = data[r * k + j] - ym[j];
                tn[(i, j)] += di * dj;
            }
        }
    }
    let rank1_w = if k0 > 0.0 {
        (k0 * nf) / (k0 + nf)
    } else {
        0.0
    };
    for i in 0..k {
        for j in 0..=i {
            let mut val = tn[(i, j)] + rank1_w * ym[i] * ym[j];
            if i == j {
                val += k0;
            }
            tn[(i, j)] = val;
            tn[(j, i)] = val;
        }
    }

    let chol = Cholesky::new(tn.clone()).ok_or_else(|| {
        BfError::Numerical(
            "Posterior covariance scale matrix Tn is not positive definite".into(),
        )
    })?;
    Ok(PrecompCovParams {
        vn: df0_eff + nf,
        tn,
        chol_l: chol.l(),
    })
}

/// Extract the `(k - 1) x (k - 1)` principal submatrix obtained by removing row/col `drop_idx`.
fn submatrix_drop(mat: &DMatrix<f64>, drop_idx: usize) -> DMatrix<f64> {
    let k = mat.nrows();
    let km = k - 1;
    let mut out = DMatrix::<f64>::zeros(km, km);
    let mut r_out = 0;
    for r in 0..k {
        if r == drop_idx {
            continue;
        }
        let mut c_out = 0;
        for c in 0..k {
            if c == drop_idx {
                continue;
            }
            out[(r_out, c_out)] = mat[(r, c)];
            c_out += 1;
        }
        r_out += 1;
    }
    out
}

/// Sample posterior covariance matrices and derived reliability coefficients
/// (Cronbach's alpha, Guttman's lambda-2, split-half, average inter-item correlation, item-deleted variants).
///
/// Exact pure-Rust parallel counterpart of `Bayesrel:::covSamp`:
/// - Complete cases: exact conjugate Bartlett Inverse-Wishart draws `Sigma | Y ~ InvWishart(df0 + n, Tn)`.
/// - Missing data (`pairwise = true`): conditional Gaussian data-augmentation Gibbs alternating
///   `Y_mis | Y_obs, Sigma` with `Sigma | Y_full`.
// @method: rel-cov-sampler
pub fn sample_reliability_cov(
    cfg: &CovSamplerConfig,
    on_progress: Option<ReliabilityProgressCallback>,
) -> Result<CovSamplerResult> {
    let k = cfg.k;
    if !cfg.k0.is_finite() || cfg.k0 < 0.0 {
        return Err(BfError::InvalidInput(format!(
            "k0 must be finite and >= 0 (got {})",
            cfg.k0
        )));
    }
    if !cfg.df0.is_finite() || cfg.df0 < 0.0 {
        return Err(BfError::InvalidInput(format!(
            "df0 must be finite and >= 0 (got {})",
            cfg.df0
        )));
    }
    let retained = validate_mcmc_schedule(cfg.samples, cfg.burnin, cfg.thinning, cfg.chains)?;
    if cfg.data.len() != cfg.n * k {
        return Err(BfError::InvalidInput(format!(
            "Data length {} does not match n * k = {}",
            cfg.data.len(),
            cfg.n * k
        )));
    }

    let (work_data, n_used) = if cfg.pairwise {
        (cfg.data.clone(), cfg.n)
    } else {
        drop_missing_rows(&cfg.data, cfg.n, k)
    };
    validate_data_matrix(&work_data, n_used, k, cfg.pairwise)?;

    let (centered, col_means, missing_by_col) =
        prepare_centered_data(&work_data, n_used, k, cfg.center_data);
    let used_imputation = cfg.pairwise && !missing_by_col.is_empty();
    let df0_eff = cfg.df0.max(k as f64);

    // Precompute complete-case conjugate parameters once across all chains
    let complete_precomp = if !used_imputation {
        Some(precomp_cov_params(&centered, n_used, k, cfg.k0, df0_eff)?)
    } else {
        None
    };

    let exact_posterior_mean_cov = complete_precomp.as_ref().and_then(|p| {
        let denom = p.vn - (k as f64) - 1.0;
        if denom > 0.0 {
            let mut flat = Vec::with_capacity(k * k);
            for r in 0..k {
                for c in 0..k {
                    flat.push(p.tn[(r, c)] / denom);
                }
            }
            Some(flat)
        } else {
            None
        }
    });

    let (split_a, split_b) = odd_even_splits(k);
    let (drop_split_a, drop_split_b) = if k > 2 {
        odd_even_splits(k - 1)
    } else {
        (Vec::new(), Vec::new())
    };
    let need_cor = cfg.standardized || cfg.compute_avg_cor;
    let do_item_alpha = cfg.compute_item_deleted_alpha && k > 2;
    let do_item_l2 = cfg.compute_item_deleted_lambda2 && k > 2;
    let do_item_sh = cfg.compute_item_deleted_splithalf && k > 2;
    let mu_imp: Vec<f64> = if cfg.center_data {
        vec![0.0; k]
    } else {
        col_means.clone()
    };

    let tracker = ProgressTracker::new(
        on_progress,
        cfg.chains * cfg.samples,
        "Sampling covariance posterior",
    );

    struct ChainOut {
        alpha: Vec<f64>,
        lambda2: Vec<f64>,
        splithalf: Vec<f64>,
        avg_cor: Vec<f64>,
        item_alpha: Vec<Vec<f64>>,
        item_l2: Vec<Vec<f64>>,
        item_sh: Vec<Vec<f64>>,
        cov_draws: Vec<Vec<f64>>,
    }

    let chain_results: Result<Vec<ChainOut>> = (0..cfg.chains)
        .into_par_iter()
        .map(|c_idx| {
            let mut rng = ChaCha8Rng::seed_from_u64(chain_seed(cfg.seed, 101, c_idx));
            let mut out = ChainOut {
                alpha: if cfg.compute_alpha {
                    Vec::with_capacity(retained)
                } else {
                    Vec::new()
                },
                lambda2: if cfg.compute_lambda2 {
                    Vec::with_capacity(retained)
                } else {
                    Vec::new()
                },
                splithalf: if cfg.compute_splithalf {
                    Vec::with_capacity(retained)
                } else {
                    Vec::new()
                },
                avg_cor: if cfg.compute_avg_cor {
                    Vec::with_capacity(retained)
                } else {
                    Vec::new()
                },
                item_alpha: if do_item_alpha {
                    (0..k).map(|_| Vec::with_capacity(retained)).collect()
                } else {
                    Vec::new()
                },
                item_l2: if do_item_l2 {
                    (0..k).map(|_| Vec::with_capacity(retained)).collect()
                } else {
                    Vec::new()
                },
                item_sh: if do_item_sh {
                    (0..k).map(|_| Vec::with_capacity(retained)).collect()
                } else {
                    Vec::new()
                },
                cov_draws: if cfg.return_cov_draws {
                    Vec::with_capacity(retained)
                } else {
                    Vec::new()
                },
            };

            let mut dat_complete = if used_imputation {
                let mut d = centered.clone();
                for (col, rows) in &missing_by_col {
                    let fill = mu_imp[*col];
                    for &r in rows {
                        d[r * k + *col] = fill;
                    }
                }
                d
            } else {
                Vec::new()
            };

            let mut pending_ticks = 0usize;
            for iter in 0..cfg.samples {
                let cc = if used_imputation {
                    let pars = precomp_cov_params(&dat_complete, n_used, k, cfg.k0, df0_eff)?;
                    let cmat = sample_inv_wishart_from_chol(pars.vn, &pars.chol_l, &mut rng)?;
                    impute_missing_cells(
                        &mut dat_complete,
                        k,
                        &missing_by_col,
                        &cmat,
                        &mu_imp,
                        &mut rng,
                    )?;
                    cmat
                } else {
                    let pars = complete_precomp.as_ref().unwrap();
                    sample_inv_wishart_from_chol(pars.vn, &pars.chol_l, &mut rng)?
                };

                if iter >= cfg.burnin && (iter - cfg.burnin) % cfg.thinning == 0 {
                    let cor_opt = if need_cor {
                        Some(cov_to_cor(&cc))
                    } else {
                        None
                    };
                    let mat_for_al = if cfg.standardized {
                        cor_opt.as_ref().unwrap()
                    } else {
                        &cc
                    };

                    if cfg.compute_alpha {
                        out.alpha.push(cronbach_alpha_from_cov(mat_for_al));
                    }
                    if cfg.compute_lambda2 {
                        out.lambda2.push(guttman_lambda2_from_cov(mat_for_al));
                    }
                    if cfg.compute_splithalf {
                        // Matches jaspReliabilityNg: split-half always operates on raw covariance
                        // (standardized = true uses Spearman-Brown on half-sum variances/covariances).
                        out.splithalf.push(splithalf_from_cov(
                            &cc,
                            &split_a,
                            &split_b,
                            cfg.standardized,
                        ));
                    }
                    if cfg.compute_avg_cor {
                        out.avg_cor
                            .push(avg_inter_item_cor_from_cov(cor_opt.as_ref().unwrap()));
                    }
                    if do_item_alpha || do_item_l2 || do_item_sh {
                        for item in 0..k {
                            if do_item_alpha || do_item_l2 {
                                let sub = submatrix_drop(mat_for_al, item);
                                if do_item_alpha {
                                    out.item_alpha[item].push(cronbach_alpha_from_cov(&sub));
                                }
                                if do_item_l2 {
                                    out.item_l2[item].push(guttman_lambda2_from_cov(&sub));
                                }
                            }
                            if do_item_sh {
                                let sub_cov = submatrix_drop(&cc, item);
                                out.item_sh[item].push(splithalf_from_cov(
                                    &sub_cov,
                                    &drop_split_a,
                                    &drop_split_b,
                                    cfg.standardized,
                                ));
                            }
                        }
                    }
                    if cfg.return_cov_draws {
                        let mut flat = Vec::with_capacity(k * k);
                        for r in 0..k {
                            for c in 0..k {
                                flat.push(cc[(r, c)]);
                            }
                        }
                        out.cov_draws.push(flat);
                    }
                }

                pending_ticks += 1;
                if pending_ticks >= 32 || iter + 1 == cfg.samples {
                    tracker.tick(pending_ticks)?;
                    pending_ticks = 0;
                }
            }
            Ok(out)
        })
        .collect();

    let chains_out = chain_results?;

    let collect_scale = |enabled: bool, extract: fn(&ChainOut) -> &Vec<f64>| {
        if !enabled {
            return (None, None);
        }
        let ch: Vec<Vec<f64>> = chains_out.iter().map(|co| extract(co).clone()).collect();
        let sum = ChainParamSummary::from_chains(&ch, cfg.ci_level);
        (Some(ch), Some(sum))
    };

    let (alpha_chains, alpha_summary) = collect_scale(cfg.compute_alpha, |c| &c.alpha);
    let (lambda2_chains, lambda2_summary) = collect_scale(cfg.compute_lambda2, |c| &c.lambda2);
    let (splithalf_chains, splithalf_summary) =
        collect_scale(cfg.compute_splithalf, |c| &c.splithalf);
    let (avg_cor_chains, avg_cor_summary) = collect_scale(cfg.compute_avg_cor, |c| &c.avg_cor);

    let collect_item = |enabled: bool, extract: fn(&ChainOut) -> &Vec<Vec<f64>>| {
        if !enabled {
            return (None, None);
        }
        let total_draws = cfg.chains * retained;
        let mut draws: Vec<Vec<f64>> = (0..k).map(|_| Vec::with_capacity(total_draws)).collect();
        for co in &chains_out {
            let src = extract(co);
            for item in 0..k {
                draws[item].extend_from_slice(&src[item]);
            }
        }
        let summaries: Vec<PosteriorDrawSummary> = draws
            .iter()
            .map(|d| summarize_draws(d, cfg.ci_level))
            .collect();
        (Some(draws), Some(summaries))
    };

    let (item_deleted_alpha_draws, item_deleted_alpha_summaries) =
        collect_item(do_item_alpha, |c| &c.item_alpha);
    let (item_deleted_lambda2_draws, item_deleted_lambda2_summaries) =
        collect_item(do_item_l2, |c| &c.item_l2);
    let (item_deleted_splithalf_draws, item_deleted_splithalf_summaries) =
        collect_item(do_item_sh, |c| &c.item_sh);

    let cov_draws = if cfg.return_cov_draws {
        let mut all = Vec::with_capacity(cfg.chains * retained);
        for co in &chains_out {
            all.extend(co.cov_draws.iter().cloned());
        }
        Some(all)
    } else {
        None
    };

    let prior = if cfg.compute_prior {
        let n_pr = cfg.prior_samples.max(1);
        Some(sample_cov_prior(
            k,
            cfg.k0,
            df0_eff,
            cfg.standardized,
            n_pr,
            chain_seed(cfg.seed, 999, 0),
        )?)
    } else {
        None
    };

    Ok(CovSamplerResult {
        n_used,
        k,
        n_chains: cfg.chains,
        draws_per_chain: retained,
        used_imputation,
        df0_effective: df0_eff,
        exact_posterior_mean_cov,
        alpha_chains,
        alpha_summary,
        lambda2_chains,
        lambda2_summary,
        splithalf_chains,
        splithalf_summary,
        avg_cor_chains,
        avg_cor_summary,
        item_deleted_alpha_draws,
        item_deleted_alpha_summaries,
        item_deleted_lambda2_draws,
        item_deleted_lambda2_summaries,
        item_deleted_splithalf_draws,
        item_deleted_splithalf_summaries,
        prior,
        cov_draws,
    })
}

/// Sample prior draws for covariance-derived reliability coefficients (`Bayesrel:::priorSampUni`).
///
/// Draws `Sigma ~ InvWishart(max(df0, k), k0 * I_k)` and evaluates alpha, lambda-2, split-half,
/// and average inter-item correlation.
// @method: rel-cov-prior
pub fn sample_cov_prior(
    k: usize,
    k0: f64,
    df0: f64,
    standardized: bool,
    n_samples: usize,
    seed: u64,
) -> Result<CovPriorResult> {
    if k < 2 {
        return Err(BfError::InvalidInput(
            "Prior reliability sampling requires k >= 2".into(),
        ));
    }
    if !k0.is_finite() || k0 <= 0.0 {
        return Err(BfError::InvalidInput(format!(
            "Prior Inverse-Wishart scale k0 must be finite and > 0 (got {k0})"
        )));
    }
    if !df0.is_finite() || df0 < 0.0 {
        return Err(BfError::InvalidInput(format!(
            "Prior Inverse-Wishart df0 must be finite and >= 0 (got {df0})"
        )));
    }
    let v0 = df0.max(k as f64);
    let chol_l = DMatrix::<f64>::from_diagonal_element(k, k, k0.sqrt());
    let (split_a, split_b) = odd_even_splits(k);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let mut alpha = Vec::with_capacity(n_samples);
    let mut lambda2 = Vec::with_capacity(n_samples);
    let mut splithalf = Vec::with_capacity(n_samples);
    let mut avg_inter_item_cor = Vec::with_capacity(n_samples);

    for _ in 0..n_samples {
        let cm = sample_inv_wishart_from_chol(v0, &chol_l, &mut rng)?;
        let cor = cov_to_cor(&cm);
        let mat_al = if standardized { &cor } else { &cm };
        alpha.push(cronbach_alpha_from_cov(mat_al));
        lambda2.push(guttman_lambda2_from_cov(mat_al));
        splithalf.push(splithalf_from_cov(&cm, &split_a, &split_b, standardized));
        avg_inter_item_cor.push(avg_inter_item_cor_from_cov(&cor));
    }

    Ok(CovPriorResult {
        alpha,
        lambda2,
        splithalf,
        avg_inter_item_cor,
    })
}

/// Result of 2x2 Inverse-Wishart item-rest correlation posterior sampling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ItemRestResult {
    pub n_used: usize,
    pub chains: Vec<Vec<f64>>,
    pub draws: Vec<f64>,
    pub summary: ChainParamSummary,
}

/// Posterior sampling of item-rest correlation via 2x2 conjugate Inverse-Wishart (`covSamp`),
/// matching `jaspReliabilityNg::.rub_item_rest_one_impl`.
#[allow(clippy::too_many_arguments)]
pub fn sample_item_rest_correlation(
    item: &[f64],
    rest: &[f64],
    samples: usize,
    burnin: usize,
    thinning: usize,
    chains: usize,
    k0: f64,
    df0: f64,
    ci_level: f64,
    seed: u64,
    on_progress: Option<ReliabilityProgressCallback>,
) -> Result<ItemRestResult> {
    if item.len() != rest.len() {
        return Err(BfError::InvalidInput(
            "item and rest vectors must have equal length".into(),
        ));
    }
    let mut data = Vec::with_capacity(item.len() * 2);
    let mut n = 0usize;
    for (&x, &y) in item.iter().zip(rest.iter()) {
        if x.is_finite() && y.is_finite() {
            data.push(x);
            data.push(y);
            n += 1;
        }
    }
    if n < 3 {
        return Err(BfError::InsufficientData(format!(
            "Item-rest correlation requires at least 3 complete observations (got {n})"
        )));
    }
    let cfg = CovSamplerConfig {
        data,
        n,
        k: 2,
        samples,
        burnin,
        thinning,
        chains,
        pairwise: false,
        center_data: false,
        k0,
        df0: df0.max(2.0),
        standardized: false,
        ci_level,
        compute_alpha: false,
        compute_lambda2: false,
        compute_splithalf: false,
        compute_avg_cor: true,
        compute_item_deleted_alpha: false,
        compute_item_deleted_lambda2: false,
        compute_item_deleted_splithalf: false,
        compute_prior: false,
        prior_samples: 0,
        return_cov_draws: false,
        seed,
    };
    let res = sample_reliability_cov(&cfg, on_progress)?;
    let ch = res.avg_cor_chains.unwrap_or_default();
    let draws: Vec<f64> = ch.iter().flat_map(|c| c.iter().copied()).collect();
    let summary = res.avg_cor_summary.unwrap();
    Ok(ItemRestResult {
        n_used: n,
        chains: ch,
        draws,
        summary,
    })
}

// ── Single-Factor Bayesian CFA Gibbs Sampler (McDonald's omega) ───────────────

/// Configuration for the single-factor Bayesian CFA Gibbs sampler (`Bayesrel:::omegaSampler`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmegaUniConfig {
    /// Row-major `n x k` data matrix (`f64::NAN` for missing values).
    pub data: Vec<f64>,
    pub n: usize,
    pub k: usize,
    /// Total MCMC iterations per chain INCLUDING `burnin`.
    pub samples: usize,
    pub burnin: usize,
    pub thinning: usize,
    pub chains: usize,
    pub pairwise: bool,
    pub center_data: bool,
    /// Inverse-Gamma shape for residual variances `psi_j` (default `2.0`).
    pub a0: f64,
    /// Inverse-Gamma rate/scale for residual variances `psi_j` (default `1.0`).
    pub b0: f64,
    /// Normal prior mean for factor loadings `lambda_j` (default `0.0`).
    pub m0: f64,
    pub standardized: bool,
    pub ci_level: f64,
    pub compute_fit_measures: bool,
    pub fit_ci_level: f64,
    pub cutoff_rmsea: f64,
    pub cutoff_cfi_tli: f64,
    pub compute_ppc: bool,
    pub compute_prior: bool,
    pub prior_samples: usize,
    pub seed: u64,
}

/// Output of the null independence model Gibbs sampler (`Bayesrel:::omegaSamplerNull`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmegaNullResult {
    pub n_chains: usize,
    pub draws_per_chain: usize,
    /// Retained residual variance vectors `psi_draws[chain][draw][item]`.
    pub psi_chains: Vec<Vec<Vec<f64>>>,
}

/// Output of the single-factor Bayesian CFA Gibbs sampler (`sample_reliability_omega`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OmegaUniResult {
    pub n_used: usize,
    pub k: usize,
    pub n_chains: usize,
    pub draws_per_chain: usize,
    pub used_imputation: bool,
    pub omega_unstd_chains: Vec<Vec<f64>>,
    pub omega_unstd_summary: ChainParamSummary,
    pub omega_std_chains: Vec<Vec<f64>>,
    pub omega_std_summary: ChainParamSummary,
    /// Retained loadings `loadings_chains[chain][draw][item]`.
    pub loadings_chains: Vec<Vec<Vec<f64>>>,
    /// Retained residual variances `residuals_chains[chain][draw][item]`.
    pub residuals_chains: Vec<Vec<Vec<f64>>>,
    /// Retained factor variances `factor_var_chains[chain][draw]`.
    pub factor_var_chains: Vec<Vec<f64>>,
    pub std_loadings_mean: Vec<f64>,
    pub std_loadings_median: Vec<f64>,
    pub fit_measures: Option<BayesianFitResult>,
    pub ppc: Option<PpcEigenvaluesResult>,
    pub prior_omega: Option<Vec<f64>>,
}

/// One Gibbs sweep of `Bayesrel:::sampleFMParams` (Lee 2007, p. 81 ff.).
#[allow(clippy::too_many_arguments)]
fn sample_fm_params_step(
    data: &[f64],
    n: usize,
    k: usize,
    wi: &mut [f64],
    phi: &mut f64,
    a0: f64,
    b0: f64,
    m0: f64,
    h0k: f64,
    r0: f64,
    p0: f64,
    lambda: &mut [f64],
    psi: &mut [f64],
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let nf = n as f64;
    let inv_h0 = 1.0 / h0k;
    let w_ss: f64 = wi.iter().map(|&w| w * w).sum();
    let ak_inv = inv_h0 + w_ss;
    let ak_var = 1.0 / ak_inv;
    let sqrt_phi = (*phi).max(1e-15).sqrt();
    let shape_psi = 0.5 * nf + a0;

    for j in 0..k {
        let mut wy = 0.0;
        let mut y_ss = 0.0;
        for r in 0..n {
            let y = data[r * k + j];
            wy += wi[r] * y;
            y_ss += y * y;
        }
        let ak = ak_var * (inv_h0 * m0 + wy);
        let prior_ss = m0 * m0 * inv_h0;
        let mut rss = y_ss + prior_ss - ak * ak * ak_inv;
        if rss < 1e-12 * (y_ss + prior_ss) {
            // Cancellation-safe exact completing-the-square sum of squares
            let mut exact_rss = (ak - m0) * (ak - m0) * inv_h0;
            for r in 0..n {
                let resid = data[r * k + j] - wi[r] * ak;
                exact_rss += resid * resid;
            }
            rss = exact_rss;
        }
        let bek = (b0 + 0.5 * rss).max(1e-15);
        let inv_psi = sample_gamma_rate(shape_psi, bek, rng)?;
        let p_j = 1.0 / inv_psi;
        let z: f64 = StandardNormal.sample(rng);
        psi[j] = p_j;
        lambda[j] = ak * sqrt_phi + (p_j * ak_var).sqrt() * z;
    }

    // Label-switching / sign-flip identification: enforce non-negative mean loading
    let mean_lam: f64 = lambda.iter().sum::<f64>() / (k as f64);
    if mean_lam < 0.0 {
        for l in lambda.iter_mut() {
            *l = -*l;
        }
    }

    // Factor scores posterior: wi_r | Y_r, lambda, psi, phi ~ N(m_r, V)
    let mut prec_w = 1.0 / (*phi).max(1e-15);
    for j in 0..k {
        prec_w += (lambda[j] * lambda[j]) / psi[j];
    }
    let v_w = 1.0 / prec_w;
    let sd_w = v_w.sqrt();
    for r in 0..n {
        let mut lin = 0.0;
        let row = &data[r * k..(r + 1) * k];
        for j in 0..k {
            lin += (lambda[j] / psi[j]) * row[j];
        }
        let m_r = v_w * lin;
        let z: f64 = StandardNormal.sample(rng);
        wi[r] = m_r + sd_w * z;
    }
    // Fix factor variance to 1 to identify the model
    normalize_by_sd(wi);

    // Factor variance update: phi ~ InvWishart_1(n + p0, sum(wi^2) + R0)
    let w_ss_new: f64 = wi.iter().map(|&w| w * w).sum();
    let chi_df = nf + p0;
    let chi = ChiSquared::new(chi_df)
        .map_err(|e| BfError::Numerical(format!("ChiSquared({chi_df}) error: {e}")))?;
    let x = chi.sample(rng).max(1e-100);
    *phi = (w_ss_new + r0) / x;

    Ok(())
}

/// Sample the single-factor Bayesian CFA model (`Bayesrel:::omegaSampler`) for McDonald's omega.
///
/// Supports complete cases and conditional Gaussian missing-data imputation, parallel multi-chain
/// execution via Rayon, cooperative cancellation, Vehtari split-R-hat / ESS, Bayesian SEM fit
/// measures (`B-LR`, `B-SRMR`, `B-RMSEA`, `B-CFI`, `B-TLI`), eigenvalue PPC, and prior sampling.
// @method: rel-omega-uni-gibbs
pub fn sample_reliability_omega(
    cfg: &OmegaUniConfig,
    on_progress: Option<ReliabilityProgressCallback>,
) -> Result<OmegaUniResult> {
    let k = cfg.k;
    if !cfg.a0.is_finite() || cfg.a0 < 0.0 || !cfg.b0.is_finite() || cfg.b0 < 0.0 {
        return Err(BfError::InvalidInput(format!(
            "Inverse-Gamma hyperparameters a0={}, b0={} must be finite and >= 0",
            cfg.a0, cfg.b0
        )));
    }
    if !cfg.m0.is_finite() {
        return Err(BfError::InvalidInput("m0 must be finite".into()));
    }
    let retained = validate_mcmc_schedule(cfg.samples, cfg.burnin, cfg.thinning, cfg.chains)?;
    if cfg.data.len() != cfg.n * k {
        return Err(BfError::InvalidInput(format!(
            "Data length {} does not match n * k = {}",
            cfg.data.len(),
            cfg.n * k
        )));
    }

    let (work_data, n_used) = if cfg.pairwise {
        (cfg.data.clone(), cfg.n)
    } else {
        drop_missing_rows(&cfg.data, cfg.n, k)
    };
    validate_data_matrix(&work_data, n_used, k, cfg.pairwise)?;

    let (centered, col_means, missing_by_col) =
        prepare_centered_data(&work_data, n_used, k, cfg.center_data);
    let used_imputation = cfg.pairwise && !missing_by_col.is_empty();
    let mu_imp: Vec<f64> = if cfg.center_data {
        vec![0.0; k]
    } else {
        col_means.clone()
    };

    let h0k = 1.0;
    let r0 = k as f64;
    let p0 = (k + 2) as f64;
    let need_impl_cov = cfg.compute_fit_measures || cfg.compute_ppc;

    let tracker = ProgressTracker::new(
        on_progress.clone(),
        cfg.chains * cfg.samples,
        "Sampling single-factor omega posterior",
    );

    struct OmegaChainOut {
        omega_unstd: Vec<f64>,
        omega_std: Vec<f64>,
        loadings: Vec<Vec<f64>>,
        residuals: Vec<Vec<f64>>,
        factor_var: Vec<f64>,
        impl_covs: Vec<DMatrix<f64>>,
    }

    let chain_results: Result<Vec<OmegaChainOut>> = (0..cfg.chains)
        .into_par_iter()
        .map(|c_idx| {
            let mut rng = ChaCha8Rng::seed_from_u64(chain_seed(cfg.seed, 202, c_idx));

            // drawStart matching Bayesrel:::drawStart
            let chi_p0 = ChiSquared::new(p0)
                .map_err(|e| BfError::Numerical(format!("ChiSquared({p0}) error: {e}")))?;
            let mut phi = r0 / chi_p0.sample(&mut rng).max(1e-100);
            let sd_init = phi.sqrt();
            let mut wi: Vec<f64> = (0..n_used)
                .map(|_| {
                    let z: f64 = StandardNormal.sample(&mut rng);
                    sd_init * z
                })
                .collect();
            normalize_by_sd(&mut wi);

            let mut dat_complete = if used_imputation {
                let mut d = centered.clone();
                for (col, rows) in &missing_by_col {
                    let fill = mu_imp[*col];
                    for &r in rows {
                        d[r * k + *col] = fill;
                    }
                }
                d
            } else {
                Vec::new()
            };

            let mut lambda = vec![0.0; k];
            let mut psi = vec![1.0; k];
            let mut out = OmegaChainOut {
                omega_unstd: Vec::with_capacity(retained),
                omega_std: Vec::with_capacity(retained),
                loadings: Vec::with_capacity(retained),
                residuals: Vec::with_capacity(retained),
                factor_var: Vec::with_capacity(retained),
                impl_covs: if need_impl_cov {
                    Vec::with_capacity(retained)
                } else {
                    Vec::new()
                },
            };

            let mut pending_ticks = 0usize;
            for iter in 0..cfg.samples {
                let data_slice: &[f64] = if used_imputation {
                    &dat_complete
                } else {
                    &centered
                };
                sample_fm_params_step(
                    data_slice,
                    n_used,
                    k,
                    &mut wi,
                    &mut phi,
                    cfg.a0,
                    cfg.b0,
                    cfg.m0,
                    h0k,
                    r0,
                    p0,
                    &mut lambda,
                    &mut psi,
                    &mut rng,
                )?;

                let cc_opt = if used_imputation || (need_impl_cov && iter >= cfg.burnin && (iter - cfg.burnin) % cfg.thinning == 0) {
                    Some(impl_cov_unidimensional(&lambda, &psi, phi))
                } else {
                    None
                };

                if used_imputation {
                    impute_missing_cells(
                        &mut dat_complete,
                        k,
                        &missing_by_col,
                        cc_opt.as_ref().unwrap(),
                        &mu_imp,
                        &mut rng,
                    )?;
                }

                if iter >= cfg.burnin && (iter - cfg.burnin) % cfg.thinning == 0 {
                    out.omega_unstd
                        .push(omega_unidimensional(&lambda, &psi, false));
                    out.omega_std
                        .push(omega_unidimensional(&lambda, &psi, true));
                    out.loadings.push(lambda.clone());
                    out.residuals.push(psi.clone());
                    out.factor_var.push(phi);
                    if need_impl_cov {
                        out.impl_covs.push(cc_opt.unwrap());
                    }
                }

                pending_ticks += 1;
                if pending_ticks >= 16 || iter + 1 == cfg.samples {
                    tracker.tick(pending_ticks)?;
                    pending_ticks = 0;
                }
            }

            Ok(out)
        })
        .collect();

    let chains_out = chain_results?;
    let total_draws = cfg.chains * retained;

    let omega_unstd_chains: Vec<Vec<f64>> = chains_out.iter().map(|c| c.omega_unstd.clone()).collect();
    let omega_std_chains: Vec<Vec<f64>> = chains_out.iter().map(|c| c.omega_std.clone()).collect();
    let omega_unstd_summary = ChainParamSummary::from_chains(&omega_unstd_chains, cfg.ci_level);
    let omega_std_summary = ChainParamSummary::from_chains(&omega_std_chains, cfg.ci_level);

    let loadings_chains: Vec<Vec<Vec<f64>>> = chains_out.iter().map(|c| c.loadings.clone()).collect();
    let residuals_chains: Vec<Vec<Vec<f64>>> =
        chains_out.iter().map(|c| c.residuals.clone()).collect();
    let factor_var_chains: Vec<Vec<f64>> = chains_out.iter().map(|c| c.factor_var.clone()).collect();

    // Posterior mean & median standardized loadings + plug-in mean parameters
    let mut std_load_per_item: Vec<Vec<f64>> = (0..k)
        .map(|_| Vec::with_capacity(total_draws))
        .collect();
    let mut lambda_mean = vec![0.0; k];
    let mut psi_mean = vec![0.0; k];
    let mut phi_mean = 0.0;
    for co in &chains_out {
        for d in 0..retained {
            let sl = standardize_loadings(&co.loadings[d], &co.residuals[d]);
            for j in 0..k {
                std_load_per_item[j].push(sl[j]);
                lambda_mean[j] += co.loadings[d][j];
                psi_mean[j] += co.residuals[d][j];
            }
            phi_mean += co.factor_var[d];
        }
    }
    let td_f = total_draws as f64;
    for j in 0..k {
        lambda_mean[j] /= td_f;
        psi_mean[j] /= td_f;
    }
    phi_mean /= td_f;

    let mut std_loadings_mean = Vec::with_capacity(k);
    let mut std_loadings_median = Vec::with_capacity(k);
    for draws_j in &std_load_per_item {
        let s = summarize_draws(draws_j, cfg.ci_level);
        std_loadings_mean.push(s.mean);
        std_loadings_median.push(s.median);
    }

    let flat_impl_covs: Vec<DMatrix<f64>> = if need_impl_cov {
        let mut v = Vec::with_capacity(total_draws);
        for co in &chains_out {
            v.extend(co.impl_covs.iter().cloned());
        }
        v
    } else {
        Vec::new()
    };

    let obs_cov_opt = if need_impl_cov {
        Some(if used_imputation {
            sample_cov_pairwise(&centered, n_used, k)?
        } else {
            sample_cov_complete(&centered, n_used, k)
        })
    } else {
        None
    };

    let fit_measures = if cfg.compute_fit_measures {
        let obs_cov = obs_cov_opt.as_ref().unwrap();
        let impl_m = impl_cov_unidimensional(&lambda_mean, &psi_mean, phi_mean);
        if used_imputation {
            Some(compute_bayesian_fit_indices(
                obs_cov,
                &flat_impl_covs,
                Some(&impl_m),
                n_used,
                true,
                None,
                cfg.fit_ci_level,
                cfg.cutoff_rmsea,
                cfg.cutoff_cfi_tli,
            )?)
        } else {
            let null_res = sample_reliability_omega_null(
                &centered,
                n_used,
                k,
                cfg.samples,
                cfg.burnin,
                cfg.thinning,
                cfg.chains,
                false,
                cfg.a0,
                cfg.b0,
                chain_seed(cfg.seed, 303, 0),
                on_progress,
            )?;
            let flat_null: Vec<Vec<f64>> = null_res
                .psi_chains
                .into_iter()
                .flat_map(|c| c.into_iter())
                .collect();
            Some(compute_bayesian_fit_indices(
                obs_cov,
                &flat_impl_covs,
                Some(&impl_m),
                n_used,
                false,
                Some(&flat_null),
                cfg.fit_ci_level,
                cfg.cutoff_rmsea,
                cfg.cutoff_cfi_tli,
            )?)
        }
    } else {
        None
    };

    let ppc = if cfg.compute_ppc {
        Some(compute_ppc_eigenvalues(
            obs_cov_opt.as_ref().unwrap(),
            &flat_impl_covs,
            n_used,
            chain_seed(cfg.seed, 404, 0),
        )?)
    } else {
        None
    };

    let prior_omega = if cfg.compute_prior {
        let n_pr = cfg.prior_samples.max(1);
        Some(sample_omega_uni_prior(
            k,
            cfg.a0,
            cfg.b0,
            cfg.m0,
            cfg.standardized,
            n_pr,
            chain_seed(cfg.seed, 505, 0),
        )?)
    } else {
        None
    };

    Ok(OmegaUniResult {
        n_used,
        k,
        n_chains: cfg.chains,
        draws_per_chain: retained,
        used_imputation,
        omega_unstd_chains,
        omega_unstd_summary,
        omega_std_chains,
        omega_std_summary,
        loadings_chains,
        residuals_chains,
        factor_var_chains,
        std_loadings_mean,
        std_loadings_median,
        fit_measures,
        ppc,
        prior_omega,
    })
}

/// Sample the diagonal independence null model (`Bayesrel:::omegaSamplerNull`) used for B-CFI and B-TLI.
///
/// For complete centered data `Y`, draws `psi_j^{-1} ~ Gamma(n / 2 + a0, b0 + 0.5 * sum_r Y_{rj}^2)`
/// independently for each item `j = 1, ..., k`. With missing data (`pairwise = true`), alternates
/// conditional Gaussian imputation `Y_{rj} ~ N(0, psi_j)` with `psi` updates.
// @method: rel-omega-null-gibbs
#[allow(clippy::too_many_arguments)]
pub fn sample_reliability_omega_null(
    data: &[f64],
    n: usize,
    k: usize,
    samples: usize,
    burnin: usize,
    thinning: usize,
    chains: usize,
    pairwise: bool,
    a0: f64,
    b0: f64,
    seed: u64,
    on_progress: Option<ReliabilityProgressCallback>,
) -> Result<OmegaNullResult> {
    let retained = validate_mcmc_schedule(samples, burnin, thinning, chains)?;
    validate_data_matrix(data, n, k, pairwise)?;
    let (centered, _, missing_by_col) = prepare_centered_data(data, n, k, true);
    let used_imputation = pairwise && !missing_by_col.is_empty();
    let nf = n as f64;
    let shape = 0.5 * nf + a0;

    // Precompute column sums of squares for complete-case fast path
    let complete_rates: Vec<f64> = if !used_imputation {
        (0..k)
            .map(|j| {
                let ss: f64 = (0..n).map(|r| centered[r * k + j].powi(2)).sum();
                (b0 + 0.5 * ss).max(1e-15)
            })
            .collect()
    } else {
        Vec::new()
    };

    let tracker = ProgressTracker::new(
        on_progress,
        chains * samples,
        "Sampling null independence model",
    );

    let psi_chains: Result<Vec<Vec<Vec<f64>>>> = (0..chains)
        .into_par_iter()
        .map(|c_idx| {
            let mut rng = ChaCha8Rng::seed_from_u64(chain_seed(seed, 606, c_idx));
            let mut dat_complete = if used_imputation {
                let mut d = centered.clone();
                for (col, rows) in &missing_by_col {
                    for &r in rows {
                        d[r * k + *col] = 0.0;
                    }
                }
                d
            } else {
                Vec::new()
            };
            let mut out = Vec::with_capacity(retained);
            let mut psi = vec![0.0; k];
            let mut pending = 0usize;

            for iter in 0..samples {
                if used_imputation {
                    for j in 0..k {
                        let ss: f64 = (0..n).map(|r| dat_complete[r * k + j].powi(2)).sum();
                        let rate = (b0 + 0.5 * ss).max(1e-15);
                        psi[j] = 1.0 / sample_gamma_rate(shape, rate, &mut rng)?;
                    }
                    // Diagonal covariance => conditional distribution for missing cell (r, c) is N(0, psi[c])
                    for (col, rows) in &missing_by_col {
                        let sd = psi[*col].sqrt();
                        for &r in rows {
                            let z: f64 = StandardNormal.sample(&mut rng);
                            dat_complete[r * k + *col] = sd * z;
                        }
                    }
                } else {
                    for j in 0..k {
                        psi[j] = 1.0 / sample_gamma_rate(shape, complete_rates[j], &mut rng)?;
                    }
                }

                if iter >= burnin && (iter - burnin) % thinning == 0 {
                    out.push(psi.clone());
                }
                pending += 1;
                if pending >= 32 || iter + 1 == samples {
                    tracker.tick(pending)?;
                    pending = 0;
                }
            }
            Ok(out)
        })
        .collect();

    Ok(OmegaNullResult {
        n_chains: chains,
        draws_per_chain: retained,
        psi_chains: psi_chains?,
    })
}

/// Sample prior draws for unidimensional McDonald's omega (`Bayesrel:::priorSampUni`).
///
/// For each draw: `psi_j ~ InvGamma(a0, b0)`, `lambda_j ~ N(m0, psi_j)` (`H0 = 1`),
/// then evaluates unstandardized or standardized omega.
// @method: rel-omega-uni-prior
pub fn sample_omega_uni_prior(
    k: usize,
    a0: f64,
    b0: f64,
    m0: f64,
    standardized: bool,
    n_samples: usize,
    seed: u64,
) -> Result<Vec<f64>> {
    if k < 2 {
        return Err(BfError::InvalidInput(
            "Unidimensional omega prior requires k >= 2".into(),
        ));
    }
    if !a0.is_finite() || a0 <= 0.0 || !b0.is_finite() || b0 <= 0.0 {
        return Err(BfError::InvalidInput(format!(
            "Prior sampling requires strictly positive a0={a0}, b0={b0}"
        )));
    }
    if !m0.is_finite() {
        return Err(BfError::InvalidInput("m0 must be finite".into()));
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(n_samples);
    let mut lam = vec![0.0; k];
    let mut psi = vec![0.0; k];
    for _ in 0..n_samples {
        for j in 0..k {
            let p_j = 1.0 / sample_gamma_rate(a0, b0, &mut rng)?;
            let z: f64 = StandardNormal.sample(&mut rng);
            psi[j] = p_j;
            lam[j] = m0 + p_j.sqrt() * z;
        }
        out.push(omega_unidimensional(&lam, &psi, standardized));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_unidimensional_data(n: usize, seed: u64) -> Vec<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let lam: [f64; 5] = [0.8, 0.75, 0.7, 0.65, 0.6];
        let psi: [f64; 5] = [0.36, 0.44, 0.51, 0.58, 0.64];
        let k = lam.len();
        let mut data = Vec::with_capacity(n * k);
        for _ in 0..n {
            let f: f64 = StandardNormal.sample(&mut rng);
            for j in 0..k {
                let e: f64 = StandardNormal.sample(&mut rng);
                data.push(lam[j] * f + psi[j].sqrt() * e);
            }
        }
        data
    }

    #[test]
    fn cov_sampler_matches_exact_conjugate_mean_and_recovers_alpha() {
        let n = 120;
        let k = 5;
        let data = synthetic_unidimensional_data(n, 2026);
        let cfg = CovSamplerConfig {
            data,
            n,
            k,
            samples: 1500,
            burnin: 100,
            thinning: 1,
            chains: 3,
            pairwise: false,
            center_data: true,
            k0: 1e-10,
            df0: 0.0,
            standardized: false,
            ci_level: 0.95,
            compute_alpha: true,
            compute_lambda2: true,
            compute_splithalf: true,
            compute_avg_cor: true,
            compute_item_deleted_alpha: true,
            compute_item_deleted_lambda2: true,
            compute_item_deleted_splithalf: true,
            compute_prior: true,
            prior_samples: 1000,
            return_cov_draws: true,
            seed: 42,
        };
        let res = sample_reliability_cov(&cfg, None).unwrap();
        assert_eq!(res.n_used, n);
        assert_eq!(res.draws_per_chain, 1400);
        let alpha_sum = res.alpha_summary.as_ref().unwrap();
        assert!(alpha_sum.mean > 0.7 && alpha_sum.mean < 0.92);
        assert!(alpha_sum.rhat < 1.05, "rhat={}", alpha_sum.rhat);

        // Verify empirical mean of covariance draws matches exact conjugate posterior mean
        let exact = res.exact_posterior_mean_cov.as_ref().unwrap();
        let draws = res.cov_draws.as_ref().unwrap();
        let mut emp = vec![0.0; k * k];
        for d in draws {
            for i in 0..(k * k) {
                emp[i] += d[i];
            }
        }
        for i in 0..(k * k) {
            emp[i] /= draws.len() as f64;
            assert!(
                (emp[i] - exact[i]).abs() < 0.03,
                "cov[{i}] emp={} vs exact={}",
                emp[i],
                exact[i]
            );
        }
    }

    #[test]
    fn cov_and_omega_handle_missing_data_imputation() {
        let n = 100;
        let k = 5;
        let mut data = synthetic_unidimensional_data(n, 77);
        // Inject ~5% missing entries
        data[0 * k + 1] = f64::NAN;
        data[5 * k + 3] = f64::NAN;
        data[12 * k + 0] = f64::NAN;
        data[33 * k + 4] = f64::NAN;
        data[55 * k + 2] = f64::NAN;

        let cov_cfg = CovSamplerConfig {
            data: data.clone(),
            n,
            k,
            samples: 400,
            burnin: 100,
            thinning: 1,
            chains: 2,
            pairwise: true,
            center_data: true,
            k0: 1e-10,
            df0: 0.0,
            standardized: false,
            ci_level: 0.95,
            compute_alpha: true,
            compute_lambda2: true,
            compute_splithalf: false,
            compute_avg_cor: false,
            compute_item_deleted_alpha: false,
            compute_item_deleted_lambda2: false,
            compute_item_deleted_splithalf: false,
            compute_prior: false,
            prior_samples: 0,
            return_cov_draws: false,
            seed: 9,
        };
        let cov_res = sample_reliability_cov(&cov_cfg, None).unwrap();
        assert!(cov_res.used_imputation);
        assert!(cov_res.alpha_summary.as_ref().unwrap().mean > 0.65);

        let om_cfg = OmegaUniConfig {
            data,
            n,
            k,
            samples: 400,
            burnin: 100,
            thinning: 1,
            chains: 2,
            pairwise: true,
            center_data: true,
            a0: 2.0,
            b0: 1.0,
            m0: 0.0,
            standardized: false,
            ci_level: 0.95,
            compute_fit_measures: true,
            fit_ci_level: 0.90,
            cutoff_rmsea: 0.08,
            cutoff_cfi_tli: 0.90,
            compute_ppc: true,
            compute_prior: true,
            prior_samples: 500,
            seed: 11,
        };
        let om_res = sample_reliability_omega(&om_cfg, None).unwrap();
        assert!(om_res.used_imputation);
        assert!(om_res.omega_unstd_summary.mean > 0.65);
        assert!(om_res.fit_measures.as_ref().unwrap().pairwise);
        assert!(om_res.fit_measures.as_ref().unwrap().srmr_point.is_finite());
        assert_eq!(om_res.ppc.as_ref().unwrap().observed.len(), k);
    }

    #[test]
    fn omega_complete_with_fit_measures_and_cancellation() {
        let n = 120;
        let k = 5;
        let data = synthetic_unidimensional_data(n, 2026);
        let om_cfg = OmegaUniConfig {
            data: data.clone(),
            n,
            k,
            samples: 600,
            burnin: 100,
            thinning: 1,
            chains: 2,
            pairwise: false,
            center_data: true,
            a0: 2.0,
            b0: 1.0,
            m0: 0.0,
            standardized: false,
            ci_level: 0.95,
            compute_fit_measures: true,
            fit_ci_level: 0.90,
            cutoff_rmsea: 0.08,
            cutoff_cfi_tli: 0.90,
            compute_ppc: true,
            compute_prior: false,
            prior_samples: 0,
            seed: 123,
        };
        let res = sample_reliability_omega(&om_cfg, None).unwrap();
        let fm = res.fit_measures.as_ref().unwrap();
        assert!(!fm.pairwise);
        assert!(fm.lr.is_finite() && fm.lr >= 0.0);
        assert!(fm.srmr_point.is_finite() && fm.srmr_point < 0.15);
        assert!(fm.rmsea_mean.is_finite() && fm.rmsea_mean < 0.15);
        assert!(fm.cfi_mean.unwrap() > 0.85);
        assert!(fm.tli_mean.unwrap() > 0.75);

        // Verify cancellation triggers BfError::Cancelled
        let cancel_cb: ReliabilityProgressCallback = std::sync::Arc::new(|_, _, _| false);
        let err = sample_reliability_omega(&om_cfg, Some(cancel_cb)).unwrap_err();
        assert!(matches!(err, BfError::Cancelled));
    }
}
