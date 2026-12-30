//! Multidimensional Bayesian Reliability CFA Gibbs samplers (`Bayesrel::bomegas`):
//! - Second-order factor model (`secondOrder` / `second-order`)
//! - Bi-factor model (`biFactor` / `bi-factor`)
//! - Correlated-factors model (`correlated`)
//!
//! Includes arbitrary factor-to-item membership (with cross-loadings for `secondOrder` and `correlated`),
//! conditional Gaussian missing-data Gibbs imputation, parallel multi-chain Rayon execution,
//! Bayesian SEM fit measures (`B-LR`, `B-SRMR`, `B-RMSEA`), eigenvalue PPC, and exact prior samplers.

use nalgebra::{Cholesky, DMatrix, DVector};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{ChiSquared, Distribution, StandardNormal};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{BfError, Result};

use super::coefficients::{
    compute_bayesian_fit_indices, compute_ppc_eigenvalues, cov_to_cor, impl_cov_bifactor,
    impl_cov_correlated, impl_cov_second_order, omega_correlated, omegas_bifactor,
    omegas_second_order, BayesianFitResult, PpcEigenvaluesResult,
};
use super::{
    chain_seed, drop_missing_rows, impute_missing_cells, normalize_by_sd, prepare_centered_data,
    sample_cov_complete, sample_cov_pairwise, sample_gamma_rate, sample_inv_wishart,
    sample_mvnormal_from_chol, validate_data_matrix, validate_mcmc_schedule, ChainParamSummary,
    ProgressTracker, ReliabilityProgressCallback,
};

/// Multidimensional confirmatory factor model structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MultidimModelType {
    /// Second-order general factor `g` loading on `M` first-order group factors.
    SecondOrder,
    /// Orthogonal general factor `g` + `M` orthogonal specific group factors loading directly on items.
    BiFactor,
    /// `M` correlated first-order factors with Inverse-Wishart correlation/covariance prior.
    Correlated,
}

/// Prior hyperparameters for multidimensional Bayesian CFA (`jaspReliabilityNg` naming, without
/// the upstream `Bayesrel 0.7.9/0.8.0` `b0`/`c0` argument-swap bug).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultidimPriors {
    /// `a0`: Inverse-Gamma shape for manifest item residual variances `theta_i` (default `2.0`).
    pub ig_shape_manifest: f64,
    /// `b0`: Inverse-Gamma rate/scale for manifest item residual variances `theta_i` (default `1.0`).
    pub ig_scale_manifest: f64,
    /// `l0`: Normal prior mean for manifest loadings `lambda_{im}` (default `0.0`).
    pub load_mean_manifest: f64,
    /// `A0`: Prior variance multiplier for manifest loadings `lambda_{im} | theta_i ~ N(l0, theta_i * A0)` (default `1.0`).
    pub load_scale_manifest: f64,
    /// `c0`: Inverse-Gamma shape for group-factor residual variances `psi_{w,m}` in second-order model (default `2.0`).
    pub ig_shape_latent: f64,
    /// `d0`: Inverse-Gamma rate/scale for group-factor residual variances `psi_{w,m}` in second-order model (default `1.0`).
    pub ig_scale_latent: f64,
    /// `beta0`: Normal prior mean for general/latent loadings `beta` (default `0.0`).
    pub load_mean_latent: f64,
    /// `B0`: Prior variance multiplier for general/latent loadings `beta` (default `2.5`).
    pub load_scale_latent: f64,
    /// Inverse-Gamma shape for general/factor score variances (`p0 = 2 * ig_shape_g_factor`, default `2.0`).
    pub ig_shape_g_factor: f64,
    /// Inverse-Gamma rate/scale for general/factor score variances (`R0 = 2 * ig_scale_g_factor`, default `1.0`).
    pub ig_scale_g_factor: f64,
    /// Inverse-Wishart df for correlated-factors latent covariance (`p0 = max(latent_cor_df, M)`, default `2.0`).
    pub latent_cor_df: f64,
    /// Optional explicit override for `p0` (for matching standalone `Bayesrel::bomegas` defaults).
    pub p0_override: Option<f64>,
    /// Optional explicit scalar override for `R0` in second-order/bi-factor models.
    pub r0_scalar_override: Option<f64>,
}

impl Default for MultidimPriors {
    fn default() -> Self {
        Self {
            ig_shape_manifest: 2.0,
            ig_scale_manifest: 1.0,
            load_mean_manifest: 0.0,
            load_scale_manifest: 1.0,
            ig_shape_latent: 2.0,
            ig_scale_latent: 1.0,
            load_mean_latent: 0.0,
            load_scale_latent: 2.5,
            ig_shape_g_factor: 2.0,
            ig_scale_g_factor: 1.0,
            latent_cor_df: 2.0,
            p0_override: None,
            r0_scalar_override: None,
        }
    }
}

/// Configuration for `sample_reliability_multidim`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultidimConfig {
    /// Row-major `n x k` data matrix (`f64::NAN` for missing values).
    pub data: Vec<f64>,
    pub n: usize,
    pub k: usize,
    /// Per-factor 0-based manifest item indices (`factor_items.len() == M >= 2`).
    pub factor_items: Vec<Vec<usize>>,
    pub model_type: MultidimModelType,
    pub priors: MultidimPriors,
    /// Total MCMC iterations per chain INCLUDING `burnin`.
    pub samples: usize,
    pub burnin: usize,
    pub thinning: usize,
    pub chains: usize,
    /// If `true` and `NaN`s exist, run conditional Gaussian Gibbs imputation; if `false`, listwise delete.
    pub impute: bool,
    pub ci_level: f64,
    pub compute_fit_measures: bool,
    pub fit_ci_level: f64,
    pub cutoff_rmsea: f64,
    pub compute_ppc: bool,
    pub compute_prior: bool,
    pub prior_samples: usize,
    pub return_params: bool,
    pub seed: u64,
}

/// Prior draws for multidimensional omega_t (and omega_h for second-order / bi-factor).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultidimPriorResult {
    pub omega_t: Vec<f64>,
    pub omega_h: Option<Vec<f64>>,
}

/// Output of `sample_reliability_multidim`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultidimResult {
    pub n_used: usize,
    pub k: usize,
    pub n_factors: usize,
    pub n_chains: usize,
    pub draws_per_chain: usize,
    pub used_imputation: bool,
    pub omega_h_estimable: bool,
    pub omega_t_chains: Vec<Vec<f64>>,
    pub omega_t_summary: ChainParamSummary,
    pub omega_h_chains: Option<Vec<Vec<f64>>>,
    pub omega_h_summary: Option<ChainParamSummary>,
    pub fit_measures: Option<BayesianFitResult>,
    pub ppc: Option<PpcEigenvaluesResult>,
    pub prior: Option<MultidimPriorResult>,
    /// Optional flattened parameter chains (`lambda` is `k x M` row-major per draw).
    pub lambda_chains: Option<Vec<Vec<Vec<f64>>>>,
    pub beta_chains: Option<Vec<Vec<Vec<f64>>>>,
    pub theta_chains: Option<Vec<Vec<Vec<f64>>>>,
    pub psi_chains: Option<Vec<Vec<Vec<f64>>>>,
    pub phi_chains: Option<Vec<Vec<Vec<f64>>>>,
}

/// Validated indicator structure derived from `factor_items`.
struct FactorStructure {
    k: usize,
    m: usize,
    /// `item_factors[i]` lists factor indices loading on item `i`.
    item_factors: Vec<Vec<usize>>,
    /// `cross_items` lists item indices loading on `> 1` factor.
    cross_items: Vec<usize>,
    /// `simple_items_by_factor[f]` lists items loading ONLY on factor `f`.
    simple_items_by_factor: Vec<Vec<usize>>,
}

fn build_factor_structure(
    k: usize,
    factor_items: &[Vec<usize>],
    model_type: MultidimModelType,
) -> Result<FactorStructure> {
    let m = factor_items.len();
    if m < 2 {
        return Err(BfError::InvalidInput(
            "Multidimensional reliability requires at least 2 factors".into(),
        ));
    }
    let mut imat = vec![false; k * m];
    let mut item_factors: Vec<Vec<usize>> = (0..k).map(|_| Vec::new()).collect();
    for (f, items) in factor_items.iter().enumerate() {
        if items.is_empty() {
            return Err(BfError::InvalidInput(format!(
                "Factor {f} has no assigned indicators"
            )));
        }
        for &it in items {
            if it >= k {
                return Err(BfError::InvalidInput(format!(
                    "Indicator index {it} out of range for k = {k}"
                )));
            }
            if !imat[it * m + f] {
                imat[it * m + f] = true;
                item_factors[it].push(f);
            }
        }
    }
    let mut cross_items = Vec::new();
    let mut simple_items_by_factor: Vec<Vec<usize>> = (0..m).map(|_| Vec::new()).collect();
    for i in 0..k {
        let nf = item_factors[i].len();
        if nf == 0 {
            return Err(BfError::InvalidInput(format!(
                "Item index {i} is not assigned to any factor"
            )));
        } else if nf > 1 {
            if matches!(model_type, MultidimModelType::BiFactor) {
                return Err(BfError::InvalidInput(
                    "Cross-loadings cannot be specified with the bi-factor model.".into(),
                ));
            }
            cross_items.push(i);
        } else {
            simple_items_by_factor[item_factors[i][0]].push(i);
        }
    }
    Ok(FactorStructure {
        k,
        m,
        item_factors,
        cross_items,
        simple_items_by_factor,
    })
}

fn validate_priors(priors: &MultidimPriors) -> Result<()> {
    let non_neg = [
        ("ig_shape_manifest", priors.ig_shape_manifest),
        ("ig_scale_manifest", priors.ig_scale_manifest),
        ("ig_shape_latent", priors.ig_shape_latent),
        ("ig_scale_latent", priors.ig_scale_latent),
    ];
    for (nm, val) in non_neg {
        if !val.is_finite() || val < 0.0 {
            return Err(BfError::InvalidInput(format!(
                "{nm} must be finite and >= 0 (got {val})"
            )));
        }
    }
    let pos = [
        ("load_scale_manifest", priors.load_scale_manifest),
        ("load_scale_latent", priors.load_scale_latent),
        ("ig_shape_g_factor", priors.ig_shape_g_factor),
        ("ig_scale_g_factor", priors.ig_scale_g_factor),
        ("latent_cor_df", priors.latent_cor_df),
    ];
    for (nm, val) in pos {
        if !val.is_finite() || val <= 0.0 {
            return Err(BfError::InvalidInput(format!(
                "{nm} must be finite and > 0 (got {val})"
            )));
        }
    }
    if !priors.load_mean_manifest.is_finite() || !priors.load_mean_latent.is_finite() {
        return Err(BfError::InvalidInput(
            "Prior loading means must be finite".into(),
        ));
    }
    Ok(())
}

/// Build the default correlated-factors Inverse-Wishart scale matrix `R0` (`Bayesrel::bomegas`):
/// off-diagonal entries equal `M`, diagonal entries equal `max(k, M + 1)`.
fn build_corr_r0(k: usize, m: usize) -> DMatrix<f64> {
    let diag_val = (k.max(m + 1)) as f64;
    let off_val = m as f64;
    let mut r0 = DMatrix::<f64>::from_element(m, m, off_val);
    for i in 0..m {
        r0[(i, i)] = diag_val;
    }
    r0
}

/// Resolve `(p0, r0_scalar)` for second-order / bi-factor or `(p0, r0_mat)` for correlated-factors.
fn resolve_factor_var_priors(
    model_type: MultidimModelType,
    priors: &MultidimPriors,
    k: usize,
    m: usize,
) -> (f64, f64, DMatrix<f64>) {
    match model_type {
        MultidimModelType::SecondOrder | MultidimModelType::BiFactor => {
            let p0 = priors
                .p0_override
                .unwrap_or(2.0 * priors.ig_shape_g_factor)
                .max(1e-6);
            let r0_s = priors
                .r0_scalar_override
                .unwrap_or(2.0 * priors.ig_scale_g_factor)
                .max(1e-12);
            (p0, r0_s, DMatrix::zeros(0, 0))
        }
        MultidimModelType::Correlated => {
            let p0 = priors
                .p0_override
                .unwrap_or(priors.latent_cor_df)
                .max(m as f64);
            (p0, 0.0, build_corr_r0(k, m))
        }
    }
}

/// Exact conjugate manifest measurement update shared by `secondOrder` (factor col offset = 1)
/// and `correlated` (factor col offset = 0), using Lee (2007) exact SPD multivariate normal update
/// for cross-loading items.
#[allow(clippy::too_many_arguments)]
fn update_manifest_loadings_and_residuals(
    data: &[f64],
    n: usize,
    struc: &FactorStructure,
    wi: &DMatrix<f64>,
    col_offset: usize,
    a0: f64,
    b0: f64,
    l0: f64,
    cap_a0: f64,
    lambda: &mut DMatrix<f64>,
    theta: &mut [f64],
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let k = struc.k;
    let m = struc.m;
    let nf = n as f64;
    let inv_a0 = 1.0 / cap_a0;
    let shape_theta = 0.5 * nf + a0;
    lambda.fill(0.0);

    // 1. Cross-loading items (exact Lee 2007 multivariate conjugate Normal-Inverse-Gamma)
    for &item in &struc.cross_items {
        let facs = &struc.item_factors[item];
        let q = facs.len();
        let mut ak_inv = DMatrix::<f64>::zeros(q, q);
        let mut rhs = DVector::<f64>::zeros(q);
        let mut y_ss = 0.0;
        for r in 0..n {
            let y = data[r * k + item];
            y_ss += y * y;
            for a in 0..q {
                let wa = wi[(r, facs[a] + col_offset)];
                rhs[a] += wa * y;
                for b in 0..=a {
                    let wb = wi[(r, facs[b] + col_offset)];
                    ak_inv[(a, b)] += wa * wb;
                }
            }
        }
        for a in 0..q {
            ak_inv[(a, a)] += inv_a0;
            rhs[a] += inv_a0 * l0;
            for b in 0..a {
                ak_inv[(b, a)] = ak_inv[(a, b)];
            }
        }
        let chol = Cholesky::new(ak_inv).ok_or_else(|| {
            BfError::Numerical("Cross-loading precision matrix is not positive definite".into())
        })?;
        let ak = chol.solve(&rhs);
        let ak_cov = chol.inverse();
        let prior_ss = (q as f64) * l0 * l0 * inv_a0;
        let quad = ak.dot(&rhs);
        let mut rss = y_ss + prior_ss - quad;
        if rss < 1e-12 * (y_ss + prior_ss) {
            let mut exact_rss = 0.0;
            for r in 0..n {
                let mut pred = 0.0;
                for a in 0..q {
                    pred += wi[(r, facs[a] + col_offset)] * ak[a];
                }
                let e = data[r * k + item] - pred;
                exact_rss += e * e;
            }
            for a in 0..q {
                exact_rss += (ak[a] - l0) * (ak[a] - l0) * inv_a0;
            }
            rss = exact_rss;
        }
        let bek = (b0 + 0.5 * rss).max(1e-15);
        let th_i = 1.0 / sample_gamma_rate(shape_theta, bek, rng)?;
        theta[item] = th_i;

        let ak_chol = Cholesky::new(0.5 * (&ak_cov + ak_cov.transpose()) * th_i).ok_or_else(
            || BfError::Numerical("Cross-loading covariance is not positive definite".into()),
        )?;
        let lam_vec = sample_mvnormal_from_chol(&ak, &ak_chol.l(), rng);
        for (a, &f) in facs.iter().enumerate() {
            lambda[(item, f)] = lam_vec[a];
        }
    }

    // 2. Simple-structure items grouped by factor
    for f in 0..m {
        let items = &struc.simple_items_by_factor[f];
        if items.is_empty() {
            continue;
        }
        let w_col = f + col_offset;
        let mut w_ss = 0.0;
        for r in 0..n {
            let w = wi[(r, w_col)];
            w_ss += w * w;
        }
        let ak_inv = inv_a0 + w_ss;
        let ak_var = 1.0 / ak_inv;
        let prior_ss = l0 * l0 * inv_a0;

        for &item in items {
            let mut wy = 0.0;
            let mut y_ss = 0.0;
            for r in 0..n {
                let y = data[r * k + item];
                wy += wi[(r, w_col)] * y;
                y_ss += y * y;
            }
            let ak = ak_var * (inv_a0 * l0 + wy);
            let mut rss = y_ss + prior_ss - ak * ak * ak_inv;
            if rss < 1e-12 * (y_ss + prior_ss) {
                let mut exact_rss = (ak - l0) * (ak - l0) * inv_a0;
                for r in 0..n {
                    let e = data[r * k + item] - wi[(r, w_col)] * ak;
                    exact_rss += e * e;
                }
                rss = exact_rss;
            }
            let bek = (b0 + 0.5 * rss).max(1e-15);
            let th_i = 1.0 / sample_gamma_rate(shape_theta, bek, rng)?;
            let z: f64 = StandardNormal.sample(rng);
            theta[item] = th_i;
            lambda[(item, f)] = ak + (th_i * ak_var).sqrt() * z;
        }
    }
    Ok(())
}

/// One Gibbs sweep of the second-order multidimensional CFA (`Bayesrel:::sampleSecoParams`).
// @method: rel-multidim-seco
#[allow(clippy::too_many_arguments)]
fn sample_seco_step(
    data: &[f64],
    n: usize,
    struc: &FactorStructure,
    priors: &MultidimPriors,
    p0: f64,
    r0: f64,
    wi: &mut DMatrix<f64>,
    phiw: &mut [f64],
    lambda: &mut DMatrix<f64>,
    beta: &mut [f64],
    theta: &mut [f64],
    psi_w: &mut [f64],
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let k = struc.k;
    let m = struc.m;
    let nf = n as f64;

    // 1. Measurement equations
    update_manifest_loadings_and_residuals(
        data,
        n,
        struc,
        wi,
        1,
        priors.ig_shape_manifest,
        priors.ig_scale_manifest,
        priors.load_mean_manifest,
        priors.load_scale_manifest,
        lambda,
        theta,
        rng,
    )?;

    // 2. Structural equation: group factors regressed on general factor wi[:, 0]
    let inv_b0 = 1.0 / priors.load_scale_latent;
    let mut g_ss = 0.0;
    for r in 0..n {
        let g = wi[(r, 0)];
        g_ss += g * g;
    }
    let akw_inv = inv_b0 + g_ss;
    let akw_var = 1.0 / akw_inv;
    let shape_psiw = 0.5 * nf + priors.ig_shape_latent;
    let beta0 = priors.load_mean_latent;
    let prior_ss_b = beta0 * beta0 * inv_b0;
    let sqrt_phi0 = phiw[0].max(1e-15).sqrt();

    for f in 0..m {
        let mut gw = 0.0;
        let mut f_ss = 0.0;
        for r in 0..n {
            let g = wi[(r, 0)];
            let wf = wi[(r, f + 1)];
            gw += g * wf;
            f_ss += wf * wf;
        }
        let akw = akw_var * (inv_b0 * beta0 + gw);
        let mut rss = f_ss + prior_ss_b - akw * akw * akw_inv;
        if rss < 1e-12 * (f_ss + prior_ss_b) {
            let mut exact_rss = (akw - beta0) * (akw - beta0) * inv_b0;
            for r in 0..n {
                let e = wi[(r, f + 1)] - wi[(r, 0)] * akw;
                exact_rss += e * e;
            }
            rss = exact_rss;
        }
        let bekw = (priors.ig_scale_latent + 0.5 * rss).max(1e-15);
        let pw = 1.0 / sample_gamma_rate(shape_psiw, bekw, rng)?;
        let z: f64 = StandardNormal.sample(rng);
        psi_w[f] = pw;
        beta[f] = akw * sqrt_phi0 + (pw * akw_var).sqrt() * z;
    }

    // 3. Latent factor scores update: prec = invsigW + impM (size (M+1) x (M+1))
    let dim = m + 1;
    let mut prec = DMatrix::<f64>::zeros(dim, dim);
    prec[(0, 0)] = 1.0;
    for f in 0..m {
        let inv_pw = 1.0 / psi_w[f];
        prec[(0, 0)] += beta[f] * beta[f] * inv_pw;
        prec[(0, f + 1)] = -beta[f] * inv_pw;
        prec[(f + 1, 0)] = -beta[f] * inv_pw;
        prec[(f + 1, f + 1)] = inv_pw;
    }
    // Add impM = Lambda^T diag(theta^{-1}) Lambda into block (1..dim, 1..dim)
    for i in 0..k {
        let inv_th = 1.0 / theta[i];
        let facs = &struc.item_factors[i];
        for &fa in facs {
            let la = lambda[(i, fa)];
            for &fb in facs {
                prec[(fa + 1, fb + 1)] += la * lambda[(i, fb)] * inv_th;
            }
        }
    }
    let chol_prec = Cholesky::new(0.5 * (&prec + prec.transpose())).ok_or_else(|| {
        BfError::Numerical("Second-order factor precision matrix is not positive definite".into())
    })?;
    let vw = chol_prec.inverse();
    let chol_vw = Cholesky::new(0.5 * (&vw + vw.transpose())).ok_or_else(|| {
        BfError::Numerical("Second-order factor covariance matrix is not positive definite".into())
    })?;
    let l_vw = chol_vw.l();

    let mut rhs = DVector::<f64>::zeros(dim);
    let mut col_buf = vec![0.0; n];
    for r in 0..n {
        rhs.fill(0.0);
        let row = &data[r * k..(r + 1) * k];
        for i in 0..k {
            let y_th = row[i] / theta[i];
            for &f in &struc.item_factors[i] {
                rhs[f + 1] += lambda[(i, f)] * y_th;
            }
        }
        let mean = &vw * &rhs;
        let draw = sample_mvnormal_from_chol(&mean, &l_vw, rng);
        for d in 0..dim {
            wi[(r, d)] = draw[d];
        }
    }
    // Standardize each latent column to unit SD for identification
    for d in 0..dim {
        for r in 0..n {
            col_buf[r] = wi[(r, d)];
        }
        normalize_by_sd(&mut col_buf);
        let mut ss = 0.0;
        for r in 0..n {
            wi[(r, d)] = col_buf[r];
            ss += col_buf[r] * col_buf[r];
        }
        // Sample phiw[d] ~ InvGamma((n + p0)/2, (ss + R0)/2)
        let chi = ChiSquared::new(nf + p0)
            .map_err(|e| BfError::Numerical(format!("ChiSquared error: {e}")))?;
        phiw[d] = (ss + r0) / chi.sample(rng).max(1e-100);
    }

    Ok(())
}

/// One Gibbs sweep of the bi-factor multidimensional CFA (`Bayesrel:::sampleBifParams`).
// @method: rel-multidim-bif
#[allow(clippy::too_many_arguments)]
fn sample_bif_step(
    data: &[f64],
    n: usize,
    struc: &FactorStructure,
    priors: &MultidimPriors,
    p0: f64,
    r0: f64,
    wi: &mut DMatrix<f64>,
    phiw: &mut [f64],
    lambda: &mut DMatrix<f64>,
    beta: &mut [f64],
    theta: &mut [f64],
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let k = struc.k;
    let m = struc.m;
    let dim = m + 1;
    let nf = n as f64;

    let mut inv_h0 = vec![1.0 / priors.load_scale_manifest; dim];
    inv_h0[0] = 1.0 / priors.load_scale_latent;

    // Aka_inv = diag(1/H0) + W^T W
    let mut aka_inv = wi.transpose() * (&*wi);
    for d in 0..dim {
        aka_inv[(d, d)] += inv_h0[d];
    }
    let chol_aka = Cholesky::new(0.5 * (&aka_inv + aka_inv.transpose())).ok_or_else(|| {
        BfError::Numerical("Bi-factor loading precision matrix is not positive definite".into())
    })?;
    let aka_cov = chol_aka.inverse();

    let shape_theta = 0.5 * nf + priors.ig_shape_manifest;
    let l0 = priors.load_mean_manifest;
    let beta0 = priors.load_mean_latent;
    lambda.fill(0.0);

    let mut rhs = DVector::<f64>::zeros(dim);
    for i in 0..k {
        let f_i = struc.item_factors[i][0]; // Bi-factor has no cross-loadings
        rhs.fill(0.0);
        let mut y_ss = 0.0;
        for r in 0..n {
            let y = data[r * k + i];
            y_ss += y * y;
            for d in 0..dim {
                rhs[d] += wi[(r, d)] * y;
            }
        }
        rhs[0] += inv_h0[0] * beta0;
        rhs[f_i + 1] += inv_h0[f_i + 1] * l0;

        let ak = chol_aka.solve(&rhs);
        let prior_ss = beta0 * beta0 * inv_h0[0] + l0 * l0 * inv_h0[f_i + 1];
        let quad = ak.dot(&rhs);
        let mut rss = y_ss + prior_ss - quad;
        if rss < 1e-12 * (y_ss + prior_ss) {
            let mut exact_rss = 0.0;
            for r in 0..n {
                let mut pred = 0.0;
                for d in 0..dim {
                    pred += wi[(r, d)] * ak[d];
                }
                let e = data[r * k + i] - pred;
                exact_rss += e * e;
            }
            for d in 0..dim {
                let b0_d = if d == 0 {
                    beta0
                } else if d == f_i + 1 {
                    l0
                } else {
                    0.0
                };
                exact_rss += (ak[d] - b0_d) * (ak[d] - b0_d) * inv_h0[d];
            }
            rss = exact_rss;
        }
        let beka = (priors.ig_scale_manifest + 0.5 * rss).max(1e-15);
        let th_i = 1.0 / sample_gamma_rate(shape_theta, beka, rng)?;
        theta[i] = th_i;

        let z_g: f64 = StandardNormal.sample(rng);
        let z_s: f64 = StandardNormal.sample(rng);
        beta[i] = ak[0] * phiw[0].max(1e-15).sqrt() + (th_i * aka_cov[(0, 0)]).max(0.0).sqrt() * z_g;
        lambda[(i, f_i)] = ak[f_i + 1] * phiw[f_i + 1].max(1e-15).sqrt()
            + (th_i * aka_cov[(f_i + 1, f_i + 1)]).max(0.0).sqrt() * z_s;
    }

    // Factor scores update: prec = I_{M+1} + L_all^T diag(theta^{-1}) L_all
    let mut prec = DMatrix::<f64>::identity(dim, dim);
    for i in 0..k {
        let inv_th = 1.0 / theta[i];
        let f_i = struc.item_factors[i][0];
        let bg = beta[i];
        let ls = lambda[(i, f_i)];
        prec[(0, 0)] += bg * bg * inv_th;
        prec[(0, f_i + 1)] += bg * ls * inv_th;
        prec[(f_i + 1, 0)] += bg * ls * inv_th;
        prec[(f_i + 1, f_i + 1)] += ls * ls * inv_th;
    }
    let chol_prec = Cholesky::new(0.5 * (&prec + prec.transpose())).ok_or_else(|| {
        BfError::Numerical("Bi-factor latent precision matrix is not positive definite".into())
    })?;
    let vw = chol_prec.inverse();
    let chol_vw = Cholesky::new(0.5 * (&vw + vw.transpose())).ok_or_else(|| {
        BfError::Numerical("Bi-factor latent covariance matrix is not positive definite".into())
    })?;
    let l_vw = chol_vw.l();

    let mut col_buf = vec![0.0; n];
    for r in 0..n {
        rhs.fill(0.0);
        let row = &data[r * k..(r + 1) * k];
        for i in 0..k {
            let y_th = row[i] / theta[i];
            let f_i = struc.item_factors[i][0];
            rhs[0] += beta[i] * y_th;
            rhs[f_i + 1] += lambda[(i, f_i)] * y_th;
        }
        let mean = &vw * &rhs;
        let draw = sample_mvnormal_from_chol(&mean, &l_vw, rng);
        for d in 0..dim {
            wi[(r, d)] = draw[d];
        }
    }

    for d in 0..dim {
        for r in 0..n {
            col_buf[r] = wi[(r, d)];
        }
        normalize_by_sd(&mut col_buf);
        let mut ss = 0.0;
        for r in 0..n {
            wi[(r, d)] = col_buf[r];
            ss += col_buf[r] * col_buf[r];
        }
        let chi = ChiSquared::new(nf + p0)
            .map_err(|e| BfError::Numerical(format!("ChiSquared error: {e}")))?;
        phiw[d] = (ss + r0) / chi.sample(rng).max(1e-100);
    }

    Ok(())
}

/// One Gibbs sweep of the correlated-factors multidimensional CFA (`Bayesrel:::sampleCorrParams`).
// @method: rel-multidim-corr
#[allow(clippy::too_many_arguments)]
fn sample_corr_step(
    data: &[f64],
    n: usize,
    struc: &FactorStructure,
    priors: &MultidimPriors,
    p0: f64,
    r0_mat: &DMatrix<f64>,
    wi: &mut DMatrix<f64>,
    phiw: &mut DMatrix<f64>,
    lambda: &mut DMatrix<f64>,
    theta: &mut [f64],
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    let k = struc.k;
    let m = struc.m;
    let nf = n as f64;

    // 1. Measurement equations
    update_manifest_loadings_and_residuals(
        data,
        n,
        struc,
        wi,
        0,
        priors.ig_shape_manifest,
        priors.ig_scale_manifest,
        priors.load_mean_manifest,
        priors.load_scale_manifest,
        lambda,
        theta,
        rng,
    )?;

    // 2. Normalize factor covariance to correlation matrix (unit factor variances)
    let phi_cor = cov_to_cor(phiw);
    let chol_phi = Cholesky::new(0.5 * (&phi_cor + phi_cor.transpose())).ok_or_else(|| {
        BfError::Numerical("Correlated factor correlation matrix is not positive definite".into())
    })?;
    let mut prec = chol_phi.inverse();

    for i in 0..k {
        let inv_th = 1.0 / theta[i];
        let facs = &struc.item_factors[i];
        for &fa in facs {
            let la = lambda[(i, fa)];
            for &fb in facs {
                prec[(fa, fb)] += la * lambda[(i, fb)] * inv_th;
            }
        }
    }
    let chol_prec = Cholesky::new(0.5 * (&prec + prec.transpose())).ok_or_else(|| {
        BfError::Numerical("Correlated factor precision matrix is not positive definite".into())
    })?;
    let vw = chol_prec.inverse();
    let chol_vw = Cholesky::new(0.5 * (&vw + vw.transpose())).ok_or_else(|| {
        BfError::Numerical("Correlated factor covariance matrix is not positive definite".into())
    })?;
    let l_vw = chol_vw.l();

    let mut rhs = DVector::<f64>::zeros(m);
    for r in 0..n {
        rhs.fill(0.0);
        let row = &data[r * k..(r + 1) * k];
        for i in 0..k {
            let y_th = row[i] / theta[i];
            for &f in &struc.item_factors[i] {
                rhs[f] += lambda[(i, f)] * y_th;
            }
        }
        let mean = &vw * &rhs;
        let draw = sample_mvnormal_from_chol(&mean, &l_vw, rng);
        for d in 0..m {
            wi[(r, d)] = draw[d];
        }
    }

    // 3. Factor covariance matrix update: Phi ~ InvWishart(n + p0, W^T W + R0)
    let scale_phi = wi.transpose() * (&*wi) + r0_mat;
    *phiw = sample_inv_wishart(nf + p0, &scale_phi, rng)?;

    Ok(())
}

/// Sample a multidimensional Bayesian CFA reliability model (`secondOrder`, `biFactor`, or `correlated`).
///
/// Exact pure-Rust parallel counterpart of `Bayesrel::bomegas` and `Bayesrel::multiFit`, fixing
/// upstream `Bayesrel`'s `b0`/`c0` prior swap bug and cross-loading precision symmetry bug.
pub fn sample_reliability_multidim(
    cfg: &MultidimConfig,
    on_progress: Option<ReliabilityProgressCallback>,
) -> Result<MultidimResult> {
    let k = cfg.k;
    validate_priors(&cfg.priors)?;
    let retained = validate_mcmc_schedule(cfg.samples, cfg.burnin, cfg.thinning, cfg.chains)?;
    if cfg.data.len() != cfg.n * k {
        return Err(BfError::InvalidInput(format!(
            "Data length {} does not match n * k = {}",
            cfg.data.len(),
            cfg.n * k
        )));
    }
    let struc = build_factor_structure(k, &cfg.factor_items, cfg.model_type)?;
    let m = struc.m;

    let (work_data, n_used) = if cfg.impute {
        (cfg.data.clone(), cfg.n)
    } else {
        drop_missing_rows(&cfg.data, cfg.n, k)
    };
    validate_data_matrix(&work_data, n_used, k, cfg.impute)?;

    let (centered, _, missing_by_col) = prepare_centered_data(&work_data, n_used, k, true);
    let used_imputation = cfg.impute && !missing_by_col.is_empty();
    let mu_zero = vec![0.0; k];
    let (p0, r0_scalar, r0_mat) = resolve_factor_var_priors(cfg.model_type, &cfg.priors, k, m);

    let has_omega_h = !matches!(cfg.model_type, MultidimModelType::Correlated);
    let omega_h_estimable = match cfg.model_type {
        MultidimModelType::SecondOrder => m >= 3,
        MultidimModelType::BiFactor => true,
        MultidimModelType::Correlated => false,
    };
    let need_impl_cov = cfg.compute_fit_measures || cfg.compute_ppc;

    let tracker = ProgressTracker::new(
        on_progress,
        cfg.chains * cfg.samples,
        "Sampling multidimensional CFA posterior",
    );

    struct MultiChainOut {
        omega_t: Vec<f64>,
        omega_h: Vec<f64>,
        impl_covs: Vec<DMatrix<f64>>,
        lambdas: Vec<Vec<f64>>,
        betas: Vec<Vec<f64>>,
        thetas: Vec<Vec<f64>>,
        psis: Vec<Vec<f64>>,
        phis: Vec<Vec<f64>>,
    }

    let chain_results: Result<Vec<MultiChainOut>> = (0..cfg.chains)
        .into_par_iter()
        .map(|c_idx| {
            let mut rng = ChaCha8Rng::seed_from_u64(chain_seed(cfg.seed, 707, c_idx));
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

            let mut out = MultiChainOut {
                omega_t: Vec::with_capacity(retained),
                omega_h: if has_omega_h {
                    Vec::with_capacity(retained)
                } else {
                    Vec::new()
                },
                impl_covs: if need_impl_cov {
                    Vec::with_capacity(retained)
                } else {
                    Vec::new()
                },
                lambdas: if cfg.return_params {
                    Vec::with_capacity(retained)
                } else {
                    Vec::new()
                },
                betas: if cfg.return_params && has_omega_h {
                    Vec::with_capacity(retained)
                } else {
                    Vec::new()
                },
                thetas: if cfg.return_params {
                    Vec::with_capacity(retained)
                } else {
                    Vec::new()
                },
                psis: if cfg.return_params && has_omega_h {
                    Vec::with_capacity(retained)
                } else {
                    Vec::new()
                },
                phis: if cfg.return_params && !has_omega_h {
                    Vec::with_capacity(retained)
                } else {
                    Vec::new()
                },
            };

            let mut lambda = DMatrix::<f64>::zeros(k, m);
            let mut theta = vec![1.0; k];

            match cfg.model_type {
                MultidimModelType::SecondOrder => {
                    let dim = m + 1;
                    let chi_p0 = ChiSquared::new(p0)
                        .map_err(|e| BfError::Numerical(format!("ChiSquared({p0}) error: {e}")))?;
                    let mut phiw: Vec<f64> = (0..dim)
                        .map(|_| r0_scalar / chi_p0.sample(&mut rng).max(1e-100))
                        .collect();
                    let mut wi = DMatrix::<f64>::zeros(n_used, dim);
                    for d in 0..dim {
                        let sd = phiw[d].sqrt();
                        for r in 0..n_used {
                            let z: f64 = StandardNormal.sample(&mut rng);
                            wi[(r, d)] = sd * z;
                        }
                    }
                    let mut beta = vec![0.0; m];
                    let mut psi_w = vec![1.0; m];
                    let mut pending = 0usize;

                    for iter in 0..cfg.samples {
                        let data_slice: &[f64] = if used_imputation {
                            &dat_complete
                        } else {
                            &centered
                        };
                        sample_seco_step(
                            data_slice,
                            n_used,
                            &struc,
                            &cfg.priors,
                            p0,
                            r0_scalar,
                            &mut wi,
                            &mut phiw,
                            &mut lambda,
                            &mut beta,
                            &mut theta,
                            &mut psi_w,
                            &mut rng,
                        )?;
                        let keep = iter >= cfg.burnin && (iter - cfg.burnin) % cfg.thinning == 0;
                        let cc_opt = if used_imputation || (keep && need_impl_cov) {
                            Some(impl_cov_second_order(&lambda, &beta, &theta, &psi_w))
                        } else {
                            None
                        };
                        if used_imputation {
                            impute_missing_cells(
                                &mut dat_complete,
                                k,
                                &missing_by_col,
                                cc_opt.as_ref().unwrap(),
                                &mu_zero,
                                &mut rng,
                            )?;
                        }
                        if keep {
                            let (oh, ot) = omegas_second_order(&lambda, &beta, &theta, &psi_w);
                            out.omega_h.push(oh);
                            out.omega_t.push(ot);
                            if need_impl_cov {
                                out.impl_covs.push(cc_opt.unwrap());
                            }
                            if cfg.return_params {
                                out.lambdas.push(flatten_row_major(&lambda));
                                out.betas.push(beta.clone());
                                out.thetas.push(theta.clone());
                                out.psis.push(psi_w.clone());
                            }
                        }
                        pending += 1;
                        if pending >= 16 || iter + 1 == cfg.samples {
                            tracker.tick(pending)?;
                            pending = 0;
                        }
                    }
                }
                MultidimModelType::BiFactor => {
                    let dim = m + 1;
                    let chi_p0 = ChiSquared::new(p0)
                        .map_err(|e| BfError::Numerical(format!("ChiSquared({p0}) error: {e}")))?;
                    let mut phiw: Vec<f64> = (0..dim)
                        .map(|_| r0_scalar / chi_p0.sample(&mut rng).max(1e-100))
                        .collect();
                    let mut wi = DMatrix::<f64>::zeros(n_used, dim);
                    for d in 0..dim {
                        let sd = phiw[d].sqrt();
                        for r in 0..n_used {
                            let z: f64 = StandardNormal.sample(&mut rng);
                            wi[(r, d)] = sd * z;
                        }
                    }
                    let mut beta = vec![0.0; k];
                    let mut pending = 0usize;

                    for iter in 0..cfg.samples {
                        let data_slice: &[f64] = if used_imputation {
                            &dat_complete
                        } else {
                            &centered
                        };
                        sample_bif_step(
                            data_slice,
                            n_used,
                            &struc,
                            &cfg.priors,
                            p0,
                            r0_scalar,
                            &mut wi,
                            &mut phiw,
                            &mut lambda,
                            &mut beta,
                            &mut theta,
                            &mut rng,
                        )?;
                        let keep = iter >= cfg.burnin && (iter - cfg.burnin) % cfg.thinning == 0;
                        let cc_opt = if used_imputation || (keep && need_impl_cov) {
                            Some(impl_cov_bifactor(&lambda, &beta, &theta))
                        } else {
                            None
                        };
                        if used_imputation {
                            impute_missing_cells(
                                &mut dat_complete,
                                k,
                                &missing_by_col,
                                cc_opt.as_ref().unwrap(),
                                &mu_zero,
                                &mut rng,
                            )?;
                        }
                        if keep {
                            let (oh, ot) = omegas_bifactor(&lambda, &beta, &theta);
                            out.omega_h.push(oh);
                            out.omega_t.push(ot);
                            if need_impl_cov {
                                out.impl_covs.push(cc_opt.unwrap());
                            }
                            if cfg.return_params {
                                out.lambdas.push(flatten_row_major(&lambda));
                                out.betas.push(beta.clone());
                                out.thetas.push(theta.clone());
                                out.psis.push(vec![1.0; dim]);
                            }
                        }
                        pending += 1;
                        if pending >= 16 || iter + 1 == cfg.samples {
                            tracker.tick(pending)?;
                            pending = 0;
                        }
                    }
                }
                MultidimModelType::Correlated => {
                    let mut phiw = sample_inv_wishart(p0, &r0_mat, &mut rng)?;
                    let chol_init =
                        Cholesky::new(0.5 * (&phiw + phiw.transpose())).ok_or_else(|| {
                            BfError::Numerical(
                                "Initial correlated factor covariance not positive definite".into(),
                            )
                        })?;
                    let l_init = chol_init.l();
                    let zero_m = DVector::<f64>::zeros(m);
                    let mut wi = DMatrix::<f64>::zeros(n_used, m);
                    for r in 0..n_used {
                        let draw = sample_mvnormal_from_chol(&zero_m, &l_init, &mut rng);
                        for d in 0..m {
                            wi[(r, d)] = draw[d];
                        }
                    }
                    let mut pending = 0usize;

                    for iter in 0..cfg.samples {
                        let data_slice: &[f64] = if used_imputation {
                            &dat_complete
                        } else {
                            &centered
                        };
                        sample_corr_step(
                            data_slice,
                            n_used,
                            &struc,
                            &cfg.priors,
                            p0,
                            &r0_mat,
                            &mut wi,
                            &mut phiw,
                            &mut lambda,
                            &mut theta,
                            &mut rng,
                        )?;
                        let keep = iter >= cfg.burnin && (iter - cfg.burnin) % cfg.thinning == 0;
                        let cc_opt = if used_imputation || (keep && need_impl_cov) {
                            Some(impl_cov_correlated(&lambda, &phiw, &theta))
                        } else {
                            None
                        };
                        if used_imputation {
                            impute_missing_cells(
                                &mut dat_complete,
                                k,
                                &missing_by_col,
                                cc_opt.as_ref().unwrap(),
                                &mu_zero,
                                &mut rng,
                            )?;
                        }
                        if keep {
                            let ot = omega_correlated(&lambda, &phiw, &theta);
                            out.omega_t.push(ot);
                            if need_impl_cov {
                                out.impl_covs.push(cc_opt.unwrap());
                            }
                            if cfg.return_params {
                                out.lambdas.push(flatten_row_major(&lambda));
                                out.thetas.push(theta.clone());
                                out.phis.push(flatten_row_major(&phiw));
                            }
                        }
                        pending += 1;
                        if pending >= 16 || iter + 1 == cfg.samples {
                            tracker.tick(pending)?;
                            pending = 0;
                        }
                    }
                }
            }
            Ok(out)
        })
        .collect();

    let chains_out = chain_results?;
    let total_draws = cfg.chains * retained;

    let omega_t_chains: Vec<Vec<f64>> = chains_out.iter().map(|c| c.omega_t.clone()).collect();
    let omega_t_summary = ChainParamSummary::from_chains(&omega_t_chains, cfg.ci_level);

    let (omega_h_chains, omega_h_summary) = if has_omega_h {
        let ch: Vec<Vec<f64>> = chains_out.iter().map(|c| c.omega_h.clone()).collect();
        let sum = ChainParamSummary::from_chains(&ch, cfg.ci_level);
        (Some(ch), Some(sum))
    } else {
        (None, None)
    };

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
        Some(compute_bayesian_fit_indices(
            obs_cov_opt.as_ref().unwrap(),
            &flat_impl_covs,
            None, // Bayesrel::multiFit uses average of implied covariance draws
            n_used,
            used_imputation,
            None,
            cfg.fit_ci_level,
            cfg.cutoff_rmsea,
            0.90,
        )?)
    } else {
        None
    };

    let ppc = if cfg.compute_ppc {
        Some(compute_ppc_eigenvalues(
            obs_cov_opt.as_ref().unwrap(),
            &flat_impl_covs,
            n_used,
            chain_seed(cfg.seed, 808, 0),
        )?)
    } else {
        None
    };

    let prior = if cfg.compute_prior {
        let n_pr = cfg.prior_samples.max(1);
        Some(sample_multidim_prior(
            k,
            &cfg.factor_items,
            cfg.model_type,
            &cfg.priors,
            n_pr,
            chain_seed(cfg.seed, 909, 0),
        )?)
    } else {
        None
    };

    let (lambda_chains, beta_chains, theta_chains, psi_chains, phi_chains) = if cfg.return_params {
        (
            Some(chains_out.iter().map(|c| c.lambdas.clone()).collect()),
            if has_omega_h {
                Some(chains_out.iter().map(|c| c.betas.clone()).collect())
            } else {
                None
            },
            Some(chains_out.iter().map(|c| c.thetas.clone()).collect()),
            if has_omega_h {
                Some(chains_out.iter().map(|c| c.psis.clone()).collect())
            } else {
                None
            },
            if !has_omega_h {
                Some(chains_out.iter().map(|c| c.phis.clone()).collect())
            } else {
                None
            },
        )
    } else {
        (None, None, None, None, None)
    };

    Ok(MultidimResult {
        n_used,
        k,
        n_factors: m,
        n_chains: cfg.chains,
        draws_per_chain: retained,
        used_imputation,
        omega_h_estimable,
        omega_t_chains,
        omega_t_summary,
        omega_h_chains,
        omega_h_summary,
        fit_measures,
        ppc,
        prior,
        lambda_chains,
        beta_chains,
        theta_chains,
        psi_chains,
        phi_chains,
    })
}

fn flatten_row_major(mat: &DMatrix<f64>) -> Vec<f64> {
    let mut v = Vec::with_capacity(mat.nrows() * mat.ncols());
    for r in 0..mat.nrows() {
        for c in 0..mat.ncols() {
            v.push(mat[(r, c)]);
        }
    }
    v
}

/// Sample prior distributions of multidimensional `(omega_h, omega_t)` matching
/// `Bayesrel:::{omegasSecoPrior, omegasBifPrior, omegasCorrPrior}`.
// @method: rel-multidim-prior
pub fn sample_multidim_prior(
    k: usize,
    factor_items: &[Vec<usize>],
    model_type: MultidimModelType,
    priors: &MultidimPriors,
    n_samples: usize,
    seed: u64,
) -> Result<MultidimPriorResult> {
    validate_priors(priors)?;
    if priors.ig_shape_manifest <= 0.0 || priors.ig_scale_manifest <= 0.0 {
        return Err(BfError::InvalidInput(
            "Multidimensional prior sampling requires ig_shape_manifest > 0 and ig_scale_manifest > 0"
                .into(),
        ));
    }
    if matches!(model_type, MultidimModelType::SecondOrder)
        && (priors.ig_shape_latent <= 0.0 || priors.ig_scale_latent <= 0.0)
    {
        return Err(BfError::InvalidInput(
            "Second-order prior sampling requires ig_shape_latent > 0 and ig_scale_latent > 0"
                .into(),
        ));
    }

    let struc = build_factor_structure(k, factor_items, model_type)?;
    let m = struc.m;
    let (p0, r0_scalar, r0_mat) = resolve_factor_var_priors(model_type, priors, k, m);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let mut omega_t = Vec::with_capacity(n_samples);
    let mut omega_h = if !matches!(model_type, MultidimModelType::Correlated) {
        Some(Vec::with_capacity(n_samples))
    } else {
        None
    };

    let mut lambda = DMatrix::<f64>::zeros(k, m);
    let mut theta = vec![0.0; k];

    match model_type {
        MultidimModelType::SecondOrder => {
            let chi_p0 = ChiSquared::new(p0)
                .map_err(|e| BfError::Numerical(format!("ChiSquared({p0}) error: {e}")))?;
            let mut beta = vec![0.0; m];
            let mut psi_w = vec![0.0; m];
            for _ in 0..n_samples {
                let phiw = r0_scalar / chi_p0.sample(&mut rng).max(1e-100);
                lambda.fill(0.0);
                for i in 0..k {
                    let th_i = 1.0
                        / sample_gamma_rate(
                            priors.ig_shape_manifest,
                            priors.ig_scale_manifest,
                            &mut rng,
                        )?;
                    theta[i] = th_i;
                    let sd_l = (th_i * priors.load_scale_manifest).sqrt();
                    for &f in &struc.item_factors[i] {
                        let z: f64 = StandardNormal.sample(&mut rng);
                        lambda[(i, f)] = priors.load_mean_manifest + sd_l * z;
                    }
                }
                let sqrt_phi = phiw.sqrt();
                for f in 0..m {
                    let pw = 1.0
                        / sample_gamma_rate(
                            priors.ig_shape_latent,
                            priors.ig_scale_latent,
                            &mut rng,
                        )?;
                    psi_w[f] = pw;
                    let z: f64 = StandardNormal.sample(&mut rng);
                    beta[f] = priors.load_mean_latent * sqrt_phi
                        + (pw * priors.load_scale_latent).sqrt() * z;
                }
                let (oh, ot) = omegas_second_order(&lambda, &beta, &theta, &psi_w);
                omega_h.as_mut().unwrap().push(oh);
                omega_t.push(ot);
            }
        }
        MultidimModelType::BiFactor => {
            let chi_p0 = ChiSquared::new(p0)
                .map_err(|e| BfError::Numerical(format!("ChiSquared({p0}) error: {e}")))?;
            let mut beta = vec![0.0; k];
            for _ in 0..n_samples {
                let phi = r0_scalar / chi_p0.sample(&mut rng).max(1e-100);
                let sqrt_phi = phi.sqrt();
                lambda.fill(0.0);
                for i in 0..k {
                    let th_i = 1.0
                        / sample_gamma_rate(
                            priors.ig_shape_manifest,
                            priors.ig_scale_manifest,
                            &mut rng,
                        )?;
                    theta[i] = th_i;
                    let z_g: f64 = StandardNormal.sample(&mut rng);
                    beta[i] = priors.load_mean_latent * sqrt_phi
                        + (th_i * priors.load_scale_latent).sqrt() * z_g;
                    let f_i = struc.item_factors[i][0];
                    let z_s: f64 = StandardNormal.sample(&mut rng);
                    lambda[(i, f_i)] = priors.load_mean_manifest * sqrt_phi
                        + (th_i * priors.load_scale_manifest).sqrt() * z_s;
                }
                let (oh, ot) = omegas_bifactor(&lambda, &beta, &theta);
                omega_h.as_mut().unwrap().push(oh);
                omega_t.push(ot);
            }
        }
        MultidimModelType::Correlated => {
            for _ in 0..n_samples {
                let phi = sample_inv_wishart(p0, &r0_mat, &mut rng)?;
                lambda.fill(0.0);
                for i in 0..k {
                    let th_i = 1.0
                        / sample_gamma_rate(
                            priors.ig_shape_manifest,
                            priors.ig_scale_manifest,
                            &mut rng,
                        )?;
                    theta[i] = th_i;
                    let sd_l = (th_i * priors.load_scale_manifest).sqrt();
                    for &f in &struc.item_factors[i] {
                        let z: f64 = StandardNormal.sample(&mut rng);
                        lambda[(i, f)] = priors.load_mean_manifest + sd_l * z;
                    }
                }
                omega_t.push(omega_correlated(&lambda, &phi, &theta));
            }
        }
    }

    Ok(MultidimPriorResult { omega_t, omega_h })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_multidim_data(n: usize, seed: u64) -> Vec<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let k = 9;
        let mut data = Vec::with_capacity(n * k);
        for _ in 0..n {
            let g: f64 = StandardNormal.sample(&mut rng);
            let e1: f64 = StandardNormal.sample(&mut rng);
            let e2: f64 = StandardNormal.sample(&mut rng);
            let e3: f64 = StandardNormal.sample(&mut rng);
            let u1 = 0.75 * g + (1.0 - 0.75_f64.powi(2)).sqrt() * e1;
            let u2 = 0.70 * g + (1.0 - 0.70_f64.powi(2)).sqrt() * e2;
            let u3 = 0.65 * g + (1.0 - 0.65_f64.powi(2)).sqrt() * e3;
            let loads = [0.8, 0.75, 0.7];
            let sds = [0.6, 0.65, 0.7];
            for u in [u1, u2, u3] {
                for j in 0..3 {
                    let e: f64 = StandardNormal.sample(&mut rng);
                    data.push(loads[j] * u + sds[j] * e);
                }
            }
        }
        data
    }

    #[test]
    fn all_three_multidim_models_converge_and_compute_fit_and_prior() {
        let n = 120;
        let k = 9;
        let data = synthetic_multidim_data(n, 2026);
        let factors = vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]];

        for mt in [
            MultidimModelType::SecondOrder,
            MultidimModelType::BiFactor,
            MultidimModelType::Correlated,
        ] {
            let cfg = MultidimConfig {
                data: data.clone(),
                n,
                k,
                factor_items: factors.clone(),
                model_type: mt,
                priors: MultidimPriors::default(),
                samples: 600,
                burnin: 150,
                thinning: 1,
                chains: 2,
                impute: false,
                ci_level: 0.95,
                compute_fit_measures: true,
                fit_ci_level: 0.90,
                cutoff_rmsea: 0.08,
                compute_ppc: true,
                compute_prior: true,
                prior_samples: 500,
                return_params: true,
                seed: 123,
            };
            let res = sample_reliability_multidim(&cfg, None).unwrap();
            assert!(
                res.omega_t_summary.mean > 0.80 && res.omega_t_summary.mean < 0.96,
                "{mt:?} omega_t={}",
                res.omega_t_summary.mean
            );
            assert!(
                res.omega_t_summary.rhat < 1.10,
                "{mt:?} rhat={}",
                res.omega_t_summary.rhat
            );
            if matches!(mt, MultidimModelType::Correlated) {
                assert!(!res.omega_h_estimable);
                assert!(res.omega_h_chains.is_none());
            } else {
                assert!(res.omega_h_estimable);
                let oh = res.omega_h_summary.as_ref().unwrap().mean;
                assert!(
                    oh > 0.45 && oh < res.omega_t_summary.mean,
                    "{mt:?} omega_h={oh}"
                );
            }
            let fm = res.fit_measures.as_ref().unwrap();
            assert!(fm.lr.is_finite() && fm.lr >= 0.0);
            assert!(fm.srmr_point.is_finite() && fm.srmr_point < 0.15);
            assert!(fm.rmsea_mean.is_finite() && fm.rmsea_mean < 0.15);
            assert_eq!(res.ppc.as_ref().unwrap().observed.len(), k);
            assert_eq!(res.prior.as_ref().unwrap().omega_t.len(), 500);
        }
    }

    #[test]
    fn cross_loadings_work_for_seco_and_corr_and_error_for_bifactor() {
        let n = 100;
        let k = 6;
        let full = synthetic_multidim_data(n, 55);
        let mut data = Vec::with_capacity(n * k);
        for r in 0..n {
            data.extend_from_slice(&full[r * 9..r * 9 + 6]);
        }
        // Item 2 cross-loads on factor 0 and factor 1
        let factors = vec![vec![0, 1, 2], vec![2, 3, 4, 5]];

        let mut cfg = MultidimConfig {
            data,
            n,
            k,
            factor_items: factors,
            model_type: MultidimModelType::BiFactor,
            priors: MultidimPriors::default(),
            samples: 300,
            burnin: 50,
            thinning: 1,
            chains: 2,
            impute: false,
            ci_level: 0.95,
            compute_fit_measures: false,
            fit_ci_level: 0.90,
            cutoff_rmsea: 0.08,
            compute_ppc: false,
            compute_prior: false,
            prior_samples: 0,
            return_params: false,
            seed: 7,
        };
        assert!(sample_reliability_multidim(&cfg, None).is_err());

        cfg.model_type = MultidimModelType::SecondOrder;
        let r_seco = sample_reliability_multidim(&cfg, None).unwrap();
        assert!(!r_seco.omega_h_estimable); // only 2 factors
        assert!(r_seco.omega_t_summary.mean > 0.70);

        cfg.model_type = MultidimModelType::Correlated;
        let r_corr = sample_reliability_multidim(&cfg, None).unwrap();
        assert!(r_corr.omega_t_summary.mean > 0.70);
    }

    #[test]
    fn multidim_imputation_works_with_missing_entries() {
        let n = 100;
        let k = 9;
        let mut data = synthetic_multidim_data(n, 88);
        data[1 * k + 0] = f64::NAN;
        data[4 * k + 4] = f64::NAN;
        data[9 * k + 8] = f64::NAN;
        data[20 * k + 2] = f64::NAN;
        let factors = vec![vec![0, 1, 2], vec![3, 4, 5], vec![6, 7, 8]];
        let cfg = MultidimConfig {
            data,
            n,
            k,
            factor_items: factors,
            model_type: MultidimModelType::SecondOrder,
            priors: MultidimPriors::default(),
            samples: 350,
            burnin: 100,
            thinning: 1,
            chains: 2,
            impute: true,
            ci_level: 0.95,
            compute_fit_measures: true,
            fit_ci_level: 0.90,
            cutoff_rmsea: 0.08,
            compute_ppc: true,
            compute_prior: false,
            prior_samples: 0,
            return_params: false,
            seed: 99,
        };
        let res = sample_reliability_multidim(&cfg, None).unwrap();
        assert!(res.used_imputation);
        assert!(res.omega_t_summary.mean > 0.75);
        assert!(res.fit_measures.as_ref().unwrap().pairwise);
        assert!(res.fit_measures.as_ref().unwrap().srmr_point.is_finite());
    }
}
