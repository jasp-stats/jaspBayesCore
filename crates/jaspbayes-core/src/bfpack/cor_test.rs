//! Mixed Continuous & Ordinal Bayesian Correlation Engine (`BFpack::cor_test`, `BF.cor_test`,
//! `bct_prior.f90::draw_ju`, and `bct_mixedordinal.f90::estimate_bct_ordinal`).
//!
//! Implements:
//! 1. Joe (2006) vine/partial-correlation sampler for the joint uniform `LKJ(eta = 1)`
//!    correlation matrix prior (`draw_lkj_uniform_prior`) and exact `BFpack 1.6.0` `Fcor`
//!    Student-t approximation on Fisher-z scale.
//! 2. Cholesky hyperspherical `LKJ(eta = 1)` correlation matrix slice sampler
//!    (`slice_update_corr_lkj`) with exact LKJ-Cholesky Jacobian.
//! 3. Multi-group mixed continuous / ordinal / dichotomous Albert–Chib (1993) latent
//!    Gaussian threshold Gibbs sampler with optional covariates, precision-matrix
//!    `O(P^2)` conditional updates, exact Liu–Sabatti (2000) multiplicative parameter
//!    expansion, and parallel 3-chain Gelman–Rubin `R-hat` diagnostics.
//! 4. Exploratory (`=0`, `<0`, `>0` + per-group joint-zero Bartlett test) and
//!    confirmatory Savage–Dickey / AAFBF hypothesis testing on Fisher-z correlations.

use std::f64::consts::LN_2;

use nalgebra::{DMatrix, DVector};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Beta as RandBeta, Distribution, StandardNormal};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bfpack::constraints::{
    classify_complement, HypothesisSpec,
};
use crate::bfpack::gaussian::{
    build_confirmatory_result, gaussian_complement_measure, gaussian_measures,
    normalize_prior_explo_3, ConfirmatoryResult, ExploratoryRow, ParamEstimate,
};
use crate::bfpack::lm::{student_complement_measure, student_measures};
use crate::bfpack::orthant::{bf_log_ndtr, cholesky_spd, log_dmvnorm, log_dmvt};
use crate::error::{BfError, Result};
use crate::math::special::{
    gelman_rubin_rhat, log_dnorm, log_dt_scaled, logsumexp,
    quantile_sorted, sample_trunc_norm_exact,
};

/// Precomputed `BFpack 1.6.0` `Fcor` Student-t approximation `(nu, sigma)` to the
/// marginal Fisher-z density of a `P x P` joint uniform `LKJ(eta = 1)` correlation matrix
/// for `P = 2..=40`.
const FCOR_TABLE: [(usize, f64, f64); 39] = [
    (2, 7.773889251142610, 0.784092787891484),
    (3, 10.634743301921400, 0.616292339234373),
    (4, 13.471594208237700, 0.524026026574203),
    (5, 16.462576115954501, 0.464089640533889),
    (6, 19.383726296715800, 0.420755660151205),
    (7, 22.238341194983800, 0.387821684228184),
    (8, 24.927113574962600, 0.361167818478981),
    (9, 28.187928900619600, 0.339904918517550),
    (10, 31.426762908265498, 0.321856599615873),
    (11, 33.893113342888803, 0.306219143059383),
    (12, 37.455297362828503, 0.292962764404352),
    (13, 40.519728588042803, 0.281101818763609),
    (14, 43.195902697976003, 0.270470869175006),
    (15, 46.438507997384200, 0.261216936835261),
    (16, 49.670413583650699, 0.252815548203251),
    (17, 51.081226856012002, 0.244868968913617),
    (18, 55.149890814092799, 0.237958721960786),
    (19, 57.640507026104103, 0.231460808289600),
    (20, 60.814964405321902, 0.225512444053290),
    (21, 63.909273710309300, 0.220061035897857),
    (22, 64.706976006129807, 0.214641488042962),
    (23, 71.797726853375906, 0.210181996541123),
    (24, 72.896482521812203, 0.205632666025925),
    (25, 74.438909576559297, 0.201395823321088),
    (26, 79.868297469528898, 0.197482480019124),
    (27, 81.461502733748603, 0.193580912214102),
    (28, 87.643404875597000, 0.190155377235248),
    (29, 86.432906719654895, 0.186757948648381),
    (30, 92.653721319823205, 0.183667406550479),
    (31, 90.389164878514904, 0.180445753220266),
    (32, 98.221091778744395, 0.177693037734914),
    (33, 102.024734515416995, 0.175144080353942),
    (34, 102.518869220241996, 0.172263378091326),
    (35, 104.014438082759000, 0.169769176022495),
    (36, 117.583773442763999, 0.167529201201275),
    (37, 104.195285074880999, 0.165111145412977),
    (38, 119.148303851218998, 0.162989840195023),
    (39, 129.279454477251988, 0.160892118295792),
    (40, 137.930829549506996, 0.158856527408701),
];

/// Per-group Bartlett / joint-zero correlation test row (`BF_Bartlett`, `PHP_Bartlett`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BartlettGroupRow {
    pub group_name: String,
    /// `[BF(all zero vs u), BF(u vs u)]` (or log-BFs when `log_bf = true`).
    pub bf_tu: [f64; 2],
    /// `[Pr(all zero), Pr(not all zero)]`.
    pub php: [f64; 2],
}

/// Complete mixed continuous/ordinal correlation test & Bayes factor result (`cor_test` + `BF.cor_test`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorTestBfResult {
    pub n_vars: usize,
    pub n_groups: usize,
    pub n_chains: usize,
    pub draws_per_chain: usize,
    pub prior_df: f64,
    pub prior_scale: f64,
    pub corr_names: Vec<String>,
    pub cor_types: Vec<String>,
    pub mean_fisher_z: Vec<f64>,
    pub cov_fisher_z: Vec<Vec<f64>>,
    pub rhat: Vec<f64>,
    pub estimates: Vec<ParamEstimate>,
    pub exploratory: Vec<ExploratoryRow>,
    pub prior_hyp_explo: [f64; 3],
    pub bartlett: Vec<BartlettGroupRow>,
    pub confirmatory: Option<ConfirmatoryResult>,
    pub log_bf: bool,
}

#[inline]
fn fisher_z(r: f64) -> f64 {
    let rc = r.clamp(-1.0 + 1e-15, 1.0 - 1e-15);
    0.5 * ((1.0 + rc) / (1.0 - rc)).ln()
}

/// Cancellation-free `ln(1 - tanh(y)^2) = ln(sech(y)^2) = 2 * (ln(2) - |y| - ln(1 + exp(-2*|y|)))`.
#[inline]
fn log_sech2(y: f64) -> f64 {
    let ay = y.abs();
    2.0 * (LN_2 - ay - (-2.0 * ay).exp().ln_1p())
}

// ── Joe (2006) Joint Uniform LKJ(eta = 1) Correlation Prior Sampler ──────────

/// Sample `n_draws` correlation matrices from the joint uniform `LKJ(eta = 1)` distribution
/// over `P x P` positive-definite correlation matrices via Joe's (2006) vine/partial-correlation
/// algorithm (`bct_prior.f90::draw_ju`).
///
/// Returns `n_draws` rows of length `M = P * (P - 1) / 2` in column-major lower-triangular
/// order `(1,0), (2,0), ..., (P-1,0), (2,1), ..., (P-1,P-2)`, optionally Fisher-z transformed.
// @method: bfpack-lkj-prior
pub fn draw_lkj_uniform_prior(
    p: usize,
    n_draws: usize,
    fisher_z_transform: bool,
    seed: u64,
) -> Result<Vec<Vec<f64>>> {
    if p < 2 {
        return Err(BfError::InvalidInput(
            "Correlation matrix dimension P must be at least 2".into(),
        ));
    }
    if n_draws == 0 {
        return Err(BfError::InvalidInput("n_draws must be positive".into()));
    }
    let m = p * (p - 1) / 2;
    let beta_dists: Vec<RandBeta<f64>> = (1..p)
        .map(|k| {
            let alpha = 0.5 * ((p + 1 - k) as f64);
            RandBeta::new(alpha, alpha)
                .map_err(|_| BfError::Numerical(format!("Invalid Beta({alpha}, {alpha})")))
        })
        .collect::<Result<Vec<_>>>()?;

    // Column-major lower-triangle index map
    let mut pair_idx = vec![vec![0usize; p]; p];
    let mut idx = 0usize;
    for j in 0..(p - 1) {
        for i in (j + 1)..p {
            pair_idx[i][j] = idx;
            pair_idx[j][i] = idx;
            idx += 1;
        }
    }

    let draws: Vec<Vec<f64>> = (0..n_draws)
        .into_par_iter()
        .map(|s| {
            let mut rng = ChaCha8Rng::seed_from_u64(
                seed.wrapping_add((s as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let mut rmat = DMatrix::identity(p, p);
            let mut out = vec![0.0_f64; m];

            // Subdiagonal k = 1: adjacent pairs (r, r + 1)
            for r in 0..(p - 1) {
                let val = 2.0 * beta_dists[0].sample(&mut rng) - 1.0;
                rmat[(r, r + 1)] = val;
                rmat[(r + 1, r)] = val;
                out[pair_idx[r + 1][r]] = val;
            }

            // Higher diagonals k = 2..(p - 1)
            for k in 2..p {
                let dist = &beta_dists[k - 1];
                let d_mid = k - 1;
                for i1 in 0..(p - k) {
                    let i2 = i1 + k;
                    let partial = 2.0 * dist.sample(&mut rng) - 1.0;
                    let mut v1 = DVector::zeros(d_mid);
                    let mut v2 = DVector::zeros(d_mid);
                    let mut sub = DMatrix::zeros(d_mid, d_mid);
                    for a in 0..d_mid {
                        v1[a] = rmat[(i1, i1 + 1 + a)];
                        v2[a] = rmat[(i2, i1 + 1 + a)];
                        for b in 0..d_mid {
                            sub[(a, b)] = rmat[(i1 + 1 + a, i1 + 1 + b)];
                        }
                    }
                    let val = if let Some(ch) = sub.cholesky() {
                        let l = ch.l();
                        if let (Some(a1), Some(a2)) = (
                            l.solve_lower_triangular(&v1),
                            l.solve_lower_triangular(&v2),
                        ) {
                            let d11 = a1.norm_squared();
                            let d22 = a2.norm_squared();
                            let d12 = a1.dot(&a2);
                            let rad = ((1.0 - d11).max(0.0) * (1.0 - d22).max(0.0)).sqrt();
                            (d12 + rad * partial).clamp(-1.0 + 1e-15, 1.0 - 1e-15)
                        } else {
                            partial
                        }
                    } else {
                        partial
                    };
                    rmat[(i1, i2)] = val;
                    rmat[(i2, i1)] = val;
                    out[pair_idx[i2][i1]] = val;
                }
            }

            if fisher_z_transform {
                for v in &mut out {
                    *v = fisher_z(*v);
                }
            }
            out
        })
        .collect();

    Ok(draws)
}

/// Student-t `(df, scale)` approximation to the marginal Fisher-z prior of `LKJ(eta = 1)`
/// for dimension `P`, matching `BFpack 1.6.0`'s `Fcor` table (with fitted linear `df` for `P > 20`)
/// and method-of-moments / MLE fit on `draw_lkj_uniform_prior` for `P > 40`.
pub fn fcor_student_t_params(p: usize, prior_iter: usize, seed: u64) -> Result<(f64, f64)> {
    if p < 2 {
        return Err(BfError::InvalidInput("P must be >= 2".into()));
    }
    if let Some(&(_, nu_tab, sigma_tab)) = FCOR_TABLE.iter().find(|&&(pp, _, _)| pp == p) {
        let nu = if p > 20 {
            2.944494 * (p as f64) + 1.864901
        } else {
            nu_tab
        };
        return Ok((nu, sigma_tab));
    }
    // P > 40: draw from Joe (2006) LKJ(eta = 1) prior and fit Student-t(0, sigma, nu)
    let m = p * (p - 1) / 2;
    let n_mat = (prior_iter / m.max(1)).clamp(200, 10_000);
    let draws = draw_lkj_uniform_prior(p, n_mat, true, seed)?;
    let n_tot = (draws.len() * m) as f64;
    let m2: f64 = draws
        .iter()
        .flat_map(|row| row.iter())
        .map(|&z| z * z)
        .sum::<f64>()
        / n_tot;
    let m4: f64 = draws
        .iter()
        .flat_map(|row| row.iter())
        .map(|&z| z.powi(4))
        .sum::<f64>()
        / n_tot;
    // Excess kurtosis of t_nu is 6 / (nu - 4) => nu = 4 + 6 / kurt_ex
    let kurt_ex = (m4 / (m2 * m2) - 3.0).max(0.05);
    let nu = (4.0 + 6.0 / kurt_ex).clamp(5.0, 3.0 * (p as f64) + 5.0);
    let sigma = (m2 * (nu - 2.0) / nu).max(1e-12).sqrt();
    Ok((nu, sigma))
}

// ── Cholesky Hyperspherical LKJ(eta = 1) Slice Sampler ───────────────────────

/// Map positive-definite correlation matrix `R` to unconstrained LKJ-Cholesky coordinates `y`.
fn init_y_from_r(r: &DMatrix<f64>) -> Vec<f64> {
    let p = r.nrows();
    let m = p * (p - 1) / 2;
    let mut y = vec![0.0_f64; m];
    let l = match cholesky_spd(r) {
        Ok(l) => l,
        Err(_) => return y,
    };
    let eps = 1e-12_f64;
    let mut idx = 0usize;
    for i in 1..p {
        let mut w = 1.0_f64;
        for j in 0..i {
            let denom = w.max(1e-300).sqrt();
            let z = (l[(i, j)] / denom).clamp(-1.0 + eps, 1.0 - eps);
            y[idx] = 0.5 * ((1.0 + z) / (1.0 - z)).ln();
            w *= (1.0 - z * z).max(1e-300);
            idx += 1;
        }
    }
    y
}

/// Build lower-triangular unit-row-norm Cholesky factor `L` from unconstrained coordinates `y`.
fn build_l_from_y(p: usize, y: &[f64]) -> DMatrix<f64> {
    let mut l = DMatrix::zeros(p, p);
    l[(0, 0)] = 1.0;
    let mut idx = 0usize;
    for i in 1..p {
        let mut w = 1.0_f64;
        for j in 0..i {
            let z = y[idx].tanh();
            l[(i, j)] = z * w.sqrt();
            w *= (1.0 - z * z).max(1e-300);
            idx += 1;
        }
        l[(i, i)] = w.max(1e-300).sqrt();
    }
    l
}

/// Exact log-Jacobian of the LKJ-Cholesky hyperspherical `y -> z -> L -> R` transform.
fn lkj_log_jacobian(p: usize, y: &[f64]) -> f64 {
    let mut log_jac = 0.0_f64;
    let mut idx = 0usize;
    for i in 1..p {
        for j in 0..i {
            let l1mz2 = log_sech2(y[idx]);
            // 1-indexed j_1 = j + 1 => expo = 1 + 0.5 * (P - j_1 - 1) = 1 + 0.5 * (P - j - 2)
            let expo = 1.0 + 0.5 * ((p - j - 2) as f64);
            log_jac += expo * l1mz2;
            idx += 1;
        }
    }
    log_jac
}

/// Evaluate exact log-posterior `ln p(y | Sz, n, eta)` directly from `L(y)` without redundant Cholesky.
fn logpost_corr_lkj(
    p: usize,
    n: f64,
    sz: &DMatrix<f64>,
    l_sz: Option<&DMatrix<f64>>,
    eta: f64,
    y: &[f64],
) -> f64 {
    let l = build_l_from_y(p, y);
    let mut log_det_r = 0.0_f64;
    for i in 0..p {
        let d = l[(i, i)];
        if !d.is_finite() || d <= 1e-150 {
            return f64::NEG_INFINITY;
        }
        log_det_r += d.ln();
    }
    log_det_r *= 2.0;

    // trace(R^{-1} Sz) = || L^{-1} L_Sz ||_F^2 (when L_Sz available) or tr(L^{-T} L^{-1} Sz)
    let trace_term = if let Some(lsz) = l_sz {
        match l.solve_lower_triangular(lsz) {
            Some(m_sol) => m_sol.norm_squared(),
            None => return f64::NEG_INFINITY,
        }
    } else {
        match l
            .solve_lower_triangular(sz)
            .and_then(|v| l.transpose().solve_upper_triangular(&v))
        {
            Some(x_sol) => (0..p).map(|i| x_sol[(i, i)]).sum(),
            None => return f64::NEG_INFINITY,
        }
    };

    let log_jac = lkj_log_jacobian(p, y);
    -0.5 * n * log_det_r - 0.5 * trace_term + (eta - 1.0) * log_det_r + log_jac
}

/// One full coordinate-wise stepping-out + shrinkage slice sweep over the `P*(P-1)/2`
/// unconstrained LKJ-Cholesky coordinates `y`, updating `(y, C, C_inv)` in place.
// @method: bfpack-lkj-slice
pub fn slice_update_corr_lkj<R: Rng>(
    p: usize,
    n: usize,
    sz: &DMatrix<f64>,
    eta: f64,
    y: &mut [f64],
    c_mat: &mut DMatrix<f64>,
    c_inv: &mut DMatrix<f64>,
    rng: &mut R,
) {
    let n_f = n as f64;
    let npar = p * (p - 1) / 2;
    let y_old = y.to_vec();
    let l_sz_owned = cholesky_spd(sz).ok();
    let l_sz = l_sz_owned.as_ref();

    let mut logf0 = logpost_corr_lkj(p, n_f, sz, l_sz, eta, y);
    const SLICE_W: f64 = 1.0;
    const MAX_STEPS: usize = 50;

    for k in 0..npar {
        let u: f64 = rng.gen_range(1e-15_f64..1.0);
        let logy = logf0 + u.ln();

        let y_curr = y[k];
        let mut lb = y_curr - SLICE_W * rng.gen::<f64>();
        let mut rb = lb + SLICE_W;

        // Stepping out on the left
        for _ in 0..MAX_STEPS {
            if lb < -7.5 {
                lb = -7.5;
                break;
            }
            y[k] = lb;
            if logpost_corr_lkj(p, n_f, sz, l_sz, eta, y) <= logy {
                break;
            }
            lb -= SLICE_W;
        }
        // Stepping out on the right
        for _ in 0..MAX_STEPS {
            if rb > 7.5 {
                rb = 7.5;
                break;
            }
            y[k] = rb;
            if logpost_corr_lkj(p, n_f, sz, l_sz, eta, y) <= logy {
                break;
            }
            rb += SLICE_W;
        }
        y[k] = y_curr;

        // Shrinkage
        let mut accepted = false;
        for _ in 0..500 {
            let y_prop = (lb + (rb - lb) * rng.gen::<f64>()).clamp(-7.0, 7.0);
            y[k] = y_prop;
            let lf = logpost_corr_lkj(p, n_f, sz, l_sz, eta, y);
            if lf >= logy {
                logf0 = lf;
                accepted = true;
                break;
            }
            if y_prop < y_curr {
                lb = y_prop;
            } else {
                rb = y_prop;
            }
            if (rb - lb) <= 1e-14 {
                break;
            }
        }
        if !accepted {
            y[k] = y_curr;
        }
    }

    // Reconstruct C = L * L^T and C^{-1} = L^{-T} * L^{-1}
    let l_final = build_l_from_y(p, y);
    if let Some(l_inv) = l_final.clone().try_inverse() {
        let mut r_new = &l_final * l_final.transpose();
        r_new = (&r_new + r_new.transpose()) * 0.5;
        for i in 0..p {
            r_new[(i, i)] = 1.0;
        }
        let mut inv_new = l_inv.transpose() * l_inv;
        inv_new = (&inv_new + inv_new.transpose()) * 0.5;
        if r_new.iter().all(|v| v.is_finite()) && inv_new.iter().all(|v| v.is_finite()) {
            *c_mat = r_new;
            *c_inv = inv_new;
            return;
        }
    }
    // Revert cleanly on any numerical degeneracy
    y.copy_from_slice(&y_old);
}

// ── Mixed Continuous & Ordinal Correlation Gibbs Engine ──────────────────────

/// Preprocessed group data ready for parallel Gibbs chains.
struct PreparedGroup {
    n: usize,
    p: usize,
    k: usize,
    y_mat: DMatrix<f64>,         // N x P (standardized for continuous; 1..=C for ordinal)
    x_mat: DMatrix<f64>,         // N x K (col 0 = intercept 1, remaining standardized)
    l_xtx_inv: DMatrix<f64>,     // Cholesky of (X^T X)^{-1}
    xtx_inv_xt: DMatrix<f64>,    // K x N
    b_init: DMatrix<f64>,        // K x P
    sd_init: Vec<f64>,           // length P (1.0 for ordinal)
    c_init: DMatrix<f64>,        // P x P
    sd_mh: Vec<f64>,             // proposal SD for continuous sigmas
    is_ordinal: Vec<bool>,       // length P
    n_cats: Vec<usize>,          // number of categories per ordinal var (0 for continuous)
    y_cats: Vec<Vec<usize>>,     // [p][i] 0-based category 0..n_cats[p] (only for ordinal)
}

fn prepare_group(
    y_rows: &[Vec<f64>],
    is_ordinal: &[bool],
    cov_rows: Option<&[Vec<f64>]>,
    group_idx: usize,
) -> Result<PreparedGroup> {
    let n = y_rows.len();
    let p = is_ordinal.len();
    if p < 2 {
        return Err(BfError::InvalidInput(
            "Correlation analysis requires at least 2 variables".into(),
        ));
    }
    let k_cov = cov_rows.and_then(|c| c.first()).map_or(0, |r| r.len());
    let k = 1 + k_cov;
    if n < 2 * p + 1 || n <= k + p {
        return Err(BfError::InsufficientData(format!(
            "Group {} has too few observations (n={n}, P={p}, K={k}; need n >= max(2*P+1, K+P+1))",
            group_idx + 1
        )));
    }
    if let Some(cr) = cov_rows {
        if cr.len() != n {
            return Err(BfError::InvalidInput(format!(
                "Group {}: covariates rows ({}) != data rows ({n})",
                group_idx + 1,
                cr.len()
            )));
        }
    }

    let mut y_mat = DMatrix::zeros(n, p);
    let mut n_cats = vec![0usize; p];
    let mut y_cats: Vec<Vec<usize>> = vec![Vec::new(); p];

    for col in 0..p {
        let mut col_vals = Vec::with_capacity(n);
        for (i, row) in y_rows.iter().enumerate() {
            if row.len() != p {
                return Err(BfError::InvalidInput(format!(
                    "Group {} row {} has {} cols, expected {p}",
                    group_idx + 1,
                    i,
                    row.len()
                )));
            }
            let v = row[col];
            if !v.is_finite() {
                return Err(BfError::InvalidInput(format!(
                    "Group {} contains non-finite data at ({i}, {col})",
                    group_idx + 1
                )));
            }
            col_vals.push(v);
        }

        if is_ordinal[col] {
            // Map distinct sorted values to contiguous 0..C (stored as 1..=C in y_mat)
            let mut uniq: Vec<f64> = col_vals.clone();
            uniq.sort_by(|a, b| a.total_cmp(b));
            uniq.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
            let c = uniq.len();
            if c < 2 {
                return Err(BfError::InvalidInput(format!(
                    "Group {} ordinal variable {} is constant (only {c} category)",
                    group_idx + 1,
                    col + 1
                )));
            }
            n_cats[col] = c;
            let mut cats = Vec::with_capacity(n);
            for (i, &v) in col_vals.iter().enumerate() {
                let cid = uniq
                    .iter()
                    .position(|&u| (u - v).abs() <= 1e-12)
                    .unwrap_or(0);
                cats.push(cid);
                y_mat[(i, col)] = (cid + 1) as f64;
            }
            y_cats[col] = cats;
        } else {
            let nf = n as f64;
            let mean = col_vals.iter().sum::<f64>() / nf;
            let var = col_vals
                .iter()
                .map(|&v| (v - mean) * (v - mean))
                .sum::<f64>()
                / (nf - 1.0);
            if var <= 0.0 {
                return Err(BfError::InvalidInput(format!(
                    "Group {} continuous variable {} has zero variance",
                    group_idx + 1,
                    col + 1
                )));
            }
            let sd = var.sqrt();
            for (i, &v) in col_vals.iter().enumerate() {
                y_mat[(i, col)] = (v - mean) / sd;
            }
        }
    }

    // Build design matrix X = [1, standardized covariates]
    let mut x_mat = DMatrix::zeros(n, k);
    for i in 0..n {
        x_mat[(i, 0)] = 1.0;
    }
    if let Some(cr) = cov_rows {
        for c in 0..k_cov {
            let mut vals = Vec::with_capacity(n);
            for (i, row) in cr.iter().enumerate() {
                if row.len() != k_cov || !row[c].is_finite() {
                    return Err(BfError::InvalidInput(format!(
                        "Group {} invalid covariate entry at ({i}, {c})",
                        group_idx + 1
                    )));
                }
                vals.push(row[c]);
            }
            let nf = n as f64;
            let mean = vals.iter().sum::<f64>() / nf;
            let var = vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() / (nf - 1.0);
            let sd = if var > 1e-24 { var.sqrt() } else { 1.0 };
            for (i, &v) in vals.iter().enumerate() {
                x_mat[(i, 1 + c)] = (v - mean) / sd;
            }
        }
    }

    let xtx = x_mat.transpose() * &x_mat;
    let l_xtx = cholesky_spd(&xtx).map_err(|_| {
        BfError::Design(format!(
            "Group {}: covariate design matrix X is rank-deficient",
            group_idx + 1
        ))
    })?;
    let l_xtx_inv_raw = l_xtx
        .try_inverse()
        .ok_or_else(|| BfError::Design("Failed inverting X^T X Cholesky factor".into()))?;
    let xtx_inv = l_xtx_inv_raw.transpose() * l_xtx_inv_raw;
    let l_xtx_inv = cholesky_spd(&xtx_inv)?;
    let xtx_inv_xt = &xtx_inv * x_mat.transpose();

    // Initial OLS estimates on standardized continuous / integer-coded ordinal Y
    let b_init = &xtx_inv_xt * &y_mat;
    let resid = &y_mat - &x_mat * &b_init;
    let ss = resid.transpose() * &resid;
    let sigma_hat = &ss / (n as f64);

    let mut sd_init = vec![1.0_f64; p];
    let mut sd_mh = vec![0.1_f64; p];
    let mut c_init = DMatrix::identity(p, p);
    for col in 0..p {
        let s = sigma_hat[(col, col)].max(1e-6).sqrt();
        if !is_ordinal[col] {
            sd_init[col] = s;
            // Approximate posterior SD of sigma_p ~ sigma_p / sqrt(2 * n)
            sd_mh[col] = (s / (2.0 * (n as f64)).sqrt()).clamp(0.02, 0.5);
        }
    }
    for i in 0..p {
        for j in 0..p {
            if i != j {
                let di = sigma_hat[(i, i)].max(1e-6).sqrt();
                let dj = sigma_hat[(j, j)].max(1e-6).sqrt();
                c_init[(i, j)] = (sigma_hat[(i, j)] / (di * dj)).clamp(-0.95, 0.95);
            }
        }
    }
    c_init = (&c_init + c_init.transpose()) * 0.5;
    for i in 0..p {
        c_init[(i, i)] = 1.0;
    }
    // Gently shrink toward identity if initial sample correlation is not strictly SPD
    let mut shrink = 1.0;
    while cholesky_spd(&c_init).is_err() && shrink > 0.05 {
        shrink *= 0.8;
        for i in 0..p {
            for j in 0..p {
                if i != j {
                    c_init[(i, j)] *= 0.8;
                }
            }
        }
    }

    Ok(PreparedGroup {
        n,
        p,
        k,
        y_mat,
        x_mat,
        l_xtx_inv,
        xtx_inv_xt,
        b_init,
        sd_init,
        c_init,
        sd_mh,
        is_ordinal: is_ordinal.to_vec(),
        n_cats,
        y_cats,
    })
}

/// Run one independent Gibbs chain for a single group, returning `draws_per_chain` vectors
/// of length `M = P * (P - 1) / 2` (column-major lower triangle of `C`).
fn run_group_chain(
    g: &PreparedGroup,
    burnin: usize,
    draws_per_chain: usize,
    seed: u64,
) -> Vec<Vec<f64>> {
    let n = g.n;
    let p = g.p;
    let k = g.k;
    let m = p * (p - 1) / 2;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let mut b_curr = g.b_init.clone();
    let mut sigma_curr = g.sd_init.clone();
    let mut c_curr = g.c_init.clone();
    let mut c_inv = cholesky_spd(&c_curr)
        .ok()
        .and_then(|l| l.try_inverse())
        .map(|li| li.transpose() * li)
        .unwrap_or_else(|| DMatrix::identity(p, p));
    let mut y_lkj = init_y_from_r(&c_curr);

    // Initialize thresholds alpha[p] (length n_cats[p] + 1) and latent W
    let mut alphas: Vec<Vec<f64>> = vec![Vec::new(); p];
    let mut w_mat = g.y_mat.clone();
    for col in 0..p {
        if g.is_ordinal[col] {
            let c = g.n_cats[col];
            let mut a = vec![0.0_f64; c + 1];
            a[0] = f64::NEG_INFINITY;
            a[1] = 0.0; // location-identified cutpoint alpha_1 = 0
            for cat in 2..c {
                a[cat] = 0.3 * ((cat - 1) as f64);
            }
            a[c] = f64::INFINITY;
            // Initialize W strictly inside each observation's category interval
            for i in 0..n {
                let cid = g.y_cats[col][i];
                let lb = a[cid];
                let ub = a[cid + 1];
                w_mat[(i, col)] = if lb.is_finite() && ub.is_finite() {
                    0.5 * (lb + ub)
                } else if lb.is_finite() {
                    lb + 0.5
                } else {
                    ub - 0.5
                };
            }
            // Re-estimate initial B column on latent W scale
            let b_col = &g.xtx_inv_xt * w_mat.column(col);
            for r in 0..k {
                b_curr[(r, col)] = b_col[r];
            }
            alphas[col] = a;
        }
    }

    let mut stored: Vec<Vec<f64>> = Vec::with_capacity(draws_per_chain);
    let mut z_kp = DMatrix::zeros(k, p);
    let mut sz = DMatrix::zeros(p, p);
    let mut omega = DMatrix::zeros(p, p);
    let mut cat_max = Vec::new();
    let mut cat_min = Vec::new();

    let total_iters = burnin + draws_per_chain;
    for iter_idx in 0..total_iters {
        // 1. Mean matrix M = X * B and precision matrix Omega = D_sigma^{-1} C^{-1} D_sigma^{-1}
        let mean_mat = &g.x_mat * &b_curr;
        for i in 0..p {
            let inv_si = 1.0 / sigma_curr[i];
            for j in 0..p {
                omega[(i, j)] = c_inv[(i, j)] * inv_si / sigma_curr[j];
            }
        }

        // 2. Albert–Chib ordinal latent W & threshold updates (exact O(P^2) precision conditionals)
        for col in 0..p {
            if !g.is_ordinal[col] {
                continue;
            }
            let c = g.n_cats[col];
            let om_pp = omega[(col, col)].max(1e-30);
            let cond_sd = (1.0 / om_pp).sqrt();
            let a = &mut alphas[col];

            cat_max.clear();
            cat_max.resize(c, f64::NEG_INFINITY);
            cat_min.clear();
            cat_min.resize(c, f64::INFINITY);

            for i in 0..n {
                let mut sum_other = 0.0_f64;
                for q in 0..p {
                    if q != col {
                        sum_other += omega[(col, q)] * (w_mat[(i, q)] - mean_mat[(i, q)]);
                    }
                }
                let cond_mean = mean_mat[(i, col)] - sum_other / om_pp;
                let cid = g.y_cats[col][i];
                let lb = a[cid];
                let ub = a[cid + 1];
                let w_new = sample_trunc_norm_exact(lb, ub, cond_mean, cond_sd, &mut rng);
                w_mat[(i, col)] = w_new;
                if w_new > cat_max[cid] {
                    cat_max[cid] = w_new;
                }
                if w_new < cat_min[cid] {
                    cat_min[cid] = w_new;
                }
            }

            // Update free thresholds alpha[2..c] (alpha[1] == 0 fixed for location identification)
            if c > 2 {
                for cat in 2..c {
                    let lo = cat_max[cat - 1];
                    let hi = cat_min[cat];
                    if lo.is_finite() && hi.is_finite() && hi > lo {
                        let u = rng.gen::<f64>() * 0.999998 + 0.000001;
                        a[cat] = lo + u * (hi - lo);
                    }
                }
            }
        }

        // 3. Matrix-normal conjugate draw for regression coefficients B
        // Sigma = D_sigma C D_sigma => L_Sigma = D_sigma L_C
        let mut sigma_mat = DMatrix::zeros(p, p);
        for i in 0..p {
            for j in 0..p {
                sigma_mat[(i, j)] = sigma_curr[i] * c_curr[(i, j)] * sigma_curr[j];
            }
        }
        let b_mean = &g.xtx_inv_xt * &w_mat;
        if let Ok(l_sig) = cholesky_spd(&sigma_mat) {
            for r in 0..k {
                for c_idx in 0..p {
                    z_kp[(r, c_idx)] = StandardNormal.sample(&mut rng);
                }
            }
            b_curr = b_mean + &g.l_xtx_inv * &z_kp * l_sig.transpose();
        } else {
            b_curr = b_mean;
        }

        // 4. Residual sum of squares E = (W - X B)^T (W - X B) and standardized Sz
        let diff_mat = &w_mat - &g.x_mat * &b_curr;
        let mut err_mat = diff_mat.transpose() * &diff_mat;
        for i in 0..p {
            for j in 0..p {
                sz[(i, j)] = err_mat[(i, j)] / (sigma_curr[i] * sigma_curr[j]);
            }
        }

        // 5. LKJ(eta = 1) Cholesky slice sweep for correlation matrix C
        slice_update_corr_lkj(p, n, &sz, 1.0, &mut y_lkj, &mut c_curr, &mut c_inv, &mut rng);

        // 6. Continuous variable SD updates via random-walk MH
        for col in 0..p {
            if g.is_ordinal[col] {
                continue;
            }
            let s_old = sigma_curr[col];
            let z_rw: f64 = StandardNormal.sample(&mut rng);
            let s_can = s_old + g.sd_mh[col] * z_rw;
            if s_can <= 0.0 {
                continue;
            }
            let aa = c_inv[(col, col)] * err_mat[(col, col)];
            let mut bb = 0.0_f64;
            for q in 0..p {
                if q != col {
                    bb += err_mat[(col, q)] * c_inv[(col, q)] / sigma_curr[q];
                }
            }
            let log_r = (-(n as f64) + 1.0) * (s_can.ln() - s_old.ln())
                - 0.5 * aa * (s_can.powi(-2) - s_old.powi(-2))
                - bb * (s_can.recip() - s_old.recip());
            if log_r >= 0.0 || rng.gen::<f64>().ln() < log_r {
                sigma_curr[col] = s_can;
            }
        }

        // 7. Exact Liu–Sabatti (2000) multiplicative parameter expansion for ordinal variables
        // Move: (B_p, alpha_{2..C-1,p}, W_p) -> e^eps * (B_p, alpha_{2..C-1,p}, W_p), eps ~ N(0, 0.1^2)
        for i in 0..p {
            let inv_si = 1.0 / sigma_curr[i];
            for j in 0..p {
                omega[(i, j)] = c_inv[(i, j)] * inv_si / sigma_curr[j];
            }
        }
        for col in 0..p {
            if !g.is_ordinal[col] {
                continue;
            }
            let z_ls: f64 = StandardNormal.sample(&mut rng);
            let eps = 0.1 * z_ls;
            let g_mult = eps.exp();
            let aa = 0.5 * err_mat[(col, col)] * omega[(col, col)];
            let mut bb = 0.0_f64;
            for q in 0..p {
                if q != col {
                    bb += err_mat[(col, q)] * omega[(col, q)];
                }
            }
            let dim_scaled = (k + g.n_cats[col] - 2 + n) as f64;
            let log_r = dim_scaled * eps - aa * (g_mult * g_mult - 1.0) - bb * (g_mult - 1.0);
            if log_r >= 0.0 || rng.gen::<f64>().ln() < log_r {
                for r in 0..k {
                    b_curr[(r, col)] *= g_mult;
                }
                for cat in 2..g.n_cats[col] {
                    alphas[col][cat] *= g_mult;
                }
                for i in 0..n {
                    w_mat[(i, col)] *= g_mult;
                }
                // Keep err_mat consistent for any subsequent ordinal variable in the same sweep
                for q in 0..p {
                    if q != col {
                        err_mat[(col, q)] *= g_mult;
                        err_mat[(q, col)] *= g_mult;
                    }
                }
                err_mat[(col, col)] *= g_mult * g_mult;
            }
        }

        // Record post-burnin correlation matrix lower triangle
        if iter_idx >= burnin {
            let mut row_c = Vec::with_capacity(m);
            for j in 0..(p - 1) {
                for i in (j + 1)..p {
                    row_c.push(c_curr[(i, j)]);
                }
            }
            stored.push(row_c);
        }
    }

    stored
}

/// Determine correlation type string matching `BFpack::cor_test`.
fn classify_cor_type(ord1: bool, cats1: usize, ord2: bool, cats2: usize) -> String {
    let lvl = |ord: bool, cats: usize| -> &'static str {
        if !ord {
            "numeric"
        } else if cats == 2 {
            "dichotomous"
        } else {
            "ordinal"
        }
    };
    match (lvl(ord1, cats1), lvl(ord2, cats2)) {
        ("numeric", "numeric") => "product-moment",
        ("dichotomous", "dichotomous") => "tetrachoric",
        ("ordinal", "ordinal") => "polychoric",
        ("ordinal", "numeric") | ("numeric", "ordinal") => "polyserial",
        ("ordinal", "dichotomous") | ("dichotomous", "ordinal") => "polychoric",
        ("numeric", "dichotomous") | ("dichotomous", "numeric") => "biserial",
        _ => "product-moment",
    }
    .into()
}

/// Complete Multi-Group Mixed Continuous & Ordinal Correlation Gibbs + `BF.cor_test` Engine.
// @method: bfpack-cor-gibbs
#[allow(clippy::too_many_arguments)]
pub fn cor_test_bf(
    groups_data: &[Vec<Vec<f64>>],
    is_ordinal: &[bool],
    covariates: Option<&[Vec<Vec<f64>>]>,
    var_names: Option<&[String]>,
    n_iter: usize,
    burnin: usize,
    prior_iter: usize,
    hypotheses: Option<&[HypothesisSpec]>,
    complement: bool,
    prior_hyp_explo: Option<[f64; 3]>,
    prior_hyp_conf: Option<&[f64]>,
    cov_prob: f64,
    log_bf: bool,
    seed: u64,
) -> Result<CorTestBfResult> {
    let n_groups = groups_data.len();
    let p = is_ordinal.len();
    if n_groups == 0 {
        return Err(BfError::InvalidInput("groups_data must be non-empty".into()));
    }
    if p < 2 {
        return Err(BfError::InvalidInput(
            "Correlation analysis requires at least 2 variables".into(),
        ));
    }
    if n_iter < 30 {
        return Err(BfError::InvalidInput(
            "n_iter must be at least 30".into(),
        ));
    }
    if !(cov_prob > 0.0 && cov_prob < 1.0) {
        return Err(BfError::InvalidInput(
            "cov_prob must lie strictly between 0 and 1".into(),
        ));
    }
    if let Some(covs) = covariates {
        if covs.len() != n_groups {
            return Err(BfError::InvalidInput(
                "covariates list length must match groups_data length".into(),
            ));
        }
    }

    let names: Vec<String> = match var_names {
        Some(vn) if vn.len() == p => vn.to_vec(),
        _ => (0..p).map(|i| format!("V{}", i + 1)).collect(),
    };

    let prepared: Vec<PreparedGroup> = (0..n_groups)
        .map(|g| {
            let cov_g = covariates.map(|c| c[g].as_slice());
            prepare_group(&groups_data[g], is_ordinal, cov_g, g)
        })
        .collect::<Result<Vec<_>>>()?;

    let n_chains = 3usize;
    let draws_per_chain = n_iter.div_ceil(n_chains);
    let total_draws = n_chains * draws_per_chain;
    let m_group = p * (p - 1) / 2;
    let m_total = n_groups * m_group;

    // Run (n_groups * 3) independent chains in parallel via Rayon
    let tasks: Vec<(usize, usize)> = (0..n_groups)
        .flat_map(|g| (0..n_chains).map(move |c| (g, c)))
        .collect();
    let chain_outputs: Vec<Vec<Vec<f64>>> = tasks
        .par_iter()
        .map(|&(g, c)| {
            let ch_seed = seed
                .wrapping_add(((g * n_chains + c + 1) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            run_group_chain(&prepared[g], burnin, draws_per_chain, ch_seed)
        })
        .collect();

    // Organize correlation names, types, posterior summaries, Rhat, and Fisher-z mean & cov
    let mut corr_names = Vec::with_capacity(m_total);
    let mut cor_types = Vec::with_capacity(m_total);
    let mut mean_z_vec = DVector::zeros(m_total);
    let mut cov_z_mat = DMatrix::zeros(m_total, m_total);
    let mut rhat_vec = Vec::with_capacity(m_total);
    let mut estimates = Vec::with_capacity(m_total);

    let alpha_half = 0.5 * (1.0 - cov_prob);

    for g in 0..n_groups {
        let base = g * m_group;
        let mut z_draws_g = DMatrix::zeros(total_draws, m_group);
        let mut raw_cols: Vec<Vec<f64>> = vec![Vec::with_capacity(total_draws); m_group];
        let mut z_chains: Vec<Vec<Vec<f64>>> =
            vec![vec![Vec::with_capacity(draws_per_chain); n_chains]; m_group];

        for c in 0..n_chains {
            let ch = &chain_outputs[g * n_chains + c];
            for (s, draw) in ch.iter().enumerate() {
                let row_idx = c * draws_per_chain + s;
                for m_idx in 0..m_group {
                    let r_val = draw[m_idx];
                    let z_val = fisher_z(r_val);
                    raw_cols[m_idx].push(r_val);
                    z_chains[m_idx][c].push(z_val);
                    z_draws_g[(row_idx, m_idx)] = z_val;
                }
            }
        }

        // Names & types in column-major lower-triangle order
        let mut m_idx = 0usize;
        for j in 0..(p - 1) {
            for i in (j + 1)..p {
                let cname = if n_groups == 1 {
                    format!("{}_with_{}", names[i], names[j])
                } else {
                    format!("{}_with_{}_in_g{}", names[i], names[j], g + 1)
                };
                corr_names.push(cname.clone());
                cor_types.push(classify_cor_type(
                    prepared[g].is_ordinal[i],
                    prepared[g].n_cats[i],
                    prepared[g].is_ordinal[j],
                    prepared[g].n_cats[j],
                ));

                // Gelman-Rubin Rhat on Fisher-z draws
                rhat_vec.push(gelman_rubin_rhat(&z_chains[m_idx]));

                // Posterior estimates on raw correlation scale
                let mean_r = raw_cols[m_idx].iter().sum::<f64>() / (total_draws as f64);
                let prob_gt_0 = (raw_cols[m_idx].iter().filter(|&&v| v > 0.0).count() as f64)
                    / (total_draws as f64);
                let mut sorted_r = raw_cols[m_idx].clone();
                sorted_r.sort_by(|a, b| a.total_cmp(b));
                estimates.push(ParamEstimate {
                    name: cname,
                    mean: mean_r,
                    median: quantile_sorted(&sorted_r, 0.5),
                    ci_lower: quantile_sorted(&sorted_r, alpha_half),
                    ci_upper: quantile_sorted(&sorted_r, 1.0 - alpha_half),
                    prob_gt_0,
                });

                // Fisher-z median (matching BF.cortest.R line 623)
                let mut sorted_z: Vec<f64> = (0..total_draws).map(|s| z_draws_g[(s, m_idx)]).collect();
                sorted_z.sort_by(|a, b| a.total_cmp(b));
                mean_z_vec[base + m_idx] = quantile_sorted(&sorted_z, 0.5);

                m_idx += 1;
            }
        }

        // Group Fisher-z MLE covariance matrix (= sandwich(lm(Z ~ 1)) * S in BF.cortest.R)
        let mut z_col_means = vec![0.0_f64; m_group];
        for c_idx in 0..m_group {
            z_col_means[c_idx] =
                (0..total_draws).map(|s| z_draws_g[(s, c_idx)]).sum::<f64>() / (total_draws as f64);
        }
        for c1 in 0..m_group {
            for c2 in c1..m_group {
                let cov_val: f64 = (0..total_draws)
                    .map(|s| (z_draws_g[(s, c1)] - z_col_means[c1]) * (z_draws_g[(s, c2)] - z_col_means[c2]))
                    .sum::<f64>()
                    / (total_draws as f64);
                cov_z_mat[(base + c1, base + c2)] = cov_val;
                cov_z_mat[(base + c2, base + c1)] = cov_val;
            }
        }
    }

    // Prior Fisher-z Student-t(0, sigma_P^2 * I, nu_P)
    let (prior_df, prior_scale) = fcor_student_t_params(p, prior_iter, seed ^ 0x4242)?;
    let prior_explo = normalize_prior_explo_3(prior_hyp_explo)?;

    // Exploratory BFs per correlation
    let log_rc0 = log_dt_scaled(0.0, 0.0, prior_scale, prior_df);
    let mut exploratory = Vec::with_capacity(m_total);
    for idx in 0..m_total {
        let mu_z = mean_z_vec[idx];
        let sd_z = cov_z_mat[(idx, idx)].max(1e-30).sqrt();
        let rf = [
            log_dnorm(0.0, mu_z, sd_z),
            bf_log_ndtr(-mu_z / sd_z),
            bf_log_ndtr(mu_z / sd_z),
        ];
        let rc = [log_rc0, -LN_2, -LN_2];
        let lbf = [rf[0] - rc[0], rf[1] - rc[1], rf[2] - rc[2]];
        let lun = [
            if prior_explo[0] > 0.0 { lbf[0] + prior_explo[0].ln() } else { f64::NEG_INFINITY },
            if prior_explo[1] > 0.0 { lbf[1] + prior_explo[1].ln() } else { f64::NEG_INFINITY },
            if prior_explo[2] > 0.0 { lbf[2] + prior_explo[2].ln() } else { f64::NEG_INFINITY },
        ];
        let lse = logsumexp(&lun);
        exploratory.push(ExploratoryRow {
            name: corr_names[idx].clone(),
            bf_tu: if log_bf {
                lbf
            } else {
                [lbf[0].exp(), lbf[1].exp(), lbf[2].exp()]
            },
            php: [
                (lun[0] - lse).exp(),
                (lun[1] - lse).exp(),
                (lun[2] - lse).exp(),
            ],
        });
    }

    // Per-group joint-zero Bartlett test (using exact sigma_P^2 * I, fixing upstream approx_studt[1]^2 bug!)
    let zero_g = DVector::zeros(m_group);
    let scale0_g = DMatrix::from_diagonal_element(m_group, m_group, prior_scale * prior_scale);
    let log_rc0_bart = log_dmvt(&zero_g, &zero_g, &scale0_g, prior_df)?;
    let mut bartlett = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
        let base = g * m_group;
        let mu_g = mean_z_vec.rows(base, m_group).into_owned();
        let cov_g = cov_z_mat.view((base, base), (m_group, m_group)).into_owned();
        let log_rf0_bart = log_dmvnorm(&zero_g, &mu_g, &cov_g)?;
        let lbf0 = log_rf0_bart - log_rc0_bart;
        let lse = logsumexp(&[lbf0, 0.0]);
        let p0 = (lbf0 - lse).exp();
        bartlett.push(BartlettGroupRow {
            group_name: format!("group{}", g + 1),
            bf_tu: if log_bf { [lbf0, 0.0] } else { [lbf0.exp(), 1.0] },
            php: [p0, 1.0 - p0],
        });
    }

    // Confirmatory hypothesis testing on Fisher-z transformed scale
    let confirmatory = if let Some(hyps) = hypotheses {
        if hyps.is_empty() {
            None
        } else {
            let mut hyps_z = Vec::with_capacity(hyps.len());
            for h in hyps {
                h.validate(m_total)?;
                let mut b_eq_z = Vec::with_capacity(h.b_eq.len());
                for &b in &h.b_eq {
                    if b.abs() >= 1.0 {
                        return Err(BfError::InvalidInput(format!(
                            "Correlation constraint RHS ({b}) must lie strictly in (-1, 1)"
                        )));
                    }
                    b_eq_z.push(fisher_z(b));
                }
                let mut b_ineq_z = Vec::with_capacity(h.b_ineq.len());
                for &b in &h.b_ineq {
                    if b.abs() >= 1.0 {
                        return Err(BfError::InvalidInput(format!(
                            "Correlation constraint RHS ({b}) must lie strictly in (-1, 1)"
                        )));
                    }
                    b_ineq_z.push(fisher_z(b));
                }
                hyps_z.push(HypothesisSpec {
                    label: h.label.clone(),
                    r_eq: h.r_eq.clone(),
                    b_eq: b_eq_z,
                    r_ineq: h.r_ineq.clone(),
                    b_ineq: b_ineq_z,
                });
            }

            let mean0 = DVector::zeros(m_total);
            let scale0 = DMatrix::from_diagonal_element(m_total, m_total, prior_scale * prior_scale);
            let n_samples = prior_iter.clamp(10_000, 100_000);
            let mut log_relcomp = Vec::with_capacity(hyps_z.len() + 1);
            let mut log_relfit = Vec::with_capacity(hyps_z.len() + 1);
            let mut labels: Vec<String> = hyps_z.iter().map(|h| h.label.clone()).collect();

            for (idx, hz) in hyps_z.iter().enumerate() {
                let sc = seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95));
                let sf = seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                log_relcomp.push(student_measures(&mean0, &scale0, prior_df, hz, n_samples, sc)?);
                log_relfit.push(gaussian_measures(&mean_z_vec, &cov_z_mat, hz, n_samples, sf)?);
            }

            let mut active_complement = false;
            if complement {
                let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA076_1D64_78BD_642F);
                let topo = classify_complement(&hyps_z, m_total, &mut rng);
                let cc = student_complement_measure(
                    &mean0,
                    &scale0,
                    prior_df,
                    &hyps_z,
                    &log_relcomp,
                    topo,
                    n_samples,
                    seed ^ 0x1111,
                )?;
                let cf = gaussian_complement_measure(
                    &mean_z_vec,
                    &cov_z_mat,
                    &hyps_z,
                    &log_relfit,
                    topo,
                    n_samples,
                    seed ^ 0x2222,
                )?;
                if let (Some(c_v), Some(f_v)) = (cc, cf) {
                    log_relcomp.push(c_v);
                    log_relfit.push(f_v);
                    labels.push("complement".into());
                    active_complement = true;
                }
            }

            Some(build_confirmatory_result(
                labels,
                &log_relcomp,
                &log_relfit,
                active_complement,
                complement,
                prior_hyp_conf,
                log_bf,
            ))
        }
    } else {
        None
    };

    let cov_z_vec: Vec<Vec<f64>> = (0..m_total)
        .map(|i| (0..m_total).map(|j| cov_z_mat[(i, j)]).collect())
        .collect();

    Ok(CorTestBfResult {
        n_vars: p,
        n_groups,
        n_chains,
        draws_per_chain,
        prior_df,
        prior_scale,
        corr_names,
        cor_types,
        mean_fisher_z: mean_z_vec.as_slice().to_vec(),
        cov_fisher_z: cov_z_vec,
        rhat: rhat_vec,
        estimates,
        exploratory,
        prior_hyp_explo: prior_explo,
        bartlett,
        confirmatory,
        log_bf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joe_2006_lkj_prior_exact_moments() {
        // P = 2: rho ~ Uniform(-1, 1) => E[rho] = 0, Var(rho) = 1/3, Var(z) = pi^2 / 12
        let draws_r = draw_lkj_uniform_prior(2, 40_000, false, 42).unwrap();
        let n = draws_r.len() as f64;
        let mean_r: f64 = draws_r.iter().map(|d| d[0]).sum::<f64>() / n;
        let var_r: f64 = draws_r.iter().map(|d| (d[0] - mean_r).powi(2)).sum::<f64>() / n;
        assert!(mean_r.abs() < 0.01, "P=2 mean_r={mean_r}");
        assert!((var_r - 1.0 / 3.0).abs() < 0.01, "P=2 var_r={var_r}");

        // P = 4: every marginal rho_ij ~ 2*Beta(2, 2) - 1 => Var(rho) = 1 / (P + 1) = 0.2
        let draws_4 = draw_lkj_uniform_prior(4, 30_000, false, 7).unwrap();
        for pair in 0..6 {
            let m: f64 = draws_4.iter().map(|d| d[pair]).sum::<f64>() / (draws_4.len() as f64);
            let v: f64 = draws_4
                .iter()
                .map(|d| (d[pair] - m).powi(2))
                .sum::<f64>()
                / (draws_4.len() as f64);
            assert!(m.abs() < 0.015, "P=4 pair {pair} mean={m}");
            assert!((v - 0.2).abs() < 0.015, "P=4 pair {pair} var={v}");
        }
    }

    #[test]
    fn continuous_and_ordinal_correlation_recovery() {
        // Generate n = 120 bivariate normal pairs with true rho = 0.65,
        // test both continuous-continuous and continuous-ordinal (4-level) recovery!
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let n = 120usize;
        let rho_true = 0.65_f64;
        let s2 = (1.0 - rho_true * rho_true).sqrt();
        let mut cont_rows = Vec::with_capacity(n);
        let mut mixed_rows = Vec::with_capacity(n);
        for _ in 0..n {
            let z1: f64 = StandardNormal.sample(&mut rng);
            let z2: f64 = StandardNormal.sample(&mut rng);
            let x1 = z1;
            let x2 = rho_true * z1 + s2 * z2;
            cont_rows.push(vec![x1, x2]);
            // Discretize x2 into 4 ordinal categories
            let ord = if x2 < -0.7 {
                1.0
            } else if x2 < 0.0 {
                2.0
            } else if x2 < 0.7 {
                3.0
            } else {
                4.0
            };
            mixed_rows.push(vec![x1, ord]);
        }

        let res_cont = cor_test_bf(
            &[cont_rows],
            &[false, false],
            None,
            Some(&["X".into(), "Y".into()]),
            1500,
            400,
            5000,
            None,
            true,
            None,
            None,
            0.95,
            false,
            42,
        )
        .unwrap();
        assert!((res_cont.estimates[0].mean - rho_true).abs() < 0.15);
        assert!(res_cont.rhat[0] < 1.05, "cont Rhat={}", res_cont.rhat[0]);
        assert!(res_cont.exploratory[0].bf_tu[2] > 1.5); // rho > 0 strongly supported
        // For P=2, Bartlett BF0u must equal single-correlation exploratory BF0u!
        assert!(
            (res_cont.bartlett[0].bf_tu[0] - res_cont.exploratory[0].bf_tu[0]).abs() < 1e-10
        );

        let res_mix = cor_test_bf(
            &[mixed_rows],
            &[false, true],
            None,
            Some(&["X".into(), "Y_ord".into()]),
            1800,
            500,
            5000,
            None,
            true,
            None,
            None,
            0.95,
            false,
            99,
        )
        .unwrap();
        assert_eq!(res_mix.cor_types[0], "polyserial");
        assert!(
            (res_mix.estimates[0].mean - rho_true).abs() < 0.18,
            "polyserial recovered {}",
            res_mix.estimates[0].mean
        );
        assert!(res_mix.rhat[0] < 1.10, "mixed Rhat={}", res_mix.rhat[0]);
    }

    #[test]
    fn multi_group_covariate_confirmatory_cor_test() {
        let mut rng = ChaCha8Rng::seed_from_u64(555);
        let n = 80usize;
        let gen_group = |rho: f64, rng: &mut ChaCha8Rng| -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
            let s2 = (1.0 - rho * rho).sqrt();
            let mut y = Vec::with_capacity(n);
            let mut x = Vec::with_capacity(n);
            for _ in 0..n {
                let cov: f64 = StandardNormal.sample(rng);
                let z1: f64 = StandardNormal.sample(rng);
                let z2: f64 = StandardNormal.sample(rng);
                y.push(vec![0.5 * cov + z1, -0.4 * cov + rho * z1 + s2 * z2]);
                x.push(vec![cov]);
            }
            (y, x)
        };
        let (g1, c1) = gen_group(0.70, &mut rng);
        let (g2, c2) = gen_group(0.10, &mut rng);
        let h_gt = HypothesisSpec {
            label: "rho_g1 > rho_g2".into(),
            r_eq: vec![],
            b_eq: vec![],
            r_ineq: vec![vec![1.0, -1.0]],
            b_ineq: vec![0.0],
        };
        let h_eq = HypothesisSpec {
            label: "rho_g1 = rho_g2".into(),
            r_eq: vec![vec![1.0, -1.0]],
            b_eq: vec![0.0],
            r_ineq: vec![],
            b_ineq: vec![],
        };
        let res = cor_test_bf(
            &[g1, g2],
            &[false, false],
            Some(&[c1, c2]),
            Some(&["A".into(), "B".into()]),
            1500,
            400,
            5000,
            Some(&[h_gt, h_eq]),
            true,
            None,
            None,
            0.95,
            false,
            42,
        )
        .unwrap();
        assert_eq!(res.n_groups, 2);
        assert!(res.estimates[0].mean > res.estimates[1].mean + 0.3);
        let conf = res.confirmatory.unwrap();
        assert!(conf.active_complement);
        assert!(conf.php_confirmatory[0] > 0.9); // rho_g1 > rho_g2 strongly preferred
    }
}
