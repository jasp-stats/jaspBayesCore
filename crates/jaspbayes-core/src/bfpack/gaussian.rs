//! Exact Gaussian Savage–Dickey / AAFBF Engine (`BF.default`, `Savage.Dickey.Gaussian`,
//! `BF.glm`, `BF.polr`).
//!
//! Given posterior `(mean_post, sigma_post)` and prior `(mean_prior, sigma_prior)`
//! (defaulting to `sigma_prior = sigma_post * n` and `mean_prior = 0` for exploratory
//! tests, relocated to the common boundary `R_stack^+ r_stack` for confirmatory tests),
//! computes exact exploratory Bayes factors (`=0`, `<0`, `>0`), posterior parameter
//! summaries, and confirmatory equality/inequality/complement Bayes factors and PHPs.

use nalgebra::{DMatrix, DVector};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};
use serde::{Deserialize, Serialize};

use crate::bfpack::constraints::{
    classify_complement, compute_common_boundary, ineq_1d_interval, merge_1d_intervals,
    null_space_basis, reduce_equalities, satisfies_inequalities, ComplementTopology,
    HypothesisSpec, ReducedEquality,
};
use crate::bfpack::orthant::{
    bf_log_ndtr, cholesky_spd, log_dmvnorm, log_norm_interval_prob, mvn_linear_ineq_prob,
};
use crate::error::{BfError, Result};
use crate::math::special::{log1mexp, log_dnorm, logsumexp, norm_ppf};

/// Per-parameter posterior summary row (matching `BFpack`'s `estimates` table).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParamEstimate {
    pub name: String,
    pub mean: f64,
    pub median: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub prob_gt_0: f64,
}

/// Per-parameter 3-way exploratory BF & PHP row (`=0`, `<0`, `>0`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExploratoryRow {
    pub name: String,
    /// `[BF(=0 vs u), BF(<0 vs u), BF(>0 vs u)]` (or log-BFs when `log_bf = true`).
    pub bf_tu: [f64; 3],
    /// `[Pr(=0), Pr(<0), Pr(>0)]`.
    pub php: [f64; 3],
}

/// Confirmatory hypothesis specification table row (matching `BFtable_confirmatory`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfirmatoryTableRow {
    pub label: String,
    pub complex_eq: f64,
    pub complex_ineq: f64,
    pub fit_eq: f64,
    pub fit_ineq: f64,
    pub bf_eq: f64,
    pub bf_ineq: f64,
    pub bf: f64,
    pub php: f64,
}

/// Complete confirmatory hypothesis testing result (shared across Gaussian, t-test, LM,
/// group-variance, and correlation engines).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfirmatoryResult {
    pub hypotheses: Vec<String>,
    pub active_complement: bool,
    pub prior_hyp_conf: Vec<f64>,
    /// `BF_{m, u}` (or `ln BF_{m, u}` when `log_bf = true`).
    pub bf_tu_confirmatory: Vec<f64>,
    /// `M x M` pairwise Bayes factor matrix `BF_{i, j}` (or `ln BF_{i, j}` when `log_bf = true`).
    pub bf_matrix_confirmatory: Vec<Vec<f64>>,
    pub php_confirmatory: Vec<f64>,
    pub bf_table_confirmatory: Vec<ConfirmatoryTableRow>,
}

/// Complete Gaussian AAFBF output (`BF.default`, `BF.glm`, `BF.polr`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GaussianBfResult {
    pub exploratory: Vec<ExploratoryRow>,
    pub prior_hyp_explo: [f64; 3],
    pub estimates: Vec<ParamEstimate>,
    pub confirmatory: Option<ConfirmatoryResult>,
    pub common_boundary_used: bool,
    pub log_bf: bool,
}

/// Normalize 3-way exploratory prior probabilities (default `[0.5, 0.25, 0.25]`,
/// matching `BFpack/R/helper_functions.R::process.prior.hyp.explo`).
pub fn normalize_prior_explo_3(prior: Option<[f64; 3]>) -> Result<[f64; 3]> {
    let p = prior.unwrap_or([0.5, 0.25, 0.25]);
    if p.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(BfError::InvalidInput(
            "prior_hyp_explo entries must be finite and non-negative".into(),
        ));
    }
    let s: f64 = p.iter().sum();
    if s <= 0.0 {
        return Err(BfError::InvalidInput(
            "prior_hyp_explo must sum to a positive value".into(),
        ));
    }
    Ok([p[0] / s, p[1] / s, p[2] / s])
}

/// Normalize 2-way exploratory prior probabilities (default `[0.5, 0.5]`).
pub fn normalize_prior_explo_2(prior: Option<[f64; 2]>) -> Result<[f64; 2]> {
    let p = prior.unwrap_or([0.5, 0.5]);
    if p.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err(BfError::InvalidInput(
            "prior_hyp_explo entries must be finite and non-negative".into(),
        ));
    }
    let s: f64 = p.iter().sum();
    if s <= 0.0 {
        return Err(BfError::InvalidInput(
            "prior_hyp_explo must sum to a positive value".into(),
        ));
    }
    Ok([p[0] / s, p[1] / s])
}

/// Normalize confirmatory prior probabilities matching `BFpack` rules (including gracefully
/// dropping the trailing complement prior weight when `complement == true` but the
/// constrained hypotheses cover the entire parameter space).
pub fn normalize_prior_conf(
    prior: Option<&[f64]>,
    m_eff: usize,
    complement_requested: bool,
    active_complement: bool,
) -> Vec<f64> {
    if let Some(p) = prior {
        let slice = if p.len() == m_eff {
            Some(p)
        } else if complement_requested && !active_complement && p.len() == m_eff + 1 {
            Some(&p[..m_eff])
        } else {
            None
        };
        if let Some(s_vals) = slice {
            if s_vals.iter().all(|&v| v.is_finite() && v >= 0.0) {
                let sum: f64 = s_vals.iter().sum();
                if sum > 0.0 {
                    return s_vals.iter().map(|&v| v / sum).collect();
                }
            }
        }
    }
    vec![1.0 / (m_eff as f64); m_eff]
}

/// Assemble `ConfirmatoryResult` from per-hypothesis `(log_c_eq, log_c_ineq)` and
/// `(log_f_eq, log_f_ineq)` arrays (with labels already including `"complement"` if active).
pub fn build_confirmatory_result(
    labels: Vec<String>,
    log_relcomp: &[(f64, f64)],
    log_relfit: &[(f64, f64)],
    active_complement: bool,
    complement_requested: bool,
    prior_hyp_conf: Option<&[f64]>,
    log_bf: bool,
) -> ConfirmatoryResult {
    let m = labels.len();
    let prior_probs =
        normalize_prior_conf(prior_hyp_conf, m, complement_requested, active_complement);

    let log_bf_eq: Vec<f64> = (0..m).map(|i| log_relfit[i].0 - log_relcomp[i].0).collect();
    let log_bf_ineq: Vec<f64> = (0..m).map(|i| log_relfit[i].1 - log_relcomp[i].1).collect();
    let log_bf_tu: Vec<f64> = (0..m)
        .map(|i| {
            if log_bf_eq[i].is_nan() || log_bf_ineq[i].is_nan() {
                f64::NEG_INFINITY
            } else {
                log_bf_eq[i] + log_bf_ineq[i]
            }
        })
        .collect();

    // Posterior hypothesis probabilities (underflow/overflow safe)
    let log_unnorm: Vec<f64> = (0..m)
        .map(|i| {
            if prior_probs[i] <= 0.0 {
                f64::NEG_INFINITY
            } else {
                log_bf_tu[i] + prior_probs[i].ln()
            }
        })
        .collect();
    let lse = logsumexp(&log_unnorm);
    let php: Vec<f64> = if lse.is_finite() {
        log_unnorm.iter().map(|&v| (v - lse).exp()).collect()
    } else {
        vec![0.0; m]
    };

    let mut bf_matrix = vec![vec![0.0_f64; m]; m];
    for i in 0..m {
        for j in 0..m {
            let ldiff = if i == j {
                0.0
            } else {
                log_bf_tu[i] - log_bf_tu[j]
            };
            bf_matrix[i][j] = if log_bf { ldiff } else { ldiff.exp() };
        }
    }

    let bf_tu_out: Vec<f64> = if log_bf {
        log_bf_tu.clone()
    } else {
        log_bf_tu.iter().map(|&v| v.exp()).collect()
    };

    let mut table = Vec::with_capacity(m);
    for i in 0..m {
        table.push(ConfirmatoryTableRow {
            label: labels[i].clone(),
            complex_eq: log_relcomp[i].0.exp(),
            complex_ineq: log_relcomp[i].1.exp(),
            fit_eq: log_relfit[i].0.exp(),
            fit_ineq: log_relfit[i].1.exp(),
            bf_eq: log_bf_eq[i].exp(),
            bf_ineq: log_bf_ineq[i].exp(),
            bf: log_bf_tu[i].exp(),
            php: php[i],
        });
    }

    ConfirmatoryResult {
        hypotheses: labels,
        active_complement,
        prior_hyp_conf: prior_probs,
        bf_tu_confirmatory: bf_tu_out,
        bf_matrix_confirmatory: bf_matrix,
        php_confirmatory: php,
        bf_table_confirmatory: table,
    }
}

/// Evaluate exact Gaussian relative measure `(ln density_eq, ln prob_ineq_given_eq)` for
/// `theta ~ N_K(mean, cov)` under `R_e * theta = b_e` and `R_i * theta > b_i`.
///
/// Reduces `R_e` to linearly independent rows, computes exact `ln N(b_e; R_e mean, R_e cov R_e^T)`,
/// projects onto the null space of `R_e` for exact conditional MVN `(mu_{theta|e}, Sigma_{theta|e})`,
/// and evaluates `P(R_i theta > b_i | R_e theta = b_e)` via exact 1D/2D/Genz-SOV/forc.
// @method: bfpack-gaussian-measures
pub fn gaussian_measures(
    mean: &DVector<f64>,
    cov: &DMatrix<f64>,
    hyp: &HypothesisSpec,
    n_samples: usize,
    seed: u64,
) -> Result<(f64, f64)> {
    let k = mean.len();
    let (r_eq_raw, b_eq_raw) = hyp.eq_matrix(k);
    let (r_ineq_raw, b_ineq_raw) = hyp.ineq_matrix(k);

    let (r_eq, b_eq) = match reduce_equalities(&r_eq_raw, &b_eq_raw) {
        ReducedEquality::Inconsistent => return Ok((f64::NEG_INFINITY, 0.0)),
        ReducedEquality::Consistent(r, b) => (r, b),
    };
    let q_e = r_eq.nrows();
    let q_i = r_ineq_raw.nrows();

    if q_e == 0 {
        if q_i == 0 {
            return Ok((0.0, 0.0));
        }
        let prob = mvn_linear_ineq_prob(mean, cov, &r_ineq_raw, &b_ineq_raw, n_samples, seed)?;
        return Ok((0.0, prob.log_prob));
    }

    // Equality marginal: R_e * theta ~ N(mu_e, sigma_ee)
    let mu_e = &r_eq * mean;
    let cov_re_t = cov * r_eq.transpose();
    let sigma_ee = &r_eq * &cov_re_t;
    let log_rel_e = log_dmvnorm(&b_eq, &mu_e, &sigma_ee)?;

    if q_i == 0 {
        return Ok((log_rel_e, 0.0));
    }

    // Conditional MVN on affine subspace R_e * theta = b_e:
    // theta | (R_e theta = b_e) = mu_cond + N_e * psi,  psi ~ N(0, N_e^T Sigma_cond N_e)
    let l_ee = cholesky_spd(&sigma_ee)?;
    let diff_e = &b_eq - &mu_e;
    let sol_diff = l_ee
        .solve_lower_triangular(&diff_e)
        .and_then(|v| l_ee.transpose().solve_upper_triangular(&v))
        .ok_or_else(|| BfError::Numerical("Failed solving Sigma_ee in gaussian_measures".into()))?;
    let mu_cond = mean + &cov_re_t * sol_diff;

    // Solve L_ee * W = R_e * cov => Sigma_cond = cov - W^T * W
    let rhs_w = cov_re_t.transpose();
    let w_mat = l_ee
        .solve_lower_triangular(&rhs_w)
        .ok_or_else(|| BfError::Numerical("Failed solving L_ee * W in gaussian_measures".into()))?;
    let sigma_cond = cov - w_mat.transpose() * w_mat;

    // Filter out any inequality rows that are deterministic given R_e * theta = b_e
    let null_basis = null_space_basis(&r_eq);
    let d_null = null_basis.ncols();
    if d_null == 0 {
        // Equalities determine theta uniquely; check if mu_cond satisfies R_i * mu_cond > b_i
        let vals = &r_ineq_raw * &mu_cond;
        let ok = (0..q_i).all(|i| vals[i] > b_ineq_raw[i]);
        return Ok((log_rel_e, if ok { 0.0 } else { f64::NEG_INFINITY }));
    }

    let r_psi_all = &r_ineq_raw * &null_basis;
    let b_psi_all = &b_ineq_raw - &r_ineq_raw * &mu_cond;
    let mut keep_rows = Vec::new();
    for i in 0..q_i {
        let row_norm: f64 = (0..d_null).map(|j| r_psi_all[(i, j)].powi(2)).sum::<f64>().sqrt();
        if row_norm <= 1e-12 {
            // Deterministic given equality: 0 > b_psi_all[i] <=> R_i * mu_cond > b_i
            if !(0.0 > b_psi_all[i]) {
                return Ok((log_rel_e, f64::NEG_INFINITY));
            }
        } else {
            keep_rows.push(i);
        }
    }
    if keep_rows.is_empty() {
        return Ok((log_rel_e, 0.0));
    }

    let m_keep = keep_rows.len();
    let mut r_psi = DMatrix::zeros(m_keep, d_null);
    let mut b_psi = DVector::zeros(m_keep);
    for (oi, &si) in keep_rows.iter().enumerate() {
        for j in 0..d_null {
            r_psi[(oi, j)] = r_psi_all[(si, j)];
        }
        b_psi[oi] = b_psi_all[si];
    }

    let sigma_psi = null_basis.transpose() * &sigma_cond * &null_basis;
    let zero_psi = DVector::zeros(d_null);
    let prob = mvn_linear_ineq_prob(&zero_psi, &sigma_psi, &r_psi, &b_psi, n_samples, seed)?;
    Ok((log_rel_e, prob.log_prob))
}

/// Compute exact log probability of the complement hypothesis under `N_K(mean, cov)`,
/// returning `Some((0.0, log_p_hc))` when complement is active, or `None` when hypotheses
/// cover the entire parameter space.
pub fn gaussian_complement_measure(
    mean: &DVector<f64>,
    cov: &DMatrix<f64>,
    hyps: &[HypothesisSpec],
    log_measures: &[(f64, f64)],
    topo: ComplementTopology,
    n_samples: usize,
    seed: u64,
) -> Result<Option<(f64, f64)>> {
    let k = mean.len();
    match topo {
        ComplementTopology::Unconstrained => Ok(Some((0.0, 0.0))),
        ComplementTopology::CoversAll => Ok(None),
        ComplementTopology::SingleInequality(idx) => {
            let lp = log_measures[idx].1;
            if lp >= 0.0 {
                Ok(None)
            } else if lp == f64::NEG_INFINITY {
                Ok(Some((0.0, 0.0)))
            } else {
                Ok(Some((0.0, log1mexp(-lp))))
            }
        }
        ComplementTopology::DisjointNonCovering => {
            let pure_logs: Vec<f64> = hyps
                .iter()
                .enumerate()
                .filter(|(_, h)| h.is_pure_inequality())
                .map(|(i, _)| log_measures[i].1)
                .collect();
            let log_sum = logsumexp(&pure_logs);
            if log_sum >= -1e-14 {
                Ok(None)
            } else if log_sum == f64::NEG_INFINITY {
                Ok(Some((0.0, 0.0)))
            } else {
                Ok(Some((0.0, log1mexp(-log_sum))))
            }
        }
        ComplementTopology::OverlappingNonCovering => {
            let pure_hyps: Vec<&HypothesisSpec> =
                hyps.iter().filter(|h| h.is_pure_inequality()).collect();
            if k == 1 {
                // Exact 1D union complement!
                let intervals: Vec<(f64, f64)> =
                    pure_hyps.iter().map(|h| ineq_1d_interval(h)).collect();
                let merged = merge_1d_intervals(intervals);
                let sd = cov[(0, 0)].max(1e-30).sqrt();
                let mut union_log_parts = Vec::with_capacity(merged.len());
                for (lb, ub) in merged {
                    let a = if lb.is_finite() {
                        (lb - mean[0]) / sd
                    } else {
                        f64::NEG_INFINITY
                    };
                    let b = if ub.is_finite() {
                        (ub - mean[0]) / sd
                    } else {
                        f64::INFINITY
                    };
                    union_log_parts.push(log_norm_interval_prob(a, b));
                }
                let log_union = logsumexp(&union_log_parts);
                return if log_union >= -1e-14 {
                    Ok(None)
                } else {
                    Ok(Some((0.0, log1mexp(-log_union))))
                };
            }

            // Multi-D overlapping complement via joint indicator sampling
            let l = cholesky_spd(cov)?;
            let n_draws = n_samples.max(100_000);
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut z = DVector::zeros(k);
            let mut x_slice = vec![0.0_f64; k];
            let mut outside = 0usize;
            for _ in 0..n_draws {
                for j in 0..k {
                    z[j] = StandardNormal.sample(&mut rng);
                }
                let draw = mean + &l * &z;
                for j in 0..k {
                    x_slice[j] = draw[j];
                }
                if !pure_hyps.iter().any(|h| satisfies_inequalities(h, &x_slice)) {
                    outside += 1;
                }
            }
            let p = (outside as f64) / (n_draws as f64);
            let lp = if p > 0.0 { p.ln() } else { f64::NEG_INFINITY };
            Ok(Some((0.0, lp)))
        }
    }
}

/// Full Gaussian AAFBF analysis matching `BFpack::BF.default` (`Savage.Dickey.Gaussian`),
/// `BF.glm` (non-Gaussian families), and `BF.polr`.
// @method: bfpack-gaussian-bf
#[allow(clippy::too_many_arguments)]
pub fn gaussian_bf(
    est: &[f64],
    sigma_post: &DMatrix<f64>,
    n: f64,
    prior_sigma: Option<&DMatrix<f64>>,
    prior_mean: Option<&[f64]>,
    param_names: Option<&[String]>,
    hypotheses: Option<&[HypothesisSpec]>,
    complement: bool,
    prior_hyp_explo: Option<[f64; 3]>,
    prior_hyp_conf: Option<&[f64]>,
    cov_prob: f64,
    log_bf: bool,
    n_samples: usize,
    seed: u64,
) -> Result<GaussianBfResult> {
    let k = est.len();
    if k == 0 {
        return Err(BfError::InvalidInput("est must be non-empty".into()));
    }
    if sigma_post.nrows() != k || sigma_post.ncols() != k {
        return Err(BfError::InvalidInput(
            "sigma_post dimensions must match length of est".into(),
        ));
    }
    if !n.is_finite() || n <= 0.0 {
        return Err(BfError::InvalidInput("n must be positive and finite".into()));
    }
    if !(cov_prob > 0.0 && cov_prob < 1.0) {
        return Err(BfError::InvalidInput(
            "cov_prob must lie strictly between 0 and 1".into(),
        ));
    }
    if est.iter().any(|v| !v.is_finite()) || sigma_post.iter().any(|v| !v.is_finite()) {
        return Err(BfError::InvalidInput(
            "est and sigma_post must contain only finite values".into(),
        ));
    }
    // Validate SPD of posterior covariance
    let _ = cholesky_spd(sigma_post)?;

    let cov_prior: DMatrix<f64> = match prior_sigma {
        Some(ps) => {
            if ps.nrows() != k || ps.ncols() != k {
                return Err(BfError::InvalidInput(
                    "prior_sigma dimensions must match length of est".into(),
                ));
            }
            let _ = cholesky_spd(ps)?;
            ps.clone()
        }
        None => sigma_post * n,
    };

    let mean_post = DVector::from_column_slice(est);
    let mean_prior_explo = match prior_mean {
        Some(pm) => {
            if pm.len() != k || pm.iter().any(|v| !v.is_finite()) {
                return Err(BfError::InvalidInput(
                    "prior_mean must have length equal to est and be finite".into(),
                ));
            }
            DVector::from_column_slice(pm)
        }
        None => DVector::zeros(k),
    };

    let names: Vec<String> = match param_names {
        Some(pn) if pn.len() == k => pn.to_vec(),
        _ => (0..k).map(|i| format!("theta{}", i + 1)).collect(),
    };

    let prior_explo = normalize_prior_explo_3(prior_hyp_explo)?;
    let alpha_half = 0.5 * (1.0 - cov_prob);
    let z_crit = norm_ppf(1.0 - alpha_half, 0.0, 1.0);

    // Exploratory tests (=0, <0, >0) and posterior estimates
    let mut exploratory = Vec::with_capacity(k);
    let mut estimates = Vec::with_capacity(k);

    for i in 0..k {
        let sd_n = sigma_post[(i, i)].max(1e-30).sqrt();
        let sd_0 = cov_prior[(i, i)].max(1e-30).sqrt();
        let mu_n = mean_post[i];
        let mu_0 = mean_prior_explo[i];

        let rf = [
            log_dnorm(0.0, mu_n, sd_n),
            bf_log_ndtr(-mu_n / sd_n),
            bf_log_ndtr(mu_n / sd_n),
        ];
        let rc = [
            log_dnorm(0.0, mu_0, sd_0),
            bf_log_ndtr(-mu_0 / sd_0),
            bf_log_ndtr(mu_0 / sd_0),
        ];
        let lbf = [rf[0] - rc[0], rf[1] - rc[1], rf[2] - rc[2]];
        let lun = [
            if prior_explo[0] > 0.0 { lbf[0] + prior_explo[0].ln() } else { f64::NEG_INFINITY },
            if prior_explo[1] > 0.0 { lbf[1] + prior_explo[1].ln() } else { f64::NEG_INFINITY },
            if prior_explo[2] > 0.0 { lbf[2] + prior_explo[2].ln() } else { f64::NEG_INFINITY },
        ];
        let lse = logsumexp(&lun);
        let php = [
            (lun[0] - lse).exp(),
            (lun[1] - lse).exp(),
            (lun[2] - lse).exp(),
        ];
        let bf_out = if log_bf {
            lbf
        } else {
            [lbf[0].exp(), lbf[1].exp(), lbf[2].exp()]
        };
        exploratory.push(ExploratoryRow {
            name: names[i].clone(),
            bf_tu: bf_out,
            php,
        });

        estimates.push(ParamEstimate {
            name: names[i].clone(),
            mean: mu_n,
            median: mu_n,
            ci_lower: mu_n - z_crit * sd_n,
            ci_upper: mu_n + z_crit * sd_n,
            prob_gt_0: bf_log_ndtr(mu_n / sd_n).exp(),
        });
    }

    // Confirmatory tests
    let mut common_boundary_used = false;
    let confirmatory = if let Some(hyps) = hypotheses {
        if hyps.is_empty() {
            None
        } else {
            for h in hyps {
                h.validate(k)?;
            }
            let mean_prior_conf = match prior_mean {
                Some(pm) => DVector::from_column_slice(pm),
                None => {
                    let bnd = compute_common_boundary(hyps, k);
                    common_boundary_used = bnd.has_common_boundary;
                    bnd.prior_mean
                }
            };

            let mut log_relcomp = Vec::with_capacity(hyps.len() + 1);
            let mut log_relfit = Vec::with_capacity(hyps.len() + 1);
            let mut labels: Vec<String> = hyps.iter().map(|h| h.label.clone()).collect();

            for (idx, h) in hyps.iter().enumerate() {
                let s_c = seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95));
                let s_f = seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                log_relcomp.push(gaussian_measures(&mean_prior_conf, &cov_prior, h, n_samples, s_c)?);
                log_relfit.push(gaussian_measures(&mean_post, sigma_post, h, n_samples, s_f)?);
            }

            let mut active_complement = false;
            if complement {
                let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA076_1D64_78BD_642F);
                let topo = classify_complement(hyps, k, &mut rng);
                let comp_c = gaussian_complement_measure(
                    &mean_prior_conf,
                    &cov_prior,
                    hyps,
                    &log_relcomp,
                    topo,
                    n_samples,
                    seed ^ 0x1111_2222,
                )?;
                let comp_f = gaussian_complement_measure(
                    &mean_post,
                    sigma_post,
                    hyps,
                    &log_relfit,
                    topo,
                    n_samples,
                    seed ^ 0x3333_4444,
                )?;
                if let (Some(cc), Some(cf)) = (comp_c, comp_f) {
                    log_relcomp.push(cc);
                    log_relfit.push(cf);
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

    Ok(GaussianBfResult {
        exploratory,
        prior_hyp_explo: prior_explo,
        estimates,
        confirmatory,
        common_boundary_used,
        log_bf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_1d_exact_savage_dickey() {
        // 1D: theta_hat = 1.5, sigma_post = 0.25 (sd = 0.5), n = 100 => sigma_prior = 25 (sd = 5.0)
        // Exact BF(=0 vs u) = dnorm(0; 1.5, 0.5) / dnorm(0; 0, 5.0) = (5.0 / 0.5) * exp(-0.5 * (1.5/0.5)^2)
        //                   = 10 * exp(-4.5)
        let sigma_post = DMatrix::from_element(1, 1, 0.25);
        let h_eq = HypothesisSpec {
            label: "theta = 0".into(),
            r_eq: vec![vec![1.0]],
            b_eq: vec![0.0],
            r_ineq: vec![],
            b_ineq: vec![],
        };
        let h_gt = HypothesisSpec {
            label: "theta > 0".into(),
            r_eq: vec![],
            b_eq: vec![],
            r_ineq: vec![vec![1.0]],
            b_ineq: vec![0.0],
        };
        let res = gaussian_bf(
            &[1.5],
            &sigma_post,
            100.0,
            None,
            None,
            None,
            Some(&[h_eq, h_gt]),
            true,
            None,
            None,
            0.95,
            false,
            50_000,
            42,
        )
        .unwrap();

        let exact_bf0u = 10.0 * (-4.5_f64).exp();
        assert!((res.exploratory[0].bf_tu[0] - exact_bf0u).abs() < 1e-13);
        let conf = res.confirmatory.unwrap();
        assert!(conf.active_complement);
        assert_eq!(conf.hypotheses.len(), 3);
        assert!((conf.bf_tu_confirmatory[0] - exact_bf0u).abs() < 1e-13);
        // BF(>0 vs u) = Phi(3) / 0.5
        let exact_bf_gt = bf_log_ndtr(3.0).exp() / 0.5;
        assert!((conf.bf_tu_confirmatory[1] - exact_bf_gt).abs() < 1e-13);
        // Complement is theta < 0: BF = Phi(-3) / 0.5
        let exact_bf_lt = bf_log_ndtr(-3.0).exp() / 0.5;
        assert!((conf.bf_tu_confirmatory[2] - exact_bf_lt).abs() < 1e-13);
        // PHPs sum to 1
        let sum_php: f64 = conf.php_confirmatory.iter().sum();
        assert!((sum_php - 1.0).abs() < 1e-14);
    }

    #[test]
    fn gaussian_mixed_eq_and_ineq() {
        // 3D: theta_hat = [1.0, 1.0, 0.0], cov = I_3, prior_cov = 10 * I_3
        // H1: theta1 = theta2 & theta1 > theta3
        let sigma_post = DMatrix::identity(3, 3);
        let h1 = HypothesisSpec {
            label: "H1".into(),
            r_eq: vec![vec![1.0, -1.0, 0.0]],
            b_eq: vec![0.0],
            r_ineq: vec![vec![1.0, 0.0, -1.0]],
            b_ineq: vec![0.0],
        };
        let res = gaussian_bf(
            &[1.0, 1.0, 0.0],
            &sigma_post,
            10.0,
            None,
            None,
            None,
            Some(&[h1]),
            true,
            None,
            None,
            0.95,
            false,
            20_000,
            42,
        )
        .unwrap();
        let conf = res.confirmatory.unwrap();
        // Given theta1 - theta2 = 0, (theta1 + theta2)/2 ~ N(1, 0.5) indep of theta3 ~ N(0, 1)
        // So theta1 - theta3 | (theta1 = theta2) ~ N(1, 1.5), fit> = Phi(1 / sqrt(1.5)), comp> = 0.5
        // fit= = dnorm(0; 0, sqrt(2)), comp= = dnorm(0; 0, sqrt(20)) => bf_eq = sqrt(10)
        let exact_bf_eq = 10.0_f64.sqrt();
        let exact_bf_ineq = bf_log_ndtr(1.0 / 1.5_f64.sqrt()).exp() / 0.5;
        assert!((conf.bf_table_confirmatory[0].bf_eq - exact_bf_eq).abs() < 1e-12);
        assert!((conf.bf_table_confirmatory[0].bf_ineq - exact_bf_ineq).abs() < 1e-12);
        assert!((conf.bf_tu_confirmatory[0] - exact_bf_eq * exact_bf_ineq).abs() < 1e-12);
    }
}
