//! Univariate (`P = 1`) and Multivariate (`P >= 2`) Normal Linear Model FBF & AFBF Engine
//! (`BF.lm`, `BF.mvt_test`, `Student_measures`, `MatrixStudent_measures`).
//!
//! Implements O'Hagan's (1995) Fractional Bayes Factor (`FBF`) and Mulder's (2014) /
//! Mulder & Gu's (2022) Adjusted Fractional Bayes Factor (`AFBF`) with automatic
//! multi-group minimal training sample fractions `b_j = (P + K) / (J * N_j)`.

use nalgebra::{DMatrix, DVector};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{ChiSquared, Distribution, StandardNormal};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bfpack::constraints::{
    classify_complement, compute_common_boundary, ineq_1d_interval, merge_1d_intervals,
    null_space_basis, reduce_equalities, satisfies_inequalities, ComplementTopology,
    HypothesisSpec, ReducedEquality,
};
use crate::bfpack::gaussian::{
    build_confirmatory_result, normalize_prior_explo_3, ConfirmatoryResult, ExploratoryRow,
    ParamEstimate,
};
use crate::bfpack::orthant::{
    cholesky_spd, log_dmvnorm, log_dmvt, log_t_cdf, log_t_interval_prob, log_t_sf,
    mvn_linear_ineq_prob, mvt_linear_ineq_prob,
};
use crate::error::{BfError, Result};
use crate::math::special::{log1mexp, log_dt_scaled, logsumexp, t_ppf};
use crate::reliability::sample_inv_wishart_from_chol;

/// Fractional Bayes factor flavor: unadjusted (`FBF`, O'Hagan 1995) or
/// boundary-adjusted (`AFBF`, Mulder 2014).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BfType {
    Fbf,
    Afbf,
}

impl BfType {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_uppercase().as_str() {
            "FBF" => Ok(Self::Fbf),
            "AFBF" => Ok(Self::Afbf),
            other => Err(BfError::InvalidInput(format!(
                "Invalid bf_type '{other}'. Expected 'FBF' or 'AFBF'."
            ))),
        }
    }
}

/// Complete linear-model FBF/AFBF result (`BF.lm`, `BF.mvt_test`, ANOVA/ANCOVA, regression).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LmBfResult {
    pub bf_type: BfType,
    pub n_obs: usize,
    pub n_predictors: usize,
    pub n_outcomes: usize,
    pub n_groups: usize,
    pub group_fractions: Vec<f64>,
    pub df_prior: f64,
    pub df_post: f64,
    pub exploratory: Vec<ExploratoryRow>,
    pub prior_hyp_explo: [f64; 3],
    pub estimates: Vec<ParamEstimate>,
    pub confirmatory: Option<ConfirmatoryResult>,
    pub log_bf: bool,
}

/// Kronecker product `A (x) B` matching R `kronecker(A, B)`:
/// block `(i, j)` of size `B.nrows() x B.ncols()` equals `A[(i, j)] * B`.
pub fn kronecker(a: &DMatrix<f64>, b: &DMatrix<f64>) -> DMatrix<f64> {
    let (ar, ac) = a.shape();
    let (br, bc) = b.shape();
    let mut out = DMatrix::zeros(ar * br, ac * bc);
    for i in 0..ar {
        for j in 0..ac {
            let aij = a[(i, j)];
            if aij != 0.0 {
                for r in 0..br {
                    for c in 0..bc {
                        out[(i * br + r, j * bc + c)] = aij * b[(r, c)];
                    }
                }
            }
        }
    }
    out
}

/// Evaluate exact Multivariate Student-t relative measure `(ln density_eq, ln prob_ineq_given_eq)`
/// for `theta ~ t_K(loc, scale, df)` under `R_e * theta = b_e` and `R_i * theta > b_i`.
///
/// Uses the exact multivariate Student-t conditional distribution on the affine subspace
/// `R_e * theta = b_e`:
/// - `loc_{theta|e} = loc + scale * R_e^T * S_ee^{-1} * (b_e - R_e * loc)`
/// - `scale_{theta|e} = ((df + d_e^2) / (df + q_e)) * (scale - scale * R_e^T * S_ee^{-1} * R_e * scale)`
/// - `df_{theta|e} = df + q_e`.
// @method: bfpack-student-measures
pub fn student_measures(
    loc: &DVector<f64>,
    scale: &DMatrix<f64>,
    df: f64,
    hyp: &HypothesisSpec,
    n_samples: usize,
    seed: u64,
) -> Result<(f64, f64)> {
    let k = loc.len();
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
        let prob = mvt_linear_ineq_prob(loc, scale, df, &r_ineq_raw, &b_ineq_raw, n_samples, seed)?;
        return Ok((0.0, prob.log_prob));
    }

    // Marginal of R_e * theta ~ t_{q_e}(loc_e, S_ee, df)
    let loc_e = &r_eq * loc;
    let scale_re_t = scale * r_eq.transpose();
    let s_ee = &r_eq * &scale_re_t;
    let log_rel_e = log_dmvt(&b_eq, &loc_e, &s_ee, df)?;

    if q_i == 0 {
        return Ok((log_rel_e, 0.0));
    }

    // Conditional Student-t on R_e * theta = b_e
    let l_ee = cholesky_spd(&s_ee)?;
    let diff_e = &b_eq - &loc_e;
    let z_e = l_ee
        .solve_lower_triangular(&diff_e)
        .ok_or_else(|| BfError::Numerical("Triangular solve failed in student_measures".into()))?;
    let quad_e = z_e.norm_squared();
    let sol_diff = l_ee
        .transpose()
        .solve_upper_triangular(&z_e)
        .ok_or_else(|| BfError::Numerical("Upper solve failed in student_measures".into()))?;
    let loc_cond = loc + &scale_re_t * sol_diff;

    let rhs_w = scale_re_t.transpose();
    let w_mat = l_ee
        .solve_lower_triangular(&rhs_w)
        .ok_or_else(|| BfError::Numerical("L_ee solve failed in student_measures".into()))?;
    let df_cond = df + (q_e as f64);
    let inflation = (df + quad_e) / df_cond;
    let scale_cond = (scale - w_mat.transpose() * w_mat) * inflation;

    let null_basis = null_space_basis(&r_eq);
    let d_null = null_basis.ncols();
    if d_null == 0 {
        let vals = &r_ineq_raw * &loc_cond;
        let ok = (0..q_i).all(|i| vals[i] > b_ineq_raw[i]);
        return Ok((log_rel_e, if ok { 0.0 } else { f64::NEG_INFINITY }));
    }

    let r_psi_all = &r_ineq_raw * &null_basis;
    let b_psi_all = &b_ineq_raw - &r_ineq_raw * &loc_cond;
    let mut keep_rows = Vec::new();
    for i in 0..q_i {
        let row_norm: f64 = (0..d_null)
            .map(|j| r_psi_all[(i, j)].powi(2))
            .sum::<f64>()
            .sqrt();
        if row_norm <= 1e-12 {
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

    let scale_psi = null_basis.transpose() * &scale_cond * &null_basis;
    let zero_psi = DVector::zeros(d_null);
    let prob = mvt_linear_ineq_prob(&zero_psi, &scale_psi, df_cond, &r_psi, &b_psi, n_samples, seed)?;
    Ok((log_rel_e, prob.log_prob))
}

/// Evaluate exact complement log-measure under Multivariate Student-t `t_K(loc, scale, df)`.
pub fn student_complement_measure(
    loc: &DVector<f64>,
    scale: &DMatrix<f64>,
    df: f64,
    hyps: &[HypothesisSpec],
    log_measures: &[(f64, f64)],
    topo: ComplementTopology,
    n_samples: usize,
    seed: u64,
) -> Result<Option<(f64, f64)>> {
    let k = loc.len();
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
                let intervals: Vec<(f64, f64)> =
                    pure_hyps.iter().map(|h| ineq_1d_interval(h)).collect();
                let merged = merge_1d_intervals(intervals);
                let s = scale[(0, 0)].max(1e-30).sqrt();
                let mut union_log_parts = Vec::with_capacity(merged.len());
                for (lb, ub) in merged {
                    let a = if lb.is_finite() {
                        (lb - loc[0]) / s
                    } else {
                        f64::NEG_INFINITY
                    };
                    let b = if ub.is_finite() {
                        (ub - loc[0]) / s
                    } else {
                        f64::INFINITY
                    };
                    union_log_parts.push(log_t_interval_prob(a, b, df));
                }
                let log_union = logsumexp(&union_log_parts);
                return if log_union >= -1e-14 {
                    Ok(None)
                } else {
                    Ok(Some((0.0, log1mexp(-log_union))))
                };
            }

            let l = cholesky_spd(scale)?;
            let chi_dist = ChiSquared::new(df)
                .map_err(|_| BfError::InvalidInput("Invalid df in Student complement".into()))?;
            let n_draws = n_samples.max(100_000);
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut z = DVector::zeros(k);
            let mut x_slice = vec![0.0_f64; k];
            let mut outside = 0usize;
            for _ in 0..n_draws {
                let rad = (chi_dist.sample(&mut rng) / df).max(1e-30).sqrt();
                for j in 0..k {
                    z[j] = StandardNormal.sample(&mut rng);
                }
                let draw = loc + (&l * &z) / rad;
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

/// Evaluate Matrix-Student-t relative measure `(ln density_eq, ln prob_ineq_given_eq)` for
/// `B ~ MatrixT(Mean, S, (X^T X)^{-1}, df)` (i.e. `Sigma ~ IW(df + P - 1, S)` and
/// `vec(B) | Sigma ~ N_{KP}(vec(Mean), Sigma (x) (X^T X)^{-1})`).
///
/// Automatically detects single-row (same predictor across `P` outcomes, e.g. `mvt_test`)
/// and single-column (same outcome across `K` predictors) hypotheses and dispatches them
/// to exact analytic `student_measures`. For genuinely cross-row & cross-column hypotheses,
/// uses parallel Bartlett Inverse-Wishart importance-weighted Rao–Blackwellization in log-space.
// @method: bfpack-matrix-student-measures
#[allow(clippy::too_many_arguments)]
pub fn matrix_student_measures(
    mean_mat: &DMatrix<f64>,
    s_mat: &DMatrix<f64>,
    txx_inv: &DMatrix<f64>,
    df: f64,
    hyp: &HypothesisSpec,
    mc_draws: usize,
    seed: u64,
) -> Result<(f64, f64)> {
    let k = mean_mat.nrows();
    let p = mean_mat.ncols();
    let kp = k * p;

    // Check which rows (predictors 0..k) and columns (outcomes 0..p) are active
    let mut row_active = vec![false; k];
    let mut col_active = vec![false; p];
    for row in hyp.r_eq.iter().chain(hyp.r_ineq.iter()) {
        for col_p in 0..p {
            for row_k in 0..k {
                if row[col_p * k + row_k].abs() > 1e-13 {
                    row_active[row_k] = true;
                    col_active[col_p] = true;
                }
            }
        }
    }
    let active_rows: Vec<usize> = (0..k).filter(|&i| row_active[i]).collect();
    let active_cols: Vec<usize> = (0..p).filter(|&j| col_active[j]).collect();

    // Fast exact analytic path 1: single predictor row across P outcomes (e.g. mvt_test!)
    if active_rows.len() == 1 {
        let k1 = active_rows[0];
        let loc_sub = DVector::from_fn(p, |j, _| mean_mat[(k1, j)]);
        let scale_sub = s_mat * (txx_inv[(k1, k1)] / df);
        let project = |rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
            rows.iter()
                .map(|r| (0..p).map(|j| r[j * k + k1]).collect())
                .collect()
        };
        let sub_hyp = HypothesisSpec {
            label: hyp.label.clone(),
            r_eq: project(&hyp.r_eq),
            b_eq: hyp.b_eq.clone(),
            r_ineq: project(&hyp.r_ineq),
            b_ineq: hyp.b_ineq.clone(),
        };
        return student_measures(&loc_sub, &scale_sub, df, &sub_hyp, mc_draws.max(40_000), seed);
    }

    // Fast exact analytic path 2: single outcome column across K predictors
    if active_cols.len() == 1 {
        let p1 = active_cols[0];
        let loc_sub = DVector::from_fn(k, |i, _| mean_mat[(i, p1)]);
        let scale_sub = txx_inv * (s_mat[(p1, p1)] / df);
        let project = |rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
            rows.iter()
                .map(|r| (0..k).map(|i| r[p1 * k + i]).collect())
                .collect()
        };
        let sub_hyp = HypothesisSpec {
            label: hyp.label.clone(),
            r_eq: project(&hyp.r_eq),
            b_eq: hyp.b_eq.clone(),
            r_ineq: project(&hyp.r_ineq),
            b_ineq: hyp.b_ineq.clone(),
        };
        return student_measures(&loc_sub, &scale_sub, df, &sub_hyp, mc_draws.max(40_000), seed);
    }

    // General cross-row & cross-column Matrix-Student-t: parallel Bartlett IW Rao–Blackwellization
    let (r_eq_raw, b_eq_raw) = hyp.eq_matrix(kp);
    let (r_ineq_raw, b_ineq_raw) = hyp.ineq_matrix(kp);
    let (r_eq, b_eq) = match reduce_equalities(&r_eq_raw, &b_eq_raw) {
        ReducedEquality::Inconsistent => return Ok((f64::NEG_INFINITY, 0.0)),
        ReducedEquality::Consistent(r, b) => (r, b),
    };
    let q_e = r_eq.nrows();
    let q_i = r_ineq_raw.nrows();
    if q_e == 0 && q_i == 0 {
        return Ok((0.0, 0.0));
    }

    let mean_vec = DVector::from_fn(kp, |idx, _| mean_mat[(idx % k, idx / k)]);
    let iw_df = df + (p as f64) - 1.0;
    let l_s = cholesky_spd(s_mat)?;
    let n_draws = if q_i == 0 {
        mc_draws.clamp(2_000, 10_000)
    } else {
        mc_draws.clamp(500, 2_000)
    };
    let inner_samples = if q_i <= 2 { 1 } else { 2_048 };
    let null_basis = if q_e > 0 && q_i > 0 {
        Some(null_space_basis(&r_eq))
    } else {
        None
    };

    let pairs: Vec<(f64, f64)> = (0..n_draws)
        .into_par_iter()
        .map(|s| {
            let mut rng = ChaCha8Rng::seed_from_u64(
                seed.wrapping_add((s as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let sigma_draw = match sample_inv_wishart_from_chol(iw_df, &l_s, &mut rng) {
                Ok(s) => s,
                Err(_) => return (f64::NEG_INFINITY, f64::NEG_INFINITY),
            };
            let cov_b = kronecker(&sigma_draw, txx_inv);

            if q_e > 0 && q_i == 0 {
                let mu_e = &r_eq * &mean_vec;
                let s_ee = &r_eq * &cov_b * r_eq.transpose();
                let le = log_dmvnorm(&b_eq, &mu_e, &s_ee).unwrap_or(f64::NEG_INFINITY);
                (le, 0.0)
            } else if q_e == 0 {
                let lp = mvn_linear_ineq_prob(
                    &mean_vec,
                    &cov_b,
                    &r_ineq_raw,
                    &b_ineq_raw,
                    inner_samples,
                    seed ^ (s as u64),
                )
                .map(|r| r.log_prob)
                .unwrap_or(f64::NEG_INFINITY);
                (0.0, lp)
            } else {
                // Both equalities and inequalities: compute exact conditional MVN given Sigma^(s)
                let mu_e = &r_eq * &mean_vec;
                let cov_re_t = &cov_b * r_eq.transpose();
                let s_ee = &r_eq * &cov_re_t;
                let le = match log_dmvnorm(&b_eq, &mu_e, &s_ee) {
                    Ok(v) => v,
                    Err(_) => return (f64::NEG_INFINITY, f64::NEG_INFINITY),
                };
                let l_ee = match cholesky_spd(&s_ee) {
                    Ok(l) => l,
                    Err(_) => return (le, f64::NEG_INFINITY),
                };
                let diff_e = &b_eq - &mu_e;
                let sol = match l_ee
                    .solve_lower_triangular(&diff_e)
                    .and_then(|v| l_ee.transpose().solve_upper_triangular(&v))
                {
                    Some(v) => v,
                    None => return (le, f64::NEG_INFINITY),
                };
                let mu_cond = &mean_vec + &cov_re_t * sol;
                let w_mat = match l_ee.solve_lower_triangular(&cov_re_t.transpose()) {
                    Some(w) => w,
                    None => return (le, f64::NEG_INFINITY),
                };
                let sigma_cond = &cov_b - w_mat.transpose() * w_mat;
                let nb = null_basis.as_ref().unwrap();
                let d_null = nb.ncols();
                if d_null == 0 {
                    let vals = &r_ineq_raw * &mu_cond;
                    let ok = (0..q_i).all(|i| vals[i] > b_ineq_raw[i]);
                    return (le, if ok { 0.0 } else { f64::NEG_INFINITY });
                }
                let r_psi = &r_ineq_raw * nb;
                let b_psi = &b_ineq_raw - &r_ineq_raw * &mu_cond;
                let sigma_psi = nb.transpose() * &sigma_cond * nb;
                let zero_psi = DVector::zeros(d_null);
                let lp = mvn_linear_ineq_prob(
                    &zero_psi,
                    &sigma_psi,
                    &r_psi,
                    &b_psi,
                    inner_samples,
                    seed ^ (s as u64),
                )
                .map(|r| r.log_prob)
                .unwrap_or(f64::NEG_INFINITY);
                (le, lp)
            }
        })
        .collect();

    let ln_n = (n_draws as f64).ln();
    if q_e > 0 && q_i == 0 {
        let log_es: Vec<f64> = pairs.iter().map(|&(le, _)| le).collect();
        Ok((logsumexp(&log_es) - ln_n, 0.0))
    } else if q_e == 0 {
        let log_ps: Vec<f64> = pairs.iter().map(|&(_, lp)| lp).collect();
        Ok((0.0, logsumexp(&log_ps) - ln_n))
    } else {
        // Exact Bayes-rule importance-weighted conditional probability:
        // p(R_i B > r_i | R_e B = r_e) = E[p(R_e B = r_e | Sigma) * P(R_i B > r_i | R_e B = r_e, Sigma)] / E[p(R_e B = r_e | Sigma)]
        let log_es: Vec<f64> = pairs.iter().map(|&(le, _)| le).collect();
        let log_joint: Vec<f64> = pairs.iter().map(|&(le, lp)| le + lp).collect();
        let lse_e = logsumexp(&log_es);
        let lse_joint = logsumexp(&log_joint);
        let log_rel_e = lse_e - ln_n;
        let log_rel_o = if lse_e.is_finite() && lse_joint.is_finite() {
            (lse_joint - lse_e).min(0.0)
        } else {
            f64::NEG_INFINITY
        };
        Ok((log_rel_e, log_rel_o))
    }
}

/// Complement measure for Matrix-Student-t `B ~ MatrixT(Mean, S, (X^T X)^{-1}, df)`.
#[allow(clippy::too_many_arguments)]
fn matrix_student_complement_measure(
    mean_mat: &DMatrix<f64>,
    s_mat: &DMatrix<f64>,
    txx_inv: &DMatrix<f64>,
    df: f64,
    hyps: &[HypothesisSpec],
    log_measures: &[(f64, f64)],
    topo: ComplementTopology,
    mc_draws: usize,
    seed: u64,
) -> Result<Option<(f64, f64)>> {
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
            let k = mean_mat.nrows();
            let p = mean_mat.ncols();
            let kp = k * p;
            let pure_hyps: Vec<&HypothesisSpec> =
                hyps.iter().filter(|h| h.is_pure_inequality()).collect();
            let l_s = cholesky_spd(s_mat)?;
            let l_txxi = cholesky_spd(txx_inv)?;
            let iw_df = df + (p as f64) - 1.0;
            let n_draws = mc_draws.clamp(10_000, 50_000);
            let outside: usize = (0..n_draws)
                .into_par_iter()
                .map(|s| {
                    let mut rng = ChaCha8Rng::seed_from_u64(
                        seed.wrapping_add((s as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
                    );
                    let sigma = match sample_inv_wishart_from_chol(iw_df, &l_s, &mut rng) {
                        Ok(s) => s,
                        Err(_) => return 0usize,
                    };
                    let l_sig = match cholesky_spd(&sigma) {
                        Ok(l) => l,
                        Err(_) => return 0usize,
                    };
                    // Matrix-normal draw: B = Mean + L_txxi * Z * L_sig^T
                    let mut z = DMatrix::zeros(k, p);
                    for i in 0..k {
                        for j in 0..p {
                            z[(i, j)] = StandardNormal.sample(&mut rng);
                        }
                    }
                    let b_draw = mean_mat + &l_txxi * z * l_sig.transpose();
                    let mut vec_b = vec![0.0_f64; kp];
                    for col_p in 0..p {
                        for row_k in 0..k {
                            vec_b[col_p * k + row_k] = b_draw[(row_k, col_p)];
                        }
                    }
                    usize::from(!pure_hyps.iter().any(|h| satisfies_inequalities(h, &vec_b)))
                })
                .sum();
            let prob = (outside as f64) / (n_draws as f64);
            let lp = if prob > 0.0 {
                prob.ln()
            } else {
                f64::NEG_INFINITY
            };
            Ok(Some((0.0, lp)))
        }
    }
}

/// Complete Univariate (`P = 1`) and Multivariate (`P >= 2`) Linear Model FBF/AFBF (`BF.lm`).
///
/// - `x_mat`: `N x K` design matrix.
/// - `y_mat`: `N x P` response matrix (`P >= 1`).
/// - `param_names`: length `K * P` in column-major order (predictor `k` on outcome `p` at `p * K + k`).
/// - `group_ids`: optional length-`N` vector of group indices `0..J` (for multi-population
///   minimal training sample fractions `b_j = (P + K) / (J * N_j)` as in `BFpack::BF.lm` for
///   ANOVA/ANCOVA/t-tests). If `None`, all observations belong to one group (`J = 1`).
// @method: bfpack-lm-bf
#[allow(clippy::too_many_arguments)]
pub fn lm_bf(
    x_mat: &DMatrix<f64>,
    y_mat: &DMatrix<f64>,
    param_names: &[String],
    bf_type: BfType,
    hypotheses: Option<&[HypothesisSpec]>,
    complement: bool,
    prior_hyp_explo: Option<[f64; 3]>,
    prior_hyp_conf: Option<&[f64]>,
    cov_prob: f64,
    group_ids: Option<&[usize]>,
    iter: usize,
    log_bf: bool,
    seed: u64,
) -> Result<LmBfResult> {
    let (n, k) = x_mat.shape();
    let (ny, p) = y_mat.shape();
    if n == 0 || k == 0 || p == 0 {
        return Err(BfError::InvalidInput(
            "x_mat and y_mat must be non-empty".into(),
        ));
    }
    if ny != n {
        return Err(BfError::InvalidInput(format!(
            "x_mat rows ({n}) != y_mat rows ({ny})"
        )));
    }
    let kp = k * p;
    if param_names.len() != kp {
        return Err(BfError::InvalidInput(format!(
            "param_names length ({}) != K * P ({kp})",
            param_names.len()
        )));
    }
    if !(cov_prob > 0.0 && cov_prob < 1.0) {
        return Err(BfError::InvalidInput(
            "cov_prob must lie strictly between 0 and 1".into(),
        ));
    }
    if x_mat.iter().any(|v| !v.is_finite()) || y_mat.iter().any(|v| !v.is_finite()) {
        return Err(BfError::InvalidInput(
            "x_mat and y_mat must contain only finite values".into(),
        ));
    }
    if n <= k + p - 1 {
        return Err(BfError::InsufficientData(format!(
            "Need N > K + P - 1 (got N={n}, K={k}, P={p})"
        )));
    }

    // Group partitioning & minimal training sample fractions b_j = (P + K) / (J * N_j)
    let (j_groups, dvec, nj): (usize, Vec<usize>, Vec<usize>) = match group_ids {
        None => (1, vec![0; n], vec![n]),
        Some(gids) => {
            if gids.len() != n {
                return Err(BfError::InvalidInput(format!(
                    "group_ids length ({}) != N ({n})",
                    gids.len()
                )));
            }
            // Remap arbitrary group IDs to contiguous 0..J in first-appearance order
            let mut uniq = Vec::new();
            let mut mapped = Vec::with_capacity(n);
            for &g in gids {
                if let Some(pos) = uniq.iter().position(|&u| u == g) {
                    mapped.push(pos);
                } else {
                    mapped.push(uniq.len());
                    uniq.push(g);
                }
            }
            let j = uniq.len();
            if j == n {
                return Err(BfError::InsufficientData(
                    "Not enough observations per group (J == N)".into(),
                ));
            }
            let mut counts = vec![0usize; j];
            for &m in &mapped {
                counts[m] += 1;
            }
            (j, mapped, counts)
        }
    };

    let pk_f = (p + k) as f64;
    let mut bj: Vec<f64> = nj
        .iter()
        .map(|&cnt| (pk_f / (j_groups as f64)) / (cnt as f64))
        .collect();
    if bj.iter().any(|&b| b > 1.0) {
        let b_global = pk_f / (n as f64);
        if b_global > 1.0 {
            return Err(BfError::InsufficientData(
                "Not enough observations to compute a fractional Bayes factor (K + P > N)".into(),
            ));
        }
        for b in &mut bj {
            *b = b_global;
        }
    }

    // Compute exact full and fractional sufficient statistics
    let mut txx = DMatrix::zeros(k, k);
    let mut txy = DMatrix::zeros(k, p);
    let mut txx_b = DMatrix::zeros(k, k);
    let mut txy_b = DMatrix::zeros(k, p);

    for i in 0..n {
        let w = bj[dvec[i]];
        for c1 in 0..k {
            let x1 = x_mat[(i, c1)];
            for c2 in c1..k {
                let prod = x1 * x_mat[(i, c2)];
                txx[(c1, c2)] += prod;
                txx_b[(c1, c2)] += w * prod;
            }
            for o in 0..p {
                let prod = x1 * y_mat[(i, o)];
                txy[(c1, o)] += prod;
                txy_b[(c1, o)] += w * prod;
            }
        }
    }
    for c1 in 0..k {
        for c2 in 0..c1 {
            txx[(c1, c2)] = txx[(c2, c1)];
            txx_b[(c1, c2)] = txx_b[(c2, c1)];
        }
    }

    // Invert via Cholesky (verifies full column rank of X)
    let l_txx = cholesky_spd(&txx).map_err(|_| {
        BfError::Design("Design matrix X is rank-deficient (X^T X is not positive definite)".into())
    })?;
    let l_txx_inv = l_txx
        .try_inverse()
        .ok_or_else(|| BfError::Design("Failed to invert Cholesky factor of X^T X".into()))?;
    let txx_inv = l_txx_inv.transpose() * l_txx_inv;

    let l_txx_b = cholesky_spd(&txx_b).map_err(|_| {
        BfError::Design("Weighted design matrix X_b^T X_b is not positive definite".into())
    })?;
    let l_txx_b_inv = l_txx_b
        .try_inverse()
        .ok_or_else(|| BfError::Design("Failed to invert Cholesky factor of X_b^T X_b".into()))?;
    let txx_b_inv = l_txx_b_inv.transpose() * l_txx_b_inv;

    let beta_hat = &txx_inv * &txy;
    let beta_hat_b = &txx_b_inv * &txy_b;

    // Cancellation-free residual sum-of-squares matrices S and S_b
    let resid = y_mat - x_mat * &beta_hat;
    let s_mat = resid.transpose() * &resid;

    let resid_b = y_mat - x_mat * &beta_hat_b;
    let mut s_b_mat = DMatrix::zeros(p, p);
    for i in 0..n {
        let w = bj[dvec[i]];
        for o1 in 0..p {
            let r1 = resid_b[(i, o1)];
            for o2 in o1..p {
                s_b_mat[(o1, o2)] += w * r1 * resid_b[(i, o2)];
            }
        }
    }
    for o1 in 0..p {
        for o2 in 0..o1 {
            s_b_mat[(o1, o2)] = s_b_mat[(o2, o1)];
        }
    }

    // Verify S and S_b are strictly positive definite (non-zero residual variance)
    let _ = cholesky_spd(&s_mat).map_err(|_| {
        BfError::Numerical("Residual covariance matrix S is singular (zero residual variance)".into())
    })?;
    let _ = cholesky_spd(&s_b_mat).map_err(|_| {
        BfError::Numerical("Fractional residual covariance S_b is singular".into())
    })?;

    let df_prior = 1.0_f64;
    let df_post = (n - k - p + 1) as f64;

    let scale0_full = kronecker(&s_b_mat, &txx_b_inv);
    let scale_n_full = kronecker(&s_mat, &txx_inv) / df_post;

    let mean_n_vec = DVector::from_fn(kp, |idx, _| beta_hat[(idx % k, idx / k)]);
    let mean0_explo_vec = match bf_type {
        BfType::Afbf => DVector::zeros(kp),
        BfType::Fbf => DVector::from_fn(kp, |idx, _| beta_hat_b[(idx % k, idx / k)]),
    };

    let prior_explo = normalize_prior_explo_3(prior_hyp_explo)?;
    let alpha_half = 0.5 * (1.0 - cov_prob);
    let t_crit = t_ppf(1.0 - alpha_half, df_post);

    // Exploratory tests (=0, <0, >0) and posterior parameter estimates
    let mut exploratory = Vec::with_capacity(kp);
    let mut estimates = Vec::with_capacity(kp);

    for m in 0..kp {
        let mu_n = mean_n_vec[m];
        let s_n = scale_n_full[(m, m)].max(1e-30).sqrt();
        let mu_0 = mean0_explo_vec[m];
        let s_0 = scale0_full[(m, m)].max(1e-30).sqrt();

        let z_n = -mu_n / s_n;
        let z_0 = -mu_0 / s_0;

        let rf = [
            log_dt_scaled(0.0, mu_n, s_n, df_post),
            log_t_cdf(z_n, df_post),
            log_t_sf(z_n, df_post),
        ];
        let rc = [
            log_dt_scaled(0.0, mu_0, s_0, df_prior),
            log_t_cdf(z_0, df_prior),
            log_t_sf(z_0, df_prior),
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
            name: param_names[m].clone(),
            bf_tu: bf_out,
            php,
        });

        estimates.push(ParamEstimate {
            name: param_names[m].clone(),
            mean: mu_n,
            median: mu_n,
            ci_lower: mu_n - t_crit * s_n,
            ci_upper: mu_n + t_crit * s_n,
            prob_gt_0: log_t_sf(z_n, df_post).exp(),
        });
    }

    // Confirmatory tests
    let confirmatory = if let Some(hyps) = hypotheses {
        if hyps.is_empty() {
            None
        } else {
            for h in hyps {
                h.validate(kp)?;
            }
            let mean0_conf_vec = match bf_type {
                BfType::Afbf => {
                    let bnd = compute_common_boundary(hyps, kp);
                    if !bnd.has_common_boundary {
                        return Err(BfError::InvalidInput(
                            "No common boundary point for prior location. Conflicting constraints."
                                .into(),
                        ));
                    }
                    bnd.prior_mean
                }
                BfType::Fbf => DVector::from_fn(kp, |idx, _| beta_hat_b[(idx % k, idx / k)]),
            };

            let mut log_relcomp = Vec::with_capacity(hyps.len() + 1);
            let mut log_relfit = Vec::with_capacity(hyps.len() + 1);
            let mut labels: Vec<String> = hyps.iter().map(|h| h.label.clone()).collect();
            let mut active_complement = false;

            if p == 1 {
                let n_samples = iter.clamp(10_000, 100_000);
                for (idx, h) in hyps.iter().enumerate() {
                    let s_c = seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95));
                    let s_f = seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    log_relcomp.push(student_measures(
                        &mean0_conf_vec,
                        &scale0_full,
                        df_prior,
                        h,
                        n_samples,
                        s_c,
                    )?);
                    log_relfit.push(student_measures(
                        &mean_n_vec,
                        &scale_n_full,
                        df_post,
                        h,
                        n_samples,
                        s_f,
                    )?);
                }

                if complement {
                    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA076_1D64_78BD_642F);
                    let topo = classify_complement(hyps, kp, &mut rng);
                    let comp_c = student_complement_measure(
                        &mean0_conf_vec,
                        &scale0_full,
                        df_prior,
                        hyps,
                        &log_relcomp,
                        topo,
                        n_samples,
                        seed ^ 0x1111_2222,
                    )?;
                    let comp_f = student_complement_measure(
                        &mean_n_vec,
                        &scale_n_full,
                        df_post,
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
            } else {
                // Multivariate P >= 2
                let mut mean0_mat = DMatrix::zeros(k, p);
                for col_p in 0..p {
                    for row_k in 0..k {
                        mean0_mat[(row_k, col_p)] = mean0_conf_vec[col_p * k + row_k];
                    }
                }
                for (idx, h) in hyps.iter().enumerate() {
                    let s_c = seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95));
                    let s_f = seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    log_relcomp.push(matrix_student_measures(
                        &mean0_mat,
                        &s_b_mat,
                        &txx_b_inv,
                        df_prior,
                        h,
                        iter,
                        s_c,
                    )?);
                    log_relfit.push(matrix_student_measures(
                        &beta_hat,
                        &s_mat,
                        &txx_inv,
                        df_post,
                        h,
                        iter,
                        s_f,
                    )?);
                }
                if complement {
                    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA076_1D64_78BD_642F);
                    let topo = classify_complement(hyps, kp, &mut rng);
                    let comp_c = matrix_student_complement_measure(
                        &mean0_mat,
                        &s_b_mat,
                        &txx_b_inv,
                        df_prior,
                        hyps,
                        &log_relcomp,
                        topo,
                        iter,
                        seed ^ 0x1111_2222,
                    )?;
                    let comp_f = matrix_student_complement_measure(
                        &beta_hat,
                        &s_mat,
                        &txx_inv,
                        df_post,
                        hyps,
                        &log_relfit,
                        topo,
                        iter,
                        seed ^ 0x3333_4444,
                    )?;
                    if let (Some(cc), Some(cf)) = (comp_c, comp_f) {
                        log_relcomp.push(cc);
                        log_relfit.push(cf);
                        labels.push("complement".into());
                        active_complement = true;
                    }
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

    Ok(LmBfResult {
        bf_type,
        n_obs: n,
        n_predictors: k,
        n_outcomes: p,
        n_groups: j_groups,
        group_fractions: bj,
        df_prior,
        df_post,
        exploratory,
        prior_hyp_explo: prior_explo,
        estimates,
        confirmatory,
        log_bf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn univariate_lm_exact_student_t_fbf_and_afbf() {
        // Simple intercept-only linear model y ~ 1 with known mean=2.0, sd=1.5, n=20
        let n = 20usize;
        let mut y_vals = Vec::with_capacity(n);
        // Deterministic symmetric values with exact mean 2.0 and variance 2.25
        let base: Vec<f64> = (0..n).map(|i| (i as f64) - 9.5).collect();
        let ss0: f64 = base.iter().map(|v| v * v).sum();
        let scale = (2.25 * ((n - 1) as f64) / ss0).sqrt();
        for v in base {
            y_vals.push(2.0 + v * scale);
        }
        let x_mat = DMatrix::from_element(n, 1, 1.0);
        let y_mat = DMatrix::from_column_slice(n, 1, &y_vals);

        let h0 = HypothesisSpec {
            label: "mu = 0".into(),
            r_eq: vec![vec![1.0]],
            b_eq: vec![0.0],
            r_ineq: vec![],
            b_ineq: vec![],
        };
        let res_afbf = lm_bf(
            &x_mat,
            &y_mat,
            &["mu".into()],
            BfType::Afbf,
            Some(&[h0.clone()]),
            true,
            None,
            None,
            0.95,
            None,
            20_000,
            false,
            42,
        )
        .unwrap();

        // Exact analytic check:
        // dfN = 19, meanN = 2.0, ScaleN = 2.25 / 20
        // df0 = 1, mean0 = 0.0 (AFBF), Scale0 = (19/20) * 2.25
        let s_n = (2.25 / 20.0_f64).sqrt();
        let s_0 = (19.0 / 20.0 * 2.25_f64).sqrt();
        let exact_afbf =
            (log_dt_scaled(0.0, 2.0, s_n, 19.0) - log_dt_scaled(0.0, 0.0, s_0, 1.0)).exp();
        assert!((res_afbf.exploratory[0].bf_tu[0] - exact_afbf).abs() < 1e-13);
        assert!(
            (res_afbf.confirmatory.as_ref().unwrap().bf_tu_confirmatory[0] - exact_afbf).abs()
                < 1e-13
        );

        let res_fbf = lm_bf(
            &x_mat,
            &y_mat,
            &["mu".into()],
            BfType::Fbf,
            Some(&[h0]),
            true,
            None,
            None,
            0.95,
            None,
            20_000,
            false,
            42,
        )
        .unwrap();
        let exact_fbf =
            (log_dt_scaled(0.0, 2.0, s_n, 19.0) - log_dt_scaled(0.0, 2.0, s_0, 1.0)).exp();
        assert!((res_fbf.exploratory[0].bf_tu[0] - exact_fbf).abs() < 1e-13);
    }

    #[test]
    fn multivariate_mvt_test_single_row_analytic() {
        // 2-outcome multivariate one-sample t-test (K=1, P=2)
        let n = 15usize;
        let x_mat = DMatrix::from_element(n, 1, 1.0);
        let mut y_mat = DMatrix::zeros(n, 2);
        for i in 0..n {
            let t = (i as f64) - 7.0;
            y_mat[(i, 0)] = 1.2 + 0.3 * t;
            y_mat[(i, 1)] = 0.4 + 0.2 * t + if i % 2 == 0 { 0.5 } else { -0.5 };
        }
        let h_null = HypothesisSpec {
            label: "m1 = 0 & m2 = 0".into(),
            r_eq: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            b_eq: vec![0.0, 0.0],
            r_ineq: vec![],
            b_ineq: vec![],
        };
        let h_ord = HypothesisSpec {
            label: "m1 > m2 > 0".into(),
            r_eq: vec![],
            b_eq: vec![],
            r_ineq: vec![vec![1.0, -1.0], vec![0.0, 1.0]],
            b_ineq: vec![0.0, 0.0],
        };
        let res = lm_bf(
            &x_mat,
            &y_mat,
            &["m1".into(), "m2".into()],
            BfType::Afbf,
            Some(&[h_null, h_ord]),
            true,
            None,
            None,
            0.95,
            None,
            10_000,
            false,
            42,
        )
        .unwrap();
        assert_eq!(res.df_post, (n - 2) as f64);
        let conf = res.confirmatory.unwrap();
        assert!(conf.active_complement);
        assert_eq!(conf.hypotheses.len(), 3);
        let sum_php: f64 = conf.php_confirmatory.iter().sum();
        assert!((sum_php - 1.0).abs() < 1e-13);
    }

    #[test]
    fn matrix_student_cross_row_col_and_mixed_student_measures() {
        // K = 2 predictors, P = 2 outcomes => 4 parameters in col-major order:
        // [b00, b10, b01, b11]
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        let n = 40usize;
        let mut x = DMatrix::zeros(n, 2);
        let mut y = DMatrix::zeros(n, 2);
        for i in 0..n {
            let x1: f64 = StandardNormal.sample(&mut rng);
            let x2: f64 = StandardNormal.sample(&mut rng);
            let e1: f64 = StandardNormal.sample(&mut rng);
            let e2_z: f64 = StandardNormal.sample(&mut rng);
            let e2 = 0.5 * e1 + 0.866 * e2_z;
            x[(i, 0)] = x1;
            x[(i, 1)] = x2;
            y[(i, 0)] = 1.0 * x1 + 0.2 * x2 + 0.5 * e1;
            y[(i, 1)] = 0.2 * x1 + 1.0 * x2 + 0.5 * e2;
        }
        // Cross-row & cross-col equality + inequality: b00 = b11 & b00 > b10
        let h_cross = HypothesisSpec {
            label: "b00 = b11 & b00 > b10".into(),
            r_eq: vec![vec![1.0, 0.0, 0.0, -1.0]],
            b_eq: vec![0.0],
            r_ineq: vec![vec![1.0, -1.0, 0.0, 0.0]],
            b_ineq: vec![0.0],
        };
        let res = lm_bf(
            &x,
            &y,
            &["b00".into(), "b10".into(), "b01".into(), "b11".into()],
            BfType::Afbf,
            Some(&[h_cross]),
            true,
            None,
            None,
            0.95,
            None,
            1_000,
            false,
            42,
        )
        .unwrap();
        let conf = res.confirmatory.unwrap();
        assert!(conf.bf_tu_confirmatory[0] > 1.0);
        assert!(conf.bf_table_confirmatory[0].fit_ineq > 0.9);
    }
}
