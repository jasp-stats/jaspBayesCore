//! Fractional & Adjusted Fractional Bayes Factors (`BFpack` / `bain`) and
//! Mixed Continuous/Ordinal Correlation Gibbs (`cor_test`).
//!
//! Powers all 9 analyses of NEO JASP's `jaspBfpackNeo` module:
//! - Gaussian AAFBF (`BF.default`, `BF.glm`, `BF.polr`) via [`gaussian_bf`]
//! - Student-t & Welch Behrens–Fisher FBF/AFBF (`BF.t_test`) via [`ttest_bf`]
//! - Univariate & Multivariate Normal Linear Model FBF/AFBF (`BF.lm`, `BF.mvt_test`) via [`lm_bf`]
//! - Group-Variance Equality & Order FBF/AFBF (`BF.bartlett_htest`) via [`var_bf`]
//! - Mixed Continuous/Ordinal Correlation Gibbs & Savage–Dickey BF (`cor_test`, `BF.cor_test`) via [`cor_test_bf`]

pub mod constraints;
pub mod cor_test;
pub mod gaussian;
pub mod lm;
pub mod orthant;
pub mod ttest;
pub mod variances;

pub use constraints::{
    classify_complement, compute_common_boundary, interval_rr_stack, matrix_rank,
    merge_inequalities_to_box, mrank_decompose, rref, BoundaryResult, ComplementTopology,
    HypothesisSpec, MergedBoxConstraints, MrankDecomposition,
};
pub use cor_test::{
    cor_test_bf, draw_lkj_uniform_prior, fcor_student_t_params, slice_update_corr_lkj,
    BartlettGroupRow, CorTestBfResult,
};
pub use gaussian::{
    gaussian_bf, gaussian_complement_measure, gaussian_measures, ConfirmatoryResult,
    ConfirmatoryTableRow, ExploratoryRow, GaussianBfResult, ParamEstimate,
};
pub use lm::{
    kronecker, lm_bf, matrix_student_measures, student_complement_measure, student_measures,
    BfType, LmBfResult,
};
pub use orthant::{
    bvn_box_prob, bvn_upper_prob, bvt_box_prob, bvt_upper_prob, cholesky_spd, log_dmvnorm,
    log_dmvt, log_norm_interval_prob, log_t_cdf, log_t_interval_prob, log_t_sf,
    mvn_box_prob_rqmc, mvn_forc_gibbs_prob, mvn_linear_ineq_prob, mvt_box_prob_rqmc,
    mvt_linear_ineq_prob, OrthantProbResult,
};
pub use ttest::{
    behrens_fisher_log_cdf, behrens_fisher_log_pdf, behrens_fisher_log_sf, ttest_bf,
    ttest_equal_var_bf, ttest_welch_bf, TTestBfResult,
};
pub use variances::{var_bf, VarBfResult};

use nalgebra::{DMatrix, DVector};

use crate::error::{BfError, Result};

fn rows_to_dmatrix(rows: &[Vec<f64>], name: &str) -> Result<DMatrix<f64>> {
    let nr = rows.len();
    if nr == 0 {
        return Err(BfError::InvalidInput(format!("{name} must be non-empty")));
    }
    let nc = rows[0].len();
    if nc == 0 {
        return Err(BfError::InvalidInput(format!(
            "{name} must have at least 1 column"
        )));
    }
    let mut mat = DMatrix::zeros(nr, nc);
    for (i, row) in rows.iter().enumerate() {
        if row.len() != nc {
            return Err(BfError::InvalidInput(format!(
                "{name} row {i} has length {}, expected {nc}",
                row.len()
            )));
        }
        for (j, &v) in row.iter().enumerate() {
            mat[(i, j)] = v;
        }
    }
    Ok(mat)
}

/// Row-major `Vec<Vec<f64>>` wrapper for [`mvn_linear_ineq_prob`].
pub fn mvn_orthant_prob_rows(
    mean: &[f64],
    cov: &[Vec<f64>],
    r_ineq: &[Vec<f64>],
    bound_ineq: &[f64],
    n_samples: usize,
    seed: u64,
) -> Result<OrthantProbResult> {
    let k = mean.len();
    if k == 0 {
        return Err(BfError::InvalidInput("mean must be non-empty".into()));
    }
    let cov_mat = rows_to_dmatrix(cov, "cov")?;
    if cov_mat.nrows() != k || cov_mat.ncols() != k {
        return Err(BfError::InvalidInput(
            "cov dimensions must match length of mean".into(),
        ));
    }
    if r_ineq.len() != bound_ineq.len() {
        return Err(BfError::InvalidInput(
            "r_ineq row count must match bound_ineq length".into(),
        ));
    }
    let r_mat = if r_ineq.is_empty() {
        DMatrix::zeros(0, k)
    } else {
        let m = rows_to_dmatrix(r_ineq, "r_ineq")?;
        if m.ncols() != k {
            return Err(BfError::InvalidInput(
                "r_ineq column count must match length of mean".into(),
            ));
        }
        m
    };
    let mean_v = DVector::from_column_slice(mean);
    let bound_v = DVector::from_column_slice(bound_ineq);
    mvn_linear_ineq_prob(&mean_v, &cov_mat, &r_mat, &bound_v, n_samples, seed)
}

/// Row-major `Vec<Vec<f64>>` wrapper for [`gaussian_bf`].
#[allow(clippy::too_many_arguments)]
pub fn gaussian_bf_rows(
    est: &[f64],
    sigma_post: &[Vec<f64>],
    n: f64,
    prior_sigma: Option<&[Vec<f64>]>,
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
    let sp_mat = rows_to_dmatrix(sigma_post, "sigma_post")?;
    let ps_mat = match prior_sigma {
        Some(rows) => Some(rows_to_dmatrix(rows, "prior_sigma")?),
        None => None,
    };
    gaussian_bf(
        est,
        &sp_mat,
        n,
        ps_mat.as_ref(),
        prior_mean,
        param_names,
        hypotheses,
        complement,
        prior_hyp_explo,
        prior_hyp_conf,
        cov_prob,
        log_bf,
        n_samples,
        seed,
    )
}

/// Row-major `Vec<Vec<f64>>` wrapper for [`lm_bf`].
#[allow(clippy::too_many_arguments)]
pub fn lm_bf_rows(
    x_mat: &[Vec<f64>],
    y_mat: &[Vec<f64>],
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
    let x_d = rows_to_dmatrix(x_mat, "x_mat")?;
    let y_d = rows_to_dmatrix(y_mat, "y_mat")?;
    lm_bf(
        &x_d,
        &y_d,
        param_names,
        bf_type,
        hypotheses,
        complement,
        prior_hyp_explo,
        prior_hyp_conf,
        cov_prob,
        group_ids,
        iter,
        log_bf,
        seed,
    )
}
