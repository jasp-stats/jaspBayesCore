//! PyO3 Python bindings for `jaspbayes_core::bfpack` (`BFpack` / `bain` Fractional &
//! Adjusted Fractional Bayes Factors + Mixed-Ordinal Correlation Gibbs).

use jaspbayes_core::bfpack::{
    cor_test_bf, draw_lkj_uniform_prior, gaussian_bf_rows, lm_bf_rows, mvn_orthant_prob_rows,
    ttest_bf, var_bf, BfType, ConfirmatoryResult, ExploratoryRow, HypothesisSpec, ParamEstimate,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::to_py_err;

fn parse_hypotheses(hyps: Option<Vec<Bound<'_, PyDict>>>) -> PyResult<Option<Vec<HypothesisSpec>>> {
    let Some(list) = hyps else {
        return Ok(None);
    };
    if list.is_empty() {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(list.len());
    for (idx, d) in list.into_iter().enumerate() {
        let label: String = match d.get_item("label")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => format!("H{}", idx + 1),
        };
        let r_eq: Vec<Vec<f64>> = match d.get_item("r_eq")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let b_eq: Vec<f64> = match d.get_item("b_eq")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let r_ineq: Vec<Vec<f64>> = match d.get_item("r_ineq")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        let b_ineq: Vec<f64> = match d.get_item("b_ineq")? {
            Some(v) if !v.is_none() => v.extract()?,
            _ => Vec::new(),
        };
        out.push(HypothesisSpec {
            label,
            r_eq,
            b_eq,
            r_ineq,
            b_ineq,
        });
    }
    Ok(Some(out))
}

fn parse_prior_explo_3(v: Option<Vec<f64>>) -> PyResult<Option<[f64; 3]>> {
    match v {
        None => Ok(None),
        Some(vec) if vec.len() == 3 => Ok(Some([vec[0], vec[1], vec[2]])),
        Some(vec) => Err(PyValueError::new_err(format!(
            "prior_hyp_explo must have length 3, got {}",
            vec.len()
        ))),
    }
}

fn parse_prior_explo_2(v: Option<Vec<f64>>) -> PyResult<Option<[f64; 2]>> {
    match v {
        None => Ok(None),
        Some(vec) if vec.len() == 2 => Ok(Some([vec[0], vec[1]])),
        Some(vec) => Err(PyValueError::new_err(format!(
            "prior_hyp_explo must have length 2, got {}",
            vec.len()
        ))),
    }
}

fn estimate_to_py<'py>(py: Python<'py>, e: &ParamEstimate) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &e.name)?;
    d.set_item("mean", e.mean)?;
    d.set_item("median", e.median)?;
    d.set_item("ci_lower", e.ci_lower)?;
    d.set_item("ci_upper", e.ci_upper)?;
    d.set_item("prob_gt_0", e.prob_gt_0)?;
    Ok(d)
}

fn exploratory_row_to_py<'py>(py: Python<'py>, r: &ExploratoryRow) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &r.name)?;
    d.set_item("bf_tu", r.bf_tu.to_vec())?;
    d.set_item("php", r.php.to_vec())?;
    Ok(d)
}

fn confirmatory_to_py<'py>(
    py: Python<'py>,
    c: &ConfirmatoryResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("hypotheses", &c.hypotheses)?;
    d.set_item("active_complement", c.active_complement)?;
    d.set_item("prior_hyp_conf", &c.prior_hyp_conf)?;
    d.set_item("bf_tu_confirmatory", &c.bf_tu_confirmatory)?;
    d.set_item("bf_matrix_confirmatory", &c.bf_matrix_confirmatory)?;
    d.set_item("php_confirmatory", &c.php_confirmatory)?;
    let mut rows = Vec::with_capacity(c.bf_table_confirmatory.len());
    for r in &c.bf_table_confirmatory {
        let rd = PyDict::new(py);
        rd.set_item("label", &r.label)?;
        rd.set_item("complex_eq", r.complex_eq)?;
        rd.set_item("complex_ineq", r.complex_ineq)?;
        rd.set_item("fit_eq", r.fit_eq)?;
        rd.set_item("fit_ineq", r.fit_ineq)?;
        rd.set_item("bf_eq", r.bf_eq)?;
        rd.set_item("bf_ineq", r.bf_ineq)?;
        rd.set_item("bf", r.bf)?;
        rd.set_item("php", r.php)?;
        rows.push(rd);
    }
    d.set_item("bf_table_confirmatory", rows)?;
    Ok(d)
}

/// Evaluate exact / Genz-SOV RQMC / `Bain.f90::forc` MVN orthant or linear-inequality
/// probability `P(r_ineq @ theta > bound_ineq)` for `theta ~ N(mean, cov)`.
#[pyfunction]
#[pyo3(signature = (mean, cov, r_ineq, bound_ineq, n_samples=50000, seed=42))]
pub fn py_bfpack_mvn_orthant_prob<'py>(
    py: Python<'py>,
    mean: Vec<f64>,
    cov: Vec<Vec<f64>>,
    r_ineq: Vec<Vec<f64>>,
    bound_ineq: Vec<f64>,
    n_samples: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let res = py
        .allow_threads(move || {
            mvn_orthant_prob_rows(&mean, &cov, &r_ineq, &bound_ineq, n_samples, seed)
        })
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("prob", res.prob)?;
    out.set_item("log_prob", res.log_prob)?;
    out.set_item("se", res.se)?;
    out.set_item("method", res.method)?;
    Ok(out)
}

/// Exact Gaussian Savage–Dickey / AAFBF (`BF.default`, `BF.glm`, `BF.polr`).
#[pyfunction]
#[pyo3(signature = (
    est,
    sigma_post,
    n,
    prior_sigma=None,
    prior_mean=None,
    hypotheses=None,
    complement=true,
    prior_hyp_explo=None,
    prior_hyp_conf=None,
    cov_prob=0.95,
    log_bf=false,
    seed=42
))]
#[allow(clippy::too_many_arguments)]
pub fn py_bfpack_gaussian_bf<'py>(
    py: Python<'py>,
    est: Vec<f64>,
    sigma_post: Vec<Vec<f64>>,
    n: f64,
    prior_sigma: Option<Vec<Vec<f64>>>,
    prior_mean: Option<Vec<f64>>,
    hypotheses: Option<Vec<Bound<'py, PyDict>>>,
    complement: bool,
    prior_hyp_explo: Option<Vec<f64>>,
    prior_hyp_conf: Option<Vec<f64>>,
    cov_prob: f64,
    log_bf: bool,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let hyps = parse_hypotheses(hypotheses)?;
    let pe = parse_prior_explo_3(prior_hyp_explo)?;

    let res = py
        .allow_threads(move || {
            gaussian_bf_rows(
                &est,
                &sigma_post,
                n,
                prior_sigma.as_deref(),
                prior_mean.as_deref(),
                None,
                hyps.as_deref(),
                complement,
                pe,
                prior_hyp_conf.as_deref(),
                cov_prob,
                log_bf,
                50_000,
                seed,
            )
        })
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    let mut explo = Vec::with_capacity(res.exploratory.len());
    for row in &res.exploratory {
        explo.push(exploratory_row_to_py(py, row)?);
    }
    let mut ests = Vec::with_capacity(res.estimates.len());
    for e in &res.estimates {
        ests.push(estimate_to_py(py, e)?);
    }
    out.set_item("exploratory", explo)?;
    out.set_item("prior_hyp_explo", res.prior_hyp_explo.to_vec())?;
    out.set_item("estimates", ests)?;
    out.set_item("common_boundary_used", res.common_boundary_used)?;
    out.set_item("log_bf", res.log_bf)?;
    match &res.confirmatory {
        Some(c) => out.set_item("confirmatory", confirmatory_to_py(py, c)?)?,
        None => out.set_item("confirmatory", py.None())?,
    }
    Ok(out)
}

/// Exact one-sample, paired, and two-sample (equal-var & Welch Behrens–Fisher) Student-t FBF/AFBF.
#[pyfunction]
#[pyo3(signature = (
    x,
    y=None,
    paired=false,
    var_equal=true,
    mu=0.0,
    bf_type="FBF",
    hypotheses=None,
    complement=true,
    prior_hyp_explo=None,
    prior_hyp_conf=None,
    cov_prob=0.95,
    iter=100000,
    seed=42,
    log_bf=false
))]
#[allow(clippy::too_many_arguments)]
pub fn py_bfpack_ttest_bf<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Option<Vec<f64>>,
    paired: bool,
    var_equal: bool,
    mu: f64,
    bf_type: &str,
    hypotheses: Option<Vec<Bound<'py, PyDict>>>,
    complement: bool,
    prior_hyp_explo: Option<Vec<f64>>,
    prior_hyp_conf: Option<Vec<f64>>,
    cov_prob: f64,
    iter: usize,
    seed: u64,
    log_bf: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let bft = BfType::parse(bf_type).map_err(to_py_err)?;
    let hyps = parse_hypotheses(hypotheses)?;
    let pe = parse_prior_explo_3(prior_hyp_explo)?;

    let res = py
        .allow_threads(move || {
            ttest_bf(
                &x,
                y.as_deref(),
                paired,
                var_equal,
                mu,
                bft,
                hyps.as_deref(),
                complement,
                pe,
                prior_hyp_conf.as_deref(),
                cov_prob,
                iter,
                log_bf,
                seed,
            )
        })
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item(
        "bf_type",
        match res.bf_type {
            BfType::Fbf => "FBF",
            BfType::Afbf => "AFBF",
        },
    )?;
    out.set_item("test_kind", &res.test_kind)?;
    out.set_item("var_equal", res.var_equal)?;
    out.set_item("mu_null", res.mu_null)?;
    out.set_item("exploratory", exploratory_row_to_py(py, &res.exploratory)?)?;
    out.set_item("prior_hyp_explo", res.prior_hyp_explo.to_vec())?;
    let mut ests = Vec::with_capacity(res.estimates.len());
    for e in &res.estimates {
        ests.push(estimate_to_py(py, e)?);
    }
    out.set_item("estimates", ests)?;
    out.set_item("log_bf", res.log_bf)?;
    match &res.confirmatory {
        Some(c) => out.set_item("confirmatory", confirmatory_to_py(py, c)?)?,
        None => out.set_item("confirmatory", py.None())?,
    }
    Ok(out)
}

/// Exact univariate (`P = 1`) and multivariate (`P >= 2`) normal linear model FBF/AFBF (`BF.lm`, `BF.mvt_test`).
#[pyfunction]
#[pyo3(signature = (
    x_mat,
    y_mat,
    param_names,
    bf_type="FBF",
    hypotheses=None,
    complement=true,
    prior_hyp_explo=None,
    prior_hyp_conf=None,
    cov_prob=0.95,
    group_ids=None,
    iter=100000,
    seed=42,
    log_bf=false
))]
#[allow(clippy::too_many_arguments)]
pub fn py_bfpack_lm_bf<'py>(
    py: Python<'py>,
    x_mat: Vec<Vec<f64>>,
    y_mat: &Bound<'py, PyAny>,
    param_names: Vec<String>,
    bf_type: &str,
    hypotheses: Option<Vec<Bound<'py, PyDict>>>,
    complement: bool,
    prior_hyp_explo: Option<Vec<f64>>,
    prior_hyp_conf: Option<Vec<f64>>,
    cov_prob: f64,
    group_ids: Option<Vec<usize>>,
    iter: usize,
    seed: u64,
    log_bf: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let y_rows: Vec<Vec<f64>> = if let Ok(rows_2d) = y_mat.extract::<Vec<Vec<f64>>>() {
        rows_2d
    } else if let Ok(vec_1d) = y_mat.extract::<Vec<f64>>() {
        vec_1d.into_iter().map(|v| vec![v]).collect()
    } else {
        return Err(PyValueError::new_err(
            "y_mat must be a 1D list of floats or a 2D list of lists of floats",
        ));
    };

    let bft = BfType::parse(bf_type).map_err(to_py_err)?;
    let hyps = parse_hypotheses(hypotheses)?;
    let pe = parse_prior_explo_3(prior_hyp_explo)?;

    let res = py
        .allow_threads(move || {
            lm_bf_rows(
                &x_mat,
                &y_rows,
                &param_names,
                bft,
                hyps.as_deref(),
                complement,
                pe,
                prior_hyp_conf.as_deref(),
                cov_prob,
                group_ids.as_deref(),
                iter,
                log_bf,
                seed,
            )
        })
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item(
        "bf_type",
        match res.bf_type {
            BfType::Fbf => "FBF",
            BfType::Afbf => "AFBF",
        },
    )?;
    out.set_item("n_obs", res.n_obs)?;
    out.set_item("n_predictors", res.n_predictors)?;
    out.set_item("n_outcomes", res.n_outcomes)?;
    out.set_item("n_groups", res.n_groups)?;
    out.set_item("group_fractions", res.group_fractions)?;
    out.set_item("df_prior", res.df_prior)?;
    out.set_item("df_post", res.df_post)?;
    let mut explo = Vec::with_capacity(res.exploratory.len());
    for row in &res.exploratory {
        explo.push(exploratory_row_to_py(py, row)?);
    }
    let mut ests = Vec::with_capacity(res.estimates.len());
    for e in &res.estimates {
        ests.push(estimate_to_py(py, e)?);
    }
    out.set_item("exploratory", explo)?;
    out.set_item("prior_hyp_explo", res.prior_hyp_explo.to_vec())?;
    out.set_item("estimates", ests)?;
    out.set_item("log_bf", res.log_bf)?;
    match &res.confirmatory {
        Some(c) => out.set_item("confirmatory", confirmatory_to_py(py, c)?)?,
        None => out.set_item("confirmatory", py.None())?,
    }
    Ok(out)
}

/// Exact group-variance FBF/AFBF (`BF.bartlett_htest` / Böing-Messing et al., 2017).
#[pyfunction]
#[pyo3(signature = (
    group_vars,
    group_ns,
    group_names,
    bf_type="FBF",
    hypotheses=None,
    complement=true,
    prior_hyp_explo=None,
    prior_hyp_conf=None,
    cov_prob=0.95,
    iter=100000,
    seed=42,
    log_bf=false
))]
#[allow(clippy::too_many_arguments)]
pub fn py_bfpack_var_bf<'py>(
    py: Python<'py>,
    group_vars: Vec<f64>,
    group_ns: Vec<usize>,
    group_names: Vec<String>,
    bf_type: &str,
    hypotheses: Option<Vec<Bound<'py, PyDict>>>,
    complement: bool,
    prior_hyp_explo: Option<Vec<f64>>,
    prior_hyp_conf: Option<Vec<f64>>,
    cov_prob: f64,
    iter: usize,
    seed: u64,
    log_bf: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let bft = BfType::parse(bf_type).map_err(to_py_err)?;
    let hyps = parse_hypotheses(hypotheses)?;
    let pe = parse_prior_explo_2(prior_hyp_explo)?;

    let res = py
        .allow_threads(move || {
            var_bf(
                &group_vars,
                &group_ns,
                &group_names,
                bft,
                hyps.as_deref(),
                complement,
                pe,
                prior_hyp_conf.as_deref(),
                cov_prob,
                iter,
                log_bf,
                seed,
            )
        })
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item(
        "bf_type",
        match res.bf_type {
            BfType::Fbf => "FBF",
            BfType::Afbf => "AFBF",
        },
    )?;
    out.set_item("bf_tu_exploratory", res.bf_tu_exploratory.to_vec())?;
    out.set_item("php_exploratory", res.php_exploratory.to_vec())?;
    out.set_item("prior_hyp_explo", res.prior_hyp_explo.to_vec())?;
    let mut ests = Vec::with_capacity(res.estimates.len());
    for e in &res.estimates {
        ests.push(estimate_to_py(py, e)?);
    }
    out.set_item("estimates", ests)?;
    out.set_item("log_bf", res.log_bf)?;
    match &res.confirmatory {
        Some(c) => out.set_item("confirmatory", confirmatory_to_py(py, c)?)?,
        None => out.set_item("confirmatory", py.None())?,
    }
    Ok(out)
}

/// Multi-group mixed continuous/ordinal correlation Gibbs sampler & Savage–Dickey BF (`cor_test` + `BF.cor_test`).
#[pyfunction]
#[pyo3(signature = (
    groups_data,
    is_ordinal,
    covariates=None,
    var_names=None,
    n_iter=5000,
    burnin=1000,
    prior_iter=20000,
    hypotheses=None,
    complement=true,
    prior_hyp_explo=None,
    prior_hyp_conf=None,
    cov_prob=0.95,
    seed=42,
    log_bf=false
))]
#[allow(clippy::too_many_arguments)]
pub fn py_bfpack_cor_test<'py>(
    py: Python<'py>,
    groups_data: Vec<Vec<Vec<f64>>>,
    is_ordinal: Vec<bool>,
    covariates: Option<Vec<Vec<Vec<f64>>>>,
    var_names: Option<Vec<String>>,
    n_iter: usize,
    burnin: usize,
    prior_iter: usize,
    hypotheses: Option<Vec<Bound<'py, PyDict>>>,
    complement: bool,
    prior_hyp_explo: Option<Vec<f64>>,
    prior_hyp_conf: Option<Vec<f64>>,
    cov_prob: f64,
    seed: u64,
    log_bf: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let hyps = parse_hypotheses(hypotheses)?;
    let pe = parse_prior_explo_3(prior_hyp_explo)?;

    let res = py
        .allow_threads(move || {
            cor_test_bf(
                &groups_data,
                &is_ordinal,
                covariates.as_deref(),
                var_names.as_deref(),
                n_iter,
                burnin,
                prior_iter,
                hyps.as_deref(),
                complement,
                pe,
                prior_hyp_conf.as_deref(),
                cov_prob,
                log_bf,
                seed,
            )
        })
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("n_vars", res.n_vars)?;
    out.set_item("n_groups", res.n_groups)?;
    out.set_item("n_chains", res.n_chains)?;
    out.set_item("draws_per_chain", res.draws_per_chain)?;
    out.set_item("prior_df", res.prior_df)?;
    out.set_item("prior_scale", res.prior_scale)?;
    out.set_item("corr_names", res.corr_names)?;
    out.set_item("cor_types", res.cor_types)?;
    out.set_item("mean_fisher_z", res.mean_fisher_z)?;
    out.set_item("cov_fisher_z", res.cov_fisher_z)?;
    out.set_item("rhat", res.rhat)?;
    let mut ests = Vec::with_capacity(res.estimates.len());
    for e in &res.estimates {
        ests.push(estimate_to_py(py, e)?);
    }
    out.set_item("estimates", ests)?;
    let mut explo = Vec::with_capacity(res.exploratory.len());
    for row in &res.exploratory {
        explo.push(exploratory_row_to_py(py, row)?);
    }
    out.set_item("exploratory", explo)?;
    out.set_item("prior_hyp_explo", res.prior_hyp_explo.to_vec())?;
    let mut bart = Vec::with_capacity(res.bartlett.len());
    for b in &res.bartlett {
        let bd = PyDict::new(py);
        bd.set_item("group_name", &b.group_name)?;
        bd.set_item("bf_tu", b.bf_tu.to_vec())?;
        bd.set_item("php", b.php.to_vec())?;
        bart.push(bd);
    }
    out.set_item("bartlett", bart)?;
    out.set_item("log_bf", res.log_bf)?;
    match &res.confirmatory {
        Some(c) => out.set_item("confirmatory", confirmatory_to_py(py, c)?)?,
        None => out.set_item("confirmatory", py.None())?,
    }
    Ok(out)
}

/// Joe (2006) joint uniform `LKJ(eta = 1)` correlation matrix prior sampler (`draw_ju`).
#[pyfunction]
#[pyo3(signature = (p, n_draws=20000, fisher_z=true, seed=42))]
pub fn py_bfpack_draw_lkj_prior(
    py: Python<'_>,
    p: usize,
    n_draws: usize,
    fisher_z: bool,
    seed: u64,
) -> PyResult<Vec<Vec<f64>>> {
    py.allow_threads(move || draw_lkj_uniform_prior(p, n_draws, fisher_z, seed))
        .map_err(to_py_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_bfpack_mvn_orthant_prob, m)?)?;
    m.add_function(wrap_pyfunction!(py_bfpack_gaussian_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_bfpack_ttest_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_bfpack_lm_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_bfpack_var_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_bfpack_cor_test, m)?)?;
    m.add_function(wrap_pyfunction!(py_bfpack_draw_lkj_prior, m)?)?;
    Ok(())
}
