//! PyO3 Python bindings for Bayesian Reliability & Rater Agreement (`jaspbayes_core::reliability`).

use std::sync::{Arc, Mutex};

use jaspbayes_core::posterior::PosteriorDrawSummary;
use jaspbayes_core::reliability::{
    compute_all_cov_coefficients_flat, compute_bayesian_fit_indices_flat,
    compute_multidim_omega_and_cov_flat, omega_unidimensional, sample_item_rest_correlation,
    sample_rater_agreement, sample_reliability_cov, sample_reliability_multidim,
    sample_reliability_omega, standardize_loadings, BayesianFitResult, ChainParamSummary,
    CovSamplerConfig, MultidimConfig, MultidimModelType, MultidimPriors, OmegaUniConfig,
    PpcEigenvaluesResult, RaterAgreementConfig, RaterChanceScheme, RaterWeightScheme,
    ReliabilityProgressCallback,
};
use jaspbayes_core::BfError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::to_py_err;

fn make_progress_cb(
    cb: Option<PyObject>,
) -> (
    Option<ReliabilityProgressCallback>,
    Arc<Mutex<Option<PyErr>>>,
) {
    let py_err_slot: Arc<Mutex<Option<PyErr>>> = Arc::new(Mutex::new(None));
    let Some(py_cb) = cb else {
        return (None, py_err_slot);
    };
    let err_clone = Arc::clone(&py_err_slot);
    let wrapped: ReliabilityProgressCallback =
        Arc::new(move |done: usize, total: usize, phase: &str| {
            Python::with_gil(|py| match py_cb.call1(py, (done, total, phase)) {
                Ok(res) => res.extract::<bool>(py).unwrap_or(true),
                Err(err) => {
                    if let Ok(mut guard) = err_clone.lock() {
                        if guard.is_none() {
                            *guard = Some(err);
                        }
                    }
                    false
                }
            })
        });
    (Some(wrapped), py_err_slot)
}

fn handle_cancel_or_err<T>(
    res: jaspbayes_core::Result<T>,
    err_slot: &Arc<Mutex<Option<PyErr>>>,
) -> PyResult<T> {
    match res {
        Ok(v) => Ok(v),
        Err(BfError::Cancelled) => {
            if let Ok(mut guard) = err_slot.lock() {
                if let Some(err) = guard.take() {
                    return Err(err);
                }
            }
            Err(PyValueError::new_err("Analysis cancelled"))
        }
        Err(e) => Err(to_py_err(e)),
    }
}

fn parse_multidim_model_type(s: &str) -> PyResult<MultidimModelType> {
    match s {
        "secondOrder" | "second-order" | "second_order" | "secondorder" | "hierarchical" => {
            Ok(MultidimModelType::SecondOrder)
        }
        "biFactor" | "bi-factor" | "bi_factor" | "bifactor" => Ok(MultidimModelType::BiFactor),
        "correlated" => Ok(MultidimModelType::Correlated),
        other => Err(PyValueError::new_err(format!(
            "Invalid model_type '{other}'. Expected 'secondOrder', 'biFactor', or 'correlated'."
        ))),
    }
}

fn parse_weight_scheme(s: &str) -> PyResult<RaterWeightScheme> {
    match s {
        "unweighted" | "none" => Ok(RaterWeightScheme::Unweighted),
        "linear" => Ok(RaterWeightScheme::Linear),
        "quadratic" => Ok(RaterWeightScheme::Quadratic),
        other => Err(PyValueError::new_err(format!(
            "Invalid weight_scheme '{other}'. Expected 'unweighted', 'linear', or 'quadratic'."
        ))),
    }
}

fn parse_chance_scheme(s: &str) -> PyResult<RaterChanceScheme> {
    match s {
        "cohen" | "cohensKappa" | "cohens_kappa" => Ok(RaterChanceScheme::Cohen),
        "pooled" | "fleiss" | "fleissKappa" | "fleiss_kappa" | "scott" => {
            Ok(RaterChanceScheme::Pooled)
        }
        other => Err(PyValueError::new_err(format!(
            "Invalid chance_scheme '{other}'. Expected 'cohen' or 'pooled'/'fleiss'."
        ))),
    }
}

fn chain_summary_to_py<'py>(
    py: Python<'py>,
    s: &ChainParamSummary,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("mean", s.mean)?;
    d.set_item("sd", s.sd)?;
    d.set_item("median", s.median)?;
    d.set_item("ci_lower", s.ci_lower)?;
    d.set_item("ci_upper", s.ci_upper)?;
    d.set_item("hpd_lower", s.hpd_lower)?;
    d.set_item("hpd_upper", s.hpd_upper)?;
    d.set_item("rhat", s.rhat)?;
    d.set_item("ess_bulk", s.ess_bulk)?;
    d.set_item("ess_tail", s.ess_tail)?;
    Ok(d)
}

fn draw_summary_to_py<'py>(
    py: Python<'py>,
    s: &PosteriorDrawSummary,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("mean", s.mean)?;
    d.set_item("sd", s.sd)?;
    d.set_item("median", s.median)?;
    d.set_item("ci_lower", s.ci_lower)?;
    d.set_item("ci_upper", s.ci_upper)?;
    d.set_item("hpd_lower", s.hpd_lower)?;
    d.set_item("hpd_upper", s.hpd_upper)?;
    Ok(d)
}

fn fit_result_to_py<'py>(py: Python<'py>, f: &BayesianFitResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("pairwise", f.pairwise)?;
    d.set_item("lr", f.lr)?;
    d.set_item("p_d", f.p_d)?;
    d.set_item("srmr_point", f.srmr_point)?;
    d.set_item("srmr_draws", &f.srmr_draws)?;
    d.set_item("srmr_hpd", f.srmr_hpd)?;
    d.set_item("rmsea_draws", &f.rmsea_draws)?;
    d.set_item("rmsea_mean", f.rmsea_mean)?;
    d.set_item("rmsea_median", f.rmsea_median)?;
    d.set_item("rmsea_hpd", f.rmsea_hpd)?;
    d.set_item("p_rmsea_below_cutoff", f.p_rmsea_below_cutoff)?;
    d.set_item("cfi_draws", &f.cfi_draws)?;
    d.set_item("cfi_mean", f.cfi_mean)?;
    d.set_item("cfi_median", f.cfi_median)?;
    d.set_item("cfi_hpd", f.cfi_hpd)?;
    d.set_item("p_cfi_above_cutoff", f.p_cfi_above_cutoff)?;
    d.set_item("tli_draws", &f.tli_draws)?;
    d.set_item("tli_mean", f.tli_mean)?;
    d.set_item("tli_median", f.tli_median)?;
    d.set_item("tli_hpd", f.tli_hpd)?;
    d.set_item("p_tli_above_cutoff", f.p_tli_above_cutoff)?;
    Ok(d)
}

fn ppc_to_py<'py>(py: Python<'py>, p: &PpcEigenvaluesResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("observed", &p.observed)?;
    d.set_item("lower_95", &p.lower_95)?;
    d.set_item("upper_95", &p.upper_95)?;
    Ok(d)
}

/// Deterministic exact reliability coefficients from a covariance matrix and/or factor parameters.
#[pyfunction]
#[pyo3(signature = (
    cov,
    k,
    lambda_uni=None,
    psi_uni=None,
    multidim_model=None,
    lambda_multi=None,
    n_factors=None,
    beta=None,
    theta=None,
    psi_w=None,
    phi=None
))]
#[allow(clippy::too_many_arguments)]
pub fn py_reliability_coefficients_from_cov<'py>(
    py: Python<'py>,
    cov: Vec<f64>,
    k: usize,
    lambda_uni: Option<Vec<f64>>,
    psi_uni: Option<Vec<f64>>,
    multidim_model: Option<&str>,
    lambda_multi: Option<Vec<f64>>,
    n_factors: Option<usize>,
    beta: Option<Vec<f64>>,
    theta: Option<Vec<f64>>,
    psi_w: Option<Vec<f64>>,
    phi: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let coeffs = compute_all_cov_coefficients_flat(&cov, k).map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("alpha_unstd", coeffs.alpha_unstd)?;
    out.set_item("alpha_std", coeffs.alpha_std)?;
    out.set_item("lambda2_unstd", coeffs.lambda2_unstd)?;
    out.set_item("lambda2_std", coeffs.lambda2_std)?;
    out.set_item("splithalf_unstd", coeffs.splithalf_unstd)?;
    out.set_item("splithalf_std", coeffs.splithalf_std)?;
    out.set_item("avg_inter_item_cor", coeffs.avg_inter_item_cor)?;

    if let (Some(lam), Some(psi)) = (lambda_uni.as_ref(), psi_uni.as_ref()) {
        out.set_item("omega_unstd", omega_unidimensional(lam, psi, false))?;
        out.set_item("omega_std", omega_unidimensional(lam, psi, true))?;
        out.set_item("std_loadings", standardize_loadings(lam, psi))?;
    }

    if let Some(mtype_str) = multidim_model {
        let mtype = parse_multidim_model_type(mtype_str)?;
        let m = n_factors.ok_or_else(|| {
            PyValueError::new_err("n_factors is required when multidim_model is specified")
        })?;
        let lflat = lambda_multi.ok_or_else(|| {
            PyValueError::new_err("lambda_multi is required when multidim_model is specified")
        })?;
        let th = theta.ok_or_else(|| {
            PyValueError::new_err("theta is required when multidim_model is specified")
        })?;
        let (oh_opt, ot, ic_flat) = compute_multidim_omega_and_cov_flat(
            mtype,
            k,
            m,
            &lflat,
            beta.as_deref(),
            &th,
            psi_w.as_deref(),
            phi.as_deref(),
        )
        .map_err(to_py_err)?;
        if let Some(oh) = oh_opt {
            out.set_item("omega_h", oh)?;
        }
        out.set_item("omega_t", ot)?;
        out.set_item("impl_cov", ic_flat)?;
    }

    Ok(out)
}

/// Deterministic Bayesian SEM fit indices (`B-LR`, `B-SRMR`, `B-RMSEA`, and optional `B-CFI`/`B-TLI`).
#[pyfunction]
#[pyo3(signature = (
    obs_cov,
    k,
    impl_covs,
    n,
    impl_cov_mean=None,
    pairwise=false,
    null_psi_draws=None,
    ci_level=0.90,
    cutoff_rmsea=0.08,
    cutoff_cfi_tli=0.90
))]
#[allow(clippy::too_many_arguments)]
pub fn py_reliability_fit_indices<'py>(
    py: Python<'py>,
    obs_cov: Vec<f64>,
    k: usize,
    impl_covs: Vec<Vec<f64>>,
    n: usize,
    impl_cov_mean: Option<Vec<f64>>,
    pairwise: bool,
    null_psi_draws: Option<Vec<Vec<f64>>>,
    ci_level: f64,
    cutoff_rmsea: f64,
    cutoff_cfi_tli: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let res = py
        .allow_threads(|| {
            compute_bayesian_fit_indices_flat(
                &obs_cov,
                k,
                &impl_covs,
                impl_cov_mean.as_deref(),
                n,
                pairwise,
                null_psi_draws.as_deref(),
                ci_level,
                cutoff_rmsea,
                cutoff_cfi_tli,
            )
        })
        .map_err(to_py_err)?;
    fit_result_to_py(py, &res)
}

/// Unidimensional Inverse-Wishart / missing-data Gibbs covariance sampler (`Bayesrel:::covSamp`).
#[pyfunction]
#[pyo3(signature = (
    data,
    n,
    k,
    samples=1000,
    burnin=50,
    thinning=1,
    chains=3,
    pairwise=true,
    center_data=true,
    k0=1e-10,
    df0=0.0,
    standardized=false,
    ci_level=0.95,
    compute_alpha=true,
    compute_lambda2=false,
    compute_splithalf=false,
    compute_avg_cor=false,
    compute_item_deleted_alpha=false,
    compute_item_deleted_lambda2=false,
    compute_item_deleted_splithalf=false,
    compute_prior=false,
    prior_samples=2000,
    return_cov_draws=false,
    seed=1234,
    progress_callback=None
))]
#[allow(clippy::too_many_arguments)]
pub fn py_reliability_cov_sample<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    n: usize,
    k: usize,
    samples: usize,
    burnin: usize,
    thinning: usize,
    chains: usize,
    pairwise: bool,
    center_data: bool,
    k0: f64,
    df0: f64,
    standardized: bool,
    ci_level: f64,
    compute_alpha: bool,
    compute_lambda2: bool,
    compute_splithalf: bool,
    compute_avg_cor: bool,
    compute_item_deleted_alpha: bool,
    compute_item_deleted_lambda2: bool,
    compute_item_deleted_splithalf: bool,
    compute_prior: bool,
    prior_samples: usize,
    return_cov_draws: bool,
    seed: u64,
    progress_callback: Option<PyObject>,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = CovSamplerConfig {
        data,
        n,
        k,
        samples,
        burnin,
        thinning,
        chains,
        pairwise,
        center_data,
        k0,
        df0,
        standardized,
        ci_level,
        compute_alpha,
        compute_lambda2,
        compute_splithalf,
        compute_avg_cor,
        compute_item_deleted_alpha,
        compute_item_deleted_lambda2,
        compute_item_deleted_splithalf,
        compute_prior,
        prior_samples,
        return_cov_draws,
        seed,
    };
    let (cb, err_slot) = make_progress_cb(progress_callback);
    let res = handle_cancel_or_err(
        py.allow_threads(move || sample_reliability_cov(&cfg, cb)),
        &err_slot,
    )?;

    let out = PyDict::new(py);
    out.set_item("n_used", res.n_used)?;
    out.set_item("k", res.k)?;
    out.set_item("n_chains", res.n_chains)?;
    out.set_item("draws_per_chain", res.draws_per_chain)?;
    out.set_item("used_imputation", res.used_imputation)?;
    out.set_item("df0_effective", res.df0_effective)?;
    out.set_item("exact_posterior_mean_cov", res.exact_posterior_mean_cov)?;

    out.set_item("alpha_chains", res.alpha_chains)?;
    match &res.alpha_summary {
        Some(s) => out.set_item("alpha_summary", chain_summary_to_py(py, s)?)?,
        None => out.set_item("alpha_summary", py.None())?,
    }
    out.set_item("lambda2_chains", res.lambda2_chains)?;
    match &res.lambda2_summary {
        Some(s) => out.set_item("lambda2_summary", chain_summary_to_py(py, s)?)?,
        None => out.set_item("lambda2_summary", py.None())?,
    }
    out.set_item("splithalf_chains", res.splithalf_chains)?;
    match &res.splithalf_summary {
        Some(s) => out.set_item("splithalf_summary", chain_summary_to_py(py, s)?)?,
        None => out.set_item("splithalf_summary", py.None())?,
    }
    out.set_item("avg_cor_chains", res.avg_cor_chains)?;
    match &res.avg_cor_summary {
        Some(s) => out.set_item("avg_cor_summary", chain_summary_to_py(py, s)?)?,
        None => out.set_item("avg_cor_summary", py.None())?,
    }

    let map_item_sums = |opt: &Option<Vec<PosteriorDrawSummary>>| -> PyResult<PyObject> {
        match opt {
            Some(v) => {
                let mut py_v = Vec::with_capacity(v.len());
                for s in v {
                    py_v.push(draw_summary_to_py(py, s)?);
                }
                Ok(py_v.into_pyobject(py)?.into_any().unbind())
            }
            None => Ok(py.None()),
        }
    };
    out.set_item("item_deleted_alpha_draws", res.item_deleted_alpha_draws)?;
    out.set_item(
        "item_deleted_alpha_summaries",
        map_item_sums(&res.item_deleted_alpha_summaries)?,
    )?;
    out.set_item("item_deleted_lambda2_draws", res.item_deleted_lambda2_draws)?;
    out.set_item(
        "item_deleted_lambda2_summaries",
        map_item_sums(&res.item_deleted_lambda2_summaries)?,
    )?;
    out.set_item(
        "item_deleted_splithalf_draws",
        res.item_deleted_splithalf_draws,
    )?;
    out.set_item(
        "item_deleted_splithalf_summaries",
        map_item_sums(&res.item_deleted_splithalf_summaries)?,
    )?;

    match &res.prior {
        Some(pr) => {
            let pd = PyDict::new(py);
            pd.set_item("alpha", &pr.alpha)?;
            pd.set_item("lambda2", &pr.lambda2)?;
            pd.set_item("splithalf", &pr.splithalf)?;
            pd.set_item("avg_inter_item_cor", &pr.avg_inter_item_cor)?;
            out.set_item("prior", pd)?;
        }
        None => out.set_item("prior", py.None())?,
    }
    out.set_item("cov_draws", res.cov_draws)?;
    Ok(out)
}

/// 2x2 Inverse-Wishart item-rest correlation posterior sampler (`jaspReliabilityNg`).
#[pyfunction]
#[pyo3(signature = (
    item,
    rest,
    samples=1000,
    burnin=50,
    thinning=1,
    chains=3,
    k0=1e-10,
    df0=0.0,
    ci_level=0.95,
    seed=1234,
    progress_callback=None
))]
#[allow(clippy::too_many_arguments)]
pub fn py_reliability_item_rest_sample<'py>(
    py: Python<'py>,
    item: Vec<f64>,
    rest: Vec<f64>,
    samples: usize,
    burnin: usize,
    thinning: usize,
    chains: usize,
    k0: f64,
    df0: f64,
    ci_level: f64,
    seed: u64,
    progress_callback: Option<PyObject>,
) -> PyResult<Bound<'py, PyDict>> {
    let (cb, err_slot) = make_progress_cb(progress_callback);
    let res = handle_cancel_or_err(
        py.allow_threads(move || {
            sample_item_rest_correlation(
                &item, &rest, samples, burnin, thinning, chains, k0, df0, ci_level, seed, cb,
            )
        }),
        &err_slot,
    )?;
    let out = PyDict::new(py);
    out.set_item("n_used", res.n_used)?;
    out.set_item("chains", res.chains)?;
    out.set_item("draws", res.draws)?;
    out.set_item("summary", chain_summary_to_py(py, &res.summary)?)?;
    Ok(out)
}

/// Unidimensional single-factor Bayesian CFA Gibbs sampler for McDonald's omega (`Bayesrel:::omegaSampler`).
#[pyfunction]
#[pyo3(signature = (
    data,
    n,
    k,
    samples=1000,
    burnin=50,
    thinning=1,
    chains=3,
    pairwise=true,
    center_data=true,
    a0=2.0,
    b0=1.0,
    m0=0.0,
    standardized=false,
    ci_level=0.95,
    compute_fit_measures=false,
    fit_ci_level=0.90,
    cutoff_rmsea=0.08,
    cutoff_cfi_tli=0.90,
    compute_ppc=false,
    compute_prior=false,
    prior_samples=2000,
    seed=1234,
    progress_callback=None
))]
#[allow(clippy::too_many_arguments)]
pub fn py_reliability_omega_sample<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    n: usize,
    k: usize,
    samples: usize,
    burnin: usize,
    thinning: usize,
    chains: usize,
    pairwise: bool,
    center_data: bool,
    a0: f64,
    b0: f64,
    m0: f64,
    standardized: bool,
    ci_level: f64,
    compute_fit_measures: bool,
    fit_ci_level: f64,
    cutoff_rmsea: f64,
    cutoff_cfi_tli: f64,
    compute_ppc: bool,
    compute_prior: bool,
    prior_samples: usize,
    seed: u64,
    progress_callback: Option<PyObject>,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = OmegaUniConfig {
        data,
        n,
        k,
        samples,
        burnin,
        thinning,
        chains,
        pairwise,
        center_data,
        a0,
        b0,
        m0,
        standardized,
        ci_level,
        compute_fit_measures,
        fit_ci_level,
        cutoff_rmsea,
        cutoff_cfi_tli,
        compute_ppc,
        compute_prior,
        prior_samples,
        seed,
    };
    let (cb, err_slot) = make_progress_cb(progress_callback);
    let res = handle_cancel_or_err(
        py.allow_threads(move || sample_reliability_omega(&cfg, cb)),
        &err_slot,
    )?;

    let out = PyDict::new(py);
    out.set_item("n_used", res.n_used)?;
    out.set_item("k", res.k)?;
    out.set_item("n_chains", res.n_chains)?;
    out.set_item("draws_per_chain", res.draws_per_chain)?;
    out.set_item("used_imputation", res.used_imputation)?;
    out.set_item("omega_unstd_chains", res.omega_unstd_chains)?;
    out.set_item(
        "omega_unstd_summary",
        chain_summary_to_py(py, &res.omega_unstd_summary)?,
    )?;
    out.set_item("omega_std_chains", res.omega_std_chains)?;
    out.set_item(
        "omega_std_summary",
        chain_summary_to_py(py, &res.omega_std_summary)?,
    )?;
    out.set_item("loadings_chains", res.loadings_chains)?;
    out.set_item("residuals_chains", res.residuals_chains)?;
    out.set_item("factor_var_chains", res.factor_var_chains)?;
    out.set_item("std_loadings_mean", res.std_loadings_mean)?;
    out.set_item("std_loadings_median", res.std_loadings_median)?;
    match &res.fit_measures {
        Some(f) => out.set_item("fit_measures", fit_result_to_py(py, f)?)?,
        None => out.set_item("fit_measures", py.None())?,
    }
    match &res.ppc {
        Some(p) => out.set_item("ppc", ppc_to_py(py, p)?)?,
        None => out.set_item("ppc", py.None())?,
    }
    out.set_item("prior_omega", res.prior_omega)?;
    Ok(out)
}

/// Multidimensional Bayesian CFA reliability sampler (`secondOrder`, `biFactor`, `correlated`).
#[pyfunction]
#[pyo3(signature = (
    data,
    n,
    k,
    factor_items,
    model_type="secondOrder",
    samples=2000,
    burnin=200,
    thinning=1,
    chains=3,
    impute=true,
    ci_level=0.95,
    ig_shape_manifest=2.0,
    ig_scale_manifest=1.0,
    load_mean_manifest=0.0,
    load_scale_manifest=1.0,
    ig_shape_latent=2.0,
    ig_scale_latent=1.0,
    load_mean_latent=0.0,
    load_scale_latent=2.5,
    ig_shape_g_factor=2.0,
    ig_scale_g_factor=1.0,
    latent_cor_df=2.0,
    p0_override=None,
    r0_scalar_override=None,
    compute_fit_measures=false,
    fit_ci_level=0.90,
    cutoff_rmsea=0.08,
    compute_ppc=false,
    compute_prior=false,
    prior_samples=2000,
    return_params=false,
    seed=1234,
    progress_callback=None
))]
#[allow(clippy::too_many_arguments)]
pub fn py_reliability_multidim_sample<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    n: usize,
    k: usize,
    factor_items: Vec<Vec<usize>>,
    model_type: &str,
    samples: usize,
    burnin: usize,
    thinning: usize,
    chains: usize,
    impute: bool,
    ci_level: f64,
    ig_shape_manifest: f64,
    ig_scale_manifest: f64,
    load_mean_manifest: f64,
    load_scale_manifest: f64,
    ig_shape_latent: f64,
    ig_scale_latent: f64,
    load_mean_latent: f64,
    load_scale_latent: f64,
    ig_shape_g_factor: f64,
    ig_scale_g_factor: f64,
    latent_cor_df: f64,
    p0_override: Option<f64>,
    r0_scalar_override: Option<f64>,
    compute_fit_measures: bool,
    fit_ci_level: f64,
    cutoff_rmsea: f64,
    compute_ppc: bool,
    compute_prior: bool,
    prior_samples: usize,
    return_params: bool,
    seed: u64,
    progress_callback: Option<PyObject>,
) -> PyResult<Bound<'py, PyDict>> {
    let mtype = parse_multidim_model_type(model_type)?;
    let priors = MultidimPriors {
        ig_shape_manifest,
        ig_scale_manifest,
        load_mean_manifest,
        load_scale_manifest,
        ig_shape_latent,
        ig_scale_latent,
        load_mean_latent,
        load_scale_latent,
        ig_shape_g_factor,
        ig_scale_g_factor,
        latent_cor_df,
        p0_override,
        r0_scalar_override,
    };
    let cfg = MultidimConfig {
        data,
        n,
        k,
        factor_items,
        model_type: mtype,
        priors,
        samples,
        burnin,
        thinning,
        chains,
        impute,
        ci_level,
        compute_fit_measures,
        fit_ci_level,
        cutoff_rmsea,
        compute_ppc,
        compute_prior,
        prior_samples,
        return_params,
        seed,
    };
    let (cb, err_slot) = make_progress_cb(progress_callback);
    let res = handle_cancel_or_err(
        py.allow_threads(move || sample_reliability_multidim(&cfg, cb)),
        &err_slot,
    )?;

    let out = PyDict::new(py);
    out.set_item("n_used", res.n_used)?;
    out.set_item("k", res.k)?;
    out.set_item("n_factors", res.n_factors)?;
    out.set_item("n_chains", res.n_chains)?;
    out.set_item("draws_per_chain", res.draws_per_chain)?;
    out.set_item("used_imputation", res.used_imputation)?;
    out.set_item("omega_h_estimable", res.omega_h_estimable)?;
    out.set_item("omega_t_chains", res.omega_t_chains)?;
    out.set_item(
        "omega_t_summary",
        chain_summary_to_py(py, &res.omega_t_summary)?,
    )?;
    out.set_item("omega_h_chains", res.omega_h_chains)?;
    match &res.omega_h_summary {
        Some(s) => out.set_item("omega_h_summary", chain_summary_to_py(py, s)?)?,
        None => out.set_item("omega_h_summary", py.None())?,
    }
    match &res.fit_measures {
        Some(f) => out.set_item("fit_measures", fit_result_to_py(py, f)?)?,
        None => out.set_item("fit_measures", py.None())?,
    }
    match &res.ppc {
        Some(p) => out.set_item("ppc", ppc_to_py(py, p)?)?,
        None => out.set_item("ppc", py.None())?,
    }
    match &res.prior {
        Some(pr) => {
            let pd = PyDict::new(py);
            pd.set_item("omega_t", &pr.omega_t)?;
            pd.set_item("omega_h", &pr.omega_h)?;
            out.set_item("prior", pd)?;
        }
        None => out.set_item("prior", py.None())?,
    }
    out.set_item("lambda_chains", res.lambda_chains)?;
    out.set_item("beta_chains", res.beta_chains)?;
    out.set_item("theta_chains", res.theta_chains)?;
    out.set_item("psi_chains", res.psi_chains)?;
    out.set_item("phi_chains", res.phi_chains)?;
    Ok(out)
}

/// Bayesian Rater Agreement Dirichlet posterior sampler (Cohen's, weighted, and Fleiss' kappa).
#[pyfunction]
#[pyo3(signature = (
    counts,
    k,
    category_positions=None,
    n_levels=None,
    weight_scheme="unweighted",
    chance_scheme="cohen",
    prior_concentration=0.001,
    samples=5000,
    ci_level=0.95,
    seed=1
))]
#[allow(clippy::too_many_arguments)]
pub fn py_rater_agreement_bayesian<'py>(
    py: Python<'py>,
    counts: Vec<f64>,
    k: usize,
    category_positions: Option<Vec<f64>>,
    n_levels: Option<usize>,
    weight_scheme: &str,
    chance_scheme: &str,
    prior_concentration: f64,
    samples: usize,
    ci_level: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let ws = parse_weight_scheme(weight_scheme)?;
    let cs = parse_chance_scheme(chance_scheme)?;
    let cfg = RaterAgreementConfig {
        counts,
        k,
        category_positions,
        n_levels,
        weight_scheme: ws,
        chance_scheme: cs,
        prior_concentration,
        samples,
        ci_level,
        seed,
    };
    let res = py
        .allow_threads(move || sample_rater_agreement(&cfg))
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("kappa_draws", res.kappa_draws)?;
    out.set_item("observed_draws", res.observed_draws)?;
    out.set_item("chance_draws", res.chance_draws)?;
    out.set_item("kappa_summary", draw_summary_to_py(py, &res.kappa_summary)?)?;
    out.set_item(
        "observed_summary",
        draw_summary_to_py(py, &res.observed_summary)?,
    )?;
    out.set_item(
        "chance_summary",
        draw_summary_to_py(py, &res.chance_summary)?,
    )?;
    out.set_item("n_dropped", res.n_dropped)?;

    let em = PyDict::new(py);
    em.set_item("total_concentration", res.exact_moments.total_concentration)?;
    em.set_item("observed_mean", res.exact_moments.observed_mean)?;
    em.set_item("observed_var", res.exact_moments.observed_var)?;
    em.set_item("chance_mean", res.exact_moments.chance_mean)?;
    out.set_item("exact_moments", em)?;
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_reliability_coefficients_from_cov, m)?)?;
    m.add_function(wrap_pyfunction!(py_reliability_fit_indices, m)?)?;
    m.add_function(wrap_pyfunction!(py_reliability_cov_sample, m)?)?;
    m.add_function(wrap_pyfunction!(py_reliability_item_rest_sample, m)?)?;
    m.add_function(wrap_pyfunction!(py_reliability_omega_sample, m)?)?;
    m.add_function(wrap_pyfunction!(py_reliability_multidim_sample, m)?)?;
    m.add_function(wrap_pyfunction!(py_rater_agreement_bayesian, m)?)?;
    Ok(())
}
