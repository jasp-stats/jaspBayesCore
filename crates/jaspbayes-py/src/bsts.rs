//! PyO3 Python bindings for Bayesian Structural Time Series (`bsts`).

use std::sync::{Arc, Mutex};

use jaspbayes_core::bsts::{
    build_spike_slab_prior, durbin_koopman_mc_summary, fit_bsts_with_progress, is_ar_stationary,
    kalman_filter_and_smoother, log_upper_inc_gamma_ratio, predict_bsts, spike_slab_log_marginal,
    suggest_burn, summarize_bsts, Ar1PriorSpec, AutoArPriorSpec, BstsConfig, BstsFit,
    BstsPredictResult, BstsProgressCallback, BstsSummary, ComponentDraws, NormalPriorSpec,
    SdPriorSpec, SpikeSlabPriorSpec, SsmMatrices, StateComponentSpec,
};
use jaspbayes_core::BfError;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::to_py_err;

fn make_bsts_progress_cb(
    cb: Option<PyObject>,
) -> (Option<BstsProgressCallback>, Arc<Mutex<Option<PyErr>>>) {
    let py_err_slot: Arc<Mutex<Option<PyErr>>> = Arc::new(Mutex::new(None));
    let Some(py_cb) = cb else {
        return (None, py_err_slot);
    };
    let err_clone = Arc::clone(&py_err_slot);
    let wrapped: BstsProgressCallback = Arc::new(move |done: usize, total: usize, phase: &str| {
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

fn extract_opt_f64(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<f64>> {
    match dict.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v.extract::<f64>()?)),
        _ => Ok(None),
    }
}

fn extract_opt_bool(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<bool>> {
    match dict.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v.extract::<bool>()?)),
        _ => Ok(None),
    }
}

fn extract_opt_string(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<String>> {
    match dict.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v.extract::<String>()?)),
        _ => Ok(None),
    }
}

fn extract_opt_vec_f64(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<Vec<f64>>> {
    match dict.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(v.extract::<Vec<f64>>()?)),
        _ => Ok(None),
    }
}

fn parse_sd_prior(obj: &Bound<'_, PyAny>) -> PyResult<SdPriorSpec> {
    let d = obj.downcast::<PyDict>()?;
    let sigma_guess = extract_opt_f64(d, "sigma_guess")?
        .ok_or_else(|| PyValueError::new_err("SdPrior dict requires 'sigma_guess'"))?;
    let sample_size = extract_opt_f64(d, "sample_size")?.unwrap_or(0.01);
    let upper_limit = extract_opt_f64(d, "upper_limit")?.unwrap_or(f64::INFINITY);
    let initial_value = extract_opt_f64(d, "initial_value")?;
    let fixed = extract_opt_bool(d, "fixed")?.unwrap_or(false);
    Ok(SdPriorSpec {
        sigma_guess,
        sample_size,
        initial_value,
        fixed,
        upper_limit,
    })
}

fn extract_opt_sd_prior(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<SdPriorSpec>> {
    match dict.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(parse_sd_prior(&v)?)),
        _ => Ok(None),
    }
}

fn parse_normal_prior(obj: &Bound<'_, PyAny>) -> PyResult<NormalPriorSpec> {
    let d = obj.downcast::<PyDict>()?;
    let mu = extract_opt_f64(d, "mu")?
        .ok_or_else(|| PyValueError::new_err("NormalPrior dict requires 'mu'"))?;
    let sigma = extract_opt_f64(d, "sigma")?
        .ok_or_else(|| PyValueError::new_err("NormalPrior dict requires 'sigma'"))?;
    let initial_value = extract_opt_f64(d, "initial_value")?;
    let fixed = extract_opt_bool(d, "fixed")?.unwrap_or(false);
    Ok(NormalPriorSpec {
        mu,
        sigma,
        initial_value,
        fixed,
    })
}

fn extract_opt_normal_prior(
    dict: &Bound<'_, PyDict>,
    key: &str,
) -> PyResult<Option<NormalPriorSpec>> {
    match dict.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(parse_normal_prior(&v)?)),
        _ => Ok(None),
    }
}

fn parse_ar1_prior(obj: &Bound<'_, PyAny>) -> PyResult<Ar1PriorSpec> {
    let d = obj.downcast::<PyDict>()?;
    Ok(Ar1PriorSpec {
        mu: extract_opt_f64(d, "mu")?.unwrap_or(0.0),
        sigma: extract_opt_f64(d, "sigma")?.unwrap_or(1.0),
        force_stationary: extract_opt_bool(d, "force_stationary")?.unwrap_or(true),
        force_positive: extract_opt_bool(d, "force_positive")?.unwrap_or(false),
        initial_value: extract_opt_f64(d, "initial_value")?,
        fixed: extract_opt_bool(d, "fixed")?.unwrap_or(false),
    })
}

fn extract_opt_ar1_prior(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<Ar1PriorSpec>> {
    match dict.get_item(key)? {
        Some(v) if !v.is_none() => Ok(Some(parse_ar1_prior(&v)?)),
        _ => Ok(None),
    }
}

fn parse_component_spec(obj: &Bound<'_, PyAny>) -> PyResult<StateComponentSpec> {
    let d = obj.downcast::<PyDict>()?;
    let kind: String = d
        .get_item("type")?
        .ok_or_else(|| PyValueError::new_err("Component dict requires 'type'"))?
        .extract()?;
    let name = extract_opt_string(d, "name")?;

    match kind.as_str() {
        "local_level" | "LocalLevel" => Ok(StateComponentSpec::LocalLevel {
            name,
            sigma_prior: extract_opt_sd_prior(d, "sigma_prior")?,
            initial_state_prior: extract_opt_normal_prior(d, "initial_state_prior")?,
        }),
        "local_linear_trend" | "LocalLinearTrend" => Ok(StateComponentSpec::LocalLinearTrend {
            name,
            level_sigma_prior: extract_opt_sd_prior(d, "level_sigma_prior")?,
            slope_sigma_prior: extract_opt_sd_prior(d, "slope_sigma_prior")?,
            initial_level_prior: extract_opt_normal_prior(d, "initial_level_prior")?,
            initial_slope_prior: extract_opt_normal_prior(d, "initial_slope_prior")?,
        }),
        "semilocal_linear_trend" | "SemilocalLinearTrend" => {
            Ok(StateComponentSpec::SemilocalLinearTrend {
                name,
                level_sigma_prior: extract_opt_sd_prior(d, "level_sigma_prior")?,
                slope_sigma_prior: extract_opt_sd_prior(d, "slope_sigma_prior")?,
                slope_mean_prior: extract_opt_normal_prior(d, "slope_mean_prior")?,
                slope_ar1_prior: extract_opt_ar1_prior(d, "slope_ar1_prior")?,
                initial_level_prior: extract_opt_normal_prior(d, "initial_level_prior")?,
                initial_slope_prior: extract_opt_normal_prior(d, "initial_slope_prior")?,
            })
        }
        "seasonal" | "Seasonal" => {
            let nseasons: usize = d
                .get_item("nseasons")?
                .ok_or_else(|| PyValueError::new_err("Seasonal component requires 'nseasons'"))?
                .extract()?;
            let season_duration: usize = match d.get_item("season_duration")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => 1,
            };
            Ok(StateComponentSpec::Seasonal {
                name,
                nseasons,
                season_duration,
                sigma_prior: extract_opt_sd_prior(d, "sigma_prior")?,
                initial_state_prior: extract_opt_normal_prior(d, "initial_state_prior")?,
                initial_state_mean_vec: extract_opt_vec_f64(d, "initial_state_mean_vec")?,
            })
        }
        "ar" | "Ar" => {
            let lags: usize = match d.get_item("lags")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => 1,
            };
            Ok(StateComponentSpec::Ar {
                name,
                lags,
                sigma_prior: extract_opt_sd_prior(d, "sigma_prior")?,
                initial_state_sd: extract_opt_f64(d, "initial_state_sd")?,
            })
        }
        "auto_ar" | "AutoAr" => {
            let lags: usize = match d.get_item("lags")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => 1,
            };
            let prior = AutoArPriorSpec {
                prior_inclusion_probs: extract_opt_vec_f64(d, "prior_inclusion_probs")?,
                prior_mean: extract_opt_vec_f64(d, "prior_mean")?,
                prior_sd: extract_opt_vec_f64(d, "prior_sd")?,
                prior_df: extract_opt_f64(d, "prior_df")?.unwrap_or(1.0),
                expected_r2: extract_opt_f64(d, "expected_r2")?.unwrap_or(0.5),
                sigma_upper_limit: extract_opt_f64(d, "sigma_upper_limit")?.unwrap_or(f64::INFINITY),
                truncate_stationary: extract_opt_bool(d, "truncate_stationary")?.unwrap_or(true),
            };
            Ok(StateComponentSpec::AutoAr {
                name,
                lags,
                prior,
                initial_state_sd: extract_opt_f64(d, "initial_state_sd")?,
            })
        }
        "dynamic_regression" | "DynamicRegression" => {
            let x_dynamic: Vec<f64> = d
                .get_item("x_dynamic")?
                .ok_or_else(|| {
                    PyValueError::new_err("DynamicRegression component requires 'x_dynamic'")
                })?
                .extract()?;
            let k_dyn: usize = d
                .get_item("k_dyn")?
                .ok_or_else(|| {
                    PyValueError::new_err("DynamicRegression component requires 'k_dyn'")
                })?
                .extract()?;
            let sigma_priors = match d.get_item("sigma_priors")? {
                Some(v) if !v.is_none() => {
                    let list = v.downcast::<PyList>()?;
                    let mut out = Vec::with_capacity(list.len());
                    for item in list.iter() {
                        out.push(parse_sd_prior(&item)?);
                    }
                    Some(out)
                }
                _ => None,
            };
            Ok(StateComponentSpec::DynamicRegression {
                name,
                x_dynamic,
                k_dyn,
                sigma_priors,
                initial_state_sd: extract_opt_f64(d, "initial_state_sd")?,
            })
        }
        other => Err(PyValueError::new_err(format!(
            "Unknown BSTS component type '{other}'. Expected 'local_level', 'local_linear_trend', \
             'semilocal_linear_trend', 'seasonal', 'ar', 'auto_ar', or 'dynamic_regression'."
        ))),
    }
}

fn summary_to_py<'py>(py: Python<'py>, s: &BstsSummary) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("burn", s.burn)?;
    d.set_item("retained_draws", s.retained_draws)?;
    d.set_item("residual_sd", s.residual_sd)?;
    d.set_item("prediction_sd", s.prediction_sd)?;
    d.set_item("rsquare", s.rsquare)?;
    d.set_item("relative_gof", s.relative_gof)?;
    Ok(d)
}

fn predict_to_py<'py>(py: Python<'py>, p: &BstsPredictResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("horizon", p.horizon)?;
    d.set_item("n_draws", p.n_draws)?;
    d.set_item("distribution", &p.distribution)?;
    d.set_item("mean", &p.mean)?;
    d.set_item("median", &p.median)?;
    d.set_item("lower", &p.lower)?;
    d.set_item("upper", &p.upper)?;
    d.set_item("quantiles", (p.quantiles.0, p.quantiles.1))?;
    Ok(d)
}

fn component_draws_to_py<'py>(
    py: Python<'py>,
    cd: &ComponentDraws,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match cd {
        ComponentDraws::LocalLevel { name, sigma_level } => {
            d.set_item("type", "local_level")?;
            d.set_item("name", name)?;
            d.set_item("sigma_level", sigma_level)?;
        }
        ComponentDraws::LocalLinearTrend {
            name,
            sigma_level,
            sigma_slope,
        } => {
            d.set_item("type", "local_linear_trend")?;
            d.set_item("name", name)?;
            d.set_item("sigma_level", sigma_level)?;
            d.set_item("sigma_slope", sigma_slope)?;
        }
        ComponentDraws::SemilocalLinearTrend {
            name,
            sigma_level,
            sigma_slope,
            slope_mean,
            slope_ar1,
        } => {
            d.set_item("type", "semilocal_linear_trend")?;
            d.set_item("name", name)?;
            d.set_item("sigma_level", sigma_level)?;
            d.set_item("sigma_slope", sigma_slope)?;
            d.set_item("slope_mean", slope_mean)?;
            d.set_item("slope_ar1", slope_ar1)?;
        }
        ComponentDraws::Seasonal {
            name,
            nseasons,
            season_duration,
            sigma_seasonal,
        } => {
            d.set_item("type", "seasonal")?;
            d.set_item("name", name)?;
            d.set_item("nseasons", *nseasons)?;
            d.set_item("season_duration", *season_duration)?;
            d.set_item("sigma_seasonal", sigma_seasonal)?;
        }
        ComponentDraws::Ar {
            name,
            lags,
            ar_coefficients,
            sigma_ar,
        } => {
            d.set_item("type", "ar")?;
            d.set_item("name", name)?;
            d.set_item("lags", *lags)?;
            d.set_item("ar_coefficients", ar_coefficients)?;
            d.set_item("sigma_ar", sigma_ar)?;
        }
        ComponentDraws::AutoAr {
            name,
            lags,
            ar_coefficients,
            sigma_ar,
        } => {
            d.set_item("type", "auto_ar")?;
            d.set_item("name", name)?;
            d.set_item("lags", *lags)?;
            d.set_item("ar_coefficients", ar_coefficients)?;
            d.set_item("sigma_ar", sigma_ar)?;
        }
        ComponentDraws::DynamicRegression {
            name,
            k,
            sigma_dynamic,
            dynamic_beta,
        } => {
            d.set_item("type", "dynamic_regression")?;
            d.set_item("name", name)?;
            d.set_item("k", *k)?;
            d.set_item("sigma_dynamic", sigma_dynamic)?;
            d.set_item("dynamic_beta", dynamic_beta)?;
        }
    }
    Ok(d)
}

fn component_draws_from_py(obj: &Bound<'_, PyAny>) -> PyResult<ComponentDraws> {
    let d = obj.downcast::<PyDict>()?;
    let kind: String = d
        .get_item("type")?
        .ok_or_else(|| PyValueError::new_err("component_draws entry missing 'type'"))?
        .extract()?;
    let name: String = d
        .get_item("name")?
        .ok_or_else(|| PyValueError::new_err("component_draws entry missing 'name'"))?
        .extract()?;
    match kind.as_str() {
        "local_level" => Ok(ComponentDraws::LocalLevel {
            name,
            sigma_level: d.get_item("sigma_level")?.unwrap().extract()?,
        }),
        "local_linear_trend" => Ok(ComponentDraws::LocalLinearTrend {
            name,
            sigma_level: d.get_item("sigma_level")?.unwrap().extract()?,
            sigma_slope: d.get_item("sigma_slope")?.unwrap().extract()?,
        }),
        "semilocal_linear_trend" => Ok(ComponentDraws::SemilocalLinearTrend {
            name,
            sigma_level: d.get_item("sigma_level")?.unwrap().extract()?,
            sigma_slope: d.get_item("sigma_slope")?.unwrap().extract()?,
            slope_mean: d.get_item("slope_mean")?.unwrap().extract()?,
            slope_ar1: d.get_item("slope_ar1")?.unwrap().extract()?,
        }),
        "seasonal" => Ok(ComponentDraws::Seasonal {
            name,
            nseasons: d.get_item("nseasons")?.unwrap().extract()?,
            season_duration: d.get_item("season_duration")?.unwrap().extract()?,
            sigma_seasonal: d.get_item("sigma_seasonal")?.unwrap().extract()?,
        }),
        "ar" => Ok(ComponentDraws::Ar {
            name,
            lags: d.get_item("lags")?.unwrap().extract()?,
            ar_coefficients: d.get_item("ar_coefficients")?.unwrap().extract()?,
            sigma_ar: d.get_item("sigma_ar")?.unwrap().extract()?,
        }),
        "auto_ar" => Ok(ComponentDraws::AutoAr {
            name,
            lags: d.get_item("lags")?.unwrap().extract()?,
            ar_coefficients: d.get_item("ar_coefficients")?.unwrap().extract()?,
            sigma_ar: d.get_item("sigma_ar")?.unwrap().extract()?,
        }),
        "dynamic_regression" => Ok(ComponentDraws::DynamicRegression {
            name,
            k: d.get_item("k")?.unwrap().extract()?,
            sigma_dynamic: d.get_item("sigma_dynamic")?.unwrap().extract()?,
            dynamic_beta: d.get_item("dynamic_beta")?.unwrap().extract()?,
        }),
        other => Err(PyValueError::new_err(format!(
            "Unknown component_draws type '{other}'"
        ))),
    }
}

fn fit_from_py_dict(d: &Bound<'_, PyDict>) -> PyResult<BstsFit> {
    let n_time: usize = d.get_item("n_time")?.ok_or_else(|| PyValueError::new_err("missing n_time"))?.extract()?;
    let state_dim: usize = d.get_item("state_dim")?.ok_or_else(|| PyValueError::new_err("missing state_dim"))?.extract()?;
    let k_static: usize = d.get_item("k_static")?.ok_or_else(|| PyValueError::new_err("missing k_static"))?.extract()?;
    let niter: usize = d.get_item("niter")?.ok_or_else(|| PyValueError::new_err("missing niter"))?.extract()?;
    let requested_niter: usize = d.get_item("requested_niter")?.map(|v| v.extract()).transpose()?.unwrap_or(niter);
    let timed_out: bool = d.get_item("timed_out")?.map(|v| v.extract()).transpose()?.unwrap_or(false);
    let original_series: Vec<f64> = d.get_item("original_series")?.ok_or_else(|| PyValueError::new_err("missing original_series"))?.extract()?;
    let observed_mask: Vec<bool> = d.get_item("observed_mask")?.map(|v| v.extract()).transpose()?.unwrap_or_else(|| original_series.iter().map(|v| v.is_finite()).collect());
    let sigma_obs: Vec<f64> = d.get_item("sigma_obs")?.ok_or_else(|| PyValueError::new_err("missing sigma_obs"))?.extract()?;
    let log_likelihood: Vec<f64> = d.get_item("log_likelihood")?.ok_or_else(|| PyValueError::new_err("missing log_likelihood"))?.extract()?;
    let one_step_prediction_errors: Vec<f64> = d.get_item("one_step_prediction_errors")?.ok_or_else(|| PyValueError::new_err("missing one_step_prediction_errors"))?.extract()?;
    let beta: Vec<f64> = d.get_item("beta")?.map(|v| v.extract()).transpose()?.unwrap_or_default();
    let prior_inclusion_probabilities: Vec<f64> = d.get_item("prior_inclusion_probabilities")?.map(|v| v.extract()).transpose()?.unwrap_or_default();
    let absorbed_intercept_column: Option<usize> = match d.get_item("absorbed_intercept_column")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let final_state: Vec<f64> = d.get_item("final_state")?.ok_or_else(|| PyValueError::new_err("missing final_state"))?.extract()?;
    let suggested_burn: usize = d.get_item("suggested_burn")?.map(|v| v.extract()).transpose()?.unwrap_or(0);

    let comp_list = d
        .get_item("component_draws")?
        .ok_or_else(|| PyValueError::new_err("missing component_draws"))?;
    let comp_list = comp_list.downcast::<PyList>()?;
    let mut component_draws = Vec::with_capacity(comp_list.len());
    for item in comp_list.iter() {
        component_draws.push(component_draws_from_py(&item)?);
    }

    Ok(BstsFit {
        n_time,
        state_dim,
        k_static,
        niter,
        requested_niter,
        timed_out,
        original_series,
        observed_mask,
        sigma_obs,
        log_likelihood,
        one_step_prediction_errors,
        state_contributions: Vec::new(),
        beta,
        prior_inclusion_probabilities,
        absorbed_intercept_column,
        final_state,
        component_draws,
        suggested_burn,
    })
}

fn fit_to_py<'py>(
    py: Python<'py>,
    fit: &BstsFit,
    summary: Option<&BstsSummary>,
    prediction: Option<&BstsPredictResult>,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("n_time", fit.n_time)?;
    out.set_item("state_dim", fit.state_dim)?;
    out.set_item("k_static", fit.k_static)?;
    out.set_item("niter", fit.niter)?;
    out.set_item("requested_niter", fit.requested_niter)?;
    out.set_item("timed_out", fit.timed_out)?;
    out.set_item("original_series", &fit.original_series)?;
    out.set_item("observed_mask", &fit.observed_mask)?;
    out.set_item("sigma_obs", &fit.sigma_obs)?;
    out.set_item("log_likelihood", &fit.log_likelihood)?;
    out.set_item("one_step_prediction_errors", &fit.one_step_prediction_errors)?;
    out.set_item("beta", &fit.beta)?;
    out.set_item(
        "prior_inclusion_probabilities",
        &fit.prior_inclusion_probabilities,
    )?;
    out.set_item("absorbed_intercept_column", fit.absorbed_intercept_column)?;
    out.set_item("final_state", &fit.final_state)?;
    out.set_item("suggested_burn", fit.suggested_burn)?;

    let contribs = PyList::empty(py);
    let contrib_names = PyList::empty(py);
    for (name, vals) in &fit.state_contributions {
        contribs.append((name.as_str(), vals))?;
        contrib_names.append(name.as_str())?;
    }
    out.set_item("state_contributions", contribs)?;
    out.set_item("state_contribution_names", contrib_names)?;

    let comp_list = PyList::empty(py);
    for cd in &fit.component_draws {
        comp_list.append(component_draws_to_py(py, cd)?)?;
    }
    out.set_item("component_draws", comp_list)?;

    if let Some(s) = summary {
        out.set_item("summary", summary_to_py(py, s)?)?;
    }
    if let Some(p) = prediction {
        out.set_item("prediction", predict_to_py(py, p)?)?;
    }
    Ok(out)
}

/// Fit a Gaussian Bayesian Structural Time Series (BSTS) model with exact Durbin-Koopman
/// simulation smoothing, conjugate / collapsed SSVS Gibbs sampling, and optional $h$-step forecasting.
#[pyfunction]
#[pyo3(signature = (
    y,
    components,
    x_static=None,
    k_static=0,
    static_col_names=None,
    niter=1000,
    seed=42,
    timeout_seconds=None,
    expected_model_size=1.0,
    expected_r2=0.5,
    prior_df=0.01,
    prior_information_weight=0.01,
    diagonal_shrinkage=0.5,
    sigma_upper_limit=None,
    prior_inclusion_probabilities=None,
    prior_mean=None,
    sigma_obs_prior=None,
    remove_intercept_ambiguity=true,
    horizon=0,
    burn=None,
    quantiles=(0.025, 0.975),
    new_x_static=None,
    new_x_dynamic=None,
    progress_callback=None
))]
#[allow(clippy::too_many_arguments)]
pub fn py_fit_bsts<'py>(
    py: Python<'py>,
    y: Vec<Option<f64>>,
    components: &Bound<'py, PyList>,
    x_static: Option<Vec<f64>>,
    k_static: usize,
    static_col_names: Option<Vec<String>>,
    niter: usize,
    seed: u64,
    timeout_seconds: Option<f64>,
    expected_model_size: f64,
    expected_r2: f64,
    prior_df: f64,
    prior_information_weight: f64,
    diagonal_shrinkage: f64,
    sigma_upper_limit: Option<f64>,
    prior_inclusion_probabilities: Option<Vec<f64>>,
    prior_mean: Option<Vec<f64>>,
    sigma_obs_prior: Option<&Bound<'py, PyAny>>,
    remove_intercept_ambiguity: bool,
    horizon: usize,
    burn: Option<usize>,
    quantiles: (f64, f64),
    new_x_static: Option<Vec<f64>>,
    new_x_dynamic: Option<Vec<f64>>,
    progress_callback: Option<PyObject>,
) -> PyResult<Bound<'py, PyDict>> {
    let y_f64: Vec<f64> = y.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    let mut comp_specs = Vec::with_capacity(components.len());
    for item in components.iter() {
        comp_specs.push(parse_component_spec(&item)?);
    }
    let obs_prior = match sigma_obs_prior {
        Some(obj) if !obj.is_none() => Some(parse_sd_prior(obj)?),
        _ => None,
    };

    let cfg = BstsConfig {
        y: y_f64,
        components: comp_specs,
        x_static,
        k_static,
        static_col_names,
        sigma_obs_prior: obs_prior,
        spike_slab_prior: SpikeSlabPriorSpec {
            expected_model_size,
            expected_r2,
            prior_df,
            prior_information_weight,
            diagonal_shrinkage,
            sigma_upper_limit,
            prior_inclusion_probabilities,
            prior_mean,
            max_flips: None,
        },
        niter,
        seed,
        timeout_seconds,
        remove_intercept_ambiguity,
    };

    let (cb, err_slot) = make_bsts_progress_cb(progress_callback);
    let fit_res = py.allow_threads(move || fit_bsts_with_progress(&cfg, cb));

    let fit = match fit_res {
        Ok(f) => f,
        Err(BfError::Cancelled) => {
            if let Ok(mut guard) = err_slot.lock() {
                if let Some(err) = guard.take() {
                    return Err(err);
                }
            }
            return Err(PyValueError::new_err("Analysis cancelled"));
        }
        Err(e) => return Err(to_py_err(e)),
    };

    let resolved_burn = burn.unwrap_or(fit.suggested_burn).min(fit.niter.saturating_sub(1));
    let summary = if fit.niter > 0 {
        Some(summarize_bsts(&fit, resolved_burn).map_err(to_py_err)?)
    } else {
        None
    };
    let prediction = if horizon > 0 {
        let p = py
            .allow_threads(|| {
                predict_bsts(
                    &fit,
                    horizon,
                    resolved_burn,
                    quantiles,
                    seed.wrapping_add(1_000_003),
                    new_x_static.as_deref(),
                    new_x_dynamic.as_deref(),
                )
            })
            .map_err(to_py_err)?;
        Some(p)
    } else {
        None
    };

    fit_to_py(py, &fit, summary.as_ref(), prediction.as_ref())
}

/// Forecast `horizon >= 1` future time steps from a fitted BSTS dict returned by `py_fit_bsts`.
#[pyfunction]
#[pyo3(signature = (
    fit_dict,
    horizon=1,
    burn=None,
    quantiles=(0.025, 0.975),
    seed=42,
    new_x_static=None,
    new_x_dynamic=None
))]
#[allow(clippy::too_many_arguments)]
pub fn py_predict_bsts<'py>(
    py: Python<'py>,
    fit_dict: &Bound<'py, PyDict>,
    horizon: usize,
    burn: Option<usize>,
    quantiles: (f64, f64),
    seed: u64,
    new_x_static: Option<Vec<f64>>,
    new_x_dynamic: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let fit = fit_from_py_dict(fit_dict)?;
    let resolved_burn = burn.unwrap_or(fit.suggested_burn);
    let pred = py
        .allow_threads(|| {
            predict_bsts(
                &fit,
                horizon,
                resolved_burn,
                quantiles,
                seed,
                new_x_static.as_deref(),
                new_x_dynamic.as_deref(),
            )
        })
        .map_err(to_py_err)?;
    predict_to_py(py, &pred)
}

/// Compute `bsts::summary.bsts` metrics from a fitted BSTS dict and chosen `burn`.
#[pyfunction]
#[pyo3(signature = (fit_dict, burn=None))]
pub fn py_summarize_bsts<'py>(
    py: Python<'py>,
    fit_dict: &Bound<'py, PyDict>,
    burn: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let fit = fit_from_py_dict(fit_dict)?;
    let resolved_burn = burn.unwrap_or(fit.suggested_burn);
    let s = summarize_bsts(&fit, resolved_burn).map_err(to_py_err)?;
    summary_to_py(py, &s)
}

/// Exact `Boom::SuggestBurnLogLikelihood` / `bsts::SuggestBurn` helper.
#[pyfunction]
#[pyo3(signature = (log_likelihood, proportion=0.1))]
pub fn py_bsts_suggest_burn(log_likelihood: Vec<f64>, proportion: f64) -> usize {
    suggest_burn(&log_likelihood, proportion)
}

#[allow(clippy::too_many_arguments)]
fn build_ssm_from_py(
    n_time: usize,
    state_dim: usize,
    h: f64,
    a0: &[f64],
    p0: &[f64],
    z: &[f64],
    t_mat: &[f64],
    rqr: &[f64],
    z_time_varying: bool,
    t_time_varying: bool,
    q_time_varying: bool,
) -> PyResult<SsmMatrices> {
    SsmMatrices::from_flat(
        n_time,
        state_dim,
        h,
        a0,
        p0,
        z,
        t_mat,
        rqr,
        z_time_varying,
        t_time_varying,
        q_time_varying,
    )
    .map_err(to_py_err)
}

/// Deterministic univariate Kalman filter + exact RTS smoother for linear-Gaussian SSMs.
#[pyfunction]
#[pyo3(signature = (
    y,
    state_dim,
    h,
    a0,
    p0,
    z,
    t_mat,
    rqr,
    z_time_varying=false,
    t_time_varying=false,
    q_time_varying=false
))]
#[allow(clippy::too_many_arguments)]
pub fn py_bsts_kalman_filter<'py>(
    py: Python<'py>,
    y: Vec<Option<f64>>,
    state_dim: usize,
    h: f64,
    a0: Vec<f64>,
    p0: Vec<f64>,
    z: Vec<f64>,
    t_mat: Vec<f64>,
    rqr: Vec<f64>,
    z_time_varying: bool,
    t_time_varying: bool,
    q_time_varying: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let y_f64: Vec<f64> = y.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    let ssm = build_ssm_from_py(
        y_f64.len(),
        state_dim,
        h,
        &a0,
        &p0,
        &z,
        &t_mat,
        &rqr,
        z_time_varying,
        t_time_varying,
        q_time_varying,
    )?;
    let res = py
        .allow_threads(|| kalman_filter_and_smoother(&ssm, &y_f64))
        .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("state_dim", res.state_dim)?;
    d.set_item("n_time", res.n_time)?;
    d.set_item("log_likelihood", res.log_likelihood)?;
    d.set_item("one_step_errors", res.one_step_errors)?;
    d.set_item("innovation_variances", res.innovation_variances)?;
    d.set_item("predicted_means", res.predicted_means)?;
    d.set_item("filtered_means", res.filtered_means)?;
    d.set_item("smoothed_means", res.smoothed_means)?;
    d.set_item("smoothed_variances", res.smoothed_variances)?;
    d.set_item("smoothed_covs", res.smoothed_covs)?;
    Ok(d)
}

/// Draw `n_draws` independent Durbin-Koopman (2002) simulation smoother trajectories
/// and return their empirical mean and marginal variance (`T * state_dim`).
#[pyfunction]
#[pyo3(signature = (
    y,
    state_dim,
    h,
    a0,
    p0,
    z,
    t_mat,
    rqr,
    n_draws=5000,
    seed=42,
    z_time_varying=false,
    t_time_varying=false,
    q_time_varying=false
))]
#[allow(clippy::too_many_arguments)]
pub fn py_bsts_dk_sample<'py>(
    py: Python<'py>,
    y: Vec<Option<f64>>,
    state_dim: usize,
    h: f64,
    a0: Vec<f64>,
    p0: Vec<f64>,
    z: Vec<f64>,
    t_mat: Vec<f64>,
    rqr: Vec<f64>,
    n_draws: usize,
    seed: u64,
    z_time_varying: bool,
    t_time_varying: bool,
    q_time_varying: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if n_draws == 0 {
        return Err(PyValueError::new_err("n_draws must be >= 1"));
    }
    let y_f64: Vec<f64> = y.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    let n_time = y_f64.len();
    let ssm = build_ssm_from_py(
        n_time,
        state_dim,
        h,
        &a0,
        &p0,
        &z,
        &t_mat,
        &rqr,
        z_time_varying,
        t_time_varying,
        q_time_varying,
    )?;

    let (means, vars) = py
        .allow_threads(|| durbin_koopman_mc_summary(&ssm, &y_f64, n_draws, seed))
        .map_err(to_py_err)?;

    let d = PyDict::new(py);
    d.set_item("mc_means", means)?;
    d.set_item("mc_variances", vars)?;
    Ok(d)
}

/// Exact deterministic collapsed Zellner / diagonal-shrunk spike-and-slab log marginal likelihood.
#[pyfunction]
#[pyo3(signature = (
    x_flat,
    n_total,
    k,
    y_obs,
    observed,
    sdy,
    active,
    expected_r2=0.5,
    prior_df=0.01,
    prior_information_weight=0.01,
    diagonal_shrinkage=0.5,
    sigma_upper_limit=None,
    prior_mean=None
))]
#[allow(clippy::too_many_arguments)]
pub fn py_bsts_spike_slab_log_marginal<'py>(
    py: Python<'py>,
    x_flat: Vec<f64>,
    n_total: usize,
    k: usize,
    y_obs: Vec<f64>,
    observed: Vec<bool>,
    sdy: f64,
    active: Vec<usize>,
    expected_r2: f64,
    prior_df: f64,
    prior_information_weight: f64,
    diagonal_shrinkage: f64,
    sigma_upper_limit: Option<f64>,
    prior_mean: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let spec = SpikeSlabPriorSpec {
        expected_model_size: 1.0,
        expected_r2,
        prior_df,
        prior_information_weight,
        diagonal_shrinkage,
        sigma_upper_limit,
        prior_inclusion_probabilities: None,
        prior_mean,
        max_flips: None,
    };
    let compiled =
        build_spike_slab_prior(&x_flat, n_total, k, &observed, sdy, &spec).map_err(to_py_err)?;
    let out = spike_slab_log_marginal(&compiled, &y_obs, &active).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("log_marginal_likelihood", out.log_marginal_likelihood)?;
    d.set_item("post_mean", out.post_mean)?;
    d.set_item("post_ss", out.post_ss)?;
    d.set_item("log_det_prior_prec", out.log_det_prior_prec)?;
    d.set_item("log_det_post_prec", out.log_det_post_prec)?;
    let mut omega_inv_flat = Vec::with_capacity(k * k);
    for i in 0..k {
        for j in 0..k {
            omega_inv_flat.push(compiled.omega_inv[(i, j)]);
        }
    }
    d.set_item("omega_inv", omega_inv_flat)?;
    Ok(d)
}

/// Exact Schur-Cohn / backward Levinson-Durbin AR(p) stationarity check.
#[pyfunction]
pub fn py_bsts_ar_is_stationary(phi: Vec<f64>) -> bool {
    is_ar_stationary(&phi)
}

/// Exact tail-safe `ln Q(a, x) = ln(Gamma(a, x) / Gamma(a))` helper.
#[pyfunction]
pub fn py_bsts_log_upper_inc_gamma_ratio(a: f64, x: f64) -> f64 {
    log_upper_inc_gamma_ratio(a, x)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_fit_bsts, m)?)?;
    m.add_function(wrap_pyfunction!(py_predict_bsts, m)?)?;
    m.add_function(wrap_pyfunction!(py_summarize_bsts, m)?)?;
    m.add_function(wrap_pyfunction!(py_bsts_suggest_burn, m)?)?;
    m.add_function(wrap_pyfunction!(py_bsts_kalman_filter, m)?)?;
    m.add_function(wrap_pyfunction!(py_bsts_dk_sample, m)?)?;
    m.add_function(wrap_pyfunction!(py_bsts_spike_slab_log_marginal, m)?)?;
    m.add_function(wrap_pyfunction!(py_bsts_ar_is_stationary, m)?)?;
    m.add_function(wrap_pyfunction!(py_bsts_log_upper_inc_gamma_ratio, m)?)?;
    Ok(())
}
