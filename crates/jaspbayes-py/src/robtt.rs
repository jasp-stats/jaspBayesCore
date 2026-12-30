//! PyO3 Python bindings for Chapter 13 — Robust Bayesian Model-Averaged T-Test (`RoBTT`).

use jaspbayes_core::mixed::diagnostics::ParamDiagnosticSummary;
use jaspbayes_core::posterior::PosteriorDrawSummary;
use jaspbayes_core::robtt::{
    fit_robtt_ensemble, fit_robtt_model, meng_wong_iterate, BridgeMethod, CompiledRobttModel,
    ConstrainedParams, LikelihoodFamily, ParamBounds, PriorSpec, RobttData, RobttDataInput,
    RobttEnsembleResult, RobttModelFit, RobttModelSpec, RobttSamplerConfig,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::to_py_err;

// ---------------------------------------------------------------------------
// Python Input Parsers
// ---------------------------------------------------------------------------

fn parse_bounds_pair(
    bounds_type: Option<[i32; 2]>,
    bounds: Option<[f64; 2]>,
) -> PyResult<([i32; 2], [f64; 2])> {
    match (bounds_type, bounds) {
        (Some(bt), Some(b)) => Ok((bt, b)),
        (None, Some([lo, hi])) => {
            let bt = [
                if lo.is_finite() { 1 } else { 0 },
                if hi.is_finite() { 1 } else { 0 },
            ];
            let b = [
                if lo.is_finite() { lo } else { 999.0 },
                if hi.is_finite() { hi } else { 999.0 },
            ];
            Ok((bt, b))
        }
        _ => Ok(([0, 0], [999.0, 999.0])),
    }
}

fn parse_prior_type_and_params(
    prior_type_obj: &Bound<'_, PyAny>,
    params_obj: Option<&Bound<'_, PyAny>>,
    bounds_type: [i32; 2],
    bounds: [f64; 2],
) -> PyResult<PriorSpec> {
    // Extract numeric code or canonical string name
    let (code_opt, name_opt): (Option<i32>, Option<String>) =
        if let Ok(code) = prior_type_obj.extract::<i32>() {
            (Some(code), None)
        } else if let Ok(s) = prior_type_obj.extract::<String>() {
            (None, Some(s))
        } else {
            return Err(PyValueError::new_err(
                "prior_type must be an integer Stan code or a distribution name string.",
            ));
        };

    // Extract parameter vector from list OR named dict
    let params: Vec<f64> = if let Some(pobj) = params_obj {
        if pobj.is_none() {
            Vec::new()
        } else if let Ok(v) = pobj.extract::<Vec<f64>>() {
            v
        } else if let Ok(d) = pobj.downcast::<PyDict>() {
            let get_f = |keys: &[&str]| -> Option<f64> {
                for &k in keys {
                    if let Ok(Some(val)) = d.get_item(k) {
                        if let Ok(f) = val.extract::<f64>() {
                            return Some(f);
                        }
                    }
                }
                None
            };
            let canonical = match (code_opt, name_opt.as_deref()) {
                (Some(0), _) => "point",
                (Some(1), _) => "normal",
                (Some(2), _) => "lognormal",
                (Some(3), _) => "cauchy",
                (Some(4), _) => "t",
                (Some(5), _) => "gamma",
                (Some(6), _) => "invgamma",
                (Some(7), _) => "uniform",
                (Some(8), _) => "beta",
                (Some(9), _) => "exp",
                (Some(98), _) => "jeffreys_mu",
                (Some(99), _) => "jeffreys_sigma2",
                (None, Some(s)) => s,
                _ => "",
            }
            .to_ascii_lowercase();
            match canonical.as_str() {
                "point" | "spike" => vec![get_f(&["location", "value", "x"]).ok_or_else(|| {
                    PyValueError::new_err("Point prior requires 'location' parameter.")
                })?],
                "normal" | "norm" => vec![
                    get_f(&["mean", "location", "mu"]).ok_or_else(|| {
                        PyValueError::new_err("Normal prior requires 'mean' parameter.")
                    })?,
                    get_f(&["sd", "scale", "sigma"]).ok_or_else(|| {
                        PyValueError::new_err("Normal prior requires 'sd' parameter.")
                    })?,
                ],
                "lognormal" | "lnorm" | "log_normal" => vec![
                    get_f(&["meanlog", "mean", "location"]).ok_or_else(|| {
                        PyValueError::new_err("LogNormal prior requires 'meanlog' parameter.")
                    })?,
                    get_f(&["sdlog", "sd", "scale"]).ok_or_else(|| {
                        PyValueError::new_err("LogNormal prior requires 'sdlog' parameter.")
                    })?,
                ],
                "cauchy" => vec![
                    get_f(&["location", "mean", "x0"]).ok_or_else(|| {
                        PyValueError::new_err("Cauchy prior requires 'location' parameter.")
                    })?,
                    get_f(&["scale", "sd", "gamma"]).ok_or_else(|| {
                        PyValueError::new_err("Cauchy prior requires 'scale' parameter.")
                    })?,
                ],
                "t" | "student_t" | "student-t" | "studentt" => vec![
                    get_f(&["df", "nu"]).ok_or_else(|| {
                        PyValueError::new_err("StudentT prior requires 'df' parameter.")
                    })?,
                    get_f(&["location", "mean"]).unwrap_or(0.0),
                    get_f(&["scale", "sd"]).unwrap_or(1.0),
                ],
                "gamma" => vec![
                    get_f(&["shape", "alpha"]).ok_or_else(|| {
                        PyValueError::new_err("Gamma prior requires 'shape' parameter.")
                    })?,
                    get_f(&["rate", "beta"]).ok_or_else(|| {
                        PyValueError::new_err("Gamma prior requires 'rate' parameter.")
                    })?,
                ],
                "invgamma" | "inv_gamma" | "inv-gamma" | "inverse_gamma" | "inverse-gamma" => vec![
                    get_f(&["shape", "alpha"]).ok_or_else(|| {
                        PyValueError::new_err("InvGamma prior requires 'shape' parameter.")
                    })?,
                    get_f(&["scale", "beta"]).ok_or_else(|| {
                        PyValueError::new_err("InvGamma prior requires 'scale' parameter.")
                    })?,
                ],
                "uniform" | "unif" => vec![
                    get_f(&["a", "lower", "min"]).ok_or_else(|| {
                        PyValueError::new_err("Uniform prior requires 'a' parameter.")
                    })?,
                    get_f(&["b", "upper", "max"]).ok_or_else(|| {
                        PyValueError::new_err("Uniform prior requires 'b' parameter.")
                    })?,
                ],
                "beta" => vec![
                    get_f(&["alpha", "a", "shape1"]).ok_or_else(|| {
                        PyValueError::new_err("Beta prior requires 'alpha' parameter.")
                    })?,
                    get_f(&["beta", "b", "shape2"]).ok_or_else(|| {
                        PyValueError::new_err("Beta prior requires 'beta' parameter.")
                    })?,
                ],
                "exp" | "exponential" => vec![get_f(&["rate", "lambda"]).ok_or_else(|| {
                    PyValueError::new_err("Exponential prior requires 'rate' parameter.")
                })?],
                "jeffreys_mu" | "jeffreys-mu" | "jeffreysmu" | "jeffreys_sigma2"
                | "jeffreys-sigma2" | "jeffreys_sigma" | "jeffreyssigma2" => Vec::new(),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "Unsupported prior distribution '{other}'."
                    )))
                }
            }
        } else {
            return Err(PyValueError::new_err(
                "Prior params must be a list of floats or a parameter dictionary.",
            ));
        }
    } else {
        Vec::new()
    };

    if let Some(code) = code_opt {
        PriorSpec::from_stan_code(code, &params, bounds_type, bounds).map_err(to_py_err)
    } else {
        PriorSpec::from_name(name_opt.as_deref().unwrap_or(""), &params, bounds_type, bounds)
            .map_err(to_py_err)
    }
}

fn parse_prior_obj(obj: &Bound<'_, PyAny>) -> PyResult<Option<PriorSpec>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(s) = obj.extract::<String>() {
        let low = s.to_ascii_lowercase();
        if low == "none" {
            return Ok(None);
        }
        return PriorSpec::from_name(&s, &[], [0, 0], [999.0, 999.0])
            .map(Some)
            .map_err(to_py_err);
    }
    let d = obj.downcast::<PyDict>().map_err(|_| {
        PyValueError::new_err("Prior specification must be None, a string, or a dict.")
    })?;

    let ptype = d
        .get_item("prior_type")?
        .or(d.get_item("distribution")?)
        .or(d.get_item("type")?)
        .ok_or_else(|| {
            PyValueError::new_err("Prior dict must contain 'prior_type' or 'distribution'.")
        })?;

    if let Ok(s) = ptype.extract::<String>() {
        if s.eq_ignore_ascii_case("none") {
            return Ok(None);
        }
    }

    let params_obj = d.get_item("params")?.or(d.get_item("parameters")?);

    // Parse bounds via (bounds_type, bounds) OR truncation=[lo, hi] / {lower, upper}
    let (bt, b) = if let Some(bt_obj) = d.get_item("bounds_type")? {
        let bt_v: [i32; 2] = bt_obj.extract()?;
        let b_v: [f64; 2] = match d.get_item("bounds")? {
            Some(bo) => bo.extract()?,
            None => [999.0, 999.0],
        };
        (bt_v, b_v)
    } else if let Some(trunc_obj) = d.get_item("truncation")?.or(d.get_item("bounds")?) {
        if trunc_obj.is_none() {
            ([0, 0], [999.0, 999.0])
        } else if let Ok([lo, hi]) = trunc_obj.extract::<[f64; 2]>() {
            ParamBounds::from_opt_bounds(lo, hi)
                .map_err(to_py_err)?
                .to_stan()
        } else if let Ok(td) = trunc_obj.downcast::<PyDict>() {
            let lo = td
                .get_item("lower")?
                .and_then(|v| v.extract::<Option<f64>>().ok().flatten())
                .unwrap_or(f64::NEG_INFINITY);
            let hi = td
                .get_item("upper")?
                .and_then(|v| v.extract::<Option<f64>>().ok().flatten())
                .unwrap_or(f64::INFINITY);
            ParamBounds::from_opt_bounds(lo, hi)
                .map_err(to_py_err)?
                .to_stan()
        } else {
            return Err(PyValueError::new_err(
                "Prior truncation/bounds must be [lower, upper] or {'lower': ..., 'upper': ...}.",
            ));
        }
    } else {
        ([0, 0], [999.0, 999.0])
    };

    parse_prior_type_and_params(&ptype, params_obj.as_ref(), bt, b).map(Some)
}

fn parse_model_spec(
    d: &Bound<'_, PyDict>,
    override_likelihood: Option<&str>,
) -> PyResult<RobttModelSpec> {
    let lik_str: String = match override_likelihood {
        Some(s) => s.to_string(),
        None => d
            .get_item("likelihood")?
            .or(d.get_item("family")?)
            .map(|v| v.extract::<String>())
            .transpose()?
            .unwrap_or_else(|| "normal".to_string()),
    };
    let likelihood = LikelihoodFamily::from_name(&lik_str).map_err(to_py_err)?;

    let prior_mu = match d.get_item("prior_mu")? {
        Some(v) => parse_prior_obj(&v)?.unwrap_or(PriorSpec::JeffreysMu),
        None => PriorSpec::JeffreysMu,
    };
    let prior_sigma2 = match d.get_item("prior_sigma2")? {
        Some(v) => parse_prior_obj(&v)?.unwrap_or(PriorSpec::JeffreysSigma2),
        None => PriorSpec::JeffreysSigma2,
    };
    let prior_delta = match d.get_item("prior_delta")? {
        Some(v) => parse_prior_obj(&v)?.unwrap_or(PriorSpec::Point { location: 0.0 }),
        None => PriorSpec::Point { location: 0.0 },
    };
    let prior_rho = match d.get_item("prior_rho")? {
        Some(v) => parse_prior_obj(&v)?.unwrap_or(PriorSpec::Point { location: 0.5 }),
        None => PriorSpec::Point { location: 0.5 },
    };
    let prior_nu = match d.get_item("prior_nu")? {
        Some(v) => parse_prior_obj(&v)?,
        None => None,
    };

    let prior_weight: f64 = d
        .get_item("prior_weight")?
        .or(d.get_item("prior_weights")?)
        .map(|v| v.extract::<f64>())
        .transpose()?
        .unwrap_or(1.0);

    let is_delta_null: bool = d
        .get_item("is_delta_null")?
        .map(|v| v.extract::<bool>())
        .transpose()?
        .unwrap_or_else(|| prior_delta.is_point());
    let is_rho_null: bool = d
        .get_item("is_rho_null")?
        .map(|v| v.extract::<bool>())
        .transpose()?
        .unwrap_or_else(|| prior_rho.is_point());
    let is_nu_null: bool = d
        .get_item("is_nu_null")?
        .map(|v| v.extract::<bool>())
        .transpose()?
        .unwrap_or_else(|| likelihood != LikelihoodFamily::StudentT || prior_nu.is_none());

    let name: Option<String> = d
        .get_item("name")?
        .and_then(|v| v.extract::<Option<String>>().ok().flatten());

    Ok(RobttModelSpec {
        name,
        likelihood,
        prior_mu,
        prior_sigma2,
        prior_delta,
        prior_rho,
        prior_nu,
        prior_weight,
        is_delta_null,
        is_rho_null,
        is_nu_null,
    })
}

fn parse_data_dict(d: &Bound<'_, PyDict>) -> PyResult<RobttData> {
    let parse_trunc = |key: &str| -> PyResult<Option<(f64, f64)>> {
        match d.get_item(key)? {
            None => Ok(None),
            Some(v) if v.is_none() => Ok(None),
            Some(v) => {
                let pair: [f64; 2] = v.extract()?;
                Ok(Some((pair[0], pair[1])))
            }
        }
    };

    let (trunc1, trunc2) = if let Some(t_common) = parse_trunc("trunc")? {
        (Some(t_common), Some(t_common))
    } else {
        (parse_trunc("trunc1")?, parse_trunc("trunc2")?)
    };

    let x1_opt: Option<Vec<f64>> = d
        .get_item("x1")?
        .and_then(|v| if v.is_none() { None } else { Some(v.extract()) })
        .transpose()?;
    let x2_opt: Option<Vec<f64>> = d
        .get_item("x2")?
        .and_then(|v| if v.is_none() { None } else { Some(v.extract()) })
        .transpose()?;

    if let (Some(x1), Some(x2)) = (x1_opt, x2_opt) {
        return Ok(RobttData {
            input: RobttDataInput::Raw { x1, x2 },
            trunc1,
            trunc2,
        });
    }

    // Summary statistics mode
    let mean_pair: Option<[f64; 2]> = d
        .get_item("mean_i")?
        .and_then(|v| if v.is_none() { None } else { Some(v.extract()) })
        .transpose()?;
    let sd_pair: Option<[f64; 2]> = d
        .get_item("sd_i")?
        .and_then(|v| if v.is_none() { None } else { Some(v.extract()) })
        .transpose()?;

    let (mean1, mean2) = if let Some([m1, m2]) = mean_pair {
        (m1, m2)
    } else {
        let m1: f64 = d
            .get_item("mean1")?
            .ok_or_else(|| PyValueError::new_err("data_dict requires x1/x2 or mean1/mean2."))?
            .extract()?;
        let m2: f64 = d
            .get_item("mean2")?
            .ok_or_else(|| PyValueError::new_err("data_dict requires x1/x2 or mean1/mean2."))?
            .extract()?;
        (m1, m2)
    };
    let (sd1, sd2) = if let Some([s1, s2]) = sd_pair {
        (s1, s2)
    } else {
        let s1: f64 = d
            .get_item("sd1")?
            .ok_or_else(|| PyValueError::new_err("Summary data_dict requires sd1/sd2."))?
            .extract()?;
        let s2: f64 = d
            .get_item("sd2")?
            .ok_or_else(|| PyValueError::new_err("Summary data_dict requires sd1/sd2."))?
            .extract()?;
        (s1, s2)
    };
    let n1: usize = d
        .get_item("n1")?
        .or(d.get_item("N1")?)
        .ok_or_else(|| PyValueError::new_err("Summary data_dict requires n1/n2."))?
        .extract()?;
    let n2: usize = d
        .get_item("n2")?
        .or(d.get_item("N2")?)
        .ok_or_else(|| PyValueError::new_err("Summary data_dict requires n1/n2."))?
        .extract()?;

    Ok(RobttData {
        input: RobttDataInput::Summary {
            mean1,
            mean2,
            sd1,
            sd2,
            n1,
            n2,
        },
        trunc1,
        trunc2,
    })
}

// ---------------------------------------------------------------------------
// Python Output Converters
// ---------------------------------------------------------------------------

fn constrained_to_py<'py>(py: Python<'py>, c: &ConstrainedParams) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("mu", c.mu)?;
    d.set_item("sigma2", c.sigma2)?;
    d.set_item("delta", c.delta)?;
    d.set_item("rho", c.rho)?;
    d.set_item("nu_p", c.nu_p)?;
    d.set_item("nu", c.nu)?;
    d.set_item("mu1", c.mu1)?;
    d.set_item("mu2", c.mu2)?;
    d.set_item("sigma1", c.sigma1)?;
    d.set_item("sigma2_grp", c.sigma2_grp)?;
    d.set_item("pooled_sigma", c.pooled_sigma)?;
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

fn param_diag_to_py<'py>(
    py: Python<'py>,
    p: &ParamDiagnosticSummary,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &p.name)?;
    d.set_item("mean", p.mean)?;
    d.set_item("sd", p.sd)?;
    d.set_item("median", p.median)?;
    d.set_item("mad_sd", p.mad_sd)?;
    d.set_item("ci_lower", p.ci_lower)?;
    d.set_item("ci_upper", p.ci_upper)?;
    d.set_item("hpd_lower", p.hpd_lower)?;
    d.set_item("hpd_upper", p.hpd_upper)?;
    d.set_item("rhat", p.rhat)?;
    d.set_item("ess_bulk", p.ess_bulk)?;
    d.set_item("ess_tail", p.ess_tail)?;
    Ok(d)
}

fn model_fit_to_py<'py>(py: Python<'py>, fit: &RobttModelFit) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("name", &fit.name)?;
    out.set_item("likelihood", &fit.likelihood)?;
    out.set_item("dim", fit.dim)?;
    out.set_item("chains", fit.chains)?;
    out.set_item("draws_per_chain", fit.draws_per_chain)?;
    out.set_item("log_ml", fit.bridge.log_ml)?;
    out.set_item("re2", fit.bridge.re2)?;
    out.set_item("cv", fit.bridge.cv)?;
    out.set_item("bridge_n_iter", fit.bridge.n_iter)?;
    out.set_item("bridge_converged", fit.bridge.converged)?;
    out.set_item("bridge_method", fit.bridge.method.as_str())?;
    out.set_item("rhat_max", fit.rhat_max)?;
    out.set_item("ess_min", fit.ess_min)?;
    out.set_item("ess_tail_min", fit.ess_tail_min)?;
    out.set_item("divergences", fit.divergences)?;
    out.set_item("max_treedepth_hits", fit.max_treedepth_hits)?;
    out.set_item("bfmi_min", fit.bfmi_min)?;
    out.set_item("converged", fit.converged)?;

    let ps_list = PyList::empty(py);
    for p in &fit.param_summaries {
        ps_list.append(param_diag_to_py(py, p)?)?;
    }
    out.set_item("param_summaries", ps_list)?;

    let draws = PyDict::new(py);
    draws.set_item("mu", &fit.mu_draws)?;
    draws.set_item("sigma2", &fit.sigma2_draws)?;
    draws.set_item("delta", &fit.delta_draws)?;
    draws.set_item("rho", &fit.rho_draws)?;
    draws.set_item("nu", &fit.nu_draws)?;
    draws.set_item("mu1", &fit.mu1_draws)?;
    draws.set_item("mu2", &fit.mu2_draws)?;
    draws.set_item("sigma1", &fit.sigma1_draws)?;
    draws.set_item("sigma2_grp", &fit.sigma2_grp_draws)?;
    draws.set_item("pooled_sigma", &fit.pooled_sigma_draws)?;
    out.set_item("draws", draws)?;
    out.set_item("chains_u", &fit.chains_u)?;
    Ok(out)
}

fn ensemble_to_py<'py>(py: Python<'py>, res: &RobttEnsembleResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("n_truncated_removed", res.n_truncated_removed)?;

    let models_list = PyList::empty(py);
    for m in &res.models {
        let md = PyDict::new(py);
        md.set_item("index", m.index)?;
        md.set_item("name", &m.name)?;
        md.set_item("likelihood", &m.likelihood)?;
        md.set_item("dim", m.dim)?;
        md.set_item("prior_weight", m.prior_weight)?;
        md.set_item("prior_prob", m.prior_prob)?;
        md.set_item("post_prob", m.post_prob)?;
        md.set_item("log_post_prob", m.log_post_prob)?;
        md.set_item("bf_m", m.bf_m)?;
        md.set_item("log_bf_m", m.log_bf_m)?;
        md.set_item("log_ml", m.log_ml)?;
        md.set_item("re2", m.re2)?;
        md.set_item("cv", m.cv)?;
        md.set_item("bridge_n_iter", m.bridge_n_iter)?;
        md.set_item("rhat_max", m.rhat_max)?;
        md.set_item("ess_min", m.ess_min)?;
        md.set_item("ess_tail_min", m.ess_tail_min)?;
        md.set_item("divergences", m.divergences)?;
        md.set_item("max_treedepth_hits", m.max_treedepth_hits)?;
        md.set_item("bfmi_min", m.bfmi_min)?;
        md.set_item("converged", m.converged)?;
        md.set_item("is_delta_null", m.is_delta_null)?;
        md.set_item("is_rho_null", m.is_rho_null)?;
        md.set_item("is_nu_null", m.is_nu_null)?;
        let ps_list = PyList::empty(py);
        for p in &m.param_summaries {
            ps_list.append(param_diag_to_py(py, p)?)?;
        }
        md.set_item("param_summaries", ps_list)?;
        models_list.append(md)?;
    }
    out.set_item("models", models_list)?;

    let comp_list = PyList::empty(py);
    let comp_map = PyDict::new(py);
    for c in &res.components {
        let cd = PyDict::new(py);
        cd.set_item("name", &c.name)?;
        cd.set_item("n_models", c.n_models)?;
        cd.set_item("prior_prob", c.prior_prob)?;
        cd.set_item("post_prob", c.post_prob)?;
        cd.set_item("bf_incl", c.bf_incl)?;
        cd.set_item("log_bf_incl", c.log_bf_incl)?;
        comp_map.set_item(&c.name, &cd)?;
        comp_list.append(cd)?;
    }
    out.set_item("components", comp_list)?;
    out.set_item("components_by_name", comp_map)?;

    let avg_s = PyDict::new(py);
    avg_s.set_item("delta", draw_summary_to_py(py, &res.averaged_summaries.delta)?)?;
    avg_s.set_item("rho", draw_summary_to_py(py, &res.averaged_summaries.rho)?)?;
    avg_s.set_item("nu", draw_summary_to_py(py, &res.averaged_summaries.nu)?)?;
    avg_s.set_item("mu", draw_summary_to_py(py, &res.averaged_summaries.mu)?)?;
    avg_s.set_item("sigma2", draw_summary_to_py(py, &res.averaged_summaries.sigma2)?)?;
    avg_s.set_item("mu1", draw_summary_to_py(py, &res.averaged_summaries.mu1)?)?;
    avg_s.set_item("mu2", draw_summary_to_py(py, &res.averaged_summaries.mu2)?)?;
    avg_s.set_item("sigma1", draw_summary_to_py(py, &res.averaged_summaries.sigma1)?)?;
    avg_s.set_item(
        "sigma2_grp",
        draw_summary_to_py(py, &res.averaged_summaries.sigma2_grp)?,
    )?;
    avg_s.set_item(
        "pooled_sigma",
        draw_summary_to_py(py, &res.averaged_summaries.pooled_sigma)?,
    )?;
    out.set_item("averaged_summaries", avg_s)?;

    let cond_s = PyDict::new(py);
    match &res.conditional_summaries.delta {
        Some(s) => cond_s.set_item("delta", draw_summary_to_py(py, s)?)?,
        None => cond_s.set_item("delta", py.None())?,
    }
    match &res.conditional_summaries.rho {
        Some(s) => cond_s.set_item("rho", draw_summary_to_py(py, s)?)?,
        None => cond_s.set_item("rho", py.None())?,
    }
    match &res.conditional_summaries.nu {
        Some(s) => cond_s.set_item("nu", draw_summary_to_py(py, s)?)?,
        None => cond_s.set_item("nu", py.None())?,
    }
    out.set_item("conditional_summaries", cond_s)?;

    let avg_d = PyDict::new(py);
    avg_d.set_item("delta", &res.averaged_draws.delta)?;
    avg_d.set_item("rho", &res.averaged_draws.rho)?;
    avg_d.set_item("nu", &res.averaged_draws.nu)?;
    avg_d.set_item("mu", &res.averaged_draws.mu)?;
    avg_d.set_item("sigma2", &res.averaged_draws.sigma2)?;
    avg_d.set_item("mu1", &res.averaged_draws.mu1)?;
    avg_d.set_item("mu2", &res.averaged_draws.mu2)?;
    avg_d.set_item("sigma1", &res.averaged_draws.sigma1)?;
    avg_d.set_item("sigma2_grp", &res.averaged_draws.sigma2_grp)?;
    avg_d.set_item("pooled_sigma", &res.averaged_draws.pooled_sigma)?;
    out.set_item("averaged_draws", avg_d)?;

    let cond_d = PyDict::new(py);
    match &res.conditional_draws.delta {
        Some(v) => cond_d.set_item("delta", v)?,
        None => cond_d.set_item("delta", py.None())?,
    }
    match &res.conditional_draws.rho {
        Some(v) => cond_d.set_item("rho", v)?,
        None => cond_d.set_item("rho", py.None())?,
    }
    match &res.conditional_draws.nu {
        Some(v) => cond_d.set_item("nu", v)?,
        None => cond_d.set_item("nu", py.None())?,
    }
    out.set_item("conditional_draws", cond_d)?;

    Ok(out)
}

// ---------------------------------------------------------------------------
// Exported PyO3 Functions
// ---------------------------------------------------------------------------

/// Evaluate exact truncated RoBTT prior log-PDF matching `common_functions.stan::set_prior`.
#[pyfunction]
#[pyo3(signature = (prior_type, params=None, bounds_type=None, bounds=None, x=0.0))]
pub fn py_robtt_prior_logpdf(
    prior_type: &Bound<'_, PyAny>,
    params: Option<&Bound<'_, PyAny>>,
    bounds_type: Option<[i32; 2]>,
    bounds: Option<[f64; 2]>,
    x: f64,
) -> PyResult<f64> {
    let (bt, b) = parse_bounds_pair(bounds_type, bounds)?;
    let spec = parse_prior_type_and_params(prior_type, params, bt, b)?;
    spec.logpdf(x).map_err(to_py_err)
}

/// Evaluate exact unconstrained RoBTT log-posterior, analytic gradient, and constrained
/// group parameters at `unconstrained_theta`.
#[pyfunction]
#[pyo3(signature = (
    likelihood,
    x1=None,
    x2=None,
    mean_i=None,
    sd_i=None,
    n1=None,
    n2=None,
    trunc1=None,
    trunc2=None,
    model_spec=None,
    unconstrained_theta=vec![]
))]
#[allow(clippy::too_many_arguments)]
pub fn py_robtt_log_density_and_grad<'py>(
    py: Python<'py>,
    likelihood: &str,
    x1: Option<Vec<f64>>,
    x2: Option<Vec<f64>>,
    mean_i: Option<[f64; 2]>,
    sd_i: Option<[f64; 2]>,
    n1: Option<usize>,
    n2: Option<usize>,
    trunc1: Option<[f64; 2]>,
    trunc2: Option<[f64; 2]>,
    model_spec: Option<&Bound<'_, PyDict>>,
    unconstrained_theta: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let input = if let (Some(a), Some(b)) = (x1, x2) {
        RobttDataInput::Raw { x1: a, x2: b }
    } else if let (Some([m1, m2]), Some([s1, s2]), Some(c1), Some(c2)) = (mean_i, sd_i, n1, n2) {
        RobttDataInput::Summary {
            mean1: m1,
            mean2: m2,
            sd1: s1,
            sd2: s2,
            n1: c1,
            n2: c2,
        }
    } else {
        return Err(PyValueError::new_err(
            "Provide either (x1, x2) or (mean_i, sd_i, n1, n2).",
        ));
    };

    let data = RobttData {
        input,
        trunc1: trunc1.map(|[a, b]| (a, b)),
        trunc2: trunc2.map(|[a, b]| (a, b)),
    };

    let spec = match model_spec {
        Some(ms) => parse_model_spec(ms, Some(likelihood))?,
        None => {
            let empty = PyDict::new(py);
            parse_model_spec(&empty, Some(likelihood))?
        }
    };

    let compiled = CompiledRobttModel::compile(&data, &spec).map_err(to_py_err)?;
    if unconstrained_theta.len() != compiled.dim {
        return Err(PyValueError::new_err(format!(
            "unconstrained_theta length ({}) must equal active model dimension ({}).",
            unconstrained_theta.len(),
            compiled.dim
        )));
    }
    let mut grad = vec![0.0; compiled.dim];
    let (logp, constrained) = compiled
        .eval_logp_and_grad(&unconstrained_theta, &mut grad)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let out = PyDict::new(py);
    out.set_item("logp", logp)?;
    out.set_item("grad", grad)?;
    out.set_item("constrained", constrained_to_py(py, &constrained)?)?;
    out.set_item("param_names", compiled.param_names())?;
    Ok(out)
}

/// Fit a single RoBTT component model using parallel `nuts-rs` HMC + Meng–Wong bridge sampling.
#[pyfunction]
#[pyo3(signature = (
    data_dict,
    model_spec,
    chains=4,
    warmup=1000,
    draws=2000,
    seed=42,
    bridge_method="warp3",
    adapt_delta=0.90,
    max_treedepth=12,
    thin=1,
    ci_level=0.95
))]
#[allow(clippy::too_many_arguments)]
pub fn py_robtt_fit_model<'py>(
    py: Python<'py>,
    data_dict: &Bound<'_, PyDict>,
    model_spec: &Bound<'_, PyDict>,
    chains: usize,
    warmup: usize,
    draws: usize,
    seed: u64,
    bridge_method: &str,
    adapt_delta: f64,
    max_treedepth: u64,
    thin: usize,
    ci_level: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let raw_data = parse_data_dict(data_dict)?;
    let (data, _) = raw_data.filter_truncated().map_err(to_py_err)?;
    let spec = parse_model_spec(model_spec, None)?;
    let bm = BridgeMethod::from_name(bridge_method).map_err(to_py_err)?;

    let cfg = RobttSamplerConfig {
        chains,
        warmup,
        draws,
        thin,
        seed,
        adapt_delta,
        max_treedepth,
        bridge_method: bm,
        bridge_tol: 1e-10,
        bridge_max_iter: 1000,
        ci_level,
    };

    let fit = py
        .allow_threads(|| fit_robtt_model(&data, &spec, &cfg))
        .map_err(to_py_err)?;
    model_fit_to_py(py, &fit)
}

/// Fit a full RoBTT Bayesian model-averaged ensemble in parallel via Rayon + `nuts-rs` +
/// Meng–Wong bridge sampling.
#[pyfunction]
#[pyo3(signature = (
    data_dict,
    models,
    chains=4,
    warmup=1000,
    draws=2000,
    seed=42,
    bridge_method="warp3",
    ci_level=0.95,
    adapt_delta=0.90,
    max_treedepth=12,
    thin=1,
    custom_components=None
))]
#[allow(clippy::too_many_arguments)]
pub fn py_robtt_fit_ensemble<'py>(
    py: Python<'py>,
    data_dict: &Bound<'_, PyDict>,
    models: &Bound<'_, PyList>,
    chains: usize,
    warmup: usize,
    draws: usize,
    seed: u64,
    bridge_method: &str,
    ci_level: f64,
    adapt_delta: f64,
    max_treedepth: u64,
    thin: usize,
    custom_components: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let data = parse_data_dict(data_dict)?;
    let mut specs = Vec::with_capacity(models.len());
    for item in models.iter() {
        let md = item.downcast::<PyDict>().map_err(|_| {
            PyValueError::new_err("Each entry in 'models' must be a model specification dict.")
        })?;
        specs.push(parse_model_spec(md, None)?);
    }

    let mut custom_vec: Vec<(String, Vec<bool>)> = Vec::new();
    if let Some(cc) = custom_components {
        for (k, v) in cc.iter() {
            let cname: String = k.extract()?;
            let cmask: Vec<bool> = v.extract()?;
            custom_vec.push((cname, cmask));
        }
    }

    let bm = BridgeMethod::from_name(bridge_method).map_err(to_py_err)?;
    let cfg = RobttSamplerConfig {
        chains,
        warmup,
        draws,
        thin,
        seed,
        adapt_delta,
        max_treedepth,
        bridge_method: bm,
        bridge_tol: 1e-10,
        bridge_max_iter: 1000,
        ci_level,
    };

    let res = py
        .allow_threads(|| fit_robtt_ensemble(&data, &specs, &custom_vec, &cfg))
        .map_err(to_py_err)?;
    ensemble_to_py(py, &res)
}

/// Pure log-space Meng–Wong (1996) iterative bridge sampling fixed-point solver.
#[pyfunction]
#[pyo3(signature = (logp_post, logg_post, logp_prop, logg_prop, tol=1e-10, max_iter=1000))]
pub fn py_robtt_bridge_sample<'py>(
    py: Python<'py>,
    logp_post: Vec<f64>,
    logg_post: Vec<f64>,
    logp_prop: Vec<f64>,
    logg_prop: Vec<f64>,
    tol: f64,
    max_iter: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let res = py
        .allow_threads(|| {
            meng_wong_iterate(&logp_post, &logg_post, &logp_prop, &logg_prop, tol, max_iter)
        })
        .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("log_ml", res.log_ml)?;
    d.set_item("n_iter", res.n_iter)?;
    d.set_item("converged", res.converged)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_robtt_prior_logpdf, m)?)?;
    m.add_function(wrap_pyfunction!(py_robtt_log_density_and_grad, m)?)?;
    m.add_function(wrap_pyfunction!(py_robtt_fit_model, m)?)?;
    m.add_function(wrap_pyfunction!(py_robtt_fit_ensemble, m)?)?;
    m.add_function(wrap_pyfunction!(py_robtt_bridge_sample, m)?)?;
    Ok(())
}
