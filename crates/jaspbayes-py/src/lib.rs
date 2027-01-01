//! PyO3 Python bindings for `jaspbayes-core`.

use std::collections::BTreeMap;

use jaspbayes_core::design::contrasts::TermKind;
use jaspbayes_core::design::sufficient::MaximalDesign;
use jaspbayes_core::lm::integrand::SubModelEvaluator;
use jaspbayes_core::*;
use pyo3::exceptions::PyValueError;
use pyo3::buffer::{Element, PyBuffer};
use pyo3::prelude::*;
use pyo3::types::PyDict;

mod bart;
mod bff;
mod bfpack;
mod bsts;
mod mixed;
mod reliability;
mod robtt;
mod ssm;

pub(crate) fn to_py_err(e: BfError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn parse_alternative(alt: &str) -> PyResult<Alternative> {
    match alt {
        "two-sided" | "two_sided" | "twoSided" => Ok(Alternative::TwoSided),
        "greater" | "right" => Ok(Alternative::Greater),
        "less" | "left" => Ok(Alternative::Less),
        other => Err(PyValueError::new_err(format!(
            "Invalid alternative '{other}'. Expected 'two-sided', 'greater', or 'less'."
        ))),
    }
}

fn parse_method(method: &str) -> PyResult<IntegrationMethod> {
    match method {
        "auto" => Ok(IntegrationMethod::Auto),
        "laplace" => Ok(IntegrationMethod::Laplace),
        other => Err(PyValueError::new_err(format!(
            "Invalid method '{other}'. Expected 'auto' or 'laplace'."
        ))),
    }
}

fn parse_model_prior(
    model_prior: &str,
    prior_alpha: f64,
    prior_beta: f64,
    prior_p: f64,
) -> PyResult<ModelPrior> {
    match model_prior {
        "uniform" => Ok(ModelPrior::Uniform),
        "beta-binomial" | "beta_binomial" | "betaBinomial" => Ok(ModelPrior::BetaBinomial {
            alpha: prior_alpha,
            beta: prior_beta,
        }),
        "bernoulli" => Ok(ModelPrior::Bernoulli { p: prior_p }),
        other => Err(PyValueError::new_err(format!(
            "Invalid model_prior '{other}'. Expected 'uniform', 'beta-binomial', or 'bernoulli'."
        ))),
    }
}

fn parse_bas_model_prior(
    model_prior: &str,
    alpha: f64,
    beta: f64,
    prob: f64,
    u: f64,
    lambda: f64,
) -> PyResult<BasModelPrior> {
    match model_prior {
        "uniform" => Ok(BasModelPrior::Uniform),
        "beta-binomial" | "beta_binomial" | "betaBinomial" => {
            Ok(BasModelPrior::BetaBinomial { alpha, beta })
        }
        "bernoulli" => Ok(BasModelPrior::Bernoulli { prob }),
        "castillo" => Ok(BasModelPrior::Castillo { u }),
        "wilson" => Ok(BasModelPrior::Wilson { lambda }),
        other => Err(PyValueError::new_err(format!(
            "Invalid BAS model_prior '{other}'. Expected 'uniform', 'beta-binomial', 'bernoulli', 'castillo', or 'wilson'."
        ))),
    }
}

fn parse_effect_size_prior(
    prior_type: &str,
    location: f64,
    scale: f64,
    df: f64,
) -> PyResult<EffectSizePrior> {
    match prior_type {
        "default" | "default_cauchy" | "defaultCauchy" => {
            Ok(EffectSizePrior::DefaultCauchy { rscale: scale })
        }
        "cauchy" => Ok(EffectSizePrior::InformedCauchy { location, scale }),
        "t" => Ok(EffectSizePrior::InformedT {
            location,
            scale,
            df,
        }),
        "normal" => Ok(EffectSizePrior::InformedNormal {
            mean: location,
            sd: scale,
        }),
        other => Err(PyValueError::new_err(format!(
            "Invalid prior_type '{other}'. Expected 'default', 'cauchy', 't', or 'normal'."
        ))),
    }
}

fn build_data_table(
    y: Vec<f64>,
    fixed_factors: BTreeMap<String, Vec<String>>,
    random_factors: BTreeMap<String, Vec<String>>,
    covariates: BTreeMap<String, Vec<f64>>,
    factor_levels: Option<BTreeMap<String, Vec<String>>>,
) -> PyResult<DataTable> {
    let mut dt = DataTable::new(y).map_err(to_py_err)?;
    let mut level_map = factor_levels.unwrap_or_default();
    for (name, vals) in fixed_factors {
        if let Some(lvls) = level_map.remove(&name) {
            dt.add_factor_with_levels(name, &vals, lvls, FactorKind::Fixed)
                .map_err(to_py_err)?;
        } else {
            dt.add_factor(name, &vals, FactorKind::Fixed)
                .map_err(to_py_err)?;
        }
    }
    for (name, vals) in random_factors {
        if let Some(lvls) = level_map.remove(&name) {
            dt.add_factor_with_levels(name, &vals, lvls, FactorKind::Random)
                .map_err(to_py_err)?;
        } else {
            dt.add_factor(name, &vals, FactorKind::Random)
                .map_err(to_py_err)?;
        }
    }
    for (name, vals) in covariates {
        dt.add_continuous(name, vals).map_err(to_py_err)?;
    }
    Ok(dt)
}

/// Zero-copy pinned Python buffer (`ndarray`, Polars `to_numpy()`, `memoryview`) with fallback to owned `Vec`.
enum PySlice<T: Element> {
    Buf {
        _buf: PyBuffer<T>,
        ptr: *const T,
        len: usize,
    },
    Owned(Vec<T>),
}

// Safety: `PyBuffer<T>` pins the underlying Python buffer via `bf_getbuffer` until dropped
// (which happens only after `py.allow_threads` returns on the GIL-holding thread).
unsafe impl<T: Element + Sync> Sync for PySlice<T> {}
unsafe impl<T: Element + Send> Send for PySlice<T> {}

impl<T: Element> PySlice<T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Buf { ptr, len, .. } => {
                if *len == 0 {
                    &[]
                } else {
                    // Safety: `ptr` is valid for `len` contiguous `T`s for the lifetime of `_buf`.
                    unsafe { std::slice::from_raw_parts(*ptr, *len) }
                }
            }
            Self::Owned(v) => v.as_slice(),
        }
    }
}

fn extract_f64_slice<'py>(obj: &Bound<'py, PyAny>) -> PyResult<PySlice<f64>> {
    if let Ok(buf) = PyBuffer::<f64>::get(obj) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            let ptr = buf.buf_ptr() as *const f64;
            let len = buf.item_count();
            return Ok(PySlice::Buf {
                _buf: buf,
                ptr,
                len,
            });
        }
    }
    let v: Vec<f64> = obj.extract()?;
    Ok(PySlice::Owned(v))
}

fn extract_u32_slice<'py>(obj: &Bound<'py, PyAny>) -> PyResult<PySlice<u32>> {
    if let Ok(buf) = PyBuffer::<u32>::get(obj) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            let ptr = buf.buf_ptr() as *const u32;
            let len = buf.item_count();
            return Ok(PySlice::Buf {
                _buf: buf,
                ptr,
                len,
            });
        }
    }
    let v: Vec<u32> = obj.extract()?;
    Ok(PySlice::Owned(v))
}

fn anova_result_to_py<'py>(py: Python<'py>, res: &AnovaResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let mut py_models = Vec::with_capacity(res.models.len());
    for m in &res.models {
        let md = PyDict::new(py);
        md.set_item("label", &m.label)?;
        md.set_item("prior_prob", m.prior_prob)?;
        md.set_item("post_prob", m.post_prob)?;
        md.set_item("bf_m", m.bf_m)?;
        md.set_item("log_bf10", m.log_bf10)?;
        md.set_item("bf10", m.bf10)?;
        md.set_item("rel_error", m.rel_error)?;
        py_models.push(md);
    }
    out.set_item("models", py_models)?;

    let map_effects = |effs: &[EffectsRow]| -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut v = Vec::with_capacity(effs.len());
        for e in effs {
            let ed = PyDict::new(py);
            ed.set_item("effect", &e.effect)?;
            ed.set_item("p_incl", e.p_incl)?;
            ed.set_item("p_excl", e.p_excl)?;
            ed.set_item("p_incl_data", e.p_incl_data)?;
            ed.set_item("p_excl_data", e.p_excl_data)?;
            ed.set_item("bf_incl", e.bf_incl)?;
            v.push(ed);
        }
        Ok(v)
    };
    out.set_item("effects_all_models", map_effects(&res.effects_all_models)?)?;
    out.set_item(
        "effects_matched_models",
        map_effects(&res.effects_matched_models)?,
    )?;
    Ok(out)
}

fn ttest_result_to_py<'py>(py: Python<'py>, r: &TTestResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("log_bf10", r.log_bf10)?;
    d.set_item("bf10", r.bf10)?;
    d.set_item("bf01", r.bf01)?;
    d.set_item("rel_error", r.rel_error)?;
    d.set_item("t_stat", r.t_stat)?;
    d.set_item("df", r.df)?;
    d.set_item("n_eff", r.n_eff)?;
    Ok(d)
}

fn posterior_curve_to_py<'py>(
    py: Python<'py>,
    c: &PosteriorCurve,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("median", c.median)?;
    d.set_item("ci_lower", c.ci_lower)?;
    d.set_item("ci_upper", c.ci_upper)?;
    d.set_item("ci_level", c.ci_level)?;
    d.set_item("prior_at_zero", c.prior_at_zero)?;
    d.set_item("posterior_at_zero", c.posterior_at_zero)?;
    d.set_item("x", &c.x)?;
    d.set_item("prior_density", &c.prior_density)?;
    d.set_item("posterior_density", &c.posterior_density)?;
    Ok(d)
}

fn corr_result_to_py<'py>(py: Python<'py>, r: &CorrelationResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("stat", r.stat)?;
    d.set_item("n", r.n)?;
    d.set_item("kappa", r.kappa)?;
    d.set_item("log_bf10", r.log_bf10)?;
    d.set_item("bf10", r.bf10)?;
    d.set_item("bf01", r.bf01)?;
    d.set_item("post_median", r.post_median)?;
    d.set_item("ci_lower", r.ci_lower)?;
    d.set_item("ci_upper", r.ci_upper)?;
    d.set_item("ci_level", r.ci_level)?;
    Ok(d)
}

fn odds_summary_to_py<'py>(py: Python<'py>, s: &OddsRatioSummary) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("mean", s.mean)?;
    d.set_item("median", s.median)?;
    d.set_item("sd", s.sd)?;
    d.set_item("ci_lower", s.ci_lower)?;
    d.set_item("ci_upper", s.ci_upper)?;
    d.set_item("ci_level", s.ci_level)?;
    Ok(d)
}

fn bas_models_to_py<'py>(
    py: Python<'py>,
    models: &[BasModelRow],
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut out = Vec::with_capacity(models.len());
    for m in models {
        let d = PyDict::new(py);
        d.set_item("predictors", &m.predictors)?;
        d.set_item("label", &m.label)?;
        d.set_item("prior_prob", m.prior_prob)?;
        d.set_item("post_prob", m.post_prob)?;
        d.set_item("log_marg", m.log_marg)?;
        d.set_item("bf10", m.bf10)?;
        d.set_item("bf_m", m.bf_m)?;
        d.set_item("fit_stat", m.fit_stat)?;
        d.set_item("shrinkage", m.shrinkage)?;
        d.set_item("df_resid", m.df_resid)?;
        d.set_item("cond_mean", &m.cond_mean)?;
        d.set_item("cond_sd", &m.cond_sd)?;
        out.push(d);
    }
    Ok(out)
}

fn bas_coeffs_to_py<'py>(
    py: Python<'py>,
    coeffs: &[BasCoeffSummary],
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut out = Vec::with_capacity(coeffs.len());
    for c in coeffs {
        let d = PyDict::new(py);
        d.set_item("name", &c.name)?;
        d.set_item("p_incl", c.p_incl)?;
        d.set_item("p_incl_given_data", c.p_incl_given_data)?;
        d.set_item("bf_incl", c.bf_incl)?;
        d.set_item("log_bf_incl", c.log_bf_incl)?;
        d.set_item("post_mean", c.post_mean)?;
        d.set_item("post_sd", c.post_sd)?;
        d.set_item("ci_lower", c.ci_lower)?;
        d.set_item("ci_upper", c.ci_upper)?;
        out.push(d);
    }
    Ok(out)
}

/// JZS Bayesian t-test directly from sufficient statistics `(t, n1, n2)`.
#[pyfunction]
#[pyo3(signature = (t, n1, n2=None, rscale=0.7071067811865476, alternative="two-sided"))]
fn py_ttest_bf_from_stat<'py>(
    py: Python<'py>,
    t: f64,
    n1: usize,
    n2: Option<usize>,
    rscale: f64,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let res = py
        .allow_threads(|| ttest_bf_from_stat(t, n1, n2, rscale, alt))
        .map_err(to_py_err)?;
    ttest_result_to_py(py, &res)
}

/// Bayesian one-sample, paired, or independent t-test on raw arrays.
#[pyfunction]
#[pyo3(signature = (x, y=None, paired=false, mu0=0.0, rscale=0.7071067811865476, alternative="two-sided"))]
fn py_ttest_bf<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Option<Vec<f64>>,
    paired: bool,
    mu0: f64,
    rscale: f64,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    if !mu0.is_finite() {
        return Err(PyValueError::new_err("mu0 must be finite"));
    }
    let alt = parse_alternative(alternative)?;
    let prior = EffectSizePrior::DefaultCauchy { rscale };
    let res = py
        .allow_threads(|| match y {
            None => one_sample_ttest_bf(&x, mu0, prior, alt),
            Some(ref yv) if paired => {
                if mu0 == 0.0 {
                    paired_ttest_bf(&x, yv, prior, alt)
                } else {
                    let x_shift: Vec<f64> = x.iter().map(|&v| v - mu0).collect();
                    paired_ttest_bf(&x_shift, yv, prior, alt)
                }
            }
            Some(ref yv) => {
                if mu0 == 0.0 {
                    independent_ttest_bf(&x, yv, prior, alt)
                } else {
                    let x_shift: Vec<f64> = x.iter().map(|&v| v - mu0).collect();
                    independent_ttest_bf(&x_shift, yv, prior, alt)
                }
            }
        })
        .map_err(to_py_err)?;
    ttest_result_to_py(py, &res)
}

/// Informed Bayesian t-test (Cauchy, Student-t, or Normal prior) from sufficient statistics.
#[pyfunction]
#[pyo3(signature = (t, n1, n2=None, prior_type="cauchy", location=0.0, scale=0.7071067811865476, df=1.0, alternative="two-sided"))]
fn py_informed_ttest_bf<'py>(
    py: Python<'py>,
    t: f64,
    n1: usize,
    n2: Option<usize>,
    prior_type: &str,
    location: f64,
    scale: f64,
    df: f64,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let prior = parse_effect_size_prior(prior_type, location, scale, df)?;
    let res = py
        .allow_threads(|| informed_ttest_bf_from_stat(t, n1, n2, prior, alt))
        .map_err(to_py_err)?;
    ttest_result_to_py(py, &res)
}

/// Exact posterior summary, Savage-Dickey densities at delta = 0, and prior/posterior
/// density curves for the default JZS Cauchy(0, rscale) Bayesian t-test.
#[pyfunction]
#[pyo3(signature = (t, n1, n2=None, rscale=0.7071067811865476, alternative="two-sided", ci_level=0.95, n_points=200))]
fn py_ttest_posterior_summary<'py>(
    py: Python<'py>,
    t: f64,
    n1: usize,
    n2: Option<usize>,
    rscale: f64,
    alternative: &str,
    ci_level: f64,
    n_points: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let prior = EffectSizePrior::DefaultCauchy { rscale };
    let res = py
        .allow_threads(|| ttest_posterior_curve(t, n1, n2, prior, alt, ci_level, n_points))
        .map_err(to_py_err)?;
    posterior_curve_to_py(py, &res)
}

/// Exact posterior summary, Savage-Dickey densities at delta = 0, and prior/posterior
/// density curves for an informed (Cauchy, Student-t, or Normal) Bayesian t-test.
#[pyfunction]
#[pyo3(signature = (t, n1, n2=None, prior_type="cauchy", location=0.0, scale=0.7071067811865476, df=1.0, alternative="two-sided", ci_level=0.95, n_points=200))]
#[allow(clippy::too_many_arguments)]
fn py_informed_posterior_summary<'py>(
    py: Python<'py>,
    t: f64,
    n1: usize,
    n2: Option<usize>,
    prior_type: &str,
    location: f64,
    scale: f64,
    df: f64,
    alternative: &str,
    ci_level: f64,
    n_points: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let prior = parse_effect_size_prior(prior_type, location, scale, df)?;
    let res = py
        .allow_threads(|| informed_posterior_curve(t, n1, n2, prior, alt, ci_level, n_points))
        .map_err(to_py_err)?;
    posterior_curve_to_py(py, &res)
}

/// Parallel Bayes factor robustness curve across Cauchy prior widths `r_values`.
#[pyfunction]
#[pyo3(signature = (t, n1, n2=None, r_values=None, alternative="two-sided"))]
fn py_robustness_curve<'py>(
    py: Python<'py>,
    t: f64,
    n1: usize,
    n2: Option<usize>,
    r_values: Option<Vec<f64>>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let grid: Vec<f64> = match r_values {
        Some(v) => {
            if v.is_empty() {
                return Err(PyValueError::new_err("r_values must not be empty"));
            }
            v
        }
        None => {
            let n_grid = 50usize;
            let mut vals = Vec::with_capacity(n_grid + 3);
            for i in 0..n_grid {
                vals.push(0.05 + (1.5 - 0.05) * (i as f64) / ((n_grid - 1) as f64));
            }
            vals.push(std::f64::consts::FRAC_1_SQRT_2);
            vals.push(1.0);
            vals.push(std::f64::consts::SQRT_2);
            vals.sort_by(|a, b| a.total_cmp(b));
            vals.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
            vals
        }
    };
    let rows = py
        .allow_threads(|| robustness_curve(t, n1, n2, &grid, alt))
        .map_err(to_py_err)?;
    let rscales: Vec<f64> = rows.iter().map(|&(r, _)| r).collect();
    let log_bf10: Vec<f64> = rows.iter().map(|&(_, lbf)| lbf).collect();
    let bf10: Vec<f64> = log_bf10.iter().map(|&lbf| lbf.exp()).collect();

    let d = PyDict::new(py);
    d.set_item("rscales", rscales)?;
    d.set_item("log_bf10", log_bf10)?;
    d.set_item("bf10", bf10)?;
    Ok(d)
}

/// Parallel sequential Bayes factor trajectory for a one-sample Bayesian t-test.
#[pyfunction]
#[pyo3(signature = (x, mu0=0.0, rscale=0.7071067811865476, alternative="two-sided", checkpoints=None))]
fn py_sequential_one_sample<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    mu0: f64,
    rscale: f64,
    alternative: &str,
    checkpoints: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let prior = EffectSizePrior::DefaultCauchy { rscale };
    let rows = py
        .allow_threads(|| sequential_one_sample_at(&x, mu0, checkpoints.as_deref(), prior, alt))
        .map_err(to_py_err)?;
    let n_vals: Vec<usize> = rows.iter().map(|&(k, _)| k).collect();
    let log_bf10: Vec<f64> = rows.iter().map(|&(_, lbf)| lbf).collect();
    let bf10: Vec<f64> = log_bf10.iter().map(|&lbf| lbf.exp()).collect();

    let d = PyDict::new(py);
    d.set_item("n", n_vals)?;
    d.set_item("log_bf10", log_bf10)?;
    d.set_item("bf10", bf10)?;
    Ok(d)
}

/// Parallel sequential Bayes factor trajectory for an independent two-sample Bayesian t-test.
#[pyfunction]
#[pyo3(signature = (values, groups, rscale=0.7071067811865476, alternative="two-sided", max_points=Some(250)))]
fn py_sequential_independent<'py>(
    py: Python<'py>,
    values: Vec<f64>,
    groups: Vec<u8>,
    rscale: f64,
    alternative: &str,
    max_points: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let prior = EffectSizePrior::DefaultCauchy { rscale };
    let rows = py
        .allow_threads(|| sequential_independent(&values, &groups, max_points, prior, alt))
        .map_err(to_py_err)?;
    let n_vals: Vec<usize> = rows.iter().map(|&(k, _)| k).collect();
    let log_bf10: Vec<f64> = rows.iter().map(|&(_, lbf)| lbf).collect();
    let bf10: Vec<f64> = log_bf10.iter().map(|&lbf| lbf.exp()).collect();

    let d = PyDict::new(py);
    d.set_item("n", n_vals)?;
    d.set_item("log_bf10", log_bf10)?;
    d.set_item("bf10", bf10)?;
    Ok(d)
}

/// Bayesian Equivalence T-Test for interval `[lower, upper]` on standardized effect size `delta`.
#[pyfunction]
#[pyo3(signature = (t, n1, n2=None, lower=-0.1, upper=0.1, prior_type="default", location=0.0, scale=0.7071067811865476, df=1.0, alternative="two-sided"))]
#[allow(clippy::too_many_arguments)]
fn py_equivalence_ttest_bf<'py>(
    py: Python<'py>,
    t: f64,
    n1: usize,
    n2: Option<usize>,
    lower: f64,
    upper: f64,
    prior_type: &str,
    location: f64,
    scale: f64,
    df: f64,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let prior = parse_effect_size_prior(prior_type, location, scale, df)?;
    let res = py
        .allow_threads(|| equivalence_ttest_bf_from_stat(t, n1, n2, lower, upper, prior, alt))
        .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("prior_prob_in", res.prior_prob_in)?;
    d.set_item("prior_prob_out", res.prior_prob_out)?;
    d.set_item("post_prob_in", res.post_prob_in)?;
    d.set_item("post_prob_out", res.post_prob_out)?;
    d.set_item("bf_in_all", res.bf_in_all)?;
    d.set_item("bf_out_all", res.bf_out_all)?;
    d.set_item("bf_in_out", res.bf_in_out)?;
    d.set_item("log_bf_in_out", res.log_bf_in_out)?;
    d.set_item("log_bf10", res.log_bf10)?;
    d.set_item("t_stat", res.t_stat)?;
    d.set_item("df", res.df)?;
    d.set_item("n_eff", res.n_eff)?;
    Ok(d)
}

/// Parallel Bayesian Mann-Whitney U (independent) or Wilcoxon signed-rank (one-sample/paired) test.
#[pyfunction]
#[pyo3(signature = (x, y=None, paired=false, rscale=0.7071067811865476, alternative="two-sided", n_samples=1000, n_chains=5, seed=42))]
fn py_wilcoxon_bf<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Option<Vec<f64>>,
    paired: bool,
    rscale: f64,
    alternative: &str,
    n_samples: usize,
    n_chains: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let res = py
        .allow_threads(|| match y {
            None => wilcoxon_signed_rank_bf(&x, rscale, alt, n_samples, n_chains, seed),
            Some(ref yv) if paired => {
                let diffs: Vec<f64> = x.iter().zip(yv.iter()).map(|(&a, &b)| a - b).collect();
                wilcoxon_signed_rank_bf(&diffs, rscale, alt, n_samples, n_chains, seed)
            }
            Some(ref yv) => mann_whitney_bf(&x, yv, rscale, alt, n_samples, n_chains, seed),
        })
        .map_err(to_py_err)?;

    let d = PyDict::new(py);
    d.set_item("log_bf10", res.log_bf10)?;
    d.set_item("bf10", res.bf10)?;
    d.set_item("bf01", res.bf01)?;
    d.set_item("w_stat", res.w_stat)?;
    d.set_item("r_hat", res.r_hat)?;
    d.set_item("median", res.median)?;
    d.set_item("ci_lower", res.ci_lower)?;
    d.set_item("ci_upper", res.ci_upper)?;
    Ok(d)
}

/// Exact Bayesian Binomial Test (`jaspFrequencies::BinomialTestBayesian`).
#[pyfunction]
#[pyo3(signature = (successes, trials, theta0=0.5, prior_a=1.0, prior_b=1.0, alternative="two-sided", ci_level=0.95))]
fn py_binomial_bf<'py>(
    py: Python<'py>,
    successes: usize,
    trials: usize,
    theta0: f64,
    prior_a: f64,
    prior_b: f64,
    alternative: &str,
    ci_level: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let res = py
        .allow_threads(|| binomial_bf(successes, trials, theta0, prior_a, prior_b, alt, ci_level))
        .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("successes", res.successes)?;
    d.set_item("trials", res.trials)?;
    d.set_item("proportion", res.proportion)?;
    d.set_item("test_value", res.test_value)?;
    d.set_item("log_bf10", res.log_bf10)?;
    d.set_item("bf10", res.bf10)?;
    d.set_item("bf01", res.bf01)?;
    d.set_item("post_alpha", res.post_alpha)?;
    d.set_item("post_beta", res.post_beta)?;
    d.set_item("post_mean", res.post_mean)?;
    d.set_item("post_median", res.post_median)?;
    d.set_item("ci_lower", res.ci_lower)?;
    d.set_item("ci_upper", res.ci_upper)?;
    d.set_item("ci_level", res.ci_level)?;
    Ok(d)
}

/// Exact Bayesian Multinomial Test (`jaspFrequencies::MultinomialTestBayesian`).
#[pyfunction]
#[pyo3(signature = (counts, alphas=None, thetas=None, ci_level=0.95))]
fn py_multinomial_bf<'py>(
    py: Python<'py>,
    counts: Vec<usize>,
    alphas: Option<Vec<f64>>,
    thetas: Option<Vec<f64>>,
    ci_level: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let k = counts.len();
    let a = alphas.unwrap_or_else(|| vec![1.0; k]);
    let t = thetas.unwrap_or_else(|| vec![1.0 / (k.max(1) as f64); k]);
    let res = py
        .allow_threads(|| multinomial_bf(&counts, &a, &t, ci_level))
        .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("total_count", res.total_count)?;
    d.set_item("log_bf10", res.log_bf10)?;
    d.set_item("bf10", res.bf10)?;
    d.set_item("bf01", res.bf01)?;
    d.set_item("ci_level", res.ci_level)?;
    let mut cats = Vec::with_capacity(res.categories.len());
    for c in &res.categories {
        let cd = PyDict::new(py);
        cd.set_item("observed", c.observed)?;
        cd.set_item("expected_prop", c.expected_prop)?;
        cd.set_item("post_mean_prop", c.post_mean_prop)?;
        cd.set_item("ci_lower_prop", c.ci_lower_prop)?;
        cd.set_item("ci_upper_prop", c.ci_upper_prop)?;
        cats.push(cd);
    }
    d.set_item("categories", cats)?;
    Ok(d)
}

/// Exact Bayesian Contingency Table Test (`BayesFactor::contingencyTableBF`).
#[pyfunction]
#[pyo3(signature = (counts, rows, cols, sampling="poisson", prior_concentration=1.0, posterior_samples=10000, ci_level=0.95, alternative="two-sided", return_samples=false, seed=42))]
#[allow(clippy::too_many_arguments)]
fn py_contingency_table_bf<'py>(
    py: Python<'py>,
    counts: Vec<usize>,
    rows: usize,
    cols: usize,
    sampling: &str,
    prior_concentration: f64,
    posterior_samples: usize,
    ci_level: f64,
    alternative: &str,
    return_samples: bool,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let samp = match sampling {
        "poisson" => ContingencySampling::Poisson,
        "jointMulti" | "joint_multinomial" | "joint-multinomial" => {
            ContingencySampling::JointMultinomial
        }
        "indepMultiRows" | "indep_rows" | "rows" => {
            ContingencySampling::IndependentMultinomialRows
        }
        "indepMultiCols" | "indep_cols" | "cols" => {
            ContingencySampling::IndependentMultinomialCols
        }
        "hypergeom" | "hypergeometric" => ContingencySampling::Hypergeometric,
        other => {
            return Err(PyValueError::new_err(format!(
                "Invalid sampling '{other}'. Expected 'poisson', 'jointMulti', 'indepMultiRows', 'indepMultiCols', or 'hypergeom'."
            )))
        }
    };
    let alt = parse_alternative(alternative)?;
    let ext = py
        .allow_threads(|| {
            contingency_table_bf_ext(
                &counts,
                rows,
                cols,
                samp,
                prior_concentration,
                posterior_samples,
                ci_level,
                alt,
                return_samples,
                seed,
            )
        })
        .map_err(to_py_err)?;
    let res = &ext.base;
    let d = PyDict::new(py);
    d.set_item("rows", res.rows)?;
    d.set_item("cols", res.cols)?;
    d.set_item("total_count", res.total_count)?;
    d.set_item("prior_concentration", res.prior_concentration)?;
    d.set_item("log_bf10", res.log_bf10)?;
    d.set_item("bf10", res.bf10)?;
    d.set_item("bf01", res.bf01)?;
    match &res.log_odds_ratio {
        Some(s) => d.set_item("log_odds_ratio", odds_summary_to_py(py, s)?)?,
        None => d.set_item("log_odds_ratio", py.None())?,
    }
    match &res.cramers_v {
        Some(s) => d.set_item("cramers_v", odds_summary_to_py(py, s)?)?,
        None => d.set_item("cramers_v", py.None())?,
    }
    if return_samples {
        d.set_item("log_or_draws", ext.log_or_draws)?;
        d.set_item("cramers_v_draws", ext.cramers_v_draws)?;
    }
    Ok(d)
}

fn informed_result_to_py<'py>(
    py: Python<'py>,
    res: &InformedFrequencyResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("log_marglik", res.log_marglik)?;
    d.set_item("marglik_error", res.marglik_error)?;
    d.set_item("marglik_pct_error", res.marglik_pct_error)?;
    d.set_item("log_marglik_null", res.log_marglik_null)?;
    d.set_item("log_marglik_encompassing", res.log_marglik_encompassing)?;
    d.set_item("log_bf_vs_null", res.log_bf_vs_null)?;
    d.set_item("log_bf_vs_encompassing", res.log_bf_vs_encompassing)?;
    d.set_item("post_means", &res.post_means)?;
    d.set_item("ci_lowers", &res.ci_lowers)?;
    d.set_item("ci_uppers", &res.ci_uppers)?;
    d.set_item("ci_level", res.ci_level)?;
    Ok(d)
}

/// Informed Bayesian Multinomial Test with order & equality constraints (`multibridge::mult_bf_informed`).
#[pyfunction]
#[pyo3(signature = (counts, alphas, group_names, constraint_syntax, mcmc_samples=10000, mcmc_burnin=500, bridge_samples=10000, ci_level=0.95, seed=42))]
#[allow(clippy::too_many_arguments)]
fn py_informed_multinomial_bf<'py>(
    py: Python<'py>,
    counts: Vec<usize>,
    alphas: Vec<f64>,
    group_names: Vec<String>,
    constraint_syntax: &str,
    mcmc_samples: usize,
    mcmc_burnin: usize,
    bridge_samples: usize,
    ci_level: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let res = py
        .allow_threads(|| {
            informed_multinomial_bf(
                &counts,
                &alphas,
                &group_names,
                constraint_syntax,
                mcmc_samples,
                mcmc_burnin,
                bridge_samples,
                ci_level,
                seed,
            )
        })
        .map_err(to_py_err)?;
    informed_result_to_py(py, &res)
}

/// Informed Bayesian Multi-Binomial Test with order & equality constraints (`multibridge::binom_bf_informed`).
#[pyfunction]
#[pyo3(signature = (successes, trials, alphas, betas, group_names, constraint_syntax, mcmc_samples=5000, mcmc_burnin=500, bridge_samples=1000, ci_level=0.95, seed=42))]
#[allow(clippy::too_many_arguments)]
fn py_informed_binomial_bf<'py>(
    py: Python<'py>,
    successes: Vec<usize>,
    trials: Vec<usize>,
    alphas: Vec<f64>,
    betas: Vec<f64>,
    group_names: Vec<String>,
    constraint_syntax: &str,
    mcmc_samples: usize,
    mcmc_burnin: usize,
    bridge_samples: usize,
    ci_level: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let res = py
        .allow_threads(|| {
            informed_binomial_bf(
                &successes,
                &trials,
                &alphas,
                &betas,
                &group_names,
                constraint_syntax,
                mcmc_samples,
                mcmc_burnin,
                bridge_samples,
                ci_level,
                seed,
            )
        })
        .map_err(to_py_err)?;
    informed_result_to_py(py, &res)
}

/// Bayesian Log-Linear Regression via hierarchical RJMCMC (`conting::bcct`).
#[pyfunction]
#[pyo3(signature = (counts, factor_levels, factor_indices, terms, prior="SBH", prior_shape=-1.0, prior_scale=0.0, n_samples=2000, n_burnin=400, null_move_prob=0.5, ci_level=0.95, seed=1))]
#[allow(clippy::too_many_arguments)]
fn py_loglinear_bf<'py>(
    py: Python<'py>,
    counts: Vec<f64>,
    factor_levels: Vec<usize>,
    factor_indices: Vec<Vec<usize>>,
    terms: Vec<Vec<usize>>,
    prior: &str,
    prior_shape: f64,
    prior_scale: f64,
    n_samples: usize,
    n_burnin: usize,
    null_move_prob: f64,
    ci_level: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let pr = match prior.to_ascii_uppercase().as_str() {
        "SBH" => LogLinearPrior::Sbh,
        "UIP" => LogLinearPrior::Uip,
        other => {
            return Err(PyValueError::new_err(format!(
                "Invalid loglinear prior '{other}'. Expected 'SBH' or 'UIP'."
            )))
        }
    };
    let res = py
        .allow_threads(|| {
            loglinear_bf(
                &counts,
                &factor_levels,
                &factor_indices,
                &terms,
                pr,
                prior_shape,
                prior_scale,
                n_samples,
                n_burnin,
                null_move_prob,
                ci_level,
                seed,
            )
        })
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("total_models_visited", res.total_models_visited)?;
    out.set_item("n_draws_kept", res.n_draws_kept)?;
    out.set_item("accept_rate_rj", res.accept_rate_rj)?;
    out.set_item("accept_rate_mh", res.accept_rate_mh)?;
    out.set_item("ci_level", res.ci_level)?;

    let mut models = Vec::with_capacity(res.models.len());
    for m in &res.models {
        let md = PyDict::new(py);
        md.set_item("term_indices", &m.term_indices)?;
        md.set_item("post_prob", m.post_prob)?;
        md.set_item("bf10", m.bf10)?;
        models.push(md);
    }
    out.set_item("models", models)?;

    let mut sums = Vec::with_capacity(res.summaries.len());
    for s in &res.summaries {
        let sd = PyDict::new(py);
        sd.set_item("col_index", s.col_index)?;
        sd.set_item("term_index", s.term_index)?;
        sd.set_item("factor_levels", &s.factor_levels)?;
        sd.set_item("post_prob", s.post_prob)?;
        sd.set_item("post_mean", s.post_mean)?;
        sd.set_item("post_var", s.post_var)?;
        sd.set_item("ci_lower", s.ci_lower)?;
        sd.set_item("ci_upper", s.ci_upper)?;
        sums.push(sd);
    }
    out.set_item("summaries", sums)?;

    let mut subs = Vec::with_capacity(res.submodels.len());
    for sm in &res.submodels {
        let smd = PyDict::new(py);
        smd.set_item("rank", sm.rank)?;
        smd.set_item("term_indices", &sm.term_indices)?;
        smd.set_item("n_draws", sm.n_draws)?;
        smd.set_item("post_prob", sm.post_prob)?;
        smd.set_item("bayesian_p_value", sm.bayesian_p_value)?;
        let mut ps = Vec::with_capacity(sm.params.len());
        for p in &sm.params {
            let pd = PyDict::new(py);
            pd.set_item("col_index", p.col_index)?;
            pd.set_item("term_index", p.term_index)?;
            pd.set_item("factor_levels", &p.factor_levels)?;
            pd.set_item("post_mean", p.post_mean)?;
            pd.set_item("post_var", p.post_var)?;
            pd.set_item("ci_lower", p.ci_lower)?;
            pd.set_item("ci_upper", p.ci_upper)?;
            ps.push(pd);
        }
        smd.set_item("params", ps)?;
        subs.push(smd);
    }
    out.set_item("submodels", subs)?;
    Ok(out)
}

/// Deterministic Exact Bayesian A/B Test (`abtest::ab_test`).
#[pyfunction]
#[pyo3(signature = (y1, n1, y2, n2, mu_psi=0.0, sigma_psi=1.0, mu_beta=0.0, sigma_beta=1.0, prior_probs=None, ci_level=0.95))]
#[allow(clippy::too_many_arguments)]
fn py_ab_test_bf<'py>(
    py: Python<'py>,
    y1: usize,
    n1: usize,
    y2: usize,
    n2: usize,
    mu_psi: f64,
    sigma_psi: f64,
    mu_beta: f64,
    sigma_beta: f64,
    prior_probs: Option<[f64; 4]>,
    ci_level: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let prior = AbTestPrior {
        mu_psi,
        sigma_psi,
        mu_beta,
        sigma_beta,
        prior_probs: prior_probs.unwrap_or([0.0, 0.25, 0.25, 0.5]),
    };
    let res = py
        .allow_threads(|| ab_test_bf(y1, n1, y2, n2, &prior, ci_level))
        .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("log_bf10", res.log_bf10)?;
    d.set_item("log_bf_plus_0", res.log_bf_plus_0)?;
    d.set_item("log_bf_minus_0", res.log_bf_minus_0)?;
    d.set_item("bf10", res.bf10)?;
    d.set_item("bf_plus_0", res.bf_plus_0)?;
    d.set_item("bf_minus_0", res.bf_minus_0)?;
    d.set_item("post_probs", res.post_probs.to_vec())?;
    d.set_item("psi_mean", res.psi_mean)?;
    d.set_item("psi_sd", res.psi_sd)?;
    d.set_item("psi_median", res.psi_median)?;
    d.set_item("psi_ci_lower", res.psi_ci_lower)?;
    d.set_item("psi_ci_upper", res.psi_ci_upper)?;
    Ok(d)
}

/// Exact Bayesian Pearson correlation from `(r, n)` (Ly et al., 2016).
#[pyfunction]
#[pyo3(signature = (r, n, kappa=1.0, alternative="two-sided", ci_level=0.95))]
fn py_pearson_bf_from_stat<'py>(
    py: Python<'py>,
    r: f64,
    n: usize,
    kappa: f64,
    alternative: &str,
    ci_level: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let res = py
        .allow_threads(|| pearson_bf_from_stat(r, n, kappa, alt, ci_level))
        .map_err(to_py_err)?;
    corr_result_to_py(py, &res)
}

/// Exact Bayesian Pearson correlation on raw vectors `(x, y)`.
#[pyfunction]
#[pyo3(signature = (x, y, kappa=1.0, alternative="two-sided", ci_level=0.95))]
fn py_pearson_bf<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Vec<f64>,
    kappa: f64,
    alternative: &str,
    ci_level: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let res = py
        .allow_threads(|| pearson_bf(&x, &y, kappa, alt, ci_level))
        .map_err(to_py_err)?;
    corr_result_to_py(py, &res)
}

/// Exact Bayesian Kendall's tau correlation from `(tau, n)` (van Doorn et al., 2018).
#[pyfunction]
#[pyo3(signature = (tau, n, kappa=1.0, alternative="two-sided", ci_level=0.95))]
fn py_kendall_bf_from_stat<'py>(
    py: Python<'py>,
    tau: f64,
    n: usize,
    kappa: f64,
    alternative: &str,
    ci_level: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let res = py
        .allow_threads(|| kendall_bf_from_stat(tau, n, kappa, alt, ci_level))
        .map_err(to_py_err)?;
    corr_result_to_py(py, &res)
}

/// Exact Bayesian Kendall's tau correlation on raw vectors `(x, y)`.
#[pyfunction]
#[pyo3(signature = (x, y, kappa=1.0, alternative="two-sided", ci_level=0.95))]
fn py_kendall_bf<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Vec<f64>,
    kappa: f64,
    alternative: &str,
    ci_level: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let res = py
        .allow_threads(|| kendall_bf(&x, &y, kappa, alt, ci_level))
        .map_err(to_py_err)?;
    corr_result_to_py(py, &res)
}

/// Parallel Latent-Normal Gibbs Bayesian Spearman's rho correlation (van Doorn et al., 2020).
#[pyfunction]
#[pyo3(signature = (x, y, kappa=1.0, alternative="two-sided", n_samples=1000, n_chains=4, ci_level=0.95, seed=42))]
#[allow(clippy::too_many_arguments)]
fn py_spearman_bf<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Vec<f64>,
    kappa: f64,
    alternative: &str,
    n_samples: usize,
    n_chains: usize,
    ci_level: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let res = py
        .allow_threads(|| spearman_bf(&x, &y, kappa, alt, n_samples, n_chains, ci_level, seed))
        .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("stat", res.stat)?;
    d.set_item("n", res.n)?;
    d.set_item("kappa", res.kappa)?;
    d.set_item("log_bf10", res.log_bf10)?;
    d.set_item("bf10", res.bf10)?;
    d.set_item("bf01", res.bf01)?;
    d.set_item("r_hat", res.r_hat)?;
    d.set_item("post_median", res.post_median)?;
    d.set_item("ci_lower", res.ci_lower)?;
    d.set_item("ci_upper", res.ci_upper)?;
    d.set_item("ci_level", res.ci_level)?;
    Ok(d)
}

/// Bayesian Linear Regression with BMA (`BAS::bas.lm` equivalent).
#[pyfunction]
#[pyo3(signature = (
    y,
    x_cols,
    names=None,
    prior="jzs",
    rscale=0.354,
    alpha=3.0,
    model_prior="beta-binomial",
    mp_alpha=1.0,
    mp_beta=1.0,
    mp_prob=0.5,
    mp_u=1.0,
    mp_lambda=1.0,
    include_always=None,
    exact_max_p=16,
    mcmc_iterations=10000,
    mcmc_chains=4,
    seed=42,
    ci_level=0.95,
    weights=None,
    groups=None,
    parents=None
))]
#[allow(clippy::too_many_arguments)]
fn py_bas_lm<'py>(
    py: Python<'py>,
    y: Vec<f64>,
    x_cols: Vec<Vec<f64>>,
    names: Option<Vec<String>>,
    prior: &str,
    rscale: f64,
    alpha: f64,
    model_prior: &str,
    mp_alpha: f64,
    mp_beta: f64,
    mp_prob: f64,
    mp_u: f64,
    mp_lambda: f64,
    include_always: Option<Vec<usize>>,
    exact_max_p: usize,
    mcmc_iterations: usize,
    mcmc_chains: usize,
    seed: u64,
    ci_level: f64,
    weights: Option<Vec<f64>>,
    groups: Option<Vec<Vec<usize>>>,
    parents: Option<Vec<Vec<usize>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = x_cols.len();
    let pred_names = names.unwrap_or_else(|| (1..=p).map(|i| format!("x{i}")).collect());
    let lin_prior = match prior {
        "jzs" | "JZS" => BasLinearPrior::Jzs { rscale },
        "g-prior" | "g_prior" | "gPrior" => BasLinearPrior::GPrior { alpha },
        "hyper-g" | "hyper_g" | "hyperG" => BasLinearPrior::HyperG { alpha },
        "hyper-g-n" | "hyper_g_n" | "hyperGN" => BasLinearPrior::HyperGN { alpha },
        "hyper-g-laplace" | "hyper_g_laplace" | "hyperGLaplace" => {
            BasLinearPrior::HyperGLaplace { alpha }
        }
        "eb-local" | "eb_local" | "EB-local" | "ebLocal" => BasLinearPrior::EbLocal,
        "bic" | "BIC" => BasLinearPrior::Bic,
        "aic" | "AIC" => BasLinearPrior::Aic,
        other => {
            return Err(PyValueError::new_err(format!(
                "Invalid bas_lm prior '{other}'. Expected 'jzs', 'g-prior', 'hyper-g', 'hyper-g-n', 'hyper-g-laplace', 'eb-local', 'bic', or 'aic'."
            )))
        }
    };
    let mp = parse_bas_model_prior(model_prior, mp_alpha, mp_beta, mp_prob, mp_u, mp_lambda)?;
    let cfg = BasLinearConfig {
        prior: lin_prior,
        model_prior: mp,
        include_always: include_always.unwrap_or_default(),
        weights,
        groups,
        parents,
        exact_max_p,
        mcmc_iterations,
        mcmc_chains,
        seed,
        credible_interval: ci_level,
    };
    let res = py
        .allow_threads(|| bas_lm(&y, &x_cols, &pred_names, &cfg))
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("n", res.n)?;
    out.set_item("n_predictors", res.n_predictors)?;
    out.set_item("n_models_evaluated", res.n_models_evaluated)?;
    out.set_item("exact", res.exact)?;
    out.set_item("null_log_marg", res.null_log_marg)?;
    out.set_item("null_prior_prob", res.null_prior_prob)?;
    out.set_item("null_fit_stat", res.null_fit_stat)?;
    out.set_item("models", bas_models_to_py(py, &res.models)?)?;
    out.set_item("coefficients", bas_coeffs_to_py(py, &res.coefficients)?)?;
    Ok(out)
}

/// Bayesian Logistic Regression with BMA (`BAS::bas.glm(..., family=binomial())` equivalent).
#[pyfunction]
#[pyo3(signature = (
    y,
    x_cols,
    names=None,
    prior="cch",
    alpha=1.0,
    beta=2.0,
    s=0.0,
    g=0.0,
    model_prior="beta-binomial",
    mp_alpha=1.0,
    mp_beta=1.0,
    mp_prob=0.5,
    mp_u=1.0,
    mp_lambda=1.0,
    include_always=None,
    exact_max_p=13,
    mcmc_iterations=5000,
    mcmc_chains=4,
    seed=42,
    ci_level=0.95,
    weights=None,
    groups=None,
    parents=None
))]
#[allow(clippy::too_many_arguments)]
fn py_bas_glm_logistic<'py>(
    py: Python<'py>,
    y: Vec<f64>,
    x_cols: Vec<Vec<f64>>,
    names: Option<Vec<String>>,
    prior: &str,
    alpha: f64,
    beta: f64,
    s: f64,
    g: f64,
    model_prior: &str,
    mp_alpha: f64,
    mp_beta: f64,
    mp_prob: f64,
    mp_u: f64,
    mp_lambda: f64,
    include_always: Option<Vec<usize>>,
    exact_max_p: usize,
    mcmc_iterations: usize,
    mcmc_chains: usize,
    seed: u64,
    ci_level: f64,
    weights: Option<Vec<f64>>,
    groups: Option<Vec<Vec<usize>>>,
    parents: Option<Vec<Vec<usize>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = x_cols.len();
    let pred_names = names.unwrap_or_else(|| (1..=p).map(|i| format!("x{i}")).collect());
    let log_prior = match prior {
        "cch" | "CCH" => BasLogisticPrior::Cch { alpha, beta, s },
        "robust" => BasLogisticPrior::Robust,
        "intrinsic" => BasLogisticPrior::Intrinsic,
        "beta-prime" | "beta_prime" | "beta.prime" | "betaPrime" => BasLogisticPrior::BetaPrime,
        "g-prior" | "g_prior" | "g.prior" | "gPrior" => BasLogisticPrior::GPrior { g },
        "eb-local" | "eb_local" | "EB.local" | "EB-local" | "ebLocal" => BasLogisticPrior::EbLocal,
        "bic" | "BIC" => BasLogisticPrior::Bic,
        "aic" | "AIC" => BasLogisticPrior::Aic,
        other => {
            return Err(PyValueError::new_err(format!(
                "Invalid bas_glm_logistic prior '{other}'. Expected 'cch', 'robust', 'intrinsic', 'beta-prime', 'g-prior', 'eb-local', 'bic', or 'aic'."
            )))
        }
    };
    let mp = parse_bas_model_prior(model_prior, mp_alpha, mp_beta, mp_prob, mp_u, mp_lambda)?;
    let cfg = BasLogisticConfig {
        prior: log_prior,
        model_prior: mp,
        include_always: include_always.unwrap_or_default(),
        weights,
        groups,
        parents,
        exact_max_p,
        mcmc_iterations,
        mcmc_chains,
        seed,
        credible_interval: ci_level,
    };
    let res = py
        .allow_threads(|| bas_glm_logistic(&y, &x_cols, &pred_names, &cfg))
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("n", res.n)?;
    out.set_item("n_predictors", res.n_predictors)?;
    out.set_item("n_models_evaluated", res.n_models_evaluated)?;
    out.set_item("exact", res.exact)?;
    out.set_item("null_log_marg", res.null_log_marg)?;
    out.set_item("null_prior_prob", res.null_prior_prob)?;
    out.set_item("null_fit_stat", res.null_fit_stat)?;
    out.set_item("models", bas_models_to_py(py, &res.models)?)?;
    out.set_item("coefficients", bas_coeffs_to_py(py, &res.coefficients)?)?;
    Ok(out)
}

/// Single linear model Bayes factor (`lmBF`) against the intercept-only null model.
#[pyfunction]
#[pyo3(signature = (
    y,
    fixed_factors,
    random_factors,
    covariates,
    terms,
    rscale_fixed=0.5,
    rscale_random=1.0,
    rscale_cont=0.3535533905932738,
    rscale_effects=None,
    method="auto",
    iterations=10000,
    seed=42,
    factor_levels=None
))]
#[allow(clippy::too_many_arguments)]
fn py_lm_bf<'py>(
    py: Python<'py>,
    y: Vec<f64>,
    fixed_factors: BTreeMap<String, Vec<String>>,
    random_factors: BTreeMap<String, Vec<String>>,
    covariates: BTreeMap<String, Vec<f64>>,
    terms: Vec<Vec<String>>,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Option<BTreeMap<String, f64>>,
    method: &str,
    iterations: usize,
    seed: u64,
    factor_levels: Option<BTreeMap<String, Vec<String>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let int_method = parse_method(method)?;
    let dt = build_data_table(y, fixed_factors, random_factors, covariates, factor_levels)?;
    let term_objs: Vec<Term> = terms.into_iter().map(Term::new).collect();
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: rscale_effects.unwrap_or_default(),
    };
    let cfg = LmBfConfig {
        method: int_method,
        iterations,
        seed,
    };

    let res = py
        .allow_threads(|| lm_bf(&dt, &term_objs, &rscales, &cfg))
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    out.set_item("log_bf10", res.log_bf10)?;
    out.set_item("bf10", res.log_bf10.exp())?;
    out.set_item("rel_error", res.rel_error)?;
    out.set_item("backend", res.backend)?;
    Ok(out)
}

/// Full parallel Bayesian ANOVA / ANCOVA / RM-ANOVA.
#[pyfunction]
#[pyo3(signature = (
    y,
    fixed_factors,
    random_factors,
    covariates,
    terms,
    nuisance_flags,
    rscale_fixed=0.5,
    rscale_random=1.0,
    rscale_cont=0.3535533905932738,
    rscale_effects=None,
    model_prior="uniform",
    prior_alpha=1.0,
    prior_beta=1.0,
    prior_p=0.5,
    enforce_marginality=true,
    method="auto",
    iterations=10000,
    seed=42,
    factor_levels=None
))]
#[allow(clippy::too_many_arguments)]
fn py_anova_bf<'py>(
    py: Python<'py>,
    y: Vec<f64>,
    fixed_factors: BTreeMap<String, Vec<String>>,
    random_factors: BTreeMap<String, Vec<String>>,
    covariates: BTreeMap<String, Vec<f64>>,
    terms: Vec<Vec<String>>,
    nuisance_flags: Vec<bool>,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Option<BTreeMap<String, f64>>,
    model_prior: &str,
    prior_alpha: f64,
    prior_beta: f64,
    prior_p: f64,
    enforce_marginality: bool,
    method: &str,
    iterations: usize,
    seed: u64,
    factor_levels: Option<BTreeMap<String, Vec<String>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let int_method = parse_method(method)?;
    let mp = parse_model_prior(model_prior, prior_alpha, prior_beta, prior_p)?;
    let dt = build_data_table(y, fixed_factors, random_factors, covariates, factor_levels)?;

    let term_objs: Vec<Term> = terms.into_iter().map(Term::new).collect();
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: rscale_effects.unwrap_or_default(),
    };
    let cfg = AnovaConfig {
        model_prior: mp,
        enforce_marginality,
        lm_config: LmBfConfig {
            method: int_method,
            iterations,
            seed,
        },
    };

    let res = py
        .allow_threads(|| anova_bf(&dt, &term_objs, &nuisance_flags, &rscales, &cfg))
        .map_err(to_py_err)?;

    let out = PyDict::new(py);
    let mut py_models = Vec::with_capacity(res.models.len());
    for m in &res.models {
        let md = PyDict::new(py);
        md.set_item("label", &m.label)?;
        md.set_item("prior_prob", m.prior_prob)?;
        md.set_item("post_prob", m.post_prob)?;
        md.set_item("bf_m", m.bf_m)?;
        md.set_item("log_bf10", m.log_bf10)?;
        md.set_item("bf10", m.bf10)?;
        md.set_item("rel_error", m.rel_error)?;
        py_models.push(md);
    }
    out.set_item("models", py_models)?;

    let map_effects = |effs: &[EffectsRow]| -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut v = Vec::with_capacity(effs.len());
        for e in effs {
            let ed = PyDict::new(py);
            ed.set_item("effect", &e.effect)?;
            ed.set_item("p_incl", e.p_incl)?;
            ed.set_item("p_excl", e.p_excl)?;
            ed.set_item("p_incl_data", e.p_incl_data)?;
            ed.set_item("p_excl_data", e.p_excl_data)?;
            ed.set_item("bf_incl", e.bf_incl)?;
            v.push(ed);
        }
        Ok(v)
    };
    out.set_item("effects_all_models", map_effects(&res.effects_all_models)?)?;
    out.set_item(
        "effects_matched_models",
        map_effects(&res.effects_matched_models)?,
    )?;

    Ok(out)
}

/// Parallel Gibbs posterior sampling for a specific JZS linear model.
#[pyfunction]
#[pyo3(signature = (
    y,
    fixed_factors,
    random_factors,
    covariates,
    terms,
    rscale_fixed=0.5,
    rscale_random=1.0,
    rscale_cont=0.3535533905932738,
    rscale_effects=None,
    iterations=4000,
    n_chains=4,
    ci_level=0.95,
    seed=42,
    factor_levels=None,
    return_samples=false
))]
#[allow(clippy::too_many_arguments)]
fn py_sample_posterior<'py>(
    py: Python<'py>,
    y: Vec<f64>,
    fixed_factors: BTreeMap<String, Vec<String>>,
    random_factors: BTreeMap<String, Vec<String>>,
    covariates: BTreeMap<String, Vec<f64>>,
    terms: Vec<Vec<String>>,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Option<BTreeMap<String, f64>>,
    iterations: usize,
    n_chains: usize,
    ci_level: f64,
    seed: u64,
    factor_levels: Option<BTreeMap<String, Vec<String>>>,
    return_samples: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let dt = build_data_table(y, fixed_factors, random_factors, covariates, factor_levels)?;

    let term_objs: Vec<Term> = terms.into_iter().map(Term::new).collect();
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: rscale_effects.unwrap_or_default(),
    };

    let post = py
        .allow_threads(|| {
            let idx: Vec<usize> = (0..term_objs.len()).collect();
            // Pure fixed/continuous models (k_max == 0) have no subject-level params: use exact O(1) streaming sampler!
            if let Some(stream) = StreamingMaximalDesign::try_build_from_table(&dt, &term_objs, &rscales)? {
                if stream.k_max == 0 {
                    return sample_posterior_streaming(
                        &stream,
                        &idx,
                        iterations,
                        n_chains,
                        ci_level,
                        seed,
                    );
                }
            }
            let design = MaximalDesign::build(&dt, &term_objs, &rscales)?;
            sample_posterior(&design, &idx, iterations, n_chains, ci_level, seed)
        })
        .map_err(to_py_err)?;

    posterior_result_to_py(py, &post, return_samples)
}

fn posterior_result_to_py<'py>(
    py: Python<'py>,
    post: &PosteriorResult,
    return_samples: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    let mut sums = Vec::with_capacity(post.summaries.len());
    for s in &post.summaries {
        let sd = PyDict::new(py);
        sd.set_item("name", &s.name)?;
        sd.set_item("mean", s.mean)?;
        sd.set_item("sd", s.sd)?;
        sd.set_item("median", s.median)?;
        sd.set_item("ci_lower", s.ci_lower)?;
        sd.set_item("ci_upper", s.ci_upper)?;
        sums.push(sd);
    }
    out.set_item("summaries", sums)?;
    out.set_item("r_squared_mean", post.r_squared_mean)?;
    out.set_item("r_squared_sd", post.r_squared_sd)?;
    out.set_item("r_squared_ci_lower", post.r_squared_ci_lower)?;
    out.set_item("r_squared_ci_upper", post.r_squared_ci_upper)?;
    out.set_item("n_samples", post.n_samples)?;
    if return_samples {
        out.set_item("r_squared_draws", &post.r_squared_draws)?;
        let pd = PyDict::new(py);
        for (nm, draws) in &post.param_draws {
            pd.set_item(nm, draws)?;
        }
        out.set_item("param_draws", pd)?;
    }
    Ok(out)
}

/// Diagnostic: evaluate exact conditional `log h(g)` and `log h(g) + log p(g)` at `log_g`
/// via both dense Cholesky and (when applicable) the Schur-complement fast path.
#[pyfunction]
#[pyo3(signature = (
    y,
    fixed_factors,
    random_factors,
    covariates,
    terms,
    log_g,
    rscale_fixed=0.5,
    rscale_random=1.0,
    rscale_cont=0.3535533905932738,
    rscale_effects=None,
    factor_levels=None
))]
#[allow(clippy::too_many_arguments)]
fn py_eval_log_integrand<'py>(
    py: Python<'py>,
    y: Vec<f64>,
    fixed_factors: BTreeMap<String, Vec<String>>,
    random_factors: BTreeMap<String, Vec<String>>,
    covariates: BTreeMap<String, Vec<f64>>,
    terms: Vec<Vec<String>>,
    log_g: Vec<f64>,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Option<BTreeMap<String, f64>>,
    factor_levels: Option<BTreeMap<String, Vec<String>>>,
) -> PyResult<Bound<'py, PyDict>> {
    let dt = build_data_table(y, fixed_factors, random_factors, covariates, factor_levels)?;
    let term_objs: Vec<Term> = terms.into_iter().map(Term::new).collect();
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: rscale_effects.unwrap_or_default(),
    };
    let design = MaximalDesign::build(&dt, &term_objs, &rscales).map_err(to_py_err)?;
    let idx: Vec<usize> = (0..term_objs.len()).collect();
    let sub = design.slice_submodel(&idx);
    let mut g_labels: Vec<String> = Vec::new();
    for &ti in &sub.term_indices {
        if design.blocks[ti].kind != TermKind::Continuous {
            g_labels.push(design.blocks[ti].term.label());
        }
    }
    if sub.p_cont > 0 {
        g_labels.push("continuous".to_string());
    }
    let eval = SubModelEvaluator::new(sub);
    if log_g.len() != eval.dim() {
        return Err(PyValueError::new_err(format!(
            "log_g length {} != model g-block count {} ({:?})",
            log_g.len(),
            eval.dim(),
            g_labels
        )));
    }
    let log_h_dense = eval.eval_dense(&log_g);
    let log_h_schur = eval
        .suff
        .schur
        .as_ref()
        .map(|sc| eval.eval_schur(sc, &log_g));
    let log_target = eval.log_target(&log_g);

    let out = PyDict::new(py);
    out.set_item("g_labels", g_labels)?;
    out.set_item("backend", eval.backend_name())?;
    out.set_item("log_h_dense", log_h_dense)?;
    out.set_item("log_h_schur", log_h_schur)?;
    out.set_item("log_target", log_target)?;
    Ok(out)
}

/// Bayesian post-hoc pairwise comparisons with optional Westfall-Johnson-Utts multiplicity correction.
#[pyfunction]
#[pyo3(signature = (y, factor_vals, paired=false, null_control=true, rscale=0.7071067811865476, levels=None))]
fn py_post_hoc_comparisons<'py>(
    py: Python<'py>,
    y: Vec<f64>,
    factor_vals: Vec<String>,
    paired: bool,
    null_control: bool,
    rscale: f64,
    levels: Option<Vec<String>>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut dt = DataTable::new(y).map_err(to_py_err)?;
    if let Some(lvls) = levels {
        dt.add_factor_with_levels("factor", &factor_vals, lvls, FactorKind::Fixed)
            .map_err(to_py_err)?;
    } else {
        dt.add_factor("factor", &factor_vals, FactorKind::Fixed)
            .map_err(to_py_err)?;
    }
    let rows = py
        .allow_threads(|| post_hoc_comparisons(&dt, "factor", paired, null_control, rscale))
        .map_err(to_py_err)?;
    let mut out = Vec::with_capacity(rows.len());
    for r in &rows {
        let d = PyDict::new(py);
        d.set_item("level_1", &r.level_1)?;
        d.set_item("level_2", &r.level_2)?;
        d.set_item("prior_odds", r.prior_odds)?;
        d.set_item("post_odds", r.post_odds)?;
        d.set_item("log_bf10_uncorrected", r.log_bf10_uncorrected)?;
        d.set_item("bf10_uncorrected", r.bf10_uncorrected)?;
        d.set_item("rel_error", r.rel_error)?;
        out.push(d);
    }
    Ok(out)
}

/// Zero-copy wide Bayesian Repeated Measures ANOVA (O(1) RAM & compute in `N` subjects!).
#[pyfunction]
#[pyo3(signature = (
    cells,
    rm_factors,
    between_factors,
    covariates,
    subject_col,
    terms,
    nuisance_flags,
    rscale_fixed=0.5,
    rscale_random=1.0,
    rscale_cont=0.3535533905932738,
    rscale_effects=None,
    model_prior="uniform",
    prior_alpha=1.0,
    prior_beta=1.0,
    prior_p=0.5,
    enforce_marginality=true,
    method="auto",
    iterations=10000,
    seed=42
))]
#[allow(clippy::too_many_arguments)]
fn py_anova_bf_wide<'py>(
    py: Python<'py>,
    cells: Vec<Bound<'py, PyAny>>,
    rm_factors: Vec<(String, usize)>,
    between_factors: Vec<(String, usize, Bound<'py, PyAny>)>,
    covariates: Vec<(String, Bound<'py, PyAny>)>,
    subject_col: &str,
    terms: Vec<Vec<String>>,
    nuisance_flags: Vec<bool>,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Option<BTreeMap<String, f64>>,
    model_prior: &str,
    prior_alpha: f64,
    prior_beta: f64,
    prior_p: f64,
    enforce_marginality: bool,
    method: &str,
    iterations: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let int_method = parse_method(method)?;
    let mp = parse_model_prior(model_prior, prior_alpha, prior_beta, prior_p)?;

    let cell_bufs: Vec<PySlice<f64>> = cells
        .iter()
        .map(extract_f64_slice)
        .collect::<PyResult<_>>()?;
    if cell_bufs.is_empty() {
        return Err(PyValueError::new_err("At least 2 RM cells are required"));
    }
    let n_subjects = cell_bufs[0].as_slice().len();

    let bs_bufs: Vec<(String, usize, PySlice<u32>)> = between_factors
        .into_iter()
        .map(|(name, nl, obj)| Ok((name, nl, extract_u32_slice(&obj)?)))
        .collect::<PyResult<_>>()?;

    let cov_bufs: Vec<(String, PySlice<f64>)> = covariates
        .into_iter()
        .map(|(name, obj)| Ok((name, extract_f64_slice(&obj)?)))
        .collect::<PyResult<_>>()?;

    let term_objs: Vec<Term> = terms.into_iter().map(Term::new).collect();
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: rscale_effects.unwrap_or_default(),
    };
    let cfg = AnovaConfig {
        model_prior: mp,
        enforce_marginality,
        lm_config: LmBfConfig {
            method: int_method,
            iterations,
            seed,
        },
    };
    let subj_name = subject_col.to_string();

    let res = py
        .allow_threads(|| {
            let wide = WideRmData {
                n_subjects,
                subject_col: subj_name,
                cells: cell_bufs.iter().map(|b| b.as_slice()).collect(),
                rm_factors,
                between_factors: bs_bufs
                    .iter()
                    .map(|(n, nl, b)| (n.clone(), *nl, b.as_slice()))
                    .collect(),
                covariates: cov_bufs
                    .iter()
                    .map(|(n, b)| (n.clone(), b.as_slice()))
                    .collect(),
                factor_levels: BTreeMap::new(),
            };
            anova_bf_wide(&wide, &term_objs, &nuisance_flags, &rscales, &cfg)
        })
        .map_err(to_py_err)?;

    // `cell_bufs`, `bs_bufs`, `cov_bufs` drop here while GIL is held.
    anova_result_to_py(py, &res)
}

/// Evaluate a custom list of submodels from ONE single-pass streaming scan of wide RM columns
/// (used for 2-way/3-way RM-ANOVA with per-model random slopes).
#[pyfunction]
#[pyo3(signature = (
    cells,
    rm_factors,
    between_factors,
    covariates,
    subject_col,
    all_terms,
    model_term_indices,
    rscale_fixed=0.5,
    rscale_random=1.0,
    rscale_cont=0.3535533905932738,
    rscale_effects=None,
    method="auto",
    iterations=10000,
    seed=42
))]
#[allow(clippy::too_many_arguments)]
fn py_eval_models_wide<'py>(
    py: Python<'py>,
    cells: Vec<Bound<'py, PyAny>>,
    rm_factors: Vec<(String, usize)>,
    between_factors: Vec<(String, usize, Bound<'py, PyAny>)>,
    covariates: Vec<(String, Bound<'py, PyAny>)>,
    subject_col: &str,
    all_terms: Vec<Vec<String>>,
    model_term_indices: Vec<Vec<usize>>,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Option<BTreeMap<String, f64>>,
    method: &str,
    iterations: usize,
    seed: u64,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let int_method = parse_method(method)?;

    let cell_bufs: Vec<PySlice<f64>> = cells
        .iter()
        .map(extract_f64_slice)
        .collect::<PyResult<_>>()?;
    if cell_bufs.is_empty() {
        return Err(PyValueError::new_err("At least 2 RM cells are required"));
    }
    let n_subjects = cell_bufs[0].as_slice().len();

    let bs_bufs: Vec<(String, usize, PySlice<u32>)> = between_factors
        .into_iter()
        .map(|(name, nl, obj)| Ok((name, nl, extract_u32_slice(&obj)?)))
        .collect::<PyResult<_>>()?;

    let cov_bufs: Vec<(String, PySlice<f64>)> = covariates
        .into_iter()
        .map(|(name, obj)| Ok((name, extract_f64_slice(&obj)?)))
        .collect::<PyResult<_>>()?;

    let term_objs: Vec<Term> = all_terms.into_iter().map(Term::new).collect();
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: rscale_effects.unwrap_or_default(),
    };
    let cfg = LmBfConfig {
        method: int_method,
        iterations,
        seed,
    };
    let subj_name = subject_col.to_string();

    let results = py
        .allow_threads(|| {
            let wide = WideRmData {
                n_subjects,
                subject_col: subj_name,
                cells: cell_bufs.iter().map(|b| b.as_slice()).collect(),
                rm_factors,
                between_factors: bs_bufs
                    .iter()
                    .map(|(n, nl, b)| (n.clone(), *nl, b.as_slice()))
                    .collect(),
                covariates: cov_bufs
                    .iter()
                    .map(|(n, b)| (n.clone(), b.as_slice()))
                    .collect(),
                factor_levels: BTreeMap::new(),
            };
            eval_models_wide(&wide, &term_objs, &model_term_indices, &rscales, &cfg)
        })
        .map_err(to_py_err)?;

    let mut out = Vec::with_capacity(results.len());
    for res in results {
        let d = PyDict::new(py);
        d.set_item("log_bf10", res.log_bf10)?;
        d.set_item("bf10", res.log_bf10.exp())?;
        d.set_item("rel_error", res.rel_error)?;
        d.set_item("backend", res.backend)?;
        out.push(d);
    }
    Ok(out)
}

/// Zero-copy wide RM-ANOVA single-model exact collapsed posterior sampler (O(1) in `N` subjects!).
#[pyfunction]
#[pyo3(signature = (
    cells,
    rm_factors,
    between_factors,
    covariates,
    subject_col,
    terms,
    factor_levels=None,
    rscale_fixed=0.5,
    rscale_random=1.0,
    rscale_cont=0.3535533905932738,
    rscale_effects=None,
    iterations=4000,
    n_chains=4,
    ci_level=0.95,
    seed=42,
    return_samples=false
))]
#[allow(clippy::too_many_arguments)]
fn py_sample_posterior_wide<'py>(
    py: Python<'py>,
    cells: Vec<Bound<'py, PyAny>>,
    rm_factors: Vec<(String, usize)>,
    between_factors: Vec<(String, usize, Bound<'py, PyAny>)>,
    covariates: Vec<(String, Bound<'py, PyAny>)>,
    subject_col: &str,
    terms: Vec<Vec<String>>,
    factor_levels: Option<BTreeMap<String, Vec<String>>>,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Option<BTreeMap<String, f64>>,
    iterations: usize,
    n_chains: usize,
    ci_level: f64,
    seed: u64,
    return_samples: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let cell_bufs: Vec<PySlice<f64>> = cells
        .iter()
        .map(extract_f64_slice)
        .collect::<PyResult<_>>()?;
    if cell_bufs.is_empty() {
        return Err(PyValueError::new_err("At least 2 RM cells are required"));
    }
    let n_subjects = cell_bufs[0].as_slice().len();

    let bs_bufs: Vec<(String, usize, PySlice<u32>)> = between_factors
        .into_iter()
        .map(|(name, nl, obj)| Ok((name, nl, extract_u32_slice(&obj)?)))
        .collect::<PyResult<_>>()?;

    let cov_bufs: Vec<(String, PySlice<f64>)> = covariates
        .into_iter()
        .map(|(name, obj)| Ok((name, extract_f64_slice(&obj)?)))
        .collect::<PyResult<_>>()?;

    let term_objs: Vec<Term> = terms.into_iter().map(Term::new).collect();
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: rscale_effects.unwrap_or_default(),
    };
    let subj_name = subject_col.to_string();
    let fl_map = factor_levels.unwrap_or_default();

    let post = py
        .allow_threads(|| {
            let wide = WideRmData {
                n_subjects,
                subject_col: subj_name,
                cells: cell_bufs.iter().map(|b| b.as_slice()).collect(),
                rm_factors,
                between_factors: bs_bufs
                    .iter()
                    .map(|(n, nl, b)| (n.clone(), *nl, b.as_slice()))
                    .collect(),
                covariates: cov_bufs
                    .iter()
                    .map(|(n, b)| (n.clone(), b.as_slice()))
                    .collect(),
                factor_levels: fl_map,
            };
            sample_posterior_wide(
                &wide, &term_objs, &rscales, iterations, n_chains, ci_level, seed,
            )
        })
        .map_err(to_py_err)?;

    posterior_result_to_py(py, &post, return_samples)
}

/// Zero-copy wide RM-ANOVA multi-model exact collapsed posterior sampler from ONE streaming scan,
/// parallelized across all models (used for BMA model-averaged posterior estimates & plots).
#[pyfunction]
#[pyo3(signature = (
    cells,
    rm_factors,
    between_factors,
    covariates,
    subject_col,
    all_terms,
    model_specs,
    factor_levels=None,
    rscale_fixed=0.5,
    rscale_random=1.0,
    rscale_cont=0.3535533905932738,
    rscale_effects=None,
    ci_level=0.95,
    return_samples=false
))]
#[allow(clippy::too_many_arguments)]
fn py_sample_models_posterior_wide<'py>(
    py: Python<'py>,
    cells: Vec<Bound<'py, PyAny>>,
    rm_factors: Vec<(String, usize)>,
    between_factors: Vec<(String, usize, Bound<'py, PyAny>)>,
    covariates: Vec<(String, Bound<'py, PyAny>)>,
    subject_col: &str,
    all_terms: Vec<Vec<String>>,
    model_specs: Vec<(Vec<usize>, usize, usize, u64)>,
    factor_levels: Option<BTreeMap<String, Vec<String>>>,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Option<BTreeMap<String, f64>>,
    ci_level: f64,
    return_samples: bool,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let cell_bufs: Vec<PySlice<f64>> = cells
        .iter()
        .map(extract_f64_slice)
        .collect::<PyResult<_>>()?;
    if cell_bufs.is_empty() {
        return Err(PyValueError::new_err("At least 2 RM cells are required"));
    }
    let n_subjects = cell_bufs[0].as_slice().len();

    let bs_bufs: Vec<(String, usize, PySlice<u32>)> = between_factors
        .into_iter()
        .map(|(name, nl, obj)| Ok((name, nl, extract_u32_slice(&obj)?)))
        .collect::<PyResult<_>>()?;

    let cov_bufs: Vec<(String, PySlice<f64>)> = covariates
        .into_iter()
        .map(|(name, obj)| Ok((name, extract_f64_slice(&obj)?)))
        .collect::<PyResult<_>>()?;

    let term_objs: Vec<Term> = all_terms.into_iter().map(Term::new).collect();
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: rscale_effects.unwrap_or_default(),
    };
    let subj_name = subject_col.to_string();
    let fl_map = factor_levels.unwrap_or_default();

    let results = py
        .allow_threads(|| {
            let wide = WideRmData {
                n_subjects,
                subject_col: subj_name,
                cells: cell_bufs.iter().map(|b| b.as_slice()).collect(),
                rm_factors,
                between_factors: bs_bufs
                    .iter()
                    .map(|(n, nl, b)| (n.clone(), *nl, b.as_slice()))
                    .collect(),
                covariates: cov_bufs
                    .iter()
                    .map(|(n, b)| (n.clone(), b.as_slice()))
                    .collect(),
                factor_levels: fl_map,
            };
            sample_models_posterior_wide(&wide, &term_objs, &model_specs, &rscales, ci_level)
        })
        .map_err(to_py_err)?;

    let mut out = Vec::with_capacity(results.len());
    for post in &results {
        out.push(posterior_result_to_py(py, post, return_samples)?);
    }
    Ok(out)
}

/// Parallel sequential Bayesian binomial trajectory.
#[pyfunction]
#[pyo3(signature = (is_success, theta0=0.5, prior_a=1.0, prior_b=1.0, alternative="two-sided", checkpoints=None))]
fn py_binomial_sequential<'py>(
    py: Python<'py>,
    is_success: Vec<bool>,
    theta0: f64,
    prior_a: f64,
    prior_b: f64,
    alternative: &str,
    checkpoints: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let rows = py
        .allow_threads(|| {
            binomial_sequential(
                &is_success,
                checkpoints.as_deref(),
                theta0,
                prior_a,
                prior_b,
                alt,
            )
        })
        .map_err(to_py_err)?;
    let n_vals: Vec<usize> = rows.iter().map(|&(k, _)| k).collect();
    let log_bf10: Vec<f64> = rows.iter().map(|&(_, lbf)| lbf).collect();
    let bf10: Vec<f64> = log_bf10.iter().map(|&lbf| lbf.exp()).collect();

    let d = PyDict::new(py);
    d.set_item("n", n_vals)?;
    d.set_item("log_bf10", log_bf10)?;
    d.set_item("bf10", bf10)?;
    Ok(d)
}

/// Parallel robustness curve for Pearson correlation across a `kappas` grid.
#[pyfunction]
#[pyo3(signature = (r, n, kappas, alternative="two-sided"))]
fn py_pearson_robustness_curve<'py>(
    py: Python<'py>,
    r: f64,
    n: usize,
    kappas: Vec<f64>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let rows = py
        .allow_threads(|| pearson_robustness_curve(r, n, &kappas, alt))
        .map_err(to_py_err)?;
    let sc: Vec<f64> = rows.iter().map(|&(k, _)| k).collect();
    let log_bf10: Vec<f64> = rows.iter().map(|&(_, lbf)| lbf).collect();
    let bf10: Vec<f64> = log_bf10.iter().map(|&lbf| lbf.exp()).collect();

    let d = PyDict::new(py);
    d.set_item("rscale", sc)?;
    d.set_item("log_bf10", log_bf10)?;
    d.set_item("bf10", bf10)?;
    Ok(d)
}

/// Parallel sequential Pearson correlation trajectory.
#[pyfunction]
#[pyo3(signature = (x, y, kappa=1.0, alternative="two-sided", checkpoints=None))]
fn py_pearson_sequential<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Vec<f64>,
    kappa: f64,
    alternative: &str,
    checkpoints: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let rows = py
        .allow_threads(|| pearson_sequential_at(&x, &y, checkpoints.as_deref(), kappa, alt))
        .map_err(to_py_err)?;
    let n_vals: Vec<usize> = rows.iter().map(|&(k, _)| k).collect();
    let log_bf10: Vec<f64> = rows.iter().map(|&(_, lbf)| lbf).collect();
    let bf10: Vec<f64> = log_bf10.iter().map(|&lbf| lbf.exp()).collect();

    let d = PyDict::new(py);
    d.set_item("n", n_vals)?;
    d.set_item("log_bf10", log_bf10)?;
    d.set_item("bf10", bf10)?;
    Ok(d)
}

/// Parallel robustness curve for Kendall's tau correlation across a `kappas` grid.
#[pyfunction]
#[pyo3(signature = (tau, n, kappas, alternative="two-sided"))]
fn py_kendall_robustness_curve<'py>(
    py: Python<'py>,
    tau: f64,
    n: usize,
    kappas: Vec<f64>,
    alternative: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let rows = py
        .allow_threads(|| kendall_robustness_curve(tau, n, &kappas, alt))
        .map_err(to_py_err)?;
    let sc: Vec<f64> = rows.iter().map(|&(k, _)| k).collect();
    let log_bf10: Vec<f64> = rows.iter().map(|&(_, lbf)| lbf).collect();
    let bf10: Vec<f64> = log_bf10.iter().map(|&lbf| lbf.exp()).collect();

    let d = PyDict::new(py);
    d.set_item("rscale", sc)?;
    d.set_item("log_bf10", log_bf10)?;
    d.set_item("bf10", bf10)?;
    Ok(d)
}

/// Parallel sequential Kendall's tau correlation trajectory.
#[pyfunction]
#[pyo3(signature = (x, y, kappa=1.0, alternative="two-sided", checkpoints=None))]
fn py_kendall_sequential<'py>(
    py: Python<'py>,
    x: Vec<f64>,
    y: Vec<f64>,
    kappa: f64,
    alternative: &str,
    checkpoints: Option<Vec<usize>>,
) -> PyResult<Bound<'py, PyDict>> {
    let alt = parse_alternative(alternative)?;
    let rows = py
        .allow_threads(|| kendall_sequential_at(&x, &y, checkpoints.as_deref(), kappa, alt))
        .map_err(to_py_err)?;
    let n_vals: Vec<usize> = rows.iter().map(|&(k, _)| k).collect();
    let log_bf10: Vec<f64> = rows.iter().map(|&(_, lbf)| lbf).collect();
    let bf10: Vec<f64> = log_bf10.iter().map(|&lbf| lbf.exp()).collect();

    let d = PyDict::new(py);
    d.set_item("n", n_vals)?;
    d.set_item("log_bf10", log_bf10)?;
    d.set_item("bf10", bf10)?;
    Ok(d)
}

// ── Pure-Rust BMA & Posterior Draw Primitives ───────────────────────────────

#[pyfunction]
fn py_compute_model_posteriors<'py>(
    py: Python<'py>,
    log_evidence: Vec<f64>,
    prior_probs: Vec<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let res = compute_model_posteriors(&log_evidence, &prior_probs).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("log_prior_probs", res.log_prior_probs)?;
    d.set_item("log_post_probs", res.log_post_probs)?;
    d.set_item("prior_probs", res.prior_probs)?;
    d.set_item("post_probs", res.post_probs)?;
    d.set_item("bf_m", res.bf_m)?;
    d.set_item("log_bf_m", res.log_bf_m)?;
    Ok(d)
}

fn inclusion_result_to_py<'py>(
    py: Python<'py>,
    res: InclusionBfResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("p_incl_prior", res.p_incl_prior)?;
    d.set_item("p_excl_prior", res.p_excl_prior)?;
    d.set_item("p_incl", res.p_incl)?;
    d.set_item("p_excl", res.p_excl)?;
    d.set_item("bf_incl", res.bf_incl)?;
    d.set_item("log_bf_incl", res.log_bf_incl)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (which_flat, n_models, p, log_post_probs, log_prior_probs, forced_mask=None))]
fn py_inclusion_bfs<'py>(
    py: Python<'py>,
    which_flat: Vec<u8>,
    n_models: usize,
    p: usize,
    log_post_probs: Vec<f64>,
    log_prior_probs: Vec<f64>,
    forced_mask: Option<Vec<bool>>,
) -> PyResult<Bound<'py, PyDict>> {
    let res = inclusion_bfs(
        &which_flat,
        n_models,
        p,
        &log_post_probs,
        &log_prior_probs,
        forced_mask.as_deref(),
    )
    .map_err(to_py_err)?;
    inclusion_result_to_py(py, res)
}

#[pyfunction]
#[pyo3(signature = (which_flat, n_models, p, log_post_probs, log_prior_probs, exact_prior_incl=None))]
fn py_matched_inclusion_bfs<'py>(
    py: Python<'py>,
    which_flat: Vec<u8>,
    n_models: usize,
    p: usize,
    log_post_probs: Vec<f64>,
    log_prior_probs: Vec<f64>,
    exact_prior_incl: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let res = matched_inclusion_bfs_with_priors(
        &which_flat,
        n_models,
        p,
        &log_post_probs,
        &log_prior_probs,
        exact_prior_incl.as_deref(),
    )
    .map_err(to_py_err)?;
    inclusion_result_to_py(py, res)
}

#[pyfunction]
#[pyo3(signature = (probs, model_terms=None, target_mass=0.999, min_prob=1e-5, max_models=512))]
fn py_select_bma_model_indices<'py>(
    py: Python<'py>,
    probs: Vec<f64>,
    model_terms: Option<Vec<Vec<usize>>>,
    target_mass: f64,
    min_prob: f64,
    max_models: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let res = select_bma_model_indices(
        &probs,
        model_terms.as_deref(),
        target_mass,
        min_prob,
        max_models,
    );
    let d = PyDict::new(py);
    d.set_item("indices", res.indices)?;
    d.set_item("weights", res.weights)?;
    d.set_item("omitted_mass", res.omitted_mass)?;
    Ok(d)
}

#[pyfunction]
fn py_weighted_empirical_quantiles(
    draw_arrays: Vec<Vec<f64>>,
    weights: Vec<f64>,
    probs: Vec<f64>,
) -> Vec<f64> {
    let slices: Vec<&[f64]> = draw_arrays.iter().map(|v| v.as_slice()).collect();
    weighted_empirical_quantiles(&slices, &weights, &probs)
}

#[pyfunction]
#[pyo3(signature = (grid, draw_arrays, weights, reflect_bounds=None, max_kde_points=2000))]
fn py_weighted_empirical_kde(
    grid: Vec<f64>,
    draw_arrays: Vec<Vec<f64>>,
    weights: Vec<f64>,
    reflect_bounds: Option<(f64, f64)>,
    max_kde_points: usize,
) -> Option<Vec<f64>> {
    let slices: Vec<&[f64]> = draw_arrays.iter().map(|v| v.as_slice()).collect();
    weighted_empirical_kde(&grid, &slices, &weights, reflect_bounds, max_kde_points)
}

#[pyfunction]
#[pyo3(signature = (draws, prob=0.95))]
fn py_hpd_interval(draws: Vec<f64>, prob: f64) -> (f64, f64) {
    hpd_interval(&draws, prob)
}

#[pyfunction]
#[pyo3(signature = (draws, prob=0.95))]
fn py_equal_tailed_interval(draws: Vec<f64>, prob: f64) -> (f64, f64) {
    equal_tailed_interval(&draws, prob)
}

#[pyfunction]
#[pyo3(signature = (draws, ci_level=0.95))]
fn py_summarize_draws<'py>(
    py: Python<'py>,
    draws: Vec<f64>,
    ci_level: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let s = summarize_draws(&draws, ci_level);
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

#[pymodule]
fn _jaspbayes_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_ttest_bf_from_stat, m)?)?;
    m.add_function(wrap_pyfunction!(py_ttest_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_informed_ttest_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_ttest_posterior_summary, m)?)?;
    m.add_function(wrap_pyfunction!(py_informed_posterior_summary, m)?)?;
    m.add_function(wrap_pyfunction!(py_robustness_curve, m)?)?;
    m.add_function(wrap_pyfunction!(py_sequential_one_sample, m)?)?;
    m.add_function(wrap_pyfunction!(py_sequential_independent, m)?)?;
    m.add_function(wrap_pyfunction!(py_equivalence_ttest_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_wilcoxon_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_binomial_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_binomial_sequential, m)?)?;
    m.add_function(wrap_pyfunction!(py_multinomial_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_informed_multinomial_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_informed_binomial_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_contingency_table_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_loglinear_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_ab_test_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_pearson_bf_from_stat, m)?)?;
    m.add_function(wrap_pyfunction!(py_pearson_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_pearson_robustness_curve, m)?)?;
    m.add_function(wrap_pyfunction!(py_pearson_sequential, m)?)?;
    m.add_function(wrap_pyfunction!(py_kendall_bf_from_stat, m)?)?;
    m.add_function(wrap_pyfunction!(py_kendall_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_kendall_robustness_curve, m)?)?;
    m.add_function(wrap_pyfunction!(py_kendall_sequential, m)?)?;
    m.add_function(wrap_pyfunction!(py_spearman_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_compute_model_posteriors, m)?)?;
    m.add_function(wrap_pyfunction!(py_inclusion_bfs, m)?)?;
    m.add_function(wrap_pyfunction!(py_matched_inclusion_bfs, m)?)?;
    m.add_function(wrap_pyfunction!(py_select_bma_model_indices, m)?)?;
    m.add_function(wrap_pyfunction!(py_weighted_empirical_quantiles, m)?)?;
    m.add_function(wrap_pyfunction!(py_weighted_empirical_kde, m)?)?;
    m.add_function(wrap_pyfunction!(py_hpd_interval, m)?)?;
    m.add_function(wrap_pyfunction!(py_equal_tailed_interval, m)?)?;
    m.add_function(wrap_pyfunction!(py_summarize_draws, m)?)?;
    m.add_function(wrap_pyfunction!(py_bas_lm, m)?)?;
    m.add_function(wrap_pyfunction!(py_bas_glm_logistic, m)?)?;
    m.add_function(wrap_pyfunction!(py_lm_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_anova_bf, m)?)?;
    m.add_function(wrap_pyfunction!(py_anova_bf_wide, m)?)?;
    m.add_function(wrap_pyfunction!(py_eval_models_wide, m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_posterior, m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_posterior_wide, m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_models_posterior_wide, m)?)?;
    m.add_function(wrap_pyfunction!(py_eval_log_integrand, m)?)?;
    m.add_function(wrap_pyfunction!(py_post_hoc_comparisons, m)?)?;
    m.add_class::<mixed::PyMixedFit>()?;
    m.add_class::<mixed::PyEmmeansResult>()?;
    m.add_function(wrap_pyfunction!(mixed::py_fit_blmm, m)?)?;
    m.add_function(wrap_pyfunction!(mixed::py_fit_bglmm, m)?)?;
    m.add_function(wrap_pyfunction!(ssm::py_sample_ssm_acceptance, m)?)?;
    m.add_function(wrap_pyfunction!(ssm::py_ssm_normal_mixture_transport, m)?)?;
    m.add_function(wrap_pyfunction!(ssm::py_ssm_logp_and_grad, m)?)?;
    bart::register(m)?;
    bff::register(m)?;
    bfpack::register(m)?;
    bsts::register(m)?;
    reliability::register(m)?;
    robtt::register(m)?;
    Ok(())
}
