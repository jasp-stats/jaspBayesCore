//! PyO3 Python bindings for Bayesian Mixed Models (`BLMM` / `BGLMM` / `emmeans` / `emtrends`).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use jaspbayes_core::{
    fit_bglmm_with_progress, fit_blmm_with_progress, BfError, DataTable, EmmeansResult, FactorKind,
    Family, FitStats, Link, McmcDiagnostics, MixedConfig, MixedFit, ParamDiagnosticSummary,
    ProgressCallback, RandomEffectSpec, RanefGroup, StanovaTermTable, Term, VarCorrGroup,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::to_py_err;

/// Parse a term specification from Python: either `"a:b"` string or `["a", "b"]` list of strings.
fn parse_term_obj(obj: &Bound<'_, PyAny>) -> PyResult<Term> {
    if let Ok(s) = obj.extract::<String>() {
        let parts: Vec<String> = s
            .split([':', '*'])
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();
        if parts.is_empty() {
            return Err(PyValueError::new_err("Empty term string"));
        }
        return Ok(Term::new(parts));
    }
    if let Ok(parts) = obj.extract::<Vec<String>>() {
        if parts.is_empty() {
            return Err(PyValueError::new_err("Empty term list"));
        }
        return Ok(Term::new(parts));
    }
    Err(PyValueError::new_err(
        "Each term must be a string (e.g. 'A:B') or list of strings (e.g. ['A', 'B'])",
    ))
}

fn parse_terms_list(objs: &[Bound<'_, PyAny>]) -> PyResult<Vec<Term>> {
    objs.iter().map(parse_term_obj).collect()
}

/// Parse a random-effect spec dict:
/// `{"group_var": "subj", "include_intercept": True, "slope_terms": ["x"], "correlated": True}`
/// or shorthand string `"subj"` (meaning `(1 | subj)`).
fn parse_random_effect(obj: &Bound<'_, PyAny>) -> PyResult<RandomEffectSpec> {
    if let Ok(gvar) = obj.extract::<String>() {
        return Ok(RandomEffectSpec {
            group_var: gvar,
            include_intercept: true,
            slope_terms: Vec::new(),
            correlated: true,
        });
    }
    let d = obj.downcast::<PyDict>().map_err(|_| {
        PyValueError::new_err(
            "Each random_effects entry must be a grouping variable name or a dict with 'group_var'",
        )
    })?;
    let group_var: String = d
        .get_item("group_var")?
        .ok_or_else(|| PyValueError::new_err("random_effects dict missing 'group_var'"))?
        .extract()?;
    let include_intercept: bool = match d.get_item("include_intercept")? {
        Some(v) => v.extract()?,
        None => true,
    };
    let correlated: bool = match d.get_item("correlated")? {
        Some(v) => v.extract()?,
        None => true,
    };
    let slope_terms: Vec<Term> = match d.get_item("slope_terms")? {
        Some(v) => {
            let list = v.downcast::<PyList>().map_err(|_| {
                PyValueError::new_err("'slope_terms' must be a list of term strings or lists")
            })?;
            let items: Vec<Bound<'_, PyAny>> = list.iter().collect();
            parse_terms_list(&items)?
        }
        None => Vec::new(),
    };
    Ok(RandomEffectSpec {
        group_var,
        include_intercept,
        slope_terms,
        correlated,
    })
}

fn param_summary_to_py<'py>(
    py: Python<'py>,
    s: &ParamDiagnosticSummary,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("name", &s.name)?;
    d.set_item("mean", s.mean)?;
    d.set_item("sd", s.sd)?;
    d.set_item("median", s.median)?;
    d.set_item("mad_sd", s.mad_sd)?;
    d.set_item("ci_lower", s.ci_lower)?;
    d.set_item("ci_upper", s.ci_upper)?;
    d.set_item("hpd_lower", s.hpd_lower)?;
    d.set_item("hpd_upper", s.hpd_upper)?;
    d.set_item("rhat", s.rhat)?;
    d.set_item("ess_bulk", s.ess_bulk)?;
    d.set_item("ess_tail", s.ess_tail)?;
    Ok(d)
}

fn stanova_tables_to_py<'py>(
    py: Python<'py>,
    tables: &[StanovaTermTable],
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut out = Vec::with_capacity(tables.len());
    for t in tables {
        let td = PyDict::new(py);
        td.set_item("term", &t.term)?;
        td.set_item("kind", &t.kind)?;
        let mut rows = Vec::with_capacity(t.rows.len());
        for r in &t.rows {
            let rd = PyDict::new(py);
            rd.set_item("level", &r.level)?;
            rd.set_item("mean", r.mean)?;
            rd.set_item("mad_sd", r.mad_sd)?;
            rd.set_item("ci_lower", r.ci_lower)?;
            rd.set_item("ci_upper", r.ci_upper)?;
            rd.set_item("rhat", r.rhat)?;
            rd.set_item("ess_bulk", r.ess_bulk)?;
            rd.set_item("ess_tail", r.ess_tail)?;
            rows.push(rd);
        }
        td.set_item("rows", rows)?;
        out.push(td);
    }
    Ok(out)
}

fn var_corr_to_py<'py>(py: Python<'py>, vc: &[VarCorrGroup]) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut out = Vec::with_capacity(vc.len());
    for g in vc {
        let d = PyDict::new(py);
        d.set_item("group_var", &g.group_var)?;
        d.set_item("n_groups", g.n_groups)?;
        d.set_item("correlated", g.correlated)?;
        d.set_item("term_names", &g.term_names)?;
        d.set_item("std_devs", &g.std_devs)?;
        d.set_item("variances", &g.variances)?;
        d.set_item("correlations", &g.correlations)?;
        out.push(d);
    }
    Ok(out)
}

fn ranef_to_py<'py>(py: Python<'py>, rf: &[RanefGroup]) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut out = Vec::with_capacity(rf.len());
    for g in rf {
        let d = PyDict::new(py);
        d.set_item("group_var", &g.group_var)?;
        d.set_item("group_levels", &g.group_levels)?;
        d.set_item("term_names", &g.term_names)?;
        d.set_item("estimates", &g.estimates)?;
        out.push(d);
    }
    Ok(out)
}

fn fit_stats_to_py<'py>(py: Python<'py>, fs: &FitStats) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("elpd_waic", fs.elpd_waic)?;
    d.set_item("p_waic", fs.p_waic)?;
    d.set_item("waic", fs.waic)?;
    d.set_item("waic_se", fs.waic_se)?;
    d.set_item("n_bad_waic", fs.n_bad_waic)?;
    d.set_item("elpd_loo", fs.elpd_loo)?;
    d.set_item("p_loo", fs.p_loo)?;
    d.set_item("looic", fs.looic)?;
    d.set_item("looic_se", fs.looic_se)?;
    d.set_item("n_bad_loo", fs.n_bad_loo)?;
    d.set_item("pareto_k", &fs.pareto_k)?;
    Ok(d)
}

fn diagnostics_to_py<'py>(py: Python<'py>, diag: &McmcDiagnostics) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("n_chains", diag.n_chains)?;
    d.set_item("n_warmup", diag.n_warmup)?;
    d.set_item("n_draws_per_chain", diag.n_draws_per_chain)?;
    d.set_item("total_draws", diag.total_draws)?;
    d.set_item("divergences", diag.divergences)?;
    d.set_item("max_treedepth_hits", diag.max_treedepth_hits)?;
    d.set_item("bfmi_per_chain", &diag.bfmi_per_chain)?;
    d.set_item("n_low_bfmi_chains", diag.n_low_bfmi_chains)?;
    d.set_item("max_rhat", diag.max_rhat)?;
    d.set_item("min_ess_bulk", diag.min_ess_bulk)?;
    d.set_item("min_ess_tail", diag.min_ess_tail)?;
    Ok(d)
}

/// Estimated Marginal Means or Conditional Trends result supporting custom linear contrasts.
#[pyclass(name = "EmmeansResult")]
pub struct PyEmmeansResult {
    inner: EmmeansResult,
}

#[pymethods]
impl PyEmmeansResult {
    #[getter]
    fn terms(&self) -> Vec<String> {
        self.inner.terms.clone()
    }

    #[getter]
    fn response_scale(&self) -> bool {
        self.inner.response_scale
    }

    #[getter]
    fn ci_level(&self) -> f64 {
        self.inner.ci_level
    }

    #[getter]
    fn averaged_over(&self) -> Vec<String> {
        self.inner.averaged_over.clone()
    }

    #[getter]
    fn rows<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::with_capacity(self.inner.rows.len());
        for r in &self.inner.rows {
            let d = PyDict::new(py);
            d.set_item("cell", &r.cell)?;
            d.set_item("median", r.median)?;
            d.set_item("mean", r.mean)?;
            d.set_item("sd", r.sd)?;
            d.set_item("hpd_lower", r.hpd_lower)?;
            d.set_item("hpd_upper", r.hpd_upper)?;
            out.push(d);
        }
        Ok(out)
    }

    #[getter]
    fn draws(&self) -> Vec<Vec<f64>> {
        self.inner.draws.clone()
    }

    /// Evaluate linear contrasts over the rows of this `EmmeansResult`.
    /// `specs` can be a `dict[str, list[float]]` or `list[tuple[str, list[float]]]`.
    #[pyo3(signature = (specs, ci_level=None))]
    fn contrasts<'py>(
        &self,
        py: Python<'py>,
        specs: &Bound<'py, PyAny>,
        ci_level: Option<f64>,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let parsed: Vec<(String, Vec<f64>)> = if let Ok(d) = specs.downcast::<PyDict>() {
            let mut v = Vec::with_capacity(d.len());
            for (k, val) in d.iter() {
                v.push((k.extract::<String>()?, val.extract::<Vec<f64>>()?));
            }
            v
        } else {
            specs.extract::<Vec<(String, Vec<f64>)>>()?
        };
        let level = ci_level.unwrap_or(self.inner.ci_level);
        let res = self.inner.contrasts(&parsed, level).map_err(to_py_err)?;
        let mut out = Vec::with_capacity(res.len());
        for c in &res {
            let d = PyDict::new(py);
            d.set_item("name", &c.name)?;
            d.set_item("median", c.median)?;
            d.set_item("mean", c.mean)?;
            d.set_item("sd", c.sd)?;
            d.set_item("hpd_lower", c.hpd_lower)?;
            d.set_item("hpd_upper", c.hpd_upper)?;
            out.push(d);
        }
        Ok(out)
    }
}

/// Fitted Bayesian (Generalized) Linear Mixed Model (`BLMM` / `BGLMM`).
#[pyclass(name = "MixedFit")]
pub struct PyMixedFit {
    inner: MixedFit,
}

#[pymethods]
impl PyMixedFit {
    #[getter]
    fn n_obs(&self) -> usize {
        self.inner.compiled.n_obs
    }

    #[getter]
    fn ci_level(&self) -> f64 {
        self.inner.ci_level
    }

    #[getter]
    fn stanova_deviations<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        stanova_tables_to_py(py, &self.inner.stanova_deviations)
    }

    #[getter]
    fn stanova_marginal_means<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        stanova_tables_to_py(py, &self.inner.stanova_marginal_means)
    }

    #[getter]
    fn fixed_effects<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        self.inner
            .fixed_effects
            .iter()
            .map(|s| param_summary_to_py(py, s))
            .collect()
    }

    #[getter]
    fn aux_summary<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.inner.aux_summary {
            Some(s) => Ok(Some(param_summary_to_py(py, s)?)),
            None => Ok(None),
        }
    }

    #[getter]
    fn var_corr<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        var_corr_to_py(py, &self.inner.var_corr)
    }

    #[getter]
    fn ranef<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        ranef_to_py(py, &self.inner.ranef)
    }

    #[getter]
    fn fit_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        fit_stats_to_py(py, &self.inner.fit_stats)
    }

    #[getter]
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        diagnostics_to_py(py, &self.inner.diagnostics)
    }

    #[getter]
    fn fixed_names(&self) -> Vec<String> {
        self.inner.fixed_names.clone()
    }

    #[getter]
    fn fixed_draws(&self) -> Vec<Vec<Vec<f64>>> {
        self.inner.fixed_draws.clone()
    }

    #[getter]
    fn pruned_slopes(&self) -> BTreeMap<String, Vec<String>> {
        self.inner.compiled.pruned_slopes.clone()
    }

    /// Compute Estimated Marginal Means (`emmeans::emmeans`).
    #[pyo3(signature = (terms, sd_factor=1.0, response_scale=true, ci_level=None))]
    fn emmeans(
        &self,
        terms: Vec<String>,
        sd_factor: f64,
        response_scale: bool,
        ci_level: Option<f64>,
    ) -> PyResult<PyEmmeansResult> {
        let level = ci_level.unwrap_or(self.inner.ci_level);
        let res = self
            .inner
            .emmeans(&terms, sd_factor, response_scale, level)
            .map_err(to_py_err)?;
        Ok(PyEmmeansResult { inner: res })
    }

    /// Compute Estimated Conditional Slopes / Trends (`emmeans::emtrends`).
    #[pyo3(signature = (trend_var, by_vars, sd_factor=1.0, ci_level=None))]
    fn emtrends(
        &self,
        trend_var: String,
        by_vars: Vec<String>,
        sd_factor: f64,
        ci_level: Option<f64>,
    ) -> PyResult<PyEmmeansResult> {
        let level = ci_level.unwrap_or(self.inner.ci_level);
        let res = self
            .inner
            .emtrends(&trend_var, &by_vars, sd_factor, level)
            .map_err(to_py_err)?;
        Ok(PyEmmeansResult { inner: res })
    }

    /// Export all summary tables as a plain Python dictionary.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("n_obs", self.n_obs())?;
        d.set_item("ci_level", self.ci_level())?;
        d.set_item("stanova_deviations", self.stanova_deviations(py)?)?;
        d.set_item("stanova_marginal_means", self.stanova_marginal_means(py)?)?;
        d.set_item("fixed_effects", self.fixed_effects(py)?)?;
        d.set_item("aux_summary", self.aux_summary(py)?)?;
        d.set_item("var_corr", self.var_corr(py)?)?;
        d.set_item("ranef", self.ranef(py)?)?;
        d.set_item("fit_stats", self.fit_stats(py)?)?;
        d.set_item("diagnostics", self.diagnostics(py)?)?;
        d.set_item("pruned_slopes", self.pruned_slopes())?;
        Ok(d)
    }
}

fn build_mixed_inputs(
    y: Vec<f64>,
    fixed_factors: Option<BTreeMap<String, Vec<String>>>,
    random_factors: Option<BTreeMap<String, Vec<String>>>,
    covariates: Option<BTreeMap<String, Vec<f64>>>,
    fixed_terms: Option<&Bound<'_, PyList>>,
    random_effects: &Bound<'_, PyList>,
    factor_levels: Option<BTreeMap<String, Vec<String>>>,
) -> PyResult<(DataTable, Vec<Term>, Vec<RandomEffectSpec>)> {
    let mut dt = DataTable::new(y).map_err(to_py_err)?;
    let mut level_map = factor_levels.unwrap_or_default();
    if let Some(ff) = fixed_factors {
        for (name, vals) in ff {
            if let Some(lvls) = level_map.remove(&name) {
                dt.add_factor_with_levels(name, &vals, lvls, FactorKind::Fixed)
                    .map_err(to_py_err)?;
            } else {
                dt.add_factor(name, &vals, FactorKind::Fixed)
                    .map_err(to_py_err)?;
            }
        }
    }
    if let Some(rf) = random_factors {
        for (name, vals) in rf {
            if let Some(lvls) = level_map.remove(&name) {
                dt.add_factor_with_levels(name, &vals, lvls, FactorKind::Random)
                    .map_err(to_py_err)?;
            } else {
                dt.add_factor(name, &vals, FactorKind::Random)
                    .map_err(to_py_err)?;
            }
        }
    }
    if let Some(cov) = covariates {
        for (name, vals) in cov {
            dt.add_continuous(name, vals).map_err(to_py_err)?;
        }
    }
    let fterms = match fixed_terms {
        Some(list) => {
            let items: Vec<Bound<'_, PyAny>> = list.iter().collect();
            parse_terms_list(&items)?
        }
        None => Vec::new(),
    };
    let mut re_specs = Vec::with_capacity(random_effects.len());
    for item in random_effects.iter() {
        re_specs.push(parse_random_effect(&item)?);
    }
    Ok((dt, fterms, re_specs))
}

/// Wrap an optional Python callable `(completed: int, total: int, phase: str) -> bool | None`
/// into a thread-safe Rust `ProgressCallback`. Any exception raised by the callback (e.g.
/// `jasp.CancelledError`) aborts sampling immediately and is re-raised on the calling thread.
fn make_py_progress_cb(
    cb: Option<PyObject>,
) -> (Option<ProgressCallback>, Arc<Mutex<Option<PyErr>>>) {
    let py_err_slot: Arc<Mutex<Option<PyErr>>> = Arc::new(Mutex::new(None));
    let Some(py_cb) = cb else {
        return (None, py_err_slot);
    };
    let err_clone = Arc::clone(&py_err_slot);
    let wrapped: ProgressCallback = Arc::new(move |done: usize, total: usize, phase: &str| {
        Python::with_gil(|py| match py_cb.call1(py, (done, total, phase)) {
            Ok(res) => match res.extract::<bool>(py) {
                Ok(keep_going) => keep_going,
                Err(_) => true,
            },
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

fn finish_mixed_result(
    res: jaspbayes_core::Result<MixedFit>,
    py_err_slot: Arc<Mutex<Option<PyErr>>>,
) -> PyResult<PyMixedFit> {
    match res {
        Ok(fit) => Ok(PyMixedFit { inner: fit }),
        Err(BfError::Cancelled) => {
            if let Ok(mut guard) = py_err_slot.lock() {
                if let Some(err) = guard.take() {
                    return Err(err);
                }
            }
            Err(PyValueError::new_err("Analysis cancelled"))
        }
        Err(e) => Err(to_py_err(e)),
    }
}

/// Fit a Bayesian Linear Mixed Model (`jaspMixedModels::MixedModelsBLMM`).
#[pyfunction]
#[pyo3(signature = (
    y,
    random_effects,
    fixed_factors=None,
    random_factors=None,
    covariates=None,
    fixed_terms=None,
    include_intercept=true,
    prune_inestimable_slopes=true,
    chains=3,
    iter=4000,
    warmup=2000,
    adapt_delta=0.80,
    max_treedepth=10,
    ci_level=0.95,
    use_low_rank_mass_matrix=true,
    seed=1,
    factor_levels=None,
    progress_callback=None
))]
#[allow(clippy::too_many_arguments)]
pub fn py_fit_blmm(
    py: Python<'_>,
    y: Vec<f64>,
    random_effects: &Bound<'_, PyList>,
    fixed_factors: Option<BTreeMap<String, Vec<String>>>,
    random_factors: Option<BTreeMap<String, Vec<String>>>,
    covariates: Option<BTreeMap<String, Vec<f64>>>,
    fixed_terms: Option<&Bound<'_, PyList>>,
    include_intercept: bool,
    prune_inestimable_slopes: bool,
    chains: usize,
    iter: usize,
    warmup: usize,
    adapt_delta: f64,
    max_treedepth: u64,
    ci_level: f64,
    use_low_rank_mass_matrix: bool,
    seed: u64,
    factor_levels: Option<BTreeMap<String, Vec<String>>>,
    progress_callback: Option<PyObject>,
) -> PyResult<PyMixedFit> {
    let (dt, fterms, re_specs) = build_mixed_inputs(
        y,
        fixed_factors,
        random_factors,
        covariates,
        fixed_terms,
        random_effects,
        factor_levels,
    )?;
    let cfg = MixedConfig {
        family: Family::Gaussian,
        link: Link::Identity,
        trials_col: None,
        include_intercept,
        fixed_terms: fterms,
        random_effects: re_specs,
        prune_inestimable_slopes,
        chains,
        iter,
        warmup,
        adapt_delta,
        max_treedepth,
        ci_level,
        use_low_rank_mass_matrix,
        seed,
    };
    let (cb, err_slot) = make_py_progress_cb(progress_callback);
    let res = py.allow_threads(|| fit_blmm_with_progress(&dt, cfg, cb));
    finish_mixed_result(res, err_slot)
}

/// Fit a Bayesian Generalized Linear Mixed Model (`jaspMixedModels::MixedModelsBGLMM`).
#[pyfunction]
#[pyo3(signature = (
    y,
    random_effects,
    family="bernoulli",
    link=None,
    trials_col=None,
    fixed_factors=None,
    random_factors=None,
    covariates=None,
    fixed_terms=None,
    include_intercept=true,
    prune_inestimable_slopes=true,
    chains=3,
    iter=4000,
    warmup=2000,
    adapt_delta=0.80,
    max_treedepth=10,
    ci_level=0.95,
    use_low_rank_mass_matrix=true,
    seed=1,
    factor_levels=None,
    progress_callback=None
))]
#[allow(clippy::too_many_arguments)]
pub fn py_fit_bglmm(
    py: Python<'_>,
    y: Vec<f64>,
    random_effects: &Bound<'_, PyList>,
    family: &str,
    link: Option<&str>,
    trials_col: Option<String>,
    fixed_factors: Option<BTreeMap<String, Vec<String>>>,
    random_factors: Option<BTreeMap<String, Vec<String>>>,
    covariates: Option<BTreeMap<String, Vec<f64>>>,
    fixed_terms: Option<&Bound<'_, PyList>>,
    include_intercept: bool,
    prune_inestimable_slopes: bool,
    chains: usize,
    iter: usize,
    warmup: usize,
    adapt_delta: f64,
    max_treedepth: u64,
    ci_level: f64,
    use_low_rank_mass_matrix: bool,
    seed: u64,
    factor_levels: Option<BTreeMap<String, Vec<String>>>,
    progress_callback: Option<PyObject>,
) -> PyResult<PyMixedFit> {
    let fam = Family::from_str_jasp(family).map_err(to_py_err)?;
    let lnk = match link {
        Some(s) => Link::from_str_jasp(s).map_err(to_py_err)?,
        None => fam.default_link(),
    };
    let (dt, fterms, re_specs) = build_mixed_inputs(
        y,
        fixed_factors,
        random_factors,
        covariates,
        fixed_terms,
        random_effects,
        factor_levels,
    )?;
    let cfg = MixedConfig {
        family: fam,
        link: lnk,
        trials_col,
        include_intercept,
        fixed_terms: fterms,
        random_effects: re_specs,
        prune_inestimable_slopes,
        chains,
        iter,
        warmup,
        adapt_delta,
        max_treedepth,
        ci_level,
        use_low_rank_mass_matrix,
        seed,
    };
    let (cb, err_slot) = make_py_progress_cb(progress_callback);
    let res = py.allow_threads(|| fit_bglmm_with_progress(&dt, &cfg, cb));
    finish_mixed_result(res, err_slot)
}
