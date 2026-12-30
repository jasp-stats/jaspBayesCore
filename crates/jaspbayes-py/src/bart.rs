//! PyO3 Python bindings for Bayesian Additive Regression Trees (`bart` / DART).

use std::sync::{Arc, Mutex};

use jaspbayes_core::bart::{
    bart_calibrate_lambda, bart_tree_log_marginal, build_cutpoints, dart_theta_log_posterior,
    fit_bart_with_progress, tree_split_prior, BartConfig, BartFit, BartProgressCallback,
};
use jaspbayes_core::BfError;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::to_py_err;

fn make_bart_progress_cb(
    cb: Option<PyObject>,
) -> (Option<BartProgressCallback>, Arc<Mutex<Option<PyErr>>>) {
    let py_err_slot: Arc<Mutex<Option<PyErr>>> = Arc::new(Mutex::new(None));
    let Some(py_cb) = cb else {
        return (None, py_err_slot);
    };
    let err_clone = Arc::clone(&py_err_slot);
    let wrapped: BartProgressCallback = Arc::new(move |done: usize, total: usize, phase: &str| {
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

/// Extract a 1D `Vec<f64>` from a Python sequence or 1D NumPy buffer.
fn extract_vec_f64(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(buf) = PyBuffer::<f64>::get(obj) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            let len = buf.item_count();
            if len == 0 {
                return Ok(Vec::new());
            }
            let slice = unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const f64, len) };
            return Ok(slice.to_vec());
        }
    }
    match obj.extract::<Vec<f64>>() {
        Ok(v) => Ok(v),
        Err(_) => {
            if let Ok(as_list) = obj.call_method0("tolist") {
                as_list.extract::<Vec<f64>>()
            } else {
                Err(PyValueError::new_err(
                    "Expected a 1D numeric sequence or 1D NumPy array",
                ))
            }
        }
    }
}

/// Extract a 2D row-major matrix `(flat_data, n_rows, n_cols)` from a 2D NumPy array or
/// nested Python list-of-lists.
fn extract_matrix_2d(
    obj: &Bound<'_, PyAny>,
    expected_cols: Option<usize>,
) -> PyResult<(Vec<f64>, usize, usize)> {
    if let Ok(buf) = PyBuffer::<f64>::get(obj) {
        if buf.dimensions() == 2 {
            let shape = buf.shape();
            let n_rows = shape[0];
            let n_cols = shape[1];
            if let Some(ec) = expected_cols {
                if n_rows > 0 && n_cols != ec {
                    return Err(PyValueError::new_err(format!(
                        "Expected {ec} columns, got {n_cols}"
                    )));
                }
            }
            if n_rows == 0 {
                return Ok((Vec::new(), 0, expected_cols.unwrap_or(n_cols)));
            }
            if buf.is_c_contiguous() {
                let count = n_rows * n_cols;
                let slice =
                    unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const f64, count) };
                return Ok((slice.to_vec(), n_rows, n_cols));
            }
            let strides = buf.strides();
            let base = buf.buf_ptr() as *const u8;
            let mut data = Vec::with_capacity(n_rows * n_cols);
            for r in 0..n_rows {
                for c in 0..n_cols {
                    let offset = (r as isize) * strides[0] + (c as isize) * strides[1];
                    let val = unsafe { *(base.offset(offset) as *const f64) };
                    data.push(val);
                }
            }
            return Ok((data, n_rows, n_cols));
        }
    }

    let rows: Vec<Vec<f64>> = match obj.extract::<Vec<Vec<f64>>>() {
        Ok(v) => v,
        Err(_) => {
            if let Ok(as_list) = obj.call_method0("tolist") {
                as_list.extract::<Vec<Vec<f64>>>()?
            } else {
                return Err(PyValueError::new_err(
                    "Expected a 2D array-like (list of lists or 2D NumPy array)",
                ));
            }
        }
    };
    let n_rows = rows.len();
    if n_rows == 0 {
        return Ok((Vec::new(), 0, expected_cols.unwrap_or(0)));
    }
    let n_cols = rows[0].len();
    if let Some(ec) = expected_cols {
        if n_cols != ec {
            return Err(PyValueError::new_err(format!(
                "Expected {ec} columns, got {n_cols}"
            )));
        }
    }
    let mut data = Vec::with_capacity(n_rows * n_cols);
    for (r, row) in rows.into_iter().enumerate() {
        if row.len() != n_cols {
            return Err(PyValueError::new_err(format!(
                "Ragged 2D matrix: row {r} has length {}, expected {n_cols}",
                row.len()
            )));
        }
        data.extend_from_slice(&row);
    }
    Ok((data, n_rows, n_cols))
}

/// Fitted Bayesian Additive Regression Trees (`BART` / `DART`) model holding posterior
/// summaries and retained thinned tree ensembles for fast out-of-sample prediction.
#[pyclass(name = "BartFit")]
pub struct PyBartFit {
    inner: BartFit,
}

#[pymethods]
impl PyBartFit {
    /// Evaluate retained posterior tree ensembles on `x_test` (`(n_test, n_features)`).
    ///
    /// Returns a dict with:
    /// - `"yhat_test"`: posterior mean function draws, shape `(n_kept_trees, n_test)`
    /// - `"yhat_test_mean"`: posterior mean across kept draws, length `n_test`
    /// - `"y_pred_test"`: posterior predictive draws with paired `N(0, sigma_s^2)` noise
    ///   (included when `include_noise=True`).
    #[pyo3(signature = (x_test, include_noise=false, seed=None))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_test: &Bound<'py, PyAny>,
        include_noise: bool,
        seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (x_flat, n_test, _n_cols) = extract_matrix_2d(x_test, Some(self.inner.n_features))?;
        let res = py
            .allow_threads(|| self.inner.predict(&x_flat, n_test, include_noise, seed))
            .map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("yhat_test", res.yhat_test)?;
        d.set_item("yhat_test_mean", res.yhat_test_mean)?;
        if let Some(yp) = res.y_pred_test {
            d.set_item("y_pred_test", yp)?;
        }
        Ok(d)
    }

    /// Export all posterior summaries and metadata as a plain Python dictionary.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("yhat_train", &self.inner.yhat_train)?;
        d.set_item("yhat_train_mean", &self.inner.yhat_train_mean)?;
        d.set_item("yhat_test", &self.inner.yhat_test)?;
        d.set_item("yhat_test_mean", &self.inner.yhat_test_mean)?;
        d.set_item("sigma", &self.inner.sigma)?;
        d.set_item("varcount", &self.inner.varcount)?;
        d.set_item("varcount_mean", &self.inner.varcount_mean)?;
        d.set_item("varprob", &self.inner.varprob)?;
        d.set_item("varprob_mean", &self.inner.varprob_mean)?;
        d.set_item("fmean", self.inner.fmean)?;
        d.set_item("tau", self.inner.tau)?;
        d.set_item("lambda", self.inner.lambda)?;
        d.set_item("sigest", self.inner.sigest)?;
        d.set_item("active_columns", &self.inner.active_columns)?;
        d.set_item("cutpoints", &self.inner.cutpoints)?;
        d.set_item("n_kept_trees", self.inner.n_kept_trees())?;
        d.set_item("n_features", self.inner.n_features)?;
        d.set_item("n_train", self.inner.n_train)?;
        d.set_item("ntree", self.inner.ntree)?;
        d.set_item("ndpost", self.inner.ndpost)?;
        Ok(d)
    }

    #[getter]
    fn yhat_train(&self) -> Vec<Vec<f64>> {
        self.inner.yhat_train.clone()
    }

    #[getter]
    fn yhat_train_mean(&self) -> Vec<f64> {
        self.inner.yhat_train_mean.clone()
    }

    #[getter]
    fn yhat_test(&self) -> Option<Vec<Vec<f64>>> {
        self.inner.yhat_test.clone()
    }

    #[getter]
    fn yhat_test_mean(&self) -> Option<Vec<f64>> {
        self.inner.yhat_test_mean.clone()
    }

    #[getter]
    fn sigma(&self) -> Vec<f64> {
        self.inner.sigma.clone()
    }

    #[getter]
    fn varcount(&self) -> Vec<Vec<usize>> {
        self.inner.varcount.clone()
    }

    #[getter]
    fn varcount_mean(&self) -> Vec<f64> {
        self.inner.varcount_mean.clone()
    }

    #[getter]
    fn varprob(&self) -> Vec<Vec<f64>> {
        self.inner.varprob.clone()
    }

    #[getter]
    fn varprob_mean(&self) -> Vec<f64> {
        self.inner.varprob_mean.clone()
    }

    #[getter]
    fn fmean(&self) -> f64 {
        self.inner.fmean
    }

    #[getter]
    fn tau(&self) -> f64 {
        self.inner.tau
    }

    #[getter]
    fn prior_lambda(&self) -> f64 {
        self.inner.lambda
    }

    #[getter]
    fn sigest(&self) -> f64 {
        self.inner.sigest
    }

    #[getter]
    fn active_columns(&self) -> Vec<usize> {
        self.inner.active_columns.clone()
    }

    #[getter]
    fn cutpoints(&self) -> Vec<Vec<f64>> {
        self.inner.cutpoints.clone()
    }

    #[getter]
    fn n_kept_trees(&self) -> usize {
        self.inner.n_kept_trees()
    }

    #[getter]
    fn n_features(&self) -> usize {
        self.inner.n_features
    }

    #[getter]
    fn n_train(&self) -> usize {
        self.inner.n_train
    }

    #[getter]
    fn ntree(&self) -> usize {
        self.inner.ntree
    }

    #[getter]
    fn ndpost(&self) -> usize {
        self.inner.ndpost
    }
}

/// Fit a Chipman, George & McCulloch (2010) BART or Linero (2018) DART model (`BART::wbart`).
#[pyfunction]
#[pyo3(signature = (
    x_train,
    y_train,
    x_test=None,
    ntree=200,
    ndpost=500,
    nskip=100,
    keepevery=1,
    nkeeptreedraws=None,
    sparse=false,
    k=2.0,
    power=2.0,
    base=0.95,
    sigdf=3.0,
    sigquant=0.90,
    numcut=100,
    usequants=false,
    a=0.5,
    b=1.0,
    rho=None,
    sigma_est=None,
    seed=42,
    weights=None,
    fmean=None,
    progress_callback=None
))]
#[allow(clippy::too_many_arguments)]
pub fn py_fit_bart<'py>(
    py: Python<'py>,
    x_train: &Bound<'py, PyAny>,
    y_train: &Bound<'py, PyAny>,
    x_test: Option<&Bound<'py, PyAny>>,
    ntree: usize,
    ndpost: usize,
    nskip: usize,
    keepevery: usize,
    nkeeptreedraws: Option<usize>,
    sparse: bool,
    k: f64,
    power: f64,
    base: f64,
    sigdf: f64,
    sigquant: f64,
    numcut: usize,
    usequants: bool,
    a: f64,
    b: f64,
    rho: Option<f64>,
    sigma_est: Option<f64>,
    seed: u64,
    weights: Option<&Bound<'py, PyAny>>,
    fmean: Option<f64>,
    progress_callback: Option<PyObject>,
) -> PyResult<PyBartFit> {
    let (x_tr_flat, n_train, n_features) = extract_matrix_2d(x_train, None)?;
    let y_tr_vec = extract_vec_f64(y_train)?;
    if y_tr_vec.len() != n_train {
        return Err(PyValueError::new_err(format!(
            "y_train length ({}) does not match x_train rows ({n_train})",
            y_tr_vec.len()
        )));
    }

    let (x_te_opt, n_test) = match x_test {
        Some(obj) if !obj.is_none() => {
            let (xt, nt, _) = extract_matrix_2d(obj, Some(n_features))?;
            (Some(xt), nt)
        }
        _ => (None, 0),
    };

    let w_opt = match weights {
        Some(obj) if !obj.is_none() => Some(extract_vec_f64(obj)?),
        _ => None,
    };

    let cfg = BartConfig {
        x_train: x_tr_flat,
        n_train,
        n_features,
        y_train: y_tr_vec,
        x_test: x_te_opt,
        n_test,
        weights: w_opt,
        fmean,
        ntree,
        ndpost,
        nskip,
        keepevery,
        nkeeptreedraws,
        sparse,
        k,
        power,
        base,
        sigdf,
        sigquant,
        numcut,
        usequants,
        a,
        b,
        rho,
        sigma_est,
        seed,
    };

    let (cb, err_slot) = make_bart_progress_cb(progress_callback);
    let fit_res = py.allow_threads(move || fit_bart_with_progress(&cfg, cb));

    match fit_res {
        Ok(fit) => Ok(PyBartFit { inner: fit }),
        Err(BfError::Cancelled) => {
            if let Ok(mut guard) = err_slot.lock() {
                if let Some(err) = guard.take() {
                    return Err(err);
                }
            }
            Err(PyValueError::new_err("BART fitting cancelled"))
        }
        Err(e) => Err(to_py_err(e)),
    }
}

/// Calibrate the scaled inverse-chi-square scale parameter `lambda` satisfying
/// `P(sigma < sigest) = sigquant` under `sigma^2 ~ Inv-chi^2(sigdf, lambda)`.
#[pyfunction]
#[pyo3(signature = (sigest, sigdf=3.0, sigquant=0.90))]
pub fn py_bart_calibrate_lambda(sigest: f64, sigdf: f64, sigquant: f64) -> PyResult<f64> {
    bart_calibrate_lambda(sigest, sigdf, sigquant).map_err(to_py_err)
}

/// Exact analytical collapsed tree marginal log-likelihood and conjugate leaf posterior moments.
#[pyfunction]
#[pyo3(signature = (residuals, leaf_ids, n_leaves, tau, sigma2, weights=None))]
pub fn py_bart_tree_log_marginal<'py>(
    py: Python<'py>,
    residuals: &Bound<'py, PyAny>,
    leaf_ids: Vec<usize>,
    n_leaves: usize,
    tau: f64,
    sigma2: f64,
    weights: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let r_vec = extract_vec_f64(residuals)?;
    let w_opt = match weights {
        Some(obj) if !obj.is_none() => Some(extract_vec_f64(obj)?),
        _ => None,
    };
    let out = bart_tree_log_marginal(&r_vec, &leaf_ids, n_leaves, tau, sigma2, w_opt.as_deref())
        .map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("log_marginal", out.log_marginal)?;
    d.set_item("leaf_means", out.leaf_means)?;
    d.set_item("leaf_vars", out.leaf_vars)?;
    Ok(d)
}

/// CGM depth-dependent tree splitting probability `base * (1 + depth)^(-power)`.
#[pyfunction]
#[pyo3(signature = (depth, base=0.95, power=2.0))]
pub fn py_bart_split_prior(depth: u16, base: f64, power: f64) -> f64 {
    tree_split_prior(depth, base, power)
}

/// Exact Linero (2018) DART log joint density `ln p(s | theta) + ln p(theta)` under
/// `theta / (theta + rho) ~ Beta(a, b)`.
#[pyfunction]
#[pyo3(signature = (theta, log_s, a=0.5, b=1.0, rho=None))]
pub fn py_bart_dart_theta_log_post(
    theta: f64,
    log_s: Vec<f64>,
    a: f64,
    b: f64,
    rho: Option<f64>,
) -> PyResult<f64> {
    let rho_val = rho.unwrap_or_else(|| log_s.len() as f64);
    dart_theta_log_posterior(theta, &log_s, a, b, rho_val).map_err(to_py_err)
}

/// Build `BART::bartModelMatrix` cutpoint grids and non-constant `active_columns`.
#[pyfunction]
#[pyo3(signature = (x_train, numcut=100, usequants=false))]
pub fn py_bart_build_cutpoints<'py>(
    py: Python<'py>,
    x_train: &Bound<'py, PyAny>,
    numcut: usize,
    usequants: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (x_flat, n_train, n_features) = extract_matrix_2d(x_train, None)?;
    let cp = build_cutpoints(&x_flat, n_train, n_features, numcut, usequants).map_err(to_py_err)?;
    let d = PyDict::new(py);
    d.set_item("active_columns", cp.active_columns)?;
    d.set_item("cutpoints", cp.cutpoints)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyBartFit>()?;
    m.add_function(wrap_pyfunction!(py_fit_bart, m)?)?;
    m.add_function(wrap_pyfunction!(py_bart_calibrate_lambda, m)?)?;
    m.add_function(wrap_pyfunction!(py_bart_tree_log_marginal, m)?)?;
    m.add_function(wrap_pyfunction!(py_bart_split_prior, m)?)?;
    m.add_function(wrap_pyfunction!(py_bart_dart_theta_log_post, m)?)?;
    m.add_function(wrap_pyfunction!(py_bart_build_cutpoints, m)?)?;
    Ok(())
}
