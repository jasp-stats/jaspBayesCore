//! PyO3 Python bindings for Bayesian State-Space Acceptance Sampling (`BayesianSSMforAS`).

use std::sync::{Arc, Mutex};

use jaspbayes_core::ssm::{SSM_JUMP_EXTRA_SD, SSM_JUMP_PROBABILITY};
use jaspbayes_core::{
    eval_ssm_logp_and_grad, normal_mixture_transport, sample_ssm_acceptance_with_progress, BfError,
    ProgressCallback, SsmConfig, SsmSampleResult,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::to_py_err;

fn make_ssm_progress_cb(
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

fn ssm_result_to_py<'py>(py: Python<'py>, res: SsmSampleResult) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("T", res.t)?;
    out.set_item("K", res.k)?;
    out.set_item("chains", res.chains)?;
    out.set_item("draws_per_chain", res.draws_per_chain)?;
    out.set_item("thin", res.thin)?;
    out.set_item("max_treedepth", res.max_treedepth)?;

    let chains_list = PyList::empty(py);
    for ch in res.chain_outputs {
        let cd = PyDict::new(py);
        cd.set_item("mu1", ch.mu1)?;
        cd.set_item("sigma_eta", ch.sigma_eta)?;
        cd.set_item("z_raw", ch.z_raw)?;
        cd.set_item("beta_predictor", ch.beta_predictor)?;
        cd.set_item("theta", ch.theta)?;
        cd.set_item("y_pred", ch.y_pred)?;
        cd.set_item("jump_responsibility", ch.jump_responsibility)?;
        cd.set_item("divergent__", ch.divergent)?;
        cd.set_item("treedepth__", ch.treedepth)?;
        cd.set_item("energy__", ch.energy)?;
        cd.set_item("accept_stat__", ch.accept_stat)?;
        chains_list.append(cd)?;
    }
    out.set_item("chain_outputs", chains_list)?;
    Ok(out)
}

/// Sample the Bayesian State-Space Acceptance Sampling model using parallel `nuts-rs` HMC.
#[pyfunction]
#[pyo3(signature = (
    y,
    n,
    s,
    prior_a=1.0,
    prior_b=1.0,
    prior_sigma_sd=1.0,
    x_flat=None,
    k=0,
    prior_beta_scale=0.707,
    warmup=2000,
    samples=5000,
    chains=3,
    thin=1,
    seed=1,
    adapt_delta=0.97,
    max_treedepth=15,
    progress_callback=None
))]
#[allow(clippy::too_many_arguments)]
pub fn py_sample_ssm_acceptance<'py>(
    py: Python<'py>,
    y: Vec<i64>,
    n: Vec<i64>,
    s: Vec<i64>,
    prior_a: f64,
    prior_b: f64,
    prior_sigma_sd: f64,
    x_flat: Option<Vec<f64>>,
    k: usize,
    prior_beta_scale: f64,
    warmup: usize,
    samples: usize,
    chains: usize,
    thin: usize,
    seed: u64,
    adapt_delta: f64,
    max_treedepth: u64,
    progress_callback: Option<PyObject>,
) -> PyResult<Bound<'py, PyDict>> {
    let cfg = SsmConfig {
        y,
        n,
        s,
        x_flat: x_flat.unwrap_or_default(),
        k,
        prior_a,
        prior_b,
        prior_sigma_sd,
        prior_beta_scale,
        warmup,
        samples,
        chains,
        thin,
        seed,
        adapt_delta,
        max_treedepth,
    };

    let (cb, err_slot) = make_ssm_progress_cb(progress_callback);
    let res = py.allow_threads(move || sample_ssm_acceptance_with_progress(&cfg, cb));

    match res {
        Ok(fit) => ssm_result_to_py(py, fit),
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

/// Evaluate exact `normal_mixture_transport(z, sigma, q, extra) -> (eta, d_eta_dz, d_eta_dsigma)`.
#[pyfunction]
#[pyo3(signature = (z, sigma, q=SSM_JUMP_PROBABILITY, extra=SSM_JUMP_EXTRA_SD))]
pub fn py_ssm_normal_mixture_transport(
    z: f64,
    sigma: f64,
    q: f64,
    extra: f64,
) -> PyResult<(f64, f64, f64)> {
    let r = normal_mixture_transport(z, sigma, q, extra)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((r.value, r.dz, r.dsigma))
}

/// Evaluate the exact unconstrained SSM log-posterior and analytic gradient at `q`.
#[pyfunction]
#[pyo3(signature = (
    q,
    y,
    n,
    prior_a=1.0,
    prior_b=1.0,
    prior_sigma_sd=1.0,
    x_flat=None,
    k=0,
    prior_beta_scale=0.707
))]
#[allow(clippy::too_many_arguments)]
pub fn py_ssm_logp_and_grad(
    q: Vec<f64>,
    y: Vec<i64>,
    n: Vec<i64>,
    prior_a: f64,
    prior_b: f64,
    prior_sigma_sd: f64,
    x_flat: Option<Vec<f64>>,
    k: usize,
    prior_beta_scale: f64,
) -> PyResult<(f64, Vec<f64>)> {
    eval_ssm_logp_and_grad(
        &q,
        &y,
        &n,
        &x_flat.unwrap_or_default(),
        k,
        prior_a,
        prior_b,
        prior_sigma_sd,
        prior_beta_scale,
    )
    .map_err(to_py_err)
}
