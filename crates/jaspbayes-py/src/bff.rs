//! PyO3 Python bindings for `jaspbayes_core::bff` (Bayes Factor Functions).

use jaspbayes_core::bff::{
    bff_chi2_grid, bff_chi2_logbf10, bff_f_grid, bff_f_logbf10, bff_t_grid, bff_t_logbf10,
    bff_z_grid, bff_z_logbf10,
};
use jaspbayes_core::Alternative;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::to_py_err;

fn parse_bff_alternative(alt: &str) -> PyResult<Alternative> {
    match alt {
        "two.sided" | "two-sided" | "two_sided" | "twoSided" | "equal" => Ok(Alternative::TwoSided),
        "greater" | "right" => Ok(Alternative::Greater),
        "less" | "left" => Ok(Alternative::Less),
        other => Err(PyValueError::new_err(format!(
            "Invalid alternative '{other}'. Expected 'two.sided', 'greater', or 'less'."
        ))),
    }
}

#[pyfunction]
#[pyo3(signature = (z_stat, tau2, r=1.0, alternative="two.sided"))]
pub fn py_bff_z_logbf10(z_stat: f64, tau2: f64, r: f64, alternative: &str) -> PyResult<f64> {
    let alt = parse_bff_alternative(alternative)?;
    bff_z_logbf10(z_stat, tau2, r, alt).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (t_stat, df, tau2, r=1.0, alternative="two.sided"))]
pub fn py_bff_t_logbf10(
    t_stat: f64,
    df: f64,
    tau2: f64,
    r: f64,
    alternative: &str,
) -> PyResult<f64> {
    let alt = parse_bff_alternative(alternative)?;
    bff_t_logbf10(t_stat, df, tau2, r, alt).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (f_stat, df1, df2, tau2, r=1.0))]
pub fn py_bff_f_logbf10(f_stat: f64, df1: f64, df2: f64, tau2: f64, r: f64) -> PyResult<f64> {
    bff_f_logbf10(f_stat, df1, df2, tau2, r).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (chi2_stat, df, tau2, r=1.0))]
pub fn py_bff_chi2_logbf10(chi2_stat: f64, df: f64, tau2: f64, r: f64) -> PyResult<f64> {
    bff_chi2_logbf10(chi2_stat, df, tau2, r).map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (z_stat, tau2, r=1.0, alternative="two.sided"))]
pub fn py_bff_z_grid(
    py: Python<'_>,
    z_stat: f64,
    tau2: Vec<f64>,
    r: f64,
    alternative: &str,
) -> PyResult<Vec<f64>> {
    let alt = parse_bff_alternative(alternative)?;
    py.allow_threads(move || bff_z_grid(z_stat, &tau2, r, alt))
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (t_stat, df, tau2, r=1.0, alternative="two.sided"))]
pub fn py_bff_t_grid(
    py: Python<'_>,
    t_stat: f64,
    df: f64,
    tau2: Vec<f64>,
    r: f64,
    alternative: &str,
) -> PyResult<Vec<f64>> {
    let alt = parse_bff_alternative(alternative)?;
    py.allow_threads(move || bff_t_grid(t_stat, df, &tau2, r, alt))
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (f_stat, df1, df2, tau2, r=1.0))]
pub fn py_bff_f_grid(
    py: Python<'_>,
    f_stat: f64,
    df1: f64,
    df2: f64,
    tau2: Vec<f64>,
    r: f64,
) -> PyResult<Vec<f64>> {
    py.allow_threads(move || bff_f_grid(f_stat, df1, df2, &tau2, r))
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (chi2_stat, df, tau2, r=1.0))]
pub fn py_bff_chi2_grid(
    py: Python<'_>,
    chi2_stat: f64,
    df: f64,
    tau2: Vec<f64>,
    r: f64,
) -> PyResult<Vec<f64>> {
    py.allow_threads(move || bff_chi2_grid(chi2_stat, df, &tau2, r))
        .map_err(to_py_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_bff_z_logbf10, m)?)?;
    m.add_function(wrap_pyfunction!(py_bff_t_logbf10, m)?)?;
    m.add_function(wrap_pyfunction!(py_bff_f_logbf10, m)?)?;
    m.add_function(wrap_pyfunction!(py_bff_chi2_logbf10, m)?)?;
    m.add_function(wrap_pyfunction!(py_bff_z_grid, m)?)?;
    m.add_function(wrap_pyfunction!(py_bff_t_grid, m)?)?;
    m.add_function(wrap_pyfunction!(py_bff_f_grid, m)?)?;
    m.add_function(wrap_pyfunction!(py_bff_chi2_grid, m)?)?;
    Ok(())
}
