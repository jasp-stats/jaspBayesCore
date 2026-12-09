//! Bayesian Linear and Generalized Linear Mixed Models (`jaspMixedModels`: `BLMM` & `BGLMM`).
//!
//! Pure-Rust replacement for JASP's `rstanarm` + `rstan` + `stanova` + `loo` + `emmeans` + `mgcv`
//! Bayesian mixed-models stack, powered by hand-derived analytic gradients, sparse $O(N)$ random-effect
//! block evaluation, exact Stan `decov()` Cholesky-LKJ non-centered parameterization, and parallel
//! multi-chain `nuts-rs` Hamiltonian Monte Carlo.

pub mod diagnostics;
pub mod families;
pub mod loo;
pub mod model;
pub mod model_spec;
pub mod postprocess;
pub mod transforms;

use std::sync::Arc;

use crate::design::DataTable;
use crate::error::Result;

pub use diagnostics::ParamDiagnosticSummary;
pub use families::{Family, Link};
pub use loo::FitStats;
pub use model::LogDensity;
pub use model_spec::{CompiledMixedModel, MixedConfig, RandomEffectSpec};
pub use postprocess::{
    ContrastRow, EmmeansResult, EmmeansRow, McmcDiagnostics, MixedFit, RanefGroup, StanovaRow,
    StanovaTermTable, VarCorrGroup,
};

/// Fit a Bayesian Linear or Generalized Linear Mixed Model (`BLMM` / `BGLMM`).
pub fn fit_mixed_model(data: &DataTable, config: &MixedConfig) -> Result<MixedFit> {
    let compiled = Arc::new(CompiledMixedModel::compile(data, config)?);
    let raw_chains = model::sample_mixed_model(Arc::clone(&compiled), config)?;
    let owned_compiled = Arc::try_unwrap(compiled).unwrap_or_else(|arc| (*arc).clone());
    Ok(postprocess::build_mixed_fit(
        owned_compiled,
        raw_chains,
        config.warmup,
        config.ci_level,
    ))
}

/// Convenience entry point for Bayesian Linear Mixed Models (`Gaussian` with `Identity` link).
pub fn fit_blmm(data: &DataTable, mut config: MixedConfig) -> Result<MixedFit> {
    config.family = Family::Gaussian;
    config.link = Link::Identity;
    fit_mixed_model(data, &config)
}

/// Convenience entry point for Bayesian Generalized Linear Mixed Models (`BGLMM`).
pub fn fit_bglmm(data: &DataTable, config: &MixedConfig) -> Result<MixedFit> {
    fit_mixed_model(data, config)
}
