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
pub use model::{LogDensity, ProgressCallback};
pub use model_spec::{CompiledMixedModel, MixedConfig, RandomEffectSpec};
pub use postprocess::{
    ContrastRow, EmmeansResult, EmmeansRow, McmcDiagnostics, MixedFit, RanefGroup, StanovaRow,
    StanovaTermTable, VarCorrGroup,
};

/// Fit a Bayesian Linear or Generalized Linear Mixed Model (`BLMM` / `BGLMM`)
/// with an optional progress & cooperative-cancellation callback.
///
/// The callback receives `(completed, total, phase_label)` and should return
/// `true` to continue or `false` to abort cleanly with `BfError::Cancelled`.
pub fn fit_mixed_model_with_progress(
    data: &DataTable,
    config: &MixedConfig,
    on_progress: Option<ProgressCallback>,
) -> Result<MixedFit> {
    let compiled = Arc::new(CompiledMixedModel::compile(data, config)?);
    let raw_chains = model::sample_mixed_model_with_progress(
        Arc::clone(&compiled),
        config,
        on_progress.clone(),
    )?;
    let owned_compiled = Arc::try_unwrap(compiled).unwrap_or_else(|arc| (*arc).clone());
    postprocess::build_mixed_fit_with_progress(
        owned_compiled,
        raw_chains,
        config.warmup,
        config.ci_level,
        on_progress,
    )
}

/// Fit a Bayesian Linear or Generalized Linear Mixed Model (`BLMM` / `BGLMM`).
pub fn fit_mixed_model(data: &DataTable, config: &MixedConfig) -> Result<MixedFit> {
    fit_mixed_model_with_progress(data, config, None)
}

/// Convenience entry point for Bayesian Linear Mixed Models (`Gaussian` with `Identity` link)
/// with optional progress/cancellation callback.
pub fn fit_blmm_with_progress(
    data: &DataTable,
    mut config: MixedConfig,
    on_progress: Option<ProgressCallback>,
) -> Result<MixedFit> {
    config.family = Family::Gaussian;
    config.link = Link::Identity;
    fit_mixed_model_with_progress(data, &config, on_progress)
}

/// Convenience entry point for Bayesian Linear Mixed Models (`Gaussian` with `Identity` link).
pub fn fit_blmm(data: &DataTable, config: MixedConfig) -> Result<MixedFit> {
    fit_blmm_with_progress(data, config, None)
}

/// Convenience entry point for Bayesian Generalized Linear Mixed Models (`BGLMM`)
/// with optional progress/cancellation callback.
pub fn fit_bglmm_with_progress(
    data: &DataTable,
    config: &MixedConfig,
    on_progress: Option<ProgressCallback>,
) -> Result<MixedFit> {
    fit_mixed_model_with_progress(data, config, on_progress)
}

/// Convenience entry point for Bayesian Generalized Linear Mixed Models (`BGLMM`).
pub fn fit_bglmm(data: &DataTable, config: &MixedConfig) -> Result<MixedFit> {
    fit_bglmm_with_progress(data, config, None)
}
