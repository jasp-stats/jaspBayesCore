//! Bayesian Structural Time Series (Gaussian state-space models + spike-and-slab + dynamic regression).
//!
//! Pure-Rust engine matching `bsts 0.9.11`, `Boom 0.9.16`, `BoomSpikeSlab 1.2.7`, and
//! `jaspTimeSeries::bayesianStateSpace`:
//! - Exact univariate Kalman filter (Joseph-stabilized, exact missing-data skipping),
//!   Rauch-Tung-Striebel (RTS) disturbance smoother, and Durbin-Koopman (2002) simulation smoother.
//! - All 6 `bsts` state components: `LocalLevel`, `LocalLinearTrend`, `SemilocalLinearTrend`,
//!   `Seasonal` (arbitrary count & `season_duration`), `Ar`, `AutoAr`, and `DynamicRegression`.
//! - Static regression with exact `BoomSpikeSlab::SpikeSlabPrior` Zellner / diagonal-shrunk
//!   collapsed SSVS Gibbs sampling, forced-inclusion null-model columns, and intercept ambiguity
//!   removal (`bsts:::.RemoveInterceptAmbiguity`).
//! - Exact `SuggestBurn`, `summary.bsts` (residual SD, prediction SD, R^2, Harvey's GOF),
//!   and $h$-step posterior predictive simulation (`predict.bsts`).

pub mod components;
pub mod distributions;
pub mod kalman;
pub mod predict;
pub mod regression;
pub mod sampler;

pub use components::{
    Ar1PriorSpec, AutoArPriorSpec, ComponentDraws, NormalPriorSpec, SdPriorSpec, StateComponentSpec,
};
pub use distributions::{
    is_ar_stationary, log_upper_inc_gamma_ratio, sample_sd_from_chisq_posterior,
    sample_trunc_gamma, sample_trunc_normal,
};
pub use kalman::{
    durbin_koopman_draw, durbin_koopman_mc_summary, kalman_filter, kalman_filter_and_smoother,
    KalmanFilterCache, KalmanFilterOutput, SsmMatrices, TimeVarying,
};
pub use predict::{predict_bsts, suggest_burn, summarize_bsts, BstsPredictResult, BstsSummary};
pub use regression::{
    build_spike_slab_prior, sample_spike_slab_step, spike_slab_log_marginal,
    CompiledSpikeSlabPrior, SpikeSlabMarginalOutput, SpikeSlabPriorSpec,
};
pub use sampler::{fit_bsts, fit_bsts_with_progress, BstsConfig, BstsFit, BstsProgressCallback};
