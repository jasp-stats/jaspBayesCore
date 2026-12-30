//! All 6 `bsts 0.9.11` / `Boom 0.9.16` Gaussian linear state-space components:
//! - `LocalLevel` (`AddLocalLevel`)
//! - `LocalLinearTrend` (`AddLocalLinearTrend`)
//! - `SemilocalLinearTrend` (`AddSemilocalLinearTrend`)
//! - `Seasonal` (`AddSeasonal`, arbitrary count, arbitrary `season_duration >= 1`)
//! - `Ar` (`AddAr`, stationary AR(p)) and `AutoAr` (`AddAutoAr`, spike-and-slab AR(p))
//! - `DynamicRegression` (`AddDynamicRegression`, time-varying random-walk coefficients)

use nalgebra::{Cholesky, DMatrix, DVector};
use rand::seq::SliceRandom;
use rand::Rng;
use rand_distr::{Distribution, Exp, StandardNormal};

use crate::bsts::distributions::{
    is_ar_stationary, sample_sd_from_chisq_posterior, sample_trunc_normal,
};
use crate::bsts::kalman::{SsmMatrices, TimeVarying};
use crate::error::{BfError, Result};

/// Boom `SdPrior(sigma_guess, sample_size, initial_value, fixed, upper_limit)`.
#[derive(Debug, Clone)]
pub struct SdPriorSpec {
    pub sigma_guess: f64,
    pub sample_size: f64,
    pub initial_value: Option<f64>,
    pub fixed: bool,
    pub upper_limit: f64,
}

impl SdPriorSpec {
    pub fn new(sigma_guess: f64, sample_size: f64, upper_limit: f64) -> Self {
        Self {
            sigma_guess,
            sample_size,
            initial_value: None,
            fixed: false,
            upper_limit,
        }
    }

    pub fn validate(&self, label: &str) -> Result<()> {
        if !self.sigma_guess.is_finite() || self.sigma_guess <= 0.0 {
            return Err(BfError::InvalidInput(format!(
                "{label}: sigma_guess must be finite and > 0"
            )));
        }
        if !self.sample_size.is_finite() || self.sample_size <= 0.0 {
            return Err(BfError::InvalidInput(format!(
                "{label}: sample_size must be finite and > 0"
            )));
        }
        if self.upper_limit.is_nan() || self.upper_limit <= 0.0 {
            return Err(BfError::InvalidInput(format!(
                "{label}: upper_limit must be > 0 (or +inf)"
            )));
        }
        if let Some(iv) = self.initial_value {
            if !iv.is_finite() || iv <= 0.0 {
                return Err(BfError::InvalidInput(format!(
                    "{label}: initial_value must be finite and > 0"
                )));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn prior_ss(&self) -> f64 {
        self.sample_size * self.sigma_guess * self.sigma_guess
    }

    #[inline]
    pub fn resolved_initial(&self) -> f64 {
        let raw = self.initial_value.unwrap_or(self.sigma_guess);
        if self.upper_limit.is_finite() {
            raw.min(self.upper_limit)
        } else {
            raw
        }
    }
}

/// Boom `NormalPrior(mu, sigma, initial_value, fixed)`.
#[derive(Debug, Clone)]
pub struct NormalPriorSpec {
    pub mu: f64,
    pub sigma: f64,
    pub initial_value: Option<f64>,
    pub fixed: bool,
}

impl NormalPriorSpec {
    pub fn new(mu: f64, sigma: f64) -> Self {
        Self {
            mu,
            sigma,
            initial_value: None,
            fixed: false,
        }
    }

    pub fn validate(&self, label: &str) -> Result<()> {
        if !self.mu.is_finite() || !self.sigma.is_finite() || self.sigma < 0.0 {
            return Err(BfError::InvalidInput(format!(
                "{label}: NormalPrior requires finite mu and sigma >= 0"
            )));
        }
        Ok(())
    }

    #[inline]
    pub fn resolved_initial(&self) -> f64 {
        self.initial_value.unwrap_or(self.mu)
    }
}

/// Boom `Ar1CoefficientPrior(mu, sigma, force_stationary, force_positive, initial_value)`.
#[derive(Debug, Clone)]
pub struct Ar1PriorSpec {
    pub mu: f64,
    pub sigma: f64,
    pub force_stationary: bool,
    pub force_positive: bool,
    pub initial_value: Option<f64>,
    pub fixed: bool,
}

impl Default for Ar1PriorSpec {
    fn default() -> Self {
        Self {
            mu: 0.0,
            sigma: 1.0,
            force_stationary: true,
            force_positive: false,
            initial_value: None,
            fixed: false,
        }
    }
}

impl Ar1PriorSpec {
    pub fn bounds(&self) -> (f64, f64) {
        let lo = if self.force_positive {
            0.0
        } else if self.force_stationary {
            -1.0 + 1e-9
        } else {
            f64::NEG_INFINITY
        };
        let hi = if self.force_stationary {
            1.0 - 1e-9
        } else {
            f64::INFINITY
        };
        (lo, hi)
    }

    pub fn resolved_initial(&self) -> f64 {
        let (lo, hi) = self.bounds();
        self.initial_value.unwrap_or(self.mu).clamp(lo, hi)
    }
}

/// Boom `SpikeSlabArPrior` specification for `AddAutoAr`.
#[derive(Debug, Clone)]
pub struct AutoArPriorSpec {
    pub prior_inclusion_probs: Option<Vec<f64>>,
    pub prior_mean: Option<Vec<f64>>,
    pub prior_sd: Option<Vec<f64>>,
    pub prior_df: f64,
    pub expected_r2: f64,
    pub sigma_upper_limit: f64,
    pub truncate_stationary: bool,
}

impl Default for AutoArPriorSpec {
    fn default() -> Self {
        Self {
            prior_inclusion_probs: None,
            prior_mean: None,
            prior_sd: None,
            prior_df: 1.0,
            expected_r2: 0.5,
            sigma_upper_limit: f64::INFINITY,
            truncate_stationary: true,
        }
    }
}

/// Specification of a single BSTS state component (mirrors `bsts::Add*`).
#[derive(Debug, Clone)]
pub enum StateComponentSpec {
    LocalLevel {
        name: Option<String>,
        sigma_prior: Option<SdPriorSpec>,
        initial_state_prior: Option<NormalPriorSpec>,
    },
    LocalLinearTrend {
        name: Option<String>,
        level_sigma_prior: Option<SdPriorSpec>,
        slope_sigma_prior: Option<SdPriorSpec>,
        initial_level_prior: Option<NormalPriorSpec>,
        initial_slope_prior: Option<NormalPriorSpec>,
    },
    SemilocalLinearTrend {
        name: Option<String>,
        level_sigma_prior: Option<SdPriorSpec>,
        slope_sigma_prior: Option<SdPriorSpec>,
        slope_mean_prior: Option<NormalPriorSpec>,
        slope_ar1_prior: Option<Ar1PriorSpec>,
        initial_level_prior: Option<NormalPriorSpec>,
        initial_slope_prior: Option<NormalPriorSpec>,
    },
    Seasonal {
        name: Option<String>,
        nseasons: usize,
        season_duration: usize,
        sigma_prior: Option<SdPriorSpec>,
        initial_state_prior: Option<NormalPriorSpec>,
        /// Optional explicit multivariate initial mean vector (length `nseasons - 1`).
        initial_state_mean_vec: Option<Vec<f64>>,
    },
    Ar {
        name: Option<String>,
        lags: usize,
        sigma_prior: Option<SdPriorSpec>,
        /// Optional explicit diagonal initial variance (defaults to `1.0` matching `bsts 0.9.11`).
        initial_state_sd: Option<f64>,
    },
    AutoAr {
        name: Option<String>,
        lags: usize,
        prior: AutoArPriorSpec,
        initial_state_sd: Option<f64>,
    },
    DynamicRegression {
        name: Option<String>,
        /// Row-major `T * K_dyn` predictor matrix (no intercept).
        x_dynamic: Vec<f64>,
        k_dyn: usize,
        /// Optional per-column `SdPrior` (defaults to `SdPrior(0.01 * sdy / sdx[k], 1.0, Inf)`).
        sigma_priors: Option<Vec<SdPriorSpec>>,
        initial_state_sd: Option<f64>,
    },
}

/// Recorded MCMC parameter draws for a single state component.
#[derive(Debug, Clone)]
pub enum ComponentDraws {
    LocalLevel {
        name: String,
        sigma_level: Vec<f64>,
    },
    LocalLinearTrend {
        name: String,
        sigma_level: Vec<f64>,
        sigma_slope: Vec<f64>,
    },
    SemilocalLinearTrend {
        name: String,
        sigma_level: Vec<f64>,
        sigma_slope: Vec<f64>,
        slope_mean: Vec<f64>,
        slope_ar1: Vec<f64>,
    },
    Seasonal {
        name: String,
        nseasons: usize,
        season_duration: usize,
        sigma_seasonal: Vec<f64>,
    },
    Ar {
        name: String,
        lags: usize,
        /// Flat row-major `niter * lags`.
        ar_coefficients: Vec<f64>,
        sigma_ar: Vec<f64>,
    },
    AutoAr {
        name: String,
        lags: usize,
        /// Flat row-major `niter * lags`.
        ar_coefficients: Vec<f64>,
        sigma_ar: Vec<f64>,
    },
    DynamicRegression {
        name: String,
        k: usize,
        /// Flat row-major `niter * k`.
        sigma_dynamic: Vec<f64>,
        /// Flat row-major `niter * k * T` (`draw * k * T + j * T + t`).
        dynamic_beta: Vec<f64>,
    },
}

impl ComponentDraws {
    pub fn name(&self) -> &str {
        match self {
            Self::LocalLevel { name, .. }
            | Self::LocalLinearTrend { name, .. }
            | Self::SemilocalLinearTrend { name, .. }
            | Self::Seasonal { name, .. }
            | Self::Ar { name, .. }
            | Self::AutoAr { name, .. }
            | Self::DynamicRegression { name, .. } => name,
        }
    }

    pub fn state_dim(&self) -> usize {
        match self {
            Self::LocalLevel { .. } => 1,
            Self::LocalLinearTrend { .. } => 2,
            Self::SemilocalLinearTrend { .. } => 3,
            Self::Seasonal { nseasons, .. } => nseasons - 1,
            Self::Ar { lags, .. } | Self::AutoAr { lags, .. } => *lags,
            Self::DynamicRegression { k, .. } => *k,
        }
    }

    pub fn is_trend(&self) -> bool {
        matches!(
            self,
            Self::LocalLevel { .. }
                | Self::LocalLinearTrend { .. }
                | Self::SemilocalLinearTrend { .. }
        )
    }

    pub fn truncate(&mut self, niter: usize, n_time: usize) {
        match self {
            Self::LocalLevel { sigma_level, .. } => sigma_level.truncate(niter),
            Self::LocalLinearTrend {
                sigma_level,
                sigma_slope,
                ..
            } => {
                sigma_level.truncate(niter);
                sigma_slope.truncate(niter);
            }
            Self::SemilocalLinearTrend {
                sigma_level,
                sigma_slope,
                slope_mean,
                slope_ar1,
                ..
            } => {
                sigma_level.truncate(niter);
                sigma_slope.truncate(niter);
                slope_mean.truncate(niter);
                slope_ar1.truncate(niter);
            }
            Self::Seasonal { sigma_seasonal, .. } => sigma_seasonal.truncate(niter),
            Self::Ar {
                lags,
                ar_coefficients,
                sigma_ar,
                ..
            }
            | Self::AutoAr {
                lags,
                ar_coefficients,
                sigma_ar,
                ..
            } => {
                ar_coefficients.truncate(niter * (*lags));
                sigma_ar.truncate(niter);
            }
            Self::DynamicRegression {
                k,
                sigma_dynamic,
                dynamic_beta,
                ..
            } => {
                sigma_dynamic.truncate(niter * (*k));
                dynamic_beta.truncate(niter * (*k) * n_time);
            }
        }
    }
}

/// Live mutable state of a compiled state component during MCMC.
#[derive(Debug, Clone)]
pub(crate) enum LiveComponent {
    LocalLevel {
        name: String,
        sigma_prior: SdPriorSpec,
        init_mean: f64,
        init_sd: f64,
        sigma_level: f64,
    },
    LocalLinearTrend {
        name: String,
        level_sigma_prior: SdPriorSpec,
        slope_sigma_prior: SdPriorSpec,
        init_level_mean: f64,
        init_level_sd: f64,
        init_slope_mean: f64,
        init_slope_sd: f64,
        sigma_level: f64,
        sigma_slope: f64,
    },
    SemilocalLinearTrend {
        name: String,
        level_sigma_prior: SdPriorSpec,
        slope_sigma_prior: SdPriorSpec,
        slope_mean_prior: NormalPriorSpec,
        slope_ar1_prior: Ar1PriorSpec,
        init_level_mean: f64,
        init_level_sd: f64,
        init_slope_mean: f64,
        init_slope_sd: f64,
        sigma_level: f64,
        sigma_slope: f64,
        slope_mean: f64,
        slope_ar1: f64,
    },
    Seasonal {
        name: String,
        nseasons: usize,
        season_duration: usize,
        sigma_prior: SdPriorSpec,
        init_mean: Vec<f64>,
        init_sd: f64,
        sigma_seasonal: f64,
    },
    Ar {
        name: String,
        lags: usize,
        sigma_prior: SdPriorSpec,
        init_sd: f64,
        phi: Vec<f64>,
        sigma_ar: f64,
    },
    AutoAr {
        name: String,
        lags: usize,
        prior_inclusion_probs: Vec<f64>,
        prior_mean: Vec<f64>,
        prior_sd: Vec<f64>,
        sigma_prior: SdPriorSpec,
        truncate_stationary: bool,
        init_sd: f64,
        gamma: Vec<bool>,
        phi: Vec<f64>,
        sigma_ar: f64,
    },
    DynamicRegression {
        name: String,
        k: usize,
        /// `T` rows of length `k`
        x_rows: Vec<Vec<f64>>,
        sigma_priors: Vec<SdPriorSpec>,
        init_sd: f64,
        sigma_dynamic: Vec<f64>,
    },
}

impl LiveComponent {
    pub fn compile(
        spec: &StateComponentSpec,
        n_time: usize,
        sdy: f64,
        y0: f64,
        y_last: f64,
    ) -> Result<Self> {
        match spec {
            StateComponentSpec::LocalLevel {
                name,
                sigma_prior,
                initial_state_prior,
            } => {
                let sp = sigma_prior
                    .clone()
                    .unwrap_or_else(|| SdPriorSpec::new(0.01 * sdy, 0.01, sdy));
                sp.validate("LocalLevel.sigma_prior")?;
                let ip = initial_state_prior
                    .clone()
                    .unwrap_or_else(|| NormalPriorSpec::new(y0, sdy));
                ip.validate("LocalLevel.initial_state_prior")?;
                let sigma_level = sp.resolved_initial();
                Ok(Self::LocalLevel {
                    name: name.clone().unwrap_or_else(|| "trend".into()),
                    sigma_prior: sp,
                    init_mean: ip.mu,
                    init_sd: ip.sigma,
                    sigma_level,
                })
            }
            StateComponentSpec::LocalLinearTrend {
                name,
                level_sigma_prior,
                slope_sigma_prior,
                initial_level_prior,
                initial_slope_prior,
            } => {
                let lsp = level_sigma_prior
                    .clone()
                    .unwrap_or_else(|| SdPriorSpec::new(0.01 * sdy, 0.01, sdy));
                lsp.validate("LocalLinearTrend.level_sigma_prior")?;
                let ssp = slope_sigma_prior
                    .clone()
                    .unwrap_or_else(|| SdPriorSpec::new(0.01 * sdy, 0.01, sdy));
                ssp.validate("LocalLinearTrend.slope_sigma_prior")?;
                let ilp = initial_level_prior
                    .clone()
                    .unwrap_or_else(|| NormalPriorSpec::new(y0, sdy));
                ilp.validate("LocalLinearTrend.initial_level_prior")?;
                // Exact match to bsts::AddLocalLinearTrend: (final.y - initial.y) / length(y)
                let default_slope_mean = (y_last - y0) / (n_time.max(1) as f64);
                let isp = initial_slope_prior
                    .clone()
                    .unwrap_or_else(|| NormalPriorSpec::new(default_slope_mean, sdy));
                isp.validate("LocalLinearTrend.initial_slope_prior")?;
                let sigma_level = lsp.resolved_initial();
                let sigma_slope = ssp.resolved_initial();
                Ok(Self::LocalLinearTrend {
                    name: name.clone().unwrap_or_else(|| "trend".into()),
                    level_sigma_prior: lsp,
                    slope_sigma_prior: ssp,
                    init_level_mean: ilp.mu,
                    init_level_sd: ilp.sigma,
                    init_slope_mean: isp.mu,
                    init_slope_sd: isp.sigma,
                    sigma_level,
                    sigma_slope,
                })
            }
            StateComponentSpec::SemilocalLinearTrend {
                name,
                level_sigma_prior,
                slope_sigma_prior,
                slope_mean_prior,
                slope_ar1_prior,
                initial_level_prior,
                initial_slope_prior,
            } => {
                let lsp = level_sigma_prior
                    .clone()
                    .unwrap_or_else(|| SdPriorSpec::new(0.01 * sdy, 0.01, sdy));
                lsp.validate("SemilocalLinearTrend.level_sigma_prior")?;
                let ssp = slope_sigma_prior
                    .clone()
                    .unwrap_or_else(|| SdPriorSpec::new(0.01 * sdy, 0.01, sdy));
                ssp.validate("SemilocalLinearTrend.slope_sigma_prior")?;
                let smp = slope_mean_prior
                    .clone()
                    .unwrap_or_else(|| NormalPriorSpec::new(0.0, sdy));
                smp.validate("SemilocalLinearTrend.slope_mean_prior")?;
                let sap = slope_ar1_prior.clone().unwrap_or_default();
                if !sap.mu.is_finite() || !sap.sigma.is_finite() || sap.sigma <= 0.0 {
                    return Err(BfError::InvalidInput(
                        "SemilocalLinearTrend.slope_ar1_prior requires finite mu and sigma > 0"
                            .into(),
                    ));
                }
                let ilp = initial_level_prior
                    .clone()
                    .unwrap_or_else(|| NormalPriorSpec::new(y0, sdy));
                ilp.validate("SemilocalLinearTrend.initial_level_prior")?;
                let isp = initial_slope_prior
                    .clone()
                    .unwrap_or_else(|| NormalPriorSpec::new(0.0, sdy));
                isp.validate("SemilocalLinearTrend.initial_slope_prior")?;

                // Avoid the centered-Gibbs level-vs-slope zero-variance trap when starting
                // phi = 0 with tiny sigma_slope = 0.01 * sdy (Boom's SemilocalLinearTrendStateModel
                // initializes at O(1)/diffuse scale rather than 0.01 * sdy).
                let diffuse_init = |sp: &SdPriorSpec| -> f64 {
                    if sp.fixed || sp.initial_value.is_some() {
                        sp.resolved_initial()
                    } else {
                        let init = (0.2 * sdy).max(sp.sigma_guess);
                        if sp.upper_limit.is_finite() {
                            init.min(sp.upper_limit)
                        } else {
                            init
                        }
                    }
                };
                let sigma_level = diffuse_init(&lsp);
                let sigma_slope = diffuse_init(&ssp);
                let slope_mean = smp.resolved_initial();
                let slope_ar1 = sap.resolved_initial();
                Ok(Self::SemilocalLinearTrend {
                    name: name.clone().unwrap_or_else(|| "trend".into()),
                    level_sigma_prior: lsp,
                    slope_sigma_prior: ssp,
                    slope_mean_prior: smp,
                    slope_ar1_prior: sap,
                    init_level_mean: ilp.mu,
                    init_level_sd: ilp.sigma,
                    init_slope_mean: isp.mu,
                    init_slope_sd: isp.sigma,
                    sigma_level,
                    sigma_slope,
                    slope_mean,
                    slope_ar1,
                })
            }
            StateComponentSpec::Seasonal {
                name,
                nseasons,
                season_duration,
                sigma_prior,
                initial_state_prior,
                initial_state_mean_vec,
            } => {
                if *nseasons < 2 {
                    return Err(BfError::InvalidInput(
                        "Seasonal component requires nseasons >= 2".into(),
                    ));
                }
                if *season_duration < 1 {
                    return Err(BfError::InvalidInput(
                        "Seasonal component requires season_duration >= 1".into(),
                    ));
                }
                let dim = nseasons - 1;
                let sp = sigma_prior
                    .clone()
                    .unwrap_or_else(|| SdPriorSpec::new(0.01 * sdy, 0.01, sdy));
                sp.validate("Seasonal.sigma_prior")?;
                let ip = initial_state_prior
                    .clone()
                    .unwrap_or_else(|| NormalPriorSpec::new(0.0, sdy));
                ip.validate("Seasonal.initial_state_prior")?;
                let init_mean = match initial_state_mean_vec {
                    Some(v) => {
                        if v.len() != dim {
                            return Err(BfError::InvalidInput(format!(
                                "Seasonal initial_state_mean_vec length {} != nseasons - 1 ({})",
                                v.len(),
                                dim
                            )));
                        }
                        v.clone()
                    }
                    // Exact match to Boom::CreateSeasonalStateModel for scalar NormalPrior:
                    // all S seasonal effects share mean mu, so centered contrasts have mean 0.
                    None => vec![0.0; dim],
                };
                let sigma_seasonal = sp.resolved_initial();
                Ok(Self::Seasonal {
                    name: name
                        .clone()
                        .unwrap_or_else(|| format!("seasonal.{nseasons}.{season_duration}")),
                    nseasons: *nseasons,
                    season_duration: *season_duration,
                    sigma_prior: sp,
                    init_mean,
                    init_sd: ip.sigma,
                    sigma_seasonal,
                })
            }
            StateComponentSpec::Ar {
                name,
                lags,
                sigma_prior,
                initial_state_sd,
            } => {
                if *lags < 1 {
                    return Err(BfError::InvalidInput(
                        "Ar component requires lags >= 1".into(),
                    ));
                }
                let sp = sigma_prior
                    .clone()
                    .unwrap_or_else(|| SdPriorSpec::new(0.01 * sdy, 0.01, f64::INFINITY));
                sp.validate("Ar.sigma_prior")?;
                let init_sd = initial_state_sd.unwrap_or(1.0); // exact match to bsts 0.9.11
                if !init_sd.is_finite() || init_sd <= 0.0 {
                    return Err(BfError::InvalidInput(
                        "Ar.initial_state_sd must be finite and > 0".into(),
                    ));
                }
                // Avoid the centered-Gibbs zero-variance trap when starting phi = 0 with
                // sigma_ar = 0.01 * sdy << sigma_obs = sdy (Boom's ArStateModel starts at
                // unit / O(sdy) scale rather than sigma_prior$prior.guess).
                let sigma_ar = if sp.fixed || sp.initial_value.is_some() {
                    sp.resolved_initial()
                } else {
                    let init = (0.5 * sdy).max(sp.sigma_guess);
                    if sp.upper_limit.is_finite() {
                        init.min(sp.upper_limit)
                    } else {
                        init
                    }
                };
                Ok(Self::Ar {
                    name: name.clone().unwrap_or_else(|| format!("Ar{lags}")),
                    lags: *lags,
                    sigma_prior: sp,
                    init_sd,
                    phi: vec![0.0; *lags],
                    sigma_ar,
                })
            }
            StateComponentSpec::AutoAr {
                name,
                lags,
                prior,
                initial_state_sd,
            } => {
                if *lags < 1 {
                    return Err(BfError::InvalidInput(
                        "AutoAr component requires lags >= 1".into(),
                    ));
                }
                let p = *lags;
                let pis = match &prior.prior_inclusion_probs {
                    Some(v) => {
                        if v.len() != p || v.iter().any(|x| !x.is_finite() || *x < 0.0 || *x > 1.0)
                        {
                            return Err(BfError::InvalidInput(
                                "AutoAr prior_inclusion_probs must have length lags in [0, 1]"
                                    .into(),
                            ));
                        }
                        v.clone()
                    }
                    None => (0..p).map(|j| 0.8 * 0.8_f64.powi(j as i32)).collect(),
                };
                let pmean = match &prior.prior_mean {
                    Some(v) => {
                        if v.len() != p || v.iter().any(|x| !x.is_finite()) {
                            return Err(BfError::InvalidInput(
                                "AutoAr prior_mean must have length lags and be finite".into(),
                            ));
                        }
                        v.clone()
                    }
                    None => vec![0.0; p],
                };
                let psd = match &prior.prior_sd {
                    Some(v) => {
                        if v.len() != p || v.iter().any(|x| !x.is_finite() || *x <= 0.0) {
                            return Err(BfError::InvalidInput(
                                "AutoAr prior_sd must have length lags and be > 0".into(),
                            ));
                        }
                        v.clone()
                    }
                    None => (0..p).map(|j| 0.5 * 0.8_f64.powi(j as i32)).collect(),
                };
                if !(0.0..1.0).contains(&prior.expected_r2) {
                    return Err(BfError::InvalidInput(
                        "AutoAr expected_r2 must lie in (0, 1)".into(),
                    ));
                }
                let sigma_guess = ((1.0 - prior.expected_r2) * sdy * sdy).sqrt();
                let sp = SdPriorSpec::new(sigma_guess, prior.prior_df, prior.sigma_upper_limit);
                sp.validate("AutoAr.sigma_prior")?;
                let init_sd = initial_state_sd.unwrap_or(1.0); // exact match to bsts 0.9.11
                if !init_sd.is_finite() || init_sd <= 0.0 {
                    return Err(BfError::InvalidInput(
                        "AutoAr.initial_state_sd must be finite and > 0".into(),
                    ));
                }
                // Avoid the centered-Gibbs zero-variance trap when starting phi = 0 with
                // sigma_ar = 0.01 * sdy << sigma_obs = sdy (Boom's ArStateModel starts at
                // unit / O(sdy) scale rather than sigma_prior$prior.guess).
                let sigma_ar = if sp.fixed || sp.initial_value.is_some() {
                    sp.resolved_initial()
                } else {
                    let init = (0.5 * sdy).max(sp.sigma_guess);
                    if sp.upper_limit.is_finite() {
                        init.min(sp.upper_limit)
                    } else {
                        init
                    }
                };
                let gamma: Vec<bool> = pis.iter().map(|&pi| pi >= 1.0).collect();
                Ok(Self::AutoAr {
                    name: name.clone().unwrap_or_else(|| format!("Ar{p}")),
                    lags: p,
                    prior_inclusion_probs: pis,
                    prior_mean: pmean,
                    prior_sd: psd,
                    sigma_prior: sp,
                    truncate_stationary: prior.truncate_stationary,
                    init_sd,
                    gamma,
                    phi: vec![0.0; p],
                    sigma_ar,
                })
            }
            StateComponentSpec::DynamicRegression {
                name,
                x_dynamic,
                k_dyn,
                sigma_priors,
                initial_state_sd,
            } => {
                if *k_dyn == 0 {
                    return Err(BfError::InvalidInput(
                        "DynamicRegression requires k_dyn >= 1".into(),
                    ));
                }
                if x_dynamic.len() != n_time * (*k_dyn) {
                    return Err(BfError::InvalidInput(format!(
                        "DynamicRegression x_dynamic length {} != n_time * k_dyn ({} * {})",
                        x_dynamic.len(),
                        n_time,
                        k_dyn
                    )));
                }
                if x_dynamic.iter().any(|v| !v.is_finite()) {
                    return Err(BfError::InvalidInput(
                        "DynamicRegression predictors contain missing or non-finite values".into(),
                    ));
                }
                let k = *k_dyn;
                let mut x_rows = Vec::with_capacity(n_time);
                for t in 0..n_time {
                    x_rows.push(x_dynamic[t * k..(t + 1) * k].to_vec());
                }
                let priors = match sigma_priors {
                    Some(ps) => {
                        if ps.len() != k {
                            return Err(BfError::InvalidInput(format!(
                                "DynamicRegression sigma_priors length {} != k_dyn ({})",
                                ps.len(),
                                k
                            )));
                        }
                        for (j, p) in ps.iter().enumerate() {
                            p.validate(&format!("DynamicRegression.sigma_priors[{j}]"))?;
                        }
                        ps.clone()
                    }
                    None => {
                        // Exact match to bsts::DynamicRegressionRandomWalkOptions:
                        // SdPrior(0.01 * sdy / sdx[j], sample_size = 1.0, upper_limit = Inf)
                        let mut ps = Vec::with_capacity(k);
                        for j in 0..k {
                            let mean_j =
                                (0..n_time).map(|t| x_rows[t][j]).sum::<f64>() / (n_time as f64);
                            let var_j = if n_time > 1 {
                                (0..n_time)
                                    .map(|t| (x_rows[t][j] - mean_j).powi(2))
                                    .sum::<f64>()
                                    / ((n_time - 1) as f64)
                            } else {
                                1.0
                            };
                            let sdx = if var_j > 0.0 { var_j.sqrt() } else { 1.0 };
                            ps.push(SdPriorSpec::new(0.01 * sdy / sdx, 1.0, f64::INFINITY));
                        }
                        ps
                    }
                };
                let init_sd = initial_state_sd.unwrap_or(1.0); // exact match to bsts 0.9.11
                if !init_sd.is_finite() || init_sd <= 0.0 {
                    return Err(BfError::InvalidInput(
                        "DynamicRegression.initial_state_sd must be finite and > 0".into(),
                    ));
                }
                let sigma_dynamic: Vec<f64> = priors.iter().map(|p| p.resolved_initial()).collect();
                Ok(Self::DynamicRegression {
                    name: name.clone().unwrap_or_else(|| "dynamic".into()),
                    k,
                    x_rows,
                    sigma_priors: priors,
                    init_sd,
                    sigma_dynamic,
                })
            }
        }
    }

    pub fn name(&self) -> &str {
        match self {
            Self::LocalLevel { name, .. }
            | Self::LocalLinearTrend { name, .. }
            | Self::SemilocalLinearTrend { name, .. }
            | Self::Seasonal { name, .. }
            | Self::Ar { name, .. }
            | Self::AutoAr { name, .. }
            | Self::DynamicRegression { name, .. } => name,
        }
    }

    pub fn state_dim(&self) -> usize {
        match self {
            Self::LocalLevel { .. } => 1,
            Self::LocalLinearTrend { .. } => 2,
            Self::SemilocalLinearTrend { .. } => 3,
            Self::Seasonal { nseasons, .. } => nseasons - 1,
            Self::Ar { lags, .. } | Self::AutoAr { lags, .. } => *lags,
            Self::DynamicRegression { k, .. } => *k,
        }
    }

    pub fn has_time_varying_z(&self) -> bool {
        matches!(self, Self::DynamicRegression { .. })
    }

    pub fn has_time_varying_tq(&self) -> bool {
        matches!(self, Self::Seasonal { season_duration, .. } if *season_duration > 1)
    }

    /// Scalar contribution `Z_{t,c}^T alpha_{t,c}` of this component at time `t`.
    #[inline]
    pub fn contribution(&self, alpha_slice: &[f64], t: usize) -> f64 {
        match self {
            Self::LocalLevel { .. }
            | Self::LocalLinearTrend { .. }
            | Self::SemilocalLinearTrend { .. }
            | Self::Seasonal { .. }
            | Self::Ar { .. }
            | Self::AutoAr { .. } => alpha_slice[0],
            Self::DynamicRegression { x_rows, k, .. } => {
                let row = &x_rows[t];
                let mut acc = 0.0;
                for j in 0..*k {
                    acc += row[j] * alpha_slice[j];
                }
                acc
            }
        }
    }

    pub fn init_draws(&self, niter: usize, n_time: usize) -> ComponentDraws {
        match self {
            Self::LocalLevel { name, .. } => ComponentDraws::LocalLevel {
                name: name.clone(),
                sigma_level: Vec::with_capacity(niter),
            },
            Self::LocalLinearTrend { name, .. } => ComponentDraws::LocalLinearTrend {
                name: name.clone(),
                sigma_level: Vec::with_capacity(niter),
                sigma_slope: Vec::with_capacity(niter),
            },
            Self::SemilocalLinearTrend { name, .. } => ComponentDraws::SemilocalLinearTrend {
                name: name.clone(),
                sigma_level: Vec::with_capacity(niter),
                sigma_slope: Vec::with_capacity(niter),
                slope_mean: Vec::with_capacity(niter),
                slope_ar1: Vec::with_capacity(niter),
            },
            Self::Seasonal {
                name,
                nseasons,
                season_duration,
                ..
            } => ComponentDraws::Seasonal {
                name: name.clone(),
                nseasons: *nseasons,
                season_duration: *season_duration,
                sigma_seasonal: Vec::with_capacity(niter),
            },
            Self::Ar { name, lags, .. } => ComponentDraws::Ar {
                name: name.clone(),
                lags: *lags,
                ar_coefficients: Vec::with_capacity(niter * (*lags)),
                sigma_ar: Vec::with_capacity(niter),
            },
            Self::AutoAr { name, lags, .. } => ComponentDraws::AutoAr {
                name: name.clone(),
                lags: *lags,
                ar_coefficients: Vec::with_capacity(niter * (*lags)),
                sigma_ar: Vec::with_capacity(niter),
            },
            Self::DynamicRegression { name, k, .. } => ComponentDraws::DynamicRegression {
                name: name.clone(),
                k: *k,
                sigma_dynamic: Vec::with_capacity(niter * (*k)),
                dynamic_beta: Vec::with_capacity(niter * (*k) * n_time),
            },
        }
    }

    pub fn record_draw(&self, draws: &mut ComponentDraws, alpha_traj: &[DVector<f64>], offset: usize) {
        match (self, draws) {
            (
                Self::LocalLevel { sigma_level, .. },
                ComponentDraws::LocalLevel {
                    sigma_level: out, ..
                },
            ) => out.push(*sigma_level),
            (
                Self::LocalLinearTrend {
                    sigma_level,
                    sigma_slope,
                    ..
                },
                ComponentDraws::LocalLinearTrend {
                    sigma_level: out_l,
                    sigma_slope: out_s,
                    ..
                },
            ) => {
                out_l.push(*sigma_level);
                out_s.push(*sigma_slope);
            }
            (
                Self::SemilocalLinearTrend {
                    sigma_level,
                    sigma_slope,
                    slope_mean,
                    slope_ar1,
                    ..
                },
                ComponentDraws::SemilocalLinearTrend {
                    sigma_level: out_l,
                    sigma_slope: out_s,
                    slope_mean: out_m,
                    slope_ar1: out_a,
                    ..
                },
            ) => {
                out_l.push(*sigma_level);
                out_s.push(*sigma_slope);
                out_m.push(*slope_mean);
                out_a.push(*slope_ar1);
            }
            (
                Self::Seasonal { sigma_seasonal, .. },
                ComponentDraws::Seasonal {
                    sigma_seasonal: out,
                    ..
                },
            ) => out.push(*sigma_seasonal),
            (
                Self::Ar { phi, sigma_ar, .. },
                ComponentDraws::Ar {
                    ar_coefficients,
                    sigma_ar: out_s,
                    ..
                },
            )
            | (
                Self::AutoAr { phi, sigma_ar, .. },
                ComponentDraws::AutoAr {
                    ar_coefficients,
                    sigma_ar: out_s,
                    ..
                },
            ) => {
                ar_coefficients.extend_from_slice(phi);
                out_s.push(*sigma_ar);
            }
            (
                Self::DynamicRegression {
                    k, sigma_dynamic, ..
                },
                ComponentDraws::DynamicRegression {
                    sigma_dynamic: out_s,
                    dynamic_beta,
                    ..
                },
            ) => {
                out_s.extend_from_slice(sigma_dynamic);
                for j in 0..*k {
                    for alpha_t in alpha_traj {
                        dynamic_beta.push(alpha_t[offset + j]);
                    }
                }
            }
            _ => unreachable!("ComponentDraws variant must match LiveComponent"),
        }
    }

    /// Conjugate / slice / SSVS Gibbs update of component parameters given drawn state trajectory.
    pub fn update_params<R: Rng + ?Sized>(
        &mut self,
        alpha_traj: &[DVector<f64>],
        offset: usize,
        rng: &mut R,
    ) {
        match self {
            Self::LocalLevel {
                sigma_prior,
                sigma_level,
                ..
            } => update_local_level(alpha_traj, offset, sigma_prior, sigma_level, rng),
            Self::LocalLinearTrend {
                level_sigma_prior,
                slope_sigma_prior,
                sigma_level,
                sigma_slope,
                ..
            } => update_local_linear_trend(
                alpha_traj,
                offset,
                level_sigma_prior,
                slope_sigma_prior,
                sigma_level,
                sigma_slope,
                rng,
            ),
            Self::SemilocalLinearTrend {
                level_sigma_prior,
                slope_sigma_prior,
                slope_mean_prior,
                slope_ar1_prior,
                sigma_level,
                sigma_slope,
                slope_mean,
                slope_ar1,
                ..
            } => update_semilocal_linear_trend(
                alpha_traj,
                offset,
                level_sigma_prior,
                slope_sigma_prior,
                slope_mean_prior,
                slope_ar1_prior,
                sigma_level,
                sigma_slope,
                slope_mean,
                slope_ar1,
                rng,
            ),
            Self::Seasonal {
                nseasons,
                season_duration,
                sigma_prior,
                sigma_seasonal,
                ..
            } => update_seasonal(
                alpha_traj,
                offset,
                *nseasons,
                *season_duration,
                sigma_prior,
                sigma_seasonal,
                rng,
            ),
            Self::Ar {
                lags,
                sigma_prior,
                phi,
                sigma_ar,
                ..
            } => update_ar(alpha_traj, offset, *lags, sigma_prior, phi, sigma_ar, rng),
            Self::AutoAr {
                lags,
                prior_inclusion_probs,
                prior_mean,
                prior_sd,
                sigma_prior,
                truncate_stationary,
                gamma,
                phi,
                sigma_ar,
                ..
            } => update_auto_ar(
                alpha_traj,
                offset,
                *lags,
                prior_inclusion_probs,
                prior_mean,
                prior_sd,
                sigma_prior,
                *truncate_stationary,
                gamma,
                phi,
                sigma_ar,
                rng,
            ),
            Self::DynamicRegression {
                k,
                sigma_priors,
                sigma_dynamic,
                ..
            } => update_dynamic_regression(
                alpha_traj,
                offset,
                *k,
                sigma_priors,
                sigma_dynamic,
                rng,
            ),
        }
    }
}

/// Exact conjugate truncated Inverse-Gamma update for `LocalLevel` innovation SD `sigma_level`.
// @method: bsts-local-level
pub(crate) fn update_local_level<R: Rng + ?Sized>(
    alpha_traj: &[DVector<f64>],
    offset: usize,
    sigma_prior: &SdPriorSpec,
    sigma_level: &mut f64,
    rng: &mut R,
) {
    if sigma_prior.fixed || alpha_traj.len() < 2 {
        return;
    }
    let n = alpha_traj.len() - 1;
    let mut ss = 0.0;
    for t in 0..n {
        let diff = alpha_traj[t + 1][offset] - alpha_traj[t][offset];
        ss += diff * diff;
    }
    *sigma_level = sample_sd_from_chisq_posterior(
        sigma_prior.sample_size,
        sigma_prior.prior_ss(),
        sigma_prior.upper_limit,
        n,
        ss,
        rng,
    );
}

/// Exact conjugate truncated Inverse-Gamma updates for `LocalLinearTrend` `(sigma_level, sigma_slope)`.
// @method: bsts-local-linear-trend
pub(crate) fn update_local_linear_trend<R: Rng + ?Sized>(
    alpha_traj: &[DVector<f64>],
    offset: usize,
    level_sigma_prior: &SdPriorSpec,
    slope_sigma_prior: &SdPriorSpec,
    sigma_level: &mut f64,
    sigma_slope: &mut f64,
    rng: &mut R,
) {
    if alpha_traj.len() < 2 {
        return;
    }
    let n = alpha_traj.len() - 1;
    let mut ss_level = 0.0;
    let mut ss_slope = 0.0;
    for t in 0..n {
        let mu_t = alpha_traj[t][offset];
        let delta_t = alpha_traj[t][offset + 1];
        let mu_next = alpha_traj[t + 1][offset];
        let delta_next = alpha_traj[t + 1][offset + 1];
        let e_level = mu_next - mu_t - delta_t;
        let e_slope = delta_next - delta_t;
        ss_level += e_level * e_level;
        ss_slope += e_slope * e_slope;
    }
    if !level_sigma_prior.fixed {
        *sigma_level = sample_sd_from_chisq_posterior(
            level_sigma_prior.sample_size,
            level_sigma_prior.prior_ss(),
            level_sigma_prior.upper_limit,
            n,
            ss_level,
            rng,
        );
    }
    if !slope_sigma_prior.fixed {
        *sigma_slope = sample_sd_from_chisq_posterior(
            slope_sigma_prior.sample_size,
            slope_sigma_prior.prior_ss(),
            slope_sigma_prior.upper_limit,
            n,
            ss_slope,
            rng,
        );
    }
}

/// Exact conjugate Gibbs updates for `SemilocalLinearTrend` `(sigma_level, D, phi, sigma_slope)`.
// @method: bsts-semilocal-trend
#[allow(clippy::too_many_arguments)]
pub(crate) fn update_semilocal_linear_trend<R: Rng + ?Sized>(
    alpha_traj: &[DVector<f64>],
    offset: usize,
    level_sigma_prior: &SdPriorSpec,
    slope_sigma_prior: &SdPriorSpec,
    slope_mean_prior: &NormalPriorSpec,
    slope_ar1_prior: &Ar1PriorSpec,
    sigma_level: &mut f64,
    sigma_slope: &mut f64,
    slope_mean: &mut f64,
    slope_ar1: &mut f64,
    rng: &mut R,
) {
    if alpha_traj.len() < 2 {
        return;
    }
    let n = alpha_traj.len() - 1;

    // 1. Level innovation SD
    if !level_sigma_prior.fixed {
        let mut ss_level = 0.0;
        for t in 0..n {
            let e = alpha_traj[t + 1][offset] - alpha_traj[t][offset] - alpha_traj[t][offset + 1];
            ss_level += e * e;
        }
        *sigma_level = sample_sd_from_chisq_posterior(
            level_sigma_prior.sample_size,
            level_sigma_prior.prior_ss(),
            level_sigma_prior.upper_limit,
            n,
            ss_level,
            rng,
        );
    }

    let inv_sig2 = 1.0 / ((*sigma_slope).max(1e-12).powi(2));

    // 2. Long-run slope mean D | delta, phi, sigma_slope
    // delta_{t+1} - phi * delta_t = (1 - phi) * D + zeta_t
    if !slope_mean_prior.fixed && slope_mean_prior.sigma > 0.0 {
        let one_minus_phi = 1.0 - *slope_ar1;
        let prior_prec = 1.0 / (slope_mean_prior.sigma * slope_mean_prior.sigma);
        let lik_prec = (n as f64) * one_minus_phi * one_minus_phi * inv_sig2;
        let post_prec = prior_prec + lik_prec;
        let mut sum_resid = 0.0;
        for t in 0..n {
            let d_t = alpha_traj[t][offset + 1];
            let d_next = alpha_traj[t + 1][offset + 1];
            sum_resid += d_next - (*slope_ar1) * d_t;
        }
        let post_mean =
            (prior_prec * slope_mean_prior.mu + one_minus_phi * inv_sig2 * sum_resid) / post_prec;
        let post_sd = (1.0 / post_prec).sqrt();
        let z: f64 = StandardNormal.sample(rng);
        *slope_mean = post_mean + post_sd * z;
    }

    // 3. Slope AR(1) persistence phi | delta, D, sigma_slope (truncated Normal on bounds)
    // u_t = delta_t - D;  u_{t+1} = phi * u_t + zeta_t
    if !slope_ar1_prior.fixed && slope_ar1_prior.sigma > 0.0 {
        let d_val = *slope_mean;
        let mut s_uu = 0.0;
        let mut s_u_unext = 0.0;
        for t in 0..n {
            let u_t = alpha_traj[t][offset + 1] - d_val;
            let u_next = alpha_traj[t + 1][offset + 1] - d_val;
            s_uu += u_t * u_t;
            s_u_unext += u_t * u_next;
        }
        let prior_prec = 1.0 / (slope_ar1_prior.sigma * slope_ar1_prior.sigma);
        let post_prec = prior_prec + s_uu * inv_sig2;
        let post_mean = (prior_prec * slope_ar1_prior.mu + s_u_unext * inv_sig2) / post_prec;
        let post_sd = (1.0 / post_prec).sqrt();
        let (lo, hi) = slope_ar1_prior.bounds();
        *slope_ar1 = sample_trunc_normal(post_mean, post_sd, lo, hi, rng);
    }

    // 4. Slope innovation SD sigma_slope | delta, D, phi
    if !slope_sigma_prior.fixed {
        let d_val = *slope_mean;
        let phi_val = *slope_ar1;
        let mut ss_slope = 0.0;
        for t in 0..n {
            let u_t = alpha_traj[t][offset + 1] - d_val;
            let u_next = alpha_traj[t + 1][offset + 1] - d_val;
            let e = u_next - phi_val * u_t;
            ss_slope += e * e;
        }
        *sigma_slope = sample_sd_from_chisq_posterior(
            slope_sigma_prior.sample_size,
            slope_sigma_prior.prior_ss(),
            slope_sigma_prior.upper_limit,
            n,
            ss_slope,
            rng,
        );
    }
}

/// Exact conjugate truncated Inverse-Gamma update for `Seasonal(S, D)` innovation SD
/// computed strictly over season-shift steps `(t + 1) % season_duration == 0`.
// @method: bsts-seasonal
pub(crate) fn update_seasonal<R: Rng + ?Sized>(
    alpha_traj: &[DVector<f64>],
    offset: usize,
    nseasons: usize,
    season_duration: usize,
    sigma_prior: &SdPriorSpec,
    sigma_seasonal: &mut f64,
    rng: &mut R,
) {
    if sigma_prior.fixed || alpha_traj.len() < 2 {
        return;
    }
    let dim = nseasons - 1;
    let n_trans = alpha_traj.len() - 1;
    let mut n_shifts = 0usize;
    let mut ss = 0.0;
    for t in 0..n_trans {
        if (t + 1) % season_duration == 0 {
            let sum_prev: f64 = (0..dim).map(|j| alpha_traj[t][offset + j]).sum();
            let innov = alpha_traj[t + 1][offset] + sum_prev;
            ss += innov * innov;
            n_shifts += 1;
        }
    }
    *sigma_seasonal = sample_sd_from_chisq_posterior(
        sigma_prior.sample_size,
        sigma_prior.prior_ss(),
        sigma_prior.upper_limit,
        n_shifts,
        ss,
        rng,
    );
}

/// Draw `phi_active ~ N(V * rhs, V) * I(phi in S_p)` via direct Cholesky rejection with
/// exact 1D quadratic-slice coordinate Gibbs fallback when near the stationarity boundary.
fn sample_stationary_ar_subset<R: Rng + ?Sized>(
    v_inv: &DMatrix<f64>,
    rhs: &DVector<f64>,
    active: &[usize],
    lags: usize,
    truncate_stationary: bool,
    cur_phi: &[f64],
    rng: &mut R,
) -> Vec<f64> {
    let q = active.len();
    if q == 0 {
        return vec![0.0; lags];
    }

    // Attempt Cholesky of v_inv (adding tiny ridge only if strictly singular)
    let chol_opt = Cholesky::new(v_inv.clone()).or_else(|| {
        let scale = (v_inv.trace().abs() / (q as f64)).max(1.0);
        for exp in [-12, -9, -6] {
            let mut m = v_inv.clone();
            let eps = scale * 10.0_f64.powi(exp);
            for i in 0..q {
                m[(i, i)] += eps;
            }
            if let Some(c) = Cholesky::new(m) {
                return Some(c);
            }
        }
        None
    });

    if let Some(chol) = chol_opt {
        let mean = chol.solve(rhs);
        let l_mat = chol.l();
        let max_tries = if truncate_stationary { 128 } else { 1 };
        let mut z = DVector::<f64>::zeros(q);
        for _ in 0..max_tries {
            for i in 0..q {
                z[i] = StandardNormal.sample(rng);
            }
            if let Some(delta) = l_mat.transpose().solve_upper_triangular(&z) {
                let mut cand = vec![0.0; lags];
                for (ii, &idx) in active.iter().enumerate() {
                    cand[idx] = mean[ii] + delta[ii];
                }
                if !truncate_stationary || is_ar_stationary(&cand) {
                    return cand;
                }
            }
        }
    }

    // Exact 1D quadratic coordinate slice sampler inside S_p (Neal 2003):
    // Always feasible because 0 is strictly inside S_p.
    let mut phi = vec![0.0; lags];
    let mut cur_active_ok = true;
    for (j, &val) in cur_phi.iter().enumerate() {
        if active.contains(&j) {
            phi[j] = val;
        } else if val != 0.0 {
            cur_active_ok = false;
        }
    }
    if !cur_active_ok || !is_ar_stationary(&phi) {
        phi.fill(0.0);
    }

    let exp1 = Exp::new(1.0).expect("rate = 1");
    for _sweep in 0..3 {
        for (ii, &col) in active.iter().enumerate() {
            let a_ii = v_inv[(ii, ii)];
            if a_ii <= 1e-15 || !a_ii.is_finite() {
                continue;
            }
            let mut cross = 0.0;
            for (jj, &col_j) in active.iter().enumerate() {
                if jj != ii {
                    cross += v_inv[(ii, jj)] * phi[col_j];
                }
            }
            let m_i = (rhs[ii] - cross) / a_ii;
            let cur_x = phi[col];
            let e = exp1.sample(rng);
            let diff0 = cur_x - m_i;
            // Exact super-level set of -0.5 * a_ii * (x - m_i)^2 >= -0.5 * a_ii * diff0^2 - e
            let half_w = (diff0 * diff0 + 2.0 * e / a_ii).sqrt();
            let mut lo = (m_i - half_w).max(-10.0);
            let mut hi = (m_i + half_w).min(10.0);
            if lo > cur_x {
                lo = cur_x;
            }
            if hi < cur_x {
                hi = cur_x;
            }
            for _step in 0..64 {
                if hi - lo < 1e-14 {
                    break;
                }
                let prop = lo + (hi - lo) * rng.gen::<f64>();
                phi[col] = prop;
                if is_ar_stationary(&phi) {
                    break;
                }
                if prop < cur_x {
                    lo = prop;
                } else {
                    hi = prop;
                }
                phi[col] = cur_x;
            }
        }
    }
    phi
}

/// Exact stationary AR(p) Gibbs update (`AddAr`): uniform prior on `phi in S_p`,
/// `SdPrior` on `sigma_ar`.
// @method: bsts-ar-update
pub(crate) fn update_ar<R: Rng + ?Sized>(
    alpha_traj: &[DVector<f64>],
    offset: usize,
    lags: usize,
    sigma_prior: &SdPriorSpec,
    phi: &mut Vec<f64>,
    sigma_ar: &mut f64,
    rng: &mut R,
) {
    if alpha_traj.len() < 2 {
        return;
    }
    let n = alpha_traj.len() - 1;
    let mut utu = DMatrix::<f64>::zeros(lags, lags);
    let mut utw = DVector::<f64>::zeros(lags);
    for t in 0..n {
        let w_t = alpha_traj[t + 1][offset];
        for i in 0..lags {
            let ui = alpha_traj[t][offset + i];
            utw[i] += ui * w_t;
            for j in i..lags {
                let uj = alpha_traj[t][offset + j];
                utu[(i, j)] += ui * uj;
            }
        }
    }
    for i in 0..lags {
        for j in (i + 1)..lags {
            utu[(j, i)] = utu[(i, j)];
        }
    }

    let inv_sig2 = 1.0 / ((*sigma_ar).max(1e-12).powi(2));
    let v_inv = &utu * inv_sig2;
    let rhs = &utw * inv_sig2;
    let active: Vec<usize> = (0..lags).collect();
    *phi = sample_stationary_ar_subset(&v_inv, &rhs, &active, lags, true, phi, rng);

    if !sigma_prior.fixed {
        let mut ss = 0.0;
        for t in 0..n {
            let mut pred = 0.0;
            for j in 0..lags {
                pred += phi[j] * alpha_traj[t][offset + j];
            }
            let e = alpha_traj[t + 1][offset] - pred;
            ss += e * e;
        }
        *sigma_ar = sample_sd_from_chisq_posterior(
            sigma_prior.sample_size,
            sigma_prior.prior_ss(),
            sigma_prior.upper_limit,
            n,
            ss,
            rng,
        );
    }
}

/// Exact Gaussian marginal log-likelihood `ln p(w | gamma, sigma_ar^2)` for `AutoAr`
/// with independent Gaussian slab `phi_j ~ N(mu_j, s_j^2)` (unscaled by `sigma_ar^2`,
/// exact match to `BoomSpikeSlab::SpikeSlabArPrior`).
fn auto_ar_log_marginal_given_sigma(
    utu: &DMatrix<f64>,
    utw: &DVector<f64>,
    wtw: f64,
    inv_sig2: f64,
    prior_mean: &[f64],
    prior_sd: &[f64],
    active: &[usize],
) -> f64 {
    // Omitting -0.5 * n * ln(2*pi*sigma^2) which is constant across subsets gamma
    if active.is_empty() {
        return -0.5 * wtw * inv_sig2;
    }
    let q = active.len();
    let mut v_inv = DMatrix::<f64>::zeros(q, q);
    let mut rhs = DVector::<f64>::zeros(q);
    let mut log_det_p = 0.0;
    let mut quad_prior = 0.0;
    for (ii, &i) in active.iter().enumerate() {
        let pi_inv = 1.0 / (prior_sd[i] * prior_sd[i]);
        log_det_p += pi_inv.ln();
        quad_prior += prior_mean[i] * prior_mean[i] * pi_inv;
        rhs[ii] = utw[i] * inv_sig2 + prior_mean[i] * pi_inv;
        for (jj, &j) in active.iter().enumerate() {
            v_inv[(ii, jj)] = utu[(i, j)] * inv_sig2;
        }
        v_inv[(ii, ii)] += pi_inv;
    }
    let Some(chol) = Cholesky::new(v_inv) else {
        return f64::NEG_INFINITY;
    };
    let l = chol.l();
    let log_det_v: f64 = 2.0 * (0..q).map(|i| l[(i, i)].ln()).sum::<f64>();
    let phi_hat = chol.solve(&rhs);
    let quad_post = rhs.dot(&phi_hat);
    0.5 * (log_det_p - log_det_v) - 0.5 * (wtw * inv_sig2 + quad_prior - quad_post)
}

/// Exact spike-and-slab `AutoAr(p)` Gibbs update matching `BoomSpikeSlab::SpikeSlabArPrior`.
// @method: bsts-auto-ar-update
#[allow(clippy::too_many_arguments)]
pub(crate) fn update_auto_ar<R: Rng + ?Sized>(
    alpha_traj: &[DVector<f64>],
    offset: usize,
    lags: usize,
    prior_inclusion_probs: &[f64],
    prior_mean: &[f64],
    prior_sd: &[f64],
    sigma_prior: &SdPriorSpec,
    truncate_stationary: bool,
    gamma: &mut [bool],
    phi: &mut Vec<f64>,
    sigma_ar: &mut f64,
    rng: &mut R,
) {
    if alpha_traj.len() < 2 {
        return;
    }
    let n = alpha_traj.len() - 1;
    let mut utu = DMatrix::<f64>::zeros(lags, lags);
    let mut utw = DVector::<f64>::zeros(lags);
    let mut wtw = 0.0;
    for t in 0..n {
        let w_t = alpha_traj[t + 1][offset];
        wtw += w_t * w_t;
        for i in 0..lags {
            let ui = alpha_traj[t][offset + i];
            utw[i] += ui * w_t;
            for j in i..lags {
                let uj = alpha_traj[t][offset + j];
                utu[(i, j)] += ui * uj;
            }
        }
    }
    for i in 0..lags {
        for j in (i + 1)..lags {
            utu[(j, i)] = utu[(i, j)];
        }
    }

    let inv_sig2 = 1.0 / ((*sigma_ar).max(1e-12).powi(2));

    for j in 0..lags {
        if prior_inclusion_probs[j] <= 0.0 {
            gamma[j] = false;
        } else if prior_inclusion_probs[j] >= 1.0 {
            gamma[j] = true;
        }
    }

    let mut order: Vec<usize> = (0..lags)
        .filter(|&j| prior_inclusion_probs[j] > 0.0 && prior_inclusion_probs[j] < 1.0)
        .collect();
    order.shuffle(rng);

    let mut active: Vec<usize> = (0..lags).filter(|&j| gamma[j]).collect();
    let mut cur_lm =
        auto_ar_log_marginal_given_sigma(&utu, &utw, wtw, inv_sig2, prior_mean, prior_sd, &active);

    for j in order {
        let pj = prior_inclusion_probs[j];
        let log_prior_odds = (pj / (1.0 - pj)).ln();
        let was_in = gamma[j];
        let mut alt_active = Vec::with_capacity(if was_in { active.len() - 1 } else { active.len() + 1 });
        if was_in {
            for &idx in &active {
                if idx != j {
                    alt_active.push(idx);
                }
            }
        } else {
            let mut inserted = false;
            for &idx in &active {
                if !inserted && j < idx {
                    alt_active.push(j);
                    inserted = true;
                }
                alt_active.push(idx);
            }
            if !inserted {
                alt_active.push(j);
            }
        }

        let alt_lm = auto_ar_log_marginal_given_sigma(
            &utu, &utw, wtw, inv_sig2, prior_mean, prior_sd, &alt_active,
        );
        let (lm_in, lm_out) = if was_in {
            (cur_lm, alt_lm)
        } else {
            (alt_lm, cur_lm)
        };
        let log_odds = log_prior_odds + (lm_in - lm_out);
        let prob_in = if log_odds >= 0.0 {
            1.0 / (1.0 + (-log_odds).exp())
        } else {
            let e = log_odds.exp();
            e / (1.0 + e)
        };
        let choose_in = rng.gen::<f64>() < prob_in;
        if choose_in != was_in {
            gamma[j] = choose_in;
            active = alt_active;
            cur_lm = alt_lm;
        }
    }

    // Draw phi_active | w, gamma, sigma_ar^2
    let q = active.len();
    if q == 0 {
        phi.fill(0.0);
    } else {
        let mut v_inv = DMatrix::<f64>::zeros(q, q);
        let mut rhs = DVector::<f64>::zeros(q);
        for (ii, &i) in active.iter().enumerate() {
            let pi_inv = 1.0 / (prior_sd[i] * prior_sd[i]);
            rhs[ii] = utw[i] * inv_sig2 + prior_mean[i] * pi_inv;
            for (jj, &j) in active.iter().enumerate() {
                v_inv[(ii, jj)] = utu[(i, j)] * inv_sig2;
            }
            v_inv[(ii, ii)] += pi_inv;
        }
        *phi = sample_stationary_ar_subset(
            &v_inv,
            &rhs,
            &active,
            lags,
            truncate_stationary,
            phi,
            rng,
        );
    }

    if !sigma_prior.fixed {
        let mut ss = 0.0;
        for t in 0..n {
            let mut pred = 0.0;
            for j in 0..lags {
                pred += phi[j] * alpha_traj[t][offset + j];
            }
            let e = alpha_traj[t + 1][offset] - pred;
            ss += e * e;
        }
        *sigma_ar = sample_sd_from_chisq_posterior(
            sigma_prior.sample_size,
            sigma_prior.prior_ss(),
            sigma_prior.upper_limit,
            n,
            ss,
            rng,
        );
    }
}

/// Exact conjugate truncated Inverse-Gamma updates for `DynamicRegression` per-predictor
/// random-walk innovation SDs `sigma_dynamic[k]`.
// @method: bsts-dynamic-regression
pub(crate) fn update_dynamic_regression<R: Rng + ?Sized>(
    alpha_traj: &[DVector<f64>],
    offset: usize,
    k: usize,
    sigma_priors: &[SdPriorSpec],
    sigma_dynamic: &mut [f64],
    rng: &mut R,
) {
    if alpha_traj.len() < 2 {
        return;
    }
    let n = alpha_traj.len() - 1;
    for j in 0..k {
        if sigma_priors[j].fixed {
            continue;
        }
        let mut ss = 0.0;
        for t in 0..n {
            let diff = alpha_traj[t + 1][offset + j] - alpha_traj[t][offset + j];
            ss += diff * diff;
        }
        sigma_dynamic[j] = sample_sd_from_chisq_posterior(
            sigma_priors[j].sample_size,
            sigma_priors[j].prior_ss(),
            sigma_priors[j].upper_limit,
            n,
            ss,
            rng,
        );
    }
}

/// Assemble the combined block-diagonal `SsmMatrices` across all live state components.
pub(crate) fn assemble_ssm(
    components: &[LiveComponent],
    offsets: &[usize],
    state_dim: usize,
    n_time: usize,
    sigma_obs: f64,
) -> SsmMatrices {
    let mut a0 = DVector::<f64>::zeros(state_dim);
    let mut p0 = DMatrix::<f64>::zeros(state_dim, state_dim);
    let mut p0_diag_sd = DVector::<f64>::zeros(state_dim);

    for (comp, &off) in components.iter().zip(offsets.iter()) {
        match comp {
            LiveComponent::LocalLevel {
                init_mean, init_sd, ..
            } => {
                a0[off] = *init_mean;
                p0[(off, off)] = init_sd * init_sd;
                p0_diag_sd[off] = *init_sd;
            }
            LiveComponent::LocalLinearTrend {
                init_level_mean,
                init_level_sd,
                init_slope_mean,
                init_slope_sd,
                ..
            } => {
                a0[off] = *init_level_mean;
                a0[off + 1] = *init_slope_mean;
                p0[(off, off)] = init_level_sd * init_level_sd;
                p0[(off + 1, off + 1)] = init_slope_sd * init_slope_sd;
                p0_diag_sd[off] = *init_level_sd;
                p0_diag_sd[off + 1] = *init_slope_sd;
            }
            LiveComponent::SemilocalLinearTrend {
                init_level_mean,
                init_level_sd,
                init_slope_mean,
                init_slope_sd,
                slope_mean,
                ..
            } => {
                a0[off] = *init_level_mean;
                a0[off + 1] = *init_slope_mean;
                a0[off + 2] = *slope_mean;
                p0[(off, off)] = init_level_sd * init_level_sd;
                p0[(off + 1, off + 1)] = init_slope_sd * init_slope_sd;
                p0[(off + 2, off + 2)] = 0.0;
                p0_diag_sd[off] = *init_level_sd;
                p0_diag_sd[off + 1] = *init_slope_sd;
                p0_diag_sd[off + 2] = 0.0;
            }
            LiveComponent::Seasonal {
                nseasons,
                init_mean,
                init_sd,
                ..
            } => {
                let dim = nseasons - 1;
                for j in 0..dim {
                    a0[off + j] = init_mean[j];
                    p0[(off + j, off + j)] = init_sd * init_sd;
                    p0_diag_sd[off + j] = *init_sd;
                }
            }
            LiveComponent::Ar { lags, init_sd, .. }
            | LiveComponent::AutoAr { lags, init_sd, .. } => {
                for j in 0..*lags {
                    p0[(off + j, off + j)] = init_sd * init_sd;
                    p0_diag_sd[off + j] = *init_sd;
                }
            }
            LiveComponent::DynamicRegression { k, init_sd, .. } => {
                for j in 0..*k {
                    p0[(off + j, off + j)] = init_sd * init_sd;
                    p0_diag_sd[off + j] = *init_sd;
                }
            }
        }
    }

    let z_varying = components.iter().any(|c| c.has_time_varying_z());
    let tq_varying = components.iter().any(|c| c.has_time_varying_tq());

    let fill_z = |t: usize| -> DVector<f64> {
        let mut z = DVector::<f64>::zeros(state_dim);
        for (comp, &off) in components.iter().zip(offsets.iter()) {
            match comp {
                LiveComponent::LocalLevel { .. }
                | LiveComponent::LocalLinearTrend { .. }
                | LiveComponent::SemilocalLinearTrend { .. }
                | LiveComponent::Seasonal { .. }
                | LiveComponent::Ar { .. }
                | LiveComponent::AutoAr { .. } => {
                    z[off] = 1.0;
                }
                LiveComponent::DynamicRegression { x_rows, k, .. } => {
                    let row = &x_rows[t];
                    for j in 0..*k {
                        z[off + j] = row[j];
                    }
                }
            }
        }
        z
    };

    let fill_tq = |t: usize| -> (DMatrix<f64>, DMatrix<f64>, DVector<f64>) {
        let mut t_mat = DMatrix::<f64>::zeros(state_dim, state_dim);
        let mut rqr = DMatrix::<f64>::zeros(state_dim, state_dim);
        let mut q_sd = DVector::<f64>::zeros(state_dim);

        for (comp, &off) in components.iter().zip(offsets.iter()) {
            match comp {
                LiveComponent::LocalLevel { sigma_level, .. } => {
                    t_mat[(off, off)] = 1.0;
                    rqr[(off, off)] = sigma_level * sigma_level;
                    q_sd[off] = *sigma_level;
                }
                LiveComponent::LocalLinearTrend {
                    sigma_level,
                    sigma_slope,
                    ..
                } => {
                    t_mat[(off, off)] = 1.0;
                    t_mat[(off, off + 1)] = 1.0;
                    t_mat[(off + 1, off + 1)] = 1.0;
                    rqr[(off, off)] = sigma_level * sigma_level;
                    rqr[(off + 1, off + 1)] = sigma_slope * sigma_slope;
                    q_sd[off] = *sigma_level;
                    q_sd[off + 1] = *sigma_slope;
                }
                LiveComponent::SemilocalLinearTrend {
                    sigma_level,
                    sigma_slope,
                    slope_ar1,
                    ..
                } => {
                    t_mat[(off, off)] = 1.0;
                    t_mat[(off, off + 1)] = 1.0;
                    t_mat[(off + 1, off + 1)] = *slope_ar1;
                    t_mat[(off + 1, off + 2)] = 1.0 - *slope_ar1;
                    t_mat[(off + 2, off + 2)] = 1.0;
                    rqr[(off, off)] = sigma_level * sigma_level;
                    rqr[(off + 1, off + 1)] = sigma_slope * sigma_slope;
                    q_sd[off] = *sigma_level;
                    q_sd[off + 1] = *sigma_slope;
                }
                LiveComponent::Seasonal {
                    nseasons,
                    season_duration,
                    sigma_seasonal,
                    ..
                } => {
                    let dim = nseasons - 1;
                    if (t + 1) % (*season_duration) == 0 {
                        for j in 0..dim {
                            t_mat[(off, off + j)] = -1.0;
                        }
                        for j in 1..dim {
                            t_mat[(off + j, off + j - 1)] = 1.0;
                        }
                        rqr[(off, off)] = sigma_seasonal * sigma_seasonal;
                        q_sd[off] = *sigma_seasonal;
                    } else {
                        for j in 0..dim {
                            t_mat[(off + j, off + j)] = 1.0;
                        }
                    }
                }
                LiveComponent::Ar {
                    lags,
                    phi,
                    sigma_ar,
                    ..
                }
                | LiveComponent::AutoAr {
                    lags,
                    phi,
                    sigma_ar,
                    ..
                } => {
                    for j in 0..*lags {
                        t_mat[(off, off + j)] = phi[j];
                    }
                    for j in 1..*lags {
                        t_mat[(off + j, off + j - 1)] = 1.0;
                    }
                    rqr[(off, off)] = sigma_ar * sigma_ar;
                    q_sd[off] = *sigma_ar;
                }
                LiveComponent::DynamicRegression {
                    k, sigma_dynamic, ..
                } => {
                    for j in 0..*k {
                        t_mat[(off + j, off + j)] = 1.0;
                        rqr[(off + j, off + j)] = sigma_dynamic[j] * sigma_dynamic[j];
                        q_sd[off + j] = sigma_dynamic[j];
                    }
                }
            }
        }
        (t_mat, rqr, q_sd)
    };

    let z = if z_varying {
        TimeVarying::Varying((0..n_time).map(fill_z).collect())
    } else {
        TimeVarying::Constant(fill_z(0))
    };

    let (t_mat, rqr, q_diag_sd) = if tq_varying {
        let mut ts = Vec::with_capacity(n_time);
        let mut qs = Vec::with_capacity(n_time);
        let mut sds = Vec::with_capacity(n_time);
        for t in 0..n_time {
            let (tm, qm, sdm) = fill_tq(t);
            ts.push(tm);
            qs.push(qm);
            sds.push(sdm);
        }
        (
            TimeVarying::Varying(ts),
            TimeVarying::Varying(qs),
            Some(TimeVarying::Varying(sds)),
        )
    } else {
        let (tm, qm, sdm) = fill_tq(0);
        (
            TimeVarying::Constant(tm),
            TimeVarying::Constant(qm),
            Some(TimeVarying::Constant(sdm)),
        )
    };

    SsmMatrices {
        state_dim,
        n_time,
        h: sigma_obs * sigma_obs,
        a0,
        p0,
        z,
        t_mat,
        rqr,
        q_diag_sd,
        p0_diag_sd: Some(p0_diag_sd),
    }
}
