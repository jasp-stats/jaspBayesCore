//! All 5 RoBTT likelihood families (`Normal`, `StudentT`, `Lognormal`, `Gamma`, `Beta`),
//! exact group moment-matching parameterizations, data truncation, summary-statistics
//! likelihood, and exact `Dual5` unconstrained log-posterior + analytic gradients.

use libm::lgamma;
use nuts_rs::LogpError;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::error::{BfError, Result};
use crate::math::special::LN_SQRT_2PI;
use crate::robtt::dual::{
    ln_beta_exact, log_std_normal_interval, log_std_normal_pdf, log_student_t_interval,
    log_student_t_interval_and_deriv, Dual5, MAX_DIM,
};
use crate::robtt::priors::PriorSpec;
use crate::robtt::transforms::ParamBounds;

/// Recoverable domain error for `nuts-rs` leapfrog rejection (e.g., `mu_i <= 0` in
/// Lognormal/Gamma or `sigma_i^2 >= mu_i * (1 - mu_i)` in Beta).
#[derive(Debug, Error)]
pub enum RobttEvalError {
    #[error("Parameters outside valid RoBTT likelihood or prior domain")]
    DomainError,
}

impl LogpError for RobttEvalError {
    fn is_recoverable(&self) -> bool {
        true
    }
}

/// Supported RoBTT likelihood families matching `FBartos/RoBTT`'s 5 Stan models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LikelihoodFamily {
    Normal,
    StudentT,
    Lognormal,
    Gamma,
    Beta,
}

impl LikelihoodFamily {
    pub fn from_name(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "normal" | "gaussian" | "norm" => Ok(Self::Normal),
            "t" | "student_t" | "student-t" | "studentt" => Ok(Self::StudentT),
            "lognormal" | "log_normal" | "log-normal" | "lnorm" => Ok(Self::Lognormal),
            "gamma" => Ok(Self::Gamma),
            "beta" => Ok(Self::Beta),
            other => Err(BfError::InvalidInput(format!(
                "Unknown RoBTT likelihood family '{other}'. Expected normal, t, lognormal, gamma, or beta."
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::StudentT => "t",
            Self::Lognormal => "lognormal",
            Self::Gamma => "gamma",
            Self::Beta => "beta",
        }
    }
}

/// Input dataset for RoBTT: either individual observations `(x1, x2)` or summary
/// statistics `(mean1, mean2, sd1, sd2, n1, n2)` (Normal likelihood only), with
/// optional per-group truncation intervals `[lb, ub]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RobttDataInput {
    Raw {
        x1: Vec<f64>,
        x2: Vec<f64>,
    },
    Summary {
        mean1: f64,
        mean2: f64,
        sd1: f64,
        sd2: f64,
        n1: usize,
        n2: usize,
    },
}

/// Complete data bundle including optional truncation intervals `(lb, ub)` per group.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobttData {
    pub input: RobttDataInput,
    /// Optional truncation `(lower, upper)` for group 1 (`-inf`/`+inf` allowed for one-sided).
    pub trunc1: Option<(f64, f64)>,
    /// Optional truncation `(lower, upper)` for group 2 (`-inf`/`+inf` allowed for one-sided).
    pub trunc2: Option<(f64, f64)>,
}

impl RobttData {
    pub fn raw(x1: Vec<f64>, x2: Vec<f64>) -> Self {
        Self {
            input: RobttDataInput::Raw { x1, x2 },
            trunc1: None,
            trunc2: None,
        }
    }

    pub fn raw_truncated(
        x1: Vec<f64>,
        x2: Vec<f64>,
        trunc1: (f64, f64),
        trunc2: (f64, f64),
    ) -> Self {
        Self {
            input: RobttDataInput::Raw { x1, x2 },
            trunc1: Some(trunc1),
            trunc2: Some(trunc2),
        }
    }

    pub fn summary(
        mean1: f64,
        mean2: f64,
        sd1: f64,
        sd2: f64,
        n1: usize,
        n2: usize,
    ) -> Self {
        Self {
            input: RobttDataInput::Summary {
                mean1,
                mean2,
                sd1,
                sd2,
                n1,
                n2,
            },
            trunc1: None,
            trunc2: None,
        }
    }

    pub fn is_truncated(&self) -> bool {
        self.trunc1.is_some() || self.trunc2.is_some()
    }

    pub fn is_summary(&self) -> bool {
        matches!(self.input, RobttDataInput::Summary { .. })
    }

    /// Filter out observations outside truncation bounds (matching `RoBTT::.check_data`).
    pub fn filter_truncated(&self) -> Result<(Self, usize)> {
        let Some((l1, u1)) = self.trunc1 else {
            if self.trunc2.is_some() {
                return Err(BfError::InvalidInput(
                    "Both trunc1 and trunc2 must be provided when truncating.".into(),
                ));
            }
            return Ok((self.clone(), 0));
        };
        let Some((l2, u2)) = self.trunc2 else {
            return Err(BfError::InvalidInput(
                "Both trunc1 and trunc2 must be provided when truncating.".into(),
            ));
        };
        if l1 >= u1 || l2 >= u2 || l1.is_nan() || u1.is_nan() || l2.is_nan() || u2.is_nan() {
            return Err(BfError::InvalidInput(
                "Truncation bounds must satisfy lower < upper.".into(),
            ));
        }
        match &self.input {
            RobttDataInput::Summary { .. } => Ok((self.clone(), 0)),
            RobttDataInput::Raw { x1, x2 } => {
                let f1: Vec<f64> = x1.iter().copied().filter(|&v| v >= l1 && v <= u1).collect();
                let f2: Vec<f64> = x2.iter().copied().filter(|&v| v >= l2 && v <= u2).collect();
                let removed = (x1.len() - f1.len()) + (x2.len() - f2.len());
                if f1.is_empty() || f2.is_empty() {
                    return Err(BfError::InsufficientData(
                        "Truncation removed all observations from at least one group.".into(),
                    ));
                }
                Ok((
                    Self {
                        input: RobttDataInput::Raw { x1: f1, x2: f2 },
                        trunc1: Some((l1, u1)),
                        trunc2: Some((l2, u2)),
                    },
                    removed,
                ))
            }
        }
    }
}

/// Complete specification for a single RoBTT component model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobttModelSpec {
    pub name: Option<String>,
    pub likelihood: LikelihoodFamily,
    pub prior_mu: PriorSpec,
    pub prior_sigma2: PriorSpec,
    pub prior_delta: PriorSpec,
    pub prior_rho: PriorSpec,
    /// Degrees-of-freedom prior for `StudentT`:
    /// - Continuous prior is placed on `nu_p = nu - 2` (so `nu = nu_p + 2 > 2`), matching `t.stan`.
    /// - `Point { location }` fixes `nu = location` directly (`location > 2`), matching `t.stan`'s `fixed_nu`.
    /// - `None` for non-StudentT families.
    pub prior_nu: Option<PriorSpec>,
    pub prior_weight: f64,
    /// Whether this model belongs to the null hypothesis for Effect (`delta`).
    pub is_delta_null: bool,
    /// Whether this model belongs to the null hypothesis for Heterogeneity (`rho`).
    pub is_rho_null: bool,
    /// Whether this model belongs to the null hypothesis for Outliers (`nu`).
    pub is_nu_null: bool,
}

impl RobttModelSpec {
    /// Standard default RoBTT component model builder.
    pub fn new(
        likelihood: LikelihoodFamily,
        prior_mu: PriorSpec,
        prior_sigma2: PriorSpec,
        prior_delta: PriorSpec,
        prior_rho: PriorSpec,
        prior_nu: Option<PriorSpec>,
        prior_weight: f64,
    ) -> Self {
        let is_delta_null = prior_delta.is_point();
        let is_rho_null = prior_rho.is_point();
        let is_nu_null = likelihood != LikelihoodFamily::StudentT || prior_nu.is_none();
        Self {
            name: None,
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
        }
    }
}

/// Constrained model and group-level parameters reconstructed from unconstrained `u`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ConstrainedParams {
    pub mu: f64,
    pub sigma2: f64,
    pub delta: f64,
    pub rho: f64,
    pub nu_p: f64,
    pub nu: f64,
    pub mu1: f64,
    pub mu2: f64,
    pub sigma1: f64,
    pub sigma2_grp: f64,
    pub pooled_sigma: f64,
}

/// Precomputed group sufficient statistics enabling exact $O(1)$ likelihood evaluations
/// for Normal, Lognormal, Gamma, and Beta models.
#[derive(Debug, Clone)]
struct GroupStats {
    n: usize,
    n_f: f64,
    mean: f64,
    ss: f64, // sum (x_j - mean)^2 = (n - 1) * sd^2
    sum_x: f64,
    sum_ln_x: f64,
    mean_ln_x: f64,
    ss_ln_x: f64,
    sum_ln_1mx: f64,
    raw: Vec<f64>,
}

impl GroupStats {
    fn from_raw(xs: &[f64], family: LikelihoodFamily) -> Result<Self> {
        let n = xs.len();
        if n == 0 {
            return Err(BfError::InsufficientData(
                "Each group must contain at least one observation.".into(),
            ));
        }
        for &v in xs {
            if !v.is_finite() {
                return Err(BfError::InvalidInput(
                    "Observations must be finite real numbers.".into(),
                ));
            }
            match family {
                LikelihoodFamily::Lognormal | LikelihoodFamily::Gamma => {
                    if v <= 0.0 {
                        return Err(BfError::InvalidInput(format!(
                            "{} likelihood requires strictly positive observations (got {v}).",
                            family.as_str()
                        )));
                    }
                }
                LikelihoodFamily::Beta => {
                    if !(v > 0.0 && v < 1.0) {
                        return Err(BfError::InvalidInput(format!(
                            "Beta likelihood requires observations strictly in (0, 1) (got {v})."
                        )));
                    }
                }
                LikelihoodFamily::Normal | LikelihoodFamily::StudentT => {}
            }
        }
        let n_f = n as f64;
        let sum_x: f64 = xs.iter().sum();
        let mean = sum_x / n_f;
        let ss: f64 = xs.iter().map(|&v| (v - mean) * (v - mean)).sum();

        let (sum_ln_x, mean_ln_x, ss_ln_x) = match family {
            LikelihoodFamily::Lognormal | LikelihoodFamily::Gamma | LikelihoodFamily::Beta => {
                let lxs: Vec<f64> = xs.iter().map(|&v| v.ln()).collect();
                let sl: f64 = lxs.iter().sum();
                let ml = sl / n_f;
                let ssl: f64 = lxs.iter().map(|&v| (v - ml) * (v - ml)).sum();
                (sl, ml, ssl)
            }
            _ => (0.0, 0.0, 0.0),
        };
        let sum_ln_1mx = if family == LikelihoodFamily::Beta {
            xs.iter().map(|&v| (-v).ln_1p()).sum()
        } else {
            0.0
        };

        Ok(Self {
            n,
            n_f,
            mean,
            ss,
            sum_x,
            sum_ln_x,
            mean_ln_x,
            ss_ln_x,
            sum_ln_1mx,
            raw: if family == LikelihoodFamily::StudentT {
                xs.to_vec()
            } else {
                Vec::new()
            },
        })
    }

    fn from_summary(mean: f64, sd: f64, n: usize) -> Result<Self> {
        if n == 0 {
            return Err(BfError::InsufficientData("Sample size must be >= 1.".into()));
        }
        if !mean.is_finite() || !sd.is_finite() || sd <= 0.0 {
            return Err(BfError::InvalidInput(
                "Summary statistics require finite mean and strictly positive sd.".into(),
            ));
        }
        let n_f = n as f64;
        let ss = ((n - 1) as f64) * sd * sd;
        Ok(Self {
            n,
            n_f,
            mean,
            ss,
            sum_x: mean * n_f,
            sum_ln_x: 0.0,
            mean_ln_x: 0.0,
            ss_ln_x: 0.0,
            sum_ln_1mx: 0.0,
            raw: Vec::new(),
        })
    }
}

/// Compiled RoBTT model evaluator with precomputed sufficient stats, bounds, and prior
/// truncation constants. Thread-safe (`Sync + Send`) for parallel chain/bridge evaluation.
#[derive(Debug, Clone)]
pub struct CompiledRobttModel {
    pub family: LikelihoodFamily,
    g1: GroupStats,
    g2: GroupStats,
    trunc1: Option<(f64, f64)>,
    trunc2: Option<(f64, f64)>,

    // Active unconstrained parameter indices (mu=0, sigma2=1, optional delta, rho, nu_p)
    pub dim: usize,
    pub idx_delta: Option<usize>,
    pub idx_rho: Option<usize>,
    pub idx_nu_p: Option<usize>,

    // Bounds of active unconstrained parameters
    pub bounds_mu: ParamBounds,
    pub bounds_sigma2: ParamBounds,
    pub bounds_delta: ParamBounds,
    pub bounds_rho: ParamBounds,
    pub bounds_nu_p: ParamBounds,

    // Priors and precomputed log-truncation normalizing constants
    pub prior_mu: PriorSpec,
    pub prior_sigma2: PriorSpec,
    pub prior_delta: PriorSpec,
    pub prior_rho: PriorSpec,
    pub prior_nu: Option<PriorSpec>,
    log_z_mu: f64,
    log_z_sigma2: f64,
    log_z_delta: f64,
    log_z_rho: f64,
    log_z_nu: f64,

    // Fixed parameter values when point prior is used
    fixed_delta: f64,
    fixed_rho: f64,
    fixed_nu: f64,
}

impl CompiledRobttModel {
    /// Validate data + model spec and compile an evaluator.
    pub fn compile(data: &RobttData, spec: &RobttModelSpec) -> Result<Self> {
        let family = spec.likelihood;
        if data.is_summary() && family != LikelihoodFamily::Normal {
            return Err(BfError::InvalidInput(format!(
                "Summary statistics are only supported for the Normal likelihood (got {}).",
                family.as_str()
            )));
        }
        if data.is_truncated()
            && !matches!(family, LikelihoodFamily::Normal | LikelihoodFamily::StudentT)
        {
            return Err(BfError::InvalidInput(format!(
                "Data truncation is only supported for Normal and Student-t likelihoods (got {}).",
                family.as_str()
            )));
        }
        if !spec.prior_weight.is_finite() || spec.prior_weight < 0.0 {
            return Err(BfError::InvalidInput(
                "Model prior_weight must be finite and non-negative.".into(),
            ));
        }

        // Validate truncation bounds if present
        let (trunc1, trunc2) = match (data.trunc1, data.trunc2) {
            (None, None) => (None, None),
            (Some((l1, u1)), Some((l2, u2))) => {
                if l1.is_nan() || u1.is_nan() || l2.is_nan() || u2.is_nan() || l1 >= u1 || l2 >= u2 {
                    return Err(BfError::InvalidInput(
                        "Truncation bounds must satisfy lower < upper.".into(),
                    ));
                }
                (Some((l1, u1)), Some((l2, u2)))
            }
            _ => {
                return Err(BfError::InvalidInput(
                    "Both trunc1 and trunc2 must be specified when truncating.".into(),
                ))
            }
        };

        let (g1, g2) = match &data.input {
            RobttDataInput::Raw { x1, x2 } => {
                if let (Some((l1, u1)), Some((l2, u2))) = (trunc1, trunc2) {
                    if x1.iter().any(|&v| v < l1 || v > u1) || x2.iter().any(|&v| v < l2 || v > u2) {
                        return Err(BfError::InvalidInput(
                            "Raw observations must lie inside [trunc_lb, trunc_ub] (call filter_truncated first)."
                                .into(),
                        ));
                    }
                }
                (GroupStats::from_raw(x1, family)?, GroupStats::from_raw(x2, family)?)
            }
            RobttDataInput::Summary {
                mean1,
                mean2,
                sd1,
                sd2,
                n1,
                n2,
            } => (
                GroupStats::from_summary(*mean1, *sd1, *n1)?,
                GroupStats::from_summary(*mean2, *sd2, *n2)?,
            ),
        };

        // Validate priors
        spec.prior_mu.validate()?;
        spec.prior_sigma2.validate()?;
        spec.prior_delta.validate()?;
        spec.prior_rho.validate()?;
        if spec.prior_mu.is_point() || spec.prior_sigma2.is_point() {
            return Err(BfError::InvalidInput(
                "mu and sigma2 must have continuous or Jeffreys priors.".into(),
            ));
        }

        // Family-specific natural bounds on mu and sigma2 (matching *.stan parameters blocks)
        let family_mu_bounds = match family {
            LikelihoodFamily::Normal | LikelihoodFamily::StudentT => ParamBounds::Unbounded,
            LikelihoodFamily::Lognormal | LikelihoodFamily::Gamma => ParamBounds::Lower(0.0),
            LikelihoodFamily::Beta => ParamBounds::Interval(0.0, 1.0),
        };
        let bounds_mu = spec.prior_mu.effective_bounds()?.intersect(family_mu_bounds)?;
        let bounds_sigma2 = spec
            .prior_sigma2
            .effective_bounds()?
            .intersect(ParamBounds::Lower(0.0))?;

        let mut next_idx = 2usize;

        let (idx_delta, bounds_delta, fixed_delta) = if let Some(val) = spec.prior_delta.point_value() {
            (None, ParamBounds::Unbounded, val)
        } else {
            let idx = next_idx;
            next_idx += 1;
            (Some(idx), spec.prior_delta.effective_bounds()?, 0.0)
        };

        let (idx_rho, bounds_rho, fixed_rho) = if let Some(val) = spec.prior_rho.point_value() {
            if !(val > 0.0 && val < 1.0) {
                return Err(BfError::InvalidInput(format!(
                    "Fixed rho must lie strictly in (0, 1), got {val}."
                )));
            }
            (None, ParamBounds::Interval(0.0, 1.0), val)
        } else {
            let idx = next_idx;
            next_idx += 1;
            let b = spec
                .prior_rho
                .effective_bounds()?
                .intersect(ParamBounds::Interval(0.0, 1.0))?;
            (Some(idx), b, 0.5)
        };

        let (idx_nu_p, bounds_nu_p, fixed_nu, log_z_nu) = if family == LikelihoodFamily::StudentT {
            let p_nu = spec.prior_nu.as_ref().ok_or_else(|| {
                BfError::InvalidInput("StudentT likelihood requires prior_nu.".into())
            })?;
            p_nu.validate()?;
            if let Some(val) = p_nu.point_value() {
                if val <= 2.0 {
                    return Err(BfError::InvalidInput(format!(
                        "Fixed Student-t degrees of freedom nu must be > 2.0 (got {val})."
                    )));
                }
                (None, ParamBounds::Lower(0.0), val, 0.0)
            } else {
                let idx = next_idx;
                next_idx += 1;
                // nu_p = nu - 2 > 0
                let b = p_nu.effective_bounds()?.intersect(ParamBounds::Lower(0.0))?;
                (Some(idx), b, f64::INFINITY, p_nu.log_trunc_norm()?)
            }
        } else {
            (None, ParamBounds::Lower(0.0), f64::INFINITY, 0.0)
        };

        let log_z_mu = spec.prior_mu.log_trunc_norm()?;
        let log_z_sigma2 = spec.prior_sigma2.log_trunc_norm()?;
        let log_z_delta = spec.prior_delta.log_trunc_norm()?;
        let log_z_rho = spec.prior_rho.log_trunc_norm()?;

        Ok(Self {
            family,
            g1,
            g2,
            trunc1,
            trunc2,
            dim: next_idx,
            idx_delta,
            idx_rho,
            idx_nu_p,
            bounds_mu,
            bounds_sigma2,
            bounds_delta,
            bounds_rho,
            bounds_nu_p,
            prior_mu: spec.prior_mu.clone(),
            prior_sigma2: spec.prior_sigma2.clone(),
            prior_delta: spec.prior_delta.clone(),
            prior_rho: spec.prior_rho.clone(),
            prior_nu: spec.prior_nu.clone(),
            log_z_mu,
            log_z_sigma2,
            log_z_delta,
            log_z_rho,
            log_z_nu,
            fixed_delta,
            fixed_rho,
            fixed_nu,
        })
    }

    /// Names of active unconstrained parameters in canonical order.
    pub fn param_names(&self) -> Vec<&'static str> {
        let mut names = Vec::with_capacity(self.dim);
        names.push("mu");
        names.push("sigma2");
        if self.idx_delta.is_some() {
            names.push("delta");
        }
        if self.idx_rho.is_some() {
            names.push("rho");
        }
        if self.idx_nu_p.is_some() {
            names.push("nu_p");
        }
        names
    }

    /// Empirical initial point in unconstrained coordinates guaranteed to sit inside
    /// the strict valid domain of the likelihood and parameter bounds.
    pub fn empirical_init_unconstrained(&self) -> Result<Vec<f64>> {
        let s1_sq = if self.g1.n > 1 && self.g1.ss > 0.0 {
            self.g1.ss / ((self.g1.n - 1) as f64)
        } else {
            1.0
        };
        let s2_sq = if self.g2.n > 1 && self.g2.ss > 0.0 {
            self.g2.ss / ((self.g2.n - 1) as f64)
        } else {
            1.0
        };
        let mut mu_est = 0.5 * (self.g1.mean + self.g2.mean);
        // Harmonic mean of variances: sigma^2 = 2 / (1/s1^2 + 1/s2^2)
        let mut sigma2_est = (2.0 * s1_sq * s2_sq / (s1_sq + s2_sq)).max(1e-4);
        let rho_est = (s2_sq / (s1_sq + s2_sq)).clamp(0.1, 0.9);
        let sp_est = ((self.g1.n_f * s1_sq + self.g2.n_f * s2_sq) / (self.g1.n_f + self.g2.n_f))
            .sqrt()
            .max(1e-3);
        let mut delta_est = ((self.g2.mean - self.g1.mean) / sp_est).clamp(-3.0, 3.0);

        if self.family == LikelihoodFamily::Beta {
            mu_est = mu_est.clamp(0.1, 0.9);
            let max_var = 0.35 * mu_est * (1.0 - mu_est);
            sigma2_est = sigma2_est.min(max_var).max(1e-4);
            delta_est = delta_est.clamp(-0.5, 0.5);
        } else if matches!(
            self.family,
            LikelihoodFamily::Lognormal | LikelihoodFamily::Gamma
        ) {
            mu_est = mu_est.max(1e-3);
            // Keep mu1 = mu - 0.5*delta*sp > 0 and mu2 = mu + 0.5*delta*sp > 0
            let max_abs_d = (0.8 * mu_est / sp_est).min(2.0);
            delta_est = delta_est.clamp(-max_abs_d, max_abs_d);
        }

        let mu0 = self.bounds_mu.clamp_interior(mu_est);
        let sigma20 = self.bounds_sigma2.clamp_interior(sigma2_est);

        let mut u = vec![0.0; self.dim];
        u[0] = self.bounds_mu.unconstrain(mu0)?;
        u[1] = self.bounds_sigma2.unconstrain(sigma20)?;
        if let Some(i) = self.idx_delta {
            let d0 = self.bounds_delta.clamp_interior(delta_est);
            u[i] = self.bounds_delta.unconstrain(d0)?;
        }
        if let Some(i) = self.idx_rho {
            let r0 = self.bounds_rho.clamp_interior(rho_est);
            u[i] = self.bounds_rho.unconstrain(r0)?;
        }
        if let Some(i) = self.idx_nu_p {
            let nu_p0 = self.bounds_nu_p.clamp_interior(3.0);
            u[i] = self.bounds_nu_p.unconstrain(nu_p0)?;
        }

        // Verify the empirical init evaluates cleanly; if not, shrink delta toward 0 and retry
        if self.eval_logp_only(&u).is_finite() {
            return Ok(u);
        }
        if let Some(i) = self.idx_delta {
            let d_fb = self.prior_delta.fallback_center();
            u[i] = self.bounds_delta.unconstrain(self.bounds_delta.clamp_interior(d_fb))?;
        }
        if let Some(i) = self.idx_rho {
            u[i] = self.bounds_rho.unconstrain(self.bounds_rho.clamp_interior(0.5))?;
        }
        if self.family == LikelihoodFamily::Beta {
            u[0] = self.bounds_mu.unconstrain(self.bounds_mu.clamp_interior(0.5))?;
            u[1] = self
                .bounds_sigma2
                .unconstrain(self.bounds_sigma2.clamp_interior(1.0 / 24.0))?;
        }
        if self.eval_logp_only(&u).is_finite() {
            return Ok(u);
        }
        // Final fallback: prior centers
        u[0] = self.bounds_mu.unconstrain(self.prior_mu.fallback_center())?;
        u[1] = self
            .bounds_sigma2
            .unconstrain(self.prior_sigma2.fallback_center())?;
        Ok(u)
    }

    /// Reconstruct constrained & group-level parameters from unconstrained vector `u`.
    // @method: robtt-group-params
    pub fn constrain_params(&self, u: &[f64]) -> Option<(ConstrainedParams, f64)> {
        if u.len() != self.dim {
            return None;
        }
        let (mu, lj_mu) = self.bounds_mu.constrain(u[0])?;
        let (sigma2, lj_s2) = self.bounds_sigma2.constrain(u[1])?;
        let mut log_jac = lj_mu + lj_s2;

        let delta = if let Some(i) = self.idx_delta {
            let (v, lj) = self.bounds_delta.constrain(u[i])?;
            log_jac += lj;
            v
        } else {
            self.fixed_delta
        };

        let rho = if let Some(i) = self.idx_rho {
            let (v, lj) = self.bounds_rho.constrain(u[i])?;
            log_jac += lj;
            v
        } else {
            self.fixed_rho
        };

        let (nu_p, nu) = if let Some(i) = self.idx_nu_p {
            let (v, lj) = self.bounds_nu_p.constrain(u[i])?;
            log_jac += lj;
            (v, v + 2.0)
        } else if self.family == LikelihoodFamily::StudentT {
            (self.fixed_nu - 2.0, self.fixed_nu)
        } else {
            (f64::INFINITY, f64::INFINITY)
        };

        if !(rho > 0.0 && rho < 1.0) || !(sigma2 > 0.0) {
            return None;
        }
        let sigma1_sq = sigma2 / (2.0 * rho);
        let sigma2_sq = sigma2 / (2.0 * (1.0 - rho));
        let sigma1 = sigma1_sq.sqrt();
        let sigma2_grp = sigma2_sq.sqrt();
        let n1 = self.g1.n_f;
        let n2 = self.g2.n_f;
        let pooled_sigma = ((sigma1_sq * n1 + sigma2_sq * n2) / (n1 + n2)).sqrt();
        let mu1 = mu - 0.5 * delta * pooled_sigma;
        let mu2 = mu + 0.5 * delta * pooled_sigma;

        Some((
            ConstrainedParams {
                mu,
                sigma2,
                delta,
                rho,
                nu_p,
                nu,
                mu1,
                mu2,
                sigma1,
                sigma2_grp,
                pooled_sigma,
            },
            log_jac,
        ))
    }

    /// Evaluate exact unconstrained log-posterior `log p(y | T(u)) + log p(T(u)) + log |det J_T(u)|`
    /// without computing gradients (fast path for bridge sampling).
    // @method: robtt-likelihood
    pub fn eval_logp_only(&self, u: &[f64]) -> f64 {
        let Some((p, log_jac)) = self.constrain_params(u) else {
            return f64::NEG_INFINITY;
        };

        let mut lp = log_jac;
        lp += self.prior_mu.logpdf_with_norm(p.mu, self.log_z_mu);
        lp += self.prior_sigma2.logpdf_with_norm(p.sigma2, self.log_z_sigma2);
        if self.idx_delta.is_some() {
            lp += self.prior_delta.logpdf_with_norm(p.delta, self.log_z_delta);
        }
        if self.idx_rho.is_some() {
            lp += self.prior_rho.logpdf_with_norm(p.rho, self.log_z_rho);
        }
        if self.idx_nu_p.is_some() {
            if let Some(ref pnu) = self.prior_nu {
                lp += pnu.logpdf_with_norm(p.nu_p, self.log_z_nu);
            }
        }
        if !lp.is_finite() {
            return f64::NEG_INFINITY;
        }

        let ll = match self.family {
            LikelihoodFamily::Normal => {
                let mut acc = Self::normal_group_ll(&self.g1, p.mu1, p.sigma1)
                    + Self::normal_group_ll(&self.g2, p.mu2, p.sigma2_grp);
                if let (Some((l1, u1)), Some((l2, u2))) = (self.trunc1, self.trunc2) {
                    let z1_lo = if l1.is_finite() { (l1 - p.mu1) / p.sigma1 } else { f64::NEG_INFINITY };
                    let z1_hi = if u1.is_finite() { (u1 - p.mu1) / p.sigma1 } else { f64::INFINITY };
                    let z2_lo = if l2.is_finite() { (l2 - p.mu2) / p.sigma2_grp } else { f64::NEG_INFINITY };
                    let z2_hi = if u2.is_finite() { (u2 - p.mu2) / p.sigma2_grp } else { f64::INFINITY };
                    let lt1 = log_std_normal_interval(z1_lo, z1_hi);
                    let lt2 = log_std_normal_interval(z2_lo, z2_hi);
                    if !lt1.is_finite() || !lt2.is_finite() {
                        return f64::NEG_INFINITY;
                    }
                    acc -= self.g1.n_f * lt1 + self.g2.n_f * lt2;
                }
                acc
            }
            LikelihoodFamily::StudentT => {
                if !(p.nu > 2.0) {
                    return f64::NEG_INFINITY;
                }
                let factor = ((p.nu - 2.0) / p.nu).sqrt();
                let sc1 = p.sigma1 * factor;
                let sc2 = p.sigma2_grp * factor;
                if !(sc1 > 0.0 && sc2 > 0.0) {
                    return f64::NEG_INFINITY;
                }
                let mut acc = Self::student_t_group_ll(&self.g1.raw, p.nu, p.mu1, sc1)
                    + Self::student_t_group_ll(&self.g2.raw, p.nu, p.mu2, sc2);
                if let (Some((l1, u1)), Some((l2, u2))) = (self.trunc1, self.trunc2) {
                    // Exact normalized truncated Student-t uses `scale_i` matching the PDF!
                    let z1_lo = if l1.is_finite() { (l1 - p.mu1) / sc1 } else { f64::NEG_INFINITY };
                    let z1_hi = if u1.is_finite() { (u1 - p.mu1) / sc1 } else { f64::INFINITY };
                    let z2_lo = if l2.is_finite() { (l2 - p.mu2) / sc2 } else { f64::NEG_INFINITY };
                    let z2_hi = if u2.is_finite() { (u2 - p.mu2) / sc2 } else { f64::INFINITY };
                    let lt1 = log_student_t_interval(z1_lo, z1_hi, p.nu);
                    let lt2 = log_student_t_interval(z2_lo, z2_hi, p.nu);
                    if !lt1.is_finite() || !lt2.is_finite() {
                        return f64::NEG_INFINITY;
                    }
                    acc -= self.g1.n_f * lt1 + self.g2.n_f * lt2;
                }
                acc
            }
            LikelihoodFamily::Lognormal => {
                if !(p.mu1 > 0.0 && p.mu2 > 0.0) {
                    return f64::NEG_INFINITY;
                }
                Self::lognormal_group_ll(&self.g1, p.mu1, p.sigma1)
                    + Self::lognormal_group_ll(&self.g2, p.mu2, p.sigma2_grp)
            }
            LikelihoodFamily::Gamma => {
                if !(p.mu1 > 0.0 && p.mu2 > 0.0) {
                    return f64::NEG_INFINITY;
                }
                Self::gamma_group_ll(&self.g1, p.mu1, p.sigma1)
                    + Self::gamma_group_ll(&self.g2, p.mu2, p.sigma2_grp)
            }
            LikelihoodFamily::Beta => {
                Self::beta_group_ll(&self.g1, p.mu1, p.sigma1)
                    + Self::beta_group_ll(&self.g2, p.mu2, p.sigma2_grp)
            }
        };

        let total = lp + ll;
        if total.is_finite() {
            total
        } else {
            f64::NEG_INFINITY
        }
    }

    #[inline]
    fn normal_group_ll(g: &GroupStats, mu: f64, sigma: f64) -> f64 {
        let s2 = sigma * sigma;
        let diff = g.mean - mu;
        -g.n_f * (LN_SQRT_2PI + sigma.ln()) - 0.5 * (g.ss + g.n_f * diff * diff) / s2
    }

    #[inline]
    fn student_t_group_ll(xs: &[f64], nu: f64, mu: f64, scale: f64) -> f64 {
        let n_f = xs.len() as f64;
        let v = 0.5 * nu;
        let log_norm = if v >= 10.0 {
            -LN_SQRT_2PI
                + v * crate::math::special::log1p_minus_x(0.5 / v)
                + crate::math::special::stirling_corr(v + 0.5)
                - crate::math::special::stirling_corr(v)
        } else {
            lgamma(v + 0.5) - lgamma(v) - 0.5 * (std::f64::consts::PI * nu).ln()
        };
        let inv_sc = 1.0 / scale;
        let inv_nu = 1.0 / nu;
        let half_nup1 = 0.5 * (nu + 1.0);
        let mut sum_kern = 0.0;
        for &x in xs {
            let z = (x - mu) * inv_sc;
            sum_kern += (z * z * inv_nu).ln_1p();
        }
        n_f * (log_norm - scale.ln()) - half_nup1 * sum_kern
    }

    #[inline]
    fn lognormal_group_ll(g: &GroupStats, mu: f64, sigma: f64) -> f64 {
        let r = sigma / mu;
        let v = (r * r).ln_1p();
        if !(v > 0.0 && v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let mu_log = mu.ln() - 0.5 * v;
        let diff = g.mean_ln_x - mu_log;
        -g.sum_ln_x - g.n_f * (LN_SQRT_2PI + 0.5 * v.ln()) - 0.5 * (g.ss_ln_x + g.n_f * diff * diff) / v
    }

    #[inline]
    fn gamma_group_ll(g: &GroupStats, mu: f64, sigma: f64) -> f64 {
        let s2 = sigma * sigma;
        let alpha = (mu * mu) / s2;
        let beta = mu / s2;
        if !(alpha > 0.0 && beta > 0.0 && alpha.is_finite() && beta.is_finite()) {
            return f64::NEG_INFINITY;
        }
        g.n_f * (alpha * beta.ln() - lgamma(alpha)) + (alpha - 1.0) * g.sum_ln_x - beta * g.sum_x
    }

    #[inline]
    fn beta_group_ll(g: &GroupStats, mu: f64, sigma: f64) -> f64 {
        if !(mu > 0.0 && mu < 1.0) {
            return f64::NEG_INFINITY;
        }
        let s2 = sigma * sigma;
        let kappa = mu * (1.0 - mu) / s2 - 1.0;
        if !(kappa > 0.0 && kappa.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let alpha = mu * kappa;
        let beta = (1.0 - mu) * kappa;
        if !(alpha > 0.0 && beta > 0.0) {
            return f64::NEG_INFINITY;
        }
        -g.n_f * ln_beta_exact(alpha, beta)
            + (alpha - 1.0) * g.sum_ln_x
            + (beta - 1.0) * g.sum_ln_1mx
    }

    /// Evaluate exact unconstrained log-posterior and analytic gradient via single-pass `Dual5`.
    // @method: robtt-logp-and-grad
    pub fn eval_logp_and_grad(
        &self,
        u: &[f64],
        grad: &mut [f64],
    ) -> std::result::Result<(f64, ConstrainedParams), RobttEvalError> {
        if u.len() != self.dim || grad.len() != self.dim {
            return Err(RobttEvalError::DomainError);
        }
        for &v in u {
            if !v.is_finite() {
                return Err(RobttEvalError::DomainError);
            }
        }

        // 1. Exact unconstrained bijections with Dual5
        let (mu, lj_mu) = self
            .bounds_mu
            .constrain_dual(Dual5::var(u[0], 0))
            .ok_or(RobttEvalError::DomainError)?;
        let (sigma2, lj_s2) = self
            .bounds_sigma2
            .constrain_dual(Dual5::var(u[1], 1))
            .ok_or(RobttEvalError::DomainError)?;

        let mut total = lj_mu + lj_s2;

        let delta = if let Some(i) = self.idx_delta {
            let (v, lj) = self
                .bounds_delta
                .constrain_dual(Dual5::var(u[i], i))
                .ok_or(RobttEvalError::DomainError)?;
            total += lj;
            v
        } else {
            Dual5::constant(self.fixed_delta)
        };

        let rho = if let Some(i) = self.idx_rho {
            let (v, lj) = self
                .bounds_rho
                .constrain_dual(Dual5::var(u[i], i))
                .ok_or(RobttEvalError::DomainError)?;
            total += lj;
            v
        } else {
            Dual5::constant(self.fixed_rho)
        };

        let (nu_p, nu) = if let Some(i) = self.idx_nu_p {
            let (v, lj) = self
                .bounds_nu_p
                .constrain_dual(Dual5::var(u[i], i))
                .ok_or(RobttEvalError::DomainError)?;
            total += lj;
            (v, v.add_const(2.0))
        } else if self.family == LikelihoodFamily::StudentT {
            (
                Dual5::constant(self.fixed_nu - 2.0),
                Dual5::constant(self.fixed_nu),
            )
        } else {
            (Dual5::constant(f64::INFINITY), Dual5::constant(f64::INFINITY))
        };

        // 2. Priors
        total += self
            .prior_mu
            .logpdf_dual(mu, self.log_z_mu)
            .ok_or(RobttEvalError::DomainError)?;
        total += self
            .prior_sigma2
            .logpdf_dual(sigma2, self.log_z_sigma2)
            .ok_or(RobttEvalError::DomainError)?;
        if self.idx_delta.is_some() {
            total += self
                .prior_delta
                .logpdf_dual(delta, self.log_z_delta)
                .ok_or(RobttEvalError::DomainError)?;
        }
        if self.idx_rho.is_some() {
            total += self
                .prior_rho
                .logpdf_dual(rho, self.log_z_rho)
                .ok_or(RobttEvalError::DomainError)?;
        }
        if self.idx_nu_p.is_some() {
            if let Some(ref pnu) = self.prior_nu {
                total += pnu
                    .logpdf_dual(nu_p, self.log_z_nu)
                    .ok_or(RobttEvalError::DomainError)?;
            }
        }

        // 3. Exact group parameterization (common_functions.stan / normal.stan)
        if !(rho.val > 0.0 && rho.val < 1.0 && sigma2.val > 0.0) {
            return Err(RobttEvalError::DomainError);
        }
        let one = Dual5::constant(1.0);
        let sigma1_sq = sigma2 / rho.scale(2.0);
        let sigma2_sq = sigma2 / (one - rho).scale(2.0);
        let sigma1 = sigma1_sq.sqrt();
        let sigma2_grp = sigma2_sq.sqrt();

        let n1 = self.g1.n_f;
        let n2 = self.g2.n_f;
        let inv_ntot = 1.0 / (n1 + n2);
        let pooled_sigma = (sigma1_sq.scale(n1 * inv_ntot) + sigma2_sq.scale(n2 * inv_ntot)).sqrt();
        let half_diff = (delta * pooled_sigma).scale(0.5);
        let mu1 = mu - half_diff;
        let mu2 = mu + half_diff;

        // 4. Exact likelihood + truncation adjustment
        match self.family {
            LikelihoodFamily::Normal => {
                total += Self::normal_group_ll_dual(&self.g1, mu1, sigma1, sigma1_sq);
                total += Self::normal_group_ll_dual(&self.g2, mu2, sigma2_grp, sigma2_sq);
                if let (Some((l1, u1)), Some((l2, u2))) = (self.trunc1, self.trunc2) {
                    let lt1 = Self::normal_trunc_log_prob_dual(l1, u1, mu1, sigma1)?;
                    let lt2 = Self::normal_trunc_log_prob_dual(l2, u2, mu2, sigma2_grp)?;
                    total -= lt1.scale(n1) + lt2.scale(n2);
                }
            }
            LikelihoodFamily::StudentT => {
                if !(nu.val > 2.0) {
                    return Err(RobttEvalError::DomainError);
                }
                let factor = (nu.add_const(-2.0) / nu).sqrt();
                let sc1 = sigma1 * factor;
                let sc2 = sigma2_grp * factor;
                if !(sc1.val > 0.0 && sc2.val > 0.0) {
                    return Err(RobttEvalError::DomainError);
                }
                total += Self::student_t_group_ll_dual(&self.g1.raw, nu, mu1, sc1);
                total += Self::student_t_group_ll_dual(&self.g2.raw, nu, mu2, sc2);
                if let (Some((l1, u1)), Some((l2, u2))) = (self.trunc1, self.trunc2) {
                    let lt1 = Self::student_t_trunc_log_prob_dual(l1, u1, nu, mu1, sc1)?;
                    let lt2 = Self::student_t_trunc_log_prob_dual(l2, u2, nu, mu2, sc2)?;
                    total -= lt1.scale(n1) + lt2.scale(n2);
                }
            }
            LikelihoodFamily::Lognormal => {
                if !(mu1.val > 0.0 && mu2.val > 0.0) {
                    return Err(RobttEvalError::DomainError);
                }
                total += Self::lognormal_group_ll_dual(&self.g1, mu1, sigma1_sq)?;
                total += Self::lognormal_group_ll_dual(&self.g2, mu2, sigma2_sq)?;
            }
            LikelihoodFamily::Gamma => {
                if !(mu1.val > 0.0 && mu2.val > 0.0) {
                    return Err(RobttEvalError::DomainError);
                }
                total += Self::gamma_group_ll_dual(&self.g1, mu1, sigma1_sq)?;
                total += Self::gamma_group_ll_dual(&self.g2, mu2, sigma2_sq)?;
            }
            LikelihoodFamily::Beta => {
                total += Self::beta_group_ll_dual(&self.g1, mu1, sigma1_sq)?;
                total += Self::beta_group_ll_dual(&self.g2, mu2, sigma2_sq)?;
            }
        }

        if !total.is_finite_all(self.dim) {
            return Err(RobttEvalError::DomainError);
        }

        grad.copy_from_slice(&total.d[..self.dim]);
        Ok((
            total.val,
            ConstrainedParams {
                mu: mu.val,
                sigma2: sigma2.val,
                delta: delta.val,
                rho: rho.val,
                nu_p: nu_p.val,
                nu: nu.val,
                mu1: mu1.val,
                mu2: mu2.val,
                sigma1: sigma1.val,
                sigma2_grp: sigma2_grp.val,
                pooled_sigma: pooled_sigma.val,
            },
        ))
    }

    #[inline]
    fn normal_group_ll_dual(g: &GroupStats, mu: Dual5, sigma: Dual5, sigma_sq: Dual5) -> Dual5 {
        let diff = Dual5::constant(g.mean) - mu;
        let q = diff.sq().scale(g.n_f).add_const(g.ss);
        sigma.ln().add_const(LN_SQRT_2PI).scale(-g.n_f) - (q / sigma_sq).scale(0.5)
    }

    #[inline]
    fn normal_trunc_log_prob_dual(
        lo: f64,
        hi: f64,
        mu: Dual5,
        sigma: Dual5,
    ) -> std::result::Result<Dual5, RobttEvalError> {
        let inv_s = sigma.recip();
        let (z_lo_val, dz_lo) = if lo.is_finite() {
            let z = (Dual5::constant(lo) - mu) * inv_s;
            (z.val, z.d)
        } else {
            (f64::NEG_INFINITY, [0.0; MAX_DIM])
        };
        let (z_hi_val, dz_hi) = if hi.is_finite() {
            let z = (Dual5::constant(hi) - mu) * inv_s;
            (z.val, z.d)
        } else {
            (f64::INFINITY, [0.0; MAX_DIM])
        };
        let l = log_std_normal_interval(z_lo_val, z_hi_val);
        if !l.is_finite() {
            return Err(RobttEvalError::DomainError);
        }
        let w_hi = if z_hi_val.is_finite() {
            (log_std_normal_pdf(z_hi_val) - l).exp()
        } else {
            0.0
        };
        let w_lo = if z_lo_val.is_finite() {
            (log_std_normal_pdf(z_lo_val) - l).exp()
        } else {
            0.0
        };
        let mut d = [0.0; MAX_DIM];
        for k in 0..MAX_DIM {
            d[k] = w_hi * dz_hi[k] - w_lo * dz_lo[k];
        }
        Ok(Dual5 { val: l, d })
    }

    fn student_t_group_ll_dual(xs: &[f64], nu: Dual5, mu: Dual5, scale: Dual5) -> Dual5 {
        let n_f = xs.len() as f64;
        let log_norm = Dual5::student_t_log_norm(nu);
        let inv_sc = scale.recip();
        let inv_nu = nu.recip();
        let half_nup1 = nu.add_const(1.0).scale(0.5);

        let mut sum_ln1p = Dual5::constant(0.0);
        for &x in xs {
            let z = (Dual5::constant(x) - mu) * inv_sc;
            let q = z.sq() * inv_nu;
            sum_ln1p += q.ln_1p();
        }
        (log_norm - scale.ln()).scale(n_f) - half_nup1 * sum_ln1p
    }

    fn student_t_trunc_log_prob_dual(
        lo: f64,
        hi: f64,
        nu: Dual5,
        mu: Dual5,
        scale: Dual5,
    ) -> std::result::Result<Dual5, RobttEvalError> {
        let inv_sc = scale.recip();
        let (z_lo_val, dz_lo) = if lo.is_finite() {
            let z = (Dual5::constant(lo) - mu) * inv_sc;
            (z.val, z.d)
        } else {
            (f64::NEG_INFINITY, [0.0; MAX_DIM])
        };
        let (z_hi_val, dz_hi) = if hi.is_finite() {
            let z = (Dual5::constant(hi) - mu) * inv_sc;
            (z.val, z.d)
        } else {
            (f64::INFINITY, [0.0; MAX_DIM])
        };
        let (l, dl_dz_lo, dl_dz_hi, dl_dnu) =
            log_student_t_interval_and_deriv(z_lo_val, z_hi_val, nu.val);
        if !l.is_finite() || !dl_dz_lo.is_finite() || !dl_dz_hi.is_finite() || !dl_dnu.is_finite() {
            return Err(RobttEvalError::DomainError);
        }
        let mut d = [0.0; MAX_DIM];
        for k in 0..MAX_DIM {
            d[k] = dl_dz_lo * dz_lo[k] + dl_dz_hi * dz_hi[k] + dl_dnu * nu.d[k];
        }
        Ok(Dual5 { val: l, d })
    }

    #[inline]
    fn lognormal_group_ll_dual(
        g: &GroupStats,
        mu: Dual5,
        sigma_sq: Dual5,
    ) -> std::result::Result<Dual5, RobttEvalError> {
        // v = ln(1 + sigma^2 / mu^2), mu_log = ln(mu) - 0.5 * v
        let v = (sigma_sq / mu.sq()).ln_1p();
        if !(v.val > 0.0 && v.val.is_finite()) {
            return Err(RobttEvalError::DomainError);
        }
        let mu_log = mu.ln() - v.scale(0.5);
        let diff = Dual5::constant(g.mean_ln_x) - mu_log;
        let q = diff.sq().scale(g.n_f).add_const(g.ss_ln_x);
        Ok(v.ln()
            .scale(0.5)
            .add_const(LN_SQRT_2PI)
            .scale(-g.n_f)
            .add_const(-g.sum_ln_x)
            - (q / v).scale(0.5))
    }

    #[inline]
    fn gamma_group_ll_dual(
        g: &GroupStats,
        mu: Dual5,
        sigma_sq: Dual5,
    ) -> std::result::Result<Dual5, RobttEvalError> {
        let alpha = mu.sq() / sigma_sq;
        let beta = mu / sigma_sq;
        if !(alpha.val > 0.0 && beta.val > 0.0 && alpha.val.is_finite() && beta.val.is_finite()) {
            return Err(RobttEvalError::DomainError);
        }
        let term_const = (alpha * beta.ln() - alpha.ln_gamma()).scale(g.n_f);
        let term_data = alpha.add_const(-1.0).scale(g.sum_ln_x) - beta.scale(g.sum_x);
        Ok(term_const + term_data)
    }

    #[inline]
    fn beta_group_ll_dual(
        g: &GroupStats,
        mu: Dual5,
        sigma_sq: Dual5,
    ) -> std::result::Result<Dual5, RobttEvalError> {
        if !(mu.val > 0.0 && mu.val < 1.0) {
            return Err(RobttEvalError::DomainError);
        }
        let one = Dual5::constant(1.0);
        let kappa = (mu * (one - mu) / sigma_sq).add_const(-1.0);
        if !(kappa.val > 0.0 && kappa.val.is_finite()) {
            return Err(RobttEvalError::DomainError);
        }
        let alpha = mu * kappa;
        let beta = (one - mu) * kappa;
        if !(alpha.val > 0.0 && beta.val > 0.0) {
            return Err(RobttEvalError::DomainError);
        }
        let ln_b = alpha.ln_gamma() + beta.ln_gamma() - (alpha + beta).ln_gamma();
        Ok(ln_b.scale(-g.n_f)
            + alpha.add_const(-1.0).scale(g.sum_ln_x)
            + beta.add_const(-1.0).scale(g.sum_ln_1mx))
    }
}
