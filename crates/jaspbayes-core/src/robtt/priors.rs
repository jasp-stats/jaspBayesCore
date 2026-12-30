//! All 11 truncated prior distributions + point/spike matching `FBartos/RoBTT`'s
//! `common_functions.stan::set_prior`, with exact normalizing constants and exact
//! `Dual5` gradients.

use std::f64::consts::PI;

use libm::lgamma;
use serde::{Deserialize, Serialize};

use crate::error::{BfError, Result};
use crate::math::special::{log1mexp, log1p_minus_x, stirling_corr, LN_SQRT_2PI};
use crate::robtt::dual::{
    ln_beta_exact, ln_beta_inc_reg, ln_gamma_inc_reg_p_q, log_cauchy_interval, log_diff_exp,
    log_std_normal_interval, log_student_t_interval, Dual5,
};
use crate::robtt::transforms::ParamBounds;

const LN_PI: f64 = 1.144_729_885_849_400_2;

/// Prior distribution specification matching `common_functions.stan` (types 0..9, 98, 99).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PriorSpec {
    /// Point mass (spike) at `location` (Stan type 0; parameter is fixed, not sampled).
    Point { location: f64 },
    /// Truncated Normal(mean, sd) (Stan type 1).
    Normal {
        mean: f64,
        sd: f64,
        bounds: ParamBounds,
    },
    /// Truncated LogNormal(meanlog, sdlog) on `(0, +inf)` (Stan type 2).
    LogNormal {
        meanlog: f64,
        sdlog: f64,
        bounds: ParamBounds,
    },
    /// Truncated Cauchy(location, scale) (Stan type 3).
    Cauchy {
        location: f64,
        scale: f64,
        bounds: ParamBounds,
    },
    /// Truncated Student-t(df, location, scale) (Stan type 4).
    StudentT {
        df: f64,
        location: f64,
        scale: f64,
        bounds: ParamBounds,
    },
    /// Truncated Gamma(shape, rate) on `(0, +inf)` (Stan type 5).
    Gamma {
        shape: f64,
        rate: f64,
        bounds: ParamBounds,
    },
    /// Truncated Inverse-Gamma(shape, scale) on `(0, +inf)` (Stan type 6).
    InvGamma {
        shape: f64,
        scale: f64,
        bounds: ParamBounds,
    },
    /// Uniform(a, b) on `[a, b]` (Stan type 7).
    Uniform {
        a: f64,
        b: f64,
        bounds: ParamBounds,
    },
    /// Truncated Beta(alpha, beta) on `(0, 1)` (Stan type 8).
    Beta {
        alpha: f64,
        beta: f64,
        bounds: ParamBounds,
    },
    /// Truncated Exponential(rate) on `(0, +inf)` (Stan type 9).
    Exponential { rate: f64, bounds: ParamBounds },
    /// Improper Jeffreys prior for location `mu`: `log p(mu) = 0` (Stan type 98).
    JeffreysMu,
    /// Improper Jeffreys prior for variance `sigma2 > 0`: `log p(sigma2) = -ln(sigma2)` (Stan type 99).
    JeffreysSigma2,
}

impl PriorSpec {
    /// Returns `true` if this prior fixes the parameter to a constant value.
    #[inline]
    pub fn is_point(&self) -> bool {
        matches!(self, Self::Point { .. })
    }

    /// Returns the fixed value if `Point`.
    #[inline]
    pub fn point_value(&self) -> Option<f64> {
        match *self {
            Self::Point { location } => Some(location),
            _ => None,
        }
    }

    /// Effective parameter support bounds (intersection of natural distribution support
    /// and explicit truncation bounds).
    pub fn effective_bounds(&self) -> Result<ParamBounds> {
        match *self {
            Self::Point { .. } => Ok(ParamBounds::Unbounded),
            Self::Normal { bounds, .. }
            | Self::Cauchy { bounds, .. }
            | Self::StudentT { bounds, .. } => Ok(bounds),
            Self::LogNormal { bounds, .. }
            | Self::Gamma { bounds, .. }
            | Self::InvGamma { bounds, .. }
            | Self::Exponential { bounds, .. } => bounds.intersect(ParamBounds::Lower(0.0)),
            Self::Uniform { a, b, bounds } => bounds.intersect(ParamBounds::Interval(a, b)),
            Self::Beta { bounds, .. } => bounds.intersect(ParamBounds::Interval(0.0, 1.0)),
            Self::JeffreysMu => Ok(ParamBounds::Unbounded),
            Self::JeffreysSigma2 => Ok(ParamBounds::Lower(0.0)),
        }
    }

    /// Validate all prior hyperparameters and truncation support.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Point { location } => {
                if !location.is_finite() {
                    return Err(BfError::InvalidInput("Point prior location must be finite.".into()));
                }
            }
            Self::Normal { mean, sd, .. } => {
                if !mean.is_finite() || !sd.is_finite() || sd <= 0.0 {
                    return Err(BfError::InvalidInput("Normal prior requires finite mean and sd > 0.".into()));
                }
            }
            Self::LogNormal { meanlog, sdlog, .. } => {
                if !meanlog.is_finite() || !sdlog.is_finite() || sdlog <= 0.0 {
                    return Err(BfError::InvalidInput("LogNormal prior requires finite meanlog and sdlog > 0.".into()));
                }
            }
            Self::Cauchy { location, scale, .. } => {
                if !location.is_finite() || !scale.is_finite() || scale <= 0.0 {
                    return Err(BfError::InvalidInput("Cauchy prior requires finite location and scale > 0.".into()));
                }
            }
            Self::StudentT { df, location, scale, .. } => {
                if !df.is_finite() || df <= 0.0 || !location.is_finite() || !scale.is_finite() || scale <= 0.0 {
                    return Err(BfError::InvalidInput("StudentT prior requires df > 0, finite location, scale > 0.".into()));
                }
            }
            Self::Gamma { shape, rate, .. } => {
                if !shape.is_finite() || shape <= 0.0 || !rate.is_finite() || rate <= 0.0 {
                    return Err(BfError::InvalidInput("Gamma prior requires shape > 0 and rate > 0.".into()));
                }
            }
            Self::InvGamma { shape, scale, .. } => {
                if !shape.is_finite() || shape <= 0.0 || !scale.is_finite() || scale <= 0.0 {
                    return Err(BfError::InvalidInput("InvGamma prior requires shape > 0 and scale > 0.".into()));
                }
            }
            Self::Uniform { a, b, .. } => {
                if !a.is_finite() || !b.is_finite() || a >= b {
                    return Err(BfError::InvalidInput("Uniform prior requires finite a < b.".into()));
                }
            }
            Self::Beta { alpha, beta, .. } => {
                if !alpha.is_finite() || alpha <= 0.0 || !beta.is_finite() || beta <= 0.0 {
                    return Err(BfError::InvalidInput("Beta prior requires alpha > 0 and beta > 0.".into()));
                }
            }
            Self::Exponential { rate, .. } => {
                if !rate.is_finite() || rate <= 0.0 {
                    return Err(BfError::InvalidInput("Exponential prior requires rate > 0.".into()));
                }
            }
            Self::JeffreysMu | Self::JeffreysSigma2 => {}
        }
        let eff = self.effective_bounds()?;
        if eff.lower() >= eff.upper() {
            return Err(BfError::InvalidInput("Prior truncation interval is empty.".into()));
        }
        let log_z = self.log_trunc_norm()?;
        if !log_z.is_finite() {
            return Err(BfError::InvalidInput(
                "Prior truncation region has zero probability mass.".into(),
            ));
        }
        Ok(())
    }

    /// Construct a `PriorSpec` from Stan integer `prior_type` code (or string name),
    /// parameter slice, and Stan `(bounds_type, bounds)`.
    pub fn from_stan_code(
        prior_type: i32,
        params: &[f64],
        bounds_type: [i32; 2],
        bounds: [f64; 2],
    ) -> Result<Self> {
        let pb = ParamBounds::from_stan(bounds_type, bounds)?;
        let need = |k: usize, name: &str| -> Result<()> {
            if params.len() < k {
                Err(BfError::InvalidInput(format!(
                    "Prior '{name}' requires at least {k} parameter(s), got {}.",
                    params.len()
                )))
            } else {
                Ok(())
            }
        };
        let spec = match prior_type {
            0 => {
                need(1, "point")?;
                Self::Point { location: params[0] }
            }
            1 => {
                need(2, "normal")?;
                Self::Normal { mean: params[0], sd: params[1], bounds: pb }
            }
            2 => {
                need(2, "lognormal")?;
                Self::LogNormal { meanlog: params[0], sdlog: params[1], bounds: pb }
            }
            3 => {
                need(2, "cauchy")?;
                Self::Cauchy { location: params[0], scale: params[1], bounds: pb }
            }
            4 => {
                need(3, "student_t")?;
                Self::StudentT { df: params[0], location: params[1], scale: params[2], bounds: pb }
            }
            5 => {
                need(2, "gamma")?;
                Self::Gamma { shape: params[0], rate: params[1], bounds: pb }
            }
            6 => {
                need(2, "inv_gamma")?;
                Self::InvGamma { shape: params[0], scale: params[1], bounds: pb }
            }
            7 => {
                need(2, "uniform")?;
                Self::Uniform { a: params[0], b: params[1], bounds: pb }
            }
            8 => {
                need(2, "beta")?;
                Self::Beta { alpha: params[0], beta: params[1], bounds: pb }
            }
            9 => {
                need(1, "exponential")?;
                Self::Exponential { rate: params[0], bounds: pb }
            }
            98 => Self::JeffreysMu,
            99 => Self::JeffreysSigma2,
            other => {
                return Err(BfError::InvalidInput(format!(
                    "Unknown RoBTT prior_type code {other}."
                )))
            }
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Construct a `PriorSpec` from a string distribution name, parameter slice, and Stan bounds.
    pub fn from_name(
        name: &str,
        params: &[f64],
        bounds_type: [i32; 2],
        bounds: [f64; 2],
    ) -> Result<Self> {
        let code = match name.to_ascii_lowercase().as_str() {
            "point" | "spike" => 0,
            "normal" | "norm" => 1,
            "lognormal" | "lnorm" | "log_normal" => 2,
            "cauchy" => 3,
            "t" | "student_t" | "student-t" | "studentt" => 4,
            "gamma" => 5,
            "invgamma" | "inv_gamma" | "inv-gamma" | "inverse_gamma" | "inverse-gamma" => 6,
            "uniform" | "unif" => 7,
            "beta" => 8,
            "exp" | "exponential" => 9,
            "jeffreys_mu" | "jeffreys-mu" | "jeffreysmu" => 98,
            "jeffreys_sigma2" | "jeffreys-sigma2" | "jeffreys_sigma" | "jeffreyssigma2" => 99,
            other => {
                return Err(BfError::InvalidInput(format!(
                    "Unknown RoBTT prior distribution '{other}'."
                )))
            }
        };
        Self::from_stan_code(code, params, bounds_type, bounds)
    }

    /// Exact log-probability mass `ln P(L <= X <= U)` inside the truncation bounds.
    /// Returns `0.0` when untruncated or improper (Jeffreys).
    pub fn log_trunc_norm(&self) -> Result<f64> {
        match *self {
            Self::Point { .. } | Self::JeffreysMu | Self::JeffreysSigma2 => Ok(0.0),
            Self::Normal { mean, sd, bounds } => {
                let z_lo = if bounds.lower().is_finite() {
                    (bounds.lower() - mean) / sd
                } else {
                    f64::NEG_INFINITY
                };
                let z_hi = if bounds.upper().is_finite() {
                    (bounds.upper() - mean) / sd
                } else {
                    f64::INFINITY
                };
                Ok(log_std_normal_interval(z_lo, z_hi))
            }
            Self::LogNormal { meanlog, sdlog, bounds } => {
                let lo = bounds.lower();
                let hi = bounds.upper();
                let z_lo = if lo.is_finite() && lo > 0.0 {
                    (lo.ln() - meanlog) / sdlog
                } else {
                    f64::NEG_INFINITY
                };
                let z_hi = if hi.is_finite() {
                    if hi <= 0.0 {
                        return Ok(f64::NEG_INFINITY);
                    }
                    (hi.ln() - meanlog) / sdlog
                } else {
                    f64::INFINITY
                };
                Ok(log_std_normal_interval(z_lo, z_hi))
            }
            Self::Cauchy { location, scale, bounds } => {
                let z_lo = if bounds.lower().is_finite() {
                    (bounds.lower() - location) / scale
                } else {
                    f64::NEG_INFINITY
                };
                let z_hi = if bounds.upper().is_finite() {
                    (bounds.upper() - location) / scale
                } else {
                    f64::INFINITY
                };
                Ok(log_cauchy_interval(z_lo, z_hi))
            }
            Self::StudentT { df, location, scale, bounds } => {
                let z_lo = if bounds.lower().is_finite() {
                    (bounds.lower() - location) / scale
                } else {
                    f64::NEG_INFINITY
                };
                let z_hi = if bounds.upper().is_finite() {
                    (bounds.upper() - location) / scale
                } else {
                    f64::INFINITY
                };
                Ok(log_student_t_interval(z_lo, z_hi, df))
            }
            Self::Gamma { shape, rate, bounds } => {
                let lo = bounds.lower().max(0.0);
                let hi = bounds.upper();
                if hi <= 0.0 || hi <= lo {
                    return Ok(f64::NEG_INFINITY);
                }
                let has_lo = lo > 0.0;
                let has_hi = hi.is_finite();
                match (has_lo, has_hi) {
                    (false, false) => Ok(0.0),
                    (true, false) => Ok(ln_gamma_inc_reg_p_q(shape, rate * lo).1),
                    (false, true) => Ok(ln_gamma_inc_reg_p_q(shape, rate * hi).0),
                    (true, true) => {
                        let (lp_lo, lq_lo) = ln_gamma_inc_reg_p_q(shape, rate * lo);
                        let (lp_hi, lq_hi) = ln_gamma_inc_reg_p_q(shape, rate * hi);
                        // Pick lower-tail or upper-tail representation to avoid cancellation!
                        if lp_lo > -std::f64::consts::LN_2 {
                            Ok(log_diff_exp(lq_lo, lq_hi))
                        } else {
                            Ok(log_diff_exp(lp_hi, lp_lo))
                        }
                    }
                }
            }
            Self::InvGamma { shape, scale, bounds } => {
                // X ~ InvGamma(shape, scale) <=> 1/X ~ Gamma(shape, rate = scale)
                // F_IG(x) = Q(shape, scale / x), S_IG(x) = P(shape, scale / x)
                let lo = bounds.lower().max(0.0);
                let hi = bounds.upper();
                if hi <= 0.0 || hi <= lo {
                    return Ok(f64::NEG_INFINITY);
                }
                let has_lo = lo > 0.0;
                let has_hi = hi.is_finite();
                match (has_lo, has_hi) {
                    (false, false) => Ok(0.0),
                    (true, false) => Ok(ln_gamma_inc_reg_p_q(shape, scale / lo).0),
                    (false, true) => Ok(ln_gamma_inc_reg_p_q(shape, scale / hi).1),
                    (true, true) => {
                        let (ls_lo, lf_lo) = ln_gamma_inc_reg_p_q(shape, scale / lo);
                        let (ls_hi, lf_hi) = ln_gamma_inc_reg_p_q(shape, scale / hi);
                        if lf_lo > -std::f64::consts::LN_2 {
                            Ok(log_diff_exp(ls_lo, ls_hi))
                        } else {
                            Ok(log_diff_exp(lf_hi, lf_lo))
                        }
                    }
                }
            }
            Self::Uniform { a, b, bounds } => {
                let lo = bounds.lower().max(a);
                let hi = bounds.upper().min(b);
                if hi <= lo {
                    return Ok(f64::NEG_INFINITY);
                }
                // Ratio of truncated width to original width (b - a)
                Ok(((hi - lo) / (b - a)).ln())
            }
            Self::Beta { alpha, beta, bounds } => {
                let lo = bounds.lower().max(0.0);
                let hi = bounds.upper().min(1.0);
                if hi <= lo {
                    return Ok(f64::NEG_INFINITY);
                }
                let has_lo = lo > 0.0;
                let has_hi = hi < 1.0;
                match (has_lo, has_hi) {
                    (false, false) => Ok(0.0),
                    (true, false) => Ok(ln_beta_inc_reg(beta, alpha, 1.0 - lo)),
                    (false, true) => Ok(ln_beta_inc_reg(alpha, beta, hi)),
                    (true, true) => {
                        let lf_lo = ln_beta_inc_reg(alpha, beta, lo);
                        if lf_lo > -std::f64::consts::LN_2 {
                            let ls_lo = ln_beta_inc_reg(beta, alpha, 1.0 - lo);
                            let ls_hi = ln_beta_inc_reg(beta, alpha, 1.0 - hi);
                            Ok(log_diff_exp(ls_lo, ls_hi))
                        } else {
                            let lf_hi = ln_beta_inc_reg(alpha, beta, hi);
                            Ok(log_diff_exp(lf_hi, lf_lo))
                        }
                    }
                }
            }
            Self::Exponential { rate, bounds } => {
                let lo = bounds.lower().max(0.0);
                let hi = bounds.upper();
                if hi <= 0.0 || hi <= lo {
                    return Ok(f64::NEG_INFINITY);
                }
                let has_lo = lo > 0.0;
                let has_hi = hi.is_finite();
                match (has_lo, has_hi) {
                    (false, false) => Ok(0.0),
                    (true, false) => Ok(-rate * lo),
                    (false, true) => Ok(log1mexp(rate * hi)),
                    (true, true) => {
                        // S(lo) - S(hi) = exp(-rate*lo) * (1 - exp(-rate*(hi - lo)))
                        Ok(-rate * lo + log1mexp(rate * (hi - lo)))
                    }
                }
            }
        }
    }

    /// Exact truncated log-PDF `log p(x)` matching `common_functions.stan::set_prior`.
    // @method: robtt-prior-logpdf
    pub fn logpdf(&self, x: f64) -> Result<f64> {
        let log_z = self.log_trunc_norm()?;
        Ok(self.logpdf_with_norm(x, log_z))
    }

    /// Fast scalar truncated log-PDF using a precomputed `log_z = self.log_trunc_norm()`.
    #[inline]
    pub fn logpdf_with_norm(&self, x: f64, log_z: f64) -> f64 {
        if !x.is_finite() {
            return f64::NEG_INFINITY;
        }
        match *self {
            Self::Point { location } => {
                if (x - location).abs() == 0.0 {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            }
            Self::Normal { mean, sd, bounds } => {
                if !bounds.contains_closed(x) {
                    return f64::NEG_INFINITY;
                }
                let z = (x - mean) / sd;
                -sd.ln() - LN_SQRT_2PI - 0.5 * z * z - log_z
            }
            Self::LogNormal { meanlog, sdlog, bounds } => {
                if x <= 0.0 || !bounds.contains_closed(x) {
                    return f64::NEG_INFINITY;
                }
                let lx = x.ln();
                let z = (lx - meanlog) / sdlog;
                -lx - sdlog.ln() - LN_SQRT_2PI - 0.5 * z * z - log_z
            }
            Self::Cauchy { location, scale, bounds } => {
                if !bounds.contains_closed(x) {
                    return f64::NEG_INFINITY;
                }
                let z = (x - location) / scale;
                -LN_PI - scale.ln() - (z * z).ln_1p() - log_z
            }
            Self::StudentT { df, location, scale, bounds } => {
                if !bounds.contains_closed(x) {
                    return f64::NEG_INFINITY;
                }
                let z = (x - location) / scale;
                let v = 0.5 * df;
                let log_norm = if v >= 10.0 {
                    -LN_SQRT_2PI + v * log1p_minus_x(0.5 / v) + stirling_corr(v + 0.5)
                        - stirling_corr(v)
                } else {
                    lgamma(v + 0.5) - lgamma(v) - 0.5 * (PI * df).ln()
                };
                let q = (z * z) / df;
                let log_kern = if q < 0.05 {
                    -0.5 * z * z - 0.5 * df * log1p_minus_x(q) - 0.5 * q.ln_1p()
                } else {
                    -0.5 * (df + 1.0) * q.ln_1p()
                };
                -scale.ln() + log_norm + log_kern - log_z
            }
            Self::Gamma { shape, rate, bounds } => {
                if x <= 0.0 || !bounds.contains_closed(x) {
                    return f64::NEG_INFINITY;
                }
                shape * rate.ln() - lgamma(shape) + (shape - 1.0) * x.ln() - rate * x - log_z
            }
            Self::InvGamma { shape, scale, bounds } => {
                if x <= 0.0 || !bounds.contains_closed(x) {
                    return f64::NEG_INFINITY;
                }
                shape * scale.ln() - lgamma(shape) - (shape + 1.0) * x.ln() - scale / x - log_z
            }
            Self::Uniform { a, b, bounds } => {
                let lo = bounds.lower().max(a);
                let hi = bounds.upper().min(b);
                if x < lo || x > hi {
                    return f64::NEG_INFINITY;
                }
                -(b - a).ln() - log_z
            }
            Self::Beta { alpha, beta, bounds } => {
                if x <= 0.0 || x >= 1.0 || !bounds.contains_closed(x) {
                    return f64::NEG_INFINITY;
                }
                -ln_beta_exact(alpha, beta) + (alpha - 1.0) * x.ln() + (beta - 1.0) * (-x).ln_1p()
                    - log_z
            }
            Self::Exponential { rate, bounds } => {
                if x < 0.0 || !bounds.contains_closed(x) {
                    return f64::NEG_INFINITY;
                }
                rate.ln() - rate * x - log_z
            }
            Self::JeffreysMu => 0.0,
            Self::JeffreysSigma2 => {
                if x <= 0.0 {
                    return f64::NEG_INFINITY;
                }
                -x.ln()
            }
        }
    }

    /// Exact `Dual5` truncated log-PDF (value + partials wrt `x`), using precomputed `log_z`.
    #[inline]
    pub fn logpdf_dual(&self, x: Dual5, log_z: f64) -> Option<Dual5> {
        let val = self.logpdf_with_norm(x.val, log_z);
        if !val.is_finite() {
            return None;
        }
        let deriv = match *self {
            Self::Point { .. } | Self::Uniform { .. } | Self::JeffreysMu => 0.0,
            Self::Normal { mean, sd, .. } => -(x.val - mean) / (sd * sd),
            Self::LogNormal { meanlog, sdlog, .. } => {
                let z = (x.val.ln() - meanlog) / (sdlog * sdlog);
                -(1.0 + z) / x.val
            }
            Self::Cauchy { location, scale, .. } => {
                let dx = x.val - location;
                -2.0 * dx / (scale * scale + dx * dx)
            }
            Self::StudentT { df, location, scale, .. } => {
                let dx = x.val - location;
                -(df + 1.0) * dx / (df * scale * scale + dx * dx)
            }
            Self::Gamma { shape, rate, .. } => (shape - 1.0) / x.val - rate,
            Self::InvGamma { shape, scale, .. } => -(shape + 1.0) / x.val + scale / (x.val * x.val),
            Self::Beta { alpha, beta, .. } => (alpha - 1.0) / x.val - (beta - 1.0) / (1.0 - x.val),
            Self::Exponential { rate, .. } => -rate,
            Self::JeffreysSigma2 => -1.0 / x.val,
        };
        if !deriv.is_finite() {
            return None;
        }
        Some(x.chain(val, deriv))
    }

    /// Sensible finite interior point of the prior (fallback for MCMC initialization).
    pub fn fallback_center(&self) -> f64 {
        let raw = match *self {
            Self::Point { location } => location,
            Self::Normal { mean, .. } => mean,
            Self::LogNormal { meanlog, .. } => meanlog.exp(),
            Self::Cauchy { location, .. } => location,
            Self::StudentT { location, .. } => location,
            Self::Gamma { shape, rate, .. } => shape / rate,
            Self::InvGamma { shape, scale, .. } => scale / (shape + 1.0),
            Self::Uniform { a, b, .. } => 0.5 * (a + b),
            Self::Beta { alpha, beta, .. } => alpha / (alpha + beta),
            Self::Exponential { rate, .. } => 1.0 / rate,
            Self::JeffreysMu => 0.0,
            Self::JeffreysSigma2 => 1.0,
        };
        self.effective_bounds()
            .map(|b| b.clamp_interior(raw))
            .unwrap_or(raw)
    }
}
