//! Exact Stan unconstrained parameter bijections and analytic log-Jacobians
//! for unbounded, lower-bounded, upper-bounded, and interval-bounded scalar parameters.

use serde::{Deserialize, Serialize};

use crate::error::{BfError, Result};
use crate::robtt::dual::Dual5;

/// Constraint specification for a scalar model parameter matching Stan's
/// `<lower = a, upper = b>` parameter declarations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ParamBounds {
    /// Unconstrained: `x in (-inf, +inf)`, `x = u`, `log |dx/du| = 0`.
    Unbounded,
    /// Lower-bounded: `x in (a, +inf)`, `x = a + exp(u)`, `log |dx/du| = u`.
    Lower(f64),
    /// Upper-bounded: `x in (-inf, b)`, `x = b - exp(u)`, `log |dx/du| = u`.
    Upper(f64),
    /// Interval-bounded: `x in (a, b)`, `x = a + (b - a) * sigmoid(u)`,
    /// `log |dx/du| = ln(b - a) + ln sigmoid(u) + ln sigmoid(-u)`.
    Interval(f64, f64),
}

impl ParamBounds {
    /// Construct parameter bounds from Stan's `(bounds_type[2], bounds[2])` encoding
    /// (`0` = unbounded side, non-zero = bounded at `bounds[side]`).
    pub fn from_stan(bounds_type: [i32; 2], bounds: [f64; 2]) -> Result<Self> {
        let has_lo = bounds_type[0] != 0 && bounds[0].is_finite();
        let has_hi = bounds_type[1] != 0 && bounds[1].is_finite();
        match (has_lo, has_hi) {
            (false, false) => Ok(Self::Unbounded),
            (true, false) => Ok(Self::Lower(bounds[0])),
            (false, true) => Ok(Self::Upper(bounds[1])),
            (true, true) => {
                if bounds[0] >= bounds[1] {
                    return Err(BfError::InvalidInput(format!(
                        "Lower bound ({}) must be strictly less than upper bound ({}).",
                        bounds[0], bounds[1]
                    )));
                }
                Ok(Self::Interval(bounds[0], bounds[1]))
            }
        }
    }

    /// Construct bounds from `(lower, upper)` where `-inf` / `+inf` denote unbounded sides.
    pub fn from_opt_bounds(lower: f64, upper: f64) -> Result<Self> {
        if lower.is_nan() || upper.is_nan() {
            return Err(BfError::InvalidInput("Bounds must not be NaN.".into()));
        }
        let has_lo = lower.is_finite();
        let has_hi = upper.is_finite();
        match (has_lo, has_hi) {
            (false, false) => {
                if lower == f64::INFINITY || upper == f64::NEG_INFINITY {
                    return Err(BfError::InvalidInput("Empty parameter bound interval.".into()));
                }
                Ok(Self::Unbounded)
            }
            (true, false) => {
                if upper == f64::NEG_INFINITY {
                    return Err(BfError::InvalidInput("Empty parameter bound interval.".into()));
                }
                Ok(Self::Lower(lower))
            }
            (false, true) => {
                if lower == f64::INFINITY {
                    return Err(BfError::InvalidInput("Empty parameter bound interval.".into()));
                }
                Ok(Self::Upper(upper))
            }
            (true, true) => {
                if lower >= upper {
                    return Err(BfError::InvalidInput(format!(
                        "Lower bound ({lower}) must be strictly less than upper bound ({upper})."
                    )));
                }
                Ok(Self::Interval(lower, upper))
            }
        }
    }

    /// Lower bound as `f64` (`-inf` if unbounded below).
    #[inline]
    pub fn lower(&self) -> f64 {
        match *self {
            Self::Unbounded | Self::Upper(_) => f64::NEG_INFINITY,
            Self::Lower(a) | Self::Interval(a, _) => a,
        }
    }

    /// Upper bound as `f64` (`+inf` if unbounded above).
    #[inline]
    pub fn upper(&self) -> f64 {
        match *self {
            Self::Unbounded | Self::Lower(_) => f64::INFINITY,
            Self::Upper(b) | Self::Interval(_, b) => b,
        }
    }

    /// Convert to Stan `(bounds_type, bounds)` encoding.
    #[inline]
    pub fn to_stan(&self) -> ([i32; 2], [f64; 2]) {
        match *self {
            Self::Unbounded => ([0, 0], [999.0, 999.0]),
            Self::Lower(a) => ([1, 0], [a, 999.0]),
            Self::Upper(b) => ([0, 1], [999.0, b]),
            Self::Interval(a, b) => ([1, 1], [a, b]),
        }
    }

    /// Intersect this bound with another bound `[lo, hi]`.
    pub fn intersect(&self, other: Self) -> Result<Self> {
        Self::from_opt_bounds(self.lower().max(other.lower()), self.upper().min(other.upper()))
    }

    /// Returns `true` if `x` lies strictly inside the open interior of the bounds.
    #[inline]
    pub fn contains_strict(&self, x: f64) -> bool {
        x.is_finite() && x > self.lower() && x < self.upper()
    }

    /// Returns `true` if `x` lies inside the closed interval `[lower, upper]`.
    #[inline]
    pub fn contains_closed(&self, x: f64) -> bool {
        x.is_finite() && x >= self.lower() && x <= self.upper()
    }

    /// Clamp a candidate initial value safely inside the strict interior of the bounds.
    pub fn clamp_interior(&self, x: f64) -> f64 {
        match *self {
            Self::Unbounded => {
                if x.is_finite() {
                    x
                } else {
                    0.0
                }
            }
            Self::Lower(a) => {
                if x.is_finite() && x > a + 1e-4 {
                    x
                } else {
                    a + 0.5
                }
            }
            Self::Upper(b) => {
                if x.is_finite() && x < b - 1e-4 {
                    x
                } else {
                    b - 0.5
                }
            }
            Self::Interval(a, b) => {
                let w = b - a;
                let lo = a + 0.02 * w;
                let hi = b - 0.02 * w;
                if x.is_finite() {
                    x.clamp(lo, hi)
                } else {
                    0.5 * (a + b)
                }
            }
        }
    }

    /// Exact Stan bijection `u -> (x, log |dx/du|)` for scalar `f64`.
    // @method: robtt-bijections
    #[inline]
    pub fn constrain(&self, u: f64) -> Option<(f64, f64)> {
        if !u.is_finite() {
            return None;
        }
        match *self {
            Self::Unbounded => Some((u, 0.0)),
            Self::Lower(a) => {
                if u > 500.0 || u < -500.0 {
                    return None;
                }
                let x = a + u.exp();
                if x.is_finite() && x > a {
                    Some((x, u))
                } else {
                    None
                }
            }
            Self::Upper(b) => {
                if u > 500.0 || u < -500.0 {
                    return None;
                }
                let x = b - u.exp();
                if x.is_finite() && x < b {
                    Some((x, u))
                } else {
                    None
                }
            }
            Self::Interval(a, b) => {
                if u.abs() > 36.0 {
                    // Beyond |u| > 36, sigmoid(u) rounds to 0 or 1 in f64, collapsing onto boundary
                    return None;
                }
                let span = b - a;
                let (s, log_s, log_1ms) = if u >= 0.0 {
                    let em = (-u).exp();
                    let l1p = em.ln_1p();
                    (1.0 / (1.0 + em), -l1p, -u - l1p)
                } else {
                    let e = u.exp();
                    let l1p = e.ln_1p();
                    (e / (1.0 + e), u - l1p, -l1p)
                };
                let x = a + span * s;
                if x.is_finite() && x > a && x < b {
                    Some((x, span.ln() + log_s + log_1ms))
                } else {
                    None
                }
            }
        }
    }

    /// Exact Stan bijection `u -> (x, log |dx/du|)` propagating all `Dual5` partials.
    #[inline]
    pub fn constrain_dual(&self, u: Dual5) -> Option<(Dual5, Dual5)> {
        if !u.val.is_finite() {
            return None;
        }
        match *self {
            Self::Unbounded => Some((u, Dual5::constant(0.0))),
            Self::Lower(a) => {
                if u.val > 500.0 || u.val < -500.0 {
                    return None;
                }
                let x = u.exp().add_const(a);
                if x.val.is_finite() && x.val > a {
                    Some((x, u))
                } else {
                    None
                }
            }
            Self::Upper(b) => {
                if u.val > 500.0 || u.val < -500.0 {
                    return None;
                }
                let x = Dual5::constant(b) - u.exp();
                if x.val.is_finite() && x.val < b {
                    Some((x, u))
                } else {
                    None
                }
            }
            Self::Interval(a, b) => {
                if u.val.abs() > 36.0 {
                    return None;
                }
                let span = b - a;
                let s = u.sigmoid();
                let x = s.scale(span).add_const(a);
                if x.val.is_finite() && x.val > a && x.val < b {
                    let log_jac = (u.log_sigmoid() + u.log1m_sigmoid()).add_const(span.ln());
                    Some((x, log_jac))
                } else {
                    None
                }
            }
        }
    }

    /// Exact inverse bijection `x -> u` mapping constrained `x` back to unconstrained space.
    pub fn unconstrain(&self, x: f64) -> Result<f64> {
        if !self.contains_strict(x) {
            return Err(BfError::InvalidInput(format!(
                "Value {x} is outside strict parameter bounds ({}, {}).",
                self.lower(),
                self.upper()
            )));
        }
        match *self {
            Self::Unbounded => Ok(x),
            Self::Lower(a) => Ok((x - a).ln()),
            Self::Upper(b) => Ok((b - x).ln()),
            Self::Interval(a, b) => {
                let p = (x - a) / (b - a);
                Ok(p.ln() - (1.0 - p).ln())
            }
        }
    }
}
