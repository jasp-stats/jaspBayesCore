//! Zero-allocation forward-mode dual numbers (`Dual1`, `Dual5`) and tail-stable
//! log-space special functions (`digamma`, Normal/Student-t/Beta/Gamma log-CDFs &
//! exact derivatives) for RoBTT models ($D \le 5$ unconstrained parameters).

use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use libm::{erfc, lgamma};

use crate::math::special::{log1mexp, log1p_minus_x, stirling_corr, LN_SQRT_2PI};

pub const MAX_DIM: usize = 5;
const FPMIN: f64 = 1e-300;
const LN_PI: f64 = 1.144_729_885_849_400_2;

// ---------------------------------------------------------------------------
// Scalar Special Functions (Log-Space, Tail-Stable, Zero-Cancellation)
// ---------------------------------------------------------------------------

/// Exact digamma function `psi(x) = d/dx ln Gamma(x)` for `x > 0` to `< 1e-15` relative error.
#[inline]
pub fn digamma(mut x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NAN;
    }
    let mut acc = 0.0;
    while x < 12.0 {
        acc -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    // Bernoulli asymptotic expansion: error < 1e-17 for x >= 12
    acc + x.ln()
        - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2
                    * (1.0 / 120.0
                        - inv2
                            * (1.0 / 252.0
                                - inv2
                                    * (1.0 / 240.0
                                        - inv2
                                            * (1.0 / 132.0
                                                - inv2 * (691.0 / 32_760.0 - inv2 / 12.0))))))
}

/// Cancellation-free `ln Beta(a, b) = ln Gamma(a) + ln Gamma(b) - ln Gamma(a + b)` for `a, b > 0`.
#[inline]
pub fn ln_beta_exact(a: f64, b: f64) -> f64 {
    let (p, q) = if a <= b { (a, b) } else { (b, a) };
    if q >= 10.0 {
        // ln Gamma(q) - ln Gamma(q + p) = -p * ln(q) - q * (ln(1 + p/q) - p/q) + ...
        // Using exact Stirling decomposition avoids large-q cancellation!
        let r = p / q;
        let ln_ratio = -p * q.ln() - (q + p - 0.5) * r.ln_1p() + p
            + stirling_corr(q)
            - stirling_corr(q + p);
        lgamma(p) + ln_ratio
    } else {
        lgamma(p) + lgamma(q) - lgamma(p + q)
    }
}

/// Numerically stable `log(exp(a) - exp(b))` for `a >= b`.
/// Returns `-inf` if `a == b` or `a == -inf`, and `NaN` if `a < b`.
#[inline]
pub fn log_diff_exp(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if a == f64::NEG_INFINITY {
        return if b == f64::NEG_INFINITY {
            f64::NEG_INFINITY
        } else {
            f64::NAN
        };
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    if a < b {
        return f64::NAN;
    }
    if a == b {
        return f64::NEG_INFINITY;
    }
    a + log1mexp(a - b)
}

/// Standard normal log-PDF `ln phi(z)`.
#[inline]
pub fn log_std_normal_pdf(z: f64) -> f64 {
    -0.5 * z * z - LN_SQRT_2PI
}

/// Standard normal log-survival `ln(1 - Phi(a))` for `a >= 0`, exact to `< 1 ULP`
/// including extreme tails `a >= 26` via 16-term Mills asymptotic series.
#[inline]
fn log_std_normal_surv_pos(a: f64) -> f64 {
    if a < 26.0 {
        return (0.5 * erfc(a * FRAC_1_SQRT_2)).ln();
    }
    if !a.is_finite() {
        return f64::NEG_INFINITY;
    }
    let inv2 = 1.0 / (a * a);
    let mut term = 1.0;
    let mut series = 1.0;
    for k in 1..=16 {
        term *= -((2 * k - 1) as f64) * inv2;
        series += term;
    }
    log_std_normal_pdf(a) - a.ln() + series.ln()
}

/// Tail-stable standard normal log-CDF `ln Phi(z)` for all `z in [-inf, +inf]`.
// @method: robtt-special-cdf
#[inline]
pub fn log_std_normal_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z == f64::INFINITY {
        return 0.0;
    }
    if z == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if z >= 0.0 {
        if z >= 26.0 {
            // 1 - S(z) where S(z) < 1e-148: log(1 - S) ~ -S -> 0 in f64
            let ls = log_std_normal_surv_pos(z);
            if ls < -745.0 {
                0.0
            } else {
                (-ls.exp()).ln_1p()
            }
        } else {
            (-0.5 * erfc(z * FRAC_1_SQRT_2)).ln_1p()
        }
    } else {
        log_std_normal_surv_pos(-z)
    }
}

/// Tail-stable standard normal log-CCDF `ln(1 - Phi(z)) = ln Phi(-z)`.
#[inline]
pub fn log_std_normal_ccdf(z: f64) -> f64 {
    log_std_normal_cdf(-z)
}

/// Cancellation-free `ln(Phi(z_hi) - Phi(z_lo))` for `z_lo < z_hi` (allowing `+/-inf`).
#[inline]
pub fn log_std_normal_interval(z_lo: f64, z_hi: f64) -> f64 {
    if z_lo.is_nan() || z_hi.is_nan() || z_hi <= z_lo {
        return f64::NEG_INFINITY;
    }
    if z_lo == f64::NEG_INFINITY && z_hi == f64::INFINITY {
        return 0.0;
    }
    if z_lo == f64::NEG_INFINITY {
        return log_std_normal_cdf(z_hi);
    }
    if z_hi == f64::INFINITY {
        return log_std_normal_ccdf(z_lo);
    }
    if z_lo > 0.0 {
        // Both in upper tail: Phi(z_hi) - Phi(z_lo) = S(z_lo) - S(z_hi)
        log_diff_exp(log_std_normal_ccdf(z_lo), log_std_normal_ccdf(z_hi))
    } else if z_hi < 0.0 {
        // Both in lower tail
        log_diff_exp(log_std_normal_cdf(z_hi), log_std_normal_cdf(z_lo))
    } else {
        // Straddles 0: Phi(z_hi) - Phi(z_lo) = 1 - S(z_hi) - Phi(z_lo)
        let p_out = 0.5 * erfc(z_hi * FRAC_1_SQRT_2) + 0.5 * erfc(-z_lo * FRAC_1_SQRT_2);
        (-p_out).ln_1p()
    }
}

/// Log-space regularized incomplete beta `ln I_x(a, b)` via Lentz continued fraction
/// (underflow-free to `< 1e-10000`, accurate to `< 1e-14` for all `a, b > 0`, `x in [0, 1]`).
pub fn ln_beta_inc_reg(a: f64, b: f64, x: f64) -> f64 {
    if a <= 0.0 || b <= 0.0 || !a.is_finite() || !b.is_finite() || x.is_nan() {
        return f64::NAN;
    }
    if x <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if x >= 1.0 {
        return 0.0;
    }
    let thresh = (a + 1.0) / (a + b + 2.0);
    if x < thresh {
        ln_beta_inc_reg_cf(a, b, x)
    } else {
        let ln_comp = ln_beta_inc_reg_cf(b, a, 1.0 - x);
        if ln_comp >= 0.0 {
            f64::NEG_INFINITY
        } else {
            log1mexp(-ln_comp)
        }
    }
}

/// Direct Lentz continued fraction for `ln I_x(a, b)` when `x < (a + 1) / (a + b + 2)`.
fn ln_beta_inc_reg_cf(a: f64, b: f64, x: f64) -> f64 {
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=500 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        // Even step
        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step
        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            break;
        }
    }

    let front = a * x.ln() + b * (-x).ln_1p() - a.ln() - ln_beta_exact(a, b);
    front + h.ln()
}

/// Log-space regularized lower & upper incomplete gamma `(ln P(a, x), ln Q(a, x))`
/// for `a > 0, x >= 0`, exact to `< 1e-14` and underflow-free.
pub fn ln_gamma_inc_reg_p_q(a: f64, x: f64) -> (f64, f64) {
    if !a.is_finite() || a <= 0.0 || x.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if x <= 0.0 {
        return (f64::NEG_INFINITY, 0.0);
    }
    if x == f64::INFINITY {
        return (0.0, f64::NEG_INFINITY);
    }
    // Cancellation-free `a * ln(x) - x - ln Gamma(a)`:
    let log_pref = if a >= 10.0 && (x - a).abs() < 0.5 * a {
        0.5 * a.ln() - LN_SQRT_2PI - stirling_corr(a) + a * log1p_minus_x((x - a) / a)
    } else {
        a * x.ln() - x - lgamma(a)
    };

    if x < a + 1.0 {
        // Power series for P(a, x) = exp(log_pref) / a * sum_{k>=0} x^k / (a+1)_k
        let mut ap = a;
        let mut term = 1.0 / a;
        let mut sum = term;
        for _ in 0..4000 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term.abs() <= sum.abs() * 1e-16 {
                break;
            }
        }
        let ln_p = (log_pref + sum.ln()).min(0.0);
        let ln_q = log1mexp(-ln_p);
        (ln_p, ln_q)
    } else {
        // Lentz CF for Q(a, x) = exp(log_pref) * h
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..=4000 {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 1e-15 {
                break;
            }
        }
        let ln_q = (log_pref + h.ln()).min(0.0);
        let ln_p = log1mexp(-ln_q);
        (ln_p, ln_q)
    }
}

/// Tail-stable standard Student-t log-CDF `ln F_nu(t)` for `nu > 0`.
pub fn log_student_t_cdf(t: f64, nu: f64) -> f64 {
    if !nu.is_finite() || nu <= 0.0 || t.is_nan() {
        return f64::NAN;
    }
    if t == f64::INFINITY {
        return 0.0;
    }
    if t == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if t == 0.0 {
        return -LN_2;
    }
    // w = nu / (nu + t^2) computed without overflow for huge |t|
    let w = if t.abs() > 1e70 {
        0.0
    } else {
        let t2 = t * t;
        nu / (nu + t2)
    };
    if w == 0.0 {
        // Extreme tail asymptotic: F_nu(t) ~ (nu/|t|)^nu / (nu * B(nu/2, 1/2)) for t -> -inf
        let log_tail = -LN_2 + 0.5 * nu * (nu.ln() - 2.0 * t.abs().ln())
            - (0.5 * nu).ln()
            - ln_beta_exact(0.5 * nu, 0.5);
        return if t < 0.0 {
            log_tail
        } else {
            log1mexp(-log_tail)
        };
    }
    let ln_half_i = -LN_2 + ln_beta_inc_reg(0.5 * nu, 0.5, w);
    if t < 0.0 {
        ln_half_i
    } else {
        log1mexp(-ln_half_i)
    }
}

/// Tail-stable standard Student-t log-CCDF `ln(1 - F_nu(t)) = ln F_nu(-t)`.
#[inline]
pub fn log_student_t_ccdf(t: f64, nu: f64) -> f64 {
    log_student_t_cdf(-t, nu)
}

/// Cancellation-free `ln(F_nu(z_hi) - F_nu(z_lo))` for standard Student-t.
pub fn log_student_t_interval(z_lo: f64, z_hi: f64, nu: f64) -> f64 {
    if z_lo.is_nan() || z_hi.is_nan() || !nu.is_finite() || nu <= 0.0 || z_hi <= z_lo {
        return f64::NEG_INFINITY;
    }
    if z_lo == f64::NEG_INFINITY && z_hi == f64::INFINITY {
        return 0.0;
    }
    if z_lo == f64::NEG_INFINITY {
        return log_student_t_cdf(z_hi, nu);
    }
    if z_hi == f64::INFINITY {
        return log_student_t_ccdf(z_lo, nu);
    }
    if z_lo > 0.0 {
        log_diff_exp(log_student_t_ccdf(z_lo, nu), log_student_t_ccdf(z_hi, nu))
    } else if z_hi < 0.0 {
        log_diff_exp(log_student_t_cdf(z_hi, nu), log_student_t_cdf(z_lo, nu))
    } else {
        // Straddles 0: 1 - S(z_hi) - F(z_lo)
        let p_hi_tail = log_student_t_ccdf(z_hi, nu).exp();
        let p_lo_tail = log_student_t_cdf(z_lo, nu).exp();
        (-(p_hi_tail + p_lo_tail)).ln_1p()
    }
}

/// Tail-stable Cauchy log-CDF `ln F((x - loc)/scale)`.
pub fn log_cauchy_cdf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z == f64::INFINITY {
        return 0.0;
    }
    if z == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    if z < -1.0 {
        ((-1.0 / z).atan() / PI).ln()
    } else if z <= 1.0 {
        (0.5 + z.atan() / PI).ln()
    } else {
        let surv = (1.0 / z).atan() / PI;
        (-surv).ln_1p()
    }
}

/// Tail-stable Cauchy log-CCDF `ln(1 - F(z)) = ln F(-z)`.
#[inline]
pub fn log_cauchy_ccdf(z: f64) -> f64 {
    log_cauchy_cdf(-z)
}

/// Exact cancellation-free `ln(F_Cauchy(z_hi) - F_Cauchy(z_lo))`.
pub fn log_cauchy_interval(z_lo: f64, z_hi: f64) -> f64 {
    if z_lo.is_nan() || z_hi.is_nan() || z_hi <= z_lo {
        return f64::NEG_INFINITY;
    }
    if z_lo == f64::NEG_INFINITY && z_hi == f64::INFINITY {
        return 0.0;
    }
    if z_lo == f64::NEG_INFINITY {
        return log_cauchy_cdf(z_hi);
    }
    if z_hi == f64::INFINITY {
        return log_cauchy_ccdf(z_lo);
    }
    if z_lo > 0.0 {
        log_diff_exp(log_cauchy_ccdf(z_lo), log_cauchy_ccdf(z_hi))
    } else if z_hi < 0.0 {
        log_diff_exp(log_cauchy_cdf(z_hi), log_cauchy_cdf(z_lo))
    } else {
        ((z_hi.atan() - z_lo.atan()) / PI).ln()
    }
}

// ---------------------------------------------------------------------------
// 1D Forward-Mode Dual Number (`Dual1`) for Exact d/dnu of Student-t CDF
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
pub struct Dual1 {
    pub val: f64,
    pub d: f64,
}

impl Dual1 {
    #[inline]
    pub const fn constant(val: f64) -> Self {
        Self { val, d: 0.0 }
    }

    #[inline]
    pub const fn var(val: f64, d: f64) -> Self {
        Self { val, d }
    }

    #[inline]
    pub fn ln(self) -> Self {
        Self {
            val: self.val.ln(),
            d: self.d / self.val,
        }
    }

    #[inline]
    pub fn ln_1p(self) -> Self {
        Self {
            val: self.val.ln_1p(),
            d: self.d / (1.0 + self.val),
        }
    }

    #[inline]
    pub fn recip(self) -> Self {
        let inv = 1.0 / self.val;
        Self {
            val: inv,
            d: -self.d * inv * inv,
        }
    }
}

impl Add for Dual1 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            val: self.val + rhs.val,
            d: self.d + rhs.d,
        }
    }
}

impl Sub for Dual1 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            val: self.val - rhs.val,
            d: self.d - rhs.d,
        }
    }
}

impl Mul for Dual1 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            val: self.val * rhs.val,
            d: self.val * rhs.d + self.d * rhs.val,
        }
    }
}

impl Div for Dual1 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = 1.0 / rhs.val;
        Self {
            val: self.val * inv,
            d: (self.d * rhs.val - self.val * rhs.d) * inv * inv,
        }
    }
}

impl Neg for Dual1 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            val: -self.val,
            d: -self.d,
        }
    }
}

/// Exact `Dual1` evaluation of `ln I_x(a, b)` with respect to a scalar parameter `t`
/// where `(a(t), b(t), x(t))` are given as `Dual1` values.
fn ln_beta_inc_reg_cf_dual(a: Dual1, b: Dual1, x: Dual1) -> Dual1 {
    let one = Dual1::constant(1.0);
    let qab = a + b;
    let qap = a + one;
    let qam = a - one;

    let mut c = one;
    let mut d = one - (qab * x) / qap;
    if d.val.abs() < FPMIN {
        d = Dual1::constant(FPMIN);
    }
    d = d.recip();
    let mut h = d;

    for m in 1..=500 {
        let mf = Dual1::constant(m as f64);
        let m2 = Dual1::constant(2.0 * (m as f64));

        // Even step
        let aa_even = (mf * (b - mf) * x) / ((qam + m2) * (a + m2));
        d = one + aa_even * d;
        if d.val.abs() < FPMIN {
            d = Dual1::constant(FPMIN);
        }
        c = one + aa_even / c;
        if c.val.abs() < FPMIN {
            c = Dual1::constant(FPMIN);
        }
        d = d.recip();
        h = h * (d * c);

        // Odd step
        let aa_odd = -((a + mf) * (qab + mf) * x) / ((a + m2) * (qap + m2));
        d = one + aa_odd * d;
        if d.val.abs() < FPMIN {
            d = Dual1::constant(FPMIN);
        }
        c = one + aa_odd / c;
        if c.val.abs() < FPMIN {
            c = Dual1::constant(FPMIN);
        }
        d = d.recip();
        let del = d * c;
        h = h * del;
        if (del.val - 1.0).abs() <= 1e-15 && del.d.abs() <= 1e-14 * (1.0 + h.d.abs()) {
            break;
        }
    }

    // ln Beta(a, b) with exact derivative d/dt ln B(a, b) = (psi(a) - psi(a+b)) a' + (psi(b) - psi(a+b)) b'
    let psi_ab = digamma(a.val + b.val);
    let ln_b_dual = Dual1 {
        val: ln_beta_exact(a.val, b.val),
        d: (digamma(a.val) - psi_ab) * a.d + (digamma(b.val) - psi_ab) * b.d,
    };

    let front = a * x.ln() + b * (-x).ln_1p() - a.ln() - ln_b_dual;
    front + h.ln()
}

/// Exact `(ln F_nu(z), d/dnu ln F_nu(z))` for `z <= 0` (which also equals
/// `(ln S_nu(|z|), d/dnu ln S_nu(|z|))` for `z >= 0` by symmetry!).
pub fn log_student_t_tail_and_dnu(abs_z: f64, nu: f64) -> (f64, f64) {
    if abs_z == 0.0 {
        return (-LN_2, 0.0);
    }
    if !abs_z.is_finite() {
        return (f64::NEG_INFINITY, 0.0);
    }
    let z2 = abs_z * abs_z;
    let denom = nu + z2;
    let a = Dual1::var(0.5 * nu, 0.5);
    let b = Dual1::constant(0.5);
    let w = Dual1::var(nu / denom, z2 / (denom * denom));
    let one_minus_w = Dual1::var(z2 / denom, -z2 / (denom * denom));

    let thresh = (a.val + 1.0) / (a.val + b.val + 2.0);
    let ln_i = if w.val < thresh {
        ln_beta_inc_reg_cf_dual(a, b, w)
    } else {
        let ln_c = ln_beta_inc_reg_cf_dual(b, a, one_minus_w);
        if ln_c.val >= 0.0 {
            Dual1::constant(f64::NEG_INFINITY)
        } else {
            let val = log1mexp(-ln_c.val);
            // d/dnu ln(1 - exp(c)) = -c' / expm1(-c)
            let deriv = -ln_c.d / (-ln_c.val).exp_m1();
            Dual1 { val, d: deriv }
        }
    };
    (-LN_2 + ln_i.val, ln_i.d)
}

/// Exact `(L, dL/dz_lo, dL/dz_hi, dL/dnu)` for `L = ln(F_nu(z_hi) - F_nu(z_lo))`
/// with `z_lo < z_hi` (allowing `z_lo = -inf` or `z_hi = +inf`).
pub fn log_student_t_interval_and_deriv(z_lo: f64, z_hi: f64, nu: f64) -> (f64, f64, f64, f64) {
    if z_lo == f64::NEG_INFINITY && z_hi == f64::INFINITY {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let log_pdf_z = |z: f64| -> f64 {
        let v = 0.5 * nu;
        let log_norm = if v >= 10.0 {
            -LN_SQRT_2PI + v * log1p_minus_x(0.5 / v) + stirling_corr(v + 0.5) - stirling_corr(v)
        } else {
            lgamma(v + 0.5) - lgamma(v) - 0.5 * (PI * nu).ln()
        };
        let q = (z * z) / nu;
        let log_kern = if q < 0.05 {
            -0.5 * z * z - 0.5 * nu * log1p_minus_x(q) - 0.5 * q.ln_1p()
        } else {
            -0.5 * (nu + 1.0) * q.ln_1p()
        };
        log_norm + log_kern
    };

    if z_lo == f64::NEG_INFINITY {
        // L = ln F_nu(z_hi)
        let (l, dl_dnu) = if z_hi <= 0.0 {
            log_student_t_tail_and_dnu(-z_hi, nu)
        } else {
            let (ls, dls) = log_student_t_tail_and_dnu(z_hi, nu);
            let l = log1mexp(-ls);
            let dl = -dls / (-ls).exp_m1();
            (l, dl)
        };
        let dl_dz_hi = (log_pdf_z(z_hi) - l).exp();
        return (l, 0.0, dl_dz_hi, dl_dnu);
    }
    if z_hi == f64::INFINITY {
        // L = ln S_nu(z_lo)
        let (l, dl_dnu) = if z_lo >= 0.0 {
            log_student_t_tail_and_dnu(z_lo, nu)
        } else {
            let (lf, dlf) = log_student_t_tail_and_dnu(-z_lo, nu);
            let l = log1mexp(-lf);
            let dl = -dlf / (-lf).exp_m1();
            (l, dl)
        };
        let dl_dz_lo = -(log_pdf_z(z_lo) - l).exp();
        return (l, dl_dz_lo, 0.0, dl_dnu);
    }

    let (l, dl_dnu) = if z_hi <= 0.0 {
        let (gu, dgu) = log_student_t_tail_and_dnu(-z_hi, nu);
        let (gl, dgl) = log_student_t_tail_and_dnu(-z_lo, nu);
        let l = log_diff_exp(gu, gl);
        let dl = (gu - l).exp() * dgu - (gl - l).exp() * dgl;
        (l, dl)
    } else if z_lo >= 0.0 {
        let (hl, dhl) = log_student_t_tail_and_dnu(z_lo, nu);
        let (hu, dhu) = log_student_t_tail_and_dnu(z_hi, nu);
        let l = log_diff_exp(hl, hu);
        let dl = (hl - l).exp() * dhl - (hu - l).exp() * dhu;
        (l, dl)
    } else {
        // z_lo < 0 < z_hi: F(z_hi) - F(z_lo) = 1 - S(z_hi) - F(z_lo)
        let (hu, dhu) = log_student_t_tail_and_dnu(z_hi, nu);
        let (gl, dgl) = log_student_t_tail_and_dnu(-z_lo, nu);
        let l = (-(hu.exp() + gl.exp())).ln_1p();
        let dl = -(hu - l).exp() * dhu - (gl - l).exp() * dgl;
        (l, dl)
    };
    let dl_dz_hi = (log_pdf_z(z_hi) - l).exp();
    let dl_dz_lo = -(log_pdf_z(z_lo) - l).exp();
    (l, dl_dz_lo, dl_dz_hi, dl_dnu)
}

// ---------------------------------------------------------------------------
// Stack-Allocated 5-Element Forward-Mode Dual Number (`Dual5`)
// ---------------------------------------------------------------------------

/// Fixed-capacity stack-allocated forward-mode dual number for up to `MAX_DIM = 5` parameters.
/// Enables exact, zero-allocation analytic gradients across all 5 RoBTT likelihood families
/// and 11 prior distributions in a single forward pass.
#[derive(Debug, Clone, Copy)]
pub struct Dual5 {
    pub val: f64,
    pub d: [f64; MAX_DIM],
}

impl Dual5 {
    #[inline]
    pub const fn constant(val: f64) -> Self {
        Self {
            val,
            d: [0.0; MAX_DIM],
        }
    }

    #[inline]
    pub fn var(val: f64, idx: usize) -> Self {
        let mut d = [0.0; MAX_DIM];
        d[idx] = 1.0;
        Self { val, d }
    }

    #[inline]
    pub fn scale(self, c: f64) -> Self {
        Self {
            val: self.val * c,
            d: [
                self.d[0] * c,
                self.d[1] * c,
                self.d[2] * c,
                self.d[3] * c,
                self.d[4] * c,
            ],
        }
    }

    #[inline]
    pub fn add_const(self, c: f64) -> Self {
        Self {
            val: self.val + c,
            d: self.d,
        }
    }

    #[inline]
    pub fn chain(self, val: f64, deriv: f64) -> Self {
        Self {
            val,
            d: [
                self.d[0] * deriv,
                self.d[1] * deriv,
                self.d[2] * deriv,
                self.d[3] * deriv,
                self.d[4] * deriv,
            ],
        }
    }

    #[inline]
    pub fn sq(self) -> Self {
        self.chain(self.val * self.val, 2.0 * self.val)
    }

    #[inline]
    pub fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        self.chain(s, 0.5 / s)
    }

    #[inline]
    pub fn exp(self) -> Self {
        let e = self.val.exp();
        self.chain(e, e)
    }

    #[inline]
    pub fn ln(self) -> Self {
        self.chain(self.val.ln(), 1.0 / self.val)
    }

    #[inline]
    pub fn ln_1p(self) -> Self {
        self.chain(self.val.ln_1p(), 1.0 / (1.0 + self.val))
    }

    #[inline]
    pub fn recip(self) -> Self {
        let inv = 1.0 / self.val;
        self.chain(inv, -inv * inv)
    }

    #[inline]
    pub fn ln_gamma(self) -> Self {
        self.chain(lgamma(self.val), digamma(self.val))
    }

    #[inline]
    pub fn sigmoid(self) -> Self {
        let s = if self.val >= 0.0 {
            1.0 / (1.0 + (-self.val).exp())
        } else {
            let e = self.val.exp();
            e / (1.0 + e)
        };
        self.chain(s, s * (1.0 - s))
    }

    #[inline]
    pub fn log_sigmoid(self) -> Self {
        let (val, s_neg) = if self.val >= 0.0 {
            let em = (-self.val).exp();
            (-em.ln_1p(), em / (1.0 + em))
        } else {
            let e = self.val.exp();
            (self.val - e.ln_1p(), 1.0 / (1.0 + e))
        };
        // d/du log(sigmoid(u)) = 1 - sigmoid(u) = sigmoid(-u)
        self.chain(val, s_neg)
    }

    #[inline]
    pub fn log1m_sigmoid(self) -> Self {
        let (val, s_pos) = if self.val >= 0.0 {
            let em = (-self.val).exp();
            (-self.val - em.ln_1p(), 1.0 / (1.0 + em))
        } else {
            let e = self.val.exp();
            (-e.ln_1p(), e / (1.0 + e))
        };
        // d/du log(1 - sigmoid(u)) = -sigmoid(u)
        self.chain(val, -s_pos)
    }

    /// Exact `ln Gamma((nu + 1)/2) - ln Gamma(nu/2) - 0.5 * ln(pi * nu)` as a `Dual5` of `nu`.
    #[inline]
    pub fn student_t_log_norm(nu: Self) -> Self {
        let v = 0.5 * nu.val;
        let val = if v >= 10.0 {
            -LN_SQRT_2PI + v * log1p_minus_x(0.5 / v) + stirling_corr(v + 0.5) - stirling_corr(v)
        } else {
            lgamma(v + 0.5) - lgamma(v) - 0.5 * (LN_PI + nu.val.ln())
        };
        let deriv = 0.5 * (digamma(v + 0.5) - digamma(v) - 1.0 / nu.val);
        nu.chain(val, deriv)
    }

    /// Exact `log1p_minus_x(u)` as `Dual5` with derivative `-u / (1 + u)`.
    #[inline]
    pub fn log1p_minus_x(self) -> Self {
        self.chain(log1p_minus_x(self.val), -self.val / (1.0 + self.val))
    }

    #[inline]
    pub fn is_finite_all(&self, dim: usize) -> bool {
        self.val.is_finite() && self.d[..dim].iter().all(|v| v.is_finite())
    }
}

impl Add for Dual5 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            val: self.val + rhs.val,
            d: [
                self.d[0] + rhs.d[0],
                self.d[1] + rhs.d[1],
                self.d[2] + rhs.d[2],
                self.d[3] + rhs.d[3],
                self.d[4] + rhs.d[4],
            ],
        }
    }
}

impl AddAssign for Dual5 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.val += rhs.val;
        for i in 0..MAX_DIM {
            self.d[i] += rhs.d[i];
        }
    }
}

impl Sub for Dual5 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            val: self.val - rhs.val,
            d: [
                self.d[0] - rhs.d[0],
                self.d[1] - rhs.d[1],
                self.d[2] - rhs.d[2],
                self.d[3] - rhs.d[3],
                self.d[4] - rhs.d[4],
            ],
        }
    }
}

impl SubAssign for Dual5 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.val -= rhs.val;
        for i in 0..MAX_DIM {
            self.d[i] -= rhs.d[i];
        }
    }
}

impl Mul for Dual5 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            val: self.val * rhs.val,
            d: [
                self.val * rhs.d[0] + self.d[0] * rhs.val,
                self.val * rhs.d[1] + self.d[1] * rhs.val,
                self.val * rhs.d[2] + self.d[2] * rhs.val,
                self.val * rhs.d[3] + self.d[3] * rhs.val,
                self.val * rhs.d[4] + self.d[4] * rhs.val,
            ],
        }
    }
}

impl Div for Dual5 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = 1.0 / rhs.val;
        let inv2 = inv * inv;
        Self {
            val: self.val * inv,
            d: [
                (self.d[0] * rhs.val - self.val * rhs.d[0]) * inv2,
                (self.d[1] * rhs.val - self.val * rhs.d[1]) * inv2,
                (self.d[2] * rhs.val - self.val * rhs.d[2]) * inv2,
                (self.d[3] * rhs.val - self.val * rhs.d[3]) * inv2,
                (self.d[4] * rhs.val - self.val * rhs.d[4]) * inv2,
            ],
        }
    }
}

impl Neg for Dual5 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            val: -self.val,
            d: [-self.d[0], -self.d[1], -self.d[2], -self.d[3], -self.d[4]],
        }
    }
}
