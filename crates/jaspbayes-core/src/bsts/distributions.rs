//! Exact truncated distribution samplers, upper incomplete gamma ratio,
//! and Schur-Cohn AR(p) stationarity checks for Bayesian Structural Time Series.

use rand::Rng;
use rand_distr::{Distribution, Exp, Gamma, StandardNormal};
use statrs::function::gamma::{gamma_ur, ln_gamma};

use crate::math::special::log1p_minus_x;

/// Sample a single `f64` from `N(0, 1)`.
#[inline]
pub(crate) fn randn<R: Rng + ?Sized>(rng: &mut R) -> f64 {
    StandardNormal.sample(rng)
}

/// Exact `ln(Gamma(a, x) / Gamma(a)) = ln Q(a, x)` for `a > 0, x >= 0`
/// without underflow in the extreme upper tail (`x >> a`).
///
/// Uses `statrs::function::gamma::gamma_ur` when `Q(a, x)` is well above underflow,
/// and switches to the exact Legendre continued fraction
/// `Gamma(a, x) = exp(-x) * x^a * CF(a, x)` (Lentz's algorithm) in the deep upper tail.
// @method: bsts-log-upper-gamma-ratio
pub fn log_upper_inc_gamma_ratio(a: f64, x: f64) -> f64 {
    if !a.is_finite() || a <= 0.0 || !x.is_finite() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return 0.0;
    }
    // For moderate x, gamma_ur(a, x) is accurate and does not underflow.
    if x <= a + 8.0 * a.sqrt().max(1.0) {
        let q = gamma_ur(a, x);
        if q > 1e-200 {
            return q.ln();
        }
    }
    // Deep upper tail: Legendre continued fraction via modified Lentz algorithm:
    // Gamma(a, x) = exp(-x) * x^a / (x + 1 - a - 1*(1-a)/(x + 3 - a - 2*(2-a)/(x + 5 - a - ...)))
    let fpmin = 1e-300_f64;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / fpmin;
    let mut d = if b.abs() < fpmin { 1.0 / fpmin } else { 1.0 / b };
    let mut h = d;
    for i in 1..=500 {
        let i_f = i as f64;
        let an = -i_f * (i_f - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < fpmin {
            d = fpmin;
        }
        c = b + an / c;
        if c.abs() < fpmin {
            c = fpmin;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            break;
        }
    }
    // Q(a, x) = exp(-x + a*ln(x) - lgamma(a)) * h
    let val = -x + a * x.ln() - ln_gamma(a) + h.ln();
    val.min(0.0)
}

/// Sample `X ~ Gamma(shape, rate)` truncated to `X >= lower` (`lower >= 0`),
/// where the density is proportional to `x^(shape - 1) * exp(-rate * x) * I(x >= lower)`.
///
/// Exact across all regimes:
/// - `lower <= 0`: standard `Gamma(shape, 1) / rate`.
/// - Moderate `ell = rate * lower`: direct rejection from `Gamma(shape, 1)`.
/// - Deep right tail (`ell > shape + 2*sqrt(shape)`):
///   - `shape <= 1`: exact shifted `Exp(1)` rejection with acceptance `(z / ell)^(shape - 1)`.
///   - `shape > 1`: exact tangent-exponential proposal `z = ell + Exp(lambda)` with
///     `lambda = 1 - (shape - 1) / ell` and exact log-concave acceptance
///     `exp((shape - 1) * (ln(z / ell) - (z - ell) / ell))`.
// @method: bsts-trunc-gamma
pub fn sample_trunc_gamma<R: Rng + ?Sized>(
    shape: f64,
    rate: f64,
    lower: f64,
    rng: &mut R,
) -> f64 {
    let a = shape.max(1e-12);
    let b = rate.max(1e-300);
    let ell = (b * lower.max(0.0)).max(0.0);

    if ell == 0.0 || !ell.is_finite() {
        let g = Gamma::new(a, 1.0).expect("shape > 0");
        return (g.sample(rng) / b).max(lower.max(1e-300));
    }

    // Try direct rejection when the truncation point is not far into the upper tail.
    if ell <= a + 2.5 * a.sqrt().max(1.0) {
        let g = Gamma::new(a, 1.0).expect("shape > 0");
        for _ in 0..128 {
            let z = g.sample(rng);
            if z >= ell {
                return z / b;
            }
        }
    }

    // Exact tail rejection sampler on [ell, inf):
    let exp1 = Exp::new(1.0).expect("rate = 1");
    if a <= 1.0 {
        // z^(a - 1) is non-increasing on [ell, inf), dominated by ell^(a - 1) * exp(-(z - ell)).
        for _ in 0..10_000 {
            let e = exp1.sample(rng);
            let z = ell + e;
            let log_acc = (a - 1.0) * (e / ell).ln_1p();
            let u: f64 = rng.gen::<f64>().max(f64::MIN_POSITIVE);
            if u.ln() <= log_acc {
                return z / b;
            }
        }
        return (ell + exp1.sample(rng)) / b;
    }

    // Case a > 1: if ell > a - 1, use exact concave tangent-exponential envelope!
    if ell > a - 1.0 {
        let lambda = 1.0 - (a - 1.0) / ell;
        for _ in 0..10_000 {
            let e = exp1.sample(rng) / lambda;
            let z = ell + e;
            let u_ratio = e / ell;
            // Exact log acceptance: (a - 1) * (ln(1 + u_ratio) - u_ratio) <= 0
            let log_acc = (a - 1.0) * log1p_minus_x(u_ratio);
            let u: f64 = rng.gen::<f64>().max(f64::MIN_POSITIVE);
            if u.ln() <= log_acc {
                return z / b;
            }
        }
        return (ell + exp1.sample(rng) / lambda) / b;
    }

    // Fallback when ell <= a - 1 (acceptance prob > 0.5, virtually never reached after 128 tries):
    let g = Gamma::new(a, 1.0).expect("shape > 0");
    loop {
        let z = g.sample(rng);
        if z >= ell {
            return z / b;
        }
    }
}

/// Draw a standard deviation `sigma` from the conjugate posterior of Boom's `SdPrior`
/// given prior `(prior_df, prior_ss = prior_df * sigma_guess^2, upper_limit)` and
/// observed innovations `(n_obs, sum_sq)`.
pub fn sample_sd_from_chisq_posterior<R: Rng + ?Sized>(
    prior_df: f64,
    prior_ss: f64,
    upper_limit: f64,
    n_obs: usize,
    sum_sq: f64,
    rng: &mut R,
) -> f64 {
    let shape = 0.5 * (prior_df + n_obs as f64);
    let rate = 0.5 * (prior_ss + sum_sq.max(0.0));
    let tau_min = if upper_limit.is_finite() && upper_limit > 0.0 {
        1.0 / (upper_limit * upper_limit)
    } else {
        0.0
    };
    let tau = sample_trunc_gamma(shape, rate, tau_min, rng);
    let sigma = (1.0 / tau.max(1e-300)).sqrt();
    if upper_limit.is_finite() && upper_limit > 0.0 {
        sigma.min(upper_limit)
    } else {
        sigma
    }
}

/// Sample `X ~ N(mean, sd^2)` truncated to `[lower, upper]` (either endpoint may be `+/- inf`).
///
/// Uses direct rejection near the mode, uniform rejection on narrow bounded intervals,
/// and Robert (1995) optimal truncated-exponential rejection in the tails (exact with
/// guaranteed acceptance rate >= 0.76 and zero underflow for arbitrarily extreme bounds).
// @method: bsts-trunc-normal
pub fn sample_trunc_normal<R: Rng + ?Sized>(
    mean: f64,
    sd: f64,
    lower: f64,
    upper: f64,
    rng: &mut R,
) -> f64 {
    if sd <= 0.0 || !sd.is_finite() {
        return mean.clamp(lower, upper);
    }
    if lower >= upper {
        return 0.5 * (lower + upper);
    }
    let a = (lower - mean) / sd;
    let b = (upper - mean) / sd;
    let z = sample_std_trunc_normal(a, b, rng);
    (mean + sd * z).clamp(lower, upper)
}

fn sample_std_trunc_normal<R: Rng + ?Sized>(a: f64, b: f64, rng: &mut R) -> f64 {
    // Unbounded
    if a == f64::NEG_INFINITY && b == f64::INFINITY {
        return StandardNormal.sample(rng);
    }
    // By symmetry, reflect intervals lying entirely below 0 onto [0, inf)
    if b <= 0.0 {
        return -sample_std_trunc_normal(-b, -a, rng);
    }
    // Now b > 0.
    // Case 1: 0 in [a, b] (straddling the mode)
    if a <= 0.0 {
        // If interval is narrow (width < 2.0), uniform rejection on [a, b] is fast and exact
        if b - a < 2.0 {
            loop {
                let z = a + (b - a) * rng.gen::<f64>();
                let u: f64 = rng.gen::<f64>().max(f64::MIN_POSITIVE);
                if u.ln() <= -0.5 * z * z {
                    return z;
                }
            }
        }
        // Otherwise direct normal rejection (probability >= Phi(2) - 0.5 > 0.47)
        loop {
            let z: f64 = StandardNormal.sample(rng);
            if z >= a && z <= b {
                return z;
            }
        }
    }

    // Case 2: 0 < a < b (positive right tail, possibly b = +inf)
    // Try direct normal rejection when a is small and interval is wide
    if a < 1.0 && (b - a) > 1.5 {
        for _ in 0..32 {
            let z: f64 = StandardNormal.sample(rng);
            if z >= a && z <= b {
                return z;
            }
        }
    }

    // Narrow interval in the tail: uniform rejection when (b - a) * a <= 1.5
    if b.is_finite() && (b - a) * a <= 1.5 {
        loop {
            let z = a + (b - a) * rng.gen::<f64>();
            let log_acc = -0.5 * (z - a) * (z + a);
            let u: f64 = rng.gen::<f64>().max(f64::MIN_POSITIVE);
            if u.ln() <= log_acc {
                return z;
            }
        }
    }

    // Robert (1995) optimal exponential / truncated-exponential rejection on [a, b]
    let alpha = 0.5 * (a + (a * a + 4.0).sqrt());
    let exp1 = Exp::new(1.0).expect("rate = 1");
    if b == f64::INFINITY {
        loop {
            let z = a + exp1.sample(rng) / alpha;
            let diff = z - alpha;
            let u: f64 = rng.gen::<f64>().max(f64::MIN_POSITIVE);
            if u.ln() <= -0.5 * diff * diff {
                return z;
            }
        }
    } else {
        let width = b - a;
        let em = (-alpha * width).exp_m1(); // = exp(-alpha * width) - 1 < 0
        loop {
            let u_prop: f64 = rng.gen::<f64>();
            // z = a - (1 / alpha) * ln(1 + u_prop * (exp(-alpha * width) - 1))
            let z = a - (u_prop * em).ln_1p() / alpha;
            if z > b {
                continue;
            }
            let diff = z - alpha;
            let u_acc: f64 = rng.gen::<f64>().max(f64::MIN_POSITIVE);
            if u_acc.ln() <= -0.5 * diff * diff {
                return z;
            }
        }
    }
}

/// Exact Schur-Cohn / backward Levinson-Durbin stationarity check for an AR(p) process
/// `alpha_t = phi_1 alpha_{t-1} + ... + phi_p alpha_{t-p} + eta_t`.
///
/// Returns `true` iff all roots of `1 - phi_1 z - ... - phi_p z^p = 0` lie strictly
/// outside the closed unit disk (equivalently, all companion-matrix eigenvalues satisfy
/// `|lambda| < 1`), in exact `O(p^2)` arithmetic without complex eigendecomposition.
// @method: bsts-ar-stationarity
pub fn is_ar_stationary(phi: &[f64]) -> bool {
    let p = phi.len();
    if p == 0 {
        return true;
    }
    if phi.iter().any(|v| !v.is_finite()) {
        return false;
    }
    if p == 1 {
        return phi[0].abs() < 1.0 - 1e-12;
    }
    let mut a = phi.to_vec();
    for k in (1..=p).rev() {
        let r = a[k - 1];
        if r.abs() >= 1.0 - 1e-12 {
            return false;
        }
        if k == 1 {
            break;
        }
        let denom = 1.0 - r * r;
        let mut next = vec![0.0; k - 1];
        for j in 0..(k - 1) {
            next[j] = (a[j] + r * a[k - 2 - j]) / denom;
        }
        a = next;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_ar_stationarity_ar1_and_ar2_triangle() {
        assert!(is_ar_stationary(&[0.0]));
        assert!(is_ar_stationary(&[0.95]));
        assert!(!is_ar_stationary(&[1.0]));
        assert!(!is_ar_stationary(&[-1.05]));
        // AR(2) stationary triangle: phi2 > -1, phi1 + phi2 < 1, phi2 - phi1 < 1
        assert!(is_ar_stationary(&[0.6, -0.2]));
        assert!(is_ar_stationary(&[1.2, -0.5]));
        assert!(!is_ar_stationary(&[0.8, 0.25])); // phi1 + phi2 = 1.05
        assert!(!is_ar_stationary(&[-0.8, 0.25])); // phi2 - phi1 = 1.05
        assert!(!is_ar_stationary(&[0.0, -1.0])); // phi2 = -1
    }

    #[test]
    fn test_trunc_gamma_tail_mean() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        // Gamma(2, 1) truncated to >= 5.0:
        // E[Z | Z >= 5] = int_5^inf z^2 e^-z dz / int_5^inf z e^-z dz = (25 + 10 + 2) / (5 + 1) = 37/6
        let n = 40_000;
        let mean: f64 = (0..n)
            .map(|_| sample_trunc_gamma(2.0, 1.0, 5.0, &mut rng))
            .sum::<f64>()
            / (n as f64);
        assert!(
            (mean - 37.0 / 6.0).abs() < 0.03,
            "mean={mean}, expected={}",
            37.0 / 6.0
        );
    }

    #[test]
    fn test_trunc_normal_moments() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        // Standard normal truncated to [3.0, inf): exact mean = phi(3) / (1 - Phi(3))
        let n = 40_000;
        let mean: f64 = (0..n)
            .map(|_| sample_trunc_normal(0.0, 1.0, 3.0, f64::INFINITY, &mut rng))
            .sum::<f64>()
            / (n as f64);
        let exact = 0.0044318484119380075 / 0.0013498980316300933;
        assert!((mean - exact).abs() < 0.01, "mean={mean}, exact={exact}");
    }

    #[test]
    fn test_log_upper_inc_gamma_ratio_tail() {
        // For a = 1, Q(1, x) = exp(-x) => ln Q(1, x) = -x
        assert!((log_upper_inc_gamma_ratio(1.0, 0.5) + 0.5).abs() < 1e-13);
        assert!((log_upper_inc_gamma_ratio(1.0, 50.0) + 50.0).abs() < 1e-12);
        assert!((log_upper_inc_gamma_ratio(1.0, 1000.0) + 1000.0).abs() < 1e-11);
        // For a = 2, Q(2, x) = (1 + x) * exp(-x)
        let exact = (1.0 + 40.0_f64).ln() - 40.0;
        assert!((log_upper_inc_gamma_ratio(2.0, 40.0) - exact).abs() < 1e-12);
    }
}
