//! GLM likelihood families and link functions for Bayesian Generalized Linear Mixed Models (BGLMM).
//!
//! Covers all 8 families and all valid link combinations exposed by JASP's `jaspMixedModels`
//! (`MixedModelsBLMM` and `MixedModelsBGLMM`), with exact pointwise log-likelihoods and
//! exact analytic first derivatives with respect to the linear predictor `eta` and auxiliary
//! dispersion parameter `aux`.

use serde::{Deserialize, Serialize};
use statrs::function::erf::erfc;
use statrs::function::gamma::{digamma, ln_gamma};
use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::error::{BfError, Result};
use crate::math::special::log_ndtr;

/// Supported BGLMM/BLMM response distributions (exact match to JASP `MixedModelsBGLMM.qml`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Family {
    Gaussian,
    Bernoulli,
    Binomial,
    Poisson,
    NegativeBinomial,
    Gamma,
    InverseGaussian,
    Beta,
}

/// Supported link functions (exact match to JASP `MixedModelsBGLMM.qml`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Link {
    Identity,
    Log,
    Inverse,
    Sqrt,
    Logit,
    Probit,
    Cauchit,
    Cloglog,
}

impl Family {
    /// Default link function used by JASP for this family.
    pub fn default_link(self) -> Link {
        match self {
            Family::Gaussian => Link::Identity,
            Family::Bernoulli | Family::Binomial | Family::Beta => Link::Logit,
            Family::Poisson
            | Family::NegativeBinomial
            | Family::Gamma
            | Family::InverseGaussian => Link::Log,
        }
    }

    /// Whether this family has a positive auxiliary dispersion parameter (`aux`):
    /// - `Gaussian`: residual SD `sigma`
    /// - `NegativeBinomial`: reciprocal dispersion `phi` (`Var = mu + mu^2 / phi`)
    /// - `Gamma`: shape `alpha` (`Var = mu^2 / alpha`)
    /// - `InverseGaussian`: shape `lambda` (`Var = mu^3 / lambda`)
    /// - `Beta`: precision `phi` (`a = mu * phi, b = (1 - mu) * phi`)
    pub fn has_aux(self) -> bool {
        matches!(
            self,
            Family::Gaussian
                | Family::NegativeBinomial
                | Family::Gamma
                | Family::InverseGaussian
                | Family::Beta
        )
    }

    /// Whether `rstanarm`'s `decov` random-effects covariance scales `theta_L` by `aux`.
    ///
    /// Matches `rstanarm` (`continuous.stan` / `count.stan` / `bernoulli.stan` / `binomial.stan`):
    /// families with an auxiliary dispersion parameter pass `aux` as the dispersion scale in
    /// `make_theta_L`; families without `aux` pass `1.0`.
    pub fn decov_uses_aux(self) -> bool {
        self.has_aux()
    }

    /// Validate that `(self, link)` is an allowed JASP family/link combination.
    pub fn validate_link(self, link: Link) -> Result<()> {
        let ok = match self {
            Family::Bernoulli | Family::Binomial => matches!(
                link,
                Link::Logit | Link::Probit | Link::Cauchit | Link::Cloglog | Link::Log
            ),
            Family::Gaussian | Family::Gamma | Family::InverseGaussian => {
                matches!(link, Link::Identity | Link::Log | Link::Inverse)
            }
            Family::Poisson | Family::NegativeBinomial => {
                matches!(link, Link::Identity | Link::Log | Link::Sqrt)
            }
            Family::Beta => matches!(
                link,
                Link::Logit | Link::Probit | Link::Cauchit | Link::Cloglog
            ),
        };
        if ok {
            Ok(())
        } else {
            Err(BfError::InvalidInput(format!(
                "Link {:?} is not supported for family {:?}",
                link, self
            )))
        }
    }

    /// Parse JASP family string (e.g. `"gaussian"`, `"bernoulli"`, `"negativeBinomial"`, `"inverseGaussian"`).
    pub fn from_str_jasp(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "gaussian" | "normal" => Ok(Family::Gaussian),
            "bernoulli" => Ok(Family::Bernoulli),
            "binomial" => Ok(Family::Binomial),
            "poisson" => Ok(Family::Poisson),
            "negativebinomial" | "neg_binomial_2" | "negbinomial" | "nb" => {
                Ok(Family::NegativeBinomial)
            }
            "gamma" => Ok(Family::Gamma),
            "inversegaussian" | "inverse_gaussian" | "inverse.gaussian" => {
                Ok(Family::InverseGaussian)
            }
            "beta" => Ok(Family::Beta),
            _ => Err(BfError::InvalidInput(format!("Unknown BGLMM family '{s}'"))),
        }
    }
}

impl Link {
    /// Parse JASP link string.
    pub fn from_str_jasp(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "identity" => Ok(Link::Identity),
            "log" => Ok(Link::Log),
            "inverse" => Ok(Link::Inverse),
            "sqrt" => Ok(Link::Sqrt),
            "logit" => Ok(Link::Logit),
            "probit" => Ok(Link::Probit),
            "cauchit" => Ok(Link::Cauchit),
            "cloglog" => Ok(Link::Cloglog),
            _ => Err(BfError::InvalidInput(format!("Unknown BGLMM link '{s}'"))),
        }
    }

    /// Inverse link `mu = g^{-1}(eta)` (used for response-scale marginal means and predictions).
    #[inline]
    pub fn inverse_link(self, eta: f64) -> f64 {
        match self {
            Link::Identity => eta,
            Link::Log => eta.exp(),
            Link::Inverse => 1.0 / eta,
            Link::Sqrt => eta * eta,
            Link::Logit => logistic(eta),
            Link::Probit => norm_cdf(eta),
            Link::Cauchit => 0.5 + eta.atan() / PI,
            Link::Cloglog => {
                let e = eta.exp();
                if e > 700.0 {
                    1.0
                } else {
                    -(-e).exp_m1()
                }
            }
        }
    }

    /// Forward link `eta = g(mu)` (used for safe starting values).
    #[inline]
    pub fn forward_link(self, mu: f64) -> f64 {
        match self {
            Link::Identity => mu,
            Link::Log => mu.max(1e-12).ln(),
            Link::Inverse => 1.0 / mu.max(1e-12),
            Link::Sqrt => mu.max(1e-12).sqrt(),
            Link::Logit => {
                let p = mu.clamp(1e-6, 1.0 - 1e-6);
                (p / (1.0 - p)).ln()
            }
            Link::Probit => {
                let p = mu.clamp(1e-6, 1.0 - 1e-6);
                statrs::distribution::ContinuousCDF::inverse_cdf(
                    &statrs::distribution::Normal::new(0.0, 1.0).unwrap(),
                    p,
                )
            }
            Link::Cauchit => {
                let p = mu.clamp(1e-6, 1.0 - 1e-6);
                (PI * (p - 0.5)).tan()
            }
            Link::Cloglog => {
                let p = mu.clamp(1e-6, 1.0 - 1e-6);
                (-(1.0 - p).ln()).ln()
            }
        }
    }

    /// Evaluate `(mu, 1 - mu, dmu/deta)` for unit-interval links `(0, 1)` with tail stability.
    /// Returns `None` if `mu` leaves the valid open interval `(0, 1)`.
    #[inline]
    fn eval_prob_link(self, eta: f64) -> Option<(f64, f64, f64)> {
        match self {
            Link::Logit => {
                let mu = logistic(eta);
                let one_m = logistic(-eta);
                Some((mu, one_m, mu * one_m))
            }
            Link::Probit => {
                let mu = norm_cdf(eta);
                let one_m = norm_cdf(-eta);
                let pdf = norm_pdf(eta);
                Some((mu, one_m, pdf))
            }
            Link::Cauchit => {
                // Use atan(1/|eta|)/pi for large |eta| to preserve precision in the tails.
                let (mu, one_m) = if eta >= 0.0 {
                    let tail = if eta > 1.0 {
                        (1.0 / eta).atan() / PI
                    } else {
                        0.5 - eta.atan() / PI
                    };
                    (1.0 - tail, tail)
                } else {
                    let a = -eta;
                    let tail = if a > 1.0 {
                        (1.0 / a).atan() / PI
                    } else {
                        0.5 - a.atan() / PI
                    };
                    (tail, 1.0 - tail)
                };
                let dmu = 1.0 / (PI * (1.0 + eta * eta));
                Some((mu, one_m, dmu))
            }
            Link::Cloglog => {
                if eta > 36.0 {
                    // exp(-exp(eta)) underflows to 0
                    return None;
                }
                let e = eta.exp();
                let one_m = (-e).exp();
                let mu = -(-e).exp_m1();
                if mu <= 0.0 || one_m <= 0.0 {
                    return None;
                }
                let dmu = e * one_m;
                Some((mu, one_m, dmu))
            }
            Link::Log => {
                if eta >= 0.0 {
                    return None;
                }
                let mu = eta.exp();
                let one_m = -eta.exp_m1();
                if mu <= 0.0 || one_m <= 0.0 {
                    return None;
                }
                Some((mu, one_m, mu))
            }
            _ => None,
        }
    }

    /// Evaluate `(mu, dmu/deta)` for positive-mean links `(0, +inf)`.
    /// Returns `None` if `eta` maps outside `(0, +inf)`.
    #[inline]
    fn eval_pos_link(self, eta: f64) -> Option<(f64, f64)> {
        match self {
            Link::Log => {
                if eta > 300.0 || eta < -300.0 {
                    return None;
                }
                let mu = eta.exp();
                Some((mu, mu))
            }
            Link::Identity => {
                if eta <= 0.0 {
                    return None;
                }
                Some((eta, 1.0))
            }
            Link::Inverse => {
                if eta <= 0.0 {
                    return None;
                }
                let mu = 1.0 / eta;
                Some((mu, -mu * mu))
            }
            Link::Sqrt => {
                if eta <= 0.0 {
                    return None;
                }
                Some((eta * eta, 2.0 * eta))
            }
            _ => None,
        }
    }
}

/// Observation-level log-likelihood and derivatives `(log_lik, d_ll/d_eta, d_ll/d_aux)`.
#[derive(Debug, Clone, Copy)]
pub struct ObsEval {
    pub log_lik: f64,
    pub d_eta: f64,
    pub d_aux: f64,
}

/// Evaluate pointwise log-likelihood and analytic derivatives for one observation.
///
/// Conventions:
/// - `y`: response value (`0.0`/`1.0` for `Bernoulli`; number of successes `k` for `Binomial`;
///   integer count for `Poisson`/`NegativeBinomial`; `> 0` for `Gamma`/`InverseGaussian`;
///   `(0, 1)` for `Beta`).
/// - `trials`: number of trials `n` for `Binomial` (ignored by other families).
/// - `aux`: positive dispersion parameter (ignored if `!family.has_aux()`).
///
/// Returns `None` if parameters leave the valid numerical domain (clean HMC rejection).
// @method: mixed-eval-obs
#[inline]
pub fn eval_obs(
    family: Family,
    link: Link,
    y: f64,
    trials: f64,
    eta: f64,
    aux: f64,
) -> Option<ObsEval> {
    if !eta.is_finite() {
        return None;
    }
    if family.has_aux() && (!aux.is_finite() || aux <= 0.0) {
        return None;
    }

    let res = match family {
        Family::Gaussian => {
            let (mu, dmu) = match link {
                Link::Identity => (eta, 1.0),
                Link::Log => {
                    if eta.abs() > 300.0 {
                        return None;
                    }
                    let m = eta.exp();
                    (m, m)
                }
                Link::Inverse => {
                    if eta.abs() < 1e-12 {
                        return None;
                    }
                    let m = 1.0 / eta;
                    (m, -m * m)
                }
                _ => return None,
            };
            let sigma = aux;
            let inv_s2 = 1.0 / (sigma * sigma);
            let resid = y - mu;
            let r2 = resid * resid;
            let ll = -0.5 * (2.0 * PI).ln() - sigma.ln() - 0.5 * r2 * inv_s2;
            let d_mu = resid * inv_s2;
            let d_sigma = -1.0 / sigma + r2 * inv_s2 / sigma;
            ObsEval {
                log_lik: ll,
                d_eta: d_mu * dmu,
                d_aux: d_sigma,
            }
        }

        Family::Bernoulli => eval_binomial_obs(link, y, 1.0, eta, 0.0)?,

        Family::Binomial => {
            let log_binom =
                ln_gamma(trials + 1.0) - ln_gamma(y + 1.0) - ln_gamma((trials - y).max(0.0) + 1.0);
            eval_binomial_obs(link, y, trials, eta, log_binom)?
        }

        Family::Poisson => {
            let log_fact = ln_gamma(y + 1.0);
            if link == Link::Log {
                if eta > 300.0 || eta < -300.0 {
                    return None;
                }
                let mu = eta.exp();
                ObsEval {
                    log_lik: y * eta - mu - log_fact,
                    d_eta: y - mu,
                    d_aux: 0.0,
                }
            } else {
                let (mu, dmu) = link.eval_pos_link(eta)?;
                let ll = if y > 0.0 {
                    y * mu.ln() - mu - log_fact
                } else {
                    -mu
                };
                let d_mu = y / mu - 1.0;
                ObsEval {
                    log_lik: ll,
                    d_eta: d_mu * dmu,
                    d_aux: 0.0,
                }
            }
        }

        Family::NegativeBinomial => {
            let phi = aux;
            let (mu, dmu) = link.eval_pos_link(eta)?;
            let denom = phi + mu;
            let log_p = if mu < phi {
                -(mu / phi).ln_1p()
            } else {
                (phi / denom).ln()
            };
            let log_q = if phi < mu {
                -(phi / mu).ln_1p()
            } else {
                (mu / denom).ln()
            };
            let ll = ln_gamma(y + phi) - ln_gamma(phi) - ln_gamma(y + 1.0)
                + phi * log_p
                + if y > 0.0 { y * log_q } else { 0.0 };
            let d_eta = if link == Link::Log {
                phi * (y - mu) / denom
            } else {
                (phi * (y - mu) / (mu * denom)) * dmu
            };
            // Exact cancellation-free identity: 1 - (y + phi)/(phi + mu) == (mu - y)/(phi + mu)
            let d_phi = digamma(y + phi) - digamma(phi) + log_p + (mu - y) / denom;
            ObsEval {
                log_lik: ll,
                d_eta,
                d_aux: d_phi,
            }
        }

        Family::Gamma => {
            let alpha = aux;
            let (mu, dmu) = link.eval_pos_link(eta)?;
            let ll = alpha * (alpha.ln() - mu.ln()) - ln_gamma(alpha) + (alpha - 1.0) * y.ln()
                - alpha * y / mu;
            let d_eta = if link == Link::Log {
                alpha * (y / mu - 1.0)
            } else {
                (alpha * (y - mu) / (mu * mu)) * dmu
            };
            let d_alpha = alpha.ln() - mu.ln() + 1.0 - digamma(alpha) + y.ln() - y / mu;
            ObsEval {
                log_lik: ll,
                d_eta,
                d_aux: d_alpha,
            }
        }

        Family::InverseGaussian => {
            let lambda = aux;
            let (mu, dmu) = link.eval_pos_link(eta)?;
            let diff = y - mu;
            let mu2 = mu * mu;
            let ll = 0.5 * (lambda.ln() - (2.0 * PI).ln() - 3.0 * y.ln())
                - lambda * diff * diff / (2.0 * mu2 * y);
            let d_mu = lambda * diff / (mu2 * mu);
            let d_lambda = 0.5 / lambda - diff * diff / (2.0 * mu2 * y);
            ObsEval {
                log_lik: ll,
                d_eta: d_mu * dmu,
                d_aux: d_lambda,
            }
        }

        Family::Beta => {
            let phi = aux;
            let (mu, one_m, dmu) = link.eval_prob_link(eta)?;
            let a = mu * phi;
            let b = one_m * phi;
            if a <= 1e-12 || b <= 1e-12 {
                return None;
            }
            let log_y = y.ln();
            let log_1my = (1.0 - y).ln();
            let ll =
                ln_gamma(phi) - ln_gamma(a) - ln_gamma(b) + (a - 1.0) * log_y + (b - 1.0) * log_1my;
            let dg_a = digamma(a);
            let dg_b = digamma(b);
            let d_mu = phi * (log_y - log_1my - dg_a + dg_b);
            let d_phi = digamma(phi) - mu * dg_a - one_m * dg_b + mu * log_y + one_m * log_1my;
            ObsEval {
                log_lik: ll,
                d_eta: d_mu * dmu,
                d_aux: d_phi,
            }
        }
    };

    if res.log_lik.is_finite() && res.d_eta.is_finite() && res.d_aux.is_finite() {
        Some(res)
    } else {
        None
    }
}

// @method: mixed-eval-binomial
#[inline]
fn eval_binomial_obs(link: Link, k: f64, n: f64, eta: f64, log_binom: f64) -> Option<ObsEval> {
    match link {
        Link::Logit => {
            let sp = softplus(eta);
            let p = logistic(eta);
            let ll = log_binom + k * eta - n * sp;
            let d_eta = k - n * p;
            Some(ObsEval {
                log_lik: ll,
                d_eta,
                d_aux: 0.0,
            })
        }
        Link::Probit => {
            let log_p = log_ndtr(eta);
            let log_1mp = log_ndtr(-eta);
            let fail = n - k;
            let mut ll = log_binom;
            let mut d_eta = 0.0;
            if k > 0.0 {
                ll += k * log_p;
                d_eta += k * inv_mills_norm(eta);
            }
            if fail > 0.0 {
                ll += fail * log_1mp;
                d_eta -= fail * inv_mills_norm(-eta);
            }
            Some(ObsEval {
                log_lik: ll,
                d_eta,
                d_aux: 0.0,
            })
        }
        Link::Cloglog => {
            if eta > 36.0 {
                return None;
            }
            let e = eta.exp();
            let log_1mp = -e;
            let fail = n - k;
            let mut ll = log_binom;
            let mut d_eta = 0.0;
            if k > 0.0 {
                // log(1 - exp(-e))
                let log_p = if e < 1e-7 {
                    eta - 0.5 * e + e * e / 24.0
                } else {
                    (-(-e).exp_m1()).ln()
                };
                ll += k * log_p;
                // d/deta log(1 - exp(-e)) = e * exp(-e) / (1 - exp(-e)) = e / expm1(e)
                let ratio = if e < 1e-7 {
                    1.0 - 0.5 * e + e * e / 12.0
                } else {
                    e / e.exp_m1()
                };
                d_eta += k * ratio;
            }
            if fail > 0.0 {
                ll += fail * log_1mp;
                d_eta -= fail * e;
            }
            Some(ObsEval {
                log_lik: ll,
                d_eta,
                d_aux: 0.0,
            })
        }
        Link::Cauchit | Link::Log => {
            let (mu, one_m, dmu) = link.eval_prob_link(eta)?;
            let fail = n - k;
            let mut ll = log_binom;
            let mut d_mu = 0.0;
            if k > 0.0 {
                if mu <= 0.0 {
                    return None;
                }
                ll += k * mu.ln();
                d_mu += k / mu;
            }
            if fail > 0.0 {
                if one_m <= 0.0 {
                    return None;
                }
                ll += fail * one_m.ln();
                d_mu -= fail / one_m;
            }
            Some(ObsEval {
                log_lik: ll,
                d_eta: d_mu * dmu,
                d_aux: 0.0,
            })
        }
        _ => None,
    }
}

#[inline]
pub fn logistic(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

#[inline]
fn log_norm_pdf(x: f64) -> f64 {
    -0.5 * (2.0 * PI).ln() - 0.5 * x * x
}

#[inline]
fn norm_cdf(x: f64) -> f64 {
    0.5 * erfc(-x * FRAC_1_SQRT_2)
}

/// Cancellation-free inverse Mills ratio `phi(x) / Phi(x)` across all `x in R`.
/// Smooth everywhere (no discontinuity at `x = -8`) and avoids `log_pdf - log_ndtr`
/// cancellation for deep left-tail `x < -35`.
#[inline]
fn inv_mills_norm(x: f64) -> f64 {
    if x >= -35.0 {
        (log_norm_pdf(x) - log_ndtr(x)).exp()
    } else {
        let ax = -x;
        let inv2 = 1.0 / (ax * ax);
        let series = 1.0 - inv2 * (1.0 - inv2 * (3.0 - inv2 * (15.0 - inv2 * 105.0)));
        ax / series
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_fd(family: Family, link: Link, y: f64, trials: f64, eta: f64, aux: f64) {
        let eps = 1e-6;
        let ev = eval_obs(family, link, y, trials, eta, aux).expect("eval_obs failed");
        let ep = eval_obs(family, link, y, trials, eta + eps, aux).unwrap();
        let em = eval_obs(family, link, y, trials, eta - eps, aux).unwrap();
        let fd_eta = (ep.log_lik - em.log_lik) / (2.0 * eps);
        let denom_eta = fd_eta.abs().max(1.0);
        assert!(
            (ev.d_eta - fd_eta).abs() / denom_eta < 1e-6,
            "d_eta mismatch for ({:?}, {:?}): analytic={}, fd={}",
            family,
            link,
            ev.d_eta,
            fd_eta
        );
        if family.has_aux() {
            let ap = eval_obs(family, link, y, trials, eta, aux + eps).unwrap();
            let am = eval_obs(family, link, y, trials, eta, aux - eps).unwrap();
            let fd_aux = (ap.log_lik - am.log_lik) / (2.0 * eps);
            let denom_aux = fd_aux.abs().max(1.0);
            assert!(
                (ev.d_aux - fd_aux).abs() / denom_aux < 1e-6,
                "d_aux mismatch for ({:?}, {:?}): analytic={}, fd={}",
                family,
                link,
                ev.d_aux,
                fd_aux
            );
        }
    }

    #[test]
    fn all_families_and_links_match_finite_differences() {
        // Gaussian
        for &l in &[Link::Identity, Link::Log, Link::Inverse] {
            check_fd(Family::Gaussian, l, 2.3, 1.0, 0.7, 1.4);
        }
        // Bernoulli
        for &l in &[
            Link::Logit,
            Link::Probit,
            Link::Cauchit,
            Link::Cloglog,
            Link::Log,
        ] {
            let eta = if l == Link::Log { -0.8 } else { 0.4 };
            check_fd(Family::Bernoulli, l, 1.0, 1.0, eta, 1.0);
            check_fd(Family::Bernoulli, l, 0.0, 1.0, eta, 1.0);
        }
        // Binomial
        for &l in &[
            Link::Logit,
            Link::Probit,
            Link::Cauchit,
            Link::Cloglog,
            Link::Log,
        ] {
            let eta = if l == Link::Log { -0.6 } else { -0.3 };
            check_fd(Family::Binomial, l, 3.0, 10.0, eta, 1.0);
        }
        // Poisson
        for &l in &[Link::Log, Link::Identity, Link::Sqrt] {
            check_fd(Family::Poisson, l, 4.0, 1.0, 1.2, 1.0);
            check_fd(Family::Poisson, l, 0.0, 1.0, 1.2, 1.0);
        }
        // NegativeBinomial
        for &l in &[Link::Log, Link::Identity, Link::Sqrt] {
            check_fd(Family::NegativeBinomial, l, 5.0, 1.0, 1.1, 2.3);
            check_fd(Family::NegativeBinomial, l, 0.0, 1.0, 1.1, 2.3);
        }
        // Gamma
        for &l in &[Link::Log, Link::Identity, Link::Inverse] {
            check_fd(Family::Gamma, l, 1.8, 1.0, 0.6, 3.1);
        }
        // InverseGaussian
        for &l in &[Link::Log, Link::Identity, Link::Inverse] {
            check_fd(Family::InverseGaussian, l, 1.4, 1.0, 0.8, 2.7);
        }
        // Beta
        for &l in &[Link::Logit, Link::Probit, Link::Cauchit, Link::Cloglog] {
            check_fd(Family::Beta, l, 0.37, 1.0, -0.4, 4.5);
        }
    }
}
