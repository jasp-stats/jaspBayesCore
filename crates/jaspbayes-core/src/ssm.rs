//! Bayesian State-Space Model for Acceptance Sampling (`jaspAcceptanceSampling::BayesianSSMforAS`).
//!
//! Pure-Rust implementation matching JASP's `simple.stan` / `complex.stan` and
//! `inst/include/mixture_transport.hpp`, powered by:
//! - Exact double-precision `normal_mixture_transport` (regular + broad jump Gaussian mixture)
//!   with exact implicit-function partial derivatives (`d eta / d z` and `d eta / d sigma`).
//! - Hand-derived reverse-mode analytic gradients in O(T * (1 + K)) with zero per-step heap allocations.
//! - Parallel multi-chain `nuts-rs` Hamiltonian Monte Carlo (NUTS with diagonal mass matrix
//!   adaptation and dual-averaging step-size control, matching Stan's default `diag_e` sampler).
//! - Cooperative cancellation (checked both per transition AND inside deep leapfrog trees) and
//!   throttled live progress callbacks.

use std::collections::HashMap;
use std::f64::consts::FRAC_1_SQRT_2;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use nuts_rs::{
    Chain, CpuLogpFunc, CpuMath, CpuMathError, DiagNutsSettings, HasDims, LogpError, Settings,
};
use rand::SeedableRng as RandSeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Binomial, Distribution};
use rayon::prelude::*;
// Note: Rust's `f64::erf`/`f64::erfc` are still unstable (`float_erf`). Using pure-Rust `libm`
// avoids a ~1e-10 accuracy gap in `statrs 0.18`'s `erf_impl` on [0.5, 2.25] and can be switched
// directly to `std` once `f64::{erf, erfc}` stabilize.
use libm::{erf, erfc};
use thiserror::Error;

use crate::error::{BfError, Result};
use crate::mixed::ProgressCallback;

/// Fixed jump mixture constants matching `simple.stan` and `complex.stan`.
pub const SSM_JUMP_PROBABILITY: f64 = 0.05;
pub const SSM_JUMP_EXTRA_SD: f64 = 1.5;

const LOG_SQRT_2PI: f64 = 0.918_938_533_204_672_7;
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;

// ---------------------------------------------------------------------------
// Exact Normal-Mixture Distributional Transport (`mixture_transport.hpp`)
// ---------------------------------------------------------------------------

#[inline]
fn logadd(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    if !m.is_finite() {
        return m;
    }
    m + (a.min(b) - m).exp().ln_1p()
}

#[inline]
fn logphi(a: f64) -> f64 {
    -0.5 * a * a - LOG_SQRT_2PI
}

// @method: ssm-logsurv
#[inline]
fn logsurv(a: f64) -> f64 {
    // Valid for a >= 0. `erfc` avoids catastrophic subtraction from 1; for a >= 26
    // the alternating Mills asymptotic series matches double precision with < 1 ULP error.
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
    logphi(a) - a.ln() + series.ln()
}

/// Output of the exact normal-mixture distributional transport `z -> eta`.
#[derive(Debug, Clone, Copy)]
pub struct TransportResult {
    pub value: f64,
    pub dz: f64,
    pub dsigma: f64,
}

#[inline]
fn fast_norm_isf(p: f64) -> f64 {
    // Abramowitz & Stegun 26.2.23 rational approximation for Phi^{-1}(1 - p), p in (0, 0.5].
    // Max error < 4.5e-4; used strictly as a fast (~6 ns) Newton initial guess.
    let t = (-2.0 * p.ln()).sqrt();
    t - (2.515_517 + t * (0.802_853 + t * 0.010_328))
        / (1.0 + t * (1.432_788 + t * (0.189_269 + t * 0.001_308)))
}

/// Precomputed per-`sigma` constants hoisted outside the per-lot transport loop.
#[derive(Debug, Clone, Copy)]
struct TransportContext {
    sigma: f64,
    broad: f64,
    q: f64,
    omq: f64,
    extra: f64,
    inv_sigma: f64,
    inv_broad: f64,
    inv_sigma_rt2: f64,
    inv_broad_rt2: f64,
    omq_inv_s: f64,
    q_inv_b: f64,
    slope0: f64,
    sigma_over_broad2: f64,
    lq: f64,
    lr: f64,
    ln_sigma: f64,
    ln_broad: f64,
}

impl TransportContext {
    #[inline]
    fn new(sigma: f64, q: f64, extra: f64) -> std::result::Result<Self, SsmEvalError> {
        if !sigma.is_finite()
            || sigma <= 0.0
            || !(0.0..=1.0).contains(&q)
            || !extra.is_finite()
            || extra < 0.0
        {
            return Err(SsmEvalError::DomainError);
        }
        let broad = sigma.hypot(extra);
        let omq = 1.0 - q;
        let inv_sigma = 1.0 / sigma;
        let inv_broad = 1.0 / broad;
        let omq_inv_s = omq * inv_sigma;
        let q_inv_b = q * inv_broad;
        Ok(Self {
            sigma,
            broad,
            q,
            omq,
            extra,
            inv_sigma,
            inv_broad,
            inv_sigma_rt2: inv_sigma * FRAC_1_SQRT_2,
            inv_broad_rt2: inv_broad * FRAC_1_SQRT_2,
            omq_inv_s,
            q_inv_b,
            slope0: 1.0 / (omq_inv_s + q_inv_b),
            sigma_over_broad2: sigma * inv_broad * inv_broad,
            lq: if q > 0.0 { q.ln() } else { f64::NEG_INFINITY },
            lr: if q < 1.0 { (-q).ln_1p() } else { f64::NEG_INFINITY },
            ln_sigma: sigma.ln(),
            ln_broad: broad.ln(),
        })
    }

    #[inline]
    fn evaluate(&self, z: f64) -> std::result::Result<TransportResult, SsmEvalError> {
        if !z.is_finite() {
            return Err(SsmEvalError::DomainError);
        }
        if self.q == 0.0 || self.extra == 0.0 {
            return Ok(TransportResult {
                value: self.sigma * z,
                dz: self.sigma,
                dsigma: z,
            });
        }
        if self.q == 1.0 {
            return Ok(TransportResult {
                value: self.broad * z,
                dz: self.broad,
                dsigma: z * self.sigma * self.inv_broad,
            });
        }
        if z == 0.0 {
            return Ok(TransportResult {
                value: 0.0,
                dz: self.slope0,
                dsigma: 0.0,
            });
        }

        let az = z.abs();
        let mut lo = self.sigma * az;
        let mut hi = self.broad * az;

        // Fast linear-space Newton path for |z| <= 5.5 (99.999996% of N(0,1) draws):
        // zero ln()/log1p()/logadd() calls, exact to double precision (<= 2e-14 relative).
        if az < 0.1 {
            let target = erf(az * FRAC_1_SQRT_2);
            let mut x = (az * self.slope0).clamp(lo, hi);
            let mut converged = false;
            for _ in 0..120 {
                let us = x * self.inv_sigma;
                let ub = x * self.inv_broad;
                let mass = self.omq * erf(x * self.inv_sigma_rt2)
                    + self.q * erf(x * self.inv_broad_rt2);
                let residual = mass - target;
                if residual.abs() <= 2e-14 * target {
                    converged = true;
                    break;
                }
                if residual > 0.0 {
                    hi = x;
                } else {
                    lo = x;
                }
                let f_tot = self.omq_inv_s * (-0.5 * us * us).exp()
                    + self.q_inv_b * (-0.5 * ub * ub).exp();
                let mut candidate = x - residual / (SQRT_2_OVER_PI * f_tot);
                if !candidate.is_finite() || candidate <= lo || candidate >= hi {
                    candidate = lo + 0.5 * (hi - lo);
                }
                if candidate == x {
                    converged = true;
                    break;
                }
                x = candidate;
            }
            if !converged {
                return Err(SsmEvalError::DomainError);
            }
            let us = x * self.inv_sigma;
            let ub = x * self.inv_broad;
            let f_reg = self.omq_inv_s * (-0.5 * us * us).exp();
            let f_broad = self.q_inv_b * (-0.5 * ub * ub).exp();
            let f_tot = f_reg + f_broad;
            let delta = x.copysign(z);
            let dz = (-0.5 * az * az).exp() / f_tot;
            let ds = delta * (f_reg * self.inv_sigma + f_broad * self.sigma_over_broad2) / f_tot;
            if !delta.is_finite() || !dz.is_finite() || !ds.is_finite() {
                return Err(SsmEvalError::DomainError);
            }
            return Ok(TransportResult {
                value: delta,
                dz,
                dsigma: ds,
            });
        }

        if az <= 5.5 {
            let u_target = erfc(az * FRAC_1_SQRT_2);
            // Fast (~6 ns) initial guess covering both regular core and jump tail.
            let mut x = if u_target < self.q {
                let p_b = 0.5 * (u_target / self.q);
                (self.broad * fast_norm_isf(p_b)).clamp(lo, hi)
            } else {
                let u_b0 = erfc(lo * self.inv_broad_rt2);
                let p_r = 0.5 * (u_target - self.q * u_b0) / self.omq;
                if p_r > 1e-12 && p_r < 0.5 {
                    (self.sigma * fast_norm_isf(p_r)).clamp(lo, hi)
                } else {
                    (az * self.slope0).clamp(lo, hi)
                }
            };

            let mut converged = false;
            for _ in 0..120 {
                let us = x * self.inv_sigma;
                let ub = x * self.inv_broad;
                let erfc_s = if us > 9.0 {
                    0.0
                } else {
                    erfc(x * self.inv_sigma_rt2)
                };
                let erfc_b = erfc(x * self.inv_broad_rt2);
                let mass_tail = self.omq * erfc_s + self.q * erfc_b;
                let residual = mass_tail - u_target;
                if residual.abs() <= 2e-14 * u_target {
                    converged = true;
                    break;
                }
                if residual > 0.0 {
                    lo = x;
                } else {
                    hi = x;
                }
                let f_reg = if us > 9.0 {
                    0.0
                } else {
                    self.omq_inv_s * (-0.5 * us * us).exp()
                };
                let f_broad = self.q_inv_b * (-0.5 * ub * ub).exp();
                let f_tot = f_reg + f_broad;
                let mut candidate = x + residual / (SQRT_2_OVER_PI * f_tot);
                if !candidate.is_finite() || candidate <= lo || candidate >= hi {
                    candidate = lo + 0.5 * (hi - lo);
                }
                if candidate == x {
                    converged = true;
                    break;
                }
                x = candidate;
            }
            if !converged {
                return Err(SsmEvalError::DomainError);
            }
            let us = x * self.inv_sigma;
            let ub = x * self.inv_broad;
            let f_reg = if us > 37.0 {
                0.0
            } else {
                self.omq_inv_s * (-0.5 * us * us).exp()
            };
            let f_broad = self.q_inv_b * (-0.5 * ub * ub).exp();
            let f_tot = f_reg + f_broad;
            let delta = x.copysign(z);
            let dz = (-0.5 * az * az).exp() / f_tot;
            let ds = delta * (f_reg * self.inv_sigma + f_broad * self.sigma_over_broad2) / f_tot;
            if !delta.is_finite() || !dz.is_finite() || !ds.is_finite() {
                return Err(SsmEvalError::DomainError);
            }
            return Ok(TransportResult {
                value: delta,
                dz,
                dsigma: ds,
            });
        }

        // Extreme tail (|z| > 5.5): exact log-space survival solver (underflow-free to |z| = 30+).
        let target = logsurv(az);
        let t_broad = (-(2.0 * (target - self.lq + LOG_SQRT_2PI + az.ln())))
            .max(0.0)
            .sqrt();
        let mut x = (self.broad * t_broad).clamp(lo, hi);
        let mut converged = false;

        for _ in 0..120 {
            let ar = self.lr + logphi(x * self.inv_sigma) - self.ln_sigma;
            let ab = self.lq + logphi(x * self.inv_broad) - self.ln_broad;
            let logf = logadd(ar, ab);
            let ls_b = self.lq + logsurv(x * self.inv_broad);
            let ls = if ar < ab - 50.0 {
                ls_b
            } else {
                logadd(self.lr + logsurv(x * self.inv_sigma), ls_b)
            };
            let residual = ls - target;
            if residual.abs() <= 2e-13 {
                converged = true;
                break;
            }
            if residual > 0.0 {
                lo = x;
            } else {
                hi = x;
            }
            let mut candidate = x + residual * (ls - logf).exp();
            if !candidate.is_finite() || candidate <= lo || candidate >= hi {
                candidate = lo + 0.5 * (hi - lo);
            }
            if candidate == x {
                converged = true;
                break;
            }
            x = candidate;
        }

        if !converged {
            return Err(SsmEvalError::DomainError);
        }

        let ar = self.lr + logphi(x * self.inv_sigma) - self.ln_sigma;
        let ab = self.lq + logphi(x * self.inv_broad) - self.ln_broad;
        let logf = logadd(ar, ab);
        let delta = x.copysign(z);
        let dz = (logphi(az) - logf).exp();
        let ds = delta
            * ((ar - logf).exp() * self.inv_sigma + (ab - logf).exp() * self.sigma_over_broad2);

        if !delta.is_finite() || !dz.is_finite() || !ds.is_finite() {
            return Err(SsmEvalError::DomainError);
        }

        Ok(TransportResult {
            value: delta,
            dz,
            dsigma: ds,
        })
    }
}

/// Exact distributional transport mapping standard normal `z` to
/// `(1 - q) * N(0, sigma^2) + q * N(0, sigma^2 + extra^2)` with exact implicit-function
/// derivatives `d(eta)/d(z)` and `d(eta)/d(sigma)`.
///
/// Direct port of `lot_transport::evaluate` in `jaspAcceptanceSampling/inst/include/mixture_transport.hpp`.
// @method: ssm-mixture-transport
pub fn normal_mixture_transport(
    z: f64,
    sigma: f64,
    q: f64,
    extra: f64,
) -> std::result::Result<TransportResult, SsmEvalError> {
    TransportContext::new(sigma, q, extra)?.evaluate(z)
}

#[inline]
fn inv_logit(u: f64) -> f64 {
    if u >= 0.0 {
        1.0 / (1.0 + (-u).exp())
    } else {
        let eu = u.exp();
        eu / (1.0 + eu)
    }
}

#[inline]
fn log_inv_logit(u: f64) -> f64 {
    if u >= 0.0 {
        -(-u).exp().ln_1p()
    } else {
        u - u.exp().ln_1p()
    }
}

#[inline]
fn log1m_inv_logit(u: f64) -> f64 {
    if u >= 0.0 {
        -u - (-u).exp().ln_1p()
    } else {
        -u.exp().ln_1p()
    }
}

// ---------------------------------------------------------------------------
// Configuration, Data, and Output Structs
// ---------------------------------------------------------------------------

/// Input data & NUTS sampling configuration for Bayesian State-Space Acceptance Sampling.
#[derive(Debug, Clone)]
pub struct SsmConfig {
    /// Observed defect counts per lot (length `T >= 1`).
    pub y: Vec<i64>,
    /// Sample sizes (inspected items) per lot (length `T`).
    pub n: Vec<i64>,
    /// Total lot sizes per lot (length `T`).
    pub s: Vec<i64>,
    /// Row-major standardized covariate matrix of shape `T x K` (length `T * K`).
    pub x_flat: Vec<f64>,
    /// Number of covariates (`K >= 0`).
    pub k: usize,
    /// Beta prior alpha for initial defect rate `theta[1]`.
    pub prior_a: f64,
    /// Beta prior beta for initial defect rate `theta[1]`.
    pub prior_b: f64,
    /// Half-normal prior scale for innovation SD `sigma_eta`.
    pub prior_sigma_sd: f64,
    /// Cauchy prior scale for standardized covariate effects `beta_predictor`.
    pub prior_beta_scale: f64,
    /// Warmup (tuning) iterations per chain.
    pub warmup: usize,
    /// Post-warmup sampling iterations per chain (before thinning).
    pub samples: usize,
    /// Number of parallel MCMC chains.
    pub chains: usize,
    /// Thinning interval (`>= 1`).
    pub thin: usize,
    /// Base RNG seed.
    pub seed: u64,
    /// Target Metropolis acceptance probability (`adapt_delta`).
    pub adapt_delta: f64,
    /// Maximum NUTS tree depth.
    pub max_treedepth: u64,
}

/// Per-chain retained post-warmup draws and Stan-compatible sampler diagnostics.
#[derive(Debug, Clone)]
pub struct SsmChainOutput {
    pub mu1: Vec<f64>,
    pub sigma_eta: Vec<f64>,
    /// Flattened `(n_retained, T - 1)` row-major.
    pub z_raw: Vec<f64>,
    /// Flattened `(n_retained, K)` row-major.
    pub beta_predictor: Vec<f64>,
    /// Flattened `(n_retained, T)` row-major.
    pub theta: Vec<f64>,
    /// Posterior predictive total defects in the final lot (length `n_retained`).
    pub y_pred: Vec<i64>,
    /// Flattened `(n_retained, T - 1)` row-major jump mixture posterior responsibilities.
    pub jump_responsibility: Vec<f64>,
    pub divergent: Vec<f64>,
    pub treedepth: Vec<f64>,
    pub energy: Vec<f64>,
    pub accept_stat: Vec<f64>,
}

/// Complete multi-chain NUTS output for `BayesianSSMforAS`.
#[derive(Debug, Clone)]
pub struct SsmSampleResult {
    pub t: usize,
    pub k: usize,
    pub chains: usize,
    pub draws_per_chain: usize,
    pub thin: usize,
    pub max_treedepth: u64,
    pub chain_outputs: Vec<SsmChainOutput>,
}

// ---------------------------------------------------------------------------
// Progress & Cooperative Cancellation Tracker
// ---------------------------------------------------------------------------

struct SsmProgressTracker {
    cb: ProgressCallback,
    start: Instant,
    completed: AtomicUsize,
    total: usize,
    last_emit_ms: AtomicU64,
    cancelled: AtomicBool,
    min_interval_ms: u64,
}

impl SsmProgressTracker {
    fn new(cb: ProgressCallback, total: usize) -> Arc<Self> {
        Arc::new(Self {
            cb,
            start: Instant::now(),
            completed: AtomicUsize::new(0),
            total: total.max(1),
            last_emit_ms: AtomicU64::new(0),
            cancelled: AtomicBool::new(false),
            min_interval_ms: 200,
        })
    }

    #[inline]
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }

    /// Periodic heartbeat usable even inside deep leapfrog trees (does not advance `completed`).
    #[inline]
    fn heartbeat(&self, label: &str) -> bool {
        if self.cancelled.load(Ordering::Relaxed) {
            return false;
        }
        let elapsed_ms = self.start.elapsed().as_millis() as u64;
        let prev = self.last_emit_ms.load(Ordering::Relaxed);
        if elapsed_ms >= prev.saturating_add(self.min_interval_ms)
            && self
                .last_emit_ms
                .compare_exchange(prev, elapsed_ms, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            let done = self.completed.load(Ordering::Relaxed).min(self.total);
            if !(self.cb)(done, self.total, label) {
                self.cancelled.store(true, Ordering::Relaxed);
                return false;
            }
        }
        !self.cancelled.load(Ordering::Relaxed)
    }

    #[inline]
    fn tick(&self, label: &str) -> bool {
        if self.cancelled.load(Ordering::Relaxed) {
            return false;
        }
        let done = self.completed.fetch_add(1, Ordering::Relaxed) + 1;
        let elapsed_ms = self.start.elapsed().as_millis() as u64;
        let prev = self.last_emit_ms.load(Ordering::Relaxed);
        let should_emit = done >= self.total
            || (elapsed_ms >= prev.saturating_add(self.min_interval_ms)
                && self
                    .last_emit_ms
                    .compare_exchange(prev, elapsed_ms, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok());
        if should_emit && !(self.cb)(done.min(self.total), self.total, label) {
            self.cancelled.store(true, Ordering::Relaxed);
            return false;
        }
        !self.cancelled.load(Ordering::Relaxed)
    }
}

// ---------------------------------------------------------------------------
// NUTS Log-Posterior & Analytic Gradient Evaluator
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum SsmEvalError {
    #[error("Parameters outside valid SSM likelihood/prior domain")]
    DomainError,
    #[error("SSM sampling cancelled")]
    Cancelled,
}

impl LogpError for SsmEvalError {
    fn is_recoverable(&self) -> bool {
        matches!(self, SsmEvalError::DomainError)
    }
}

struct SsmModelData {
    t: usize,
    k: usize,
    y: Vec<f64>,
    n: Vec<f64>,
    n_minus_y: Vec<f64>,
    x_flat: Vec<f64>,
    prior_a: f64,
    prior_b: f64,
    prior_sigma_sd: f64,
    prior_beta_scale: f64,
}

struct SsmLogDensity {
    data: Arc<SsmModelData>,
    tracker: Option<Arc<SsmProgressTracker>>,
    eval_count: u64,
    // Pre-allocated scratch buffers (zero heap allocation inside leapfrog).
    eta: Vec<f64>,
    deta_dz: Vec<f64>,
    deta_dsig: Vec<f64>,
    nu: Vec<f64>,
    mu: Vec<f64>,
    d_mu: Vec<f64>,
}

impl SsmLogDensity {
    fn new(data: Arc<SsmModelData>, tracker: Option<Arc<SsmProgressTracker>>) -> Self {
        let t = data.t;
        let m = t.saturating_sub(1);
        Self {
            data,
            tracker,
            eval_count: 0,
            eta: vec![0.0; m],
            deta_dz: vec![0.0; m],
            deta_dsig: vec![0.0; m],
            nu: vec![0.0; t],
            mu: vec![0.0; t],
            d_mu: vec![0.0; t],
        }
    }

    #[inline]
    fn dim(&self) -> usize {
        2 + self.data.t.saturating_sub(1) + self.data.k
    }

    // @method: ssm-logp-and-grad
    fn logp_and_grad(
        &mut self,
        q: &[f64],
        grad: &mut [f64],
    ) -> std::result::Result<f64, SsmEvalError> {
        self.eval_count = self.eval_count.wrapping_add(1);
        if self.eval_count & 255 == 0 {
            if let Some(tr) = &self.tracker {
                if !tr.heartbeat("Sampling NUTS chains…") {
                    return Err(SsmEvalError::Cancelled);
                }
            }
        }

        let t = self.data.t;
        let k = self.data.k;
        let m = t.saturating_sub(1);
        debug_assert_eq!(q.len(), 2 + m + k);
        debug_assert_eq!(grad.len(), 2 + m + k);

        for &v in q {
            if !v.is_finite() {
                return Err(SsmEvalError::DomainError);
            }
        }

        let mu1 = q[0];
        let log_sigma = q[1];
        if !(-22.0..=15.0).contains(&log_sigma) {
            return Err(SsmEvalError::DomainError);
        }
        let sigma = log_sigma.exp();
        if !sigma.is_finite() || sigma <= 0.0 {
            return Err(SsmEvalError::DomainError);
        }

        let z = &q[2..(2 + m)];
        let beta = &q[(2 + m)..(2 + m + k)];

        // 1. Priors + Jacobian
        let mut lp = 0.0;

        // Beta(prior_a, prior_b) on theta1 = inv_logit(mu1), including Jacobian
        let p1 = inv_logit(mu1);
        lp += self.data.prior_a * log_inv_logit(mu1) + self.data.prior_b * log1m_inv_logit(mu1);
        let mut g_mu1 = self.data.prior_a - (self.data.prior_a + self.data.prior_b) * p1;

        // Half-normal(0, prior_sigma_sd) on sigma = exp(log_sigma) + Jacobian (+log_sigma)
        let sig_ratio = sigma / self.data.prior_sigma_sd;
        let sig_ratio_sq = sig_ratio * sig_ratio;
        lp += -0.5 * sig_ratio_sq + log_sigma;
        let mut g_log_sigma = -sig_ratio_sq + 1.0;

        // Standard normal prior on z_raw
        for j in 0..m {
            let zj = z[j];
            lp += -0.5 * zj * zj;
            grad[2 + j] = -zj;
        }

        // Cauchy(0, prior_beta_scale) prior on beta_predictor
        let b_scale = self.data.prior_beta_scale;
        let b_scale_sq = b_scale * b_scale;
        for c in 0..k {
            let bc = beta[c];
            let u = bc / b_scale;
            lp += -(1.0 + u * u).ln();
            grad[2 + m + c] = -2.0 * bc / (b_scale_sq + bc * bc);
        }

        // 2. Forward pass: normal_mixture_transport + state trajectory + covariates
        if m > 0 {
            let ctx = TransportContext::new(sigma, SSM_JUMP_PROBABILITY, SSM_JUMP_EXTRA_SD)?;
            for j in 0..m {
                let tr = ctx.evaluate(z[j])?;
                self.eta[j] = tr.value;
                self.deta_dz[j] = tr.dz;
                self.deta_dsig[j] = tr.dsigma;
            }
        }

        self.nu[0] = mu1;
        for i in 1..t {
            self.nu[i] = self.nu[i - 1] + self.eta[i - 1];
        }

        if k > 0 {
            let x_flat = &self.data.x_flat;
            for i in 0..t {
                let row = &x_flat[(i * k)..((i + 1) * k)];
                let mut lin = self.nu[i];
                for c in 0..k {
                    lin += row[c] * beta[c];
                }
                self.mu[i] = lin;
            }
        } else {
            self.mu.copy_from_slice(&self.nu);
        }

        // 3. Binomial log-likelihood & pointwise gradient dL / d(mu[i])
        for i in 0..t {
            let mui = self.mu[i];
            let yi = self.data.y[i];
            let ni = self.data.n[i];
            let rem = self.data.n_minus_y[i];
            lp += yi * log_inv_logit(mui) + rem * log1m_inv_logit(mui);
            self.d_mu[i] = yi - ni * inv_logit(mui);
        }

        // 4. Reverse pass: suffix sum backprop through cumulative_sum(eta) and mu1
        let mut suffix_acc = 0.0;
        for i in (1..t).rev() {
            suffix_acc += self.d_mu[i];
            let j = i - 1;
            grad[2 + j] += suffix_acc * self.deta_dz[j];
            g_log_sigma += suffix_acc * self.deta_dsig[j] * sigma;
        }
        suffix_acc += self.d_mu[0];
        g_mu1 += suffix_acc;

        grad[0] = g_mu1;
        grad[1] = g_log_sigma;

        // 5. Reverse pass: covariates X^T d_mu
        if k > 0 {
            let x_flat = &self.data.x_flat;
            for i in 0..t {
                let dmi = self.d_mu[i];
                let row = &x_flat[(i * k)..((i + 1) * k)];
                for c in 0..k {
                    grad[2 + m + c] += dmi * row[c];
                }
            }
        }

        if !lp.is_finite() || grad.iter().any(|v| !v.is_finite()) {
            return Err(SsmEvalError::DomainError);
        }

        Ok(lp)
    }
}

impl HasDims for SsmLogDensity {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        let mut map = HashMap::with_capacity(1);
        map.insert("unconstrained_parameter".to_string(), self.dim() as u64);
        map
    }
}

impl CpuLogpFunc for SsmLogDensity {
    type LogpError = SsmEvalError;
    type ExpandedVector = Vec<f64>;
    type FlowParameters = ();

    fn dim(&self) -> usize {
        SsmLogDensity::dim(self)
    }

    fn logp(
        &mut self,
        position: &[f64],
        grad: &mut [f64],
    ) -> std::result::Result<f64, Self::LogpError> {
        self.logp_and_grad(position, grad)
    }

    fn expand_vector<R: nuts_rs::rand::Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        position: &[f64],
    ) -> std::result::Result<Vec<f64>, CpuMathError> {
        Ok(position.to_vec())
    }
}

// ---------------------------------------------------------------------------
// Parallel Multi-Chain Sampling Entry Point
// ---------------------------------------------------------------------------

fn validate_config(cfg: &SsmConfig) -> Result<()> {
    let t = cfg.y.len();
    if t == 0 || cfg.n.len() != t || cfg.s.len() != t {
        return Err(BfError::InvalidInput(
            "y, n, and s must have equal positive length T.".into(),
        ));
    }
    if cfg.x_flat.len() != t * cfg.k {
        return Err(BfError::InvalidInput(format!(
            "x_flat length ({}) must equal T * K ({} * {}).",
            cfg.x_flat.len(),
            t,
            cfg.k
        )));
    }
    if !cfg.prior_a.is_finite()
        || cfg.prior_a <= 0.0
        || !cfg.prior_b.is_finite()
        || cfg.prior_b <= 0.0
    {
        return Err(BfError::InvalidInput(
            "Initial Beta prior shapes must be finite and strictly positive.".into(),
        ));
    }
    if !cfg.prior_sigma_sd.is_finite() || cfg.prior_sigma_sd <= 0.0 {
        return Err(BfError::InvalidInput(
            "Innovation prior scale must be finite and strictly positive.".into(),
        ));
    }
    if cfg.k > 0 && (!cfg.prior_beta_scale.is_finite() || cfg.prior_beta_scale <= 0.0) {
        return Err(BfError::InvalidInput(
            "Predictor Cauchy prior scale must be finite and strictly positive.".into(),
        ));
    }
    for i in 0..t {
        if cfg.y[i] < 0 || cfg.n[i] < cfg.y[i] || cfg.s[i] < cfg.n[i] {
            return Err(BfError::InvalidInput(format!(
                "Invalid lot counts at index {i}: require 0 <= y <= n <= s."
            )));
        }
    }
    if cfg.chains == 0 || cfg.samples == 0 || cfg.thin == 0 {
        return Err(BfError::InvalidInput(
            "chains, samples, and thin must all be >= 1.".into(),
        ));
    }
    Ok(())
}

// @method: ssm-nuts-sample
fn run_single_ssm_chain(
    model_data: Arc<SsmModelData>,
    cfg: &SsmConfig,
    chain_id: u64,
    tracker: Option<Arc<SsmProgressTracker>>,
) -> Result<SsmChainOutput> {
    use nuts_rs::rand::{rngs::StdRng, RngExt, SeedableRng};

    if tracker.as_deref().is_some_and(SsmProgressTracker::is_cancelled) {
        return Err(BfError::Cancelled);
    }

    let t = model_data.t;
    let k = model_data.k;
    let m = t.saturating_sub(1);
    let dim = 2 + m + k;

    let chain_seed = cfg
        .seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(chain_id.wrapping_mul(1_442_695_040_888_963_407) ^ 0x9e37_79b9_7f4a_7c15);
    let mut nuts_rng = StdRng::seed_from_u64(chain_seed);
    let mut pred_rng = ChaCha8Rng::seed_from_u64(chain_seed ^ 0xa076_1d64_78bd_642f);

    // Safe empirical initialization near initial lot logit + gentle jitter
    let p0 = ((model_data.y[0] + model_data.prior_a)
        / (model_data.n[0] + model_data.prior_a + model_data.prior_b))
        .clamp(1e-3, 1.0 - 1e-3);
    let mu1_center = (p0 / (1.0 - p0)).ln();
    let mut init = vec![0.0; dim];
    init[0] = mu1_center + nuts_rng.random_range(-0.35..0.35);
    init[1] = nuts_rng.random_range(-1.5..-0.2);
    for j in 0..m {
        init[2 + j] = nuts_rng.random_range(-0.4..0.4);
    }
    for c in 0..k {
        init[2 + m + c] = nuts_rng.random_range(-0.3..0.3);
    }

    let logp_func = SsmLogDensity::new(Arc::clone(&model_data), tracker.clone());
    let math = CpuMath::new(logp_func);

    let thin = cfg.thin.max(1);
    let n_retained = (cfg.samples + thin - 1) / thin;

    let mut mu1_draws = Vec::with_capacity(n_retained);
    let mut sigma_draws = Vec::with_capacity(n_retained);
    let mut z_raw_draws = Vec::with_capacity(n_retained * m);
    let mut beta_draws = Vec::with_capacity(n_retained * k);
    let mut theta_draws = Vec::with_capacity(n_retained * t);
    let mut y_pred_draws = Vec::with_capacity(n_retained);
    let mut jump_resp_draws = Vec::with_capacity(n_retained * m);

    let mut div_arr = Vec::with_capacity(n_retained);
    let mut td_arr = Vec::with_capacity(n_retained);
    let mut en_arr = Vec::with_capacity(n_retained);
    let mut acc_arr = Vec::with_capacity(n_retained);

    let y_last = cfg.y[t - 1];
    let rem_last = (cfg.s[t - 1] - cfg.n[t - 1]).max(0) as u64;
    let log_q = SSM_JUMP_PROBABILITY.ln();
    let log_1mq = (-SSM_JUMP_PROBABILITY).ln_1p();

    let mut nu_buf = vec![0.0; t];
    let total_iters = cfg.warmup + cfg.samples;

    let mut record_draw = |pos: &[f64], diverging: bool, depth: u64, maxdepth_reached: bool, energy: f64, accept: f64| -> Result<()> {
        let mu1_v = pos[0];
        let sig_v = pos[1].exp();
        let z_v = &pos[2..(2 + m)];
        let b_v = &pos[(2 + m)..(2 + m + k)];

        mu1_draws.push(mu1_v);
        sigma_draws.push(sig_v);
        z_raw_draws.extend_from_slice(z_v);
        beta_draws.extend_from_slice(b_v);

        nu_buf[0] = mu1_v;
        if m > 0 {
            let broad_sd = sig_v.hypot(SSM_JUMP_EXTRA_SD);
            let ln_sig = sig_v.ln();
            let ln_broad = broad_sd.ln();
            for j in 0..m {
                let eta_j = normal_mixture_transport(
                    z_v[j],
                    sig_v,
                    SSM_JUMP_PROBABILITY,
                    SSM_JUMP_EXTRA_SD,
                )
                .map(|r| r.value)
                .unwrap_or(0.0);
                nu_buf[j + 1] = nu_buf[j] + eta_j;

                let l_broad = log_q + logphi(eta_j / broad_sd) - ln_broad;
                let l_reg = log_1mq + logphi(eta_j / sig_v) - ln_sig;
                let lse = logadd(l_broad, l_reg);
                jump_resp_draws.push((l_broad - lse).exp());
            }
        }

        let mut last_theta = 0.5;
        for i in 0..t {
            let mut mui = nu_buf[i];
            if k > 0 {
                let row = &model_data.x_flat[(i * k)..((i + 1) * k)];
                for c in 0..k {
                    mui += row[c] * b_v[c];
                }
            }
            let th = inv_logit(mui);
            theta_draws.push(th);
            last_theta = th;
        }

        let y_pred_v = if rem_last == 0 {
            y_last
        } else {
            let p_clamped = last_theta.clamp(0.0, 1.0);
            if p_clamped <= 0.0 {
                y_last
            } else if p_clamped >= 1.0 {
                y_last + (rem_last as i64)
            } else {
                let binom = Binomial::new(rem_last, p_clamped).map_err(|e| {
                    BfError::Numerical(format!("Binomial predictive draw failed: {e}"))
                })?;
                y_last + (binom.sample(&mut pred_rng) as i64)
            }
        };
        y_pred_draws.push(y_pred_v);

        div_arr.push(if diverging { 1.0 } else { 0.0 });
        let td_val = if maxdepth_reached {
            depth.max(cfg.max_treedepth)
        } else {
            depth
        };
        td_arr.push(td_val as f64);
        en_arr.push(energy);
        acc_arr.push(accept);
        Ok(())
    };

    // Diagonal mass matrix adaptation (`diag_e`), matching Stan's default NUTS sampler.
    let mut settings = DiagNutsSettings::default();
    settings.num_tune = cfg.warmup as u64;
    settings.num_draws = cfg.samples as u64;
    settings.maxdepth = cfg.max_treedepth.clamp(5, 20);
    settings.adapt_options.step_size_settings.target_accept = cfg.adapt_delta.clamp(0.5, 0.999);

    let mut sampler = settings
        .new_chain(chain_id, math, &mut nuts_rng)
        .map_err(|e| BfError::Numerical(format!("Failed to initialize SSM NUTS chain: {e}")))?;
    sampler.set_position(&init).map_err(|e| {
        if tracker.as_deref().is_some_and(SsmProgressTracker::is_cancelled) {
            BfError::Cancelled
        } else {
            BfError::Numerical(format!("Failed to set SSM NUTS initial position: {e}"))
        }
    })?;

    for step in 0..total_iters {
        if tracker.as_deref().is_some_and(SsmProgressTracker::is_cancelled) {
            return Err(BfError::Cancelled);
        }
        let (pos, _expanded, stats, progress) = match sampler.expanded_draw() {
            Ok(out) => out,
            Err(e) => {
                if tracker.as_deref().is_some_and(SsmProgressTracker::is_cancelled) {
                    return Err(BfError::Cancelled);
                }
                return Err(BfError::Numerical(format!(
                    "SSM NUTS draw failed at step {step}: {e}"
                )));
            }
        };
        if step >= cfg.warmup && (step - cfg.warmup) % thin == 0 {
            record_draw(
                &pos,
                progress.diverging,
                stats.depth,
                stats.maxdepth_reached,
                stats.point.energy,
                stats.adapt.step_size.mean_tree_accept,
            )?;
        }
        if let Some(tr) = &tracker {
            let phase = if step < cfg.warmup {
                "Warming up NUTS chains…"
            } else {
                "Sampling NUTS chains…"
            };
            if !tr.tick(phase) {
                return Err(BfError::Cancelled);
            }
        }
    }

    Ok(SsmChainOutput {
        mu1: mu1_draws,
        sigma_eta: sigma_draws,
        z_raw: z_raw_draws,
        beta_predictor: beta_draws,
        theta: theta_draws,
        y_pred: y_pred_draws,
        jump_responsibility: jump_resp_draws,
        divergent: div_arr,
        treedepth: td_arr,
        energy: en_arr,
        accept_stat: acc_arr,
    })
}

/// Evaluate the exact unconstrained log-posterior and analytic gradient at parameter vector `q`.
pub fn eval_ssm_logp_and_grad(
    q: &[f64],
    y: &[i64],
    n: &[i64],
    x_flat: &[f64],
    k: usize,
    prior_a: f64,
    prior_b: f64,
    prior_sigma_sd: f64,
    prior_beta_scale: f64,
) -> Result<(f64, Vec<f64>)> {
    let t = y.len();
    if t == 0 || n.len() != t {
        return Err(BfError::InvalidInput(
            "y and n must have equal positive length T.".into(),
        ));
    }
    if x_flat.len() != t * k {
        return Err(BfError::InvalidInput(
            "x_flat length must equal T * K.".into(),
        ));
    }
    let expected_dim = 2 + t.saturating_sub(1) + k;
    if q.len() != expected_dim {
        return Err(BfError::InvalidInput(format!(
            "q length ({}) must equal 2 + (T - 1) + K ({expected_dim}).",
            q.len()
        )));
    }
    let y_f: Vec<f64> = y.iter().map(|&v| v as f64).collect();
    let n_f: Vec<f64> = n.iter().map(|&v| v as f64).collect();
    let n_minus_y: Vec<f64> = n.iter().zip(y.iter()).map(|(&nv, &yv)| (nv - yv) as f64).collect();
    let model_data = Arc::new(SsmModelData {
        t,
        k,
        y: y_f,
        n: n_f,
        n_minus_y,
        x_flat: x_flat.to_vec(),
        prior_a,
        prior_b,
        prior_sigma_sd,
        prior_beta_scale,
    });
    let mut density = SsmLogDensity::new(model_data, None);
    let mut grad = vec![0.0; expected_dim];
    let lp = density
        .logp_and_grad(q, &mut grad)
        .map_err(|e| BfError::Numerical(e.to_string()))?;
    Ok((lp, grad))
}

/// Sample the Bayesian State-Space Acceptance Sampling model in parallel via Rayon + `nuts-rs`.
// @method: ssm-sample-entry
pub fn sample_ssm_acceptance_with_progress(
    cfg: &SsmConfig,
    on_progress: Option<ProgressCallback>,
) -> Result<SsmSampleResult> {
    validate_config(cfg)?;

    let t = cfg.y.len();
    let y_f: Vec<f64> = cfg.y.iter().map(|&v| v as f64).collect();
    let n_f: Vec<f64> = cfg.n.iter().map(|&v| v as f64).collect();
    let n_minus_y: Vec<f64> = cfg
        .n
        .iter()
        .zip(cfg.y.iter())
        .map(|(&nv, &yv)| (nv - yv) as f64)
        .collect();

    let model_data = Arc::new(SsmModelData {
        t,
        k: cfg.k,
        y: y_f,
        n: n_f,
        n_minus_y,
        x_flat: cfg.x_flat.clone(),
        prior_a: cfg.prior_a,
        prior_b: cfg.prior_b,
        prior_sigma_sd: cfg.prior_sigma_sd,
        prior_beta_scale: cfg.prior_beta_scale,
    });

    let total_steps = cfg.chains * (cfg.warmup + cfg.samples);
    let tracker = on_progress.map(|cb| {
        let _ = cb(0, total_steps.max(1), "Sampling NUTS chains…");
        SsmProgressTracker::new(cb, total_steps)
    });

    let results: Vec<Result<SsmChainOutput>> = (0..cfg.chains)
        .into_par_iter()
        .map(|c_idx| {
            run_single_ssm_chain(Arc::clone(&model_data), cfg, c_idx as u64, tracker.clone())
        })
        .collect();

    let mut chain_outputs = Vec::with_capacity(cfg.chains);
    for r in results {
        chain_outputs.push(r?);
    }
    let draws_per_chain = chain_outputs.first().map(|c| c.mu1.len()).unwrap_or(0);

    Ok(SsmSampleResult {
        t,
        k: cfg.k,
        chains: cfg.chains,
        draws_per_chain,
        thin: cfg.thin.max(1),
        max_treedepth: cfg.max_treedepth.clamp(5, 20),
        chain_outputs,
    })
}

/// Sample the Bayesian State-Space Acceptance Sampling model without progress callback.
pub fn sample_ssm_acceptance(cfg: &SsmConfig) -> Result<SsmSampleResult> {
    sample_ssm_acceptance_with_progress(cfg, None)
}

// ---------------------------------------------------------------------------
// Unit Tests: Transport Exactness, Finite-Difference Gradients & Full Sampling
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transport_matches_cdf_and_fd_derivatives() {
        let sigma_vals: [f64; 4] = [0.05, 0.3, 1.0, 2.5];
        let z_vals: [f64; 10] = [-28.0, -4.5, -1.2, -0.05, 0.0, 0.05, 0.1, 1.5, 5.0, 28.0];
        let eps = 1e-6;

        for &sigma in &sigma_vals {
            let broad = sigma.hypot(SSM_JUMP_EXTRA_SD);
            for &z in &z_vals {
                let r = normal_mixture_transport(z, sigma, SSM_JUMP_PROBABILITY, SSM_JUMP_EXTRA_SD)
                    .expect("transport must converge");
                // Antisymmetry in z
                let rn =
                    normal_mixture_transport(-z, sigma, SSM_JUMP_PROBABILITY, SSM_JUMP_EXTRA_SD)
                        .expect("transport must converge for -z");
                assert!((r.value + rn.value).abs() < 1e-12);
                assert!((r.dz - rn.dz).abs() < 1e-10 * r.dz.abs().max(1.0));
                assert!((r.dsigma + rn.dsigma).abs() < 1e-10 * r.dsigma.abs().max(1.0));

                // CDF match for non-extreme |z|
                if z.abs() <= 6.0 {
                    let target_cdf = 0.5 * erfc(-z * FRAC_1_SQRT_2);
                    let mix_cdf = (1.0 - SSM_JUMP_PROBABILITY)
                        * 0.5
                        * erfc(-(r.value / sigma) * FRAC_1_SQRT_2)
                        + SSM_JUMP_PROBABILITY * 0.5 * erfc(-(r.value / broad) * FRAC_1_SQRT_2);
                    assert!(
                        (mix_cdf - target_cdf).abs() < 1e-12,
                        "CDF mismatch at z={z}, sigma={sigma}: {mix_cdf} vs {target_cdf}"
                    );
                }

                // Finite-difference check on dz and dsigma
                if z.abs() <= 6.0 {
                    let rp = normal_mixture_transport(
                        z + eps,
                        sigma,
                        SSM_JUMP_PROBABILITY,
                        SSM_JUMP_EXTRA_SD,
                    )
                    .unwrap();
                    let rm = normal_mixture_transport(
                        z - eps,
                        sigma,
                        SSM_JUMP_PROBABILITY,
                        SSM_JUMP_EXTRA_SD,
                    )
                    .unwrap();
                    let fd_z = (rp.value - rm.value) / (2.0 * eps);
                    let rel_z = (r.dz - fd_z).abs() / fd_z.abs().max(1.0);
                    assert!(rel_z < 1e-6, "dz mismatch at z={z}, sigma={sigma}: {} vs {fd_z}", r.dz);

                    let sp = normal_mixture_transport(
                        z,
                        sigma + eps,
                        SSM_JUMP_PROBABILITY,
                        SSM_JUMP_EXTRA_SD,
                    )
                    .unwrap();
                    let sm = normal_mixture_transport(
                        z,
                        sigma - eps,
                        SSM_JUMP_PROBABILITY,
                        SSM_JUMP_EXTRA_SD,
                    )
                    .unwrap();
                    let fd_s = (sp.value - sm.value) / (2.0 * eps);
                    let rel_s = (r.dsigma - fd_s).abs() / fd_s.abs().max(1.0);
                    assert!(
                        rel_s < 1e-6,
                        "dsigma mismatch at z={z}, sigma={sigma}: {} vs {fd_s}",
                        r.dsigma
                    );
                }
            }
        }
    }

    #[test]
    fn ssm_analytic_gradient_matches_fd() {
        let configs = [
            // Single lot, no covariates (T=1, K=0)
            (vec![3.0], vec![50.0], vec![], 0usize),
            // Multi-lot, no covariates (T=6, K=0)
            (
                vec![2.0, 5.0, 1.0, 8.0, 4.0, 6.0],
                vec![50.0; 6],
                vec![],
                0usize,
            ),
            // Multi-lot with 2 covariates (T=8, K=2)
            (
                vec![7.0, 2.0, 6.0, 7.0, 5.0, 8.0, 6.0, 2.0],
                vec![78.0; 8],
                vec![
                    1.2, -0.5, -0.4, 0.8, 0.3, 0.2, 0.6, -1.1, 0.4, 0.7, -0.1, 0.1, 1.3, -0.9,
                    -0.05, 0.6,
                ],
                2usize,
            ),
        ];

        for (y, n, x_flat, k) in configs {
            let t = y.len();
            let n_minus_y: Vec<f64> = n.iter().zip(y.iter()).map(|(&a, &b)| a - b).collect();
            let data = Arc::new(SsmModelData {
                t,
                k,
                y,
                n,
                n_minus_y,
                x_flat,
                prior_a: 1.5,
                prior_b: 3.0,
                prior_sigma_sd: 1.0,
                prior_beta_scale: 0.707,
            });
            let mut density = SsmLogDensity::new(data, None);
            let d = density.dim();
            let q: Vec<f64> = (0..d)
                .map(|i| match i {
                    0 => -2.1,
                    1 => -0.7,
                    _ => -0.4 + 0.19 * ((i % 7) as f64),
                })
                .collect();
            let mut grad = vec![0.0; d];
            let _lp = density.logp_and_grad(&q, &mut grad).unwrap();

            let eps = 1e-6;
            let mut dummy = vec![0.0; d];
            for i in 0..d {
                let mut qp = q.clone();
                let mut qm = q.clone();
                qp[i] += eps;
                qm[i] -= eps;
                let lp_p = density.logp_and_grad(&qp, &mut dummy).unwrap();
                let lp_m = density.logp_and_grad(&qm, &mut dummy).unwrap();
                let fd = (lp_p - lp_m) / (2.0 * eps);
                let rel = (grad[i] - fd).abs() / fd.abs().max(1.0);
                assert!(
                    rel < 1e-5,
                    "Gradient mismatch for T={t}, K={k}, idx={i}: analytic={}, fd={fd}, rel={rel}",
                    grad[i]
                );
            }
        }
    }

    #[test]
    fn ssm_sampling_and_cancellation() {
        let cfg = SsmConfig {
            y: vec![7, 2, 6, 7, 5, 8, 6, 2, 13, 1],
            n: vec![78; 10],
            s: vec![1000; 10],
            x_flat: vec![1.2, -0.4, 0.3, 0.6, 0.4, -0.1, 1.3, -0.05, 1.8, -0.02],
            k: 1,
            prior_a: 1.0,
            prior_b: 1.0,
            prior_sigma_sd: 1.0,
            prior_beta_scale: 0.707,
            warmup: 150,
            samples: 150,
            chains: 2,
            thin: 1,
            seed: 42,
            adapt_delta: 0.95,
            max_treedepth: 12,
        };
        let res = sample_ssm_acceptance(&cfg).expect("sampling should succeed");
        assert_eq!(res.chains, 2);
        assert_eq!(res.draws_per_chain, 150);
        // Posterior mean beta should be positive (high temperature -> higher defects)
        let beta_mean: f64 = res
            .chain_outputs
            .iter()
            .flat_map(|c| c.beta_predictor.iter().copied())
            .sum::<f64>()
            / (300.0);
        assert!(beta_mean > 0.1, "expected positive beta_mean, got {beta_mean}");

        // Cooperative cancellation via callback returning false
        let cb: ProgressCallback = Arc::new(|_done, _total, _phase| false);
        let err = sample_ssm_acceptance_with_progress(&cfg, Some(cb)).unwrap_err();
        assert!(matches!(err, BfError::Cancelled));
    }
}
