//! Stan-exact unconstrained parameter bijections, log-Jacobian adjustments, and analytic
//! reverse-mode vector-Jacobian products (VJPs) for `rstanarm`'s `decov()` covariance prior.
//!
//! Includes:
//! - Positive real (`exp`) transform
//! - Unit simplex (`Delta^{q-1}`) Stan stick-breaking transform + Dirichlet prior
//! - Correlation Cholesky factor (`L_R`) Stan CPC `tanh` transform + `LKJCholesky(eta)` prior
//! - Full `decov(regularization, concentration, shape, scale)` block forward & backward pass

use crate::mixed::families::logistic;

/// Forward + log-Jacobian for Stan's stick-breaking simplex transform `y in R^{q-1} -> pi in Delta^{q-1}`.
///
/// Writes `pi` (length `q`), `z` (length `q-1`), `one_m` (`1 - z` computed cancellation-free via
/// `logistic(-shift)`), and `rem` (length `q-1`, remaining stick before `k`).
/// Returns `log |det J| + log Dirichlet(pi | conc)` (up to additive constant).
// @method: mixed-simplex-transform
pub fn simplex_forward(
    y: &[f64],
    conc: f64,
    pi: &mut [f64],
    z_out: &mut [f64],
    one_m_out: &mut [f64],
    rem_out: &mut [f64],
) -> f64 {
    let q = pi.len();
    debug_assert_eq!(y.len(), q - 1);
    debug_assert_eq!(z_out.len(), q - 1);
    debug_assert_eq!(one_m_out.len(), q - 1);
    debug_assert_eq!(rem_out.len(), q - 1);

    let mut rem = 1.0;
    let mut log_jac = 0.0;
    for k in 0..(q - 1) {
        let offset = ((q - 1 - k) as f64).ln();
        let shift = y[k] - offset;
        let zk = logistic(shift);
        let one_m = logistic(-shift);
        rem_out[k] = rem;
        z_out[k] = zk;
        one_m_out[k] = one_m;
        pi[k] = rem * zk;
        rem *= one_m;
        // Stable log(zk) and log(1 - zk)
        let log_zk = if shift >= 0.0 {
            -(-shift).exp().ln_1p()
        } else {
            shift - shift.exp().ln_1p()
        };
        let log_1mzk = if shift >= 0.0 {
            -shift - (-shift).exp().ln_1p()
        } else {
            -shift.exp().ln_1p()
        };
        log_jac += log_zk + ((q - 1 - k) as f64) * log_1mzk;
    }
    pi[q - 1] = rem;

    // Exact analytic identity: sum_i log(pi_i) == sum_{k=0}^{q-2} [log(z_k) + (q-1-k)*log(1-z_k)] == log_jac!
    // Hence log|det J| + log Dirichlet(pi | conc) = conc * log_jac (zero pi.ln() underflow!).
    conc * log_jac
}

/// Exact reverse-mode VJP for `simplex_forward`.
///
/// Accumulates `d/dy_k [ L(pi) + log|det J| + log Dirichlet(pi | conc) ]` into `grad_y`
/// without any `1 / pi_k` division or `1 - z_k` cancellation.
pub fn simplex_backward(
    z: &[f64],
    one_m: &[f64],
    rem: &[f64],
    conc: f64,
    grad_pi_in: &[f64],
    grad_y: &mut [f64],
) {
    let q = grad_pi_in.len();
    let mut s_next = grad_pi_in[q - 1];
    for k in (0..(q - 1)).rev() {
        let gk = grad_pi_in[k];
        let zk = z[k];
        let om = one_m[k];
        let d_zk = rem[k] * (gk - s_next);
        s_next = zk * gk + om * s_next;
        // Exact d/dy_k [conc * (log(z_k) + (q - 1 - k) * log(1 - z_k))] = conc * ((1 - z_k) - (q - 1 - k) * z_k)
        let d_jac_prior = conc * (om - ((q - 1 - k) as f64) * zk);
        grad_y[k] += d_zk * zk * om + d_jac_prior;
    }
}

/// Number of unconstrained parameters for a `q x q` correlation Cholesky factor `L_R`.
#[inline]
pub fn corr_cholesky_dim(q: usize) -> usize {
    if q <= 1 {
        0
    } else {
        q * (q - 1) / 2
    }
}

/// Forward pass for Stan's `cholesky_corr_constrain` (`u -> L_R`, stored row-major `q x q`).
///
/// Also saves `z_cpc` (`tanh(u)`) and `s_rem` (running squared norm before each `(i, j)`)
/// for the $O(q^2)$ exact backward pass.
///
/// Returns `log |det J_corr| + log LKJCholesky(L_R | eta)` (up to additive constant).
// @method: mixed-corr-cholesky
pub fn corr_cholesky_forward(
    u: &[f64],
    q: usize,
    eta: f64,
    l_out: &mut [f64],
    z_out: &mut [f64],
    one_mz2_out: &mut [f64],
    s_out: &mut [f64],
) -> f64 {
    let m = corr_cholesky_dim(q);
    debug_assert_eq!(u.len(), m);
    debug_assert_eq!(l_out.len(), q * q);
    debug_assert_eq!(z_out.len(), m);
    debug_assert_eq!(one_mz2_out.len(), m);
    debug_assert_eq!(s_out.len(), m);

    l_out.fill(0.0);
    if q == 0 {
        return 0.0;
    }
    l_out[0] = 1.0;
    let mut lp = 0.0;
    let mut idx = 0;

    for i in 1..q {
        let mut s = 1.0;
        for j in 0..i {
            let uij = u[idx];
            let zij = uij.tanh();
            // Stable log(1 - tanh(u)^2) = -2 * log(cosh(u)) = -2 * (|u| + log1p(exp(-2|u|)) - ln2)
            let au = uij.abs();
            let log_1mz2 = -2.0 * (au + (-2.0 * au).exp().ln_1p() - std::f64::consts::LN_2);
            let one_mz2 = log_1mz2.exp();

            z_out[idx] = zij;
            one_mz2_out[idx] = one_mz2;
            s_out[idx] = s;
            l_out[i * q + j] = zij * s.sqrt();
            s *= one_mz2;

            // Combined weight of Jacobian + LKJCholesky(eta):
            // Jacobian: (1 + (i - 1 - j)/2) * log(1 - z^2)
            // LKJ: ((q - 1 - i + 2*eta - 2)/2) * log(1 - z^2)
            // Sum: ((q - j + 2*eta - 2)/2) * log(1 - z^2)
            let w_ij = 0.5 * ((q - j) as f64 + 2.0 * eta - 2.0);
            lp += w_ij * log_1mz2;
            idx += 1;
        }
        l_out[i * q + i] = s.sqrt();
    }
    lp
}

/// Exact reverse-mode VJP for `corr_cholesky_forward`.
///
/// Accumulates `d/du [ L(L_R) + log|det J_corr| + log LKJCholesky(L_R | eta) ]` into `grad_u`.
#[allow(clippy::too_many_arguments)]
pub fn corr_cholesky_backward(
    q: usize,
    eta: f64,
    l_mat: &[f64],
    z_cpc: &[f64],
    one_mz2_buf: &[f64],
    s_rem: &[f64],
    grad_l: &[f64],
    grad_u: &mut [f64],
) {
    if q <= 1 {
        return;
    }
    for i in 1..q {
        let row_start = i * (i - 1) / 2;
        let l_ii = l_mat[i * q + i];
        let mut grad_s = if l_ii > 0.0 {
            grad_l[i * q + i] / (2.0 * l_ii)
        } else {
            0.0
        };
        for j in (0..i).rev() {
            let idx = row_start + j;
            let zij = z_cpc[idx];
            let sj = s_rem[idx];
            let sqrt_sj = sj.sqrt();
            let one_mz2 = one_mz2_buf[idx];
            let gl_ij = grad_l[i * q + j];

            let grad_z = gl_ij * sqrt_sj - 2.0 * grad_s * sj * zij;
            grad_s = grad_s * one_mz2 + gl_ij * zij / (2.0 * sqrt_sj.max(1e-300));

            let w_ij = 0.5 * ((q - j) as f64 + 2.0 * eta - 2.0);
            grad_u[idx] += grad_z * one_mz2 - 2.0 * w_ij * zij;
        }
    }
}

/// Parameters of `rstanarm::decov(regularization, concentration, shape, scale)`.
#[derive(Debug, Clone, Copy)]
pub struct DecovPrior {
    pub regularization: f64,
    pub concentration: f64,
    pub shape: f64,
    pub scale: f64,
}

impl Default for DecovPrior {
    fn default() -> Self {
        Self {
            regularization: 1.0,
            concentration: 1.0,
            shape: 1.0,
            scale: 1.0,
        }
    }
}

/// Unconstrained parameter count for the covariance hyperparameters of a single correlated
/// random-effect block of dimension `q >= 1`:
/// - `1` for `log(tau)`
/// - `q - 1` for simplex `pi` (when `q > 1`)
/// - `q*(q - 1)/2` for correlation Cholesky `L_R` (when `q > 1`)
#[inline]
pub fn decov_hyper_dim(q: usize) -> usize {
    if q <= 1 {
        1
    } else {
        1 + (q - 1) + corr_cholesky_dim(q)
    }
}

/// Pre-allocated scratch buffers for one `decov` block forward/backward evaluation.
#[derive(Debug, Clone)]
pub struct DecovCache {
    pub q: usize,
    pub tau: f64,
    pub pi: Vec<f64>,
    pub simplex_z: Vec<f64>,
    pub simplex_one_m: Vec<f64>,
    pub simplex_rem: Vec<f64>,
    pub l_corr: Vec<f64>,
    pub corr_z: Vec<f64>,
    pub corr_one_mz2: Vec<f64>,
    pub corr_s: Vec<f64>,
    /// Final lower-triangular Cholesky factor `theta_L = disp * diag(sd_rel) * L_R` (`q x q`, row-major),
    /// where `sd_rel[k] = tau * sqrt(q * pi[k])`.
    pub theta_l: Vec<f64>,
    /// Relative SDs `tau * sqrt(q * pi[k])` (without `disp`).
    pub sd_rel: Vec<f64>,
}

impl DecovCache {
    pub fn new(q: usize) -> Self {
        let m = corr_cholesky_dim(q);
        Self {
            q,
            tau: 1.0,
            pi: vec![1.0; q],
            simplex_z: vec![0.0; q.saturating_sub(1)],
            simplex_one_m: vec![0.0; q.saturating_sub(1)],
            simplex_rem: vec![0.0; q.saturating_sub(1)],
            l_corr: vec![0.0; q * q],
            corr_z: vec![0.0; m],
            corr_one_mz2: vec![0.0; m],
            corr_s: vec![0.0; m],
            theta_l: vec![0.0; q * q],
            sd_rel: vec![0.0; q],
        }
    }
}

/// Forward pass for one `decov` block.
///
/// Unconstrained slice `u` has layout `[log_tau, simplex_y[0..q-1], corr_u[0..q(q-1)/2]]`.
/// `disp` is `aux` (for families with an auxiliary parameter) or `1.0` (otherwise).
///
/// Returns `log p(tau, pi, L_R) + log |det J|` (up to additive constants).
// @method: mixed-decov-prior
pub fn decov_forward(
    u: &[f64],
    disp: f64,
    prior: DecovPrior,
    cache: &mut DecovCache,
) -> Option<f64> {
    let q = cache.q;
    debug_assert_eq!(u.len(), decov_hyper_dim(q));

    let log_tau = u[0];
    if !log_tau.is_finite() || log_tau > 50.0 || log_tau < -50.0 {
        return None;
    }
    let tau = log_tau.exp();
    cache.tau = tau;

    // Gamma(shape, scale) on tau + log|det J| = log_tau:
    // (shape - 1) * log(tau) - tau / scale + log(tau) = shape * log_tau - tau / scale
    let mut lp = prior.shape * log_tau - tau / prior.scale;

    if q == 1 {
        cache.pi[0] = 1.0;
        cache.sd_rel[0] = tau;
        cache.l_corr[0] = 1.0;
        cache.theta_l[0] = disp * tau;
        return if lp.is_finite() { Some(lp) } else { None };
    }

    let y_simplex = &u[1..q];
    let u_corr = &u[q..];

    lp += simplex_forward(
        y_simplex,
        prior.concentration,
        &mut cache.pi,
        &mut cache.simplex_z,
        &mut cache.simplex_one_m,
        &mut cache.simplex_rem,
    );
    lp += corr_cholesky_forward(
        u_corr,
        q,
        prior.regularization,
        &mut cache.l_corr,
        &mut cache.corr_z,
        &mut cache.corr_one_mz2,
        &mut cache.corr_s,
    );

    if cache.pi.iter().any(|&p| p <= 1e-300 || !p.is_finite())
        || (0..q).any(|i| cache.l_corr[i * q + i] <= 1e-300 || !cache.l_corr[i * q + i].is_finite())
    {
        return None;
    }

    let q_f = q as f64;
    cache.theta_l.fill(0.0);
    for i in 0..q {
        let s_rel = tau * (q_f * cache.pi[i]).sqrt();
        cache.sd_rel[i] = s_rel;
        let row_scale = disp * s_rel;
        for j in 0..=i {
            cache.theta_l[i * q + j] = row_scale * cache.l_corr[i * q + j];
        }
    }

    if lp.is_finite() {
        Some(lp)
    } else {
        None
    }
}

/// Exact backward pass for one `decov` block.
///
/// Given upstream `grad_theta_l` (`q x q`, lower triangle used), accumulates gradients into:
/// - `grad_u` (length `decov_hyper_dim(q)`)
/// - returns `grad_disp` (contribution to `d/d(disp)`)
// @method: mixed-decov-vjp
pub fn decov_backward(
    disp: f64,
    prior: DecovPrior,
    cache: &DecovCache,
    grad_theta_l: &[f64],
    grad_u: &mut [f64],
) -> f64 {
    let q = cache.q;
    let tau = cache.tau;

    if q == 1 {
        let gt = grad_theta_l[0];
        // theta_l = disp * tau
        let grad_disp = gt * tau;
        // d/d(log_tau) = gt * disp * tau + shape - tau / scale
        grad_u[0] += gt * disp * tau + prior.shape - tau / prior.scale;
        return grad_disp;
    }

    let mut grad_disp = 0.0;
    let mut grad_log_tau = prior.shape - tau / prior.scale;
    let mut grad_pi = vec![0.0; q];
    let mut grad_l_corr = vec![0.0; q * q];

    for i in 0..q {
        let mut dot_row = 0.0;
        let row_scale = disp * cache.sd_rel[i];
        for j in 0..=i {
            let gt = grad_theta_l[i * q + j];
            let lc = cache.l_corr[i * q + j];
            dot_row += gt * lc;
            grad_l_corr[i * q + j] = gt * row_scale;
        }
        // theta_l[i, j] = disp * tau * sqrt(q * pi[i]) * L_R[i, j]
        grad_disp += dot_row * cache.sd_rel[i];
        grad_log_tau += dot_row * row_scale;
        // d(row_scale)/d(pi[i]) = row_scale / (2 * pi[i])
        grad_pi[i] = dot_row * row_scale / (2.0 * cache.pi[i].max(1e-300));
    }

    grad_u[0] += grad_log_tau;

    let (grad_y, grad_uc) = grad_u[1..].split_at_mut(q - 1);
    simplex_backward(
        &cache.simplex_z,
        &cache.simplex_one_m,
        &cache.simplex_rem,
        prior.concentration,
        &grad_pi,
        grad_y,
    );
    corr_cholesky_backward(
        q,
        prior.regularization,
        &cache.l_corr,
        &cache.corr_z,
        &cache.corr_one_mz2,
        &cache.corr_s,
        &grad_l_corr,
        grad_uc,
    );

    grad_disp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simplex_transform_and_vjp_match_fd() {
        for q in [2usize, 3, 4, 5] {
            let y: Vec<f64> = (0..(q - 1)).map(|k| 0.3 * (k as f64) - 0.4).collect();
            let weights: Vec<f64> = (0..q).map(|k| 1.2 + 0.7 * (k as f64)).collect();
            let conc = 1.7;

            let eval = |yv: &[f64]| -> f64 {
                let mut pi = vec![0.0; q];
                let mut z = vec![0.0; q - 1];
                let mut om = vec![0.0; q - 1];
                let mut rem = vec![0.0; q - 1];
                let lp = simplex_forward(yv, conc, &mut pi, &mut z, &mut om, &mut rem);
                let obj: f64 = pi.iter().zip(&weights).map(|(p, w)| p * w).sum();
                lp + obj
            };

            let mut pi = vec![0.0; q];
            let mut z = vec![0.0; q - 1];
            let mut om = vec![0.0; q - 1];
            let mut rem = vec![0.0; q - 1];
            let _ = simplex_forward(&y, conc, &mut pi, &mut z, &mut om, &mut rem);
            assert!((pi.iter().sum::<f64>() - 1.0).abs() < 1e-14);

            let mut grad_y = vec![0.0; q - 1];
            simplex_backward(&z, &om, &rem, conc, &weights, &mut grad_y);

            let eps = 1e-6;
            for k in 0..(q - 1) {
                let mut yp = y.clone();
                let mut ym = y.clone();
                yp[k] += eps;
                ym[k] -= eps;
                let fd = (eval(&yp) - eval(&ym)) / (2.0 * eps);
                assert!(
                    (grad_y[k] - fd).abs() / fd.abs().max(1.0) < 1e-6,
                    "simplex q={q}, k={k}: analytic={}, fd={}",
                    grad_y[k],
                    fd
                );
            }
        }
    }

    #[test]
    fn corr_cholesky_and_decov_vjp_match_fd() {
        for q in [1usize, 2, 3, 4] {
            let d = decov_hyper_dim(q);
            let u: Vec<f64> = (0..d).map(|k| -0.35 + 0.27 * (k as f64)).collect();
            let disp = 1.6;
            let prior = DecovPrior {
                regularization: 1.5,
                concentration: 1.3,
                shape: 1.2,
                scale: 0.9,
            };
            // Arbitrary smooth objective on theta_l: sum_{i>=j} a_{ij} * theta_l[i,j]^2
            let mut a = vec![0.0; q * q];
            for i in 0..q {
                for j in 0..=i {
                    a[i * q + j] = 0.5 + 0.3 * (i as f64) - 0.2 * (j as f64);
                }
            }

            let eval = |uv: &[f64], dv: f64| -> f64 {
                let mut c = DecovCache::new(q);
                let lp = decov_forward(uv, dv, prior, &mut c).unwrap();
                let mut obj = 0.0;
                for i in 0..q {
                    for j in 0..=i {
                        let t = c.theta_l[i * q + j];
                        obj += a[i * q + j] * t * t;
                    }
                }
                lp + obj
            };

            let mut cache = DecovCache::new(q);
            let _ = decov_forward(&u, disp, prior, &mut cache).unwrap();

            // Check L_R rows have unit Euclidean norm
            for i in 0..q {
                let norm2: f64 = (0..=i).map(|j| cache.l_corr[i * q + j].powi(2)).sum();
                assert!((norm2 - 1.0).abs() < 1e-13, "L_R row {i} norm2={norm2}");
            }

            let mut grad_tl = vec![0.0; q * q];
            for i in 0..q {
                for j in 0..=i {
                    grad_tl[i * q + j] = 2.0 * a[i * q + j] * cache.theta_l[i * q + j];
                }
            }
            let mut grad_u = vec![0.0; d];
            let grad_disp = decov_backward(disp, prior, &cache, &grad_tl, &mut grad_u);

            let eps = 1e-6;
            for k in 0..d {
                let mut up = u.clone();
                let mut um = u.clone();
                up[k] += eps;
                um[k] -= eps;
                let fd = (eval(&up, disp) - eval(&um, disp)) / (2.0 * eps);
                assert!(
                    (grad_u[k] - fd).abs() / fd.abs().max(1.0) < 1e-6,
                    "decov q={q}, k={k}: analytic={}, fd={}",
                    grad_u[k],
                    fd
                );
            }
            let fd_disp = (eval(&u, disp + eps) - eval(&u, disp - eps)) / (2.0 * eps);
            assert!(
                (grad_disp - fd_disp).abs() / fd_disp.abs().max(1.0) < 1e-6,
                "decov q={q} disp: analytic={grad_disp}, fd={fd_disp}"
            );
        }
    }
}
