//! Exact univariate Kalman filter, Rauch-Tung-Striebel (RTS) disturbance smoother,
//! and Durbin-Koopman (2002) simulation smoother for linear-Gaussian state-space models.
//!
//! Model (0-indexed time `t = 0, ..., T - 1`, state dimension `m >= 1`):
//! ```text
//! y_t       = Z_t^T alpha_t + eps_t,        eps_t ~ N(0, H_t)
//! alpha_{t+1} = T_t alpha_t + eta_t,        eta_t ~ N(0, Q_t)   (Q_t = R_t Sigma_eta R_t^T)
//! alpha_0   ~ N(a_0, P_0)
//! ```
//! Missing observations are encoded as non-finite (`NaN`) entries in `y`.

use std::f64::consts::PI;

use nalgebra::{DMatrix, DVector, SymmetricEigen};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};

use crate::bsts::distributions::randn;
use crate::error::{BfError, Result};

const LN_2PI: f64 = 1.8378770664093453; // ln(2 * pi)

/// Time-invariant or per-time-step matrix/vector parameter.
#[derive(Debug, Clone)]
pub enum TimeVarying<T> {
    Constant(T),
    Varying(Vec<T>),
}

impl<T> TimeVarying<T> {
    #[inline]
    pub fn at(&self, t: usize) -> &T {
        match self {
            Self::Constant(v) => v,
            Self::Varying(vs) => &vs[t],
        }
    }
}

/// Linear-Gaussian state-space model specification for univariate observations `y_0..y_{T-1}`.
#[derive(Debug, Clone)]
pub struct SsmMatrices {
    pub state_dim: usize,
    pub n_time: usize,
    /// Observation variance `H_t = sigma_obs^2 > 0`.
    pub h: f64,
    /// Initial state mean `a_0` (length `m`).
    pub a0: DVector<f64>,
    /// Initial state covariance `P_0` (`m x m`, symmetric positive semi-definite).
    pub p0: DMatrix<f64>,
    /// Observation loading vector `Z_t` (length `m`).
    pub z: TimeVarying<DVector<f64>>,
    /// State transition matrix `T_t` (`m x m`).
    pub t_mat: TimeVarying<DMatrix<f64>>,
    /// State innovation covariance `R_t Q_t R_t^T` (`m x m`, symmetric PSD).
    pub rqr: TimeVarying<DMatrix<f64>>,
    /// Optional diagonal innovation SDs for fast `O(m)` Durbin-Koopman sampling when `rqr` is diagonal.
    pub q_diag_sd: Option<TimeVarying<DVector<f64>>>,
    /// Optional diagonal initial-state SDs for fast `O(m)` sampling when `p0` is diagonal.
    pub p0_diag_sd: Option<DVector<f64>>,
}

impl SsmMatrices {
    /// Construct `SsmMatrices` from flat row-major slices (convenience entry point for FFI/PyO3).
    #[allow(clippy::too_many_arguments)]
    pub fn from_flat(
        n_time: usize,
        state_dim: usize,
        h: f64,
        a0: &[f64],
        p0: &[f64],
        z: &[f64],
        t_mat: &[f64],
        rqr: &[f64],
        z_time_varying: bool,
        t_time_varying: bool,
        q_time_varying: bool,
    ) -> Result<Self> {
        if state_dim == 0 || n_time == 0 {
            return Err(BfError::InvalidInput(
                "state_dim and n_time must both be >= 1".into(),
            ));
        }
        if a0.len() != state_dim {
            return Err(BfError::InvalidInput(
                "a0 length must equal state_dim".into(),
            ));
        }
        let m2 = state_dim * state_dim;
        if p0.len() != m2 {
            return Err(BfError::InvalidInput(
                "p0 length must equal state_dim^2".into(),
            ));
        }
        let z_tv = if z_time_varying {
            if z.len() != n_time * state_dim {
                return Err(BfError::InvalidInput(
                    "time-varying z length must equal n_time * state_dim".into(),
                ));
            }
            TimeVarying::Varying(
                (0..n_time)
                    .map(|t| DVector::from_column_slice(&z[t * state_dim..(t + 1) * state_dim]))
                    .collect(),
            )
        } else {
            if z.len() != state_dim {
                return Err(BfError::InvalidInput(
                    "z length must equal state_dim".into(),
                ));
            }
            TimeVarying::Constant(DVector::from_column_slice(z))
        };
        let t_tv = if t_time_varying {
            if t_mat.len() != n_time * m2 {
                return Err(BfError::InvalidInput(
                    "time-varying t_mat length must equal n_time * state_dim^2".into(),
                ));
            }
            TimeVarying::Varying(
                (0..n_time)
                    .map(|t| {
                        DMatrix::from_row_slice(state_dim, state_dim, &t_mat[t * m2..(t + 1) * m2])
                    })
                    .collect(),
            )
        } else {
            if t_mat.len() != m2 {
                return Err(BfError::InvalidInput(
                    "t_mat length must equal state_dim^2".into(),
                ));
            }
            TimeVarying::Constant(DMatrix::from_row_slice(state_dim, state_dim, t_mat))
        };
        let q_tv = if q_time_varying {
            if rqr.len() != n_time * m2 {
                return Err(BfError::InvalidInput(
                    "time-varying rqr length must equal n_time * state_dim^2".into(),
                ));
            }
            TimeVarying::Varying(
                (0..n_time)
                    .map(|t| {
                        DMatrix::from_row_slice(state_dim, state_dim, &rqr[t * m2..(t + 1) * m2])
                    })
                    .collect(),
            )
        } else {
            if rqr.len() != m2 {
                return Err(BfError::InvalidInput(
                    "rqr length must equal state_dim^2".into(),
                ));
            }
            TimeVarying::Constant(DMatrix::from_row_slice(state_dim, state_dim, rqr))
        };

        Ok(Self {
            state_dim,
            n_time,
            h,
            a0: DVector::from_column_slice(a0),
            p0: DMatrix::from_row_slice(state_dim, state_dim, p0),
            z: z_tv,
            t_mat: t_tv,
            rqr: q_tv,
            q_diag_sd: None,
            p0_diag_sd: None,
        })
    }
}

/// Intermediate quantities saved by the forward Kalman filter for exact smoothing
/// and zero-refactor Durbin-Koopman (2002) simulation smoothing.
#[derive(Debug, Clone)]
pub struct KalmanFilterCache {
    pub state_dim: usize,
    pub n_time: usize,
    /// Exact marginal Gaussian log-likelihood `ln p(y | theta)` over observed entries.
    pub log_likelihood: f64,
    /// Predicted state means `a_t = E[alpha_t | y_{0:t-1}]` (`T` vectors of length `m`).
    pub a_pred: Vec<DVector<f64>>,
    /// Predicted state covariances `P_t = Cov(alpha_t | y_{0:t-1})` (`T` matrices of size `m x m`).
    pub p_pred: Vec<DMatrix<f64>>,
    /// Filtered state means `a_{t|t} = E[alpha_t | y_{0:t}]` (`T` vectors of length `m`).
    pub a_filt: Vec<DVector<f64>>,
    /// One-step prediction errors `v_t = y_t - Z_t^T a_t` (`NaN` when `y_t` is missing).
    pub v: Vec<f64>,
    /// One-step innovation variances `F_t = Z_t^T P_t Z_t + H` (`T`).
    pub f_var: Vec<f64>,
    /// Predictive Kalman gains `K_t = T_t P_t Z_t / F_t` (zero vector when missing).
    pub k_gain: Vec<DVector<f64>>,
    /// Observation availability mask (`true` iff `y[t].is_finite()`).
    pub observed: Vec<bool>,
}

/// Full deterministic output of `kalman_filter_and_smoother` (filter + exact RTS smoother).
#[derive(Debug, Clone)]
pub struct KalmanFilterOutput {
    pub state_dim: usize,
    pub n_time: usize,
    pub log_likelihood: f64,
    /// One-step prediction errors `v_t` (`NaN` at missing observations).
    pub one_step_errors: Vec<f64>,
    /// One-step innovation variances `F_t`.
    pub innovation_variances: Vec<f64>,
    /// Predicted state means `a_t` (flat row-major `T * m`).
    pub predicted_means: Vec<f64>,
    /// Filtered state means `a_{t|t}` (flat row-major `T * m`).
    pub filtered_means: Vec<f64>,
    /// Exact RTS smoothed state means `E[alpha_t | y_{0:T-1}]` (flat row-major `T * m`).
    pub smoothed_means: Vec<f64>,
    /// Exact RTS smoothed marginal variances `diag(V_t)` (flat row-major `T * m`).
    pub smoothed_variances: Vec<f64>,
    /// Exact RTS smoothed full state covariances `V_t` (flat row-major `T * m * m`).
    pub smoothed_covs: Vec<f64>,
}

fn validate_ssm(ssm: &SsmMatrices, y: &[f64]) -> Result<()> {
    let m = ssm.state_dim;
    let t_len = ssm.n_time;
    if m == 0 || t_len == 0 {
        return Err(BfError::InvalidInput(
            "state_dim and n_time must both be >= 1".into(),
        ));
    }
    if y.len() != t_len {
        return Err(BfError::InvalidInput(format!(
            "observation length {} does not match n_time {}",
            y.len(),
            t_len
        )));
    }
    if !ssm.h.is_finite() || ssm.h < 0.0 {
        return Err(BfError::InvalidInput(
            "observation variance H must be finite and >= 0".into(),
        ));
    }
    if ssm.a0.len() != m || ssm.p0.nrows() != m || ssm.p0.ncols() != m {
        return Err(BfError::InvalidInput(
            "initial state mean/covariance dimensions do not match state_dim".into(),
        ));
    }
    if let TimeVarying::Varying(ref zs) = ssm.z {
        if zs.len() != t_len {
            return Err(BfError::InvalidInput(
                "time-varying Z length does not match n_time".into(),
            ));
        }
    }
    if let TimeVarying::Varying(ref ts) = ssm.t_mat {
        if ts.len() != t_len {
            return Err(BfError::InvalidInput(
                "time-varying T length does not match n_time".into(),
            ));
        }
    }
    if let TimeVarying::Varying(ref qs) = ssm.rqr {
        if qs.len() != t_len {
            return Err(BfError::InvalidInput(
                "time-varying RQR length does not match n_time".into(),
            ));
        }
    }
    Ok(())
}

/// Symmetrize a square matrix in-place (`P <- 0.5 * (P + P^T)`).
#[inline]
fn symmetrize_inplace(p: &mut DMatrix<f64>) {
    let m = p.nrows();
    for i in 0..m {
        for j in (i + 1)..m {
            let avg = 0.5 * (p[(i, j)] + p[(j, i)]);
            p[(i, j)] = avg;
            p[(j, i)] = avg;
        }
    }
}

/// Exact univariate forward Kalman filter with Joseph-stabilized covariance updates
/// and exact missing-data skipping (`y[t].is_nan()`).
///
/// Computes exact one-step prediction errors `v_t`, innovation variances `F_t`,
/// predictive Kalman gains `K_t = T_t P_t Z_t / F_t`, and the exact Gaussian marginal
/// log-likelihood `ln p(y | theta) = -0.5 * sum_{t in O} (ln(2*pi) + ln F_t + v_t^2 / F_t)`.
// @method: bsts-kalman-filter
pub fn kalman_filter(ssm: &SsmMatrices, y: &[f64]) -> Result<KalmanFilterCache> {
    validate_ssm(ssm, y)?;
    let m = ssm.state_dim;
    let t_len = ssm.n_time;

    let mut a_pred = Vec::with_capacity(t_len);
    let mut p_pred = Vec::with_capacity(t_len);
    let mut a_filt = Vec::with_capacity(t_len);
    let mut v = Vec::with_capacity(t_len);
    let mut f_var = Vec::with_capacity(t_len);
    let mut k_gain = Vec::with_capacity(t_len);
    let mut observed = Vec::with_capacity(t_len);

    let mut a = ssm.a0.clone();
    let mut p = ssm.p0.clone();
    symmetrize_inplace(&mut p);

    let mut log_likelihood = 0.0;
    let eye = DMatrix::<f64>::identity(m, m);

    for t in 0..t_len {
        let z_t = ssm.z.at(t);
        let t_t = ssm.t_mat.at(t);
        let q_t = ssm.rqr.at(t);

        a_pred.push(a.clone());
        p_pred.push(p.clone());

        let pz = &p * z_t;
        let f_t = (z_t.dot(&pz) + ssm.h).max(1e-300);
        f_var.push(f_t);

        let y_t = y[t];
        let is_obs = y_t.is_finite();
        observed.push(is_obs);

        if is_obs {
            let v_t = y_t - z_t.dot(&a);
            v.push(v_t);
            log_likelihood += -0.5 * (LN_2PI + f_t.ln() + (v_t * v_t) / f_t);

            // Filtering gain g_t = P_t Z_t / F_t; predictive gain K_t = T_t g_t
            let g_t = &pz / f_t;
            let k_t = t_t * &g_t;

            // Filtered mean a_{t|t} = a_t + g_t * v_t
            let a_tt = &a + &g_t * v_t;
            a_filt.push(a_tt.clone());

            // Joseph-stabilized filtered covariance:
            // P_{t|t} = (I - g_t Z_t^T) P_t (I - g_t Z_t^T)^T + H * g_t g_t^T
            let i_gz = &eye - &g_t * z_t.transpose();
            let mut p_tt = &i_gz * &p * i_gz.transpose() + (&g_t * g_t.transpose()) * ssm.h;
            symmetrize_inplace(&mut p_tt);

            k_gain.push(k_t);

            if t + 1 < t_len {
                a = t_t * &a_tt;
                p = t_t * &p_tt * t_t.transpose() + q_t;
                symmetrize_inplace(&mut p);
            }
        } else {
            v.push(f64::NAN);
            a_filt.push(a.clone());
            k_gain.push(DVector::zeros(m));

            if t + 1 < t_len {
                a = t_t * &a;
                p = t_t * &p * t_t.transpose() + q_t;
                symmetrize_inplace(&mut p);
            }
        }
    }

    // Keep PI referenced via exact constant sanity check
    debug_assert!((LN_2PI - (2.0 * PI).ln()).abs() < 1e-15);

    Ok(KalmanFilterCache {
        state_dim: m,
        n_time: t_len,
        log_likelihood,
        a_pred,
        p_pred,
        a_filt,
        v,
        f_var,
        k_gain,
        observed,
    })
}

/// Exact Kalman filter + Rauch-Tung-Striebel (RTS) disturbance smoother (Durbin & Koopman 2012,
/// Section 4.4.4, Eqs. 4.44 & 4.69), returning exact smoothed state means `E[alpha_t | y]` and
/// full smoothed state covariances `V_t = Cov(alpha_t | y) = P_t - P_t N_{t-1} P_t`.
// @method: bsts-rts-smoother
pub fn kalman_filter_and_smoother(ssm: &SsmMatrices, y: &[f64]) -> Result<KalmanFilterOutput> {
    let cache = kalman_filter(ssm, y)?;
    let m = cache.state_dim;
    let t_len = cache.n_time;

    let mut r_prev = vec![DVector::<f64>::zeros(m); t_len];
    let mut n_prev = vec![DMatrix::<f64>::zeros(m, m); t_len];

    let mut r = DVector::<f64>::zeros(m);
    let mut n_mat = DMatrix::<f64>::zeros(m, m);

    for t in (0..t_len).rev() {
        let z_t = ssm.z.at(t);
        let t_t = ssm.t_mat.at(t);
        if cache.observed[t] {
            let f_inv = 1.0 / cache.f_var[t];
            let l_t = t_t - &cache.k_gain[t] * z_t.transpose();
            r = z_t * (cache.v[t] * f_inv) + l_t.transpose() * &r;
            n_mat = (z_t * z_t.transpose()) * f_inv + l_t.transpose() * &n_mat * &l_t;
            symmetrize_inplace(&mut n_mat);
        } else {
            r = t_t.transpose() * &r;
            n_mat = t_t.transpose() * &n_mat * t_t;
            symmetrize_inplace(&mut n_mat);
        }
        r_prev[t] = r.clone();
        n_prev[t] = n_mat.clone();
    }

    let mut predicted_means = Vec::with_capacity(t_len * m);
    let mut filtered_means = Vec::with_capacity(t_len * m);
    let mut smoothed_means = Vec::with_capacity(t_len * m);
    let mut smoothed_variances = Vec::with_capacity(t_len * m);
    let mut smoothed_covs = Vec::with_capacity(t_len * m * m);

    for t in 0..t_len {
        let a_hat = &cache.a_pred[t] + &cache.p_pred[t] * &r_prev[t];
        let mut v_mat = &cache.p_pred[t] - &cache.p_pred[t] * &n_prev[t] * &cache.p_pred[t];
        symmetrize_inplace(&mut v_mat);

        for i in 0..m {
            predicted_means.push(cache.a_pred[t][i]);
            filtered_means.push(cache.a_filt[t][i]);
            smoothed_means.push(a_hat[i]);
            smoothed_variances.push(v_mat[(i, i)].max(0.0));
        }
        for i in 0..m {
            for j in 0..m {
                smoothed_covs.push(v_mat[(i, j)]);
            }
        }
    }

    Ok(KalmanFilterOutput {
        state_dim: m,
        n_time: t_len,
        log_likelihood: cache.log_likelihood,
        one_step_errors: cache.v,
        innovation_variances: cache.f_var,
        predicted_means,
        filtered_means,
        smoothed_means,
        smoothed_variances,
        smoothed_covs,
    })
}

/// Sample a zero-mean Gaussian vector with PSD covariance `cov` via symmetric eigendecomposition
/// (handles rank-deficient PSD matrices without failing Cholesky).
fn sample_zero_mean_mvn_psd<R: Rng + ?Sized>(cov: &DMatrix<f64>, rng: &mut R) -> DVector<f64> {
    let m = cov.nrows();
    let eig = SymmetricEigen::new(cov.clone());
    let mut z = DVector::<f64>::zeros(m);
    for i in 0..m {
        let lam = eig.eigenvalues[i];
        if lam > 1e-15 {
            let g: f64 = StandardNormal.sample(rng);
            z[i] = lam.sqrt() * g;
        }
    }
    &eig.eigenvectors * z
}

/// Exact Durbin-Koopman (2002) simulation smoother reusing the already-computed
/// Kalman filter gains `K_t` and innovation variances `F_t` from `cache` (zero
/// covariance refactorization!):
///
/// 1. Simulate unconditional trajectory `(alpha^+, y^+)` from the model
///    (`alpha_0^+ ~ N(a_0, P_0)`, `eta_t^+ ~ N(0, Q_t)`, `eps_t^+ ~ N(0, H)`).
/// 2. Compute zero-mean residualized series `y_t^* = y_t - y_t^+` (missing wherever `y_t` is missing).
/// 3. Filter `y^*` with zero initial mean `a_0^* = 0` reusing `K_t`, run backward disturbance
///    recursion `r_{t-1}^*`, and reconstruct `alpha_hat^* = E_0[alpha | y^*]` via Koopman's
///    fast forward recursion `alpha_hat_{t+1}^* = T_t alpha_hat_t^* + Q_t r_t^*`.
/// 4. Return exact joint posterior draw `alpha_tilde = alpha^+ + alpha_hat^* ~ p(alpha | y, theta)`.
// @method: bsts-dk-smoother
pub fn durbin_koopman_draw<R: Rng + ?Sized>(
    ssm: &SsmMatrices,
    y: &[f64],
    cache: &KalmanFilterCache,
    rng: &mut R,
) -> Result<Vec<DVector<f64>>> {
    let m = ssm.state_dim;
    let t_len = ssm.n_time;
    let sigma_obs = ssm.h.sqrt();

    // 1. Simulate unconditional (alpha^+, y^+)
    let mut alpha_plus = Vec::with_capacity(t_len);
    let mut a_cur = ssm.a0.clone();
    if let Some(ref p0_sd) = ssm.p0_diag_sd {
        for i in 0..m {
            if p0_sd[i] > 0.0 {
                let g: f64 = StandardNormal.sample(rng);
                a_cur[i] += p0_sd[i] * g;
            }
        }
    } else {
        a_cur += sample_zero_mean_mvn_psd(&ssm.p0, rng);
    }

    let mut y_star = vec![f64::NAN; t_len];
    for t in 0..t_len {
        let z_t = ssm.z.at(t);
        if cache.observed[t] {
            let eps: f64 = if sigma_obs > 0.0 {
                sigma_obs * randn(rng)
            } else {
                0.0
            };
            let y_plus = z_t.dot(&a_cur) + eps;
            y_star[t] = y[t] - y_plus;
        }
        alpha_plus.push(a_cur.clone());

        if t + 1 < t_len {
            let t_t = ssm.t_mat.at(t);
            let mut next = t_t * &a_cur;
            if let Some(ref q_sd_tv) = ssm.q_diag_sd {
                let q_sd = q_sd_tv.at(t);
                for i in 0..m {
                    if q_sd[i] > 0.0 {
                        let g: f64 = StandardNormal.sample(rng);
                        next[i] += q_sd[i] * g;
                    }
                }
            } else {
                next += sample_zero_mean_mvn_psd(ssm.rqr.at(t), rng);
            }
            a_cur = next;
        }
    }

    // 2. Fast vector-only forward filter on y^* with a_0^* = 0 reusing K_t
    let mut v_star = vec![0.0_f64; t_len];
    let mut a_star = DVector::<f64>::zeros(m);
    for t in 0..t_len {
        let z_t = ssm.z.at(t);
        let t_t = ssm.t_mat.at(t);
        if cache.observed[t] {
            let vt = y_star[t] - z_t.dot(&a_star);
            v_star[t] = vt;
            if t + 1 < t_len {
                a_star = t_t * &a_star + &cache.k_gain[t] * vt;
            }
        } else if t + 1 < t_len {
            a_star = t_t * &a_star;
        }
    }

    // 3. Backward smoothing cumulant recursion:
    // r_after[t] holds r_t (cumulant strictly after time t); r_minus_1 holds r_{-1}.
    let mut r_after = vec![DVector::<f64>::zeros(m); t_len];
    let mut r = DVector::<f64>::zeros(m);
    for t in (0..t_len).rev() {
        r_after[t] = r.clone();
        let z_t = ssm.z.at(t);
        let t_t = ssm.t_mat.at(t);
        if cache.observed[t] {
            let f_inv = 1.0 / cache.f_var[t];
            // L_t^T r = T_t^T r - Z_t * (K_t^T r)  [avoids forming m x m matrix L_t!]
            let kt_r = cache.k_gain[t].dot(&r);
            r = t_t.transpose() * &r + z_t * (v_star[t] * f_inv - kt_r);
        } else {
            r = t_t.transpose() * &r;
        }
    }
    let r_minus_1 = r;

    // 4. Koopman's exact forward state smoother on zero-mean y^* + add alpha^+
    let mut alpha_hat_star = &ssm.p0 * &r_minus_1;
    let mut draw = Vec::with_capacity(t_len);
    for t in 0..t_len {
        draw.push(&alpha_plus[t] + &alpha_hat_star);
        if t + 1 < t_len {
            let t_t = ssm.t_mat.at(t);
            let q_t = ssm.rqr.at(t);
            alpha_hat_star = t_t * &alpha_hat_star + q_t * &r_after[t];
        }
    }

    Ok(draw)
}

/// Draw `n_draws` independent Durbin-Koopman (2002) trajectories and return their
/// Monte Carlo mean and marginal variance (`T * state_dim` row-major).
pub fn durbin_koopman_mc_summary(
    ssm: &SsmMatrices,
    y: &[f64],
    n_draws: usize,
    seed: u64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if n_draws == 0 {
        return Err(BfError::InvalidInput("n_draws must be >= 1".into()));
    }
    let cache = kalman_filter(ssm, y)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let m = ssm.state_dim;
    let n_time = ssm.n_time;
    let total = n_time * m;
    let mut sum = vec![0.0_f64; total];
    let mut sum2 = vec![0.0_f64; total];
    for _ in 0..n_draws {
        let draw = durbin_koopman_draw(ssm, y, &cache, &mut rng)?;
        for t in 0..n_time {
            for i in 0..m {
                let v = draw[t][i];
                sum[t * m + i] += v;
                sum2[t * m + i] += v * v;
            }
        }
    }
    let nd = n_draws as f64;
    let mut mean = vec![0.0_f64; total];
    let mut var = vec![0.0_f64; total];
    for idx in 0..total {
        let mu = sum[idx] / nd;
        mean[idx] = mu;
        var[idx] = (sum2[idx] / nd - mu * mu).max(0.0);
    }
    Ok((mean, var))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_kalman_local_level_and_dk_matches_rts() {
        // Local level with a missing observation at t = 2
        let y = vec![1.2, 2.5, f64::NAN, 3.1, 2.8, 4.0];
        let ssm = SsmMatrices {
            state_dim: 1,
            n_time: y.len(),
            h: 0.49, // sigma_obs = 0.7
            a0: DVector::from_vec(vec![1.0]),
            p0: DMatrix::from_element(1, 1, 4.0),
            z: TimeVarying::Constant(DVector::from_vec(vec![1.0])),
            t_mat: TimeVarying::Constant(DMatrix::from_element(1, 1, 1.0)),
            rqr: TimeVarying::Constant(DMatrix::from_element(1, 1, 0.25)),
            q_diag_sd: Some(TimeVarying::Constant(DVector::from_vec(vec![0.5]))),
            p0_diag_sd: Some(DVector::from_vec(vec![2.0])),
        };

        let rts = kalman_filter_and_smoother(&ssm, &y).unwrap();
        assert!(rts.one_step_errors[2].is_nan());
        assert!((rts.one_step_errors[0] - 0.2).abs() < 1e-14);

        let cache = kalman_filter(&ssm, &y).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let n_mc = 15_000;
        let mut sum = vec![0.0; y.len()];
        let mut sum2 = vec![0.0; y.len()];
        for _ in 0..n_mc {
            let draw = durbin_koopman_draw(&ssm, &y, &cache, &mut rng).unwrap();
            for t in 0..y.len() {
                sum[t] += draw[t][0];
                sum2[t] += draw[t][0] * draw[t][0];
            }
        }
        for t in 0..y.len() {
            let mc_mean = sum[t] / (n_mc as f64);
            let mc_var = sum2[t] / (n_mc as f64) - mc_mean * mc_mean;
            assert!(
                (mc_mean - rts.smoothed_means[t]).abs() < 0.025,
                "t={t}: mc_mean={mc_mean} vs rts={}",
                rts.smoothed_means[t]
            );
            assert!(
                (mc_var - rts.smoothed_variances[t]).abs() < 0.03,
                "t={t}: mc_var={mc_var} vs rts={}",
                rts.smoothed_variances[t]
            );
        }
    }
}
