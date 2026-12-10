//! Marginal likelihood integration engine for `lmBF`:
//! - 0D (null): exact `0.0`
//! - 1D: peak-stabilized adaptive Gauss-Kronrod quadrature (works for both 1D eigendecomp and 1D Schur)
//! - Multi-D: damped Newton mode-finder -> Laplace approximation -> Parallel RQMC
//!   (Cranley-Patterson shifted Halton) Student-t Importance Sampling!

use std::f64::consts::PI;

use nalgebra::{DMatrix, DVector};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use statrs::function::gamma::ln_gamma;

use crate::error::{BfError, Result};
use crate::lm::integrand::SubModelEvaluator;
use crate::lm::{IntegrationMethod, LmBfConfig, LmBfResult};
use crate::math::qmc::{random_shifts, shifted_halton_point};
use crate::math::quad::quad_log_inf;
use crate::math::special::{logsumexp, norm_ppf};

/// Integrate `exp(log_target(u))` over `R^m` to compute `log BF10` against the intercept-only null model.
pub fn integrate_submodel(eval: &SubModelEvaluator, cfg: &LmBfConfig) -> Result<LmBfResult> {
    let m = eval.dim();
    if m == 0 {
        return Ok(LmBfResult {
            log_bf10: 0.0,
            rel_error: 0.0,
            backend: "null".to_string(),
        });
    }

    if m == 1 {
        let r = eval.suff.g_rscales[0];
        let u0 = (r * r).ln();
        let (log_bf10, rel_err) = quad_log_inf(|u| eval.log_target(&[u]), u0, 2.0, 1e-10, 200);
        if !log_bf10.is_finite() {
            return Err(BfError::Numerical(
                "1D quadrature failed to produce a finite Bayes factor".into(),
            ));
        }
        return Ok(LmBfResult {
            log_bf10,
            rel_error: rel_err,
            backend: eval.backend_name().to_string(),
        });
    }

    // Multi-dimensional integration (m >= 2):
    // 1. Find mode u_hat and negative-Hessian covariance Sigma = (-H)^-1
    let (u_hat, f_hat, chol_cov, log_det_cov) = find_mode_and_covariance(eval)?;

    // Laplace approximation: log_bf_laplace = f(u_hat) + 0.5*m*ln(2*pi) + 0.5*ln|Sigma|
    let log_bf_laplace = f_hat + 0.5 * (m as f64) * (2.0 * PI).ln() + 0.5 * log_det_cov;

    if cfg.method == IntegrationMethod::Laplace {
        return Ok(LmBfResult {
            log_bf10: log_bf_laplace,
            rel_error: f64::NAN,
            backend: format!("{}+laplace", eval.backend_name()),
        });
    }

    // 2. Parallel RQMC multivariate Student-t importance sampling centered at (u_hat, scale^2 * Sigma)
    let df_prop = 5.0; // Heavy tails guarantee finite importance-weight variance
    let scale_factor = 1.15;
    let l_prop = &chol_cov * scale_factor;
    let log_det_prop = log_det_cov + 2.0 * (m as f64) * scale_factor.ln();

    // Use R = 8 independent randomized QMC replicates so we get BOTH low-discrepancy variance
    // reduction AND an exact, unbiased replicate-based standard error!
    let n_replicates = 8usize;
    let total_iters = cfg.iterations.max(800);
    let per_rep = (total_iters / n_replicates).max(100);

    // Pre-generate deterministic Cranley-Patterson shifts (dim = m + 1: m normals + 1 chi-square radial draw)
    let mut master_rng = ChaCha8Rng::seed_from_u64(cfg.seed);
    let rep_shifts: Vec<Vec<f64>> = (0..n_replicates)
        .map(|_| random_shifts(m + 1, &mut master_rng))
        .collect();

    // Multivariate Student-t log-density constant:
    // log p_t(u) = ln Gamma((df+m)/2) - ln Gamma(df/2) - 0.5*m*ln(df*pi) - 0.5*log|Sigma_prop|
    //              - 0.5*(df+m) * ln(1 + ||L^{-1}(u - u_hat)||^2 / df)
    let mf = m as f64;
    let log_prop_const = ln_gamma(0.5 * (df_prop + mf))
        - ln_gamma(0.5 * df_prop)
        - 0.5 * mf * (df_prop * PI).ln()
        - 0.5 * log_det_prop;

    // Evaluate all replicates in parallel!
    let rep_log_estimates: Vec<f64> = rep_shifts
        .par_iter()
        .map(|shifts| {
            let mut u_qmc = vec![0.0; m + 1];
            let mut z = DVector::zeros(m);
            let mut u_vec = vec![0.0; m];
            let mut log_weights = Vec::with_capacity(per_rep);

            for idx in 0..per_rep {
                shifted_halton_point(idx as u64, shifts, &mut u_qmc);
                for j in 0..m {
                    z[j] = norm_ppf(u_qmc[j], 0.0, 1.0);
                }

                // Exact inverse-CDF of Chi-Square(df = 5) via statrs Gamma
                let w_chi2 = chi2_ppf(u_qmc[m], df_prop);
                let radial = (df_prop / w_chi2).sqrt();

                // y_scaled = radial * z  =>  ||L^{-1}(u - u_hat)||^2 = radial^2 * ||z||^2
                let quad_z = z.norm_squared() * radial * radial;
                let step = &l_prop * (&z * radial);
                for j in 0..m {
                    u_vec[j] = u_hat[j] + step[j];
                }

                let log_f = eval.log_target(&u_vec);
                let log_q = log_prop_const - 0.5 * (df_prop + mf) * (quad_z / df_prop).ln_1p();
                let lw = log_f - log_q;
                if lw.is_finite() {
                    log_weights.push(lw);
                } else {
                    log_weights.push(f64::NEG_INFINITY);
                }
            }

            logsumexp(&log_weights) - (per_rep as f64).ln()
        })
        .collect();

    // Combine replicate estimates in log-space safely
    let shift = rep_log_estimates
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !shift.is_finite() {
        return Err(BfError::Numerical(
            "Importance sampling produced no finite weights".into(),
        ));
    }

    let scaled_ests: Vec<f64> = rep_log_estimates
        .iter()
        .map(|&le| (le - shift).exp())
        .collect();
    let r_f = scaled_ests.len() as f64;
    let mean_est = scaled_ests.iter().sum::<f64>() / r_f;
    let var_est = scaled_ests
        .iter()
        .map(|&e| (e - mean_est).powi(2))
        .sum::<f64>()
        / (r_f - 1.0).max(1.0);
    let se_est = (var_est / r_f).sqrt();

    let log_bf10 = shift + mean_est.ln();
    let rel_error = if mean_est > 0.0 {
        se_est / mean_est
    } else {
        f64::NAN
    };

    Ok(LmBfResult {
        log_bf10,
        rel_error,
        backend: format!("{}+rqmc-is", eval.backend_name()),
    })
}

/// Inverse CDF of Chi-Square(df) using `statrs::distribution::Gamma`.
#[inline]
fn chi2_ppf(p: f64, df: f64) -> f64 {
    use statrs::distribution::{ContinuousCDF, Gamma};
    // Chi2(df) == Gamma(shape = df/2, rate = 1/2)
    let g = Gamma::new(0.5 * df, 0.5).expect("df > 0");
    g.inverse_cdf(p.clamp(1e-15, 1.0 - 1e-15)).max(1e-12)
}

/// Find the posterior mode of `log_target(u)` via damped Newton with Armijo backtracking,
/// returning `(u_hat, f_hat, cholesky_L_of_cov, log_det_cov)`.
pub(crate) fn find_mode_and_covariance(
    eval: &SubModelEvaluator,
) -> Result<(Vec<f64>, f64, DMatrix<f64>, f64)> {
    let m = eval.dim();
    let mut u: Vec<f64> = eval.suff.g_rscales.iter().map(|&r| (r * r).ln()).collect();
    let mut f_cur = eval.log_target(&u);

    for _iter in 0..40 {
        let (grad, hess) = eval.grad_and_hessian(&u);
        if grad.norm() < 1e-6 {
            break;
        }

        // Negative Hessian H_neg = -H; ensure SPD via eigendecomposition eigenvalue clamping
        let neg_h = -&hess;
        let eig = neg_h.symmetric_eigen();
        let inv_eigs: DVector<f64> = eig.eigenvalues.map(|ev| 1.0 / ev.max(1e-2));
        let cov_approx =
            &eig.eigenvectors * DMatrix::from_diagonal(&inv_eigs) * eig.eigenvectors.transpose();

        let mut dir = &cov_approx * &grad;
        // Cap max step norm for stability
        let step_norm = dir.norm();
        if step_norm > 4.0 {
            dir *= 4.0 / step_norm;
        }

        // Backtracking line search
        let mut alpha = 1.0;
        let mut accepted = false;
        let mut cand = vec![0.0; m];
        while alpha > 1e-5 {
            for i in 0..m {
                cand[i] = (u[i] + alpha * dir[i]).clamp(-30.0, 30.0);
            }
            let f_cand = eval.log_target(&cand);
            if f_cand.is_finite() && f_cand > f_cur {
                u = cand.clone();
                f_cur = f_cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    // Final curvature at mode (upper clamp 1e12 handles up to N = 10^12 without flattening Laplace)
    let (_grad, hess) = eval.grad_and_hessian(&u);
    let neg_h = -&hess;
    let eig = neg_h.symmetric_eigen();
    let clamped_eigs: DVector<f64> = eig.eigenvalues.map(|ev| ev.clamp(1e-2, 1e12));
    let inv_eigs: DVector<f64> = clamped_eigs.map(|ev| 1.0 / ev);
    let cov = &eig.eigenvectors * DMatrix::from_diagonal(&inv_eigs) * eig.eigenvectors.transpose();

    let chol = cov
        .cholesky()
        .ok_or_else(|| BfError::Numerical("Covariance at mode is not SPD".into()))?;
    let l = chol.l();
    let mut log_det_cov = 0.0;
    for i in 0..m {
        log_det_cov += 2.0 * l[(i, i)].ln();
    }

    Ok((u, f_cur, l, log_det_cov))
}
