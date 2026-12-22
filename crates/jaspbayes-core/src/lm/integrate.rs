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
use crate::math::quad::{quad_log_inf, quad_log_semi_inf_lower, quad_log_semi_inf_upper};
use crate::math::special::{log_add_exp, logsumexp, norm_ppf};

/// Integrate `exp(log_target(u))` over `R^m` to compute `log BF10` against the intercept-only null model.
// @method: lm-integrate-submodel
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
        let u_prior = (r * r).ln();
        let f = |u: f64| eval.log_target(&[u]);

        // Broad coarse scan to capture BOTH prior-dominated modes (tiny rscale) and
        // strongly shifted data-dominated modes (huge R^2 or N), including bimodal 1D JZS.
        let mut grid: Vec<f64> = vec![
            -40.0, -28.0, -20.0, -14.0, -10.0, -6.0, -3.0, -1.0, 0.0, 1.0, 3.0, 6.0, 10.0, 14.0,
            20.0, 28.0, 40.0, 60.0, 90.0, 140.0,
        ];
        if u_prior.is_finite() {
            grid.push(u_prior);
            grid.push(u_prior - 2.0);
            grid.push(u_prior + 2.0);
        }
        grid.sort_by(|a, b| a.total_cmp(b));
        grid.dedup_by(|a, b| (*a - *b).abs() < 1e-6);

        let vals: Vec<f64> = grid.iter().map(|&u| f(u)).collect();
        let mut modes: Vec<(f64, f64)> = Vec::new();
        for i in 0..grid.len() {
            let vi = vals[i];
            if !vi.is_finite() {
                continue;
            }
            let left_ok = i == 0 || !vals[i - 1].is_finite() || vi >= vals[i - 1];
            let right_ok =
                i + 1 == grid.len() || !vals[i + 1].is_finite() || vi >= vals[i + 1];
            if left_ok && right_ok {
                // Golden-section refine local maximum inside [lo, hi]
                let mut a = if i > 0 { grid[i - 1] } else { grid[i] - 5.0 };
                let mut b = if i + 1 < grid.len() {
                    grid[i + 1]
                } else {
                    grid[i] + 5.0
                };
                const INV_PHI: f64 = 0.6180339887498949;
                let mut c = b - INV_PHI * (b - a);
                let mut d = a + INV_PHI * (b - a);
                let mut fc = f(c);
                let mut fd = f(d);
                for _ in 0..45 {
                    if (b - a).abs() < 1e-10 * (1.0 + a.abs() + b.abs()) {
                        break;
                    }
                    if fc >= fd {
                        b = d;
                        d = c;
                        fd = fc;
                        c = b - INV_PHI * (b - a);
                        fc = f(c);
                    } else {
                        a = c;
                        c = d;
                        fc = fd;
                        d = a + INV_PHI * (b - a);
                        fd = f(d);
                    }
                }
                let um = 0.5 * (a + b);
                let fm = f(um);
                if fm.is_finite()
                    && !modes.iter().any(|&(prev_u, _)| (prev_u - um).abs() < 1e-2)
                {
                    modes.push((um, fm));
                }
            }
        }
        modes.sort_by(|a, b| b.1.total_cmp(&a.1));

        let (log_bf10, rel_err) = if modes.len() >= 2 && (modes[0].1 - modes[1].1).abs() < 35.0 {
            // Bimodal target: split R at midpoint between top two modes so neither peak is missed!
            let (u_lo, u_hi) = if modes[0].0 < modes[1].0 {
                (modes[0].0, modes[1].0)
            } else {
                (modes[1].0, modes[0].0)
            };
            let split = 0.5 * (u_lo + u_hi);
            let (l1, e1) = quad_log_semi_inf_lower(f, split, &[u_lo], 1e-10, 200);
            let (l2, e2) = quad_log_semi_inf_upper(f, split, &[u_hi], 1e-10, 200);
            let total = log_add_exp(l1, l2);
            let err = if total.is_finite() {
                let w1 = if l1.is_finite() { (l1 - total).exp() } else { 0.0 };
                let w2 = if l2.is_finite() { (l2 - total).exp() } else { 0.0 };
                w1 * e1.max(0.0) + w2 * e2.max(0.0)
            } else {
                f64::NAN
            };
            (total, err)
        } else {
            let center = modes.first().map(|&(u, _)| u).unwrap_or(u_prior);
            quad_log_inf(f, center, 2.0, 1e-10, 200)
        };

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

/// Run damped Newton with Armijo backtracking from starting point `u_init`.
fn run_damped_newton(eval: &SubModelEvaluator, u_init: Vec<f64>) -> (Vec<f64>, f64) {
    let m = eval.dim();
    let mut u = u_init;
    let mut f_cur = eval.log_target(&u);
    if !f_cur.is_finite() {
        return (u, f64::NEG_INFINITY);
    }

    for _iter in 0..50 {
        let (grad, hess) = eval.grad_and_hessian(&u);
        if !grad.iter().all(|v| v.is_finite()) || grad.norm() < 1e-6 {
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
        if !step_norm.is_finite() || step_norm == 0.0 {
            break;
        }
        if step_norm > 5.0 {
            dir *= 5.0 / step_norm;
        }

        // Backtracking line search
        let mut alpha = 1.0;
        let mut accepted = false;
        let mut cand = vec![0.0; m];
        while alpha > 1e-6 {
            for i in 0..m {
                cand[i] = (u[i] + alpha * dir[i]).clamp(-150.0, 150.0);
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

    (u, f_cur)
}

/// Find the global posterior mode of `log_target(u)` via multi-start grid + coordinate line scans
/// followed by damped Newton with Armijo backtracking, returning
/// `(u_hat, f_hat, cholesky_L_of_cov, log_det_cov)`.
// @method: lm-laplace-mode
pub(crate) fn find_mode_and_covariance(
    eval: &SubModelEvaluator,
) -> Result<(Vec<f64>, f64, DMatrix<f64>, f64)> {
    let m = eval.dim();
    let u_prior: Vec<f64> = eval
        .suff
        .g_rscales
        .iter()
        .map(|&r| (r * r).ln().clamp(-150.0, 150.0))
        .collect();

    // Multi-start seed pool to avoid trapping in a local prior mode when rscale is tiny or R^2 is high
    let seeds: Vec<Vec<f64>> = vec![
        u_prior.clone(),
        vec![0.0; m],
        vec![4.0; m],
        vec![-4.0; m],
        vec![10.0; m],
    ];
    let mut u_scan = u_prior.clone();
    let mut f_scan = eval.log_target(&u_scan);
    for s in seeds {
        let fs = eval.log_target(&s);
        if fs.is_finite() && (!f_scan.is_finite() || fs > f_scan) {
            u_scan = s;
            f_scan = fs;
        }
    }

    // Two-pass coordinate-wise 1D scan over a wide grid to jump across bimodal valleys
    const COORD_GRID: [f64; 10] = [-20.0, -10.0, -4.0, -1.0, 0.0, 1.0, 4.0, 10.0, 20.0, 35.0];
    for _pass in 0..2 {
        let mut improved = false;
        for i in 0..m {
            let orig = u_scan[i];
            let mut best_ui = orig;
            let mut best_f = f_scan;
            for &g_val in &COORD_GRID {
                u_scan[i] = g_val;
                let fv = eval.log_target(&u_scan);
                if fv.is_finite() && (!best_f.is_finite() || fv > best_f) {
                    best_f = fv;
                    best_ui = g_val;
                }
            }
            u_scan[i] = best_ui;
            if best_ui != orig {
                f_scan = best_f;
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }

    // Run damped Newton from the coordinate-scanned best point (and also from u_prior if distinct)
    let (mut u, mut f_cur) = run_damped_newton(eval, u_scan.clone());
    let dist_sq: f64 = u_scan
        .iter()
        .zip(u_prior.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    if dist_sq > 0.25 {
        let (u2, f2) = run_damped_newton(eval, u_prior);
        if f2.is_finite() && (!f_cur.is_finite() || f2 > f_cur) {
            u = u2;
            f_cur = f2;
        }
    }

    if !f_cur.is_finite() {
        return Err(BfError::Numerical(
            "Mode finder failed to locate a finite posterior mode".into(),
        ));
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
