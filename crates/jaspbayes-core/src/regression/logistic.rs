//! Bayesian Logistic Regression / BMA matching `BAS::bas.glm` (Li & Clyde, 2018, JASA).
//!
//! Fits each candidate logistic model via damped IRLS / Newton-Raphson with Cholesky solves,
//! computes the exact Schur-complement Wald quadratic form `Q = b^T I_schur b`, and evaluates
//! exact marginal likelihoods & posterior shrinkage factors across all 8 `BAS::bas.glm` priors
//! (`CCH`, `robust`, `intrinsic`, `beta.prime`, `g.prior`, `EB.local`, `BIC`, `AIC`) in parallel.

use std::collections::HashSet;

use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::error::{BfError, Result};
use crate::math::quad::quad_finite;
use crate::regression::{
    assemble_bma, BasLogisticConfig, BasLogisticPrior, BasLogisticResult, EvaluatedModel, TermSpace,
};

struct LogisticFit {
    beta: DVector<f64>,
    se: Vec<f64>,
    deviance: f64,
    i00: f64,
    q_quad: f64,
    converged: bool,
}

/// Damped IRLS / Newton-Raphson solver for (optionally weighted) logistic regression `logit(p) = X * beta`.
/// Column 0 of design matrix is always the intercept `1.0`.
fn fit_logistic_irls(
    y: &[f64],
    x_cols: &[Vec<f64>],
    predictors: &[usize],
    weights: Option<&[f64]>,
) -> LogisticFit {
    let n = y.len();
    let k = predictors.len();
    let d = k + 1;

    let (sum_w, sum_wy) = match weights {
        Some(ws) => {
            let sw: f64 = ws.iter().sum();
            let swy: f64 = y.iter().zip(ws).map(|(&yi, &wi)| wi * yi).sum();
            (sw.max(1e-12), swy)
        }
        None => (n as f64, y.iter().sum::<f64>()),
    };
    let obs_w = |i: usize| -> f64 { weights.map_or(1.0, |ws| ws[i]) };

    let y_mean = (sum_wy / sum_w).clamp(1e-6, 1.0 - 1e-6);
    let mut beta = DVector::zeros(d);
    beta[0] = (y_mean / (1.0 - y_mean)).ln();

    let eval_deviance = |b: &DVector<f64>| -> f64 {
        let mut dev = 0.0;
        for i in 0..n {
            let wi = obs_w(i);
            if wi <= 0.0 {
                continue;
            }
            let mut eta = b[0];
            for (r, &jr) in predictors.iter().enumerate() {
                eta += b[r + 1] * x_cols[jr][i];
            }
            let log1p_exp = if eta > 0.0 {
                eta + (-eta).exp().ln_1p()
            } else {
                eta.exp().ln_1p()
            };
            dev += 2.0 * wi * (log1p_exp - y[i] * eta);
        }
        dev
    };

    let mut cur_dev = eval_deviance(&beta);
    let mut converged = false;

    let mut info = DMatrix::zeros(d, d);
    let mut grad = DVector::zeros(d);

    for _iter in 0..60 {
        info.fill(0.0);
        grad.fill(0.0);

        for i in 0..n {
            let wi = obs_w(i);
            if wi <= 0.0 {
                continue;
            }
            let mut eta = beta[0];
            for (r, &jr) in predictors.iter().enumerate() {
                eta += beta[r + 1] * x_cols[jr][i];
            }
            let p = if eta >= 0.0 {
                1.0 / (1.0 + (-eta).exp())
            } else {
                let e = eta.exp();
                e / (1.0 + e)
            };
            let w = wi * (p * (1.0 - p)).max(1e-14);
            let resid = wi * (y[i] - p);

            grad[0] += resid;
            info[(0, 0)] += w;
            for (r, &jr) in predictors.iter().enumerate() {
                let xr = x_cols[jr][i];
                grad[r + 1] += xr * resid;
                let wxr = w * xr;
                info[(0, r + 1)] += wxr;
                info[(r + 1, 0)] += wxr;
                for (c, &jc) in predictors.iter().enumerate().skip(r) {
                    let val = wxr * x_cols[jc][i];
                    info[(r + 1, c + 1)] += val;
                    if c != r {
                        info[(c + 1, r + 1)] += val;
                    }
                }
            }
        }

        let delta = match info.clone().cholesky() {
            Some(chol) => chol.solve(&grad),
            None => {
                let mut reg = info.clone();
                for j in 0..d {
                    reg[(j, j)] += 1e-8;
                }
                match reg.cholesky() {
                    Some(chol) => chol.solve(&grad),
                    None => break,
                }
            }
        };

        let mut step = 1.0;
        let mut next_beta = &beta + &delta;
        let mut next_dev = eval_deviance(&next_beta);
        while (!next_dev.is_finite() || next_dev > cur_dev + 1e-10) && step > 1e-6 {
            step *= 0.5;
            next_beta = &beta + &delta * step;
            next_dev = eval_deviance(&next_beta);
        }

        let max_delta = delta
            .iter()
            .map(|v| (v * step).abs())
            .fold(0.0_f64, f64::max);
        let dev_diff = (cur_dev - next_dev).abs();
        beta = next_beta;
        cur_dev = next_dev;

        if max_delta < 1e-11 && dev_diff < 1e-12 {
            converged = true;
            break;
        }
    }

    info.fill(0.0);
    for i in 0..n {
        let wi = obs_w(i);
        if wi <= 0.0 {
            continue;
        }
        let mut eta = beta[0];
        for (r, &jr) in predictors.iter().enumerate() {
            eta += beta[r + 1] * x_cols[jr][i];
        }
        let p = if eta >= 0.0 {
            1.0 / (1.0 + (-eta).exp())
        } else {
            let e = eta.exp();
            e / (1.0 + e)
        };
        let w = wi * (p * (1.0 - p)).max(1e-14);
        info[(0, 0)] += w;
        for (r, &jr) in predictors.iter().enumerate() {
            let xr = x_cols[jr][i];
            let wxr = w * xr;
            info[(0, r + 1)] += wxr;
            info[(r + 1, 0)] += wxr;
            for (c, &jc) in predictors.iter().enumerate().skip(r) {
                let val = wxr * x_cols[jc][i];
                info[(r + 1, c + 1)] += val;
                if c != r {
                    info[(c + 1, r + 1)] += val;
                }
            }
        }
    }

    let i00 = info[(0, 0)].max(1e-14);

    let se = match info.clone().cholesky() {
        Some(chol) => {
            let inv = chol.inverse();
            (0..d).map(|j| inv[(j, j)].max(0.0).sqrt()).collect()
        }
        None => {
            let mut reg = info.clone();
            for j in 0..d {
                reg[(j, j)] += 1e-8;
            }
            match reg.cholesky() {
                Some(chol) => {
                    let inv = chol.inverse();
                    (0..d).map(|j| inv[(j, j)].max(0.0).sqrt()).collect()
                }
                None => vec![f64::NAN; d],
            }
        }
    };

    let q_quad = if k == 0 {
        0.0
    } else {
        let mut q = 0.0;
        let mut b_dot_ib0 = 0.0;
        for r in 0..k {
            b_dot_ib0 += beta[r + 1] * info[(r + 1, 0)];
            for c in 0..k {
                q += beta[r + 1] * info[(r + 1, c + 1)] * beta[c + 1];
            }
        }
        (q - (b_dot_ib0 * b_dot_ib0) / i00).max(0.0)
    };

    LogisticFit {
        beta,
        se,
        deviance: cur_dev,
        i00,
        q_quad,
        converged,
    }
}

/// Evaluate exact `(log_bf_g, shrinkage)` for a tCCH prior:
///
///   t = v * u in (0, 1), u = 1 / (1 + g) = t / v
///   p(t) ∝ t^(alpha/2 - 1) * (1 - t)^(beta/2 - 1) * (1 + (theta - 1) * t)^(-r) * exp(-s * t / (2v))
///
/// Uses singularity-eliminating power substitutions on `(0, 0.5)` and `(0.5, 1)` so Gauss-Kronrod
/// achieves ~14-digit precision for ANY `alpha > 0, beta > 0`.
fn tcch_log_bf_and_shrinkage(
    k: usize,
    q: f64,
    alpha: f64,
    beta: f64,
    s: f64,
    r: f64,
    v: f64,
    theta: f64,
) -> (f64, f64) {
    let kf = k as f64;
    let a_half = 0.5 * alpha;
    let b_half = 0.5 * beta;
    let half_s_over_v = 0.5 * s / v;
    let half_q_over_v = 0.5 * q / v;

    let integrate_beta_kernel = |p0: f64, p1: f64, extra: &dyn Fn(f64) -> f64| -> f64 {
        let log_left_c = p0 * 0.5_f64.ln() - p0.ln();
        let left_log = |x: f64| -> f64 {
            if x <= 0.0 || x >= 1.0 {
                return f64::NEG_INFINITY;
            }
            let t = 0.5 * x.powf(1.0 / p0);
            if t <= 0.0 || t >= 1.0 {
                return f64::NEG_INFINITY;
            }
            log_left_c + (p1 - 1.0) * (1.0 - t).ln() + extra(t)
        };

        let log_right_c = p1 * 0.5_f64.ln() - p1.ln();
        let right_log = |x: f64| -> f64 {
            if x <= 0.0 || x >= 1.0 {
                return f64::NEG_INFINITY;
            }
            let one_minus_t = 0.5 * x.powf(1.0 / p1);
            let t = 1.0 - one_minus_t;
            if t <= 0.0 || t >= 1.0 {
                return f64::NEG_INFINITY;
            }
            log_right_c + (p0 - 1.0) * t.ln() + extra(t)
        };

        let mut shift = f64::NEG_INFINITY;
        for i in 1..16 {
            let x = i as f64 / 16.0;
            shift = shift.max(left_log(x)).max(right_log(x));
        }
        if !shift.is_finite() {
            return f64::NEG_INFINITY;
        }
        let il = quad_finite(
            |x| {
                let val = left_log(x) - shift;
                if val < -740.0 || !val.is_finite() {
                    0.0
                } else {
                    val.exp()
                }
            },
            0.0,
            1.0,
            0.0,
            1e-11,
            200,
        )
        .value;
        let ir = quad_finite(
            |x| {
                let val = right_log(x) - shift;
                if val < -740.0 || !val.is_finite() {
                    0.0
                } else {
                    val.exp()
                }
            },
            0.0,
            1.0,
            0.0,
            1e-11,
            200,
        )
        .value;
        let total = il + ir;
        if total <= 0.0 || !total.is_finite() {
            f64::NEG_INFINITY
        } else {
            shift + total.ln()
        }
    };

    let extra_prior = |t: f64| -> f64 {
        let r_term = if r != 0.0 {
            -r * (1.0 + (theta - 1.0) * t).ln()
        } else {
            0.0
        };
        r_term - half_s_over_v * t
    };
    let extra_post = |t: f64| -> f64 { extra_prior(t) - half_q_over_v * t };

    let log_z = integrate_beta_kernel(a_half, b_half, &extra_prior);
    let log_num = integrate_beta_kernel(a_half + 0.5 * kf, b_half, &extra_post);
    let log_t_num = integrate_beta_kernel(a_half + 0.5 * kf + 1.0, b_half, &extra_post);

    if !log_z.is_finite() || !log_num.is_finite() {
        return (f64::NEG_INFINITY, 0.0);
    }

    let log_bf = log_num - log_z - 0.5 * kf * v.ln();
    let e_t = (log_t_num - log_num).exp();
    let shrinkage = (1.0 - e_t / v).clamp(0.0, 1.0);
    (log_bf, shrinkage)
}

/// Exact `(log_marg, shrinkage)` for `bas_glm_logistic` matching `BAS::bas.glm`.
pub(crate) fn logistic_log_marg_and_shrinkage(
    n: usize,
    k: usize,
    deviance: f64,
    i00: f64,
    q: f64,
    prior: BasLogisticPrior,
) -> (f64, f64) {
    let nf = n as f64;
    let kf = k as f64;

    if matches!(prior, BasLogisticPrior::Bic) {
        return (-0.5 * deviance - 0.5 * kf * nf.ln(), 1.0);
    }
    if matches!(prior, BasLogisticPrior::Aic) {
        return (-0.5 * deviance - kf, 1.0);
    }

    let base = -0.5 * deviance - 0.5 * i00.ln() + 0.5 * (2.0 * std::f64::consts::PI).ln();
    if k == 0 {
        return (base, 1.0);
    }

    match prior {
        BasLogisticPrior::GPrior { g } => {
            let gv = if g > 0.0 { g } else { nf };
            let lm = base - 0.5 * kf * (1.0 + gv).ln() - 0.5 * q / (1.0 + gv);
            (lm, gv / (1.0 + gv))
        }
        BasLogisticPrior::EbLocal => {
            let g_hat = (q / kf - 1.0).max(0.0);
            let lm = base - 0.5 * kf * (1.0 + g_hat).ln() - 0.5 * q / (1.0 + g_hat);
            (lm, g_hat / (1.0 + g_hat))
        }
        BasLogisticPrior::Cch { alpha, beta, s } => {
            let (log_bf, shrink) = tcch_log_bf_and_shrinkage(k, q, alpha, beta, s, 0.0, 1.0, 1.0);
            (base + log_bf, shrink)
        }
        BasLogisticPrior::Robust => {
            let v = (nf + 1.0) / (kf + 1.0);
            let (log_bf, shrink) = tcch_log_bf_and_shrinkage(k, q, 1.0, 2.0, 0.0, 0.0, v, 1.0);
            (base + log_bf, shrink)
        }
        BasLogisticPrior::BetaPrime => {
            let beta = (nf - kf - 1.5).max(0.5);
            let (log_bf, shrink) = tcch_log_bf_and_shrinkage(k, q, 0.5, beta, 0.0, 0.0, 1.0, 1.0);
            (base + log_bf, shrink)
        }
        BasLogisticPrior::Intrinsic => {
            let v = (nf + kf + 1.0) / (kf + 1.0);
            let theta = nf / (nf + kf + 1.0);
            let (log_bf, shrink) = tcch_log_bf_and_shrinkage(k, q, 1.0, 1.0, 0.0, 1.0, v, theta);
            (base + log_bf, shrink)
        }
        BasLogisticPrior::Bic | BasLogisticPrior::Aic => unreachable!(),
    }
}

fn evaluate_logistic_model(
    y: &[f64],
    x_cols: &[Vec<f64>],
    mask: &[bool],
    space: &TermSpace,
    config: &BasLogisticConfig,
) -> EvaluatedModel {
    let p = x_cols.len();
    let predictors: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(j, &inc)| if inc { Some(j) } else { None })
        .collect();
    let k = predictors.len();
    let k_free = space.k_free(mask);
    let p_free = space.p_free();
    let log_prior_raw = config.model_prior.log_prior(k_free, p_free);

    let fit = fit_logistic_irls(y, x_cols, &predictors, config.weights.as_deref());
    let (log_marg, shrinkage) = if !fit.converged && !fit.deviance.is_finite() {
        (f64::NEG_INFINITY, 0.0)
    } else {
        logistic_log_marg_and_shrinkage(y.len(), k, fit.deviance, fit.i00, fit.q_quad, config.prior)
    };

    let mut cond_mean = vec![0.0; p + 1];
    let mut cond_sd = vec![0.0; p + 1];
    cond_mean[0] = fit.beta[0];
    cond_sd[0] = if fit.se[0].is_finite() {
        fit.se[0]
    } else {
        0.0
    };

    let sd_scale = if config.prior.is_ic() {
        1.0
    } else {
        shrinkage.max(0.0).sqrt()
    };

    for (r, &jr) in predictors.iter().enumerate() {
        cond_mean[jr + 1] = shrinkage * fit.beta[r + 1];
        let se = if fit.se[r + 1].is_finite() {
            fit.se[r + 1]
        } else {
            0.0
        };
        cond_sd[jr + 1] = sd_scale * se;
    }

    EvaluatedModel {
        mask: mask.to_vec(),
        predictors,
        log_marg,
        log_prior_raw,
        fit_stat: fit.deviance,
        shrinkage,
        df_resid: f64::INFINITY,
        cond_mean,
        cond_sd,
    }
}

/// Run Bayesian Logistic Regression with Bayesian Model Averaging (BMA),
/// matching `BAS::bas.glm(..., family = binomial())`.
pub fn bas_glm_logistic(
    y: &[f64],
    x_cols: &[Vec<f64>],
    names: &[String],
    config: &BasLogisticConfig,
) -> Result<BasLogisticResult> {
    config.prior.validate()?;
    config.model_prior.validate()?;
    let n = y.len();
    let p = x_cols.len();
    if n < 3 {
        return Err(BfError::InvalidInput(
            "bas_glm_logistic requires at least 3 observations".into(),
        ));
    }
    if names.len() != p {
        return Err(BfError::InvalidInput(format!(
            "names length {} does not match predictor count {}",
            names.len(),
            p
        )));
    }
    if y.iter().any(|&v| !v.is_finite() || v < 0.0 || v > 1.0) {
        return Err(BfError::InvalidInput(
            "logistic response y must be in [0, 1]".into(),
        ));
    }
    if let Some(ws) = &config.weights {
        if ws.len() != n {
            return Err(BfError::InvalidInput(format!(
                "weights length {} does not match observation count {}",
                ws.len(),
                n
            )));
        }
        if ws.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(BfError::InvalidInput(
                "logistic weights must be finite and non-negative".into(),
            ));
        }
        let wy: f64 = y.iter().zip(ws).map(|(&yi, &wi)| wi * yi).sum();
        let w_tot: f64 = ws.iter().sum();
        if wy <= 0.0 || wy >= w_tot {
            return Err(BfError::InvalidInput(
                "weighted logistic response y must contain positive mass for both 0s and 1s".into(),
            ));
        }
    } else {
        let y_sum: f64 = y.iter().sum();
        if y_sum <= 0.0 || y_sum >= n as f64 {
            return Err(BfError::InvalidInput(
                "logistic response y must contain both 0s and 1s".into(),
            ));
        }
    }
    for (j, col) in x_cols.iter().enumerate() {
        if col.len() != n {
            return Err(BfError::InvalidInput(format!(
                "predictor column {} has length {}, expected {}",
                j,
                col.len(),
                n
            )));
        }
        if col.iter().any(|v| !v.is_finite()) {
            return Err(BfError::InvalidInput(format!(
                "predictor column {} contains non-finite values",
                j
            )));
        }
    }

    let space = TermSpace::new(
        p,
        &config.include_always,
        config.groups.as_deref(),
        config.parents.as_deref(),
    )?;
    let p_free = space.p_free();
    let mut null_predictors: Vec<usize> = (0..p).filter(|&j| space.fixed_mask[j]).collect();
    null_predictors.sort_unstable();

    let exact = p_free <= config.exact_max_p;
    let evaluated: Vec<EvaluatedModel> = if exact {
        let masks = space.enumerate_valid_masks();
        masks
            .par_iter()
            .map(|mask| evaluate_logistic_model(y, x_cols, mask, &space, config))
            .collect()
    } else {
        let chains = config.mcmc_chains.max(1);
        let iters = config.mcmc_iterations.max(500);
        let chain_masks: Vec<Vec<Vec<bool>>> = (0..chains)
            .into_par_iter()
            .map(|c| {
                let mut rng = StdRng::seed_from_u64(
                    config
                        .seed
                        .wrapping_add((c as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                );
                let mut current = space.fixed_mask.clone();
                if c > 0 {
                    for unit in &space.free_units {
                        if rng.gen_bool(0.25) {
                            for &col_idx in unit {
                                current[col_idx] = true;
                            }
                        }
                    }
                    space.close_heredity(&mut current);
                }
                let mut cur_eval =
                    evaluate_logistic_model(y, x_cols, &current, &space, config);
                let mut cur_score = cur_eval.log_marg + cur_eval.log_prior_raw;
                let mut visited = HashSet::new();
                visited.insert(current.clone());

                for _ in 0..iters {
                    let mut prop = current.clone();
                    if rng.gen_bool(0.75) || p_free < 2 {
                        let ui = rng.gen_range(0..p_free);
                        let target_on = !prop[space.free_units[ui][0]];
                        for &col_idx in &space.free_units[ui] {
                            prop[col_idx] = target_on;
                        }
                    } else {
                        let inc: Vec<usize> = (0..p_free)
                            .filter(|&ui| prop[space.free_units[ui][0]])
                            .collect();
                        let exc: Vec<usize> = (0..p_free)
                            .filter(|&ui| !prop[space.free_units[ui][0]])
                            .collect();
                        if !inc.is_empty() && !exc.is_empty() {
                            let i1 = inc[rng.gen_range(0..inc.len())];
                            let i2 = exc[rng.gen_range(0..exc.len())];
                            for &col_idx in &space.free_units[i1] {
                                prop[col_idx] = false;
                            }
                            for &col_idx in &space.free_units[i2] {
                                prop[col_idx] = true;
                            }
                        } else {
                            let ui = rng.gen_range(0..p_free);
                            let target_on = !prop[space.free_units[ui][0]];
                            for &col_idx in &space.free_units[ui] {
                                prop[col_idx] = target_on;
                            }
                        }
                    }
                    if !space.is_hereditary(&prop) {
                        continue;
                    }
                    let prop_eval =
                        evaluate_logistic_model(y, x_cols, &prop, &space, config);
                    let prop_score = prop_eval.log_marg + prop_eval.log_prior_raw;
                    visited.insert(prop.clone());
                    let log_acc = prop_score - cur_score;
                    if log_acc >= 0.0 || rng.gen::<f64>().ln() < log_acc {
                        current = prop;
                        cur_eval = prop_eval;
                        cur_score = prop_score;
                    }
                }
                let _ = cur_eval;
                visited.into_iter().collect()
            })
            .collect();

        let mut unique: HashSet<Vec<bool>> = HashSet::new();
        unique.insert(space.fixed_mask.clone());
        for cm in chain_masks {
            for m in cm {
                unique.insert(m);
            }
        }
        let masks: Vec<Vec<bool>> = unique.into_iter().collect();
        masks
            .par_iter()
            .map(|mask| evaluate_logistic_model(y, x_cols, mask, &space, config))
            .collect()
    };

    let n_models_evaluated = evaluated.len();
    let (models, coefficients) =
        assemble_bma(evaluated, names, &null_predictors, config.credible_interval);

    Ok(BasLogisticResult {
        n,
        n_predictors: p,
        n_models_evaluated,
        exact,
        models,
        coefficients,
    })
}
