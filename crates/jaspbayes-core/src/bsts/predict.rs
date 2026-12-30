//! Burn-in suggestion (`Boom::SuggestBurnLogLikelihood` / `bsts::SuggestBurn`),
//! model summaries (`bsts::summary.bsts`), and $h$-step posterior predictive forecasting
//! (`bsts::predict.bsts`).

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::bma::sorted_quantile_type7;
use crate::bsts::components::ComponentDraws;
use crate::bsts::distributions::randn;
use crate::bsts::sampler::BstsFit;
use crate::error::{BfError, Result};

/// Summary metrics matching `bsts::summary.bsts`.
#[derive(Debug, Clone)]
pub struct BstsSummary {
    pub burn: usize,
    pub retained_draws: usize,
    /// Posterior mean of `sigma_obs` over retained draws.
    pub residual_sd: f64,
    /// Sample SD (N - 1 denominator) of the mean one-step prediction errors across time.
    pub prediction_sd: f64,
    /// `1 - residual_sd^2 / var(y_observed)`.
    pub rsquare: f64,
    /// Harvey's goodness of fit `1 - sum(mean_err^2) / SST(diff(y))` (`NaN` if `y` has missing values).
    pub relative_gof: f64,
}

/// Output of `predict_bsts` matching `bsts::predict.bsts`.
#[derive(Debug, Clone)]
pub struct BstsPredictResult {
    pub horizon: usize,
    pub n_draws: usize,
    /// Flat row-major `n_draws * horizon` posterior predictive draws.
    pub distribution: Vec<f64>,
    /// Posterior predictive mean per horizon step (`horizon`).
    pub mean: Vec<f64>,
    /// Posterior predictive median per horizon step (`horizon`).
    pub median: Vec<f64>,
    /// Lower quantile bound per horizon step (`horizon`).
    pub lower: Vec<f64>,
    /// Upper quantile bound per horizon step (`horizon`).
    pub upper: Vec<f64>,
    pub quantiles: (f64, f64),
}

/// Exact `Boom::SuggestBurnLogLikelihood` + `bsts::SuggestBurn` burn-in selection.
///
/// Looks at the last `round(proportion * niter)` entries of `log_likelihood`, computes
/// their 0.90 quantile (R Type-7 interpolation), and returns the 0-based index of the
/// first draw whose log-likelihood reaches or exceeds that threshold (clamped to
/// `1..=niter - 1` when `niter > 1`, matching `bsts::SuggestBurn`).
// @method: bsts-suggest-burn
pub fn suggest_burn(log_likelihood: &[f64], proportion: f64) -> usize {
    let niter = log_likelihood.len();
    if niter <= 1 || !proportion.is_finite() || proportion <= 0.0 {
        return 0;
    }
    let prop = proportion.min(1.0);
    let cutpoint = ((prop * (niter as f64)).round() as usize).clamp(1, niter);
    let mut tail: Vec<f64> = log_likelihood[niter - cutpoint..niter]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if tail.is_empty() {
        return 1.min(niter - 1);
    }
    tail.sort_by(|a, b| a.total_cmp(b));
    let threshold = sorted_quantile_type7(&tail, 0.9);
    let mut burn = log_likelihood
        .iter()
        .position(|&v| v.is_finite() && v >= threshold)
        .unwrap_or(niter);
    if burn >= niter {
        burn = niter - 1;
    }
    if burn == 0 {
        burn = 1;
    }
    burn
}

/// Compute `bsts::summary.bsts` model-fit diagnostics (`residual_sd`, `prediction_sd`,
/// `rsquare`, and Harvey's `relative_gof`) after discarding `burn` draws.
// @method: bsts-summary
pub fn summarize_bsts(fit: &BstsFit, burn: usize) -> Result<BstsSummary> {
    if fit.niter == 0 || burn >= fit.niter {
        return Err(BfError::InvalidInput(format!(
            "burn ({burn}) must be strictly less than niter ({})",
            fit.niter
        )));
    }
    let n_ret = fit.niter - burn;
    let residual_sd = fit.sigma_obs[burn..fit.niter].iter().sum::<f64>() / (n_ret as f64);

    let obs_vals: Vec<f64> = fit
        .original_series
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if obs_vals.len() < 2 {
        return Err(BfError::InsufficientData(
            "At least two finite observations are required to summarize BSTS fit".into(),
        ));
    }
    let y_mean = obs_vals.iter().sum::<f64>() / (obs_vals.len() as f64);
    let y_var = obs_vals
        .iter()
        .map(|v| (v - y_mean).powi(2))
        .sum::<f64>()
        / ((obs_vals.len() - 1) as f64);
    let rsquare = if y_var > 0.0 {
        1.0 - (residual_sd * residual_sd) / y_var
    } else {
        f64::NAN
    };

    let t_len = fit.n_time;
    let mut mean_err = vec![0.0_f64; t_len];
    for m in burn..fit.niter {
        let row = &fit.one_step_prediction_errors[m * t_len..(m + 1) * t_len];
        for t in 0..t_len {
            mean_err[t] += row[t];
        }
    }
    for v in &mut mean_err {
        *v /= n_ret as f64;
    }

    let err_mean = mean_err.iter().sum::<f64>() / (t_len as f64);
    let prediction_sd = if t_len > 1 {
        (mean_err
            .iter()
            .map(|v| (v - err_mean).powi(2))
            .sum::<f64>()
            / ((t_len - 1) as f64))
            .sqrt()
    } else {
        f64::NAN
    };

    let has_missing = fit.original_series.iter().any(|v| !v.is_finite());
    let relative_gof = if has_missing || t_len < 3 {
        f64::NAN
    } else {
        let sse: f64 = mean_err.iter().map(|v| v * v).sum();
        let dy: Vec<f64> = (0..(t_len - 1))
            .map(|t| fit.original_series[t + 1] - fit.original_series[t])
            .collect();
        let dy_mean = dy.iter().sum::<f64>() / (dy.len() as f64);
        let sst: f64 = dy.iter().map(|v| (v - dy_mean).powi(2)).sum();
        if sst > 0.0 {
            1.0 - sse / sst
        } else {
            f64::NAN
        }
    };

    Ok(BstsSummary {
        burn,
        retained_draws: n_ret,
        residual_sd,
        prediction_sd,
        rsquare,
        relative_gof,
    })
}

/// Forward posterior predictive simulation (`bsts::predict.bsts`) for `horizon >= 1` steps.
///
/// Starting from each retained post-burn-in draw `final_state[m]` (`alpha_{T-1}^{(m)}`),
/// propagates every state component forward using draw `m`'s exact transition matrix and
/// innovation variance, adds static/dynamic regression contributions when supplied, and
/// draws Gaussian observation noise `N(0, sigma_obs[m]^2)`.
// @method: bsts-predict
pub fn predict_bsts(
    fit: &BstsFit,
    horizon: usize,
    burn: usize,
    quantiles: (f64, f64),
    seed: u64,
    new_x_static: Option<&[f64]>,
    new_x_dynamic: Option<&[f64]>,
) -> Result<BstsPredictResult> {
    if horizon == 0 {
        return Err(BfError::InvalidInput(
            "Forecast horizon must be >= 1".into(),
        ));
    }
    if fit.niter == 0 || burn >= fit.niter {
        return Err(BfError::InvalidInput(format!(
            "burn ({burn}) must be strictly less than niter ({})",
            fit.niter
        )));
    }
    if !(0.0..=1.0).contains(&quantiles.0)
        || !(0.0..=1.0).contains(&quantiles.1)
        || quantiles.0 > quantiles.1
    {
        return Err(BfError::InvalidInput(
            "quantiles must satisfy 0 <= q_low <= q_high <= 1".into(),
        ));
    }
    if fit.k_static > 0 {
        let Some(xs) = new_x_static else {
            return Err(BfError::InvalidInput(
                "new_x_static is required to forecast a BSTS model with static regression".into(),
            ));
        };
        if xs.len() != horizon * fit.k_static {
            return Err(BfError::InvalidInput(format!(
                "new_x_static length {} != horizon * k_static ({} * {})",
                xs.len(),
                horizon,
                fit.k_static
            )));
        }
        if xs.iter().any(|v| !v.is_finite()) {
            return Err(BfError::InvalidInput(
                "new_x_static contains non-finite values".into(),
            ));
        }
    }

    let dyn_k_total: usize = fit
        .component_draws
        .iter()
        .map(|c| match c {
            ComponentDraws::DynamicRegression { k, .. } => *k,
            _ => 0,
        })
        .sum();
    if dyn_k_total > 0 {
        let Some(xd) = new_x_dynamic else {
            return Err(BfError::InvalidInput(
                "new_x_dynamic is required to forecast a BSTS model with DynamicRegression".into(),
            ));
        };
        if xd.len() != horizon * dyn_k_total {
            return Err(BfError::InvalidInput(format!(
                "new_x_dynamic length {} != horizon * k_dyn ({} * {})",
                xd.len(),
                horizon,
                dyn_k_total
            )));
        }
        if xd.iter().any(|v| !v.is_finite()) {
            return Err(BfError::InvalidInput(
                "new_x_dynamic contains non-finite values".into(),
            ));
        }
    }

    let n_ret = fit.niter - burn;
    let m_dim = fit.state_dim;
    let t_end = fit.n_time;
    let mut distribution = vec![0.0_f64; n_ret * horizon];
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let mut offsets = Vec::with_capacity(fit.component_draws.len());
    let mut off = 0usize;
    for comp in &fit.component_draws {
        offsets.push(off);
        off += comp.state_dim();
    }

    let mut alpha = vec![0.0_f64; m_dim];
    let mut next_buf = vec![0.0_f64; m_dim];

    for (draw_idx, m) in (burn..fit.niter).enumerate() {
        alpha.copy_from_slice(&fit.final_state[m * m_dim..(m + 1) * m_dim]);
        let sig_obs = fit.sigma_obs[m];

        for h in 0..horizon {
            let t_prev = t_end - 1 + h;
            let mut y_hat = 0.0;
            let mut dyn_col_cursor = 0usize;

            for (comp, &c_off) in fit.component_draws.iter().zip(offsets.iter()) {
                match comp {
                    ComponentDraws::LocalLevel { sigma_level, .. } => {
                        let s = sigma_level[m];
                        let eps = s * randn(&mut rng);
                        let next_mu = alpha[c_off] + eps;
                        alpha[c_off] = next_mu;
                        y_hat += next_mu;
                    }
                    ComponentDraws::LocalLinearTrend {
                        sigma_level,
                        sigma_slope,
                        ..
                    } => {
                        let s_l = sigma_level[m];
                        let s_s = sigma_slope[m];
                        let e_l = s_l * randn(&mut rng);
                        let e_s = s_s * randn(&mut rng);
                        let next_mu = alpha[c_off] + alpha[c_off + 1] + e_l;
                        let next_delta = alpha[c_off + 1] + e_s;
                        alpha[c_off] = next_mu;
                        alpha[c_off + 1] = next_delta;
                        y_hat += next_mu;
                    }
                    ComponentDraws::SemilocalLinearTrend {
                        sigma_level,
                        sigma_slope,
                        slope_mean,
                        slope_ar1,
                        ..
                    } => {
                        let s_l = sigma_level[m];
                        let s_s = sigma_slope[m];
                        let d_val = slope_mean[m];
                        let phi = slope_ar1[m];
                        let e_l = s_l * randn(&mut rng);
                        let e_s = s_s * randn(&mut rng);
                        let next_mu = alpha[c_off] + alpha[c_off + 1] + e_l;
                        let next_delta = d_val + phi * (alpha[c_off + 1] - d_val) + e_s;
                        alpha[c_off] = next_mu;
                        alpha[c_off + 1] = next_delta;
                        alpha[c_off + 2] = d_val;
                        y_hat += next_mu;
                    }
                    ComponentDraws::Seasonal {
                        nseasons,
                        season_duration,
                        sigma_seasonal,
                        ..
                    } => {
                        let dim = nseasons - 1;
                        if (t_prev + 1) % (*season_duration) == 0 {
                            let s = sigma_seasonal[m];
                            let sum_prev: f64 = (0..dim).map(|j| alpha[c_off + j]).sum();
                            let eps = s * randn(&mut rng);
                            next_buf[0] = -sum_prev + eps;
                            for j in 1..dim {
                                next_buf[j] = alpha[c_off + j - 1];
                            }
                            alpha[c_off..c_off + dim].copy_from_slice(&next_buf[0..dim]);
                        }
                        y_hat += alpha[c_off];
                    }
                    ComponentDraws::Ar {
                        lags,
                        ar_coefficients,
                        sigma_ar,
                        ..
                    }
                    | ComponentDraws::AutoAr {
                        lags,
                        ar_coefficients,
                        sigma_ar,
                        ..
                    } => {
                        let p = *lags;
                        let phi = &ar_coefficients[m * p..(m + 1) * p];
                        let s = sigma_ar[m];
                        let mut pred = 0.0;
                        for j in 0..p {
                            pred += phi[j] * alpha[c_off + j];
                        }
                        let eps = s * randn(&mut rng);
                        next_buf[0] = pred + eps;
                        for j in 1..p {
                            next_buf[j] = alpha[c_off + j - 1];
                        }
                        alpha[c_off..c_off + p].copy_from_slice(&next_buf[0..p]);
                        y_hat += alpha[c_off];
                    }
                    ComponentDraws::DynamicRegression {
                        k, sigma_dynamic, ..
                    } => {
                        let xd = new_x_dynamic.expect("validated above");
                        let row_start = h * dyn_k_total + dyn_col_cursor;
                        for j in 0..*k {
                            let s = sigma_dynamic[m * (*k) + j];
                            let eps = s * randn(&mut rng);
                            alpha[c_off + j] += eps;
                            y_hat += xd[row_start + j] * alpha[c_off + j];
                        }
                        dyn_col_cursor += *k;
                    }
                }
            }

            if fit.k_static > 0 {
                let xs = new_x_static.expect("validated above");
                let x_row = &xs[h * fit.k_static..(h + 1) * fit.k_static];
                let beta_m = &fit.beta[m * fit.k_static..(m + 1) * fit.k_static];
                for j in 0..fit.k_static {
                    y_hat += x_row[j] * beta_m[j];
                }
            }

            let obs_eps = sig_obs * randn(&mut rng);
            distribution[draw_idx * horizon + h] = y_hat + obs_eps;
        }
    }

    let mut mean = Vec::with_capacity(horizon);
    let mut median = Vec::with_capacity(horizon);
    let mut lower = Vec::with_capacity(horizon);
    let mut upper = Vec::with_capacity(horizon);
    let mut col = vec![0.0_f64; n_ret];

    for h in 0..horizon {
        let mut s = 0.0;
        for d in 0..n_ret {
            let v = distribution[d * horizon + h];
            col[d] = v;
            s += v;
        }
        col.sort_by(|a, b| a.total_cmp(b));
        mean.push(s / (n_ret as f64));
        median.push(sorted_quantile_type7(&col, 0.5));
        lower.push(sorted_quantile_type7(&col, quantiles.0));
        upper.push(sorted_quantile_type7(&col, quantiles.1));
    }

    Ok(BstsPredictResult {
        horizon,
        n_draws: n_ret,
        distribution,
        mean,
        median,
        lower,
        upper,
        quantiles,
    })
}
