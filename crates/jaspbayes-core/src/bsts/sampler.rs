//! Full Gibbs MCMC driver for Bayesian Structural Time Series (`fit_bsts` / `fit_bsts_with_progress`),
//! cooperative cancellation, timeout handling, and intercept ambiguity removal.

use std::sync::Arc;
use std::time::Instant;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::bsts::components::{assemble_ssm, ComponentDraws, LiveComponent, SdPriorSpec, StateComponentSpec};
use crate::bsts::distributions::sample_sd_from_chisq_posterior;
use crate::bsts::kalman::{durbin_koopman_draw, kalman_filter};
use crate::bsts::predict::suggest_burn;
use crate::bsts::regression::{
    build_spike_slab_prior, sample_spike_slab_step, SpikeSlabPriorSpec,
};
use crate::error::{BfError, Result};

/// Progress and cooperative cancellation callback: `(completed_draws, total_draws, phase) -> keep_going`.
pub type BstsProgressCallback = Arc<dyn Fn(usize, usize, &str) -> bool + Send + Sync>;

/// Full configuration for fitting a Gaussian Bayesian Structural Time Series model.
#[derive(Debug, Clone)]
pub struct BstsConfig {
    /// Observed time series (`NaN` denotes missing observations).
    pub y: Vec<f64>,
    /// One or more state components (`LocalLevel`, `LocalLinearTrend`, `SemilocalLinearTrend`,
    /// `Seasonal`, `Ar`, `AutoAr`, `DynamicRegression`).
    pub components: Vec<StateComponentSpec>,
    /// Optional static regression design matrix (flat row-major `T * K`).
    pub x_static: Option<Vec<f64>>,
    /// Number of columns `K` in `x_static` (`0` if no static regression).
    pub k_static: usize,
    /// Optional column names for static regression (`K`).
    pub static_col_names: Option<Vec<String>>,
    /// Optional observation SD prior (used only when `k_static == 0`; defaults to
    /// `SdPrior(sdy, sample_size = 0.01, upper_limit = 1.2 * sdy)` matching `bsts:::.SetDefaultPrior`).
    pub sigma_obs_prior: Option<SdPriorSpec>,
    /// Static regression spike-and-slab prior specification (used when `k_static > 0`).
    pub spike_slab_prior: SpikeSlabPriorSpec,
    /// Number of MCMC draws to sample.
    pub niter: usize,
    /// Deterministic PRNG seed (`ChaCha8Rng`).
    pub seed: u64,
    /// Optional wall-clock timeout in seconds (gracefully truncates collected draws like `bsts::BstsOptions`).
    pub timeout_seconds: Option<f64>,
    /// Whether to apply `bsts:::.RemoveInterceptAmbiguity` (absorb first all-ones column into first `"trend"`).
    pub remove_intercept_ambiguity: bool,
}

impl BstsConfig {
    pub fn new(y: Vec<f64>, components: Vec<StateComponentSpec>, niter: usize) -> Self {
        Self {
            y,
            components,
            x_static: None,
            k_static: 0,
            static_col_names: None,
            sigma_obs_prior: None,
            spike_slab_prior: SpikeSlabPriorSpec::default(),
            niter,
            seed: 42,
            timeout_seconds: None,
            remove_intercept_ambiguity: true,
        }
    }
}

/// Complete MCMC posterior fit returned by `fit_bsts` / `fit_bsts_with_progress`.
#[derive(Debug, Clone)]
pub struct BstsFit {
    pub n_time: usize,
    pub state_dim: usize,
    pub k_static: usize,
    pub niter: usize,
    pub requested_niter: usize,
    pub timed_out: bool,
    pub original_series: Vec<f64>,
    pub observed_mask: Vec<bool>,
    /// Posterior draws of observation SD `sigma_obs` (`niter`).
    pub sigma_obs: Vec<f64>,
    /// Marginal Gaussian log-likelihood `ln p(y | theta^{(m)})` at each draw (`niter`).
    pub log_likelihood: Vec<f64>,
    /// One-step-ahead prediction errors `v_t^{(m)}` (flat row-major `niter * T`; `0.0` at missing `y_t` matching `bsts`).
    pub one_step_prediction_errors: Vec<f64>,
    /// Named per-component state contributions `(name, flat row-major niter * T)`.
    /// Includes `"regression"` as the final entry when static regression is present.
    pub state_contributions: Vec<(String, Vec<f64>)>,
    /// Static regression coefficient draws (flat row-major `niter * K`; empty when `k_static == 0`).
    pub beta: Vec<f64>,
    /// Prior inclusion probabilities used for static regression (`K`; empty when `k_static == 0`).
    pub prior_inclusion_probabilities: Vec<f64>,
    /// Index of the static regression column absorbed into `"trend"` (if any).
    pub absorbed_intercept_column: Option<usize>,
    /// Final time-point state draws `alpha_{T-1}^{(m)}` (flat row-major `niter * state_dim`).
    pub final_state: Vec<f64>,
    /// Per-component parameter draws (order matches `config.components`).
    pub component_draws: Vec<ComponentDraws>,
    /// Default suggested burn-in (`suggest_burn(&log_likelihood, 0.1)`).
    pub suggested_burn: usize,
}

/// Fit a Gaussian Bayesian Structural Time Series model using exact Durbin-Koopman
/// simulation smoothing and conjugate / collapsed SSVS Gibbs sampling.
pub fn fit_bsts(config: &BstsConfig) -> Result<BstsFit> {
    fit_bsts_with_progress(config, None)
}

/// Fit a Gaussian BSTS model with cooperative progress/cancellation callback and optional timeout.
// @method: bsts-gibbs-driver
pub fn fit_bsts_with_progress(
    config: &BstsConfig,
    on_progress: Option<BstsProgressCallback>,
) -> Result<BstsFit> {
    let n_time = config.y.len();
    if n_time < 2 {
        return Err(BfError::InsufficientData(
            "Time series y must have at least 2 time points".into(),
        ));
    }
    if config.components.is_empty() {
        return Err(BfError::InvalidInput(
            "At least one state component is required".into(),
        ));
    }
    if config.niter == 0 {
        return Err(BfError::InvalidInput("niter must be >= 1".into()));
    }
    if let Some(ts) = config.timeout_seconds {
        if !ts.is_finite() && !ts.is_sign_positive() {
            return Err(BfError::InvalidInput(
                "timeout_seconds must be > 0 or +inf".into(),
            ));
        }
        if ts <= 0.0 {
            return Err(BfError::InvalidInput("timeout_seconds must be > 0".into()));
        }
    }

    let observed_mask: Vec<bool> = config.y.iter().map(|v| v.is_finite()).collect();
    let observed_vals: Vec<f64> = config
        .y
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if observed_vals.len() < 2 {
        return Err(BfError::InsufficientData(
            "At least two finite observations of y are required".into(),
        ));
    }
    let y0 = observed_vals[0];
    let y_last = *observed_vals.last().unwrap();
    let mean_y = observed_vals.iter().sum::<f64>() / (observed_vals.len() as f64);
    let var_y = observed_vals
        .iter()
        .map(|v| (v - mean_y).powi(2))
        .sum::<f64>()
        / ((observed_vals.len() - 1) as f64);
    if !var_y.is_finite() || var_y <= 0.0 {
        return Err(BfError::InvalidInput(
            "Observed series y has zero or non-finite variance".into(),
        ));
    }
    let sdy = var_y.sqrt();

    // Compile state components
    let mut live_comps = Vec::with_capacity(config.components.len());
    let mut offsets = Vec::with_capacity(config.components.len());
    let mut state_dim = 0usize;
    for spec in &config.components {
        let comp = LiveComponent::compile(spec, n_time, sdy, y0, y_last)?;
        offsets.push(state_dim);
        state_dim += comp.state_dim();
        live_comps.push(comp);
    }

    // Compile static regression or pure observation SD prior
    let has_regression = config.k_static > 0;
    let compiled_ss = if has_regression {
        let Some(ref x_flat) = config.x_static else {
            return Err(BfError::InvalidInput(
                "x_static must be provided when k_static > 0".into(),
            ));
        };
        Some(build_spike_slab_prior(
            x_flat,
            n_time,
            config.k_static,
            &observed_mask,
            sdy,
            &config.spike_slab_prior,
        )?)
    } else {
        None
    };

    let obs_sd_prior = if !has_regression {
        let sp = config
            .sigma_obs_prior
            .clone()
            .unwrap_or_else(|| SdPriorSpec::new(sdy, 0.01, 1.2 * sdy));
        sp.validate("sigma_obs_prior")?;
        Some(sp)
    } else {
        None
    };

    // Initialize parameters
    let mut sigma_obs = if let Some(ref sp) = obs_sd_prior {
        sp.resolved_initial()
    } else if let Some(ref css) = compiled_ss {
        let sig_guess = (css.prior_ss / css.prior_df).sqrt();
        if css.sigma_upper_limit.is_finite() {
            sig_guess.min(css.sigma_upper_limit)
        } else {
            sig_guess
        }
    } else {
        sdy
    };
    let mut gamma: Vec<bool> = compiled_ss
        .as_ref()
        .map(|c| c.prior_inclusion_probs.iter().map(|&p| p >= 1.0).collect())
        .unwrap_or_default();
    let mut beta: Vec<f64> = vec![0.0; config.k_static];

    let niter = config.niter;
    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);

    // Output buffers
    let mut sigma_obs_draws = Vec::with_capacity(niter);
    let mut log_likelihood_draws = Vec::with_capacity(niter);
    let mut pred_err_draws = Vec::with_capacity(niter * n_time);
    let mut final_state_draws = Vec::with_capacity(niter * state_dim);
    let mut beta_draws = Vec::with_capacity(niter * config.k_static);

    let n_comp = live_comps.len();
    let mut contrib_buffers: Vec<(String, Vec<f64>)> = live_comps
        .iter()
        .map(|c| (c.name().to_string(), Vec::with_capacity(niter * n_time)))
        .collect();
    if has_regression {
        contrib_buffers.push(("regression".to_string(), Vec::with_capacity(niter * n_time)));
    }
    let mut component_draws: Vec<ComponentDraws> = live_comps
        .iter()
        .map(|c| c.init_draws(niter, n_time))
        .collect();

    // Workspace vectors reused across iterations
    let mut reg_contrib = vec![0.0_f64; n_time];
    let mut y_adj = config.y.clone();
    let mut y_star_obs = vec![0.0_f64; observed_vals.len()];

    // Initial forward Kalman filter before draw 0 so the main loop executes exactly 1 KF per iteration
    let mut cur_ssm = assemble_ssm(&live_comps, &offsets, state_dim, n_time, sigma_obs);
    let mut cur_cache = kalman_filter(&cur_ssm, &y_adj)?;

    let start_time = Instant::now();
    let mut last_progress = Instant::now();
    let mut completed = 0usize;
    let mut timed_out = false;

    for m in 0..niter {
        if m > 0 {
            if let Some(limit_s) = config.timeout_seconds {
                if limit_s.is_finite() && start_time.elapsed().as_secs_f64() >= limit_s {
                    timed_out = true;
                    break;
                }
            }
        }
        if let Some(ref cb) = on_progress {
            if m == 0 || m % 32 == 0 || last_progress.elapsed().as_millis() >= 150 {
                last_progress = Instant::now();
                if !cb(m, niter, "bsts_mcmc") {
                    return Err(BfError::Cancelled);
                }
            }
        }

        // 1. Exact Durbin-Koopman draw of full state trajectory alpha | y, theta
        let alpha_traj = durbin_koopman_draw(&cur_ssm, &y_adj, &cur_cache, &mut rng)?;

        // Compute total state contribution & residualized y^* at observed points
        let mut obs_cursor = 0usize;
        for t in 0..n_time {
            let mut state_sum_t = 0.0;
            let a_slice = alpha_traj[t].as_slice();
            for (c_idx, (comp, &off)) in live_comps.iter().zip(offsets.iter()).enumerate() {
                let d = comp.state_dim();
                let contrib_t = comp.contribution(&a_slice[off..off + d], t);
                contrib_buffers[c_idx].1.push(contrib_t);
                state_sum_t += contrib_t;
            }
            if observed_mask[t] {
                y_star_obs[obs_cursor] = config.y[t] - state_sum_t;
                obs_cursor += 1;
            }
        }

        // 2. Update observation model: either Spike-and-Slab (gamma, sigma_obs, beta) or pure sigma_obs
        if let Some(ref css) = compiled_ss {
            sigma_obs = sample_spike_slab_step(css, &y_star_obs, &mut gamma, &mut beta, &mut rng)?;
            let x_flat = config.x_static.as_ref().unwrap();
            let k = config.k_static;
            for t in 0..n_time {
                let mut mu_t = 0.0;
                let row = &x_flat[t * k..(t + 1) * k];
                for j in 0..k {
                    mu_t += row[j] * beta[j];
                }
                reg_contrib[t] = mu_t;
                y_adj[t] = if observed_mask[t] {
                    config.y[t] - mu_t
                } else {
                    f64::NAN
                };
            }
            contrib_buffers[n_comp].1.extend_from_slice(&reg_contrib);
            beta_draws.extend_from_slice(&beta);
        } else if let Some(ref sp) = obs_sd_prior {
            if !sp.fixed {
                let ss: f64 = y_star_obs.iter().map(|v| v * v).sum();
                sigma_obs = sample_sd_from_chisq_posterior(
                    sp.sample_size,
                    sp.prior_ss(),
                    sp.upper_limit,
                    y_star_obs.len(),
                    ss,
                    &mut rng,
                );
            }
        }

        // 3. Update all state component parameters given alpha_traj
        for (c_idx, (comp, &off)) in live_comps.iter_mut().zip(offsets.iter()).enumerate() {
            comp.update_params(&alpha_traj, off, &mut rng);
            comp.record_draw(&mut component_draws[c_idx], &alpha_traj, off);
        }

        // 4. Recompute forward Kalman filter at the newly drawn theta^{(m)}:
        //    - Records exact log_likelihood[m] & one_step_prediction_errors[m] matching theta^{(m)}!
        //    - Feeds directly into iteration m+1's Durbin-Koopman smoother (zero wasted KF passes!).
        cur_ssm = assemble_ssm(&live_comps, &offsets, state_dim, n_time, sigma_obs);
        cur_cache = kalman_filter(&cur_ssm, &y_adj)?;

        sigma_obs_draws.push(sigma_obs);
        log_likelihood_draws.push(cur_cache.log_likelihood);
        for t in 0..n_time {
            // Match bsts 0.9.11 convention: 0.0 for missing observations in one_step_prediction_errors
            pred_err_draws.push(if cur_cache.observed[t] {
                cur_cache.v[t]
            } else {
                0.0
            });
        }
        final_state_draws.extend_from_slice(alpha_traj[n_time - 1].as_slice());
        completed += 1;
    }

    if let Some(ref cb) = on_progress {
        let _ = cb(completed, niter, "bsts_done");
    }

    if timed_out {
        for comp_d in &mut component_draws {
            comp_d.truncate(completed, n_time);
        }
    }

    let prior_inclusion_probabilities = compiled_ss
        .as_ref()
        .map(|c| c.prior_inclusion_probs.clone())
        .unwrap_or_default();

    let suggested_burn = suggest_burn(&log_likelihood_draws, 0.1);

    let mut fit = BstsFit {
        n_time,
        state_dim,
        k_static: config.k_static,
        niter: completed,
        requested_niter: niter,
        timed_out,
        original_series: config.y.clone(),
        observed_mask,
        sigma_obs: sigma_obs_draws,
        log_likelihood: log_likelihood_draws,
        one_step_prediction_errors: pred_err_draws,
        state_contributions: contrib_buffers,
        beta: beta_draws,
        prior_inclusion_probabilities,
        absorbed_intercept_column: None,
        final_state: final_state_draws,
        component_draws,
        suggested_burn,
    };

    if config.remove_intercept_ambiguity && has_regression {
        if let Some(ref x_flat) = config.x_static {
            remove_intercept_ambiguity(&mut fit, x_flat);
        }
    }

    Ok(fit)
}

/// Mirror `bsts:::.RemoveInterceptAmbiguity`:
/// When static regression contains an all-ones intercept column AND the model contains at least
/// one `"trend"` (`LocalLevel`, `LocalLinearTrend`, `SemilocalLinearTrend`) component, absorb the
/// first all-ones column's draws into the first `"trend"` component's state contributions and
/// level entry in `final_state`, subtract them from `"regression"` contributions, and zero the
/// intercept column in `beta`.
// @method: bsts-intercept-ambiguity
fn remove_intercept_ambiguity(fit: &mut BstsFit, x_flat: &[f64]) {
    let k = fit.k_static;
    let n_time = fit.n_time;
    if k == 0 || fit.niter == 0 {
        return;
    }

    // Find first "trend" component (and its starting state coordinate in final_state)
    let mut trend_comp_idx: Option<usize> = None;
    let mut trend_state_offset = 0usize;
    let mut running_offset = 0usize;
    for (idx, comp) in fit.component_draws.iter().enumerate() {
        if comp.is_trend() {
            trend_comp_idx = Some(idx);
            trend_state_offset = running_offset;
            break;
        }
        running_offset += comp.state_dim();
    }
    let Some(t_idx) = trend_comp_idx else {
        return;
    };

    // Find first all-ones column in x_static
    let intercept_col = (0..k).find(|&j| (0..n_time).all(|t| x_flat[t * k + j] == 1.0));
    let Some(j_int) = intercept_col else {
        return;
    };

    let reg_idx = fit.state_contributions.len() - 1;
    let m_dim = fit.state_dim;

    for m in 0..fit.niter {
        let intercept_val = fit.beta[m * k + j_int];
        fit.beta[m * k + j_int] = 0.0;
        fit.final_state[m * m_dim + trend_state_offset] += intercept_val;

        let row_start = m * n_time;
        let row_end = row_start + n_time;
        for v in &mut fit.state_contributions[t_idx].1[row_start..row_end] {
            *v += intercept_val;
        }
        for v in &mut fit.state_contributions[reg_idx].1[row_start..row_end] {
            *v -= intercept_val;
        }
    }
    fit.absorbed_intercept_column = Some(j_int);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bsts::components::AutoArPriorSpec;
    use crate::bsts::distributions::randn;
    use crate::bsts::predict::{predict_bsts, summarize_bsts};

    fn synth_series(n: usize, seed: u64) -> Vec<f64> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut y = Vec::with_capacity(n);
        let mut level = 10.0;
        for t in 0..n {
            level += 0.15 + 0.3 * randn(&mut rng);
            let seas = match t % 4 {
                0 => 2.0,
                1 => -0.5,
                2 => -1.5,
                _ => 0.0,
            };
            y.push(level + seas + 0.5 * randn(&mut rng));
        }
        y
    }

    #[test]
    fn test_fit_local_level_and_predict() {
        let y = synth_series(50, 1);
        let cfg = BstsConfig::new(
            y.clone(),
            vec![StateComponentSpec::LocalLevel {
                name: None,
                sigma_prior: None,
                initial_state_prior: None,
            }],
            300,
        );
        let fit = fit_bsts(&cfg).unwrap();
        assert_eq!(fit.niter, 300);
        assert_eq!(fit.state_dim, 1);
        assert!(fit.log_likelihood.iter().all(|v| v.is_finite()));
        let sum = summarize_bsts(&fit, fit.suggested_burn).unwrap();
        assert!(sum.residual_sd > 0.0 && sum.residual_sd.is_finite());
        assert!(sum.relative_gof.is_finite());

        let pred = predict_bsts(&fit, 5, fit.suggested_burn, (0.025, 0.975), 99, None, None).unwrap();
        assert_eq!(pred.mean.len(), 5);
        for h in 0..5 {
            assert!(pred.lower[h] < pred.mean[h] && pred.mean[h] < pred.upper[h]);
        }
    }

    #[test]
    fn test_fit_all_components_smoke() {
        let mut y = synth_series(48, 2);
        y[10] = f64::NAN;
        y[25] = f64::NAN;

        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let n = y.len();
        let x_dyn: Vec<f64> = (0..n).map(|_| randn(&mut rng)).collect();
        let mut x_stat = Vec::with_capacity(n * 3);
        for _t in 0..n {
            x_stat.push(1.0); // intercept (should be absorbed into trend!)
            x_stat.push(randn(&mut rng));
            x_stat.push(randn(&mut rng));
        }

        let mut cfg = BstsConfig::new(
            y,
            vec![
                StateComponentSpec::SemilocalLinearTrend {
                    name: None,
                    level_sigma_prior: None,
                    slope_sigma_prior: None,
                    slope_mean_prior: None,
                    slope_ar1_prior: None,
                    initial_level_prior: None,
                    initial_slope_prior: None,
                },
                StateComponentSpec::Seasonal {
                    name: None,
                    nseasons: 4,
                    season_duration: 1,
                    sigma_prior: None,
                    initial_state_prior: None,
                    initial_state_mean_vec: None,
                },
                StateComponentSpec::AutoAr {
                    name: None,
                    lags: 2,
                    prior: AutoArPriorSpec::default(),
                    initial_state_sd: None,
                },
                StateComponentSpec::DynamicRegression {
                    name: None,
                    x_dynamic: x_dyn,
                    k_dyn: 1,
                    sigma_priors: None,
                    initial_state_sd: None,
                },
            ],
            120,
        );
        cfg.x_static = Some(x_stat);
        cfg.k_static = 3;
        let fit = fit_bsts(&cfg).unwrap();
        assert_eq!(fit.niter, 120);
        assert_eq!(fit.state_dim, 3 + 3 + 2 + 1);
        assert_eq!(fit.absorbed_intercept_column, Some(0));
        // Intercept column in beta must be strictly zero after absorption
        for m in 0..fit.niter {
            assert_eq!(fit.beta[m * 3], 0.0);
        }
        // Harvey's relative_gof is NaN when y has missing values
        let sum = summarize_bsts(&fit, 20).unwrap();
        assert!(sum.relative_gof.is_nan());
    }

    #[test]
    fn test_cancellation_returns_cancelled() {
        let y = synth_series(30, 5);
        let cfg = BstsConfig::new(
            y,
            vec![StateComponentSpec::LocalLevel {
                name: None,
                sigma_prior: None,
                initial_state_prior: None,
            }],
            500,
        );
        let cb: BstsProgressCallback = Arc::new(|done, _, _| done < 10);
        let err = fit_bsts_with_progress(&cfg, Some(cb)).unwrap_err();
        assert!(matches!(err, BfError::Cancelled));
    }

    #[test]
    fn test_fit_ar_seasonal_duration_and_static_forecast() {
        let mut rng = ChaCha8Rng::seed_from_u64(11);
        let n = 48;
        let mut y = Vec::with_capacity(n);
        let mut ar = 0.0;
        let mut x_stat = Vec::with_capacity(n * 2);
        let seas_vals = [1.5, -0.5, -1.0];
        for t in 0..n {
            ar = 0.55 * ar + 0.4 * randn(&mut rng);
            let x1 = randn(&mut rng);
            let x2 = randn(&mut rng);
            x_stat.push(x1);
            x_stat.push(x2);
            y.push(ar + seas_vals[(t / 2) % 3] + 1.4 * x1 + 0.3 * randn(&mut rng));
        }

        let mut cfg = BstsConfig::new(
            y,
            vec![
                StateComponentSpec::Ar {
                    name: None,
                    lags: 1,
                    sigma_prior: None,
                    initial_state_sd: None,
                },
                StateComponentSpec::Seasonal {
                    name: Some("custom_seas".into()),
                    nseasons: 3,
                    season_duration: 2,
                    sigma_prior: None,
                    initial_state_prior: None,
                    initial_state_mean_vec: None,
                },
            ],
            250,
        );
        cfg.x_static = Some(x_stat);
        cfg.k_static = 2;
        cfg.spike_slab_prior.prior_inclusion_probabilities = Some(vec![1.0, 0.2]);

        let fit = fit_bsts(&cfg).unwrap();
        assert_eq!(fit.niter, 250);
        assert_eq!(fit.absorbed_intercept_column, None);
        assert_eq!(fit.state_contributions[1].0, "custom_seas");
        assert_eq!(fit.state_contributions[2].0, "regression");

        // Forced-inclusion column 0 must be nonzero on every draw and close to 1.4
        let beta0_mean: f64 = (50..250).map(|m| fit.beta[m * 2]).sum::<f64>() / 200.0;
        assert!((beta0_mean - 1.4).abs() < 0.4, "beta0_mean={beta0_mean}");

        // Forecast with new_x_static
        let new_x = vec![1.0, 0.0, -1.0, 0.5, 0.5, -0.5];
        let pred = predict_bsts(&fit, 3, 50, (0.025, 0.975), 77, Some(&new_x), None).unwrap();
        assert_eq!(pred.mean.len(), 3);
        assert!(pred.mean.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_all_zero_column_gets_zero_inclusion_and_timeout_truncates() {
        let y = synth_series(30, 17);
        let mut x_stat = Vec::with_capacity(30 * 2);
        let mut rng = ChaCha8Rng::seed_from_u64(19);
        for _ in 0..30 {
            x_stat.push(0.0); // identically zero column
            x_stat.push(randn(&mut rng));
        }
        let mut cfg = BstsConfig::new(
            y,
            vec![StateComponentSpec::LocalLinearTrend {
                name: None,
                level_sigma_prior: None,
                slope_sigma_prior: None,
                initial_level_prior: None,
                initial_slope_prior: None,
            }],
            200,
        );
        cfg.x_static = Some(x_stat);
        cfg.k_static = 2;
        cfg.spike_slab_prior.prior_inclusion_probabilities = Some(vec![1.0, 0.5]);
        let fit = fit_bsts(&cfg).unwrap();
        assert_eq!(fit.prior_inclusion_probabilities[0], 0.0);
        for m in 0..fit.niter {
            assert_eq!(fit.beta[m * 2], 0.0);
        }

        // Tiny timeout must stop gracefully with >= 1 draw and timed_out == true
        let mut cfg_to = cfg.clone();
        cfg_to.niter = 100_000;
        cfg_to.timeout_seconds = Some(0.002);
        let fit_to = fit_bsts(&cfg_to).unwrap();
        assert!(fit_to.timed_out);
        assert!(fit_to.niter >= 1 && fit_to.niter < 100_000);
        assert_eq!(fit_to.sigma_obs.len(), fit_to.niter);
        assert_eq!(fit_to.final_state.len(), fit_to.niter * fit_to.state_dim);
    }
}
