//! Full parallel RoBTT Bayesian Model Averaging (BMA) ensemble fitting, exact
//! log-space posterior model probabilities & inclusion Bayes factors, and
//! model-averaged / conditional posterior draws and summaries.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand::Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bma::{compute_model_posteriors, inclusion_bfs, sorted_quantile_type7};
use crate::error::{BfError, Result};
use crate::mixed::diagnostics::ParamDiagnosticSummary;
use crate::posterior::{hpd_interval_sorted, summarize_draws, PosteriorDrawSummary};
use crate::robtt::likelihood::{RobttData, RobttModelSpec};
use crate::robtt::sampler::{fit_robtt_model, RobttModelFit, RobttSamplerConfig};

/// Per-component inclusion Bayes factor summary (`Effect`, `Heterogeneity`, `Outliers`,
/// or user-defined custom model-space components).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ComponentBf {
    pub name: String,
    pub n_models: usize,
    pub prior_prob: f64,
    pub post_prob: f64,
    pub bf_incl: f64,
    pub log_bf_incl: f64,
}

/// Per-model summary row within a fitted RoBTT ensemble.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobttModelSummary {
    pub index: usize,
    pub name: String,
    pub likelihood: String,
    pub dim: usize,
    pub prior_weight: f64,
    pub prior_prob: f64,
    pub post_prob: f64,
    pub log_post_prob: f64,
    pub bf_m: f64,
    pub log_bf_m: f64,
    pub log_ml: f64,
    pub re2: f64,
    pub cv: f64,
    pub bridge_n_iter: usize,
    pub rhat_max: f64,
    pub ess_min: f64,
    pub ess_tail_min: f64,
    pub divergences: usize,
    pub max_treedepth_hits: usize,
    pub bfmi_min: f64,
    pub converged: bool,
    pub is_delta_null: bool,
    pub is_rho_null: bool,
    pub is_nu_null: bool,
    pub param_summaries: Vec<ParamDiagnosticSummary>,
}

/// Model-averaged parameter draws across the RoBTT ensemble.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobttAveragedDraws {
    pub delta: Vec<f64>,
    pub rho: Vec<f64>,
    pub nu: Vec<f64>,
    pub mu: Vec<f64>,
    pub sigma2: Vec<f64>,
    pub mu1: Vec<f64>,
    pub mu2: Vec<f64>,
    pub sigma1: Vec<f64>,
    pub sigma2_grp: Vec<f64>,
    pub pooled_sigma: Vec<f64>,
}

/// Model-averaged posterior summaries (`mean`, `sd`, `median`, equal-tailed CI, HPD CI).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobttAveragedSummaries {
    pub delta: PosteriorDrawSummary,
    pub rho: PosteriorDrawSummary,
    pub nu: PosteriorDrawSummary,
    pub mu: PosteriorDrawSummary,
    pub sigma2: PosteriorDrawSummary,
    pub mu1: PosteriorDrawSummary,
    pub mu2: PosteriorDrawSummary,
    pub sigma1: PosteriorDrawSummary,
    pub sigma2_grp: PosteriorDrawSummary,
    pub pooled_sigma: PosteriorDrawSummary,
}

/// Conditional posterior draws (conditioned on each component being active / non-null).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobttConditionalDraws {
    pub delta: Option<Vec<f64>>,
    pub rho: Option<Vec<f64>>,
    pub nu: Option<Vec<f64>>,
}

/// Conditional posterior summaries (conditioned on each component being active / non-null).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobttConditionalSummaries {
    pub delta: Option<PosteriorDrawSummary>,
    pub rho: Option<PosteriorDrawSummary>,
    pub nu: Option<PosteriorDrawSummary>,
}

/// Complete fitted RoBTT BMA ensemble result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobttEnsembleResult {
    pub models: Vec<RobttModelSummary>,
    pub components: Vec<ComponentBf>,
    pub averaged_summaries: RobttAveragedSummaries,
    pub conditional_summaries: RobttConditionalSummaries,
    pub averaged_draws: RobttAveragedDraws,
    pub conditional_draws: RobttConditionalDraws,
    pub n_truncated_removed: usize,
}

/// Allocate integer draw counts `n_m` summing to `total_draws` proportional to `weights`
/// via largest-remainder rounding (Hamilton's method).
fn allocate_mix_counts(weights: &[f64], total_draws: usize) -> Vec<usize> {
    let m = weights.len();
    if m == 0 || total_draws == 0 {
        return vec![0; m];
    }
    let w_sum: f64 = weights
        .iter()
        .copied()
        .filter(|w| w.is_finite() && *w > 0.0)
        .sum();
    if w_sum <= 0.0 {
        return vec![0; m];
    }
    let exact: Vec<f64> = weights
        .iter()
        .map(|&w| {
            if w.is_finite() && w > 0.0 {
                (w / w_sum) * (total_draws as f64)
            } else {
                0.0
            }
        })
        .collect();
    let mut counts: Vec<usize> = exact.iter().map(|&e| e.floor() as usize).collect();
    let used: usize = counts.iter().sum();
    let rem = total_draws.saturating_sub(used);
    let mut fracs: Vec<(usize, f64)> = exact
        .iter()
        .enumerate()
        .map(|(i, &e)| (i, e - e.floor()))
        .collect();
    fracs.sort_by(|a, b| b.1.total_cmp(&a.1));
    for &(idx, _) in fracs.iter().take(rem) {
        counts[idx] += 1;
    }
    counts
}

/// Draw `count` samples from `source` with uniform stratified + deterministic seeded sampling.
fn sample_from_slice(source: &[f64], count: usize, rng: &mut ChaCha8Rng, out: &mut Vec<f64>) {
    let n = source.len();
    if n == 0 || count == 0 {
        return;
    }
    if count == n {
        out.extend_from_slice(source);
        return;
    }
    if count < n {
        // Stratified systematic sampling with random start preserves exact order statistics
        let step = (n as f64) / (count as f64);
        let offset = rng.gen::<f64>() * step;
        for k in 0..count {
            let idx = ((offset + (k as f64) * step).floor() as usize).min(n - 1);
            out.push(source[idx]);
        }
    } else {
        // Full copies plus random remainder
        let full = count / n;
        for _ in 0..full {
            out.extend_from_slice(source);
        }
        let rem = count - full * n;
        for _ in 0..rem {
            let idx = rng.gen_range(0..n);
            out.push(source[idx]);
        }
    }
}

/// Summarize draws allowing `+inf` values (used for model-averaged `nu` when Normal
/// models with `nu = +inf` are included in the ensemble).
fn summarize_draws_allow_inf(draws: &[f64], ci_level: f64) -> PosteriorDrawSummary {
    if draws.iter().all(|v| v.is_finite()) {
        return summarize_draws(draws, ci_level);
    }
    let mut s: Vec<f64> = draws.iter().copied().filter(|v| !v.is_nan()).collect();
    if s.is_empty() {
        return PosteriorDrawSummary {
            mean: f64::NAN,
            sd: f64::NAN,
            median: f64::NAN,
            ci_lower: f64::NAN,
            ci_upper: f64::NAN,
            hpd_lower: f64::NAN,
            hpd_upper: f64::NAN,
        };
    }
    s.sort_by(|a, b| a.total_cmp(b));
    let alpha = 0.5 * (1.0 - ci_level.clamp(0.0, 1.0));
    let quant = |p: f64| -> f64 {
        let n = s.len();
        let idx = p.clamp(0.0, 1.0) * ((n - 1) as f64);
        let lo = idx.floor() as usize;
        let hi = (lo + 1).min(n - 1);
        let frac = idx - (lo as f64);
        if s[lo].is_infinite() || s[hi].is_infinite() {
            if frac == 0.0 { s[lo] } else { s[hi] }
        } else {
            s[lo] + frac * (s[hi] - s[lo])
        }
    };
    let finite_only: Vec<f64> = s.iter().copied().filter(|v| v.is_finite()).collect();
    let (hpd_lower, hpd_upper) = if finite_only.len() == s.len() {
        hpd_interval_sorted(&finite_only, ci_level)
    } else {
        (quant(alpha), quant(1.0 - alpha))
    };
    PosteriorDrawSummary {
        mean: f64::INFINITY,
        sd: f64::NAN,
        median: quant(0.5),
        ci_lower: quant(alpha),
        ci_upper: quant(1.0 - alpha),
        hpd_lower,
        hpd_upper,
    }
}

/// Mix a parameter across fitted models according to `counts[m]`.
fn mix_parameter<F>(
    fits: &[RobttModelFit],
    counts: &[usize],
    seed: u64,
    getter: F,
) -> Vec<f64>
where
    F: Fn(&RobttModelFit) -> &[f64],
{
    let total: usize = counts.iter().sum();
    let mut out = Vec::with_capacity(total);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for (m, &cnt) in counts.iter().enumerate() {
        if cnt > 0 {
            sample_from_slice(getter(&fits[m]), cnt, &mut rng, &mut out);
        }
    }
    out
}

/// Fit an entire RoBTT Bayesian model-averaged ensemble in parallel via Rayon.
///
/// Fits all component models with `nuts-rs` HMC + Meng–Wong bridge sampling, computes
/// exact log-space posterior model probabilities (`compute_model_posteriors`) and
/// inclusion Bayes factors (`inclusion_bfs`) for `Effect`, `Heterogeneity`, `Outliers`,
/// plus any `custom_components`, and produces both model-averaged and conditional
/// posterior draws & summaries.
// @method: robtt-ensemble-bma
pub fn fit_robtt_ensemble(
    data: &RobttData,
    specs: &[RobttModelSpec],
    custom_components: &[(String, Vec<bool>)],
    cfg: &RobttSamplerConfig,
) -> Result<RobttEnsembleResult> {
    if specs.is_empty() {
        return Err(BfError::InvalidInput(
            "RoBTT ensemble requires at least one component model.".into(),
        ));
    }
    for (cname, mask) in custom_components {
        if mask.len() != specs.len() {
            return Err(BfError::InvalidInput(format!(
                "Custom component '{cname}' mask length ({}) must match model count ({}).",
                mask.len(),
                specs.len()
            )));
        }
    }

    // Filter raw data if truncation is specified (matching RoBTT::.check_data)
    let (clean_data, n_truncated_removed) = data.filter_truncated()?;

    // Fit all component models in parallel with deterministic per-model derived seeds
    let fit_results: Vec<Result<RobttModelFit>> = specs
        .par_iter()
        .enumerate()
        .map(|(m_idx, spec)| {
            let mut m_cfg = cfg.clone();
            m_cfg.seed = cfg
                .seed
                .wrapping_add((m_idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            fit_robtt_model(&clean_data, spec, &m_cfg)
        })
        .collect();

    let mut fits = Vec::with_capacity(specs.len());
    for r in fit_results {
        fits.push(r?);
    }

    // Compute exact log-space posterior model probabilities & BF_M
    let n_models = specs.len();
    let log_ev: Vec<f64> = fits
        .iter()
        .map(|f| if f.converged { f.bridge.log_ml } else { f64::NEG_INFINITY })
        .collect();
    let prior_weights: Vec<f64> = specs.iter().map(|s| s.prior_weight).collect();
    let mp = compute_model_posteriors(&log_ev, &prior_weights)?;

    // Build standard + custom component inclusion indicator matrix (`n_models x n_comp`)
    let mut comp_defs: Vec<(String, Vec<bool>)> = Vec::new();
    let effect_mask: Vec<bool> = specs.iter().map(|s| !s.is_delta_null).collect();
    let hetero_mask: Vec<bool> = specs.iter().map(|s| !s.is_rho_null).collect();
    let outlier_mask: Vec<bool> = specs.iter().map(|s| !s.is_nu_null).collect();

    if effect_mask.iter().any(|&b| b) {
        comp_defs.push(("Effect".to_string(), effect_mask.clone()));
    }
    if hetero_mask.iter().any(|&b| b) {
        comp_defs.push(("Heterogeneity".to_string(), hetero_mask.clone()));
    }
    if outlier_mask.iter().any(|&b| b) {
        comp_defs.push(("Outliers".to_string(), outlier_mask.clone()));
    }
    for (cname, cmask) in custom_components {
        comp_defs.push((cname.clone(), cmask.clone()));
    }

    let n_comp = comp_defs.len();
    let mut which_flat = vec![0u8; n_models * n_comp];
    for (c_idx, (_, mask)) in comp_defs.iter().enumerate() {
        for m_idx in 0..n_models {
            if mask[m_idx] {
                which_flat[m_idx * n_comp + c_idx] = 1;
            }
        }
    }
    let inc = inclusion_bfs(
        &which_flat,
        n_models,
        n_comp,
        &mp.log_post_probs,
        &mp.log_prior_probs,
        None,
    )?;

    let mut components = Vec::with_capacity(n_comp);
    for (c_idx, (cname, mask)) in comp_defs.iter().enumerate() {
        components.push(ComponentBf {
            name: cname.clone(),
            n_models: mask.iter().filter(|&&b| b).count(),
            prior_prob: inc.p_incl_prior[c_idx],
            post_prob: inc.p_incl[c_idx],
            bf_incl: inc.bf_incl[c_idx],
            log_bf_incl: inc.log_bf_incl[c_idx],
        });
    }

    // Mix model-averaged posterior draws across all models proportional to P(M | data)
    let n_mix = fits
        .first()
        .map(|f| f.delta_draws.len())
        .unwrap_or(cfg.chains * cfg.draws)
        .max(1);
    let avg_counts = allocate_mix_counts(&mp.post_probs, n_mix);

    let mix_seed = cfg.seed ^ 0xa076_1d64_78bd_642f;
    let avg_delta = mix_parameter(&fits, &avg_counts, mix_seed.wrapping_add(1), |f| &f.delta_draws);
    let avg_rho = mix_parameter(&fits, &avg_counts, mix_seed.wrapping_add(2), |f| &f.rho_draws);
    let avg_nu = mix_parameter(&fits, &avg_counts, mix_seed.wrapping_add(3), |f| &f.nu_draws);
    let avg_mu = mix_parameter(&fits, &avg_counts, mix_seed.wrapping_add(4), |f| &f.mu_draws);
    let avg_sigma2 = mix_parameter(&fits, &avg_counts, mix_seed.wrapping_add(5), |f| &f.sigma2_draws);
    let avg_mu1 = mix_parameter(&fits, &avg_counts, mix_seed.wrapping_add(6), |f| &f.mu1_draws);
    let avg_mu2 = mix_parameter(&fits, &avg_counts, mix_seed.wrapping_add(7), |f| &f.mu2_draws);
    let avg_sigma1 = mix_parameter(&fits, &avg_counts, mix_seed.wrapping_add(8), |f| &f.sigma1_draws);
    let avg_sigma2_grp =
        mix_parameter(&fits, &avg_counts, mix_seed.wrapping_add(9), |f| &f.sigma2_grp_draws);
    let avg_pooled_sigma =
        mix_parameter(&fits, &avg_counts, mix_seed.wrapping_add(10), |f| &f.pooled_sigma_draws);

    // Conditional posteriors (conditioned on each component being active / non-null)
    let mix_conditional =
        |mask: &[bool], seed_off: u64, getter: fn(&RobttModelFit) -> &[f64]| -> Option<Vec<f64>> {
            let cond_w: Vec<f64> = mp
                .post_probs
                .iter()
                .zip(mask.iter())
                .map(|(&p, &active)| if active && p.is_finite() { p } else { 0.0 })
                .collect();
            let sum_w: f64 = cond_w.iter().sum();
            if sum_w <= 0.0 {
                // Fall back to uniform over active models if posterior mass underflowed
                let active_cnt = mask.iter().filter(|&&b| b).count();
                if active_cnt == 0 {
                    return None;
                }
                let fallback_w: Vec<f64> = mask.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
                let counts = allocate_mix_counts(&fallback_w, n_mix);
                return Some(mix_parameter(&fits, &counts, mix_seed.wrapping_add(seed_off), getter));
            }
            let counts = allocate_mix_counts(&cond_w, n_mix);
            Some(mix_parameter(&fits, &counts, mix_seed.wrapping_add(seed_off), getter))
        };

    let cond_delta = mix_conditional(&effect_mask, 101, |f| &f.delta_draws);
    let cond_rho = mix_conditional(&hetero_mask, 102, |f| &f.rho_draws);
    let cond_nu = mix_conditional(&outlier_mask, 103, |f| &f.nu_draws);

    let ci = cfg.ci_level;
    let averaged_summaries = RobttAveragedSummaries {
        delta: summarize_draws(&avg_delta, ci),
        rho: summarize_draws(&avg_rho, ci),
        nu: summarize_draws_allow_inf(&avg_nu, ci),
        mu: summarize_draws(&avg_mu, ci),
        sigma2: summarize_draws(&avg_sigma2, ci),
        mu1: summarize_draws(&avg_mu1, ci),
        mu2: summarize_draws(&avg_mu2, ci),
        sigma1: summarize_draws(&avg_sigma1, ci),
        sigma2_grp: summarize_draws(&avg_sigma2_grp, ci),
        pooled_sigma: summarize_draws(&avg_pooled_sigma, ci),
    };

    let conditional_summaries = RobttConditionalSummaries {
        delta: cond_delta.as_deref().map(|d| summarize_draws(d, ci)),
        rho: cond_rho.as_deref().map(|d| summarize_draws(d, ci)),
        nu: cond_nu.as_deref().map(|d| summarize_draws_allow_inf(d, ci)),
    };

    let mut models = Vec::with_capacity(n_models);
    for (i, (fit, spec)) in fits.into_iter().zip(specs.iter()).enumerate() {
        models.push(RobttModelSummary {
            index: i,
            name: fit.name,
            likelihood: fit.likelihood,
            dim: fit.dim,
            prior_weight: spec.prior_weight,
            prior_prob: mp.prior_probs[i],
            post_prob: mp.post_probs[i],
            log_post_prob: mp.log_post_probs[i],
            bf_m: mp.bf_m[i],
            log_bf_m: mp.log_bf_m[i],
            log_ml: fit.bridge.log_ml,
            re2: fit.bridge.re2,
            cv: fit.bridge.cv,
            bridge_n_iter: fit.bridge.n_iter,
            rhat_max: fit.rhat_max,
            ess_min: fit.ess_min,
            ess_tail_min: fit.ess_tail_min,
            divergences: fit.divergences,
            max_treedepth_hits: fit.max_treedepth_hits,
            bfmi_min: fit.bfmi_min,
            converged: fit.converged,
            is_delta_null: spec.is_delta_null,
            is_rho_null: spec.is_rho_null,
            is_nu_null: spec.is_nu_null,
            param_summaries: fit.param_summaries,
        });
    }

    // Keep unused import warning away if sorted_quantile_type7 is not needed directly
    let _ = sorted_quantile_type7;

    Ok(RobttEnsembleResult {
        models,
        components,
        averaged_summaries,
        conditional_summaries,
        averaged_draws: RobttAveragedDraws {
            delta: avg_delta,
            rho: avg_rho,
            nu: avg_nu,
            mu: avg_mu,
            sigma2: avg_sigma2,
            mu1: avg_mu1,
            mu2: avg_mu2,
            sigma1: avg_sigma1,
            sigma2_grp: avg_sigma2_grp,
            pooled_sigma: avg_pooled_sigma,
        },
        conditional_draws: RobttConditionalDraws {
            delta: cond_delta,
            rho: cond_rho,
            nu: cond_nu,
        },
        n_truncated_removed,
    })
}
