//! Parallel multi-chain `nuts-rs` Hamiltonian Monte Carlo sampling, Vehtari et al. (2021)
//! convergence diagnostics, and Meng–Wong bridge sampling for single RoBTT models.

use std::collections::HashMap;
use std::sync::Arc;

use nuts_rs::{
    Chain, CpuLogpFunc, CpuMath, CpuMathError, DiagNutsSettings, HasDims, LowRankNutsSettings,
    Settings,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{BfError, Result};
use crate::mixed::diagnostics::{bfmi, summarize_chains, ParamDiagnosticSummary};
use crate::robtt::bridge::{bridge_sample_unconstrained, BridgeMethod, BridgeResult};
use crate::robtt::likelihood::{
    CompiledRobttModel, ConstrainedParams, RobttData, RobttEvalError, RobttModelSpec,
};

/// Sampling and bridge-estimation configuration for RoBTT models and ensembles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobttSamplerConfig {
    pub chains: usize,
    pub warmup: usize,
    pub draws: usize,
    pub thin: usize,
    pub seed: u64,
    pub adapt_delta: f64,
    pub max_treedepth: u64,
    pub bridge_method: BridgeMethod,
    pub bridge_tol: f64,
    pub bridge_max_iter: usize,
    pub ci_level: f64,
}

impl Default for RobttSamplerConfig {
    fn default() -> Self {
        Self {
            chains: 4,
            warmup: 1000,
            draws: 2000,
            thin: 1,
            seed: 42,
            adapt_delta: 0.90,
            max_treedepth: 12,
            bridge_method: BridgeMethod::Warp3,
            bridge_tol: 1e-10,
            bridge_max_iter: 1000,
            ci_level: 0.95,
        }
    }
}

/// Complete single-model NUTS + bridge sampling output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobttModelFit {
    pub name: String,
    pub likelihood: String,
    pub dim: usize,
    pub chains: usize,
    pub draws_per_chain: usize,

    /// Unconstrained posterior chains `chains_u[chain][draw][param]`.
    pub chains_u: Vec<Vec<Vec<f64>>>,
    /// Flattened post-warmup constrained draws across all chains.
    pub mu_draws: Vec<f64>,
    pub sigma2_draws: Vec<f64>,
    pub delta_draws: Vec<f64>,
    pub rho_draws: Vec<f64>,
    pub nu_draws: Vec<f64>,
    pub mu1_draws: Vec<f64>,
    pub mu2_draws: Vec<f64>,
    pub sigma1_draws: Vec<f64>,
    pub sigma2_grp_draws: Vec<f64>,
    pub pooled_sigma_draws: Vec<f64>,

    /// Per-parameter Vehtari et al. (2021) diagnostics & posterior summaries.
    pub param_summaries: Vec<ParamDiagnosticSummary>,
    /// Marginal likelihood & relative MSE from Meng–Wong bridge sampling.
    pub bridge: BridgeResult,

    /// Aggregate MCMC diagnostics.
    pub rhat_max: f64,
    pub ess_min: f64,
    pub ess_tail_min: f64,
    pub divergences: usize,
    pub max_treedepth_hits: usize,
    pub bfmi_min: f64,
    pub converged: bool,
}

struct RobttNutsLogp {
    model: Arc<CompiledRobttModel>,
}

impl HasDims for RobttNutsLogp {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        let mut map = HashMap::with_capacity(1);
        map.insert("unconstrained_parameter".to_string(), self.model.dim as u64);
        map
    }
}

impl CpuLogpFunc for RobttNutsLogp {
    type LogpError = RobttEvalError;
    type ExpandedVector = Vec<f64>;
    type FlowParameters = ();

    fn dim(&self) -> usize {
        self.model.dim
    }

    fn logp(
        &mut self,
        position: &[f64],
        grad: &mut [f64],
    ) -> std::result::Result<f64, Self::LogpError> {
        self.model.eval_logp_and_grad(position, grad).map(|(lp, _)| lp)
    }

    fn expand_vector<R: nuts_rs::rand::Rng + ?Sized>(
        &mut self,
        _rng: &mut R,
        position: &[f64],
    ) -> std::result::Result<Vec<f64>, CpuMathError> {
        Ok(position.to_vec())
    }
}

struct SingleChainOut {
    u_draws: Vec<Vec<f64>>,
    params: Vec<ConstrainedParams>,
    divergences: usize,
    maxdepth_hits: usize,
    energies: Vec<f64>,
}

fn run_single_chain(
    model: Arc<CompiledRobttModel>,
    base_init: &[f64],
    cfg: &RobttSamplerConfig,
    chain_id: u64,
) -> Result<SingleChainOut> {
    use nuts_rs::rand::{rngs::StdRng, RngExt, SeedableRng};

    let dim = model.dim;
    let chain_seed = cfg
        .seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(chain_id.wrapping_mul(1_442_695_040_888_963_407) ^ 0x9e37_79b9_7f4a_7c15);
    let mut rng = StdRng::seed_from_u64(chain_seed);

    // Find valid jittered initial point near empirical center
    let mut init = base_init.to_vec();
    let mut grad_tmp = vec![0.0; dim];
    let mut jitter_scale = 0.25;
    let mut found_init = false;
    for attempt in 0..32 {
        for d in 0..dim {
            init[d] = base_init[d] + rng.random_range(-jitter_scale..jitter_scale);
        }
        if model.eval_logp_and_grad(&init, &mut grad_tmp).is_ok() {
            found_init = true;
            break;
        }
        if attempt % 4 == 3 {
            jitter_scale *= 0.5;
        }
    }
    if !found_init {
        init.copy_from_slice(base_init);
        model
            .eval_logp_and_grad(&init, &mut grad_tmp)
            .map_err(|_| BfError::Numerical("Failed to find valid initial point for RoBTT chain.".into()))?;
    }

    let math = CpuMath::new(RobttNutsLogp {
        model: Arc::clone(&model),
    });

    let thin = cfg.thin.max(1);
    let n_retained = (cfg.draws + thin - 1) / thin;
    let total_iters = cfg.warmup + cfg.draws;

    let mut u_draws = Vec::with_capacity(n_retained);
    let mut params = Vec::with_capacity(n_retained);
    let mut energies = Vec::with_capacity(n_retained);
    let mut divergences = 0usize;
    let mut maxdepth_hits = 0usize;

    // Low-rank mass matrix adaptation captures posterior correlations among
    // (mu, sigma2, delta, rho, nu_p) in low-dimensional RoBTT models (D <= 5),
    // dramatically improving ESS and split-Rhat on correlated/skewed posteriors.
    if dim >= 3 {
        let mut settings = LowRankNutsSettings::default();
        settings.num_tune = cfg.warmup as u64;
        settings.num_draws = cfg.draws as u64;
        settings.maxdepth = cfg.max_treedepth.clamp(5, 20);
        settings.adapt_options.step_size_settings.target_accept = cfg.adapt_delta.clamp(0.5, 0.999);

        let mut sampler = settings.new_chain(chain_id, math, &mut rng).map_err(|e| {
            BfError::Numerical(format!("Failed to initialize RoBTT NUTS chain: {e}"))
        })?;
        sampler.set_position(&init).map_err(|e| {
            BfError::Numerical(format!("Failed to set RoBTT initial position: {e}"))
        })?;

        for step in 0..total_iters {
            let (pos, _expanded, stats, progress) = sampler.expanded_draw().map_err(|e| {
                BfError::Numerical(format!("RoBTT NUTS draw failed at step {step}: {e}"))
            })?;
            if step >= cfg.warmup {
                if progress.diverging {
                    divergences += 1;
                }
                if stats.maxdepth_reached {
                    maxdepth_hits += 1;
                }
                if (step - cfg.warmup) % thin == 0 {
                    let (cp, _) = model.constrain_params(&pos).ok_or_else(|| {
                        BfError::Numerical("Sampled NUTS position outside parameter bounds.".into())
                    })?;
                    u_draws.push(pos.to_vec());
                    params.push(cp);
                    energies.push(stats.point.energy);
                }
            }
        }
    } else {
        let mut settings = DiagNutsSettings::default();
        settings.num_tune = cfg.warmup as u64;
        settings.num_draws = cfg.draws as u64;
        settings.maxdepth = cfg.max_treedepth.clamp(5, 20);
        settings.adapt_options.step_size_settings.target_accept = cfg.adapt_delta.clamp(0.5, 0.999);

        let mut sampler = settings.new_chain(chain_id, math, &mut rng).map_err(|e| {
            BfError::Numerical(format!("Failed to initialize RoBTT NUTS chain: {e}"))
        })?;
        sampler.set_position(&init).map_err(|e| {
            BfError::Numerical(format!("Failed to set RoBTT initial position: {e}"))
        })?;

        for step in 0..total_iters {
            let (pos, _expanded, stats, progress) = sampler.expanded_draw().map_err(|e| {
                BfError::Numerical(format!("RoBTT NUTS draw failed at step {step}: {e}"))
            })?;
            if step >= cfg.warmup {
                if progress.diverging {
                    divergences += 1;
                }
                if stats.maxdepth_reached {
                    maxdepth_hits += 1;
                }
                if (step - cfg.warmup) % thin == 0 {
                    let (cp, _) = model.constrain_params(&pos).ok_or_else(|| {
                        BfError::Numerical("Sampled NUTS position outside parameter bounds.".into())
                    })?;
                    u_draws.push(pos.to_vec());
                    params.push(cp);
                    energies.push(stats.point.energy);
                }
            }
        }
    }

    Ok(SingleChainOut {
        u_draws,
        params,
        divergences,
        maxdepth_hits,
        energies,
    })
}

/// Fit a single RoBTT model using parallel multi-chain `nuts-rs` HMC, Vehtari diagnostics,
/// and Meng–Wong bridge sampling on the unconstrained posterior space.
// @method: robtt-nuts-fit
pub fn fit_robtt_model(
    data: &RobttData,
    spec: &RobttModelSpec,
    cfg: &RobttSamplerConfig,
) -> Result<RobttModelFit> {
    if cfg.chains == 0 || cfg.draws < 4 || cfg.thin == 0 {
        return Err(BfError::InvalidInput(
            "RoBTT sampling requires chains >= 1, draws >= 4, and thin >= 1.".into(),
        ));
    }

    let model = Arc::new(CompiledRobttModel::compile(data, spec)?);
    let base_init = model.empirical_init_unconstrained()?;

    let chain_results: Vec<Result<SingleChainOut>> = (0..cfg.chains)
        .into_par_iter()
        .map(|c| run_single_chain(Arc::clone(&model), &base_init, cfg, c as u64))
        .collect();

    let mut chains_out = Vec::with_capacity(cfg.chains);
    for r in chain_results {
        chains_out.push(r?);
    }

    let draws_per_chain = chains_out.first().map(|c| c.u_draws.len()).unwrap_or(0);
    let total_draws = cfg.chains * draws_per_chain;

    let mut chains_u: Vec<Vec<Vec<f64>>> = Vec::with_capacity(cfg.chains);
    let mut mu_draws = Vec::with_capacity(total_draws);
    let mut sigma2_draws = Vec::with_capacity(total_draws);
    let mut delta_draws = Vec::with_capacity(total_draws);
    let mut rho_draws = Vec::with_capacity(total_draws);
    let mut nu_draws = Vec::with_capacity(total_draws);
    let mut mu1_draws = Vec::with_capacity(total_draws);
    let mut mu2_draws = Vec::with_capacity(total_draws);
    let mut sigma1_draws = Vec::with_capacity(total_draws);
    let mut sigma2_grp_draws = Vec::with_capacity(total_draws);
    let mut pooled_sigma_draws = Vec::with_capacity(total_draws);

    let mut divergences = 0usize;
    let mut max_treedepth_hits = 0usize;
    let mut bfmi_min = f64::INFINITY;

    for ch in chains_out {
        divergences += ch.divergences;
        max_treedepth_hits += ch.maxdepth_hits;
        let b = bfmi(&ch.energies);
        if b.is_finite() && b < bfmi_min {
            bfmi_min = b;
        }
        for p in &ch.params {
            mu_draws.push(p.mu);
            sigma2_draws.push(p.sigma2);
            delta_draws.push(p.delta);
            rho_draws.push(p.rho);
            nu_draws.push(p.nu);
            mu1_draws.push(p.mu1);
            mu2_draws.push(p.mu2);
            sigma1_draws.push(p.sigma1);
            sigma2_grp_draws.push(p.sigma2_grp);
            pooled_sigma_draws.push(p.pooled_sigma);
        }
        chains_u.push(ch.u_draws);
    }
    if !bfmi_min.is_finite() {
        bfmi_min = f64::NAN;
    }

    // Build per-chain slices for Vehtari diagnostics across all active & group parameters
    let slice_chains = |flat: &[f64]| -> Vec<Vec<f64>> {
        (0..cfg.chains)
            .map(|c| flat[c * draws_per_chain..(c + 1) * draws_per_chain].to_vec())
            .collect()
    };

    let mut param_summaries = Vec::new();
    let mut active_rhat_max = 0.0_f64;
    let mut active_ess_min = f64::INFINITY;
    let mut active_ess_tail_min = f64::INFINITY;

    let mut record_param = |name: &str, flat: &[f64], is_active: bool| {
        let ch = slice_chains(flat);
        let s = summarize_chains(name, &ch, cfg.ci_level);
        if is_active {
            if s.rhat.is_finite() && s.rhat > active_rhat_max {
                active_rhat_max = s.rhat;
            }
            if s.ess_bulk.is_finite() && s.ess_bulk < active_ess_min {
                active_ess_min = s.ess_bulk;
            }
            if s.ess_tail.is_finite() && s.ess_tail < active_ess_tail_min {
                active_ess_tail_min = s.ess_tail;
            }
        }
        param_summaries.push(s);
    };

    record_param("mu", &mu_draws, true);
    record_param("sigma2", &sigma2_draws, true);
    if model.idx_delta.is_some() {
        record_param("delta", &delta_draws, true);
    }
    if model.idx_rho.is_some() {
        record_param("rho", &rho_draws, true);
    }
    if model.idx_nu_p.is_some() {
        record_param("nu", &nu_draws, true);
    }
    record_param("mu1", &mu1_draws, false);
    record_param("mu2", &mu2_draws, false);
    record_param("sigma1", &sigma1_draws, false);
    record_param("sigma2_grp", &sigma2_grp_draws, false);
    record_param("pooled_sigma", &pooled_sigma_draws, false);

    if active_rhat_max == 0.0 {
        active_rhat_max = 1.0;
    }
    if !active_ess_min.is_finite() {
        active_ess_min = total_draws as f64;
    }
    if !active_ess_tail_min.is_finite() {
        active_ess_tail_min = total_draws as f64;
    }

    // Bridge sampling on unconstrained posterior draws
    let bridge = bridge_sample_unconstrained(
        &chains_u,
        |u| model.eval_logp_only(u),
        cfg.bridge_method,
        cfg.seed ^ 0xd1b5_4a32_d192_ed03,
        cfg.bridge_tol,
        cfg.bridge_max_iter,
    )?;

    let converged = bridge.converged && bridge.log_ml.is_finite();
    let name = spec
        .name
        .clone()
        .unwrap_or_else(|| format!("robtt_{}", model.family.as_str()));

    Ok(RobttModelFit {
        name,
        likelihood: model.family.as_str().to_string(),
        dim: model.dim,
        chains: cfg.chains,
        draws_per_chain,
        chains_u,
        mu_draws,
        sigma2_draws,
        delta_draws,
        rho_draws,
        nu_draws,
        mu1_draws,
        mu2_draws,
        sigma1_draws,
        sigma2_grp_draws,
        pooled_sigma_draws,
        param_summaries,
        bridge,
        rhat_max: active_rhat_max,
        ess_min: active_ess_min,
        ess_tail_min: active_ess_tail_min,
        divergences,
        max_treedepth_hits,
        bfmi_min,
        converged,
    })
}
