//! Analytic log-posterior & gradient evaluator (`LogDensity`) + `nuts-rs` parallel multi-chain
//! sampling backend for Bayesian (Generalized) Linear Mixed Models.

use std::collections::HashMap;
use std::sync::Arc;

use nuts_rs::{
    Chain, CpuLogpFunc, CpuMath, CpuMathError, DiagNutsSettings, HasDims, LogpError,
    LowRankNutsSettings, Settings,
};
use rayon::prelude::*;
use thiserror::Error;

use crate::error::{BfError, Result};
use crate::mixed::families::eval_obs;
use crate::mixed::model_spec::{CompiledMixedModel, MixedConfig};
use crate::mixed::transforms::{decov_backward, decov_forward, DecovCache};

/// Recoverable vs fatal evaluation errors inside the leapfrog integrator.
#[derive(Debug, Error)]
pub enum MixedEvalError {
    #[error("Parameters outside valid likelihood/prior domain")]
    DomainError,
}

impl LogpError for MixedEvalError {
    fn is_recoverable(&self) -> bool {
        true
    }
}

/// Minimal backend-agnostic log-density interface so GLMM math stays decoupled from the sampler.
pub trait LogDensity {
    fn dim(&self) -> usize;
    fn logp_and_grad(
        &mut self,
        theta: &[f64],
        grad: &mut [f64],
    ) -> std::result::Result<f64, MixedEvalError>;
}

/// Allocation-free analytic log-posterior + gradient evaluator for `CompiledMixedModel`.
#[derive(Debug)]
pub struct MixedLogDensity {
    model: Arc<CompiledMixedModel>,
    eta: Vec<f64>,
    d_eta: Vec<f64>,
    decov_caches: Vec<DecovCache>,
    b_blocks: Vec<Vec<f64>>,
    grad_b_blocks: Vec<Vec<f64>>,
    grad_theta_l: Vec<Vec<f64>>,
}

impl MixedLogDensity {
    pub fn new(model: Arc<CompiledMixedModel>) -> Self {
        let n = model.n_obs;
        let decov_caches = model
            .random_blocks
            .iter()
            .map(|b| DecovCache::new(b.q))
            .collect();
        let b_blocks = model
            .random_blocks
            .iter()
            .map(|b| vec![0.0; b.n_groups * b.q])
            .collect();
        let grad_b_blocks = model
            .random_blocks
            .iter()
            .map(|b| vec![0.0; b.n_groups * b.q])
            .collect();
        let grad_theta_l = model
            .random_blocks
            .iter()
            .map(|b| vec![0.0; b.q * b.q])
            .collect();

        Self {
            model,
            eta: vec![0.0; n],
            d_eta: vec![0.0; n],
            decov_caches,
            b_blocks,
            grad_b_blocks,
            grad_theta_l,
        }
    }
}

impl LogDensity for MixedLogDensity {
    fn dim(&self) -> usize {
        self.model.layout.total_dim
    }

    fn logp_and_grad(
        &mut self,
        theta: &[f64],
        grad: &mut [f64],
    ) -> std::result::Result<f64, MixedEvalError> {
        let m = &*self.model;
        let lay = &m.layout;
        let n = m.n_obs;
        let p = lay.n_beta;

        debug_assert_eq!(theta.len(), lay.total_dim);
        debug_assert_eq!(grad.len(), lay.total_dim);

        if theta.iter().any(|v| !v.is_finite()) {
            return Err(MixedEvalError::DomainError);
        }

        grad.fill(0.0);
        let mut lp = 0.0;

        // 1. Centered intercept prior: N(loc, scale^2)
        let gamma = if let Some(idx) = lay.intercept_idx {
            let g = theta[idx];
            let s = m.priors.intercept_scale;
            let z = (g - m.priors.intercept_loc) / s;
            lp += -0.5 * z * z;
            grad[idx] = -z / s;
            g
        } else {
            0.0
        };

        // 2. Fixed-effect slopes prior: N(0, beta_scale_j^2)
        let beta = &theta[lay.beta_start..(lay.beta_start + p)];
        for j in 0..p {
            let b = beta[j];
            let s = m.priors.beta_scales[j];
            let inv_s2 = 1.0 / (s * s);
            lp += -0.5 * b * b * inv_s2;
            grad[lay.beta_start + j] = -b * inv_s2;
        }

        // 3. Auxiliary dispersion parameter `aux = exp(log_aux)` ~ Exponential(rate)
        let aux = if let Some(idx) = lay.log_aux_idx {
            let la = theta[idx];
            if la > 40.0 || la < -40.0 {
                return Err(MixedEvalError::DomainError);
            }
            let a = la.exp();
            // Exponential(rate) log-density + Jacobian log_aux = log_aux - rate * aux
            lp += la - m.priors.aux_rate * a;
            a
        } else {
            1.0
        };
        let mut grad_aux = if lay.log_aux_idx.is_some() {
            -m.priors.aux_rate
        } else {
            0.0
        };

        let disp = if m.family.decov_uses_aux() { aux } else { 1.0 };

        // 4. Random-effect blocks: decov prior + standard normal on non-centered z_b + b = theta_L * z_b
        for (g, blk) in m.random_blocks.iter().enumerate() {
            let (h_start, h_len, zb_start, zb_len) = lay.block_offsets[g];
            let lp_decov = decov_forward(
                &theta[h_start..(h_start + h_len)],
                disp,
                m.priors.decov,
                &mut self.decov_caches[g],
            )
            .ok_or(MixedEvalError::DomainError)?;
            lp += lp_decov;

            let q = blk.q;
            let tl = &self.decov_caches[g].theta_l;
            let zb = &theta[zb_start..(zb_start + zb_len)];
            let b_out = &mut self.b_blocks[g];

            for j in 0..blk.n_groups {
                let off = j * q;
                for r in 0..q {
                    let zr = zb[off + r];
                    lp += -0.5 * zr * zr;
                    grad[zb_start + off + r] = -zr;

                    let mut acc = 0.0;
                    for c in 0..=r {
                        acc += tl[r * q + c] * zb[off + c];
                    }
                    b_out[off + r] = acc;
                }
            }
        }

        // 5. Linear predictor eta = gamma + X_c * beta + sum_g Z_g * b_g
        self.eta.fill(gamma);
        if p > 0 {
            let xc = &m.x_centered;
            for i in 0..n {
                let row = &xc[(i * p)..((i + 1) * p)];
                let mut dot = 0.0;
                for j in 0..p {
                    dot += row[j] * beta[j];
                }
                self.eta[i] += dot;
            }
        }
        for (g, blk) in m.random_blocks.iter().enumerate() {
            let q = blk.q;
            let b_vec = &self.b_blocks[g];
            let z_rows = &blk.z_rows;
            if q == 1 {
                for i in 0..n {
                    let grp = blk.group_idx[i];
                    self.eta[i] += z_rows[i] * b_vec[grp];
                }
            } else {
                for i in 0..n {
                    let grp_off = blk.group_idx[i] * q;
                    let z_off = i * q;
                    let mut dot = 0.0;
                    for k in 0..q {
                        dot += z_rows[z_off + k] * b_vec[grp_off + k];
                    }
                    self.eta[i] += dot;
                }
            }
        }

        // 6. Observation log-likelihood & pointwise gradients
        let mut sum_d_eta = 0.0;
        for i in 0..n {
            let ev = eval_obs(m.family, m.link, m.y[i], m.trials[i], self.eta[i], aux)
                .ok_or(MixedEvalError::DomainError)?;
            lp += ev.log_lik;
            self.d_eta[i] = ev.d_eta;
            sum_d_eta += ev.d_eta;
            grad_aux += ev.d_aux;
        }

        if !lp.is_finite() {
            return Err(MixedEvalError::DomainError);
        }

        // 7. Backward pass: intercept & fixed slopes
        if let Some(idx) = lay.intercept_idx {
            grad[idx] += sum_d_eta;
        }
        if p > 0 {
            let xc = &m.x_centered;
            for i in 0..n {
                let de = self.d_eta[i];
                let row = &xc[(i * p)..((i + 1) * p)];
                for j in 0..p {
                    grad[lay.beta_start + j] += row[j] * de;
                }
            }
        }

        // 8. Backward pass: sparse random-effect blocks & decov VJP
        for (g, blk) in m.random_blocks.iter().enumerate() {
            let (h_start, h_len, zb_start, zb_len) = lay.block_offsets[g];
            let q = blk.q;
            let gb = &mut self.grad_b_blocks[g];
            gb.fill(0.0);

            let z_rows = &blk.z_rows;
            if q == 1 {
                for i in 0..n {
                    gb[blk.group_idx[i]] += z_rows[i] * self.d_eta[i];
                }
            } else {
                for i in 0..n {
                    let grp_off = blk.group_idx[i] * q;
                    let z_off = i * q;
                    let de = self.d_eta[i];
                    for k in 0..q {
                        gb[grp_off + k] += z_rows[z_off + k] * de;
                    }
                }
            }

            let tl = &self.decov_caches[g].theta_l;
            let zb = &theta[zb_start..(zb_start + zb_len)];
            let g_tl = &mut self.grad_theta_l[g];
            g_tl.fill(0.0);

            for j in 0..blk.n_groups {
                let off = j * q;
                for r in 0..q {
                    let gbr = gb[off + r];
                    for c in 0..=r {
                        grad[zb_start + off + c] += tl[r * q + c] * gbr;
                        g_tl[r * q + c] += gbr * zb[off + c];
                    }
                }
            }

            let g_disp = decov_backward(
                disp,
                m.priors.decov,
                &self.decov_caches[g],
                g_tl,
                &mut grad[h_start..(h_start + h_len)],
            );
            if m.family.decov_uses_aux() {
                grad_aux += g_disp;
            }
        }

        // 9. Backward pass: log_aux chain rule (d/d(log_aux) = aux * d/d(aux) + 1 from Jacobian)
        if let Some(idx) = lay.log_aux_idx {
            grad[idx] = aux * grad_aux + 1.0;
        }

        if grad.iter().any(|v| !v.is_finite()) {
            return Err(MixedEvalError::DomainError);
        }

        Ok(lp)
    }
}

impl HasDims for MixedLogDensity {
    fn dim_sizes(&self) -> HashMap<String, u64> {
        let mut map = HashMap::with_capacity(1);
        map.insert("unconstrained_parameter".to_string(), LogDensity::dim(self) as u64);
        map
    }
}

impl CpuLogpFunc for MixedLogDensity {
    type LogpError = MixedEvalError;
    type ExpandedVector = Vec<f64>;
    type FlowParameters = ();

    fn dim(&self) -> usize {
        LogDensity::dim(self)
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

/// Raw output of a single MCMC chain (post-warmup draws & NUTS diagnostics).
#[derive(Debug, Clone)]
pub struct ChainRawOutput {
    pub unconstrained_draws: Vec<Vec<f64>>,
    pub energies: Vec<f64>,
    pub divergences: usize,
    pub max_treedepth_hits: usize,
}

/// Sample all chains in parallel via Rayon using `nuts-rs`.
pub fn sample_mixed_model(
    model: Arc<CompiledMixedModel>,
    config: &MixedConfig,
) -> Result<Vec<ChainRawOutput>> {
    let n_chains = config.chains;
    let n_warmup = config.warmup;
    let n_draws = config.iter - config.warmup;

    let results: Vec<Result<ChainRawOutput>> = (0..n_chains)
        .into_par_iter()
        .map(|chain_id| {
            run_single_chain(
                Arc::clone(&model),
                config,
                chain_id as u64,
                n_warmup,
                n_draws,
            )
        })
        .collect();

    let mut out = Vec::with_capacity(n_chains);
    for r in results {
        out.push(r?);
    }
    Ok(out)
}

fn run_single_chain(
    model: Arc<CompiledMixedModel>,
    config: &MixedConfig,
    chain_id: u64,
    n_warmup: usize,
    n_draws: usize,
) -> Result<ChainRawOutput> {
    use nuts_rs::rand::{rngs::StdRng, SeedableRng};

    let seed = config
        .seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(chain_id.wrapping_mul(1442695040888963407) ^ 0x9e3779b97f4a7c15);
    let mut rng = StdRng::seed_from_u64(seed);

    let init = build_safe_init(&model, &mut rng)?;
    let logp_func = MixedLogDensity::new(Arc::clone(&model));
    let math = CpuMath::new(logp_func);

    let mut unconstrained_draws = Vec::with_capacity(n_draws);
    let mut energies = Vec::with_capacity(n_draws);
    let mut divergences = 0usize;
    let mut max_treedepth_hits = 0usize;

    // Low-rank mass matrix adaptation excels at small/medium dimension (capturing
    // posterior correlations for 4-5x ESS), while at high dimension (D > 128, e.g.
    // hundreds of crossed item effects) its O(D * rank) overhead dominates and
    // warmup windows are rank-starved, so diagonal mass matrix is 30x+ faster.
    if config.use_low_rank_mass_matrix && (3..=128).contains(&model.layout.total_dim) {
        let mut settings = LowRankNutsSettings::default();
        settings.num_tune = n_warmup as u64;
        settings.num_draws = n_draws as u64;
        settings.maxdepth = config.max_treedepth;
        settings.adapt_options.step_size_settings.target_accept = config.adapt_delta;

        let mut sampler = settings
            .new_chain(chain_id, math, &mut rng)
            .map_err(|e| BfError::Numerical(format!("Failed to initialize NUTS chain: {e}")))?;
        sampler
            .set_position(&init)
            .map_err(|e| BfError::Numerical(format!("Failed to set NUTS initial position: {e}")))?;

        for step in 0..(n_warmup + n_draws) {
            let (pos, _expanded, stats, progress) = sampler
                .expanded_draw()
                .map_err(|e| BfError::Numerical(format!("NUTS draw failed at step {step}: {e}")))?;
            if step >= n_warmup {
                if progress.diverging {
                    divergences += 1;
                }
                if stats.maxdepth_reached {
                    max_treedepth_hits += 1;
                }
                energies.push(stats.point.energy);
                unconstrained_draws.push(pos.into_vec());
            }
        }
    } else {
        let mut settings = DiagNutsSettings::default();
        settings.num_tune = n_warmup as u64;
        settings.num_draws = n_draws as u64;
        settings.maxdepth = config.max_treedepth;
        settings.adapt_options.step_size_settings.target_accept = config.adapt_delta;

        let mut sampler = settings
            .new_chain(chain_id, math, &mut rng)
            .map_err(|e| BfError::Numerical(format!("Failed to initialize NUTS chain: {e}")))?;
        sampler
            .set_position(&init)
            .map_err(|e| BfError::Numerical(format!("Failed to set NUTS initial position: {e}")))?;

        for step in 0..(n_warmup + n_draws) {
            let (pos, _expanded, stats, progress) = sampler
                .expanded_draw()
                .map_err(|e| BfError::Numerical(format!("NUTS draw failed at step {step}: {e}")))?;
            if step >= n_warmup {
                if progress.diverging {
                    divergences += 1;
                }
                if stats.maxdepth_reached {
                    max_treedepth_hits += 1;
                }
                energies.push(stats.point.energy);
                unconstrained_draws.push(pos.into_vec());
            }
        }
    }

    Ok(ChainRawOutput {
        unconstrained_draws,
        energies,
        divergences,
        max_treedepth_hits,
    })
}

/// Build a domain-valid initial unconstrained point near the empirical mean with small random jitter.
fn build_safe_init<R: nuts_rs::rand::RngExt>(
    model: &Arc<CompiledMixedModel>,
    rng: &mut R,
) -> Result<Vec<f64>> {
    use crate::mixed::families::{Family, Link};

    let d = model.layout.total_dim;
    let mut base = vec![0.0; d];

    // Empirical mean on the link scale for the centered intercept
    if let Some(idx) = model.layout.intercept_idx {
        let emp_mu = match model.family {
            Family::Binomial => {
                let s_sum: f64 = model.y.iter().sum();
                let t_sum: f64 = model.trials.iter().sum();
                (s_sum / t_sum.max(1.0)).clamp(0.05, 0.95)
            }
            Family::Bernoulli | Family::Beta => model.y_mean.clamp(0.05, 0.95),
            Family::Poisson
            | Family::NegativeBinomial
            | Family::Gamma
            | Family::InverseGaussian => model.y_mean.max(0.1),
            Family::Gaussian => match model.link {
                Link::Identity => model.y_mean,
                Link::Log | Link::Inverse => model.y_mean.max(0.1),
                _ => model.y_mean,
            },
        };
        let mut eta0 = model.link.forward_link(emp_mu);
        if matches!(model.family, Family::Bernoulli | Family::Binomial) && model.link == Link::Log {
            eta0 = eta0.min(-0.35);
        }
        base[idx] = eta0;
    }

    if let Some(idx) = model.layout.log_aux_idx {
        base[idx] = if model.family == Family::Gaussian {
            model.y_sd.ln().clamp(-5.0, 5.0)
        } else {
            0.0
        };
    }

    for &(h_start, _h_len, _zb_start, _zb_len) in &model.layout.block_offsets {
        // Start tau modest (~exp(-0.7) ≈ 0.5) to avoid wild initial random effects on non-canonical links
        base[h_start] = -0.7;
    }

    let mut evaluator = MixedLogDensity::new(Arc::clone(model));
    let mut grad = vec![0.0; d];

    for scale in [0.15, 0.05, 0.01, 0.0] {
        let mut cand = base.clone();
        if scale > 0.0 {
            for v in &mut cand {
                let u: f64 = rng.random::<f64>() * 2.0 - 1.0;
                *v += scale * u;
            }
        }
        if evaluator.logp_and_grad(&cand, &mut grad).is_ok() {
            return Ok(cand);
        }
    }

    Err(BfError::Numerical(
        "Could not find a valid starting point with finite log-posterior for this family/link"
            .into(),
    ))
}

/// Decoded constrained parameters for a single MCMC draw.
#[derive(Debug, Clone)]
pub struct DecodedDraw {
    /// Uncentered fixed-effect vector `[alpha (if intercept), beta_1, ..., beta_p]`.
    pub fixed_uncentered: Vec<f64>,
    /// Auxiliary dispersion parameter (`sigma`, shape, precision, etc.) if `family.has_aux()`.
    pub aux: Option<f64>,
    /// Per compiled random block: covariance matrix `Sigma_g = theta_L * theta_L^T` (`q x q`, row-major).
    pub block_sigma: Vec<Vec<f64>>,
    /// Per compiled random block: realized random effects `b_g` (`n_groups * q`, row-major).
    pub block_b: Vec<Vec<f64>>,
    /// Pointwise observation log-likelihoods (`len == n_obs`) for WAIC & PSIS-LOO.
    pub log_lik: Vec<f64>,
}

/// Decode an unconstrained draw `theta` into constrained parameters and pointwise log-likelihoods.
pub fn decode_draw(model: &CompiledMixedModel, theta: &[f64]) -> DecodedDraw {
    let lay = &model.layout;
    let p = lay.n_beta;
    let beta = &theta[lay.beta_start..(lay.beta_start + p)];

    // Recover uncentered intercept alpha = gamma - dot(x_means, beta)
    let mut fixed_uncentered = Vec::with_capacity(p + usize::from(model.include_intercept));
    let gamma = if let Some(idx) = lay.intercept_idx {
        let g = theta[idx];
        let mut xbar_beta = 0.0;
        for j in 0..p {
            xbar_beta += model.x_means[j] * beta[j];
        }
        fixed_uncentered.push(g - xbar_beta);
        g
    } else {
        0.0
    };
    fixed_uncentered.extend_from_slice(beta);

    let aux = lay.log_aux_idx.map(|idx| theta[idx].exp());
    let aux_val = aux.unwrap_or(1.0);
    let disp = if model.family.decov_uses_aux() {
        aux_val
    } else {
        1.0
    };

    let mut block_sigma = Vec::with_capacity(model.random_blocks.len());
    let mut block_b = Vec::with_capacity(model.random_blocks.len());
    let mut eta = vec![gamma; model.n_obs];

    if p > 0 {
        for i in 0..model.n_obs {
            let row = &model.x_centered[(i * p)..((i + 1) * p)];
            let mut dot = 0.0;
            for j in 0..p {
                dot += row[j] * beta[j];
            }
            eta[i] += dot;
        }
    }

    for (g, blk) in model.random_blocks.iter().enumerate() {
        let (h_start, h_len, zb_start, zb_len) = lay.block_offsets[g];
        let q = blk.q;
        let mut cache = DecovCache::new(q);
        let _ = decov_forward(
            &theta[h_start..(h_start + h_len)],
            disp,
            model.priors.decov,
            &mut cache,
        );
        let tl = &cache.theta_l;

        // Sigma = theta_L * theta_L^T
        let mut sigma_mat = vec![0.0; q * q];
        for r in 0..q {
            for c in 0..q {
                let lim = r.min(c);
                let mut s = 0.0;
                for k in 0..=lim {
                    s += tl[r * q + k] * tl[c * q + k];
                }
                sigma_mat[r * q + c] = s;
            }
        }

        // b_{g, j} = theta_L * z_{g, j}
        let zb = &theta[zb_start..(zb_start + zb_len)];
        let mut b_vec = vec![0.0; blk.n_groups * q];
        for j in 0..blk.n_groups {
            let off = j * q;
            for r in 0..q {
                let mut acc = 0.0;
                for c in 0..=r {
                    acc += tl[r * q + c] * zb[off + c];
                }
                b_vec[off + r] = acc;
            }
        }

        // Accumulate Z_g * b_g into eta
        for i in 0..model.n_obs {
            let grp_off = blk.group_idx[i] * q;
            let z_off = i * q;
            let mut dot = 0.0;
            for k in 0..q {
                dot += blk.z_rows[z_off + k] * b_vec[grp_off + k];
            }
            eta[i] += dot;
        }

        block_sigma.push(sigma_mat);
        block_b.push(b_vec);
    }

    let mut log_lik = Vec::with_capacity(model.n_obs);
    for i in 0..model.n_obs {
        let ll = eval_obs(
            model.family,
            model.link,
            model.y[i],
            model.trials[i],
            eta[i],
            aux_val,
        )
        .map(|ev| ev.log_lik)
        .unwrap_or(f64::NEG_INFINITY);
        log_lik.push(ll);
    }

    DecodedDraw {
        fixed_uncentered,
        aux,
        block_sigma,
        block_b,
        log_lik,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::design::{DataTable, FactorKind, Term};
    use crate::mixed::families::{Family, Link};
    use crate::mixed::model_spec::RandomEffectSpec;

    fn make_test_table(family: Family) -> DataTable {
        let n_groups = 6;
        let per_group = 6;
        let n = n_groups * per_group;
        let mut y = Vec::with_capacity(n);
        let mut subj = Vec::with_capacity(n);
        let mut cond = Vec::with_capacity(n);
        let mut x = Vec::with_capacity(n);
        let mut trials = Vec::with_capacity(n);

        for g in 0..n_groups {
            for i in 0..per_group {
                let idx = g * per_group + i;
                subj.push(format!("S{g}"));
                cond.push(match i % 3 {
                    0 => "A".to_string(),
                    1 => "B".to_string(),
                    _ => "C".to_string(),
                });
                let xv = (i as f64 - 2.5) * 0.4;
                x.push(xv);
                trials.push(10.0);
                let val = match family {
                    Family::Gaussian => {
                        2.0 + 0.5 * (g as f64) + 0.8 * xv + ((idx % 4) as f64) * 0.2
                    }
                    Family::Bernoulli => {
                        if (idx + g) % 2 == 0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    Family::Binomial => ((idx % 7) + 1) as f64,
                    Family::Poisson | Family::NegativeBinomial => ((idx % 5) + 1) as f64,
                    Family::Gamma | Family::InverseGaussian => 1.2 + 0.3 * ((idx % 5) as f64),
                    Family::Beta => 0.15 + 0.12 * ((idx % 6) as f64),
                };
                y.push(val);
            }
        }
        let mut dt = DataTable::new(y).unwrap();
        dt.add_factor("subj", &subj, FactorKind::Random).unwrap();
        dt.add_factor("cond", &cond, FactorKind::Fixed).unwrap();
        dt.add_continuous("x", x).unwrap();
        dt.add_continuous("trials", trials).unwrap();
        dt
    }

    #[test]
    fn full_model_analytic_gradient_matches_fd_across_all_families() {
        let cases = [
            (Family::Gaussian, Link::Identity),
            (Family::Bernoulli, Link::Logit),
            (Family::Binomial, Link::Probit),
            (Family::Poisson, Link::Log),
            (Family::NegativeBinomial, Link::Log),
            (Family::Gamma, Link::Log),
            (Family::InverseGaussian, Link::Log),
            (Family::Beta, Link::Logit),
        ];

        for (family, link) in cases {
            let dt = make_test_table(family);
            let cfg = MixedConfig {
                family,
                link,
                trials_col: if family == Family::Binomial {
                    Some("trials".into())
                } else {
                    None
                },
                include_intercept: true,
                fixed_terms: vec![Term::main("cond"), Term::main("x")],
                random_effects: vec![RandomEffectSpec {
                    group_var: "subj".into(),
                    include_intercept: true,
                    slope_terms: vec![Term::main("x")],
                    correlated: true,
                }],
                prune_inestimable_slopes: true,
                ..Default::default()
            };
            let compiled = Arc::new(CompiledMixedModel::compile(&dt, &cfg).unwrap());
            let mut density = MixedLogDensity::new(Arc::clone(&compiled));
            let d = LogDensity::dim(&density);
            let theta: Vec<f64> = (0..d)
                .map(|k| {
                    let v = -0.25 + 0.07 * ((k % 9) as f64);
                    if Some(k) == compiled.layout.intercept_idx {
                        0.4
                    } else {
                        v
                    }
                })
                .collect();
            let mut grad = vec![0.0; d];
            let _lp = density.logp_and_grad(&theta, &mut grad).unwrap();

            let eps = 1e-6;
            let mut dummy = vec![0.0; d];
            for k in 0..d {
                let mut tp = theta.clone();
                let mut tm = theta.clone();
                tp[k] += eps;
                tm[k] -= eps;
                let lp_p = density.logp_and_grad(&tp, &mut dummy).unwrap();
                let lp_m = density.logp_and_grad(&tm, &mut dummy).unwrap();
                let fd = (lp_p - lp_m) / (2.0 * eps);
                let rel = (grad[k] - fd).abs() / fd.abs().max(1.0);
                assert!(
                    rel < 1e-5,
                    "Gradient mismatch for ({:?}, {:?}) dim {k}/{d}: analytic={}, fd={}, rel={rel}",
                    family,
                    link,
                    grad[k],
                    fd
                );
            }
        }
    }
}
