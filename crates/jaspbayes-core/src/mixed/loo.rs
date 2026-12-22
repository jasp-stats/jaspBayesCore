//! Information criteria for Bayesian Mixed Models matching the `loo` R package:
//! - WAIC (`lppd`, `p_waic`, `waic`, SE, bad `p_waic > 0.4` count)
//! - PSIS-LOO (Vehtari, Gelman, & Gabry, 2017; Vehtari et al., 2024):
//!   Pareto-smoothed importance sampling leave-one-out cross-validation with Zhang & Stephens
//!   (2009) empirical Bayes Generalized Pareto tail fitting, `elpd_loo`, `p_loo`, `looic`, SE,
//!   per-observation Pareto `k_i`, and bad `k > 0.7` count.

use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{BfError, Result};
use crate::math::special::log_add_exp;
use crate::mixed::families::{eval_obs, Family, Link};
use crate::mixed::model::{DecodedDrawParams, ProgressCallback};
use crate::mixed::model_spec::CompiledMixedModel;

/// Fit statistics matching JASP's `.mmFitStatsB` (`loo::waic` and `loo::loo`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitStats {
    pub elpd_waic: f64,
    pub p_waic: f64,
    pub waic: f64,
    pub waic_se: f64,
    pub n_bad_waic: usize,
    pub elpd_loo: f64,
    pub p_loo: f64,
    pub looic: f64,
    pub looic_se: f64,
    pub n_bad_loo: usize,
    pub pareto_k: Vec<f64>,
}

/// Compute WAIC and PSIS-LOO from a pointwise log-likelihood matrix `log_lik`
/// of shape `S x N` (slice of `S` posterior draws, each of length `N` observations).
pub fn compute_waic_and_loo(log_lik: &[Vec<f64>]) -> FitStats {
    let s = log_lik.len();
    let n = if s > 0 { log_lik[0].len() } else { 0 };
    if s < 4 || n == 0 {
        return FitStats {
            elpd_waic: f64::NAN,
            p_waic: f64::NAN,
            waic: f64::NAN,
            waic_se: f64::NAN,
            n_bad_waic: 0,
            elpd_loo: f64::NAN,
            p_loo: f64::NAN,
            looic: f64::NAN,
            looic_se: f64::NAN,
            n_bad_loo: 0,
            pareto_k: vec![],
        };
    }

    let mut lppd_i = vec![0.0; n];
    let mut p_waic_i = vec![0.0; n];
    let mut elpd_waic_i = vec![0.0; n];
    let mut elpd_loo_i = vec![0.0; n];
    let mut pareto_k = vec![0.0; n];
    let mut col = vec![0.0; s];

    let log_s = (s as f64).ln();

    for i in 0..n {
        for d in 0..s {
            col[d] = log_lik[d][i];
        }
        // WAIC pointwise (guard non-finite log-likelihood draws cleanly)
        let all_finite = col.iter().all(|x| x.is_finite());
        let lppd = log_sum_exp(&col) - log_s;
        let var_ll = if all_finite {
            let mean_ll = col.iter().sum::<f64>() / (s as f64);
            col.iter().map(|&x| (x - mean_ll).powi(2)).sum::<f64>() / ((s - 1) as f64)
        } else {
            f64::NAN
        };
        lppd_i[i] = lppd;
        p_waic_i[i] = var_ll;
        elpd_waic_i[i] = lppd - var_ll;

        // PSIS-LOO pointwise: raw importance log-weights are `-log_lik[d][i]`
        let (elpd_loo, k_hat) = psis_loo_single_obs(&col);
        elpd_loo_i[i] = elpd_loo;
        pareto_k[i] = k_hat;
    }

    let elpd_waic: f64 = elpd_waic_i.iter().sum();
    let p_waic: f64 = p_waic_i.iter().sum();
    let waic = -2.0 * elpd_waic;
    let waic_se = 2.0 * pointwise_sum_se(&elpd_waic_i);
    let n_bad_waic = p_waic_i.iter().filter(|&&p| p > 0.4).count();

    let elpd_loo: f64 = elpd_loo_i.iter().sum();
    let lppd_tot: f64 = lppd_i.iter().sum();
    let p_loo = lppd_tot - elpd_loo;
    let looic = -2.0 * elpd_loo;
    let looic_se = 2.0 * pointwise_sum_se(&elpd_loo_i);
    let n_bad_loo = pareto_k.iter().filter(|&&k| k > 0.7).count();

    FitStats {
        elpd_waic,
        p_waic,
        waic,
        waic_se,
        n_bad_waic,
        elpd_loo,
        p_loo,
        looic,
        looic_se,
        n_bad_loo,
        pareto_k,
    }
}

/// Streaming, parallel WAIC & PSIS-LOO directly from compact `DecodedDrawParams` —
/// zero `S x N` log-likelihood matrix allocation (uses ~96 KiB scratch per Rayon thread
/// instead of gigabytes on large N) while producing numerically identical results to
/// `compute_waic_and_loo`.
// @method: mixed-streaming-loo
pub fn compute_waic_and_loo_streaming(
    model: &CompiledMixedModel,
    draws: &[&DecodedDrawParams],
    on_progress: Option<&ProgressCallback>,
) -> Result<FitStats> {
    let s = draws.len();
    let n = model.n_obs;
    if s < 4 || n == 0 {
        return Ok(FitStats {
            elpd_waic: f64::NAN,
            p_waic: f64::NAN,
            waic: f64::NAN,
            waic_se: f64::NAN,
            n_bad_waic: 0,
            elpd_loo: f64::NAN,
            p_loo: f64::NAN,
            looic: f64::NAN,
            looic_se: f64::NAN,
            n_bad_loo: 0,
            pareto_k: vec![],
        });
    }

    let p = model.layout.n_beta;
    let gamma_s: Vec<f64> = draws.iter().map(|d| d.gamma).collect();
    let aux_s: Vec<f64> = draws.iter().map(|d| d.aux.unwrap_or(1.0)).collect();

    // Column-major `beta_cols[j][d]` (p x S) for SIMD-friendly axpy across draws `d in 0..S`
    let mut beta_cols: Vec<Vec<f64>> = vec![vec![0.0; s]; p];
    for (d, dr) in draws.iter().enumerate() {
        for j in 0..p {
            beta_cols[j][d] = dr.beta[j];
        }
    }

    // Flatten random-effect draws `(g, grp * q + k, d)` when total size <= 32 MiB (4M f64s);
    // for huge group counts fall back to reading `draws[d].block_b[g]` with zero extra RAM.
    let mut b_flat: Vec<Option<Vec<f64>>> = Vec::with_capacity(model.random_blocks.len());
    let mut budget_elems: usize = 4_000_000;
    for (g, blk) in model.random_blocks.iter().enumerate() {
        let stride = blk.n_groups.saturating_mul(blk.q);
        let needed = stride.saturating_mul(s);
        if needed > 0 && needed <= budget_elems {
            budget_elems -= needed;
            let mut flat = vec![0.0; needed];
            for (d, dr) in draws.iter().enumerate() {
                let b_vec = &dr.block_b[g];
                for m in 0..stride {
                    flat[m * s + d] = b_vec[m];
                }
            }
            b_flat.push(Some(flat));
        } else {
            b_flat.push(None);
        }
    }

    let log_s = (s as f64).ln();
    let sf = s as f64;
    let sf_m1 = (s - 1) as f64;

    // Precompute Gaussian + Identity per-draw constants once (eliminates N*S ln() + div calls).
    let gauss_id_precomp: Option<(Vec<f64>, Vec<f64>)> =
        if model.family == Family::Gaussian && model.link == Link::Identity {
            let half_ln_2pi = -0.5 * (2.0 * PI).ln();
            let mut c0 = Vec::with_capacity(s);
            let mut c1 = Vec::with_capacity(s);
            for &sig in &aux_s {
                if sig.is_finite() && sig > 0.0 {
                    c0.push(half_ln_2pi - sig.ln());
                    c1.push(-0.5 / (sig * sig));
                } else {
                    c0.push(f64::NEG_INFINITY);
                    c1.push(0.0);
                }
            }
            Some((c0, c1))
        } else {
            None
        };

    const CHUNK: usize = 512;
    let n_chunks = n.div_ceil(CHUNK);
    let completed = AtomicUsize::new(0);
    let last_emit_ms = AtomicU64::new(0);
    let cancelled = AtomicBool::new(false);
    let start = Instant::now();

    if let Some(cb) = on_progress {
        if !cb(0, n, "Computing WAIC & PSIS-LOO…") {
            return Err(BfError::Cancelled);
        }
    }

    let chunk_results: Result<Vec<Vec<(f64, f64, f64, f64, f64)>>> = (0..n_chunks)
        .into_par_iter()
        .map(|c_idx| {
            if cancelled.load(Ordering::Relaxed) {
                return Err(BfError::Cancelled);
            }
            let lo = c_idx * CHUNK;
            let hi = (lo + CHUNK).min(n);
            let mut eta = vec![0.0; s];
            let mut col = vec![0.0; s];
            let mut psis_scratch = PsisScratch::new(s);
            let mut out = Vec::with_capacity(hi - lo);

            for i in lo..hi {
                eta.copy_from_slice(&gamma_s);
                if p > 0 {
                    let row = &model.x_centered[(i * p)..((i + 1) * p)];
                    for j in 0..p {
                        let x_ij = row[j];
                        if x_ij != 0.0 {
                            let bj = &beta_cols[j];
                            for d in 0..s {
                                eta[d] += x_ij * bj[d];
                            }
                        }
                    }
                }
                for (g, blk) in model.random_blocks.iter().enumerate() {
                    let q = blk.q;
                    let grp_off = blk.group_idx[i] * q;
                    let z_off = i * q;
                    if let Some(ref flat) = b_flat[g] {
                        for k in 0..q {
                            let z_ik = blk.z_rows[z_off + k];
                            if z_ik != 0.0 {
                                let bs = &flat[(grp_off + k) * s..(grp_off + k + 1) * s];
                                for d in 0..s {
                                    eta[d] += z_ik * bs[d];
                                }
                            }
                        }
                    } else {
                        for d in 0..s {
                            let b_vec = &draws[d].block_b[g];
                            let mut dot = 0.0;
                            for k in 0..q {
                                dot += blk.z_rows[z_off + k] * b_vec[grp_off + k];
                            }
                            eta[d] += dot;
                        }
                    }
                }

                let yi = model.y[i];
                if let Some((ref c0, ref c1)) = gauss_id_precomp {
                    for d in 0..s {
                        let r = yi - eta[d];
                        col[d] = c0[d] + (r * r) * c1[d];
                    }
                } else {
                    let ti = model.trials[i];
                    for d in 0..s {
                        col[d] = eval_obs(model.family, model.link, yi, ti, eta[d], aux_s[d])
                            .map(|ev| ev.log_lik)
                            .unwrap_or(f64::NEG_INFINITY);
                    }
                }

                let all_finite = col.iter().all(|x| x.is_finite());
                let lppd = log_sum_exp(&col) - log_s;
                let var_ll = if all_finite {
                    let mean_ll = col.iter().sum::<f64>() / sf;
                    col.iter().map(|&x| (x - mean_ll).powi(2)).sum::<f64>() / sf_m1
                } else {
                    f64::NAN
                };
                let elpd_waic_v = lppd - var_ll;
                let (elpd_loo_v, k_hat) = psis_loo_single_obs_into(&col, &mut psis_scratch);
                out.push((lppd, var_ll, elpd_waic_v, elpd_loo_v, k_hat));
            }

            let done = completed.fetch_add(hi - lo, Ordering::Relaxed) + (hi - lo);
            if let Some(cb) = on_progress {
                let elapsed_ms = start.elapsed().as_millis() as u64;
                let prev = last_emit_ms.load(Ordering::Relaxed);
                let should_emit = done >= n
                    || (elapsed_ms >= prev.saturating_add(200)
                        && last_emit_ms
                            .compare_exchange(prev, elapsed_ms, Ordering::Relaxed, Ordering::Relaxed)
                            .is_ok());
                if should_emit && !cb(done.min(n), n, "Computing WAIC & PSIS-LOO…") {
                    cancelled.store(true, Ordering::Relaxed);
                    return Err(BfError::Cancelled);
                }
            }
            Ok(out)
        })
        .collect();

    let chunks = chunk_results?;
    let mut lppd_i = Vec::with_capacity(n);
    let mut p_waic_i = Vec::with_capacity(n);
    let mut elpd_waic_i = Vec::with_capacity(n);
    let mut elpd_loo_i = Vec::with_capacity(n);
    let mut pareto_k = Vec::with_capacity(n);
    for ch in chunks {
        for (lppd, pw, ew, el, kh) in ch {
            lppd_i.push(lppd);
            p_waic_i.push(pw);
            elpd_waic_i.push(ew);
            elpd_loo_i.push(el);
            pareto_k.push(kh);
        }
    }

    let elpd_waic: f64 = elpd_waic_i.iter().sum();
    let p_waic: f64 = p_waic_i.iter().sum();
    let waic = -2.0 * elpd_waic;
    let waic_se = 2.0 * pointwise_sum_se(&elpd_waic_i);
    let n_bad_waic = p_waic_i.iter().filter(|&&pw| pw > 0.4).count();

    let elpd_loo: f64 = elpd_loo_i.iter().sum();
    let lppd_tot: f64 = lppd_i.iter().sum();
    let p_loo = lppd_tot - elpd_loo;
    let looic = -2.0 * elpd_loo;
    let looic_se = 2.0 * pointwise_sum_se(&elpd_loo_i);
    let n_bad_loo = pareto_k.iter().filter(|&&k| k > 0.7).count();

    Ok(FitStats {
        elpd_waic,
        p_waic,
        waic,
        waic_se,
        n_bad_waic,
        elpd_loo,
        p_loo,
        looic,
        looic_se,
        n_bad_loo,
        pareto_k,
    })
}

fn pointwise_sum_se(vals: &[f64]) -> f64 {
    let n = vals.len();
    if n <= 1 {
        return 0.0;
    }
    let nf = n as f64;
    let mean = vals.iter().sum::<f64>() / nf;
    let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (nf - 1.0);
    (nf * var).sqrt()
}

/// Reusable per-thread scratch buffers for zero-allocation `O(S)` PSIS-LOO.
struct PsisScratch {
    lw: Vec<f64>,
    order: Vec<usize>,
    tail: Vec<f64>,
}

impl PsisScratch {
    fn new(s: usize) -> Self {
        let m = ((s / 5).min((3.0 * (s as f64).sqrt()).ceil() as usize)).max(5);
        Self {
            lw: vec![0.0; s],
            order: (0..s).collect(),
            tail: Vec::with_capacity(m),
        }
    }
}

/// PSIS-LOO for a single observation given its `S` log-likelihood draws `ll`.
/// Returns `(elpd_loo_i, pareto_k_i)`.
fn psis_loo_single_obs(ll: &[f64]) -> (f64, f64) {
    let mut sc = PsisScratch::new(ll.len());
    psis_loo_single_obs_into(ll, &mut sc)
}

/// Allocation-free `O(S + M log M)` PSIS-LOO for a single observation using `select_nth_unstable_by`
/// to isolate the top `M` tail weights without sorting all `S` draws.
fn psis_loo_single_obs_into(ll: &[f64], sc: &mut PsisScratch) -> (f64, f64) {
    let s = ll.len();
    if ll.iter().any(|x| x.is_nan()) {
        return (f64::NAN, f64::NAN);
    }
    if ll.iter().any(|x| !x.is_finite()) {
        return (f64::NAN, f64::INFINITY);
    }
    sc.lw.resize(s, 0.0);
    // Raw log importance ratios: lw_d = -ll_d, shifted by max so max(lw) == 0.0
    let mut max_lw = f64::NEG_INFINITY;
    for (dst, &x) in sc.lw.iter_mut().zip(ll.iter()) {
        let v = -x;
        *dst = v;
        if v > max_lw {
            max_lw = v;
        }
    }
    for w in &mut sc.lw {
        *w -= max_lw;
    }

    // Tail size M = min(floor(S / 5), ceil(3 * sqrt(S))) (Vehtari et al. 2017 / loo R pkg)
    let m = ((s / 5).min((3.0 * (s as f64).sqrt()).ceil() as usize)).max(5);
    if m >= s {
        let lse_w = log_sum_exp(&sc.lw);
        let lse_w_ll = log_sum_exp_weighted(&sc.lw, ll);
        return (lse_w_ll - lse_w, 0.0);
    }

    sc.order.resize(s, 0);
    for (i, slot) in sc.order.iter_mut().enumerate() {
        *slot = i;
    }

    // Cutoff is the largest log-weight BEFORE the top M draws: O(S) partial selection + O(M log M) tail sort.
    let cutoff_idx = s - m - 1;
    let lw_ref = &sc.lw;
    sc.order
        .select_nth_unstable_by(cutoff_idx, |&a, &b| lw_ref[a].total_cmp(&lw_ref[b]));
    let lw_cutoff = lw_ref[sc.order[cutoff_idx]];
    sc.order[(s - m)..s].sort_unstable_by(|&a, &b| lw_ref[a].total_cmp(&lw_ref[b]));

    // Constant-weight guard: all top M+1 weights identical => zero tail variance (k_hat = 0.0)
    if (0.0 - lw_cutoff).abs() < 1e-12 {
        let lse_w = log_sum_exp(&sc.lw);
        let lse_num = log_sum_exp_weighted(&sc.lw, ll);
        return (lse_num - lse_w, 0.0);
    }

    // Tail exceedances normalized by max_lw = 0.0: x_j = exp(lw_j) - exp(lw_cutoff) in [0, 1].
    // Uses exp(lw_cutoff) * expm1(diff) when safe to preserve precision for tiny diff,
    // and exp(lw_j) - exp(lw_cutoff) for huge diff > 500 (never overflows even when diff = 1000!).
    let exp_cutoff = lw_cutoff.exp();
    sc.tail.clear();
    for &idx in &sc.order[(s - m)..s] {
        let diff = sc.lw[idx] - lw_cutoff;
        let exc = if diff <= 500.0 && lw_cutoff > -500.0 {
            exp_cutoff * diff.exp_m1()
        } else {
            sc.lw[idx].exp() - exp_cutoff
        };
        if exc >= 0.0 && exc.is_finite() {
            sc.tail.push(exc);
        }
    }

    let k_hat = if sc.tail.len() < 5 {
        f64::NAN
    } else if (sc.tail[sc.tail.len() - 1] - sc.tail[0]).abs() < 1e-15 {
        0.0
    } else {
        let (k, sigma) = gpdfit_zhang_stephens(&sc.tail);
        if k.is_finite() && sigma.is_finite() && sigma > 0.0 {
            // Replace the top M log-weights in place with expected order statistics of GPD(k, sigma)
            // Back-transform on the max_lw=0 scale: new_lw = log(exp(lw_cutoff) + q)
            let mf = m as f64;
            for (j, &idx) in sc.order[(s - m)..s].iter().enumerate() {
                let p = ((j as f64) + 0.5) / mf;
                let q = gpd_inv_cdf(p, k, sigma);
                let new_lw = if q > 0.0 && q.is_finite() {
                    log_add_exp(lw_cutoff, q.ln()).min(0.0)
                } else {
                    lw_cutoff
                };
                sc.lw[idx] = new_lw;
            }
            k
        } else {
            f64::NAN
        }
    };

    // Normalized PSIS weights: elpd_loo_i = log( sum_d exp(lw_smooth_d + ll_d) / sum_d exp(lw_smooth_d) )
    let lse_w = log_sum_exp(&sc.lw);
    let lse_num = log_sum_exp_weighted(&sc.lw, ll);
    (lse_num - lse_w, k_hat)
}

/// Generalized Pareto quantile function `F^{-1}(p; k, sigma)` for `u = 0`.
#[inline]
fn gpd_inv_cdf(p: f64, k: f64, sigma: f64) -> f64 {
    if k.abs() < 1e-7 {
        -sigma * (1.0 - p).ln()
    } else {
        sigma * ((1.0 - p).powf(-k) - 1.0) / k
    }
}

/// Zhang & Stephens (2009) empirical Bayes Generalized Pareto estimator as implemented in
/// the R `loo` package (`loo:::gpdfit`), including the weak prior shrinkage toward `k = 0.5`
/// for small tail sizes `M`.
// @method: mixed-psis-gpd
fn gpdfit_zhang_stephens(x_sorted: &[f64]) -> (f64, f64) {
    let n = x_sorted.len();
    let nf = n as f64;
    let m_grid = 30usize + (nf.sqrt().floor() as usize);

    // First quartile (x_{(floor(n/4 + 0.5))})
    let q25_idx = ((0.25 * nf + 0.5).floor() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let x_q25 = x_sorted[q25_idx].max(1e-15);
    let x_max = x_sorted[n - 1].max(1e-15);

    // Exact loo:::gpdfit grid covering both k < 0 and k > 0:
    //   bs = 1/x_max + (1 - sqrt(m / (j - 0.5))) / (3 * x_q25)  with k = mean(log1p(-b * x))
    let mf = m_grid as f64;
    let mut theta = Vec::with_capacity(m_grid);
    for j in 1..=m_grid {
        let b = (1.0 / x_max) + (1.0 - (mf / ((j as f64) - 0.5)).sqrt()) / (3.0 * x_q25);
        theta.push(b);
    }

    let mut l_theta = vec![f64::NEG_INFINITY; m_grid];
    for (idx, &b) in theta.iter().enumerate() {
        let mut sum_log = 0.0;
        let mut valid = true;
        for &xi in x_sorted {
            let bx = b * xi;
            if bx >= 1.0 || !bx.is_finite() {
                valid = false;
                break;
            }
            sum_log += (-bx).ln_1p();
        }
        if !valid {
            continue;
        }
        let k_b = sum_log / nf;
        if b.abs() < 1e-15 || k_b.abs() < 1e-15 {
            continue;
        }
        let ratio = -b / k_b; // = 1 / sigma > 0
        if ratio <= 0.0 || !ratio.is_finite() {
            continue;
        }
        l_theta[idx] = nf * (ratio.ln() - k_b - 1.0);
    }

    let max_l = l_theta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max_l.is_finite() {
        return (0.0, x_sorted.iter().sum::<f64>() / nf);
    }

    let mut weights = vec![0.0; m_grid];
    let mut w_sum = 0.0;
    for j in 0..m_grid {
        if l_theta[j].is_finite() {
            let w = (l_theta[j] - max_l).exp();
            weights[j] = w;
            w_sum += w;
        }
    }
    let b_hat: f64 = theta
        .iter()
        .zip(&weights)
        .map(|(&b, &w)| b * w)
        .sum::<f64>()
        / w_sum;

    if !b_hat.is_finite() || b_hat.abs() < 1e-12 {
        let mean_x = x_sorted.iter().sum::<f64>() / nf;
        let prior_n = 10.0;
        let k_shrunk = (prior_n * 0.5) / (nf + prior_n);
        return (k_shrunk, mean_x);
    }

    let mut k_hat = x_sorted
        .iter()
        .map(|&xi| {
            let bx = b_hat * xi;
            if bx >= 1.0 {
                (1e-300_f64).ln()
            } else {
                (-bx).ln_1p()
            }
        })
        .sum::<f64>()
        / nf;
    let sigma_hat = -k_hat / b_hat;

    // Weakly informative prior shrinkage toward k = 0.5 for small M (Vehtari et al. 2017 / loo)
    let prior_n = 10.0;
    k_hat = (nf * k_hat + prior_n * 0.5) / (nf + prior_n);
    (k_hat, sigma_hat)
}

pub fn log_sum_exp(vals: &[f64]) -> f64 {
    let m = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    m + vals.iter().map(|&v| (v - m).exp()).sum::<f64>().ln()
}

fn log_sum_exp_weighted(lw: &[f64], ll: &[f64]) -> f64 {
    let mut m = f64::NEG_INFINITY;
    for (&w, &l) in lw.iter().zip(ll) {
        let v = w + l;
        if v > m {
            m = v;
        }
    }
    if !m.is_finite() {
        return m;
    }
    let s: f64 = lw.iter().zip(ll).map(|(&w, &l)| (w + l - m).exp()).sum();
    m + s.ln()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rand_distr::{Distribution, Normal};

    #[test]
    fn waic_and_psis_loo_agree_on_well_behaved_normal_model() {
        // Synthetic conjugate Normal model: y_i ~ N(0, 1), posterior mu ~ N(0, 1/N)
        let n = 40;
        let s = 1500;
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let y: Vec<f64> = (0..n)
            .map(|_| Normal::new(0.0, 1.0).unwrap().sample(&mut rng))
            .collect();
        let ybar = y.iter().sum::<f64>() / (n as f64);
        let post_dist = Normal::new(ybar, (1.0 / (n as f64)).sqrt()).unwrap();

        let mut ll = Vec::with_capacity(s);
        for _ in 0..s {
            let mu = post_dist.sample(&mut rng);
            let row: Vec<f64> = y
                .iter()
                .map(|&yi| -0.5 * (2.0 * std::f64::consts::PI).ln() - 0.5 * (yi - mu).powi(2))
                .collect();
            ll.push(row);
        }

        let stats = compute_waic_and_loo(&ll);
        // True effective parameters p_loo ≈ p_waic ≈ 1.0
        assert!((stats.p_waic - 1.0).abs() < 0.35, "p_waic={}", stats.p_waic);
        assert!((stats.p_loo - 1.0).abs() < 0.35, "p_loo={}", stats.p_loo);
        assert!((stats.waic - stats.looic).abs() < 1.0);
        assert_eq!(stats.n_bad_loo, 0);
        assert_eq!(stats.n_bad_waic, 0);
        assert!(stats.pareto_k.iter().all(|&k| k < 0.5));
    }

    #[test]
    fn streaming_waic_and_loo_matches_dense_matrix_exactly() {
        use crate::design::{DataTable, FactorKind, Term};
        use crate::mixed::families::{Family, Link};
        use crate::mixed::model::{decode_draw, decode_draw_params, sample_mixed_model_with_progress};
        use crate::mixed::model_spec::{CompiledMixedModel, MixedConfig, RandomEffectSpec};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let n = 60;
        let mut y = Vec::with_capacity(n);
        let mut grp = Vec::with_capacity(n);
        let mut trt = Vec::with_capacity(n);
        for i in 0..n {
            let g = i % 5;
            let t = i % 2;
            grp.push(format!("G{g}"));
            trt.push(if t == 0 { "A".to_string() } else { "B".to_string() });
            y.push(1.5 + 0.4 * (g as f64) - 0.7 * (t as f64) + ((i % 7) as f64 - 3.0) * 0.25);
        }
        let mut dt = DataTable::new(y).unwrap();
        dt.add_factor("grp", &grp, FactorKind::Random).unwrap();
        dt.add_factor("trt", &trt, FactorKind::Fixed).unwrap();

        let cfg = MixedConfig {
            family: Family::Gaussian,
            link: Link::Identity,
            trials_col: None,
            include_intercept: true,
            fixed_terms: vec![Term::new(vec!["trt".to_string()])],
            random_effects: vec![RandomEffectSpec {
                group_var: "grp".to_string(),
                include_intercept: true,
                slope_terms: vec![Term::new(vec!["trt".to_string()])],
                correlated: true,
            }],
            prune_inestimable_slopes: false,
            chains: 2,
            iter: 120,
            warmup: 60,
            adapt_delta: 0.80,
            max_treedepth: 8,
            ci_level: 0.95,
            use_low_rank_mass_matrix: false,
            seed: 42,
        };
        let compiled = Arc::new(CompiledMixedModel::compile(&dt, &cfg).unwrap());
        let ticks = Arc::new(AtomicUsize::new(0));
        let ticks_c = Arc::clone(&ticks);
        let cb: ProgressCallback = Arc::new(move |_done, _tot, _phase| {
            ticks_c.fetch_add(1, Ordering::Relaxed);
            true
        });
        let raw = sample_mixed_model_with_progress(Arc::clone(&compiled), &cfg, Some(cb)).unwrap();
        assert!(ticks.load(Ordering::Relaxed) >= 1);

        let dense_ll: Vec<Vec<f64>> = raw
            .iter()
            .flat_map(|ch| ch.unconstrained_draws.iter())
            .map(|th| decode_draw(&compiled, th).log_lik)
            .collect();
        let params: Vec<DecodedDrawParams> = raw
            .iter()
            .flat_map(|ch| ch.unconstrained_draws.iter())
            .map(|th| decode_draw_params(&compiled, th))
            .collect();
        let refs: Vec<&DecodedDrawParams> = params.iter().collect();

        let dense = compute_waic_and_loo(&dense_ll);
        let stream = compute_waic_and_loo_streaming(&compiled, &refs, None).unwrap();

        assert!((dense.waic - stream.waic).abs() < 1e-11);
        assert!((dense.waic_se - stream.waic_se).abs() < 1e-11);
        assert!((dense.p_waic - stream.p_waic).abs() < 1e-11);
        assert!((dense.looic - stream.looic).abs() < 1e-11);
        assert!((dense.looic_se - stream.looic_se).abs() < 1e-11);
        assert!((dense.p_loo - stream.p_loo).abs() < 1e-11);
        assert_eq!(dense.n_bad_loo, stream.n_bad_loo);
        assert_eq!(dense.n_bad_waic, stream.n_bad_waic);
        for (a, b) in dense.pareto_k.iter().zip(&stream.pareto_k) {
            assert!((a - b).abs() < 1e-12);
        }

        // Verify immediate cancellation returns BfError::Cancelled
        let cancel_cb: ProgressCallback = Arc::new(|_done, _tot, _phase| false);
        let err = sample_mixed_model_with_progress(Arc::clone(&compiled), &cfg, Some(cancel_cb))
            .unwrap_err();
        assert!(matches!(err, BfError::Cancelled));
    }
}
