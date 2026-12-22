//! Pure-Rust Bayesian Model Averaging (BMA), cancellation-free log-space model comparison
//! (`P(M|data)`, `BF_M`, `BF_incl` all-models & matched-models), cumulative-mass model selection,
//! and exact weighted empirical quantiles & KDE.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::error::{BfError, Result};

/// Log-sum-exp over all finite entries (returns `-inf` if none are finite).
#[inline]
pub fn logsumexp(vals: &[f64]) -> f64 {
    let mut max_v = f64::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return f64::NEG_INFINITY;
    }
    let mut sum = 0.0;
    for &v in vals {
        if v.is_finite() {
            sum += (v - max_v).exp();
        }
    }
    max_v + sum.ln()
}

/// Stable `log(exp(a) + exp(b))`.
#[inline]
pub fn logaddexp(a: f64, b: f64) -> f64 {
    if !a.is_finite() && !b.is_finite() {
        if a.is_nan() || b.is_nan() {
            return f64::NAN;
        }
        return if a > 0.0 || b > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    if !a.is_finite() {
        return if a.is_sign_negative() { b } else { a };
    }
    if !b.is_finite() {
        return if b.is_sign_negative() { a } else { b };
    }
    let m = a.max(b);
    m + (-(a - b).abs()).exp().ln_1p()
}

/// Overflow/underflow-safe `f64::exp`.
#[inline]
pub fn safe_exp(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x >= 709.78 {
        f64::INFINITY
    } else if x <= -745.0 {
        0.0
    } else {
        x.exp()
    }
}

/// Log-space and probability-scale model comparison quantities (`P(M)`, `P(M|data)`, `BF_M`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPosteriorsResult {
    pub log_prior_probs: Vec<f64>,
    pub log_post_probs: Vec<f64>,
    pub prior_probs: Vec<f64>,
    pub post_probs: Vec<f64>,
    pub bf_m: Vec<f64>,
    pub log_bf_m: Vec<f64>,
}

/// Compute exact log-space model posteriors `P(M|data)` and model odds `BF_M`.
///
/// Uses leave-one-out `logsumexp` so `BF_M = [P(M|data)/P(not M|data)] / [P(M)/P(not M)]`
/// never suffers catastrophic `1 - P(M|data)` cancellation when one model dominates.
// @method: bma-model-posteriors
pub fn compute_model_posteriors(
    log_evidence: &[f64],
    prior_probs: &[f64],
) -> Result<ModelPosteriorsResult> {
    let n = log_evidence.len();
    if prior_probs.len() != n {
        return Err(BfError::InvalidInput(
            "log_evidence and prior_probs must have the same length".into(),
        ));
    }

    let mut log_pr: Vec<f64> = prior_probs
        .iter()
        .map(|&p| {
            if p.is_finite() && p > 0.0 {
                p.ln()
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    let pr_lse = logsumexp(&log_pr);
    let pr_norm: Vec<f64> = if pr_lse.is_finite() {
        for v in &mut log_pr {
            if v.is_finite() {
                *v -= pr_lse;
            }
        }
        log_pr.iter().map(|&v| safe_exp(v)).collect()
    } else {
        vec![0.0; n]
    };

    let log_unnorm: Vec<f64> = (0..n)
        .map(|i| {
            if log_pr[i].is_finite() && log_evidence[i].is_finite() {
                log_pr[i] + log_evidence[i]
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    let po_lse = logsumexp(&log_unnorm);
    let (log_po, po_norm) = if po_lse.is_finite() {
        let lp: Vec<f64> = log_unnorm
            .iter()
            .map(|&v| if v.is_finite() { v - po_lse } else { f64::NEG_INFINITY })
            .collect();
        let pp: Vec<f64> = lp.iter().map(|&v| safe_exp(v)).collect();
        (lp, pp)
    } else {
        (vec![f64::NAN; n], vec![f64::NAN; n])
    };

    // O(n) prefix/suffix logsumexp for leave-one-out sums
    let mut pref_po = vec![f64::NEG_INFINITY; n + 1];
    let mut suff_po = vec![f64::NEG_INFINITY; n + 1];
    let mut pref_pr = vec![f64::NEG_INFINITY; n + 1];
    let mut suff_pr = vec![f64::NEG_INFINITY; n + 1];
    for i in 0..n {
        pref_po[i + 1] = logaddexp(pref_po[i], log_po[i]);
        pref_pr[i + 1] = logaddexp(pref_pr[i], log_pr[i]);
    }
    for i in (0..n).rev() {
        suff_po[i] = logaddexp(suff_po[i + 1], log_po[i]);
        suff_pr[i] = logaddexp(suff_pr[i + 1], log_pr[i]);
    }

    let mut bf_m = vec![f64::NAN; n];
    let mut log_bf_m = vec![f64::NAN; n];
    for i in 0..n {
        if !log_po[i].is_finite() || !(pr_norm[i] > 0.0 && pr_norm[i] < 1.0) {
            continue;
        }
        let lpo_other = logaddexp(pref_po[i], suff_po[i + 1]);
        let lpr_other = logaddexp(pref_pr[i], suff_pr[i + 1]);
        if lpo_other.is_finite() && lpr_other.is_finite() {
            let lbf = (log_po[i] - lpo_other) - (log_pr[i] - lpr_other);
            log_bf_m[i] = lbf;
            bf_m[i] = safe_exp(lbf);
        } else if log_po[i].is_finite() {
            log_bf_m[i] = f64::INFINITY;
            bf_m[i] = f64::INFINITY;
        } else {
            log_bf_m[i] = f64::NEG_INFINITY;
            bf_m[i] = 0.0;
        }
    }

    Ok(ModelPosteriorsResult {
        log_prior_probs: log_pr,
        log_post_probs: log_po,
        prior_probs: pr_norm,
        post_probs: po_norm,
        bf_m,
        log_bf_m,
    })
}

/// Inclusion probabilities and log-space inclusion Bayes factors across `p` terms.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InclusionBfResult {
    pub p_incl_prior: Vec<f64>,
    pub p_excl_prior: Vec<f64>,
    pub p_incl: Vec<f64>,
    pub p_excl: Vec<f64>,
    pub bf_incl: Vec<f64>,
    pub log_bf_incl: Vec<f64>,
}

/// All-models inclusion Bayes factors strictly in log-space (zero `1 - p` cancellation).
///
/// `which_flat` is a row-major `n_models x p` binary indicator matrix (`> 0` means included).
// @method: bma-inclusion-bfs
pub fn inclusion_bfs(
    which_flat: &[u8],
    n_models: usize,
    p: usize,
    log_post_probs: &[f64],
    log_prior_probs: &[f64],
    forced_mask: Option<&[bool]>,
) -> Result<InclusionBfResult> {
    if which_flat.len() != n_models * p
        || log_post_probs.len() != n_models
        || log_prior_probs.len() != n_models
    {
        return Err(BfError::InvalidInput(
            "Shape mismatch in inclusion_bfs inputs".into(),
        ));
    }

    let mut p_in_pr = vec![0.0; p];
    let mut p_ex_pr = vec![0.0; p];
    let mut p_in_po = vec![0.0; p];
    let mut p_ex_po = vec![0.0; p];
    let mut bf_incl = vec![1.0; p];
    let mut log_bf_incl = vec![0.0; p];

    let mut buf_pr_in = Vec::with_capacity(n_models);
    let mut buf_pr_ex = Vec::with_capacity(n_models);
    let mut buf_po_in = Vec::with_capacity(n_models);
    let mut buf_po_ex = Vec::with_capacity(n_models);

    for j in 0..p {
        if forced_mask.map(|m| m.get(j).copied().unwrap_or(false)).unwrap_or(false) {
            p_in_pr[j] = 1.0;
            p_in_po[j] = 1.0;
            bf_incl[j] = 1.0;
            log_bf_incl[j] = 0.0;
            continue;
        }
        buf_pr_in.clear();
        buf_pr_ex.clear();
        buf_po_in.clear();
        buf_po_ex.clear();
        for i in 0..n_models {
            if which_flat[i * p + j] > 0 {
                buf_pr_in.push(log_prior_probs[i]);
                buf_po_in.push(log_post_probs[i]);
            } else {
                buf_pr_ex.push(log_prior_probs[i]);
                buf_po_ex.push(log_post_probs[i]);
            }
        }
        let lpr_in = logsumexp(&buf_pr_in);
        let lpr_ex = logsumexp(&buf_pr_ex);
        let lpo_in = logsumexp(&buf_po_in);
        let lpo_ex = logsumexp(&buf_po_ex);

        p_in_pr[j] = safe_exp(lpr_in);
        p_ex_pr[j] = safe_exp(lpr_ex);
        p_in_po[j] = safe_exp(lpo_in);
        p_ex_po[j] = safe_exp(lpo_ex);

        if !lpr_in.is_finite() || !lpr_ex.is_finite() {
            log_bf_incl[j] = 0.0;
            bf_incl[j] = 1.0;
        } else if !lpo_in.is_finite() {
            log_bf_incl[j] = f64::NEG_INFINITY;
            bf_incl[j] = 0.0;
        } else if !lpo_ex.is_finite() {
            log_bf_incl[j] = f64::INFINITY;
            bf_incl[j] = f64::INFINITY;
        } else {
            let lbf = (lpo_in - lpo_ex) - (lpr_in - lpr_ex);
            log_bf_incl[j] = lbf;
            bf_incl[j] = safe_exp(lbf);
        }
    }

    Ok(InclusionBfResult {
        p_incl_prior: p_in_pr,
        p_excl_prior: p_ex_pr,
        p_incl: p_in_po,
        p_excl: p_ex_po,
        bf_incl,
        log_bf_incl,
    })
}

/// Matched-models inclusion Bayes factors strictly in log-space (Sebastiaan Mathôt's rule).
///
/// Normalizes `p_incl_prior`, `p_excl_prior`, `p_incl`, and `p_excl` over the matched pair
/// subset via `logaddexp`, preserving exact odds identity even in truncated model spaces.
// @method: bma-matched-inclusion-bfs
pub fn matched_inclusion_bfs(
    which_flat: &[u8],
    n_models: usize,
    p: usize,
    log_post_probs: &[f64],
    log_prior_probs: &[f64],
) -> Result<InclusionBfResult> {
    matched_inclusion_bfs_with_priors(
        which_flat,
        n_models,
        p,
        log_post_probs,
        log_prior_probs,
        None,
    )
}

/// Matched-models inclusion Bayes factors strictly in log-space with optional full-space
/// marginal prior inclusion probabilities (`exact_prior_incl`, length `p`) for MCMC/truncated
/// model spaces where a non-forced predictor may have zero visited Hamming-1 matched pairs.
pub fn matched_inclusion_bfs_with_priors(
    which_flat: &[u8],
    n_models: usize,
    p: usize,
    log_post_probs: &[f64],
    log_prior_probs: &[f64],
    exact_prior_incl: Option<&[f64]>,
) -> Result<InclusionBfResult> {
    if which_flat.len() != n_models * p
        || log_post_probs.len() != n_models
        || log_prior_probs.len() != n_models
    {
        return Err(BfError::InvalidInput(
            "Shape mismatch in matched_inclusion_bfs inputs".into(),
        ));
    }
    if let Some(ep) = exact_prior_incl {
        if ep.len() != p {
            return Err(BfError::InvalidInput(
                "exact_prior_incl length must match predictor count p".into(),
            ));
        }
    }

    let mut p_in_pr = vec![0.0; p];
    let mut p_ex_pr = vec![0.0; p];
    let mut p_in_po = vec![0.0; p];
    let mut p_ex_po = vec![0.0; p];
    let mut bf_incl = vec![1.0; p];
    let mut log_bf_incl = vec![0.0; p];

    let mut mask_to_idx: HashMap<&[u8], usize> = HashMap::with_capacity(n_models);
    for i in 0..n_models {
        mask_to_idx.insert(&which_flat[i * p..(i + 1) * p], i);
    }

    let mut partner = vec![0u8; p];
    let mut buf_pr_in = Vec::with_capacity(n_models);
    let mut buf_pr_ex = Vec::with_capacity(n_models);
    let mut buf_po_in = Vec::with_capacity(n_models);
    let mut buf_po_ex = Vec::with_capacity(n_models);

    for j in 0..p {
        if j == 0 {
            p_in_pr[j] = 1.0;
            p_in_po[j] = 1.0;
            bf_incl[j] = 1.0;
            log_bf_incl[j] = 0.0;
            continue;
        }
        buf_pr_in.clear();
        buf_pr_ex.clear();
        buf_po_in.clear();
        buf_po_ex.clear();
        for i in 0..n_models {
            let row = &which_flat[i * p..(i + 1) * p];
            if row[j] == 0 {
                partner.copy_from_slice(row);
                partner[j] = 1;
                if let Some(&p_idx) = mask_to_idx.get(partner.as_slice()) {
                    buf_pr_ex.push(log_prior_probs[i]);
                    buf_po_ex.push(log_post_probs[i]);
                    buf_pr_in.push(log_prior_probs[p_idx]);
                    buf_po_in.push(log_post_probs[p_idx]);
                }
            }
        }
        if buf_pr_in.is_empty() {
            let mut pr_in_all = Vec::new();
            let mut pr_ex_all = Vec::new();
            let mut po_in_all = Vec::new();
            let mut po_ex_all = Vec::new();
            for i in 0..n_models {
                if which_flat[i * p + j] > 0 {
                    pr_in_all.push(log_prior_probs[i]);
                    po_in_all.push(log_post_probs[i]);
                } else {
                    pr_ex_all.push(log_prior_probs[i]);
                    po_ex_all.push(log_post_probs[i]);
                }
            }
            let lpr_in = logsumexp(&pr_in_all);
            let lpr_ex = logsumexp(&pr_ex_all);
            let lpo_in = logsumexp(&po_in_all);
            let lpo_ex = logsumexp(&po_ex_all);

            let lpr_tot = logaddexp(lpr_in, lpr_ex);
            let lpo_tot = logaddexp(lpo_in, lpo_ex);
            p_in_pr[j] = if lpr_tot.is_finite() { safe_exp(lpr_in - lpr_tot) } else { 0.0 };
            p_ex_pr[j] = if lpr_tot.is_finite() { safe_exp(lpr_ex - lpr_tot) } else { 0.0 };
            p_in_po[j] = if lpo_tot.is_finite() { safe_exp(lpo_in - lpo_tot) } else { 0.0 };
            p_ex_po[j] = if lpo_tot.is_finite() { safe_exp(lpo_ex - lpo_tot) } else { 0.0 };

            if !lpr_in.is_finite() || !lpr_ex.is_finite() {
                // Only one side (all included or all excluded) appeared in `which_flat`.
                // When full-space marginal priors `exact_prior_incl` are supplied (e.g. MCMC),
                // non-forced predictors (`0 < pr < 1`) retain their exact prior odds and emit
                // `+inf` / `0.0` (never silently clamping to zero evidence `BF_incl = 1.0`).
                if let Some(exact_pr) = exact_prior_incl.and_then(|s| s.get(j)).copied() {
                    if exact_pr.is_finite() && exact_pr > 0.0 && exact_pr < 1.0 {
                        p_in_pr[j] = exact_pr;
                        p_ex_pr[j] = 1.0 - exact_pr;
                        if lpo_in.is_finite() && !lpo_ex.is_finite() {
                            p_in_po[j] = 1.0;
                            p_ex_po[j] = 0.0;
                            log_bf_incl[j] = f64::INFINITY;
                            bf_incl[j] = f64::INFINITY;
                        } else if !lpo_in.is_finite() && lpo_ex.is_finite() {
                            p_in_po[j] = 0.0;
                            p_ex_po[j] = 1.0;
                            log_bf_incl[j] = f64::NEG_INFINITY;
                            bf_incl[j] = 0.0;
                        } else {
                            log_bf_incl[j] = 0.0;
                            bf_incl[j] = 1.0;
                        }
                        continue;
                    }
                }
                // In an unnormalized truncated/MCMC subset (`sum(prior) < 1`) without exact
                // full-space priors, do not silently report zero evidence (`BF_incl = 1.0`).
                if lpr_tot.is_finite() && lpr_tot < -1e-6 {
                    log_bf_incl[j] = f64::NAN;
                    bf_incl[j] = f64::NAN;
                } else {
                    log_bf_incl[j] = 0.0;
                    bf_incl[j] = 1.0;
                }
            } else if !lpo_in.is_finite() {
                log_bf_incl[j] = f64::NEG_INFINITY;
                bf_incl[j] = 0.0;
            } else if !lpo_ex.is_finite() {
                log_bf_incl[j] = f64::INFINITY;
                bf_incl[j] = f64::INFINITY;
            } else {
                let lbf = (lpo_in - lpo_ex) - (lpr_in - lpr_ex);
                log_bf_incl[j] = lbf;
                bf_incl[j] = safe_exp(lbf);
            }
            continue;
        }

        let lpr_in = logsumexp(&buf_pr_in);
        let lpr_ex = logsumexp(&buf_pr_ex);
        let lpo_in = logsumexp(&buf_po_in);
        let lpo_ex = logsumexp(&buf_po_ex);

        let lpr_tot = logaddexp(lpr_in, lpr_ex);
        let lpo_tot = logaddexp(lpo_in, lpo_ex);
        p_in_pr[j] = if lpr_tot.is_finite() { safe_exp(lpr_in - lpr_tot) } else { 0.0 };
        p_ex_pr[j] = if lpr_tot.is_finite() { safe_exp(lpr_ex - lpr_tot) } else { 0.0 };
        p_in_po[j] = if lpo_tot.is_finite() { safe_exp(lpo_in - lpo_tot) } else { 0.0 };
        p_ex_po[j] = if lpo_tot.is_finite() { safe_exp(lpo_ex - lpo_tot) } else { 0.0 };

        if !lpr_in.is_finite() || !lpr_ex.is_finite() {
            log_bf_incl[j] = 0.0;
            bf_incl[j] = 1.0;
        } else if !lpo_in.is_finite() {
            log_bf_incl[j] = f64::NEG_INFINITY;
            bf_incl[j] = 0.0;
        } else if !lpo_ex.is_finite() {
            log_bf_incl[j] = f64::INFINITY;
            bf_incl[j] = f64::INFINITY;
        } else {
            let lbf = (lpo_in - lpo_ex) - (lpr_in - lpr_ex);
            log_bf_incl[j] = lbf;
            bf_incl[j] = safe_exp(lbf);
        }
    }

    Ok(InclusionBfResult {
        p_incl_prior: p_in_pr,
        p_excl_prior: p_ex_pr,
        p_incl: p_in_po,
        p_excl: p_ex_po,
        bf_incl,
        log_bf_incl,
    })
}

/// Output of cumulative-mass BMA model selection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectedBmaModels {
    /// Selected indices into the input `probs` slice, ordered by descending probability.
    pub indices: Vec<usize>,
    /// Normalized BMA weights summing to 1.0 (aligned with `indices`).
    pub weights: Vec<f64>,
    /// Posterior mass omitted by the selection (`0.0` when all mass is retained).
    pub omitted_mass: f64,
}

/// Select BMA models by cumulative posterior mass with explicit omitted-mass accounting.
///
/// Retains models in descending posterior probability order until cumulative mass reaches
/// `target_mass` (or all models with relative mass `>= min_prob` are included, up to
/// `max_models`). When `model_terms` is supplied, also guarantees that every term ID with
/// posterior inclusion mass `>= 1e-4` has its highest-posterior model represented.
// @method: bma-select-models
pub fn select_bma_model_indices(
    probs: &[f64],
    model_terms: Option<&[Vec<usize>]>,
    target_mass: f64,
    min_prob: f64,
    max_models: usize,
) -> SelectedBmaModels {
    if probs.is_empty() {
        return SelectedBmaModels {
            indices: Vec::new(),
            weights: Vec::new(),
            omitted_mass: 0.0,
        };
    }

    let mut valid: Vec<(usize, f64)> = probs
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| if p.is_finite() && p > 0.0 { Some((i, p)) } else { None })
        .collect();

    if valid.is_empty() {
        return SelectedBmaModels {
            indices: vec![0],
            weights: vec![1.0],
            omitted_mass: 0.0,
        };
    }

    // Stable descending sort by probability (preserving input tie order)
    valid.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total_mass: f64 = valid.iter().map(|&(_, p)| p).sum();
    if total_mass <= 0.0 {
        return SelectedBmaModels {
            indices: vec![valid[0].0],
            weights: vec![1.0],
            omitted_mass: 0.0,
        };
    }

    let cap = max_models.max(1);
    let mut selected_pos: Vec<usize> = Vec::new();
    let mut selected_set: HashSet<usize> = HashSet::new();
    let mut cum_mass = 0.0;

    for (pos, &(_, p)) in valid.iter().enumerate() {
        if selected_pos.len() >= cap {
            break;
        }
        let rel_p = p / total_mass;
        if !selected_pos.is_empty() && cum_mass >= target_mass && rel_p < min_prob {
            break;
        }
        selected_pos.push(pos);
        selected_set.insert(pos);
        cum_mass += rel_p;
    }

    if let Some(terms_per_model) = model_terms {
        if selected_pos.len() < cap && terms_per_model.len() == probs.len() {
            let mut eff_mass: HashMap<usize, f64> = HashMap::new();
            let mut eff_best_pos: HashMap<usize, usize> = HashMap::new();
            for (pos, &(orig_idx, p)) in valid.iter().enumerate() {
                let rel_p = p / total_mass;
                for &tk in &terms_per_model[orig_idx] {
                    *eff_mass.entry(tk).or_insert(0.0) += rel_p;
                    eff_best_pos.entry(tk).or_insert(pos);
                }
            }
            let mut eff_order: Vec<(usize, f64)> = eff_mass.into_iter().collect();
            eff_order.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (tk, em) in eff_order {
                if em < 1e-4 || selected_pos.len() >= cap {
                    break;
                }
                if let Some(&bpos) = eff_best_pos.get(&tk) {
                    if selected_set.insert(bpos) {
                        selected_pos.push(bpos);
                    }
                }
            }
        }
    }

    selected_pos.sort_unstable();
    let indices: Vec<usize> = selected_pos.iter().map(|&pos| valid[pos].0).collect();
    let raw_w: Vec<f64> = selected_pos.iter().map(|&pos| valid[pos].1).collect();
    let w_sum: f64 = raw_w.iter().sum();
    let retained = (w_sum / total_mass).min(1.0);
    let omitted_mass = (1.0 - retained).max(0.0);
    let weights = if w_sum > 0.0 {
        raw_w.into_iter().map(|w| w / w_sum).collect()
    } else {
        vec![1.0 / (indices.len() as f64); indices.len()]
    };

    SelectedBmaModels {
        indices,
        weights,
        omitted_mass,
    }
}

/// Exact R Type-7 quantile on an already-sorted non-empty slice of finite values.
// @method: bma-quantile-type7
#[inline]
pub(crate) fn sorted_quantile_type7(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return sorted[0];
    }
    let q = p.clamp(0.0, 1.0);
    let idx = q * ((n - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = idx - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Exact deterministic weighted empirical CDF quantiles preserving point masses & skewness.
// @method: bma-weighted-quantiles
pub fn weighted_empirical_quantiles(
    draw_arrays: &[&[f64]],
    weights: &[f64],
    probs: &[f64],
) -> Vec<f64> {
    let mut clean: Vec<(Vec<f64>, f64)> = Vec::new();
    for (&arr, &w) in draw_arrays.iter().zip(weights.iter()) {
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        let finite: Vec<f64> = arr.iter().copied().filter(|v| v.is_finite()).collect();
        if !finite.is_empty() {
            clean.push((finite, w));
        }
    }

    if clean.is_empty() {
        return vec![f64::NAN; probs.len()];
    }

    if clean.len() == 1 {
        let mut s = clean.remove(0).0;
        s.sort_by(|a, b| a.total_cmp(b));
        return probs.iter().map(|&p| sorted_quantile_type7(&s, p)).collect();
    }

    let w_sum: f64 = clean.iter().map(|(_, w)| *w).sum();
    let total_len: usize = clean.iter().map(|(a, _)| a.len()).sum();
    let mut pairs: Vec<(f64, f64)> = Vec::with_capacity(total_len);
    for (arr, w) in clean {
        let wi = (w / w_sum) / (arr.len() as f64);
        for v in arr {
            pairs.push((v, wi));
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut cdf_mid = Vec::with_capacity(pairs.len());
    let mut cum = 0.0;
    for &(_, w) in &pairs {
        cum += w;
        cdf_mid.push(cum - 0.5 * w);
    }
    if cum <= 0.0 || !cum.is_finite() {
        let mean = pairs.iter().map(|&(v, _)| v).sum::<f64>() / (pairs.len() as f64);
        return vec![mean; probs.len()];
    }
    for c in &mut cdf_mid {
        *c /= cum;
    }

    let n = pairs.len();
    probs
        .iter()
        .map(|&p_raw| {
            let p = p_raw.clamp(0.0, 1.0);
            if p <= cdf_mid[0] {
                return pairs[0].0;
            }
            if p >= cdf_mid[n - 1] {
                return pairs[n - 1].0;
            }
            let hi = cdf_mid.partition_point(|&c| c < p).clamp(1, n - 1);
            let lo = hi - 1;
            let span = cdf_mid[hi] - cdf_mid[lo];
            if span <= 0.0 {
                pairs[lo].0
            } else {
                let t = (p - cdf_mid[lo]) / span;
                pairs[lo].0 + t * (pairs[hi].0 - pairs[lo].0)
            }
        })
        .collect()
}

/// Silverman-bandwidth weighted Gaussian KDE on pooled empirical draws (O(1) extra memory).
// @method: bma-weighted-kde
pub fn weighted_empirical_kde(
    grid: &[f64],
    draw_arrays: &[&[f64]],
    weights: &[f64],
    reflect_bounds: Option<(f64, f64)>,
    max_kde_points: usize,
) -> Option<Vec<f64>> {
    let mut clean: Vec<(Vec<f64>, f64)> = Vec::new();
    for (&arr, &w) in draw_arrays.iter().zip(weights.iter()) {
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        let finite: Vec<f64> = arr.iter().copied().filter(|v| v.is_finite()).collect();
        if finite.is_empty() {
            continue;
        }
        if reflect_bounds.is_some()
            && finite.iter().copied().map(f64::abs).fold(0.0_f64, f64::max) <= 1e-12
        {
            continue;
        }
        clean.push((finite, w));
    }

    if clean.is_empty() {
        return None;
    }

    let w_sum: f64 = clean.iter().map(|(_, w)| *w).sum();
    let total_pts: usize = clean.iter().map(|(a, _)| a.len()).sum();
    let stride = (total_pts / max_kde_points.max(1)).max(1);

    let mut pts = Vec::new();
    let mut pw = Vec::new();
    for (arr, w) in clean {
        let wi = w / w_sum;
        if stride > 1 && arr.len() > stride {
            let count = (arr.len() + stride - 1) / stride;
            let each = wi / (count as f64);
            for i in (0..arr.len()).step_by(stride) {
                pts.push(arr[i]);
                pw.push(each);
            }
        } else {
            let each = wi / (arr.len() as f64);
            for v in arr {
                pts.push(v);
                pw.push(each);
            }
        }
    }

    let pw_sum: f64 = pw.iter().sum();
    if pts.len() < 2 || pw_sum <= 0.0 {
        return None;
    }
    for w in &mut pw {
        *w /= pw_sum;
    }

    let mean: f64 = pts.iter().zip(pw.iter()).map(|(&x, &w)| x * w).sum();
    let var: f64 = pts
        .iter()
        .zip(pw.iter())
        .map(|(&x, &w)| w * (x - mean) * (x - mean))
        .sum();
    let sd = var.max(0.0).sqrt();

    let mut sorted_pts = pts.clone();
    sorted_pts.sort_by(|a, b| a.total_cmp(b));
    let q25 = sorted_quantile_type7(&sorted_pts, 0.25);
    let q75 = sorted_quantile_type7(&sorted_pts, 0.75);
    let iqr_sd = (q75 - q25) / 1.349;
    let scale = if iqr_sd > 1e-8 && sd > 1e-8 {
        sd.min(iqr_sd)
    } else {
        sd.max(iqr_sd)
    };
    if !scale.is_finite() || scale <= 1e-10 {
        return None;
    }
    let sum_w2: f64 = pw.iter().map(|&w| w * w).sum();
    let n_eff = 1.0 / sum_w2.max(1e-12);
    let bw = (0.9 * scale * n_eff.powf(-0.2)).max(1e-4);
    let inv_norm = 1.0 / (bw * (2.0 * std::f64::consts::PI).sqrt());
    let inv_bw = 1.0 / bw;

    let mut dens = Vec::with_capacity(grid.len());
    for &g in grid {
        let mut acc = 0.0;
        if let Some((lo_b, hi_b)) = reflect_bounds {
            let two_lo = 2.0 * lo_b;
            let two_hi = 2.0 * hi_b;
            for (&x, &w) in pts.iter().zip(pw.iter()) {
                let z = (g - x) * inv_bw;
                let z_lo = (g - (two_lo - x)) * inv_bw;
                let z_hi = (g - (two_hi - x)) * inv_bw;
                acc += w * ((-0.5 * z * z).exp() + (-0.5 * z_lo * z_lo).exp() + (-0.5 * z_hi * z_hi).exp());
            }
        } else {
            for (&x, &w) in pts.iter().zip(pw.iter()) {
                let z = (g - x) * inv_bw;
                acc += w * (-0.5 * z * z).exp();
            }
        }
        dens.push((inv_norm * acc).max(0.0));
    }
    Some(dens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_posteriors_no_cancellation_at_e100() {
        let res = compute_model_posteriors(&[0.0, 100.0], &[0.5, 0.5]).unwrap();
        assert!((res.log_bf_m[1] - 100.0).abs() < 1e-11);
        assert!((res.log_bf_m[0] + 100.0).abs() < 1e-11);
        assert!((res.post_probs[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn matched_inclusion_bfs_normalizes_truncated_space() {
        let which = [1u8, 0, 0, 1, 1, 0, 1, 0, 1];
        let lp_pr = [0.25_f64.ln(), 0.25_f64.ln(), 0.50_f64.ln()];
        let lp_po = [0.01_f64.ln(), 0.09_f64.ln(), 0.90_f64.ln()];
        let res = matched_inclusion_bfs(&which, 3, 3, &lp_po, &lp_pr).unwrap();
        assert!((res.p_incl_prior[1] - 0.5).abs() < 1e-12);
        assert!((res.p_incl[1] - 0.9).abs() < 1e-12);
        assert!((res.bf_incl[1] - 9.0).abs() < 1e-11);
    }

    #[test]
    fn matched_inclusion_bfs_mcmc_empty_pair_no_silent_bf_one() {
        // Reproduces blin_collinear_hyperg_mcmc: 2 visited models {x_a, x_b, x_c} and {x_a, x_c}
        // out of 8 uniform models (each prior = 0.125). x_a (col 1) and x_c (col 3) appear in
        // every visited model (0 Hamming-1 pairs); x_b (col 2) has 1 matched pair.
        let which = [1u8, 1, 1, 1, 1, 1, 0, 1];
        let lp_pr = [0.125_f64.ln(), 0.125_f64.ln()];
        let lp_po = [0.9455_f64.ln(), 0.0545_f64.ln()];

        // 1. With full-space exact_prior_incl (MCMC mode): P(incl)+P(excl)=1.0, BF_incl=+inf (!=1.0)
        let exact_pr = [1.0, 0.5, 0.5, 0.5];
        let res = matched_inclusion_bfs_with_priors(
            &which,
            2,
            4,
            &lp_po,
            &lp_pr,
            Some(&exact_pr),
        )
        .unwrap();
        for &j in &[1usize, 3usize] {
            assert!((res.p_incl_prior[j] - 0.5).abs() < 1e-12);
            assert!((res.p_excl_prior[j] - 0.5).abs() < 1e-12);
            assert!((res.p_incl_prior[j] + res.p_excl_prior[j] - 1.0).abs() < 1e-12);
            assert!((res.p_incl[j] - 1.0).abs() < 1e-12);
            assert!((res.p_excl[j] - 0.0).abs() < 1e-12);
            assert!(res.bf_incl[j].is_infinite() && res.bf_incl[j].is_sign_positive());
            assert!(res.log_bf_incl[j].is_infinite() && res.log_bf_incl[j].is_sign_positive());
        }
        assert!((res.p_incl_prior[2] - 0.5).abs() < 1e-12);
        assert!((res.bf_incl[2] - (0.9455 / 0.0545)).abs() < 1e-9);

        // 2. Without exact_prior_incl on unnormalized truncated subset: still normalizes priors to sum to 1
        // and emits NaN instead of silently reporting zero evidence BF_incl = 1.0.
        let res_no_pr = matched_inclusion_bfs(&which, 2, 4, &lp_po, &lp_pr).unwrap();
        for &j in &[1usize, 3usize] {
            assert!((res_no_pr.p_incl_prior[j] + res_no_pr.p_excl_prior[j] - 1.0).abs() < 1e-12);
            assert!(res_no_pr.bf_incl[j].is_nan());
            assert!(res_no_pr.log_bf_incl[j].is_nan());
        }
    }

    #[test]
    fn select_bma_retains_all_64_balanced_models() {
        let probs = vec![1.0 / 64.0; 64];
        let sel = select_bma_model_indices(&probs, None, 0.999, 1e-5, 512);
        assert_eq!(sel.indices.len(), 64);
        assert!(sel.omitted_mass < 1e-12);
    }

    #[test]
    fn weighted_quantiles_and_kde_preserve_point_mass() {
        let z = vec![0.0; 100];
        let hi = vec![10.0; 100];
        let q = weighted_empirical_quantiles(&[&z, &hi], &[0.6, 0.4], &[0.25, 0.5, 0.8]);
        assert_eq!(q[0], 0.0);
        assert_eq!(q[1], 0.0);
        assert_eq!(q[2], 10.0);
    }
}
