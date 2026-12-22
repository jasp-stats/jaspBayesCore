//! Full Bayesian ANOVA / ANCOVA / Repeated Measures ANOVA engine.
//!
//! Computes:
//! - Parallel `lmBF` across the entire marginality-respecting model space (sharing a single
//!   precomputed `StreamingMaximalDesign` or dense `MaximalDesign` sufficient-statistics matrix)
//! - Prior model probabilities (`Uniform`, `BetaBinomial`, `Bernoulli`)
//! - Model comparison table (`P(M)`, `P(M|data)`, `BF_M`, `BF10`, `error %`)
//! - Analysis of Effects (`BF_incl` across all models AND across matched models)
//! - Post-hoc pairwise tests with Westfall-Johnson-Utts (1997) multiplicity correction

use rayon::prelude::*;
use statrs::function::gamma::ln_gamma;

use crate::design::model_space::{enumerate_models, CandidateModel};
use crate::design::sufficient::{MaximalDesign, StreamingMaximalDesign, WideRmData};
use crate::design::{Column, DataTable, RScaleConfig, Term};
use crate::error::{BfError, Result};
use crate::lm::integrand::SubModelEvaluator;
use crate::lm::integrate::integrate_submodel;
use crate::lm::{
    AnovaConfig, AnovaResult, EffectsRow, LmBfConfig, LmBfResult, ModelComparisonRow, ModelPrior,
    PostHocRow,
};
use crate::math::special::{log_complement_norm_prob, logsumexp};
use crate::ttest::jzs::{independent_ttest_bf, paired_ttest_bf};
use crate::ttest::{Alternative, EffectSizePrior};

/// Evaluate a single linear model (`lmBF`) against the intercept-only null model.
// @method: lm-bf
pub fn lm_bf(
    data: &DataTable,
    terms: &[Term],
    rscales: &RScaleConfig,
    cfg: &LmBfConfig,
) -> Result<LmBfResult> {
    let all_idx: Vec<usize> = (0..terms.len()).collect();
    if let Some(streaming) = StreamingMaximalDesign::try_build_from_table(data, terms, rscales)? {
        let sub = streaming.slice_submodel(&all_idx);
        let eval = SubModelEvaluator::new(sub);
        return integrate_submodel(&eval, cfg);
    }
    let design = MaximalDesign::build(data, terms, rscales)?;
    let sub = design.slice_submodel(&all_idx);
    let eval = SubModelEvaluator::new(sub);
    integrate_submodel(&eval, cfg)
}

fn validate_model_prior(prior: ModelPrior) -> Result<()> {
    match prior {
        ModelPrior::Uniform => Ok(()),
        ModelPrior::BetaBinomial { alpha, beta } => {
            if !alpha.is_finite() || alpha <= 0.0 || !beta.is_finite() || beta <= 0.0 {
                return Err(BfError::InvalidInput(
                    "BetaBinomial alpha and beta must be finite and > 0".into(),
                ));
            }
            Ok(())
        }
        ModelPrior::Bernoulli { p } => {
            if !p.is_finite() || p <= 0.0 || p >= 1.0 {
                return Err(BfError::InvalidInput(
                    "Bernoulli prior p must be in (0, 1)".into(),
                ));
            }
            Ok(())
        }
    }
}

/// Run a complete Bayesian ANOVA / ANCOVA / RM-ANOVA across the full candidate model space.
// @method: lm-anova-bf
pub fn anova_bf(
    data: &DataTable,
    terms: &[Term],
    nuisance_flags: &[bool],
    rscales: &RScaleConfig,
    cfg: &AnovaConfig,
) -> Result<AnovaResult> {
    validate_model_prior(cfg.model_prior)?;
    if terms.len() != nuisance_flags.len() {
        return Err(BfError::InvalidInput(
            "terms and nuisance_flags must have the same length".into(),
        ));
    }

    // 1. Enumerate candidate models (null model at index 0)
    let candidates = enumerate_models(terms, nuisance_flags, cfg.enforce_marginality);
    if candidates.is_empty() {
        return Err(BfError::Design(
            "No valid candidate models generated".into(),
        ));
    }

    // 2. Precompute maximal sufficient statistics ONCE (streaming O(1) path whenever possible!)
    let raw_results: Vec<LmBfResult> = if let Some(streaming) =
        StreamingMaximalDesign::try_build_from_table(data, terms, rscales)?
    {
        candidates
            .par_iter()
            .enumerate()
            .map(|(m_idx, cand)| {
                let sub = streaming.slice_submodel(&cand.term_indices);
                let eval = SubModelEvaluator::new(sub);
                let mut m_cfg = cfg.lm_config.clone();
                m_cfg.seed = m_cfg.seed.wrapping_add((m_idx as u64) * 7919);
                integrate_submodel(&eval, &m_cfg)
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        let design = MaximalDesign::build(data, terms, rscales)?;
        candidates
            .par_iter()
            .enumerate()
            .map(|(m_idx, cand)| {
                let sub = design.slice_submodel(&cand.term_indices);
                let eval = SubModelEvaluator::new(sub);
                let mut m_cfg = cfg.lm_config.clone();
                m_cfg.seed = m_cfg.seed.wrapping_add((m_idx as u64) * 7919);
                integrate_submodel(&eval, &m_cfg)
            })
            .collect::<Result<Vec<_>>>()?
    };

    assemble_anova_result(terms, nuisance_flags, &candidates, &raw_results, cfg)
}

/// Run a complete Bayesian Repeated Measures ANOVA directly from wide zero-copy slices!
// @method: lm-anova-bf-wide
pub fn anova_bf_wide(
    wide: &WideRmData<'_>,
    terms: &[Term],
    nuisance_flags: &[bool],
    rscales: &RScaleConfig,
    cfg: &AnovaConfig,
) -> Result<AnovaResult> {
    validate_model_prior(cfg.model_prior)?;
    if terms.len() != nuisance_flags.len() {
        return Err(BfError::InvalidInput(
            "terms and nuisance_flags must have the same length".into(),
        ));
    }

    let candidates = enumerate_models(terms, nuisance_flags, cfg.enforce_marginality);
    if candidates.is_empty() {
        return Err(BfError::Design(
            "No valid candidate models generated".into(),
        ));
    }

    let streaming = StreamingMaximalDesign::build_from_wide(wide, terms, rscales)?;
    let raw_results: Vec<LmBfResult> = candidates
        .par_iter()
        .enumerate()
        .map(|(m_idx, cand)| {
            let sub = streaming.slice_submodel(&cand.term_indices);
            let eval = SubModelEvaluator::new(sub);
            let mut m_cfg = cfg.lm_config.clone();
            m_cfg.seed = m_cfg.seed.wrapping_add((m_idx as u64) * 7919);
            integrate_submodel(&eval, &m_cfg)
        })
        .collect::<Result<Vec<_>>>()?;

    assemble_anova_result(terms, nuisance_flags, &candidates, &raw_results, cfg)
}

/// Evaluate an explicit batch of custom submodels (e.g., 2-way/3-way RM-ANOVA with per-model
/// random slopes) from a SINGLE streaming pass over wide repeated-measures slices!
pub fn eval_models_wide(
    wide: &WideRmData<'_>,
    all_terms: &[Term],
    model_term_indices: &[Vec<usize>],
    rscales: &RScaleConfig,
    cfg: &LmBfConfig,
) -> Result<Vec<LmBfResult>> {
    for (m_idx, indices) in model_term_indices.iter().enumerate() {
        for &ti in indices {
            if ti >= all_terms.len() {
                return Err(BfError::InvalidInput(format!(
                    "Model {m_idx} term index {ti} out of range 0..{}",
                    all_terms.len()
                )));
            }
        }
    }

    let streaming = StreamingMaximalDesign::build_from_wide(wide, all_terms, rscales)?;
    model_term_indices
        .par_iter()
        .enumerate()
        .map(|(m_idx, indices)| {
            let sub = streaming.slice_submodel(indices);
            let eval = SubModelEvaluator::new(sub);
            let mut m_cfg = cfg.clone();
            m_cfg.seed = m_cfg.seed.wrapping_add(m_idx as u64);
            integrate_submodel(&eval, &m_cfg)
        })
        .collect()
}

fn assemble_anova_result(
    terms: &[Term],
    nuisance_flags: &[bool],
    candidates: &[CandidateModel],
    raw_results: &[LmBfResult],
    cfg: &AnovaConfig,
) -> Result<AnovaResult> {
    // Adjust BFs relative to the null model (index 0, which includes nuisance terms)
    let null_log_bf = raw_results[0].log_bf10;
    let null_err = raw_results[0].rel_error;

    let log_bf10s: Vec<f64> = raw_results
        .iter()
        .map(|r| r.log_bf10 - null_log_bf)
        .collect();
    let rel_errors: Vec<f64> = raw_results
        .iter()
        .enumerate()
        .map(|(i, r)| {
            if i == 0 {
                0.0
            } else if r.rel_error.is_finite() && null_err.is_finite() {
                (r.rel_error * r.rel_error + null_err * null_err).sqrt()
            } else {
                f64::NAN
            }
        })
        .collect();

    // Prior & posterior model probabilities (computed in log-space to avoid cancellation!)
    let log_prior_probs =
        compute_log_prior_model_probs(candidates, nuisance_flags, cfg.model_prior);
    let prior_probs: Vec<f64> = log_prior_probs.iter().map(|&lp| lp.exp()).collect();
    let log_unnorm_post: Vec<f64> = log_prior_probs
        .iter()
        .zip(log_bf10s.iter())
        .map(|(&lp, &lbf)| lp + lbf)
        .collect();
    let log_norm = logsumexp(&log_unnorm_post);
    let log_post_probs: Vec<f64> = log_unnorm_post.iter().map(|&lp| lp - log_norm).collect();
    let post_probs: Vec<f64> = log_post_probs.iter().map(|&lp| lp.exp()).collect();

    let mut indexed_models: Vec<(f64, ModelComparisonRow)> = candidates
        .iter()
        .enumerate()
        .map(|(i, cand)| {
            let p_m = prior_probs[i];
            let p_m_data = post_probs[i];
            let bf_m = if candidates.len() <= 1 || !log_prior_probs[i].is_finite() {
                f64::NAN
            } else {
                let log_other_prior = log_complement_norm_prob(&log_prior_probs, i, true);
                let log_other_post =
                    log_complement_norm_prob(&log_post_probs, i, log_norm.is_finite());
                if !log_other_prior.is_finite() {
                    f64::NAN
                } else {
                    let log_prior_odds = log_prior_probs[i] - log_other_prior;
                    let log_post_odds = log_post_probs[i] - log_other_post;
                    (log_post_odds - log_prior_odds).exp()
                }
            };
            (
                log_post_probs[i],
                ModelComparisonRow {
                    label: cand.label.clone(),
                    term_indices: cand.term_indices.clone(),
                    prior_prob: p_m,
                    post_prob: p_m_data,
                    bf_m,
                    log_bf10: log_bf10s[i],
                    bf10: log_bf10s[i].exp(),
                    rel_error: rel_errors[i],
                },
            )
        })
        .collect();

    // Compute Analysis of Effects (both across all models and across matched models)
    let effects_all_models = compute_effects_all_models(
        terms,
        nuisance_flags,
        candidates,
        &log_prior_probs,
        &log_post_probs,
    );
    let effects_matched_models = compute_effects_matched_models(
        terms,
        nuisance_flags,
        candidates,
        &log_prior_probs,
        &log_post_probs,
    );

    // Sort comparison table by descending log posterior probability (never loses ordering when post_prob underflows!)
    indexed_models.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.log_bf10.total_cmp(&a.1.log_bf10))
    });
    let models = indexed_models.into_iter().map(|(_, m)| m).collect();

    Ok(AnovaResult {
        models,
        effects_all_models,
        effects_matched_models,
    })
}

/// Compute normalized log prior model probabilities for `Uniform`, `BetaBinomial`, or `Bernoulli`.
fn compute_log_prior_model_probs(
    candidates: &[CandidateModel],
    nuisance_flags: &[bool],
    prior: ModelPrior,
) -> Vec<f64> {
    let n_models = candidates.len();
    let n_non_nuis = nuisance_flags.iter().filter(|&&f| !f).count();
    let n_nuis = nuisance_flags.len() - n_non_nuis;

    match prior {
        ModelPrior::Uniform => vec![-(n_models as f64).ln(); n_models],
        ModelPrior::BetaBinomial { alpha, beta } => {
            // Exact JASP / BAS Beta-Binomial model prior: P(M) ∝ B(k + alpha, n - k + beta),
            // normalized directly over the valid candidate model space.
            let nf = n_non_nuis as f64;
            let log_w: Vec<f64> = candidates
                .iter()
                .map(|c| {
                    let kf = c.term_indices.len().saturating_sub(n_nuis) as f64;
                    ln_gamma(kf + alpha) + ln_gamma(nf - kf + beta)
                })
                .collect();
            let lse = logsumexp(&log_w);
            log_w.into_iter().map(|lw| lw - lse).collect()
        }
        ModelPrior::Bernoulli { p } => {
            let p = p.clamp(1e-12, 1.0 - 1e-12);
            let lp = p.ln();
            let l1mp = (1.0 - p).ln();
            let log_w: Vec<f64> = candidates
                .iter()
                .map(|c| {
                    let k = c.term_indices.len().saturating_sub(n_nuis);
                    (k as f64) * lp + ((n_non_nuis - k) as f64) * l1mp
                })
                .collect();
            let lse = logsumexp(&log_w);
            log_w.into_iter().map(|lw| lw - lse).collect()
        }
    }
}

/// Inclusion Bayes factors across ALL candidate models (exact log-space arithmetic, zero cancellation).
fn compute_effects_all_models(
    terms: &[Term],
    nuisance_flags: &[bool],
    candidates: &[CandidateModel],
    log_prior_probs: &[f64],
    log_post_probs: &[f64],
) -> Vec<EffectsRow> {
    let mut rows = Vec::new();
    for (ti, term) in terms.iter().enumerate() {
        if nuisance_flags[ti] {
            continue;
        }
        let mut lp_incl = Vec::new();
        let mut lp_excl = Vec::new();
        let mut lpo_incl = Vec::new();
        let mut lpo_excl = Vec::new();

        for (m_idx, cand) in candidates.iter().enumerate() {
            if cand.term_indices.contains(&ti) {
                lp_incl.push(log_prior_probs[m_idx]);
                lpo_incl.push(log_post_probs[m_idx]);
            } else {
                lp_excl.push(log_prior_probs[m_idx]);
                lpo_excl.push(log_post_probs[m_idx]);
            }
        }
        let log_p_incl = logsumexp(&lp_incl);
        let log_p_excl = logsumexp(&lp_excl);
        let log_po_incl = logsumexp(&lpo_incl);
        let log_po_excl = logsumexp(&lpo_excl);

        let p_incl = if lp_incl.is_empty() {
            0.0
        } else {
            log_p_incl.exp()
        };
        let p_excl = if lp_excl.is_empty() {
            0.0
        } else {
            log_p_excl.exp()
        };
        let p_incl_data = if lpo_incl.is_empty() {
            0.0
        } else {
            log_po_incl.exp()
        };
        let p_excl_data = if lpo_excl.is_empty() {
            0.0
        } else {
            log_po_excl.exp()
        };
        let bf_incl = if !lp_incl.is_empty() && !lp_excl.is_empty() {
            ((log_po_incl - log_po_excl) - (log_p_incl - log_p_excl)).exp()
        } else {
            f64::NAN
        };
        rows.push(EffectsRow {
            effect: term.label(),
            p_incl,
            p_excl,
            p_incl_data,
            p_excl_data,
            bf_incl,
        });
    }
    rows
}

/// Inclusion Bayes factors across MATCHED models (Sebastiaan Mathôt / JASP definition):
/// - Exclude models containing any higher-order interaction involving `effect`.
/// - For an interaction `A:B`, only consider models that contain all its lower-order components (`A` and `B`).
// @method: lm-effects-matched
fn compute_effects_matched_models(
    terms: &[Term],
    nuisance_flags: &[bool],
    candidates: &[CandidateModel],
    log_prior_probs: &[f64],
    log_post_probs: &[f64],
) -> Vec<EffectsRow> {
    let mut rows = Vec::new();
    for (ti, term) in terms.iter().enumerate() {
        if nuisance_flags[ti] {
            continue;
        }
        // Higher-order non-nuisance interactions that contain `term` as a strict subset
        let higher_orders: Vec<usize> = (0..terms.len())
            .filter(|&j| !nuisance_flags[j] && terms[j].has_marginal(term))
            .collect();
        // Lower-order non-nuisance marginals required for `term`
        let lower_orders: Vec<usize> = (0..terms.len())
            .filter(|&j| !nuisance_flags[j] && term.has_marginal(&terms[j]))
            .collect();

        let mut lp_incl = Vec::new();
        let mut lp_excl = Vec::new();
        let mut lpo_incl = Vec::new();
        let mut lpo_excl = Vec::new();

        for (m_idx, cand) in candidates.iter().enumerate() {
            let has_higher = higher_orders.iter().any(|h| cand.term_indices.contains(h));
            if has_higher {
                continue;
            }
            let has_all_lower = lower_orders.iter().all(|l| cand.term_indices.contains(l));
            if !has_all_lower {
                continue;
            }
            if cand.term_indices.contains(&ti) {
                lp_incl.push(log_prior_probs[m_idx]);
                lpo_incl.push(log_post_probs[m_idx]);
            } else {
                lp_excl.push(log_prior_probs[m_idx]);
                lpo_excl.push(log_post_probs[m_idx]);
            }
        }

        let log_p_incl = logsumexp(&lp_incl);
        let log_p_excl = logsumexp(&lp_excl);
        let log_po_incl = logsumexp(&lpo_incl);
        let log_po_excl = logsumexp(&lpo_excl);

        let p_incl = if lp_incl.is_empty() {
            0.0
        } else {
            log_p_incl.exp()
        };
        let p_excl = if lp_excl.is_empty() {
            0.0
        } else {
            log_p_excl.exp()
        };
        let p_incl_data = if lpo_incl.is_empty() {
            0.0
        } else {
            log_po_incl.exp()
        };
        let p_excl_data = if lpo_excl.is_empty() {
            0.0
        } else {
            log_po_excl.exp()
        };
        let bf_incl = if !lp_incl.is_empty() && !lp_excl.is_empty() {
            ((log_po_incl - log_po_excl) - (log_p_incl - log_p_excl)).exp()
        } else {
            f64::NAN
        };
        rows.push(EffectsRow {
            effect: term.label(),
            p_incl,
            p_excl,
            p_incl_data,
            p_excl_data,
            bf_incl,
        });
    }
    rows
}

/// Bayesian post-hoc pairwise comparisons for a factor, with optional
/// Westfall, Johnson, & Utts (1997) multiplicity correction (matching JASP).
// @method: lm-post-hoc
pub fn post_hoc_comparisons(
    data: &DataTable,
    factor_name: &str,
    paired: bool,
    null_control: bool,
    rscale: f64,
) -> Result<Vec<PostHocRow>> {
    let col = data
        .columns
        .get(factor_name)
        .ok_or_else(|| BfError::Design(format!("Unknown factor '{factor_name}'")))?;

    let (levels, codes) = match col {
        Column::Factor { levels, codes, .. } => (levels, codes),
        Column::RandomIndex { .. } | Column::Continuous(_) => {
            return Err(BfError::Design(format!(
                "Post-hoc comparisons require a named categorical factor, got '{factor_name}'"
            )));
        }
    };

    let k = levels.len();
    let mut groups: Vec<Vec<f64>> = vec![Vec::new(); k];
    for (row, &code) in codes.iter().enumerate() {
        groups[code].push(data.y[row]);
    }

    let p_h0 = if null_control {
        0.5_f64.powf(2.0 / (k as f64))
    } else {
        0.5
    };
    let prior_odds = (1.0 - p_h0) / p_h0;
    let prior = EffectSizePrior::DefaultCauchy { rscale };

    let mut pairs = Vec::new();
    for i in 0..k {
        for j in (i + 1)..k {
            pairs.push((i, j));
        }
    }

    pairs
        .into_par_iter()
        .map(|(i, j)| {
            let res = if paired {
                paired_ttest_bf(&groups[i], &groups[j], prior, Alternative::TwoSided)?
            } else {
                independent_ttest_bf(&groups[i], &groups[j], prior, Alternative::TwoSided)?
            };
            let post_odds = (prior_odds.ln() + res.log_bf10).exp();
            Ok(PostHocRow {
                level_1: levels[i].clone(),
                level_2: levels[j].clone(),
                prior_odds,
                post_odds,
                log_bf10_uncorrected: res.log_bf10,
                bf10_uncorrected: res.bf10,
                rel_error: res.rel_error,
            })
        })
        .collect()
}
