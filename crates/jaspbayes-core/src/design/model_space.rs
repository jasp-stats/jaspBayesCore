//! Model-space enumeration respecting the principle of marginality and nuisance terms.
//!
//! Equivalent to `BayesFactor::enumerateGeneralModels` as used in JASP's `commonAnovaBayesian.R`.

use serde::{Deserialize, Serialize};

use crate::design::Term;

/// Specification of a single candidate model (indices into the maximal term list).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CandidateModel {
    /// Sorted indices into the maximal `terms` list.
    pub term_indices: Vec<usize>,
    /// Human-readable label (excluding nuisance terms if desired).
    pub label: String,
}

/// Enumerate all valid candidate models from `all_terms`, where `nuisance_flags[i]` marks
/// terms that must appear in every model (including the null model).
///
/// If `enforce_marginality` is true, a model containing an interaction `A:B` is only
/// valid if it also contains all lower-order subsets present in `all_terms` (e.g., `A` and `B`).
pub fn enumerate_models(
    all_terms: &[Term],
    nuisance_flags: &[bool],
    enforce_marginality: bool,
) -> Vec<CandidateModel> {
    assert_eq!(all_terms.len(), nuisance_flags.len());

    let nuisance_indices: Vec<usize> = nuisance_flags
        .iter()
        .enumerate()
        .filter(|&(_, &is_nuis)| is_nuis)
        .map(|(i, _)| i)
        .collect();

    let non_nuisance_indices: Vec<usize> = nuisance_flags
        .iter()
        .enumerate()
        .filter(|&(_, &is_nuis)| !is_nuis)
        .map(|(i, _)| i)
        .collect();

    let k = non_nuisance_indices.len();
    assert!(k <= 20, "Model space exceeds 2^20 models");

    // Precompute marginality requirements for each term: indices of strictly lower-order terms
    // that exist in `all_terms` and are subsets of `all_terms[i]`.
    let required_marginals: Vec<Vec<usize>> = (0..all_terms.len())
        .map(|i| {
            (0..all_terms.len())
                .filter(|&j| all_terms[i].has_marginal(&all_terms[j]))
                .collect()
        })
        .collect();

    let mut models = Vec::new();
    let total_masks = 1usize << k;

    for mask in 0..total_masks {
        let mut present = vec![false; all_terms.len()];
        for &ni in &nuisance_indices {
            present[ni] = true;
        }
        for (bit, &ti) in non_nuisance_indices.iter().enumerate() {
            if (mask & (1usize << bit)) != 0 {
                present[ti] = true;
            }
        }

        if enforce_marginality {
            let valid = (0..all_terms.len())
                .all(|i| !present[i] || required_marginals[i].iter().all(|&req| present[req]));
            if !valid {
                continue;
            }
        }

        let term_indices: Vec<usize> = (0..all_terms.len()).filter(|&i| present[i]).collect();
        let shown_terms: Vec<String> = non_nuisance_indices
            .iter()
            .filter(|&&i| present[i])
            .map(|&i| all_terms[i].label())
            .collect();

        let label = if shown_terms.is_empty() {
            if nuisance_indices.is_empty() {
                "Null model".to_string()
            } else {
                let nuis_str: Vec<String> = nuisance_indices
                    .iter()
                    .map(|&i| all_terms[i].label())
                    .collect();
                format!("Null model (incl. {})", nuis_str.join(", "))
            }
        } else {
            shown_terms.join(" + ")
        };

        models.push(CandidateModel {
            term_indices,
            label,
        });
    }

    // Sort models by number of non-nuisance terms (null model first, full model last)
    models.sort_by_key(|m| (m.term_indices.len(), m.label.clone()));
    models
}
