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
// @method: design-enumerate-models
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

    let mut non_nuisance_indices: Vec<usize> = nuisance_flags
        .iter()
        .enumerate()
        .filter(|&(_, &is_nuis)| !is_nuis)
        .map(|(i, _)| i)
        .collect();

    // Order non-nuisance terms by ascending interaction order so every strict marginal
    // subset of a term is always decided before that term during pruned recursion.
    non_nuisance_indices.sort_by_key(|&i| (all_terms[i].components.len(), i));

    // Precompute marginality requirements for each term: indices of strictly lower-order terms
    // that exist in `all_terms` and are subsets of `all_terms[i]`.
    // Only non-nuisance terms enforce marginality (nuisance interactions like `A:subject`
    // are forced into every model including the null model and must not delete the null model).
    let required_marginals: Vec<Vec<usize>> = (0..all_terms.len())
        .map(|i| {
            (0..all_terms.len())
                .filter(|&j| all_terms[i].has_marginal(&all_terms[j]))
                .collect()
        })
        .collect();

    let mut present = vec![false; all_terms.len()];
    for &ni in &nuisance_indices {
        present[ni] = true;
    }

    const MAX_MODELS: usize = 1 << 20;
    let mut models = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn recurse(
        pos: usize,
        all_terms: &[Term],
        nuisance_indices: &[usize],
        non_nuisance_indices: &[usize],
        required_marginals: &[Vec<usize>],
        enforce_marginality: bool,
        present: &mut [bool],
        models: &mut Vec<CandidateModel>,
    ) {
        if models.len() >= MAX_MODELS {
            return;
        }
        if pos == non_nuisance_indices.len() {
            let term_indices: Vec<usize> = (0..all_terms.len()).filter(|&i| present[i]).collect();
            let shown_terms: Vec<String> = (0..all_terms.len())
                .filter(|&i| present[i] && !nuisance_indices.contains(&i))
                .map(|i| all_terms[i].label())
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
            return;
        }

        let ti = non_nuisance_indices[pos];
        // Branch 1: exclude term `ti`
        present[ti] = false;
        recurse(
            pos + 1,
            all_terms,
            nuisance_indices,
            non_nuisance_indices,
            required_marginals,
            enforce_marginality,
            present,
            models,
        );

        // Branch 2: include term `ti` (only if all required marginals are already present)
        let can_include = !enforce_marginality
            || required_marginals[ti].iter().all(|&req| present[req]);
        if can_include && models.len() < MAX_MODELS {
            present[ti] = true;
            recurse(
                pos + 1,
                all_terms,
                nuisance_indices,
                non_nuisance_indices,
                required_marginals,
                enforce_marginality,
                present,
                models,
            );
            present[ti] = false;
        }
    }

    recurse(
        0,
        all_terms,
        &nuisance_indices,
        &non_nuisance_indices,
        &required_marginals,
        enforce_marginality,
        &mut present,
        &mut models,
    );

    // Sort models by number of non-nuisance terms (null model first, full model last)
    models.sort_by_key(|m| (m.term_indices.len(), m.label.clone()));
    models
}
