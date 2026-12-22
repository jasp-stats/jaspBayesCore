//! Rouder et al. (2012) orthonormal sum-to-zero contrast matrices,
//! Khatri-Rao interaction blocks, and covariate centering.

use nalgebra::DMatrix;

use crate::design::{Column, DataTable, FactorKind, RScaleConfig, Term};
use crate::error::{BfError, Result};

/// Construct the exact `a x (a - 1)` orthonormal sum-to-zero contrast matrix `Q`
/// for a fixed factor with `a >= 2` levels:
/// - `Q^T Q = I_{a - 1}`
/// - `1^T Q = 0`
///
/// Uses normalized Helmert contrasts (exact closed-form, deterministic, O(a^2)).
/// Because the Rouder et al. (2012) isotropic g-prior `N(0, g * sigma^2 * I)` is
/// orthogonally invariant, any orthonormal basis of the sum-to-zero subspace yields
/// the exact same Bayes factor and full-level posterior distribution.
// @method: design-orthonormal-contrasts
pub fn orthonormal_sum_to_zero(a: usize) -> DMatrix<f64> {
    assert!(a >= 2, "Factor must have at least 2 levels");
    let mut q = DMatrix::zeros(a, a - 1);
    for col in 0..(a - 1) {
        let k = (col + 1) as f64;
        let denom = (k * (k + 1.0)).sqrt();
        for row in 0..=col {
            q[(row, col)] = 1.0 / denom;
        }
        q[(col + 1, col)] = -k / denom;
    }
    q
}

/// Row-wise Kronecker (Khatri-Rao) product of two `n x p1` and `n x p2` matrices,
/// returning an `n x (p1 * p2)` matrix.
pub fn khatri_rao(a: &DMatrix<f64>, b: &DMatrix<f64>) -> DMatrix<f64> {
    assert_eq!(a.nrows(), b.nrows());
    let n = a.nrows();
    let p1 = a.ncols();
    let p2 = b.ncols();
    let mut out = DMatrix::zeros(n, p1 * p2);
    for r in 0..n {
        for c1 in 0..p1 {
            let av = a[(r, c1)];
            if av == 0.0 {
                continue;
            }
            for c2 in 0..p2 {
                out[(r, c1 * p2 + c2)] = av * b[(r, c2)];
            }
        }
    }
    out
}

/// What kind of g-prior block a term represents (matching `BayesFactor:::termTypes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TermKind {
    Fixed,
    Random,
    /// Any term containing at least one continuous covariate (including factor:covariate).
    Continuous,
}

/// Built design block for a single model term.
#[derive(Debug, Clone)]
pub struct TermBlock {
    pub term: Term,
    pub kind: TermKind,
    pub rscale: f64,
    /// Raw `N x p_j` design matrix for this term (continuous variables pre-centered).
    pub x_raw: DMatrix<f64>,
    /// Human-readable names for the full (unreduced) parameters when projecting Gibbs draws.
    pub level_names: Vec<String>,
    /// Optional `n_levels x p_j` un-reduction matrix mapping reduced `beta` -> full level effects.
    pub unreduce_matrix: Option<DMatrix<f64>>,
    /// If this term is a pure random effect grouped by a single random factor (e.g., `subject` or
    /// `subject:rm_factor`), stores grouping metadata so the Schur-complement fast path can exploit
    /// exact block-diagonality.
    pub random_grouping: Option<RandomGrouping>,
}

/// Block-diagonal structure metadata for a random-effect term.
#[derive(Debug, Clone)]
pub struct RandomGrouping {
    pub group_var: String,
    pub n_groups: usize,
    pub group_codes: Vec<usize>,
    /// Number of columns per group level (1 for random intercept, `k-1` for random slope of a `k`-level fixed factor).
    pub cols_per_group: usize,
}

/// Build the raw design matrix block and metadata for a single `Term`.
// @method: design-term-block
pub fn build_term_block(
    data: &DataTable,
    term: &Term,
    rscales: &RScaleConfig,
) -> Result<TermBlock> {
    let n = data.n_rows();
    if term.components.is_empty() {
        return Err(BfError::Design("Empty term".into()));
    }

    let mut has_continuous = false;
    let mut has_random = false;
    let mut random_vars = Vec::new();
    let mut mats: Vec<DMatrix<f64>> = Vec::with_capacity(term.components.len());
    let mut unreduce_parts: Vec<(Vec<String>, DMatrix<f64>)> = Vec::new();

    for comp in &term.components {
        let col = data
            .columns
            .get(comp)
            .ok_or_else(|| BfError::Design(format!("Unknown variable '{comp}'")))?;
        match col {
            Column::Factor {
                levels,
                codes,
                kind,
            } => {
                let a = levels.len();
                match kind {
                    FactorKind::Fixed => {
                        let q = orthonormal_sum_to_zero(a);
                        let mut m = DMatrix::zeros(n, a - 1);
                        for (row, &code) in codes.iter().enumerate() {
                            for j in 0..(a - 1) {
                                m[(row, j)] = q[(code, j)];
                            }
                        }
                        let names: Vec<String> =
                            levels.iter().map(|l| format!("{comp}-{l}")).collect();
                        unreduce_parts.push((names, q));
                        mats.push(m);
                    }
                    FactorKind::Random => {
                        has_random = true;
                        random_vars.push((comp.clone(), a, codes.clone()));
                        let mut m = DMatrix::zeros(n, a);
                        for (row, &code) in codes.iter().enumerate() {
                            m[(row, code)] = 1.0;
                        }
                        let names: Vec<String> =
                            levels.iter().map(|l| format!("{comp}-{l}")).collect();
                        unreduce_parts.push((names, DMatrix::identity(a, a)));
                        mats.push(m);
                    }
                }
            }
            Column::RandomIndex { n_groups, codes } => {
                let a = *n_groups;
                let codes_usize: Vec<usize> = codes.iter().map(|&c| c as usize).collect();
                has_random = true;
                random_vars.push((comp.clone(), a, codes_usize.clone()));
                let mut m = DMatrix::zeros(n, a);
                for (row, &code) in codes_usize.iter().enumerate() {
                    m[(row, code)] = 1.0;
                }
                let names: Vec<String> = (0..a).map(|i| format!("{comp}-g{i}")).collect();
                unreduce_parts.push((names, DMatrix::identity(a, a)));
                mats.push(m);
            }
            Column::Continuous(vals) => {
                has_continuous = true;
                // Center continuous covariates first (matching `BayesFactor:::centerContinuousColumns`).
                // Scaling is handled exactly by the merged Zellner whitening matrix `chol(X_c' X_c / N)`.
                let mean = vals.iter().sum::<f64>() / (n as f64);
                let ss: f64 = vals.iter().map(|&v| (v - mean).powi(2)).sum();
                if ss <= 0.0 || !ss.is_finite() {
                    return Err(BfError::Design(format!(
                        "Continuous covariate '{comp}' has zero variance"
                    )));
                }
                let mut m = DMatrix::zeros(n, 1);
                for (row, &v) in vals.iter().enumerate() {
                    m[(row, 0)] = v - mean;
                }
                unreduce_parts.push((vec![comp.clone()], DMatrix::from_element(1, 1, 1.0)));
                mats.push(m);
            }
        }
    }

    // Matching `BayesFactor:::termTypes`: continuous takes precedence over random, which takes precedence over fixed.
    let kind = if has_continuous {
        TermKind::Continuous
    } else if has_random {
        TermKind::Random
    } else {
        TermKind::Fixed
    };

    // If this is a pure random term with a single random factor, place its matrix FIRST so columns
    // are grouped cleanly by random group: `[group_0_cols, group_1_cols, ..., group_{G-1}_cols]`.
    let mut x_raw = mats[0].clone();
    let mut level_names = unreduce_parts[0].0.clone();
    let mut unreduce = unreduce_parts[0].1.clone();

    if kind == TermKind::Random && random_vars.len() == 1 && term.components.len() > 1 {
        let r_idx = term
            .components
            .iter()
            .position(|c| c == &random_vars[0].0)
            .unwrap();
        let mut order: Vec<usize> = vec![r_idx];
        for i in 0..term.components.len() {
            if i != r_idx {
                order.push(i);
            }
        }
        x_raw = mats[order[0]].clone();
        level_names = unreduce_parts[order[0]].0.clone();
        unreduce = unreduce_parts[order[0]].1.clone();
        for &idx in &order[1..] {
            x_raw = khatri_rao(&x_raw, &mats[idx]);
            unreduce = kronecker_product(&unreduce, &unreduce_parts[idx].1);
            let mut next_names =
                Vec::with_capacity(level_names.len() * unreduce_parts[idx].0.len());
            for n1 in &level_names {
                for n2 in &unreduce_parts[idx].0 {
                    next_names.push(format!("{n1}:{n2}"));
                }
            }
            level_names = next_names;
        }
    } else {
        for idx in 1..mats.len() {
            x_raw = khatri_rao(&x_raw, &mats[idx]);
            unreduce = kronecker_product(&unreduce, &unreduce_parts[idx].1);
            let mut next_names =
                Vec::with_capacity(level_names.len() * unreduce_parts[idx].0.len());
            for n1 in &level_names {
                for n2 in &unreduce_parts[idx].0 {
                    next_names.push(format!("{n1}:{n2}"));
                }
            }
            level_names = next_names;
        }
    }

    let rscale = rscales.lookup_effect(term).unwrap_or(match kind {
        TermKind::Fixed => rscales.rscale_fixed,
        TermKind::Random => rscales.rscale_random,
        TermKind::Continuous => rscales.rscale_cont,
    });

    let random_grouping = if kind == TermKind::Random && random_vars.len() == 1 {
        let (ref gvar, n_groups, ref gcodes) = random_vars[0];
        let cols_per_group = x_raw.ncols() / n_groups;
        Some(RandomGrouping {
            group_var: gvar.clone(),
            n_groups,
            group_codes: gcodes.clone(),
            cols_per_group,
        })
    } else {
        None
    };

    Ok(TermBlock {
        term: term.clone(),
        kind,
        rscale,
        x_raw,
        level_names,
        unreduce_matrix: Some(unreduce),
        random_grouping,
    })
}

/// Standard Kronecker product `A ⊗ B`.
pub(crate) fn kronecker_product(a: &DMatrix<f64>, b: &DMatrix<f64>) -> DMatrix<f64> {
    let (ar, ac) = (a.nrows(), a.ncols());
    let (br, bc) = (b.nrows(), b.ncols());
    let mut out = DMatrix::zeros(ar * br, ac * bc);
    for i in 0..ar {
        for j in 0..ac {
            let av = a[(i, j)];
            if av == 0.0 {
                continue;
            }
            for k in 0..br {
                for l in 0..bc {
                    out[(i * br + k, j * bc + l)] = av * b[(k, l)];
                }
            }
        }
    }
    out
}
