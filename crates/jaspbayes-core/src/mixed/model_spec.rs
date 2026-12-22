//! Model specification, design-matrix construction, `rstanarm` autoscaled priors, and sparse
//! random-effect block layout for Bayesian (Generalized) Linear Mixed Models (`BLMM` / `BGLMM`).

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

use crate::design::contrasts::orthonormal_sum_to_zero;
use crate::design::{Column, DataTable, Term};
use crate::error::{BfError, Result};
use crate::mixed::families::{Family, Link};
use crate::mixed::transforms::{decov_hyper_dim, DecovPrior};

/// Specification for a single random-effects grouping factor (e.g., `(1 + x | subject)` or `(1 + x || subject)`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RandomEffectSpec {
    /// Grouping factor column name in `DataTable` (must be `Column::Factor`).
    pub group_var: String,
    /// Include a random intercept for this grouping factor.
    pub include_intercept: bool,
    /// Random slope terms (main effects or interactions of fixed predictors).
    pub slope_terms: Vec<Term>,
    /// If `true` (`|`), estimate full correlated covariance `Sigma_g` with `decov()`.
    /// If `false` (`||`), split into independent 1D variance components (diagonal `Sigma_g`).
    pub correlated: bool,
}

/// Complete high-level configuration for fitting a `BLMM` or `BGLMM`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixedConfig {
    pub family: Family,
    pub link: Link,
    /// Optional trials column name in `DataTable` (required for `Family::Binomial`; ignored otherwise).
    pub trials_col: Option<String>,
    pub include_intercept: bool,
    /// Fixed-effect terms (main effects and interactions).
    pub fixed_terms: Vec<Term>,
    /// Random-effect grouping specifications.
    pub random_effects: Vec<RandomEffectSpec>,
    /// Prune non-estimable random slopes (between-group predictors / single-obs cells) matching JASP.
    pub prune_inestimable_slopes: bool,
    /// Number of parallel MCMC chains (JASP default: 3).
    pub chains: usize,
    /// Total MCMC iterations per chain including warmup (`mcmcSamples` in JASP, default: 4000).
    pub iter: usize,
    /// Warmup / burn-in iterations per chain (`mcmcBurnin` in JASP, default: 2000).
    pub warmup: usize,
    /// Target NUTS acceptance rate (`mcmcAdaptDelta` in JASP, default: 0.80).
    pub adapt_delta: f64,
    /// Maximum NUTS tree depth (`mcmcMaxTreedepth` in JASP, default: 10).
    pub max_treedepth: u64,
    /// Credible interval level (JASP default: 0.95).
    pub ci_level: f64,
    /// Use `nuts-rs` low-rank mass-matrix adaptation (`LowRankNutsSettings`) when `3 <= dim <= 128`, falling back to diagonal (`DiagNutsSettings`) otherwise.
    pub use_low_rank_mass_matrix: bool,
    /// Deterministic RNG seed.
    pub seed: u64,
}

impl Default for MixedConfig {
    fn default() -> Self {
        Self {
            family: Family::Gaussian,
            link: Link::Identity,
            trials_col: None,
            include_intercept: true,
            fixed_terms: Vec::new(),
            random_effects: Vec::new(),
            prune_inestimable_slopes: true,
            chains: 3,
            iter: 4000,
            warmup: 2000,
            adapt_delta: 0.80,
            max_treedepth: 10,
            ci_level: 0.95,
            use_low_rank_mass_matrix: true,
            seed: 1,
        }
    }
}

/// Metadata for a single fixed predictor column in `DataTable` needed for reference-grid evaluation.
#[derive(Debug, Clone)]
pub enum PredictorMeta {
    Factor {
        levels: Vec<String>,
        /// `a x (a - 1)` Rouder et al. (2012) / `stanova::contr.bayes` contrast matrix.
        contrast: DMatrix<f64>,
    },
    Continuous {
        mean: f64,
        sd: f64,
    },
}

/// Compiled fixed-effect term slice within `X`.
#[derive(Debug, Clone)]
pub struct CompiledFixedTerm {
    pub term: Term,
    pub col_start: usize,
    pub col_len: usize,
    pub col_names: Vec<String>,
}

/// A compiled sparse random-effect block (either a correlated `q x q` block or a split 1D block).
#[derive(Debug, Clone)]
pub struct CompiledRandomBlock {
    /// Original grouping factor name.
    pub group_var: String,
    /// Unique group level labels (`len == n_groups`).
    pub group_levels: Vec<String>,
    /// Per-observation group index in `0..n_groups` (`len == n_obs`).
    pub group_idx: Vec<usize>,
    /// Number of groups `J_g`.
    pub n_groups: usize,
    /// Number of random terms `q_g` in this covariance block.
    pub q: usize,
    /// Human-readable names of the `q_g` random terms (e.g., `["(Intercept)", "x"]`).
    pub term_names: Vec<String>,
    /// Row-major `N x q_g` design values `Z_g` for each observation.
    pub z_rows: Vec<f64>,
    /// Whether this block belongs to a correlated `|` group or an uncorrelated `||` group.
    pub correlated: bool,
    /// Index of the parent `RandomEffectSpec` (used to reassemble `VarCorr` / `ranef` tables).
    pub parent_spec_idx: usize,
}

/// Exact parameter offset map within the flat unconstrained vector `theta in R^D`.
#[derive(Debug, Clone)]
pub struct ParamLayout {
    /// Total unconstrained dimension `D`.
    pub total_dim: usize,
    /// Offset of centered intercept `gamma` (`None` if `!include_intercept`).
    pub intercept_idx: Option<usize>,
    /// Start offset and count of fixed-effect slopes `beta`.
    pub beta_start: usize,
    pub n_beta: usize,
    /// Offset of `log(aux)` (`None` if `!family.has_aux()`).
    pub log_aux_idx: Option<usize>,
    /// For each compiled random block `g`: `(hyper_start, hyper_len, z_b_start, z_b_len)`.
    pub block_offsets: Vec<(usize, usize, usize, usize)>,
}

/// Autoscaled `rstanarm` default prior parameters.
#[derive(Debug, Clone)]
pub struct PriorSpec {
    pub intercept_loc: f64,
    pub intercept_scale: f64,
    pub beta_scales: Vec<f64>,
    /// Rate parameter of `Exponential(rate)` prior on `aux` (for Gaussian: `1 / sd(y)`, else `1.0`).
    pub aux_rate: f64,
    pub decov: DecovPrior,
}

/// Fully compiled mixed-model specification ready for NUTS sampling and post-processing.
#[derive(Debug, Clone)]
pub struct CompiledMixedModel {
    pub family: Family,
    pub link: Link,
    pub n_obs: usize,
    /// Response values (success counts for `Binomial`, 0/1 for `Bernoulli`, raw values otherwise).
    pub y: Vec<f64>,
    /// Trial counts for `Binomial` (all `1.0` for other families).
    pub trials: Vec<f64>,
    pub include_intercept: bool,
    /// Centered fixed-effect design matrix `X_c` (`N x p`, row-major) used during NUTS sampling.
    pub x_centered: Vec<f64>,
    /// Column means `x_bar` (`len == p`) subtracted from `X_raw` when `include_intercept == true`
    /// (all `0.0` when `!include_intercept`).
    pub x_means: Vec<f64>,
    /// Column names of `X` (`len == p`).
    pub x_col_names: Vec<String>,
    /// Compiled fixed-effect terms.
    pub fixed_terms: Vec<CompiledFixedTerm>,
    /// Predictor metadata for `stanova` / `emmeans` / `emtrends` reference grids.
    pub predictors: BTreeMap<String, PredictorMeta>,
    /// Compiled sparse random-effect blocks.
    pub random_blocks: Vec<CompiledRandomBlock>,
    /// Names of random slope terms pruned as non-estimable (per grouping variable).
    pub pruned_slopes: BTreeMap<String, Vec<String>>,
    /// Exact `rstanarm` default priors.
    pub priors: PriorSpec,
    /// Unconstrained parameter layout.
    pub layout: ParamLayout,
    /// Empirical response mean & SD (used for smart initialization).
    pub y_mean: f64,
    pub y_sd: f64,
}

impl CompiledMixedModel {
    /// Compile and validate a `MixedConfig` against `data`.
    // @method: mixed-compile-spec
    pub fn compile(data: &DataTable, config: &MixedConfig) -> Result<Self> {
        config.family.validate_link(config.link)?;
        if config.chains == 0 {
            return Err(BfError::InvalidInput("chains must be >= 1".into()));
        }
        if config.iter <= config.warmup + 1 {
            return Err(BfError::InvalidInput(
                "iter must be at least warmup + 2".into(),
            ));
        }
        if !(0.5..1.0).contains(&config.adapt_delta) {
            return Err(BfError::InvalidInput(
                "adapt_delta must be in (0.5, 1.0)".into(),
            ));
        }
        if config.random_effects.is_empty() {
            return Err(BfError::Design(
                "At least one random-effect grouping factor is required".into(),
            ));
        }
        if !config.include_intercept && config.fixed_terms.is_empty() {
            return Err(BfError::Design(
                "Model must include an intercept or at least one fixed-effect term".into(),
            ));
        }

        let n_obs = data.n_rows();
        if n_obs < 2 {
            return Err(BfError::InsufficientData(
                "Mixed model requires at least 2 observations".into(),
            ));
        }

        // 1. Validate & extract response `y` and optional `trials`
        let (y, trials) = validate_response(data, config.family, config.trials_col.as_deref())?;
        let y_mean = y.iter().sum::<f64>() / (n_obs as f64);
        let y_var = if n_obs > 1 {
            y.iter().map(|&v| (v - y_mean).powi(2)).sum::<f64>() / ((n_obs - 1) as f64)
        } else {
            1.0
        };
        let y_sd = y_var.sqrt().max(1e-8);

        // 2. Collect metadata for all predictor variables referenced in fixed or random terms
        let mut pred_names = BTreeSet::new();
        for t in &config.fixed_terms {
            for c in &t.components {
                pred_names.insert(c.clone());
            }
        }
        for re in &config.random_effects {
            for t in &re.slope_terms {
                for c in &t.components {
                    pred_names.insert(c.clone());
                }
            }
        }

        let mut predictors = BTreeMap::new();
        for name in &pred_names {
            let col = data
                .columns
                .get(name)
                .ok_or_else(|| BfError::Design(format!("Unknown predictor variable '{name}'")))?;
            let meta = match col {
                Column::Factor { levels, .. } => PredictorMeta::Factor {
                    levels: levels.clone(),
                    contrast: orthonormal_sum_to_zero(levels.len()),
                },
                Column::RandomIndex { .. } => {
                    return Err(BfError::Design(format!(
                        "Fixed predictor '{name}' cannot be a RandomIndex column"
                    )));
                }
                Column::Continuous(vals) => {
                    let mean = vals.iter().sum::<f64>() / (n_obs as f64);
                    let var = vals.iter().map(|&v| (v - mean).powi(2)).sum::<f64>()
                        / ((n_obs - 1) as f64);
                    let sd = var.sqrt();
                    if sd <= 0.0 || !sd.is_finite() {
                        return Err(BfError::Design(format!(
                            "Continuous predictor '{name}' has zero variance"
                        )));
                    }
                    PredictorMeta::Continuous { mean, sd }
                }
            };
            predictors.insert(name.clone(), meta);
        }

        // 3. Build fixed-effect design matrix `X_raw` using `contr.bayes`
        let mut x_cols: Vec<Vec<f64>> = Vec::new();
        let mut x_col_names: Vec<String> = Vec::new();
        let mut fixed_terms = Vec::new();

        for term in &config.fixed_terms {
            let (mat, names) = build_term_columns(data, term, &predictors)?;
            let col_start = x_cols.len();
            let col_len = mat.ncols();
            for j in 0..col_len {
                let mut col_vec = Vec::with_capacity(n_obs);
                for r in 0..n_obs {
                    col_vec.push(mat[(r, j)]);
                }
                x_cols.push(col_vec);
            }
            x_col_names.extend(names.clone());
            fixed_terms.push(CompiledFixedTerm {
                term: term.clone(),
                col_start,
                col_len,
                col_names: names,
            });
        }

        let n_beta = x_cols.len();
        let mut x_means = vec![0.0; n_beta];
        let mut x_centered = vec![0.0; n_obs * n_beta];
        let mut beta_scales = vec![2.5; n_beta];

        let y_prior_scale = if config.family == Family::Gaussian {
            y_sd
        } else {
            1.0
        };

        for j in 0..n_beta {
            let col = &x_cols[j];
            let mean = col.iter().sum::<f64>() / (n_obs as f64);
            let var = col.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / ((n_obs - 1) as f64);
            let sd = var.sqrt();
            if sd <= 1e-12 || !sd.is_finite() {
                return Err(BfError::Design(format!(
                    "Fixed-effect column '{}' is constant or collinear",
                    x_col_names[j]
                )));
            }

            // Center X internally when intercept is present (matching rstanarm `xbar` centering)
            let shift = if config.include_intercept { mean } else { 0.0 };
            x_means[j] = shift;
            for r in 0..n_obs {
                x_centered[r * n_beta + j] = col[r] - shift;
            }

            // rstanarm autoscale = TRUE:
            // scale_j = 2.5 * y_prior_scale / x_scale, where x_scale = 1.0 if binary 0/1 else sd(x_j).
            let is_zero_one = col.iter().all(|&v| v == 0.0 || v == 1.0);
            let x_scale = if is_zero_one { 1.0 } else { sd };
            beta_scales[j] = 2.5 * y_prior_scale / x_scale;
        }

        // Exact rstanarm default_prior_intercept(family):
        // Gaussian (any link) -> N(y_mean if Identity else 0.0, 2.5 * y_sd); non-Gaussian -> N(0, 2.5)
        let (intercept_loc, intercept_scale) = if config.family == Family::Gaussian {
            if config.link == Link::Identity {
                (y_mean, 2.5 * y_sd)
            } else {
                (0.0, 2.5 * y_sd)
            }
        } else {
            (0.0, 2.5)
        };

        let aux_rate = if config.family == Family::Gaussian {
            1.0 / y_sd
        } else {
            1.0
        };

        let priors = PriorSpec {
            intercept_loc,
            intercept_scale,
            beta_scales,
            aux_rate,
            decov: DecovPrior::default(),
        };

        // 4. Compile random-effect blocks (with JASP non-estimable slope pruning & `||` splitting)
        let mut random_blocks = Vec::new();
        let mut pruned_slopes: BTreeMap<String, Vec<String>> = BTreeMap::new();

        for (spec_idx, re) in config.random_effects.iter().enumerate() {
            let (group_levels, group_codes) = match data.columns.get(&re.group_var) {
                Some(Column::Factor { levels, codes, .. }) => (levels.clone(), codes.clone()),
                _ => {
                    return Err(BfError::Design(format!(
                        "Random-effect grouping variable '{}' must be a Factor column",
                        re.group_var
                    )));
                }
            };
            let n_groups = group_levels.len();
            if n_groups < 2 {
                return Err(BfError::Design(format!(
                    "Random-effect grouping factor '{}' must have at least 2 levels (got {})",
                    re.group_var, n_groups
                )));
            }
            if n_groups >= n_obs {
                return Err(BfError::Design(format!(
                    "Random-effect grouping factor '{}' has as many levels ({}) as observations ({})",
                    re.group_var, n_groups, n_obs
                )));
            }

            // Prune non-estimable slopes if enabled (matching `.mmModelFormula` in MixedModelsCommon.R)
            let mut kept_terms = Vec::new();
            let mut removed = Vec::new();
            for term in &re.slope_terms {
                if config.prune_inestimable_slopes
                    && !is_random_slope_estimable(data, &group_codes, n_groups, term)
                {
                    removed.push(term.label());
                } else {
                    kept_terms.push(term.clone());
                }
            }
            if !removed.is_empty() {
                pruned_slopes.insert(re.group_var.clone(), removed);
            }

            if !re.include_intercept && kept_terms.is_empty() {
                return Err(BfError::Design(format!(
                    "No estimable random effects remain for grouping factor '{}'",
                    re.group_var
                )));
            }

            // Build columns for intercept + each kept slope term
            let mut block_cols: Vec<(String, Vec<f64>)> = Vec::new();
            if re.include_intercept {
                block_cols.push(("(Intercept)".to_string(), vec![1.0; n_obs]));
            }
            for term in &kept_terms {
                let (mat, names) = build_term_columns(data, term, &predictors)?;
                for j in 0..mat.ncols() {
                    let mut col_vec = Vec::with_capacity(n_obs);
                    for r in 0..n_obs {
                        col_vec.push(mat[(r, j)]);
                    }
                    block_cols.push((names[j].clone(), col_vec));
                }
            }

            if re.correlated || block_cols.len() == 1 {
                let q = block_cols.len();
                let mut z_rows = vec![0.0; n_obs * q];
                let mut term_names = Vec::with_capacity(q);
                for (k, (tname, col)) in block_cols.into_iter().enumerate() {
                    term_names.push(tname);
                    for r in 0..n_obs {
                        z_rows[r * q + k] = col[r];
                    }
                }
                random_blocks.push(CompiledRandomBlock {
                    group_var: re.group_var.clone(),
                    group_levels,
                    group_idx: group_codes,
                    n_groups,
                    q,
                    term_names,
                    z_rows,
                    correlated: re.correlated,
                    parent_spec_idx: spec_idx,
                });
            } else {
                // Uncorrelated (`||`): split into independent 1D blocks (matching lme4/rstanarm)
                for (tname, col) in block_cols {
                    random_blocks.push(CompiledRandomBlock {
                        group_var: re.group_var.clone(),
                        group_levels: group_levels.clone(),
                        group_idx: group_codes.clone(),
                        n_groups,
                        q: 1,
                        term_names: vec![tname],
                        z_rows: col,
                        correlated: false,
                        parent_spec_idx: spec_idx,
                    });
                }
            }
        }

        // 5. Build flat unconstrained parameter layout
        let mut cursor = 0usize;
        let intercept_idx = if config.include_intercept {
            let idx = cursor;
            cursor += 1;
            Some(idx)
        } else {
            None
        };
        let beta_start = cursor;
        cursor += n_beta;
        let log_aux_idx = if config.family.has_aux() {
            let idx = cursor;
            cursor += 1;
            Some(idx)
        } else {
            None
        };
        let mut block_offsets = Vec::with_capacity(random_blocks.len());
        for blk in &random_blocks {
            let h_start = cursor;
            let h_len = decov_hyper_dim(blk.q);
            cursor += h_len;
            let zb_start = cursor;
            let zb_len = blk.n_groups * blk.q;
            cursor += zb_len;
            block_offsets.push((h_start, h_len, zb_start, zb_len));
        }

        let layout = ParamLayout {
            total_dim: cursor,
            intercept_idx,
            beta_start,
            n_beta,
            log_aux_idx,
            block_offsets,
        };

        Ok(Self {
            family: config.family,
            link: config.link,
            n_obs,
            y,
            trials,
            include_intercept: config.include_intercept,
            x_centered,
            x_means,
            x_col_names,
            fixed_terms,
            predictors,
            random_blocks,
            pruned_slopes,
            priors,
            layout,
            y_mean,
            y_sd,
        })
    }

    /// Evaluate the uncentered fixed-effect design row `[1 (if intercept), x_1, ..., x_p]`
    /// for a reference-grid cell:
    /// - `factor_levels`: map `var -> Some(level_idx)` (or missing / `None` to average equally over
    ///   all levels of that factor, which under `contr.bayes` evaluates to `0.0`).
    /// - `cont_values`: map `var -> value` (missing continuous covariates default to their sample mean).
    pub fn design_row_for_cell(
        &self,
        factor_levels: &BTreeMap<String, usize>,
        cont_values: &BTreeMap<String, f64>,
    ) -> Vec<f64> {
        let mut row = Vec::with_capacity(self.layout.n_beta + usize::from(self.include_intercept));
        if self.include_intercept {
            row.push(1.0);
        }
        for ft in &self.fixed_terms {
            let mut vec = vec![1.0_f64];
            for comp in &ft.term.components {
                let comp_vals: Vec<f64> = match &self.predictors[comp] {
                    PredictorMeta::Factor { contrast, .. } => {
                        let nc = contrast.ncols();
                        if let Some(&lvl) = factor_levels.get(comp) {
                            (0..nc).map(|j| contrast[(lvl, j)]).collect()
                        } else {
                            // Unweighted average across all factor levels under contr.bayes is 0!
                            vec![0.0; nc]
                        }
                    }
                    PredictorMeta::Continuous { mean, .. } => {
                        let v = cont_values.get(comp).copied().unwrap_or(*mean);
                        vec![v]
                    }
                };
                let mut next = Vec::with_capacity(vec.len() * comp_vals.len());
                for &a in &vec {
                    for &b in &comp_vals {
                        next.push(a * b);
                    }
                }
                vec = next;
            }
            row.extend(vec);
        }
        row
    }

    /// Evaluate the derivative of the fixed-effect linear predictor with respect to a continuous
    /// variable `trend_var` at a reference-grid cell: `d(eta) / d(trend_var)`.
    pub fn trend_row_for_cell(
        &self,
        trend_var: &str,
        factor_levels: &BTreeMap<String, usize>,
        cont_values: &BTreeMap<String, f64>,
    ) -> Result<Vec<f64>> {
        let base_val = match self.predictors.get(trend_var) {
            Some(PredictorMeta::Continuous { mean, .. }) => *mean,
            _ => {
                return Err(BfError::InvalidInput(format!(
                    "Trend variable '{trend_var}' must be a continuous predictor in the model"
                )));
            }
        };
        let mut c0 = cont_values.clone();
        c0.insert(trend_var.to_string(), base_val);
        let mut c1 = cont_values.clone();
        c1.insert(trend_var.to_string(), base_val + 1.0);
        let r0 = self.design_row_for_cell(factor_levels, &c0);
        let r1 = self.design_row_for_cell(factor_levels, &c1);
        Ok(r1.iter().zip(&r0).map(|(&a, &b)| a - b).collect())
    }
}

/// Validate response values against the chosen family and convert `Binomial` proportions -> counts.
fn validate_response(
    data: &DataTable,
    family: Family,
    trials_col: Option<&str>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = data.n_rows();
    let y = &data.y;
    if y.iter().any(|v| !v.is_finite()) {
        return Err(BfError::InvalidInput(
            "Response values must all be finite".into(),
        ));
    }

    match family {
        Family::Gaussian => Ok((y.clone(), vec![1.0; n])),
        Family::Bernoulli => {
            if !y.iter().all(|&v| v == 0.0 || v == 1.0) {
                return Err(BfError::InvalidInput(
                    "Bernoulli family requires binary 0/1 response values".into(),
                ));
            }
            let sum: f64 = y.iter().sum();
            if sum <= 0.0 || sum >= (n as f64) {
                return Err(BfError::InvalidInput(
                    "Bernoulli response must contain both 0s and 1s".into(),
                ));
            }
            Ok((y.clone(), vec![1.0; n]))
        }
        Family::Binomial => {
            let tname = trials_col.ok_or_else(|| {
                BfError::InvalidInput(
                    "Binomial family requires a `trials_col` column in DataTable".into(),
                )
            })?;
            let trials = match data.columns.get(tname) {
                Some(Column::Continuous(v)) => v.clone(),
                _ => {
                    return Err(BfError::InvalidInput(format!(
                        "Trials column '{tname}' must be a numeric column in DataTable"
                    )));
                }
            };
            if trials
                .iter()
                .any(|&t| !t.is_finite() || t <= 0.0 || (t - t.round()).abs() > 1e-6)
            {
                return Err(BfError::InvalidInput(
                    "Binomial trials must be positive integers".into(),
                ));
            }
            // Accept either integer success counts k in [0, n] OR proportions p in [0, 1] (matching JASP)
            let all_int = y.iter().all(|&v| (v - v.round()).abs() < 1e-6);
            let mut successes = Vec::with_capacity(n);
            if all_int && y.iter().any(|&v| v > 1.0) {
                for (&k, &tr) in y.iter().zip(&trials) {
                    if k < 0.0 || k > tr + 1e-6 {
                        return Err(BfError::InvalidInput(
                            "Binomial successes must satisfy 0 <= k <= trials".into(),
                        ));
                    }
                    successes.push(k.round());
                }
            } else if y.iter().all(|&v| (0.0..=1.0).contains(&v)) {
                for (&p, &tr) in y.iter().zip(&trials) {
                    let k = p * tr;
                    if (k - k.round()).abs() > 1e-3 {
                        return Err(BfError::InvalidInput(
                            "Binomial response * trials must be integer counts".into(),
                        ));
                    }
                    successes.push(k.round());
                }
            } else {
                return Err(BfError::InvalidInput(
                    "Binomial response must be integer counts in [0, trials] or proportions in [0, 1]".into(),
                ));
            }
            Ok((successes, trials))
        }
        Family::Poisson | Family::NegativeBinomial => {
            if y.iter().any(|&v| v < 0.0 || (v - v.round()).abs() > 1e-6) {
                return Err(BfError::InvalidInput(format!(
                    "{:?} family requires non-negative integer counts",
                    family
                )));
            }
            Ok((y.iter().map(|&v| v.round()).collect(), vec![1.0; n]))
        }
        Family::Gamma | Family::InverseGaussian => {
            if y.iter().any(|&v| v <= 0.0) {
                return Err(BfError::InvalidInput(format!(
                    "{:?} family requires strictly positive response values",
                    family
                )));
            }
            Ok((y.clone(), vec![1.0; n]))
        }
        Family::Beta => {
            if y.iter().any(|&v| v <= 0.0 || v >= 1.0) {
                return Err(BfError::InvalidInput(
                    "Beta family requires response values strictly inside (0, 1)".into(),
                ));
            }
            Ok((y.clone(), vec![1.0; n]))
        }
    }
}

/// Build design columns for a single term (main effect or interaction) using `contr.bayes`
/// for factors and raw values for continuous covariates.
fn build_term_columns(
    data: &DataTable,
    term: &Term,
    predictors: &BTreeMap<String, PredictorMeta>,
) -> Result<(DMatrix<f64>, Vec<String>)> {
    let n = data.n_rows();
    if term.components.is_empty() {
        return Err(BfError::Design("Empty model term".into()));
    }

    let mut cur_mat: Option<DMatrix<f64>> = None;
    let mut cur_names: Vec<String> = Vec::new();

    for comp in &term.components {
        let col = data
            .columns
            .get(comp)
            .ok_or_else(|| BfError::Design(format!("Unknown variable '{comp}' in term")))?;
        let (mat, names) = match (col, &predictors[comp]) {
            (Column::Factor { codes, .. }, PredictorMeta::Factor { contrast, .. }) => {
                let nc = contrast.ncols();
                let mut m = DMatrix::zeros(n, nc);
                for (r, &code) in codes.iter().enumerate() {
                    for j in 0..nc {
                        m[(r, j)] = contrast[(code, j)];
                    }
                }
                let names = (1..=nc).map(|j| format!("{comp}{j}")).collect();
                (m, names)
            }
            (Column::Continuous(vals), PredictorMeta::Continuous { .. }) => {
                let mut m = DMatrix::zeros(n, 1);
                for (r, &v) in vals.iter().enumerate() {
                    m[(r, 0)] = v;
                }
                (m, vec![comp.clone()])
            }
            _ => unreachable!(),
        };

        if let Some(prev) = cur_mat {
            let p1 = prev.ncols();
            let p2 = mat.ncols();
            let mut next = DMatrix::zeros(n, p1 * p2);
            for r in 0..n {
                for c1 in 0..p1 {
                    let av = prev[(r, c1)];
                    for c2 in 0..p2 {
                        next[(r, c1 * p2 + c2)] = av * mat[(r, c2)];
                    }
                }
            }
            let mut next_names = Vec::with_capacity(p1 * p2);
            for n1 in &cur_names {
                for n2 in &names {
                    next_names.push(format!("{n1}:{n2}"));
                }
            }
            cur_mat = Some(next);
            cur_names = next_names;
        } else {
            cur_mat = Some(mat);
            cur_names = names;
        }
    }

    Ok((cur_mat.unwrap(), cur_names))
}

/// JASP `.mmModelFormula` estimability checks for random slopes:
/// 1. Every factor component must vary within at least one group (not purely between-group).
/// 2. If all components are categorical, at least one `(group, cell)` combination must have > 1 observation
///    (prevents confounding a within-group factor slope with the residual variance).
// @method: mixed-prune-slopes
fn is_random_slope_estimable(
    data: &DataTable,
    group_codes: &[usize],
    n_groups: usize,
    term: &Term,
) -> bool {
    let mut has_continuous = false;
    let mut factor_cols: Vec<(&[usize], usize)> = Vec::new();

    for comp in &term.components {
        match data.columns.get(comp) {
            Some(Column::Continuous(vals)) => {
                has_continuous = true;
                // Must vary within at least one group
                let mut first_val = vec![None::<f64>; n_groups];
                let mut varies = false;
                for (&g, &v) in group_codes.iter().zip(vals) {
                    if let Some(fv) = first_val[g] {
                        if (v - fv).abs() > 1e-12 {
                            varies = true;
                            break;
                        }
                    } else {
                        first_val[g] = Some(v);
                    }
                }
                if !varies {
                    return false;
                }
            }
            Some(Column::RandomIndex { .. }) => return false,
            Some(Column::Factor { levels, codes, .. }) => {
                let mut seen: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_groups];
                for (&g, &c) in group_codes.iter().zip(codes) {
                    seen[g].insert(c);
                }
                if seen.iter().all(|s| s.len() <= 1) {
                    return false;
                }
                factor_cols.push((codes.as_slice(), levels.len()));
            }
            None => return false,
        }
    }

    // Check #2 (matching JASP MixedModelsCommon.R lines 303-318):
    // For purely categorical random slopes, verify at least one (group, factor_combo) cell has > 1 obs.
    if !has_continuous && !factor_cols.is_empty() {
        let mut counts: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
        for i in 0..group_codes.len() {
            let mut key = Vec::with_capacity(1 + factor_cols.len());
            key.push(group_codes[i]);
            for &(codes, _) in &factor_cols {
                key.push(codes[i]);
            }
            let c = counts.entry(key).or_insert(0);
            *c += 1;
            if *c > 1 {
                return true;
            }
        }
        return false;
    }

    true
}
