//! Post-processing for Bayesian (Generalized) Linear Mixed Models:
//! - `stanova` back-transformed per-term tables (`deviation` and `marginal_means` modes)
//! - Raw fixed-effects estimates (`FEsummary`)
//! - `VarCorr` variance/SD/correlation matrices & auxiliary dispersion (`REsummary`)
//! - `ranef` group-level random-effect estimates (`REEstimatesSummary`)
//! - `emmeans`, `emtrends`, and custom linear `contrasts` (linear & response scales, Median + HPD)

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{BfError, Result};
use crate::mixed::diagnostics::{
    bfmi, hpd_interval_sorted, quantile_sorted, summarize_chains, ParamDiagnosticSummary,
};
use crate::mixed::loo::{compute_waic_and_loo_streaming, FitStats};
use crate::mixed::model::{decode_draw_params, ChainRawOutput, DecodedDrawParams, ProgressCallback};
use crate::mixed::model_spec::{CompiledMixedModel, PredictorMeta};

/// A single row in a `stanova`-style term summary table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StanovaRow {
    pub level: String,
    pub mean: f64,
    pub mad_sd: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub rhat: f64,
    pub ess_bulk: f64,
    pub ess_tail: f64,
}

/// Summary table for one fixed term (or `(Intercept)`), matching `.mmSummaryStanova`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StanovaTermTable {
    pub term: String,
    /// `"intercept"`, `"deviation"`, `"marginal_means"`, or `"trend"`.
    pub kind: String,
    pub rows: Vec<StanovaRow>,
}

/// Random-effect variance & correlation estimates for one grouping factor (matching `rstanarm::VarCorr`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VarCorrGroup {
    pub group_var: String,
    pub n_groups: usize,
    pub correlated: bool,
    pub term_names: Vec<String>,
    pub std_devs: Vec<f64>,
    pub variances: Vec<f64>,
    /// `q x q` correlation matrix (identity when uncorrelated `||`).
    pub correlations: Vec<Vec<f64>>,
}

/// Group-level random-effect posterior means (`rstanarm::ranef`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RanefGroup {
    pub group_var: String,
    pub group_levels: Vec<String>,
    pub term_names: Vec<String>,
    /// Row-major `n_groups x q` posterior means.
    pub estimates: Vec<Vec<f64>>,
}

/// Global NUTS & convergence diagnostics (matching JASP's Stan warning checks).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McmcDiagnostics {
    pub n_chains: usize,
    pub n_warmup: usize,
    pub n_draws_per_chain: usize,
    pub total_draws: usize,
    pub divergences: usize,
    pub max_treedepth_hits: usize,
    pub bfmi_per_chain: Vec<f64>,
    pub n_low_bfmi_chains: usize,
    pub max_rhat: f64,
    pub min_ess_bulk: f64,
    pub min_ess_tail: f64,
}

/// Single row of an `emmeans` or `emtrends` output table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmmeansRow {
    /// Grid cell coordinates `(variable_name -> level_label_or_numeric_string)`.
    pub cell: BTreeMap<String, String>,
    pub median: f64,
    pub mean: f64,
    pub sd: f64,
    pub hpd_lower: f64,
    pub hpd_upper: f64,
}

/// Output of `emmeans` or `emtrends`, retaining pooled posterior draws for custom contrasts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmmeansResult {
    pub terms: Vec<String>,
    pub response_scale: bool,
    pub ci_level: f64,
    pub averaged_over: Vec<String>,
    pub rows: Vec<EmmeansRow>,
    /// Posterior draws per row (`rows.len() x total_draws`), enabling exact contrast evaluation.
    pub draws: Vec<Vec<f64>>,
}

/// Named linear contrast over rows of an `EmmeansResult`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContrastRow {
    pub name: String,
    pub median: f64,
    pub mean: f64,
    pub sd: f64,
    pub hpd_lower: f64,
    pub hpd_upper: f64,
}

impl EmmeansResult {
    /// Compute posterior summaries (Median + HPD) for one or more linear contrasts
    /// `(name, weights)` over the rows of this `EmmeansResult`.
    pub fn contrasts(
        &self,
        specs: &[(String, Vec<f64>)],
        ci_level: f64,
    ) -> Result<Vec<ContrastRow>> {
        let n_rows = self.rows.len();
        if n_rows == 0 || self.draws.is_empty() {
            return Ok(Vec::new());
        }
        let n_draws = self.draws[0].len();
        let mut out = Vec::with_capacity(specs.len());

        for (name, w) in specs {
            if w.len() != n_rows {
                return Err(BfError::InvalidInput(format!(
                    "Contrast '{}' has {} weights, expected {}",
                    name,
                    w.len(),
                    n_rows
                )));
            }
            let mut c_draws = vec![0.0; n_draws];
            for (r, &wr) in w.iter().enumerate() {
                if wr == 0.0 {
                    continue;
                }
                let row_d = &self.draws[r];
                for s in 0..n_draws {
                    c_draws[s] += wr * row_d[s];
                }
            }
            let summary = summarize_flat_hpd(&c_draws, ci_level);
            out.push(ContrastRow {
                name: name.clone(),
                median: summary.0,
                mean: summary.1,
                sd: summary.2,
                hpd_lower: summary.3,
                hpd_upper: summary.4,
            });
        }
        Ok(out)
    }
}

/// Complete fitted Bayesian Mixed Model result with all JASP tables and post-hoc query methods.
#[derive(Debug, Clone)]
pub struct MixedFit {
    pub compiled: CompiledMixedModel,
    pub ci_level: f64,
    /// `stanova` tables in `"deviation"` mode (`diff_intercept = TRUE`, JASP default).
    pub stanova_deviations: Vec<StanovaTermTable>,
    /// `stanova` tables in `"marginalMeans"` mode (`diff_intercept = FALSE`).
    pub stanova_marginal_means: Vec<StanovaTermTable>,
    /// Raw uncentered fixed-effects parameter summaries (`FEsummary`).
    pub fixed_effects: Vec<ParamDiagnosticSummary>,
    /// Auxiliary dispersion parameter summary (`sigma` for Gaussian, `alpha`/`phi`/`lambda` otherwise).
    pub aux_summary: Option<ParamDiagnosticSummary>,
    /// Variance/Correlation estimates per grouping factor (`REsummary`).
    pub var_corr: Vec<VarCorrGroup>,
    /// Group-level random-effect posterior means (`REEstimatesSummary`).
    pub ranef: Vec<RanefGroup>,
    /// WAIC & PSIS-LOO fit statistics (`modelSummary`).
    pub fit_stats: FitStats,
    /// Global NUTS convergence diagnostics.
    pub diagnostics: McmcDiagnostics,
    /// Per-chain uncentered fixed-effect draws (`n_chains x n_draws x n_fe`) for `emmeans`/`emtrends`/plots.
    pub fixed_draws: Vec<Vec<Vec<f64>>>,
    /// Names of raw fixed-effect columns (`["(Intercept)", ...x_col_names]`).
    pub fixed_names: Vec<String>,
}

/// Build a full `MixedFit` from raw parallel NUTS chain outputs, using O(S) streaming
/// WAIC/PSIS-LOO (no `S x N` log-likelihood matrix) and optional progress/cancellation ticks.
pub fn build_mixed_fit_with_progress(
    compiled: CompiledMixedModel,
    raw_chains: Vec<ChainRawOutput>,
    warmup: usize,
    ci_level: f64,
    on_progress: Option<ProgressCallback>,
) -> Result<MixedFit> {
    if raw_chains.is_empty() || raw_chains[0].unconstrained_draws.is_empty() {
        return Err(BfError::InvalidInput(
            "raw_chains must contain at least one chain with >= 1 draw".into(),
        ));
    }
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(BfError::InvalidInput("ci_level must be in (0, 1)".into()));
    }
    let n_chains = raw_chains.len();
    let n_draws = raw_chains[0].unconstrained_draws.len();
    let total_draws = n_chains * n_draws;

    // 1. Decode all draws into compact constrained parameters ONLY (zero O(N) allocation)
    let mut decoded_chains: Vec<Vec<DecodedDrawParams>> = Vec::with_capacity(n_chains);
    let mut fixed_draws: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n_chains);

    let mut divergences = 0usize;
    let mut max_treedepth_hits = 0usize;
    let mut bfmi_per_chain = Vec::with_capacity(n_chains);

    for ch in &raw_chains {
        divergences += ch.divergences;
        max_treedepth_hits += ch.max_treedepth_hits;
        bfmi_per_chain.push(bfmi(&ch.energies));

        let mut d_chain = Vec::with_capacity(n_draws);
        let mut f_chain = Vec::with_capacity(n_draws);
        for theta in &ch.unconstrained_draws {
            let dec = decode_draw_params(&compiled, theta);
            f_chain.push(dec.fixed_uncentered.clone());
            d_chain.push(dec);
        }
        decoded_chains.push(d_chain);
        fixed_draws.push(f_chain);
    }

    let n_low_bfmi_chains = bfmi_per_chain
        .iter()
        .filter(|&&b| b.is_finite() && b < 0.2)
        .count();

    // 2. Fixed-effect names and raw summaries
    let mut fixed_names =
        Vec::with_capacity(compiled.layout.n_beta + usize::from(compiled.include_intercept));
    if compiled.include_intercept {
        fixed_names.push("(Intercept)".to_string());
    }
    fixed_names.extend(compiled.x_col_names.clone());

    let n_fe = fixed_names.len();
    let mut fixed_effects = Vec::with_capacity(n_fe);
    for j in 0..n_fe {
        let param_chains: Vec<Vec<f64>> = fixed_draws
            .iter()
            .map(|ch| ch.iter().map(|d| d[j]).collect())
            .collect();
        fixed_effects.push(summarize_chains(&fixed_names[j], &param_chains, ci_level));
    }

    // 3. Auxiliary dispersion summary (`sigma`, shape, precision, etc.)
    let aux_summary = if compiled.family.has_aux() {
        let aux_name = match compiled.family {
            crate::mixed::families::Family::Gaussian => "sigma",
            crate::mixed::families::Family::Gamma => "shape",
            crate::mixed::families::Family::InverseGaussian => "lambda",
            crate::mixed::families::Family::NegativeBinomial => "reciprocal_dispersion",
            crate::mixed::families::Family::Beta => "phi",
            _ => "aux",
        };
        let aux_chains: Vec<Vec<f64>> = decoded_chains
            .iter()
            .map(|ch| ch.iter().map(|d| d.aux.unwrap()).collect())
            .collect();
        Some(summarize_chains(aux_name, &aux_chains, ci_level))
    } else {
        None
    };

    // 4. Global Rhat & ESS across fixed effects, aux, and variance components
    let mut max_rhat = 1.0_f64;
    let mut min_ess_bulk = f64::INFINITY;
    let mut min_ess_tail = f64::INFINITY;
    let mut absorb_diag = |s: &ParamDiagnosticSummary| {
        if s.rhat.is_nan() {
            max_rhat = f64::NAN;
        } else if !max_rhat.is_nan() && s.rhat > max_rhat {
            max_rhat = s.rhat;
        }
        if s.ess_bulk.is_nan() {
            min_ess_bulk = f64::NAN;
        } else if !min_ess_bulk.is_nan() && s.ess_bulk < min_ess_bulk {
            min_ess_bulk = s.ess_bulk;
        }
        if s.ess_tail.is_nan() {
            min_ess_tail = f64::NAN;
        } else if !min_ess_tail.is_nan() && s.ess_tail < min_ess_tail {
            min_ess_tail = s.ess_tail;
        }
    };
    for s in &fixed_effects {
        absorb_diag(s);
    }
    if let Some(ref s) = aux_summary {
        absorb_diag(s);
    }

    // Track Rhat/ESS on random-effect variance diagonals as well
    for (g, blk) in compiled.random_blocks.iter().enumerate() {
        let q = blk.q;
        for k in 0..q {
            let sd_chains: Vec<Vec<f64>> = decoded_chains
                .iter()
                .map(|ch| {
                    ch.iter()
                        .map(|d| d.block_sigma[g][k * q + k].max(0.0).sqrt())
                        .collect()
                })
                .collect();
            let s = summarize_chains(
                format!("sd[{}:{}]", blk.group_var, blk.term_names[k]),
                &sd_chains,
                ci_level,
            );
            absorb_diag(&s);
        }
    }
    if min_ess_bulk.is_infinite() && min_ess_bulk.is_sign_positive() {
        min_ess_bulk = total_draws as f64;
    }
    if min_ess_tail.is_infinite() && min_ess_tail.is_sign_positive() {
        min_ess_tail = total_draws as f64;
    }

    // 5. Reassemble VarCorr and ranef by parent RandomEffectSpec
    let (var_corr, ranef) = assemble_var_corr_and_ranef(&compiled, &decoded_chains, total_draws);

    // 6. Compute WAIC & PSIS-LOO via streaming parallel chunk evaluation (zero S x N RAM!)
    let flat_draws: Vec<&DecodedDrawParams> = decoded_chains.iter().flatten().collect();
    let fit_stats = compute_waic_and_loo_streaming(&compiled, &flat_draws, on_progress.as_ref())?;

    // 7. Compute `stanova` tables in both `deviation` and `marginalMeans` modes
    let stanova_deviations = compute_stanova_tables(&compiled, &fixed_draws, true, ci_level);
    let stanova_marginal_means = compute_stanova_tables(&compiled, &fixed_draws, false, ci_level);

    let diagnostics = McmcDiagnostics {
        n_chains,
        n_warmup: warmup,
        n_draws_per_chain: n_draws,
        total_draws,
        divergences,
        max_treedepth_hits,
        bfmi_per_chain,
        n_low_bfmi_chains,
        max_rhat,
        min_ess_bulk,
        min_ess_tail,
    };

    Ok(MixedFit {
        compiled,
        ci_level,
        stanova_deviations,
        stanova_marginal_means,
        fixed_effects,
        aux_summary,
        var_corr,
        ranef,
        fit_stats,
        diagnostics,
        fixed_draws,
        fixed_names,
    })
}

/// Build a full `MixedFit` from raw parallel NUTS chain outputs (backwards-compatible wrapper).
pub fn build_mixed_fit(
    compiled: CompiledMixedModel,
    raw_chains: Vec<ChainRawOutput>,
    warmup: usize,
    ci_level: f64,
) -> MixedFit {
    build_mixed_fit_with_progress(compiled, raw_chains, warmup, ci_level, None)
        .expect("build_mixed_fit without progress callback cannot be cancelled")
}

// @method: mixed-varcorr-ranef
fn assemble_var_corr_and_ranef(
    compiled: &CompiledMixedModel,
    decoded_chains: &[Vec<DecodedDrawParams>],
    total_draws: usize,
) -> (Vec<VarCorrGroup>, Vec<RanefGroup>) {
    // Group compiled blocks by parent_spec_idx
    let mut by_parent: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (g, blk) in compiled.random_blocks.iter().enumerate() {
        by_parent.entry(blk.parent_spec_idx).or_default().push(g);
    }

    let inv_s = 1.0 / (total_draws as f64);
    let mut var_corr = Vec::with_capacity(by_parent.len());
    let mut ranef = Vec::with_capacity(by_parent.len());

    for (_pidx, block_indices) in by_parent {
        let first_blk = &compiled.random_blocks[block_indices[0]];
        let group_var = first_blk.group_var.clone();
        let group_levels = first_blk.group_levels.clone();
        let n_groups = first_blk.n_groups;
        let correlated = first_blk.correlated && block_indices.len() == 1;

        let mut term_names = Vec::new();
        let mut variances = Vec::new();
        let mut std_devs = Vec::new();
        let mut ranef_cols: Vec<Vec<f64>> = Vec::new();

        if correlated {
            let g = block_indices[0];
            let blk = &compiled.random_blocks[g];
            let q = blk.q;
            term_names.extend(blk.term_names.clone());

            // Posterior mean of Sigma_g (matches rstanarm:::VarCorr.stanreg)
            let mut mean_sigma = vec![0.0; q * q];
            let mut mean_b = vec![0.0; n_groups * q];
            for ch in decoded_chains {
                for dec in ch {
                    for (acc, &v) in mean_sigma.iter_mut().zip(&dec.block_sigma[g]) {
                        *acc += v;
                    }
                    for (acc, &v) in mean_b.iter_mut().zip(&dec.block_b[g]) {
                        *acc += v;
                    }
                }
            }
            for v in &mut mean_sigma {
                *v *= inv_s;
            }
            for v in &mut mean_b {
                *v *= inv_s;
            }

            for k in 0..q {
                let var_k = mean_sigma[k * q + k].max(0.0);
                variances.push(var_k);
                std_devs.push(var_k.sqrt());
            }
            let mut corr = vec![vec![0.0; q]; q];
            for i in 0..q {
                corr[i][i] = 1.0;
                for j in 0..i {
                    let denom = std_devs[i] * std_devs[j];
                    let r = if denom > 0.0 {
                        (mean_sigma[i * q + j] / denom).clamp(-1.0, 1.0)
                    } else {
                        0.0
                    };
                    corr[i][j] = r;
                    corr[j][i] = r;
                }
            }

            let mut est = vec![vec![0.0; q]; n_groups];
            for j in 0..n_groups {
                for k in 0..q {
                    est[j][k] = mean_b[j * q + k];
                }
            }

            var_corr.push(VarCorrGroup {
                group_var: group_var.clone(),
                n_groups,
                correlated: true,
                term_names: term_names.clone(),
                std_devs,
                variances,
                correlations: corr,
            });
            ranef.push(RanefGroup {
                group_var,
                group_levels,
                term_names,
                estimates: est,
            });
        } else {
            // Uncorrelated (`||`): recombine independent 1D blocks
            for &g in &block_indices {
                let blk = &compiled.random_blocks[g];
                term_names.push(blk.term_names[0].clone());
                let mut sum_var = 0.0;
                let mut sum_b = vec![0.0; n_groups];
                for ch in decoded_chains {
                    for dec in ch {
                        sum_var += dec.block_sigma[g][0];
                        for (acc, &v) in sum_b.iter_mut().zip(&dec.block_b[g]) {
                            *acc += v;
                        }
                    }
                }
                let var_k = (sum_var * inv_s).max(0.0);
                variances.push(var_k);
                std_devs.push(var_k.sqrt());
                for v in &mut sum_b {
                    *v *= inv_s;
                }
                ranef_cols.push(sum_b);
            }
            let q = term_names.len();
            let mut corr = vec![vec![0.0; q]; q];
            for i in 0..q {
                corr[i][i] = 1.0;
            }
            let mut est = vec![vec![0.0; q]; n_groups];
            for j in 0..n_groups {
                for k in 0..q {
                    est[j][k] = ranef_cols[k][j];
                }
            }
            var_corr.push(VarCorrGroup {
                group_var: group_var.clone(),
                n_groups,
                correlated: false,
                term_names: term_names.clone(),
                std_devs,
                variances,
                correlations: corr,
            });
            ranef.push(RanefGroup {
                group_var,
                group_levels,
                term_names,
                estimates: est,
            });
        }
    }

    (var_corr, ranef)
}

/// Compute `stanova`-equivalent per-term tables (`diff_intercept = true` for deviations,
/// `false` for marginal means).
// @method: mixed-stanova-tables
fn compute_stanova_tables(
    compiled: &CompiledMixedModel,
    fixed_draws: &[Vec<Vec<f64>>],
    diff_intercept: bool,
    ci_level: f64,
) -> Vec<StanovaTermTable> {
    let mut tables = Vec::new();
    let empty_f = BTreeMap::new();
    let empty_c = BTreeMap::new();

    // Grand mean design row (all factors averaged = 0 under contr.bayes, continuous at sample mean)
    let grand_row = compiled.design_row_for_cell(&empty_f, &empty_c);

    // 1. Intercept table
    if compiled.include_intercept {
        let row_summary = project_and_summarize("(Intercept)", &grand_row, fixed_draws, ci_level);
        tables.push(StanovaTermTable {
            term: "(Intercept)".to_string(),
            kind: "intercept".to_string(),
            rows: vec![row_summary],
        });
    }

    // 2. One table per fixed-effect term
    for ft in &compiled.fixed_terms {
        let mut factor_vars = Vec::new();
        let mut cont_vars = Vec::new();
        for comp in &ft.term.components {
            match &compiled.predictors[comp] {
                PredictorMeta::Factor { levels, .. } => {
                    factor_vars.push((comp.clone(), levels.clone()))
                }
                PredictorMeta::Continuous { .. } => cont_vars.push(comp.clone()),
            }
        }

        if cont_vars.is_empty() {
            // Pure categorical main effect or interaction -> evaluate over Cartesian product of factor levels
            let cells = cartesian_factor_cells(&factor_vars);
            let mut rows = Vec::with_capacity(cells.len());
            for (label, fmap) in cells {
                let cell_row = compiled.design_row_for_cell(&fmap, &empty_c);
                let weights: Vec<f64> = if diff_intercept {
                    cell_row
                        .iter()
                        .zip(&grand_row)
                        .map(|(&a, &b)| a - b)
                        .collect()
                } else {
                    cell_row
                };
                rows.push(project_and_summarize(
                    &label,
                    &weights,
                    fixed_draws,
                    ci_level,
                ));
            }
            tables.push(StanovaTermTable {
                term: ft.term.label(),
                kind: if diff_intercept {
                    "deviation".to_string()
                } else {
                    "marginal_means".to_string()
                },
                rows,
            });
        } else if cont_vars.len() == 1 && factor_vars.is_empty() {
            // Single continuous main effect -> conditional slope (trend)
            let w = compiled
                .trend_row_for_cell(&cont_vars[0], &empty_f, &empty_c)
                .unwrap();
            let row = project_and_summarize(&cont_vars[0], &w, fixed_draws, ci_level);
            tables.push(StanovaTermTable {
                term: ft.term.label(),
                kind: "trend".to_string(),
                rows: vec![row],
            });
        } else if cont_vars.len() == 1 {
            // Factor x Continuous interaction -> conditional slope at each factor level combo
            // (stanova evaluates conditional slopes directly regardless of diff_intercept)
            let cells = cartesian_factor_cells(&factor_vars);
            let mut rows = Vec::with_capacity(cells.len());
            for (label, fmap) in cells {
                let cell_slope = compiled
                    .trend_row_for_cell(&cont_vars[0], &fmap, &empty_c)
                    .unwrap();
                rows.push(project_and_summarize(
                    &label,
                    &cell_slope,
                    fixed_draws,
                    ci_level,
                ));
            }
            tables.push(StanovaTermTable {
                term: ft.term.label(),
                kind: "trend".to_string(),
                rows,
            });
        } else {
            // Continuous x Continuous (or multi-cont + factor) -> 3-level M-SD/M/M+SD simple slopes for cont_vars[0]
            let focal = &cont_vars[0];
            let mut cond_vars: Vec<String> = factor_vars.iter().map(|(v, _)| v.clone()).collect();
            cond_vars.extend(cont_vars[1..].iter().cloned());
            if let Ok(grid) = build_reference_grid(compiled, &cond_vars, 1.0) {
                let mut rows = Vec::with_capacity(grid.len());
                for (cell_labels, fmap, cmap) in grid {
                    if let Ok(w) = compiled.trend_row_for_cell(focal, &fmap, &cmap) {
                        let lbl = cond_vars
                            .iter()
                            .map(|cv| {
                                let val = cell_labels.get(cv).map(String::as_str).unwrap_or("");
                                if cont_vars[1..].contains(cv) {
                                    format!("{cv}={val}")
                                } else {
                                    val.to_string()
                                }
                            })
                            .collect::<Vec<_>>()
                            .join(":");
                        rows.push(project_and_summarize(&lbl, &w, fixed_draws, ci_level));
                    }
                }
                tables.push(StanovaTermTable {
                    term: ft.term.label(),
                    kind: "trend".to_string(),
                    rows,
                });
            }
        }
    }

    tables
}

fn project_and_summarize(
    label: &str,
    weights: &[f64],
    fixed_draws: &[Vec<Vec<f64>>],
    ci_level: f64,
) -> StanovaRow {
    let chains: Vec<Vec<f64>> = fixed_draws
        .iter()
        .map(|ch| {
            ch.iter()
                .map(|fe| fe.iter().zip(weights).map(|(&a, &b)| a * b).sum::<f64>())
                .collect()
        })
        .collect();
    let s = summarize_chains(label, &chains, ci_level);
    StanovaRow {
        level: label.to_string(),
        mean: s.mean,
        mad_sd: s.mad_sd,
        ci_lower: s.ci_lower,
        ci_upper: s.ci_upper,
        rhat: s.rhat,
        ess_bulk: s.ess_bulk,
        ess_tail: s.ess_tail,
    }
}

fn cartesian_factor_cells(
    factors: &[(String, Vec<String>)],
) -> Vec<(String, BTreeMap<String, usize>)> {
    let mut acc: Vec<(Vec<String>, BTreeMap<String, usize>)> = vec![(Vec::new(), BTreeMap::new())];
    for (var, levels) in factors {
        let mut next = Vec::with_capacity(acc.len() * levels.len());
        // Outer loop on `levels` keeps the FIRST factor varying fastest (R expand.grid order)
        for (idx, lvl) in levels.iter().enumerate() {
            for (labels, fmap) in &acc {
                let mut nl = labels.clone();
                nl.push(lvl.clone());
                let mut nm = fmap.clone();
                nm.insert(var.clone(), idx);
                next.push((nl, nm));
            }
        }
        acc = next;
    }
    acc.into_iter()
        .map(|(labels, fmap)| (labels.join(":"), fmap))
        .collect()
}

impl MixedFit {
    /// Compute Estimated Marginal Means (`emmeans::emmeans`) for the specified focal fixed variables.
    ///
    /// - Continuous variables in `terms` are evaluated at `mean + {-1, 0, +1} * sd_factor * sd`
    ///   (matching JASP's `marginalMeansSd`).
    /// - Non-focal factors are averaged equally; non-focal continuous variables are fixed at their mean.
    /// - When `response_scale == true`, applies `link.inverse_link(eta)` draw-by-draw (exact
    ///   Bayesian response-scale transformation matching `emmeans(..., type = "response")` / `regrid`).
    // @method: mixed-emmeans-emtrends
    pub fn emmeans(
        &self,
        terms: &[String],
        sd_factor: f64,
        response_scale: bool,
        ci_level: f64,
    ) -> Result<EmmeansResult> {
        if terms.is_empty() {
            return Err(BfError::InvalidInput(
                "emmeans requires at least one focal variable".into(),
            ));
        }
        let grid = build_reference_grid(&self.compiled, terms, sd_factor)?;
        let averaged_over = self
            .compiled
            .predictors
            .keys()
            .filter(|k| !terms.contains(k))
            .cloned()
            .collect();

        let total_draws = self.diagnostics.total_draws;
        let mut rows = Vec::with_capacity(grid.len());
        let mut all_draws = Vec::with_capacity(grid.len());

        for (cell_labels, fmap, cmap) in grid {
            let x_row = self.compiled.design_row_for_cell(&fmap, &cmap);
            let mut draws = Vec::with_capacity(total_draws);
            for ch in &self.fixed_draws {
                for fe in ch {
                    let eta: f64 = fe.iter().zip(&x_row).map(|(&a, &b)| a * b).sum();
                    let val = if response_scale {
                        self.compiled.link.inverse_link(eta)
                    } else {
                        eta
                    };
                    draws.push(val);
                }
            }
            let (median, mean, sd, hpd_lower, hpd_upper) = summarize_flat_hpd(&draws, ci_level);
            rows.push(EmmeansRow {
                cell: cell_labels,
                median,
                mean,
                sd,
                hpd_lower,
                hpd_upper,
            });
            all_draws.push(draws);
        }

        Ok(EmmeansResult {
            terms: terms.to_vec(),
            response_scale,
            ci_level,
            averaged_over,
            rows,
            draws: all_draws,
        })
    }

    /// Compute Estimated Conditional Slopes / Trends (`emmeans::emtrends`) of `trend_var`
    /// across levels of `by_vars` (continuous variables in `by_vars` evaluated at `mean +/- sd_factor * sd`).
    pub fn emtrends(
        &self,
        trend_var: &str,
        by_vars: &[String],
        sd_factor: f64,
        ci_level: f64,
    ) -> Result<EmmeansResult> {
        if by_vars.is_empty() {
            return Err(BfError::InvalidInput(
                "emtrends requires at least one conditioning variable".into(),
            ));
        }
        let grid = build_reference_grid(&self.compiled, by_vars, sd_factor)?;
        let averaged_over = self
            .compiled
            .predictors
            .keys()
            .filter(|k| k.as_str() != trend_var && !by_vars.contains(k))
            .cloned()
            .collect();

        let total_draws = self.diagnostics.total_draws;
        let mut rows = Vec::with_capacity(grid.len());
        let mut all_draws = Vec::with_capacity(grid.len());

        for (cell_labels, fmap, cmap) in grid {
            let slope_row = self.compiled.trend_row_for_cell(trend_var, &fmap, &cmap)?;
            let mut draws = Vec::with_capacity(total_draws);
            for ch in &self.fixed_draws {
                for fe in ch {
                    let slope: f64 = fe.iter().zip(&slope_row).map(|(&a, &b)| a * b).sum();
                    draws.push(slope);
                }
            }
            let (median, mean, sd, hpd_lower, hpd_upper) = summarize_flat_hpd(&draws, ci_level);
            rows.push(EmmeansRow {
                cell: cell_labels,
                median,
                mean,
                sd,
                hpd_lower,
                hpd_upper,
            });
            all_draws.push(draws);
        }

        Ok(EmmeansResult {
            terms: by_vars.to_vec(),
            response_scale: false,
            ci_level,
            averaged_over,
            rows,
            draws: all_draws,
        })
    }
}

fn build_reference_grid(
    compiled: &CompiledMixedModel,
    terms: &[String],
    sd_factor: f64,
) -> Result<
    Vec<(
        BTreeMap<String, String>,
        BTreeMap<String, usize>,
        BTreeMap<String, f64>,
    )>,
> {
    let mut acc: Vec<(
        BTreeMap<String, String>,
        BTreeMap<String, usize>,
        BTreeMap<String, f64>,
    )> = vec![(BTreeMap::new(), BTreeMap::new(), BTreeMap::new())];

    for var in terms {
        let meta = compiled.predictors.get(var).ok_or_else(|| {
            BfError::InvalidInput(format!(
                "Variable '{var}' is not a fixed predictor in the model"
            ))
        })?;
        match meta {
            PredictorMeta::Factor { levels, .. } => {
                let mut next = Vec::with_capacity(acc.len() * levels.len());
                // Outer loop on `levels` keeps the FIRST predictor varying fastest (R expand.grid order)
                for (idx, lvl) in levels.iter().enumerate() {
                    for (cl, fm, cm) in &acc {
                        let mut ncl = cl.clone();
                        ncl.insert(var.clone(), lvl.clone());
                        let mut nfm = fm.clone();
                        nfm.insert(var.clone(), idx);
                        next.push((ncl, nfm, cm.clone()));
                    }
                }
                acc = next;
            }
            PredictorMeta::Continuous { mean, sd } => {
                let vals = if sd_factor > 0.0 {
                    vec![mean - sd_factor * sd, *mean, mean + sd_factor * sd]
                } else {
                    vec![*mean]
                };
                let mut next = Vec::with_capacity(acc.len() * vals.len());
                for &v in &vals {
                    for (cl, fm, cm) in &acc {
                        let mut ncl = cl.clone();
                        ncl.insert(var.clone(), format!("{v:.4}"));
                        let mut ncm = cm.clone();
                        ncm.insert(var.clone(), v);
                        next.push((ncl, fm.clone(), ncm));
                    }
                }
                acc = next;
            }
        }
    }
    Ok(acc)
}

fn summarize_flat_hpd(draws: &[f64], ci_level: f64) -> (f64, f64, f64, f64, f64) {
    let n = draws.len() as f64;
    let mean = draws.iter().sum::<f64>() / n;
    let sd = if draws.len() > 1 {
        (draws.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt()
    } else {
        0.0
    };
    let mut sorted = draws.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = quantile_sorted(&sorted, 0.5);
    let (hpd_lo, hpd_hi) = hpd_interval_sorted(&sorted, ci_level);
    (median, mean, sd, hpd_lo, hpd_hi)
}
