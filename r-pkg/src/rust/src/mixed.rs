//! extendr bindings for Bayesian Mixed Models (`BLMM` / `BGLMM` / `emmeans` / `emtrends`).

use extendr_api::prelude::*;
use jaspbayes_core::{
    fit_bglmm, fit_blmm, DataTable, EmmeansResult, Family, FitStats, Link, McmcDiagnostics,
    MixedConfig, MixedFit, ParamDiagnosticSummary, RandomEffectSpec, RanefGroup, StanovaTermTable,
    Term, VarCorrGroup,
};

use crate::helpers::{
    build_data_table, checked_opt_f64, checked_opt_string, checked_u64, checked_usize, r_err,
    robj_to_f64_vec, robj_to_named_f64_vecs, robj_to_named_factors, robj_to_terms, to_r_err,
};

/// Opaque R ExternalPtr wrapper around a fitted `MixedFit`.
pub struct RMixedFit {
    pub(crate) inner: MixedFit,
}

/// Opaque R ExternalPtr wrapper around an `EmmeansResult`.
pub struct REmmeansResult {
    pub(crate) inner: EmmeansResult,
}

fn parse_random_effect(obj: &Robj) -> extendr_api::Result<RandomEffectSpec> {
    if let Some(gvar) = obj.as_str() {
        return Ok(RandomEffectSpec {
            group_var: gvar.to_string(),
            include_intercept: true,
            slope_terms: Vec::new(),
            correlated: true,
        });
    }
    let list = obj.as_list().ok_or_else(|| {
        r_err("Each `random_effects` entry must be a grouping variable string or named list")
    })?;
    let mut group_var: Option<String> = None;
    let mut include_intercept = true;
    let mut correlated = true;
    let mut slope_terms: Vec<Term> = Vec::new();

    for (k, v) in list.iter() {
        match k {
            "group_var" => {
                group_var = Some(
                    v.as_str()
                        .ok_or_else(|| r_err("`group_var` must be a character string"))?
                        .to_string(),
                );
            }
            "include_intercept" => {
                include_intercept = v
                    .as_bool()
                    .ok_or_else(|| r_err("`include_intercept` must be logical"))?;
            }
            "correlated" => {
                correlated = v
                    .as_bool()
                    .ok_or_else(|| r_err("`correlated` must be logical"))?;
            }
            "slope_terms" => {
                slope_terms = robj_to_terms(&v, "slope_terms")?;
            }
            other => {
                return Err(r_err(format!(
                    "Unknown field '{other}' in random_effects specification"
                )));
            }
        }
    }

    let group_var =
        group_var.ok_or_else(|| r_err("`random_effects` list entry missing 'group_var'"))?;
    Ok(RandomEffectSpec {
        group_var,
        include_intercept,
        slope_terms,
        correlated,
    })
}

fn parse_random_effects(obj: &Robj) -> extendr_api::Result<Vec<RandomEffectSpec>> {
    if let Some(strs) = obj.as_str_vector() {
        return Ok(strs
            .into_iter()
            .map(|g| RandomEffectSpec {
                group_var: g.to_string(),
                include_intercept: true,
                slope_terms: Vec::new(),
                correlated: true,
            })
            .collect());
    }
    let list = obj
        .as_list()
        .ok_or_else(|| r_err("`random_effects` must be a character vector or list of specs"))?;
    let mut out = Vec::with_capacity(list.len());
    for (_, item) in list.iter() {
        out.push(parse_random_effect(&item)?);
    }
    Ok(out)
}

fn build_mixed_inputs(
    y: Robj,
    fixed_factors: Robj,
    random_factors: Robj,
    covariates: Robj,
    fixed_terms: Robj,
    random_effects: Robj,
) -> extendr_api::Result<(DataTable, Vec<Term>, Vec<RandomEffectSpec>)> {
    let y_vec = robj_to_f64_vec(&y, "y")?;
    let ff = robj_to_named_factors(&fixed_factors, "fixed_factors")?;
    let rf = robj_to_named_factors(&random_factors, "random_factors")?;
    let cov = robj_to_named_f64_vecs(&covariates, "covariates")?;
    let dt = build_data_table(y_vec, ff, rf, cov)?;
    let fterms = robj_to_terms(&fixed_terms, "fixed_terms")?;
    let re_specs = parse_random_effects(&random_effects)?;
    Ok((dt, fterms, re_specs))
}

fn param_summaries_to_r(params: &[ParamDiagnosticSummary]) -> List {
    let name: Vec<String> = params.iter().map(|s| s.name.clone()).collect();
    let mean: Vec<f64> = params.iter().map(|s| s.mean).collect();
    let sd: Vec<f64> = params.iter().map(|s| s.sd).collect();
    let median: Vec<f64> = params.iter().map(|s| s.median).collect();
    let mad_sd: Vec<f64> = params.iter().map(|s| s.mad_sd).collect();
    let ci_lower: Vec<f64> = params.iter().map(|s| s.ci_lower).collect();
    let ci_upper: Vec<f64> = params.iter().map(|s| s.ci_upper).collect();
    let hpd_lower: Vec<f64> = params.iter().map(|s| s.hpd_lower).collect();
    let hpd_upper: Vec<f64> = params.iter().map(|s| s.hpd_upper).collect();
    let rhat: Vec<f64> = params.iter().map(|s| s.rhat).collect();
    let ess_bulk: Vec<f64> = params.iter().map(|s| s.ess_bulk).collect();
    let ess_tail: Vec<f64> = params.iter().map(|s| s.ess_tail).collect();
    list!(
        name = name,
        mean = mean,
        sd = sd,
        median = median,
        mad_sd = mad_sd,
        ci_lower = ci_lower,
        ci_upper = ci_upper,
        hpd_lower = hpd_lower,
        hpd_upper = hpd_upper,
        rhat = rhat,
        ess_bulk = ess_bulk,
        ess_tail = ess_tail
    )
}

fn single_param_summary_to_r(s: &ParamDiagnosticSummary) -> List {
    list!(
        name = s.name.clone(),
        mean = s.mean,
        sd = s.sd,
        median = s.median,
        mad_sd = s.mad_sd,
        ci_lower = s.ci_lower,
        ci_upper = s.ci_upper,
        hpd_lower = s.hpd_lower,
        hpd_upper = s.hpd_upper,
        rhat = s.rhat,
        ess_bulk = s.ess_bulk,
        ess_tail = s.ess_tail
    )
}

fn stanova_tables_to_r(tables: &[StanovaTermTable]) -> List {
    let mut vals: Vec<Robj> = Vec::with_capacity(tables.len());
    let mut names: Vec<String> = Vec::with_capacity(tables.len());
    for t in tables {
        let level: Vec<String> = t.rows.iter().map(|r| r.level.clone()).collect();
        let mean: Vec<f64> = t.rows.iter().map(|r| r.mean).collect();
        let mad_sd: Vec<f64> = t.rows.iter().map(|r| r.mad_sd).collect();
        let ci_lower: Vec<f64> = t.rows.iter().map(|r| r.ci_lower).collect();
        let ci_upper: Vec<f64> = t.rows.iter().map(|r| r.ci_upper).collect();
        let rhat: Vec<f64> = t.rows.iter().map(|r| r.rhat).collect();
        let ess_bulk: Vec<f64> = t.rows.iter().map(|r| r.ess_bulk).collect();
        let ess_tail: Vec<f64> = t.rows.iter().map(|r| r.ess_tail).collect();
        let rows = list!(
            level = level,
            mean = mean,
            mad_sd = mad_sd,
            ci_lower = ci_lower,
            ci_upper = ci_upper,
            rhat = rhat,
            ess_bulk = ess_bulk,
            ess_tail = ess_tail
        );
        names.push(t.term.clone());
        vals.push(
            list!(
                term = t.term.clone(),
                kind = t.kind.clone(),
                rows = rows
            )
            .into(),
        );
    }
    List::from_names_and_values(names, vals).unwrap_or_else(|_| List::new(0))
}

fn row_major_to_rmatrix(rows: &[Vec<f64>]) -> Robj {
    let nrow = rows.len();
    let ncol = rows.first().map(|r| r.len()).unwrap_or(0);
    if nrow == 0 || ncol == 0 {
        return RMatrix::new_matrix(0, 0, |_, _| 0.0f64).into();
    }
    RMatrix::new_matrix(nrow, ncol, |r, c| rows[r][c]).into()
}

fn var_corr_to_r(vc: &[VarCorrGroup]) -> List {
    let mut vals: Vec<Robj> = Vec::with_capacity(vc.len());
    let mut names: Vec<String> = Vec::with_capacity(vc.len());
    for g in vc {
        names.push(g.group_var.clone());
        vals.push(
            list!(
                group_var = g.group_var.clone(),
                n_groups = g.n_groups as i32,
                correlated = g.correlated,
                term_names = g.term_names.clone(),
                std_devs = g.std_devs.clone(),
                variances = g.variances.clone(),
                correlations = row_major_to_rmatrix(&g.correlations)
            )
            .into(),
        );
    }
    List::from_names_and_values(names, vals).unwrap_or_else(|_| List::new(0))
}

fn ranef_to_r(rf: &[RanefGroup]) -> List {
    let mut vals: Vec<Robj> = Vec::with_capacity(rf.len());
    let mut names: Vec<String> = Vec::with_capacity(rf.len());
    for g in rf {
        names.push(g.group_var.clone());
        vals.push(
            list!(
                group_var = g.group_var.clone(),
                group_levels = g.group_levels.clone(),
                term_names = g.term_names.clone(),
                estimates = row_major_to_rmatrix(&g.estimates)
            )
            .into(),
        );
    }
    List::from_names_and_values(names, vals).unwrap_or_else(|_| List::new(0))
}

fn fit_stats_to_r(fs: &FitStats) -> List {
    list!(
        elpd_waic = fs.elpd_waic,
        p_waic = fs.p_waic,
        waic = fs.waic,
        waic_se = fs.waic_se,
        n_bad_waic = fs.n_bad_waic as i32,
        elpd_loo = fs.elpd_loo,
        p_loo = fs.p_loo,
        looic = fs.looic,
        looic_se = fs.looic_se,
        n_bad_loo = fs.n_bad_loo as i32,
        pareto_k = fs.pareto_k.clone()
    )
}

fn diagnostics_to_r(diag: &McmcDiagnostics) -> List {
    list!(
        n_chains = diag.n_chains as i32,
        n_warmup = diag.n_warmup as i32,
        n_draws_per_chain = diag.n_draws_per_chain as i32,
        total_draws = diag.total_draws as i32,
        divergences = diag.divergences as i32,
        max_treedepth_hits = diag.max_treedepth_hits as i32,
        bfmi_per_chain = diag.bfmi_per_chain.clone(),
        n_low_bfmi_chains = diag.n_low_bfmi_chains as i32,
        max_rhat = diag.max_rhat,
        min_ess_bulk = diag.min_ess_bulk,
        min_ess_tail = diag.min_ess_tail
    )
}

pub(crate) fn emmeans_result_to_r(emm: &EmmeansResult) -> List {
    // Emit one character column per grid coordinate variable (in `emm.terms` order,
    // plus any additional keys present in `r.cell`), followed by summary statistics.
    let mut col_names: Vec<String> = Vec::new();
    let mut col_vals: Vec<Robj> = Vec::new();

    let mut cell_keys: Vec<String> = emm
        .terms
        .iter()
        .filter(|k| emm.rows.iter().any(|r| r.cell.contains_key(*k)))
        .cloned()
        .collect();
    if let Some(first) = emm.rows.first() {
        for k in first.cell.keys() {
            if !cell_keys.contains(k) {
                cell_keys.push(k.clone());
            }
        }
    }
    for k in cell_keys {
        let vals: Vec<String> = emm
            .rows
            .iter()
            .map(|r| r.cell.get(&k).cloned().unwrap_or_default())
            .collect();
        col_names.push(k);
        col_vals.push(Robj::from(vals));
    }

    let median: Vec<f64> = emm.rows.iter().map(|r| r.median).collect();
    let mean: Vec<f64> = emm.rows.iter().map(|r| r.mean).collect();
    let sd: Vec<f64> = emm.rows.iter().map(|r| r.sd).collect();
    let hpd_lower: Vec<f64> = emm.rows.iter().map(|r| r.hpd_lower).collect();
    let hpd_upper: Vec<f64> = emm.rows.iter().map(|r| r.hpd_upper).collect();

    col_names.extend([
        "median".to_string(),
        "mean".to_string(),
        "sd".to_string(),
        "hpd_lower".to_string(),
        "hpd_upper".to_string(),
    ]);
    col_vals.extend([
        Robj::from(median),
        Robj::from(mean),
        Robj::from(sd),
        Robj::from(hpd_lower),
        Robj::from(hpd_upper),
    ]);

    let rows = List::from_names_and_values(col_names, col_vals).unwrap_or_else(|_| List::new(0));
    list!(
        terms = emm.terms.clone(),
        response_scale = emm.response_scale,
        ci_level = emm.ci_level,
        averaged_over = emm.averaged_over.clone(),
        rows = rows,
        draws = row_major_to_rmatrix(&emm.draws)
    )
}

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn r_fit_blmm(
    y: Robj,
    random_effects: Robj,
    fixed_factors: Robj,
    random_factors: Robj,
    covariates: Robj,
    fixed_terms: Robj,
    include_intercept: bool,
    prune_inestimable_slopes: bool,
    chains: f64,
    iter: f64,
    warmup: f64,
    adapt_delta: f64,
    max_treedepth: f64,
    ci_level: f64,
    use_low_rank_mass_matrix: bool,
    seed: f64,
) -> extendr_api::Result<ExternalPtr<RMixedFit>> {
    let (dt, fterms, re_specs) = build_mixed_inputs(
        y,
        fixed_factors,
        random_factors,
        covariates,
        fixed_terms,
        random_effects,
    )?;
    let cfg = MixedConfig {
        family: Family::Gaussian,
        link: Link::Identity,
        trials_col: None,
        include_intercept,
        fixed_terms: fterms,
        random_effects: re_specs,
        prune_inestimable_slopes,
        chains: checked_usize(chains, "chains")?,
        iter: checked_usize(iter, "iter")?,
        warmup: checked_usize(warmup, "warmup")?,
        adapt_delta,
        max_treedepth: checked_u64(max_treedepth, "max_treedepth")?,
        ci_level,
        use_low_rank_mass_matrix,
        seed: checked_u64(seed, "seed")?,
    };
    let fit = fit_blmm(&dt, cfg).map_err(to_r_err)?;
    Ok(ExternalPtr::new(RMixedFit { inner: fit }))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
pub fn r_fit_bglmm(
    y: Robj,
    random_effects: Robj,
    family: &str,
    link: Robj,
    trials_col: Robj,
    fixed_factors: Robj,
    random_factors: Robj,
    covariates: Robj,
    fixed_terms: Robj,
    include_intercept: bool,
    prune_inestimable_slopes: bool,
    chains: f64,
    iter: f64,
    warmup: f64,
    adapt_delta: f64,
    max_treedepth: f64,
    ci_level: f64,
    use_low_rank_mass_matrix: bool,
    seed: f64,
) -> extendr_api::Result<ExternalPtr<RMixedFit>> {
    let fam = Family::from_str_jasp(family).map_err(to_r_err)?;
    let lnk = match checked_opt_string(&link, "link")? {
        Some(s) => Link::from_str_jasp(&s).map_err(to_r_err)?,
        None => fam.default_link(),
    };
    let trials = checked_opt_string(&trials_col, "trials_col")?;
    let (dt, fterms, re_specs) = build_mixed_inputs(
        y,
        fixed_factors,
        random_factors,
        covariates,
        fixed_terms,
        random_effects,
    )?;
    let cfg = MixedConfig {
        family: fam,
        link: lnk,
        trials_col: trials,
        include_intercept,
        fixed_terms: fterms,
        random_effects: re_specs,
        prune_inestimable_slopes,
        chains: checked_usize(chains, "chains")?,
        iter: checked_usize(iter, "iter")?,
        warmup: checked_usize(warmup, "warmup")?,
        adapt_delta,
        max_treedepth: checked_u64(max_treedepth, "max_treedepth")?,
        ci_level,
        use_low_rank_mass_matrix,
        seed: checked_u64(seed, "seed")?,
    };
    let fit = fit_bglmm(&dt, &cfg).map_err(to_r_err)?;
    Ok(ExternalPtr::new(RMixedFit { inner: fit }))
}

#[extendr]
pub fn r_mixed_fit_summary(fit: ExternalPtr<RMixedFit>) -> extendr_api::Result<List> {
    let f = &fit.inner;
    let aux_obj: Robj = match &f.aux_summary {
        Some(s) => single_param_summary_to_r(s).into(),
        None => ().into(),
    };
    let pruned_names: Vec<String> = f.compiled.pruned_slopes.keys().cloned().collect();
    let pruned_vals: Vec<Robj> = f
        .compiled
        .pruned_slopes
        .values()
        .map(|v| Robj::from(v.clone()))
        .collect();
    let pruned_slopes =
        List::from_names_and_values(pruned_names, pruned_vals).unwrap_or_else(|_| List::new(0));

    Ok(list!(
        n_obs = f.compiled.n_obs as i32,
        ci_level = f.ci_level,
        fixed_names = f.fixed_names.clone(),
        fixed_effects = param_summaries_to_r(&f.fixed_effects),
        aux_summary = aux_obj,
        stanova_deviations = stanova_tables_to_r(&f.stanova_deviations),
        stanova_marginal_means = stanova_tables_to_r(&f.stanova_marginal_means),
        var_corr = var_corr_to_r(&f.var_corr),
        ranef = ranef_to_r(&f.ranef),
        fit_stats = fit_stats_to_r(&f.fit_stats),
        diagnostics = diagnostics_to_r(&f.diagnostics),
        pruned_slopes = pruned_slopes
    ))
}

#[extendr]
pub fn r_mixed_fit_fixed_draws(fit: ExternalPtr<RMixedFit>) -> extendr_api::Result<List> {
    let f = &fit.inner;
    let chains: Vec<Robj> = f
        .fixed_draws
        .iter()
        .map(|ch| row_major_to_rmatrix(ch))
        .collect();
    Ok(List::from_values(chains))
}

#[extendr]
pub fn r_mixed_fit_emmeans(
    fit: ExternalPtr<RMixedFit>,
    terms: Vec<String>,
    sd_factor: f64,
    response_scale: bool,
    ci_level: Robj,
) -> extendr_api::Result<ExternalPtr<REmmeansResult>> {
    let level = checked_opt_f64(&ci_level, "ci_level")?.unwrap_or(fit.inner.ci_level);
    let res = fit
        .inner
        .emmeans(&terms, sd_factor, response_scale, level)
        .map_err(to_r_err)?;
    Ok(ExternalPtr::new(REmmeansResult { inner: res }))
}

#[extendr]
pub fn r_mixed_fit_emtrends(
    fit: ExternalPtr<RMixedFit>,
    trend_var: &str,
    by_vars: Vec<String>,
    sd_factor: f64,
    ci_level: Robj,
) -> extendr_api::Result<ExternalPtr<REmmeansResult>> {
    let level = checked_opt_f64(&ci_level, "ci_level")?.unwrap_or(fit.inner.ci_level);
    let res = fit
        .inner
        .emtrends(trend_var, &by_vars, sd_factor, level)
        .map_err(to_r_err)?;
    Ok(ExternalPtr::new(REmmeansResult { inner: res }))
}

#[extendr]
pub fn r_emmeans_to_list(emm: ExternalPtr<REmmeansResult>) -> extendr_api::Result<List> {
    Ok(emmeans_result_to_r(&emm.inner))
}

#[extendr]
pub fn r_emmeans_contrasts(
    emm: ExternalPtr<REmmeansResult>,
    specs: List,
    ci_level: Robj,
) -> extendr_api::Result<List> {
    let mut parsed: Vec<(String, Vec<f64>)> = Vec::with_capacity(specs.len());
    for (k, v) in specs.iter() {
        if k.is_empty() {
            return Err(r_err(
                "`specs` must be a named list mapping contrast names to numeric weight vectors",
            ));
        }
        parsed.push((k.to_string(), robj_to_f64_vec(&v, k)?));
    }
    let level = checked_opt_f64(&ci_level, "ci_level")?.unwrap_or(emm.inner.ci_level);
    let res = emm.inner.contrasts(&parsed, level).map_err(to_r_err)?;

    let name: Vec<String> = res.iter().map(|c| c.name.clone()).collect();
    let median: Vec<f64> = res.iter().map(|c| c.median).collect();
    let mean: Vec<f64> = res.iter().map(|c| c.mean).collect();
    let sd: Vec<f64> = res.iter().map(|c| c.sd).collect();
    let hpd_lower: Vec<f64> = res.iter().map(|c| c.hpd_lower).collect();
    let hpd_upper: Vec<f64> = res.iter().map(|c| c.hpd_upper).collect();

    Ok(list!(
        name = name,
        median = median,
        mean = mean,
        sd = sd,
        hpd_lower = hpd_lower,
        hpd_upper = hpd_upper
    ))
}

extendr_module! {
    mod mixed;
    fn r_fit_blmm;
    fn r_fit_bglmm;
    fn r_mixed_fit_summary;
    fn r_mixed_fit_fixed_draws;
    fn r_mixed_fit_emmeans;
    fn r_mixed_fit_emtrends;
    fn r_emmeans_to_list;
    fn r_emmeans_contrasts;
}
