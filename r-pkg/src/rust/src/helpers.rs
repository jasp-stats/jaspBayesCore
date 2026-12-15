//! Safe R <-> Rust extraction, validation, and columnar conversion helpers for `jaspBayesCore`.

use std::collections::BTreeMap;

use extendr_api::prelude::*;
use jaspbayes_core::{
    Alternative, AnovaResult, BasCoeffSummary, BasModelPrior, BasModelRow, BfError,
    CorrelationResult, DataTable, EffectSizePrior, EffectsRow, FactorKind, IntegrationMethod,
    ModelPrior, OddsRatioSummary, PosteriorCurve, PosteriorResult, TTestResult, Term,
};

pub(crate) fn to_r_err(e: BfError) -> extendr_api::Error {
    extendr_api::Error::Other(e.to_string())
}

pub(crate) fn r_err(msg: impl Into<String>) -> extendr_api::Error {
    extendr_api::Error::Other(msg.into())
}

pub(crate) fn checked_usize(val: f64, name: &str) -> extendr_api::Result<usize> {
    if !val.is_finite() || val < 0.0 || val.fract() != 0.0 || val > (usize::MAX as f64) {
        return Err(r_err(format!(
            "`{name}` must be a non-negative whole number (got {val})"
        )));
    }
    Ok(val as usize)
}

pub(crate) fn checked_opt_usize(obj: &Robj, name: &str) -> extendr_api::Result<Option<usize>> {
    if obj.is_null() {
        return Ok(None);
    }
    if let Some(i) = obj.as_integer() {
        if i < 0 {
            return Err(r_err(format!("`{name}` must be non-negative (got {i})")));
        }
        return Ok(Some(i as usize));
    }
    if let Some(f) = obj.as_real() {
        return Ok(Some(checked_usize(f, name)?));
    }
    Err(r_err(format!("`{name}` must be a scalar integer or NULL")))
}

pub(crate) fn checked_u64(val: f64, name: &str) -> extendr_api::Result<u64> {
    if !val.is_finite() || val < 0.0 || val.fract() != 0.0 || val > (u64::MAX as f64) {
        return Err(r_err(format!(
            "`{name}` must be a non-negative integer (got {val})"
        )));
    }
    Ok(val as u64)
}

pub(crate) fn checked_f64_scalar(val: f64, name: &str) -> extendr_api::Result<f64> {
    if val.is_nan() {
        return Err(r_err(format!("`{name}` must not be NA/NaN")));
    }
    Ok(val)
}

pub(crate) fn checked_opt_f64(obj: &Robj, name: &str) -> extendr_api::Result<Option<f64>> {
    if obj.is_null() {
        return Ok(None);
    }
    if let Some(f) = obj.as_real() {
        if f.is_nan() {
            return Err(r_err(format!("`{name}` must not be NA/NaN")));
        }
        return Ok(Some(f));
    }
    if let Some(i) = obj.as_integer() {
        return Ok(Some(i as f64));
    }
    Err(r_err(format!("`{name}` must be a scalar numeric or NULL")))
}

pub(crate) fn checked_opt_string(obj: &Robj, name: &str) -> extendr_api::Result<Option<String>> {
    if obj.is_null() {
        return Ok(None);
    }
    if let Some(s) = obj.as_str() {
        return Ok(Some(s.to_string()));
    }
    Err(r_err(format!("`{name}` must be a scalar character or NULL")))
}

/// Borrow a contiguous `&[f64]` directly from an R `REALSXP` (zero-copy) and reject NA/NaN/Inf.
pub(crate) fn robj_as_f64_slice<'a>(obj: &'a Robj, name: &str) -> extendr_api::Result<&'a [f64]> {
    let slice = obj
        .as_real_slice()
        .ok_or_else(|| r_err(format!("`{name}` must be a numeric (double) vector")))?;
    if slice.iter().any(|v| !v.is_finite()) {
        return Err(r_err(format!(
            "`{name}` contains NA, NaN, or infinite values"
        )));
    }
    Ok(slice)
}

/// Extract an owned `Vec<f64>` from a double or integer R vector, rejecting NA/NaN/Inf.
pub(crate) fn robj_to_f64_vec(obj: &Robj, name: &str) -> extendr_api::Result<Vec<f64>> {
    if let Some(slice) = obj.as_real_slice() {
        if slice.iter().any(|v| !v.is_finite()) {
            return Err(r_err(format!(
                "`{name}` contains NA, NaN, or infinite values"
            )));
        }
        return Ok(slice.to_vec());
    }
    if let Some(slice) = obj.as_integer_slice() {
        let mut out = Vec::with_capacity(slice.len());
        for &v in slice {
            if v == i32::MIN {
                return Err(r_err(format!("`{name}` contains NA values")));
            }
            out.push(v as f64);
        }
        return Ok(out);
    }
    Err(r_err(format!("`{name}` must be a numeric vector")))
}

pub(crate) fn robj_to_usize_vec(obj: &Robj, name: &str) -> extendr_api::Result<Vec<usize>> {
    if let Some(slice) = obj.as_integer_slice() {
        let mut out = Vec::with_capacity(slice.len());
        for &v in slice {
            if v == i32::MIN || v < 0 {
                return Err(r_err(format!(
                    "`{name}` must contain non-negative non-NA integers"
                )));
            }
            out.push(v as usize);
        }
        return Ok(out);
    }
    if let Some(slice) = obj.as_real_slice() {
        let mut out = Vec::with_capacity(slice.len());
        for &v in slice {
            out.push(checked_usize(v, name)?);
        }
        return Ok(out);
    }
    Err(r_err(format!("`{name}` must be an integer/numeric vector")))
}

pub(crate) fn robj_to_u32_vec(obj: &Robj, name: &str) -> extendr_api::Result<Vec<u32>> {
    if let Some(slice) = obj.as_integer_slice() {
        let mut out = Vec::with_capacity(slice.len());
        for &v in slice {
            if v == i32::MIN || v < 0 {
                return Err(r_err(format!(
                    "`{name}` must contain non-negative non-NA integers"
                )));
            }
            out.push(v as u32);
        }
        return Ok(out);
    }
    if let Some(slice) = obj.as_real_slice() {
        let mut out = Vec::with_capacity(slice.len());
        for &v in slice {
            let u = checked_usize(v, name)?;
            let u32_val = u32::try_from(u)
                .map_err(|_| r_err(format!("`{name}` value {u} exceeds u32::MAX")))?;
            out.push(u32_val);
        }
        return Ok(out);
    }
    Err(r_err(format!("`{name}` must be an integer vector")))
}

pub(crate) fn robj_to_bool_vec(obj: &Robj, name: &str) -> extendr_api::Result<Vec<bool>> {
    let logs = obj
        .as_logical_vector()
        .ok_or_else(|| r_err(format!("`{name}` must be a logical vector")))?;
    let mut out = Vec::with_capacity(logs.len());
    for l in logs.iter() {
        if l.is_na() {
            return Err(r_err(format!("`{name}` contains NA values")));
        }
        out.push(l.is_true());
    }
    Ok(out)
}

pub(crate) fn robj_to_string_vec(obj: &Robj, name: &str) -> extendr_api::Result<Vec<String>> {
    let strs = obj
        .as_str_vector()
        .ok_or_else(|| r_err(format!("`{name}` must be a character vector")))?;
    // Also reject R NA_character_ via Strings API
    if let Ok(sv) = Strings::try_from(obj.clone()) {
        if sv.iter().any(|s| s.is_na()) {
            return Err(r_err(format!("`{name}` contains NA values")));
        }
    }
    Ok(strs.into_iter().map(|s| s.to_string()).collect())
}

pub(crate) fn robj_to_named_factors(
    obj: &Robj,
    name: &str,
) -> extendr_api::Result<BTreeMap<String, Vec<String>>> {
    let mut map = BTreeMap::new();
    if obj.is_null() {
        return Ok(map);
    }
    let list = obj
        .as_list()
        .ok_or_else(|| r_err(format!("`{name}` must be a named list or NULL")))?;
    if list.is_empty() {
        return Ok(map);
    }
    for (k, v) in list.iter() {
        if k.is_empty() {
            return Err(r_err(format!("All elements of `{name}` must be named")));
        }
        map.insert(k.to_string(), robj_to_string_vec(&v, &format!("{name}${k}"))?);
    }
    Ok(map)
}

pub(crate) fn robj_to_named_f64_vecs(
    obj: &Robj,
    name: &str,
) -> extendr_api::Result<BTreeMap<String, Vec<f64>>> {
    let mut map = BTreeMap::new();
    if obj.is_null() {
        return Ok(map);
    }
    let list = obj
        .as_list()
        .ok_or_else(|| r_err(format!("`{name}` must be a named list or NULL")))?;
    if list.is_empty() {
        return Ok(map);
    }
    for (k, v) in list.iter() {
        if k.is_empty() {
            return Err(r_err(format!("All elements of `{name}` must be named")));
        }
        map.insert(k.to_string(), robj_to_f64_vec(&v, &format!("{name}${k}"))?);
    }
    Ok(map)
}

pub(crate) fn robj_to_named_f64_map(
    obj: &Robj,
    name: &str,
) -> extendr_api::Result<BTreeMap<String, f64>> {
    let mut map = BTreeMap::new();
    if obj.is_null() {
        return Ok(map);
    }
    if let Some(list) = obj.as_list() {
        for (k, v) in list.iter() {
            if k.is_empty() {
                return Err(r_err(format!("All elements of `{name}` must be named")));
            }
            let val = v
                .as_real()
                .or_else(|| v.as_integer().map(|i| i as f64))
                .ok_or_else(|| r_err(format!("`{name}${k}` must be numeric")))?;
            if !val.is_finite() {
                return Err(r_err(format!("`{name}${k}` must be finite")));
            }
            map.insert(k.to_string(), val);
        }
        return Ok(map);
    }
    if let Some(vals) = obj.as_real_slice() {
        let names = obj
            .names()
            .ok_or_else(|| r_err(format!("`{name}` must be a named numeric vector or list")))?;
        for (k, &v) in names.zip(vals.iter()) {
            if k.is_empty() {
                return Err(r_err(format!("All elements of `{name}` must be named")));
            }
            if !v.is_finite() {
                return Err(r_err(format!("`{name}[{k}]` must be finite")));
            }
            map.insert(k.to_string(), v);
        }
        return Ok(map);
    }
    Err(r_err(format!(
        "`{name}` must be a named numeric vector, named list, or NULL"
    )))
}

pub(crate) fn robj_to_terms(obj: &Robj, name: &str) -> extendr_api::Result<Vec<Term>> {
    if obj.is_null() {
        return Ok(Vec::new());
    }
    if let Some(strs) = obj.as_str_vector() {
        let mut out = Vec::with_capacity(strs.len());
        for s in strs {
            let parts: Vec<String> = s
                .split([':', '*'])
                .map(|p| p.trim().to_string())
                .filter(|p| !p.is_empty())
                .collect();
            if parts.is_empty() {
                return Err(r_err(format!("`{name}` contains an empty term")));
            }
            out.push(Term::new(parts));
        }
        return Ok(out);
    }
    if let Some(list) = obj.as_list() {
        let mut out = Vec::with_capacity(list.len());
        for (_, item) in list.iter() {
            let parts = robj_to_string_vec(&item, name)?;
            if parts.is_empty() {
                return Err(r_err(format!("`{name}` contains an empty term")));
            }
            if parts.len() == 1 && (parts[0].contains(':') || parts[0].contains('*')) {
                let split: Vec<String> = parts[0]
                    .split([':', '*'])
                    .map(|p| p.trim().to_string())
                    .filter(|p| !p.is_empty())
                    .collect();
                out.push(Term::new(split));
            } else {
                out.push(Term::new(parts));
            }
        }
        return Ok(out);
    }
    Err(r_err(format!(
        "`{name}` must be a character vector or list of character vectors"
    )))
}

pub(crate) fn parse_alternative(alt: &str) -> extendr_api::Result<Alternative> {
    match alt {
        "two-sided" | "two_sided" | "twoSided" | "two.sided" => Ok(Alternative::TwoSided),
        "greater" | "right" => Ok(Alternative::Greater),
        "less" | "left" => Ok(Alternative::Less),
        other => Err(r_err(format!(
            "Invalid alternative '{other}'. Expected 'two-sided', 'greater', or 'less'."
        ))),
    }
}

pub(crate) fn parse_method(method: &str) -> extendr_api::Result<IntegrationMethod> {
    match method {
        "auto" => Ok(IntegrationMethod::Auto),
        "laplace" => Ok(IntegrationMethod::Laplace),
        other => Err(r_err(format!(
            "Invalid method '{other}'. Expected 'auto' or 'laplace'."
        ))),
    }
}

pub(crate) fn parse_model_prior(
    model_prior: &str,
    prior_alpha: f64,
    prior_beta: f64,
    prior_p: f64,
) -> extendr_api::Result<ModelPrior> {
    match model_prior {
        "uniform" => Ok(ModelPrior::Uniform),
        "beta-binomial" | "beta_binomial" | "betaBinomial" => Ok(ModelPrior::BetaBinomial {
            alpha: prior_alpha,
            beta: prior_beta,
        }),
        "bernoulli" => Ok(ModelPrior::Bernoulli { p: prior_p }),
        other => Err(r_err(format!(
            "Invalid model_prior '{other}'. Expected 'uniform', 'beta-binomial', or 'bernoulli'."
        ))),
    }
}

pub(crate) fn parse_bas_model_prior(
    model_prior: &str,
    alpha: f64,
    beta: f64,
    prob: f64,
    u: f64,
    lambda: f64,
) -> extendr_api::Result<BasModelPrior> {
    match model_prior {
        "uniform" => Ok(BasModelPrior::Uniform),
        "beta-binomial" | "beta_binomial" | "betaBinomial" => {
            Ok(BasModelPrior::BetaBinomial { alpha, beta })
        }
        "bernoulli" => Ok(BasModelPrior::Bernoulli { prob }),
        "castillo" => Ok(BasModelPrior::Castillo { u }),
        "wilson" => Ok(BasModelPrior::Wilson { lambda }),
        other => Err(r_err(format!(
            "Invalid BAS model_prior '{other}'. Expected 'uniform', 'beta-binomial', 'bernoulli', 'castillo', or 'wilson'."
        ))),
    }
}

pub(crate) fn parse_effect_size_prior(
    prior_type: &str,
    location: f64,
    scale: f64,
    df: f64,
) -> extendr_api::Result<EffectSizePrior> {
    match prior_type {
        "default" | "default_cauchy" | "defaultCauchy" => {
            Ok(EffectSizePrior::DefaultCauchy { rscale: scale })
        }
        "cauchy" => Ok(EffectSizePrior::InformedCauchy { location, scale }),
        "t" => Ok(EffectSizePrior::InformedT {
            location,
            scale,
            df,
        }),
        "normal" => Ok(EffectSizePrior::InformedNormal {
            mean: location,
            sd: scale,
        }),
        other => Err(r_err(format!(
            "Invalid prior_type '{other}'. Expected 'default', 'cauchy', 't', or 'normal'."
        ))),
    }
}

pub(crate) fn build_data_table(
    y: Vec<f64>,
    fixed_factors: BTreeMap<String, Vec<String>>,
    random_factors: BTreeMap<String, Vec<String>>,
    covariates: BTreeMap<String, Vec<f64>>,
) -> extendr_api::Result<DataTable> {
    let mut dt = DataTable::new(y).map_err(to_r_err)?;
    for (name, vals) in fixed_factors {
        dt.add_factor(name, &vals, FactorKind::Fixed)
            .map_err(to_r_err)?;
    }
    for (name, vals) in random_factors {
        dt.add_factor(name, &vals, FactorKind::Random)
            .map_err(to_r_err)?;
    }
    for (name, vals) in covariates {
        dt.add_continuous(name, vals).map_err(to_r_err)?;
    }
    Ok(dt)
}

pub(crate) fn ttest_result_to_r(r: &TTestResult) -> List {
    list!(
        log_bf10 = r.log_bf10,
        bf10 = r.bf10,
        bf01 = r.bf01,
        rel_error = r.rel_error,
        t_stat = r.t_stat,
        df = r.df,
        n_eff = r.n_eff
    )
}

pub(crate) fn posterior_curve_to_r(c: &PosteriorCurve) -> List {
    list!(
        median = c.median,
        ci_lower = c.ci_lower,
        ci_upper = c.ci_upper,
        ci_level = c.ci_level,
        prior_at_zero = c.prior_at_zero,
        posterior_at_zero = c.posterior_at_zero,
        x = c.x.clone(),
        prior_density = c.prior_density.clone(),
        posterior_density = c.posterior_density.clone()
    )
}

pub(crate) fn corr_result_to_r(r: &CorrelationResult) -> List {
    list!(
        stat = r.stat,
        n = r.n as i32,
        kappa = r.kappa,
        log_bf10 = r.log_bf10,
        bf10 = r.bf10,
        bf01 = r.bf01,
        post_median = r.post_median,
        ci_lower = r.ci_lower,
        ci_upper = r.ci_upper,
        ci_level = r.ci_level
    )
}

pub(crate) fn odds_summary_to_r(s: &OddsRatioSummary) -> List {
    list!(
        mean = s.mean,
        median = s.median,
        sd = s.sd,
        ci_lower = s.ci_lower,
        ci_upper = s.ci_upper,
        ci_level = s.ci_level
    )
}

pub(crate) fn effects_to_r_columns(effs: &[EffectsRow]) -> List {
    let effect: Vec<String> = effs.iter().map(|e| e.effect.clone()).collect();
    let p_incl: Vec<f64> = effs.iter().map(|e| e.p_incl).collect();
    let p_excl: Vec<f64> = effs.iter().map(|e| e.p_excl).collect();
    let p_incl_data: Vec<f64> = effs.iter().map(|e| e.p_incl_data).collect();
    let p_excl_data: Vec<f64> = effs.iter().map(|e| e.p_excl_data).collect();
    let bf_incl: Vec<f64> = effs.iter().map(|e| e.bf_incl).collect();
    list!(
        effect = effect,
        p_incl = p_incl,
        p_excl = p_excl,
        p_incl_data = p_incl_data,
        p_excl_data = p_excl_data,
        bf_incl = bf_incl
    )
}

pub(crate) fn anova_result_to_r(res: &AnovaResult) -> List {
    let label: Vec<String> = res.models.iter().map(|m| m.label.clone()).collect();
    let prior_prob: Vec<f64> = res.models.iter().map(|m| m.prior_prob).collect();
    let post_prob: Vec<f64> = res.models.iter().map(|m| m.post_prob).collect();
    let bf_m: Vec<f64> = res.models.iter().map(|m| m.bf_m).collect();
    let log_bf10: Vec<f64> = res.models.iter().map(|m| m.log_bf10).collect();
    let bf10: Vec<f64> = res.models.iter().map(|m| m.bf10).collect();
    let rel_error: Vec<f64> = res.models.iter().map(|m| m.rel_error).collect();
    let models = list!(
        label = label,
        prior_prob = prior_prob,
        post_prob = post_prob,
        bf_m = bf_m,
        log_bf10 = log_bf10,
        bf10 = bf10,
        rel_error = rel_error
    );
    list!(
        models = models,
        effects_all_models = effects_to_r_columns(&res.effects_all_models),
        effects_matched_models = effects_to_r_columns(&res.effects_matched_models)
    )
}

pub(crate) fn posterior_result_to_r(post: &PosteriorResult) -> List {
    let name: Vec<String> = post.summaries.iter().map(|s| s.name.clone()).collect();
    let mean: Vec<f64> = post.summaries.iter().map(|s| s.mean).collect();
    let sd: Vec<f64> = post.summaries.iter().map(|s| s.sd).collect();
    let median: Vec<f64> = post.summaries.iter().map(|s| s.median).collect();
    let ci_lower: Vec<f64> = post.summaries.iter().map(|s| s.ci_lower).collect();
    let ci_upper: Vec<f64> = post.summaries.iter().map(|s| s.ci_upper).collect();
    let summaries = list!(
        name = name,
        mean = mean,
        sd = sd,
        median = median,
        ci_lower = ci_lower,
        ci_upper = ci_upper
    );
    list!(
        summaries = summaries,
        r_squared_mean = post.r_squared_mean,
        r_squared_ci_lower = post.r_squared_ci_lower,
        r_squared_ci_upper = post.r_squared_ci_upper,
        n_samples = post.n_samples as i32
    )
}

pub(crate) fn bas_models_to_r(models: &[BasModelRow]) -> List {
    let label: Vec<String> = models.iter().map(|m| m.label.clone()).collect();
    let prior_prob: Vec<f64> = models.iter().map(|m| m.prior_prob).collect();
    let post_prob: Vec<f64> = models.iter().map(|m| m.post_prob).collect();
    let log_marg: Vec<f64> = models.iter().map(|m| m.log_marg).collect();
    let bf10: Vec<f64> = models.iter().map(|m| m.bf10).collect();
    let bf_m: Vec<f64> = models.iter().map(|m| m.bf_m).collect();
    let fit_stat: Vec<f64> = models.iter().map(|m| m.fit_stat).collect();
    let shrinkage: Vec<f64> = models.iter().map(|m| m.shrinkage).collect();
    let predictors: Vec<Robj> = models
        .iter()
        .map(|m| {
            // Convert 0-based Rust predictor indices to 1-based R integer indices.
            let idxs: Vec<i32> = m.predictors.iter().map(|&i| (i + 1) as i32).collect();
            Robj::from(idxs)
        })
        .collect();
    list!(
        label = label,
        prior_prob = prior_prob,
        post_prob = post_prob,
        log_marg = log_marg,
        bf10 = bf10,
        bf_m = bf_m,
        fit_stat = fit_stat,
        shrinkage = shrinkage,
        predictors = List::from_values(predictors)
    )
}

pub(crate) fn bas_coeffs_to_r(coeffs: &[BasCoeffSummary]) -> List {
    let name: Vec<String> = coeffs.iter().map(|c| c.name.clone()).collect();
    let p_incl: Vec<f64> = coeffs.iter().map(|c| c.p_incl).collect();
    let p_incl_given_data: Vec<f64> = coeffs.iter().map(|c| c.p_incl_given_data).collect();
    let bf_incl: Vec<f64> = coeffs.iter().map(|c| c.bf_incl).collect();
    let post_mean: Vec<f64> = coeffs.iter().map(|c| c.post_mean).collect();
    let post_sd: Vec<f64> = coeffs.iter().map(|c| c.post_sd).collect();
    let ci_lower: Vec<f64> = coeffs.iter().map(|c| c.ci_lower).collect();
    let ci_upper: Vec<f64> = coeffs.iter().map(|c| c.ci_upper).collect();
    list!(
        name = name,
        p_incl = p_incl,
        p_incl_given_data = p_incl_given_data,
        bf_incl = bf_incl,
        post_mean = post_mean,
        post_sd = post_sd,
        ci_lower = ci_lower,
        ci_upper = ci_upper
    )
}
