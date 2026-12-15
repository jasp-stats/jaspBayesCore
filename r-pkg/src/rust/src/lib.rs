//! extendr R bindings for `jaspbayes-core` (`jaspBayesCore` R package).

#![allow(non_snake_case)]

use std::collections::BTreeMap;

use extendr_api::prelude::*;
use jaspbayes_core::design::contrasts::TermKind;
use jaspbayes_core::design::sufficient::MaximalDesign;
use jaspbayes_core::lm::integrand::SubModelEvaluator;
use jaspbayes_core::*;

mod helpers;
mod mixed;

use helpers::{
    anova_result_to_r, bas_coeffs_to_r, bas_models_to_r, build_data_table, checked_f64_scalar,
    checked_opt_usize, checked_u64, checked_usize, corr_result_to_r, odds_summary_to_r,
    parse_alternative, parse_bas_model_prior, parse_effect_size_prior, parse_method,
    parse_model_prior, posterior_curve_to_r, posterior_result_to_r, r_err, robj_as_f64_slice,
    robj_to_bool_vec, robj_to_f64_vec, robj_to_named_f64_map, robj_to_named_f64_vecs,
    robj_to_named_factors, robj_to_string_vec, robj_to_terms, robj_to_u32_vec, robj_to_usize_vec,
    to_r_err, ttest_result_to_r,
};

// ---------------------------------------------------------------------------
// 1. Bayesian T-Tests & Equivalence T-Tests
// ---------------------------------------------------------------------------

#[extendr]
fn r_ttest_bf_from_stat(
    t: f64,
    n1: f64,
    n2: Robj,
    rscale: f64,
    alternative: &str,
) -> extendr_api::Result<List> {
    let t = checked_f64_scalar(t, "t")?;
    let n1 = checked_usize(n1, "n1")?;
    let n2 = checked_opt_usize(&n2, "n2")?;
    let alt = parse_alternative(alternative)?;
    let res = ttest_bf_from_stat(t, n1, n2, rscale, alt).map_err(to_r_err)?;
    Ok(ttest_result_to_r(&res))
}

#[extendr]
fn r_ttest_bf(
    x: Robj,
    y: Robj,
    paired: bool,
    mu0: f64,
    rscale: f64,
    alternative: &str,
) -> extendr_api::Result<List> {
    let x_vec = robj_to_f64_vec(&x, "x")?;
    let y_opt = if y.is_null() {
        None
    } else {
        Some(robj_to_f64_vec(&y, "y")?)
    };
    let alt = parse_alternative(alternative)?;
    let prior = EffectSizePrior::DefaultCauchy { rscale };
    let res = match y_opt {
        None => one_sample_ttest_bf(&x_vec, mu0, prior, alt),
        Some(ref yv) if paired => paired_ttest_bf(&x_vec, yv, prior, alt),
        Some(ref yv) => independent_ttest_bf(&x_vec, yv, prior, alt),
    }
    .map_err(to_r_err)?;
    Ok(ttest_result_to_r(&res))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_informed_ttest_bf(
    t: f64,
    n1: f64,
    n2: Robj,
    prior_type: &str,
    location: f64,
    scale: f64,
    df: f64,
    alternative: &str,
) -> extendr_api::Result<List> {
    let t = checked_f64_scalar(t, "t")?;
    let n1 = checked_usize(n1, "n1")?;
    let n2 = checked_opt_usize(&n2, "n2")?;
    let alt = parse_alternative(alternative)?;
    let prior = parse_effect_size_prior(prior_type, location, scale, df)?;
    let res = informed_ttest_bf_from_stat(t, n1, n2, prior, alt).map_err(to_r_err)?;
    Ok(ttest_result_to_r(&res))
}

#[extendr]
fn r_ttest_posterior_summary(
    t: f64,
    n1: f64,
    n2: Robj,
    rscale: f64,
    alternative: &str,
    ci_level: f64,
    n_points: f64,
) -> extendr_api::Result<List> {
    let t = checked_f64_scalar(t, "t")?;
    let n1 = checked_usize(n1, "n1")?;
    let n2 = checked_opt_usize(&n2, "n2")?;
    let n_points = checked_usize(n_points, "n_points")?;
    let alt = parse_alternative(alternative)?;
    let prior = EffectSizePrior::DefaultCauchy { rscale };
    let res =
        ttest_posterior_curve(t, n1, n2, prior, alt, ci_level, n_points).map_err(to_r_err)?;
    Ok(posterior_curve_to_r(&res))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_informed_posterior_summary(
    t: f64,
    n1: f64,
    n2: Robj,
    prior_type: &str,
    location: f64,
    scale: f64,
    df: f64,
    alternative: &str,
    ci_level: f64,
    n_points: f64,
) -> extendr_api::Result<List> {
    let t = checked_f64_scalar(t, "t")?;
    let n1 = checked_usize(n1, "n1")?;
    let n2 = checked_opt_usize(&n2, "n2")?;
    let n_points = checked_usize(n_points, "n_points")?;
    let alt = parse_alternative(alternative)?;
    let prior = parse_effect_size_prior(prior_type, location, scale, df)?;
    let res =
        informed_posterior_curve(t, n1, n2, prior, alt, ci_level, n_points).map_err(to_r_err)?;
    Ok(posterior_curve_to_r(&res))
}

#[extendr]
fn r_robustness_curve(
    t: f64,
    n1: f64,
    n2: Robj,
    r_values: Robj,
    alternative: &str,
) -> extendr_api::Result<List> {
    let t = checked_f64_scalar(t, "t")?;
    let n1 = checked_usize(n1, "n1")?;
    let n2 = checked_opt_usize(&n2, "n2")?;
    let alt = parse_alternative(alternative)?;
    let grid: Vec<f64> = if r_values.is_null() {
        let n_grid = 50usize;
        let mut vals = Vec::with_capacity(n_grid + 3);
        for i in 0..n_grid {
            vals.push(0.05 + (1.5 - 0.05) * (i as f64) / ((n_grid - 1) as f64));
        }
        vals.push(std::f64::consts::FRAC_1_SQRT_2);
        vals.push(1.0);
        vals.push(std::f64::consts::SQRT_2);
        vals.sort_by(|a, b| a.total_cmp(b));
        vals.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        vals
    } else {
        let v = robj_to_f64_vec(&r_values, "r_values")?;
        if v.is_empty() {
            return Err(r_err("`r_values` must not be empty"));
        }
        v
    };
    let rows = robustness_curve(t, n1, n2, &grid, alt).map_err(to_r_err)?;
    let rscales: Vec<f64> = rows.iter().map(|&(r, _)| r).collect();
    let log_bf10: Vec<f64> = rows.iter().map(|&(_, lbf)| lbf).collect();
    let bf10: Vec<f64> = log_bf10.iter().map(|&lbf| lbf.exp()).collect();
    Ok(list!(rscales = rscales, log_bf10 = log_bf10, bf10 = bf10))
}

#[extendr]
fn r_sequential_one_sample(
    x: Robj,
    mu0: f64,
    rscale: f64,
    alternative: &str,
) -> extendr_api::Result<List> {
    let x_vec = robj_to_f64_vec(&x, "x")?;
    let alt = parse_alternative(alternative)?;
    let prior = EffectSizePrior::DefaultCauchy { rscale };
    let rows = sequential_one_sample(&x_vec, mu0, prior, alt).map_err(to_r_err)?;
    let n_vals: Vec<i32> = rows.iter().map(|&(k, _)| k as i32).collect();
    let log_bf10: Vec<f64> = rows.iter().map(|&(_, lbf)| lbf).collect();
    let bf10: Vec<f64> = log_bf10.iter().map(|&lbf| lbf.exp()).collect();
    Ok(list!(n = n_vals, log_bf10 = log_bf10, bf10 = bf10))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_equivalence_ttest_bf(
    t: f64,
    n1: f64,
    n2: Robj,
    lower: f64,
    upper: f64,
    prior_type: &str,
    location: f64,
    scale: f64,
    df: f64,
    alternative: &str,
) -> extendr_api::Result<List> {
    let t = checked_f64_scalar(t, "t")?;
    let n1 = checked_usize(n1, "n1")?;
    let n2 = checked_opt_usize(&n2, "n2")?;
    let alt = parse_alternative(alternative)?;
    let prior = parse_effect_size_prior(prior_type, location, scale, df)?;
    let res = equivalence_ttest_bf_from_stat(t, n1, n2, lower, upper, prior, alt)
        .map_err(to_r_err)?;
    Ok(list!(
        prior_prob_in = res.prior_prob_in,
        prior_prob_out = res.prior_prob_out,
        post_prob_in = res.post_prob_in,
        post_prob_out = res.post_prob_out,
        bf_in_all = res.bf_in_all,
        bf_out_all = res.bf_out_all,
        bf_in_out = res.bf_in_out,
        log_bf_in_out = res.log_bf_in_out,
        log_bf10 = res.log_bf10,
        t_stat = res.t_stat,
        df = res.df,
        n_eff = res.n_eff
    ))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_wilcoxon_bf(
    x: Robj,
    y: Robj,
    paired: bool,
    rscale: f64,
    alternative: &str,
    n_samples: f64,
    n_chains: f64,
    seed: f64,
) -> extendr_api::Result<List> {
    let x_vec = robj_to_f64_vec(&x, "x")?;
    let y_opt = if y.is_null() {
        None
    } else {
        Some(robj_to_f64_vec(&y, "y")?)
    };
    let alt = parse_alternative(alternative)?;
    let n_samples = checked_usize(n_samples, "n_samples")?;
    let n_chains = checked_usize(n_chains, "n_chains")?;
    let seed = checked_u64(seed, "seed")?;
    let res = match y_opt {
        None => wilcoxon_signed_rank_bf(&x_vec, rscale, alt, n_samples, n_chains, seed),
        Some(ref yv) if paired => {
            if x_vec.len() != yv.len() {
                return Err(r_err("Paired Wilcoxon requires `x` and `y` of equal length"));
            }
            let diffs: Vec<f64> = x_vec.iter().zip(yv.iter()).map(|(&a, &b)| a - b).collect();
            wilcoxon_signed_rank_bf(&diffs, rscale, alt, n_samples, n_chains, seed)
        }
        Some(ref yv) => mann_whitney_bf(&x_vec, yv, rscale, alt, n_samples, n_chains, seed),
    }
    .map_err(to_r_err)?;
    Ok(list!(
        log_bf10 = res.log_bf10,
        bf10 = res.bf10,
        bf01 = res.bf01,
        w_stat = res.w_stat,
        r_hat = res.r_hat,
        median = res.median,
        ci_lower = res.ci_lower,
        ci_upper = res.ci_upper
    ))
}

// ---------------------------------------------------------------------------
// 2. Bayesian Frequencies
// ---------------------------------------------------------------------------

#[extendr]
fn r_binomial_bf(
    successes: f64,
    trials: f64,
    theta0: f64,
    prior_a: f64,
    prior_b: f64,
    alternative: &str,
    ci_level: f64,
) -> extendr_api::Result<List> {
    let successes = checked_usize(successes, "successes")?;
    let trials = checked_usize(trials, "trials")?;
    let alt = parse_alternative(alternative)?;
    let res = binomial_bf(successes, trials, theta0, prior_a, prior_b, alt, ci_level)
        .map_err(to_r_err)?;
    Ok(list!(
        successes = res.successes as i32,
        trials = res.trials as i32,
        proportion = res.proportion,
        test_value = res.test_value,
        log_bf10 = res.log_bf10,
        bf10 = res.bf10,
        bf01 = res.bf01,
        post_alpha = res.post_alpha,
        post_beta = res.post_beta,
        post_mean = res.post_mean,
        post_median = res.post_median,
        ci_lower = res.ci_lower,
        ci_upper = res.ci_upper,
        ci_level = res.ci_level
    ))
}

#[extendr]
fn r_multinomial_bf(
    counts: Robj,
    alphas: Robj,
    thetas: Robj,
    ci_level: f64,
) -> extendr_api::Result<List> {
    let counts = robj_to_usize_vec(&counts, "counts")?;
    let k = counts.len();
    let a = if alphas.is_null() {
        vec![1.0; k]
    } else {
        robj_to_f64_vec(&alphas, "alphas")?
    };
    let t = if thetas.is_null() {
        vec![1.0 / (k.max(1) as f64); k]
    } else {
        robj_to_f64_vec(&thetas, "thetas")?
    };
    let res = multinomial_bf(&counts, &a, &t, ci_level).map_err(to_r_err)?;
    let observed: Vec<i32> = res.categories.iter().map(|c| c.observed as i32).collect();
    let expected_prop: Vec<f64> = res.categories.iter().map(|c| c.expected_prop).collect();
    let post_mean_prop: Vec<f64> = res.categories.iter().map(|c| c.post_mean_prop).collect();
    let ci_lower_prop: Vec<f64> = res.categories.iter().map(|c| c.ci_lower_prop).collect();
    let ci_upper_prop: Vec<f64> = res.categories.iter().map(|c| c.ci_upper_prop).collect();
    let categories = list!(
        observed = observed,
        expected_prop = expected_prop,
        post_mean_prop = post_mean_prop,
        ci_lower_prop = ci_lower_prop,
        ci_upper_prop = ci_upper_prop
    );
    Ok(list!(
        total_count = res.total_count as i32,
        log_bf10 = res.log_bf10,
        bf10 = res.bf10,
        bf01 = res.bf01,
        ci_level = res.ci_level,
        categories = categories
    ))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_contingency_table_bf(
    counts: Robj,
    rows: f64,
    cols: f64,
    sampling: &str,
    prior_concentration: f64,
    posterior_samples: f64,
    ci_level: f64,
    seed: f64,
) -> extendr_api::Result<List> {
    let counts = robj_to_usize_vec(&counts, "counts")?;
    let rows = checked_usize(rows, "rows")?;
    let cols = checked_usize(cols, "cols")?;
    let posterior_samples = checked_usize(posterior_samples, "posterior_samples")?;
    let seed = checked_u64(seed, "seed")?;
    let samp = match sampling {
        "poisson" => ContingencySampling::Poisson,
        "jointMulti" | "joint_multinomial" | "joint-multinomial" => {
            ContingencySampling::JointMultinomial
        }
        "indepMultiRows" | "indep_rows" | "rows" => {
            ContingencySampling::IndependentMultinomialRows
        }
        "indepMultiCols" | "indep_cols" | "cols" => {
            ContingencySampling::IndependentMultinomialCols
        }
        "hypergeom" | "hypergeometric" => ContingencySampling::Hypergeometric,
        other => {
            return Err(r_err(format!(
                "Invalid sampling '{other}'. Expected 'poisson', 'jointMulti', 'indepMultiRows', 'indepMultiCols', or 'hypergeom'."
            )))
        }
    };
    let res = contingency_table_bf(
        &counts,
        rows,
        cols,
        samp,
        prior_concentration,
        posterior_samples,
        ci_level,
        seed,
    )
    .map_err(to_r_err)?;
    let lor: Robj = match &res.log_odds_ratio {
        Some(s) => odds_summary_to_r(s).into(),
        None => ().into(),
    };
    let cv: Robj = match &res.cramers_v {
        Some(s) => odds_summary_to_r(s).into(),
        None => ().into(),
    };
    Ok(list!(
        rows = res.rows as i32,
        cols = res.cols as i32,
        total_count = res.total_count as i32,
        prior_concentration = res.prior_concentration,
        log_bf10 = res.log_bf10,
        bf10 = res.bf10,
        bf01 = res.bf01,
        log_odds_ratio = lor,
        cramers_v = cv
    ))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_ab_test_bf(
    y1: f64,
    n1: f64,
    y2: f64,
    n2: f64,
    mu_psi: f64,
    sigma_psi: f64,
    mu_beta: f64,
    sigma_beta: f64,
    prior_probs: Robj,
    ci_level: f64,
) -> extendr_api::Result<List> {
    let y1 = checked_usize(y1, "y1")?;
    let n1 = checked_usize(n1, "n1")?;
    let y2 = checked_usize(y2, "y2")?;
    let n2 = checked_usize(n2, "n2")?;
    let pp: [f64; 4] = if prior_probs.is_null() {
        [0.0, 0.25, 0.25, 0.5]
    } else {
        let v = robj_to_f64_vec(&prior_probs, "prior_probs")?;
        if v.len() != 4 {
            return Err(r_err(
                "`prior_probs` must have length 4: c(H1, H+, H-, H0)",
            ));
        }
        [v[0], v[1], v[2], v[3]]
    };
    let prior = AbTestPrior {
        mu_psi,
        sigma_psi,
        mu_beta,
        sigma_beta,
        prior_probs: pp,
    };
    let res = ab_test_bf(y1, n1, y2, n2, &prior, ci_level).map_err(to_r_err)?;
    Ok(list!(
        log_bf10 = res.log_bf10,
        log_bf_plus_0 = res.log_bf_plus_0,
        log_bf_minus_0 = res.log_bf_minus_0,
        bf10 = res.bf10,
        bf_plus_0 = res.bf_plus_0,
        bf_minus_0 = res.bf_minus_0,
        post_probs = res.post_probs.to_vec(),
        psi_mean = res.psi_mean,
        psi_sd = res.psi_sd,
        psi_median = res.psi_median,
        psi_ci_lower = res.psi_ci_lower,
        psi_ci_upper = res.psi_ci_upper
    ))
}

// ---------------------------------------------------------------------------
// 3. Bayesian Correlations
// ---------------------------------------------------------------------------

#[extendr]
fn r_pearson_bf_from_stat(
    r: f64,
    n: f64,
    kappa: f64,
    alternative: &str,
    ci_level: f64,
) -> extendr_api::Result<List> {
    let r = checked_f64_scalar(r, "r")?;
    let n = checked_usize(n, "n")?;
    let alt = parse_alternative(alternative)?;
    let res = pearson_bf_from_stat(r, n, kappa, alt, ci_level).map_err(to_r_err)?;
    Ok(corr_result_to_r(&res))
}

#[extendr]
fn r_pearson_bf(
    x: Robj,
    y: Robj,
    kappa: f64,
    alternative: &str,
    ci_level: f64,
) -> extendr_api::Result<List> {
    let x_vec = robj_to_f64_vec(&x, "x")?;
    let y_vec = robj_to_f64_vec(&y, "y")?;
    let alt = parse_alternative(alternative)?;
    let res = pearson_bf(&x_vec, &y_vec, kappa, alt, ci_level).map_err(to_r_err)?;
    Ok(corr_result_to_r(&res))
}

#[extendr]
fn r_kendall_bf_from_stat(
    tau: f64,
    n: f64,
    kappa: f64,
    alternative: &str,
    ci_level: f64,
) -> extendr_api::Result<List> {
    let tau = checked_f64_scalar(tau, "tau")?;
    let n = checked_usize(n, "n")?;
    let alt = parse_alternative(alternative)?;
    let res = kendall_bf_from_stat(tau, n, kappa, alt, ci_level).map_err(to_r_err)?;
    Ok(corr_result_to_r(&res))
}

#[extendr]
fn r_kendall_bf(
    x: Robj,
    y: Robj,
    kappa: f64,
    alternative: &str,
    ci_level: f64,
) -> extendr_api::Result<List> {
    let x_vec = robj_to_f64_vec(&x, "x")?;
    let y_vec = robj_to_f64_vec(&y, "y")?;
    let alt = parse_alternative(alternative)?;
    let res = kendall_bf(&x_vec, &y_vec, kappa, alt, ci_level).map_err(to_r_err)?;
    Ok(corr_result_to_r(&res))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_spearman_bf(
    x: Robj,
    y: Robj,
    kappa: f64,
    alternative: &str,
    n_samples: f64,
    n_chains: f64,
    ci_level: f64,
    seed: f64,
) -> extendr_api::Result<List> {
    let x_vec = robj_to_f64_vec(&x, "x")?;
    let y_vec = robj_to_f64_vec(&y, "y")?;
    let alt = parse_alternative(alternative)?;
    let n_samples = checked_usize(n_samples, "n_samples")?;
    let n_chains = checked_usize(n_chains, "n_chains")?;
    let seed = checked_u64(seed, "seed")?;
    let res =
        spearman_bf(&x_vec, &y_vec, kappa, alt, n_samples, n_chains, ci_level, seed)
            .map_err(to_r_err)?;
    Ok(list!(
        stat = res.stat,
        n = res.n as i32,
        kappa = res.kappa,
        log_bf10 = res.log_bf10,
        bf10 = res.bf10,
        bf01 = res.bf01,
        r_hat = res.r_hat,
        post_median = res.post_median,
        ci_lower = res.ci_lower,
        ci_upper = res.ci_upper,
        ci_level = res.ci_level
    ))
}

// ---------------------------------------------------------------------------
// 4. Bayesian Linear & Logistic Regression / BMA (BAS)
// ---------------------------------------------------------------------------

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_bas_lm(
    y: Robj,
    x_cols: List,
    names: Robj,
    prior: &str,
    rscale: f64,
    alpha: f64,
    model_prior: &str,
    mp_alpha: f64,
    mp_beta: f64,
    mp_prob: f64,
    mp_u: f64,
    mp_lambda: f64,
    include_always: Robj,
    exact_max_p: f64,
    mcmc_iterations: f64,
    mcmc_chains: f64,
    seed: f64,
    ci_level: f64,
) -> extendr_api::Result<List> {
    let y_vec = robj_to_f64_vec(&y, "y")?;
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(x_cols.len());
    for (i, (_, col)) in x_cols.iter().enumerate() {
        cols.push(robj_to_f64_vec(&col, &format!("x[[{}]]", i + 1))?);
    }
    let p = cols.len();
    let pred_names = if names.is_null() {
        (1..=p).map(|i| format!("x{i}")).collect()
    } else {
        robj_to_string_vec(&names, "names")?
    };
    let lin_prior = match prior {
        "jzs" | "JZS" => BasLinearPrior::Jzs { rscale },
        "g-prior" | "g_prior" | "gPrior" => BasLinearPrior::GPrior { alpha },
        "hyper-g" | "hyper_g" | "hyperG" => BasLinearPrior::HyperG { alpha },
        "hyper-g-n" | "hyper_g_n" | "hyperGN" => BasLinearPrior::HyperGN { alpha },
        "hyper-g-laplace" | "hyper_g_laplace" | "hyperGLaplace" => {
            BasLinearPrior::HyperGLaplace { alpha }
        }
        "eb-local" | "eb_local" | "EB-local" | "ebLocal" => BasLinearPrior::EbLocal,
        "bic" | "BIC" => BasLinearPrior::Bic,
        "aic" | "AIC" => BasLinearPrior::Aic,
        other => {
            return Err(r_err(format!(
                "Invalid bas_lm prior '{other}'. Expected 'jzs', 'g-prior', 'hyper-g', 'hyper-g-n', 'hyper-g-laplace', 'eb-local', 'bic', or 'aic'."
            )))
        }
    };
    let mp = parse_bas_model_prior(model_prior, mp_alpha, mp_beta, mp_prob, mp_u, mp_lambda)?;
    let inc = if include_always.is_null() {
        Vec::new()
    } else {
        robj_to_usize_vec(&include_always, "include_always")?
    };
    let cfg = BasLinearConfig {
        prior: lin_prior,
        model_prior: mp,
        include_always: inc,
        exact_max_p: checked_usize(exact_max_p, "exact_max_p")?,
        mcmc_iterations: checked_usize(mcmc_iterations, "mcmc_iterations")?,
        mcmc_chains: checked_usize(mcmc_chains, "mcmc_chains")?,
        seed: checked_u64(seed, "seed")?,
        credible_interval: ci_level,
    };
    let res = bas_lm(&y_vec, &cols, &pred_names, &cfg).map_err(to_r_err)?;
    Ok(list!(
        n = res.n as i32,
        n_predictors = res.n_predictors as i32,
        n_models_evaluated = res.n_models_evaluated as i32,
        exact = res.exact,
        models = bas_models_to_r(&res.models),
        coefficients = bas_coeffs_to_r(&res.coefficients)
    ))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_bas_glm_logistic(
    y: Robj,
    x_cols: List,
    names: Robj,
    prior: &str,
    alpha: f64,
    beta: f64,
    s: f64,
    g: f64,
    model_prior: &str,
    mp_alpha: f64,
    mp_beta: f64,
    mp_prob: f64,
    mp_u: f64,
    mp_lambda: f64,
    include_always: Robj,
    exact_max_p: f64,
    mcmc_iterations: f64,
    mcmc_chains: f64,
    seed: f64,
    ci_level: f64,
) -> extendr_api::Result<List> {
    let y_vec = robj_to_f64_vec(&y, "y")?;
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(x_cols.len());
    for (i, (_, col)) in x_cols.iter().enumerate() {
        cols.push(robj_to_f64_vec(&col, &format!("x[[{}]]", i + 1))?);
    }
    let p = cols.len();
    let pred_names = if names.is_null() {
        (1..=p).map(|i| format!("x{i}")).collect()
    } else {
        robj_to_string_vec(&names, "names")?
    };
    let log_prior = match prior {
        "cch" | "CCH" => BasLogisticPrior::Cch { alpha, beta, s },
        "robust" => BasLogisticPrior::Robust,
        "intrinsic" => BasLogisticPrior::Intrinsic,
        "beta-prime" | "beta_prime" | "beta.prime" | "betaPrime" => BasLogisticPrior::BetaPrime,
        "g-prior" | "g_prior" | "g.prior" | "gPrior" => BasLogisticPrior::GPrior { g },
        "eb-local" | "eb_local" | "EB.local" | "EB-local" | "ebLocal" => BasLogisticPrior::EbLocal,
        "bic" | "BIC" => BasLogisticPrior::Bic,
        "aic" | "AIC" => BasLogisticPrior::Aic,
        other => {
            return Err(r_err(format!(
                "Invalid bas_glm_logistic prior '{other}'. Expected 'cch', 'robust', 'intrinsic', 'beta-prime', 'g-prior', 'eb-local', 'bic', or 'aic'."
            )))
        }
    };
    let mp = parse_bas_model_prior(model_prior, mp_alpha, mp_beta, mp_prob, mp_u, mp_lambda)?;
    let inc = if include_always.is_null() {
        Vec::new()
    } else {
        robj_to_usize_vec(&include_always, "include_always")?
    };
    let cfg = BasLogisticConfig {
        prior: log_prior,
        model_prior: mp,
        include_always: inc,
        exact_max_p: checked_usize(exact_max_p, "exact_max_p")?,
        mcmc_iterations: checked_usize(mcmc_iterations, "mcmc_iterations")?,
        mcmc_chains: checked_usize(mcmc_chains, "mcmc_chains")?,
        seed: checked_u64(seed, "seed")?,
        credible_interval: ci_level,
    };
    let res = bas_glm_logistic(&y_vec, &cols, &pred_names, &cfg).map_err(to_r_err)?;
    Ok(list!(
        n = res.n as i32,
        n_predictors = res.n_predictors as i32,
        n_models_evaluated = res.n_models_evaluated as i32,
        exact = res.exact,
        models = bas_models_to_r(&res.models),
        coefficients = bas_coeffs_to_r(&res.coefficients)
    ))
}

// ---------------------------------------------------------------------------
// 5. Bayesian Linear Models, ANOVA, ANCOVA & RM-ANOVA
// ---------------------------------------------------------------------------

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_lm_bf(
    y: Robj,
    fixed_factors: Robj,
    random_factors: Robj,
    covariates: Robj,
    terms: Robj,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Robj,
    method: &str,
    iterations: f64,
    seed: f64,
) -> extendr_api::Result<List> {
    let int_method = parse_method(method)?;
    let dt = build_data_table(
        robj_to_f64_vec(&y, "y")?,
        robj_to_named_factors(&fixed_factors, "fixed_factors")?,
        robj_to_named_factors(&random_factors, "random_factors")?,
        robj_to_named_f64_vecs(&covariates, "covariates")?,
    )?;
    let term_objs = robj_to_terms(&terms, "terms")?;
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: robj_to_named_f64_map(&rscale_effects, "rscale_effects")?,
    };
    let cfg = LmBfConfig {
        method: int_method,
        iterations: checked_usize(iterations, "iterations")?,
        seed: checked_u64(seed, "seed")?,
    };
    let res = lm_bf(&dt, &term_objs, &rscales, &cfg).map_err(to_r_err)?;
    Ok(list!(
        log_bf10 = res.log_bf10,
        bf10 = res.log_bf10.exp(),
        rel_error = res.rel_error,
        backend = res.backend
    ))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_anova_bf(
    y: Robj,
    fixed_factors: Robj,
    random_factors: Robj,
    covariates: Robj,
    terms: Robj,
    nuisance_flags: Robj,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Robj,
    model_prior: &str,
    prior_alpha: f64,
    prior_beta: f64,
    prior_p: f64,
    enforce_marginality: bool,
    method: &str,
    iterations: f64,
    seed: f64,
) -> extendr_api::Result<List> {
    let int_method = parse_method(method)?;
    let mp = parse_model_prior(model_prior, prior_alpha, prior_beta, prior_p)?;
    let dt = build_data_table(
        robj_to_f64_vec(&y, "y")?,
        robj_to_named_factors(&fixed_factors, "fixed_factors")?,
        robj_to_named_factors(&random_factors, "random_factors")?,
        robj_to_named_f64_vecs(&covariates, "covariates")?,
    )?;
    let term_objs = robj_to_terms(&terms, "terms")?;
    let nuisance = if nuisance_flags.is_null() {
        vec![false; term_objs.len()]
    } else {
        robj_to_bool_vec(&nuisance_flags, "nuisance_flags")?
    };
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: robj_to_named_f64_map(&rscale_effects, "rscale_effects")?,
    };
    let cfg = AnovaConfig {
        model_prior: mp,
        enforce_marginality,
        lm_config: LmBfConfig {
            method: int_method,
            iterations: checked_usize(iterations, "iterations")?,
            seed: checked_u64(seed, "seed")?,
        },
    };
    let res = anova_bf(&dt, &term_objs, &nuisance, &rscales, &cfg).map_err(to_r_err)?;
    Ok(anova_result_to_r(&res))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_sample_posterior(
    y: Robj,
    fixed_factors: Robj,
    random_factors: Robj,
    covariates: Robj,
    terms: Robj,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Robj,
    iterations: f64,
    n_chains: f64,
    ci_level: f64,
    seed: f64,
) -> extendr_api::Result<List> {
    let dt = build_data_table(
        robj_to_f64_vec(&y, "y")?,
        robj_to_named_factors(&fixed_factors, "fixed_factors")?,
        robj_to_named_factors(&random_factors, "random_factors")?,
        robj_to_named_f64_vecs(&covariates, "covariates")?,
    )?;
    let term_objs = robj_to_terms(&terms, "terms")?;
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: robj_to_named_f64_map(&rscale_effects, "rscale_effects")?,
    };
    let iterations = checked_usize(iterations, "iterations")?;
    let n_chains = checked_usize(n_chains, "n_chains")?;
    let seed = checked_u64(seed, "seed")?;
    let idx: Vec<usize> = (0..term_objs.len()).collect();

    let post = if let Some(stream) =
        StreamingMaximalDesign::try_build_from_table(&dt, &term_objs, &rscales)
            .map_err(to_r_err)?
    {
        if stream.k_max == 0 {
            sample_posterior_streaming(&stream, &idx, iterations, n_chains, ci_level, seed)
                .map_err(to_r_err)?
        } else {
            let design = MaximalDesign::build(&dt, &term_objs, &rscales).map_err(to_r_err)?;
            sample_posterior(&design, &idx, iterations, n_chains, ci_level, seed)
                .map_err(to_r_err)?
        }
    } else {
        let design = MaximalDesign::build(&dt, &term_objs, &rscales).map_err(to_r_err)?;
        sample_posterior(&design, &idx, iterations, n_chains, ci_level, seed).map_err(to_r_err)?
    };
    Ok(posterior_result_to_r(&post))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_eval_log_integrand(
    y: Robj,
    fixed_factors: Robj,
    random_factors: Robj,
    covariates: Robj,
    terms: Robj,
    log_g: Robj,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Robj,
) -> extendr_api::Result<List> {
    let dt = build_data_table(
        robj_to_f64_vec(&y, "y")?,
        robj_to_named_factors(&fixed_factors, "fixed_factors")?,
        robj_to_named_factors(&random_factors, "random_factors")?,
        robj_to_named_f64_vecs(&covariates, "covariates")?,
    )?;
    let term_objs = robj_to_terms(&terms, "terms")?;
    let log_g_vec = robj_to_f64_vec(&log_g, "log_g")?;
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: robj_to_named_f64_map(&rscale_effects, "rscale_effects")?,
    };
    let design = MaximalDesign::build(&dt, &term_objs, &rscales).map_err(to_r_err)?;
    let idx: Vec<usize> = (0..term_objs.len()).collect();
    let sub = design.slice_submodel(&idx);
    let mut g_labels: Vec<String> = Vec::new();
    for &ti in &sub.term_indices {
        if design.blocks[ti].kind != TermKind::Continuous {
            g_labels.push(design.blocks[ti].term.label());
        }
    }
    if sub.p_cont > 0 {
        g_labels.push("continuous".to_string());
    }
    let eval = SubModelEvaluator::new(sub);
    if log_g_vec.len() != eval.dim() {
        return Err(r_err(format!(
            "log_g length {} != model g-block count {} ({:?})",
            log_g_vec.len(),
            eval.dim(),
            g_labels
        )));
    }
    let log_h_dense = eval.eval_dense(&log_g_vec);
    let log_h_schur: Robj = match eval.suff.schur.as_ref() {
        Some(sc) => Robj::from(eval.eval_schur(sc, &log_g_vec)),
        None => ().into(),
    };
    let log_target = eval.log_target(&log_g_vec);
    Ok(list!(
        g_labels = g_labels,
        backend = eval.backend_name(),
        log_h_dense = log_h_dense,
        log_h_schur = log_h_schur,
        log_target = log_target
    ))
}

#[extendr]
fn r_post_hoc_comparisons(
    y: Robj,
    factor_vals: Robj,
    paired: bool,
    null_control: bool,
    rscale: f64,
) -> extendr_api::Result<List> {
    let mut dt = DataTable::new(robj_to_f64_vec(&y, "y")?).map_err(to_r_err)?;
    let fvals = robj_to_string_vec(&factor_vals, "factor_vals")?;
    dt.add_factor("factor", &fvals, FactorKind::Fixed)
        .map_err(to_r_err)?;
    let rows =
        post_hoc_comparisons(&dt, "factor", paired, null_control, rscale).map_err(to_r_err)?;
    let level_1: Vec<String> = rows.iter().map(|r| r.level_1.clone()).collect();
    let level_2: Vec<String> = rows.iter().map(|r| r.level_2.clone()).collect();
    let prior_odds: Vec<f64> = rows.iter().map(|r| r.prior_odds).collect();
    let post_odds: Vec<f64> = rows.iter().map(|r| r.post_odds).collect();
    let log_bf10_uncorrected: Vec<f64> = rows.iter().map(|r| r.log_bf10_uncorrected).collect();
    let bf10_uncorrected: Vec<f64> = rows.iter().map(|r| r.bf10_uncorrected).collect();
    let rel_error: Vec<f64> = rows.iter().map(|r| r.rel_error).collect();
    Ok(list!(
        level_1 = level_1,
        level_2 = level_2,
        prior_odds = prior_odds,
        post_odds = post_odds,
        log_bf10_uncorrected = log_bf10_uncorrected,
        bf10_uncorrected = bf10_uncorrected,
        rel_error = rel_error
    ))
}

// ---------------------------------------------------------------------------
// 5b. Zero-copy Wide RM-ANOVA O(1)-in-N Functions
// ---------------------------------------------------------------------------

struct WideInputsOwned {
    cell_objs: Vec<Robj>,
    rm_factors: Vec<(String, usize)>,
    between_factors: Vec<(String, usize, Vec<u32>)>,
    cov_objs: Vec<(String, Robj)>,
    factor_levels: BTreeMap<String, Vec<String>>,
}

fn parse_wide_inputs(
    cells: List,
    rm_factors: List,
    between_factors: Robj,
    covariates: Robj,
    factor_levels: Robj,
) -> extendr_api::Result<WideInputsOwned> {
    let cell_objs: Vec<Robj> = cells.iter().map(|(_, v)| v).collect();
    if cell_objs.len() < 2 {
        return Err(r_err("At least 2 RM cells are required"));
    }
    let mut rm_vec = Vec::with_capacity(rm_factors.len());
    for (k, v) in rm_factors.iter() {
        if k.is_empty() {
            return Err(r_err("`rm_factors` must be a named list/vector of level counts"));
        }
        let nl = v
            .as_integer()
            .map(|i| i as f64)
            .or_else(|| v.as_real())
            .ok_or_else(|| r_err(format!("`rm_factors${k}` must be an integer level count")))?;
        rm_vec.push((k.to_string(), checked_usize(nl, k)?));
    }

    let mut bs_vec: Vec<(String, usize, Vec<u32>)> = Vec::new();
    if !between_factors.is_null() {
        let bs_list = between_factors
            .as_list()
            .ok_or_else(|| r_err("`between_factors` must be a named list or NULL"))?;
        for (k, v) in bs_list.iter() {
            if k.is_empty() {
                return Err(r_err("All elements of `between_factors` must be named"));
            }
            let entry = v.as_list().ok_or_else(|| {
                r_err(format!(
                    "`between_factors${k}` must be list(n_levels = ..., codes = ...)"
                ))
            })?;
            let mut n_levels: Option<usize> = None;
            let mut codes: Option<Vec<u32>> = None;
            for (ek, ev) in entry.iter() {
                match ek {
                    "n_levels" => {
                        let nl = ev
                            .as_integer()
                            .map(|i| i as f64)
                            .or_else(|| ev.as_real())
                            .ok_or_else(|| r_err("`n_levels` must be an integer"))?;
                        n_levels = Some(checked_usize(nl, "n_levels")?);
                    }
                    "codes" => {
                        codes = Some(robj_to_u32_vec(&ev, &format!("between_factors${k}$codes"))?);
                    }
                    _ => {}
                }
            }
            bs_vec.push((
                k.to_string(),
                n_levels.ok_or_else(|| r_err(format!("`between_factors${k}` missing `n_levels`")))?,
                codes.ok_or_else(|| r_err(format!("`between_factors${k}` missing `codes`")))?,
            ));
        }
    }

    let mut cov_objs: Vec<(String, Robj)> = Vec::new();
    if !covariates.is_null() {
        let cov_list = covariates
            .as_list()
            .ok_or_else(|| r_err("`covariates` must be a named list or NULL"))?;
        for (k, v) in cov_list.iter() {
            if k.is_empty() {
                return Err(r_err("All elements of `covariates` must be named"));
            }
            cov_objs.push((k.to_string(), v));
        }
    }

    let fl_map = robj_to_named_factors(&factor_levels, "factor_levels")?;

    Ok(WideInputsOwned {
        cell_objs,
        rm_factors: rm_vec,
        between_factors: bs_vec,
        cov_objs,
        factor_levels: fl_map,
    })
}

fn borrow_wide_data<'a>(
    owned: &'a WideInputsOwned,
    subject_col: &str,
) -> extendr_api::Result<WideRmData<'a>> {
    let mut cell_slices: Vec<&'a [f64]> = Vec::with_capacity(owned.cell_objs.len());
    for (i, obj) in owned.cell_objs.iter().enumerate() {
        cell_slices.push(robj_as_f64_slice(obj, &format!("cells[[{}]]", i + 1))?);
    }
    let n_subjects = cell_slices[0].len();
    let mut cov_slices: Vec<(String, &'a [f64])> = Vec::with_capacity(owned.cov_objs.len());
    for (name, obj) in &owned.cov_objs {
        cov_slices.push((
            name.clone(),
            robj_as_f64_slice(obj, &format!("covariates${name}"))?,
        ));
    }
    Ok(WideRmData {
        n_subjects,
        subject_col: subject_col.to_string(),
        cells: cell_slices,
        rm_factors: owned.rm_factors.clone(),
        between_factors: owned
            .between_factors
            .iter()
            .map(|(n, nl, codes)| (n.clone(), *nl, codes.as_slice()))
            .collect(),
        covariates: cov_slices,
        factor_levels: owned.factor_levels.clone(),
    })
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_anova_bf_wide(
    cells: List,
    rm_factors: List,
    between_factors: Robj,
    covariates: Robj,
    subject_col: &str,
    terms: Robj,
    nuisance_flags: Robj,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Robj,
    model_prior: &str,
    prior_alpha: f64,
    prior_beta: f64,
    prior_p: f64,
    enforce_marginality: bool,
    method: &str,
    iterations: f64,
    seed: f64,
) -> extendr_api::Result<List> {
    let int_method = parse_method(method)?;
    let mp = parse_model_prior(model_prior, prior_alpha, prior_beta, prior_p)?;
    let owned = parse_wide_inputs(cells, rm_factors, between_factors, covariates, ().into())?;
    let wide = borrow_wide_data(&owned, subject_col)?;
    let term_objs = robj_to_terms(&terms, "terms")?;
    let nuisance = if nuisance_flags.is_null() {
        vec![false; term_objs.len()]
    } else {
        robj_to_bool_vec(&nuisance_flags, "nuisance_flags")?
    };
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: robj_to_named_f64_map(&rscale_effects, "rscale_effects")?,
    };
    let cfg = AnovaConfig {
        model_prior: mp,
        enforce_marginality,
        lm_config: LmBfConfig {
            method: int_method,
            iterations: checked_usize(iterations, "iterations")?,
            seed: checked_u64(seed, "seed")?,
        },
    };
    let res = anova_bf_wide(&wide, &term_objs, &nuisance, &rscales, &cfg).map_err(to_r_err)?;
    Ok(anova_result_to_r(&res))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_eval_models_wide(
    cells: List,
    rm_factors: List,
    between_factors: Robj,
    covariates: Robj,
    subject_col: &str,
    all_terms: Robj,
    model_term_indices: List,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Robj,
    method: &str,
    iterations: f64,
    seed: f64,
) -> extendr_api::Result<List> {
    let int_method = parse_method(method)?;
    let owned = parse_wide_inputs(cells, rm_factors, between_factors, covariates, ().into())?;
    let wide = borrow_wide_data(&owned, subject_col)?;
    let term_objs = robj_to_terms(&all_terms, "all_terms")?;
    let mut m_indices: Vec<Vec<usize>> = Vec::with_capacity(model_term_indices.len());
    for (i, (_, item)) in model_term_indices.iter().enumerate() {
        m_indices.push(robj_to_usize_vec(
            &item,
            &format!("model_term_indices[[{}]]", i + 1),
        )?);
    }
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: robj_to_named_f64_map(&rscale_effects, "rscale_effects")?,
    };
    let cfg = LmBfConfig {
        method: int_method,
        iterations: checked_usize(iterations, "iterations")?,
        seed: checked_u64(seed, "seed")?,
    };
    let results =
        eval_models_wide(&wide, &term_objs, &m_indices, &rscales, &cfg).map_err(to_r_err)?;
    let log_bf10: Vec<f64> = results.iter().map(|r| r.log_bf10).collect();
    let bf10: Vec<f64> = log_bf10.iter().map(|&x| x.exp()).collect();
    let rel_error: Vec<f64> = results.iter().map(|r| r.rel_error).collect();
    let backend: Vec<String> = results.iter().map(|r| r.backend.clone()).collect();
    Ok(list!(
        log_bf10 = log_bf10,
        bf10 = bf10,
        rel_error = rel_error,
        backend = backend
    ))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_sample_posterior_wide(
    cells: List,
    rm_factors: List,
    between_factors: Robj,
    covariates: Robj,
    subject_col: &str,
    terms: Robj,
    factor_levels: Robj,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Robj,
    iterations: f64,
    n_chains: f64,
    ci_level: f64,
    seed: f64,
) -> extendr_api::Result<List> {
    let owned = parse_wide_inputs(cells, rm_factors, between_factors, covariates, factor_levels)?;
    let wide = borrow_wide_data(&owned, subject_col)?;
    let term_objs = robj_to_terms(&terms, "terms")?;
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: robj_to_named_f64_map(&rscale_effects, "rscale_effects")?,
    };
    let post = sample_posterior_wide(
        &wide,
        &term_objs,
        &rscales,
        checked_usize(iterations, "iterations")?,
        checked_usize(n_chains, "n_chains")?,
        ci_level,
        checked_u64(seed, "seed")?,
    )
    .map_err(to_r_err)?;
    Ok(posterior_result_to_r(&post))
}

#[extendr]
#[allow(clippy::too_many_arguments)]
fn r_sample_models_posterior_wide(
    cells: List,
    rm_factors: List,
    between_factors: Robj,
    covariates: Robj,
    subject_col: &str,
    all_terms: Robj,
    model_specs: List,
    factor_levels: Robj,
    rscale_fixed: f64,
    rscale_random: f64,
    rscale_cont: f64,
    rscale_effects: Robj,
    ci_level: f64,
) -> extendr_api::Result<List> {
    let owned = parse_wide_inputs(cells, rm_factors, between_factors, covariates, factor_levels)?;
    let wide = borrow_wide_data(&owned, subject_col)?;
    let term_objs = robj_to_terms(&all_terms, "all_terms")?;
    let mut specs: Vec<(Vec<usize>, usize, usize, u64)> = Vec::with_capacity(model_specs.len());
    for (i, (_, item)) in model_specs.iter().enumerate() {
        let sl = item.as_list().ok_or_else(|| {
            r_err(format!(
                "`model_specs[[{}]]` must be list(term_indices, iterations, n_chains, seed)",
                i + 1
            ))
        })?;
        let mut t_idx: Option<Vec<usize>> = None;
        let mut iters: usize = 4000;
        let mut chains: usize = 4;
        let mut seed: u64 = 42;
        for (sk, sv) in sl.iter() {
            match sk {
                "term_indices" => t_idx = Some(robj_to_usize_vec(&sv, "term_indices")?),
                "iterations" => {
                    let v = sv
                        .as_real()
                        .or_else(|| sv.as_integer().map(|x| x as f64))
                        .ok_or_else(|| r_err("`iterations` must be numeric"))?;
                    iters = checked_usize(v, "iterations")?;
                }
                "n_chains" => {
                    let v = sv
                        .as_real()
                        .or_else(|| sv.as_integer().map(|x| x as f64))
                        .ok_or_else(|| r_err("`n_chains` must be numeric"))?;
                    chains = checked_usize(v, "n_chains")?;
                }
                "seed" => {
                    let v = sv
                        .as_real()
                        .or_else(|| sv.as_integer().map(|x| x as f64))
                        .ok_or_else(|| r_err("`seed` must be numeric"))?;
                    seed = checked_u64(v, "seed")?;
                }
                _ => {}
            }
        }
        specs.push((
            t_idx.ok_or_else(|| {
                r_err(format!("`model_specs[[{}]]` missing `term_indices`", i + 1))
            })?,
            iters,
            chains,
            seed,
        ));
    }
    let rscales = RScaleConfig {
        rscale_fixed,
        rscale_random,
        rscale_cont,
        rscale_effects: robj_to_named_f64_map(&rscale_effects, "rscale_effects")?,
    };
    let results =
        sample_models_posterior_wide(&wide, &term_objs, &specs, &rscales, ci_level)
            .map_err(to_r_err)?;
    let out: Vec<Robj> = results
        .iter()
        .map(|p| posterior_result_to_r(p).into())
        .collect();
    Ok(List::from_values(out))
}

extendr_module! {
    mod jaspBayesCore;
    fn r_ttest_bf_from_stat;
    fn r_ttest_bf;
    fn r_informed_ttest_bf;
    fn r_ttest_posterior_summary;
    fn r_informed_posterior_summary;
    fn r_robustness_curve;
    fn r_sequential_one_sample;
    fn r_equivalence_ttest_bf;
    fn r_wilcoxon_bf;
    fn r_binomial_bf;
    fn r_multinomial_bf;
    fn r_contingency_table_bf;
    fn r_ab_test_bf;
    fn r_pearson_bf_from_stat;
    fn r_pearson_bf;
    fn r_kendall_bf_from_stat;
    fn r_kendall_bf;
    fn r_spearman_bf;
    fn r_bas_lm;
    fn r_bas_glm_logistic;
    fn r_lm_bf;
    fn r_anova_bf;
    fn r_sample_posterior;
    fn r_eval_log_integrand;
    fn r_post_hoc_comparisons;
    fn r_anova_bf_wide;
    fn r_eval_models_wide;
    fn r_sample_posterior_wide;
    fn r_sample_models_posterior_wide;
    use mixed;
}
