//! Comprehensive regression test suite for the Dual-Oracle & Line-by-Line Numerical Audit
//! (covering all CRITICAL findings C1-C25 and HIGH findings H1-H23 across all 7 subsystems).

use jaspbayes_core::design::sufficient::MaximalDesign;
use jaspbayes_core::math::qmc::shifted_halton_point;
use jaspbayes_core::math::quad::{quad_log_inf, quad_semi_inf_upper};
use jaspbayes_core::math::special::{
    gelman_rubin_rhat, inv_log_beta_cdf, log_dnct, log_ndtr, log_norm_ppf, log_pbeta_pair,
};
use jaspbayes_core::*;

#[test]
fn audit_math_special_quad_and_qmc() {
    // C11: log_norm_ppf right tail (-1e-15 < log_p < 0) via exact log1mexp reflection
    let z20 = log_norm_ppf(-1e-20, 0.0, 1.0);
    assert!(
        (z20 - 9.262340089798408).abs() < 1e-6,
        "log_norm_ppf(-1e-20) = {z20}"
    );
    let z50 = log_norm_ppf(-1e-50, 0.0, 1.0);
    assert!(
        (z50 - 14.933337534786835).abs() < 1e-6,
        "log_norm_ppf(-1e-50) = {z50}"
    );
    assert!(log_norm_ppf(-5000.0, 0.0, 1.0) < -99.0);

    // H2: log_dnct opposite-sign t * ncp < 0 accuracy and smoothness
    let ld = log_dnct(-10.0, 50.0, 20.0);
    assert!(ld.is_finite() && ld < -100.0, "log_dnct(-10, 50, 20) = {ld}");
    // Verify log_ndtr smooth across x = -8.0 boundary (no 1e-6 jump)
    let lp_lo = log_ndtr(-8.0001);
    let lp_hi = log_ndtr(-7.9999);
    let slope = (lp_hi - lp_lo) / 0.0002;
    assert!(
        (slope - 8.122).abs() < 0.02,
        "log_ndtr discontinuity near -8: slope={slope}"
    );

    // H3: log_pbeta_pair deep tail at huge (a, b) without Lentz truncation or cancellation
    let lpb = log_pbeta_pair(0.5, 0.5, 90_000.0, 10_000.0);
    assert!(lpb.is_finite() && lpb < -30_000.0, "log_pbeta_pair = {lpb}");
    // Deep-tail log_beta_prefix (a, b >= 10, x << p = a/(a+b)): must not floor at 0.5 * eps * p
    let inv_deep = inv_log_beta_cdf(-500.0, 10.0, 50.0);
    let expected_deep = 1.604_945_668_585_067_6e-23_f64;
    let rel_deep = (inv_deep - expected_deep).abs() / expected_deep;
    assert!(
        rel_deep < 1e-12,
        "inv_log_beta_cdf(-500, 10, 50) lost deep-tail precision: got {inv_deep:.15e}, rel={rel_deep:.3e}"
    );

    // C5: quad_log_inf exponential outward bracketing locates shifted peak at x = 250
    let (li, _err) = quad_log_inf(|x| -0.5 * (x - 250.0).powi(2), 0.0, 1.0, 1e-10, 128);
    let expected = 0.5 * (2.0 * std::f64::consts::PI).ln();
    assert!(
        (li - expected).abs() < 1e-9,
        "quad_log_inf missed shifted peak: got {li} vs {expected}"
    );
    // C5: quad_semi_inf_upper does not silently swallow non-finite integrand values to 0.0
    let q_inf = quad_semi_inf_upper(|_| f64::INFINITY, 0.0, 0.0, 1e-8, 32);
    assert!(!q_inf.converged || !q_inf.value.is_finite());

    // H4: Halton QMC dimensions >= 32 use distinct primes (dim 0 and dim 32 must NOT be identical!)
    let shifts = vec![0.0_f64; 40];
    let mut out = vec![0.0_f64; 40];
    let mut max_diff = 0.0_f64;
    for idx in 0..16u64 {
        shifted_halton_point(idx, &shifts, &mut out);
        max_diff = max_diff.max((out[0] - out[32]).abs());
    }
    assert!(
        max_diff > 0.1,
        "Halton dim 32 collapsed onto dim 0 (max_diff={max_diff})"
    );

    // C25: gelman_rubin_rhat flags chains stuck at different constants as +Inf, NOT 1.0
    let stuck = vec![vec![1.0; 100], vec![5.0; 100]];
    assert!(gelman_rubin_rhat(&stuck).is_infinite());
    let identical = vec![vec![3.0; 100], vec![3.0; 100]];
    assert!((gelman_rubin_rhat(&identical) - 1.0).abs() < 1e-12);
}

#[test]
fn audit_lm_design_and_anova() {
    // C7: Constant response vector y is rejected cleanly (never returns BF10 = +Inf)
    let mut dt_const = DataTable::new(vec![5.0; 40]).unwrap();
    let grp: Vec<String> = (0..40).map(|i| format!("G{}", i % 2)).collect();
    dt_const.add_factor("g", &grp, FactorKind::Fixed).unwrap();
    let res_const = anova_bf(
        &dt_const,
        &[Term::main("g")],
        &[false],
        &RScaleConfig::default(),
        &AnovaConfig::default(),
    );
    assert!(res_const.is_err(), "Constant y must be rejected");

    // H1 & C5: 1-way ANOVA with near-perfect fit (1 - R^2 ~ 1e-15) stays finite & positive
    let n = 400usize;
    let mut y = Vec::with_capacity(n);
    let mut g: Vec<String> = Vec::with_capacity(n);
    for i in 0..n {
        let cls = i % 2;
        g.push(if cls == 0 { "A".into() } else { "B".into() });
        let jitter = ((i % 7) as f64 - 3.0) * 1e-7;
        y.push((if cls == 0 { -1.0 } else { 1.0 }) + jitter);
    }
    let mut dt_r2 = DataTable::new(y).unwrap();
    dt_r2.add_factor("g", &g, FactorKind::Fixed).unwrap();
    let r2_res = anova_bf(
        &dt_r2,
        &[Term::main("g")],
        &[false],
        &RScaleConfig::default(),
        &AnovaConfig::default(),
    )
    .unwrap();
    let m_bf = r2_res.models.iter().find(|m| m.label == "g").unwrap().log_bf10;
    assert!(
        m_bf.is_finite() && m_bf > 2500.0,
        "Near-perfect 1-way ANOVA failed: log_bf10={m_bf}"
    );

    // C6: Multi-D bimodal integrand with small rscale = 0.01 finds the true high-likelihood mode
    let n2 = 60usize;
    let mut y2 = Vec::with_capacity(n2);
    let mut a_col: Vec<String> = Vec::with_capacity(n2);
    let mut b_col: Vec<String> = Vec::with_capacity(n2);
    for i in 0..n2 {
        let ai = i % 2;
        let bi = (i / 2) % 2;
        a_col.push(if ai == 0 { "A1".into() } else { "A2".into() });
        b_col.push(if bi == 0 { "B1".into() } else { "B2".into() });
        let noise = (((i * 17) % 11) as f64 - 5.0) * 0.08;
        y2.push(2.0 * (ai as f64) - 1.5 * (bi as f64) + noise);
    }
    let mut dt2 = DataTable::new(y2).unwrap();
    dt2.add_factor("A", &a_col, FactorKind::Fixed).unwrap();
    dt2.add_factor("B", &b_col, FactorKind::Fixed).unwrap();
    let terms2 = vec![
        Term::main("A"),
        Term::main("B"),
        Term::new(vec!["A".into(), "B".into()]),
    ];
    let mut rsc2 = RScaleConfig::default();
    rsc2.rscale_fixed = 0.01;
    let res2 = anova_bf(
        &dt2,
        &terms2,
        &[false, false, false],
        &rsc2,
        &AnovaConfig::default(),
    )
    .unwrap();
    let ab = res2
        .models
        .iter()
        .find(|m| m.label == "A + B")
        .unwrap()
        .log_bf10;
    assert!(
        ab.is_finite() && ab > 15.0,
        "Multi-D small-rscale trapped in prior mode: log_bf10={ab}"
    );

    // C9: BetaBinomial model prior matches JASP/BAS (P(M) proportional to B(k+a, p-k+b), NO C(p,k)/counts[k])
    let mut cfg_bb = AnovaConfig::default();
    cfg_bb.model_prior = ModelPrior::BetaBinomial {
        alpha: 1.0,
        beta: 1.0,
    };
    cfg_bb.enforce_marginality = true;
    let res_bb = anova_bf(
        &dt2,
        &terms2,
        &[false, false, false],
        &RScaleConfig::default(),
        &cfg_bb,
    )
    .unwrap();
    // 2-way ANOVA with marginality has 5 models with k in {0, 1, 1, 2, 3} out of p=3 terms:
    // B(k+1, 4-k) weights = [1/4, 1/12, 1/12, 1/12, 1/4] -> normalized [3/9, 1/9, 1/9, 1/9, 3/9]
    let p_null = res_bb
        .models
        .iter()
        .find(|m| m.label == "Null model")
        .unwrap()
        .prior_prob;
    let p_a = res_bb
        .models
        .iter()
        .find(|m| m.label == "A")
        .unwrap()
        .prior_prob;
    assert!(
        (p_null - 1.0 / 3.0).abs() < 1e-12 && (p_a - 1.0 / 9.0).abs() < 1e-12,
        "BetaBinomial prior mismatch: p_null={p_null}, p_a={p_a}"
    );

    // C10: Nuisance interaction term (A:subj) preserves Null model & gives finite matched BF_incl
    let mut y3 = Vec::with_capacity(48);
    let mut fa = Vec::with_capacity(48);
    let mut fb = Vec::with_capacity(48);
    let mut subj = Vec::with_capacity(48);
    for s in 0..6 {
        for ai in 0..2 {
            for bi in 0..2 {
                for rep in 0..2 {
                    fa.push(format!("A{ai}"));
                    fb.push(format!("B{bi}"));
                    subj.push(format!("S{s}"));
                    y3.push(
                        (s as f64) * 0.5
                            + (ai as f64) * 1.2
                            + (bi as f64) * 0.8
                            + (rep as f64) * 0.1,
                    );
                }
            }
        }
    }
    let mut dt3 = DataTable::new(y3).unwrap();
    dt3.add_factor("A", &fa, FactorKind::Fixed).unwrap();
    dt3.add_factor("B", &fb, FactorKind::Fixed).unwrap();
    dt3.add_factor("S", &subj, FactorKind::Random).unwrap();
    let terms3 = vec![
        Term::main("A"),
        Term::main("B"),
        Term::main("S"),
        Term::new(vec!["A".into(), "S".into()]),
    ];
    let res3 = anova_bf(
        &dt3,
        &terms3,
        &[false, false, true, true],
        &RScaleConfig::default(),
        &AnovaConfig::default(),
    )
    .unwrap();
    assert!(res3.models.iter().any(|m| m.log_bf10.abs() < 1e-10));
    for eff in &res3.effects_matched_models {
        assert!(!eff.bf_incl.is_nan(), "Matched BF_incl NaN for {}", eff.effect);
    }

    // H5: Gibbs sampler on tiny-scale y (sd ~ 1e-8) does not collapse from 1e-12 clamps
    let y_tiny: Vec<f64> = (0..40)
        .map(|i| (if i % 2 == 0 { 1e-8 } else { 3e-8 }) + ((i % 5) as f64) * 1e-9)
        .collect();
    let mut dt_tiny = DataTable::new(y_tiny).unwrap();
    dt_tiny.add_factor("g", &grp, FactorKind::Fixed).unwrap();
    let des_tiny =
        MaximalDesign::build(&dt_tiny, &[Term::main("g")], &RScaleConfig::default()).unwrap();
    let post = sample_posterior(&des_tiny, &[0], 400, 2, 0.95, 42).unwrap();
    let mu = post.summaries.iter().find(|p| p.name == "mu").unwrap();
    assert!(
        (mu.mean - 2.2e-8).abs() < 0.8e-8,
        "Tiny-scale Gibbs mu corrupted: {}",
        mu.mean
    );
}

#[test]
fn audit_regression_linear_logistic_and_bma() {
    // C2: Linear HyperG at N = 5000, strong R^2 = 0.9999 (previously silent -inf reversal!)
    let n = 5000usize;
    let x: Vec<f64> = (0..n).map(|i| ((i as f64) - 2500.0) / 1000.0).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| 1.0 + 100.0 * xi + (((i * 31) % 19) as f64 - 9.0) * 0.1)
        .collect();
    let res_hg = bas_lm(
        &y,
        &[x.clone()],
        &["x".into()],
        &BasLinearConfig {
            prior: BasLinearPrior::HyperG { alpha: 3.0 },
            ..Default::default()
        },
    )
    .unwrap();
    let top_bf = res_hg
        .models
        .iter()
        .find(|m| m.predictors == vec![0])
        .unwrap()
        .log_marg;
    assert!(
        top_bf.is_finite() && top_bf > 20_000.0,
        "HyperG large-N/R2 failed: log_bf10={top_bf}"
    );

    // C3: JZS bimodal integrand at small rscale = 1e-4, n = 100, R^2 ~ 0.1 (previously -1.197 vs +0.021!)
    let n_bi = 100usize;
    let xb: Vec<f64> = (0..n_bi)
        .map(|i| (i as f64) - 49.5)
        .collect();
    // Construct orthogonal residual with exact R^2 = 0.1
    let ssx: f64 = xb.iter().map(|v| v * v).sum();
    let x_unit: Vec<f64> = xb.iter().map(|v| v / ssx.sqrt()).collect();
    let mut e_raw: Vec<f64> = (0..n_bi)
        .map(|i| ((i as f64) * 1.7).sin())
        .collect();
    let em: f64 = e_raw.iter().sum::<f64>() / (n_bi as f64);
    for v in &mut e_raw {
        *v -= em;
    }
    let proj: f64 = e_raw.iter().zip(&x_unit).map(|(a, b)| a * b).sum();
    for i in 0..n_bi {
        e_raw[i] -= proj * x_unit[i];
    }
    let sse: f64 = e_raw.iter().map(|v| v * v).sum();
    let yb: Vec<f64> = (0..n_bi)
        .map(|i| 0.1_f64.sqrt() * x_unit[i] + 0.9_f64.sqrt() * e_raw[i] / sse.sqrt())
        .collect();
    let res_jzs = bas_lm(
        &yb,
        &[x_unit],
        &["x".into()],
        &BasLinearConfig {
            prior: BasLinearPrior::Jzs { rscale: 1e-4 },
            ..Default::default()
        },
    )
    .unwrap();
    let jzs_bf = res_jzs
        .models
        .iter()
        .find(|m| m.predictors == vec![0])
        .unwrap()
        .log_marg;
    assert!(
        (jzs_bf - 0.02096).abs() < 5e-4,
        "JZS bimodal regression failed: got {jzs_bf}, expected ~+0.02096"
    );

    // C1 & H11: Logistic regression with k + 1 >= n returns clean InvalidInput, and CCH never stack-overflows
    let err_small = bas_glm_logistic(
        &[0.0, 1.0],
        &[vec![0.0, 1.0], vec![1.0, 0.0]],
        &["x1".into(), "x2".into()],
        &BasLogisticConfig::default(),
    );
    assert!(err_small.is_err());

    // C4 & H10: Extreme BetaBinomial prior + huge likelihood keeps log-space BMA finite
    let x_hi: Vec<f64> = (0..120).map(|i| (i as f64) / 10.0).collect();
    let y_hi: Vec<f64> = x_hi.iter().enumerate().map(|(i, &v)| 5.0 * v + ((i % 3) as f64) * 0.05).collect();
    let res_bma = bas_lm(
        &y_hi,
        &[x_hi],
        &["x".into()],
        &BasLinearConfig {
            prior: BasLinearPrior::Bic,
            model_prior: BasModelPrior::Bernoulli { prob: 1e-200 },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(res_bma.models[0].post_prob.is_finite());
    assert!(
        (res_bma.models.iter().map(|m| m.post_prob).sum::<f64>() - 1.0).abs() < 1e-12
    );

    // BAS Audit #1 & #3: Exact log_bf_incl (no 1-p cancellation) + reversible MC3 full-space prior
    // Verify hereditary exact_prior_summary matches exact enumeration in MCMC mode (exact_max_p=0)
    let x1_h: Vec<f64> = (0..60).map(|i| ((i as f64) * 0.37).sin()).collect();
    let x2_h: Vec<f64> = (0..60).map(|i| ((i as f64) * 0.71).cos()).collect();
    let x12_h: Vec<f64> = x1_h.iter().zip(&x2_h).map(|(a, b)| a * b).collect();
    let y_h: Vec<f64> = (0..60)
        .map(|i| 0.4 * x1_h[i] - 0.3 * x2_h[i] + 0.2 * x12_h[i] + ((i % 7) as f64) * 0.1)
        .collect();
    let parents = vec![vec![], vec![], vec![0, 1]];
    let cfg_exact_h = BasLinearConfig {
        prior: BasLinearPrior::GPrior { alpha: 10.0 },
        model_prior: BasModelPrior::BetaBinomial { alpha: 1.0, beta: 1.0 },
        parents: Some(parents.clone()),
        exact_max_p: 16,
        ..Default::default()
    };
    let cfg_mcmc_h = BasLinearConfig {
        exact_max_p: 0,
        mcmc_iterations: 4000,
        mcmc_chains: 4,
        ..cfg_exact_h.clone()
    };
    let res_ex_h = bas_lm(
        &y_h,
        &[x1_h.clone(), x2_h.clone(), x12_h.clone()],
        &["x1".into(), "x2".into(), "x1:x2".into()],
        &cfg_exact_h,
    )
    .unwrap();
    let res_mc_h = bas_lm(
        &y_h,
        &[x1_h, x2_h, x12_h],
        &["x1".into(), "x2".into(), "x1:x2".into()],
        &cfg_mcmc_h,
    )
    .unwrap();
    // Exact full-space prior inclusion must match exact enumeration to machine precision!
    for j in 1..=3 {
        assert!(
            (res_ex_h.coefficients[j].p_incl - res_mc_h.coefficients[j].p_incl).abs() < 1e-12,
            "Hereditary MC3 full-space prior mismatch for col {j}: exact={}, mcmc={}",
            res_ex_h.coefficients[j].p_incl,
            res_mc_h.coefficients[j].p_incl
        );
        assert!(
            (res_ex_h.coefficients[j].p_incl_given_data - res_mc_h.coefficients[j].p_incl_given_data)
                .abs()
                < 0.03,
            "Hereditary MC3 visit-frequency posterior mismatch for col {j}: exact={}, mcmc={}",
            res_ex_h.coefficients[j].p_incl_given_data,
            res_mc_h.coefficients[j].p_incl_given_data
        );
    }
    assert!(
        res_ex_h.models[0].cond_mean.len() == 4 && res_ex_h.models[0].cond_sd.len() == 4,
        "BasModelRow should expose full per-model cond_mean/cond_sd"
    );
}

#[test]
fn audit_ttest_informed_equivalence_and_wilcoxon() {
    // H12: JZS t-test with tiny rscale = 1e-10 and massive t = 500, n = 100k, Greater
    let r_tiny = ttest_bf_from_stat(2.0, 50, None, 1e-10, Alternative::TwoSided).unwrap();
    assert!(r_tiny.log_bf10.is_finite() && r_tiny.log_bf10.abs() < 1e-5);
    let r_big = ttest_bf_from_stat(500.0, 100_000, None, 0.707, Alternative::Greater).unwrap();
    // Exact 50-digit mpmath: 62631.7711897839
    assert!(
        (r_big.log_bf10 - 62631.7711897839).abs() / 62631.7711897839 < 1e-6,
        "JZS t=500, n=100k Greater mismatch: {}",
        r_big.log_bf10
    );

    // C12: Informed sharp/far bimodal prior InformedT(loc=20, sc=0.01, df=100) at t=0, n=5
    let r_far = informed_ttest_bf_from_stat(
        0.0,
        5,
        None,
        EffectSizePrior::InformedT {
            location: 20.0,
            scale: 0.01,
            df: 100.0,
        },
        Alternative::TwoSided,
    )
    .unwrap();
    assert!(
        r_far.log_bf10.is_finite() && r_far.log_bf10 < -10.0,
        "Sharp/far InformedT failed: {}",
        r_far.log_bf10
    );

    // C13: Equivalence t-tests across all 4 previously catastrophic failure regimes
    let eq1 = equivalence_ttest_bf_from_stat(
        0.0,
        100_000,
        None,
        -100.0,
        100.0,
        EffectSizePrior::DefaultCauchy { rscale: 0.707 },
        Alternative::TwoSided,
    )
    .unwrap();
    assert!(eq1.log_bf_in_out.is_finite() && eq1.log_bf_in_out > 1e5);

    let eq2 = equivalence_ttest_bf_from_stat(
        0.0,
        100_000,
        None,
        -0.1,
        0.1,
        EffectSizePrior::DefaultCauchy { rscale: 0.707 },
        Alternative::TwoSided,
    )
    .unwrap();
    assert!(
        (eq2.log_bf_in_out - 506.02).abs() < 1.0,
        "Equiv t=0, n=100k [-0.1,0.1]: got {}",
        eq2.log_bf_in_out
    );

    let eq3 = equivalence_ttest_bf_from_stat(
        -10.0,
        100,
        None,
        0.0,
        0.2,
        EffectSizePrior::DefaultCauchy { rscale: 0.707 },
        Alternative::Greater,
    )
    .unwrap();
    assert!(
        (eq3.log_bf_in_out - 17.476).abs() < 0.05,
        "Equiv t=-10, n=100 [0,0.2] Greater: got {}",
        eq3.log_bf_in_out
    );

    let eq4 = equivalence_ttest_bf_from_stat(
        0.5,
        50,
        None,
        5.0,
        6.0,
        EffectSizePrior::InformedNormal { mean: 0.0, sd: 0.5 },
        Alternative::TwoSided,
    )
    .unwrap();
    assert!(
        (eq4.log_bf_in_out - (-607.03)).abs() < 0.5,
        "Equiv t=0.5, n=50 [5,6] N(0,0.5): got {}",
        eq4.log_bf_in_out
    );

    // C14 & H13: Wilcoxon extreme opposite-direction one-sided stays strongly negative (no +191 reversal)
    let x_neg: Vec<f64> = (0..40).map(|i| -5.0 - (i as f64) * 0.1).collect();
    let w_res = wilcoxon_signed_rank_bf(&x_neg, 0.707, Alternative::Greater, 400, 2, 42).unwrap();
    assert!(
        w_res.log_bf10.is_finite() && w_res.log_bf10 < -2.0,
        "Wilcoxon opposite-sign Greater reversed: log_bf10={}",
        w_res.log_bf10
    );
    assert!(w_res.median >= 0.0 && w_res.ci_lower >= 0.0);
}

#[test]
fn audit_correlations_pearson_kendall_and_spearman() {
    // C15: Pearson 2F1 at default kappa=1, n=3, r=0.9999 & n=50, kappa=0.01, r=0.99
    let p1 = pearson_bf_from_stat(0.9999, 3, 1.0, Alternative::TwoSided, 0.95).unwrap();
    assert!(
        (p1.log_bf10 - 0.6710).abs() < 5e-3,
        "Pearson n=3, r=0.9999 failed: {}",
        p1.log_bf10
    );
    let p2 = pearson_bf_from_stat(0.99, 50, 0.01, Alternative::TwoSided, 0.95).unwrap();
    assert!(
        (p2.log_bf10 - 5.80).abs() < 0.05,
        "Pearson n=50, k=0.01, r=0.99 failed: {}",
        p2.log_bf10
    );

    // C16 & H14: Pearson extreme opposite-direction one-sided (no +3454 / +24843 sign reversal!)
    let p3 = pearson_bf_from_stat(0.9, 5000, 1.0, Alternative::Less, 0.95).unwrap();
    assert!(
        (p3.log_bf10 - (-8.41)).abs() < 0.05,
        "Pearson r=0.9, n=5000 Less failed: {}",
        p3.log_bf10
    );
    assert!(p3.ci_lower < p3.post_median && p3.post_median < 0.0);
    let p4 = pearson_bf_from_stat(-0.8, 50_000, 1.0, Alternative::Greater, 0.95).unwrap();
    assert!(
        (p4.log_bf10 - (-10.60)).abs() < 0.05,
        "Pearson r=-0.8, n=50k Greater failed: {}",
        p4.log_bf10
    );

    // C17: Kendall extreme opposite-direction one-sided + heavy U-shaped prior kappa=100
    let k1 = kendall_bf_from_stat(0.8, 10_000, 1.0, Alternative::Less, 0.95).unwrap();
    assert!(
        (k1.log_bf10 - (-9.35)).abs() < 0.05,
        "Kendall tau=0.8, n=10k Less failed: {}",
        k1.log_bf10
    );
    // Exact 50-digit mpmath: -4.08429322866066
    let k2 = kendall_bf_from_stat(0.0, 5, 100.0, Alternative::TwoSided, 0.95).unwrap();
    assert!(
        (k2.log_bf10 - (-4.08429322866066)).abs() < 1e-4,
        "Kendall tau=0, n=5, k=100 failed: {}",
        k2.log_bf10
    );

    // C18: Spearman Rao-Blackwellized Savage-Dickey under strong negative correlation (no +16.74 reversal)
    // and with heavy ties
    let n_sp = 50usize;
    let xs: Vec<f64> = (0..n_sp).map(|i| (i / 2) as f64).collect();
    let ys: Vec<f64> = (0..n_sp)
        .map(|i| -((i / 2) as f64) + ((i % 5) as f64) * 1.5)
        .collect();
    let sp = spearman_bf(&xs, &ys, 1.0, Alternative::Greater, 400, 2, 0.95, 42).unwrap();
    assert!(
        sp.log_bf10.is_finite() && sp.log_bf10 < -1.0,
        "Spearman negative-effect Greater reversed: log_bf10={}",
        sp.log_bf10
    );
}

#[test]
fn audit_frequencies_abtest_contingency_binomial_informed_loglinear() {
    // C19 & H15: A/B test accuracy on normal & huge N = 100k, plus shifted prior mu_psi = 40
    let pr = AbTestPrior::default();
    let ab1 = ab_test_bf(50, 100, 65, 100, &pr, 0.95).unwrap();
    assert!((ab1.log_bf10 - 0.86495).abs() < 2e-4, "ab1={}", ab1.log_bf10);
    let ab_big = ab_test_bf(20_000, 50_000, 30_000, 50_000, &pr, 0.95).unwrap();
    assert!(
        (ab_big.log_bf10 - 2008.8932).abs() < 0.05,
        "ab_big={}",
        ab_big.log_bf10
    );
    let ab_100k = ab_test_bf(20_000, 100_000, 80_000, 100_000, &pr, 0.95).unwrap();
    assert!(
        (ab_100k.log_bf10 - 38540.8377).abs() < 0.5,
        "ab_100k={}",
        ab_100k.log_bf10
    );
    let mut pr_far = AbTestPrior::default();
    pr_far.mu_psi = 40.0;
    let ab_far = ab_test_bf(10, 20, 12, 20, &pr_far, 0.95).unwrap();
    assert!(ab_far.log_bf10.is_finite() && ab_far.psi_mean > 0.0);

    // C20 & H16: 2x2 Contingency one-sided extreme tails (zero MC -inf collapse, works with posterior_samples=0)
    let ct1 = contingency_table_bf_ext(
        &[500, 10, 10, 500],
        2,
        2,
        ContingencySampling::Poisson,
        1.0,
        0,
        0.95,
        Alternative::Less,
        false,
        42,
    )
    .unwrap();
    // Exact 40-digit mpmath: -5.50525359883 (Poisson)
    assert!(
        (ct1.base.log_bf10 - (-5.50525359883)).abs() < 1e-6,
        "ct1 Less failed: {}",
        ct1.base.log_bf10
    );
    let ct2 = contingency_table_bf_ext(
        &[50_000, 10_000, 10_000, 50_000],
        2,
        2,
        ContingencySampling::IndependentMultinomialRows,
        1.0,
        0,
        0.95,
        Alternative::Less,
        false,
        42,
    )
    .unwrap();
    assert!(
        (ct2.base.log_bf10 - (-10.47)).abs() < 0.15,
        "ct2 Less failed: {}",
        ct2.base.log_bf10
    );
    // Zero-margin row under IndependentMultinomialRows still yields finite log OR
    let ct_zm = contingency_table_bf_ext(
        &[0, 0, 10, 20],
        2,
        2,
        ContingencySampling::IndependentMultinomialRows,
        1.0,
        200,
        0.95,
        Alternative::TwoSided,
        false,
        42,
    )
    .unwrap();
    assert!(ct_zm.base.log_odds_ratio.as_ref().unwrap().mean.is_finite());

    // H17: Binomial one-sided returns truncated posterior mean inside constrained support
    let b_less = binomial_bf(80, 100, 0.5, 1.0, 1.0, Alternative::Less, 0.95).unwrap();
    assert!(
        b_less.post_mean > 0.0 && b_less.post_mean <= 0.5,
        "Binomial Less post_mean outside [0, 0.5]: {}",
        b_less.post_mean
    );

    // C22 & H19: Informed multinomial partial clause rescales post_means so sum <= 1.0
    let inf_partial = informed_multinomial_bf(
        &[10, 20, 30, 40],
        &[1.0; 4],
        &["A".into(), "B".into(), "C".into(), "D".into()],
        "A < B",
        600,
        100,
        600,
        0.95,
        42,
    )
    .unwrap();
    let psum: f64 = inf_partial.post_means.iter().sum();
    assert!(
        (psum - 1.0).abs() < 0.05,
        "Partial-clause informed multinomial post_means sum corrupted: {psum} ({:?})",
        inf_partial.post_means
    );
    // Improper collapsed prior rejected cleanly
    assert!(informed_multinomial_bf(
        &[10, 20, 30],
        &[0.3, 0.3, 0.3],
        &["A".into(), "B".into(), "C".into()],
        "A = B < C",
        500,
        50,
        500,
        0.95,
        1
    )
    .is_err());

    // C21 & H18: Log-linear rejects improper SBH (d_sub=1, a=-1, b=0) & handles large counts smoothly
    assert!(loglinear_bf(
        &[10.0, 20.0],
        &[2],
        &[vec![0, 1]],
        &[vec![0]],
        LogLinearPrior::Sbh,
        -1.0,
        0.0,
        100,
        20,
        0.5,
        0.95,
        1
    )
    .is_err());
}

#[cfg(feature = "mixed")]
#[test]
fn audit_mixed_families_transforms_loo_and_diagnostics() {
    use jaspbayes_core::mixed::diagnostics::vehtari_rhat_ess;
    use jaspbayes_core::mixed::families::eval_obs;
    use jaspbayes_core::mixed::loo::compute_waic_and_loo;
    use jaspbayes_core::mixed::transforms::{decov_backward, decov_forward, DecovCache, DecovPrior};

    // C23: Probit smooth across eta = -8.0 and stable at extreme eta = -60.0
    let e_lo = eval_obs(Family::Bernoulli, Link::Probit, 1.0, 1.0, -8.0001, 1.0).unwrap();
    let e_hi = eval_obs(Family::Bernoulli, Link::Probit, 1.0, 1.0, -7.9999, 1.0).unwrap();
    let fd = (e_hi.log_lik - e_lo.log_lik) / 0.0002;
    assert!(
        (e_lo.d_eta - fd).abs() / fd.abs() < 1e-3,
        "Probit discontinuity at -8: d_eta={}, fd={fd}",
        e_lo.d_eta
    );
    let e_ext = eval_obs(Family::Bernoulli, Link::Probit, 1.0, 1.0, -60.0, 1.0).unwrap();
    assert!(
        (e_ext.d_eta - 60.01666).abs() < 1e-3,
        "Probit inverse Mills ratio at -60 failed: {}",
        e_ext.d_eta
    );

    // H20: NegativeBinomial accurate when phi >> mu
    let nb = eval_obs(Family::NegativeBinomial, Link::Log, 3.0, 1.0, 0.5, 1e12).unwrap();
    assert!(nb.log_lik.is_finite() && nb.d_aux.is_finite());

    // H21: decov forward/backward finite at large simplex & corr inputs
    let mut cache = DecovCache::new(3);
    let u = [0.0, 8.0, -8.0, 4.0, -4.0, 3.0];
    let prior = DecovPrior {
        regularization: 2.0,
        concentration: 2.5,
        shape: 1.5,
        scale: 1.0,
    };
    let lp = decov_forward(&u, 1.0, prior, &mut cache).unwrap();
    let mut grad_u = vec![0.0; u.len()];
    let grad_tl = vec![0.1; 9];
    let gd = decov_backward(1.0, prior, &cache, &grad_tl, &mut grad_u);
    assert!(lp.is_finite() && gd.is_finite() && grad_u.iter().all(|v| v.is_finite()));

    // C24 & H22: PSIS-LOO constant ll -> pareto_k = 0.0; extreme tail (diff = 800) stays finite & high k
    let ll_const = vec![vec![-2.5]; 200];
    let st_const = compute_waic_and_loo(&ll_const);
    assert!(
        st_const.pareto_k[0].abs() < 1e-12,
        "Constant ll should give k=0, got {}",
        st_const.pareto_k[0]
    );
    let mut ll_ext: Vec<Vec<f64>> = (0..200).map(|d| vec![-1.0 - (d as f64) * 0.01]).collect();
    ll_ext[199][0] = -805.0; // lw diff = 804 (previously overflowed exp_m1()!)
    let st_ext = compute_waic_and_loo(&ll_ext);
    assert!(
        st_ext.pareto_k[0].is_finite() && st_ext.pareto_k[0] > 0.7,
        "Extreme LOO tail failed: k={}",
        st_ext.pareto_k[0]
    );

    // C25 & H23: vehtari_rhat_ess flags stuck distinct chains as huge/+Inf (never 1.0) and NaN draws as NaN
    let (rh_stuck, _, _) = vehtari_rhat_ess(&[vec![1.0; 100], vec![5.0; 100]]);
    assert!(
        rh_stuck.is_infinite() || rh_stuck > 1e6,
        "Expected +Inf or huge rhat for stuck chains, got {rh_stuck}"
    );
    let (rh_nan, eb_nan, et_nan) = vehtari_rhat_ess(&[vec![1.0, f64::NAN, 2.0, 3.0]]);
    assert!(rh_nan.is_nan() && eb_nan.is_nan() && et_nan.is_nan());
}
