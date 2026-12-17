//! Golden & mathematical verification tests for Tier 1 JASP Bayesian modules:
//! - Bayesian Equivalence T-Tests (`jaspEquivalenceTTests`)
//! - Bayesian Frequencies: Binomial, Multinomial, Contingency Tables, A/B Test (`jaspFrequencies`)
//! - Bayesian Correlations: Pearson `r`, Kendall's `tau`, Spearman's `rho` (`bstats` / `jaspRegression`)
//! - Bayesian Linear & Logistic Regression / BMA (`BAS::bas.lm`, `BAS::bas.glm`)

use jaspbayes_core::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};

#[test]
fn golden_equivalence_ttest() {
    // Near-zero t = 0.2, n = 50, interval [-0.3, 0.3], default Cauchy r = sqrt(2)/2
    let res = equivalence_ttest_bf_from_stat(
        0.2,
        50,
        None,
        -0.3,
        0.3,
        EffectSizePrior::DefaultCauchy {
            rscale: std::f64::consts::FRAC_1_SQRT_2,
        },
        Alternative::TwoSided,
    )
    .unwrap();
    assert!((res.prior_prob_in + res.prior_prob_out - 1.0).abs() < 1e-12);
    assert!((res.post_prob_in + res.post_prob_out - 1.0).abs() < 1e-12);
    assert!((res.bf_in_out - res.bf_in_all / res.bf_out_all).abs() < 1e-12);
    assert!(
        res.bf_in_out > 10.0,
        "Expected strong evidence for equivalence when t=0.2, n=50; got {}",
        res.bf_in_out
    );

    // Informed normal prior & one-sided equivalence
    let res_norm = equivalence_ttest_bf_from_stat(
        0.1,
        40,
        Some(40),
        0.0,
        0.25,
        EffectSizePrior::InformedNormal { mean: 0.2, sd: 0.5 },
        Alternative::Greater,
    )
    .unwrap();
    assert!((res_norm.prior_prob_in + res_norm.prior_prob_out - 1.0).abs() < 1e-12);
    assert!((res_norm.post_prob_in + res_norm.post_prob_out - 1.0).abs() < 1e-12);
    assert!(res_norm.bf_in_out.is_finite() && res_norm.bf_in_out > 1.0);
}

#[test]
fn golden_binomial_and_multinomial() {
    // Exact Binomial: k = 7, n = 10, theta0 = 0.5, Beta(1, 1):
    // BF10 = Beta(8, 4) / (Beta(1, 1) * 0.5^10) = (7! 3! / 11!) * 1024 = 1024 / 1320 = 128 / 165
    let res = binomial_bf(7, 10, 0.5, 1.0, 1.0, Alternative::TwoSided, 0.95).unwrap();
    let expected = 128.0 / 165.0;
    assert!(
        (res.bf10 - expected).abs() < 1e-12,
        "Binomial BF10 mismatch: {} vs {}",
        res.bf10,
        expected
    );

    // Exact Multinomial: counts = [10, 20, 30], Dirichlet(1, 1, 1), uniform null (1/3, 1/3, 1/3)
    let mres = multinomial_bf(&[10, 20, 30], &[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0], 0.95).unwrap();
    assert!((mres.bf10 - 6.308943377149794).abs() < 1e-11);
    assert_eq!(mres.total_count, 60);
    let prop_sum: f64 = mres.categories.iter().map(|c| c.post_mean_prop).sum();
    assert!((prop_sum - 1.0).abs() < 1e-12);
}

#[test]
fn golden_contingency_tables_all_four_plans() {
    // Classic 2x2 table [10, 2; 3, 12]
    let counts = [10, 2, 3, 12];
    for sampling in [
        ContingencySampling::Poisson,
        ContingencySampling::JointMultinomial,
        ContingencySampling::IndependentMultinomialRows,
        ContingencySampling::IndependentMultinomialCols,
        ContingencySampling::Hypergeometric,
    ] {
        let res = contingency_table_bf(&counts, 2, 2, sampling, 1.0, 2000, 0.95, 42).unwrap();
        assert!(
            res.log_bf10.is_finite() && res.bf10 > 20.0,
            "Expected strong association for {:?}, got BF10={}",
            sampling,
            res.bf10
        );
        let lor = res.log_odds_ratio.as_ref().unwrap();
        assert!(
            lor.median > 1.5,
            "Expected positive log OR, got {}",
            lor.median
        );
    }
}

#[test]
fn golden_ab_test() {
    let prior = AbTestPrior::default();
    let res = ab_test_bf(10, 50, 25, 50, &prior, 0.95).unwrap();
    assert!(
        res.bf10 > 10.0,
        "Expected strong H1 evidence, got {}",
        res.bf10
    );
    assert!(res.bf_plus_0 > res.bf10);
    assert!(res.bf_minus_0 < 0.2);
    let sum_p: f64 = res.post_probs.iter().sum();
    assert!((sum_p - 1.0).abs() < 1e-12);
    assert!(res.psi_mean > 0.8 && res.psi_ci_lower > 0.2);
}

#[test]
fn golden_jasp_correlations_pearson_kendall_spearman() {
    // Exact JASP `jaspRegression/tests/testthat/test-correlationbayesian.R` golden values!
    let p_res =
        pearson_bf_from_stat(0.657010063712354, 100, 1.5, Alternative::TwoSided, 0.95).unwrap();
    let jasp_pearson = 71191291327.7135_f64;
    let rel_err_p = (p_res.bf10 - jasp_pearson).abs() / jasp_pearson;
    assert!(
        rel_err_p < 1e-10,
        "Pearson BF10 vs JASP golden: {} vs {} (rel_err={})",
        p_res.bf10,
        jasp_pearson,
        rel_err_p
    );

    let k_res =
        kendall_bf_from_stat(0.503030303030303, 100, 1.5, Alternative::TwoSided, 0.95).unwrap();
    let jasp_kendall = 78878934747.8062_f64;
    let rel_err_k = (k_res.bf10 - jasp_kendall).abs() / jasp_kendall;
    assert!(
        rel_err_k < 1e-10,
        "Kendall BF10 vs JASP golden: {} vs {} (rel_err={})",
        k_res.bf10,
        jasp_kendall,
        rel_err_k
    );

    // Parallel latent-normal Gibbs Spearman correlation on correlated data
    let mut rng = ChaCha8Rng::seed_from_u64(123);
    let norm = Normal::new(0.0, 1.0).unwrap();
    let n = 45usize;
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let u = norm.sample(&mut rng);
        x.push(u);
        y.push(0.75 * u + 0.66 * norm.sample(&mut rng));
    }
    let s_res = spearman_bf(&x, &y, 1.0, Alternative::TwoSided, 600, 4, 0.95, 42).unwrap();
    assert!(
        s_res.r_hat < 1.05,
        "Spearman R-hat too high: {}",
        s_res.r_hat
    );
    assert!(
        s_res.bf10 > 100.0,
        "Expected strong Spearman BF10, got {}",
        s_res.bf10
    );
    assert!(s_res.ci_lower > 0.3 && s_res.ci_upper > s_res.post_median);
}

#[test]
fn golden_bas_linear_and_logistic() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let norm = Normal::new(0.0, 1.0).unwrap();
    let n = 60usize;
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let mut x3 = Vec::with_capacity(n);
    let mut y_lin = Vec::with_capacity(n);
    let mut y_bin = Vec::with_capacity(n);

    for _ in 0..n {
        let v1 = norm.sample(&mut rng);
        let v2 = norm.sample(&mut rng);
        let v3 = norm.sample(&mut rng);
        x1.push(v1);
        x2.push(v2);
        x3.push(v3);
        y_lin.push(1.5 + 1.2 * v1 - 0.9 * v2 + 0.8 * norm.sample(&mut rng));
        let eta: f64 = -0.2 + 1.5 * v1 - 1.2 * v2;
        let p = 1.0 / (1.0 + (-eta).exp());
        y_bin.push(if norm.sample(&mut rng) < (p - 0.5) * 3.0 {
            1.0
        } else {
            0.0
        });
    }

    let names = vec!["x1".into(), "x2".into(), "x3".into()];
    let x_cols = vec![x1.clone(), x2.clone(), x3.clone()];

    // All 8 BAS linear priors
    for prior in [
        BasLinearPrior::Jzs { rscale: 0.354 },
        BasLinearPrior::GPrior { alpha: n as f64 },
        BasLinearPrior::HyperG { alpha: 3.0 },
        BasLinearPrior::HyperGN { alpha: 3.0 },
        BasLinearPrior::HyperGLaplace { alpha: 3.0 },
        BasLinearPrior::EbLocal,
        BasLinearPrior::Bic,
        BasLinearPrior::Aic,
    ] {
        let cfg = BasLinearConfig {
            prior,
            model_prior: BasModelPrior::Uniform,
            ..Default::default()
        };
        let res = bas_lm(&y_lin, &x_cols, &names, &cfg).unwrap();
        assert_eq!(res.n_models_evaluated, 8);
        assert!(res.exact);
        let sum_pp: f64 = res.models.iter().map(|m| m.post_prob).sum();
        assert!((sum_pp - 1.0).abs() < 1e-12);
        // True model x1 + x2 should be top model across all priors!
        assert_eq!(
            res.models[0].predictors,
            vec![0, 1],
            "Top linear model mismatch for {:?}",
            prior
        );
    }

    // All 8 BAS logistic priors
    for prior in [
        BasLogisticPrior::Cch {
            alpha: 1.0,
            beta: 2.0,
            s: 0.0,
        },
        BasLogisticPrior::Robust,
        BasLogisticPrior::Intrinsic,
        BasLogisticPrior::BetaPrime,
        BasLogisticPrior::GPrior { g: n as f64 },
        BasLogisticPrior::EbLocal,
        BasLogisticPrior::Bic,
        BasLogisticPrior::Aic,
    ] {
        let cfg = BasLogisticConfig {
            prior,
            model_prior: BasModelPrior::Uniform,
            ..Default::default()
        };
        let res = bas_glm_logistic(&y_bin, &x_cols, &names, &cfg).unwrap();
        assert_eq!(res.n_models_evaluated, 8);
        assert!(res.exact);
        let sum_pp: f64 = res.models.iter().map(|m| m.post_prob).sum();
        assert!((sum_pp - 1.0).abs() < 1e-12);
        assert!(res.coefficients[1].p_incl_given_data > 0.8);
        assert!(res.coefficients[2].p_incl_given_data > 0.8);
    }
}

#[test]
fn golden_informed_frequencies_and_loglinear() {
    // 1. Informed Multinomial (`debug.csv` facFive = [20, 20, 20, 20, 20])
    let counts = [20, 20, 20, 20, 20];
    let alphas = [1.0; 5];
    let names: Vec<String> = ["1", "2", "3", "4", "5"].iter().map(|s| s.to_string()).collect();

    // Strict order 1 < 2 < 3 < 4 < 5 (Classic oracle: Null=-8.882498, Enc=-15.341159, Hr~-15.3965)
    let r_strict = informed_multinomial_bf(
        &counts,
        &alphas,
        &names,
        "1 < 2 < 3 < 4 < 5",
        2000,
        200,
        5000,
        0.95,
        1,
    )
    .unwrap();
    assert!((r_strict.log_marglik_null - (-8.882497991614)).abs() < 1e-10);
    assert!((r_strict.log_marglik_encompassing - (-15.341159387149)).abs() < 1e-10);
    assert!(
        (r_strict.log_marglik - (-15.39650717144)).abs() < 0.08,
        "Informed multinomial strict mismatch: {}",
        r_strict.log_marglik
    );

    // Combined equality + inequality: 1 = 2 < 3 < 4 = 5 (Classic oracle: Hr=-12.059455)
    let r_eq_ineq = informed_multinomial_bf(
        &counts,
        &alphas,
        &names,
        "1 = 2 < 3 < 4 = 5",
        2000,
        200,
        5000,
        0.95,
        1,
    )
    .unwrap();
    assert!(
        (r_eq_ineq.log_marglik - (-12.059454880394)).abs() < 0.05,
        "Informed multinomial eq+ineq mismatch: {}",
        r_eq_ineq.log_marglik
    );

    // 2. Informed Multi-Binomial (`informed_binom.csv`: A=10/40, B=18/40, C=25/40, D=32/40; A < B < C < D)
    let b_names: Vec<String> = ["A", "B", "C", "D"].iter().map(|s| s.to_string()).collect();
    let r_binom = informed_binomial_bf(
        &[10, 18, 25, 32],
        &[40, 40, 40, 40],
        &[1.0; 4],
        &[1.0; 4],
        &b_names,
        "A < B < C < D",
        4000,
        500,
        2000,
        0.95,
        1,
    )
    .unwrap();
    assert!((r_binom.log_marglik_null - (-24.321413103816)).abs() < 1e-10);
    assert!((r_binom.log_marglik_encompassing - (-14.854288266817)).abs() < 1e-10);
    assert!(
        (r_binom.log_marglik - (-11.801905197943)).abs() < 0.08,
        "Informed binomial mismatch: {}",
        r_binom.log_marglik
    );

    // 3. Bayesian Log-Linear Regression (`debug.csv` facGender x facExperim = [29, 21, 21, 29])
    let ll = loglinear_bf(
        &[29.0, 21.0, 21.0, 29.0],
        &[2, 2],
        &[vec![0, 0, 1, 1], vec![0, 1, 0, 1]],
        &[vec![0], vec![1], vec![0, 1]],
        LogLinearPrior::Sbh,
        -1.0,
        0.0,
        4000,
        800,
        0.5,
        0.95,
        1,
    )
    .unwrap();
    assert_eq!(ll.total_models_visited, 2);
    assert!((ll.summaries[0].post_mean - 3.1977266).abs() < 0.05);
    assert!(ll.models[0].post_prob > 0.35 && ll.models[1].post_prob > 0.35);

    // 4. Contingency table one-sided support + sample export
    let ct_ext = contingency_table_bf_ext(
        &[29, 21, 21, 29],
        2,
        2,
        ContingencySampling::Poisson,
        1.0,
        4000,
        0.95,
        Alternative::Greater,
        true,
        42,
    )
    .unwrap();
    assert_eq!(ct_ext.log_or_draws.len(), 4000);
    assert_eq!(ct_ext.cramers_v_draws.len(), 4000);
    assert!(ct_ext.base.bf10 > 1.69);
}

#[test]
fn golden_phase2_audit_14_fixes() {
    // 1. BinomialTestBayesian log-space one-sided BF + truncated CI on extreme opposing data (n=1500, n=100)
    let bin_opp = binomial_bf(1400, 1500, 0.5, 1.0, 1.0, Alternative::Less, 0.95).unwrap();
    // Exact log_p_post = -676.0639 (underflows linear Beta CDF), exact log BF_{-0} = -7.1710066
    assert!(
        bin_opp.log_bf10.is_finite() && (bin_opp.log_bf10 - (-7.1710066)).abs() < 1e-4,
        "got log_bf10={}",
        bin_opp.log_bf10
    );
    assert!(bin_opp.ci_lower > 0.0 && bin_opp.ci_upper <= 0.5);
    assert!(bin_opp.ci_upper < 0.5 && (bin_opp.ci_upper - bin_opp.ci_lower) > 1e-6);

    let bin_100 = binomial_bf(80, 100, 0.5, 1.0, 1.0, Alternative::Less, 0.95).unwrap();
    assert!(bin_100.ci_lower < bin_100.ci_upper && bin_100.ci_upper <= 0.5);

    // 2. ABTestBayesian n2=0 acceptance & log-space opposing one-sided BF-0
    let ab_n0 = ab_test_bf(2, 5, 0, 0, &AbTestPrior::default(), 0.95).unwrap();
    assert!(
        (ab_n0.log_bf10 - (-0.0555076533)).abs() < 1e-6,
        "got {}",
        ab_n0.log_bf10
    );
    let ab_10 = ab_test_bf(1, 1, 0, 0, &AbTestPrior::default(), 0.95).unwrap();
    assert!(ab_10.log_bf10.abs() < 1e-8);
    let ab_00 = ab_test_bf(0, 0, 0, 0, &AbTestPrior::default(), 0.95).unwrap();
    assert!(ab_00.log_bf10.abs() < 1e-8);
    let ab_opp_r = ab_test_bf(10, 1000, 990, 1000, &AbTestPrior::default(), 0.95).unwrap();
    // Exact 2D numerical integral = -6.42072058 (R abtest::ab_test MC bridge gives -6.419 +/- 0.003)
    assert!(
        (ab_opp_r.log_bf_minus_0 - (-6.42072058)).abs() < 1e-5,
        "got {}",
        ab_opp_r.log_bf_minus_0
    );
    let ab_opp = ab_test_bf(0, 300, 290, 300, &AbTestPrior::default(), 0.95).unwrap();
    assert!(
        (ab_opp.log_bf_minus_0 - (-5.204343)).abs() < 1e-4,
        "Got {}",
        ab_opp.log_bf_minus_0
    );

    // 3. ContingencyTablesBayesian 2x2 Yates Cramer's V
    let ct_yates = contingency_table_bf_ext(
        &[30, 20, 25, 25],
        2,
        2,
        ContingencySampling::Poisson,
        1.0,
        4000,
        0.95,
        Alternative::TwoSided,
        false,
        42,
    )
    .unwrap();
    let cv = ct_yates.base.cramers_v.as_ref().unwrap();
    assert!(cv.median < 0.12 && cv.median >= 0.0);

    // 4. RegressionLogLinearBayesian SWIP & post-burn-in & Death Penalty multi-model mixing
    // Death Penalty: Victim's Race (2) x Defendant's Race (2) x Death Penalty (2)
    let dp_counts = [53.0, 414.0, 11.0, 37.0, 0.0, 16.0, 4.0, 139.0];
    let dp_ll = loglinear_bf(
        &dp_counts,
        &[2, 2, 2],
        &[
            vec![0, 0, 0, 0, 1, 1, 1, 1],
            vec![0, 0, 1, 1, 0, 0, 1, 1],
            vec![0, 1, 0, 1, 0, 1, 0, 1],
        ],
        &[
            vec![0],
            vec![1],
            vec![2],
            vec![0, 1],
            vec![0, 2],
            vec![1, 2],
            vec![0, 1, 2],
        ],
        LogLinearPrior::Sbh,
        -1.0,
        0.0,
        2000,
        400,
        0.5,
        0.95,
        1,
    )
    .unwrap();
    assert!(dp_ll.accept_rate_rj > 0.01, "RJMCMC frozen: {}", dp_ll.accept_rate_rj);
    assert!(dp_ll.total_models_visited >= 2);
    // Exact small n_samples without clamping to 100
    let small_ll = loglinear_bf(
        &[29.0, 21.0, 21.0, 29.0],
        &[2, 2],
        &[vec![0, 0, 1, 1], vec![0, 1, 0, 1]],
        &[vec![0], vec![1], vec![0, 1]],
        LogLinearPrior::Sbh,
        -1.0,
        0.0,
        30,
        5,
        0.5,
        0.95,
        1,
    )
    .unwrap();
    assert_eq!(small_ll.n_draws_kept, 25);

    // 5. InformedMultinomialTestBayesian rejects overlapping levels across '&' clauses
    let overlap_err = informed_multinomial_bf(
        &[10, 20, 30],
        &[1.0, 1.0, 1.0],
        &["1".into(), "2".into(), "3".into()],
        "1 < 3 & 2 < 3",
        500,
        100,
        500,
        0.95,
        42,
    );
    assert!(overlap_err.is_err());

    // 6. Spearman one-sided filters constrained support cleanly even when rho_s < 0
    let sx: Vec<f64> = (0..25).map(|i| i as f64).collect();
    let sy: Vec<f64> = (0..25).map(|i| (24 - i) as f64).collect();
    let sp_gt = spearman_bf(&sx, &sy, 1.0, Alternative::Greater, 500, 4, 0.95, 42).unwrap();
    assert!(sp_gt.post_median >= 0.0 && sp_gt.ci_lower >= 0.0 && sp_gt.ci_upper > sp_gt.ci_lower);

    // 7. bas_lm & bas_glm_logistic weights, groups, parents, Student-t CI
    let y_lin = vec![1.0, 2.1, 2.9, 4.2, 5.1, 6.0, 7.2, 7.9, 9.1, 10.0];
    let x1 = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let x2 = vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
    let x12: Vec<f64> = x1.iter().zip(&x2).map(|(a, b)| a * b).collect();
    let ws = vec![1.0, 2.0, 1.5, 1.0, 2.5, 1.0, 2.0, 1.5, 1.0, 2.0];
    let bas_w = bas_lm(
        &y_lin,
        &[x1.clone(), x2.clone(), x12.clone()],
        &["x1".into(), "x2".into(), "x1:x2".into()],
        &BasLinearConfig {
            weights: Some(ws),
            parents: Some(vec![vec![], vec![], vec![0, 1]]),
            ..Default::default()
        },
    )
    .unwrap();
    // Hereditary valid models: Null, {x1}, {x2}, {x1, x2}, {x1, x2, x1:x2} = 5 models
    assert_eq!(bas_w.n_models_evaluated, 5);

    let y_b = vec![0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0];
    let bg_res = bas_glm_logistic(
        &y_b,
        &[x1, x2, x12],
        &["x1".into(), "f1".into(), "f2".into()],
        &BasLogisticConfig {
            weights: Some(vec![1.0; 10]),
            groups: Some(vec![vec![0], vec![1, 2]]),
            ..Default::default()
        },
    )
    .unwrap();
    // Grouped {x1} + {f1,f2} -> 4 models instead of 8
    assert_eq!(bg_res.n_models_evaluated, 4);

    // 8. Informed t-test one-sided under extreme opposing t=-100 / t=-1000 & sequential zero-variance prefix
    let t_neg100 = informed_ttest_bf_from_stat(
        -100.0,
        20,
        None,
        EffectSizePrior::InformedT {
            location: 0.0,
            scale: 0.7071,
            df: 1.0,
        },
        Alternative::Greater,
    )
    .unwrap();
    assert!(
        t_neg100.bf10.is_finite() && (t_neg100.bf10 - 0.0441088).abs() < 5e-4,
        "Expected exact 0.04411 BF_+0 for t=-100 Greater, got {}",
        t_neg100.bf10
    );
    let t_neg1000 = informed_ttest_bf_from_stat(
        -1000.0,
        20,
        None,
        EffectSizePrior::DefaultCauchy {
            rscale: std::f64::consts::FRAC_1_SQRT_2,
        },
        Alternative::Greater,
    )
    .unwrap();
    assert!(
        t_neg1000.bf10.is_finite() && (t_neg1000.bf10 - 0.0440717).abs() < 5e-4,
        "Expected exact 0.04407 BF_+0 for t=-1000 Greater, got {}",
        t_neg1000.bf10
    );
    let curve_neg100 = informed_posterior_curve(
        -100.0,
        20,
        None,
        EffectSizePrior::InformedT {
            location: 0.0,
            scale: 0.7071,
            df: 1.0,
        },
        Alternative::Greater,
        0.95,
        100,
    )
    .unwrap();
    assert!(curve_neg100.posterior_at_zero > 0.1 && curve_neg100.ci_upper > curve_neg100.ci_lower);

    let seq = sequential_one_sample(
        &[5.0, 5.0, 6.0, 4.0, 7.0],
        0.0,
        EffectSizePrior::DefaultCauchy {
            rscale: std::f64::consts::FRAC_1_SQRT_2,
        },
        Alternative::TwoSided,
    )
    .unwrap();
    assert_eq!(seq[0], (2, 0.0));
}
