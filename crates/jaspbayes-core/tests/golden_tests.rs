use std::collections::BTreeMap;
use std::f64::consts::FRAC_1_SQRT_2;

use jaspbayes_core::design::sufficient::MaximalDesign;
use jaspbayes_core::lm::integrand::SubModelEvaluator;
use jaspbayes_core::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};

/// Golden test directly from JASP's `test-ttestbayesianonesample.R` lines 12-50:
/// n = 100, mean = -0.18874858754, sd = 1.05841360919316, r = 0.707
/// Expected BF10 from R's `BayesFactor::ttest.tstat`: 0.508160332005368
#[test]
fn golden_jasp_one_sample_ttest() {
    let n = 100usize;
    let mean = -0.18874858754_f64;
    let sd = 1.05841360919316_f64;
    let t = mean / (sd / (n as f64).sqrt());

    let res = ttest_bf_from_stat(t, n, None, 0.707, Alternative::TwoSided).unwrap();
    let expected_bf10 = 0.508160332005368;
    let rel_diff = (res.bf10 - expected_bf10).abs() / expected_bf10;
    assert!(
        rel_diff < 1e-6,
        "got {}, expected {} (rel_diff = {})",
        res.bf10,
        expected_bf10,
        rel_diff
    );
}

/// Golden test directly from JASP's `test-ttestbayesianindependentsamples.R` lines 12-70:
/// Group 0: n1 = 58, mean1 = -0.120135614827586, sd1 = 1.10575982846952
/// Group 1: n2 = 42, mean2 = -0.283499835571429, sd2 = 0.994612407217046
/// Informed Cauchy(location = 1.0, scale = 0.5), Alternative::Greater
/// Expected BF10 from JASP: 0.123678036469976
#[test]
fn golden_jasp_informed_independent_ttest() {
    let (n1, m1, sd1) = (58usize, -0.120135614827586_f64, 1.10575982846952_f64);
    let (n2, m2, sd2) = (42usize, -0.283499835571429_f64, 0.994612407217046_f64);
    let df = (n1 + n2 - 2) as f64;
    let sp2 = (((n1 - 1) as f64) * sd1 * sd1 + ((n2 - 1) as f64) * sd2 * sd2) / df;
    let se = (sp2 * (1.0 / (n1 as f64) + 1.0 / (n2 as f64))).sqrt();
    let t = (m1 - m2) / se;

    let res = informed_ttest_bf_from_stat(
        t,
        n1,
        Some(n2),
        EffectSizePrior::InformedCauchy {
            location: 1.0,
            scale: 0.5,
        },
        Alternative::Greater,
    )
    .unwrap();

    let expected_bf10 = 0.123678036469976;
    let rel_diff = (res.bf10 - expected_bf10).abs() / expected_bf10;
    assert!(
        rel_diff < 1e-5,
        "got {}, expected {} (rel_diff = {})",
        res.bf10,
        expected_bf10,
        rel_diff
    );
}

/// Exact mathematical identity (Rouder et al., 2012):
/// Two-group 1-way ANOVA `lm_bf` with `rscale_fixed = 0.5` MUST equal
/// independent two-sample `ttest_bf` with `rscale = sqrt(2) * 0.5 = 1/sqrt(2)`!
#[test]
fn identity_two_group_anova_equals_ttest() {
    let x = vec![1.2, 2.5, 1.8, 3.1, 2.2, 2.9, 1.5, 2.7, 3.0, 2.1, 1.9, 2.4];
    let y = vec![0.4, 1.1, 0.9, 1.5, 0.7, 1.3, 0.2, 1.0, 0.8, 1.4];

    let tt = independent_ttest_bf(
        &x,
        &y,
        EffectSizePrior::DefaultCauchy {
            rscale: FRAC_1_SQRT_2,
        },
        Alternative::TwoSided,
    )
    .unwrap();

    let mut all_y = x.clone();
    all_y.extend_from_slice(&y);
    let mut grp: Vec<&str> = vec!["A"; x.len()];
    grp.extend(vec!["B"; y.len()]);

    let mut dt = DataTable::new(all_y).unwrap();
    dt.add_factor("group", &grp, FactorKind::Fixed).unwrap();

    let rscales = RScaleConfig {
        rscale_fixed: 0.5,
        ..Default::default()
    };
    let lm = lm_bf(
        &dt,
        &[Term::main("group")],
        &rscales,
        &LmBfConfig::default(),
    )
    .unwrap();

    let diff = (tt.log_bf10 - lm.log_bf10).abs();
    assert!(
        diff < 1e-9,
        "2-group ANOVA log_bf10 ({}) != ttest log_bf10 ({}), diff = {}",
        lm.log_bf10,
        tt.log_bf10,
        diff
    );
}

/// Extreme t-statistic stability test (verifies log-space quadrature never overflows).
#[test]
fn extreme_tstat_no_overflow() {
    let res = ttest_bf_from_stat(50.0, 100, None, FRAC_1_SQRT_2, Alternative::TwoSided).unwrap();
    assert!(res.log_bf10.is_finite());
    assert!(
        res.log_bf10 > 150.0,
        "expected huge log_bf10, got {}",
        res.log_bf10
    );
}

/// Exact agreement between the O(S*k^3 + p_f^3) Schur-complement block-diagonal random-effects
/// fast path and the O(p^3) dense Cholesky evaluator on a Repeated Measures ANOVA with BOTH
/// random intercepts (`subject`) AND random slopes (`subject:cond`).
#[test]
fn schur_matches_dense_to_machine_precision() {
    let mut rng = ChaCha8Rng::seed_from_u64(12345);
    let norm = Normal::new(0.0, 1.0).unwrap();

    let n_subj = 30usize;
    let conds = ["C1", "C2", "C3"];
    let mut y = Vec::new();
    let mut subj = Vec::new();
    let mut cond = Vec::new();
    let mut between = Vec::new();

    for s in 0..n_subj {
        let subj_eff = norm.sample(&mut rng) * 1.5;
        let grp = if s < n_subj / 2 { "G1" } else { "G2" };
        for (ci, &c) in conds.iter().enumerate() {
            for _rep in 0..2 {
                let val = 5.0 + subj_eff + (ci as f64) * 0.6 + norm.sample(&mut rng) * 0.8;
                y.push(val);
                subj.push(format!("S{s:02}"));
                cond.push(c.to_string());
                between.push(grp.to_string());
            }
        }
    }

    let mut dt = DataTable::new(y).unwrap();
    dt.add_factor("subject", &subj, FactorKind::Random).unwrap();
    dt.add_factor("cond", &cond, FactorKind::Fixed).unwrap();
    dt.add_factor("between", &between, FactorKind::Fixed)
        .unwrap();

    let terms = vec![
        Term::main("subject"),
        Term::main("cond"),
        Term::main("between"),
        Term::interaction(&["cond", "between"]),
        Term::interaction(&["subject", "cond"]),
    ];

    let max_design = MaximalDesign::build(&dt, &terms, &RScaleConfig::default()).unwrap();
    let idx: Vec<usize> = (0..terms.len()).collect();
    let sub = max_design.slice_submodel(&idx);
    assert!(sub.schur.is_some(), "Schur fast path should be active");

    let eval = SubModelEvaluator::new(sub);
    let schur = eval.suff.schur.as_ref().unwrap();

    // Test at multiple g-vectors
    let test_us = [
        vec![0.0, -1.0, -0.5, -1.5, -0.2],
        vec![1.2, 0.3, -2.1, -0.8, 0.7],
        vec![-3.0, 2.0, 1.0, -4.0, -1.0],
    ];
    for u in &test_us {
        let v_schur = eval.eval_schur(schur, u);
        let v_dense = eval.eval_dense(u);
        let diff = (v_schur - v_dense).abs();
        assert!(
            diff < 1e-11,
            "Schur ({v_schur}) vs Dense ({v_dense}) mismatch: diff = {diff}"
        );
    }
}

/// Regression test: RM-ANCOVA combining Schur random-effects elimination AND merged Zellner
/// continuous whitening (with factor:covariate interaction) must match dense Cholesky to < 1e-11!
#[test]
fn schur_with_continuous_zellner_matches_dense() {
    let mut rng = ChaCha8Rng::seed_from_u64(54321);
    let norm = Normal::new(0.0, 1.0).unwrap();

    let n_subj = 16usize;
    let mut y = Vec::new();
    let mut subj = Vec::new();
    let mut cond = Vec::new();
    let mut cov1 = Vec::new();
    let mut cov2 = Vec::new();

    for s in 0..n_subj {
        let se = norm.sample(&mut rng) * 1.8;
        for (ci, c) in ["W1", "W2", "W3"].iter().enumerate() {
            for _ in 0..2 {
                let x1 = 4.0 + norm.sample(&mut rng) * 2.0;
                let x2 = 0.7 * x1 + norm.sample(&mut rng) * 1.0;
                y.push(8.0 + se + (ci as f64) * 0.5 + 0.4 * x1 - 0.2 * x2 + norm.sample(&mut rng));
                subj.push(format!("S{s:02}"));
                cond.push((*c).to_string());
                cov1.push(x1);
                cov2.push(x2);
            }
        }
    }

    let mut dt = DataTable::new(y).unwrap();
    dt.add_factor("subj", &subj, FactorKind::Random).unwrap();
    dt.add_factor("cond", &cond, FactorKind::Fixed).unwrap();
    dt.add_continuous("cov1", cov1).unwrap();
    dt.add_continuous("cov2", cov2).unwrap();

    let terms = vec![
        Term::main("cond"),
        Term::main("subj"),
        Term::interaction(&["subj", "cond"]),
        Term::main("cov1"),
        Term::main("cov2"),
        Term::interaction(&["cond", "cov1"]),
    ];

    let max_design = MaximalDesign::build(&dt, &terms, &RScaleConfig::default()).unwrap();
    let idx: Vec<usize> = (0..terms.len()).collect();
    let sub = max_design.slice_submodel(&idx);
    // 3 non-continuous g-blocks (cond, subj, subj:cond) + 1 merged continuous block (cov1, cov2, cond:cov1)
    assert_eq!(sub.g_block_sizes, vec![2, 16, 32, 4]);
    assert!(sub.schur.is_some());

    let eval = SubModelEvaluator::new(sub);
    let schur = eval.suff.schur.as_ref().unwrap();
    for u in [
        vec![0.0, 0.5, -1.0, -0.3],
        vec![-1.5, 1.2, -0.5, 0.8],
        vec![2.0, -0.7, 0.4, -2.1],
    ] {
        let v_schur = eval.eval_schur(schur, &u);
        let v_dense = eval.eval_dense(&u);
        let diff = (v_schur - v_dense).abs();
        assert!(
            diff < 1e-11,
            "RM-ANCOVA Schur ({v_schur}) vs Dense ({v_dense}) diff = {diff}"
        );
    }
}

/// Regression test: Shift and scale invariance (`y -> 1000 * y + 1e6`) on Mixed RM-ANOVA +
/// Random Slopes across BOTH Schur-complement and Dense Cholesky paths (zero shift cancellation!).
#[test]
fn shift_and_scale_invariance_rm_anova() {
    let mut rng = ChaCha8Rng::seed_from_u64(3333);
    let norm = Normal::new(0.0, 1.0).unwrap();

    let mut y = Vec::new();
    let mut subj = Vec::new();
    let mut w1 = Vec::new();
    let mut b1 = Vec::new();
    for s in 0..16 {
        let se = norm.sample(&mut rng) * 1.5;
        let grp = if s < 7 { "G1" } else { "G2" };
        for (wi, w) in ["W1", "W2", "W3"].iter().enumerate() {
            for _ in 0..2 {
                y.push(
                    5.0 + se
                        + if grp == "G2" { 0.6 } else { 0.0 }
                        + (wi as f64) * 0.5
                        + norm.sample(&mut rng),
                );
                subj.push(format!("S{s:02}"));
                w1.push((*w).to_string());
                b1.push(grp.to_string());
            }
        }
    }

    let y_shifted: Vec<f64> = y.iter().map(|&v| 1000.0 * v + 1_000_000.0).collect();

    let mut dt1 = DataTable::new(y).unwrap();
    dt1.add_factor("w1", &w1, FactorKind::Fixed).unwrap();
    dt1.add_factor("b1", &b1, FactorKind::Fixed).unwrap();
    dt1.add_factor("subj", &subj, FactorKind::Random).unwrap();

    let mut dt2 = DataTable::new(y_shifted).unwrap();
    dt2.add_factor("w1", &w1, FactorKind::Fixed).unwrap();
    dt2.add_factor("b1", &b1, FactorKind::Fixed).unwrap();
    dt2.add_factor("subj", &subj, FactorKind::Random).unwrap();

    let terms = vec![
        Term::main("w1"),
        Term::main("b1"),
        Term::interaction(&["w1", "b1"]),
        Term::main("subj"),
        Term::interaction(&["w1", "subj"]),
    ];
    let rscales = RScaleConfig::default();

    let d1 = MaximalDesign::build(&dt1, &terms, &rscales).unwrap();
    let d2 = MaximalDesign::build(&dt2, &terms, &rscales).unwrap();
    let idx: Vec<usize> = (0..terms.len()).collect();
    let e1 = SubModelEvaluator::new(d1.slice_submodel(&idx));
    let e2 = SubModelEvaluator::new(d2.slice_submodel(&idx));
    let s1 = e1.suff.schur.as_ref().unwrap();
    let s2 = e2.suff.schur.as_ref().unwrap();

    for u in [
        vec![0.0, 0.0, 0.0, 0.0, 0.0],
        vec![-1.0, 0.5, -0.7, 1.2, -0.3],
    ] {
        let ds = (e1.eval_schur(s1, &u) - e2.eval_schur(s2, &u)).abs();
        let dd = (e1.eval_dense(&u) - e2.eval_dense(&u)).abs();
        assert!(ds < 1e-9, "Schur shift+scale diff = {ds}");
        assert!(dd < 1e-9, "Dense shift+scale diff = {dd}");
    }

    let cfg = LmBfConfig {
        iterations: 16_000,
        seed: 42,
        ..Default::default()
    };
    let r1 = lm_bf(&dt1, &terms, &rscales, &cfg).unwrap();
    let r2 = lm_bf(&dt2, &terms, &rscales, &cfg).unwrap();
    let diff = (r1.log_bf10 - r2.log_bf10).abs();
    assert!(
        diff < 1e-6,
        "Integrated log_bf10 shift+scale diff = {diff} ({} vs {})",
        r1.log_bf10,
        r2.log_bf10
    );
}

/// Regression test: correlated regression uses a single merged Zellner g-block (exact 1D quad)
/// AND Gibbs posterior sampling un-whitens slopes back to original covariate units.
#[test]
fn correlated_regression_merged_zellner_and_gibbs_unwhitening() {
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let norm = Normal::new(0.0, 1.0).unwrap();
    let n = 120usize;
    let mut x1 = Vec::with_capacity(n);
    let mut x2 = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let z = norm.sample(&mut rng);
        let v1 = 5.0 + 2.0 * z + norm.sample(&mut rng);
        let v2 = -2.0 + 1.5 * z + norm.sample(&mut rng);
        x1.push(v1);
        x2.push(v2);
        y.push(3.0 + 1.2 * v1 - 0.8 * v2 + norm.sample(&mut rng) * 1.0);
    }

    let mut dt = DataTable::new(y).unwrap();
    dt.add_continuous("x1", x1).unwrap();
    dt.add_continuous("x2", x2).unwrap();
    let terms = vec![Term::main("x1"), Term::main("x2")];
    let rscales = RScaleConfig::default();

    let res = lm_bf(&dt, &terms, &rscales, &LmBfConfig::default()).unwrap();
    assert_eq!(res.backend, "eigen-1d-quad");
    assert!(res.log_bf10 > 20.0);

    let design = MaximalDesign::build(&dt, &terms, &rscales).unwrap();
    let post = sample_posterior(&design, &[0, 1], 4000, 4, 0.95, 42).unwrap();
    let b1 = post.summaries.iter().find(|s| s.name == "x1").unwrap();
    let b2 = post.summaries.iter().find(|s| s.name == "x2").unwrap();
    assert!((b1.mean - 1.2).abs() < 0.25, "x1 mean = {}", b1.mean);
    assert!((b2.mean - (-0.8)).abs() < 0.25, "x2 mean = {}", b2.mean);
}

/// Regression test: `rscale_effects` lookup is order-insensitive on interaction components
/// (so `"w1:subj"` and `"subj:w1"` produce identical Bayes factors).
#[test]
fn order_insensitive_rscale_effects() {
    let mut rng = ChaCha8Rng::seed_from_u64(888);
    let norm = Normal::new(0.0, 1.0).unwrap();
    let mut y = Vec::new();
    let mut w1 = Vec::new();
    let mut subj = Vec::new();
    for s in 0..10 {
        let se = norm.sample(&mut rng);
        for (wi, w) in ["A", "B", "C"].iter().enumerate() {
            for _ in 0..2 {
                y.push(se + (wi as f64) * 0.5 + norm.sample(&mut rng));
                w1.push((*w).to_string());
                subj.push(format!("S{s:02}"));
            }
        }
    }
    let mut dt = DataTable::new(y).unwrap();
    dt.add_factor("w1", &w1, FactorKind::Fixed).unwrap();
    dt.add_factor("subj", &subj, FactorKind::Random).unwrap();
    let terms = vec![
        Term::main("w1"),
        Term::main("subj"),
        Term::interaction(&["w1", "subj"]),
    ];

    let mut m1 = BTreeMap::new();
    m1.insert("w1:subj".to_string(), 0.35);
    let mut m2 = BTreeMap::new();
    m2.insert("subj:w1".to_string(), 0.35);

    let r1 = lm_bf(
        &dt,
        &terms,
        &RScaleConfig {
            rscale_effects: m1,
            ..Default::default()
        },
        &LmBfConfig::default(),
    )
    .unwrap();
    let r2 = lm_bf(
        &dt,
        &terms,
        &RScaleConfig {
            rscale_effects: m2,
            ..Default::default()
        },
        &LmBfConfig::default(),
    )
    .unwrap();
    assert!((r1.log_bf10 - r2.log_bf10).abs() < 1e-12);
}

/// Regression test: log-space `BF_M` and `BF_incl` remain finite and accurate even when
/// `log_bf10 > 100` (where linear `1 - P(incl|data)` would underflow to 0 and yield NaN).
#[test]
fn log_space_bf_incl_no_cancellation() {
    let mut rng = ChaCha8Rng::seed_from_u64(314);
    let norm = Normal::new(0.0, 1.0).unwrap();
    let mut y = Vec::new();
    let mut fa = Vec::new();
    let mut fb = Vec::new();
    for ai in 0..2 {
        for bi in 0..2 {
            for _ in 0..40 {
                // Huge effect of A (+8.0), tiny effect of B
                y.push((ai as f64) * 8.0 + (bi as f64) * 0.2 + norm.sample(&mut rng));
                fa.push(format!("A{ai}"));
                fb.push(format!("B{bi}"));
            }
        }
    }
    let mut dt = DataTable::new(y).unwrap();
    dt.add_factor("A", &fa, FactorKind::Fixed).unwrap();
    dt.add_factor("B", &fb, FactorKind::Fixed).unwrap();
    let terms = vec![
        Term::main("A"),
        Term::main("B"),
        Term::interaction(&["A", "B"]),
    ];
    let res = anova_bf(
        &dt,
        &terms,
        &[false, false, false],
        &RScaleConfig::default(),
        &AnovaConfig::default(),
    )
    .unwrap();
    let eff_a = res
        .effects_all_models
        .iter()
        .find(|e| e.effect == "A")
        .unwrap();
    assert!(
        eff_a.bf_incl.is_finite() && eff_a.bf_incl > 1e50,
        "expected huge finite BF_incl for A, got {}",
        eff_a.bf_incl
    );
}

/// End-to-end 2x2 factorial Bayesian ANOVA + Analysis of Effects + Post-hoc + Gibbs posterior.
#[test]
fn factorial_anova_and_gibbs_recovery() {
    let mut rng = ChaCha8Rng::seed_from_u64(999);
    let norm = Normal::new(0.0, 1.0).unwrap();

    // Strong effect of factor A (+2.0), zero effect of factor B, zero interaction
    let mut y = Vec::new();
    let mut fa = Vec::new();
    let mut fb = Vec::new();
    for a in ["A1", "A2", "A3"] {
        let eff_a = match a {
            "A1" => -1.0,
            "A2" => 0.0,
            _ => 1.0,
        };
        for b in ["B1", "B2"] {
            for _ in 0..20 {
                y.push(10.0 + eff_a + norm.sample(&mut rng));
                fa.push(a);
                fb.push(b);
            }
        }
    }

    let mut dt = DataTable::new(y).unwrap();
    dt.add_factor("A", &fa, FactorKind::Fixed).unwrap();
    dt.add_factor("B", &fb, FactorKind::Fixed).unwrap();

    let terms = vec![
        Term::main("A"),
        Term::main("B"),
        Term::interaction(&["A", "B"]),
    ];
    let nuisance = vec![false, false, false];
    let res = anova_bf(
        &dt,
        &terms,
        &nuisance,
        &RScaleConfig::default(),
        &AnovaConfig::default(),
    )
    .unwrap();

    // 2-way ANOVA with marginality has exactly 5 models: Null, A, B, A+B, A+B+A:B
    assert_eq!(res.models.len(), 5);
    // Top model should be "A" alone!
    assert_eq!(res.models[0].label, "A");
    assert!(res.models[0].bf10 > 1e5, "expected huge BF10 for A");

    // Inclusion BF for A should be huge; for B and A:B should be < 1
    let eff_a = res
        .effects_matched_models
        .iter()
        .find(|e| e.effect == "A")
        .unwrap();
    let eff_b = res
        .effects_matched_models
        .iter()
        .find(|e| e.effect == "B")
        .unwrap();
    assert!(eff_a.bf_incl > 1e5);
    assert!(eff_b.bf_incl < 1.0);

    // Post-hoc on A
    let ph = post_hoc_comparisons(&dt, "A", false, true, FRAC_1_SQRT_2).unwrap();
    assert_eq!(ph.len(), 3);
    assert!(ph.iter().all(|r| r.bf10_uncorrected > 10.0));

    // Gibbs posterior on full model recovers grand mean ~10 and A levels ~ -1, 0, +1
    let design = MaximalDesign::build(&dt, &terms, &RScaleConfig::default()).unwrap();
    let post = sample_posterior(&design, &[0], 4000, 4, 0.95, 42).unwrap();
    let mu = post.summaries.iter().find(|s| s.name == "mu").unwrap();
    assert!((mu.mean - 10.0).abs() < 0.3, "mu mean = {}", mu.mean);
    let a1 = post.summaries.iter().find(|s| s.name == "A-A1").unwrap();
    let a3 = post.summaries.iter().find(|s| s.name == "A-A3").unwrap();
    assert!((a1.mean - (-1.0)).abs() < 0.35, "A1 mean = {}", a1.mean);
    assert!((a3.mean - 1.0).abs() < 0.35, "A3 mean = {}", a3.mean);
}

/// Parallel Bayesian Mann-Whitney & Wilcoxon signed-rank sanity check.
#[test]
fn wilcoxon_and_mann_whitney_work() {
    let mut rng = ChaCha8Rng::seed_from_u64(77);
    let n0 = Normal::new(0.0, 1.0).unwrap();
    let n1 = Normal::new(0.9, 1.0).unwrap();
    let x: Vec<f64> = (0..30).map(|_| n1.sample(&mut rng)).collect();
    let y: Vec<f64> = (0..30).map(|_| n0.sample(&mut rng)).collect();

    let mw = mann_whitney_bf(&x, &y, FRAC_1_SQRT_2, Alternative::TwoSided, 400, 4, 42).unwrap();
    assert!(
        mw.bf10 > 5.0,
        "expected strong evidence, got BF10 = {}",
        mw.bf10
    );
    assert!(mw.r_hat < 1.1, "expected converged Rhat, got {}", mw.r_hat);

    let ws = wilcoxon_signed_rank_bf(&x, FRAC_1_SQRT_2, Alternative::TwoSided, 400, 4, 42).unwrap();
    assert!(
        ws.bf10 > 5.0,
        "expected strong evidence, got BF10 = {}",
        ws.bf10
    );
    assert!(ws.r_hat < 1.1, "expected converged Rhat, got {}", ws.r_hat);
}

/// Savage-Dickey density ratio identity: `prior_at_zero / posterior_at_zero == BF10`
/// across default Cauchy, informed Cauchy, Student-t, and Normal priors for both
/// two-sided and one-sided alternatives, plus credible interval ordering and normalization.
#[test]
fn posterior_curve_savage_dickey_and_normalization() {
    let priors = [
        EffectSizePrior::DefaultCauchy {
            rscale: FRAC_1_SQRT_2,
        },
        EffectSizePrior::InformedCauchy {
            location: 0.5,
            scale: 0.7,
        },
        EffectSizePrior::InformedT {
            location: 0.3,
            scale: 0.6,
            df: 3.0,
        },
        EffectSizePrior::InformedNormal { mean: 0.2, sd: 0.8 },
    ];
    let alts = [Alternative::TwoSided, Alternative::Greater, Alternative::Less];

    for prior in priors {
        for alt in alts {
            let bf = match prior {
                EffectSizePrior::DefaultCauchy { rscale } => {
                    ttest_bf_from_stat(2.1, 25, Some(28), rscale, alt).unwrap()
                }
                other => informed_ttest_bf_from_stat(2.1, 25, Some(28), other, alt).unwrap(),
            };
            let curve =
                ttest_posterior_curve(2.1, 25, Some(28), prior, alt, 0.95, 200).unwrap();

            assert_eq!(curve.x.len(), 200);
            assert_eq!(curve.prior_density.len(), 200);
            assert_eq!(curve.posterior_density.len(), 200);
            assert!(
                curve.ci_lower < curve.median && curve.median < curve.ci_upper,
                "invalid CI ordering for {prior:?} / {alt:?}: {} < {} < {}",
                curve.ci_lower,
                curve.median,
                curve.ci_upper
            );

            match alt {
                Alternative::Greater => {
                    assert!(curve.ci_lower >= 0.0);
                    assert!(curve.x[0] >= 0.0);
                }
                Alternative::Less => {
                    assert!(curve.ci_upper <= 0.0);
                    assert!(*curve.x.last().unwrap() <= 0.0);
                }
                Alternative::TwoSided => {}
            }

            let sd_bf10 = curve.prior_at_zero / curve.posterior_at_zero;
            let rel_err = (sd_bf10 - bf.bf10).abs() / bf.bf10.max(1e-12);
            assert!(
                rel_err < 1e-6,
                "Savage-Dickey mismatch for {prior:?} / {alt:?}: prior(0)/post(0) = {sd_bf10}, BF10 = {} (rel_err = {rel_err})",
                bf.bf10
            );

            // Trapezoidal integral of posterior density over plotting window should be close to 1
            let mut area = 0.0;
            for i in 0..(curve.x.len() - 1) {
                let dx = curve.x[i + 1] - curve.x[i];
                area += 0.5 * (curve.posterior_density[i] + curve.posterior_density[i + 1]) * dx;
            }
            assert!(
                (area - 1.0).abs() < 1e-2,
                "posterior density integral {area} not close to 1 for {prior:?} / {alt:?}"
            );
        }
    }
}
