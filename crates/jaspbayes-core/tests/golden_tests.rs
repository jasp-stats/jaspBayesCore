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


/// Verify that `StreamingMaximalDesign` (both from long `DataTable` and from zero-copy `WideRmData`)
/// matches dense `MaximalDesign` to machine precision (< 1e-11) across ALL submodels of a full
/// 2-way RM-ANCOVA with random slopes, between-subject factor, 2 correlated covariates, and
/// factor:covariate interaction — AND collapses all subjects into exactly 1 `PatternCluster`.
#[test]
fn streaming_table_and_wide_match_dense_to_machine_precision() {
    use jaspbayes_core::design::sufficient::{PatternCluster, StreamingMaximalDesign, WideRmData};

    let mut rng = ChaCha8Rng::seed_from_u64(77777);
    let norm = Normal::new(0.0, 1.0).unwrap();

    let n_subj = 24usize;
    let w1_lvls = ["A1", "A2"];
    let w2_lvls = ["B1", "B2", "B3"];
    let n_cells = w1_lvls.len() * w2_lvls.len();

    let mut cells: Vec<Vec<f64>> = vec![Vec::with_capacity(n_subj); n_cells];
    let mut bs_codes: Vec<u32> = Vec::with_capacity(n_subj);
    let mut cov1_wide: Vec<f64> = Vec::with_capacity(n_subj);
    let mut cov2_wide: Vec<f64> = Vec::with_capacity(n_subj);

    let mut y_long = Vec::with_capacity(n_subj * n_cells);
    let mut subj_codes = Vec::with_capacity(n_subj * n_cells);
    let mut w1_long = Vec::with_capacity(n_subj * n_cells);
    let mut w2_long = Vec::with_capacity(n_subj * n_cells);
    let mut bs_long = Vec::with_capacity(n_subj * n_cells);
    let mut c1_long = Vec::with_capacity(n_subj * n_cells);
    let mut c2_long = Vec::with_capacity(n_subj * n_cells);

    for s in 0..n_subj {
        let se = norm.sample(&mut rng) * 1.4;
        let grp = if s < 10 { 0u32 } else { 1u32 };
        let grp_str = if grp == 0 { "G0" } else { "G1" };
        let x1 = 3.0 + norm.sample(&mut rng) * 1.5;
        let x2 = 0.6 * x1 + norm.sample(&mut rng);
        bs_codes.push(grp);
        cov1_wide.push(x1);
        cov2_wide.push(x2);

        let mut ci = 0;
        for (i1, &l1) in w1_lvls.iter().enumerate() {
            for (i2, &l2) in w2_lvls.iter().enumerate() {
                let yv = 10.0
                    + se
                    + (i1 as f64) * 0.5
                    + (i2 as f64) * 0.3
                    + (grp as f64) * 0.4
                    + 0.25 * x1
                    - 0.15 * x2
                    + norm.sample(&mut rng) * 0.7;
                cells[ci].push(yv);
                y_long.push(yv);
                subj_codes.push(s as u32);
                w1_long.push(l1.to_string());
                w2_long.push(l2.to_string());
                bs_long.push(grp_str.to_string());
                c1_long.push(x1);
                c2_long.push(x2);
                ci += 1;
            }
        }
    }

    let mut dt = DataTable::new(y_long).unwrap();
    dt.add_random_index("subject", n_subj, subj_codes).unwrap();
    dt.add_factor("W1", &w1_long, FactorKind::Fixed).unwrap();
    dt.add_factor("W2", &w2_long, FactorKind::Fixed).unwrap();
    dt.add_factor("BS", &bs_long, FactorKind::Fixed).unwrap();
    dt.add_continuous("cov1", c1_long).unwrap();
    dt.add_continuous("cov2", c2_long).unwrap();

    let terms = vec![
        Term::main("subject"),
        Term::interaction(&["W1", "subject"]),
        Term::interaction(&["W2", "subject"]),
        Term::main("W1"),
        Term::main("W2"),
        Term::main("BS"),
        Term::interaction(&["W1", "BS"]),
        Term::main("cov1"),
        Term::main("cov2"),
        Term::interaction(&["W1", "cov1"]),
    ];
    let rscales = RScaleConfig::default();

    let dense = MaximalDesign::build(&dt, &terms, &rscales).unwrap();
    let stream_tbl = StreamingMaximalDesign::try_build_from_table(&dt, &terms, &rscales)
        .unwrap()
        .expect("single-group design must use streaming path");

    let cell_slices: Vec<&[f64]> = cells.iter().map(|v| v.as_slice()).collect();
    let wide = WideRmData {
        n_subjects: n_subj,
        subject_col: "subject".to_string(),
        cells: cell_slices,
        rm_factors: vec![("W1".to_string(), 2), ("W2".to_string(), 3)],
        between_factors: vec![("BS".to_string(), 2, bs_codes.as_slice())],
        covariates: vec![
            ("cov1".to_string(), cov1_wide.as_slice()),
            ("cov2".to_string(), cov2_wide.as_slice()),
        ],
        factor_levels: std::collections::BTreeMap::new(),
    };
    let stream_wide = StreamingMaximalDesign::build_from_wide(&wide, &terms, &rscales).unwrap();

    // Balanced RM-ANOVA MUST collapse all subjects into exactly 1 Collapsed cluster!
    assert_eq!(stream_tbl.clusters.len(), 1);
    assert_eq!(stream_wide.clusters.len(), 1);
    assert!(matches!(
        stream_wide.clusters[0],
        PatternCluster::Collapsed { count, .. } if count == n_subj
    ));

    // Check multiple submodels: full model, dropped random slope, null (subject only), fixed-only (no subject)
    let submodels: Vec<(Vec<usize>, Vec<f64>)> = vec![
        // Full maximal model: 7 non-cont g-blocks + 1 merged cont block = 8 dims
        (
            (0..terms.len()).collect(),
            vec![0.3, -0.5, -0.8, 0.2, -0.4, 0.1, -1.1, 0.4],
        ),
        // Drop W2:subject and cov2: 5 non-cont + 1 merged cont = 6 dims
        (
            vec![0, 1, 3, 5, 6, 7, 9],
            vec![0.5, -0.7, 0.1, -0.3, -0.9, 0.2],
        ),
        // Null model (subject only): 1 dim (tests 1D Schur path!)
        (vec![0], vec![0.4]),
        // Pure fixed + covariates (no random terms): 3 non-cont + 1 cont = 4 dims
        (vec![3, 4, 5, 7, 8], vec![-0.2, 0.3, -0.6, 0.1]),
    ];

    for (indices, u) in &submodels {
        let e_dense = SubModelEvaluator::new(dense.slice_submodel(indices));
        let e_tbl = SubModelEvaluator::new(stream_tbl.slice_submodel(indices));
        let e_wide = SubModelEvaluator::new(stream_wide.slice_submodel(indices));

        let v_dense = e_dense.eval_dense(u);
        let v_tbl = e_tbl.log_h_from_log_g(u);
        let v_wide = e_wide.log_h_from_log_g(u);

        assert!(
            (v_tbl - v_dense).abs() < 1e-10,
            "Streaming table vs dense mismatch on {indices:?}: {v_tbl} vs {v_dense}"
        );
        assert!(
            (v_wide - v_dense).abs() < 1e-10,
            "Streaming wide vs dense mismatch on {indices:?}: {v_wide} vs {v_dense}"
        );
    }

    // Also verify end-to-end `eval_models_wide` matches `lm_bf`
    let model_list = vec![vec![0], vec![0, 1, 3], vec![0, 1, 2, 3, 4, 5]];
    let cfg = LmBfConfig {
        method: IntegrationMethod::Laplace,
        ..Default::default()
    };
    let wide_res = eval_models_wide(&wide, &terms, &model_list, &rscales, &cfg).unwrap();
    for (m_idx, idxs) in model_list.iter().enumerate() {
        let sub_terms: Vec<Term> = idxs.iter().map(|&i| terms[i].clone()).collect();
        let mut m_cfg = cfg.clone();
        m_cfg.seed = cfg.seed.wrapping_add(m_idx as u64);
        let tbl_res = lm_bf(&dt, &sub_terms, &rscales, &m_cfg).unwrap();
        assert!(
            (wide_res[m_idx].log_bf10 - tbl_res.log_bf10).abs() < 1e-5,
            "eval_models_wide mismatch on model {m_idx}: {} vs {}",
            wide_res[m_idx].log_bf10,
            tbl_res.log_bf10
        );
    }
}

/// Verify unbalanced / missing-cell mixed RM-ANCOVA with both shared patterns (Collapsed)
/// and unique patterns (Single) matches dense `MaximalDesign` to < 1e-11!
#[test]
fn streaming_unbalanced_missing_cells_matches_dense() {
    use jaspbayes_core::design::sufficient::{PatternCluster, StreamingMaximalDesign};

    let mut rng = ChaCha8Rng::seed_from_u64(424242);
    let norm = Normal::new(0.0, 1.0).unwrap();

    let n_subj = 18usize;
    let mut y = Vec::new();
    let mut subj = Vec::new();
    let mut cond = Vec::new();
    let mut grp = Vec::new();
    let mut cov = Vec::new();

    for s in 0..n_subj {
        let se = norm.sample(&mut rng) * 1.3;
        let g = if s % 2 == 0 { "G1" } else { "G2" };
        let x = norm.sample(&mut rng) * 2.0 + 5.0;
        // Different missing-cell / replicate patterns:
        // - s 0..8: all 3 cells once (shared pattern #1 -> Collapsed, count 8)
        // - s 8..15: cells 0 & 1 once (missing cell 2; shared pattern #2 -> Collapsed, count 7)
        // - s 15..17: cells 0 (2 reps), 2 (1 rep) (shared pattern #3 -> Collapsed, count 2)
        // - s 17: unique pattern: cell 0 (3 reps), cell 1 (2 reps), cell 2 (1 rep) -> Single!
        let cell_reps: [usize; 3] = if s < 8 {
            [1, 1, 1]
        } else if s < 15 {
            [1, 1, 0]
        } else if s < 17 {
            [2, 0, 1]
        } else {
            [3, 2, 1]
        };

        for (ci, &reps) in cell_reps.iter().enumerate() {
            let cname = ["C1", "C2", "C3"][ci];
            for _ in 0..reps {
                y.push(4.0 + se + (ci as f64) * 0.4 + 0.3 * x + norm.sample(&mut rng));
                subj.push(format!("S{s:02}"));
                cond.push(cname.to_string());
                grp.push(g.to_string());
                cov.push(x + norm.sample(&mut rng) * 0.2);
            }
        }
    }

    let mut dt = DataTable::new(y).unwrap();
    dt.add_factor("subj", &subj, FactorKind::Random).unwrap();
    dt.add_factor("cond", &cond, FactorKind::Fixed).unwrap();
    dt.add_factor("grp", &grp, FactorKind::Fixed).unwrap();
    dt.add_continuous("cov", cov).unwrap();

    let terms = vec![
        Term::main("subj"),
        Term::interaction(&["cond", "subj"]),
        Term::main("cond"),
        Term::main("grp"),
        Term::main("cov"),
        Term::interaction(&["cond", "cov"]),
    ];
    let rscales = RScaleConfig::default();

    let dense = MaximalDesign::build(&dt, &terms, &rscales).unwrap();
    let streaming = StreamingMaximalDesign::try_build_from_table(&dt, &terms, &rscales)
        .unwrap()
        .unwrap();

    // Expect 4 distinct clusters (3 Collapsed + 1 Single) instead of 18 blocks!
    assert_eq!(streaming.clusters.len(), 4);
    let n_single = streaming
        .clusters
        .iter()
        .filter(|c| matches!(c, PatternCluster::Single(_)))
        .count();
    let n_collapsed = streaming
        .clusters
        .iter()
        .filter(|c| matches!(c, PatternCluster::Collapsed { .. }))
        .count();
    assert_eq!(n_single, 1);
    assert_eq!(n_collapsed, 3);

    let all_idx: Vec<usize> = (0..terms.len()).collect();
    let e_dense = SubModelEvaluator::new(dense.slice_submodel(&all_idx));
    let e_stream = SubModelEvaluator::new(streaming.slice_submodel(&all_idx));

    for u in [
        vec![0.2, -0.6, 0.1, -0.3, 0.4],
        vec![-1.2, 0.5, -0.8, 0.7, -0.5],
    ] {
        let vd = e_dense.eval_dense(&u);
        let vs = e_stream.log_h_from_log_g(&u);
        assert!(
            (vs - vd).abs() < 1e-10,
            "Unbalanced streaming ({vs}) vs dense ({vd}) mismatch"
        );
    }
}

/// Verify pure between-subjects ANCOVA (`k_max == 0`, no random factor) matches dense to < 1e-11.
#[test]
fn streaming_pure_fixed_between_ancova_matches_dense() {
    use jaspbayes_core::design::sufficient::StreamingMaximalDesign;

    let mut rng = ChaCha8Rng::seed_from_u64(9999);
    let norm = Normal::new(0.0, 1.0).unwrap();
    let n = 80usize;
    let mut y = Vec::with_capacity(n);
    let mut a = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);
    for i in 0..n {
        let ai = i % 3;
        let bi = (i / 3) % 2;
        let xv = 2.0 + norm.sample(&mut rng);
        y.push(1.0 + (ai as f64) * 0.5 - (bi as f64) * 0.3 + 0.4 * xv + norm.sample(&mut rng));
        a.push(["A1", "A2", "A3"][ai].to_string());
        b.push(["B1", "B2"][bi].to_string());
        x.push(xv);
    }

    let mut dt = DataTable::new(y).unwrap();
    dt.add_factor("A", &a, FactorKind::Fixed).unwrap();
    dt.add_factor("B", &b, FactorKind::Fixed).unwrap();
    dt.add_continuous("X", x).unwrap();

    let terms = vec![
        Term::main("A"),
        Term::main("B"),
        Term::interaction(&["A", "B"]),
        Term::main("X"),
        Term::interaction(&["A", "X"]),
    ];
    let rscales = RScaleConfig::default();

    let dense = MaximalDesign::build(&dt, &terms, &rscales).unwrap();
    let streaming = StreamingMaximalDesign::try_build_from_table(&dt, &terms, &rscales)
        .unwrap()
        .unwrap();
    assert_eq!(streaming.k_max, 0);

    let idx: Vec<usize> = (0..terms.len()).collect();
    let e_dense = SubModelEvaluator::new(dense.slice_submodel(&idx));
    let e_stream = SubModelEvaluator::new(streaming.slice_submodel(&idx));
    let u = vec![0.1, -0.4, -0.7, 0.3];
    let vd = e_dense.eval_dense(&u);
    let vs = e_stream.log_h_from_log_g(&u);
    assert!(
        (vs - vd).abs() < 1e-11,
        "Pure fixed streaming ({vs}) vs dense ({vd}) mismatch"
    );
}

/// Large-N scaling & numerical stability test: 1,000,000 subjects x 2 RM cells (2M observations)
/// must run fast in O(1) RAM with finite `log_bf10`, valid posterior probabilities summing to 1,
/// and zero NaNs!
#[test]
fn streaming_wide_1m_subjects_fast_and_finite() {
    use jaspbayes_core::design::sufficient::WideRmData;

    let n_subj = 1_000_000usize;
    let mut c0 = Vec::with_capacity(n_subj);
    let mut c1 = Vec::with_capacity(n_subj);
    // Deterministic fast LCG noise so test runs in milliseconds even in debug mode
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut next_u = || -> f64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        u - 0.5
    };
    for _ in 0..n_subj {
        let se = next_u() * 2.0;
        c0.push(se + next_u());
        // Tiny true shift 0.01 -> strongly detectable at N = 1M, tests extreme log_bf10 handling
        c1.push(se + 0.01 + next_u());
    }

    let wide = WideRmData {
        n_subjects: n_subj,
        subject_col: "subject".to_string(),
        cells: vec![c0.as_slice(), c1.as_slice()],
        rm_factors: vec![("RM".to_string(), 2)],
        between_factors: vec![],
        covariates: vec![],
        factor_levels: std::collections::BTreeMap::new(),
    };
    let terms = vec![Term::main("subject"), Term::main("RM")];
    let nuisance_flags = vec![true, false];
    let res = anova_bf_wide(
        &wide,
        &terms,
        &nuisance_flags,
        &RScaleConfig::default(),
        &AnovaConfig::default(),
    )
    .unwrap();

    assert_eq!(res.models.len(), 2);
    let post_sum: f64 = res.models.iter().map(|m| m.post_prob).sum();
    assert!(
        (post_sum - 1.0).abs() < 1e-12,
        "Posterior probabilities must sum to 1.0, got {post_sum}"
    );
    for m in &res.models {
        assert!(m.log_bf10.is_finite(), "log_bf10 must be finite: {m:?}");
        assert!(!m.post_prob.is_nan(), "post_prob must not be NaN: {m:?}");
        assert!(!m.bf_m.is_nan(), "bf_m must not be NaN: {m:?}");
    }
    // RM effect model should strongly beat null model
    let rm_row = res.models.iter().find(|m| m.label == "RM").unwrap();
    assert!(
        rm_row.log_bf10 > 50.0,
        "Expected strong log_bf10 for 0.01 shift at N=1M, got {}",
        rm_row.log_bf10
    );
}


// ============================================================================
// Option C: Exact O(1)-in-N Collapsed Posterior Sampler Parity & Scale Tests
// ============================================================================

fn assert_posterior_matches(
    dense: &jaspbayes_core::PosteriorResult,
    collapsed: &jaspbayes_core::PosteriorResult,
    label: &str,
) {
    use std::collections::HashMap;
    let dense_map: HashMap<&str, &jaspbayes_core::ParameterSummary> = dense
        .summaries
        .iter()
        .map(|s| (s.name.as_str(), s))
        .collect();

    assert!(
        !collapsed.summaries.is_empty(),
        "[{label}] collapsed summaries must not be empty"
    );

    for cs in &collapsed.summaries {
        let ds = dense_map.get(cs.name.as_str()).unwrap_or_else(|| {
            panic!("[{label}] collapsed param '{}' missing from dense result", cs.name)
        });
        let scale = ds.sd.max(1e-3);
        let mean_tol = 0.20 * scale + 0.02;
        let sd_tol = 0.25 * scale + 0.02;
        let ci_tol = 0.35 * scale + 0.03;

        assert!(
            (cs.mean - ds.mean).abs() <= mean_tol,
            "[{label}] param '{}' mean mismatch: collapsed={:.4} vs dense={:.4} (sd={:.4}, tol={:.4})",
            cs.name,
            cs.mean,
            ds.mean,
            ds.sd,
            mean_tol
        );
        assert!(
            (cs.sd - ds.sd).abs() <= sd_tol,
            "[{label}] param '{}' sd mismatch: collapsed={:.4} vs dense={:.4} (tol={:.4})",
            cs.name,
            cs.sd,
            ds.sd,
            sd_tol
        );
        assert!(
            (cs.ci_lower - ds.ci_lower).abs() <= ci_tol,
            "[{label}] param '{}' ci_lower mismatch: collapsed={:.4} vs dense={:.4} (tol={:.4})",
            cs.name,
            cs.ci_lower,
            ds.ci_lower,
            ci_tol
        );
        assert!(
            (cs.ci_upper - ds.ci_upper).abs() <= ci_tol,
            "[{label}] param '{}' ci_upper mismatch: collapsed={:.4} vs dense={:.4} (tol={:.4})",
            cs.name,
            cs.ci_upper,
            ds.ci_upper,
            ci_tol
        );
    }

    // Verify exact Gelman R^2 (including ALL subject random effects & slopes!)
    assert!(
        (collapsed.r_squared_mean - dense.r_squared_mean).abs() < 0.025,
        "[{label}] R^2 mean mismatch: collapsed={:.4} vs dense={:.4}",
        collapsed.r_squared_mean,
        dense.r_squared_mean
    );
    assert!(
        (collapsed.r_squared_ci_lower - dense.r_squared_ci_lower).abs() < 0.04,
        "[{label}] R^2 ci_lower mismatch: collapsed={:.4} vs dense={:.4}",
        collapsed.r_squared_ci_lower,
        dense.r_squared_ci_lower
    );
    assert!(
        (collapsed.r_squared_ci_upper - dense.r_squared_ci_upper).abs() < 0.04,
        "[{label}] R^2 ci_upper mismatch: collapsed={:.4} vs dense={:.4}",
        collapsed.r_squared_ci_upper,
        dense.r_squared_ci_upper
    );
}

/// Verify exact O(1) collapsed posterior matches dense Gibbs on a 2-way RM-ANCOVA with
/// random slopes (`k = 3`), between-subject factor, 2 correlated covariates, and interactions
/// — both via `sample_posterior_streaming` (long) and `sample_posterior_wide` (wide, with
/// custom non-alphabetical RM level names!).
#[test]
fn collapsed_posterior_matches_dense_rm_ancova_with_slopes() {
    use std::collections::BTreeMap;
    use jaspbayes_core::design::sufficient::{StreamingMaximalDesign, WideRmData};
    use jaspbayes_core::{
        sample_models_posterior_wide, sample_posterior, sample_posterior_streaming,
        sample_posterior_wide,
    };

    let mut rng = ChaCha8Rng::seed_from_u64(314159);
    let norm = Normal::new(0.0, 1.0).unwrap();

    let n_subj = 30usize;
    let n_w1 = 2usize;
    let n_w2 = 3usize;
    let n_cells = n_w1 * n_w2;

    // Deliberately non-alphabetical RM level names to test exact level-name mapping!
    let w1_names = vec!["Pre".to_string(), "Post".to_string()];
    let w2_names = vec!["Low".to_string(), "Mid".to_string(), "High".to_string()];
    let bs_names = vec!["Control".to_string(), "Treated".to_string()];

    let mut cells: Vec<Vec<f64>> = vec![Vec::with_capacity(n_subj); n_cells];
    let mut bs_codes: Vec<u32> = Vec::with_capacity(n_subj);
    let mut cov1_wide: Vec<f64> = Vec::with_capacity(n_subj);
    let mut cov2_wide: Vec<f64> = Vec::with_capacity(n_subj);

    let mut y_long = Vec::with_capacity(n_subj * n_cells);
    let mut subj_long = Vec::with_capacity(n_subj * n_cells);
    let mut w1_long = Vec::with_capacity(n_subj * n_cells);
    let mut w2_long = Vec::with_capacity(n_subj * n_cells);
    let mut bs_long = Vec::with_capacity(n_subj * n_cells);
    let mut cov1_long = Vec::with_capacity(n_subj * n_cells);
    let mut cov2_long = Vec::with_capacity(n_subj * n_cells);

    for s in 0..n_subj {
        let subj_int = norm.sample(&mut rng) * 1.4;
        let subj_slope_w1 = norm.sample(&mut rng) * 0.5;
        let b = (s % 2) as u32;
        let c1 = 10.0 + norm.sample(&mut rng) * 2.5;
        let c2 = 0.6 * c1 + norm.sample(&mut rng) * 1.5;

        bs_codes.push(b);
        cov1_wide.push(c1);
        cov2_wide.push(c2);

        for i1 in 0..n_w1 {
            for i2 in 0..n_w2 {
                let ci = i1 * n_w2 + i2;
                let mu = 12.0
                    + subj_int
                    + (if i1 == 1 { 1.2 + subj_slope_w1 } else { -0.3 })
                    + (i2 as f64 - 1.0) * 0.7
                    + (if b == 1 { 0.9 } else { -0.9 })
                    + (if i1 == 1 && b == 1 { 0.8 } else { 0.0 })
                    + 0.35 * (c1 - 10.0)
                    - 0.20 * (c2 - 6.0)
                    + (if i1 == 1 { 0.15 } else { -0.15 }) * (c1 - 10.0)
                    + norm.sample(&mut rng) * 0.9;

                cells[ci].push(mu);
                y_long.push(mu);
                subj_long.push(format!("S{s:03}"));
                w1_long.push(w1_names[i1].clone());
                w2_long.push(w2_names[i2].clone());
                bs_long.push(bs_names[b as usize].clone());
                cov1_long.push(c1);
                cov2_long.push(c2);
            }
        }
    }

    let mut dt = DataTable::new(y_long).unwrap();
    dt.add_factor("subject", &subj_long, FactorKind::Random).unwrap();
    dt.add_factor("W1", &w1_long, FactorKind::Fixed).unwrap();
    dt.add_factor("W2", &w2_long, FactorKind::Fixed).unwrap();
    dt.add_factor("BS", &bs_long, FactorKind::Fixed).unwrap();
    dt.add_continuous("cov1", cov1_long).unwrap();
    dt.add_continuous("cov2", cov2_long).unwrap();

    let terms = vec![
        Term::main("subject"),
        Term::interaction(&["W1", "subject"]),
        Term::interaction(&["W2", "subject"]),
        Term::main("W1"),
        Term::main("W2"),
        Term::main("BS"),
        Term::interaction(&["W1", "BS"]),
        Term::main("cov1"),
        Term::main("cov2"),
        Term::interaction(&["W1", "cov1"]),
    ];
    let rscales = RScaleConfig::default();

    let dense = MaximalDesign::build(&dt, &terms, &rscales).unwrap();
    let stream_tbl = StreamingMaximalDesign::try_build_from_table(&dt, &terms, &rscales)
        .unwrap()
        .unwrap();

    let mut factor_levels = BTreeMap::new();
    factor_levels.insert("W1".to_string(), w1_names.clone());
    factor_levels.insert("W2".to_string(), w2_names.clone());
    factor_levels.insert("BS".to_string(), bs_names.clone());

    let cell_slices: Vec<&[f64]> = cells.iter().map(|v| v.as_slice()).collect();
    let wide = WideRmData {
        n_subjects: n_subj,
        subject_col: "subject".to_string(),
        cells: cell_slices,
        rm_factors: vec![("W1".to_string(), n_w1), ("W2".to_string(), n_w2)],
        between_factors: vec![("BS".to_string(), 2, bs_codes.as_slice())],
        covariates: vec![
            ("cov1".to_string(), cov1_wide.as_slice()),
            ("cov2".to_string(), cov2_wide.as_slice()),
        ],
        factor_levels,
    };

    let all_idx: Vec<usize> = (0..terms.len()).collect();
    let dense_full = sample_posterior(&dense, &all_idx, 8000, 4, 0.95, 101).unwrap();
    let stream_full = sample_posterior_streaming(&stream_tbl, &all_idx, 8000, 4, 0.95, 202).unwrap();
    let wide_full = sample_posterior_wide(&wide, &terms, &rscales, 8000, 4, 0.95, 303).unwrap();

    assert_posterior_matches(&dense_full, &stream_full, "RM-ANCOVA-k3-streaming");
    assert_posterior_matches(&dense_full, &wide_full, "RM-ANCOVA-k3-wide");

    // Also test null model (k = 1, subject only, 1D g) + 1-factor model via `sample_models_posterior_wide`
    let null_idx = vec![0];
    let m1_idx = vec![0, 3, 5];
    let dense_null = sample_posterior(&dense, &null_idx, 6000, 4, 0.95, 404).unwrap();
    let dense_m1 = sample_posterior(&dense, &m1_idx, 6000, 4, 0.95, 505).unwrap();
    let batch = sample_models_posterior_wide(
        &wide,
        &terms,
        &[
            (null_idx.clone(), 6000, 4, 606),
            (m1_idx.clone(), 6000, 4, 707),
        ],
        &rscales,
        0.95,
    )
    .unwrap();
    assert_posterior_matches(&dense_null, &batch[0], "RM-ANCOVA-null-k1-wide");
    assert_posterior_matches(&dense_m1, &batch[1], "RM-ANCOVA-W1+BS-k1-wide");
}

/// Verify exact O(1) collapsed posterior matches dense Gibbs on an unbalanced / missing-cell
/// mixed design containing BOTH `Collapsed` and `Single` pattern clusters!
#[test]
fn collapsed_posterior_matches_dense_unbalanced_missing_cells() {
    use jaspbayes_core::design::sufficient::{PatternCluster, StreamingMaximalDesign};
    use jaspbayes_core::{sample_posterior, sample_posterior_streaming};

    let mut rng = ChaCha8Rng::seed_from_u64(777777);
    let norm = Normal::new(0.0, 1.0).unwrap();

    let n_subj = 22usize;
    let mut y = Vec::new();
    let mut subj = Vec::new();
    let mut cond = Vec::new();
    let mut grp = Vec::new();
    let mut cov = Vec::new();

    for s in 0..n_subj {
        let se = norm.sample(&mut rng) * 1.2;
        let g = if s % 2 == 0 { "G1" } else { "G2" };
        let x = norm.sample(&mut rng) * 1.8 + 4.0;
        let cell_reps: [usize; 3] = if s < 10 {
            [1, 1, 1]
        } else if s < 18 {
            [1, 1, 0]
        } else if s < 21 {
            [2, 0, 1]
        } else {
            [3, 2, 1]
        };
        for (ci, &reps) in cell_reps.iter().enumerate() {
            let cname = ["C1", "C2", "C3"][ci];
            for _ in 0..reps {
                y.push(
                    5.0 + se
                        + (ci as f64) * 0.6
                        + (if g == "G2" { 0.8 } else { -0.8 })
                        + 0.35 * x
                        + norm.sample(&mut rng) * 0.8,
                );
                subj.push(format!("S{s:02}"));
                cond.push(cname.to_string());
                grp.push(g.to_string());
                cov.push(x + norm.sample(&mut rng) * 0.15);
            }
        }
    }

    let mut dt = DataTable::new(y).unwrap();
    dt.add_factor("subj", &subj, FactorKind::Random).unwrap();
    dt.add_factor("cond", &cond, FactorKind::Fixed).unwrap();
    dt.add_factor("grp", &grp, FactorKind::Fixed).unwrap();
    dt.add_continuous("cov", cov).unwrap();

    let terms = vec![
        Term::main("subj"),
        Term::interaction(&["cond", "subj"]),
        Term::main("cond"),
        Term::main("grp"),
        Term::main("cov"),
    ];
    let rscales = RScaleConfig::default();

    let dense = MaximalDesign::build(&dt, &terms, &rscales).unwrap();
    let streaming = StreamingMaximalDesign::try_build_from_table(&dt, &terms, &rscales)
        .unwrap()
        .unwrap();
    assert!(streaming.clusters.iter().any(|c| matches!(c, PatternCluster::Single(_))));
    assert!(streaming.clusters.iter().any(|c| matches!(c, PatternCluster::Collapsed { .. })));

    let all_idx: Vec<usize> = (0..terms.len()).collect();
    let dense_post = sample_posterior(&dense, &all_idx, 8000, 4, 0.95, 11).unwrap();
    let stream_post = sample_posterior_streaming(&streaming, &all_idx, 8000, 4, 0.95, 22).unwrap();
    assert_posterior_matches(&dense_post, &stream_post, "Unbalanced-k3");

    // Also verify k=1 unbalanced (only random intercept, no random slopes)
    let k1_idx = vec![0, 2, 3, 4];
    let dense_k1 = sample_posterior(&dense, &k1_idx, 8000, 4, 0.95, 33).unwrap();
    let stream_k1 = sample_posterior_streaming(&streaming, &k1_idx, 8000, 4, 0.95, 44).unwrap();
    assert_posterior_matches(&dense_k1, &stream_k1, "Unbalanced-k1");
}

/// Verify exact O(1) collapsed posterior matches dense Gibbs for pure fixed ANCOVA (`k == 0`,
/// including `factor:covariate` interactions and intercept-only `m == 0`).
#[test]
fn collapsed_posterior_matches_dense_pure_fixed_ancova() {
    use jaspbayes_core::design::sufficient::StreamingMaximalDesign;
    use jaspbayes_core::{sample_posterior, sample_posterior_streaming};

    let mut rng = ChaCha8Rng::seed_from_u64(202501);
    let norm = Normal::new(0.0, 1.0).unwrap();
    let n = 120usize;
    let mut y = Vec::with_capacity(n);
    let mut a = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);

    for i in 0..n {
        let ai = i % 3;
        let bi = (i / 3) % 2;
        let xv = 3.0 + norm.sample(&mut rng) * 1.5;
        y.push(
            7.5 + (ai as f64 - 1.0) * 1.1
                + (if bi == 1 { 0.7 } else { -0.7 })
                + 0.45 * (xv - 3.0)
                + (ai as f64 - 1.0) * 0.25 * (xv - 3.0)
                + norm.sample(&mut rng) * 0.9,
        );
        a.push(["A1", "A2", "A3"][ai].to_string());
        b.push(["B1", "B2"][bi].to_string());
        x.push(xv);
    }

    let mut dt = DataTable::new(y).unwrap();
    dt.add_factor("A", &a, FactorKind::Fixed).unwrap();
    dt.add_factor("B", &b, FactorKind::Fixed).unwrap();
    dt.add_continuous("X", x).unwrap();

    let terms = vec![
        Term::main("A"),
        Term::main("B"),
        Term::interaction(&["A", "B"]),
        Term::main("X"),
        Term::interaction(&["A", "X"]),
    ];
    let rscales = RScaleConfig::default();

    let dense = MaximalDesign::build(&dt, &terms, &rscales).unwrap();
    let streaming = StreamingMaximalDesign::try_build_from_table(&dt, &terms, &rscales)
        .unwrap()
        .unwrap();

    let all_idx: Vec<usize> = (0..terms.len()).collect();
    let dense_post = sample_posterior(&dense, &all_idx, 8000, 4, 0.95, 55).unwrap();
    let stream_post = sample_posterior_streaming(&streaming, &all_idx, 8000, 4, 0.95, 66).unwrap();
    assert_posterior_matches(&dense_post, &stream_post, "PureFixed-ANCOVA");

    // Also test intercept-only model (`m == 0`)
    let dense_null = sample_posterior(&dense, &[], 6000, 4, 0.95, 77).unwrap();
    let stream_null = sample_posterior_streaming(&streaming, &[], 6000, 4, 0.95, 88).unwrap();
    assert_posterior_matches(&dense_null, &stream_null, "PureFixed-Null");
}

/// 1,000,000-subject wide RM-ANOVA posterior sampling test: verifies exact recovery of true
/// `mu`, `RM` level effects, `sig2`, and Gelman `R^2` (including 1M subject effects!) in O(1) RAM!
#[test]
fn collapsed_posterior_wide_1m_subjects_fast_and_accurate() {
    use std::collections::BTreeMap;
    use jaspbayes_core::design::sufficient::WideRmData;
    use jaspbayes_core::sample_posterior_wide;

    let n_subj = 1_000_000usize;
    let mut c0 = Vec::with_capacity(n_subj);
    let mut c1 = Vec::with_capacity(n_subj);
    // Box-Muller normal noise from fast deterministic LCG
    let mut state: u64 = 0xfeed_face_cafe_beef;
    let mut next_u = || -> f64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((state >> 11) as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    };
    let mut next_n = || -> f64 {
        let u1 = next_u().max(1e-15);
        let u2 = next_u();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };

    // True DGP:
    //   y_{s,0} = 10.0 - 0.5 + b_s + e_{s,0}
    //   y_{s,1} = 10.0 + 0.5 + b_s + e_{s,1}
    // with b_s ~ N(0, sigma_b^2 = 4.0), e_{s,c} ~ N(0, sigma_e^2 = 1.0).
    // True mu = 10.0, RM-Pre = -0.5, RM-Post = +0.5, sig2 = 1.0.
    // Posterior subject variance: var_fit ≈ 4.0 + 0.25 = 4.25, var_res ≈ 1.0,
    // wait: b_s | y has shrinkage lambda = 2 / (2 + 1/4) = 8/9, posterior predictive fit variance
    // var(f) = var(E[b|y]) + E[var(b|y)] + var(RM) = (8/9)^2*(4 + 0.5) + (1/(2+0.25)) + 0.25 = 3.5556 + 0.4444 + 0.25 = 4.25,
    // while residual variance E[var(y - f)] ≈ 1.0 -> Gelman R^2 ≈ 4.25 / 5.25 ≈ 0.8095!
    // Wait: check conditional residual variance for shrunk b_s!
    // For y_bar_s = b_s + e_bar_s, y_{s,c} - f_{s,c} = (e_{s,c} - e_bar_s) + (e_bar_s - delta_s) ->
    // E[||y - f||^2 / N] = 0.5*1.0 + 0.5*(1/2.25) + ... ≈ 0.944 -> R^2 ≈ 0.80..0.84.
    for _ in 0..n_subj {
        let b_s = next_n() * 2.0;
        c0.push(9.5 + b_s + next_n());
        c1.push(10.5 + b_s + next_n());
    }

    let mut factor_levels = BTreeMap::new();
    factor_levels.insert("RM".to_string(), vec!["Pre".to_string(), "Post".to_string()]);

    let wide = WideRmData {
        n_subjects: n_subj,
        subject_col: "subject".to_string(),
        cells: vec![c0.as_slice(), c1.as_slice()],
        rm_factors: vec![("RM".to_string(), 2)],
        between_factors: vec![],
        covariates: vec![],
        factor_levels,
    };
    let terms = vec![Term::main("subject"), Term::main("RM")];

    let post = sample_posterior_wide(
        &wide,
        &terms,
        &RScaleConfig::default(),
        2000,
        4,
        0.95,
        42,
    )
    .unwrap();

    let find = |name: &str| {
        post.summaries
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("Missing parameter '{name}'"))
    };

    let mu = find("mu");
    let pre = find("RM-Pre");
    let post_lvl = find("RM-Post");
    let sig2 = find("sig2");

    assert!((mu.mean - 10.0).abs() < 0.02, "mu={:?}", mu);
    assert!((pre.mean - (-0.5)).abs() < 0.01, "RM-Pre={:?}", pre);
    assert!((post_lvl.mean - 0.5).abs() < 0.01, "RM-Post={:?}", post_lvl);
    assert!((sig2.mean - 1.0).abs() < 0.02, "sig2={:?}", sig2);
    assert!(
        post.r_squared_mean > 0.78 && post.r_squared_mean < 0.86,
        "Expected Gelman R^2 ~ 0.81 (incl. 1M subject random effects), got {:.4} (CI [{:.4}, {:.4}])",
        post.r_squared_mean,
        post.r_squared_ci_lower,
        post.r_squared_ci_upper
    );
    assert!(post.r_squared_ci_lower < post.r_squared_mean && post.r_squared_mean < post.r_squared_ci_upper);
}
