//! Comprehensive integration tests for Bayesian Mixed Models (`BLMM` & `BGLMM`).

use jaspbayes_core::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};

#[test]
fn blmm_recovers_parameters_stanova_emmeans_emtrends_loo() {
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    let n_groups = 16;
    let per_group = 12;
    let n = n_groups * per_group;

    let true_alpha = 10.0;
    let true_cond = [-2.0, 0.5, 1.5]; // sums to 0
    let true_slope = 1.8;
    let true_tau = 2.0;
    let true_sigma = 1.0;

    let g_dist = Normal::new(0.0, true_tau).unwrap();
    let e_dist = Normal::new(0.0, true_sigma).unwrap();

    let mut y = Vec::with_capacity(n);
    let mut subj = Vec::with_capacity(n);
    let mut cond = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);

    for g in 0..n_groups {
        let u_g = g_dist.sample(&mut rng);
        for i in 0..per_group {
            let c_idx = i % 3;
            let xv = ((i as f64) - 5.5) * 0.35;
            let yi =
                true_alpha + true_cond[c_idx] + true_slope * xv + u_g + e_dist.sample(&mut rng);
            y.push(yi);
            subj.push(format!("S{g:02}"));
            cond.push(match c_idx {
                0 => "A".to_string(),
                1 => "B".to_string(),
                _ => "C".to_string(),
            });
            x.push(xv);
        }
    }

    let mut dt = DataTable::new(y).unwrap();
    dt.add_factor("subj", &subj, FactorKind::Random).unwrap();
    dt.add_factor("cond", &cond, FactorKind::Fixed).unwrap();
    dt.add_continuous("x", x).unwrap();

    let cfg = MixedConfig {
        family: Family::Gaussian,
        link: Link::Identity,
        include_intercept: true,
        fixed_terms: vec![Term::main("cond"), Term::main("x")],
        random_effects: vec![RandomEffectSpec {
            group_var: "subj".into(),
            include_intercept: true,
            slope_terms: vec![],
            correlated: true,
        }],
        chains: 3,
        iter: 1600,
        warmup: 800,
        adapt_delta: 0.90,
        seed: 42,
        ..Default::default()
    };

    let fit = fit_blmm(&dt, cfg).expect("BLMM fit failed");

    // 1. Convergence diagnostics
    assert_eq!(fit.diagnostics.divergences, 0, "unexpected divergences");
    assert!(
        fit.diagnostics.max_rhat < 1.05,
        "max_rhat too high: {}",
        fit.diagnostics.max_rhat
    );
    assert!(
        fit.diagnostics.min_ess_bulk > 200.0,
        "min_ess_bulk too low: {}",
        fit.diagnostics.min_ess_bulk
    );
    assert_eq!(fit.diagnostics.n_low_bfmi_chains, 0);

    // 2. Intercept & slope recovery
    let intercept_row = &fit.stanova_deviations[0].rows[0];
    assert!(
        (intercept_row.mean - true_alpha).abs() < 1.2,
        "intercept={}",
        intercept_row.mean
    );

    let cond_dev = &fit.stanova_deviations[1];
    assert_eq!(cond_dev.rows.len(), 3);
    // Sum-to-zero property of contr.bayes deviations must hold to machine precision!
    let dev_sum: f64 = cond_dev.rows.iter().map(|r| r.mean).sum();
    assert!(dev_sum.abs() < 1e-12, "deviations sum={dev_sum}");
    for (r, &tr) in cond_dev.rows.iter().zip(&true_cond) {
        assert!(
            (r.mean - tr).abs() < 0.45,
            "cond level {} dev={}, expected {}",
            r.level,
            r.mean,
            tr
        );
    }

    // Marginal means = intercept + deviation
    let cond_mm = &fit.stanova_marginal_means[1];
    for (dm, mm) in cond_dev.rows.iter().zip(&cond_mm.rows) {
        assert!(
            ((intercept_row.mean + dm.mean) - mm.mean).abs() < 1e-10,
            "mm mismatch: {} + {} vs {}",
            intercept_row.mean,
            dm.mean,
            mm.mean
        );
    }

    // Slope recovery
    let slope_row = &fit.stanova_deviations[2].rows[0];
    assert!(
        (slope_row.mean - true_slope).abs() < 0.25,
        "slope={}",
        slope_row.mean
    );

    // 3. Residual sigma & random-effect SD recovery
    let sigma = fit.aux_summary.as_ref().unwrap().mean;
    assert!((sigma - true_sigma).abs() < 0.25, "sigma={sigma}");
    let tau_est = fit.var_corr[0].std_devs[0];
    assert!((tau_est - true_tau).abs() < 0.85, "tau={tau_est}");
    assert_eq!(fit.ranef[0].estimates.len(), n_groups);

    // 4. WAIC & PSIS-LOO agreement
    assert!(fit.fit_stats.waic.is_finite());
    assert!(fit.fit_stats.looic.is_finite());
    assert!((fit.fit_stats.waic - fit.fit_stats.looic).abs() < 5.0);

    // 5. emmeans & custom contrasts
    let emm = fit.emmeans(&["cond".into()], 1.0, false, 0.95).unwrap();
    assert_eq!(emm.rows.len(), 3);
    let contr = emm
        .contrasts(
            &[
                ("B - A".into(), vec![-1.0, 1.0, 0.0]),
                ("C - A".into(), vec![-1.0, 0.0, 1.0]),
            ],
            0.95,
        )
        .unwrap();
    assert!(
        (contr[0].median - 2.5).abs() < 0.5,
        "B - A contrast = {}",
        contr[0].median
    );
    assert!(
        (contr[1].median - 3.5).abs() < 0.5,
        "C - A contrast = {}",
        contr[1].median
    );

    // 6. emtrends
    let tr = fit.emtrends("x", &["cond".into()], 1.0, 0.95).unwrap();
    assert_eq!(tr.rows.len(), 3);
    for row in &tr.rows {
        assert!((row.median - true_slope).abs() < 0.25);
    }
}

#[test]
fn blmm_correlated_vs_uncorrelated_random_slopes_and_crossed_effects() {
    let mut rng = ChaCha8Rng::seed_from_u64(99);
    let n_subj = 18;
    let n_item = 6;
    let n = n_subj * n_item;

    let z_dist = Normal::new(0.0, 1.0).unwrap();
    let mut y = Vec::with_capacity(n);
    let mut subj = Vec::with_capacity(n);
    let mut item = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);
    let mut between = Vec::with_capacity(n);

    let item_eff: Vec<f64> = (0..n_item).map(|_| 0.8 * z_dist.sample(&mut rng)).collect();

    for s in 0..n_subj {
        // Correlated random intercept (sd=1.5) & slope (sd=1.2) with r = 0.8
        let z0 = z_dist.sample(&mut rng);
        let z1 = z_dist.sample(&mut rng);
        let b0 = 1.5 * z0;
        let b1 = 1.2 * (0.8 * z0 + 0.6 * z1);
        let grp_label = if s < n_subj / 2 { "G1" } else { "G2" };

        for it in 0..n_item {
            let xv = (it as f64) - 2.5;
            let yi = 5.0 + 1.0 * xv + b0 + b1 * xv + item_eff[it] + 0.5 * z_dist.sample(&mut rng);
            y.push(yi);
            subj.push(format!("S{s:02}"));
            item.push(format!("I{it}"));
            x.push(xv);
            between.push(grp_label.to_string());
        }
    }

    let mut dt = DataTable::new(y).unwrap();
    dt.add_factor("subj", &subj, FactorKind::Random).unwrap();
    dt.add_factor("item", &item, FactorKind::Random).unwrap();
    dt.add_factor("between", &between, FactorKind::Fixed)
        .unwrap();
    dt.add_continuous("x", x).unwrap();

    // Correlated (1 + x | subj) + (1 | item) + test pruning of between-subject slope
    let cfg_corr = MixedConfig {
        family: Family::Gaussian,
        link: Link::Identity,
        include_intercept: true,
        fixed_terms: vec![Term::main("x"), Term::main("between")],
        random_effects: vec![
            RandomEffectSpec {
                group_var: "subj".into(),
                include_intercept: true,
                slope_terms: vec![Term::main("x"), Term::main("between")],
                correlated: true,
            },
            RandomEffectSpec {
                group_var: "item".into(),
                include_intercept: true,
                slope_terms: vec![],
                correlated: true,
            },
        ],
        prune_inestimable_slopes: true,
        chains: 2,
        iter: 1000,
        warmup: 500,
        adapt_delta: 0.85,
        seed: 7,
        ..Default::default()
    };

    let fit_corr = fit_blmm(&dt, cfg_corr).expect("correlated crossed BLMM failed");
    assert_eq!(
        fit_corr.compiled.pruned_slopes.get("subj"),
        Some(&vec!["between".to_string()])
    );
    assert_eq!(fit_corr.var_corr.len(), 2);
    // Recover positive correlation between random intercept & slope
    let r_est = fit_corr.var_corr[0].correlations[1][0];
    assert!(r_est > 0.2, "expected positive correlation, got {r_est}");
    assert!(fit_corr.diagnostics.max_rhat < 1.08);

    // Uncorrelated (1 + x || subj)
    let cfg_uncorr = MixedConfig {
        family: Family::Gaussian,
        link: Link::Identity,
        include_intercept: true,
        fixed_terms: vec![Term::main("x")],
        random_effects: vec![RandomEffectSpec {
            group_var: "subj".into(),
            include_intercept: true,
            slope_terms: vec![Term::main("x")],
            correlated: false,
        }],
        chains: 2,
        iter: 900,
        warmup: 450,
        seed: 11,
        ..Default::default()
    };
    let fit_uncorr = fit_blmm(&dt, cfg_uncorr).expect("uncorrelated BLMM failed");
    assert_eq!(fit_uncorr.var_corr[0].term_names.len(), 2);
    assert!((fit_uncorr.var_corr[0].correlations[1][0]).abs() < 1e-12);
}

#[test]
fn bglmm_all_seven_non_gaussian_families_fit_and_recover_direction() {
    let mut rng = ChaCha8Rng::seed_from_u64(31415);
    let n_groups = 12;
    let per_group = 10;
    let n = n_groups * per_group;
    let z_dist = Normal::new(0.0, 1.0).unwrap();

    let mut subj = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);
    let mut u_vals = Vec::with_capacity(n);
    for g in 0..n_groups {
        let ug = 0.4 * z_dist.sample(&mut rng);
        for i in 0..per_group {
            subj.push(format!("G{g:02}"));
            x.push(((i as f64) - 4.5) * 0.3);
            u_vals.push(ug);
        }
    }

    let run_case = |family: Family,
                    link: Link,
                    y: Vec<f64>,
                    trials: Option<Vec<f64>>,
                    expect_pos_slope: bool| {
        let mut dt = DataTable::new(y).unwrap();
        dt.add_factor("subj", &subj, FactorKind::Random).unwrap();
        dt.add_continuous("x", x.clone()).unwrap();
        let trials_col = if let Some(tv) = trials {
            dt.add_continuous("trials", tv).unwrap();
            Some("trials".to_string())
        } else {
            None
        };
        let cfg = MixedConfig {
            family,
            link,
            trials_col,
            include_intercept: true,
            fixed_terms: vec![Term::main("x")],
            random_effects: vec![RandomEffectSpec {
                group_var: "subj".into(),
                include_intercept: true,
                slope_terms: vec![],
                correlated: true,
            }],
            chains: 2,
            iter: 900,
            warmup: 450,
            adapt_delta: 0.85,
            seed: 19,
            ..Default::default()
        };
        let fit = fit_bglmm(&dt, &cfg).unwrap_or_else(|e| panic!("BGLMM {:?} failed: {e}", family));
        let slope = fit.fixed_effects[1].mean;
        assert!(
            fit.diagnostics.max_rhat < 1.10,
            "{:?} max_rhat={}",
            family,
            fit.diagnostics.max_rhat
        );
        assert!(
            fit.fit_stats.looic.is_finite(),
            "{:?} looic not finite",
            family
        );
        if expect_pos_slope {
            assert!(
                slope > 0.15,
                "{:?} expected positive slope, got {slope}",
                family
            );
        }
        let emm = fit.emmeans(&["x".into()], 1.0, true, 0.95).unwrap();
        assert_eq!(emm.rows.len(), 3);
        assert!(
            emm.rows[2].median > emm.rows[0].median,
            "{:?} response emmeans not increasing",
            family
        );
    };

    // 1. Bernoulli (logit)
    {
        use rand::Rng;
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let p = 1.0 / (1.0 + (-(0.2 + 1.2 * x[i] + u_vals[i])).exp());
                if rng.gen::<f64>() < p {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        run_case(Family::Bernoulli, Link::Logit, y, None, true);
    }

    // 2. Binomial (logit, aggregated trials = 10)
    {
        use rand::Rng;
        let trials = vec![10.0; n];
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let p = 1.0 / (1.0 + (-(0.1 + 0.9 * x[i] + u_vals[i])).exp());
                (0..10).filter(|_| rng.gen::<f64>() < p).count() as f64
            })
            .collect();
        run_case(Family::Binomial, Link::Logit, y, Some(trials), true);
    }

    // 3. Poisson (log)
    {
        use rand_distr::Poisson;
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let mu = (1.2 + 0.6 * x[i] + u_vals[i]).exp();
                Poisson::new(mu).unwrap().sample(&mut rng)
            })
            .collect();
        run_case(Family::Poisson, Link::Log, y, None, true);
    }

    // 4. Negative Binomial (log)
    {
        use rand_distr::{Gamma, Poisson};
        let phi = 3.0;
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let mu = (1.3 + 0.6 * x[i] + u_vals[i]).exp();
                let lam = Gamma::new(phi, mu / phi).unwrap().sample(&mut rng);
                Poisson::new(lam.max(1e-6)).unwrap().sample(&mut rng)
            })
            .collect();
        run_case(Family::NegativeBinomial, Link::Log, y, None, true);
    }

    // 5. Gamma (log)
    {
        use rand_distr::Gamma;
        let shape = 5.0;
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let mu = (1.0 + 0.5 * x[i] + u_vals[i]).exp();
                Gamma::new(shape, mu / shape).unwrap().sample(&mut rng)
            })
            .collect();
        run_case(Family::Gamma, Link::Log, y, None, true);
    }

    // 6. Inverse Gaussian (log)
    {
        use rand::Rng;
        let lambda = 8.0;
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let mu = (0.8 + 0.5 * x[i] + u_vals[i]).exp();
                // Michael-Schucany-Haas exact Inverse Gaussian sampler
                let v = z_dist.sample(&mut rng);
                let y2 = v * v;
                let x1 = mu + (mu * mu * y2) / (2.0 * lambda)
                    - (mu / (2.0 * lambda)) * (4.0 * mu * lambda * y2 + mu * mu * y2 * y2).sqrt();
                let u: f64 = rng.gen();
                if u <= mu / (mu + x1) {
                    x1
                } else {
                    mu * mu / x1
                }
            })
            .collect();
        run_case(Family::InverseGaussian, Link::Log, y, None, true);
    }

    // 7. Beta (logit)
    {
        use rand_distr::Beta;
        let phi = 12.0;
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let mu = 1.0 / (1.0 + (-(0.0 + 0.8 * x[i] + u_vals[i])).exp());
                Beta::new(mu * phi, (1.0 - mu) * phi)
                    .unwrap()
                    .sample(&mut rng)
                    .clamp(1e-5, 1.0 - 1e-5)
            })
            .collect();
        run_case(Family::Beta, Link::Logit, y, None, true);
    }
}

#[test]
fn mixed_audit_fixes_loo_stanova_emmeans_and_gaussian_link_prior() {
    // 1. PSIS-LOO Pareto-k sign fix & outlier detection (exact Pareto tail with k = 1.2)
    let s = 500usize;
    let mut log_lik = Vec::with_capacity(s);
    for d in 0..s {
        let ll_good = -1.0 - 0.05 * ((d % 7) as f64);
        let u = ((d as f64) + 0.5) / (s as f64);
        let ll_heavy = -1.2 * (1.0 / (1.0 - u)).ln();
        log_lik.push(vec![ll_good, ll_heavy]);
    }
    let stats = jaspbayes_core::mixed::loo::compute_waic_and_loo(&log_lik);
    assert!(
        stats.pareto_k[1].is_finite() && stats.pareto_k[1] > 0.7,
        "expected outlier Pareto k > 0.7, got {}",
        stats.pareto_k[1]
    );
    assert!(stats.n_bad_loo >= 1, "expected n_bad_loo >= 1");

    // 2. Gaussian(Log) default prior on intercept uses (0.0, 2.5 * y_sd)
    let y_pos: Vec<f64> = (0..24).map(|i| 2.0 + 0.3 * (i as f64)).collect();
    let x1_v: Vec<f64> = (0..24).map(|i| ((i as f64) - 11.5) * 0.2).collect();
    let subj_v: Vec<String> = (0..24).map(|i| format!("S{}", i % 6)).collect();
    let mut dt_log = DataTable::new(y_pos).unwrap();
    dt_log.add_factor("subj", &subj_v, FactorKind::Random).unwrap();
    dt_log.add_continuous("x1", x1_v).unwrap();
    let cfg_log = MixedConfig {
        family: Family::Gaussian,
        link: Link::Log,
        include_intercept: true,
        fixed_terms: vec![Term::main("x1")],
        random_effects: vec![RandomEffectSpec {
            group_var: "subj".into(),
            include_intercept: true,
            slope_terms: vec![],
            correlated: true,
        }],
        ..Default::default()
    };
    let compiled_log = CompiledMixedModel::compile(&dt_log, &cfg_log).unwrap();
    assert_eq!(compiled_log.priors.intercept_loc, 0.0);
    assert!(
        (compiled_log.priors.intercept_scale - 2.5 * compiled_log.y_sd).abs() < 1e-10,
        "intercept_scale={} vs 2.5*y_sd={}",
        compiled_log.priors.intercept_scale,
        2.5 * compiled_log.y_sd
    );

    // 3. expand.grid first-predictor-fastest ordering + stanova interaction tables
    let mut rng = ChaCha8Rng::seed_from_u64(314);
    let noise = Normal::new(0.0, 0.5).unwrap();
    let n_obs = 48usize;
    let mut y = Vec::with_capacity(n_obs);
    let mut subj = Vec::with_capacity(n_obs);
    let mut f1 = Vec::with_capacity(n_obs);
    let mut f2 = Vec::with_capacity(n_obs);
    let mut x1 = Vec::with_capacity(n_obs);
    let mut x2 = Vec::with_capacity(n_obs);
    for i in 0..n_obs {
        let s_id = format!("S{:02}", i % 8);
        let a_lvl = if i % 2 == 0 { "A" } else { "B" };
        let x_lvl = if (i / 2) % 2 == 0 { "X" } else { "Y" };
        let xv1 = ((i as f64) % 12.0 - 5.5) * 0.3;
        let xv2 = (((i * 5) % 11) as f64 - 5.0) * 0.25;
        let yv = 3.0
            + if a_lvl == "B" { 0.8 } else { -0.8 }
            + if x_lvl == "Y" { 0.4 } else { -0.4 }
            + 0.7 * xv1
            + 0.3 * xv2
            + noise.sample(&mut rng);
        y.push(yv);
        subj.push(s_id);
        f1.push(a_lvl.to_string());
        f2.push(x_lvl.to_string());
        x1.push(xv1);
        x2.push(xv2);
    }
    let mut dt = DataTable::new(y).unwrap();
    dt.add_factor("subj", &subj, FactorKind::Random).unwrap();
    dt.add_factor("f1", &f1, FactorKind::Fixed).unwrap();
    dt.add_factor("f2", &f2, FactorKind::Fixed).unwrap();
    dt.add_continuous("x1", x1).unwrap();
    dt.add_continuous("x2", x2).unwrap();

    let cfg = MixedConfig {
        family: Family::Gaussian,
        link: Link::Identity,
        include_intercept: true,
        fixed_terms: vec![
            Term::main("f1"),
            Term::main("f2"),
            Term::main("x1"),
            Term::main("x2"),
            Term::new(vec!["f1".into(), "f2".into()]),
            Term::new(vec!["f1".into(), "x1".into()]),
            Term::new(vec!["x1".into(), "x2".into()]),
        ],
        random_effects: vec![RandomEffectSpec {
            group_var: "subj".into(),
            include_intercept: true,
            slope_terms: vec![],
            correlated: true,
        }],
        chains: 2,
        iter: 300,
        warmup: 150,
        seed: 77,
        ..Default::default()
    };
    let fit = fit_blmm(&dt, cfg).expect("BLMM interaction grid fit failed");

    // R expand.grid: first predictor ('f1') varies fastest
    let emm = fit
        .emmeans(&["f1".into(), "f2".into()], 1.0, false, 0.95)
        .unwrap();
    let pairs: Vec<(String, String)> = emm
        .rows
        .iter()
        .map(|r| (r.cell["f1"].clone(), r.cell["f2"].clone()))
        .collect();
    assert_eq!(
        pairs,
        vec![
            ("A".to_string(), "X".to_string()),
            ("B".to_string(), "X".to_string()),
            ("A".to_string(), "Y".to_string()),
            ("B".to_string(), "Y".to_string()),
        ]
    );

    // f1:x1 stanova_deviations uses un-subtracted conditional slopes matching stanova_marginal_means
    let fx_dev = fit
        .stanova_deviations
        .iter()
        .find(|t| t.term == "f1:x1")
        .expect("f1:x1 deviation table missing");
    let fx_mm = fit
        .stanova_marginal_means
        .iter()
        .find(|t| t.term == "f1:x1")
        .expect("f1:x1 marginal_means table missing");
    assert_eq!(fx_dev.rows.len(), 2);
    for (d_row, m_row) in fx_dev.rows.iter().zip(&fx_mm.rows) {
        assert!(
            (d_row.mean - m_row.mean).abs() < 1e-12,
            "f1:x1 slope subtracted unexpectedly: {} vs {}",
            d_row.mean,
            m_row.mean
        );
    }

    // x1:x2 produces 3-level simple slopes (M-SD / M / M+SD)
    let cc_dev = fit
        .stanova_deviations
        .iter()
        .find(|t| t.term == "x1:x2")
        .expect("x1:x2 table missing");
    assert_eq!(cc_dev.rows.len(), 3, "expected 3 simple slopes, got {}", cc_dev.rows.len());
}
