//! Bayesian Additive Regression Trees (BART) and Dirichlet Additive Regression Trees (DART).
//!
//! Pure-Rust implementation of Chipman, George & McCulloch (2010) BART and Linero (2018)
//! DART (`BART::wbart` parity) featuring:
//! - Response centering, constant-column masking, uniform and R Type-7 quantile cutpoints
//! - Exact $\mathrm{Inv}\text{-}\chi^2(\nu, \lambda)$ error-variance prior calibration via
//!   rank-safe SVD OLS residual SD and Newton-polished $\chi^2$ quantiles
//! - Exact analytical collapsed tree marginal likelihood (`bart_tree_log_marginal`)
//! - Full reversible-jump Metropolis-Hastings tree proposals (BIRTH, DEATH, CHANGE, SWAP)
//! - Exact conjugate Gaussian leaf Gibbs draws & conjugate Inverse-Gamma $\sigma^2$ draws
//! - Underflow-free log-space Dirichlet variable weights and logit-slice Beta-prime $\theta$
//!   updates for DART (`sparse = true`)
//! - Thinned compact tree ensemble retention and fast posterior mean / predictive evaluation

pub mod cutpoints;
pub mod moves;
pub mod priors;
pub mod sampler;
pub mod tree;

pub use cutpoints::{build_cutpoints, sorted_quantile_type7, BartCutpoints};
pub use priors::{
    bart_calibrate_lambda, bart_calibrate_tau, dart_theta_log_posterior, estimate_sigma_ols,
    sample_dart_theta_slice, sample_log_dirichlet, sample_sigma2_posterior, tree_split_prior,
};
pub use sampler::{
    fit_bart, fit_bart_with_progress, predict_bart, BartConfig, BartFit, BartPredictResult,
    BartProgressCallback,
};
pub use tree::{
    bart_tree_log_marginal, leaf_log_marginal_contrib, sample_tree_leaves, BartTree, CompactNode,
    CompactTree, TreeMarginalOutput, TreeNode,
};

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rand_distr::{Distribution, StandardNormal};
    use statrs::function::gamma::gamma_lr;

    use super::*;
    use crate::bart::moves::{
        propose_birth, propose_change, propose_death, propose_swap, MoveScratch, TreeMoveCtx,
        P_BIRTH_BASE, P_DEATH_BASE,
    };
    use crate::error::BfError;

    #[test]
    fn test_calibrate_lambda_exact_quantile() {
        for &(sigest, sigdf, sigquant) in &[
            (1.0, 3.0, 0.90),
            (0.407749, 3.0, 0.90),
            (2.5, 10.0, 0.75),
            (0.15, 1.5, 0.99),
        ] {
            let lam = bart_calibrate_lambda(sigest, sigdf, sigquant).unwrap();
            // P(sigma < sigest) = P(chi^2_nu > nu * lam / sigest^2) = sigquant
            // => gamma_lr(nu / 2, nu * lam / (2 * sigest^2)) == 1 - sigquant
            let qchi = sigdf * lam / (sigest * sigest);
            let p_lower = gamma_lr(0.5 * sigdf, 0.5 * qchi);
            assert!(
                (p_lower - (1.0 - sigquant)).abs() < 1e-13,
                "sigdf={sigdf}, sigquant={sigquant}: p_lower={p_lower} vs {}",
                1.0 - sigquant
            );
        }
    }

    #[test]
    fn test_cutpoints_uniform_quantiles_and_const_drop() {
        // 5 rows, 3 cols: col 0 continuous, col 1 constant, col 2 discrete (2 unique values)
        let x = vec![
            0.0, 7.0, 1.0,
            2.0, 7.0, 1.0,
            4.0, 7.0, 3.0,
            6.0, 7.0, 3.0,
            8.0, 7.0, 3.0,
        ];
        // numcut = 3: col 0 has 5 >= 3 unique values -> uniform [2, 4, 6]; col 2 has 2 < 3 -> midpoint [2.0]
        let cp_unif = build_cutpoints(&x, 5, 3, 3, false).unwrap();
        assert_eq!(cp_unif.active_columns, vec![0, 2]);
        assert_eq!(cp_unif.cutpoints[0].len(), 3);
        assert!((cp_unif.cutpoints[0][0] - 2.0).abs() < 1e-14);
        assert!((cp_unif.cutpoints[0][1] - 4.0).abs() < 1e-14);
        assert!((cp_unif.cutpoints[0][2] - 6.0).abs() < 1e-14);
        assert_eq!(cp_unif.cutpoints[1], vec![2.0]);

        // Verify strict `<` equivalence of pre-binning on boundary values
        assert!(cp_unif.goes_left(0, 0, 0)); // 0.0 < 2.0
        assert!(!cp_unif.goes_left(1, 0, 0)); // !(2.0 < 2.0)
        assert!(cp_unif.goes_left(1, 0, 1)); // 2.0 < 4.0
        assert!(!cp_unif.goes_left(4, 0, 2)); // !(8.0 < 6.0)

        // Empirical quantiles on skewed data
        let x_skew: Vec<f64> = (0..20).map(|i| (i as f64).powi(2)).collect();
        let cp_q = build_cutpoints(&x_skew, 20, 1, 4, true).unwrap();
        assert_eq!(cp_q.cutpoints[0].len(), 4);
        // Check strictly increasing
        for w in cp_q.cutpoints[0].windows(2) {
            assert!(w[1] > w[0]);
        }
    }

    #[test]
    fn test_tree_log_marginal_matches_direct_mvn() {
        // Verify bart_tree_log_marginal against direct multivariate Gaussian marginal
        // R_B ~ N(0, sigma^2 diag(1/w_B) + tau^2 1 1^T) using Sherman-Morrison determinant & inverse.
        let r = vec![1.2, -0.5, 0.8, -1.1, 0.3, 2.0];
        let leaves = vec![0, 0, 0, 1, 1, 1];
        let w = vec![1.0, 2.0, 0.5, 1.5, 1.0, 3.0];
        let tau = 0.7;
        let sigma2 = 0.64;

        let out = bart_tree_log_marginal(&r, &leaves, 2, tau, sigma2, Some(&w)).unwrap();

        // Direct explicit MVN log-density block by block using nalgebra Cholesky
        let mut expected_lm = 0.0;
        for leaf in 0..2 {
            let idx: Vec<usize> = (0..r.len()).filter(|&i| leaves[i] == leaf).collect();
            let k = idx.len();
            let mut cov = nalgebra::DMatrix::<f64>::from_element(k, k, tau * tau);
            let mut rv = nalgebra::DVector::<f64>::zeros(k);
            for (a, &i) in idx.iter().enumerate() {
                cov[(a, a)] += sigma2 / w[i];
                rv[a] = r[i];
            }
            let chol = cov.cholesky().unwrap();
            let log_det = 2.0 * chol.l().diagonal().iter().map(|v| v.ln()).sum::<f64>();
            let sol = chol.solve(&rv);
            let quad = rv.dot(&sol);
            expected_lm += -0.5 * ((k as f64) * (2.0 * PI).ln() + log_det + quad);
        }
        assert!(
            (out.log_marginal - expected_lm).abs() < 1e-13,
            "got {} vs expected {}",
            out.log_marginal,
            expected_lm
        );
    }

    #[test]
    fn test_estimate_sigma_ols_rank_deficient_and_high_dim() {
        // Collinear columns: col 1 = 2 * col 0; exact OLS should still have rank 1, df = n - 2
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let n = 40;
        let mut x = Vec::with_capacity(n * 2);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let x0 = (i as f64 - 20.0) * 0.2;
            let z: f64 = StandardNormal.sample(&mut rng);
            let eps = 0.5 * z;
            x.push(x0);
            x.push(2.0 * x0);
            y.push(3.0 + 1.5 * x0 + eps);
        }
        let sig = estimate_sigma_ols(&x, n, 2, &[0, 1], &y).unwrap();
        assert!(sig > 0.25 && sig < 0.85, "unexpected OLS sigma: {sig}");

        // High-dimensional p >= n - 1 falls back cleanly to sample SD of y
        let x_hd = vec![1.0; 5 * 10];
        let y_hd = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let active: Vec<usize> = (0..10).collect();
        let sig_hd = estimate_sigma_ols(&x_hd, 5, 10, &active, &y_hd).unwrap();
        let expected_sd = (10.0_f64 / 4.0).sqrt();
        assert!((sig_hd - expected_sd).abs() < 1e-13);
    }

    #[test]
    fn test_sigma2_and_leaf_gibbs_moments() {
        let mut rng = ChaCha8Rng::seed_from_u64(99);
        // InvGamma(shape = 5, rate = 12) => E[sigma2] = 12 / 4 = 3.0, Var = 144 / (16 * 3) = 3.0
        // Set nu = 4, n = 6 => shape = 5; nu*lambda = 4, rss = 20 => rate = 12.
        let n_draws = 30_000;
        let mut sum = 0.0;
        let mut sum2 = 0.0;
        for _ in 0..n_draws {
            let s2 = sample_sigma2_posterior(4.0, 1.0, 6, 20.0, &mut rng);
            sum += s2;
            sum2 += s2 * s2;
        }
        let mean = sum / (n_draws as f64);
        let var = sum2 / (n_draws as f64) - mean * mean;
        assert!((mean - 3.0).abs() < 0.05, "mean={mean}");
        assert!((var - 3.0).abs() < 0.20, "var={var}");
    }

    #[test]
    fn test_dart_log_dirichlet_tiny_alpha_and_theta_slice() {
        let mut rng = ChaCha8Rng::seed_from_u64(77);
        // Extreme high-p regime: p = 200, theta = 0.5 => alpha_0 = 0.0025
        let mut counts = vec![0usize; 200];
        counts[0] = 25;
        counts[1] = 18;
        let (log_s, s) = sample_log_dirichlet(0.5, &counts, &mut rng);
        assert!(log_s.iter().all(|v| v.is_finite()));
        let sum_s: f64 = s.iter().sum();
        assert!((sum_s - 1.0).abs() < 1e-12);
        assert!(s[0] + s[1] > 0.5, "active features should dominate mass");

        // Verify theta slice sampler concentrates cleanly and stays finite
        let mut theta = 200.0;
        for _ in 0..200 {
            theta = sample_dart_theta_slice(theta, &log_s, 0.5, 1.0, 200.0, &mut rng);
            assert!(theta.is_finite() && theta > 0.0);
        }
        assert!(theta < 50.0, "sparse log_s should pull theta far below rho=200, got {theta}");

        // Verify cancellation-free Stirling formula matches direct ln_gamma at crossover
        let lp_small = dart_theta_log_posterior(19.999, &[-0.6, -0.8], 0.5, 1.0, 2.0).unwrap();
        let lp_large = dart_theta_log_posterior(20.001, &[-0.6, -0.8], 0.5, 1.0, 2.0).unwrap();
        assert!(
            (lp_small - lp_large).abs() < 1e-3,
            "discontinuity across Stirling threshold: {lp_small} vs {lp_large}"
        );
    }

    #[test]
    fn test_birth_death_change_swap_exact_detailed_balance() {
        // Construct a 2-feature dataset and verify:
        // 1. Under zero likelihood signal (tau = 0, min_leaf_obs = 1), MCMC samples the exact
        //    CGM tree-depth prior! For depth-0 root split probability p0 = base = 0.5,
        //    P(root stays a single leaf) = 1 - 0.5 = 0.5 exactly!
        let mut x = Vec::new();
        for i in 0..20 {
            x.push(i as f64);
            x.push(((i * 7) % 20) as f64);
        }
        let cuts = build_cutpoints(&x, 20, 2, 10, false).unwrap();
        let residuals = vec![0.0; 20];
        let weights = vec![1.0; 20];
        let s_weights = vec![0.5, 0.5];
        let base = 0.5;
        let power = 2.0;

        let mut tree = BartTree::new_root();
        let mut assign = vec![0usize; 20];
        let mut scratch = MoveScratch::default();
        let mut rng = ChaCha8Rng::seed_from_u64(2025);

        let ctx = TreeMoveCtx {
            cuts: &cuts,
            residuals: &residuals,
            weights: &weights,
            s_weights: &s_weights,
            tau2: 0.0, // Zero likelihood dependence -> pure prior sampling!
            sigma2: 1.0,
            base,
            power,
            min_leaf_obs: 1,
        };

        let n_burn = 4_000;
        let n_iters = 40_000;
        let mut n_root = 0usize;
        let mut n_one_split = 0usize;
        for step in 0..(n_burn + n_iters) {
            let _ = super::moves::metropolis_tree_step(&mut tree, &mut assign, &ctx, &mut scratch, &mut rng);
            if step >= n_burn {
                if tree.n_internal == 0 {
                    n_root += 1;
                } else if tree.n_internal == 1 {
                    n_one_split += 1;
                }
            }
        }
        let p_root_emp = n_root as f64 / n_iters as f64;
        // Exact analytical prior probabilities:
        // P(0 splits) = 1 - p(0) = 1 - 0.5 = 0.5
        // P(1 split) = p(0) * (1 - p(1))^2 = 0.5 * (1 - 0.5 / 4)^2 = 0.5 * 0.875^2 = 0.3828125
        let p_one_exact = 0.5 * (1.0 - 0.5 / 4.0_f64).powi(2);
        let p_one_emp = n_one_split as f64 / n_iters as f64;

        assert!(
            (p_root_emp - 0.5).abs() < 0.02,
            "detailed balance failure on P(0 splits): emp={p_root_emp} vs exact=0.5"
        );
        assert!(
            (p_one_emp - p_one_exact).abs() < 0.02,
            "detailed balance failure on P(1 split): emp={p_one_emp} vs exact={p_one_exact}"
        );

        // Also explicitly exercise all 4 move types directly on a non-trivial tree
        let mut t2 = BartTree::new_root();
        let mut a2 = vec![0usize; 20];
        let mut born = false;
        for _ in 0..50 {
            if propose_birth(&mut t2, &mut a2, &ctx, &mut scratch, &mut rng) {
                born = true;
                if t2.n_internal >= 3 {
                    break;
                }
            }
        }
        assert!(born && t2.n_internal >= 1);
        let _ = propose_change(&mut t2, &mut a2, &ctx, &mut scratch, &mut rng);
        let _ = propose_swap(&mut t2, &mut a2, &ctx, &mut scratch, &mut rng);
        let _ = propose_death(&mut t2, &mut a2, &ctx, &mut scratch, &mut rng);
        assert!((P_BIRTH_BASE + P_DEATH_BASE - 0.5).abs() < 1e-15);
    }

    #[test]
    fn test_friedman_regression_and_coverage() {
        // Friedman #1 benchmark: f(x) = 10 sin(pi x0 x1) + 20 (x2 - 0.5)^2 + 10 x3 + 5 x4
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let n_train = 200;
        let n_test = 100;
        let p = 5;
        let sigma_true = 1.0;

        let friedman = |row: &[f64]| -> f64 {
            10.0 * (PI * row[0] * row[1]).sin()
                + 20.0 * (row[2] - 0.5).powi(2)
                + 10.0 * row[3]
                + 5.0 * row[4]
        };

        let mut x_train = Vec::with_capacity(n_train * p);
        let mut y_train = Vec::with_capacity(n_train);
        for _ in 0..n_train {
            let row: Vec<f64> = (0..p).map(|_| rand::Rng::gen::<f64>(&mut rng)).collect();
            let z: f64 = StandardNormal.sample(&mut rng);
            let eps = sigma_true * z;
            y_train.push(friedman(&row) + eps);
            x_train.extend_from_slice(&row);
        }

        let mut x_test = Vec::with_capacity(n_test * p);
        let mut f_test = Vec::with_capacity(n_test);
        for _ in 0..n_test {
            let row: Vec<f64> = (0..p).map(|_| rand::Rng::gen::<f64>(&mut rng)).collect();
            f_test.push(friedman(&row));
            x_test.extend_from_slice(&row);
        }

        let mut cfg = BartConfig::new(x_train, n_train, p, y_train);
        cfg.ntree = 100;
        cfg.ndpost = 400;
        cfg.nskip = 200;
        cfg.nkeeptreedraws = Some(200);
        cfg.seed = 2026;

        let fit = fit_bart(&cfg).unwrap();
        assert_eq!(fit.n_kept_trees(), 200);
        assert_eq!(fit.sigma.len(), 400);

        let pred = fit.predict(&x_test, n_test, true, Some(999)).unwrap();
        assert_eq!(pred.yhat_test.len(), 200);
        assert_eq!(pred.yhat_test_mean.len(), n_test);
        assert!(pred.y_pred_test.is_some());

        let mse: f64 = pred
            .yhat_test_mean
            .iter()
            .zip(f_test.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            / (n_test as f64);
        let rmse = mse.sqrt();
        let sigma_mean = fit.sigma.iter().sum::<f64>() / (fit.sigma.len() as f64);
        assert!(rmse < 2.2, "Friedman RMSE too high: {rmse}");
        assert!(
            sigma_mean > 0.6 && sigma_mean < 1.8,
            "sigma_mean out of expected range: {sigma_mean}"
        );
    }

    #[test]
    fn test_dart_sparse_variable_selection() {
        // 2 true signal variables + 18 pure noise variables
        let mut rng = ChaCha8Rng::seed_from_u64(31415);
        let n = 150;
        let p = 20;
        let mut x = Vec::with_capacity(n * p);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let row: Vec<f64> = (0..p).map(|_| StandardNormal.sample(&mut rng)).collect();
            let f = 4.0 * row[0] - 3.5 * row[1] + 2.0 * (row[0] * row[1]).sin();
            let z: f64 = StandardNormal.sample(&mut rng);
            let eps = 0.5 * z;
            y.push(f + eps);
            x.extend_from_slice(&row);
        }

        let mut cfg = BartConfig::new(x, n, p, y);
        cfg.sparse = true;
        cfg.ntree = 50;
        cfg.ndpost = 300;
        cfg.nskip = 200;
        cfg.seed = 77;

        let fit = fit_bart(&cfg).unwrap();
        let signal_prob = fit.varprob_mean[0] + fit.varprob_mean[1];
        let max_noise_prob = fit.varprob_mean[2..]
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        assert!(
            signal_prob > 0.65,
            "DART should concentrate mass on signal vars 0,1; got signal_prob={signal_prob}, varprob={:?}",
            fit.varprob_mean
        );
        assert!(
            fit.varprob_mean[0] > 3.0 * max_noise_prob && fit.varprob_mean[1] > 3.0 * max_noise_prob,
            "signal probs ({}, {}) should dominate max noise prob ({max_noise_prob})",
            fit.varprob_mean[0],
            fit.varprob_mean[1]
        );
    }

    #[test]
    fn test_edge_cases_and_cancellation() {
        // 1. Constant response y -> zero panics, predictions near constant
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let y_const = vec![42.0; 6];
        let mut cfg = BartConfig::new(x.clone(), 6, 1, y_const);
        cfg.ntree = 10;
        cfg.ndpost = 20;
        cfg.nskip = 10;
        let fit = fit_bart(&cfg).unwrap();
        assert!((fit.fmean - 42.0).abs() < 1e-12);
        for &m in &fit.yhat_train_mean {
            assert!((m - 42.0).abs() < 1e-3);
        }

        // 2. All constant predictors -> zero panics, active_columns empty
        let x_all_const = vec![5.0, 9.0, 5.0, 9.0, 5.0, 9.0, 5.0, 9.0];
        let y_vals = vec![1.0, 2.0, 3.0, 4.0];
        let mut cfg_c = BartConfig::new(x_all_const, 4, 2, y_vals);
        cfg_c.ntree = 10;
        cfg_c.ndpost = 20;
        cfg_c.nskip = 10;
        let fit_c = fit_bart(&cfg_c).unwrap();
        assert!(fit_c.active_columns.is_empty());
        let pred_c = fit_c.predict(&[5.0, 9.0], 1, true, Some(1)).unwrap();
        assert!(pred_c.yhat_test_mean[0].is_finite());

        // 3. Empty x_test prediction
        let pred_empty = fit.predict(&[], 0, true, Some(1)).unwrap();
        assert_eq!(pred_empty.yhat_test_mean.len(), 0);
        assert_eq!(pred_empty.yhat_test.len(), fit.n_kept_trees());

        // 4. n < p high-dimensional dataset
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let n_small = 12;
        let p_big = 25;
        let x_hd: Vec<f64> = (0..n_small * p_big)
            .map(|_| StandardNormal.sample(&mut rng))
            .collect();
        let y_hd: Vec<f64> = (0..n_small).map(|i| x_hd[i * p_big] * 2.0).collect();
        let mut cfg_hd = BartConfig::new(x_hd, n_small, p_big, y_hd);
        cfg_hd.sparse = true;
        cfg_hd.ntree = 20;
        cfg_hd.ndpost = 30;
        cfg_hd.nskip = 20;
        let fit_hd = fit_bart(&cfg_hd).unwrap();
        assert_eq!(fit_hd.n_features, p_big);
        assert!(fit_hd.sigma.iter().all(|v| v.is_finite() && *v > 0.0));

        // 5. Cooperative cancellation
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_c = Arc::clone(&calls);
        let cb: BartProgressCallback = Arc::new(move |done, _total, _phase| {
            calls_c.fetch_add(1, Ordering::Relaxed);
            done < 5
        });
        let mut cfg_cancel = BartConfig::new(x, 6, 1, vec![1.0, 2.0, 1.5, 3.0, 2.5, 4.0]);
        cfg_cancel.ntree = 5;
        cfg_cancel.ndpost = 200;
        cfg_cancel.nskip = 50;
        let res = fit_bart_with_progress(&cfg_cancel, Some(cb));
        assert!(matches!(res, Err(BfError::Cancelled)));
        assert!(calls.load(Ordering::Relaxed) >= 2);
    }

    #[test]
    fn test_weighted_bart_xtest_and_determinism() {
        let mut rng = ChaCha8Rng::seed_from_u64(5150);
        let n_tr = 60;
        let n_te = 15;
        let p = 3;
        let mut x_tr = Vec::with_capacity(n_tr * p);
        let mut y_tr = Vec::with_capacity(n_tr);
        let mut w_tr = Vec::with_capacity(n_tr);
        for i in 0..n_tr {
            let x0: f64 = StandardNormal.sample(&mut rng);
            let x2: f64 = StandardNormal.sample(&mut rng);
            let wi: f64 = if i % 2 == 0 { 1.0 } else { 4.0 };
            let z: f64 = StandardNormal.sample(&mut rng);
            let y = 2.0 * x0 - 1.5 * x2 + (0.4 / wi.sqrt()) * z;
            // Column 1 is constant = 3.14
            x_tr.extend_from_slice(&[x0, 3.14, x2]);
            y_tr.push(y);
            w_tr.push(wi);
        }
        let mut x_te = Vec::with_capacity(n_te * p);
        for _ in 0..n_te {
            let x0: f64 = StandardNormal.sample(&mut rng);
            let x2: f64 = StandardNormal.sample(&mut rng);
            x_te.extend_from_slice(&[x0, 3.14, x2]);
        }

        let mut cfg = BartConfig::new(x_tr, n_tr, p, y_tr);
        cfg.x_test = Some(x_te.clone());
        cfg.n_test = n_te;
        cfg.weights = Some(w_tr);
        cfg.ntree = 25;
        cfg.ndpost = 40;
        cfg.nskip = 30;
        cfg.nkeeptreedraws = Some(40);
        cfg.sparse = true;
        cfg.seed = 888;

        let fit1 = fit_bart(&cfg).unwrap();
        let fit2 = fit_bart(&cfg).unwrap();

        // Exact bitwise determinism across identical seeds
        assert_eq!(fit1.sigma, fit2.sigma);
        assert_eq!(fit1.yhat_train_mean, fit2.yhat_train_mean);
        assert_eq!(fit1.yhat_test_mean, fit2.yhat_test_mean);

        // Constant column 1 dropped from active_columns, zeroed in varcount & varprob
        assert_eq!(fit1.active_columns, vec![0, 2]);
        for draw in 0..40 {
            assert_eq!(fit1.varcount[draw][1], 0);
            assert_eq!(fit1.varprob[draw][1], 0.0);
            let s: f64 = fit1.varprob[draw].iter().sum();
            assert!((s - 1.0).abs() < 1e-12, "varprob sum={s}");
        }

        // Fit-time yhat_test must match post-fit predict() to machine precision when nkeeptreedraws == ndpost
        let pred = fit1.predict(&x_te, n_te, false, None).unwrap();
        let fit_te = fit1.yhat_test_mean.as_ref().unwrap();
        for (a, b) in pred.yhat_test_mean.iter().zip(fit_te.iter()) {
            assert!((a - b).abs() < 1e-12, "predict mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn test_swap_respects_ancestor_cutpoint_bounds() {
        let mut x = Vec::new();
        for i in 0..30 {
            x.push(i as f64);
            x.push(((i * 11) % 30) as f64);
        }
        let cuts = build_cutpoints(&x, 30, 2, 10, false).unwrap();
        // Build a valid 3-internal-node tree:
        // root(0): var 0, cut 5 -> left(1), right(2)
        // left(1): var 1, cut 4 -> left(3), right(4)
        // right(2): var 1, cut 7 -> left(5), right(6)
        // Swapping root(0) with left(1) places var 1 cut 4 at root -> right(2) now gets x_1 >= cut 4,
        // so right(2)'s cut 7 (> 4) remains valid, and its available cutpoint count shrinks from 10 to 5!
        let mut tree = BartTree::new_root();
        let (l1, r2) = tree.apply_birth(0, 0, 5);
        let _ = tree.apply_birth(l1, 1, 4);
        let _ = tree.apply_birth(r2, 1, 7);

        let s_weights = vec![0.5, 0.5];
        let lp_before = tree.subtree_log_prior(0, &cuts, &s_weights, 0.95, 2.0).unwrap();

        // Manually swap root(0) and left(1) -> valid tree with strictly fewer cutpoints at right(2)
        tree.nodes[0].var_idx = 1;
        tree.nodes[0].cut_idx = 4;
        tree.nodes[l1].var_idx = 0;
        tree.nodes[l1].cut_idx = 5;
        let lp_after = tree.subtree_log_prior(0, &cuts, &s_weights, 0.95, 2.0).unwrap();
        // Right child (r2) went from 10 available cuts on var 1 to 5 available cuts on var 1:
        // log(1/5) - log(1/10) = +ln(2)
        assert!(
            ((lp_after - lp_before) - 2.0_f64.ln()).abs() < 1e-13,
            "expected +ln(2), got {}",
            lp_after - lp_before
        );

        // Now set r2's cut_idx to 2 (< 4) which violates root's x_1 >= cut 4 constraint -> must return None!
        tree.nodes[r2].cut_idx = 2;
        assert!(tree.subtree_log_prior(0, &cuts, &s_weights, 0.95, 2.0).is_none());
    }
}
