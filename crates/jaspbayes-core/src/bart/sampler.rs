//! Backfitting Bayesian Additive Regression Trees (BART / DART) MCMC sampler
//! and out-of-sample posterior predictive evaluator (`BART::wbart` parity).

use std::sync::Arc;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, StandardNormal};

use crate::bart::cutpoints::build_cutpoints;
use crate::bart::moves::{metropolis_tree_step, MoveScratch, TreeMoveCtx};
use crate::bart::priors::{
    bart_calibrate_lambda, bart_calibrate_tau, estimate_sigma_ols, sample_dart_theta_slice,
    sample_log_dirichlet, sample_sigma2_posterior,
};
use crate::bart::tree::{sample_tree_leaves, BartTree, CompactTree};
use crate::error::{BfError, Result};

/// Cooperative progress / cancellation callback `(done_iters, total_iters, phase) -> continue`.
pub type BartProgressCallback = Arc<dyn Fn(usize, usize, &str) -> bool + Send + Sync>;

/// Configuration for fitting a BART or DART model (`fit_bart` / `fit_bart_with_progress`).
#[derive(Debug, Clone)]
pub struct BartConfig {
    /// Row-major training predictor matrix (`n_train * n_features`).
    pub x_train: Vec<f64>,
    /// Number of training observations.
    pub n_train: usize,
    /// Number of raw predictor columns in `x_train`.
    pub n_features: usize,
    /// Training response vector (`len == n_train`).
    pub y_train: Vec<f64>,
    /// Optional row-major test predictor matrix (`n_test * n_features`).
    pub x_test: Option<Vec<f64>>,
    /// Number of test observations (0 when `x_test` is `None`).
    pub n_test: usize,
    /// Optional positive precision weights $w_i > 0$ (`Var(eps_i) = sigma^2 / w_i`).
    pub weights: Option<Vec<f64>>,
    /// Optional response centering offset (`None` defaults to `mean(y_train)`).
    pub fmean: Option<f64>,
    /// Number of trees $m$ in the ensemble (default `200`).
    pub ntree: usize,
    /// Number of retained post-burn-in MCMC draws (default `500`).
    pub ndpost: usize,
    /// Number of burn-in MCMC iterations to discard (default `100`).
    pub nskip: usize,
    /// Thinning interval for post-burn-in draws (default `1`).
    pub keepevery: usize,
    /// Number of thinned posterior tree ensembles to retain for out-of-sample `predict`
    /// (`None` defaults to `ndpost`).
    pub nkeeptreedraws: Option<usize>,
    /// Enable Linero (2018) DART sparse Dirichlet variable selection (default `false`).
    pub sparse: bool,
    /// Leaf prior calibration multiplier $k$ in $\tau = (y_{\max} - y_{\min}) / (2 k \sqrt{m})$ (default `2.0`).
    pub k: f64,
    /// Tree depth penalty exponent $\beta$ in $p_{\mathrm{split}}(d) = \alpha (1 + d)^{-\beta}$ (default `2.0`).
    pub power: f64,
    /// Tree depth splitting base $\alpha$ in $(0, 1)$ (default `0.95`).
    pub base: f64,
    /// Error variance prior degrees of freedom $\nu$ (default `3.0`).
    pub sigdf: f64,
    /// Prior quantile $q = P(\sigma < \hat{\sigma})$ (default `0.90`).
    pub sigquant: f64,
    /// Maximum number of cutpoints per continuous predictor (default `100`).
    pub numcut: usize,
    /// If `true`, construct cutpoints from R Type-7 empirical quantiles; else uniform grid (default `false`).
    pub usequants: bool,
    /// DART Beta hyperprior shape $a$ (default `0.5`).
    pub a: f64,
    /// DART Beta hyperprior shape $b$ (default `1.0`).
    pub b: f64,
    /// DART Beta-prime scale $\rho$ (`None` defaults to $p_{\mathrm{active}}$).
    pub rho: Option<f64>,
    /// Optional user-supplied $\hat{\sigma}$ overriding OLS/sample-SD estimation.
    pub sigma_est: Option<f64>,
    /// Deterministic PRNG seed for `ChaCha8Rng` (default `42`).
    pub seed: u64,
}

impl BartConfig {
    /// Construct a `BartConfig` with `BART::wbart` standard defaults.
    pub fn new(x_train: Vec<f64>, n_train: usize, n_features: usize, y_train: Vec<f64>) -> Self {
        Self {
            x_train,
            n_train,
            n_features,
            y_train,
            x_test: None,
            n_test: 0,
            weights: None,
            fmean: None,
            ntree: 200,
            ndpost: 500,
            nskip: 100,
            keepevery: 1,
            nkeeptreedraws: None,
            sparse: false,
            k: 2.0,
            power: 2.0,
            base: 0.95,
            sigdf: 3.0,
            sigquant: 0.90,
            numcut: 100,
            usequants: false,
            a: 0.5,
            b: 1.0,
            rho: None,
            sigma_est: None,
            seed: 42,
        }
    }
}

/// Out-of-sample prediction output produced by [`predict_bart`] / [`BartFit::predict`].
#[derive(Debug, Clone)]
pub struct BartPredictResult {
    /// Posterior mean function draws $f^{(s)}(x_{\mathrm{test}}) + \mathrm{fmean}$,
    /// shape `(n_kept_trees, n_test)`.
    pub yhat_test: Vec<Vec<f64>>,
    /// Posterior mean across retained draws, length `n_test`.
    pub yhat_test_mean: Vec<f64>,
    /// Optional posterior predictive draws $f^{(s)}(x_{\mathrm{test}}) + \mathrm{fmean} + \varepsilon^{(s)}$
    /// with $\varepsilon^{(s)} \sim \mathcal{N}(0, (\sigma^{(s)})^2)$, shape `(n_kept_trees, n_test)`.
    pub y_pred_test: Option<Vec<Vec<f64>>>,
}

/// Fitted BART / DART model holding posterior summaries and retained thinned tree ensembles.
#[derive(Debug, Clone)]
pub struct BartFit {
    /// Posterior mean function draws on training data (original scale), shape `(ndpost, n_train)`.
    pub yhat_train: Vec<Vec<f64>>,
    /// Posterior mean across `ndpost` training draws, length `n_train`.
    pub yhat_train_mean: Vec<f64>,
    /// Optional posterior mean function draws on `x_test` passed at fit time, shape `(ndpost, n_test)`.
    pub yhat_test: Option<Vec<Vec<f64>>>,
    /// Optional posterior mean across `ndpost` test draws, length `n_test`.
    pub yhat_test_mean: Option<Vec<f64>>,
    /// Retained post-burn-in draws of error standard deviation $\sigma$, length `ndpost`.
    pub sigma: Vec<f64>,
    /// Per-draw variable split counts aligned with original columns `0..n_features`,
    /// shape `(ndpost, n_features)` (0 for dropped constant columns).
    pub varcount: Vec<Vec<usize>>,
    /// Posterior mean split counts per original feature, length `n_features`.
    pub varcount_mean: Vec<f64>,
    /// Per-draw variable splitting probabilities $s_j$ aligned with original columns `0..n_features`,
    /// shape `(ndpost, n_features)` (0.0 for dropped constant columns).
    pub varprob: Vec<Vec<f64>>,
    /// Posterior mean splitting probabilities per original feature, length `n_features`.
    pub varprob_mean: Vec<f64>,
    /// Centering offset subtracted from `y_train` prior to fitting.
    pub fmean: f64,
    /// Calibrated leaf prior SD $\tau$.
    pub tau: f64,
    /// Calibrated $\mathrm{Inv}\text{-}\chi^2(\nu, \lambda)$ scale parameter $\lambda$.
    pub lambda: f64,
    /// Residual SD estimate $\hat{\sigma}$ used for prior calibration.
    pub sigest: f64,
    /// 0-based indices of active (non-constant) columns in `x_train`.
    pub active_columns: Vec<usize>,
    /// Cutpoint grids per active column (`len == active_columns.len()`).
    pub cutpoints: Vec<Vec<f64>>,
    /// Number of raw predictor columns in `x_train`.
    pub n_features: usize,
    /// Number of training observations.
    pub n_train: usize,
    /// Number of trees $m$ per ensemble.
    pub ntree: usize,
    /// Number of post-burn-in draws `ndpost`.
    pub ndpost: usize,
    /// Retained thinned posterior tree ensembles (`len == n_kept_trees`, each of length `ntree`).
    pub kept_forests: Vec<Vec<CompactTree>>,
    /// Error standard deviation $\sigma^{(s)}$ paired 1-to-1 with each retained ensemble.
    pub kept_sigma: Vec<f64>,
}

impl BartFit {
    /// Number of retained posterior tree ensembles available for [`Self::predict`].
    #[inline]
    pub fn n_kept_trees(&self) -> usize {
        self.kept_forests.len()
    }

    /// Evaluate the fitted BART/DART posterior ensembles on a row-major test matrix
    /// `x_test` of shape `(n_test, self.n_features)`.
    pub fn predict(
        &self,
        x_test: &[f64],
        n_test: usize,
        include_noise: bool,
        seed: Option<u64>,
    ) -> Result<BartPredictResult> {
        predict_bart(self, x_test, n_test, include_noise, seed)
    }
}

/// Compute strictly increasing thinning indices selecting `k` draws from `0..ndpost`.
fn compute_keep_flags(ndpost: usize, n_keep: usize) -> Vec<bool> {
    let mut flags = vec![false; ndpost];
    if n_keep == 0 || ndpost == 0 {
        return flags;
    }
    let k = n_keep.min(ndpost);
    if k == ndpost {
        flags.fill(true);
        return flags;
    }
    for j in 0..k {
        // Exact match to `BART::wbart`'s `skiptreedraws = ndpost / k` when `k | ndpost`,
        // and evenly spaced across `0..ndpost` otherwise.
        let idx = ((j + 1) * ndpost / k).saturating_sub(1).min(ndpost - 1);
        flags[idx] = true;
    }
    flags
}

/// Fit a BART / DART model using default (no progress callback) execution.
pub fn fit_bart(cfg: &BartConfig) -> Result<BartFit> {
    fit_bart_with_progress(cfg, None)
}

/// Fit a Chipman, George & McCulloch (2010) BART or Linero (2018) DART model via
/// backfitting MCMC with exact reversible-jump tree updates (BIRTH, DEATH, CHANGE, SWAP),
/// conjugate Gaussian leaf Gibbs draws, conjugate Inverse-Gamma $\sigma^2$ updates,
/// and cooperative progress/cancellation checks.
// @method: bart-mcmc-sampler
pub fn fit_bart_with_progress(
    cfg: &BartConfig,
    progress_cb: Option<BartProgressCallback>,
) -> Result<BartFit> {
    // ── 1. Input validation ───────────────────────────────────────────────────
    if cfg.n_train == 0 {
        return Err(BfError::InsufficientData(
            "y_train must contain at least 1 observation".into(),
        ));
    }
    if cfg.y_train.len() != cfg.n_train {
        return Err(BfError::InvalidInput(format!(
            "y_train length ({}) must equal n_train ({})",
            cfg.y_train.len(),
            cfg.n_train
        )));
    }
    if cfg.y_train.iter().any(|v| !v.is_finite()) {
        return Err(BfError::InvalidInput(
            "y_train contains NaN or infinite values".into(),
        ));
    }
    if cfg.ntree == 0 {
        return Err(BfError::InvalidInput("ntree must be >= 1".into()));
    }
    if cfg.ndpost == 0 {
        return Err(BfError::InvalidInput("ndpost must be >= 1".into()));
    }
    if cfg.keepevery == 0 {
        return Err(BfError::InvalidInput("keepevery must be >= 1".into()));
    }
    if !(cfg.base.is_finite() && cfg.base > 0.0 && cfg.base < 1.0) {
        return Err(BfError::InvalidInput(
            "base (alpha) must lie strictly in (0, 1)".into(),
        ));
    }
    if !(cfg.power.is_finite() && cfg.power >= 0.0) {
        return Err(BfError::InvalidInput(
            "power (beta) must be finite and >= 0".into(),
        ));
    }
    if !(cfg.k.is_finite() && cfg.k > 0.0) {
        return Err(BfError::InvalidInput("k must be finite and > 0".into()));
    }
    if !(cfg.sigdf.is_finite() && cfg.sigdf > 0.0) {
        return Err(BfError::InvalidInput("sigdf must be finite and > 0".into()));
    }
    if !(cfg.sigquant.is_finite() && cfg.sigquant > 0.0 && cfg.sigquant < 1.0) {
        return Err(BfError::InvalidInput(
            "sigquant must lie strictly in (0, 1)".into(),
        ));
    }
    if !(cfg.a.is_finite() && cfg.a > 0.0 && cfg.b.is_finite() && cfg.b > 0.0) {
        return Err(BfError::InvalidInput(
            "DART hyperparameters a and b must be finite and > 0".into(),
        ));
    }
    if let Some(rho) = cfg.rho {
        if !(rho.is_finite() && rho > 0.0) {
            return Err(BfError::InvalidInput("rho must be finite and > 0".into()));
        }
    }

    let weights: Vec<f64> = match &cfg.weights {
        Some(w) => {
            if w.len() != cfg.n_train {
                return Err(BfError::InvalidInput(format!(
                    "weights length ({}) must equal n_train ({})",
                    w.len(),
                    cfg.n_train
                )));
            }
            if w.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                return Err(BfError::InvalidInput(
                    "all weights must be finite and > 0".into(),
                ));
            }
            w.clone()
        }
        None => vec![1.0; cfg.n_train],
    };

    if let Some(ref xt) = cfg.x_test {
        if xt.len() != cfg.n_test * cfg.n_features {
            return Err(BfError::InvalidInput(format!(
                "x_test length ({}) does not match n_test ({}) * n_features ({})",
                xt.len(),
                cfg.n_test,
                cfg.n_features
            )));
        }
        if xt.iter().any(|v| !v.is_finite()) {
            return Err(BfError::InvalidInput(
                "x_test contains NaN or infinite values".into(),
            ));
        }
    } else if cfg.n_test != 0 {
        return Err(BfError::InvalidInput(
            "n_test must be 0 when x_test is None".into(),
        ));
    }

    // ── 2. Cutpoints & response centering ────────────────────────────────────
    let cuts = build_cutpoints(
        &cfg.x_train,
        cfg.n_train,
        cfg.n_features,
        cfg.numcut,
        cfg.usequants,
    )?;
    let p_act = cuts.p_active();

    let fmean = match cfg.fmean {
        Some(fm) => {
            if !fm.is_finite() {
                return Err(BfError::InvalidInput("fmean must be finite".into()));
            }
            fm
        }
        None => cfg.y_train.iter().sum::<f64>() / (cfg.n_train as f64),
    };
    let y_centered: Vec<f64> = cfg.y_train.iter().map(|&v| v - fmean).collect();
    let y_min = y_centered.iter().copied().fold(f64::INFINITY, f64::min);
    let y_max = y_centered.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    // ── 3. Prior calibration ─────────────────────────────────────────────────
    let tau = bart_calibrate_tau(y_min, y_max, cfg.k, cfg.ntree)?;
    let tau2 = tau * tau;

    let sigest = match cfg.sigma_est {
        Some(se) => {
            if !(se.is_finite() && se > 0.0) {
                return Err(BfError::InvalidInput(
                    "sigma_est must be finite and > 0".into(),
                ));
            }
            se
        }
        None => estimate_sigma_ols(
            &cfg.x_train,
            cfg.n_train,
            cfg.n_features,
            &cuts.active_columns,
            &cfg.y_train,
        )?,
    };
    let lambda = bart_calibrate_lambda(sigest, cfg.sigdf, cfg.sigquant)?;

    // Match BART 2.9.9 minimum leaf occupancy (5 for n >= 10), shrinking smoothly for tiny n < 10.
    let min_leaf_obs = 5usize.min(cfg.n_train / 2).max(1);

    // DART parameters
    let rho = cfg.rho.unwrap_or_else(|| (p_act.max(1)) as f64);
    let dart_start_iter = cfg.nskip / 2;
    let mut theta = rho;
    let mut s_weights = if p_act > 0 {
        vec![1.0 / (p_act as f64); p_act]
    } else {
        Vec::new()
    };

    // ── 4. Initialize ensemble state ─────────────────────────────────────────
    let n = cfg.n_train;
    let m = cfg.ntree;
    let mut trees: Vec<BartTree> = (0..m).map(|_| BartTree::new_root()).collect();
    let mut tree_leaf_assign: Vec<Vec<usize>> = (0..m).map(|_| vec![0usize; n]).collect();
    let mut total_fit = vec![0.0; n];
    let mut residual = vec![0.0; n];
    let mut sigma2 = sigest * sigest;
    let mut scratch = MoveScratch::default();
    let mut var_counts_act = vec![0usize; p_act];

    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);

    // ── 5. Storage for retained draws ────────────────────────────────────────
    let ndpost = cfg.ndpost;
    let n_keep_trees = cfg.nkeeptreedraws.unwrap_or(ndpost).min(ndpost);
    let keep_tree_flags = compute_keep_flags(ndpost, n_keep_trees);

    let mut yhat_train = Vec::with_capacity(ndpost);
    let mut yhat_train_sum = vec![0.0; n];
    let has_test = cfg.x_test.is_some();
    let mut yhat_test_draws: Vec<Vec<f64>> = if has_test {
        Vec::with_capacity(ndpost)
    } else {
        Vec::new()
    };
    let mut yhat_test_sum = vec![0.0; cfg.n_test];
    let mut sigma_draws = Vec::with_capacity(ndpost);
    let mut varcount_draws = Vec::with_capacity(ndpost);
    let mut varcount_sum = vec![0.0; cfg.n_features];
    let mut varprob_draws = Vec::with_capacity(ndpost);
    let mut varprob_sum = vec![0.0; cfg.n_features];
    let mut kept_forests = Vec::with_capacity(n_keep_trees);
    let mut kept_sigma = Vec::with_capacity(n_keep_trees);

    let total_iters = cfg.nskip + ndpost * cfg.keepevery;
    let report_stride = (total_iters / 200).max(1);
    let mut post_draw_idx = 0usize;

    // ── 6. Backfitting MCMC Loop ─────────────────────────────────────────────
    for iter in 0..total_iters {
        if let Some(ref cb) = progress_cb {
            if iter % report_stride == 0 || iter + 1 == total_iters {
                let phase = if iter < cfg.nskip { "warmup" } else { "sampling" };
                if !cb(iter, total_iters, phase) {
                    return Err(BfError::Cancelled);
                }
            }
        }

        // Sweep through all m trees (backfitting).
        for t in 0..m {
            let tree = &mut trees[t];
            let assign = &mut tree_leaf_assign[t];

            // Remove tree t's current contribution to form partial residual R_t.
            for i in 0..n {
                let old_val = tree.nodes[assign[i]].leaf_val;
                total_fit[i] -= old_val;
                residual[i] = y_centered[i] - total_fit[i];
            }

            // Reversible-jump MH update for tree structure T_t.
            let ctx = TreeMoveCtx {
                cuts: &cuts,
                residuals: &residual,
                weights: &weights,
                s_weights: &s_weights,
                tau2,
                sigma2,
                base: cfg.base,
                power: cfg.power,
                min_leaf_obs,
            };
            let _accepted = metropolis_tree_step(tree, assign, &ctx, &mut scratch, &mut rng);

            // Conjugate Gaussian Gibbs draw for leaf parameters M_t | T_t, R_t, sigma^2.
            sample_tree_leaves(
                tree,
                assign,
                &residual,
                &weights,
                tau2,
                sigma2,
                &mut scratch.leaf_w,
                &mut scratch.leaf_s,
                &mut rng,
            );

            // Add tree t's updated contribution back into total_fit.
            for i in 0..n {
                total_fit[i] += tree.nodes[assign[i]].leaf_val;
            }
        }

        // Exact conjugate Inverse-Gamma Gibbs update for sigma^2.
        let mut weighted_rss = 0.0;
        for i in 0..n {
            let e = y_centered[i] - total_fit[i];
            weighted_rss += weights[i] * e * e;
        }
        sigma2 = sample_sigma2_posterior(cfg.sigdf, lambda, n, weighted_rss, &mut rng);

        // Linero (2018) DART Dirichlet + Beta-prime theta update (active after nskip / 2).
        if cfg.sparse && p_act >= 2 && iter >= dart_start_iter {
            var_counts_act.fill(0);
            for tree in &trees {
                tree.add_var_counts(&mut var_counts_act);
            }
            let (log_s, new_s) = sample_log_dirichlet(theta, &var_counts_act, &mut rng);
            s_weights = new_s;
            theta = sample_dart_theta_slice(theta, &log_s, cfg.a, cfg.b, rho, &mut rng);
        }

        // Record thinned post-burn-in draw.
        if iter >= cfg.nskip {
            let post_step = iter - cfg.nskip;
            if (post_step + 1) % cfg.keepevery == 0 {
                let sig = sigma2.sqrt();
                sigma_draws.push(sig);

                let mut yh_tr = Vec::with_capacity(n);
                for i in 0..n {
                    let val = total_fit[i] + fmean;
                    yh_tr.push(val);
                    yhat_train_sum[i] += val;
                }
                yhat_train.push(yh_tr);

                // Record variable split counts and probabilities mapped to original feature indices.
                var_counts_act.fill(0);
                for tree in &trees {
                    tree.add_var_counts(&mut var_counts_act);
                }
                let mut vc_full = vec![0usize; cfg.n_features];
                let mut vp_full = vec![0.0_f64; cfg.n_features];
                for (v, &orig_col) in cuts.active_columns.iter().enumerate() {
                    let c = var_counts_act[v];
                    let p = s_weights[v];
                    vc_full[orig_col] = c;
                    vp_full[orig_col] = p;
                    varcount_sum[orig_col] += c as f64;
                    varprob_sum[orig_col] += p;
                }
                varcount_draws.push(vc_full);
                varprob_draws.push(vp_full);

                // Evaluate x_test if supplied at fit time.
                if let Some(ref xt) = cfg.x_test {
                    let mut yh_te = Vec::with_capacity(cfg.n_test);
                    let compact_opt: Option<Vec<CompactTree>> = if keep_tree_flags[post_draw_idx] {
                        Some(trees.iter().map(|t| t.to_compact(&cuts)).collect())
                    } else {
                        None
                    };
                    for i in 0..cfg.n_test {
                        let row = &xt[i * cfg.n_features..(i + 1) * cfg.n_features];
                        let mut pred = fmean;
                        if let Some(ref forest) = compact_opt {
                            for ct in forest {
                                pred += ct.predict_row(row);
                            }
                        } else {
                            for tree in &trees {
                                let mut cur = 0usize;
                                while let (Some(l), Some(r)) =
                                    (tree.nodes[cur].left, tree.nodes[cur].right)
                                {
                                    let node = &tree.nodes[cur];
                                    let orig_col = cuts.active_columns[node.var_idx];
                                    let cut_val = cuts.cutpoints[node.var_idx][node.cut_idx];
                                    cur = if row[orig_col] < cut_val { l } else { r };
                                }
                                pred += tree.nodes[cur].leaf_val;
                            }
                        }
                        yh_te.push(pred);
                        yhat_test_sum[i] += pred;
                    }
                    yhat_test_draws.push(yh_te);
                    if let Some(forest) = compact_opt {
                        kept_forests.push(forest);
                        kept_sigma.push(sig);
                    }
                } else if keep_tree_flags[post_draw_idx] {
                    let forest: Vec<CompactTree> =
                        trees.iter().map(|t| t.to_compact(&cuts)).collect();
                    kept_forests.push(forest);
                    kept_sigma.push(sig);
                }

                post_draw_idx += 1;
            }
        }
    }

    if let Some(ref cb) = progress_cb {
        let _ = cb(total_iters, total_iters, "done");
    }

    let inv_nd = 1.0 / (ndpost as f64);
    let yhat_train_mean: Vec<f64> = yhat_train_sum.into_iter().map(|v| v * inv_nd).collect();
    let varcount_mean: Vec<f64> = varcount_sum.into_iter().map(|v| v * inv_nd).collect();
    let varprob_mean: Vec<f64> = varprob_sum.into_iter().map(|v| v * inv_nd).collect();

    let (yhat_test, yhat_test_mean) = if has_test {
        let mean = yhat_test_sum.into_iter().map(|v| v * inv_nd).collect();
        (Some(yhat_test_draws), Some(mean))
    } else {
        (None, None)
    };

    Ok(BartFit {
        yhat_train,
        yhat_train_mean,
        yhat_test,
        yhat_test_mean,
        sigma: sigma_draws,
        varcount: varcount_draws,
        varcount_mean,
        varprob: varprob_draws,
        varprob_mean,
        fmean,
        tau,
        lambda,
        sigest,
        active_columns: cuts.active_columns,
        cutpoints: cuts.cutpoints,
        n_features: cfg.n_features,
        n_train: cfg.n_train,
        ntree: cfg.ntree,
        ndpost,
        kept_forests,
        kept_sigma,
    })
}

/// Evaluate retained posterior BART/DART tree ensembles on a new row-major matrix
/// `x_test` of shape `(n_test, fit.n_features)`.
///
/// Returns `yhat_test` (posterior mean function draws $f^{(s)}(x_{\mathrm{test}}) + \mathrm{fmean}$),
/// `yhat_test_mean`, and when `include_noise = true`, full posterior predictive draws
/// $y_{\mathrm{pred}}^{(s)} = f^{(s)}(x_{\mathrm{test}}) + \mathrm{fmean} + \varepsilon^{(s)}$
/// with $\varepsilon^{(s)} \sim \mathcal{N}(0, (\sigma^{(s)})^2)$.
// @method: bart-predict
pub fn predict_bart(
    fit: &BartFit,
    x_test: &[f64],
    n_test: usize,
    include_noise: bool,
    seed: Option<u64>,
) -> Result<BartPredictResult> {
    if x_test.len() != n_test * fit.n_features {
        return Err(BfError::InvalidInput(format!(
            "x_test length ({}) does not match n_test ({}) * n_features ({})",
            x_test.len(),
            n_test,
            fit.n_features
        )));
    }
    if x_test.iter().any(|v| !v.is_finite()) {
        return Err(BfError::InvalidInput(
            "x_test contains NaN or infinite values".into(),
        ));
    }

    let n_kept = fit.kept_forests.len();
    if n_test == 0 || n_kept == 0 {
        return Ok(BartPredictResult {
            yhat_test: vec![vec![0.0; n_test]; n_kept],
            yhat_test_mean: vec![0.0; n_test],
            y_pred_test: if include_noise {
                Some(vec![vec![0.0; n_test]; n_kept])
            } else {
                None
            },
        });
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed.unwrap_or(1_234_567));
    let mut yhat_test = Vec::with_capacity(n_kept);
    let mut y_pred_test = if include_noise {
        Some(Vec::with_capacity(n_kept))
    } else {
        None
    };
    let mut sum_mean = vec![0.0; n_test];

    for (s, forest) in fit.kept_forests.iter().enumerate() {
        let sig = fit.kept_sigma[s];
        let mut draw_hat = Vec::with_capacity(n_test);
        let mut draw_pred = if include_noise {
            Vec::with_capacity(n_test)
        } else {
            Vec::new()
        };

        for i in 0..n_test {
            let row = &x_test[i * fit.n_features..(i + 1) * fit.n_features];
            let mut val = fit.fmean;
            for tree in forest {
                val += tree.predict_row(row);
            }
            draw_hat.push(val);
            sum_mean[i] += val;
            if include_noise {
                let z: f64 = StandardNormal.sample(&mut rng);
                draw_pred.push(val + sig * z);
            }
        }
        yhat_test.push(draw_hat);
        if let Some(ref mut yp) = y_pred_test {
            yp.push(draw_pred);
        }
    }

    let inv_k = 1.0 / (n_kept as f64);
    let yhat_test_mean = sum_mean.into_iter().map(|v| v * inv_k).collect();

    Ok(BartPredictResult {
        yhat_test,
        yhat_test_mean,
        y_pred_test,
    })
}
