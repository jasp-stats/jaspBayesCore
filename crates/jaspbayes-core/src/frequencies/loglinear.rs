//! Bayesian Log-Linear Regression (`conting::bcct` / `jaspFrequencies::RegressionLogLinearBayesian`).
//!
//! Implements Sabanés Bové & Held (2011) hyper-g / UIP Poisson log-linear RJMCMC with:
//! - Sum-to-zero (`contr.sum`) hierarchical model design matrices
//! - Damped Newton-Raphson MAP (`beta_mode`) with analytic Poisson + SBH/UIP gradient & Hessian
//! - Hierarchical reversible-jump MCMC (`RJ_update`) + IWLS Metropolis-Hastings (`iwls_mh`)
//! - Model posterior probabilities, BMA inclusion probabilities, conditional posterior means,
//!   variances, Chen-Shao HPD intervals, submodel summaries, and posterior predictive X^2 p-values.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Gamma as RandGamma, Poisson as RandPoisson, StandardNormal};
use serde::{Deserialize, Serialize};
use statrs::function::gamma::ln_gamma;

use crate::error::{BfError, Result};
use crate::math::special::LN_SQRT_2PI;
use crate::mixed::diagnostics::hpd_interval_sorted;

/// Prior family for Bayesian log-linear regression (`conting::bcct`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LogLinearPrior {
    /// Sabanés Bové & Held (2011) hyper-g / generalized beta-prime prior on `g = sig`.
    Sbh,
    /// Unit Information Prior (`sig = 1` fixed).
    Uip,
}

/// Column metadata linking each design matrix column (except intercept) to its term & contrast level indices.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogLinearColMeta {
    pub col_index: usize,
    pub term_index: Option<usize>,
    /// Factor indices in `0..n_factors` and their 0-based contrast index `0..L_f-2` (for `contr.sum`).
    pub factor_levels: Vec<(usize, usize)>,
}

/// Visited model summary row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogLinearModelRow {
    pub term_indices: Vec<usize>,
    pub post_prob: f64,
    pub bf10: f64,
}

/// BMA posterior summary for a single design-matrix coefficient.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogLinearCoeffRow {
    pub col_index: usize,
    pub term_index: Option<usize>,
    pub factor_levels: Vec<(usize, usize)>,
    pub post_prob: f64,
    pub post_mean: f64,
    pub post_var: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
}

/// Conditional posterior summary for a single parameter inside a visited submodel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogLinearSubmodelParam {
    pub col_index: usize,
    pub term_index: Option<usize>,
    pub factor_levels: Vec<(usize, usize)>,
    pub post_mean: f64,
    pub post_var: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
}

/// Summary for one visited submodel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogLinearSubmodelResult {
    pub rank: usize,
    pub term_indices: Vec<usize>,
    pub n_draws: usize,
    pub post_prob: f64,
    pub bayesian_p_value: f64,
    pub params: Vec<LogLinearSubmodelParam>,
}

/// Result of Bayesian Log-Linear Regression (`conting::bcct` equivalent).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogLinearResult {
    pub total_models_visited: usize,
    pub n_draws_kept: usize,
    pub accept_rate_rj: f64,
    pub accept_rate_mh: f64,
    pub models: Vec<LogLinearModelRow>,
    pub summaries: Vec<LogLinearCoeffRow>,
    pub submodels: Vec<LogLinearSubmodelResult>,
    pub ci_level: f64,
}

fn build_design_matrix(
    n_obs: usize,
    factor_levels: &[usize],
    factor_indices: &[Vec<usize>],
    terms: &[Vec<usize>],
) -> Result<(DMatrix<f64>, Vec<LogLinearColMeta>, Vec<Vec<usize>>)> {
    let n_factors = factor_levels.len();
    if factor_indices.len() != n_factors {
        return Err(BfError::InvalidInput(
            "factor_indices length must match factor_levels length".into(),
        ));
    }
    for (f, col) in factor_indices.iter().enumerate() {
        if col.len() != n_obs {
            return Err(BfError::InvalidInput(format!(
                "factor_indices[{f}] length {} != n_obs {n_obs}",
                col.len()
            )));
        }
        if factor_levels[f] < 2 {
            return Err(BfError::InvalidInput(format!(
                "Factor {f} must have at least 2 levels"
            )));
        }
        if col.iter().any(|&v| v >= factor_levels[f]) {
            return Err(BfError::InvalidInput(format!(
                "Factor {f} level index out of bounds"
            )));
        }
    }

    // Build contr.sum basis value helper:
    // For factor f with L levels, contrast c in 0..L-2 has +1 at level c, -1 at level L-1, 0 otherwise.
    let contr_sum = |level: usize, l_cnt: usize, c: usize| -> f64 {
        if level == c {
            1.0
        } else if level == l_cnt - 1 {
            -1.0
        } else {
            0.0
        }
    };

    let mut cols: Vec<Vec<f64>> = vec![vec![1.0; n_obs]];
    let mut meta: Vec<LogLinearColMeta> = vec![LogLinearColMeta {
        col_index: 0,
        term_index: None,
        factor_levels: Vec::new(),
    }];
    let mut term_cols: Vec<Vec<usize>> = Vec::with_capacity(terms.len());

    for (ti, term) in terms.iter().enumerate() {
        if term.is_empty() {
            return Err(BfError::InvalidInput("Empty term in loglinear_bf".into()));
        }
        // Enumerate Cartesian product of contrast indices c_r in 0..(L_{f_r} - 1)
        let mut combos: Vec<Vec<(usize, usize)>> = vec![Vec::new()];
        for &f in term {
            if f >= n_factors {
                return Err(BfError::InvalidInput(format!(
                    "Factor index {f} out of range (n_factors={n_factors})"
                )));
            }
            let l_cnt = factor_levels[f];
            let mut next = Vec::with_capacity(combos.len() * (l_cnt - 1));
            for prefix in &combos {
                for c in 0..(l_cnt - 1) {
                    let mut row = prefix.clone();
                    row.push((f, c));
                    next.push(row);
                }
            }
            combos = next;
        }

        let mut tcols = Vec::with_capacity(combos.len());
        for fl_pairs in combos {
            let mut col_vec = vec![1.0; n_obs];
            for &(f, c) in &fl_pairs {
                let l_cnt = factor_levels[f];
                let idx_slice = &factor_indices[f];
                for i in 0..n_obs {
                    col_vec[i] *= contr_sum(idx_slice[i], l_cnt, c);
                }
            }
            let cidx = cols.len();
            tcols.push(cidx);
            cols.push(col_vec);
            meta.push(LogLinearColMeta {
                col_index: cidx,
                term_index: Some(ti),
                factor_levels: fl_pairs,
            });
        }
        term_cols.push(tcols);
    }

    let p_tot = cols.len();
    let x_mat = DMatrix::from_fn(n_obs, p_tot, |r, c| cols[c][r]);
    Ok((x_mat, meta, term_cols))
}

fn poisson_loglik(y: &DVector<f64>, eta: &DVector<f64>) -> Option<f64> {
    let mut ll = 0.0;
    for i in 0..y.len() {
        let ei = eta[i];
        if !ei.is_finite() || ei > 700.0 {
            return None;
        }
        ll += y[i] * ei - ei.exp();
    }
    if ll.is_finite() { Some(ll) } else { None }
}

// @method: freq-loglinear-map
fn find_beta_mode(
    x: &DMatrix<f64>,
    y: &[f64],
    ip_sub: &DMatrix<f64>,
    prior: LogLinearPrior,
    a: f64,
    b: f64,
) -> DVector<f64> {
    let n = x.nrows();
    let d = x.ncols();
    let y_vec = DVector::from_column_slice(y);
    let sy = DVector::from_fn(n, |i, _| (if y[i] > 0.0 { y[i] } else { 1.0 / 6.0 }).ln());
    let mut xtx = x.transpose() * x;
    for i in 0..d {
        xtx[(i, i)] += 1e-8;
    }
    let mut beta = match xtx.cholesky() {
        Some(ch) => ch.solve(&(x.transpose() * &sy)),
        None => DVector::zeros(d),
    };

    let p_non = (d - 1) as f64;
    let coeff = (a + p_non).max(1e-6);

    let eval_neg_logpost = |beta_v: &DVector<f64>| -> f64 {
        let eta = x * beta_v;
        let Some(ll_core) = poisson_loglik(&y_vec, &eta) else {
            return f64::INFINITY;
        };
        let mut ll = ll_core;
        for i in 0..n {
            ll -= ln_gamma(y_vec[i] + 1.0);
        }
        if d <= 1 {
            return -ll;
        }
        let b_sub = beta_v.rows(1, d - 1);
        let quad = b_sub.dot(&(ip_sub * &b_sub));
        let lp = match prior {
            LogLinearPrior::Uip => -0.5 * quad,
            LogLinearPrior::Sbh => {
                let arg = b + quad;
                if arg <= 0.0 || !arg.is_finite() {
                    return f64::INFINITY;
                }
                -0.5 * coeff * arg.ln()
            }
        };
        -(ll + lp)
    };

    let mut cur_obj = eval_neg_logpost(&beta);
    if !cur_obj.is_finite() {
        beta = DVector::zeros(d);
        cur_obj = eval_neg_logpost(&beta);
    }
    for _ in 0..80 {
        let eta = x * &beta;
        if eta.iter().any(|&e| !e.is_finite() || e > 300.0) {
            break;
        }
        let mu = DVector::from_fn(n, |i, _| eta[i].exp());
        let mut grad = -(x.transpose() * (&y_vec - &mu));
        let mut hess = DMatrix::zeros(d, d);
        for i in 0..n {
            let wi = mu[i].max(1e-12);
            let row = x.row(i);
            for r in 0..d {
                let wr = wi * row[r];
                for c in r..d {
                    let v = wr * row[c];
                    hess[(r, c)] += v;
                    if c != r {
                        hess[(c, r)] += v;
                    }
                }
            }
        }

        if d > 1 {
            let b_sub = beta.rows(1, d - 1);
            let sb = ip_sub * &b_sub;
            let quad = b_sub.dot(&sb);
            match prior {
                LogLinearPrior::Uip => {
                    for r in 0..(d - 1) {
                        grad[r + 1] += sb[r];
                        for c in 0..(d - 1) {
                            hess[(r + 1, c + 1)] += ip_sub[(r, c)];
                        }
                    }
                }
                LogLinearPrior::Sbh => {
                    let denom = (b + quad).max(1e-10);
                    let denom2 = denom * denom;
                    for r in 0..(d - 1) {
                        grad[r + 1] += coeff * sb[r] / denom;
                        for c in 0..(d - 1) {
                            hess[(r + 1, c + 1)] +=
                                coeff * (ip_sub[(r, c)] / denom - 2.0 * sb[r] * sb[c] / denom2);
                        }
                    }
                }
            }
        }

        // Solve damped Newton step with positive-definiteness stabilization
        let mut ridge = 1e-8;
        let step_dir = loop {
            let mut h_reg = hess.clone();
            for i in 0..d {
                h_reg[(i, i)] += ridge;
            }
            if let Some(ch) = h_reg.cholesky() {
                break ch.solve(&grad);
            }
            ridge *= 10.0;
            if ridge > 1e4 {
                break grad.clone();
            }
        };

        if step_dir.norm() < 1e-9 {
            break;
        }
        let mut alpha = 1.0;
        let mut accepted = false;
        while alpha > 1e-7 {
            let cand = &beta - &step_dir * alpha;
            let cand_obj = eval_neg_logpost(&cand);
            if cand_obj.is_finite() && cand_obj <= cur_obj + 1e-12 {
                beta = cand;
                cur_obj = cand_obj;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted || (step_dir.norm() * alpha) < 1e-8 {
            break;
        }
    }
    beta
}

fn log_dmvnorm_prec(x: &DVector<f64>, mean: &DVector<f64>, prec_chol: &nalgebra::Cholesky<f64, nalgebra::Dyn>) -> f64 {
    let d = x.len();
    let diff = x - mean;
    let l = prec_chol.l();
    // Since prec = L * L^T, log |prec| = 2 * sum(log L_ii) and diff^T prec diff = || L^T diff ||^2
    let half_logdet: f64 = (0..d).map(|i| l[(i, i)].ln()).sum();
    let lt_diff = l.transpose() * &diff;
    let quad = lt_diff.dot(&lt_diff);
    -(d as f64) * LN_SQRT_2PI + half_logdet - 0.5 * quad
}

fn sample_mvn_from_prec(
    mean: &DVector<f64>,
    prec: &DMatrix<f64>,
    rng: &mut StdRng,
) -> Option<(DVector<f64>, nalgebra::Cholesky<f64, nalgebra::Dyn>)> {
    let d = mean.len();
    let mut jitter = 0.0;
    let chol = loop {
        let mut p = prec.clone();
        if jitter > 0.0 {
            for i in 0..d {
                p[(i, i)] += jitter;
            }
        }
        if let Some(ch) = p.cholesky() {
            break ch;
        }
        jitter = if jitter == 0.0 { 1e-9 } else { jitter * 10.0 };
        if jitter > 1e-1 {
            return None;
        }
    };
    let z = DVector::from_fn(d, |_, _| StandardNormal.sample(rng));
    // prec = L L^T => cov = L^{-T} L^{-1}, so cov^{1/2} z = solve(L^T, z)
    let lt = chol.l().transpose();
    let step = lt.solve_upper_triangular(&z)?;
    Some((mean + step, chol))
}

fn log_prior_beta(beta: &DVector<f64>, ip_active_sub: &DMatrix<f64>, sig: f64) -> f64 {
    let d_sub = ip_active_sub.nrows();
    if d_sub == 0 {
        return 0.0;
    }
    if !sig.is_finite() || sig <= 0.0 {
        return f64::NEG_INFINITY;
    }
    let Some(ch) = ip_active_sub.clone().cholesky() else {
        return f64::NEG_INFINITY;
    };
    let b_sub = beta.rows(1, d_sub);
    let quad = b_sub.dot(&(ip_active_sub * &b_sub)) / sig;
    let logdet_ip = 2.0 * (0..d_sub).map(|i| ch.l()[(i, i)].ln()).sum::<f64>();
    let logdet_prec = logdet_ip - (d_sub as f64) * sig.ln();
    -(d_sub as f64) * LN_SQRT_2PI + 0.5 * logdet_prec - 0.5 * quad
}

fn active_cols_from_terms(active_terms: &[bool], term_cols: &[Vec<usize>]) -> Vec<usize> {
    let mut cols = vec![0usize];
    for (ti, &on) in active_terms.iter().enumerate() {
        if on {
            cols.extend_from_slice(&term_cols[ti]);
        }
    }
    cols
}

fn extract_submatrix(m: &DMatrix<f64>, cols: &[usize]) -> DMatrix<f64> {
    DMatrix::from_fn(cols.len(), cols.len(), |r, c| m[(cols[r], cols[c])])
}

fn extract_columns(x: &DMatrix<f64>, cols: &[usize]) -> DMatrix<f64> {
    let n = x.nrows();
    DMatrix::from_fn(n, cols.len(), |r, c| x[(r, cols[c])])
}

/// Hierarchical `add_term` and `drop_term` matching `conting` marginality rules:
/// - Main effects (`term.len() == 1`) are always kept in the model (matches `conting::drop_term`).
/// - An interaction `t` of order `m >= 2` can be added iff it is off and all `(m-1)`-subsets are on.
/// - An interaction `t` of order `m >= 2` can be dropped iff it is on and no active higher-order term contains it.
// @method: freq-loglinear-hierarchy
fn hierarchical_moves(terms: &[Vec<usize>], active: &[bool]) -> (Vec<usize>, Vec<usize>) {
    let mut active_sets: Vec<(usize, BTreeSet<usize>)> = Vec::new();
    for (ti, (&on, t)) in active.iter().zip(terms.iter()).enumerate() {
        if on {
            active_sets.push((ti, t.iter().copied().collect()));
        }
    }

    let mut can_drop = Vec::new();
    let mut can_add = Vec::new();
    for (ti, t) in terms.iter().enumerate() {
        if t.len() <= 1 {
            continue;
        }
        let t_set: BTreeSet<usize> = t.iter().copied().collect();
        if active[ti] {
            let has_active_superset = active_sets.iter().any(|(oi, oset)| {
                *oi != ti && oset.len() > t_set.len() && t_set.is_subset(oset)
            });
            if !has_active_superset {
                can_drop.push(ti);
            }
        } else {
            // Check all immediate (order - 1) subsets are active
            let mut all_sub_on = true;
            for &drop_f in t {
                let mut sub = t_set.clone();
                sub.remove(&drop_f);
                if !active_sets.iter().any(|(_, oset)| *oset == sub) {
                    all_sub_on = false;
                    break;
                }
            }
            if all_sub_on {
                can_add.push(ti);
            }
        }
    }
    (can_drop, can_add)
}

// @method: freq-loglinear-iwls-mh
fn iwls_mh_step(
    y: &DVector<f64>,
    curr_x: &DMatrix<f64>,
    curr_beta: &DVector<f64>,
    iprior_var: &DMatrix<f64>,
    rng: &mut StdRng,
) -> (DVector<f64>, bool) {
    let n = y.len();
    let d = curr_x.ncols();

    let build_proposal = |b: &DVector<f64>| -> Option<(DVector<f64>, DMatrix<f64>, f64)> {
        let lp = curr_x * b;
        // Exact unclamped target Poisson log-likelihood for valid MH detailed balance
        let ll = poisson_loglik(y, &lp)?;
        let mut w = DVector::zeros(n);
        let mut z = DVector::zeros(n);
        for i in 0..n {
            // Symmetric clamping only inside Gaussian proposal approximation q(. | b)
            let eta_c = lp[i].clamp(-25.0, 25.0);
            let mu_c = eta_c.exp();
            w[i] = mu_c.max(1e-10);
            z[i] = eta_c + (y[i] - mu_c) / w[i];
        }
        let mut ic = iprior_var.clone();
        for i in 0..n {
            let wi = w[i];
            let row = curr_x.row(i);
            for r in 0..d {
                let wr = wi * row[r];
                for c in r..d {
                    let v = wr * row[c];
                    ic[(r, c)] += v;
                    if c != r {
                        ic[(c, r)] += v;
                    }
                }
            }
        }
        let ch = ic.clone().cholesky()?;
        let mut xtwz = DVector::zeros(d);
        for i in 0..n {
            let wz = w[i] * z[i];
            for r in 0..d {
                xtwz[r] += curr_x[(i, r)] * wz;
            }
        }
        let m = ch.solve(&xtwz);
        Some((m, ic, ll))
    };

    let Some((curr_m, curr_ic, curr_ll)) = build_proposal(curr_beta) else {
        return (curr_beta.clone(), false);
    };
    let Some((prop_beta, curr_chol)) = sample_mvn_from_prec(&curr_m, &curr_ic, rng) else {
        return (curr_beta.clone(), false);
    };
    let Some((prop_m, prop_ic, prop_ll)) = build_proposal(&prop_beta) else {
        return (curr_beta.clone(), false);
    };
    let Some(prop_chol) = prop_ic.clone().cholesky() else {
        return (curr_beta.clone(), false);
    };

    let quad_prior = |b: &DVector<f64>| -> f64 {
        if d <= 1 {
            return 0.0;
        }
        let b_sub = b.rows(1, d - 1);
        let ip_sub = iprior_var.view((1, 1), (d - 1, d - 1));
        0.5 * b_sub.dot(&(ip_sub * &b_sub))
    };

    let log_top = prop_ll - quad_prior(&prop_beta) + log_dmvnorm_prec(curr_beta, &prop_m, &prop_chol);
    let log_bot = curr_ll - quad_prior(curr_beta) + log_dmvnorm_prec(&prop_beta, &curr_m, &curr_chol);
    let u: f64 = rng.gen_range(1e-15_f64..1.0);
    if u.ln() <= log_top - log_bot {
        (prop_beta, true)
    } else {
        (curr_beta.clone(), false)
    }
}

/// Bayesian Log-Linear Regression via hierarchical RJMCMC (`conting::bcct`).
// @method: freq-loglinear-bf
#[allow(clippy::too_many_arguments)]
pub fn loglinear_bf(
    counts: &[f64],
    factor_levels: &[usize],
    factor_indices: &[Vec<usize>],
    terms: &[Vec<usize>],
    prior: LogLinearPrior,
    prior_shape: f64,
    prior_scale: f64,
    n_samples: usize,
    n_burnin: usize,
    null_move_prob: f64,
    ci_level: f64,
    seed: u64,
) -> Result<LogLinearResult> {
    let n = counts.len();
    if n == 0 {
        return Err(BfError::InsufficientData("Counts vector cannot be empty".into()));
    }
    if counts.iter().any(|&c| c < 0.0 || !c.is_finite()) {
        return Err(BfError::InvalidInput(
            "Counts must be finite and non-negative".into(),
        ));
    }
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(BfError::InvalidInput("ci_level must be in (0, 1)".into()));
    }
    if terms.is_empty() {
        return Err(BfError::InvalidInput(
            "At least one term is required for loglinear_bf".into(),
        ));
    }
    if n_samples == 0 {
        return Err(BfError::InvalidInput("n_samples must be >= 1".into()));
    }
    if n_burnin >= n_samples {
        return Err(BfError::InvalidInput(
            "n_burnin must be strictly less than n_samples".into(),
        ));
    }
    if !prior_shape.is_finite() || !prior_scale.is_finite() || prior_scale < 0.0 {
        return Err(BfError::InvalidInput(
            "prior_shape must be finite and prior_scale must be finite and >= 0".into(),
        ));
    }
    if !null_move_prob.is_finite() || !(0.0..=1.0).contains(&null_move_prob) {
        return Err(BfError::InvalidInput(
            "null_move_prob must be in [0, 1]".into(),
        ));
    }
    let total_iters = n_samples;
    let burnin = n_burnin;

    // Ensure canonical sorted factor indices per term and deduplicate preserving order
    let mut norm_terms: Vec<Vec<usize>> = Vec::with_capacity(terms.len());
    let mut seen_terms: BTreeSet<Vec<usize>> = BTreeSet::new();
    for t in terms {
        let mut v = t.clone();
        v.sort_unstable();
        v.dedup();
        if seen_terms.insert(v.clone()) {
            norm_terms.push(v);
        }
    }

    let (big_x, col_meta, term_cols) =
        build_design_matrix(n, factor_levels, factor_indices, &norm_terms)?;
    if prior == LogLinearPrior::Sbh && prior_scale == 0.0 {
        let min_d_sub: usize = norm_terms
            .iter()
            .enumerate()
            .filter(|(_, t)| t.len() == 1)
            .map(|(ti, _)| term_cols[ti].len())
            .sum();
        if min_d_sub > 0 && (min_d_sub as f64) + prior_shape <= 0.0 {
            return Err(BfError::InvalidInput(format!(
                "Improper SBH prior: prior_scale == 0 requires min_d_sub ({min_d_sub}) + prior_shape ({prior_shape}) > 0"
            )));
        }
    }
    let p_tot = big_x.ncols();
    let y_vec = DVector::from_column_slice(counts);

    let mut ip_full = (big_x.transpose() * &big_x) / (n as f64);
    for i in 0..p_tot {
        ip_full[(i, 0)] = 0.0;
        ip_full[(0, i)] = 0.0;
    }
    let ip_full_sub = if p_tot > 1 {
        ip_full.view((1, 1), (p_tot - 1, p_tot - 1)).into_owned()
    } else {
        DMatrix::zeros(0, 0)
    };

    let bmode = find_beta_mode(&big_x, counts, &ip_full_sub, prior, prior_shape, prior_scale);
    let eta_hat = &big_x * &bmode;
    let w_hat = DVector::from_fn(n, |i, _| eta_hat[i].clamp(-25.0, 25.0).exp().max(1e-10));

    let mut curr_terms = vec![true; norm_terms.len()];
    let mut curr_cols = active_cols_from_terms(&curr_terms, &term_cols);
    let mut curr_beta = DVector::from_fn(curr_cols.len(), |i, _| bmode[curr_cols[i]]);
    let mut curr_sig = 1.0_f64;

    let mut rng = StdRng::seed_from_u64(seed);
    let mut model_history: Vec<Vec<bool>> = Vec::with_capacity(total_iters);
    let mut beta_history: Vec<Vec<f64>> = Vec::with_capacity(total_iters);
    let mut rj_accepts = 0usize;
    let mut rj_trials = 0usize;
    let mut mh_accepts = 0usize;
    let mut mh_trials = 0usize;

    for _it in 0..total_iters {
        let (can_drop, can_add) = hierarchical_moves(&norm_terms, &curr_terms);
        let total_choices = can_drop.len() + can_add.len();
        let do_null = total_choices == 0 || rng.gen_range(0.0_f64..1.0) <= null_move_prob;

        if do_null {
            let curr_x = extract_columns(&big_x, &curr_cols);
            let curr_ip = extract_submatrix(&ip_full, &curr_cols) / curr_sig.max(1e-12);
            let (nb, acc) = iwls_mh_step(&y_vec, &curr_x, &curr_beta, &curr_ip, &mut rng);
            curr_beta = nb;
            mh_trials += 1;
            if acc {
                mh_accepts += 1;
            }
        } else {
            rj_trials += 1;
            let pick = rng.gen_range(0..total_choices);
            let (prop_ti, is_drop) = if pick < can_drop.len() {
                (can_drop[pick], true)
            } else {
                (can_add[pick - can_drop.len()], false)
            };
            let mut prop_terms = curr_terms.clone();
            prop_terms[prop_ti] = !is_drop;
            let prop_cols = active_cols_from_terms(&prop_terms, &term_cols);
            let (rev_drop, rev_add) = hierarchical_moves(&norm_terms, &prop_terms);
            let rev_choices = rev_drop.len() + rev_add.len();
            if rev_choices == 0 {
                // Unreachable in valid hierarchical lattices, but never fake rev_choices = 1
                continue;
            }
            let rho_bot = (1.0 - null_move_prob) / (total_choices as f64);
            let rho_top = (1.0 - null_move_prob) / (rev_choices as f64);

            let curr_x = extract_columns(&big_x, &curr_cols);
            let prop_x = extract_columns(&big_x, &prop_cols);
            let diff_cols = &term_cols[prop_ti];
            let s_mat = extract_columns(&big_x, diff_cols);

            let small_x = if is_drop { &prop_x } else { &curr_x };
            let d_small = small_x.ncols();
            let mut xwx = DMatrix::zeros(d_small, d_small);
            for i in 0..n {
                let wi = w_hat[i];
                let row = small_x.row(i);
                for r in 0..d_small {
                    let wr = wi * row[r];
                    for c in r..d_small {
                        let v = wr * row[c];
                        xwx[(r, c)] += v;
                        if c != r {
                            xwx[(c, r)] += v;
                        }
                    }
                }
            }
            if let Some(xwx_chol) = xwx.cholesky() {
                let xw = DMatrix::from_fn(d_small, n, |r, c| small_x[(c, r)] * w_hat[c]);
                let xwx_inv_xw = xwx_chol.solve(&xw);
                let ds = diff_cols.len();
                let sw = DMatrix::from_fn(ds, n, |r, c| s_mat[(c, r)] * w_hat[c]);
                let swip = &sw - (&sw * small_x) * &xwx_inv_xw;
                let sig1_prec = &swip * &s_mat;
                let mu1_rhs = &swip * &eta_hat;
                if let Some(sig1_chol) = sig1_prec.clone().cholesky() {
                    let mu1 = sig1_chol.solve(&mu1_rhs);
                    let curr_ip = extract_submatrix(&ip_full, &curr_cols);
                    let prop_ip = extract_submatrix(&ip_full, &prop_cols);
                    let curr_ip_sub = curr_ip.view((1, 1), (curr_cols.len() - 1, curr_cols.len() - 1)).into_owned();
                    let prop_ip_sub = prop_ip.view((1, 1), (prop_cols.len() - 1, prop_cols.len() - 1)).into_owned();

                    if is_drop {
                        // Partition curr_beta into beta_1 (in prop) and beta_2 (dropped)
                        let prop_set: BTreeSet<usize> = prop_cols.iter().copied().collect();
                        let mut beta_1 = Vec::with_capacity(prop_cols.len());
                        let mut beta_2 = Vec::with_capacity(diff_cols.len());
                        for (idx, &c) in curr_cols.iter().enumerate() {
                            if prop_set.contains(&c) {
                                beta_1.push(curr_beta[idx]);
                            } else {
                                beta_2.push(curr_beta[idx]);
                            }
                        }
                        let b1_v = DVector::from_vec(beta_1);
                        let b2_v = DVector::from_vec(beta_2);
                        let prop_beta = &b1_v + &xwx_inv_xw * (&s_mat * &b2_v);

                        let curr_lp = &curr_x * &curr_beta;
                        let prop_lp = &prop_x * &prop_beta;
                        if let (Some(prop_ll), Some(curr_ll)) =
                            (poisson_loglik(&y_vec, &prop_lp), poisson_loglik(&y_vec, &curr_lp))
                        {
                            let top = prop_ll + log_prior_beta(&prop_beta, &prop_ip_sub, curr_sig);
                            let bot = curr_ll + log_prior_beta(&curr_beta, &curr_ip_sub, curr_sig);
                            let jac = log_dmvnorm_prec(&b2_v, &mu1, &sig1_chol);
                            let log_acc = (rho_top / rho_bot).ln() + top - bot + jac;
                            let u: f64 = rng.gen_range(1e-15_f64..1.0);
                            if log_acc.is_finite() && u.ln() <= log_acc {
                                curr_terms = prop_terms;
                                curr_cols = prop_cols;
                                curr_beta = prop_beta;
                                rj_accepts += 1;
                            }
                        }
                    } else if let Some((u1, _)) = sample_mvn_from_prec(&mu1, &sig1_prec, &mut rng) {
                        let shifted = &curr_beta - &xwx_inv_xw * (&s_mat * &u1);
                        let curr_set: BTreeSet<usize> = curr_cols.iter().copied().collect();
                        let mut prop_beta_vec = vec![0.0; prop_cols.len()];
                        let mut ci = 0usize;
                        let mut ui = 0usize;
                        for (pi, &pc) in prop_cols.iter().enumerate() {
                            if curr_set.contains(&pc) {
                                prop_beta_vec[pi] = shifted[ci];
                                ci += 1;
                            } else {
                                prop_beta_vec[pi] = u1[ui];
                                ui += 1;
                            }
                        }
                        let prop_beta = DVector::from_vec(prop_beta_vec);
                        let curr_lp = &curr_x * &curr_beta;
                        let prop_lp = &prop_x * &prop_beta;
                        if let (Some(prop_ll), Some(curr_ll)) =
                            (poisson_loglik(&y_vec, &prop_lp), poisson_loglik(&y_vec, &curr_lp))
                        {
                            let top = prop_ll + log_prior_beta(&prop_beta, &prop_ip_sub, curr_sig);
                            let bot = curr_ll + log_prior_beta(&curr_beta, &curr_ip_sub, curr_sig);
                            let jac = -log_dmvnorm_prec(&u1, &mu1, &sig1_chol);
                            let log_acc = (rho_top / rho_bot).ln() + top - bot + jac;
                            let u: f64 = rng.gen_range(1e-15_f64..1.0);
                            if log_acc.is_finite() && u.ln() <= log_acc {
                                curr_terms = prop_terms;
                                curr_cols = prop_cols;
                                curr_beta = prop_beta;
                                rj_accepts += 1;
                            }
                        }
                    }
                }
            }
        }

        // Update SBH scale parameter `sig = g` via conjugate Inverse-Gamma Gibbs step
        if prior == LogLinearPrior::Sbh && curr_cols.len() > 1 {
            let d_sub = curr_cols.len() - 1;
            let curr_ip = extract_submatrix(&ip_full, &curr_cols);
            let ip_sub = curr_ip.view((1, 1), (d_sub, d_sub));
            let b_sub = curr_beta.rows(1, d_sub);
            let quad = b_sub.dot(&(ip_sub * &b_sub));
            let shape = 0.5 * ((d_sub as f64) + prior_shape);
            let rate = (0.5 * (prior_scale + quad)).max(1e-300);
            if shape > 0.0 && shape.is_finite() && rate.is_finite() {
                if let Ok(gdist) = RandGamma::new(shape, 1.0) {
                    let g_unit = gdist.sample(&mut rng).max(1e-300);
                    let sig_new = rate / g_unit;
                    if sig_new.is_finite() && sig_new > 0.0 {
                        curr_sig = sig_new;
                    }
                }
            }
        }

        let mut full_b = vec![f64::NAN; p_tot];
        for (&col, &val) in curr_cols.iter().zip(curr_beta.iter()) {
            full_b[col] = val;
        }
        model_history.push(curr_terms.clone());
        beta_history.push(full_b);
    }

    // Burned-in draws for model probabilities, parameter summaries, and submodel checks (PR #367)
    let kept_models = &model_history[burnin..];
    let kept_betas = &beta_history[burnin..];
    let n_kept = kept_betas.len();
    let n_kept_f = n_kept.max(1) as f64;

    let mut counts_map: BTreeMap<Vec<bool>, usize> = BTreeMap::new();
    for m in kept_models {
        *counts_map.entry(m.clone()).or_insert(0) += 1;
    }
    let mut mod_entries: Vec<(Vec<bool>, usize)> = counts_map.into_iter().collect();
    mod_entries.sort_by(|a, b| b.1.cmp(&a.1));

    let max_prob = (mod_entries[0].1 as f64) / n_kept_f;
    let models: Vec<LogLinearModelRow> = mod_entries
        .iter()
        .map(|(mask, cnt)| {
            let p = (*cnt as f64) / n_kept_f;
            let term_indices = mask
                .iter()
                .enumerate()
                .filter_map(|(i, &on)| if on { Some(i) } else { None })
                .collect();
            LogLinearModelRow {
                term_indices,
                post_prob: p,
                bf10: if max_prob > 0.0 { p / max_prob } else { 1.0 },
            }
        })
        .collect();

    let mut summaries = Vec::with_capacity(p_tot);
    for col in 0..p_tot {
        let mut active_draws: Vec<f64> = kept_betas
            .iter()
            .filter_map(|r| {
                let v = r[col];
                if v.is_finite() { Some(v) } else { None }
            })
            .collect();
        let p_incl = (active_draws.len() as f64) / (n_kept as f64);
        let (mean, var, lo, hi) = summarize_active_draws(&mut active_draws, ci_level);
        summaries.push(LogLinearCoeffRow {
            col_index: col_meta[col].col_index,
            term_index: col_meta[col].term_index,
            factor_levels: col_meta[col].factor_levels.clone(),
            post_prob: p_incl,
            post_mean: mean,
            post_var: var,
            ci_lower: lo,
            ci_upper: hi,
        });
    }

    // Submodel summaries ranked by post-burnin frequency
    let mut kept_counts: BTreeMap<Vec<bool>, Vec<usize>> = BTreeMap::new();
    for (idx, m) in kept_models.iter().enumerate() {
        kept_counts.entry(m.clone()).or_default().push(idx);
    }
    let mut kept_ranked: Vec<(Vec<bool>, Vec<usize>)> = kept_counts.into_iter().collect();
    kept_ranked.sort_by(|a, b| b.1.len().cmp(&a.1.len()));

    let mut submodels = Vec::with_capacity(kept_ranked.len());
    for (rank_i, (mask, draw_indices)) in kept_ranked.into_iter().enumerate() {
        let active_cols = active_cols_from_terms(&mask, &term_cols);
        let active_x = extract_columns(&big_x, &active_cols);
        let sub_prob = (draw_indices.len() as f64) / (n_kept as f64);

        let mut params = Vec::with_capacity(active_cols.len());
        for &c in &active_cols {
            let mut vals: Vec<f64> = draw_indices
                .iter()
                .filter_map(|&di| {
                    let v = kept_betas[di][c];
                    if v.is_finite() { Some(v) } else { None }
                })
                .collect();
            let (mean, var, lo, hi) = summarize_active_draws(&mut vals, ci_level);
            params.push(LogLinearSubmodelParam {
                col_index: col_meta[c].col_index,
                term_index: col_meta[c].term_index,
                factor_levels: col_meta[c].factor_levels.clone(),
                post_mean: mean,
                post_var: var,
                ci_lower: lo,
                ci_upper: hi,
            });
        }

        // Posterior predictive Pearson chi-squared p-value (matching conting::sub_model)
        let mut p_exceed = 0usize;
        for &di in &draw_indices {
            let b_sub = DVector::from_fn(active_cols.len(), |r, _| kept_betas[di][active_cols[r]]);
            let eta = &active_x * &b_sub;
            let mut t_obs = 0.0;
            let mut t_pred = 0.0;
            for j in 0..n {
                let mu = if eta[j] > 700.0 {
                    1e300
                } else {
                    eta[j].exp().max(1e-300)
                };
                t_obs += (counts[j] - mu).powi(2) / mu;
                let y_rep = if mu > 1e9 {
                    let z: f64 = StandardNormal.sample(&mut rng);
                    (mu + mu.sqrt() * z).round().max(0.0)
                } else if let Ok(pdist) = RandPoisson::new(mu) {
                    pdist.sample(&mut rng)
                } else {
                    mu
                };
                t_pred += (y_rep - mu).powi(2) / mu;
            }
            if t_pred > t_obs {
                p_exceed += 1;
            }
        }
        let bayesian_p = (p_exceed as f64) / (draw_indices.len().max(1) as f64);

        let term_indices = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &on)| if on { Some(i) } else { None })
            .collect();
        let n_sub_draws = draw_indices.len();
        submodels.push(LogLinearSubmodelResult {
            rank: rank_i + 1,
            term_indices,
            n_draws: n_sub_draws,
            post_prob: sub_prob,
            bayesian_p_value: bayesian_p,
            params,
        });
    }

    Ok(LogLinearResult {
        total_models_visited: models.len(),
        n_draws_kept: n_kept,
        accept_rate_rj: if rj_trials > 0 {
            (rj_accepts as f64) / (rj_trials as f64)
        } else {
            1.0
        },
        accept_rate_mh: if mh_trials > 0 {
            (mh_accepts as f64) / (mh_trials as f64)
        } else {
            1.0
        },
        models,
        summaries,
        submodels,
        ci_level,
    })
}

fn summarize_active_draws(draws: &mut [f64], ci_level: f64) -> (f64, f64, f64, f64) {
    let n = draws.len();
    if n == 0 {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let nf = n as f64;
    let mean = draws.iter().sum::<f64>() / nf;
    if n < 2 {
        return (mean, f64::NAN, f64::NAN, f64::NAN);
    }
    let var = draws.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (nf - 1.0);
    draws.sort_by(|a, b| a.total_cmp(b));
    let (lo, hi) = hpd_interval_sorted(draws, ci_level);
    (mean, var, lo, hi)
}
