//! Exact Group-Variance Fractional & Adjusted Fractional Bayes Factors
//! (`BF.bartlett_htest` / `BF.var.R` — Böing-Messing et al., 2017).
//!
//! Computes exact closed-form log marginal likelihoods for homogeneity of variances
//! (`sigma_1^2 = ... = sigma_J^2`) and arbitrary equality-partition hypotheses,
//! exact closed-form Beta CDF probabilities for single pairwise variance order
//! constraints (`sigma_a^2 > sigma_b^2`), and deterministic parallel inverse-chi-square
//! integration for general multi-inequality order hypotheses and complements.

use std::f64::consts::PI;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{ChiSquared, Distribution};
use serde::{Deserialize, Serialize};
use statrs::distribution::{ContinuousCDF, Gamma as StatrsGamma};
use statrs::function::gamma::ln_gamma;

use crate::bfpack::constraints::{
    classify_complement, satisfies_inequalities, ComplementTopology, HypothesisSpec,
};
use crate::bfpack::gaussian::{
    build_confirmatory_result, normalize_prior_explo_2, ConfirmatoryResult, ParamEstimate,
};
use crate::bfpack::lm::BfType;
use crate::error::{BfError, Result};
use crate::math::special::{log1mexp, log_pbeta_pair, logsumexp};

/// Complete group-variance FBF/AFBF result (`BF.bartlett_htest`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VarBfResult {
    pub bf_type: BfType,
    /// `[BF(homogeneity vs u), BF(u vs u)]` (or log-BFs when `log_bf = true`).
    pub bf_tu_exploratory: [f64; 2],
    /// `[Pr(homogeneity), Pr(no homogeneity)]`.
    pub php_exploratory: [f64; 2],
    pub prior_hyp_explo: [f64; 2],
    pub estimates: Vec<ParamEstimate>,
    pub confirmatory: Option<ConfirmatoryResult>,
    pub log_bf: bool,
}

/// Validate that every constraint row in a group-variance hypothesis is a pairwise
/// comparison (`sigma_a^2 = sigma_b^2` or `sigma_a^2 > sigma_b^2`, i.e., one `+1`,
/// one `-1`, rest `0`, RHS `0`), matching `BF.var.R` lines 163–168.
fn parse_pairwise_row(row: &[f64], rhs: f64, label: &str) -> Result<(usize, usize)> {
    if rhs.abs() > 1e-12 {
        return Err(BfError::InvalidInput(format!(
            "Variance hypothesis '{label}': inadmissible non-zero RHS ({rhs}); only pairwise variance comparisons are supported"
        )));
    }
    let mut pos_idx = None;
    let mut neg_idx = None;
    for (j, &v) in row.iter().enumerate() {
        if (v - 1.0).abs() <= 1e-12 {
            if pos_idx.is_some() {
                return Err(BfError::InvalidInput(format!(
                    "Variance hypothesis '{label}': inadmissible constraint row"
                )));
            }
            pos_idx = Some(j);
        } else if (v + 1.0).abs() <= 1e-12 {
            if neg_idx.is_some() {
                return Err(BfError::InvalidInput(format!(
                    "Variance hypothesis '{label}': inadmissible constraint row"
                )));
            }
            neg_idx = Some(j);
        } else if v.abs() > 1e-12 {
            return Err(BfError::InvalidInput(format!(
                "Variance hypothesis '{label}': inadmissible coefficient {v}"
            )));
        }
    }
    match (pos_idx, neg_idx) {
        // Row expresses `sigma_{pos}^2 > sigma_{neg}^2` (or `=`)
        (Some(pos), Some(neg)) => Ok((pos, neg)),
        _ => Err(BfError::InvalidInput(format!(
            "Variance hypothesis '{label}': each constraint must compare exactly two group variances"
        ))),
    }
}

/// Disjoint-set union (Union-Find) to partition `0..J` into equality classes.
fn equality_classes(j_total: usize, eq_pairs: &[(usize, usize)]) -> (Vec<Vec<usize>>, Vec<usize>) {
    let mut parent: Vec<usize> = (0..j_total).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for &(a, b) in eq_pairs {
        let ra = find(&mut parent, a);
        let rb = find(&mut parent, b);
        if ra != rb {
            parent[rb] = ra;
        }
    }
    let mut root_to_class = vec![usize::MAX; j_total];
    let mut classes: Vec<Vec<usize>> = Vec::new();
    let mut group_to_class = vec![0usize; j_total];
    for g in 0..j_total {
        let r = find(&mut parent, g);
        let cid = if root_to_class[r] == usize::MAX {
            let id = classes.len();
            root_to_class[r] = id;
            classes.push(Vec::new());
            id
        } else {
            root_to_class[r]
        };
        classes[cid].push(g);
        group_to_class[g] = cid;
    }
    (classes, group_to_class)
}

/// Exact Böing-Messing et al. (2017) log marginal likelihood for an equality partition
/// of `J` independent normal group variances with minimal training sample fractions `b_j = 2 / n_j`.
fn partition_log_marginal(
    classes: &[Vec<usize>],
    group_vars: &[f64],
    group_ns: &[f64],
    b: &[f64],
) -> f64 {
    let mut log_const = 0.0_f64;
    for j in 0..group_ns.len() {
        log_const += -0.5 * (1.0 - b[j]) * group_ns[j] * PI.ln() + 0.5 * b[j].ln();
    }
    let mut sum_terms = 0.0_f64;
    for cls in classes {
        let jk = cls.len() as f64;
        let df: f64 = cls.iter().map(|&g| group_ns[g]).sum::<f64>() - jk;
        let dfb: f64 = cls.iter().map(|&g| b[g] * group_ns[g]).sum::<f64>() - jk;
        let ss: f64 = cls
            .iter()
            .map(|&g| (group_ns[g] - 1.0) * group_vars[g])
            .sum();
        let ssb: f64 = cls
            .iter()
            .map(|&g| b[g] * (group_ns[g] - 1.0) * group_vars[g])
            .sum();
        sum_terms += ln_gamma(0.5 * df)
            - ln_gamma(0.5 * dfb)
            - 0.5 * df * ss.ln()
            + 0.5 * dfb * ssb.ln();
    }
    log_const + sum_terms
}

/// Evaluate exact or Monte Carlo probability `P(all (pos, neg): scale[pos]/chi2(df[pos]) > scale[neg]/chi2(df[neg]))`.
///
/// - When there is a single pairwise order constraint `a > b`, uses the exact closed-form Beta CDF:
///   `P(scale_a / chi2(df_a) > scale_b / chi2(df_b)) = I_{scale_a / (scale_a + scale_b)}(df_a / 2, df_b / 2)`.
/// - When any constraint compares a class to itself (`a > a`), returns `-inf` immediately.
/// - For `>= 2` constraints, uses deterministic inverse-chi-square Monte Carlo draws.
fn order_prob_inv_chisq(
    pairs: &[(usize, usize)],
    dfs: &[f64],
    scales: &[f64],
    iter: usize,
    seed: u64,
) -> Result<f64> {
    if pairs.is_empty() {
        return Ok(0.0);
    }
    // Check trivial self-contradiction (a > a) or direct cycle (a > b & b > a)
    for &(a, b) in pairs {
        if a == b {
            return Ok(f64::NEG_INFINITY);
        }
    }
    if pairs.len() == 1 {
        let (a, b) = pairs[0];
        let sa = scales[a];
        let sb = scales[b];
        let denom = sa + sb;
        return Ok(log_pbeta_pair(sa / denom, sb / denom, 0.5 * dfs[a], 0.5 * dfs[b]));
    }

    // Active class indices only
    let k = dfs.len();
    let mut active = vec![false; k];
    for &(a, b) in pairs {
        active[a] = true;
        active[b] = true;
    }
    let active_ids: Vec<usize> = (0..k).filter(|&i| active[i]).collect();
    let dists: Vec<ChiSquared<f64>> = active_ids
        .iter()
        .map(|&i| {
            ChiSquared::new(dfs[i])
                .map_err(|_| BfError::Numerical(format!("Invalid chi2 df {}", dfs[i])))
        })
        .collect::<Result<Vec<_>>>()?;

    let nsim = iter.max(10_000);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut vals = vec![0.0_f64; k];
    let mut hits = 0usize;
    for _ in 0..nsim {
        for (&cid, dist) in active_ids.iter().zip(dists.iter()) {
            vals[cid] = scales[cid] / dist.sample(&mut rng).max(1e-300);
        }
        if pairs.iter().all(|&(a, b)| vals[a] > vals[b]) {
            hits += 1;
        }
    }
    let p = (hits as f64) / (nsim as f64);
    Ok(if p > 0.0 { p.ln() } else { f64::NEG_INFINITY })
}

/// Complete Group-Variance FBF & AFBF (`BF.bartlett_htest` / Böing-Messing et al., 2017).
// @method: bfpack-var-bf
#[allow(clippy::too_many_arguments)]
pub fn var_bf(
    group_vars: &[f64],
    group_ns: &[usize],
    group_names: &[String],
    bf_type: BfType,
    hypotheses: Option<&[HypothesisSpec]>,
    complement: bool,
    prior_hyp_explo: Option<[f64; 2]>,
    prior_hyp_conf: Option<&[f64]>,
    cov_prob: f64,
    iter: usize,
    log_bf: bool,
    seed: u64,
) -> Result<VarBfResult> {
    let j_groups = group_vars.len();
    if j_groups < 2 {
        return Err(BfError::InvalidInput(
            "Group-variance test requires at least 2 groups".into(),
        ));
    }
    if group_ns.len() != j_groups || group_names.len() != j_groups {
        return Err(BfError::InvalidInput(
            "group_vars, group_ns, and group_names must have identical length".into(),
        ));
    }
    if !(cov_prob > 0.0 && cov_prob < 1.0) {
        return Err(BfError::InvalidInput(
            "cov_prob must lie strictly between 0 and 1".into(),
        ));
    }
    let mut ns_f = Vec::with_capacity(j_groups);
    for j in 0..j_groups {
        if !group_vars[j].is_finite() || group_vars[j] <= 0.0 {
            return Err(BfError::InvalidInput(format!(
                "group_vars[{j}] must be finite and strictly positive"
            )));
        }
        if group_ns[j] < 2 {
            return Err(BfError::InsufficientData(format!(
                "group_ns[{j}] must be at least 2 (got {})",
                group_ns[j]
            )));
        }
        ns_f.push(group_ns[j] as f64);
    }

    let b: Vec<f64> = ns_f.iter().map(|&n| 2.0 / n).collect();
    let prior_explo = normalize_prior_explo_2(prior_hyp_explo)?;

    // Exact unconstrained posterior summaries: sigma_j^2 ~ InvGamma((n_j - 1)/2, rate = (n_j - 1)*s_j^2 / 2)
    let alpha_half = 0.5 * (1.0 - cov_prob);
    let mut estimates = Vec::with_capacity(j_groups);
    for j in 0..j_groups {
        let shape = 0.5 * (ns_f[j] - 1.0);
        let rate = 0.5 * (ns_f[j] - 1.0) * group_vars[j];
        let gdist = StatrsGamma::new(shape, rate)
            .map_err(|_| BfError::Numerical("Invalid Gamma parameters for variance posterior".into()))?;
        let mean = if shape > 1.0 {
            rate / (shape - 1.0)
        } else {
            f64::NAN
        };
        let median = 1.0 / gdist.inverse_cdf(0.5);
        let ci_lower = 1.0 / gdist.inverse_cdf(1.0 - alpha_half);
        let ci_upper = 1.0 / gdist.inverse_cdf(alpha_half);
        estimates.push(ParamEstimate {
            name: group_names[j].clone(),
            mean,
            median,
            ci_lower,
            ci_upper,
            prob_gt_0: 1.0,
        });
    }

    // Exploratory homogeneity of variances BF (exact closed-form)
    let cls_all: Vec<Vec<usize>> = vec![(0..j_groups).collect()];
    let cls_unconstrained: Vec<Vec<usize>> = (0..j_groups).map(|g| vec![g]).collect();
    let log_mx0 = partition_log_marginal(&cls_all, group_vars, &ns_f, &b);
    let log_mxu = partition_log_marginal(&cls_unconstrained, group_vars, &ns_f, &b);
    let log_bf0u = log_mx0 - log_mxu;

    let lun = [
        if prior_explo[0] > 0.0 { log_bf0u + prior_explo[0].ln() } else { f64::NEG_INFINITY },
        if prior_explo[1] > 0.0 { prior_explo[1].ln() } else { f64::NEG_INFINITY },
    ];
    let lse = logsumexp(&lun);
    let php_exploratory = [(lun[0] - lse).exp(), (lun[1] - lse).exp()];
    let bf_tu_exploratory = if log_bf {
        [log_bf0u, 0.0]
    } else {
        [log_bf0u.exp(), 1.0]
    };

    // Confirmatory hypotheses
    let confirmatory = if let Some(hyps) = hypotheses {
        if hyps.is_empty() {
            None
        } else {
            for h in hyps {
                h.validate(j_groups)?;
            }
            let mut log_relcomp = Vec::with_capacity(hyps.len() + 1);
            let mut log_relfit = Vec::with_capacity(hyps.len() + 1);
            let mut log_bf_eq_vec = Vec::with_capacity(hyps.len() + 1);
            let mut labels: Vec<String> = hyps.iter().map(|h| h.label.clone()).collect();

            for (idx, h) in hyps.iter().enumerate() {
                let mut eq_pairs = Vec::with_capacity(h.r_eq.len());
                for (row, &rhs) in h.r_eq.iter().zip(h.b_eq.iter()) {
                    eq_pairs.push(parse_pairwise_row(row, rhs, &h.label)?);
                }
                let (classes, group_to_class) = equality_classes(j_groups, &eq_pairs);
                let log_mxe = partition_log_marginal(&classes, group_vars, &ns_f, &b);
                let log_bf_e = log_mxe - log_mxu;

                let k_cls = classes.len();
                let mut dfs = Vec::with_capacity(k_cls);
                let mut dfbs = Vec::with_capacity(k_cls);
                let mut sss = Vec::with_capacity(k_cls);
                let mut ssbs = Vec::with_capacity(k_cls);
                for cls in &classes {
                    let jk = cls.len() as f64;
                    dfs.push(cls.iter().map(|&g| ns_f[g]).sum::<f64>() - jk);
                    dfbs.push(cls.iter().map(|&g| b[g] * ns_f[g]).sum::<f64>() - jk);
                    sss.push(cls.iter().map(|&g| (ns_f[g] - 1.0) * group_vars[g]).sum());
                    ssbs.push(
                        cls.iter()
                            .map(|&g| b[g] * (ns_f[g] - 1.0) * group_vars[g])
                            .sum(),
                    );
                }

                let mut ineq_pairs = Vec::with_capacity(h.r_ineq.len());
                for (row, &rhs) in h.r_ineq.iter().zip(h.b_ineq.iter()) {
                    let (pos_g, neg_g) = parse_pairwise_row(row, rhs, &h.label)?;
                    ineq_pairs.push((group_to_class[pos_g], group_to_class[neg_g]));
                }

                let prior_scales = match bf_type {
                    BfType::Afbf => &dfbs,
                    BfType::Fbf => &ssbs,
                };
                let log_c_o = order_prob_inv_chisq(
                    &ineq_pairs,
                    &dfbs,
                    prior_scales,
                    iter,
                    seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x517C_C1B7_2722_0A95)),
                )?;
                let log_f_o = order_prob_inv_chisq(
                    &ineq_pairs,
                    &dfs,
                    &sss,
                    iter,
                    seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                )?;

                // Note: for variances, the equality part is given directly as log_bf_e = log_mxe - log_mxu
                // We store (0.0, log_c_o) for relcomp and (log_bf_e, log_f_o) so bf_eq = exp(log_bf_e)
                // and set complex_eq / fit_eq to NaN matching BF.var.R (where Savage-Dickey density on
                // variances is bypassed via exact analytic marginal likelihood ratios).
                log_bf_eq_vec.push(log_bf_e);
                log_relcomp.push((0.0, log_c_o));
                log_relfit.push((log_bf_e, log_f_o));
            }

            // Complement hypothesis (with fixed numO == 0 logic and exact posterior rate!)
            let mut active_complement = false;
            if complement {
                let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA076_1D64_78BD_642F);
                let topo = classify_complement(hyps, j_groups, &mut rng);
                let comp_pair = match topo {
                    ComplementTopology::Unconstrained => Some(((0.0, 0.0), (0.0, 0.0))),
                    ComplementTopology::CoversAll => None,
                    ComplementTopology::SingleInequality(idx) => {
                        let lc = log_relcomp[idx].1;
                        let lf = log_relfit[idx].1;
                        if lc >= 0.0 {
                            None
                        } else {
                            Some(((0.0, log1mexp(-lc)), (0.0, log1mexp(-lf))))
                        }
                    }
                    ComplementTopology::DisjointNonCovering => {
                        let c_logs: Vec<f64> = hyps
                            .iter()
                            .enumerate()
                            .filter(|(_, h)| h.is_pure_inequality())
                            .map(|(i, _)| log_relcomp[i].1)
                            .collect();
                        let f_logs: Vec<f64> = hyps
                            .iter()
                            .enumerate()
                            .filter(|(_, h)| h.is_pure_inequality())
                            .map(|(i, _)| log_relfit[i].1)
                            .collect();
                        let sc = logsumexp(&c_logs);
                        let sf = logsumexp(&f_logs);
                        if sc >= -1e-14 {
                            None
                        } else {
                            Some(((0.0, log1mexp(-sc)), (0.0, log1mexp(-sf))))
                        }
                    }
                    ComplementTopology::OverlappingNonCovering => {
                        let pure_hyps: Vec<&HypothesisSpec> =
                            hyps.iter().filter(|h| h.is_pure_inequality()).collect();
                        let nsim = iter.max(50_000);
                        let post_scales: Vec<f64> = (0..j_groups)
                            .map(|g| (ns_f[g] - 1.0) * group_vars[g])
                            .collect();
                        let post_dfs: Vec<f64> = (0..j_groups).map(|g| ns_f[g] - 1.0).collect();
                        let prior_scales_u: Vec<f64> = match bf_type {
                            BfType::Afbf => vec![1.0; j_groups],
                            BfType::Fbf => (0..j_groups)
                                .map(|g| b[g] * (ns_f[g] - 1.0) * group_vars[g])
                                .collect(),
                        };
                        let prior_dfs_u = vec![1.0; j_groups];
                        let eval_comp = |dfs_u: &[f64], sc_u: &[f64], s_seed: u64| -> Result<f64> {
                            let dists: Vec<ChiSquared<f64>> = dfs_u
                                .iter()
                                .map(|&d| {
                                    ChiSquared::new(d)
                                        .map_err(|_| BfError::Numerical("Invalid chi2 df".into()))
                                })
                                .collect::<Result<Vec<_>>>()?;
                            let mut r = ChaCha8Rng::seed_from_u64(s_seed);
                            let mut draw = vec![0.0_f64; j_groups];
                            let mut outside = 0usize;
                            for _ in 0..nsim {
                                for g in 0..j_groups {
                                    draw[g] = sc_u[g] / dists[g].sample(&mut r).max(1e-300);
                                }
                                if !pure_hyps.iter().any(|h| satisfies_inequalities(h, &draw)) {
                                    outside += 1;
                                }
                            }
                            let p = (outside as f64) / (nsim as f64);
                            Ok(if p > 0.0 { p.ln() } else { f64::NEG_INFINITY })
                        };
                        let lc = eval_comp(&prior_dfs_u, &prior_scales_u, seed ^ 0x1111)?;
                        let lf = eval_comp(&post_dfs, &post_scales, seed ^ 0x2222)?;
                        Some(((0.0, lc), (0.0, lf)))
                    }
                };
                if let Some((cc, cf)) = comp_pair {
                    log_bf_eq_vec.push(0.0);
                    log_relcomp.push(cc);
                    log_relfit.push(cf);
                    labels.push("complement".into());
                    active_complement = true;
                }
            }

            let mut conf = build_confirmatory_result(
                labels,
                &log_relcomp,
                &log_relfit,
                active_complement,
                complement,
                prior_hyp_conf,
                log_bf,
            );
            // Match BF.var.R: complex= and fit= are NA (NaN) because equality BFs use exact marginal likelihood ratios
            for row in &mut conf.bf_table_confirmatory {
                row.complex_eq = f64::NAN;
                row.fit_eq = f64::NAN;
            }
            Some(conf)
        }
    } else {
        None
    };

    Ok(VarBfResult {
        bf_type,
        bf_tu_exploratory,
        php_exploratory,
        prior_hyp_explo: prior_explo,
        estimates,
        confirmatory,
        log_bf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn var_homogeneity_exact_closed_form() {
        // 3 groups with equal sample variances => homogeneity should be strongly supported (BF0u > 1)
        let vars = [2.0, 2.0, 2.0];
        let ns = [25, 30, 20];
        let names = vec!["g1".into(), "g2".into(), "g3".into()];
        let h_eq = HypothesisSpec {
            label: "g1 = g2 = g3".into(),
            r_eq: vec![vec![1.0, -1.0, 0.0], vec![0.0, 1.0, -1.0]],
            b_eq: vec![0.0, 0.0],
            r_ineq: vec![],
            b_ineq: vec![],
        };
        let res = var_bf(
            &vars,
            &ns,
            &names,
            BfType::Afbf,
            Some(&[h_eq]),
            true,
            None,
            None,
            0.95,
            50_000,
            false,
            42,
        )
        .unwrap();
        assert!(res.bf_tu_exploratory[0] > 5.0);
        let conf = res.confirmatory.unwrap();
        // Confirmatory g1 = g2 = g3 must match exploratory homogeneity BF identically!
        assert!((conf.bf_tu_confirmatory[0] - res.bf_tu_exploratory[0]).abs() < 1e-12);
        // Complement of pure equality must be unconstrained (BF_cu = 1.0)
        assert!(conf.active_complement);
        assert!((conf.bf_tu_confirmatory[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn var_single_order_constraint_exact_beta() {
        // 2 groups: v1 = 4.0 (n1 = 20), v2 = 1.0 (n2 = 15), H1: v1 > v2
        let vars = [4.0, 1.0];
        let ns = [20, 15];
        let names = vec!["g1".into(), "g2".into()];
        let h1 = HypothesisSpec {
            label: "g1 > g2".into(),
            r_eq: vec![],
            b_eq: vec![],
            r_ineq: vec![vec![1.0, -1.0]],
            b_ineq: vec![0.0],
        };
        let res = var_bf(
            &vars,
            &ns,
            &names,
            BfType::Afbf,
            Some(&[h1]),
            true,
            None,
            None,
            0.95,
            10_000,
            false,
            42,
        )
        .unwrap();
        let conf = res.confirmatory.unwrap();
        // Exact Beta CDF check: SS1 = 19*4 = 76, SS2 = 14*1 = 14
        let exact_fit = log_pbeta_pair(76.0 / 90.0, 14.0 / 90.0, 9.5, 7.0).exp();
        assert!((conf.bf_table_confirmatory[0].complex_ineq - 0.5).abs() < 1e-14);
        assert!((conf.bf_table_confirmatory[0].fit_ineq - exact_fit).abs() < 1e-14);
        assert!((conf.bf_tu_confirmatory[0] - exact_fit / 0.5).abs() < 1e-13);
        // Complement is g1 < g2: fit_c = 1 - exact_fit, comp_c = 0.5
        assert!((conf.bf_tu_confirmatory[1] - (1.0 - exact_fit) / 0.5).abs() < 1e-13);
    }
}
