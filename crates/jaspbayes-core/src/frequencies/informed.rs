//! Informed Bayesian Multinomial and Multi-Binomial Tests with Order & Equality Constraints.
//!
//! Matches `multibridge::mult_bf_informed` and `multibridge::binom_bf_informed` (Sarafoglou et al.,
//! 2023):
//! - Exact conjugate marginal likelihoods for Null (`H0`) and Encompassing (`He`) hypotheses
//! - Exact analytical equality-cluster marginal likelihood decomposition
//! - Collapsed parameter counts & Dirichlet/Beta priors for combined equality + inequality blocks
//! - Truncated conditional Gibbs sampling + stick-breaking probit transformation + Meng-Wong
//!   iterative bridge sampling (`logmlHr`, relative MSE `re2`, percentage CV)

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{DMatrix, DVector};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Beta as RandBeta, Distribution, StandardNormal};
use serde::{Deserialize, Serialize};
use statrs::distribution::{Beta as StatrsBeta, ContinuousCDF, Gamma as StatrsGamma};
use statrs::function::gamma::ln_gamma;

use crate::error::{BfError, Result};
use crate::math::special::{
    inv_log_beta_cdf, log_add_exp, log_dnorm, log_pbeta_pair, logsumexp, norm_cdf, norm_ppf,
    quantile_sorted, sample_mean_sd, LN_SQRT_2PI,
};

/// Result of an informed (order/equality-constrained) Bayesian multinomial or binomial test.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InformedFrequencyResult {
    pub log_marglik: f64,
    pub marglik_error: f64,
    pub marglik_pct_error: f64,
    pub log_marglik_null: f64,
    pub log_marglik_encompassing: f64,
    pub log_bf_vs_null: f64,
    pub log_bf_vs_encompassing: f64,
    pub post_means: Vec<f64>,
    pub ci_lowers: Vec<f64>,
    pub ci_uppers: Vec<f64>,
    pub ci_level: f64,
}

#[derive(Debug, Clone)]
struct ParsedClause {
    /// Reduced groups in increasing topological order if `is_ineq`, or raw group indices.
    /// Each entry is `(member_indices_in_input, weight_k)`.
    groups: Vec<Vec<usize>>,
    /// `lower[g]` = indices in `0..groups.len()` strictly constrained `< groups[g]`.
    lower: Vec<Vec<usize>>,
    /// `upper[g]` = indices in `0..groups.len()` strictly constrained `> groups[g]`.
    upper: Vec<Vec<usize>>,
    /// Stage index in `0..n_stages` for each group.
    stage_of_group: Vec<usize>,
    /// Equality clusters within this clause having size >= 2.
    equality_clusters: Vec<Vec<usize>>,
    /// Number of strictly constrained steps (`groups.len()` when fully ordered without free params).
    has_free_params: bool,
    /// True if all arrows in this clause are `>` (flipped order) vs `<`.
    direction_greater: bool,
}

/// Tokenize & parse `multibridge` constraint syntax over `group_names`:
/// supports `<`, `>`, `=`, `==`, `,`, `&`.
fn parse_constraint_syntax(
    syntax: &str,
    group_names: &[String],
) -> Result<(Vec<Vec<usize>>, Vec<ParsedClause>)> {
    let normalized = syntax.replace("==", "=");
    let trimmed = normalized.trim();
    if trimmed.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }

    // Build longest-match lookup for group names.
    let mut name_map: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, nm) in group_names.iter().enumerate() {
        let key = nm.trim();
        if key.is_empty() {
            return Err(BfError::InvalidInput(
                "Factor level names must be non-empty".into(),
            ));
        }
        name_map.insert(key, i);
    }

    // Split into `&`-separated sub-hypotheses.
    let mut clauses = Vec::new();
    let mut all_equalities: Vec<Vec<usize>> = Vec::new();
    let mut used_across_clauses: BTreeSet<usize> = BTreeSet::new();

    for raw_clause in trimmed.split('&') {
        let clause = raw_clause.trim();
        if clause.is_empty() {
            continue;
        }
        let tokens = tokenize_clause(clause, group_names)?;
        if tokens.is_empty() {
            continue;
        }
        let clause_params: BTreeSet<usize> = tokens
            .iter()
            .filter_map(|t| if let Tok::Param(idx) = t { Some(*idx) } else { None })
            .collect();
        if let Some(&dup_idx) = clause_params.iter().find(|idx| used_across_clauses.contains(idx)) {
            return Err(BfError::InvalidInput(format!(
                "Factor level '{}' cannot appear in multiple '&' constraint clauses (matching multibridge).",
                group_names[dup_idx]
            )));
        }
        let parsed = parse_tokens_to_clause(&tokens, group_names.len())?;
        used_across_clauses.extend(clause_params);
        for eq in &parsed.equality_clusters {
            all_equalities.push(eq.clone());
        }
        if !parsed.lower.is_empty() && parsed.lower.iter().zip(parsed.upper.iter()).any(|(l, u)| !l.is_empty() || !u.is_empty()) {
            clauses.push(parsed);
        }
    }

    // Deduplicate identical equality clusters while preserving order.
    let mut unique_eqs: Vec<Vec<usize>> = Vec::new();
    let mut seen_eq: BTreeSet<Vec<usize>> = BTreeSet::new();
    for mut eq in all_equalities {
        eq.sort_unstable();
        eq.dedup();
        if eq.len() >= 2 && seen_eq.insert(eq.clone()) {
            unique_eqs.push(eq);
        }
    }

    Ok((unique_eqs, clauses))
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Param(usize),
    Lt,
    Gt,
    Eq,
    Comma,
}

fn tokenize_clause(clause: &str, group_names: &[String]) -> Result<Vec<Tok>> {
    // Sort names by descending byte length so longer names match before prefixes.
    let mut sorted_names: Vec<(usize, &str)> = group_names
        .iter()
        .enumerate()
        .map(|(i, s)| (i, s.trim()))
        .collect();
    sorted_names.sort_by(|a, b| b.1.len().cmp(&a.1.len()));

    let bytes = clause.as_bytes();
    let mut pos = 0usize;
    let mut out = Vec::new();

    while pos < bytes.len() {
        let rest = &clause[pos..];
        let ws = rest.len() - rest.trim_start().len();
        if ws > 0 {
            pos += ws;
            continue;
        }
        let ch = rest.chars().next().unwrap();
        match ch {
            '<' => {
                out.push(Tok::Lt);
                pos += 1;
                continue;
            }
            '>' => {
                out.push(Tok::Gt);
                pos += 1;
                continue;
            }
            '=' => {
                out.push(Tok::Eq);
                pos += 1;
                continue;
            }
            ',' => {
                out.push(Tok::Comma);
                pos += 1;
                continue;
            }
            _ => {}
        }

        // Try matching a known group name at current position (must end at boundary or operator).
        let mut matched: Option<(usize, usize)> = None;
        for &(idx, name) in &sorted_names {
            if !name.is_empty() && rest.starts_with(name) {
                let end = name.len();
                let next_ok = if end == rest.len() {
                    true
                } else {
                    let nc = rest[end..].chars().next().unwrap();
                    nc.is_whitespace() || matches!(nc, '<' | '>' | '=' | ',')
                };
                if next_ok {
                    matched = Some((idx, end));
                    break;
                }
            }
        }
        if let Some((idx, len)) = matched {
            out.push(Tok::Param(idx));
            pos += len;
        } else {
            return Err(BfError::InvalidInput(format!(
                "Factor level names in order restriction '{clause}' do not match known levels {group_names:?}"
            )));
        }
    }
    Ok(out)
}

fn parse_tokens_to_clause(tokens: &[Tok], n_total: usize) -> Result<ParsedClause> {
    let has_lt = tokens.contains(&Tok::Lt);
    let has_gt = tokens.contains(&Tok::Gt);
    if has_lt && has_gt {
        return Err(BfError::InvalidInput(
            "Mixed '<' and '>' directions within a single inequality clause are not supported; split with '&'".into(),
        ));
    }
    let direction_greater = has_gt && !has_lt;
    let has_free_params = tokens.contains(&Tok::Comma);

    // Split tokens at inequality operators (`<` or `>`) to get ordered stages.
    // Within each stage, `,` separates free groups; within a free group, `=` joins equal params.
    let mut stages_raw: Vec<&[Tok]> = Vec::new();
    let mut start = 0usize;
    for (i, t) in tokens.iter().enumerate() {
        if matches!(t, Tok::Lt | Tok::Gt) {
            stages_raw.push(&tokens[start..i]);
            start = i + 1;
        }
    }
    stages_raw.push(&tokens[start..]);

    // If `>`, reverse stages so index 0..m-1 is always smallest -> largest!
    let ordered_stages: Vec<&[Tok]> = if direction_greater {
        stages_raw.into_iter().rev().collect()
    } else {
        stages_raw
    };

    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut equality_clusters: Vec<Vec<usize>> = Vec::new();
    let mut stage_of_group: Vec<usize> = Vec::new();
    let mut used_params = vec![false; n_total];

    for (st_idx, stage) in ordered_stages.iter().enumerate() {
        if stage.is_empty() {
            return Err(BfError::InvalidInput(
                "Empty side in order constraint syntax".into(),
            ));
        }
        // Split stage on `,`
        let mut s_start = 0usize;
        let mut comma_parts: Vec<&[Tok]> = Vec::new();
        for (i, t) in stage.iter().enumerate() {
            if *t == Tok::Comma {
                comma_parts.push(&stage[s_start..i]);
                s_start = i + 1;
            }
        }
        comma_parts.push(&stage[s_start..]);

        for part in comma_parts {
            let mut members = Vec::new();
            let mut expect_param = true;
            for t in part {
                match t {
                    Tok::Param(idx) if expect_param => {
                        if used_params[*idx] {
                            return Err(BfError::InvalidInput(
                                "Duplicate parameter inside the same order constraint clause".into(),
                            ));
                        }
                        used_params[*idx] = true;
                        members.push(*idx);
                        expect_param = false;
                    }
                    Tok::Eq if !expect_param => {
                        expect_param = true;
                    }
                    _ => {
                        return Err(BfError::InvalidInput(
                            "Malformed equality/comma expression in constraint syntax".into(),
                        ));
                    }
                }
            }
            if expect_param || members.is_empty() {
                return Err(BfError::InvalidInput(
                    "Trailing operator in constraint syntax".into(),
                ));
            }
            if members.len() >= 2 {
                equality_clusters.push(members.clone());
            }
            groups.push(members);
            stage_of_group.push(st_idx);
        }
    }

    let g = groups.len();
    let mut lower = vec![Vec::new(); g];
    let mut upper = vec![Vec::new(); g];
    if ordered_stages.len() >= 2 {
        for i in 0..g {
            for j in 0..g {
                if stage_of_group[j] < stage_of_group[i] {
                    lower[i].push(j);
                } else if stage_of_group[j] > stage_of_group[i] {
                    upper[i].push(j);
                }
            }
        }
    }

    Ok(ParsedClause {
        groups,
        lower,
        upper,
        stage_of_group,
        equality_clusters,
        has_free_params,
        direction_greater,
    })
}

/// Sample `Gamma(shape, 1)` truncated to `[lo, hi]` (`hi = None` means `+inf`).
fn sample_truncated_gamma(
    shape: f64,
    lo: f64,
    hi: Option<f64>,
    curr: f64,
    rng: &mut StdRng,
) -> f64 {
    let lo_c = lo.max(0.0);
    if let Some(hi_v) = hi {
        if hi_v <= lo_c + 1e-15 {
            return 0.5 * (lo_c + hi_v);
        }
    }
    if let Ok(gdist) = StatrsGamma::new(shape, 1.0) {
        let cdf_lo = if lo_c <= 0.0 { 0.0 } else { gdist.cdf(lo_c) };
        let cdf_hi = match hi {
            Some(h) => gdist.cdf(h),
            None => 1.0,
        };
        let span = cdf_hi - cdf_lo;
        if span > 1e-8 && cdf_lo.is_finite() && cdf_hi.is_finite() {
            let u: f64 = rng.gen_range(1e-12..1.0 - 1e-12);
            let p = (cdf_lo + u * span).clamp(1e-15, 1.0 - 1e-15);
            let draw = gdist.inverse_cdf(p);
            if draw.is_finite() && draw >= lo_c && hi.map_or(true, |h| draw <= h) {
                return draw;
            }
        }
    }

    // Fallback: Neal (2003) stepping-out + shrinkage slice sampler on (lo_c, hi) for
    // `log p(z) = (shape - 1) ln(z) - z`. Preserves stationarity by returning `x` on stall.
    let log_pdf = |z: f64| -> f64 {
        if z <= 0.0 || !z.is_finite() {
            f64::NEG_INFINITY
        } else {
            (shape - 1.0) * z.ln() - z
        }
    };
    let x = match hi {
        Some(h) => {
            if curr > lo_c && curr < h && curr.is_finite() {
                curr
            } else {
                0.5 * (lo_c + h)
            }
        }
        None => {
            if curr > lo_c && curr.is_finite() {
                curr
            } else {
                lo_c + shape.sqrt().max(1.0)
            }
        }
    };
    let lx = log_pdf(x);
    if !lx.is_finite() {
        return x;
    }
    let e_exp: f64 = -rng.gen_range(1e-12_f64..1.0).ln();
    let y_slice = lx - e_exp;

    // Random initial bracket around x of width w, then step out left and right
    let w = match hi {
        Some(h) => (h - lo_c).min(shape.sqrt().max(1.0)),
        None => shape.sqrt().max(1.0),
    };
    let u_off: f64 = rng.gen_range(0.0_f64..1.0);
    let mut l_b = (x - w * u_off).max(lo_c);
    let mut r_b = match hi {
        Some(h) => (l_b + w).min(h),
        None => l_b + w,
    };
    let mut steps_l = 0;
    while l_b > lo_c && log_pdf(l_b) > y_slice && steps_l < 64 {
        l_b = (l_b - w).max(lo_c);
        steps_l += 1;
    }
    let mut steps_r = 0;
    let hi_lim = hi.unwrap_or(f64::INFINITY);
    while r_b < hi_lim && log_pdf(r_b) > y_slice && steps_r < 64 {
        r_b = (r_b + w * (1.0 + steps_r as f64)).min(hi_lim);
        steps_r += 1;
    }
    for _ in 0..80 {
        if r_b <= l_b {
            break;
        }
        let cand = rng.gen_range(l_b..=r_b);
        if log_pdf(cand) >= y_slice {
            return cand;
        }
        if cand < x {
            l_b = cand;
        } else {
            r_b = cand;
        }
    }
    x
}

/// Sample `Beta(a, b)` truncated to `[lo, hi]`.
fn sample_truncated_beta(a: f64, b: f64, lo: f64, hi: f64, curr: f64, rng: &mut StdRng) -> f64 {
    let lo_c = lo.clamp(0.0, 1.0);
    let hi_c = hi.clamp(0.0, 1.0);
    if hi_c <= lo_c + 1e-15 {
        return 0.5 * (lo_c + hi_c);
    }
    if let Ok(bdist) = StatrsBeta::new(a, b) {
        let cdf_lo = if lo_c <= 0.0 { 0.0 } else { bdist.cdf(lo_c) };
        let cdf_hi = if hi_c >= 1.0 { 1.0 } else { bdist.cdf(hi_c) };
        let span = cdf_hi - cdf_lo;
        if span > 1e-8 && cdf_lo.is_finite() && cdf_hi.is_finite() {
            let u: f64 = rng.gen_range(1e-12..1.0 - 1e-12);
            let p = (cdf_lo + u * span).clamp(1e-15, 1.0 - 1e-15);
            let draw = bdist.inverse_cdf(p);
            if draw.is_finite() && draw >= lo_c && draw <= hi_c {
                return draw;
            }
        }
    }

    // Exact log-space inverse-CDF sampling (works deep in extreme tails where linear CDF underflows)
    let u: f64 = rng.gen_range(1e-12..1.0 - 1e-12);
    if lo_c <= 0.5 {
        let lp_lo = if lo_c <= 0.0 {
            f64::NEG_INFINITY
        } else {
            log_pbeta_pair(lo_c, 1.0 - lo_c, a, b)
        };
        let lp_hi = if hi_c >= 1.0 {
            0.0
        } else {
            log_pbeta_pair(hi_c, 1.0 - hi_c, a, b)
        };
        if lp_hi.is_finite() && lp_hi > lp_lo {
            let log_target = log_add_exp((1.0 - u).ln() + lp_lo, u.ln() + lp_hi);
            let draw = inv_log_beta_cdf(log_target, a, b);
            if draw.is_finite() && draw >= lo_c && draw <= hi_c {
                return draw;
            }
        }
    } else {
        // Reflect y = 1 - x ~ Beta(b, a) on [1 - hi_c, 1 - lo_c]
        let y_lo = 1.0 - hi_c;
        let y_hi = 1.0 - lo_c;
        let lp_lo = if y_lo <= 0.0 {
            f64::NEG_INFINITY
        } else {
            log_pbeta_pair(y_lo, hi_c, b, a)
        };
        let lp_hi = if y_hi >= 1.0 {
            0.0
        } else {
            log_pbeta_pair(y_hi, lo_c, b, a)
        };
        if lp_hi.is_finite() && lp_hi > lp_lo {
            let log_target = log_add_exp((1.0 - u).ln() + lp_lo, u.ln() + lp_hi);
            let y_draw = inv_log_beta_cdf(log_target, b, a);
            let draw = 1.0 - y_draw;
            if draw.is_finite() && draw >= lo_c && draw <= hi_c {
                return draw;
            }
        }
    }

    // Last-resort slice sampler on [lo_c, hi_c], preserving stationarity by returning `x` on stall
    let log_pdf = |th: f64| -> f64 {
        if th <= 0.0 || th >= 1.0 {
            f64::NEG_INFINITY
        } else {
            (a - 1.0) * th.ln() + (b - 1.0) * (-th).ln_1p()
        }
    };
    let mut l_b = lo_c;
    let mut r_b = hi_c;
    let x = if curr > lo_c && curr < hi_c && curr.is_finite() {
        curr
    } else {
        0.5 * (lo_c + hi_c)
    };
    let lx = log_pdf(x);
    if !lx.is_finite() {
        return x;
    }
    let y_slice = lx - (-rng.gen_range(1e-12_f64..1.0).ln());
    for _ in 0..80 {
        if r_b <= l_b {
            break;
        }
        let cand = rng.gen_range(l_b..=r_b);
        if log_pdf(cand) >= y_slice {
            return cand;
        }
        if cand < x {
            l_b = cand;
        } else {
            r_b = cand;
        }
    }
    x
}

/// Meng & Wong (1996) iterative bridge sampling estimator strictly in log-space from
/// `q11, q12` (target samples) and `q21, q22` (proposal MVN samples). Returns `(logml, re2)`.
// @method: freq-informed-bridge
fn meng_wong_bridge(q11: &[f64], q12: &[f64], q21: &[f64], q22: &[f64], maxiter: usize) -> (f64, f64) {
    let n1 = q11.len();
    let n2 = q21.len();
    if n1 == 0 || n2 == 0 {
        return (f64::NAN, f64::NAN);
    }
    let l1: Vec<f64> = q11.iter().zip(q12.iter()).map(|(a, b)| a - b).collect();
    let l2: Vec<f64> = q21.iter().zip(q22.iter()).map(|(a, b)| a - b).collect();
    if l1.iter().any(|x| x.is_nan()) || l2.iter().any(|x| x.is_nan()) {
        return (f64::NAN, f64::NAN);
    }

    let mut l1_sorted: Vec<f64> = l1.iter().copied().filter(|x| x.is_finite()).collect();
    if l1_sorted.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    l1_sorted.sort_by(|a, b| a.total_cmp(b));
    let lstar = quantile_sorted(&l1_sorted, 0.5);

    let n1f = n1 as f64;
    let n2f = n2 as f64;
    let s1 = n1f / (n1f + n2f);
    let s2 = n2f / (n1f + n2f);
    let log_s1 = s1.ln();
    let log_s2 = s2.ln();
    let log_ratio_n = (n1f / n2f).ln();

    let mut log_r = 0.0_f64;
    let mut num_terms = vec![0.0; n2];
    let mut den_terms = vec![0.0; n1];
    let mut ok = false;
    for _ in 0..maxiter.max(50) {
        let log_r_old = log_r;
        for (i, &v) in l2.iter().enumerate() {
            let d = v - lstar;
            // ln(exp(d) / (s1 * exp(d) + s2 * exp(log_r))) = -log_add_exp(log_s1, log_s2 + log_r - d)
            num_terms[i] = if d.is_infinite() {
                if d.is_sign_positive() {
                    -log_s1
                } else {
                    f64::NEG_INFINITY
                }
            } else {
                -log_add_exp(log_s1, log_s2 + log_r - d)
            };
        }
        for (i, &v) in l1.iter().enumerate() {
            let d = v - lstar;
            // ln(1 / (s1 * exp(d) + s2 * exp(log_r))) = -log_add_exp(log_s1 + d, log_s2 + log_r)
            den_terms[i] = if d.is_infinite() {
                if d.is_sign_positive() {
                    f64::NEG_INFINITY
                } else {
                    -(log_s2 + log_r)
                }
            } else {
                -log_add_exp(log_s1 + d, log_s2 + log_r)
            };
        }
        let log_num = logsumexp(&num_terms);
        let log_den = logsumexp(&den_terms);
        if !log_num.is_finite() || !log_den.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        log_r = log_ratio_n + log_num - log_den;
        if !log_r.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        if (log_r - log_r_old).abs() <= 1e-10 {
            ok = true;
            break;
        }
    }
    if !ok && !log_r.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let logml = log_r + lstar;
    if !logml.is_finite() {
        return (f64::NAN, f64::NAN);
    }

    // Relative MSE estimate matching Frühwirth-Schnatter (2004) / `bridgesampling:::.computeRMSE`
    // Computed strictly in log-space (zero clamping)
    let g1: Vec<f64> = l1
        .iter()
        .map(|&v| {
            let d = v - logml;
            if d.is_infinite() && d.is_sign_positive() {
                0.0
            } else {
                (-log_add_exp(log_s1 + d, log_s2)).exp()
            }
        })
        .collect();
    let g2: Vec<f64> = l2
        .iter()
        .map(|&v| {
            let d = v - logml;
            if d.is_infinite() && d.is_sign_negative() {
                0.0
            } else {
                (-log_add_exp(log_s1, log_s2 - d)).exp()
            }
        })
        .collect();
    let (m1, sd1) = sample_mean_sd(&g1);
    let (m2, sd2) = sample_mean_sd(&g2);
    let ess1 = estimate_ess(&g1);
    let re2_1 = if m1 > 0.0 && ess1 > 0.0 {
        (sd1 * sd1) / (ess1 * m1 * m1)
    } else {
        0.0
    };
    let re2_2 = if m2 > 0.0 {
        (sd2 * sd2) / (n2f * m2 * m2)
    } else {
        0.0
    };
    (logml, (re2_1 + re2_2).max(0.0))
}

fn estimate_ess(x: &[f64]) -> f64 {
    let n = x.len();
    if n < 10 {
        return n as f64;
    }
    let nf = n as f64;
    let mean = x.iter().sum::<f64>() / nf;
    let var = x.iter().map(|&v| (v - mean).powi(2)).sum::<f64>();
    if var <= 0.0 {
        return nf;
    }
    let mut rho_sum = 0.0;
    let max_lag = (n / 4).min(200);
    for lag in 1..=max_lag {
        let mut cov = 0.0;
        for i in 0..(n - lag) {
            cov += (x[i] - mean) * (x[i + lag] - mean);
        }
        let rho = cov / var;
        if rho <= 0.0 {
            break;
        }
        rho_sum += rho;
    }
    (nf / (1.0 + 2.0 * rho_sum)).max(1.0)
}

/// Fit MVN `(mean, cov_cholesky)` on rows of `xi_mat` (`n x d`), draw `n_draw` samples,
/// and return `(gen_samples, log_dens_iter, log_dens_gen)`.
fn mvn_proposal_and_densities(
    xi_fit: &[Vec<f64>],
    xi_iter: &[Vec<f64>],
    rng: &mut StdRng,
) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>) {
    let d = xi_fit[0].len();
    let n_fit = xi_fit.len() as f64;
    let mut mean = DVector::zeros(d);
    for row in xi_fit {
        for j in 0..d {
            mean[j] += row[j];
        }
    }
    mean /= n_fit;

    let mut cov = DMatrix::<f64>::zeros(d, d);
    for row in xi_fit {
        for i in 0..d {
            let di = row[i] - mean[i];
            for j in i..d {
                cov[(i, j)] += di * (row[j] - mean[j]);
            }
        }
    }
    let denom = (n_fit - 1.0).max(1.0);
    for i in 0..d {
        for j in i..d {
            let v = cov[(i, j)] / denom;
            cov[(i, j)] = v;
            cov[(j, i)] = v;
        }
    }

    // Stabilize Cholesky if samples had tight variance.
    let mut jitter = 1e-10;
    let chol = loop {
        let mut c = cov.clone();
        for i in 0..d {
            c[(i, i)] += jitter;
        }
        if let Some(ch) = c.cholesky() {
            break ch;
        }
        jitter *= 10.0;
        if jitter > 1e-2 {
            let mut id = DMatrix::<f64>::zeros(d, d);
            for i in 0..d {
                id[(i, i)] = cov[(i, i)].max(1e-4);
            }
            break id.cholesky().unwrap();
        }
    };
    let l_mat = chol.l();
    let log_det_half: f64 = (0..d).map(|i| l_mat[(i, i)].ln()).sum();
    let norm_const = -(d as f64) * LN_SQRT_2PI - log_det_half;

    let log_dmvnorm = |row: &[f64]| -> f64 {
        let diff = DVector::from_fn(d, |i, _| row[i] - mean[i]);
        let z = l_mat.solve_lower_triangular(&diff).unwrap();
        norm_const - 0.5 * z.dot(&z)
    };

    let q12: Vec<f64> = xi_iter.iter().map(|r| log_dmvnorm(r)).collect();
    let n_gen = xi_iter.len();
    let mut gen_samples = Vec::with_capacity(n_gen);
    let mut q22 = Vec::with_capacity(n_gen);
    for _ in 0..n_gen {
        let z = DVector::from_fn(d, |_, _| StandardNormal.sample(rng));
        let x = &mean + &l_mat * z;
        let row: Vec<f64> = x.iter().copied().collect();
        q22.push(log_dmvnorm(&row));
        gen_samples.push(row);
    }
    (gen_samples, q12, q22)
}

/// Multinomial stick-breaking forward transform `theta_mat -> xi_mat` (`n x (K-1)`).
fn tdir_trans(
    samples: &[Vec<f64>],
    clause: &ParsedClause,
    weights: &[f64],
) -> Vec<Vec<f64>> {
    let k_len = weights.len();
    let d = k_len - 1;
    let nr_mult_free = compute_nr_mult_free(clause, weights);

    samples
        .iter()
        .map(|th| {
            let mut xi = vec![0.0; d];
            for k in 0..d {
                let (lo, up) = tdir_bounds_at(th, k, clause, weights, &nr_mult_free);
                let span = (up - lo).max(1e-15);
                let p = ((th[k] - lo) / span).clamp(1e-12, 1.0 - 1e-12);
                xi[k] = norm_ppf(p, 0.0, 1.0);
            }
            xi
        })
        .collect()
}

fn compute_nr_mult_free(clause: &ParsedClause, weights: &[f64]) -> Vec<f64> {
    let k_len = weights.len();
    let mut nr_free = vec![0.0; k_len];
    if !clause.has_free_params {
        return nr_free;
    }
    // Same-stage free peers after k: sum of weights[j] for j > k in the same stage.
    for k in 0..k_len {
        let mut free_after = 0.0;
        for j in (k + 1)..k_len {
            if clause.stage_of_group[j] == clause.stage_of_group[k] {
                free_after += weights[j];
            }
        }
        nr_free[k] = free_after;
    }
    nr_free
}

fn tdir_bounds_at(
    th: &[f64],
    k: usize,
    clause: &ParsedClause,
    weights: &[f64],
    nr_mult_free: &[f64],
) -> (f64, f64) {
    let k_len = weights.len();
    let wk = weights[k];
    let (lo, lo_raw) = if !clause.lower[k].is_empty() {
        let mut max_lo = 0.0_f64;
        let mut max_raw = 0.0_f64;
        for &j in &clause.lower[k] {
            let raw = th[j] / weights[j];
            max_raw = max_raw.max(raw);
            max_lo = max_lo.max(raw * wk);
        }
        (max_lo, max_raw)
    } else {
        (0.0, 0.0)
    };

    let sum_upper_w: f64 = clause.upper[k].iter().map(|&j| weights[j]).sum();
    let elems_rem = wk + sum_upper_w;
    let mut stick_rem = if k == 0 {
        1.0
    } else {
        let prefix_sum: f64 = th[..k].iter().sum();
        1.0 - prefix_sum - nr_mult_free[k] * lo_raw
    };
    let mut up_raw = stick_rem / elems_rem.max(1e-12);

    // Adjust upper bound for already-decoded free parameters `< k` not in lower/upper[k].
    let mut max_free_raw = 0.0_f64;
    let mut any_free = false;
    for j in 0..k {
        if !clause.lower[k].contains(&j) && !clause.upper[k].contains(&j) {
            any_free = true;
            max_free_raw = max_free_raw.max(th[j] / weights[j]);
        }
    }
    if any_free && max_free_raw > up_raw {
        let adj = (max_free_raw - up_raw) * sum_upper_w / wk;
        up_raw -= adj;
    }
    let _ = k_len;
    stick_rem = up_raw * wk;
    (lo, stick_rem)
}

// @method: freq-informed-dirichlet-transform
fn tdir_backtrans_and_logpost(
    xi_mat: &[Vec<f64>],
    clause: &ParsedClause,
    weights: &[f64],
    alphas: &[f64],
) -> Vec<f64> {
    let k_len = weights.len();
    let d = k_len - 1;
    let nr_mult_free = compute_nr_mult_free(clause, weights);
    let alpha_sum: f64 = alphas.iter().sum();
    let log_dir_norm = ln_gamma(alpha_sum) - alphas.iter().map(|&a| ln_gamma(a)).sum::<f64>();

    xi_mat
        .iter()
        .map(|xi| {
            let mut th = vec![0.0; k_len];
            let mut log_j = 0.0;
            for k in 0..d {
                let (lo, up) = tdir_bounds_at(&th, k, clause, weights, &nr_mult_free);
                let span = up - lo;
                if span <= 0.0 || !span.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let u = norm_cdf(xi[k], 0.0, 1.0);
                th[k] = lo + span * u;
                log_j += log_dnorm(xi[k], 0.0, 1.0) + span.ln();
            }
            let rem = 1.0 - th[..d].iter().sum::<f64>();
            if rem <= 0.0 || th[..d].iter().any(|&v| v <= 0.0) {
                return f64::NEG_INFINITY;
            }
            th[d] = rem;
            let log_dir: f64 = alphas
                .iter()
                .zip(th.iter())
                .map(|(&a, &t)| (a - 1.0) * t.ln())
                .sum::<f64>()
                + log_dir_norm;
            log_j + log_dir
        })
        .collect()
}

fn tbinom_trans(samples: &[Vec<f64>], clause: &ParsedClause) -> Vec<Vec<f64>> {
    let k_len = samples[0].len();
    samples
        .iter()
        .map(|th| {
            let mut xi = vec![0.0; k_len];
            for k in 0..k_len {
                let lo = clause.lower[k]
                    .iter()
                    .map(|&j| th[j])
                    .fold(0.0_f64, f64::max);
                let span = (1.0 - lo).max(1e-15);
                let p = ((th[k] - lo) / span).clamp(1e-12, 1.0 - 1e-12);
                xi[k] = norm_ppf(p, 0.0, 1.0);
            }
            xi
        })
        .collect()
}

// @method: freq-informed-binomial-transform
fn tbinom_backtrans_and_logpost(
    xi_mat: &[Vec<f64>],
    clause: &ParsedClause,
    alphas: &[f64],
    betas: &[f64],
) -> Vec<f64> {
    let k_len = alphas.len();
    let log_beta_norm: f64 = alphas
        .iter()
        .zip(betas.iter())
        .map(|(&a, &b)| ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b))
        .sum();

    xi_mat
        .iter()
        .map(|xi| {
            let mut th = vec![0.0; k_len];
            let mut log_j = 0.0;
            for k in 0..k_len {
                let lo = clause.lower[k]
                    .iter()
                    .map(|&j| th[j])
                    .fold(0.0_f64, f64::max);
                let span = 1.0 - lo;
                if span <= 0.0 || !span.is_finite() {
                    return f64::NEG_INFINITY;
                }
                let u = norm_cdf(xi[k], 0.0, 1.0);
                th[k] = lo + span * u;
                if th[k] <= 0.0 || th[k] >= 1.0 {
                    return f64::NEG_INFINITY;
                }
                log_j += log_dnorm(xi[k], 0.0, 1.0) + span.ln();
            }
            let log_b: f64 = (0..k_len)
                .map(|k| (alphas[k] - 1.0) * th[k].ln() + (betas[k] - 1.0) * (1.0 - th[k]).ln())
                .sum::<f64>()
                + log_beta_norm;
            log_j + log_b
        })
        .collect()
}

// @method: freq-informed-multinomial-gibbs
fn sample_multinomial_gibbs(
    clause: &ParsedClause,
    shapes: &[f64],
    weights: &[f64],
    n_samples: usize,
    n_burnin: usize,
    rng: &mut StdRng,
) -> Vec<Vec<f64>> {
    let k_len = shapes.len();
    let mut z = vec![1.0; k_len];
    // Initialize ordered along weights
    for k in 0..k_len {
        z[k] = ((k + 1) as f64) * weights[k];
    }

    let total_iters = n_samples + n_burnin;
    let mut out = Vec::with_capacity(n_samples);

    for it in 0..total_iters {
        for k in 0..k_len {
            let lo = if clause.lower[k].is_empty() {
                0.0
            } else {
                clause.lower[k]
                    .iter()
                    .map(|&j| z[j] * (weights[k] / weights[j]))
                    .fold(0.0_f64, f64::max)
            };
            let hi = if clause.upper[k].is_empty() {
                None
            } else {
                let mut m = f64::INFINITY;
                for &j in &clause.upper[k] {
                    m = m.min(z[j] * (weights[k] / weights[j]));
                }
                Some(m)
            };
            z[k] = sample_truncated_gamma(shapes[k], lo, hi, z[k], rng);
        }
        if it >= n_burnin {
            let s: f64 = z.iter().sum();
            out.push(z.iter().map(|&v| v / s).collect());
        }
    }
    out
}

fn sample_binomial_gibbs(
    clause: &ParsedClause,
    alphas: &[f64],
    betas: &[f64],
    n_samples: usize,
    n_burnin: usize,
    rng: &mut StdRng,
) -> Vec<Vec<f64>> {
    let k_len = alphas.len();
    let mut th: Vec<f64> = (0..k_len)
        .map(|k| ((k + 1) as f64) / ((k_len + 1) as f64))
        .collect();
    let total_iters = n_samples + n_burnin;
    let mut out = Vec::with_capacity(n_samples);

    for it in 0..total_iters {
        for k in 0..k_len {
            let lo = if clause.lower[k].is_empty() {
                0.0
            } else {
                clause.lower[k]
                    .iter()
                    .map(|&j| th[j])
                    .fold(0.0_f64, f64::max)
            };
            let hi = if clause.upper[k].is_empty() {
                1.0
            } else {
                clause.upper[k]
                    .iter()
                    .map(|&j| th[j])
                    .fold(1.0_f64, f64::min)
            };
            th[k] = sample_truncated_beta(alphas[k], betas[k], lo, hi, th[k], rng);
        }
        if it >= n_burnin {
            out.push(th.clone());
        }
    }
    out
}

fn bridge_multinomial_clause(
    clause: &ParsedClause,
    alphas: &[f64],
    weights: &[f64],
    n_samples: usize,
    n_burnin: usize,
    maxiter: usize,
    rng: &mut StdRng,
) -> (f64, f64, Vec<Vec<f64>>) {
    let samples = sample_multinomial_gibbs(clause, alphas, weights, n_samples, n_burnin, rng);
    let xi = tdir_trans(&samples, clause, weights);
    let half = xi.len() / 2;
    let (xi_fit, xi_iter) = xi.split_at(half);
    let (gen, q12, q22) = mvn_proposal_and_densities(xi_fit, xi_iter, rng);
    let q11 = tdir_backtrans_and_logpost(xi_iter, clause, weights, alphas);
    let q21 = tdir_backtrans_and_logpost(&gen, clause, weights, alphas);
    let (logml, re2) = meng_wong_bridge(&q11, &q12, &q21, &q22, maxiter);
    (logml, re2, samples)
}

fn bridge_binomial_clause(
    clause: &ParsedClause,
    alphas: &[f64],
    betas: &[f64],
    n_samples: usize,
    n_burnin: usize,
    maxiter: usize,
    rng: &mut StdRng,
) -> (f64, f64, Vec<Vec<f64>>) {
    let samples = sample_binomial_gibbs(clause, alphas, betas, n_samples, n_burnin, rng);
    let xi = tbinom_trans(&samples, clause);
    let half = xi.len() / 2;
    let (xi_fit, xi_iter) = xi.split_at(half);
    let (gen, q12, q22) = mvn_proposal_and_densities(xi_fit, xi_iter, rng);
    let q11 = tbinom_backtrans_and_logpost(xi_iter, clause, alphas, betas);
    let q21 = tbinom_backtrans_and_logpost(&gen, clause, alphas, betas);
    let (logml, re2) = meng_wong_bridge(&q11, &q12, &q21, &q22, maxiter);
    (logml, re2, samples)
}

fn summarize_column_draws(draws: &[f64], ci_level: f64) -> (f64, f64, f64) {
    let mut s = draws.to_vec();
    let mean = s.iter().sum::<f64>() / (s.len() as f64);
    s.sort_by(|a, b| a.total_cmp(b));
    let tail = 0.5 * (1.0 - ci_level);
    (mean, quantile_sorted(&s, tail), quantile_sorted(&s, 1.0 - tail))
}

/// Informed Bayesian Multinomial Test (`multibridge::mult_bf_informed`).
// @method: freq-informed-multinomial-bf
#[allow(clippy::too_many_arguments)]
pub fn informed_multinomial_bf(
    counts: &[usize],
    alphas: &[f64],
    group_names: &[String],
    constraint_syntax: &str,
    mcmc_samples: usize,
    mcmc_burnin: usize,
    bridge_samples: usize,
    ci_level: f64,
    seed: u64,
) -> Result<InformedFrequencyResult> {
    let k = counts.len();
    if k < 2 {
        return Err(BfError::InsufficientData(
            "Multinomial test requires at least 2 categories".into(),
        ));
    }
    if alphas.len() != k || group_names.len() != k {
        return Err(BfError::InvalidInput(
            "counts, alphas, and group_names must have the same length".into(),
        ));
    }
    if alphas.iter().any(|&a| a <= 0.0 || !a.is_finite()) {
        return Err(BfError::InvalidInput(
            "Dirichlet prior alphas must be positive and finite".into(),
        ));
    }
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(BfError::InvalidInput("ci_level must be in (0, 1)".into()));
    }
    let total_count: usize = counts.iter().sum();
    if total_count == 0 {
        return Err(BfError::InsufficientData("Total count must be >= 1".into()));
    }

    // Exact null & encompassing log marginal likelihoods (matching multibridge:::.mult_computeLogMl)
    let log_coef = ln_gamma(total_count as f64 + 1.0)
        - counts.iter().map(|&c| ln_gamma(c as f64 + 1.0)).sum::<f64>();
    let sum_a: f64 = alphas.iter().sum();
    let sum_xa: f64 = alphas
        .iter()
        .zip(counts.iter())
        .map(|(&a, &c)| a + c as f64)
        .sum();
    let lbeta_a = alphas.iter().map(|&a| ln_gamma(a)).sum::<f64>() - ln_gamma(sum_a);
    let lbeta_xa = alphas
        .iter()
        .zip(counts.iter())
        .map(|(&a, &c)| ln_gamma(a + c as f64))
        .sum::<f64>()
        - ln_gamma(sum_xa);

    let log_ml_he = log_coef + (lbeta_xa - lbeta_a);
    let log_ml_h0 = log_coef - (total_count as f64) * (k as f64).ln();

    // Marginal encompassing posterior summaries as defaults
    let tail = 0.5 * (1.0 - ci_level);
    let mut post_means = Vec::with_capacity(k);
    let mut ci_lowers = Vec::with_capacity(k);
    let mut ci_uppers = Vec::with_capacity(k);
    for i in 0..k {
        let ai = alphas[i] + counts[i] as f64;
        let bi: f64 = (0..k)
            .filter(|&j| j != i)
            .map(|j| alphas[j] + counts[j] as f64)
            .sum();
        let dist = StatrsBeta::new(ai, bi)
            .map_err(|e| BfError::Numerical(format!("Invalid marginal Beta: {e}")))?;
        post_means.push(ai / sum_xa);
        ci_lowers.push(dist.inverse_cdf(tail));
        ci_uppers.push(dist.inverse_cdf(1.0 - tail));
    }

    let (eqs, clauses) = parse_constraint_syntax(constraint_syntax, group_names)?;
    if eqs.is_empty() && clauses.is_empty() {
        return Ok(InformedFrequencyResult {
            log_marglik: log_ml_he,
            marglik_error: 0.0,
            marglik_pct_error: 0.0,
            log_marglik_null: log_ml_h0,
            log_marglik_encompassing: log_ml_he,
            log_bf_vs_null: log_ml_he - log_ml_h0,
            log_bf_vs_encompassing: 0.0,
            post_means,
            ci_lowers,
            ci_uppers,
            ci_level,
        });
    }

    // 1. Exact equality Bayes factors (`mult_bf_equality`) and collapsed-equality marginal updates
    let mut log_bfe_eq = 0.0;
    let mut eq_penalty_total = 0.0;
    for eq in &eqs {
        let ke = eq.len() as f64;
        let eq_x: Vec<f64> = eq.iter().map(|&idx| counts[idx] as f64).collect();
        let eq_a: Vec<f64> = eq.iter().map(|&idx| alphas[idx]).collect();
        let sum_eq_x: f64 = eq_x.iter().sum();
        let sum_eq_a: f64 = eq_a.iter().sum();
        if sum_eq_a - (ke - 1.0) <= 0.0 {
            return Err(BfError::InvalidInput(
                "Collapsed equality Dirichlet prior parameter sum(alpha) - (k_eq - 1) must be > 0"
                    .into(),
            ));
        }
        eq_penalty_total += ke - 1.0;
        let lb_eq_a = eq_a.iter().map(|&a| ln_gamma(a)).sum::<f64>() - ln_gamma(sum_eq_a);
        let lb_eq_xa = eq_a
            .iter()
            .zip(eq_x.iter())
            .map(|(&a, &x)| ln_gamma(a + x))
            .sum::<f64>()
            - ln_gamma(sum_eq_a + sum_eq_x);
        log_bfe_eq += (lb_eq_xa - lb_eq_a) + sum_eq_x * ke.ln();
    }

    // Total collapsed Dirichlet posterior concentration across all k categories (accounting for equalities)
    let sum_xa_collapsed = sum_xa - eq_penalty_total;

    // Update exact marginal posteriors for equality clusters when no inequality clauses override them
    for eq in &eqs {
        let ke = eq.len() as f64;
        let a_eq: f64 = eq.iter().map(|&idx| alphas[idx] + counts[idx] as f64).sum::<f64>() - (ke - 1.0);
        let b_eq = sum_xa_collapsed - a_eq;
        if b_eq > 0.0 {
            if let Ok(dist) = StatrsBeta::new(a_eq, b_eq) {
                let m = (a_eq / sum_xa_collapsed) / ke;
                let lo = dist.inverse_cdf(tail) / ke;
                let hi = dist.inverse_cdf(1.0 - tail) / ke;
                for &idx in eq {
                    post_means[idx] = m;
                    ci_lowers[idx] = lo;
                    ci_uppers[idx] = hi;
                }
            }
        } else {
            // All k categories belong to this single equality cluster -> exact point mass 1/k
            for &idx in eq {
                post_means[idx] = 1.0 / ke;
                ci_lowers[idx] = 1.0 / ke;
                ci_uppers[idx] = 1.0 / ke;
            }
        }
    }

    // 2. Inequality Bayes factors via collapsed Dirichlet Gibbs + Bridge sampling
    let mut rng = StdRng::seed_from_u64(seed);
    let n_samp = mcmc_samples.max(500);
    let n_burn = mcmc_burnin.max(50);
    let maxit = bridge_samples.max(100);
    let mut log_bfe_ineq = 0.0;
    let mut re2_total = 0.0;

    for clause in &clauses {
        let g = clause.groups.len();
        let mut weights = Vec::with_capacity(g);
        let mut a_prior = Vec::with_capacity(g);
        let mut x_cnts = Vec::with_capacity(g);
        let mut clause_members = 0usize;
        for grp in &clause.groups {
            let kg = grp.len() as f64;
            clause_members += grp.len();
            let a_sum: f64 = grp.iter().map(|&idx| alphas[idx]).sum();
            let x_sum: f64 = grp.iter().map(|&idx| counts[idx] as f64).sum();
            let a_coll = a_sum - (kg - 1.0);
            if a_coll <= 0.0 {
                return Err(BfError::InvalidInput(
                    "Collapsed equality Dirichlet prior parameter sum(alpha) - (k_eq - 1) must be > 0"
                        .into(),
                ));
            }
            weights.push(kg);
            a_prior.push(a_coll);
            x_cnts.push(x_sum);
        }
        let a_post: Vec<f64> = a_prior
            .iter()
            .zip(x_cnts.iter())
            .map(|(&a, &x)| a + x)
            .collect();

        // Check analytical uniform Dirichlet shortcut: all collapsed alpha == 1, no free params, no collapsed equalities
        let all_unit_alpha = a_prior.iter().all(|&a| (a - 1.0).abs() < 1e-12);
        let no_collapsed = weights.iter().all(|&w| (w - 1.0).abs() < 1e-12);
        let (logml_prior, re2_prior) =
            if all_unit_alpha && !clause.has_free_params && no_collapsed {
                (-ln_gamma((g as f64) + 1.0), 0.0)
            } else {
                let (lp, rp, _) =
                    bridge_multinomial_clause(clause, &a_prior, &weights, n_samp, n_burn, maxit, &mut rng);
                (lp, rp)
            };

        let (logml_post, re2_post, post_samples) =
            bridge_multinomial_clause(clause, &a_post, &weights, n_samp, n_burn, maxit, &mut rng);

        log_bfe_ineq += logml_prior - logml_post;
        re2_total += re2_prior + re2_post;

        // Update constrained posterior summaries for categories in this clause.
        // For partial clauses (clause_members < k), scale conditional simplex draws by
        // independent total-mass draws S_clause ~ Beta(A_in, A_out) so marginals sum <= 1.0!
        if post_samples.len() > 10 {
            let s_draws: Option<Vec<f64>> = if clause_members < k {
                let a_in: f64 = a_post.iter().sum();
                let a_out = sum_xa_collapsed - a_in;
                if a_in > 0.0 && a_out > 0.0 {
                    RandBeta::new(a_in, a_out)
                        .ok()
                        .map(|bd| (0..post_samples.len()).map(|_| bd.sample(&mut rng)).collect())
                } else {
                    None
                }
            } else {
                None
            };
            for (gi, grp) in clause.groups.iter().enumerate() {
                let w = weights[gi];
                let col: Vec<f64> = if let Some(ref sd) = s_draws {
                    post_samples
                        .iter()
                        .zip(sd.iter())
                        .map(|(r, &s)| (r[gi] * s) / w)
                        .collect()
                } else {
                    post_samples.iter().map(|r| r[gi] / w).collect()
                };
                let (m, lo, hi) = summarize_column_draws(&col, ci_level);
                for &orig_idx in grp {
                    post_means[orig_idx] = m;
                    ci_lowers[orig_idx] = lo;
                    ci_uppers[orig_idx] = hi;
                }
            }
        }
    }

    let log_bfer = log_bfe_eq + log_bfe_ineq;
    let log_ml_hr = log_ml_he - log_bfer;
    let cv = re2_total.max(0.0).sqrt();
    let _ = clauses.iter().map(|c| c.direction_greater).count();

    Ok(InformedFrequencyResult {
        log_marglik: log_ml_hr,
        marglik_error: re2_total,
        marglik_pct_error: cv * 100.0,
        log_marglik_null: log_ml_h0,
        log_marglik_encompassing: log_ml_he,
        log_bf_vs_null: log_ml_hr - log_ml_h0,
        log_bf_vs_encompassing: -log_bfer,
        post_means,
        ci_lowers,
        ci_uppers,
        ci_level,
    })
}

/// Informed Bayesian Multi-Binomial Test (`multibridge::binom_bf_informed`).
// @method: freq-informed-binomial-bf
#[allow(clippy::too_many_arguments)]
pub fn informed_binomial_bf(
    successes: &[usize],
    trials: &[usize],
    alphas: &[f64],
    betas: &[f64],
    group_names: &[String],
    constraint_syntax: &str,
    mcmc_samples: usize,
    mcmc_burnin: usize,
    bridge_samples: usize,
    ci_level: f64,
    seed: u64,
) -> Result<InformedFrequencyResult> {
    let k = successes.len();
    if k < 2 {
        return Err(BfError::InsufficientData(
            "Multi-binomial test requires at least 2 groups".into(),
        ));
    }
    if trials.len() != k || alphas.len() != k || betas.len() != k || group_names.len() != k {
        return Err(BfError::InvalidInput(
            "successes, trials, alphas, betas, and group_names must have the same length".into(),
        ));
    }
    if alphas.iter().chain(betas.iter()).any(|&v| v <= 0.0 || !v.is_finite()) {
        return Err(BfError::InvalidInput(
            "Beta prior parameters must be positive and finite".into(),
        ));
    }
    for i in 0..k {
        if trials[i] == 0 || successes[i] > trials[i] {
            return Err(BfError::InvalidInput(
                "Each group must have trials >= 1 and 0 <= successes <= trials".into(),
            ));
        }
    }
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(BfError::InvalidInput("ci_level must be in (0, 1)".into()));
    }

    let lbeta2 = |a: f64, b: f64| ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
    let log_coefs: Vec<f64> = successes
        .iter()
        .zip(trials.iter())
        .map(|(&x, &n)| {
            ln_gamma(n as f64 + 1.0) - ln_gamma(x as f64 + 1.0) - ln_gamma((n - x) as f64 + 1.0)
        })
        .collect();
    let sum_log_coef: f64 = log_coefs.iter().sum();

    let mut log_ml_he = sum_log_coef;
    for i in 0..k {
        let xf = successes[i] as f64;
        let nf = trials[i] as f64;
        log_ml_he += lbeta2(xf + alphas[i], nf - xf + betas[i]) - lbeta2(alphas[i], betas[i]);
    }

    let sum_x: f64 = successes.iter().sum::<usize>() as f64;
    let sum_n: f64 = trials.iter().sum::<usize>() as f64;
    let sum_a: f64 = alphas.iter().sum();
    let sum_b: f64 = betas.iter().sum();
    let kf = k as f64;
    let a_h0 = sum_a - kf + 1.0;
    let b_h0 = sum_b - kf + 1.0;
    if a_h0 <= 0.0 || b_h0 <= 0.0 {
        return Err(BfError::InvalidInput(
            "Collapsed null Beta prior parameters sum(alpha) - k + 1 and sum(beta) - k + 1 must be > 0"
                .into(),
        ));
    }
    let log_ml_h0 = sum_log_coef + lbeta2(sum_x + a_h0, sum_n - sum_x + b_h0) - lbeta2(a_h0, b_h0);

    // Encompassing posterior summaries
    let tail = 0.5 * (1.0 - ci_level);
    let mut post_means = Vec::with_capacity(k);
    let mut ci_lowers = Vec::with_capacity(k);
    let mut ci_uppers = Vec::with_capacity(k);
    for i in 0..k {
        let ai = alphas[i] + successes[i] as f64;
        let bi = betas[i] + (trials[i] - successes[i]) as f64;
        let dist = StatrsBeta::new(ai, bi)
            .map_err(|e| BfError::Numerical(format!("Invalid Beta posterior: {e}")))?;
        post_means.push(ai / (ai + bi));
        ci_lowers.push(dist.inverse_cdf(tail));
        ci_uppers.push(dist.inverse_cdf(1.0 - tail));
    }

    let (eqs, clauses) = parse_constraint_syntax(constraint_syntax, group_names)?;
    if eqs.is_empty() && clauses.is_empty() {
        return Ok(InformedFrequencyResult {
            log_marglik: log_ml_he,
            marglik_error: 0.0,
            marglik_pct_error: 0.0,
            log_marglik_null: log_ml_h0,
            log_marglik_encompassing: log_ml_he,
            log_bf_vs_null: log_ml_he - log_ml_h0,
            log_bf_vs_encompassing: 0.0,
            post_means,
            ci_lowers,
            ci_uppers,
            ci_level,
        });
    }

    // 1. Equality Bayes factors (`binom_bf_equality`)
    let mut log_bfe_eq = 0.0;
    for eq in &eqs {
        let ke = eq.len() as f64;
        let mut sx = 0.0;
        let mut sn = 0.0;
        let mut sa = 0.0;
        let mut sb = 0.0;
        let mut lbeta_xe_he = 0.0;
        let mut lbeta_e_he = 0.0;
        for &idx in eq {
            let xf = successes[idx] as f64;
            let nf = trials[idx] as f64;
            sx += xf;
            sn += nf;
            sa += alphas[idx];
            sb += betas[idx];
            lbeta_xe_he += lbeta2(xf + alphas[idx], nf - xf + betas[idx]);
            lbeta_e_he += lbeta2(alphas[idx], betas[idx]);
        }
        let ah0 = sa - ke + 1.0;
        let bh0 = sb - ke + 1.0;
        if ah0 <= 0.0 || bh0 <= 0.0 {
            return Err(BfError::InvalidInput(
                "Collapsed equality Beta prior parameters sum(alpha) - k_eq + 1 and sum(beta) - k_eq + 1 must be > 0"
                    .into(),
            ));
        }
        let lbeta_xe_h0 = lbeta2(sx + ah0, sn - sx + bh0);
        let lbeta_e_h0 = lbeta2(ah0, bh0);
        log_bfe_eq += (lbeta_xe_he - lbeta_e_he) - (lbeta_xe_h0 - lbeta_e_h0);
        if let Ok(dist) = StatrsBeta::new(sx + ah0, sn - sx + bh0) {
            let m = (sx + ah0) / (sn + ah0 + bh0);
            let lo = dist.inverse_cdf(tail);
            let hi = dist.inverse_cdf(1.0 - tail);
            for &idx in eq {
                post_means[idx] = m;
                ci_lowers[idx] = lo;
                ci_uppers[idx] = hi;
            }
        }
    }

    // 2. Inequality Bayes factors
    let mut rng = StdRng::seed_from_u64(seed);
    let n_samp = mcmc_samples.max(500);
    let n_burn = mcmc_burnin.max(50);
    let maxit = bridge_samples.max(100);
    let mut log_bfe_ineq = 0.0;
    let mut re2_total = 0.0;

    for clause in &clauses {
        let g = clause.groups.len();
        let mut a_prior = Vec::with_capacity(g);
        let mut b_prior = Vec::with_capacity(g);
        let mut x_cnts = Vec::with_capacity(g);
        let mut n_cnts = Vec::with_capacity(g);
        for grp in &clause.groups {
            let kg = grp.len() as f64;
            let a_sum: f64 = grp.iter().map(|&idx| alphas[idx]).sum();
            let b_sum: f64 = grp.iter().map(|&idx| betas[idx]).sum();
            let x_sum: f64 = grp.iter().map(|&idx| successes[idx] as f64).sum();
            let n_sum: f64 = grp.iter().map(|&idx| trials[idx] as f64).sum();
            let a_coll = a_sum - (kg - 1.0);
            let b_coll = b_sum - (kg - 1.0);
            if a_coll <= 0.0 || b_coll <= 0.0 {
                return Err(BfError::InvalidInput(
                    "Collapsed equality Beta prior parameters must be > 0".into(),
                ));
            }
            a_prior.push(a_coll);
            b_prior.push(b_coll);
            x_cnts.push(x_sum);
            n_cnts.push(n_sum);
        }
        let a_post: Vec<f64> = a_prior
            .iter()
            .zip(x_cnts.iter())
            .map(|(&a, &x)| a + x)
            .collect();
        let b_post: Vec<f64> = b_prior
            .iter()
            .zip(x_cnts.iter().zip(n_cnts.iter()))
            .map(|(&b, (&x, &n))| b + (n - x))
            .collect();

        let prior_is_uniform = a_prior.iter().chain(b_prior.iter()).all(|&v| (v - 1.0).abs() < 1e-12);
        let (logml_prior, re2_prior) = if prior_is_uniform && !clause.has_free_params {
            (-ln_gamma((g as f64) + 1.0), 0.0)
        } else {
            let (lp, rp, _) =
                bridge_binomial_clause(clause, &a_prior, &b_prior, n_samp, n_burn, maxit, &mut rng);
            (lp, rp)
        };

        let (logml_post, re2_post, post_samples) =
            bridge_binomial_clause(clause, &a_post, &b_post, n_samp, n_burn, maxit, &mut rng);

        log_bfe_ineq += logml_prior - logml_post;
        re2_total += re2_prior + re2_post;

        if g <= k && post_samples.len() > 10 {
            for (gi, grp) in clause.groups.iter().enumerate() {
                let col: Vec<f64> = post_samples.iter().map(|r| r[gi]).collect();
                let (m, lo, hi) = summarize_column_draws(&col, ci_level);
                for &orig_idx in grp {
                    post_means[orig_idx] = m;
                    ci_lowers[orig_idx] = lo;
                    ci_uppers[orig_idx] = hi;
                }
            }
        }
    }

    let log_bfer = log_bfe_eq + log_bfe_ineq;
    let log_ml_hr = log_ml_he - log_bfer;
    let cv = re2_total.max(0.0).sqrt();

    Ok(InformedFrequencyResult {
        log_marglik: log_ml_hr,
        marglik_error: re2_total,
        marglik_pct_error: cv * 100.0,
        log_marglik_null: log_ml_h0,
        log_marglik_encompassing: log_ml_he,
        log_bf_vs_null: log_ml_hr - log_ml_h0,
        log_bf_vs_encompassing: -log_bfer,
        post_means,
        ci_lowers,
        ci_uppers,
        ci_level,
    })
}
