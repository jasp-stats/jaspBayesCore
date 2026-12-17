//! Exact Bayesian Contingency Tables (Gunel & Dickey, 1974; Jamil et al., 2017).
//!
//! Matches `BayesFactor::contingencyTableBF` to machine precision across all 4 sampling plans:
//! - `Poisson` (`sampleType = "poisson"`)
//! - `JointMultinomial` (`sampleType = "jointMulti"`)
//! - `IndependentMultinomialRows` / `IndependentMultinomialCols` (`sampleType = "indepMulti"`)
//! - `Hypergeometric` (`sampleType = "hypergeom"`, 2×2 tables)
//!
//! Also provides fast conjugate posterior summaries for 2×2 Log Odds Ratio and Cramér's V.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Gamma};
use serde::{Deserialize, Serialize};
use statrs::function::gamma::ln_gamma;

use crate::error::{BfError, Result};
use crate::math::special::{log_norm_cdf, log_norm_ppf, log_norm_sf, logsumexp, quantile_sorted};
use crate::ttest::Alternative;

/// Contingency table sampling plan (Gunel & Dickey, 1974).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContingencySampling {
    Poisson,
    JointMultinomial,
    IndependentMultinomialRows,
    IndependentMultinomialCols,
    Hypergeometric,
}

/// Posterior summary for a 2×2 Log Odds Ratio or Cramér's V.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OddsRatioSummary {
    pub mean: f64,
    pub median: f64,
    pub sd: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub ci_level: f64,
}

/// Result of a Bayesian Contingency Table test.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContingencyResult {
    pub rows: usize,
    pub cols: usize,
    pub total_count: usize,
    pub sampling: ContingencySampling,
    pub prior_concentration: f64,
    pub log_bf10: f64,
    pub bf10: f64,
    pub bf01: f64,
    /// Present for 2×2 tables (posterior of `log((p11 * p22) / (p12 * p21))`).
    pub log_odds_ratio: Option<OddsRatioSummary>,
    /// Posterior summary of Cramér's V.
    pub cramers_v: Option<OddsRatioSummary>,
}

#[inline]
fn ldirich(a: &[f64]) -> f64 {
    let sum: f64 = a.iter().sum();
    a.iter().map(|&v| ln_gamma(v)).sum::<f64>() - ln_gamma(sum)
}

#[inline]
fn ldirich1(y: &[f64], a: f64) -> f64 {
    y.iter().map(|&yi| ln_gamma(a) - ln_gamma(a + yi)).sum()
}

#[inline]
fn pcomb(x: &[f64]) -> f64 {
    let sum: f64 = x.iter().sum();
    ln_gamma(sum + 1.0) - x.iter().map(|&v| ln_gamma(v + 1.0)).sum::<f64>()
}

/// Result of a Bayesian Contingency Table test with optional raw posterior samples.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContingencyResultExt {
    pub base: ContingencyResult,
    pub log_or_draws: Vec<f64>,
    pub cramers_v_draws: Vec<f64>,
}

/// Compute exact Bayesian Contingency Table `BF10` (`counts` stored in row-major order: `rows * cols`).
pub fn contingency_table_bf(
    counts: &[usize],
    rows: usize,
    cols: usize,
    sampling: ContingencySampling,
    prior_concentration: f64,
    posterior_samples: usize,
    ci_level: f64,
    seed: u64,
) -> Result<ContingencyResult> {
    let ext = contingency_table_bf_ext(
        counts,
        rows,
        cols,
        sampling,
        prior_concentration,
        posterior_samples,
        ci_level,
        Alternative::TwoSided,
        false,
        seed,
    )?;
    Ok(ext.base)
}

/// Extended Bayesian Contingency Table test supporting 2x2 one-sided `Alternative` (`greater`/`less`)
/// and optional retention of posterior log-OR and Cramér's V draws for density plots.
#[allow(clippy::too_many_arguments)]
pub fn contingency_table_bf_ext(
    counts: &[usize],
    rows: usize,
    cols: usize,
    sampling: ContingencySampling,
    prior_concentration: f64,
    posterior_samples: usize,
    ci_level: f64,
    alternative: Alternative,
    return_samples: bool,
    seed: u64,
) -> Result<ContingencyResultExt> {
    if rows < 2 || cols < 2 {
        return Err(BfError::InvalidInput(
            "Contingency table must be at least 2x2".into(),
        ));
    }
    if counts.len() != rows * cols {
        return Err(BfError::InvalidInput(format!(
            "counts length ({}) != rows * cols ({})",
            counts.len(),
            rows * cols
        )));
    }
    if prior_concentration < 1.0 || !prior_concentration.is_finite() {
        return Err(BfError::InvalidInput(
            "prior_concentration must be >= 1.0".into(),
        ));
    }
    if !(0.0 < ci_level && ci_level < 1.0) {
        return Err(BfError::InvalidInput("ci_level must be in (0, 1)".into()));
    }
    let total_count: usize = counts.iter().sum();
    if total_count == 0 {
        return Err(BfError::InsufficientData(
            "Total contingency table count must be >= 1".into(),
        ));
    }

    // For IndependentMultinomialCols, transpose the table so fixed margin is rows
    let (r_eff, c_eff, y_mat): (usize, usize, Vec<f64>) =
        if sampling == ContingencySampling::IndependentMultinomialCols {
            let mut t = vec![0.0; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    t[c * rows + r] = counts[r * cols + c] as f64;
                }
            }
            (cols, rows, t)
        } else {
            (rows, cols, counts.iter().map(|&v| v as f64).collect())
        };

    let n = total_count as f64;
    let a = prior_concentration;
    let mut yr = vec![0.0; r_eff];
    let mut yc = vec![0.0; c_eff];
    for r in 0..r_eff {
        for c in 0..c_eff {
            let v = y_mat[r * c_eff + c];
            yr[r] += v;
            yc[c] += v;
        }
    }

    let ar = vec![a * (c_eff as f64); r_eff];
    let ac = vec![a * (r_eff as f64); c_eff];
    let a_flat = vec![a; r_eff * c_eff];
    let ya_flat: Vec<f64> = y_mat.iter().map(|&v| v + a).collect();

    let ar_adj: Vec<f64> = ar.iter().map(|&v| v - (c_eff as f64 - 1.0)).collect();
    let ac_adj: Vec<f64> = ac.iter().map(|&v| v - (r_eff as f64 - 1.0)).collect();
    let yr_adj: Vec<f64> = yr
        .iter()
        .zip(ar_adj.iter())
        .map(|(&y, &aa)| y + aa)
        .collect();
    let yc_adj: Vec<f64> = yc
        .iter()
        .zip(ac_adj.iter())
        .map(|(&y, &aa)| y + aa)
        .collect();

    let log_bf10 = match sampling {
        ContingencySampling::Poisson => {
            let df = ((r_eff - 1) * (c_eff - 1)) as f64;
            let sum_a = a * ((r_eff * c_eff) as f64);
            let b = sum_a / n;
            ln_gamma(sum_a - df)
                - df * (1.0 + 1.0 / b).ln()
                - ln_gamma(n + sum_a - df)
                - ldirich(&yr_adj)
                + ldirich(&ar_adj)
                - ldirich(&yc_adj)
                + ldirich(&ac_adj)
                - ldirich1(&y_mat, a)
        }
        ContingencySampling::JointMultinomial => {
            ldirich(&ya_flat) + ldirich(&ar_adj) + ldirich(&ac_adj)
                - ldirich(&a_flat)
                - ldirich(&yr_adj)
                - ldirich(&yc_adj)
        }
        ContingencySampling::IndependentMultinomialRows
        | ContingencySampling::IndependentMultinomialCols => {
            let yr_ar: Vec<f64> = yr.iter().zip(ar.iter()).map(|(&y, &aa)| y + aa).collect();
            ldirich(&ac_adj) + ldirich(&ar) + ldirich(&ya_flat)
                - ldirich(&yc_adj)
                - ldirich(&yr_ar)
                - ldirich(&a_flat)
        }
        ContingencySampling::Hypergeometric => {
            if rows != 2 || cols != 2 {
                return Err(BfError::InvalidInput(
                    "Hypergeometric contingency table BF is restricted to 2x2 tables".into(),
                ));
            }
            // Match BayesFactor:::contingencyHypergeometric exactly
            let m0 = yc[0] as usize;
            let m1 = yc[1] as usize;
            let m2 = yr[0] as usize;
            let m3 = yr[1] as usize;
            let upper = m0.min(m2);
            let min_m = m0.min(m1).min(m2).min(m3);
            let lower = if min_m < upper { upper - min_m } else { 0 };
            let mut terms = Vec::with_capacity(upper - lower + 1);
            for i in lower..=upper {
                let y1 = [
                    i as f64,
                    (m0 - i) as f64,
                    (m2 - i) as f64,
                    (m3 + i - m0) as f64,
                ];
                let y1a = [y1[0] + a, y1[1] + a, y1[2] + a, y1[3] + a];
                terms.push(pcomb(&y1) + ldirich(&y1a) - ldirich(&a_flat));
            }
            let sum_mar = logsumexp(&terms);
            ldirich(&ya_flat) + pcomb(&yc) + pcomb(&yr) - ldirich(&a_flat) - sum_mar
        }
    };

    // Optional conjugate posterior summaries for 2x2 log odds ratio & Cramer's V
    if posterior_samples > 0 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n_cells = rows * cols;
        let orig_y: Vec<f64> = counts.iter().map(|&v| v as f64).collect();
        let gammas: Vec<Gamma<f64>> = orig_y
            .iter()
            .map(|&yi| Gamma::new(yi + a, 1.0).unwrap())
            .collect();

        // Conditional sampling matching Gunel & Dickey / BayesFactor::posterior
        let mut lor_draws = if rows == 2 && cols == 2 {
            Vec::with_capacity(posterior_samples)
        } else {
            Vec::new()
        };
        let mut cv_draws = Vec::with_capacity(posterior_samples);
        let mut probs = vec![0.0; n_cells];
        let mut r_marg = vec![0.0; rows];
        let mut c_marg = vec![0.0; cols];
        let min_dim = (rows.min(cols) - 1) as f64;
        let orig_yr: Vec<f64> = (0..rows)
            .map(|r| (0..cols).map(|c| orig_y[r * cols + c]).sum::<f64>())
            .collect();
        let orig_yc: Vec<f64> = (0..cols)
            .map(|c| (0..rows).map(|r| orig_y[r * cols + c]).sum::<f64>())
            .collect();

        for _ in 0..posterior_samples {
            let mut eff_n = n;
            match sampling {
                ContingencySampling::IndependentMultinomialRows => {
                    for r in 0..rows {
                        let mut rs = 0.0;
                        for c in 0..cols {
                            let g = gammas[r * cols + c].sample(&mut rng);
                            probs[r * cols + c] = g;
                            rs += g;
                        }
                        let weight = orig_yr[r] / n;
                        for c in 0..cols {
                            probs[r * cols + c] = (probs[r * cols + c] / rs) * weight;
                        }
                    }
                }
                ContingencySampling::IndependentMultinomialCols => {
                    for c in 0..cols {
                        let mut cs = 0.0;
                        for r in 0..rows {
                            let g = gammas[r * cols + c].sample(&mut rng);
                            probs[r * cols + c] = g;
                            cs += g;
                        }
                        let weight = orig_yc[c] / n;
                        for r in 0..rows {
                            probs[r * cols + c] = (probs[r * cols + c] / cs) * weight;
                        }
                    }
                }
                _ => {
                    let mut s = 0.0;
                    for i in 0..n_cells {
                        let g = gammas[i].sample(&mut rng);
                        probs[i] = g;
                        s += g;
                    }
                    if sampling == ContingencySampling::Poisson {
                        eff_n = s;
                    }
                    for p in &mut probs {
                        *p /= s;
                    }
                }
            }
            if rows == 2 && cols == 2 {
                // Row-major: [p00, p01, p10, p11] -> OR = (p00 * p11) / (p01 * p10)
                let lor = (probs[0] * probs[3]).ln() - (probs[1] * probs[2]).ln();
                if lor.is_finite() {
                    lor_draws.push(lor);
                }
            }
            r_marg.fill(0.0);
            c_marg.fill(0.0);
            for r in 0..rows {
                for c in 0..cols {
                    let p = probs[r * cols + c];
                    r_marg[r] += p;
                    c_marg[c] += p;
                }
            }
            let phi2 = if rows == 2 && cols == 2 {
                // Match R stats::chisq.test(correct = TRUE) Yates continuity correction on 2x2 tables
                let marg_prod = r_marg[0] * r_marg[1] * c_marg[0] * c_marg[1];
                if marg_prod > 0.0 && eff_n > 0.0 {
                    let ad_bc = (probs[0] * probs[3] - probs[1] * probs[2]).abs();
                    let adj = (ad_bc - 0.5 / eff_n).max(0.0);
                    (adj * adj) / marg_prod
                } else {
                    0.0
                }
            } else {
                let mut p2 = 0.0;
                for r in 0..rows {
                    for c in 0..cols {
                        let exp_p = r_marg[r] * c_marg[c];
                        if exp_p > 0.0 {
                            let d = probs[r * cols + c] - exp_p;
                            p2 += d * d / exp_p;
                        }
                    }
                }
                p2
            };
            cv_draws.push((phi2 / min_dim).max(0.0).sqrt());
        }

        // Optional one-sided BF adjustment + normal-approx truncated CI for 2x2 non-hypergeometric
        let mut adj_log_bf10 = log_bf10;
        if rows == 2
            && cols == 2
            && sampling != ContingencySampling::Hypergeometric
            && alternative != Alternative::TwoSided
            && !lor_draws.is_empty()
        {
            let prop_c = match alternative {
                Alternative::Greater => {
                    (lor_draws.iter().filter(|&&v| v >= 0.0).count() as f64)
                        / (lor_draws.len() as f64)
                }
                Alternative::Less => {
                    (lor_draws.iter().filter(|&&v| v < 0.0).count() as f64)
                        / (lor_draws.len() as f64)
                }
                Alternative::TwoSided => 0.5,
            };
            if prop_c > 0.0 {
                adj_log_bf10 += prop_c.ln() - 0.5_f64.ln();
            } else {
                adj_log_bf10 = f64::NEG_INFINITY;
            }
        }

        let lor_sum = if !lor_draws.is_empty() {
            Some(summarize_lor_draws(&mut lor_draws, ci_level, alternative))
        } else {
            None
        };
        let cv_sum = Some(summarize_draws(&mut cv_draws, ci_level));
        let (out_lor, out_cv) = if return_samples {
            (lor_draws, cv_draws)
        } else {
            (Vec::new(), Vec::new())
        };
        return Ok(ContingencyResultExt {
            base: ContingencyResult {
                rows,
                cols,
                total_count,
                sampling,
                prior_concentration,
                log_bf10: adj_log_bf10,
                bf10: adj_log_bf10.exp(),
                bf01: (-adj_log_bf10).exp(),
                log_odds_ratio: lor_sum,
                cramers_v: cv_sum,
            },
            log_or_draws: out_lor,
            cramers_v_draws: out_cv,
        });
    }

    Ok(ContingencyResultExt {
        base: ContingencyResult {
            rows,
            cols,
            total_count,
            sampling,
            prior_concentration,
            log_bf10,
            bf10: log_bf10.exp(),
            bf01: (-log_bf10).exp(),
            log_odds_ratio: None,
            cramers_v: None,
        },
        log_or_draws: Vec::new(),
        cramers_v_draws: Vec::new(),
    })
}

fn summarize_lor_draws(
    draws: &mut [f64],
    ci_level: f64,
    alternative: Alternative,
) -> OddsRatioSummary {
    if alternative == Alternative::TwoSided {
        return summarize_draws(draws, ci_level);
    }
    let n = draws.len() as f64;
    let mean = draws.iter().sum::<f64>() / n;
    let var = draws.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    let sd = var.sqrt().max(1e-12);
    let lo_p = 0.5 * (1.0 - ci_level);
    let hi_p = 1.0 - lo_p;
    match alternative {
        Alternative::Greater => {
            let log_ra = log_norm_sf(0.0, mean, sd);
            let q_gt = |q: f64| -> f64 {
                let lp_upper = (1.0 - q).ln() + log_ra;
                (2.0 * mean - log_norm_ppf(lp_upper, mean, sd)).max(0.0)
            };
            OddsRatioSummary {
                mean,
                median: q_gt(0.5),
                sd,
                ci_lower: q_gt(lo_p),
                ci_upper: q_gt(hi_p),
                ci_level,
            }
        }
        Alternative::Less => {
            let log_la = log_norm_cdf(0.0, mean, sd);
            let q_lt = |q: f64| -> f64 { log_norm_ppf(q.ln() + log_la, mean, sd).min(0.0) };
            OddsRatioSummary {
                mean,
                median: q_lt(0.5),
                sd,
                ci_lower: q_lt(lo_p),
                ci_upper: q_lt(hi_p),
                ci_level,
            }
        }
        Alternative::TwoSided => unreachable!(),
    }
}

fn summarize_draws(draws: &mut [f64], ci_level: f64) -> OddsRatioSummary {
    let n = draws.len() as f64;
    let mean = draws.iter().sum::<f64>() / n;
    let var = draws.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    draws.sort_by(|a, b| a.total_cmp(b));
    let alpha = 0.5 * (1.0 - ci_level);
    OddsRatioSummary {
        mean,
        median: quantile_sorted(draws, 0.5),
        sd: var.sqrt(),
        ci_lower: quantile_sorted(draws, alpha),
        ci_upper: quantile_sorted(draws, 1.0 - alpha),
        ci_level,
    }
}
