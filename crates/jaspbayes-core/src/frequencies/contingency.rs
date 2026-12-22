//! Exact Bayesian Contingency Tables (Gunel & Dickey, 1974; Jamil et al., 2017).
//!
//! Matches `BayesFactor::contingencyTableBF` to machine precision across all 4 sampling plans:
//! - `Poisson` (`sampleType = "poisson"`)
//! - `JointMultinomial` (`sampleType = "jointMulti"`)
//! - `IndependentMultinomialRows` / `IndependentMultinomialCols` (`sampleType = "indepMulti"`)
//! - `Hypergeometric` (`sampleType = "hypergeom"`, 2×2 tables)
//!
//! Also provides fast conjugate posterior summaries for 2×2 Log Odds Ratio and Cramér's V.

use std::f64::consts::LN_2;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Gamma};
use serde::{Deserialize, Serialize};
use statrs::function::beta::ln_beta;
use statrs::function::gamma::ln_gamma;

use crate::error::{BfError, Result};
use crate::math::quad::quad_log_inf;
use crate::math::special::{
    log_dnorm, log_ndtr, log_norm_cdf, log_norm_ppf, log_norm_sf, log_pbeta_pair, logsumexp,
    quantile_sorted,
};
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

#[inline]
fn softplus_c(x: f64) -> f64 {
    if x > 35.0 {
        x
    } else if x < -35.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn sigmoid_c(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Exact deterministic log-space directional posterior probability for 2x2 non-hypergeometric
/// Gunel-Dickey tables: `ln P(log OR > 0 | y)` (`Greater`) or `ln P(log OR < 0 | y)` (`Less`).
///
/// Since `G_ij ~ Gamma(y_ij + a, rate)` independently across all 4 non-hypergeometric plans,
/// `U1 = G00/(G00+G01) ~ Beta(a1, b1)` and `U2 = G10/(G10+G11) ~ Beta(a2, b2)` are independent,
/// and `log OR > 0 <=> U1 > U2`. Integrating in logit `z = ln(u / (1 - u))` yields a strictly
/// log-concave integrand resolvable to ~12 digits even at `P = 10^{-5000}`.
// @method: freq-contingency-one-sided-or
fn log_prob_or_dir(
    y00: f64,
    y01: f64,
    y10: f64,
    y11: f64,
    a: f64,
    alternative: Alternative,
) -> f64 {
    if alternative == Alternative::TwoSided {
        return 0.0;
    }
    let a1 = y00 + a;
    let b1 = y01 + a;
    let a2 = y10 + a;
    let b2 = y11 + a;
    let lb1 = ln_beta(a1, b1);
    let lb2 = ln_beta(a2, b2);

    let log_integrand = |z: f64| -> f64 {
        let log_u = -softplus_c(-z);
        let log_1mu = -softplus_c(z);
        let log_fz = a1 * log_u + b1 * log_1mu - lb1;
        let u = sigmoid_c(z);
        let one_mu = sigmoid_c(-z);
        let log_cdf = match alternative {
            Alternative::Greater => {
                // ln P(U2 < u) = ln I_u(a2, b2)
                if u <= 0.0 {
                    a2 * log_u - a2.ln() - lb2
                } else if one_mu <= 0.0 {
                    0.0
                } else {
                    log_pbeta_pair(u, one_mu, a2, b2)
                }
            }
            Alternative::Less => {
                // ln P(U2 > u) = ln I_{1-u}(b2, a2)
                if one_mu <= 0.0 {
                    b2 * log_1mu - b2.ln() - lb2
                } else if u <= 0.0 {
                    0.0
                } else {
                    log_pbeta_pair(one_mu, u, b2, a2)
                }
            }
            Alternative::TwoSided => 0.0,
        };
        log_fz + log_cdf
    };

    let z1 = (a1 / b1).ln();
    let z2 = (a2 / b2).ln();
    let v1 = 1.0 / a1 + 1.0 / b1;
    let v2 = 1.0 / a2 + 1.0 / b2;
    let w1 = 1.0 / v1;
    let w2 = 1.0 / v2;
    let z_mid = (w1 * z1 + w2 * z2) / (w1 + w2);
    let sc = v1.min(v2).sqrt().max(1e-4);

    // Bracket unique log-concave mode across [min(z1,z2), max(z1,z2)] and refine via golden section
    let mut lo = z1.min(z2) - 4.0 * sc;
    let mut hi = z1.max(z2) + 4.0 * sc;
    // Quick scan to tighten bracket around true mode
    let n_scan = 24usize;
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;
    let mut xs = Vec::with_capacity(n_scan + 2);
    for i in 0..=n_scan {
        xs.push(lo + (hi - lo) * (i as f64) / (n_scan as f64));
    }
    xs.push(z_mid);
    xs.sort_by(|x, y| x.total_cmp(y));
    for (i, &x) in xs.iter().enumerate() {
        let v = log_integrand(x);
        if v.is_finite() && v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    lo = if best_i > 0 { xs[best_i - 1] } else { xs[0] - 4.0 * sc };
    hi = if best_i + 1 < xs.len() {
        xs[best_i + 1]
    } else {
        xs[xs.len() - 1] + 4.0 * sc
    };
    const INV_PHI: f64 = 0.618_033_988_749_894_9;
    let mut c = hi - INV_PHI * (hi - lo);
    let mut d = lo + INV_PHI * (hi - lo);
    let mut fc = log_integrand(c);
    let mut fd = log_integrand(d);
    for _ in 0..45 {
        if (hi - lo) <= 1e-11 * (1.0 + lo.abs() + hi.abs()) {
            break;
        }
        if fc >= fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - INV_PHI * (hi - lo);
            fc = log_integrand(c);
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + INV_PHI * (hi - lo);
            fd = log_integrand(d);
        }
    }
    let z_mode = 0.5 * (lo + hi);
    let (log_p, _) = quad_log_inf(log_integrand, z_mode, sc.clamp(1e-5, 2.0), 1e-11, 256);
    log_p.min(0.0)
}

/// Exact inverse Mills ratio `phi(alpha) / (1 - Phi(alpha))` for `alpha > 0` (upper tail),
/// avoiding `log_pdf - log_sf` cancellation for huge `alpha`.
#[inline]
fn inv_mills_upper_and_var_factor(alpha: f64) -> (f64, f64) {
    if alpha < 30.0 {
        let lp = log_dnorm(alpha, 0.0, 1.0);
        let lsf = log_ndtr(-alpha);
        let lam = (lp - lsf).exp();
        let vf = (1.0 + alpha * lam - lam * lam).max(1e-16);
        (lam, vf)
    } else {
        let inv = 1.0 / alpha;
        let inv2 = inv * inv;
        // Asymptotic expansion: lambda(a) = a + 1/a - 2/a^3 + 10/a^5 - 74/a^7
        let lam = alpha + inv * (1.0 - inv2 * (2.0 - inv2 * (10.0 - inv2 * 74.0)));
        // Variance factor 1 + a*lam - lam^2 ~ 1/a^2 * (1 - 4/a^2 + 28/a^4)
        let vf = (inv2 * (1.0 - inv2 * (4.0 - inv2 * 28.0))).max(1e-30);
        (lam, vf)
    }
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
// @method: freq-contingency-bf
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

    // Exact deterministic one-sided BF adjustment for 2x2 non-hypergeometric tables
    // (works with zero MC error and even when posterior_samples == 0)
    let adj_log_bf10 = if rows == 2
        && cols == 2
        && sampling != ContingencySampling::Hypergeometric
        && alternative != Alternative::TwoSided
    {
        let log_p_dir = log_prob_or_dir(
            counts[0] as f64,
            counts[1] as f64,
            counts[2] as f64,
            counts[3] as f64,
            a,
            alternative,
        );
        if !log_p_dir.is_finite() {
            return Err(BfError::Numerical(
                "One-sided 2x2 contingency table probability integration failed".into(),
            ));
        }
        log_bf10 + log_p_dir + LN_2
    } else {
        log_bf10
    };

    // Optional conjugate posterior summaries for 2x2 log odds ratio & Cramer's V
    if posterior_samples > 0 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n_cells = rows * cols;
        let orig_y: Vec<f64> = counts.iter().map(|&v| v as f64).collect();
        // Match Gunel-Dickey Poisson posterior rate = 1 + (sum_a / n) => scale = 1 / (1 + sum_a / n)
        let gamma_scale = if sampling == ContingencySampling::Poisson {
            let sum_a = a * (n_cells as f64);
            1.0 / (1.0 + sum_a / n)
        } else {
            1.0
        };
        let gammas: Vec<Gamma<f64>> = orig_y
            .iter()
            .map(|&yi| Gamma::new(yi + a, gamma_scale).unwrap())
            .collect();

        // Conditional sampling matching Gunel & Dickey / BayesFactor::posterior
        let mut lor_draws = if rows == 2 && cols == 2 {
            Vec::with_capacity(posterior_samples)
        } else {
            Vec::new()
        };
        let mut cv_draws = Vec::with_capacity(posterior_samples);
        let mut raw_g = vec![0.0; n_cells];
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
                            let idx = r * cols + c;
                            let g = gammas[idx].sample(&mut rng);
                            raw_g[idx] = g;
                            probs[idx] = g;
                            rs += g;
                        }
                        let weight = orig_yr[r] / n;
                        for c in 0..cols {
                            let idx = r * cols + c;
                            probs[idx] = (probs[idx] / rs) * weight;
                        }
                    }
                }
                ContingencySampling::IndependentMultinomialCols => {
                    for c in 0..cols {
                        let mut cs = 0.0;
                        for r in 0..rows {
                            let idx = r * cols + c;
                            let g = gammas[idx].sample(&mut rng);
                            raw_g[idx] = g;
                            probs[idx] = g;
                            cs += g;
                        }
                        let weight = orig_yc[c] / n;
                        for r in 0..rows {
                            let idx = r * cols + c;
                            probs[idx] = (probs[idx] / cs) * weight;
                        }
                    }
                }
                _ => {
                    let mut s = 0.0;
                    for i in 0..n_cells {
                        let g = gammas[i].sample(&mut rng);
                        raw_g[i] = g;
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
                // Compute log OR directly from raw positive Gamma draws (well-defined even on zero margins!)
                let lor = raw_g[0].ln() + raw_g[3].ln() - raw_g[1].ln() - raw_g[2].ln();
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
            log_bf10: adj_log_bf10,
            bf10: adj_log_bf10.exp(),
            bf01: (-adj_log_bf10).exp(),
            log_odds_ratio: None,
            cramers_v: None,
        },
        log_or_draws: Vec::new(),
        cramers_v_draws: Vec::new(),
    })
}

// @method: freq-contingency-lor-summary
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
            let mut filtered: Vec<f64> = draws.iter().copied().filter(|&v| v >= 0.0).collect();
            if filtered.len() >= 20 {
                return summarize_draws(&mut filtered, ci_level);
            }
            let alpha = -mean / sd;
            let (lam, vf) = inv_mills_upper_and_var_factor(alpha);
            let mean_t = (mean + sd * lam).max(0.0);
            let sd_t = sd * vf.sqrt();
            let log_ra = log_norm_sf(0.0, mean, sd);
            let q_gt = |q: f64| -> f64 {
                let lp_upper = (1.0 - q).ln() + log_ra;
                (2.0 * mean - log_norm_ppf(lp_upper, mean, sd)).max(0.0)
            };
            OddsRatioSummary {
                mean: mean_t,
                median: q_gt(0.5),
                sd: sd_t,
                ci_lower: q_gt(lo_p),
                ci_upper: q_gt(hi_p),
                ci_level,
            }
        }
        Alternative::Less => {
            let mut filtered: Vec<f64> = draws.iter().copied().filter(|&v| v <= 0.0).collect();
            if filtered.len() >= 20 {
                return summarize_draws(&mut filtered, ci_level);
            }
            let alpha = mean / sd;
            let (lam, vf) = inv_mills_upper_and_var_factor(alpha);
            let mean_t = (mean - sd * lam).min(0.0);
            let sd_t = sd * vf.sqrt();
            let log_la = log_norm_cdf(0.0, mean, sd);
            let q_lt = |q: f64| -> f64 { log_norm_ppf(q.ln() + log_la, mean, sd).min(0.0) };
            OddsRatioSummary {
                mean: mean_t,
                median: q_lt(0.5),
                sd: sd_t,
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
