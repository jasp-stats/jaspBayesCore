//! MCMC convergence diagnostics (Vehtari et al., 2021) and posterior summary utilities:
//! - Rank-normalized split-R-hat (`rhat`)
//! - Bulk & tail Effective Sample Size (`ess_bulk`, `ess_tail`) via Geyer's initial positive sequence
//! - Bayesian Fraction of Missing Information (`bfmi`)
//! - MAD-SD (`1.4826 * median(|x - median(x)|)`), quantiles, and exact shortest-interval HPD

use statrs::distribution::{ContinuousCDF, Normal};

/// Posterior summary for a single scalar quantity across MCMC chains.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ParamDiagnosticSummary {
    pub name: String,
    pub mean: f64,
    pub sd: f64,
    pub median: f64,
    pub mad_sd: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub hpd_lower: f64,
    pub hpd_upper: f64,
    pub rhat: f64,
    pub ess_bulk: f64,
    pub ess_tail: f64,
}

/// Summarize a parameter given `chains` (`n_chains` vectors, each of length `n_draws`).
pub fn summarize_chains(
    name: impl Into<String>,
    chains: &[Vec<f64>],
    ci_level: f64,
) -> ParamDiagnosticSummary {
    let mut flat: Vec<f64> = chains.iter().flat_map(|c| c.iter().copied()).collect();
    let n = flat.len() as f64;
    let mean = if flat.is_empty() {
        f64::NAN
    } else {
        flat.iter().sum::<f64>() / n
    };
    let sd = if flat.len() > 1 {
        let var = flat.iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        var.sqrt()
    } else {
        0.0
    };

    flat.sort_by(|a, b| a.total_cmp(b));
    let median = quantile_sorted(&flat, 0.5);
    let mut abs_dev: Vec<f64> = flat.iter().map(|&x| (x - median).abs()).collect();
    abs_dev.sort_by(|a, b| a.total_cmp(b));
    let mad_sd = 1.4826 * quantile_sorted(&abs_dev, 0.5);

    let alpha = 1.0 - ci_level;
    let ci_lower = quantile_sorted(&flat, 0.5 * alpha);
    let ci_upper = quantile_sorted(&flat, 1.0 - 0.5 * alpha);
    let (hpd_lower, hpd_upper) = hpd_interval_sorted(&flat, ci_level);

    let (rhat, ess_bulk, ess_tail) = vehtari_rhat_ess(chains);

    ParamDiagnosticSummary {
        name: name.into(),
        mean,
        sd,
        median,
        mad_sd,
        ci_lower,
        ci_upper,
        hpd_lower,
        hpd_upper,
        rhat,
        ess_bulk,
        ess_tail,
    }
}

/// R type-7 quantile on a pre-sorted slice.
pub fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let p = p.clamp(0.0, 1.0);
    let h = p * ((n - 1) as f64);
    let lo = h.floor() as usize;
    let hi = h.ceil() as usize;
    let frac = h - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Exact shortest-interval Highest Posterior Density (HPD) interval on a pre-sorted slice
/// (matching `coda::HPDinterval` used by `emmeans`).
pub fn hpd_interval_sorted(sorted: &[f64], prob: f64) -> (f64, f64) {
    let n = sorted.len();
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    if n == 1 {
        return (sorted[0], sorted[0]);
    }
    let gap = ((prob.clamp(0.0, 1.0) * (n as f64)).round() as usize)
        .max(1)
        .min(n - 1);
    let mut best_i = 0usize;
    let mut best_width = f64::INFINITY;
    for i in 0..(n - gap) {
        let width = sorted[i + gap] - sorted[i];
        if width < best_width {
            best_width = width;
            best_i = i;
        }
    }
    (sorted[best_i], sorted[best_i + gap])
}

/// Compute Bayesian Fraction of Missing Information (BFMI) for a single chain's energy trace:
/// `BFMI = mean((E_t - E_{t-1})^2) / var(E_t)`.
/// Stan warns when `BFMI < 0.2`.
pub fn bfmi(energies: &[f64]) -> f64 {
    let n = energies.len();
    if n < 3 {
        return f64::NAN;
    }
    let mean = energies.iter().sum::<f64>() / (n as f64);
    let denom: f64 = energies.iter().map(|&e| (e - mean).powi(2)).sum();
    if denom <= 0.0 || !denom.is_finite() {
        return f64::NAN;
    }
    let numer: f64 = energies.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
    numer / denom
}

/// Compute Vehtari et al. (2021) rank-normalized split-R-hat, bulk-ESS, and tail-ESS.
// @method: mixed-vehtari-diagnostics
pub fn vehtari_rhat_ess(chains: &[Vec<f64>]) -> (f64, f64, f64) {
    if chains.is_empty() || chains[0].len() < 4 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if chains.iter().any(|c| c.iter().any(|x| !x.is_finite())) {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    // Check for constant draws
    let first = chains[0][0];
    let is_const = chains
        .iter()
        .all(|c| c.iter().all(|&x| (x - first).abs() == 0.0));
    if is_const {
        return (
            1.0,
            (chains.len() * chains[0].len()) as f64,
            (chains.len() * chains[0].len()) as f64,
        );
    }

    // Split each chain into two halves of equal length (discarding middle draw if odd).
    let split = split_chains(chains);
    if split.len() < 2 || split[0].len() < 2 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }

    // 1. Bulk: rank-normalized z-scores
    let z_bulk = rank_normalize(&split);
    let rhat_bulk = classic_rhat(&z_bulk);
    let ess_bulk = ess_from_split_chains(&z_bulk);

    // 2. Folded rank-normalized z-scores for folded split-R-hat (Vehtari et al. 2021: max(bulk, folded))
    let mut all_vals: Vec<f64> = split.iter().flat_map(|c| c.iter().copied()).collect();
    all_vals.sort_by(|a, b| a.total_cmp(b));
    let med = quantile_sorted(&all_vals, 0.5);
    let folded: Vec<Vec<f64>> = split
        .iter()
        .map(|c| c.iter().map(|&x| (x - med).abs()).collect())
        .collect();
    let z_folded = rank_normalize(&folded);
    let rhat_folded = classic_rhat(&z_folded);
    let rhat = rhat_bulk.max(rhat_folded);

    // 3. Tail ESS: min(ESS(I(x <= q05)), ESS(I(x <= q95)))
    let q05 = quantile_sorted(&all_vals, 0.05);
    let q95 = quantile_sorted(&all_vals, 0.95);
    let ind05: Vec<Vec<f64>> = split
        .iter()
        .map(|c| {
            c.iter()
                .map(|&x| if x <= q05 { 1.0 } else { 0.0 })
                .collect()
        })
        .collect();
    let ind95: Vec<Vec<f64>> = split
        .iter()
        .map(|c| {
            c.iter()
                .map(|&x| if x <= q95 { 1.0 } else { 0.0 })
                .collect()
        })
        .collect();
    let ess_q05 = ess_from_split_chains(&ind05);
    let ess_q95 = ess_from_split_chains(&ind95);
    let ess_tail = ess_q05.min(ess_q95);

    (rhat, ess_bulk, ess_tail)
}

fn split_chains(chains: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let min_len = chains.iter().map(|c| c.len()).min().unwrap_or(0);
    let half = min_len / 2;
    let mut out = Vec::with_capacity(chains.len() * 2);
    for c in chains {
        out.push(c[..half].to_vec());
        out.push(c[(min_len - half)..min_len].to_vec());
    }
    out
}

/// Rank-normalize pooled draws across split chains using Blom's formula `(r - 3/8) / (S + 1/4)`.
fn rank_normalize(chains: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let m = chains.len();
    let n = chains[0].len();
    let total = m * n;
    let mut indexed: Vec<(f64, usize, usize)> = Vec::with_capacity(total);
    for (ci, c) in chains.iter().enumerate() {
        for (di, &val) in c.iter().enumerate() {
            indexed.push((val, ci, di));
        }
    }
    indexed.sort_by(|a, b| a.0.total_cmp(&b.0));

    let std_norm = Normal::new(0.0, 1.0).unwrap();
    let mut out = vec![vec![0.0; n]; m];
    let s_f = total as f64;

    // Average ranks for ties
    let mut i = 0;
    while i < total {
        let mut j = i + 1;
        while j < total && indexed[j].0 == indexed[i].0 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + (j as f64));
        let u = ((avg_rank - 0.375) / (s_f + 0.25)).clamp(1e-12, 1.0 - 1e-12);
        let z = std_norm.inverse_cdf(u);
        for &(_, ci, di) in &indexed[i..j] {
            out[ci][di] = z;
        }
        i = j;
    }
    out
}

fn classic_rhat(chains: &[Vec<f64>]) -> f64 {
    let m = chains.len() as f64;
    let n = chains[0].len() as f64;
    let means: Vec<f64> = chains.iter().map(|c| c.iter().sum::<f64>() / n).collect();
    let grand_mean = means.iter().sum::<f64>() / m;
    let b = n * means
        .iter()
        .map(|&mu| (mu - grand_mean).powi(2))
        .sum::<f64>()
        / (m - 1.0);
    let w: f64 = chains
        .iter()
        .zip(&means)
        .map(|(c, &mu)| c.iter().map(|&x| (x - mu).powi(2)).sum::<f64>() / (n - 1.0))
        .sum::<f64>()
        / m;
    if w <= 0.0 {
        return if b > 0.0 { f64::INFINITY } else { 1.0 };
    }
    let var_hat = ((n - 1.0) / n) * w + b / n;
    (var_hat / w).sqrt()
}

/// Bulk/indicator ESS using Vehtari et al. (2021) multi-chain Geyer initial positive + monotone sequence.
fn ess_from_split_chains(chains: &[Vec<f64>]) -> f64 {
    let m = chains.len();
    let n = chains[0].len();
    let m_f = m as f64;
    let n_f = n as f64;

    let means: Vec<f64> = chains.iter().map(|c| c.iter().sum::<f64>() / n_f).collect();
    let grand_mean = means.iter().sum::<f64>() / m_f;
    let b = n_f
        * means
            .iter()
            .map(|&mu| (mu - grand_mean).powi(2))
            .sum::<f64>()
        / (m_f - 1.0);

    let mut chain_vars = Vec::with_capacity(m);
    let mut centered: Vec<Vec<f64>> = Vec::with_capacity(m);
    for (c, &mu) in chains.iter().zip(&means) {
        let c_cent: Vec<f64> = c.iter().map(|&x| x - mu).collect();
        let v = c_cent.iter().map(|&x| x * x).sum::<f64>() / (n_f - 1.0);
        chain_vars.push(v);
        centered.push(c_cent);
    }
    let w = chain_vars.iter().sum::<f64>() / m_f;
    let var_hat = ((n_f - 1.0) / n_f) * w + b / n_f;
    if var_hat <= 0.0 || !var_hat.is_finite() {
        return (m * n) as f64;
    }

    // Compute per-chain autocovariances up to max_lag via direct O(n * max_lag) or capped at n-1.
    // For typical MCMC chain lengths (500..4000), computing lags dynamically until Geyer's
    // initial positive sequence terminates is ultra-fast (usually < 40 lags for NUTS!).
    let max_lag = n - 1;
    let autocov_at = |lag: usize| -> f64 {
        let mut sum = 0.0;
        for c in &centered {
            let mut dot = 0.0;
            for i in 0..(n - lag) {
                dot += c[i] * c[i + lag];
            }
            sum += dot / n_f; // biased estimator (as in Stan/Vehtari 2021)
        }
        sum / m_f
    };

    let rho_at = |lag: usize| -> f64 {
        if lag == 0 {
            1.0
        } else {
            let acov = autocov_at(lag);
            1.0 - (w - acov) / var_hat
        }
    };

    // Geyer's initial positive sequence + initial monotone sequence on pairs P_t = rho_{2t} + rho_{2t+1}
    let mut p_hat = Vec::new();
    let mut t = 0usize;
    while 2 * t + 1 <= max_lag {
        let pair = rho_at(2 * t) + rho_at(2 * t + 1);
        if pair <= 0.0 {
            break;
        }
        p_hat.push(pair);
        t += 1;
    }

    if p_hat.is_empty() {
        return (m * n) as f64;
    }

    // Enforce monotonicity (Geyer's initial monotone sequence)
    for k in 1..p_hat.len() {
        if p_hat[k] > p_hat[k - 1] {
            p_hat[k] = p_hat[k - 1];
        }
    }

    // tau_hat = -1 + 2 * sum(p_hat) - last_rho_odd (Vehtari et al. 2021 eq. 10)
    let tau = (-1.0 + 2.0 * p_hat.iter().sum::<f64>()).max(1.0 / ((m * n) as f64).ln().max(1.0));
    let raw_ess = (m_f * n_f) / tau;
    // Cap at S * log10(S) per Stan convention for antithetic draws
    raw_ess.min(m_f * n_f * (m_f * n_f).log10().max(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use rand_distr::{Distribution, StandardNormal};

    #[test]
    fn iid_normal_chains_have_rhat_near_one_and_high_ess() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let chains: Vec<Vec<f64>> = (0..4)
            .map(|_| (0..1000).map(|_| StandardNormal.sample(&mut rng)).collect())
            .collect();
        let s = summarize_chains("x", &chains, 0.95);
        assert!((s.rhat - 1.0).abs() < 0.02, "rhat={}", s.rhat);
        assert!(s.ess_bulk > 2500.0, "ess_bulk={}", s.ess_bulk);
        assert!(s.ess_tail > 2000.0, "ess_tail={}", s.ess_tail);
        assert!((s.ci_lower + 1.96).abs() < 0.15);
        assert!((s.hpd_upper - 1.96).abs() < 0.15);
    }

    #[test]
    fn non_converged_chains_give_high_rhat() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let c1: Vec<f64> = (0..500).map(|_| StandardNormal.sample(&mut rng)).collect();
        let c2: Vec<f64> = (0..500)
            .map(|_| { let z: f64 = StandardNormal.sample(&mut rng); 5.0 + z })
            .collect();
        let (rhat, ess_bulk, _) = vehtari_rhat_ess(&[c1, c2]);
        assert!(rhat > 1.5, "expected high rhat, got {rhat}");
        assert!(ess_bulk < 50.0, "expected low ess, got {ess_bulk}");
    }
}
