//! Pure-Rust posterior draw summarization (equal-tailed credible intervals & Chen-Shao HPD).

use serde::{Deserialize, Serialize};

use crate::bma::sorted_quantile_type7;

/// Complete summary of a 1D posterior sample array.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PosteriorDrawSummary {
    pub mean: f64,
    pub sd: f64,
    pub median: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub hpd_lower: f64,
    pub hpd_upper: f64,
}

fn sorted_finite(draws: &[f64]) -> Vec<f64> {
    let mut s: Vec<f64> = draws.iter().copied().filter(|v| v.is_finite()).collect();
    s.sort_by(|a, b| a.total_cmp(b));
    s
}

/// Shortest (Chen-Shao) empirical Highest Posterior Density interval for a 1D sample array.
pub fn hpd_interval(draws: &[f64], prob: f64) -> (f64, f64) {
    let s = sorted_finite(draws);
    hpd_interval_sorted(&s, prob)
}

// @method: post-hpd-interval
pub(crate) fn hpd_interval_sorted(sorted: &[f64], prob: f64) -> (f64, f64) {
    let n = sorted.len();
    if n == 0 {
        return (f64::NAN, f64::NAN);
    }
    if n == 1 {
        return (sorted[0], sorted[0]);
    }
    let gap = ((prob.clamp(0.0, 1.0) * (n as f64)).round() as usize).clamp(1, n - 1);
    let mut best_idx = 0usize;
    let mut best_w = f64::INFINITY;
    for i in 0..(n - gap) {
        let w = sorted[i + gap] - sorted[i];
        if w < best_w {
            best_w = w;
            best_idx = i;
        }
    }
    (sorted[best_idx], sorted[best_idx + gap])
}

/// Equal-tailed credible interval `(alpha/2, 1 - alpha/2)` using R Type-7 linear interpolation.
// @method: post-equal-tailed
pub fn equal_tailed_interval(draws: &[f64], prob: f64) -> (f64, f64) {
    let s = sorted_finite(draws);
    if s.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let alpha = 0.5 * (1.0 - prob.clamp(0.0, 1.0));
    (
        sorted_quantile_type7(&s, alpha),
        sorted_quantile_type7(&s, 1.0 - alpha),
    )
}

/// Summarize a 1D posterior sample array into mean, SD, median, equal-tailed CI, and HPD interval.
// @method: post-summarize-draws
pub fn summarize_draws(draws: &[f64], ci_level: f64) -> PosteriorDrawSummary {
    let s = sorted_finite(draws);
    let n = s.len();
    if n == 0 {
        return PosteriorDrawSummary {
            mean: f64::NAN,
            sd: f64::NAN,
            median: f64::NAN,
            ci_lower: f64::NAN,
            ci_upper: f64::NAN,
            hpd_lower: f64::NAN,
            hpd_upper: f64::NAN,
        };
    }
    let mean = s.iter().sum::<f64>() / (n as f64);
    let sd = if n > 1 {
        let ss: f64 = s.iter().map(|&v| (v - mean) * (v - mean)).sum();
        (ss / ((n - 1) as f64)).max(0.0).sqrt()
    } else {
        0.0
    };
    let alpha = 0.5 * (1.0 - ci_level.clamp(0.0, 1.0));
    let median = sorted_quantile_type7(&s, 0.5);
    let ci_lower = sorted_quantile_type7(&s, alpha);
    let ci_upper = sorted_quantile_type7(&s, 1.0 - alpha);
    let (hpd_lower, hpd_upper) = hpd_interval_sorted(&s, ci_level);
    PosteriorDrawSummary {
        mean,
        sd,
        median,
        ci_lower,
        ci_upper,
        hpd_lower,
        hpd_upper,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hpd_narrower_than_equal_tailed_on_skewed_draws() {
        let draws: Vec<f64> = (1..=10_000)
            .map(|i| -((i as f64) / 10_001.0).ln())
            .collect();
        let s = summarize_draws(&draws, 0.95);
        assert!(s.hpd_lower < s.ci_lower);
        assert!((s.hpd_upper - s.hpd_lower) < (s.ci_upper - s.ci_lower));
        assert!((s.mean - 1.0).abs() < 0.02);
    }
}
