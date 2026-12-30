//! Data preprocessing, response centering, constant-column detection,
//! cutpoint grid construction (`BART::bartModelMatrix`), and training-data binning.

use crate::error::{BfError, Result};

/// Preprocessed training design matrix and cutpoint tables for active predictors.
#[derive(Debug, Clone)]
pub struct BartCutpoints {
    /// Original number of columns in `x_train`.
    pub n_features_raw: usize,
    /// 0-based indices of retained (non-constant) columns in `x_train`.
    pub active_columns: Vec<usize>,
    /// Strictly increasing cutpoint thresholds for each active column (`len == active_columns.len()`).
    pub cutpoints: Vec<Vec<f64>>,
    /// Column-major binned training predictors: `x_bins[v * n + i]` equals
    /// `cutpoints[v].partition_point(|&c| c <= x[i, active_columns[v]])`, so that
    /// `x[i, active_columns[v]] < cutpoints[v][k]` iff `x_bins[v * n + i] <= k`.
    pub x_bins: Vec<u32>,
    /// Number of training observations.
    pub n_train: usize,
}

impl BartCutpoints {
    /// Number of active (non-constant) predictor columns.
    #[inline]
    pub fn p_active(&self) -> usize {
        self.active_columns.len()
    }

    /// Number of cutpoints available for active column `v`.
    #[inline]
    pub fn n_cuts(&self, v: usize) -> usize {
        self.cutpoints[v].len()
    }

    /// Returns `true` iff training observation `obs` goes LEFT at rule `(v, cut_idx)`,
    /// i.e. `x[obs, active_columns[v]] < cutpoints[v][cut_idx]`.
    #[inline]
    pub fn goes_left(&self, obs: usize, v: usize, cut_idx: usize) -> bool {
        self.x_bins[v * self.n_train + obs] as usize <= cut_idx
    }
}

/// R Type-7 linear-interpolation quantile on an already-sorted slice `xs` (`!xs.is_empty()`).
#[inline]
pub fn sorted_quantile_type7(xs: &[f64], prob: f64) -> f64 {
    debug_assert!(!xs.is_empty());
    let n = xs.len();
    if n == 1 || prob <= 0.0 {
        return xs[0];
    }
    if prob >= 1.0 {
        return xs[n - 1];
    }
    let h = prob * ((n - 1) as f64);
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = h - (lo as f64);
    xs[lo] + frac * (xs[hi] - xs[lo])
}

/// Build cutpoint grids and constant-column mask matching `BART::bartModelMatrix`.
///
/// `x_train` is row-major with `n_train` rows and `n_features` columns (`x_train.len() == n_train * n_features`).
///
/// For each column $j \in \{0, \dots, p_{\mathrm{raw}} - 1\}$:
/// 1. Sort all $n$ values and extract unique values $u_0 < u_1 < \dots < u_{k-1}$.
/// 2. If $k \le 1$, column $j$ is constant and dropped from `active_columns`.
/// 3. Else if $k < \text{numcut}$, cutpoints are exact adjacent midpoints
///    $c_r = \frac{1}{2}(u_r + u_{r+1})$ for $r = 0, \dots, k - 2$.
/// 4. Else if `usequants`, cutpoints are R Type-7 quantiles at
///    $q_r = \frac{r}{\text{numcut} + 1}$ for $r = 1, \dots, \text{numcut}$, deduplicated
///    to strictly increasing thresholds in $(u_0, u_{k-1}]$ (falling back to unique midpoints
///    if heavy ties collapse all quantiles to $u_0$).
/// 5. Else (`usequants == false`), cutpoints are the uniform interior grid
///    $c_r = u_0 + \frac{r}{\text{numcut} + 1}(u_{k-1} - u_0)$ for $r = 1, \dots, \text{numcut}$.
// @method: bart-cutpoints
pub fn build_cutpoints(
    x_train: &[f64],
    n_train: usize,
    n_features: usize,
    numcut: usize,
    usequants: bool,
) -> Result<BartCutpoints> {
    if n_train == 0 {
        return Err(BfError::InsufficientData(
            "x_train must contain at least 1 observation".into(),
        ));
    }
    if x_train.len() != n_train * n_features {
        return Err(BfError::InvalidInput(format!(
            "x_train length ({}) does not match n_train ({}) * n_features ({})",
            x_train.len(),
            n_train,
            n_features
        )));
    }
    if numcut == 0 {
        return Err(BfError::InvalidInput("numcut must be >= 1".into()));
    }
    if x_train.iter().any(|v| !v.is_finite()) {
        return Err(BfError::InvalidInput(
            "x_train contains NaN or infinite values".into(),
        ));
    }

    let mut active_columns = Vec::with_capacity(n_features);
    let mut cutpoints: Vec<Vec<f64>> = Vec::with_capacity(n_features);
    let mut sorted_buf = vec![0.0; n_train];
    let mut uniq_buf = Vec::with_capacity(n_train);

    for j in 0..n_features {
        for i in 0..n_train {
            sorted_buf[i] = x_train[i * n_features + j];
        }
        sorted_buf.sort_by(|a, b| a.total_cmp(b));

        uniq_buf.clear();
        for &v in &sorted_buf {
            if uniq_buf.last().is_none_or(|&prev| prev != v) {
                uniq_buf.push(v);
            }
        }
        let k = uniq_buf.len();
        if k <= 1 {
            // Constant column: drop cleanly from active predictors.
            continue;
        }

        let xmin = uniq_buf[0];
        let xmax = uniq_buf[k - 1];
        let mut cuts = if k < numcut {
            // Exact midpoints between adjacent unique sorted values.
            (0..k - 1)
                .map(|r| 0.5 * (uniq_buf[r] + uniq_buf[r + 1]))
                .collect::<Vec<f64>>()
        } else if usequants {
            let denom = (numcut + 1) as f64;
            let mut qcuts = Vec::with_capacity(numcut);
            for r in 1..=numcut {
                let q = (r as f64) / denom;
                let c = sorted_quantile_type7(&sorted_buf, q);
                // Strict `<` split requires c > xmin so the left branch can be non-empty.
                if c > xmin && c <= xmax && qcuts.last().is_none_or(|&prev| c > prev) {
                    qcuts.push(c);
                }
            }
            if qcuts.is_empty() {
                // Fallback if extreme ties pushed all quantiles to xmin.
                (0..k - 1)
                    .map(|r| 0.5 * (uniq_buf[r] + uniq_buf[r + 1]))
                    .collect::<Vec<f64>>()
            } else {
                qcuts
            }
        } else {
            let denom = (numcut + 1) as f64;
            let span = xmax - xmin;
            let mut ucuts = Vec::with_capacity(numcut);
            for r in 1..=numcut {
                let c = xmin + span * ((r as f64) / denom);
                if c > xmin && c < xmax && ucuts.last().is_none_or(|&prev| c > prev) {
                    ucuts.push(c);
                }
            }
            if ucuts.is_empty() {
                ucuts.push(0.5 * (xmin + xmax));
            }
            ucuts
        };

        // Ensure strictly increasing cutpoints.
        cuts.dedup();
        if cuts.is_empty() {
            continue;
        }
        active_columns.push(j);
        cutpoints.push(cuts);
    }

    let p_act = active_columns.len();
    let mut x_bins = vec![0u32; p_act * n_train];
    for (v, &orig_col) in active_columns.iter().enumerate() {
        let cuts = &cutpoints[v];
        let base = v * n_train;
        for i in 0..n_train {
            let xval = x_train[i * n_features + orig_col];
            let bin = cuts.partition_point(|&c| c <= xval);
            x_bins[base + i] = bin as u32;
        }
    }

    Ok(BartCutpoints {
        n_features_raw: n_features,
        active_columns,
        cutpoints,
        x_bins,
        n_train,
    })
}
