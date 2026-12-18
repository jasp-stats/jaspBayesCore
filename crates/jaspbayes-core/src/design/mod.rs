pub mod contrasts;
pub mod model_space;
pub mod sufficient;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{BfError, Result};

/// Whether a categorical variable is a fixed factor or random factor (e.g., subject).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FactorKind {
    Fixed,
    Random,
}

/// Column data in a `DataTable`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Column {
    /// Categorical factor with level indices `0..levels.len()`.
    Factor {
        levels: Vec<String>,
        codes: Vec<usize>,
        kind: FactorKind,
    },
    /// Compact integer-coded random grouping factor (`0..n_groups`) without storing
    /// `n_groups` heap-allocated label strings (crucial when `n_groups` is in the millions).
    RandomIndex { n_groups: usize, codes: Vec<u32> },
    /// Continuous numeric covariate.
    Continuous(Vec<f64>),
}

/// Tabular dataset for linear models / ANOVA / ANCOVA / RM-ANOVA.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DataTable {
    pub y: Vec<f64>,
    pub columns: BTreeMap<String, Column>,
}

impl DataTable {
    pub fn new(y: Vec<f64>) -> Result<Self> {
        if y.len() < 2 {
            return Err(BfError::InsufficientData(
                "Response vector needs >= 2 rows".into(),
            ));
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(BfError::InvalidInput(
                "Response vector contains NaN or Inf".into(),
            ));
        }
        Ok(Self {
            y,
            columns: BTreeMap::new(),
        })
    }

    pub fn n_rows(&self) -> usize {
        self.y.len()
    }

    /// Add a categorical factor from string labels (sorted alphabetically for deterministic levels).
    pub fn add_factor<S: AsRef<str>>(
        &mut self,
        name: impl Into<String>,
        values: &[S],
        kind: FactorKind,
    ) -> Result<()> {
        if values.len() != self.y.len() {
            return Err(BfError::InvalidInput(format!(
                "Factor length {} does not match response length {}",
                values.len(),
                self.y.len()
            )));
        }
        let mut unique: Vec<String> = values.iter().map(|s| s.as_ref().to_string()).collect();
        unique.sort();
        unique.dedup();
        if unique.len() < 2 {
            return Err(BfError::Design(format!(
                "Factor must have at least 2 distinct levels (got {})",
                unique.len()
            )));
        }
        let mut map = BTreeMap::new();
        for (i, lvl) in unique.iter().enumerate() {
            map.insert(lvl.as_str(), i);
        }
        let codes: Vec<usize> = values.iter().map(|s| map[s.as_ref()]).collect();
        self.columns.insert(
            name.into(),
            Column::Factor {
                levels: unique,
                codes,
                kind,
            },
        );
        Ok(())
    }

    /// Add a categorical factor preserving explicit caller-specified `levels` order
    /// (e.g., Arrow `Dictionary` / Polars `pl.Enum` category order instead of lexicographical sorting).
    pub fn add_factor_with_levels<S: AsRef<str>>(
        &mut self,
        name: impl Into<String>,
        values: &[S],
        levels: Vec<String>,
        kind: FactorKind,
    ) -> Result<()> {
        if values.len() != self.y.len() {
            return Err(BfError::InvalidInput(format!(
                "Factor length {} does not match response length {}",
                values.len(),
                self.y.len()
            )));
        }
        if levels.len() < 2 {
            return Err(BfError::Design(format!(
                "Factor must have at least 2 distinct levels (got {})",
                levels.len()
            )));
        }
        let mut map = BTreeMap::new();
        for (i, lvl) in levels.iter().enumerate() {
            if map.insert(lvl.as_str(), i).is_some() {
                return Err(BfError::InvalidInput(format!(
                    "Duplicate factor level '{lvl}'"
                )));
            }
        }
        let mut codes = Vec::with_capacity(values.len());
        for v in values {
            let s = v.as_ref();
            let Some(&idx) = map.get(s) else {
                return Err(BfError::InvalidInput(format!(
                    "Factor value '{s}' not found in provided levels {levels:?}"
                )));
            };
            codes.push(idx);
        }
        self.add_factor_codes(name, levels, codes, kind)
    }

    /// Add a categorical factor directly from pre-encoded level indices `0..levels.len()`.
    pub fn add_factor_codes(
        &mut self,
        name: impl Into<String>,
        levels: Vec<String>,
        codes: Vec<usize>,
        kind: FactorKind,
    ) -> Result<()> {
        if codes.len() != self.y.len() {
            return Err(BfError::InvalidInput(format!(
                "Factor length {} does not match response length {}",
                codes.len(),
                self.y.len()
            )));
        }
        if levels.len() < 2 {
            return Err(BfError::Design(format!(
                "Factor must have at least 2 distinct levels (got {})",
                levels.len()
            )));
        }
        let n_lvls = levels.len();
        if codes.iter().any(|&c| c >= n_lvls) {
            return Err(BfError::InvalidInput(format!(
                "Factor code out of range 0..{n_lvls}"
            )));
        }
        self.columns.insert(
            name.into(),
            Column::Factor {
                levels,
                codes,
                kind,
            },
        );
        Ok(())
    }

    /// Add a compact integer-coded random grouping factor (`0..n_groups`) with zero string allocation.
    pub fn add_random_index(
        &mut self,
        name: impl Into<String>,
        n_groups: usize,
        codes: Vec<u32>,
    ) -> Result<()> {
        if codes.len() != self.y.len() {
            return Err(BfError::InvalidInput(format!(
                "Random factor length {} does not match response length {}",
                codes.len(),
                self.y.len()
            )));
        }
        if n_groups < 2 {
            return Err(BfError::Design(format!(
                "Random grouping factor must have at least 2 groups (got {n_groups})"
            )));
        }
        if codes.iter().any(|&c| (c as usize) >= n_groups) {
            return Err(BfError::InvalidInput(format!(
                "Random group code out of range 0..{n_groups}"
            )));
        }
        self.columns
            .insert(name.into(), Column::RandomIndex { n_groups, codes });
        Ok(())
    }

    /// Add a continuous covariate.
    pub fn add_continuous(&mut self, name: impl Into<String>, values: Vec<f64>) -> Result<()> {
        if values.len() != self.y.len() {
            return Err(BfError::InvalidInput(format!(
                "Covariate length {} does not match response length {}",
                values.len(),
                self.y.len()
            )));
        }
        if values.iter().any(|v| !v.is_finite()) {
            return Err(BfError::InvalidInput(
                "Covariate contains NaN or Inf".into(),
            ));
        }
        self.columns.insert(name.into(), Column::Continuous(values));
        Ok(())
    }
}

/// A model term such as `["A"]` (main effect) or `["A", "B"]` (interaction).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Term {
    pub components: Vec<String>,
}

impl Term {
    pub fn new(mut components: Vec<String>) -> Self {
        components.sort();
        components.dedup();
        Self { components }
    }

    pub fn main(name: impl Into<String>) -> Self {
        Self {
            components: vec![name.into()],
        }
    }

    pub fn interaction(parts: &[&str]) -> Self {
        Self::new(parts.iter().map(|s| s.to_string()).collect())
    }

    pub fn label(&self) -> String {
        self.components.join(":")
    }

    /// Returns true if `other` is a strict subset of `self` (i.e., `other` is marginal to `self`).
    pub fn has_marginal(&self, other: &Term) -> bool {
        other.components.len() < self.components.len()
            && other.components.iter().all(|c| self.components.contains(c))
    }
}

/// Cauchy prior scale (`r`) configuration matching R's `BayesFactor` & JASP defaults.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RScaleConfig {
    /// Fixed factor main/interaction r-scale (JASP default: 0.5, "medium").
    pub rscale_fixed: f64,
    /// Random factor / random slope r-scale (JASP default: 1.0, "nuisance").
    pub rscale_random: f64,
    /// Continuous covariate r-scale (JASP default: sqrt(2)/4 ≈ 0.35355339, "medium").
    pub rscale_cont: f64,
    /// Optional per-term overrides keyed by term name (order-insensitive on `:` components).
    pub rscale_effects: BTreeMap<String, f64>,
}

impl RScaleConfig {
    /// Look up an explicit per-effect override for `term`, matching interaction components
    /// regardless of ordering (e.g. `"w1:subj"` and `"subj:w1"` both match).
    pub fn lookup_effect(&self, term: &Term) -> Option<f64> {
        if self.rscale_effects.is_empty() {
            return None;
        }
        let canon = term.label();
        if let Some(&v) = self.rscale_effects.get(&canon) {
            return Some(v);
        }
        for (k, &v) in &self.rscale_effects {
            let mut parts: Vec<&str> = k.split(':').map(str::trim).collect();
            parts.sort_unstable();
            parts.dedup();
            if parts.len() == term.components.len()
                && parts
                    .iter()
                    .zip(term.components.iter())
                    .all(|(a, b)| *a == b.as_str())
            {
                return Some(v);
            }
        }
        None
    }
}

impl Default for RScaleConfig {
    fn default() -> Self {
        Self {
            rscale_fixed: 0.5,
            rscale_random: 1.0,
            rscale_cont: std::f64::consts::SQRT_2 / 4.0,
            rscale_effects: BTreeMap::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_factor_with_levels_preserves_non_alphabetical_order() {
        let mut dt = DataTable::new(vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let vals = vec!["Control", "Active", "Control", "Active"];
        let lvls = vec!["Control".to_string(), "Active".to_string()];
        dt.add_factor_with_levels("trt", &vals, lvls.clone(), FactorKind::Fixed)
            .unwrap();
        match dt.columns.get("trt").unwrap() {
            Column::Factor { levels, codes, kind } => {
                assert_eq!(levels, &lvls);
                assert_eq!(codes, &vec![0, 1, 0, 1]);
                assert_eq!(*kind, FactorKind::Fixed);
            }
            _ => panic!("expected Factor column"),
        }
    }

    #[test]
    fn add_factor_with_levels_rejects_unknown_or_duplicate_levels() {
        let mut dt = DataTable::new(vec![1.0, 2.0]).unwrap();
        let err_dup = dt.add_factor_with_levels(
            "a",
            &["X", "X"],
            vec!["X".into(), "X".into()],
            FactorKind::Fixed,
        );
        assert!(err_dup.is_err());

        let err_missing = dt.add_factor_with_levels(
            "b",
            &["X", "Y"],
            vec!["X".into(), "Z".into()],
            FactorKind::Fixed,
        );
        assert!(err_missing.is_err());
    }
}
