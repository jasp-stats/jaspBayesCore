//! # `jaspbayes-core`
//!
//! High-performance pure-Rust implementation of JASP's Bayesian statistics stack:
//!
//! - **Bayesian t-tests** (`jaspTTests` / `BayesFactor`): one-sample, paired, independent
//!   (default JZS Cauchy, informed Cauchy / Student-t / Normal, two-sided & one-sided,
//!   exact posterior CIs, robustness curves, sequential analysis) + parallel Gibbs
//!   non-parametric rank tests (Mann-Whitney U, Wilcoxon signed-rank).
//! - **Bayesian Equivalence t-tests** (`jaspEquivalenceTTests`): region-null interval tests
//!   for default Cauchy and informed priors (`BF(in vs all)`, `BF(out vs all)`, `BF(in vs out)`).
//! - **Bayesian ANOVA / ANCOVA / RM-ANOVA** (`jaspAnova` / `BayesFactor::anovaBF` / `lmBF`):
//!   streaming O(1)-memory sufficient statistics, `O(p)` 1-block eigendecomposition,
//!   pattern-collapsed exact Schur-complement elimination for random effects, parallel
//!   Laplace-RQMC importance sampling, parallel conjugate-conditional Gibbs & exact O(1)-in-`N`
//!   collapsed posterior sampling, `BF_incl`, and Westfall post-hoc tests.
//! - **Bayesian Frequencies** (`jaspFrequencies` / `BayesFactor::contingencyTableBF` / `abtest`):
//!   exact Binomial, exact Multinomial, all 4 Gunel & Dickey Contingency Table sampling plans
//!   (+ 2x2 Log Odds Ratio & Cramér's V), and deterministic exact Bayesian A/B test.
//! - **Bayesian Correlations** (`bstats` / `jaspRegression::CorrelationBayesian`):
//!   exact Pearson's `r` (Ly et al., 2016), exact Kendall's `tau` (van Doorn et al., 2018),
//!   and parallel latent-normal Gibbs Spearman's `rho` (van Doorn et al., 2020).
//! - **Bayesian Linear & Logistic Regression / BMA** (`BAS::bas.lm` / `BAS::bas.glm` / `jaspRegression`):
//!   exact marginal likelihoods & shrinkage across all JASP/BAS priors, model priors, parallel
//!   exact enumeration & MC3 MCMC search, `BF_incl`, and BMA posterior coefficient summaries.
//! - **Bayesian Mixed Models (`BLMM` / `BGLMM`)** (`jaspMixedModels` / `rstanarm` / `stanova` / `loo` / `emmeans`):
//!   hand-derived analytic gradients for all 8 GLM families & links, Stan `decov()` Cholesky-LKJ
//!   non-centered random effects, parallel `nuts-rs` HMC sampling, `stanova` back-transformed tables,
//!   `VarCorr`, `ranef`, `WAIC` + `PSIS-LOO`, and `emmeans` / `emtrends` / custom contrasts.

pub mod bma;
pub mod correlation;
pub mod design;
pub mod error;
pub mod frequencies;
pub mod lm;
pub mod math;
#[cfg(feature = "mixed")]
pub mod mixed;
pub mod posterior;
pub mod regression;
#[cfg(feature = "mixed")]
pub mod ssm;
pub mod ttest;

pub use bma::{
    compute_model_posteriors, inclusion_bfs, matched_inclusion_bfs,
    matched_inclusion_bfs_with_priors, select_bma_model_indices, weighted_empirical_kde,
    weighted_empirical_quantiles, InclusionBfResult, ModelPosteriorsResult, SelectedBmaModels,
};
pub use correlation::{
    kendall_bf, kendall_bf_from_stat, kendall_robustness_curve, kendall_sequential_at,
    kendall_tau_b, pearson_bf, pearson_bf_from_stat, pearson_r, pearson_robustness_curve,
    pearson_sequential, pearson_sequential_at, spearman_bf, spearman_rho, CorrelationResult,
    SpearmanResult,
};
pub use design::sufficient::{StreamingMaximalDesign, WideRmData};
pub use design::{Column, DataTable, FactorKind, RScaleConfig, Term};
pub use error::{BfError, Result};
pub use frequencies::{
    ab_test_bf, binomial_bf, binomial_sequential, contingency_table_bf, contingency_table_bf_ext,
    informed_binomial_bf, informed_multinomial_bf, loglinear_bf, multinomial_bf, AbTestPrior,
    AbTestResult, BinomialResult, ContingencyResult, ContingencyResultExt, ContingencySampling,
    InformedFrequencyResult, LogLinearCoeffRow, LogLinearColMeta, LogLinearModelRow,
    LogLinearPrior, LogLinearResult, LogLinearSubmodelParam, LogLinearSubmodelResult,
    MultinomialCategorySummary, MultinomialResult, OddsRatioSummary,
};
pub use lm::anova::{anova_bf, anova_bf_wide, eval_models_wide, lm_bf, post_hoc_comparisons};
pub use lm::gibbs::{
    sample_models_posterior_wide, sample_posterior, sample_posterior_streaming,
    sample_posterior_wide,
};
pub use lm::{
    AnovaConfig, AnovaResult, EffectsRow, IntegrationMethod, LmBfConfig, LmBfResult,
    ModelComparisonRow, ModelPrior, ParameterSummary, PostHocRow, PosteriorResult,
};
#[cfg(feature = "mixed")]
pub use mixed::{
    fit_bglmm, fit_bglmm_with_progress, fit_blmm, fit_blmm_with_progress, fit_mixed_model,
    fit_mixed_model_with_progress, CompiledMixedModel, ContrastRow, EmmeansResult, EmmeansRow,
    Family, FitStats, Link, McmcDiagnostics, MixedConfig, MixedFit, ParamDiagnosticSummary,
    ProgressCallback, RandomEffectSpec, RanefGroup, StanovaRow, StanovaTermTable, VarCorrGroup,
};
pub use posterior::{equal_tailed_interval, hpd_interval, summarize_draws, PosteriorDrawSummary};
pub use regression::{
    bas_glm_logistic, bas_lm, BasCoeffSummary, BasLinearConfig, BasLinearPrior, BasLinearResult,
    BasLogisticConfig, BasLogisticPrior, BasLogisticResult, BasModelPrior, BasModelRow,
};
#[cfg(feature = "mixed")]
pub use ssm::{
    eval_ssm_logp_and_grad, normal_mixture_transport, sample_ssm_acceptance,
    sample_ssm_acceptance_with_progress, SsmChainOutput, SsmConfig, SsmSampleResult,
    TransportResult,
};
pub use ttest::equivalence::{equivalence_ttest_bf_from_stat, EquivalenceTTestResult};
pub use ttest::informed::{
    informed_posterior_curve, informed_posterior_summary, informed_ttest_bf_from_stat,
};
pub use ttest::jzs::{
    independent_ttest_bf, one_sample_ttest_bf, paired_ttest_bf, robustness_curve,
    sequential_independent, sequential_one_sample, sequential_one_sample_at, ttest_bf_from_stat,
    ttest_posterior_curve, ttest_posterior_summary,
};
pub use ttest::wilcoxon::{mann_whitney_bf, wilcoxon_signed_rank_bf};
pub use ttest::{
    Alternative, EffectSizePrior, PosteriorCurve, PosteriorSummary, TTestResult, WilcoxonResult,
};
