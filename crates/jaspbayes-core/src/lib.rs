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
//! - **Bayesian Structural Time Series (`BSTS`)** (`bsts` / `Boom` / `BoomSpikeSlab` / `jaspTimeSeries` / `jaspBsts`):
//!   Joseph-stabilized univariate Kalman filter & exact RTS disturbance smoother (with missing `NA`
//!   observations), zero-refactor Durbin–Koopman (2002) simulation smoother, all 6 Gaussian state
//!   components (Local Level, Local Linear Trend, Semi-Local Linear Trend, Seasonal, AR / Auto-AR,
//!   Dynamic Regression), collapsed Zellner spike-and-slab regression with nuisance-term support,
//!   `suggest_burn`, goodness-of-fit summaries, and multi-step posterior predictive forecasting.
//! - **Bayesian Reliability & Rater Agreement** (`Bayesrel` / `jaspReliability`):
//!   conjugate Inverse-Wishart & missing-data data-augmentation covariance Gibbs sampler
//!   (Cronbach's `alpha`, Guttman's `lambda2`, odd-even split-half, average inter-item & item-rest
//!   correlations), single-factor Bayesian CFA Gibbs sampler for unidimensional `omega` + null model
//!   & Bayesian SEM fit indices (`B-LR`, `B-SRMR`, `B-RMSEA`, `B-CFI`, `B-TLI`, PPC), multidimensional
//!   second-order / bi-factor / correlated-factors CFA Gibbs samplers (`omega_t`, `omega_h`), and
//!   log-space Dirichlet Bayesian rater agreement (Cohen's unweighted/weighted and Fleiss' `kappa`).

pub mod bart;
pub mod bff;
pub mod bfpack;
pub mod bma;
pub mod bsts;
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
pub mod reliability;
#[cfg(feature = "mixed")]
pub mod robtt;
#[cfg(feature = "mixed")]
pub mod ssm;
pub mod ttest;

pub use bart::{
    bart_calibrate_lambda, bart_calibrate_tau, bart_tree_log_marginal, build_cutpoints,
    dart_theta_log_posterior, estimate_sigma_ols, fit_bart, fit_bart_with_progress, predict_bart,
    tree_split_prior, BartConfig, BartCutpoints, BartFit, BartPredictResult, BartProgressCallback,
    TreeMarginalOutput,
};
pub use bff::{
    bff_chi2_grid, bff_chi2_logbf10, bff_f_grid, bff_f_logbf10, bff_t_grid, bff_t_logbf10,
    bff_z_grid, bff_z_logbf10,
};
pub use bma::{
    compute_model_posteriors, inclusion_bfs, matched_inclusion_bfs,
    matched_inclusion_bfs_with_priors, select_bma_model_indices, weighted_empirical_kde,
    weighted_empirical_quantiles, InclusionBfResult, ModelPosteriorsResult, SelectedBmaModels,
};
pub use bsts::{
    build_spike_slab_prior, durbin_koopman_draw, durbin_koopman_mc_summary, fit_bsts,
    fit_bsts_with_progress, is_ar_stationary, kalman_filter, kalman_filter_and_smoother,
    log_upper_inc_gamma_ratio, predict_bsts, sample_spike_slab_step, sample_trunc_gamma,
    sample_trunc_normal, spike_slab_log_marginal, suggest_burn, summarize_bsts, Ar1PriorSpec,
    AutoArPriorSpec, BstsConfig, BstsFit, BstsPredictResult, BstsProgressCallback, BstsSummary,
    CompiledSpikeSlabPrior, ComponentDraws, KalmanFilterCache, KalmanFilterOutput, NormalPriorSpec,
    SdPriorSpec, SpikeSlabMarginalOutput, SpikeSlabPriorSpec, SsmMatrices, StateComponentSpec,
    TimeVarying,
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
pub use reliability::{
    avg_inter_item_cor_from_cov, brmsea_from_deviance, build_weight_matrix,
    compute_all_cov_coefficients, compute_all_cov_coefficients_flat, compute_bayesian_fit_indices,
    compute_bayesian_fit_indices_flat, compute_multidim_omega_and_cov_flat,
    compute_ppc_eigenvalues, cov_to_cor, cronbach_alpha_from_cov, deviance_from_cov,
    guttman_lambda2_from_cov, impl_cov_bifactor, impl_cov_correlated, impl_cov_second_order,
    impl_cov_unidimensional, odd_even_splits, omega_correlated, omega_unidimensional,
    omegas_bifactor, omegas_second_order, rater_agreement_exact_moments, sample_cov_prior,
    sample_inv_wishart, sample_item_rest_correlation, sample_multidim_prior,
    sample_omega_uni_prior, sample_rater_agreement, sample_reliability_cov,
    sample_reliability_multidim, sample_reliability_omega, sample_reliability_omega_null,
    scale_cov_matrix, splithalf_from_cov, srmr_from_cov, standardize_loadings, vehtari_rhat_ess,
    BayesianFitResult, ChainParamSummary, CovCoefficientsResult, CovPriorResult, CovSamplerConfig,
    CovSamplerResult, ItemRestResult, MultidimConfig, MultidimModelType, MultidimPriorResult,
    MultidimPriors, MultidimResult, OmegaNullResult, OmegaUniConfig, OmegaUniResult,
    PpcEigenvaluesResult, RaterAgreementConfig, RaterAgreementExactMoments, RaterAgreementResult,
    RaterChanceScheme, RaterWeightScheme, ReliabilityProgressCallback,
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
