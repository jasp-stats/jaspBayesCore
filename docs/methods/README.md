# `jaspBayesCore` — Methods & Formulas Manual

> **Living mathematical specification for the Rust Bayesian statistical engine (`jaspBayesCore`), directly linked to source code via 177 CI-verified `@method:` anchors and validated across 493 independent arbitrary-precision `mpmath` and R package checks.**

Inspired by the [Minitab Methods and Formulas](https://support.minitab.com/) and [Stan Functions Reference](https://mc-stan.org/docs/functions-reference/) documentation standards, every model family in `jaspBayesCore` is documented from statistical model and prior specification through marginal likelihood derivation, numerical integration / Laplace / QMC / MCMC algorithms, edge cases, and explicit differences relative to reference R packages.

---

## Two-Tier Documentation Architecture

To prevent duplication across analyses while giving both statisticians and module users an immediately inspectable reference, mathematical documentation is split into two layers:

| Tier | Location | Scope | Audience |
|---|---|---|---|
| **Tier 1: Engine Mathematical Reference** | `jaspBayesCore/docs/methods/` *(this directory, 11 chapters)* | Model families, likelihoods, priors, marginal likelihood derivations, numerical quadrature / Laplace / RQMC / NUTS / RJMCMC / Durbin–Koopman / Gibbs algorithms, `@method:<id>` code anchors, and arbitrary-precision `mpmath` + R oracle verification scripts. | Statistical reviewers, core contributors, external auditors. |
| **Tier 2: Workflow & Analysis Cards** | `jasp-bayes/docs/WORKFLOWS.md` & `jasp-<module>/docs/methods/<Analysis>.md` *(23 cards across 11 module repos)* | Shared JASP Bayesian workflows (BMA, Westfall multiplicity, sequential/robustness orchestration) and 1-page per-analysis Methods Cards mapping QML options, preprocessing, missing-value rules, caching boundaries, and footnotes onto Tier 1 equations. | JASP module authors, applied researchers, UI/QA reviewers. |

---

## Code-Anchor & Verification Guarantees

Every numbered derivation in this manual is backed by two automated CI invariants:

1. **Symbol-based `@method:<id>` anchors (zero line-number rot):**
   Each Rust kernel carries a stable comment anchor (e.g., `// @method: jzs-ttest-bf` immediately above `pub fn ttest_bf_from_stat`). Chapters cite `@method:jzs-ttest-bf`, and [`check_method_tags.py`](check_method_tags.py) verifies in CI that every referenced anchor resolves uniquely to a live Rust function in `crates/jaspbayes-core/src/`, that zero anchors are orphaned, and that every Tier 1 and Tier 2 document passes GitHub Flavored Markdown + MathJax safety linting.
2. **Independent arbitrary-precision verification (`mpmath` + reference R packages):**
   Each of the 11 chapters ships a standalone Python verifier in `docs/methods/verify/` that evaluates every numbered equation directly from its mathematical definition at 35–50 decimal digits using `mpmath` (20+ digits beyond IEEE-754 `f64`, sharing zero code with `jaspBayesCore`), compares against `jaspbayes_rs` (or the standalone Rust math probe for internal `math::*` primitives), and cross-checks against the corresponding R packages (`BayesFactor 0.9.12-4.8`, `BAS 2.1.0`, `coda 0.19.4.1`, `bsts 0.9.11`, `Boom 0.9.16`, `BoomSpikeSlab 1.2.7`, `Bayesrel 0.7.9`, `Rmath` / `stats`).

### Quick Verification Commands

```bash
# 1. Verify all 177 @method:<id> anchors and GitHub MathJax safety across all Tier 1 + Tier 2 docs
python3 docs/methods/check_method_tags.py

# 2. Run all 11 independent arbitrary-precision mpmath (+ optional R package) oracle suites
python3 docs/methods/verify/verify_01_ttests.py
python3 docs/methods/verify/verify_02_correlation.py
python3 docs/methods/verify/verify_03_anova_lm.py
python3 docs/methods/verify/verify_04_regression_bas.py
python3 docs/methods/verify/verify_05_frequencies.py
python3 docs/methods/verify/verify_06_mixed_models.py
python3 docs/methods/verify/verify_07_bma_posteriors.py
python3 docs/methods/verify/verify_08_numerical_methods.py
python3 docs/methods/verify/verify_09_ssm_acceptance.py
python3 docs/methods/verify/verify_10_bsts.py
python3 docs/methods/verify/verify_11_reliability.py
# Add --no-r to any verifier to skip R cross-checks when Rscript is absent

# 3. Render local HTML + KaTeX preview (with clickable @method: badges)
python3 docs/methods/render_preview.py
```

---

## Tier 1 — Engine Chapters & Review Status

| Chapter | Model Family | Reference R Packages / Modules | Anchors | Code + `mpmath` Verified | Expert Review Sign-Off |
|---|---|---|---:|---|---|
| [01 — Bayesian T-Tests](01-ttests.md) | Default JZS, Informed (Normal / Student $t$ / Cauchy), Equivalence, Rank-Based Mann–Whitney & Wilcoxon Signed-Rank, Exact `log_dnct`, Sequential & Robustness | `BayesFactor 0.9.12-4.8`, `jaspTTests` | 15 | Verified ([`verify_01_ttests.py`](verify/verify_01_ttests.py), 19/19) | Pending statistical review |
| [02 — Bayesian Correlation](02-correlation.md) | Stretched Beta Pearson $r$ (Ly et al. 2016 ${}_2F_1$, Fisher $z$ quadrature), Kendall $\tau_b$ (van Doorn et al. 2018 $T^{\ast}$, Gudermannian substitution), Spearman $\rho_s$ (van Doorn et al. 2020 latent-normal Gibbs & Rao–Blackwellized Savage–Dickey), Sequential & Robustness | `BayesFactor 0.9.12-4.8`, `bstats`, `jaspRegression` | 14 | Verified ([`verify_02_correlation.py`](verify/verify_02_correlation.py), 31/31) | Pending statistical review |
| [03 — Bayesian ANOVA, ANCOVA & RM-ANOVA](03-anova-lm.md) | Normalized Helmert Contrasts, Merged Zellner Whitening, $O(1)$ Streaming & Pattern-Collapsed Schur Complement, 1D Quad / Laplace / 8-Rep RQMC Student $t_5$, BMA $\mathrm{BF}_M$ & Matched $\mathrm{BF}_{\mathrm{incl}}$, Westfall Post-Hoc, Collapsed Posterior & Cochran $R^2$ | `BayesFactor 0.9.12-4.8`, `jaspAnova` | 22 | Verified ([`verify_03_anova_lm.py`](verify/verify_03_anova_lm.py), 20/20) | Pending statistical review |
| [04 — Bayesian Linear & Logistic Regression (BAS)](04-regression-bas.md) | 5 `BasModelPrior`s & Connected-Component Hereditary DP, 8 Linear Priors (`JZS`, `g`, `EB-local`, `BIC`, `AIC`, `hyper-g`, `hyper-g-laplace`, exact `hyper-g/n`), 8 Logistic Priors (Damped IRLS + tCCH Logit Quadrature), Reversible $\mathrm{MC}^3$, BMA & Deterministic `rtsafe` Mixture CrIs | `BAS 2.1.0`, `jaspRegression` | 16 | Verified ([`verify_04_regression_bas.py`](verify/verify_04_regression_bas.py), 49/49) | Pending statistical review |
| [05 — Bayesian Frequencies](05-frequencies.md) | Exact Log-Space Binomial & Sequential, Dirichlet-Multinomial, Contingency Tables (4 Gunel–Dickey Plans, Deterministic Logit-Space One-Sided $2 \times 2$, Yates Cramér's $V$), Informed Multinomial & Binomial (`multibridge` + Meng–Wong Bridge), Log-Linear Poisson RJMCMC (`conting::bcct` + SBH/UIP), Deterministic Nested-Quadrature A/B Test | `BayesFactor 0.9.12-4.8`, `abtest`, `multibridge`, `conting`, `jaspFrequencies` | 18 | Verified ([`verify_05_frequencies.py`](verify/verify_05_frequencies.py), 50/50) | Pending statistical review |
| [06 — Bayesian Mixed Models (BLMM & BGLMM)](06-mixed-models.md) | 8 Exponential Families & 8 Links, Autoscaled `rstanarm` Priors & `decov` Reverse-Mode VJPs (Simplex + LKJ Cholesky), Parallel Blocked Householder TSQR ($O(N) \to O(K^2)$), `nuts-rs` Low-Rank NUTS, Streaming Chunked WAIC & Zhang–Stephens PSIS-LOO ($\le 32$ MiB Cache), Vehtari Folded Split $\hat{R}$ / ESS, `VarCorr`, `stanova`, `emmeans` / `emtrends` | `rstanarm`, `brms`, `Stan`, `loo`, `posterior`, `stanova`, `emmeans`, `jaspMixedModels` | 18 | Verified ([`verify_06_mixed_models.py`](verify/verify_06_mixed_models.py), 30/30) | Pending statistical review |
| [07 — BMA & Posterior Summaries](07-bma-posteriors.md) | Shift-Invariant Log-Space Model Posteriors & Leave-One-Out $\mathrm{BF}_M$, All-Models & Matched-Models $\mathrm{BF}_{\mathrm{incl}}$, Cumulative-Mass Selection with Effect Rescue, Type 7 & Multi-Component Weighted Quantiles, Kish-ESS Boundary-Reflected KDE, Chen–Shao Shortest-Interval HPD | `BAS 2.1.0`, `coda 0.19.4.1`, `stats`, `jaspAnova`, `jaspRegression` | 10 | Verified ([`verify_07_bma_posteriors.py`](verify/verify_07_bma_posteriors.py), 37/37) | Pending statistical review |
| [08 — Numerical Methods & Special Functions](08-numerical-methods.md) | Adaptive G7-K15 Quadrature (`quad_finite`, `quad_semi_inf`, `quad_log_inf`, `quad_log_semi_inf`, `quad_log_finite`, `fast_quantiles_from_log_density`), Cranley–Patterson Shifted Halton RQMC (512+ Primes), `stirling_corr`, Mächler `log1mexp`, `log_complement_norm_prob`, `log_dt_scaled`, `log_dnct`, `log_ndtr`, `log_norm_ppf`, `log_pbeta_pair`, `inv_log_beta_cdf`, Robert (1995) `sample_trunc_norm_exact` | `QUADPACK`, `R stats::integrate`, `Rmath`, `BayesFactor 0.9.12-4.8`, `statrs` | 16 (+1 cross-ref) | Verified ([`verify_08_numerical_methods.py`](verify/verify_08_numerical_methods.py), 68/68) | Pending statistical review |
| [09 — Bayesian State-Space Acceptance Sampling](09-ssm-acceptance.md) | Logit State-Space Jump Model, Exact Normal-Mixture Quantile Transport (`libm::erfc` + 16-Term Mills Tail) & Implicit Derivatives, $O(T(1 + K))$ Reverse-Mode Suffix-Sum Gradients, Parallel `nuts-rs` Sampling, Predictive `y_pred` & Posterior Jump Responsibilities | `jaspAcceptanceSampling`, `rstan`, `Stan`, `stats` | 5 | Verified ([`verify_09_ssm_acceptance.py`](verify/verify_09_ssm_acceptance.py), 51/51) | Pending statistical review |
| [10 — Bayesian Structural Time Series (BSTS)](10-bsts.md) | Joseph-Stabilized Univariate Kalman Filter & Exact RTS Smoother (with Missing `NA`), Zero-Refactor Durbin–Koopman (2002) Simulation Smoother, All 6 State Components (Local Level, LLT, Semi-Local Linear Trend, Seasonal, AR / Auto-AR, Dynamic Regression), Collapsed Zellner Spike-and-Slab Regression, `SuggestBurn`, Goodness-of-Fit & Multi-Step Forecasting | `bsts 0.9.11`, `Boom 0.9.16`, `BoomSpikeSlab 1.2.7`, `jaspTimeSeries`, `jaspBsts` | 22 | Verified ([`verify_10_bsts.py`](verify/verify_10_bsts.py), 55/55) | Pending statistical review |
| [11 — Bayesian Reliability & Rater Agreement](11-reliability.md) | Conjugate Inverse-Wishart & Missing-Data Covariance Gibbs (`alpha`, `lambda2`, Split-Half, Average Inter-Item & Item-Rest), Single-Factor CFA Gibbs (`omega`, Null Model, `B-LR`/`B-SRMR`/`B-RMSEA`/`B-CFI`/`B-TLI`, Cochran–Wishart PPC), Multidimensional CFA Gibbs (`secondOrder`, `biFactor`, `correlated` `omega_t`/`omega_h`), Log-Space Dirichlet Rater Agreement (Cohen / Weighted / Fleiss $\kappa$) | `Bayesrel 0.7.9`/`0.8.0`, `LaplacesDemon`, `jaspReliability`, `jaspReliabilityNg` | 21 | Verified ([`verify_11_reliability.py`](verify/verify_11_reliability.py), 83/83) | Pending statistical review |

*Total: **11/11 chapters verified**, **177/177 `@method:` anchors**, **493/493 independent `mpmath` + R oracle checks passing**.*

---

## Tier 2 — Shared Workflows & Module Analysis Cards

Cross-module Bayesian orchestration is documented in `jasp-bayes/docs/WORKFLOWS.md`, and every NEO Python Bayesian analysis has a dedicated 1-page Methods Card in its module repository:

| Package / Module Repository | Tier 2 Documentation Files | Linked Tier 1 Chapters |
|---|---|---|
| `RensDofferhoff/jasp-bayes` | `docs/WORKFLOWS.md` | Chapters 01–07 |
| `RensDofferhoff/jasp-ttests` | `docs/methods/TTestBayesianIndependentSamples.md`, `TTestBayesianOneSample.md`, `TTestBayesianPairedSamples.md` | Chapter 01 |
| `RensDofferhoff/jasp-anova` | `docs/methods/AnovaBayesian.md` *(ANOVA + ANCOVA)*, `AnovaRepeatedMeasuresBayesian.md` | Chapters 03, 07 |
| `RensDofferhoff/jasp-regression` | `docs/methods/CorrelationBayesian.md`, `RegressionLinearBayesian.md`, `RegressionLogisticBayesian.md` | Chapters 02, 04, 07 |
| `RensDofferhoff/jasp-frequencies` | `docs/methods/BinomialTestBayesian.md`, `MultinomialTestBayesian.md`, `ContingencyTablesBayesian.md`, `ABTestBayesian.md`, `InformedFrequenciesBayesian.md`, `RegressionLogLinearBayesian.md` | Chapters 05, 07 |
| `RensDofferhoff/jasp-mixed-models` | `docs/methods/MixedModelsBayesian.md` *(BLMM + BGLMM)* | Chapters 06, 07 |
| `RensDofferhoff/jasp-learn-bayes` | `docs/methods/LearnBayes.md` *(all 7 `LS*` pedagogical analyses)* | Chapter 05 |
| `RensDofferhoff/jasp-acceptance-sampling` | `docs/methods/BayesianSSMforAS.md` | Chapter 09 |
| `RensDofferhoff/jasp-time-series` | `docs/methods/BayesianStateSpace.md` | Chapter 10 |
| `RensDofferhoff/jasp-bsts` | `docs/methods/BayesianStateSpace.md` | Chapter 10 |
| `RensDofferhoff/jasp-reliability` | `docs/methods/ReliabilityUnidimensionalBayesian.md`, `ReliabilityMultidimensionalBayesian.md`, `RaterAgreementBayesian.md` | Chapter 11 |
| `RensDofferhoff/jasp-prophet` | `docs/methods/Prophet.md` | Self-contained (`prophet.stan` MAP + NUTS) |

---

## Expert Review Protocol

To audit a chapter:

1. **Equations vs. literature:** Verify the model specification, prior parameterization, and marginal likelihood integrals against the cited primary papers.
2. **Equations vs. Rust code:** Follow the `@method:<id>` links (or run `python3 docs/methods/check_method_tags.py` to print exact file/line/function mappings) and confirm the Rust implementation matches the documented change of variables, domain boundaries, and log-space algebra.
3. **Independent numerical proof:** Run `python3 docs/methods/verify/verify_<chapter>.py` and inspect the reported absolute/relative errors against the arbitrary-precision `mpmath` oracle and reference R packages.
4. **Known divergences:** Review the chapter's *Known Differences* table and verify whether each documented difference (e.g., deterministic quadrature vs. Monte Carlo, exact `hyper-g/n` quadrature vs. Laplace, deep-tail log-space fixes vs. linear-space underflow) is statistically desirable.
5. **Sign-off:** Record reviewer initials, date, and verified commit hash in the chapter header's review block.
