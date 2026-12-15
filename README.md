# `jaspbayes-rs`

A high-performance, pure-Rust implementation of **JASP's core Bayesian statistics stack** — including **Bayesian Linear & Generalized Linear Mixed Models (`BLMM` / `BGLMM`)** powered by [`nuts-rs`](https://github.com/pymc-devs/nuts-rs) — with **PyO3 Python bindings** (`jaspbayes_rs`). Replaces `BayesFactor`, `BAS`, `abtest`, `bstats`, `rstanarm`, `rstan`, `stanova`, `loo`, and `emmeans` with zero R or Stan C++ runtime dependency (`3.2 MB` release `.so`).

## Coverage Across JASP Official Modules

| JASP Module | R Package(s) Replaced | `jaspbayes-rs` API |
|---|---|---|
| `jaspTTests` | `BayesFactor` (`ttest.tstat`) + rank Gibbs | `ttest_bf`, `ttest_bf_from_stat`, `informed_ttest_bf`, `wilcoxon_bf` |
| `jaspEquivalenceTTests` | `jaspEquivalenceTTests` (`.equivalence_bf_*`) | `equivalence_ttest_bf` |
| `jaspAnova` | `BayesFactor` (`anovaBF`, `lmBF`, `posterior`) | `anova_bf`, `lm_bf`, `sample_posterior`, `post_hoc_comparisons` |
| `jaspFrequencies` | `BayesFactor::contingencyTableBF`, `abtest`, Binomial/Multinomial | `binomial_bf`, `multinomial_bf`, `contingency_table_bf`, `ab_test_bf` |
| `jaspRegression` (Correlations) | `bstats` (Pearson, Kendall, Spearman) | `pearson_bf`, `pearson_bf_from_stat`, `kendall_bf`, `kendall_bf_from_stat`, `spearman_bf` |
| `jaspRegression` (Linear & Logistic BMA) | `BAS::bas.lm`, `BAS::bas.glm` | `bas_lm`, `bas_glm_logistic` |
| `jaspMixedModels` (`BLMM` & `BGLMM`) | `rstanarm`, `rstan`, `stanova`, `loo`, `emmeans` | `fit_blmm`, `fit_bglmm`, `.emmeans()`, `.emtrends()`, `.contrasts()` |

## Verified Accuracy & Head-to-Head Speed vs. R

Verified end-to-end across **640+ live differential, analytical-gradient, and real-data checks** directly against live R packages (`BayesFactor`, `BAS`, `abtest`, `rstanarm`, `loo`, `emmeans`) and JASP's golden test datasets (`scripts/verify_vs_r.py`, `scripts/hammer_vs_r.py`, `scripts/audit_rmanova.py`, `scripts/verify_tier1_vs_r.py`, `scripts/verify_mixed.py`, `scripts/bench_rstanarm.py`, `scripts/diff_vs_rstanarm.py`):
- **12–15 significant digits** pointwise equivalence against R `BayesFactor`'s C++ `jzs_log_marginal_posterior_logg` across 1-way/2-way/3-way RM-ANOVA, Mixed RM-ANOVA, Random Slopes, and RM-ANCOVA, with exact shift+scale invariance (`y -> 1000*y + 1e6`).
- **12–15 significant digits** exact agreement on Binomial, Multinomial, all 4 Gunel & Dickey Contingency Table sampling plans (`BayesFactor::contingencyTableBF`), Equivalence T-Tests, Pearson's `r`, Kendall's `tau`, and `BAS::bas.lm` (`JZS`, `g-prior`, `hyper-g`, `hyper-g-laplace`, `EB-local`, `BIC`, `AIC`).
- **More accurate than R** on `BAS::bas.lm("hyper-g-n")` (exact integral vs BAS Laplace), `BAS::bas.glm(CCH)` (exact integral vs BAS truncated hypergeometric series), and `abtest::ab_test` (deterministic exact nested quadrature vs 10k-draw Monte Carlo importance sampling).
- **Live `rstanarm` + `loo` + `emmeans` parity (80/80 passed)** for `BLMM`/`BGLMM`: exact analytic gradients (verified vs finite differences to `1e-6`) and full posterior agreement (fixed effects, SDs, `VarCorr` SDs & correlations, `aux` dispersion/shape, `WAIC`, `PSIS-LOO`, `emmeans`, contrasts, `emtrends`) across Gaussian, correlated/uncorrelated random slopes, all 9 `rstanarm` non-Gaussian families/links, and real JASP `LMM.csv` models — while running **3.5×–13.4× faster** than precompiled Stan C++ (`rstanarm`) with up to **24× higher ESS/sec**.

| Benchmark | R Reference | Rust `jaspbayes-rs` | Speedup | Accuracy / Notes |
|---|---:|---:|---:|---:|
| 1,000 JZS t-tests | 3,481 ms (`BayesFactor`) | 37.4 ms | **93×** | exact (14 digits) |
| 3-way ANOVA (19 models, 10k draws) | 1,292 ms (`BayesFactor`) | 86.6 ms | **15×** | 1.13% RQMC vs 8.05% R |
| 50-subj Mixed RM-ANOVA (5 models) | 1,636 ms (`BayesFactor`) | 44.3 ms | **37×** | 0.22% RQMC vs 2.12% R |
| 150-subj Mixed RM-ANOVA (5 models) | 15,610 ms (`BayesFactor`) | 102.1 ms | **153×** | 0.21% RQMC vs 2.53% R |
| 200-subj RM-ANOVA (`lmBF`, single model) | 10,203 ms (`BayesFactor`) | 55.2 ms | **185×** (330× 8T) | 0.04% RQMC vs 0.58% R |
| Posterior Gibbs (`A * B`, 10k draws) | 68.0 ms (`BayesFactor`) | 9.1 ms | **7.5×** | exact quantile parity |
| Bayesian A/B Test (`ab_test`) | 61.0 ms (`abtest`, 10k IS) | 3.8 ms | **16.1×** | exact deterministic (~13 digits) |
| Linear BMA (`p=14`, 16,384 models, JZS) | 1,970 ms (`BAS::bas.lm` C) | 273.5 ms | **7.2×** | 11+ digits vs `BAS` |
| Logistic BMA (`p=10`, 1,024 models, CCH) | 157.0 ms (`BAS::bas.glm` C) | 83.8 ms | **1.9×** | exact quadrature |
| `BLMM` hierarchical (`N=240`, 20 subj, 3×2k) | 4.92 s (`rstanarm` + `loo`) | **0.52 s** | **9.4×** | 16.8× ESS/s (`1,435` vs `85`) |
| `BLMM` corr slope (`N=600`, 30 subj, 3×2k) | 11.57 s (`rstanarm` + `loo`) | **1.59 s** | **7.3×** | 24.2× ESS/s (`587` vs `24`) |
| `LMM.csv` crossed `BLMM` (`N=1,200`, ~580p, 3×1.5k) | 44.17 s (`rstanarm` + `loo`) | **3.29 s** | **13.4×** | `div=0`, 565 items + corr slope |
| `LMM.csv` `Gamma(log)` `BGLMM` (`N=1,200`, 3×1.5k) | 15.41 s (`rstanarm` + `loo`) | **4.38 s** | **3.5×** | 2.5× ESS/s, `emmeans` diff `0.0005` |
| `LMM.csv` `Bernoulli(logit)` `BGLMM` (`N=1,200`, 3×1.5k) | 11.02 s (`rstanarm` + `loo`) | **1.95 s** | **5.7×** | 2.3× ESS/s, $\Delta$LOO `+0.1` |
| Full `LMM.csv` `BLMM` (`N=12,960`, 45 subj, 3×1k) | 153.82 s (`rstanarm` + `loo`) | **16.63 s** | **9.2×** | `div=0`, 12.9× ESS/s, $\Delta$LOO `+0.0` |

## Features

### 1. Bayesian T-Tests & Equivalence T-Tests
* **Default JZS & Informed t-tests** (one-sample, paired, independent): Cauchy, Student-$t$, and Normal priors, two-sided & one-sided, exact posterior CIs, robustness curves, and sequential analysis.
* **Bayesian Equivalence T-Tests (`equivalence_ttest_bf`)**: interval-null tests on `[lower, upper]` returning `prior_prob_in`, `post_prob_in`, `bf_in_all`, `bf_out_all`, and `bf_in_out` across all default/informed priors and alternatives.
* **Non-parametric Bayesian rank tests (`wilcoxon_bf`)**: parallel multi-chain Gibbs samplers for Mann–Whitney U and Wilcoxon signed-rank tests with Gelman–Rubin $\hat{R}$ and Savage–Dickey BFs.

### 2. Bayesian Linear Models, ANOVA, ANCOVA & RM-ANOVA
* **Exact Rouder et al. (2012) JZS models (`lm_bf`, `anova_bf`)**: shared precomputed maximal sufficient statistics, $O(p)$ 1-block eigendecomposition, exact $O(S \cdot k^3 + p_f^3)$ Schur-complement elimination for block-diagonal random effects (random intercepts & random slopes), parallel Laplace-RQMC Student-$t$ importance sampling, `BF_incl` (all & matched models in log-space), Westfall post-hoc comparisons, and parallel conjugate Gibbs posterior sampling (`sample_posterior`).

### 3. Bayesian Frequencies
* **Exact Binomial (`binomial_bf`)** & **Exact Multinomial (`multinomial_bf`)** tests with Beta/Dirichlet posterior summaries and credible intervals.
* **Exact Contingency Tables (`contingency_table_bf`)**: all 4 Gunel & Dickey (1974) sampling plans (`poisson`, `jointMulti`, `indepMultiRows`, `indepMultiCols`, `hypergeom`) + 2×2 Log Odds Ratio and Cramér's V posterior summaries.
* **Deterministic Exact Bayesian A/B Test (`ab_test_bf`)**: exact nested Newton + Gauss–Kronrod quadrature for $H_0, H_1, H_+, H_-$ and posterior log odds ratio $\psi$ summaries with zero Monte Carlo variance.

### 4. Bayesian Correlations
* **Exact Pearson's $r$ (`pearson_bf`, `pearson_bf_from_stat`)**: Ly et al. (2016) stretched-Beta prior ($\kappa$), positive-term Euler-transformed ${}_2F_1$ (no overflow for any $n$), two-sided & one-sided BFs, exact posterior CIs, robustness curves, and sequential analysis.
* **Exact Kendall's $\tau$ (`kendall_bf`, `kendall_bf_from_stat`)**: van Doorn et al. (2018) stretched-Beta prior, exact two-sided & one-sided BFs and posterior CIs.
* **Parallel Spearman's $\rho$ (`spearman_bf`)**: van Doorn et al. (2020) parallel multi-chain latent-normal Gibbs sampler with $\hat{R}$ and Savage–Dickey BF.

### 5. Bayesian Linear & Logistic Regression / BMA (`BAS`)
* **Bayesian Linear Regression (`bas_lm`)**: all 8 `BAS::bas.lm` priors (`jzs`, `g-prior`, `hyper-g`, `hyper-g-n`, `hyper-g-laplace`, `eb-local`, `bic`, `aic`), model priors (`uniform`, `beta-binomial`, `bernoulli`, `castillo`, `wilson`), `include_always` nuisance terms, parallel exact enumeration + parallel MC3 MCMC for high-dimensional spaces, `BF_incl`, and exact BMA coefficient summaries + equal-tailed mixture CIs.
* **Bayesian Logistic Regression (`bas_glm_logistic`)**: parallel damped IRLS + Schur-complement Wald quadratic forms across all 8 `BAS::bas.glm` priors (`cch`, `robust`, `intrinsic`, `beta-prime`, `g-prior`, `eb-local`, `bic`, `aic`) with singularity-free quadrature and full BMA summaries.

### 6. Bayesian Linear & Generalized Linear Mixed Models (`BLMM` / `BGLMM`)
Gated behind the default-on `mixed` Cargo feature in `jaspbayes-core` (`cargo build -p jaspbayes-core --no-default-features` excludes `nuts-rs` for minimal builds):
* **All 8 JASP families × valid links**: `Gaussian` (`identity`, `log`, `inverse`), `Bernoulli` & `Binomial` (`logit`, `probit`, `cauchit`, `cloglog`, `log`, `identity`), `Poisson` & `NegativeBinomial` (`log`, `identity`, `sqrt`), `Gamma` & `InverseGaussian` (`inverse`, `identity`, `log`), and `Beta` (`logit`, `probit`, `cloglog`, `cauchit`).
* **Exact `rstanarm` parameterization**: `stanova::contr.bayes` orthonormal sum-to-zero factor contrasts, predictor centering & `autoscale=TRUE` default priors, `decov(1, 1, 1, 1)` (LKJ Cholesky + Dirichlet simplex + Gamma scale, scaled by `aux` where applicable), correlated (`|`) and uncorrelated (`||`) random effects, crossed/nested grouping factors, and automatic JASP non-estimable slope pruning.
* **Battle-tested `nuts-rs` HMC/NUTS backend**: allocation-free analytic gradient evaluator (`CpuLogpFunc`), parallel Rayon multi-chain sampling, adaptive low-rank mass-matrix adaptation (`LowRankNutsSettings` for `3 <= dim <= 128`, diagonal `DiagNutsSettings` for high-dimensional crossed models).
* **Full JASP post-processing**: `stanova` tables (`deviation` & `marginal_means` modes), `VarCorr` (posterior-mean SD, variance, and correlation matrices), group-level `ranef` summaries, Vehtari et al. (2021) rank-normalized split-$\hat{R}$, bulk/tail ESS, BFMI, exact shortest-interval HPD, `WAIC` & **PSIS-LOO** (with Zhang–Stephens Generalized Pareto $\hat{k}$ diagnostics), and post-fit `emmeans`, `emtrends`, and arbitrary linear `contrasts` (on both link and response scales).

## Workspace Layout

```text
jaspbayes-rs/
├── Cargo.toml
├── crates/
│   ├── jaspbayes-core/       # Pure Rust engine (zero Python/R dependencies)
│   │   ├── src/
│   │   │   ├── ttest/        # JZS, informed, equivalence, Mann-Whitney & Wilcoxon
│   │   │   ├── lm/           # ANOVA, ANCOVA, RM-ANOVA, Schur, RQMC, Gibbs, post-hoc
│   │   │   ├── frequencies/  # Binomial, Multinomial, Contingency Tables, A/B Test
│   │   │   ├── correlation/  # Pearson r, Kendall tau, Spearman rho
│   │   │   ├── regression/   # BAS Linear & Logistic Regression / BMA
│   │   │   └── mixed/        # BLMM/BGLMM: families, decov, nuts-rs, diagnostics, WAIC/PSIS-LOO, stanova/emmeans
│   │   └── tests/            # Rust golden, Tier 1, & mixed-model test suites
│   └── jaspbayes-py/         # PyO3 / maturin Python bindings (`jaspbayes_rs`)
├── r-pkg/                    # R package (`jaspBayesCore`) via extendr, R-universe ready
├── examples/
│   └── demo.rs               # End-to-end Rust demo & timing benchmark
└── scripts/
    ├── verify_vs_r.py        # Differential check vs R BayesFactor
    ├── verify_tier1_vs_r.py  # 131-check Tier 1 differential verification & benchmarks vs R
    ├── verify_mixed.py       # 33-check BLMM/BGLMM verification & real JASP LMM.csv benchmarks
    ├── bench_rstanarm.py     # Head-to-head wall-clock & ESS/s benchmark vs live R rstanarm
    ├── diff_vs_rstanarm.py   # 80-check differential accuracy verification vs live R rstanarm + loo + emmeans
    ├── hammer_vs_r.py        # 10-suite stress test & benchmark vs R BayesFactor
    ├── audit_rmanova.py      # 6-pillar deep mathematical RM-ANOVA audit vs R & JASP
    └── bench_scaling.py      # Thread scaling benchmark (1, 2, 4, 8 threads)
```

## Quick Start (Rust & Python)

```bash
# Run all Rust unit, golden, Tier 1, and mixed-model tests
cargo test -p jaspbayes-core --release

# Build minimal core without mixed models / nuts-rs
cargo build -p jaspbayes-core --no-default-features --release

# Build Python bindings (maturin / uv)
cd crates/jaspbayes-py && uvx maturin develop --release
```

```python
import jaspbayes_rs as jb

# Equivalence t-test
eq = jb.equivalence_ttest_bf(t=0.25, n1=45, lower=-0.3, upper=0.3)

# Bayesian A/B test (deterministic exact)
ab = jb.ab_test_bf(y1=10, n1=50, y2=25, n2=50)

# Bayesian Contingency Table (all 4 Gunel & Dickey plans)
ct = jb.contingency_table_bf([10, 2, 3, 12], rows=2, cols=2, sampling="poisson")

# Bayesian Pearson & Kendall correlations
pr = jb.pearson_bf_from_stat(r=0.657, n=100, kappa=1.5)
kr = jb.kendall_bf_from_stat(tau=0.503, n=100, kappa=1.5)

# Bayesian Linear & Logistic Regression / BMA (BAS equivalents)
lm_bma = jb.bas_lm(y, [x1, x2, x3], names=["x1", "x2", "x3"], prior="jzs", rscale=0.354)
glm_bma = jb.bas_glm_logistic(y_bin, [x1, x2, x3], names=["x1", "x2", "x3"], prior="cch")

# Bayesian Linear & Generalized Linear Mixed Models (rstanarm + stanova + loo + emmeans)
fit = jb.fit_blmm(
    y=log_rt,
    fixed_factors={"stimulus": stim, "density": dens},
    random_factors={"id": ids, "item": items},
    fixed_terms=["stimulus", "density", "stimulus:density"],
    random_effects=[
        {"group_var": "id", "include_intercept": True, "slope_terms": ["stimulus"], "correlated": True},
        {"group_var": "item", "include_intercept": True, "slope_terms": [], "correlated": True},
    ],
    chains=3, iter=2000, warmup=1000, adapt_delta=0.90,
)
print(fit.stanova_deviations, fit.var_corr, fit.fit_stats["looic"], fit.diagnostics)
emm = fit.emmeans(["stimulus", "density"])
contrasts = emm.contrasts([("word - nonword", [1.0, -1.0, 0.0, 0.0])])
```
