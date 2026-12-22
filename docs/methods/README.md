# `jaspBayesCore` — Methods & Formulas Manual

> **Living mathematical specification for the Rust Bayesian statistical engine (`jaspBayesCore`), directly linked to source code and verified to high precision against independent analytical oracles.**

Inspired by the [Minitab Methods and Formulas](https://support.minitab.com/) and [Stan Functions Reference](https://mc-stan.org/docs/functions-reference/) documentation standards, every model family in `jaspBayesCore` is documented from statistical model and prior specification through marginal likelihood derivation, numerical integration / sampling algorithm, edge cases, and explicit differences relative to reference R packages.

---

## Two-Tier Documentation Architecture

To prevent duplication across analyses while giving both statisticians and module users an immediately inspectable reference, mathematical documentation is split into two layers:

| Tier | Location | Scope | Audience |
|---|---|---|---|
| **Tier 1: Engine Mathematical Reference** | `jaspBayesCore/docs/methods/` *(this directory)* | Model families, likelihoods, priors, marginal likelihood derivations, numerical quadrature / Laplace / MCMC algorithms, `@method:<id>` code anchors, and arbitrary-precision `mpmath` verification scripts. | Statistical reviewers, core contributors, external auditors. |
| **Tier 2: Workflow & Analysis Cards** | `jasp-bayes/docs/WORKFLOWS.md` & `jasp-<module>/docs/methods/<Analysis>.md` | Shared JASP Bayesian workflows (BMA, Westfall multiplicity, sequential/robustness orchestration) and 1-page per-analysis Methods Cards mapping QML options, preprocessing, missing-value rules, and footnotes onto Tier 1 equations. | JASP module authors, applied researchers, UI/QA reviewers. |

---

## Code-Anchor & Verification Guarantees

Every numbered derivation in this manual is backed by two automated CI invariants:

1. **Symbol-based `@method:<id>` anchors (zero line-number rot):**
   Each Rust kernel carries a stable comment anchor (e.g., `// @method: jzs-ttest-bf` immediately above `pub fn ttest_bf_from_stat`). Chapters cite `@method:jzs-ttest-bf`, and [`check_method_tags.py`](check_method_tags.py) verifies in CI that every referenced anchor resolves uniquely to a live Rust function in `crates/jaspbayes-core/src/`.
2. **Independent arbitrary-precision verification (`mpmath` + R reference packages):**
   Each chapter ships a standalone Python verifier in `docs/methods/verify/` that evaluates every numbered equation directly from its mathematical definition at 35+ decimal digits using `mpmath` (20+ digits beyond IEEE-754 `f64`, sharing zero code with `jaspBayesCore`), compares against `jaspbayes_rs`, and optionally cross-checks against the corresponding R package (e.g., `BayesFactor 0.9.12-4.8`, `BAS 2.1.0`, `abtest`).

### Quick Verification Commands

```bash
# 1. Verify all @method:<id> anchors resolve uniquely to Rust source
python3 docs/methods/check_method_tags.py

# 2. Run independent arbitrary-precision mpmath (+ optional R BayesFactor) oracle checks
python3 docs/methods/verify/verify_01_ttests.py
python3 docs/methods/verify/verify_03_anova_lm.py
python3 docs/methods/verify/verify_01_ttests.py --no-r   # skip R comparison if Rscript is absent

# 3. Render local HTML + KaTeX preview (with clickable @method: badges)
python3 docs/methods/render_preview.py
```

---

## Chapter Roadmap & Review Status

| Chapter | Model Family | Reference R Packages / Modules | Code + `mpmath` Verified | Expert Review Sign-Off |
|---|---|---|---|---|
| [01 — Bayesian T-Tests](01-ttests.md) | Default JZS, Informed (Normal / Student-$t$ / Cauchy), Equivalence, Rank-Based Mann–Whitney & Wilcoxon Signed-Rank, Exact `log_dnct`, Sequential & Robustness | `BayesFactor 0.9.12-4.8`, `jaspTTests` | Verified (`verify_01_ttests.py`, 19/19) | Pending statistical review |
| `02-correlation.md` | Bayesian Pearson ($r$, stretched Beta), Kendall's $\tau_b$ (latent normal), Partial Correlation | `BayesFactor`, `bstats`, `jaspRegression` | Planned | — |
| [03 — Bayesian ANOVA, ANCOVA & RM-ANOVA](03-anova-lm.md) | Normalized Helmert Contrasts, Merged Zellner Whitening, $O(1)$ Streaming & Pattern-Collapsed Schur Complement, 1D Quad / Laplace / 8-Rep RQMC Student-$t_5$, BMA `BF_M` & Matched `BF_incl`, Westfall Post-Hoc, Collapsed Posterior & Cochran $R^2$ | `BayesFactor 0.9.12-4.8`, `jaspAnova` | Verified (`verify_03_anova_lm.py`, 20/20) | Pending statistical review |
| `04-frequencies.md` | Binomial, Multinomial, Contingency Tables (Gunel & Dickey 1974), Log-Linear Poisson, A/B Test (Kass & Vaidyanathan / Gronau et al. 2021) | `BayesFactor 0.9.12-4.8`, `abtest`, `jaspFrequencies` | Planned | — |
| `05-mixed-models.md` | Bayesian Linear Mixed Models (Laplace / adaptive Gauss–Hermite, MCMC posterior sampling) | `rstanarm`, `brms`, `jaspMixedModels` | Planned | — |
| `06-bma-posteriors.md` | Log-Space Model Posteriors, All-Models & Matched-Models Inclusion BFs, Cumulative-Mass Selection, Weighted Quantiles, Kish-ESS KDE, Chen–Shao HPD | `BAS 2.1.0`, `jaspAnova`, `jaspRegression` | Planned | — |
| `07-numerical-methods.md` | Adaptive Gauss–Kronrod G7-K15, 45-pt Euler–Maclaurin Log-Space Quadrature, Multi-Mode Splitting, Special Functions, Cholesky / QR Linear Algebra | `Rmath`, `gsl`, `LAPACK` | Planned | — |

---

## Expert Review Protocol

To audit a chapter:

1. **Equations vs. literature:** Verify the model specification, prior parameterization, and marginal likelihood integrals against the cited primary papers.
2. **Equations vs. Rust code:** Follow the `@method:<id>` links (or run `python3 docs/methods/check_method_tags.py` to print exact file/line/function mappings) and confirm the Rust implementation matches the documented change of variables, domain boundaries, and log-space algebra.
3. **Independent numerical proof:** Run `python3 docs/methods/verify/verify_<chapter>.py` and inspect the reported absolute errors against the arbitrary-precision `mpmath` oracle and reference R packages.
4. **Known divergences:** Review the chapter's *Known Differences* table and verify whether each documented difference (e.g., deterministic quadrature vs. Monte Carlo, bug fixes in legacy R code) is statistically desirable.
5. **Sign-off:** Record reviewer initials, date, and verified commit hash in the chapter header's review block.
