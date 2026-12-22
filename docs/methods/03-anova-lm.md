# Chapter 03 — Bayesian ANOVA, ANCOVA & Repeated-Measures Linear Models

| Field | Value |
|---|---|
| **Engine Module** | `crates/jaspbayes-core/src/design/{mod,contrasts,model_space,sufficient}.rs`, `lm/{mod,integrand,integrate,anova,gibbs}.rs` |
| **Reference R Packages** | `BayesFactor 0.9.12-4.8` (`lmBF`, `anovaBF`, `nWayAOV`), `jaspAnova` |
| **Verification Script** | [`verify/verify_03_anova_lm.py`](verify/verify_03_anova_lm.py) (35-digit `mpmath` + exact composite Gauss–Legendre + `BayesFactor 0.9.12-4.8`) |
| **Anchor Validator** | [`check_method_tags.py`](check_method_tags.py) (`22/22` `@method:` anchors in `design/` & `lm/`) |
| **Tier 2 Analysis Cards** | `jasp-anova/docs/methods/AnovaBayesian.md`, `AnovaRepeatedMeasuresBayesian.md` |
| **Statistical Review** | *Drafted & machine-verified — awaiting expert sign-off (EJ / FB / DvR)* |

---

## 0. Contrasts, Merged Zellner Whitening & Streaming Sufficient Statistics

### 0.1 Orthonormal Sum-to-Zero Contrasts & Interactions — Eq. `(0.1)`

**Code anchors:** `@method:design-orthonormal-contrasts` (`design/contrasts.rs :: orthonormal_sum_to_zero`), `@method:design-term-block` (`design/contrasts.rs :: build_term_block`).

Following Rouder, Morey, Speckman, & Province (2012), every fixed factor with $a \ge 2$ levels is encoded onto the $(a-1)$ dimensional sum-to-zero subspace via an orthonormal contrast matrix $Q_a \in \mathbb{R}^{a \times (a-1)}$ satisfying $Q_a^\top Q_a = I_{a-1}$ and $\mathbf{1}_a^\top Q_a = \mathbf{0}_{a-1}^\top$. Rather than numerical eigendecomposition of $I_a - \frac{1}{a}\mathbf{1}_a\mathbf{1}_a^\top$, `jaspBayesCore` constructs deterministic closed-form **normalized Helmert contrasts** in $O(a^2)$: for column $c \in \lbrace 0,\dots,a-2\rbrace$ with $k = c + 1$,

```math
(Q_a)_{r,c} = \begin{cases}
\dfrac{1}{\sqrt{k(k+1)}} & 0 \le r \le c, \\[8pt]
-\dfrac{k}{\sqrt{k(k+1)}} & r = c + 1, \\[4pt]
0 & r > c + 1.
\end{cases}
\tag{0.1}
```

Because the isotropic $g$ prior $\beta_j \mid g_j, \sigma^2 \sim \mathcal{N}(0, g_j\sigma^2 I_{p_j})$ is strictly invariant under orthogonal transformations of the contrast basis, normalized Helmert contrasts produce the **exact same marginal likelihood and full-level posterior** as Rouder et al.'s eigen-contrasts while eliminating platform-dependent eigenvector sign flips. For $a = 2$, $Q_2 = (1/\sqrt{2}, -1/\sqrt{2})^\top$, so `rscale_fixed = 0.5` yields the exact two-sample JZS $t$ test with $r = \sqrt{2}/2$ (verified to `2.22e-16`).

- **Random factors** ($a$ groups, `FactorKind::Random` or zero-allocation `Column::RandomIndex`): unreduced $a$ column indicator matrix $I_a$.
- **Continuous covariates**: sample-mean centered $x_i - \bar{x}$ (zero-variance covariates are rejected).
- **Interactions**: row-wise Kronecker (**Khatri–Rao**) product $M_1 \odot M_2$ for the design matrix and standard Kronecker product $U_1 \otimes U_2$ for un-reduction back to full cell effects. When a pure random interaction involves one random grouping variable (e.g., `subject:rm_factor`), the random variable is placed first so columns are contiguous per subject (`cols_per_group` $= \prod (a_j - 1)$).
- **Term classification precedence** (matching `BayesFactor:::termTypes`): `Continuous` (any continuous component, including `factor:covariate`) $>$ `Random` ($\ge 1$ random component, no continuous) $>$ `Fixed`.
- **Factor-level preservation**: `DataTable::add_factor_with_levels` and `WideRmData::factor_levels` preserve caller-specified category order (Polars `pl.Enum` / Arrow `Dictionary`) without alphabetical re-sorting; per-effect `rscale_effects` keys are order-insensitive on interaction components (`"w1:subj"` $\equiv$ `"subj:w1"`).

---

### 0.2 Merged Continuous Zellner Whitening — Eq. `(0.2)`

**Code anchors:** `@method:design-slice-submodel` (`design/sufficient.rs :: slice_submodel`), `@method:design-cont-whitening` (`design/sufficient.rs :: compute_cont_whitening`).

Matching `BayesFactor::nWayAOV`, every fixed or random term receives its own $g$ prior block, whereas **all continuous terms** in a submodel (main covariates and `factor:covariate` interactions, total width $p_c$) are merged into a **single Zellner block** sharing $g_c$ with scale $r_c$ (default `rscale_cont = sqrt(2)/4 ≈ 0.3536`, or JASP QML default `0.354`). Letting $\tilde{X}_c = (I_N - \frac{1}{N}\mathbf{1}\mathbf{1}^\top)X_c$ and $P_c = \frac{1}{N}\tilde{X}_c^\top\tilde{X}_c \in \mathbb{R}^{p_c \times p_c}$, the Zellner prior $\beta_c \mid g_c, \sigma^2 \sim \mathcal{N}(0, g_c\sigma^2 P_c^{-1})$ is mapped to isotropic coordinates $\gamma_c = T_c^{-1}\beta_c \sim \mathcal{N}(0, g_c\sigma^2 I_{p_c})$ via whitening $Z_c = \tilde{X}_c T_c$:

```math
T_c = \begin{cases}
R_c^{-1} & \text{if } P_c = R_c^\top R_c \text{ is SPD (Cholesky fast path)}, \\[6pt]
V \mathrm{diag}\!\bigl(\lambda_i^{-1/2}\mathbf{1}[\lambda_i > 10^{-12}\lambda_{\max}]\bigr) V^\top & \text{if } P_c \text{ is rank-deficient (symmetric Moore–Penrose fallback)}.
\end{cases}
\tag{0.2}
```

Posterior draws are mapped back to original covariate units via $\beta_c = T_c \gamma_c$.

---

### 0.3 $O(1)$ Memory Pattern-Collapsed Streaming Sufficient Statistics — Eq. `(0.3)`

**Code anchors:** `@method:design-streaming-table` (`design/sufficient.rs :: try_build_from_table`), `@method:design-streaming-wide` (`design/sufficient.rs :: build_from_wide`).

To enforce exact shift and scale invariance ($y \mapsto a y + b$, $a > 0$) and avoid materializing $N \times S$ random-effect matrices, `StreamingMaximalDesign` computes the response mean $\bar{y}$ and sum of squares $S_{yy} = \sum_i (y_i - \bar{y})^2$ in a parallel two-pass chunked scan and normalizes to unit-norm centered residuals:

```math
\hat{y}_i = \frac{y_i - \bar{y}}{\sqrt{S_{yy}}},
\qquad
\|\hat{y}\|^2 = 1,
\qquad
\mathbf{1}_N^\top \hat{y} = 0.
\tag{0.3}
```

For models with zero or one random grouping factor (covering all between-subjects ANOVA/ANCOVA and all single-subject-factor RM-ANOVA/RM-ANCOVA, with or without random slopes and unbalanced/missing cells):
- **Wide RM zero-copy path (`build_from_wide`):** Reads raw cell slices directly with **zero melting** and folds all $S$ subjects into a single **`PatternCluster::Collapsed`** ($M = 1$ pattern) in $< 1\text{ MB}$ working RAM even for $S = 10^7$ subjects.
- **Long streaming path (`try_build_from_table`):** Groups subjects by quantized upper triangle of their within-subject random Gram matrix $X_{R,s}^\top X_{R,s}$ (`round(val * 1e9)`), storing unique incomplete patterns as `Single` and collapsing all identical-pattern subjects ($n_c \ge 2$) into symmetrized $k(k+1)/2$ upper-triangle tensors (`sym_rr`, `sym_ur`, `sym_uu`). Only crossed multi-random-factor designs ($\ge 2$ distinct random variables) fall back to dense `MaximalDesign`.

---

## 1. Multi-g Marginal Likelihood & Block-Schur Reduction

### 1.1 Hierarchical Model & Unconstrained $u = \ln g$ Prior — Eq. `(1.1)`

**Code anchor:** `@method:lm-log-target` (`lm/integrand.rs :: log_target`).

For a candidate model with $m$ variance-component blocks of widths $p_1,\dots,p_m$ ($p = \sum_{j=1}^m p_j$, prior scales $r_1,\dots,r_m > 0$):

```math
y = \mu\mathbf{1}_N + X\beta + \varepsilon,
\quad
\varepsilon \sim \mathcal{N}(0, \sigma^2 I_N),
\quad
p(\mu, \sigma^2) \propto \frac{1}{\sigma^2},
\quad
\beta_j \mid g_j, \sigma^2 \stackrel{\text{ind}}{\sim} \mathcal{N}(0, g_j\sigma^2 I_{p_j}),
```

with independent scaled inverse $\chi^2(1, r_j^2)$ priors on each $g_j > 0$. Transforming to unconstrained coordinates $u_j = \ln g_j \in [-700, 700]$ (Jacobian $+u_j$) yields:

```math
\ln p(u_j \mid r_j) = \ln r_j - \frac{1}{2}\ln(2\pi) - \frac{1}{2}u_j - \frac{r_j^2}{2}\, e^{-u_j}.
\tag{1.1}
```

### 1.2 Conditional Log-Bayes Factor $\ln h(g)$ — Eq. `(1.2)`

**Code anchors:** `@method:lm-eval-eigen-1d` (`lm/integrand.rs :: eval_eigen_1d`), `@method:lm-eval-dense` (`lm/integrand.rs :: eval_dense`).

Integrating out $(\mu, \beta, \sigma^2)$ yields the exact Rouder et al. (2012, Eq. 9 & Eq. 19) conditional log-Bayes factor relative to the intercept-only null $M_0: y = \mu\mathbf{1}_N + \varepsilon$, where $D_g = \mathrm{blkdiag}(g_1 I_{p_1}, \dots, g_m I_{p_m})$ and $A(g) = \tilde{X}^\top\tilde{X} + D_g^{-1}$:

```math
\ln h(g) = -\frac{1}{2}\Bigl(\ln|D_g| + \ln|A(g)|\Bigr) - \frac{N - 1}{2}\ln\!\bigl(1 - R^2(g)\bigr),
\qquad
R^2(g) = \frac{\tilde{y}^\top\tilde{X}\,A(g)^{-1}\tilde{X}^\top\tilde{y}}{S_{yy}},
\tag{1.2}
```

and $\mathrm{BF}_{10} = \int_{\mathbb{R}^m} \exp\bigl(\ln h(e^u) + \sum_{j=1}^m \ln p(u_j \mid r_j)\bigr) du$. To prevent catastrophic $1 - R^2(g)$ subtraction when fits approach $R^2 \approx 1$:
- **1D eigendecomposition (`eval_eigen_1d`, $m = 1$, no Schur):** Diagonalizes $\tilde{X}^\top\tilde{X} = V\mathrm{diag}(\lambda_i)V^\top$ once ($\lambda_i > 10^{-12}\lambda_{\max}$, $w_i = z_i^2/\lambda_i$, $\mathrm{RSS}_{\mathrm{OLS}} = \max(0, S_{yy} - \sum w_i)$) and evaluates $\ln|D_g| + \ln|A(g)| = \sum \ln(1 + g\lambda_i)$ and $1 - R^2(g) = S_{yy}^{-1}\bigl(\mathrm{RSS}_{\mathrm{OLS}} + \sum w_i / (1 + g\lambda_i)\bigr)$ in $O(p)$ time with overflow guards at $\ln(g\lambda_i) \in \lbrace -37, +37\rbrace$.
- **Dense Cholesky (`eval_dense`, $m \ge 2$, no Schur):** Precomputes $(\hat{\beta}_{\mathrm{OLS}}, \mathrm{RSS}_{\mathrm{OLS}})$ via eigendecomposition and evaluates the strictly positive-sum identity $1 - R^2(g) = S_{yy}^{-1}\bigl(\mathrm{RSS}_{\mathrm{OLS}} + \Delta\beta^\top(\tilde{X}^\top\tilde{X})\Delta\beta + \hat{\beta}_g^\top D_g^{-1}\hat{\beta}_g\bigr)$ with $\Delta\beta = \hat{\beta}_{\mathrm{OLS}} - \hat{\beta}_g$.

### 1.3 Cancellation-Free Block-Diagonal Schur Complement — Eq. `(1.3)`

**Code anchors:** `@method:lm-eval-schur` (`lm/integrand.rs :: eval_schur`), `@method:lm-schur-psd-delta` (`lm/integrand.rs :: compute_dense_delta`).

When all random terms share one grouping variable ($S$ groups, $k$ random columns per group), let $K = [X_F, Z_C, \mathbf{1}_N] \in \mathbb{R}^{N \times (p_f + 1)}$, $\tilde{D}_F^{-1} = \mathrm{diag}(D_F^{-1}, 0)$, and $B_s = X_{R,s}^\top X_{R,s} + D_R^{-1} \in \mathbb{R}^{k \times k}$. Eliminating the block-diagonal $B_R = \mathrm{blkdiag}(B_1,\dots,B_S)$ reduces the $(Sk + p_f + 1)$ dimensional system exactly to a $(p_f + 1) \times (p_f + 1)$ Schur complement $S_K$:

```math
\ln|A(g)| = \sum_{s=1}^S \ln|B_s| + \ln|S_K| - \ln N,
\qquad
S_K = K^\top K + \tilde{D}_F^{-1} - \sum_{s=1}^S U_s^\top B_s^{-1} U_s.
```

Direct subtraction of $U_s^\top B_s^{-1} U_s$ loses precision as $u_R \to +\infty$ ($B_s \to X_{R,s}^\top X_{R,s}$). `SchurPsdCache` therefore pre-subtracts the exact $u_R = +\infty$ limit $M_s = (X_{R,s}^\top X_{R,s})^{-1}$ for every SPD cluster (spectrally zeroing exact kernel directions at tolerance `1e-13`) and adds back the **manifestly PSD difference**:

```math
\Delta_s(u)
= M_s - \bigl(M_s^{-1} + D_R^{-1}\bigr)^{-1}
= M_s D \bigl(C^2 + D M_s D\bigr)^{-1} D M_s,
\qquad
c_i = \sigma(u_i)^{1/2},
\quad
d_i = \sigma(-u_i)^{1/2},
\tag{1.3}
```

which stays strictly SPD and cancellation-free across the entire domain $u_i \in [-700, 700]$ (verified to `1.5e-13` relative error even at $u_R = +50$, i.e. $g_R \approx 5\times 10^{21}$). Contracting each `PatternCluster::Collapsed` over its $k(k+1)/2$ symmetrized tensors reduces per-evaluation complexity from $O((Sk + p_f)^3)$ to **$O\bigl(M(k^3 + k^2 p_f^2) + p_f^3\bigr)$** — **$O(1)$ in $S$** for balanced RM-ANOVA ($M = 1$).

---

## 2. Marginal Likelihood Integration Dispatch

**Code anchors:** `@method:lm-integrate-submodel` (`lm/integrate.rs :: integrate_submodel`), `@method:lm-laplace-mode` (`lm/integrate.rs :: find_mode_and_covariance`), `@method:lm-bf` (`lm/anova.rs :: lm_bf`), `@method:lm-anova-bf` (`lm/anova.rs :: anova_bf`), `@method:lm-anova-bf-wide` (`lm/anova.rs :: anova_bf_wide`).

`integrate_submodel` dispatches strictly by $m$ (number of $g$ blocks):

- **$m = 0$ (intercept-only null):** Returns exact `log_bf10 = 0.0`, `rel_error = 0.0`.
- **$m = 1$ (1D deterministic quadrature) — Eq. `(2.1)`:** Scans 20 fixed anchor points in $[-40, 140]$ plus $u_{\mathrm{prior}} = 2\ln r$ and $u_{\mathrm{prior}} \pm 2$, refines every local peak by golden-section search (45 iters, tol `1e-10`), splits at the midpoint if two modes lie within `35` log-units (`quad_log_semi_inf_{lower,upper}`), and integrates in log-space via 45-point Euler–Maclaurin with embedded 23-point certificate / adaptive Gauss–Kronrod G7-K15 (`eps_rel = 1e-10`, `max_subdivisions = 200`):

```math
\ln\mathrm{BF}_{10} = \ln \int_{-\infty}^{\infty} \exp\bigl(\ln h(e^u) + \ln p(u \mid r)\bigr)\, du.
\tag{2.1}
```

- **$m \ge 2$ Mode Finding & Laplace Approximation — Eq. `(2.2)`:** Multi-start seeds (`u_prior`, `0`, `±4`, `+10`) + two-pass coordinate-wise 1D scan over `[-20, -10, -4, -1, 0, 1, 4, 10, 20, 35]` (to escape bimodal valleys at small $r$), followed by damped Newton with central-difference Hessian (max 50 iters, $\lVert \nabla f \rVert < 10^{-6}$, step norm cap $5.0$, Armijo backtracking on $[-150, 150]^m$). Clamping eigenvalues of $-H(\hat{u})$ to $[10^{-2}, 10^{12}]$ gives $\Sigma = (-H)_{\mathrm{SPD}}^{-1} = L L^\top$ and:

```math
\ln\widehat{\mathrm{BF}}_{10}^{\mathrm{Laplace}} = f(\hat{u}) + \frac{m}{2}\ln(2\pi) + \frac{1}{2}\ln|\Sigma|
\qquad (\text{returned when } \texttt{method = "laplace"},\ \texttt{rel\_error = NaN}).
\tag{2.2}
```

- **$m \ge 2$ Parallel RQMC Multivariate Student $t_5$ Importance Sampling (`method = "auto"`) — Eq. `(2.3)`:** Draws $R = 8$ independent parallel **Cranley–Patterson shifted Halton** replicates (`per_rep = max(max(iterations, 800) / 8, 100)`, default `10,000` total = `1,250`/rep) from the inflated heavy-tailed proposal $q(u) = t_5(\hat{u}, 1.15^2 \Sigma)$:

```math
\hat{\ell}_r = \mathrm{logsumexp}_{i=1}^{N_{\mathrm{rep}}}\bigl(f(u_{r,i}) - \ln q(u_{r,i})\bigr) - \ln N_{\mathrm{rep}},
\qquad
\ln\widehat{\mathrm{BF}}_{10} = M + \ln\left(\frac{1}{R}\sum_{r=1}^R e^{\hat{\ell}_r - M}\right),
\qquad
\text{rel\_error} = \frac{\mathrm{SE}(e^{\hat{\ell}_r - M})}{\overline{e^{\hat{\ell}_r - M}}},
\tag{2.3}
```

where $M = \max_r \hat{\ell}_r$. Because shifted Halton sequences achieve quasi-Monte Carlo convergence $O((\ln N)^m / N)$ rather than $O(N^{-1/2})$, 40,000 RQMC draws typically attain **10×–380× smaller error** than 50,000 crude Monte Carlo draws in `BayesFactor 0.9.12-4.8`.

---

## 3. Model Space, Inclusion Bayes Factors & Westfall Post-Hoc

### 3.1 Hereditary Enumeration & Model Priors — Eq. `(3.1)`

**Code anchors:** `@method:design-enumerate-models` (`design/model_space.rs :: enumerate_models`), `@method:lm-anova-bf` (`lm/anova.rs :: anova_bf`).

`enumerate_models` forces all `nuisance_flags` terms into every model (including the null model at index 0, even for nuisance interactions such as `A:subject`) and prunes candidate subsets up to $2^{20}$ models so that whenever `enforce_marginality = true`, any non-nuisance interaction $t$ is admitted only if all strict lower-order non-nuisance marginals $t' \subsetneq t$ are present. For $p$ tested terms and a candidate model $M_m$ containing $k_m$ tested terms:

```math
P(M_m) \propto \begin{cases}
1 & \text{Uniform}, \\
\mathrm{B}(k_m + \alpha,\, p - k_m + \beta) & \text{Beta-Binomial}(\alpha, \beta), \\
p_B^{k_m}(1 - p_B)^{p - k_m} & \text{Bernoulli}(p_B),
\end{cases}
\tag{3.1}
```

normalized directly over the enumerated valid model space (additional JASP priors — Wilson, Castillo, and per-term Custom — are applied in `jasp_bayes::compute_model_prior_weights`; see [`WORKFLOWS.md`](../../../../python/packages/jasp-bayes/docs/WORKFLOWS.md)). Relative to model 0 (null/nuisance), $\ln\mathrm{BF}_{m,0} = \ln\mathrm{BF}_{m,\mathrm{int}} - \ln\mathrm{BF}_{0,\mathrm{int}}$ with propagated error $e_m^{\mathrm{rel}} = \sqrt{e_m^2 + e_0^2}$ ($e_0^{\mathrm{rel}} = 0$).

### 3.2 Log-Space `BF_M` and All / Matched `BF_incl` — Eq. `(3.2)`

**Code anchor:** `@method:lm-effects-matched` (`lm/anova.rs :: compute_effects_matched_models`).

Posterior model probabilities $P(M_m \mid y)$ and model-odds $\mathrm{BF}_{M_m}$ are computed strictly in log-space using `logsumexp` and cancellation-free leave-one-out complements (`log_complement_norm_prob`). For each non-nuisance effect $t$:
- **All models:** partitions all candidate models into $I_t = \lbrace m : t \in M_m\rbrace$ vs. $E_t = \lbrace m : t \notin M_m\rbrace$.
- **Matched models (Sebastiaan Mathôt's rule):** restricts to models containing **no** strict higher-order non-nuisance interaction $h \supsetneq t$ and containing **all** strict lower-order non-nuisance marginals $l \subsetneq t$, then partitions into $I_t^{\mathrm{match}}$ vs. $E_t^{\mathrm{match}}$:

```math
\ln\mathrm{BF}_{\mathrm{incl}}(t)
= \Bigl(\mathrm{logsumexp}_{m \in I_t}\ln P(M_m \mid y) - \mathrm{logsumexp}_{m \in E_t}\ln P(M_m \mid y)\Bigr)
- \Bigl(\mathrm{logsumexp}_{m \in I_t}\ln P(M_m) - \mathrm{logsumexp}_{m \in E_t}\ln P(M_m)\Bigr).
\tag{3.2}
```

### 3.3 Post-Hoc Multiplicity Correction — Eq. `(3.3)`

**Code anchor:** `@method:lm-post-hoc` (`lm/anova.rs :: post_hoc_comparisons`).

For a factor with $K$ levels, evaluates two-sided JZS `independent_ttest_bf` (or `paired_ttest_bf`) across all $\binom{K}{2}$ level pairs in parallel (default Cauchy $r = \sqrt{2}/2$), applying Westfall, Johnson, & Utts (1997) multiplicity control when `null_control = true`:

```math
P(H_0) = 0.5^{2/K},
\qquad
\mathrm{Prior\ Odds} = \frac{1 - P(H_0)}{P(H_0)},
\qquad
\mathrm{Posterior\ Odds} = \exp\bigl(\ln(\mathrm{Prior\ Odds}) + \ln\mathrm{BF}_{10, U}\bigr).
\tag{3.3}
```

---

## 4. Exact Posterior Sampling & $O(1)$ Cochran Gelman $R^2$

### 4.1 Dense Conjugate-Conditional Gibbs Sampler — Eq. `(4.1)`

**Code anchor:** `@method:lm-gibbs-posterior` (`lm/gibbs.rs :: sample_posterior`).

Used when random-effect individual level estimates are requested or crossed random factors are present (`per_chain = max(iterations / n_chains, 50)`, burn-in `max(per_chain / 10, 20)`, parallel chains via Rayon). Each iteration cycles through the exact conjugate full conditionals:

```math
\begin{aligned}
\beta \mid \sigma^2, g, y &\sim \mathcal{N}\!\bigl(A(g)^{-1}\tilde{X}^\top\tilde{y},\; \sigma^2 A(g)^{-1}\bigr), &
\mu \mid \beta, \sigma^2, y &\sim \mathcal{N}\!\bigl(\bar{y} - \bar{x}^\top\beta,\; \sigma^2 / N\bigr), \\
\sigma^2 \mid \mu, \beta, g, y &\sim \mathrm{Inv\text{-}Gamma}\!\left(\frac{N+p}{2},\; \frac{\mathrm{RSS} + \sum_i \|\beta_i\|^2/g_i}{2}\right), &
g_i \mid \beta_i, \sigma^2 &\sim \mathrm{Inv\text{-}Gamma}\!\left(\frac{p_i+1}{2},\; \frac{\|\beta_i\|^2/\sigma^2 + r_i^2}{2}\right),
\end{aligned}
\tag{4.1}
```

sampling inverse-Gamma safely as `rate / Gamma(shape, 1.0)` clamped to $[10^{-300}, 10^{300}]$ so tiny-scale responses ($\mathrm{SD} \sim 10^{-8}$) never collapse. Draws are un-whitened ($\beta_c = T_c \gamma_c$) and projected to full factor levels via $U_{\mathrm{term}}\beta_{\mathrm{term}}$.

### 4.2 Exact $O(1)$ in $N$ Collapsed Posterior Sampler — Eq. `(4.2)`

**Code anchor:** `@method:lm-collapsed-posterior` (`lm/gibbs.rs :: sample_posterior_streaming`).

For pure fixed/continuous models and all streaming/wide RM-ANOVA models, `jaspBayesCore` marginalizes $(\mu, \beta, b_{\mathrm{subj}}, \sigma^2)$ analytically and runs a **Hybrid Metropolis–Hastings** chain strictly in the low-dimensional $u = \ln g \in \mathbb{R}^m$ space (burn-in `max(per_chain / 4, 100)`), alternating a Laplace-centered Student $t_5$ independence move ($1.15 L_{\mathrm{cov}}$) and a symmetric Gaussian random walk ($\frac{2.38}{\sqrt{m}} L_{\mathrm{cov}}$). Given each accepted $u$, exact conditional draws are taken directly from the reduced Schur system $(S_K, d_K)$:

```math
\sigma^2 \mid g, y \sim \mathrm{Inv\text{-}Gamma}\!\left(\frac{N - 1}{2},\; \frac{S_{yy}(1 - R^2(g))}{2}\right),
\qquad
\theta_K = \begin{bmatrix}\beta_F \\ \gamma_C \\ \mu - \bar{y}\end{bmatrix} \Big|\, \sigma^2, g, y
\sim \mathcal{N}\!\bigl(\sqrt{S_{yy}}\, S_K^{-1} d_K,\; \sigma^2 S_K^{-1}\bigr).
\tag{4.2}
```

### 4.3 Exact $O(1)$ Gelman Bayesian $R^2$ via Cochran's Theorem — Eq. `(4.3)`

**Code anchor:** `@method:lm-cochran-r2` (`lm/gibbs.rs :: draw_cochran_3`).

In RM-ANOVA, the full fitted vector $f = K\theta_K + X_R b$ includes all $S$ subject random intercepts and slopes, where $b_s \mid \theta_K, \sigma^2, g, y \stackrel{\text{ind}}{\sim} \mathcal{N}(\hat{b}_s, \sigma^2 B_s^{-1})$. Rather than drawing $S \cdot k$ subject random effects, `draw_schur_conditional` simultaneously diagonalizes $(B_0^{-1}, X_{R,0}^\top X_{R,0})$ for each `Collapsed` cluster ($n_c$ subjects): $T^\top T$ yields $B_0^{-1}$ and $T^\top (X_{R,0}^\top X_{R,0}) T = \mathrm{diag}(\lambda_1,\dots,\lambda_k)$. For each eigenmode $j$, the random contribution to $(f^\top f, f^\top \mathbf{1}_N, f^\top \tilde{y})$ depends solely on the 3-vector $\Phi^{(j)\top} z$ and $\lVert z \rVert^2$ for $z \sim \mathcal{N}(0, I_{n_c})$, whose $3 \times 3$ Gram matrix $P^{(j)} = \Phi^{(j)\top}\Phi^{(j)}$ is contracted directly from `(sym_rr, sym_ur, sym_uu)`. By **Cochran's orthogonal-projection theorem**, `draw_cochran_3` draws $r \le \min(3, n_c)$ normals in the range of $P^{(j)}$ plus an independent residual $w_{\mathrm{rem}} \sim \chi^2_{n_c - r}$, yielding the exact Gelman Bayesian $R^2$:

```math
R^2 = \frac{\mathrm{Var}(f)}{\mathrm{Var}(f) + \mathrm{Var}(\tilde{y} - f)}
\tag{4.3}
```

in **$O(1)$ time and memory** for any number of subjects $S$ (verified on $S = 1{,}000{,}000$ subjects in Rust tests and against dense Gibbs below).

---

## 5. Master Traceability Table

| Eq. | Mathematical Quantity | `@method:` Anchor | Rust Function | Verification Test | Max Observed Error vs. Oracle |
|---|---|---|---|---|---|
| `(0.1)` | Orthonormal Helmert contrasts $Q_a$ | `@method:design-orthonormal-contrasts` | `design::contrasts::orthonormal_sum_to_zero` | `verify_03_anova_lm.py`, `identity_two_group_anova_equals_ttest` | `1.50e-36` (ortho), `2.22e-16` (2-grp) |
| `(0.1)` | Term block & Khatri–Rao interaction | `@method:design-term-block` | `design::contrasts::build_term_block` | `verify_03_anova_lm.py` (3×2 factorial) | `4.88e-15` |
| `(0.2)` | Submodel slicing & merged continuous block | `@method:design-slice-submodel` | `design::sufficient::slice_submodel` | `correlated_regression_merged_zellner_and_gibbs_unwhitening` | `2.66e-15` |
| `(0.2)` | Cholesky / Moore–Penrose Zellner whitening | `@method:design-cont-whitening` | `design::sufficient::compute_cont_whitening` | `verify_03_anova_lm.py` (ANCOVA) | `2.66e-15` |
| `(0.3)` | Long-table streaming sufficient stats | `@method:design-streaming-table` | `design::sufficient::try_build_from_table` | `streaming_table_and_wide_match_dense_to_machine_precision` | `< 1e-10` |
| `(0.3)` | Wide zero-copy RM streaming & invariance | `@method:design-streaming-wide` | `design::sufficient::build_from_wide` | `verify_03_anova_lm.py`, `streaming_wide_1m_subjects_fast_and_finite` | `5.35e-12` (`1000y + 1e6`) |
| `(1.1)` | Full log-integrand $\ln h(e^u) + \sum\ln p(u_j)$ | `@method:lm-log-target` | `lm::integrand::log_target` | `verify_03_anova_lm.py` (all 4 paths) | `7.11e-15` |
| `(1.2)` | 1D $O(p)$ eigendecomposition evaluator | `@method:lm-eval-eigen-1d` | `lm::integrand::eval_eigen_1d` | `verify_03_anova_lm.py` | `7.11e-15` |
| `(1.2)` | Dense Cholesky positive-sum evaluator | `@method:lm-eval-dense` | `lm::integrand::eval_dense` | `verify_03_anova_lm.py`, `audit_lm_design_and_anova` | `4.88e-15` |
| `(1.3)` | Pattern-collapsed block Schur evaluator | `@method:lm-eval-schur` | `lm::integrand::eval_schur` | `verify_03_anova_lm.py`, `schur_matches_dense_to_machine_precision` | `8.88e-15` (mod), `1.5e-13` rel (`u=+50`) |
| `(1.3)` | Cancellation-free PSD Schur $\Delta_s(u)$ | `@method:lm-schur-psd-delta` | `lm::integrand::compute_dense_delta` | `verify_03_anova_lm.py` (`u_R = +50`) | `3.94e-11` on `-260.34` |
| `(2.1)`–`(2.3)` | 1D quad / Laplace / 8-rep RQMC integrator | `@method:lm-integrate-submodel` | `lm::integrate::integrate_submodel` | `verify_03_anova_lm.py` (5 integrated models) | `4.44e-15` (1D), `2.45e-4` (2D/3D RQMC) |
| `(2.2)` | Multi-start damped Newton mode & Hessian | `@method:lm-laplace-mode` | `lm::integrate::find_mode_and_covariance` | `audit_lm_design_and_anova` (bimodal `r=0.01`) | Global mode recovered |
| `(2.3)` | Single linear model BF (`lmBF`) | `@method:lm-bf` | `lm::anova::lm_bf` | `verify_03_anova_lm.py` | `6.73e-5` (3×2), `5.89e-5` (ANCOVA) |
| `(3.1)` | Hereditary model-space enumeration | `@method:design-enumerate-models` | `design::model_space::enumerate_models` | `audit_lm_design_and_anova` (C10 nuisance) | Exact |
| `(3.1)` | Full Bayesian ANOVA / ANCOVA orchestration | `@method:lm-anova-bf` | `lm::anova::anova_bf` | `verify_03_anova_lm.py`, `factorial_anova_and_gibbs_recovery` | `5.55e-16` (`BetaBinomial`) |
| `(2.3)` | Zero-copy wide Bayesian RM-ANOVA | `@method:lm-anova-bf-wide` | `lm::anova::anova_bf_wide` | `verify_03_anova_lm.py` | `1.66e-4` (vs exact 2D GL) |
| `(3.2)` | Matched-models inclusion BF (Mathôt) | `@method:lm-effects-matched` | `lm::anova::compute_effects_matched_models` | `verify_03_anova_lm.py`, `log_space_bf_incl_no_cancellation` | `7.11e-15` |
| `(3.3)` | Westfall post-hoc multiplicity odds | `@method:lm-post-hoc` | `lm::anova::post_hoc_comparisons` | `verify_03_anova_lm.py` ($K = 3$) | `0.00e+00` |
| `(4.1)` | Dense conjugate-conditional Gibbs sampler | `@method:lm-gibbs-posterior` | `lm::gibbs::sample_posterior` | `verify_03_anova_lm.py`, `factorial_anova_and_gibbs_recovery` | Reference MCMC baseline |
| `(4.2)` | Exact $O(1)$ collapsed Hybrid-MH sampler | `@method:lm-collapsed-posterior` | `lm::gibbs::sample_posterior_streaming` | `verify_03_anova_lm.py`, `collapsed_posterior_matches_dense_*` | `9.50e-4` vs dense Gibbs |
| `(4.3)` | Exact $O(1)$ Cochran Gelman $R^2$ | `@method:lm-cochran-r2` | `lm::gibbs::draw_cochran_3` | `verify_03_anova_lm.py`, `collapsed_posterior_wide_1m_subjects_*` | `1.77e-3` vs dense Gibbs |

---

## 6. Verified Numerical Checkpoints

Reproduced directly by running `python3 docs/methods/verify/verify_03_anova_lm.py` (35-digit `mpmath` for all 1D integrals, pointwise matrix evaluations, and combinatorial/prior identities; exact composite Gauss–Legendre quadrature for 2D/3D integrals; cross-checked against `BayesFactor 0.9.12-4.8` at 50,000 iterations):

| Eq. | Benchmark Case | Oracle (`mpmath` / Exact GL) | `jaspBayesCore` | Abs. Error | `BayesFactor 0.9.12-4.8` |
|---|---|---:|---:|---:|---:|
| `(0.1)` | Helmert $Q_5$ orthonormality & sum-to-0 | `0.00000000` | `0.00000000` | `1.50e-36` | — |
| `(0.1)` | 2-group ANOVA ($r=0.5$) == JZS $t$ test ($r=\sqrt{2}/2$) | `0.66021879` | `0.66021879` | `2.22e-16` | — |
| `(1.2)` | Pointwise $\ln\text{target}$ 1-way (`eigen-1d`, $u=0.5$) | `3.02969830` | `3.02969830` | `7.11e-15` | — |
| `(1.2)` | Pointwise $\ln\text{target}$ 3×2 (`dense`, $u=(0.3,-0.7,-1.2)$) | `-2.18600586` | `-2.18600586` | `4.88e-15` | — |
| `(0.2)` | Pointwise ANCOVA merged Zellner ($u=(0.4,-0.5)$) | `-4.27324468` | `-4.27324468` | `2.66e-15` | — |
| `(1.3)` | Pointwise RM Schur $u=(0.2, 0.8)$ | `6.68167381` | `6.68167381` | `8.88e-15` | — |
| `(1.3)` | Pointwise RM Schur extreme $u=(0.2, +50)$ ($g_R \approx 5\times 10^{21}$) | `-260.33749995` | `-260.33749995` | `3.94e-11` *(1.5e-13 rel)* | — |
| `(2.1)` | 1-way ANOVA $\ln\mathrm{BF}_{10}$ (1D quad) | `4.35469594` | `4.35469594` | `4.44e-15` | `4.3546959` |
| `(2.1)` | RM-ANOVA null `y ~ S` (1D Schur quad) | `-1.88950408` | `-1.88950408` | `1.33e-15` | `-1.8895041` |
| `(2.3)` | RM-ANOVA `A + S` (2D RQMC, 40k draws) | `6.32065482` | `6.32040973` | `2.45e-04` | `6.3229433` *(err `2.29e-3`)* |
| `(2.3)` | RM-ANOVA wide `A` vs. null `S` | `8.21015890` | `8.21032452` | `1.66e-04` | `8.2124474` *(err `2.29e-3`)* |
| `(0.3)` | Shift/scale invariance ($y \mapsto 1000y + 10^6$) | `8.21032452` | `8.21032452` | `5.35e-12` | — |
| `(2.3)` | 3×2 factorial `A + B + A:B` (3D RQMC, 40k draws) | `1.73398076` | `1.73404806` | `6.73e-05` | `1.7083716` *(err `2.56e-2`)* |
| `(2.3)` | ANCOVA `A + x1 + x2` merged Zellner (2D RQMC, 40k) | `0.53467366` | `0.53461473` | `5.89e-05` | `0.5297266` *(err `4.95e-3`)* |
| `(3.1)` | `BetaBinomial(1, 1)` $P(\text{Null})$ on 2-way hereditary space | `0.33333333` | `0.33333333` | `5.55e-16` | — |
| `(3.1)` | `BetaBinomial(1, 1)` $P(A)$ on 2-way hereditary space | `0.11111111` | `0.11111111` | `4.86e-16` | — |
| `(3.2)` | Matched $\mathrm{BF}_{\mathrm{incl}}(A)$ exact odds ratio | `13.81375848` | `13.81375848` | `7.11e-15` | — |
| `(3.3)` | Westfall prior odds ($K = 3$ levels) | `0.58740105` | `0.58740105` | `0.00e+00` | — |
| `(4.2)` | Collapsed wide vs. dense Gibbs mean(`A-T3`) | `0.60834524` | `0.60739510` | `9.50e-04` | — |
| `(4.3)` | Cochran $O(1)$ vs. dense Gibbs Gelman $R^2$ | `0.60330976` | `0.60154141` | `1.77e-03` | — |

---

## 7. Known Differences vs. `BayesFactor 0.9.12-4.8` & `jaspAnova`

1. **8-replicate shifted-Halton RQMC vs. crude Monte Carlo:** On multi-dimensional integrals ($m \ge 2$), `BayesFactor 0.9.12-4.8` uses crude Monte Carlo importance sampling whose error decays as $O(N^{-1/2})$ (e.g., `2.56e-2` error on 3×2 factorial even at 50,000 draws). `jaspBayesCore` uses 8-replicate Cranley–Patterson shifted Halton RQMC with Student $t_5$ proposals, achieving `6.73e-5` error at 40,000 draws (**380× more accurate** on the 3×2 benchmark).
2. **Exact $O(1)$ in $S$ streaming wide RM-ANOVA & Schur collapse:** `BayesFactor::anovaBF` melts repeated-measures data into long format and forms dense $O((Sk)^3)$ matrices. `jaspBayesCore` (`build_from_wide` + `eval_schur` + `SchurPsdCache`) collapses balanced subjects into a single pattern cluster ($M = 1$), running in $O(1)$ memory and $O(1)$ per-evaluation time in $S$ without approximation.
3. **Exact $O(1)$ collapsed posterior sampling & Cochran Gelman $R^2$:** Rather than dense Gibbs over $S$ subject parameters, `sample_posterior_streaming` integrates out all subject intercepts and slopes analytically and recovers exact Gelman $R^2$ via Cochran's orthogonal-projection theorem (`draw_cochran_3`).
4. **Deterministic normalized Helmert contrasts:** Replaces numerical eigendecomposition of $I_a - \frac{1}{a}\mathbf{1}_a\mathbf{1}_a^\top$ with closed-form Eq. `(0.1)` (mathematically identical under isotropic $g$ priors, zero BLAS sign ambiguity).
5. **Cancellation-free extreme-fit & log-space BMA:** Positive-sum $1 - R^2(g)$ evaluation (Eq. `(1.2)`), PSD Schur $\Delta_s(u)$ (Eq. `(1.3)`), `1e-300` Gamma variance clamping (avoiding $10^{-12}$ collapse on tiny-scale data), and log-space `BF_M` / `BF_incl` eliminate numerical blow-ups present in linear-scale R arithmetic.

---

## 8. References

- Gelman, A., Goodrich, B., Gabry, J., & Vehtari, A. (2019). R-squared for Bayesian regression models. *The American Statistician*, 73(3), 307–309.
- Liang, F., Paulo, R., Molina, G., Clyde, M. A., & Berger, J. O. (2008). Mixtures of $g$ priors for Bayesian variable selection. *Journal of the American Statistical Association*, 103(481), 410–423.
- Morey, R. D., & Rouder, J. N. (2024). *BayesFactor: Computation of Bayes Factors for Common Designs* (R package version 0.9.12-4.8).
- Rouder, J. N., Morey, R. D., Speckman, P. L., & Province, J. M. (2012). Default Bayes factors for ANOVA designs. *Journal of Mathematical Psychology*, 56(5), 356–374.
- van den Bergh, D., van Doorn, J., Marsman, M., Draws, T., van Kesteren, E.-J., Derks, K., Dablander, F., Gronau, Q. F., Kucharský, Š., Gupta, A. R. K. N., Sarafoglou, A., Voelkel, J. G., Stefan, A., Ly, A., Hinne, M., Matzke, D., & Wagenmakers, E.-J. (2020). A tutorial on conducting and interpreting a Bayesian ANOVA in JASP. *L'Année Psychologique*, 120(1), 73–96.
- Westfall, P. H., Johnson, W. O., & Utts, J. M. (1997). A Bayesian perspective on the Bonferroni adjustment. *Biometrika*, 84(2), 419–427.
