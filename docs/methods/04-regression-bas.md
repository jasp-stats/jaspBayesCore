# Chapter 04 — Bayesian Linear & Logistic Regression with BMA (BAS)

| Field | Value |
|---|---|
| **Engine Module** | `crates/jaspbayes-core/src/regression/{mod,linear,logistic}.rs` |
| **Reference R Packages** | `BAS 2.1.0` (`bas.lm`, `bas.glm`), `jaspRegression` |
| **Verification Script** | [`verify/verify_04_regression_bas.py`](verify/verify_04_regression_bas.py) (35-digit `mpmath` + batched `BAS 2.1.0` across all 16 coefficient priors and 5 model priors) |
| **Anchor Validator** | [`check_method_tags.py`](check_method_tags.py) (`16/16` `@method:` anchors in `regression/`) |
| **Tier 2 Analysis Cards** | `jasp-regression/docs/methods/RegressionLinearBayesian.md`, `RegressionLogisticBayesian.md` |
| **Statistical Review** | *Drafted & machine-verified — awaiting expert sign-off (EJ / FB / DvR)* |

---

## 0. Model Space, Selection Units, Heredity & Model Priors

### 0.1 Grouped Selection Units, Nuisance Closure & Strong Marginal Heredity — Eq. `(0.1)`

**Code anchor:** `@method:reg-term-space` (`regression/mod.rs :: TermSpace::new`).

Given $p$ predictor columns indexed by $0, \dots, p - 1$, `TermSpace` partitions the columns into mutually exclusive **selection units** $U_1, \dots, U_q$: each caller-supplied group in `groups` (such as dummy-coded columns of a categorical factor) forms a single atomic unit entering or exiting the model together, while every ungrouped column forms a singleton unit $\lbrace j \rbrace$. Optional strong marginal heredity constraints are encoded as directed parent lists $\mathrm{pa}(j) \subseteq \lbrace 0, \dots, p - 1 \rbrace \setminus \lbrace j \rbrace$ (`parents`).

Nuisance columns in `include_always` are closed transitively under both group co-membership and parent pointers to form the always-included fixed mask $F \subseteq \lbrace 0, \dots, p - 1 \rbrace$, ensuring the baseline null model is always valid and hereditary. The remaining $p_f$ units not contained in $F$ constitute the free selection units, and any candidate model mask $M \supseteq F$ is admitted into the valid model space $\mathcal{M}$ if and only if every included unit is whole and strong marginal heredity holds:

```math
\mathcal{M}
= \Bigl\{ M \subseteq \{0, \dots, p-1\} \;\Big|\;
F \subseteq M,\;
\forall u \in \mathcal{U}_{\mathrm{free}}:\; (u \subseteq M \lor u \cap M = \emptyset),\;
\forall j \in M:\; \mathrm{pa}(j) \subseteq M \Bigr\},
\qquad
k_f(M) = \bigl|\{ u \in \mathcal{U}_{\mathrm{free}} : u \subseteq M \}\bigr|.
\tag{0.1}
```

Model priors depend solely on the free-unit inclusion count $k_f = k_f(M) \in \lbrace 0, \dots, p_f \rbrace$ out of $p_f$ total free units (forced nuisance predictors are excluded from both $k_f$ and $p_f$).

---

### 0.2 Model-Space Priors (`BasModelPrior`) — Eq. `(0.2)`

**Code anchor:** `@method:reg-model-prior` (`regression/mod.rs :: BasModelPrior::log_prior`).

All five `BAS 2.1.0` / `jaspRegression` model priors are evaluated strictly in log-space as unnormalized log-weights $\ln \tilde{P}(M \mid k_f, p_f)$ (returning $0$ identically when $p_f = 0$):

```math
\ln \tilde{P}(M \mid k_f, p_f) = \begin{cases}
0 & \text{Uniform}, \\[6pt]
\ln\Gamma(\alpha + k_f) + \ln\Gamma(\beta + p_f - k_f) & \text{Beta-Binomial}(\alpha, \beta) \quad (\alpha, \beta > 0;\ \text{JASP default } \alpha = \beta = 1), \\[6pt]
k_f \ln p_B + (p_f - k_f)\ln(1 - p_B) & \text{Bernoulli}(p_B) \quad (0 < p_B < 1), \\[6pt]
\ln\Gamma(1 + k_f) + \ln\Gamma(p_f^{u} + p_f - k_f) & \text{Castillo}(u) \equiv \text{Beta-Binomial}(1,\, p_f^{u}) \quad (u > 0), \\[6pt]
\ln\Gamma(1 + k_f) + \ln\Gamma(\lambda p_f + p_f - k_f) & \text{Wilson}(\lambda) \equiv \text{Beta-Binomial}(1,\, \lambda p_f) \quad (\lambda > 0).
\end{cases}
\tag{0.2}
```

Note that `BetaBinomial(1, 1)` induces a uniform prior over model dimension $k_f \in \lbrace 0, \dots, p_f \rbrace$ (Scott & Berger, 2010), since $\binom{p_f}{k_f} \mathrm{B}(1 + k_f, 1 + p_f - k_f) = (p_f + 1)^{-1}$. Both `Castillo(u)` (Castillo, Schmidt-Hieber, & van der Vaart, 2015) and `Wilson(lambda)` (Wilson, Iversen, Clyde, Schmidler, & Schildkraut, 2010) specialize Beta-Binomial complexity penalties that scale $\beta$ with $p_f$.

---

### 0.3 Full-Space Prior Normalization & Connected-Component Heredity DP — Eq. `(0.3)`

**Code anchor:** `@method:reg-exact-prior-summary` (`regression/mod.rs :: TermSpace::exact_prior_summary`).

When reversible $\mathrm{MC}^3$ sampling explores only a visited subset of a high-dimensional model space, renormalizing prior probabilities over visited models would severely distort $P(M)$, $P(\mathrm{incl})$, and $\mathrm{BF}_{\mathrm{incl}}$. `exact_prior_summary` therefore computes the **exact full-space normalizing constant** $\ln Z_{\mathrm{prior}} = \ln \sum_{M \in \mathcal{M}} \tilde{P}(M)$ and per-column log prior inclusion/exclusion probabilities $(\ln P_{\mathrm{incl}}(j), \ln P_{\mathrm{excl}}(j))$ across three regimes:

**1. Unconstrained free units (no heredity edges among free units) — $O(p_f)$ closed form:**

```math
\ln Z_{\mathrm{prior}} = \mathrm{logsumexp}_{k=0}^{p_f}\!\left(\ln\binom{p_f}{k} + \ln\tilde{P}(k, p_f)\right),
\qquad
\ln P_{\mathrm{incl}}(u) = \mathrm{logsumexp}_{k=1}^{p_f}\!\left(\ln\binom{p_f - 1}{k - 1} + \ln\tilde{P}(k, p_f)\right) - \ln Z_{\mathrm{prior}},
```

and symmetrically $\ln P_{\mathrm{excl}}(u)$ with $\ln\binom{p_f - 1}{k}$ over $k = 0, \dots, p_f - 1$ (fixed columns receive $(0, -\infty)$).

**2. Hereditary DAG with largest connected component $m_{\max} \le 18$ — Exact DP log-polynomial convolution:**
Decompose the undirected free-unit heredity graph into $R$ connected components $C_1, \dots, C_R$. Within each component $C_r$ of size $m_r \le 18$, enumerate all $2^{m_r}$ masks to obtain exact hereditary subset count polynomials in log-space: total count $A_r[k] = \ln c_r(k)$ and per-unit inclusion/exclusion counts $A_{r,u}^{\mathrm{in}}[k] = \ln c_{r,u}^{\mathrm{in}}(k)$, $A_{r,u}^{\mathrm{ex}}[k] = \ln c_{r,u}^{\mathrm{ex}}(k)$. Prefix and suffix log-space polynomial convolutions (`convolve_log_poly`, using `log_add_exp`) assemble the exact global count polynomial $A = A_1 \ast \dots \ast A_R$ and every component complement $A_{-r} = (A_1 \ast \dots \ast A_{r-1}) \ast (A_{r+1} \ast \dots \ast A_R)$ in $O(R)$ convolutions:

```math
\ln Z_{\mathrm{prior}} = \mathrm{logsumexp}_{k}\!\bigl(A[k] + \ln\tilde{P}(k, p_f)\bigr),
\qquad
\ln P_{\mathrm{incl}}(u) = \mathrm{logsumexp}_{k}\!\bigl((A_{-r} \ast A_{r,u}^{\mathrm{in}})[k] + \ln\tilde{P}(k, p_f)\bigr) - \ln Z_{\mathrm{prior}}.
\tag{0.3}
```

**3. Giant tightly coupled hereditary DAGs ($m_{\max} > 18$) — Pure-prior reversible $\mathrm{MC}^3$ fallback:**
Runs 4 deterministic single-unit-flip $\mathrm{MC}^3$ chains targeting $\tilde{P}(k_f, p_f)$ on $\mathcal{M}$ (`1,000` burn-in, `5,000` kept steps per chain; `20,000` total draws) to estimate $(\ln P_{\mathrm{incl}}(u), \ln P_{\mathrm{excl}}(u))$ directly, using the unconstrained sum as the $\ln Z_{\mathrm{prior}}$ bound.

---

## 1. Bayesian Linear Regression (`bas_lm`)

### 1.1 Weighted Centered Sufficient Statistics & OLS / SVD Projection — Eq. `(1.1)`

**Code anchors:** `@method:reg-linear-suff-stats` (`regression/linear.rs :: LinearSuffStats::from_data`), `@method:reg-linear-eval-model` (`regression/linear.rs :: evaluate_linear_model`).

For $n \ge 3$ observations with strictly positive finite weights $w_i > 0$ (default $w_i = 1$) and $W = \sum_{i=1}^n w_i$, `LinearSuffStats::from_data` performs a single $O(n p^2)$ pass to compute weighted means $\bar{y}_w = W^{-1}\sum_i w_i y_i$, $\bar{x}_{w,j} = W^{-1}\sum_i w_i x_{ij}$, centered variables $\tilde{y}_i = y_i - \bar{y}_w$, $\tilde{x}_{ij} = x_{ij} - \bar{x}_{w,j}$, and the centered sufficient statistics:

```math
\mathrm{SST} = \sum_{i=1}^n w_i \tilde{y}_i^2 > 0,
\qquad
S_{XX} = \tilde{X}^\top \mathrm{diag}(w)\,\tilde{X} \in \mathbb{R}^{p \times p},
\qquad
S_{Xy} = \tilde{X}^\top \mathrm{diag}(w)\,\tilde{y} \in \mathbb{R}^{p}.
\tag{1.1}
```

For each candidate model $M$ containing $k = |M|$ predictor columns (with $1 \le k \le n - 2$), `evaluate_linear_model` extracts the $k \times k$ principal submatrix $S_{XX,M}$ and $k$ vector $S_{Xy,M}$, solving $S_{XX,M}\hat{\beta}_{\mathrm{OLS}} = S_{Xy,M}$ and computing $(S_{XX,M}^{-1})_{rr}$ via Cholesky decomposition with an automatic SVD Moore–Penrose pseudoinverse fallback (singular-value threshold $10^{-12} \sigma_{\max}$) for collinear subsets. Setting $\mathrm{SS}_{\mathrm{reg}} = \mathrm{clamp}(S_{Xy,M}^\top \hat{\beta}_{\mathrm{OLS}}, 0, \mathrm{SST})$, the model fit statistics are:

- $R^2 = \mathrm{clamp}(\mathrm{SS}_{\mathrm{reg}} / \mathrm{SST}, 0, 1 - 10^{-15})$ (preventing $\ln(1 - R^2) = -\infty$ on exact noiseless fits),
- $\mathrm{RSS} = \max(\mathrm{SST} - \mathrm{SS}_{\mathrm{reg}}, 0)$, $\nu_M = n - 1 - k$, $s^2 = \mathrm{RSS} / \nu_M$.
- Models with $k + 1 \ge n$ (saturated or over-parameterized, $\nu_M \le 0$) immediately receive $\ln m(M) = -\infty$ and shrinkage $\kappa_M = 0$.

---

### 1.2 Closed-Form & Information-Criterion Linear Marginal Likelihoods — Eq. `(1.2)`

**Code anchor:** `@method:reg-linear-log-marg` (`regression/linear.rs :: linear_log_marg_and_shrinkage`).

Under the centered normal linear model $y \mid \alpha, \beta_M, \sigma^2 \sim \mathcal{N}(\alpha \mathbf{1}_n + \tilde{X}_M \beta_M, \sigma^2 W^{-1})$ with Jeffreys reference prior $p(\alpha, \sigma^2) \propto \sigma^{-2}$ and Zellner $g$ prior $\beta_M \mid g, \sigma^2 \sim \mathcal{N}\bigl(0, g \sigma^2 S_{XX,M}^{-1}\bigr)$, integrating out $(\alpha, \beta_M, \sigma^2)$ yields the exact conditional log-Bayes factor relative to the intercept-only null model $M_0$ ($k = 0$) and conditional shrinkage factor $\kappa(g) = \frac{g}{1+g}$ (Liang, Paulo, Molina, Clyde, & Berger, 2008):

```math
\ln\mathrm{BF}_{M,0}(g)
= \frac{n - 1 - k}{2}\ln(1 + g) - \frac{n - 1}{2}\ln\!\bigl(1 + g(1 - R^2)\bigr),
\qquad
\kappa(g) = \frac{g}{1 + g}.
```

The four non-quadrature `BasLinearPrior` variants evaluate $(\ln m(M), \kappa_M)$ in closed form for $k \ge 1$ (with $M_0$ returning $(0, 1)$ for $g$ priors, $(-\frac{n}{2}\ln(\mathrm{SST}/n) - \frac{1}{2}\ln n, 1)$ for `Bic`, and $(-\frac{n}{2}\ln(\mathrm{SST}/n) - 1, 1)$ for `Aic`):

```math
(\ln m(M),\; \kappa_M) = \begin{cases}
\bigl(\ln\mathrm{BF}_{M,0}(g),\; \frac{g}{1+g}\bigr) & \text{GPrior}(\alpha): \ g = \alpha \text{ if } \alpha > 0 \text{ else } n, \\[6pt]
\bigl(\ln\mathrm{BF}_{M,0}(\hat{g}),\; \frac{\hat{g}}{1+\hat{g}}\bigr) & \text{EbLocal}: \ \hat{g} = \max(F - 1,\, 0),\quad F = \dfrac{R^2 / k}{(1 - R^2)/(n - 1 - k)}, \\[8pt]
\bigl(-\tfrac{n}{2}\ln(\mathrm{RSS}/n) - \tfrac{k+1}{2}\ln n,\; 1\bigr) & \text{Bic}, \\[6pt]
\bigl(-\tfrac{n}{2}\ln(\mathrm{RSS}/n) - (k + 1),\; 1\bigr) & \text{Aic}.
\end{cases}
\tag{1.2}
```

For `EbLocal`, evaluating $\ln\mathrm{BF}_{M,0}(\hat{g})$ directly at $\hat{g} = \max(F - 1, 0)$ is strictly continuous at $F = 1$ (giving $\ln\mathrm{BF}_{M,0} = 0$ and $\kappa_M = 0$ whenever $F \le 1$).

---

### 1.3 Mixtures of $g$ Priors & Paired 1D Adaptive Quadrature — Eq. `(1.3)`–`(1.6)`

**Code anchors:** `@method:reg-linear-log-marg` (`regression/linear.rs :: linear_log_marg_and_shrinkage`), `@method:reg-linear-g-quad` (`regression/linear.rs :: exact_log_g_integral_and_weight`).

For hierarchical mixtures $p(g)$ over $g > 0$, both the marginal log-Bayes factor and posterior mean shrinkage factor $\kappa_M = \mathbb{E}\bigl[\frac{g}{1+g} \mid M, y\bigr]$ are computed simultaneously via a single change of variables onto $(-\infty, \infty)$:

#### JZS (Zellner–Siow / Rouder–Morey) — Eq. `(1.3)`

With prior scale $r > 0$ (JASP default $r = 0.354$, matching `BAS::bas.lm(..., prior = "JZS", alpha = r^2)`), $g \sim \mathrm{Inv\text{-}Gamma}(1/2, c)$ where $c = \frac{1}{2} r^2 n$. Substituting $\tau = \ln g \in (-700, 700)$ ($dg = g d\tau$) yields:

```math
\begin{aligned}
\ln h_{\mathrm{JZS}}(\tau) &= \frac{1}{2}\ln c - \ln\Gamma\!\left(\tfrac{1}{2}\right)
+ \frac{n - 1 - k}{2}\,\mathrm{softplus}(\tau)
- \frac{n - 1}{2}\,\mathrm{softplus}\!\bigl(\tau + \ln(1 - R^2)\bigr)
- \frac{1}{2}\tau - c e^{-\tau}, \\[4pt]
\ln\mathrm{BF}_{M,0}^{\mathrm{JZS}} &= \ln \int_{-\infty}^{\infty} e^{\ln h_{\mathrm{JZS}}(\tau)}\, d\tau,
\qquad
\kappa_M^{\mathrm{JZS}} = \frac{\int_{-\infty}^{\infty} \sigma(\tau)\, e^{\ln h_{\mathrm{JZS}}(\tau)}\, d\tau}{\int_{-\infty}^{\infty} e^{\ln h_{\mathrm{JZS}}(\tau)}\, d\tau},
\end{aligned}
\tag{1.3}
```

where $\mathrm{softplus}(x) = \ln(1 + e^x)$ and $\sigma(x) = (1 + e^{-x})^{-1}$ are evaluated overflow-safely across $x \in [-700, 700]$. Because $\ln h_{\mathrm{JZS}}(\tau)$ can be **bimodal** for small $r$ (e.g., $r = 10^{-4}$ with moderate $R^2$), `linear_log_marg_and_shrinkage` solves the quadratic derivative of the cubic numerator $P(g) = g(1+g)(1+g(1-R^2)) h'_{\mathrm{JZS}}(\ln g)$ (`push_positive_quad_log_roots`), augments the anchor set with $\ln c$ and $\ln(F - 1)$ (when $F > 1$), and locates **every** local maximum via safeguarded Newton-bisection (`find_all_tau_maxima`, 40 iters, tol `1e-12`).

#### Hyper $g$ (Liang et al., 2008) — Eq. `(1.4)`

With $p(g) = \frac{\alpha - 2}{2}(1 + g)^{-\alpha/2}$ ($\alpha > 2$, default $\alpha = 3$), substituting $u = (1 + g)^{-1} = \sigma(z) \in (0, 1)$ ($du = u(1-u) dz$) with $p_0 = \frac{k + \alpha - 2}{2} > 0$ yields a strictly **cancellation-free** unimodal log-integrand across all $R^2 \le 1 - 10^{-15}$ and $n \le 10^9$:

```math
\begin{aligned}
\ln h_{\mathrm{HG}}(z) &= \ln\!\left(\frac{\alpha - 2}{2}\right)
- p_0\,\mathrm{softplus}(-z) - \mathrm{softplus}(z)
- \frac{n - 1}{2}\Bigl(\mathrm{log\_add\_exp}\bigl(\ln(1 - R^2),\, z\bigr) - \mathrm{softplus}(z)\Bigr), \\[4pt]
\ln\mathrm{BF}_{M,0}^{\mathrm{HG}} &= \ln \int_{-\infty}^{\infty} e^{\ln h_{\mathrm{HG}}(z)}\, dz,
\qquad
\kappa_M^{\mathrm{HG}} = \frac{\int_{-\infty}^{\infty} \sigma(-z)\, e^{\ln h_{\mathrm{HG}}(z)}\, dz}{\int_{-\infty}^{\infty} e^{\ln h_{\mathrm{HG}}(z)}\, dz},
\end{aligned}
\tag{1.4}
```

using the exact identity $\ln\bigl((1 - R^2) + R^2 u\bigr) = \ln\bigl((1 - R^2)(1 - u) + u\bigr) = \mathrm{logaddexp}(\ln(1 - R^2), z) - \mathrm{softplus}(z)$ (`log_add_exp`) so $R^2$ is never formed by subtracting small quantities near $1$. Because the stationary equation in $u \in (0, 1)$ is quadratic with $Q(0) = p_0(1-R^2) > 0$ and $Q(1) = -1 < 0$, the unique global mode $u^\ast$ is solved directly via Citardauq's cancellation-free formula (`solve_unit_quadratic`) followed by up to 3 Newton polish steps in $z$ space.

#### Hyper $g/n$ (Liang et al., 2008) — Eq. `(1.5)`

With $p(g) = \frac{\alpha - 2}{2n}(1 + g/n)^{-\alpha/2}$ ($\alpha > 2$, default $\alpha = 3$), unlike `BAS 2.1.0` (which relies on a Laplace approximation), `jaspBayesCore` integrates the **exact 1D marginal likelihood and shrinkage** over $\tau = \ln g$:

```math
\ln h_{\mathrm{HGN}}(\tau) = \ln\!\left(\frac{\alpha - 2}{2n}\right)
+ \frac{n - 1 - k}{2}\,\mathrm{softplus}(\tau)
- \frac{n - 1}{2}\,\mathrm{softplus}\!\bigl(\tau + \ln(1 - R^2)\bigr)
- \frac{\alpha}{2}\,\mathrm{softplus}(\tau - \ln n)
+ \tau,
\tag{1.5}
```

seeded with cubic turning-point anchors plus $\ln n$ and $\ln(F - 1)$ (for $F > 1$), with shrinkage weight $w(\tau) = \sigma(\tau)$.

#### Hyper $g$ Laplace (`HyperGLaplace`) — Eq. `(1.6)`

Provided for direct parity with `BAS::bas.lm(..., prior = "hyper-g-laplace")`, evaluates the Liang et al. (2008) Laplace approximation in $\tau = \ln g$ with $a_p = \frac{n - 1 - k - \alpha}{2}$ and $b_p = -\frac{n - 1}{2}$:

```math
\begin{aligned}
h(g) &= \ln\!\left(\frac{\alpha - 2}{2}\right) + a_p \ln(1 + g) + b_p \ln\!\bigl(1 + g(1 - R^2)\bigr) + \ln g, \\[4pt]
\ln\widehat{\mathrm{BF}}_{M,0}^{\mathrm{Lap}} &= h(\hat{g}) + \frac{1}{2}\ln\!\left(\frac{2\pi}{-h''(\hat{g})}\right),
\qquad
\hat{\kappa}_M^{\mathrm{Lap}} = \exp\!\left(h_{\mathrm{num}}(\hat{g}_1) + \frac{1}{2}\ln\!\left(\frac{2\pi}{-h''_{\mathrm{num}}(\hat{g}_1)}\right) - \ln\widehat{\mathrm{BF}}_{M,0}^{\mathrm{Lap}}\right),
\end{aligned}
\tag{1.6}
```

where $\hat{g}$ and $\hat{g}_1$ are the positive quadratic roots of $h'(\ln g) = 0$ and $h'_{\mathrm{num}}(\ln g) = 0$ (for $h_{\mathrm{num}}(g) = h(g) + \ln\frac{g}{1+g}$), with $-h''$ clamped below at $10^{-12}$ (and fallback $\hat{\kappa}_M^{\mathrm{Lap}} = \hat{g}/(1+\hat{g})$ if $-h''_{\mathrm{num}}(\hat{g}_1) \le 10^{-12}$).

#### Paired 1D Quadrature Kernel (`@method:reg-linear-g-quad`)

`exact_log_g_integral_and_weight` evaluates $(I_0, I_1) = \bigl(\int e^{\ln h(\tau) - h^\ast} d\tau, \int w(\tau) e^{\ln h(\tau) - h^\ast} d\tau\bigr)$ simultaneously on shared quadrature nodes after subtracting the global peak $h^\ast = \max_m \ln h(\tau_m)$:
- **Zero-allocation fast path:** When unimodal with local scale $w = \mathrm{clamp}((-h''(\tau^\ast))^{-1/2}, 10^{-5}, 10)$, if $\ln h(\tau^\ast \pm 10 w) - h^\ast < -32$ with monotone outward slopes, evaluates a 2-panel G7-K15 rule (`gk15_rule_pair`, 30 total evaluations) and returns immediately whenever $\varepsilon_0 \le 10^{-9} I_0$ and $\varepsilon_1 \le 10^{-8} I_0$.
- **Exact multi-mode / heavy-tail fallback:** Dynamically expands left/right cutoffs by powers of $2$ until $\ln h - h^\ast < -46$ with outward slope, inserts geometric breakpoints at $\tau_m \pm 6^j w_m$ around every mode, integrates the two panels touching $\tau^\ast$ first with `quad_finite_pair` (`eps_rel = 1e-10`, `max_subdivisions = 128`), and integrates outer panels with `abs_tol = max(1e-12 * core0, 1e-300)`. Fails cleanly with `BfError::Numerical` if $\varepsilon_0 > 10^{-6} I_0$.

---

### 1.4 Conditional Linear Coefficient Moments — Eq. `(1.7)`

**Code anchor:** `@method:reg-linear-eval-model` (`regression/linear.rs :: evaluate_linear_model`).

Matching `BAS::coef.bas` for centered covariates, conditional posterior moments for model $M$ (with residual degrees of freedom $\nu_M = n - 1 - k$, or $n - 1$ for $k = 0$) are:

```math
\begin{aligned}
\hat{\beta}_{0 \mid M} &= \bar{y}_w, &
\mathrm{SD}(\beta_0 \mid M, y) &= \sqrt{\frac{s^2}{W}}, \\[4pt]
\hat{\beta}_{j \mid M} &= \kappa_M\,\hat{\beta}_{\mathrm{OLS}, j}, &
\mathrm{SD}(\beta_j \mid M, y) &= \eta_M \sqrt{s^2\,(S_{XX,M}^{-1})_{jj}} \qquad (j \in M),
\end{aligned}
\tag{1.7}
```

where $\eta_M = 1$ for information-criterion priors (`Bic`, `Aic`) and $\eta_M = \sqrt{\kappa_M}$ for all $g$ and mixture of $g$ priors; excluded predictors ($j \notin M$) carry $\hat{\beta}_{j \mid M} = \mathrm{SD}(\beta_j \mid M, y) = 0$.

---

## 2. Bayesian Logistic Regression (`bas_glm_logistic`)

### 2.1 Damped IRLS / Newton–Raphson & Schur-Complement Wald $Q$ — Eq. `(2.1)`

**Code anchor:** `@method:reg-logistic-irls` (`regression/logistic.rs :: fit_logistic_irls`).

For binary or proportional responses $y_i \in [0, 1]$ ($n \ge 3$, positive mass on both $0$ and $1$) with optional non-negative observation weights $w_i \ge 0$ and design matrix $X_M = [\mathbf{1}_n, X_{\cdot, M}] \in \mathbb{R}^{n \times (k+1)}$, `fit_logistic_irls` minimizes the weighted binomial deviance $D(\beta) = 2\sum_{i : w_i > 0} w_i\bigl(\mathrm{softplus}(\eta_i) - y_i \eta_i\bigr)$ ($\eta_i = x_i^\top \beta$, $p_i = \sigma(\eta_i)$) starting from $\beta_0 = \mathrm{logit}\bigl(\mathrm{clamp}(\bar{y}_w, 10^{-6}, 1 - 10^{-6})\bigr)$ and $\beta_{\setminus 0} = 0$:

- Up to 60 damped Newton–Raphson / IRLS iterations assembling the score $g(\beta) = \sum_i w_i (y_i - p_i) x_i$ and Fisher information $I(\beta) = \sum_i w_i \max(p_i(1 - p_i), 10^{-14}) x_i x_i^\top$.
- Step solve via Cholesky decomposition (adding a temporary $10^{-8} I_{k+1}$ ridge *only* to the search direction if singular), followed by backtracking step-halving down to $10^{-6}$ requiring $D(\beta + \gamma \Delta) \le D(\beta) + 10^{-10}(1 + |D(\beta)|)$. Convergence terminates when $\max_r |\gamma \Delta_r| < 10^{-11}$ and $|D_{\mathrm{new}} - D_{\mathrm{old}}| \le 10^{-12}(1 + |D_{\mathrm{old}}|)$.
- At convergence, $I(\hat{\beta})$ is reassembled cleanly. Standard errors $\mathrm{SE}_r = \sqrt{(I^{-1})_{rr}}$ use exact Cholesky inversion when SPD, falling back to an **SVD Moore–Penrose pseudoinverse** (`tol = 1e-12 * max_sv`) for rank-deficient or separated fits so SEs are never artificially inflated by an arbitrary ridge.
- Setting $I_{00} = \max(I(\hat{\beta})_{0,0}, 10^{-14})$, the **Schur-complement Wald quadratic form** orthogonalizing the slopes $\hat{\beta}_{\setminus 0}$ against the intercept (Li & Clyde, 2018) is:

```math
Q = \max\!\left(0,\; \hat{\beta}_{\setminus 0}^\top \Bigl(I_{\beta\beta} - I_{\beta 0}\, I_{00}^{-1}\, I_{0\beta}\Bigr) \hat{\beta}_{\setminus 0}\right)
= \max\!\left(0,\; \hat{\beta}_{\setminus 0}^\top I_{\beta\beta} \hat{\beta}_{\setminus 0} - \frac{(\hat{\beta}_{\setminus 0}^\top I_{\beta 0})^2}{I_{00}}\right).
\tag{2.1}
```

---

### 2.2 Logistic Laplace Marginal Likelihood & All 8 Priors — Eq. `(2.2)`

**Code anchor:** `@method:reg-logistic-log-marg` (`regression/logistic.rs :: logistic_log_marg_and_shrinkage`).

Following Li & Clyde (2018) and `BAS::bas.glm(..., family = binomial())`, let the intercept-adjusted Laplace baseline be $B_M = -\frac{1}{2} D(\hat{\beta}) - \frac{1}{2}\ln I_{00} + \frac{1}{2}\ln(2\pi)$ (for $k = 0$, non-IC priors return $(B_0, 1)$). Across all 8 `BasLogisticPrior` variants ($k \ge 1$, with $k + 1 \ge n$ returning $(-\infty, 0)$):

```math
(\ln m(M),\; \kappa_M) = \begin{cases}
\bigl(-\tfrac{1}{2}D(\hat{\beta}) - \tfrac{k}{2}\ln n,\; 1\bigr) & \text{Bic}, \\[5pt]
\bigl(-\tfrac{1}{2}D(\hat{\beta}) - k,\; 1\bigr) & \text{Aic}, \\[5pt]
\bigl(B_M - \tfrac{k}{2}\ln(1 + g) - \tfrac{Q}{2(1+g)},\; \tfrac{g}{1+g}\bigr) & \text{GPrior}(g): \ g \text{ if } g > 0 \text{ else } n, \\[5pt]
\bigl(B_M - \tfrac{k}{2}\ln(1 + \hat{g}) - \tfrac{Q}{2(1+\hat{g})},\; \tfrac{\hat{g}}{1+\hat{g}}\bigr) & \text{EbLocal}: \ \hat{g} = \max(Q/k - 1,\, 0), \\[5pt]
\bigl(B_M + \ln\mathrm{BF}_g^{\mathrm{tCCH}},\; \kappa^{\mathrm{tCCH}}\bigr) & \text{Cch, Robust, BetaPrime, Intrinsic}.
\end{cases}
\tag{2.2}
```

The four hierarchical tCCH priors map onto the unified 6-tuple $(\alpha, \beta, s, r, v, \theta)$ of Li & Clyde (2018):

| `BasLogisticPrior` | Literature Family | $\alpha$ | $\beta$ | $s$ | $r$ | $v$ | $\theta$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `Cch{alpha, beta, s}` | Compound Confluent Hypergeometric (default $1, 2, 0$) | $\alpha > 0$ | $\beta > 0$ | $s \in \mathbb{R}$ | $0$ | $1$ | $1$ |
| `Robust` | Bayarri et al. (2012) | $1$ | $2$ | $0$ | $0$ | $(n+1)/(k+1)$ | $1$ |
| `BetaPrime` | Maruyama & George (2011) | $0.5$ | $\max(n - k - 1.5, 0.5)$ | $0$ | $0$ | $1$ | $1$ |
| `Intrinsic` | Womack, León-Novelo, & Casella (2014) | $1$ | $1$ | $0$ | $1$ | $(n+k+1)/(k+1)$ | $n/(n+k+1)$ |

Conditional coefficient moments for logistic models (`evaluate_logistic_model`) are Gaussian ($\nu_M = +\infty$): $\hat{\beta}_{0 \mid M} = \hat{\beta}_{\mathrm{MLE}, 0}$, $\mathrm{SD}_0 = \mathrm{SE}_0$, and for included $j \in M$, $\hat{\beta}_{j \mid M} = \kappa_M \hat{\beta}_{\mathrm{MLE}, j}$ and $\mathrm{SD}_j = \eta_M \mathrm{SE}_j$ ($\eta_M = 1$ for `Bic`/`Aic`, $\sqrt{\kappa_M}$ otherwise).

---

### 2.3 tCCH Marginal Likelihood, Unit Incomplete-Gamma Fast Path & Logit Quadrature — Eq. `(2.3)`–`(2.5)`

**Code anchors:** `@method:reg-logistic-tcch-bf` (`regression/logistic.rs :: tcch_log_bf_and_shrinkage`), `@method:reg-logistic-inc-gamma` (`regression/logistic.rs :: log_incomplete_gamma_unit`), `@method:reg-logistic-tcch-quad` (`regression/logistic.rs :: log_tcch_integral_logit_quad`).

#### General tCCH Integral Representation — Eq. `(2.3)`

Under the truncated Compound Confluent Hypergeometric (tCCH) prior in $t = v u = \frac{v}{1 + g} \in (0, 1)$ with $p(t) \propto t^{\alpha/2 - 1} (1 - t)^{\beta/2 - 1} \bigl(1 + (\theta - 1)t\bigr)^{-r} e^{-s t / (2v)}$, combining with the Laplace quadratic likelihood $u^{k/2} e^{-Q u / 2} = v^{-k/2} t^{k/2} e^{-Q t / (2v)}$ yields:

```math
\begin{aligned}
\mathcal{I}(p_0, p_1, r, \theta, c)
&= \int_0^1 t^{p_0 - 1} (1 - t)^{p_1 - 1} \bigl(1 + (\theta - 1)t\bigr)^{-r} e^{-c t}\, dt, \\[4pt]
\ln\mathrm{BF}_g^{\mathrm{tCCH}}
&= \ln\mathcal{I}\!\left(\tfrac{\alpha + k}{2},\; \tfrac{\beta}{2},\; r,\; \theta,\; \tfrac{s + Q}{2v}\right)
 - \ln\mathcal{I}\!\left(\tfrac{\alpha}{2},\; \tfrac{\beta}{2},\; r,\; \theta,\; \tfrac{s}{2v}\right)
 - \frac{k}{2}\ln v, \\[4pt]
\kappa^{\mathrm{tCCH}}
&= 1 - \frac{\mathbb{E}[t \mid y]}{v}
 = 1 - \frac{1}{v}\frac{\mathcal{I}\bigl(\tfrac{\alpha + k}{2} + 1,\; \tfrac{\beta}{2},\; r,\; \theta,\; \tfrac{s + Q}{2v}\bigr)}{\mathcal{I}\bigl(\tfrac{\alpha + k}{2},\; \tfrac{\beta}{2},\; r,\; \theta,\; \tfrac{s + Q}{2v}\bigr)}.
\end{aligned}
\tag{2.3}
```

#### Exact Closed-Form & Unit Incomplete-Gamma Fast Path — Eq. `(2.4)`

When $r = 0$ (or $\theta = 1$):
- If $c = 0$, $\ln\mathcal{I}(p_0, p_1, 0, 1, 0) = \ln\Gamma(p_0) + \ln\Gamma(p_1) - \ln\Gamma(p_0 + p_1)$ exactly.
- If $\beta = 2$ ($p_1 = 1$) and $c \ge 0$ (covering both JASP default `CCH(1, 2, 0)` and `Robust`), `log_incomplete_gamma_unit` and `exp_t_gamma_unit` evaluate $\ln\mathcal{I}(p_0, 1, 0, 1, c)$ and $\mathbb{E}[t]$ analytically across all $c \in [0, 10^9]$ without overflow or underflow:

```math
\ln\mathcal{I}(p_0, 1, 0, 1, c) = \begin{cases}
-\ln p_0 & c = 0, \\[4pt]
-c - \ln p_0 + \ln\!\left(\displaystyle\sum_{m=0}^{\infty} \frac{c^m}{(p_0 + 1)_m}\right) & c < p_0 \ \text{and } P(p_0, c) \text{ small } (c \le 1,\; c < \tfrac{p_0}{2},\; \text{or } p_0 - c > 6\sqrt{p_0}), \\[8pt]
\ln\Gamma(p_0) - p_0\ln c + \ln P(p_0, c) & \text{otherwise } \bigl(P(p_0, c) = \mathrm{gamma\_lr}(p_0, c)\bigr),
\end{cases}
\tag{2.4}
```

with direct cancellation-free posterior expectation $\mathbb{E}[t] = \frac{p_0}{c}\frac{P(p_0 + 1, c)}{P(p_0, c)}$ in the regularized-gamma regime (falling back directly to `log_tcch_integral_logit_quad`, never recursing back into the gamma branch).

#### Singularity-Free Logit-Space Adaptive Quadrature — Eq. `(2.5)`

For general tCCH parameters (`BetaPrime`, `Intrinsic`, $\beta \ne 2$, or $s < 0$), substituting $z = \ln\frac{t}{1 - t} \in (-\infty, \infty)$ ($t = \sigma(z)$, $dt = t(1 - t) dz$) absorbs both endpoint Jacobians, transforming $t^{p_0 - 1}(1 - t)^{p_1 - 1} dt \mapsto t^{p_0}(1 - t)^{p_1} dz$ so the integrand vanishes smoothly at $z \to \pm\infty$ and maintains $O(1)$ peak width even for $c, p_1 \sim 10^9$:

```math
\begin{aligned}
\phi(z) &= -p_0\,\mathrm{softplus}(-z) - p_1\,\mathrm{softplus}(z)
 - r\Bigl(\mathrm{softplus}(z + \ln\theta) - \mathrm{softplus}(z)\Bigr) - c\,\sigma(z), \\[4pt]
\ln\mathcal{I}(p_0, p_1, r, \theta, c) &= (\phi(z^\ast) - c_{\mathrm{shift}})
 + \ln \int_{z_{\mathrm{lo}}}^{z_{\mathrm{hi}}} \exp\!\bigl(\tilde{\phi}(z) - \tilde{\phi}(z^\ast)\bigr)\, dz.
\end{aligned}
\tag{2.5}
```

To guarantee full precision across all parameter regimes:
- **Global mode location:** When $r = 0$, the exact unique quadratic root in $t \in (0, 1)$ (`logit_mode_r0`) is refined by up to 8 Newton steps in $z$ space. When $r \ne 0$, the quadratic derivative of the cubic numerator in $t$ partitions $(0, 1)$ into monotone sub-intervals, and 80-iteration bisection locates every local maximum to select the true global peak $z^\ast$.
- **Large negative $s$ right-shift factoring:** Whenever $z^\ast > 0$ and $c \ne 0$, rewrites $-ct = -c + c(1 - t) = -c_{\mathrm{shift}} + c \sigma(-z)$ inside $\tilde{\phi}(z)$ to eliminate catastrophic cancellation near $t \to 1$.
- **Adaptive multi-panel GK15:** Expands $z_{\mathrm{lo}}, z_{\mathrm{hi}}$ until $\tilde{\phi}(z) - \tilde{\phi}(z^\ast) < -50$, inserts geometric breakpoints $z^\ast \pm 8^j w$ (plus secondary modes), integrates peak panels first with `quad_finite` (`eps_rel = 1e-12`, `max_subdivisions = 256`), and gates convergence at `total_err <= 1e-6 * total`.

---

## 3. Exact Enumeration, Reversible $\mathrm{MC}^3$ Search & BMA Assembly

### 3.1 Exact Enumeration vs. Parallel Multi-Chain Reversible $\mathrm{MC}^3$ — Eq. `(3.1)`

**Code anchors:** `@method:reg-bas-lm` (`regression/linear.rs :: bas_lm`), `@method:reg-bas-glm-logistic` (`regression/logistic.rs :: bas_glm_logistic`).

Both `bas_lm` and `bas_glm_logistic` dispatch automatically on the free-unit count $p_f$:
- **Exact enumeration (`exact = true`):** Used whenever $p_f \le p_{\max}$ (`exact_max_p`: default `16` for linear regression, up to $2^{16} = 65{,}536$ models; default `13` for logistic regression, up to $2^{13} = 8{,}192$ models). All valid hereditary masks in $\mathcal{M}$ are evaluated in parallel via Rayon.
- **Parallel multi-chain reversible $\mathrm{MC}^3$ (`exact = false`):** When $p_f > p_{\max}$, runs $C = \max(C_{\mathrm{cfg}}, 1)$ parallel chains (`mcmc_chains`, default $4$, golden-ratio Weyl seed offsets `0x9E37_79B9_7F4A_7C15`), each performing `burnin = max(iters / 5, 200)` burn-in steps followed by `iters = max(mcmc_iterations, 500)` post-burn-in steps (defaults: `10,000` linear, `5,000` logistic). Chain $0$ starts at the fixed base mask $F$; chains $c > 0$ activate each free unit independently with probability $0.30$ (linear) or $0.25$ (logistic) and call `close_heredity`.

At each $\mathrm{MC}^3$ step from state $M \in \mathcal{M}$, the proposal kernel $q(M \to M')$ selects:
- With probability $0.75$ (or $1.0$ if $p_f < 2$): flip one uniformly chosen free unit $u \in \mathcal{U}_{\mathrm{free}}$.
- With probability $0.25$: if $0 < k_f(M) < p_f$, swap one uniformly chosen included free unit with one uniformly chosen excluded free unit; **if $k_f(M) \in \lbrace 0, p_f \rbrace$, stay at $M$ (explicit self-loop, no fallback to a flip)**.

Any proposal violating strong marginal heredity ($M' \notin \mathcal{M}$) is rejected immediately. Because the flip move has probability $\frac{0.75}{p_f}$ in both directions and the swap move preserves $k_f(M') = k_f(M)$ with probability $\frac{0.25}{k_f (p_f - k_f)}$ in both directions (and never falls back to a flip at $k_f \in \lbrace 0, p_f \rbrace$), the proposal kernel is **strictly symmetric everywhere on $\mathcal{M}$**, giving exact Hastings ratio $1$ and Metropolis acceptance probability:

```math
\alpha(M \to M') = \min\!\Bigl(1,\; \exp\!\bigl[(\ln m(M') + \ln\tilde{P}(M')) - (\ln m(M) + \ln\tilde{P}(M))\bigr]\Bigr).
\tag{3.1}
```

Per-chain score caches avoid redundant model fits; post-burn-in visit counts are merged across chains, deterministically sorted, and passed to `assemble_bma` alongside `exact_prior_summary`.

---

### 3.2 Log-Space BMA Assembly, `BF_M`, `BF_incl` & Law of Total Variance — Eq. `(3.2)`

**Code anchor:** `@method:reg-assemble-bma` (`regression/mod.rs :: assemble_bma`).

- **Exact mode (`mcmc = None`):** Normalizes $\ln P(M_m) = \ln\tilde{P}(M_m) - \mathrm{logsumexp}_r \ln\tilde{P}(M_r)$ and $\ln P(M_m \mid y) = \ln m(M_m) + \ln P(M_m) - \mathrm{logsumexp}_r (\ln m(M_r) + \ln P(M_r))$ strictly in log-space, eliminating underflow even for extreme priors such as $\mathrm{Bernoulli}(10^{-200})$. Model odds updates $\mathrm{BF}_{M_m}$ use cancellation-free leave-one-out complements (`log_complement_norm_prob`).
- **MCMC mode (`mcmc = Some`):** Uses exact full-space normalized prior probabilities $\ln P(M_m) = \min(0, \ln\tilde{P}(M_m) - \ln Z_{\mathrm{prior}})$ (with `log1mexp` for $\ln(1 - P(M_m))$) and unbiased post-burn-in visit frequencies $\hat{P}(M_m \mid y) = N_m / N_{\mathrm{tot}}$, paired with exact full-space prior inclusion probabilities from Eq. `(0.3)`.

For every coefficient $j \in \lbrace 0, 1, \dots, p \rbrace$ (intercept at $j = 0$), inclusion Bayes factors and BMA posterior moments follow the exact log-odds and law of total variance identities:

```math
\begin{aligned}
\ln\mathrm{BF}_{\mathrm{incl}}(j) &= \bigl(\ln P_{\mathrm{post,in}}(j) - \ln P_{\mathrm{post,ex}}(j)\bigr) - \bigl(\ln P_{\mathrm{prior,in}}(j) - \ln P_{\mathrm{prior,ex}}(j)\bigr), \\[4pt]
\bar{\beta}_j &= \sum_m P(M_m \mid y)\,\hat{\beta}_{j \mid M_m},
\qquad
\mathrm{SD}(\beta_j \mid y) = \sqrt{\sum_m P(M_m \mid y)\Bigl(\mathrm{SD}^2(\beta_j \mid M_m, y) + (\hat{\beta}_{j \mid M_m} - \bar{\beta}_j)^2\Bigr)},
\end{aligned}
\tag{3.2}
```

with $\ln\mathrm{BF}_{\mathrm{incl}}(j) = 0$ ($\mathrm{BF}_{\mathrm{incl}} = 1$) for the intercept and always-included columns, and model rows sorted descending by $\ln P(M_m \mid y)$ (tie-broken by $\ln m(M_m)$) so ordering is preserved even when $P(M_m \mid y)$ underflows to $0$ in IEEE-754 `f64`.

---

### 3.3 Deterministic Spike-and-Slab Mixture Credible Intervals — Eq. `(3.3)`

**Code anchor:** `@method:reg-bma-mixture-ci` (`regression/mod.rs :: bma_mixture_ci`).

Rather than drawing noisy Monte Carlo samples (as in `BAS::confint.coef.bas`), `bma_mixture_ci` computes exact deterministic equal-tailed credible intervals $[q_{\alpha/2}, q_{1 - \alpha/2}]$ (with $\alpha/2 = \frac{1}{2}(1 - \mathrm{clamp}(L_{\mathrm{CI}}, 0.01, 0.9999))$ for `ci_level` $L_{\mathrm{CI}}$) by inverting the spike-and-slab BMA mixture CDF:

```math
F_j(x) = p_{0,j}\,\mathbf{1}[x \ge 0] + \sum_{m : j \in M_m} w_m\, F_{\nu_m}\!\left(\frac{x - \hat{\beta}_{j \mid M_m}}{\mathrm{SD}(\beta_j \mid M_m, y)}\right) = q,
\tag{3.3}
```

where $p_{0,j} = \sum_{m : j \notin M_m} w_m$ is the posterior point mass at zero, and $F_{\nu_m}$ is either Student $t_{\nu_m}$ (linear regression, evaluated together with its PDF via Lentz incomplete-beta continued fraction `cf_beta_fast` with cached normalizing constants $\ln c(\nu_m)$ and an exact Mills-ratio tail shortcut when $\frac{z^2 + \nu}{(\nu - 1)|z|} f_\nu(z) < 10^{-13}$) or standard normal $\Phi$ (logistic regression, $\nu_m = +\infty$, saturated at $|z| > 9.5$).

- **Tail pruning:** Components with $w_m < 10^{-14}$ are omitted; if more than 64 continuous components remain, they are sorted by weight descending and truncated once cumulative continuous mass reaches $1 - 10^{-10}$, then renormalized so $p_{0,j} + \sum w_m = 1$.
- **Exact jump-discontinuity handling & `rtsafe` solver:** Let $c_0 = F_{\mathrm{cont}}(0)$ denote the continuous CDF at $0$. If $p_{0,j} > 0$ and $q \in [c_0, c_0 + p_{0,j}]$, the exact quantile is $0.0$. Otherwise, the jump is eliminated completely by solving the strictly smooth equation $F_{\mathrm{cont}}(x) = q$ on $(-\infty, 0)$ (if $q < c_0$) or $F_{\mathrm{cont}}(x) = q - p_{0,j}$ on $(0, +\infty)$ (if $q > c_0 + p_{0,j}$) via safeguarded Newton-bisection (`rtsafe`, max 40 iterations, bracket/residual tolerance `1e-10`).

---

## 4. Master Traceability Table

| Eq. | Mathematical Quantity | `@method:` Anchor | Rust Function | Verification Test | Max Observed Error vs. Oracle |
|---|---|---|---|---|---|
| `(0.1)` | Grouped units, nuisance closure & heredity | `@method:reg-term-space` | `regression::TermSpace::new` | `verify_04_regression_bas.py`, `audit_regression_linear_logistic_and_bma` | `0.00e+00` (exact count) |
| `(0.2)` | 5 model-space priors (`BasModelPrior`) | `@method:reg-model-prior` | `regression::BasModelPrior::log_prior` | `verify_04_regression_bas.py` (all 5 priors) | `1.12e-14` (`Castillo`) |
| `(0.3)` | Unconstrained & connected-component DP prior | `@method:reg-exact-prior-summary` | `regression::TermSpace::exact_prior_summary` | `verify_04_regression_bas.py`, `audit_regression_linear_logistic_and_bma` | `4.44e-16` vs brute force |
| `(1.1)` | Weighted centered linear sufficient stats | `@method:reg-linear-suff-stats` | `regression::linear::LinearSuffStats::from_data` | `verify_04_regression_bas.py` (weighted OLS) | `1.07e-14` |
| `(1.2)`–`(1.6)` | All 8 linear `log_marg` & `shrinkage` priors | `@method:reg-linear-log-marg` | `regression::linear::linear_log_marg_and_shrinkage` | `verify_04_regression_bas.py`, `golden_bas_linear_and_logistic` | `1.42e-14` (`log BF10`), `2.00e-15` (shrink) |
| `(1.3)`–`(1.5)` | Paired 1D multi-mode / GK15 quadrature | `@method:reg-linear-g-quad` | `regression::linear::exact_log_g_integral_and_weight` | `verify_04_regression_bas.py` (incl. bimodal JZS `r=1e-4`) | `8.88e-15` |
| `(1.7)` | Per-model OLS/SVD solve & conditional moments | `@method:reg-linear-eval-model` | `regression::linear::evaluate_linear_model` | `verify_04_regression_bas.py` (JZS & BIC `cond_sd`) | `2.78e-17` |
| `(3.1)` | Linear exact enumeration & reversible $\mathrm{MC}^3$ | `@method:reg-bas-lm` | `regression::linear::bas_lm` | `verify_04_regression_bas.py`, `audit_regression_linear_logistic_and_bma` | `2.05e-03` ($\mathrm{MC}^3$, 40k steps) |
| `(2.1)` | Damped logistic IRLS, SVD SE & Schur Wald $Q$ | `@method:reg-logistic-irls` | `regression::logistic::fit_logistic_irls` | `verify_04_regression_bas.py` (deviance & MLE) | `7.11e-15` |
| `(2.2)` | All 8 logistic Laplace marginal likelihoods | `@method:reg-logistic-log-marg` | `regression::logistic::logistic_log_marg_and_shrinkage` | `verify_04_regression_bas.py`, `golden_bas_linear_and_logistic` | `7.11e-15` |
| `(2.3)` | General tCCH log-BF & posterior shrinkage | `@method:reg-logistic-tcch-bf` | `regression::logistic::tcch_log_bf_and_shrinkage` | `verify_04_regression_bas.py`, `tcch_matches_60digit_mpmath_across_extreme_regimes` | `3.33e-16` (mod), `2.52e-11` (`Q=615`) |
| `(2.4)` | Exact unit incomplete-gamma fast path | `@method:reg-logistic-inc-gamma` | `regression::logistic::log_incomplete_gamma_unit` | `verify_04_regression_bas.py` (`CCH`, `Robust`, `Q=615`) | `0.00e+00` (mod), `2.52e-11` (`Q=615`) |
| `(2.5)` | Singularity-free logit-space tCCH quadrature | `@method:reg-logistic-tcch-quad` | `regression::logistic::log_tcch_integral_logit_quad` | `verify_04_regression_bas.py` (`BetaPrime`, `Intrinsic`, `Q=615`) | `7.11e-15` (mod), `2.51e-11` (`Q=615`) |
| `(3.1)` | Logistic exact enumeration & reversible $\mathrm{MC}^3$ | `@method:reg-bas-glm-logistic` | `regression::logistic::bas_glm_logistic` | `verify_04_regression_bas.py`, `finding_e_large_n_logistic_all_priors_no_neg_inf_reversal` | Exact enumeration verified |
| `(3.2)` | Log-space BMA assembly, `BF_M`, `BF_incl` & SD | `@method:reg-assemble-bma` | `regression::assemble_bma` | `verify_04_regression_bas.py`, `audit_regression_linear_logistic_and_bma` | `0.00e+00` |
| `(3.3)` | Deterministic spike-and-slab mixture CIs | `@method:reg-bma-mixture-ci` | `regression::bma_mixture_ci` | `verify_04_regression_bas.py` (Student $t$ & Gaussian) | `4.79e-12` (CDF residual) |

---

## 5. Verified Numerical Checkpoints

Reproduced directly by running `python3 docs/methods/verify/verify_04_regression_bas.py` (`49/49` PASS in `3.02s`; 35-digit `mpmath` analytical/quadrature/IRLS oracles cross-checked against a single batched `BAS 2.1.0` run in R):

| Eq. | Benchmark Case | Oracle (`mpmath`) | `jaspBayesCore` | Abs. Error | `BAS 2.1.0` |
|---|---|---:|---:|---:|---:|
| `(0.2)` | `Uniform` $P(\text{Null}) = 1/8$ | `0.12500000` | `0.12500000` | `2.78e-17` | `0.1250000` |
| `(0.2)` | `BetaBinomial(2, 3)` $P(\text{Null})$ | `0.28571429` | `0.28571429` | `1.28e-15` | `0.2857143` |
| `(0.2)` | `Bernoulli(0.3)` $P(\text{Null})$ | `0.34300000` | `0.34300000` | `0.00e+00` | `0.3430000` |
| `(0.2)` | `Castillo(u=1.5)` $P(\text{Null})$ | `0.63397460` | `0.63397460` | `1.12e-14` | `0.6339746` |
| `(0.2)` | `Wilson(lambda=2.0)` $P(\text{Null})$ | `0.66666667` | `0.66666667` | `8.77e-15` | `0.6666667` |
| `(0.3)` | Heredity DP $P_{\mathrm{incl}}(A_1)$ vs. brute force | `0.55263158` | `0.55263158` | `2.22e-16` | — |
| `(0.3)` | Heredity DP $P_{\mathrm{incl}}(A:B)$ vs. brute force | `0.34210526` | `0.34210526` | `4.44e-16` | — |
| `(0.1)` | Heredity valid model count ($5 \times 3 = 15$) | `15.00000000` | `15.00000000` | `0.00e+00` | — |
| `(1.1)` | Weighted OLS `g-prior` $\ln\mathrm{BF}_{10}$ | `9.20674042` | `9.20674042` | `1.07e-14` | `9.2067404` |
| `(1.2)` | Linear `g-prior(g=n)` $\ln\mathrm{BF}_{10}$ | `10.72004578` | `10.72004578` | `1.78e-15` | `10.7200458` |
| `(1.2)` | Linear `EB-local` ($F > 1$) $\ln\mathrm{BF}_{10}$ | `11.44091093` | `11.44091093` | `1.24e-14` | `11.4409109` |
| `(1.2)` | Linear `EB-local` ($F \le 1$) continuous | `0.00000000` | `0.00000000` | `0.00e+00` | — |
| `(1.2)` | Linear `BIC` $\ln\mathrm{BF}_{10}$ | `11.57889890` | `11.57889890` | `1.42e-14` | `11.5788989` |
| `(1.2)` | Linear `AIC` $\ln\mathrm{BF}_{10}$ | `14.44693341` | `14.44693341` | `1.42e-14` | `14.4469334` |
| `(1.3)` | Linear `JZS(r=0.354)` $\ln\mathrm{BF}_{10}$ | `10.63091504` | `10.63091504` | `8.88e-15` | `10.6309150` |
| `(1.3)` | Linear `JZS(r=0.354)` shrinkage | `0.91845840` | `0.91845840` | `1.11e-16` | `0.9184584` |
| `(1.3)` | `JZS` bimodal stress ($r = 10^{-4}, n = 100$) | `0.02060669` | `0.02060669` | `1.28e-15` | — |
| `(1.4)` | Linear `hyper-g(a=3)` $\ln\mathrm{BF}_{10}$ | `10.11545388` | `10.11545388` | `5.33e-15` | `10.1154539` |
| `(1.4)` | Linear `hyper-g(a=3)` shrinkage | `0.90785244` | `0.90785244` | `1.11e-16` | `0.9078524` |
| `(1.5)` | Linear `hyper-g/n(a=3)` $\ln\mathrm{BF}_{10}$ (exact) | `10.13657992` | `10.13657992` | `8.88e-15` | `10.1131846` *(Laplace)* |
| `(1.5)` | Linear `hyper-g/n(a=3)` shrinkage (exact) | `0.95207228` | `0.95207228` | `2.22e-16` | `0.9524381` *(Laplace)* |
| `(1.6)` | Linear `hyper-g-laplace(a=3)` $\ln\mathrm{BF}_{10}$ | `10.06527735` | `10.06527735` | `3.55e-15` | `10.0652774` |
| `(1.6)` | Linear `hyper-g-laplace(a=3)` shrinkage | `0.90971648` | `0.90971648` | `2.00e-15` | `0.9097165` |
| `(1.7)` | Linear `JZS` $\mathrm{SD}(\beta_1 \mid M, y) = \sqrt{\kappa} \mathrm{SE}$ | `0.16692079` | `0.16692079` | `2.78e-17` | — |
| `(1.7)` | Linear `BIC` $\mathrm{SD}(\beta_1 \mid M, y) = 1.0 \mathrm{SE}$ | `0.17417294` | `0.17417294` | `2.78e-17` | — |
| `(2.1)` | Logistic IRLS deviance ($k = 3$) | `58.95581598` | `58.95581598` | `7.11e-15` | — |
| `(2.4)` | Logistic `CCH(1,2,0)` $\ln m$ | `-33.22471509` | `-33.22471509` | `0.00e+00` | `-33.2247151` |
| `(2.4)` | Logistic `CCH(1,2,0)` shrinkage | `0.57345741` | `0.57345741` | `3.33e-16` | `0.5734574` |
| `(2.4)` | Logistic `Robust` $\ln m$ | `-35.11970735` | `-35.11970735` | `0.00e+00` | `-35.1197073` |
| `(2.4)` | Logistic `Robust` shrinkage | `0.94906347` | `0.94906347` | `0.00e+00` | `0.9490635` |
| `(2.5)` | Logistic `Beta-Prime` $\ln m$ | `-36.06562460` | `-36.06562460` | `7.11e-15` | `-36.0656246` |
| `(2.5)` | Logistic `Beta-Prime` shrinkage | `0.93751746` | `0.93751746` | `0.00e+00` | `0.9375175` |
| `(2.5)` | Logistic `Intrinsic` $\ln m$ | `-34.68206247` | `-34.68206247` | `0.00e+00` | `-34.6820625` |
| `(2.5)` | Logistic `Intrinsic` shrinkage | `0.94146934` | `0.94146934` | `0.00e+00` | `0.9420805` *(err `6.1e-4`)* |
| `(2.2)` | Logistic `g-prior(g=n)` $\ln m$ | `-35.68876145` | `-35.68876145` | `0.00e+00` | `-35.6887614` |
| `(2.2)` | Logistic `EB-local` ($Q/k > 1$) $\ln m$ | `-32.63935346` | `-32.63935346` | `0.00e+00` | `-32.6393535` |
| `(2.2)` | Logistic `EB-local` ($Q/k < 1$) continuous | `-34.83323747` | `-34.83323747` | `7.11e-15` | `-34.6602258` *(jump)* |
| `(2.2)` | Logistic `BIC` $\ln m$ | `-35.34594250` | `-35.34594250` | `0.00e+00` | `-35.3459425` |
| `(2.2)` | Logistic `AIC` $\ln m$ | `-32.47790799` | `-32.47790799` | `7.11e-15` | `-32.4779080` |
| `(2.4)` | Large $Q$ ($Q = 615$) `CCH(1,2,0)` $\ln m$ | `-1009.19165856` | `-1009.19165856` | `2.52e-11` | — |
| `(2.4)` | Large $Q$ ($Q = 615$) `Robust` $\ln m$ | `-1007.06707937` | `-1007.06707937` | `2.51e-11` | — |
| `(2.5)` | Large $Q$ ($Q = 615$) `Beta-Prime` $\ln m$ | `-1007.50926935` | `-1007.50926935` | `2.44e-11` | — |
| `(2.5)` | Large $Q$ ($Q = 615$) `Intrinsic` $\ln m$ | `-1006.87640620` | `-1006.87640620` | `2.51e-11` | — |
| `(3.1)` | Reversible $\mathrm{MC}^3$ $P(A_1 \mid y)$ vs. exact | `0.00819835` | `0.01025000` | `2.05e-03` | — |
| `(3.2)` | BMA `JZS` $\bar{\beta}_1$ | `0.75168567` | `0.75168567` | `0.00e+00` | `0.7516857` |
| `(3.2)` | BMA `JZS` total-variance $\mathrm{SD}(\beta_1 \mid y)$ | `0.16992406` | `0.16992406` | `0.00e+00` | `0.1699241` |
| `(3.3)` | Linear BMA Student $t$ CI $F_1(q_{0.975})$ | `0.97500000` | `0.97500000` | `4.79e-12` | — |
| `(3.3)` | Linear BMA spike-and-slab $F_3(q_{0.975})$ | `0.97500000` | `0.97500000` | `2.73e-14` | — |
| `(3.3)` | Logistic BMA Gaussian CI $F_1(q_{0.975})$ | `0.97500000` | `0.97500000` | `1.20e-13` | — |

---

## 6. Known Differences vs. `BAS 2.1.0` & `jaspRegression`

1. **Exact 1D quadrature for `hyper-g/n` vs. `BAS 2.1.0` Laplace approximation:** `BAS::bas.lm(..., prior = "hyper-g-n")` computes a Laplace approximation (`10.1131846`, error `2.34e-2` on $\ln\mathrm{BF}_{10}$, and `0.9524381`, error `3.66e-4` on shrinkage in the $n=50, k=3$ benchmark). `jaspBayesCore` integrates Eq. `(1.5)` directly via paired GK15 quadrature, matching 35-digit `mpmath` to `8.88e-15` ($\ln\mathrm{BF}_{10}$) and `2.22e-16` (shrinkage).
2. **Exact logistic `Intrinsic` posterior shrinkage vs. `BAS 2.1.0` approximation:** While `BAS::bas.glm(..., betaprior = intrinsic(n))` agrees on $\ln m$ to `4.6e-11`, its reported shrinkage (`0.9420805` vs. exact `0.94146934`) carries a `6.11e-4` discrepancy for $k \ge 2$. `jaspBayesCore` computes Eq. `(2.3)` and Eq. `(2.5)` directly in logit coordinates, matching 35-digit `mpmath` to `0.00e+00`.
3. **Continuous logistic `EB-local` at $Q / k \le 1$:** When $Q / k \le 1$ ($\hat{g} = 0$), `BAS 2.1.0` drops the $-\frac{Q}{2(1+\hat{g})}$ term and sets $\ln\mathrm{BF}_g = 0$, introducing a jump discontinuity of $+\frac{k}{2}$ at $Q / k = 1$ that can score noise models above the null model (`-34.6602` vs. null `-34.8379` on `x3`). `jaspBayesCore` evaluates Eq. `(2.2)` continuously at $\hat{g} = 0$ (`-34.83323747`), matching the $g \to 0^+$ limit of the fixed $g$ logistic marginal likelihood.
4. **Linear `BIC` / `AIC` log-marginal normalization constant:** `jaspBayesCore` reports $-\frac{n}{2}\ln(\mathrm{RSS}/n) - c_k$ rather than `BAS 2.1.0`'s $-\frac{n}{2}\ln(\mathrm{RSS}) - c_k$, differing by the model-independent constant $+\frac{n}{2}\ln n$; all Bayes factors $\ln\mathrm{BF}_{10}$, model probabilities, and BMA summaries agree to `1.42e-14`.
5. **Deterministic `rtsafe` BMA credible intervals vs. Monte Carlo `confint.coef.bas`:** `BAS 2.1.0` estimates BMA credible intervals by Monte Carlo simulation (`nsim = 10000`), introducing sampling jitter across runs. `jaspBayesCore` inverts Eq. `(3.3)` deterministically via safeguarded Newton-bisection to `1e-10` (verified to `<= 4.79e-12` CDF residual).
6. **Large $n$ / large $Q$ & extreme $R^2$ stability:** Cancellation-free logit `hyper-g` (Eq. `(1.4)`), multi-mode cubic anchors for bimodal `JZS` (Eq. `(1.3)`), exact unit incomplete-gamma + logit-space tCCH quadrature (Eq. `(2.4)`–`(2.5)`, avoiding overflow/underflow even at $n = 10^5$, $Q = 10^6$), SVD SE fallback for separated logistic fits, and exact connected-component heredity DP + strictly reversible $\mathrm{MC}^3$ with boundary self-loops eliminate silent overflow/reversibility bugs present in linear-scale or unguarded implementations.

---

## 7. References

- Bayarri, M. J., Berger, J. O., Forte, A., & García-Donato, G. (2012). Criteria for Bayesian model choice with application to variable selection. *The Annals of Statistics*, 40(3), 1550–1577.
- Castillo, I., Schmidt-Hieber, J., & van der Vaart, A. (2015). Bayesian linear regression with sparse priors. *The Annals of Statistics*, 43(5), 1986–2018.
- Clyde, M. A. (2024). *BAS: Bayesian Variable Selection and Model Averaging using Bayesian Adaptive Sampling* (R package version 2.1.0).
- Clyde, M. A., Ghosh, J., & Littman, M. L. (2011). Bayesian adaptive sampling for variable selection and model averaging. *Journal of Computational and Graphical Statistics*, 20(1), 80–101.
- Li, Y., & Clyde, M. A. (2018). Mixtures of $g$ priors in generalized linear models. *Journal of the American Statistical Association*, 113(524), 1828–1845.
- Liang, F., Paulo, R., Molina, G., Clyde, M. A., & Berger, J. O. (2008). Mixtures of $g$ priors for Bayesian variable selection. *Journal of the American Statistical Association*, 103(481), 410–423.
- Maruyama, Y., & George, E. I. (2011). Fully Bayes factors with a generalized $g$ prior. *The Annals of Statistics*, 39(5), 2740–2765.
- Rouder, J. N., & Morey, R. D. (2012). Default Bayes factors for model selection in regression. *Multivariate Behavioral Research*, 47(6), 877–903.
- Scott, J. G., & Berger, J. O. (2010). Bayes and empirical-Bayes multiplicity adjustment in the variable-selection problem. *The Annals of Statistics*, 38(5), 2587–2619.
- Wilson, M. A., Iversen, E. S., Clyde, M. A., Schmidler, S. C., & Schildkraut, J. M. (2010). Bayesian model search and multilevel inference for SNP association studies. *The Annals of Applied Statistics*, 4(3), 1342–1364.
- Womack, A. J., León-Novelo, L., & Casella, G. (2014). Inference from intrinsic Bayes' procedures under model selection and uncertainty. *Journal of the American Statistical Association*, 109(507), 1040–1053.
