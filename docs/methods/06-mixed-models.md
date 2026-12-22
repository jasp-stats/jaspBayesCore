# Chapter 06 — Bayesian Linear & Generalized Linear Mixed Models (`BLMM` / `BGLMM`)

| Field | Value |
|---|---|
| **Engine Module** | `crates/jaspbayes-core/src/mixed/{mod,families,transforms,model_spec,model,loo,diagnostics,postprocess}.rs` |
| **Reference R Packages** | `rstanarm` (`stan_lmer`, `stan_glmer`, `decov`, `VarCorr`, `ranef`), `brms`, `Stan`, `loo`, `posterior`, `stanova`, `emmeans`, `jaspMixedModels` |
| **Verification Script** | [`verify/verify_06_mixed_models.py`](verify/verify_06_mixed_models.py) (35-digit `mpmath` + end-to-end `jaspbayes_rs` BLMM/BGLMM + optional R `posterior`/`loo`) |
| **Anchor Validator** | [`check_method_tags.py`](check_method_tags.py) (`18/18` `@method:` anchors in `mixed/`) |
| **Tier 2 Analysis Cards** | `jasp-mixed-models/docs/methods/MixedModelsBLMM.md`, `MixedModelsBGLMM.md` |
| **Statistical Review** | *Drafted & machine-verified — awaiting expert sign-off (EJ / FB / DvR)* |

---

## 0. Model Specification, Contrasts, Autoscaled Priors & Random-Slope Pruning

### 0.1 Hierarchical Linear Predictor, Contrasts & Centering — Eq. `(0.1)`

**Code anchor:** `@method:mixed-compile-spec` (`mixed/model_spec.rs :: CompiledMixedModel::compile`).

For $N$ observations $y_i$ ($i = 1, \dots, N$), fixed-effect design rows $x_i \in \mathbb{R}^p$, and $G \ge 1$ compiled random-effect blocks ($g = 1, \dots, G$) with $J_g \in [2, N - 1]$ grouping levels, group index $j_g(i) \in \lbrace 0, \dots, J_g - 1 \rbrace$, and block dimension $q_g \ge 1$, the hierarchical linear predictor is:

```math
\eta_i = \gamma + x_{c,i}^\top \beta + \sum_{g=1}^{G} z_{g,i}^\top b_{g, j_g(i)},
\qquad
x_{c,i} = x_i - \bar{x},
\qquad
\alpha = \gamma - \bar{x}^\top \beta,
\tag{0.1}
```

where $\bar{x} = \frac{1}{N} \sum_{i=1}^N x_i$ when `include_intercept = true` (matching `rstanarm`'s internal `xbar` centering to decorrelate the intercept and slopes during HMC) and $\bar{x} = \mathbf{0}$, $\gamma \equiv 0$ when `include_intercept = false`. Uncentered fixed effects $[\alpha,\ \beta^\top]^\top$ are recovered draw-by-draw via $\alpha^{(s)} = \gamma^{(s)} - \bar{x}^\top \beta^{(s)}$.

- **Orthonormal sum-to-zero contrasts (`contr.bayes` subspace):** Every fixed factor with $a \ge 2$ levels is encoded onto the $(a - 1)$ dimensional sum-to-zero subspace via deterministic closed-form normalized Helmert contrasts $Q_a \in \mathbb{R}^{a \times (a-1)}$ (Chapter 03, Eq. `(0.1)`), satisfying $Q_a^\top Q_a = I_{a-1}$ and $\mathbf{1}_a^\top Q_a = \mathbf{0}_{a-1}^\top$. This spans the exact same orthonormal subspace as Rouder et al. (2012) and `stanova::contr.bayes` while avoiding platform-dependent eigensolver sign flips.
- **Continuous covariates & interactions:** Continuous predictors enter raw in $X$ (zero-variance columns are rejected); interactions form row-wise Kronecker (**Khatri–Rao**) products across term components. Caller-supplied factor level orders (`factor_levels`) are preserved without alphabetical re-sorting.

---

### 0.2 Autoscaled `rstanarm` Default Priors — Eq. `(0.2)`

Let $s_y = \max\bigl(\widehat{\mathrm{SD}}(y), 10^{-8}\bigr)$ (unbiased $N - 1$ sample SD) and $y_{\mathrm{scale}} = s_y$ for `Family::Gaussian` or $y_{\mathrm{scale}} = 1$ for all non-Gaussian families. For each fixed-effect column $x_j$ (rejecting constant or collinear columns with $\widehat{\mathrm{SD}}(x_j) \le 10^{-12}$), define $x_{\mathrm{scale}, j} = 1$ if $x_{i,j} \in \lbrace 0, 1 \rbrace$ for all $i$ and $x_{\mathrm{scale}, j} = \widehat{\mathrm{SD}}(x_j)$ otherwise. `CompiledMixedModel::compile` assigns the exact `rstanarm` (`autoscale = TRUE`) weakly informative prior hierarchy:

```math
\begin{aligned}
\gamma &\sim \mathcal{N}(\mu_\gamma,\ s_\gamma^2),
&
(\mu_\gamma, s_\gamma) &= \begin{cases}
(\bar{y},\ 2.5 s_y) & \text{Gaussian + Identity}, \\
(0,\ 2.5 s_y) & \text{Gaussian + non-Identity}, \\
(0,\ 2.5) & \text{all non-Gaussian families},
\end{cases} \\
\beta_j &\stackrel{\text{ind}}{\sim} \mathcal{N}\!\left(0,\ s_{\beta,j}^2\right),
&
s_{\beta,j} &= \frac{2.5\, y_{\mathrm{scale}}}{x_{\mathrm{scale}, j}}, \\
\phi_{\mathrm{aux}} &\sim \mathrm{Exponential}(\lambda_{\mathrm{aux}}),
&
\lambda_{\mathrm{aux}} &= \begin{cases}
1 / s_y & \text{Gaussian}, \\
1 & \text{NegativeBinomial, Gamma, InverseGaussian, Beta},
\end{cases}
\end{aligned}
\tag{0.2}
```

with $\phi_{\mathrm{aux}} = e^{u_{\mathrm{aux}}}$ guarded on $u_{\mathrm{aux}} \in [-40, 40]$, giving the unconstrained log-prior plus Jacobian $\ln p(u_{\mathrm{aux}}) = u_{\mathrm{aux}} - \lambda_{\mathrm{aux}} e^{u_{\mathrm{aux}}}$ (up to $\ln \lambda_{\mathrm{aux}}$). Every random-effect covariance block receives the default `rstanarm` prior `decov(regularization = 1, concentration = 1, shape = 1, scale = 1)` (Section 2).

---

### 0.3 Random-Slope Estimability Pruning, `||` Splitting & Flat Parameter Layout — Eq. `(0.3)`

**Code anchor:** `@method:mixed-prune-slopes` (`mixed/model_spec.rs :: is_random_slope_estimable`).

When `prune_inestimable_slopes = true` (default, matching `jaspMixedModels`'s `.mmModelFormula`), each candidate random slope term $t$ for grouping factor $g$ is admitted if and only if both estimability conditions hold:

1. **Within-group variation:** Every continuous component of $t$ must vary within at least one group ($\lvert v_{i} - v_{i'} \rvert > 10^{-12}$ for some $i, i'$ with $j_g(i) = j_g(i')$), and every categorical factor component must take at least two distinct levels within at least one group (excluding purely between-group predictors).
2. **Replication for purely categorical slopes:** If $t$ contains only categorical factors (no continuous component), at least one `(group, factor_cell)` combination must contain $> 1$ observation ($n_{j,c} > 1$), preventing exact confounding between the within-group categorical random slope and the residual variance.

Pruned slope labels are recorded per grouping factor in `pruned_slopes`. For each random-effect specification, correlated syntax (`|`, `correlated = true`) compiles to one $q_g \times q_g$ block, whereas uncorrelated syntax (`||`, `correlated = false`, $q_g > 1$) splits into $q_g$ independent 1D blocks ($q = 1$) tagged with the same `parent_spec_idx` so `VarCorr` and `ranef` reassemble them cleanly. The flat unconstrained parameter vector $\theta \in \mathbb{R}^D$ has deterministic layout:

```math
\theta = \Bigl[\gamma?,\ \beta_1,\dots,\beta_p,\ u_{\mathrm{aux}}?,\ \bigl(u_{\mathrm{hyp},g},\ z_{b,g}\bigr)_{g=1}^G\Bigr],
\qquad
D_{\mathrm{hyp}}(q) = \begin{cases}
1 & q = 1, \\
1 + (q - 1) + \dfrac{q(q-1)}{2} & q > 1,
\end{cases}
\tag{0.3}
```

where $z_{b,g} \in \mathbb{R}^{J_g q_g}$ are the non-centered standard-normal group coordinates (total dimension $D = \mathbf{1}_{\mathrm{int}} + p + \mathbf{1}_{\mathrm{aux}} + \sum_{g=1}^G (D_{\mathrm{hyp}}(q_g) + J_g q_g)$).

---

## 1. Exponential Families, Link Functions & Analytic Derivatives

### 1.1 Supported Family/Link Matrix, Inverse Links & Domain Guards — Eq. `(1.1)`

`jaspBayesCore` implements all 8 response families and 8 link functions exposed by `jaspMixedModels`:

| Family | Default Link | Allowed Links | Aux Parameter $\phi_{\mathrm{aux}}$ | `decov` Uses Aux | Response Domain Validation |
|---|---|---|---|---|---|
| `Gaussian` | `Identity` | `Identity`, `Log`, `Inverse` | Residual SD $\sigma > 0$ | Yes | Any finite $y \in \mathbb{R}$ |
| `Bernoulli` | `Logit` | `Logit`, `Probit`, `Cauchit`, `Cloglog`, `Log` | None | No ($\mathrm{disp} = 1$) | Binary $y \in \lbrace 0, 1 \rbrace$ with both 0s and 1s |
| `Binomial` | `Logit` | `Logit`, `Probit`, `Cauchit`, `Cloglog`, `Log` | None | No ($\mathrm{disp} = 1$) | Positive integer trials $n_i$; integer $k_i \in [0, n_i]$ or proportions $p_i \in [0, 1]$ with $\lvert p_i n_i - \mathrm{round}(p_i n_i) \rvert \le 10^{-3}$ |
| `Poisson` | `Log` | `Identity`, `Log`, `Sqrt` | None | No ($\mathrm{disp} = 1$) | Non-negative integers $y_i \in \mathbb{Z}_{\ge 0}$ |
| `NegativeBinomial` | `Log` | `Identity`, `Log`, `Sqrt` | Reciprocal dispersion $\phi > 0$ ($\mathrm{Var} = \mu + \mu^2/\phi$) | Yes | Non-negative integers $y_i \in \mathbb{Z}_{\ge 0}$ |
| `Gamma` | `Log` | `Identity`, `Log`, `Inverse` | Shape $\alpha > 0$ ($\mathrm{Var} = \mu^2/\alpha$) | Yes | Strictly positive $y_i > 0$ |
| `InverseGaussian` | `Log` | `Identity`, `Log`, `Inverse` | Shape $\lambda > 0$ ($\mathrm{Var} = \mu^3/\lambda$) | Yes | Strictly positive $y_i > 0$ |
| `Beta` | `Logit` | `Logit`, `Probit`, `Cauchit`, `Cloglog` | Precision $\phi > 0$ ($a = \mu\phi$, $b = (1-\mu)\phi$) | Yes | Strictly open interval $y_i \in (0, 1)$ |

The 8 inverse links $\mu = g^{-1}(\eta)$ and derivatives $d\mu/d\eta$ are:

```math
\begin{aligned}
\text{Identity:}\ &\mu = \eta,\ \tfrac{d\mu}{d\eta} = 1; &
\text{Log:}\ &\mu = e^\eta,\ \tfrac{d\mu}{d\eta} = \mu; \\
\text{Inverse:}\ &\mu = \eta^{-1},\ \tfrac{d\mu}{d\eta} = -\mu^2; &
\text{Sqrt:}\ &\mu = \eta^2,\ \tfrac{d\mu}{d\eta} = 2\eta; \\
\text{Logit:}\ &\mu = \sigma(\eta) = (1+e^{-\eta})^{-1},\ \tfrac{d\mu}{d\eta} = \mu(1-\mu); &
\text{Probit:}\ &\mu = \Phi(\eta),\ \tfrac{d\mu}{d\eta} = \varphi(\eta); \\
\text{Cauchit:}\ &\mu = \tfrac{1}{2} + \tfrac{1}{\pi}\arctan(\eta),\ \tfrac{d\mu}{d\eta} = \tfrac{1}{\pi(1+\eta^2)}; &
\text{Cloglog:}\ &\mu = 1 - e^{-e^\eta},\ \tfrac{d\mu}{d\eta} = e^\eta e^{-e^\eta}.
\end{aligned}
\tag{1.1}
```

Domain guards reject out-of-range proposals cleanly during HMC leapfrog integration (`None` $\to$ recoverable `MixedEvalError::DomainError`):
- **Positive-mean links (`eval_pos_link`):** `Log` requires $\lvert \eta \rvert \le 300$; `Identity`, `Inverse`, and `Sqrt` require $\eta > 0$ (for Gaussian `Inverse`, $\lvert \eta \rvert \ge 10^{-12}$).
- **Unit-interval links (`eval_prob_link`):** `Cauchit` evaluates the tail via $\arctan(1/\lvert \eta \rvert)/\pi$ whenever $\lvert \eta \rvert > 1$ to preserve precision in both tails; `Cloglog` requires $\eta \le 36$ (avoiding $e^{-e^\eta} \to 0$ underflow) and computes $\mu = -\mathrm{expm1}(-e^\eta)$; `Log` on $(0, 1)$ requires $\eta < 0$ with $1 - \mu = -\mathrm{expm1}(\eta)$.

---

### 1.2 Pointwise Log-Likelihoods & Analytic Partial Derivatives — Eq. `(1.2)`

**Code anchor:** `@method:mixed-eval-obs` (`mixed/families.rs :: eval_obs`).

For a single observation $(y, n, \eta, \phi_{\mathrm{aux}})$ with finite $\eta$ and $\phi_{\mathrm{aux}} > 0$ (when `family.has_aux()`), `eval_obs` returns exact pointwise $(\ell, \partial \ell/\partial \eta, \partial \ell/\partial \phi_{\mathrm{aux}})$:

```math
\begin{aligned}
\text{Gaussian}(\sigma):\quad
&\ell = -\tfrac{1}{2}\ln(2\pi) - \ln\sigma - \tfrac{(y-\mu)^2}{2\sigma^2},
\quad
\tfrac{\partial\ell}{\partial\eta} = \tfrac{y-\mu}{\sigma^2}\tfrac{d\mu}{d\eta},
\quad
\tfrac{\partial\ell}{\partial\sigma} = -\tfrac{1}{\sigma} + \tfrac{(y-\mu)^2}{\sigma^3}. \\[4pt]
\text{Poisson}:\quad
&\ell = y\ln\mu - \mu - \ln\Gamma(y+1),
\quad
\tfrac{\partial\ell}{\partial\eta} = \bigl(\tfrac{y}{\mu} - 1\bigr)\tfrac{d\mu}{d\eta}\ \ (y - \mu\ \text{for Log}). \\[4pt]
\text{NB2}(\phi):\quad
&\ell = \ln\Gamma(y+\phi) - \ln\Gamma(\phi) - \ln\Gamma(y+1) + \phi\ln p + y\ln q,
\quad p = \tfrac{\phi}{\phi+\mu},\ q = \tfrac{\mu}{\phi+\mu}, \\
&\tfrac{\partial\ell}{\partial\eta} = \tfrac{\phi(y-\mu)}{\mu(\phi+\mu)}\tfrac{d\mu}{d\eta},
\quad
\tfrac{\partial\ell}{\partial\phi} = \psi(y+\phi) - \psi(\phi) + \ln p + \tfrac{\mu - y}{\phi+\mu}. \\[4pt]
\text{Gamma}(\alpha):\quad
&\ell = \alpha(\ln\alpha - \ln\mu) - \ln\Gamma(\alpha) + (\alpha-1)\ln y - \tfrac{\alpha y}{\mu}, \\
&\tfrac{\partial\ell}{\partial\eta} = \tfrac{\alpha(y-\mu)}{\mu^2}\tfrac{d\mu}{d\eta},
\quad
\tfrac{\partial\ell}{\partial\alpha} = \ln\alpha - \ln\mu + 1 - \psi(\alpha) + \ln y - \tfrac{y}{\mu}. \\[4pt]
\text{InvGauss}(\lambda):\quad
&\ell = \tfrac{1}{2}\bigl(\ln\lambda - \ln(2\pi) - 3\ln y\bigr) - \tfrac{\lambda(y-\mu)^2}{2\mu^2 y}, \\
&\tfrac{\partial\ell}{\partial\eta} = \tfrac{\lambda(y-\mu)}{\mu^3}\tfrac{d\mu}{d\eta},
\quad
\tfrac{\partial\ell}{\partial\lambda} = \tfrac{1}{2\lambda} - \tfrac{(y-\mu)^2}{2\mu^2 y}. \\[4pt]
\text{Beta}(\phi):\quad
&a = \mu\phi,\ b = (1-\mu)\phi\ \ (a, b > 10^{-12}), \\
&\ell = \ln\Gamma(\phi) - \ln\Gamma(a) - \ln\Gamma(b) + (a-1)\ln y + (b-1)\ln(1-y), \\
&\tfrac{\partial\ell}{\partial\eta} = \phi\bigl(\ln y - \ln(1-y) - \psi(a) + \psi(b)\bigr)\tfrac{d\mu}{d\eta}, \\
&\tfrac{\partial\ell}{\partial\phi} = \psi(\phi) - \mu\psi(a) - (1-\mu)\psi(b) + \mu\ln y + (1-\mu)\ln(1-y).
\end{aligned}
\tag{1.2}
```

In `NegativeBinomial`, catastrophic cancellation is eliminated in both $\ln p$ and $\ln q$ via $\ln p = -\ln(1 + \mu/\phi)$ when $\mu < \phi$ (else $\ln(\phi/(\phi+\mu))$) and $\ln q = -\ln(1 + \phi/\mu)$ when $\phi < \mu$ (else $\ln(\mu/(\phi+\mu))$), and the derivative uses the exact cancellation-free algebraic identity $1 - (y+\phi)/(\phi+\mu) = (\mu - y)/(\phi+\mu)$.

---

### 1.3 Tail-Stable Bernoulli & Binomial Evaluators — Eq. `(1.3)`

**Code anchor:** `@method:mixed-eval-binomial` (`mixed/families.rs :: eval_binomial_obs`).

`Bernoulli` delegates directly to `eval_binomial_obs` with $n = 1, \ln\binom{1}{k} = 0$, while `Binomial` adds $\ln\binom{n}{k} = \ln\Gamma(n+1) - \ln\Gamma(k+1) - \ln\Gamma(n-k+1)$:

```math
\begin{aligned}
\text{Logit}:\quad
&\ell = \ln\binom{n}{k} + k\eta - n\,\mathrm{softplus}(\eta),
\qquad
\tfrac{\partial\ell}{\partial\eta} = k - n\,\sigma(\eta). \\[4pt]
\text{Probit}:\quad
&\ell = \ln\binom{n}{k} + k\ln\Phi(\eta) + (n-k)\ln\Phi(-\eta),
\qquad
\tfrac{\partial\ell}{\partial\eta} = k\,M(\eta) - (n-k)\,M(-\eta), \\[2pt]
&M(x) = \frac{\varphi(x)}{\Phi(x)} = \begin{cases}
\exp\bigl(\ln\varphi(x) - \mathrm{log\_ndtr}(x)\bigr) & x \ge -35, \\[4pt]
\dfrac{-x}{1 - x^{-2}\bigl(1 - x^{-2}(3 - x^{-2}(15 - 105 x^{-2}))\bigr)} & x < -35.
\end{cases} \\[6pt]
\text{Cloglog}\ (\eta \le 36,\ e = e^\eta):\quad
&\ln p = \begin{cases}
\eta - \tfrac{1}{2}e + \tfrac{1}{24}e^2 & e < 10^{-7}, \\
\ln\bigl(-\mathrm{expm1}(-e)\bigr) & e \ge 10^{-7},
\end{cases}
\qquad
\frac{e}{e^e - 1} = \begin{cases}
1 - \tfrac{1}{2}e + \tfrac{1}{12}e^2 & e < 10^{-7}, \\
e / \mathrm{expm1}(e) & e \ge 10^{-7},
\end{cases} \\
&\ell = \ln\binom{n}{k} + k\ln p - (n-k)e,
\qquad
\tfrac{\partial\ell}{\partial\eta} = k\frac{e}{e^e - 1} - (n-k)e.
\end{aligned}
\tag{1.3}
```

For `Cauchit` and `Log`, `eval_binomial_obs` uses the tail-stable $(\mu, 1-\mu, d\mu/d\eta)$ triple from `eval_prob_link`, skipping zero-count terms ($k = 0$ or $n - k = 0$) to avoid $0 \cdot (-\infty)$.

---

## 2. Stan `decov()` Covariance Parameterization, Jacobians & Exact Reverse-Mode VJPs

### 2.1 Stick-Breaking Simplex Transform & Dirichlet Identity — Eq. `(2.1)`

**Code anchor:** `@method:mixed-simplex-transform` (`mixed/transforms.rs :: simplex_forward`).

To map $y \in \mathbb{R}^{q-1}$ bijectively onto the unit simplex $\pi \in \Delta^{q-1}$ ($q \ge 2$) under Stan's stick-breaking transform with symmetric prior $\pi \sim \mathrm{Dirichlet}(c, \dots, c)$, set $r_0 = 1$ and for $k = 0, \dots, q - 2$:

```math
\begin{aligned}
\delta_k &= y_k - \ln(q - 1 - k), &
z_k &= \sigma(\delta_k), &
1 - z_k &= \sigma(-\delta_k), \\
\pi_k &= r_k z_k, &
r_{k+1} &= r_k (1 - z_k), &
\pi_{q-1} &= r_{q-1}.
\end{aligned}
```

Because $\pi_i = z_i \prod_{k < i}(1 - z_k)$ (with $z_{q-1} \equiv 1$), summing logarithms across all $q$ components yields the exact cancellation-free algebraic identity $\sum_{i=0}^{q-1}\ln\pi_i \equiv \sum_{k=0}^{q-2}\bigl[\ln z_k + (q - 1 - k)\ln(1 - z_k)\bigr] \equiv \ln\lvert\det J_{\mathrm{simplex}}\rvert$. Consequently, the combined log-Jacobian plus symmetric $\mathrm{Dirichlet}(c)$ log-prior simplifies without ever evaluating $\ln\pi_i$ or dividing by $\pi_i$:

```math
\begin{aligned}
\ln\lvert\det J_{\mathrm{simplex}}\rvert + \ln\mathrm{Dirichlet}(\pi \mid c)
&= c \sum_{k=0}^{q-2}\Bigl[\ln z_k + (q - 1 - k)\ln(1 - z_k)\Bigr] + \text{const}, \\[4pt]
s_{q-1} = \bar{\pi}_{q-1},
\qquad
\bar{z}_k = r_k(\bar{\pi}_k - s_{k+1}),
&\qquad
s_k = z_k \bar{\pi}_k + (1 - z_k) s_{k+1}, \\[4pt]
\frac{\partial}{\partial y_k}\bigl[\mathcal{L}(\pi) + c\ln\lvert\det J_{\mathrm{simplex}}\rvert\bigr]
&= \bar{z}_k\, z_k (1 - z_k) + c\bigl((1 - z_k) - (q - 1 - k) z_k\bigr).
\end{aligned}
\tag{2.1}
```

Both $\ln z_k$ and $\ln(1 - z_k)$ are evaluated in two-branch log1p form (`-ln1p(exp(-delta))` vs `delta - ln1p(exp(delta))`) so extreme shifts never underflow or produce `NaN`.

---

### 2.2 CPC $\tanh$ Correlation Cholesky Transform & `LKJCholesky` Combined Weight — Eq. `(2.2)`

**Code anchor:** `@method:mixed-corr-cholesky` (`mixed/transforms.rs :: corr_cholesky_forward`).

For a $q \times q$ correlation Cholesky factor $L_R$ ($L_R L_R^\top = R$, unit Euclidean row norms), Stan's `cholesky_corr_constrain` maps $m = q(q-1)/2$ unconstrained canonical partial correlations $u_{ij} \in \mathbb{R}$ ($1 \le i < q$, $0 \le j < i$) via $z_{ij} = \tanh(u_{ij})$ with $(L_R)_{0,0} = 1$, $s_{i,0} = 1$, and:

```math
\begin{aligned}
\ln(1 - z_{ij}^2) &= -2\Bigl(\lvert u_{ij} \rvert + \ln\bigl(1 + e^{-2\lvert u_{ij} \rvert}\bigr) - \ln 2\Bigr), &
(L_R)_{i,j} &= z_{ij}\sqrt{s_{i,j}}, \\
s_{i, j+1} &= s_{i,j}(1 - z_{ij}^2), &
(L_R)_{i,i} &= \sqrt{s_{i,i}}.
\end{aligned}
```

Summing the transform log-Jacobian weight $1 + \frac{i - 1 - j}{2}$ on $\ln(1 - z_{ij}^2)$ with the $\mathrm{LKJCholesky}(\eta)$ prior density $\sum_{i=1}^{q-1} (q - 1 - i + 2\eta - 2)\ln (L_R)_{i,i}$ (since $\ln(L_R)_{i,i} = \frac{1}{2}\sum_{j < i}\ln(1 - z_{ij}^2)$) cancels the row index $i$ identically into a single combined weight $w_{ij}$:

```math
\begin{aligned}
\ln\lvert\det J_{\mathrm{corr}}\rvert + \ln\mathrm{LKJCholesky}(L_R \mid \eta)
&= \sum_{i=1}^{q-1}\sum_{j=0}^{i-1} w_{ij}\,\ln(1 - z_{ij}^2) + \text{const},
\qquad
w_{ij} = \frac{q - j + 2\eta - 2}{2}, \\[6pt]
\bar{s}_{i,i} = \frac{(\bar{L}_R)_{i,i}}{2(L_R)_{i,i}},
\qquad
\bar{z}_{ij} &= (\bar{L}_R)_{i,j}\sqrt{s_{i,j}} - 2\bar{s}_{i,j+1}\,s_{i,j}\,z_{ij}, \\
\bar{s}_{i,j} &= \bar{s}_{i,j+1}(1 - z_{ij}^2) + \frac{(\bar{L}_R)_{i,j}\,z_{ij}}{2\sqrt{s_{i,j}}}, \\
\frac{\partial}{\partial u_{ij}}\bigl[\mathcal{L}(L_R) + \ln p(u)\bigr]
&= \bar{z}_{ij}(1 - z_{ij}^2) - 2 w_{ij} z_{ij}.
\end{aligned}
\tag{2.2}
```

The reverse pass `corr_cholesky_backward` evaluates exact gradients for all $q(q-1)/2$ unconstrained coordinates in $O(q^2)$ time with zero matrix inversions.

---

### 2.3 Full `decov` Block Scale Matrix, Non-Centered Random Effects & VJP — Eqs. `(2.3)`–`(2.4)`

**Code anchors:** `@method:mixed-decov-prior` (`mixed/transforms.rs :: decov_forward`), `@method:mixed-decov-vjp` (`mixed/transforms.rs :: decov_backward`).

Matching `rstanarm::decov(regularization, concentration, shape, scale)` (`regularization` $=\eta$, `concentration` $= c$, Gamma `shape` $= \alpha_\tau$, Gamma `scale` $= \beta_\tau$), the unconstrained hyperparameter vector $u = [u_\tau,\ y_{\mathrm{simplex}},\ u_{\mathrm{corr}}]$ ($u_\tau \in [-50, 50]$) maps via $\tau = e^{u_\tau} \sim \mathrm{Gamma}(\alpha_\tau, \beta_\tau)$ (unconstrained log-prior + Jacobian $\alpha_\tau u_\tau - \tau / \beta_\tau$) to the lower-triangular scale Cholesky factor $\Theta_L \in \mathbb{R}^{q \times q}$ and non-centered group effects $b_{g,j}$:

```math
\begin{aligned}
s_{\mathrm{rel}, i} &= \tau\sqrt{q\,\pi_i},
\qquad
(\Theta_L)_{i,j} = \mathrm{disp}\cdot s_{\mathrm{rel}, i}\, (L_R)_{i,j} \quad (0 \le j \le i < q), \\[4pt]
b_{g,j} &= \Theta_{L,g}\, z_{g,j},
\qquad
z_{g,j} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, I_{q_g}),
\qquad
\Sigma_g = \Theta_{L,g}\Theta_{L,g}^\top,
\end{aligned}
\tag{2.3}
```

where $\mathrm{disp} = \phi_{\mathrm{aux}}$ if `family.decov_uses_aux()` else $1$ (matching `rstanarm`'s `continuous.stan` / `count.stan` vs `bernoulli.stan` / `binomial.stan`). For $q = 1$, $\pi_0 = 1$, $L_R = [1]$, and $\Theta_L = [\mathrm{disp}\cdot \tau]$. Any block with $\pi_i \le 10^{-300}$ or $(L_R)_{ii} \le 10^{-300}$ returns `None` (recoverable HMC rejection).

Given upstream lower-triangular sensitivity $\bar{\Theta}_L = \partial \mathcal{L}/\partial \Theta_L$ accumulated from $\bar{\Theta}_L = \sum_{j=0}^{J_g-1} \bar{b}_{g,j} z_{g,j}^\top$, `decov_backward` computes the exact reverse-mode VJP:

```math
\begin{aligned}
d_i &= \sum_{j=0}^{i} (\bar{\Theta}_L)_{i,j} (L_R)_{i,j},
\qquad
\rho_i = \mathrm{disp}\cdot s_{\mathrm{rel},i},
\qquad
(\bar{L}_R)_{i,j} = (\bar{\Theta}_L)_{i,j}\,\rho_i, \\[4pt]
\bar{\mathrm{disp}} &= \sum_{i=0}^{q-1} d_i\, s_{\mathrm{rel},i},
\qquad
\bar{u}_\tau = \alpha_\tau - \frac{\tau}{\beta_\tau} + \sum_{i=0}^{q-1} d_i\,\rho_i,
\qquad
\bar{\pi}_i = \frac{d_i\,\rho_i}{2\pi_i},
\end{aligned}
\tag{2.4}
```

before propagating $\bar{\pi}$ through `simplex_backward` (Eq. `(2.1)`) and $\bar{L}_R$ through `corr_cholesky_backward` (Eq. `(2.2)`).

---

## 3. Analytic Log-Posterior, Exact TSQR Collapse & Parallel NUTS Sampling

### 3.1 Exact Blocked Householder TSQR Sufficient-Statistic Reduction — Eq. `(3.1)`

**Code anchor:** `@method:mixed-gaussian-tsqr` (`mixed/model.rs :: GaussianQrSufficient::try_build`).

For `Family::Gaussian` with `Link::Identity`, let $K = \mathbf{1}_{\mathrm{int}} + p + \sum_{g=1}^G J_g q_g$ be the total number of linear predictors (fixed + random). Whenever $0 < K \le 256$, $N > 4(K + 1)$, and $2 K^2 \le N(1 + p + \sum_g q_g)$, `GaussianQrSufficient::try_build` computes an exact **parallel blocked Householder Tall-Skinny QR (TSQR)** reduction once before MCMC sampling begins.

Rows are partitioned into chunks of size $\max\bigl(4(K+1), 2048\bigr)$, $y$ is shifted by $y_{\mathrm{shift}} = \bar{y}$ whenever an intercept is present (preventing floating-point reflector loss on shifted responses such as $y \sim 10^6 + \varepsilon$), each chunk forms its local Householder $R$ factor in parallel via Rayon, and pairwise tree reduction merges them into a single $(K+1)\times(K+1)$ upper-triangular factor $R$ of $[A, y - y_{\mathrm{shift}}\mathbf{1}]$ partitioned into upper-triangular $R_{11} \in \mathbb{R}^{K \times K}$, vector $r_{12} \in \mathbb{R}^K$, and scalar $r_{22} \in \mathbb{R}$. For any parameter vector $w = [\gamma - y_{\mathrm{shift}}?, \beta, b_1, \dots, b_G]^\top$:

```math
u = r_{12} - R_{11} w,
\qquad
\mathrm{RSS}(w) = \lVert u \rVert_2^2 + r_{22}^2,
\qquad
\nabla_w \ln p(y \mid w, \sigma) = \frac{1}{\sigma^2} R_{11}^\top u.
\tag{3.1}
```

Because $r_{22}^2 \ge 0$ is squared explicitly and $\lVert u \rVert_2^2$ is a sum of squares, $\mathrm{RSS}(w)$ is **strictly non-negative with zero catastrophic cancellation** and reduces every NUTS leapfrog step from $O(N)$ to **$O(K^2)$** while preserving exact IEEE-754 log-posterior and gradient values.

---

### 3.2 Full Unconstrained Log-Posterior & Reverse-Mode Gradient — Eq. `(3.2)`

**Code anchor:** `@method:mixed-logp-and-grad` (`mixed/model.rs :: MixedLogDensity::logp_and_grad`).

Combining fixed priors (Eq. `(0.2)`), auxiliary prior + Jacobian, all `decov` blocks (Eq. `(2.3)`), non-centered standard normals $z_{g,j}$, and the likelihood gives the exact unconstrained log-posterior:

```math
\begin{aligned}
\ln p(\theta \mid y)
&= -\frac{(\gamma - \mu_\gamma)^2}{2 s_\gamma^2}
   - \sum_{j=1}^p \frac{\beta_j^2}{2 s_{\beta,j}^2}
   + \mathbf{1}_{\mathrm{aux}}\bigl(u_{\mathrm{aux}} - \lambda_{\mathrm{aux}} e^{u_{\mathrm{aux}}}\bigr) \\
&\quad + \sum_{g=1}^{G}\left(\ln p_{\mathrm{decov}}(u_{\mathrm{hyp},g}) - \frac{1}{2}\lVert z_{b,g} \rVert_2^2\right)
   + \sum_{i=1}^{N} \ell_i\bigl(\eta_i(\theta),\ \phi_{\mathrm{aux}}\bigr).
\end{aligned}
\tag{3.2}
```

- **Gaussian TSQR fast path:** Evaluates $\sum_i \ell_i = -\frac{N}{2}\ln(2\pi) - N\ln\sigma - \frac{1}{2\sigma^2}\mathrm{RSS}(w)$ and $\partial \ell / \partial \sigma = -N/\sigma + \mathrm{RSS}(w)/\sigma^3$ in $O(K^2)$ via Eq. `(3.1)`.
- **General sparse $O(N)$ path:** All non-Gaussian families, non-Identity Gaussian links, and large $K$ Gaussian models accumulate $\eta_i$ sparsely over each block's $q_g$ columns (never materializing an $N \times J_g q_g$ matrix), call `eval_obs`, and scatter $\bar{b}_{g, j_g(i)} \mathrel{+}= z_{g,i} (\partial \ell_i / \partial \eta_i)$.
- **Backward VJP & `log_aux` chain rule:** Propagates $\bar{b}_{g,j}$ to $\bar{z}_{g,j} \mathrel{+}= \Theta_{L,g}^\top \bar{b}_{g,j}$ and $\bar{\Theta}_{L,g} = \sum_j \bar{b}_{g,j} z_{g,j}^\top$, calls `decov_backward` (adding $\bar{\mathrm{disp}}$ into $\bar{\phi}_{\mathrm{aux}}$ when `family.decov_uses_aux()`), and completes the unconstrained `log_aux` gradient via $\partial \ln p / \partial u_{\mathrm{aux}} = \phi_{\mathrm{aux}} \bar{\phi}_{\mathrm{aux}} + 1$. Any non-finite parameter, log-density, or gradient returns recoverable `MixedEvalError::DomainError`.

---

### 3.3 Domain-Safe Initialization & Parallel `nuts-rs` Adaptation — Eq. `(3.3)`

**Code anchors:** `@method:mixed-safe-init` (`mixed/model.rs :: build_safe_init`), `@method:mixed-nuts-sample` (`mixed/model.rs :: run_single_chain`).

Each chain draws a deterministic SplitMix-derived seed from `(config.seed, chain_id)` and constructs a finite-gradient starting vector $\theta^{(0)}$ around a family-aware empirical base point:

```math
\begin{aligned}
\gamma_{\mathrm{base}} &= g(\hat{\mu}_0),
\qquad
\hat{\mu}_0 = \begin{cases}
\mathrm{clamp}\bigl(\sum y_i / \sum n_i,\ 0.05,\ 0.95\bigr) & \text{Binomial}, \\
\mathrm{clamp}(\bar{y},\ 0.05,\ 0.95) & \text{Bernoulli, Beta}, \\
\max(\bar{y},\ 0.1) & \text{Poisson, NB2, Gamma, InvGauss, Gaussian non-Id}, \\
\bar{y} & \text{Gaussian + Identity},
\end{cases} \\[4pt]
u_{\mathrm{aux},\mathrm{base}} &= \begin{cases}
\mathrm{clamp}(\ln s_y,\ -20,\ 20) & \text{Gaussian}, \\
0 & \text{other aux families},
\end{cases}
\qquad
u_{\tau,\mathrm{base},g} = -0.7,
\end{aligned}
\tag{3.3}
```

with $\gamma_{\mathrm{base}}$ further capped at $\min(\gamma_{\mathrm{base}}, -0.35)$ for Bernoulli/Binomial `Log` links. Fixed-slope jitter scales inversely as $10 / \max_i \lvert x_{c,ij} \rvert$ whenever $\max_i \lvert x_{c,ij} \rvert > 10$ so huge covariate scales never overflow $\eta_i$; uniform jitter in $[-s, +s]$ is attempted across $s \in \lbrace 0.15, 0.05, 0.01, 0.0 \rbrace$ until `logp_and_grad` succeeds.

Chains run in parallel via Rayon using `nuts-rs` v0.19 with configurable `warmup` (default `2000`), `iter` (default `4000`), `adapt_delta` (default `0.80`), and `max_treedepth` (default `10`). Mass-matrix adaptation selects **`LowRankNutsSettings`** whenever `use_low_rank_mass_matrix = true` and $3 \le D \le 128$ (capturing posterior correlations for higher ESS per gradient evaluation) and falls back to **`DiagNutsSettings`** when $D < 3$ or $D > 128$ (avoiding $O(D \cdot \mathrm{rank})$ overhead and rank-starved warmup windows on high-dimensional crossed models).

---

## 4. Streaming WAIC & Pareto-Smoothed Importance Sampling LOO (PSIS-LOO)

### 4.1 Zero-Matrix Single-Pass Streaming WAIC — Eq. `(4.1)`

**Code anchor:** `@method:mixed-streaming-loo` (`mixed/loo.rs :: compute_waic_and_loo_streaming`).

Rather than allocating an $S \times N$ pointwise log-likelihood matrix (gigabytes at $N \ge 10^5$), `compute_waic_and_loo_streaming` retains only compact decoded parameters (`DecodedDrawParams`), transposes fixed slopes into $p \times S$ column-major buffers, caches flattened random-effect draws up to a strict **`<= 32 MiB`** budget (`4,000,000` `f64` elements, falling back to zero-extra-RAM draw lookup for huge group counts), and precomputes Gaussian+Identity per-draw constants $\bigl(-\frac{1}{2}\ln(2\pi) - \ln\sigma^{(s)},\ -\frac{1}{2(\sigma^{(s)})^2}\bigr)$.

Observations are processed in parallel Rayon chunks of **`CHUNK = 512`**, computing each observation's $S$ log-likelihoods $\ell_{s,i}$ into reusable per-thread scratch buffers and accumulating WAIC (Gelman, Hwang, & Vehtari, 2014):

```math
\begin{aligned}
\mathrm{lppd}_i &= \mathrm{logsumexp}_{s=1}^S(\ell_{s,i}) - \ln S,
\qquad
p_{\mathrm{waic},i} = \frac{1}{S - 1}\sum_{s=1}^S (\ell_{s,i} - \bar{\ell}_i)^2,
\qquad
\widehat{\mathrm{elpd}}_{\mathrm{waic},i} = \mathrm{lppd}_i - p_{\mathrm{waic},i}, \\[4pt]
\widehat{\mathrm{elpd}}_{\mathrm{waic}} &= \sum_{i=1}^N \widehat{\mathrm{elpd}}_{\mathrm{waic},i},
\qquad
\mathrm{WAIC} = -2\,\widehat{\mathrm{elpd}}_{\mathrm{waic}},
\qquad
\mathrm{SE}(\mathrm{WAIC}) = 2\sqrt{N\,\widehat{\mathrm{Var}}_i\bigl(\widehat{\mathrm{elpd}}_{\mathrm{waic},i}\bigr)},
\end{aligned}
\tag{4.1}
```

reporting `n_bad_waic` $= \sum_{i=1}^N \mathbf{1}[p_{\mathrm{waic},i} > 0.4]$.

---

### 4.2 PSIS-LOO Tail Isolation & Smoothed Importance Weights — Eq. `(4.2)`

Following Vehtari, Gelman, & Gabry (2017) and Vehtari et al. (2024) (with relative effective sample size $r_{\mathrm{eff}} = 1.0$), each observation shifts its raw log importance ratios $w_{s,i} = -\ell_{s,i} - \max_{s'}(-\ell_{s',i}) \le 0$ and isolates the top $M = \max\bigl(5, \min(\lfloor S/5 \rfloor, \lceil 3\sqrt{S} \rceil)\bigr)$ tail weights in **$O(S + M\log M)$** time using `select_nth_unstable_by` at index $S - M - 1$ followed by sorting only the $M$ tail indices.

Let $w_{\mathrm{cut}} = w_{(S-M), i}$ (returning $\hat{k}_i = 0$ immediately if $\lvert w_{\mathrm{cut}} \rvert < 10^{-12}$, i.e., constant top weights). Tail exceedances on the shifted $e^0 = 1$ scale are $x_j = e^{w_{\mathrm{cut}}} \mathrm{expm1}(w_{(S-M+j),i} - w_{\mathrm{cut}})$ when $w_{(S-M+j),i} - w_{\mathrm{cut}} \le 500$ and $w_{\mathrm{cut}} > -500$ (falling back to $e^{w_{(S-M+j),i}} - e^{w_{\mathrm{cut}}}$ otherwise so huge spreads never overflow). Fitting $(\hat{k}_i, \hat{\sigma}_i)$ via Eq. `(4.3)`, the top $M$ log-weights are replaced by expected GPD order statistics truncated at the raw maximum $0.0$:

```math
\begin{aligned}
q_j &= F_{\mathrm{GPD}}^{-1}\!\left(\frac{j - 0.5}{M};\, \hat{k}_i, \hat{\sigma}_i\right) = \begin{cases}
-\hat{\sigma}_i \ln\!\bigl(1 - \frac{j-0.5}{M}\bigr) & \lvert \hat{k}_i \rvert < 10^{-7}, \\[4pt]
\dfrac{\hat{\sigma}_i}{\hat{k}_i}\Bigl[\bigl(1 - \frac{j-0.5}{M}\bigr)^{-\hat{k}_i} - 1\Bigr] & \lvert \hat{k}_i \rvert \ge 10^{-7},
\end{cases} \\[6pt]
\tilde{w}_{(S-M+j), i} &= \min\!\Bigl(0,\ \mathrm{logaddexp}\bigl(w_{\mathrm{cut}},\ \ln q_j\bigr)\Bigr) \qquad (j = 1, \dots, M), \\[4pt]
\widehat{\mathrm{elpd}}_{\mathrm{loo},i} &= \mathrm{logsumexp}_{s=1}^S(\tilde{w}_{s,i} + \ell_{s,i}) - \mathrm{logsumexp}_{s=1}^S(\tilde{w}_{s,i}), \\[4pt]
\widehat{\mathrm{elpd}}_{\mathrm{loo}} &= \sum_{i=1}^N \widehat{\mathrm{elpd}}_{\mathrm{loo},i},
\quad
p_{\mathrm{loo}} = \sum_{i=1}^N \mathrm{lppd}_i - \widehat{\mathrm{elpd}}_{\mathrm{loo}},
\quad
\mathrm{LOOIC} = -2\,\widehat{\mathrm{elpd}}_{\mathrm{loo}},
\quad
\mathrm{SE}(\mathrm{LOOIC}) = 2\sqrt{N\,\widehat{\mathrm{Var}}_i\bigl(\widehat{\mathrm{elpd}}_{\mathrm{loo},i}\bigr)},
\end{aligned}
\tag{4.2}
```

reporting per-observation Pareto shapes $\hat{k}_i$ and diagnostic warning count `n_bad_loo` $= \sum_{i=1}^N \mathbf{1}[\hat{k}_i > 0.7]$.

---

### 4.3 Zhang & Stephens (2009) Empirical Bayes GPD Fit — Eq. `(4.3)`

**Code anchor:** `@method:mixed-psis-gpd` (`mixed/loo.rs :: gpdfit_zhang_stephens`).

Matching `loo:::gpdfit` on sorted exceedances $0 \le x_{(1)} \le \dots \le x_{(M)}$ with $x_{\mathrm{q25}} = \max\bigl(x_{(\max(1, \lfloor 0.25 M + 0.5 \rfloor))}, 10^{-15}\bigr)$ and $x_{\max} = \max(x_{(M)}, 10^{-15})$, `gpdfit_zhang_stephens` evaluates the profile log-likelihood on a deterministic grid of size $m_{\mathrm{grid}} = 30 + \lfloor \sqrt{M} \rfloor$ covering both $\hat{k} < 0$ and $\hat{k} > 0$:

```math
\begin{aligned}
\theta_j &= \frac{1}{x_{\max}} + \frac{1 - \sqrt{m_{\mathrm{grid}} / (j - 0.5)}}{3\, x_{\mathrm{q25}}} \qquad (j = 1, \dots, m_{\mathrm{grid}}), \\[4pt]
k(\theta) &= \frac{1}{M}\sum_{r=1}^M \ln(1 - \theta x_{(r)}),
\qquad
\ell(\theta) = M\left(\ln\!\left(-\frac{\theta}{k(\theta)}\right) - k(\theta) - 1\right), \\[4pt]
\hat{\theta} &= \frac{\sum_{j} \theta_j \exp\bigl(\ell(\theta_j) - \ell_{\max}\bigr)}{\sum_{j} \exp\bigl(\ell(\theta_j) - \ell_{\max}\bigr)},
\qquad
\hat{k}_{\mathrm{raw}} = k(\hat{\theta}),
\qquad
\hat{\sigma} = -\frac{\hat{k}_{\mathrm{raw}}}{\hat{\theta}}, \\[4pt]
\hat{k} &= \frac{M\,\hat{k}_{\mathrm{raw}} + n_0 \cdot 0.5}{M + n_0} \qquad (n_0 = 10).
\end{aligned}
\tag{4.3}
```

The weak empirical prior shrinkage toward $k = 0.5$ with $n_0 = 10$ matches `loo` and stabilizes finite-sample tail estimates for small $M$.

---

## 5. Convergence Diagnostics & Posterior Post-Processing

### 5.1 Vehtari et al. (2021) Folded Split $\hat{R}$, Bulk-ESS & Tail-ESS — Eq. `(5.1)`

**Code anchor:** `@method:mixed-vehtari-diagnostics` (`mixed/diagnostics.rs :: vehtari_rhat_ess`).

Given $C$ chains of length $N_{\mathrm{draw}} \ge 4$, each chain is split into two equal halves of length $n = \lfloor N_{\mathrm{draw}} / 2 \rfloor$ (discarding the middle draw if $N_{\mathrm{draw}}$ is odd), forming $m = 2 C$ split chains ($S_{\mathrm{tot}} = m n$ total draws). Pooled draws are rank-normalized with mid-ranks for ties using Blom's formula $u_{c,d} = \mathrm{clamp}\bigl((\bar{r}_{c,d} - \tfrac{3}{8}) / (S_{\mathrm{tot}} + \tfrac{1}{4}), 10^{-12}, 1 - 10^{-12}\bigr)$ and $z_{c,d} = \Phi^{-1}(u_{c,d})$.

Let $B = \frac{n}{m-1}\sum_{c=1}^m (\bar{z}_c - \bar{z})^2$, $W = \frac{1}{m}\sum_{c=1}^m s_c^2$, and $\widehat{\mathrm{var}}^+ = \frac{n-1}{n} W + \frac{1}{n} B$. Computing biased lag $t$ autocovariances $\hat{c}_t = \frac{1}{m n}\sum_{c=1}^m \sum_{i=1}^{n-t}(z_{c,i} - \bar{z}_c)(z_{c,i+t} - \bar{z}_c)$ dynamically on demand (typically terminating in $< 40$ lags for NUTS):

```math
\begin{aligned}
\hat{R}_{\mathrm{bulk}} &= \sqrt{\frac{\widehat{\mathrm{var}}^+}{W}},
\qquad
\hat{R} = \max\Bigl(\hat{R}_{\mathrm{bulk}}(x),\ \hat{R}_{\mathrm{bulk}}\bigl(\lvert x - \mathrm{median}(x) \rvert\bigr)\Bigr), \\[6pt]
\hat{\rho}_0 &= 1,
\qquad
\hat{\rho}_t = 1 - \frac{W - \hat{c}_t}{\widehat{\mathrm{var}}^+},
\qquad
\hat{P}_t = \hat{\rho}_{2t} + \hat{\rho}_{2t+1} \quad (\text{stop at first } \hat{P}_t \le 0), \\[4pt]
\tilde{P}_0 &= \hat{P}_0,
\qquad
\tilde{P}_k = \min(\hat{P}_k,\ \tilde{P}_{k-1}),
\qquad
\hat{\tau} = \max\!\left(-1 + 2\sum_{k} \tilde{P}_k,\ \frac{1}{\max(\ln S_{\mathrm{tot}},\, 1)}\right), \\[4pt]
\widehat{\mathrm{ESS}} &= \min\!\left(\frac{S_{\mathrm{tot}}}{\hat{\tau}},\ S_{\mathrm{tot}}\max(\log_{10} S_{\mathrm{tot}},\, 1)\right), \\[4pt]
\widehat{\mathrm{ESS}}_{\mathrm{bulk}} &= \widehat{\mathrm{ESS}}(z_{\mathrm{bulk}}),
\qquad
\widehat{\mathrm{ESS}}_{\mathrm{tail}} = \min\Bigl(\widehat{\mathrm{ESS}}(\mathbf{1}[x \le q_{0.05}]),\ \widehat{\mathrm{ESS}}(\mathbf{1}[x \le q_{0.95}])\Bigr).
\end{aligned}
\tag{5.1}
```

Global model diagnostics (`max_rhat`, `min_ess_bulk`, `min_ess_tail`) aggregate across all raw fixed effects, the auxiliary dispersion parameter (if present), and every random-effect standard deviation $\sqrt{(\Sigma_g)_{kk}}$.

---

### 5.2 Energy BFMI, MAD-SD, Quantiles & Shortest-Interval HPD — Eq. `(5.2)`

For each chain's post-warmup Hamiltonian energy trace $E_1, \dots, E_{N_{\mathrm{draw}}}$, the Bayesian Fraction of Missing Information (Betancourt, 2016) flags poorly explored energy levels (`n_low_bfmi_chains` counts chains with $\mathrm{BFMI} < 0.2$), while scalar posterior summaries report mean, SD, R type-7 median & equal-tailed quantiles ($h = p(S - 1)$ linear interpolation), MAD-SD, and exact shortest-interval HPD (`coda::HPDinterval` equivalent):

```math
\begin{aligned}
\mathrm{BFMI} &= \frac{\sum_{t=2}^{N_{\mathrm{draw}}} (E_t - E_{t-1})^2}{\sum_{t=1}^{N_{\mathrm{draw}}} (E_t - \bar{E})^2},
\qquad
\mathrm{MAD\text{-}SD} = 1.4826 \cdot \mathrm{median}\bigl(\lvert x - \mathrm{median}(x) \rvert\bigr), \\[4pt]
\mathrm{HPD}_{1-\alpha} &= \bigl[x_{(i^\ast)},\ x_{(i^\ast + \Delta)}\bigr],
\quad
i^\ast = \arg\min_{0 \le i < S - \Delta} \bigl(x_{(i + \Delta)} - x_{(i)}\bigr),
\quad
\Delta = \mathrm{clamp}\bigl(\mathrm{round}((1-\alpha)S),\ 1,\ S - 1\bigr).
\end{aligned}
\tag{5.2}
```

---

### 5.3 `VarCorr` & `ranef` Random-Effects Summaries — Eq. `(5.3)`

**Code anchor:** `@method:mixed-varcorr-ranef` (`mixed/postprocess.rs :: assemble_var_corr_and_ranef`).

Matching `rstanarm:::VarCorr.stanreg` and `rstanarm::ranef`, `assemble_var_corr_and_ranef` reassembles compiled blocks by `parent_spec_idx` and derives reported variances, standard deviations, and correlations directly from the **posterior mean covariance matrix** $\bar{\Sigma}_g$ (and reports posterior mean random effects $\bar{b}_{g,j}$):

```math
\bar{\Sigma}_g = \frac{1}{S}\sum_{s=1}^{S} \Theta_{L,g}^{(s)} \bigl(\Theta_{L,g}^{(s)}\bigr)^\top,
\qquad
\bar{v}_{g,k} = \max\bigl(0,\ (\bar{\Sigma}_g)_{kk}\bigr),
\qquad
\bar{r}_{g,ij} = \mathrm{clamp}\!\left(\frac{(\bar{\Sigma}_g)_{ij}}{\sqrt{\bar{v}_{g,i}\,\bar{v}_{g,j}}},\ -1,\ 1\right),
\qquad
\bar{b}_{g,j} = \frac{1}{S}\sum_{s=1}^{S} b_{g,j}^{(s)},
\tag{5.3}
```

with $\bar{R}_g = I_{q_g}$ for uncorrelated (`||`) blocks.

---

### 5.4 Reference-Grid Projections & `stanova` Tables — Eq. `(5.4)`

**Code anchor:** `@method:mixed-stanova-tables` (`mixed/postprocess.rs :: compute_stanova_tables`).

For any reference-grid specification assigning focal factor levels and focal continuous values, `design_row_for_cell` evaluates the uncentered row $x_{\mathrm{cell}} \in \mathbb{R}^{\mathbf{1}_{\mathrm{int}} + p}$ by setting non-focal factors to their unweighted average across levels (identically $\mathbf{0}$ under orthonormal sum-to-zero $Q_a$) and non-focal continuous covariates to their sample means $\bar{x}_k$. The grand-mean row $x_{\mathrm{grand}}$ sets all factors to $\mathbf{0}$ and all covariates to $\bar{x}_k$. For a continuous focal trend variable $v$, `trend_row_for_cell` computes the exact slope projection $d_{\mathrm{trend}} = x(\bar{x}_v + 1) - x(\bar{x}_v)$.

For each fixed term (and `(Intercept)`), `compute_stanova_tables` projects every chain's uncentered fixed-effect draw $\beta_{\mathrm{full}}^{(c,d)} = [\alpha^{(c,d)}?,\ \beta^{(c,d)\top}]^\top$ onto contrast weight vectors $w$:

```math
\psi^{(c,d)} = w^\top \beta_{\mathrm{full}}^{(c,d)},
\qquad
w = \begin{cases}
x_{\mathrm{grand}} & \text{Intercept table}, \\
x_{\mathrm{cell}} - x_{\mathrm{grand}} & \text{pure categorical term, } \texttt{deviation}\ (\text{diff\_intercept} = \text{true}), \\
x_{\mathrm{cell}} & \text{pure categorical term, } \texttt{marginal\_means}\ (\text{diff\_intercept} = \text{false}), \\
d_{\mathrm{trend}} & \text{continuous main effect or interaction (conditional slopes)},
\end{cases}
\tag{5.4}
```

summarizing each row with mean, MAD-SD, equal-tailed CrI, and full Vehtari $\hat{R}$, Bulk-ESS, and Tail-ESS (Eq. `(5.1)`). Continuous $\times$ continuous interactions evaluate simple slopes of the first continuous component across $\bar{x} \pm \mathrm{SD}$ of each conditioning covariate.

---

### 5.5 `emmeans`, `emtrends` & Linear `contrasts` — Eq. `(5.5)`

**Code anchor:** `@method:mixed-emmeans-emtrends` (`mixed/postprocess.rs :: MixedFit::emmeans`).

`emmeans` constructs a Cartesian reference grid in R `expand.grid` order (first specified variable varying fastest; focal continuous variables evaluated at $\bar{x} + \lbrace -1, 0, +1 \rbrace \cdot f_{\mathrm{sd}} \cdot \widehat{\mathrm{SD}}(x)$ when $f_{\mathrm{sd}} > 0$, else $\bar{x}$). Retaining pooled draws across all chains enables exact Bayesian response-scale back-transformation (`response_scale = true`, matching `emmeans(..., type = "response")` / `regrid`) and exact post-hoc linear contrasts:

```math
\psi_r^{(s)} = \begin{cases}
g^{-1}\!\bigl(x_{\mathrm{cell},r}^\top \beta_{\mathrm{full}}^{(s)}\bigr) & \texttt{emmeans}\ (\text{response scale}), \\[4pt]
x_{\mathrm{cell},r}^\top \beta_{\mathrm{full}}^{(s)} & \texttt{emmeans}\ (\text{linear scale}), \\[4pt]
d_{\mathrm{trend},r}^\top \beta_{\mathrm{full}}^{(s)} & \texttt{emtrends}\ (\text{link scale}),
\end{cases}
\qquad
\Delta_{\mathrm{contrast}}^{(s)} = \sum_{r} c_r\, \psi_r^{(s)}.
\tag{5.5}
```

Each `emmeans`, `emtrends`, and `contrasts` row reports Median, Mean, SD, and exact shortest-interval HPD (Eq. `(5.2)`).

---

## 6. Master Traceability Table

| Eq. | Mathematical Quantity | `@method:` Anchor | Rust Function | Verification Test | Max Observed Error vs. Oracle |
|---|---|---|---|---|---|
| `(0.1)`–`(0.2)` | Model compile, `contr.bayes` & autoscaled priors | `@method:mixed-compile-spec` | `mixed::model_spec::CompiledMixedModel::compile` | `verify_06_mixed_models.py`, `blmm_recovers_parameters_stanova_emmeans_emtrends_loo` | `7.69e-02` (MCMC slope recovery) |
| `(0.3)` | Random-slope estimability pruning | `@method:mixed-prune-slopes` | `mixed::model_spec::is_random_slope_estimable` | `verify_06_mixed_models.py`, `blmm_correlated_vs_uncorrelated_random_slopes_and_crossed_effects` | `0.00e+00` (exact pruning) |
| `(1.1)`–`(1.2)` | Pointwise log-lik & analytic derivatives (8 families) | `@method:mixed-eval-obs` | `mixed::families::eval_obs` | `verify_06_mixed_models.py`, `all_families_and_links_match_finite_differences` | `4.78e-22` (19 family/link pairs) |
| `(1.3)` | Tail-stable Bernoulli/Binomial (Probit Mills, Cloglog Taylor) | `@method:mixed-eval-binomial` | `mixed::families::eval_binomial_obs` | `verify_06_mixed_models.py`, `all_families_and_links_match_finite_differences` | `3.58e-12` (`x=-40`), `0.00e+00` (Cloglog) |
| `(2.1)` | Stan stick-breaking simplex + Dirichlet Jacobian | `@method:mixed-simplex-transform` | `mixed::transforms::simplex_forward` | `verify_06_mixed_models.py`, `simplex_transform_and_vjp_match_fd` | `0.00e+00` (`f64`), `< 1e-21` (`mpmath`) |
| `(2.2)` | CPC $\tanh$ corr Cholesky + `LKJCholesky` weight | `@method:mixed-corr-cholesky` | `mixed::transforms::corr_cholesky_forward` | `verify_06_mixed_models.py`, `corr_cholesky_and_decov_vjp_match_fd` | `0.00e+00` (`f64`), `< 1e-21` (`mpmath`) |
| `(2.3)` | Full `decov` forward scale matrix $\Theta_L$ | `@method:mixed-decov-prior` | `mixed::transforms::decov_forward` | `verify_06_mixed_models.py`, `corr_cholesky_and_decov_vjp_match_fd` | `3.00e-22` (with VJP) |
| `(2.4)` | Full `decov` reverse-mode VJP (`u` & `disp`) | `@method:mixed-decov-vjp` | `mixed::transforms::decov_backward` | `verify_06_mixed_models.py`, `corr_cholesky_and_decov_vjp_match_fd` | `3.00e-22` |
| `(3.1)` | Blocked Householder TSQR sufficient statistics | `@method:mixed-gaussian-tsqr` | `mixed::model::GaussianQrSufficient::try_build` | `verify_06_mixed_models.py`, `gaussian_qr_sufficient_stats_matches_pointwise_logp_and_grad_exactly` | `2.17e-09` (`y ~ 1e6`, `N=4500`) |
| `(3.2)` | Analytic log-posterior & reverse-mode gradient | `@method:mixed-logp-and-grad` | `mixed::model::MixedLogDensity::logp_and_grad` | `full_model_analytic_gradient_matches_fd_across_all_families`, `verify_06_mixed_models.py` | `< 1e-5` rel vs FD (all 8 families) |
| `(3.3)` | Domain-safe empirical starting point | `@method:mixed-safe-init` | `mixed::model::build_safe_init` | `verify_06_mixed_models.py`, `bglmm_all_seven_non_gaussian_families_fit_and_recover_direction` | `3.95e-03` (`y + 1e6` shift) |
| `(3.3)` | Parallel `nuts-rs` low-rank / diagonal NUTS chain | `@method:mixed-nuts-sample` | `mixed::model::run_single_chain` | `verify_06_mixed_models.py`, `blmm_recovers_parameters_stanova_emmeans_emtrends_loo` | 0 divergences, $\max\hat{R} < 1.05$ |
| `(4.1)`–`(4.2)` | Chunked streaming WAIC & PSIS-LOO (`<= 32 MiB`) | `@method:mixed-streaming-loo` | `mixed::loo::compute_waic_and_loo_streaming` | `verify_06_mixed_models.py`, `streaming_waic_and_loo_matches_dense_matrix_exactly` | `0.00e+00` (identities), `< 1e-11` vs dense |
| `(4.3)` | Zhang & Stephens (2009) empirical Bayes GPD fit | `@method:mixed-psis-gpd` | `mixed::loo::gpdfit_zhang_stephens` | `verify_06_mixed_models.py`, `waic_and_psis_loo_agree_on_well_behaved_normal_model` | `4.71e-03` (`M=200` GPD), `4.18e-03` (`p_loo`) |
| `(5.1)`–`(5.2)` | Vehtari folded split $\hat{R}$, Bulk/Tail-ESS & BFMI | `@method:mixed-vehtari-diagnostics` | `mixed::diagnostics::vehtari_rhat_ess` | `verify_06_mixed_models.py`, `iid_normal_chains_have_rhat_near_one_and_high_ess` | `0.00e+00` ($\hat{R}$), `4.09e-12` (ESS) |
| `(5.3)` | `VarCorr` posterior-mean covariance & `ranef` | `@method:mixed-varcorr-ranef` | `mixed::postprocess::assemble_var_corr_and_ranef` | `verify_06_mixed_models.py`, `blmm_correlated_vs_uncorrelated_random_slopes_and_crossed_effects` | `0.00e+00` (`||` off-diag) |
| `(5.4)` | `stanova` deviation, marginal-mean & trend tables | `@method:mixed-stanova-tables` | `mixed::postprocess::compute_stanova_tables` | `verify_06_mixed_models.py`, `mixed_audit_fixes_loo_stanova_emmeans_and_gaussian_link_prior` | `6.66e-15` vs `fixed_draws` |
| `(5.5)` | `emmeans`, `emtrends` & custom linear `contrasts` | `@method:mixed-emmeans-emtrends` | `mixed::postprocess::MixedFit::emmeans` | `verify_06_mixed_models.py`, `blmm_recovers_parameters_stanova_emmeans_emtrends_loo` | `0.00e+00` (median), `4.44e-16` (HPD) |

---

## 7. Verified Numerical Checkpoints

Reproduced directly by running `python3 docs/methods/verify/verify_06_mixed_models.py` (35-digit `mpmath` for all 8 family derivatives, deep-tail approximations, Stan simplex / LKJ / `decov` Jacobians & VJPs, blocked TSQR on $y \sim 10^6$, Zhang–Stephens GPD fit, and independent recomputation of Vehtari diagnostics, `stanova`, `emmeans`, `emtrends`, and `contrasts` on live `jaspbayes_rs` BLMM & BGLMM fits; all `30/30` checks pass in `1.56s`):

| Eq. | Benchmark Case | Oracle (`mpmath` / Exact Ref) | `jaspBayesCore` | Abs. Error |
|---|---|---:|---:|---:|
| `(1.2)` | All 8 families (19 links) $\partial\ell/\partial\eta$ & $\partial\ell/\partial\phi_{\mathrm{aux}}$ | `0.00000000` | `0.00000000` | `4.78e-22` |
| `(1.3)` | Probit `inv_mills_norm(x = -40)` 5-term tail series | `40.02496885` | `40.02496885` | `3.58e-12` |
| `(1.3)` | Cloglog Taylor $e / \mathrm{expm1}(e)$ at $\eta = -20$ | `1.00000000` | `1.00000000` | `0.00e+00` |
| `(2.1)` | Simplex $\ln\lvert\det J\rvert + \ln\mathrm{Dirichlet}(1.7)$ ($q = 4$) | `-9.82551035` | `-9.82551035` | `0.00e+00` |
| `(2.2)` | CPC $L_R$ $\ln\lvert\det J\rvert + \ln\mathrm{LKJ}(1.5)$ ($q = 4$) | `-1.42913777` | `-1.42913777` | `0.00e+00` |
| `(2.4)` | Full `decov` ($q = 3$) reverse-mode VJP max err (`u` & `disp`) | `0.00000000` | `0.00000000` | `3.00e-22` |
| `(3.1)` | TSQR exact RSS on $y \sim 10^6$ ($N = 4500, K = 7$) | `7617.50529080` | `7617.50529080` | `2.17e-09` |
| `(3.1)` | TSQR exact $\nabla_\gamma$ on $y \sim 10^6$ ($N = 4500, K = 7$) | `1161.09595900` | `1161.09595900` | `1.77e-09` |
| `(0.2)` | BLMM recovery: fixed slope $x$ (true `0.8`, 3×1200/600) | `0.80000000` | `0.87694074` | `7.69e-02` |
| `(0.3)` | BLMM pruned between-subject slope count | `1.00000000` | `1.00000000` | `0.00e+00` |
| `(3.3)` | BLMM shift stability ($y + 10^6$) fixed slope $x$ | `0.87694074` | `0.88089124` | `3.95e-03` |
| `(5.1)` | Vehtari folded split $\hat{R}$ (`(Intercept)`) | `1.00174765` | `1.00174765` | `0.00e+00` |
| `(5.1)` | Vehtari Bulk-ESS (`(Intercept)`) | `969.47617389` | `969.47617389` | `0.00e+00` |
| `(5.1)` | Vehtari Tail-ESS (`(Intercept)`) | `699.35483902` | `699.35483902` | `2.16e-12` |
| `(5.1)` | Max $\lvert \hat{R}\text{ err} \rvert$ across all 6 fixed params | `0.00000000` | `0.00000000` | `0.00e+00` |
| `(5.1)` | Max $\lvert \text{Bulk/Tail-ESS err} \rvert$ across all 6 fixed params | `0.00000000` | `0.00000000` | `4.09e-12` |
| `(5.4)` | `stanova` dev / marginal-mean / trend max err vs `fixed_draws` | `0.00000000` | `0.00000000` | `6.66e-15` |
| `(5.5)` | `emmeans` contrast `High - Low` median | `2.38322477` | `2.38322477` | `0.00e+00` |
| `(5.5)` | `emmeans` contrast `High - Low` HPD upper | `2.70338880` | `2.70338880` | `4.44e-16` |
| `(5.5)` | `emtrends` slope(`x` at `High`) median | `1.35134339` | `1.35134339` | `0.00e+00` |
| `(5.3)` | Uncorrelated (`||`) `VarCorr` off-diagonal correlation | `0.00000000` | `0.00000000` | `0.00e+00` |
| `(4.1)` | BLMM $\mathrm{WAIC} = -2 \widehat{\mathrm{elpd}}_{\mathrm{waic}}$ | `279.60905057` | `279.60905057` | `0.00e+00` |
| `(4.2)` | BLMM $\mathrm{LOOIC} = -2 \widehat{\mathrm{elpd}}_{\mathrm{loo}}$ | `279.98632831` | `279.98632831` | `0.00e+00` |
| `(4.3)` | Zhang–Stephens GPD $\hat{k}$ (true `0.35`, $M = 200$, shrunk) | `0.35714286` | `0.36185245` | `4.71e-03` |
| `(4.2)` | Conjugate Normal $p_{\mathrm{loo}}$ vs $p_{\mathrm{waic}}$ ($\approx 1$) | `0.96119795` | `0.96537406` | `4.18e-03` |
| `(1.3)` | BGLMM Bernoulli (`logit`) slope $x$ (true `1.2`, 0 div) | `1.20000000` | `1.70223613` | `5.02e-01` |
| `(5.5)` | BGLMM Bernoulli response-scale `emmeans` median | `0.68449708` | `0.68449708` | `0.00e+00` |
| `(1.2)` | BGLMM Poisson (`log`) slope $x$ (true `0.65`, 0 div) | `0.65000000` | `0.72457066` | `7.46e-02` |
| `(1.2)` | BGLMM Gamma (`log`) slope $x$ (true `0.55`, 0 div) | `0.55000000` | `0.65890162` | `1.09e-01` |
| `(1.2)` | BGLMM Gamma (`log`) shape $\alpha$ (true `5.0`, 0 div) | `5.00000000` | `4.76790239` | `2.32e-01` |

---

## 8. Known Differences vs. `rstanarm`, `brms`, `Stan`, `loo`, `posterior`, `stanova`, `emmeans` & `jaspMixedModels`

1. **Hand-derived analytic gradients + exact TSQR collapse vs. Stan reverse-mode autodiff tape:** `rstanarm` and `brms` compile Stan C++ programs that evaluate every leapfrog step over an $O(N)$ autodiff expression graph. `jaspBayesCore` uses allocation-free hand-derived analytic gradients (Eqs. `(1.2)`–`(2.4)`, `(3.2)`) and automatically collapses Gaussian+Identity models ($K \le 256, N > 4(K+1), 2K^2 \le N(1+p+\sum q_g)$) via blocked Householder TSQR (Eq. `(3.1)`), turning per-step complexity from $O(N)$ to $O(K^2)$ with exact IEEE-754 parity.
2. **Low-rank + diagonal `nuts-rs` mass-matrix adaptation vs. Stan diagonal Euclidean metric:** Stan/`rstanarm` defaults to diagonal mass-matrix adaptation across all dimensions. `jaspBayesCore` uses `nuts-rs` v0.19 low-rank mass-matrix adaptation (`LowRankNutsSettings`) for $3 \le D \le 128$ to capture posterior correlations (higher Bulk/Tail-ESS per leapfrog step) and switches cleanly to diagonal adaptation (`DiagNutsSettings`) when $D > 128$ or $D < 3$.
3. **Deterministic Helmert contrasts vs. eigendecomposition `stanova::contr.bayes`:** Both span the exact same $(a - 1)$ dimensional orthonormal sum-to-zero subspace (so marginal likelihoods, `stanova` projections, `emmeans`, `emtrends`, and `VarCorr` are invariant), while normalized Helmert contrasts eliminate platform-dependent eigenvector sign ambiguity on raw contrast columns.
4. **Streaming zero-matrix PSIS-LOO with $r_{\mathrm{eff}} = 1.0$ vs. `loo::loo` with `relative_eff`:** `loo::loo` materializes an $S \times N$ log-likelihood matrix and optionally scales the GPD tail count $M$ by $\sqrt{r_{\mathrm{eff}}}$ using per-observation MCMC ESS. `jaspBayesCore` streams in parallel 512-row chunks with a `<= 32 MiB` random-effect draw cache (zero $S \times N$ RAM allocation) and fixes $r_{\mathrm{eff}} = 1.0$, matching `loo::loo(ll, r_eff = rep(1, N))` and the exact Zhang–Stephens (2009) estimator with $n_0 = 10$ shrinkage.
5. **Direct on-demand autocovariance vs. FFT in `posterior`:** `posterior::ess_bulk` and `posterior::ess_tail` compute all $n - 1$ lags via FFT and subtract the final odd autocorrelation term in $\hat{\tau}$ (Vehtari et al., 2021, Eq. 10). `jaspBayesCore` evaluates biased lag autocovariances on demand until Geyer's initial positive sequence terminates and computes $\hat{\tau} = \max(-1 + 2\sum_k \tilde{P}_k, 1/\max(\ln S_{\mathrm{tot}}, 1))$ directly (within $< 1$% of FFT-based `posterior` while avoiding zero-padded FFT allocations).
6. **Prior family differences vs. `brms`:** `jaspBayesCore` follows `rstanarm` and `jaspMixedModels` (`stanova::stanova_glmer`) by using autoscaled Normal fixed-effect priors (Eq. `(0.2)`), Exponential auxiliary dispersion priors, and `decov(1, 1, 1, 1)` covariance priors, rather than `brms`'s improper flat fixed-effect priors and half-Student $t$ random-effect SD priors.

---

## 9. References

- Betancourt, M. (2016). Diagnosing suboptimal cotangent disintegrations in Hamiltonian Monte Carlo. *arXiv preprint arXiv:1604.00695*.
- Bürkner, P.-C. (2017). `brms`: An R package for Bayesian multilevel models using Stan. *Journal of Statistical Software*, 80(1), 1–28.
- Carpenter, B., Gelman, A., Hoffman, M. D., Lee, D., Goodrich, B., Betancourt, M., Brubaker, M., Guo, J., Li, P., & Riddell, A. (2017). Stan: A probabilistic programming language. *Journal of Statistical Software*, 76(1), 1–32.
- Gelman, A., Hwang, J., & Vehtari, A. (2014). Understanding predictive information criteria for Bayesian models. *Statistics and Computing*, 24(6), 997–1016.
- Goodrich, B., Gabry, J., Ali, I., & Brilleman, S. (2024). `rstanarm`: Bayesian applied regression modeling via Stan (R package).
- Hoffman, M. D., & Gelman, A. (2014). The No-U-Turn Sampler: Adaptively setting path lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning Research*, 15(47), 1593–1623.
- Lenth, R. V. (2024). `emmeans`: Estimated Marginal Means, aka Least-Squares Means (R package).
- Lewandowski, D., Kurowicka, D., & Joe, H. (2009). Generating random correlation matrices based on vines and extended onion method. *Journal of Multivariate Analysis*, 100(9), 1989–2001.
- Rouder, J. N., Morey, R. D., Speckman, P. L., & Province, J. M. (2012). Default Bayes factors for ANOVA designs. *Journal of Mathematical Psychology*, 56(5), 356–374.
- Singmann, H. (2020). `stanova`: Bayesian ANOVA-style inference for `rstanarm` and `brms` models.
- Vehtari, A., Gelman, A., & Gabry, J. (2017). Practical Bayesian model evaluation using leave-one-out cross-validation and WAIC. *Statistics and Computing*, 27(5), 1413–1432.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: An improved $\hat{R}$ for assessing convergence of MCMC (with discussion). *Bayesian Analysis*, 16(2), 667–718.
- Vehtari, A., Simpson, D., Gelman, A., Yao, Y., & Gabry, J. (2024). Pareto smoothed importance sampling. *Journal of Machine Learning Research*, 25(72), 1–58.
- Zhang, J., & Stephens, M. A. (2009). A new and efficient estimation method for the generalized Pareto distribution. *Technometrics*, 51(3), 316–325.
