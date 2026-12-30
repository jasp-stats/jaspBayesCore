# Chapter 13 — Robust Bayesian Model-Averaged T-Test (`RoBTT`)

| Field | Value |
|---|---|
| **Engine Module** | `crates/jaspbayes-core/src/robtt/{mod,dual,transforms,priors,likelihood,bridge,sampler,ensemble}.rs` (`crates/jaspbayes-py/src/robtt.rs`) |
| **Reference R Packages** | `RoBTT 1.3.1` (`FBartos/RoBTT`: `common_functions.stan`, `normal.stan`, `t.stan`, `lognormal.stan`, `gamma.stan`, `beta.stan`), `BayesTools 0.2.23`, `bridgesampling 1.1-2`, `rstan`, `stats` |
| **Verification Script** | [`verify/verify_13_robtt.py`](verify/verify_13_robtt.py) (50-digit `mpmath` + `jaspbayes_rs` + optional R `stats` / `RoBTT`) |
| **Anchor Validator** | [`check_method_tags.py`](check_method_tags.py) (`11/11` `@method:` anchors in `robtt/`) |
| **Tier 2 Analysis Cards** | `jasp-robust-ttests/docs/methods/RobustBayesianTTest.md` *(planned)* |
| **Statistical Review** | *Drafted & machine-verified — awaiting expert sign-off (FB / EJ / DvR)* |

---

## 0. Notation, Group Parameterization & Core Primitives

### 0.1 Shared Two-Group Parameterization — Eq. `(0.1)`

**Code anchor:** `@method:robtt-group-params` (`robtt/likelihood.rs :: CompiledRobttModel::constrain_params`).

Consider two independent samples $x_1 = (x_{1,1}, \dots, x_{1,N_1})$ and $x_2 = (x_{2,1}, \dots, x_{2,N_2})$ of sizes $N_1, N_2 \ge 1$ (or Normal sufficient statistics $\bar{x}_1, \bar{x}_2, s_1, s_2, N_1, N_2$). Across all five likelihood families (`normal`, `t`, `lognormal`, `gamma`, `beta`), `jaspBayesCore` implements the exact common parameter hierarchy of Maier et al. (2024) and `FBartos/RoBTT` (`common_functions.stan`), parameterizing the two groups through grand mean $\mu$, grand variance $\sigma^2 > 0$, standardized effect size $\delta$, and precision-allocation proportion $\rho \in (0, 1)$:

```math
\begin{aligned}
\sigma_1 &= \sqrt{\frac{\sigma^2}{2\rho}}, &
\sigma_2 &= \sqrt{\frac{\sigma^2}{2(1 - \rho)}}, &
\sigma_{\mathrm{pool}} &= \sqrt{\frac{N_1 \sigma_1^2 + N_2 \sigma_2^2}{N_1 + N_2}}, \\[6pt]
\mu_1 &= \mu - \frac{1}{2}\,\delta\,\sigma_{\mathrm{pool}}, &
\mu_2 &= \mu + \frac{1}{2}\,\delta\,\sigma_{\mathrm{pool}}.
\end{aligned}
\tag{0.1}
```

When $\rho = 0.5$ (equal-variance hypothesis), $\sigma_1 = \sigma_2 = \sigma_{\mathrm{pool}} = \sigma$ and $\mu_2 - \mu_1 = \delta\sigma$, reducing exactly to the standard two-sample standardized effect size parameterization (Rouder et al., 2009). Under variance heterogeneity ($\rho \neq 0.5$), the group variances satisfy $\sigma_1^{-2} + \sigma_2^{-2} = 2\sigma^{-2}$ with $\rho = \sigma_1^{-2} / (\sigma_1^{-2} + \sigma_2^{-2})$, keeping the total precision scale decoupled from the allocation ratio $\rho$.

---

### 0.2 Unconstrained Stan Bijections & Analytic Log-Jacobians — Eq. `(0.2)`

**Code anchor:** `@method:robtt-bijections` (`robtt/transforms.rs :: ParamBounds::constrain`).

Every active (non-point) parameter is mapped bijectively from an unconstrained HMC coordinate $u \in \mathbb{R}$ into its effective support $(a, b) = \mathcal{S}_{\mathrm{family}} \cap \mathcal{S}_{\mathrm{prior}} \cap \mathcal{S}_{\mathrm{trunc}}$ using Stan's exact constraint transforms and analytic log-Jacobian determinants $\ln \lvert dx / du \rvert$:

```math
(x,\, \ln \lvert dx / du \rvert) = \begin{cases}
\bigl(u,\ 0\bigr), & (-\infty,\, +\infty), \\[6pt]
\bigl(a + e^{u},\ u\bigr), & (a,\, +\infty), \\[6pt]
\bigl(b - e^{u},\ u\bigr), & (-\infty,\, b), \\[6pt]
\bigl(a + (b - a)\,\mathrm{sigmoid}(u),\ \ln(b - a) + \ln\mathrm{sigmoid}(u) + \ln\mathrm{sigmoid}(-u)\bigr), & (a,\, b),
\end{cases}
\tag{0.2}
```

where $\mathrm{sigmoid}(u) = (1 + e^{-u})^{-1}$ and $\ln\mathrm{sigmoid}(u)$, $\ln\mathrm{sigmoid}(-u)$ are evaluated branch-wise with `ln_1p` to eliminate overflow. Active parameter vectors have canonical ordering $u = [\mu, \sigma^2, (\delta), (\rho), (\nu_p)]^\top \in \mathbb{R}^D$ with $2 \le D \le 5$. To prevent floating-point collapse onto hard boundaries during leapfrog proposals, `Lower`/`Upper` guard $\lvert u \rvert \le 500$ and `Interval` guards $\lvert u \rvert \le 36$, returning a recoverable `RobttEvalError::DomainError` if exceeded.

---

### 0.3 Tail-Stable Log-Space Cumulative Distribution Primitives — Eq. `(0.3)`

**Code anchor:** `@method:robtt-special-cdf` (`robtt/dual.rs :: log_std_normal_cdf`, `ln_beta_inc_reg`, `ln_gamma_inc_reg_p_q`, `log_student_t_interval_and_deriv`).

Exact truncated prior normalizing constants and truncated Normal / Student $t$ likelihood adjustments require evaluating $\ln(F(u) - F(l))$ without catastrophic cancellation or underflow even in deep tails:

```math
\begin{aligned}
\ln \Phi(z) &= \begin{cases}
\ln\bigl(1 - \tfrac{1}{2}\,\mathrm{erfc}(z / \sqrt{2})\bigr), & 0 \le z < 26, \\
\ln\bigl(\tfrac{1}{2}\,\mathrm{erfc}(-z / \sqrt{2})\bigr), & -26 < z < 0, \\
-\tfrac{z^2}{2} - \tfrac{1}{2}\ln(2\pi) - \ln\lvert z \rvert + \ln\!\left(1 + \displaystyle\sum_{k=1}^{16} (-1)^k \frac{(2k - 1)!!}{z^{2k}}\right), & z \le -26,
\end{cases} \\[8pt]
\ln I_x(a, b) &= a \ln x + b \ln(1 - x) - \ln a - \ln B(a, b) + \ln \mathrm{CF}_\beta(a, b, x), \qquad x < \frac{a + 1}{a + b + 2}, \\[6pt]
\ln P(a, x) &= a \ln x - x - \ln\Gamma(a) + \ln\!\left(\frac{1}{a}\sum_{k=0}^{\infty} \frac{x^k}{(a+1)_k}\right), \qquad x < a + 1,
\end{aligned}
\tag{0.3}
```

with complementary regions mapped via Maechler's `log1mexp` ($\ln I_x(a, b) = \mathrm{log1mexp}(-\ln I_{1-x}(b, a))$ for $x \ge (a+1)/(a+b+2)$, and Lentz continued fraction for $\ln Q(a, x)$ when $x \ge a + 1$). All `lgamma` evaluations use IEEE-754 `< 1 ULP` `libm::lgamma` and exact Stirling corrections (`stirling_corr`) for large arguments. For any two-sided interval $[l, u]$, when $F(l) > 0.5$ the difference is evaluated in upper-tail survival form $\mathrm{logdiffexp}(\ln S(l), \ln S(u))$ rather than $\mathrm{logdiffexp}(\ln F(u), \ln F(l))$, eliminating cancellation in both tails simultaneously.

---

### 0.4 Single-Pass `Dual5` & Exact `Dual1` Continued-Fraction Differentiation — Eq. `(0.4)`

**Code anchor:** `@method:robtt-logp-and-grad` (`robtt/likelihood.rs :: CompiledRobttModel::eval_logp_and_grad`, `robtt/dual.rs :: Dual5`, `Dual1`).

Because every RoBTT component model has at most $D \le 5$ unconstrained parameters, `jaspBayesCore` computes the exact log-posterior and all $D$ partial derivatives simultaneously in a single zero-allocation forward pass over stack-allocated `Dual5 { val: f64, d: [f64; 5] }` values. Gamma log-normalizers differentiate via an exact 8-term Bernoulli digamma implementation $\psi(x)$ (recurrence shifted to $x \ge 12$, relative error $< 10^{-15}$). For the truncated Student $t$ likelihood interval $L = \ln(F_\nu(z_u) - F_\nu(z_l))$, the partials with respect to $(z_l, z_u)$ are evaluated analytically in log-space as $\partial L / \partial z_u = \exp(\ln f_\nu(z_u) - L)$ and $\partial L / \partial z_l = -\exp(\ln f_\nu(z_l) - L)$, while $\partial L / \partial \nu$ is differentiated directly through the Lentz continued fraction of $\ln I_w(\nu/2, 1/2)$ with $w = \nu / (\nu + z^2)$ using 1D forward-mode `Dual1`:

```math
\frac{\partial L}{\partial \nu} = \begin{cases}
e^{g_u - L} g_u' - e^{g_l - L} g_l', & z_u \le 0, \\[4pt]
e^{h_l - L} h_l' - e^{h_u - L} h_u', & z_l \ge 0, \\[4pt]
-e^{h_u - L} h_u' - e^{g_l - L} g_l', & z_l < 0 < z_u,
\end{cases}
\qquad
g(z) = \ln F_\nu(z),\quad h(z) = \ln S_\nu(z).
\tag{0.4}
```

This achieves near-machine precision ($< 10^{-13}$) for $\partial L / \partial \nu$ in both central and extreme-tail regimes without quadrature or finite-difference step tuning.

---

## 1. Truncated Prior Hierarchy

**Code anchor:** `@method:robtt-prior-logpdf` (`robtt/priors.rs :: PriorSpec::logpdf`, `PriorSpec::log_trunc_norm`).

Every prior distribution in `common_functions.stan::set_prior` is implemented with its **exact normalizing constant** (essential for unbiased marginal likelihood ratios across models of different dimensions) and exact truncation normalizing constant $\ln Z_{\mathrm{trunc}} = \ln P(L \le X \le U)$ precomputed once at model compilation:

```math
\ln p_{\mathrm{trunc}}(x \mid \phi, L, U) = \ln f(x \mid \phi) - \ln Z_{\mathrm{trunc}}(\phi, L, U), \qquad x \in [L, U].
```

| Eq. | Stan Code | Distribution | Support & Unnormalized / Exact Log-PDF $\ln f(x \mid \phi)$ | Truncation $\ln Z_{\mathrm{trunc}}$ |
|---|---|---|---|---|
| `(1.1)` | `1` | $\mathrm{Normal}(m, s)$ | $-\ln s - \tfrac{1}{2}\ln(2\pi) - \tfrac{1}{2}((x - m)/s)^2$ | $\ln(\Phi(z_U) - \Phi(z_L))$ |
| `(1.2)` | `2` | $\mathrm{LogNormal}(m_{\log}, s_{\log})$ | $-\ln x - \ln s_{\log} - \tfrac{1}{2}\ln(2\pi) - \tfrac{1}{2}((\ln x - m_{\log})/s_{\log})^2$, $x > 0$ | $\ln(\Phi(z_U) - \Phi(z_L))$ on $\ln x$ |
| `(1.3)` | `3` | $\mathrm{Cauchy}(x_0, \gamma)$ | $-\ln(\pi\gamma) - \ln(1 + ((x - x_0)/\gamma)^2)$ | $\ln((\arctan z_U - \arctan z_L)/\pi)$ |
| `(1.4)` | `4` | $\mathrm{StudentT}(\nu, x_0, \gamma)$ | $\ln\Gamma(\tfrac{\nu+1}{2}) - \ln\Gamma(\tfrac{\nu}{2}) - \tfrac{1}{2}\ln(\pi\nu) - \ln\gamma - \tfrac{\nu+1}{2}\ln(1 + z^2/\nu)$ | $\ln(F_\nu(z_U) - F_\nu(z_L))$ |
| `(1.5)` | `5` | $\mathrm{Gamma}(\alpha, \beta)$ (rate) | $\alpha\ln\beta - \ln\Gamma(\alpha) + (\alpha - 1)\ln x - \beta x$, $x > 0$ | $\ln(P(\alpha, \beta U) - P(\alpha, \beta L))$ |
| `(1.6)` | `6` | $\mathrm{InvGamma}(\alpha, \beta)$ (scale) | $\alpha\ln\beta - \ln\Gamma(\alpha) - (\alpha + 1)\ln x - \beta / x$, $x > 0$ | $\ln(Q(\alpha, \beta/U) - Q(\alpha, \beta/L))$ |
| `(1.7)` | `7` | $\mathrm{Uniform}(a, b)$ | $-\ln(b - a)$, $x \in [a, b]$ | $\ln((\min(b, U) - \max(a, L))/(b - a))$ |
| `(1.8)` | `8` | $\mathrm{Beta}(\alpha, \beta)$ | $-\ln B(\alpha, \beta) + (\alpha - 1)\ln x + (\beta - 1)\ln(1 - x)$, $x \in (0, 1)$ | $\ln(I_U(\alpha, \beta) - I_L(\alpha, \beta))$ |
| `(1.9)` | `9` | $\mathrm{Exponential}(\lambda)$ | $\ln\lambda - \lambda x$, $x \ge 0$ | $-\lambda L + \mathrm{log1mexp}(\lambda(U - L))$ |
| `(1.10)` | `98` | $\mathrm{JeffreysMu}$ | $0$ | $0$ (improper common nuisance prior) |
| `(1.11)` | `99` | $\mathrm{JeffreysSigma2}$ | $-\ln(\sigma^2)$, $\sigma^2 > 0$ | $0$ (improper common nuisance prior) |

Point/spike priors (`Stan code 0`) fix the parameter at its exact location ($\delta = 0$, $\rho = 0.5$, or fixed $\nu > 2$) and omit it from the unconstrained HMC vector.

Default `RoBTT` ensemble priors follow Maier et al. (2024) and Godmann et al. (2024):
- **Untruncated RoBTT:** $\mu \sim \mathrm{JeffreysMu}$, $\sigma^2 \sim \mathrm{JeffreysSigma2}$, $\delta \in \lbrace \mathrm{Point}(0), \mathrm{Cauchy}(0, 1/\sqrt{2}) \rbrace$, $\rho \in \lbrace \mathrm{Point}(0.5), \mathrm{Beta}(1, 1) \rbrace$, $\nu_p = \nu - 2 \in \lbrace \mathrm{Normal}, \mathrm{Exponential}(1) \rbrace$.
- **Truncated RoBTT:** $\mu \sim \mathrm{Cauchy}(0, 1)$, $\sigma^2 \sim \mathrm{Exponential}(1)$, Normal likelihood across the $2 \times 2$ $(\delta, \rho)$ grid.

---

## 2. All Five Likelihood Families, Truncation & Sufficient Statistics

**Code anchors:** `@method:robtt-likelihood` (`robtt/likelihood.rs :: CompiledRobttModel::eval_logp_only`), `@method:robtt-logp-and-grad` (`robtt/likelihood.rs :: CompiledRobttModel::eval_logp_and_grad`).

Four of the five likelihood families (`Normal`, `Lognormal`, `Gamma`, `Beta`) are algebraically reduced at compile time to **exact $O(1)$ sufficient statistics**, making every leapfrog step independent of sample sizes $N_1, N_2$.

### 2.1 Normal Likelihood (Raw, Summary Statistics, and Truncated) — Eqs. `(2.1)`–`(2.3)`

Let $\bar{x}_i = N_i^{-1}\sum_{j=1}^{N_i} x_{i,j}$ and $S_i = \sum_{j=1}^{N_i} (x_{i,j} - \bar{x}_i)^2$ for $i \in \lbrace 1, 2 \rbrace$. For raw data, the exact Normal log-likelihood is:

```math
\ell_{\mathrm{normal}}(x_1, x_2 \mid \theta)
= \sum_{i=1}^{2} \left[
-\frac{N_i}{2}\ln(2\pi) - N_i \ln \sigma_i - \frac{S_i + N_i(\bar{x}_i - \mu_i)^2}{2\sigma_i^2}
\right].
\tag{2.1}
```

When only summary statistics $(\bar{x}_i, s_i, N_i)$ are supplied (`normal.stan` with `is_ss = 1`), substituting $S_i = (N_i - 1) s_i^2$ yields the identical expression:

```math
\ell_{\mathrm{normal,ss}}(\bar{x}, s, N \mid \theta)
= \sum_{i=1}^{2} \left[
-\frac{N_i}{2}\ln(2\pi\sigma_i^2) - \frac{(N_i - 1)s_i^2 + N_i(\bar{x}_i - \mu_i)^2}{2\sigma_i^2}
\right].
\tag{2.2}
```

When group-specific truncation intervals $[l_i, u_i]$ ($-\infty \le l_i < u_i \le +\infty$) are active (`Godmann et al., 2024`), observations outside $[l_i, u_i]$ are removed prior to fitting and the log-likelihood subtracts the exact log-probability mass inside each truncation window:

```math
\ell_{\mathrm{normal,trunc}} = \ell_{\mathrm{normal}}
- \sum_{i=1}^{2} N_i \ln\!\left[\Phi\!\left(\frac{u_i - \mu_i}{\sigma_i}\right) - \Phi\!\left(\frac{l_i - \mu_i}{\sigma_i}\right)\right].
\tag{2.3}
```

---

### 2.2 Student $t$ Likelihood (Raw & Normalized Truncated) — Eq. `(2.4)`

Matching `t.stan`, degrees of freedom are parameterized via $\nu = \nu_p + 2 > 2$ when $\nu_p$ has a continuous prior on $(0, \infty)$ (or fixed $\nu = \nu_{\mathrm{fixed}} > 2$ under a point prior), so that the variance exists and equals $\sigma_i^2$ via the exact scale transformation $s_i = \sigma_i / \sqrt{\nu / (\nu - 2)} = \sigma_i \sqrt{(\nu - 2)/\nu}$:

```math
\begin{aligned}
\ell_{t}(x_1, x_2 \mid \theta)
&= \sum_{i=1}^{2} \left[
N_i \left(\ln\Gamma\!\left(\frac{\nu + 1}{2}\right) - \ln\Gamma\!\left(\frac{\nu}{2}\right) - \frac{1}{2}\ln(\pi\nu) - \ln s_i\right)
- \frac{\nu + 1}{2}\sum_{j=1}^{N_i} \ln\!\left(1 + \frac{(x_{i,j} - \mu_i)^2}{\nu s_i^2}\right)
\right] \\[6pt]
&\quad - \mathbf{1}_{\mathrm{trunc}} \sum_{i=1}^{2} N_i \ln\!\left[
F_\nu\!\left(\frac{u_i - \mu_i}{s_i}\right) - F_\nu\!\left(\frac{l_i - \mu_i}{s_i}\right)
\right].
\end{aligned}
\tag{2.4}
```

Notice that the truncation denominator uses the exact PDF scale $s_i$ (not $\sigma_i$), guaranteeing $\int_{l_i}^{u_i} p_t(x \mid \theta) dx = 1$ identically (see Section 6 for the corresponding upstream `t.stan` discrepancy).

---

### 2.3 Moment-Matched Lognormal & Gamma Likelihoods — Eq. `(2.5)`

For strictly positive observations $x_{i,j} > 0$, `lognormal.stan` and `gamma.stan` map $(\mu_i, \sigma_i)$ (requiring $\mu_1 > 0, \mu_2 > 0$; proposals violating $\mu_i > 0$ return recoverable `DomainError`) into distribution parameters whose mean is $\mu_i$ and variance is $\sigma_i^2$:

```math
\begin{aligned}
\textbf{Lognormal:} &\quad
v_i = \ln\!\left(1 + \frac{\sigma_i^2}{\mu_i^2}\right), \qquad
\mu_{\log, i} = \ln \mu_i - \frac{1}{2}v_i, \\[4pt]
&\quad \ell_{\mathrm{lnorm}} = \sum_{i=1}^{2} \left[
-\sum_{j=1}^{N_i} \ln x_{i,j} - \frac{N_i}{2}\ln(2\pi v_i) - \frac{S_{\log, i} + N_i(\overline{\ln x}_i - \mu_{\log, i})^2}{2 v_i}
\right], \\[8pt]
\textbf{Gamma:} &\quad
\alpha_i = \frac{\mu_i^2}{\sigma_i^2}, \qquad
\beta_i = \frac{\mu_i}{\sigma_i^2}, \\[4pt]
&\quad \ell_{\mathrm{gamma}} = \sum_{i=1}^{2} \left[
N_i\bigl(\alpha_i \ln \beta_i - \ln\Gamma(\alpha_i)\bigr) + (\alpha_i - 1)\sum_{j=1}^{N_i} \ln x_{i,j} - \beta_i \sum_{j=1}^{N_i} x_{i,j}
\right],
\end{aligned}
\tag{2.5}
```

where $\overline{\ln x}_i = N_i^{-1}\sum_j \ln x_{i,j}$ and $S_{\log, i} = \sum_j (\ln x_{i,j} - \overline{\ln x}_i)^2$.

---

### 2.4 Moment-Matched Beta Likelihood — Eq. `(2.6)`

For bounded observations $x_{i,j} \in (0, 1)$, `beta.stan` maps $(\mu_i, \sigma_i)$ onto Beta shape parameters via precision $\kappa_i = \mu_i(1 - \mu_i)/\sigma_i^2 - 1$, requiring $0 < \mu_i < 1$ and $\sigma_i^2 < \mu_i(1 - \mu_i)$ (i.e., $\kappa_i > 0$; proposals outside this domain return recoverable `DomainError`):

```math
\begin{aligned}
\alpha_i &= \mu_i \kappa_i = -\frac{\mu_i(\mu_i^2 - \mu_i + \sigma_i^2)}{\sigma_i^2}, &
\beta_i &= (1 - \mu_i)\kappa_i = \frac{(\mu_i - 1)(\mu_i^2 - \mu_i + \sigma_i^2)}{\sigma_i^2}, \\[6pt]
\ell_{\mathrm{beta}} &= \sum_{i=1}^{2} \left[
-N_i \ln B(\alpha_i, \beta_i) + (\alpha_i - 1)\sum_{j=1}^{N_i} \ln x_{i,j} + (\beta_i - 1)\sum_{j=1}^{N_i} \ln(1 - x_{i,j})
\right].
\end{aligned}
\tag{2.6}
```

---

## 3. Parallel `nuts-rs` HMC, Meng–Wong Bridge Sampling & BMA Inference

### 3.1 Pure Log-Space Meng–Wong (1996) Iterative Fixed-Point Equation — Eq. `(3.1)`

**Code anchor:** `@method:robtt-bridge-iterate` (`robtt/bridge.rs :: meng_wong_iterate`).

Given $N_1$ posterior draws with unnormalized log-target and proposal densities $(\ln q_1^{(i)}, \ln g_1^{(i)})$ and $N_2$ proposal draws $(\ln q_2^{(j)}, \ln g_2^{(j)})$, define log-ratios $l_{1,i} = \ln q_1^{(i)} - \ln g_1^{(i)}$ and $l_{2,j} = \ln q_2^{(j)} - \ln g_2^{(j)}$ (with $l_{2,j} = -\infty$ whenever a proposal draw falls outside the valid likelihood/prior domain), and $s_1 = N_1 / (N_1 + N_2)$, $s_2 = N_2 / (N_1 + N_2)$. Starting from $\hat{\ell}^{(0)} = \mathrm{median}(l_1)$, `jaspBayesCore` iterates the Meng–Wong optimal bridge equation entirely in log-space until $\lvert \hat{\ell}^{(t+1)} - \hat{\ell}^{(t)} \rvert < \mathrm{tol}$ (default $\mathrm{tol} = 10^{-10}$, `max_iter = 1000`):

```math
\begin{aligned}
\hat{\ell}^{(t+1)}
&= \left[\mathrm{logsumexp}_{j=1}^{N_2}\!\left(-\mathrm{logaddexp}\bigl(\ln s_1,\ \ln s_2 + \hat{\ell}^{(t)} - l_{2,j}\bigr)\right) - \ln N_2\right] \\[4pt]
&\quad - \left[\mathrm{logsumexp}_{i=1}^{N_1}\!\left(-\mathrm{logaddexp}\bigl(\ln s_1 + l_{1,i},\ \ln s_2 + \hat{\ell}^{(t)}\bigr)\right) - \ln N_1\right].
\end{aligned}
\tag{3.1}
```

Because every summand is bounded above by $-\ln s_1$ (and $-\infty$ when $l_{2,j} = -\infty$), Eq. `(3.1)` is unconditionally immune to overflow or underflow for arbitrary log-likelihood scales.

---

### 3.2 Split-Chain Normal & Warp-III Symmetrized Proposals — Eq. `(3.2)`

**Code anchor:** `@method:robtt-bridge-warp3` (`robtt/bridge.rs :: bridge_sample_unconstrained`).

Matching `bridgesampling::bridge_sampler` (Gronau et al., 2017, 2020), every MCMC chain is split cleanly in half: the first half (`samples_4_fit`) estimates the unconstrained posterior mean $\hat{\mu}$ and Cholesky covariance factor $L$ ($\hat{\Sigma} = L L^\top$, with adaptive minimal ridge regularization only if numerically semi-definite), while the second half (`samples_4_iter`, size $N_1$) and $N_2 = N_1$ standard-normal proposal draws $z_2^{(j)} \sim \mathcal{N}(0, I_D)$ enter Eq. `(3.1)`:

```math
\begin{aligned}
\textbf{Normal:} &\quad
\ln g(\theta) = -\frac{D}{2}\ln(2\pi) - \sum_{d=1}^{D} \ln L_{dd} - \frac{1}{2}\lVert L^{-1}(\theta - \hat{\mu}) \rVert_2^2, \\[8pt]
\textbf{Warp-III:} &\quad
\ln \tilde{q}(z) = \sum_{d=1}^{D} \ln L_{dd} - \ln 2 + \mathrm{logaddexp}\bigl(\ln q(\hat{\mu} + L z),\ \ln q(\hat{\mu} - L z)\bigr), \\[4pt]
&\quad \ln \tilde{g}(z) = -\frac{D}{2}\ln(2\pi) - \frac{1}{2}\lVert z \rVert_2^2.
\end{aligned}
\tag{3.2}
```

Under Warp-III, $\int_{\mathbb{R}^D} \tilde{q}(z) dz = \frac{1}{2}Z + \frac{1}{2}Z = Z$ identically while symmetrizing skewed unconstrained posteriors (notably $\ln \nu_p$ and $\ln \sigma^2$) so $\tilde{q}$ has zero skewness, mean $0$, and covariance $I_D$.

---

### 3.3 Frühwirth-Schnatter (2004) Relative Mean-Squared Error — Eq. `(3.3)`

**Code anchor:** `@method:robtt-bridge-re2` (`robtt/bridge.rs :: compute_bridge_re2`).

At the converged estimate $\hat{\ell} = \ln \hat{Z}$, define the bounded bridge weights $f_{1,i} = (s_1 e^{l_{1,i} - \hat{\ell}} + s_2)^{-1}$ and $f_{2,j} = (s_1 + s_2 e^{\hat{\ell} - l_{2,j}})^{-1}$. Accounting for MCMC autocorrelation via the multi-chain Geyer initial positive/monotone sequence integrated autocorrelation time $\hat{\tau}_{f_1} \ge 1$ computed across split chain boundaries, the approximate relative MSE of $\hat{Z}$ (and asymptotic variance of $\ln \hat{Z}$) is:

```math
\widehat{\mathrm{RE}}^2 = \frac{\widehat{\mathrm{Var}}(f_2)}{N_2\,\bar{f}_2^2}
+ \frac{\hat{\tau}_{f_1}\,\widehat{\mathrm{Var}}(f_1)}{N_1\,\bar{f}_1^2},
\qquad
\widehat{\mathrm{CV}} = \sqrt{\widehat{\mathrm{RE}}^2}.
\tag{3.3}
```

---

### 3.4 Parallel `nuts-rs` HMC & Ensemble BMA — Eq. `(3.4)`

**Code anchors:** `@method:robtt-nuts-fit` (`robtt/sampler.rs :: fit_robtt_model`), `@method:robtt-ensemble-bma` (`robtt/ensemble.rs :: fit_robtt_ensemble`).

Each component model $m \in \lbrace 1, \dots, M \rbrace$ is initialized near the empirical moment-matched unconstrained center (with safe clamping for Beta/Lognormal/Gamma domains and jitter retry) and sampled in parallel via Rayon + `nuts-rs 0.19`. Models with $D \ge 3$ use `LowRankNutsSettings` (capturing posterior correlations among $(\mu, \sigma^2, \delta, \rho, \nu_p)$), while $D = 2$ models use `DiagNutsSettings`, with default `adapt_delta = 0.90` and `max_treedepth = 12`. Convergence diagnostics reuse Vehtari et al. (2021) rank-normalized split $\widehat{R}$, bulk-ESS, tail-ESS, and per-chain BFMI (`mixed/diagnostics.rs`).

Across the $M$ fitted models with prior weights $w_m > 0$ and bridge log marginal likelihoods $\hat{\ell}_m$, exact log-space BMA (`bma.rs :: compute_model_posteriors`, `inclusion_bfs`) computes posterior model probabilities, model odds $\mathrm{BF}_M$, and component inclusion Bayes factors for `Effect` ($\delta$ non-null), `Heterogeneity` ($\rho$ non-null), `Outliers` ($\nu$ non-null), plus any user-defined component masks:

```math
P(M_m \mid \text{data}) = \frac{w_m e^{\hat{\ell}_m}}{\sum_{k=1}^{M} w_k e^{\hat{\ell}_k}},
\qquad
\mathrm{BF}_{\mathrm{incl}}^{(c)}
= \frac{\sum_{m \in \mathcal{M}_c} P(M_m \mid \text{data}) \big/ \sum_{m \notin \mathcal{M}_c} P(M_m \mid \text{data})}{\sum_{m \in \mathcal{M}_c} P(M_m) \big/ \sum_{m \notin \mathcal{M}_c} P(M_m)}.
\tag{3.4}
```

Model-averaged and component-conditional posterior draws are mixed deterministically by largest-remainder (Hamilton) integer draw allocation proportional to $P(M_m \mid \text{data})$ (or $P(M_m \mid \text{data}, m \in \mathcal{M}_c)$ for conditional estimates) using stratified systematic sampling per model, and summarized into posterior mean, SD, median, equal-tailed Type-7 credible interval, and shortest Chen–Shao HPD interval (with infinity-aware quantiles for unconditional $\nu$ when Normal models are present).

---

## 4. Master Traceability Table

| Eq. | Mathematical Quantity | `@method:` Anchor | Rust Function | Verification Test | Max Observed Error vs. Oracle |
|---|---|---|---|---|---|
| `(0.1)` | Group $(\sigma_1, \sigma_2, \sigma_{\mathrm{pool}}, \mu_1, \mu_2)$ | `@method:robtt-group-params` | `CompiledRobttModel::constrain_params` | `verify_13_robtt.py` §2 | `7.06e-14` |
| `(0.2)` | Stan bijections & log-Jacobians | `@method:robtt-bijections` | `ParamBounds::constrain` | `verify_13_robtt.py` §2 + unit test | `< 1e-12` (round-trip) |
| `(0.3)` | Tail-stable log-CDFs & incomplete Beta/Gamma | `@method:robtt-special-cdf` | `log_std_normal_cdf`, `ln_beta_inc_reg`, `ln_gamma_inc_reg_p_q` | `verify_13_robtt.py` §1 + unit test | `1.33e-15` |
| `(0.4)` | Single-pass `Dual5` + `Dual1` exact gradients | `@method:robtt-logp-and-grad` | `CompiledRobttModel::eval_logp_and_grad` | `verify_13_robtt.py` §2 | `1.05e-13` |
| `(1.1)`–`(1.11)` | All 11 truncated prior log-PDFs | `@method:robtt-prior-logpdf` | `PriorSpec::logpdf` | `verify_13_robtt.py` §1 | `1.33e-15` |
| `(2.1)`–`(2.6)` | All 5 likelihoods + truncation + summary stats | `@method:robtt-likelihood` | `CompiledRobttModel::eval_logp_only` | `verify_13_robtt.py` §2 | `7.06e-14` |
| `(3.1)` | Pure log-space Meng–Wong fixed point | `@method:robtt-bridge-iterate` | `meng_wong_iterate` | `verify_13_robtt.py` §3 | `0.00e+00` |
| `(3.2)` | Split-chain Normal & Warp-III bridge sampling | `@method:robtt-bridge-warp3` | `bridge_sample_unconstrained` | `verify_13_robtt.py` §3 | `9.35e-04` (`log_ml`) |
| `(3.3)` | Frühwirth-Schnatter $\widehat{\mathrm{RE}}^2$ & $\widehat{\mathrm{CV}}$ | `@method:robtt-bridge-re2` | `compute_bridge_re2` | Rust unit tests | `< 1e-4` (exact Gaussian) |
| `(3.4)` | Parallel `nuts-rs` HMC & BMA ensemble inference | `@method:robtt-nuts-fit`, `@method:robtt-ensemble-bma` | `fit_robtt_model`, `fit_robtt_ensemble` | `verify_13_robtt.py` §3–§4 | `5.76e-04` (vs. exact JZS) |

---

## 5. Verified Numerical Checkpoints

Exact live-printed checkpoints from running [`verify/verify_13_robtt.py`](verify/verify_13_robtt.py) (50-digit `mpmath` vs. `jaspBayesCore` + R `stats`; total runtime `3.93s`, `37/37` passed):

| Eq. | Case | Quantity | `mpmath` (50-digit) | `jaspBayesCore` | Abs. Error | Reference R |
|---|---|---|---|---|---|---|
| `(1.1)` | Normal untrunc | `log p(x)` | `-1.4620434228871` | `-1.4620434228871` | `2.22e-16` (PASS) | — |
| `(1.1)` | Normal interval | `log p(x)` | `-1.0436508895733` | `-1.0436508895733` | `0.00e+00` (PASS) | `-1.043650889573` (`stats`) |
| `(1.1)` | Normal deep upper tail `[8, inf)` | `log p(x)` | `-2.0305013732901` | `-2.0305013732901` | `1.33e-15` (PASS) | — |
| `(1.1)` | Normal narrow tail `[6, 8]` | `log p(x)` | `-0.66216895267651` | `-0.6621689526765` | `6.66e-16` (PASS) | — |
| `(1.2)` | LogNormal interval | `log p(x)` | `-0.82481034642395` | `-0.8248103464239` | `0.00e+00` (PASS) | — |
| `(1.3)` | Cauchy lower-trunc | `log p(x)` | `-0.99905423793632` | `-0.9990542379363` | `0.00e+00` (PASS) | — |
| `(1.3)` | Cauchy interval `[10, 20]` | `log p(x)` | `-2.2816597351925` | `-2.2816597351925` | `4.44e-16` (PASS) | — |
| `(1.4)` | Student $t$ lower-trunc | `log p(x)` | `-0.77263623104658` | `-0.7726362310466` | `1.11e-16` (PASS) | `-0.772636231047` (`stats`) |
| `(1.4)` | Student $t$ upper-trunc | `log p(x)` | `-1.5129712744914` | `-1.5129712744914` | `4.44e-16` (PASS) | — |
| `(1.5)` | Gamma interval | `log p(x)` | `-0.83522182237319` | `-0.8352218223732` | `2.22e-16` (PASS) | `-0.835221822373` (`stats`) |
| `(1.6)` | InvGamma interval | `log p(x)` | `-0.36952391701741` | `-0.3695239170174` | `4.44e-16` (PASS) | — |
| `(1.7)` | Uniform `[a, b]` | `log p(x)` | `-1.6094379124341` | `-1.6094379124341` | `0.00e+00` (PASS) | — |
| `(1.8)` | Beta interval | `log p(x)` | `0.65275097821512` | `0.6527509782151` | `2.22e-16` (PASS) | `0.652750978215` (`stats`) |
| `(1.9)` | Exponential lower-trunc | `log p(x)` | `-0.90763573553251` | `-0.9076357355325` | `0.00e+00` (PASS) | `-0.907635735533` (`stats`) |
| `(1.9)` | Exponential interval | `log p(x)` | `-0.84866169297828` | `-0.8486616929783` | `1.11e-16` (PASS) | — |
| `(1.10)` | Jeffreys $\mu$ | `log p(x)` | `0.0` | `0.0000000000000` | `0.00e+00` (PASS) | — |
| `(1.11)` | Jeffreys $\sigma^2$ | `log p(x)` | `-0.8754687373539` | `-0.8754687373539` | `1.11e-16` (PASS) | — |
| `(2.1)` | Normal raw (H11) | `logp(u)` | `-17.429826956719` | `-17.429826956719` | `0.00e+00` (PASS) | — |
| `(2.1)` | Normal raw (H11) | `grad[-1]` (max err) | `-0.5395559648` | `-0.5395559648` | `3.55e-15` (PASS) | — |
| `(2.2)` | Normal summary stats (H11) | `logp(u)` | `-17.429826956719` | `-17.429826956719` | `0.00e+00` (PASS) | — |
| `(2.2)` | Normal summary stats (H11) | `grad[-1]` (max err) | `-0.5395559648` | `-0.5395559648` | `8.88e-16` (PASS) | — |
| `(2.3)` | Normal truncated (H11) | `logp(u)` | `-15.441028338344` | `-15.441028338344` | `1.78e-15` (PASS) | — |
| `(2.3)` | Normal truncated (H11) | `grad[-1]` (max err) | `0.8093618976` | `0.8093618976` | `8.88e-16` (PASS) | — |
| `(2.4)` | Student $t$ raw (H111, 5D) | `logp(u)` | `-17.093110835804` | `-17.093110835804` | `0.00e+00` (PASS) | — |
| `(2.4)` | Student $t$ raw (H111, 5D) | `grad[-1]` (max err) | `-2.628643257` | `-2.6286432573` | `5.33e-15` (PASS) | — |
| `(2.4)` | Student $t$ truncated (H111, 5D) | `logp(u)` | `-15.903836681142` | `-15.903836681142` | `1.78e-15` (PASS) | — |
| `(2.4)` | Student $t$ truncated (H111, 5D) | `grad[-1]` (max err) | `0.08063253362` | `0.0806325336` | `2.44e-15` (PASS) | — |
| `(2.5)` | Lognormal (H11) | `logp(u)` | `-13.065255028035` | `-13.065255028035` | `0.00e+00` (PASS) | — |
| `(2.5)` | Lognormal (H11) | `grad[-1]` (max err) | `-1.006660482` | `-1.0066604815` | `8.88e-15` (PASS) | — |
| `(2.5)` | Gamma (H11) | `logp(u)` | `-13.171797744432` | `-13.171797744432` | `1.60e-14` (PASS) | — |
| `(2.5)` | Gamma (H11) | `grad[-1]` (max err) | `-0.8318247067` | `-0.8318247067` | `1.05e-13` (PASS) | — |
| `(2.6)` | Beta (H11) | `logp(u)` | `0.81730093722555` | `0.817300937226` | `7.06e-14` (PASS) | — |
| `(2.6)` | Beta (H11) | `grad[-1]` (max err) | `-1.352286735` | `-1.3522867351` | `7.24e-14` (PASS) | — |
| `(3.1)` | Meng–Wong `+500` shift & `-inf` | `log_ml` | `499.992540459486` | `499.992540459486` | `0.00e+00` (PASS) | — |
| `(3.2)` | Normal–InvGamma (`normal`) | `log_ml` | `-20.93602744` | `-20.93659525` | `5.68e-04` (PASS) | — |
| `(3.2)` | Normal–InvGamma (`warp3`) | `log_ml` | `-20.93602744` | `-20.93509280` | `9.35e-04` (PASS) | — |
| `(3.4)` | RoBTT vs. JZS two-sample | `log BF_10` | `5.818326095` | `5.81890235` | `5.76e-04` (PASS) | `5.81832610` (`ttest_bf`) |

Additional ensemble checkpoints verified in the same run:
- **Robust 8-model Normal + Student $t$ ensemble (outlier-contaminated data):** $\mathrm{BF}_{\mathrm{Outliers}} = 5.42 \times 10^{6}$, $\mathrm{BF}_{\mathrm{Effect}} = 7.88 \times 10^{5}$, $\max \widehat{R} = 1.0163$.
- **Truncated 4-model Normal ensemble (`trunc = [-1.5, 2.5]`):** `1` out-of-range observation removed, $\mathrm{BF}_{\mathrm{Effect}} = 1.77 \times 10^{6}$, all models $\widehat{R} < 1.05$.
- **Full 12-model RoBTT ensemble benchmark (`4` chains $\times$ `1000` warmup + `2000` draws):** `0.786s` wall-clock in `--release` (`cargo test -p jaspbayes-core --lib robtt --release`).

---

## 6. Known Differences vs. Reference R Packages

| Aspect | `RoBTT 1.3.1` / `BayesTools` / `bridgesampling` | `jaspBayesCore` (`robtt`) | Impact |
|---|---|---|---|
| **Truncated Student $t$ normalization** | Upstream `inst/stan/t.stan` lines 123–124 evaluate `student_t_lcdf(trunc_i \| nu, mu_i, sigma_i)` using $\sigma_i$ instead of the likelihood scale $s_i = \sigma_i / \sqrt{\nu/(\nu - 2)}$, leaving the truncated $t$ density unnormalized. | Uses exact scale $s_i$ in both `student_t_lpdf` and `log_student_t_interval`, guaranteeing $\int_{l_i}^{u_i} p_t(x \mid \theta) dx = 1$. | Fixes improper normalization when combining Student $t$ likelihood with truncation (does not affect default truncated RoBTT, which uses Normal likelihood only). |
| **Bounds on $\mu, \sigma^2$ in `t.stan`** | Upstream `t.stan` hardcodes `real mu; real<lower=0> sigma2;` even when bounded priors are passed in `bounds_mu`/`bounds_sigma2`. | Intersects explicit prior truncation bounds with family natural bounds across all 5 families consistently. | Exact support enforcement for truncated priors on $\mu$ and $\sigma^2$ under Student $t$. |
| **HMC Mass Matrix Adaptation** | `rstan` defaults to diagonal mass matrix (`diag_e`) with `adapt_delta = 0.80`, `warmup = 5000`, `iter = 10000`. | `nuts-rs 0.19` with `LowRankNutsSettings` ($D \ge 3$) and `DiagNutsSettings` ($D = 2$), default `adapt_delta = 0.90`, plus exact $O(1)$ sufficient statistics for Normal/Lognormal/Gamma/Beta. | Matches posterior & marginal likelihoods to Monte Carlo precision while fitting a 12-model ensemble in ~1–2 seconds with zero R/Stan C++ compilation overhead. |
| **Bridge sampling fixed-point & error** | `bridgesampling::bridge_sampler` shifts by median $l^{\ast}$ in linear space and estimates $f_1$ spectral density via `coda::spectrum0.ar`. | Evaluates the Meng–Wong fixed point strictly in log-space (`logaddexp`/`logsumexp`) and estimates $\hat{\tau}_{f_1}$ via multi-chain Geyer initial positive/monotone sequence. | Identical fixed point to $< 10^{-13}$ with overflow/underflow immunity and deterministic multi-chain autocorrelation accounting. |
| **Uniform truncation** | `common_functions.stan` ignores `bounds` on `prior_type = 7` (relying on `BayesTools` already intersecting `[a, b]`). | Normalizes explicitly by $\min(b, U) - \max(a, L)$ (identical whenever $L \le a$ and $U \ge b$). | Strictly normalized even if caller passes tighter explicit truncation bounds. |

---

## 7. Primary References

- Bartoš, F., Maier, M., Quintana, D. S., & Wagenmakers, E.-J. (2024). *RoBTT: Robust Bayesian T-Test* (R package version 1.3.1). https://github.com/FBartos/RoBTT
- Frühwirth-Schnatter, S. (2004). Estimating marginal likelihoods for mixture and Markov switching models using bridge sampling techniques. *The Econometrics Journal*, 7(1), 143–167.
- Godmann, H. R., Bartoš, F., & Wagenmakers, E.-J. (2024). How to perform a truncated Bayesian t-test with RoBTT. *Behavior Research Methods*.
- Gronau, Q. F., Sarafoglou, A., Matzke, D., Ly, A., Boehm, U., Marsman, M., Leslie, D. S., Forster, J. J., Wagenmakers, E.-J., & Steingroever, H. (2017). A tutorial on bridge sampling. *Journal of Mathematical Psychology*, 81, 80–97.
- Gronau, Q. F., Singmann, H., & Wagenmakers, E.-J. (2020). `bridgesampling`: An R package for estimating normalizing constants. *Journal of Statistical Software*, 92(10), 1–29.
- Maier, M., Bartoš, F., Quintana, D. S., Dablander, F., van den Bergh, D., Marsman, M., Ly, A., & Wagenmakers, E.-J. (2024). Model-averaged Bayesian t-tests. *Psychonomic Bulletin & Review*.
- Meng, X.-L., & Schilling, S. (2002). Warp bridge sampling. *Journal of Computational and Graphical Statistics*, 11(3), 552–586.
- Meng, X.-L., & Wong, W. H. (1996). Simulating ratios of normalizing constants via a simple identity: A theoretical exploration. *Statistica Sinica*, 6(4), 831–860.
- Rouder, J. N., Speckman, P. L., Sun, D., Morey, R. D., & Iverson, G. (2009). Bayesian t tests for accepting and rejecting the null hypothesis. *Psychonomic Bulletin & Review*, 16(2), 225–237.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: An improved $\widehat{R}$ for assessing convergence of MCMC (with discussion). *Bayesian Analysis*, 16(2), 667–718.
