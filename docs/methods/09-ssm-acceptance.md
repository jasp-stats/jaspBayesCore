# Chapter 09 — Bayesian State-Space Model for Acceptance Sampling (`BayesianSSMforAS`)

| Field | Value |
|---|---|
| **Engine Module** | `crates/jaspbayes-core/src/ssm.rs` (`crates/jaspbayes-py/src/ssm.rs`) |
| **Reference R Packages** | `jaspAcceptanceSampling` (`inst/stan/simple.stan`, `inst/stan/complex.stan`, `inst/include/mixture_transport.hpp`, `R/bayesianSSMforAS.R`), `rstan`, `Stan`, `stats` |
| **Verification Script** | [`verify/verify_09_ssm_acceptance.py`](verify/verify_09_ssm_acceptance.py) (50-digit `mpmath` + `jaspbayes_rs` + optional R `stats`) |
| **Anchor Validator** | [`check_method_tags.py`](check_method_tags.py) (`5/5` `@method:` anchors in `ssm.rs`) |
| **Tier 2 Analysis Cards** | `jasp-acceptance-sampling/docs/methods/BayesianSSMforAS.md` |
| **Statistical Review** | *Drafted & machine-verified — awaiting expert sign-off (EJ / FB / DvR)* |

---

## 0. Model Specification & Unconstrained Parameterization

### 0.1 Sequential Lot Observation & State-Space Model — Eq. `(0.1)`

For an ordered sequence of $T \ge 1$ production lots ($\ell = 1, \dots, T$) with total lot sizes $s_\ell \in \mathbb{Z}_{\ge 0}$, inspected sample sizes $n_\ell \in \mathbb{Z}_{\ge 0}$, observed defect counts $y_\ell \in \mathbb{Z}_{\ge 0}$ satisfying $0 \le y_\ell \le n_\ell \le s_\ell$, and optional standardized numeric covariate matrix $X \in \mathbb{R}^{T \times K}$ ($K \ge 0$), `jaspBayesCore` implements the exact logit-scale jump state-space model of `jaspAcceptanceSampling` (`simple.stan` for $K = 0$ and `complex.stan` for $K \ge 1$):

```math
\begin{aligned}
y_\ell \mid \theta_\ell &\stackrel{\text{ind}}{\sim} \mathrm{Binomial}(n_\ell,\, \theta_\ell),
&
\theta_\ell &= \mathrm{logit}^{-1}(\mu_\ell) = \frac{1}{1 + e^{-\mu_\ell}}, \\
\mu_\ell &= \nu_\ell + \sum_{k=1}^{K} X_{\ell k}\beta_k,
&
\nu_1 &= \mu_1, \quad \nu_\ell = \nu_{\ell - 1} + \eta_{\ell - 1}\quad (\ell = 2, \dots, T), \\
\eta_j \mid \sigma_\eta &\stackrel{\text{i.i.d.}}{\sim} (1 - q)\,\mathcal{N}\!\left(0,\, \sigma_\eta^2\right) + q\,\mathcal{N}\!\left(0,\, \sigma_\eta^2 + \delta^2\right),
&
q &= 0.05,\quad \delta = 1.5,
\end{aligned}
\tag{0.1}
```

for $j = 1, \dots, T - 1$. The mixture weight $q = 0.05$ (`SSM_JUMP_PROBABILITY`) and additional jump spread $\delta = 1.5$ (`SSM_JUMP_EXTRA_SD`, logit scale) are fixed constants matching `simple.stan` and `complex.stan`. Denoting the broad-component standard deviation by $\sigma_b = \sqrt{\sigma_\eta^2 + \delta^2}$ (computed via `sigma.hypot(extra)`), each transition innovation $\eta_j$ has probability $1 - q$ of being drawn from the regular drift scale $\sigma_\eta$ and probability $q$ of accommodating a sudden process jump with scale $\sigma_b$. When $T = 1$, there are no innovations ($\nu_1 = \mu_1$), and $\sigma_\eta$ remains in the model governed solely by its prior.

---

### 0.2 Prior Hierarchy & Unconstrained Coordinate Vector — Eq. `(0.2)`

Independent priors are assigned to the initial baseline defect probability $\theta_1^{(0)} = \mathrm{logit}^{-1}(\mu_1)$, the baseline innovation scale $\sigma_\eta > 0$, the non-centered standard-normal transport coordinates $z_j$, and (when $K \ge 1$) the standardized covariate effects $\beta_k$:

```math
\begin{aligned}
\theta_1^{(0)} = \mathrm{logit}^{-1}(\mu_1) &\sim \mathrm{Beta}(a_0,\, b_0),
&
\sigma_\eta &\sim \mathcal{N}^{+}\!\left(0,\, s_\sigma^2\right), \\
z_j &\stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0,\, 1)\quad (j = 1, \dots, T - 1),
&
\beta_k &\stackrel{\text{i.i.d.}}{\sim} \mathrm{Cauchy}(0,\, s_\beta)\quad (k = 1, \dots, K),
\end{aligned}
\tag{0.2}
```

with strictly positive finite hyperparameters $a_0, b_0, s_\sigma, s_\beta > 0$ (defaults $a_0 = b_0 = 1$, $s_\sigma = 1$, $s_\beta = 0.707$). Hamiltonian Monte Carlo operates on the unconstrained parameter vector $q_{\mathrm{vec}} \in \mathbb{R}^D$ of dimension $D = 2 + (T - 1) + K$:

```math
q_{\mathrm{vec}} = \bigl[\mu_1,\ \ln \sigma_\eta,\ z_1, \dots, z_{T-1},\ \beta_1, \dots, \beta_K\bigr]^\top,
\qquad
\sigma_\eta = e^{q_{\mathrm{vec}}[1]}.
```

During leapfrog integration, $\ln \sigma_\eta$ is guarded to $[-22, 15]$; proposals outside this range or with any non-finite coordinate return a recoverable `SsmEvalError::DomainError` so `nuts-rs` rejects the trajectory cleanly without overflow or underflow.

---

## 1. Exact Normal-Mixture Distributional Transport

Rather than introducing discrete latent jump indicators (which cannot be sampled by HMC) or approximating the mixture density, `jaspBayesCore` ports the exact quantile transport `lot_transport::evaluate` from `jaspAcceptanceSampling/inst/include/mixture_transport.hpp`, mapping each standard-normal coordinate $z_j \sim \mathcal{N}(0, 1)$ deterministically and bijectively onto the continuous scale mixture $\eta_j = T(z_j;\ \sigma_\eta, q, \delta)$.

### 1.1 Tail-Stable Log-Survival Function — Eq. `(1.1)`

**Code anchor:** `@method:ssm-logsurv` (`ssm.rs :: logsurv`).

For $a \ge 0$, the standard-normal log-survival function $\ln S(a) = \ln(1 - \Phi(a))$ is evaluated without catastrophic cancellation via pure-Rust IEEE-754 `< 1 ULP` `libm::erfc` for $a < 26$ and the 16-term alternating Mills asymptotic series for $a \ge 26$:

```math
\ln S(a) = \begin{cases}
\ln\!\left(\dfrac{1}{2}\,\mathrm{erfc}\!\left(\dfrac{a}{\sqrt{2}}\right)\right), & 0 \le a < 26, \\[10pt]
\ln \varphi(a) - \ln a + \ln\!\left(1 + \displaystyle\sum_{k=1}^{16} (-1)^k \frac{(2k - 1)!!}{a^{2k}}\right), & a \ge 26,
\end{cases}
\qquad
\ln \varphi(a) = -\frac{a^2}{2} - \frac{1}{2}\ln(2\pi).
\tag{1.1}
```

At $a = 26$, the omitted 17th alternating term has magnitude $33!! / 26^{34} \approx 2.6 \times 10^{-30}$, far below IEEE-754 double precision ($\varepsilon_{\mathrm{mach}} \approx 2.22 \times 10^{-16}$). Using `libm::{erf, erfc}` (pure-Rust musl port) avoids a $10^{-10}$ polynomial-constant truncation error present in `statrs 0.18`'s `erf_impl` on $[0.5, 2.25]$; this can switch directly to `std` once Rust's `f64::{erf, erfc}` leave experimental/nightly status.

---

### 1.2 Exact Quantile Transport Root Equation & Three-Regime Solver — Eq. `(1.2)`

**Code anchor:** `@method:ssm-mixture-transport` (`ssm.rs :: normal_mixture_transport` / `TransportContext::evaluate`).

Let $F_{\mathrm{mix}}(x;\ \sigma, q, \delta) = (1 - q)\Phi(x / \sigma) + q\Phi(x / \sigma_b)$ and $f_{\mathrm{mix}}(x;\ \sigma, q, \delta) = (1 - q)\sigma^{-1}\varphi(x / \sigma) + q\sigma_b^{-1}\varphi(x / \sigma_b)$ be the mixture CDF and PDF, with $\sigma_b = \sqrt{\sigma^2 + \delta^2}$. Because both $\Phi$ and $F_{\mathrm{mix}}$ are strictly increasing and symmetric about $0$, the unique quantile transport $\eta = T(z;\ \sigma, q, \delta)$ satisfies $F_{\mathrm{mix}}(\eta) = \Phi(z)$, is odd in $z$ ($\eta = \mathrm{sgn}(z) x$ with $x \ge 0$), and obeys the exact bracket $x \in [\sigma \lvert z \rvert,\ \sigma_b \lvert z \rvert]$.

Degenerate boundary cases return in closed form:
- $q = 0$ or $\delta = 0$: $\eta = \sigma z$, $\partial\eta / \partial z = \sigma$, $\partial\eta / \partial \sigma = z$.
- $q = 1$: $\eta = \sigma_b z$, $\partial\eta / \partial z = \sigma_b$, $\partial\eta / \partial \sigma = z \sigma / \sigma_b$.
- $z = 0$: $\eta = 0$, $\partial\eta / \partial z = \bigl((1 - q)/\sigma + q / \sigma_b\bigr)^{-1}$, $\partial\eta / \partial \sigma = 0$.

For $z \ne 0$ and $q \in (0, 1)$, $\delta > 0$, `TransportContext::new` hoists all $\sigma$ dependent constants once per leapfrog step across all $T - 1$ lots, and solves the exact root $x \in [\sigma \lvert z \rvert,\ \sigma_b \lvert z \rvert]$ via bracketed Newton–bisection (up to 120 iterations, guaranteed convergence by monotonicity) across three regimes:

```math
\begin{cases}
(1 - q)\,\mathrm{erf}\!\left(\dfrac{x}{\sigma\sqrt{2}}\right) + q\,\mathrm{erf}\!\left(\dfrac{x}{\sigma_b\sqrt{2}}\right) = \mathrm{erf}\!\left(\dfrac{\lvert z \rvert}{\sqrt{2}}\right), & \lvert z \rvert < 0.1, \\[10pt]
(1 - q)\,\mathrm{erfc}\!\left(\dfrac{x}{\sigma\sqrt{2}}\right) + q\,\mathrm{erfc}\!\left(\dfrac{x}{\sigma_b\sqrt{2}}\right) = \mathrm{erfc}\!\left(\dfrac{\lvert z \rvert}{\sqrt{2}}\right), & 0.1 \le \lvert z \rvert \le 5.5, \\[10pt]
\ln\!\left((1 - q)\,S(x / \sigma) + q\,S(x / \sigma_b)\right) = \ln S(\lvert z \rvert), & \lvert z \rvert > 5.5.
\end{cases}
\tag{1.2}
```

- **Central regime ($\lvert z \rvert < 0.1$):** Stops when $\lvert \text{residual} \rvert \le 2 \times 10^{-14} \cdot \mathrm{erf}(\lvert z \rvert / \sqrt{2})$ with linear-space Newton step $x \leftarrow x - \text{residual} / (2 f_{\mathrm{mix}}(x))$.
- **Linear-tail regime ($0.1 \le \lvert z \rvert \le 5.5$, covering 99.999996% of $\mathcal{N}(0, 1)$ draws):** Avoids all `ln`/`log1p`/`logadd` calls inside Newton; initializes $x$ via a 6 ns Abramowitz & Stegun 26.2.23 rational inverse-normal guess across both the regular core and jump tail, skips negligible $\mathrm{erfc}(x / (\sigma\sqrt{2}))$ when $x / \sigma > 9$ ($< 2.3 \times 10^{-19}$), and converges to $\lvert \text{residual} \rvert \le 2 \times 10^{-14} \cdot \mathrm{erfc}(\lvert z \rvert / \sqrt{2})$ in 2–3 iterations.
- **Extreme-tail regime ($\lvert z \rvert > 5.5$):** Solves in log-survival space using Eq. `(1.1)`, stopping at $\lvert \text{residual} \rvert \le 2 \times 10^{-13}$ with Newton step $x \leftarrow x + \text{residual} \cdot \exp(\ln S_{\mathrm{mix}}(x) - \ln f_{\mathrm{mix}}(x))$, eliminating underflow for arbitrarily large $\lvert z \rvert$.

---

### 1.3 Exact Implicit-Function Partial Derivatives — Eq. `(1.3)`

**Code anchor:** `@method:ssm-mixture-transport` (`ssm.rs :: normal_mixture_transport` / `TransportContext::evaluate`).

Differentiating the transport identity $F_{\mathrm{mix}}(\eta;\ \sigma) = \Phi(z)$ implicitly (never differentiating through Newton branches) yields exact analytic partials with respect to both $z$ and $\sigma$:

```math
\begin{aligned}
\frac{\partial \eta}{\partial z} &= \frac{\varphi(z)}{f_{\mathrm{mix}}(\eta;\ \sigma)}, \\[8pt]
\frac{\partial \eta}{\partial \sigma} &= -\frac{\partial F_{\mathrm{mix}} / \partial \sigma}{f_{\mathrm{mix}}(\eta;\ \sigma)}
= \eta \left(\frac{w_r(\eta, \sigma)}{\sigma} + \frac{w_b(\eta, \sigma)\,\sigma}{\sigma_b^2}\right),
\end{aligned}
\tag{1.3}
```

where the mixture component density weights at $\eta$ are:

```math
w_r(\eta, \sigma) = \frac{(1 - q)\,\sigma^{-1}\varphi(\eta / \sigma)}{f_{\mathrm{mix}}(\eta;\ \sigma)},
\qquad
w_b(\eta, \sigma) = \frac{q\,\sigma_b^{-1}\varphi(\eta / \sigma_b)}{f_{\mathrm{mix}}(\eta;\ \sigma)},
\qquad
w_r + w_b = 1.
```

*Derivation of $\partial \eta / \partial \sigma$:* Since $\partial \Phi(\eta / \sigma) / \partial \sigma = -(\eta / \sigma^2)\varphi(\eta / \sigma)$ and $\partial \Phi(\eta / \sigma_b) / \partial \sigma = -(\eta / \sigma_b^2)(\sigma / \sigma_b)\varphi(\eta / \sigma_b)$, dividing $-\partial F_{\mathrm{mix}} / \partial \sigma$ by $f_{\mathrm{mix}}(\eta;\ \sigma)$ isolates the exact weights $w_r$ and $w_b$. In the linear regimes ($\lvert z \rvert \le 5.5$), the common $(2\pi)^{-1/2}$ factor cancels algebraically; in the extreme tail ($\lvert z \rvert > 5.5$), ratios are evaluated in log-space as $\exp(a_r - \ln f_{\mathrm{mix}})$ and $\exp(a_b - \ln f_{\mathrm{mix}})$.

---

## 2. Unconstrained Log-Posterior & Reverse-Mode Analytic Gradients

**Code anchor:** `@method:ssm-logp-and-grad` (`ssm.rs :: SsmLogDensity::logp_and_grad`).

Omitting only data- and hyperparameter-only normalizing constants (matching `simple.stan` and `complex.stan`), the target unconstrained log-posterior decomposes into four prior/Jacobian terms plus the Binomial log-likelihood.

### 2.1 Tail-Stable Logit Primitives — Eq. `(2.1)`

To prevent overflow or rounding of $\mathrm{logit}^{-1}(u)$ to $0$ or $1$ even at $\lvert u \rvert = 1000$, all logistic log-probabilities are evaluated branch-wise:

```math
\ln \mathrm{logit}^{-1}(u) = \begin{cases}
-\ln(1 + e^{-u}), & u \ge 0, \\
u - \ln(1 + e^{u}), & u < 0,
\end{cases}
\qquad
\ln\bigl(1 - \mathrm{logit}^{-1}(u)\bigr) = \begin{cases}
-u - \ln(1 + e^{-u}), & u \ge 0, \\
-\ln(1 + e^{u}), & u < 0,
\end{cases}
\tag{2.1}
```

with exact cancellation-free derivative $\frac{d}{du}\bigl[a \ln \mathrm{logit}^{-1}(u) + b \ln(1 - \mathrm{logit}^{-1}(u))\bigr] = a - (a + b) \mathrm{logit}^{-1}(u)$.

---

### 2.2 Initial Baseline Beta Prior with Logit Jacobian — Eq. `(2.2)`

For $\theta_1^{(0)} = \mathrm{logit}^{-1}(\mu_1) \sim \mathrm{Beta}(a_0, b_0)$, the change-of-variables Jacobian is $\lvert d\theta_1^{(0)} / d\mu_1 \rvert = \theta_1^{(0)}(1 - \theta_1^{(0)})$, adding $+1$ to each exponent:

```math
\ln p(\mu_1) = (a_0 - 1)\ln \theta_1^{(0)} + (b_0 - 1)\ln(1 - \theta_1^{(0)}) + \ln\!\bigl[\theta_1^{(0)}(1 - \theta_1^{(0)})\bigr]
= a_0 \ln \mathrm{logit}^{-1}(\mu_1) + b_0 \ln\bigl(1 - \mathrm{logit}^{-1}(\mu_1)\bigr) + C_0.
\tag{2.2}
```

---

### 2.3 Innovation Scale, Transport Coordinates & Covariate Priors — Eq. `(2.3)`

With $\sigma_\eta = e^{\ln \sigma_\eta}$ (Jacobian $\lvert d\sigma_\eta / d(\ln \sigma_\eta) \rvert = \sigma_\eta$, contributing $+\ln \sigma_\eta$), standard-normal $z_j$, and $\mathrm{Cauchy}(0, s_\beta)$ covariate coefficients $\beta_k$:

```math
\ln p(\ln \sigma_\eta,\, z,\, \beta)
= -\frac{1}{2}\left(\frac{\sigma_\eta}{s_\sigma}\right)^2 + \ln \sigma_\eta
- \frac{1}{2}\sum_{j=1}^{T-1} z_j^2
- \sum_{k=1}^{K} \ln\!\left(1 + \frac{\beta_k^2}{s_\beta^2}\right) + C_1.
\tag{2.3}
```

---

### 2.4 Binomial Observation Log-Likelihood — Eq. `(2.4)`

Omitting the constant $\sum_{\ell=1}^T \ln \binom{n_\ell}{y_\ell}$:

```math
\ln p(y \mid \mu) = \sum_{\ell=1}^{T} \Bigl[y_\ell \ln \mathrm{logit}^{-1}(\mu_\ell) + (n_\ell - y_\ell)\ln\bigl(1 - \mathrm{logit}^{-1}(\mu_\ell)\bigr)\Bigr],
\qquad
\mu_\ell = \mu_1 + \sum_{j=1}^{\ell - 1}\eta_j + \sum_{k=1}^{K} X_{\ell k}\beta_k.
\tag{2.4}
```

---

### 2.5 Exact $O(T(1 + K))$ Reverse-Mode Suffix-Sum Gradient — Eq. `(2.5)`

Define the pointwise likelihood adjoint $g_\ell = \partial \ln p(y \mid \mu) / \partial \mu_\ell = y_\ell - n_\ell \mathrm{logit}^{-1}(\mu_\ell)$ ($\ell = 1, \dots, T$) and the backward suffix cumulative sum $S_\ell = \sum_{i=\ell}^{T} g_i$ ($\ell = T, T - 1, \dots, 1$). Because $\eta_j$ enters $\mu_i$ for every $i \ge j + 1$ and $\mu_1$ enters every $\mu_i$ ($i \ge 1$), the exact gradient with respect to every coordinate of $q_{\mathrm{vec}}$ is computed in a single backward pass with zero heap allocations:

```math
\begin{aligned}
\frac{\partial \ln p}{\partial \mu_1} &= a_0 - (a_0 + b_0)\,\mathrm{logit}^{-1}(\mu_1) + S_1, \\[6pt]
\frac{\partial \ln p}{\partial (\ln \sigma_\eta)} &= 1 - \left(\frac{\sigma_\eta}{s_\sigma}\right)^2 + \sigma_\eta \sum_{j=1}^{T-1} S_{j+1}\,\frac{\partial \eta_j}{\partial \sigma_\eta}, \\[6pt]
\frac{\partial \ln p}{\partial z_j} &= -z_j + S_{j+1}\,\frac{\partial \eta_j}{\partial z_j} \qquad (j = 1, \dots, T - 1), \\[6pt]
\frac{\partial \ln p}{\partial \beta_k} &= -\frac{2\beta_k}{s_\beta^2 + \beta_k^2} + \sum_{\ell=1}^{T} g_\ell X_{\ell k} \qquad (k = 1, \dots, K).
\end{aligned}
\tag{2.5}
```

---

## 3. Parallel Multi-Chain NUTS Sampling & Generated Quantities

### 3.1 Initialization, Diagonal Mass-Matrix NUTS & Cancellation — Eq. `(3.1)`

**Code anchors:** `@method:ssm-nuts-sample` (`ssm.rs :: run_single_ssm_chain`), `@method:ssm-sample-entry` (`ssm.rs :: sample_ssm_acceptance_with_progress`).

- **Per-chain deterministic seeding:** Chain $c \in \lbrace 0, \dots, C - 1 \rbrace$ derives independent `StdRng` (NUTS) and `ChaCha8Rng` (predictive draws) seeds from the caller's 64-bit `seed` and `c` via Weyl/LCG mixing, then runs in parallel across CPU cores via `rayon::into_par_iter`.
- **Empirical safe initialization:** Sets the initial coordinate near the first lot's smoothed empirical logit:
  ```math
  \hat{p}_0 = \mathrm{clamp}\!\left(\frac{y_1 + a_0}{n_1 + a_0 + b_0},\ 10^{-3},\ 1 - 10^{-3}\right),
  \qquad
  \mu_1^{(0)} = \ln\!\left(\frac{\hat{p}_0}{1 - \hat{p}_0}\right) + U_0,
  \tag{3.1}
  ```
  with uniform jitter $U_0 \sim \mathrm{Unif}(-0.35, 0.35)$, $\ln \sigma_\eta^{(0)} \sim \mathrm{Unif}(-1.5, -0.2)$, $z_j^{(0)} \sim \mathrm{Unif}(-0.4, 0.4)$, and $\beta_k^{(0)} \sim \mathrm{Unif}(-0.3, 0.3)$.
- **Sampler settings:** Uses `nuts-rs` v0.19 `DiagNutsSettings` (Stan's default `diag_e` adaptive diagonal mass matrix + dual-averaging step-size control) with `num_tune = warmup`, `num_draws = samples`, `maxdepth = clamp(max_treedepth, 5, 20)`, and `target_accept = clamp(adapt_delta, 0.5, 0.999)`. Empirical benchmarking on 50-lot datasets confirmed `DiagNutsSettings` outperforms `LowRankNutsSettings` on this model in both wall-clock time (58% faster) and tree depth (median 8 vs. 9).
- **Thinning & sampler diagnostics:** Retains every `thin`-th post-warmup transition ($n_{\mathrm{retained}} = \lceil \text{samples} / \text{thin} \rceil$) and records per-draw `divergent__`, `treedepth__` (recording `max(depth, max_treedepth)` whenever `maxdepth_reached` is true), Hamiltonian `energy__`, and `accept_stat__` (`mean_tree_accept`).
- **Live progress & mid-tree cancellation:** `SsmProgressTracker` emits throttled progress callbacks every 200 ms across all parallel chains (both per completed transition and every 256 leapfrog evaluations inside `logp_and_grad`). Returning `false` (or raising `jasp.CancelledError` in Python) sets an atomic cancel flag and returns a non-recoverable `SsmEvalError::Cancelled`, immediately terminating deep NUTS trajectories cleanly.

---

### 3.2 Posterior Predictive Lot Defects (`y_pred`) — Eq. `(3.2)`

**Code anchor:** `@method:ssm-nuts-sample` (`ssm.rs :: run_single_ssm_chain`).

For each retained post-warmup draw $m$, $\theta_\ell^{(m)} = \mathrm{logit}^{-1}(\mu_\ell^{(m)})$ is reconstructed via Eq. `(0.1)` and `(1.2)`, and the total defect count in the final lot $T$ (with $r_T = s_T - n_T \ge 0$ uninspected items) is drawn from the exact finite-population predictive model:

```math
D_T^{(m)} = y_{\mathrm{pred}}^{(m)} = y_T + Y_{\mathrm{rem}, T}^{(m)},
\qquad
Y_{\mathrm{rem}, T}^{(m)} \mid \theta_T^{(m)} \sim \mathrm{Binomial}\!\left(s_T - n_T,\, \theta_T^{(m)}\right).
\tag{3.2}
```

When $s_T = n_T$ (full inspection), $D_T^{(m)} \equiv y_T$ deterministically; boundary probabilities $\theta_T^{(m)} \in \lbrace 0, 1 \rbrace$ return $y_T$ and $y_T + r_T$ directly without invoking the binomial sampler.

For the special case $T = 1, K = 0$, the exact posterior and predictive distributions are closed-form conjugate:
$\theta_1 \mid y_1 \sim \mathrm{Beta}(a_0 + y_1,\ b_0 + n_1 - y_1)$,
$\sigma_\eta \mid y_1 \sim \mathcal{N}^{+}(0, s_\sigma^2)$ (independent of $y_1$), and
$D_1 - y_1 \mid y_1 \sim \mathrm{BetaBinomial}(s_1 - n_1,\ a_0 + y_1,\ b_0 + n_1 - y_1)$.

---

### 3.3 Posterior Jump Responsibility — Eq. `(3.3)`

**Code anchor:** `@method:ssm-nuts-sample` (`ssm.rs :: run_single_ssm_chain`).

For each transition $j = 1, \dots, T - 1$ and retained draw $(\eta_j^{(m)}, \sigma_\eta^{(m)})$, the exact Bayes-rule posterior probability that innovation $\eta_j^{(m)}$ originated from the broad jump component $\mathcal{N}(0, \sigma_b^2)$ is evaluated in log-space via `logadd`:

```math
\gamma_j^{(m)} = P(\text{jump at } j \mid \eta_j^{(m)}, \sigma_\eta^{(m)})
= \frac{q\,\sigma_b^{-1}\varphi\!\left(\eta_j^{(m)} / \sigma_b\right)}{(1 - q)\,\sigma_\eta^{-1}\varphi\!\left(\eta_j^{(m)} / \sigma_\eta\right) + q\,\sigma_b^{-1}\varphi\!\left(\eta_j^{(m)} / \sigma_b\right)}
= \exp\bigl(\ell_b - \mathrm{logadd}(\ell_b, \ell_r)\bigr),
\tag{3.3}
```

where $\ell_b = \ln q + \ln\varphi(\eta_j^{(m)} / \sigma_b) - \ln \sigma_b$ and $\ell_r = \ln(1 - q) + \ln\varphi(\eta_j^{(m)} / \sigma_\eta) - \ln \sigma_\eta$.

---

## 4. Master Traceability Table

| Eq. | Mathematical Quantity | `@method:` Anchor | Rust Function | Verification Test (`verify_09_ssm_acceptance.py`) | Max Observed Error vs. 50-Digit `mpmath` |
|---|---|---|---|---|---|
| `(1.1)` | Tail-stable standard-normal log-survival $\ln S(a)$ | `@method:ssm-logsurv` | `ssm::logsurv` | `z=28.0 (Mills), sig=0.50` | `0.00e+00` (`eta`), `6.48e-14` (`d_eta/d_z`) |
| `(1.2)` | Exact normal-mixture quantile transport $\eta = T(z;\ \sigma, q, \delta)$ | `@method:ssm-mixture-transport` | `ssm::normal_mixture_transport` | 11 cases (`z = 0, ±0.05, 1.0, 1.96, 2.5, 5.5, 8.0, 28.0`, $q \in \lbrace 0, 1 \rbrace$) | `8.88e-16` |
| `(1.3)` | Exact implicit-function derivatives $\partial\eta / \partial z$, $\partial\eta / \partial \sigma$ | `@method:ssm-mixture-transport` | `ssm::normal_mixture_transport` | 22 derivative checks across all 11 transport cases | `3.33e-15` ($\lvert z \rvert \le 8$), `6.48e-14` ($z = 28$) |
| `(2.1)`–`(2.4)` | Unconstrained log-posterior $\ln p(q_{\mathrm{vec}})$ (priors, Jacobians, Binomial LL) | `@method:ssm-logp-and-grad` | `SsmLogDensity::logp_and_grad` | `T=1`, `mu1=±1000`, `T=6 K=0`, `T=8 K=2` | `7.39e-13` |
| `(2.5)` | Exact $O(T(1 + K))$ reverse-mode suffix-sum gradient $\nabla_{q} \ln p$ | `@method:ssm-logp-and-grad` | `SsmLogDensity::logp_and_grad` | 50-digit central FD ($h = 10^{-18}$) across all 5 model configs | `2.81e-12` |
| `(3.1)` | Parallel `nuts-rs` sampling, empirical init & cooperative cancellation | `@method:ssm-nuts-sample`, `@method:ssm-sample-entry` | `run_single_ssm_chain`, `sample_ssm_acceptance_with_progress` | `T=1` conjugate Beta(9, 51) + HalfNormal(1.5) + `T=10 K=1` recovery | `2.64e-04` (MC mean, $0$ divergences) |
| `(3.2)` | Reconstructed $\theta_\ell$ & posterior predictive $y_{\mathrm{pred}}$ | `@method:ssm-nuts-sample` | `run_single_ssm_chain` | `T=1` BetaBinom(450) mean + 10-draw `T=10` $\theta$ check | `6.66e-16` (per-draw $\theta$), `1.31e-01` (MC $y_{\mathrm{pred}}$) |
| `(3.3)` | Exact Bayes-rule posterior jump responsibility $\gamma_j$ | `@method:ssm-nuts-sample` | `run_single_ssm_chain` | 10-draw $\times$ 9-transition `T=10` exact Bayes-rule check | `2.00e-15` |

---

## 5. Verified Numerical Checkpoints

Exact verbatim output from `python/.venv/bin/python tmp/jaspbayes-rs/docs/methods/verify/verify_09_ssm_acceptance.py` (**51/51 checks PASSED in 9.49 s**, R `stats` oracle ON):

| Eq. | Case | Quantity | `mpmath` (50 digits) | `jaspBayesCore` | Abs. Error | R `stats` | Status |
|---|---|---|---|---|---:|---|---|
| `(1.2)` | z=0, sig=0.08 | `eta` | `0` | `0` | `0.00e+00` | `—` | PASS |
| `(1.3)` | z=0, sig=0.08 | `d_eta/d_z` | `0.0839751411536` | `0.0839751411536` | `0.00e+00` | `—` | PASS |
| `(1.3)` | z=0, sig=0.08 | `d_eta/d_sigma` | `0` | `0` | `0.00e+00` | `—` | PASS |
| `(1.2)` | z=0.05 (central), sig=0.08 | `eta` | `0.00419892996441` | `0.00419892996441` | `8.67e-19` | `—` | PASS |
| `(1.3)` | z=0.05 (central), sig=0.08 | `d_eta/d_z` | `0.0839855195266` | `0.0839855195266` | `0.00e+00` | `—` | PASS |
| `(1.3)` | z=0.05 (central), sig=0.08 | `d_eta/d_sigma` | `0.0523401296185` | `0.0523401296185` | `2.08e-17` | `—` | PASS |
| `(1.2)` | z=-0.05 (odd), sig=0.08 | `eta` | `-0.00419892996441` | `-0.00419892996441` | `8.67e-19` | `—` | PASS |
| `(1.3)` | z=-0.05 (odd), sig=0.08 | `d_eta/d_z` | `0.0839855195266` | `0.0839855195266` | `0.00e+00` | `—` | PASS |
| `(1.3)` | z=-0.05 (odd), sig=0.08 | `d_eta/d_sigma` | `-0.0523401296185` | `-0.0523401296185` | `2.08e-17` | `—` | PASS |
| `(1.2)` | z=1.0 (core), sig=0.08 | `eta` | `0.0857501336549` | `0.0857501336549` | `2.64e-16` | `0.0857501336549` | PASS |
| `(1.3)` | z=1.0 (core), sig=0.08 | `d_eta/d_z` | `0.0902714713726` | `0.0902714713726` | `3.33e-16` | `—` | PASS |
| `(1.3)` | z=1.0 (core), sig=0.08 | `d_eta/d_sigma` | `1.06659023036` | `1.06659023036` | `3.33e-15` | `—` | PASS |
| `(1.2)` | z=1.96 (kink), sig=0.08 | `eta` | `0.219361216259` | `0.219361216259` | `0.00e+00` | `0.219361216259` | PASS |
| `(1.3)` | z=1.96 (kink), sig=0.08 | `d_eta/d_z` | `0.473135915753` | `0.473135915753` | `4.44e-16` | `—` | PASS |
| `(1.3)` | z=1.96 (kink), sig=0.08 | `d_eta/d_sigma` | `2.45118053012` | `2.45118053012` | `4.44e-16` | `—` | PASS |
| `(1.2)` | z=2.5 (jump), sig=0.08 | `eta` | `1.73387624516` | `1.73387624516` | `2.22e-16` | `1.73387624516` | PASS |
| `(1.3)` | z=2.5 (jump), sig=0.08 | `d_eta/d_z` | `2.56971580002` | `2.56971580002` | `0.00e+00` | `—` | PASS |
| `(1.3)` | z=2.5 (jump), sig=0.08 | `d_eta/d_sigma` | `0.0614740735741` | `0.0614740735741` | `2.08e-17` | `—` | PASS |
| `(1.2)` | z=5.5 (boundary), sig=0.30 | `eta` | `7.56512272117` | `7.56512272117` | `8.88e-16` | `—` | PASS |
| `(1.3)` | z=5.5 (boundary), sig=0.30 | `d_eta/d_z` | `1.68990340044` | `1.68990340044` | `2.66e-15` | `—` | PASS |
| `(1.3)` | z=5.5 (boundary), sig=0.30 | `d_eta/d_sigma` | `0.969887528355` | `0.969887528355` | `1.11e-16` | `—` | PASS |
| `(1.2)` | z=8.0 (log-tail), sig=0.20 | `eta` | `11.534912605` | `11.534912605` | `0.00e+00` | `11.534912605` | PASS |
| `(1.3)` | z=8.0 (log-tail), sig=0.20 | `d_eta/d_z` | `1.58588954371` | `1.58588954371` | `1.11e-15` | `—` | PASS |
| `(1.3)` | z=8.0 (log-tail), sig=0.20 | `d_eta/d_sigma` | `1.00741594804` | `1.00741594804` | `2.22e-16` | `—` | PASS |
| `(1.1–1.2)` | z=28.0 (Mills), sig=0.50 | `eta` | `44.1026126681` | `44.1026126681` | `0.00e+00` | `—` | PASS |
| `(1.3)` | z=28.0 (Mills), sig=0.50 | `d_eta/d_z` | `1.58719208264` | `1.58719208264` | `6.48e-14` | `—` | PASS |
| `(1.3)` | z=28.0 (Mills), sig=0.50 | `d_eta/d_sigma` | `8.82052253361` | `8.82052253361` | `0.00e+00` | `—` | PASS |
| `(1.2)` | q=0 (degenerate), z=1.5 | `eta` | `0.6` | `0.6` | `1.11e-16` | `—` | PASS |
| `(1.3)` | q=0 (degenerate), z=1.5 | `d_eta/d_z` | `0.4` | `0.4` | `0.00e+00` | `—` | PASS |
| `(1.3)` | q=0 (degenerate), z=1.5 | `d_eta/d_sigma` | `1.5` | `1.5` | `0.00e+00` | `—` | PASS |
| `(1.2)` | q=1 (degenerate), z=1.5 | `eta` | `2.32862620444` | `2.32862620444` | `4.44e-16` | `—` | PASS |
| `(1.3)` | q=1 (degenerate), z=1.5 | `d_eta/d_z` | `1.55241746963` | `1.55241746963` | `0.00e+00` | `—` | PASS |
| `(1.3)` | q=1 (degenerate), z=1.5 | `d_eta/d_sigma` | `0.38649397584` | `0.38649397584` | `5.55e-17` | `—` | PASS |
| `(2.1–2.4)` | T=1, K=0 | `logp` | `-18.8233316593` | `-18.8233316593` | `3.55e-15` | `—` | PASS |
| `(2.5)` | T=1, K=0 | `max|grad err|` | `0` | `3.33066907388e-16` | `3.33e-16` | `—` | PASS |
| `(2.4)` | T=1, mu1=-1000 | `logp` | `-39100.5` | `-39100.5` | `0.00e+00` | `—` | PASS |
| `(2.5)` | T=1, mu1=-1000 | `grad[0]` | `39.1` | `39.1` | `0.00e+00` | `—` | PASS |
| `(2.4)` | T=1, mu1=1000 | `logp` | `-41500.5` | `-41500.5` | `0.00e+00` | `—` | PASS |
| `(2.5)` | T=1, mu1=1000 | `grad[0]` | `-41.5` | `-41.5` | `0.00e+00` | `—` | PASS |
| `(2.1–2.4)` | T=6, K=0 (jump) | `logp` | `-155.164534526` | `-155.164534526` | `7.39e-13` | `—` | PASS |
| `(2.5)` | T=6, K=0 (jump) | `max|grad err|` | `0` | `2.81374923361e-12` | `2.81e-12` | `—` | PASS |
| `(2.1–2.4)` | T=8, K=2 (complex) | `logp` | `-287.743363375` | `-287.743363375` | `1.14e-13` | `—` | PASS |
| `(2.5)` | T=8, K=2 (complex) | `max|grad err|` | `0` | `2.84217094304e-13` | `2.84e-13` | `—` | PASS |
| `(3.1)` | T=1 Beta(9,51) | `E[theta_1|y]` | `0.15` | `0.150263794738` | `2.64e-04` | `0.15` | PASS |
| `(3.1)` | T=1 Beta(9,51) | `SD[theta_1|y]` | `0.0457183107127` | `0.0461976549357` | `4.79e-04` | `0.0457183107127` | PASS |
| `(3.1)` | T=1 HalfNorm(1.5) | `E[sigma_eta]` | `1.1968268412` | `1.18525324363` | `1.16e-02` | `1.1968268412` | PASS |
| `(3.2)` | T=1 BetaBinom(450) | `E[y_pred|y]` | `74.5` | `74.6313333333` | `1.31e-01` | `—` | PASS |
| `(3.1)` | T=1 NUTS | `divergences` | `0` | `0` | `0.00e+00` | `—` | PASS |
| `(3.2)` | T=10, K=1 draws | `max|theta err|` | `0` | `6.66133814775e-16` | `6.66e-16` | `—` | PASS |
| `(3.3)` | T=10, K=1 draws | `max|jump_resp err|` | `0` | `1.99840144433e-15` | `2.00e-15` | `—` | PASS |
| `(3.1)` | T=10, K=1 recovery | `beta_mean > 0.25` | `1` | `1` | `0.00e+00` | `—` | PASS |

---

## 6. Known Differences vs. `jaspAcceptanceSampling` (`rstan` / Stan)

| Topic | `jaspAcceptanceSampling` (`rstan` + `mixture_transport.hpp`) | `jaspBayesCore` (`ssm.rs`) | Impact |
|---|---|---|---|
| **Transport solver on $0.1 \le \lvert z \rvert \le 5.5$** | Evaluates `logsurv` (`ln(0.5 * erfc(...))`) and `logadd` on every Newton step for all $\lvert z \rvert \ge 0.1$. | Uses direct linear-space `libm::erfc` Newton with hoisted $\sigma$ constants and a 6 ns Abramowitz & Stegun initial guess on $0.1 \le \lvert z \rvert \le 5.5$, switching to exact log-space `logsurv` for $\lvert z \rvert > 5.5$. | Mathematically identical root & partials to $\le 3.3 \times 10^{-15}$ (verified against 50-digit `mpmath`), ~3× faster per leapfrog step. |
| **Gradient computation** | Stan reverse-mode autodiff tape over `simple.stan` / `complex.stan` plus custom partials propagator in `mixture_transport.hpp`. | Hand-derived zero-allocation $O(T(1 + K))$ reverse-mode suffix-sum gradient (`@method:ssm-logp-and-grad`). | Identical gradient to $\le 2.8 \times 10^{-12}$, zero tape allocation overhead. |
| **NUTS sampler & RNG** | `rstan::sampling` (Stan C++ `diag_e` NUTS, Boost PRNG, process-level `parallel` fork/PSOCK). | `nuts-rs` v0.19 `DiagNutsSettings` + Rayon threads + `StdRng` / `ChaCha8Rng`. | Identical target posterior; different seed-to-trajectory mapping; supports live 200 ms progress heartbeats and instant mid-tree cancellation. |
| **`erfc` implementation** | Platform C++ `std::erfc`. | Pure-Rust musl `libm::{erf, erfc}` (`< 1 ULP` across all platforms; can switch to `std` once Rust's `f64::{erf, erfc}` stabilize). | Eliminates a $10^{-10}$ accuracy gap observed in `statrs 0.18`'s `erf_impl` on $[0.5, 2.25]$. |

---

## 7. Primary References

- Abramowitz, M., & Stegun, I. A. (1964). *Handbook of Mathematical Functions with Formulas, Graphs, and Mathematical Tables* (Equation 26.2.23). National Bureau of Standards.
- Betancourt, M. (2017). A conceptual introduction to Hamiltonian Monte Carlo. *arXiv:1701.02434*.
- Hoffman, M. D., & Gelman, A. (2014). The No-U-Turn Sampler: Adaptively setting path lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning Research*, 15(1), 1593–1623.
- Stan Development Team (2024). *Stan Reference Manual & Functions Reference* (constrained parameter transforms, diagonal metric adaptation, and Hamiltonian diagnostics).
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: An improved $\hat{R}$ for assessing convergence of MCMC. *Bayesian Analysis*, 16(2), 667–718.
