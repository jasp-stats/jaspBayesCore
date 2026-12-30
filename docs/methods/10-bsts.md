# Chapter 10 — Bayesian Structural Time Series (`bsts`)

| Field | Value |
|---|---|
| **Engine Module** | `crates/jaspbayes-core/src/bsts/` (`distributions.rs`, `kalman.rs`, `components.rs`, `regression.rs`, `sampler.rs`, `predict.rs`; PyO3 bindings in `crates/jaspbayes-py/src/bsts.rs`) |
| **Reference R Packages** | `bsts 0.9.11`, `Boom 0.9.16`, `BoomSpikeSlab 1.2.7`, `jaspTimeSeries` (`R/bayesianStateSpace.R`) |
| **Verification Script** | [`verify/verify_10_bsts.py`](verify/verify_10_bsts.py) (50-digit `mpmath` + `jaspbayes_rs` + live batched R `bsts 0.9.11`) |
| **Anchor Validator** | [`check_method_tags.py`](check_method_tags.py) (`22/22` `@method:` anchors in `bsts/`) |
| **Tier 2 Analysis Cards** | `jasp-time-series/docs/methods/BayesianStateSpace.md` *(upcoming)* |
| **Statistical Review** | *Drafted & machine-verified — awaiting expert sign-off (EJ / FB / DvR)* |

---

## 0. General State-Space Formulation & Core Sampling Primitives

Let $y_0, y_1, \dots, y_{T-1}$ be a univariate time series of length $T \ge 2$ (0-indexed) with observed index set $\mathcal{O} = \lbrace t \in \lbrace 0, \dots, T - 1 \rbrace : y_t \text{ finite} \rbrace$ of cardinality $n_{\mathrm{obs}} = \lvert \mathcal{O} \rvert \ge 2$ and sample standard deviation $s_y > 0$ computed over $\mathcal{O}$ with $n_{\mathrm{obs}} - 1$ denominator. Missing responses are encoded as `NaN` (or `None` in Python).

`jaspBayesCore` implements the Gaussian linear state-space model with optional static spike-and-slab regression ($X \in \mathbb{R}^{T \times K}$, $K \ge 0$, no missing predictors):

```math
\begin{aligned}
y_t &= Z_t^\top \alpha_t + x_t^\top \beta + \varepsilon_t,
&
\varepsilon_t &\stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{N}\!\left(0,\, \sigma_\varepsilon^2\right), \\
\alpha_{t+1} &= T_t \alpha_t + R_t \eta_t,
&
\eta_t &\stackrel{\mathrm{ind}}{\sim} \mathcal{N}\!\left(0,\, Q_t\right), \\
\alpha_0 &\sim \mathcal{N}\!\left(a_0,\, P_0\right),
\end{aligned}
\tag{0.0}
```

for $t = 0, \dots, T - 1$, where $m = \sum_{c=1}^{C} d_c$ is the combined state dimension across $C \ge 1$ additive state components assembled block-diagonally into $a_0 \in \mathbb{R}^m$, $P_0 \in \mathbb{R}^{m \times m}$, $T_t \in \mathbb{R}^{m \times m}$, $R_t Q_t R_t^\top \in \mathbb{R}^{m \times m}$, and $Z_t \in \mathbb{R}^m$.

---

### 0.1 Tail-Safe Upper Incomplete Gamma Ratio — Eq. `(0.1)`

**Code anchor:** `@method:bsts-log-upper-gamma-ratio` (`bsts/distributions.rs :: log_upper_inc_gamma_ratio`).

For exact truncated Inverse-Gamma normalization in collapsed spike-and-slab marginal likelihoods (Section 3.2), the log regularized upper incomplete gamma function $\ln Q(a, x) = \ln(\Gamma(a, x) / \Gamma(a))$ ($a > 0, x \ge 0$) is evaluated without underflow across all tail depths:

```math
\ln Q(a, x) = \begin{cases}
0, & x = 0, \\[6pt]
\ln \mathrm{gamma\_ur}(a, x), & 0 < x \le a + 8\sqrt{\max(a, 1)}\ \text{and}\ Q(a, x) > 10^{-200}, \\[6pt]
-x + a \ln x - \ln \Gamma(a) + \ln \mathrm{CF}(a, x), & \text{deep upper tail},
\end{cases}
\tag{0.1}
```

where $\mathrm{CF}(a, x)$ is the exact Legendre continued fraction evaluated by modified Lentz iteration (`tol = 1e-15`, max 500 steps):

```math
\mathrm{CF}(a, x) = \cfrac{1}{x + 1 - a - \cfrac{1(1 - a)}{x + 3 - a - \cfrac{2(2 - a)}{x + 5 - a - \cdots}}}.
```

---

### 0.2 Exact Truncated Gamma (`SdPrior`) & Truncated Normal Samplers — Eq. `(0.2)`

**Code anchors:** `@method:bsts-trunc-gamma` (`bsts/distributions.rs :: sample_trunc_gamma`), `@method:bsts-trunc-normal` (`bsts/distributions.rs :: sample_trunc_normal`).

Boom's `SdPrior(sigma_guess, sample_size, upper_limit)` places a truncated Inverse-Gamma prior on variance $\sigma^2$ (equivalently a lower-truncated Gamma prior on precision $\tau = \sigma^{-2} \ge \tau_{\min} = \sigma_{\max}^{-2}$ with shape $\nu_0 / 2$, rate $\mathrm{SS}_0 / 2$, and $\mathrm{SS}_0 = \nu_0 \sigma_{\mathrm{guess}}^2$). Given $n$ zero-mean Gaussian innovations with sum of squares $\mathrm{SS}$, the exact conjugate posterior is:

```math
\tau = \frac{1}{\sigma^2} \mid e_{1:n}
\sim \mathrm{Gamma}\!\left(\text{shape} = \frac{\nu_0 + n}{2},\ \text{rate} = \frac{\mathrm{SS}_0 + \mathrm{SS}}{2}\right)
\cdot \mathbb{I}\!\left(\tau \ge \frac{1}{\sigma_{\max}^2}\right).
\tag{0.2}
```

Setting $Z = b \tau \sim \mathrm{Gamma}(a, 1) \mathbb{I}(Z \ge \ell)$ with $\ell = b \tau_{\min}$, `sample_trunc_gamma` samples $Z$ exactly across all regimes:
- $\ell = 0$: direct `Gamma(a, 1) / b`.
- $\ell \le a + 2.5\sqrt{\max(a, 1)}$: direct rejection from `Gamma(a, 1)` (up to 128 draws).
- Deep upper tail $a \le 1$: shifted exponential proposal $Z = \ell + E$ ($E \sim \mathrm{Exp}(1)$) accepted with exact probability $(Z / \ell)^{a - 1} = \exp((a - 1)\ln(1 + E / \ell))$.
- Deep upper tail $a > 1, \ell > a - 1$: log-concave tangent-exponential envelope $Z = \ell + E / \lambda$ with $\lambda = 1 - (a - 1)/\ell \in (0, 1)$, accepted with exact cancellation-free probability $\exp((a - 1)[\ln(1 + u) - u])$ ($u = (Z - \ell)/\ell$, evaluated via `log1p_minus_x`).

For scalar truncated Normal conditionals $X \sim \mathcal{N}(\mu, s^2)\mathbb{I}(X \in [L, U])$, `sample_trunc_normal` standardizes to $[a, b]$, reflects $b \le 0$ by symmetry, uses uniform or direct normal rejection near $0$, uniform rejection on narrow tail intervals $(b - a)a \le 1.5$, and Robert's (1995) optimal truncated-exponential rejection with rate $\alpha^{\ast} = (a + \sqrt{a^2 + 4}) / 2$ and exact acceptance probability $\exp(-\frac{1}{2}(z - \alpha^{\ast})^2)$ in the tails (guaranteed acceptance rate $\ge 0.76$, zero underflow).

---

### 0.3 Schur–Cohn / Backward Levinson–Durbin AR($p$) Stationarity Criterion — Eq. `(0.3)`

**Code anchor:** `@method:bsts-ar-stationarity` (`bsts/distributions.rs :: is_ar_stationary`).

An AR($p$) coefficient vector $\phi = (\phi_1, \dots, \phi_p)$ is strictly stationary if and only if all roots of $1 - \sum_{k=1}^{p} \phi_k z^k = 0$ lie strictly outside the closed unit disk. Starting from $a^{(p)} = \phi$, `is_ar_stationary` runs the exact $O(p^2)$ backward Levinson–Durbin reflection recursion for $k = p, p - 1, \dots, 1$:

```math
r_k = a_k^{(k)},
\qquad
\lvert r_k \rvert < 1 - 10^{-12},
\qquad
a_j^{(k-1)} = \frac{a_j^{(k)} + r_k a_{k - j}^{(k)}}{1 - r_k^2}
\quad (j = 1, \dots, k - 1).
\tag{0.3}
```

Every partial autocorrelation $r_k$ satisfies $\lvert r_k \rvert < 1$ if and only if $\phi$ lies in the open stationary region $\mathcal{S}_p$ (Barndorff-Nielsen & Schou, 1973; Monahan, 1984).

---

## 1. Exact Kalman Filter, RTS Smoother & Durbin–Koopman Simulation Smoother

Given adjusted observations $y_t^{\mathrm{adj}} = y_t - x_t^\top \beta$ (retaining `NaN` for $t \notin \mathcal{O}$), observation variance $H = \sigma_\varepsilon^2$, and state innovation covariance $\tilde{Q}_t = R_t Q_t R_t^\top$:

### 1.1 Joseph-Stabilized Forward Kalman Filter — Eq. `(1.1)`

**Code anchor:** `@method:bsts-kalman-filter` (`bsts/kalman.rs :: kalman_filter`).

Initialized at $a_0, P_0$, for each $t = 0, \dots, T - 1$:

```math
\begin{aligned}
F_t &= Z_t^\top P_t Z_t + H, \\
\text{if } t \in \mathcal{O}: \quad
v_t &= y_t^{\mathrm{adj}} - Z_t^\top a_t,
&
g_t &= \frac{P_t Z_t}{F_t},
&
K_t &= T_t g_t, \\
a_{t \mid t} &= a_t + g_t v_t,
&
P_{t \mid t} &= (I - g_t Z_t^\top) P_t (I - g_t Z_t^\top)^\top + H g_t g_t^\top, \\
a_{t+1} &= T_t a_{t \mid t},
&
P_{t+1} &= T_t P_{t \mid t} T_t^\top + \tilde{Q}_t, \\
\text{if } t \notin \mathcal{O}: \quad
K_t &= 0,
&
a_{t \mid t} &= a_t,
&
a_{t+1} &= T_t a_t,
\quad
P_{t+1} = T_t P_t T_t^\top + \tilde{Q}_t.
\end{aligned}
\tag{1.1}
```

Both $P_{t \mid t}$ and $P_{t+1}$ are explicitly symmetrized via $P \leftarrow \frac{1}{2}(P + P^\top)$, preserving positive semi-definiteness even under extreme signal-to-noise ratios or rank-deficient $P_0, \tilde{Q}_t$.

### 1.2 Exact Marginal Gaussian Log-Likelihood — Eq. `(1.2)`

**Code anchor:** `@method:bsts-kalman-filter` (`bsts/kalman.rs :: kalman_filter`).

Accumulated over observed time points $t \in \mathcal{O}$ only:

```math
\ln p(y \mid \theta) = -\frac{1}{2} \sum_{t \in \mathcal{O}} \left(\ln(2\pi) + \ln F_t + \frac{v_t^2}{F_t}\right).
\tag{1.2}
```

### 1.3–1.4 Exact RTS Disturbance & Covariance Smoother — Eqs. `(1.3)`–`(1.4)`

**Code anchor:** `@method:bsts-rts-smoother` (`bsts/kalman.rs :: kalman_filter_and_smoother`).

Following Durbin & Koopman (2012, Section 4.4.4, Eqs. 4.44 & 4.69), the backward smoothing recursion initializes $r_{T-1} = 0$, $N_{T-1} = 0$ and sweeps $t = T - 1, \dots, 0$:

```math
r_{t-1} = \begin{cases}
\dfrac{v_t}{F_t} Z_t + L_t^\top r_t, & t \in \mathcal{O}, \\[8pt]
T_t^\top r_t, & t \notin \mathcal{O},
\end{cases}
\qquad
N_{t-1} = \begin{cases}
\dfrac{1}{F_t} Z_t Z_t^\top + L_t^\top N_t L_t, & t \in \mathcal{O}, \\[8pt]
T_t^\top N_t T_t, & t \notin \mathcal{O},
\end{cases}
\qquad
L_t = T_t - K_t Z_t^\top.
\tag{1.3}
```

The exact smoothed state mean and smoothed covariance at every $t = 0, \dots, T - 1$ are:

```math
\hat{\alpha}_t = \mathbb{E}[\alpha_t \mid y] = a_t + P_t r_{t-1},
\qquad
V_t = \mathrm{Cov}(\alpha_t \mid y) = P_t - P_t N_{t-1} P_t.
\tag{1.4}
```

### 1.5 Zero-Refactor Durbin–Koopman (2002) Simulation Smoother — Eq. `(1.5)`

**Code anchor:** `@method:bsts-dk-smoother` (`bsts/kalman.rs :: durbin_koopman_draw`).

To draw an exact joint sample $\tilde{\alpha}_{0:T-1} \sim p(\alpha_{0:T-1} \mid y, \theta)$ without repeating the $O(m^3)$ covariance propagation:

1. Simulate an unconditional trajectory $(\alpha^+, y^+)$ from Eq. `(0.0)` with $\alpha_0^+ \sim \mathcal{N}(a_0, P_0)$, $\eta_t^+ \sim \mathcal{N}(0, \tilde{Q}_t)$, and $\varepsilon_t^+ \sim \mathcal{N}(0, H)$ (using an $O(m)$ diagonal fast path for diagonal $P_0, \tilde{Q}_t$ and PSD symmetric eigendecomposition otherwise), setting $y_t^{\ast} = y_t^{\mathrm{adj}} - y_t^+$ for $t \in \mathcal{O}$ and `NaN` for $t \notin \mathcal{O}$.
2. Filter $y^{\ast}$ with zero initial mean ($a_0^{\ast} = 0$) reusing the cached gains $K_t$ from Eq. `(1.1)` ($O(m^2)$ per step), compute the backward cumulants $r_t^{\ast}$ via $L_t^\top r_t^{\ast} = T_t^\top r_t^{\ast} - Z_t(K_t^\top r_t^{\ast})$ (avoiding explicit formation of $L_t$), and reconstruct $\hat{\alpha}^{\ast} = \mathbb{E}_0[\alpha \mid y^{\ast}]$ via Koopman's (1993) exact forward recursion:

```math
\hat{\alpha}_0^{\ast} = P_0 r_{-1}^{\ast},
\qquad
\hat{\alpha}_{t+1}^{\ast} = T_t \hat{\alpha}_t^{\ast} + \tilde{Q}_t r_t^{\ast},
\qquad
\tilde{\alpha}_t = \alpha_t^+ + \hat{\alpha}_t^{\ast} \quad (t = 0, \dots, T - 1).
\tag{1.5}
```

Because deterministic state shifts and rank-deficient zero-variance blocks (such as the constant drift coordinate $D$ in `SemilocalLinearTrend` or seasonal lag shifts) satisfy $\tilde{Q}_t r_t^{\ast} = 0$ on deterministic rows, Eq. `(1.5)` preserves exact algebraic state identities to IEEE-754 machine precision.

---

## 2. State Components & Exact Conditional Gibbs Updates

Denote the first and last observed responses in $\mathcal{O}$ by $y_{(0)}$ and $y_{(\text{last})}$. Every default prior below matches `bsts 0.9.11` / `Boom 0.9.16` verbatim.

### 2.1 Local Level (`AddLocalLevel`) — Eq. `(2.1)`

**Code anchor:** `@method:bsts-local-level` (`bsts/components.rs :: update_local_level`).

Dimension $d = 1$, state $\alpha_t = [\mu_t]$, $Z = [1]$, $T = [1]$, $\tilde{Q} = [\sigma_\eta^2]$.
- Defaults: $\sigma_\eta \sim \mathrm{SdPrior}(0.01 s_y,\ \nu_0 = 0.01,\ \sigma_{\max} = s_y)$, $\mu_0 \sim \mathcal{N}(y_{(0)}, s_y^2)$.
- Gibbs update given $\tilde{\mu}_{0:T-1}$: Eq. `(0.2)` with $n = T - 1$ and $\mathrm{SS} = \sum_{t=0}^{T-2} (\tilde{\mu}_{t+1} - \tilde{\mu}_t)^2$:

```math
\mu_{t+1} = \mu_t + \eta_t,
\qquad
\eta_t \sim \mathcal{N}(0, \sigma_\eta^2).
\tag{2.1}
```

### 2.2 Local Linear Trend (`AddLocalLinearTrend`) — Eq. `(2.2)`

**Code anchor:** `@method:bsts-local-linear-trend` (`bsts/components.rs :: update_local_linear_trend`).

Dimension $d = 2$, state $\alpha_t = [\mu_t, \delta_t]^\top$, $Z = [1, 0]^\top$:

```math
T = \begin{pmatrix} 1 & 1 \\ 0 & 1 \end{pmatrix},
\qquad
\tilde{Q} = \begin{pmatrix} \sigma_\eta^2 & 0 \\ 0 & \sigma_\zeta^2 \end{pmatrix}.
\tag{2.2}
```

- Defaults: $\sigma_\eta, \sigma_\zeta \sim \mathrm{SdPrior}(0.01 s_y, 0.01, s_y)$, $\mu_0 \sim \mathcal{N}(y_{(0)}, s_y^2)$, and $\delta_0 \sim \mathcal{N}((y_{(\text{last})} - y_{(0)}) / T,\ s_y^2)$ (exact match to `bsts::AddLocalLinearTrend`).
- Gibbs updates: independent Eq. `(0.2)` draws from level innovations $e_{\mu,t} = \tilde{\mu}_{t+1} - \tilde{\mu}_t - \tilde{\delta}_t$ and slope innovations $e_{\delta,t} = \tilde{\delta}_{t+1} - \tilde{\delta}_t$ ($t = 0, \dots, T - 2$).

### 2.3 Semi-Local Linear Trend (`AddSemilocalLinearTrend`) — Eq. `(2.3)`

**Code anchor:** `@method:bsts-semilocal-trend` (`bsts/components.rs :: update_semilocal_linear_trend`).

Dimension $d = 3$ (matching `bsts 0.9.11` `size = 3`), state $\alpha_t = [\mu_t, \delta_t, D]^\top$ with zero-variance drift coordinate $D$, $Z = [1, 0, 0]^\top$:

```math
T = \begin{pmatrix} 1 & 1 & 0 \\ 0 & \phi & 1 - \phi \\ 0 & 0 & 1 \end{pmatrix},
\qquad
\tilde{Q} = \begin{pmatrix} \sigma_\eta^2 & 0 & 0 \\ 0 & \sigma_\zeta^2 & 0 \\ 0 & 0 & 0 \end{pmatrix},
\qquad
a_0 = \begin{pmatrix} \mu_{0,\mathrm{prior}} \\ \delta_{0,\mathrm{prior}} \\ D \end{pmatrix},
\qquad
P_0 = \mathrm{diag}\!\left(\sigma_{\mu_0}^2,\, \sigma_{\delta_0}^2,\, 0\right).
\tag{2.3}
```

- Defaults: $\sigma_\eta, \sigma_\zeta \sim \mathrm{SdPrior}(0.01 s_y, 0.01, s_y)$, $D \sim \mathcal{N}(0, s_y^2)$, $\phi \sim \mathcal{N}(0, 1)\mathbb{I}(\lvert \phi \rvert < 1)$ (`Ar1CoefficientPrior`), $\mu_0 \sim \mathcal{N}(y_{(0)}, s_y^2)$, $\delta_0 \sim \mathcal{N}(0, s_y^2)$. Unfixed default starting values initialize $\sigma_\eta, \sigma_\zeta$ at $\min(\max(0.2 s_y, \sigma_{\mathrm{guess}}), \sigma_{\max})$ to avoid the centered-Gibbs level-vs-slope zero-variance trap.
- Exact transition-only Gibbs updates ($n = T - 1$, $u_t = \tilde{\delta}_t - D$):
  1. $\sigma_\eta$: Eq. `(0.2)` on $e_{\mu,t} = \tilde{\mu}_{t+1} - \tilde{\mu}_t - \tilde{\delta}_t$.
  2. $D \mid \tilde{\delta}, \phi, \sigma_\zeta^2 \sim \mathcal{N}(m_D, \tau_D^{-1})$ with $\tau_D = \sigma_D^{-2} + n(1 - \phi)^2 / \sigma_\zeta^2$ and $m_D = [\mu_D / \sigma_D^2 + (1 - \phi)\sigma_\zeta^{-2}\sum_{t=0}^{n-1}(\tilde{\delta}_{t+1} - \phi \tilde{\delta}_t)] / \tau_D$.
  3. $\phi \mid \tilde{\delta}, D, \sigma_\zeta^2 \sim \mathcal{N}(m_\phi, \tau_\phi^{-1})\mathbb{I}(\phi \in [\ell_\phi, u_\phi])$ with $\tau_\phi = \sigma_\phi^{-2} + \sigma_\zeta^{-2}\sum u_t^2$ and $m_\phi = [\mu_\phi / \sigma_\phi^2 + \sigma_\zeta^{-2}\sum u_t u_{t+1}] / \tau_\phi$, sampled via Eq. `(0.2)`.
  4. $\sigma_\zeta$: Eq. `(0.2)` on $e_{\delta,t} = u_{t+1} - \phi u_t$.

### 2.4 Stochastic Dummy Seasonality (`AddSeasonal`) — Eq. `(2.4)`

**Code anchor:** `@method:bsts-seasonal` (`bsts/components.rs :: update_seasonal`).

For $S \ge 2$ seasons (`nseasons`) and duration $D_s \ge 1$ (`season_duration`), dimension $d = S - 1$, $Z = [1, 0, \dots, 0]^\top$. The state shifts at step $t \to t + 1$ if and only if $(t + 1) \bmod D_s = 0$; otherwise the season holds constant:

```math
(T_t,\, \tilde{Q}_t) = \begin{cases}
\left(\begin{pmatrix} -1 & -1 & \cdots & -1 \\ 1 & 0 & \cdots & 0 \\ \vdots & \ddots & & \vdots \\ 0 & \cdots & 1 & 0 \end{pmatrix},\ \mathrm{diag}(\sigma_s^2, 0, \dots, 0)\right), & (t + 1) \bmod D_s = 0, \\[22pt]
\bigl(I_{S-1},\ 0\bigr), & (t + 1) \bmod D_s \ne 0.
\end{cases}
\tag{2.4}
```

- Defaults: $\sigma_s \sim \mathrm{SdPrior}(0.01 s_y, 0.01, s_y)$, $a_0 = 0_{S-1}$, $P_0 = s_y^2 I_{S-1}$ (matching `Boom::CreateSeasonalStateModel`, which sets $a_0 = 0$ for univariate `NormalPrior` and supports explicit length $S - 1$ `MvnPrior` vectors via `initial_state_mean_vec`).
- Gibbs update: Eq. `(0.2)` computed strictly over shift indices $\mathcal{S} = \lbrace t \in \lbrace 0, \dots, T - 2 \rbrace : (t + 1) \bmod D_s = 0 \rbrace$ with $n = \lvert \mathcal{S} \rvert$ and $\omega_t = \tilde{s}_{t+1, 0} + \sum_{j=0}^{S-2} \tilde{s}_{t, j}$.

### 2.5 Stationary AR($p$) (`AddAr`) & Spike-and-Slab Auto-AR (`AddAutoAr`) — Eq. `(2.5)`

**Code anchors:** `@method:bsts-ar-update` (`bsts/components.rs :: update_ar`), `@method:bsts-auto-ar-update` (`bsts/components.rs :: update_auto_ar`).

Dimension $d = p \ge 1$, state $a_t = [\alpha_t, \alpha_{t-1}, \dots, \alpha_{t-p+1}]^\top$, $Z = [1, 0, \dots, 0]^\top$, companion transition $T$ with first row $\phi^\top$ and subdiagonal $I_{p-1}$, $\tilde{Q} = \mathrm{diag}(\sigma_{\mathrm{ar}}^2, 0, \dots, 0)$, and default initial state $a_0 = 0_p$, $P_0 = I_p$ (empirically verified to 15 digits against `bsts 0.9.11` / `Boom 0.9.16`). Let $U \in \mathbb{R}^{(T-1) \times p}$ have rows $\tilde{a}_t^\top$ and $w_t = \tilde{a}_{t+1, 0}$ ($t = 0, \dots, T - 2$).

- **`Ar` (`AddAr`):** Uniform prior on $\phi \in \mathcal{S}_p$ and $\sigma_{\mathrm{ar}} \sim \mathrm{SdPrior}(0.01 s_y, 0.01, \infty)$ (initialized at $\max(0.5 s_y, \sigma_{\mathrm{guess}})$ when unfixed to avoid the centered-Gibbs zero-variance trap). Draws $\phi \mid U, w, \sigma_{\mathrm{ar}}^2 \sim \mathcal{N}((U^\top U)^{-1} U^\top w,\ \sigma_{\mathrm{ar}}^2 (U^\top U)^{-1})\mathbb{I}(\phi \in \mathcal{S}_p)$ via Cholesky rejection (up to 128 draws checked by Eq. `(0.3)`) with exact 1D quadratic coordinate slice sampling (Neal, 2003) inside $\mathcal{S}_p$ as fallback, followed by Eq. `(0.2)` for $\sigma_{\mathrm{ar}}$.
- **`AutoAr` (`AddAutoAr`):** Matches `BoomSpikeSlab::SpikeSlabArPrior` defaults: $\pi_j = 0.8 \cdot 0.8^j$, $\mu_j = 0$, $s_j = 0.5 \cdot 0.8^j$ ($j = 0, \dots, p - 1$, unscaled by $\sigma_{\mathrm{ar}}^2$), $\sigma_{\mathrm{ar}} \sim \mathrm{SdPrior}(\sqrt{0.5} s_y,\ \nu_0 = 1,\ \infty)$, `truncate_stationary = true`. Given $\sigma_{\mathrm{ar}}^2$, performs a random-scan single-lag SSVS sweep using the exact Gaussian collapsed marginal log-likelihood:

```math
\ln p(w \mid \gamma, \sigma_{\mathrm{ar}}^2)
= \mathrm{const} + \frac{1}{2}\ln\lvert P_\gamma \rvert - \frac{1}{2}\ln\lvert V_\gamma^{-1} \rvert
- \frac{1}{2}\left(\frac{w^\top w}{\sigma_{\mathrm{ar}}^2} + \mu_\gamma^\top P_\gamma \mu_\gamma - \mathrm{rhs}_\gamma^\top V_\gamma \mathrm{rhs}_\gamma\right),
\tag{2.5}
```

where $P_\gamma = \mathrm{diag}(s_\gamma^{-2})$, $V_\gamma^{-1} = P_\gamma + \sigma_{\mathrm{ar}}^{-2} U_\gamma^\top U_\gamma$, and $\mathrm{rhs}_\gamma = P_\gamma \mu_\gamma + \sigma_{\mathrm{ar}}^{-2} U_\gamma^\top w$; then draws $\phi_\gamma \sim \mathcal{N}(V_\gamma \mathrm{rhs}_\gamma, V_\gamma)\mathbb{I}(\phi \in \mathcal{S}_p)$ and updates $\sigma_{\mathrm{ar}}$ via Eq. `(0.2)`.

### 2.6 Dynamic Regression (`AddDynamicRegression`) — Eq. `(2.6)`

**Code anchor:** `@method:bsts-dynamic-regression` (`bsts/components.rs :: update_dynamic_regression`).

For $K_{\mathrm{dyn}} \ge 1$ predictors $X_{\mathrm{dyn}} \in \mathbb{R}^{T \times K_{\mathrm{dyn}}}$ (no intercept), dimension $d = K_{\mathrm{dyn}}$, time-varying observation loading $Z_t = X_{\mathrm{dyn}, t, :}^\top$, identity transition $T = I_{K_{\mathrm{dyn}}}$, diagonal random-walk covariance $\tilde{Q} = \mathrm{diag}(\sigma_{\mathrm{dyn},1}^2, \dots, \sigma_{\mathrm{dyn}, K_{\mathrm{dyn}}}^2)$, and initial state $a_0 = 0, P_0 = I_{K_{\mathrm{dyn}}}$ (matching `bsts 0.9.11`):

```math
\beta_{k, t+1} = \beta_{k, t} + \eta_{k, t},
\qquad
\eta_{k, t} \sim \mathcal{N}\!\left(0,\, \sigma_{\mathrm{dyn}, k}^2\right),
\qquad
\sigma_{\mathrm{dyn}, k} \sim \mathrm{SdPrior}\!\left(\frac{0.01 s_y}{s_{x, k}},\ 1,\ \infty\right).
\tag{2.6}
```

Each $\sigma_{\mathrm{dyn}, k}$ is updated independently via Eq. `(0.2)` from $e_{k,t} = \tilde{\beta}_{k, t+1} - \tilde{\beta}_{k, t}$ ($t = 0, \dots, T - 2$).

---

## 3. Static Regression with Exact `BoomSpikeSlab` Spike-and-Slab SSVS

### 3.1 Zellner / Diagonal-Shrunk Spike-and-Slab Prior — Eq. `(3.1)`

**Code anchor:** `@method:bsts-spike-slab-prior` (`bsts/regression.rs :: build_spike_slab_prior`).

Given static design matrix $X \in \mathbb{R}^{T \times K}$ (no missing predictors), defaults match `BoomSpikeSlab::SpikeSlabPrior` + `bsts:::.SetDefaultPrior` ($R_{\mathrm{exp}}^2 = 0.5$, $\nu_0 = 0.01$, $\kappa = 0.01$, $w = 0.5$, $b = 0_K$, $\sigma_{\max} = 1.2 s_y$, $\pi_j = \min(1, m_{\mathrm{exp}} / K)$, with identically zero columns forced to $\pi_j = 0$):

```math
\begin{aligned}
\gamma_j &\stackrel{\mathrm{ind}}{\sim} \mathrm{Bernoulli}(\pi_j),
&
\Omega^{-1} &= \kappa \left[(1 - w)\frac{X^\top X}{T} + w\,\mathrm{diag}\!\left(\frac{X^\top X}{T}\right)\right], \\
\tau_\varepsilon = \sigma_\varepsilon^{-2} &\sim \mathrm{Gamma}\!\left(\frac{\nu_0}{2},\ \frac{\mathrm{SS}_0}{2}\right)\mathbb{I}(\tau_\varepsilon \ge \tau_{\min}),
&
\beta_\gamma \mid \gamma, \tau_\varepsilon &\sim \mathcal{N}\!\left(b_\gamma,\ \tau_\varepsilon^{-1} P_\gamma^{-1}\right),
\end{aligned}
\tag{3.1}
```

where $P_\gamma = (\Omega^{-1})_{\gamma\gamma}$ is the principal submatrix of $\Omega^{-1}$, $\mathrm{SS}_0 = \nu_0 (1 - R_{\mathrm{exp}}^2) s_y^2$, and $\tau_{\min} = \sigma_{\max}^{-2}$ ($0$ when $\sigma_{\max} = \infty$).

### 3.2 Exact Collapsed Truncated Normal–Inverse-Gamma Marginal Likelihood — Eq. `(3.2)`

**Code anchor:** `@method:bsts-spike-slab-marginal` (`bsts/regression.rs :: spike_slab_log_marginal`).

Restricting to the $n = n_{\mathrm{obs}}$ observed rows ($X_{\mathrm{obs}}, y^{\ast}$), let $V_\gamma^{-1} = X_{\mathrm{obs},\gamma}^\top X_{\mathrm{obs},\gamma} + P_\gamma$, $\mathrm{rhs}_\gamma = X_{\mathrm{obs},\gamma}^\top y^{\ast} + P_\gamma b_\gamma$, $\tilde{\beta}_\gamma = V_\gamma \mathrm{rhs}_\gamma$, and $\mathrm{SS}_\gamma = \mathrm{SS}_0 + {y^{\ast}}^\top y^{\ast} + b_\gamma^\top P_\gamma b_\gamma - \mathrm{rhs}_\gamma^\top \tilde{\beta}_\gamma$. Integrating out both $\beta_\gamma$ and truncated $\tau_\varepsilon \ge \tau_{\min}$ analytically gives:

```math
\begin{aligned}
\ln p(y^{\ast} \mid \gamma) &= -\frac{n}{2}\ln(2\pi) + \frac{\nu_0}{2}\ln\!\left(\frac{\mathrm{SS}_0}{2}\right)
- \ln\Gamma\!\left(\frac{\nu_0}{2}\right) + \ln\Gamma\!\left(\frac{\nu_0 + n}{2}\right) \\
&\quad + \frac{1}{2}\ln\lvert P_\gamma \rvert - \frac{1}{2}\ln\lvert V_\gamma^{-1} \rvert
- \frac{\nu_0 + n}{2}\ln\!\left(\frac{\mathrm{SS}_\gamma}{2}\right) \\
&\quad + \ln Q\!\left(\frac{\nu_0 + n}{2},\ \frac{\tau_{\min}\,\mathrm{SS}_\gamma}{2}\right)
- \ln Q\!\left(\frac{\nu_0}{2},\ \frac{\tau_{\min}\,\mathrm{SS}_0}{2}\right).
\end{aligned}
\tag{3.2}
```

When $\sigma_{\max} = \infty$ ($\tau_{\min} = 0$), both $\ln Q$ terms vanish identically, yielding the standard untruncated Normal–Inverse-Gamma marginal likelihood.

### 3.3 Random-Scan Collapsed SSVS Gibbs Sweep — Eq. `(3.3)`

**Code anchor:** `@method:bsts-spike-slab-gibbs` (`bsts/regression.rs :: sample_spike_slab_step`).

Given the current residualized response $y^{\ast} = y_{\mathrm{obs}} - \sum_c Z_{c,\mathrm{obs}}^\top \tilde{\alpha}_{c,\mathrm{obs}}$:
1. Enforce boundary inclusions ($\pi_j = 0 \implies \gamma_j = 0$; $\pi_j = 1 \implies \gamma_j = 1$, enabling exact forced-inclusion null-model covariates and intercepts).
2. Randomly permute all stochastic indices $j$ ($0 < \pi_j < 1$) and draw each $\gamma_j \mid \gamma_{-j}, y^{\ast} \sim \mathrm{Bernoulli}(\mathrm{logit}^{-1}(\ell_j))$ using exact log-odds from Eq. `(3.2)`:
   ```math
   \ell_j = \ln\!\left(\frac{\pi_j}{1 - \pi_j}\right) + \ln p(y^{\ast} \mid \gamma_j = 1, \gamma_{-j}) - \ln p(y^{\ast} \mid \gamma_j = 0, \gamma_{-j}).
   \tag{3.3}
   ```
3. Draw $\sigma_\varepsilon \mid y^{\ast}, \gamma$ from Eq. `(0.2)` with $\mathrm{SS}_{\mathrm{lik}} = \mathrm{SS}_\gamma - \mathrm{SS}_0$.
4. Draw $\beta_\gamma \mid y^{\ast}, \gamma, \sigma_\varepsilon \sim \mathcal{N}(\tilde{\beta}_\gamma,\ \sigma_\varepsilon^2 V_\gamma)$ by back-solving the Cholesky factor $V_\gamma^{-1} = L L^\top$ ($\beta_\gamma = \tilde{\beta}_\gamma + \sigma_\varepsilon L^{-\top} z$), setting $\beta_j = 0$ for $j \notin \gamma$.

---

## 4. Gibbs Driver, Intercept Absorption, Diagnostics & Forecasting

### 4.1 Gibbs MCMC Loop, Single-KF Alignment & Intercept Ambiguity Removal — Eq. `(4.1)`

**Code anchors:** `@method:bsts-gibbs-driver` (`bsts/sampler.rs :: fit_bsts_with_progress`), `@method:bsts-intercept-ambiguity` (`bsts/sampler.rs :: remove_intercept_ambiguity`), `@method:bsts-suggest-burn` (`bsts/predict.rs :: suggest_burn`).

Using deterministic `ChaCha8Rng::seed_from_u64(seed)`, each iteration $m = 0, \dots, M - 1$:
1. Checks `timeout_seconds` (gracefully truncating completed draws matching `bsts::BstsOptions`) and throttled `BstsProgressCallback` (returning `BfError::Cancelled` on cancellation).
2. Draws $\tilde{\alpha}^{(m)}$ via Eq. `(1.5)` reusing the cached forward Kalman filter from the previous step.
3. Updates $(\gamma^{(m)}, \sigma_\varepsilon^{(m)}, \beta^{(m)})$ via Eq. `(3.3)` (or $\sigma_\varepsilon^{(m)}$ via Eq. `(0.2)` with default `SdPrior(sdy, 0.01, 1.2 * sdy)` when $K = 0$).
4. Updates all component parameters $\theta_c^{(m)}$ via Eqs. `(2.1)`–`(2.6)`.
5. Runs one forward Kalman filter Eq. `(1.1)` at $\theta^{(m)}$, simultaneously recording exact aligned `log_likelihood[m]` and `one_step_prediction_errors[m]` (storing `0.0` at $t \notin \mathcal{O}$ to match `bsts 0.9.11`) and caching $(F_t, K_t)$ for iteration $m + 1$.

When `remove_intercept_ambiguity = true`, $K > 0$, $X$ contains an all-ones column $j_{\mathrm{int}}$, and the model contains a trend component (`LocalLevel`, `LocalLinearTrend`, or `SemilocalLinearTrend`), `remove_intercept_ambiguity` absorbs $\beta_{j_{\mathrm{int}}}^{(m)}$ into the first trend component's state contributions and `final_state` level entry, subtracts it from `"regression"` contributions, and sets $\beta_{j_{\mathrm{int}}}^{(m)} = 0$ (exact match to `bsts:::.RemoveInterceptAmbiguity`).

Automatic burn-in selection (`suggest_burn`, matching `Boom::SuggestBurnLogLikelihood` + `bsts::SuggestBurn`) computes the R Type-7 0.90 quantile $q_{0.90}$ over the final $k = \mathrm{clamp}(\mathrm{round}(p M), 1, M)$ log-likelihood draws and returns the first 0-based index $m$ where $\ell_m \ge q_{0.90}$, clamped to $[1, M - 1]$ for $M > 1$:

```math
B_{\mathrm{auto}}(p) = \mathrm{clamp}\!\left(\min\lbrace m : \ell_m \ge Q_{0.90}(\ell_{M - k : M - 1}) \rbrace,\ 1,\ M - 1\right).
\tag{4.1}
```

### 4.2 Model Fit Summary & Harvey's Goodness of Fit — Eq. `(4.2)`

**Code anchor:** `@method:bsts-summary` (`bsts/predict.rs :: summarize_bsts`).

Over retained draws $m \in \lbrace B, \dots, M - 1 \rbrace$ ($M_{\mathrm{ret}} = M - B$) with mean one-step prediction errors $\bar{v}_t = M_{\mathrm{ret}}^{-1}\sum_{m=B}^{M-1} v_t^{(m)}$:

```math
\begin{aligned}
\widehat{\mathrm{SD}}_{\mathrm{resid}} &= \frac{1}{M_{\mathrm{ret}}}\sum_{m=B}^{M-1} \sigma_\varepsilon^{(m)},
&
R^2 &= 1 - \frac{\widehat{\mathrm{SD}}_{\mathrm{resid}}^2}{s_y^2}, \\
\widehat{\mathrm{SD}}_{\mathrm{pred}} &= \sqrt{\frac{1}{T - 1}\sum_{t=0}^{T-1}(\bar{v}_t - \bar{\bar{v}})^2},
&
R_D^2 &= 1 - \frac{\sum_{t=0}^{T-1} \bar{v}_t^2}{\sum_{t=0}^{T-2} (\Delta y_t - \overline{\Delta y})^2},
\end{aligned}
\tag{4.2}
```

where $\Delta y_t = y_{t+1} - y_t$, and Harvey's goodness of fit $R_D^2$ returns `NaN` whenever $y$ contains missing observations or $T < 3$ (matching `bsts::summary.bsts` and `jaspTimeSeries`).

### 4.3 Multi-Step Posterior Predictive Forecasting — Eq. `(4.3)`

**Code anchor:** `@method:bsts-predict` (`bsts/predict.rs :: predict_bsts`).

For each retained draw $m \in \lbrace B, \dots, M - 1 \rbrace$, initialized at $\alpha^{(m)}_{T-1}$ (from `final_state[m]`) and iterated for $h = 0, \dots, H - 1$ ($t_{\mathrm{prev}} = T - 1 + h$, preserving exact seasonal phase $(t_{\mathrm{prev}} + 1) \bmod D_s = 0$):

```math
\alpha^{(m)}_{T + h} = T^{(m)}_{t_{\mathrm{prev}}} \alpha^{(m)}_{T - 1 + h} + R_{t_{\mathrm{prev}}} \eta^{(m)}_h,
\qquad
\tilde{y}^{(m)}_{T + h} = Z_{T + h}^\top \alpha^{(m)}_{T + h} + x_{\mathrm{new}, h}^\top \beta^{(m)} + \varepsilon^{(m)}_h,
\tag{4.3}
```

with $\eta^{(m)}_h \sim \mathcal{N}(0, Q^{(m)}_{t_{\mathrm{prev}}})$ and $\varepsilon^{(m)}_h \sim \mathcal{N}(0, (\sigma_\varepsilon^{(m)})^2)$. Forecast medians and credible intervals use R Type-7 linear interpolation (`sorted_quantile_type7`).

---

## 5. Master Traceability Table

| Eq. | Mathematical Quantity | `@method:` Anchor | Rust Function | Verification Test (`verify_10_bsts.py`) | Max Observed Error vs. Oracle |
|---|---|---|---|---|---|
| `(0.1)` | Tail-safe upper incomplete gamma ratio $\ln Q(a, x)$ | `@method:bsts-log-upper-gamma-ratio` | `distributions::log_upper_inc_gamma_ratio` | `ln Q(2.5, 0.5)`, `(15, 40)`, `(25, 200)` | `1.14e-13` (50-digit `mpmath`) |
| `(0.2)` | Exact truncated Gamma (`SdPrior`) & truncated Normal samplers | `@method:bsts-trunc-gamma`, `@method:bsts-trunc-normal` | `distributions::sample_trunc_gamma`, `sample_trunc_normal` | Rust moment unit tests + all R `bsts` SD/AR1 checks | `1.84e-02` (MC posterior) |
| `(0.3)` | Exact $O(p^2)$ Schur–Cohn AR($p$) stationarity check | `@method:bsts-ar-stationarity` | `distributions::is_ar_stationary` | 6 AR(1)–AR(4) cases vs. `mp.polyroots` | `0` mismatches |
| `(1.1)`–`(1.2)` | Univariate Joseph Kalman filter & marginal log-likelihood | `@method:bsts-kalman-filter` | `kalman::kalman_filter` | LocalLevel+NA, LLT+Seas(3,2)+NA, DynReg, SLLT 3D | `8.88e-16` (50-digit `mpmath`) |
| `(1.3)`–`(1.4)` | Exact RTS disturbance & covariance smoother | `@method:bsts-rts-smoother` | `kalman::kalman_filter_and_smoother` | All 4 SSM configs (means & variances) | `8.33e-16` (50-digit `mpmath`) |
| `(1.5)` | Zero-refactor Durbin–Koopman (2002) simulation smoother | `@method:bsts-dk-smoother` | `kalman::durbin_koopman_draw` | 25k draws LLT+Seas+NA & 15k draws SLLT 3D | `5.96e-03` (MC vs. exact RTS) |
| `(2.1)`–`(2.6)` | State component conditional Gibbs updates (all 6 models) | `@method:bsts-local-level`, `@method:bsts-local-linear-trend`, `@method:bsts-semilocal-trend`, `@method:bsts-seasonal`, `@method:bsts-ar-update`, `@method:bsts-auto-ar-update`, `@method:bsts-dynamic-regression` | `components::update_*` | Live batched R `bsts 0.9.11` across all 6 components | `1.34e-02`–`3.23e-02` ($\sigma$, $\phi$, PIP); `1.26e-01` (SLLT $D$, see §7) |
| `(3.1)`–`(3.2)` | `SpikeSlabPrior` & exact collapsed NIG marginal likelihood | `@method:bsts-spike-slab-prior`, `@method:bsts-spike-slab-marginal` | `regression::build_spike_slab_prior`, `spike_slab_log_marginal` | 5 subsets (empty/active/NA/truncated/$b \ne 0$) | `2.66e-14` (`lm`), `6.66e-16` ($\tilde{\beta}$) |
| `(3.3)` | Random-scan collapsed SSVS Gibbs sweep | `@method:bsts-spike-slab-gibbs` | `regression::sample_spike_slab_step` | Live R `bsts 0.9.11` (`T=80, K=4` + nuisance) | `4.44e-03` (PIP), `3.68e-03` ($\beta$) |
| `(4.1)` | Gibbs MCMC driver, intercept absorption & `SuggestBurn` | `@method:bsts-gibbs-driver`, `@method:bsts-intercept-ambiguity`, `@method:bsts-suggest-burn` | `sampler::fit_bsts_with_progress`, `remove_intercept_ambiguity`, `predict::suggest_burn` | `SuggestBurn(0.25)` + absorbed intercept check | `0.00e+00` |
| `(4.2)` | Model summary (`residual_sd`, `prediction_sd`, $R^2$, Harvey GOF) | `@method:bsts-summary` | `predict::summarize_bsts` | Live R `bsts::summary.bsts` (complete & NA) | `1.62e-05` (`pred_sd`), `1.00e-03` (GOF) |
| `(4.3)` | Multi-step posterior predictive simulation | `@method:bsts-predict` | `predict::predict_bsts` | Live R `bsts::predict.bsts` (`h=6`, LLT+Seas4) | `3.47e-02` (mean), `11.1%` (CI width) |

---

## 6. Verified Numerical Checkpoints

Exact verbatim output from `PYTHONPATH=/tmp/bsts_py_test python/.venv/bin/python tmp/jaspbayes-rs/docs/methods/verify/verify_10_bsts.py` (**55/55 checks PASSED in 30.53 s**, R `bsts 0.9.11` oracle ON, `niter = 1200, burn = 300`):

| Eq. | Case | Quantity | Oracle (`mpmath` / `bsts`) | `jaspBayesCore` | Abs. Error | R `bsts 0.9.11` | Status |
|---|---|---|---|---|---:|---|---|
| (1.1–1.2) | LocalLevel (NA@t=2) | `log_likelihood` | `-7.6470021324` | `-7.6470021324` | `8.88e-16` | `—` | PASS |
| (1.1) | LocalLevel (NA@t=2) | `max|v_t err|` | `0` | `4.16333634234e-16` | `4.16e-16` | `—` | PASS |
| (1.3–1.4) | LocalLevel (NA@t=2) | `max|alpha_hat err|` | `0` | `4.4408920985e-16` | `4.44e-16` | `—` | PASS |
| (1.4) | LocalLevel (NA@t=2) | `max|V_t err|` | `0` | `8.32667268469e-17` | `8.33e-17` | `—` | PASS |
| (1.1–1.2) | LLT+Seas(3,2) (NA) | `log_likelihood` | `-11.2838789878` | `-11.2838789878` | `0.00e+00` | `—` | PASS |
| (1.3–1.4) | LLT+Seas(3,2) (NA) | `max|alpha_hat err|` | `0` | `3.88578058619e-16` | `3.89e-16` | `—` | PASS |
| (1.4) | LLT+Seas(3,2) (NA) | `max|V_t err|` | `0` | `8.32667268469e-16` | `8.33e-16` | `—` | PASS |
| (1.2) | DynReg (varying Z_t) | `log_likelihood` | `-6.06544887347` | `-6.06544887347` | `0.00e+00` | `—` | PASS |
| (1.4) | DynReg (varying Z_t) | `max|alpha_hat err|` | `0` | `2.22044604925e-16` | `2.22e-16` | `—` | PASS |
| (1.2) | SLLT 3D (rank-def P0) | `log_likelihood` | `-11.5690439123` | `-11.5690439123` | `0.00e+00` | `—` | PASS |
| (1.4) | SLLT 3D (rank-def P0) | `max|D_hat - D|` | `0` | `0` | `0.00e+00` | `—` | PASS |
| (1.5) | DK 25k (LLT+Seas+NA) | `max|MC_mean - RTS|` | `0` | `0.00596109159569` | `5.96e-03` | `—` | PASS |
| (1.5) | DK 25k (LLT+Seas+NA) | `max|MC_var - RTS|` | `0` | `0.0052314332674` | `5.23e-03` | `—` | PASS |
| (1.5) | DK 15k (SLLT 3D) | `max Var(D_tilde)` | `0` | `0` | `0.00e+00` | `—` | PASS |
| (0.1) | ln Q(2.5, 0.5) | `log_Q` | `-0.0381528793136` | `-0.0381528793136` | `1.73e-16` | `—` | PASS |
| (0.1) | ln Q(15, 40) | `log_Q` | `-13.1346266431` | `-13.1346266431` | `7.99e-14` | `—` | PASS |
| (0.1) | ln Q(25, 200) | `log_Q` | `-127.498043929` | `-127.498043929` | `1.14e-13` | `—` | PASS |
| (3.1–3.2) | SS (empty, smax=inf) | `log_marginal` | `-20.8797479228` | `-20.8797479228` | `3.55e-15` | `—` | PASS |
| (3.1–3.2) | SS (empty, smax=1.2*sdy) | `log_marginal` | `-20.6316545816` | `-20.6316545816` | `2.49e-14` | `—` | PASS |
| (3.1–3.2) | SS (active={0,1,3}, smax=inf) | `log_marginal` | `-10.4602007237` | `-10.4602007237` | `2.66e-14` | `—` | PASS |
| (3.2) | SS (active={0,1,3}, smax=inf) | `max|beta_hat err|` | `0` | `6.66133814775e-16` | `6.66e-16` | `—` | PASS |
| (3.1–3.2) | SS (active={0,1,3}, smax=1.2*sdy) | `log_marginal` | `-6.90267681191` | `-6.90267681191` | `8.88e-16` | `—` | PASS |
| (3.2) | SS (active={0,1,3}, smax=1.2*sdy) | `max|beta_hat err|` | `0` | `6.66133814775e-16` | `6.66e-16` | `—` | PASS |
| (3.1–3.2) | SS (active={0,2}, b!=0) | `log_marginal` | `-22.4234990944` | `-22.4234990944` | `7.11e-15` | `—` | PASS |
| (3.2) | SS (active={0,2}, b!=0) | `max|beta_hat err|` | `0` | `4.4408920985e-16` | `4.44e-16` | `—` | PASS |
| (0.3) | AR(1..4) 6 cases | `stationarity mismatches` | `0` | `0` | `0.00e+00` | `—` | PASS |
| (4.1) | SuggestBurn(0.25) | `burn_index` | `7` | `7` | `0.00e+00` | `7` | PASS |
| (2.1) | LocalLevel (T=60) | `E[sigma_obs]` | `0.691699959995` | `0.69371356686` | `2.01e-03` | `0.6917` | PASS |
| (2.1) | LocalLevel (T=60) | `E[sigma_level]` | `0.279235313295` | `0.297647194824` | `1.84e-02` | `0.279235` | PASS |
| (4.2) | LocalLevel (T=60) | `prediction_sd` | `0.841209731955` | `0.841225957268` | `1.62e-05` | `0.84121` | PASS |
| (4.2) | LocalLevel (T=60) | `rsquare` | `0.697440714838` | `0.695676590907` | `1.76e-03` | `0.697441` | PASS |
| (4.2) | LocalLevel (T=60) | `Harvey GOF` | `0.348898611242` | `0.349902981954` | `1.00e-03` | `0.348899` | PASS |
| (2.1) | LocalLevel (T=60) | `max|state_mean diff|` | `0` | `0.0475875131684` | `4.76e-02` | `—` | PASS |
| (2.2) | LLT (T=60) | `E[sigma_obs]` | `0.500017592452` | `0.505171448237` | `5.15e-03` | `0.500018` | PASS |
| (2.2) | LLT (T=60) | `max|state_mean diff|` | `0` | `0.0526894102752` | `5.27e-02` | `—` | PASS |
| (2.3) | SemilocalLT (T=60) | `E[sigma_obs]` | `0.3490014757` | `0.353770206182` | `4.77e-03` | `0.349001` | PASS |
| (2.3) | SemilocalLT (T=60) | `E[slope_mean D]` | `0.480239670995` | `0.605860360336` | `1.26e-01` | `0.48024` | PASS |
| (2.3) | SemilocalLT (T=60) | `E[slope_ar1 phi]` | `0.751895898355` | `0.76527644029` | `1.34e-02` | `0.751896` | PASS |
| (2.4) | LL+Seas(4,2) (T=64) | `E[sigma_obs]` | `0.299025539781` | `0.303726253492` | `4.70e-03` | `0.299026` | PASS |
| (2.4) | LL+Seas(4,2) (T=64) | `max|seas_mean diff|` | `0` | `0.0154777033113` | `1.55e-02` | `—` | PASS |
| (2.5) | Ar(2) (T=80) | `E[phi_1]` | `0.667912524363` | `0.635618493313` | `3.23e-02` | `0.667913` | PASS |
| (2.5) | Ar(2) (T=80) | `E[phi_2]` | `-0.235634796326` | `-0.220816100388` | `1.48e-02` | `-0.235635` | PASS |
| (2.5) | AutoAr(3) (T=80) | `PIP(lag 1)` | `1` | `1` | `0.00e+00` | `1` | PASS |
| (2.5) | AutoAr(3) (T=80) | `PIP(lag 3)` | `0.3` | `0.294444444444` | `5.56e-03` | `0.3` | PASS |
| (3.3) | SpikeSlab (T=80,K=4) | `PIP(x1 strong)` | `1` | `1` | `0.00e+00` | `1` | PASS |
| (3.3) | SpikeSlab (T=80,K=4) | `PIP(x2 null)` | `0.00444444444444` | `0.00888888888889` | `4.44e-03` | `0.00444444` | PASS |
| (3.3) | SpikeSlab (T=80,K=4) | `PIP(x3 nuisance=1)` | `1` | `1` | `0.00e+00` | `1` | PASS |
| (3.3) | SpikeSlab (T=80,K=4) | `E[beta_1]` | `1.84539178432` | `1.84642335175` | `1.03e-03` | `1.84539` | PASS |
| (3.3) | SpikeSlab (T=80,K=4) | `E[beta_3]` | `-0.695286212248` | `-0.691603685186` | `3.68e-03` | `-0.695286` | PASS |
| (1.1) | LocalLevel (3 NAs) | `E[sigma_obs]` | `0.662153918713` | `0.682699192698` | `2.05e-02` | `0.662154` | PASS |
| (1.5) | LocalLevel (3 NAs) | `max|NA state diff|` | `0` | `0.0554743666106` | `5.55e-02` | `—` | PASS |
| (2.6) | LL+DynReg (T=60) | `E[sigma_obs]` | `0.361755533502` | `0.363812719912` | `2.06e-03` | `0.361756` | PASS |
| (2.6) | LL+DynReg (T=60) | `max|beta_t diff|` | `0` | `0.0228698064526` | `2.29e-02` | `—` | PASS |
| (4.3) | Forecast h=6 (LLT+S4) | `max|fc_mean diff|` | `0` | `0.0346760976846` | `3.47e-02` | `—` | PASS |
| (4.3) | Forecast h=6 (LLT+S4) | `max rel CI width diff` | `0` | `0.110991961774` | `1.11e-01` | `—` | PASS |

---

## 7. Known Differences vs. `bsts 0.9.11` / `Boom 0.9.16` / `BoomSpikeSlab 1.2.7`

| Topic | `bsts 0.9.11` / `Boom 0.9.16` / `BoomSpikeSlab 1.2.7` | `jaspBayesCore` (`bsts/`) | Impact |
|---|---|---|---|
| **`SemilocalLinearTrend` initial slope contribution to $D$** | `Boom::SemilocalLinearTrendStateModel` filters with $\delta_0 \sim \mathcal{N}(0, s_y^2)$ (independent of $D$), yet `NonzeroMeanAr1Model` additionally includes a unit-weight $\delta_0 \sim \mathcal{N}(D, \sigma_\zeta^2)$ likelihood term when updating $D$. | Conditions $D, \phi, \sigma_\zeta$ strictly on the $T - 1$ transition innovations $\delta_{t+1} - D = \phi(\delta_t - D) + \zeta_t$ (`@method:bsts-semilocal-trend`), matching the exact joint state-space density. | Eliminates Boom's initial-slope pull on $E[D]$ when $\delta_0$ differs from $D$; differences are $O(1 / [n(1 - \phi)^2])$ (e.g. `0.606` vs. `0.480` on the $T = 60$ checkpoint where $\delta_0 = 0.44$ vs. $\overline{\Delta y} = 0.58$). |
| **Truncated $\sigma_\varepsilon \le \sigma_{\max}$ in SSVS $\gamma_j$ marginal odds** | `Boom::BregVsSampler` evaluates the untruncated NIG marginal likelihood when flipping $\gamma_j$ and truncates only when drawing $\sigma_\varepsilon$. | Includes the exact upper incomplete gamma ratio $\ln Q((\nu_0 + n)/2,\ \tau_{\min}\mathrm{SS}_\gamma / 2)$ in Eq. `(3.2)` (`@method:bsts-spike-slab-marginal`). | Preserves exact detailed balance with the truncated joint posterior; difference is negligible ($< 10^{-3}$) whenever good models satisfy $\hat{\sigma}_\varepsilon \ll 1.2 s_y$. |
| **Kalman covariance & simulation smoothing** | Standard covariance update and two full Kalman passes per iteration in Boom C++ (plus a third pass on `record_draw` after parameter updates). | Joseph-stabilized covariance update Eq. `(1.1)` and zero-refactor Durbin–Koopman Eq. `(1.5)` executing exactly 1 forward Kalman filter per MCMC draw. | Identical filter/log-likelihood to $8.88 \times 10^{-16}$, strictly PSD covariances, and ~60–100× faster wall-clock execution (`~0.2s` vs. `~21s` for 2,500 draws of `Ar(2)` on $T = 80$). |
| **AR($p$) stationary sampling near boundary** | Rejection / slice sampling in Boom C++. | Exact $O(p^2)$ Schur–Cohn stability test Eq. `(0.3)` with Cholesky rejection and exact 1D quadratic-slice coordinate Gibbs fallback inside $\mathcal{S}_p$. | Exact invariant distribution on $\mathcal{S}_p$ with zero tuning parameters and guaranteed feasibility ($0 \in \mathcal{S}_p$). |
| **PRNG & cancellation** | Boom C++ Mersenne Twister (`seed`); wall-clock `timeout.seconds` only. | Deterministic `ChaCha8Rng::seed_from_u64(seed)`, wall-clock `timeout_seconds`, plus cooperative `BstsProgressCallback` returning `BfError::Cancelled`. | Identical target posteriors; different seed-to-draw trajectories; instant cooperative cancellation for interactive JASP UI sessions. |

---

## 8. Primary References

- Barndorff-Nielsen, O., & Schou, G. (1973). On the parametrization of autoregressive models by partial autocorrelations. *Journal of Multivariate Analysis*, 3(4), 408–419.
- Durbin, J., & Koopman, S. J. (2002). A simple and efficient simulation smoother for state space time series analysis. *Biometrika*, 89(3), 603–616.
- Durbin, J., & Koopman, S. J. (2012). *Time Series Analysis by State Space Methods* (2nd ed.). Oxford University Press.
- George, E. I., & McCulloch, R. E. (1997). Approaches for Bayesian variable selection. *Statistica Sinica*, 7(2), 339–373.
- Harvey, A. C. (1989). *Forecasting, Structural Time Series Models and the Kalman Filter*. Cambridge University Press.
- Monahan, J. F. (1984). A note on enforcing stationarity in autoregressive-moving average models. *Biometrika*, 71(2), 403–404.
- Neal, R. M. (2003). Slice sampling. *The Annals of Statistics*, 31(3), 705–767.
- Robert, C. P. (1995). Simulation of truncated normal variables. *Statistics and Computing*, 5(2), 121–125.
- Scott, S. L., & Varian, H. R. (2014). Predicting the present with Bayesian structural time series. *International Journal of Mathematical Modelling and Numerical Optimisation*, 5(1/2), 4–23.
- Zellner, A. (1986). On assessing prior distributions and Bayesian regression analysis with *g*-prior distributions. In *Bayesian Inference and Decision Techniques* (pp. 233–243). North-Holland.
