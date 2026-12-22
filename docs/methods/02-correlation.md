# Chapter 02 — Bayesian Correlation

| Field | Value |
|---|---|
| **Engine Module** | `crates/jaspbayes-core/src/correlation/{mod,pearson,kendall,spearman}.rs`, `math/{quad,special}.rs` |
| **Reference R Packages** | `bstats` (`bcor.test`), `BayesFactor 0.9.12-4.8` (`correlationBF`), `stats::cor`, `jaspRegression` |
| **Verification Script** | [`verify/verify_02_correlation.py`](verify/verify_02_correlation.py) (35-digit `mpmath` + `BayesFactor 0.9.12-4.8` + R `stats::cor`) |
| **Anchor Validator** | [`check_method_tags.py`](check_method_tags.py) (`14/14` `@method:` anchors in `correlation/`) |
| **Tier 2 Analysis Cards** | `jasp-regression/docs/methods/CorrelationBayesian.md` *(planned)* |
| **Statistical Review** | *Drafted & machine-verified — awaiting expert sign-off (EJ / FB / DvR)* |

---

## 0. Stretched Beta Prior, Hyperbolic Coordinates & Shared Quantile Solver

### 0.1 Stretched Beta Prior on $(-1, 1)$ — Eq. `(0.1)`

All three Bayesian correlation tests in `jaspBayesCore` (Pearson's $r$, Kendall's $\tau_b$, and Spearman's $\rho_s$) place a symmetric stretched Beta prior on the underlying bivariate-normal population correlation $\rho \in (-1, 1)$, parameterized by the JASP prior width $\kappa > 0$ via $a = 1 / \kappa$ (so $(\rho + 1) / 2 \sim \mathrm{Beta}(a, a)$; the default $\kappa = 1$ yields the uniform prior on $(-1, 1)$, $\kappa < 1$ concentrates mass near $0$, and $\kappa > 1$ puts increasing mass near $\pm 1$):

```math
p(\rho \mid \kappa)
= \frac{2^{1 - 2a}}{\mathrm{B}(a, a)}\,(1 - \rho^2)^{a - 1},
\qquad \rho \in (-1, 1),
\qquad a = \frac{1}{\kappa}.
\tag{0.1}
```

By symmetry around $\rho = 0$, the directional priors for $\mathcal{H}_+: \rho > 0$ (`Greater`) and $\mathcal{H}_-: \rho < 0$ (`Less`) are exact half-space truncations with normalization constant $C_{\pm} = 1/2$:

```math
p_{\pm}(\rho \mid \kappa) = 2\,p(\rho \mid \kappa)\,\mathbf{1}[\rho \gtrless 0].
```

**Shared input validation (`CorrelationResult` / `SpearmanResult`):** All raw-vector and sufficient-statistic correlation entry points require $n \ge 3$ (`BfError::InsufficientData`), finite sample values or statistics in $[-1, 1]$, strictly positive finite $\kappa > 0$, and `ci_level` $\in (0, 1)$ (`BfError::InvalidInput`).

---

### 0.2 Unified Singularity-Free Hyperbolic Jacobian & Shared Quantile Solver — Eq. `(0.2)`

Both Pearson's Fisher $z$ transformation ($\rho = \tanh u$) and Kendall's Gudermannian transformation ($\sin(\pi\tau/2) = \tanh z$, derived from Greiner's bivariate-normal identity $\rho = \sin(\pi\tau/2)$) map the stretched Beta prior Eq. `(0.1)` onto the **exact same smooth, strictly log-concave density on $(-\infty, \infty)$** with zero endpoint singularities for every $\kappa > 0$ ($a > 0$):

```math
p(x \mid \kappa)\, dx
= \frac{2^{1 - 2a}}{\mathrm{B}(a, a)}\,\mathrm{sech}^{2a}(x)\, dx
= \exp\Bigl((1 - 2a)\ln 2 - \ln \mathrm{B}(a, a) - 2a\,\ln\cosh(x)\Bigr)\, dx,
\qquad x \in (-\infty, \infty),
\tag{0.2}
```

where `log_cosh` and `softplus` are evaluated without overflow or cancellation for all $x \in \mathbb{R}$:

```math
\ln\cosh(x) = |x| + \ln\!\left(1 + e^{-2|x|}\right) - \ln 2,
\qquad
\mathrm{softplus}(x) = \begin{cases}
x & x > 37, \\
e^x & x < -37, \\
x + \ln(1 + e^{-x}) & 0 \le x \le 37, \\
\ln(1 + e^x) & -37 \le x < 0.
\end{cases}
```

**Shared exact posterior quantile solver (Pearson & Kendall):** Given the unnormalized log-posterior $\ln h(x)$ in unconstrained coordinates ($x = u$ for Pearson; $x = z$ for Kendall), the constrained mode $x_{\mathrm{mode}}$, local width $x_{\mathrm{scale}}$, and known log normalizing constant $\ln Z$, posterior quantiles `(0.5, alpha, 1 - alpha)` where $\alpha = (1 - \gamma)/2$ for credibility level $\gamma =$ `ci_level` are solved in two stages before mapping back to correlation space ($\rho = \tanh u$ or $\tau = \tau(z)$):
1. **Self-verifying single-pass GK15 fast path (`fast_quantiles_from_log_density` in `math/quad.rs`):** Refines $s_{\mathrm{loc}}$ via finite-difference boundary slope if $x_{\mathrm{mode}}$ lies on a truncation boundary (`0.0`), expands `[x_lo, x_hi]` asymmetrically until $\ln h(x) - \ln h(x_{\mathrm{mode}}) < -36$, builds mode-clustered geometric panels at offsets $\lbrace 1.5, 3, 5, 8, 13, 22, 38, 65, 110, 190, 340\rbrace \cdot s_{\mathrm{loc}}$, integrates each panel with 15-point Gauss–Kronrod (G7-K15), and checks **both** an embedded quadrature certificate (`tot_err <= 1e-6 * z_tot`) and exact normalization agreement (`|h_peak + ln(z_tot) - log_norm| <= 1e-5`). Each quantile is then polished within its bracketed panel via up to 10 iterations of safeguarded Newton–bisection with local G7-K15 integration to tolerance $\max\bigl((b-a)\cdot 10^{-9}, 10^{-12}(1+|x|)\bigr)$.
2. **Adaptive `quad_log` bisection fallback:** If either certificate rejects (e.g., pathological or ultra-heavy tails), each quantile falls back to exact CDF evaluation via `quad_log_semi_inf_lower` / `quad_log_semi_inf_upper` / `quad_log_finite` (`eps_rel = 1e-10`, `max_subdivisions = 128`), outward exponential bracketing (up to 60 doublings, capped at $\pm 300$), and 70-iteration bisection to tolerance $\mathrm{clamp}(x_{\mathrm{scale}} \cdot 10^{-7}, 10^{-12}, 10^{-8})$.

---

## 1. Exact Bayesian Pearson Correlation (Jeffreys, 1961; Ly, Verhagen, & Wagenmakers, 2016)

### 1.1 Sample Pearson Correlation — Eq. `(1.1)`

**Code anchor:** `@method:corr-pearson-r` (`crates/jaspbayes-core/src/correlation/pearson.rs :: pearson_r`).

Under the bivariate normal model $(X_i, Y_i) \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}_2(\boldsymbol{\mu}, \Sigma)$ with nuisance means and variances assigned Jeffreys' right-Haar reference prior $p(\mu_x, \mu_y, \sigma_x, \sigma_y) \propto (\sigma_x \sigma_y)^{-1}$, the sample Pearson correlation $r$ and sample size $n$ are jointly sufficient for $\rho$. `pearson_r` computes $r$ in two centered passes and clamps to $[-1, 1]$ (rejecting zero-variance variables where $S_{xx} \le 0$ or $S_{yy} \le 0$):

```math
r = \frac{S_{xy}}{\sqrt{S_{xx}\, S_{yy}}},
\qquad
S_{xx} = \sum_{i=1}^n (x_i - \bar{x})^2,
\quad
S_{yy} = \sum_{i=1}^n (y_i - \bar{y})^2,
\quad
S_{xy} = \sum_{i=1}^n (x_i - \bar{x})(y_i - \bar{y}).
\tag{1.1}
```

---

### 1.2 Exact Two-Sided Marginal Likelihood & Conditional Euler ${}_2F_1$ — Eq. `(1.2)`–`(1.4)`

**Code anchors:** `@method:corr-pearson-bf` (`pearson_bf_from_stat`), `@method:corr-pearson-2f1` (`log_2f1_pearson_bf`).

Integrating the exact sampling density $p(r \mid n, \rho)$ against the stretched Beta prior Eq. `(0.1)` yields the Ly, Verhagen, & Wagenmakers (2016) closed-form two-sided Bayes factor (simplified via Legendre's duplication formula $\frac{2^{1-2a}\sqrt{\pi}}{\mathrm{B}(a,a)} = \frac{\Gamma(a+1/2)}{\Gamma(a)}$):

```math
\ln \mathrm{BF}_{10}
= \ln\Gamma\!\left(a + \frac{n - 1}{2}\right)
  + \ln\Gamma\!\left(a + \frac{1}{2}\right)
  - \ln\Gamma(a)
  - \ln\Gamma\!\left(a + \frac{n}{2}\right)
  + \ln {}_2F_1\!\left(\frac{n - 1}{2},\, \frac{n - 1}{2};\, a + \frac{n}{2};\, r^2\right),
\tag{1.2}
```

where $a = 1/\kappa$.

**Conditional Euler linear transformation (`@method:corr-pearson-2f1`):** Let $p = (n - 1)/2$ and $c = a + n/2$. When $r^2 \to 1^{-}$, ${}_2F_1(p, p; c; r^2)$ diverges if and only if $c - 2p = a + 1 - n/2 < 0$. Applying Euler's transformation blindly when $2p \le c$ (such as $n = 3, \kappa = 1$ where $2p = 2 < c = 2.5$, or narrow priors with $a \ge n/2 - 1$) would turn a convergent hypergeometric function into a divergent one. `log_2f1_pearson_bf` therefore applies Euler's identity **only when $2p > c$**:

```math
\ln {}_2F_1(p, p;\, c;\, r^2)
= \begin{cases}
(c - 2p)\ln(1 - r^2) + \ln {}_2F_1\!\bigl(c - p,\, c - p;\, c;\, r^2\bigr) & \text{if } 2p > c \;\bigl(\tfrac{n}{2} > a + 1\bigr), \\[6pt]
\ln {}_2F_1\!\bigl(p,\, p;\, c;\, r^2\bigr) & \text{if } 2p \le c,
\end{cases}
\tag{1.3}
```

with $\ln(1 - r^2)$ evaluated via `(-r2).ln_1p()` and $c - p = a + 1/2 > 0$.

**Hybrid positive ${}_2F_1$ evaluator (`log_2f1_pos_general` + `log_2f1_beta_integral`):** Every positive-parameter call $\ln {}_2F_1(a', b'; c'; z)$ ($a' > 0$, $c' > b' > 0$, $0 \le z < 1$) with precomputed $\ln(1 - z)$ uses:
1. **Strictly positive power series ($z \le 0.85$):** Sums terms $t_k = t_{k-1} \frac{(a'+k-1)(b'+k-1)}{k(c'+k-1)} z$ up to $k = 5000$, terminating when $t_k \le 10^{-16} S_k$ (immediately falling back to the integral below if $S_k$ overflows or fails to converge within 5000 terms).
2. **Logit-space Euler beta integral ($z > 0.85$ or series fallback):** Substitutes $t = \sigma(w) = (1 + e^{-w})^{-1} \in (0, 1)$ ($dt = t(1-t) dw$) into Euler's integral representation so $(1 - zt)$ never cancels even when $1 - z = 10^{-300}$:

```math
\ln {}_2F_1(a', b';\, c';\, z)
= \ln \int_{-\infty}^{\infty}
    \exp\Bigl(b'\ln t + (c' - b')\ln(1 - t) - a'\ln(1 - z t)\Bigr)\, dw
  - \ln \mathrm{B}(b', c' - b'),
\tag{1.4}
```

with $\ln t = -\mathrm{softplus}(-w)$, $\ln(1 - t) = -\mathrm{softplus}(w)$, and $\ln(1 - zt) = \mathrm{logaddexp}\bigl(0, w + \ln(1 - z)\bigr) - \mathrm{softplus}(w)$, evaluated on $w \in [-700, 700]$ via `quad_log_inf` (`eps_rel = 1e-12`, `max_subdivisions = 256`, center hint $\max(\ln(b'/(c'-b')), -\frac{1}{2}\ln(1-z))$ when $a' > c' - b'$, scale $\mathrm{clamp}(\min(b', c'-b')^{-1/2}, 0.1, 3.0)$).

**Boundary short-circuit ($|r| \ge 1 - 10^{-15}$):** Returns `log_bf10 = -Inf` (`bf10 = 0`, `bf01 = +Inf`) when the sign of $r$ strictly opposes a one-sided hypothesis (`Greater` with $r < 0$, or `Less` with $r > 0$), and `log_bf10 = +Inf` otherwise, with point-mass posterior `post_median = ci_lower = ci_upper = sgn(r)`.

---

### 1.3 Exact Unclamped Fisher $z$ Likelihood Ratio & One-Sided Quadrature — Eq. `(1.5)`–`(1.6)`

**Code anchors:** `@method:corr-pearson-lik-ratio` (`log_pearson_lik_ratio_u`), `@method:corr-pearson-bf` (`pearson_bf_from_stat`).

For one-sided hypotheses and exact posterior quantiles, `jaspBayesCore` uses the exact Ly et al. (2016) reduced likelihood ratio $h^{\ast}(n, r \mid \rho) = p(r \mid n, \rho) / p(r \mid n, 0)$ (rather than Jeffreys' asymptotic approximation), parameterized in **unclamped** Fisher $z$ coordinates $u = \mathrm{atanh}(\rho) \in (-\infty, \infty)$ and $v = \mathrm{atanh}(r)$ via cancellation-free hyperbolic identities:

```math
\ln h^{\ast}(n, r \mid \tanh u)
= \frac{n - 1}{2}\ln(1 - \rho^2)
  + \left(\frac{3}{2} - n\right)\ln(1 - \rho r)
  + \ln {}_2F_1\!\left(\frac{1}{2}, \frac{1}{2};\, n - \frac{1}{2};\, z\right)
  - \ln {}_2F_1\!\left(\frac{1}{2}, \frac{1}{2};\, n - \frac{1}{2};\, \frac{1}{2}\right),
\tag{1.5}
```

where every argument is formed strictly in hyperbolic log-space (no `[-18, 18]` clamping and zero $1 - \rho^2$ or $1 - \rho r$ cancellation):

```math
\begin{aligned}
\ln(1 - \rho^2) &= -2\,\ln\cosh(u), \\
\ln(1 - \rho r) &= \ln\cosh(u - v) - \ln\cosh(u) - \ln\cosh(v), \\
\ln(1 - z) &= \ln(1 - \rho r) - \ln 2, \\
\ln z &= \ln\cosh(u + v) - \ln\cosh(u) - \ln\cosh(v) - \ln 2,
\end{aligned}
```

with $z = 0$ if $\ln z < -740$ else $\min(e^{\ln z}, 1)$, and ${}_2F_1(1/2, 1/2; n - 1/2; z)$ evaluated via `log_2f1_pos_general(..., series_cutoff = 0.85)`.

Combining Eq. `(1.5)` with the hyperbolic prior Eq. `(0.2)` yields the unnormalized log-posterior $\ln h(u)$ whose full-line integral equals the exact two-sided Bayes factor $\int_{-\infty}^{\infty} \exp(\ln h(u)) du = \mathrm{BF}_{10}$. Directional Bayes factors are integrated **directly over the constrained half-space** via `quad_log_semi_inf_upper` ($[0, \infty)$) and `quad_log_semi_inf_lower` ($(-\infty, 0]$) (`eps_rel = 1e-10`, `max_subdivisions = 256`, mode hints $[u_{\mathrm{shrunk}}, v, 0]$ where $u_{\mathrm{shrunk}} = v \cdot n / (n + 2a)$):

```math
\ln h(u) = \ln h^{\ast}(n, r \mid \tanh u) + (1 - 2a)\ln 2 - \ln \mathrm{B}(a, a) - 2a\,\ln\cosh(u),
```

```math
\ln \mathrm{BF}_{+0} = \ln \int_{0}^{\infty} \exp\bigl(\ln h(u)\bigr)\, du + \ln 2,
\qquad
\ln \mathrm{BF}_{-0} = \ln \int_{-\infty}^{0} \exp\bigl(\ln h(u)\bigr)\, du + \ln 2.
\tag{1.6}
```

Because each half-space integrator locates its **own** constrained mode (e.g., at the boundary $u = 0$ when strong data oppose the directional hypothesis), there is zero $1 - F(0)$ cancellation and zero peak-shift underflow at $h(v)$ even at $r = 0.9, n = 5000$ (`Less`).

**Posterior median & equal-tailed CrI:** `find_u_mode` scans a constrained candidate grid (`0`, clamped $u_{\mathrm{shrunk}}$, clamped $v$, and $\pm\lbrace 0.02, 0.2, 0.8, 2.5, 10\rbrace$) followed by 24-step golden-section polish (to $10^{-6}(1+|u|)$), sets local scale $s_u = \max\bigl(\max(n + 2a - 1, 1)^{-1/2}, 10^{-4}\bigr)$, solves Eq. `(0.2)`'s shared quantile pipeline with `log_norm = log_bf10_two_sided` (`TwoSided`) or $\ln I_{\pm}$ (`Greater`/`Less`), and transforms back via $\rho = \tanh u$.

---

### 1.4 Robustness Sweep & $O(N)$ Sequential Prefix Kernel — Eq. `(1.7)`

- **Prior-width robustness (`@method:corr-pearson-robustness`, `pearson_robustness_curve`):** Evaluates `pearson_bf_from_stat(r, n, k, alternative, 0.95)` in parallel via Rayon across every supplied width $k \in \mathcal{K}$, returning `(k, log_bf10)` pairs. Note that the PyO3 binding (`py_pearson_robustness_curve`) exposes the returned prior-width grid under the key `"rscale"` (shared schema with `py_robustness_curve` and `py_kendall_robustness_curve`) alongside `"log_bf10"` and `"bf10"`.
- **Sequential analysis (`@method:corr-pearson-sequential`, `pearson_sequential_at` & `pearson_sequential`):** Computes global means $(\bar{x}_{\mathrm{all}}, \bar{y}_{\mathrm{all}})$ and accumulates single-pass $O(N)$ mean-centered prefix sums $S_{x,k} = \sum_{i=1}^k d_{x,i}$, $S_{y,k} = \sum_{i=1}^k d_{y,i}$, $S_{xx,k} = \sum_{i=1}^k d_{x,i}^2$, $S_{yy,k} = \sum_{i=1}^k d_{y,i}^2$, $S_{xy,k} = \sum_{i=1}^k d_{x,i} d_{y,i}$ where $d_{x,i} = x_i - \bar{x}_{\mathrm{all}}$ and $d_{y,i} = y_i - \bar{y}_{\mathrm{all}}$. At each requested checkpoint $k \in [3, N]$ (or all $3,\dots,N$ when `checkpoints = None`), prefix variances and correlation are recovered in $O(1)$ without catastrophic offset cancellation and dispatched in parallel via Rayon:

```math
V_{x,k} = \max\!\left(0,\, S_{xx,k} - \frac{S_{x,k}^2}{k}\right),
\quad
V_{y,k} = \max\!\left(0,\, S_{yy,k} - \frac{S_{y,k}^2}{k}\right),
\quad
r_k = \mathrm{clamp}\!\left(\frac{S_{xy,k} - S_{x,k} S_{y,k} / k}{\sqrt{V_{x,k}\, V_{y,k}}},\, -1,\, 1\right).
\tag{1.7}
```

If $V_{x,k} \le 0$, $V_{y,k} \le 0$, or `pearson_bf_from_stat` produces a non-finite $\ln\mathrm{BF}_{10}$ (e.g., $|r_k| = 1$ at $k = 3$), the checkpoint emits `(k, 0.0)`.

---

## 2. Exact Bayesian Kendall's $\tau_b$ Correlation (van Doorn, Ly, Marsman, & Wagenmakers, 2018)

### 2.1 Tie-Adjusted Kendall's $\tau_b$ — Eq. `(2.1)`

**Code anchor:** `@method:corr-kendall-tau` (`crates/jaspbayes-core/src/correlation/kendall.rs :: kendall_tau_b`).

Over all $n_0 = n(n-1)/2$ unordered index pairs $0 \le i < j < n$, `kendall_tau_b` counts concordant pairs $C$, discordant pairs $D$, $x$ only ties $T_x$, $y$ only ties $T_y$, and joint ties $T_{xy}$, returning the exact tie-adjusted Kendall's $\tau_b$ (matching R's `stats::cor(x, y, method = "kendall")`):

```math
\tau_b = \frac{C - D}{\sqrt{\bigl(n_0 - (T_x + T_{xy})\bigr)\bigl(n_0 - (T_y + T_{xy})\bigr)}},
\qquad n_0 = \frac{n(n - 1)}{2},
\tag{2.1}
```

clamped to $[-1, 1]$ (rejecting all-tied inputs where the denominator is $\le 0$).

---

### 2.2 Asymptotic $T^{\ast}$ Likelihood & Bivariate-Normal Induced Prior — Eq. `(2.2)`–`(2.3)`

**Code anchor:** `@method:corr-kendall-bf` (`crates/jaspbayes-core/src/correlation/kendall.rs :: kendall_bf_from_stat`).

Following van Doorn, Ly, Marsman, & Wagenmakers (2018), inference is performed on the variance-stabilized test statistic $T^{\ast}$ under its limiting unit-variance Gaussian likelihood:

```math
T^{\ast} = \tau_b \sqrt{\frac{9n(n - 1)}{4n + 10}},
\qquad
T^{\ast} \mid \tau \sim \mathcal{N}\!\bigl(\mu(\tau),\, 1\bigr),
\qquad
\mu(\tau) = \frac{3}{2}\tau\sqrt{n},
\tag{2.2}
```

whose exact log-likelihood ratio relative to $\mathcal{H}_0: \tau = 0$ is $\ln \ell(\tau) = T^{\ast}\mu(\tau) - \frac{1}{2}\mu(\tau)^2$.

Assuming an underlying bivariate normal copula, Greiner's relation $\rho = \sin(\pi\tau / 2)$ pushes the stretched Beta prior Eq. `(0.1)` onto $\tau \in (-1, 1)$ with Jacobian $|d\rho/d\tau| = \frac{\pi}{2}\cos(\pi\tau / 2)$:

```math
p(\tau \mid \kappa)
= \frac{\pi\, 2^{-2a}}{\mathrm{B}(a, a)} \cos\!\left(\frac{\pi \tau}{2}\right)^{2a - 1},
\qquad \tau \in (-1, 1),
\qquad a = \frac{1}{\kappa}.
\tag{2.3}
```

Notice that whenever $\kappa > 2$ ($a < 1/2$), the exponent $2a - 1 < 0$ produces integrable **endpoint singularities** at $\tau \to \pm 1$ that cause direct quadrature on $[-1, 1]$ to lose accuracy or fail.

---

### 2.3 Gudermannian Change of Variables & Independent Half-Space Quadrature — Eq. `(2.4)`–`(2.5)`

**Code anchor:** `@method:corr-kendall-bf` (`kendall_bf_from_stat`).

To eliminate every endpoint singularity for all $\kappa > 0$ simultaneously, `jaspBayesCore` applies the exact **Gudermannian substitution** $\sin(\pi\tau/2) = \tanh z$ ($z \in (-\infty, \infty)$), under which $\cos(\pi\tau/2) = \mathrm{sech}(z)$, $d\tau/dz = \frac{2}{\pi}\mathrm{sech}(z)$, and the inverse map `gudermannian_tau(z)` is evaluated overflow-free across the entire real line:

```math
\tau(z)
= \frac{2}{\pi}\arcsin(\tanh z)
= \begin{cases}
1 - \dfrac{4}{\pi}\arctan(e^{-z}) & z \ge 0, \\[8pt]
-1 + \dfrac{4}{\pi}\arctan(e^{z}) & z < 0,
\end{cases}
\qquad
\frac{d\tau}{dz} = \frac{2}{\pi}\,\mathrm{sech}(z).
\tag{2.4}
```

Multiplying Eq. `(2.3)` by $d\tau/dz$ cancels the $\cos(\pi\tau/2)^{2a-1}$ singularity identically and yields the smooth log-integrand Eq. `(0.2)` combined with Eq. `(2.2)`:

```math
\ln h(z) = T^{\ast}\,\mu\bigl(\tau(z)\bigr) - \frac{1}{2}\mu\bigl(\tau(z)\bigr)^2 + (1 - 2a)\ln 2 - \ln \mathrm{B}(a, a) - 2a\,\ln\cosh(z).
```

Both half-spaces are integrated independently in log-space via `quad_log_semi_inf_lower` on $(-\infty, 0]$ and `quad_log_semi_inf_upper` on $[0, \infty)$ (`eps_rel = 1e-10`, `max_subdivisions = 256`, hints $[z_{\mathrm{shrunk}}, z_{\mathrm{mle}}, 0]$ where $\tau_{\mathrm{mle}} = \mathrm{clamp}(T^{\ast}/\mu_{\mathrm{scale}}, -0.999999, 0.999999)$, $z_{\mathrm{mle}} = \mathrm{atanh}(\mathrm{clamp}(\sin(\pi\tau_{\mathrm{mle}}/2), -1+10^{-15}, 1-10^{-15}))$, and $z_{\mathrm{shrunk}} = z_{\mathrm{mle}} \cdot \mu_{\mathrm{scale}}^2 / (\mu_{\mathrm{scale}}^2 + 2a)$):

```math
\ln I_{-} = \ln \int_{-\infty}^{0} \exp\bigl(\ln h(z)\bigr)\, dz,
\qquad
\ln I_{+} = \ln \int_{0}^{\infty} \exp\bigl(\ln h(z)\bigr)\, dz,
```

```math
\ln \mathrm{BF}_{10} = \mathrm{logaddexp}(\ln I_{-},\, \ln I_{+}),
\qquad
\ln \mathrm{BF}_{+0} = \ln I_{+} + \ln 2,
\qquad
\ln \mathrm{BF}_{-0} = \ln I_{-} + \ln 2.
\tag{2.5}
```

**Posterior median & equal-tailed CrI:** `find_z_mode` scans `0`, clamped $z_{\mathrm{shrunk}}$, clamped $z_{\mathrm{mle}}$, and $\pm\lbrace 10^{-4}, 10^{-3}, 10^{-2}, 0.05, 0.2, 0.5, 1, 2, 4, 10, 30\rbrace$, refines with 45 golden-section steps (tolerance $10^{-10}(1+|z|)$), sets local scale $s_z = \max\Bigl(\bigl[((2/\pi)\mu_{\mathrm{scale}})^2 + 2a\bigr]^{-1/2}, 10^{-4}\Bigr)$, invokes the shared Eq. `(0.2)` quantile pipeline, and maps back to $\tau$ via `gudermannian_tau`.

---

### 2.4 Kendall Robustness Sweep & Sequential Kernel

- **Prior-width robustness (`@method:corr-kendall-robustness`, `kendall_robustness_curve`):** Evaluates `kendall_bf_from_stat(tau, n, k, alternative, 0.95)` in parallel via Rayon across all supplied `kappas`. As with Pearson, the PyO3 binding (`py_kendall_robustness_curve`) returns the prior-width grid under the key `"rscale"`.
- **Sequential analysis (`@method:corr-kendall-sequential`, `kendall_sequential_at`):** Evaluates `kendall_tau_b(&x[..k], &y[..k])` and `kendall_bf_from_stat` in parallel across all requested checkpoints $k \in [3, N]$ (or $3,\dots,N$ when `checkpoints = None`), emitting `(k, 0.0)` whenever a prefix is all-tied or produces a non-finite $\ln\mathrm{BF}_{10}$.

---

## 3. Parallel Latent-Normal Gibbs Bayesian Spearman's $\rho_s$ (van Doorn et al., 2020)

### 3.1 Sample Spearman's $\rho_s$ & Latent Bivariate Normal Rank Model — Eq. `(3.1)`–`(3.2)`

**Code anchors:** `@method:corr-spearman-rho` (`crates/jaspbayes-core/src/correlation/spearman.rs :: spearman_rho`), `@method:corr-spearman-bf` (`spearman_bf`).

Sample Spearman's $\rho_s$ is computed by assigning 1-indexed average midranks (`average_ranks`) to $x$ and $y$ and delegating to `pearson_r`:

```math
\hat{\rho}_s = r\bigl(\mathrm{rank}(x),\, \mathrm{rank}(y)\bigr).
\tag{3.1}
```

Following van Doorn, Ly, Marsman, & Wagenmakers (2020), the observed ranks $(r_{x,i}, r_{y,i})_{i=1}^n$ are modeled as monotonic transformations of latent bivariate standard normal variables governed by latent Pearson correlation $\rho$ under the stretched Beta prior Eq. `(0.1)`, linked to population Spearman's $\rho_s$ via Kruskal's (1958) bivariate normal identity:

```math
(Z_{x,i}, Z_{y,i}) \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}_2\!\left(\mathbf{0},\, \begin{pmatrix} 1 & \rho \\ \rho & 1 \end{pmatrix}\right),
\qquad
\rho \sim p(\rho \mid \kappa),
\qquad
\rho_s = \frac{6}{\pi}\arcsin\!\left(\frac{\rho}{2}\right).
\tag{3.2}
```

---

### 3.2 Parallel Metropolis-within-Gibbs Sampler with Tie-Block Bounds — Eq. `(3.3)`–`(3.4)`

**Code anchors:** `@method:corr-spearman-cond-post` (`eval_log_post_z`), `@method:corr-spearman-bf` (`spearman_bf`).

**Chain configuration & initialization:** `spearman_bf` runs $C = \max(2, n_{\mathrm{chains}})$ independent chains in parallel via Rayon (PyO3 default `n_chains = 4`), each retaining $S = \max(200, n_{\mathrm{samples}})$ post-burn-in draws (PyO3 default `n_samples = 1000`) after explicit burn-in $B = \max(\lfloor S / 5 \rfloor, 100)$. Chain `cid` is deterministically seeded with `ChaCha8Rng::seed_from_u64(seed.wrapping_add(cid * 7919 + 13))`. Latent scores initialize at van der Waerden normal scores $z_{x,i}^{(0)} = \Phi^{-1}(r_{x,i}/(n+1))$, $z_{y,i}^{(0)} = \Phi^{-1}(r_{y,i}/(n+1))$, and latent Fisher $z$ initializes at $z^{(0)} = \mathrm{atanh}\bigl(\mathrm{clamp}(2\sin(\pi\hat{\rho}_s / 6), -0.95, 0.95)\bigr)$.

Each Gibbs iteration executes three steps:

1. **Full tie-block latent $Z_x$ and $Z_y$ updates:** `build_tie_blocks` partitions the sorted observation indices into contiguous equal-rank tie blocks $B_1, \dots, B_K$. For every block $b = 1,\dots,K$ and every observation $i \in B_b$, the truncation bounds scan the **entire** adjacent strictly smaller and strictly larger tie blocks (preserving exact tie invariance):

```math
Z_{x,i} \mid Z_y, \rho, \text{ranks}
\sim \mathcal{TN}\!\left(\rho Z_{y,i},\, \mathrm{sech}(z);\, L_{x,b},\, U_{x,b}\right),
\qquad
L_{x,b} = \max_{k \in B_{b-1}} Z_{x,k},
\quad
U_{x,b} = \min_{k \in B_{b+1}} Z_{x,k},
\tag{3.3}
```

with $L_{x,1} = -\infty$ and $U_{x,K} = +\infty$, and symmetrically for $Z_{y,i}$ with conditional mean $\rho Z_{x,i}$. The conditional standard deviation is computed without cancellation as $\sqrt{1-\rho^2} = \mathrm{sech}(z) = \max(\exp(-\ln\cosh z), 10^{-12})$. Every truncated-normal draw uses `sample_trunc_norm_exact` (`math/special.rs`): bulk inverse CDF when interval probability $> 10^{-10}$, Robert (1995) optimal shifted-exponential rejection sampling ($\alpha = (a + \sqrt{a^2 + 4})/2$, up to 256 proposals) in wide extreme tails, and log-space survival inversion (`log_ndtr` + `log1mexp` + `log_norm_ppf`) in narrow extreme tails.

2. **Cancellation-free conditional log-posterior in Fisher $z$ (`@method:corr-spearman-cond-post`):** Letting $S_{-} = \sum_{i=1}^n (z_{x,i} - z_{y,i})^2$, $S_{+} = \sum_{i=1}^n (z_{x,i} + z_{y,i})^2$, and $Q = \sum_{i=1}^n (z_{x,i}^2 + z_{y,i}^2)$, the bivariate normal quadratic form satisfies the strictly non-negative identity $(Q - 2\rho\sum_i z_{x,i} z_{y,i})/(1 - \rho^2) = \frac{1}{4} S_{-} e^{2z} + \frac{1}{4} S_{+} e^{-2z} + \frac{1}{2} Q$. Combining the bivariate normal likelihood $(1 - \rho^2)^{-n/2} \exp(-\frac{1}{2}\text{quad})$, stretched Beta prior $(1-\rho^2)^{a-1}$, and Fisher $z$ Jacobian $d\rho/dz = 1 - \rho^2 = \mathrm{sech}^2(z)$ gives the exact unnormalized conditional log-posterior `eval_log_post_z`:

```math
\ln \tilde{p}(z \mid Z_x, Z_y)
= (n - 2a)\,\ln\cosh(z)
  - \frac{1}{2}\left(\frac{1}{4} S_{-}\, e^{2z} + \frac{1}{4} S_{+}\, e^{-2z} + \frac{1}{2} Q\right),
\qquad |z| \le 350.
\tag{3.4}
```

3. **Random-walk Metropolis–Hastings step for $z$:** Proposes $z' \sim \mathcal{N}(z, \sigma_{\mathrm{MH}}^2)$ with $\sigma_{\mathrm{MH}} = \mathrm{clamp}(1.5/\sqrt{n}, 10^{-4}, 0.35)$ and accepts with probability $\min\bigl(1, \exp(\ln\tilde{p}(z') - \ln\tilde{p}(z))\bigr)$.

---

### 3.3 Rao–Blackwellized Savage–Dickey Bayes Factor & Tail Fallback — Eq. `(3.5)`–`(3.7)`

**Code anchors:** `@method:corr-spearman-rb-integral` (`log_half_integral_z`), `@method:corr-spearman-bf` (`spearman_bf`).

Rather than fitting a noisy `logspline` KDE to posterior draws of $\rho_s$ (which fails or reverses sign when draws are concentrated far from $0$), `jaspBayesCore` computes an **exact log-space Rao–Blackwellized Savage–Dickey estimator** directly from the full conditional Eq. `(3.4)`. Because $|d\rho/d\rho_s|$ cancels between prior and posterior at $\rho = \rho_s = 0$ and $|d\rho/dz|_{z=0} = \mathrm{sech}^2(0) = 1$, the conditional density at zero satisfies $p(\rho = 0 \mid Z_x, Z_y) = p(z = 0 \mid Z_x, Z_y) = \exp\bigl(\ln\tilde{p}(0) - \ln Z_{\mathrm{tot}}\bigr)$.

For each post-burn-in draw $m = 1,\dots,M$ ($M = C \cdot S$), `log_half_integral_z` (`@method:corr-spearman-rb-integral`) integrates both half-lines of Eq. `(3.4)` in $\sim 1 \mu\text{s}$:

```math
\ln Z_{-}^{(m)} = \ln \int_{-\infty}^{0} \exp\bigl(\ln \tilde{p}_m(z)\bigr)\, dz,
\qquad
\ln Z_{+}^{(m)} = \ln \int_{0}^{\infty} \exp\bigl(\ln \tilde{p}_m(z)\bigr)\, dz,
\qquad
\ln Z_{\mathrm{tot}}^{(m)} = \mathrm{logaddexp}\!\left(\ln Z_{-}^{(m)},\, \ln Z_{+}^{(m)}\right).
\tag{3.5}
```

**Algorithm (`log_half_integral_z`):** Initializes at the unconstrained approximate mode $z_0 = \frac{1}{4}\ln(S_{+}/S_{-})$ clamped to the target half-line, runs up to 12 iterations of safeguarded Newton optimization using the exact analytic gradient and Hessian (`grad_hess_log_post_z`, step clamped to $[-2, 2]$, early stop at $|\Delta z| < 10^{-11}$ or active boundary optimum $z = 0$ with opposing slope), estimates local curvature or boundary-slope scale, dynamically brackets $[l, r]$ inside the half-line until $\ln\tilde{p}_m(t) - \ln\tilde{p}_m(z^{\ast}) < -42$ (capped at $\pm 340$), and integrates $\exp(\ln\tilde{p}_m(t) - \ln\tilde{p}_m(z^{\ast}))$ with a **48-step composite Simpson rule**.

Pooling all $M$ finite draws across chains yields the log-space Rao–Blackwellized two-sided and directional Bayes factors:

```math
\begin{aligned}
\ln \hat{p}(\rho = 0 \mid \text{ranks}) &= \mathrm{logsumexp}_{m=1}^M \!\left(\ln \tilde{p}_m(0) - \ln Z_{\mathrm{tot}}^{(m)}\right) - \ln M, \\
\ln \widehat{\mathrm{BF}}_{10} &= (1 - 2a)\ln 2 - \ln \mathrm{B}(a, a) - \ln \hat{p}(\rho = 0 \mid \text{ranks}), \\
\ln \widehat{\mathrm{BF}}_{\pm 0} &= \ln \widehat{\mathrm{BF}}_{10} + \mathrm{logsumexp}_{m=1}^M \!\left(\ln Z_{\pm}^{(m)} - \ln Z_{\mathrm{tot}}^{(m)}\right) - \ln M + \ln 2.
\end{aligned}
\tag{3.6}
```

Because $\exp(\ln Z_{+}^{(m)} - \ln Z_{\mathrm{tot}}^{(m)}) + \exp(\ln Z_{-}^{(m)} - \ln Z_{\mathrm{tot}}^{(m)}) = 1$ at every draw $m$, the estimators satisfy the exact directional partition identity $\widehat{\mathrm{BF}}_{10} = \frac{1}{2}(\widehat{\mathrm{BF}}_{+0} + \widehat{\mathrm{BF}}_{-0})$ for identical seeds.

**Convergence diagnostic & constrained quantile fallback — Eq. `(3.7)`:**
- **Gelman–Rubin $\hat{R}$:** Classic unsplit between/within-chain variance ratio `gelman_rubin_rhat` across the $C$ post-burn-in $\rho_s$ chains of length $S$: $\hat{R} = \sqrt{\bigl(\frac{S-1}{S} W + \frac{1}{S} B\bigr) / W}$.
- **Posterior median & equal-tailed CrI:** Uses linear-interpolated empirical quantiles (`quantile_sorted`) over all $M$ draws (`TwoSided`) or sign-filtered draws (`Greater`: $\rho_s > 0$; `Less`: $\rho_s < 0$) whenever at least 10 draws fall inside the constrained region. When fewer than 10 draws satisfy a strongly opposing directional hypothesis, `spearman_bf` falls back to log-space truncated-normal quantile inversion parameterized by the pooled sample mean $\bar{\rho}_s$ and SD $\hat{\sigma}_s = \max(s_{\rho_s}, 10^{-6})$ (`log_norm_sf` / `log_norm_cdf` + `log_norm_ppf`):

```math
q_{\mathrm{Greater}}(q)
= \mathrm{clamp}\!\left(2\bar{\rho}_s - \Phi_{\bar{\rho}_s, \hat{\sigma}_s}^{-1}\!\Bigl((1 - q)\,\bar{\Phi}_{\bar{\rho}_s, \hat{\sigma}_s}(0)\Bigr),\, 0,\, 1\right),
\qquad
q_{\mathrm{Less}}(q)
= \mathrm{clamp}\!\left(\Phi_{\bar{\rho}_s, \hat{\sigma}_s}^{-1}\!\Bigl(q\,\Phi_{\bar{\rho}_s, \hat{\sigma}_s}(0)\Bigr),\, -1,\, 0\right).
\tag{3.7}
```

---

## 4. Master Traceability Table

| Eq. | Mathematical Quantity | `@method:` Anchor | Rust Function | Verification Test | Max Observed Error vs. Oracle |
|---|---|---|---|---|---|
| `(1.1)` | Sample Pearson $r$ | `@method:corr-pearson-r` | `correlation::pearson::pearson_r` | `verify_02_correlation.py` | $2.22 \times 10^{-16}$ |
| `(1.3)`–`(1.4)` | Conditional Euler + logit-beta $\ln {}_2F_1$ | `@method:corr-pearson-2f1` | `correlation::pearson::log_2f1_pearson_bf` | `verify_02_correlation.py` (5 cases), `audit_correlations_pearson_kendall_and_spearman` | $3.69 \times 10^{-13}$ (incl. $r=0.99, n=100$) |
| `(1.5)` | Unclamped Fisher $z$ $\ln h^{\ast}(n, r \mid \rho)$ | `@method:corr-pearson-lik-ratio` | `correlation::pearson::log_pearson_lik_ratio_u` | `verify_02_correlation.py` (identity + 4 directional cases) | $3.64 \times 10^{-13}$ |
| `(1.2)`, `(1.6)` | Pearson $\ln\mathrm{BF}_{10}$, $\ln\mathrm{BF}_{\pm 0}$, median & CrI | `@method:corr-pearson-bf` | `correlation::pearson::pearson_bf_from_stat` | `verify_02_correlation.py`, `golden_jasp_correlations_pearson_kendall_spearman` | $3.69 \times 10^{-13}$ (BF), $3.02 \times 10^{-12}$ (quantiles) |
| `(1.2)` | Pearson prior-width robustness sweep | `@method:corr-pearson-robustness` | `correlation::pearson::pearson_robustness_curve` | `verify_02_correlation.py` (5 $\kappa$ grid) | $1.40 \times 10^{-13}$ |
| `(1.7)` | Pearson $O(N)$ sequential prefix kernel | `@method:corr-pearson-sequential` | `correlation::pearson::pearson_sequential_at` | `verify_02_correlation.py` ($n = 3 \dots 15$) | $1.67 \times 10^{-13}$ |
| `(2.1)` | Tie-adjusted Kendall's $\tau_b$ | `@method:corr-kendall-tau` | `correlation::kendall::kendall_tau_b` | `verify_02_correlation.py` (ties vs. R `stats::cor`) | $0.00 \times 10^{0}$ |
| `(2.2)`–`(2.5)` | Kendall Gudermannian $\ln\mathrm{BF}$, median & CrI | `@method:corr-kendall-bf` | `correlation::kendall::kendall_bf_from_stat` | `verify_02_correlation.py` (5 BF + 3 quantiles), `audit_correlations_pearson_kendall_and_spearman` | $4.00 \times 10^{-15}$ (BF, incl. $\kappa=50$), $3.11 \times 10^{-15}$ (quantiles) |
| `(2.5)` | Kendall prior-width robustness sweep | `@method:corr-kendall-robustness` | `correlation::kendall::kendall_robustness_curve` | `verify_02_correlation.py` (3 $\kappa$ grid) | $2.22 \times 10^{-15}$ |
| `(2.5)` | Kendall parallel sequential kernel | `@method:corr-kendall-sequential` | `correlation::kendall::kendall_sequential_at` | `verify_02_correlation.py` ($n = 3 \dots 15$) | $0.00 \times 10^{0}$ |
| `(3.1)` | Sample Spearman $\rho_s$ (midranks) | `@method:corr-spearman-rho` | `correlation::spearman::spearman_rho` | `verify_02_correlation.py` (ties vs. R `stats::cor`) | $0.00 \times 10^{0}$ |
| `(3.4)` | Cancellation-free conditional $\ln\tilde{p}(z \mid Z_x, Z_y)$ | `@method:corr-spearman-cond-post` | `correlation::spearman::eval_log_post_z` | `verify_02_correlation.py` ($\rho$ vs. $z$ oracle) | $0.00 \times 10^{0}$ |
| `(3.5)` | Per-draw 48-step Simpson RB half-integrals | `@method:corr-spearman-rb-integral` | `correlation::spearman::log_half_integral_z` | `verify_02_correlation.py` (RB partition identity) | $3.55 \times 10^{-15}$ |
| `(3.2)`–`(3.7)` | Parallel Gibbs Spearman BF, $\hat{R}$, & tail CrI | `@method:corr-spearman-bf` | `correlation::spearman::spearman_bf` | `verify_02_correlation.py`, `audit_correlations_pearson_kendall_and_spearman` | $\hat{R} = 1.0129$, seed determinism $0.00 \times 10^{0}$ |

---

## 5. Verified Numerical Checkpoints

Reproduced directly by running `python3 docs/methods/verify/verify_02_correlation.py` (35-digit `mpmath` using independent `mp.hyp2f1`, direct Fisher $z$ quadrature, algebraic endpoint desingularization $s = (1 \mp \tau)^{2a}$ in $\tau$ coordinates, and direct bivariate normal $\rho$ integration, cross-checked against `BayesFactor 0.9.12-4.8` and R `stats::cor`):

| Eq. | Benchmark Case | Quantity | `mpmath` (35 dps) | `jaspBayesCore` | Abs. Error | R Reference (`BayesFactor` / `stats`) |
|---|---|---|---:|---:|---:|---:|
| `(1.1)` | Sample Pearson $r$ ($n=15$ with ties) | $r$ | `0.991311356` | `0.991311356` | `2.22e-16` | — |
| `(1.2)` | Pearson two-sided ($r=0.4, n=25, \kappa=1.0$) | $\ln\mathrm{BF}_{10}$ | `0.464318909` | `0.464318909` | `6.91e-14` | `0.4643189` |
| `(1.2)` | Pearson small $n$ ($r=0.4, n=3, \kappa=1.0$, $2p \le c$) | $\ln\mathrm{BF}_{10}$ | `-0.337284664` | `-0.337284664` | `8.33e-16` | `-0.3372847` |
| `(1.2)` | Pearson extreme ($r=0.99, n=100, \kappa=1.0$) | $\ln\mathrm{BF}_{10}$ | `185.983384689` | `185.983384689` | `3.69e-13` | **`NA`** *(series non-convergence)* |
| `(1.2)` | Pearson narrow prior ($r=0.4, n=25, \kappa=0.2$) | $\ln\mathrm{BF}_{10}$ | `0.793587889` | `0.793587889` | `4.69e-14` | `0.7935879` |
| `(1.2)` | Pearson wide prior ($r=0.4, n=25, \kappa=2.0$) | $\ln\mathrm{BF}_{10}$ | `0.105175024` | `0.105175024` | `3.48e-14` | `0.1051750` |
| `(1.5)` | Pearson Fisher $z$ integral vs. closed-form ${}_2F_1$ | $\ln\mathrm{BF}_{10}$ | `0.464318909` | `0.464318909` | `0.00e+00` | — |
| `(1.6)` | Pearson `greater` ($r=0.4, n=25, \kappa=1.0$) | $\ln\mathrm{BF}_{+0}$ | `1.128718772` | `1.128718772` | `6.66e-16` | `1.1279354` *(Jeffreys approx)* |
| `(1.6)` | Pearson `less` ($r=0.4, n=25, \kappa=1.0$) | $\ln\mathrm{BF}_{-0}$ | `-2.406083958` | `-2.406083958` | `4.44e-16` | `-2.4059148` *(Jeffreys approx)* |
| `(1.6)` | Pearson opposing `less` ($r=0.7, n=30, \kappa=1.0$) | $\ln\mathrm{BF}_{-0}$ | `-3.030492069` | `-3.030492069` | `0.00e+00` | `-3.0303493` *(Jeffreys approx)* |
| `(1.6)` | Pearson extreme opposing ($r=0.9, n=5000$, `less`) | $\ln\mathrm{BF}_{-0}$ | `-8.411579663` | `-8.411579663` | `3.64e-13` | **`-Inf`** *(underflow to 0)* |
| `(1.6)` | Pearson posterior median ($r=0.4, n=25, \kappa=1.0$) | $\mathrm{Med}(\rho \mid r)$ | `0.366673516` | `0.366673516` | `3.02e-12` | — |
| `(1.6)` | Pearson posterior 95% CrI lower | $q_{0.025}$ | `-0.011194558` | `-0.011194558` | `9.71e-17` | — |
| `(1.6)` | Pearson posterior 95% CrI upper | $q_{0.975}$ | `0.652662277` | `0.652662277` | `1.11e-16` | — |
| `(1.7)` | Pearson robustness sweep (5 $\kappa$ grid) | $\max \lvert \Delta \ln \mathrm{BF} \rvert$ | `0.000000000` | `0.000000000` | `1.40e-13` | — |
| `(1.7)` | Pearson $O(N)$ sequential vs. direct `pearson_bf` | $\max \lvert \Delta \ln \mathrm{BF} \rvert$ | `0.000000000` | `0.000000000` | `1.67e-13` | — |
| `(2.1)` | Sample Kendall $\tau_b$ ($n=15$ with ties) | $\tau_b$ | `0.951456311` | `0.951456311` | `0.00e+00` | `0.9514563` |
| `(2.5)` | Kendall two-sided ($\tau=0.35, n=30, \kappa=1.0$) | $\ln\mathrm{BF}_{10}$ | `2.100777994` | `2.100777994` | `0.00e+00` | — |
| `(2.5)` | Kendall `greater` ($\tau=0.35, n=30, \kappa=1.0$) | $\ln\mathrm{BF}_{+0}$ | `2.790057645` | `2.790057645` | `0.00e+00` | — |
| `(2.5)` | Kendall opposing `less` ($\tau=0.6, n=40, \kappa=1.0$) | $\ln\mathrm{BF}_{-0}$ | `-3.526414523` | `-3.526414523` | `4.00e-15` | — |
| `(2.5)` | Kendall wide prior ($\tau=0.35, n=30, \kappa=2.0$) | $\ln\mathrm{BF}_{10}$ | `1.808862150` | `1.808862150` | `6.66e-16` | — |
| `(2.5)` | Kendall endpoint singularity ($\tau=0.35, n=30, \kappa=50$) | $\ln\mathrm{BF}_{10}$ | `-0.818344766` | `-0.818344766` | `2.66e-15` | — |
| `(2.5)` | Kendall posterior median ($\tau=0.35, n=30, \kappa=1.0$) | $\mathrm{Med}(\tau \mid \tau_b)$ | `0.317525179` | `0.317525179` | `0.00e+00` | — |
| `(2.5)` | Kendall posterior 95% CrI lower | $q_{0.025}$ | `0.084049722` | `0.084049722` | `9.71e-17` | — |
| `(2.5)` | Kendall posterior 95% CrI upper | $q_{0.975}$ | `0.549351389` | `0.549351389` | `3.11e-15` | — |
| `(2.5)` | Kendall robustness sweep (3 $\kappa$ grid) | $\max \lvert \Delta \ln \mathrm{BF} \rvert$ | `0.000000000` | `0.000000000` | `2.22e-15` | — |
| `(2.5)` | Kendall sequential vs. direct `kendall_bf` ($n=3\dots 15$) | $\max \lvert \Delta \ln \mathrm{BF} \rvert$ | `0.000000000` | `0.000000000` | `0.00e+00` | — |
| `(3.1)` | Sample Spearman $\rho_s$ ($n=15$ with ties) | $\rho_s$ | `0.988351254` | `0.988351254` | `0.00e+00` | `0.9883513` |
| `(3.4)` | Spearman conditional $\ln p(0 \mid Z_x, Z_y)$ ($\rho$ vs. $z$) | $\ln p(0 \mid Z_x, Z_y)$ | `-10.257379057` | `-10.257379057` | `0.00e+00` | — |
| `(3.6)` | Spearman RB partition $\ln\bigl(\frac{1}{2}(\mathrm{BF}_{+0} + \mathrm{BF}_{-0})\bigr)$ | $\ln\mathrm{BF}_{10}$ | `28.610104625` | `28.610104625` | `3.55e-15` | — |
| `(3.6)` | Spearman deterministic seed (`seed=42`, $4 \times 1000$) | $\lvert \Delta \ln\mathrm{BF}_{10} \rvert$ | `0.000000000` | `0.000000000` | `0.00e+00` | — |

**Spearman MCMC recovery checkpoint (`n=30`, tie-heavy, `4 x 1000` draws, `seed=42`, $\hat{\rho}_s = 0.955444$):** $\ln\widehat{\mathrm{BF}}_{10} = 28.610105$, $\ln\widehat{\mathrm{BF}}_{+0} = 29.303252$, $\ln\widehat{\mathrm{BF}}_{-0} = -3.449260$, $\mathrm{Med}(\rho_s \mid \text{ranks}) = 0.964240$, 95% CrI $[0.899937, 0.989635]$, opposing `less` truncated-normal fallback 95% CrI $[-0.002344, -0.000016]$, $\hat{R} = 1.0129$.

---

## 6. Known Differences vs. `BayesFactor 0.9.12-4.8`, `bstats`, & `jaspRegression`

1. **Pearson extreme $r \to \pm 1$ hypergeometric convergence:** `BayesFactor 0.9.12-4.8` (`.bf10Exact`) sums at most 2,000 raw terms of ${}_2F_1((n-1)/2, (n-1)/2; a+n/2; r^2)$ and returns `NA` (`Series not converged`) at $r = 0.99, n = 100, \kappa = 1$. `jaspBayesCore` applies Euler's transformation conditionally (Eq. `(1.3)`) and switches to the cancellation-free logit-space Euler beta integral (Eq. `(1.4)`) for $z > 0.85$, achieving `3.69e-13` error (`185.983384689`).
2. **Exact vs. approximate one-sided Pearson tests & opposing tails:** `BayesFactor 0.9.12-4.8` (`.bfCorNumerical(..., approx = TRUE)`) evaluates one-sided correlation Bayes factors with Jeffreys' asymptotic likelihood instead of the exact Ly et al. (2016) ${}_2F_1$ likelihood ratio (introducing $O(10^{-3})$ error at $r = 0.4, n = 25$), and shifts its integrand by the unconstrained peak at $\rho = r$, causing total underflow (`0`, $\ln\mathrm{BF}_{-0} = -\infty$) at $r = 0.9, n = 5000$ (`Less`). `jaspBayesCore` integrates the exact unclamped Fisher $z$ likelihood ratio Eq. `(1.5)`–`(1.6)` independently on each half-line, matching 35-digit `mpmath` to `3.64e-13` (`-8.411579663`) and matching `bstats::bcor.test(..., method = "pearson")` to $\sim 14$ digits across normal regimes.
3. **Kendall endpoint singularities ($\kappa > 2$) & opposing one-sided tails:** Direct integration of Eq. `(2.3)` on $\tau \in [-1, 1]$ (as in `bstats` / `jaspRegression` using `stats::integrate`) encounters integrable $\cos(\pi\tau/2)^{2a-1}$ endpoint singularities for $\kappa > 2$ ($a < 1/2$) and tail underflow when data strongly oppose a directional hypothesis. `jaspBayesCore`'s Gudermannian transformation Eq. `(2.4)`–`(2.5)` removes all endpoint singularities analytically for every $\kappa > 0$ (verified to `2.66e-15` at $\kappa = 50$) and integrates each half-space around its own constrained mode (verified to `4.00e-15` on opposing $\tau = 0.6, n = 40$, `Less`).
4. **Spearman Rao–Blackwellized Savage–Dickey vs. `logspline` KDE & tie handling:** `jaspRegression` estimates Spearman Bayes factors by applying a non-parametric `logspline` density estimator to Gibbs draws of $\rho_s$, which introduces KDE bandwidth variance and breaks down (including positive sign reversals) when strong correlation leaves zero draws near $\rho_s = 0$ or inside an opposing half-space. `jaspBayesCore` runs parallel multi-chain Gibbs with explicit burn-in $\max(\lfloor S/5\rfloor, 100)$, scans full adjacent tie blocks (Eq. `(3.3)`), evaluates the exact log-space Rao–Blackwellized Savage–Dickey ratio and half-space probabilities via Eq. `(3.4)`–`(3.6)`, reports unsplit Gelman–Rubin $\hat{R}$, and applies the log-space truncated-normal quantile fallback Eq. `(3.7)` when $< 10$ draws satisfy an opposing directional constraint.
5. **Robustness curve PyO3 schema key:** Both `py_pearson_robustness_curve` and `py_kendall_robustness_curve` return the stretched Beta width grid under the dictionary key `"rscale"` (matching `py_robustness_curve` for $t$ tests) even though the mathematical parameter is $\kappa = 1/a$.

---

## 7. References

- Jeffreys, H. (1961). *Theory of Probability* (3rd ed.). Oxford University Press.
- Kruskal, W. H. (1958). Ordinal measures of association. *Journal of the American Statistical Association*, 53(284), 814–861.
- Ly, A., Verhagen, J., & Wagenmakers, E.-J. (2016). Harold Jeffreys's default Bayes factor hypothesis tests: Explanation, extension, and application in psychology. *Journal of Mathematical Psychology*, 72, 19–32.
- Ly, A., Marsman, M., & Wagenmakers, E.-J. (2018). Analytic posteriors for Pearson's correlation coefficient. *Statistica Neerlandica*, 72(1), 4–13.
- Morey, R. D., & Rouder, J. N. (2024). *BayesFactor: Computation of Bayes Factors for Common Designs* (R package version 0.9.12-4.8).
- Robert, C. P. (1995). Simulation of truncated normal variables. *Statistics and Computing*, 5(2), 121–125.
- van Doorn, J., Ly, A., Marsman, M., & Wagenmakers, E.-J. (2018). Bayesian estimation for Kendall's $\tau$ using a latent normal approach. *Statistics & Probability Letters*, 142, 47–53.
- van Doorn, J., Ly, A., Marsman, M., & Wagenmakers, E.-J. (2020). Bayesian rank-based hypothesis testing for the rank sum test, the signed rank test, and Spearman's $\rho$. *Journal of Applied Statistics*, 47(16), 2984–3006.
