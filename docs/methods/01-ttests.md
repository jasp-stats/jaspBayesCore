# Chapter 01 — Bayesian T-Tests

| Field | Value |
|---|---|
| **Engine Module** | `crates/jaspbayes-core/src/ttest/{mod,jzs,informed,equivalence,wilcoxon}.rs`, `math/special.rs` |
| **Reference R Packages** | `BayesFactor 0.9.12-4.8` (`ttest.tstat`, `ttestBF`), `jaspTTests` |
| **Verification Script** | [`verify/verify_01_ttests.py`](verify/verify_01_ttests.py) (35-digit `mpmath` + `BayesFactor 0.9.12-4.8`) |
| **Anchor Validator** | [`check_method_tags.py`](check_method_tags.py) (`15/15` `@method:` anchors) |
| **Tier 2 Analysis Cards** | `jasp-ttests/docs/methods/TTestBayesianIndependentSamples.md` |
| **Statistical Review** | *Drafted & machine-verified — awaiting expert sign-off (EJ / FB / DvR)* |

---

## 0. Sufficient Statistics & Exact Noncentral $t$ Likelihood

### 0.1 Design Parameterization — Eq. `(1.1)`

All parametric Bayesian $t$ tests in `jaspBayesCore` reduce raw data to a triple $(t, n_{\mathrm{eff}}, \nu)$ under the classical normal-error model with standardized effect size $\delta = \mu / \sigma$ (one-sample / paired) or $\delta = (\mu_1 - \mu_2) / \sigma$ (independent equal-variance):

| Design | Sample Statistic $t$ | Effective Size $n_{\mathrm{eff}}$ | Degrees of Freedom $\nu$ | Code Anchor |
|---|---|---|---|---|
| **One-sample** ($x_1,\dots,x_n$, null $\mu_0$) | $t = \dfrac{\bar{x} - \mu_0}{s / \sqrt{n}}$ | $n$ | $n - 1$ | `@method:jzs-ttest-one-sample` |
| **Paired** ($d_i = x_i - y_i$, $i=1,\dots,n$) | $t = \dfrac{\bar{d}}{s_d / \sqrt{n}}$ | $n$ | $n - 1$ | `@method:jzs-ttest-paired` |
| **Independent** (groups $n_1, n_2$, pooled $s_p$) | $t = \dfrac{\bar{x}_1 - \bar{x}_2}{s_p \sqrt{1/n_1 + 1/n_2}}$ | $\dfrac{n_1 n_2}{n_1 + n_2}$ | $n_1 + n_2 - 2$ | `@method:jzs-ttest-independent` |

Here $s^2 = \frac{1}{n-1}\sum_{i=1}^n (x_i - \bar{x})^2$ and $s_p^2 = \frac{(n_1-1)s_1^2 + (n_2-1)s_2^2}{n_1 + n_2 - 2}$. Under $\mathcal{H}_0: \delta = 0$, the sufficient statistic follows a central Student $t$ distribution $T \sim t_\nu$ with density $f_t(t \mid \nu)$. Under $\delta \neq 0$, integrating out the nuisance variance $\sigma^2$ with the scale-invariant Jeffreys prior $p(\sigma^2) \propto 1/\sigma^2$ (and flat location prior $p(\mu) \propto 1$ for two-sample grand mean) yields the exact noncentral $t$ marginal likelihood:

```math
p(t \mid \delta) = f_{\mathrm{nct}}\!\left(t \;\middle|\; \nu,\, \lambda = \sqrt{n_{\mathrm{eff}}}\,\delta\right)
\tag{1.1}
```

**Degenerate inputs (`se <= 0`):** If all observations are constant at the null value ($s = 0$ and $\bar{x} = \mu_0$), `one_sample_ttest_bf` / `paired_ttest_bf` / `independent_ttest_bf` return $t = 0$ (`log_bf10 = 0`, `bf10 = 1`) or propagate `±Inf` when $s = 0$ with non-zero difference; inputs with $n < 2$ (or $n_1 < 2$ or $n_2 < 2$) or non-finite values return `JaspBayesError::InvalidInput`.

---

### 0.2 Exact Noncentral $t$ Log-Density (`log_dnct`) — Eq. `(0.1)`–`(0.2)`

**Code anchor:** `@method:special-log-dnct` (`crates/jaspbayes-core/src/math/special.rs :: log_dnct`).

Unlike implementations that rely on normal or saddlepoint approximations in the tails, `jaspBayesCore` evaluates $\ln f_{\mathrm{nct}}(t \mid \nu, \lambda)$ **exactly** across the entire $(t, \nu, \lambda)$ plane (including extreme opposing tails where $t\lambda \ll 0$). Starting from $T = (Z + \lambda) / \sqrt{V/\nu}$ with independent $Z \sim \mathcal{N}(0, 1)$ and $V \sim \chi^2_\nu$, substituting $s = \sqrt{V/\nu} \in (0, \infty)$ ($v = \nu s^2$, $dv = 2\nu s ds$) gives:

```math
f_{\mathrm{nct}}(t \mid \nu, \lambda)
= \frac{2\,(\nu/2)^{\nu/2}}{\sqrt{2\pi}\,\Gamma(\nu/2)}
  \int_0^\infty \exp\bigl(g(s)\bigr)\, ds,
\qquad
g(s) = \nu \ln s - \frac{1}{2}\Bigl[(t s - \lambda)^2 + \nu s^2\Bigr].
\tag{0.1}
```

Because $g''(s) = -\nu/s^2 - (t^2 + \nu) < 0$ everywhere on $(0, \infty)$, $g(s)$ is **strictly concave** with a unique analytical mode $s^{\ast}$ satisfying $a (s^{\ast})^2 - b s^{\ast} - \nu = 0$, where $a = t^2 + \nu$ and $b = t\lambda$. To avoid catastrophic cancellation when $b < 0$, the code evaluates the positive root via the rationalized quadratic formula:

```math
s^* = \begin{cases}
\dfrac{b + \sqrt{b^2 + 4a\nu}}{2a} & b \ge 0, \\[8pt]
\dfrac{2\nu}{-b + \sqrt{b^2 + 4a\nu}} & b < 0,
\end{cases}
\qquad
\sigma_s = \left(\frac{\nu}{(s^*)^2} + a\right)^{-1/2}.
\tag{0.2}
```

Factoring out $g(s^{\ast})$ reduces the integrand to $\exp(g(s) - g(s^{\ast})) \in (0, 1]$, which is integrated on $[\max(0, s^{\ast} - 14\sigma_s), s^{\ast} + 14\sigma_s]$ via a 45-point Euler–Maclaurin rule with embedded 23-point error certificate (falling back to adaptive Gauss–Kronrod G7-K15 at `eps_rel = 1e-11` when needed), combined with Stirling-stabilized evaluation of $\ln\bigl(2(\nu/2)^{\nu/2}/\Gamma(\nu/2)\bigr)$ for large $\nu$. At $\lambda = 0$, `log_dnct` short-circuits directly to the closed-form central Student $t$ log-density.

---

## 1. Default JZS Bayesian T-Test (Rouder et al., 2009)

**Code anchor:** `@method:jzs-ttest-bf` (`crates/jaspbayes-core/src/ttest/jzs.rs :: ttest_bf_from_stat`).

Under the Jeffreys–Zellner–Siow (JZS) default prior, the standardized effect size follows a zero-centered Cauchy distribution with scale $r > 0$ (JASP default $r = \sqrt{2}/2 \approx 0.7071$):

```math
\delta \sim \mathrm{Cauchy}(0, r)
\iff
\delta \mid g \sim \mathcal{N}(0, g),
\quad
g \sim \mathrm{Inv\text{-}Gamma}\!\left(\tfrac{1}{2},\, \tfrac{r^2}{2}\right).
```

### 1.1 Two-Sided JZS Marginal Likelihood — Eq. `(1.2)`

Integrating out $\delta$ conditionally on $g$ collapses the noncentral $t$ integral to the closed-form Rouder et al. (2009) scale mixture in $g \in (0, \infty)$. `jaspBayesCore` transforms to $u = \ln g \in (-\infty, \infty)$ ($dg = e^u du$) so the integrand is smooth and log-concave in standard regimes:

```math
\mathrm{BF}_{10} = \int_{-\infty}^{\infty} \exp\bigl(\ell(u)\bigr)\, du,
\qquad
\ell(u) = \ell_{\mathrm{lik}}(u) + \ell_{\mathrm{pri}}(u),
\tag{1.2}
```

where, letting $h(u) = \ln(1 + n_{\mathrm{eff}} e^u) = \mathrm{softplus}(u + \ln n_{\mathrm{eff}})$ (evaluated without overflow via $\mathrm{softplus}(x) = x$ for $x > 37$, $e^x$ for $x < -37$, $\ln(1+e^x)$ otherwise):

```math
\ell_{\mathrm{lik}}(u)
= -\frac{1}{2} h(u)
  - \frac{\nu + 1}{2}\left[\ln\!\left(1 + \frac{t^2}{\nu}\, e^{-h(u)}\right) - \ln\!\left(1 + \frac{t^2}{\nu}\right)\right],
```

```math
\ell_{\mathrm{pri}}(u)
= \ln r - \frac{1}{2}\ln(2\pi) - \frac{1}{2}u - \frac{r^2}{2} e^{-u}.
```

**Numerical algorithm (`ttest_bf_from_stat` for `TwoSided`):**
1. **Multi-mode detection:** When $r \ll 1$ and $|t|$ is large, $\ell(u)$ becomes **bimodal** with a prior peak near $u_{\mathrm{prior}} = 2\ln r$ and a likelihood peak near $u_{\mathrm{data}} = \ln(t^2 / n_{\mathrm{eff}})$. A single-mode integrator can miss one peak completely. The code scans a bracketed grid covering both $u_{\mathrm{prior}}$ and $u_{\mathrm{data}}$ on $[-700, 700]$ and refines candidate peaks.
2. **Domain splitting:** If two distinct modes have log-heights within $35$ log-units of each other, the integral is split at their midpoint $u_{\mathrm{mid}}$ into lower and upper semi-infinite log-space integrals (`quad_log_semi_inf_lower` / `quad_log_semi_inf_upper`) and recombined via `log_add_exp`.
3. **Quadrature:** Each unimodal segment is integrated in log-space using the 45-point Euler–Maclaurin fast path with embedded 23-point certificate, falling back to adaptive Gauss–Kronrod G7-K15 (`eps_rel = 1e-10`, `max_subdivisions = 200`).

---

### 1.2 One-Sided JZS Bayes Factor — Eq. `(1.3)`

For directional alternatives $\mathcal{H}_+: \delta > 0$ (`Greater`) and $\mathcal{H}_-: \delta < 0$ (`Less`), the prior is the half-Cauchy $\pi_{\pm}(\delta) = 2 \mathrm{Cauchy}(\delta \mid 0, r) \mathbf{1}[\delta \gtrless 0]$.

**Critical implementation detail:** `ttest_bf_from_stat` does **not** evaluate one-sided JZS Bayes factors via the Rouder $g$ mixture multiplied by $2 P(\delta \gtrless 0 \mid t, g)$ or by subtracting $1 - P(\delta > 0 \mid t)$ from the two-sided BF. Instead, for `Greater` and `Less`, it immediately delegates to `@method:informed-ttest-bf` with `InformedPrior::Cauchy { location: 0.0, scale: rscale }`, integrating the exact noncentral $t$ joint log-density directly over the constrained half-line $A \in \lbrace [0, \infty), (-\infty, 0]\rbrace$:

```math
\ln \mathrm{BF}_{\pm 0}
= \ln \int_A \exp\Bigl(\ln f_{\mathrm{nct}}\!\bigl(t \mid \nu, \sqrt{n_{\mathrm{eff}}}\,\delta\bigr) + \ln \mathrm{Cauchy}(\delta \mid 0, r)\Bigr)\, d\delta
  - \ln\left(\frac{1}{2}\right)
  - \ln f_t(t \mid \nu).
\tag{1.3}
```

**Why this matters:** When strong data oppose the directional hypothesis (e.g., $t = +12, n_1 = 40, n_2 = 37$, testing $\mathcal{H}_-: \delta < 0$), $P(\delta > 0 \mid t) = 1 - O(10^{-20})$. Subtracting from $1$ in `f64` suffers catastrophic cancellation — `BayesFactor 0.9.12-4.8` returns $\ln\mathrm{BF}_{-0} = +9.846$ (spuriously favoring $\delta < 0$ by $18{,}890:1$!), whereas Eq. `(1.3)` evaluates the exact half-space integral to $\ln\mathrm{BF}_{-0} = -3.552459764$ (`Abs Err = 5.24e-13` vs. 35-digit `mpmath`).

---

### 1.3 Posterior Density, Credible Intervals & Savage–Dickey Identity — Eq. `(1.4)`–`(1.5)`

**Code anchors:** `@method:informed-ttest-posterior-summary` and `@method:informed-ttest-posterior-curve` (`crates/jaspbayes-core/src/ttest/informed.rs`; both `ttest_posterior_summary` and `ttest_posterior_curve` in `jzs.rs` delegate here with `Cauchy(0, r)`).

On the hypothesis support $A$ (either $(-\infty, \infty)$, $[0, \infty)$, or $(-\infty, 0]$), with prior normalization mass $C_A = \int_A \pi(\delta) d\delta$ and joint marginal integral $\ln Z_A = \ln \int_A f_{\mathrm{nct}}(t \mid \nu, \sqrt{n_{\mathrm{eff}}} \delta) \pi(\delta) d\delta$:

```math
\ln p(\delta \mid t, \mathcal{H}_A)
= \ln f_{\mathrm{nct}}\!\bigl(t \mid \nu, \sqrt{n_{\mathrm{eff}}}\,\delta\bigr)
  + \ln \pi(\delta)
  - \ln Z_A,
\qquad \delta \in A.
\tag{1.4}
```

- **Exact quantiles (median & equal-tailed CrI):** Evaluated by exact numerical CDF inversion (`constrained_posterior_cdf` at `eps_rel = 1e-10`, `max_subdivisions = 128`) using outward exponential bracketing around $\hat{\delta} = t / \sqrt{n_{\mathrm{eff}}}$ followed by 80-iteration bisection to tolerance $\mathrm{clamp}(d_{\mathrm{scale}} \cdot 10^{-6}, 10^{-12}, 10^{-7})$.
- **Savage–Dickey density ratio (Dickey & Lientz, 1970):** At $\delta = 0$, $f_{\mathrm{nct}}(t \mid \nu, 0) = f_t(t \mid \nu)$, so Eq. `(1.4)` satisfies the exact identity:

```math
\ln \mathrm{BF}_{A0}
= \ln \pi_A(0) - \ln p(0 \mid t, \mathcal{H}_A),
\qquad
\pi_A(0) = \frac{\pi(0)}{C_A}.
\tag{1.5}
```

---

### 1.4 Robustness Sweep & $O(N)$ Sequential Prefix Kernels — Eq. `(1.6)`

- **Prior-width robustness (`@method:jzs-ttest-robustness`):** Evaluates `ttest_bf_from_stat` across a user-supplied grid of Cauchy scales $r \in \mathcal{R}$ in parallel using Rayon. For one-sided hypotheses, every grid point uses deterministic Eq. `(1.3)` quadrature (zero Monte Carlo jitter).
- **Sequential analysis (`@method:jzs-ttest-sequential-one-sample`, `@method:jzs-ttest-sequential-independent`):** Computes the cumulative trajectory $\bigl(k, \ln\mathrm{BF}_{10}(x_{1:k})\bigr)$ in $O(N)$ prefix-sum work plus Rayon parallelism across checkpoints. To prevent floating-point cancellation when observations share a large constant offset, values are first mean-centered ($z_i = x_i - \bar{x}_{\mathrm{all}}$) before accumulating running sums $S_k = \sum_{i \le k} z_i$ and $Q_k = \sum_{i \le k} z_i^2$, yielding exact prefix variance:

```math
s_k^2 = \frac{1}{k - 1}\left(Q_k - \frac{S_k^2}{k}\right),
\qquad
\bar{x}_k = \bar{x}_{\mathrm{all}} + \frac{S_k}{k}.
\tag{1.6}
```

**Implementation edge cases:**
- When prefix standard error is zero (`se <= 0`), both sequential kernels emit `(k, 0.0)` ($\mathrm{BF}_{10} = 1$).
- `sequential_independent` skips non-finite rows and rows with group code $\notin \lbrace 0, 1\rbrace$, emits checkpoints beginning at the first row with $n_1 \ge 2$ and $n_2 \ge 2$ (returning 1-based row position $k + 1$), and when valid checkpoints exceed `max_points` (250 in `jasp-ttests`), applies uniform integer striding that always preserves both the first valid and final observations.
- `sequential_one_sample_at` expects pre-filtered finite input and evaluates exactly at caller-requested sample sizes `checkpoints`.

---

## 2. Informed Bayesian T-Test (Gronau, Ly, & Wagenmakers, 2020)

**Code anchor:** `@method:informed-ttest-bf` (`crates/jaspbayes-core/src/ttest/informed.rs :: informed_ttest_bf_from_stat`).

### 2.1 Informed Prior Families — Eq. `(2.1)`–`(2.2)`

Three location-scale prior families are supported on $\delta \in \mathbb{R}$, truncated to $A \in \lbrace (-\infty,\infty), [0,\infty), (-\infty,0]\rbrace$ with prior truncation mass $C_A = \int_A \pi(\delta) d\delta$:

| Prior Variant | Unconstrained Density $\pi(\delta)$ | Notes |
|---|---|---|
| **Normal** $\mathcal{N}(\mu_0, \sigma_0^2)$ | $\dfrac{1}{\sigma_0\sqrt{2\pi}}\exp\left(-\dfrac{(\delta - \mu_0)^2}{2\sigma_0^2}\right)$ | Exact closed form for `TwoSided` (Eq. `(2.3)`). |
| **Student $t$** $t_\kappa(\mu_0, \gamma)$ | $\dfrac{\Gamma((\kappa+1)/2)}{\gamma\sqrt{\pi\kappa} \Gamma(\kappa/2)}\left(1 + \dfrac{(\delta-\mu_0)^2}{\kappa\gamma^2}\right)^{-(\kappa+1)/2}$ | Includes Oosterwijk prior ($\mu_0 = 0.35, \gamma = 0.102, \kappa = 3$). |
| **Cauchy** $\mathrm{Cauchy}(\mu_0, \gamma)$ | $\dfrac{1}{\pi\gamma}\left(1 + \dfrac{(\delta - \mu_0)^2}{\gamma^2}\right)^{-1}$ | Reduces to default JZS when $\mu_0 = 0, \gamma = r$. |

For general priors (and all one-sided hypotheses), the Bayes factor is evaluated directly in log-space:

```math
\ln \mathrm{BF}_{A0}
= \ln \int_A \exp\Bigl(\ln f_{\mathrm{nct}}\!\bigl(t \mid \nu, \sqrt{n_{\mathrm{eff}}}\,\delta\bigr) + \ln \pi(\delta)\Bigr)\, d\delta
  - \ln C_A
  - \ln f_t(t \mid \nu).
\tag{2.2}
```

**Multi-mode quadrature (`integrate_log_delta_interval`):** Scans around $\hat{\delta} = t/\sqrt{n_{\mathrm{eff}}}$, prior location $\mu_0$, and boundary $0$ to detect up to 3 local modes within 45 log-units of the global peak (crucial when a sharp prior like Oosterwijk's conflicts with strong data). Splits at consecutive mode midpoints and integrates each unimodal segment in log-space (`eps_rel = 1e-9`, `max_subdivisions = 256`).

### 2.2 Exact Closed Form for Two-Sided Informed Normal — Eq. `(2.3)`

When `prior` is `InformedPrior::Normal { mean: mu, sd: sigma }` and `alternative == TwoSided`, integrating $\delta \sim \mathcal{N}(\mu_0, \sigma_0^2)$ against $Z + \sqrt{n_{\mathrm{eff}}} \delta \sim \mathcal{N}(\sqrt{n_{\mathrm{eff}}} \mu_0, 1 + n_{\mathrm{eff}}\sigma_0^2)$ collapses analytically (Gronau, Ly, & Wagenmakers, 2020) without outer quadrature:

```math
\ln m_1(t)
= -\ln s + \ln f_{\mathrm{nct}}\!\left(\frac{t}{s} \;\middle|\; \nu,\; \frac{\sqrt{n_{\mathrm{eff}}}\,\mu_0}{s}\right),
\qquad
s = \sqrt{1 + n_{\mathrm{eff}}\,\sigma_0^2},
\tag{2.3}
```

and $\ln \mathrm{BF}_{10} = \ln m_1(t) - \ln f_t(t \mid \nu)$ with reported `rel_error = 1e-12`. One-sided Informed Normal uses Eq. `(2.2)` directly over $[0,\infty)$ or $(-\infty, 0]$.

---

## 3. Bayesian Equivalence T-Test (Morey & Rouder, 2011; Linde et al., 2023)

**Code anchor:** `@method:equivalence-ttest-bf` (`crates/jaspbayes-core/src/ttest/equivalence.rs :: equivalence_ttest_bf_from_stat`).

Given an equivalence region $[L, U]$ with $L < U$ and hypothesis support $A$ (`TwoSided`: $(-\infty,\infty)$; `Greater`: $[0,\infty)$; `Less`: $(-\infty, 0]$), define the clipped in-region interval $I = [L, U] \cap A$ (requiring $I$ to have strictly positive width) and complement $O = A \setminus I = O_- \cup O_+$.

### 3.1 Cancellation-Free Prior & Posterior Odds — Eq. `(3.1)`–`(3.3)`

Prior masses $\ln P(\delta \in I \mid \mathcal{H}_A)$ and $\ln P(\delta \in O \mid \mathcal{H}_A)$ are computed directly without $1 - F(x)$ cancellation:
- **Cauchy:** Exact trigonometric identity $\arctan(b) - \arctan(a) = \arctan\bigl((b-a)/(1+ab)\bigr)$ when $ab > -1$.
- **Normal:** Log normal tail `log_ndtr` paired with `log1mexp` (or log-space quadrature for thin interior intervals).
- **Student $t$:** Exact upper-tail beta representation `log_t_upper_tail` + `log1mexp` / log-space quadrature.

Unnormalized posterior log-masses on $I$ and $O$ are integrated **separately** in log-space (`eps_rel = 1e-10`, `max_subdivisions = 256`):

```math
\ln Z_I = \ln \int_I f_{\mathrm{nct}}\!\bigl(t \mid \nu, \sqrt{n_{\mathrm{eff}}}\,\delta\bigr)\,\pi(\delta)\, d\delta,
\qquad
\ln Z_O = \mathrm{logaddexp}\bigl(\ln Z_{O_-},\, \ln Z_{O_+}\bigr).
\tag{3.1}
```

The interval-vs-complement equivalence Bayes factor (and overlapping / non-overlapping variants) follow directly from log-odds without ever subtracting a CDF from $1$:

```math
\ln \mathrm{BF}_{\in/\notin}
= (\ln Z_I - \ln Z_O) - \bigl(\ln P(\delta \in I) - \ln P(\delta \in O)\bigr),
\tag{3.2}
```

```math
\ln \mathrm{BF}_{\in/1} = (\ln Z_I - \ln Z_A) - \ln P(\delta \in I),
\qquad
\ln \mathrm{BF}_{\notin/1} = (\ln Z_O - \ln Z_A) - \ln P(\delta \in O),
\tag{3.3}
```

where $\ln Z_A = \mathrm{logaddexp}(\ln Z_I, \ln Z_O)$, ensuring exact stability even when $t = 12$ makes $P(\delta \in I \mid t) < 10^{-14}$ (where `1 - P` fails in `f64`).

**Subtlety:** `EquivalenceResult.log_bf10` always stores the **two-sided** point-null $\ln \mathrm{BF}_{10}$ regardless of the directional `alternative` flag, matching JASP's equivalence table layout.

---

## 4. Rank-Based Bayesian T-Tests (van Doorn et al., 2020)

**Code anchors:** `@method:rank-mann-whitney-bf`, `@method:rank-wilcoxon-signed-rank-bf`, `@method:rank-savage-dickey-rb` (`crates/jaspbayes-core/src/ttest/wilcoxon.rs`).

### 4.1 Latent-Normal Data Augmentation Model — Eq. `(4.1)`–`(4.2)`

Rather than imposing normality directly on the raw measurements, van Doorn et al. (2020) model the observed ranks as monotonic transformations of latent Gaussian variables with standardized location shift $\delta \sim \mathrm{Cauchy}(0, r)$ (represented hierarchically as $\delta \mid g \sim \mathcal{N}(0, g)$, $g \sim \mathrm{Inv\text{-}Gamma}(1/2, r^2/2)$):

- **Bayesian Mann–Whitney (`@method:rank-mann-whitney-bf`):** Latent scores $z_{1,i} \sim \mathcal{N}(-\delta/2, 1)$ ($i=1,\dots,n_1$) and $z_{2,j} \sim \mathcal{N}(+\delta/2, 1)$ ($j=1,\dots,n_2$) are ordered to match the combined sample ranks (ties share unconstrained within-tie bounds from the strictly smaller and strictly larger distinct rank groups). Reported JASP effect size uses the `x - y` orientation $\delta_{\mathrm{JASP}} = -\delta_{\mathrm{int}}$.
- **Bayesian Wilcoxon Signed-Rank (`@method:rank-wilcoxon-signed-rank-bf`):** Non-zero differences $d_i$ are ranked by $|d_i|$ with sign preserved: positive differences constrain $z_i \in (a_i, b_i) \subset (0, \infty)$ and negative differences constrain $z_i \in (-b_i, -a_i) \subset (-\infty, 0)$. **Exact zero differences ($d_i = 0$) are retained** in the latent-normal model rather than silently dropped, with symmetric truncation bounds:

```math
z_i \mid d_i = 0,\, \delta \;\sim\; \mathcal{TN}\!\bigl(\delta, 1;\; -b_0,\, +b_0\bigr),
\tag{4.1}
```

where $b_0$ is the smallest absolute latent value among all non-zero observations (shrinking $\mathrm{BF}_{10}$ appropriately toward $\mathcal{H}_0$ as exact ties at zero accumulate), while the reported classical $W^+$ statistic sums positive ranks over non-zero differences only.

**Gibbs Sampling Mechanics (`wilcoxon.rs`):**
- Chains: $C = \max(2, n_{\mathrm{chains}})$ (JASP default $5$); post-burn-in draws per chain: $S = \max(50, n_{\mathrm{samples}})$ (default $1000$); burn-in: $B = \max(\lfloor S/4 \rfloor, 200)$; latent inner sweeps per outer step: `n_gibbs_inner = 10` (with deterministic per-chain seeding).
- Conditional updates for each $z_i$ draw from exact truncated normal $\mathcal{TN}(\mu, 1; a, b)$ using Robert (1995) exponential proposal rejection in extreme tails.
- Given latent scores $z$ and scale parameter $g$, the full conditional of $\delta$ is exact Gaussian:

```math
\delta \mid z, g \sim \mathcal{N}\!\bigl(\mu_c,\, \sigma_c^2\bigr),
\qquad
\text{with }
\begin{cases}
\sigma_c^2 = \left(\dfrac{n_1 + n_2}{4} + \dfrac{1}{g}\right)^{-1},\;
\mu_c = \sigma_c^2 \cdot \dfrac{\sum z_2 - \sum z_1}{2} & \text{(Mann–Whitney)}, \\[10pt]
\sigma_c^2 = \left(n + \dfrac{1}{g}\right)^{-1},\;
\mu_c = \sigma_c^2 \sum_{i=1}^n z_i & \text{(Wilcoxon Signed-Rank)},
\end{cases}
\tag{4.2}
```

and $g \mid \delta \sim \mathrm{Inv\text{-}Gamma}\bigl(1, (\delta^2 + r^2)/2\bigr)$.

### 4.2 Rao–Blackwellized Savage–Dickey Estimator — Eq. `(4.3)`–`(4.4)`

**Code anchor:** `@method:rank-savage-dickey-rb` (`savage_dickey_rb_bf`).

Instead of estimating the posterior density at zero $p(0 \mid \text{data})$ via a noisy non-parametric KDE (`logspline`), `jaspBayesCore` exploits the exact Gaussian full conditional Eq. `(4.2)` to compute the Gelfand & Smith (1990) **Rao–Blackwellized** estimator across all $M = C \cdot S$ post-burn-in draws $\lbrace (\mu_m, \sigma_m)\rbrace _{m=1}^M$ entirely in log-space:

```math
\ln \hat{p}(0 \mid \text{data})
= \mathrm{logsumexp}_{m=1}^M \!\left(-\frac{1}{2}\ln(2\pi) - \ln \sigma_m - \frac{\mu_m^2}{2\sigma_m^2}\right) - \ln M,
\qquad
\ln \widehat{\mathrm{BF}}_{10} = \ln\!\left(\frac{1}{\pi r}\right) - \ln \hat{p}(0 \mid \text{data}).
\tag{4.3}
```

For directional alternatives (`Greater` / `Less`), the posterior probability of the constrained half-space is similarly Rao–Blackwellized using exact Gaussian tail probabilities $\Phi(\pm\mu_m / \sigma_m)$ in log-space (`log_ndtr`):

```math
\ln \widehat{\mathrm{BF}}_{\pm 0}
= \ln \widehat{\mathrm{BF}}_{10}
  + \ln\!\left(\frac{1}{M}\sum_{m=1}^M \Phi\!\left(\frac{\pm \mu_m}{\sigma_m}\right)\right)
  + \ln 2.
\tag{4.4}
```

**Diagnostics & Credible Intervals:** Convergence is monitored via classic unsplit Gelman–Rubin $\hat{R}$ across chains. Posterior median and 95% equal-tailed CrI are computed from the constrained draws (falling back to Rao–Blackwellized truncated-normal tail sampling when fewer than 10 draws satisfy a strongly opposed directional constraint). Note that complete rank separation (e.g., all paired differences having the same sign) induces an unbounded heavy tail in $\delta$, which is accurately reflected by elevated $\hat{R}$.

---

## 5. Master Traceability Table

| Eq. | Mathematical Quantity | `@method:` Anchor | Rust Function | Verification Test | Max Observed Error vs. Oracle |
|---|---|---|---|---|---|
| `(0.1)`–`(0.2)` | Exact `log_dnct` | `@method:special-log-dnct` | `math::special::log_dnct` | `verify_01_ttests.py` (indirect), `audit_math_special_quad_and_qmc` | $\le 1.6 \times 10^{-14}$ |
| `(1.1)` | One-sample sufficient stats | `@method:jzs-ttest-one-sample` | `ttest::jzs::one_sample_ttest_bf` | `golden_jasp_one_sample_ttest` | $\le 2.2 \times 10^{-16}$ |
| `(1.1)` | Paired sufficient stats | `@method:jzs-ttest-paired` | `ttest::jzs::paired_ttest_bf` | `audit_ttest_informed_equivalence_and_wilcoxon` | $\le 2.2 \times 10^{-16}$ |
| `(1.1)` | Independent sufficient stats | `@method:jzs-ttest-independent` | `ttest::jzs::independent_ttest_bf` | `identity_two_group_anova_equals_ttest` | $\le 2.2 \times 10^{-16}$ |
| `(1.2)`–`(1.3)` | Default JZS $\ln\mathrm{BF}_{10}$, $\ln\mathrm{BF}_{\pm 0}$ | `@method:jzs-ttest-bf` | `ttest::jzs::ttest_bf_from_stat` | `verify_01_ttests.py` (6 cases) | $4.44 \times 10^{-16}$ (2s), $5.24 \times 10^{-13}$ (1s) |
| `(1.4)` | Posterior median & equal-tailed CrI | `@method:informed-ttest-posterior-summary` | `ttest::informed::informed_posterior_summary` | `verify_01_ttests.py` (3 quantiles) | $9.26 \times 10^{-9}$ |
| `(1.5)` | Posterior curve & Savage–Dickey | `@method:informed-ttest-posterior-curve` | `ttest::informed::informed_posterior_curve` | `verify_01_ttests.py`, `posterior_curve_savage_dickey_and_normalization` | $4.86 \times 10^{-13}$ |
| `(1.6)` | Prior-width robustness sweep | `@method:jzs-ttest-robustness` | `ttest::jzs::robustness_curve` | `audit_ttest_informed_equivalence_and_wilcoxon` | Deterministic Eq. `(1.2)`–`(1.3)` |
| `(1.6)` | Sequential one-sample prefix kernel | `@method:jzs-ttest-sequential-one-sample` | `ttest::jzs::sequential_one_sample_at` | `audit_ttest_informed_equivalence_and_wilcoxon` | $\le 10^{-14}$ |
| `(1.6)` | Sequential independent prefix kernel | `@method:jzs-ttest-sequential-independent` | `ttest::jzs::sequential_independent` | `verify_01_ttests.py` | $8.88 \times 10^{-15}$ |
| `(2.1)`–`(2.3)` | Informed Normal / Student $t$ / Cauchy | `@method:informed-ttest-bf` | `ttest::informed::informed_ttest_bf_from_stat` | `verify_01_ttests.py` (5 cases) | $1.64 \times 10^{-14}$ (Normal 2s), $4.23 \times 10^{-11}$ (1s) |
| `(3.1)`–`(3.3)` | Bayesian Equivalence T-Test | `@method:equivalence-ttest-bf` | `ttest::equivalence::equivalence_ttest_bf_from_stat` | `verify_01_ttests.py` (2 cases), `golden_equivalence_ttest` | $3.83 \times 10^{-12}$ |
| `(4.1)`–`(4.2)` | Bayesian Mann–Whitney Gibbs | `@method:rank-mann-whitney-bf` | `ttest::wilcoxon::mann_whitney_bf` | `verify_01_ttests.py`, `mann_whitney_bf_matches_exact_analytical_n3_w1` | $6.36 \times 10^{-3}$ (MC SE vs exact $1.1380$) |
| `(4.1)`–`(4.2)` | Bayesian Wilcoxon Signed-Rank Gibbs | `@method:rank-wilcoxon-signed-rank-bf` | `ttest::wilcoxon::wilcoxon_signed_rank_bf` | `verify_01_ttests.py`, `wilcoxon_signed_rank_retains_zero_differences_toward_h0` | $\hat{R} = 1.0019$, zero-retention verified |
| `(4.3)`–`(4.4)` | Rao–Blackwellized Savage–Dickey | `@method:rank-savage-dickey-rb` | `ttest::wilcoxon::savage_dickey_rb_bf` | `mann_whitney_bf_strong_effect_stable_under_rao_blackwell` | Exact log-space conditional mean |

---

## 6. Verified Numerical Checkpoints

Reproduced directly by running `python3 docs/methods/verify/verify_01_ttests.py` (35-digit `mpmath` using the independent closed-form parabolic cylinder identity $D_{-(\nu+1)}(z)$, DLMF 12.5.1, cross-checked against `BayesFactor 0.9.12-4.8`):

| Eq. | Benchmark Case | Quantity | `mpmath` (35 dps) | `jaspBayesCore` | Abs. Error | `BayesFactor 0.9.12-4.8` |
|---|---|---|---:|---:|---:|---:|
| `(1.2)` | JZS 1-sample ($t=2.5, n=20, r=\sqrt{2}/2$) | $\ln\mathrm{BF}_{10}$ | `0.994045963` | `0.994045963` | `2.22e-16` | `0.9940460` |
| `(1.2)` | JZS independent ($t=2.5, n_1=20, n_2=25, r=\sqrt{2}/2$) | $\ln\mathrm{BF}_{10}$ | `1.214459859` | `1.214459859` | `2.22e-16` | `1.2144599` |
| `(1.2)` | JZS bimodal ($t=5.0, n=30, r=0.01$) | $\ln\mathrm{BF}_{10}$ | `3.224318364` | `3.224318364` | `4.44e-16` | `3.2243184` |
| `(1.3)` | JZS 1-sample `greater` ($t=2.5, n=20$) | $\ln\mathrm{BF}_{+0}$ | `1.672589413` | `1.672589413` | `5.00e-13` | `1.6725894` |
| `(1.3)` | JZS 1-sample `less` ($t=2.5, n=20$) | $\ln\mathrm{BF}_{-0}$ | `-2.546578084` | `-2.546578084` | `1.91e-13` | `-2.5465781` |
| `(1.3)` | JZS extreme opposing tail ($t=12, n_1=40, n_2=37$, `less`) | $\ln\mathrm{BF}_{-0}$ | `-3.552459764` | `-3.552459764` | `5.24e-13` | **`+9.8463902`** *(cancellation bug)* |
| `(1.4)` | Posterior median ($t=2.5, n=20, r=\sqrt{2}/2$) | $\mathrm{Med}(\delta \mid t)$ | `0.494889668` | `0.494889678` | `9.26e-09` | — |
| `(1.4)` | Posterior 95% CrI lower | $q_{0.025}$ | `0.049445300` | `0.049445299` | `9.01e-10` | — |
| `(1.4)` | Posterior 95% CrI upper | $q_{0.975}$ | `0.962500111` | `0.962500119` | `7.55e-09` | — |
| `(1.5)` | Savage–Dickey check $\ln(\pi(0)/p(0\mid t))$ | $\ln\mathrm{BF}_{10}$ | `0.994045963` | `0.994045963` | `4.86e-13` | — |
| `(2.2)` | Informed $\mathcal{N}(0.5, 0.3^2)$ `two-sided` ($t=2.5, n=20$) | $\ln\mathrm{BF}_{10}$ | `2.286164906` | `2.286164906` | `1.64e-14` | — |
| `(2.2)` | Informed $\mathcal{N}(0.5, 0.3^2)$ `less` ($t=2.5, n=20$) | $\ln\mathrm{BF}_{-0}$ | `-0.893129600` | `-0.893129600` | `4.23e-11` | — |
| `(2.2)` | Oosterwijk $t_3(0.35, 0.102)$ `two-sided` ($t=2.5, n=20$) | $\ln\mathrm{BF}_{10}$ | `2.311832703` | `2.311832703` | `3.25e-13` | — |
| `(2.2)` | Oosterwijk $t_3(0.35, 0.102)$ `greater` ($t=2.5, n=20$) | $\ln\mathrm{BF}_{+0}$ | `2.332028890` | `2.332028890` | `2.79e-13` | — |
| `(2.2)` | Informed $\mathrm{Cauchy}(0.5, 0.707)$ `two-sided` ($t=2.5, n=20$) | $\ln\mathrm{BF}_{10}$ | `1.367436330` | `1.367436330` | `1.71e-14` | — |
| `(3.3)` | Equivalence $[-0.1, 0.1]$ ($t=0.4, n_1=40, n_2=40$) | $\ln\mathrm{BF}_{\in/\notin}$ | `1.698491517` | `1.698491517` | `3.12e-12` | — |
| `(3.3)` | Equivalence $[-0.2, 0.3]$ extreme ($t=12, n_1=40, n_2=37$) | $\ln\mathrm{BF}_{\in/\notin}$ | `-30.882553382` | `-30.882553382` | `3.83e-12` | — |
| `(4.3)` | Mann–Whitney exact analytical ($n_1=n_2=3, W=1$) | $\mathrm{BF}_{10}$ | `1.138000000` | `1.144362070` | `6.36e-03` | *(jaspTTests R $\approx 0.96$)* |
| `(1.6)` | Sequential independent prefix vs. direct `ttest_bf` | $\max \lvert \Delta \ln \mathrm{BF} \rvert$ | `0.000000000` | `0.000000000` | `8.88e-15` | — |

---

## 7. Known Differences vs. `BayesFactor 0.9.12-4.8` & `jaspTTests`

1. **Extreme opposing one-sided tails:** `BayesFactor 0.9.12-4.8` (`ttest.tstat(..., nullInterval=c(-Inf, 0))`) computes one-sided BFs via complement subtraction and loses all precision when $t$ strongly opposes the directional hypothesis (returning $\ln\mathrm{BF}_{-0} = +9.846$ instead of $-3.552$ at $t=12, n_1=40, n_2=37$). `jaspBayesCore` integrates Eq. `(1.3)` directly over the constrained half-line in log-space.
2. **Deterministic one-sided robustness curves:** `jaspTTests` falls back to 10,000-draw Monte Carlo integration for one-sided robustness sweeps; `jaspBayesCore` (`robustness_curve`) evaluates every point deterministically via quadrature.
3. **Mann–Whitney Gibbs bug fix & Rao–Blackwellization:** `jaspTTests` R's Mann–Whitney sampler contains a proposal-overwrite bug (`oldDeltaProp <- ±0.5 * oldDeltaProp`) biasing $\mathrm{BF}_{10}$ downward (giving $\approx 0.96$ on the exact analytical $n_1=n_2=3, W=1$ benchmark whose true value is $1.1380$), omits burn-in, and relies on `logspline` KDE for $p(0 \mid y)$. `jaspBayesCore` fixes the proposal bug, runs explicit burn-in $\max(S/4, 200)$, and computes the exact Rao–Blackwellized Savage–Dickey ratio (Eq. `(4.3)`–`(4.4)`).
4. **Wilcoxon signed-rank zero differences:** `jaspBayesCore` retains exact zero differences in latent rank augmentation using the symmetric conditional Eq. `(4.1)` rather than silently discarding zeros, pulling evidence appropriately toward $\mathcal{H}_0$ (`BF10 = 4.8705` with 4 zeros vs. `8.8657` without zeros on the mixed-sign benchmark).
5. **Informed Normal `error %`:** Closed-form Eq. `(2.3)` reports `rel_error = 1e-12` (`error % = 1e-10`), whereas `jaspTTests` leaves `error %` blank (`NA`).

---

## 8. References

- Dickey, J. M., & Lientz, B. P. (1970). The weighted likelihood ratio, sharp hypotheses about chances, the order of a Markov chain. *Annals of Mathematical Statistics*, 41(1), 214–226.
- Gelfand, A. E., & Smith, A. F. M. (1990). Sampling-based approaches to calculating marginal densities. *Journal of the American Statistical Association*, 85(410), 398–409.
- Gronau, Q. F., Ly, A., & Wagenmakers, E.-J. (2020). Informed Bayesian $t$ tests. *The American Statistician*, 74(2), 137–143.
- Linde, M., Tendeiro, J. N., Selker, R., Wagenmakers, E.-J., & van Ravenzwaaij, D. (2023). Decisions about equivalence: A comparison of TOST, HDI-ROPE, and the Bayes factor. *Psychological Methods*, 28(3), 740–755.
- Morey, R. D., & Rouder, J. N. (2011). Bayes factor approaches for testing interval null hypotheses. *Psychological Methods*, 16(4), 406–419.
- Robert, C. P. (1995). Simulation of truncated normal variables. *Statistics and Computing*, 5(2), 121–125.
- Rouder, J. N., Speckman, P. L., Sun, D., Morey, R. D., & Iverson, G. (2009). Bayesian $t$ tests for accepting and rejecting the null hypothesis. *Psychonomic Bulletin & Review*, 16(2), 225–237.
- van Doorn, J., Ly, A., Marsman, M., & Wagenmakers, E.-J. (2020). Bayesian rank-based hypothesis testing for the rank sum test, the signed rank test, and Spearman's $\rho$. *Journal of Applied Statistics*, 47(16), 2984–3006.
