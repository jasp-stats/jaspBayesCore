# Chapter 05 — Bayesian Frequency Tests, Log-Linear Models & A/B Testing

| Field | Value |
|---|---|
| **Engine Module** | `crates/jaspbayes-core/src/frequencies/{mod,binomial,multinomial,contingency,informed,loglinear,abtest}.rs` |
| **Reference R Packages** | `BayesFactor 0.9.12-4.8` (`contingencyTableBF`), `abtest` (`ab_test`), `multibridge` (`mult_bf_informed`, `binom_bf_informed`), `conting` (`bcct`, `sub_model`), `jaspFrequencies` |
| **Verification Script** | [`verify/verify_05_frequencies.py`](verify/verify_05_frequencies.py) (35-digit `mpmath` + batched `BayesFactor 0.9.12-4.8`) |
| **Anchor Validator** | [`check_method_tags.py`](check_method_tags.py) (`18/18` `@method:` anchors in `frequencies/`) |
| **Tier 2 Analysis Cards** | `jasp-frequencies/docs/methods/` *(planned)* |
| **Statistical Review** | *Drafted & machine-verified — awaiting expert sign-off (EJ / FB / DvR)* |

---

## 0. Shared Primitives & Log-Space Beta / Dirichlet Identities

All six frequency model families in `jaspBayesCore` operate directly in natural log-space to avoid overflow and underflow on large counts and extreme opposing tails.

### 0.1 Multivariate Beta Function & Log-Multinomial Coefficient — Eq. `(0.1)`

For any strictly positive concentration vector $\alpha = (\alpha_1, \dots, \alpha_K) \in \mathbb{R}_{>0}^K$ and non-negative integer count vector $x = (x_1, \dots, x_K)$ with total $N = \sum_{i=1}^K x_i$:

```math
\ln \mathcal{B}(\alpha)
= \sum_{i=1}^K \ln\Gamma(\alpha_i) - \ln\Gamma\!\left(\sum_{i=1}^K \alpha_i\right),
\qquad
\ln \binom{N}{x_1,\dots,x_K}
= \ln\Gamma(N + 1) - \sum_{i=1}^K \ln\Gamma(x_i + 1).
\tag{0.1}
```

For $K = 2$, $\ln B(a, b) = \ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(a + b)$.

### 0.2 Underflow-Free Regularized Incomplete Beta & Log-Space Inversion — Eq. `(0.2)`

For directional binomial hypotheses, one-sided $2 \times 2$ contingency tables, and deep-tail truncated Beta Gibbs conditionals, linear-space subtraction $1 - I_x(a, b)$ or underflow of $I_x(a, b) < 10^{-308}$ destroys accuracy whenever data strongly oppose a constraint. `jaspBayesCore` evaluates $\ln I_x(a, b)$ via the two-argument kernel `math::special::log_pbeta_pair(x, y, a, b)` (passing $y = 1 - x$ explicitly) using the exact reflection identity and Stirling-stabilized KL-divergence prefix:

```math
\ln I_x(a, b) =
\begin{cases}
\ln\mathrm{CF}_{\mathrm{lower}}(x, y; a, b) & x \le \dfrac{a + 1}{a + b + 2}, \\[8pt]
\mathrm{log1mexp}\!\bigl(-\ln I_y(b, a)\bigr) & x > \dfrac{a + 1}{a + b + 2},
\end{cases}
\qquad
\ln\!\bigl(1 - I_x(a, b)\bigr) = \ln I_{1-x}(b, a),
\tag{0.2}
```

where $\mathrm{log1mexp}(u) = \ln(1 - e^{-u})$ ($u > 0$) and $\mathrm{CF}_{\mathrm{lower}}$ uses Lentz's modified continued fraction (up to 2,500 terms, falling back to normal/Temme-centered adaptive Gauss–Kronrod quadrature on $[0, x]$ when huge $a, b$ sit near $x \approx a/(a+b)$). To invert $\ln I_x(a, b) = \ln p$ deep in the tails (`math::special::inv_log_beta_cdf`), `statrs::Beta::inverse_cdf` is used in the bulk ($e^{\ln p} \in [10^{-14}, 1 - 10^{-14}]$), while extreme tails are solved by 80-iteration bisection in logit space $u = \ln(x/(1-x)) \in [-700, 700]$ passing exact $(\sigma(u), \sigma(-u))$ pairs to `log_pbeta_pair`.

---

## 1. Exact Bayesian Binomial Test (`binomial.rs`)

**Code anchor:** `@method:freq-binomial-bf` (`crates/jaspbayes-core/src/frequencies/binomial.rs :: binomial_bf`).

### 1.1 Conjugate Beta-Binomial Model & Two-Sided Bayes Factor — Eq. `(1.1)`

Given $k \in \lbrace 0,\dots,n\rbrace$ successes in $n \ge 1$ Bernoulli trials, point null $\mathcal{H}_0: \theta = \theta_0 \in [0, 1]$, and conjugate Beta prior $\theta \mid \mathcal{H}_1 \sim \mathrm{Beta}(a, b)$ ($a, b > 0$, JASP default $a = b = 1$), the posterior under $\mathcal{H}_1$ is $\theta \mid k, \mathcal{H}_1 \sim \mathrm{Beta}(a^{\ast}, b^{\ast})$ with $a^{\ast} = a + k$ and $b^{\ast} = b + n - k$. Cancelling the shared binomial coefficient $\binom{n}{k}$ yields the exact two-sided log-Bayes factor:

```math
\ln \mathrm{BF}_{10}
= \bigl[\ln B(a^*, b^*) - \ln B(a, b)\bigr] - \ell_0(k, n; \theta_0),
\qquad
\ell_0(k, n; \theta_0) = k \ln \theta_0 + (n - k)\ln(1 - \theta_0),
\tag{1.1}
```

with exact boundary conventions $\ell_0(0, n; 0) = 0$, $\ell_0(k > 0, n; 0) = -\infty$, $\ell_0(n, n; 1) = 0$, and $\ell_0(k < n, n; 1) = -\infty$ (using `(-theta0).ln_1p()` for $\ln(1 - \theta_0)$).

### 1.2 Exact Log-Space One-Sided Bayes Factors — Eq. `(1.2)`

For directional alternatives $\mathcal{H}_-: \theta < \theta_0$ (requiring $\theta_0 > 0$) and $\mathcal{H}_+: \theta > \theta_0$ (requiring $\theta_0 < 1$), truncating the prior $\mathrm{Beta}(a, b)$ to the constrained interval yields the encompassing-prior ratio $\mathrm{BF}_{\pm 0} = \mathrm{BF}_{10} \cdot P(\theta \in \mathcal{H}_{\pm} \mid k) / P(\theta \in \mathcal{H}_{\pm})$. Both tail probabilities are evaluated strictly in log-space via Eq. `(0.2)` (`log_pbeta_pair`), avoiding $1 - I_{\theta_0}$ cancellation and linear underflow even at $n = 100{,}000$:

```math
\begin{aligned}
\ln \mathrm{BF}_{-0} &= \ln \mathrm{BF}_{10} + \ln I_{\theta_0}(a^*, b^*) - \ln I_{\theta_0}(a, b), \\
\ln \mathrm{BF}_{+0} &= \ln \mathrm{BF}_{10} + \ln I_{1-\theta_0}(b^*, a^*) - \ln I_{1-\theta_0}(b, a).
\end{aligned}
\tag{1.2}
```

### 1.3 Truncated Beta Posterior Mean & Exact Quantiles — Eq. `(1.3)`

Let $\mu_{\mathrm{unc}} = a^{\ast} / (a^{\ast} + b^{\ast})$ and $\alpha_{\mathrm{tail}} = (1 - c)/2$ for credible level $c \in (0, 1)$. For `TwoSided`, the posterior mean is $\mu_{\mathrm{unc}}$ and median / equal-tailed credible bounds come directly from `statrs::Beta::inverse_cdf`. For directional alternatives, using $\int_0^{\theta_0} \theta \cdot \mathrm{Beta}(\theta \mid a^{\ast}, b^{\ast}) d\theta = \mu_{\mathrm{unc}} I_{\theta_0}(a^{\ast} + 1, b^{\ast})$, the exact truncated posterior mean and quantile $q_p$ ($p \in \lbrace 0.5, \alpha_{\mathrm{tail}}, 1 - \alpha_{\mathrm{tail}}\rbrace$) are evaluated strictly in log-space:

```math
\begin{aligned}
\mathbb{E}[\theta \mid k, \mathcal{H}_-] &= \mu_{\mathrm{unc}} \exp\!\Bigl(\ln I_{\theta_0}(a^* + 1, b^*) - \ln I_{\theta_0}(a^*, b^*)\Bigr),
& q_p^{(-)} &= I^{-1}\!\Bigl(\exp\bigl(\ln p + \ln I_{\theta_0}(a^*, b^*)\bigr);\, a^*, b^*\Bigr), \\[4pt]
\mathbb{E}[\theta \mid k, \mathcal{H}_+] &= \mu_{\mathrm{unc}} \exp\!\Bigl(\ln I_{1-\theta_0}(b^*, a^* + 1) - \ln I_{1-\theta_0}(b^*, a^*)\Bigr),
& q_p^{(+)} &= 1 - I^{-1}\!\Bigl(\exp\bigl(\ln(1 - p) + \ln I_{1-\theta_0}(b^*, a^*)\bigr);\, b^*, a^*\Bigr),
\end{aligned}
\tag{1.3}
```

where $I^{-1}(\exp(\log p); a, b)$ is `inv_log_beta_cdf` and results are clamped to $[0, \theta_0]$ (`Less`) or $[\theta_0, 1]$ (`Greater`).

### 1.4 $O(N)$ Prefix Sequential Binomial Kernel — Eq. `(1.4)`

**Code anchor:** `@method:freq-binomial-sequential` (`crates/jaspbayes-core/src/frequencies/binomial.rs :: binomial_sequential`).

Given a Boolean sequence of Bernoulli outcomes $(b_1, \dots, b_N)$, cumulative success counts are precomputed in a single $O(N)$ pass, and all requested checkpoints $m \in \mathcal{M} \subseteq \lbrace 1, \dots, N\rbrace$ (default all $1,\dots,N$) are evaluated in parallel with Rayon via `binomial_bf`:

```math
K_m = \sum_{j=1}^m \mathbf{1}[b_j = \text{true}],
\qquad
\text{trajectory} = \Bigl\{\bigl(m,\, \ln \mathrm{BF}_{10}(K_m, m; \theta_0, a, b)\bigr) : m \in \mathcal{M}\Bigr\}.
\tag{1.4}
```

---

## 2. Exact Bayesian Multinomial Test (`multinomial.rs`)

**Code anchor:** `@method:freq-multinomial-bf` (`crates/jaspbayes-core/src/frequencies/multinomial.rs :: multinomial_bf`).

### 2.1 Conjugate Dirichlet-Multinomial Bayes Factor — Eq. `(2.1)`

Given category counts $x = (x_1, \dots, x_K)$ ($K \ge 2$, $N = \sum_{i=1}^K x_i \ge 1$), positive Dirichlet prior parameters $\alpha = (\alpha_1, \dots, \alpha_K)$, and non-negative null weights $\theta_0 = (\theta_{0,1}, \dots, \theta_{0,K})$ with positive sum, null probabilities are normalized automatically to $p_{0,i} = \theta_{0,i} / \sum_{j=1}^K \theta_{0,j}$. Testing $\mathcal{H}_0: \theta = p_0$ against $\mathcal{H}_1: \theta \sim \mathrm{Dirichlet}(\alpha)$ cancels $\binom{N}{x_1,\dots,x_K}$ and yields the exact log-Bayes factor:

```math
\ln \mathrm{BF}_{10}
= \bigl[\ln \mathcal{B}(\alpha + x) - \ln \mathcal{B}(\alpha)\bigr]
  - \sum_{i:\, x_i > 0} x_i \ln p_{0,i},
\tag{2.1}
```

with $\ln\mathrm{BF}_{10} = +\infty$ if any category has $x_i > 0$ and $p_{0,i} = 0$.

### 2.2 Exact Marginal Beta Posterior Summaries — Eq. `(2.2)`

Because $\theta \mid x, \mathcal{H}_1 \sim \mathrm{Dirichlet}(\alpha + x)$, every category proportion $\theta_i$ has an exact marginal Beta posterior with shape parameters $a_i^{\ast} = \alpha_i + x_i$ and $b_i^{\ast} = \sum_{j \neq i} (\alpha_j + x_j)$:

```math
\theta_i \mid x, \mathcal{H}_1 \sim \mathrm{Beta}(a_i^*, b_i^*),
\qquad
\mathbb{E}[\theta_i \mid x, \mathcal{H}_1] = \frac{a_i^*}{\sum_{j=1}^K (\alpha_j + x_j)},
\tag{2.2}
```

and equal-tailed credible bounds $[q_{\alpha_{\mathrm{tail}}}, q_{1-\alpha_{\mathrm{tail}}}]$ are computed directly via `statrs::Beta::inverse_cdf`.

---

## 3. Exact Bayesian Contingency Tables (`contingency.rs`)

**Code anchor:** `@method:freq-contingency-bf` (`crates/jaspbayes-core/src/frequencies/contingency.rs :: contingency_table_bf_ext`, wrapped for two-sided calls by `contingency_table_bf`).

Consider an $R \times C$ contingency table ($R, C \ge 2$) of counts $y_{rc} \ge 0$ with total $N = \sum_{r,c} y_{rc} \ge 1$, row totals $y_{r\cdot} = \sum_{c=1}^C y_{rc}$, column totals $y_{\cdot c} = \sum_{r=1}^R y_{rc}$, and Gunel & Dickey (1974) prior concentration parameter $a \ge 1$ (`prior_concentration`). Define:

- Unadjusted marginal prior vectors: $a_r = (Ca, \dots, Ca) \in \mathbb{R}^R$ and $a_c = (Ra, \dots, Ra) \in \mathbb{R}^C$.
- Adjusted marginal prior vectors: $a_{r,\mathrm{adj}} = \bigl(Ca - (C - 1)\bigr)\mathbf{1}_R$ and $a_{c,\mathrm{adj}} = \bigl(Ra - (R - 1)\bigr)\mathbf{1}_C$ (strictly positive whenever $a \ge 1$).
- Cell vector $y_{\mathrm{flat}} \in \mathbb{R}^{RC}$, prior vector $a_{\mathrm{flat}} = a\mathbf{1}_{RC}$, and posterior vector $y_{\mathrm{flat}} + a_{\mathrm{flat}}$.

All four sampling plans below reproduce Gunel & Dickey (1974) and `BayesFactor 0.9.12-4.8` (`contingencyTableBF`) to machine precision ($\le 3.7 \times 10^{-13}$).

### 3.1 Poisson Sampling Plan — Eq. `(3.1)`

Under independent Poisson cell counts $Y_{rc} \sim \mathrm{Poisson}(\lambda_{rc})$ with conjugate Gamma priors (rate $b = A / N$ where $A = RCa$, degrees of freedom $d = (R-1)(C-1)$), `ContingencySampling::Poisson` evaluates:

```math
\begin{aligned}
\ln \mathrm{BF}_{10}^{\mathrm{P}}
&= \ln\Gamma(A - d) - d\ln\!\left(1 + \frac{1}{b}\right) - \ln\Gamma(N + A - d) \\
&\quad - \ln\mathcal{B}(y_{r\cdot} + a_{r,\mathrm{adj}}) + \ln\mathcal{B}(a_{r,\mathrm{adj}})
       - \ln\mathcal{B}(y_{\cdot c} + a_{c,\mathrm{adj}}) + \ln\mathcal{B}(a_{c,\mathrm{adj}})
       - \sum_{r=1}^R \sum_{c=1}^C \bigl[\ln\Gamma(a) - \ln\Gamma(a + y_{rc})\bigr].
\end{aligned}
\tag{3.1}
```

### 3.2 Joint Multinomial Sampling Plan — Eq. `(3.2)`

Conditioning on fixed grand total $N$, `ContingencySampling::JointMultinomial` evaluates:

```math
\ln \mathrm{BF}_{10}^{\mathrm{JM}}
= \ln\mathcal{B}(y_{\mathrm{flat}} + a_{\mathrm{flat}})
  + \ln\mathcal{B}(a_{r,\mathrm{adj}})
  + \ln\mathcal{B}(a_{c,\mathrm{adj}})
  - \ln\mathcal{B}(a_{\mathrm{flat}})
  - \ln\mathcal{B}(y_{r\cdot} + a_{r,\mathrm{adj}})
  - \ln\mathcal{B}(y_{\cdot c} + a_{c,\mathrm{adj}}).
\tag{3.2}
```

### 3.3 Independent Multinomial Sampling Plans (Fixed Rows or Columns) — Eq. `(3.3)`

For `IndependentMultinomialRows` (each row $r$ is an independent multinomial with fixed sum $y_{r\cdot}$), `(r_eff, c_eff) = (R, C)`. For `IndependentMultinomialCols` (fixed column sums), the count matrix is first transposed so `(r_eff, c_eff) = (C, R)` and the fixed margin becomes rows. Then:

```math
\ln \mathrm{BF}_{10}^{\mathrm{IM}}
= \ln\mathcal{B}(a_{c,\mathrm{adj}})
  + \ln\mathcal{B}(a_r)
  + \ln\mathcal{B}(y_{\mathrm{flat}} + a_{\mathrm{flat}})
  - \ln\mathcal{B}(y_{\cdot c} + a_{c,\mathrm{adj}})
  - \ln\mathcal{B}(y_{r\cdot} + a_r)
  - \ln\mathcal{B}(a_{\mathrm{flat}}).
\tag{3.3}
```

### 3.4 Hypergeometric Sampling Plan ($2 \times 2$ Tables) — Eq. `(3.4)`

Restricted to $R = C = 2$ (both row and column margins fixed), let $m_0 = y_{\cdot 1}$, $m_1 = y_{\cdot 2}$, $m_2 = y_{1\cdot}$, $m_3 = y_{2\cdot}$, $u = \min(m_0, m_2)$, and $\ell = \max\bigl(0, u - \min(m_0, m_1, m_2, m_3)\bigr)$. Summing over all valid tables $y^{(i)} = (i, m_0 - i, m_2 - i, m_3 + i - m_0)$ in log-space (`ContingencySampling::Hypergeometric`):

```math
\ln \mathrm{BF}_{10}^{\mathrm{HG}}
= \ln\mathcal{B}(y_{\mathrm{flat}} + a\mathbf{1}_4)
  + \ln\binom{N}{m_0} + \ln\binom{N}{m_2}
  - \ln\mathcal{B}(a\mathbf{1}_4)
  - \mathrm{logsumexp}_{i=\ell}^{u}
    \left[\ln\binom{N}{y^{(i)}} + \ln\mathcal{B}(y^{(i)} + a\mathbf{1}_4) - \ln\mathcal{B}(a\mathbf{1}_4)\right].
\tag{3.4}
```

### 3.5 Deterministic Logit-Space One-Sided $2 \times 2$ Bayes Factor — Eq. `(3.5)`

**Code anchor:** `@method:freq-contingency-one-sided-or` (`crates/jaspbayes-core/src/frequencies/contingency.rs :: log_prob_or_dir`).

For $2 \times 2$ non-hypergeometric tables, all four plans (`Poisson`, `JointMultinomial`, `IndependentMultinomialRows`, `IndependentMultinomialCols`) share the same conjugate cell-rate posterior representation $G_{rc} \stackrel{\text{ind}}{\sim} \mathrm{Gamma}(y_{rc} + a, \text{rate})$ with positive scale invariant to the odds ratio $\mathrm{OR} = (G_{11} G_{22}) / (G_{12} G_{21})$. Defining the independent row proportions $U_1 = G_{11}/(G_{11}+G_{12}) \sim \mathrm{Beta}(a_1, b_1)$ and $U_2 = G_{21}/(G_{21}+G_{22}) \sim \mathrm{Beta}(a_2, b_2)$ with $a_1 = y_{11} + a$, $b_1 = y_{12} + a$, $a_2 = y_{21} + a$, $b_2 = y_{22} + a$, we have $\ln\mathrm{OR} > 0 \iff U_1 > U_2$.

Instead of estimating $P(\ln\mathrm{OR} \gtrless 0 \mid y)$ by counting Monte Carlo draws (which collapses to $0$ and returns $-\infty$ on opposing tails), `log_prob_or_dir` transforms $u = \sigma(z) = (1 + e^{-z})^{-1}$ ($z = \ln(u/(1-u)) \in \mathbb{R}$, Jacobian $du = u(1-u) dz$), yielding a strictly log-concave integrand:

```math
\ln P(\ln\mathrm{OR} \gtrless 0 \mid y)
= \ln \int_{-\infty}^{\infty}
  \exp\Bigl(-a_1\,\mathrm{softplus}(-z) - b_1\,\mathrm{softplus}(z) - \ln B(a_1, b_1) + \ln F_{\pm}(z)\Bigr)\, dz,
\tag{3.5}
```

where $\mathrm{softplus}(x) = \ln(1 + e^x)$ (saturated beyond $|x| > 35$) and $\ln F_{+}(z) = \ln I_{\sigma(z)}(a_2, b_2)$ (`Greater`) or $\ln F_{-}(z) = \ln I_{\sigma(-z)}(b_2, a_2)$ (`Less`) via `log_pbeta_pair` (with exact analytic limit asymptotes if $\sigma(\pm z)$ underflows to $0$). The unique mode $z_{\mathrm{mode}}$ is located via a 25-point scan across $[\min(z_1, z_2) - 4s, \max(z_1, z_2) + 4s]$ (with $z_i = \ln(a_i/b_i)$) followed by 45 golden-section iterations, and integrated via `quad_log_inf` (`eps_rel = 1e-11`, `max_subdivisions = 256`). Since the symmetric Gunel–Dickey prior places $P(\ln\mathrm{OR} \gtrless 0) = 1/2$, the exact directional log-Bayes factor is $\ln \mathrm{BF}_{\pm 0} = \ln \mathrm{BF}_{10} + \ln P(\ln\mathrm{OR} \gtrless 0 \mid y) + \ln 2$ — accurate to $\sim 12$ digits even when $P = 10^{-5000}$ and even when `posterior_samples == 0`.

### 3.6 Posterior Log-Odds Ratio Draws & Truncated-Normal Mills Fallback — Eq. `(3.6)`

**Code anchor:** `@method:freq-contingency-lor-summary` (`crates/jaspbayes-core/src/frequencies/contingency.rs :: summarize_lor_draws`).

When `posterior_samples > 0`, independent conjugate draws $G_{rc} \sim \mathrm{Gamma}(y_{rc} + a, \mathrm{rate})$ are generated using `ChaCha8Rng` with exact Gunel–Dickey posterior rate $\mathrm{rate} = 1 + RCa/N$ for `Poisson` (`gamma_scale = 1 / (1 + sum_a / n)`) and $\mathrm{rate} = 1$ for multinomial/hypergeometric plans. For $2 \times 2$ tables, the log-odds ratio is computed directly from raw positive Gamma draws:

```math
\omega^{(s)} = \ln G_{11}^{(s)} + \ln G_{22}^{(s)} - \ln G_{12}^{(s)} - \ln G_{21}^{(s)},
```

which remains strictly finite even when an observed row or column margin is zero (where normalizing cell probabilities by $y_{r\cdot}/N = 0$ would produce `0/0`).

For directional alternatives (`Greater`: $\omega \ge 0$; `Less`: $\omega \le 0$), `summarize_lor_draws` summarizes the filtered draws directly whenever at least $20$ draws satisfy the sign constraint. When fewer than $20$ draws survive (strong opposing data), it fits the unconstrained sample mean $\hat{\mu}$ and SD $\hat{\sigma}$ and computes the exact truncated-normal moments and quantiles in log-space using `log_norm_sf` / `log_norm_cdf` / `log_norm_ppf` together with the inverse Mills ratio $\lambda(\alpha) = \phi(\alpha)/(1 - \Phi(\alpha))$ (with $\alpha = -\hat{\mu}/\hat{\sigma}$ for `Greater`, $\alpha = +\hat{\mu}/\hat{\sigma}$ for `Less`):

```math
\begin{aligned}
\mu_{\mathrm{trunc}} &= \hat{\mu} \pm \hat{\sigma}\,\lambda(\alpha),
\qquad
\sigma_{\mathrm{trunc}} = \hat{\sigma}\sqrt{v(\alpha)},
\qquad
v(\alpha) = 1 + \alpha\lambda(\alpha) - \lambda(\alpha)^2, \\[4pt]
\lambda(\alpha) &\approx \alpha + \frac{1}{\alpha} - \frac{2}{\alpha^3} + \frac{10}{\alpha^5} - \frac{74}{\alpha^7},
\qquad
v(\alpha) \approx \frac{1}{\alpha^2}\!\left(1 - \frac{4}{\alpha^2} + \frac{28}{\alpha^4}\right)
\qquad (\alpha \ge 30).
\end{aligned}
\tag{3.6}
```

### 3.7 Posterior Cramér's $V$ & Yates Continuity Correction — Eq. `(3.7)`

From each Gamma draw $G^{(s)}$, cell probabilities $p_{rc}^{(s)}$ are constructed conditionally on the sampling plan (row-normalized and weighted by $y_{r\cdot}/N$ for `IndependentMultinomialRows`, column-normalized and weighted by $y_{\cdot c}/N$ for `IndependentMultinomialCols`, or globally normalized by $S^{(s)} = \sum_{r,c} G_{rc}^{(s)}$ otherwise), with effective total count $N_{\mathrm{eff}}^{(s)} = S^{(s)}$ under `Poisson` (matching the posterior total rate under rate $1 + RCa/N$) and $N_{\mathrm{eff}}^{(s)} = N$ otherwise. Posterior draws of Cramér's $V$ match R `stats::chisq.test(correct = TRUE)` on $2 \times 2$ tables:

```math
V^{(s)} = \sqrt{\frac{\phi^{2,(s)}}{\min(R, C) - 1}},
\qquad
\phi^{2,(s)} =
\begin{cases}
\dfrac{\max\!\bigl(|p_{11}^{(s)} p_{22}^{(s)} - p_{12}^{(s)} p_{21}^{(s)}| - \frac{1}{2 N_{\mathrm{eff}}^{(s)}},\, 0\bigr)^2}{p_{1\cdot}^{(s)} p_{2\cdot}^{(s)} p_{\cdot 1}^{(s)} p_{\cdot 2}^{(s)}} & R = C = 2, \\[12pt]
\displaystyle\sum_{r=1}^R \sum_{c=1}^C \frac{\bigl(p_{rc}^{(s)} - p_{r\cdot}^{(s)} p_{\cdot c}^{(s)}\bigr)^2}{p_{r\cdot}^{(s)} p_{\cdot c}^{(s)}} & \text{otherwise.}
\end{cases}
\tag{3.7}
```

---

## 4. Informed Bayesian Multinomial & Multi-Binomial Tests (`informed.rs`)

**Code anchors:** `@method:freq-informed-multinomial-bf` (`informed_multinomial_bf`), `@method:freq-informed-binomial-bf` (`informed_binomial_bf`), `@method:freq-informed-multinomial-gibbs` (`sample_multinomial_gibbs`), `@method:freq-informed-dirichlet-transform` (`tdir_backtrans_and_logpost`), `@method:freq-informed-binomial-transform` (`tbinom_backtrans_and_logpost`), `@method:freq-informed-bridge` (`meng_wong_bridge`).

Following Sarafoglou, Haaf, Ly, Gronau, Wagenmakers, & Marsman (2023) (`multibridge`), `informed.rs` evaluates arbitrary combinations of equality (`=`, `==`), strict order (`<`, `>`), free-within-stage (`,`), and independent conjunction (`&`) constraints over factor levels (`group_names`).

### 4.1 Constraint Grammar, Null & Encompassing Marginal Likelihoods — Eq. `(4.1)`

**Parser rules (`parse_constraint_syntax`):**
- Group names are tokenized by longest-match-first byte length, preventing prefix collisions.
- Clauses separated by `&` must involve disjoint parameter sets (matching `multibridge`).
- A single inequality clause cannot mix `<` and `>`; clauses with `>` are reversed internally into ascending topological stages $0, \dots, S-1$ so `lower[g]` always holds strictly smaller stages and `upper[g]` strictly larger stages.
- Within each stage, `,` separates unconstrained peer groups (`has_free_params = true`) and `=` groups parameters into equality clusters $E_g$ of size $w_g = |E_g| \ge 1$.

Exact reference log marginal likelihoods under the encompassing hypothesis $\mathcal{H}_e$ and equal-proportion null $\mathcal{H}_0$:

```math
\begin{aligned}
\text{Multinomial:} \quad
\ln m(\mathcal{H}_e) &= \ln\binom{N}{x_1,\dots,x_K} + \ln\mathcal{B}(\alpha + x) - \ln\mathcal{B}(\alpha),
& \ln m(\mathcal{H}_0) &= \ln\binom{N}{x_1,\dots,x_K} - N \ln K, \\[6pt]
\text{Multi-Binomial:} \quad
\ln m(\mathcal{H}_e) &= C_{\mathrm{bin}} + \sum_{i=1}^K \bigl[\ln B(x_i + \alpha_i,\, n_i - x_i + \beta_i) - \ln B(\alpha_i, \beta_i)\bigr],
& \ln m(\mathcal{H}_0) &= C_{\mathrm{bin}} + \ln B(X + a_0,\, N - X + b_0) - \ln B(a_0, b_0),
\end{aligned}
\tag{4.1}
```

where $C_{\mathrm{bin}} = \sum_{i=1}^K \ln\binom{n_i}{x_i}$, $X = \sum x_i$, $N = \sum n_i$, and the collapsed multi-binomial null Beta prior parameters are $a_0 = \sum_{i=1}^K \alpha_i - K + 1 > 0$ and $b_0 = \sum_{i=1}^K \beta_i - K + 1 > 0$.

### 4.2 Exact Equality-Cluster Collapse — Eq. `(4.2)`

Each equality cluster $E$ of size $k_E = |E| \ge 2$ contributes an exact closed-form encompassing-vs-equality log-Bayes factor $\ln\mathrm{BF}_{e,\mathrm{eq}}(E)$ (with zero Monte Carlo error) and collapses its members into a single reduced group with collapsed prior parameters:

```math
\begin{aligned}
\text{Multinomial:} \quad
\ln \mathrm{BF}_{e,\mathrm{eq}}(E) &= \ln\mathcal{B}(\alpha_E + x_E) - \ln\mathcal{B}(\alpha_E) + \left(\sum_{i \in E} x_i\right)\ln k_E,
& a_{\mathrm{coll}}(E) &= \sum_{i \in E} \alpha_i - (k_E - 1) > 0, \\[6pt]
\text{Multi-Binomial:} \quad
\ln \mathrm{BF}_{e,\mathrm{eq}}(E) &= \sum_{i \in E}\bigl[\ln B(x_i + \alpha_i, n_i - x_i + \beta_i) - \ln B(\alpha_i, \beta_i)\bigr] \\
&\quad - \bigl[\ln B(X_E + a_{\mathrm{coll}},\, N_E - X_E + b_{\mathrm{coll}}) - \ln B(a_{\mathrm{coll}}, b_{\mathrm{coll}})\bigr],
& a_{\mathrm{coll}}(E) &= \sum_{i \in E} \alpha_i - (k_E - 1) > 0,
\end{aligned}
\tag{4.2}
```

with $b_{\mathrm{coll}}(E) = \sum_{i \in E} \beta_i - (k_E - 1) > 0$ for multi-binomial clusters. Any specification yielding $a_{\mathrm{coll}} \le 0$ or $b_{\mathrm{coll}} \le 0$ (an improper prior slice) is rejected with `BfError::InvalidInput`. For pure-equality multinomial clusters (without overriding inequality clauses), exact collapsed marginal Beta posteriors use $a_{\mathrm{eq}} = \sum_{i \in E}(\alpha_i + x_i) - (k_E - 1)$ and $b_{\mathrm{eq}} = \bigl(\sum_{j=1}^K (\alpha_j + x_j) - \sum_E (k_E - 1)\bigr) - a_{\mathrm{eq}}$, divided by $k_E$ (or exact point mass $1/k_E$ if $E$ spans all $K$ categories).

### 4.3 Restricted Factorization & Uniform Shortcut — Eq. `(4.3)`

Combining all equality clusters $\mathcal{E}$ and disjoint inequality clauses $\mathcal{C}$ on the collapsed parameters gives:

```math
\ln \mathrm{BF}_{e, r} = \sum_{E \in \mathcal{E}} \ln \mathrm{BF}_{e, \mathrm{eq}}(E) + \sum_{c \in \mathcal{C}} \bigl(\ln m_{\mathrm{prior}}^{(c)} - \ln m_{\mathrm{post}}^{(c)}\bigr),
\qquad
\ln m(\mathcal{H}_r) = \ln m(\mathcal{H}_e) - \ln \mathrm{BF}_{e, r},
\tag{4.3}
```

so $\ln \mathrm{BF}_{r, e} = -\ln \mathrm{BF}_{e, r}$ and $\ln \mathrm{BF}_{r, 0} = \ln m(\mathcal{H}_r) - \ln m(\mathcal{H}_0)$. For an inequality clause with $G$ collapsed groups, whenever all collapsed prior parameters equal $1$ and there are no free comma-separated peers (and additionally no collapsed clusters $w_g > 1$ in the multinomial case), the exact prior constraint probability short-circuits analytically to $\ln m_{\mathrm{prior}}^{(c)} = -\ln\Gamma(G + 1) = -\ln(G!)$ with zero bridge variance (`re2_prior = 0`).

### 4.4 Truncated Gamma & Beta Gibbs Sampling — Eq. `(4.4)`

**Code anchor:** `@method:freq-informed-multinomial-gibbs` (`sample_multinomial_gibbs`, paired with `sample_binomial_gibbs`).

For a multinomial inequality clause with collapsed parameters $a = (a_0, \dots, a_{G-1})$ (either prior $a_{\mathrm{prior}}$ or posterior $a_{\mathrm{post}}$) and cluster weights $w_g = |E_g|$, the ordered Dirichlet distribution on the reduced simplex $\tilde{\theta}_g = w_g \theta_g^{\mathrm{per}}$ is represented via independent latent variables $Z_g \sim \mathrm{Gamma}(a_g, 1)$ constrained by $Z_j / w_j < Z_g / w_g < Z_h / w_h$ and normalized to $\tilde{\theta}_g = Z_g / \sum_{h=0}^{G-1} Z_h$:

```math
\begin{aligned}
\text{Multinomial:} \quad
Z_g \mid Z_{-g} &\sim \mathrm{Gamma}(a_g, 1)\,\mathbf{1}\!\left[\max_{j \in L(g)} \frac{w_g}{w_j} Z_j \le Z_g \le \min_{h \in U(g)} \frac{w_g}{w_h} Z_h\right], \\[4pt]
\text{Multi-Binomial:} \quad
\theta_g \mid \theta_{-g} &\sim \mathrm{Beta}(a_g, b_g)\,\mathbf{1}\!\left[\max_{j \in L(g)} \theta_j \le \theta_g \le \min_{h \in U(g)} \theta_h\right].
\end{aligned}
\tag{4.4}
```

Each scalar conditional draw uses a three-tier numerical cascade:
1. **Direct inverse-CDF** (`statrs::Gamma` / `statrs::Beta`) when interval mass exceeds $10^{-8}$.
2. **Exact log-space inverse-CDF** (for Beta) via `log_pbeta_pair` + `log_add_exp` + `inv_log_beta_cdf` (reflected via $y = 1 - \theta$ when $\mathrm{lo} > 0.5$), working cleanly in deep tails where linear CDFs underflow.
3. **Neal (2003) slice sampler** (stepping-out + shrinkage for Gamma on $(l, u)$, shrinkage slice for Beta on $[l, u]$, up to 80 contractions), preserving stationarity by returning the current state on numerical stall.

Sample budgets enforce `n_samp = max(mcmc_samples, 500)`, `n_burn = max(mcmc_burnin, 50)`, and `maxit = max(bridge_samples, 100)`.

### 4.5 Multinomial Stick-Breaking Probit Transform — Eq. `(4.5)`

**Code anchor:** `@method:freq-informed-dirichlet-transform` (`tdir_backtrans_and_logpost`, paired with `tdir_trans` and `tdir_bounds_at`).

To map constrained reduced-simplex draws $\tilde{\theta} \in \Delta_{\mathcal{H}_r} \subset \mathbb{R}^G$ bijectively onto unconstrained $\xi \in \mathbb{R}^{G-1}$ for Gaussian bridge sampling, sequential stick-breaking bounds $(\ell_k, \mathrm{up}_k)$ are computed for $k = 0, \dots, G-2$:
- $\ell_{\mathrm{raw}} = \max_{j \in L(k)} (\tilde{\theta}_j / w_j)$ (or $0$ if $L(k) = \emptyset$), $\ell_k = w_k \ell_{\mathrm{raw}}$.
- Remaining stick $R_k = 1$ for $k = 0$, else $R_k = 1 - \sum_{j < k} \tilde{\theta}_j - W_{\mathrm{free}}(k) \ell_{\mathrm{raw}}$, where $W_{\mathrm{free}}(k) = \sum_{j > k, \mathrm{stage}(j) = \mathrm{stage}(k)} w_j$.
- $u_{\mathrm{raw}} = R_k / \bigl(w_k + \sum_{j \in U(k)} w_j\bigr)$, adjusted downward by $\bigl(\max_{j < k, j \notin L(k) \cup U(k)} (\tilde{\theta}_j/w_j) - u_{\mathrm{raw}}\bigr) \bigl(\sum_{j \in U(k)} w_j\bigr) / w_k$ if any earlier free peer exceeds $u_{\mathrm{raw}}$, and $\mathrm{up}_k = w_k u_{\mathrm{raw}}$.

The inverse map $\xi \mapsto \tilde{\theta}$ and exact transformed log-density evaluated by the bridge sampler are:

```math
\tilde{\theta}_k = \ell_k + (\mathrm{up}_k - \ell_k)\Phi(\xi_k) \;\; (k = 0,\dots,G-2),
\qquad
\tilde{\theta}_{G-1} = 1 - \sum_{k=0}^{G-2} \tilde{\theta}_k,
```

```math
\ln \tilde{p}_{\mathrm{Dir}}(\xi)
= \sum_{k=0}^{G-2} \Bigl[\ln\phi(\xi_k) + \ln(\mathrm{up}_k - \ell_k)\Bigr]
  + \sum_{g=0}^{G-1} (a_g - 1)\ln\tilde{\theta}_g - \ln\mathcal{B}(a).
\tag{4.5}
```

### 4.6 Multi-Binomial Sequential Probit Transform — Eq. `(4.6)`

**Code anchor:** `@method:freq-informed-binomial-transform` (`tbinom_backtrans_and_logpost`, paired with `tbinom_trans`).

For $G$ independent Beta parameters ordered in ascending topological stages, $\ell_k = \max_{j \in L(k)} \theta_j$ (or $0$ if $L(k) = \emptyset$) and $\mathrm{up}_k = 1$, giving the exact bijection $\xi \in \mathbb{R}^G \mapsto \theta \in (0, 1)^G$:

```math
\theta_k = \ell_k + (1 - \ell_k)\Phi(\xi_k),
\qquad
\ln \tilde{p}_{\mathrm{Beta}}(\xi)
= \sum_{k=0}^{G-1} \Bigl[\ln\phi(\xi_k) + \ln(1 - \ell_k) + (a_k - 1)\ln\theta_k + (b_k - 1)\ln(1 - \theta_k) - \ln B(a_k, b_k)\Bigr].
\tag{4.6}
```

### 4.7 Meng–Wong Iterative Bridge Sampler, Relative MSE & Partial-Clause Rescaling — Eq. `(4.7)`

**Code anchor:** `@method:freq-informed-bridge` (`crates/jaspbayes-core/src/frequencies/informed.rs :: meng_wong_bridge`).

Transformed Gibbs draws $\xi$ are split in half (`xi_fit`, `xi_iter`): a multivariate normal proposal $g(\xi) = \mathcal{N}(\hat{\mu}, \hat{\Sigma})$ is fitted to `xi_fit` (with adaptive diagonal jitter $10^{-10}, 10^{-9}, \dots$ for Cholesky stability), and $n_2 = n_1 = |\mathrm{xi}_{\mathrm{iter}}|$ proposal draws $\tilde{\xi}_j \sim g$ are generated. Letting $\ell_{1,i} = q_{11,i} - q_{12,i}$ on target draws and $\ell_{2,j} = q_{21,j} - q_{22,j}$ on proposal draws, $s_1 = n_1/(n_1+n_2)$, $s_2 = n_2/(n_1+n_2)$, and median shift $\ell^{\ast} = \mathrm{median}(\ell_1)$, the Meng & Wong (1996) optimal bridge fixed point is iterated strictly in log-space until $|\ln r^{(t+1)} - \ln r^{(t)}| \le 10^{-10}$:

```math
\ln r^{(t+1)}
= \ln\frac{n_1}{n_2}
  + \mathrm{logsumexp}_{j=1}^{n_2}\!\Bigl(-\mathrm{logaddexp}\bigl(\ln s_1,\, \ln s_2 + \ln r^{(t)} - (\ell_{2,j} - \ell^*)\bigr)\Bigr)
  - \mathrm{logsumexp}_{i=1}^{n_1}\!\Bigl(-\mathrm{logaddexp}\bigl(\ln s_1 + (\ell_{1,i} - \ell^*),\, \ln s_2 + \ln r^{(t)}\bigr)\Bigr),
\tag{4.7}
```

returning $\widehat{\ln m} = \ln r + \ell^{\ast}$. Relative mean squared error (`re2`) follows Frühwirth-Schnatter (2004) in log-space with initial-positive-sequence effective sample size $\mathrm{ESS}_1$ on $g_{1,i} = \exp\bigl(-\mathrm{logaddexp}(\ln s_1 + \ell_{1,i} - \widehat{\ln m}, \ln s_2)\bigr)$ and independent $g_{2,j} = \exp\bigl(-\mathrm{logaddexp}(\ln s_1, \ln s_2 - (\ell_{2,j} - \widehat{\ln m}))\bigr)$:

```math
\mathrm{re}^2 = \frac{s_{g_1}^2}{\mathrm{ESS}_1\,\bar{g}_1^2} + \frac{s_{g_2}^2}{n_2\,\bar{g}_2^2},
\qquad
\text{pct\_error} = 100\sqrt{\sum_c \bigl(\mathrm{re}_{\mathrm{prior}}^{2,(c)} + \mathrm{re}_{\mathrm{post}}^{2,(c)}\bigr)}.
```

**Partial-clause multinomial rescaling:** When an inequality clause involves only a strict subset of categories ($|c| < K$), the Gibbs sampler operates on the conditional sub-simplex summing to $1$. To recover true global simplex marginals summing to $\le 1$, each draw $\tilde{\theta}_g^{(s)}$ is multiplied by an independent total-mass draw $S_{\mathrm{clause}}^{(s)} \sim \mathrm{Beta}(A_{\mathrm{in}}, A_{\mathrm{out}})$ where $A_{\mathrm{in}} = \sum_{g \in c} a_{\mathrm{post},g}$ and $A_{\mathrm{out}} = \sum_{j=1}^K (\alpha_j + x_j) - \sum_E (k_E - 1) - A_{\mathrm{in}}$, before dividing by cluster weight $w_g$.

---

## 5. Bayesian Log-Linear Poisson Regression (`loglinear.rs`)

**Code anchors:** `@method:freq-loglinear-bf` (`loglinear_bf`), `@method:freq-loglinear-map` (`find_beta_mode`), `@method:freq-loglinear-hierarchy` (`hierarchical_moves`), `@method:freq-loglinear-iwls-mh` (`iwls_mh_step`).

Implements the hierarchical reversible-jump MCMC framework of Overstall & King (2014) (`conting::bcct`) with Sabanés Bové & Held (2011) hyper $g$ (`SBH`) and Unit Information (`UIP`) priors.

### 5.1 Sum-to-Zero Design, UIP vs SBH Prior & Propriety Guard — Eq. `(5.1)`

For $n$ cell counts $y_1, \dots, y_n \ge 0$ cross-classified by categorical factors with $L_f \ge 2$ levels, each factor $f$ is coded using sum-to-zero contrasts (`contr.sum`): contrast column $c \in \lbrace 0, \dots, L_f - 2\rbrace$ takes $+1$ at level $c$, $-1$ at level $L_f - 1$, and $0$ otherwise. Interaction terms form column-wise products over the Cartesian product of their component contrasts, prepended by an intercept column $\mathbf{1}_n$ (column 0). Under model $m$ with active design matrix $X_m \in \mathbb{R}^{n \times p_m}$ ($d_m = p_m - 1$ non-intercept coefficients $\beta_{-0}$):

```math
y_i \stackrel{\text{ind}}{\sim} \mathrm{Poisson}(\mu_i),
\quad
\ln \mu_i = \eta_i = (X_m \beta)_i,
\quad
p(\beta_0) \propto 1,
\quad
\beta_{-0} \mid \sigma, m \sim \mathcal{N}\!\bigl(\mathbf{0},\, \sigma\, I_{P,m}^{-1}\bigr),
\quad
I_P = \frac{1}{n} X^\top X \text{ (row/col 0 zeroed).}
\tag{5.1}
```

- **UIP (`LogLinearPrior::Uip`):** fixes $\sigma \equiv 1$.
- **SBH (`LogLinearPrior::Sbh`):** places prior $p(\sigma) \propto \sigma^{-a/2 - 1} \exp(-b/(2\sigma))$ (`prior_shape` $= a$, `prior_scale` $= b \ge 0$; JASP / `conting::bcct` default $a = -1, b = 0$). Integrating $\sigma > 0$ analytically yields the marginal log-prior $-\frac{a + d_m}{2}\ln\bigl(b + \beta_{-0}^\top I_{P,m}\beta_{-0}\bigr)$ up to constants.
- **Impropriety guard:** When `prior == Sbh` and $b = 0$, the minimal hierarchical model retains all main effects with dimension $d_{\min} = \sum_{t: |t| = 1} \mathrm{ncol}(t)$; posterior propriety of the conjugate Inverse-Gamma full conditional Eq. `(5.5)` strictly requires $d_{\min} + a > 0$ (e.g., a single 2-level factor with $d_{\min} = 1, a = -1, b = 0$ is rejected cleanly).

### 5.2 Full-Model Damped Newton–Raphson MAP — Eq. `(5.2)`

**Code anchor:** `@method:freq-loglinear-map` (`crates/jaspbayes-core/src/frequencies/loglinear.rs :: find_beta_mode`).

Before starting RJMCMC, `find_beta_mode` finds the full-model posterior mode $\hat{\beta}$ (initializing from ridge-regularized OLS on $\ln\max(y_i, 1/6)$) by minimizing the negative log-posterior $J(\beta) = -\sum_{i=1}^n (y_i \eta_i - e^{\eta_i} - \ln\Gamma(y_i + 1)) - \ln p(\beta_{-0})$ using up to 80 damped Newton–Raphson iterations with backtracking line search and adaptive Cholesky ridge regularization ($10^{-8}, 10^{-7}, \dots, 10^4$). Letting $\mu = e^{X\beta}$, $W = \mathrm{diag}(\max(\mu_i, 10^{-12}))$, $s = I_{P,\mathrm{sub}}\beta_{-0}$, $Q = \beta_{-0}^\top s$, and $c = \max(a + p_{\mathrm{non}}, 10^{-6})$:

```math
\nabla J(\beta) = -X^\top(y - \mu) + \begin{pmatrix} 0 \\ g_{\mathrm{pri}} \end{pmatrix},
\qquad
\nabla^2 J(\beta) = X^\top W X + \begin{pmatrix} 0 & 0 \\ 0 & H_{\mathrm{pri}} \end{pmatrix},
\tag{5.2}
```

where $(g_{\mathrm{pri}}, H_{\mathrm{pri}}) = (s, I_{P,\mathrm{sub}})$ under UIP and $(g_{\mathrm{pri}}, H_{\mathrm{pri}}) = \bigl(\frac{c}{b + Q} s, \frac{c}{b + Q} I_{P,\mathrm{sub}} - \frac{2c}{(b + Q)^2} s s^\top\bigr)$ under SBH (with $b + Q$ floored at $10^{-10}$ inside the step). The resulting mode yields fixed Laplace weights $\hat{w}_i = \max(\exp(\mathrm{clamp}(\hat{\eta}_i, -25, 25)), 10^{-10})$ and $\hat{\eta} = X\hat{\beta}$ used in reversible-jump proposals.

### 5.3 Hierarchical Marginality Move Lattice — Eq. `(5.3)`

**Code anchor:** `@method:freq-loglinear-hierarchy` (`crates/jaspbayes-core/src/frequencies/loglinear.rs :: hierarchical_moves`).

Matching `conting::add_term` and `conting::drop_term`, main effects ($|t| = 1$) are always retained in every model. For higher-order interactions ($|t| \ge 2$):
- $t \in \mathcal{D}(m)$ (**droppable**) iff $t$ is active in $m$ and no active term $t' \supsetneq t$ contains it.
- $t \in \mathcal{A}(m)$ (**addable**) iff $t$ is inactive in $m$ and every immediate $(|t| - 1)$ subset $t \setminus \lbrace f\rbrace$ is active in $m$.

At each MCMC iteration, a within-model move is chosen with probability $p_{\mathrm{null}}$ (`null_move_prob`, or $1$ if $|\mathcal{D}(m)| + |\mathcal{A}(m)| = 0$); otherwise a candidate model $m'$ is selected uniformly among all $K(m) = |\mathcal{D}(m)| + |\mathcal{A}(m)|$ valid neighbors:

```math
\rho(m \to m') = \frac{1 - p_{\mathrm{null}}}{|\mathcal{D}(m)| + |\mathcal{A}(m)|}.
\tag{5.3}
```

### 5.4 Within-Model IWLS Metropolis–Hastings Kernel — Eq. `(5.4)`

**Code anchor:** `@method:freq-loglinear-iwls-mh` (`crates/jaspbayes-core/src/frequencies/loglinear.rs :: iwls_mh_step`).

On a within-model step at current state $(\beta, m, \sigma)$, a local Gaussian IWLS proposal $q(\beta' \mid \beta) = \mathcal{N}\bigl(m(\beta), C(\beta)^{-1}\bigr)$ is constructed from clamped working weights $w_i = \max(e^{\eta_{c,i}}, 10^{-10})$ and working responses $z_i = \eta_{c,i} + (y_i - e^{\eta_{c,i}})/w_i$ where $\eta_{c,i} = \mathrm{clamp}((X_m\beta)_i, -25, 25)$:

```math
C(\beta) = X_m^\top W(\beta) X_m + \sigma^{-1} I_{P,m},
\qquad
m(\beta) = C(\beta)^{-1} X_m^\top W(\beta) z(\beta),
```

```math
\ln \alpha_{\mathrm{MH}}(\beta \to \beta')
= \bigl[\ell(y; X_m\beta') - \tfrac{1}{2\sigma}\beta'^\top_{-0} I_{P,m}\beta'_{-0} + \ln q(\beta \mid \beta')\bigr]
  - \bigl[\ell(y; X_m\beta) - \tfrac{1}{2\sigma}\beta^\top_{-0} I_{P,m}\beta_{-0} + \ln q(\beta' \mid \beta)\bigr],
\tag{5.4}
```

where $\ell(y; \eta) = \sum_{i=1}^n (y_i \eta_i - e^{\eta_i})$ is the **exact unclamped** Poisson log-likelihood (rejecting only overflow $\eta_i > 700$), preserving exact Metropolis–Hastings detailed balance.

### 5.5 Forster–Gill–Overstall SWIP Reversible-Jump & SBH Gibbs Step — Eq. `(5.5)`

**Code anchor:** `@method:freq-loglinear-bf` (`loglinear_bf`).

Between a smaller model with design $X_{\mathrm{small}}$ and a larger model adding term columns $S$ (width $d_S$), the Forster, Gill, & Overstall (2012) Schur-Weighted Information Projection (`SWIP`) builds an orthogonalized auxiliary Gaussian distribution $\mathcal{N}(\mu_1, \Sigma_1)$ anchored at the full-model MAP weights $\hat{W} = \mathrm{diag}(\hat{w})$ and linear predictor $\hat{\eta}$:

```math
P_{\mathrm{small}} = (X_{\mathrm{small}}^\top \hat{W} X_{\mathrm{small}})^{-1} X_{\mathrm{small}}^\top \hat{W},
\qquad
S_{\mathrm{WIP}} = S^\top \hat{W} - (S^\top \hat{W} X_{\mathrm{small}})\, P_{\mathrm{small}},
\qquad
\Sigma_1^{-1} = S_{\mathrm{WIP}} S,
\qquad
\mu_1 = \Sigma_1 S_{\mathrm{WIP}} \hat{\eta}.
```

- **Drop move** (current $\beta = (\beta_1, \beta_2) \mapsto \beta' = \beta_1 + P_{\mathrm{small}} S \beta_2$, unit-Jacobian shear): $\ln \alpha_{\mathrm{drop}} = \ln\frac{\rho(m' \to m)}{\rho(m \to m')} + \ln\pi(\beta', m' \mid \sigma) - \ln\pi(\beta, m \mid \sigma) + \ln\mathcal{N}(\beta_2 \mid \mu_1, \Sigma_1)$.
- **Add move** (draw $u_1 \sim \mathcal{N}(\mu_1, \Sigma_1)$, set $\beta'_{\mathrm{small}} = \beta - P_{\mathrm{small}} S u_1$, $\beta'_S = u_1$): $\ln \alpha_{\mathrm{add}} = \ln\frac{\rho(m' \to m)}{\rho(m \to m')} + \ln\pi(\beta', m' \mid \sigma) - \ln\pi(\beta, m \mid \sigma) - \ln\mathcal{N}(u_1 \mid \mu_1, \Sigma_1)$.

Under `LogLinearPrior::Sbh`, after each MH or RJ step (when $d_m \ge 1$), $\sigma$ is updated by its exact conjugate Inverse-Gamma full conditional:

```math
\sigma \mid \beta, m
\sim \mathrm{Inv\text{-}Gamma}\!\left(\frac{d_m + a}{2},\; \frac{b + \beta_{-0}^\top I_{P,m}\beta_{-0}}{2}\right),
\tag{5.5}
```

sampled as $\mathrm{rate} / \mathrm{Gamma}(\mathrm{shape}, 1)$.

### 5.6 Model Posteriors, Chen–Shao HPD & Posterior Predictive Bayesian $p$ Value — Eq. `(5.6)`

After discarding the first `n_burnin` draws, model posterior probabilities $P(m \mid y)$ equal empirical visit frequencies over the remaining $N_{\mathrm{kept}} = n_{\mathrm{samples}} - n_{\mathrm{burnin}}$ iterations, with relative Bayes factors $\mathrm{BF}_{m, m^{\ast}} = P(m \mid y) / \max_{m'} P(m' \mid y)$. Marginal inclusion probabilities $P(\beta_j \neq 0 \mid y)$, conditional means, sample variances, and Chen & Shao (1999) shortest-interval Highest Posterior Density intervals (`hpd_interval_sorted`, choosing the narrowest window of width $\mathrm{round}(c \cdot M)$ in the sorted active draws) are computed per parameter and per ranked submodel. For each visited submodel $m$ with $S_m$ draws, goodness of fit is evaluated via the posterior predictive Pearson $\chi^2$ discrepancy (matching `conting::sub_model`, using normal rounding approximation when $\mu_j > 10^9$):

```math
T(y, \mu) = \sum_{j=1}^n \frac{(y_j - \mu_j)^2}{\mu_j},
\qquad
y_j^{\mathrm{rep},(s)} \sim \mathrm{Poisson}(\mu_j^{(s)}),
\qquad
p_B(m) = \frac{1}{S_m} \sum_{s=1}^{S_m} \mathbf{1}\!\Bigl[T\bigl(y^{\mathrm{rep},(s)}, \mu^{(s)}\bigr) > T\bigl(y, \mu^{(s)}\bigr)\Bigr].
\tag{5.6}
```

---

## 6. Exact Deterministic Bayesian A/B Test (`abtest.rs`)

**Code anchors:** `@method:freq-abtest-inner-beta` (`log_inner_beta_integral`), `@method:freq-abtest-bf` (`ab_test_bf`).

Following Kass & Vaidyanathan (1992) and Gronau, Raj K.N., & Wagenmakers (2021) (`abtest::ab_test`), `abtest.rs` replaces Monte Carlo importance / bridge sampling with exact nested Newton–Laplace-centered Gauss–Kronrod quadrature, achieving deterministic 12–15 digit precision on marginal likelihoods and Bayes factors with zero Monte Carlo variance.

### 6.1 Logit-Normal Parameterization & Hypotheses — Eq. `(6.1)`

Given two independent binomial groups $y_1 \sim \mathrm{Binomial}(n_1, p_1)$ and $y_2 \sim \mathrm{Binomial}(n_2, p_2)$ (supporting zero-sample cases $n_1 = 0$ and/or $n_2 = 0$), success probabilities are parameterized symmetrically through grand log-odds $\beta$ and log-odds ratio $\psi = \ln\frac{p_2/(1-p_2)}{p_1/(1-p_1)}$:

```math
\mathrm{logit}(p_1) = \eta_1 = \beta - \tfrac{1}{2}\psi,
\qquad
\mathrm{logit}(p_2) = \eta_2 = \beta + \tfrac{1}{2}\psi,
\qquad
\beta \sim \mathcal{N}(\mu_\beta, \sigma_\beta^2),
\qquad
\psi \sim \mathcal{N}(\mu_\psi, \sigma_\psi^2),
\tag{6.1}
```

defining four hypotheses with prior probabilities $[P(\mathcal{H}_1), P(\mathcal{H}_+), P(\mathcal{H}_-), P(\mathcal{H}_0)]$ (default $[0, 0.25, 0.25, 0.5]$): $\mathcal{H}_0: \psi = 0$, $\mathcal{H}_1: \psi \in \mathbb{R}$, $\mathcal{H}_+: \psi > 0$, and $\mathcal{H}_-: \psi < 0$.

### 6.2 Exact Inner Nuisance Integral over $\beta$ — Eq. `(6.2)`

**Code anchor:** `@method:freq-abtest-inner-beta` (`crates/jaspbayes-core/src/frequencies/abtest.rs :: log_inner_beta_integral`).

Cancelling the shared binomial constants $\binom{n_1}{y_1}\binom{n_2}{y_2}$, the exact log marginal likelihood conditional on $\psi$ is:

```math
\ln I(\psi)
= \ln \int_{-\infty}^{\infty} \exp\bigl(g(\beta; \psi)\bigr)\, d\beta,
\qquad
g(\beta; \psi) = y_1 \eta_1 - n_1\,\mathrm{log1pexp}(\eta_1) + y_2 \eta_2 - n_2\,\mathrm{log1pexp}(\eta_2) + \ln\mathcal{N}(\beta \mid \mu_\beta, \sigma_\beta^2).
\tag{6.2}
```

Because $-\frac{\partial^2 g}{\partial \beta^2} = n_1 p_1(1 - p_1) + n_2 p_2(1 - p_2) + \sigma_\beta^{-2} \ge \sigma_\beta^{-2} > 0$, $g(\beta; \psi)$ is **strictly concave** for every $\psi \in \mathbb{R}$. `log_inner_beta_integral` locates the unique mode $\hat{\beta}(\psi)$ via Newton's method (up to 50 steps clamped to $[-8, 8]$, stopping at $|\Delta\beta| < 10^{-12}(1 + |\beta|)$) and local curvature scale $s = (-\partial^2 g/\partial\beta^2)^{-1/2}$:
1. **Fast path:** Whenever $g(\hat{\beta} \pm 9s) - g(\hat{\beta}) < -36$, a zero-allocation 45-point Euler–Maclaurin trapezoidal rule on $[\hat{\beta} - 9s, \hat{\beta} + 9s]$ with embedded 23-point error certificate ($\text{err} \le 10^{-10} V$) evaluates $\ln I(\psi)$ to 14–16 digits.
2. **Adaptive fallback:** Otherwise, bounds are expanded asymmetrically by doubling until $g - g(\hat{\beta}) < -42$ on both tails, and split at $\hat{\beta}$ into two adaptive Gauss–Kronrod G7-K15 calls (`quad_finite`, `eps_rel = 1e-9`, `max_subdivisions = 64`).

### 6.3 Outer Profile Integral & Split-at-Zero Parallel Quadrature — Eq. `(6.3)`

**Code anchor:** `@method:freq-abtest-bf` (`ab_test_bf`).

Define the unnormalized profile log-density $h(\psi) = \ln\mathcal{N}(\psi \mid \mu_\psi, \sigma_\psi^2) + \ln I(\psi)$. The exact log marginal likelihoods under $\mathcal{H}_0$ and the directional halves of $\mathcal{H}_1$ are:

```math
\ln m_0 = \ln I(0),
\qquad
\ln m_1^- = \ln \int_{-\infty}^0 e^{h(\psi)}\, d\psi,
\qquad
\ln m_1^+ = \ln \int_0^{\infty} e^{h(\psi)}\, d\psi,
\qquad
\ln m_1 = \mathrm{logaddexp}(\ln m_1^-, \ln m_1^+).
\tag{6.3}
```

**Algorithmic stages:**
1. **Mode finding:** Initializes from the highest-density point among $\mu_\psi$, $0$, and the precision-weighted Haldane–Anscombe estimate (or $(\mu_\psi, \sigma_\psi)$ directly when $n_1 = n_2 = 0$), then runs safeguarded 1D Newton with adaptive finite-difference step $h_{\mathrm{FD}} \propto (1 + |h(\psi)|^{1/4})$ and backtracking line search to locate $\hat{\psi}$ and curvature scale $s_\psi$.
2. **Core window:** Expands $[\psi_{\mathrm{lo}}, \psi_{\mathrm{hi}}]$ asymmetrically around $\hat{\psi}$ by doubling until $h - h(\hat{\psi}) < -38$.
3. **Self-verifying split-at-zero parallel GK15 + log-space semi-infinite fallback:**
   - When $0 \in (\psi_{\mathrm{lo}}, \psi_{\mathrm{hi}})$, splits strictly at $\psi = 0$ into 6 panels on $[\psi_{\mathrm{lo}}, 0]$ and 6 panels on $[0, \psi_{\mathrm{hi}}]$, evaluated in parallel with Rayon via `gk15_rule`. If either half carries relative mass $\le 10^{-13}$ or fails the error certificate $e \le 10^{-8} v$, that half falls back to `quad_log_semi_inf_lower` / `quad_log_semi_inf_upper` (`eps_rel = 1e-9`, `max_subdivisions = 256`), which integrates via the exponential boundary map $\psi = \pm e^u$ ($d\psi = \pm e^u du$) directly in log-space.
   - When $0 \notin (\psi_{\mathrm{lo}}, \psi_{\mathrm{hi}})$, the dominant half is integrated via 6 parallel GK15 panels (falling back if $e > 10^{-9} v$), while the deep opposing tail is integrated directly via `quad_log_semi_inf_lower` or `quad_log_semi_inf_upper`.

### 6.4 Directional Bayes Factors & Posterior Model Probabilities — Eq. `(6.4)`

Using underflow-free normal log-tail probabilities $\ln P(\psi < 0) = \ln\Phi(-\mu_\psi / \sigma_\psi)$ (`log_norm_cdf`) and $\ln P(\psi > 0) = \ln\Phi(\mu_\psi / \sigma_\psi)$ (`log_norm_sf`), all three Bayes factors and the normalized 4-model posterior $[P(\mathcal{H}_1\mid y), P(\mathcal{H}_+\mid y), P(\mathcal{H}_-\mid y), P(\mathcal{H}_0\mid y)]$ follow cleanly in log-space:

```math
\begin{aligned}
\ln \mathrm{BF}_{10} &= \ln m_1 - \ln m_0, \\
\ln \mathrm{BF}_{+0} &= \ln \mathrm{BF}_{10} + (\ln m_1^+ - \ln m_1) - \ln\Phi\!\left(\frac{\mu_\psi}{\sigma_\psi}\right), \\
\ln \mathrm{BF}_{-0} &= \ln \mathrm{BF}_{10} + (\ln m_1^- - \ln m_1) - \ln\Phi\!\left(-\frac{\mu_\psi}{\sigma_\psi}\right), \\
P(\mathcal{H}_k \mid y) &= \exp\!\Bigl(\ln P(\mathcal{H}_k) + \ln \mathrm{BF}_{k0} - \mathrm{logsumexp}_j\bigl[\ln P(\mathcal{H}_j) + \ln \mathrm{BF}_{j0}\bigr]\Bigr).
\end{aligned}
\tag{6.4}
```

### 6.5 Deterministic Posterior Summaries for $\psi$ under $\mathcal{H}_1$ — Eq. `(6.5)`

The shifted density $f(\psi) = \exp(h(\psi) - h(\hat{\psi}))$ is evaluated in parallel on a 128-panel uniform grid $\psi_0, \dots, \psi_{128}$ spanning $[\psi_{\mathrm{lo}}, \psi_{\mathrm{hi}}]$ ($\Delta x = (\psi_{\mathrm{hi}} - \psi_{\mathrm{lo}})/128$). Cumulative trapezoidal masses $C_i = \sum_{j=1}^i \frac{\Delta x}{2}(f_{j-1} + f_j)$ with normalizing sum $Z = C_{128}$ yield the mean, two-pass centered variance (eliminating $\mathbb{E}[\psi^2] - \mathbb{E}[\psi]^2$ cancellation), and exact quadratic inversion of the piecewise-linear density within the bracketing panel $[\psi_i, \psi_{i+1}]$:

```math
\hat{\mu}_\psi = \frac{\Delta x}{2 Z}\sum_{j=1}^{128}\bigl(\psi_{j-1} f_{j-1} + \psi_j f_j\bigr),
\qquad
\hat{\sigma}_\psi^2 = \frac{\Delta x}{2 Z}\sum_{j=1}^{128}\Bigl((\psi_{j-1} - \hat{\mu}_\psi)^2 f_{j-1} + (\psi_j - \hat{\mu}_\psi)^2 f_j\Bigr),
```

```math
q_p = \psi_i + h,
\qquad
f_i h + \frac{f_{i+1} - f_i}{2\Delta x} h^2 = p Z - C_i
\implies
h = \frac{-f_i + \sqrt{\max\bigl(f_i^2 + 2 s_i (p Z - C_i),\, 0\bigr)}}{s_i},
\quad
s_i = \frac{f_{i+1} - f_i}{\Delta x}.
\tag{6.5}
```

**Precision note:** Because $f'(\psi_{\mathrm{lo}}) \approx f'(\psi_{\mathrm{hi}}) \approx 0$, the Euler–Maclaurin boundary terms vanish on the full-support moments ($\hat{\mu}_\psi, \hat{\sigma}_\psi$ match 35-digit `mpmath` to $\le 5.3 \times 10^{-15}$). On partial cumulative intervals ending in the tail where $f'(q) \neq 0$, the uniform 128-panel trapezoidal CDF introduces a small predictable $O(\Delta x^2)$ outward widening of $\approx 3\text{–}4 \times 10^{-3}$ on 95% CrI endpoints (and $\approx 8 \times 10^{-5}$ on the median).

---

## 7. Master Traceability Table

| Eq. | Mathematical Quantity | `@method:` Anchor | Rust Function | Verification Test | Max Observed Error vs. Oracle |
|---|---|---|---|---|---|
| `(1.1)`–`(1.3)` | Binomial two-sided & one-sided BF, truncated mean & quantiles | `@method:freq-binomial-bf` | `frequencies::binomial::binomial_bf` | `verify_05_frequencies.py` (11 checks), `golden_binomial_and_multinomial`, `golden_phase2_audit_14_fixes` | $3.82 \times 10^{-14}$ (2s), $1.98 \times 10^{-11}$ (90k/100k opposing) |
| `(1.4)` | $O(N)$ prefix sequential Binomial trajectory | `@method:freq-binomial-sequential` | `frequencies::binomial::binomial_sequential` | `verify_05_frequencies.py` | $0.00$ (exact bitwise match) |
| `(2.1)`–`(2.2)` | Multinomial Dirichlet-Multinomial BF & marginal Beta | `@method:freq-multinomial-bf` | `frequencies::multinomial::multinomial_bf` | `verify_05_frequencies.py` (3 checks), `golden_binomial_and_multinomial` | $1.29 \times 10^{-13}$ (`log_bf10`), $0.00$ (mean) |
| `(3.1)`–`(3.4)`, `(3.7)` | Gunel–Dickey 4 sampling plans & Cramér's $V$ | `@method:freq-contingency-bf` | `frequencies::contingency::contingency_table_bf_ext` | `verify_05_frequencies.py` (7 cases vs `mpmath` + `BayesFactor 0.9.12-4.8`), `golden_contingency_tables_all_four_plans` | $3.67 \times 10^{-13}$ (exact parity with `BayesFactor`) |
| `(3.5)` | Deterministic logit-space $2 \times 2$ one-sided OR probability | `@method:freq-contingency-one-sided-or` | `frequencies::contingency::log_prob_or_dir` | `verify_05_frequencies.py` (3 cases incl. `[500,10;10,500]` & `[50k,10k;10k,50k]`), `audit_frequencies_abtest_contingency_binomial_informed_loglinear` | $4.96 \times 10^{-13}$ (500/10), $1.33 \times 10^{-10}$ (50k/10k) |
| `(3.6)` | One-sided log-OR draws & truncated-normal Mills fallback | `@method:freq-contingency-lor-summary` | `frequencies::contingency::summarize_lor_draws` | `verify_05_frequencies.py` (auxiliary check), `audit_frequencies_abtest_contingency_binomial_informed_loglinear` | Finite constrained summary (`mean = -0.025419 <= 0`) |
| `(4.1)`–`(4.3)` | Informed Multinomial BF, equality collapse & partial-clause rescaling | `@method:freq-informed-multinomial-bf` | `frequencies::informed::informed_multinomial_bf` | `verify_05_frequencies.py` (3 cases + partial sum), `golden_informed_frequencies_and_loglinear` | $8.30 \times 10^{-14}$ (equality), $1.62 \times 10^{-3}$ (bridge MC) |
| `(4.1)`–`(4.3)` | Informed Multi-Binomial BF & equality collapse | `@method:freq-informed-binomial-bf` | `frequencies::informed::informed_binomial_bf` | `verify_05_frequencies.py` (2 cases), `golden_informed_frequencies_and_loglinear` | $2.23 \times 10^{-13}$ (equality), $2.09 \times 10^{-3}$ (bridge MC) |
| `(4.4)` | Constrained Dirichlet truncated Gamma Gibbs sampler | `@method:freq-informed-multinomial-gibbs` | `frequencies::informed::sample_multinomial_gibbs` | `verify_05_frequencies.py` (via `informed_multinomial_bf`) | Verified within bridge MC SE ($\le 1.62 \times 10^{-3}$) |
| `(4.5)` | Multinomial stick-breaking probit transform & Jacobian | `@method:freq-informed-dirichlet-transform` | `frequencies::informed::tdir_backtrans_and_logpost` | `verify_05_frequencies.py` (uniform & `Dir(2,3)` cases) | Verified within bridge MC SE ($\le 1.62 \times 10^{-3}$) |
| `(4.6)` | Multi-Binomial sequential probit transform & Jacobian | `@method:freq-informed-binomial-transform` | `frequencies::informed::tbinom_backtrans_and_logpost` | `verify_05_frequencies.py` (`InformedBinom A < B`) | Verified within bridge MC SE ($2.09 \times 10^{-3}$) |
| `(4.7)` | Meng–Wong iterative log-space bridge sampler & `re2` | `@method:freq-informed-bridge` | `frequencies::informed::meng_wong_bridge` | `verify_05_frequencies.py` (3 bridge cases) | $\le 2.09 \times 10^{-3}$ (MC SE at 8k draws) |
| `(5.1)`, `(5.5)`–`(5.6)` | Log-Linear Poisson RJMCMC (UIP & SBH), SWIP, HPD & predictive $p$ | `@method:freq-loglinear-bf` | `frequencies::loglinear::loglinear_bf` | `verify_05_frequencies.py` (exact 2x2 UIP & SBH), `golden_informed_frequencies_and_loglinear` | $2.10 \times 10^{-3}$ (UIP $P(M_1\mid y)$), $3.70 \times 10^{-3}$ (SBH $P(M_1\mid y)$) |
| `(5.2)` | Full-model damped Newton–Raphson MAP (UIP & SBH) | `@method:freq-loglinear-map` | `frequencies::loglinear::find_beta_mode` | `verify_05_frequencies.py` (exact MAP $\hat{\beta}_{AB} = 0.159747678$) | Consistent with exact conditional posterior mean |
| `(5.3)` | Hierarchical marginality add/drop lattice | `@method:freq-loglinear-hierarchy` | `frequencies::loglinear::hierarchical_moves` | `verify_05_frequencies.py`, `golden_informed_frequencies_and_loglinear` | Exact 2-model lattice on $2 \times 2$ (`total_models_visited == 2`) |
| `(5.4)` | Within-model IWLS-MH (exact unclamped Poisson likelihood) | `@method:freq-loglinear-iwls-mh` | `frequencies::loglinear::iwls_mh_step` | `verify_05_frequencies.py` (UIP $\mathbb{E}[\beta_{AB}\mid M_1, y]$) | $2.09 \times 10^{-3}$ (MC SE at 24k iters) |
| `(6.2)` | A/B exact inner $\beta$ Newton–Laplace / Euler–Maclaurin integral | `@method:freq-abtest-inner-beta` | `frequencies::abtest::log_inner_beta_integral` | `verify_05_frequencies.py` (indirect via `ab_test_bf`, 17 checks) | $\le 2.27 \times 10^{-13}$ (through extreme $n=1000$) |
| `(6.1)`, `(6.3)`–`(6.5)` | A/B split-at-zero parallel GK15, semi-infinite tails & $\psi$ summaries | `@method:freq-abtest-bf` | `frequencies::abtest::ab_test_bf` | `verify_05_frequencies.py` (17 checks), `golden_ab_test`, `audit_frequencies_abtest_contingency_binomial_informed_loglinear` | $2.86 \times 10^{-13}$ (BFs), $5.33 \times 10^{-15}$ (mean/SD), $3.67 \times 10^{-3}$ (128-pt CrI) |

---

## 8. Verified Numerical Checkpoints

Reproduced verbatim by running `/home/sp42/jasp-desktop/python/.venv/bin/python docs/methods/verify/verify_05_frequencies.py` (50/50 PASS in 15.55s; 35-digit `mpmath` using independent Gauss–Legendre, polar/spherical SBH coordinates, and positive integral definitions, cross-checked against `BayesFactor 0.9.12-4.8`):

| Eq. | Benchmark Case | Quantity | `mpmath` (35 dps) | `jaspBayesCore` | Abs. Error | `BayesFactor 0.9.12-4.8` |
|---|---|---|---:|---:|---:|---:|
| `(1.1)` | Binomial $7/10$ vs $0.5$, $\mathrm{Beta}(1,1)$ two-sided | $\ln\mathrm{BF}_{10}$ | `-0.253915210` | `-0.253915210` | `3.81e-14` | — |
| `(1.1)` | Binomial $18/25$ vs $0.6$, $\mathrm{Beta}(2,3)$ two-sided | $\ln\mathrm{BF}_{10}$ | `-1.021524299` | `-1.021524299` | `3.82e-14` | — |
| `(1.2)` | Binomial $7/10$ vs $0.5$, `greater` | $\ln\mathrm{BF}_{+0}$ | `0.319004544` | `0.319004544` | `4.39e-14` | — |
| `(1.3)` | Binomial $7/10$ `greater` truncated mean | $\mathbb{E}[\theta \mid k, \mathcal{H}_+]$ | `0.696953010` | `0.696953010` | `2.89e-15` | — |
| `(1.2)` | Binomial $1400/1500$ `less` (extreme opposing) | $\ln\mathrm{BF}_{-0}$ | `-7.171006334` | `-7.171006334` | `1.18e-12` | — |
| `(1.3)` | Binomial $1400/1500$ `less` truncated mean | $\mathbb{E}[\theta \mid k, \mathcal{H}_-]$ | `0.499616066` | `0.499616066` | `3.67e-14` | — |
| `(1.3)` | Binomial $1400/1500$ `less` 95% CrI lower | $q_{0.025}$ | `0.498584772` | `0.498584772` | `2.72e-15` | — |
| `(1.3)` | Binomial $1400/1500$ `less` 95% CrI upper | $q_{0.975}$ | `0.499990271` | `0.499990271` | `3.50e-15` | — |
| `(1.2)` | Binomial $90{,}000/100{,}000$ `less` (extreme opposing) | $\ln\mathrm{BF}_{-0}$ | `-11.289797538` | `-11.289797538` | `1.98e-11` | — |
| `(1.3)` | Binomial $90{,}000/100{,}000$ `less` truncated mean | $\mathbb{E}[\theta \mid k, \mathcal{H}_-]$ | `0.499993750` | `0.499993750` | `7.17e-13` | — |
| `(1.3)` | Binomial $90{,}000/100{,}000$ `less` 95% CrI lower | $q_{0.025}$ | `0.499976946` | `0.499976946` | `1.44e-15` | — |
| `(1.4)` | Binomial sequential prefix vs direct `binomial_bf` | $\max\lvert\Delta\ln\mathrm{BF}\rvert$ | `0.000000000` | `0.000000000` | `0.00e+00` | — |
| `(2.1)` | Multinomial $[10, 20, 30]$, uniform $\mathrm{Dir}(1,1,1)$ & null | $\ln\mathrm{BF}_{10}$ | `1.841968210` | `1.841968210` | `3.13e-14` | — |
| `(2.1)` | Multinomial $[12, 25, 8, 15]$, $\mathrm{Dir}(2,1.5,0.5,3)$, $\theta_0 \propto (1,2,1,2)$ | $\ln\mathrm{BF}_{10}$ | `-3.083688581` | `-3.083688581` | `1.29e-13` | — |
| `(2.2)` | Multinomial non-uniform marginal mean (cat 2) | $\mathbb{E}[\theta_2 \mid x]$ | `0.395522388` | `0.395522388` | `0.00e+00` | — |
| `(3.1)` | CT $2 \times 2$ $[10, 2; 3, 12]$ Poisson ($a = 1$) | $\ln\mathrm{BF}_{10}$ | `5.114564448` | `5.114564448` | `3.38e-14` | `5.1145644` |
| `(3.2)` | CT $2 \times 2$ $[10, 2; 3, 12]$ JointMultinomial ($a = 1$) | $\ln\mathrm{BF}_{10}$ | `4.859672198` | `4.859672198` | `3.91e-14` | `4.8596722` |
| `(3.3)` | CT $2 \times 2$ $[10, 2; 3, 12]$ IndepRows ($a = 1$) | $\ln\mathrm{BF}_{10}$ | `4.498867861` | `4.498867861` | `1.63e-13` | `4.4988679` |
| `(3.3)` | CT $2 \times 2$ $[10, 2; 3, 12]$ IndepCols ($a = 1$) | $\ln\mathrm{BF}_{10}$ | `4.489298410` | `4.489298410` | `7.55e-14` | `4.4892984` |
| `(3.4)` | CT $2 \times 2$ $[10, 2; 3, 12]$ Hypergeometric ($a = 1$) | $\ln\mathrm{BF}_{10}$ | `3.939252073` | `3.939252073` | `1.08e-13` | `3.9392521` |
| `(3.1)` | CT $2 \times 3$ $[10, 20, 5; 15, 8, 12]$ Poisson ($a = 1.5$) | $\ln\mathrm{BF}_{10}$ | `2.881415118` | `2.881415118` | `3.67e-13` | `2.8814151` |
| `(3.3)` | CT $2 \times 3$ $[10, 20, 5; 15, 8, 12]$ IndepCols ($a = 1.5$) | $\ln\mathrm{BF}_{10}$ | `2.202803855` | `2.202803855` | `3.30e-13` | `2.2028039` |
| `(3.5)` | CT $2 \times 2$ $[29, 21; 21, 29]$ Poisson `greater` | $\ln\mathrm{BF}_{+0}$ | `1.163002166` | `1.163002166` | `5.34e-13` | — |
| `(3.5)` | CT $2 \times 2$ $[500, 10; 10, 500]$ Poisson `less` (extreme) | $\ln\mathrm{BF}_{-0}$ | `-5.505253599` | `-5.505253599` | `4.96e-13` | — |
| `(3.5)` | CT $2 \times 2$ $[50\mathrm{k}, 10\mathrm{k}; 10\mathrm{k}, 50\mathrm{k}]$ IndepRows `less` | $\ln\mathrm{BF}_{-0}$ | `-10.596661816` | `-10.596661816` | `1.33e-10` | — |
| `(4.2)` | Informed Multinomial $[10, 12, 30]$, `A = B` (exact) | $\ln\mathrm{BF}_{r,e}$ | `1.265810527` | `1.265810527` | `8.30e-14` | — |
| `(4.2)` | Informed Multi-Binomial $[10, 12, 30]/40$, `A = B` (exact) | $\ln\mathrm{BF}_{r,e}$ | `1.288716337` | `1.288716337` | `2.23e-13` | — |
| `(4.7)` | Informed Multinomial $[12, 28]$, $\mathrm{Dir}(1,1)$, `A < B` (bridge) | $\ln\mathrm{BF}_{r,e}$ | `0.687376668` | `0.685757526` | `1.62e-03` | — |
| `(4.7)` | Informed Multinomial $[15, 20]$, $\mathrm{Dir}(2,3)$, `A < B` (bridge) | $\ln\mathrm{BF}_{r,e}$ | `0.190299566` | `0.189830121` | `4.69e-04` | — |
| `(4.7)` | Informed Multi-Binomial $[12, 24]/40$, `A < B` (bridge) | $\ln\mathrm{BF}_{r,e}$ | `0.689465243` | `0.687373728` | `2.09e-03` | — |
| `(5.5)` | Log-Linear $2 \times 2$ $[29, 21, 21, 29]$ UIP | $P(M_1 \mid y)$ | `0.266472709` | `0.268571429` | `2.10e-03` | — |
| `(5.4)` | Log-Linear $2 \times 2$ $[29, 21, 21, 29]$ UIP conditional mean | $\mathbb{E}[\beta_{AB} \mid M_1, y]$ | `0.162922282` | `0.165015692` | `2.09e-03` | — |
| `(5.5)` | Log-Linear $2 \times 2$ $[29, 21, 21, 29]$ SBH ($a = -1, b = 0$) | $P(M_1 \mid y)$ | `0.515304801` | `0.519000000` | `3.70e-03` | — |
| `(6.3)` | A/B $(10/50, 25/50)$, $\mathcal{N}(0, 1)$ prior | $\ln\mathrm{BF}_{10}$ | `3.367773150` | `3.367773150` | `6.22e-15` | — |
| `(6.4)` | A/B $(10/50, 25/50)$, $\mathcal{H}_+$ vs $\mathcal{H}_0$ | $\ln\mathrm{BF}_{+0}$ | `4.059252046` | `4.059252046` | `6.22e-15` | — |
| `(6.4)` | A/B $(10/50, 25/50)$, $\mathcal{H}_-$ vs $\mathcal{H}_0$ | $\ln\mathrm{BF}_{-0}$ | `-2.335873035` | `-2.335873035` | `2.66e-15` | — |
| `(6.5)` | A/B $(10/50, 25/50)$ posterior mean | $\mathbb{E}[\psi \mid y]$ | `1.167575116` | `1.167575116` | `8.88e-16` | — |
| `(6.5)` | A/B $(10/50, 25/50)$ posterior SD | $\mathrm{SD}[\psi \mid y]$ | `0.406303971` | `0.406303971` | `4.16e-15` | — |
| `(6.5)` | A/B $(10/50, 25/50)$ posterior median | $\mathrm{Med}[\psi \mid y]$ | `1.163522991` | `1.163600818` | `7.78e-05` | — |
| `(6.5)` | A/B $(10/50, 25/50)$ 95% CrI lower | $q_{0.025}$ | `0.382224455` | `0.378552168` | `3.67e-03` | — |
| `(6.5)` | A/B $(10/50, 25/50)$ 95% CrI upper | $q_{0.975}$ | `1.975989431` | `1.979550977` | `3.56e-03` | — |
| `(6.3)` | A/B $(15/40, 22/40)$, shifted $\mu_\psi=0.3, \sigma_\psi=0.8$ | $\ln\mathrm{BF}_{10}$ | `0.450988941` | `0.450988941` | `4.39e-15` | — |
| `(6.3)` | A/B $(10/1000, 990/1000)$ extreme | $\ln\mathrm{BF}_{10}$ | `1238.169418333` | `1238.169418333` | `2.27e-13` | — |
| `(6.4)` | A/B $(10/1000, 990/1000)$, $\mathcal{H}_+$ vs $\mathcal{H}_0$ | $\ln\mathrm{BF}_{+0}$ | `1238.862565514` | `1238.862565514` | `2.27e-13` | — |
| `(6.4)` | A/B $(10/1000, 990/1000)$, $\mathcal{H}_-$ deep tail | $\ln\mathrm{BF}_{-0}$ | `-6.420720579` | `-6.420720579` | `2.86e-13` | — |
| `(6.5)` | A/B $(10/1000, 990/1000)$ posterior mean | $\mathbb{E}[\psi \mid y]$ | `8.044629168` | `8.044629168` | `5.33e-15` | — |
| `(6.5)` | A/B $(10/1000, 990/1000)$ 95% CrI lower | $q_{0.025}$ | `7.434883444` | `7.431727585` | `3.16e-03` | — |
| `(6.5)` | A/B $(10/1000, 990/1000)$ 95% CrI upper | $q_{0.975}$ | `8.696560622` | `8.699168965` | `2.61e-03` | — |
| `(6.3)` | A/B $(0/0, 0/0)$ zero-sample identity | $\ln\mathrm{BF}_{10}$ | `0.000000000` | `0.000000000` | `0.00e+00` | — |
| `(6.5)` | A/B $(0/0, 0/0)$ prior mean recovery ($\mu_\psi = 0.25$) | $\mathbb{E}[\psi \mid y]$ | `0.250000000` | `0.250000000` | `1.67e-16` | — |

Auxiliary checks verified in the same run: $2 \times 2$ truncated-normal + Mills fallback LOR mean $= -0.025419 \le 0$ on $[500, 10; 10, 500]$ (`less`), partial-clause informed multinomial rescaled posterior mean sum $= 1.0005$ on `[10, 20, 30, 40]` (`A < B`), and exact UIP MAP mode $\hat{\beta}_{AB} = 0.159747678$ solving $100\tanh(\beta_{AB}) + \beta_{AB} = 16$.

---

## 9. Known Differences vs. `BayesFactor 0.9.12-4.8`, `abtest`, `multibridge`, `conting` & `jaspFrequencies`

1. **Deterministic one-sided $2 \times 2$ contingency table BFs (no Monte Carlo collapse):** `jaspFrequencies` estimates directional $2 \times 2$ Bayes factors by counting the fraction of posterior draws with $\ln\mathrm{OR} \gtrless 0$, which suffers Monte Carlo noise and collapses to `0` ($\ln\mathrm{BF} = -\infty$) on opposing tables such as $[500, 10; 10, 500]$ (`less`). `jaspBayesCore` evaluates Eq. `(3.5)` deterministically in logit space to $\sim 12$ digits (`-5.505253599`, error `4.96e-13`) with zero MC error and even when `posterior_samples == 0`, while using Eq. `(3.6)`'s truncated-normal + asymptotic Mills fallback for finite constrained log-OR summaries when fewer than 20 draws survive.
2. **Exact log-space opposing-tail Binomial BFs and truncated summaries:** Linear-space evaluation of `pbeta(theta0, a*, b*)` underflows to `0` on extreme opposing data (e.g., $1400/1500$ or $90{,}000/100{,}000$ testing $\theta < 0.5$, where $\ln I_{0.5}(1401, 101) \approx -676.06$). `jaspBayesCore` computes Eq. `(1.2)`–`(1.3)` strictly via `log_pbeta_pair` and `inv_log_beta_cdf`, returning exact finite log-BFs and truncated posterior means/quantiles to $10^{-11}\text{–}10^{-15}$.
3. **Deterministic A/B quadrature vs. `abtest` Monte Carlo / importance sampling:** R's `abtest::ab_test` relies on importance sampling (`Laplace` / `normal` proposals) with Monte Carlo error and can struggle on deep opposing tails such as $(10/1000, 990/1000)$. `jaspBayesCore` evaluates Eq. `(6.2)`–`(6.4)` deterministically to 13–15 digits (`log_bf_minus_0 = -6.420720579`, error `2.86e-13`) and supports zero-sample groups ($n_1 = 0$ or $n_2 = 0$). Note that `abtest.rs`'s 128-panel uniform trapezoidal CDF (Eq. `(6.5)`) yields machine-accurate posterior mean and SD ($\le 5.3 \times 10^{-15}$) while exhibiting a deterministic $O(\Delta x^2) \approx 3\text{–}4 \times 10^{-3}$ outward widening on 95% CrI endpoints relative to exact continuous quantile inversion.
4. **Partial-clause informed multinomial rescaling & propriety validation:** `jaspBayesCore` explicitly multiplies partial-clause conditional simplex draws by independent $S_{\mathrm{clause}} \sim \mathrm{Beta}(A_{\mathrm{in}}, A_{\mathrm{out}})$ draws so category posterior means sum consistently to $1$, and rejects improper equality slices ($a_{\mathrm{coll}} \le 0$ or $b_{\mathrm{coll}} \le 0$) and improper SBH log-linear priors ($d_{\min} + a \le 0$ at $b = 0$) upfront rather than failing silently inside MCMC.
5. **Log-linear within-model MH exactness:** In `iwls_mh_step` (Eq. `(5.4)`), clamping $\eta \in [-25, 25]$ is restricted strictly to the Gaussian IWLS proposal approximation $q(\beta' \mid \beta)$, while the Metropolis–Hastings target ratio always uses the exact unclamped Poisson log-likelihood $\ell(y; X_m\beta)$, preserving exact detailed balance even on large cell counts.

---

## 10. References

- Chen, M.-H., & Shao, Q.-M. (1999). Monte Carlo estimation of Bayesian credible and HPD intervals. *Journal of Computational and Graphical Statistics*, 8(1), 69–92.
- Forster, J. J., Gill, R. C., & Overstall, A. M. (2012). Reversible jump methods for generalised linear models and generalised linear mixed models. *Statistics and Computing*, 22(1), 107–120.
- Frühwirth-Schnatter, S. (2004). Estimating marginal likelihoods for mixture and Markov switching models using bridge sampling techniques. *The Econometrics Journal*, 7(1), 143–167.
- Gronau, Q. F., Raj K.N., A., & Wagenmakers, E.-J. (2021). Informed Bayesian inference for the A/B test. *Journal of Statistical Software*, 100(17), 1–39.
- Gunel, E., & Dickey, J. (1974). Bayes factors for independence in contingency tables. *Biometrika*, 61(3), 545–557.
- Jamil, T., Ly, A., Morey, R. D., Love, J., Marsman, M., & Wagenmakers, E.-J. (2017). Default "Gunel and Dickey" Bayes factors for contingency tables. *Behavior Research Methods*, 49(2), 638–652.
- Jeffreys, H. (1961). *Theory of Probability* (3rd ed.). Oxford University Press.
- Kass, R. E., & Vaidyanathan, S. K. (1992). Approximate Bayes factors and orthogonal parameters, with application to testing equality of two binomial proportions. *Journal of the Royal Statistical Society: Series B*, 54(1), 129–144.
- Meng, X.-L., & Wong, W. H. (1996). Simulating ratios of normalizing constants via a simple identity: A theoretical exploration. *Statistica Sinica*, 6(4), 831–860.
- Neal, R. M. (2003). Slice sampling. *The Annals of Statistics*, 31(3), 705–767.
- O'Hagan, A., & Forster, J. J. (2004). *Kendall's Advanced Theory of Statistics, Volume 2B: Bayesian Inference* (2nd ed.). Arnold.
- Overstall, A. M., & King, R. (2014). `conting`: An R package for Bayesian analysis of complete and incomplete contingency tables. *Journal of Statistical Software*, 58(7), 1–27.
- Sabanés Bové, D., & Held, L. (2011). Hyper $g$ priors for generalized linear models. *Bayesian Analysis*, 6(3), 387–410.
- Sarafoglou, A., Haaf, J. M., Ly, A., Gronau, Q. F., Wagenmakers, E.-J., & Marsman, M. (2023). Evaluating multinomial order restrictions with bridge sampling. *Psychological Methods*, 28(2), 322–338.
