# Chapter 14 — Fractional & Adjusted Fractional Bayes Factors (`BFpack` / `bain`) & Mixed-Ordinal Correlation Gibbs

| Field | Value |
|---|---|
| **Engine Module** | `crates/jaspbayes-core/src/bfpack/{mod,constraints,orthant,gaussian,ttest,lm,variances,cor_test}.rs` (`crates/jaspbayes-py/src/bfpack.rs`) |
| **Reference R Packages** | `BFpack 1.6.0`, `bain 0.2.11`, `mvtnorm`, `jaspBfpack` |
| **Verification Script** | [`verify/verify_14_bfpack.py`](verify/verify_14_bfpack.py) (50-digit `mpmath` + `jaspbayes_rs` + live R `bain 0.2.11`) |
| **Anchor Validator** | [`check_method_tags.py`](check_method_tags.py) (`17/17` `@method:` anchors in `bfpack/`) |
| **Tier 2 Analysis Cards** | `jasp-bfpack` (9 analyses: One-Sample, Paired, Independent, Multi-Sample t-tests, ANOVA, Linear Regression, Logistic/Ordinal Regression, Variances, Correlations) |
| **Statistical Review** | *Drafted & machine-verified — awaiting expert sign-off (JM / HH / EJ)* |

---

## 0. Notation, Informative Hypotheses & Constraint Algebra

Throughout this chapter, let $\theta \in \mathbb{R}^K$ denote the vector of tested model parameters. A confirmatory hypothesis $H_m$ ($m = 1, \dots, M$) is defined by a conjunction of linear equality and strict linear inequality constraints:

```math
H_m:\quad R_{e,m}\theta = b_{e,m} \quad \text{and} \quad R_{i,m}\theta > b_{i,m},
```

where $R_{e,m} \in \mathbb{R}^{q_{e,m} \times K}$, $b_{e,m} \in \mathbb{R}^{q_{e,m}}$, $R_{i,m} \in \mathbb{R}^{q_{i,m} \times K}$, and $b_{i,m} \in \mathbb{R}^{q_{i,m}}$. Under the unconstrained model $H_u$ ($\theta \in \mathbb{R}^K$) with prior density $p_0(\theta)$ and posterior density $p_N(\theta) = p(\theta \mid Y)$, the generalized Savage–Dickey density ratio (Mulder, 2014; Gu et al., 2018; Mulder et al., 2021) factorizes the Bayes factor of $H_m$ against $H_u$ into an equality density ratio and a conditional inequality probability ratio:

```math
\mathrm{BF}_{mu}
= \frac{f_{e,m}}{c_{e,m}} \cdot \frac{f_{i,m}}{c_{i,m}}
= \frac{p_N(R_{e,m}\theta = b_{e,m})}{p_0(R_{e,m}\theta = b_{e,m})}
  \cdot
  \frac{\Pr_N(R_{i,m}\theta > b_{i,m} \mid R_{e,m}\theta = b_{e,m})}
       {\Pr_0(R_{i,m}\theta > b_{i,m} \mid R_{e,m}\theta = b_{e,m})}.
\tag{0.1}
```

Given prior hypothesis probabilities $\pi_1, \dots, \pi_{M_{\mathrm{eff}}}$ (default uniform $1 / M_{\mathrm{eff}}$ across the $M$ confirmatory hypotheses plus the complement $H_c$ when active), posterior hypothesis probabilities (PHPs) and pairwise Bayes factors are computed in log-space for overflow/underflow immunity:

```math
\mathrm{PHP}_m = \frac{\pi_m \exp(\ln\mathrm{BF}_{mu} - \ell_{\max})}{\sum_{j=1}^{M_{\mathrm{eff}}} \pi_j \exp(\ln\mathrm{BF}_{ju} - \ell_{\max})},
\qquad
\ell_{\max} = \max_j \ln\mathrm{BF}_{ju},
\qquad
\mathrm{BF}_{ij} = \exp(\ln\mathrm{BF}_{iu} - \ln\mathrm{BF}_{ju}).
```

For three-way exploratory testing of individual parameters ($H_0: \theta_k = 0$, $H_1: \theta_k < 0$, $H_2: \theta_k > 0$), default exploratory prior probabilities are $\pi_{\mathrm{explo}} = (0.50, 0.25, 0.25)$, matching `BFpack 1.6.0` (`process.prior.hyp.explo`). For two-way exploratory tests (homogeneity of variances and joint-zero Bartlett correlation tests), the default is $(0.50, 0.50)$.

### 0.1 Interval Collapsing, RREF Consistency & Common Boundary Prior Mean — Eq. `(0.2)`

**Code anchor:** `@method:bfpack-rref-boundary` (`bfpack/constraints.rs :: compute_common_boundary`).

To construct the boundary-centered Adjusted Fractional Bayes Factor (AFBF) prior location $\mu_0$ across competing hypotheses $H_1, \dots, H_M$, `jaspBayesCore` matches `BFpack/R/helper_functions.R::interval_RrStack`:

1. Within each hypothesis (and across the combined stack when $M > 1$), antiparallel constraint pairs $(a^\top, b_1)$ and $(-a^\top, b_2)$ encoding an interval $b_1 < a^\top \theta < -b_2$ are collapsed to a single boundary row: $(a^\top, (u + l) / 2)$ with $l = b_1, u = -b_2$ for single-parameter intervals, or $(a^\top, 0)$ for multi-parameter differences.
2. Partial-pivoting Gauss–Jordan RREF is applied to the augmented matrix $[R_{\mathrm{stack}} \mid r_{\mathrm{stack}}]$ with relative tolerance $10^{-9}$. A common boundary exists if and only if no RREF row has zero LHS and nonzero RHS.
3. When a common boundary exists, the minimum-norm boundary point is obtained via the SVD Moore–Penrose pseudoinverse:

```math
\mu_0 = R_{\mathrm{stack}}^{+}\, r_{\mathrm{stack}}.
\tag{0.2}
```

In Gaussian AAFBF (`BF.default`), absence of a common boundary falls back to $\mu_0 = 0_K$; in exact Student $t$ linear models (`BF.lm`, `BF.t_test`) under `AFBF`, conflicting boundaries raise an explicit `InvalidInput` error, matching `BFpack 1.6.0`.

### 0.2 Inequality Rank Decomposition & Complement Topology — Eq. `(0.3)`

**Code anchor:** `@method:bfpack-mrank` (`bfpack/constraints.rs :: mrank_decompose`).

For an inequality matrix $R_i \in \mathbb{R}^{q_i \times K}$ with RHS $b_i \in \mathbb{R}^{q_i}$:

1. **Box merging:** Collinear and antiparallel rows are normalized to canonical unit directions and merged into finite or semi-infinite box bounds $l_j < (R_{\mathrm{uniq}}\theta)_j < u_j$. Trivial contradictions ($l_j \ge u_j$) immediately return probability $0$. Whenever $R_{\mathrm{uniq}}$ has full row rank (including interval/range constraints such as $0 < \theta_1 < 1$), exact box integration applies directly without rank-deficient Monte Carlo.
2. **Rank decomposition (`Bain.f90::mrank`):** When $R_{\mathrm{uniq}}$ remains rank-deficient ($\rho = \mathrm{rank}(R_i) < q_i$), RREF pivot columns of $R_i^\top$ partition the rows into $\rho$ linearly independent rows $(R_1, b_1)$ and $q_i - \rho$ dependent rows $(R_2, b_2)$ with $R_2 = A R_1$. Under $\eta = R_1 \theta - b_1$:

```math
R_i \theta > b_i \iff \eta > 0_\rho \quad \text{and} \quad A \eta > b_2 - A b_1.
\tag{0.3}
```

3. **Complement hypothesis $H_c$:** Let $\mathcal{O} = \lbrace m : q_{e,m} = 0, q_{i,m} > 0 \rbrace$ be the index set of pure-inequality hypotheses.
   - If $\mathcal{O} = \emptyset$, $H_c$ has full Lebesgue measure ($c_c = f_c = 1$).
   - If $\lvert \mathcal{O} \rvert = 1$ with unique index $h$, $c_c = 1 - c_{i,h}$ and $f_c = 1 - f_{i,h}$ (via `log1mexp`).
   - If $\lvert \mathcal{O} \rvert \ge 2$, exact 1D interval union (for $K = 1$) or two-scale Gaussian probes (for $K \ge 2$) classify whether $\bigcup_{h \in \mathcal{O}} H_h$ covers $\mathbb{R}^K$ (complement omitted), consists of disjoint regions ($c_c = 1 - \sum_{h \in \mathcal{O}} c_{i,h}$ and $f_c = 1 - \sum_{h \in \mathcal{O}} f_{i,h}$), or overlaps (evaluated by exact 1D union or joint indicator sampling from the prior and posterior distributions).

---

## 1. Multivariate Normal & Multivariate Student $t$ Orthant Probability Engine

Given $Z \sim \mathcal{N}_m(\mu, \Sigma)$ or $T \sim t_\nu(\mu, S)$, standardize each coordinate by its marginal scale $s_j = \sqrt{\Sigma_{jj}}$ to obtain standardized box bounds $[\alpha_j, \beta_j]$ and correlation matrix $R_{jk} = \Sigma_{jk} / (s_j s_k)$.

### 1.1 Exact Univariate Log-Space Intervals — Eq. `(1.1)`

For $m = 1$, normal intervals use underflow-free `log_ndtr` and `log1mexp`, and Student $t$ intervals use exact regularized incomplete beta tails:

```math
\ln P(T > x) = -\ln 2 + \ln I_{t}\!\left(\frac{\nu}{2},\; \frac{1}{2}\right),
\qquad
t = \frac{\nu}{\nu + x^2}, \quad 1 - t = \frac{x^2}{\nu + x^2} \qquad (x > 0),
\tag{1.1}
```

evaluated via `log_pbeta_pair(t, 1 - t, nu/2, 1/2)` with zero underflow across all $x \in \mathbb{R}$ and all real $\nu > 0$.

### 1.2 Exact Bivariate Normal & Bivariate Student $t$ Quadrature — Eq. `(1.2)`

**Code anchors:** `@method:bfpack-bvn-exact` (`bfpack/orthant.rs :: bvn_upper_prob`), `@method:bfpack-bvt-exact` (`bfpack/orthant.rs :: bvt_upper_prob`).

For $m = 2$, upper-tail bivariate normal probabilities $\bar{\Phi}_2(h, k; \rho) = P(Z_1 \ge h, Z_2 \ge k)$ use the Drezner–Wesolowsky (1990) / Genz (2004) trigonometric integral with adaptive Gauss–Kronrod quadrature (`eps_rel = 1e-13`):

```math
\bar{\Phi}_2(h, k; \rho) =
\begin{cases}
\displaystyle \bar{\Phi}(h)\bar{\Phi}(k) + \frac{1}{2\pi} \int_0^{\arcsin\rho} \exp\!\left(-\frac{h^2 - 2hk\sin\theta + k^2}{2\cos^2\theta}\right) d\theta, & \lvert\rho\rvert \le 0.925, \\[10pt]
\displaystyle \bar{\Phi}(\max(h, k)) - \frac{1}{2\pi} \int_0^{\arccos\rho} \exp\!\left(-\frac{(h - k)^2}{2\sin^2\phi} - \frac{hk}{1 + \cos\phi}\right) d\phi, & \rho > 0.925, \\[10pt]
\displaystyle \max(0, \bar{\Phi}(h) - \Phi(k)) + \frac{1}{2\pi} \int_0^{\arccos(-\rho)} \exp\!\left(-\frac{(h + k)^2}{2\sin^2\phi} + \frac{hk}{1 + \cos\phi}\right) d\phi, & \rho < -0.925.
\end{cases}
\tag{1.2}
```

For bivariate Student $t$ with any real $\nu > 0$ (no integer rounding of $\nu$), integrating Plackett's identity over the chi-scale mixture yields the exact 1D trigonometric integral:

```math
\bar{F}_{t_2}(h, k; \rho, \nu) =
\begin{cases}
\displaystyle \bar{F}_t(\max(h, k); \nu) - \frac{1}{2\pi} \int_0^{\arccos\rho} \left(1 + \frac{1}{\nu}\left(\frac{(h - k)^2}{\sin^2\phi} + \frac{2hk}{1 + \cos\phi}\right)\right)^{-\nu/2} d\phi, & \rho \ge 0, \\[10pt]
\displaystyle \max(0, F_t(-k; \nu) - F_t(h; \nu)) + \frac{1}{2\pi} \int_0^{\arccos(-\rho)} \left(1 + \frac{1}{\nu}\left(\frac{(h + k)^2}{\sin^2\phi} - \frac{2hk}{1 + \cos\phi}\right)\right)^{-\nu/2} d\phi, & \rho < 0.
\end{cases}
```

General boxes $[\alpha_1, \beta_1] \times [\alpha_2, \beta_2]$ use reflection when one bound is infinite and four-corner inclusion-exclusion otherwise.

### 1.3 Genz Separation-of-Variables RQMC ($m \ge 3$) — Eq. `(1.3)`

**Code anchor:** `@method:bfpack-genz-sov-rqmc` (`bfpack/orthant.rs :: mvn_box_prob_rqmc`).

For full-row-rank boxes with $m \ge 3$, variables are first sorted by increasing univariate interval probability (Gibson–Genz ordering), and $\Sigma = L L^\top$ is factored via Cholesky. Using $R = 16$ independent Cranley–Patterson random shifts of the prime-base Halton sequence (`@method:num-qmc-halton`) with antithetic pairs $(u, 1 - u)$, each point in dimension $m - 1$ evaluates the log-space Genz (1992) separation-of-variables weight:

```math
\ln w(u) = \sum_{i=0}^{m-1} \ln\bigl(\Phi(e_i) - \Phi(d_i)\bigr),
\qquad
d_i = \frac{a_i - \mu_i - \sum_{j < i} L_{ij} y_j}{L_{ii}},
\qquad
e_i = \frac{b_i - \mu_i - \sum_{j < i} L_{ij} y_j}{L_{ii}},
\tag{1.3}
```

with $y_i = \Phi^{-1}\bigl(\Phi(d_i) + u_i(\Phi(e_i) - \Phi(d_i))\bigr)$ inverted in log-space (`@method:special-log-norm-ppf`) in both tails. For Multivariate Student $t$ (`mvt_box_prob_rqmc`), an initial RQMC coordinate $u_0$ maps to the radial scale $s = \sqrt{F_{\chi^2_\nu}^{-1}(u_0) / \nu}$ (closed-form for $\nu \in \lbrace 1, 2 \rbrace$, exact Gamma quantile otherwise) and scales shifted bounds by $s$ (Genz & Bretz, 2002).

### 1.4 Rank-Deficient Truncated-MVN Gibbs (`forc`) — Eq. `(1.4)`

**Code anchor:** `@method:bfpack-forc-gibbs` (`bfpack/orthant.rs :: mvn_forc_gibbs_prob`).

When box-merged inequality rows remain rank-deficient ($\rho < q_i$), `jaspBayesCore` applies Eq. `(0.3)` to obtain nonsingular $\eta = R_1\theta - b_1 \sim \mathcal{N}_\rho(\mu_\eta, \Sigma_\eta)$ with precision $\Omega = \Sigma_\eta^{-1}$ and factorizes the joint polytope probability sequentially (`Bain.f90::forc`):

```math
P(\eta > 0,\; A\eta > c)
= P(\eta > 0) \cdot \prod_{j=1}^{q_i - \rho} P\!\bigl(A_j \eta > c_j \mid \eta > 0,\; A_{1:(j-1)}\eta > c_{1:(j-1)}\bigr).
\tag{1.4}
```

The base orthant probability $P(\eta > 0)$ is evaluated by Eqs. `(1.1)`–`(1.3)`, and each conditional factor is estimated via coordinate-wise truncated-MVN Gibbs sampling with exact tail-safe `sample_trunc_norm_exact` (`@method:special-trunc-norm`) across the linear coordinate bounds induced by $\eta_i > 0$ and active prior rows $A_{1:(j-1)}\eta > c_{1:(j-1)}$.

---

## 2. Gaussian Savage–Dickey / AAFBF Engine (`BF.default`, `BF.glm`, `BF.polr`)

### 2.1 Conditional MVN Reduction on Linear Equality Subspaces — Eq. `(2.1)`

**Code anchor:** `@method:bfpack-gaussian-measures` (`bfpack/gaussian.rs :: gaussian_measures`).

Given $\theta \sim \mathcal{N}_K(\mu, \Sigma)$ and reduced full-row-rank equalities $R_e \theta = b_e$ ($q_e$ rows), let $\mu_e = R_e \mu$, $\Sigma_{ee} = R_e \Sigma R_e^\top$, and $K_e = \Sigma R_e^\top \Sigma_{ee}^{-1}$. The exact equality log-density and conditional Gaussian distribution on the affine subspace $\lbrace \theta : R_e \theta = b_e \rbrace$ are:

```math
\begin{aligned}
\ln f_e &= -\frac{q_e}{2}\ln(2\pi) - \frac{1}{2}\ln\lvert \Sigma_{ee} \rvert - \frac{1}{2}(b_e - \mu_e)^\top \Sigma_{ee}^{-1}(b_e - \mu_e), \\[6pt]
\mu_{\theta \mid e} &= \mu + K_e(b_e - \mu_e),
\qquad
\Sigma_{\theta \mid e} = \Sigma - K_e R_e \Sigma.
\end{aligned}
\tag{2.1}
```

Projecting onto an SVD orthonormal basis $N_e \in \mathbb{R}^{K \times (K - q_e)}$ of $\ker(R_e)$ writes $\theta \mid (R_e\theta = b_e) = \mu_{\theta \mid e} + N_e \psi$ with $\psi \sim \mathcal{N}_{K - q_e}(0, N_e^\top \Sigma_{\theta \mid e} N_e)$, reducing any linear inequalities $R_i \theta > b_i$ to $(R_i N_e)\psi > b_i - R_i \mu_{\theta \mid e}$ (checking deterministic rows with zero projection norm directly) and dispatching to Section 1.

### 2.2 Gaussian AAFBF Specification — Eq. `(2.2)`

**Code anchor:** `@method:bfpack-gaussian-bf` (`bfpack/gaussian.rs :: gaussian_bf`).

Matching `BFpack::BF.default` (and thus `BF.glm` for binomial/Poisson GLMs and `BF.polr` for ordinal regression), the default unit-information fractional prior covariance is $\Sigma_0 = N \Sigma_N$ (corresponding to fraction $b = 1 / N$; any custom `prior_sigma`, such as `bain`'s $\Sigma_0 = (N / J)\Sigma_N$ with $b = J / N$, can be supplied directly):

```math
p_N(\theta) = \mathcal{N}_K(\hat{\theta},\; \Sigma_N),
\qquad
p_0(\theta) = \mathcal{N}_K(\mu_0,\; \Sigma_0),
\qquad
\mathrm{CrI}_k = \hat{\theta}_k \pm \Phi^{-1}\!\left(\frac{1 + p_{\mathrm{cov}}}{2}\right)\sqrt{(\Sigma_N)_{kk}}.
\tag{2.2}
```

---

## 3. Student $t$ & Welch Behrens–Fisher FBF / AFBF (`BF.t_test`)

### 3.1 One-Sample & Paired-Samples Student $t$ FBF / AFBF — Eq. `(3.1)`

**Code anchor:** `@method:bfpack-ttest-equal` (`bfpack/ttest.rs :: ttest_equal_var_bf`).

For a sample $x_1, \dots, x_n$ (or paired differences $d_i = x_i - y_i$) with $n \ge 2$, sample mean $\bar{x}$, sample variance $s^2 = \frac{1}{n - 1}\sum_i (x_i - \bar{x})^2$, null value $\mu_{\mathrm{null}}$, and minimal training sample fraction $b = 2 / n$:

```math
\begin{aligned}
\mu \mid x &\sim t_{n - 1}\!\left(\bar{x},\; \sigma_N^2 = \frac{s^2}{n}\right),
&
\mu \mid x^b &\sim t_1\!\left(\mu_0,\; \sigma_0^2 = \frac{n - 1}{n}\, s^2\right),
\end{aligned}
\tag{3.1}
```

where $\mu_0 = \bar{x}$ under `FBF` (O'Hagan, 1995) and $\mu_0 = \mu_{\mathrm{null}}$ (exploratory) or Eq. `(0.2)` (confirmatory) under `AFBF` (Mulder, 2014). Unlike `BF.ttest.R`, `jaspBayesCore` evaluates Eq. `(3.1)` directly from sufficient statistics without synthesizing random auxiliary data.

### 3.2 Two-Sample Equal-Variance Student $t$ FBF / AFBF — Eq. `(3.2)`

**Code anchor:** `@method:bfpack-ttest-equal` (`bfpack/ttest.rs :: ttest_equal_var_bf`).

For two independent groups ($n_1, n_2 \ge 2$, sample means $\bar{x}_1, \bar{x}_2$, sample variances $s_1^2, s_2^2$, sums of squares $S_g = (n_g - 1) s_g^2$) with equal error variance $\sigma^2$, the group-specific minimal training sample fractions are $b_g = (P + K) / (J n_g) = 3 / (2 n_g)$ ($P = 1, K = 2, J = 2$). Letting $s_p^2 = (S_1 + S_2) / (n_1 + n_2 - 2)$ and $S_b = b_1 S_1 + b_2 S_2$:

```math
\begin{aligned}
\delta = \mu_1 - \mu_2 \mid x, y &\sim t_{n_1 + n_2 - 2}\!\left(\bar{x}_1 - \bar{x}_2,\; s_p^2\!\left(\frac{1}{n_1} + \frac{1}{n_2}\right)\right), \\
\delta \mid x^{b_1}, y^{b_2} &\sim t_1\!\left(\mu_0,\; \frac{4}{3} S_b\right),
\qquad
\begin{pmatrix} \mu_1 \\ \mu_2 \end{pmatrix} \mid x^{b_1}, y^{b_2} \sim t_1\!\left(\mu_{0,\mathrm{cell}},\; \frac{2}{3} S_b I_2\right).
\end{aligned}
\tag{3.2}
```

Both 1-column (`difference`) and 2-column (`[group1, group2]`) confirmatory hypotheses are supported and yield algebraically identical Bayes factors for difference constraints.

### 3.3 Two-Sample Unequal-Variance Welch / Behrens–Fisher FBF / AFBF — Eq. `(3.3)`

**Code anchor:** `@method:bfpack-ttest-welch` (`bfpack/ttest.rs :: ttest_welch_bf`).

Under independent group variances $(\sigma_1^2, \sigma_2^2)$ with Jeffreys priors and minimal fractions $b_g = 2 / n_g$, the exact posterior and fractional prior precision distributions are $\tau_g \mid y_g \sim \mathrm{Gamma}((n_g - 1)/2, S_g / 2)$ and $\tau_{b,g} \sim \mathrm{Gamma}(1/2, b_g S_g / 2)$. Integrating over $(\tau_1, \tau_2)$ and $(\tau_{b,1}, \tau_{b,2})$ yields:

```math
\begin{aligned}
\delta \mid x, y &\;\stackrel{d}{=}\; (\bar{x}_1 - \bar{x}_2) + c_1 T_{n_1 - 1} + c_2 T_{n_2 - 1},
& c_g &= \frac{s_g}{\sqrt{n_g}}, \\
\delta \mid x^{b_1}, y^{b_2} &\;\sim\; \mathrm{Cauchy}\!\bigl(\mu_0,\; \gamma_1 + \gamma_2\bigr),
& \gamma_g &= \sqrt{\frac{n_g - 1}{n_g}}\, s_g,
\end{aligned}
\tag{3.3}
```

because the difference of two independent $\mathrm{Cauchy}(0, \gamma_g)$ random variables is closed-form $\mathrm{Cauchy}(0, \gamma_1 + \gamma_2)$. The Behrens–Fisher posterior PDF and CDF are computed deterministically via log-space max-factored 1D convolution quadrature with $u = c_g \tan\theta$ tail maps (`behrens_fisher_log_pdf`, `behrens_fisher_log_cdf`), and exact equal-tailed credible intervals invert the survival function by bisection.

---

## 4. Univariate & Multivariate Normal Linear Models (`BF.lm`, `BF.mvt_test`)

### 4.1 Multi-Group Minimal Training Sample Fractions & Sufficient Statistics — Eq. `(4.1)`

**Code anchor:** `@method:bfpack-lm-bf` (`bfpack/lm.rs :: lm_bf`).

Consider $Y = X B + E$ with design matrix $X \in \mathbb{R}^{N \times K}$, response matrix $Y \in \mathbb{R}^{N \times P}$ ($N > K + P - 1$), and $J \ge 1$ observation groups of sizes $N_1, \dots, N_J$ ($\sum_j N_j = N$). Matching `BFpack::BF.lm` (Mulder & Gu, 2022), group minimal fractions are:

```math
b_j = \frac{P + K}{J N_j} \quad (j = 1, \dots, J),
\qquad
\text{falling back to } b_j = \frac{P + K}{N} \text{ if } \max_j b_j > 1.
```

Let $W_b = \mathrm{diag}(b_{g(1)}, \dots, b_{g(N)})$. Full and fractional OLS estimates and cancellation-free residual sum-of-squares matrices are:

```math
\begin{aligned}
\hat{B} &= (X^\top X)^{-1} X^\top Y,
& S &= (Y - X\hat{B})^\top (Y - X\hat{B}), \\
\hat{B}_b &= (X^\top W_b X)^{-1} X^\top W_b Y,
& S_b &= (Y - X\hat{B}_b)^\top W_b (Y - X\hat{B}_b),
\end{aligned}
\tag{4.1}
```

yielding posterior degrees of freedom $\nu_N = N - K - P + 1$, fractional prior degrees of freedom $\nu_0 = \sum_j b_j N_j - K - P + 1 = 1$, and Kronecker scale matrices $\mathrm{Scale}_N = \frac{1}{\nu_N}(S \otimes (X^\top X)^{-1})$ and $\mathrm{Scale}_0 = S_b \otimes (X^\top W_b X)^{-1}$ in column-major parameter vectorization $\mathrm{vec}(B)$.

### 4.2 Multivariate Student $t$ Conditional Reduction ($P = 1$ or Single-Row/Column) — Eq. `(4.2)`

**Code anchor:** `@method:bfpack-student-measures` (`bfpack/lm.rs :: student_measures`).

For $\theta \sim t_\nu(\mu, S)$ under full-row-rank equality constraints $R_e \theta = b_e$ ($q_e$ rows), let $\mu_e = R_e \mu$, $S_{ee} = R_e S R_e^\top$, and quadratic form $d_e^2 = (b_e - \mu_e)^\top S_{ee}^{-1} (b_e - \mu_e)$. The exact conditional distribution on $\lbrace \theta : R_e\theta = b_e \rbrace$ is Multivariate Student $t$ with $\nu_{\mid e} = \nu + q_e$ degrees of freedom:

```math
\begin{aligned}
\mu_{\theta \mid e} &= \mu + S R_e^\top S_{ee}^{-1} (b_e - \mu_e), \\
S_{\theta \mid e} &= \frac{\nu + d_e^2}{\nu + q_e}\bigl(S - S R_e^\top S_{ee}^{-1} R_e S\bigr), \\
\theta \mid (R_e\theta = b_e) &= \mu_{\theta \mid e} + N_e \psi,
\qquad
\psi \sim t_{\nu + q_e}\!\bigl(0,\; N_e^\top S_{\theta \mid e} N_e\bigr),
\end{aligned}
\tag{4.2}
```

where $N_e$ is an SVD orthonormal basis of $\ker(R_e)$, avoiding `BF.lm.R`'s 5-digit rounding of projection matrices.

### 4.3 Matrix-Student $t$ Decomposition ($P \ge 2$) — Eq. `(4.3)`

**Code anchor:** `@method:bfpack-matrix-student-measures` (`bfpack/lm.rs :: matrix_student_measures`).

When $P \ge 2$ (`BF.mvt_test`, MANOVA, multivariate regression):

- **Single predictor row $k_1$** (e.g., all `mvt_test` hypotheses across $P$ outcomes): $B_{k_1, \cdot} \sim t_\nu\bigl(M_{k_1, \cdot}, \frac{[(X^\top X)^{-1}]_{k_1, k_1}}{\nu} S\bigr)$ — evaluated analytically via Eq. `(4.2)`.
- **Single outcome column $p_1$**: $B_{\cdot, p_1} \sim t_\nu\bigl(M_{\cdot, p_1}, \frac{S_{p_1, p_1}}{\nu} (X^\top X)^{-1}\bigr)$ — evaluated analytically via Eq. `(4.2)`.
- **Cross-row and cross-column constraints**: Draws $\Sigma^{(s)} \sim \mathcal{W}_P^{-1}(\nu + P - 1, S)$ via Bartlett Cholesky (`@method:rel-inv-wishart`) in parallel across Rayon threads. Conditional on $\Sigma^{(s)}$, $\mathrm{vec}(B) \mid \Sigma^{(s)} \sim \mathcal{N}_{KP}(\mathrm{vec}(M), \Sigma^{(s)} \otimes (X^\top X)^{-1})$, and mixed equality/inequality probabilities use the exact Bayes-rule importance-weighted ratio in log-space:

```math
P(R_i \mathrm{vec}(B) > b_i \mid R_e \mathrm{vec}(B) = b_e)
= \frac{\mathbb{E}_{\Sigma}\!\bigl[\phi(b_e \mid R_e \mathrm{vec}(M), \Sigma_{ee})\, P(R_i \mathrm{vec}(B) > b_i \mid R_e \mathrm{vec}(B) = b_e, \Sigma)\bigr]}
       {\mathbb{E}_{\Sigma}\!\bigl[\phi(b_e \mid R_e \mathrm{vec}(M), \Sigma_{ee})\bigr]}.
\tag{4.3}
```

---

## 5. Group-Variance Equality & Order FBF / AFBF (`BF.bartlett_htest`)

### 5.1 Exact Equality-Partition Marginal Likelihoods — Eq. `(5.1)`

**Code anchor:** `@method:bfpack-var-bf` (`bfpack/variances.rs :: var_bf`).

For $J \ge 2$ independent normal groups with sample variances $s_j^2 > 0$, sample sizes $n_j \ge 2$, and minimal fractions $b_j = 2 / n_j$ (Böing-Messing et al., 2017), pairwise equality constraints partition $\lbrace 1, \dots, J \rbrace$ into $K \le J$ equivalence classes $C_1, \dots, C_K$ of sizes $J_k = \lvert C_k \rvert$. With class sufficient statistics $\mathrm{df}_k = \sum_{j \in C_k} n_j - J_k$, $\mathrm{df}_{b,k} = \sum_{j \in C_k} b_j n_j - J_k = J_k$, $\mathrm{SS}_k = \sum_{j \in C_k} (n_j - 1) s_j^2$, and $\mathrm{SS}_{b,k} = \sum_{j \in C_k} b_j (n_j - 1) s_j^2$, the exact log marginal likelihood of the equality partition $H_E$ is:

```math
\ln m_E = -\frac{1}{2}\sum_{j=1}^{J}(1 - b_j)n_j \ln\pi + \frac{1}{2}\sum_{j=1}^{J}\ln b_j
+ \sum_{k=1}^{K}\left[\ln\Gamma\!\left(\frac{\mathrm{df}_k}{2}\right) - \ln\Gamma\!\left(\frac{\mathrm{df}_{b,k}}{2}\right) - \frac{\mathrm{df}_k}{2}\ln\mathrm{SS}_k + \frac{\mathrm{df}_{b,k}}{2}\ln\mathrm{SS}_{b,k}\right].
\tag{5.1}
```

The homogeneity-of-variances exploratory Bayes factor is $\ln \mathrm{BF}_{0u} = \ln m_{\lbrace 1,\dots,J\rbrace} - \ln m_{\lbrace 1\rbrace,\dots,\lbrace J\rbrace}$, and unconstrained marginal posteriors satisfy $\sigma_j^{-2} \mid y_j \sim \mathrm{Gamma}((n_j - 1)/2, (n_j - 1)s_j^2 / 2)$.

### 5.2 Order Constraints on Group Variances — Eq. `(5.2)`

**Code anchor:** `@method:bfpack-var-bf` (`bfpack/variances.rs :: var_bf`).

Conditional on the equality partition $H_E$, posterior class variances are independent $\tilde{\sigma}_k^2 \sim \mathrm{SS}_k / \chi^2_{\mathrm{df}_k}$, while fractional prior class variances follow $\tilde{\sigma}_k^2 \sim \mathrm{df}_{b,k} / \chi^2_{\mathrm{df}_{b,k}}$ under `AFBF` (Böing-Messing et al., 2017) or $\mathrm{SS}_{b,k} / \chi^2_{\mathrm{df}_{b,k}}$ under `FBF`. For any single pairwise order constraint $\tilde{\sigma}_a^2 > \tilde{\sigma}_b^2$, `jaspBayesCore` evaluates the exact closed-form regularized incomplete Beta CDF:

```math
P\!\left(\frac{S_a}{\chi^2_{\nu_a}} > \frac{S_b}{\chi^2_{\nu_b}}\right)
= P\!\left(\frac{\chi^2_{\nu_a}}{\chi^2_{\nu_a} + \chi^2_{\nu_b}} < \frac{S_a}{S_a + S_b}\right)
= I_{\frac{S_a}{S_a + S_b}}\!\left(\frac{\nu_a}{2},\; \frac{\nu_b}{2}\right).
\tag{5.2}
```

Hypotheses with two or more order inequalities use deterministic inverse-chi-square sampling. Both upstream `BF.var.R` complement bugs (inverted `numO == length(RrE1)` check and spurious `/ n` in the posterior rate) are fixed.

---

## 6. Joint Uniform Correlation Prior & Mixed Continuous/Ordinal Correlation Gibbs (`cor_test`, `BF.cor_test`)

### 6.1 Joe (2006) Joint Uniform $\mathrm{LKJ}(\eta = 1)$ Correlation Prior — Eq. `(6.1)`

**Code anchor:** `@method:bfpack-lkj-prior` (`bfpack/cor_test.rs :: draw_lkj_uniform_prior`).

To sample uniformly from the space of $P \times P$ positive-definite correlation matrices ($p(R) \propto 1$, i.e. $\mathrm{LKJ}(\eta = 1)$), `draw_lkj_uniform_prior` implements Joe's (2006) partial-correlation vine recursion (`bct_prior.f90::draw_ju`) with Cholesky triangular solves:

```math
\begin{aligned}
r_{i, i+1} &= 2 U_{i, i+1} - 1,
\qquad U_{i, i+1} \sim \mathrm{Beta}\!\left(\frac{P}{2},\; \frac{P}{2}\right), \\
r_{i_1, i_2 \mid (i_1+1):(i_2-1)} &= 2 U - 1,
\qquad U \sim \mathrm{Beta}\!\left(\frac{P + 1 - k}{2},\; \frac{P + 1 - k}{2}\right) \quad (k = i_2 - i_1 \ge 2), \\
R_{i_1, i_2} &= a_1^\top a_2 + \sqrt{(1 - \lVert a_1 \rVert_2^2)(1 - \lVert a_2 \rVert_2^2)}\; r_{i_1, i_2 \mid \mathrm{mid}},
\end{aligned}
\tag{6.1}
```

where $R_{\mathrm{mid}} = L L^\top$ and $L a_1 = v_1$, $L a_2 = v_2$. Every marginal entry has exact variance $\mathrm{Var}(\rho_{ij}) = \frac{1}{P + 1}$, and its Fisher $z$ transform $z = \mathrm{atanh}(\rho) = \frac{1}{2}\ln\frac{1 + \rho}{1 - \rho}$ has exact variance $\mathrm{Var}(z) = \frac{1}{2}\psi_1(P / 2)$ (trigamma function). Matching `BFpack 1.6.0`, the marginal Fisher $z$ prior is approximated by $t_{\nu_P}(0, \sigma_P^2)$ from the precomputed `Fcor` table for $P \in [2, 40]$ (with linear $\nu_P = 2.944494 P + 1.864901$ for $P > 20$) and via moment-matched `draw_lkj_uniform_prior` for $P > 40$.

### 6.2 Cholesky Hyperspherical $\mathrm{LKJ}(\eta = 1)$ Slice Sampler — Eq. `(6.2)`

**Code anchor:** `@method:bfpack-lkj-slice` (`bfpack/cor_test.rs :: slice_update_corr_lkj`).

Matching `bct_mixedordinal.f90::corr_slice_mod`, correlation matrices $C = L L^\top$ are parameterized by unconstrained vectors $y \in \mathbb{R}^{P(P-1)/2}$ via $z_{ij} = \tanh(y_{\mathrm{idx}})$, $L_{ij} = z_{ij}\prod_{m < j} \sqrt{1 - z_{im}^2}$, and $L_{ii} = \prod_{m < i}\sqrt{1 - z_{im}^2}$. Using cancellation-free $\ln(1 - z^2) = 2(\ln 2 - \lvert y \rvert - \ln(1 + e^{-2\lvert y \rvert}))$ and direct triangular solves on $L(y)$ against standardized residual sum-of-squares $S_z = D_\sigma^{-1} E D_\sigma^{-1}$, each coordinate $y_k$ is updated by stepping-out and shrinkage slice sampling on:

```math
\ln p(y \mid S_z)
= -\frac{N_g}{2}\ln\lvert C \rvert - \frac{1}{2}\mathrm{tr}(C^{-1} S_z) + (\eta - 1)\ln\lvert C \rvert
  + \sum_{i=1}^{P-1} \sum_{j=0}^{i-1} \left(1 + \frac{P - j - 2}{2}\right)\ln\bigl(\mathrm{sech}^2(y_{ij})\bigr).
\tag{6.2}
```

### 6.3 Mixed Continuous/Ordinal Gibbs Sampler & `BF.cor_test` — Eq. `(6.3)`

**Code anchor:** `@method:bfpack-cor-gibbs` (`bfpack/cor_test.rs :: cor_test_bf`).

Across $G \ge 1$ groups and $C_{\mathrm{chain}} = 3$ parallel Rayon chains, each Gibbs sweep updates:

1. **Ordinal latent responses & thresholds (Albert & Chib, 1993):** Using $\Omega = D_\sigma^{-1} C^{-1} D_\sigma^{-1}$ in $O(N_g P^2)$ time, draws $W_{i,p} \mid W_{i,-p} \sim \mathcal{TN}(\mu_{i,p} - \Omega_{pp}^{-1}\sum_{q \ne p}\Omega_{pq}(W_{i,q} - \mu_{i,q}), \Omega_{pp}^{-1}; \alpha_{Y_{i,p}-1}, \alpha_{Y_{i,p}})$ via `sample_trunc_norm_exact`, followed by $\alpha_c \sim \mathrm{Uniform}(\max_{Y=c} W, \min_{Y=c+1} W)$ for free thresholds $c = 2, \dots, C_{g,p} - 1$ ($\alpha_1 = 0$ fixed, $\sigma_p = 1$ fixed).
2. **Regression coefficients $B_g$:** Exact matrix-normal conjugate draw $B_g = \hat{B}(W_g) + L_{(X^\top X)^{-1}} Z L_\Sigma^\top$.
3. **Correlation matrix $C_g$:** Full LKJ($\eta = 1$) slice sweep via Eq. `(6.2)`.
4. **Continuous standard deviations $\sigma_p$:** Random-walk Metropolis–Hastings with acceptance log-ratio $(-N_g + 1)\Delta\ln\sigma_p - \frac{1}{2}a_p \Delta(\sigma_p^{-2}) - b_p \Delta(\sigma_p^{-1})$.
5. **Ordinal parameter expansion (Liu & Sabatti, 2000):** Exact detailed-balance multiplicative move $(B_p, \alpha_{2..C-1,p}, W_p) \mapsto e^\epsilon(B_p, \alpha_{2..C-1,p}, W_p)$ with $\epsilon \sim \mathcal{N}(0, 0.1^2)$ and log acceptance ratio:

```math
\ln R_{\mathrm{LS}} = (K + C_{g,p} - 2 + N_g)\epsilon - \frac{1}{2}\Omega_{pp} E_{pp}(e^{2\epsilon} - 1) - \left(\sum_{q \ne p} \Omega_{pq} E_{pq}\right)(e^\epsilon - 1).
\tag{6.3}
```

Post-burnin correlation draws are Fisher $z$ transformed to compute multi-chain Gelman–Rubin $\hat{R}$, median vector $\hat{z}$, and block-diagonal MLE covariance $\hat{\Sigma}_z$. Exploratory tests (`=0`, `<0`, `>0`), per-group joint-zero Bartlett tests (using the corrected prior scale $\sigma_P^2 I_M$ rather than `BFpack 1.6.0`'s `nu_P^2 * I_M`), and confirmatory hypotheses (with RHS constants Fisher $z$ transformed) compare the Gaussian posterior $\mathcal{N}(\hat{z}, \hat{\Sigma}_z)$ (`@method:bfpack-gaussian-measures`) against the multivariate Student $t$ prior $t_{\nu_P}(0, \sigma_P^2 I)$ (`@method:bfpack-student-measures`).

---

## 7. Master Traceability Table

| Eq. | Mathematical Quantity | `@method:` Anchor | Rust Function | Verification Test (`verify_14_bfpack.py`) | Max Observed Error vs. Oracle |
|---|---|---|---|---|---|
| `(0.2)` | Interval collapsing & common boundary $\mu_0 = R_{\mathrm{stack}}^+ r_{\mathrm{stack}}$ | `@method:bfpack-rref-boundary` | `constraints::compute_common_boundary` | `3D AAFBF` & `ANOVA 3-grp` + unit tests | `0.00e+00` |
| `(0.3)` | Rank decomposition `mrank` for dependent inequalities | `@method:bfpack-mrank` | `constraints::mrank_decompose` | `2D triangle forc Gibbs` + unit tests | Exact rank reduction |
| `(1.2)` | Exact 2D bivariate normal quadrature | `@method:bfpack-bvn-exact` | `orthant::bvn_upper_prob` | 3 BVN cases (moderate & $\lvert\rho\rvert \ge 0.96$) | `2.78e-17` |
| `(1.2)` | Exact 2D bivariate Student $t$ Plackett quadrature | `@method:bfpack-bvt-exact` | `orthant::bvt_upper_prob` | `ANOVA 3-grp AFBF H2` (`fit>`, `complex>`) | `3.33e-16` |
| `(1.3)` | Genz separation-of-variables RQMC ($m \ge 3$) | `@method:bfpack-genz-sov-rqmc` | `orthant::mvn_box_prob_rqmc` | `3D orthant Genz RQMC` | `1.07e-05` |
| `(1.4)` | `Bain.f90::forc` sequential truncated-MVN Gibbs | `@method:bfpack-forc-gibbs` | `orthant::mvn_forc_gibbs_prob` | `2D triangle forc Gibbs` | `2.74e-04` |
| `(2.1)` | Gaussian conditional equality/inequality measures | `@method:bfpack-gaussian-measures` | `gaussian::gaussian_measures` | `3D AAFBF H1/H2` vs. `mpmath` + R `bain` | `1.11e-16` |
| `(2.2)` | Gaussian AAFBF engine (`BF.default`, `BF.glm`, `BF.polr`) | `@method:bfpack-gaussian-bf` | `gaussian::gaussian_bf` | `3D AAFBF` + complement vs. `mpmath` + R `bain` | `0.00e+00` |
| `(3.1)`–`(3.2)` | 1-sample, paired & 2-sample equal-var Student $t$ FBF/AFBF | `@method:bfpack-ttest-equal` | `ttest::ttest_equal_var_bf` | `1-sample AFBF/FBF`, `2-sample equal AFBF` | `4.34e-19` |
| `(3.3)` | 2-sample Welch Behrens–Fisher convolution + Cauchy prior | `@method:bfpack-ttest-welch` | `ttest::ttest_welch_bf` | `2-sample Welch AFBF/FBF` | `3.69e-18` |
| `(4.2)` | Exact Multivariate Student $t$ conditional measures | `@method:bfpack-student-measures` | `lm::student_measures` | `ANOVA 3-grp` & `mvt_test P=2` | `1.78e-15` |
| `(4.3)` | Matrix-Student $t$ single-row/col & IW Rao–Blackwellization | `@method:bfpack-matrix-student-measures` | `lm::matrix_student_measures` | `mvt_test P=2 AFBF` + cross-row/col unit test | `3.82e-18` |
| `(4.1)` | Univariate & multivariate normal linear model FBF/AFBF | `@method:bfpack-lm-bf` | `lm::lm_bf` | `ANOVA 3-grp` & `mvt_test P=2` | `3.00e-15` |
| `(5.1)`–`(5.2)` | Group-variance partition marginal likelihoods & Beta order CDF | `@method:bfpack-var-bf` | `variances::var_bf` | `Var 3-grp homogeneity`, `v1=v2 > v3`, `v1>v2>v3` | `1.02e-12` (exact), `1.03e-03` (MC) |
| `(6.1)` | Joe (2006) $\mathrm{LKJ}(\eta = 1)$ vine correlation prior | `@method:bfpack-lkj-prior` | `cor_test::draw_lkj_uniform_prior` | `LKJ(1) P=2` & `P=4` moments vs. `mpmath` | `5.78e-03` (MC) |
| `(6.2)` | Cholesky hyperspherical $\mathrm{LKJ}(\eta = 1)$ slice sampler | `@method:bfpack-lkj-slice` | `cor_test::slice_update_corr_lkj` | `Mixed 3-var Gibbs` recovery & `Rhat` | `Rhat < 1.08` |
| `(6.3)` | Mixed continuous/ordinal correlation Gibbs & `BF.cor_test` | `@method:bfpack-cor-gibbs` | `cor_test::cor_test_bf` | `Mixed 3-var Gibbs` (polyserial, biserial, polychoric) | Finite-sample recovery + `Rhat < 1.08` |

---

## 8. Verified Numerical Checkpoints

Exact verbatim output from `docs/methods/verify/verify_14_bfpack.py` (**39/39 checks PASSED in 4.87 s**, 50-digit `mpmath` + live R `bain 0.2.11` oracle ON):

| Eq. | Case | Quantity | `mpmath` / Oracle | `jaspBayesCore` | Abs. Error | R `bain` | Status |
|---|---|---|---|---|---:|---|---|
| `(1.1)` | 1D box N(1.5, 0.25) | `P(0 < X < 2.5)` | `0.97589997002` | `0.97589997002` | `0.00e+00` | `—` | PASS |
| `(1.2)` | 2D BVN (0.7,-0.4,0.6) | `P(Z1>h, Z2>k)` | `0.221959769516` | `0.221959769516` | `0.00e+00` | `—` | PASS |
| `(1.2)` | 2D BVN high +0.97 | `P(Z1>h, Z2>k)` | `0.207625212212` | `0.207625212212` | `2.78e-17` | `—` | PASS |
| `(1.2)` | 2D BVN high -0.96 | `P(Z1>h, Z2>k)` | `0.0263060774617` | `0.0263060774617` | `1.73e-17` | `—` | PASS |
| `(1.3)` | 3D orthant Genz RQMC | `P(Z > 0)` | `0.158443549874` | `0.158454271078` | `1.07e-05` | `—` | PASS |
| `(1.4)` | 2D triangle forc Gibbs | `P(x>0,y>0,x+y<2)` | `0.17753615661` | `0.1772625` | `2.74e-04` | `—` | PASS |
| `(2.1)` | 3D AAFBF H1 (a=b & a>c) | `fit=` | `0.64199807033` | `0.64199807033` | `1.11e-16` | `0.64199807033` | PASS |
| `(2.1)` | 3D AAFBF H1 (a=b & a>c) | `complex=` | `0.137648163935` | `0.137648163935` | `0.00e+00` | `0.137648163935` | PASS |
| `(2.1)` | 3D AAFBF H1 (a=b & a>c) | `fit>` | `0.939973752676` | `0.939973752676` | `0.00e+00` | `0.939973752676` | PASS |
| `(2.1)` | 3D AAFBF H1 (a=b & a>c) | `BF_1u` | `8.76817122912` | `8.76817122912` | `0.00e+00` | `8.76817122912` | PASS |
| `(2.2)` | 3D AAFBF H2 (a>b>c) | `fit>` | `0.617636642374` | `0.617636642374` | `0.00e+00` | `0.622109020248` | PASS |
| `(2.2)` | 3D AAFBF H2 (a>b>c) | `complex>` | `0.190109596445` | `0.190109596445` | `0.00e+00` | `0.191771696999` | PASS |
| `(2.2)` | 3D AAFBF H2 (a>b>c) | `BF_2u` | `3.24884516049` | `3.24884516049` | `0.00e+00` | `3.24400852672` | PASS |
| `(2.2)` | 3D AAFBF complement | `BF_cu` | `0.472117407426` | `0.472117407426` | `0.00e+00` | `—` | PASS |
| `(3.1)` | 1-sample AFBF (mu=2) | `BF(=mu vs u)` | `0.000501654902681` | `0.000501654902681` | `2.17e-19` | `—` | PASS |
| `(3.1)` | 1-sample AFBF (mu=2) | `BF(>mu vs u)` | `1.99990694579` | `1.99990694579` | `0.00e+00` | `—` | PASS |
| `(3.1)` | 1-sample FBF (mu=2) | `BF(=mu vs u)` | `0.00297134057742` | `0.00297134057742` | `4.34e-19` | `—` | PASS |
| `(3.2)` | 2-sample equal AFBF | `BF(=0 vs u)` | `7.42064227696e-05` | `7.42064227696e-05` | `2.03e-19` | `—` | PASS |
| `(3.3)` | 2-sample Welch AFBF | `BF(=0 vs u)` | `0.00023099349578` | `0.00023099349578` | `1.14e-18` | `—` | PASS |
| `(3.3)` | 2-sample Welch AFBF | `BF(<0 vs u)` | `2.03848684472e-05` | `2.03848684472e-05` | `5.42e-20` | `—` | PASS |
| `(3.3)` | 2-sample Welch FBF | `BF(=0 vs u)` | `0.000696490355736` | `0.000696490355736` | `3.69e-18` | `—` | PASS |
| `(4.1)` | ANOVA 3-grp AFBF H1 | `BF(m1=m2=m3 vs u)` | `0.655688340286` | `0.655688340286` | `3.00e-15` | `—` | PASS |
| `(4.2)` | ANOVA 3-grp AFBF H2 | `fit> (exact 2D BVT)` | `0.842814859693` | `0.842814859693` | `3.33e-16` | `—` | PASS |
| `(4.2)` | ANOVA 3-grp AFBF H2 | `complex> (1/6)` | `0.166666666667` | `0.166666666667` | `2.78e-17` | `—` | PASS |
| `(4.2)` | ANOVA 3-grp AFBF H2 | `BF(m1>m2>m3 vs u)` | `5.05688915816` | `5.05688915816` | `1.78e-15` | `—` | PASS |
| `(4.3)` | mvt_test P=2 AFBF | `BF(m1=m2=0 vs u)` | `8.2595285229e-05` | `8.2595285229e-05` | `3.82e-18` | `—` | PASS |
| `(5.1)` | Var 3-grp homogeneity | `BF(v1=v2=v3 vs u)` | `1.34598820473` | `1.34598820473` | `9.95e-14` | `—` | PASS |
| `(5.2)` | Var v1=v2 > v3 AFBF | `fit> (exact Beta)` | `0.993573764924` | `0.993573764924` | `0.00e+00` | `—` | PASS |
| `(5.2)` | Var v1=v2 > v3 AFBF | `complex> (exact Beta)` | `0.42264973081` | `0.42264973081` | `1.28e-15` | `—` | PASS |
| `(5.2)` | Var v1=v2 > v3 AFBF | `BF_2u` | `12.3289962599` | `12.3289962599` | `1.02e-12` | `—` | PASS |
| `(5.2)` | Var v1>v2>v3 AFBF | `complex> (1/6 sym)` | `0.166666666667` | `0.1656375` | `1.03e-03` | `—` | PASS |
| `(6.1)` | LKJ(1) P=2 draw_ju | `Var(rho) = 1/3` | `0.333333333333` | `0.331588029496` | `1.75e-03` | `—` | PASS |
| `(6.1)` | LKJ(1) P=2 draw_ju | `Var(z) = psi_1(1)/2` | `0.822467033424` | `0.816690780174` | `5.78e-03` | `—` | PASS |
| `(6.1)` | LKJ(1) P=4 draw_ju | `Var(rho) = 1/5` | `0.2` | `0.19964773107` | `3.52e-04` | `—` | PASS |
| `(6.1)` | LKJ(1) P=4 draw_ju | `Var(z) = psi_1(2)/2` | `0.322467033424` | `0.322961301808` | `4.94e-04` | `—` | PASS |
| `(6.3)` | Mixed 3-var Gibbs | `polyserial r(1,0)` | `0.65` | `0.698414640087` | `4.84e-02` | `—` | PASS |
| `(6.3)` | Mixed 3-var Gibbs | `biserial r(2,0)` | `0.3` | `0.374467154068` | `7.45e-02` | `—` | PASS |
| `(6.3)` | Mixed 3-var Gibbs | `polychoric r(2,1)` | `0.5` | `0.522826597098` | `2.28e-02` | `—` | PASS |
| `(6.3)` | Mixed 3-var Gibbs | `max Rhat < 1.08` | `1` | `1` | `0.00e+00` | `—` | PASS |

---

## 9. Known Differences vs. Reference R Packages (`BFpack 1.6.0` & `bain 0.2.11`)

| Topic | Reference R Implementation | `jaspBayesCore` (`bfpack/`) | Impact & Rationale |
|---|---|---|---|
| **Welch two-sample t-test (`var_equal = false`)** | `BFpack 1.6.0` (`BF.ttest.R`) draws `1e6` Monte Carlo Gamma/Normal pairs for both posterior and prior, incurring MC noise and tail underflow to `0` at large $\lvert t \rvert$. | Exact 1D Behrens–Fisher convolution quadrature for the posterior and exact closed-form $\mathrm{Cauchy}(\mu_0, \gamma_1 + \gamma_2)$ for the fractional prior (Eq. `(3.3)`). | Matches `BFpack` to MC precision (~3–4 digits) in the bulk while providing deterministic 13+ digit accuracy and zero tail underflow. |
| **Gaussian CrI coverage probability** | `BFpack 1.6.0` (`BF.gaussian.R`, lines 104–105) hardcodes `qnorm(0.025)` / `qnorm(0.975)` regardless of `cov.prob` and rounds `PHP_confirmatory` to 3 decimals. | Uses exact `norm_ppf((1 +/- cov_prob) / 2)` for all `cov_prob` and returns full `f64` precision PHPs. | Identical at default `cov_prob = 0.95`; fixes non-95 percent intervals and avoids premature PHP rounding. |
| **Bivariate Student $t$ non-integer $\nu$** | `mvtnorm::pmvt` rounds `df` to an integer. | Eq. `(1.2)` integrated Plackett quadrature is exact for all real $\nu > 0$. | Eliminates rounding error for non-integer `Fcor` degrees of freedom (e.g., $\nu_2 = 7.774$). |
| **Group-variance complement & single pairwise order** | `BFpack 1.6.0` (`BF.var.R`) uses `1e5` MC draws for single pairwise orders, inverts `numO == length(RrE1)` in `inversegamma_prob_Hc`, and divides posterior scale by `n`. | Exact Beta CDF Eq. `(5.2)` for single pairwise orders, corrected `numO == 0` unconstrained-complement check, and exact $(n_j - 1) s_j^2 / 2$ posterior rate. | Exact 15-digit accuracy for single pairwise variance orders and bug-free complements for unbalanced groups. |
| **`BF_Bartlett` joint-zero correlation test** | `BFpack 1.6.0` (`BF.cortest.R`, line 86) passes `approx_studt[1]^2 * I` (`df^2`) instead of `approx_studt[2]^2 * I` (`sigma^2`) to `dmvt`. | Uses the mathematically correct `prior_scale^2 * I` so for $P = 2$ `BF_Bartlett` equals the single-correlation exploratory `BF0u` identically. | Fixes a large prior-scale discrepancy in `BF_Bartlett` while keeping all other `BF.cor_test` quantities identical. |
| **Ordinal Liu–Sabatti parameter expansion** | `BFpack 1.6.0` (`bct_mixedordinal.f90`) keeps `gLiuSab_curr` stateful across sweeps instead of resetting the group-move origin to `1` per sweep, and caps ordinal variables at 11 categories. | Exact detailed-balance multiplicative log-normal move Eq. `(6.3)` centered at `g = 1` per sweep, supporting arbitrary category counts $C \ge 2$, with $O(N_g P^2)$ precision-matrix conditionals and exact tail-safe truncated normals. | Preserves exact posterior target invariance, accelerates ordinal sampling, and removes the 11-category cap. |
| **Matrix-Student $t$ mixed equality & inequality** | `BFpack 1.6.0` (`BF.lm.R`) averages conditional `pmvnorm` unweighted over prior/posterior Inverse-Wishart draws $\Sigma^{(s)}$. | Uses exact Bayes-rule importance weighting by $\phi(b_e \mid R_e \mathrm{vec}(M), \Sigma_{ee}^{(s)})$ in log-space (Eq. `(4.3)`). | Exact conditional probability under Matrix-Student $t$ for cross-row/cross-column mixed constraints. |

---

## 10. Primary References

- Albert, J. H., & Chib, S. (1993). Bayesian analysis of binary and polychotomous response data. *Journal of the American Statistical Association*, 88(422), 669–679.
- Böing-Messing, F., van Assen, M. A. L. M., Hofman, A. D., Hoijtink, H., & Mulder, J. (2017). Bayesian evaluation of constrained hypotheses on variances of multiple independent groups. *Psychological Methods*, 22(2), 262–287.
- Drezner, Z., & Wesolowsky, G. O. (1990). On the computation of the bivariate normal integral. *Journal of Statistical Computation and Simulation*, 35(1–2), 101–107.
- Genz, A. (1992). Numerical computation of multivariate normal probabilities. *Journal of Computational and Graphical Statistics*, 1(2), 141–149.
- Genz, A., & Bretz, F. (2002). Comparison of methods for the computation of multivariate $t$ probabilities. *Journal of Computational and Graphical Statistics*, 11(4), 950–971.
- Genz, A. (2004). Numerical computation of rectangular bivariate and trivariate normal and $t$ probabilities. *Statistics and Computing*, 14(3), 251–260.
- Gu, X., Mulder, J., & Hoijtink, H. (2018). Approximated adjusted fractional Bayes factors: A general method for testing informative hypotheses. *British Journal of Mathematical and Statistical Psychology*, 71(2), 229–261.
- Hoijtink, H., Mulder, J., van Lissa, C., & Gu, X. (2019). A tutorial on testing hypotheses using the Bayes factor. *Psychological Methods*, 24(5), 539–556.
- Joe, H. (2006). Generating random correlation matrices based on partial correlations. *Journal of Multivariate Analysis*, 97(10), 2177–2189.
- Lewandowski, D., Kurowicka, D., & Joe, H. (2009). Generating random correlation matrices based on vines and extended onion method. *Journal of Multivariate Analysis*, 100(9), 1989–2001.
- Liu, J. S., & Sabatti, C. (2000). Generalized Gibbs sampler and multigrid Monte Carlo for Bayesian computation. *Biometrika*, 87(2), 353–369.
- Mulder, J. (2014). Prior adjusted default Bayes factors for testing (in)equality constrained hypotheses. *Computational Statistics & Data Analysis*, 71, 448–463.
- Mulder, J., & Gelissen, J. P. (2023). Bayes factor testing of equality and order constraints on measures of association in social research. *Journal of Applied Statistics*, 50(2), 315–351.
- Mulder, J., & Gu, X. (2022). Bayesian testing of scientific expectations under multivariate normal linear models. *Multivariate Behavioral Research*, 57(5), 767–783.
- Mulder, J., Williams, D. R., Gu, X., Tomarken, A., Böing-Messing, F., Olsson-Collentine, A., Meijerink, M., Menke, J., Fox, J.-P., Rosseel, Y., Wagenmakers, E.-J., Hoijtink, H., & van Lissa, C. (2021). BFpack: Flexible Bayes factor testing of scientific theories in R. *Journal of Statistical Software*, 100(18), 1–63.
- O'Hagan, A. (1995). Fractional Bayes factors for model comparison. *Journal of the Royal Statistical Society: Series B*, 57(1), 99–138.
