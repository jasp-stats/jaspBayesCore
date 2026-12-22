# Chapter 08 — Numerical Methods, Quadrature, RQMC & Special Functions

| Field | Value |
|---|---|
| **Engine Module** | `crates/jaspbayes-core/src/math/{mod,quad,qmc,special}.rs` |
| **Reference Implementations** | `QUADPACK` (`dqk15`, `dqags`, `dqagi`), `R stats::integrate`, `Rmath` (`dt`, `pnorm`, `qnorm`, `pbeta`, `qbeta`), `BayesFactor 0.9.12-4.8`, `statrs 0.18` |
| **Verification Probe & Script** | [`examples/verify_math_probe.rs`](../../crates/jaspbayes-core/examples/verify_math_probe.rs) + [`verify/verify_08_numerical_methods.py`](verify/verify_08_numerical_methods.py) (50-digit `mpmath` + `Rmath`/`stats`) |
| **Anchor Validator** | [`check_method_tags.py`](check_method_tags.py) (`17/17` `num-*` & `special-*` `@method:` anchors) |
| **Cross-Referenced Chapters** | [Chapter 01 — Bayesian T-Tests](01-ttests.md) (`log_dnct`), [Chapter 03 — Bayesian ANOVA & LM](03-anova-lm.md) (RQMC multi-g integration) |
| **Statistical Review** | *Drafted & machine-verified — awaiting expert sign-off* |

---

## 0. Shared Log-Space Helpers & Error Conventions

All Bayesian marginal likelihoods, posterior model probabilities, and tail quantiles in `jaspBayesCore` operate in log-space over IEEE-754 `f64` ($\epsilon_{\mathrm{mach}} = 2^{-52} \approx 2.22 \times 10^{-16}$, underflow exponent $\ln(2^{-1074}) \approx -744.44$) so integrands with peak height $-2000$ or tail probabilities below $10^{-300}$ never underflow or suffer catastrophic cancellation. Two foundational helpers in `math/special.rs` underpin every formula below:

### 0.1 Cancellation-Free $\ln(1 + u) - u$ (`log1p_minus_x`) — Eq. `(0.1)`

For $|u| < 0.1$, direct subtraction $\mathrm{ln1p}(u) - u$ cancels the leading $O(u)$ term; `log1p_minus_x` evaluates the 9-term Horner-nested Maclaurin series (remainder $\le |u|^{11}/11 < 9.1 \times 10^{-13}$ at $|u| = 0.1$, $< 10^{-16}$ for $|u| \le 0.04$), switching to `u.ln_1p() - u` for $|u| \ge 0.1$:

```math
\mathrm{log1p\_minus\_x}(u) = \ln(1 + u) - u =
\begin{cases}
-u^2 \displaystyle\sum_{k=0}^{8} \frac{(-u)^k}{k + 2}, & |u| < 0.1, \\[10pt]
\mathrm{ln1p}(u) - u, & |u| \ge 0.1.
\end{cases}
\tag{0.1}
```

### 0.2 Peak-Shifted `log_add_exp` & `logsumexp` — Eq. `(0.2)`

Binary and vector log-space sums shift by $M = \max_i x_i$ before exponentiation, handling empty inputs ($-\infty$), `NaN` propagation, and $+\infty$/$-\infty$ boundaries explicitly:

```math
\mathrm{log\_add\_exp}(a, b) = M + \mathrm{ln1p}\!\left(e^{\min(a,b) - M}\right),
\qquad
\mathrm{logsumexp}(x_1,\dots,x_n) = M + \ln \sum_{i=1}^{n} e^{x_i - M},
\qquad
M = \max_i x_i.
\tag{0.2}
```

---

## 1. Adaptive Gauss–Kronrod & Log-Space Quadrature (`math/quad.rs`)

### 1.1 15-Point Gauss–Kronrod Rule (`gk15_rule`, `gk15_rule_pair`) — Eq. `(1.1)`

Every finite panel $[a, b]$ is evaluated by the symmetric 15-point Gauss–Kronrod rule (G7-K15, Piessens et al., 1983, `QUADPACK` `dqk15`) with midpoint $c = \frac{1}{2}(a + b)$, half-length $h = \frac{1}{2}(b - a)$, 8 non-negative abscissae $x_0 > x_1 > \dots > x_6 > x_7 = 0$ stored in `XGK` to 33 decimal digits, 15-point Kronrod weights `WGK`, and embedded 7-point Gauss–Legendre weights `WG` placed on odd indices $j \in \lbrace 1, 3, 5\rbrace$ plus center $j = 7$:

```math
I_K = h \left[w_7^K f(c) + \sum_{j=0}^{6} w_j^K \bigl(f(c - h x_j) + f(c + h x_j)\bigr)\right],
\qquad
I_G = h \left[w_3^G f(c) + \sum_{m=0}^{2} w_m^G \bigl(f(c - h x_{2m+1}) + f(c + h x_{2m+1})\bigr)\right],
\qquad
E = \lvert I_K - I_G \rvert.
\tag{1.1}
```

`gk15_rule` executes with zero heap allocations and is exact for polynomials up to degree 23 ($I_K$) and degree 13 ($I_G$). The companion kernel `gk15_rule_pair` evaluates two integrands $(f_0(x), f_1(x))$ simultaneously on the same 15 nodes to amortize expensive transcendental setup.

---

### 1.2 Adaptive Max-Error Heap Subdivision (`quad_finite`) — Eq. `(1.2)`

**Code anchor:** `@method:num-quad-finite` (`crates/jaspbayes-core/src/math/quad.rs :: quad_finite`).

On a finite interval $[a, b]$ (handling $b = a \implies 0$ and reversed bounds $b < a$ via `sign = -1.0`), `quad_finite` first evaluates a single G7-K15 panel $(I_0, E_0)$ with zero heap allocations and returns immediately if $E_0 \le \max(\varepsilon_{\mathrm{abs}}, \varepsilon_{\mathrm{rel}} |I_0|)$. Otherwise it maintains a global max-error `BinaryHeap<SubInterval>` ordered deterministically by `err.total_cmp` and iteratively bisects the interval $[a_k, b_k]$ with largest error estimate at $m_k = \frac{1}{2}(a_k + b_k)$:

```math
I_{\mathrm{tot}} = \sum_{k \in \mathcal{H} \cup \mathcal{F}} I_K(a_k, b_k),
\qquad
E_{\mathrm{tot}} = \sum_{k \in \mathcal{H} \cup \mathcal{F}} E(a_k, b_k)
\;\le\; \max\!\bigl(\varepsilon_{\mathrm{abs}},\; \varepsilon_{\mathrm{rel}}\lvert I_{\mathrm{tot}}\rvert\bigr).
\tag{1.2}
```

**Algorithmic safeguards:**
- **Floating-point resolution limit:** If $m_k = a_k$ or $m_k = b_k$ in `f64`, the subinterval is retired to the unsplitable list $\mathcal{F}$ so remaining panels continue refining without stalling.
- **Subdivision budget & non-finite detection:** Terminates as soon as Eq. `(1.2)` holds or `subdivisions == max_subdivisions` (initial panel counts as 1; each bisection adds 30 function evaluations). Any non-finite panel value or error aborts immediately with `abs_error = +Inf`, `converged = false`.
- **Drift-free final re-summation:** After the heap loop finishes, `exact_val` and `exact_err` are freshly summed across $\mathcal{H} \cup \mathcal{F}$ rather than trusting the incrementally updated running totals.
- **Paired variant:** `quad_finite_pair` applies the same max-heap logic to coupled integrands $(f_0, f_1)$ keyed by $\max(E_0, E_1)$ with tolerances on both components.

---

### 1.3 Semi-Infinite & Infinite Rational Transformation (`quad_semi_inf_upper`) — Eq. `(1.3)`

**Code anchor:** `@method:num-quad-semi-inf` (`crates/jaspbayes-core/src/math/quad.rs :: quad_semi_inf_upper`).

Following `QUADPACK` `dqagi`, semi-infinite integrals over $[a, +\infty)$ are mapped onto $(0, 1]$ by the rational change of variables $x(t) = a + (1 - t)/t$ with Jacobian $|dx/dt| = t^{-2}$ and evaluated by `quad_finite`:

```math
\int_{a}^{\infty} f(x)\, dx
= \int_{0}^{1} f\!\left(a + \frac{1 - t}{t}\right) \frac{dt}{t^2},
\qquad
\int_{-\infty}^{b} f(x)\, dx
= \int_{0}^{1} f\!\left(b - \frac{1 - t}{t}\right) \frac{dt}{t^2}.
\tag{1.3}
```

The integrand closure returns `0.0` at $t \le 0$, when $x(t)$ overflows to non-finite, or when $f(x) = 0$; crucially, non-finite integrand values (`+Inf`, `NaN`) are propagated as `val / (t * t)` instead of being silently zeroed, preventing singular peaks from vanishing undetected. Sibling `quad_semi_inf_lower` integrates $(-\infty, b]$ via the second form of Eq. `(1.3)`, and `quad_inf` splits $(-\infty, +\infty)$ at `center` with `eps_abs * 0.5` and `max(max_subdivisions / 2, 32)` per half-line.

---

### 1.4 Peak-Stabilized Log-Space Quadrature on $\mathbb{R}$ (`quad_log_inf`) — Eq. `(1.4)`

**Code anchor:** `@method:num-quad-log-inf` (`crates/jaspbayes-core/src/math/quad.rs :: quad_log_inf`).

Direct evaluation of $\int_{-\infty}^{\infty} e^{\ell(x)} dx$ fails whenever $\max \ell(x) < -745$ (underflow to zero) or $\max \ell(x) > 709$ (overflow to $+\infty$), or when the peak is narrow relative to the initial scale. `quad_log_inf(log_f, center, scale, eps_rel, max_subdivisions)` computes $\ln \int_{-\infty}^{\infty} \exp(\ell(x)) dx$ and a relative error estimate through four stages:

1. **Coarse scan & outward exponential bracketing:** Evaluates $\ell$ on 17 points $x_k = x_c + 0.5 k s$ ($k \in \lbrace -8, \dots, 8\rbrace$, $s = \max(\mathrm{scale}, 10^{-6})$). If the argmax lands on a scan endpoint ($k = \pm 8$), marches outward with doubling step size (up to 40 doublings) until $\ell$ strictly decreases, locating peaks shifted hundreds of scales away (e.g., $x_0 = 250$ from $x_c = 0$).
2. **Golden-section peak polish:** Refines $[x_{\mathrm{lo}}, x_{\mathrm{hi}}]$ for up to 24 iterations with inverse golden ratio $\varphi^{-1} = (\sqrt{5} - 1)/2$ until $x_{\mathrm{hi}} - x_{\mathrm{lo}} < 10^{-5}(1 + |x_0|)$, yielding $(x_0, f_0 = \ell(x_0))$.
3. **Cancellation-free adaptive half-width estimation:** Instead of a fixed step $h$ second difference $(\ell(x_0+h) - 2\ell(x_0) + \ell(x_0-h))/h^2$ (which suffers total cancellation when $|f_0| \sim 10^{12}$), adjusts $h$ (starting at $\min(s, 1)$, scaling by $4\times$ or $0.25\times$ for up to 24 steps) until the symmetric drop $\Delta(h) = f_0 - \frac{1}{2}(\ell(x_0 + h) + \ell(x_0 - h))$ lies in $[0.05, 4.0]$, setting local width $s_{\mathrm{eff}} = \mathrm{clamp}\bigl(h / \sqrt{2\Delta(h)}, 10^{-12}, 10^6\bigr)$.
4. **Dimensionless peak-shifted integration:** Substituting $x = x_0 + s_{\mathrm{eff}} z$ defines $\ell_z(z) = \ell(x_0 + s_{\mathrm{eff}} z) - f_0$ and $f_{\mathrm{scaled}}(z) = \exp(\ell_z(z))$ (zeroed for $\ell_z < -740$):

```math
\ln \int_{-\infty}^{\infty} e^{\ell(x)}\, dx
= f_0 + \ln s_{\mathrm{eff}} + \ln \int_{-\infty}^{\infty} \exp\!\bigl(\ell(x_0 + s_{\mathrm{eff}} z) - f_0\bigr)\, dz.
\tag{1.4}
```

- **Fast path (45-point Euler–Maclaurin trapezoidal rule):** Whenever both $\ell_z(-9) < -38$ and $\ell_z(+9) < -38$ (rapidly decaying bell curves), evaluates 44 uniform panels ($h = 18/44$, 45 nodes) on $[-9, 9]$ with zero heap allocations. Splitting nodes into even sum $S_{\mathrm{even}}$ (with endpoint half-weights) and odd midpoint sum $S_{\mathrm{odd}}$ gives fine estimate $I_{\mathrm{fine}} = h(S_{\mathrm{even}} + S_{\mathrm{odd}})$ and embedded 23-point coarse error certificate $E = |I_{\mathrm{fine}} - 2h S_{\mathrm{even}}| = h |S_{\mathrm{odd}} - S_{\mathrm{even}}|$. Returns immediately if $E \le \max(\varepsilon_{\mathrm{rel}}, 10^{-11}) I_{\mathrm{fine}}$.
- **General path (Core + Geometric Tail Marching + Semi-Infinite Fallback):** Integrates core panels $[-10, 0]$ and $[0, 10]$ via `quad_finite` (anchoring `tail_abs = max(1e-2 * eps_rel * core_val, 1e-300)`), then marches each active side ($\ell_z(\pm 10) > -42$) through up to 7 doubling finite GK15 panels $[10, 20], [20, 40], \dots, [640, 1280]$. Marching stops early as soon as $\ell_z(z_{\mathrm{next}}) < -42$, $\ell_z(z_{\mathrm{next}}) < \ell_z(z_{\mathrm{prev}})$, and the analytic exponential tail bound $\ell_z(z_{\mathrm{next}}) - \ln r < -38$ holds (where $r = (\ell_{\mathrm{prev}} - \ell_{\mathrm{next}})/\Delta z$, bounding $\int_{z_{\mathrm{next}}}^{\infty} e^{\ell_{\mathrm{next}} - r(z - z_{\mathrm{next}})} dz = e^{\ell_{\mathrm{next}}}/r < e^{-38}$). Heavy power-law tails still active past $|z| = 1280$ finish seamlessly via `quad_semi_inf_upper` / `quad_semi_inf_lower`.

---

### 1.5 Log-Space Semi-Infinite Exponential Transform (`quad_log_semi_inf_upper`) — Eq. `(1.5)`

**Code anchor:** `@method:num-quad-log-semi-inf` (`crates/jaspbayes-core/src/math/quad.rs :: quad_log_semi_inf_upper`).

For one-sided marginal likelihoods and constrained posteriors on $[a, +\infty)$, the exponential substitution $x = a + e^u$ ($u \in (-\infty, +\infty)$, $dx = e^u du$) absorbs the Jacobian linearly in log-space without introducing the $t^{-2}$ endpoint singularity of Eq. `(1.3)`:

```math
\ln \int_{a}^{\infty} e^{\ell(x)}\, dx
= \ln \int_{-\infty}^{\infty} \exp\!\bigl(\ell(a + e^u) + u\bigr)\, du,
\qquad
\ln \int_{-\infty}^{b} e^{\ell(x)}\, dx
= \ln \int_{-\infty}^{\infty} \exp\!\bigl(\ell(b - e^u) + u\bigr)\, du.
\tag{1.5}
```

Arguments outside $u \in [-700, 700]$ or yielding non-finite $x$ return $-\infty$. Before calling `quad_log_inf(log_h, best_u, 1.5, eps_rel, max_subdivisions)`, the solver scans a 20-point grid $u \in \lbrace -36, -33, \dots, 21\rbrace$ plus up to 8 deduplicated interior `hint_xs` (separated by $\ge 0.2$ in $u$) probed at $u_0 + \lbrace -2, -0.5, 0, 0.5, 2\rbrace$ where $u_0 = \ln(h_x - a)$. Sibling `quad_log_semi_inf_lower` evaluates $x = b - e^u$ directly rather than reflecting $2b - x'$, avoiding subtraction cancellation when $|b|$ is large.

---

### 1.6 Wide-Domain Narrow-Peak Log-Space Finite Quadrature (`quad_log_finite`) — Eq. `(1.6)`

**Code anchor:** `@method:num-quad-log-finite` (`crates/jaspbayes-core/src/math/quad.rs :: quad_log_finite`).

When integrating a sharply concentrated log-density over a wide finite interval $[a, b]$ (e.g., width $10^{-4}$ inside $[-100, 100]$ at height $-2000$), standard adaptive quadrature can miss the peak completely. `quad_log_finite(log_f, a, b, mode_hints, eps_rel, max_subdivisions)` localizes the peak and partitions $[a, b]$ geometrically:

1. **Candidate scan & polish:** Probes endpoints $a, b$, 9 interior deciles $a + (b - a)i/10$, and every `(loc, sc)` hint at $\mathrm{loc}$ and $\mathrm{loc} \pm \lbrace 1, 4\rbrace \max(|sc|, 10^{-12})$ clamped to $[a, b]$. Refines the best point with up to 24 golden-section iterations and re-checks exact endpoints $a, b$ for boundary modes.
2. **One-sided drop scale & geometric panel breakpoints:** Steps from $x_0$ toward the wider half of $[a, b]$ (up to 20 iterations) to find drop width $w$ where $f_0 - \ell(x_0 \pm w) \in [0.2, 4.0]$, then builds breakpoints $x_0 \pm 8^k w$ ($k \ge 1$) merged with `loc` and `loc ± 6s` for each interior hint, yielding ordered partition $a = p_0 < p_1 < \dots < p_K = b$ with $x_0 = p_{j^{\ast}}$.
3. **Core-anchored GK15 summation:** Integrates the two panels touching $x_0$ first with $\varepsilon_{\mathrm{abs}} = 0$ to obtain `core`, then integrates all remaining panels with $\varepsilon_{\mathrm{abs}} = \max(10^{-14} |\mathrm{core}|, 10^{-300})$:

```math
\ln \int_{a}^{b} e^{\ell(x)}\, dx
= f_0 + \ln \sum_{j=0}^{K-1} \int_{p_j}^{p_{j+1}} \exp\!\bigl(\ell(x) - f_0\bigr)\, dx.
\tag{1.6}
```

---

### 1.7 Self-Verifying Single-Pass Log-Density Quantile Solver (`fast_quantiles_from_log_density`) — Eq. `(1.7)`

**Code anchor:** `@method:num-fast-quantiles` (`crates/jaspbayes-core/src/math/quad.rs :: fast_quantiles_from_log_density`).

> **Code-grounded implementation note:** Although the Rust docstring of `fast_quantiles_from_log_density` still references an earlier 48-panel composite Simpson table, the **actual compiled implementation** (`quad.rs`, `fast_quantiles_from_log_density`) uses **mode-clustered geometric 15-point Gauss–Kronrod (`gk15_rule`) panels** with dual self-verification and local GK15 safeguarded Newton–bisection!

Given an unnormalized log-density $\log h(x)$, mode $x_{\mathrm{mode}}$, scale estimate $x_{\mathrm{scale}}$, known exact log-normalizer $\ln Z$, optional truncation bounds $(L, U)$, and target probabilities $q_1, \dots, q_R \in (0, 1)$:

1. **Boundary-mode scale refinement & asymmetric window:** Clamps $s_{\mathrm{loc}} = \mathrm{clamp}(x_{\mathrm{scale}}, 10^{-6}, 5)$. If $x_{\mathrm{mode}}$ lies within $10^{-6}$ of a finite bound $L$ or $U$, re-estimates exponential decay scale via the one-sided slope $s_{\mathrm{loc}} = \mathrm{clamp}\bigl(h / (h_{\mathrm{peak}} - \log h(x_{\mathrm{mode}} \pm h)), 10^{-7}, 2 s_{\mathrm{loc}}\bigr)$. Expands $[x_{\mathrm{lo}}, x_{\mathrm{hi}}]$ independently to each side from $\pm 10 s_{\mathrm{loc}}$ (up to 24 doublings, clipped at $L, U$) until $\log h(x) - h_{\mathrm{peak}} < -36$.
2. **Mode-clustered geometric GK15 cumulative table:** Inserts breakpoints $x_{\mathrm{mode}} \pm m s_{\mathrm{loc}}$ for $m \in \lbrace 1.5, 3, 5, 8, 13, 22, 38, 65, 110, 190, 340\rbrace$ strictly inside $(x_{\mathrm{lo}}, x_{\mathrm{hi}})$ (deduplicated within $10^{-11}(1 + |x|)$), evaluates `gk15_rule` once per panel $[p_j, p_{j+1}]$ on $f_{\mathrm{shifted}}(x) = \exp(\log h(x) - h_{\mathrm{peak}})$, and builds cumulative masses $C_k = \sum_{j=0}^{k-1} I_K(p_j, p_{j+1})$ with total $Z_{\mathrm{tot}} = C_K$ and error sum $E_{\mathrm{tot}} = \sum_j E_j$.
3. **Dual self-verification certificate:** Returns `None` (triggering the caller's exact monotonic `quad_log_*` bisection fallback, e.g., in `correlation/pearson.rs` and `correlation/kendall.rs`) unless **both** certificates hold:

```math
E_{\mathrm{tot}} \le 10^{-6}\, Z_{\mathrm{tot}}
\qquad\text{and}\qquad
\bigl\lvert h_{\mathrm{peak}} + \ln Z_{\mathrm{tot}} - \ln Z \bigr\rvert \le 10^{-5}.
\tag{1.7}
```

4. **Local GK15 safeguarded Newton–bisection:** For each $q$, binary-searches $C$ for the enclosing panel $[a, b]$, initializes $x$ by linear interpolation, and executes up to 10 safeguarded Newton–bisection steps evaluating the residual $r(x) = C_j + I_K(a, x) - q Z_{\mathrm{tot}}$ with derivative $f_{\mathrm{shifted}}(x)$, accepting the Newton iterate whenever it stays strictly inside $(lo, hi)$ and $f_{\mathrm{shifted}}(x) > 10^{-15} Z_{\mathrm{tot}}/(x_{\mathrm{hi}} - x_{\mathrm{lo}})$ (bisecting otherwise), stopping at $hi - lo \le \max((b - a) \cdot 10^{-9}, 10^{-12}(1 + |x|))$ or $|r(x)| \le 10^{-11} Z_{\mathrm{tot}}$.

---

## 2. Randomized Quasi-Monte Carlo Sequences (`math/qmc.rs`)

**Code anchor:** `@method:num-qmc-halton` (`crates/jaspbayes-core/src/math/qmc.rs :: shifted_halton_point`).

### 2.1 Prime-Base Radical Inverse & 512-Prime Table — Eq. `(2.1)`

For 1-based sample index $n = \mathrm{index} + 1 \in \mathbb{N}_+$ and coordinate $d \in \lbrace 0, 1, \dots, D-1\rbrace$, let $b = p_{d+1}$ be the $(d + 1)$st prime number ($p_1 = 2, p_2 = 3, p_3 = 5, \dots, p_{33} = 137, \dots, p_{512} = 3671$). Writing $n$ in base $b$ as $n = \sum_{k=0}^{L} a_k b^k$ ($a_k \in \lbrace 0, \dots, b - 1\rbrace$), the van der Corput radical inverse is:

```math
\phi_b(n) = \sum_{k=0}^{L} a_k\, b^{-(k+1)} \in (0, 1).
\tag{2.1}
```

`primes_table()` lazily precomputes the first 512 primes once via `OnceLock<Vec<u64>>`, and `shifted_halton_point` continues odd-prime trial division dynamically if $d \ge 512$. Prime bases are therefore **never wrapped modulo 32**, eliminating 1D-diagonal projection collapse on high-dimensional models with $m \ge 32$ effect blocks.

### 2.2 Cranley–Patterson Random Shift & Open-Interval Clamping — Eq. `(2.2)`

To turn the deterministic Halton sequence into a strictly unbiased estimator with a valid replicate standard error, `random_shifts` draws $\Delta = (\Delta_0, \dots, \Delta_{D-1}) \sim \mathrm{Uniform}[0, 1)^D$, and `shifted_halton_point` applies the Cranley–Patterson (1976) torus shift modulo 1 with open-interval clamping:

```math
u_{n,d} = \mathrm{clamp}\!\Bigl(\bigl(\phi_{p_{d+1}}(n) + \Delta_d\bigr) \bmod 1,\; 10^{-15},\; 1 - 10^{-15}\Bigr).
\tag{2.2}
```

Clamping to $[10^{-15}, 1 - 10^{-15}]$ guarantees finite inverse-CDF transforms (`norm_ppf`, `chi2_ppf`) at every point.

### 2.3 Multi-Replicate RQMC Unbiasedness & Error Estimation — Eq. `(2.3)`

With $R$ independent Cranley–Patterson shifts $\Delta^{(1)}, \dots, \Delta^{(R)}$ and $N_{\mathrm{rep}}$ points per shift (total $N = R \cdot N_{\mathrm{rep}}$), each replicate estimate $\hat{I}_r = \frac{1}{N_{\mathrm{rep}}} \sum_{n=1}^{N_{\mathrm{rep}}} g(u_{n}^{(r)})$ is marginally unbiased ($\mathbb{E}[\hat{I}_r] = \int_{[0,1]^D} g(u) du$) and i.i.d. across $r = 1, \dots, R$:

```math
\hat{I}_{\mathrm{RQMC}} = \frac{1}{R}\sum_{r=1}^{R} \hat{I}_r,
\qquad
\widehat{\mathrm{SE}}(\hat{I}_{\mathrm{RQMC}})
= \sqrt{\frac{1}{R(R - 1)} \sum_{r=1}^{R} \bigl(\hat{I}_r - \hat{I}_{\mathrm{RQMC}}\bigr)^2}.
\tag{2.3}
```

In [`03-anova-lm.md`](03-anova-lm.md) (Eq. `(2.3)`), `lm/integrate.rs` applies Eq. `(2.1)`–`(2.3)` in dimension $D = m + 1$ ($m$ standard normal draws plus 1 $\chi^2_5$ radial draw) with $R = 8$ parallel Rayon replicates to integrate multi-g ANOVA/LM marginal likelihoods, achieving quasi-Monte Carlo convergence $O((\ln N)^D / N)$ instead of crude Monte Carlo's $O(N^{-1/2})$ while retaining an exact replicate-based relative error certificate.

---

## 3. Cancellation-Free Special Functions & Tail Sampling (`math/special.rs`)

### 3.1 Stirling's Series Correction (`stirling_corr`) — Eq. `(3.1)`

**Code anchor:** `@method:special-stirling-corr` (`crates/jaspbayes-core/src/math/special.rs :: stirling_corr`).

Evaluating $\ln\Gamma(a + b) - \ln\Gamma(a)$ directly cancels leading $O(x \ln x)$ digits for large $x$. Isolating Stirling's remainder $\Delta(x) = \ln\Gamma(x) - \bigl((x - \frac{1}{2})\ln x - x + \frac{1}{2}\ln(2\pi)\bigr)$ lets analytic cancellations occur before numerical evaluation:

```math
\Delta(x) =
\begin{cases}
\dfrac{1}{12x} - \dfrac{1}{360x^3} + \dfrac{1}{1260x^5} - \dfrac{1}{1680x^7} + \dfrac{1}{1188x^9} - \dfrac{691}{360360x^{11}}, & x \ge 10, \\[10pt]
\ln\Gamma(x) - \bigl((x - \tfrac{1}{2})\ln x - x + \tfrac{1}{2}\ln(2\pi)\bigr), & 0 < x < 10.
\end{cases}
\tag{3.1}
```

Evaluated in Horner form in $x^{-2}$, the first omitted Bernoulli term at the $x = 10$ cutoff is bounded by $|B_{14}| / (14 \cdot 13 \cdot 10^{13}) \approx 6.41 \times 10^{-16}$, preserving full IEEE-754 precision up to $x = 10^{300}$.

---

### 3.2 Mächler's Cancellation-Free `log1mexp` — Eq. `(3.2)`

**Code anchor:** `@method:special-log1mexp` (`crates/jaspbayes-core/src/math/special.rs :: log1mexp`).

Following Mächler (2012), $\ln(1 - e^{-x})$ for $x \ge 0$ switches at the exact optimal cutoff $x_0 = \ln 2$ (returning $-\infty$ at $x = 0$ and `NaN` for $x < 0$ or `NaN`):

```math
\mathrm{log1mexp}(x) = \ln(1 - e^{-x}) =
\begin{cases}
\ln\!\bigl(-\mathrm{expm1}(-x)\bigr), & 0 < x \le \ln 2, \\[6pt]
\mathrm{ln1p}\!\bigl(-e^{-x}\bigr), & x > \ln 2.
\end{cases}
\tag{3.2}
```

---

### 3.3 Leave-One-Out Normalized Log-Probability Complement (`log_complement_norm_prob`) — Eq. `(3.3)`

**Code anchor:** `@method:special-log-complement` (`crates/jaspbayes-core/src/math/special.rs :: log_complement_norm_prob`).

In Bayesian model averaging (`lm/anova.rs`, `regression/mod.rs`, `bma/`), model odds $\mathrm{BF}_{M_i} = \frac{P(M_i \mid y)}{1 - P(M_i \mid y)} / \frac{P(M_i)}{1 - P(M_i)}$ require $\ln\bigl(1 - e^{\ell_i}\bigr) = \ln \sum_{j \ne i} e^{\ell_j}$ for normalized log-probabilities ($\mathrm{logsumexp}(\ell) = 0$). Because **at most one** element in a probability simplex can exceed $1/2$ ($\ell_i > -\ln 2$), `log_complement_norm_prob` avoids both $1 - p_i$ cancellation and $O(M^2)$ overhead across all $M$ models with zero heap allocations:

```math
\ln \sum_{j \ne i} e^{\ell_j} =
\begin{cases}
-\infty, & M \le 1 \text{ or non-finite norm}, \\[4pt]
0, & \ell_i = -\infty, \\[4pt]
\mathrm{log1mexp}(-\ell_i), & \ell_i \le -\ln 2 \quad (\text{at least } M - 1 \text{ models, } O(1)), \\[4pt]
\mathrm{logsumexp}_{j \ne i}(\ell_j), & \ell_i > -\ln 2 \quad (\text{at most } 1 \text{ model, 2-pass } O(M)).
\end{cases}
\tag{3.3}
```

Across all $i = 0, \dots, M - 1$, total work is $(M - 1) \cdot O(1) + 1 \cdot O(M) = O(M)$ (amortized $O(1)$ per model) and remains exact even when $p_i = 1 - 10^{-300}$.

---

### 3.4 Cancellation-Free & Overflow-Safe Student $t$ Log-Density (`log_dt_scaled`) — Eq. `(3.4)`

**Code anchor:** `@method:special-log-dt` (`crates/jaspbayes-core/src/math/special.rs :: log_dt_scaled`).

For $X \sim t_\nu(\mu, \sigma)$ with $z = (x - \mu)/\sigma$, $v = \nu/2$, and $q = z^2/\nu$, `log_dt_scaled` writes $\ln f(x) = -\ln\sigma + \ell_{\mathrm{norm}}(\nu) + \ell_{\mathrm{kern}}(z, \nu)$ using Stirling + Eq. `(0.1)` to cancel $\ln\Gamma(v + \frac{1}{2}) - \ln\Gamma(v)$ identically for large $\nu$ (up to $\nu = 10^{300}$) and prevent $z^2$ overflow for $|z| > 10^{70}$:

```math
\ell_{\mathrm{norm}}(\nu) =
\begin{cases}
-\tfrac{1}{2}\ln(2\pi) + v\,\mathrm{log1p\_minus\_x}\!\left(\dfrac{1}{2v}\right) + \Delta\!\left(v + \tfrac{1}{2}\right) - \Delta(v), & v \ge 10, \\[10pt]
\ln\Gamma\!\left(v + \tfrac{1}{2}\right) - \ln\Gamma(v) - \tfrac{1}{2}\ln(\pi\nu), & v < 10,
\end{cases}
```

```math
\ell_{\mathrm{kern}}(z, \nu) =
\begin{cases}
-\tfrac{\nu + 1}{2}\Bigl(2\ln r + \mathrm{ln1p}\bigl(e^{-2\ln r}\bigr)\Bigr), \quad \ln r = \ln|z| - \tfrac{1}{2}\ln\nu, & |z| > 10^{70}, \\[8pt]
-\tfrac{1}{2} z^2 - \tfrac{\nu}{2}\,\mathrm{log1p\_minus\_x}(q) - \tfrac{1}{2}\mathrm{ln1p}(q), & |z| \le 10^{70},\; q < 0.05, \\[8pt]
-\tfrac{\nu + 1}{2}\,\mathrm{ln1p}(q), & |z| \le 10^{70},\; q \ge 0.05.
\end{cases}
\tag{3.4}
```

Standard central density `log_dt(x, df)` delegates directly to `log_dt_scaled(x, 0.0, 1.0, df)`.

---

### 3.5 Exact Noncentral Student $t$ Log-Density (`log_dnct`) — Eq. `(3.5)`

**Code anchor:** `@method:special-log-dnct` (`crates/jaspbayes-core/src/math/special.rs :: log_dnct`).

As derived in [Chapter 01 — Bayesian T-Tests](01-ttests.md) (Section 0.2, Eq. `(0.1)`–`(0.2)`), `log_dnct(t, df, ncp)` short-circuits to `log_dt(t, df)` at $\lambda = 0$ and otherwise represents $f_{\mathrm{nct}}(t \mid \nu, \lambda)$ as the strictly log-concave 1D integral over $s = \sqrt{V / \nu} > 0$ with unique rationalized mode $s^{\ast}$ solving $a(s^{\ast})^2 - b s^{\ast} - \nu = 0$ ($a = t^2 + \nu$, $b = t\lambda$, discriminant computed overflow-safely as `b.hypot(2.0 * a.sqrt() * df.sqrt())`). To preserve full precision even for $\nu \ge 10^8$ or severe opposing tails ($t\lambda \ll 0$), `log_dnct` factors $g(s^{\ast})$ algebraically in two cancellation-free identities using $d = s - s^{\ast}$, $v = \nu/2$, and $w = s^{\ast} - 1$:

```math
g(s^* + d) - g(s^*) = -\frac{1}{2} a d^2 + \nu\,\mathrm{log1p\_minus\_x}\!\left(\frac{d}{s^*}\right),
```

```math
\ln C + g(s^*)
= \ln 2 + \frac{1}{2}\ln v - \ln(2\pi) - \Delta(v)
  + v\Bigl(2\,\mathrm{log1p\_minus\_x}(w) - w^2\Bigr)
  - \frac{1}{2}\bigl(t s^* - \lambda\bigr)^2,
\tag{3.5}
```

where $w$ is evaluated without cancellation via $w = (b - t^2) / (a(s^{\ast} + 1) - b)$ whenever $|s^{\ast} - 1| < 0.1$. The integral $\int_{-s^{\ast}}^{\infty} \exp(g(s^{\ast} + d) - g(s^{\ast})) dd$ runs a zero-allocation 45-point Euler–Maclaurin rule with embedded 23-point certificate (`err <= 1e-10 * v`) on the asymmetric core $[\max(-8.5\sigma, -s^{\ast}), +11\sigma]$ whenever both boundary exponents lie below $-36$, and falls back on small $\nu$ or opposing exponential tails to dynamic cutoff $-45$ tail expansion (up to 40 doublings) with $8\times$ geometric knots integrated by `quad_finite(..., 0.0, 1e-11, 128)`.

---

### 3.6 Underflow-Free Standard Normal Log-CDF (`log_ndtr`) — Eq. `(3.6)`

**Code anchor:** `@method:special-log-ndtr` (`crates/jaspbayes-core/src/math/special.rs :: log_ndtr`).

Evaluating $\ln\Phi(z)$ across all $z \in \mathbb{R}$ splits into three regimes so neither upper-tail $\ln(1 - q)$ cancellation nor lower-tail subnormal underflow occurs:

```math
\ln\Phi(z) =
\begin{cases}
\mathrm{ln1p}\!\left(-\tfrac{1}{2}\mathrm{erfc}\!\left(\dfrac{z}{\sqrt{2}}\right)\right), & z > 8, \\[10pt]
\ln\!\left(\tfrac{1}{2}\mathrm{erfc}\!\left(\dfrac{-z}{\sqrt{2}}\right)\right), & -35 \le z \le 8, \\[10pt]
-\tfrac{1}{2}z^2 - \tfrac{1}{2}\ln(2\pi) - \ln(-z)
+ \ln\!\left(1 - \dfrac{1}{z^2} + \dfrac{3}{z^4} - \dfrac{15}{z^6} + \dfrac{105}{z^8} - \dfrac{945}{z^{10}}\right), & z < -35.
\end{cases}
\tag{3.6}
```

In the asymptotic Mills-ratio regime ($z < -35$), the truncated double-factorial series is continuous with the `erfc` branch at $z = -35$ to within the next omitted term $10395 / 35^{12} \approx 3.08 \times 10^{-15}$. Convenience wrappers `log_norm_cdf` and `log_norm_sf` evaluate `log_ndtr((x - mean) / sd)` and `log_ndtr(-(x - mean) / sd)`.

---

### 3.7 Log-Space Inverse Normal CDF (`log_norm_ppf`) — Eq. `(3.7)`

**Code anchor:** `@method:special-log-norm-ppf` (`crates/jaspbayes-core/src/math/special.rs :: log_norm_ppf`).

Given $\ln p \le 0$, `log_norm_ppf(log_p, mean, sd)` handles both extreme left tails ($\ln p$ down to $-10^6$ and beyond) and extreme right tails ($\ln p \in (-10^{-15}, 0)$) without probability clamping or flat-slope stalling:

1. **Boundary & upper-half reflection:** Returns $+\infty$ for $\ln p \ge 0$, $-\infty$ for $\ln p = -\infty$, and `NaN` for `NaN`. Whenever $\ln p > -\ln 2$ ($p > 0.5$), reflects to the lower tail via $\ln q = \mathrm{log1mexp}(-\ln p)$ and returns $\mu - \sigma z_q$ where $z_q =$ `log_norm_ppf(ln q, 0.0, 1.0)`.
2. **Bulk delegation:** For $-30 < \ln p \le -\ln 2$ with $p = e^{\ln p} \in [10^{-15}, 0.5]$, delegates to `norm_ppf(p, mean, sd)` (`statrs::distribution::Normal::inverse_cdf`).
3. **Extreme left tail ($\ln p \le -30$):** Initializes from the asymptotic inverse-tail approximation $t = \max(1, -2\ln p)$, $z_0 = -\sqrt{\max(1, t - \ln(\pi t))}$, and runs up to 16 clamped Newton iterations in log-space using the exact log-inverse-Mills slope $\ln(\phi(z)/\Phi(z)) = -\frac{1}{2}z^2 - \frac{1}{2}\ln(2\pi) - \ln\Phi(z)$:

```math
z_{k+1} = z_k - \mathrm{clamp}\!\left(\frac{\ln\Phi(z_k) - \ln p}{\exp\bigl(-\tfrac{1}{2}z_k^2 - \tfrac{1}{2}\ln(2\pi) - \ln\Phi(z_k)\bigr)},\; -5,\; 5\right),
\qquad
\text{stop when } \bigl\lvert \ln\Phi(z_k) - \ln p \bigr\rvert \le 10^{-13}\max(1, \lvert\ln p\rvert).
\tag{3.7}
```

---

### 3.8 Two-Argument Regularized Incomplete Beta Log-CDF (`log_pbeta_pair`) — Eq. `(3.8)`

**Code anchor:** `@method:special-log-pbeta` (`crates/jaspbayes-core/src/math/special.rs :: log_pbeta_pair`).

Accepting both $x$ and $y = 1 - x$ explicitly avoids $1 - x$ cancellation near $x = 1$ (with convenience wrappers `log_pbeta(x, a, b)` and `log_pbeta_upper(x, a, b)`). Using the symmetry relation $I_x(a, b) = 1 - I_y(b, a)$, `log_pbeta_pair` routes $x \le x^{\ast} = \frac{a + 1}{a + b + 2}$ directly to the lower continued fraction `log_pbeta_cf_lower_pair(x, y, a, b)` and $x > x^{\ast}$ to $\mathrm{log1mexp}\bigl(-\ln I_y(b, a)\bigr)$.

**Log-prefix (`log_beta_prefix`):** Computes $P(x, y; a, b) = a\ln x + b\ln y - \ln B(a, b)$ across four shape regimes. When $a \ge 10$ and $b \ge 10$, letting $p = a/(a + b)$, $q = b/(a + b)$, $u_a = (x - p)/p$, and $u_b = (y - q)/q$ (so $a u_a + b u_b = 0$ identically), the code writes the exact Bernoulli Kullback–Leibler + Stirling decomposition:

```math
a\ln x + b\ln y - \ln B(a, b)
= a\,\psi_{\mathrm{kl}}(x, p, u_a)
  + b\,\psi_{\mathrm{kl}}(y, q, u_b)
  + \frac{1}{2}\ln\frac{ab}{a + b}
  - \frac{1}{2}\ln(2\pi)
  - \Delta(a) - \Delta(b) + \Delta(a + b),
```

where $\psi_{\mathrm{kl}}(z, r, u)$ evaluates `log1p_minus_x(u)` when $|u| < 0.1$ (eliminating cancellation near the mode $x \approx p$) and $\ln z - \ln r - u$ when $|u| \ge 0.1$ (eliminating $1 + u_a$ underflow in extreme left/right tails down to $z \approx 10^{-300}$).

When $a \ge 10, b < 10$, it uses the Stirling Gamma ratio $\ln(\Gamma(a+b)/\Gamma(a)) = b\ln a + a(\ln(1 + b/a) - b/a) + (b - \frac{1}{2})\mathrm{ln1p}(b/a) + \Delta(a+b) - \Delta(a)$ (evaluating $\ln(1 + b/a) - b/a$ via `log1p_minus_x(b / a)` and using $a \mathrm{ln1p}(-y)$ for $y < 0.1$); when $b \ge 10, a < 10$, it swaps $(x, a) \leftrightarrow (y, b)$; and when $a, b < 10$, it evaluates $a\ln x + b\ln y - \ln B(a, b)$ directly.

**Modified Lentz continued fraction & GK15 fallback:** For $x \le x^{\ast}$, `log_pbeta_cf_lower_pair` evaluates the DLMF 8.17.22 continued fraction via modified Lentz iteration (`1e-300` denominator floor, up to 2,500 paired steps, convergence $|\Delta_m - 1| \le 10^{-15}$):

```math
\ln I_x(a, b) = \bigl(a\ln x + b\ln y - \ln B(a, b)\bigr) - \ln a + \ln H(x; a, b),
\qquad
H = \cfrac{1}{1 + \cfrac{d_1}{1 + \cfrac{d_2}{1 + \cdots}}},
\tag{3.8}
```

with $d_{2m} = \frac{m(b - m)x}{(a + 2m - 1)(a + 2m)}$ and $d_{2m+1} = -\frac{(a + m)(a + b + m)x}{(a + 2m)(a + 2m + 1)}$. If the continued fraction does not converge within 2,500 paired steps (e.g., $a = b = 5 \times 10^6$ at $x = 0.5$), `log_pbeta_cf_lower_pair` falls back to peak-shifted `quad_finite` ($\varepsilon_{\mathrm{rel}} = 10^{-12}$, `max_subdivisions = 128`) of the exact Beta log-density over $[\max(0, x - 16\sigma), x]$ centered at peak $\min(x, \mu)$, where $\mu = a/(a + b)$ and $\sigma = \sqrt{ab/((a+b)^2(a+b+1))}$.

---

### 3.9 Log-Space Inverse Beta CDF (`inv_log_beta_cdf`) — Eq. `(3.9)`

**Code anchor:** `@method:special-inv-log-beta` (`crates/jaspbayes-core/src/math/special.rs :: inv_log_beta_cdf`).

Solves $\ln I_x(a, b) = \ln p$ for $x \in (0, 1)$ across both deep left and extreme right tails. For $\ln p > -32$ with $p = e^{\ln p} \in [10^{-14}, 1 - 10^{-14}]$, it delegates to `statrs::distribution::Beta::inverse_cdf(p)`. Outside that bulk window, it parameterizes $x$ in logit space $u = \ln(x/(1 - x))$ so $(x, y = 1 - x)$ are formed without cancellation:

```math
\bigl(x(u),\, y(u)\bigr) =
\begin{cases}
\left(\dfrac{1}{1 + e^{-u}},\; \dfrac{e^{-u}}{1 + e^{-u}}\right), & u \ge 0, \\[10pt]
\left(\dfrac{e^{u}}{1 + e^{u}},\; \dfrac{1}{1 + e^{u}}\right), & u < 0,
\end{cases}
\qquad
\text{bisect } u \in [u_{\mathrm{lo}}, u_{\mathrm{hi}}] \text{ solving } \ln I_{x(u)}(a, b) = \ln p.
\tag{3.9}
```

Initial brackets $[-80, 80]$ double outward up to $[-700, 700]$ until bracketing $\ln p$, followed by up to 80 bisection iterations terminating when $u_{\mathrm{hi}} - u_{\mathrm{lo}} < 10^{-13}$.

---

### 3.10 Exact Truncated Normal Sampling (`sample_trunc_norm_exact`) — Eq. `(3.10)`

**Code anchor:** `@method:special-trunc-norm` (`crates/jaspbayes-core/src/math/special.rs :: sample_trunc_norm_exact`).

Used throughout the rank-based Gibbs samplers (`ttest/wilcoxon.rs`, `correlation/spearman.rs`), `sample_trunc_norm_exact(lower, upper, mean, sd, rng)` guards degenerate bounds $L \ge U$, standardizes to $a = (L - \mu)/\sigma$ and $b = (U - \mu)/\sigma$, draws $Z \sim \mathcal{TN}(0, 1; a, b)$ via `sample_std_trunc_norm`, and returns $\mathrm{clamp}(\mu + \sigma Z, L, U)$. Four explicit regimes avoid both tail pinning and boundary violations:

```math
Z \sim \mathcal{TN}(0, 1; a, b) \quad \text{via} \quad
\begin{cases}
\Phi^{-1}\!\bigl(\Phi(a) + U(\Phi(b) - \Phi(a))\bigr), & \Phi(b) - \Phi(a) > 10^{-10}, \\[6pt]
\text{Robert (1995) exp-rejection: } Z = a - \dfrac{\ln U_1}{\alpha^*},\;
\alpha^* = \dfrac{a + \sqrt{a^2 + 4}}{2},\;
\ln U_2 \le -\tfrac{1}{2}(Z - \alpha^*)^2, & a > 0,\; b - a > \dfrac{0.5}{a} \text{ (or } b = \infty\text{)}, \\[10pt]
-\mathrm{log\_norm\_ppf}\!\Bigl(\mathrm{logsumexp}\bigl(\ln S(b),\, \ln U + \ln S(a) + \mathrm{log1mexp}(\ln S(a) - \ln S(b))\bigr)\Bigr), & a > 0,\; b - a \le \dfrac{0.5}{a}, \\[8pt]
-\mathcal{TN}(0, 1; -b, -a), & b < 0, \\[4pt]
a + U(b - a), & a \le 0 \le b,\; \Phi(b) - \Phi(a) \le 10^{-10},
\end{cases}
\tag{3.10}
```

where $\ln S(z) = \ln\Phi(-z)$ (`log_ndtr(-z)`), Robert's rejection loop caps at 256 trials (falling through cleanly to the narrow log-survival inversion branch if not accepted), and uniform sampling on tiny zero-straddling intervals is exact to $O((b - a)^2) \le 10^{-20}$.

---

## 4. Master Traceability Table

| Eq. | Mathematical Quantity | `@method:` Anchor | Rust Function | Verification Test | Max Observed Error vs. Oracle |
|---|---|---|---|---|---|
| `(1.1)`–`(1.2)` | Adaptive G7-K15 finite quadrature | `@method:num-quad-finite` | `math::quad::quad_finite` | `verify_08_numerical_methods.py` (smooth + singular) | `0.00e+00` (smooth), `1.20e-10` ($x^{-1/2}$) |
| `(1.3)` | Semi-infinite rational transform | `@method:num-quad-semi-inf` | `math::quad::quad_semi_inf_upper` | `verify_08_numerical_methods.py` (Cauchy + exp) | `0.00e+00` |
| `(1.4)` | Peak-stabilized log-space quadrature on $\mathbb{R}$ | `@method:num-quad-log-inf` | `math::quad::quad_log_inf` | `verify_08_numerical_methods.py` (sharp / shifted / heavy) | `6.82e-13` abs (`3.40e-16` rel) |
| `(1.5)` | Log-space semi-infinite exponential transform | `@method:num-quad-log-semi-inf` | `math::quad::quad_log_semi_inf_upper` | `verify_08_numerical_methods.py` (Gauss / Gamma / lower) | `0.00e+00` |
| `(1.6)` | Wide-domain narrow-peak log-space finite quad | `@method:num-quad-log-finite` | `math::quad::quad_log_finite` | `verify_08_numerical_methods.py` (sharp + boundary) | `4.55e-13` abs (`2.26e-16` rel) |
| `(1.7)` | Self-verifying single-pass log-density quantiles | `@method:num-fast-quantiles` | `math::quad::fast_quantiles_from_log_density` | `verify_08_numerical_methods.py` (via `pearson_bf_from_stat`) | `1.33e-15` |
| `(2.1)`–`(2.3)` | Cranley–Patterson shifted Halton RQMC | `@method:num-qmc-halton` | `math::qmc::shifted_halton_point` | `verify_08_numerical_methods.py` (radical inv, $d=32,39$, 3D) | `1.18e-16` (exact coords); `12.3x` var red. |
| `(3.1)` | Stirling's series correction $\Delta(x)$ | `@method:special-stirling-corr` | `math::special::stirling_corr` | `verify_08_numerical_methods.py` ($x \in \lbrace 2.5, 10, 10^8, 10^{100}\rbrace$) | `3.00e-15` abs (`9.06e-14` rel) |
| `(3.2)` | Mächler `log1mexp` | `@method:special-log1mexp` | `math::special::log1mexp` | `verify_08_numerical_methods.py` ($10^{-12}, 0.5, \ln 2, 50$) | `0.00e+00` |
| `(3.3)` | Leave-one-out normalized log-prob complement | `@method:special-log-complement` | `math::special::log_complement_norm_prob` | `verify_08_numerical_methods.py` (dominant & $O(1)$ branches) | `1.21e-15` rel (`0.00e+00` dominant) |
| `(3.4)` | Cancellation-free location-scale Student $t$ log-PDF | `@method:special-log-dt` | `math::special::log_dt_scaled` | `verify_08_numerical_methods.py` (Oosterwijk, $\nu=10^{12}$, $10^{100}$) | `2.04e-16` rel |
| `(3.5)` | Exact noncentral Student $t$ log-PDF (see Ch. 01) | `@method:special-log-dnct` | `math::special::log_dnct` | `verify_08_numerical_methods.py` (mod, opposing, $\nu=10^8$) | `5.68e-13` abs (`6.70e-14` rel) |
| `(3.6)` | Underflow-free standard normal log-CDF | `@method:special-log-ndtr` | `math::special::log_ndtr` | `verify_08_numerical_methods.py` ($z \in \lbrace 10, -8, -35, -50, -1000\rbrace$) | `5.24e-11` rel ($z=+10$); `0.00e+00` ($z=-50$) |
| `(3.7)` | Log-space inverse normal CDF | `@method:special-log-norm-ppf` | `math::special::log_norm_ppf` | `verify_08_numerical_methods.py` ($\ln p \in [-10^6, -10^{-50}]$) | `2.11e-11` abs (`6.05e-13` rel) |
| `(3.8)` | Two-argument incomplete beta log-CDF | `@method:special-log-pbeta` | `math::special::log_pbeta_pair` | `verify_08_numerical_methods.py` (CF, upper, $90\mathrm{k}/10\mathrm{k}$, $5\mathrm{M}/5\mathrm{M}$) | `8.33e-13` rel (`1.98e-16` at $90\mathrm{k}/10\mathrm{k}$) |
| `(3.9)` | Log-space inverse beta CDF | `@method:special-inv-log-beta` | `math::special::inv_log_beta_cdf` | `verify_08_numerical_methods.py` (bulk, deep left $a \lessgtr 10$, right tail) | `3.05e-14` rel (`2.86e-14` at $x = 1.60 \times 10^{-23}$) |
| `(3.10)` | Exact truncated normal sampler (4 regimes) | `@method:special-trunc-norm` | `math::special::sample_trunc_norm_exact` | `verify_08_numerical_methods.py` (mean + KS $D_{4000}$, 4 regimes) | $\max D_{4000} = 0.0149 < 0.0274$ |

---

## 5. Verified Numerical Checkpoints

Reproduced directly by running `python3 docs/methods/verify/verify_08_numerical_methods.py` (68/68 checks PASS; 50-digit `mpmath` cross-checked against `Rmath` / `R stats::integrate`):

| Eq. | Benchmark Case | `mpmath` (50 dps) | `jaspBayesCore` | Abs. Error | Rel. Error | `Rmath` / `R stats` |
|---|---|---:|---:|---:|---:|---:|
| `(1.2)` | `quad_finite`: $\int_0^1 \frac{4}{1+x^2} dx$ (`45` evals) | `3.14159265` | `3.14159265` | `0.00e+00` | `0.00e+00` | `3.14159265` |
| `(1.2)` | `quad_finite`: $\int_0^1 x^{-1/2} dx$ (`1725` evals) | `2` | `2` | `1.20e-10` | `6.02e-11` | `2` |
| `(1.3)` | `quad_semi_inf_upper`: $\int_0^{\infty} \frac{dx}{1+x^2}$ (`105` evals) | `1.57079633` | `1.57079633` | `0.00e+00` | `0.00e+00` | `1.57079633` |
| `(1.3)` | `quad_semi_inf_upper`: $\int_1^{\infty} e^{-x} dx$ (`225` evals) | `0.367879441` | `0.367879441` | `0.00e+00` | `0.00e+00` | `0.367879441` |
| `(1.4)` | `quad_log_inf`: sharp peak $-2000$, width $10^{-4}$ | `-2008.2914` | `-2008.2914` | `6.82e-13` | `3.40e-16` | **`-inf`** *(underflow)* |
| `(1.4)` | `quad_log_inf`: far-shifted peak $x = 250$ | `-499.081061` | `-499.081061` | `0.00e+00` | `0.00e+00` | — |
| `(1.4)` | `quad_log_inf`: heavy-tail $t_3$ kernel | `1.00088885` | `1.00088885` | `2.22e-16` | `2.22e-16` | — |
| `(1.5)` | `quad_log_semi_inf_upper`: $[2,\infty)$ at $-1500$ | `-1501.38365` | `-1501.38365` | `0.00e+00` | `0.00e+00` | — |
| `(1.5)` | `quad_log_semi_inf_upper`: $\mathrm{Gamma}(5, 2)$ at $-1000$ | `-1000.28768` | `-1000.28768` | `0.00e+00` | `0.00e+00` | — |
| `(1.5)` | `quad_log_semi_inf_lower`: $(-\infty, -1]$ at $-800$ | `-800.467356` | `-800.467356` | `0.00e+00` | `0.00e+00` | — |
| `(1.6)` | `quad_log_finite`: $[-100, 100]$, sharp $w = 10^{-4}$ | `-2008.2914` | `-2008.2914` | `4.55e-13` | `2.26e-16` | — |
| `(1.6)` | `quad_log_finite`: $[0, 10]$, boundary mode | `-502.995732` | `-502.995732` | `0.00e+00` | `0.00e+00` | — |
| `(1.7)` | `fast_quantiles`: Pearson ($r=0.95, n=500$) median | `0.94953304` | `0.94953304` | `1.33e-15` | `1.40e-15` | — |
| `(1.7)` | `fast_quantiles`: Pearson ($r=0.95, n=500$) 95% CrI lo/hi | `0.940126644` / `0.957492185` | `0.940126644` / `0.957492185` | `1.11e-16` / `2.22e-16` | `1.18e-16` / `2.32e-16` | — |
| `(2.1)` | Halton radical inverse ($n=1\dots 8$, $b=2,3,5$) | `0` *(max err)* | `1.11022302e-16` | `1.11e-16` | — | — |
| `(2.1)` | Halton high-dim $d=32$ ($p_{33}=137$) / $d=39$ ($p_{40}=173$) | `0.00729927007` / `0.00578034682` | `0.00729927007` / `0.00578034682` | `0.00e+00` | `0.00e+00` | — |
| `(2.3)` | RQMC 3D $\int e^{u_1+u_2+u_3} du$ ($N=8192$, `SE=3.37e-3`) | `5.07321411` | `5.07084766` | `2.37e-03` | `4.66e-04` | *(PRNG `SE=1.18e-2`, `12.3x` var red.)* |
| `(3.1)` | `stirling_corr(10.0)` / `stirling_corr(1e8)` | `0.00833056343` / `8.33333333e-10` | `0.00833056343` / `8.33333333e-10` | `6.12e-16` / `0.00e+00` | `7.35e-14` / `0.00e+00` | — |
| `(3.1)` | `stirling_corr(1e100)` | `8.33333333e-102` | `8.33333333e-102` | `1.59e-117` | `1.90e-16` | — |
| `(3.2)` | `log1mexp(1e-12)` / `log1mexp(50.0)` | `-27.6310211` / `-1.92874985e-22` | `-27.6310211` / `-1.92874985e-22` | `0.00e+00` | `0.00e+00` | `-27.6310211` / `-1.92874985e-22` |
| `(3.3)` | `log_complement`: dominant `[0, -500, -700]` idx 0 | `-500` | `-500` | `0.00e+00` | `0.00e+00` | — |
| `(3.3)` | `log_complement`: non-dominant `[0, -30, -50]` idx 1 | `-9.35762297e-14` | `-9.35762297e-14` | `1.14e-28` | `1.21e-15` | — |
| `(3.4)` | `log_dt_scaled(3.0, 0, 1, 1e12)` / `(|x|=1e100, df=5)` | `-5.41893853` / `-1377.69136` | `-5.41893853` / `-1377.69136` | `8.88e-16` / `2.27e-13` | `1.64e-16` / `1.65e-16` | `-5.41893853` / `-1377.69136` |
| `(3.5)` | `log_dnct(-10, df=50, ncp=20)` *(opposing tail)* | `-300.4997` | `-300.4997` | `5.68e-13` | `1.89e-15` | **`-32.2369909`** *(268 log-unit failure)* |
| `(3.5)` | `log_dnct(2, df=1e8, ncp=3)` | `-1.41893853` | `-1.41893853` | `8.88e-16` | `6.26e-16` | — |
| `(3.6)` | `log_ndtr(-50)` / `log_ndtr(-1000)` | `-1254.83136` / `-500007.827` | `-1254.83136` / `-500007.827` | `0.00e+00` / `5.82e-11` | `0.00e+00` / `1.16e-16` | `-1254.83136` / `-500007.827` |
| `(3.7)` | `log_norm_ppf(-1e-20)` / `log_norm_ppf(-1e-50)` | `9.26234009` / `14.9333375` | `9.26234009` / `14.9333375` | `5.60e-12` / `1.65e-12` | `6.05e-13` / `1.11e-13` | `9.26234009` / — |
| `(3.7)` | `log_norm_ppf(-1000)` / `log_norm_ppf(-1e6)` | `-44.6157477` / `-1414.20778` | `-44.6157477` / `-1414.20778` | `7.11e-15` / `2.11e-11` | `1.59e-16` / `1.50e-14` | `-44.6157477` / `-1414.20778` |
| `(3.8)` | `log_pbeta_pair(0.5, 0.5, 90000, 10000)` | `-36813.3838` | `-36813.3838` | `7.28e-12` | `1.98e-16` | `-36813.3838` |
| `(3.8)` | `log_pbeta_pair(0.5, 0.5, 5e6, 5e6)` *(GK15 fallback)* | `-0.693147181` | `-0.693147181` | `5.77e-13` | `8.33e-13` | `-0.693147181` |
| `(3.9)` | `inv_log_beta_cdf(-500, 5, 50)` / `(-500, 10, 50)` | `1.86442719e-45` / `1.60494567e-23` | `1.86442719e-45` / `1.60494567e-23` | `4.85e-59` / `4.58e-37` | `2.60e-14` / `2.86e-14` | `1.86442719e-45` / `1.60494567e-23` |
| `(3.9)` | `inv_log_beta_cdf(-500, 30, 50)` / `(-1e-20, 10, 50)` | `1.08883703e-08` / `0.736122324` | `1.08883703e-08` / `0.736122324` | `7.11e-23` / `6.33e-15` | `6.53e-15` / `8.60e-15` | `1.08883703e-08` / — |
| `(3.10)` | `sample_trunc_norm_exact` `[8, 10]` mean / KS $D_{4000}$ | `8.12136809` / `0` | `8.12215525` / `0.0139` | `7.87e-04` / `1.39e-02` | `9.69e-05` / — | — |
| `(3.10)` | `sample_trunc_norm_exact` `[8, 8.01]` mean / KS $D_{4000}$ | `8.0049333` / `0` | `8.00495058` / `0.0131` | `1.73e-05` / `1.31e-02` | `2.16e-06` / — | — |

---

## 6. Known Differences vs. `QUADPACK`, `R stats::integrate`, `Rmath`, `BayesFactor 0.9.12-4.8` & `statrs`

1. **Log-space peak-stabilized quadrature vs. `QUADPACK` / `R stats::integrate`:** `R stats::integrate` wraps `QUADPACK` `dqags`/`dqagi` in linear density space and has no mode-finding or peak shift; on a sharp peak at log-height $-2000$ (width $10^{-4}$), `log(integrate(...))` underflows to `-Inf`, whereas `quad_log_inf` and `quad_log_finite` evaluate `-2008.291401839` to `3.40e-16` relative error. Conversely, `quad_finite` uses raw $|I_K - I_G|$ as its panel error estimate rather than `QUADPACK`'s heuristic `I_asc * min(1, (200 * |I_K - I_G| / I_asc)^(3/2))` and does not apply Wynn's $\epsilon$ algorithm for slowly convergent oscillatory tails (all Bayesian integrands in `jaspBayesCore` are non-negative).
2. **Opposing-tail noncentral $t$ density vs. `Rmath` `dt(..., ncp)`:** `Rmath`'s `dt(-10, df=50, ncp=20, log=TRUE)` evaluates `-32.237` (off by 268 log-units from the true `-300.500` due to CDF-difference cancellation in `Rmath`'s `dnt`), whereas `log_dnct` evaluates Eq. `(3.5)` directly in log-space to `5.68e-13` absolute error.
3. **Log-space tail quantiles vs. `statrs 0.18`:** `statrs::distribution::Normal::inverse_cdf` and `Beta::inverse_cdf` operate on linear probabilities $p \in (0, 1)$, losing all precision when $p < 10^{-16}$ or $1 - p < 10^{-16}$. `log_norm_ppf` and `inv_log_beta_cdf` accept $\ln p$ directly, handling extreme tails such as $\ln p = -10^6$ or $\ln p = -10^{-50}$ without clamping.
4. **Randomized QMC Halton vs. crude Monte Carlo in `BayesFactor 0.9.12-4.8`:** `BayesFactor 0.9.12-4.8` integrates multi-g linear models via plain pseudo-random Monte Carlo ($O(N^{-1/2})$ convergence). `jaspBayesCore` pairs Cranley–Patterson shifted Halton sequences (with 512+ distinct primes, no base wrapping) with $R = 8$ parallel replicates, cutting variance by over an order of magnitude (e.g., `12.3x` variance reduction on the 3D exponential benchmark at $N = 8192$, and `10x`–`380x` on multi-g ANOVA models in Chapter 03).
5. **Deep-tail `log_beta_prefix` parity with `Rmath` `qbeta(..., log.p = TRUE)`:** When $a \ge 10$ and $b \ge 10$, `log_beta_prefix` switches cleanly between `log1p_minus_x(u)` near the mode ($|u| < 0.1$) and direct $\ln z - \ln r - u$ in extreme tails ($|u| \ge 0.1$). This eliminates `f64` $1 + u_a$ underflow when $x \ll a/(a+b)$, achieving `2.86e-14` relative error at $\ln p = -500, a = 10, b = 50$ ($x = 1.605 \times 10^{-23}$) and `6.53e-15` at $\ln p = -500, a = 30, b = 50$, matching both 50-digit `mpmath` and `Rmath` `qbeta(..., log.p = TRUE)` across all regimes while also handling extreme right tails ($\ln p = -10^{-20}$) where linear probability inputs lose precision.

---

## 7. References

- Cranley, R., & Patterson, T. N. L. (1976). Randomization of number theoretic methods for multiple integration. *SIAM Journal on Numerical Analysis*, 13(6), 904–914.
- DiDonato, A. R., & Morris, A. H., Jr. (1992). Algorithm 708: Significant digit computation of the incomplete beta function ratios. *ACM Transactions on Mathematical Software*, 18(3), 360–373.
- Halton, J. H. (1960). On the efficiency of certain quasi-random sequences of points in evaluating multi-dimensional integrals. *Numerische Mathematik*, 2(1), 84–90.
- Ly, A., Verhagen, J., & Wagenmakers, E.-J. (2016). Harold Jeffreys's default Bayes factor hypothesis tests: Explanation, extension, and application in psychology. *Journal of Mathematical Psychology*, 72, 19–32.
- Mächler, M. (2012). Accurately computing $\log(1 - \exp(-|a|))$ assessed by the Rmpfr package. *CRAN Vignette (Rmpfr)*.
- Olver, F. W. J., Olde Daalhuis, A. B., Lozier, D. W., Schneider, B. I., Boisvert, R. F., Clark, C. W., Miller, B. R., Saunders, B. V., Cohl, H. S., & McClain, M. A. (Eds.). *NIST Digital Library of Mathematical Functions (DLMF)*, §5.11 (Stirling), §7.12 (Asymptotic `erfc`), §8.17 (Incomplete Beta continued fraction).
- Piessens, R., de Doncker-Kapenga, E., Überhuber, C. W., & Kahaner, D. K. (1983). *QUADPACK: A Subroutine Package for Automatic Integration*. Springer-Verlag.
- Press, W. H., Teukolsky, S. A., Vetterling, W. T., & Flannery, B. P. (2007). *Numerical Recipes: The Art of Scientific Computing* (3rd ed.), §5.2 (Modified Lentz algorithm) & §6.4 (Incomplete Beta). Cambridge University Press.
- Robert, C. P. (1995). Simulation of truncated normal variables. *Statistics and Computing*, 5(2), 121–125.
- Trefethen, L. N., & Weideman, J. A. C. (2014). The exponentially convergent trapezoidal rule. *SIAM Review*, 56(3), 385–458.
