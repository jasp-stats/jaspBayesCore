# Chapter 15 — Bayes Factor Functions (BFF)

| Field | Value |
|---|---|
| **Engine Module** | `crates/jaspbayes-core/src/bff/mod.rs` |
| **Reference R Packages** | `BFF 5.0.0` (`z_test_BFF`, `t_test_BFF`, `f_test_BFF`, `chi2_test_BFF`), `jaspBFF` |
| **Verification Script** | [`verify/verify_15_bff.py`](verify/verify_15_bff.py) (35-digit `mpmath` + `BFF 5.0.0`) |
| **Anchor Validator** | [`check_method_tags.py`](check_method_tags.py) (`5/5` `@method:` anchors) |
| **Tier 2 Analysis Cards** | `jasp-bff/docs/methods/BayesFactorFunctions.md` |
| **Statistical Review** | *Drafted & machine-verified — awaiting expert sign-off (VEJ / FB / EJ)* |

---

## 0. Non-Local Moment Priors & Shared Special Functions

Bayes Factor Functions (BFF; Johnson, Pramanik, & Shudde, 2023; Datta, Guha, Shudde, & Johnson, 2025) express the Bayes factor $\mathrm{BF}_{10}(\omega)$ as a continuous curve over the standardized prior mode $\omega > 0$ using non-local moment priors parameterized by dispersion order $r \ge 1$ (the scalar Rust kernels also accept $r \ge 0$ so Johnson's 2005 local scaled $\chi^2$ limit at $r = 0$ is exact).

### 0.1 Prior Families & Mode-to-Scale Mappings — Eqs. `(0.1)`–`(0.2)`

1. **Normal-moment prior $J(\tau^2, r)$ for $z$ and $t$ tests — Eq. `(0.1)`:**
   On the noncentrality parameter $\lambda \in \mathbb{R}$, with modes at $\pm \sqrt{2 r \tau^2} = \pm \sqrt{n_{\mathrm{eff}}} \omega$ ($n_{\mathrm{eff}} = n$ for one-sample; $n_{\mathrm{eff}} = n_1 n_2 / (n_1 + n_2)$ for independent samples):

```math
p(\lambda \mid \tau^2, r)
= \frac{\lvert \lambda \rvert^{2r}}{(2\tau^2)^{r + 1/2}\,\Gamma(r + 1/2)}
  \exp\!\left(-\frac{\lambda^2}{2\tau^2}\right),
\qquad
\tau^2(\omega) = \frac{n_{\mathrm{eff}}\,\omega^2}{2r}.
\tag{0.1}
```

   Directional alternatives (`Greater` / `Less`) restrict Eq. `(0.1)` to $\lambda > 0$ or $\lambda < 0$ with normalizing factor $2$.

2. **Non-local Gamma prior for $\chi^2(k)$ and $F(k, m)$ tests — Eq. `(0.2)`:**
   On the noncentrality parameter $\lambda > 0$ with degrees of freedom $k$ ($k = \mathrm{df}$ for $\chi^2$; $k = \mathrm{df}_1$ for $F$), placing the Gamma mode $(k + 2r - 2)\tau^2$ at $n \omega^2$:

```math
p(\lambda \mid \tau^2, k, r)
= \frac{\lambda^{k/2 + r - 1}}{(2\tau^2)^{k/2 + r}\,\Gamma(k/2 + r)}
  \exp\!\left(-\frac{\lambda}{2\tau^2}\right),
\qquad
\tau^2(\omega) = \frac{n\,\omega^2}{k + 2r - 2}.
\tag{0.2}
```

Throughout this chapter, let $a = \tau^2 / (1 + \tau^2) \in (0, 1)$, so $1 - a = (1 + \tau^2)^{-1}$.

### 0.2 Cancellation-Free Helpers (`log_gamma_diff`, `log_hyp1f1_minus_w`)

Internal helpers in `crates/jaspbayes-core/src/bff/mod.rs` prevent overflow and subtraction cancellation across extreme statistics and large degrees of freedom:

- **`log_gamma_diff(v, delta)`:** Evaluates $\ln\Gamma(v + \delta) - \ln\Gamma(v)$ directly via `ln_gamma` for $v < 20$, and via Stirling's correction (`math::special::stirling_corr`) and `math::special::log1p_minus_x` for $v \ge 20$:

```math
\ln\Gamma(v + \delta) - \ln\Gamma(v)
= \delta \ln v
  + v\left[\ln\!\left(1 + \frac{\delta}{v}\right) - \frac{\delta}{v}\right]
  + \left(\delta - \frac{1}{2}\right)\ln\!\left(1 + \frac{\delta}{v}\right)
  + \Delta(v + \delta) - \Delta(v).
```

- **`log_hyp1f1_minus_w(b, r, w)`:** Evaluates $\ln\bigl(e^{-w} {}_1F_1(b + r; b; w)\bigr)$ for $b > 0$, $r \ge 0$, $w \ge 0$:
  1. $w = 0$ or $r = 0$: exact `0.0`.
  2. $\lvert r - 1 \rvert \le 10^{-12}$: exact $\ln(1 + w / b)$ via `ln_1p`.
  3. Integer $r \ge 2$ (`is_pos_int(r)`): Kummer's finite strictly positive polynomial $\ln \sum_{j=0}^{r} \binom{r}{j} w^j / (b)_j$ evaluated in two zero-allocation passes shifted by the maximum log-term.
  4. Fractional $r > 0$ with large $w$ ($w > 60$ and $r \lvert b + r - 1 \rvert < 0.25 w$): DLMF 13.7.2 Kummer asymptotic series $\ln\Gamma(b) - \ln\Gamma(b + r) + r \ln w + \ln \sum_{n=0}^{N} (-r)_n (1 - b - r)_n / (n! w^n)$, accepted only when the relative term size falls below $10^{-15}$ within 40 terms with strictly positive sum $> 0.5$ and without oscillation (subdominant $e^{-w} < 10^{-26}$).
  5. General fractional $r > 0$: strictly positive power series summed outward from its quadratic peak index $j_0$ solving $j^2 + (b - w)j - w(b + r) = 0$ (rationalized when $w < b$ and polished by exact adjacent term-ratio signs), canceling $w$ analytically inside the peak's Poisson factor via `log1p_minus_x` and `stirling_corr` for $j_0 \ge 10$, stopping at $-42$ nats below peak (cap `1_000_000` steps per direction).

---

## 1. Normal $z$ Test BFF

**Code anchor:** `@method:bff-z-logbf10` (`crates/jaspbayes-core/src/bff/mod.rs :: bff_z_logbf10`).

Under $Z \mid \lambda \sim \mathcal{N}(\lambda, 1)$ and $\mathcal{H}_0: \lambda = 0$, completing the square against Eq. `(0.1)` yields $w = \frac{1}{2} a z^2$ and $t_0 = \sqrt{a} z_{\mathrm{dir}}$ ($z_{\mathrm{dir}} = z$ for `Greater`, $-z$ for `Less`).

### 1.1 Two-Sided Exact Formula — Eqs. `(1.1)`–`(1.2)`

```math
\mathrm{BF}_{10}^{(z)}(z;\, \tau^2, r)
= (1 + \tau^2)^{-(r + 1/2)}\,{}_1F_1\!\left(\frac{1}{2} + r;\, \frac{1}{2};\, w\right),
\qquad
w = \frac{1}{2}\, a\, z^2.
\tag{1.1}
```

```math
\ln \mathrm{BF}_{10}^{(z)}(z;\, \tau^2, r)
= -\left(r + \frac{1}{2}\right)\ln(1 + \tau^2)
  + w
  + \ln\!\left(e^{-w}\,{}_1F_1\!\left(\frac{1}{2} + r;\, \frac{1}{2};\, w\right)\right).
\tag{1.2}
```

### 1.2 One-Sided Exact Formula & Mode-Centered Quadrature — Eq. `(1.3)`

```math
\ln \mathrm{BF}_{10,\pm}^{(z)}(z;\, \tau^2, r)
= (1 - r)\ln 2
  + \frac{1}{2}\ln\pi
  - \left(r + \frac{1}{2}\right)\ln(1 + \tau^2)
  - \ln\Gamma\!\left(r + \frac{1}{2}\right)
  + \frac{1}{2} t_0^2
  + \ln I_r(t_0),
\tag{1.3}
```

where $I_r(t_0) = \int_0^\infty y^{2r} \phi(y - t_0) dy$. Evaluation in `log_int_pos_half_normal_moment`:

- $r = 0$: exact $\ln \Phi(t_0)$ via `math::special::log_ndtr`.
- $\lvert r - 1 \rvert \le 10^{-12}$ and $t_0 \ge -2$: exact closed form $(1 + t_0^2)\Phi(t_0) + t_0 \phi(t_0)$ using full 53-bit `libm::erfc(-t0 * FRAC_1_SQRT_2)` (avoiding `statrs::Normal::cdf` approximation error of $8.6 \times 10^{-10}$ near $t_0 = -2$).
- General $r > 0$ or deep opposing tail $t_0 < -2$: shifts $g(y) = 2r \ln y - \frac{1}{2}(y - t_0)^2 - \frac{1}{2}\ln(2\pi)$ by its unique positive mode $y^{\ast}$ solving $y^2 - t_0 y - 2r = 0$ (rationalized as $4r / (\sqrt{t_0^2 + 8r} - t_0)$ when $t_0 < 0$), writes $g(y^{\ast} + d) - g(y^{\ast}) = -\frac{1}{2} d^2 + 2r \bigl(\ln(1 + d/y^{\ast}) - d/y^{\ast}\bigr)$ using `log1p_minus_x`, expands $[\max(-y^{\ast}, -16\sigma_{\mathrm{eff}}), +16\sigma_{\mathrm{eff}}]$ until the drop exceeds $45$ nats, and integrates both sides of $d = 0$ via `math::quad::quad_finite` (`eps_rel = 1e-12`, `max_subdivisions = 128`).

---

## 2. Chi-Squared Test BFF

**Code anchor:** `@method:bff-chi2-logbf10` (`crates/jaspbayes-core/src/bff/mod.rs :: bff_chi2_logbf10`).

Under $H \mid \lambda \sim \chi^2_k(\lambda)$ and Eq. `(0.2)` (with $k = \mathrm{df} > 0$, $h \ge 0$), integrating the Poisson–Gamma mixture yields the exact confluent hypergeometric Bayes factor:

```math
\ln \mathrm{BF}_{10}^{(\chi^2)}(h;\, k, \tau^2, r)
= -\left(\frac{k}{2} + r\right)\ln(1 + \tau^2)
  + w
  + \ln\!\left(e^{-w}\,{}_1F_1\!\left(\frac{k}{2} + r;\, \frac{k}{2};\, w\right)\right),
\qquad
w = \frac{1}{2}\, a\, h.
\tag{2.1}
```

At $k = 1$ and $h = z^2$, Eq. `(2.1)` reduces identically to two-sided Eq. `(1.2)`. At $h = 0$, it returns $-(k/2 + r)\ln(1 + \tau^2)$.

---

## 3. ANOVA $F$ Test BFF

**Code anchor:** `@method:bff-f-logbf10` (`crates/jaspbayes-core/src/bff/mod.rs :: bff_f_logbf10`).

For $F \mid \lambda \sim F_{k, m}(\lambda)$ ($k = \mathrm{df}_1 > 0$, $m = \mathrm{df}_2 > 0$, $f \ge 0$) under Eq. `(0.2)`, set $x = k f / (k f + m)$, $q = a x \in [0, 1)$, and compute $1 - q = [m(1 + \tau^2) + k f] / [(1 + \tau^2)(k f + m)]$ with strictly positive terms (with reciprocal rescaling when $kf \ge 10^{150}$ or $\tau^2 \ge 10^{150}$). Applying Euler's transformation to ${}_2F_1\bigl((k+m)/2, k/2 + r; k/2; q\bigr)$ gives:

```math
\ln \mathrm{BF}_{10}^{(F)}(f;\, k, m, \tau^2, r)
= -\left(\frac{k}{2} + r\right)\ln(1 + \tau^2)
  - \left(\frac{k + m}{2} + r\right)\ln(1 - q)
  + \ln {}_2F_1\!\left(-\frac{m}{2},\, -r;\, \frac{k}{2};\, q\right).
\tag{3.1}
```

`bff_f_logbf10` dispatches across five exact, cancellation-free branches:

1. $f = 0$: exact $-(k/2 + r)\ln(1 + \tau^2)$.
2. $r = 0$: exact $-(k/2)\ln(1 + \tau^2) - \frac{k + m}{2}\ln(1 - q)$.
3. $\lvert r - 1 \rvert \le 10^{-12}$: exact closed form with $\ln\bigl(1 + (m / k) q\bigr)$.
4. **Terminating strictly positive Euler polynomial:** Whenever either ($r \in \mathbb{Z}_{\ge 1}$ and $r \le m / 2$) or ($m / 2 \in \mathbb{Z}_{\ge 1}$ and $m / 2 \le r$), the polynomial in Eq. `(3.1)` terminates at $\min(r, m/2)$ with strictly positive coefficients $(m/2 - i)(r - i) / [(k/2 + i)(i + 1)]$, evaluated in two zero-allocation max-shifted passes.
5. **Fast positive ${}_2F_1$ series ($q \le 0.5$):** Direct sum of ${}_2F_1\bigl((k+m)/2, k/2 + r; k/2; q\bigr)$ (strictly positive terms, stopping past the estimated peak once `term <= 1e-16 * s`, falling through if `term > 1e150`, `s > 1e150`, or `256` terms are exceeded). Typical ANOVA grids ($q \approx 0.02$) converge in ~10 multiplies ($\approx 1.1\ \mu\mathrm{s}$ per point including Python dispatch).
6. **General fractional $r$ fallback (large $q > 0.5$ or overflow):** Exact $\chi^2(k + m)$ mixture shifted by $W = \frac{2d}{1 - q} e^\delta$ ($d = (k + m)/2$), which cancels $-W/2 + qW/2 = -d e^\delta$ analytically before invoking `log_hyp1f1_minus_w` and `math::quad::quad_log_inf` (`eps_rel = 1e-11`, `max_subdivisions = 200`):

```math
\ln \mathrm{BF}_{10}^{(F)}
= -\left(\frac{k}{2} + r\right)\ln(1 + \tau^2) - d\ln(1 - q) + \frac{1}{2}\ln d - \frac{1}{2}\ln(2\pi) - \Delta(d)
  + \ln \int_{-\infty}^{\infty} \exp\!\Bigl[d(1 + \delta - e^\delta) + \ln\!\bigl(e^{-w_\delta} {}_1F_1(k/2 + r;\, k/2;\, w_\delta)\bigr)\Bigr]\, d\delta,
```

where $w_\delta = d \frac{q}{1 - q} e^\delta$ and $1 + \delta - e^\delta$ uses a 5th-order Horner series for $\lvert \delta \rvert < 0.01$.

---

## 4. Student $t$ Test BFF & Exact Polar/Ray Substitution

**Code anchor:** `@method:bff-t-logbf10` (`crates/jaspbayes-core/src/bff/mod.rs :: bff_t_logbf10`).

### 4.1 Two-Sided & Large $\nu$ Delegation — Eq. `(4.1)`

- **Two-sided:** Delegates identically to `bff_f_logbf10(t^2, 1, nu, tau2, r)` since $T^2 \sim F_{1, \nu}(\lambda^2)$.
- **Large degrees of freedom ($\nu > 10^7$):** Delegates asymptotically to `bff_z_logbf10(t, tau2, r, alternative)`.

```math
\ln \mathrm{BF}_{10}^{(t)}(t;\, \nu, \tau^2, r)
= \begin{cases}
\ln \mathrm{BF}_{10}^{(F)}(t^2;\, 1, \nu, \tau^2, r), & \text{two-sided}, \\
\ln \mathrm{BF}_{10,\pm}^{(z)}(t;\, \tau^2, r), & \text{one-sided, } \nu > 10^7.
\end{cases}
\tag{4.1}
```

### 4.2 Exact 1D Polar/Ray Reduction for One-Sided $t$ — Eqs. `(4.2)`–`(4.3)`

For `Greater` ($t_{\mathrm{dir}} = t$) and `Less` ($t_{\mathrm{dir}} = -t$), substitute the exact noncentral $t$ representation (`01-ttests.md`, Eq. `(0.1)`) against the half normal-moment prior $2 p(\lambda \mid \tau^2, r)$ from Eq. `(0.1)`:

```math
\mathrm{BF}_{10,\pm}^{(t)}(t;\, \nu, \tau^2, r)
= \frac{1}{f_t(t_{\mathrm{dir}} \mid \nu)}
  \frac{4\,(\nu/2)^{\nu/2}}{\sqrt{2\pi}\,\Gamma(\nu/2)\,(2\tau^2)^{r + 1/2}\,\Gamma(r + 1/2)}
  \int_0^\infty \int_0^\infty s^\nu \lambda^{2r}
  \exp\!\left(-\frac{1}{2}\left[(\nu + t^2)s^2 - 2 t_{\mathrm{dir}} s \lambda + \frac{1 + \tau^2}{\tau^2}\lambda^2\right]\right) ds\, d\lambda.
```

Rescale to equal-diagonal coordinates $x = \sqrt{\nu + t^2} s$ and $y = \lambda / \sqrt{a}$ (with $a = \tau^2 / (1 + \tau^2)$), so the quadratic form becomes $x^2 - 2\kappa x y + y^2$ with strictly bounded correlation:

```math
\kappa = \frac{t_{\mathrm{dir}}}{\sqrt{\nu + t^2}}\sqrt{\frac{\tau^2}{1 + \tau^2}} \in (-1, 1),
\qquad
1 - \kappa^2 = \frac{\nu(1 + \tau^2) + t^2}{(1 + \tau^2)(\nu + t^2)} > 0.
\tag{4.2}
```

Applying the ray substitution $y = u x$ ($\lambda = \rho s$, $u \in (0, \infty)$, $dy = x du$) integrates $x \in (0, \infty)$ analytically to $\frac{1}{2}\bigl(2 / (1 - 2\kappa u + u^2)\bigr)^{\nu/2 + r + 1}\Gamma(\nu/2 + r + 1)$. Canceling $\nu^{\nu/2}$, $\Gamma(\nu/2)$, $(\nu + t^2)^{-(\nu+1)/2}$, $\tau^{2r+1}$, and $\sqrt{\pi}$ against $f_t(t_{\mathrm{dir}} \mid \nu)$ leaves the single elementary 1D algebraic integral (with $p = \frac{\nu}{2} + r + 1$):

```math
\mathrm{BF}_{10,\pm}^{(t)}(t;\, \nu, \tau^2, r)
= 2\,(1 + \tau^2)^{-(r + 1/2)}\,
  \frac{\Gamma(\nu/2 + r + 1)}{\Gamma(r + 1/2)\,\Gamma((\nu + 1)/2)}
  \int_0^\infty u^{2r}\bigl(1 - 2\kappa u + u^2\bigr)^{-(\nu/2 + r + 1)}\, du.
\tag{4.3}
```

*Sanity checks:* At $t = 0$ ($\kappa = 0$), substituting $z = u^2$ yields $\frac{1}{2} B(r + 1/2, (\nu + 1)/2)$, recovering $(1 + \tau^2)^{-(r + 1/2)}$ exactly; as $\nu \to \infty$ with $u = y / \sqrt{\nu}$, Eq. `(4.3)` converges smoothly to Eq. `(1.3)`.

### 4.3 Cancellation-Free Coordinates ($v = \ln u$ and Bounded $\theta$ Mapping)

Compute $1 - \kappa = (1 - \kappa^2) / (1 + \kappa)$ for $\kappa \ge 0$ (and $1 - \kappa$ directly for $\kappa < 0$), and set $c = (1 - \kappa)/2 \in (0, 1)$, so $1 - 2\kappa e^v + e^{2v} = 4 e^v \bigl(c + \sinh^2(v/2)\bigr)$. In $v = \ln u$ coordinates, $h(v) = (2r + 1)v - p\ln(1 - 2\kappa e^v + e^{2v})$ has a unique analytical mode $u^{\ast} > 0$ solving $(\nu + 1)u^2 - \kappa(\nu - 2r)u - (2r + 1) = 0$ (computing $u^{\ast} - 1 = 2(\kappa - 1)(\nu - 2r) / (2A - B + \Delta)$ and $v^{\ast} = \mathrm{ln1p}(u^{\ast} - 1)$ when $\kappa > 0.9$), with peak curvature $-h''(v^{\ast}) = \frac{p}{2} (c - \kappa S^{\ast}) / (c + S^{\ast})^2$ where $S^{\ast} = \sinh^2(v^{\ast}/2)$.

- **Moderate / opposing $\kappa \le 0.5$:** Integrates $h(v^{\ast} + d) - h(v^{\ast}) = (r - \nu/2)d - p \ln\bigl(1 + \sinh(v^{\ast} + d/2)\sinh(d/2)/(c + S^{\ast})\bigr)$ via `math::quad::quad_log_inf` (`eps_rel = 1e-11`, `max_subdivisions = 200`) with exact tail asymptotics for $\lvert v \rvert \ge 300$.
- **Aligned sharp-peak regime $\kappa > 0.5$:** Applies the bounded trigonometric substitution $\sinh(v/2) = \sqrt{c}\tan\theta$ for $\theta \in (-\pi/2, \pi/2)$, turning arbitrarily narrow peaks as $\kappa \to 1$ into smooth bell curves with $D(\theta) = \sqrt{\cos^2\theta + c \sin^2\theta}$:

```math
g(\theta) = \begin{cases}
(2r - \nu)\ln\bigl(D(\theta) + \sqrt{c}\sin\theta\bigr) + (2\nu + 1)\ln\cos\theta - \ln D(\theta), & \theta \ge 0, \\[4pt]
(\nu - 2r)\ln\bigl(D(\theta) - \sqrt{c}\sin\theta\bigr) + (4r + 1)\ln\cos\theta - \ln D(\theta), & \theta < 0,
\end{cases}
```

integrated via `math::quad::quad_log_finite` (`eps_rel = 1e-11`, `max_subdivisions = 256`) with hint $(\theta^{\ast}, \sigma_\theta)$ derived from the Jacobian $dv/d\theta = 2\sqrt{c} / (\cos\theta D(\theta))$, using `ln_1p` forms for $\lvert \theta \rvert < 0.7$.

---

## 5. Batch Grid Evaluation

**Code anchor:** `@method:bff-grid-eval` (`crates/jaspbayes-core/src/bff/mod.rs :: bff_z_grid`, plus sibling `bff_t_grid`, `bff_f_grid`, and `bff_chi2_grid`).

```math
\lbrace \ln \mathrm{BF}_{10}(\tau_j^2) \rbrace_{j=1}^{M}
\quad \text{evaluated serially for } M < 1024,
\quad \text{or in parallel via Rayon for } M \ge 1024.
\tag{5.1}
```

Thresholding at `RAYON_GRID_THRESHOLD = 1024` avoids thread-pool wake overhead on the standard 300-point BFF curve (`omega = 0.01, 0.02, ..., 3.00`) while scaling cleanly across large custom grids.

---

## 6. Master Traceability Table

| Eq. | Mathematical Quantity | `@method:` Anchor | Rust Function | Verification Test | Max Observed Error vs. Oracle |
|---|---|---|---|---|---|
| `(1.1)`–`(1.3)` | Normal $z$ test $\ln\mathrm{BF}_{10}$ (2-sided & 1-sided) | `@method:bff-z-logbf10` | `bff::bff_z_logbf10` | `verify_15_bff.py` (12 cases), `z_matches_chi2_and_symmetry` | `7.51e-14` |
| `(2.1)` | Chi-squared test $\ln\mathrm{BF}_{10}$ | `@method:bff-chi2-logbf10` | `bff::bff_chi2_logbf10` | `verify_15_bff.py` (6 cases), `f_chi2_limits_and_johnson_2023` | `9.68e-14` |
| `(3.1)` | ANOVA $F$ test $\ln\mathrm{BF}_{10}$ | `@method:bff-f-logbf10` | `bff::bff_f_logbf10` | `verify_15_bff.py` (8 cases), `f_chi2_limits_and_johnson_2023` | `1.33e-15` |
| `(4.1)`–`(4.3)` | Student $t$ test $\ln\mathrm{BF}_{10}$ (2-sided & 1-sided ray) | `@method:bff-t-logbf10` | `bff::bff_t_logbf10` | `verify_15_bff.py` (15 cases), `t_reference_values_and_extreme_kappa` | `1.55e-10` ($\nu = 10^6$); `1.59e-13` ($\nu \le 1000$) |
| `(5.1)` | Batch grid evaluation (serial & Rayon) | `@method:bff-grid-eval` | `bff::bff_z_grid` (+ `t`, `f`, `chi2`) | `verify_15_bff.py` (2 cases), `grid_matches_scalar_both_serial_and_rayon` | `0.00e+00` |

---

## 7. Verified Numerical Checkpoints

Reproduced directly by running `python/.venv/bin/python tmp/jaspbayes-rs/docs/methods/verify/verify_15_bff.py` (35-digit `mpmath` cross-checked against CRAN `BFF 5.0.0`, runtime `6.10s`):

| Eq. | Benchmark Case | Quantity | `mpmath` (35 dps) | `jaspBayesCore` | Abs. Error | `BFF 5.0.0` |
|---|---|---|---:|---:|---:|---:|
| `(1.2)` | $z=2.5, \tau^2=1.7, r=1.0$, `two.sided` | $\ln \mathrm{BF}_{10}$ | `2.074105130` | `2.074105130` | `4.44e-16` | `2.074105130` |
| `(1.2)` | $z=2.5, \tau^2=1.7, r=2.0$, `two.sided` | $\ln \mathrm{BF}_{10}$ | `2.125822447` | `2.125822447` | `4.44e-16` | `2.125822447` |
| `(1.2)` | $z=2.5, \tau^2=1.7, r=1.5$, `two.sided` | $\ln \mathrm{BF}_{10}$ | `2.136152940` | `2.136152940` | `7.55e-15` | `2.136152940` |
| `(1.2)` | $z=2.5, \tau^2=1.7, r=3.7$, `two.sided` | $\ln \mathrm{BF}_{10}$ | `1.783932459` | `1.783932459` | `8.88e-16` | — |
| `(1.2)` | $z=0.0, \tau^2=1.7, r=1.5$, `two.sided` | $\ln \mathrm{BF}_{10}$ | `-1.986503546` | `-1.986503546` | `0.00e+00` | — |
| `(1.2)` | $z=25.0, \tau^2=2.5, r=1.5$, `two.sided` | $\ln \mathrm{BF}_{10}$ | `229.400020591` | `229.400020591` | `0.00e+00` | `NaN` |
| `(1.3)` | $z=2.5, \tau^2=1.7, r=1.0$, `greater` | $\ln \mathrm{BF}_{10}$ | `2.766025442` | `2.766025442` | `2.22e-15` | `2.766025442` |
| `(1.3)` | $z=-2.5, \tau^2=1.7, r=1.0$, `greater` | $\ln \mathrm{BF}_{10}$ | `-3.936651032` | `-3.936651032` | `9.33e-15` | — |
| `(1.3)` | $z=-12.0, \tau^2=1.7, r=1.0$, `greater` | $\ln \mathrm{BF}_{10}$ | `-7.846464268` | `-7.846464268` | `6.22e-15` | `NaN` |
| `(1.3)` | $z=2.5, \tau^2=1.7, r=1.5$, `greater` | $\ln \mathrm{BF}_{10}$ | `2.828883710` | `2.828883710` | `7.51e-14` | `2.828883710` |
| `(1.3)` | $z=-2.4, \tau^2=1.2, r=2.5$, `less` | $\ln \mathrm{BF}_{10}$ | `2.648136660` | `2.648136660` | `1.64e-14` | — |
| `(1.3)` | $z=-2.4, \tau^2=1.2, r=2.5$, `greater` | $\ln \mathrm{BF}_{10}$ | `-5.873782195` | `-5.873782195` | `9.77e-15` | — |
| `(2.1)` | $\chi^2=0.0, k=4, \tau^2=0.9, r=1.5$ | $\ln \mathrm{BF}_{10}$ | `-2.246488602` | `-2.246488602` | `0.00e+00` | — |
| `(2.1)` | $\chi^2=12.6462, k=6, \tau^2=1.1077, r=0.0$ | $\ln \mathrm{BF}_{10}$ | `1.086308083` | `1.086308083` | `2.22e-16` | — |
| `(2.1)` | $\chi^2=12.6462, k=6, \tau^2=1.0, r=1.0$ | $\ln \mathrm{BF}_{10}$ | `1.108677358` | `1.108677358` | `0.00e+00` | `-6.464269089` |
| `(2.1)` | $\chi^2=6.25, k=4, \tau^2=0.9, r=1.5$ | $\ln \mathrm{BF}_{10}$ | `0.040042455` | `0.040042455` | `4.07e-15` | `-4.038367701` |
| `(2.1)` | $\chi^2=25.0, k=12, \tau^2=0.9, r=3.5$ | $\ln \mathrm{BF}_{10}$ | `2.081310266` | `2.081310266` | `9.68e-14` | — |
| `(2.1)` | $\chi^2=200.0, k=5, \tau^2=2.0, r=2.5$ | $\ln \mathrm{BF}_{10}$ | `68.923673286` | `68.923673286` | `1.42e-14` | `1.559393407` |
| `(3.1)` | $F=0, k=2, m=20, \tau^2=1.2, r=1.5$ | $\ln \mathrm{BF}_{10}$ | `-1.971143401` | `-1.971143401` | `0.00e+00` | — |
| `(3.1)` | $F=3.8, k=2, m=57, \tau^2=1.2, r=1.0$ | $\ln \mathrm{BF}_{10}$ | `1.485805704` | `1.485805704` | `1.11e-15` | `1.485805704` |
| `(3.1)` | $F=4.2, k=3, m=12, \tau^2=1.2, r=2.0$ | $\ln \mathrm{BF}_{10}$ | `1.703525705` | `1.703525705` | `4.44e-16` | `1.694907462` |
| `(3.1)` | $F=2.5, k=4, m=4, \tau^2=1.2, r=3.5$ | $\ln \mathrm{BF}_{10}$ | `0.315645961` | `0.315645961` | `3.89e-16` | — |
| `(3.1)` | $F=0.5, k=2, m=47, \tau^2=1.0, r=2.5$ | $\ln \mathrm{BF}_{10}$ | `-1.632605694` | `-1.632605694` | `2.22e-16` | `-1.632605694` |
| `(3.1)` | $F=6.25, k=1, m=3, \tau^2=1.2, r=3.7$ | $\ln \mathrm{BF}_{10}$ | `1.056758770` | `1.056758770` | `1.33e-15` | — |
| `(3.1)` | $F=80, k=3, m=116, \tau^2=50.0, r=2.5$ | $\ln \mathrm{BF}_{10}$ | `58.690531531` | `58.690531531` | `0.00e+00` | `57.910380512` |
| `(3.1)` | $F=2.11, k=6, m=1000000, \tau^2=1.6, r=1.5$ | $\ln \mathrm{BF}_{10}$ | `0.807372834` | `0.807372834` | `1.33e-15` | — |
| `(4.1)` | $t=2.8, \nu=29, \tau^2=0.8, r=1.5$, `two.sided` | $\ln \mathrm{BF}_{10}$ | `2.243581166` | `2.243581166` | `4.44e-16` | `2.243581166` |
| `(4.3)` | $t=0.0, \nu=5, \tau^2=1.7, r=1.0$, `greater` | $\ln \mathrm{BF}_{10}$ | `-1.489877660` | `-1.489877660` | `6.66e-16` | — |
| `(4.3)` | $t=2.8, \nu=29, \tau^2=0.8, r=1.0$, `greater` | $\ln \mathrm{BF}_{10}$ | `2.717774610` | `2.717774610` | `1.59e-13` | `2.717774610` |
| `(4.3)` | $t=2.8, \nu=29, \tau^2=0.8, r=1.5$, `greater` | $\ln \mathrm{BF}_{10}$ | `2.935437378` | `2.935437378` | `6.66e-14` | `2.935437378` |
| `(4.3)` | $t=-2.4, \nu=41, \tau^2=1.2, r=2.5$, `less` | $\ln \mathrm{BF}_{10}$ | `2.508165118` | `2.508165118` | `2.22e-15` | `2.508165118` |
| `(4.3)` | $t=-2.4, \nu=41, \tau^2=1.2, r=2.5$, `greater` | $\ln \mathrm{BF}_{10}$ | `-5.649063629` | `-5.649063629` | `3.55e-15` | `-5.649063629` |
| `(4.3)` | $t=2.5, \nu=2, \tau^2=1.4, r=2.0$, `greater` | $\ln \mathrm{BF}_{10}$ | `1.559653413` | `1.559653413` | `7.55e-15` | — |
| `(4.3)` | $t=3.0, \nu=5, \tau^2=1.4, r=3.0$, `greater` | $\ln \mathrm{BF}_{10}$ | `2.622121136` | `2.622121136` | `4.22e-14` | — |
| `(4.3)` | $t=15.0, \nu=1, \tau^2=100.0, r=1.5$, `greater` | $\ln \mathrm{BF}_{10}$ | `2.934657884` | `2.934657884` | `4.44e-15` | `ERR:Degrees of freedom must be greater than 1. (Total sample size must be greater than 2.)` |
| `(4.3)` | $t=50.0, \nu=2, \tau^2=500.0, r=2.5$, `greater` | $\ln \mathrm{BF}_{10}$ | `7.354206605` | `7.354206605` | `3.55e-15` | — |
| `(4.3)` | $t=-15.0, \nu=1, \tau^2=100.0, r=1.5$, `greater` | $\ln \mathrm{BF}_{10}$ | `-10.831473067` | `-10.831473067` | `5.33e-15` | — |
| `(4.3)` | $t=2.5, \nu=1000, \tau^2=0.5, r=3.0$, `greater` | $\ln \mathrm{BF}_{10}$ | `2.808283995` | `2.808283995` | `1.21e-13` | — |
| `(4.3)` | $t=2.5, \nu=1000000, \tau^2=0.8, r=1.5$, `greater` | $\ln \mathrm{BF}_{10}$ | `2.705508532` | `2.705508532` | `1.55e-10` | — |
| `(4.2)` | Ray vs. $\chi^2(\nu+1)$ mix ($t=2.8, \nu=29, r=1$) | $\ln \mathrm{BF}_{10}$ | `2.717774610` | `2.717774610` | `0.00e+00` | — |
| `(4.1)` | Large $\nu$ delegation ($t=2.5, \nu=2 \times 10^7, r=1.5$) | $\ln \mathrm{BF}_{10}$ | `2.705516065` | `2.705516065` | `5.60e-14` | — |
| `(5.1)` | Grid vs. scalar (serial 300-pt) | $\max \lvert \Delta \rvert$ | `0.000000000` | `0.000000000` | `0.00e+00` | — |
| `(5.1)` | Grid vs. scalar (Rayon 1200-pt) | $\max \lvert \Delta \rvert$ | `0.000000000` | `0.000000000` | `0.00e+00` | — |

---

## 8. Known Differences vs. CRAN `BFF 5.0.0`

1. **Overflow on extreme $z$ tests:** `BFF 5.0.0` evaluates ${}_1F_1$ in linear space and returns `NaN` for $z = 25, \tau^2 = 2.5, r = 1.5$ and opposing tail $z = -12, \tau^2 = 1.7, r = 1.0$. `jaspBayesCore` operates strictly in log space and matches 35-digit `mpmath` to `0.00e+00` (`229.400020591`) and `6.22e-15` (`-7.846464268`).
2. **Bug in `BFF:::BFF_chi2_test` (`1 + tau2^2` typo):** `BFF 5.0.0` computes `tau2 * chi2_stat / (2 * (1 + tau2^2))` instead of `tau2 * chi2_stat / (2 * (1 + tau2))` (the denominator should be linear in $\tau^2$, matching $a = \tau^2/(1+\tau^2)$). For $\tau^2 = 1$ these coincide (`BFF:::BFF_chi2_test(1.0, 12.6462, 6, 1.0)` returns `1.108677`, exact), whereas at $\tau^2 = 2, \chi^2 = 200, k = 5, r = 2.5$, calling `BFF:::BFF_chi2_test` directly returns `41.07019` instead of the exact `68.923673286`.
3. **Gamma mode-to-scale parameterization in `chi2_test_BFF` and `f_test_BFF`:** `BFF:::get_count_tau2` multiplies Eq. `(0.2)` by an extra factor of $k$ ($\tau^2 = n k w^2 / (k + 2r - 2)$), and `BFF:::get_linear_tau2` multiplies by $k / 2$ ($\tau^2 = n k w^2 / [2(k + 2r - 2)]$). Consequently, `f_test_BFF` matches `jaspBayesCore` to 9 digits whenever $k = 2$ (e.g., `1.485805704` and `-1.632605694`), while diverging when $k \neq 2$ (e.g., `1.694907462` vs. `1.703525705` at $k = 3$); `chi2_test_BFF` diverges whenever $k \neq 1$ (e.g., `-6.464269089` vs. `1.108677358` at $k = 6, \tau^2 = 1.0$, and `1.559393407` vs. `68.923673286` at $k = 5, \tau^2 = 2.0$, which compounds items 2 and 3). Directly calling `BFF:::BFF_f_test(1.2, 4.2, 3, 12, 2.0)` returns `1.703526`, confirming exact agreement with Eq. `(3.1)` at matching $\tau^2$.
4. **Degree-of-freedom floor for $t$ tests:** `BFF 5.0.0` rejects $\nu = 1$ (`n = 2` one-sample) with an error; `jaspBayesCore` evaluates Eq. `(4.3)` exactly for any finite $\nu > 0$ (e.g., `2.934657884` at $t = 15, \nu = 1, \tau^2 = 100, r = 1.5$, error `4.44e-15`).
5. **Exact polar/ray 1D integration & fast ${}_2F_1$:** All one-sided $t$ evaluations use deterministic 1D quadrature over Eq. `(4.3)` with no nested 2D quadrature, and `bff_f_logbf10` evaluates moderate $q$ cases via the exact positive ${}_2F_1$ series in microseconds.

---

## 9. References

- Datta, S., Guha, R., Shudde, R., & Johnson, V. E. (2025). Bayes factors functions based on test statistics and non-local moment prior densities. *Statistics & Probability Letters*, 219, 110330.
- Johnson, V. E. (2005). Bayes factors based on test statistics. *Journal of the Royal Statistical Society: Series B*, 67(5), 689–701.
- Johnson, V. E., Pramanik, S., & Shudde, R. (2023). Bayes factor functions for reporting outcomes of hypothesis tests. *Proceedings of the National Academy of Sciences*, 120(8), e2217331120.
- Shudde, R., Bartoš, F., Datta, S., Guha, R., Pramanik, S., & Johnson, V. E. (2023). *BFF: An R package to calculate Bayes Factor Functions* (R package version 5.0.0). https://github.com/rshudde/BFF
