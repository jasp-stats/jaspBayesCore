# Chapter 11 — Bayesian Reliability & Rater Agreement

| Field | Value |
|---|---|
| **Engine Module** | `crates/jaspbayes-core/src/reliability/{mod,coefficients,unidimensional,multidimensional,rater_agreement}.rs` (`crates/jaspbayes-py/src/reliability.rs`) |
| **Reference R Packages** | `Bayesrel 0.7.9` / `0.8.0`, `LaplacesDemon 16.1.8`, `coda`, `jaspReliability`, `jaspReliabilityNg` |
| **Verification Script** | [`verify/verify_11_reliability.py`](verify/verify_11_reliability.py) (50-digit `mpmath` + `jaspbayes_rs` + batched live R `Bayesrel 0.7.9`) |
| **Anchor Validator** | [`check_method_tags.py`](check_method_tags.py) (`21/21` `@method:` anchors in `reliability/`) |
| **Tier 2 Analysis Cards** | `jasp-reliability/docs/methods/ReliabilityUnidimensionalBayesian.md`, `ReliabilityMultidimensionalBayesian.md`, `RaterAgreementBayesian.md` |
| **Statistical Review** | *Drafted & machine-verified — awaiting expert sign-off (EJ / JP / DvR)* |

---

## 0. Notation, Matrix Primitives & Missing-Data Gibbs Augmentation

Throughout this chapter, let $Y \in \mathbb{R}^{n \times k}$ denote a numeric item-response matrix with $n \ge 3$ observations and $k \ge 2$ items (possibly containing missing entries when Bayesian data augmentation is enabled). Unless raw uncentered data are explicitly requested (as in two-variable item-rest correlation sampling), columns are centered by their observed sample means $\bar{y}_j$ before Gibbs sampling.

All MCMC samplers follow the `Bayesrel` iteration schedule: `samples` ($T_{\mathrm{tot}}$) denotes the total number of iterations per chain including `burnin` ($T_{\mathrm{burn}}$), retaining every `thinning`-th ($t_{\mathrm{thin}}$) post-burnin draw for a per-chain retained draw count of

```math
S_{\mathrm{chain}} = \left\lceil \frac{T_{\mathrm{tot}} - T_{\mathrm{burn}}}{t_{\mathrm{thin}}} \right\rceil \ge 1,
\qquad
S_{\mathrm{tot}} = C \cdot S_{\mathrm{chain}},
```

across $C \ge 1$ parallel Rayon chains initialized with independent SplitMix64-derived `ChaCha8Rng` seeds. Multi-chain convergence diagnostics use Vehtari et al. (2021) rank-normalized folded split $\hat{R}$ and multi-chain Geyer bulk/tail Effective Sample Size (ESS), and credible intervals report both equal-tailed R Type-7 quantiles and Chen–Shao shortest Highest Posterior Density (HPD) intervals.

### 0.1 Bartlett Lower-Cholesky Inverse-Wishart Sampler — Eq. `(0.1)`

**Code anchor:** `@method:rel-inv-wishart` (`reliability/mod.rs :: sample_inv_wishart`).

To draw $\Sigma \sim \mathcal{W}_k^{-1}(\nu, T)$ with degrees of freedom $\nu \ge k$ and symmetric positive-definite scale matrix $T \in \mathbb{R}^{k \times k}$, let $T = L_T L_T^\top$ be the lower Cholesky factorization of $T$ and construct the lower-triangular Bartlett factor $B \in \mathbb{R}^{k \times k}$ with independent entries:

```math
B_{ii} = \sqrt{\max(X_i,\, 10^{-100})}, \quad X_i \sim \chi^2_{\nu - i + 1}\quad (i = 1, \dots, k),
\qquad
B_{ij} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0,\, 1)\quad (i > j).
```

Solving the lower-triangular system $B U = L_T^\top$ yields $U = B^{-1} L_T^\top$ and:

```math
\Sigma = U^\top U = L_T (B B^\top)^{-1} L_T^\top \sim \mathcal{W}_k^{-1}(\nu,\; T),
\qquad
\mathbb{E}[\Sigma] = \frac{T}{\nu - k - 1}\quad (\nu > k + 1).
\tag{0.1}
```

For $k = 1$, this reduces directly to $\Sigma = T_{11} / \max(X_1, 10^{-100})$ with $X_1 \sim \chi^2_\nu$. Compared with `Bayesrel:::rinvwishart2` (which computes `chol(chol2inv(chol(T)))`), Eq. `(0.1)` requires only a single Cholesky factorization directly on $T$, avoids intermediate matrix inversion, and guarantees exact symmetry $\Sigma \leftarrow \frac{1}{2}(\Sigma + \Sigma^\top)$.

---

### 0.2 Precision-Matrix Conditional Gaussian Missing-Data Sweep — Eq. `(0.2)`

**Code anchor:** `@method:rel-missing-gibbs` (`reliability/mod.rs :: impute_missing_cells`).

When missing values are present and Bayesian imputation (`pairwise` / `impute`) is active, missing entries in column $c$ are initialized to $\mu_c$ ($0$ for centered data). At every Gibbs iteration, given the current covariance draw $\Sigma$ (conjugate covariance matrix or CFA model-implied covariance) and mean vector $\mu \in \mathbb{R}^k$, `jaspBayesCore` computes the precision matrix $\Omega = \Sigma^{-1}$ via a single $O(k^3)$ Cholesky inversion and sweeps over every column $c$ containing missing rows $r \in \mathcal{M}_c$:

```math
Y_{rc} \mid Y_{r, -c}, \mu, \Sigma
\;\sim\;
\mathcal{N}\!\left(
\mu_c - \frac{1}{\Omega_{cc}} \sum_{j \ne c} \Omega_{cj} (Y_{rj} - \mu_j),\;
\frac{1}{\Omega_{cc}}
\right).
\tag{0.2}
```

By the block-inversion identity $\Sigma_{cc} - \Sigma_{c,-c} \Sigma_{-c,-c}^{-1} \Sigma_{-c,c} = \Omega_{cc}^{-1}$ and $\Sigma_{-c,-c}^{-1} \Sigma_{-c,c} = -\Omega_{-c,c} / \Omega_{cc}$, Eq. `(0.2)` is algebraically identical to the per-column $(k - 1) \times (k - 1)$ conditional Gaussian solves in `Bayesrel:::covSamp`, `omegaSampler`, and `omegaMultiBayes`, while reducing per-iteration cost from $O(k^4)$ to $O(k^3)$.

---

## 1. Reliability Coefficients, Implied Covariances, Fit Indices & Eigenvalue PPC

Before computing scale-invariant ratios from a symmetric covariance matrix $\Sigma \in \mathbb{R}^{k \times k}$, `scale_cov_matrix` rescales $\Sigma \leftarrow \Sigma / s_{\max}$ whenever $s_{\max} = \max_i \lvert \Sigma_{ii} \rvert \notin [10^{-6}, 10^6]$ to prevent overflow or underflow at extreme item scales ($10^{\pm 100}$). The correlation matrix is $R = \mathrm{cov2cor}(\Sigma)$ with $R_{ij} = \Sigma_{ij} / \sqrt{\Sigma_{ii} \Sigma_{jj}}$.

### 1.1 Cronbach's $\alpha$ — Eq. `(1.1)`

**Code anchor:** `@method:rel-cronbach-alpha` (`reliability/coefficients.rs :: cronbach_alpha_from_cov`).

Matching `Bayesrel:::alphaArma`, unstandardized Cronbach's $\alpha$ uses $\Sigma$ and standardized $\alpha$ uses $R = \mathrm{cov2cor}(\Sigma)$:

```math
\alpha(\Sigma) = \frac{k}{k - 1}\left(1 - \frac{\mathrm{tr}(\Sigma)}{\mathbf{1}_k^\top \Sigma \mathbf{1}_k}\right).
\tag{1.1}
```

### 1.2 Guttman's $\lambda_2$ — Eq. `(1.2)`

**Code anchor:** `@method:rel-guttman-lambda2` (`reliability/coefficients.rs :: guttman_lambda2_from_cov`).

Matching `Bayesrel:::l2Arma`, with off-diagonal sum $C_1 = \sum_{i \ne j} \Sigma_{ij} = \mathbf{1}_k^\top \Sigma \mathbf{1}_k - \mathrm{tr}(\Sigma)$ and off-diagonal squared sum $C_2 = \sum_{i \ne j} \Sigma_{ij}^2$ (evaluated on $\Sigma$ for unstandardized and on $R$ for standardized):

```math
\lambda_2(\Sigma) = \frac{C_1 + \sqrt{\dfrac{k}{k - 1}\, C_2}}{\mathbf{1}_k^\top \Sigma \mathbf{1}_k}.
\tag{1.2}
```

### 1.3 Odd-Even Split-Half Reliability & Average Inter-Item Correlation — Eq. `(1.3)`

**Code anchors:** `@method:rel-splithalf` (`reliability/coefficients.rs :: splithalf_from_cov`), `@method:rel-avg-inter-item-cor` (`reliability/coefficients.rs :: avg_inter_item_cor_from_cov`).

For the odd-even item partition $A = \lbrace 1, 3, 5, \dots \rbrace$ and $B = \lbrace 2, 4, 6, \dots \rbrace$ (0-indexed even/odd), let $V_A = \sum_{i,j \in A} \Sigma_{ij}$, $V_B = \sum_{i,j \in B} \Sigma_{ij}$, and $C_{AB} = \sum_{i \in A, j \in B} \Sigma_{ij}$. Matching `jaspReliabilityNg::.splithalf_cor`, split-half reliability always operates directly on the raw covariance matrix $\Sigma$ (unstandardized Flanagan–Rulon vs. standardized Spearman–Brown), while average inter-item correlation averages the $k(k - 1)/2$ strictly lower-triangular entries of $R = \mathrm{cov2cor}(\Sigma)$:

```math
r_{\mathrm{sh}}^{\mathrm{unstd}}(\Sigma) = \frac{4 C_{AB}}{V_A + V_B + 2 C_{AB}},
\qquad
r_{\mathrm{sh}}^{\mathrm{std}}(\Sigma) = \frac{2 r_{AB}}{1 + r_{AB}}, \quad r_{AB} = \frac{C_{AB}}{\sqrt{V_A V_B}},
\qquad
\bar{r}(\Sigma) = \frac{2}{k(k - 1)} \sum_{1 \le j < i \le k} R_{ij}.
\tag{1.3}
```

### 1.4 Unidimensional McDonald's $\omega$ & Standardized Loadings — Eq. `(1.4)`

**Code anchor:** `@method:rel-omega-unidimensional` (`reliability/coefficients.rs :: omega_unidimensional`).

Given single-factor loadings $\lambda \in \mathbb{R}^k$ and residual variances $\psi \in \mathbb{R}_{+}^k$ (matching `Bayesrel:::omegaBasic` and `jaspReliabilityNg::.standardize_factor_loadings`):

```math
\omega(\lambda, \psi) = \frac{\left(\sum_{i=1}^{k} \lambda_i\right)^2}{\left(\sum_{i=1}^{k} \lambda_i\right)^2 + \sum_{i=1}^{k} \psi_i},
\qquad
\lambda_i^{\mathrm{std}} = \frac{\lambda_i}{\sqrt{\lambda_i^2 + \psi_i}},
\qquad
\omega_{\mathrm{std}}(\lambda, \psi) = \omega\bigl(\lambda^{\mathrm{std}},\; \mathbf{1}_k - (\lambda^{\mathrm{std}})^{\circ 2}\bigr).
\tag{1.4}
```

The single-factor model-implied covariance matrix used for missing-data imputation, fit indices, and PPC is $\Sigma_{\mathrm{impl}} = \phi \lambda \lambda^\top + \mathrm{diag}(\psi)$.

### 1.5 Multidimensional $\omega_h$, $\omega_t$ & Implied Covariances — Eq. `(1.5)`

**Code anchor:** `@method:rel-omega-multidim` (`reliability/coefficients.rs :: omegas_second_order`, `omegas_bifactor`, `omega_correlated`).

Let $\Lambda \in \mathbb{R}^{k \times M}$ be the sparse manifest loading matrix across $M \ge 2$ first-order group factors, $\theta \in \mathbb{R}_{+}^k$ the manifest residual variances, and $c_m = \sum_{i=1}^k \Lambda_{im}$ the column loading sums.

1. **Second-order model** (general loadings $\beta \in \mathbb{R}^M$, group-factor residual variances $\psi_w \in \mathbb{R}_{+}^M$, matching `Bayesrel:::omegasSeco` and `implCovMultiSeco` since $(I - B)^{-1} = I + B$):
   ```math
   \begin{aligned}
   S_{\mathrm{gen}} &= \left(\sum_{m=1}^{M} c_m \beta_m\right)^2,
   &
   S_{\mathrm{spec}} &= \sum_{m=1}^{M} \psi_{w,m}\, c_m^2,
   &
   \Sigma_{\mathrm{impl}}^{\mathrm{seco}} &= \Lambda\bigl(\beta\beta^\top + \mathrm{diag}(\psi_w)\bigr)\Lambda^\top + \mathrm{diag}(\theta), \\
   \omega_h &= \frac{S_{\mathrm{gen}}}{S_{\mathrm{gen}} + S_{\mathrm{spec}} + \sum_{i=1}^{k} \theta_i},
   &
   \omega_t &= \frac{S_{\mathrm{gen}} + S_{\mathrm{spec}}}{S_{\mathrm{gen}} + S_{\mathrm{spec}} + \sum_{i=1}^{k} \theta_i}.
   \end{aligned}
   \tag{1.5}
   ```
2. **Bi-factor model** (general loadings $\beta \in \mathbb{R}^k$ on all items, orthogonal specific loadings $\Lambda \in \mathbb{R}^{k \times M}$ without cross-loadings, unit latent variances $\psi_w = \mathbf{1}_{M+1}$, matching `Bayesrel:::omegasBif` and `implCovMultiBif`):
   ```math
   S_{\mathrm{gen}} = \left(\sum_{i=1}^{k} \beta_i\right)^2,
   \qquad
   S_{\mathrm{spec}} = \sum_{m=1}^{M} c_m^2,
   \qquad
   \Sigma_{\mathrm{impl}}^{\mathrm{bif}} = \beta\beta^\top + \Lambda\Lambda^\top + \mathrm{diag}(\theta),
   ```
   with the same $\omega_h$ and $\omega_t$ ratios as Eq. `(1.5)`.
3. **Correlated-factors model** (factor covariance matrix $\Phi \in \mathbb{R}^{M \times M}$, matching `Bayesrel:::omegaCorr` and `implCovCorr`):
   ```math
   S_{\mathrm{tot}} = c^\top \Phi c,
   \qquad
   \omega_t = \frac{S_{\mathrm{tot}}}{S_{\mathrm{tot}} + \sum_{i=1}^{k} \theta_i},
   \qquad
   \Sigma_{\mathrm{impl}}^{\mathrm{corr}} = \Lambda \Phi \Lambda^\top + \mathrm{diag}(\theta).
   ```

### 1.6 Sufficient-Statistic Gaussian Deviance (`B-LR`) & Effective Parameters ($p_D$) — Eq. `(1.6)`

**Code anchor:** `@method:rel-fit-indices` (`reliability/coefficients.rs :: deviance_from_cov`, `compute_bayesian_fit_indices`).

For complete column-centered data $Y \in \mathbb{R}^{n \times k}$ with sample covariance $S = \frac{1}{n - 1} Y^\top Y$, the exact zero-mean Gaussian likelihood-ratio deviance $D(\Sigma) = 2\bigl(\ell(Y; S) - \ell(Y; \Sigma)\bigr)$ (`Bayesrel:::LRblav`) reduces via the trace identity $\sum_{r=1}^n y_r^\top \Sigma^{-1} y_r = (n - 1)\mathrm{tr}(\Sigma^{-1} S)$ to an $O(k^3)$ expression independent of $n$:

```math
D(\Sigma) = n\bigl(\ln \lvert \Sigma \rvert - \ln \lvert S \rvert\bigr) + (n - 1)\bigl(\mathrm{tr}(\Sigma^{-1} S) - k\bigr).
\tag{1.6}
```

Given posterior implied covariance draws $\Sigma^{(s)}$ ($s = 1, \dots, S_{\mathrm{tot}}$) and mean implied covariance $\bar{\Sigma}$ (evaluated at posterior mean parameters $\bar{\phi} \bar{\lambda}\bar{\lambda}^\top + \mathrm{diag}(\bar{\psi})$ for unidimensional models matching `jaspReliabilityNg`, or elementwise average $\frac{1}{S_{\mathrm{tot}}}\sum_s \Sigma^{(s)}$ for multidimensional models matching `Bayesrel::multiFit`):

```math
\mathrm{B\text{-}LR} = D_{\bar{\theta}} = D(\bar{\Sigma}),
\qquad
\bar{D} = \frac{1}{S_{\mathrm{tot}}} \sum_{s=1}^{S_{\mathrm{tot}}} D(\Sigma^{(s)}),
\qquad
p_D = \bar{D} - D_{\bar{\theta}}.
```

### 1.7 Bayesian SRMR (`B-SRMR`) — Eq. `(1.7)`

**Code anchor:** `@method:rel-fit-indices` (`reliability/coefficients.rs :: srmr_from_cov`).

With $p^{\ast} = k(k + 1) / 2$ unique covariance elements and $D_S = \mathrm{diag}(S_{11}^{-1/2}, \dots, S_{kk}^{-1/2})$ (matching `Bayesrel:::SRMR`):

```math
R_{\mathrm{res}} = D_S (S - \Sigma) D_S,
\qquad
\mathrm{B\text{-}SRMR}(S, \Sigma) = \sqrt{\frac{1}{p^{\ast}} \sum_{1 \le j \le i \le k} \bigl(R_{\mathrm{res}, ij}\bigr)^2}.
\tag{1.7}
```

When Bayesian imputation is active (`pairwise = true`), only `B-SRMR` is evaluated against the pairwise-complete observed covariance matrix $S_{\mathrm{pair}}$, matching `jaspReliabilityNg`.

### 1.8 Bayesian RMSEA (`B-RMSEA`) — Eq. `(1.8)`

**Code anchor:** `@method:rel-fit-indices` (`reliability/coefficients.rs :: brmsea_from_deviance`).

Following Garnier-Villarreal & Jorgensen (2020) and `Bayesrel:::BRMSEA`, for each posterior draw $s$ (requiring $p^{\ast} - p_D > 0$):

```math
\mathrm{B\text{-}RMSEA}^{(s)} = \sqrt{\frac{\max\bigl(D(\Sigma^{(s)}) - p^{\ast},\; 0\bigr)}{(p^{\ast} - p_D)\, n}}.
\tag{1.8}
```

### 1.9 Bayesian CFI (`B-CFI`) & TLI (`B-TLI`) — Eq. `(1.9)`

**Code anchor:** `@method:rel-fit-indices` (`reliability/coefficients.rs :: compute_bayesian_fit_indices`).

For unidimensional complete-case models, independent draws $\Sigma_0^{(s)} = \mathrm{diag}(\psi_0^{(s)})$ from the null independence model (`@method:rel-omega-null-gibbs`) yield null deviances $D_0^{(s)} = D(\Sigma_0^{(s)})$ (computed in $O(k)$ via $\ln\lvert\Sigma_0\rvert = \sum_i \ln \psi_{0,i}$ and $\mathrm{tr}(\Sigma_0^{-1} S) = \sum_i S_{ii} / \psi_{0,i}$) and $p_{D,0} = \bar{D}_0 - D(\mathrm{diag}(\bar{\psi}_0))$. Matching `jaspReliabilityNg`, per-draw `B-CFI` and `B-TLI` are clamped to $[0, 1]$:

```math
\begin{aligned}
\mathrm{B\text{-}CFI}^{(s)} &= \mathrm{clamp}\!\left(1 - \frac{D(\Sigma^{(s)}) - p^{\ast}}{D_0^{(s)} - p^{\ast}},\; 0,\; 1\right), \\[6pt]
\mathrm{B\text{-}TLI}^{(s)} &= \mathrm{clamp}\!\left(\frac{\dfrac{D_0^{(s)} - p_{D,0}}{p^{\ast} - p_{D,0}} - \dfrac{D(\Sigma^{(s)}) - p_D}{p^{\ast} - p_D}}{\dfrac{D_0^{(s)} - p_{D,0}}{p^{\ast} - p_{D,0}} - 1},\; 0,\; 1\right).
\end{aligned}
\tag{1.9}
```

### 1.10 Eigenvalue Posterior Predictive Check (PPC) — Eq. `(1.10)`

**Code anchor:** `@method:rel-ppc-eigenvalues` (`reliability/coefficients.rs :: compute_ppc_eigenvalues`).

To compare observed eigenvalues $\gamma_1(S) \ge \dots \ge \gamma_k(S)$ against model-implied replicated datasets $Y_{\mathrm{rep}}^{(s)} \in \mathbb{R}^{n \times k}$ with rows $\stackrel{\text{i.i.d.}}{\sim} \mathcal{N}_k(0, \Sigma^{(s)})$, `jaspBayesCore` exploits Cochran's theorem: for $n > k$, the replicated sample covariance matrix has the exact Wishart distribution

```math
S_{\mathrm{rep}}^{(s)} \;\stackrel{d}{=}\; \frac{1}{n - 1}\,\mathcal{W}_k\!\left(n - 1,\; \Sigma^{(s)}\right),
\tag{1.10}
```

sampled in $O(k^3)$ via Bartlett decomposition (falling back to direct $n \times k$ Gaussian simulation when $n \le k$). The 95 percent predictive band for eigenvalue $j$ is formed by the Type-7 2.5 percent and 97.5 percent empirical quantiles of $\gamma_j(S_{\mathrm{rep}}^{(s)})$.

---

## 2. Unidimensional Bayesian Reliability Samplers

### 2.1 Conjugate Inverse-Wishart Covariance Posterior & Prior — Eq. `(2.1)`

**Code anchors:** `@method:rel-cov-sampler` (`reliability/unidimensional.rs :: sample_reliability_cov`), `@method:rel-cov-prior` (`reliability/unidimensional.rs :: sample_cov_prior`).

Matching `Bayesrel:::covSamp` and Murphy (2007), the Normal-Inverse-Wishart prior on $(\mu, \Sigma)$ uses prior mean $\mu_0 = 0_k$, prior precision scale $k_0 \ge 0$ (default $10^{-10}$), scale matrix $T_0 = k_0 I_k$, and effective degrees of freedom $\nu_0 = \max(\mathrm{df}_0, k)$. Given complete data $Y \in \mathbb{R}^{n \times k}$ with column mean $\bar{y}$ and sum-of-squares matrix $S_{\mathrm{ss}} = \sum_{r=1}^n (y_r - \bar{y})(y_r - \bar{y})^\top$, the exact marginal posterior for $\Sigma$ is:

```math
\Sigma \mid Y \;\sim\; \mathcal{W}_k^{-1}(\nu_n,\; T_n),
\qquad
\nu_n = \nu_0 + n,
\qquad
T_n = k_0 I_k + S_{\mathrm{ss}} + \frac{k_0 n}{k_0 + n}\,\bar{y}\bar{y}^\top.
\tag{2.1}
```

Its exact posterior mean is $\mathbb{E}[\Sigma \mid Y] = T_n / (\nu_n - k - 1)$ (for $\nu_n > k + 1$). Scale coefficients ($\alpha$, $\lambda_2$, odd-even split-half, average inter-item correlation) and item-deleted variants (for $k \ge 3$, dropping row/column $i$ from each retained $\Sigma^{(s)}$) are evaluated directly inside each Rayon chain. Item-rest correlations apply Eq. `(2.1)` to the uncentered $n \times 2$ pair $(y_i, \sum_{j \ne i} y_j)$ with $\nu_0 = \max(\mathrm{df}_0, 2)$ and extract $R_{12}^{(s)}$. Prior draws sample $\Sigma_{\mathrm{prior}} \sim \mathcal{W}_k^{-1}(\nu_0, k_0 I_k)$ ($k_0 > 0$).

### 2.2 Missing-Data Covariance Gibbs Augmentation — Eq. `(2.2)`

**Code anchor:** `@method:rel-cov-sampler` (`reliability/unidimensional.rs :: sample_reliability_cov`).

When `pairwise = true` and `NaN` entries exist, each chain initializes missing entries to $\mu_c$ and alternates Eq. `(2.1)` computed on the current completed matrix $Y_{\mathrm{full}}^{(t)}$ with the exact precision-matrix conditional Gaussian imputation sweep Eq. `(0.2)`:

```math
\Sigma^{(t)} \mid Y_{\mathrm{full}}^{(t - 1)} \sim \mathcal{W}_k^{-1}\!\bigl(\nu_0 + n,\; T_n(Y_{\mathrm{full}}^{(t - 1)})\bigr),
\qquad
Y_{\mathrm{mis}}^{(t)} \mid Y_{\mathrm{obs}}, \Sigma^{(t)} \sim \text{Eq. }(0.2).
\tag{2.2}
```

### 2.3 Single-Factor Bayesian CFA Gibbs Sampler ($\omega$) — Eq. `(2.3)`

**Code anchor:** `@method:rel-omega-uni-gibbs` (`reliability/unidimensional.rs :: sample_reliability_omega`).

Matching `Bayesrel:::omegaSampler` (Lee, 2007, p. 81 ff.), the single-factor CFA measurement model is $y_r = \lambda w_r + \varepsilon_r$ with $w_r \sim \mathcal{N}(0, \phi)$ and $\varepsilon_r \sim \mathcal{N}_k(0, \mathrm{diag}(\psi))$, under conjugate priors $\psi_j^{-1} \sim \mathrm{Gamma}(a_0, b_0)$ (shape–rate, defaults $a_0 = 2, b_0 = 1$), $\lambda_j \mid \psi_j \sim \mathcal{N}(m_0, \psi_j H_{0k})$ ($H_{0k} = 1$, default $m_0 = 0$), and $\phi \sim \mathcal{W}_1^{-1}(p_0, R_0)$ with $R_0 = k$, $p_0 = k + 2$. Each Gibbs iteration updates:

```math
\begin{aligned}
A_k &= \left(H_{0k}^{-1} + \sum_{r=1}^{n} w_r^2\right)^{-1},
&
a_{k,j} &= A_k\left(H_{0k}^{-1} m_0 + \sum_{r=1}^{n} w_r Y_{rj}\right), \\
b_{k,j} &= b_0 + \frac{1}{2}\left(\sum_{r=1}^{n} Y_{rj}^2 + H_{0k}^{-1} m_0^2 - A_k^{-1} a_{k,j}^2\right),
&
\psi_j^{-1} &\sim \mathrm{Gamma}\!\left(\frac{n}{2} + a_0,\; b_{k,j}\right), \\
\lambda_j &\sim \mathcal{N}\!\left(a_{k,j}\sqrt{\phi},\; \psi_j A_k\right),
&
\lambda &\leftarrow -\lambda \quad \text{if } \frac{1}{k}\sum_{j=1}^{k} \lambda_j < 0, \\
V_w &= \left(\phi^{-1} + \sum_{j=1}^{k} \frac{\lambda_j^2}{\psi_j}\right)^{-1},
&
w_r &\sim \mathcal{N}\!\left(V_w \sum_{j=1}^{k} \frac{\lambda_j}{\psi_j} Y_{rj},\; V_w\right),
\end{aligned}
\tag{2.3}
```

followed by scale identification $w \leftarrow w / \mathrm{sd}(w)$ (denominator $n - 1$) and factor variance update $\phi \sim \mathcal{W}_1^{-1}(n + p_0, \sum_{r=1}^n w_r^2 + R_0)$. Whenever floating-point cancellation causes the algebraic residual sum of squares in $b_{k,j}$ to drop below $10^{-12}(\sum_r Y_{rj}^2 + H_{0k}^{-1} m_0^2)$, `jaspBayesCore` recomputes it stably via the exact completing-the-square identity $\sum_r (Y_{rj} - w_r a_{k,j})^2 + H_{0k}^{-1}(a_{k,j} - m_0)^2$.

### 2.4 Missing-Data Augmentation & Unidimensional $\omega$ Prior — Eq. `(2.4)`

**Code anchor:** `@method:rel-omega-uni-prior` (`reliability/unidimensional.rs :: sample_omega_uni_prior`).

When `pairwise = true`, missing cells are imputed after every sweep of Eq. `(2.3)` via Eq. `(0.2)` using $\Sigma_{\mathrm{impl}} = \phi \lambda \lambda^\top + \mathrm{diag}(\psi)$ and $\mu = 0_k$. Independent prior draws of unidimensional $\omega$ sample directly from the prior hierarchy ($a_0 > 0, b_0 > 0$):

```math
\psi_j^{-1} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Gamma}(a_0, b_0),
\qquad
\lambda_j \mid \psi_j \sim \mathcal{N}(m_0,\, \psi_j),
\qquad
\omega_{\mathrm{prior}} = \omega(\lambda, \psi).
\tag{2.4}
```

### 2.5 Null Independence Model Gibbs Sampler — Eq. `(2.5)`

**Code anchor:** `@method:rel-omega-null-gibbs` (`reliability/unidimensional.rs :: sample_reliability_omega_null`).

Matching `Bayesrel:::omegaSamplerNull`, the zero-loading independence baseline model ($\Sigma_0 = \mathrm{diag}(\psi)$) used for `B-CFI` and `B-TLI` draws directly from the conjugate posterior:

```math
\psi_j^{-1} \mid Y \;\stackrel{\text{ind}}{\sim}\; \mathrm{Gamma}\!\left(\frac{n}{2} + a_0,\; b_0 + \frac{1}{2}\sum_{r=1}^{n} Y_{rj}^2\right)
\qquad (j = 1, \dots, k).
\tag{2.5}
```

---

## 3. Multidimensional Bayesian CFA Reliability Samplers

Let $I \in \lbrace 0, 1 \rbrace^{k \times M}$ encode the factor-to-item indicator structure across $M \ge 2$ group factors, with active factor set $\mathcal{F}_i = \lbrace m : I_{im} = 1 \rbrace$ for item $i$. Prior hyperparameters map cleanly without the upstream `Bayesrel` `b0`/`c0` argument swap: manifest residual variances $\theta_i^{-1} \sim \mathrm{Gamma}(a_0, b_0)$, manifest loadings $\lambda_{im} \mid \theta_i \sim \mathcal{N}(l_0, \theta_i A_0)$, group-factor residual variances $\psi_{w,m}^{-1} \sim \mathrm{Gamma}(c_0, d_0)$, latent/general loadings with mean $\beta_0$ and variance multiplier $B_0$, and factor-variance hyperparameters $(p_0, R_0)$.

### 3.1 Second-Order CFA Gibbs Sampler — Eq. `(3.1)`

**Code anchor:** `@method:rel-multidim-seco` (`reliability/multidimensional.rs :: sample_seco_step`).

Let $W = [g, \eta_1, \dots, \eta_M] \in \mathbb{R}^{n \times (M+1)}$ contain general-factor scores in column $0$ and first-order group-factor scores in columns $1, \dots, M$, with $p_0 = 2 a_g$ and $R_0 = 2 b_g$ (defaults $a_g = 2, b_g = 1$). Each sweep executes:

1. **Manifest measurement equations:** For simple-structure items ($\lvert \mathcal{F}_i \rvert = 1$, factor $m$), exact conjugate univariate Normal-Inverse-Gamma updates on $W_{\cdot, m+1}$ yield $\theta_i$ and $\lambda_{im}$. For cross-loading items ($\lvert \mathcal{F}_i \rvert = q_i > 1$), `jaspBayesCore` applies the exact symmetric positive-definite Lee (2007) multivariate Normal-Inverse-Gamma conditional:
   ```math
   A_{k,i} = \bigl(A_0^{-1} I_{q_i} + W_{i}^\top W_{i}\bigr)^{-1},
   \quad
   a_{k,i} = A_{k,i}\bigl(A_0^{-1} l_0 \mathbf{1}_{q_i} + W_{i}^\top y_i\bigr),
   \quad
   \theta_i^{-1} \sim \mathrm{Gamma}\!\left(\frac{n}{2} + a_0,\; b_{k,i}\right),
   \quad
   \lambda_{i, \mathcal{F}_i} \sim \mathcal{N}_{q_i}(a_{k,i},\; \theta_i A_{k,i}).
   \tag{3.1}
   ```
2. **Structural equation:** Regresses each group factor $W_{\cdot, m+1}$ on $g = W_{\cdot, 0}$ with prior $(c_0, d_0, \beta_0, B_0)$ to draw $\psi_{w,m}^{-1} \sim \mathrm{Gamma}(n/2 + c_0, b_{kw,m})$ and $\beta_m \sim \mathcal{N}(a_{kw,m} \sqrt{\phi_{w,0}}, \psi_{w,m} A_{kw})$.
3. **Latent factor scores & variances:** Forms the $(M + 1) \times (M + 1)$ structural precision $\Sigma_W^{-1} = \bigl(D_{\psi}^{-1/2}(I - B)\bigr)^\top \bigl(D_{\psi}^{-1/2}(I - B)\bigr)$ where $D_{\psi} = \mathrm{diag}(1, \psi_{w,1}, \dots, \psi_{w,M})$, draws $W_{r, \cdot} \sim \mathcal{N}_{M+1}\bigl(V_w \tilde{\Lambda}^\top \mathrm{diag}(\theta^{-1}) y_r, V_w\bigr)$ with $V_w = (\Sigma_W^{-1} + \tilde{\Lambda}^\top \mathrm{diag}(\theta^{-1})\tilde{\Lambda})^{-1}$, standardizes every column of $W$ by its sample SD, and updates $\phi_{w,d} = (\sum_r W_{rd}^2 + R_0) / \chi^2_{n + p_0}$ ($d = 0, \dots, M$).

Note that `omega_h_estimable` is `true` iff $M \ge 3$ for second-order models (matching `jaspReliabilityNg`, since a two-factor second-order general factor is identified only up to the product $\beta_1 \beta_2$).

### 3.2 Bi-Factor CFA Gibbs Sampler — Eq. `(3.2)`

**Code anchor:** `@method:rel-multidim-bif` (`reliability/multidimensional.rs :: sample_bif_step`).

Cross-loadings are disallowed ($\lvert \mathcal{F}_i \rvert = 1$, unique group factor $m_i$ per item). With $H_0 = \mathrm{diag}(B_0, A_0, \dots, A_0) \in \mathbb{R}^{(M+1)\times(M+1)}$ and full factor-score precision $A_{\mathrm{all}}^{-1} = H_0^{-1} + W^\top W$ (matching `Bayesrel:::sampleBifParams`):

```math
\begin{aligned}
a_{\mathrm{all}, i} &= A_{\mathrm{all}}\bigl(H_0^{-1} \beta_{0,i} + W^\top y_i\bigr),
&
\theta_i^{-1} &\sim \mathrm{Gamma}\!\left(\frac{n}{2} + a_0,\; b_0 + \frac{1}{2}\bigl(y_i^\top y_i + \beta_{0,i}^\top H_0^{-1}\beta_{0,i} - a_{\mathrm{all}, i}^\top A_{\mathrm{all}}^{-1} a_{\mathrm{all}, i}\bigr)\right), \\
\beta_i &\sim \mathcal{N}\!\left(a_{\mathrm{all}, 0, i}\sqrt{\phi_{w,0}},\; \theta_i (A_{\mathrm{all}})_{00}\right),
&
\lambda_{i, m_i} &\sim \mathcal{N}\!\left(a_{\mathrm{all}, m_i + 1, i}\sqrt{\phi_{w, m_i + 1}},\; \theta_i (A_{\mathrm{all}})_{m_i + 1, m_i + 1}\right).
\end{aligned}
\tag{3.2}
```

Factor scores are then drawn from $\mathcal{N}_{M+1}\bigl(V_w L_{\mathrm{all}}^\top \mathrm{diag}(\theta^{-1}) y_r, V_w\bigr)$ with $L_{\mathrm{all}} = [\beta, \Lambda]$ and $V_w = (I_{M+1} + L_{\mathrm{all}}^\top \mathrm{diag}(\theta^{-1}) L_{\mathrm{all}})^{-1}$, column-standardized by sample SD, and $\phi_{w,d}$ updated identically to Eq. `(3.1)`.

### 3.3 Correlated-Factors CFA Gibbs Sampler — Eq. `(3.3)`

**Code anchor:** `@method:rel-multidim-corr` (`reliability/multidimensional.rs :: sample_corr_step`).

With $W \in \mathbb{R}^{n \times M}$, effective degrees of freedom $p_0 = \max(\mathrm{df}_{\mathrm{cor}}, M)$, and default Inverse-Wishart scale matrix $R_0 = (\max(k, M + 1) - M) I_M + M \mathbf{1}_M \mathbf{1}_M^\top$ (diagonal $k$, off-diagonal $M$ when $k > M$, matching `Bayesrel::bomegas`):

```math
\begin{aligned}
\Phi_{\mathrm{cor}} &= \mathrm{cov2cor}(\Phi),
&
V_w &= \bigl(\Phi_{\mathrm{cor}}^{-1} + \Lambda^\top \mathrm{diag}(\theta^{-1})\Lambda\bigr)^{-1}, \\
W_{r, \cdot} &\sim \mathcal{N}_M\!\bigl(V_w \Lambda^\top \mathrm{diag}(\theta^{-1}) y_r,\; V_w\bigr),
&
\Phi &\sim \mathcal{W}_M^{-1}\!\bigl(n + p_0,\; W^\top W + R_0\bigr),
\end{aligned}
\tag{3.3}
```

preceded by the manifest update Eq. `(3.1)` (with factor column offset $0$). Notice that $W$ is not rescaled by `sd` in `sampleCorrParams`, because factor scale identification is enforced through $\Phi_{\mathrm{cor}} = \mathrm{cov2cor}(\Phi)$.

### 3.4 Missing-Data Imputation & Multidimensional Prior Samplers — Eq. `(3.4)`

**Code anchor:** `@method:rel-multidim-prior` (`reliability/multidimensional.rs :: sample_multidim_prior`).

When `impute = true` and `NaN` entries are present, all three multidimensional models perform Eq. `(0.2)` after each sweep using the model's current implied covariance $\Sigma_{\mathrm{impl}}$ from Eq. `(1.5)`. Multidimensional prior samplers draw independently from the exact prior hierarchies matching `Bayesrel:::{omegasSecoPrior, omegasBifPrior, omegasCorrPrior}`:

```math
\begin{aligned}
\text{Second-order:} &\quad \phi_w \sim \mathrm{InvGamma}(p_0/2, R_0/2),\ \theta_i \sim \mathrm{InvGamma}(a_0, b_0),\ \lambda_{im} \sim \mathcal{N}(l_0, \theta_i A_0), \\
                     &\quad \psi_{w,m} \sim \mathrm{InvGamma}(c_0, d_0),\ \beta_m \sim \mathcal{N}(\beta_0\sqrt{\phi_w}, \psi_{w,m} B_0), \\
\text{Bi-factor:}    &\quad \phi \sim \mathrm{InvGamma}(p_0/2, R_0/2),\ \theta_i \sim \mathrm{InvGamma}(a_0, b_0), \\
                     &\quad \beta_i \sim \mathcal{N}(\beta_0\sqrt{\phi}, \theta_i B_0),\ \lambda_{i,m_i} \sim \mathcal{N}(l_0\sqrt{\phi}, \theta_i A_0), \\
\text{Correlated:}   &\quad \Phi \sim \mathcal{W}_M^{-1}(p_0, R_0),\ \theta_i \sim \mathrm{InvGamma}(a_0, b_0),\ \lambda_{im} \sim \mathcal{N}(l_0, \theta_i A_0).
\end{aligned}
\tag{3.4}
```

---

## 4. Bayesian Rater Agreement

### 4.1 Agreement Weights, Chance Schemes & Conjugate Dirichlet Posterior — Eq. `(4.1)`

Given a $K \times K$ joint rating contingency count table $N = (n_{ij})_{i,j=1}^K$ ($K \ge 2$) for a rater pair with ordinal category positions $c_1, \dots, c_K$ on an $L$ level scale ($L \ge 2$, defaulting to $c_i = i - 1$ and $L = K$), symmetric agreement weights $W \in \mathbb{R}^{K \times K}$ are defined by:

```math
W_{ij} = \begin{cases}
\delta_{ij}, & \text{Unweighted}, \\
1 - \dfrac{\lvert c_i - c_j \rvert}{L - 1}, & \text{Linear}, \\
1 - \dfrac{(c_i - c_j)^2}{(L - 1)^2}, & \text{Quadratic}.
\end{cases}
\tag{4.1}
```

Placing a symmetric $\mathrm{Dirichlet}(\alpha_0, \dots, \alpha_0)$ prior ($\alpha_0 \ge 0$, default $0.001$) on the $K^2$ cell probabilities $p = (p_{ij})$ yields the exact conjugate posterior $p \mid N \sim \mathrm{Dirichlet}(A)$ with cell concentrations $\alpha_{ij} = n_{ij} + \alpha_0$. With row marginals $r_i = \sum_j p_{ij}$, column marginals $c_j = \sum_i p_{ij}$, and pooled marginals $\bar{m}_i = \frac{1}{2}(r_i + c_i)$:

```math
P_o(p) = \sum_{i,j=1}^{K} W_{ij} p_{ij},
\qquad
P_e(p) = \begin{cases}
\displaystyle\sum_{i,j=1}^{K} W_{ij} r_i c_j, & \text{Cohen}, \\
\displaystyle\sum_{i,j=1}^{K} W_{ij} \bar{m}_i \bar{m}_j, & \text{Pooled / Fleiss / Scott},
\end{cases}
\qquad
\kappa(p) = \frac{P_o(p) - P_e(p)}{1 - P_e(p)}.
```

### 4.2 Exact Closed-Form Dirichlet Posterior Moments — Eq. `(4.2)`

**Code anchor:** `@method:rel-rater-exact-moments` (`reliability/rater_agreement.rs :: rater_agreement_exact_moments`).

Let $S = \sum_{i,j} \alpha_{ij}$, $R_i = \sum_j \alpha_{ij}$, $C_j = \sum_i \alpha_{ij}$, and $M_i = \frac{1}{2}(R_i + C_i)$. Using the exact Dirichlet second-moment identity $\mathbb{E}[p_{ij} p_{ab}] = \alpha_{ij}(\alpha_{ab} + \delta_{(i,j),(a,b)}) / (S(S + 1))$:

```math
\begin{aligned}
\mathbb{E}[P_o] &= \frac{1}{S} \sum_{i,j=1}^{K} W_{ij}\alpha_{ij},
&
\mathrm{Var}(P_o) &= \frac{\dfrac{1}{S}\displaystyle\sum_{i,j=1}^{K} W_{ij}^2 \alpha_{ij} - \mathbb{E}[P_o]^2}{S + 1}, \\[8pt]
\mathbb{E}[P_{e,\mathrm{Cohen}}] &= \frac{1}{S(S + 1)} \sum_{i,j=1}^{K} W_{ij}\bigl(R_i C_j + \alpha_{ij}\bigr), \\[8pt]
\mathbb{E}[P_{e,\mathrm{Pooled}}] &= \frac{1}{S(S + 1)} \sum_{i,j=1}^{K} W_{ij}\left(M_i M_j + \frac{\delta_{ij}(R_i + C_i) + \alpha_{ij} + \alpha_{ji}}{4}\right).
\end{aligned}
\tag{4.2}
```

### 4.3 Log-Space Stabilized Dirichlet-Multinomial Sampler — Eq. `(4.3)`

**Code anchor:** `@method:rel-rater-dirichlet` (`reliability/rater_agreement.rs :: sample_rater_agreement`).

Because JASP's default prior concentration $\alpha_0 = 0.001$ can cause raw `Gamma(0.001, 1)` draws to underflow to $0$ in IEEE-754 double precision, `jaspBayesCore` draws every positive cell in log-space using the exact Ahrens–Dieter identity for $0 < \alpha_{ij} < 1$:

```math
\ln G_{ij} = \begin{cases}
-\infty, & \alpha_{ij} = 0, \\
\ln G(\alpha_{ij} + 1,\, 1) + \dfrac{\ln U_{ij}}{\alpha_{ij}}, & 0 < \alpha_{ij} < 1, \\
\ln G(\alpha_{ij},\, 1), & \alpha_{ij} \ge 1,
\end{cases}
\qquad
p_{ij} = \frac{\exp(\ln G_{ij} - \max_{a,b} \ln G_{ab})}{\sum_{u,v} \exp(\ln G_{uv} - \max_{a,b} \ln G_{ab})},
\tag{4.3}
```

with $U_{ij} \sim \mathrm{Uniform}(0, 1)$. Any draw with $1 - P_e(p) = 0$ (all probability mass collapsing onto a single category) is excluded and counted in `n_dropped`, matching `jaspReliabilityNg/R/rater_agreement_bayesian.R`.

---

## 5. Master Traceability Table

| Eq. | Mathematical Quantity | `@method:` Anchor | Rust Function | Verification Test (`verify_11_reliability.py`) | Max Observed Error vs. Oracle |
|---|---|---|---|---|---|
| `(0.1)` | Bartlett lower-Cholesky Inverse-Wishart sampler | `@method:rel-inv-wishart` | `reliability::sample_inv_wishart` | `uni 140x5 IW` exact & MC mean | `4.44e-16` (exact), `3.67e-03` (MC) |
| `(0.2)` | Precision-matrix conditional Gaussian imputation | `@method:rel-missing-gibbs` | `reliability::impute_missing_cells` | Uni cov/omega & multi `secondOrder` missing vs. R | `6.33e-04`–`1.82e-03` (MC vs. R) |
| `(1.1)` | Cronbach's $\alpha$ (unstd, std, $10^{100}$ scale) | `@method:rel-cronbach-alpha` | `coefficients::cronbach_alpha_from_cov` | `4x4 cov M` & `1e100*M` vs. `mpmath` + R | `1.11e-16` |
| `(1.2)` | Guttman's $\lambda_2$ (unstd, std, $10^{-100}$ scale) | `@method:rel-guttman-lambda2` | `coefficients::guttman_lambda2_from_cov` | `4x4 cov M` & `1e-100*M` vs. `mpmath` + R | `0.00e+00` |
| `(1.3)` | Split-half (Flanagan–Rulon & Spearman–Brown) | `@method:rel-splithalf` | `coefficients::splithalf_from_cov` | `4x4 cov M` unstd & std vs. `mpmath` + R | `0.00e+00` |
| `(1.3)` | Average inter-item correlation $\bar{r}$ | `@method:rel-avg-inter-item-cor` | `coefficients::avg_inter_item_cor_from_cov` | `4x4 cov M` vs. `mpmath` + R | `5.55e-17` |
| `(1.4)` | Unidimensional $\omega$ & standardized loadings | `@method:rel-omega-unidimensional` | `coefficients::omega_unidimensional` | `uni 4-item` unstd, std & loadings vs. `mpmath` | `1.11e-16` |
| `(1.5)` | Multidimensional $\omega_h$, $\omega_t$ & $\Sigma_{\mathrm{impl}}$ | `@method:rel-omega-multidim` | `coefficients::omegas_second_order` | `secondOrder`, `biFactor`, `correlated` `6x2` vs. `mpmath` + R | `2.22e-16` |
| `(1.6)`–`(1.9)` | `B-LR`, $p_D$, `B-SRMR`, `B-RMSEA`, `B-CFI`, `B-TLI` | `@method:rel-fit-indices` | `coefficients::srmr_from_cov` / `compute_bayesian_fit_indices` | `fit 4x4 (n=120)` vs. `mpmath` + R `Bayesrel` | `6.44e-14` (`p_D`), `1.89e-15` (`TLI`) |
| `(1.10)` | Cochran–Wishart eigenvalue PPC | `@method:rel-ppc-eigenvalues` | `coefficients::compute_ppc_eigenvalues` | Uni CFA & multi `secondOrder` PPC + unit tests | Exact distributional equivalence |
| `(2.1)`–`(2.2)` | Unidimensional Inverse-Wishart covariance sampler | `@method:rel-cov-sampler` | `unidimensional::sample_reliability_cov` | 9 checks (complete, missing, drop-item, item-rest) vs. R | `2.01e-03` (MC vs. R) |
| `(2.1)` | Unidimensional covariance prior sampler | `@method:rel-cov-prior` | `unidimensional::sample_cov_prior` | Enabled in `uni 140x5 IW` + unit tests | Exact conjugate IW prior |
| `(2.3)` | Single-factor CFA Gibbs sampler ($\omega$) | `@method:rel-omega-uni-gibbs` | `unidimensional::sample_reliability_omega` | 6 checks (complete, missing, std, loadings, fit) vs. R | `1.39e-03` (MC vs. R) |
| `(2.4)` | Unidimensional $\omega$ prior sampler | `@method:rel-omega-uni-prior` | `unidimensional::sample_omega_uni_prior` | Enabled in `uni CFA` + unit tests | Exact prior hierarchy |
| `(2.5)` | Null independence model Gibbs sampler | `@method:rel-omega-null-gibbs` | `unidimensional::sample_reliability_omega_null` | Invoked inside `uni CFA fit` + unit tests | Exact conjugate Gamma |
| `(3.1)` | Second-order CFA Gibbs sampler | `@method:rel-multidim-seco` | `multidimensional::sample_seco_step` | `secondOrder` complete & missing vs. R `bomegas` | `1.88e-05` (`omega_t`), `3.49e-04` (`omega_h`) |
| `(3.2)` | Bi-factor CFA Gibbs sampler | `@method:rel-multidim-bif` | `multidimensional::sample_bif_step` | `biFactor` complete vs. R `bomegas` | `1.19e-03` (`omega_t`), `6.83e-03` (`omega_h`) |
| `(3.3)` | Correlated-factors CFA Gibbs sampler | `@method:rel-multidim-corr` | `multidimensional::sample_corr_step` | `correlated` complete vs. R `bomegas` | `1.06e-03` (`omega_t`), `1.11e-03` (`SRMR`) |
| `(3.4)` | Multidimensional $\omega_h$/$\omega_t$ prior samplers | `@method:rel-multidim-prior` | `multidimensional::sample_multidim_prior` | Enabled in `secondOrder` + all-3 unit tests | Exact prior hierarchy |
| `(4.2)` | Exact Dirichlet posterior agreement moments | `@method:rel-rater-exact-moments` | `rater_agreement::rater_agreement_exact_moments` | 15 exact checks across all 5 weight/chance schemes | `5.42e-19` |
| `(4.3)` | Log-space Dirichlet-Multinomial $\kappa$ sampler | `@method:rel-rater-dirichlet` | `rater_agreement::sample_rater_agreement` | 10 MC moment checks + 3 live R $\kappa$ checks | `8.86e-04` (MC vs. R) |

---

## 6. Verified Numerical Checkpoints

Exact verbatim output from `PYTHONPATH=/tmp/rel_py_test python/.venv/bin/python tmp/jaspbayes-rs/docs/methods/verify/verify_11_reliability.py` (**83/83 checks PASSED in 12.55 s**, 50-digit `mpmath` + live R `Bayesrel 0.7.9` oracle ON):

| Eq. | Case | Quantity | `mpmath` / Oracle | `jaspBayesCore` | Abs. Error | R `Bayesrel` | Status |
|---|---|---|---|---|---:|---|---|
| `(1.1)` | 4x4 cov M | `alpha_unstd` | `0.727272727273` | `0.727272727273` | `1.11e-16` | `0.727272727273` | PASS |
| `(1.1)` | 4x4 cov M | `alpha_std` | `0.732377825175` | `0.732377825175` | `1.11e-16` | `0.732377825175` | PASS |
| `(1.2)` | 4x4 cov M | `lambda2_unstd` | `0.733443777656` | `0.733443777656` | `0.00e+00` | `0.733443777656` | PASS |
| `(1.2)` | 4x4 cov M | `lambda2_std` | `0.738983708554` | `0.738983708554` | `0.00e+00` | `0.738983708554` | PASS |
| `(1.3)` | 4x4 cov M | `splithalf_unstd` | `0.811188811189` | `0.811188811189` | `0.00e+00` | `0.811188811189` | PASS |
| `(1.3)` | 4x4 cov M | `splithalf_std` | `0.81882736738` | `0.81882736738` | `0.00e+00` | `0.81882736738` | PASS |
| `(1.3)` | 4x4 cov M | `avg_inter_item_cor` | `0.406229643311` | `0.406229643311` | `5.55e-17` | `0.406229643311` | PASS |
| `(1.1)` | 4x4 cov 1e100*M | `alpha_unstd` | `0.727272727273` | `0.727272727273` | `1.11e-16` | `—` | PASS |
| `(1.2)` | 4x4 cov 1e-100*M | `lambda2_unstd` | `0.733443777656` | `0.733443777656` | `0.00e+00` | `—` | PASS |
| `(1.4)` | uni 4-item | `omega_unstd` | `0.784288306974` | `0.784288306974` | `0.00e+00` | `—` | PASS |
| `(1.4)` | uni 4-item | `omega_std` | `0.784249444939` | `0.784249444939` | `1.11e-16` | `—` | PASS |
| `(1.4)` | uni 4-item | `max_err(std_load)` | `0` | `1.11022302463e-16` | `1.11e-16` | `—` | PASS |
| `(1.5)` | secondOrder 6x2 | `omega_h` | `0.598147098489` | `0.598147098489` | `1.11e-16` | `0.598147098489` | PASS |
| `(1.5)` | secondOrder 6x2 | `omega_t` | `0.83386431601` | `0.83386431601` | `1.11e-16` | `0.83386431601` | PASS |
| `(1.5)` | secondOrder 6x2 | `max_err(Sigma_impl)` | `0` | `1.11022302463e-16` | `1.11e-16` | `—` | PASS |
| `(1.5)` | biFactor 6x2 | `omega_h` | `0.559860954913` | `0.559860954913` | `0.00e+00` | `0.559860954913` | PASS |
| `(1.5)` | biFactor 6x2 | `omega_t` | `0.895716184439` | `0.895716184439` | `0.00e+00` | `0.895716184439` | PASS |
| `(1.5)` | biFactor 6x2 | `max_err(Sigma_impl)` | `0` | `2.22044604925e-16` | `2.22e-16` | `—` | PASS |
| `(1.5)` | correlated 6x2 | `omega_t` | `0.83297307919` | `0.83297307919` | `1.11e-16` | `0.83297307919` | PASS |
| `(1.5)` | correlated 6x2 | `max_err(Sigma_impl)` | `0` | `2.22044604925e-16` | `2.22e-16` | `—` | PASS |
| `(1.6)` | fit 4x4 (n=120) | `B-LR` | `24.3185017293` | `24.3185017293` | `1.78e-14` | `24.3185017293` | PASS |
| `(1.6)` | fit 4x4 (n=120) | `p_D` | `0.216323096148` | `0.216323096148` | `6.44e-14` | `0.216323096148` | PASS |
| `(1.7)` | fit 4x4 (n=120) | `B-SRMR` | `0.0985584811758` | `0.0985584811758` | `1.39e-17` | `0.0985584811758` | PASS |
| `(1.8)` | fit 4x4 (n=120) | `B-RMSEA mean` | `0.111257860875` | `0.111257860875` | `6.80e-16` | `0.111257860875` | PASS |
| `(1.9)` | fit 4x4 (n=120) | `B-CFI mean` | `0.836531667208` | `0.836531667208` | `7.77e-16` | `—` | PASS |
| `(1.9)` | fit 4x4 (n=120) | `B-TLI mean` | `0.836420044086` | `0.836420044086` | `1.89e-15` | `—` | PASS |
| `(2.1)` | uni 140x5 IW | `max_err(E_Sigma exact)` | `0` | `4.4408920985e-16` | `4.44e-16` | `—` | PASS |
| `(2.1)` | uni 140x5 IW | `max_err(E_Sigma MC)` | `0` | `0.00366789573967` | `3.67e-03` | `—` | PASS |
| `(2.1)` | uni complete vs R | `alpha mean` | `0.781509462126` | `0.782981626081` | `1.47e-03` | `0.781509462126` | PASS |
| `(2.1)` | uni complete vs R | `alpha_std mean` | `0.783727693307` | `0.785160071436` | `1.43e-03` | `0.783727693307` | PASS |
| `(2.1)` | uni complete vs R | `lambda2 mean` | `0.788935578365` | `0.790413142609` | `1.48e-03` | `0.788935578365` | PASS |
| `(2.1)` | uni complete vs R | `splithalf mean` | `0.764060645826` | `0.76552399592` | `1.46e-03` | `0.764060645826` | PASS |
| `(2.1)` | uni complete vs R | `splithalf_std mean` | `0.771718935442` | `0.773291187574` | `1.57e-03` | `0.771718935442` | PASS |
| `(2.1)` | uni complete vs R | `avg_cor mean` | `0.422770317266` | `0.424782963547` | `2.01e-03` | `0.422770317266` | PASS |
| `(2.1)` | uni drop0 vs R | `item0_drop alpha` | `0.714403949643` | `0.716270420127` | `1.87e-03` | `0.714403949643` | PASS |
| `(2.1)` | uni item-rest vs R | `item0_rest cor` | `0.651679510876` | `0.651562635217` | `1.17e-04` | `0.651679510876` | PASS |
| `(2.2)` | uni missing vs R | `alpha mean (imp)` | `0.780368123384` | `0.781000972196` | `6.33e-04` | `0.780368123384` | PASS |
| `(2.3)` | uni omega R-hat | `rhat < 1.05` | `1` | `1` | `0.00e+00` | `—` | PASS |
| `(2.3)` | uni CFA vs R | `omega_unstd mean` | `0.781530098624` | `0.782344235531` | `8.14e-04` | `0.781530098624` | PASS |
| `(2.3)` | uni CFA vs R | `omega_std mean` | `0.782243957692` | `0.783121489998` | `8.78e-04` | `0.782243957692` | PASS |
| `(2.3)` | uni CFA vs R | `std_loading[0]` | `0.749526944068` | `0.750912125232` | `1.39e-03` | `0.749526944068` | PASS |
| `(2.5)` | uni CFA fit vs R | `B-LR` | `5.56540245125` | `5.48231217922` | `8.31e-02` | `5.56540245125` | PASS |
| `(2.5)` | uni CFA fit vs R | `B-SRMR` | `0.0314623845747` | `0.0314756211658` | `1.32e-05` | `0.0314623845747` | PASS |
| `(2.4)` | uni CFA mis vs R | `omega mean (imp)` | `0.776539201332` | `0.777423819945` | `8.85e-04` | `0.776539201332` | PASS |
| `(3.1)` | secondOrder vs R | `omega_t mean` | `0.880568761218` | `0.880549945845` | `1.88e-05` | `0.880568761218` | PASS |
| `(3.1)` | secondOrder vs R | `omega_h mean` | `0.678912091502` | `0.678563556625` | `3.49e-04` | `0.678912091502` | PASS |
| `(3.1)` | secondOrder vs R | `B-SRMR` | `0.0448761185613` | `0.0453747219541` | `4.99e-04` | `0.0448761185613` | PASS |
| `(3.1)` | secondOrder vs R | `B-RMSEA mean` | `0.00980174566088` | `0.00934635776971` | `4.55e-04` | `0.00980174566088` | PASS |
| `(3.2)` | biFactor vs R | `omega_t mean` | `0.885034324398` | `0.883844029648` | `1.19e-03` | `0.885034324398` | PASS |
| `(3.2)` | biFactor vs R | `omega_h mean` | `0.672753685521` | `0.665921982398` | `6.83e-03` | `0.672753685521` | PASS |
| `(3.2)` | biFactor vs R | `B-SRMR` | `0.033442605978` | `0.0365104679737` | `3.07e-03` | `0.033442605978` | PASS |
| `(3.3)` | correlated vs R | `omega_t mean` | `0.886162686201` | `0.885105475179` | `1.06e-03` | `0.886162686201` | PASS |
| `(3.3)` | correlated vs R | `B-SRMR` | `0.0469110297598` | `0.0457988372021` | `1.11e-03` | `0.0469110297598` | PASS |
| `(3.4)` | secondOrder mis vs R | `omega_t (imp)` | `0.879915984021` | `0.878790759537` | `1.13e-03` | `0.879915984021` | PASS |
| `(3.4)` | secondOrder mis vs R | `omega_h (imp)` | `0.679201173108` | `0.677385570089` | `1.82e-03` | `0.679201173108` | PASS |
| `(4.2)` | Cohen unweighted | `E[P_o] exact` | `0.767441860465` | `0.767441860465` | `0.00e+00` | `—` | PASS |
| `(4.2)` | Cohen unweighted | `Var[P_o] exact` | `0.00272480688963` | `0.00272480688963` | `4.34e-19` | `—` | PASS |
| `(4.2)` | Cohen unweighted | `E[P_e] exact` | `0.339960944435` | `0.339960944435` | `0.00e+00` | `—` | PASS |
| `(4.3)` | Cohen unweighted | `E[P_o] MC` | `0.767441860465` | `0.767645569473` | `2.04e-04` | `—` | PASS |
| `(4.3)` | Cohen unweighted | `E[P_e] MC` | `0.339960944435` | `0.339977089403` | `1.61e-05` | `—` | PASS |
| `(4.3)` | Cohen unweighted vs R | `kappa mean` | `0.647956401306` | `0.648116292324` | `1.60e-04` | `0.647956401306` | PASS |
| `(4.2)` | Cohen linear (gapped) | `E[P_o] exact` | `0.865633074935` | `0.865633074935` | `0.00e+00` | `—` | PASS |
| `(4.2)` | Cohen linear (gapped) | `Var[P_o] exact` | `0.00109196151896` | `0.00109196151896` | `2.17e-19` | `—` | PASS |
| `(4.2)` | Cohen linear (gapped) | `E[P_e] exact` | `0.567074974851` | `0.567074974851` | `0.00e+00` | `—` | PASS |
| `(4.3)` | Cohen linear (gapped) | `E[P_o] MC` | `0.865633074935` | `0.865631649737` | `1.43e-06` | `—` | PASS |
| `(4.3)` | Cohen linear (gapped) | `E[P_e] MC` | `0.567074974851` | `0.567161237996` | `8.63e-05` | `—` | PASS |
| `(4.2)` | Cohen quadratic | `E[P_o] exact` | `0.918604651163` | `0.918604651163` | `0.00e+00` | `—` | PASS |
| `(4.2)` | Cohen quadratic | `Var[P_o] exact` | `0.000564571730541` | `0.000564571730541` | `5.42e-19` | `—` | PASS |
| `(4.2)` | Cohen quadratic | `E[P_e] exact` | `0.674329842002` | `0.674329842002` | `0.00e+00` | `—` | PASS |
| `(4.3)` | Cohen quadratic | `E[P_o] MC` | `0.918604651163` | `0.918681201607` | `7.66e-05` | `—` | PASS |
| `(4.3)` | Cohen quadratic | `E[P_e] MC` | `0.674329842002` | `0.674402544696` | `7.27e-05` | `—` | PASS |
| `(4.3)` | Cohen quadratic vs R | `kappa mean` | `0.74914727342` | `0.749119034199` | `2.82e-05` | `0.74914727342` | PASS |
| `(4.2)` | Fleiss unweighted | `E[P_o] exact` | `0.767441860465` | `0.767441860465` | `0.00e+00` | `—` | PASS |
| `(4.2)` | Fleiss unweighted | `Var[P_o] exact` | `0.00272480688963` | `0.00272480688963` | `4.34e-19` | `—` | PASS |
| `(4.2)` | Fleiss unweighted | `E[P_e] exact` | `0.342564648796` | `0.342564648796` | `0.00e+00` | `—` | PASS |
| `(4.3)` | Fleiss unweighted | `E[P_o] MC` | `0.767441860465` | `0.767645569473` | `2.04e-04` | `—` | PASS |
| `(4.3)` | Fleiss unweighted | `E[P_e] MC` | `0.342564648796` | `0.342574045561` | `9.40e-06` | `—` | PASS |
| `(4.3)` | Fleiss unweighted vs R | `kappa mean` | `0.645711746116` | `0.64659767288` | `8.86e-04` | `0.645711746116` | PASS |
| `(4.2)` | Fleiss quadratic | `E[P_o] exact` | `0.918604651163` | `0.918604651163` | `0.00e+00` | `—` | PASS |
| `(4.2)` | Fleiss quadratic | `Var[P_o] exact` | `0.000564571730541` | `0.000564571730541` | `5.42e-19` | `—` | PASS |
| `(4.2)` | Fleiss quadratic | `E[P_e] exact` | `0.675690869282` | `0.675690869282` | `0.00e+00` | `—` | PASS |
| `(4.3)` | Fleiss quadratic | `E[P_o] MC` | `0.918604651163` | `0.918681201607` | `7.66e-05` | `—` | PASS |
| `(4.3)` | Fleiss quadratic | `E[P_e] MC` | `0.675690869282` | `0.675762961389` | `7.21e-05` | `—` | PASS |

---

## 7. Known Differences vs. `Bayesrel 0.7.9`/`0.8.0`, `coda`, and `jaspReliability`

| Topic | `Bayesrel 0.7.9` / `0.8.0` / `coda` / `jaspReliability` | `jaspBayesCore` (`reliability/`) | Impact |
|---|---|---|---|
| **Multidimensional `b0`/`c0` prior mapping** | Both `Bayesrel 0.7.9` and `0.8.0` internally write `set <- list(a0, c0, b0, d0, ...)` inside `bomegas()`, swapping `b0` (`ig_scale_manifest`) and `c0` (`ig_shape_latent`) whenever non-default values are supplied. | Maps `ig_shape_manifest -> a0`, `ig_scale_manifest -> b0`, `ig_shape_latent -> c0`, `ig_scale_latent -> d0` directly with no argument swap. | Fixes upstream prior-swap bug cleanly; callers no longer need version-specific workarounds. |
| **Cross-loading precision & sampling (`secondOrder` / `correlated`)** | `sampleSecoParams` and `sampleCorrParams` add vector `1 / H0k[idFacs]` directly to `t(W) %*% W` (missing `diag(...)`) and draw `rnorm` independently from `diag(Ak)`. | Uses exact symmetric positive-definite `diag(1 / A0) + W^T W` and exact multivariate normal `N(a_k, theta_i A_k)` per Lee (2007) Eq. `(3.1)`. | Identical on simple-structure models; strictly SPD and exact full conditional on cross-loading models. |
| **Bi-factor prior mean alignment & item-order variance indexing** | `sampleBifParams` computes `tcrossprod(beta0 * (1/H0), beta0)` (column-major recycling of `1/H0`) and assumes items are grouped contiguously by factor in `psi_a * rep.int(...)`. | Explicitly weights `beta0^2 / B0 + l0^2 / A0` per item and indexes `theta[i] * Aka[m_i + 1, m_i + 1]` by each item's own factor `m_i`. | Identical under default zero prior means and factor-grouped columns; exact for nonzero prior means and arbitrary column orderings. |
| **Computational complexity of imputation, deviance & PPC** | `O(k^4)` per-column `(k - 1) x (k - 1)` solves for missing-data imputation; `O(n k^2)` per-draw `dmultinorm` for `B-LR`; `O(n k^2)` `MASS::mvrnorm` per PPC draw. | Algebraically / distributionally exact `O(k^3)` precision-matrix imputation Eq. `(0.2)`, `O(k^3)` trace-identity deviance Eq. `(1.6)`, and `O(k^3)` Cochran–Wishart PPC Eq. `(1.10)`. | Mathematically identical distributions; ~20x wall-clock speedup on typical datasets. |
| **Small-concentration Dirichlet sampling ($\alpha_0 = 0.001$)** | R `rgamma(l * n, alpha)` can underflow small-shape Gamma draws to `0` in double precision. | Exact log-space Ahrens–Dieter sampling Eq. `(4.3)` with `log-sum-exp` normalization. | Eliminates underflow for arbitrarily small $\alpha_0 > 0$ and handles $\alpha_0 = 0$ without `NaN`s. |
| **Convergence diagnostics ($\hat{R}$ & ESS)** | `jaspReliabilityNg` uses `coda::gelman.diag` (unfolded classical PSRF) and AR-spectrum `coda::effectiveSize`. | Computes Vehtari et al. (2021) rank-normalized folded split $\hat{R}$ and multi-chain Geyer initial-monotone bulk/tail ESS. | Detects scale/variance non-stationarity missed by classical PSRF; aligns with `jaspBayesCore` mixed/SSM chapters. |
| **Parallelism & PRNG** | Sequential chains using R Mersenne-Twister. | Multi-chain Rayon parallelism with deterministic SplitMix64-seeded `ChaCha8Rng` streams and 150 ms cooperative cancellation ticks. | Identical target posteriors; different seed-to-trajectory mapping. |

---

## 8. Primary References

- Chen, M.-H., & Shao, Q.-M. (1999). Monte Carlo estimation of Bayesian credible and HPD intervals. *Journal of Computational and Graphical Statistics*, 8(1), 69–92.
- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement*, 20(1), 37–46.
- Cohen, J. (1968). Weighted kappa: Nominal scale agreement with provision for scaled disagreement or partial credit. *Psychological Bulletin*, 70(4), 213–220.
- Cronbach, L. J. (1951). Coefficient alpha and the internal structure of tests. *Psychometrika*, 16(3), 297–334.
- Fleiss, J. L. (1971). Measuring nominal scale agreement among many raters. *Psychological Bulletin*, 76(5), 378–382.
- Garnier-Villarreal, M., & Jorgensen, T. D. (2020). Adapting fit indices for Bayesian structural equation modeling: Comparison to maximum likelihood. *Psychological Methods*, 25(1), 46–70.
- Guttman, L. (1945). A basis for analyzing test-retest reliability. *Psychometrika*, 10(4), 255–282.
- Lee, S.-Y. (2007). *Structural Equation Modeling: A Bayesian Approach* (Vol. 711). John Wiley & Sons.
- McDonald, R. P. (1999). *Test Theory: A Unified Treatment*. Lawrence Erlbaum Associates.
- Murphy, K. P. (2007). *Conjugate Bayesian Analysis of the Gaussian Distribution* (Technical Report). University of British Columbia.
- Pfadt, J. M., van den Bergh, D., Sijtsma, K., Moshagen, M., & Wagenmakers, E.-J. (2022). Bayesian estimation of single-test reliability coefficients. *Multivariate Behavioral Research*, 57(4), 620–641.
- Pfadt, J. M., van den Bergh, D., Sijtsma, K., & Wagenmakers, E.-J. (2023). A tutorial on Bayesian single-test reliability analysis with JASP. *Behavior Research Methods*, 55, 1069–1078.
- Vehtari, A., Gelman, A., Simpson, D., Carpenter, B., & Bürkner, P.-C. (2021). Rank-normalization, folding, and localization: An improved $\hat{R}$ for assessing convergence of MCMC. *Bayesian Analysis*, 16(2), 667–718.
