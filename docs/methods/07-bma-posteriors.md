# Chapter 07 — Bayesian Model Averaging & Posterior Summarization

| Field | Value |
|---|---|
| **Engine Module** | `crates/jaspbayes-core/src/{bma,posterior}.rs` |
| **Reference R Packages** | `BAS 2.1.0` (`bas.lm` posterior & inclusion probabilities), `coda 0.19.4.1` (`HPDinterval`), `stats` (`quantile(..., type = 7)`, `bw.nrd0`), `jaspAnova`, `jaspRegression` |
| **Verification Script** | [`verify/verify_07_bma_posteriors.py`](verify/verify_07_bma_posteriors.py) (50-digit `mpmath` + `coda 0.19.4.1`, `stats`, and `BAS 2.1.0`) |
| **Anchor Validator** | [`check_method_tags.py`](check_method_tags.py) (`10/10` `@method:` anchors in `bma.rs` & `posterior.rs`) |
| **Tier 2 Workflow & Analysis Cards** | `jasp-bayes/docs/WORKFLOWS.md`, `jasp-anova/docs/methods/AnovaBayesian.md`, `AnovaRepeatedMeasuresBayesian.md` |
| **Statistical Review** | *Drafted & machine-verified — awaiting expert sign-off (EJ / FB / DvR)* |

---

## 0. Log-Space Arithmetic Primitives

All model-comparison and inclusion-evidence calculations in `crates/jaspbayes-core/src/bma.rs` operate strictly in log-space using three overflow- and cancellation-safe primitives (`logsumexp`, `logaddexp`, `safe_exp`) so extreme Bayes factors (e.g., $\ln \mathrm{BF} = +100$ or $-200$) never suffer IEEE-754 underflow, overflow, or $1 - p$ catastrophic cancellation.

### 0.1 Finite-Filtered `logsumexp`, `logaddexp`, and `safe_exp` — Eq. `(0.1)`–`(0.3)`

Given a slice $x = (x_0, \dots, x_{n-1}) \in \mathbb{R}^n$, let $\mathcal{F} = \lbrace i : x_i \text{ is finite}\rbrace$. When $\mathcal{F} \neq \emptyset$ with $m = \max_{i \in \mathcal{F}} x_i$, `logsumexp` evaluates:

```math
\mathrm{logsumexp}(x) = \begin{cases}
m + \ln \displaystyle\sum_{i \in \mathcal{F}} \exp(x_i - m) & \text{if } \mathcal{F} \neq \emptyset, \\[10pt]
-\infty & \text{if } \mathcal{F} = \emptyset.
\end{cases}
\tag{0.1}
```

Note that non-finite entries ($-\infty$, $+\infty$, $\mathrm{NaN}$) are ignored when scanning $\mathcal{F}$ so impossible models with log-probability $-\infty$ drop out cleanly. Pairwise log-addition `logaddexp(a, b)` uses `ln_1p` for maximum relative accuracy when $a \approx b$ and preserves exact IEEE-754 non-finite semantics:

```math
\mathrm{logaddexp}(a, b) = \begin{cases}
\max(a, b) + \ln\!\bigl(1 + \exp(-\lvert a - b \rvert)\bigr) & \text{if } a, b \text{ finite}, \\[4pt]
b & \text{if } a = -\infty,\; b \text{ finite}, \\[4pt]
a & \text{if } b = -\infty,\; a \text{ finite}, \\[4pt]
+\infty & \text{if } a = +\infty \text{ or } b = +\infty \text{ (and neither is } \mathrm{NaN}\text{)}, \\[4pt]
\mathrm{NaN} & \text{if } a \text{ or } b \text{ is } \mathrm{NaN}.
\end{cases}
\tag{0.2}
```

Exponentiation back to linear probability or Bayes-factor scale uses `safe_exp` ($\exp_{\mathrm{safe}}$) with explicit `f64` overflow/underflow guard thresholds:

```math
\exp_{\mathrm{safe}}(x) = \begin{cases}
\mathrm{NaN} & \text{if } x \text{ is } \mathrm{NaN}, \\
+\infty & \text{if } x \ge 709.78, \\
0.0 & \text{if } x \le -745.0, \\
e^x & \text{otherwise.}
\end{cases}
\tag{0.3}
```

---

## 1. Cancellation-Free Model Posteriors & Model Odds

**Code anchor:** `@method:bma-model-posteriors` (`crates/jaspbayes-core/src/bma.rs :: compute_model_posteriors`).

### 1.1 Log-Space Prior & Posterior Normalization — Eq. `(1.1)`–`(1.2)`

Consider a finite model space $\mathcal{M} = \lbrace M_0, \dots, M_{M-1}\rbrace$ with input log-evidences $\ell = (\ell_0, \dots, \ell_{M-1})$ (either log marginal likelihoods $\ln m(y \mid M_i)$ or log-Bayes factors relative to any common reference model) and non-negative prior weights $w^{\mathrm{prior}} = (w_0^{\mathrm{prior}}, \dots, w_{M-1}^{\mathrm{prior}})$ (mismatched lengths return `BfError::InvalidInput`).

Raw log-priors are initialized as $\tilde{\pi}_i = \ln w_i^{\mathrm{prior}}$ when $w_i^{\mathrm{prior}}$ is finite and strictly positive, and $-\infty$ otherwise. Setting $Z_{\pi} = \mathrm{logsumexp}(\tilde{\pi})$, if $Z_{\pi}$ is finite then normalized log-priors and prior probabilities are $\ln P(M_i) = \tilde{\pi}_i - Z_{\pi}$ (for finite $\tilde{\pi}_i$, else $-\infty$) and $P(M_i) = \exp_{\mathrm{safe}}(\ln P(M_i))$ (via `safe_exp`, Eq. `(0.3)`); if $Z_{\pi}$ is non-finite, $P(M_i) = 0$ for all $i$. Unnormalized log-posteriors are $\tilde{\eta}_i = \ln P(M_i) + \ell_i$ whenever both terms are finite (else $-\infty$). Letting $Z_{\mathrm{po}} = \mathrm{logsumexp}(\tilde{\eta})$:

```math
\ln P(M_i \mid y) = \tilde{\eta}_i - Z_{\mathrm{po}},
\qquad
P(M_i \mid y) = \exp_{\mathrm{safe}}\bigl(\ln P(M_i \mid y)\bigr)
\qquad (\tilde{\eta}_i \text{ finite}),
\tag{1.1}
```

with $\ln P(M_i \mid y) = -\infty$ and $P(M_i \mid y) = 0$ for models with non-finite $\tilde{\eta}_i$ (and all entries set to $\mathrm{NaN}$ if $Z_{\mathrm{po}}$ is non-finite).

**Shift invariance & pairwise Bayes factors:** Adding any finite constant $c$ to every $\ell_i$ shifts $Z_{\mathrm{po}} \mapsto Z_{\mathrm{po}} + c$, leaving $\ln P(M_i \mid y)$, $P(M_i \mid y)$, and $\ln \mathrm{BF}_{M_i}$ strictly invariant. `ModelPosteriorsResult` returns `log_prior_probs`, `log_post_probs`, `prior_probs`, `post_probs`, `bf_m`, and `log_bf_m`; callers obtain pairwise Bayes factors relative to any baseline model $M_0$ (e.g., null or top model) directly from log-evidence differences:

```math
\ln \mathrm{BF}_{i0} = \ell_i - \ell_0,
\qquad
\mathrm{BF}_{i0} = \exp_{\mathrm{safe}}(\ell_i - \ell_0),
\qquad
\mathrm{BF}_{0i} = \exp_{\mathrm{safe}}(\ell_0 - \ell_i).
\tag{1.2}
```

### 1.2 $O(M)$ Prefix/Suffix Leave-One-Out Model Odds $\mathrm{BF}_{M_i}$ — Eq. `(1.3)`–`(1.4)`

The model-odds Bayes factor $\mathrm{BF}_{M_i}$ measures the change from prior odds to posterior odds for model $M_i$ against all other models $\neg M_i = \mathcal{M} \setminus \lbrace M_i \rbrace$. Evaluating the complement via linear subtraction $1 - P(M_i \mid y)$ fails catastrophically whenever one model dominates ($P(M_i \mid y) > 1 - 10^{-16}$, such as $\ell = [0, 100]$ where `1.0 - 1.0 == 0.0` in `f64`).

Instead, `compute_model_posteriors` performs two linear passes over $i \in \lbrace 0, \dots, M - 1\rbrace$ using `logaddexp` (Eq. `(0.2)`) to build prefix arrays $L^{\mathrm{po}}, L^{\mathrm{pr}}$ and suffix arrays $R^{\mathrm{po}}, R^{\mathrm{pr}}$ of length $M + 1$ initialized to $-\infty$:

```math
\begin{aligned}
L_0^{\mathrm{po}} &= -\infty, &
L_{i+1}^{\mathrm{po}} &= \mathrm{logaddexp}\bigl(L_i^{\mathrm{po}},\, \ln P(M_i \mid y)\bigr), \\
R_M^{\mathrm{po}} &= -\infty, &
R_i^{\mathrm{po}} &= \mathrm{logaddexp}\bigl(R_{i+1}^{\mathrm{po}},\, \ln P(M_i \mid y)\bigr), \\[6pt]
\ln P(\neg M_i \mid y) &= \mathrm{logaddexp}\bigl(L_i^{\mathrm{po}},\, R_{i+1}^{\mathrm{po}}\bigr), &
\ln P(\neg M_i) &= \mathrm{logaddexp}\bigl(L_i^{\mathrm{pr}},\, R_{i+1}^{\mathrm{pr}}\bigr).
\end{aligned}
\tag{1.3}
```

Both leave-one-out log-complements are obtained in $O(M)$ total time without ever computing $1 - p$. The log model odds follow directly as:

```math
\ln \mathrm{BF}_{M_i}
= \Bigl(\ln P(M_i \mid y) - \ln P(\neg M_i \mid y)\Bigr)
  - \Bigl(\ln P(M_i) - \ln P(\neg M_i)\Bigr),
\qquad
\mathrm{BF}_{M_i} = \exp_{\mathrm{safe}}(\ln \mathrm{BF}_{M_i}).
\tag{1.4}
```

**Exact edge-case rules in `compute_model_posteriors`:**
- If $\ln P(M_i \mid y)$ is non-finite or $P(M_i) \notin (0, 1)$ (covering single-model spaces $M = 1$ where $P(M_0) = 1$, zero-prior models, and non-finite posteriors), both `log_bf_m[i]` and `bf_m[i]` remain `NaN`.
- If $\ln P(M_i \mid y)$ is finite and $P(M_i) \in (0, 1)$, but either leave-one-out log-complement is $-\infty$ (all competing models have zero posterior mass), `log_bf_m[i] = +inf` and `bf_m[i] = +inf`.
- Even on extreme evidence scales $\ell = [0, 100, 100.5, -200]$ (spanning $e^{300.5}$ in relative likelihood), Eq. `(1.3)`–`(1.4)` achieves `0.00e+00` to `2.22e-16` absolute error against 50-digit `mpmath`.

---

## 2. Effect Inclusion Bayes Factors: All Models vs. Matched Models

Let $W \in \lbrace 0, 1\rbrace^{M \times p}$ denote the row-major binary model-term indicator matrix (`which_flat` of length $M \cdot p$, where $W_{i,j} > 0$ indicates that term $j$ is included in model $M_i$). Both `inclusion_bfs` and `matched_inclusion_bfs` validate that `which_flat.len() == n_models * p` and `log_post_probs.len() == log_prior_probs.len() == n_models` (otherwise returning `BfError::InvalidInput`).

### 2.1 All-Models Inclusion Bayes Factor (`inclusion_bfs`) — Eq. `(2.1)`–`(2.2)`

**Code anchor:** `@method:bma-inclusion-bfs` (`crates/jaspbayes-core/src/bma.rs :: inclusion_bfs`).

For each term $j \in \lbrace 0, \dots, p - 1\rbrace$:
- If `forced_mask` is supplied and `forced_mask[j] == true`, the term is forced into every model and returns $P_{\mathrm{incl}}^{\mathrm{prior}} = 1$, $P_{\mathrm{excl}}^{\mathrm{prior}} = 0$, $P_{\mathrm{incl}} = 1$, $P_{\mathrm{excl}} = 0$, $\mathrm{BF}_{\mathrm{incl}} = 1$, $\ln \mathrm{BF}_{\mathrm{incl}} = 0$.
- Otherwise, partition $\mathcal{M}$ into included models $I_j = \lbrace i : W_{i,j} > 0\rbrace$ and excluded models $E_j = \lbrace i : W_{i,j} = 0\rbrace$, and sum both partitions independently in log-space (never subtracting $1 - P_{\mathrm{incl}}$):

```math
\begin{aligned}
\ell_{\mathrm{in}}^{\mathrm{pr}}(j) &= \mathrm{logsumexp}_{i \in I_j}\ln P(M_i), &
\ell_{\mathrm{ex}}^{\mathrm{pr}}(j) &= \mathrm{logsumexp}_{i \in E_j}\ln P(M_i), \\
\ell_{\mathrm{in}}^{\mathrm{po}}(j) &= \mathrm{logsumexp}_{i \in I_j}\ln P(M_i \mid y), &
\ell_{\mathrm{ex}}^{\mathrm{po}}(j) &= \mathrm{logsumexp}_{i \in E_j}\ln P(M_i \mid y),
\end{aligned}
\tag{2.1}
```

with linear-scale probabilities $P_{\mathrm{incl}}^{\mathrm{prior}} = \exp_{\mathrm{safe}}(\ell_{\mathrm{in}}^{\mathrm{pr}})$, $P_{\mathrm{excl}}^{\mathrm{prior}} = \exp_{\mathrm{safe}}(\ell_{\mathrm{ex}}^{\mathrm{pr}})$, $P_{\mathrm{incl}} = \exp_{\mathrm{safe}}(\ell_{\mathrm{in}}^{\mathrm{po}})$, and $P_{\mathrm{excl}} = \exp_{\mathrm{safe}}(\ell_{\mathrm{ex}}^{\mathrm{po}})$ via `safe_exp`. The inclusion Bayes factor across all models is:

```math
\ln \mathrm{BF}_{\mathrm{incl}}(j)
= \Bigl(\ell_{\mathrm{in}}^{\mathrm{po}}(j) - \ell_{\mathrm{ex}}^{\mathrm{po}}(j)\Bigr)
  - \Bigl(\ell_{\mathrm{in}}^{\mathrm{pr}}(j) - \ell_{\mathrm{ex}}^{\mathrm{pr}}(j)\Bigr),
\qquad
\mathrm{BF}_{\mathrm{incl}}(j) = \exp_{\mathrm{safe}}\bigl(\ln \mathrm{BF}_{\mathrm{incl}}(j)\bigr).
\tag{2.2}
```

**Edge cases:** If either prior log-sum is non-finite (term included in all or none of the positive-prior models), `log_bf_incl[j] = 0.0` and `bf_incl[j] = 1.0`. Otherwise, if $\ell_{\mathrm{in}}^{\mathrm{po}}(j)$ is non-finite, `log_bf_incl[j] = -inf`, `bf_incl[j] = 0.0`; if $\ell_{\mathrm{ex}}^{\mathrm{po}}(j)$ is non-finite, `log_bf_incl[j] = +inf`, `bf_incl[j] = +inf`.

### 2.2 Matched-Models Inclusion Bayes Factor (`matched_inclusion_bfs`) — Eq. `(2.3)`–`(2.5)`

**Code anchor:** `@method:bma-matched-inclusion-bfs` (`crates/jaspbayes-core/src/bma.rs :: matched_inclusion_bfs`).

In hierarchical factorial or regression designs with interactions, all-models $\mathrm{BF}_{\mathrm{incl}}$ can confound a main effect $A$ with higher-order interactions $A:B$ because marginality forbids $A:B$ from appearing without $A$. Following Sebastiaan Mathôt's matched-models rule (Hinne et al., 2020; van den Bergh et al., 2020), `matched_inclusion_bfs` compares only pairs of models that differ **solely** by the inclusion of term $j$.

1. **Hardcoded intercept convention (`j == 0`):** Column $0$ is unconditionally treated as the forced intercept (`p_incl_prior[0] = 1.0`, `p_excl_prior[0] = 0.0`, `p_incl[0] = 1.0`, `p_excl[0] = 0.0`, `bf_incl[0] = 1.0`, `log_bf_incl[0] = 0.0`).
2. **Exact Hamming distance 1 partner matching (`j >= 1`):** All model indicator rows $w_i \in \lbrace 0, 1\rbrace^p$ are indexed in a `HashMap<&[u8], usize>` in $O(M p)$ time (assuming unique rows in $W$). For each term $j \ge 1$ and each model $i$ with $W_{i,j} = 0$, the algorithm flips coordinate $j$ to $1$ ($w' = w_i + e_j$) and checks membership in the hash map, forming the exact Hamming distance 1 partner set:

```math
\mathcal{P}_j = \Bigl\lbrace (i, i') \in \lbrace 0,\dots,M-1\rbrace^2 : W_{i,j} = 0,\; W_{i',j} = 1,\; w_{i'} = w_i + e_j \Bigr\rbrace.
\tag{2.3}
```

In a hereditary 2×2 factorial space $\lbrace \text{Null}, A, B, A+B, A+B+A:B\rbrace$, model $A+B+A:B$ has no partner without $A$ (because $B+A:B$ violates marginality and is absent), so Eq. `(2.3)` automatically selects $\mathcal{P}_A = \lbrace (\text{Null}, A), (B, A+B)\rbrace$ and $\mathcal{P}_{A:B} = \lbrace (A+B, A+B+A:B)\rbrace$ purely from $W$ without requiring symbolic term parsing.

3. **Renormalization over matched pairs via `logaddexp`:** Let $\tilde{\ell}_{\mathrm{ex}}^{\mathrm{pr}}(j) = \mathrm{logsumexp}_{(i,i') \in \mathcal{P}_j}\ln P(M_i)$, $\tilde{\ell}_{\mathrm{in}}^{\mathrm{pr}}(j) = \mathrm{logsumexp}_{(i,i') \in \mathcal{P}_j}\ln P(M_{i'})$, and analogously $\tilde{\ell}_{\mathrm{ex}}^{\mathrm{po}}(j), \tilde{\ell}_{\mathrm{in}}^{\mathrm{po}}(j)$ for $\ln P(M \mid y)$. Setting $\tilde{\ell}_{\mathrm{tot}}^{\mathrm{pr}} = \mathrm{logaddexp}(\tilde{\ell}_{\mathrm{in}}^{\mathrm{pr}}, \tilde{\ell}_{\mathrm{ex}}^{\mathrm{pr}})$ and $\tilde{\ell}_{\mathrm{tot}}^{\mathrm{po}} = \mathrm{logaddexp}(\tilde{\ell}_{\mathrm{in}}^{\mathrm{po}}, \tilde{\ell}_{\mathrm{ex}}^{\mathrm{po}})$, `matched_inclusion_bfs` **renormalizes** the reported matched prior and posterior probabilities over the matched pair subset:

```math
\begin{aligned}
P_{\mathrm{incl}}^{\mathrm{prior,match}}(j) &= \exp_{\mathrm{safe}}\bigl(\tilde{\ell}_{\mathrm{in}}^{\mathrm{pr}}(j) - \tilde{\ell}_{\mathrm{tot}}^{\mathrm{pr}}(j)\bigr), &
P_{\mathrm{excl}}^{\mathrm{prior,match}}(j) &= \exp_{\mathrm{safe}}\bigl(\tilde{\ell}_{\mathrm{ex}}^{\mathrm{pr}}(j) - \tilde{\ell}_{\mathrm{tot}}^{\mathrm{pr}}(j)\bigr), \\
P_{\mathrm{incl}}^{\mathrm{match}}(j) &= \exp_{\mathrm{safe}}\bigl(\tilde{\ell}_{\mathrm{in}}^{\mathrm{po}}(j) - \tilde{\ell}_{\mathrm{tot}}^{\mathrm{po}}(j)\bigr), &
P_{\mathrm{excl}}^{\mathrm{match}}(j) &= \exp_{\mathrm{safe}}\bigl(\tilde{\ell}_{\mathrm{ex}}^{\mathrm{po}}(j) - \tilde{\ell}_{\mathrm{tot}}^{\mathrm{po}}(j)\bigr),
\end{aligned}
\tag{2.4}
```

(yielding $0.0$ if the corresponding total is non-finite), so $P_{\mathrm{incl}}^{\mathrm{match}} + P_{\mathrm{excl}}^{\mathrm{match}} = 1$ holds even in truncated or hereditary model spaces. Because the normalization totals cancel identically in log-odds, the matched inclusion Bayes factor is:

```math
\ln \mathrm{BF}_{\mathrm{incl}}^{\mathrm{match}}(j)
= \Bigl(\tilde{\ell}_{\mathrm{in}}^{\mathrm{po}}(j) - \tilde{\ell}_{\mathrm{ex}}^{\mathrm{po}}(j)\Bigr)
  - \Bigl(\tilde{\ell}_{\mathrm{in}}^{\mathrm{pr}}(j) - \tilde{\ell}_{\mathrm{ex}}^{\mathrm{pr}}(j)\Bigr),
\qquad
\mathrm{BF}_{\mathrm{incl}}^{\mathrm{match}}(j) = \exp_{\mathrm{safe}}\bigl(\ln \mathrm{BF}_{\mathrm{incl}}^{\mathrm{match}}(j)\bigr),
\tag{2.5}
```

with the same non-finite edge guards as Eq. `(2.2)`.

**Zero-pair fallback ($\mathcal{P}_j = \emptyset$):** If no matched pair exists for term $j \ge 1$ (e.g., an isolated, forced, or MC³-saturated term), `matched_inclusion_bfs_with_priors` (called by `matched_inclusion_bfs` with `exact_prior_incl = None`) normalizes the all-models prior and posterior sums across all $M$ rows via `logaddexp` so $P_{\mathrm{incl}}^{\mathrm{prior}} + P_{\mathrm{excl}}^{\mathrm{prior}} = 1$ and $P_{\mathrm{incl}} + P_{\mathrm{excl}} = 1$ always hold. If both included and excluded rows exist, it evaluates the all-models log-odds ratio Eq. `(2.2)`. If only one side appears in $W$: (a) when full-space `exact_prior_incl[j]` $\in (0, 1)$ is provided (MCMC mode), it restores $P_{\mathrm{incl}}^{\mathrm{prior}} = p_j^{\mathrm{exact}}$ and emits $\ln \mathrm{BF}_{\mathrm{incl}} = +\infty$ (all included) or $-\infty$ (all excluded); (b) in an unnormalized truncated subset ($\ell_{\mathrm{tot}}^{\mathrm{pr}} < -10^{-6}$) without `exact_prior_incl`, it emits `NaN` rather than silently reporting zero evidence; and (c) in a complete normalized space (structurally forced term), it sets `bf_incl[j] = 1.0`, `log_bf_incl[j] = 0.0`.

---

## 3. Cumulative-Mass BMA Model Selection

**Code anchor:** `@method:bma-select-models` (`crates/jaspbayes-core/src/bma.rs :: select_bma_model_indices`).

When generating model-averaged posterior draws or plots across large model spaces (e.g., $2^p$ regression or factorial models), sampling every negligible model is wasteful, while a fixed top $K$ cutoff can discard balanced posterior mass or omit an effect that appears only in lower-ranked models.

### 3.1 Conjunction Stopping Rule, Effect-Coverage Guarantee & Omitted Mass — Eq. `(3.1)`–`(3.3)`

Given non-negative model posterior weights `probs` $= (p_0, \dots, p_{M-1})$, `select_bma_model_indices` filters to finite strictly positive entries $V = \lbrace (i, p_i) : p_i \text{ finite}, p_i > 0\rbrace$ and performs a **stable** descending sort by `f64::total_cmp`, producing ordered pairs $\bigl(i_{(0)}, p_{(0)}\bigr), \dots, \bigl(i_{(|V|-1)}, p_{(|V|-1)}\bigr)$ (preserving original input order on exact probability ties).
- If `probs` is empty, it returns empty `indices`/`weights` and `omitted_mass = 0.0`.
- If `probs` is non-empty but $V = \emptyset$ (or $T = \sum_{k} p_{(k)} \le 0$), it falls back to selecting the single model `0` (or `valid[0].0`) with `weights = [1.0]` and `omitted_mass = 0.0`.

Let $r_k = p_{(k)} / T$ be the normalized relative mass of rank $k$, and let $K_{\max} = \max(M_{\mathrm{cap}}, 1)$ for caller cap $M_{\mathrm{cap}}$ = `max_models` (PyO3 defaults: $\tau_{\mathrm{mass}} = 0.999$, $p_{\min} = 10^{-5}$, `max_models = 512`).

1. **Primary descending-mass scan (conjunction stopping rule):** Always includes rank $k = 0$, then iterates $k = 1, 2, \dots, |V| - 1$, halting as soon as $|S| = K_{\max}$ or **both** stopping criteria hold simultaneously:

```math
C_k = \sum_{u=0}^{k-1} r_u \;\ge\; \tau_{\mathrm{mass}}
\qquad \text{and} \qquad
r_k < p_{\min}.
\tag{3.1}
```

Because Eq. `(3.1)` is a conjunction, balanced multi-model spaces (e.g., 64 symmetric models each with $r_k = 1/64 \approx 0.0156 \ge p_{\min}$) retain all 64 models even after cumulative mass approaches $1$, whereas long negligible tails ($r_k < p_{\min}$) are pruned immediately once cumulative mass has reached $\tau_{\mathrm{mass}}$.

2. **Effect-coverage guarantee:** When `model_terms` (per-model slices of integer term IDs $\mathcal{T}_i$ with `model_terms.len() == probs.len()`) is supplied and $|S| < K_{\max}$, the algorithm accumulates total posterior inclusion mass $E(t) = \sum_{k : t \in \mathcal{T}_{i_{(k)}}} r_k$ and records the highest-posterior rank $k^{\ast}(t) = \min\lbrace k : t \in \mathcal{T}_{i_{(k)}}\rbrace$ for every term $t$. Sorting terms in descending $E(t)$ order, for every term satisfying:

```math
E(t) \ge 10^{-4}
\qquad \text{and} \qquad
|S| < K_{\max},
\tag{3.2}
```

rank $k^{\ast}(t)$ is inserted into $S$ if not already selected. Thus any term whose aggregate inclusion mass is at least 0.01% across sub-threshold tail models is guaranteed at least one representative model in the BMA draw ensemble.

3. **Re-sorting, weight renormalization & omitted mass:** Selected ranks $S$ are sorted back into ascending rank order (descending posterior probability), mapped to original model indices $i_{(s)}$, and returned with exact renormalized BMA weights and omitted posterior mass:

```math
w_s = \frac{p_{(s)}}{\sum_{u \in S} p_{(u)}},
\qquad
m_{\mathrm{omit}} = \max\!\left(0,\; 1 - \min\!\left(1,\; \frac{\sum_{u \in S} p_{(u)}}{T}\right)\right).
\tag{3.3}
```

(If $\sum_{u \in S} p_{(u)} \le 0$ due to underflow, `weights` defaults to uniform $1 / |S|$.)

---

## 4. Weighted Empirical Quantiles & Silverman Kish-ESS KDE

### 4.1 Hyndman & Fan Type 7 Quantile (`sorted_quantile_type7`) — Eq. `(4.1)`

**Code anchor:** `@method:bma-quantile-type7` (`crates/jaspbayes-core/src/bma.rs :: sorted_quantile_type7`).

On an already-sorted non-empty slice of finite values $x_{(0)} \le x_{(1)} \le \dots \le x_{(n-1)}$ ($n \ge 2$) and clamped probability $q = \mathrm{clamp}(p, 0, 1)$, `sorted_quantile_type7` evaluates Hyndman & Fan (1996) Definition 7 (matching R `stats::quantile(..., type = 7)`):

```math
h = q(n - 1),
\qquad
j = \lfloor h \rfloor,
\qquad
k = \min(j + 1,\, n - 1),
\qquad
\hat{Q}_7(q) = x_{(j)} + (h - j)\bigl(x_{(k)} - x_{(j)}\bigr).
\tag{4.1}
```

Edge cases: $n = 0$ returns $\mathrm{NaN}$; $n = 1$ returns $x_{(0)}$.

### 4.2 Weighted Empirical Mixture Quantiles (`weighted_empirical_quantiles`) — Eq. `(4.2)`–`(4.3)`

**Code anchor:** `@method:bma-weighted-quantiles` (`crates/jaspbayes-core/src/bma.rs :: weighted_empirical_quantiles`).

Given $C$ model-specific posterior draw arrays $\lbrace \mathbf{x}^{(m)}\rbrace_{m=1}^C$, component BMA weights $\lbrace w_m\rbrace_{m=1}^C$, and target probabilities `probs`, the kernel filters to components with finite $w_m > 0$ containing at least one finite draw (discarding non-finite draws within each component). If no valid component remains, it returns $\mathrm{NaN}$ for every requested probability.

- **Single-component fast path ($C_{\mathrm{valid}} = 1$):** Sorts the retained draws via `f64::total_cmp` and delegates directly to Eq. `(4.1)` (`sorted_quantile_type7`), ensuring bit-level agreement with `stats::quantile(..., type = 7)`.
- **Multi-component midpoint empirical CDF interpolation ($C_{\mathrm{valid}} \ge 2$):** Let $W_{\mathrm{sum}} = \sum_{m=1}^{C_{\mathrm{valid}}} w_m$. Each draw $x_{m,l}$ ($l = 1, \dots, n_m$) receives exact mixture mass $u_{m,l} = (w_m / W_{\mathrm{sum}}) / n_m$. All $N = \sum_m n_m$ pairs $(x_{(i)}, u_{(i)})$ are pooled and sorted by $x$ via `f64::total_cmp`. Forming cumulative masses $C_i = \sum_{r=0}^i u_{(r)}$ (if $C_{N-1} \le 0$ or non-finite, returns the unweighted pooled mean for all probabilities), the normalized midpoint CDF ordinates are:

```math
C_i = \sum_{r=0}^{i} u_{(r)},
\qquad
F_i = \frac{C_i - \frac{1}{2} u_{(i)}}{C_{N-1}},
\qquad i = 0, \dots, N - 1.
\tag{4.2}
```

For each $q = \mathrm{clamp}(p, 0, 1)$, if $q \le F_0$ return $x_{(0)}$; if $q \ge F_{N-1}$ return $x_{(N-1)}$; otherwise locate `hi = partition_point(F < q).clamp(1, N - 1)` with `lo = hi - 1` and interpolate linearly:

```math
\hat{Q}_{\mathrm{mix}}(q) = \begin{cases}
x_{(\mathrm{lo})} & \text{if } F_{\mathrm{hi}} - F_{\mathrm{lo}} \le 0, \\[6pt]
x_{(\mathrm{lo})} + \dfrac{q - F_{\mathrm{lo}}}{F_{\mathrm{hi}} - F_{\mathrm{lo}}}\bigl(x_{(\mathrm{hi})} - x_{(\mathrm{lo})}\bigr) & \text{otherwise.}
\end{cases}
\tag{4.3}
```

**Exact point-mass preservation:** In Bayesian model averaging with spike-and-slab posteriors (e.g., 60% null-model draws identically equal to $0$ plus continuous slab draws), all zero-spike draws sort into a contiguous block spanning cumulative probability $[0, 0.60]$. Every probability $q$ inside the spike satisfies $x_{(\mathrm{lo})} = x_{(\mathrm{hi})} = 0$, returning exact `0.0` without Monte Carlo resampling noise or kernel smearing.

### 4.3 Silverman Kish-ESS Weighted Gaussian KDE (`weighted_empirical_kde`) — Eq. `(4.4)`–`(4.7)`

**Code anchor:** `@method:bma-weighted-kde` (`crates/jaspbayes-core/src/bma.rs :: weighted_empirical_kde`).

Evaluates a smooth weighted Gaussian kernel density estimate across a user-supplied evaluation `grid` using $O(1)$ extra working memory per grid point.

1. **Component filtering & conditional zero-spike stripping:** Retains components with finite $w_m > 0$ and at least one finite draw. **Crucially, when `reflect_bounds.is_some()`** (e.g., $[0, 1]$ for Bayesian $R^2$ or $[0, \infty)$ for non-negative variance parameters), any component whose draws satisfy $\max_l \lvert x_{m,l} \rvert \le 10^{-12}$ is stripped before KDE estimation so exact point-mass null components do not induce a singular spike at the lower boundary $a = 0$. When `reflect_bounds` is `None`, zero-spike components are retained in the weighted mixture. If no valid components remain, returns `None`.
2. **Deterministic strided downsampling:** Letting $N_{\mathrm{tot}} = \sum_m n_m$ and `stride` $= \max(\lfloor N_{\mathrm{tot}} / \max(K_{\mathrm{cap}}, 1) \rfloor, 1)$ for cap $K_{\mathrm{cap}}$ = `max_kde_points` (PyO3 default `2000`), any component with `stride > 1 && n_m > stride` keeps every `stride`-th draw (`0, stride, 2*stride, ...`, count $c_m = \lceil n_m / \texttt{stride} \rceil$) with per-point weight $(w_m / W_{\mathrm{sum}}) / c_m$; shorter components retain all draws with weight $(w_m / W_{\mathrm{sum}}) / n_m$. Pooled weights are renormalized to $\tilde{u}_i = u_i / \sum_{k=1}^K u_k$ (returning `None` if $K < 2$ or $\sum u_k \le 0$).
3. **Bandwidth scale & Kish effective sample size:** Computes the weighted mean $\bar{x}_w$ and population weighted standard deviation $s_w$ (denominator $1$, no Bessel factor), paired with an IQR scale $s_{\mathrm{IQR}}$ computed from the **unweighted** Type 7 quartiles (Eq. `(4.1)`) of the retained sample values `sorted_pts` divided by $1.349 \approx 2\Phi^{-1}(0.75)$:

```math
\bar{x}_w = \sum_{i=1}^K \tilde{u}_i x_i,
\qquad
s_w = \sqrt{\max\!\left(0,\; \sum_{i=1}^K \tilde{u}_i (x_i - \bar{x}_w)^2\right)},
\qquad
s_{\mathrm{IQR}} = \frac{\hat{Q}_7^{\mathrm{unw}}(0.75) - \hat{Q}_7^{\mathrm{unw}}(0.25)}{1.349}.
\tag{4.4}
```

The robust spread is $s = \min(s_w, s_{\mathrm{IQR}})$ when both $s_w > 10^{-8}$ and $s_{\mathrm{IQR}} > 10^{-8}$, else $\max(s_w, s_{\mathrm{IQR}})$ (returning `None` if $s$ is non-finite or $s \le 10^{-10}$). Accounting for unequal BMA draw weights via the Kish (1965) effective sample size $n_{\mathrm{eff}}$, the Silverman (1986) rule-of-thumb bandwidth with floor $10^{-4}$ is:

```math
n_{\mathrm{eff}} = \frac{1}{\max\!\left(\displaystyle\sum_{i=1}^K \tilde{u}_i^2,\; 10^{-12}\right)},
\qquad
h = \max\!\left(0.9 \, s \, n_{\mathrm{eff}}^{-1/5},\; 10^{-4}\right).
\tag{4.5}
```

4. **Unbounded and single-bounce boundary-reflected kernels:** For each grid coordinate $g$, when `reflect_bounds` is `None`:

```math
\hat{f}(g) = \frac{1}{h\sqrt{2\pi}} \sum_{i=1}^K \tilde{u}_i \exp\!\left(-\frac{(g - x_i)^2}{2h^2}\right).
\tag{4.6}
```

When `reflect_bounds = Some((a, b))`, single-bounce mirror images at $2a - x_i$ and $2b - x_i$ (Schuster, 1985; Silverman, 1986) are added to eliminate boundary bias on $[a, b]$:

```math
\hat{f}_{[a,b]}(g)
= \frac{1}{h\sqrt{2\pi}} \sum_{i=1}^K \tilde{u}_i
  \left[
    \exp\!\left(-\frac{(g - x_i)^2}{2h^2}\right)
    + \exp\!\left(-\frac{(g - (2a - x_i))^2}{2h^2}\right)
    + \exp\!\left(-\frac{(g - (2b - x_i))^2}{2h^2}\right)
  \right],
\tag{4.7}
```

clamped below at $0.0$. Eq. `(4.7)` satisfies the zero-slope Neumann condition $\hat{f}'_{[a,b]}(a) \approx 0$ and preserves unit mass $\int_a^b \hat{f}_{[a,b]}(g) dg = 1$ up to negligible double-bounce leakage $O\bigl(\Phi(-(b-a)/h)\bigr)$.

---

## 5. Posterior Draw Summarization (`posterior.rs`)

All entry points in `crates/jaspbayes-core/src/posterior.rs` first strip non-finite draws (`v.is_finite()`) and sort the retained $n$ finite draws in ascending order via `f64::total_cmp`: $x_{(0)} \le x_{(1)} \le \dots \le x_{(n-1)}$.

### 5.1 Chen–Shao Shortest HPD Interval (`hpd_interval_sorted`) — Eq. `(5.1)`–`(5.2)`

**Code anchor:** `@method:post-hpd-interval` (`crates/jaspbayes-core/src/posterior.rs :: hpd_interval_sorted`, wrapped by `pub fn hpd_interval`).

For $n = 0$ it returns $(\mathrm{NaN}, \mathrm{NaN})$; for $n = 1$ it returns $(x_{(0)}, x_{(0)})$. For $n \ge 2$ and target credibility $p \in [0, 1]$, following Chen & Shao (1999) (Theorem 1), the algorithm computes the integer order-statistic span $k$:

```math
k = \mathrm{clamp}\!\Bigl(\mathrm{round}_{\mathrm{half\text{-}away}}\bigl(\mathrm{clamp}(p, 0, 1) \cdot n\bigr),\; 1,\; n - 1\Bigr),
\tag{5.1}
```

and performs an exact $O(n)$ linear scan over $i \in \lbrace 0, \dots, n - k - 1\rbrace$ to find the shortest interval spanning $k$ gaps, breaking exact width ties in favor of the **leftmost** (smallest $i$) interval (`w < best_w`):

```math
i^{\ast} = \arg\min_{0 \le i < n - k}\bigl(x_{(i + k)} - x_{(i)}\bigr),
\qquad
\mathrm{HPD}_p = \bigl[x_{(i^{\ast})},\; x_{(i^{\ast} + k)}\bigr].
\tag{5.2}
```

**Half-integer rounding subtlety vs. `coda 0.19.4.1`:** Rust's `f64::round()` uses round-half-away-from-zero ($\mathrm{round}(8.5) = 9$), whereas R's `round()` inside `coda::HPDinterval` follows IEC 60559 round-half-to-even ($\mathrm{round}(8.5) = 8$). Consequently, when $p \cdot n$ is an odd-plus-half integer (e.g., $n = 17, p = 0.50 \implies p n = 8.5$), `jaspBayesCore` selects $k = 9$ whereas `coda::HPDinterval` selects $k = 8$ (a single order statistic difference). For all integer $p \cdot n$ (such as standard MCMC sizes $n = 1000, 4000, 10000$ at $p = 0.95$) and even-plus-half products ($n = 50, p = 0.95 \implies 47.5 \to 48$), both produce identical endpoints to `0.00e+00`.

### 5.2 Equal-Tailed Credible Interval (`equal_tailed_interval`) — Eq. `(5.3)`

**Code anchor:** `@method:post-equal-tailed` (`crates/jaspbayes-core/src/posterior.rs :: equal_tailed_interval`).

Returns $(\mathrm{NaN}, \mathrm{NaN})$ when no finite draws exist. Otherwise, setting $\alpha = \frac{1}{2}(1 - \mathrm{clamp}(p, 0, 1))$ and applying Hyndman & Fan Type 7 quantiles (Eq. `(4.1)`):

```math
\mathrm{CI}_p = \bigl[\hat{Q}_7(\alpha),\; \hat{Q}_7(1 - \alpha)\bigr].
\tag{5.3}
```

### 5.3 Complete 1D Posterior Summary (`summarize_draws`) — Eq. `(5.4)`

**Code anchor:** `@method:post-summarize-draws` (`crates/jaspbayes-core/src/posterior.rs :: summarize_draws`).

Sorts finite draws once in $O(n \log n)$ time and returns `PosteriorDrawSummary` (all seven fields `NaN` if $n = 0$). For $n \ge 1$ and credibility level `ci_level` clamped to $p = \mathrm{clamp}(c_{\mathrm{level}}, 0, 1)$ with $\alpha = \frac{1}{2}(1 - p)$:

```math
\begin{aligned}
\bar{x} &= \frac{1}{n}\sum_{i=0}^{n-1} x_{(i)}, &
s &= \begin{cases}
\sqrt{\max\!\left(0,\; \dfrac{1}{n - 1}\displaystyle\sum_{i=0}^{n-1}(x_{(i)} - \bar{x})^2\right)} & n > 1, \\[10pt]
0 & n = 1,
\end{cases} \\[6pt]
\mathrm{Med} &= \hat{Q}_7(0.5), &
\bigl[\mathrm{CI}_{\mathrm{lo}},\, \mathrm{CI}_{\mathrm{hi}}\bigr] &= \bigl[\hat{Q}_7(\alpha),\, \hat{Q}_7(1 - \alpha)\bigr], \quad
\bigl[\mathrm{HPD}_{\mathrm{lo}},\, \mathrm{HPD}_{\mathrm{hi}}\bigr] = \mathrm{HPD}_p.
\end{aligned}
\tag{5.4}
```

---

## 6. Master Traceability Table

| Eq. | Mathematical Quantity | `@method:` Anchor | Rust Function | Verification Test | Max Observed Error vs. Oracle |
|---|---|---|---|---|---|
| `(0.1)`–`(1.4)` | Log-space $P(M \mid y)$ & $O(M)$ leave-one-out $\mathrm{BF}_M$ | `@method:bma-model-posteriors` | `bma::compute_model_posteriors` | `verify_07_bma_posteriors.py`, `model_posteriors_no_cancellation_at_e100` | `2.22e-16` (direct), `7.06e-14` (`+1000` shift) |
| `(2.1)`–`(2.2)` | All-models log-space $\mathrm{BF}_{\mathrm{incl}}$ | `@method:bma-inclusion-bfs` | `bma::inclusion_bfs` | `verify_07_bma_posteriors.py`, `test_log_space_inclusion_bfs_no_cancellation` | `8.88e-16` |
| `(2.3)`–`(2.5)` | Matched-models Hamming distance 1 $\mathrm{BF}_{\mathrm{incl}}^{\mathrm{match}}$ | `@method:bma-matched-inclusion-bfs` | `bma::matched_inclusion_bfs` | `verify_07_bma_posteriors.py`, `matched_inclusion_bfs_normalizes_truncated_space` | `4.44e-16` |
| `(3.1)`–`(3.3)` | Cumulative-mass BMA selection & effect coverage | `@method:bma-select-models` | `bma::select_bma_model_indices` | `verify_07_bma_posteriors.py`, `select_bma_retains_all_64_balanced_models` | `5.10e-17` |
| `(4.1)` | Hyndman & Fan Type 7 empirical quantile | `@method:bma-quantile-type7` | `bma::sorted_quantile_type7` | `verify_07_bma_posteriors.py` (vs `mpmath` & `stats::quantile`) | `3.55e-15` |
| `(4.2)`–`(4.3)` | Weighted empirical mixture quantiles (midpoint CDF) | `@method:bma-weighted-quantiles` | `bma::weighted_empirical_quantiles` | `verify_07_bma_posteriors.py`, `weighted_quantiles_and_kde_preserve_point_mass` | `8.88e-16` (`0.00e+00` at spike) |
| `(4.4)`–`(4.7)` | Silverman Kish-ESS weighted & reflected KDE | `@method:bma-weighted-kde` | `bma::weighted_empirical_kde` | `verify_07_bma_posteriors.py`, `test_weighted_empirical_quantiles_and_kde_preserve_skew_and_point_mass` | `8.88e-16` (pointwise), `7.77e-16` (integral) |
| `(5.1)`–`(5.2)` | Chen–Shao shortest $O(n)$ HPD interval | `@method:post-hpd-interval` | `posterior::hpd_interval_sorted` | `verify_07_bma_posteriors.py`, `hpd_narrower_than_equal_tailed_on_skewed_draws` | `0.00e+00` |
| `(5.3)` | Type 7 equal-tailed credible interval | `@method:post-equal-tailed` | `posterior::equal_tailed_interval` | `verify_07_bma_posteriors.py`, `test_posterior_hpd_and_summary` | `8.88e-16` |
| `(5.4)` | Complete 1D posterior draw summary | `@method:post-summarize-draws` | `posterior::summarize_draws` | `verify_07_bma_posteriors.py`, `hpd_narrower_than_equal_tailed_on_skewed_draws` | `8.88e-16` |

---

## 7. Verified Numerical Checkpoints

Reproduced directly by running `python3 docs/methods/verify/verify_07_bma_posteriors.py` (50-digit `mpmath` sharing zero code with `jaspBayesCore`, cross-checked in a single batched `Rscript` call against `coda 0.19.4.1`, `stats::quantile(..., type = 7)`, and `BAS 2.1.0`; `37/37` checks pass in `0.31s`):

| Eq. | Benchmark Case | `mpmath` (50 dps) | `jaspBayesCore` | Abs. Error | R (`coda` / `stats` / `BAS`) |
|---|---|---:|---:|---:|---:|
| `(1.1)` | Moderate 4-model $P(M_2 \mid y)$ (non-uniform prior) | `0.647941567` | `0.647941567` | `1.11e-16` | — |
| `(1.2)` | Shift invariance ($+1000$) $\max \lvert \Delta \ln \mathrm{BF}_M \rvert$ | `0.000000000` | `0.000000000` | `7.06e-14` | — |
| `(1.4)` | Moderate 4-model $\ln \mathrm{BF}_{M_2}$ | `1.303150536` | `1.303150536` | `2.22e-16` | — |
| `(1.3)` | Extreme $[0, 100, 100.5, -200]$ $\ln \mathrm{BF}_{M_1}$ | `0.598612289` | `0.598612289` | `1.11e-16` | — |
| `(1.3)` | Extreme $[0, 100, 100.5, -200]$ $\ln \mathrm{BF}_{M_2}$ | `1.598612289` | `1.598612289` | `2.22e-16` | — |
| `(1.3)` | Extreme $[0, 100, 100.5, -200]$ $\ln \mathrm{BF}_{M_3}$ | `-299.875464696` | `-299.875464696` | `0.00e+00` | — |
| `(1.4)` | Dominant $[0, 100]$ $\ln \mathrm{BF}_{M_1}$ | `100.000000000` | `100.000000000` | `0.00e+00` | **`inf`** *(linear $p / (1 - p)$)* |
| `(1.1)` | `BAS 2.1.0` 3-predictor `post_probs[0]` | `0.002423854` | `0.002423854` | `2.17e-18` | `0.002423854` |
| `(2.1)` | `BAS 2.1.0` 3-predictor `probne0(x1)` | `0.999999999` | `0.999999999` | `1.11e-16` | `0.999999999` |
| `(2.1)` | 2×2 hereditary all-models $P(\mathrm{incl}\ A \mid y)$ | `0.982255139` | `0.982255139` | `1.11e-16` | — |
| `(2.2)` | 2×2 hereditary all-models $\ln \mathrm{BF}_{\mathrm{incl}}(A)$ | `4.013755113` | `4.013755113` | `8.88e-16` | — |
| `(2.2)` | 2×2 hereditary all-models $\ln \mathrm{BF}_{\mathrm{incl}}(A:B)$ | `2.768927778` | `2.768927778` | `0.00e+00` | — |
| `(2.4)` | 2×2 matched renormalized $P(\mathrm{incl}\ A \mid y)$ | `0.925679083` | `0.925679083` | `1.11e-16` | — |
| `(2.5)` | 2×2 matched $\ln \mathrm{BF}_{\mathrm{incl}}^{\mathrm{match}}(A)$ | `2.927600292` | `2.927600292` | `4.44e-16` | — |
| `(2.5)` | 2×2 matched $\ln \mathrm{BF}_{\mathrm{incl}}^{\mathrm{match}}(A:B)$ | `1.500000000` | `1.500000000` | `0.00e+00` | — |
| `(2.5)` | Extreme matched $\ln \mathrm{BF}_{\mathrm{incl}}^{\mathrm{match}}(A:B)$ | `78.000000000` | `78.000000000` | `0.00e+00` | — |
| `(3.3)` | BMA selection $w_0$ (with term rescue) | `0.600036002` | `0.600036002` | `0.00e+00` | — |
| `(3.3)` | BMA selection `omitted_mass` | `0.000060000` | `0.000060000` | `5.10e-17` | — |
| `(4.1)` | Type 7 quantile $q = 0.025$ ($n = 25$) | `0.234940575` | `0.234940575` | `2.78e-17` | `0.234940575` |
| `(4.1)` | Type 7 quantile $q = 0.500$ ($n = 25$) | `7.828953236` | `7.828953236` | `0.00e+00` | `7.828953236` |
| `(4.1)` | Type 7 quantile $q = 0.975$ ($n = 25$) | `22.838457903` | `22.838457903` | `3.55e-15` | `22.838457903` |
| `(4.3)` | Spike-and-slab weighted $q = 0.50$ (point mass) | `0.000000000` | `0.000000000` | `0.00e+00` | — |
| `(4.3)` | Spike-and-slab weighted $q = 0.75$ (slab 1) | `2.150000000` | `2.150000000` | `4.44e-16` | — |
| `(4.3)` | Spike-and-slab weighted $q = 0.95$ (slab 2) | `5.233333333` | `5.233333333` | `8.88e-16` | — |
| `(4.6)` | Unbounded KDE $\hat{f}(0.0)$ ($n_{\mathrm{eff}} = 27.257$, $h = 0.7915$) | `0.266923436` | `0.266923436` | `5.55e-17` | — |
| `(4.6)` | Unbounded KDE $\hat{f}(2.0)$ ($n_{\mathrm{eff}} = 27.257$, $h = 0.7915$) | `0.085835459` | `0.085835459` | `9.71e-17` | — |
| `(4.6)` | Unbounded KDE $\int_{-10}^{15} \hat{f}(x) dx$ | `1.000000000` | `1.000000000` | `7.77e-16` | — |
| `(4.7)` | Reflected $[0, 1]$ KDE $\hat{f}(0.0)$ (zero-spike stripped) | `1.192694239` | `1.192694239` | `8.88e-16` | — |
| `(4.7)` | Reflected $[0, 1]$ KDE $\hat{f}(0.5)$ (`stride = 3`, $h = 0.1098$) | `1.012628583` | `1.012628583` | `4.44e-16` | — |
| `(4.7)` | Reflected $[0, 1]$ KDE $\int_0^1 \hat{f}(x) dx$ | `1.000000000` | `1.000000000` | `3.33e-16` | — |
| `(5.4)` | Skewed $\mathrm{Exp}(1)$ $n = 1000$ mean | `0.996626601` | `0.996626601` | `2.22e-16` | `0.996626601` |
| `(5.4)` | Skewed $\mathrm{Exp}(1)$ $n = 1000$ sample SD | `0.985462993` | `0.985462993` | `0.00e+00` | `0.985462993` |
| `(5.3)` | Skewed $\mathrm{Exp}(1)$ 95% equal-tailed lower | `0.026291680` | `0.026291680` | `0.00e+00` | `0.026291680` |
| `(5.3)` | Skewed $\mathrm{Exp}(1)$ 95% equal-tailed upper | `3.651638759` | `3.651638759` | `8.88e-16` | `3.651638759` |
| `(5.2)` | Skewed $\mathrm{Exp}(1)$ 95% HPD lower | `0.000999500` | `0.000999500` | `0.00e+00` | `0.000999500` |
| `(5.2)` | Skewed $\mathrm{Exp}(1)$ 95% HPD upper | `2.996731774` | `2.996731774` | `0.00e+00` | `2.996731774` |
| `(5.1)` | Half-integer tie $n = 17, p = 0.50$ HPD upper | `31.622776602` | `31.622776602` | `0.00e+00` | `27.000000000` *(`gap = 8`)* |

---

## 8. Known Differences vs. `BAS 2.1.0`, `coda 0.19.4.1`, `stats`, `jaspAnova` & `jaspRegression`

1. **Cancellation-free log-space `BF_M` and `BF_incl` vs. linear-scale $p / (1 - p)$ (`jaspRegression`, `jaspAnova`):** Computing model odds or inclusion odds from probability-scale vectors via `p / (1 - p)` overflows to `Inf` (or `NaN`) once a single model exceeds $P(M_i \mid y) > 1 - 10^{-16}$ (verified above on $\ell = [0, 100]$, where linear $p / (1 - p)$ returns `Inf` while `compute_model_posteriors` returns exact $\ln \mathrm{BF}_{M_1} = 100.000000000$, error `0.00e+00`). `BAS 2.1.0` matches `compute_model_posteriors` on `postprobs` and `inclusion_bfs` on `probne0` to $\le 1.11 \times 10^{-16}$ on moderate scales.
2. **Matched-models renormalization vs. raw unnormalized matched sums (`jaspAnova`):** `bma::matched_inclusion_bfs` renormalizes $P_{\mathrm{incl}}^{\mathrm{match}}$ and $P_{\mathrm{excl}}^{\mathrm{match}}$ over the matched pair subset via `logaddexp` (Eq. `(2.4)`) so $P_{\mathrm{incl}}^{\mathrm{match}} + P_{\mathrm{excl}}^{\mathrm{match}} = 1$ holds in hereditary or truncated model spaces, whereas `jaspAnova` (and `lm::anova::compute_effects_matched_models` in Chapter 03) displays raw unnormalized matched sums (e.g., summing to $< 1$ for main effect $A$ when $A+B+A:B$ carries posterior mass). Both produce the exact same $\mathrm{BF}_{\mathrm{incl}}^{\mathrm{match}}$ (Eq. `(2.5)`).
3. **Deterministic weighted quantiles & Kish-ESS Silverman KDE vs. Monte Carlo resampling / `stats::bw.nrd0`:** Rather than randomly resampling draws across models in proportion to $P(M_m \mid y)$, `weighted_empirical_quantiles` computes exact deterministic midpoint-CDF quantiles (Eq. `(4.2)`–`(4.3)`) that preserve exact zero spikes. `weighted_empirical_kde` differs from R `stats::density` (`stats::bw.nrd0`) in five documented respects: (a) Kish effective sample size $n_{\mathrm{eff}} = 1/\sum \tilde{u}_i^2$ (Eq. `(4.5)`) instead of raw $n$; (b) IQR divisor `1.349` instead of `1.34`; (c) population weighted SD $\sqrt{\sum \tilde{u}_i (x_i - \bar{x}_w)^2}$ paired with **unweighted** Type 7 IQR of retained points (Eq. `(4.4)`); (d) zero-spike component stripping ($\max \lvert x \rvert \le 10^{-12}$) whenever `reflect_bounds` is supplied; and (e) single-bounce boundary reflection (Eq. `(4.7)`).
4. **HPD half-integer gap rounding vs. `coda 0.19.4.1` (`HPDinterval`):** Both implementations execute the exact Chen & Shao (1999) $O(n)$ shortest-interval scan with leftmost tie-breaking, but `posterior::hpd_interval_sorted` rounds $p \cdot n$ via Rust's `f64::round()` (half-away-from-zero, Eq. `(5.1)`), whereas `coda::HPDinterval` uses R's `round()` (IEC 60559 half-to-even). They agree to `0.00e+00` whenever $p \cdot n$ is an integer (such as $n = 1000, p = 0.95$) or an even-plus-half integer, and differ by one order statistic when $p \cdot n$ is an odd-plus-half integer (verified at $n = 17, p = 0.50$: `31.622776602` at `gap = 9` vs. `27.000000000` at `gap = 8`).
5. **Conjunction BMA selection with effect-coverage rescue & omitted-mass reporting:** `select_bma_model_indices` replaces ad-hoc fixed top $K$ truncation with the conjunction stopping rule Eq. `(3.1)`, guarantees inclusion of the top model for every term with posterior inclusion mass $\ge 10^{-4}$ (Eq. `(3.2)`), and reports exact `omitted_mass` (Eq. `(3.3)`) for JASP footnote transparency.

---

## 9. References

- Chen, M.-H., & Shao, Q.-M. (1999). Monte Carlo estimation of Bayesian credible and HPD intervals. *Journal of Computational and Graphical Statistics*, 8(1), 69–92.
- Clyde, M. A., Ghosh, J., & Littman, M. L. (2011). Bayesian adaptive sampling for variable selection and model averaging. *Journal of Computational and Graphical Statistics*, 20(1), 80–101.
- Clyde, M. A. (2024). *BAS: Bayesian Variable Selection and Model Averaging using Bayesian Adaptive Sampling* (R package version 2.1.0).
- Hinne, M., Gronau, Q. F., van den Bergh, D., & Wagenmakers, E.-J. (2020). A conceptual introduction to Bayesian model averaging. *Advances in Methods and Practices in Psychological Science*, 3(2), 200–215.
- Hoeting, J. A., Madigan, D., Raftery, A. E., & Volinsky, C. T. (1999). Bayesian model averaging: A tutorial. *Statistical Science*, 14(4), 382–417.
- Hyndman, R. J., & Fan, Y. (1996). Sample quantiles in statistical packages. *The American Statistician*, 50(4), 361–365.
- Kish, L. (1965). *Survey Sampling*. New York: John Wiley & Sons.
- Plummer, M., Best, N., Cowles, K., & Vines, K. (2006). CODA: Convergence diagnosis and output analysis for MCMC. *R News*, 6(1), 7–11.
- Schuster, E. F. (1985). Incorporating support constraints into nonparametric estimators of densities. *Communications in Statistics — Theory and Methods*, 14(5), 1123–1136.
- Silverman, B. W. (1986). *Density Estimation for Statistics and Data Analysis*. London: Chapman & Hall.
- van den Bergh, D., van Doorn, J., Marsman, M., Draws, T., van Kesteren, E.-J., Derks, K., Dablander, F., Gronau, Q. F., Kucharský, Š., Gupta, A. R. K. N., Sarafoglou, A., Voelkel, J. G., Stefan, A., Ly, A., Hinne, M., Matzke, D., & Wagenmakers, E.-J. (2020). A tutorial on conducting and interpreting a Bayesian ANOVA in JASP. *L'Année Psychologique*, 120(1), 73–96.
