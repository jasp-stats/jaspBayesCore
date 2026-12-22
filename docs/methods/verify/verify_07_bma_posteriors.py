#!/usr/bin/env python3
"""Independent 50-digit `mpmath` (+ optional R `coda`/`stats`/`BAS`) verifier for `07-bma-posteriors.md`.

Evaluates every numbered equation in `docs/methods/07-bma-posteriors.md` directly from its
mathematical definition using `mpmath` at 50 decimal digits of precision (34 digits beyond
IEEE-754 `f64`, sharing zero code with `jaspBayesCore`), compares against `jaspbayes_rs`,
cross-checks against R (`coda 0.19.4.1`, `stats::quantile(..., type = 7)`, `BAS 2.1.0`) in a
single batched `Rscript` call, and prints exact verified numerical checkpoints.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

import mpmath as mp
import jaspbayes_rs as jb

mp.mp.dps = 50


# ── Independent 50-Digit Mathematical Oracles (zero shared code with Rust) ───


def mp_lse(vals: list[mp.mpf]) -> mp.mpf:
    finite = [v for v in vals if mp.isfinite(v)]
    if not finite:
        return -mp.inf
    m = max(finite)
    return m + mp.log(mp.fsum(mp.exp(v - m) for v in finite))


def mp_model_posteriors(
    log_evidence: list[float], prior_probs: list[float]
) -> dict[str, list[mp.mpf]]:
    """Direct 50-digit evaluation of Eq. (1.1)-(1.4) using exact ratios (no f64 cancellation)."""
    n = len(log_evidence)
    lpr_raw = [mp.log(mp.mpf(str(p))) if p > 0 else -mp.inf for p in prior_probs]
    lpr_z = mp_lse(lpr_raw)
    lpr = [v - lpr_z if mp.isfinite(v) else -mp.inf for v in lpr_raw]
    pr = [mp.exp(v) if mp.isfinite(v) else mp.mpf(0) for v in lpr]

    lun = [
        lpr[i] + mp.mpf(str(log_evidence[i]))
        if (mp.isfinite(lpr[i]) and math.isfinite(log_evidence[i]))
        else -mp.inf
        for i in range(n)
    ]
    lpo_z = mp_lse(lun)
    lpo = [v - lpo_z if mp.isfinite(v) else -mp.inf for v in lun]
    po = [mp.exp(v) if mp.isfinite(v) else mp.mpf(0) for v in lpo]

    log_bf_m: list[mp.mpf] = []
    bf_m: list[mp.mpf] = []
    for i in range(n):
        if not mp.isfinite(lpo[i]) or not (0 < pr[i] < 1):
            log_bf_m.append(mp.nan)
            bf_m.append(mp.nan)
            continue
        lpo_other = mp_lse([lpo[k] for k in range(n) if k != i])
        lpr_other = mp_lse([lpr[k] for k in range(n) if k != i])
        lbf = (lpo[i] - lpo_other) - (lpr[i] - lpr_other)
        log_bf_m.append(lbf)
        bf_m.append(mp.exp(lbf))
    return {
        "log_prior_probs": lpr,
        "log_post_probs": lpo,
        "prior_probs": pr,
        "post_probs": po,
        "log_bf_m": log_bf_m,
        "bf_m": bf_m,
    }


def mp_inclusion_bfs(
    which: list[list[int]],
    lpo: list[mp.mpf],
    lpr: list[mp.mpf],
    forced_mask: list[bool] | None = None,
) -> dict[str, list[mp.mpf]]:
    """Direct 50-digit evaluation of Eq. (2.1)-(2.2)."""
    n_models = len(which)
    p = len(which[0])
    out: dict[str, list[mp.mpf]] = {
        k: [] for k in ("p_incl_prior", "p_excl_prior", "p_incl", "p_excl", "log_bf_incl", "bf_incl")
    }
    for j in range(p):
        if forced_mask and forced_mask[j]:
            out["p_incl_prior"].append(mp.mpf(1))
            out["p_excl_prior"].append(mp.mpf(0))
            out["p_incl"].append(mp.mpf(1))
            out["p_excl"].append(mp.mpf(0))
            out["log_bf_incl"].append(mp.mpf(0))
            out["bf_incl"].append(mp.mpf(1))
            continue
        in_idx = [i for i in range(n_models) if which[i][j] > 0]
        ex_idx = [i for i in range(n_models) if which[i][j] == 0]
        lpr_in, lpr_ex = mp_lse([lpr[i] for i in in_idx]), mp_lse([lpr[i] for i in ex_idx])
        lpo_in, lpo_ex = mp_lse([lpo[i] for i in in_idx]), mp_lse([lpo[i] for i in ex_idx])
        lbf = (lpo_in - lpo_ex) - (lpr_in - lpr_ex)
        out["p_incl_prior"].append(mp.exp(lpr_in))
        out["p_excl_prior"].append(mp.exp(lpr_ex))
        out["p_incl"].append(mp.exp(lpo_in))
        out["p_excl"].append(mp.exp(lpo_ex))
        out["log_bf_incl"].append(lbf)
        out["bf_incl"].append(mp.exp(lbf))
    return out


def mp_matched_inclusion_bfs(
    which: list[list[int]], lpo: list[mp.mpf], lpr: list[mp.mpf]
) -> dict[str, list[mp.mpf]]:
    """Direct 50-digit evaluation of Eq. (2.3)-(2.5) via exact Hamming-1 partner matching."""
    p = len(which[0])
    row_map = {tuple(row): i for i, row in enumerate(which)}
    out: dict[str, list[mp.mpf]] = {
        k: [] for k in ("p_incl_prior", "p_excl_prior", "p_incl", "p_excl", "log_bf_incl", "bf_incl")
    }
    for j in range(p):
        if j == 0:
            out["p_incl_prior"].append(mp.mpf(1))
            out["p_excl_prior"].append(mp.mpf(0))
            out["p_incl"].append(mp.mpf(1))
            out["p_excl"].append(mp.mpf(0))
            out["log_bf_incl"].append(mp.mpf(0))
            out["bf_incl"].append(mp.mpf(1))
            continue
        pairs: list[tuple[int, int]] = []
        for i, row in enumerate(which):
            if row[j] == 0:
                partner = list(row)
                partner[j] = 1
                p_idx = row_map.get(tuple(partner))
                if p_idx is not None:
                    pairs.append((i, p_idx))
        lpr_ex = mp_lse([lpr[i] for i, _ in pairs])
        lpr_in = mp_lse([lpr[k] for _, k in pairs])
        lpo_ex = mp_lse([lpo[i] for i, _ in pairs])
        lpo_in = mp_lse([lpo[k] for _, k in pairs])
        lpr_tot = mp_lse([lpr_in, lpr_ex])
        lpo_tot = mp_lse([lpo_in, lpo_ex])
        lbf = (lpo_in - lpo_ex) - (lpr_in - lpr_ex)
        out["p_incl_prior"].append(mp.exp(lpr_in - lpr_tot))
        out["p_excl_prior"].append(mp.exp(lpr_ex - lpr_tot))
        out["p_incl"].append(mp.exp(lpo_in - lpo_tot))
        out["p_excl"].append(mp.exp(lpo_ex - lpo_tot))
        out["log_bf_incl"].append(lbf)
        out["bf_incl"].append(mp.exp(lbf))
    return out


def mp_quantile_type7(sorted_vals: list[mp.mpf], p: float) -> mp.mpf:
    """Direct 50-digit evaluation of Hyndman & Fan (1996) Type 7 quantile, Eq. (4.1)."""
    n = len(sorted_vals)
    q = mp.mpf(str(min(max(p, 0.0), 1.0)))
    h = q * (n - 1)
    lo = int(mp.floor(h))
    hi = min(lo + 1, n - 1)
    frac = h - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def mp_weighted_quantiles(
    draw_arrays: list[list[float]], weights: list[float], probs: list[float]
) -> list[mp.mpf]:
    """Direct 50-digit evaluation of Eq. (4.1)-(4.3)."""
    clean = [
        ([mp.mpf(str(x)) for x in arr if math.isfinite(x)], mp.mpf(str(w)))
        for arr, w in zip(draw_arrays, weights)
        if math.isfinite(w) and w > 0 and any(math.isfinite(x) for x in arr)
    ]
    if len(clean) == 1:
        s = sorted(clean[0][0])
        return [mp_quantile_type7(s, p) for p in probs]
    w_sum = mp.fsum(w for _, w in clean)
    pairs: list[tuple[mp.mpf, mp.mpf]] = []
    for arr, w in clean:
        wi = (w / w_sum) / len(arr)
        for v in arr:
            pairs.append((v, wi))
    pairs.sort(key=lambda t: t[0])
    cdf_mid: list[mp.mpf] = []
    cum = mp.mpf(0)
    for _, wi in pairs:
        cum += wi
        cdf_mid.append(cum - mp.mpf("0.5") * wi)
    cdf_mid = [c / cum for c in cdf_mid]
    n = len(pairs)
    res: list[mp.mpf] = []
    for p_raw in probs:
        q = mp.mpf(str(min(max(p_raw, 0.0), 1.0)))
        if q <= cdf_mid[0]:
            res.append(pairs[0][0])
        elif q >= cdf_mid[-1]:
            res.append(pairs[-1][0])
        else:
            hi = next(i for i, c in enumerate(cdf_mid) if c >= q)
            hi = min(max(hi, 1), n - 1)
            lo = hi - 1
            span = cdf_mid[hi] - cdf_mid[lo]
            if span <= 0:
                res.append(pairs[lo][0])
            else:
                t = (q - cdf_mid[lo]) / span
                res.append(pairs[lo][0] + t * (pairs[hi][0] - pairs[lo][0]))
    return res


def mp_weighted_kde(
    grid: list[float],
    draw_arrays: list[list[float]],
    weights: list[float],
    reflect_bounds: tuple[float, float] | None = None,
    max_kde_points: int = 2000,
) -> tuple[list[mp.mpf], mp.mpf, mp.mpf]:
    """Direct 50-digit evaluation of Eq. (4.4)-(4.7); returns (densities, bw, n_eff)."""
    clean: list[tuple[list[mp.mpf], mp.mpf]] = []
    for arr, w in zip(draw_arrays, weights):
        if not math.isfinite(w) or w <= 0:
            continue
        fin = [mp.mpf(str(v)) for v in arr if math.isfinite(v)]
        if not fin:
            continue
        if reflect_bounds is not None and max(abs(v) for v in fin) <= mp.mpf("1e-12"):
            continue
        clean.append((fin, mp.mpf(str(w))))

    w_sum = mp.fsum(w for _, w in clean)
    total_pts = sum(len(a) for a, _ in clean)
    stride = max(total_pts // max(max_kde_points, 1), 1)
    pts: list[mp.mpf] = []
    pw: list[mp.mpf] = []
    for arr, w in clean:
        wi = w / w_sum
        if stride > 1 and len(arr) > stride:
            picked = arr[::stride]
            each = wi / len(picked)
            pts.extend(picked)
            pw.extend([each] * len(picked))
        else:
            each = wi / len(arr)
            pts.extend(arr)
            pw.extend([each] * len(arr))
    pw_sum = mp.fsum(pw)
    pw = [u / pw_sum for u in pw]

    mean = mp.fsum(x * u for x, u in zip(pts, pw))
    var = mp.fsum(u * (x - mean) ** 2 for x, u in zip(pts, pw))
    sd = mp.sqrt(max(mp.mpf(0), var))
    s_pts = sorted(pts)
    iqr_sd = (mp_quantile_type7(s_pts, 0.75) - mp_quantile_type7(s_pts, 0.25)) / mp.mpf("1.349")
    if iqr_sd > mp.mpf("1e-8") and sd > mp.mpf("1e-8"):
        scale = min(sd, iqr_sd)
    else:
        scale = max(sd, iqr_sd)
    sum_w2 = mp.fsum(u * u for u in pw)
    n_eff = mp.mpf(1) / max(sum_w2, mp.mpf("1e-12"))
    bw = max(mp.mpf("0.9") * scale * (n_eff ** mp.mpf("-0.2")), mp.mpf("1e-4"))
    inv_norm = mp.mpf(1) / (bw * mp.sqrt(2 * mp.pi))

    dens: list[mp.mpf] = []
    for g_raw in grid:
        g = mp.mpf(str(g_raw))
        if reflect_bounds is not None:
            lo_b, hi_b = mp.mpf(str(reflect_bounds[0])), mp.mpf(str(reflect_bounds[1]))
            two_lo, two_hi = 2 * lo_b, 2 * hi_b
            acc = mp.fsum(
                u
                * (
                    mp.exp(-mp.mpf("0.5") * ((g - x) / bw) ** 2)
                    + mp.exp(-mp.mpf("0.5") * ((g - (two_lo - x)) / bw) ** 2)
                    + mp.exp(-mp.mpf("0.5") * ((g - (two_hi - x)) / bw) ** 2)
                )
                for x, u in zip(pts, pw)
            )
        else:
            acc = mp.fsum(
                u * mp.exp(-mp.mpf("0.5") * ((g - x) / bw) ** 2) for x, u in zip(pts, pw)
            )
        dens.append(inv_norm * acc)
    return dens, bw, n_eff


def mp_summarize_draws(draws: list[float], ci_level: float) -> dict[str, mp.mpf]:
    """Direct 50-digit evaluation of Eq. (5.1)-(5.4)."""
    s = sorted(mp.mpf(str(x)) for x in draws if math.isfinite(x))
    n = len(s)
    mean = mp.fsum(s) / n
    sd = mp.sqrt(mp.fsum((x - mean) ** 2 for x in s) / (n - 1)) if n > 1 else mp.mpf(0)
    alpha = 0.5 * (1.0 - min(max(ci_level, 0.0), 1.0))
    median = mp_quantile_type7(s, 0.5)
    ci_lo = mp_quantile_type7(s, alpha)
    ci_hi = mp_quantile_type7(s, 1.0 - alpha)
    # Half-away-from-zero rounding matching Rust f64::round()
    prod = mp.mpf(str(min(max(ci_level, 0.0), 1.0))) * n
    gap = min(max(int(mp.floor(prod + mp.mpf("0.5"))), 1), n - 1)
    best_i = 0
    best_w = s[gap] - s[0]
    for i in range(1, n - gap):
        w = s[i + gap] - s[i]
        if w < best_w:
            best_w = w
            best_i = i
    return {
        "mean": mean,
        "sd": sd,
        "median": median,
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
        "hpd_lower": s[best_i],
        "hpd_upper": s[best_i + gap],
    }


# ── Single Batched Rscript Oracle (`coda 0.19.4.1`, `stats`, `BAS 2.1.0`) ───


def run_r_oracle_batch(
    t7_vals: list[float],
    exp_draws: list[float],
    tie_draws: list[float],
) -> dict[str, object] | None:
    if shutil.which("Rscript") is None:
        return None
    t7_str = ",".join(repr(x) for x in t7_vals)
    tie_str = ",".join(repr(x) for x in tie_draws)
    r_code = f"""
suppressPackageStartupMessages({{
  library(coda)
  has_bas <- requireNamespace("BAS", quietly = TRUE)
}})
x_t7 <- c({t7_str})
q_t7 <- as.numeric(quantile(x_t7, probs = c(0.025, 0.25, 0.5, 0.75, 0.975), type = 7))

# Deterministic n=1000 skewed draws matching Python
x_exp <- -log((1:1000) / 1001)
hpd_exp <- as.numeric(HPDinterval(as.mcmc(x_exp), prob = 0.95))
et_exp <- as.numeric(quantile(x_exp, probs = c(0.025, 0.5, 0.975), type = 7))

# Half-integer IEC-60559 round-half-to-even edge case: n=17, prob=0.50 (n*p = 8.5)
x_tie <- c({tie_str})
hpd_tie <- as.numeric(HPDinterval(as.mcmc(x_tie), prob = 0.50))

# Naive linear-scale cancellation check on log_bf = c(0, 100) with uniform prior
p_lin <- exp(c(-100, 0)) / sum(exp(c(-100, 0)))
naive_bfm_100 <- (p_lin[2] / (1 - p_lin[2])) / (0.5 / 0.5)

cat("Q_T7:", paste(sprintf("%.17g", q_t7), collapse=","), "\\n", sep="")
cat("EXP_MEAN:", sprintf("%.17g", mean(x_exp)), "\\n", sep="")
cat("EXP_SD:", sprintf("%.17g", sd(x_exp)), "\\n", sep="")
cat("EXP_ET:", paste(sprintf("%.17g", et_exp), collapse=","), "\\n", sep="")
cat("EXP_HPD:", paste(sprintf("%.17g", hpd_exp), collapse=","), "\\n", sep="")
cat("TIE_HPD:", paste(sprintf("%.17g", hpd_tie), collapse=","), "\\n", sep="")
cat("NAIVE_BFM:", sprintf("%.17g", naive_bfm_100), "\\n", sep="")

if (has_bas) {{
  set.seed(123)
  df <- data.frame(
    y = c(2.1, 3.4, 2.8, 5.2, 4.9, 6.1, 5.8, 7.3, 6.9, 8.5, 9.1, 8.7),
    x1 = c(1, 2, 1.5, 3, 2.8, 4, 3.7, 5, 4.8, 6, 6.3, 5.9),
    x2 = c(0.5, 1.2, 0.8, 0.3, 1.5, 0.9, 1.8, 0.6, 1.1, 2.0, 1.4, 0.7),
    x3 = c(-1, 0.5, -0.2, 1.1, -0.8, 0.3, 1.4, -0.5, 0.9, -1.2, 0.4, 0.1)
  )
  fit <- BAS::bas.lm(y ~ x1 + x2 + x3, data = df, prior = "JZS", modelprior = BAS::uniform(), method = "deterministic")
  w_mat <- matrix(0L, nrow = length(fit$which), ncol = fit$n.vars)
  for (i in seq_along(fit$which)) {{
    w_mat[i, fit$which[[i]] + 1L] <- 1L
  }}
  cat("BAS_N:", length(fit$logmarg), ",", fit$n.vars, "\\n", sep="")
  cat("BAS_LOGMARG:", paste(sprintf("%.17g", fit$logmarg), collapse=","), "\\n", sep="")
  cat("BAS_PRIOR:", paste(sprintf("%.17g", fit$priorprobs), collapse=","), "\\n", sep="")
  cat("BAS_POST:", paste(sprintf("%.17g", fit$postprobs), collapse=","), "\\n", sep="")
  cat("BAS_PROBNE0:", paste(sprintf("%.17g", fit$probne0), collapse=","), "\\n", sep="")
  cat("BAS_WHICH:", paste(as.integer(t(w_mat)), collapse=","), "\\n", sep="")
}}
"""
    proc = subprocess.run(["Rscript", "--vanilla", "-e", r_code], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"WARNING: Rscript oracle failed:\n{proc.stderr}", file=sys.stderr)
        return None
    parsed: dict[str, object] = {}
    for line in proc.stdout.strip().splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        if k in ("Q_T7", "EXP_ET", "EXP_HPD", "TIE_HPD", "BAS_LOGMARG", "BAS_PRIOR", "BAS_POST", "BAS_PROBNE0"):
            parsed[k] = [float(tok) for tok in v.split(",")]
        elif k in ("BAS_N", "BAS_WHICH"):
            parsed[k] = [int(tok) for tok in v.split(",")]
        else:
            parsed[k] = float(v) if v != "Inf" else math.inf
    return parsed


@dataclass
class CheckRow:
    eq: str
    case: str
    symbol: str
    oracle: float
    core: float
    tol: float
    r_val: str = "—"

    @property
    def err(self) -> float:
        return abs(self.core - self.oracle)

    @property
    def ok(self) -> bool:
        return math.isfinite(self.err) and self.err <= self.tol


def main() -> int:
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(
        description="Verify 07-bma-posteriors.md against 50-digit mpmath and R (coda/stats/BAS)."
    )
    parser.add_argument("--no-r", action="store_true", help="Skip optional R comparison.")
    args = parser.parse_args()
    use_r = not args.no_r and shutil.which("Rscript") is not None

    # Shared deterministic test vectors
    t7_vals = [((i + 1) ** 1.7) / 10.0 for i in range(25)]
    exp_draws = [-math.log(i / 1001.0) for i in range(1, 1001)]
    tie_draws = [float(i ** 1.5) for i in range(1, 18)]

    r_out = run_r_oracle_batch(t7_vals, exp_draws, tie_draws) if use_r else None
    rows: list[CheckRow] = []

    # ── 1. Model Posteriors & Leave-One-Out BF_M — Eq. (1.1)–(1.4) ──────────
    ev_mod = [0.0, 1.8, 3.1, 2.4]
    pr_mod = [1.0, 2.0, 2.0, 1.0]
    ref_mod = mp_model_posteriors(ev_mod, pr_mod)
    got_mod = jb.compute_model_posteriors(ev_mod, pr_mod)
    got_mod_shift = jb.compute_model_posteriors([v + 1000.0 for v in ev_mod], pr_mod)
    shift_diff = max(abs(a - b) for a, b in zip(got_mod["log_bf_m"], got_mod_shift["log_bf_m"]))
    rows.append(CheckRow("Eq. (1.1)", "Moderate 4-model P(M2|y) (non-unif prior)", "compute_model_posteriors", float(ref_mod["post_probs"][2]), got_mod["post_probs"][2], 1e-13))
    rows.append(CheckRow("Eq. (1.2)", "Shift invariance (+1000) max |Δ ln BF_M|", "compute_model_posteriors", 0.0, shift_diff, 1e-12))
    rows.append(CheckRow("Eq. (1.4)", "Moderate 4-model ln BF_M[2]", "compute_model_posteriors", float(ref_mod["log_bf_m"][2]), got_mod["log_bf_m"][2], 1e-13))

    # Extreme scale: zero 1 - p cancellation
    ev_ext = [0.0, 100.0, 100.5, -200.0]
    pr_ext = [0.25, 0.25, 0.25, 0.25]
    ref_ext = mp_model_posteriors(ev_ext, pr_ext)
    got_ext = jb.compute_model_posteriors(ev_ext, pr_ext)
    rows.append(CheckRow("Eq. (1.3)", "Extreme [0,100,100.5,-200] ln BF_M[1]", "compute_model_posteriors", float(ref_ext["log_bf_m"][1]), got_ext["log_bf_m"][1], 1e-12))
    rows.append(CheckRow("Eq. (1.3)", "Extreme [0,100,100.5,-200] ln BF_M[2]", "compute_model_posteriors", float(ref_ext["log_bf_m"][2]), got_ext["log_bf_m"][2], 1e-12))
    rows.append(CheckRow("Eq. (1.3)", "Extreme [0,100,100.5,-200] ln BF_M[3]", "compute_model_posteriors", float(ref_ext["log_bf_m"][3]), got_ext["log_bf_m"][3], 1e-12))

    # Two-model extreme dominance vs naive linear-scale R cancellation
    got_dom = jb.compute_model_posteriors([0.0, 100.0], [0.5, 0.5])
    naive_str = f"{r_out['NAIVE_BFM']} (linear p/(1-p))" if (r_out and "NAIVE_BFM" in r_out) else "—"
    rows.append(CheckRow("Eq. (1.4)", "Dominant [0, 100] ln BF_M[1]", "compute_model_posteriors", 100.0, got_dom["log_bf_m"][1], 1e-12, naive_str))

    # BAS 2.1.0 cross-check (postprobs & probne0)
    if r_out and "BAS_LOGMARG" in r_out:
        bas_lm_ev: list[float] = r_out["BAS_LOGMARG"]  # type: ignore[assignment]
        bas_pr: list[float] = r_out["BAS_PRIOR"]  # type: ignore[assignment]
        bas_po: list[float] = r_out["BAS_POST"]  # type: ignore[assignment]
        bas_pne0: list[float] = r_out["BAS_PROBNE0"]  # type: ignore[assignment]
        bas_n, bas_p = r_out["BAS_N"]  # type: ignore[misc]
        bas_which_flat: list[int] = r_out["BAS_WHICH"]  # type: ignore[assignment]
        ref_bas = mp_model_posteriors(bas_lm_ev, bas_pr)
        got_bas = jb.compute_model_posteriors(bas_lm_ev, bas_pr)
        max_po_err = max(abs(a - b) for a, b in zip(got_bas["post_probs"], bas_po))
        got_bas_inc = jb.inclusion_bfs(
            bas_which_flat, bas_n, bas_p, got_bas["log_post_probs"], got_bas["log_prior_probs"]
        )
        max_pne0_err = max(abs(a - b) for a, b in zip(got_bas_inc["p_incl"], bas_pne0))
        rows.append(CheckRow("Eq. (1.1)", "BAS 2.1.0 3-pred post_probs[0]", "compute_model_posteriors", float(ref_bas["post_probs"][0]), got_bas["post_probs"][0], 1e-13, f"{bas_po[0]:.9f}"))
        rows.append(CheckRow("Eq. (2.1)", "BAS 2.1.0 3-pred probne0(x1)", "inclusion_bfs", float(mp_inclusion_bfs([bas_which_flat[i*bas_p:(i+1)*bas_p] for i in range(bas_n)], ref_bas["log_post_probs"], ref_bas["log_prior_probs"])["p_incl"][1]), got_bas_inc["p_incl"][1], 1e-13, f"{bas_pne0[1]:.9f}"))
        assert max_po_err < 1e-12 and max_pne0_err < 1e-12

    # ── 2. All-Models & Matched-Models Inclusion BFs — Eq. (2.1)–(2.5) ──────
    # 2x2 factorial hereditary 5-model space: {Null, A, B, A+B, A+B+A:B}, cols = [Int, A, B, A:B]
    which_2x2 = [
        [1, 0, 0, 0],  # Null
        [1, 1, 0, 0],  # A
        [1, 0, 1, 0],  # B
        [1, 1, 1, 0],  # A + B
        [1, 1, 1, 1],  # A + B + A:B
    ]
    which_flat = [v for row in which_2x2 for v in row]
    ev_2x2 = [0.0, 2.5, 0.8, 3.7, 5.2]
    pr_2x2 = [2.0, 1.0, 1.0, 1.0, 1.0]
    mp_post_2x2 = mp_model_posteriors(ev_2x2, pr_2x2)
    jb_post_2x2 = jb.compute_model_posteriors(ev_2x2, pr_2x2)

    ref_all = mp_inclusion_bfs(which_2x2, mp_post_2x2["log_post_probs"], mp_post_2x2["log_prior_probs"], [True, False, False, False])
    got_all = jb.inclusion_bfs(which_flat, 5, 4, jb_post_2x2["log_post_probs"], jb_post_2x2["log_prior_probs"], [True, False, False, False])
    assert got_all["bf_incl"][0] == 1.0 and got_all["log_bf_incl"][0] == 0.0
    rows.append(CheckRow("Eq. (2.1)", "2x2 All-models P(incl A|y)", "inclusion_bfs", float(ref_all["p_incl"][1]), got_all["p_incl"][1], 1e-13))
    rows.append(CheckRow("Eq. (2.2)", "2x2 All-models ln BF_incl(A)", "inclusion_bfs", float(ref_all["log_bf_incl"][1]), got_all["log_bf_incl"][1], 1e-13))
    rows.append(CheckRow("Eq. (2.2)", "2x2 All-models ln BF_incl(A:B)", "inclusion_bfs", float(ref_all["log_bf_incl"][3]), got_all["log_bf_incl"][3], 1e-13))

    ref_mat = mp_matched_inclusion_bfs(which_2x2, mp_post_2x2["log_post_probs"], mp_post_2x2["log_prior_probs"])
    got_mat = jb.matched_inclusion_bfs(which_flat, 5, 4, jb_post_2x2["log_post_probs"], jb_post_2x2["log_prior_probs"])
    assert abs((got_mat["p_incl"][1] + got_mat["p_excl"][1]) - 1.0) < 1e-15
    assert abs((got_mat["p_incl_prior"][1] + got_mat["p_excl_prior"][1]) - 1.0) < 1e-15
    rows.append(CheckRow("Eq. (2.4)", "2x2 Matched renorm P(incl A|y)", "matched_inclusion_bfs", float(ref_mat["p_incl"][1]), got_mat["p_incl"][1], 1e-13))
    rows.append(CheckRow("Eq. (2.5)", "2x2 Matched ln BF_incl(A)", "matched_inclusion_bfs", float(ref_mat["log_bf_incl"][1]), got_mat["log_bf_incl"][1], 1e-13))
    rows.append(CheckRow("Eq. (2.5)", "2x2 Matched ln BF_incl(A:B)", "matched_inclusion_bfs", float(ref_mat["log_bf_incl"][3]), got_mat["log_bf_incl"][3], 1e-13))

    # Extreme inclusion cancellation check (A:B exact difference 160 - 82 = 78.0)
    ev_2x2_ext = [0.0, 80.0, 1.0, 82.0, 160.0]
    mp_p_ext = mp_model_posteriors(ev_2x2_ext, pr_2x2)
    jb_p_ext = jb.compute_model_posteriors(ev_2x2_ext, pr_2x2)
    ref_mat_ext = mp_matched_inclusion_bfs(which_2x2, mp_p_ext["log_post_probs"], mp_p_ext["log_prior_probs"])
    got_mat_ext = jb.matched_inclusion_bfs(which_flat, 5, 4, jb_p_ext["log_post_probs"], jb_p_ext["log_prior_probs"])
    rows.append(CheckRow("Eq. (2.5)", "Extreme matched ln BF_incl(A:B)", "matched_inclusion_bfs", float(ref_mat_ext["log_bf_incl"][3]), got_mat_ext["log_bf_incl"][3], 1e-12))

    # ── 3. Cumulative-Mass BMA Selection — Eq. (3.1)–(3.3) ──────────────────
    # Tail models where term 9 has total inclusion mass 1.4e-4 (>= 1e-4) split across
    # two sub-threshold models (8e-5 and 6e-5 < min_prob=1e-4) after cum_mass >= 0.999
    sel_probs = [0.60, 0.30, 0.0994, 0.00046, 0.00008, 0.00006]
    sel_terms = [[0], [0, 1], [0, 2], [0, 1, 2], [0, 9], [0, 1, 9]]
    # First 3 sum to 0.9994 >= 0.999; model 3 has rel_p=4.6e-4 >= 1e-4 so kept (cum=0.99986);
    # model 4 has rel_p=8e-5 < 1e-4 so conjunction stops! Then effect-coverage rescues model 4
    # because term 9 has mass 8e-5 + 6e-5 = 1.4e-4 >= 1e-4! Only model 5 (6e-5) is omitted.
    sel_res = jb.select_bma_model_indices(
        sel_probs, model_terms=sel_terms, target_mass=0.999, min_prob=1e-4, max_models=512
    )
    assert sel_res["indices"] == [0, 1, 2, 3, 4], f"Unexpected indices: {sel_res['indices']}"
    mp_tot = mp.fsum(mp.mpf(str(x)) for x in sel_probs)
    mp_ret = mp.fsum(mp.mpf(str(sel_probs[i])) for i in [0, 1, 2, 3, 4])
    mp_omit = 1 - mp_ret / mp_tot
    mp_w0 = mp.mpf(str(sel_probs[0])) / mp_ret
    rows.append(CheckRow("Eq. (3.3)", "BMA selection w_0 (with term rescue)", "select_bma_model_indices", float(mp_w0), sel_res["weights"][0], 1e-14))
    rows.append(CheckRow("Eq. (3.3)", "BMA selection omitted_mass", "select_bma_model_indices", float(mp_omit), sel_res["omitted_mass"], 1e-14))

    # ── 4. Type 7 & Weighted Empirical Quantiles — Eq. (4.1)–(4.3) ──────────
    t7_mp = sorted(mp.mpf(str(x)) for x in t7_vals)
    q_probs = [0.025, 0.25, 0.5, 0.75, 0.975]
    got_t7 = jb.weighted_empirical_quantiles([t7_vals], [1.0], q_probs)
    r_t7: list[float] | None = r_out["Q_T7"] if (r_out and "Q_T7" in r_out) else None  # type: ignore[assignment]
    for idx_q, pq in [(0, 0.025), (2, 0.5), (4, 0.975)]:
        ref_q = float(mp_quantile_type7(t7_mp, pq))
        r_str = f"{r_t7[idx_q]:.9f}" if r_t7 is not None else "—"
        rows.append(CheckRow("Eq. (4.1)", f"Type-7 quantile q={pq:.3f} (n=25)", "sorted_quantile_type7", ref_q, got_t7[idx_q], 1e-14, r_str))

    # Spike-and-slab multi-component mixture (60% spike at 0 + 25% slab1 + 15% slab2)
    spike_arr = [0.0] * 100
    slab1 = [1.0 + 0.1 * i for i in range(20)]
    slab2 = [4.0 + 0.2 * i for i in range(10)]
    mix_probs = [0.25, 0.5, 0.75, 0.95]
    ref_mix = mp_weighted_quantiles([spike_arr, slab1, slab2], [0.60, 0.25, 0.15], mix_probs)
    got_mix = jb.weighted_empirical_quantiles([spike_arr, slab1, slab2], [0.60, 0.25, 0.15], mix_probs)
    assert got_mix[0] == 0.0 and got_mix[1] == 0.0
    rows.append(CheckRow("Eq. (4.3)", "Spike-slab weighted q=0.50 (point mass)", "weighted_empirical_quantiles", float(ref_mix[1]), got_mix[1], 0.0))
    rows.append(CheckRow("Eq. (4.3)", "Spike-slab weighted q=0.75 (slab 1)", "weighted_empirical_quantiles", float(ref_mix[2]), got_mix[2], 1e-14))
    rows.append(CheckRow("Eq. (4.3)", "Spike-slab weighted q=0.95 (slab 2)", "weighted_empirical_quantiles", float(ref_mix[3]), got_mix[3], 1e-14))

    # ── 5. Silverman Kish-ESS Weighted Gaussian KDE — Eq. (4.4)–(4.7) ───────
    # Unbounded 2-component strongly imbalanced weights (n1=20, w1=0.85 vs n2=40, w2=0.15 -> Kish n_eff << K=60)
    kde_c1 = [-1.5 + 0.15 * i for i in range(20)]
    kde_c2 = [2.0 + 0.10 * i for i in range(40)]
    kde_grid = [0.0, 2.0]
    ref_kde, ref_bw, ref_neff = mp_weighted_kde(kde_grid, [kde_c1, kde_c2], [0.85, 0.15], None, 2000)
    got_kde = jb.weighted_empirical_kde(kde_grid, [kde_c1, kde_c2], [0.85, 0.15], None, 2000)
    assert got_kde is not None
    rows.append(CheckRow("Eq. (4.6)", "Unbounded KDE f(0.0) (Kish n_eff)", "weighted_empirical_kde", float(ref_kde[0]), got_kde[0], 1e-14))
    rows.append(CheckRow("Eq. (4.6)", "Unbounded KDE f(2.0) (Kish n_eff)", "weighted_empirical_kde", float(ref_kde[1]), got_kde[1], 1e-14))

    # Unbounded KDE normalization integral check (trapezoidal on [-10, 15], 2501 pts)
    g_int = [-10.0 + 25.0 * i / 2500.0 for i in range(2501)]
    d_int = jb.weighted_empirical_kde(g_int, [kde_c1, kde_c2], [0.85, 0.15], None, 2000)
    assert d_int is not None
    dx = 25.0 / 2500.0
    area_unb = dx * (0.5 * d_int[0] + sum(d_int[1:-1]) + 0.5 * d_int[-1])
    rows.append(CheckRow("Eq. (4.6)", "Unbounded KDE ∫f(x)dx on [-10, 15]", "weighted_empirical_kde", 1.0, area_unb, 1e-10))

    # Reflected KDE on [0, 1] with zero-spike stripping + strided downsampling
    slab_r2 = [0.05 + 0.90 * ((i + 0.5) / 150.0) ** 1.3 for i in range(150)]
    r2_grid = [0.0, 0.5, 1.0]
    ref_rkde, ref_rbw, _ = mp_weighted_kde(r2_grid, [spike_arr, slab_r2], [0.5, 0.5], (0.0, 1.0), 50)
    got_rkde = jb.weighted_empirical_kde(r2_grid, [spike_arr, slab_r2], [0.5, 0.5], (0.0, 1.0), 50)
    assert got_rkde is not None
    # Verify single-bounce boundary Neumann symmetry (zero derivative at a=0 up to far mirror O(1e-18))
    eps_b = 1e-6
    d_sym = jb.weighted_empirical_kde([-eps_b, eps_b], [spike_arr, slab_r2], [0.5, 0.5], (0.0, 1.0), 50)
    assert d_sym is not None and abs(d_sym[1] - d_sym[0]) / (2 * eps_b) < 1e-8
    rows.append(CheckRow("Eq. (4.7)", "Reflected [0,1] KDE f(0.0) (spike strip)", "weighted_empirical_kde", float(ref_rkde[0]), got_rkde[0], 1e-14))
    rows.append(CheckRow("Eq. (4.7)", "Reflected [0,1] KDE f(0.5) (stride=3)", "weighted_empirical_kde", float(ref_rkde[1]), got_rkde[1], 1e-14))

    # Reflected KDE mass conservation on [0, 1]
    g_unit = [i / 2000.0 for i in range(2001)]
    d_unit = jb.weighted_empirical_kde(g_unit, [spike_arr, slab_r2], [0.5, 0.5], (0.0, 1.0), 50)
    assert d_unit is not None
    area_ref = (1.0 / 2000.0) * (0.5 * d_unit[0] + sum(d_unit[1:-1]) + 0.5 * d_unit[-1])
    rows.append(CheckRow("Eq. (4.7)", "Reflected [0,1] KDE ∫_0^1 f(x)dx", "weighted_empirical_kde", 1.0, area_ref, 1e-6))

    # ── 6. Posterior Draw Summarization — Eq. (5.1)–(5.4) ───────────────────
    ref_sum = mp_summarize_draws(exp_draws, 0.95)
    got_sum = jb.summarize_draws(exp_draws, 0.95)
    got_hpd = jb.hpd_interval(exp_draws, 0.95)
    got_et = jb.equal_tailed_interval(exp_draws, 0.95)
    assert got_hpd == (got_sum["hpd_lower"], got_sum["hpd_upper"])
    assert got_et == (got_sum["ci_lower"], got_sum["ci_upper"])
    assert (got_sum["hpd_upper"] - got_sum["hpd_lower"]) < (got_sum["ci_upper"] - got_sum["ci_lower"])

    r_mean = f"{r_out['EXP_MEAN']:.9f}" if (r_out and "EXP_MEAN" in r_out) else "—"
    r_sd = f"{r_out['EXP_SD']:.9f}" if (r_out and "EXP_SD" in r_out) else "—"
    r_et: list[float] | None = r_out["EXP_ET"] if (r_out and "EXP_ET" in r_out) else None  # type: ignore[assignment]
    r_hpd: list[float] | None = r_out["EXP_HPD"] if (r_out and "EXP_HPD" in r_out) else None  # type: ignore[assignment]

    rows.append(CheckRow("Eq. (5.4)", "Skewed Exp(1) n=1000 mean", "summarize_draws", float(ref_sum["mean"]), got_sum["mean"], 1e-14, r_mean))
    rows.append(CheckRow("Eq. (5.4)", "Skewed Exp(1) n=1000 sample SD", "summarize_draws", float(ref_sum["sd"]), got_sum["sd"], 1e-14, r_sd))
    rows.append(CheckRow("Eq. (5.3)", "Skewed Exp(1) 95% equal-tailed lower", "equal_tailed_interval", float(ref_sum["ci_lower"]), got_sum["ci_lower"], 1e-14, f"{r_et[0]:.9f}" if r_et else "—"))
    rows.append(CheckRow("Eq. (5.3)", "Skewed Exp(1) 95% equal-tailed upper", "equal_tailed_interval", float(ref_sum["ci_upper"]), got_sum["ci_upper"], 1e-14, f"{r_et[2]:.9f}" if r_et else "—"))
    rows.append(CheckRow("Eq. (5.2)", "Skewed Exp(1) 95% HPD lower", "hpd_interval_sorted", float(ref_sum["hpd_lower"]), got_sum["hpd_lower"], 1e-14, f"{r_hpd[0]:.9f}" if r_hpd else "—"))
    rows.append(CheckRow("Eq. (5.2)", "Skewed Exp(1) 95% HPD upper", "hpd_interval_sorted", float(ref_sum["hpd_upper"]), got_sum["hpd_upper"], 1e-14, f"{r_hpd[1]:.9f}" if r_hpd else "—"))

    # Half-integer gap tie-break check: n=17, p=0.50 -> n*p = 8.5
    ref_tie = mp_summarize_draws(tie_draws, 0.50)
    got_tie_lo, got_tie_hi = jb.hpd_interval(tie_draws, 0.50)
    r_tie: list[float] | None = r_out["TIE_HPD"] if (r_out and "TIE_HPD" in r_out) else None  # type: ignore[assignment]
    r_tie_str = f"{r_tie[1]:.9f} (gap=8)" if r_tie else "—"
    rows.append(CheckRow("Eq. (5.1)", "Half-int tie n=17, p=0.5 HPD upper", "hpd_interval_sorted", float(ref_tie["hpd_upper"]), got_tie_hi, 1e-14, r_tie_str))

    # Print clean verification table
    hdr = f"{'Eq.':<10} | {'Case':<40} | {'mpmath (50 dps)':>16} | {'jaspBayesCore':>16} | {'Abs Err':>10} | {'R (coda/stats/BAS)':>22} | Status"
    print(hdr)
    print("-" * len(hdr))
    failures = 0
    for row in rows:
        status = "PASS" if row.ok else "FAIL"
        if not row.ok:
            failures += 1
        print(
            f"{row.eq:<10} | {row.case:<40} | {row.oracle:16.9f} | {row.core:16.9f} | {row.err:10.2e} | {row.r_val:>22} | {status}"
        )

    elapsed = time.perf_counter() - t0
    print(f"\nDiagnostics: Kish n_eff={float(ref_neff):.6f} (K=60), unbounded bw={float(ref_bw):.9f}, reflected bw={float(ref_rbw):.9f}")
    print(f"Elapsed: {elapsed:.2f}s")
    if failures:
        print(f"\nFAILED: {failures}/{len(rows)} verification checks exceeded tolerance.", file=sys.stderr)
        return 1
    print(f"\nPASSED: all {len(rows)}/{len(rows)} mathematical verification checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
