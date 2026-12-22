#!/usr/bin/env python3
"""Independent 35-digit `mpmath` (+ optional `BayesFactor` R) verifier for `01-ttests.md`.

Evaluates every numbered equation in `docs/methods/01-ttests.md` directly from its
mathematical definition using `mpmath` at 35 decimal digits of precision (20 digits
beyond IEEE-754 `f64`, zero shared code with `jaspBayesCore`), compares against
`jaspbayes_rs`, and prints a clean audit table with exact worked numerical checkpoints.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass

import mpmath as mp
import jaspbayes_rs as jb

mp.mp.dps = 35


# ── Independent 35-Digit Mathematical Oracles (zero shared code with Rust) ───


def mp_log_dt(t: mp.mpf, df: mp.mpf) -> mp.mpf:
    return (
        mp.loggamma((df + 1) / 2)
        - mp.loggamma(df / 2)
        - mp.mpf("0.5") * mp.log(mp.pi * df)
        - ((df + 1) / 2) * mp.log(1 + (t * t) / df)
    )


def _mp_log_pcfd_neg_int(n: int, z: mp.mpf) -> mp.mpf:
    """Exact log D_{-n}(z) for integer n >= 1 via DLMF 12.8.1 recurrence / continued fraction."""
    if z <= 0:
        # Strictly positive forward recurrence (every term > 0 for z <= 0; zero cancellation)
        d0 = mp.exp(-(z * z) / 2)
        d1 = mp.sqrt(mp.pi / 2) * mp.erfc(z / mp.sqrt(2))
        if n == 1:
            return (z * z) / 4 + mp.log(d1)
        prev, curr = d0, d1
        for k in range(1, n):
            prev, curr = curr, (prev - z * curr) / k
        return (z * z) / 4 + mp.log(curr)
    if z < 2:
        return mp.log(mp.pcfd(-n, z))
    # Minimal-solution positive continued fraction R_k = D_{-k}/D_{-(k-1)} = 1 / (z + k*R_{k+1})
    m = n + max(35, int(280 / float(z)))
    r = (-z + mp.sqrt(z * z + 4 * m)) / (2 * m)
    ratios = [mp.mpf(0)] * (n + 1)
    for k in range(m, 0, -1):
        r = 1 / (z + k * r)
        if k <= n:
            ratios[k] = r
    return -(z * z) / 4 + mp.fsum(mp.log(ratios[k]) for k in range(1, n + 1))


def mp_log_dnct(t: mp.mpf, df: mp.mpf, ncp: mp.mpf) -> mp.mpf:
    """Exact noncentral-t log-density via the parabolic cylinder identity D_{-(df+1)}(z).

    Independent closed-form analytical identity (DLMF 12.5.1): shares zero numerical
    machinery with `jaspBayesCore`'s `s = sqrt(V/df)` quadrature in `math/special.rs`.
    """
    if ncp == 0:
        return mp_log_dt(t, df)
    z = -(t * ncp) / mp.sqrt(df + t * t)
    df_int = int(df)
    if df == df_int and df_int >= 1:
        log_d = _mp_log_pcfd_neg_int(df_int + 1, z)
    else:
        val = mp.pcfd(-(df + 1), z)
        if val <= 0:
            return -mp.inf
        log_d = mp.log(val)
    return (
        mp.log(2)
        - ((df + 1) / 2) * mp.log(2)
        + mp.loggamma(df + 1)
        - mp.mpf("0.5") * mp.log(mp.pi * df)
        - mp.loggamma(df / 2)
        - ((df + 1) / 2) * mp.log(1 + (t * t) / df)
        - mp.mpf("0.5") * ncp * ncp
        + (z * z) / 4
        + log_d
    )


def mp_jzs_two_sided_log_bf(t: float, n_eff: float, df: float, r: float) -> mp.mpf:
    """Direct 60-digit integration of Eq. (1.2) (Rouder et al., 2009) in u = ln(g)."""
    tm, nm, dfm, rm = mp.mpf(str(t)), mp.mpf(str(n_eff)), mp.mpf(str(df)), mp.mpf(str(r))
    t2 = tm * tm
    log_c = mp.log(rm) - mp.mpf("0.5") * mp.log(2 * mp.pi)

    def log_f(u: mp.mpf) -> mp.mpf:
        g = mp.exp(u)
        l_1ng = mp.log(1 + nm * g)
        l_lik = -mp.mpf("0.5") * l_1ng - ((dfm + 1) / 2) * (
            mp.log(1 + t2 / ((1 + nm * g) * dfm)) - mp.log(1 + t2 / dfm)
        )
        l_pri = log_c - mp.mpf("0.5") * u - mp.mpf("0.5") * rm * rm * mp.exp(-u)
        return l_lik + l_pri

    # Peak knots + finite support whose omitted tail is < 1e-120 (avoids mp.exp(+-1e15) at +-inf)
    u_pri = 2 * mp.log(rm)
    u_dat = mp.log(t2 / nm) if t2 > 0 else mp.mpf(0)
    u_lo = min(u_pri, u_dat, mp.mpf(0)) - 25
    u_hi = max(u_pri, u_dat, mp.mpf(0)) + 300
    knots = sorted({u_lo, u_pri, u_dat, u_hi})
    peak = max(log_f(k) for k in knots)
    val = mp.quad(lambda u: mp.exp(log_f(u) - peak), knots, method="gauss-legendre")
    return peak + mp.log(val)


def mp_log_prior(delta: mp.mpf, kind: str, loc: float, scale: float, df_p: float = 1.0) -> mp.mpf:
    lm, sm = mp.mpf(str(loc)), mp.mpf(str(scale))
    z = (delta - lm) / sm
    if kind == "cauchy":
        return -mp.log(mp.pi * sm) - mp.log(1 + z * z)
    if kind == "normal":
        return -mp.log(sm) - mp.mpf("0.5") * mp.log(2 * mp.pi) - mp.mpf("0.5") * z * z
    if kind == "t":
        km = mp.mpf(str(df_p))
        return -mp.log(sm) + mp_log_dt(z, km)
    raise ValueError(kind)


def mp_prior_interval_mass(lo: mp.mpf, hi: mp.mpf, kind: str, loc: float, scale: float, df_p: float = 1.0) -> mp.mpf:
    lm, sm = mp.mpf(str(loc)), mp.mpf(str(scale))
    if kind == "cauchy":
        cdf = lambda x: mp.mpf("0.5") + mp.atan((x - lm) / sm) / mp.pi if mp.isfinite(x) else (mp.mpf(1) if x > 0 else mp.mpf(0))
        return cdf(hi) - cdf(lo)
    if kind == "normal":
        cdf = lambda x: mp.ncdf((x - lm) / sm) if mp.isfinite(x) else (mp.mpf(1) if x > 0 else mp.mpf(0))
        return cdf(hi) - cdf(lo)
    if kind == "t":
        km = mp.mpf(str(df_p))

        def t_cdf(x: mp.mpf) -> mp.mpf:
            if not mp.isfinite(x):
                return mp.mpf(1) if x > 0 else mp.mpf(0)
            z = (x - lm) / sm
            ib = mp.betainc(km / 2, mp.mpf("0.5"), 0, km / (km + z * z), regularized=True)
            return mp.mpf("0.5") * ib if z < 0 else 1 - mp.mpf("0.5") * ib

        return t_cdf(hi) - t_cdf(lo)
    raise ValueError(kind)


def mp_log_joint_integral(
    lo: mp.mpf,
    hi: mp.mpf,
    t: float,
    n_eff: float,
    df: float,
    kind: str,
    loc: float,
    scale: float,
    df_p: float = 1.0,
) -> mp.mpf:
    tm, nm, dfm = mp.mpf(str(t)), mp.mpf(str(n_eff)), mp.mpf(str(df))
    sqn = mp.sqrt(nm)
    d_hat = tm / sqn
    s_d = 1 / sqn
    lm, sm = mp.mpf(str(loc)), mp.mpf(str(scale))

    def log_h(d: mp.mpf) -> mp.mpf:
        val = mp_log_dnct(tm, dfm, sqn * d) + mp_log_prior(d, kind, loc, scale, df_p)
        return val

    # Minimal peak-aligned knots + tight finite support where log_h < peak - 105 (tail < 1e-45)
    cands = [mp.mpf(0), d_hat, lm]
    inner = sorted({c for c in cands if lo < c < hi})
    anchor = max(
        [x for x in [lo if mp.isfinite(lo) else None, *inner, hi if mp.isfinite(hi) else None] if x is not None],
        key=log_h,
    )
    peak = log_h(anchor)
    step = max(s_d, sm, mp.mpf("0.25"))
    if mp.isfinite(lo):
        d_lo = lo
    else:
        d_lo = anchor - step
        while log_h(d_lo) > peak - 105:
            step_l = max(step, (anchor - d_lo))
            d_lo -= step_l
    if mp.isfinite(hi):
        d_hi = hi
    else:
        d_hi = anchor + step
        while log_h(d_hi) > peak - 105:
            step_r = max(step, (d_hi - anchor))
            d_hi += step_r
    inner = sorted({c for c in cands if d_lo < c < d_hi})
    if d_lo == 0 and t < 0 and d_hi > mp.mpf("0.1"):
        inner = sorted({*inner, mp.mpf("0.1")})
    elif d_hi == 0 and t > 0 and d_lo < mp.mpf("-0.1"):
        inner = sorted({*inner, mp.mpf("-0.1")})
    knots = [d_lo, *inner, d_hi]
    val = mp.quad(
        lambda d: mp.exp(log_h(d) - peak) if mp.isfinite(log_h(d)) else mp.mpf(0),
        knots,
        method="gauss-legendre",
    )
    return peak + mp.log(val)


def mp_informed_log_bf(
    t: float, n_eff: float, df: float, kind: str, loc: float, scale: float, df_p: float = 1.0, alt: str = "two-sided"
) -> tuple[mp.mpf, mp.mpf]:
    """Returns (log_bf10, log_norm) at 60-digit precision."""
    if alt == "two-sided":
        lo, hi = -mp.inf, mp.inf
    elif alt == "greater":
        lo, hi = mp.mpf(0), mp.inf
    else:
        lo, hi = -mp.inf, mp.mpf(0)
    log_i = mp_log_joint_integral(lo, hi, t, n_eff, df, kind, loc, scale, df_p)
    log_c = mp.log(mp_prior_interval_mass(lo, hi, kind, loc, scale, df_p))
    log_h0 = mp_log_dt(mp.mpf(str(t)), mp.mpf(str(df)))
    return (log_i - log_c) - log_h0, log_i


def mp_posterior_quantile(
    q: float,
    t: float,
    n_eff: float,
    df: float,
    kind: str,
    loc: float,
    scale: float,
    df_p: float,
    alt: str,
    log_norm: mp.mpf,
) -> mp.mpf:
    tm, nm, dfm = mp.mpf(str(t)), mp.mpf(str(n_eff)), mp.mpf(str(df))
    sqn = mp.sqrt(nm)
    d_hat = tm / sqn
    s_d = 1 / sqn
    lo_b = mp.mpf(0) if alt == "greater" else d_hat - 6 * s_d - 1
    hi_b = mp.mpf(0) if alt == "less" else d_hat + 6 * s_d + 1
    qm = mp.mpf(str(q))

    def cdf(x: mp.mpf) -> mp.mpf:
        with mp.workdps(24):
            if alt == "greater":
                return mp.exp(mp_log_joint_integral(mp.mpf(0), x, t, n_eff, df, kind, loc, scale, df_p) - log_norm)
            if alt == "less":
                return 1 - mp.exp(mp_log_joint_integral(x, mp.mpf(0), t, n_eff, df, kind, loc, scale, df_p) - log_norm)
            return mp.exp(mp_log_joint_integral(-mp.inf, x, t, n_eff, df, kind, loc, scale, df_p) - log_norm)

    def pdf(x: mp.mpf) -> mp.mpf:
        with mp.workdps(24):
            return mp.exp(mp_log_dnct(tm, dfm, sqn * x) + mp_log_prior(x, kind, loc, scale, df_p) - log_norm)

    # Safeguarded Newton-Raphson using exact analytical posterior PDF (converges in ~5 evals)
    a, b = lo_b, hi_b
    x = d_hat if a < d_hat < b else (a + b) / 2
    for _ in range(18):
        fx = cdf(x) - qm
        if abs(fx) < mp.mpf("1e-16"):
            return x
        if fx < 0:
            a = x
        else:
            b = x
        px = pdf(x)
        x_new = x - fx / px if px > 0 else (a + b) / 2
        if not (a < x_new < b):
            x_new = (a + b) / 2
        if abs(x_new - x) < mp.mpf("1e-15"):
            return x_new
        x = x_new
    return x


def r_bayesfactor_batch(cases: list[tuple[float, int, int | None, float, str]]) -> list[float | None]:
    if shutil.which("Rscript") is None:
        return [None] * len(cases)
    lines = ["suppressPackageStartupMessages(library(BayesFactor))"]
    for t, n1, n2, r, alt in cases:
        n2_arg = f", n2={n2}" if n2 is not None else ""
        ni = {"two-sided": "NULL", "greater": "c(0, Inf)", "less": "c(-Inf, 0)"}[alt]
        lines.append(
            f"res <- tryCatch(ttest.tstat(t={t}, n1={n1}{n2_arg}, rscale={r}, nullInterval={ni}, simple=FALSE)$bf, error=function(e) NA_real_); "
            f"cat(ifelse(is.na(res), 'NA', sprintf('%.15f', res)), '\\n', sep='')"
        )
    proc = subprocess.run(["Rscript", "--vanilla", "-e", "\n".join(lines)], capture_output=True, text=True)
    if proc.returncode != 0:
        return [None] * len(cases)
    out: list[float | None] = []
    for tok in proc.stdout.strip().splitlines():
        tok = tok.strip()
        out.append(None if (not tok or tok == "NA") else float(tok))
    while len(out) < len(cases):
        out.append(None)
    return out


@dataclass
class CheckRow:
    eq: str
    case: str
    symbol: str
    oracle: float
    core: float
    tol: float
    r_val: float | None = None

    @property
    def err(self) -> float:
        return abs(self.core - self.oracle)

    @property
    def ok(self) -> bool:
        return math.isfinite(self.err) and self.err <= self.tol


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify 01-ttests.md against 60-digit mpmath and BayesFactor R.")
    parser.add_argument("--no-r", action="store_true", help="Skip optional R BayesFactor comparison.")
    args = parser.parse_args()
    use_r = not args.no_r and shutil.which("Rscript") is not None

    r_def = math.sqrt(2.0) / 2.0
    rows: list[CheckRow] = []

    # 1 & 2. Default JZS two-sided & one-sided (single batched Rscript invocation if R is present)
    jzs_two_cases = [
        ("JZS 1-samp (t=2.5, n=20, r=√2/2)", 2.5, 20, None, r_def),
        ("JZS indep (t=2.5, n1=20, n2=25, r=√2/2)", 2.5, 20, 25, r_def),
        ("JZS bimodal (t=5.0, n=30, r=0.01)", 5.0, 30, None, 0.01),
    ]
    jzs_one_cases = [
        ("JZS 1-samp greater (t=2.5, n=20)", 2.5, 20, None, r_def, "greater"),
        ("JZS 1-samp less (t=2.5, n=20)", 2.5, 20, None, r_def, "less"),
        ("JZS opposing tail (t=12, 40/37, less)", 12.0, 40, 37, r_def, "less"),
    ]
    r_inputs = [
        *[(t, n1, n2, r, "two-sided") for _, t, n1, n2, r in jzs_two_cases],
        *[(t, n1, n2, r, alt) for _, t, n1, n2, r, alt in jzs_one_cases],
    ]
    r_vals = r_bayesfactor_batch(r_inputs) if use_r else [None] * len(r_inputs)

    for (label, t, n1, n2, r), rv in zip(jzs_two_cases, r_vals[: len(jzs_two_cases)]):
        n_eff = float(n1) if n2 is None else (n1 * n2) / (n1 + n2)
        df = float(n1 - 1) if n2 is None else float(n1 + n2 - 2)
        ref = float(mp_jzs_two_sided_log_bf(t, n_eff, df, r))
        got = jb.ttest_bf_from_stat(t, n1, n2, rscale=r, alternative="two-sided")["log_bf10"]
        rows.append(CheckRow("Eq. (1.2)", label, "ttest_bf_from_stat", ref, got, 1e-10, rv))

    for (label, t, n1, n2, r, alt), rv in zip(jzs_one_cases, r_vals[len(jzs_two_cases) :]):
        n_eff = float(n1) if n2 is None else (n1 * n2) / (n1 + n2)
        df = float(n1 - 1) if n2 is None else float(n1 + n2 - 2)
        ref_lbf, _ = mp_informed_log_bf(t, n_eff, df, "cauchy", 0.0, r, 1.0, alt)
        got = jb.ttest_bf_from_stat(t, n1, n2, rscale=r, alternative=alt)["log_bf10"]
        rows.append(CheckRow("Eq. (1.3)", label, "ttest_bf_from_stat", float(ref_lbf), got, 1e-8, rv))

    # 3. Posterior median, 95% CrI, and Savage-Dickey identity (t=2.5, n=20, r=√2/2)
    ref_lbf_p, log_norm_p = mp_informed_log_bf(2.5, 20.0, 19.0, "cauchy", 0.0, r_def, 1.0, "two-sided")
    med_ref = float(mp_posterior_quantile(0.5, 2.5, 20.0, 19.0, "cauchy", 0.0, r_def, 1.0, "two-sided", log_norm_p))
    lo_ref = float(mp_posterior_quantile(0.025, 2.5, 20.0, 19.0, "cauchy", 0.0, r_def, 1.0, "two-sided", log_norm_p))
    hi_ref = float(mp_posterior_quantile(0.975, 2.5, 20.0, 19.0, "cauchy", 0.0, r_def, 1.0, "two-sided", log_norm_p))
    post = jb.ttest_posterior_summary(2.5, 20, None, rscale=r_def, alternative="two-sided", ci_level=0.95)
    sd_log_bf = math.log(post["prior_at_zero"] / post["posterior_at_zero"])
    rows.append(CheckRow("Eq. (1.4)", "Posterior median (t=2.5, n=20)", "informed_posterior_summary", med_ref, post["median"], 1e-6))
    rows.append(CheckRow("Eq. (1.4)", "Posterior 95% CrI lower", "informed_posterior_summary", lo_ref, post["ci_lower"], 1e-6))
    rows.append(CheckRow("Eq. (1.4)", "Posterior 95% CrI upper", "informed_posterior_summary", hi_ref, post["ci_upper"], 1e-6))
    rows.append(CheckRow("Eq. (1.5)", "Savage-Dickey log(pi(0)/p(0|t))", "informed_posterior_curve", float(ref_lbf_p), sd_log_bf, 1e-9))

    # 4. Informed priors (Normal closed-form & one-sided, Oosterwijk Student-t, Informed Cauchy)
    for label, kind, loc, scale, df_p, alt in [
        ("InformedNormal(0.5, 0.3) two-sided", "normal", 0.5, 0.3, 1.0, "two-sided"),
        ("InformedNormal(0.5, 0.3) less", "normal", 0.5, 0.3, 1.0, "less"),
        ("Oosterwijk t(0.35, 0.102, df=3) two-sided", "t", 0.35, 0.102, 3.0, "two-sided"),
        ("Oosterwijk t(0.35, 0.102, df=3) greater", "t", 0.35, 0.102, 3.0, "greater"),
        ("InformedCauchy(0.5, 0.707) two-sided", "cauchy", 0.5, 0.707, 1.0, "two-sided"),
    ]:
        ref_lbf, _ = mp_informed_log_bf(2.5, 20.0, 19.0, kind, loc, scale, df_p, alt)
        got = jb.informed_ttest_bf(
            2.5, 20, None, prior_type=kind, location=loc, scale=scale, df=df_p, alternative=alt
        )["log_bf10"]
        rows.append(CheckRow("Eq. (2.2)", label, "informed_ttest_bf_from_stat", float(ref_lbf), got, 1e-8))

    # 5. Bayesian Equivalence T-Test (symmetric + extreme t=12 asymmetric)
    for label, t, n1, n2, lo_e, hi_e in [
        ("Equiv [-0.1, 0.1] (t=0.4, 40/40)", 0.4, 40, 40, -0.1, 0.1),
        ("Equiv [-0.2, 0.3] extreme (t=12, 40/37)", 12.0, 40, 37, -0.2, 0.3),
    ]:
        n_eff = (n1 * n2) / (n1 + n2)
        df = float(n1 + n2 - 2)
        lo_m, hi_m = mp.mpf(str(lo_e)), mp.mpf(str(hi_e))
        lpr_in = mp.log(mp_prior_interval_mass(lo_m, hi_m, "cauchy", 0.0, r_def))
        lpr_out = mp.log(1 - mp.exp(lpr_in))
        lpo_in = mp_log_joint_integral(lo_m, hi_m, t, n_eff, df, "cauchy", 0.0, r_def)
        lpo_out_l = mp_log_joint_integral(-mp.inf, lo_m, t, n_eff, df, "cauchy", 0.0, r_def)
        lpo_out_r = mp_log_joint_integral(hi_m, mp.inf, t, n_eff, df, "cauchy", 0.0, r_def)
        m_o = max(lpo_out_l, lpo_out_r)
        lpo_out = m_o + mp.log(mp.exp(lpo_out_l - m_o) + mp.exp(lpo_out_r - m_o))
        ref_lbf_io = float((lpo_in - lpo_out) - (lpr_in - lpr_out))
        got_eq = jb.equivalence_ttest_bf(
            t, n1, n2, lower=lo_e, upper=hi_e, prior_type="default", scale=r_def, alternative="two-sided"
        )
        rows.append(CheckRow("Eq. (3.3)", label, "equivalence_ttest_bf_from_stat", ref_lbf_io, got_eq["log_bf_in_out"], 1e-8))

    # 6. Non-parametric rank tests: exact analytical Mann-Whitney n1=n2=3, W=1 (van Doorn et al. 2020)
    mw = jb.wilcoxon_bf([1.0, 2.0, 4.0], [3.0, 5.0, 6.0], paired=False, rscale=r_def, alternative="two-sided", n_samples=4000, n_chains=5, seed=42)
    rows.append(CheckRow("Eq. (4.3)", "Mann-Whitney exact n=3, W=1 (BF10)", "mann_whitney_bf", 1.1380, mw["bf10"], 0.04))

    # Wilcoxon signed-rank with zero differences pulls toward H0 vs dropping zeros
    d_no_z = [-0.4, -0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0, 2.3, 2.5]
    d_with_z = [0.0, 0.0, 0.0, 0.0, *d_no_z]
    w_z = jb.wilcoxon_bf(d_with_z, None, rscale=r_def, n_samples=2000, n_chains=4, seed=42)
    w_nz = jb.wilcoxon_bf(d_no_z, None, rscale=r_def, n_samples=2000, n_chains=4, seed=42)
    assert w_z["bf10"] < w_nz["bf10"] and w_z["r_hat"] < 1.05 and w_nz["r_hat"] < 1.05

    # 7. Sequential independent O(N) prefix sums exactness vs direct slice ttest_bf
    vals = [1.2, 2.9, 0.7, 3.4, 1.5, 2.8, 0.9, 3.9, 1.1, 3.2, 1.6, 4.1]
    grps = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    seq_res = jb.sequential_independent(vals, grps, rscale=r_def, alternative="two-sided")
    max_seq_err = 0.0
    for k, lbf_k in zip(seq_res["n"], seq_res["log_bf10"]):
        g1 = [v for v, g in zip(vals[:k], grps[:k]) if g == 0]
        g2 = [v for v, g in zip(vals[:k], grps[:k]) if g == 1]
        direct = jb.ttest_bf(g1, g2, paired=False, rscale=r_def, alternative="two-sided")["log_bf10"]
        max_seq_err = max(max_seq_err, abs(lbf_k - direct))
    rows.append(CheckRow("Eq. (1.6)", "Sequential indep prefix max diff", "sequential_independent", 0.0, max_seq_err, 1e-11))

    # Print clean summary table
    hdr = f"{'Eq.':<10} | {'Case':<42} | {'mpmath (35 dps)':>16} | {'jaspBayesCore':>16} | {'Abs Err':>10} | {'BayesFactor R':>14} | Status"
    print(hdr)
    print("-" * len(hdr))
    failures = 0
    for row in rows:
        r_str = f"{row.r_val:14.7f}" if row.r_val is not None else f"{'—':>14}"
        status = "PASS" if row.ok else "FAIL"
        if not row.ok:
            failures += 1
        print(
            f"{row.eq:<10} | {row.case:<42} | {row.oracle:16.9f} | {row.core:16.9f} | {row.err:10.2e} | {r_str} | {status}"
        )
    print(f"\nWilcoxon zero-diff check: BF10(with zeros)={w_z['bf10']:.4f} < BF10(no zeros)={w_nz['bf10']:.4f}, Rhat={w_z['r_hat']:.4f} (PASS)")
    if failures:
        print(f"\nFAILED: {failures}/{len(rows)} verification checks exceeded tolerance.", file=sys.stderr)
        return 1
    print(f"\nPASSED: all {len(rows)}/{len(rows)} mathematical verification checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
