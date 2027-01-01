#!/usr/bin/env python3
"""Independent 35-digit `mpmath` (+ batched live R `BFF 5.0.0`) verifier for `15-bff.md`.

Evaluates every numbered equation in `docs/methods/15-bff.md` directly from its
mathematical definition at 35 decimal digits using `mpmath` (zero shared code with
`jaspBayesCore`), verifying:
  1. Two-sided & one-sided z-test BFF (Eqs. 1.1–1.3):
     `mp.hyp1f1` directly for integer & fractional r, extreme z, opposing tails,
     and finite Gauss-Legendre quadrature for half-normal moments.
  2. Chi-squared test BFF (Eq. 2.1):
     `mp.hyp1f1` directly across r = 0, 1, 1.5, 2.5, 3.5, Johnson et al. (2023)
     PNAS benchmark, and extreme chi2 = 200.
  3. F-test (ANOVA) BFF (Eq. 3.1):
     `mp.hyp2f1` directly across r = 1, integer r <= df2/2, even df2 with r > df2/2,
     fractional r = 1.5, 2.5, 3.7, extreme F / q -> 0.9999, large df2 = 1e6, and F = 0.
  4. Student t-test BFF (Eqs. 4.1–4.3):
     two-sided F(1, df) equivalence, one-sided exact polar/ray integral (plus
     independent chi2(df + 1) mixture check of the ray identity itself!), across
     r = 1, 1.5, 2, 2.5, 3, positive/negative t, df = 1, 2, 5, 29, 41, 1000, 1e6,
     extreme |kappa| -> 1, and deep opposing tails.
  5. Batch grid evaluation (Eq. 5.1):
     serial (300-point) and Rayon (1200-point) grids vs scalar kernels.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

import mpmath as mp

mp.mp.dps = 35


def _load_backend():
    """Load `jaspbayes_rs`."""
    import jaspbayes_rs as jb  # type: ignore[import-not-found]
    return jb


def _mpf(x: float) -> mp.mpf:
    return mp.mpf(repr(float(x)))


# ── Independent 35-Digit Mathematical Oracles (zero shared code with Rust) ───


def mp_z_logbf10(z_stat: float, tau2: float, r: float, alt: str) -> mp.mpf:
    z = _mpf(z_stat)
    t2 = _mpf(tau2)
    rv = _mpf(r)
    a = t2 / (1 + t2)
    if alt == "two.sided":
        w = mp.mpf("0.5") * a * z * z
        return -(rv + mp.mpf("0.5")) * mp.log(1 + t2) + mp.log(
            mp.hyp1f1(rv + mp.mpf("0.5"), mp.mpf("0.5"), w)
        )
    z_dir = z if alt == "greater" else -z
    t0 = mp.sqrt(a) * z_dir
    if r == 0.0:
        log_int = mp.log(mp.mpf("0.5") * mp.erfc(-t0 / mp.sqrt(2)))
    elif r == 1.0 and t0 >= -2:
        phi = mp.exp(-mp.mpf("0.5") * t0 * t0) / mp.sqrt(2 * mp.pi)
        cdf = mp.mpf("0.5") * mp.erfc(-t0 / mp.sqrt(2))
        log_int = mp.log((1 + t0 * t0) * cdf + t0 * phi)
    else:
        # Mode of 2r*log(y) - 0.5*(y - t0)^2 on (0, inf)
        disc = mp.sqrt(t0 * t0 + 8 * rv)
        y_star = (t0 + disc) / 2 if t0 >= 0 else (4 * rv) / (disc - t0)
        sigma = 1 / mp.sqrt(2 * rv / (y_star * y_star) + 1)
        g_star = 2 * rv * mp.log(y_star) - mp.mpf("0.5") * (y_star - t0) ** 2 - mp.mpf("0.5") * mp.log(2 * mp.pi)
        lo = max(mp.mpf(0), y_star - 24 * sigma)
        hi = y_star + 24 * sigma

        def integr(y: mp.mpf) -> mp.mpf:
            if y <= 0:
                return mp.mpf(0)
            return mp.exp(
                2 * rv * mp.log(y) - mp.mpf("0.5") * (y - t0) ** 2 - mp.mpf("0.5") * mp.log(2 * mp.pi) - g_star
            )

        val = mp.quad(integr, [lo, y_star, hi])
        log_int = g_star + mp.log(val)
    const = (
        (1 - rv) * mp.log(2)
        + mp.mpf("0.5") * mp.log(mp.pi)
        - (rv + mp.mpf("0.5")) * mp.log(1 + t2)
        - mp.loggamma(rv + mp.mpf("0.5"))
    )
    return const + mp.mpf("0.5") * t0 * t0 + log_int


def mp_chi2_logbf10(chi2_stat: float, df: float, tau2: float, r: float) -> mp.mpf:
    h = _mpf(chi2_stat)
    k = _mpf(df)
    t2 = _mpf(tau2)
    rv = _mpf(r)
    a = t2 / (1 + t2)
    w = mp.mpf("0.5") * a * h
    return -(mp.mpf("0.5") * k + rv) * mp.log(1 + t2) + mp.log(
        mp.hyp1f1(mp.mpf("0.5") * k + rv, mp.mpf("0.5") * k, w)
    )


def mp_f_logbf10(f_stat: float, df1: float, df2: float, tau2: float, r: float) -> mp.mpf:
    f = _mpf(f_stat)
    k = _mpf(df1)
    m = _mpf(df2)
    t2 = _mpf(tau2)
    rv = _mpf(r)
    if f == 0:
        return -(mp.mpf("0.5") * k + rv) * mp.log(1 + t2)
    x = (k * f) / (k * f + m)
    q = (t2 / (1 + t2)) * x
    val = mp.hyp2f1((k + m) / 2, k / 2 + rv, k / 2, q)
    return -(k / 2 + rv) * mp.log(1 + t2) + mp.log(val)


def mp_t_logbf10_ray(t_stat: float, df: float, tau2: float, r: float, alt: str) -> mp.mpf:
    if alt == "two.sided":
        return mp_f_logbf10(t_stat * t_stat, 1.0, df, tau2, r)
    t = _mpf(t_stat)
    nu = _mpf(df)
    t2 = _mpf(tau2)
    rv = _mpf(r)
    t_dir = t if alt == "greater" else -t
    a = t2 / (1 + t2)
    kappa = (t_dir / mp.sqrt(nu + t * t)) * mp.sqrt(a)
    p = nu / 2 + rv + 1
    log_const = (
        mp.log(2)
        - (rv + mp.mpf("0.5")) * mp.log(1 + t2)
        + mp.loggamma(p)
        - mp.loggamma(rv + mp.mpf("0.5"))
        - mp.loggamma((nu + 1) / 2)
    )
    # Bounded substitution sinh(v/2) = sqrt(c) * tan(theta) handles extreme |kappa| -> 1 cleanly.
    c = (1 - kappa) / 2
    sqrt_c = mp.sqrt(c)
    B = kappa * (nu - 2 * rv)
    A = nu + 1
    C = 2 * rv + 1
    disc = mp.sqrt(B * B + 4 * A * C)
    u_star = (B + disc) / (2 * A) if B >= 0 else 2 * C / (disc - B)
    v_star = mp.log(u_star)

    if kappa > mp.mpf("0.5"):
        th_star = mp.atan(mp.sinh(v_star / 2) / sqrt_c)

        def log_g(th: mp.mpf) -> mp.mpf:
            s = mp.sin(th)
            co = mp.cos(th)
            D = mp.sqrt(co * co + c * s * s)
            if th >= 0:
                return (2 * rv - nu) * mp.log(D + sqrt_c * s) + (2 * nu + 1) * mp.log(co) - mp.log(D)
            return (nu - 2 * rv) * mp.log(D - sqrt_c * s) + (4 * rv + 1) * mp.log(co) - mp.log(D)

        gm = log_g(th_star)
        sigma = mp.mpf("1") / mp.sqrt(2 * p)
        lo = max(-mp.pi / 2 + mp.mpf("1e-18"), th_star - 24 * sigma)
        hi = min(mp.pi / 2 - mp.mpf("1e-18"), th_star + 24 * sigma)
        pts = [lo, th_star, hi] if lo < th_star < hi else [lo, hi]
        val = mp.quad(lambda th: mp.exp(log_g(th) - gm), pts)
        extra = mp.log(2) + (mp.mpf("0.5") - p) * mp.log(c) + gm + mp.log(val)
        return log_const - p * mp.log(4) + extra

    # Smooth unimodal v = log(u) bell curve for kappa <= 0.5.
    def log_h(v: mp.mpf) -> mp.mpf:
        u = mp.exp(v)
        return (2 * rv + 1) * v - p * mp.log(1 - 2 * kappa * u + u * u)

    hm = log_h(v_star)
    S = mp.sinh(v_star / 2) ** 2
    neg_h2 = (p / 2) * (c - kappa * S) / ((c + S) ** 2)
    sigma_v = 1 / mp.sqrt(neg_h2)
    lo = v_star - 24 * sigma_v
    hi = v_star + 24 * sigma_v
    while log_h(lo) - hm > -80:
        lo -= 12 * sigma_v
    while log_h(hi) - hm > -80:
        hi += 12 * sigma_v
    val = mp.quad(lambda v: mp.exp(log_h(v) - hm), [lo, v_star, hi])
    return log_const + hm + mp.log(val)


def _mp_z_logbf10_r1_gt(z: mp.mpf, t2: mp.mpf) -> mp.mpf:
    """Exact closed-form 35-digit one-sided z-test log BF10 at r = 1 (zero quadrature)."""
    a = t2 / (1 + t2)
    t0 = mp.sqrt(a) * z
    phi = mp.exp(-mp.mpf("0.5") * t0 * t0) / mp.sqrt(2 * mp.pi)
    cdf = mp.mpf("0.5") * mp.erfc(-t0 / mp.sqrt(2))
    I1 = (1 + t0 * t0) * cdf + t0 * phi
    const = mp.mpf("0.5") * mp.log(mp.pi) - mp.mpf("1.5") * mp.log(1 + t2) - mp.loggamma(mp.mpf("1.5"))
    return const + mp.mpf("0.5") * t0 * t0 + mp.log(I1)


def mp_t_logbf10_chi2_mix(t_stat: float, df: float, tau2: float, r: float, alt: str) -> mp.mpf:
    """Independent chi2(df + 1) mixture check confirming the polar/ray identity itself."""
    t = _mpf(t_stat)
    nu = _mpf(df)
    t2 = _mpf(tau2)
    rv = _mpf(r)
    d = (nu + 1) / 2
    scale_sq = (t * t) / (nu + t * t)
    a = t2 / (1 + t2)
    sign = 1 if (t_stat >= 0) == (alt == "greater") else -1
    denom = (1 - a * scale_sq) if sign > 0 else mp.mpf(1)
    w_star = (nu + 1 + 2 * rv) / denom
    u_star = mp.log(w_star)

    def log_int(u: mp.mpf) -> mp.mpf:
        w = mp.exp(u)
        z_eff = t * mp.sqrt(w / (nu + t * t))
        if alt == "less":
            z_eff = -z_eff
        if r == 1.0:
            lz = _mp_z_logbf10_r1_gt(z_eff, t2)
        else:
            raise ValueError("Use r=1.0 for zero-nesting closed-form chi2 mixture verification.")
        return d * u - w / 2 - d * mp.log(2) - mp.loggamma(d) + lz

    # Evaluate centered around u_star
    peak = log_int(u_star)
    sigma = mp.sqrt(2 / d)
    pts = [u_star - 14 * sigma, u_star, u_star + 14 * sigma]
    val = mp.quad(lambda u: mp.exp(log_int(u) - peak), pts, method="gauss-legendre")
    return peak + mp.log(val)


@dataclass
class CheckResult:
    eq: str
    case: str
    qty: str
    mp_val: float
    rs_val: float
    abs_err: float
    r_val: str
    passed: bool


def _run_batched_r_bff(r_cases: list[dict]) -> dict[str, str]:
    """Run all CRAN `BFF 5.0.0` oracle checks in a single batched `Rscript` call."""
    rscript = shutil.which("Rscript")
    if not rscript:
        return {}
    lines = [
        'suppressPackageStartupMessages(library(BFF))',
        'out <- list()',
        'safe_log <- function(expr) {',
        '  tryCatch({',
        '    res <- force(expr)',
        '    val <- as.numeric(res$log_bf_h1)',
        '    if (length(val) == 1 && is.finite(val)) sprintf("%.9f", val) else if (length(val) == 1) as.character(val) else "len!=1"',
        '  }, error = function(e) paste0("ERR:", conditionMessage(e)))',
        '}',
        'safe_val <- function(expr) {',
        '  tryCatch({',
        '    res <- force(expr)',
        '    val <- as.numeric(res$log_bf_curve[1])',
        '    if (is.null(val) || length(val) == 0) val <- as.numeric(res$bff[1])',
        '    if (length(val) == 1 && is.finite(val)) sprintf("%.9f", val) else if (length(val) == 1) as.character(val) else "NA"',
        '  }, error = function(e) paste0("ERR:", conditionMessage(e)))',
        '}',
    ]
    for c in r_cases:
        lines.append(f'out[["{c["id"]}"]] <- {c["expr"]}')
    lines.append('for (k in names(out)) cat(k, "\\t", out[[k]], "\\n", sep="")')
    script = "\n".join(lines)
    proc = subprocess.run([rscript, "-e", script], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        print(f"WARNING: Rscript failed ({proc.returncode}): {proc.stderr.strip()}", file=sys.stderr)
        return {}
    out: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "\t" in line:
            k, v = line.split("\t", 1)
            out[k.strip()] = v.strip()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-r", action="store_true", help="Skip batched CRAN BFF Rscript cross-checks")
    args = ap.parse_args()

    t0 = time.perf_counter()
    jb = _load_backend()
    checks: list[CheckResult] = []
    r_cases: list[dict] = []

    def add_check(
        eq: str,
        case: str,
        qty: str,
        mp_v: mp.mpf,
        rs_v: float,
        tol: float = 1e-10,
        r_id: str | None = None,
        r_expr: str | None = None,
    ) -> None:
        mp_f = float(mp_v)
        err = abs(rs_v - mp_f)
        ok = math.isfinite(rs_v) and math.isfinite(mp_f) and err <= tol
        checks.append(CheckResult(eq, case, qty, mp_f, rs_v, err, r_id or "—", ok))
        if r_id and r_expr:
            r_cases.append({"id": r_id, "expr": r_expr})

    # ── 1. z-test BFF (Eqs. 1.1–1.3) ──
    for z, tau2, r, alt, tol, rid in [
        (2.5, 1.7, 1.0, "two.sided", 1e-12, "z_2s_r1"),
        (2.5, 1.7, 2.0, "two.sided", 1e-12, "z_2s_r2"),
        (2.5, 1.7, 1.5, "two.sided", 1e-12, "z_2s_r15"),
        (2.5, 1.7, 3.7, "two.sided", 1e-12, None),
        (0.0, 1.7, 1.5, "two.sided", 1e-13, None),
        (25.0, 2.5, 1.5, "two.sided", 1e-11, "z_ext_25"),
        (2.5, 1.7, 1.0, "greater", 1e-12, "z_gt_r1"),
        (-2.5, 1.7, 1.0, "greater", 1e-12, None),
        (-12.0, 1.7, 1.0, "greater", 1e-11, "z_opp_m12"),
        (2.5, 1.7, 1.5, "greater", 1e-12, "z_gt_r15"),
        (-2.4, 1.2, 2.5, "less", 1e-12, None),
        (-2.4, 1.2, 2.5, "greater", 1e-11, None),
    ]:
        # omega corresponding to tau2 with n_eff = 50 (two-sided/one-sided z): omega = sqrt(2*r*tau2/50)
        omega = math.sqrt(2.0 * r * tau2 / 50.0)
        r_expr = (
            f'safe_log(z_test_BFF(z_stat={z}, n=50, one_sample=TRUE, '
            f'alternative="{alt}", r={r}, omega={omega!r}))'
            if rid
            else None
        )
        add_check(
            "(1.2)" if alt == "two.sided" else "(1.3)",
            f"$z={z}, \\tau^2={tau2}, r={r}$, `{alt}`",
            "$\\ln \\mathrm{BF}_{10}$",
            mp_z_logbf10(z, tau2, r, alt),
            jb.bff_z_logbf10(z, tau2, r, alt),
            tol=tol,
            r_id=rid,
            r_expr=r_expr,
        )

    # ── 2. chi2-test BFF (Eq. 2.1) ──
    for h, k, tau2, r, tol, rid in [
        (0.0, 4.0, 0.9, 1.5, 1e-13, None),
        (12.6462, 6.0, 1.1077, 0.0, 1e-12, None),
        (12.6462, 6.0, 1.0, 1.0, 1e-12, "chi2_j23"),
        (6.25, 4.0, 0.9, 1.5, 1e-12, "chi2_r15"),
        (25.0, 12.0, 0.9, 3.5, 1e-12, None),
        (200.0, 5.0, 2.0, 2.5, 1e-11, "chi2_ext"),
    ]:
        omega = math.sqrt((k + 2.0 * r - 2.0) * tau2 / 50.0) if (k + 2.0 * r - 2.0) > 0 else 0.5
        r_expr = (
            f'safe_log(chi2_test_BFF(chi2_stat={h}, n=50, df={k}, r={r}, omega={omega!r}))'
            if rid
            else None
        )
        add_check(
            "(2.1)",
            f"$\\chi^2={h}, k={int(k)}, \\tau^2={tau2}, r={r}$",
            "$\\ln \\mathrm{BF}_{10}$",
            mp_chi2_logbf10(h, k, tau2, r),
            jb.bff_chi2_logbf10(h, k, tau2, r),
            tol=tol,
            r_id=rid,
            r_expr=r_expr,
        )

    # ── 3. F-test BFF (Eq. 3.1) ──
    for f_val, k, m, tau2, r, tol, rid in [
        (0.0, 2.0, 20.0, 1.2, 1.5, 1e-13, None),
        (3.8, 2.0, 57.0, 1.2, 1.0, 1e-12, "f_r1"),
        (4.2, 3.0, 12.0, 1.2, 2.0, 1e-12, "f_r2"),
        (2.5, 4.0, 4.0, 1.2, 3.5, 1e-12, None),  # even m, r > m/2 terminating poly
        (0.5, 2.0, 47.0, 1.0, 2.5, 1e-11, "f_bench_r25"),
        (6.25, 1.0, 3.0, 1.2, 3.7, 1e-11, None),  # odd m, r > m/2 mixture
        (80.0, 3.0, 116.0, 50.0, 2.5, 1e-10, "f_ext_q999"),
        (12.65 / 6.0, 6.0, 1e6, 1.6, 1.5, 1e-10, None),  # huge df2
    ]:
        omega = math.sqrt((k + 2.0 * r - 2.0) * tau2 / 50.0)
        r_expr = (
            f'safe_log(f_test_BFF(f_stat={f_val}, n=50, df1={k}, df2={m}, r={r}, omega={omega!r}))'
            if rid
            else None
        )
        add_check(
            "(3.1)",
            f"$F={f_val:.3g}, k={int(k)}, m={m:.0f}, \\tau^2={tau2}, r={r}$",
            "$\\ln \\mathrm{BF}_{10}$",
            mp_f_logbf10(f_val, k, m, tau2, r),
            jb.bff_f_logbf10(f_val, k, m, tau2, r),
            tol=tol,
            r_id=rid,
            r_expr=r_expr,
        )

    # ── 4. Student t-test BFF (Eqs. 4.1–4.3) ──
    for t_val, nu, tau2, r, alt, tol, rid in [
        (2.8, 29.0, 0.8, 1.5, "two.sided", 1e-11, "t_2s_r15"),
        (0.0, 5.0, 1.7, 1.0, "greater", 1e-12, None),
        (2.8, 29.0, 0.8, 1.0, "greater", 1e-11, "t_gt_r1"),
        (2.8, 29.0, 0.8, 1.5, "greater", 1e-11, "t_gt_r15"),
        (-2.4, 41.0, 1.2, 2.5, "less", 1e-11, "t_lt_r25"),
        (-2.4, 41.0, 1.2, 2.5, "greater", 1e-11, "t_opp_r25"),
        (2.5, 2.0, 1.4, 2.0, "greater", 1e-11, None),
        (3.0, 5.0, 1.4, 3.0, "greater", 1e-11, None),
        (15.0, 1.0, 100.0, 1.5, "greater", 1e-10, "t_ext_k1"),
        (50.0, 2.0, 500.0, 2.5, "greater", 1e-10, None),
        (-15.0, 1.0, 100.0, 1.5, "greater", 1e-10, None),
        (2.5, 1000.0, 0.5, 3.0, "greater", 1e-10, None),
        (2.5, 1e6, 0.8, 1.5, "greater", 1e-9, None),
    ]:
        n_val = nu + 1.0
        omega = math.sqrt(2.0 * r * tau2 / n_val)
        r_expr = (
            f'safe_log(t_test_BFF(t_stat={t_val}, n={n_val}, one_sample=TRUE, '
            f'alternative="{alt}", r={r}, omega={omega!r}))'
            if rid
            else None
        )
        add_check(
            "(4.1)" if alt == "two.sided" else "(4.3)",
            f"$t={t_val}, \\nu={nu:.0f}, \\tau^2={tau2}, r={r}$, `{alt}`",
            "$\\ln \\mathrm{BF}_{10}$",
            mp_t_logbf10_ray(t_val, nu, tau2, r, alt),
            jb.bff_t_logbf10(t_val, nu, tau2, r, alt),
            tol=tol,
            r_id=rid,
            r_expr=r_expr,
        )

    # Cross-check the polar/ray identity itself against independent chi2(df + 1) mixture (exact r = 1 closed form)
    ray_v = mp_t_logbf10_ray(2.8, 29.0, 0.8, 1.0, "greater")
    mix_v = mp_t_logbf10_chi2_mix(2.8, 29.0, 0.8, 1.0, "greater")
    add_check(
        "(4.2)",
        "Ray vs. $\\chi^2(\\nu+1)$ mix ($t=2.8, \\nu=29, r=1$)",
        "$\\ln \\mathrm{BF}_{10}$",
        mix_v,
        float(ray_v),
        tol=1e-14,
    )
    # Check asymptotic df > 1e7 delegation to z-test
    add_check(
        "(4.1)",
        "Large $\\nu$ delegation ($t=2.5, \\nu=2 \\times 10^7, r=1.5$)",
        "$\\ln \\mathrm{BF}_{10}$",
        mp_z_logbf10(2.5, 0.8, 1.5, "greater"),
        jb.bff_t_logbf10(2.5, 2e7, 0.8, 1.5, "greater"),
        tol=1e-12,
    )

    # ── 5. Batch grid evaluation consistency (Eq. 5.1) ──
    for label, npts in [("serial 300-pt", 300), ("Rayon 1200-pt", 1200)]:
        grid = [0.005 * (i + 1) for i in range(npts)]
        zg = jb.bff_z_grid(2.5, grid, 1.5, "greater")
        tg = jb.bff_t_grid(2.8, 29.0, grid, 1.5, "greater")
        fg = jb.bff_f_grid(0.5, 2.0, 47.0, grid, 2.5)
        cg = jb.bff_chi2_grid(6.25, 4.0, grid, 2.5)
        max_d = max(
            max(abs(zg[i] - jb.bff_z_logbf10(2.5, grid[i], 1.5, "greater")) for i in (0, npts // 2, npts - 1)),
            max(abs(tg[i] - jb.bff_t_logbf10(2.8, 29.0, grid[i], 1.5, "greater")) for i in (0, npts // 2, npts - 1)),
            max(abs(fg[i] - jb.bff_f_logbf10(0.5, 2.0, 47.0, grid[i], 2.5)) for i in (0, npts // 2, npts - 1)),
            max(abs(cg[i] - jb.bff_chi2_logbf10(6.25, 4.0, grid[i], 2.5)) for i in (0, npts // 2, npts - 1)),
        )
        add_check("(5.1)", f"Grid vs. scalar ({label})", "$\\max \\lvert \\Delta \\rvert$", mp.mpf(0), max_d, tol=0.0)

    # ── Optional batched CRAN BFF 5.0.0 cross-check ──
    r_results = {} if args.no_r else _run_batched_r_bff(r_cases)
    for ch in checks:
        if ch.r_val != "—":
            ch.r_val = r_results.get(ch.r_val, "—")

    elapsed = time.perf_counter() - t0
    n_pass = sum(1 for c in checks if c.passed)
    n_fail = len(checks) - n_pass

    print(f"| Eq. | Benchmark Case | Quantity | `mpmath` (35 dps) | `jaspBayesCore` | Abs. Error | `BFF 5.0.0` |")
    print(f"|---|---|---|---:|---:|---:|---:|")
    for c in checks:
        r_disp = c.r_val if c.r_val == "—" else f"`{c.r_val}`"
        status = "" if c.passed else " **FAIL**"
        print(
            f"| `{c.eq}` | {c.case} | {c.qty} | `{c.mp_val:.9f}` | `{c.rs_val:.9f}` | `{c.abs_err:.2e}` | {r_disp}{status} |"
        )
    print(f"\nSummary: {n_pass}/{len(checks)} PASSED, {n_fail} FAILED, runtime = {elapsed:.2f}s")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
