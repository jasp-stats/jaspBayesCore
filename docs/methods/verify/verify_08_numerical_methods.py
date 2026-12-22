#!/usr/bin/env python3
"""Independent 50-digit `mpmath` (+ optional R `Rmath`/`stats`) verifier for `08-numerical-methods.md`.

Invokes the Rust verification probe (`cargo run --release --quiet --example verify_math_probe`)
to evaluate every public primitive in `math/{quad, qmc, special}.rs` and exercises the internal
`fast_quantiles_from_log_density` path via `jaspbayes_rs.pearson_bf_from_stat` on sharp peaks.
Compares every Rust output against independent 50-digit `mpmath` formulas (zero shared code)
and optionally cross-checks against R `stats` / `Rmath` in a single batched `Rscript` call.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

import mpmath as mp
import jaspbayes_rs as jb

mp.mp.dps = 50

CORE_ROOT = pathlib.Path(__file__).resolve().parents[3]


# ── Independent 50-Digit Mathematical Oracles (zero shared code with Rust) ───


def mp_stirling_corr(x: mp.mpf) -> mp.mpf:
    """Exact Stirling remainder Delta(x) = ln Gamma(x) - ((x - 1/2) ln x - x + 1/2 ln(2*pi))."""
    if x <= mp.mpf("1e12"):
        return mp.loggamma(x) - ((x - mp.mpf("0.5")) * mp.log(x) - x + mp.mpf("0.5") * mp.log(2 * mp.pi))
    # Asymptotic Bernoulli expansion exact to > 100 digits for x > 1e12
    inv = 1 / x
    inv2 = inv * inv
    return inv * (
        mp.mpf(1) / 12
        - inv2 / 360
        + inv2 * inv2 / 1260
        - inv2 * inv2 * inv2 / 1680
    )


def mp_log_dt_scaled(x: mp.mpf, loc: mp.mpf, scale: mp.mpf, df: mp.mpf) -> mp.mpf:
    z = (x - loc) / scale
    return (
        -mp.log(scale)
        + mp.loggamma((df + 1) / 2)
        - mp.loggamma(df / 2)
        - mp.mpf("0.5") * mp.log(mp.pi * df)
        - ((df + 1) / 2) * mp.log(1 + (z * z) / df)
    )


def _mp_log_pcfd_neg_int(n: int, z: mp.mpf) -> mp.mpf:
    """Exact log D_{-n}(z) via DLMF 12.8.1 recurrence / minimal continued fraction."""
    if z <= 0:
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
    m = n + max(45, int(320 / float(z)))
    r = (-z + mp.sqrt(z * z + 4 * m)) / (2 * m)
    ratios = [mp.mpf(0)] * (n + 1)
    for k in range(m, 0, -1):
        r = 1 / (z + k * r)
        if k <= n:
            ratios[k] = r
    return -(z * z) / 4 + mp.fsum(mp.log(ratios[k]) for k in range(1, n + 1))


def mp_log_dnct(t: mp.mpf, df: mp.mpf, ncp: mp.mpf) -> mp.mpf:
    """Exact noncentral-t log-density via DLMF 12.5.1 (moderate df) or chi-square quadrature (huge df)."""
    if ncp == 0:
        return mp_log_dt_scaled(t, mp.mpf(0), mp.mpf(1), df)
    df_int = int(df)
    if df == df_int and 1 <= df_int <= 5000:
        z = -(t * ncp) / mp.sqrt(df + t * t)
        log_d = _mp_log_pcfd_neg_int(df_int + 1, z)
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
    # Huge df (e.g. df = 1e8): integrate directly in standardized chi-square variable
    # v = df + sqrt(2*df)*w, dv = sqrt(2*df) dw, independent of Rust's s = sqrt(V/df) formulation.
    sig_v = mp.sqrt(2 * df)
    log_c = (
        -mp.mpf("0.5") * mp.log(2 * mp.pi)
        - (df / 2) * mp.log(2)
        - mp.loggamma(df / 2)
        + mp.log(sig_v)
    )

    def log_h(w: mp.mpf) -> mp.mpf:
        v = df + sig_v * w
        if v <= 0:
            return -mp.inf
        s = mp.sqrt(v / df)
        return (
            mp.log(s)
            - mp.mpf("0.5") * (t * s - ncp) ** 2
            + (df / 2 - 1) * mp.log(v)
            - v / 2
        )

    peak = log_h(mp.mpf(0))
    val = mp.quad(lambda w: mp.exp(log_h(w) - peak), [-14, 0, 14], method="gauss-legendre")
    return log_c + peak + mp.log(val)


def mp_log_ndtr(z: mp.mpf) -> mp.mpf:
    """Exact 50-digit ln Phi(z) via erfc (left tail) or log1p(-erfc/2) (right tail)."""
    if z > 0:
        q = mp.mpf("0.5") * mp.erfc(z / mp.sqrt(2))
        return mp.log1p(-q)
    return mp.log(mp.mpf("0.5") * mp.erfc(-z / mp.sqrt(2)))


def mp_log_norm_ppf(log_p: mp.mpf) -> mp.mpf:
    """Exact 50-digit inversion of ln Phi(z) = log_p."""
    if log_p > -mp.log(2):
        # Upper half: Phi(z) = exp(log_p) => 1 - Phi(z) = -expm1(log_p)
        log_q = mp.log(-mp.expm1(log_p))
        return -mp_log_norm_ppf(log_q)
    # Initial guess + safeguarded 50-digit Newton on g(z) = ln Phi(z) - log_p
    t = max(mp.mpf(1), -2 * log_p)
    z = -mp.sqrt(max(mp.mpf(1), t - mp.log(mp.pi * t)))
    for _ in range(30):
        cur = mp_log_ndtr(z)
        diff = cur - log_p
        if abs(diff) <= mp.mpf("1e-42") * max(mp.mpf(1), abs(log_p)):
            break
        log_phi = -mp.mpf("0.5") * z * z - mp.mpf("0.5") * mp.log(2 * mp.pi)
        slope = mp.exp(log_phi - cur)
        z -= diff / slope
    return z


def mp_log_pbeta(x: mp.mpf, a: mp.mpf, b: mp.mpf) -> mp.mpf:
    """Fast 50-digit ln I_x(a, b): direct mp.betainc for moderate (a, b), shifted Gauss-Legendre for huge (a, b)."""
    if a == b and x == mp.mpf("0.5"):
        return -mp.log(2)
    if a + b <= 500:
        if x > (a + 1) / (a + b + 2):
            q = mp.betainc(b, a, 0, 1 - x, regularized=True)
            return mp.log1p(-q)
        return mp.log(mp.betainc(a, b, 0, x, regularized=True))
    # Huge (a, b) with x < mean = a/(a+b): integrate shifted exact Beta log-density on [x - width, x]
    # where the integrand is strictly increasing to its peak at t = x!
    log_b_ab = mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)

    def log_pdf(t: mp.mpf) -> mp.mpf:
        return (a - 1) * mp.log(t) + (b - 1) * mp.log1p(-t) - log_b_ab

    mu = a / (a + b)
    if x <= mu:
        peak = log_pdf(x)
        # Slope at x: d/dt log_pdf(x) = (a-1)/x - (b-1)/(1-x) > 0
        slope = (a - 1) / x - (b - 1) / (1 - x)
        # Drop > 150 log-units (tail < 1e-65)
        span = min(x, max(mp.mpf("1e-6"), mp.mpf(180) / slope if slope > 0 else 16 * mp.sqrt(a * b) / (a + b) ** 1.5))
        lo = max(mp.mpf(0), x - span)
        # Refine lo so log_pdf(lo) < peak - 140
        while lo > 0 and log_pdf(lo) > peak - 140:
            span *= 2
            lo = max(mp.mpf(0), x - span)
        val = mp.quad(lambda t: mp.exp(log_pdf(t) - peak), [lo, x], method="gauss-legendre")
        return peak + mp.log(val)
    return mp.log1p(-mp.exp(mp_log_pbeta(1 - x, b, a)))


def mp_inv_log_beta_cdf(log_p: mp.mpf, a: mp.mpf, b: mp.mpf) -> mp.mpf:
    """Exact 50-digit inversion of ln I_x(a, b) = log_p via logit bisection + Newton."""
    lo, hi = mp.mpf(-200), mp.mpf(200)
    while mp_log_pbeta(1 / (1 + mp.exp(-lo)), a, b) > log_p:
        lo *= 2
    while mp_log_pbeta(1 / (1 + mp.exp(-hi)), a, b) < log_p:
        hi *= 2
    for _ in range(180):
        mid = (lo + hi) / 2
        if hi - lo < mp.mpf("1e-40"):
            break
        x = mp.exp(mid) / (1 + mp.exp(mid)) if mid < 0 else 1 / (1 + mp.exp(-mid))
        if mp_log_pbeta(x, a, b) < log_p:
            lo = mid
        else:
            hi = mid
    u = (lo + hi) / 2
    return mp.exp(u) / (1 + mp.exp(u)) if u < 0 else 1 / (1 + mp.exp(-u))


def mp_radical_inverse(n: int, base: int) -> mp.mpf:
    """Exact base-b radical inverse phi_b(n) in 50-digit arithmetic."""
    r = mp.mpf(0)
    f = mp.mpf(1)
    b = mp.mpf(base)
    while n > 0:
        f /= b
        r += f * (n % base)
        n //= base
    return r


def mp_trunc_norm_moments_and_ks(a_f: float, b_f: float, draws: list[float]) -> tuple[float, float, float]:
    """Exact 50-digit truncated N(0, 1) mean, variance, and 1-sample KS statistic D_n."""
    a, b = mp.mpf(str(a_f)), mp.mpf(str(b_f))
    # Work stably in log-space for extreme tails like [8, 10] and [8, 8.01]
    if a > 0:
        log_sa = mp_log_ndtr(-a)
        log_sb = mp_log_ndtr(-b)
        log_z = log_sa + mp.log1p(-mp.exp(log_sb - log_sa))
    elif b < 0:
        log_fa = mp_log_ndtr(a)
        log_fb = mp_log_ndtr(b)
        log_z = log_fb + mp.log1p(-mp.exp(log_fa - log_fb))
    else:
        log_z = mp.log(mp.ncdf(b) - mp.ncdf(a))

    log_phi_a = -mp.mpf("0.5") * a * a - mp.mpf("0.5") * mp.log(2 * mp.pi)
    log_phi_b = -mp.mpf("0.5") * b * b - mp.mpf("0.5") * mp.log(2 * mp.pi)
    phi_a_over_z = mp.exp(log_phi_a - log_z)
    phi_b_over_z = mp.exp(log_phi_b - log_z)
    mean = phi_a_over_z - phi_b_over_z
    var = 1 + (a * phi_a_over_z - b * phi_b_over_z) - mean * mean

    # Exact 1-sample KS statistic on sorted draws (evaluate CDF at 25 dps for speed)
    s_draws = sorted(draws)
    n = len(s_draws)
    d_max = 0.0
    with mp.workdps(30):
        a30, b30 = mp.mpf(str(a_f)), mp.mpf(str(b_f))
        if a_f > 0:
            lsa = mp_log_ndtr(-a30)
            lsb = mp_log_ndtr(-b30)
            lz = lsa + mp.log1p(-mp.exp(lsb - lsa))
        elif b_f < 0:
            lfa = mp_log_ndtr(a30)
            lfb = mp_log_ndtr(b30)
            lz = lfb + mp.log1p(-mp.exp(lfa - lfb))
        else:
            fa0 = mp.ncdf(a30)
            z0 = mp.ncdf(b30) - fa0
        for i, xv in enumerate(s_draws, 1):
            xm = mp.mpf(str(xv))
            if a_f > 0:
                lsx = mp_log_ndtr(-xm)
                # F(x) = (S(a) - S(x)) / (S(a) - S(b))
                cdf_val = float(mp.exp(lsa + mp.log1p(-mp.exp(lsx - lsa)) - lz))
            elif b_f < 0:
                lfx = mp_log_ndtr(xm)
                cdf_val = float(mp.exp(lfx + mp.log1p(-mp.exp(lfa - lfx)) - lz))
            else:
                cdf_val = float((mp.ncdf(xm) - fa0) / z0)
            d_hi = abs(i / n - cdf_val)
            d_lo = abs(cdf_val - (i - 1) / n)
            if d_hi > d_max:
                d_max = d_hi
            if d_lo > d_max:
                d_max = d_lo
    return float(mean), float(var), d_max


def mp_pearson_quantiles(r_f: float, n: int, kappa_f: float, alt: str, qs: list[float]) -> list[float]:
    """Independent 35-digit mpmath posterior quantiles for Pearson correlation (Ly et al., 2016)."""
    with mp.workdps(35):
        r = mp.mpf(str(r_f))
        nf = mp.mpf(n)
        a = mp.mpf(1) / mp.mpf(str(kappa_f))
        v_hat = mp.atanh(r)

        def log_h_u(u: mp.mpf) -> mp.mpf:
            rho = mp.tanh(u)
            log_1m_rho2 = -2 * mp.log(mp.cosh(u))
            z = (1 + r * rho) / 2
            log_2f1 = mp.log(mp.hyp2f1(mp.mpf("0.5"), mp.mpf("0.5"), nf - mp.mpf("0.5"), z))
            return (
                (mp.mpf("0.5") * (nf - 1) + a) * log_1m_rho2
                + (mp.mpf("1.5") - nf) * mp.log1p(-r * rho)
                + log_2f1
            )

        u_scale = 1 / mp.sqrt(nf + 2 * a - 1)
        u_lo = mp.mpf(0) if alt == "greater" else v_hat - 14 * u_scale
        u_hi = mp.mpf(0) if alt == "less" else v_hat + 14 * u_scale
        peak = log_h_u(v_hat)

        def seg_int(lo: mp.mpf, hi: mp.mpf) -> mp.mpf:
            knots = [lo, hi]
            if lo < v_hat < hi:
                knots = [lo, v_hat, hi]
            return mp.quad(lambda u: mp.exp(log_h_u(u) - peak), knots, method="gauss-legendre")

        z_tot = seg_int(u_lo, u_hi)
        out: list[float] = []
        for q_f in qs:
            target = mp.mpf(str(q_f)) * z_tot
            lo, hi = u_lo, u_hi
            x = v_hat
            for _ in range(25):
                val = seg_int(u_lo, x) - target
                if abs(val) <= mp.mpf("1e-18") * z_tot:
                    break
                if val < 0:
                    lo = x
                else:
                    hi = x
                px = mp.exp(log_h_u(x) - peak)
                cand = x - val / px if px > 0 else (lo + hi) / 2
                x = cand if lo < cand < hi else (lo + hi) / 2
                if abs(hi - lo) <= mp.mpf("1e-16"):
                    break
            out.append(float(mp.tanh(x)))
        return out


def r_math_batch() -> dict[str, float | None]:
    """Single batched Rscript call to cross-check R `stats`/`Rmath` primitives."""
    if shutil.which("Rscript") is None:
        return {}
    r_code = r"""
fmt <- function(x) {
  if (length(x) != 1 || is.na(x) || is.nan(x)) "NA"
  else if (is.infinite(x)) ifelse(x > 0, "Inf", "-Inf")
  else sprintf("%.17e", x)
}
emit <- function(k, v) cat(k, "=", fmt(v), "\n", sep="")
emit("finite_pi", integrate(function(x) 4/(1+x^2), 0, 1, rel.tol=1e-12)$value)
emit("finite_sing", integrate(function(x) x^(-0.5), 0, 1, rel.tol=1e-10)$value)
emit("semi_inf_cauchy", integrate(function(x) 1/(1+x^2), 0, Inf, rel.tol=1e-11)$value)
emit("semi_inf_exp", integrate(function(x) exp(-x), 1, Inf, rel.tol=1e-11)$value)
emit("log_inf_sharp_naive", tryCatch(log(integrate(function(x) exp(-2000 - (x-3)^2/(2e-8)), -Inf, Inf)$value), error=function(e) NA_real_))
emit("log1mexp_1e_12", log(-expm1(-1e-12)))
emit("log1mexp_50", log1p(-exp(-50)))
emit("log_dt_oost", dt((2.5 - 0.35)/0.102, df=3, log=TRUE) - log(0.102))
emit("log_dt_huge_df", dt(3.0, df=1e12, log=TRUE))
emit("log_dt_huge_x", dt(1e100, df=5, log=TRUE))
emit("log_dnct_mod", dt(2.5, df=19, ncp=3.0, log=TRUE))
emit("log_dnct_opp", suppressWarnings(dt(-10.0, df=50, ncp=20.0, log=TRUE)))
emit("log_ndtr_p10", pnorm(10.0, log.p=TRUE))
emit("log_ndtr_m8", pnorm(-8.0, log.p=TRUE))
emit("log_ndtr_m35", pnorm(-35.0, log.p=TRUE))
emit("log_ndtr_m50", pnorm(-50.0, log.p=TRUE))
emit("log_ndtr_m1000", pnorm(-1000.0, log.p=TRUE))
emit("log_norm_ppf_m1", qnorm(-1.0, log.p=TRUE))
emit("log_norm_ppf_r20", qnorm(-1e-20, log.p=TRUE))
emit("log_norm_ppf_m1000", qnorm(-1000.0, log.p=TRUE))
emit("log_norm_ppf_m1e6", qnorm(-1e6, log.p=TRUE))
emit("log_pbeta_lo", pbeta(0.2, 5, 10, log.p=TRUE))
emit("log_pbeta_hi", pbeta(0.95, 5, 10, log.p=TRUE))
emit("log_pbeta_deep", pbeta(0.5, 90000, 10000, log.p=TRUE))
emit("log_pbeta_huge_mid", pbeta(0.5, 5e6, 5e6, log.p=TRUE))
emit("inv_log_beta_bulk", qbeta(-1.0, 10, 50, log.p=TRUE))
emit("inv_log_beta_m100", qbeta(-100.0, 10, 50, log.p=TRUE))
emit("inv_log_beta_m500_a5", qbeta(-500.0, 5, 50, log.p=TRUE))
emit("inv_log_beta_m500_a30", qbeta(-500.0, 30, 50, log.p=TRUE))
emit("inv_log_beta_m500_a10", qbeta(-500.0, 10, 50, log.p=TRUE))
"""
    proc = subprocess.run(["Rscript", "--vanilla", "-e", r_code], capture_output=True, text=True)
    if proc.returncode != 0:
        return {}
    out: dict[str, float | None] = {}
    for line in proc.stdout.strip().splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if v == "NA":
            out[k] = None
        elif v == "Inf":
            out[k] = float("inf")
        elif v == "-Inf":
            out[k] = float("-inf")
        else:
            out[k] = float(v)
    return out


@dataclass
class CheckRow:
    eq: str
    case: str
    anchor: str
    oracle: float
    core: float
    tol: float
    rel_tol: bool = False
    r_val: float | None = None
    note: str = ""

    @property
    def err(self) -> float:
        return abs(self.core - self.oracle)

    @property
    def rel_err(self) -> float:
        return self.err / max(abs(self.oracle), 1e-300)

    @property
    def ok(self) -> bool:
        metric = self.rel_err if self.rel_tol else self.err
        return math.isfinite(metric) and metric <= self.tol


def run_rust_probe() -> dict:
    cmd = ["cargo", "run", "--release", "--quiet", "--example", "verify_math_probe"]
    proc = subprocess.run(cmd, cwd=CORE_ROOT, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def main() -> int:
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="Verify 08-numerical-methods.md against 50-digit mpmath and R Rmath.")
    parser.add_argument("--no-r", action="store_true", help="Skip optional R Rmath/stats cross-check.")
    args = parser.parse_args()
    use_r = not args.no_r and shutil.which("Rscript") is not None

    probe = run_rust_probe()
    r_map = r_math_batch() if use_r else {}

    rows: list[CheckRow] = []

    # ── Section 1: Adaptive G7-K15 & Log-Space Quadrature ───────────────────
    q = probe["quad"]
    rows.append(CheckRow("Eq. (1.2)", "quad_finite: int_0^1 4/(1+x^2) dx", "num-quad-finite", float(mp.pi), q["finite_pi"]["value"], 1e-12, r_val=r_map.get("finite_pi")))
    rows.append(CheckRow("Eq. (1.2)", "quad_finite: int_0^1 x^(-1/2) dx", "num-quad-finite", 2.0, q["finite_sing"]["value"], 1e-9, r_val=r_map.get("finite_sing")))
    rows.append(CheckRow("Eq. (1.3)", "quad_semi_inf_upper: int_0^inf 1/(1+x^2)", "num-quad-semi-inf", float(mp.pi / 2), q["semi_inf_cauchy"]["value"], 1e-11, r_val=r_map.get("semi_inf_cauchy")))
    rows.append(CheckRow("Eq. (1.3)", "quad_semi_inf_upper: int_1^inf e^(-x)", "num-quad-semi-inf", float(mp.exp(-1)), q["semi_inf_exp"]["value"], 1e-11, r_val=r_map.get("semi_inf_exp")))

    ref_sharp = float(-2000 + mp.mpf("0.5") * mp.log(2 * mp.pi * mp.mpf("1e-8")))
    rows.append(CheckRow("Eq. (1.4)", "quad_log_inf: sharp peak -2000, w=1e-4", "num-quad-log-inf", ref_sharp, q["log_inf_sharp"]["log_val"], 1e-10, r_val=r_map.get("log_inf_sharp_naive")))
    ref_shift = float(-500 + mp.mpf("0.5") * mp.log(2 * mp.pi))
    rows.append(CheckRow("Eq. (1.4)", "quad_log_inf: far-shifted peak x=250", "num-quad-log-inf", ref_shift, q["log_inf_shifted"]["log_val"], 1e-10))
    ref_heavy = float(mp.log(mp.pi * mp.sqrt(3) / 2))
    rows.append(CheckRow("Eq. (1.4)", "quad_log_inf: heavy-tail t_3 kernel", "num-quad-log-inf", ref_heavy, q["log_inf_heavy"]["log_val"], 1e-10))

    ref_s_gauss = float(-1500 + mp.log(mp.sqrt(2 * mp.pi) * mp.mpf("0.1") * mp.ncdf(30)))
    rows.append(CheckRow("Eq. (1.5)", "quad_log_semi_inf_upper: [2,inf) -1500", "num-quad-log-semi-inf", ref_s_gauss, q["log_semi_inf_gauss"]["log_val"], 1e-10))
    ref_s_gamma = float(-1000 + mp.log(mp.gamma(5) / 32))
    rows.append(CheckRow("Eq. (1.5)", "quad_log_semi_inf_upper: Gamma(5,2)", "num-quad-log-semi-inf", ref_s_gamma, q["log_semi_inf_gamma"]["log_val"], 1e-10))
    ref_s_lower = float(-800 + mp.log(mp.sqrt(2 * mp.pi) * mp.mpf("0.25") * mp.ncdf(12)))
    rows.append(CheckRow("Eq. (1.5)", "quad_log_semi_inf_lower: (-inf,-1] -800", "num-quad-log-semi-inf", ref_s_lower, q["log_semi_inf_lower"]["log_val"], 1e-10))

    rows.append(CheckRow("Eq. (1.6)", "quad_log_finite: [-100,100] sharp w=1e-4", "num-quad-log-finite", ref_sharp, q["log_finite_sharp"]["log_val"], 1e-10))
    ref_f_bdry = float(-500 - mp.log(20) + mp.log1p(-mp.exp(-200)))
    rows.append(CheckRow("Eq. (1.6)", "quad_log_finite: [0,10] boundary mode", "num-quad-log-finite", ref_f_bdry, q["log_finite_bdry"]["log_val"], 1e-10))

    # fast_quantiles_from_log_density exercised via pearson_bf_from_stat on sharp unimodal peak
    p_sharp = jb.pearson_bf_from_stat(0.95, 500, kappa=1.0, alternative="two-sided", ci_level=0.95)
    mp_qs_2s = mp_pearson_quantiles(0.95, 500, 1.0, "two-sided", [0.5, 0.025, 0.975])
    rows.append(CheckRow("Eq. (1.7)", "fast_quantiles: Pearson(r=0.95,n=500) med", "num-fast-quantiles", mp_qs_2s[0], p_sharp["post_median"], 1e-8))
    rows.append(CheckRow("Eq. (1.7)", "fast_quantiles: Pearson(r=0.95,n=500) lo", "num-fast-quantiles", mp_qs_2s[1], p_sharp["ci_lower"], 1e-8))
    rows.append(CheckRow("Eq. (1.7)", "fast_quantiles: Pearson(r=0.95,n=500) hi", "num-fast-quantiles", mp_qs_2s[2], p_sharp["ci_upper"], 1e-8))

    p_1s = jb.pearson_bf_from_stat(0.80, 100, kappa=1.0, alternative="greater", ci_level=0.95)
    mp_qs_1s = mp_pearson_quantiles(0.80, 100, 1.0, "greater", [0.5, 0.025, 0.975])
    rows.append(CheckRow("Eq. (1.7)", "fast_quantiles: Pearson(r=0.8,n=100,>) med", "num-fast-quantiles", mp_qs_1s[0], p_1s["post_median"], 1e-8))

    # ── Section 2: Cranley-Patterson Shifted Halton RQMC ────────────────────
    qmc = probe["qmc"]
    bases = [2, 3, 5]
    max_halton_err = 0.0
    for idx, pt in enumerate(qmc["halton_unshifted"]):
        for d, b in enumerate(bases):
            ref_u = float(mp_radical_inverse(idx + 1, b))
            max_halton_err = max(max_halton_err, abs(pt[d] - ref_u))
    rows.append(CheckRow("Eq. (2.1)", "Halton radical inverse (n=1..8, b=2,3,5)", "num-qmc-halton", 0.0, max_halton_err, 1e-15))

    shifts3 = [mp.mpf("0.3"), mp.mpf("0.7"), mp.mpf("0.9")]
    sh_refs = [float((mp_radical_inverse(1, b) + sh) % 1) for b, sh in zip(bases, shifts3)]
    max_sh_err = max(abs(a - b) for a, b in zip(qmc["halton_shifted_0"], sh_refs))
    rows.append(CheckRow("Eq. (2.2)", "Cranley-Patterson shift mod 1 (idx=0)", "num-qmc-halton", 0.0, max_sh_err, 1e-15))

    # 33rd prime = 137 (dim index 32), 40th prime = 173 (dim index 39)
    rows.append(CheckRow("Eq. (2.1)", "Halton high-dim d=32 (prime p_33=137)", "num-qmc-halton", float(mp.mpf(1) / 137), qmc["halton_high_dim"]["d32"], 1e-15))
    rows.append(CheckRow("Eq. (2.1)", "Halton high-dim d=39 (prime p_40=173)", "num-qmc-halton", float(mp.mpf(1) / 173), qmc["halton_high_dim"]["d39"], 1e-15))

    ref_cube = float((mp.e - 1) ** 3)
    rows.append(CheckRow("Eq. (2.3)", "RQMC 3D int exp(sum u) (8x128=1024)", "num-qmc-halton", ref_cube, qmc["rqmc_1024"]["est"], 3.5 * qmc["rqmc_1024"]["se"]))
    rows.append(CheckRow("Eq. (2.3)", "RQMC 3D int exp(sum u) (8x1024=8192)", "num-qmc-halton", ref_cube, qmc["rqmc_8192"]["est"], 3.5 * qmc["rqmc_8192"]["se"]))
    rqmc_var_reduction = (qmc["mc_8192"]["se"] / qmc["rqmc_8192"]["se"]) ** 2
    rqmc_err_ratio = abs(qmc["rqmc_1024"]["est"] - ref_cube) / max(abs(qmc["rqmc_8192"]["est"] - ref_cube), 1e-15)
    assert rqmc_var_reduction > 10.0, f"Expected RQMC variance reduction > 10x, got {rqmc_var_reduction:.1f}x"
    assert rqmc_err_ratio > 4.0, f"Expected super-MC error decay for 8x samples, got {rqmc_err_ratio:.1f}x"

    # ── Section 3: Core Special Functions & Log-Space Utilities ─────────────
    s = probe["special"]

    # Stirling correction
    rows.append(CheckRow("Eq. (3.1)", "stirling_corr(2.5) [exact < 10]", "special-stirling-corr", float(mp_stirling_corr(mp.mpf("2.5"))), s["stirling_corr"]["x2p5"], 1e-13))
    rows.append(CheckRow("Eq. (3.1)", "stirling_corr(10.0) [cutoff x=10]", "special-stirling-corr", float(mp_stirling_corr(mp.mpf("10"))), s["stirling_corr"]["x10"], 1e-14))
    rows.append(CheckRow("Eq. (3.1)", "stirling_corr(1e8) [asymptotic]", "special-stirling-corr", float(mp_stirling_corr(mp.mpf("1e8"))), s["stirling_corr"]["x1e8"], 1e-15, rel_tol=True))
    rows.append(CheckRow("Eq. (3.1)", "stirling_corr(1e100) [extreme]", "special-stirling-corr", float(mp_stirling_corr(mp.mpf("1e100"))), s["stirling_corr"]["x1e100"], 1e-15, rel_tol=True))

    # log1mexp
    rows.append(CheckRow("Eq. (3.2)", "log1mexp(1e-12) [expm1 branch]", "special-log1mexp", float(mp.log(-mp.expm1(-mp.mpf("1e-12")))), s["log1mexp"]["x1e_12"], 1e-14, r_val=r_map.get("log1mexp_1e_12")))
    rows.append(CheckRow("Eq. (3.2)", "log1mexp(0.5) [<= ln 2]", "special-log1mexp", float(mp.log(1 - mp.exp(-mp.mpf("0.5")))), s["log1mexp"]["x0p5"], 1e-15))
    rows.append(CheckRow("Eq. (3.2)", "log1mexp(ln 2) [cutoff]", "special-log1mexp", float(-mp.log(2)), s["log1mexp"]["xln2"], 1e-15))
    rows.append(CheckRow("Eq. (3.2)", "log1mexp(50.0) [ln1p branch]", "special-log1mexp", float(mp.log1p(-mp.exp(-mp.mpf(50)))), s["log1mexp"]["x50"], 1e-14, rel_tol=True, r_val=r_map.get("log1mexp_50")))

    # log_complement_norm_prob
    za = mp.log(1 + mp.exp(-30) + mp.exp(-50))
    ref_ca0 = float(mp.log(mp.exp(-30) + mp.exp(-50)) - za)
    ref_ca1 = float(mp.log(1 + mp.exp(-50)) - za)
    zb = mp.log(1 + mp.exp(-500) + mp.exp(-700))
    ref_cb0 = float(mp.log(mp.exp(-500) + mp.exp(-700)) - zb)
    rows.append(CheckRow("Eq. (3.3)", "log_complement: dominant idx=0 (-30,-50)", "special-log-complement", ref_ca0, s["log_complement"]["a0"], 1e-13))
    rows.append(CheckRow("Eq. (3.3)", "log_complement: non-dom idx=1 [O(1)]", "special-log-complement", ref_ca1, s["log_complement"]["a1"], 1e-14, rel_tol=True))
    rows.append(CheckRow("Eq. (3.3)", "log_complement: extreme idx=0 (-500,-700)", "special-log-complement", ref_cb0, s["log_complement"]["b0"], 1e-13))

    # log_dt_scaled
    rows.append(CheckRow("Eq. (3.4)", "log_dt_scaled: Oosterwijk t_3(0.35,0.102)", "special-log-dt", float(mp_log_dt_scaled(mp.mpf("2.5"), mp.mpf("0.35"), mp.mpf("0.102"), mp.mpf("3"))), s["log_dt_scaled"]["oost"], 1e-13, r_val=r_map.get("log_dt_oost")))
    rows.append(CheckRow("Eq. (3.4)", "log_dt_scaled: huge df=1e12 (x=3)", "special-log-dt", float(mp_log_dt_scaled(mp.mpf("3"), mp.mpf("0"), mp.mpf("1"), mp.mpf("1e12"))), s["log_dt_scaled"]["huge_df"], 1e-13, r_val=r_map.get("log_dt_huge_df")))
    rows.append(CheckRow("Eq. (3.4)", "log_dt_scaled: huge |x|=1e100 (df=5)", "special-log-dt", float(mp_log_dt_scaled(mp.mpf("1e100"), mp.mpf("0"), mp.mpf("1"), mp.mpf("5"))), s["log_dt_scaled"]["huge_x"], 1e-12, r_val=r_map.get("log_dt_huge_x")))

    # log_dnct (cross-referenced to Ch. 01 Eq. (0.1)-(0.2))
    rows.append(CheckRow("Eq. (3.5)", "log_dnct(2.5, df=19, ncp=3) [fast EM]", "special-log-dnct", float(mp_log_dnct(mp.mpf("2.5"), mp.mpf("19"), mp.mpf("3"))), s["log_dnct"]["mod"], 1e-12, r_val=r_map.get("log_dnct_mod")))
    rows.append(CheckRow("Eq. (3.5)", "log_dnct(-10, df=50, ncp=20) [opposing]", "special-log-dnct", float(mp_log_dnct(mp.mpf("-10"), mp.mpf("50"), mp.mpf("20"))), s["log_dnct"]["opp"], 1e-10, r_val=r_map.get("log_dnct_opp")))
    rows.append(CheckRow("Eq. (3.5)", "log_dnct(2, df=1e8, ncp=3) [huge df]", "special-log-dnct", float(mp_log_dnct(mp.mpf("2"), mp.mpf("1e8"), mp.mpf("3"))), s["log_dnct"]["huge_df"], 1e-10))

    # log_ndtr
    rows.append(CheckRow("Eq. (3.6)", "log_ndtr(+10) [upper erfc ln1p]", "special-log-ndtr", float(mp_log_ndtr(mp.mpf("10"))), s["log_ndtr"]["p10"], 1e-9, rel_tol=True, r_val=r_map.get("log_ndtr_p10")))
    rows.append(CheckRow("Eq. (3.6)", "log_ndtr(-8) [bulk erfc]", "special-log-ndtr", float(mp_log_ndtr(mp.mpf("-8"))), s["log_ndtr"]["m8"], 1e-9, r_val=r_map.get("log_ndtr_m8")))
    rows.append(CheckRow("Eq. (3.6)", "log_ndtr(-35) [Mills cutoff]", "special-log-ndtr", float(mp_log_ndtr(mp.mpf("-35"))), s["log_ndtr"]["m35"], 1e-9, r_val=r_map.get("log_ndtr_m35")))
    rows.append(CheckRow("Eq. (3.6)", "log_ndtr(-50) [Mills asymptotic]", "special-log-ndtr", float(mp_log_ndtr(mp.mpf("-50"))), s["log_ndtr"]["m50"], 1e-11, r_val=r_map.get("log_ndtr_m50")))
    rows.append(CheckRow("Eq. (3.6)", "log_ndtr(-1000) [extreme left tail]", "special-log-ndtr", float(mp_log_ndtr(mp.mpf("-1000"))), s["log_ndtr"]["m1000"], 1e-9, r_val=r_map.get("log_ndtr_m1000")))

    # log_norm_ppf
    rows.append(CheckRow("Eq. (3.7)", "log_norm_ppf(-1.0) [bulk statrs]", "special-log-norm-ppf", float(mp_log_norm_ppf(mp.mpf("-1"))), s["log_norm_ppf"]["m1"], 1e-12, r_val=r_map.get("log_norm_ppf_m1")))
    rows.append(CheckRow("Eq. (3.7)", "log_norm_ppf(-1e-20) [right reflection]", "special-log-norm-ppf", float(mp_log_norm_ppf(mp.mpf("-1e-20"))), s["log_norm_ppf"]["r20"], 1e-10, r_val=r_map.get("log_norm_ppf_r20")))
    rows.append(CheckRow("Eq. (3.7)", "log_norm_ppf(-1e-50) [deep right refl]", "special-log-norm-ppf", float(mp_log_norm_ppf(mp.mpf("-1e-50"))), s["log_norm_ppf"]["r50"], 1e-10))
    rows.append(CheckRow("Eq. (3.7)", "log_norm_ppf(-1000) [Newton log-space]", "special-log-norm-ppf", float(mp_log_norm_ppf(mp.mpf("-1000"))), s["log_norm_ppf"]["m1000"], 1e-12, r_val=r_map.get("log_norm_ppf_m1000")))
    rows.append(CheckRow("Eq. (3.7)", "log_norm_ppf(-1e6) [extreme left]", "special-log-norm-ppf", float(mp_log_norm_ppf(mp.mpf("-1e6"))), s["log_norm_ppf"]["m1e6"], 1e-9, r_val=r_map.get("log_norm_ppf_m1e6")))

    # log_pbeta_pair
    rows.append(CheckRow("Eq. (3.8)", "log_pbeta_pair(0.2,0.8, 5,10) [lower CF]", "special-log-pbeta", float(mp_log_pbeta(mp.mpf("0.2"), mp.mpf(5), mp.mpf(10))), s["log_pbeta_pair"]["lo"], 1e-13, r_val=r_map.get("log_pbeta_lo")))
    rows.append(CheckRow("Eq. (3.8)", "log_pbeta_pair(0.95,0.05, 5,10) [upper]", "special-log-pbeta", float(mp_log_pbeta(mp.mpf("0.95"), mp.mpf(5), mp.mpf(10))), s["log_pbeta_pair"]["hi"], 1e-13, rel_tol=True, r_val=r_map.get("log_pbeta_hi")))
    rows.append(CheckRow("Eq. (3.8)", "log_pbeta_pair(0.5,0.5, 90000,10000)", "special-log-pbeta", float(mp_log_pbeta(mp.mpf("0.5"), mp.mpf(90000), mp.mpf(10000))), s["log_pbeta_pair"]["deep"], 1e-9, r_val=r_map.get("log_pbeta_deep")))
    rows.append(CheckRow("Eq. (3.8)", "log_pbeta_pair(1-1e-12,1e-12, 20,3)", "special-log-pbeta", float(mp_log_pbeta(1 - mp.mpf("1e-12"), mp.mpf(20), mp.mpf(3))), s["log_pbeta_pair"]["near1"], 1e-9, rel_tol=True))
    rows.append(CheckRow("Eq. (3.8)", "log_pbeta_pair(0.5,0.5, 5e6,5e6) [GK15]", "special-log-pbeta", float(-mp.log(2)), s["log_pbeta_pair"]["huge_mid"], 1e-11, r_val=r_map.get("log_pbeta_huge_mid")))

    # inv_log_beta_cdf
    rows.append(CheckRow("Eq. (3.9)", "inv_log_beta_cdf(-1, 10, 50) [bulk]", "special-inv-log-beta", float(mp_inv_log_beta_cdf(mp.mpf("-1"), mp.mpf(10), mp.mpf(50))), s["inv_log_beta_cdf"]["bulk"], 1e-12, r_val=r_map.get("inv_log_beta_bulk")))
    rows.append(CheckRow("Eq. (3.9)", "inv_log_beta_cdf(-100, 10, 50) [logit]", "special-inv-log-beta", float(mp_inv_log_beta_cdf(mp.mpf("-100"), mp.mpf(10), mp.mpf(50))), s["inv_log_beta_cdf"]["m100"], 1e-12, rel_tol=True, r_val=r_map.get("inv_log_beta_m100")))
    rows.append(CheckRow("Eq. (3.9)", "inv_log_beta_cdf(-500, 5, 50) [a<10]", "special-inv-log-beta", float(mp_inv_log_beta_cdf(mp.mpf("-500"), mp.mpf(5), mp.mpf(50))), s["inv_log_beta_cdf"]["m500_a5"], 1e-12, rel_tol=True, r_val=r_map.get("inv_log_beta_m500_a5")))
    rows.append(CheckRow("Eq. (3.9)", "inv_log_beta_cdf(-500, 10, 50) [deep a,b>=10]", "special-inv-log-beta", float(mp_inv_log_beta_cdf(mp.mpf("-500"), mp.mpf(10), mp.mpf(50))), s["inv_log_beta_cdf"]["m500_a10"], 1e-12, rel_tol=True, r_val=r_map.get("inv_log_beta_m500_a10")))
    rows.append(CheckRow("Eq. (3.9)", "inv_log_beta_cdf(-500, 30, 50) [a,b>=10]", "special-inv-log-beta", float(mp_inv_log_beta_cdf(mp.mpf("-500"), mp.mpf(30), mp.mpf(50))), s["inv_log_beta_cdf"]["m500_a30"], 1e-12, rel_tol=True, r_val=r_map.get("inv_log_beta_m500_a30")))
    rows.append(CheckRow("Eq. (3.9)", "inv_log_beta_cdf(-1e-20, 10, 50) [right]", "special-inv-log-beta", float(mp_inv_log_beta_cdf(mp.mpf("-1e-20"), mp.mpf(10), mp.mpf(50))), s["inv_log_beta_cdf"]["r20"], 1e-12, rel_tol=True))

    # sample_trunc_norm_exact (4 regimes: bulk, Robert right tail, narrow log-survival, mirrored left)
    tn = s["trunc_norm"]
    tn_specs = [
        ("bulk", "TN[-1, 2] (bulk inverse-CDF)", -1.0, 2.0),
        ("tail_8_10", "TN[8, 10] (Robert 1995 exp-rej)", 8.0, 10.0),
        ("narrow_8_8p01", "TN[8, 8.01] (narrow log-surv)", 8.0, 8.01),
        ("left_m10_m8", "TN[-10, -8] (mirrored left)", -10.0, -8.0),
    ]
    tn_ks_report: list[tuple[str, float, float, float, float]] = []
    for key, label, lo, hi in tn_specs:
        rec = tn[key]
        assert rec["min"] >= lo and rec["max"] <= hi, f"{label} out of bounds [{lo}, {hi}]"
        ref_mean, ref_var, ks_d = mp_trunc_norm_moments_and_ks(lo, hi, rec["draws"])
        se_mean = math.sqrt(ref_var / 50_000.0)
        rows.append(CheckRow("Eq. (3.10)", f"{label} mean", "special-trunc-norm", ref_mean, rec["mean"], 4.5 * se_mean))
        # 1-sample KS critical value at alpha=0.005 for n=4000 is 1.73 / sqrt(4000) = 0.02735
        rows.append(CheckRow("Eq. (3.10)", f"{label} KS D_4000", "special-trunc-norm", 0.0, ks_d, 0.0274))
        tn_ks_report.append((label, ref_mean, rec["mean"], ref_var, ks_d))

    # ── Print Audit Table ───────────────────────────────────────────────────
    hdr = f"{'Eq.':<10} | {'Case':<42} | {'mpmath (50 dps)':>17} | {'jaspBayesCore':>17} | {'Abs Err':>10} | {'Rel Err':>10} | {'R Rmath/stats':>17} | Status"
    print(hdr)
    print("-" * len(hdr))
    failures = 0
    for row in rows:
        r_str = (
            f"{row.r_val:17.9g}"
            if (row.r_val is not None and math.isfinite(row.r_val))
            else (f"{str(row.r_val):>17}" if row.r_val is not None else f"{'—':>17}")
        )
        status = "PASS" if row.ok else "FAIL"
        if not row.ok:
            failures += 1
        rel_str = f"{row.rel_err:10.2e}" if row.oracle != 0.0 else f"{'—':>10}"
        print(
            f"{row.eq:<10} | {row.case:<42} | {row.oracle:17.9g} | {row.core:17.9g} | "
            f"{row.err:10.2e} | {rel_str} | {r_str} | {status}"
        )

    elapsed = time.perf_counter() - t0
    print(
        f"\nRQMC vs PRNG (N=8192, 3D int exp(sum u)): "
        f"RQMC_SE={qmc['rqmc_8192']['se']:.3e}, MC_SE={qmc['mc_8192']['se']:.3e} "
        f"(variance reduction = {rqmc_var_reduction:.1f}x, SE ratio = {qmc['mc_8192']['se']/qmc['rqmc_8192']['se']:.1f}x)"
    )
    print(
        f"quad_finite evals: smooth pi={q['finite_pi']['evals']}, singular x^(-1/2)={q['finite_sing']['evals']}; "
        f"semi_inf cauchy={q['semi_inf_cauchy']['evals']}, exp={q['semi_inf_exp']['evals']}"
    )
    print(f"Elapsed: {elapsed:.2f}s")
    if failures:
        print(f"\nFAILED: {failures}/{len(rows)} verification checks exceeded tolerance.", file=sys.stderr)
        return 1
    print(f"\nPASSED: all {len(rows)}/{len(rows)} mathematical verification checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
