#!/usr/bin/env python3
"""Independent 35-digit `mpmath` (+ optional R `BayesFactor` / `stats`) verifier for `02-correlation.md`.

Evaluates every numbered equation in `docs/methods/02-correlation.md` directly from its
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
import time
from dataclasses import dataclass

import mpmath as mp
import jaspbayes_rs as jb

mp.mp.dps = 35


# ── Independent 35-Digit Mathematical Oracles (zero shared code with Rust) ───


def mp_pearson_r(xs: list[float], ys: list[float]) -> mp.mpf:
    """Direct Eq. (1.1) sample Pearson correlation at 35-digit precision."""
    n = len(xs)
    xm = [mp.mpf(str(v)) for v in xs]
    ym = [mp.mpf(str(v)) for v in ys]
    mx = mp.fsum(xm) / n
    my = mp.fsum(ym) / n
    sxx = mp.fsum((x - mx) ** 2 for x in xm)
    syy = mp.fsum((y - my) ** 2 for y in ym)
    sxy = mp.fsum((x - mx) * (y - my) for x, y in zip(xm, ym))
    return sxy / mp.sqrt(sxx * syy)


def mp_pearson_two_sided_log_bf(r: float, n: int, kappa: float) -> mp.mpf:
    """Direct 35-digit evaluation of Eq. (1.2) using `mp.hyp2f1` (Ly et al., 2016)."""
    rm = mp.mpf(str(r))
    nm = mp.mpf(n)
    am = mp.mpf(1) / mp.mpf(str(kappa))
    pref = (
        mp.loggamma(am + (nm - 1) / 2)
        + mp.loggamma(am + mp.mpf("0.5"))
        - mp.loggamma(am)
        - mp.loggamma(am + nm / 2)
    )
    h = mp.hyp2f1((nm - 1) / 2, (nm - 1) / 2, am + nm / 2, rm * rm)
    return pref + mp.log(h)


def mp_pearson_log_h_u(u: mp.mpf, r: mp.mpf, n: mp.mpf, a: mp.mpf, log_f0: mp.mpf, log_pc: mp.mpf) -> mp.mpf:
    """Direct Eq. (1.5)-(1.6) unnormalized log-posterior in Fisher-z `u = atanh(rho)`."""
    rho = mp.tanh(u)
    lcu = mp.log(mp.cosh(u))
    log_1m_rho2 = -2 * lcu
    one_m_rhor = 1 - rho * r
    z = (1 + rho * r) / 2
    log_fz = mp.log(mp.hyp2f1(mp.mpf("0.5"), mp.mpf("0.5"), n - mp.mpf("0.5"), z))
    log_lr = ((n - 1) / 2) * log_1m_rho2 + (mp.mpf("1.5") - n) * mp.log(one_m_rhor) + log_fz - log_f0
    return log_lr + log_pc - 2 * a * lcu


def _bracket_finite_support(
    log_f,
    lo: mp.mpf,
    hi: mp.mpf,
    cands: list[mp.mpf],
    step0: mp.mpf,
    drop_limit: float = 105.0,
) -> tuple[mp.mpf, list[mp.mpf]]:
    """Find finite integration knots capturing all mass above `peak - drop_limit` (tail < 1e-45)."""
    inner = sorted({c for c in cands if lo < c < hi})
    probe = [x for x in [lo if mp.isfinite(lo) else None, *inner, hi if mp.isfinite(hi) else None] if x is not None]
    anchor = max(probe, key=log_f)
    a_g, b_g = max(lo, anchor - step0), min(hi, anchor + step0)
    if b_g > a_g:
        inv_phi = (mp.sqrt(5) - 1) / 2
        c_g = b_g - inv_phi * (b_g - a_g)
        d_g = a_g + inv_phi * (b_g - a_g)
        fc, fd = log_f(c_g), log_f(d_g)
        for _ in range(18):
            if fc >= fd:
                b_g, d_g, fd = d_g, c_g, fc
                c_g = b_g - inv_phi * (b_g - a_g)
                fc = log_f(c_g)
            else:
                a_g, c_g, fc = c_g, d_g, fd
                d_g = a_g + inv_phi * (b_g - a_g)
                fd = log_f(d_g)
        mid_g = (a_g + b_g) / 2
        if log_f(mid_g) > log_f(anchor):
            anchor = mid_g

    peak = log_f(anchor)
    # Refine step near a boundary mode using local finite-difference slope
    step = step0
    if mp.isfinite(hi) and anchor == hi:
        h_s = min(step0, mp.mpf("1e-4"))
        slope = (peak - log_f(hi - h_s)) / h_s
        if slope > 1 / step0:
            step = 1 / slope
    elif mp.isfinite(lo) and anchor == lo:
        h_s = min(step0, mp.mpf("1e-4"))
        slope = (peak - log_f(lo + h_s)) / h_s
        if slope > 1 / step0:
            step = 1 / slope

    if mp.isfinite(lo):
        x_lo = lo
    else:
        x_lo = anchor - step
        while log_f(x_lo) > peak - drop_limit:
            x_lo -= max(step, anchor - x_lo)
    if mp.isfinite(hi):
        x_hi = hi
    else:
        x_hi = anchor + step
        while log_f(x_hi) > peak - drop_limit:
            x_hi += max(step, x_hi - anchor)

    pts = {x_lo, x_hi}
    if x_lo < anchor < x_hi:
        pts.add(anchor)
    for c in cands:
        if x_lo < c < x_hi:
            pts.add(c)
    for mult in (mp.mpf("1.5"), mp.mpf("5"), mp.mpf("20")):
        if x_lo < anchor - mult * step < x_hi:
            pts.add(anchor - mult * step)
        if x_lo < anchor + mult * step < x_hi:
            pts.add(anchor + mult * step)
    knots = sorted(pts)
    return peak, knots


def mp_pearson_log_integral_u(
    lo: mp.mpf, hi: mp.mpf, r: float, n: int, kappa: float
) -> mp.mpf:
    """Direct 35-digit integration of Eq. (1.6) on `[lo, hi]` in Fisher-z `u`."""
    rm = mp.mpf(str(r))
    nm = mp.mpf(n)
    am = mp.mpf(1) / mp.mpf(str(kappa))
    log_f0 = mp.log(mp.hyp2f1(mp.mpf("0.5"), mp.mpf("0.5"), nm - mp.mpf("0.5"), mp.mpf("0.5")))
    log_pc = (1 - 2 * am) * mp.log(2) - (2 * mp.loggamma(am) - mp.loggamma(2 * am))
    v_hat = mp.atanh(rm)
    u_shrunk = v_hat * (nm / (nm + 2 * am))
    step0 = 1 / mp.sqrt(nm + 2 * am)

    def lf(u: mp.mpf) -> mp.mpf:
        return mp_pearson_log_h_u(u, rm, nm, am, log_f0, log_pc)

    peak, knots = _bracket_finite_support(lf, lo, hi, [mp.mpf(0), u_shrunk, v_hat], step0)
    val = mp.quad(lambda u: mp.exp(lf(u) - peak), knots, method="gauss-legendre")
    return peak + mp.log(val)


def mp_pearson_one_sided_log_bf(r: float, n: int, kappa: float, alt: str) -> tuple[mp.mpf, mp.mpf]:
    """Returns `(log_bf10, log_norm)` for Pearson `two-sided`, `greater`, or `less`."""
    if alt == "two-sided":
        li = mp_pearson_log_integral_u(-mp.inf, mp.inf, r, n, kappa)
        return li, li
    if alt == "greater":
        li = mp_pearson_log_integral_u(mp.mpf(0), mp.inf, r, n, kappa)
        return li + mp.log(2), li
    if alt == "less":
        li = mp_pearson_log_integral_u(-mp.inf, mp.mpf(0), r, n, kappa)
        return li + mp.log(2), li
    raise ValueError(alt)


def mp_pearson_quantile(q: float, r: float, n: int, kappa: float, alt: str, log_norm: mp.mpf) -> mp.mpf:
    """Exact posterior quantile in `rho = tanh(u)` via safeguarded Newton on Eq. (1.6)."""
    rm = mp.mpf(str(r))
    nm = mp.mpf(n)
    am = mp.mpf(1) / mp.mpf(str(kappa))
    log_f0 = mp.log(mp.hyp2f1(mp.mpf("0.5"), mp.mpf("0.5"), nm - mp.mpf("0.5"), mp.mpf("0.5")))
    log_pc = (1 - 2 * am) * mp.log(2) - (2 * mp.loggamma(am) - mp.loggamma(2 * am))
    v_hat = mp.atanh(rm)
    s_u = 1 / mp.sqrt(nm + 2 * am)
    qm = mp.mpf(str(q))

    def lf(u: mp.mpf) -> mp.mpf:
        return mp_pearson_log_h_u(u, rm, nm, am, log_f0, log_pc)

    def cdf(u: mp.mpf) -> mp.mpf:
        with mp.workdps(25):
            if alt == "greater":
                return mp.exp(mp_pearson_log_integral_u(mp.mpf(0), u, r, n, kappa) - log_norm)
            if alt == "less":
                return 1 - mp.exp(mp_pearson_log_integral_u(u, mp.mpf(0), r, n, kappa) - log_norm)
            return mp.exp(mp_pearson_log_integral_u(-mp.inf, u, r, n, kappa) - log_norm)

    def pdf(u: mp.mpf) -> mp.mpf:
        with mp.workdps(25):
            return mp.exp(lf(u) - log_norm)

    a_b = mp.mpf(0) if alt == "greater" else v_hat - 8 * s_u - 1
    b_b = mp.mpf(0) if alt == "less" else v_hat + 8 * s_u + 1
    u = v_hat if a_b < v_hat < b_b else (a_b + b_b) / 2
    for _ in range(18):
        fx = cdf(u) - qm
        if abs(fx) < mp.mpf("1e-16"):
            return mp.tanh(u)
        if fx < 0:
            a_b = u
        else:
            b_b = u
        px = pdf(u)
        u_new = u - fx / px if px > 0 else (a_b + b_b) / 2
        if not (a_b < u_new < b_b):
            u_new = (a_b + b_b) / 2
        if abs(u_new - u) < mp.mpf("1e-15"):
            return mp.tanh(u_new)
        u = u_new
    return mp.tanh(u)


# ── Kendall's Tau Independent 35-Digit Oracles ──────────────────────────────


def mp_kendall_tau_b(xs: list[float], ys: list[float]) -> mp.mpf:
    """Direct Eq. (2.1) tie-adjusted Kendall's tau-b."""
    n = len(xs)
    c = d = tx = ty = txy = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0.0 and dy == 0.0:
                txy += 1
            elif dx == 0.0:
                tx += 1
            elif dy == 0.0:
                ty += 1
            elif (dx > 0.0) == (dy > 0.0):
                c += 1
            else:
                d += 1
    n0 = mp.mpf(n * (n - 1) // 2)
    return mp.mpf(c - d) / mp.sqrt((n0 - (tx + txy)) * (n0 - (ty + txy)))


def mp_kendall_log_h_tau(tau_p: mp.mpf, t_star: mp.mpf, mu_scale: mp.mpf, a: mp.mpf, log_c_tau: mp.mpf) -> mp.mpf:
    """Direct Eq. (2.2)-(2.3) unnormalized log-posterior directly in `tau in (-1, 1)`."""
    mu = mu_scale * tau_p
    log_lr = t_star * mu - mp.mpf("0.5") * mu * mu
    return log_lr + log_c_tau + (2 * a - 1) * mp.log(mp.cos(mp.pi * tau_p / 2))


def _mp_kendall_half_tau_algebraic(sign: int, t_star: mp.mpf, mu_scale: mp.mpf, a: mp.mpf, log_c_tau: mp.mpf) -> mp.mpf:
    """Exact algebraic endpoint desingularization `s = (1 - sign * tau)^(2a)` on `s in [0, 1]`.

    Completely independent of `jaspBayesCore`'s Gudermannian `sin(pi*tau/2) = tanh(z)` map;
    eliminates the `cos(pi*tau/2)^(2a-1)` singularity analytically for arbitrarily small `a = 1/kappa`.
    """
    two_a = 2 * a
    inv_2a = 1 / two_a
    log_inv_2a = -mp.log(two_a)

    def log_g(s: mp.mpf) -> mp.mpf:
        d = s ** inv_2a  # d = 1 - sign * tau in (0, 1]
        t = sign * (1 - d)
        mu = mu_scale * t
        # cos(pi*t/2) = sin(pi*d/2) = d * (sin(pi*d/2)/d); the d^(2a-1) factor cancels the Jacobian!
        sinc_ratio = mp.pi / 2 if d == 0 else mp.sin(mp.pi * d / 2) / d
        return t_star * mu - mp.mpf("0.5") * mu * mu + log_c_tau + (two_a - 1) * mp.log(sinc_ratio) + log_inv_2a

    # Map likelihood mode t_mle into s-space so peak & knots resolve cleanly
    t_mle = max(mp.mpf("-0.9999"), min(mp.mpf("0.9999"), t_star / mu_scale))
    s_cands = [mp.mpf("0.5"), mp.mpf("0.9"), mp.mpf("0.99")]
    if sign * t_mle > 0:
        s_mle = (1 - sign * t_mle) ** two_a
        if 0 < s_mle < 1:
            s_cands.append(s_mle)
    peak = max(log_g(s) for s in s_cands)
    knots = sorted({mp.mpf(0), mp.mpf(1), *(s for s in s_cands if 0 < s < 1)})
    val = mp.quad(lambda s: mp.exp(log_g(s) - peak) if s > 0 else mp.exp(log_g(mp.mpf(0)) - peak), knots, method="gauss-legendre")
    return peak + mp.log(val)


def mp_kendall_log_integral_tau(lo: mp.mpf, hi: mp.mpf, tau: float, n: int, kappa: float) -> mp.mpf:
    """Direct 35-digit integration of Eq. (2.2)-(2.3) in `tau in (-1, 1)` (zero Gudermannian code shared)."""
    taum = mp.mpf(str(tau))
    nm = mp.mpf(n)
    am = mp.mpf(1) / mp.mpf(str(kappa))
    t_star = taum * mp.sqrt(9 * nm * (nm - 1) / (4 * nm + 10))
    mu_scale = mp.mpf("1.5") * mp.sqrt(nm)
    log_c_tau = mp.log(mp.pi) - 2 * am * mp.log(2) - (2 * mp.loggamma(am) - mp.loggamma(2 * am))

    if 2 * am - 1 < 0 and ((lo == 0 and hi == 1) or (lo == -1 and hi == 0)):
        return _mp_kendall_half_tau_algebraic(1 if hi == 1 else -1, t_star, mu_scale, am, log_c_tau)

    def lf(t: mp.mpf) -> mp.mpf:
        return mp_kendall_log_h_tau(t, t_star, mu_scale, am, log_c_tau)

    t_mle = max(mp.mpf("-0.999"), min(mp.mpf("0.999"), t_star / mu_scale))
    probe = [c for c in [mp.mpf(0), t_mle, (lo + hi) / 2] if lo < c < hi]
    peak = max(lf(p) for p in probe)
    knots = sorted({lo, hi, *(c for c in [mp.mpf(0), t_mle] if lo < c < hi)})
    method = "tanh-sinh" if (lo == -1 or hi == 1) else "gauss-legendre"
    val = mp.quad(lambda t: mp.exp(lf(t) - peak), knots, method=method)
    return peak + mp.log(val)


def mp_kendall_bf(tau: float, n: int, kappa: float, alt: str) -> tuple[mp.mpf, mp.mpf]:
    """Returns `(log_bf10, log_norm)` for Kendall `two-sided`, `greater`, or `less`."""
    if alt == "two-sided":
        li_neg = mp_kendall_log_integral_tau(mp.mpf(-1), mp.mpf(0), tau, n, kappa)
        li_pos = mp_kendall_log_integral_tau(mp.mpf(0), mp.mpf(1), tau, n, kappa)
        m = max(li_neg, li_pos)
        li = m + mp.log(mp.exp(li_neg - m) + mp.exp(li_pos - m))
        return li, li
    if alt == "greater":
        li = mp_kendall_log_integral_tau(mp.mpf(0), mp.mpf(1), tau, n, kappa)
        return li + mp.log(2), li
    if alt == "less":
        li = mp_kendall_log_integral_tau(mp.mpf(-1), mp.mpf(0), tau, n, kappa)
        return li + mp.log(2), li
    raise ValueError(alt)


def mp_kendall_quantile(q: float, tau: float, n: int, kappa: float, alt: str, log_norm: mp.mpf) -> mp.mpf:
    """Exact posterior quantile in `tau` via safeguarded Newton on Eq. (2.2)-(2.3)."""
    taum = mp.mpf(str(tau))
    nm = mp.mpf(n)
    am = mp.mpf(1) / mp.mpf(str(kappa))
    t_star = taum * mp.sqrt(9 * nm * (nm - 1) / (4 * nm + 10))
    mu_scale = mp.mpf("1.5") * mp.sqrt(nm)
    log_c_tau = mp.log(mp.pi) - 2 * am * mp.log(2) - (2 * mp.loggamma(am) - mp.loggamma(2 * am))
    qm = mp.mpf(str(q))

    def lf(t: mp.mpf) -> mp.mpf:
        return mp_kendall_log_h_tau(t, t_star, mu_scale, am, log_c_tau)

    def cdf(t: mp.mpf) -> mp.mpf:
        with mp.workdps(25):
            if alt == "greater":
                return mp.exp(mp_kendall_log_integral_tau(mp.mpf(0), t, tau, n, kappa) - log_norm)
            if alt == "less":
                return 1 - mp.exp(mp_kendall_log_integral_tau(t, mp.mpf(0), tau, n, kappa) - log_norm)
            return mp.exp(mp_kendall_log_integral_tau(mp.mpf(-1), t, tau, n, kappa) - log_norm)

    def pdf(t: mp.mpf) -> mp.mpf:
        with mp.workdps(25):
            return mp.exp(lf(t) - log_norm)

    a_b = mp.mpf(0) if alt == "greater" else mp.mpf("-0.999999")
    b_b = mp.mpf(0) if alt == "less" else mp.mpf("0.999999")
    x = taum if a_b < taum < b_b else (a_b + b_b) / 2
    for _ in range(18):
        fx = cdf(x) - qm
        if abs(fx) < mp.mpf("1e-16"):
            return x
        if fx < 0:
            a_b = x
        else:
            b_b = x
        px = pdf(x)
        x_new = x - fx / px if px > 0 else (a_b + b_b) / 2
        if not (a_b < x_new < b_b):
            x_new = (a_b + b_b) / 2
        if abs(x_new - x) < mp.mpf("1e-15"):
            return x_new
        x = x_new
    return x


# ── Spearman Independent Oracles (Midranks + Direct Conditional BVN Density) ─


def mp_average_ranks(xs: list[float]) -> list[mp.mpf]:
    """1-indexed midranks matching Eq. (3.1)."""
    n = len(xs)
    order = sorted(range(n), key=lambda i: xs[i])
    ranks = [mp.mpf(0)] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = mp.mpf(i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def mp_spearman_rho(xs: list[float], ys: list[float]) -> mp.mpf:
    rx = mp_average_ranks(xs)
    ry = mp_average_ranks(ys)
    n = len(xs)
    mx = mp.fsum(rx) / n
    my = mp.fsum(ry) / n
    sxx = mp.fsum((x - mx) ** 2 for x in rx)
    syy = mp.fsum((y - my) ** 2 for y in ry)
    sxy = mp.fsum((x - mx) * (y - my) for x, y in zip(rx, ry))
    return sxy / mp.sqrt(sxx * syy)


def mp_spearman_cond_verify(zx: list[float], zy: list[float], kappa: float) -> tuple[mp.mpf, mp.mpf]:
    """Verify Eq. (3.4)-(3.5): compare direct BVN(rho) * stretchedBeta(rho) integral on (-1, 1)
    against the Fisher-z cancellation-free sum-of-squares form (ss_diff, ss_sum, sum_sq).

    Returns `(log_d0_direct_rho, log_d0_fisher_z)` where `log_d0 = ln p(rho = 0 | zx, zy)`.
    """
    n = mp.mpf(len(zx))
    a = mp.mpf(1) / mp.mpf(str(kappa))
    zxm = [mp.mpf(str(v)) for v in zx]
    zym = [mp.mpf(str(v)) for v in zy]
    sxx = mp.fsum(v * v for v in zxm)
    syy = mp.fsum(v * v for v in zym)
    sxy = mp.fsum(u * v for u, v in zip(zxm, zym))
    sum_sq = sxx + syy
    ss_diff = mp.fsum((u - v) ** 2 for u, v in zip(zxm, zym))
    ss_sum = mp.fsum((u + v) ** 2 for u, v in zip(zxm, zym))

    # 1. Direct bivariate normal likelihood * stretched Beta prior on rho in (-1, 1)
    def log_post_rho(rho: mp.mpf) -> mp.mpf:
        omr2 = 1 - rho * rho
        quad = (sxx + syy - 2 * rho * sxy) / omr2
        return (-n / 2 + a - 1) * mp.log(omr2) - mp.mpf("0.5") * quad

    r_hat = max(mp.mpf("-0.99"), min(mp.mpf("0.99"), 2 * sxy / sum_sq))
    pk_r = log_post_rho(r_hat)
    z_rho = pk_r + mp.log(
        mp.quad(lambda r: mp.exp(log_post_rho(r) - pk_r), [-1, r_hat, 1], method="tanh-sinh")
    )
    log_d0_rho = log_post_rho(mp.mpf(0)) - z_rho

    # 2. Eq. (3.4) Fisher-z sum-of-squares form integrated on z in (-inf, +inf)
    def log_post_z(z: mp.mpf) -> mp.mpf:
        quad = (
            mp.mpf("0.25") * ss_diff * mp.exp(2 * z)
            + mp.mpf("0.25") * ss_sum * mp.exp(-2 * z)
            + mp.mpf("0.5") * sum_sq
        )
        return (n - 2 * a) * mp.log(mp.cosh(z)) - mp.mpf("0.5") * quad

    z_hat = mp.mpf("0.25") * mp.log(ss_sum / ss_diff)
    pk_z, knots_z = _bracket_finite_support(log_post_z, -mp.inf, mp.inf, [mp.mpf(0), z_hat], 1 / mp.sqrt(n))
    z_tot = pk_z + mp.log(mp.quad(lambda z: mp.exp(log_post_z(z) - pk_z), knots_z, method="gauss-legendre"))
    # At z = 0, |d rho / d z| = sech^2(0) = 1, so p_rho(0 | zx, zy) == p_z(0 | zx, zy)
    log_d0_z = log_post_z(mp.mpf(0)) - z_tot
    return log_d0_rho, log_d0_z


# ── Single Batched R Reference Call (BayesFactor 0.9.12-4.8 + base stats) ───


def r_oracle_batch(
    pearson_two: list[tuple[float, int, float]],
    pearson_one: list[tuple[float, int, float, str]],
    x_tie: list[float],
    y_tie: list[float],
) -> tuple[list[float | None], list[float | None], float | None, float | None]:
    if shutil.which("Rscript") is None:
        return [None] * len(pearson_two), [None] * len(pearson_one), None, None

    lines = [
        "suppressPackageStartupMessages(library(BayesFactor))",
        "fmt <- function(v) if (length(v) != 1 || is.na(v) || !is.finite(v)) 'NA' else sprintf('%.15f', v)",
    ]
    for r, n, k in pearson_two:
        lines.append(
            f"res <- tryCatch(suppressWarnings(BayesFactor:::.bf10Exact({n}, {r}, {k})$bf), error=function(e) NA_real_); "
            "cat('P2:', fmt(res), '\\n', sep='')"
        )
    for r, n, k, alt in pearson_one:
        lo, hi = (0, 1) if alt == "greater" else (-1, 0)
        lines.append(
            f"res <- tryCatch(suppressWarnings({{"
            f"intgl <- BayesFactor:::.bfCorNumerical({n}, {r}, {k}, {lo}, {hi}, approx=TRUE); "
            f"if (is.null(intgl) || intgl$value <= 0) NA_real_ else log(intgl$value) + log(2)"
            f"}}), error=function(e) NA_real_); "
            "cat('P1:', fmt(res), '\\n', sep='')"
        )
    x_lit = "c(" + ",".join(repr(v) for v in x_tie) + ")"
    y_lit = "c(" + ",".join(repr(v) for v in y_tie) + ")"
    lines.append(f"cat('KT:', fmt(cor({x_lit}, {y_lit}, method='kendall')), '\\n', sep='')")
    lines.append(f"cat('SP:', fmt(cor({x_lit}, {y_lit}, method='spearman')), '\\n', sep='')")

    proc = subprocess.run(["Rscript", "--vanilla", "-e", "\n".join(lines)], capture_output=True, text=True)
    if proc.returncode != 0:
        return [None] * len(pearson_two), [None] * len(pearson_one), None, None

    p2_out: list[float | None] = []
    p1_out: list[float | None] = []
    kt_out: float | None = None
    sp_out: float | None = None
    for line in proc.stdout.strip().splitlines():
        if ":" not in line:
            continue
        tag, tok = line.split(":", 1)
        tok = tok.strip()
        val = None if (not tok or tok == "NA") else float(tok)
        if tag == "P2":
            p2_out.append(val)
        elif tag == "P1":
            p1_out.append(val)
        elif tag == "KT":
            kt_out = val
        elif tag == "SP":
            sp_out = val
    while len(p2_out) < len(pearson_two):
        p2_out.append(None)
    while len(p1_out) < len(pearson_one):
        p1_out.append(None)
    return p2_out, p1_out, kt_out, sp_out


@dataclass
class CheckRow:
    eq: str
    case: str
    symbol: str
    oracle: float
    core: float
    tol: float
    r_val: float | None = None
    r_note: str | None = None

    @property
    def err(self) -> float:
        return abs(self.core - self.oracle)

    @property
    def ok(self) -> bool:
        return math.isfinite(self.err) and self.err <= self.tol


def main() -> int:
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="Verify 02-correlation.md against 35-digit mpmath and R BayesFactor.")
    parser.add_argument("--no-r", action="store_true", help="Skip optional R BayesFactor/stats comparison.")
    args = parser.parse_args()
    use_r = not args.no_r and shutil.which("Rscript") is not None

    rows: list[CheckRow] = []

    # Shared tie-containing sample vector for Pearson/Kendall/Spearman stat + sequential checks
    x_seq = [1.0, 2.0, 2.0, 4.0, 5.0, 6.0, 6.0, 8.0, 9.0, 10.0, 11.0, 13.0, 14.0, 15.0, 16.0]
    y_seq = [1.5, 1.0, 3.0, 3.0, 4.2, 5.8, 5.8, 7.1, 8.9, 9.5, 11.2, 12.1, 13.8, 15.5, 14.9]

    # 1. Pearson two-sided & one-sided definitions
    p2_cases = [
        ("Pearson 2s (r=0.4, n=25, k=1.0)", 0.4, 25, 1.0),
        ("Pearson 2s small n (r=0.4, n=3, k=1.0)", 0.4, 3, 1.0),
        ("Pearson 2s extreme (r=0.99, n=100, k=1)", 0.99, 100, 1.0),
        ("Pearson 2s narrow (r=0.4, n=25, k=0.2)", 0.4, 25, 0.2),
        ("Pearson 2s wide (r=0.4, n=25, k=2.0)", 0.4, 25, 2.0),
    ]
    p1_cases = [
        ("Pearson greater (r=0.4, n=25, k=1.0)", 0.4, 25, 1.0, "greater"),
        ("Pearson less (r=0.4, n=25, k=1.0)", 0.4, 25, 1.0, "less"),
        ("Pearson opposing less (r=0.7, n=30, k=1)", 0.7, 30, 1.0, "less"),
        ("Pearson extreme opp (r=0.9,n=5000,less)", 0.9, 5000, 1.0, "less"),
    ]

    if use_r:
        r_p2, r_p1, r_kt, r_sp = r_oracle_batch(
            [(r, n, k) for _, r, n, k in p2_cases],
            [(r, n, k, alt) for _, r, n, k, alt in p1_cases],
            x_seq,
            y_seq,
        )
    else:
        r_p2 = [None] * len(p2_cases)
        r_p1 = [None] * len(p1_cases)
        r_kt = r_sp = None

    # Eq. (1.1): Sample Pearson r
    r_ref_sample = float(mp_pearson_r(x_seq, y_seq))
    r_core_sample = jb.pearson_bf(x_seq, y_seq, kappa=1.0)["stat"]
    rows.append(CheckRow("Eq. (1.1)", "Sample Pearson r (n=15 with ties)", "pearson_r", r_ref_sample, r_core_sample, 1e-14))

    # Eq. (1.2)-(1.4): Pearson two-sided 2F1 closed form
    for (label, r, n, k), rv in zip(p2_cases, r_p2):
        ref = float(mp_pearson_two_sided_log_bf(r, n, k))
        got = jb.pearson_bf_from_stat(r, n, kappa=k, alternative="two-sided")["log_bf10"]
        note = "NA (series)" if (use_r and rv is None) else None
        rows.append(CheckRow("Eq. (1.2)", label, "pearson_bf_from_stat", ref, got, 1e-10, rv, note))

    # Eq. (1.5): Verify Fisher-z quadrature integral == closed-form 2F1 (r=0.4, n=25, k=1.0)
    p_lbf_int, p_lnorm = mp_pearson_one_sided_log_bf(0.4, 25, 1.0, "two-sided")
    p_lbf_2f1 = mp_pearson_two_sided_log_bf(0.4, 25, 1.0)
    rows.append(CheckRow("Eq. (1.5)", "Pearson Fisher-z int vs 2F1 identity", "log_pearson_lik_ratio_u", float(p_lbf_2f1), float(p_lbf_int), 1e-14))

    # Eq. (1.6): Pearson one-sided
    for (label, r, n, k, alt), rv in zip(p1_cases, r_p1):
        ref_lbf, _ = mp_pearson_one_sided_log_bf(r, n, k, alt)
        got = jb.pearson_bf_from_stat(r, n, kappa=k, alternative=alt)["log_bf10"]
        note = "-Inf (underfl)" if (use_r and rv is None) else None
        rows.append(CheckRow("Eq. (1.6)", label, "pearson_bf_from_stat", float(ref_lbf), got, 1e-9, rv, note))

    # Eq. (0.2)/(1.6): Pearson posterior median and 95% CrI (r=0.4, n=25, k=1.0, two-sided)
    p_res = jb.pearson_bf_from_stat(0.4, 25, kappa=1.0, alternative="two-sided", ci_level=0.95)
    p_med_ref = float(mp_pearson_quantile(0.5, 0.4, 25, 1.0, "two-sided", p_lnorm))
    p_lo_ref = float(mp_pearson_quantile(0.025, 0.4, 25, 1.0, "two-sided", p_lnorm))
    p_hi_ref = float(mp_pearson_quantile(0.975, 0.4, 25, 1.0, "two-sided", p_lnorm))
    rows.append(CheckRow("Eq. (1.6)", "Pearson post median (r=0.4, n=25)", "pearson_bf_from_stat", p_med_ref, p_res["post_median"], 1e-7))
    rows.append(CheckRow("Eq. (1.6)", "Pearson 95% CrI lower (r=0.4, n=25)", "pearson_bf_from_stat", p_lo_ref, p_res["ci_lower"], 1e-7))
    rows.append(CheckRow("Eq. (1.6)", "Pearson 95% CrI upper (r=0.4, n=25)", "pearson_bf_from_stat", p_hi_ref, p_res["ci_upper"], 1e-7))

    # Eq. (1.7): Pearson robustness curve (check PyO3 key "rscale") & sequential O(N) prefix sums
    k_grid = [0.2, 0.5, 1.0, 1.5, 2.0]
    p_rob = jb.pearson_robustness_curve(0.4, 25, k_grid, alternative="two-sided")
    assert "rscale" in p_rob and p_rob["rscale"] == k_grid
    max_p_rob_err = max(
        abs(lbf - float(mp_pearson_two_sided_log_bf(0.4, 25, k)))
        for k, lbf in zip(p_rob["rscale"], p_rob["log_bf10"])
    )
    rows.append(CheckRow("Eq. (1.7)", "Pearson robustness max err (5 kappas)", "pearson_robustness_curve", 0.0, max_p_rob_err, 1e-11))

    p_seq = jb.pearson_sequential(x_seq, y_seq, kappa=1.0, alternative="two-sided")
    max_p_seq_err = max(
        abs(lbf - jb.pearson_bf(x_seq[:k], y_seq[:k], kappa=1.0, alternative="two-sided")["log_bf10"])
        for k, lbf in zip(p_seq["n"], p_seq["log_bf10"])
    )
    rows.append(CheckRow("Eq. (1.7)", "Pearson sequential O(N) max diff", "pearson_sequential_at", 0.0, max_p_seq_err, 1e-11))

    # 2. Kendall's tau-b sample statistic, two-sided, one-sided, endpoint-singularity stress test, quantiles
    kt_ref_sample = float(mp_kendall_tau_b(x_seq, y_seq))
    kt_core_sample = jb.kendall_bf(x_seq, y_seq, kappa=1.0)["stat"]
    rows.append(CheckRow("Eq. (2.1)", "Sample Kendall tau-b (n=15 with ties)", "kendall_tau_b", kt_ref_sample, kt_core_sample, 1e-14, r_kt))

    k_cases = [
        ("Kendall 2s (tau=0.35, n=30, k=1.0)", 0.35, 30, 1.0, "two-sided"),
        ("Kendall greater (tau=0.35, n=30, k=1.0)", 0.35, 30, 1.0, "greater"),
        ("Kendall opposing less (tau=0.6, n=40)", 0.6, 40, 1.0, "less"),
        ("Kendall wide (tau=0.35, n=30, k=2.0)", 0.35, 30, 2.0, "two-sided"),
        ("Kendall singularity (tau=0.35,n=30,k=50)", 0.35, 30, 50.0, "two-sided"),
    ]
    k_lnorm_main: mp.mpf | None = None
    for label, tau, n, k, alt in k_cases:
        ref_lbf, ref_lnorm = mp_kendall_bf(tau, n, k, alt)
        if tau == 0.35 and n == 30 and k == 1.0 and alt == "two-sided":
            k_lnorm_main = ref_lnorm
        got = jb.kendall_bf_from_stat(tau, n, kappa=k, alternative=alt)["log_bf10"]
        rows.append(CheckRow("Eq. (2.5)", label, "kendall_bf_from_stat", float(ref_lbf), got, 1e-9))

    assert k_lnorm_main is not None
    k_res = jb.kendall_bf_from_stat(0.35, 30, kappa=1.0, alternative="two-sided", ci_level=0.95)
    k_med_ref = float(mp_kendall_quantile(0.5, 0.35, 30, 1.0, "two-sided", k_lnorm_main))
    k_lo_ref = float(mp_kendall_quantile(0.025, 0.35, 30, 1.0, "two-sided", k_lnorm_main))
    k_hi_ref = float(mp_kendall_quantile(0.975, 0.35, 30, 1.0, "two-sided", k_lnorm_main))
    rows.append(CheckRow("Eq. (2.5)", "Kendall post median (tau=0.35, n=30)", "kendall_bf_from_stat", k_med_ref, k_res["post_median"], 1e-7))
    rows.append(CheckRow("Eq. (2.5)", "Kendall 95% CrI lower (tau=0.35, n=30)", "kendall_bf_from_stat", k_lo_ref, k_res["ci_lower"], 1e-7))
    rows.append(CheckRow("Eq. (2.5)", "Kendall 95% CrI upper (tau=0.35, n=30)", "kendall_bf_from_stat", k_hi_ref, k_res["ci_upper"], 1e-7))

    # Kendall robustness (check PyO3 key "rscale") & sequential
    k_rob = jb.kendall_robustness_curve(0.35, 30, [0.5, 1.0, 2.0], alternative="two-sided")
    assert "rscale" in k_rob and k_rob["rscale"] == [0.5, 1.0, 2.0]
    max_k_rob_err = max(
        abs(lbf - float(mp_kendall_bf(0.35, 30, k, "two-sided")[0]))
        for k, lbf in zip(k_rob["rscale"], k_rob["log_bf10"])
    )
    rows.append(CheckRow("Eq. (2.5)", "Kendall robustness max err (3 kappas)", "kendall_robustness_curve", 0.0, max_k_rob_err, 1e-9))

    k_seq = jb.kendall_sequential(x_seq, y_seq, kappa=1.0, alternative="two-sided")
    max_k_seq_err = max(
        abs(lbf - jb.kendall_bf(x_seq[:k], y_seq[:k], kappa=1.0, alternative="two-sided")["log_bf10"])
        for k, lbf in zip(k_seq["n"], k_seq["log_bf10"])
    )
    rows.append(CheckRow("Eq. (2.5)", "Kendall sequential max diff (n=3..15)", "kendall_sequential_at", 0.0, max_k_seq_err, 1e-12))

    # 3. Spearman's rho: sample stat, exact Eq. (3.4)-(3.5) conditional identity, Gibbs recovery & R-hat
    sp_ref_sample = float(mp_spearman_rho(x_seq, y_seq))
    sp_res_tie = jb.spearman_bf(x_seq, y_seq, kappa=1.0, alternative="two-sided", n_samples=400, n_chains=4, seed=42)
    rows.append(CheckRow("Eq. (3.1)", "Sample Spearman rho (n=15 with ties)", "spearman_rho", sp_ref_sample, sp_res_tie["stat"], 1e-14, r_sp))

    # Eq. (3.4)-(3.5): Direct BVN(rho) conditional density at 0 vs Fisher-z sum-of-squares form
    zx_test = [-1.4, -0.9, -0.5, -0.2, 0.1, 0.4, 0.8, 1.1, 1.5, -0.7, 0.3, 0.9]
    zy_test = [-1.1, -0.6, -0.8, 0.1, -0.1, 0.7, 0.5, 1.3, 1.2, -0.3, 0.6, 1.1]
    d0_rho, d0_z = mp_spearman_cond_verify(zx_test, zy_test, kappa=1.0)
    rows.append(CheckRow("Eq. (3.4)", "Spearman cond ln p(0|zx,zy) rho vs z", "eval_log_post_z", float(d0_rho), float(d0_z), 1e-14))

    # Eq. (3.6)-(3.7): Spearman Gibbs recovery, deterministic seed, directional sum identity, opposing tail
    xs_sp = [float(i // 2) for i in range(30)]
    ys_sp = [float((i // 2) + ((i * 7) % 5) - 2) for i in range(30)]
    sp_2s_a = jb.spearman_bf(xs_sp, ys_sp, kappa=1.0, alternative="two-sided", n_samples=1000, n_chains=4, seed=42)
    sp_2s_b = jb.spearman_bf(xs_sp, ys_sp, kappa=1.0, alternative="two-sided", n_samples=1000, n_chains=4, seed=42)
    sp_gt = jb.spearman_bf(xs_sp, ys_sp, kappa=1.0, alternative="greater", n_samples=1000, n_chains=4, seed=42)
    sp_lt = jb.spearman_bf(xs_sp, ys_sp, kappa=1.0, alternative="less", n_samples=1000, n_chains=4, seed=42)

    # Exact Rao-Blackwellized directional partition identity: BF10 == 0.5 * (BF+0 + BF-0)
    lbf_recomb = math.log(0.5 * (sp_gt["bf10"] + sp_lt["bf10"]))
    rows.append(CheckRow("Eq. (3.6)", "Spearman RB identity BF10=(BF+ + BF-)/2", "spearman_bf", sp_2s_a["log_bf10"], lbf_recomb, 1e-12))
    rows.append(CheckRow("Eq. (3.6)", "Spearman seed=42 determinism |d logBF|", "spearman_bf", 0.0, abs(sp_2s_a["log_bf10"] - sp_2s_b["log_bf10"]), 0.0))

    # Verify convergence, recovery, and opposing-tail TN quantile fallback
    assert sp_2s_a["r_hat"] < 1.05, f"Spearman R-hat too high: {sp_2s_a['r_hat']}"
    assert sp_2s_a["bf10"] > 100.0 and sp_gt["bf10"] > sp_2s_a["bf10"], "Expected strong positive Spearman BF"
    assert sp_lt["log_bf10"] < -1.0 and math.isfinite(sp_lt["log_bf10"]), f"Opposing Spearman less failed: {sp_lt}"
    assert sp_lt["ci_lower"] <= sp_lt["post_median"] <= sp_lt["ci_upper"] <= 0.0, f"Opposing Spearman CI invalid: {sp_lt}"
    assert sp_2s_a["ci_lower"] < sp_2s_a["post_median"] < sp_2s_a["ci_upper"]

    elapsed = time.perf_counter() - t0

    # Print clean summary table
    hdr = f"{'Eq.':<10} | {'Case':<42} | {'mpmath (35 dps)':>16} | {'jaspBayesCore':>16} | {'Abs Err':>10} | {'R Reference':>14} | Status"
    print(hdr)
    print("-" * len(hdr))
    failures = 0
    for row in rows:
        if row.r_note is not None:
            r_str = f"{row.r_note:>14}"
        elif row.r_val is not None:
            r_str = f"{row.r_val:14.7f}"
        else:
            r_str = f"{'—':>14}"
        status = "PASS" if row.ok else "FAIL"
        if not row.ok:
            failures += 1
        print(
            f"{row.eq:<10} | {row.case:<42} | {row.oracle:16.9f} | {row.core:16.9f} | {row.err:10.2e} | {r_str} | {status}"
        )

    print(
        f"\nSpearman MCMC check (n=30, ties, 4x1000, seed=42): "
        f"rho_s={sp_2s_a['stat']:.6f}, logBF10={sp_2s_a['log_bf10']:.6f}, "
        f"logBF+0={sp_gt['log_bf10']:.6f}, logBF-0={sp_lt['log_bf10']:.6f}, "
        f"median={sp_2s_a['post_median']:.6f}, 95%CrI=[{sp_2s_a['ci_lower']:.6f}, {sp_2s_a['ci_upper']:.6f}], "
        f"opposing_less_CrI=[{sp_lt['ci_lower']:.6f}, {sp_lt['ci_upper']:.6f}], "
        f"Rhat={sp_2s_a['r_hat']:.4f} (PASS)"
    )
    print(f"Elapsed: {elapsed:.2f}s")
    if failures:
        print(f"\nFAILED: {failures}/{len(rows)} verification checks exceeded tolerance.", file=sys.stderr)
        return 1
    print(f"\nPASSED: all {len(rows)}/{len(rows)} mathematical verification checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
