#!/usr/bin/env python3
"""Independent 35-digit `mpmath` (+ optional `BayesFactor` R) verifier for `05-frequencies.md`.

Evaluates every numbered equation in `docs/methods/05-frequencies.md` directly from its
mathematical definition using `mpmath` at 35 decimal digits of precision (20 digits
beyond IEEE-754 `f64`, zero shared code with `jaspBayesCore`), compares against
`jaspbayes_rs`, cross-checks contingency tables against `BayesFactor 0.9.12-4.8` in a
single batched `Rscript` call, and prints exact worked numerical checkpoints.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

import jaspbayes_rs as jb
import mpmath as mp

mp.mp.dps = 35


# ── Reusable 35-Digit Gauss-Legendre Quadrature (pure mpmath) ────────────────


def gauss_legendre_nodes_weights(n: int) -> tuple[list[mp.mpf], list[mp.mpf]]:
    """Compute exact n-point Gauss-Legendre nodes and weights on [-1, 1] at current mp.dps."""
    nodes: list[mp.mpf] = []
    weights: list[mp.mpf] = []
    m = (n + 1) // 2
    for i in range(1, m + 1):
        x = mp.cos(mp.pi * (i - mp.mpf("0.25")) / (n + mp.mpf("0.5")))
        for _ in range(8):
            p0, p1 = mp.mpf(1), x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            dx = p1 / dp
            x -= dx
            if abs(dx) < mp.mpf("1e-34"):
                break
        w = 2 / ((1 - x * x) * dp * dp)
        nodes.append(-x)
        weights.append(w)
        if 2 * i - 1 != n:
            nodes.append(x)
            weights.append(w)
    pairs = sorted(zip(nodes, weights), key=lambda p: p[0])
    return [p[0] for p in pairs], [p[1] for p in pairs]


GL16_X, GL16_W = gauss_legendre_nodes_weights(16)
GL24_X, GL24_W = gauss_legendre_nodes_weights(24)
GL32_X, GL32_W = gauss_legendre_nodes_weights(32)


def gl_quad(f, a: mp.mpf, b: mp.mpf, xs: list[mp.mpf], ws: list[mp.mpf]) -> mp.mpf:
    mid = (a + b) / 2
    half = (b - a) / 2
    return half * mp.fsum(w * f(mid + half * x) for x, w in zip(xs, ws))


def gl_quad_panels(f, knots: list[mp.mpf], xs: list[mp.mpf], ws: list[mp.mpf]) -> mp.mpf:
    return mp.fsum(gl_quad(f, knots[i], knots[i + 1], xs, ws) for i in range(len(knots) - 1) if knots[i + 1] > knots[i])


# ── Independent 35-Digit Mathematical Oracles (zero shared code with Rust) ───


def mp_lbeta(a: mp.mpf, b: mp.mpf) -> mp.mpf:
    return mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)


def mp_ldirich(alphas: list[mp.mpf]) -> mp.mpf:
    return mp.fsum(mp.loggamma(a) for a in alphas) - mp.loggamma(mp.fsum(alphas))


def mp_pcomb(xs: list[mp.mpf]) -> mp.mpf:
    return mp.loggamma(mp.fsum(xs) + 1) - mp.fsum(mp.loggamma(x + 1) for x in xs)


def mp_log_pbeta(x: mp.mpf, a: mp.mpf, b: mp.mpf) -> mp.mpf:
    """Exact log I_x(a, b) at 35 dps directly from the positive Beta integral (zero cancellation).

    For a+b <= 200 uses mpmath.betainc; for large a+b uses the exact monotone substitution
    t = x * exp(-s) (tail) or mode-aligned Gauss-Legendre on [lo, x] (bulk), with reflection
    I_x(a, b) = 1 - I_{1-x}(b, a) for x > a/(a+b).
    """
    if x <= 0:
        return -mp.inf
    if x >= 1:
        return mp.mpf(0)
    if a + b <= 200:
        with mp.workdps(55):
            val = mp.betainc(a, b, 0, x, regularized=True)
            if val > 0:
                return mp.log(val)
    mean = a / (a + b)
    if x > mean:
        lq = mp_log_pbeta(1 - x, b, a)
        return mp.log1p(-mp.exp(lq))

    lb = mp_lbeta(a, b)
    am1 = a - 1
    bm1 = b - 1
    sd = mp.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))

    def log_f(t: mp.mpf) -> mp.mpf:
        return am1 * mp.log(t) + bm1 * mp.log(1 - t) - lb

    slope_at_x = am1 / x - bm1 / (1 - x)
    if slope_at_x > 1 / (2 * sd):
        pref = a * mp.log(x) + bm1 * mp.log(1 - x) - lb
        rate = a - bm1 * x / (1 - x)
        s_max = mp.mpf(95) / rate
        while -a * s_max + bm1 * mp.log((1 - x * mp.exp(-s_max)) / (1 - x)) > -95:
            s_max *= 1.5
        s_mid = min(mp.mpf(8) / rate, s_max / 2)
        val = gl_quad_panels(
            lambda s: mp.exp(-a * s + bm1 * mp.log((1 - x * mp.exp(-s)) / (1 - x))),
            [mp.mpf(0), s_mid, s_max],
            GL24_X,
            GL24_W,
        )
        return pref + mp.log(val)

    peak = log_f(x)
    lo = max(mp.mpf(0), x - 14 * sd)
    while lo > 0 and log_f(lo) - peak > -95:
        lo = max(mp.mpf(0), lo - 10 * sd)
    knots = [lo, x - 4 * sd, x] if lo < x - 4 * sd else [lo, x]
    val = gl_quad_panels(lambda t: mp.exp(log_f(t) - peak), knots, GL32_X, GL32_W)
    return peak + mp.log(val)


def mp_binomial_oracle(
    k: int,
    n: int,
    theta0: float,
    prior_a: float,
    prior_b: float,
    alt: str,
    ci_level: float = 0.95,
    compute_quantiles: bool = True,
) -> dict[str, mp.mpf]:
    """Exact 35-digit Binomial BF10, truncated posterior mean, median, and equal-tailed CrI."""
    km, nm = mp.mpf(k), mp.mpf(n)
    t0 = mp.mpf(str(theta0))
    pa, pb = mp.mpf(str(prior_a)), mp.mpf(str(prior_b))
    post_a = pa + km
    post_b = pb + (nm - km)
    log_lik0 = km * mp.log(t0) + (nm - km) * mp.log(1 - t0)
    log_m2 = mp_lbeta(post_a, post_b) - mp_lbeta(pa, pb)
    unc_mean = post_a / (post_a + post_b)
    tail = (1 - mp.mpf(str(ci_level))) / 2

    def inv_log_beta_newton(log_target: mp.mpf, a: mp.mpf, b: mp.mpf, x_hi: mp.mpf) -> mp.mpf:
        lb = mp_lbeta(a, b)
        lo_x, hi_x = mp.mpf("1e-30"), x_hi
        lp_hi = mp_log_pbeta(x_hi, a, b)
        slope_hi = (a - 1) / x_hi - (b - 1) / (1 - x_hi)
        if slope_hi > 10 and lp_hi - log_target < 30:
            x = max(lo_x, x_hi - (lp_hi - log_target) / slope_hi)
        else:
            x = min(x_hi * mp.mpf("0.9"), a / (a + b))
        for _ in range(30):
            lp = mp_log_pbeta(x, a, b)
            diff = lp - log_target
            if abs(diff) < mp.mpf("1e-24"):
                return x
            if diff < 0:
                lo_x = x
            else:
                hi_x = x
            log_pdf = (a - 1) * mp.log(x) + (b - 1) * mp.log(1 - x) - lb
            deriv = mp.exp(log_pdf - lp)
            x_new = x - diff / deriv if deriv > 0 else (lo_x + hi_x) / 2
            if not (lo_x < x_new < hi_x):
                x_new = (lo_x + hi_x) / 2
            if abs(x_new - x) < mp.mpf("1e-24") * (1 + x):
                return x_new
            x = x_new
        return x

    out: dict[str, mp.mpf] = {}
    if alt == "two-sided":
        out["log_bf10"] = log_m2 - log_lik0
        out["mean"] = unc_mean
        if compute_quantiles:
            out["median"] = inv_log_beta_newton(mp.log(mp.mpf("0.5")), post_a, post_b, mp.mpf("0.999999999"))
            out["ci_lower"] = inv_log_beta_newton(mp.log(tail), post_a, post_b, mp.mpf("0.999999999"))
            out["ci_upper"] = inv_log_beta_newton(mp.log(1 - tail), post_a, post_b, mp.mpf("0.999999999"))
    elif alt == "less":
        log_p_post = mp_log_pbeta(t0, post_a, post_b)
        log_p_pri = mp_log_pbeta(t0, pa, pb)
        out["log_bf10"] = log_m2 + log_p_post - log_p_pri - log_lik0
        log_num = mp_log_pbeta(t0, post_a + 1, post_b)
        out["mean"] = unc_mean * mp.exp(log_num - log_p_post)
        if compute_quantiles:
            out["median"] = inv_log_beta_newton(mp.log(mp.mpf("0.5")) + log_p_post, post_a, post_b, t0)
            out["ci_lower"] = inv_log_beta_newton(mp.log(tail) + log_p_post, post_a, post_b, t0)
            out["ci_upper"] = inv_log_beta_newton(mp.log(1 - tail) + log_p_post, post_a, post_b, t0)
    else:  # greater
        log_p_post = mp_log_pbeta(1 - t0, post_b, post_a)
        log_p_pri = mp_log_pbeta(1 - t0, pb, pa)
        out["log_bf10"] = log_m2 + log_p_post - log_p_pri - log_lik0
        log_num = mp_log_pbeta(1 - t0, post_b, post_a + 1)
        out["mean"] = unc_mean * mp.exp(log_num - log_p_post)
        if compute_quantiles:
            out["median"] = 1 - inv_log_beta_newton(mp.log(mp.mpf("0.5")) + log_p_post, post_b, post_a, 1 - t0)
            out["ci_lower"] = 1 - inv_log_beta_newton(mp.log(1 - tail) + log_p_post, post_b, post_a, 1 - t0)
            out["ci_upper"] = 1 - inv_log_beta_newton(mp.log(tail) + log_p_post, post_b, post_a, 1 - t0)
    return out


def mp_multinomial_oracle(counts: list[int], alphas: list[float], thetas: list[float]) -> tuple[mp.mpf, list[mp.mpf]]:
    cs = [mp.mpf(c) for c in counts]
    as_ = [mp.mpf(str(a)) for a in alphas]
    ts = [mp.mpf(str(t)) for t in thetas]
    t_sum = mp.fsum(ts)
    ps = [t / t_sum for t in ts]
    xa = [a + c for a, c in zip(as_, cs)]
    log_lik0 = mp.fsum(c * mp.log(p) for c, p in zip(cs, ps) if c > 0)
    log_bf10 = (mp_ldirich(xa) - mp_ldirich(as_)) - log_lik0
    s_xa = mp.fsum(xa)
    means = [v / s_xa for v in xa]
    return log_bf10, means


def mp_contingency_gunel_dickey(counts: list[int], rows: int, cols: int, sampling: str, a_val: float) -> mp.mpf:
    """Exact 35-digit Gunel & Dickey (1974) log BF10 for all 4 sampling plans."""
    a = mp.mpf(str(a_val))
    if sampling == "indepMultiCols":
        r_eff, c_eff = cols, rows
        ym = [mp.mpf(counts[r * cols + c]) for c in range(cols) for r in range(rows)]
    else:
        r_eff, c_eff = rows, cols
        ym = [mp.mpf(v) for v in counts]

    n = mp.fsum(ym)
    yr = [mp.fsum(ym[r * c_eff + c] for c in range(c_eff)) for r in range(r_eff)]
    yc = [mp.fsum(ym[r * c_eff + c] for r in range(r_eff)) for c in range(c_eff)]

    ar = [a * c_eff] * r_eff
    ac = [a * r_eff] * c_eff
    a_flat = [a] * (r_eff * c_eff)
    ya_flat = [v + a for v in ym]
    ar_adj = [v - (c_eff - 1) for v in ar]
    ac_adj = [v - (r_eff - 1) for v in ac]
    yr_adj = [y + aa for y, aa in zip(yr, ar_adj)]
    yc_adj = [y + aa for y, aa in zip(yc, ac_adj)]

    if sampling == "poisson":
        df = mp.mpf((r_eff - 1) * (c_eff - 1))
        sum_a = a * r_eff * c_eff
        b = sum_a / n
        ld1 = mp.fsum(mp.loggamma(a) - mp.loggamma(a + yi) for yi in ym)
        return (
            mp.loggamma(sum_a - df)
            - df * mp.log(1 + 1 / b)
            - mp.loggamma(n + sum_a - df)
            - mp_ldirich(yr_adj)
            + mp_ldirich(ar_adj)
            - mp_ldirich(yc_adj)
            + mp_ldirich(ac_adj)
            - ld1
        )
    if sampling == "jointMulti":
        return (
            mp_ldirich(ya_flat)
            + mp_ldirich(ar_adj)
            + mp_ldirich(ac_adj)
            - mp_ldirich(a_flat)
            - mp_ldirich(yr_adj)
            - mp_ldirich(yc_adj)
        )
    if sampling in ("indepMultiRows", "indepMultiCols"):
        yr_ar = [y + aa for y, aa in zip(yr, ar)]
        return (
            mp_ldirich(ac_adj)
            + mp_ldirich(ar)
            + mp_ldirich(ya_flat)
            - mp_ldirich(yc_adj)
            - mp_ldirich(yr_ar)
            - mp_ldirich(a_flat)
        )
    if sampling == "hypergeom":
        assert rows == 2 and cols == 2
        m0, m1 = int(yc[0]), int(yc[1])
        m2, m3 = int(yr[0]), int(yr[1])
        upper = min(m0, m2)
        min_m = min(m0, m1, m2, m3)
        lower = upper - min_m if min_m < upper else 0
        terms = []
        for i in range(lower, upper + 1):
            y1 = [mp.mpf(i), mp.mpf(m0 - i), mp.mpf(m2 - i), mp.mpf(m3 + i - m0)]
            y1a = [v + a for v in y1]
            terms.append(mp_pcomb(y1) + mp_ldirich(y1a) - mp_ldirich(a_flat))
        mx = max(terms)
        sum_mar = mx + mp.log(mp.fsum(mp.exp(t - mx) for t in terms))
        return mp_ldirich(ya_flat) + mp_pcomb(yc) + mp_pcomb(yr) - mp_ldirich(a_flat) - sum_mar
    raise ValueError(sampling)


def mp_log_prob_beta_gt(a1: mp.mpf, b1: mp.mpf, a2: mp.mpf, b2: mp.mpf, alt: str) -> mp.mpf:
    """Exact log P(U1 > U2) ('greater') or log P(U1 < U2) ('less') for U1~Beta(a1,b1), U2~Beta(a2,b2).

    Evaluated via mode-split composite Gauss-Legendre in logit z = ln(u/(1-u)) at 35 dps.
    """
    lb1 = mp_lbeta(a1, b1)

    def log_f(z: mp.mpf) -> mp.mpf:
        u = 1 / (1 + mp.exp(-z))
        omu = 1 / (1 + mp.exp(z))
        lfz = a1 * mp.log(u) + b1 * mp.log(omu) - lb1
        lcdf = mp_log_pbeta(u, a2, b2) if alt == "greater" else mp_log_pbeta(omu, b2, a2)
        return lfz + lcdf

    z1, z2 = mp.log(a1 / b1), mp.log(a2 / b2)
    sc = mp.sqrt(min(1 / a1 + 1 / b1, 1 / a2 + 1 / b2))
    lo_b = min(z1, z2) - 4 * sc
    hi_b = max(z1, z2) + 4 * sc
    inv_phi = (mp.sqrt(5) - 1) / 2
    c = hi_b - inv_phi * (hi_b - lo_b)
    d = lo_b + inv_phi * (hi_b - lo_b)
    fc, fd = log_f(c), log_f(d)
    for _ in range(55):
        if fc >= fd:
            hi_b, d, fd = d, c, fc
            c = hi_b - inv_phi * (hi_b - lo_b)
            fc = log_f(c)
        else:
            lo_b, c, fc = c, d, fd
            d = lo_b + inv_phi * (hi_b - lo_b)
            fd = log_f(d)
    zm = (lo_b + hi_b) / 2
    peak = log_f(zm)

    # Estimate true local curvature width around zm (crucial for sharp opposite-sign peaks!)
    eps = min(sc * mp.mpf("0.05"), mp.mpf("1e-3"))
    d2 = (log_f(zm + eps) - 2 * peak + log_f(zm - eps)) / (eps * eps)
    s_loc = 1 / mp.sqrt(-d2) if d2 < 0 else sc

    span_l = 8 * s_loc
    while log_f(zm - span_l) > peak - 90:
        span_l *= 1.8
    span_r = 8 * s_loc
    while log_f(zm + span_r) > peak - 90:
        span_r *= 1.8

    # Mode-aligned geometric breakpoints resolve both narrow peaks and exponential wings to 30+ digits
    knots = [zm - span_l, zm, zm + span_r]
    for mult in (mp.mpf(3), mp.mpf(10), mp.mpf(30)):
        if mult * s_loc < span_l:
            knots.append(zm - mult * s_loc)
        if mult * s_loc < span_r:
            knots.append(zm + mult * s_loc)
    knots = sorted(set(knots))
    val = gl_quad_panels(lambda z: mp.exp(log_f(z) - peak), knots, GL24_X, GL24_W)
    return peak + mp.log(val)


def mp_loglinear_2x2_exact(counts: list[int], a_sbh: float = -1.0, b_sbh: float = 0.0) -> dict[str, mp.mpf]:
    """Exact marginal likelihood ratio P(M1 | y) for a symmetric 2x2 table [y00, y01, y10, y11]
    under both UIP (sigma = 1) and SBH (prior_shape = a_sbh, prior_scale = b_sbh),
    plus exact UIP saturated MAP mode and conditional posterior mean of beta_AB.

    Uses polar coordinates for M0 SBH and spherical coordinates for M1 SBH so the Jacobian
    r^(d-1) cancels the integrable r^(-(d+a)) singularity at the origin when b_sbh == 0.
    """
    y00, y01, y10, y11 = [mp.mpf(v) for v in counts]
    assert y00 == y11 and y01 == y10
    n_tot = y00 + y01 + y10 + y11
    d_ab = (y00 + y11) - (y01 + y10)
    am = mp.mpf(str(a_sbh))
    bm = mp.mpf(str(b_sbh))
    inv_sqrt_2pi = 1 / mp.sqrt(2 * mp.pi)

    # M0 (independence): exact intercept integral Gamma(N) * 4^-N * I_0
    L0 = mp.mpf("1.5")
    m0_1d = 2 * gl_quad(
        lambda x: (mp.cosh(x) ** (-n_tot)) * inv_sqrt_2pi * mp.exp(-mp.mpf("0.5") * x * x),
        mp.mpf(0),
        L0,
        GL24_X,
        GL24_W,
    )
    m0_uip = (mp.mpf(4) ** (-n_tot)) * m0_1d * m0_1d

    # Exact SBH M0 in polar coordinates (ba, bb) = r*(cos t, sin t) on r in [0, L0], t in [0, pi/2] (4x)
    p0_exp = (2 + am) / 2
    pref_sbh_0 = (2 * mp.pi) ** (-1) * mp.gamma(p0_exp) * (mp.mpf(2) ** p0_exp)
    th_pts = [mp.pi / 4 * (1 + x) for x in GL16_X]
    th_wts = [mp.pi / 4 * w for w in GL16_W]
    cos_t = [mp.cos(t) for t in th_pts]
    sin_t = [mp.sin(t) for t in th_pts]
    r_pts_0 = [L0 / 2 * (1 + x) for x in GL24_X]
    r_wts_0 = [L0 / 2 * w for w in GL24_W]
    s0_sum = mp.mpf(0)
    with mp.workdps(24):
        for r, wr in zip(r_pts_0, r_wts_0):
            rad_wt = wr * r * ((bm + r * r) ** (-p0_exp))
            ang = mp.fsum(wt * ((mp.cosh(r * ct) * mp.cosh(r * st)) ** (-n_tot)) for wt, ct, st in zip(th_wts, cos_t, sin_t))
            s0_sum += rad_wt * ang
    m0_sbh = (mp.mpf(4) ** (-n_tot)) * pref_sbh_0 * 4 * s0_sum

    # M1 (saturated) UIP in (u, v, g) where u = ba+bb, v = ba-bb (even in u, v; Jacobian 1/2 -> factor 2)
    Lu = mp.mpf("1.5")
    u_pts = [Lu / 2 * (1 + x) for x in GL16_X]
    u_wts = [Lu / 2 * w for w in GL16_W]
    cu = [mp.cosh(u) for u in u_pts]
    eu_arr = [mp.exp(-mp.mpf("0.5") * u * u) for u in u_pts]

    g_lo, g_hi = mp.mpf("-0.6"), mp.mpf("1.0")
    g_mid, g_half = (g_lo + g_hi) / 2, (g_hi - g_lo) / 2
    g_pts = [g_mid + g_half * x for x in GL24_X]
    g_wts = [g_half * w for w in GL24_W]

    pref_uip_1 = (2 * mp.pi) ** (-mp.mpf("1.5"))
    acc_uip = mp.mpf(0)
    acc_uip_g = mp.mpf(0)
    with mp.workdps(22):
        for g, wg in zip(g_pts, g_wts):
            eg, emg = mp.exp(g), mp.exp(-g)
            fac_g = wg * mp.exp(d_ab * g - mp.mpf("0.5") * g * g)
            sub = mp.mpf(0)
            for wu, cu_i, eu in zip(u_wts, cu, eu_arr):
                t_u = 2 * eg * cu_i
                row = mp.fsum(wv * ev * ((t_u + 2 * emg * cv_j) ** (-n_tot)) for wv, cv_j, ev in zip(u_wts, cu, eu_arr))
                sub += wu * eu * row
            term = fac_g * sub
            acc_uip += term
            acc_uip_g += g * term
    m1_uip = pref_uip_1 * 2 * acc_uip

    # M1 (saturated) SBH in spherical coordinates (ba, bb, g) = r*(sqrt(1-z^2) cos p, sqrt(1-z^2) sin p, z)
    # Invariant under (ba, bb) -> (-ba, -bb) so p in [0, pi] gives factor 2; r^2 * (r^2)^(-(3+a)/2) = r^(-1-a) (smooth!)
    L1 = mp.mpf("1.5")
    p1_exp = (3 + am) / 2
    pref_sbh_1 = (2 * mp.pi) ** (-mp.mpf("1.5")) * mp.gamma(p1_exp) * (mp.mpf(2) ** p1_exp)
    r_pts_1 = [L1 / 2 * (1 + x) for x in GL24_X]
    r_wts_1 = [L1 / 2 * w for w in GL24_W]
    z_pts = GL24_X
    z_wts = GL24_W
    p_pts = [mp.pi / 2 * (1 + x) for x in GL16_X]
    p_wts = [mp.pi / 2 * w for w in GL16_W]
    cp = [mp.cos(p) for p in p_pts]
    sp = [mp.sin(p) for p in p_pts]

    acc_sbh = mp.mpf(0)
    with mp.workdps(22):
        for r, wr in zip(r_pts_1, r_wts_1):
            rad_wt = wr * (r * r) * ((bm + r * r) ** (-p1_exp))
            shell = mp.mpf(0)
            for z, wz in zip(z_pts, z_wts):
                g = r * z
                rho = r * mp.sqrt(1 - z * z)
                eg, emg = mp.exp(g), mp.exp(-g)
                lg = mp.exp(d_ab * g)
                ang = mp.fsum(
                    wp * ((2 * eg * mp.cosh(rho * (cpi + spi)) + 2 * emg * mp.cosh(rho * (cpi - spi))) ** (-n_tot))
                    for wp, cpi, spi in zip(p_wts, cp, sp)
                )
                shell += wz * lg * ang
            acc_sbh += rad_wt * shell
    m1_sbh = pref_sbh_1 * 2 * acc_sbh

    p_m1_uip = m1_uip / (m0_uip + m1_uip)
    p_m1_sbh = m1_sbh / (m0_sbh + m1_sbh)
    mean_ab_uip_m1 = acc_uip_g / acc_uip
    g_map = mp.findroot(lambda g: n_tot * mp.tanh(g) + g - d_ab, mp.mpf("0.15"))
    return {
        "p_m1_uip": p_m1_uip,
        "p_m1_sbh": p_m1_sbh,
        "mean_ab_uip_m1": mean_ab_uip_m1,
        "map_ab_uip": g_map,
    }


def mp_abtest_oracle(
    y1: int,
    n1: int,
    y2: int,
    n2: int,
    mu_psi: float = 0.0,
    sigma_psi: float = 1.0,
    mu_beta: float = 0.0,
    sigma_beta: float = 1.0,
    ci_level: float = 0.95,
    compute_moments: bool = True,
) -> dict[str, mp.mpf]:
    """Independent 35-digit nested mode-split Gauss-Legendre oracle for the Bayesian A/B test."""
    fy1, fn1, fy2, fn2 = mp.mpf(y1), mp.mpf(n1), mp.mpf(y2), mp.mpf(n2)
    m_p, s_p = mp.mpf(str(mu_psi)), mp.mpf(str(sigma_psi))
    m_b, s_b = mp.mpf(str(mu_beta)), mp.mpf(str(sigma_beta))
    inv_vb = 1 / (s_b * s_b)
    log_norm_b = -mp.log(s_b) - mp.mpf("0.5") * mp.log(2 * mp.pi)
    log_norm_p = -mp.log(s_p) - mp.mpf("0.5") * mp.log(2 * mp.pi)

    def log1pexp(x: mp.mpf) -> mp.mpf:
        if x > 50:
            return x + mp.log1p(mp.exp(-x))
        if x < -50:
            return mp.exp(x)
        return mp.log1p(mp.exp(x))

    def log_inner(psi: mp.mpf) -> mp.mpf:
        if n1 == 0 and n2 == 0:
            return mp.mpf(0)
        b = m_b
        for _ in range(25):
            p1 = 1 / (1 + mp.exp(-(b - psi / 2)))
            p2 = 1 / (1 + mp.exp(-(b + psi / 2)))
            grad = (fy1 - fn1 * p1) + (fy2 - fn2 * p2) - (b - m_b) * inv_vb
            nh = fn1 * p1 * (1 - p1) + fn2 * p2 * (1 - p2) + inv_vb
            step = grad / nh
            b += step
            if abs(step) < mp.mpf("1e-26") * (1 + abs(b)):
                break
        p1 = 1 / (1 + mp.exp(-(b - psi / 2)))
        p2 = 1 / (1 + mp.exp(-(b + psi / 2)))
        nh = fn1 * p1 * (1 - p1) + fn2 * p2 * (1 - p2) + inv_vb
        sc = 1 / mp.sqrt(nh)

        def g(bv: mp.mpf) -> mp.mpf:
            e1 = bv - psi / 2
            e2 = bv + psi / 2
            return (
                fy1 * e1
                - fn1 * log1pexp(e1)
                + fy2 * e2
                - fn2 * log1pexp(e2)
                + log_norm_b
                - mp.mpf("0.5") * ((bv - m_b) / s_b) ** 2
            )

        peak = g(b)
        span_l = 12 * sc
        while g(b - span_l) - peak > -90:
            span_l *= 1.5
        span_r = 12 * sc
        while g(b + span_r) - peak > -90:
            span_r *= 1.5
        # Split strictly at the mode b: 2 x 32-node GL gives >30 digits
        val = gl_quad_panels(lambda bv: mp.exp(g(bv) - peak), [b - span_l, b, b + span_r], GL32_X, GL32_W)
        return peak + mp.log(val)

    def h_psi(psi: mp.mpf) -> mp.mpf:
        return log_norm_p - mp.mpf("0.5") * ((psi - m_p) / s_p) ** 2 + log_inner(psi)

    if n1 == 0 and n2 == 0:
        tail = (1 - mp.mpf(str(ci_level))) / 2
        z_ci = mp.sqrt(2) * mp.erfinv(1 - 2 * tail)
        return {
            "log_bf10": mp.mpf(0),
            "log_bf_plus_0": mp.mpf(0),
            "log_bf_minus_0": mp.mpf(0),
            "psi_mean": m_p,
            "psi_sd": s_p,
            "psi_median": m_p,
            "psi_ci_lower": m_p - z_ci * s_p,
            "psi_ci_upper": m_p + z_ci * s_p,
        }

    log_m0 = log_inner(mp.mpf(0))

    p1h = (fy1 + mp.mpf("0.5")) / (fn1 + 1)
    p2h = (fy2 + mp.mpf("0.5")) / (fn2 + 1)
    psi_emp = mp.log(p2h / (1 - p2h)) - mp.log(p1h / (1 - p1h))
    var_emp = (
        1 / (fy1 + mp.mpf("0.5"))
        + 1 / (fn1 - fy1 + mp.mpf("0.5"))
        + 1 / (fy2 + mp.mpf("0.5"))
        + 1 / (fn2 - fy2 + mp.mpf("0.5"))
    )
    vp = s_p * s_p
    post_v = 1 / (1 / vp + 1 / var_emp)
    psi_0 = (m_p / vp + psi_emp / var_emp) * post_v
    sc_p = mp.sqrt(post_v)

    lo_b, hi_b = psi_0 - 5 * sc_p, psi_0 + 5 * sc_p
    inv_phi = (mp.sqrt(5) - 1) / 2
    c = hi_b - inv_phi * (hi_b - lo_b)
    d = lo_b + inv_phi * (hi_b - lo_b)
    fc, fd = h_psi(c), h_psi(d)
    for _ in range(38):
        if fc >= fd:
            hi_b, d, fd = d, c, fc
            c = hi_b - inv_phi * (hi_b - lo_b)
            fc = h_psi(c)
        else:
            lo_b, c, fc = c, d, fd
            d = lo_b + inv_phi * (hi_b - lo_b)
            fd = h_psi(d)
    psi_mode = (lo_b + hi_b) / 2
    h_peak = h_psi(psi_mode)

    def integrate_half(sign: int) -> mp.mpf:
        """Exact log integral of exp(h_psi(psi)) on [0, +inf) (sign=+1) or (-inf, 0] (sign=-1)."""
        if sign * psi_mode > 12 * sc_p:
            span_l = 12 * sc_p
            while span_l < abs(psi_mode) and h_psi(psi_mode - sign * span_l) - h_peak > -90:
                span_l *= 1.5
            a_end = max(mp.mpf(0), abs(psi_mode) - span_l)
            span_r = 12 * sc_p
            while h_psi(psi_mode + sign * span_r) - h_peak > -90:
                span_r *= 1.5
            b_end = abs(psi_mode) + span_r
            val = gl_quad_panels(lambda x: mp.exp(h_psi(sign * x) - h_peak), [a_end, abs(psi_mode), b_end], GL32_X, GL32_W)
            return h_peak + mp.log(val)
        if sign * psi_mode < -12 * sc_p:
            h0 = h_psi(mp.mpf(0))
            eps = min(sc_p * mp.mpf("1e-3"), mp.mpf("1e-4"))
            slope = (h0 - h_psi(sign * eps)) / eps
            scale_t = 1 / max(slope, mp.mpf("1e-3"))
            b_end = 15 * scale_t
            while h_psi(sign * b_end) - h0 > -90:
                b_end *= 1.6
            split = min(4 * scale_t, b_end / 2)
            val = gl_quad_panels(lambda x: mp.exp(h_psi(sign * x) - h0), [mp.mpf(0), split, b_end], GL32_X, GL32_W)
            return h0 + mp.log(val)
        b_end = max(abs(psi_mode), sc_p) + 12 * sc_p
        while h_psi(sign * b_end) - h_peak > -90:
            b_end *= 1.5
        knots = sorted({mp.mpf(0), abs(psi_mode), b_end}) if sign * psi_mode > 0 else [mp.mpf(0), 4 * sc_p, b_end]
        val = gl_quad_panels(lambda x: mp.exp(h_psi(sign * x) - h_peak), knots, GL32_X, GL32_W)
        return h_peak + mp.log(val)

    log_m1_pos = integrate_half(+1)
    log_m1_neg = integrate_half(-1)
    mx = max(log_m1_pos, log_m1_neg)
    log_m1 = mx + mp.log(mp.exp(log_m1_pos - mx) + mp.exp(log_m1_neg - mx))
    log_bf10 = log_m1 - log_m0
    log_prior_neg = mp.log(mp.ncdf((0 - m_p) / s_p))
    log_prior_pos = mp.log(mp.ncdf((m_p - 0) / s_p))
    log_bf_plus_0 = log_bf10 + (log_m1_pos - log_m1) - log_prior_pos
    log_bf_minus_0 = log_bf10 + (log_m1_neg - log_m1) - log_prior_neg

    out = {
        "log_bf10": log_bf10,
        "log_bf_plus_0": log_bf_plus_0,
        "log_bf_minus_0": log_bf_minus_0,
    }
    if not compute_moments:
        return out

    # 8-panel x 16-node Gauss-Legendre table on [lo_g, hi_g] (128 evals total -> 28+ digits!)
    span_l = 11 * sc_p
    while h_psi(psi_mode - span_l) - h_peak > -90:
        span_l *= 1.5
    span_r = 11 * sc_p
    while h_psi(psi_mode + span_r) - h_peak > -90:
        span_r *= 1.5
    lo_g, hi_g = psi_mode - span_l, psi_mode + span_r
    n_pan = 8
    dp = (hi_g - lo_g) / n_pan
    edges = [lo_g + i * dp for i in range(n_pan + 1)]
    cum_p = [mp.mpf(0)]
    m1_acc = mp.mpf(0)
    m2_acc = mp.mpf(0)
    for i in range(n_pan):
        a_p, b_p = edges[i], edges[i + 1]
        mid, half = (a_p + b_p) / 2, (b_p - a_p) / 2
        z_p = mp.mpf(0)
        for xk, wk in zip(GL16_X, GL16_W):
            t = mid + half * xk
            w = half * wk * mp.exp(h_psi(t) - h_peak)
            z_p += w
            m1_acc += w * t
            m2_acc += w * (t - psi_mode) ** 2
        cum_p.append(cum_p[-1] + z_p)
    z_tot = cum_p[-1]
    psi_mean = m1_acc / z_tot
    psi_var = m2_acc / z_tot - (psi_mean - psi_mode) ** 2
    psi_sd = mp.sqrt(psi_var)

    def solve_q(target_q: mp.mpf) -> mp.mpf:
        tgt = target_q * z_tot
        pi = 0
        for i in range(n_pan):
            if cum_p[i] <= tgt <= cum_p[i + 1]:
                pi = i
                break
        a_q, b_q = edges[pi], edges[pi + 1]
        base_c = cum_p[pi]
        x = a_q + (b_q - a_q) * (tgt - base_c) / (cum_p[pi + 1] - base_c)
        for _ in range(10):
            c_sub = gl_quad(lambda t: mp.exp(h_psi(t) - h_peak), a_q, x, GL16_X, GL16_W)
            fx = (base_c + c_sub) - tgt
            if abs(fx) < mp.mpf("1e-22") * z_tot:
                return x
            if fx < 0:
                a_q, base_c = x, base_c + c_sub
            else:
                b_q = x
            px = mp.exp(h_psi(x) - h_peak)
            x_new = x - fx / px if px > 0 else (a_q + b_q) / 2
            if not (a_q < x_new < b_q):
                x_new = (a_q + b_q) / 2
            if abs(x_new - x) < mp.mpf("1e-20"):
                return x_new
            x = x_new
        return x

    alpha_t = (1 - mp.mpf(str(ci_level))) / 2
    out["psi_mean"] = psi_mean
    out["psi_sd"] = psi_sd
    out["psi_median"] = solve_q(mp.mpf("0.5"))
    out["psi_ci_lower"] = solve_q(alpha_t)
    out["psi_ci_upper"] = solve_q(1 - alpha_t)
    return out


# ── Single Batched R BayesFactor 0.9.12-4.8 Oracle Call ──────────────────────


def r_contingency_batch(cases: list[tuple[list[int], int, int, str, float]]) -> list[float | None]:
    """Cross-check all contingency table cases in ONE batched `Rscript` call."""
    if shutil.which("Rscript") is None:
        return [None] * len(cases)
    lines = ["suppressPackageStartupMessages(library(BayesFactor))"]
    for counts, rows, cols, sampling, a in cases:
        vec_str = ",".join(str(c) for c in counts)
        if sampling == "indepMultiRows":
            st, fm = "indepMulti", ', fixedMargin="rows"'
        elif sampling == "indepMultiCols":
            st, fm = "indepMulti", ', fixedMargin="cols"'
        else:
            st, fm = sampling, ""
        lines.append(
            f"m <- matrix(c({vec_str}), nrow={rows}, ncol={cols}, byrow=TRUE); "
            f'res <- tryCatch(as.numeric(contingencyTableBF(m, sampleType="{st}"{fm}, priorConcentration={a})@bayesFactor$bf), '
            f"error=function(e) NA_real_); "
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


# ── Verification Harness ─────────────────────────────────────────────────────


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
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="Verify 05-frequencies.md against 35-digit mpmath and BayesFactor R.")
    parser.add_argument("--no-r", action="store_true", help="Skip optional R BayesFactor comparison.")
    args = parser.parse_args()
    use_r = not args.no_r and shutil.which("Rscript") is not None

    rows: list[CheckRow] = []

    # ── 1. Exact Bayesian Binomial Test ───────────────────────────────────────
    b_two = jb.binomial_bf(7, 10, theta0=0.5, prior_a=1.0, prior_b=1.0, alternative="two-sided", ci_level=0.95)
    b_two_ref = mp_binomial_oracle(7, 10, 0.5, 1.0, 1.0, "two-sided", 0.95, compute_quantiles=False)
    rows.append(CheckRow("Eq. (1.1)", "Binomial 7/10 vs 0.5 Beta(1,1) 2s", "log_bf10", float(b_two_ref["log_bf10"]), b_two["log_bf10"], 1e-12))

    b_nonu = jb.binomial_bf(18, 25, theta0=0.6, prior_a=2.0, prior_b=3.0, alternative="two-sided", ci_level=0.95)
    b_nonu_ref = mp_binomial_oracle(18, 25, 0.6, 2.0, 3.0, "two-sided", 0.95, compute_quantiles=False)
    rows.append(CheckRow("Eq. (1.1)", "Binomial 18/25 vs 0.6 Beta(2,3) 2s", "log_bf10", float(b_nonu_ref["log_bf10"]), b_nonu["log_bf10"], 1e-12))

    b_gt = jb.binomial_bf(7, 10, theta0=0.5, prior_a=1.0, prior_b=1.0, alternative="greater", ci_level=0.95)
    b_gt_ref = mp_binomial_oracle(7, 10, 0.5, 1.0, 1.0, "greater", 0.95, compute_quantiles=False)
    rows.append(CheckRow("Eq. (1.2)", "Binomial 7/10 vs 0.5 greater", "log_bf10", float(b_gt_ref["log_bf10"]), b_gt["log_bf10"], 1e-12))
    rows.append(CheckRow("Eq. (1.3)", "Binomial 7/10 greater trunc mean", "post_mean", float(b_gt_ref["mean"]), b_gt["post_mean"], 1e-12))

    # Extreme opposing one-sided binomial: 1400/1500 and 90000/100000 testing theta < 0.5
    b_ext1 = jb.binomial_bf(1400, 1500, theta0=0.5, prior_a=1.0, prior_b=1.0, alternative="less", ci_level=0.95)
    b_ext1_ref = mp_binomial_oracle(1400, 1500, 0.5, 1.0, 1.0, "less", 0.95, compute_quantiles=True)
    rows.append(CheckRow("Eq. (1.2)", "Binomial 1400/1500 less (extreme)", "log_bf10", float(b_ext1_ref["log_bf10"]), b_ext1["log_bf10"], 1e-10))
    rows.append(CheckRow("Eq. (1.3)", "Binomial 1400/1500 less trunc mean", "post_mean", float(b_ext1_ref["mean"]), b_ext1["post_mean"], 1e-12))
    rows.append(CheckRow("Eq. (1.3)", "Binomial 1400/1500 less 95% CrI lo", "ci_lower", float(b_ext1_ref["ci_lower"]), b_ext1["ci_lower"], 1e-10))
    rows.append(CheckRow("Eq. (1.3)", "Binomial 1400/1500 less 95% CrI hi", "ci_upper", float(b_ext1_ref["ci_upper"]), b_ext1["ci_upper"], 1e-10))

    b_ext2 = jb.binomial_bf(90000, 100000, theta0=0.5, prior_a=1.0, prior_b=1.0, alternative="less", ci_level=0.95)
    b_ext2_ref = mp_binomial_oracle(90000, 100000, 0.5, 1.0, 1.0, "less", 0.95, compute_quantiles=True)
    rows.append(CheckRow("Eq. (1.2)", "Binomial 90k/100k less (extreme)", "log_bf10", float(b_ext2_ref["log_bf10"]), b_ext2["log_bf10"], 1e-8))
    rows.append(CheckRow("Eq. (1.3)", "Binomial 90k/100k less trunc mean", "post_mean", float(b_ext2_ref["mean"]), b_ext2["post_mean"], 1e-10))
    rows.append(CheckRow("Eq. (1.3)", "Binomial 90k/100k less 95% CrI lo", "ci_lower", float(b_ext2_ref["ci_lower"]), b_ext2["ci_lower"], 1e-10))

    # Sequential prefix binomial kernel vs direct binomial_bf
    seq_flags = [True, False, True, True, False, True, True, True, False, True, True, False]
    seq_res = jb.binomial_sequential(seq_flags, theta0=0.5, prior_a=1.0, prior_b=1.0, alternative="greater")
    max_bseq_err = max(
        abs(lbf - jb.binomial_bf(sum(seq_flags[:k]), k, theta0=0.5, prior_a=1.0, prior_b=1.0, alternative="greater")["log_bf10"])
        for k, lbf in zip(seq_res["n"], seq_res["log_bf10"])
    )
    rows.append(CheckRow("Eq. (1.4)", "Binomial sequential prefix max diff", "max_err", 0.0, max_bseq_err, 1e-13))

    # ── 2. Exact Bayesian Multinomial Test ────────────────────────────────────
    m1 = jb.multinomial_bf([10, 20, 30], alphas=[1.0, 1.0, 1.0], thetas=[1.0, 1.0, 1.0], ci_level=0.95)
    m1_lbf, _ = mp_multinomial_oracle([10, 20, 30], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    rows.append(CheckRow("Eq. (2.1)", "Multinomial [10,20,30] uniform", "log_bf10", float(m1_lbf), m1["log_bf10"], 1e-12))

    m2 = jb.multinomial_bf([12, 25, 8, 15], alphas=[2.0, 1.5, 0.5, 3.0], thetas=[1.0, 2.0, 1.0, 2.0], ci_level=0.95)
    m2_lbf, m2_means = mp_multinomial_oracle([12, 25, 8, 15], [2.0, 1.5, 0.5, 3.0], [1.0, 2.0, 1.0, 2.0])
    rows.append(CheckRow("Eq. (2.1)", "Multinomial non-uniform Dir & null", "log_bf10", float(m2_lbf), m2["log_bf10"], 1e-12))
    rows.append(CheckRow("Eq. (2.2)", "Multinomial marginal mean cat 2", "post_mean", float(m2_means[1]), m2["categories"][1]["post_mean_prop"], 1e-14))

    # ── 3. Exact Bayesian Contingency Tables (All 4 Plans + One-Sided) ───────
    ct_specs = [
        ("Eq. (3.1)", "CT 2x2 [10,2;3,12] Poisson (a=1)", [10, 2, 3, 12], 2, 2, "poisson", 1.0),
        ("Eq. (3.2)", "CT 2x2 [10,2;3,12] JointMulti (a=1)", [10, 2, 3, 12], 2, 2, "jointMulti", 1.0),
        ("Eq. (3.3)", "CT 2x2 [10,2;3,12] IndepRows (a=1)", [10, 2, 3, 12], 2, 2, "indepMultiRows", 1.0),
        ("Eq. (3.3)", "CT 2x2 [10,2;3,12] IndepCols (a=1)", [10, 2, 3, 12], 2, 2, "indepMultiCols", 1.0),
        ("Eq. (3.4)", "CT 2x2 [10,2;3,12] Hypergeom (a=1)", [10, 2, 3, 12], 2, 2, "hypergeom", 1.0),
        ("Eq. (3.1)", "CT 2x3 [10,20,5;15,8,12] Poisson a=1.5", [10, 20, 5, 15, 8, 12], 2, 3, "poisson", 1.5),
        ("Eq. (3.3)", "CT 2x3 [10,20,5;15,8,12] IndepCols 1.5", [10, 20, 5, 15, 8, 12], 2, 3, "indepMultiCols", 1.5),
    ]
    r_ct_vals = (
        r_contingency_batch([(c, r, cl, s, a) for _, _, c, r, cl, s, a in ct_specs])
        if use_r
        else [None] * len(ct_specs)
    )
    for (eq, label, counts, r, cl, samp, a), rv in zip(ct_specs, r_ct_vals):
        ref = float(mp_contingency_gunel_dickey(counts, r, cl, samp, a))
        got = jb.contingency_table_bf(counts, r, cl, sampling=samp, prior_concentration=a, posterior_samples=0)["log_bf10"]
        rows.append(CheckRow(eq, label, "log_bf10", ref, got, 1e-12, rv))
        if rv is not None:
            assert abs(got - rv) < 1e-10, f"R BayesFactor mismatch on {label}: {got} vs {rv}"

    # 2x2 One-sided Beta-comparison quadrature (moderate + extreme opposing [500,10;10,500])
    for label, counts, samp, alt in [
        ("CT 2x2 [29,21;21,29] Poisson greater", [29, 21, 21, 29], "poisson", "greater"),
        ("CT 2x2 [500,10;10,500] Poisson less", [500, 10, 10, 500], "poisson", "less"),
        ("CT 2x2 [50k,10k;10k,50k] IndepR less", [50000, 10000, 10000, 50000], "indepMultiRows", "less"),
    ]:
        lbf_2s = mp_contingency_gunel_dickey(counts, 2, 2, samp, 1.0)
        lp_dir = mp_log_prob_beta_gt(
            mp.mpf(counts[0] + 1), mp.mpf(counts[1] + 1), mp.mpf(counts[2] + 1), mp.mpf(counts[3] + 1), alt
        )
        ref_1s = float(lbf_2s + lp_dir + mp.log(2))
        got_1s = jb.contingency_table_bf(
            counts, 2, 2, sampling=samp, prior_concentration=1.0, posterior_samples=0, alternative=alt
        )["log_bf10"]
        rows.append(CheckRow("Eq. (3.5)", label, "log_bf10", ref_1s, got_1s, 1e-8))

    # Truncated-normal + Mills fallback sanity on extreme opposing [500,10;10,500] Less
    ct_mills = jb.contingency_table_bf(
        [500, 10, 10, 500], 2, 2, sampling="poisson", prior_concentration=1.0, posterior_samples=2000, alternative="less", seed=42
    )
    lor_m = ct_mills["log_odds_ratio"]
    assert lor_m is not None and math.isfinite(lor_m["mean"]) and lor_m["ci_lower"] <= lor_m["median"] <= lor_m["ci_upper"] <= 0.0

    # ── 4. Informed Multinomial & Multi-Binomial Tests ────────────────────────
    # 4a. Exact equality-cluster collapse (zero MC error!)
    inf_m_eq = jb.informed_multinomial_bf([10, 12, 30], [1.0, 1.0, 1.0], ["A", "B", "C"], "A = B", seed=42)
    eq_lbf_m_ref = -(
        mp_lbeta(mp.mpf(11), mp.mpf(13)) - mp_lbeta(mp.mpf(1), mp.mpf(1)) + mp.mpf(22) * mp.log(2)
    )
    rows.append(CheckRow("Eq. (4.2)", "InformedMult [10,12,30] A = B", "log_bf_re", float(eq_lbf_m_ref), inf_m_eq["log_bf_vs_encompassing"], 1e-12))

    inf_b_eq = jb.informed_binomial_bf([10, 12, 30], [40, 40, 40], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], ["A", "B", "C"], "A = B", seed=42)
    lbe_he = (mp_lbeta(mp.mpf(11), mp.mpf(31)) - mp_lbeta(mp.mpf(1), mp.mpf(1))) + (
        mp_lbeta(mp.mpf(13), mp.mpf(29)) - mp_lbeta(mp.mpf(1), mp.mpf(1))
    )
    lbe_h0 = mp_lbeta(mp.mpf(23), mp.mpf(59)) - mp_lbeta(mp.mpf(1), mp.mpf(1))
    eq_lbf_b_ref = lbe_h0 - lbe_he
    rows.append(CheckRow("Eq. (4.2)", "InformedBinom [10,12,30]/40 A = B", "log_bf_re", float(eq_lbf_b_ref), inf_b_eq["log_bf_vs_encompassing"], 1e-12))

    # 4b. Exact 2-category order restriction A < B via bridge sampling vs analytical mpmath
    inf_m_ord = jb.informed_multinomial_bf(
        [12, 28], [1.0, 1.0], ["A", "B"], "A < B", mcmc_samples=8000, mcmc_burnin=400, bridge_samples=2000, seed=42
    )
    ref_m_ord = float(mp.log(2) + mp_log_pbeta(mp.mpf("0.5"), mp.mpf(13), mp.mpf(29)))
    rows.append(CheckRow("Eq. (4.7)", "InformedMult [12,28] A < B (bridge)", "log_bf_re", ref_m_ord, inf_m_ord["log_bf_vs_encompassing"], 0.02))

    inf_m_nonu = jb.informed_multinomial_bf(
        [15, 20], [2.0, 3.0], ["A", "B"], "A < B", mcmc_samples=8000, mcmc_burnin=400, bridge_samples=2000, seed=42
    )
    ref_m_nonu = float(mp_log_pbeta(mp.mpf("0.5"), mp.mpf(17), mp.mpf(23)) - mp_log_pbeta(mp.mpf("0.5"), mp.mpf(2), mp.mpf(3)))
    rows.append(CheckRow("Eq. (4.7)", "InformedMult [15,20] Dir(2,3) A < B", "log_bf_re", ref_m_nonu, inf_m_nonu["log_bf_vs_encompassing"], 0.02))

    inf_b_ord = jb.informed_binomial_bf(
        [12, 24], [40, 40], [1.0, 1.0], [1.0, 1.0], ["A", "B"], "A < B", mcmc_samples=8000, mcmc_burnin=400, bridge_samples=2000, seed=42
    )
    ref_b_ord = float(mp.log(2) + mp_log_prob_beta_gt(mp.mpf(13), mp.mpf(29), mp.mpf(25), mp.mpf(17), "less"))
    rows.append(CheckRow("Eq. (4.7)", "InformedBinom [12,24]/40 A < B", "log_bf_re", ref_b_ord, inf_b_ord["log_bf_vs_encompassing"], 0.02))

    # Partial-clause Beta total-mass rescaling sanity
    inf_part = jb.informed_multinomial_bf(
        [10, 20, 30, 40], [1.0, 1.0, 1.0, 1.0], ["A", "B", "C", "D"], "A < B", mcmc_samples=2000, mcmc_burnin=200, bridge_samples=500, seed=42
    )
    assert abs(sum(inf_part["post_means"]) - 1.0) < 0.02

    # ── 5. Bayesian Log-Linear Poisson Regression ─────────────────────────────
    ll_counts = [29.0, 21.0, 21.0, 29.0]
    ll_exact = mp_loglinear_2x2_exact([29, 21, 21, 29], a_sbh=-1.0, b_sbh=0.0)

    ll_uip = jb.loglinear_bf(
        ll_counts, [2, 2], [[0, 0, 1, 1], [0, 1, 0, 1]], [[0], [1], [0, 1]],
        prior="UIP", prior_shape=-1.0, prior_scale=0.0, n_samples=24000, n_burnin=3000, null_move_prob=0.5, ci_level=0.95, seed=42
    )
    p_m1_uip_got = next(m["post_prob"] for m in ll_uip["models"] if m["term_indices"] == [0, 1, 2])
    sub_m1_uip = next(sm for sm in ll_uip["submodels"] if sm["term_indices"] == [0, 1, 2])
    mean_ab_uip_got = next(p["post_mean"] for p in sub_m1_uip["params"] if p["col_index"] == 3)
    rows.append(CheckRow("Eq. (5.5)", "LogLinear 2x2 UIP P(M1 | y)", "post_prob", float(ll_exact["p_m1_uip"]), p_m1_uip_got, 0.015))
    rows.append(CheckRow("Eq. (5.4)", "LogLinear 2x2 UIP E[beta_AB | M1, y]", "post_mean", float(ll_exact["mean_ab_uip_m1"]), mean_ab_uip_got, 0.01))

    ll_sbh = jb.loglinear_bf(
        ll_counts, [2, 2], [[0, 0, 1, 1], [0, 1, 0, 1]], [[0], [1], [0, 1]],
        prior="SBH", prior_shape=-1.0, prior_scale=0.0, n_samples=24000, n_burnin=3000, null_move_prob=0.5, ci_level=0.95, seed=42
    )
    p_m1_sbh_got = next(m["post_prob"] for m in ll_sbh["models"] if m["term_indices"] == [0, 1, 2])
    rows.append(CheckRow("Eq. (5.5)", "LogLinear 2x2 SBH P(M1 | y)", "post_prob", float(ll_exact["p_m1_sbh"]), p_m1_sbh_got, 0.015))

    # ── 6. Exact Deterministic Bayesian A/B Test ──────────────────────────────
    ab1 = jb.ab_test_bf(10, 50, 25, 50, mu_psi=0.0, sigma_psi=1.0, mu_beta=0.0, sigma_beta=1.0, ci_level=0.95)
    ab1_ref = mp_abtest_oracle(10, 50, 25, 50, 0.0, 1.0, 0.0, 1.0, 0.95, compute_moments=True)
    rows.append(CheckRow("Eq. (6.3)", "A/B (10/50, 25/50) default", "log_bf10", float(ab1_ref["log_bf10"]), ab1["log_bf10"], 1e-8))
    rows.append(CheckRow("Eq. (6.4)", "A/B (10/50, 25/50) H+ vs H0", "log_bf_plus_0", float(ab1_ref["log_bf_plus_0"]), ab1["log_bf_plus_0"], 1e-8))
    rows.append(CheckRow("Eq. (6.4)", "A/B (10/50, 25/50) H- vs H0", "log_bf_minus_0", float(ab1_ref["log_bf_minus_0"]), ab1["log_bf_minus_0"], 1e-8))
    rows.append(CheckRow("Eq. (6.5)", "A/B (10/50, 25/50) E[psi | y]", "psi_mean", float(ab1_ref["psi_mean"]), ab1["psi_mean"], 1e-6))
    rows.append(CheckRow("Eq. (6.5)", "A/B (10/50, 25/50) SD[psi | y]", "psi_sd", float(ab1_ref["psi_sd"]), ab1["psi_sd"], 1e-6))
    rows.append(CheckRow("Eq. (6.5)", "A/B (10/50, 25/50) Med[psi | y]", "psi_median", float(ab1_ref["psi_median"]), ab1["psi_median"], 5e-4))
    # 128-panel uniform trapezoidal CDF has predictable O(dx^2) ~ 3.6e-3 boundary shift at 2.5%/97.5% quantiles
    rows.append(CheckRow("Eq. (6.5)", "A/B (10/50, 25/50) 95% CrI lo", "psi_ci_lower", float(ab1_ref["psi_ci_lower"]), ab1["psi_ci_lower"], 5e-3))
    rows.append(CheckRow("Eq. (6.5)", "A/B (10/50, 25/50) 95% CrI hi", "psi_ci_upper", float(ab1_ref["psi_ci_upper"]), ab1["psi_ci_upper"], 5e-3))

    ab_shift = jb.ab_test_bf(15, 40, 22, 40, mu_psi=0.3, sigma_psi=0.8, mu_beta=-0.5, sigma_beta=1.2, ci_level=0.95)
    ab_shift_ref = mp_abtest_oracle(15, 40, 22, 40, 0.3, 0.8, -0.5, 1.2, 0.95, compute_moments=False)
    rows.append(CheckRow("Eq. (6.3)", "A/B (15/40, 22/40) shifted prior", "log_bf10", float(ab_shift_ref["log_bf10"]), ab_shift["log_bf10"], 1e-8))

    ab_ext = jb.ab_test_bf(10, 1000, 990, 1000, mu_psi=0.0, sigma_psi=1.0, mu_beta=0.0, sigma_beta=1.0, ci_level=0.95)
    ab_ext_ref = mp_abtest_oracle(10, 1000, 990, 1000, 0.0, 1.0, 0.0, 1.0, 0.95, compute_moments=True)
    rows.append(CheckRow("Eq. (6.3)", "A/B (10/1000, 990/1000) extreme", "log_bf10", float(ab_ext_ref["log_bf10"]), ab_ext["log_bf10"], 1e-7))
    rows.append(CheckRow("Eq. (6.4)", "A/B (10/1000, 990/1000) H+ vs H0", "log_bf_plus_0", float(ab_ext_ref["log_bf_plus_0"]), ab_ext["log_bf_plus_0"], 1e-7))
    rows.append(CheckRow("Eq. (6.4)", "A/B (10/1000, 990/1000) H- deep tail", "log_bf_minus_0", float(ab_ext_ref["log_bf_minus_0"]), ab_ext["log_bf_minus_0"], 1e-7))
    rows.append(CheckRow("Eq. (6.5)", "A/B (10/1000, 990/1000) E[psi | y]", "psi_mean", float(ab_ext_ref["psi_mean"]), ab_ext["psi_mean"], 1e-6))
    rows.append(CheckRow("Eq. (6.5)", "A/B (10/1000, 990/1000) 95% CrI lo", "psi_ci_lower", float(ab_ext_ref["psi_ci_lower"]), ab_ext["psi_ci_lower"], 5e-3))
    rows.append(CheckRow("Eq. (6.5)", "A/B (10/1000, 990/1000) 95% CrI hi", "psi_ci_upper", float(ab_ext_ref["psi_ci_upper"]), ab_ext["psi_ci_upper"], 5e-3))

    ab_zero = jb.ab_test_bf(0, 0, 0, 0, mu_psi=0.25, sigma_psi=0.75, mu_beta=0.0, sigma_beta=1.0, ci_level=0.95)
    rows.append(CheckRow("Eq. (6.3)", "A/B (0/0, 0/0) zero-sample identity", "log_bf10", 0.0, ab_zero["log_bf10"], 1e-12))
    rows.append(CheckRow("Eq. (6.5)", "A/B (0/0, 0/0) prior mean recovery", "psi_mean", 0.25, ab_zero["psi_mean"], 1e-10))

    # ── Print Summary Table ───────────────────────────────────────────────────
    hdr = f"{'Eq.':<10} | {'Case':<38} | {'Qty':<14} | {'mpmath (35 dps)':>16} | {'jaspBayesCore':>16} | {'Abs Err':>10} | {'BayesFactor R':>14} | Status"
    print(hdr)
    print("-" * len(hdr))
    failures = 0
    for row in rows:
        r_str = f"{row.r_val:14.7f}" if row.r_val is not None else f"{'—':>14}"
        status = "PASS" if row.ok else "FAIL"
        if not row.ok:
            failures += 1
        print(
            f"{row.eq:<10} | {row.case:<38} | {row.symbol:<14} | {row.oracle:16.9f} | {row.core:16.9f} | {row.err:10.2e} | {r_str} | {status}"
        )
    elapsed = time.perf_counter() - t0
    print(
        f"\nAuxiliary checks: 2x2 Mills fallback LOR mean={lor_m['mean']:.6f} (<= 0), "
        f"partial-clause sum={sum(inf_part['post_means']):.4f}, "
        f"exact UIP MAP beta_AB={float(ll_exact['map_ab_uip']):.9f}"
    )
    print(f"Elapsed: {elapsed:.2f}s")
    if failures:
        print(f"\nFAILED: {failures}/{len(rows)} verification checks exceeded tolerance.", file=sys.stderr)
        return 1
    print(f"\nPASSED: all {len(rows)}/{len(rows)} mathematical verification checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
