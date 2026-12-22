#!/usr/bin/env python3
"""Independent 35-digit `mpmath` (+ optional `BAS 2.1.0` R) verifier for `04-regression-bas.md`.

Evaluates the mathematical definitions in `docs/methods/04-regression-bas.md` directly from
first principles using `mpmath` (zero shared code with `jaspBayesCore`), verifies all 5 model
priors, connected-component hereditary prior DP vs. brute-force enumeration, weighted linear
sufficient statistics, all 8 linear coefficient priors (including bimodal JZS and exact
hyper-g/n vs. `BAS 2.1.0` Laplace), damped logistic IRLS + Schur-complement Wald Q, all 8
logistic priors (including exact unit incomplete-gamma and logit-space tCCH quadrature under
large-Q stress), reversible MC^3 parity, log-space BMA assembly, and exact spike-and-slab
Student-t / Gaussian mixture credible intervals.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

import mpmath as mp
import numpy as np
import jaspbayes_rs as jb

mp.mp.dps = 35


# ── Independent 35-Digit Mathematical Oracles (zero shared code with Rust) ───


def mp_log_model_prior(kind: str, k: int, pf: int, **kw: float) -> mp.mpf:
    """Unnormalized log model prior over free-unit count k out of pf (Eq. 0.2)."""
    if pf == 0:
        return mp.mpf(0)
    kf = mp.mpf(k)
    pm = mp.mpf(pf)
    if kind == "uniform":
        return mp.mpf(0)
    if kind == "beta-binomial":
        a = mp.mpf(str(kw["alpha"]))
        b = mp.mpf(str(kw["beta"]))
        return mp.loggamma(a + kf) + mp.loggamma(b + pm - kf)
    if kind == "bernoulli":
        p = mp.mpf(str(kw["prob"]))
        return kf * mp.log(p) + (pm - kf) * mp.log(1 - p)
    if kind == "castillo":
        u = mp.mpf(str(kw["u"]))
        b = mp.power(pm, u)
        return mp.loggamma(1 + kf) + mp.loggamma(b + pm - kf)
    if kind == "wilson":
        lam = mp.mpf(str(kw["lambda"]))
        b = lam * pm
        return mp.loggamma(1 + kf) + mp.loggamma(b + pm - kf)
    raise ValueError(f"Unknown model prior: {kind}")


def mp_bruteforce_hereditary_prior(
    p: int,
    include_always: list[int],
    groups: list[list[int]] | None,
    parents: list[list[int]] | None,
    kind: str,
    **kw: float,
) -> tuple[mp.mpf, list[mp.mpf]]:
    """Brute-force 35-digit exact enumeration over all valid hereditary subsets (Eq. 0.1 & 0.3)."""
    assigned = [False] * p
    all_units: list[list[int]] = []
    if groups:
        for g in groups:
            for idx in g:
                assigned[idx] = True
            all_units.append(list(g))
    for j in range(p):
        if not assigned[j]:
            all_units.append([j])

    pa_list = [list(parents[j]) for j in range(p)] if parents else [[] for _ in range(p)]
    fixed = [False] * p
    for idx in include_always:
        fixed[idx] = True
    changed = True
    while changed:
        changed = False
        for u in all_units:
            if any(fixed[j] for j in u):
                for j in u:
                    if not fixed[j]:
                        fixed[j] = True
                        changed = True
        for j in range(p):
            if fixed[j]:
                for pa in pa_list[j]:
                    if not fixed[pa]:
                        fixed[pa] = True
                        changed = True

    free_units = [u for u in all_units if not fixed[u[0]]]
    pf = len(free_units)
    valid_masks: list[tuple[list[bool], int]] = []
    for bits in range(1 << pf):
        mask = list(fixed)
        kf = 0
        for b, u in enumerate(free_units):
            if (bits >> b) & 1:
                kf += 1
                for j in u:
                    mask[j] = True
        ok = True
        for j in range(p):
            if mask[j] and any(not mask[pa] for pa in pa_list[j]):
                ok = False
                break
        if ok:
            valid_masks.append((mask, kf))

    lps = [mp_log_model_prior(kind, kf, pf, **kw) for _, kf in valid_masks]
    mx = max(lps)
    weights = [mp.exp(lp - mx) for lp in lps]
    z_shift = mp.fsum(weights)
    log_z = mx + mp.log(z_shift)
    p_incl = []
    for j in range(p):
        w_in = mp.fsum(w for (mask, _), w in zip(valid_masks, weights) if mask[j])
        p_incl.append(w_in / z_shift)
    return log_z, p_incl


def mp_weighted_ols(
    y: list[float], x_cols: list[list[float]], subset: list[int], weights: list[float] | None = None
) -> dict[str, object]:
    """35-digit weighted centered sufficient statistics and OLS fit (Eq. 1.1)."""
    n = len(y)
    ym = [mp.mpf(str(v)) for v in y]
    wm = [mp.mpf(str(v)) for v in weights] if weights is not None else [mp.mpf(1)] * n
    sum_w = mp.fsum(wm)
    y_mean = mp.fsum(w * v for w, v in zip(wm, ym)) / sum_w
    yc = [v - y_mean for v in ym]
    sst = mp.fsum(w * v * v for w, v in zip(wm, yc))
    k = len(subset)
    if k == 0:
        df = n - 1
        return {
            "n": n,
            "k": 0,
            "sum_w": sum_w,
            "y_mean": y_mean,
            "sst": sst,
            "r2": mp.mpf(0),
            "rss": sst,
            "s2": sst / df,
            "beta": [],
            "se": [],
            "se_int": mp.sqrt((sst / df) / sum_w),
        }

    xc_cols = []
    for j in subset:
        cm = [mp.mpf(str(v)) for v in x_cols[j]]
        m = mp.fsum(w * v for w, v in zip(wm, cm)) / sum_w
        xc_cols.append([v - m for v in cm])

    xtx = mp.zeros(k, k)
    xty = mp.zeros(k, 1)
    for r in range(k):
        xty[r, 0] = mp.fsum(wm[i] * xc_cols[r][i] * yc[i] for i in range(n))
        for c in range(r, k):
            s = mp.fsum(wm[i] * xc_cols[r][i] * xc_cols[c][i] for i in range(n))
            xtx[r, c] = s
            xtx[c, r] = s

    beta_vec = mp.cholesky_solve(xtx, xty)
    xtx_inv = xtx ** -1
    ss_reg = mp.fsum(xty[r, 0] * beta_vec[r, 0] for r in range(k))
    r2 = ss_reg / sst
    rss = sst - ss_reg
    df = n - 1 - k
    s2 = rss / df
    se = [mp.sqrt(s2 * xtx_inv[r, r]) for r in range(k)]
    return {
        "n": n,
        "k": k,
        "sum_w": sum_w,
        "y_mean": y_mean,
        "sst": sst,
        "r2": r2,
        "rss": rss,
        "s2": s2,
        "beta": [beta_vec[r, 0] for r in range(k)],
        "se": se,
        "se_int": mp.sqrt(s2 / sum_w),
    }


def _mp_quad_log_1d(log_f, w_fn, knots: list[mp.mpf]) -> tuple[mp.mpf, mp.mpf]:
    """Integrate exp(log_f(t)) and w_fn(t)*exp(log_f(t)) on sorted finite knots via Gauss-Legendre."""
    peak = max(log_f(t) for t in knots)
    # Also sample midpoints to guarantee peak is tight
    mids = [mp.mpf("0.5") * (a + b) for a, b in zip(knots[:-1], knots[1:])]
    peak = max(peak, *(log_f(t) for t in mids))
    i0 = mp.quad(lambda t: mp.exp(log_f(t) - peak), knots, method="gauss-legendre")
    i1 = mp.quad(lambda t: w_fn(t) * mp.exp(log_f(t) - peak), knots, method="gauss-legendre")
    return peak + mp.log(i0), i1 / i0


def mp_linear_log_marg_and_shrinkage(
    n: int, k: int, r2: mp.mpf, sst: mp.mpf, prior: str, **kw: float
) -> tuple[mp.mpf, mp.mpf]:
    """Direct 35-digit evaluation of all 8 linear regression priors (Eq. 1.2–1.6)."""
    nf = mp.mpf(n)
    kf = mp.mpf(k)
    omr = 1 - r2
    df = nf - 1 - kf
    if k == 0:
        if prior == "bic":
            return -mp.mpf("0.5") * nf * mp.log(sst / nf) - mp.mpf("0.5") * mp.log(nf), mp.mpf(1)
        if prior == "aic":
            return -mp.mpf("0.5") * nf * mp.log(sst / nf) - mp.mpf(1), mp.mpf(1)
        return mp.mpf(0), mp.mpf(1)

    if prior == "g-prior":
        alpha = mp.mpf(str(kw.get("alpha", n)))
        g = alpha if alpha > 0 else nf
        lm = mp.mpf("0.5") * df * mp.log(1 + g) - mp.mpf("0.5") * (nf - 1) * mp.log(1 + g * omr)
        return lm, g / (1 + g)

    if prior == "eb-local":
        f_stat = (r2 / kf) / (omr / df)
        g = max(f_stat - 1, mp.mpf(0))
        lm = mp.mpf("0.5") * df * mp.log(1 + g) - mp.mpf("0.5") * (nf - 1) * mp.log(1 + g * omr)
        return lm, g / (1 + g)

    if prior == "bic":
        rss = sst * omr
        return -mp.mpf("0.5") * nf * mp.log(rss / nf) - mp.mpf("0.5") * (kf + 1) * mp.log(nf), mp.mpf(1)

    if prior == "aic":
        rss = sst * omr
        return -mp.mpf("0.5") * nf * mp.log(rss / nf) - (kf + 1), mp.mpf(1)

    if prior == "jzs":
        rscale = mp.mpf(str(kw["rscale"]))
        c = mp.mpf("0.5") * rscale * rscale * nf
        log_const = mp.mpf("0.5") * mp.log(c) - mp.loggamma(mp.mpf("0.5"))

        def log_h(tau: mp.mpf) -> mp.mpf:
            g = mp.exp(tau)
            return (
                log_const
                + mp.mpf("0.5") * df * mp.log(1 + g)
                - mp.mpf("0.5") * (nf - 1) * mp.log(1 + g * omr)
                - mp.mpf("0.5") * tau
                - c / g
            )

        t_c = mp.log(c)
        f_stat = (r2 / kf) / (omr / df)
        centers = [t_c]
        if f_stat > 1:
            centers.append(mp.log(f_stat - 1))
        lo = min(centers) - 18
        hi = max(centers) + 75
        knots = sorted({lo, *(x - 4 for x in centers), *centers, *(x + 4 for x in centers), mp.mpf(0), mp.mpf(15), hi})
        return _mp_quad_log_1d(log_h, lambda tau: 1 / (1 + mp.exp(-tau)), knots)

    if prior == "hyper-g":
        alpha = mp.mpf(str(kw["alpha"]))
        log_c = mp.log(mp.mpf("0.5") * (alpha - 2))
        p0 = mp.mpf("0.5") * (kf + alpha - 2)
        half_nm1 = mp.mpf("0.5") * (nf - 1)

        def log_h(z: mp.mpf) -> mp.mpf:
            u = 1 / (1 + mp.exp(-z))
            omu = 1 / (1 + mp.exp(z))
            return log_c + p0 * mp.log(u) + mp.log(omu) - half_nm1 * mp.log(omr * omu + u)

        # Locate approximate mode near log(omr) and 0
        lmr = mp.log(omr)
        knots = sorted({min(lmr, mp.mpf(0)) - 35, lmr - 6, lmr, lmr + 6, mp.mpf(-5), mp.mpf(0), mp.mpf(5), max(lmr, mp.mpf(0)) + 45})
        return _mp_quad_log_1d(log_h, lambda z: 1 / (1 + mp.exp(z)), knots)

    if prior == "hyper-g-n":
        alpha = mp.mpf(str(kw["alpha"]))
        log_c = mp.log(mp.mpf("0.5") * (alpha - 2) / nf)

        def log_h(tau: mp.mpf) -> mp.mpf:
            g = mp.exp(tau)
            return (
                log_c
                + mp.mpf("0.5") * df * mp.log(1 + g)
                - mp.mpf("0.5") * (nf - 1) * mp.log(1 + g * omr)
                - mp.mpf("0.5") * alpha * mp.log(1 + g / nf)
                + tau
            )

        knots = sorted({mp.mpf(-35), mp.mpf(-10), mp.mpf(0), mp.log(nf), mp.mpf(15), mp.mpf(80)})
        return _mp_quad_log_1d(log_h, lambda tau: 1 / (1 + mp.exp(-tau)), knots)

    if prior == "hyper-g-laplace":
        alpha = mp.mpf(str(kw["alpha"]))
        log_c = mp.log(mp.mpf("0.5") * (alpha - 2))
        a_pow = mp.mpf("0.5") * (df - alpha)
        b_pow = -mp.mpf("0.5") * (nf - 1)

        def h_fn(g: mp.mpf) -> mp.mpf:
            return log_c + a_pow * mp.log(1 + g) + b_pow * mp.log(1 + g * omr) + mp.log(g)

        def neg_h2(g: mp.mpf, ap: mp.mpf) -> mp.mpf:
            u1 = g / (1 + g)
            u2 = (g * omr) / (1 + g * omr)
            return -(ap * u1 * (1 - u1) + b_pow * u2 * (1 - u2))

        def pos_quad(qa: mp.mpf, qb: mp.mpf, qc: mp.mpf) -> mp.mpf:
            disc = mp.sqrt(qb * qb - 4 * qa * qc)
            r1 = (-qb + disc) / (2 * qa)
            r2 = (-qb - disc) / (2 * qa)
            return max(r1, r2)

        qa = (a_pow + b_pow + 1) * omr
        qb = a_pow + b_pow * omr + 1 + omr
        g_hat = pos_quad(qa, qb, mp.mpf(1))
        lm = h_fn(g_hat) + mp.mpf("0.5") * mp.log(2 * mp.pi / neg_h2(g_hat, a_pow))

        qa1 = (a_pow - 1 + b_pow + 2) * omr
        qb1 = (a_pow - 1) + b_pow * omr + 2 * (1 + omr)
        g1 = pos_quad(qa1, qb1, mp.mpf(2))
        lm_num = h_fn(g1) + mp.log(g1 / (1 + g1)) + mp.mpf("0.5") * mp.log(2 * mp.pi / neg_h2(g1, a_pow - 1))
        return lm, mp.exp(lm_num - lm)

    raise ValueError(f"Unknown linear prior: {prior}")


def mp_logistic_irls(y: list[float], x_cols: list[list[float]], subset: list[int]) -> dict[str, object]:
    """35-digit exact Newton-Raphson logistic MLE, deviance, I_00, and Schur Wald Q (Eq. 2.1)."""
    n = len(y)
    k = len(subset)
    d = k + 1
    ym = [mp.mpf(str(v)) for v in y]
    xm = [[mp.mpf(str(x_cols[j][i])) for j in subset] for i in range(n)]

    ybar = mp.fsum(ym) / n
    beta = mp.zeros(d, 1)
    beta[0, 0] = mp.log(ybar / (1 - ybar))

    for _ in range(30):
        info = mp.zeros(d, d)
        grad = mp.zeros(d, 1)
        for i in range(n):
            eta = beta[0, 0] + mp.fsum(beta[r + 1, 0] * xm[i][r] for r in range(k))
            p = 1 / (1 + mp.exp(-eta))
            w = p * (1 - p)
            resid = ym[i] - p
            row = [mp.mpf(1)] + xm[i]
            for r in range(d):
                grad[r, 0] += row[r] * resid
                for c in range(r, d):
                    val = w * row[r] * row[c]
                    info[r, c] += val
                    if c != r:
                        info[c, r] += val
        delta = mp.cholesky_solve(info, grad)
        beta += delta
        if max(abs(delta[r, 0]) for r in range(d)) < mp.mpf("1e-30"):
            break

    # Final deviance & Fisher information at converged beta
    dev = mp.mpf(0)
    info = mp.zeros(d, d)
    for i in range(n):
        eta = beta[0, 0] + mp.fsum(beta[r + 1, 0] * xm[i][r] for r in range(k))
        l1pe = eta + mp.log1p(mp.exp(-eta)) if eta > 0 else mp.log1p(mp.exp(eta))
        dev += 2 * (l1pe - ym[i] * eta)
        p = 1 / (1 + mp.exp(-eta))
        w = p * (1 - p)
        row = [mp.mpf(1)] + xm[i]
        for r in range(d):
            for c in range(r, d):
                val = w * row[r] * row[c]
                info[r, c] += val
                if c != r:
                    info[c, r] += val

    i00 = info[0, 0]
    if k == 0:
        q = mp.mpf(0)
    else:
        b = mp.matrix([beta[r + 1, 0] for r in range(k)])
        ib0 = mp.matrix([info[r + 1, 0] for r in range(k)])
        ibb = mp.zeros(k, k)
        for r in range(k):
            for c in range(k):
                ibb[r, c] = info[r + 1, c + 1]
        q = (b.T * ibb * b)[0, 0] - ((b.T * ib0)[0, 0] ** 2) / i00

    info_inv = info ** -1
    se = [mp.sqrt(info_inv[r, r]) for r in range(d)]
    return {"beta": [beta[r, 0] for r in range(d)], "se": se, "deviance": dev, "i00": i00, "q": q}


def mp_tcch_integral(p0: mp.mpf, p1: mp.mpf, r: mp.mpf, theta: mp.mpf, c: mp.mpf) -> mp.mpf:
    """35-digit evaluation of log int_0^1 t^{p0-1} (1-t)^{p1-1} (1+(theta-1)t)^{-r} exp(-c*t) dt (Eq. 2.3–2.5)."""
    if r == 0 and c == 0:
        return mp.loggamma(p0) + mp.loggamma(p1) - mp.loggamma(p0 + p1)
    if r == 0 and p1 == 1 and c > 0:
        # Exact analytical incomplete gamma identity: int_0^1 t^{p0-1} e^{-ct} dt = c^{-p0} * gammainc(p0, 0, c)
        return mp.log(mp.gammainc(p0, 0, c)) - p0 * mp.log(c)

    def phi(z: mp.mpf) -> mp.mpf:
        t = 1 / (1 + mp.exp(-z))
        omt = 1 / (1 + mp.exp(z))
        lt = -mp.log1p(mp.exp(-z)) if z > 0 else z - mp.log1p(mp.exp(z))
        l1mt = -z - mp.log1p(mp.exp(-z)) if z > 0 else -mp.log1p(mp.exp(z))
        rt = -r * mp.log(omt + theta * t) if r != 0 else mp.mpf(0)
        return p0 * lt + p1 * l1mt + rt - c * t

    # Approximate logit mode z* of t^p0 (1-t)^p1 exp(-c*t)
    if c == 0:
        z_est = mp.log(p0 / p1)
    else:
        b = p0 + p1 + c
        disc = mp.sqrt((p1 + c - p0) ** 2 + 4 * p0 * p1)
        t_star = (2 * p0) / (b + disc)
        z_est = mp.log(t_star / (1 - t_star))

    lo = z_est - 25
    hi = z_est + 25
    while phi(lo) - phi(z_est) > -90:
        lo -= 20
    while phi(hi) - phi(z_est) > -90:
        hi += 20
    knots = sorted({lo, z_est - 8, z_est - 2, z_est, z_est + 2, z_est + 8, hi})
    peak = max(phi(z) for z in knots)
    val = mp.quad(lambda z: mp.exp(phi(z) - peak), knots, method="gauss-legendre")
    return peak + mp.log(val)


def mp_logistic_log_marg_and_shrinkage(
    n: int, k: int, dev: mp.mpf, i00: mp.mpf, q: mp.mpf, prior: str, **kw: float
) -> tuple[mp.mpf, mp.mpf]:
    """Direct 35-digit evaluation of all 8 logistic regression priors (Eq. 2.2–2.5)."""
    nf, kf = mp.mpf(n), mp.mpf(k)
    if prior == "bic":
        return -mp.mpf("0.5") * dev - mp.mpf("0.5") * kf * mp.log(nf), mp.mpf(1)
    if prior == "aic":
        return -mp.mpf("0.5") * dev - kf, mp.mpf(1)
    base = -mp.mpf("0.5") * dev - mp.mpf("0.5") * mp.log(i00) + mp.mpf("0.5") * mp.log(2 * mp.pi)
    if k == 0:
        return base, mp.mpf(1)
    if prior == "g-prior":
        gv = mp.mpf(str(kw.get("g", n)))
        if gv <= 0:
            gv = nf
        return base - mp.mpf("0.5") * kf * mp.log(1 + gv) - mp.mpf("0.5") * q / (1 + gv), gv / (1 + gv)
    if prior == "eb-local":
        gh = max(q / kf - 1, mp.mpf(0))
        return base - mp.mpf("0.5") * kf * mp.log(1 + gh) - mp.mpf("0.5") * q / (1 + gh), gh / (1 + gh)

    if prior == "cch":
        a, b, s, r, v, th = (
            mp.mpf(str(kw["alpha"])),
            mp.mpf(str(kw["beta"])),
            mp.mpf(str(kw["s"])),
            mp.mpf(0),
            mp.mpf(1),
            mp.mpf(1),
        )
    elif prior == "robust":
        a, b, s, r, v, th = mp.mpf(1), mp.mpf(2), mp.mpf(0), mp.mpf(0), (nf + 1) / (kf + 1), mp.mpf(1)
    elif prior == "beta-prime":
        a, b, s, r, v, th = mp.mpf("0.5"), max(nf - kf - mp.mpf("1.5"), mp.mpf("0.5")), mp.mpf(0), mp.mpf(0), mp.mpf(1), mp.mpf(1)
    elif prior == "intrinsic":
        v = (nf + kf + 1) / (kf + 1)
        th = nf / (nf + kf + 1)
        a, b, s, r = mp.mpf(1), mp.mpf(1), mp.mpf(0), mp.mpf(1)
    else:
        raise ValueError(f"Unknown logistic prior: {prior}")

    a_h, b_h = a / 2, b / 2
    p0_post = a_h + kf / 2
    c_pri = s / (2 * v)
    c_post = (s + q) / (2 * v)
    lz = mp_tcch_integral(a_h, b_h, r, th, c_pri)
    lnum = mp_tcch_integral(p0_post, b_h, r, th, c_post)
    ltnum = mp_tcch_integral(p0_post + 1, b_h, r, th, c_post)
    lbf = lnum - lz - mp.mpf("0.5") * kf * mp.log(v)
    shrink = 1 - mp.exp(ltnum - lnum) / v
    return base + lbf, shrink


def mp_student_t_cdf(z: mp.mpf, df: mp.mpf) -> mp.mpf:
    """Exact 35-digit Student-t CDF via regularized incomplete beta."""
    if z == 0:
        return mp.mpf("0.5")
    x = df / (df + z * z)
    half_tail = mp.mpf("0.5") * mp.betainc(df / 2, mp.mpf("0.5"), 0, x, regularized=True)
    return (1 - half_tail) if z > 0 else half_tail


def mp_bma_mixture_cdf(models: list[dict], col: int, x: float) -> mp.mpf:
    """35-digit spike-and-slab BMA mixture CDF F_j(x) (Eq. 3.3)."""
    xm = mp.mpf(str(x))
    total = mp.mpf(0)
    for m in models:
        w = mp.mpf(str(m["post_prob"]))
        included = (col == 0) or ((col - 1) in m["predictors"])
        if not included:
            if xm >= 0:
                total += w
        else:
            mu = mp.mpf(str(m["cond_mean"][col]))
            sd = mp.mpf(str(m["cond_sd"][col]))
            z = (xm - mu) / sd
            df = m["df_resid"]
            if math.isfinite(df) and df > 0:
                total += w * mp_student_t_cdf(z, mp.mpf(str(df)))
            else:
                total += w * mp.mpf("0.5") * mp.erfc(-z / mp.sqrt(2))
    return total


# ── Single Batched R `BAS 2.1.0` Cross-Check ─────────────────────────────────


def r_bas_batch(
    y_lin: list[float],
    y_bin: list[float],
    x_cols: list[list[float]],
    weights: list[float],
) -> dict[str, float]:
    if shutil.which("Rscript") is None:
        return {}

    def r_vec(xs: list[float]) -> str:
        return "c(" + ",".join(f"{v:.17g}" for v in xs) + ")"

    n = len(y_lin)
    script = f"""
suppressPackageStartupMessages(library(BAS))
df <- data.frame(y={r_vec(y_lin)}, x1={r_vec(x_cols[0])}, x2={r_vec(x_cols[1])}, x3={r_vec(x_cols[2])})
w <- {r_vec(weights)}

for (pr in c("JZS", "g-prior", "hyper-g", "hyper-g-laplace", "hyper-g-n", "EB-local", "BIC", "AIC")) {{
  alpha <- if (pr == "JZS") 0.354^2 else if (pr == "g-prior") {n} else if (grepl("hyper", pr)) 3 else NULL
  fit <- bas.lm(y ~ x1 + x2 + x3, data=df, prior=pr, alpha=alpha, modelprior=uniform(), method="deterministic")
  i_full <- which(sapply(fit$which, function(v) length(v) == 4))
  i_null <- which(sapply(fit$which, function(v) length(v) == 1))
  co <- coef(fit)
  cat(sprintf("lm_%s_bf %.15f\\nlm_%s_sh %.15f\\nlm_%s_pm1 %.15f\\nlm_%s_psd1 %.15f\\n",
      pr, fit$logmarg[i_full] - fit$logmarg[i_null],
      pr, fit$shrinkage[i_full],
      pr, co$postmean[2],
      pr, co$postsd[2]))
}}

fit_w <- bas.lm(y ~ x1 + x2 + x3, data=df, weights=w, prior="g-prior", alpha={n}, modelprior=uniform(), method="deterministic")
i_fw <- which(sapply(fit_w$which, function(v) length(v) == 4))
cat(sprintf("lm_weighted_g %.15f\\n", fit_w$logmarg[i_fw]))

# Model priors (p_free = 3): Uniform, BetaBinomial(2,3), Bernoulli(0.3), Castillo(u=1.5 -> BB(1, 3^1.5)), Wilson(lam=2 -> BB(1, 6))
mp_list <- list(
  unif = uniform(),
  bb23 = beta.binomial(2, 3),
  bern03 = Bernoulli(0.3),
  castillo15 = beta.binomial(1, 3^1.5),
  wilson2 = beta.binomial(1, 2 * 3)
)
for (nm in names(mp_list)) {{
  fit_m <- bas.lm(y ~ x1 + x2 + x3, data=df, prior="g-prior", alpha={n}, modelprior=mp_list[[nm]], method="deterministic")
  i_null <- which(sapply(fit_m$which, function(v) length(v) == 1))
  cat(sprintf("mp_%s_null %.15f\\n", nm, fit_m$priorprobs[i_null] / sum(fit_m$priorprobs)))
}}

dfb <- data.frame(y={r_vec(y_bin)}, x1={r_vec(x_cols[0])}, x2={r_vec(x_cols[1])}, x3={r_vec(x_cols[2])})
glm_priors <- list(
  cch = CCH(alpha=1, beta=2, s=0),
  robust = robust(n={n}),
  intrinsic = intrinsic(n={n}),
  beta_prime = beta.prime(n={n}),
  g_prior = g.prior(g={n}),
  eb_local = EB.local(),
  bic = bic.prior(n={n}),
  aic = aic.prior()
)
for (nm in names(glm_priors)) {{
  fit <- bas.glm(y ~ x1 + x2 + x3, data=dfb, family=binomial(), betaprior=glm_priors[[nm]], modelprior=uniform(), method="BAS", laplace=FALSE)
  i_full <- which(sapply(fit$which, function(v) length(v) == 4))
  i_null <- which(sapply(fit$which, function(v) length(v) == 1))
  i_x3 <- which(sapply(fit$which, function(v) identical(as.integer(v), c(0L, 3L))))
  cat(sprintf("glm_%s_lm %.15f\\nglm_%s_bf %.15f\\nglm_%s_sh %.15f\\nglm_%s_x3lm %.15f\\n",
      nm, fit$logmarg[i_full],
      nm, fit$logmarg[i_full] - fit$logmarg[i_null],
      nm, fit$shrinkage[i_full],
      nm, fit$logmarg[i_x3]))
}}
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".R", encoding="utf-8") as tf:
        tf.write(script)
        tf.flush()
        proc = subprocess.run(
            ["Rscript", "--vanilla", tf.name], capture_output=True, text=True, timeout=30
        )
    if proc.returncode != 0:
        print(f"WARNING: R BAS batch failed: {proc.stderr}", file=sys.stderr)
        return {}
    out: dict[str, float] = {}
    for line in proc.stdout.strip().splitlines():
        k, v = line.split()
        out[k] = float(v)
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
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="Verify 04-regression-bas.md against 35-digit mpmath and BAS 2.1.0.")
    parser.add_argument("--no-r", action="store_true", help="Skip optional R BAS 2.1.0 comparison.")
    args = parser.parse_args()
    use_r = not args.no_r and shutil.which("Rscript") is not None

    rng = np.random.default_rng(2026)
    n = 50
    x1 = rng.normal(0.0, 1.0, n).tolist()
    x2 = (0.5 * np.array(x1) + rng.normal(0.0, 1.0, n)).tolist()
    x3 = rng.normal(0.0, 1.0, n).tolist()
    y_lin = (1.5 + 0.9 * np.array(x1) - 0.7 * np.array(x2) + rng.normal(0.0, 1.0, n)).tolist()
    eta = -0.3 + 1.1 * np.array(x1) - 0.9 * np.array(x2)
    y_bin = (rng.uniform(0.0, 1.0, n) < 1.0 / (1.0 + np.exp(-eta))).astype(float).tolist()
    weights = rng.uniform(0.5, 2.5, n).tolist()
    x_cols = [x1, x2, x3]
    names = ["x1", "x2", "x3"]

    r_ref = r_bas_batch(y_lin, y_bin, x_cols, weights) if use_r else {}
    rows: list[CheckRow] = []

    # ── 1. Eq. (0.1)–(0.3): Model Priors & Connected-Component Heredity DP ──
    for label, mp_name, mp_kw, r_key in [
        ("Uniform P(Null) = 1/8", "uniform", {}, "mp_unif_null"),
        ("BetaBinomial(2, 3) P(Null)", "beta-binomial", {"mp_alpha": 2.0, "mp_beta": 3.0}, "mp_bb23_null"),
        ("Bernoulli(0.3) P(Null)", "bernoulli", {"mp_prob": 0.3}, "mp_bern03_null"),
        ("Castillo(u=1.5) P(Null)", "castillo", {"mp_u": 1.5}, "mp_castillo15_null"),
        ("Wilson(lam=2.0) P(Null)", "wilson", {"mp_lambda": 2.0}, "mp_wilson2_null"),
    ]:
        res_mp = jb.bas_lm(y_lin, x_cols, names, prior="g-prior", alpha=float(n), model_prior=mp_name, **mp_kw)
        null_m = next(m for m in res_mp["models"] if len(m["predictors"]) == 0)
        mp_k = {
            "alpha": mp_kw.get("mp_alpha", 1.0),
            "beta": mp_kw.get("mp_beta", 1.0),
            "prob": mp_kw.get("mp_prob", 0.5),
            "u": mp_kw.get("mp_u", 1.0),
            "lambda": mp_kw.get("mp_lambda", 1.0),
        }
        lz, _ = mp_bruteforce_hereditary_prior(3, [], None, None, mp_name, **mp_k)
        p0_ref = float(mp.exp(mp_log_model_prior(mp_name, 0, 3, **mp_k) - lz))
        rows.append(CheckRow("Eq. (0.2)", label, "BasModelPrior::log_prior", p0_ref, null_m["prior_prob"], 1e-13, r_ref.get(r_key)))

    # Multi-component hereditary DAG + grouped factor + forced nuisance term (p = 7, p_free = 5)
    # Col 0: forced nuisance; Cols [1,2]: grouped factor A; Col 3: B; Col 4: A:B (parents [1,2,3]);
    # Col 5: C; Col 6: C^2 (parent [5]) -> two disconnected hereditary components {A, B, A:B} and {C, C^2}!
    z_a1 = rng.normal(0, 1, n).tolist()
    z_a2 = rng.normal(0, 1, n).tolist()
    z_b = rng.normal(0, 1, n).tolist()
    z_ab = (np.array(z_a1) * np.array(z_b)).tolist()
    z_c = rng.normal(0, 1, n).tolist()
    z_c2 = (np.array(z_c) ** 2).tolist()
    z_nui = rng.normal(0, 1, n).tolist()
    xh_cols = [z_nui, z_a1, z_a2, z_b, z_ab, z_c, z_c2]
    xh_names = ["nui", "A1", "A2", "B", "A:B", "C", "C2"]
    groups = [[1, 2]]
    parents = [[], [], [], [], [1, 2, 3], [], [5]]
    include_always = [0]

    _, ref_pincl_h = mp_bruteforce_hereditary_prior(
        7, include_always, groups, parents, "beta-binomial", alpha=1.0, beta=1.0
    )
    res_dp_mcmc = jb.bas_lm(
        y_lin, xh_cols, xh_names,
        prior="g-prior", alpha=float(n),
        model_prior="beta-binomial", mp_alpha=1.0, mp_beta=1.0,
        include_always=include_always, groups=groups, parents=parents,
        exact_max_p=0, mcmc_iterations=10000, mcmc_chains=4, seed=42,
    )
    res_dp_exact = jb.bas_lm(
        y_lin, xh_cols, xh_names,
        prior="g-prior", alpha=float(n),
        model_prior="beta-binomial", mp_alpha=1.0, mp_beta=1.0,
        include_always=include_always, groups=groups, parents=parents,
        exact_max_p=16,
    )
    # Check DP P(incl) for parent A1 (col 1 -> coeff idx 2) and child A:B (col 4 -> coeff idx 5)
    rows.append(CheckRow("Eq. (0.3)", "Heredity DP P_incl(A1) vs brute-force", "exact_prior_summary", float(ref_pincl_h[1]), res_dp_mcmc["coefficients"][2]["p_incl"], 1e-13))
    rows.append(CheckRow("Eq. (0.3)", "Heredity DP P_incl(A:B) vs brute-force", "exact_prior_summary", float(ref_pincl_h[4]), res_dp_mcmc["coefficients"][5]["p_incl"], 1e-13))
    rows.append(CheckRow("Eq. (0.1)", "Heredity valid model count (5x3=15)", "TermSpace::new", 15.0, float(res_dp_exact["n_models_evaluated"]), 0.0))

    # ── 2. Eq. (1.1)–(1.7): Linear Regression Across All 8 Priors + Weighted + Bimodal ──
    ols_full = mp_weighted_ols(y_lin, x_cols, [0, 1, 2])
    ols_w = mp_weighted_ols(y_lin, x_cols, [0, 1, 2], weights=weights)
    ols_x3 = mp_weighted_ols(y_lin, x_cols, [2])

    # Weighted g-prior check (Eq. 1.1)
    ref_wg, _ = mp_linear_log_marg_and_shrinkage(n, 3, ols_w["r2"], ols_w["sst"], "g-prior", alpha=n)
    res_wg = jb.bas_lm(y_lin, x_cols, names, prior="g-prior", alpha=float(n), model_prior="uniform", weights=weights)
    full_wg = next(m for m in res_wg["models"] if len(m["predictors"]) == 3)
    rows.append(CheckRow("Eq. (1.1)", "Weighted OLS g-prior log BF10", "LinearSuffStats::from_data", float(ref_wg), full_wg["log_marg"], 1e-12, r_ref.get("lm_weighted_g")))

    # All 8 linear priors on full model (k=3)
    lm_specs = [
        ("Eq. (1.2)", "Linear g-prior(g=n) log BF10", "g-prior", {"alpha": float(n)}, "g-prior", {"alpha": n}, "lm_g-prior_bf", "lm_g-prior_sh"),
        ("Eq. (1.2)", "Linear EB-local (F>1) log BF10", "eb-local", {}, "eb-local", {}, "lm_EB-local_bf", "lm_EB-local_sh"),
        ("Eq. (1.2)", "Linear BIC log BF10", "bic", {}, "bic", {}, "lm_BIC_bf", None),
        ("Eq. (1.2)", "Linear AIC log BF10", "aic", {}, "aic", {}, "lm_AIC_bf", None),
        ("Eq. (1.3)", "Linear JZS(r=0.354) log BF10", "jzs", {"rscale": 0.354}, "jzs", {"rscale": 0.354}, "lm_JZS_bf", "lm_JZS_sh"),
        ("Eq. (1.4)", "Linear hyper-g(a=3) log BF10", "hyper-g", {"alpha": 3.0}, "hyper-g", {"alpha": 3.0}, "lm_hyper-g_bf", "lm_hyper-g_sh"),
        ("Eq. (1.5)", "Linear hyper-g/n(a=3) log BF10 (exact)", "hyper-g-n", {"alpha": 3.0}, "hyper-g-n", {"alpha": 3.0}, "lm_hyper-g-n_bf", "lm_hyper-g-n_sh"),
        ("Eq. (1.6)", "Linear hyper-g-laplace(a=3) log BF10", "hyper-g-laplace", {"alpha": 3.0}, "hyper-g-laplace", {"alpha": 3.0}, "lm_hyper-g-laplace_bf", "lm_hyper-g-laplace_sh"),
    ]
    res_jzs_saved = None
    res_bic_saved = None
    for eq, lbl, py_pr, py_kw, mp_pr, mp_kw, r_bf_key, r_sh_key in lm_specs:
        res = jb.bas_lm(y_lin, x_cols, names, prior=py_pr, model_prior="uniform", **py_kw)
        full = next(m for m in res["models"] if len(m["predictors"]) == 3)
        null = next(m for m in res["models"] if len(m["predictors"]) == 0)
        ref_lm, ref_sh = mp_linear_log_marg_and_shrinkage(n, 3, ols_full["r2"], ols_full["sst"], mp_pr, **mp_kw)
        ref_null, _ = mp_linear_log_marg_and_shrinkage(n, 0, mp.mpf(0), ols_full["sst"], mp_pr, **mp_kw)
        got_bf = full["log_marg"] - null["log_marg"]
        ref_bf = float(ref_lm - ref_null)
        rows.append(CheckRow(eq, lbl, "linear_log_marg_and_shrinkage", ref_bf, got_bf, 1e-10, r_ref.get(r_bf_key)))
        if py_pr in ("jzs", "hyper-g", "hyper-g-n", "hyper-g-laplace"):
            rows.append(CheckRow(eq, lbl.replace("log BF10", "shrinkage").replace(" (exact)", ""), "exact_log_g_integral_and_weight", float(ref_sh), full["shrinkage"], 1e-9, r_ref.get(r_sh_key)))
        if py_pr == "jzs":
            res_jzs_saved = res
        if py_pr == "bic":
            res_bic_saved = res

    # Linear EB-local noise model (F <= 1) continuous at g_hat = 0 -> log_marg = 0, shrinkage = 0
    res_ebl = jb.bas_lm(y_lin, x_cols, names, prior="eb-local", model_prior="uniform")
    m_ebl_x3 = next(m for m in res_ebl["models"] if m["predictors"] == [2])
    ref_ebl_x3, _ = mp_linear_log_marg_and_shrinkage(n, 1, ols_x3["r2"], ols_x3["sst"], "eb-local")
    rows.append(CheckRow("Eq. (1.2)", "Linear EB-local (F<=1) continuous", "linear_log_marg_and_shrinkage", float(ref_ebl_x3), m_ebl_x3["log_marg"], 1e-13))

    # Bimodal JZS stress test (rscale=1e-4, n=100, exact R^2 = 0.1)
    n_bi = 100
    xb = np.arange(n_bi, dtype=float) - 49.5
    xb /= np.linalg.norm(xb)
    er = np.sin(np.arange(n_bi, dtype=float) * 1.7)
    er -= er.mean()
    er -= (er @ xb) * xb
    er /= np.linalg.norm(er)
    yb_bi = (math.sqrt(0.1) * xb + math.sqrt(0.9) * er).tolist()
    ols_bi = mp_weighted_ols(yb_bi, [xb.tolist()], [0])
    ref_bi_lm, _ = mp_linear_log_marg_and_shrinkage(n_bi, 1, ols_bi["r2"], ols_bi["sst"], "jzs", rscale=1e-4)
    res_bi = jb.bas_lm(yb_bi, [xb.tolist()], ["x"], prior="jzs", rscale=1e-4, model_prior="uniform")
    got_bi_lm = next(m for m in res_bi["models"] if m["predictors"] == [0])["log_marg"]
    rows.append(CheckRow("Eq. (1.3)", "JZS bimodal stress (r=1e-4, n=100)", "exact_log_g_integral_and_weight", float(ref_bi_lm), got_bi_lm, 1e-10))

    # Eq. (1.7): Conditional moments (JZS uses sqrt(shrinkage)*se_ols; BIC uses 1.0*se_ols)
    full_jzs = next(m for m in res_jzs_saved["models"] if len(m["predictors"]) == 3)
    full_bic = next(m for m in res_bic_saved["models"] if len(m["predictors"]) == 3)
    _, ref_jzs_sh = mp_linear_log_marg_and_shrinkage(n, 3, ols_full["r2"], ols_full["sst"], "jzs", rscale=0.354)
    ref_jzs_sd1 = float(mp.sqrt(ref_jzs_sh) * ols_full["se"][0])
    ref_bic_sd1 = float(ols_full["se"][0])
    rows.append(CheckRow("Eq. (1.7)", "Linear JZS cond_sd(x1) = sqrt(k)*se", "evaluate_linear_model", ref_jzs_sd1, full_jzs["cond_sd"][1], 1e-11))
    rows.append(CheckRow("Eq. (1.7)", "Linear BIC cond_sd(x1) = 1.0*se", "evaluate_linear_model", ref_bic_sd1, full_bic["cond_sd"][1], 1e-11))

    # ── 3. Eq. (2.1)–(2.5): Logistic IRLS, Schur Q, All 8 Priors & Large-Q Stress ──
    irls_full = mp_logistic_irls(y_bin, x_cols, [0, 1, 2])
    irls_null = mp_logistic_irls(y_bin, x_cols, [])
    irls_x3 = mp_logistic_irls(y_bin, x_cols, [2])

    res_cch_saved = None
    glm_specs = [
        ("Eq. (2.4)", "Logistic CCH(1,2,0) log_marg", "cch", {"alpha": 1.0, "beta": 2.0, "s": 0.0}, "cch", {"alpha": 1.0, "beta": 2.0, "s": 0.0}, "glm_cch_lm", "glm_cch_sh"),
        ("Eq. (2.4)", "Logistic Robust log_marg", "robust", {}, "robust", {}, "glm_robust_lm", "glm_robust_sh"),
        ("Eq. (2.5)", "Logistic Beta-Prime log_marg", "beta-prime", {}, "beta-prime", {}, "glm_beta_prime_lm", "glm_beta_prime_sh"),
        ("Eq. (2.5)", "Logistic Intrinsic log_marg", "intrinsic", {}, "intrinsic", {}, "glm_intrinsic_lm", "glm_intrinsic_sh"),
        ("Eq. (2.2)", "Logistic g-prior(g=n) log_marg", "g-prior", {"g": float(n)}, "g-prior", {"g": n}, "glm_g_prior_lm", None),
        ("Eq. (2.2)", "Logistic EB-local (Q/k>1) log_marg", "eb-local", {}, "eb-local", {}, "glm_eb_local_lm", None),
        ("Eq. (2.2)", "Logistic BIC log_marg", "bic", {}, "bic", {}, "glm_bic_lm", None),
        ("Eq. (2.2)", "Logistic AIC log_marg", "aic", {}, "aic", {}, "glm_aic_lm", None),
    ]
    for eq, lbl, py_pr, py_kw, mp_pr, mp_kw, r_lm_key, r_sh_key in glm_specs:
        res = jb.bas_glm_logistic(y_bin, x_cols, names, prior=py_pr, model_prior="uniform", **py_kw)
        full = next(m for m in res["models"] if len(m["predictors"]) == 3)
        ref_lm, ref_sh = mp_logistic_log_marg_and_shrinkage(
            n, 3, irls_full["deviance"], irls_full["i00"], irls_full["q"], mp_pr, **mp_kw
        )
        rows.append(CheckRow(eq, lbl, "logistic_log_marg_and_shrinkage", float(ref_lm), full["log_marg"], 1e-10, r_ref.get(r_lm_key)))
        if py_pr in ("cch", "robust", "beta-prime", "intrinsic"):
            rows.append(CheckRow(eq, lbl.replace("log_marg", "shrinkage"), "tcch_log_bf_and_shrinkage", float(ref_sh), full["shrinkage"], 1e-10, r_ref.get(r_sh_key)))
        if py_pr == "cch":
            res_cch_saved = res
        if py_pr == "eb-local":
            # Also check noise model x3 where Q/k < 1 -> continuous at g_hat = 0 (vs BAS jump!)
            m_x3 = next(m for m in res["models"] if m["predictors"] == [2])
            ref_x3_lm, _ = mp_logistic_log_marg_and_shrinkage(
                n, 1, irls_x3["deviance"], irls_x3["i00"], irls_x3["q"], "eb-local"
            )
            rows.append(CheckRow("Eq. (2.2)", "Logistic EB-local (Q/k<1) continuous", "logistic_log_marg_and_shrinkage", float(ref_x3_lm), m_x3["log_marg"], 1e-10, r_ref.get("glm_eb_local_x3lm")))

    # Eq. (2.1): Direct deviance check from damped IRLS
    full_cch = next(m for m in res_cch_saved["models"] if len(m["predictors"]) == 3)
    rows.append(CheckRow("Eq. (2.1)", "Logistic IRLS deviance (k=3)", "fit_logistic_irls", float(irls_full["deviance"]), full_cch["fit_stat"], 1e-11))

    # Eq. (2.4) & (2.5): Large-Q stress test (n = 2000, binary predictor with 20% vs 80% success -> Q ~ 623)
    n_big = 2000
    g_big = [0.0] * (n_big // 2) + [1.0] * (n_big // 2)
    y_big = ([1.0] * 200 + [0.0] * 800) + ([1.0] * 800 + [0.0] * 200)
    # Closed-form exact 35-digit MLE for balanced 2-group binomial (200/1000 vs 800/1000):
    p0_b, p1_b = mp.mpf("0.2"), mp.mpf("0.8")
    b0_b = mp.log(p0_b / (1 - p0_b))
    b1_b = mp.log(p1_b / (1 - p1_b)) - b0_b
    dev_big = -2 * (200 * mp.log(p0_b) + 800 * mp.log(1 - p0_b) + 800 * mp.log(p1_b) + 200 * mp.log(1 - p1_b))
    w0_b = 1000 * p0_b * (1 - p0_b)
    w1_b = 1000 * p1_b * (1 - p1_b)
    i00_big = w0_b + w1_b
    i_schur_big = w1_b - (w1_b * w1_b) / i00_big
    q_big = b1_b * b1_b * i_schur_big
    for eq_s, pr_s, kw_s, lbl_s in [
        ("Eq. (2.4)", "cch", {"alpha": 1.0, "beta": 2.0, "s": 0.0}, "Large-Q (Q=615) CCH(1,2,0) log_marg"),
        ("Eq. (2.4)", "robust", {}, "Large-Q (Q=615) Robust log_marg"),
        ("Eq. (2.5)", "beta-prime", {}, "Large-Q (Q=615) Beta-Prime log_marg"),
        ("Eq. (2.5)", "intrinsic", {}, "Large-Q (Q=615) Intrinsic log_marg"),
    ]:
        ref_big_lm, _ = mp_logistic_log_marg_and_shrinkage(n_big, 1, dev_big, i00_big, q_big, pr_s, **kw_s)
        res_big = jb.bas_glm_logistic(y_big, [g_big], ["g"], prior=pr_s, model_prior="uniform", **kw_s)
        got_big_lm = next(m for m in res_big["models"] if m["predictors"] == [0])["log_marg"]
        rows.append(CheckRow(eq_s, lbl_s, "log_tcch_integral_logit_quad", float(ref_big_lm), got_big_lm, 1e-9))

    # ── 4. Eq. (3.1)–(3.3): Reversible MC^3, Log-Space BMA & Spike-and-Slab Mixture CIs ──
    # Reversible MC^3 visit-frequency posterior vs exact on hereditary DAG
    rows.append(CheckRow(
        "Eq. (3.1)", "Reversible MC3 P(A1|y) vs exact", "bas_lm",
        res_dp_exact["coefficients"][2]["p_incl_given_data"],
        res_dp_mcmc["coefficients"][2]["p_incl_given_data"],
        0.015,
    ))

    # Independent 35-digit BMA post_mean, post_sd (Law of Total Variance), and log_bf_incl on JZS
    c1_jzs = res_jzs_saved["coefficients"][1]
    c3_jzs = res_jzs_saved["coefficients"][3]
    pm1_ref = mp.fsum(mp.mpf(str(m["post_prob"])) * mp.mpf(str(m["cond_mean"][1])) for m in res_jzs_saved["models"])
    pv1_ref = mp.fsum(
        mp.mpf(str(m["post_prob"])) * (mp.mpf(str(m["cond_sd"][1])) ** 2 + (mp.mpf(str(m["cond_mean"][1])) - pm1_ref) ** 2)
        for m in res_jzs_saved["models"]
    )
    rows.append(CheckRow("Eq. (3.2)", "BMA JZS post_mean(x1)", "assemble_bma", float(pm1_ref), c1_jzs["post_mean"], 1e-13, r_ref.get("lm_JZS_pm1")))
    rows.append(CheckRow("Eq. (3.2)", "BMA JZS total-variance post_sd(x1)", "assemble_bma", float(mp.sqrt(pv1_ref)), c1_jzs["post_sd"], 1e-13, r_ref.get("lm_JZS_psd1")))

    # Eq. (3.3): Exact mixture quantile equation F_j(ci_lo) = 0.025, F_j(ci_hi) = 0.975
    # Linear Student-t mixture for x1 (almost always included) AND x3 (large point mass at 0!)
    cdf_x1_hi = mp_bma_mixture_cdf(res_jzs_saved["models"], 1, c1_jzs["ci_upper"])
    cdf_x3_hi = mp_bma_mixture_cdf(res_jzs_saved["models"], 3, c3_jzs["ci_upper"])
    rows.append(CheckRow("Eq. (3.3)", "Linear BMA Student-t CI F(x1_hi)=0.975", "bma_mixture_ci", 0.975, float(cdf_x1_hi), 1e-9))
    rows.append(CheckRow("Eq. (3.3)", "Linear BMA spike-slab F(x3_hi)=0.975", "bma_mixture_ci", 0.975, float(cdf_x3_hi), 1e-9))

    # Logistic Gaussian spike-and-slab mixture for x1
    c1_cch = res_cch_saved["coefficients"][1]
    cdf_glm_x1_hi = mp_bma_mixture_cdf(res_cch_saved["models"], 1, c1_cch["ci_upper"])
    rows.append(CheckRow("Eq. (3.3)", "Logistic BMA Gaussian CI F(x1_hi)=0.975", "bma_mixture_ci", 0.975, float(cdf_glm_x1_hi), 1e-9))

    # Print clean summary table
    elapsed = time.perf_counter() - t0
    hdr = f"{'Eq.':<10} | {'Case':<42} | {'mpmath / Ref':>14} | {'jaspBayesCore':>14} | {'Abs Err':>10} | {'BAS 2.1.0 R':>14} | Status"
    print(hdr)
    print("-" * len(hdr))
    failures = 0
    for row in rows:
        r_str = f"{row.r_val:14.7f}" if row.r_val is not None else f"{'—':>14}"
        status = "PASS" if row.ok else "FAIL"
        if not row.ok:
            failures += 1
        print(
            f"{row.eq:<10} | {row.case:<42} | {row.oracle:14.8f} | {row.core:14.8f} | {row.err:10.2e} | {r_str} | {status}"
        )
    print(f"\nElapsed: {elapsed:.2f}s")
    if failures:
        print(f"FAILED: {failures}/{len(rows)} verification checks exceeded tolerance.", file=sys.stderr)
        return 1
    print(f"PASSED: all {len(rows)}/{len(rows)} mathematical verification checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
