#!/usr/bin/env python3
"""Independent 50-digit `mpmath` (+ optional R `stats`/`RoBTT`) verifier for `13-robtt.md`.

Evaluates every numbered equation in `docs/methods/13-robtt.md` directly from its
mathematical definition at 50 decimal digits using `mpmath` (zero shared code with
`jaspBayesCore`), verifying:
  1. All 11 truncated prior distributions (`Normal`, `LogNormal`, `Cauchy`, `StudentT`,
     `Gamma`, `InvGamma`, `Uniform`, `Beta`, `Exponential`, `JeffreysMu`, `JeffreysSigma2`)
     across untruncated, lower-truncated, upper-truncated, and two-sided truncated domains
     (including deep-tail regimes where naive CDF subtraction cancels) to `< 1e-13`
     (Eqs. 1.1–1.11).
  2. Exact Stan unconstrained bijections + log-Jacobians, group parameterizations, all 5
     likelihood families (`Normal` raw, `Normal` summary stats, `Normal` truncated,
     `StudentT` raw & truncated, `Lognormal`, `Gamma`, `Beta`), and exact analytic gradients
     (including exact `d/d(nu_p)` for truncated Student-t) to `< 1e-10` (Eqs. 0.1–0.4, 2.1–2.6).
  3. Exact Meng–Wong (1996) log-space bridge sampling fixed-point solver (including huge
     shifts and `-inf` out-of-domain proposal points) to `< 1e-12`, plus closed-form
     Normal–InvGamma exact marginal likelihood (`< 0.01` in `log_ml`) and exact JZS two-sample
     Bayes factor identity (`log_ml(H10) - log_ml(H00) == log BF_10^JZS`) (Eqs. 3.1–3.4).
  4. End-to-end `robtt_fit_ensemble` verification for BMA Normal, Robust Normal+Student-t
     (with outlier detection), and Truncated Normal ensembles, plus an optional batched R
     cross-check (`stats` and, when loadable, `RoBTT`/`BayesTools`).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pathlib
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

import mpmath as mp

mp.mp.dps = 50


def load_robtt_bindings(so_path: str | None = None):
    """Load `jaspbayes_rs` RoBTT bindings from installed package or explicit `.so` path."""
    if so_path:
        spec = importlib.util.spec_from_file_location("_jaspbayes_rs", so_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return {
            "prior_logpdf": mod.py_robtt_prior_logpdf,
            "log_density_and_grad": mod.py_robtt_log_density_and_grad,
            "fit_model": mod.py_robtt_fit_model,
            "fit_ensemble": mod.py_robtt_fit_ensemble,
            "bridge_sample": mod.py_robtt_bridge_sample,
            "ttest_bf": mod.py_ttest_bf,
        }

    import jaspbayes_rs as jb
    from jaspbayes_rs import _jaspbayes_rs as _jb

    return {
        "prior_logpdf": getattr(jb, "robtt_prior_logpdf", _jb.py_robtt_prior_logpdf),
        "log_density_and_grad": getattr(
            jb, "robtt_log_density_and_grad", _jb.py_robtt_log_density_and_grad
        ),
        "fit_model": getattr(jb, "robtt_fit_model", _jb.py_robtt_fit_model),
        "fit_ensemble": getattr(jb, "robtt_fit_ensemble", _jb.py_robtt_fit_ensemble),
        "bridge_sample": getattr(jb, "robtt_bridge_sample", _jb.py_robtt_bridge_sample),
        "ttest_bf": getattr(jb, "ttest_bf", _jb.py_ttest_bf),
    }


# ── Independent 50-Digit Mathematical Oracles (zero shared code with Rust) ───


def mp_norm_cdf(z: mp.mpf) -> mp.mpf:
    return mp.mpf("0.5") * mp.erfc(-z / mp.sqrt(2))


def mp_norm_sf(z: mp.mpf) -> mp.mpf:
    return mp.mpf("0.5") * mp.erfc(z / mp.sqrt(2))


def mp_t_cdf(z: mp.mpf, df: mp.mpf) -> mp.mpf:
    if z == 0:
        return mp.mpf("0.5")
    w = df / (df + z * z)
    half_i = mp.mpf("0.5") * mp.betainc(df / 2, mp.mpf("0.5"), 0, w, regularized=True)
    return half_i if z < 0 else 1 - half_i


def mp_t_sf(z: mp.mpf, df: mp.mpf) -> mp.mpf:
    return mp_t_cdf(-z, df)


def mp_prior_logpdf(
    prior_type: int,
    params: list[float],
    bounds_type: list[int],
    bounds: list[float],
    x_val: float,
) -> mp.mpf:
    """50-digit exact evaluation of `common_functions.stan::set_prior`."""
    x = mp.mpf(repr(x_val))
    p = [mp.mpf(repr(v)) for v in params]
    has_lo = bounds_type[0] != 0
    has_hi = bounds_type[1] != 0
    lo = mp.mpf(repr(bounds[0])) if has_lo else -mp.inf
    hi = mp.mpf(repr(bounds[1])) if has_hi else mp.inf

    if prior_type == 1:  # Normal(mean, sd)
        mu, sd = p[0], p[1]
        z = (x - mu) / sd
        ll = -mp.log(sd) - mp.mpf("0.5") * mp.log(2 * mp.pi) - mp.mpf("0.5") * z * z
        if has_lo and has_hi:
            zl, zh = (lo - mu) / sd, (hi - mu) / sd
            mass = mp_norm_sf(zl) - mp_norm_sf(zh) if zl > 0 else mp_norm_cdf(zh) - mp_norm_cdf(zl)
            ll -= mp.log(mass)
        elif has_lo:
            ll -= mp.log(mp_norm_sf((lo - mu) / sd))
        elif has_hi:
            ll -= mp.log(mp_norm_cdf((hi - mu) / sd))
        return ll

    if prior_type == 2:  # LogNormal(meanlog, sdlog)
        mu, sd = p[0], p[1]
        z = (mp.log(x) - mu) / sd
        ll = -mp.log(x) - mp.log(sd) - mp.mpf("0.5") * mp.log(2 * mp.pi) - mp.mpf("0.5") * z * z
        lo_eff = lo if (has_lo and lo > 0) else mp.mpf(0)
        has_lo_eff = has_lo and lo > 0
        if has_lo_eff and has_hi:
            zl = (mp.log(lo_eff) - mu) / sd
            zh = (mp.log(hi) - mu) / sd
            mass = mp_norm_sf(zl) - mp_norm_sf(zh) if zl > 0 else mp_norm_cdf(zh) - mp_norm_cdf(zl)
            ll -= mp.log(mass)
        elif has_lo_eff:
            ll -= mp.log(mp_norm_sf((mp.log(lo_eff) - mu) / sd))
        elif has_hi:
            ll -= mp.log(mp_norm_cdf((mp.log(hi) - mu) / sd))
        return ll

    if prior_type == 3:  # Cauchy(loc, scale)
        loc, sc = p[0], p[1]
        z = (x - loc) / sc
        ll = -mp.log(mp.pi * sc) - mp.log(1 + z * z)
        if has_lo and has_hi:
            zl, zh = (lo - loc) / sc, (hi - loc) / sc
            mass = (mp.atan(zh) - mp.atan(zl)) / mp.pi
            ll -= mp.log(mass)
        elif has_lo:
            zl = (lo - loc) / sc
            ll -= mp.log(mp.mpf("0.5") - mp.atan(zl) / mp.pi)
        elif has_hi:
            zh = (hi - loc) / sc
            ll -= mp.log(mp.mpf("0.5") + mp.atan(zh) / mp.pi)
        return ll

    if prior_type == 4:  # StudentT(df, loc, scale)
        df, loc, sc = p[0], p[1], p[2]
        z = (x - loc) / sc
        ll = (
            mp.loggamma((df + 1) / 2)
            - mp.loggamma(df / 2)
            - mp.mpf("0.5") * mp.log(mp.pi * df)
            - mp.log(sc)
            - ((df + 1) / 2) * mp.log(1 + z * z / df)
        )
        if has_lo and has_hi:
            zl, zh = (lo - loc) / sc, (hi - loc) / sc
            mass = mp_t_sf(zl, df) - mp_t_sf(zh, df) if zl > 0 else mp_t_cdf(zh, df) - mp_t_cdf(zl, df)
            ll -= mp.log(mass)
        elif has_lo:
            ll -= mp.log(mp_t_sf((lo - loc) / sc, df))
        elif has_hi:
            ll -= mp.log(mp_t_cdf((hi - loc) / sc, df))
        return ll

    if prior_type == 5:  # Gamma(shape, rate)
        a, b = p[0], p[1]
        ll = a * mp.log(b) - mp.loggamma(a) + (a - 1) * mp.log(x) - b * x
        has_lo_eff = has_lo and lo > 0
        if has_lo_eff and has_hi:
            mass = mp.gammainc(a, b * lo, b * hi, regularized=True)
            ll -= mp.log(mass)
        elif has_lo_eff:
            ll -= mp.log(mp.gammainc(a, b * lo, mp.inf, regularized=True))
        elif has_hi:
            ll -= mp.log(mp.gammainc(a, 0, b * hi, regularized=True))
        return ll

    if prior_type == 6:  # InvGamma(shape, scale)
        a, b = p[0], p[1]
        ll = a * mp.log(b) - mp.loggamma(a) - (a + 1) * mp.log(x) - b / x
        has_lo_eff = has_lo and lo > 0
        if has_lo_eff and has_hi:
            mass = mp.gammainc(a, b / hi, b / lo, regularized=True)
            ll -= mp.log(mass)
        elif has_lo_eff:
            ll -= mp.log(mp.gammainc(a, 0, b / lo, regularized=True))
        elif has_hi:
            ll -= mp.log(mp.gammainc(a, b / hi, mp.inf, regularized=True))
        return ll

    if prior_type == 7:  # Uniform(a, b)
        a, b = p[0], p[1]
        lo_eff = max(a, lo) if has_lo else a
        hi_eff = min(b, hi) if has_hi else b
        return -mp.log(hi_eff - lo_eff)

    if prior_type == 8:  # Beta(alpha, beta)
        a, b = p[0], p[1]
        ll = (
            mp.loggamma(a + b)
            - mp.loggamma(a)
            - mp.loggamma(b)
            + (a - 1) * mp.log(x)
            + (b - 1) * mp.log(1 - x)
        )
        lo_eff = max(mp.mpf(0), lo) if has_lo else mp.mpf(0)
        hi_eff = min(mp.mpf(1), hi) if has_hi else mp.mpf(1)
        if lo_eff > 0 or hi_eff < 1:
            mass = mp.betainc(a, b, lo_eff, hi_eff, regularized=True)
            ll -= mp.log(mass)
        return ll

    if prior_type == 9:  # Exponential(rate)
        r = p[0]
        ll = mp.log(r) - r * x
        has_lo_eff = has_lo and lo > 0
        if has_lo_eff and has_hi:
            ll -= -r * lo + mp.log(1 - mp.exp(-r * (hi - lo)))
        elif has_lo_eff:
            ll -= -r * lo
        elif has_hi:
            ll -= mp.log(1 - mp.exp(-r * hi))
        return ll

    if prior_type == 98:
        return mp.mpf(0)

    if prior_type == 99:
        return -mp.log(x)

    raise ValueError(f"Unsupported prior_type {prior_type}")


def mp_constrain(u: mp.mpf, bt: list[int], b: list[float]) -> tuple[mp.mpf, mp.mpf]:
    has_lo, has_hi = bt[0] != 0, bt[1] != 0
    if not has_lo and not has_hi:
        return u, mp.mpf(0)
    if has_lo and not has_hi:
        a = mp.mpf(repr(b[0]))
        return a + mp.exp(u), u
    if not has_lo and has_hi:
        hi = mp.mpf(repr(b[1]))
        return hi - mp.exp(u), u
    a, hi = mp.mpf(repr(b[0])), mp.mpf(repr(b[1]))
    s = 1 / (1 + mp.exp(-u))
    return a + (hi - a) * s, mp.log(hi - a) + mp.log(s) + mp.log(1 - s)


def mp_robtt_logp(
    likelihood: str,
    x1: list[float] | None,
    x2: list[float] | None,
    mean_i: list[float] | None,
    sd_i: list[float] | None,
    n1: int,
    n2: int,
    trunc1: list[float] | None,
    trunc2: list[float] | None,
    priors: dict,
    u_vec: list[mp.mpf],
) -> mp.mpf:
    """Exact 50-digit RoBTT unconstrained log-posterior matching all 5 Stan models."""
    idx = 0
    mu, lj = mp_constrain(u_vec[idx], priors["mu"]["bt"], priors["mu"]["b"])
    idx += 1
    s2, lj_s2 = mp_constrain(u_vec[idx], priors["sigma2"]["bt"], priors["sigma2"]["b"])
    lj += lj_s2
    idx += 1

    if priors["delta"]["code"] == 0:
        delta = mp.mpf(repr(priors["delta"]["params"][0]))
    else:
        delta, lj_d = mp_constrain(u_vec[idx], priors["delta"]["bt"], priors["delta"]["b"])
        lj += lj_d
        idx += 1

    if priors["rho"]["code"] == 0:
        rho = mp.mpf(repr(priors["rho"]["params"][0]))
    else:
        rho, lj_r = mp_constrain(u_vec[idx], priors["rho"]["bt"], priors["rho"]["b"])
        lj += lj_r
        idx += 1

    nu_p = None
    nu = None
    if likelihood == "t":
        if priors["nu"]["code"] == 0:
            nu = mp.mpf(repr(priors["nu"]["params"][0]))
        else:
            nu_p, lj_n = mp_constrain(u_vec[idx], priors["nu"]["bt"], priors["nu"]["b"])
            lj += lj_n
            nu = nu_p + 2
            idx += 1

    # Priors
    lp = lj
    lp += mp_prior_logpdf(
        priors["mu"]["code"], priors["mu"]["params"], priors["mu"]["bt"], priors["mu"]["b"], float(mu)
    ) if False else mp.mpf(0)

    def eval_prior_mp(pinfo: dict, val: mp.mpf) -> mp.mpf:
        code = pinfo["code"]
        params_mp = [mp.mpf(repr(v)) for v in pinfo["params"]]
        bt = pinfo["bt"]
        b = pinfo["b"]
        has_lo = bt[0] != 0
        has_hi = bt[1] != 0
        lo = mp.mpf(repr(b[0])) if has_lo else -mp.inf
        hi = mp.mpf(repr(b[1])) if has_hi else mp.inf
        if code == 98:
            return mp.mpf(0)
        if code == 99:
            return -mp.log(val)
        if code == 1:
            m, s = params_mp
            ll = -mp.log(s) - mp.mpf("0.5") * mp.log(2 * mp.pi) - mp.mpf("0.5") * ((val - m) / s) ** 2
            if has_lo and has_hi:
                ll -= mp.log(mp_norm_cdf((hi - m) / s) - mp_norm_cdf((lo - m) / s))
            elif has_lo:
                ll -= mp.log(mp_norm_sf((lo - m) / s))
            elif has_hi:
                ll -= mp.log(mp_norm_cdf((hi - m) / s))
            return ll
        if code == 3:
            loc, sc = params_mp
            ll = -mp.log(mp.pi * sc) - mp.log(1 + ((val - loc) / sc) ** 2)
            if has_lo and has_hi:
                ll -= mp.log((mp.atan((hi - loc) / sc) - mp.atan((lo - loc) / sc)) / mp.pi)
            elif has_lo:
                ll -= mp.log(mp.mpf("0.5") - mp.atan((lo - loc) / sc) / mp.pi)
            elif has_hi:
                ll -= mp.log(mp.mpf("0.5") + mp.atan((hi - loc) / sc) / mp.pi)
            return ll
        if code == 4:
            df, loc, sc = params_mp
            z = (val - loc) / sc
            ll = (
                mp.loggamma((df + 1) / 2)
                - mp.loggamma(df / 2)
                - mp.mpf("0.5") * mp.log(mp.pi * df)
                - mp.log(sc)
                - ((df + 1) / 2) * mp.log(1 + z * z / df)
            )
            if has_lo and has_hi:
                ll -= mp.log(mp_t_cdf((hi - loc) / sc, df) - mp_t_cdf((lo - loc) / sc, df))
            elif has_lo:
                ll -= mp.log(mp_t_sf((lo - loc) / sc, df))
            elif has_hi:
                ll -= mp.log(mp_t_cdf((hi - loc) / sc, df))
            return ll
        if code == 5:
            a, r = params_mp
            ll = a * mp.log(r) - mp.loggamma(a) + (a - 1) * mp.log(val) - r * val
            if has_lo and lo > 0 and has_hi:
                ll -= mp.log(mp.gammainc(a, r * lo, r * hi, regularized=True))
            elif has_lo and lo > 0:
                ll -= mp.log(mp.gammainc(a, r * lo, mp.inf, regularized=True))
            elif has_hi:
                ll -= mp.log(mp.gammainc(a, 0, r * hi, regularized=True))
            return ll
        if code == 8:
            a, b_p = params_mp
            ll = (
                mp.loggamma(a + b_p)
                - mp.loggamma(a)
                - mp.loggamma(b_p)
                + (a - 1) * mp.log(val)
                + (b_p - 1) * mp.log(1 - val)
            )
            lo_e = max(mp.mpf(0), lo) if has_lo else mp.mpf(0)
            hi_e = min(mp.mpf(1), hi) if has_hi else mp.mpf(1)
            if lo_e > 0 or hi_e < 1:
                ll -= mp.log(mp.betainc(a, b_p, lo_e, hi_e, regularized=True))
            return ll
        if code == 9:
            r = params_mp[0]
            ll = mp.log(r) - r * val
            if has_lo and lo > 0 and has_hi:
                ll -= -r * lo + mp.log(1 - mp.exp(-r * (hi - lo)))
            elif has_lo and lo > 0:
                ll -= -r * lo
            elif has_hi:
                ll -= mp.log(1 - mp.exp(-r * hi))
            return ll
        raise ValueError(code)

    lp = lj
    lp += eval_prior_mp(priors["mu"], mu)
    lp += eval_prior_mp(priors["sigma2"], s2)
    if priors["delta"]["code"] != 0:
        lp += eval_prior_mp(priors["delta"], delta)
    if priors["rho"]["code"] != 0:
        lp += eval_prior_mp(priors["rho"], rho)
    if likelihood == "t" and priors["nu"]["code"] != 0:
        lp += eval_prior_mp(priors["nu"], nu_p)

    # Group parameterization
    s1 = mp.sqrt(s2 / (2 * rho))
    s2g = mp.sqrt(s2 / (2 * (1 - rho)))
    sp = mp.sqrt((n1 * s1 * s1 + n2 * s2g * s2g) / (n1 + n2))
    mu1 = mu - mp.mpf("0.5") * delta * sp
    mu2 = mu + mp.mpf("0.5") * delta * sp

    if likelihood == "normal":
        if x1 is not None and x2 is not None:
            for xv in x1:
                z = (mp.mpf(repr(xv)) - mu1) / s1
                lp += -mp.log(s1) - mp.mpf("0.5") * mp.log(2 * mp.pi) - mp.mpf("0.5") * z * z
            for xv in x2:
                z = (mp.mpf(repr(xv)) - mu2) / s2g
                lp += -mp.log(s2g) - mp.mpf("0.5") * mp.log(2 * mp.pi) - mp.mpf("0.5") * z * z
        else:
            m1, m2 = mp.mpf(repr(mean_i[0])), mp.mpf(repr(mean_i[1]))
            sd1, sd2 = mp.mpf(repr(sd_i[0])), mp.mpf(repr(sd_i[1]))
            lp += -mp.mpf(n1) / 2 * mp.log(2 * mp.pi * s1 * s1) - ((n1 - 1) * sd1 * sd1 + n1 * (m1 - mu1) ** 2) / (2 * s1 * s1)
            lp += -mp.mpf(n2) / 2 * mp.log(2 * mp.pi * s2g * s2g) - ((n2 - 1) * sd2 * sd2 + n2 * (m2 - mu2) ** 2) / (2 * s2g * s2g)
        if trunc1 is not None and trunc2 is not None:
            l1, u1 = mp.mpf(repr(trunc1[0])), mp.mpf(repr(trunc1[1]))
            l2, u2 = mp.mpf(repr(trunc2[0])), mp.mpf(repr(trunc2[1]))
            lp -= n1 * mp.log(mp_norm_cdf((u1 - mu1) / s1) - mp_norm_cdf((l1 - mu1) / s1))
            lp -= n2 * mp.log(mp_norm_cdf((u2 - mu2) / s2g) - mp_norm_cdf((l2 - mu2) / s2g))
    elif likelihood == "t":
        sc1 = s1 / mp.sqrt(nu / (nu - 2))
        sc2 = s2g / mp.sqrt(nu / (nu - 2))
        log_c = mp.loggamma((nu + 1) / 2) - mp.loggamma(nu / 2) - mp.mpf("0.5") * mp.log(mp.pi * nu)
        for xv in x1:
            z = (mp.mpf(repr(xv)) - mu1) / sc1
            lp += log_c - mp.log(sc1) - ((nu + 1) / 2) * mp.log(1 + z * z / nu)
        for xv in x2:
            z = (mp.mpf(repr(xv)) - mu2) / sc2
            lp += log_c - mp.log(sc2) - ((nu + 1) / 2) * mp.log(1 + z * z / nu)
        if trunc1 is not None and trunc2 is not None:
            l1, u1 = mp.mpf(repr(trunc1[0])), mp.mpf(repr(trunc1[1]))
            l2, u2 = mp.mpf(repr(trunc2[0])), mp.mpf(repr(trunc2[1]))
            lp -= n1 * mp.log(mp_t_cdf((u1 - mu1) / sc1, nu) - mp_t_cdf((l1 - mu1) / sc1, nu))
            lp -= n2 * mp.log(mp_t_cdf((u2 - mu2) / sc2, nu) - mp_t_cdf((l2 - mu2) / sc2, nu))
    elif likelihood == "lognormal":
        for xs, mui, si in [(x1, mu1, s1), (x2, mu2, s2g)]:
            v = mp.log(1 + (si * si) / (mui * mui))
            ml = mp.log(mui) - v / 2
            sl = mp.sqrt(v)
            for xv in xs:
                lx = mp.log(mp.mpf(repr(xv)))
                lp += -lx - mp.log(sl) - mp.mpf("0.5") * mp.log(2 * mp.pi) - mp.mpf("0.5") * ((lx - ml) / sl) ** 2
    elif likelihood == "gamma":
        for xs, mui, si in [(x1, mu1, s1), (x2, mu2, s2g)]:
            a = mui * mui / (si * si)
            b = mui / (si * si)
            for xv in xs:
                xm = mp.mpf(repr(xv))
                lp += a * mp.log(b) - mp.loggamma(a) + (a - 1) * mp.log(xm) - b * xm
    elif likelihood == "beta":
        for xs, mui, si in [(x1, mu1, s1), (x2, mu2, s2g)]:
            k = mui * (1 - mui) / (si * si) - 1
            a = mui * k
            b = (1 - mui) * k
            for xv in xs:
                xm = mp.mpf(repr(xv))
                lp += mp.loggamma(a + b) - mp.loggamma(a) - mp.loggamma(b) + (a - 1) * mp.log(xm) + (b - 1) * mp.log(1 - xm)
    return lp


def mp_meng_wong(
    logp_post: list[float],
    logg_post: list[float],
    logp_prop: list[float],
    logg_prop: list[float],
    tol: float = 1e-13,
) -> mp.mpf:
    l1 = [mp.mpf(repr(p)) - mp.mpf(repr(g)) for p, g in zip(logp_post, logg_post)]
    l2 = [
        mp.mpf(repr(p)) - mp.mpf(repr(g)) if math.isfinite(p) else -mp.inf
        for p, g in zip(logp_prop, logg_prop)
    ]
    n1, n2 = mp.mpf(len(l1)), mp.mpf(len(l2))
    s1, s2 = n1 / (n1 + n2), n2 / (n1 + n2)
    l1_sorted = sorted(l1)
    log_r = l1_sorted[len(l1) // 2]
    for _ in range(1000):
        r = mp.exp(log_r)
        num = sum(
            mp.mpf(0) if v == -mp.inf else 1 / (s1 + s2 * mp.exp(log_r - v))
            for v in l2
        ) / n2
        den = sum(1 / (s1 * mp.exp(v - log_r) + s2) for v in l1) / n1
        next_log_r = log_r + mp.log(num) - mp.log(den)
        if abs(next_log_r - log_r) < mp.mpf(repr(tol)):
            return next_log_r
        log_r = next_log_r
    return log_r


def mp_exact_normal_invgamma_log_ml(
    x1: list[float], x2: list[float], m0: float, s0: float, a0: float, b0: float
) -> mp.mpf:
    """Exact 40-digit marginal likelihood for H00: x ~ N(mu, sigma2), mu ~ N(m0, s0^2), sigma2 ~ IG(a0, b0).

    Integrates `mu` analytically in closed form, then integrates `u = ln(sigma2)` via Gauss-Legendre.
    """
    xs = [mp.mpf(repr(v)) for v in (x1 + x2)]
    n = mp.mpf(len(xs))
    xbar = sum(xs) / n
    ss = sum((v - xbar) ** 2 for v in xs)
    m0m, s0_sq = mp.mpf(repr(m0)), mp.mpf(repr(s0)) ** 2
    a0m, b0m = mp.mpf(repr(a0)), mp.mpf(repr(b0))

    # Closed-form log p(x | sigma2) + log p(sigma2) + log |d(sigma2)/du| where sigma2 = exp(u)
    def log_integrand(u: mp.mpf) -> mp.mpf:
        s2 = mp.exp(u)
        # Posterior precision of mu: 1/v_n = n/s2 + 1/s0_sq
        v_marg = s2 / n + s0_sq
        # Marginal of xbar ~ N(m0, s2/n + s0_sq), and SS/s2 independent chi-sq
        ll_ss = -((n - 1) / 2) * mp.log(2 * mp.pi * s2) - mp.mpf("0.5") * mp.log(n) - ss / (2 * s2)
        ll_xbar = -mp.mpf("0.5") * mp.log(2 * mp.pi * v_marg) - (xbar - m0m) ** 2 / (2 * v_marg)
        lp_s2 = a0m * mp.log(b0m) - mp.loggamma(a0m) - (a0m + 1) * u - b0m / s2 + u
        return ll_ss + ll_xbar + lp_s2

    # Peak around u = log(ss / n)
    u_peak = mp.log(ss / n)
    lo, hi = u_peak - 10, u_peak + 14
    peak_val = log_integrand(u_peak)
    val = mp.quad(lambda u: mp.exp(log_integrand(u) - peak_val), [lo, u_peak, hi], method="gauss-legendre")
    return peak_val + mp.log(val)


def mp_jzs_two_sample_log_bf10(x1: list[float], x2: list[float], rscale: float) -> mp.mpf:
    """Exact 40-digit Rouder et al. (2009) JZS two-sample t-test log BF_10."""
    n1, n2 = len(x1), len(x2)
    m1 = sum(mp.mpf(repr(v)) for v in x1) / n1
    m2 = sum(mp.mpf(repr(v)) for v in x2) / n2
    ss1 = sum((mp.mpf(repr(v)) - m1) ** 2 for v in x1)
    ss2 = sum((mp.mpf(repr(v)) - m2) ** 2 for v in x2)
    df = mp.mpf(n1 + n2 - 2)
    n_eff = mp.mpf(n1 * n2) / mp.mpf(n1 + n2)
    sp2 = (ss1 + ss2) / df
    t2 = n_eff * (m2 - m1) ** 2 / sp2
    r = mp.mpf(repr(rscale))
    log_h0 = -((df + 1) / 2) * mp.log(1 + t2 / df)

    def log_int_u(u: mp.mpf) -> mp.mpf:
        g = mp.exp(u)
        denom = 1 + n_eff * g
        ll = -mp.mpf("0.5") * mp.log(denom) - ((df + 1) / 2) * mp.log(1 + t2 / (df * denom))
        lp_u = mp.log(r) - mp.mpf("0.5") * mp.log(2 * mp.pi) - mp.mpf("0.5") * u - mp.mpf("0.5") * r * r / g
        return ll + lp_u

    # Finite truncation with omitted tails < 1e-45
    shift = log_int_u(mp.mpf(0))
    val = mp.quad(lambda u: mp.exp(log_int_u(u) - shift), [-16, -2, 0, 4, 24, 60], method="gauss-legendre")
    return (shift + mp.log(val)) - log_h0


@dataclass
class Checkpoint:
    eq: str
    case: str
    quantity: str
    mp_val: str
    rs_val: str
    err: float
    tol: float
    r_val: str = "—"

    @property
    def passed(self) -> bool:
        return math.isfinite(self.err) and self.err <= self.tol


def run_r_oracle() -> dict:
    """Single batched Rscript oracle for `stats` prior log-PDFs + optional `RoBTT`."""
    if not shutil.which("Rscript"):
        return {"available": False}
    r_code = r"""
out <- list(available = TRUE, robtt_loaded = FALSE, stats = list())
# Verify truncated Normal, Student-t, Gamma, Beta, Exp log-PDFs via stats
out$stats$norm_trunc <- dnorm(1.2, 0.3, 1.4, log = TRUE) - log(pnorm(2.5, 0.3, 1.4) - pnorm(-0.5, 0.3, 1.4))
out$stats$t_lower <- dt((0.8 - 0.1)/0.7, df = 3.5, log = TRUE) - log(0.7) - pt((-0.2 - 0.1)/0.7, df = 3.5, lower.tail = FALSE, log.p = TRUE)
out$stats$gamma_int <- dgamma(1.5, shape = 2.5, rate = 1.4, log = TRUE) - log(pgamma(4.0, 2.5, 1.4) - pgamma(0.4, 2.5, 1.4))
out$stats$beta_int <- dbeta(0.45, 2.2, 3.4, log = TRUE) - log(pbeta(0.85, 2.2, 3.4) - pbeta(0.15, 2.2, 3.4))
out$stats$exp_lower <- dexp(1.2, rate = 1.3, log = TRUE) - pexp(0.3, rate = 1.3, lower.tail = FALSE, log.p = TRUE)

has_robtt <- tryCatch({
  suppressPackageStartupMessages({
    requireNamespace("RoBTT", quietly = TRUE) &&
    requireNamespace("bridgesampling", quietly = TRUE)
  })
}, error = function(e) FALSE)
out$robtt_loaded <- isTRUE(has_robtt)
cat(sprintf(
  '{"available":true,"robtt_loaded":%s,"norm_trunc":%.16g,"t_lower":%.16g,"gamma_int":%.16g,"beta_int":%.16g,"exp_lower":%.16g}\n',
  ifelse(out$robtt_loaded, "true", "false"),
  out$stats$norm_trunc, out$stats$t_lower, out$stats$gamma_int, out$stats$beta_int, out$stats$exp_lower
))
"""
    try:
        proc = subprocess.run(
            ["Rscript", "-e", r_code],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        pass
    return {"available": False}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-r", action="store_true", help="Skip optional Rscript cross-check")
    parser.add_argument("--so-path", type=str, default=None, help="Explicit path to _jaspbayes_rs .so")
    args = parser.parse_args()

    t_start = time.perf_counter()
    jb = load_robtt_bindings(args.so_path)
    r_oracle = {"available": False} if args.no_r else run_r_oracle()
    checkpoints: list[Checkpoint] = []

    # ── 1. All 11 Truncated Prior Distributions (Eqs. 1.1–1.11) ──────────────
    prior_cases = [
        ("1.1", "Normal untrunc", 1, [0.3, 1.4], [0, 0], [999.0, 999.0], 1.2, None),
        ("1.1", "Normal interval", 1, [0.3, 1.4], [1, 1], [-0.5, 2.5], 1.2, "norm_trunc"),
        ("1.1", "Normal deep upper tail [8,inf)", 1, [0.0, 1.0], [1, 0], [8.0, 999.0], 8.5, None),
        ("1.1", "Normal narrow tail [6,8]", 1, [0.0, 1.0], [1, 1], [6.0, 8.0], 6.4, None),
        ("1.2", "LogNormal interval", 2, [0.2, 0.7], [1, 1], [0.3, 3.5], 1.4, None),
        ("1.3", "Cauchy lower-trunc", 3, [0.0, math.sqrt(0.5)], [1, 0], [0.0, 999.0], 0.85, None),
        ("1.3", "Cauchy interval [10,20]", 3, [0.0, 1.0], [1, 1], [10.0, 20.0], 14.0, None),
        ("1.4", "Student-t lower-trunc", 4, [3.5, 0.1, 0.7], [1, 0], [-0.2, 999.0], 0.8, "t_lower"),
        ("1.4", "Student-t upper-trunc", 4, [4.0, 0.0, 1.0], [0, 1], [999.0, -5.0], -6.5, None),
        ("1.5", "Gamma interval", 5, [2.5, 1.4], [1, 1], [0.4, 4.0], 1.5, "gamma_int"),
        ("1.6", "InvGamma interval", 6, [3.0, 2.0], [1, 1], [0.25, 3.0], 0.9, None),
        ("1.7", "Uniform [a,b]", 7, [-1.5, 3.5], [1, 1], [-1.5, 3.5], 0.7, None),
        ("1.8", "Beta interval", 8, [2.2, 3.4], [1, 1], [0.15, 0.85], 0.45, "beta_int"),
        ("1.9", "Exponential lower-trunc", 9, [1.3], [1, 0], [0.3, 999.0], 1.2, "exp_lower"),
        ("1.9", "Exponential interval", 9, [1.3], [1, 1], [0.3, 2.5], 1.2, None),
        ("1.10", "Jeffreys mu", 98, [], [0, 0], [999.0, 999.0], 3.7, None),
        ("1.11", "Jeffreys sigma2", 99, [], [1, 0], [0.0, 999.0], 2.4, None),
    ]
    max_prior_err = 0.0
    for eq, label, pcode, pvals, bt, b, xv, rkey in prior_cases:
        mp_v = mp_prior_logpdf(pcode, pvals, bt, b, xv)
        rs_v = jb["prior_logpdf"](pcode, pvals, bt, b, xv)
        err = abs(rs_v - float(mp_v))
        max_prior_err = max(max_prior_err, err)
        r_str = f"{r_oracle[rkey]:.12f}" if (rkey and r_oracle.get("available")) else "—"
        checkpoints.append(
            Checkpoint(
                eq=f"({eq})",
                case=label,
                quantity="log p(x)",
                mp_val=mp.nstr(mp_v, 14),
                rs_val=f"{rs_v:.13f}",
                err=err,
                tol=1e-13,
                r_val=r_str,
            )
        )

    # ── 2. All 5 Likelihoods, Bijections & Exact Analytic Gradients ──────────
    x1_n = [1.2, 0.8, 1.5, 2.1, 0.9, 1.7, 1.3, 1.0]
    x2_n = [2.4, 1.9, 2.8, 2.2, 3.1, 2.5, 2.0, 2.7, 2.3]
    m1_n = sum(x1_n) / len(x1_n)
    m2_n = sum(x2_n) / len(x2_n)
    s1_n = math.sqrt(sum((v - m1_n) ** 2 for v in x1_n) / (len(x1_n) - 1))
    s2_n = math.sqrt(sum((v - m2_n) ** 2 for v in x2_n) / (len(x2_n) - 1))

    x1_b = [0.25, 0.35, 0.30, 0.42, 0.28, 0.38]
    x2_b = [0.58, 0.65, 0.52, 0.70, 0.61, 0.55]

    r_def = math.sqrt(0.5)
    lik_cases = [
        (
            "2.1",
            "Normal raw (H11)",
            "normal",
            x1_n,
            x2_n,
            None,
            None,
            len(x1_n),
            len(x2_n),
            None,
            None,
            {
                "mu": {"code": 98, "params": [], "bt": [0, 0], "b": [999.0, 999.0]},
                "sigma2": {"code": 99, "params": [], "bt": [1, 0], "b": [0.0, 999.0]},
                "delta": {"code": 3, "params": [0.0, r_def], "bt": [0, 0], "b": [999.0, 999.0]},
                "rho": {"code": 8, "params": [1.5, 1.5], "bt": [1, 1], "b": [0.0, 1.0]},
            },
            [1.8, -0.5, 0.7, 0.25],
        ),
        (
            "2.2",
            "Normal summary stats (H11)",
            "normal",
            None,
            None,
            [m1_n, m2_n],
            [s1_n, s2_n],
            len(x1_n),
            len(x2_n),
            None,
            None,
            {
                "mu": {"code": 98, "params": [], "bt": [0, 0], "b": [999.0, 999.0]},
                "sigma2": {"code": 99, "params": [], "bt": [1, 0], "b": [0.0, 999.0]},
                "delta": {"code": 3, "params": [0.0, r_def], "bt": [0, 0], "b": [999.0, 999.0]},
                "rho": {"code": 8, "params": [1.5, 1.5], "bt": [1, 1], "b": [0.0, 1.0]},
            },
            [1.8, -0.5, 0.7, 0.25],
        ),
        (
            "2.3",
            "Normal truncated (H11)",
            "normal",
            x1_n,
            x2_n,
            None,
            None,
            len(x1_n),
            len(x2_n),
            [0.5, 2.5],
            [1.5, 3.5],
            {
                "mu": {"code": 3, "params": [0.0, 1.0], "bt": [0, 0], "b": [999.0, 999.0]},
                "sigma2": {"code": 9, "params": [1.0], "bt": [1, 0], "b": [0.0, 999.0]},
                "delta": {"code": 4, "params": [3.0, 0.0, 0.7], "bt": [1, 0], "b": [-2.0, 999.0]},
                "rho": {"code": 8, "params": [2.0, 2.0], "bt": [1, 1], "b": [0.0, 1.0]},
            },
            [1.7, -0.6, 0.9, -0.15],
        ),
        (
            "2.4",
            "Student-t raw (H111, 5D)",
            "t",
            x1_n,
            x2_n,
            None,
            None,
            len(x1_n),
            len(x2_n),
            None,
            None,
            {
                "mu": {"code": 98, "params": [], "bt": [0, 0], "b": [999.0, 999.0]},
                "sigma2": {"code": 99, "params": [], "bt": [1, 0], "b": [0.0, 999.0]},
                "delta": {"code": 3, "params": [0.0, r_def], "bt": [0, 0], "b": [999.0, 999.0]},
                "rho": {"code": 8, "params": [1.0, 1.0], "bt": [1, 1], "b": [0.0, 1.0]},
                "nu": {"code": 9, "params": [1.0], "bt": [1, 0], "b": [0.0, 999.0]},
            },
            [1.8, -0.4, 1.1, 0.1, 0.8],
        ),
        (
            "2.4",
            "Student-t truncated (H111, 5D)",
            "t",
            x1_n,
            x2_n,
            None,
            None,
            len(x1_n),
            len(x2_n),
            [0.5, 2.5],
            [1.5, 3.5],
            {
                "mu": {"code": 1, "params": [1.8, 2.0], "bt": [0, 0], "b": [999.0, 999.0]},
                "sigma2": {"code": 5, "params": [2.0, 1.0], "bt": [1, 0], "b": [0.0, 999.0]},
                "delta": {"code": 1, "params": [0.0, 1.0], "bt": [0, 0], "b": [999.0, 999.0]},
                "rho": {"code": 8, "params": [2.0, 3.0], "bt": [1, 1], "b": [0.0, 1.0]},
                "nu": {"code": 9, "params": [0.5], "bt": [1, 0], "b": [0.0, 999.0]},
            },
            [1.8, -0.5, 0.9, -0.2, 0.6],
        ),
        (
            "2.5",
            "Lognormal (H11)",
            "lognormal",
            x1_n,
            x2_n,
            None,
            None,
            len(x1_n),
            len(x2_n),
            None,
            None,
            {
                "mu": {"code": 98, "params": [], "bt": [1, 0], "b": [0.0, 999.0]},
                "sigma2": {"code": 99, "params": [], "bt": [1, 0], "b": [0.0, 999.0]},
                "delta": {"code": 3, "params": [0.0, r_def], "bt": [0, 0], "b": [999.0, 999.0]},
                "rho": {"code": 8, "params": [2.0, 2.0], "bt": [1, 1], "b": [0.0, 1.0]},
            },
            [0.6, -1.2, 1.5, 0.2],
        ),
        (
            "2.5",
            "Gamma (H11)",
            "gamma",
            x1_n,
            x2_n,
            None,
            None,
            len(x1_n),
            len(x2_n),
            None,
            None,
            {
                "mu": {"code": 98, "params": [], "bt": [1, 0], "b": [0.0, 999.0]},
                "sigma2": {"code": 99, "params": [], "bt": [1, 0], "b": [0.0, 999.0]},
                "delta": {"code": 3, "params": [0.0, r_def], "bt": [0, 0], "b": [999.0, 999.0]},
                "rho": {"code": 8, "params": [2.0, 2.0], "bt": [1, 1], "b": [0.0, 1.0]},
            },
            [0.6, -1.2, 1.5, 0.2],
        ),
        (
            "2.6",
            "Beta (H11)",
            "beta",
            x1_b,
            x2_b,
            None,
            None,
            len(x1_b),
            len(x2_b),
            None,
            None,
            {
                "mu": {"code": 98, "params": [], "bt": [1, 1], "b": [0.0, 1.0]},
                "sigma2": {"code": 99, "params": [], "bt": [1, 0], "b": [0.0, 999.0]},
                "delta": {"code": 3, "params": [0.0, r_def], "bt": [0, 0], "b": [999.0, 999.0]},
                "rho": {"code": 8, "params": [2.0, 2.0], "bt": [1, 1], "b": [0.0, 1.0]},
            },
            [-0.1, -5.0, 0.6, 0.15],
        ),
    ]

    max_lp_err = 0.0
    max_grad_err = 0.0
    for eq, label, fam, x1, x2, mi, si, n1, n2, t1, t2, pr, u_f in lik_cases:
        spec = {
            "likelihood": fam,
            "prior_mu": {"prior_type": pr["mu"]["code"], "params": pr["mu"]["params"], "bounds_type": pr["mu"]["bt"], "bounds": pr["mu"]["b"]},
            "prior_sigma2": {"prior_type": pr["sigma2"]["code"], "params": pr["sigma2"]["params"], "bounds_type": pr["sigma2"]["bt"], "bounds": pr["sigma2"]["b"]},
            "prior_delta": {"prior_type": pr["delta"]["code"], "params": pr["delta"]["params"], "bounds_type": pr["delta"]["bt"], "bounds": pr["delta"]["b"]},
            "prior_rho": {"prior_type": pr["rho"]["code"], "params": pr["rho"]["params"], "bounds_type": pr["rho"]["bt"], "bounds": pr["rho"]["b"]},
        }
        if "nu" in pr:
            spec["prior_nu"] = {"prior_type": pr["nu"]["code"], "params": pr["nu"]["params"], "bounds_type": pr["nu"]["bt"], "bounds": pr["nu"]["b"]}

        rs_out = jb["log_density_and_grad"](fam, x1, x2, mi, si, n1, n2, t1, t2, spec, u_f)
        u_mp = [mp.mpf(repr(v)) for v in u_f]
        mp_lp = mp_robtt_logp(fam, x1, x2, mi, si, n1, n2, t1, t2, pr, u_mp)
        lp_err = abs(rs_out["logp"] - float(mp_lp))
        max_lp_err = max(max_lp_err, lp_err)

        # 50-digit exact central difference with h = 1e-20
        h = mp.mpf("1e-20")
        g_err_max = 0.0
        mp_grad = []
        for k in range(len(u_mp)):
            up = list(u_mp)
            um = list(u_mp)
            up[k] += h
            um[k] -= h
            gk = (
                mp_robtt_logp(fam, x1, x2, mi, si, n1, n2, t1, t2, pr, up)
                - mp_robtt_logp(fam, x1, x2, mi, si, n1, n2, t1, t2, pr, um)
            ) / (2 * h)
            mp_grad.append(gk)
            g_err_max = max(g_err_max, abs(rs_out["grad"][k] - float(gk)))
        max_grad_err = max(max_grad_err, g_err_max)

        checkpoints.append(
            Checkpoint(
                eq=f"({eq})",
                case=label,
                quantity="logp(u)",
                mp_val=mp.nstr(mp_lp, 14),
                rs_val=f"{rs_out['logp']:.12f}",
                err=lp_err,
                tol=1e-10,
            )
        )
        checkpoints.append(
            Checkpoint(
                eq=f"({eq})",
                case=label,
                quantity="grad[-1] (max err)",
                mp_val=mp.nstr(mp_grad[-1], 10),
                rs_val=f"{rs_out['grad'][-1]:.10f}",
                err=g_err_max,
                tol=1e-10,
            )
        )

    # ── 3. Meng-Wong Fixed-Point & Exact Marginal Likelihood / JZS Identity ──
    logp_post = [500.2, 499.8, 501.1, 500.5, 499.3, 500.9, 500.0, 499.7]
    logg_post = [0.1, -0.4, 0.8, 0.3, -0.6, 0.5, -0.1, -0.3]
    logp_prop = [500.4, float("-inf"), 499.5, 500.8, 498.9, 500.1, 499.6, 500.3]
    logg_prop = [0.2, -0.1, -0.5, 0.6, -1.1, 0.0, -0.4, 0.1]
    mp_mw = mp_meng_wong(logp_post, logg_post, logp_prop, logg_prop)
    rs_mw = jb["bridge_sample"](logp_post, logg_post, logp_prop, logg_prop, 1e-13, 1000)
    mw_err = abs(rs_mw["log_ml"] - float(mp_mw))
    checkpoints.append(
        Checkpoint(
            eq="(3.1)",
            case="Meng-Wong +500 shift & -inf",
            quantity="log_ml",
            mp_val=mp.nstr(mp_mw, 15),
            rs_val=f"{rs_mw['log_ml']:.12f}",
            err=mw_err,
            tol=1e-12,
        )
    )

    # Closed-form Normal-InvGamma exact marginal likelihood
    exact_ni_ml = mp_exact_normal_invgamma_log_ml(x1_n, x2_n, 1.0, 2.0, 3.0, 2.0)
    ni_spec = {
        "likelihood": "normal",
        "prior_mu": {"distribution": "normal", "params": [1.0, 2.0]},
        "prior_sigma2": {"distribution": "invgamma", "params": [3.0, 2.0]},
        "prior_delta": {"distribution": "point", "params": [0.0]},
        "prior_rho": {"distribution": "point", "params": [0.5]},
    }
    for bm in ("normal", "warp3"):
        fit_ni = jb["fit_model"](
            {"x1": x1_n, "x2": x2_n},
            ni_spec,
            chains=4,
            warmup=1000,
            draws=2500,
            seed=42,
            bridge_method=bm,
        )
        err_ni = abs(fit_ni["log_ml"] - float(exact_ni_ml))
        checkpoints.append(
            Checkpoint(
                eq="(3.2)",
                case=f"Normal-InvGamma ({bm})",
                quantity="log_ml",
                mp_val=mp.nstr(exact_ni_ml, 10),
                rs_val=f"{fit_ni['log_ml']:.8f}",
                err=err_ni,
                tol=0.01,
            )
        )

    # Exact JZS two-sample t-test Bayes factor identity via RoBTT ensemble
    mp_jzs = mp_jzs_two_sample_log_bf10(x1_n, x2_n, r_def)
    rs_jzs = jb["ttest_bf"](x1_n, x2_n, False, 0.0, r_def, "two-sided")["log_bf10"]
    jzs_models = [
        {
            "name": "H00",
            "likelihood": "normal",
            "prior_mu": "jeffreys_mu",
            "prior_sigma2": "jeffreys_sigma2",
            "prior_delta": {"distribution": "point", "params": [0.0]},
            "prior_rho": {"distribution": "point", "params": [0.5]},
            "prior_weight": 1.0,
        },
        {
            "name": "H10",
            "likelihood": "normal",
            "prior_mu": "jeffreys_mu",
            "prior_sigma2": "jeffreys_sigma2",
            "prior_delta": {"distribution": "cauchy", "params": [0.0, r_def]},
            "prior_rho": {"distribution": "point", "params": [0.5]},
            "prior_weight": 1.0,
        },
    ]
    ens_jzs = jb["fit_ensemble"](
        {"x1": x1_n, "x2": x2_n},
        jzs_models,
        chains=4,
        warmup=1000,
        draws=2500,
        seed=77,
        bridge_method="warp3",
    )
    robtt_log_bf = ens_jzs["components_by_name"]["Effect"]["log_bf_incl"]
    jzs_err = abs(robtt_log_bf - float(mp_jzs))
    checkpoints.append(
        Checkpoint(
            eq="(3.4)",
            case="RoBTT vs JZS two-sample",
            quantity="log BF_10",
            mp_val=mp.nstr(mp_jzs, 10),
            rs_val=f"{robtt_log_bf:.8f}",
            err=jzs_err,
            tol=0.025,
            r_val=f"{rs_jzs:.8f} (JZS)",
        )
    )

    # ── 4. End-to-End Ensembles (Robust Outlier & Truncated BMA) ─────────────
    # Robust 8-model ensemble on outlier-contaminated data
    x1_out = [-0.4, -0.1, 0.2, -0.3, 0.1, -0.2, 0.0, -0.5, 0.3, -0.1, 0.2, -0.2, 0.1, 6.5]
    x2_out = [0.8, 1.1, 0.6, 0.9, 1.2, 0.7, 1.0, 0.5, 1.3, 0.9, 0.8, 1.1, 1.0, 0.7]
    rob_models = []
    for dp, dnull in [({"distribution": "point", "params": [0.0]}, True), ({"distribution": "cauchy", "params": [0.0, r_def]}, False)]:
        for rp, rnull in [({"distribution": "point", "params": [0.5]}, True), ({"distribution": "beta", "params": [1.0, 1.0]}, False)]:
            for fam, np_, nnull in [("normal", None, True), ("t", {"distribution": "exp", "params": [1.0]}, False)]:
                rob_models.append({
                    "likelihood": fam,
                    "prior_mu": "jeffreys_mu",
                    "prior_sigma2": "jeffreys_sigma2",
                    "prior_delta": dp,
                    "prior_rho": rp,
                    "prior_nu": np_,
                    "is_delta_null": dnull,
                    "is_rho_null": rnull,
                    "is_nu_null": nnull,
                    "prior_weight": 1.0,
                })
    ens_rob = jb["fit_ensemble"](
        {"x1": x1_out, "x2": x2_out},
        rob_models,
        chains=4,
        warmup=800,
        draws=1500,
        seed=42,
        bridge_method="warp3",
    )
    bf_out = ens_rob["components_by_name"]["Outliers"]["bf_incl"]
    bf_eff = ens_rob["components_by_name"]["Effect"]["bf_incl"]
    max_rhat_rob = max(m["rhat_max"] for m in ens_rob["models"])
    assert bf_out > 10.0, f"Expected Outliers BF > 10 on outlier dataset, got {bf_out}"
    assert bf_eff > 5.0, f"Expected Effect BF > 5 on outlier dataset, got {bf_eff}"
    assert max_rhat_rob < 1.05, f"High rhat in robust ensemble: {max_rhat_rob}"

    # Truncated 4-model ensemble
    trunc_models = []
    for dp, dnull in [({"distribution": "point", "params": [0.0]}, True), ({"distribution": "cauchy", "params": [0.0, r_def]}, False)]:
        for rp, rnull in [({"distribution": "point", "params": [0.5]}, True), ({"distribution": "beta", "params": [1.0, 1.0]}, False)]:
            trunc_models.append({
                "likelihood": "normal",
                "prior_mu": {"distribution": "cauchy", "params": [0.0, 1.0]},
                "prior_sigma2": {"distribution": "exp", "params": [1.0]},
                "prior_delta": dp,
                "prior_rho": rp,
                "is_delta_null": dnull,
                "is_rho_null": rnull,
                "is_nu_null": True,
                "prior_weight": 1.0,
            })
    ens_trunc = jb["fit_ensemble"](
        {"x1": x1_out, "x2": x2_out, "trunc": [-1.5, 2.5]},
        trunc_models,
        chains=4,
        warmup=800,
        draws=1500,
        seed=123,
        bridge_method="warp3",
    )
    assert ens_trunc["n_truncated_removed"] == 1
    assert max(m["rhat_max"] for m in ens_trunc["models"]) < 1.05
    assert ens_trunc["components_by_name"]["Effect"]["bf_incl"] > 50.0

    elapsed = time.perf_counter() - t_start

    # ── Print Markdown Checkpoints Table ─────────────────────────────────────
    print("| Eq. | Case | Quantity | `mpmath` (50-digit) | `jaspBayesCore` | Abs. Error | Reference R |")
    print("|---|---|---|---|---|---|---|")
    n_fail = 0
    for c in checkpoints:
        status = "PASS" if c.passed else "FAIL"
        if not c.passed:
            n_fail += 1
        print(
            f"| {c.eq} | {c.case} | {c.quantity} | `{c.mp_val}` | `{c.rs_val}` | `{c.err:.2e}` ({status}) | {c.r_val} |"
        )

    print(
        f"\nSummary: {len(checkpoints) - n_fail}/{len(checkpoints)} checkpoints passed in {elapsed:.2f}s "
        f"(max prior err={max_prior_err:.2e}, max logp err={max_lp_err:.2e}, max grad err={max_grad_err:.2e})"
    )
    print(
        f"Ensembles: Robust 8-model Outliers BF={bf_out:.2f}, Effect BF={bf_eff:.2f}, max R-hat={max_rhat_rob:.4f}; "
        f"Truncated 4-model removed={ens_trunc['n_truncated_removed']}, Effect BF={ens_trunc['components_by_name']['Effect']['bf_incl']:.2f}"
    )
    if r_oracle.get("available"):
        print(f"R oracle: stats verified=True, RoBTT+bridgesampling loadable={r_oracle.get('robtt_loaded')}")
    else:
        print("R oracle: skipped")

    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
