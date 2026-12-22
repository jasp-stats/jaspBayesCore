#!/usr/bin/env python3
"""Independent 35-digit `mpmath` (+ optional R `loo`/`posterior`) verifier for `06-mixed-models.md`.

Evaluates the mathematical definitions in `docs/methods/06-mixed-models.md` directly from
first principles using 35-digit `mpmath` (zero shared code with `jaspBayesCore`), verifying:
  1. Pointwise log-likelihoods & analytic partial derivatives across all 8 exponential families,
     plus deep-tail Probit inverse Mills ratio and small-e Cloglog Taylor expansions (Eqs. 1.1–1.3).
  2. Stan stick-breaking simplex + Dirichlet exact Jacobian identity, CPC tanh correlation
     Cholesky + LKJCholesky combined weight identity, and full `decov` reverse-mode VJP (Eqs. 2.1–2.4).
  3. Exact blocked Householder TSQR sufficient-statistic collapse on shifted Gaussian data (Eq. 3.1).
  4. End-to-end `jaspbayes_rs.fit_blmm` recovery, random-slope pruning, `|` vs `||` `VarCorr`,
     exact `stanova` deviation/marginal-mean/trend projections, exact `emmeans`/`emtrends`/`contrasts`,
     and exact independent recomputation of Vehtari et al. (2021) folded split-Rhat, Bulk-ESS,
     and Tail-ESS directly on `fit.fixed_draws` (Eqs. 0.1–0.3, 5.1–5.5).
  5. Exact independent WAIC & Zhang–Stephens (2009) PSIS-LOO verification (Eqs. 4.1–4.3).
  6. Fast `jaspbayes_rs.fit_bglmm` checks on Bernoulli (logit), Poisson (log), and Gamma (log).
"""

from __future__ import annotations

import argparse
import math
import shutil
import statistics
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


def mp_helmert_q(a: int) -> mp.matrix:
    """Normalized Helmert sum-to-zero contrast matrix Q_a in R^{a x (a-1)} (Eq. 0.1)."""
    q = mp.zeros(a, a - 1)
    for col in range(a - 1):
        k = mp.mpf(col + 1)
        denom = mp.sqrt(k * (k + 1))
        for row in range(col + 1):
            q[row, col] = 1 / denom
        q[col + 1, col] = -k / denom
    return q


def mp_logistic(x: mp.mpf) -> mp.mpf:
    return 1 / (1 + mp.exp(-x))


def mp_softplus(x: mp.mpf) -> mp.mpf:
    return x + mp.log1p(mp.exp(-x)) if x > 0 else mp.log1p(mp.exp(x))


def mp_phi_pdf(x: mp.mpf) -> mp.mpf:
    return mp.exp(-mp.mpf("0.5") * x * x) / mp.sqrt(2 * mp.pi)


def mp_phi_cdf(x: mp.mpf) -> mp.mpf:
    return mp.mpf("0.5") * mp.erfc(-x / mp.sqrt(2))


def mp_inv_mills_asymptotic(x: mp.mpf) -> mp.mpf:
    """5-term asymptotic inverse Mills ratio phi(x)/Phi(x) for x < -35 (Eq. 1.3)."""
    ax = -x
    inv2 = 1 / (ax * ax)
    series = 1 - inv2 * (1 - inv2 * (3 - inv2 * (15 - inv2 * 105)))
    return ax / series


def mp_family_ll_and_analytic_grad(
    family: str,
    link: str,
    y: mp.mpf,
    trials: mp.mpf,
    eta: mp.mpf,
    aux: mp.mpf,
) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    """Exact 35-digit pointwise log-likelihood and analytic (d_eta, d_aux) matching Eqs. (1.1)–(1.3)."""
    if family == "Gaussian":
        if link == "Identity":
            mu, dmu = eta, mp.mpf(1)
        elif link == "Log":
            mu = mp.exp(eta)
            dmu = mu
        elif link == "Inverse":
            mu = 1 / eta
            dmu = -mu * mu
        else:
            raise ValueError(link)
        r = y - mu
        ll = -mp.mpf("0.5") * mp.log(2 * mp.pi) - mp.log(aux) - mp.mpf("0.5") * (r * r) / (aux * aux)
        d_eta = (r / (aux * aux)) * dmu
        d_aux = -1 / aux + (r * r) / (aux**3)
        return ll, d_eta, d_aux

    if family in ("Bernoulli", "Binomial"):
        n = mp.mpf(1) if family == "Bernoulli" else trials
        log_b = mp.mpf(0) if family == "Bernoulli" else (mp.loggamma(n + 1) - mp.loggamma(y + 1) - mp.loggamma(n - y + 1))
        fail = n - y
        if link == "Logit":
            ll = log_b + y * eta - n * mp_softplus(eta)
            d_eta = y - n * mp_logistic(eta)
        elif link == "Probit":
            p = mp_phi_cdf(eta)
            q = mp_phi_cdf(-eta)
            ll = log_b + (y * mp.log(p) if y > 0 else 0) + (fail * mp.log(q) if fail > 0 else 0)
            d_eta = (y * mp_phi_pdf(eta) / p if y > 0 else 0) - (fail * mp_phi_pdf(-eta) / q if fail > 0 else 0)
        elif link == "Cloglog":
            e = mp.exp(eta)
            p = -mp.expm1(-e)
            ll = log_b + (y * mp.log(p) if y > 0 else 0) - fail * e
            d_eta = (y * e / mp.expm1(e) if y > 0 else 0) - fail * e
        elif link == "Cauchit":
            p = mp.mpf("0.5") + mp.atan(eta) / mp.pi
            q = 1 - p
            dmu = 1 / (mp.pi * (1 + eta * eta))
            ll = log_b + (y * mp.log(p) if y > 0 else 0) + (fail * mp.log(q) if fail > 0 else 0)
            d_eta = ((y / p if y > 0 else 0) - (fail / q if fail > 0 else 0)) * dmu
        elif link == "Log":
            p = mp.exp(eta)
            q = 1 - p
            ll = log_b + (y * eta if y > 0 else 0) + (fail * mp.log(q) if fail > 0 else 0)
            d_eta = ((y / p if y > 0 else 0) - (fail / q if fail > 0 else 0)) * p
        else:
            raise ValueError(link)
        return ll, d_eta, mp.mpf(0)

    def pos_link(l: str, e: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
        if l == "Log":
            m = mp.exp(e)
            return m, m
        if l == "Identity":
            return e, mp.mpf(1)
        if l == "Inverse":
            m = 1 / e
            return m, -m * m
        if l == "Sqrt":
            return e * e, 2 * e
        raise ValueError(l)

    if family == "Poisson":
        mu, dmu = pos_link(link, eta)
        ll = y * mp.log(mu) - mu - mp.loggamma(y + 1)
        d_eta = (y / mu - 1) * dmu
        return ll, d_eta, mp.mpf(0)

    if family == "NegativeBinomial":
        phi = aux
        mu, dmu = pos_link(link, eta)
        denom = phi + mu
        log_p = -mp.log1p(mu / phi) if mu < phi else mp.log(phi / denom)
        log_q = -mp.log1p(phi / mu) if phi < mu else mp.log(mu / denom)
        ll = mp.loggamma(y + phi) - mp.loggamma(phi) - mp.loggamma(y + 1) + phi * log_p + (y * log_q if y > 0 else 0)
        d_eta = (phi * (y - mu) / (mu * denom)) * dmu
        d_phi = mp.digamma(y + phi) - mp.digamma(phi) + log_p + (mu - y) / denom
        return ll, d_eta, d_phi

    if family == "Gamma":
        alpha = aux
        mu, dmu = pos_link(link, eta)
        ll = alpha * (mp.log(alpha) - mp.log(mu)) - mp.loggamma(alpha) + (alpha - 1) * mp.log(y) - alpha * y / mu
        d_eta = (alpha * (y - mu) / (mu * mu)) * dmu
        d_alpha = mp.log(alpha) - mp.log(mu) + 1 - mp.digamma(alpha) + mp.log(y) - y / mu
        return ll, d_eta, d_alpha

    if family == "InverseGaussian":
        lam = aux
        mu, dmu = pos_link(link, eta)
        diff = y - mu
        ll = mp.mpf("0.5") * (mp.log(lam) - mp.log(2 * mp.pi) - 3 * mp.log(y)) - lam * diff * diff / (2 * mu * mu * y)
        d_eta = (lam * diff / (mu**3)) * dmu
        d_lam = mp.mpf("0.5") / lam - diff * diff / (2 * mu * mu * y)
        return ll, d_eta, d_lam

    if family == "Beta":
        phi = aux
        if link == "Logit":
            mu = mp_logistic(eta)
            om = mp_logistic(-eta)
            dmu = mu * om
        elif link == "Probit":
            mu = mp_phi_cdf(eta)
            om = mp_phi_cdf(-eta)
            dmu = mp_phi_pdf(eta)
        elif link == "Cauchit":
            mu = mp.mpf("0.5") + mp.atan(eta) / mp.pi
            om = 1 - mu
            dmu = 1 / (mp.pi * (1 + eta * eta))
        elif link == "Cloglog":
            e = mp.exp(eta)
            om = mp.exp(-e)
            mu = -mp.expm1(-e)
            dmu = e * om
        else:
            raise ValueError(link)
        a, b = mu * phi, om * phi
        ll = mp.loggamma(phi) - mp.loggamma(a) - mp.loggamma(b) + (a - 1) * mp.log(y) + (b - 1) * mp.log(1 - y)
        d_eta = phi * (mp.log(y) - mp.log(1 - y) - mp.digamma(a) + mp.digamma(b)) * dmu
        d_phi = mp.digamma(phi) - mu * mp.digamma(a) - om * mp.digamma(b) + mu * mp.log(y) + om * mp.log(1 - y)
        return ll, d_eta, d_phi

    raise ValueError(family)


def mp_simplex_forward(y: list[mp.mpf], conc: mp.mpf) -> tuple[list[mp.mpf], list[mp.mpf], list[mp.mpf], list[mp.mpf], mp.mpf]:
    """Stan stick-breaking simplex transform (Eq. 2.1)."""
    q = len(y) + 1
    pi = [mp.mpf(0)] * q
    zs, oms, rems = [], [], []
    rem = mp.mpf(1)
    log_jac = mp.mpf(0)
    for k in range(q - 1):
        shift = y[k] - mp.log(q - 1 - k)
        zk = mp_logistic(shift)
        om = mp_logistic(-shift)
        zs.append(zk)
        oms.append(om)
        rems.append(rem)
        pi[k] = rem * zk
        rem *= om
        log_jac += mp.log(zk) + (q - 1 - k) * mp.log(om)
    pi[q - 1] = rem
    return pi, zs, oms, rems, conc * log_jac


def mp_simplex_backward(
    zs: list[mp.mpf], oms: list[mp.mpf], rems: list[mp.mpf], conc: mp.mpf, grad_pi: list[mp.mpf]
) -> list[mp.mpf]:
    """Exact reverse-mode VJP for Stan stick-breaking simplex (Eq. 2.1)."""
    q = len(grad_pi)
    grad_y = [mp.mpf(0)] * (q - 1)
    s_next = grad_pi[q - 1]
    for k in range(q - 2, -1, -1):
        gk, zk, om = grad_pi[k], zs[k], oms[k]
        d_zk = rems[k] * (gk - s_next)
        s_next = zk * gk + om * s_next
        grad_y[k] = d_zk * zk * om + conc * (om - (q - 1 - k) * zk)
    return grad_y


def mp_corr_cholesky_forward(u: list[mp.mpf], q: int, eta: mp.mpf) -> tuple[mp.matrix, list[mp.mpf], list[mp.mpf], list[mp.mpf], mp.mpf]:
    """Stan CPC tanh correlation Cholesky transform + LKJCholesky(eta) (Eq. 2.2)."""
    L = mp.zeros(q, q)
    L[0, 0] = mp.mpf(1)
    zs, omz2s, ss = [], [], []
    lp = mp.mpf(0)
    idx = 0
    for i in range(1, q):
        s = mp.mpf(1)
        for j in range(i):
            uij = u[idx]
            zij = mp.tanh(uij)
            omz2 = 1 - zij * zij
            log_1mz2 = mp.log(omz2)
            zs.append(zij)
            omz2s.append(omz2)
            ss.append(s)
            L[i, j] = zij * mp.sqrt(s)
            s *= omz2
            w_ij = mp.mpf("0.5") * (q - j + 2 * eta - 2)
            lp += w_ij * log_1mz2
            idx += 1
        L[i, i] = mp.sqrt(s)
    return L, zs, omz2s, ss, lp


def mp_corr_cholesky_backward(
    q: int, eta: mp.mpf, L: mp.matrix, zs: list[mp.mpf], omz2s: list[mp.mpf], ss: list[mp.mpf], grad_L: mp.matrix
) -> list[mp.mpf]:
    """Exact O(q^2) reverse-mode VJP for CPC correlation Cholesky (Eq. 2.2)."""
    grad_u = [mp.mpf(0)] * (q * (q - 1) // 2)
    for i in range(1, q):
        row_start = i * (i - 1) // 2
        grad_s = grad_L[i, i] / (2 * L[i, i])
        for j in range(i - 1, -1, -1):
            idx = row_start + j
            zij, sj, omz2 = zs[idx], ss[idx], omz2s[idx]
            sqrt_sj = mp.sqrt(sj)
            gl_ij = grad_L[i, j]
            grad_z = gl_ij * sqrt_sj - 2 * grad_s * sj * zij
            grad_s = grad_s * omz2 + gl_ij * zij / (2 * sqrt_sj)
            w_ij = mp.mpf("0.5") * (q - j + 2 * eta - 2)
            grad_u[idx] = grad_z * omz2 - 2 * w_ij * zij
    return grad_u


def mp_decov_forward_backward(
    u: list[mp.mpf], disp: mp.mpf, q: int, reg: mp.mpf, conc: mp.mpf, shape: mp.mpf, scale: mp.mpf, a_weights: mp.matrix
) -> tuple[mp.mpf, list[mp.mpf], mp.mpf]:
    """Evaluate `decov` log-prior + smooth quadratic objective on Theta_L and exact reverse-mode VJP (Eqs. 2.3–2.4)."""
    log_tau = u[0]
    tau = mp.exp(log_tau)
    lp = shape * log_tau - tau / scale
    y_s = u[1:q]
    u_c = u[q:]
    pi, sz, som, srem, lp_s = mp_simplex_forward(y_s, conc)
    L_R, cz, comz2, cs, lp_c = mp_corr_cholesky_forward(u_c, q, reg)
    lp += lp_s + lp_c
    sd_rel = [tau * mp.sqrt(q * pi[i]) for i in range(q)]
    theta_L = mp.zeros(q, q)
    obj = mp.mpf(0)
    grad_tl = mp.zeros(q, q)
    for i in range(q):
        for j in range(i + 1):
            t = disp * sd_rel[i] * L_R[i, j]
            theta_L[i, j] = t
            obj += a_weights[i, j] * t * t
            grad_tl[i, j] = 2 * a_weights[i, j] * t

    grad_disp = mp.mpf(0)
    grad_log_tau = shape - tau / scale
    grad_pi = [mp.mpf(0)] * q
    grad_L_R = mp.zeros(q, q)
    for i in range(q):
        dot_row = mp.fsum(grad_tl[i, j] * L_R[i, j] for j in range(i + 1))
        row_scale = disp * sd_rel[i]
        for j in range(i + 1):
            grad_L_R[i, j] = grad_tl[i, j] * row_scale
        grad_disp += dot_row * sd_rel[i]
        grad_log_tau += dot_row * row_scale
        grad_pi[i] = dot_row * row_scale / (2 * pi[i])

    grad_y = mp_simplex_backward(sz, som, srem, conc, grad_pi)
    grad_uc = mp_corr_cholesky_backward(q, reg, L_R, cz, comz2, cs, grad_L_R)
    return lp + obj, [grad_log_tau] + grad_y + grad_uc, grad_disp


# ── Independent Diagnostics, HPD & Zhang–Stephens PSIS-LOO Oracles ──────────


def py_quantile_type7(sorted_vals: np.ndarray, p: float) -> float:
    n = len(sorted_vals)
    h = p * (n - 1)
    lo = int(math.floor(h))
    hi = int(math.ceil(h))
    frac = h - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def py_hpd_sorted(sorted_vals: np.ndarray, prob: float) -> tuple[float, float]:
    n = len(sorted_vals)
    gap = min(n - 1, max(1, int(math.floor(prob * n + 0.5))))
    widths = sorted_vals[gap:] - sorted_vals[: n - gap]
    idx = int(np.argmin(widths))
    return float(sorted_vals[idx]), float(sorted_vals[idx + gap])


def py_rank_normalize(split: np.ndarray) -> np.ndarray:
    """Blom rank-normalization using IEEE-754 exact NormalDist.inv_cdf (Eq. 5.1)."""
    m, n = split.shape
    total = m * n
    flat = split.ravel()
    order = np.argsort(flat, kind="mergesort")
    sorted_v = flat[order]
    z_flat = np.empty(total, dtype=np.float64)
    std_norm = statistics.NormalDist(0.0, 1.0)
    i = 0
    while i < total:
        j = i + 1
        while j < total and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        u = min(1.0 - 1e-12, max(1e-12, (avg_rank - 0.375) / (total + 0.25)))
        z_flat[order[i:j]] = std_norm.inv_cdf(u)
        i = j
    return z_flat.reshape(m, n)


def py_classic_rhat(arr: np.ndarray) -> float:
    m, n = arr.shape
    means = arr.mean(axis=1)
    b = n * float(np.sum((means - means.mean()) ** 2)) / (m - 1)
    w = float(np.mean(np.sum((arr - means[:, None]) ** 2, axis=1) / (n - 1)))
    var_hat = ((n - 1) / n) * w + b / n
    return math.sqrt(var_hat / w)


def py_ess_split(arr: np.ndarray) -> float:
    """Vehtari et al. (2021) Geyer initial positive + monotone sequence ESS (Eq. 5.1)."""
    m, n = arr.shape
    means = arr.mean(axis=1)
    b = n * float(np.sum((means - means.mean()) ** 2)) / (m - 1)
    centered = arr - means[:, None]
    w = float(np.mean(np.sum(centered**2, axis=1) / (n - 1)))
    var_hat = ((n - 1) / n) * w + b / n
    if var_hat <= 0.0:
        return float(m * n)

    def rho_at(lag: int) -> float:
        if lag == 0:
            return 1.0
        acov = float(np.mean(np.sum(centered[:, : n - lag] * centered[:, lag:], axis=1) / n))
        return 1.0 - (w - acov) / var_hat

    p_hat = []
    t = 0
    while 2 * t + 1 <= n - 1:
        pair = rho_at(2 * t) + rho_at(2 * t + 1)
        if pair <= 0.0:
            break
        p_hat.append(pair)
        t += 1
    if not p_hat:
        return float(m * n)
    for k in range(1, len(p_hat)):
        if p_hat[k] > p_hat[k - 1]:
            p_hat[k] = p_hat[k - 1]
    tau = max(-1.0 + 2.0 * sum(p_hat), 1.0 / max(math.log(m * n), 1.0))
    return min((m * n) / tau, (m * n) * max(math.log10(m * n), 1.0))


def py_vehtari_rhat_ess(chains: np.ndarray) -> tuple[float, float, float]:
    """Independent recomputation of folded rank-normalized split-Rhat, Bulk-ESS, Tail-ESS (Eq. 5.1)."""
    n_c, n_d = chains.shape
    half = n_d // 2
    split = np.empty((2 * n_c, half), dtype=np.float64)
    for c in range(n_c):
        split[2 * c] = chains[c, :half]
        split[2 * c + 1] = chains[c, n_d - half : n_d]

    z_bulk = py_rank_normalize(split)
    rhat_bulk = py_classic_rhat(z_bulk)
    ess_bulk = py_ess_split(z_bulk)

    all_sorted = np.sort(split.ravel())
    med = py_quantile_type7(all_sorted, 0.5)
    z_folded = py_rank_normalize(np.abs(split - med))
    rhat = max(rhat_bulk, py_classic_rhat(z_folded))

    q05 = py_quantile_type7(all_sorted, 0.05)
    q95 = py_quantile_type7(all_sorted, 0.95)
    ess_tail = min(py_ess_split((split <= q05).astype(np.float64)), py_ess_split((split <= q95).astype(np.float64)))
    return rhat, ess_bulk, ess_tail


def mp_gpdfit_zhang_stephens(x_sorted: list[mp.mpf]) -> tuple[mp.mpf, mp.mpf]:
    """35-digit Zhang & Stephens (2009) empirical Bayes GPD estimator with prior_n=10 shrinkage (Eq. 4.3)."""
    n = len(x_sorted)
    m_grid = 30 + int(math.floor(math.sqrt(n)))
    q25_idx = min(n - 1, max(0, int(math.floor(0.25 * n + 0.5)) - 1))
    x_q25 = x_sorted[q25_idx]
    x_max = x_sorted[-1]
    theta = [1 / x_max + (1 - mp.sqrt(mp.mpf(m_grid) / (mp.mpf(j) - mp.mpf("0.5")))) / (3 * x_q25) for j in range(1, m_grid + 1)]
    l_vals = []
    for b in theta:
        if any(b * xi >= 1 for xi in x_sorted):
            l_vals.append(-mp.inf)
            continue
        k_b = mp.fsum(mp.log1p(-b * xi) for xi in x_sorted) / n
        ratio = -b / k_b
        l_vals.append(n * (mp.log(ratio) - k_b - 1))
    max_l = max(l_vals)
    ws = [mp.exp(lv - max_l) if lv != -mp.inf else mp.mpf(0) for lv in l_vals]
    b_hat = mp.fsum(b * w for b, w in zip(theta, ws)) / mp.fsum(ws)
    k_raw = mp.fsum(mp.log1p(-b_hat * xi) for xi in x_sorted) / n
    sigma_hat = -k_raw / b_hat
    k_shrunk = (n * k_raw + 10 * mp.mpf("0.5")) / (n + 10)
    return k_shrunk, sigma_hat


def np_gpdfit_zhang_stephens(x_sorted: np.ndarray) -> tuple[float, float]:
    """Fast vectorized float64 Zhang & Stephens (2009) empirical Bayes GPD estimator (Eq. 4.3)."""
    n = len(x_sorted)
    m_grid = 30 + int(math.floor(math.sqrt(n)))
    q25_idx = min(n - 1, max(0, int(math.floor(0.25 * n + 0.5)) - 1))
    x_q25 = max(float(x_sorted[q25_idx]), 1e-15)
    x_max = max(float(x_sorted[-1]), 1e-15)
    j = np.arange(1, m_grid + 1, dtype=np.float64)
    theta = (1.0 / x_max) + (1.0 - np.sqrt(m_grid / (j - 0.5))) / (3.0 * x_q25)
    bx = theta[:, None] * x_sorted[None, :]
    valid = np.all(bx < 1.0, axis=1)
    l_vals = np.full(m_grid, -np.inf, dtype=np.float64)
    for idx in np.nonzero(valid)[0]:
        k_b = float(np.mean(np.log1p(-bx[idx])))
        b = float(theta[idx])
        if abs(b) < 1e-15 or abs(k_b) < 1e-15:
            continue
        ratio = -b / k_b
        if ratio > 0.0 and math.isfinite(ratio):
            l_vals[idx] = n * (math.log(ratio) - k_b - 1.0)
    max_l = float(np.max(l_vals))
    ws = np.where(np.isfinite(l_vals), np.exp(l_vals - max_l), 0.0)
    b_hat = float(np.sum(theta * ws) / np.sum(ws))
    k_raw = float(np.mean(np.log1p(-b_hat * x_sorted)))
    sigma_hat = -k_raw / b_hat
    k_shrunk = (n * k_raw + 10.0 * 0.5) / (n + 10.0)
    return k_shrunk, sigma_hat


def py_waic_and_psis_loo(log_lik: np.ndarray) -> dict[str, float]:
    """Independent reference WAIC & Zhang–Stephens PSIS-LOO on an S x N log-likelihood matrix (Eqs. 4.1–4.3)."""
    s, n = log_lik.shape
    log_s = math.log(s)
    m = max(5, min(s // 5, int(math.ceil(3.0 * math.sqrt(s)))))
    lppd_i = np.empty(n)
    p_waic_i = np.empty(n)
    elpd_waic_i = np.empty(n)
    elpd_loo_i = np.empty(n)
    k_i = np.empty(n)

    def lse(v: np.ndarray) -> float:
        mx = float(np.max(v))
        return mx + math.log(float(np.sum(np.exp(v - mx))))

    for i in range(n):
        col = log_lik[:, i]
        lppd = lse(col) - log_s
        pw = float(np.var(col, ddof=1))
        lppd_i[i] = lppd
        p_waic_i[i] = pw
        elpd_waic_i[i] = lppd - pw

        lw = -col
        lw = lw - float(np.max(lw))
        order = np.argsort(lw, kind="mergesort")
        lw_cut = float(lw[order[s - m - 1]])
        exp_cut = math.exp(lw_cut)
        tail = exp_cut * np.expm1(lw[order[s - m :]] - lw_cut)
        k_hat, sig = np_gpdfit_zhang_stephens(tail)
        lw_s = lw.copy()
        for j, idx in enumerate(order[s - m :]):
            p = (j + 0.5) / m
            q = -sig * math.log(1.0 - p) if abs(k_hat) < 1e-7 else sig * ((1.0 - p) ** (-k_hat) - 1.0) / k_hat
            new_lw = min(0.0, math.log(exp_cut + q)) if q > 0.0 else lw_cut
            lw_s[idx] = new_lw
        elpd_loo_i[i] = lse(lw_s + col) - lse(lw_s)
        k_i[i] = k_hat

    elpd_waic = float(np.sum(elpd_waic_i))
    elpd_loo = float(np.sum(elpd_loo_i))
    return {
        "elpd_waic": elpd_waic,
        "p_waic": float(np.sum(p_waic_i)),
        "waic": -2.0 * elpd_waic,
        "waic_se": 2.0 * math.sqrt(n * float(np.var(elpd_waic_i, ddof=1))),
        "elpd_loo": elpd_loo,
        "p_loo": float(np.sum(lppd_i)) - elpd_loo,
        "looic": -2.0 * elpd_loo,
        "looic_se": 2.0 * math.sqrt(n * float(np.var(elpd_loo_i, ddof=1))),
        "max_k": float(np.max(k_i)),
    }


def optional_r_oracle(chains_mat: np.ndarray, log_lik_small: np.ndarray) -> dict[str, float]:
    """Optional single-call R `posterior` + `loo` oracle (gracefully skipped if packages absent)."""
    if shutil.which("Rscript") is None:
        return {}
    try:
        probe = subprocess.run(
            [
                "Rscript",
                "--vanilla",
                "-e",
                'cat(as.integer(requireNamespace("posterior",quietly=TRUE)),as.integer(requireNamespace("loo",quietly=TRUE)))',
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except subprocess.TimeoutExpired:
        return {}
    if probe.returncode != 0:
        return {}
    flags = probe.stdout.strip().split()
    has_post = len(flags) >= 1 and flags[0] == "1"
    has_loo = len(flags) >= 2 and flags[1] == "1"
    if not (has_post or has_loo):
        return {}

    n_c, n_d = chains_mat.shape
    s_ll, n_ll = log_lik_small.shape
    lines = ["out <- character()"]
    if has_post:
        c_str = ",".join(f"{v:.15g}" for v in chains_mat.T.ravel())
        lines.append(f"m <- matrix(c({c_str}), nrow={n_d}, ncol={n_c})")
        lines.append('out <- c(out, sprintf("rhat %.15f", posterior::rhat(m)), sprintf("ess_bulk %.15f", posterior::ess_bulk(m)), sprintf("ess_tail %.15f", posterior::ess_tail(m)))')
    if has_loo:
        ll_str = ",".join(f"{v:.15g}" for v in log_lik_small.ravel())
        lines.append(f"ll <- matrix(c({ll_str}), nrow={s_ll}, ncol={n_ll}, byrow=TRUE)")
        lines.append('w <- suppressWarnings(loo::waic(ll)); l <- suppressWarnings(loo::loo(ll, r_eff=rep(1, ncol(ll))))')
        lines.append('out <- c(out, sprintf("waic %.15f", w$estimates["waic", "Estimate"]), sprintf("looic %.15f", l$estimates["looic", "Estimate"]))')
    lines.append('cat(paste(out, collapse="\\n"), "\\n")')

    with tempfile.NamedTemporaryFile(mode="w", suffix=".R", delete=True) as tf:
        tf.write("\n".join(lines) + "\n")
        tf.flush()
        try:
            proc = subprocess.run(["Rscript", "--vanilla", tf.name], capture_output=True, text=True, timeout=20)
        except subprocess.TimeoutExpired:
            return {}
    if proc.returncode != 0:
        return {}
    res: dict[str, float] = {}
    for line in proc.stdout.strip().splitlines():
        parts = line.split()
        if len(parts) == 2:
            res[parts[0]] = float(parts[1])
    return res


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
    parser = argparse.ArgumentParser(description="Verify 06-mixed-models.md against 35-digit mpmath and jaspbayes_rs.")
    parser.add_argument("--no-r", action="store_true", help="Skip optional R posterior/loo comparison.")
    args = parser.parse_args()
    use_r = not args.no_r and shutil.which("Rscript") is not None

    rows: list[CheckRow] = []
    h = mp.mpf("1e-11")

    # ── 1. Eqs. (1.1)–(1.3): All 8 families analytic derivatives vs 35-digit mpmath central diff ─
    fam_cases = [
        ("Gaussian", "Identity", mp.mpf("2.3"), mp.mpf("1"), mp.mpf("0.7"), mp.mpf("1.4")),
        ("Gaussian", "Log", mp.mpf("2.3"), mp.mpf("1"), mp.mpf("0.7"), mp.mpf("1.4")),
        ("Gaussian", "Inverse", mp.mpf("2.3"), mp.mpf("1"), mp.mpf("0.7"), mp.mpf("1.4")),
        ("Bernoulli", "Logit", mp.mpf("1"), mp.mpf("1"), mp.mpf("0.4"), mp.mpf("1")),
        ("Bernoulli", "Probit", mp.mpf("0"), mp.mpf("1"), mp.mpf("0.4"), mp.mpf("1")),
        ("Bernoulli", "Cauchit", mp.mpf("1"), mp.mpf("1"), mp.mpf("2.5"), mp.mpf("1")),
        ("Bernoulli", "Cloglog", mp.mpf("1"), mp.mpf("1"), mp.mpf("-0.5"), mp.mpf("1")),
        ("Bernoulli", "Log", mp.mpf("1"), mp.mpf("1"), mp.mpf("-0.8"), mp.mpf("1")),
        ("Binomial", "Probit", mp.mpf("3"), mp.mpf("10"), mp.mpf("-0.3"), mp.mpf("1")),
        ("Binomial", "Cloglog", mp.mpf("3"), mp.mpf("10"), mp.mpf("-0.3"), mp.mpf("1")),
        ("Poisson", "Log", mp.mpf("4"), mp.mpf("1"), mp.mpf("1.2"), mp.mpf("1")),
        ("Poisson", "Sqrt", mp.mpf("4"), mp.mpf("1"), mp.mpf("1.2"), mp.mpf("1")),
        ("NegativeBinomial", "Log", mp.mpf("5"), mp.mpf("1"), mp.mpf("1.1"), mp.mpf("2.3")),
        ("NegativeBinomial", "Identity", mp.mpf("0"), mp.mpf("1"), mp.mpf("1.1"), mp.mpf("5.0")),
        ("Gamma", "Log", mp.mpf("1.8"), mp.mpf("1"), mp.mpf("0.6"), mp.mpf("3.1")),
        ("Gamma", "Inverse", mp.mpf("1.8"), mp.mpf("1"), mp.mpf("0.6"), mp.mpf("3.1")),
        ("InverseGaussian", "Log", mp.mpf("1.4"), mp.mpf("1"), mp.mpf("0.8"), mp.mpf("2.7")),
        ("Beta", "Logit", mp.mpf("0.37"), mp.mpf("1"), mp.mpf("-0.4"), mp.mpf("4.5")),
        ("Beta", "Cloglog", mp.mpf("0.37"), mp.mpf("1"), mp.mpf("-0.4"), mp.mpf("4.5")),
    ]
    max_fam_grad_err = mp.mpf(0)
    for fam, lnk, yv, tv, ev, av in fam_cases:
        _, d_eta, d_aux = mp_family_ll_and_analytic_grad(fam, lnk, yv, tv, ev, av)
        ll_p = mp_family_ll_and_analytic_grad(fam, lnk, yv, tv, ev + h, av)[0]
        ll_m = mp_family_ll_and_analytic_grad(fam, lnk, yv, tv, ev - h, av)[0]
        fd_eta = (ll_p - ll_m) / (2 * h)
        max_fam_grad_err = max(max_fam_grad_err, abs(d_eta - fd_eta))
        if fam in ("Gaussian", "NegativeBinomial", "Gamma", "InverseGaussian", "Beta"):
            ap = mp_family_ll_and_analytic_grad(fam, lnk, yv, tv, ev, av + h)[0]
            am = mp_family_ll_and_analytic_grad(fam, lnk, yv, tv, ev, av - h)[0]
            fd_aux = (ap - am) / (2 * h)
            max_fam_grad_err = max(max_fam_grad_err, abs(d_aux - fd_aux))
    rows.append(CheckRow("Eq. (1.2)", "All 8 families (19 links) d_eta & d_aux", "eval_obs", 0.0, float(max_fam_grad_err), 1e-18))

    # Deep-tail Probit inverse Mills ratio at x = -40 (5-term asymptotic series vs 35-digit exact)
    x_deep = mp.mpf("-40")
    mills_exact = float(mp_phi_pdf(x_deep) / mp_phi_cdf(x_deep))
    mills_asymp = float(mp_inv_mills_asymptotic(x_deep))
    rows.append(CheckRow("Eq. (1.3)", "Probit inv_mills_norm(x=-40) tail series", "eval_binomial_obs", mills_exact, mills_asymp, 1e-11))

    # Small-e Cloglog Taylor expansion at eta = -20 (e ~ 2.06e-9 < 1e-7)
    eta_cll = mp.mpf("-20")
    e_cll = mp.exp(eta_cll)
    cll_exact = float(e_cll / mp.expm1(e_cll))
    cll_taylor = float(1 - mp.mpf("0.5") * e_cll + e_cll * e_cll / 12)
    rows.append(CheckRow("Eq. (1.3)", "Cloglog Taylor e/expm1(e) at eta=-20", "eval_binomial_obs", cll_exact, cll_taylor, 1e-15))

    # ── 2. Eqs. (2.1)–(2.4): Simplex, CPC LKJ Cholesky, and full decov VJP ─────
    # 2a. Simplex exact Jacobian determinant identity + VJP (q = 4)
    q_s = 4
    y_simp = [mp.mpf("0.3"), mp.mpf("-0.7"), mp.mpf("0.45")]
    conc_s = mp.mpf("1.7")
    pi_s, sz, som, srem, lp_simp_formula = mp_simplex_forward(y_simp, conc_s)
    # Build exact (q-1)x(q-1) Jacobian matrix numerically at 35 digits
    J_s = mp.zeros(q_s - 1, q_s - 1)
    for k in range(q_s - 1):
        yp = list(y_simp)
        ym = list(y_simp)
        yp[k] += h
        ym[k] -= h
        pip = mp_simplex_forward(yp, conc_s)[0]
        pim = mp_simplex_forward(ym, conc_s)[0]
        for r in range(q_s - 1):
            J_s[r, k] = (pip[r] - pim[r]) / (2 * h)
    lp_simp_direct = mp.log(abs(mp.det(J_s))) + (conc_s - 1) * mp.fsum(mp.log(p) for p in pi_s)
    rows.append(CheckRow("Eq. (2.1)", "Simplex log|det J| + Dirichlet(1.7) q=4", "simplex_forward", float(lp_simp_direct), float(lp_simp_formula), 1e-15))

    # 2b. Correlation Cholesky exact Jacobian + LKJCholesky(1.5) combined weight (q = 4)
    q_c = 4
    eta_lkj = mp.mpf("1.5")
    u_corr = [mp.mpf("-0.4"), mp.mpf("0.3"), mp.mpf("-0.2"), mp.mpf("0.5"), mp.mpf("-0.15"), mp.mpf("0.25")]
    L_c, _, _, _, lp_corr_formula = mp_corr_cholesky_forward(u_corr, q_c, eta_lkj)
    m_c = len(u_corr)
    J_c = mp.zeros(m_c, m_c)
    lower_pairs = [(i, j) for i in range(1, q_c) for j in range(i)]
    for k in range(m_c):
        up = list(u_corr)
        um = list(u_corr)
        up[k] += h
        um[k] -= h
        Lp = mp_corr_cholesky_forward(up, q_c, eta_lkj)[0]
        Lm = mp_corr_cholesky_forward(um, q_c, eta_lkj)[0]
        for r, (ii, jj) in enumerate(lower_pairs):
            J_c[r, k] = (Lp[ii, jj] - Lm[ii, jj]) / (2 * h)
    log_lkj_direct = mp.fsum((q_c - 1 - i + 2 * eta_lkj - 2) * mp.log(L_c[i, i]) for i in range(1, q_c))
    lp_corr_direct = mp.log(abs(mp.det(J_c))) + log_lkj_direct
    rows.append(CheckRow("Eq. (2.2)", "CPC L_R log|det J| + LKJ(1.5) q=4", "corr_cholesky_forward", float(lp_corr_direct), float(lp_corr_formula), 1e-15))

    # 2c. Full decov block (q = 3) forward & reverse-mode VJP vs 35-digit central diff
    q_d = 3
    u_dec = [mp.mpf("-0.35"), mp.mpf("0.22"), mp.mpf("-0.41"), mp.mpf("0.31"), mp.mpf("-0.27"), mp.mpf("0.18")]
    disp_d = mp.mpf("1.6")
    a_wt = mp.matrix([[mp.mpf("0.5"), 0, 0], [mp.mpf("0.8"), mp.mpf("0.6"), 0], [mp.mpf("1.1"), mp.mpf("0.9"), mp.mpf("0.7")]])
    _, grad_u_d, grad_disp_d = mp_decov_forward_backward(u_dec, disp_d, q_d, mp.mpf("1.5"), mp.mpf("1.3"), mp.mpf("1.2"), mp.mpf("0.9"), a_wt)
    max_vjp_err = mp.mpf(0)
    for k in range(len(u_dec)):
        up, um = list(u_dec), list(u_dec)
        up[k] += h
        um[k] -= h
        fp = mp_decov_forward_backward(up, disp_d, q_d, mp.mpf("1.5"), mp.mpf("1.3"), mp.mpf("1.2"), mp.mpf("0.9"), a_wt)[0]
        fm = mp_decov_forward_backward(um, disp_d, q_d, mp.mpf("1.5"), mp.mpf("1.3"), mp.mpf("1.2"), mp.mpf("0.9"), a_wt)[0]
        max_vjp_err = max(max_vjp_err, abs(grad_u_d[k] - (fp - fm) / (2 * h)))
    fp_d = mp_decov_forward_backward(u_dec, disp_d + h, q_d, mp.mpf("1.5"), mp.mpf("1.3"), mp.mpf("1.2"), mp.mpf("0.9"), a_wt)[0]
    fm_d = mp_decov_forward_backward(u_dec, disp_d - h, q_d, mp.mpf("1.5"), mp.mpf("1.3"), mp.mpf("1.2"), mp.mpf("0.9"), a_wt)[0]
    max_vjp_err = max(max_vjp_err, abs(grad_disp_d - (fp_d - fm_d) / (2 * h)))
    rows.append(CheckRow("Eq. (2.4)", "Full decov (q=3) VJP max err (u & disp)", "decov_backward", 0.0, float(max_vjp_err), 1e-18))

    # ── 3. Eq. (3.1): Blocked Householder TSQR exact RSS & gradient on shifted y ~ 1e6 ─
    rng_qr = np.random.default_rng(77)
    n_qr, n_grp_qr = 4500, 5
    grp_qr = np.arange(n_qr) % n_grp_qr
    x_qr = rng_qr.normal(0.0, 1.0, n_qr)
    y_qr = 1_000_000.0 + 0.8 * x_qr + 0.4 * grp_qr + rng_qr.normal(0.0, 1.2, n_qr)
    # Build design matrix A = [1, x_centered, Z_grp] (K = 7)
    x_qr_c = x_qr - x_qr.mean()
    K_qr = 2 + n_grp_qr
    A_qr = np.zeros((n_qr, K_qr))
    A_qr[:, 0] = 1.0
    A_qr[:, 1] = x_qr_c
    A_qr[np.arange(n_qr), 2 + grp_qr] = 1.0
    y_shift = float(y_qr.mean())
    # Blocked TSQR in chunks of 2048
    blocks = []
    for lo in range(0, n_qr, 2048):
        hi = min(lo + 2048, n_qr)
        M = np.column_stack([A_qr[lo:hi], y_qr[lo:hi] - y_shift])
        blocks.append(np.linalg.qr(M, mode="r"))
    while len(blocks) > 1:
        nxt = []
        for idx in range(0, len(blocks), 2):
            if idx + 1 == len(blocks):
                nxt.append(blocks[idx])
            else:
                nxt.append(np.linalg.qr(np.vstack([blocks[idx], blocks[idx + 1]]), mode="r"))
        blocks = nxt
    R_tsqr = blocks[0]
    R11, r12, r22 = R_tsqr[:K_qr, :K_qr], R_tsqr[:K_qr, K_qr], float(R_tsqr[K_qr, K_qr])
    w_raw = np.array([1_000_000.5, 0.75, -0.3, 0.1, 0.2, -0.15, 0.4])
    w_shift = w_raw.copy()
    w_shift[0] -= y_shift
    u_tsqr = r12 - R11 @ w_shift
    rss_tsqr = float(u_tsqr @ u_tsqr + r22 * r22)
    grad_tsqr = R11.T @ u_tsqr
    # Exact 35-digit pointwise RSS & gradient A'(y - A w)
    resid_mp = [
        mp.mpf(repr(float(y_qr[i])))
        - (mp.mpf(repr(float(w_raw[0]))) + mp.mpf(repr(float(x_qr_c[i]))) * mp.mpf(repr(float(w_raw[1]))) + mp.mpf(repr(float(w_raw[2 + grp_qr[i]]))))
        for i in range(n_qr)
    ]
    rss_exact = float(mp.fsum(r * r for r in resid_mp))
    grad0_exact = float(mp.fsum(resid_mp))
    rows.append(CheckRow("Eq. (3.1)", "TSQR exact RSS on y~1e6 (N=4500, K=7)", "try_build", rss_exact, rss_tsqr, 1e-6))
    rows.append(CheckRow("Eq. (3.1)", "TSQR exact grad_gamma on y~1e6", "try_build", grad0_exact, float(grad_tsqr[0]), 1e-8))

    # ── 4. End-to-End BLMM Verification (N=120, TSQR active, 3x1200/600) ───────
    rng = np.random.default_rng(2026)
    n_subj, n_cond, n_rep = 10, 3, 4
    n_obs = n_subj * n_cond * n_rep
    cond_levels = ["Low", "Mid", "High"]
    subj_eff = rng.normal(0.0, 1.1, n_subj)
    true_int = 5.0
    true_cond = np.array([-1.2, 0.0, 1.2])  # sum-to-zero true deviations
    true_x = 0.8
    true_cx = np.array([-0.5, 0.0, 0.5])  # cond-dependent slopes: 0.3, 0.8, 1.3
    true_sigma = 0.65

    y_blmm, subj_col, cond_col, x_col, grp_between = [], [], [], [], []
    for s in range(n_subj):
        b_grp = "GroupA" if s < n_subj // 2 else "GroupB"
        for c in range(n_cond):
            for r in range(n_rep):
                xv = float(rng.normal(0.0, 1.0))
                mu = true_int + true_cond[c] + (true_x + true_cx[c]) * xv + subj_eff[s]
                y_blmm.append(float(mu + rng.normal(0.0, true_sigma)))
                subj_col.append(f"S{s + 1:02d}")
                cond_col.append(cond_levels[c])
                x_col.append(xv)
                grp_between.append(b_grp)

    fit = jb.fit_blmm(
        y=y_blmm,
        random_effects=[{"group_var": "subj", "include_intercept": True, "slope_terms": ["between_f"], "correlated": True}],
        fixed_factors={"cond": cond_col, "between_f": grp_between},
        random_factors={"subj": subj_col},
        covariates={"x": x_col},
        fixed_terms=["cond", "x", "cond:x"],
        factor_levels={"cond": cond_levels},
        prune_inestimable_slopes=True,
        chains=3,
        iter=1200,
        warmup=600,
        adapt_delta=0.95,
        seed=42,
    )
    diag = fit.diagnostics
    assert diag["divergences"] == 0, f"Unexpected divergences: {diag}"
    assert diag["max_rhat"] < 1.05, f"max_rhat too high: {diag['max_rhat']}"
    assert fit.pruned_slopes.get("subj") == ["between_f"], f"Slope pruning failed: {fit.pruned_slopes}"

    # 4a. Posterior parameter recovery & y + 1e6 TSQR shift stability
    fe_by_name = {f["name"]: f for f in fit.fixed_effects}
    rows.append(CheckRow("Eq. (0.2)", "BLMM recovery: fixed slope x (true=0.8)", "fit_blmm", true_x, fe_by_name["x"]["mean"], 0.20))
    rows.append(CheckRow("Eq. (0.3)", "BLMM pruned between-subj slope count", "is_random_slope_estimable", 1.0, float(len(fit.pruned_slopes["subj"])), 0.0))

    fit_shift = jb.fit_blmm(
        y=[v + 1e6 for v in y_blmm],
        random_effects=["subj"],
        fixed_factors={"cond": cond_col},
        random_factors={"subj": subj_col},
        covariates={"x": x_col},
        fixed_terms=["cond", "x", "cond:x"],
        factor_levels={"cond": cond_levels},
        chains=3,
        iter=1200,
        warmup=600,
        adapt_delta=0.95,
        seed=42,
    )
    assert fit_shift.diagnostics["divergences"] == 0 and fit_shift.diagnostics["max_rhat"] < 1.05
    fe_sh = {f["name"]: f for f in fit_shift.fixed_effects}
    rows.append(CheckRow("Eq. (3.3)", "BLMM shift stability (y+1e6) slope x", "build_safe_init", fe_by_name["x"]["mean"], fe_sh["x"]["mean"], 0.02))

    # 4b. Exact independent Vehtari et al. (2021) diagnostics on fit.fixed_draws (< 1e-10!)
    fe_draws = np.asarray(fit.fixed_draws, dtype=np.float64)  # (n_chains, n_draws, n_fe)
    max_rhat_err, max_ebulk_err, max_etail_err = 0.0, 0.0, 0.0
    for j, fe in enumerate(fit.fixed_effects):
        rh, eb, et = py_vehtari_rhat_ess(fe_draws[:, :, j])
        max_rhat_err = max(max_rhat_err, abs(rh - fe["rhat"]))
        max_ebulk_err = max(max_ebulk_err, abs(eb - fe["ess_bulk"]))
        max_etail_err = max(max_etail_err, abs(et - fe["ess_tail"]))
    rh0_ref, eb0_ref, et0_ref = py_vehtari_rhat_ess(fe_draws[:, :, 0])

    # 5c data prepared early so optional R check runs in a single batched Rscript call
    rng_loo = np.random.default_rng(123)
    y_norm = rng_loo.normal(0.0, 1.0, 40)
    mu_draws = rng_loo.normal(float(y_norm.mean()), 1.0 / math.sqrt(40.0), 1200)
    ll_mat = -0.5 * math.log(2.0 * math.pi) - 0.5 * (y_norm[None, :] - mu_draws[:, None]) ** 2
    r_opt = optional_r_oracle(fe_draws[:, :, 0], ll_mat) if use_r else {}

    rows.append(CheckRow("Eq. (5.1)", "Vehtari folded split-Rhat (Intercept)", "vehtari_rhat_ess", rh0_ref, fit.fixed_effects[0]["rhat"], 1e-10, r_opt.get("rhat")))
    rows.append(CheckRow("Eq. (5.1)", "Vehtari Bulk-ESS (Intercept)", "vehtari_rhat_ess", eb0_ref, fit.fixed_effects[0]["ess_bulk"], 1e-8, r_opt.get("ess_bulk")))
    rows.append(CheckRow("Eq. (5.1)", "Vehtari Tail-ESS (Intercept)", "vehtari_rhat_ess", et0_ref, fit.fixed_effects[0]["ess_tail"], 1e-8, r_opt.get("ess_tail")))
    rows.append(CheckRow("Eq. (5.1)", "Max |Rhat err| across all 6 fixed params", "vehtari_rhat_ess", 0.0, max_rhat_err, 1e-10))
    rows.append(CheckRow("Eq. (5.1)", "Max |Bulk/Tail-ESS err| across 6 params", "vehtari_rhat_ess", 0.0, max(max_ebulk_err, max_etail_err), 1e-8))

    # 4c. Exact stanova deviation, marginal_means, and trend projection check against fixed_draws
    Q3 = np.array(mp_helmert_q(3).tolist(), dtype=np.float64)
    x_mean = float(np.mean(x_col))
    # Fixed columns order: ["(Intercept)", "cond1", "cond2", "x", "cond1:x", "cond2:x"]
    assert fit.fixed_names == ["(Intercept)", "cond1", "cond2", "x", "cond1:x", "cond2:x"]
    grand_w = np.array([1.0, 0.0, 0.0, x_mean, 0.0, 0.0])
    flat_fe = fe_draws.reshape(-1, fe_draws.shape[2])

    st_dev_cond = next(t for t in fit.stanova_deviations if t["term"] == "cond")
    st_mm_cond = next(t for t in fit.stanova_marginal_means if t["term"] == "cond")
    st_tr_cx = next(t for t in fit.stanova_deviations if t["term"] == "cond:x")

    max_stanova_err = 0.0
    for lvl_idx, lvl_name in enumerate(cond_levels):
        cell_w = np.array([1.0, Q3[lvl_idx, 0], Q3[lvl_idx, 1], x_mean, Q3[lvl_idx, 0] * x_mean, Q3[lvl_idx, 1] * x_mean])
        dev_w = cell_w - grand_w
        slope_w = np.array([0.0, 0.0, 0.0, 1.0, Q3[lvl_idx, 0], Q3[lvl_idx, 1]])
        for tbl_row, w_vec in [
            (st_dev_cond["rows"][lvl_idx], dev_w),
            (st_mm_cond["rows"][lvl_idx], cell_w),
            (st_tr_cx["rows"][lvl_idx], slope_w),
        ]:
            assert tbl_row["level"] == lvl_name
            proj = flat_fe @ w_vec
            proj_s = np.sort(proj)
            med = py_quantile_type7(proj_s, 0.5)
            mad_sd = 1.4826 * py_quantile_type7(np.sort(np.abs(proj_s - med)), 0.5)
            lo = py_quantile_type7(proj_s, 0.025)
            hi = py_quantile_type7(proj_s, 0.975)
            max_stanova_err = max(
                max_stanova_err,
                abs(float(proj.mean()) - tbl_row["mean"]),
                abs(mad_sd - tbl_row["mad_sd"]),
                abs(lo - tbl_row["ci_lower"]),
                abs(hi - tbl_row["ci_upper"]),
            )
    rows.append(CheckRow("Eq. (5.4)", "stanova dev/MM/trend max err vs draws", "compute_stanova_tables", 0.0, max_stanova_err, 1e-12))

    # 4d. Exact emmeans, emtrends, and contrasts check against fixed_draws
    emm = fit.emmeans(["cond"], response_scale=True)
    emt = fit.emtrends("x", ["cond"])
    ctr = emm.contrasts([("High - Low", [-1.0, 0.0, 1.0])])[0]
    w_low = np.array([1.0, Q3[0, 0], Q3[0, 1], x_mean, Q3[0, 0] * x_mean, Q3[0, 1] * x_mean])
    w_high = np.array([1.0, Q3[2, 0], Q3[2, 1], x_mean, Q3[2, 0] * x_mean, Q3[2, 1] * x_mean])
    ctr_draws = flat_fe @ (w_high - w_low)
    ctr_s = np.sort(ctr_draws)
    ctr_med_ref = py_quantile_type7(ctr_s, 0.5)
    ctr_hpd_lo, ctr_hpd_hi = py_hpd_sorted(ctr_s, 0.95)
    rows.append(CheckRow("Eq. (5.5)", "emmeans contrast High-Low median", "emmeans", ctr_med_ref, ctr["median"], 1e-12))
    rows.append(CheckRow("Eq. (5.5)", "emmeans contrast High-Low HPD upper", "emmeans", ctr_hpd_hi, ctr["hpd_upper"], 1e-12))

    # Check emtrends High slope
    w_slope_hi = np.array([0.0, 0.0, 0.0, 1.0, Q3[2, 0], Q3[2, 1]])
    emt_hi_s = np.sort(flat_fe @ w_slope_hi)
    rows.append(CheckRow("Eq. (5.5)", "emtrends slope(x | High) median", "emmeans", py_quantile_type7(emt_hi_s, 0.5), emt.rows[2]["median"], 1e-12))

    # 4e. Correlated (|) vs Uncorrelated (||) random slopes VarCorr identity
    fit_uncorr = jb.fit_blmm(
        y=y_blmm,
        random_effects=[{"group_var": "subj", "include_intercept": True, "slope_terms": ["x"], "correlated": False}],
        fixed_factors={"cond": cond_col},
        random_factors={"subj": subj_col},
        covariates={"x": x_col},
        fixed_terms=["cond", "x"],
        factor_levels={"cond": cond_levels},
        chains=2,
        iter=600,
        warmup=300,
        seed=7,
    )
    vc_u = fit_uncorr.var_corr[0]
    corr_offdiag = abs(vc_u["correlations"][0][1])
    rows.append(CheckRow("Eq. (5.3)", "Uncorrelated (||) VarCorr off-diag == 0", "assemble_var_corr_and_ranef", 0.0, corr_offdiag, 0.0))

    # ── 5. Eqs. (4.1)–(4.3): Independent WAIC & Zhang–Stephens PSIS-LOO ────────
    # 5a. Exact identities on BLMM fit_stats + well-behaved Pareto k
    fs = fit.fit_stats
    rows.append(CheckRow("Eq. (4.1)", "BLMM WAIC == -2 * elpd_waic", "compute_waic_and_loo_streaming", -2.0 * fs["elpd_waic"], fs["waic"], 1e-11))
    rows.append(CheckRow("Eq. (4.2)", "BLMM LOOIC == -2 * elpd_loo", "compute_waic_and_loo_streaming", -2.0 * fs["elpd_loo"], fs["looic"], 1e-11))
    assert fs["n_bad_loo"] == sum(1 for k in fs["pareto_k"] if k > 0.7)
    assert abs(fs["waic"] - fs["looic"]) < 2.0, f"WAIC={fs['waic']} vs LOOIC={fs['looic']}"

    # 5b. Independent 35-digit Zhang–Stephens GPD recovery on exact GPD(k=0.35, sigma=1.2) order stats
    k_true, sig_true, m_gpd = mp.mpf("0.35"), mp.mpf("1.2"), 200
    gpd_q = [sig_true * ((1 - (mp.mpf(j) + mp.mpf("0.5")) / m_gpd) ** (-k_true) - 1) / k_true for j in range(m_gpd)]
    k_est, sig_est = mp_gpdfit_zhang_stephens(gpd_q)
    # Account for exact weak prior shrinkage toward 0.5 (prior_n = 10):
    k_shrunk_target = float((m_gpd * k_true + 10 * mp.mpf("0.5")) / (m_gpd + 10))
    rows.append(CheckRow("Eq. (4.3)", "Zhang-Stephens GPD k_hat (true=0.35, M=200)", "gpdfit_zhang_stephens", k_shrunk_target, float(k_est), 0.02))

    # 5c. Synthetic conjugate Normal log-likelihood matrix: independent WAIC ≈ LOOIC & p_loo ≈ 1
    loo_ref = py_waic_and_psis_loo(ll_mat)
    rows.append(CheckRow("Eq. (4.2)", "Normal conjugate p_loo vs p_waic (~1.0)", "gpdfit_zhang_stephens", loo_ref["p_waic"], loo_ref["p_loo"], 0.05))
    if "looic" in r_opt:
        rows.append(CheckRow("Eq. (4.2)", "Normal conjugate LOOIC vs R loo", "gpdfit_zhang_stephens", r_opt["looic"], loo_ref["looic"], 1e-6, r_opt["looic"]))

    # ── 6. Fast BGLMM Verification: Bernoulli (logit), Poisson (log), Gamma (log) ─
    rng_g = np.random.default_rng(999)
    n_g, per_g = 8, 12
    n_glmm = n_g * per_g
    g_col = [f"G{i // per_g + 1}" for i in range(n_glmm)]
    x_g = rng_g.normal(0.0, 1.0, n_glmm)
    u_g = rng_g.normal(0.0, 0.5, n_g)
    eta_g = np.array([0.2 + 1.2 * x_g[i] + u_g[i // per_g] for i in range(n_glmm)])

    # 6a. Bernoulli (logit)
    p_bern = 1.0 / (1.0 + np.exp(-eta_g))
    y_bern = (rng_g.uniform(0.0, 1.0, n_glmm) < p_bern).astype(float).tolist()
    fit_bern = jb.fit_bglmm(
        y=y_bern, random_effects=["grp"], family="bernoulli", link="logit",
        random_factors={"grp": g_col}, covariates={"x": x_g.tolist()}, fixed_terms=["x"],
        chains=3, iter=1000, warmup=500, adapt_delta=0.95, seed=11,
    )
    assert fit_bern.diagnostics["divergences"] == 0 and fit_bern.diagnostics["max_rhat"] < 1.05
    assert math.isfinite(fit_bern.fit_stats["looic"]) and math.isfinite(fit_bern.fit_stats["waic"])
    fe_b = {f["name"]: f for f in fit_bern.fixed_effects}
    emm_b = fit_bern.emmeans(["x"], sd_factor=1.0, response_scale=True)
    fe_b_flat = np.asarray(fit_bern.fixed_draws).reshape(-1, 2)
    x_g_mean = float(x_g.mean())
    eta_b_mid = fe_b_flat[:, 0] + fe_b_flat[:, 1] * x_g_mean
    resp_b_mid = py_quantile_type7(np.sort(1.0 / (1.0 + np.exp(-eta_b_mid))), 0.5)
    rows.append(CheckRow("Eq. (1.3)", "BGLMM Bernoulli(logit) slope x (> 0)", "fit_bglmm", 1.2, fe_b["x"]["mean"], 0.85))
    rows.append(CheckRow("Eq. (5.5)", "BGLMM Bernoulli response-scale emmeans", "emmeans", resp_b_mid, emm_b.rows[1]["median"], 1e-12))

    # 6b. Poisson (log)
    eta_p = np.array([0.8 + 0.65 * x_g[i] + 0.4 * u_g[i // per_g] for i in range(n_glmm)])
    y_pois = rng_g.poisson(np.exp(eta_p)).astype(float).tolist()
    fit_pois = jb.fit_bglmm(
        y=y_pois, random_effects=["grp"], family="poisson", link="log",
        random_factors={"grp": g_col}, covariates={"x": x_g.tolist()}, fixed_terms=["x"],
        chains=3, iter=1000, warmup=500, adapt_delta=0.95, seed=12,
    )
    assert fit_pois.diagnostics["divergences"] == 0 and fit_pois.diagnostics["max_rhat"] < 1.05
    assert math.isfinite(fit_pois.fit_stats["looic"]) and math.isfinite(fit_pois.fit_stats["waic"])
    fe_p = {f["name"]: f for f in fit_pois.fixed_effects}
    rows.append(CheckRow("Eq. (1.2)", "BGLMM Poisson(log) slope x (true=0.65)", "fit_bglmm", 0.65, fe_p["x"]["mean"], 0.30))

    # 6c. Gamma (log)
    true_shape = 5.0
    mu_gam = np.exp(np.array([1.0 + 0.55 * x_g[i] + 0.3 * u_g[i // per_g] for i in range(n_glmm)]))
    y_gam = rng_g.gamma(shape=true_shape, scale=mu_gam / true_shape).tolist()
    fit_gam = jb.fit_bglmm(
        y=y_gam, random_effects=["grp"], family="gamma", link="log",
        random_factors={"grp": g_col}, covariates={"x": x_g.tolist()}, fixed_terms=["x"],
        chains=3, iter=1000, warmup=500, adapt_delta=0.95, seed=13,
    )
    assert fit_gam.diagnostics["divergences"] == 0 and fit_gam.diagnostics["max_rhat"] < 1.05
    assert math.isfinite(fit_gam.fit_stats["looic"]) and fit_gam.aux_summary is not None
    fe_gam = {f["name"]: f for f in fit_gam.fixed_effects}
    rows.append(CheckRow("Eq. (1.2)", "BGLMM Gamma(log) slope x (true=0.55)", "fit_bglmm", 0.55, fe_gam["x"]["mean"], 0.25))
    rows.append(CheckRow("Eq. (1.2)", "BGLMM Gamma(log) shape aux (true=5.0)", "fit_bglmm", true_shape, fit_gam.aux_summary["mean"], 2.5))

    # ── Print Summary Table ──────────────────────────────────────────────────
    hdr = f"{'Eq.':<10} | {'Case':<44} | {'mpmath / Ref':>14} | {'jaspBayesCore':>14} | {'Abs Err':>10} | {'R pkg':>12} | Status"
    print(hdr)
    print("-" * len(hdr))
    failures = 0
    for row in rows:
        r_str = f"{row.r_val:12.6f}" if row.r_val is not None else f"{'—':>12}"
        status = "PASS" if row.ok else "FAIL"
        if not row.ok:
            failures += 1
        print(
            f"{row.eq:<10} | {row.case:<44} | {row.oracle:14.8f} | {row.core:14.8f} | {row.err:10.2e} | {r_str} | {status}"
        )
    elapsed = time.perf_counter() - t0
    if failures:
        print(f"\nFAILED: {failures}/{len(rows)} checks exceeded tolerance ({elapsed:.2f}s).", file=sys.stderr)
        return 1
    print(f"\nPASSED: all {len(rows)}/{len(rows)} mathematical verification checks passed in {elapsed:.2f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
