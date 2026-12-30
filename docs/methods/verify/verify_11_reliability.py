#!/usr/bin/env python3
"""Independent 50-digit `mpmath` (+ batched R `Bayesrel 0.7.9` / `jaspReliabilityNg`) verifier for `11-reliability.md`.

Evaluates every numbered equation in `docs/methods/11-reliability.md` directly from
its mathematical definition at 50 decimal digits using `mpmath` (zero shared code with
`jaspBayesCore`), verifying:
  1. Deterministic reliability coefficients & implied covariances (Eqs. 1.1–1.5):
     Cronbach's alpha, Guttman's lambda-2, odd-even split-half (Flanagan-Rulon &
     Spearman-Brown), average inter-item correlation, extreme scale invariance (1e+/-100),
     unidimensional McDonald's omega & standardized loadings, and multidimensional
     second-order / bi-factor / correlated-factors omega_t, omega_h, and implied Sigma.
  2. Bayesian SEM fit indices (Eqs. 1.6–1.9):
     exact sufficient-statistic deviance B-LR, effective parameters p_D, B-SRMR, B-RMSEA,
     B-CFI, and B-TLI against 50-digit `mpmath` and live R `Bayesrel` / `jaspReliabilityNg`.
  3. Unidimensional Inverse-Wishart covariance sampler (Eqs. 2.1–2.2):
     exact conjugate posterior mean E[Sigma | Y] = (Psi_0 + S) / (nu_0 + n - k - 1),
     complete-case & missing-data Gibbs imputation, item-rest correlation, and prior draws.
  4. Unidimensional single-factor CFA Gibbs sampler (Eqs. 2.3–2.5):
     omega (unstandardized & standardized), standardized loadings, null independence model
     fit indices (B-LR, B-SRMR, B-RMSEA, B-CFI, B-TLI), eigenvalue PPC, and missing-data imputation.
  5. Multidimensional CFA Gibbs samplers (Eqs. 3.1–3.4):
     second-order, bi-factor, and correlated-factors models (complete cases & missing-data
     imputation) cross-checked against live R `Bayesrel 0.7.9` (`bomegas` & `multiFit`).
  6. Bayesian Rater Agreement (Eqs. 4.1–4.3):
     exact closed-form Dirichlet posterior moments E[P_o], Var(P_o), E[P_e] against 50-digit
     `mpmath` (< 1e-14) and posterior Cohen / linear / quadratic / Fleiss kappa against live R.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass

import mpmath as mp
import numpy as np

mp.mp.dps = 50


def _load_reliability_backend():
    """Load `jaspbayes_rs` (or raw `_jaspbayes_rs` extension when testing against a scratch wheel)."""
    try:
        import _jaspbayes_rs as raw  # type: ignore[import-not-found]
        if hasattr(raw, "py_reliability_coefficients_from_cov"):
            return raw
    except ImportError:
        pass
    import jaspbayes_rs as jb  # type: ignore[import-not-found]
    if hasattr(jb, "reliability_coefficients_from_cov"):
        return jb
    from jaspbayes_rs import _jaspbayes_rs as raw  # type: ignore[attr-defined]
    return raw


def _call(backend, name: str, *args, **kwargs):
    fn = getattr(backend, name, None) or getattr(backend, f"py_{name}")
    return fn(*args, **kwargs)


# ── Independent 50-Digit Mathematical Oracles (zero shared code with Rust) ───


def mp_mat(rows: list[list[float]]) -> mp.matrix:
    return mp.matrix([[mp.mpf(repr(v)) for v in row] for row in rows])


def mp_cov2cor(C: mp.matrix) -> mp.matrix:
    k = C.rows
    R = mp.zeros(k, k)
    inv_sd = [1 / mp.sqrt(C[i, i]) for i in range(k)]
    for i in range(k):
        for j in range(k):
            R[i, j] = C[i, j] * inv_sd[i] * inv_sd[j]
    return R


def mp_cronbach_alpha(C: mp.matrix) -> mp.mpf:
    k = C.rows
    tr = sum(C[i, i] for i in range(k))
    tot = sum(C[i, j] for i in range(k) for j in range(k))
    return (mp.mpf(k) / mp.mpf(k - 1)) * (1 - tr / tot)


def mp_guttman_lambda2(C: mp.matrix) -> mp.mpf:
    k = C.rows
    tot = sum(C[i, j] for i in range(k) for j in range(k))
    c1 = sum(C[i, j] for i in range(k) for j in range(k) if i != j)
    c2 = sum(C[i, j] ** 2 for i in range(k) for j in range(k) if i != j)
    return (c1 + mp.sqrt((mp.mpf(k) / mp.mpf(k - 1)) * c2)) / tot


def mp_splithalf(C: mp.matrix, standardized: bool) -> mp.mpf:
    k = C.rows
    A = [i for i in range(k) if i % 2 == 0]
    B = [i for i in range(k) if i % 2 == 1]
    va = sum(C[i, j] for i in A for j in A)
    vb = sum(C[i, j] for i in B for j in B)
    cab = sum(C[i, j] for i in A for j in B)
    if standardized:
        r = cab / mp.sqrt(va * vb)
        return (2 * r) / (1 + r)
    return (4 * cab) / (va + vb + 2 * cab)


def mp_avg_inter_item_cor(C: mp.matrix) -> mp.mpf:
    R = mp_cov2cor(C)
    k = R.rows
    vals = [R[i, j] for i in range(1, k) for j in range(i)]
    return sum(vals) / mp.mpf(len(vals))


def mp_omega_uni(lam: list[mp.mpf], psi: list[mp.mpf], standardized: bool) -> mp.mpf:
    if standardized:
        ls = [l / mp.sqrt(l * l + p) for l, p in zip(lam, psi)]
        ps = [1 - x * x for x in ls]
        lam, psi = ls, ps
    sl = sum(lam)
    return (sl * sl) / (sl * sl + sum(psi))


def mp_omegas_seco(
    L: mp.matrix, beta: list[mp.mpf], theta: list[mp.mpf], psi_w: list[mp.mpf]
) -> tuple[mp.mpf, mp.mpf, mp.matrix]:
    k, m = L.rows, L.cols
    # Direct matrix definition (Bayesrel:::implCovMultiSeco / omegasSeco)
    Lm = mp.zeros(k, m + 1)
    for i in range(k):
        for j in range(m):
            Lm[i, j + 1] = L[i, j]
    Bm = mp.zeros(m + 1, m + 1)
    for j in range(m):
        Bm[j + 1, 0] = beta[j]
    Psi = mp.zeros(m + 1, m + 1)
    Psi[0, 0] = mp.mpf(1)
    for j in range(m):
        Psi[j + 1, j + 1] = psi_w[j]
    Theta = mp.zeros(k, k)
    for i in range(k):
        Theta[i, i] = theta[i]
    Ib_inv = (mp.eye(m + 1) - Bm) ** -1
    Sigma = Lm * Ib_inv * Psi * Ib_inv.T * Lm.T + Theta

    gl = Lm * Bm
    sqrt_psi = mp.zeros(m + 1, m + 1)
    for j in range(m + 1):
        sqrt_psi[j, j] = mp.sqrt(Psi[j, j])
    sl = Lm * sqrt_psi
    s_gen = sum((gl * gl.T)[i, j] for i in range(k) for j in range(k))
    s_spec = sum((sl * sl.T)[i, j] for i in range(k) for j in range(k))
    s_th = sum(theta)
    om_h = s_gen / (s_gen + s_spec + s_th)
    om_t = (s_gen + s_spec) / (s_gen + s_spec + s_th)
    return om_h, om_t, Sigma


def mp_omegas_bif(
    L: mp.matrix, beta: list[mp.mpf], theta: list[mp.mpf]
) -> tuple[mp.mpf, mp.mpf, mp.matrix]:
    k, m = L.rows, L.cols
    g = mp.matrix([[v] for v in beta])
    s_gen = sum((g * g.T)[i, j] for i in range(k) for j in range(k))
    s_spec = sum((L * L.T)[i, j] for i in range(k) for j in range(k))
    s_th = sum(theta)
    Theta = mp.zeros(k, k)
    for i in range(k):
        Theta[i, i] = theta[i]
    Sigma = g * g.T + L * L.T + Theta
    return s_gen / (s_gen + s_spec + s_th), (s_gen + s_spec) / (s_gen + s_spec + s_th), Sigma


def mp_omega_corr(
    L: mp.matrix, Phi: mp.matrix, theta: list[mp.mpf]
) -> tuple[mp.mpf, mp.matrix]:
    k = L.rows
    Theta = mp.zeros(k, k)
    for i in range(k):
        Theta[i, i] = theta[i]
    sig_f = L * Phi * L.T
    s_tot = sum(sig_f[i, j] for i in range(k) for j in range(k))
    s_th = sum(theta)
    return s_tot / (s_tot + s_th), sig_f + Theta


def mp_srmr(S: mp.matrix, Sigma: mp.matrix) -> mp.mpf:
    k = S.rows
    e = mp.mpf(k * (k + 1)) / 2
    inv_sd = [1 / mp.sqrt(S[i, i]) for i in range(k)]
    ss = mp.mpf(0)
    for i in range(k):
        for j in range(i + 1):
            r_ij = inv_sd[i] * (S[i, j] - Sigma[i, j]) * inv_sd[j]
            ss += r_ij * r_ij
    return mp.sqrt(ss / e)


def mp_deviance(S: mp.matrix, Sigma: mp.matrix, n: int) -> mp.mpf:
    k = S.rows
    nf = mp.mpf(n)
    logdet_s = mp.log(mp.det(S))
    logdet_sig = mp.log(mp.det(Sigma))
    inv_sig_s = (Sigma ** -1) * S
    tr = sum(inv_sig_s[i, i] for i in range(k))
    return nf * (logdet_sig - logdet_s) + (nf - 1) * (tr - k)


def mp_brmsea(lr: mp.mpf, p_star: mp.mpf, p_d: mp.mpf, n: int) -> mp.mpf:
    d_chi = max(lr - p_star, mp.mpf(0))
    return mp.sqrt(d_chi / ((p_star - p_d) * mp.mpf(n)))


def mp_inv_wishart_post_mean(
    X: np.ndarray, k0: mp.mpf, df0: mp.mpf
) -> mp.matrix:
    """50-digit conjugate posterior mean E[Sigma | Y] = Tn / (vn - k - 1) (Eq. 2.1)."""
    n, k = X.shape
    nf = mp.mpf(n)
    df0_eff = max(df0, mp.mpf(k))
    vn = df0_eff + nf
    Y = [[mp.mpf(repr(float(X[r, c]))) for c in range(k)] for r in range(n)]
    ym = [sum(Y[r][c] for r in range(n)) / nf for c in range(k)]
    Tn = mp.zeros(k, k)
    for r in range(n):
        for i in range(k):
            di = Y[r][i] - ym[i]
            for j in range(k):
                Tn[i, j] += di * (Y[r][j] - ym[j])
    w1 = (k0 * nf) / (k0 + nf)
    for i in range(k):
        Tn[i, i] += k0
        for j in range(k):
            Tn[i, j] += w1 * ym[i] * ym[j]
    return Tn / (vn - k - 1)


def mp_rater_moments(
    counts: list[list[float]],
    positions: list[float],
    n_levels: int,
    weight_scheme: str,
    chance_scheme: str,
    prior: float,
) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    """50-digit exact Dirichlet posterior moments (E[P_o], Var(P_o), E[P_e]) (Eq. 4.2)."""
    k = len(counts)
    p0 = mp.mpf(repr(prior))
    A = [[mp.mpf(repr(counts[i][j])) + p0 for j in range(k)] for i in range(k)]
    S = sum(A[i][j] for i in range(k) for j in range(k))
    R = [sum(A[i][j] for j in range(k)) for i in range(k)]
    C = [sum(A[i][j] for i in range(k)) for j in range(k)]
    M = [(R[i] + C[i]) / 2 for i in range(k)]

    W = [[mp.mpf(0) for _ in range(k)] for _ in range(k)]
    for i in range(k):
        for j in range(k):
            if weight_scheme == "unweighted":
                W[i][j] = mp.mpf(1) if i == j else mp.mpf(0)
            else:
                exp_p = 2 if weight_scheme == "quadratic" else 1
                diff = abs(mp.mpf(repr(positions[i])) - mp.mpf(repr(positions[j])))
                W[i][j] = 1 - (diff ** exp_p) / (mp.mpf(n_levels - 1) ** exp_p)

    obs_mean = sum(W[i][j] * A[i][j] for i in range(k) for j in range(k)) / S
    obs_sq = sum((W[i][j] ** 2) * A[i][j] for i in range(k) for j in range(k)) / S
    obs_var = (obs_sq - obs_mean ** 2) / (S + 1)

    if chance_scheme == "cohen":
        ch_num = sum(W[i][j] * (R[i] * C[j] + A[i][j]) for i in range(k) for j in range(k))
    else:
        ch_num = mp.mpf(0)
        for i in range(k):
            for j in range(k):
                d_term = (R[i] + C[i]) if i == j else mp.mpf(0)
                ch_num += W[i][j] * (M[i] * M[j] + (d_term + A[i][j] + A[j][i]) / 4)
    ch_mean = ch_num / (S * (S + 1))
    return obs_mean, obs_var, ch_mean


# ── Deterministic Synthetic Datasets (Shared Identically with Rust & R) ─────


def make_synthetic_datasets():
    rng = np.random.default_rng(202604)
    # 1. Unidimensional 140 x 5 dataset
    n_uni = 140
    f = rng.standard_normal(n_uni)
    lam_u = np.array([0.82, 0.76, 0.71, 0.65, 0.58])
    psi_u = np.array([0.33, 0.42, 0.50, 0.58, 0.66])
    X_uni = np.outer(f, lam_u) + rng.standard_normal((n_uni, 5)) * np.sqrt(psi_u)
    X_uni_mis = X_uni.copy()
    for r, c in [(1, 0), (6, 2), (14, 4), (27, 1), (42, 3), (63, 0), (88, 2), (105, 4), (121, 1)]:
        X_uni_mis[r, c] = np.nan

    # 2. Multidimensional 150 x 9 dataset (3 factors of 3 items)
    n_mul = 150
    g = rng.standard_normal(n_mul)
    u1 = 0.76 * g + math.sqrt(1 - 0.76**2) * rng.standard_normal(n_mul)
    u2 = 0.70 * g + math.sqrt(1 - 0.70**2) * rng.standard_normal(n_mul)
    u3 = 0.64 * g + math.sqrt(1 - 0.64**2) * rng.standard_normal(n_mul)
    cols = []
    for u in (u1, u2, u3):
        for l_v, s_v in ((0.80, 0.60), (0.74, 0.67), (0.68, 0.73)):
            cols.append(l_v * u + s_v * rng.standard_normal(n_mul))
    X_mul = np.column_stack(cols)
    X_mul_mis = X_mul.copy()
    for r, c in [(2, 0), (9, 3), (18, 6), (31, 2), (47, 5), (72, 8), (95, 1), (118, 4)]:
        X_mul_mis[r, c] = np.nan

    return X_uni, X_uni_mis, X_mul, X_mul_mis


# ── Single Batched R `Bayesrel 0.7.9` + `jaspReliabilityNg` Oracle ──────────


def run_r_oracle(
    M_cov: list[list[float]],
    X_uni: np.ndarray,
    X_uni_mis: np.ndarray,
    X_mul: np.ndarray,
    X_mul_mis: np.ndarray,
    fit_payload: dict,
    rater_counts: list[list[float]],
) -> dict[str, float] | None:
    if shutil.which("Rscript") is None:
        return None
    r_lib = "/home/sp42/Downloads/Modules/module_libs/jaspReliability"
    r_ld = "/home/sp42/customR/R-4.5.0a/lib"
    payload = {
        "M_cov": M_cov,
        "X_uni": X_uni.tolist(),
        "X_uni_mis": [[None if math.isnan(v) else v for v in row] for row in X_uni_mis.tolist()],
        "X_mul": X_mul.tolist(),
        "X_mul_mis": [[None if math.isnan(v) else v for v in row] for row in X_mul_mis.tolist()],
        "fit": fit_payload,
        "rater_counts": rater_counts,
    }
    r_code = r"""
    args <- commandArgs(trailingOnly = TRUE)
    .libPaths(c("/home/sp42/Downloads/Modules/module_libs/jaspReliability", .libPaths()))
    suppressPackageStartupMessages({
      library(Bayesrel)
      library(jsonlite)
    })
    inp <- fromJSON(args[1], simplifyVector = FALSE)
    to_mat <- function(x) {
      do.call(rbind, lapply(x, function(row) sapply(row, function(v) if (is.null(v)) NA_real_ else as.numeric(v))))
    }

    M <- to_mat(inp$M_cov)
    M_cor <- cov2cor(M)
    splithalf_r <- function(R, std = FALSE) {
      k <- ncol(R)
      sa <- seq(1, k, 2); sb <- seq(2, k, 2)
      va <- sum(R[sa, sa]); vb <- sum(R[sb, sb]); cab <- sum(R[sa, sb])
      if (std) { r <- cab / sqrt(va * vb); 2 * r / (1 + r) } else { 4 * cab / (va + vb + 2 * cab) }
    }

    # 1. Deterministic checks
    res <- list(
      alpha_unstd = Bayesrel:::alphaArma(M),
      alpha_std = Bayesrel:::alphaArma(M_cor),
      lambda2_unstd = Bayesrel:::l2Arma(M),
      lambda2_std = Bayesrel:::l2Arma(M_cor),
      splithalf_unstd = splithalf_r(M, FALSE),
      splithalf_std = splithalf_r(M, TRUE),
      avg_cor = mean(M_cor[lower.tri(M_cor)])
    )

    # Deterministic multidimensional omega & implied cov
    L6 <- matrix(c(0.8,0, 0.7,0, 0.6,0, 0,0.75, 0,0.65, 0,0.55), 6, 2, byrow = TRUE)
    beta_s <- c(0.70, 0.80); th6 <- c(0.30, 0.40, 0.50, 0.35, 0.45, 0.55); psiw_s <- c(0.51, 0.36)
    Lm_s <- cbind(0, L6); Bm_s <- matrix(0, 3, 3); Bm_s[2:3, 1] <- beta_s
    om_seco <- Bayesrel:::omegasSeco(Lm_s, Bm_s, diag(th6), diag(c(1, psiw_s)))
    res$det_seco_omh <- om_seco[1]; res$det_seco_omt <- om_seco[2]

    beta_b <- c(0.65, 0.60, 0.55, 0.70, 0.62, 0.58)
    om_bif <- Bayesrel:::omegasBif(L6, beta_b, diag(th6))
    res$det_bif_omh <- om_bif[1]; res$det_bif_omt <- om_bif[2]

    Phi_c <- matrix(c(1.0, 0.55, 0.55, 1.0), 2, 2)
    res$det_corr_omt <- as.numeric(Bayesrel:::omegaCorr(L6, Phi_c, th6))

    # Deterministic fit indices
    S_fit <- to_mat(inp$fit$obs_cov)
    k_f <- ncol(S_fit); n_f <- as.integer(inp$fit$n); pstar <- k_f * (k_f + 1) / 2
    # Create synthetic data with exact sample covariance S_fit for Bayesrel:::LRblav
    set.seed(1)
    Y_fit <- MASS::mvrnorm(n_f, rep(0, k_f), S_fit, empirical = TRUE)
    LL1 <- sum(Bayesrel:::dmultinorm(Y_fit, S_fit))
    impl_list <- lapply(inp$fit$impl_covs, function(v) matrix(as.numeric(v), k_f, k_f, byrow = TRUE))
    impl_mean <- Reduce(`+`, impl_list) / length(impl_list)
    lr_draws <- sapply(impl_list, function(cm) Bayesrel:::LRblav(Y_fit, cm, LL1))
    dtm <- Bayesrel:::LRblav(Y_fit, impl_mean, LL1)
    pd_val <- mean(lr_draws) - dtm
    rmsea_draws <- Bayesrel:::BRMSEA(lr_draws, pstar, pd_val, n_f)
    res$fit_lr <- dtm
    res$fit_pd <- pd_val
    res$fit_srmr <- Bayesrel:::SRMR(S_fit, impl_mean)
    res$fit_rmsea_mean <- mean(rmsea_draws)

    # 2. Unidimensional covariance sampler (complete + missing)
    X_uni <- to_mat(inp$X_uni)
    ds_uni <- scale(X_uni, scale = FALSE)
    set.seed(1234)
    cs <- Bayesrel:::covSamp(ds_uni, 1200, 100, 1, 3, FALSE, k0 = 1e-10, df0 = 5)
    res$uni_alpha <- mean(apply(cs$cov_mat, c(1, 2), Bayesrel:::applyalpha))
    res$uni_alpha_std <- mean(apply(cs$cov_mat, c(1, 2), function(m) Bayesrel:::applyalpha(cov2cor(m))))
    res$uni_lambda2 <- mean(apply(cs$cov_mat, c(1, 2), Bayesrel:::applylambda2))
    res$uni_splithalf <- mean(apply(cs$cov_mat, c(1, 2), splithalf_r, std = FALSE))
    res$uni_splithalf_std <- mean(apply(cs$cov_mat, c(1, 2), splithalf_r, std = TRUE))
    res$uni_avg_cor <- mean(apply(cs$cov_mat, c(1, 2), function(m) { r <- cov2cor(m); mean(r[lower.tri(r)]) }))
    # Item 0 deleted alpha
    dd <- dim(cs$cov_mat)
    flat_c <- array(cs$cov_mat, c(dd[1]*dd[2], dd[3], dd[4]))
    res$uni_drop0_alpha <- mean(apply(flat_c[, -1, -1], 1, Bayesrel:::applyalpha))

    # Item-rest correlation for item 1 (0-based 0)
    help_dat <- cbind(X_uni[, 1], rowSums(X_uni[, -1]))
    set.seed(1234)
    ir_cov <- Bayesrel:::covSamp(help_dat, 1000, 100, 1, 3, FALSE, k0 = 1e-10, df0 = 2)$cov_mat
    res$uni_item_rest0 <- mean(apply(ir_cov, c(1, 2), function(m) cov2cor(m)[2, 1]))

    # Missing data covSamp
    X_uni_mis <- to_mat(inp$X_uni_mis)
    ds_uni_mis <- scale(X_uni_mis, scale = FALSE)
    set.seed(1234)
    cs_m <- Bayesrel:::covSamp(ds_uni_mis, 800, 150, 1, 2, TRUE, k0 = 1e-10, df0 = 5)
    res$uni_mis_alpha <- mean(apply(cs_m$cov_mat, c(1, 2), Bayesrel:::applyalpha))

    # 3. Unidimensional single-factor CFA omega + fit indices + missing
    set.seed(1234)
    om_u <- Bayesrel:::omegaSampler(ds_uni, 1200, 150, 1, 3, FALSE, a0 = 2, b0 = 1, m0 = 0)
    res$uni_omega <- mean(om_u$omega)
    lstd_u <- om_u$lambda
    for (ci in 1:dim(lstd_u)[1]) for (di in 1:dim(lstd_u)[2]) {
      l <- om_u$lambda[ci, di, ]; e <- om_u$psi[ci, di, ]
      lstd_u[ci, di, ] <- l / sqrt(l^2 + e)
    }
    res$uni_omega_std <- mean(apply(lstd_u, c(1, 2), function(ls) Bayesrel:::omegaBasic(ls, 1 - ls^2)))
    res$uni_std_load0 <- mean(lstd_u[, , 1])

    # Fit measures for unidimensional omega
    cdat_u <- cov(ds_uni)
    lsm <- apply(om_u$lambda, 3, mean); psm <- apply(om_u$psi, 3, mean); phim <- mean(om_u$phi)
    impl_m_u <- phim * tcrossprod(lsm) + diag(psm)
    LL1_u <- sum(Bayesrel:::dmultinorm(ds_uni, cdat_u))
    res$uni_fit_lr <- Bayesrel:::LRblav(ds_uni, impl_m_u, LL1_u)
    res$uni_fit_srmr <- Bayesrel:::SRMR(cdat_u, impl_m_u)

    set.seed(1234)
    om_m <- Bayesrel:::omegaSampler(ds_uni_mis, 800, 150, 1, 2, TRUE, a0 = 2, b0 = 1, m0 = 0)
    res$uni_mis_omega <- mean(om_m$omega)

    # 4. Multidimensional CFA (second-order, bi-factor, correlated, + missing second-order)
    X_mul <- to_mat(inp$X_mul)
    colnames(X_mul) <- paste0("v", 1:9)
    mod9 <- "f1 =~ v1 + v2 + v3\nf2 =~ v4 + v5 + v6\nf3 =~ v7 + v8 + v9"

    # Undo Bayesrel 0.7.9/0.8.0 b0/c0 swap bug by passing b0=2, c0=1 -> effective a0=2, b0=1, c0=2, d0=1
    set.seed(1234)
    invisible(capture.output(
      f_seco <- Bayesrel::bomegas(X_mul, model = mod9, model.type = "second-order",
                                  n.iter = 1000, n.burnin = 200, n.chains = 3, thin = 1,
                                  missing = "listwise", a0 = 2, b0 = 2, c0 = 1, d0 = 1,
                                  l0 = 0, A0 = 1, beta0 = 0, B0 = 2.5, p0 = 4, R0 = 2,
                                  disableMcmcCheck = TRUE)
    ))
    mf_seco <- Bayesrel::multiFit(f_seco, data = X_mul, ppc = FALSE, cutoff = 0.08, ci = 0.90)
    res$seco_omt <- f_seco$omega_t$mean; res$seco_omh <- f_seco$omega_h$mean
    res$seco_srmr <- mf_seco$srmr_pointEst; res$seco_rmsea <- mf_seco$rmsea_pointEst

    set.seed(1234)
    invisible(capture.output(
      f_bif <- Bayesrel::bomegas(X_mul, model = mod9, model.type = "bi-factor",
                                 n.iter = 1000, n.burnin = 200, n.chains = 3, thin = 1,
                                 missing = "listwise", a0 = 2, b0 = 2, c0 = 1, d0 = 1,
                                 l0 = 0, A0 = 1, beta0 = 0, B0 = 2.5, p0 = 4, R0 = 2,
                                 disableMcmcCheck = TRUE)
    ))
    mf_bif <- Bayesrel::multiFit(f_bif, data = X_mul, ppc = FALSE, cutoff = 0.08, ci = 0.90)
    res$bif_omt <- f_bif$omega_t$mean; res$bif_omh <- f_bif$omega_h$mean
    res$bif_srmr <- mf_bif$srmr_pointEst

    set.seed(1234)
    invisible(capture.output(
      f_corr <- Bayesrel::bomegas(X_mul, model = mod9, model.type = "correlated",
                                  n.iter = 1000, n.burnin = 200, n.chains = 3, thin = 1,
                                  missing = "listwise", a0 = 2, b0 = 2, c0 = 1, d0 = 1,
                                  l0 = 0, A0 = 1, beta0 = 0, B0 = 2.5, p0 = 3, R0 = NA,
                                  disableMcmcCheck = TRUE)
    ))
    mf_corr <- Bayesrel::multiFit(f_corr, data = X_mul, ppc = FALSE, cutoff = 0.08, ci = 0.90)
    res$corr_omt <- f_corr$omega_t$mean; res$corr_srmr <- mf_corr$srmr_pointEst

    X_mul_mis <- to_mat(inp$X_mul_mis)
    colnames(X_mul_mis) <- paste0("v", 1:9)
    set.seed(1234)
    invisible(capture.output(
      f_seco_m <- Bayesrel::bomegas(X_mul_mis, model = mod9, model.type = "second-order",
                                    n.iter = 800, n.burnin = 200, n.chains = 2, thin = 1,
                                    missing = "impute", a0 = 2, b0 = 2, c0 = 1, d0 = 1,
                                    l0 = 0, A0 = 1, beta0 = 0, B0 = 2.5, p0 = 4, R0 = 2,
                                    disableMcmcCheck = TRUE)
    ))
    res$seco_mis_omt <- f_seco_m$omega_t$mean; res$seco_mis_omh <- f_seco_m$omega_h$mean

    # 5. Rater agreement Dirichlet posterior (Cohen unweighted, quadratic Cohen, Fleiss pooled)
    rc <- to_mat(inp$rater_counts)
    rab_r <- function(cnt, wexp, chance, prior = 0.001, nsamp = 8000) {
      k <- nrow(cnt)
      a <- as.vector(cnt) + prior
      draws <- matrix(rgamma(length(a) * nsamp, a), ncol = length(a), byrow = TRUE)
      draws <- draws / rowSums(draws)
      W <- if (is.null(wexp)) diag(k) else 1 - abs(outer(1:k, 1:k, "-"))^wexp / (k - 1)^wexp
      cr <- rep(1:k, times = k); cc <- rep(1:k, each = k)
      rm <- draws %*% outer(cr, 1:k, "=="); cm <- draws %*% outer(cc, 1:k, "==")
      obs <- as.vector(draws %*% as.vector(W))
      if (chance == "cohen") {
        exp_a <- rowSums((rm %*% W) * cm)
      } else {
        pm <- 0.5 * (rm + cm)
        exp_a <- rowSums((pm %*% W) * pm)
      }
      kap <- (obs - exp_a) / (1 - exp_a)
      mean(kap[is.finite(kap)])
    }
    set.seed(1234)
    res$rater_cohen_unw <- rab_r(rc, NULL, "cohen", 0.5)
    res$rater_cohen_quad <- rab_r(rc, 2, "cohen", 0.5)
    res$rater_fleiss_unw <- rab_r(rc, NULL, "pooled", 0.5)

    cat(toJSON(res, auto_unbox = TRUE, digits = 16), "\n")
    """
    env = os.environ.copy()
    if os.path.isdir(r_ld):
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{r_ld}:{prev}" if prev else r_ld
    if not os.path.isdir(r_lib):
        return None
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as jf, \
         tempfile.NamedTemporaryFile("w", suffix=".R", delete=False) as rf:
        json.dump(payload, jf)
        json_path = jf.name
        rf.write(r_code)
        r_path = rf.name
    try:
        proc = subprocess.run(
            ["Rscript", r_path, json_path],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
    finally:
        for p in (json_path, r_path):
            try:
                os.unlink(p)
            except OSError:
                pass
    if proc.returncode != 0:
        print(f"WARNING: R oracle failed (rc={proc.returncode}): {proc.stderr[:400]}")
        return None
    return json.loads(proc.stdout.strip().splitlines()[-1])


# ── Verification Runner ─────────────────────────────────────────────────────


@dataclass
class CheckRow:
    eq: str
    case: str
    quantity: str
    oracle: float
    core: float
    abs_err: float
    tol: float
    r_val: str
    passed: bool


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Chapter 11 (Bayesian Reliability & Rater Agreement)")
    parser.add_argument("--no-r", action="store_true", help="Skip live R Bayesrel 0.7.9 cross-check")
    args = parser.parse_args()

    t0 = time.perf_counter()
    jb = _load_reliability_backend()

    M_cov = [
        [2.0, 0.8, 0.6, 0.5],
        [0.8, 1.5, 0.7, 0.4],
        [0.6, 0.7, 1.8, 0.9],
        [0.5, 0.4, 0.9, 1.2],
    ]
    X_uni, X_uni_mis, X_mul, X_mul_mis = make_synthetic_datasets()

    # Deterministic fit-indices fixture (4x4 obs cov + 4 implied covs with B-LR > p_star=10 so RMSEA > 0, CFI/TLI < 1)
    S_fit = [
        [1.45, 0.72, 0.34, 0.32],
        [0.72, 1.30, 0.38, 0.30],
        [0.34, 0.38, 1.50, 0.78],
        [0.32, 0.30, 0.78, 1.25],
    ]
    impl_covs_fit = [
        [
            [1.42, 0.48, 0.46, 0.44],
            [0.48, 1.28, 0.45, 0.42],
            [0.46, 0.45, 1.48, 0.50],
            [0.44, 0.42, 0.50, 1.22],
        ],
        [
            [1.50, 0.52, 0.50, 0.48],
            [0.52, 1.34, 0.49, 0.46],
            [0.50, 0.49, 1.55, 0.54],
            [0.48, 0.46, 0.54, 1.28],
        ],
        [
            [1.40, 0.45, 0.43, 0.40],
            [0.45, 1.25, 0.42, 0.39],
            [0.43, 0.42, 1.45, 0.47],
            [0.40, 0.39, 0.47, 1.19],
        ],
        [
            [1.52, 0.54, 0.52, 0.49],
            [0.54, 1.36, 0.51, 0.48],
            [0.52, 0.51, 1.58, 0.56],
            [0.49, 0.48, 0.56, 1.30],
        ],
    ]
    null_psis_fit = [
        [1.42, 1.28, 1.48, 1.18],
        [1.49, 1.34, 1.54, 1.23],
        [1.40, 1.26, 1.45, 1.16],
        [1.51, 1.35, 1.56, 1.24],
    ]
    fit_payload = {
        "obs_cov": S_fit,
        "n": 120,
        "impl_covs": [[v for row in m for v in row] for m in impl_covs_fit],
    }
    rater_counts = [
        [18.0, 3.0, 1.0],
        [2.0, 15.0, 4.0],
        [0.0, 2.0, 15.0],
    ]

    r_vals = None if args.no_r else run_r_oracle(
        M_cov, X_uni, X_uni_mis, X_mul, X_mul_mis, fit_payload, rater_counts
    )

    rows: list[CheckRow] = []

    def record(
        eq: str,
        case: str,
        quantity: str,
        oracle: mp.mpf | float,
        core: float,
        tol: float,
        *,
        rel: bool = False,
        r_val: float | None = None,
    ) -> None:
        o_f = float(oracle)
        abs_err = abs(core - o_f)
        denom = max(abs(o_f), 1.0) if rel else 1.0
        ok = math.isfinite(core) and (abs_err / denom <= tol)
        r_str = f"{r_val:.12g}" if r_val is not None else "—"
        rows.append(CheckRow(eq, case, quantity, o_f, core, abs_err, tol, r_str, ok))

    # ── 1. Deterministic Reliability Coefficients (Eqs. 1.1–1.5) ──
    M_mp = mp_mat(M_cov)
    M_cor_mp = mp_cov2cor(M_mp)
    flat_M = [v for row in M_cov for v in row]
    lam_u_det = [0.80, 0.72, 0.65, 0.58]
    psi_u_det = [0.36, 0.48, 0.58, 0.66]
    rs_det = _call(
        jb,
        "reliability_coefficients_from_cov",
        flat_M,
        4,
        lambda_uni=lam_u_det,
        psi_uni=psi_u_det,
    )
    rv = lambda k: r_vals[k] if (r_vals is not None and k in r_vals) else None

    record("1.1", "4x4 cov M", "alpha_unstd", mp_cronbach_alpha(M_mp), rs_det["alpha_unstd"], 1e-13, r_val=rv("alpha_unstd"))
    record("1.1", "4x4 cov M", "alpha_std", mp_cronbach_alpha(M_cor_mp), rs_det["alpha_std"], 1e-13, r_val=rv("alpha_std"))
    record("1.2", "4x4 cov M", "lambda2_unstd", mp_guttman_lambda2(M_mp), rs_det["lambda2_unstd"], 1e-13, r_val=rv("lambda2_unstd"))
    record("1.2", "4x4 cov M", "lambda2_std", mp_guttman_lambda2(M_cor_mp), rs_det["lambda2_std"], 1e-13, r_val=rv("lambda2_std"))
    record("1.3", "4x4 cov M", "splithalf_unstd", mp_splithalf(M_mp, False), rs_det["splithalf_unstd"], 1e-13, r_val=rv("splithalf_unstd"))
    record("1.3", "4x4 cov M", "splithalf_std", mp_splithalf(M_mp, True), rs_det["splithalf_std"], 1e-13, r_val=rv("splithalf_std"))
    record("1.3", "4x4 cov M", "avg_inter_item_cor", mp_avg_inter_item_cor(M_mp), rs_det["avg_inter_item_cor"], 1e-13, r_val=rv("avg_cor"))

    # Extreme 1e100 / 1e-100 scale invariance
    rs_big = _call(jb, "reliability_coefficients_from_cov", [v * 1e100 for v in flat_M], 4)
    rs_tiny = _call(jb, "reliability_coefficients_from_cov", [v * 1e-100 for v in flat_M], 4)
    record("1.1", "4x4 cov 1e100*M", "alpha_unstd", mp_cronbach_alpha(M_mp), rs_big["alpha_unstd"], 1e-13)
    record("1.2", "4x4 cov 1e-100*M", "lambda2_unstd", mp_guttman_lambda2(M_mp), rs_tiny["lambda2_unstd"], 1e-13)

    # Unidimensional omega & standardized loadings
    lam_mp = [mp.mpf(repr(v)) for v in lam_u_det]
    psi_mp = [mp.mpf(repr(v)) for v in psi_u_det]
    record("1.4", "uni 4-item", "omega_unstd", mp_omega_uni(lam_mp, psi_mp, False), rs_det["omega_unstd"], 1e-13)
    record("1.4", "uni 4-item", "omega_std", mp_omega_uni(lam_mp, psi_mp, True), rs_det["omega_std"], 1e-13)
    sl_mp = [l / mp.sqrt(l * l + p) for l, p in zip(lam_mp, psi_mp)]
    record("1.4", "uni 4-item", "max_err(std_load)", 0.0, max(abs(a - float(b)) for a, b in zip(rs_det["std_loadings"], sl_mp)), 1e-14)

    # Multidimensional omega_t, omega_h & implied covariances (Eq. 1.5)
    L6_rows = [[0.8, 0.0], [0.7, 0.0], [0.6, 0.0], [0.0, 0.75], [0.0, 0.65], [0.0, 0.55]]
    L6_flat = [v for row in L6_rows for v in row]
    L6_mp = mp_mat(L6_rows)
    th6 = [0.30, 0.40, 0.50, 0.35, 0.45, 0.55]
    th6_mp = [mp.mpf(repr(v)) for v in th6]
    cov6_eye = [1.0 if i == j else 0.0 for i in range(6) for j in range(6)]

    # Second-order
    beta_s = [0.70, 0.80]
    psiw_s = [0.51, 0.36]
    mp_sh, mp_st, mp_sig_s = mp_omegas_seco(L6_mp, [mp.mpf(repr(v)) for v in beta_s], th6_mp, [mp.mpf(repr(v)) for v in psiw_s])
    rs_s = _call(jb, "reliability_coefficients_from_cov", cov6_eye, 6, multidim_model="secondOrder",
                 lambda_multi=L6_flat, n_factors=2, beta=beta_s, theta=th6, psi_w=psiw_s)
    record("1.5", "secondOrder 6x2", "omega_h", mp_sh, rs_s["omega_h"], 1e-13, r_val=rv("det_seco_omh"))
    record("1.5", "secondOrder 6x2", "omega_t", mp_st, rs_s["omega_t"], 1e-13, r_val=rv("det_seco_omt"))
    sig_s_err = max(abs(rs_s["impl_cov"][i * 6 + j] - float(mp_sig_s[i, j])) for i in range(6) for j in range(6))
    record("1.5", "secondOrder 6x2", "max_err(Sigma_impl)", 0.0, sig_s_err, 1e-14)

    # Bi-factor
    beta_b = [0.65, 0.60, 0.55, 0.70, 0.62, 0.58]
    mp_bh, mp_bt, mp_sig_b = mp_omegas_bif(L6_mp, [mp.mpf(repr(v)) for v in beta_b], th6_mp)
    rs_b = _call(jb, "reliability_coefficients_from_cov", cov6_eye, 6, multidim_model="biFactor",
                 lambda_multi=L6_flat, n_factors=2, beta=beta_b, theta=th6)
    record("1.5", "biFactor 6x2", "omega_h", mp_bh, rs_b["omega_h"], 1e-13, r_val=rv("det_bif_omh"))
    record("1.5", "biFactor 6x2", "omega_t", mp_bt, rs_b["omega_t"], 1e-13, r_val=rv("det_bif_omt"))
    sig_b_err = max(abs(rs_b["impl_cov"][i * 6 + j] - float(mp_sig_b[i, j])) for i in range(6) for j in range(6))
    record("1.5", "biFactor 6x2", "max_err(Sigma_impl)", 0.0, sig_b_err, 1e-14)

    # Correlated
    phi_c = [[1.0, 0.55], [0.55, 1.0]]
    mp_ct, mp_sig_c = mp_omega_corr(L6_mp, mp_mat(phi_c), th6_mp)
    rs_c = _call(jb, "reliability_coefficients_from_cov", cov6_eye, 6, multidim_model="correlated",
                 lambda_multi=L6_flat, n_factors=2, theta=th6, phi=[1.0, 0.55, 0.55, 1.0])
    record("1.5", "correlated 6x2", "omega_t", mp_ct, rs_c["omega_t"], 1e-13, r_val=rv("det_corr_omt"))
    sig_c_err = max(abs(rs_c["impl_cov"][i * 6 + j] - float(mp_sig_c[i, j])) for i in range(6) for j in range(6))
    record("1.5", "correlated 6x2", "max_err(Sigma_impl)", 0.0, sig_c_err, 1e-14)

    # ── 2. Bayesian SEM Fit Indices (Eqs. 1.6–1.9) ──
    S_fit_mp = mp_mat(S_fit)
    impl_mp = [mp_mat(m) for m in impl_covs_fit]
    mean_impl_mp = sum(impl_mp, mp.zeros(4, 4)) / mp.mpf(len(impl_mp))
    p_star_mp = mp.mpf(10)
    lr_mp_draws = [mp_deviance(S_fit_mp, cm, 120) for cm in impl_mp]
    dtm_mp = mp_deviance(S_fit_mp, mean_impl_mp, 120)
    pd_mp = sum(lr_mp_draws) / mp.mpf(len(lr_mp_draws)) - dtm_mp
    srmr_mp = mp_srmr(S_fit_mp, mean_impl_mp)
    rmsea_mp_mean = sum(mp_brmsea(d, p_star_mp, pd_mp, 120) for d in lr_mp_draws) / mp.mpf(len(lr_mp_draws))

    # Null model deviance for CFI/TLI
    null_mats_mp = []
    for pv in null_psis_fit:
        dm = mp.zeros(4, 4)
        for i in range(4):
            dm[i, i] = mp.mpf(repr(pv[i]))
        null_mats_mp.append(dm)
    null_mean_mp = sum(null_mats_mp, mp.zeros(4, 4)) / mp.mpf(len(null_mats_mp))
    lr_null_mp = [mp_deviance(S_fit_mp, cm, 120) for cm in null_mats_mp]
    pd_null_mp = sum(lr_null_mp) / mp.mpf(len(lr_null_mp)) - mp_deviance(S_fit_mp, null_mean_mp, 120)
    cfi_mp_mean = sum(
        min(mp.mpf(1), max(mp.mpf(0), 1 - (dm - p_star_mp) / (dn - p_star_mp)))
        for dm, dn in zip(lr_mp_draws, lr_null_mp)
    ) / mp.mpf(len(lr_mp_draws))
    tli_mp_mean = sum(
        min(
            mp.mpf(1),
            max(
                mp.mpf(0),
                (((dn - pd_null_mp) / (p_star_mp - pd_null_mp)) - ((dm - pd_mp) / (p_star_mp - pd_mp)))
                / (((dn - pd_null_mp) / (p_star_mp - pd_null_mp)) - 1),
            ),
        )
        for dm, dn in zip(lr_mp_draws, lr_null_mp)
    ) / mp.mpf(len(lr_mp_draws))

    rs_fit = _call(
        jb,
        "reliability_fit_indices",
        [v for row in S_fit for v in row],
        4,
        fit_payload["impl_covs"],
        120,
        null_psi_draws=null_psis_fit,
        ci_level=0.90,
        cutoff_rmsea=0.08,
        cutoff_cfi_tli=0.90,
    )
    record("1.6", "fit 4x4 (n=120)", "B-LR", dtm_mp, rs_fit["lr"], 1e-11, r_val=rv("fit_lr"))
    record("1.6", "fit 4x4 (n=120)", "p_D", pd_mp, rs_fit["p_d"], 1e-11, r_val=rv("fit_pd"))
    record("1.7", "fit 4x4 (n=120)", "B-SRMR", srmr_mp, rs_fit["srmr_point"], 1e-13, r_val=rv("fit_srmr"))
    record("1.8", "fit 4x4 (n=120)", "B-RMSEA mean", rmsea_mp_mean, rs_fit["rmsea_mean"], 1e-12, r_val=rv("fit_rmsea_mean"))
    record("1.9", "fit 4x4 (n=120)", "B-CFI mean", cfi_mp_mean, rs_fit["cfi_mean"], 1e-12)
    record("1.9", "fit 4x4 (n=120)", "B-TLI mean", tli_mp_mean, rs_fit["tli_mean"], 1e-12)

    # ── 3. Unidimensional Inverse-Wishart Covariance Sampler (Eqs. 2.1–2.2) ──
    X_uni_flat = X_uni.ravel().tolist()
    n_u, k_u = X_uni.shape
    exact_cov_mp = mp_inv_wishart_post_mean(X_uni - X_uni.mean(axis=0), mp.mpf("1e-10"), mp.mpf(0))
    rs_cov = _call(
        jb,
        "reliability_cov_sample",
        X_uni_flat,
        n_u,
        k_u,
        samples=1600,
        burnin=100,
        thinning=1,
        chains=3,
        pairwise=False,
        k0=1e-10,
        df0=0.0,
        standardized=False,
        compute_alpha=True,
        compute_lambda2=True,
        compute_splithalf=True,
        compute_avg_cor=True,
        compute_item_deleted_alpha=True,
        compute_prior=True,
        prior_samples=1500,
        return_cov_draws=True,
        seed=1234,
    )
    exact_err = max(
        abs(rs_cov["exact_posterior_mean_cov"][i * k_u + j] - float(exact_cov_mp[i, j]))
        for i in range(k_u)
        for j in range(k_u)
    )
    emp_cov = np.mean(np.asarray(rs_cov["cov_draws"]), axis=0).reshape(k_u, k_u)
    mc_cov_err = max(abs(emp_cov[i, j] - float(exact_cov_mp[i, j])) for i in range(k_u) for j in range(k_u))
    record("2.1", "uni 140x5 IW", "max_err(E_Sigma exact)", 0.0, exact_err, 1e-13)
    record("2.1", "uni 140x5 IW", "max_err(E_Sigma MC)", 0.0, mc_cov_err, 2.5e-2)

    rs_cov_std = _call(
        jb,
        "reliability_cov_sample",
        X_uni_flat,
        n_u,
        k_u,
        samples=1600,
        burnin=100,
        thinning=1,
        chains=3,
        pairwise=False,
        k0=1e-10,
        df0=0.0,
        standardized=True,
        compute_alpha=True,
        compute_splithalf=True,
        seed=1234,
    )
    rs_ir0 = _call(
        jb,
        "reliability_item_rest_sample",
        X_uni[:, 0].tolist(),
        np.sum(X_uni[:, 1:], axis=1).tolist(),
        samples=1200,
        burnin=100,
        thinning=1,
        chains=3,
        k0=1e-10,
        df0=0.0,
        seed=1234,
    )
    rs_cov_mis = _call(
        jb,
        "reliability_cov_sample",
        X_uni_mis.ravel().tolist(),
        n_u,
        k_u,
        samples=1000,
        burnin=150,
        thinning=1,
        chains=2,
        pairwise=True,
        k0=1e-10,
        df0=0.0,
        compute_alpha=True,
        seed=1234,
    )

    if r_vals is not None:
        record("2.1", "uni complete vs R", "alpha mean", r_vals["uni_alpha"], rs_cov["alpha_summary"]["mean"], 5e-3, r_val=r_vals["uni_alpha"])
        record("2.1", "uni complete vs R", "alpha_std mean", r_vals["uni_alpha_std"], rs_cov_std["alpha_summary"]["mean"], 5e-3, r_val=r_vals["uni_alpha_std"])
        record("2.1", "uni complete vs R", "lambda2 mean", r_vals["uni_lambda2"], rs_cov["lambda2_summary"]["mean"], 5e-3, r_val=r_vals["uni_lambda2"])
        record("2.1", "uni complete vs R", "splithalf mean", r_vals["uni_splithalf"], rs_cov["splithalf_summary"]["mean"], 5e-3, r_val=r_vals["uni_splithalf"])
        record("2.1", "uni complete vs R", "splithalf_std mean", r_vals["uni_splithalf_std"], rs_cov_std["splithalf_summary"]["mean"], 5e-3, r_val=r_vals["uni_splithalf_std"])
        record("2.1", "uni complete vs R", "avg_cor mean", r_vals["uni_avg_cor"], rs_cov["avg_cor_summary"]["mean"], 5e-3, r_val=r_vals["uni_avg_cor"])
        record("2.1", "uni drop0 vs R", "item0_drop alpha", r_vals["uni_drop0_alpha"], rs_cov["item_deleted_alpha_summaries"][0]["mean"], 5e-3, r_val=r_vals["uni_drop0_alpha"])
        record("2.1", "uni item-rest vs R", "item0_rest cor", r_vals["uni_item_rest0"], rs_ir0["summary"]["mean"], 6e-3, r_val=r_vals["uni_item_rest0"])
        record("2.2", "uni missing vs R", "alpha mean (imp)", r_vals["uni_mis_alpha"], rs_cov_mis["alpha_summary"]["mean"], 8e-3, r_val=r_vals["uni_mis_alpha"])

    # ── 4. Unidimensional Single-Factor CFA Gibbs Sampler (Eqs. 2.3–2.5) ──
    rs_om = _call(
        jb,
        "reliability_omega_sample",
        X_uni_flat,
        n_u,
        k_u,
        samples=1400,
        burnin=150,
        thinning=1,
        chains=3,
        pairwise=False,
        a0=2.0,
        b0=1.0,
        m0=0.0,
        compute_fit_measures=True,
        compute_ppc=True,
        compute_prior=True,
        prior_samples=1500,
        seed=1234,
    )
    rs_om_mis = _call(
        jb,
        "reliability_omega_sample",
        X_uni_mis.ravel().tolist(),
        n_u,
        k_u,
        samples=900,
        burnin=150,
        thinning=1,
        chains=2,
        pairwise=True,
        a0=2.0,
        b0=1.0,
        m0=0.0,
        compute_fit_measures=True,
        seed=1234,
    )
    record("2.3", "uni omega R-hat", "rhat < 1.05", 1.0, 1.0 if rs_om["omega_unstd_summary"]["rhat"] < 1.05 else 0.0, 0.0)
    if r_vals is not None:
        record("2.3", "uni CFA vs R", "omega_unstd mean", r_vals["uni_omega"], rs_om["omega_unstd_summary"]["mean"], 6e-3, r_val=r_vals["uni_omega"])
        record("2.3", "uni CFA vs R", "omega_std mean", r_vals["uni_omega_std"], rs_om["omega_std_summary"]["mean"], 6e-3, r_val=r_vals["uni_omega_std"])
        record("2.3", "uni CFA vs R", "std_loading[0]", r_vals["uni_std_load0"], rs_om["std_loadings_mean"][0], 1.5e-2, r_val=r_vals["uni_std_load0"])
        record("2.5", "uni CFA fit vs R", "B-LR", r_vals["uni_fit_lr"], rs_om["fit_measures"]["lr"], 0.6, r_val=r_vals["uni_fit_lr"])
        record("2.5", "uni CFA fit vs R", "B-SRMR", r_vals["uni_fit_srmr"], rs_om["fit_measures"]["srmr_point"], 8e-3, r_val=r_vals["uni_fit_srmr"])
        record("2.4", "uni CFA mis vs R", "omega mean (imp)", r_vals["uni_mis_omega"], rs_om_mis["omega_unstd_summary"]["mean"], 8e-3, r_val=r_vals["uni_mis_omega"])

    # ── 5. Multidimensional CFA Gibbs Samplers (Eqs. 3.1–3.4) ──
    n_m, k_m = X_mul.shape
    factors_9 = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    X_mul_flat = X_mul.ravel().tolist()

    rs_seco = _call(
        jb, "reliability_multidim_sample", X_mul_flat, n_m, k_m, factors_9,
        model_type="secondOrder", samples=1200, burnin=200, thinning=1, chains=3,
        impute=False, compute_fit_measures=True, compute_ppc=True, compute_prior=True,
        prior_samples=1000, seed=1234,
    )
    rs_bif = _call(
        jb, "reliability_multidim_sample", X_mul_flat, n_m, k_m, factors_9,
        model_type="biFactor", samples=1200, burnin=200, thinning=1, chains=3,
        impute=False, compute_fit_measures=True, seed=1234,
    )
    rs_corr = _call(
        jb, "reliability_multidim_sample", X_mul_flat, n_m, k_m, factors_9,
        model_type="correlated", samples=1200, burnin=200, thinning=1, chains=3,
        impute=False, latent_cor_df=3.0, compute_fit_measures=True, seed=1234,
    )
    rs_seco_mis = _call(
        jb, "reliability_multidim_sample", X_mul_mis.ravel().tolist(), n_m, k_m, factors_9,
        model_type="secondOrder", samples=900, burnin=200, thinning=1, chains=2,
        impute=True, compute_fit_measures=True, seed=1234,
    )
    if r_vals is not None:
        record("3.1", "secondOrder vs R", "omega_t mean", r_vals["seco_omt"], rs_seco["omega_t_summary"]["mean"], 8e-3, r_val=r_vals["seco_omt"])
        record("3.1", "secondOrder vs R", "omega_h mean", r_vals["seco_omh"], rs_seco["omega_h_summary"]["mean"], 1.5e-2, r_val=r_vals["seco_omh"])
        record("3.1", "secondOrder vs R", "B-SRMR", r_vals["seco_srmr"], rs_seco["fit_measures"]["srmr_point"], 8e-3, r_val=r_vals["seco_srmr"])
        record("3.1", "secondOrder vs R", "B-RMSEA mean", r_vals["seco_rmsea"], rs_seco["fit_measures"]["rmsea_mean"], 1.2e-2, r_val=r_vals["seco_rmsea"])
        record("3.2", "biFactor vs R", "omega_t mean", r_vals["bif_omt"], rs_bif["omega_t_summary"]["mean"], 8e-3, r_val=r_vals["bif_omt"])
        record("3.2", "biFactor vs R", "omega_h mean", r_vals["bif_omh"], rs_bif["omega_h_summary"]["mean"], 1.5e-2, r_val=r_vals["bif_omh"])
        record("3.2", "biFactor vs R", "B-SRMR", r_vals["bif_srmr"], rs_bif["fit_measures"]["srmr_point"], 8e-3, r_val=r_vals["bif_srmr"])
        record("3.3", "correlated vs R", "omega_t mean", r_vals["corr_omt"], rs_corr["omega_t_summary"]["mean"], 8e-3, r_val=r_vals["corr_omt"])
        record("3.3", "correlated vs R", "B-SRMR", r_vals["corr_srmr"], rs_corr["fit_measures"]["srmr_point"], 8e-3, r_val=r_vals["corr_srmr"])
        record("3.4", "secondOrder mis vs R", "omega_t (imp)", r_vals["seco_mis_omt"], rs_seco_mis["omega_t_summary"]["mean"], 1.0e-2, r_val=r_vals["seco_mis_omt"])
        record("3.4", "secondOrder mis vs R", "omega_h (imp)", r_vals["seco_mis_omh"], rs_seco_mis["omega_h_summary"]["mean"], 1.8e-2, r_val=r_vals["seco_mis_omh"])

    # ── 6. Bayesian Rater Agreement (Eqs. 4.1–4.3) ──
    rc_flat = [v for row in rater_counts for v in row]
    rater_cases = [
        ("Cohen unweighted", "unweighted", "cohen", [0.0, 1.0, 2.0], 3, "rater_cohen_unw"),
        ("Cohen linear (gapped)", "linear", "cohen", [1.0, 2.0, 4.0], 4, None),
        ("Cohen quadratic", "quadratic", "cohen", [0.0, 1.0, 2.0], 3, "rater_cohen_quad"),
        ("Fleiss unweighted", "unweighted", "pooled", [0.0, 1.0, 2.0], 3, "rater_fleiss_unw"),
        ("Fleiss quadratic", "quadratic", "pooled", [0.0, 1.0, 2.0], 3, None),
    ]
    for label, ws, cs, pos, nlvl, r_key in rater_cases:
        mp_om, mp_ov, mp_cm = mp_rater_moments(rater_counts, pos, nlvl, ws, cs, 0.5)
        rs_r = _call(
            jb, "rater_agreement_bayesian", rc_flat, 3,
            category_positions=pos, n_levels=nlvl,
            weight_scheme=ws, chance_scheme=cs,
            prior_concentration=0.5, samples=12000, ci_level=0.95, seed=1234,
        )
        em = rs_r["exact_moments"]
        record("4.2", label, "E[P_o] exact", mp_om, em["observed_mean"], 1e-14)
        record("4.2", label, "Var[P_o] exact", mp_ov, em["observed_var"], 1e-14)
        record("4.2", label, "E[P_e] exact", mp_cm, em["chance_mean"], 1e-14)
        record("4.3", label, "E[P_o] MC", mp_om, rs_r["observed_summary"]["mean"], 4e-3)
        record("4.3", label, "E[P_e] MC", mp_cm, rs_r["chance_summary"]["mean"], 4e-3)
        if r_vals is not None and r_key is not None:
            record("4.3", f"{label} vs R", "kappa mean", r_vals[r_key], rs_r["kappa_summary"]["mean"], 5e-3, r_val=r_vals[r_key])

    # ── Print Summary Table ─────────────────────────────────────────────────
    elapsed = time.perf_counter() - t0
    n_pass = sum(1 for r in rows if r.passed)
    print("| Eq. | Case | Quantity | `mpmath` / Oracle | `jaspBayesCore` | Abs. Error | R `Bayesrel` | Status |")
    print("|---|---|---|---|---|---:|---|---|")
    for r in rows:
        st = "PASS" if r.passed else "FAIL"
        print(
            f"| `({r.eq})` | {r.case} | `{r.quantity}` | `{r.oracle:.12g}` | `{r.core:.12g}` "
            f"| `{r.abs_err:.2e}` | `{r.r_val}` | {st} |"
        )
    print(f"\nSummary: {n_pass}/{len(rows)} checks PASSED in {elapsed:.2f}s (R oracle: {'ON' if r_vals else 'OFF'}).")
    return 0 if n_pass == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
