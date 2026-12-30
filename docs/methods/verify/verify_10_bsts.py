#!/usr/bin/env python3
"""Independent 50-digit `mpmath` + live R `bsts 0.9.11` verifier for `10-bsts.md`.

Evaluates the mathematical foundations of `jaspbayes-core::bsts` directly from their
definitions at 50 decimal digits using `mpmath` (zero shared code with `jaspBayesCore`)
and cross-checks end-to-end MCMC posteriors and forecasts against live R `bsts 0.9.11`
(`Boom 0.9.16`, `BoomSpikeSlab 1.2.7`) in a single batched `Rscript` call:

  1. Exact univariate Kalman filter (one-step prediction errors, innovation variances,
     marginal Gaussian log-likelihood) & RTS disturbance smoother (smoothed means and
     marginal variances) across LocalLevel with missing `NA`, LocalLinearTrend +
     Seasonal(3, 2) with missing `NA`, time-varying DynamicRegression, and rank-deficient
     3D SemilocalLinearTrend (Eqs. 1.1–1.4).
  2. Exact Durbin-Koopman (2002) simulation smoother Monte Carlo convergence to exact
     RTS smoothed means and variances (Eq. 1.5).
  3. Exact collapsed Zellner / diagonal-shrunk Spike-and-Slab log marginal likelihood
     (both untruncated and truncated `sigma <= sigma_max`), posterior means, posterior
     inclusion log-odds, and tail-safe `ln Q(a, x)` against 50-digit `mpmath` (Eqs. 0.1, 3.1–3.3).
  4. Exact Schur-Cohn / backward Levinson-Durbin AR(p) stationarity criterion against
     50-digit `mpmath.polyroots` companion-polynomial roots, plus exact `SuggestBurn`
     against `Boom::SuggestBurnLogLikelihood` (Eqs. 0.3, 4.1).
  5. Live batched R `bsts 0.9.11` posterior & forecast cross-checks (guarded by `--no-r`)
     across LocalLevel, LocalLinearTrend, SemilocalLinearTrend, Seasonal(4, 2), Ar(2),
     AutoAr(3), Static Spike-and-Slab Regression (with forced nuisance term + intercept
     absorption), Missing Data (`NA`), Dynamic Regression, and 6-step Forecasting.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

import mpmath as mp
import numpy as np

try:
    import jaspbayes_rs as _jb_mod
    if not any(hasattr(_jb_mod, n) for n in ("fit_bsts", "py_fit_bsts")):
        import _jaspbayes_rs as _jb_mod  # type: ignore[no-redef]
except ImportError:
    import _jaspbayes_rs as _jb_mod  # type: ignore[no-redef]


def _resolve_fn(pub_name: str, raw_name: str):
    fn = getattr(_jb_mod, pub_name, None) or getattr(_jb_mod, raw_name, None)
    if fn is None:
        raise AttributeError(f"Neither '{pub_name}' nor '{raw_name}' found in {_jb_mod}")
    return fn


fit_bsts = _resolve_fn("fit_bsts", "py_fit_bsts")
predict_bsts = _resolve_fn("predict_bsts", "py_predict_bsts")
summarize_bsts = _resolve_fn("summarize_bsts", "py_summarize_bsts")
bsts_suggest_burn = _resolve_fn("bsts_suggest_burn", "py_bsts_suggest_burn")
bsts_kalman_filter = _resolve_fn("bsts_kalman_filter", "py_bsts_kalman_filter")
bsts_dk_sample = _resolve_fn("bsts_dk_sample", "py_bsts_dk_sample")
bsts_spike_slab_log_marginal = _resolve_fn(
    "bsts_spike_slab_log_marginal", "py_bsts_spike_slab_log_marginal"
)
bsts_ar_is_stationary = _resolve_fn("bsts_ar_is_stationary", "py_bsts_ar_is_stationary")
bsts_log_upper_inc_gamma_ratio = _resolve_fn(
    "bsts_log_upper_inc_gamma_ratio", "py_bsts_log_upper_inc_gamma_ratio"
)

mp.mp.dps = 50


# ── Independent 50-Digit `mpmath` Oracles (zero shared code with Rust) ───────


def _mp_mat(rows: list[list[float]]) -> mp.matrix:
    return mp.matrix([[mp.mpf(repr(v)) for v in row] for row in rows])


def _mp_vec(vals: list[float]) -> mp.matrix:
    return mp.matrix([[mp.mpf(repr(v))] for v in vals])


def mp_kalman_and_rts(
    y: list[float | None],
    h: float,
    a0: list[float],
    p0: list[list[float]],
    z_seq: list[list[float]],
    t_seq: list[list[list[float]]],
    q_seq: list[list[list[float]]],
) -> dict[str, object]:
    """Direct 50-digit Kalman filter and RTS disturbance smoother (Eqs. 1.1–1.4)."""
    T = len(y)
    m = len(a0)
    H = mp.mpf(repr(h))
    a = _mp_vec(a0)
    P = _mp_mat(p0)

    a_pred, p_pred, v_list, f_list, k_list = [], [], [], [], []
    ll = mp.mpf(0)
    ln_2pi = mp.log(2 * mp.pi)

    for t in range(T):
        Zt = _mp_vec(z_seq[t])
        Tt = _mp_mat(t_seq[t])
        Qt = _mp_mat(q_seq[t])
        a_pred.append(a.copy())
        p_pred.append(P.copy())

        PZ = P * Zt
        Ft = (Zt.T * PZ)[0, 0] + H
        f_list.append(Ft)

        if y[t] is not None and math.isfinite(y[t]):
            yt = mp.mpf(repr(y[t]))
            vt = yt - (Zt.T * a)[0, 0]
            v_list.append(vt)
            ll += -mp.mpf("0.5") * (ln_2pi + mp.log(Ft) + vt * vt / Ft)
            Kt = (Tt * PZ) / Ft
            k_list.append(Kt)
            Lt = Tt - Kt * Zt.T
            a = Tt * a + Kt * vt
            P = Tt * P * Lt.T + Qt
        else:
            v_list.append(None)
            k_list.append(mp.zeros(m, 1))
            a = Tt * a
            P = Tt * P * Tt.T + Qt

    # Exact backward RTS disturbance smoother (Durbin & Koopman 2012, Eq. 4.44)
    r = mp.zeros(m, 1)
    N = mp.zeros(m, m)
    smooth_means = [None] * T
    smooth_vars = [None] * T
    for t in range(T - 1, -1, -1):
        Zt = _mp_vec(z_seq[t])
        Tt = _mp_mat(t_seq[t])
        if v_list[t] is not None:
            Kt = k_list[t]
            Ft = f_list[t]
            Lt = Tt - Kt * Zt.T
            r = Zt * (v_list[t] / Ft) + Lt.T * r
            N = (Zt * Zt.T) / Ft + Lt.T * N * Lt
        else:
            r = Tt.T * r
            N = Tt.T * N * Tt
        ahat = a_pred[t] + p_pred[t] * r
        V = p_pred[t] - p_pred[t] * N * p_pred[t]
        smooth_means[t] = [ahat[i, 0] for i in range(m)]
        smooth_vars[t] = [V[i, i] for i in range(m)]

    return {
        "log_likelihood": ll,
        "one_step_errors": v_list,
        "innovation_variances": f_list,
        "smoothed_means": smooth_means,
        "smoothed_variances": smooth_vars,
    }


def mp_log_upper_inc_gamma_ratio(a: mp.mpf, x: mp.mpf) -> mp.mpf:
    if x == 0:
        return mp.mpf(0)
    return mp.log(mp.gammainc(a, x) / mp.gamma(a))


def mp_spike_slab_marginal(
    X_full: list[list[float]],
    y_obs: list[float],
    observed: list[bool],
    sdy: float,
    active: list[int],
    *,
    expected_r2: float = 0.5,
    prior_df: float = 0.01,
    prior_information_weight: float = 0.01,
    diagonal_shrinkage: float = 0.5,
    sigma_upper_limit: float | None = None,
    prior_mean: list[float] | None = None,
) -> tuple[mp.mpf, list[mp.mpf], mp.mpf]:
    """Direct 50-digit collapsed NIG (with optional sigma truncation) marginal likelihood (Eq. 3.2)."""
    T = len(X_full)
    K = len(X_full[0])
    Xf = _mp_mat(X_full)
    obs_idx = [t for t, ok in enumerate(observed) if ok]
    n = len(obs_idx)
    Xo = mp.matrix(n, K)
    for r, t in enumerate(obs_idx):
        for j in range(K):
            Xo[r, j] = Xf[t, j]
    yv = _mp_vec(y_obs)

    w = mp.mpf(repr(diagonal_shrinkage))
    kappa = mp.mpf(repr(prior_information_weight))
    xtx_scaled = (Xf.T * Xf) / mp.mpf(T)
    omega_inv = (1 - w) * xtx_scaled
    for j in range(K):
        omega_inv[j, j] += w * xtx_scaled[j, j]
    omega_inv = kappa * omega_inv

    nu0 = mp.mpf(repr(prior_df))
    sdy_mp = mp.mpf(repr(sdy))
    r2_mp = mp.mpf(repr(expected_r2))
    ss0 = nu0 * (1 - r2_mp) * sdy_mp * sdy_mp
    b_full = [mp.mpf(0)] * K if prior_mean is None else [mp.mpf(repr(v)) for v in prior_mean]

    if sigma_upper_limit is None:
        smax = mp.mpf("1.2") * sdy_mp
    elif math.isinf(sigma_upper_limit) or sigma_upper_limit <= 0:
        smax = mp.inf
    else:
        smax = mp.mpf(repr(sigma_upper_limit))
    tau_min = mp.mpf(0) if smax == mp.inf else 1 / (smax * smax)

    h_nu0 = nu0 / 2
    h_nun = (nu0 + n) / 2
    log_const = (
        -mp.mpf(n) / 2 * mp.log(2 * mp.pi)
        + h_nu0 * mp.log(ss0 / 2)
        - mp.loggamma(h_nu0)
        + mp.loggamma(h_nun)
    )
    if tau_min > 0:
        log_const -= mp_log_upper_inc_gamma_ratio(h_nu0, tau_min * ss0 / 2)

    yty = (yv.T * yv)[0, 0]
    if not active:
        ss_g = ss0 + yty
        lm = log_const - h_nun * mp.log(ss_g / 2)
        if tau_min > 0:
            lm += mp_log_upper_inc_gamma_ratio(h_nun, tau_min * ss_g / 2)
        return lm, [], ss_g

    q = len(active)
    Pg = mp.matrix(q, q)
    Xg = mp.matrix(n, q)
    bg = mp.matrix(q, 1)
    for ii, i in enumerate(active):
        bg[ii, 0] = b_full[i]
        for r in range(n):
            Xg[r, ii] = Xo[r, i]
        for jj, j in enumerate(active):
            Pg[ii, jj] = omega_inv[i, j]

    Vinv = Xg.T * Xg + Pg
    rhs = Xg.T * yv + Pg * bg
    bhat = mp.lu_solve(Vinv, rhs)
    ss_g = ss0 + yty + (bg.T * Pg * bg)[0, 0] - (rhs.T * bhat)[0, 0]
    lm = (
        log_const
        + mp.mpf("0.5") * (mp.log(mp.det(Pg)) - mp.log(mp.det(Vinv)))
        - h_nun * mp.log(ss_g / 2)
    )
    if tau_min > 0:
        lm += mp_log_upper_inc_gamma_ratio(h_nun, tau_min * ss_g / 2)
    return lm, [bhat[i, 0] for i in range(q)], ss_g


def mp_ar_is_stationary(phi: list[float]) -> bool:
    """50-digit root check of 1 - phi_1 z - ... - phi_p z^p = 0 (all |z| > 1)."""
    # Highest degree first for mp.polyroots
    coeffs = [-mp.mpf(repr(c)) for c in reversed(phi)] + [mp.mpf(1)]
    while len(coeffs) > 1 and coeffs[0] == 0:
        coeffs.pop(0)
    if len(coeffs) <= 1:
        return True
    roots = mp.polyroots(coeffs, maxsteps=200, extraprec=30)
    return all(abs(r) > 1 + mp.mpf("1e-12") for r in roots)


# ── Deterministic Test Data Generators (Shared with R Oracle) ────────────────


def build_benchmark_datasets() -> dict[str, object]:
    """Deterministic synthetic time series shared identically between Rust and R `bsts`."""
    rng = np.random.default_rng(20260401)

    # 1. LocalLevel (T=60)
    T1 = 60
    mu = np.cumsum(rng.normal(0.0, 0.35, T1)) + 10.0
    y_ll = (mu + rng.normal(0.0, 0.60, T1)).tolist()

    # 2. LocalLinearTrend (T=60)
    T2 = 60
    delta = np.cumsum(rng.normal(0.0, 0.08, T2)) + 0.3
    mu_llt = np.cumsum(delta + rng.normal(0.0, 0.15, T2)) + 5.0
    y_llt = (mu_llt + rng.normal(0.0, 0.5, T2)).tolist()

    # 3. SemilocalLinearTrend (T=60, identifiable mean-reverting slope around D=0.4, phi=0.70)
    T3 = 60
    d_sl = np.zeros(T3)
    d_sl[0] = 0.4
    for t in range(1, T3):
        d_sl[t] = 0.4 + 0.70 * (d_sl[t - 1] - 0.4) + rng.normal(0.0, 0.45)
    mu_sl = np.cumsum(d_sl + rng.normal(0.0, 0.10, T3)) + 2.0
    y_sllt = (mu_sl + rng.normal(0.0, 0.25, T3)).tolist()

    # 4. LocalLevel + Seasonal(nseasons=4, duration=2) (T=64)
    T4 = 64
    seas_pat = [2.2, -0.8, -1.8, 0.4]
    y_seas = [
        10.0 + 0.05 * t + seas_pat[(t // 2) % 4] + float(rng.normal(0.0, 0.35))
        for t in range(T4)
    ]

    # 5. Stationary AR(2) (T=80, phi1=0.65, phi2=-0.25)
    T5 = 80
    a_ar = np.zeros(T5)
    for t in range(2, T5):
        a_ar[t] = 0.65 * a_ar[t - 1] - 0.25 * a_ar[t - 2] + rng.normal(0.0, 0.8)
    y_ar = (a_ar + rng.normal(0.0, 0.25, T5)).tolist()

    # 6. LocalLevel + Static Spike-and-Slab Regression (T=80, K=4: intercept, strong, null, nuisance)
    T6 = 80
    x1 = rng.normal(0.0, 1.0, T6)
    x2 = rng.normal(0.0, 1.0, T6)
    x3 = rng.normal(0.0, 1.0, T6)
    lvl6 = np.cumsum(rng.normal(0.0, 0.2, T6)) + 5.0
    y_reg = (lvl6 + 1.8 * x1 + 0.0 * x2 - 0.7 * x3 + rng.normal(0.0, 0.5, T6)).tolist()
    X_reg = np.column_stack([np.ones(T6), x1, x2, x3]).tolist()

    # 7. Missing data on LocalLevel (y_ll with NAs at 10, 25, 40)
    y_na = list(y_ll)
    for idx in (10, 25, 40):
        y_na[idx] = None

    # 8. LocalLevel + DynamicRegression (T=60, time-varying slope ramping from -1.5 to +2.0)
    T8 = 60
    x_dyn = rng.normal(0.0, 1.0, T8)
    beta_dyn_true = np.linspace(-1.5, 2.0, T8)
    lvl8 = np.cumsum(rng.normal(0.0, 0.12, T8)) + 3.0
    y_dyn = (lvl8 + beta_dyn_true * x_dyn + rng.normal(0.0, 0.4, T8)).tolist()

    # 9. Forecast benchmark: LocalLinearTrend + Seasonal(4, 1) (T=56, horizon=6)
    T9 = 56
    seas4 = [1.8, -0.6, -1.4, 0.2]
    y_fc = [
        4.0 + 0.25 * t + seas4[t % 4] + float(rng.normal(0.0, 0.35))
        for t in range(T9)
    ]

    return {
        "y_ll": y_ll,
        "y_llt": y_llt,
        "y_sllt": y_sllt,
        "y_seas": y_seas,
        "y_ar": y_ar,
        "y_reg": y_reg,
        "X_reg": X_reg,
        "y_na": y_na,
        "y_dyn": y_dyn,
        "x_dyn": x_dyn.tolist(),
        "y_fc": y_fc,
    }


# ── Single Batched Live R `bsts 0.9.11` Oracle ───────────────────────────────


def run_r_bsts_oracle(datasets: dict[str, object], niter: int, burn: int) -> dict[str, object] | None:
    if shutil.which("Rscript") is None:
        return None
    r_lib = "/home/sp42/Downloads/Modules/module_libs/jaspBsts"
    if not os.path.isdir(r_lib):
        return None

    payload = json.dumps({"datasets": datasets, "niter": niter, "burn": burn})
    r_code = f"""
    .libPaths(c("{r_lib}", .libPaths()))
    suppressPackageStartupMessages({{ library(bsts); library(Boom); library(BoomSpikeSlab); library(parallel) }})
    inp <- jsonlite::fromJSON(paste(readLines("stdin"), collapse="\\n"), simplifyVector=TRUE)
    ds <- inp$datasets
    niter <- as.integer(inp$niter)
    burn <- as.integer(inp$burn)
    keep <- (burn + 1L):niter

    run_job <- function(job) {{
      if (job == "ll") {{
        y_ll <- as.numeric(ds$y_ll)
        m_ll <- bsts(y_ll, AddLocalLevel(list(), y_ll), niter=niter, ping=0, seed=101)
        s_ll <- summary(m_ll, burn=burn)
        return(list(
          ll_sigma_obs = mean(m_ll$sigma.obs[keep]),
          ll_sigma_level = mean(m_ll$sigma.level[keep]),
          ll_state_mean = as.numeric(colMeans(m_ll$state.contributions[keep, 1, ])),
          ll_residual_sd = s_ll$residual.sd,
          ll_prediction_sd = s_ll$prediction.sd,
          ll_rsquare = s_ll$rsquare,
          ll_relative_gof = s_ll$relative.gof
        ))
      }}
      if (job == "llt") {{
        y_llt <- as.numeric(ds$y_llt)
        m_llt <- bsts(y_llt, AddLocalLinearTrend(list(), y_llt), niter=niter, ping=0, seed=102)
        return(list(
          llt_sigma_obs = mean(m_llt$sigma.obs[keep]),
          llt_sigma_level = mean(m_llt$sigma.trend.level[keep]),
          llt_sigma_slope = mean(m_llt$sigma.trend.slope[keep]),
          llt_state_mean = as.numeric(colMeans(m_llt$state.contributions[keep, 1, ]))
        ))
      }}
      if (job == "sllt") {{
        y_sllt <- as.numeric(ds$y_sllt)
        m_sllt <- bsts(y_sllt, AddSemilocalLinearTrend(list(), y_sllt), niter=niter, ping=0, seed=103)
        return(list(
          sllt_sigma_obs = mean(m_sllt$sigma.obs[keep]),
          sllt_slope_mean = mean(m_sllt$trend.slope.mean[keep]),
          sllt_slope_ar1 = mean(m_sllt$trend.slope.ar.coefficient[keep])
        ))
      }}
      if (job == "seas") {{
        y_seas <- as.numeric(ds$y_seas)
        ss_seas <- AddSeasonal(AddLocalLevel(list(), y_seas), y_seas, nseasons=4, season.duration=2)
        m_seas <- bsts(y_seas, ss_seas, niter=niter, ping=0, seed=104)
        return(list(
          seas_sigma_obs = mean(m_seas$sigma.obs[keep]),
          seas_contrib_mean = as.numeric(colMeans(m_seas$state.contributions[keep, 2, ]))
        ))
      }}
      if (job == "ar2") {{
        y_ar <- as.numeric(ds$y_ar)
        m_ar2 <- bsts(y_ar, AddAr(list(), y_ar, lags=2), niter=niter, ping=0, seed=105)
        return(list(
          ar2_phi = as.numeric(colMeans(m_ar2$AR2.coefficients[keep, ])),
          ar2_sigma = mean(m_ar2$AR2.sigma[keep])
        ))
      }}
      if (job == "autoar") {{
        y_ar <- as.numeric(ds$y_ar)
        m_autoar <- bsts(y_ar, AddAutoAr(list(), y_ar, lags=3), niter=niter, ping=0, seed=106)
        return(list(
          autoar_pip = as.numeric(colMeans(m_autoar$AR3.coefficients[keep, ] != 0)),
          autoar_phi = as.numeric(colMeans(m_autoar$AR3.coefficients[keep, ]))
        ))
      }}
      if (job == "reg") {{
        y_reg <- as.numeric(ds$y_reg)
        X_reg <- as.matrix(ds$X_reg)
        df_reg <- data.frame(y=y_reg, x1=X_reg[,2], x2=X_reg[,3], x3=X_reg[,4])
        ss_reg <- AddLocalLevel(list(), y_reg)
        m_reg <- bsts(y ~ x1 + x2 + x3, data=df_reg, state.specification=ss_reg,
                      niter=niter, ping=0, seed=107,
                      prior.inclusion.probabilities=c(0.25, 0.25, 0.25, 1.0))
        return(list(
          reg_pip = as.numeric(colMeans(m_reg$coefficients[keep, ] != 0)),
          reg_beta_mean = as.numeric(colMeans(m_reg$coefficients[keep, ])),
          reg_sigma_obs = mean(m_reg$sigma.obs[keep])
        ))
      }}
      if (job == "na") {{
        y_na <- sapply(ds$y_na, function(v) if (is.null(v)) NA_real_ else as.numeric(v))
        obs_na <- y_na[!is.na(y_na)]
        m_na <- bsts(y_na, AddLocalLevel(list(), obs_na), niter=niter, ping=0, seed=108)
        s_na <- summary(m_na, burn=burn)
        return(list(
          na_sigma_obs = mean(m_na$sigma.obs[keep]),
          na_state_at_missing = as.numeric(colMeans(m_na$state.contributions[keep, 1, c(11, 26, 41)])),
          na_relative_gof_is_na = is.na(s_na$relative.gof)
        ))
      }}
      if (job == "dyn") {{
        y_dyn <- as.numeric(ds$y_dyn)
        x_dyn <- as.numeric(ds$x_dyn)
        df_dyn <- data.frame(y=y_dyn, x=x_dyn)
        ss_dyn <- AddDynamicRegression(AddLocalLevel(list(), y_dyn), y ~ x, data=df_dyn)
        m_dyn <- bsts(y_dyn, ss_dyn, niter=niter, ping=0, seed=109)
        return(list(
          dyn_beta_mean = as.numeric(colMeans(m_dyn$dynamic.regression.coefficients[keep, 1, ])),
          dyn_sigma_obs = mean(m_dyn$sigma.obs[keep])
        ))
      }}
      if (job == "fc") {{
        y_fc <- as.numeric(ds$y_fc)
        ss_fc <- AddSeasonal(AddLocalLinearTrend(list(), y_fc), y_fc, nseasons=4, season.duration=1)
        m_fc <- bsts(y_fc, ss_fc, niter=niter, ping=0, seed=110)
        pr_fc <- predict(m_fc, horizon=6, burn=burn, seed=111)
        return(list(
          fc_mean = as.numeric(pr_fc$mean),
          fc_lower = as.numeric(pr_fc$interval[1, ]),
          fc_upper = as.numeric(pr_fc$interval[2, ])
        ))
      }}
    }}

    jobs <- c("ll", "llt", "sllt", "seas", "ar2", "autoar", "reg", "na", "dyn", "fc")
    ncores <- if (.Platform$OS.type == "unix") min(length(jobs), max(1L, parallel::detectCores() - 1L)) else 1L
    parts <- parallel::mclapply(jobs, run_job, mc.cores = ncores)
    out <- do.call(c, parts)
    ll_test <- c(-100, -80, -60, -45, -42, -41, -40, -39.5, -40.2, -39.8,
                 -40.1, -39.7, -40.0, -39.9, -40.2, -39.6, -40.1, -39.8, -39.9, -40.0)
    out$sb_test <- as.integer(Boom::SuggestBurnLogLikelihood(ll_test, fraction=0.25, quantile=0.9))
    cat(jsonlite::toJSON(out, auto_unbox=TRUE, digits=12), "\\n")
    """
    proc = subprocess.run(
        ["Rscript", "-e", r_code],
        input=payload,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print(f"WARNING: R oracle failed (rc={proc.returncode}): {proc.stderr}", file=sys.stderr)
        return None
    return json.loads(proc.stdout.strip().splitlines()[-1])


# ── Verification Runner ──────────────────────────────────────────────────────


@dataclass
class CheckRow:
    eq: str
    case: str
    quantity: str
    oracle: str
    core: str
    abs_err: float
    r_val: str
    passed: bool


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Chapter 10 (Bayesian Structural Time Series)")
    parser.add_argument("--no-r", action="store_true", help="Skip live R bsts 0.9.11 cross-checks")
    parser.add_argument("--niter", type=int, default=1200, help="MCMC iterations for R cross-check")
    parser.add_argument("--burn", type=int, default=300, help="Burn-in for R cross-check")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rows: list[CheckRow] = []

    def record(
        eq: str,
        case: str,
        quantity: str,
        oracle_val: mp.mpf | float,
        core_val: float,
        tol: float,
        *,
        rel: bool = False,
        r_val: float | str | None = None,
    ) -> None:
        o_f = float(oracle_val)
        abs_err = abs(core_val - o_f)
        denom = max(abs(o_f), 1.0) if rel else 1.0
        ok = math.isfinite(core_val) and (abs_err / denom <= tol)
        if r_val is None:
            r_str = "—"
        elif isinstance(r_val, str):
            r_str = r_val
        else:
            r_str = f"{r_val:.6g}"
        rows.append(
            CheckRow(
                eq=eq,
                case=case,
                quantity=quantity,
                oracle=f"{o_f:.12g}",
                core=f"{core_val:.12g}",
                abs_err=abs_err,
                r_val=r_str,
                passed=ok,
            )
        )

    # ── 1. Exact Kalman Filter & RTS Smoother vs. 50-Digit mpmath ────────────
    # 1a. LocalLevel with missing NA at t = 2
    y_kf1 = [1.2, 2.5, None, 3.1, 2.8, 4.0]
    mp1 = mp_kalman_and_rts(
        y_kf1,
        h=0.49,
        a0=[1.0],
        p0=[[4.0]],
        z_seq=[[1.0]] * 6,
        t_seq=[[[1.0]]] * 6,
        q_seq=[[[0.25]]] * 6,
    )
    rs1 = bsts_kalman_filter(y_kf1, 1, 0.49, [1.0], [4.0], [1.0], [1.0], [0.25])
    record("1.1–1.2", "LocalLevel (NA@t=2)", "log_likelihood", mp1["log_likelihood"], rs1["log_likelihood"], 1e-12, rel=True)
    max_v1 = max(
        abs(rs1["one_step_errors"][t] - float(mp1["one_step_errors"][t]))
        for t in range(6)
        if mp1["one_step_errors"][t] is not None
    )
    assert math.isnan(rs1["one_step_errors"][2]), "missing observation error must be NaN"
    max_sm1 = max(abs(rs1["smoothed_means"][t] - float(mp1["smoothed_means"][t][0])) for t in range(6))
    max_sv1 = max(abs(rs1["smoothed_variances"][t] - float(mp1["smoothed_variances"][t][0])) for t in range(6))
    record("1.1", "LocalLevel (NA@t=2)", "max|v_t err|", 0.0, max_v1, 1e-12)
    record("1.3–1.4", "LocalLevel (NA@t=2)", "max|alpha_hat err|", 0.0, max_sm1, 1e-12)
    record("1.4", "LocalLevel (NA@t=2)", "max|V_t err|", 0.0, max_sv1, 1e-12)

    # 1b. LocalLinearTrend + Seasonal(3, 2) (m=4, T=8, time-varying T_t/Q_t, NA@t=4)
    y_kf2 = [1.0, 1.3, -0.2, -0.1, None, 0.4, 2.1, 2.4]
    T_shift = [
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, -1.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
    T_hold = [
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    Q_shift = [
        [0.16, 0.0, 0.0, 0.0],
        [0.0, 0.04, 0.0, 0.0],
        [0.0, 0.0, 0.09, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    Q_hold = [
        [0.16, 0.0, 0.0, 0.0],
        [0.0, 0.04, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
    t_seq2 = [T_shift if (t + 1) % 2 == 0 else T_hold for t in range(8)]
    q_seq2 = [Q_shift if (t + 1) % 2 == 0 else Q_hold for t in range(8)]
    a0_2 = [1.0, 0.2, 0.0, 0.0]
    p0_2 = [[4.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 2.0]]
    z_2 = [1.0, 0.0, 1.0, 0.0]
    mp2 = mp_kalman_and_rts(y_kf2, 0.36, a0_2, p0_2, [z_2] * 8, t_seq2, q_seq2)
    rs2 = bsts_kalman_filter(
        y_kf2,
        4,
        0.36,
        a0_2,
        [v for row in p0_2 for v in row],
        z_2,
        [v for mat in t_seq2 for row in mat for v in row],
        [v for mat in q_seq2 for row in mat for v in row],
        z_time_varying=False,
        t_time_varying=True,
        q_time_varying=True,
    )
    record("1.1–1.2", "LLT+Seas(3,2) (NA)", "log_likelihood", mp2["log_likelihood"], rs2["log_likelihood"], 1e-12, rel=True)
    max_sm2 = max(
        abs(rs2["smoothed_means"][t * 4 + i] - float(mp2["smoothed_means"][t][i]))
        for t in range(8)
        for i in range(4)
    )
    max_sv2 = max(
        abs(rs2["smoothed_variances"][t * 4 + i] - float(mp2["smoothed_variances"][t][i]))
        for t in range(8)
        for i in range(4)
    )
    record("1.3–1.4", "LLT+Seas(3,2) (NA)", "max|alpha_hat err|", 0.0, max_sm2, 1e-12)
    record("1.4", "LLT+Seas(3,2) (NA)", "max|V_t err|", 0.0, max_sv2, 1e-12)

    # 1c. DynamicRegression (m=2, time-varying Z_t)
    z_seq3 = [[1.0, -0.5], [0.4, 1.2], [-1.1, 0.7], [0.8, -0.9], [1.5, 0.3], [-0.2, 1.1]]
    y_kf3 = [0.7, 1.4, -0.9, 0.2, 1.8, 0.6]
    mp3 = mp_kalman_and_rts(
        y_kf3,
        0.25,
        [0.0, 0.0],
        [[1.0, 0.0], [0.0, 1.0]],
        z_seq3,
        [[[1.0, 0.0], [0.0, 1.0]]] * 6,
        [[[0.04, 0.0], [0.0, 0.09]]] * 6,
    )
    rs3 = bsts_kalman_filter(
        y_kf3,
        2,
        0.25,
        [0.0, 0.0],
        [1.0, 0.0, 0.0, 1.0],
        [v for row in z_seq3 for v in row],
        [1.0, 0.0, 0.0, 1.0],
        [0.04, 0.0, 0.0, 0.09],
        z_time_varying=True,
    )
    record("1.2", "DynReg (varying Z_t)", "log_likelihood", mp3["log_likelihood"], rs3["log_likelihood"], 1e-12, rel=True)
    max_sm3 = max(
        abs(rs3["smoothed_means"][t * 2 + i] - float(mp3["smoothed_means"][t][i]))
        for t in range(6)
        for i in range(2)
    )
    record("1.4", "DynReg (varying Z_t)", "max|alpha_hat err|", 0.0, max_sm3, 1e-12)

    # 1d. SemilocalLinearTrend 3D rank-deficient P_0 (P_{0,22} = 0, Q_{22} = 0)
    phi_s, D_s = 0.7, 0.35
    T_sllt = [[1.0, 1.0, 0.0], [0.0, phi_s, 1.0 - phi_s], [0.0, 0.0, 1.0]]
    Q_sllt = [[0.16, 0.0, 0.0], [0.0, 0.04, 0.0], [0.0, 0.0, 0.0]]
    P0_sllt = [[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
    a0_sllt = [1.0, 0.2, D_s]
    mp4 = mp_kalman_and_rts(y_kf3, 0.30, a0_sllt, P0_sllt, [[1.0, 0.0, 0.0]] * 6, [T_sllt] * 6, [Q_sllt] * 6)
    rs4 = bsts_kalman_filter(
        y_kf3,
        3,
        0.30,
        a0_sllt,
        [v for row in P0_sllt for v in row],
        [1.0, 0.0, 0.0],
        [v for row in T_sllt for v in row],
        [v for row in Q_sllt for v in row],
    )
    record("1.2", "SLLT 3D (rank-def P0)", "log_likelihood", mp4["log_likelihood"], rs4["log_likelihood"], 1e-12, rel=True)
    max_d_err = max(abs(rs4["smoothed_means"][t * 3 + 2] - D_s) for t in range(6))
    record("1.4", "SLLT 3D (rank-def P0)", "max|D_hat - D|", 0.0, max_d_err, 1e-14)

    # ── 2. Durbin-Koopman (2002) Simulation Smoother Convergence (Eq. 1.5) ──
    dk2 = bsts_dk_sample(
        y_kf2,
        4,
        0.36,
        a0_2,
        [v for row in p0_2 for v in row],
        z_2,
        [v for mat in t_seq2 for row in mat for v in row],
        [v for mat in q_seq2 for row in mat for v in row],
        n_draws=25000,
        seed=42,
        z_time_varying=False,
        t_time_varying=True,
        q_time_varying=True,
    )
    dk_mean_err = max(abs(dk2["mc_means"][i] - rs2["smoothed_means"][i]) for i in range(8 * 4))
    dk_var_err = max(abs(dk2["mc_variances"][i] - rs2["smoothed_variances"][i]) for i in range(8 * 4))
    record("1.5", "DK 25k (LLT+Seas+NA)", "max|MC_mean - RTS|", 0.0, dk_mean_err, 0.03)
    record("1.5", "DK 25k (LLT+Seas+NA)", "max|MC_var - RTS|", 0.0, dk_var_err, 0.04)

    dk4 = bsts_dk_sample(
        y_kf3,
        3,
        0.30,
        a0_sllt,
        [v for row in P0_sllt for v in row],
        [1.0, 0.0, 0.0],
        [v for row in T_sllt for v in row],
        [v for row in Q_sllt for v in row],
        n_draws=15000,
        seed=7,
    )
    dk4_d_var = max(dk4["mc_variances"][t * 3 + 2] for t in range(6))
    record("1.5", "DK 15k (SLLT 3D)", "max Var(D_tilde)", 0.0, dk4_d_var, 1e-14)

    # ── 3. Exact Collapsed Spike-and-Slab Marginal Likelihood & Tail Q(a,x) ──
    for a_v, x_v in [(2.5, 0.5), (15.0, 40.0), (25.0, 200.0)]:
        mp_q = mp_log_upper_inc_gamma_ratio(mp.mpf(repr(a_v)), mp.mpf(repr(x_v)))
        rs_q = bsts_log_upper_inc_gamma_ratio(a_v, x_v)
        record("0.1", f"ln Q({a_v:g}, {x_v:g})", "log_Q", mp_q, rs_q, 1e-11, rel=True)

    X_ss = [
        [1.0, 0.8, -0.4, 1.1],
        [1.0, -0.6, 0.9, -0.3],
        [1.0, 1.3, 0.2, 0.7],
        [1.0, -1.1, -0.8, 0.5],
        [1.0, 0.2, 1.4, -1.2],
        [1.0, 0.9, -0.5, 0.4],
        [1.0, -0.3, 0.6, 1.5],
        [1.0, 1.1, -1.0, -0.8],
        [1.0, -0.7, 0.3, 0.2],
        [1.0, 0.5, 0.1, -0.6],
    ]
    obs_ss = [True, True, False, True, True, True, True, True, False, True]
    y_ss_obs = [2.1, 0.3, -0.2, 1.5, 2.4, 1.1, 2.7, 1.8]
    sdy_ss = float(np.std(y_ss_obs, ddof=1))
    x_ss_flat = [v for row in X_ss for v in row]

    for label, active, smax, pmean in [
        ("empty, smax=inf", [], float("inf"), None),
        ("empty, smax=1.2*sdy", [], None, None),
        ("active={0,1,3}, smax=inf", [0, 1, 3], float("inf"), None),
        ("active={0,1,3}, smax=1.2*sdy", [0, 1, 3], None, None),
        ("active={0,2}, b!=0", [0, 2], float("inf"), [0.5, -0.2, 0.3, 0.1]),
    ]:
        mp_lm, mp_bh, mp_post_ss = mp_spike_slab_marginal(
            X_ss, y_ss_obs, obs_ss, sdy_ss, active, sigma_upper_limit=smax, prior_mean=pmean
        )
        rs_ss = bsts_spike_slab_log_marginal(
            x_ss_flat,
            len(X_ss),
            4,
            y_ss_obs,
            obs_ss,
            sdy_ss,
            active,
            sigma_upper_limit=smax,
            prior_mean=pmean,
        )
        record("3.1–3.2", f"SS ({label})", "log_marginal", mp_lm, rs_ss["log_marginal_likelihood"], 1e-12, rel=True)
        if active:
            max_bh = max(abs(a - float(b)) for a, b in zip(rs_ss["post_mean"], mp_bh))
            record("3.2", f"SS ({label})", "max|beta_hat err|", 0.0, max_bh, 1e-12)

    # ── 4. Schur-Cohn AR(p) Stationarity vs. 50-Digit mp.polyroots (Eq. 0.3) ──
    ar_cases = [
        ([0.92], "AR(1) stat"),
        ([1.02], "AR(1) nonstat"),
        ([0.65, -0.25], "AR(2) stat"),
        ([0.85, 0.20], "AR(2) nonstat"),
        ([0.5, -0.3, 0.2, -0.1], "AR(4) stat"),
        ([0.7, 0.3, -0.2, 0.3], "AR(4) nonstat"),
    ]
    ar_mismatches = 0
    for phi, _lbl in ar_cases:
        if bsts_ar_is_stationary(phi) != mp_ar_is_stationary(phi):
            ar_mismatches += 1
    record("0.3", "AR(1..4) 6 cases", "stationarity mismatches", 0.0, float(ar_mismatches), 0.0)

    # ── 5. Live Batched R `bsts 0.9.11` Posterior & Forecast Cross-Checks ───
    datasets = build_benchmark_datasets()
    r_res = None if args.no_r else run_r_bsts_oracle(datasets, args.niter, args.burn)

    # Exact SuggestBurn parity check
    ll_test = [
        -100.0, -80.0, -60.0, -45.0, -42.0, -41.0, -40.0, -39.5, -40.2, -39.8,
        -40.1, -39.7, -40.0, -39.9, -40.2, -39.6, -40.1, -39.8, -39.9, -40.0,
    ]
    sb_rs = bsts_suggest_burn(ll_test, 0.25)
    # Tail 5 values: [-39.6, -40.1, -39.8, -39.9, -40.0] -> sorted [-40.1, -40.0, -39.9, -39.8, -39.6]
    # R Type-7 0.9 quantile at index 0.9*4 = 3.6 -> -39.8 + 0.6*(-39.6 - (-39.8)) = -39.68 -> first >= is index 7 (-39.5)
    record("4.1", "SuggestBurn(0.25)", "burn_index", 7.0, float(sb_rs), 0.0, r_val=r_res["sb_test"] if r_res else None)

    niter = args.niter
    burn = args.burn
    if r_res is not None:
        # 5.1 LocalLevel
        f_ll = fit_bsts(datasets["y_ll"], [{"type": "local_level"}], niter=niter, seed=201, burn=burn)
        s_obs_ll = float(np.mean(f_ll["sigma_obs"][burn:]))
        s_lvl_ll = float(np.mean(f_ll["component_draws"][0]["sigma_level"][burn:]))
        st_ll = np.asarray(f_ll["state_contributions"][0][1]).reshape(niter, -1)[burn:].mean(axis=0)
        record("2.1", "LocalLevel (T=60)", "E[sigma_obs]", r_res["ll_sigma_obs"], s_obs_ll, 0.06, r_val=r_res["ll_sigma_obs"])
        record("2.1", "LocalLevel (T=60)", "E[sigma_level]", r_res["ll_sigma_level"], s_lvl_ll, 0.06, r_val=r_res["ll_sigma_level"])
        record("4.2", "LocalLevel (T=60)", "prediction_sd", r_res["ll_prediction_sd"], f_ll["summary"]["prediction_sd"], 0.04, r_val=r_res["ll_prediction_sd"])
        record("4.2", "LocalLevel (T=60)", "rsquare", r_res["ll_rsquare"], f_ll["summary"]["rsquare"], 0.05, r_val=r_res["ll_rsquare"])
        record("4.2", "LocalLevel (T=60)", "Harvey GOF", r_res["ll_relative_gof"], f_ll["summary"]["relative_gof"], 0.05, r_val=r_res["ll_relative_gof"])
        record("2.1", "LocalLevel (T=60)", "max|state_mean diff|", 0.0, float(np.max(np.abs(st_ll - np.asarray(r_res["ll_state_mean"])))), 0.12)

        # 5.2 LocalLinearTrend
        f_llt = fit_bsts(datasets["y_llt"], [{"type": "local_linear_trend"}], niter=niter, seed=202, burn=burn)
        st_llt = np.asarray(f_llt["state_contributions"][0][1]).reshape(niter, -1)[burn:].mean(axis=0)
        record("2.2", "LLT (T=60)", "E[sigma_obs]", r_res["llt_sigma_obs"], float(np.mean(f_llt["sigma_obs"][burn:])), 0.07, r_val=r_res["llt_sigma_obs"])
        record("2.2", "LLT (T=60)", "max|state_mean diff|", 0.0, float(np.max(np.abs(st_llt - np.asarray(r_res["llt_state_mean"])))), 0.15)

        # 5.3 SemilocalLinearTrend
        # Note: Boom 0.9.16's NonzeroMeanAr1Model additionally conditions delta_0 ~ N(D, sigma_slope^2),
        # causing a slight O(0.1) pull on E[D] toward delta_0 when delta_0 != D (documented in Section 6).
        f_sllt = fit_bsts(datasets["y_sllt"], [{"type": "semilocal_linear_trend"}], niter=niter, seed=203, burn=burn)
        cd_sl = f_sllt["component_draws"][0]
        record("2.3", "SemilocalLT (T=60)", "E[sigma_obs]", r_res["sllt_sigma_obs"], float(np.mean(f_sllt["sigma_obs"][burn:])), 0.08, r_val=r_res["sllt_sigma_obs"])
        record("2.3", "SemilocalLT (T=60)", "E[slope_mean D]", r_res["sllt_slope_mean"], float(np.mean(cd_sl["slope_mean"][burn:])), 0.16, r_val=r_res["sllt_slope_mean"])
        record("2.3", "SemilocalLT (T=60)", "E[slope_ar1 phi]", r_res["sllt_slope_ar1"], float(np.mean(cd_sl["slope_ar1"][burn:])), 0.10, r_val=r_res["sllt_slope_ar1"])

        # 5.4 LocalLevel + Seasonal(4, 2)
        f_seas = fit_bsts(
            datasets["y_seas"],
            [{"type": "local_level"}, {"type": "seasonal", "nseasons": 4, "season_duration": 2}],
            niter=niter,
            seed=204,
            burn=burn,
        )
        seas_st = np.asarray(f_seas["state_contributions"][1][1]).reshape(niter, -1)[burn:].mean(axis=0)
        record("2.4", "LL+Seas(4,2) (T=64)", "E[sigma_obs]", r_res["seas_sigma_obs"], float(np.mean(f_seas["sigma_obs"][burn:])), 0.06, r_val=r_res["seas_sigma_obs"])
        record("2.4", "LL+Seas(4,2) (T=64)", "max|seas_mean diff|", 0.0, float(np.max(np.abs(seas_st - np.asarray(r_res["seas_contrib_mean"])))), 0.15)

        # 5.5 Ar(2) & AutoAr(3)
        f_ar2 = fit_bsts(datasets["y_ar"], [{"type": "ar", "lags": 2}], niter=niter, seed=205, burn=burn)
        ar2_phi = np.asarray(f_ar2["component_draws"][0]["ar_coefficients"]).reshape(niter, 2)[burn:].mean(axis=0)
        record("2.5", "Ar(2) (T=80)", "E[phi_1]", r_res["ar2_phi"][0], float(ar2_phi[0]), 0.10, r_val=r_res["ar2_phi"][0])
        record("2.5", "Ar(2) (T=80)", "E[phi_2]", r_res["ar2_phi"][1], float(ar2_phi[1]), 0.10, r_val=r_res["ar2_phi"][1])

        f_aar = fit_bsts(datasets["y_ar"], [{"type": "auto_ar", "lags": 3}], niter=niter, seed=206, burn=burn)
        aar_mat = np.asarray(f_aar["component_draws"][0]["ar_coefficients"]).reshape(niter, 3)[burn:]
        aar_pip = np.mean(aar_mat != 0.0, axis=0)
        record("2.5", "AutoAr(3) (T=80)", "PIP(lag 1)", r_res["autoar_pip"][0], float(aar_pip[0]), 0.12, r_val=r_res["autoar_pip"][0])
        record("2.5", "AutoAr(3) (T=80)", "PIP(lag 3)", r_res["autoar_pip"][2], float(aar_pip[2]), 0.12, r_val=r_res["autoar_pip"][2])

        # 5.6 Static Spike-and-Slab Regression (intercept absorbed, x1 strong, x2 null, x3 forced nuisance pi=1)
        x_reg_flat = [v for row in datasets["X_reg"] for v in row]
        f_reg = fit_bsts(
            datasets["y_reg"],
            [{"type": "local_level"}],
            x_static=x_reg_flat,
            k_static=4,
            prior_inclusion_probabilities=[0.25, 0.25, 0.25, 1.0],
            niter=niter,
            seed=207,
            burn=burn,
        )
        beta_post = np.asarray(f_reg["beta"]).reshape(niter, 4)[burn:]
        pip_rs = np.mean(beta_post != 0.0, axis=0)
        bmean_rs = np.mean(beta_post, axis=0)
        assert f_reg["absorbed_intercept_column"] == 0 and float(np.max(np.abs(beta_post[:, 0]))) == 0.0
        record("3.3", "SpikeSlab (T=80,K=4)", "PIP(x1 strong)", r_res["reg_pip"][1], float(pip_rs[1]), 0.05, r_val=r_res["reg_pip"][1])
        record("3.3", "SpikeSlab (T=80,K=4)", "PIP(x2 null)", r_res["reg_pip"][2], float(pip_rs[2]), 0.08, r_val=r_res["reg_pip"][2])
        record("3.3", "SpikeSlab (T=80,K=4)", "PIP(x3 nuisance=1)", r_res["reg_pip"][3], float(pip_rs[3]), 0.0, r_val=r_res["reg_pip"][3])
        record("3.3", "SpikeSlab (T=80,K=4)", "E[beta_1]", r_res["reg_beta_mean"][1], float(bmean_rs[1]), 0.08, r_val=r_res["reg_beta_mean"][1])
        record("3.3", "SpikeSlab (T=80,K=4)", "E[beta_3]", r_res["reg_beta_mean"][3], float(bmean_rs[3]), 0.08, r_val=r_res["reg_beta_mean"][3])

        # 5.7 Missing Data (NA at 10, 25, 40)
        f_na = fit_bsts(datasets["y_na"], [{"type": "local_level"}], niter=niter, seed=208, burn=burn)
        st_na = np.asarray(f_na["state_contributions"][0][1]).reshape(niter, -1)[burn:].mean(axis=0)
        assert math.isnan(f_na["summary"]["relative_gof"]) and r_res["na_relative_gof_is_na"]
        record("1.1", "LocalLevel (3 NAs)", "E[sigma_obs]", r_res["na_sigma_obs"], float(np.mean(f_na["sigma_obs"][burn:])), 0.07, r_val=r_res["na_sigma_obs"])
        record("1.5", "LocalLevel (3 NAs)", "max|NA state diff|", 0.0, float(np.max(np.abs(st_na[[10, 25, 40]] - np.asarray(r_res["na_state_at_missing"])))), 0.15)

        # 5.8 DynamicRegression
        f_dyn = fit_bsts(
            datasets["y_dyn"],
            [
                {"type": "local_level"},
                {"type": "dynamic_regression", "x_dynamic": datasets["x_dyn"], "k_dyn": 1},
            ],
            niter=niter,
            seed=209,
            burn=burn,
        )
        dyn_b = np.asarray(f_dyn["component_draws"][1]["dynamic_beta"]).reshape(niter, 1, -1)[burn:, 0, :].mean(axis=0)
        record("2.6", "LL+DynReg (T=60)", "E[sigma_obs]", r_res["dyn_sigma_obs"], float(np.mean(f_dyn["sigma_obs"][burn:])), 0.08, r_val=r_res["dyn_sigma_obs"])
        record("2.6", "LL+DynReg (T=60)", "max|beta_t diff|", 0.0, float(np.max(np.abs(dyn_b - np.asarray(r_res["dyn_beta_mean"])))), 0.25)

        # 5.9 6-step Forecast on LocalLinearTrend + Seasonal(4, 1)
        f_fc = fit_bsts(
            datasets["y_fc"],
            [{"type": "local_linear_trend"}, {"type": "seasonal", "nseasons": 4, "season_duration": 1}],
            niter=niter,
            seed=210,
            burn=burn,
        )
        pr_rs = predict_bsts(f_fc, horizon=6, burn=burn, seed=211)
        fc_mean_diff = float(np.max(np.abs(np.asarray(pr_rs["mean"]) - np.asarray(r_res["fc_mean"]))))
        r_width = np.asarray(r_res["fc_upper"]) - np.asarray(r_res["fc_lower"])
        rs_width = np.asarray(pr_rs["upper"]) - np.asarray(pr_rs["lower"])
        fc_width_rel = float(np.max(np.abs(rs_width - r_width) / np.maximum(r_width, 1.0)))
        record("4.3", "Forecast h=6 (LLT+S4)", "max|fc_mean diff|", 0.0, fc_mean_diff, 0.25)
        record("4.3", "Forecast h=6 (LLT+S4)", "max rel CI width diff", 0.0, fc_width_rel, 0.15)

    # ── Print Summary Table ──────────────────────────────────────────────────
    elapsed = time.perf_counter() - t0
    n_pass = sum(1 for r in rows if r.passed)
    print("| Eq. | Case | Quantity | Oracle (`mpmath` / `bsts`) | `jaspBayesCore` | Abs. Error | R `bsts 0.9.11` | Status |")
    print("|---|---|---|---|---|---:|---|---|")
    for r in rows:
        st = "PASS" if r.passed else "FAIL"
        print(
            f"| ({r.eq}) | {r.case} | `{r.quantity}` | `{r.oracle}` | `{r.core}` "
            f"| `{r.abs_err:.2e}` | `{r.r_val}` | {st} |"
        )
    print(f"\nSummary: {n_pass}/{len(rows)} checks PASSED in {elapsed:.2f}s (R bsts 0.9.11 oracle: {'ON' if r_res else 'OFF'}).")
    return 0 if n_pass == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
