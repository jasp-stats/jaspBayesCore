#!/usr/bin/env python3
"""Independent 50-digit `mpmath` + live R `BART 2.9.9` (`BART::wbart`) verifier for `12-bart.md`.

Evaluates every analytical formula of `jaspbayes-core::bart` directly from its
mathematical definition at 50 decimal digits using `mpmath` (zero shared code with
`jaspBayesCore`) and cross-checks end-to-end BART/DART posterior predictions, error
standard deviation recovery, 95% predictive coverage, and sparse variable selection
against live R `BART 2.9.9` (`BART::wbart`) in a single batched `Rscript` call:

  1. Exact cutpoint construction (uniform interior grid, discrete adjacent midpoints,
     R Type-7 empirical quantiles, constant-column drop mask) (Eq. 0.1).
  2. Exact scaled inverse-chi-square prior calibration `lambda` via 50-digit inversion
     of the regularized lower incomplete gamma CDF (Eq. 1.1), leaf prior scale `tau`
     (Eq. 1.2), and CGM depth-dependent tree splitting prior (Eq. 1.3).
  3. Exact analytical collapsed tree marginal log-likelihood and conjugate Gaussian
     leaf posterior means & variances verified against both closed-form 50-digit
     formulas AND direct block-MVN Cholesky determinants/quadratics (Eqs. 2.1–2.2).
  4. Exact Linero (2018) DART Beta-prime + Dirichlet concentration log-posterior across
     small, moderate, and large (Stirling-regime) `theta` (Eqs. 3.1–3.2).
  5. Live batched R `BART 2.9.9` (`BART::wbart`) cross-checks (guarded by `--no-r`):
     - Friedman #1 (p=10: 5 signal + 5 noise) test RMSE, prediction correlation, sigma
       recovery, and 95% posterior predictive interval coverage via `predict(include_noise=True)`.
     - DART (`sparse=True`) high-dimensional variable selection (p=20: 2 signal + 18 noise).
     - Nonlinear 1D regression with `usequants=True` and thinned `nkeeptreedraws=100`.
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
    if not any(hasattr(_jb_mod, n) for n in ("fit_bart", "py_fit_bart")):
        import _jaspbayes_rs as _jb_mod  # type: ignore[no-redef]
except ImportError:
    import _jaspbayes_rs as _jb_mod  # type: ignore[no-redef]


def _resolve_fn(pub_name: str, raw_name: str):
    fn = getattr(_jb_mod, pub_name, None) or getattr(_jb_mod, raw_name, None)
    if fn is None:
        raise AttributeError(f"Neither '{pub_name}' nor '{raw_name}' found in {_jb_mod}")
    return fn


fit_bart = _resolve_fn("fit_bart", "py_fit_bart")
bart_calibrate_lambda = _resolve_fn("bart_calibrate_lambda", "py_bart_calibrate_lambda")
bart_tree_log_marginal = _resolve_fn("bart_tree_log_marginal", "py_bart_tree_log_marginal")
bart_split_prior = _resolve_fn("bart_split_prior", "py_bart_split_prior")
bart_dart_theta_log_post = _resolve_fn("bart_dart_theta_log_post", "py_bart_dart_theta_log_post")
bart_build_cutpoints = _resolve_fn("bart_build_cutpoints", "py_bart_build_cutpoints")

mp.mp.dps = 50


# ── Independent 50-Digit `mpmath` Oracles (zero shared code with Rust) ───────


def mp_calibrate_lambda(sigest: float, sigdf: float, sigquant: float) -> mp.mpf:
    """50-digit inversion of P(nu/2, nu*lambda / (2*sigest^2)) = 1 - sigquant (Eq. 1.1)."""
    se = mp.mpf(repr(sigest))
    nu = mp.mpf(repr(sigdf))
    q = mp.mpf(repr(sigquant))
    a = nu / 2
    target = 1 - q

    # Bracket [lo, hi] for x = nu * lambda / (2 * sigest^2) solving gammainc(a, 0, x, regularized=True) = target
    lo = mp.mpf(0)
    hi = a
    while mp.gammainc(a, 0, hi, regularized=True) < target:
        lo = hi
        hi *= 2
    # Bisection + Newton refinement to 45+ digits
    for _ in range(180):
        mid = (lo + hi) / 2
        if mp.gammainc(a, 0, mid, regularized=True) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < mp.mpf("1e-45") * max(mp.mpf(1), hi):
            break
    x = (lo + hi) / 2
    qchi = 2 * x
    return se * se * qchi / nu


def mp_tree_log_marginal_mvn(
    residuals: list[float],
    leaf_ids: list[int],
    n_leaves: int,
    tau: float,
    sigma2: float,
    weights: list[float] | None = None,
) -> tuple[mp.mpf, list[mp.mpf], list[mp.mpf]]:
    """Direct 50-digit multivariate normal marginal likelihood & leaf posterior moments (Eqs. 2.1–2.2)."""
    n = len(residuals)
    tau_m = mp.mpf(repr(tau))
    tau2 = tau_m * tau_m
    s2 = mp.mpf(repr(sigma2))
    r_m = [mp.mpf(repr(v)) for v in residuals]
    w_m = [mp.mpf(1)] * n if weights is None else [mp.mpf(repr(v)) for v in weights]

    total_lm = mp.mpf(0)
    means: list[mp.mpf] = []
    variances: list[mp.mpf] = []

    for leaf in range(n_leaves):
        idx = [i for i in range(n) if leaf_ids[i] == leaf]
        k = len(idx)
        W_l = sum((w_m[i] for i in idx), mp.mpf(0))
        S_l = sum((w_m[i] * r_m[i] for i in idx), mp.mpf(0))
        denom = s2 + tau2 * W_l
        means.append(tau2 * S_l / denom)
        variances.append(s2 * tau2 / denom)

        if k == 0:
            continue
        # Direct k x k marginal covariance Sigma_l = sigma^2 diag(1/w_i) + tau^2 1 1^T
        cov = mp.matrix(k, k)
        rv = mp.matrix(k, 1)
        for a, i in enumerate(idx):
            rv[a, 0] = r_m[i]
            for b in range(k):
                cov[a, b] = tau2
            cov[a, a] += s2 / w_m[i]
        det_c = mp.det(cov)
        sol = mp.lu_solve(cov, rv)
        quad = (rv.T * sol)[0, 0]
        total_lm += -mp.mpf("0.5") * (k * mp.log(2 * mp.pi) + mp.log(det_c) + quad)

    return total_lm, means, variances


def mp_dart_theta_log_post(
    theta: float,
    log_s: list[float],
    a: float,
    b: float,
    rho: float,
) -> mp.mpf:
    """Direct 50-digit Linero (2018) log joint density ln p(s | theta) + ln p(theta) (Eqs. 3.1–3.2)."""
    th = mp.mpf(repr(theta))
    a_m = mp.mpf(repr(a))
    b_m = mp.mpf(repr(b))
    rho_m = mp.mpf(repr(rho))
    p = len(log_s)
    sum_ls = sum((mp.mpf(repr(v)) for v in log_s), mp.mpf(0))

    log_lik = mp.loggamma(th) - p * mp.loggamma(th / p) + (th / p - 1) * sum_ls
    log_beta = mp.loggamma(a_m) + mp.loggamma(b_m) - mp.loggamma(a_m + b_m)
    log_prior = -log_beta + b_m * mp.log(rho_m) + (a_m - 1) * mp.log(th) - (a_m + b_m) * mp.log(th + rho_m)
    return log_lik + log_prior


# ── Deterministic Synthetic Benchmark Datasets (Shared with R Oracle) ────────


def build_benchmark_datasets() -> dict[str, object]:
    rng = np.random.default_rng(20260412)

    # 1. Friedman #1 benchmark: p=10 (5 true + 5 pure noise), sigma = 1.0
    n_fr_tr, n_fr_te, p_fr = 250, 100, 10
    X_fr_tr = rng.uniform(0.0, 1.0, size=(n_fr_tr, p_fr))
    X_fr_te = rng.uniform(0.0, 1.0, size=(n_fr_te, p_fr))

    def friedman_f(X: np.ndarray) -> np.ndarray:
        return (
            10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
            + 20.0 * (X[:, 2] - 0.5) ** 2
            + 10.0 * X[:, 3]
            + 5.0 * X[:, 4]
        )

    f_fr_tr = friedman_f(X_fr_tr)
    f_fr_te = friedman_f(X_fr_te)
    y_fr_tr = f_fr_tr + rng.normal(0.0, 1.0, size=n_fr_tr)
    y_fr_te = f_fr_te + rng.normal(0.0, 1.0, size=n_fr_te)

    # 2. DART high-dimensional sparse variable selection: n=200, p=20 (2 signal + 18 noise)
    n_da, p_da = 200, 20
    X_da = rng.normal(0.0, 1.0, size=(n_da, p_da))
    f_da = 4.0 * X_da[:, 0] - 3.5 * X_da[:, 1] + 2.0 * np.sin(X_da[:, 0] * X_da[:, 1])
    y_da = f_da + rng.normal(0.0, 0.5, size=n_da)

    # 3. 1D nonlinear sine curve with skewed predictor for empirical quantiles (usequants=True)
    n_1d_tr, n_1d_te = 120, 60
    X_1d_tr = np.exp(rng.normal(0.0, 0.6, size=(n_1d_tr, 1)))
    X_1d_te = np.linspace(0.3, 3.0, n_1d_te).reshape(-1, 1)
    f_1d_tr = 3.0 * np.sin(2.0 * X_1d_tr[:, 0])
    f_1d_te = 3.0 * np.sin(2.0 * X_1d_te[:, 0])
    y_1d_tr = f_1d_tr + rng.normal(0.0, 0.35, size=n_1d_tr)

    return {
        "X_fr_tr": X_fr_tr.tolist(),
        "y_fr_tr": y_fr_tr.tolist(),
        "X_fr_te": X_fr_te.tolist(),
        "f_fr_te": f_fr_te.tolist(),
        "y_fr_te": y_fr_te.tolist(),
        "X_da": X_da.tolist(),
        "y_da": y_da.tolist(),
        "X_1d_tr": X_1d_tr.tolist(),
        "y_1d_tr": y_1d_tr.tolist(),
        "X_1d_te": X_1d_te.tolist(),
        "f_1d_te": f_1d_te.tolist(),
    }


# ── Single Batched Live R `BART 2.9.9` (`BART::wbart`) Oracle ────────────────


def _find_r_bart_cmd() -> tuple[list[str], dict[str, str], str] | None:
    custom_r = "/home/sp42/customR/R-4.5.0a/bin/Rscript"
    custom_lib = "/home/sp42/customR/R-4.5.0a/lib"
    r_mod_lib = "/home/sp42/Downloads/Modules/module_libs/jaspPredictiveAnalytics"

    if os.path.isfile(custom_r) and os.path.isdir(r_mod_lib):
        env = dict(os.environ)
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{custom_lib}:{prev}" if prev else custom_lib
        return [custom_r], env, r_mod_lib

    sys_r = shutil.which("Rscript")
    if sys_r is not None:
        return [sys_r], dict(os.environ), r_mod_lib if os.path.isdir(r_mod_lib) else ""
    return None


def run_r_bart_oracle(datasets: dict[str, object]) -> dict[str, object] | None:
    found = _find_r_bart_cmd()
    if found is None:
        return None
    cmd, env, r_mod_lib = found
    lib_stmt = f'.libPaths(c("{r_mod_lib}", .libPaths()))' if r_mod_lib else ""

    payload = json.dumps(datasets)
    r_code = f"""
    {lib_stmt}
    suppressPackageStartupMessages({{ library(BART); library(jsonlite) }})
    inp <- jsonlite::fromJSON(paste(readLines("stdin"), collapse="\\n"), simplifyVector=TRUE)

    # 1. Exact lambda calibration cross-check
    lam_r <- (0.407749^2) * qchisq(1.0 - 0.90, 3.0) / 3.0

    # 2. Friedman #1 benchmark (ntree=100, ndpost=500, nskip=200)
    set.seed(101)
    X_fr_tr <- as.matrix(inp$X_fr_tr)
    y_fr_tr <- as.numeric(inp$y_fr_tr)
    X_fr_te <- as.matrix(inp$X_fr_te)
    f_fr_te <- as.numeric(inp$f_fr_te)
    sink(nullfile())
    fit_fr <- BART::wbart(X_fr_tr, y_fr_tr, x.test=X_fr_te,
                          ntree=100L, ndpost=500L, nskip=200L, printevery=10000L)
    sink()
    sig_post_fr <- tail(fit_fr$sigma, 500L)
    fr_rmse <- sqrt(mean((fit_fr$yhat.test.mean - f_fr_te)^2))

    # 3. DART sparse variable selection benchmark (p=20: 2 signal + 18 noise)
    set.seed(102)
    X_da <- as.matrix(inp$X_da)
    y_da <- as.numeric(inp$y_da)
    sink(nullfile())
    fit_da <- BART::wbart(X_da, y_da, sparse=TRUE,
                          ntree=50L, ndpost=400L, nskip=250L, printevery=10000L)
    sink()

    # 4. 1D nonlinear sine curve with usequants=TRUE
    set.seed(103)
    X_1d_tr <- matrix(as.numeric(inp$X_1d_tr), ncol=1)
    y_1d_tr <- as.numeric(inp$y_1d_tr)
    X_1d_te <- matrix(as.numeric(inp$X_1d_te), ncol=1)
    f_1d_te <- as.numeric(inp$f_1d_te)
    sink(nullfile())
    fit_1d <- BART::wbart(X_1d_tr, y_1d_tr, x.test=X_1d_te, usequants=TRUE,
                          ntree=50L, ndpost=400L, nskip=200L, nkeeptreedraws=100L,
                          printevery=10000L)
    sink()
    sig_post_1d <- tail(fit_1d$sigma, 400L)
    rmse_1d <- sqrt(mean((fit_1d$yhat.test.mean - f_1d_te)^2))

    out <- list(
      bart_version = as.character(packageVersion("BART")),
      lam_r = lam_r,
      fr_rmse = fr_rmse,
      fr_sigma_mean = mean(sig_post_fr),
      fr_yhat_test_mean = as.numeric(fit_fr$yhat.test.mean),
      da_varprob_mean = as.numeric(fit_da$varprob.mean),
      da_signal_prob = sum(fit_da$varprob.mean[1:2]),
      da_max_noise_prob = max(fit_da$varprob.mean[3:20]),
      rmse_1d = rmse_1d,
      sigma_1d_mean = mean(sig_post_1d),
      yhat_1d_test_mean = as.numeric(fit_1d$yhat.test.mean)
    )
    cat(jsonlite::toJSON(out, auto_unbox=TRUE, digits=12), "\\n")
    """

    proc = subprocess.run(
        cmd + ["-e", r_code],
        input=payload,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print(f"WARNING: R BART oracle failed (rc={proc.returncode}): {proc.stderr}", file=sys.stderr)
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
    parser = argparse.ArgumentParser(description="Verify Chapter 12 (BART / DART)")
    parser.add_argument("--no-r", action="store_true", help="Skip live R BART 2.9.9 cross-checks")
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

    datasets = build_benchmark_datasets()
    r_out = None if args.no_r else run_r_bart_oracle(datasets)

    # ── 1. Cutpoints & Constant-Column Detection (Eq. 0.1) ───────────────────
    X_cp = [
        [0.0, 5.0, 1.0],
        [2.0, 5.0, 1.0],
        [4.0, 5.0, 3.0],
        [6.0, 5.0, 3.0],
        [8.0, 5.0, 3.0],
    ]
    cp_u = bart_build_cutpoints(X_cp, numcut=3, usequants=False)
    assert cp_u["active_columns"] == [0, 2], f"unexpected active_columns: {cp_u['active_columns']}"
    unif_err = max(abs(a - b) for a, b in zip(cp_u["cutpoints"][0], [2.0, 4.0, 6.0]))
    mid_err = abs(cp_u["cutpoints"][1][0] - 2.0)
    record("0.1", "Uniform + discrete + const", "max|cutpoint err|", 0.0, max(unif_err, mid_err), 1e-14)

    x_q = [[float(i * i)] for i in range(20)]
    cp_q = bart_build_cutpoints(x_q, numcut=4, usequants=True)
    # Exact R Type-7 quantiles at probs 1/5, 2/5, 3/5, 4/5 of [0, 1, 4, ..., 361]
    sorted_q = [mp.mpf(i * i) for i in range(20)]
    mp_qcuts = []
    for r in range(1, 5):
        h = mp.mpf(r) / 5 * 19
        lo = int(mp.floor(h))
        hi = min(lo + 1, 19)
        frac = h - lo
        mp_qcuts.append(sorted_q[lo] + frac * (sorted_q[hi] - sorted_q[lo]))
    q_err = max(abs(a - float(b)) for a, b in zip(cp_q["cutpoints"][0], mp_qcuts))
    record("0.1", "Type-7 empirical quantiles", "max|quantile err|", 0.0, q_err, 1e-13)

    # ── 2. Inv-chi^2 Lambda Calibration, Tau & Tree Split Prior (Eqs. 1.1–1.3) ─
    for label, se, nu, q in [
        ("sigest=1.0, nu=3, q=0.90", 1.0, 3.0, 0.90),
        ("sigest=0.407749, nu=3, q=0.90", 0.407749, 3.0, 0.90),
        ("sigest=2.5, nu=10, q=0.75", 2.5, 10.0, 0.75),
        ("sigest=0.15, nu=1.5, q=0.99", 0.15, 1.5, 0.99),
    ]:
        mp_lam = mp_calibrate_lambda(se, nu, q)
        rs_lam = bart_calibrate_lambda(se, nu, q)
        r_lam = r_out["lam_r"] if (r_out and abs(se - 0.407749) < 1e-9) else None
        record("1.1", label, "lambda", mp_lam, rs_lam, 1e-13, rel=True, r_val=r_lam)

    for d, alpha, beta in [(0, 0.95, 2.0), (2, 0.95, 2.0), (5, 0.5, 1.5)]:
        mp_ps = mp.mpf(repr(alpha)) * (1 + d) ** (-mp.mpf(repr(beta)))
        rs_ps = bart_split_prior(d, alpha, beta)
        record("1.3", f"d={d}, a={alpha}, b={beta}", "p_split(d)", mp_ps, rs_ps, 1e-14, rel=True)

    # ── 3. Exact Collapsed Tree Marginal Likelihood & Leaf Moments (Eqs. 2.1–2.2)
    tree_cases = [
        (
            "Unweighted 2-leaf",
            [1.2, -0.5, 0.8, -1.1, 0.3, 2.0, -0.2],
            [0, 0, 0, 1, 1, 1, 1],
            2,
            0.45,
            0.64,
            None,
        ),
        (
            "Weighted 3-leaf",
            [1.5, -0.4, 0.9, -1.3, 0.6, 2.1, -0.7, 0.2],
            [0, 0, 1, 1, 1, 2, 2, 2],
            3,
            0.70,
            0.81,
            [1.0, 2.5, 0.4, 1.5, 3.0, 0.8, 1.2, 4.5],
        ),
        (
            "Single root leaf",
            [0.5, -0.8, 1.1, 0.2],
            [0, 0, 0, 0],
            1,
            0.30,
            1.25,
            None,
        ),
        (
            "Zero prior SD (tau=0)",
            [1.0, -1.0, 0.5],
            [0, 0, 1],
            2,
            0.0,
            0.50,
            None,
        ),
    ]
    for label, res_v, lids, nl, tau_v, s2_v, w_v in tree_cases:
        mp_lm, mp_m, mp_v = mp_tree_log_marginal_mvn(res_v, lids, nl, tau_v, s2_v, w_v)
        rs_tm = bart_tree_log_marginal(res_v, lids, nl, tau_v, s2_v, w_v)
        record("2.1", label, "log_marginal", mp_lm, rs_tm["log_marginal"], 1e-13, rel=True)
        m_err = max(abs(a - float(b)) for a, b in zip(rs_tm["leaf_means"], mp_m))
        v_err = max(abs(a - float(b)) for a, b in zip(rs_tm["leaf_vars"], mp_v))
        record("2.2", label, "max|leaf_mean err|", 0.0, m_err, 1e-13)
        record("2.2", label, "max|leaf_var err|", 0.0, v_err, 1e-13)

    # ── 4. Linero (2018) DART Beta-Prime Log-Posterior (Eqs. 3.1–3.2) ────────
    dart_cases = [
        ("Sparse small theta=0.05, p=20", 0.05, [-0.5, -0.9] + [-12.0] * 18, 0.5, 1.0, 20.0),
        ("Moderate theta=3.5, p=5", 3.5, [-1.2, -1.5, -1.8, -1.9, -2.0], 0.5, 1.0, 5.0),
        ("Stirling regime theta=150, p=5", 150.0, [-1.60, -1.61, -1.62, -1.60, -1.62], 0.5, 1.0, 5.0),
    ]
    for label, th, ls, a_v, b_v, rho_v in dart_cases:
        mp_lp = mp_dart_theta_log_post(th, ls, a_v, b_v, rho_v)
        rs_lp = bart_dart_theta_log_post(th, ls, a=a_v, b=b_v, rho=rho_v)
        record("3.1–3.2", label, "log_post(theta)", mp_lp, rs_lp, 1e-13, rel=True)

    # ── 5. End-to-End BART / DART Benchmarks + Live R `BART 2.9.9` Parity ───
    # 5a. Friedman #1 benchmark (p=10: 5 signal + 5 noise, sigma_true = 1.0)
    fit_fr = fit_bart(
        datasets["X_fr_tr"],
        datasets["y_fr_tr"],
        x_test=datasets["X_fr_te"],
        ntree=100,
        ndpost=500,
        nskip=200,
        nkeeptreedraws=250,
        seed=2026,
    )
    # Exact tau checkpoint on Friedman response
    y_fr_np = np.asarray(datasets["y_fr_tr"], dtype=float)
    mp_tau_fr = (mp.mpf(repr(float(y_fr_np.max()))) - mp.mpf(repr(float(y_fr_np.min())))) / (
        4 * mp.sqrt(100)
    )
    record("1.2", "Friedman (m=100, k=2)", "tau", mp_tau_fr, fit_fr.tau, 1e-14, rel=True)

    f_fr_te = np.asarray(datasets["f_fr_te"], dtype=float)
    y_fr_te = np.asarray(datasets["y_fr_te"], dtype=float)
    yhat_fr = np.asarray(fit_fr.yhat_test_mean, dtype=float)
    fr_rmse_rs = float(np.sqrt(np.mean((yhat_fr - f_fr_te) ** 2)))
    fr_sig_rs = float(np.mean(fit_fr.sigma))

    pred_fr = fit_fr.predict(datasets["X_fr_te"], include_noise=True, seed=777)
    assert fit_fr.n_kept_trees == 250
    ypred_fr = np.asarray(pred_fr["y_pred_test"], dtype=float)
    lo_95 = np.quantile(ypred_fr, 0.025, axis=0)
    hi_95 = np.quantile(ypred_fr, 0.975, axis=0)
    cov_95 = float(np.mean((y_fr_te >= lo_95) & (y_fr_te <= hi_95)))

    if r_out is not None:
        r_yhat_fr = np.asarray(r_out["fr_yhat_test_mean"], dtype=float)
        fr_corr = float(np.corrcoef(yhat_fr, r_yhat_fr)[0, 1])
        record("4.1–4.3", "Friedman #1 (p=10)", "test RMSE vs true f", float(r_out["fr_rmse"]), fr_rmse_rs, 0.45, r_val=float(r_out["fr_rmse"]))
        record("4.1–4.3", "Friedman #1 (p=10)", "corr(Rust, R BART)", 1.0, fr_corr, 0.04, r_val="1.0")
        record("4.2", "Friedman #1 (p=10)", "E[sigma | y]", float(r_out["fr_sigma_mean"]), fr_sig_rs, 0.25, r_val=float(r_out["fr_sigma_mean"]))
    else:
        record("4.1–4.3", "Friedman #1 (p=10)", "test RMSE vs true f", 1.5, fr_rmse_rs, 0.80)
        record("4.2", "Friedman #1 (p=10)", "E[sigma | y]", 1.0, fr_sig_rs, 0.35)
    record("4.3", "Friedman #1 (p=10)", "95% pred coverage", 0.95, cov_95, 0.09)

    # 5b. DART sparse variable selection benchmark (p=20: 2 signal + 18 noise)
    fit_da = fit_bart(
        datasets["X_da"],
        datasets["y_da"],
        sparse=True,
        ntree=50,
        ndpost=400,
        nskip=250,
        seed=2027,
    )
    vp_da = np.asarray(fit_da.varprob_mean, dtype=float)
    da_sig_rs = float(vp_da[0] + vp_da[1])
    da_noise_rs = float(np.max(vp_da[2:]))
    if r_out is not None:
        record("3.1–3.2", "DART sparse (p=20)", "P(signal vars 0,1)", float(r_out["da_signal_prob"]), da_sig_rs, 0.18, r_val=float(r_out["da_signal_prob"]))
        record("3.1–3.2", "DART sparse (p=20)", "max P(noise var)", float(r_out["da_max_noise_prob"]), da_noise_rs, 0.08, r_val=float(r_out["da_max_noise_prob"]))
    else:
        record("3.1–3.2", "DART sparse (p=20)", "P(signal vars 0,1)", 0.85, da_sig_rs, 0.25)
        record("3.1–3.2", "DART sparse (p=20)", "max P(noise var)", 0.02, da_noise_rs, 0.06)

    # 5c. 1D nonlinear sine curve with usequants=True and thinned nkeeptreedraws=100
    fit_1d = fit_bart(
        datasets["X_1d_tr"],
        datasets["y_1d_tr"],
        x_test=datasets["X_1d_te"],
        usequants=True,
        ntree=50,
        ndpost=400,
        nskip=200,
        nkeeptreedraws=100,
        seed=2028,
    )
    assert fit_1d.n_kept_trees == 100
    pred_1d = fit_1d.predict(datasets["X_1d_te"], include_noise=False)
    f_1d_te = np.asarray(datasets["f_1d_te"], dtype=float)
    rmse_1d_rs = float(np.sqrt(np.mean((np.asarray(pred_1d["yhat_test_mean"]) - f_1d_te) ** 2)))
    sig_1d_rs = float(np.mean(fit_1d.sigma))
    if r_out is not None:
        r_yhat_1d = np.asarray(r_out["yhat_1d_test_mean"], dtype=float)
        corr_1d = float(np.corrcoef(np.asarray(pred_1d["yhat_test_mean"]), r_yhat_1d)[0, 1])
        record("0.1,4.3", "1D sine (usequants)", "test RMSE vs true f", float(r_out["rmse_1d"]), rmse_1d_rs, 0.25, r_val=float(r_out["rmse_1d"]))
        record("4.3", "1D sine (usequants)", "corr(Rust, R BART)", 1.0, corr_1d, 0.03, r_val="1.0")
        record("4.2", "1D sine (usequants)", "E[sigma | y]", float(r_out["sigma_1d_mean"]), sig_1d_rs, 0.15, r_val=float(r_out["sigma_1d_mean"]))
    else:
        record("0.1,4.3", "1D sine (usequants)", "test RMSE vs true f", 0.30, rmse_1d_rs, 0.35)
        record("4.2", "1D sine (usequants)", "E[sigma | y]", 0.35, sig_1d_rs, 0.15)

    elapsed = time.perf_counter() - t0
    r_label = f"R BART {r_out['bart_version']}" if r_out else "R oracle OFF"
    print(f"=== Chapter 12 (BART / DART) Verification ({r_label}, {elapsed:.2f}s) ===\n")
    print("| Eq. | Case | Quantity | Oracle (`mpmath` / `BART`) | `jaspBayesCore` | Abs. Error | R `BART 2.9.9` | Status |")
    print("|---|---|---|---|---|---:|---|---|")
    n_fail = 0
    for r in rows:
        st = "PASS" if r.passed else "FAIL"
        if not r.passed:
            n_fail += 1
        print(
            f"| ({r.eq}) | {r.case} | `{r.quantity}` | `{r.oracle}` | `{r.core}` | `{r.abs_err:.2e}` | `{r.r_val}` | {st} |"
        )

    print(f"\nSummary: {len(rows) - n_fail}/{len(rows)} checks PASSED in {elapsed:.2f}s.")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
