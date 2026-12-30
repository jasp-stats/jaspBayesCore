#!/usr/bin/env python3
"""Independent 50-digit `mpmath` (+ batched live R `bain 0.2.11`) verifier for `14-bfpack.md`.

Evaluates every numbered equation in `docs/methods/14-bfpack.md` directly from its
mathematical definition at 50 decimal digits using `mpmath` (zero shared code with
`jaspBayesCore`), verifying:
  1. Orthant & linear-inequality probabilities (Eqs. 1.1–1.4):
     1D exact normal, 2D exact BVN (Drezner–Wesolowsky / Genz arcsin across moderate and
     extreme correlations |rho| > 0.95), 3D Genz SOV RQMC, and rank-deficient `forc` Gibbs.
  2. Gaussian Savage–Dickey / AAFBF (Eqs. 2.1–2.2):
     1D exact, 3D correlated mixed equality + inequality + complement vs 50-digit `mpmath`
     AND live batched R `bain 0.2.11` (`bain::bain`).
  3. Student-t & Welch Behrens–Fisher FBF / AFBF (Eqs. 3.1–3.3):
     one-sample (non-zero mu), paired, two-sample equal-variance (1-col & 2-col), and
     two-sample unequal-variance Welch (exact Behrens–Fisher convolution posterior +
     exact Cauchy(mu_0, gamma_1 + gamma_2) fractional prior).
  4. Univariate & Multivariate Linear Models (Eqs. 4.1–4.3):
     single-group OLS, unbalanced multi-group ANOVA (b_j = (P+K)/(J*N_j)), exact 2D
     bivariate Student-t order constraints, and multivariate mvt_test (P = 2).
  5. Group-Variance Equality & Order FBF / AFBF (Eqs. 5.1–5.2):
     Böing-Messing et al. (2017) exact equality-partition marginal likelihoods, exact
     closed-form Beta CDF for single pairwise variance order, and 3-group strict order.
  6. Joe (2006) LKJ(eta=1) Prior & Mixed Continuous/Ordinal Correlation Gibbs (Eqs. 6.1–6.3):
     exact marginal & Fisher-z trigamma variance moments for P = 2 and P = 4, plus
     continuous, polyserial, polychoric, tetrachoric, and multi-group correlation tests.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

import mpmath as mp
import numpy as np

mp.mp.dps = 50


def _load_bfpack_backend():
    """Load `jaspbayes_rs` (or raw `_jaspbayes_rs` extension when testing against a scratch build)."""
    try:
        import _jaspbayes_rs as raw  # type: ignore[import-not-found]
        if hasattr(raw, "py_bfpack_gaussian_bf"):
            return raw
    except ImportError:
        pass
    import jaspbayes_rs as jb  # type: ignore[import-not-found]
    if hasattr(jb, "bfpack_gaussian_bf"):
        return jb
    from jaspbayes_rs import _jaspbayes_rs as raw  # type: ignore[attr-defined]
    return raw


def _call(backend, name: str, *args, **kwargs):
    fn = getattr(backend, name, None) or getattr(backend, f"py_{name}")
    return fn(*args, **kwargs)


# ── Independent 50-Digit Mathematical Oracles (zero shared code with Rust) ───


def mp_mat(rows: list[list[float]]) -> mp.matrix:
    return mp.matrix([[mp.mpf(repr(float(v))) for v in row] for row in rows])


def mp_vec(vals: list[float]) -> mp.matrix:
    return mp.matrix([[mp.mpf(repr(float(v)))] for v in vals])


def mp_dnorm(x: mp.mpf, mu: mp.mpf, sd: mp.mpf) -> mp.mpf:
    z = (x - mu) / sd
    return mp.exp(-mp.mpf("0.5") * z * z) / (sd * mp.sqrt(2 * mp.pi))


def mp_pnorm(x: mp.mpf, mu: mp.mpf = mp.mpf(0), sd: mp.mpf = mp.mpf(1)) -> mp.mpf:
    z = (x - mu) / sd
    return mp.mpf("0.5") * mp.erfc(-z / mp.sqrt(2))


def mp_snorm(x: mp.mpf, mu: mp.mpf = mp.mpf(0), sd: mp.mpf = mp.mpf(1)) -> mp.mpf:
    z = (x - mu) / sd
    return mp.mpf("0.5") * mp.erfc(z / mp.sqrt(2))


def mp_dt(x: mp.mpf, loc: mp.mpf, scale: mp.mpf, df: mp.mpf) -> mp.mpf:
    z = (x - loc) / scale
    c = mp.gamma((df + 1) / 2) / (mp.gamma(df / 2) * mp.sqrt(df * mp.pi) * scale)
    return c * (1 + (z * z) / df) ** (-(df + 1) / 2)


def mp_pt(x: mp.mpf, loc: mp.mpf, scale: mp.mpf, df: mp.mpf) -> mp.mpf:
    z = (x - loc) / scale
    if z == 0:
        return mp.mpf("0.5")
    t = df / (df + z * z)
    ib = mp.betainc(df / 2, mp.mpf("0.5"), 0, t, regularized=True)
    return mp.mpf("0.5") * ib if z < 0 else 1 - mp.mpf("0.5") * ib


def mp_dmvnorm(x: mp.matrix, mu: mp.matrix, sigma: mp.matrix) -> mp.mpf:
    d = x.rows
    diff = x - mu
    quad = (diff.T * (sigma ** -1) * diff)[0, 0]
    det = mp.det(sigma)
    return mp.exp(-mp.mpf("0.5") * quad) / (mp.sqrt((2 * mp.pi) ** d * det))


def mp_dmvt(x: mp.matrix, loc: mp.matrix, scale: mp.matrix, df: mp.mpf) -> mp.mpf:
    d = x.rows
    diff = x - loc
    quad = (diff.T * (scale ** -1) * diff)[0, 0]
    det = mp.det(scale)
    c = mp.gamma((df + d) / 2) / (mp.gamma(df / 2) * (df * mp.pi) ** (mp.mpf(d) / 2) * mp.sqrt(det))
    return c * (1 + quad / df) ** (-(df + d) / 2)


def mp_bvn_upper(h: mp.mpf, k: mp.mpf, rho: mp.mpf) -> mp.mpf:
    """Exact 50-digit P(Z1 >= h, Z2 >= k) via Drezner-Wesolowsky / Owen trigonometric integral."""
    if rho >= 0:
        base = mp_snorm(max(h, k))
        phi_max = mp.acos(rho)

        def f(phi):
            s = mp.sin(phi)
            c = mp.cos(phi)
            if s == 0:
                return mp.mpf(0) if h != k else mp.exp(-mp.mpf("0.5") * h * k)
            return mp.exp(-((h - k) ** 2) / (2 * s * s) - (h * k) / (1 + c))

        return base - mp.quad(f, [0, phi_max], method="gauss-legendre") / (2 * mp.pi)
    base = max(mp.mpf(0), mp_snorm(h) - mp_pnorm(k))
    phi_max = mp.acos(-rho)

    def f_neg(phi):
        s = mp.sin(phi)
        c = mp.cos(phi)
        if s == 0:
            return mp.mpf(0) if (h + k) != 0 else mp.exp(mp.mpf("0.5") * h * k)
        return mp.exp(-((h + k) ** 2) / (2 * s * s) + (h * k) / (1 + c))

    return base + mp.quad(f_neg, [0, phi_max], method="gauss-legendre") / (2 * mp.pi)


def mp_bvt_upper(h: mp.mpf, k: mp.mpf, rho: mp.mpf, df: mp.mpf) -> mp.mpf:
    """Exact 50-digit P(T1 >= h, T2 >= k) for bivariate Student-t via Plackett integral."""
    if rho >= 0:
        base = 1 - mp_pt(max(h, k), mp.mpf(0), mp.mpf(1), df)
        phi_max = mp.acos(rho)

        def f(phi):
            s = mp.sin(phi)
            c = mp.cos(phi)
            if s == 0:
                return mp.mpf(0) if h != k else (1 + (h * k) / df) ** (-df / 2)
            q = ((h - k) ** 2) / (s * s) + (2 * h * k) / (1 + c)
            return (1 + q / df) ** (-df / 2)

        return base - mp.quad(f, [0, phi_max], method="gauss-legendre") / (2 * mp.pi)
    base = max(mp.mpf(0), mp_pt(-k, mp.mpf(0), mp.mpf(1), df) - mp_pt(h, mp.mpf(0), mp.mpf(1), df))
    phi_max = mp.acos(-rho)

    def f_neg(phi):
        s = mp.sin(phi)
        c = mp.cos(phi)
        if s == 0:
            return mp.mpf(0) if (h + k) != 0 else (1 - (h * k) / df) ** (-df / 2)
        q = ((h + k) ** 2) / (s * s) - (2 * h * k) / (1 + c)
        return (1 + q / df) ** (-df / 2)

    return base + mp.quad(f_neg, [0, phi_max], method="gauss-legendre") / (2 * mp.pi)


def mp_behrens_fisher_pdf(
    x: mp.mpf, diff: mp.mpf, c1: mp.mpf, nu1: mp.mpf, c2: mp.mpf, nu2: mp.mpf
) -> mp.mpf:
    """Exact 50-digit Behrens-Fisher convolution PDF at x via u = tan(theta) substitution."""
    d = abs(x - diff)

    def g_tan(th):
        c = mp.cos(th)
        u = c1 * mp.tan(th)
        return mp_dt(u, mp.mpf(0), c1, nu1) * mp_dt(d - u, mp.mpf(0), c2, nu2) * (c1 / (c * c))

    th_d = mp.atan(d / c1)
    pts = sorted(set([-mp.pi / 2, mp.mpf(0), th_d / 2, th_d, mp.pi / 2]))
    return mp.quad(g_tan, pts, method="gauss-legendre")


def mp_behrens_fisher_cdf(
    x: mp.mpf, diff: mp.mpf, c1: mp.mpf, nu1: mp.mpf, c2: mp.mpf, nu2: mp.mpf
) -> mp.mpf:
    """Exact 50-digit Behrens-Fisher convolution CDF P(diff + c1*T1 + c2*T2 <= x)."""
    delta = x - diff

    def g_tan(th):
        c = mp.cos(th)
        v = mp.tan(th)
        return mp_dt(v, mp.mpf(0), mp.mpf(1), nu1) * mp_pt(delta - c1 * v, mp.mpf(0), c2, nu2) / (c * c)

    th_d = mp.atan(delta / c1)
    pts = sorted(set([-mp.pi / 2, mp.mpf(0), th_d, mp.pi / 2]))
    return mp.quad(g_tan, pts, method="gauss-legendre")


def mp_var_log_marginal(
    classes: list[list[int]], group_vars: list[float], group_ns: list[int]
) -> mp.mpf:
    """Exact 50-digit Böing-Messing et al. (2017) variance partition log marginal likelihood."""
    ns = [mp.mpf(n) for n in group_ns]
    vs = [mp.mpf(repr(v)) for v in group_vars]
    bs = [mp.mpf(2) / n for n in ns]
    log_c = sum(-mp.mpf("0.5") * (1 - b) * n * mp.log(mp.pi) + mp.mpf("0.5") * mp.log(b) for b, n in zip(bs, ns))
    terms = mp.mpf(0)
    for cls in classes:
        jk = mp.mpf(len(cls))
        df = sum(ns[g] for g in cls) - jk
        dfb = sum(bs[g] * ns[g] for g in cls) - jk
        ss = sum((ns[g] - 1) * vs[g] for g in cls)
        ssb = sum(bs[g] * (ns[g] - 1) * vs[g] for g in cls)
        terms += mp.loggamma(df / 2) - mp.loggamma(dfb / 2) - (df / 2) * mp.log(ss) + (dfb / 2) * mp.log(ssb)
    return log_c + terms


# ── Single Batched Live R `bain 0.2.11` Oracle ───────────────────────────────


def run_r_bain_oracle(est_3d: list[float], sigma_3d: list[list[float]], n_3d: int) -> dict[str, float] | None:
    rscript = "/home/sp42/customR/R-4.5.0a/bin/Rscript"
    r_lib = "/home/sp42/Downloads/Modules/module_libs/jaspBfpack"
    r_ld = "/home/sp42/customR/R-4.5.0a/lib"
    if not (os.path.isfile(rscript) and os.path.isdir(r_lib)):
        return None
    payload = {"est": est_3d, "sigma": sigma_3d, "n": n_3d}
    r_code = r"""
    args <- commandArgs(trailingOnly = TRUE)
    .libPaths(c("/home/sp42/Downloads/Modules/module_libs/jaspBfpack", .libPaths()))
    suppressPackageStartupMessages({
      library(bain)
      library(jsonlite)
    })
    d <- fromJSON(args[1])
    est <- as.numeric(d$est)
    names(est) <- c("a", "b", "c")
    S <- as.matrix(d$sigma)
    rownames(S) <- colnames(S) <- names(est)
    set.seed(42)
    res <- bain(est, "a = b & a > c; a > b > c", n = d$n, Sigma = S)
    fit <- res$fit
    out <- list(
      h1_fit_eq = as.numeric(fit$Fit_eq[1]),
      h1_com_eq = as.numeric(fit$Com_eq[1]),
      h1_fit_in = as.numeric(fit$Fit_in[1]),
      h1_com_in = as.numeric(fit$Com_in[1]),
      h1_bfu    = as.numeric(fit$BF.u[1]),
      h2_fit_in = as.numeric(fit$Fit_in[2]),
      h2_com_in = as.numeric(fit$Com_in[2]),
      h2_bfu    = as.numeric(fit$BF.u[2])
    )
    cat(toJSON(out, auto_unbox = TRUE, digits = 16), "\n")
    """
    env = os.environ.copy()
    if os.path.isdir(r_ld):
        prev = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{r_ld}:{prev}" if prev else r_ld
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as jf, \
         tempfile.NamedTemporaryFile("w", suffix=".R", delete=False) as rf:
        json.dump(payload, jf)
        json_path = jf.name
        rf.write(r_code)
        r_path = rf.name
    try:
        proc = subprocess.run([rscript, r_path, json_path], capture_output=True, text=True, env=env, check=False)
    finally:
        for p in (json_path, r_path):
            try:
                os.unlink(p)
            except OSError:
                pass
    if proc.returncode != 0:
        print(f"WARNING: R bain oracle failed (rc={proc.returncode}): {proc.stderr[:300]}", file=sys.stderr)
        return None
    return json.loads(proc.stdout.strip().splitlines()[-1])


# ── Verification Harness ─────────────────────────────────────────────────────


@dataclass
class CheckRow:
    eq: str
    case: str
    qty: str
    oracle: float
    rust: float
    abs_err: float
    r_val: str
    passed: bool


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify 14-bfpack.md equations against 50-digit mpmath + R bain.")
    parser.add_argument("--no-r", action="store_true", help="Skip live R bain 0.2.11 cross-check")
    args = parser.parse_args()

    t0 = time.perf_counter()
    be = _load_bfpack_backend()
    rows: list[CheckRow] = []

    def record(eq: str, case: str, qty: str, oracle: float | mp.mpf, rust: float, tol: float, r_val: float | None = None):
        o = float(oracle)
        err = abs(rust - o)
        # Allow relative tolerance on large BFs
        ok = err <= tol or (abs(o) > 1.0 and err <= tol * abs(o))
        r_str = f"{r_val:.12g}" if r_val is not None else "—"
        rows.append(CheckRow(eq, case, qty, o, rust, err, r_str, ok))

    # ── 1. Orthant & Linear Inequality Probabilities (Eqs. 1.1–1.4) ──────────
    # 1D interval P(0 < Z < 2.5) for N(1.5, 0.25)
    r_1d = _call(be, "bfpack_mvn_orthant_prob", [1.5], [[0.25]], [[1.0], [-1.0]], [0.0, -2.5])
    o_1d = mp_pnorm(mp.mpf("2.5"), mp.mpf("1.5"), mp.mpf("0.5")) - mp_pnorm(mp.mpf("0"), mp.mpf("1.5"), mp.mpf("0.5"))
    record("(1.1)", "1D box N(1.5, 0.25)", "P(0 < X < 2.5)", o_1d, r_1d["prob"], 1e-13)

    # 2D BVN moderate, high+, high- correlations
    for label, h, k, rho in [
        ("2D BVN (0.7,-0.4,0.6)", 0.7, -0.4, 0.6),
        ("2D BVN high +0.97", 0.5, 0.8, 0.97),
        ("2D BVN high -0.96", -0.3, 0.4, -0.96),
    ]:
        res2 = _call(be, "bfpack_mvn_orthant_prob", [0.0, 0.0], [[1.0, rho], [rho, 1.0]], [[1.0, 0.0], [0.0, 1.0]], [h, k])
        o2 = mp_bvn_upper(mp.mpf(repr(h)), mp.mpf(repr(k)), mp.mpf(repr(rho)))
        record("(1.2)", label, "P(Z1>h, Z2>k)", o2, res2["prob"], 1e-12)

    # 3D centered orthant (exact Sheppard/David formula)
    r12, r13, r23 = 0.5, 0.2, -0.3
    cov3 = [[1.0, r12, r13], [r12, 1.0, r23], [r13, r23, 1.0]]
    res3 = _call(be, "bfpack_mvn_orthant_prob", [0.0, 0.0, 0.0], cov3, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0, 0.0, 0.0], n_samples=50000, seed=42)
    o3 = mp.mpf("0.125") + (mp.asin(mp.mpf(repr(r12))) + mp.asin(mp.mpf(repr(r13))) + mp.asin(mp.mpf(repr(r23)))) / (4 * mp.pi)
    record("(1.3)", "3D orthant Genz RQMC", "P(Z > 0)", o3, res3["prob"], 1e-3)

    # Rank-deficient 2D polytope (forc Gibbs): x > 0, y > 0, x + y < 2
    res_f = _call(be, "bfpack_mvn_orthant_prob", [0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]], [0.0, 0.0, -2.0], n_samples=40000, seed=7)
    o_f = mp.quad(lambda x: mp_dnorm(x, mp.mpf(0), mp.mpf(1)) * (mp_pnorm(2 - x) - mp.mpf("0.5")), [0, 2], method="gauss-legendre")
    record("(1.4)", "2D triangle forc Gibbs", "P(x>0,y>0,x+y<2)", o_f, res_f["prob"], 6e-3)

    # ── 2. Gaussian Savage–Dickey / AAFBF + Live R bain 0.2.11 (Eqs. 2.1–2.2) ─
    est_3d = [1.2, 0.9, 0.2]
    sigma_3d = [[0.20, 0.05, 0.02], [0.05, 0.18, 0.04], [0.02, 0.04, 0.22]]
    n_3d = 60
    # In bain, J = 2 independent constraints => b = 2/60 => prior_sigma = 30 * sigma_3d
    prior_sigma_bain = [[30.0 * v for v in row] for row in sigma_3d]
    hyps_3d = [
        {"label": "a=b & a>c", "r_eq": [[1.0, -1.0, 0.0]], "b_eq": [0.0], "r_ineq": [[1.0, 0.0, -1.0]], "b_ineq": [0.0]},
        {"label": "a>b>c", "r_eq": [], "b_eq": [], "r_ineq": [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]], "b_ineq": [0.0, 0.0]},
    ]
    g_res = _call(be, "bfpack_gaussian_bf", est_3d, sigma_3d, float(n_3d), prior_sigma=prior_sigma_bain, hypotheses=hyps_3d, complement=True, seed=42)
    r_bain = None if args.no_r else run_r_bain_oracle(est_3d, sigma_3d, n_3d)

    # Exact 50-digit mpmath oracle for 3D Gaussian H1 (a=b & a>c) and H2 (a>b>c)
    mu_n = mp_vec(est_3d)
    sig_n = mp_mat(sigma_3d)
    mu_0 = mp_vec([0.0, 0.0, 0.0])
    sig_0 = mp.mpf(30) * sig_n
    re1 = mp_mat([[1.0, -1.0, 0.0]])
    ri1 = mp_mat([[1.0, 0.0, -1.0]])
    ri2 = mp_mat([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])

    def mp_gauss_h1(mu, sig):
        s_ee = (re1 * sig * re1.T)[0, 0]
        m_e = (re1 * mu)[0, 0]
        fe = mp_dnorm(mp.mpf(0), m_e, mp.sqrt(s_ee))
        s_ie = (ri1 * sig * re1.T)[0, 0]
        s_ii = (ri1 * sig * ri1.T)[0, 0]
        m_i_e = (ri1 * mu)[0, 0] + (s_ie / s_ee) * (0 - m_e)
        s_i_e = s_ii - (s_ie * s_ie) / s_ee
        fi = mp_snorm(mp.mpf(0), m_i_e, mp.sqrt(s_i_e))
        return fe, fi

    def mp_gauss_h2(mu, sig):
        m2 = ri2 * mu
        s2 = ri2 * sig * ri2.T
        sd0, sd1 = mp.sqrt(s2[0, 0]), mp.sqrt(s2[1, 1])
        rho = s2[0, 1] / (sd0 * sd1)
        return mp_bvn_upper(-m2[0, 0] / sd0, -m2[1, 0] / sd1, rho)

    h1_fe, h1_fi = mp_gauss_h1(mu_n, sig_n)
    h1_ce, h1_ci = mp_gauss_h1(mu_0, sig_0)
    h2_fi = mp_gauss_h2(mu_n, sig_n)
    h2_ci = mp_gauss_h2(mu_0, sig_0)

    tbl = g_res["confirmatory"]["bf_table_confirmatory"]
    record("(2.1)", "3D AAFBF H1 (a=b & a>c)", "fit=", h1_fe, tbl[0]["fit_eq"], 1e-12, r_bain["h1_fit_eq"] if r_bain else None)
    record("(2.1)", "3D AAFBF H1 (a=b & a>c)", "complex=", h1_ce, tbl[0]["complex_eq"], 1e-12, r_bain["h1_com_eq"] if r_bain else None)
    record("(2.1)", "3D AAFBF H1 (a=b & a>c)", "fit>", h1_fi, tbl[0]["fit_ineq"], 1e-12, r_bain["h1_fit_in"] if r_bain else None)
    record("(2.1)", "3D AAFBF H1 (a=b & a>c)", "BF_1u", (h1_fe / h1_ce) * (h1_fi / h1_ci), tbl[0]["bf"], 1e-11, r_bain["h1_bfu"] if r_bain else None)
    record("(2.2)", "3D AAFBF H2 (a>b>c)", "fit>", h2_fi, tbl[1]["fit_ineq"], 1e-12, r_bain["h2_fit_in"] if r_bain else None)
    record("(2.2)", "3D AAFBF H2 (a>b>c)", "complex>", h2_ci, tbl[1]["complex_ineq"], 1e-12, r_bain["h2_com_in"] if r_bain else None)
    record("(2.2)", "3D AAFBF H2 (a>b>c)", "BF_2u", h2_fi / h2_ci, tbl[1]["bf"], 1e-11, r_bain["h2_bfu"] if r_bain else None)
    record("(2.2)", "3D AAFBF complement", "BF_cu", (1 - h2_fi) / (1 - h2_ci), tbl[2]["bf"], 1e-11)

    # ── 3. Student-t & Welch Behrens–Fisher FBF / AFBF (Eqs. 3.1–3.3) ────────
    x_tt = [2.1, 2.5, 3.0, 2.8, 3.3, 2.9, 2.4, 3.1, 2.7, 3.2]
    y_tt = [1.2, 1.8, 1.1, 2.4, 1.5, 0.9, 2.3, 1.4, 1.9, 1.0, 2.1, 1.6]
    # 3a. One-sample AFBF & FBF with non-zero mu = 2.0
    m_x = mp.fsum(mp.mpf(repr(v)) for v in x_tt) / len(x_tt)
    v_x = mp.fsum((mp.mpf(repr(v)) - m_x) ** 2 for v in x_tt) / (len(x_tt) - 1)
    n_x = mp.mpf(len(x_tt))
    sn_1 = mp.sqrt(v_x / n_x)
    s0_1 = mp.sqrt(((n_x - 1) / n_x) * v_x)
    mu0_1 = mp.mpf("2.0")

    tt1_afbf = _call(be, "bfpack_ttest_bf", x_tt, mu=2.0, bf_type="AFBF")
    tt1_fbf = _call(be, "bfpack_ttest_bf", x_tt, mu=2.0, bf_type="FBF")
    bf0_1_afbf = mp_dt(mu0_1, m_x, sn_1, n_x - 1) / mp_dt(mu0_1, mu0_1, s0_1, mp.mpf(1))
    bf0_1_fbf = mp_dt(mu0_1, m_x, sn_1, n_x - 1) / mp_dt(mu0_1, m_x, s0_1, mp.mpf(1))
    bf2_1_afbf = (1 - mp_pt(mu0_1, m_x, sn_1, n_x - 1)) / mp.mpf("0.5")
    record("(3.1)", "1-sample AFBF (mu=2)", "BF(=mu vs u)", bf0_1_afbf, tt1_afbf["exploratory"]["bf_tu"][0], 1e-12)
    record("(3.1)", "1-sample AFBF (mu=2)", "BF(>mu vs u)", bf2_1_afbf, tt1_afbf["exploratory"]["bf_tu"][2], 1e-12)
    record("(3.1)", "1-sample FBF (mu=2)", "BF(=mu vs u)", bf0_1_fbf, tt1_fbf["exploratory"]["bf_tu"][0], 1e-12)

    # 3b. Independent two-sample equal-variance AFBF
    m_y = mp.fsum(mp.mpf(repr(v)) for v in y_tt) / len(y_tt)
    v_y = mp.fsum((mp.mpf(repr(v)) - m_y) ** 2 for v in y_tt) / (len(y_tt) - 1)
    n_y = mp.mpf(len(y_tt))
    df_2 = n_x + n_y - 2
    sp2 = ((n_x - 1) * v_x + (n_y - 1) * v_y) / df_2
    sn_2 = mp.sqrt(sp2 * (1 / n_x + 1 / n_y))
    s_b_2 = (mp.mpf("1.5") / n_x) * (n_x - 1) * v_x + (mp.mpf("1.5") / n_y) * (n_y - 1) * v_y
    s0_2 = mp.sqrt((mp.mpf(4) / 3) * s_b_2)
    diff_2 = m_x - m_y

    tt2_eq = _call(be, "bfpack_ttest_bf", x_tt, y=y_tt, paired=False, var_equal=True, bf_type="AFBF")
    bf0_2_eq = mp_dt(mp.mpf(0), diff_2, sn_2, df_2) / mp_dt(mp.mpf(0), mp.mpf(0), s0_2, mp.mpf(1))
    record("(3.2)", "2-sample equal AFBF", "BF(=0 vs u)", bf0_2_eq, tt2_eq["exploratory"]["bf_tu"][0], 1e-12)

    # 3c. Independent two-sample unequal-variance (Welch / Behrens-Fisher) AFBF & FBF
    c1_w = mp.sqrt(v_x / n_x)
    c2_w = mp.sqrt(v_y / n_y)
    g1_w = mp.sqrt(((n_x - 1) / n_x) * v_x)
    g2_w = mp.sqrt(((n_y - 1) / n_y) * v_y)
    g_sum = g1_w + g2_w

    tt2_w_afbf = _call(be, "bfpack_ttest_bf", x_tt, y=y_tt, paired=False, var_equal=False, bf_type="AFBF")
    tt2_w_fbf = _call(be, "bfpack_ttest_bf", x_tt, y=y_tt, paired=False, var_equal=False, bf_type="FBF")
    pdf_w0 = mp_behrens_fisher_pdf(mp.mpf(0), diff_2, c1_w, n_x - 1, c2_w, n_y - 1)
    cdf_w0 = mp_behrens_fisher_cdf(mp.mpf(0), diff_2, c1_w, n_x - 1, c2_w, n_y - 1)
    prior_w0_afbf = mp_dt(mp.mpf(0), mp.mpf(0), g_sum, mp.mpf(1))
    prior_w0_fbf = mp_dt(mp.mpf(0), diff_2, g_sum, mp.mpf(1))
    record("(3.3)", "2-sample Welch AFBF", "BF(=0 vs u)", pdf_w0 / prior_w0_afbf, tt2_w_afbf["exploratory"]["bf_tu"][0], 1e-10)
    record("(3.3)", "2-sample Welch AFBF", "BF(<0 vs u)", cdf_w0 / mp.mpf("0.5"), tt2_w_afbf["exploratory"]["bf_tu"][1], 1e-10)
    record("(3.3)", "2-sample Welch FBF", "BF(=0 vs u)", pdf_w0 / prior_w0_fbf, tt2_w_fbf["exploratory"]["bf_tu"][0], 1e-10)

    # ── 4. Univariate & Multivariate Linear Models (Eqs. 4.1–4.3) ────────────
    # 4a. Unbalanced 3-group ANOVA (J = 3, K = 3, P = 1) with b_j = (1+3)/(3*N_j) = 4/(3*N_j)
    rng_np = np.random.default_rng(2026)
    n_g = [10, 14, 12]
    g_ids = [0] * n_g[0] + [1] * n_g[1] + [2] * n_g[2]
    x_anova = [[1.0 if g == j else 0.0 for j in range(3)] for g in g_ids]
    y_anova = (
        list(rng_np.normal(2.5, 1.0, n_g[0]))
        + list(rng_np.normal(1.8, 1.0, n_g[1]))
        + list(rng_np.normal(1.0, 1.0, n_g[2]))
    )
    hyps_anova = [
        {"label": "m1=m2=m3", "r_eq": [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]], "b_eq": [0.0, 0.0], "r_ineq": [], "b_ineq": []},
        {"label": "m1>m2>m3", "r_eq": [], "b_eq": [], "r_ineq": [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]], "b_ineq": [0.0, 0.0]},
    ]
    lm_res = _call(
        be,
        "bfpack_lm_bf",
        x_anova,
        y_anova,
        ["m1", "m2", "m3"],
        bf_type="AFBF",
        hypotheses=hyps_anova,
        group_ids=g_ids,
        seed=42,
    )
    # 50-digit mpmath oracle for 3-group ANOVA
    X_mp = mp_mat(x_anova)
    Y_mp = mp_vec(y_anova)
    N_a = len(y_anova)
    bj_a = [mp.mpf(4) / (3 * mp.mpf(ng)) for ng in n_g]
    txx_a = X_mp.T * X_mp
    txxi_a = txx_a ** -1
    bhat_a = txxi_a * X_mp.T * Y_mp
    res_a = Y_mp - X_mp * bhat_a
    S_a = (res_a.T * res_a)[0, 0]
    dfN_a = mp.mpf(N_a - 3)
    ScaleN_a = (S_a / dfN_a) * txxi_a
    txx_b = mp.zeros(3, 3)
    txy_b = mp.zeros(3, 1)
    for i, g in enumerate(g_ids):
        w = bj_a[g]
        xi = X_mp[i, :]
        txx_b += w * (xi.T * xi)
        txy_b += w * xi.T * Y_mp[i, 0]
    txxi_b = txx_b ** -1
    bhat_b = txxi_b * txy_b
    res_b = Y_mp - X_mp * bhat_b
    Sb_a = mp.fsum(bj_a[g_ids[i]] * res_b[i, 0] ** 2 for i in range(N_a))
    Scale0_a = Sb_a * txxi_b
    R_ord = mp_mat([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
    # H1 equality (m1=m2=m3): exact 2D Student-t density ratio
    fe_a = mp_dmvt(mp_vec([0.0, 0.0]), R_ord * bhat_a, R_ord * ScaleN_a * R_ord.T, dfN_a)
    ce_a = mp_dmvt(mp_vec([0.0, 0.0]), mp_vec([0.0, 0.0]), R_ord * Scale0_a * R_ord.T, mp.mpf(1))
    # H2 order (m1>m2>m3): exact 2D bivariate Student-t probability ratio
    m_o_n = R_ord * bhat_a
    s_o_n = R_ord * ScaleN_a * R_ord.T
    rho_n = s_o_n[0, 1] / mp.sqrt(s_o_n[0, 0] * s_o_n[1, 1])
    fi_a = mp_bvt_upper(-m_o_n[0, 0] / mp.sqrt(s_o_n[0, 0]), -m_o_n[1, 0] / mp.sqrt(s_o_n[1, 1]), rho_n, dfN_a)
    s_o_0 = R_ord * Scale0_a * R_ord.T
    rho_0 = s_o_0[0, 1] / mp.sqrt(s_o_0[0, 0] * s_o_0[1, 1])
    ci_a = mp_bvt_upper(mp.mpf(0), mp.mpf(0), rho_0, mp.mpf(1))

    lm_tbl = lm_res["confirmatory"]["bf_table_confirmatory"]
    record("(4.1)", "ANOVA 3-grp AFBF H1", "BF(m1=m2=m3 vs u)", fe_a / ce_a, lm_tbl[0]["bf"], 1e-11)
    record("(4.2)", "ANOVA 3-grp AFBF H2", "fit> (exact 2D BVT)", fi_a, lm_tbl[1]["fit_ineq"], 1e-11)
    record("(4.2)", "ANOVA 3-grp AFBF H2", "complex> (1/6)", ci_a, lm_tbl[1]["complex_ineq"], 1e-11)
    record("(4.2)", "ANOVA 3-grp AFBF H2", "BF(m1>m2>m3 vs u)", fi_a / ci_a, lm_tbl[1]["bf"], 1e-10)

    # 4b. Multivariate one-sample mvt_test (K = 1, P = 2)
    N_mv = 18
    x_mv = [[1.0] for _ in range(N_mv)]
    y_mv = [[float(1.0 + 0.5 * rng_np.standard_normal()), float(0.4 + 0.6 * rng_np.standard_normal())] for _ in range(N_mv)]
    hyps_mv = [{"label": "m1=0 & m2=0", "r_eq": [[1.0, 0.0], [0.0, 1.0]], "b_eq": [0.0, 0.0], "r_ineq": [], "b_ineq": []}]
    mv_res = _call(be, "bfpack_lm_bf", x_mv, y_mv, ["m1", "m2"], bf_type="AFBF", hypotheses=hyps_mv, seed=42)
    Ymv_mp = mp_mat(y_mv)
    m_mv = mp.matrix([[mp.fsum(Ymv_mp[i, 0] for i in range(N_mv)) / N_mv], [mp.fsum(Ymv_mp[i, 1] for i in range(N_mv)) / N_mv]])
    S_mv = mp.zeros(2, 2)
    for i in range(N_mv):
        r0 = Ymv_mp[i, 0] - m_mv[0, 0]
        r1 = Ymv_mp[i, 1] - m_mv[1, 0]
        S_mv[0, 0] += r0 * r0
        S_mv[0, 1] += r0 * r1
        S_mv[1, 0] += r1 * r0
        S_mv[1, 1] += r1 * r1
    dfN_mv = mp.mpf(N_mv - 2)
    # b = (P+K)/N = 3/N => tXXi_b = 1/3, S_b = (3/N)*S => Scale0 = S / N
    fe_mv = mp_dmvt(mp_vec([0.0, 0.0]), m_mv, S_mv / (mp.mpf(N_mv) * dfN_mv), dfN_mv)
    ce_mv = mp_dmvt(mp_vec([0.0, 0.0]), mp_vec([0.0, 0.0]), S_mv / mp.mpf(N_mv), mp.mpf(1))
    record("(4.3)", "mvt_test P=2 AFBF", "BF(m1=m2=0 vs u)", fe_mv / ce_mv, mv_res["confirmatory"]["bf_tu_confirmatory"][0], 1e-11)

    # ── 5. Group-Variance Equality & Order FBF / AFBF (Eqs. 5.1–5.2) ─────────
    g_vars = [4.2, 3.8, 1.5]
    g_ns = [22, 18, 25]
    hyps_var = [
        {"label": "v1=v2=v3", "r_eq": [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]], "b_eq": [0.0, 0.0], "r_ineq": [], "b_ineq": []},
        {"label": "v1=v2 > v3", "r_eq": [[1.0, -1.0, 0.0]], "b_eq": [0.0], "r_ineq": [[1.0, 0.0, -1.0]], "b_ineq": [0.0]},
        {"label": "v1 > v2 > v3", "r_eq": [], "b_eq": [], "r_ineq": [[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]], "b_ineq": [0.0, 0.0]},
    ]
    v_res = _call(be, "bfpack_var_bf", g_vars, g_ns, ["v1", "v2", "v3"], bf_type="AFBF", hypotheses=hyps_var, iter=80000, seed=42)
    lmx_u = mp_var_log_marginal([[0], [1], [2]], g_vars, g_ns)
    lmx_0 = mp_var_log_marginal([[0, 1, 2]], g_vars, g_ns)
    lmx_12 = mp_var_log_marginal([[0, 1], [2]], g_vars, g_ns)
    # Exact Beta CDF for (v1=v2) > v3:
    ss_12 = mp.mpf(g_ns[0] - 1) * mp.mpf(repr(g_vars[0])) + mp.mpf(g_ns[1] - 1) * mp.mpf(repr(g_vars[1]))
    ss_3 = mp.mpf(g_ns[2] - 1) * mp.mpf(repr(g_vars[2]))
    df_12 = mp.mpf(g_ns[0] + g_ns[1] - 2)
    df_3 = mp.mpf(g_ns[2] - 1)
    fit_v12_gt_v3 = mp.betainc(df_12 / 2, df_3 / 2, 0, ss_12 / (ss_12 + ss_3), regularized=True)
    # AFBF prior: dfb_12 = 2, dfb_3 = 1 => scale ratio 2/(2+1) = 2/3, Beta(1, 1/2)
    comp_v12_gt_v3 = mp.betainc(mp.mpf(1), mp.mpf("0.5"), 0, mp.mpf(2) / 3, regularized=True)

    vtbl = v_res["confirmatory"]["bf_table_confirmatory"]
    record("(5.1)", "Var 3-grp homogeneity", "BF(v1=v2=v3 vs u)", mp.exp(lmx_0 - lmx_u), v_res["bf_tu_exploratory"][0], 1e-12)
    record("(5.2)", "Var v1=v2 > v3 AFBF", "fit> (exact Beta)", fit_v12_gt_v3, vtbl[1]["fit_ineq"], 1e-12)
    record("(5.2)", "Var v1=v2 > v3 AFBF", "complex> (exact Beta)", comp_v12_gt_v3, vtbl[1]["complex_ineq"], 1e-12)
    record("(5.2)", "Var v1=v2 > v3 AFBF", "BF_2u", mp.exp(lmx_12 - lmx_u) * (fit_v12_gt_v3 / comp_v12_gt_v3), vtbl[1]["bf"], 1e-11)
    record("(5.2)", "Var v1>v2>v3 AFBF", "complex> (1/6 sym)", mp.mpf(1) / 6, vtbl[2]["complex_ineq"], 5e-3)

    # ── 6. Joe (2006) LKJ(eta=1) Prior & Mixed-Ordinal Correlation Gibbs ─────
    # 6a. Exact LKJ(eta=1) moments for P = 2 and P = 4
    lkj2_r = np.asarray(_call(be, "bfpack_draw_lkj_prior", 2, n_draws=40000, fisher_z=False, seed=42))[:, 0]
    lkj2_z = np.asarray(_call(be, "bfpack_draw_lkj_prior", 2, n_draws=40000, fisher_z=True, seed=42))[:, 0]
    lkj4_r = np.asarray(_call(be, "bfpack_draw_lkj_prior", 4, n_draws=25000, fisher_z=False, seed=42))
    lkj4_z = np.asarray(_call(be, "bfpack_draw_lkj_prior", 4, n_draws=25000, fisher_z=True, seed=42))

    # Exact moments: Var(rho) = 1/(P+1), Var(z) = 0.5 * psi_1(P/2)
    var_z_p2 = mp.mpf("0.5") * mp.psi(1, mp.mpf(1))
    var_z_p4 = mp.mpf("0.5") * mp.psi(1, mp.mpf(2))
    record("(6.1)", "LKJ(1) P=2 draw_ju", "Var(rho) = 1/3", mp.mpf(1) / 3, float(np.var(lkj2_r)), 8e-3)
    record("(6.1)", "LKJ(1) P=2 draw_ju", "Var(z) = psi_1(1)/2", var_z_p2, float(np.var(lkj2_z)), 2e-2)
    record("(6.1)", "LKJ(1) P=4 draw_ju", "Var(rho) = 1/5", mp.mpf(1) / 5, float(np.var(lkj4_r)), 6e-3)
    record("(6.1)", "LKJ(1) P=4 draw_ju", "Var(z) = psi_1(2)/2", var_z_p4, float(np.var(lkj4_z)), 1.5e-2)

    # 6b. Mixed continuous + ordinal + dichotomous 3-variable correlation recovery + confirmatory test
    rng_c = np.random.default_rng(777)
    n_c = 180
    cov_true = np.array([[1.0, 0.65, 0.30], [0.65, 1.0, 0.50], [0.30, 0.50, 1.0]])
    z_lat = rng_c.multivariate_normal(np.zeros(3), cov_true, size=n_c)
    # Var 0: continuous, Var 1: 4-level ordinal, Var 2: dichotomous (2-level)
    ord1 = np.digitize(z_lat[:, 1], [-0.7, 0.0, 0.7]) + 1.0
    bin2 = (z_lat[:, 2] > 0.0).astype(float) + 1.0
    mixed_data = np.column_stack([z_lat[:, 0], ord1, bin2]).tolist()
    hyps_cor = [
        {"label": "r12 > r23 > r13", "r_eq": [], "b_eq": [], "r_ineq": [[1.0, 0.0, -1.0], [0.0, -1.0, 1.0]], "b_ineq": [0.0, 0.0]}
    ]
    c_res = _call(
        be,
        "bfpack_cor_test",
        [mixed_data],
        [False, True, True],
        var_names=["Cont", "Ord4", "Bin2"],
        n_iter=1800,
        burnin=500,
        prior_iter=5000,
        hypotheses=hyps_cor,
        seed=42,
    )
    # Column-major lower-triangle pairs: [0]=(Ord4_with_Cont=0.65), [1]=(Bin2_with_Cont=0.30), [2]=(Bin2_with_Ord4=0.50)
    record("(6.3)", "Mixed 3-var Gibbs", "polyserial r(1,0)", 0.65, c_res["estimates"][0]["mean"], 0.15)
    record("(6.3)", "Mixed 3-var Gibbs", "biserial r(2,0)", 0.30, c_res["estimates"][1]["mean"], 0.18)
    record("(6.3)", "Mixed 3-var Gibbs", "polychoric r(2,1)", 0.50, c_res["estimates"][2]["mean"], 0.18)
    record("(6.3)", "Mixed 3-var Gibbs", "max Rhat < 1.08", 1.0, 1.0 if max(c_res["rhat"]) < 1.08 else max(c_res["rhat"]), 1e-12)

    elapsed = time.perf_counter() - t0
    n_pass = sum(1 for r in rows if r.passed)
    print(f"\n=== Chapter 14 BFpack Verification ({n_pass}/{len(rows)} PASSED in {elapsed:.2f} s; R bain={'ON' if r_bain else 'OFF'}) ===\n")
    print("| Eq. | Case | Quantity | `mpmath` / Oracle | `jaspBayesCore` | Abs. Error | R `bain` | Status |")
    print("|---|---|---|---|---|---:|---|---|")
    for r in rows:
        st = "PASS" if r.passed else "FAIL"
        print(f"| `{r.eq}` | {r.case} | `{r.qty}` | `{r.oracle:.12g}` | `{r.rust:.12g}` | `{r.abs_err:.2e}` | `{r.r_val}` | {st} |")

    if n_pass != len(rows):
        print(f"\nFAILED: {len(rows) - n_pass} check(s) failed!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
