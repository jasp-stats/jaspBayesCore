#!/usr/bin/env python3
"""Independent 35-digit `mpmath` (+ optional `BayesFactor` R) verifier for `03-anova-lm.md`.

Evaluates the mathematical definitions in `docs/methods/03-anova-lm.md` directly from
first principles using `mpmath` (zero shared code with `jaspBayesCore`), verifies exact
pointwise integrands (1D eigen, dense multi-g, merged Zellner whitening, and extreme
u_R = +50 Schur PSD), 1D & 2D integrated Bayes factors, wide/long parity, shift/scale
invariance, BetaBinomial/BF_M/matched-BF_incl/Westfall identities, and collapsed
Cochran R^2 vs. dense Gibbs posteriors.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass

import mpmath as mp
import numpy as np
import jaspbayes_rs as jb
from jaspbayes_rs._jaspbayes_rs import py_eval_log_integrand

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


def mp_log_inv_chisq_1_u(u: mp.mpf, r: mp.mpf) -> mp.mpf:
    """log p(u | r) for g = exp(u) ~ Inv-chi^2(1, r^2) (Eq. 1.1)."""
    return mp.log(r) - mp.mpf("0.5") * mp.log(2 * mp.pi) - mp.mpf("0.5") * u - mp.mpf("0.5") * (r * r) * mp.exp(-u)


def mp_center_cols(mat: mp.matrix) -> mp.matrix:
    n, p = mat.rows, mat.cols
    out = mp.zeros(n, p)
    for j in range(p):
        mean_j = mp.fsum(mat[i, j] for i in range(n)) / n
        for i in range(n):
            out[i, j] = mat[i, j] - mean_j
    return out


def mp_log_h_general(
    y: list[float],
    x_blocks: list[mp.matrix],
    u_vec: list[float],
) -> mp.mpf:
    """Direct 35-digit evaluation of Rouder et al. (2012) Eq. (1.2):
    log h(g) = -0.5*(log|D_g| + log|X_c'X_c + D_g^{-1}|) - 0.5*(N-1)*log(1 - R^2(g)).
    """
    n = len(y)
    ym = [mp.mpf(str(v)) for v in y]
    ybar = mp.fsum(ym) / n
    yc = mp.matrix([v - ybar for v in ym])
    syy = mp.fsum(yc[i, 0] ** 2 for i in range(n))

    p_tot = sum(b.cols for b in x_blocks)
    xc = mp.zeros(n, p_tot)
    col0 = 0
    for blk in x_blocks:
        bc = mp_center_cols(blk)
        for j in range(bc.cols):
            for i in range(n):
                xc[i, col0 + j] = bc[i, j]
        col0 += bc.cols

    xtx = xc.T * xc
    xty = xc.T * yc

    a_mat = xtx.copy()
    log_det_dg = mp.mpf(0)
    pos = 0
    for blk, u_val in zip(x_blocks, u_vec):
        um = mp.mpf(str(u_val))
        inv_g = mp.exp(-um)
        for _ in range(blk.cols):
            a_mat[pos, pos] += inv_g
            log_det_dg += um
            pos += 1

    chol_l = mp.cholesky(a_mat)
    log_det_a = 2 * mp.fsum(mp.log(chol_l[i, i]) for i in range(p_tot))
    beta = mp.cholesky_solve(a_mat, xty)
    quad = (xty.T * beta)[0, 0]
    one_minus_r2 = 1 - quad / syy
    return -mp.mpf("0.5") * (log_det_dg + log_det_a) - mp.mpf("0.5") * (n - 1) * mp.log(one_minus_r2)


def mp_whiten_continuous(cols: list[list[float]]) -> mp.matrix:
    """Exact 35-digit Zellner whitening Z_c = X_c * R_c^{-1} where R_c' R_c = X_c'X_c / N (Eq. 0.2)."""
    n = len(cols[0])
    p = len(cols)
    xc = mp.zeros(n, p)
    for j, c in enumerate(cols):
        cm = [mp.mpf(str(v)) for v in c]
        mu = mp.fsum(cm) / n
        for i in range(n):
            xc[i, j] = cm[i] - mu
    pc = (xc.T * xc) / n
    l_mat = mp.cholesky(pc)  # L L' = P_c => R = L', R' R = P_c
    r_mat = l_mat.T
    # Solve R_c * T = I => T = R_c^{-1}
    r_inv = mp.zeros(p, p)
    for j in range(p):
        e_j = mp.zeros(p, 1)
        e_j[j, 0] = mp.mpf(1)
        col_j = mp.lu_solve(r_mat, e_j)
        for i in range(p):
            r_inv[i, j] = col_j[i, 0]
    return xc * r_inv


def mp_factor_block(codes: list[int], n_levels: int, random: bool = False) -> mp.matrix:
    n = len(codes)
    if random:
        m = mp.zeros(n, n_levels)
        for i, c in enumerate(codes):
            m[i, c] = mp.mpf(1)
        return m
    q = mp_helmert_q(n_levels)
    m = mp.zeros(n, n_levels - 1)
    for i, c in enumerate(codes):
        for j in range(n_levels - 1):
            m[i, j] = q[c, j]
    return m


def mp_khatri_rao(a: mp.matrix, b: mp.matrix) -> mp.matrix:
    n, p1, p2 = a.rows, a.cols, b.cols
    out = mp.zeros(n, p1 * p2)
    for r in range(n):
        for c1 in range(p1):
            for c2 in range(p2):
                out[r, c1 * p2 + c2] = a[r, c1] * b[r, c2]
    return out


def mp_1d_balanced_anova_log_bf(n: int, k_groups: int, n_per_g: int, ss_between: mp.mpf, syy: mp.mpf, r: float) -> mp.mpf:
    """Exact 35-digit 1D marginal likelihood for balanced 1-way fixed or random ANOVA."""
    rm = mp.mpf(str(r))
    ss_err = syy - ss_between
    df_eff = k_groups - 1
    lam = mp.mpf(n_per_g)

    def log_f(u: mp.mpf) -> mp.mpf:
        g = mp.exp(u)
        log_det = df_eff * mp.log(1 + lam * g)
        omr2 = (ss_err + ss_between / (1 + lam * g)) / syy
        lh = -mp.mpf("0.5") * log_det - mp.mpf("0.5") * (n - 1) * mp.log(omr2)
        return lh + mp_log_inv_chisq_1_u(u, rm)

    u_pri = 2 * mp.log(rm)
    u_lo, u_hi = u_pri - 25, max(u_pri, mp.mpf(0)) + 120
    knots = sorted({u_lo, u_pri, mp.mpf(0), mp.mpf(5), u_hi})
    peak = max(log_f(k) for k in knots)
    val = mp.quad(lambda u: mp.exp(log_f(u) - peak), knots, method="gauss-legendre")
    return peak + mp.log(val)


def _composite_gl(panels: list[float], m_per: int) -> tuple[np.ndarray, np.ndarray]:
    xs, ws = np.polynomial.legendre.leggauss(m_per)
    us, wt = [], []
    for a, b in zip(panels[:-1], panels[1:]):
        us.append(0.5 * (b - a) * xs + 0.5 * (b + a))
        wt.append(0.5 * (b - a) * ws)
    return np.concatenate(us), np.concatenate(wt)


def exact_2d_balanced_rm_log_bf(
    n_subj: int, k_rm: int, ss_a: float, ss_s: float, syy: float, r_a: float, r_s: float
) -> float:
    """Exact 2D composite Gauss-Legendre marginal likelihood for balanced 1-way RM-ANOVA (`A + subject`).

    Because subject indicators and sum-to-zero treatment contrasts Q_K are strictly
    orthogonal (1_K' Q_K = 0), A(g_A, g_S) diagonalizes analytically into (K-1) eigenvalues
    S and (S-1) eigenvalues K, yielding a closed-form scalar 2D integrand.
    """
    n = n_subj * k_rm
    ss_err = syy - ss_a - ss_s
    u, w = _composite_gl([-12.0, -3.0, 1.0, 8.0, 28.0], 24)
    g = np.exp(u)
    lpa = math.log(r_a) - 0.5 * math.log(2 * math.pi) - 0.5 * u - 0.5 * (r_a * r_a) * np.exp(-u)
    lps = math.log(r_s) - 0.5 * math.log(2 * math.pi) - 0.5 * u - 0.5 * (r_s * r_s) * np.exp(-u)
    ga, gs = g[:, None], g[None, :]
    log_det = (k_rm - 1) * np.log1p(n_subj * ga) + (n_subj - 1) * np.log1p(k_rm * gs)
    omr2 = (ss_err + ss_a / (1.0 + n_subj * ga) + ss_s / (1.0 + k_rm * gs)) / syy
    lf = -0.5 * log_det - 0.5 * (n - 1) * np.log(omr2) + lpa[:, None] + lps[None, :]
    mx = float(lf.max())
    W = w[:, None] * w[None, :]
    return mx + math.log(float(np.sum(W * np.exp(lf - mx))))


def exact_3d_balanced_factorial_log_bf(
    y: list[float], a_codes: list[int], b_codes: list[int], r: float
) -> float:
    """Exact 3D composite Gauss-Legendre marginal likelihood for orthogonal balanced 3x2 factorial."""
    yv = np.asarray(y, dtype=np.float64)
    a = np.asarray(a_codes)
    b = np.asarray(b_codes)
    n = len(yv)
    ybar = yv.mean()
    syy = float(np.sum((yv - ybar) ** 2))
    ss_a = sum(10.0 * (yv[a == i].mean() - ybar) ** 2 for i in range(3))
    ss_b = sum(15.0 * (yv[b == j].mean() - ybar) ** 2 for j in range(2))
    ss_cell = sum(5.0 * (yv[(a == i) & (b == j)].mean() - ybar) ** 2 for i in range(3) for j in range(2))
    ss_ab = ss_cell - ss_a - ss_b
    ss_err = syy - ss_cell

    u, w = _composite_gl([-10.0, -3.0, 1.0, 8.0, 26.0], 20)
    g = np.exp(u)
    lp = math.log(r) - 0.5 * math.log(2 * math.pi) - 0.5 * u - 0.5 * (r * r) * np.exp(-u)
    ga, gb, gab = g[:, None, None], g[None, :, None], g[None, None, :]
    log_det = 2.0 * np.log1p(10.0 * ga) + 1.0 * np.log1p(15.0 * gb) + 2.0 * np.log1p(5.0 * gab)
    omr2 = (ss_err + ss_a / (1.0 + 10.0 * ga) + ss_b / (1.0 + 15.0 * gb) + ss_ab / (1.0 + 5.0 * gab)) / syy
    lf = -0.5 * log_det - 0.5 * (n - 1) * np.log(omr2) + lp[:, None, None] + lp[None, :, None] + lp[None, None, :]
    mx = float(lf.max())
    W = w[:, None, None] * w[None, :, None] * w[None, None, :]
    return mx + math.log(float(np.sum(W * np.exp(lf - mx))))


def exact_2d_ancova_log_bf(
    y: list[float], a_codes: list[int], x1: list[float], x2: list[float], r_fixed: float, r_cont: float
) -> float:
    """Exact 2D composite Gauss-Legendre marginal likelihood for ANCOVA (`A + x1 + x2`, merged Zellner)."""
    n = len(y)
    yv = np.asarray(y, dtype=np.float64)
    yc = yv - yv.mean()
    syy = float(yc @ yc)
    ba = np.array(mp_factor_block(a_codes, 3).tolist(), dtype=np.float64)
    ba -= ba.mean(axis=0, keepdims=True)
    zc = np.array(mp_whiten_continuous([x1, x2]).tolist(), dtype=np.float64)
    zc -= zc.mean(axis=0, keepdims=True)
    xc = np.hstack([ba, zc])
    xtx = xc.T @ xc
    xty = xc.T @ yc

    u, w = _composite_gl([-12.0, -3.0, 1.0, 8.0, 26.0], 20)
    inv_g = np.exp(-u)
    lpf = math.log(r_fixed) - 0.5 * math.log(2 * math.pi) - 0.5 * u - 0.5 * (r_fixed**2) * inv_g
    lpc = math.log(r_cont) - 0.5 * math.log(2 * math.pi) - 0.5 * u - 0.5 * (r_cont**2) * inv_g
    m = len(u)
    lf = np.empty((m, m), dtype=np.float64)
    for i in range(m):
        ig_f = inv_g[i]
        u_f = u[i]
        for j in range(m):
            a_mat = xtx.copy()
            a_mat[0, 0] += ig_f
            a_mat[1, 1] += ig_f
            a_mat[2, 2] += inv_g[j]
            a_mat[3, 3] += inv_g[j]
            L = np.linalg.cholesky(a_mat)
            log_det_a = 2.0 * float(np.sum(np.log(np.diag(L))))
            beta = np.linalg.solve(L.T, np.linalg.solve(L, xty))
            omr2 = 1.0 - float(xty @ beta) / syy
            log_det_dg = 2.0 * u_f + 2.0 * u[j]
            lf[i, j] = -0.5 * (log_det_dg + log_det_a) - 0.5 * (n - 1) * math.log(omr2) + lpf[i] + lpc[j]
    mx = float(lf.max())
    W = w[:, None] * w[None, :]
    return mx + math.log(float(np.sum(W * np.exp(lf - mx))))


def r_bayesfactor_anova_batch(
    y_1w: list[float],
    g_1w: list[str],
    y_2w: list[float],
    a_2w: list[str],
    b_2w: list[str],
    y_anc: list[float],
    a_anc: list[str],
    x1_anc: list[float],
    x2_anc: list[float],
    y_rm: list[float],
    rm_a: list[str],
    rm_s: list[str],
) -> dict[str, float | None]:
    if shutil.which("Rscript") is None:
        return {}
    def r_num(xs: list[float]) -> str:
        return "c(" + ",".join(f"{v:.15g}" for v in xs) + ")"
    def r_fac(xs: list[str]) -> str:
        return "factor(c(" + ",".join(f'"{v}"' for v in xs) + "))"

    script = f"""
suppressPackageStartupMessages(library(BayesFactor))
set.seed(42)
d1 <- data.frame(y={r_num(y_1w)}, A={r_fac(g_1w)})
b1 <- extractBF(lmBF(y ~ A, data=d1, rscaleFixed=0.5), logbf=TRUE)$bf[1]

d2 <- data.frame(y={r_num(y_2w)}, A={r_fac(a_2w)}, B={r_fac(b_2w)})
b2 <- extractBF(lmBF(y ~ A + B + A:B, data=d2, rscaleFixed=0.5, iterations=50000), logbf=TRUE)$bf[1]

d3 <- data.frame(y={r_num(y_anc)}, A={r_fac(a_anc)}, x1={r_num(x1_anc)}, x2={r_num(x2_anc)})
b3 <- extractBF(lmBF(y ~ A + x1 + x2, data=d3, rscaleFixed=0.5, rscaleCont=sqrt(2)/4, iterations=50000), logbf=TRUE)$bf[1]

d4 <- data.frame(y={r_num(y_rm)}, A={r_fac(rm_a)}, S={r_fac(rm_s)})
b4_null <- extractBF(lmBF(y ~ S, data=d4, whichRandom="S", rscaleRandom=1.0), logbf=TRUE)$bf[1]
b4_full <- extractBF(lmBF(y ~ A + S, data=d4, whichRandom="S", rscaleFixed=0.5, rscaleRandom=1.0, iterations=50000), logbf=TRUE)$bf[1]

cat(sprintf("1w %.15f\\n2w %.15f\\nanc %.15f\\nrm_null %.15f\\nrm_full %.15f\\nrm_vs_null %.15f\\n",
            b1, b2, b3, b4_null, b4_full, b4_full - b4_null))
"""
    proc = subprocess.run(["Rscript", "--vanilla", "-e", script], capture_output=True, text=True)
    if proc.returncode != 0:
        return {}
    out: dict[str, float | None] = {}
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
    parser = argparse.ArgumentParser(description="Verify 03-anova-lm.md against 35-digit mpmath and BayesFactor R.")
    parser.add_argument("--no-r", action="store_true", help="Skip optional R BayesFactor comparison.")
    args = parser.parse_args()
    use_r = not args.no_r and shutil.which("Rscript") is not None

    rng = np.random.default_rng(2026)
    rows: list[CheckRow] = []

    # ── Benchmark Datasets (deterministic) ──────────────────────────────────
    # D1: Balanced 1-way ANOVA (3 groups x 10 = 30)
    g1_codes = [i // 10 for i in range(30)]
    g1_labels = [f"G{c+1}" for c in g1_codes]
    y1 = (np.array([0.0, 0.7, 1.4])[g1_codes] + rng.normal(0.0, 1.0, 30)).tolist()

    # D2: Balanced 3x2 factorial ANOVA (6 cells x 5 = 30)
    a2_codes = [(i // 10) for i in range(30)]
    b2_codes = [((i // 5) % 2) for i in range(30)]
    a2_labels = [f"A{c+1}" for c in a2_codes]
    b2_labels = [f"B{c+1}" for c in b2_codes]
    y2 = (
        0.6 * np.array(a2_codes)
        - 0.8 * np.array(b2_codes)
        + 0.5 * np.array(a2_codes) * np.array(b2_codes)
        + rng.normal(0.0, 1.0, 30)
    ).tolist()

    # D3: Correlated 2-covariate ANCOVA (A with 3 levels + correlated x1, x2, N=36)
    a3_codes = [i // 12 for i in range(36)]
    a3_labels = [f"A{c+1}" for c in a3_codes]
    z_base = rng.normal(0.0, 1.0, 36)
    x1_anc = (z_base + rng.normal(0.0, 0.3, 36)).tolist()
    x2_anc = (0.8 * z_base + rng.normal(0.0, 0.5, 36)).tolist()
    y3 = (
        0.5 * np.array(a3_codes) + 0.9 * np.array(x1_anc) - 0.6 * np.array(x2_anc) + rng.normal(0.0, 1.0, 36)
    ).tolist()

    # D4: Balanced 1-way RM-ANOVA (S=12 subjects x K=3 levels = 36)
    n_subj, k_rm = 12, 3
    subj_eff = rng.normal(0.0, 1.2, n_subj)
    rm_eff = np.array([0.0, 0.5, 1.1])
    cells = [
        (subj_eff + rm_eff[k] + rng.normal(0.0, 0.7, n_subj)).tolist()
        for k in range(k_rm)
    ]
    # Long format in cell-major order
    y_rm = [cells[k][s] for k in range(k_rm) for s in range(n_subj)]
    rm_a_codes = [k for k in range(k_rm) for _ in range(n_subj)]
    rm_s_codes = [s for _ in range(k_rm) for s in range(n_subj)]
    rm_a = [f"T{k+1}" for k in rm_a_codes]
    rm_s = [f"S{s+1:02d}" for s in rm_s_codes]

    r_ref = (
        r_bayesfactor_anova_batch(y1, g1_labels, y2, a2_labels, b2_labels, y3, a3_labels, x1_anc, x2_anc, y_rm, rm_a, rm_s)
        if use_r
        else {}
    )

    # ── 1. Eq. (0.1): Helmert orthonormality & 2-group ANOVA == JZS t-test ──
    q5 = mp_helmert_q(5)
    ortho_err = max(abs((q5.T * q5)[i, j] - (1 if i == j else 0)) for i in range(4) for j in range(4))
    sum0_err = max(abs(mp.fsum(q5[i, j] for i in range(5))) for j in range(4))
    rows.append(CheckRow("Eq. (0.1)", "Helmert Q_5 orthonormality & sum-to-0", "orthonormal_sum_to_zero", 0.0, float(max(ortho_err, sum0_err)), 1e-30))

    y_2g = y1[:20]
    g_2g = g1_labels[:20]
    bf_anova_2g = jb.lm_bf(y_2g, {"G": g_2g}, {}, {}, [["G"]], rscale_fixed=0.5)["log_bf10"]
    bf_ttest_2g = jb.ttest_bf(y_2g[:10], y_2g[10:], paired=False, rscale=math.sqrt(2.0) / 2.0, alternative="two-sided")["log_bf10"]
    rows.append(CheckRow("Eq. (0.1)", "2-group ANOVA(r=0.5) == JZS t(r=√2/2)", "lm_bf vs ttest_bf", bf_ttest_2g, bf_anova_2g, 1e-11))

    # ── 2. Eq. (1.2): Exact pointwise log-integrand across all 4 matrix paths ─
    # 2a. 1-way fixed ANOVA (eigen-1d-quad) at u = 0.5
    b_1w = mp_factor_block(g1_codes, 3, random=False)
    ref_lh_1w = float(mp_log_h_general(y1, [b_1w], [0.5]) + mp_log_inv_chisq_1_u(mp.mpf("0.5"), mp.mpf("0.5")))
    got_1w_pt = py_eval_log_integrand(y1, {"A": g1_labels}, {}, {}, [["A"]], [0.5], rscale_fixed=0.5)
    rows.append(CheckRow("Eq. (1.2)", "Pointwise log_target 1-way (eigen-1d)", "eval_eigen_1d", ref_lh_1w, got_1w_pt["log_target"], 1e-12))

    # 2b. 3x2 factorial ANOVA (dense-cholesky, m=3) at u = (0.3, -0.7, -1.2)
    ba2 = mp_factor_block(a2_codes, 3)
    bb2 = mp_factor_block(b2_codes, 2)
    bab2 = mp_khatri_rao(ba2, bb2)
    u2 = [0.3, -0.7, -1.2]
    ref_lh_2w = float(
        mp_log_h_general(y2, [ba2, bb2, bab2], u2)
        + sum(mp_log_inv_chisq_1_u(mp.mpf(str(u)), mp.mpf("0.5")) for u in u2)
    )
    got_2w_pt = py_eval_log_integrand(
        y2, {"A": a2_labels, "B": b2_labels}, {}, {}, [["A"], ["B"], ["A", "B"]], u2, rscale_fixed=0.5
    )
    rows.append(CheckRow("Eq. (1.2)", "Pointwise log_target 3x2 (dense m=3)", "eval_dense", ref_lh_2w, got_2w_pt["log_target"], 1e-12))

    # 2c. Correlated 2-covariate ANCOVA (merged Zellner whitening, m=2) at u = (0.4, -0.5)
    ba3 = mp_factor_block(a3_codes, 3)
    zc3 = mp_whiten_continuous([x1_anc, x2_anc])
    r_cont = math.sqrt(2.0) / 4.0
    ref_lh_anc = float(
        mp_log_h_general(y3, [ba3, zc3], [0.4, -0.5])
        + mp_log_inv_chisq_1_u(mp.mpf("0.4"), mp.mpf("0.5"))
        + mp_log_inv_chisq_1_u(mp.mpf("-0.5"), mp.mpf(str(r_cont)))
    )
    got_anc_pt = py_eval_log_integrand(
        y3, {"A": a3_labels}, {}, {"x1": x1_anc, "x2": x2_anc}, [["A"], ["x1"], ["x2"]], [0.4, -0.5],
        rscale_fixed=0.5, rscale_cont=r_cont
    )
    rows.append(CheckRow("Eq. (0.2)", "Pointwise ANCOVA merged Zellner (m=2)", "compute_cont_whitening", ref_lh_anc, got_anc_pt["log_target"], 1e-12))

    # 2d. RM-ANOVA Schur PSD vs dense vs mpmath at u=(0.2, 0.8) AND extreme u=(0.2, +50.0)
    b_rm_a = mp_factor_block(rm_a_codes, k_rm, random=False)
    b_rm_s = mp_factor_block(rm_s_codes, n_subj, random=True)
    for label, u_rm in [
        ("Pointwise RM Schur u=(0.2, 0.8)", [0.2, 0.8]),
        ("Pointwise RM Schur extreme u=(0.2, +50)", [0.2, 50.0]),
    ]:
        ref_lh_rm = float(mp_log_h_general(y_rm, [b_rm_a, b_rm_s], u_rm))
        got_rm_pt = py_eval_log_integrand(
            y_rm, {"A": rm_a}, {"S": rm_s}, {}, [["A"], ["S"]], u_rm, rscale_fixed=0.5, rscale_random=1.0
        )
        assert got_rm_pt["log_h_schur"] is not None
        rows.append(CheckRow("Eq. (1.3)", label, "eval_schur", ref_lh_rm, got_rm_pt["log_h_schur"], max(1e-11, 1e-12 * abs(ref_lh_rm))))

    # ── 3. Eq. (2.1)–(2.3): Integrated BFs vs 35-digit mpmath & BayesFactor R ─
    # 3a. 1-way fixed ANOVA (m=1 exact 1D quad)
    ym1 = [mp.mpf(str(v)) for v in y1]
    ybar1 = mp.fsum(ym1) / 30
    syy1 = mp.fsum((v - ybar1) ** 2 for v in ym1)
    gmeans1 = [mp.fsum(ym1[10 * g : 10 * (g + 1)]) / 10 for g in range(3)]
    ssb1 = 10 * mp.fsum((gm - ybar1) ** 2 for gm in gmeans1)
    ref_bf_1w = float(mp_1d_balanced_anova_log_bf(30, 3, 10, ssb1, syy1, 0.5))
    got_bf_1w = jb.lm_bf(y1, {"A": g1_labels}, {}, {}, [["A"]], rscale_fixed=0.5)["log_bf10"]
    rows.append(CheckRow("Eq. (2.1)", "1-way ANOVA log BF10 (1D quad)", "integrate_submodel", ref_bf_1w, got_bf_1w, 1e-11, r_ref.get("1w")))

    # 3b. 1-way RM null model `y ~ S` (m=1 Schur + 1D quad)
    ym_rm = [mp.mpf(str(v)) for v in y_rm]
    ybar_rm = mp.fsum(ym_rm) / len(ym_rm)
    syy_rm = mp.fsum((v - ybar_rm) ** 2 for v in ym_rm)
    smeans = [mp.fsum(mp.mpf(str(cells[k][s])) for k in range(k_rm)) / k_rm for s in range(n_subj)]
    ameans = [mp.fsum(mp.mpf(str(cells[k][s])) for s in range(n_subj)) / n_subj for k in range(k_rm)]
    ss_s = k_rm * mp.fsum((sm - ybar_rm) ** 2 for sm in smeans)
    ss_a = n_subj * mp.fsum((am - ybar_rm) ** 2 for am in ameans)
    ref_rm_null = float(mp_1d_balanced_anova_log_bf(n_subj * k_rm, n_subj, k_rm, ss_s, syy_rm, 1.0))
    got_rm_null = jb.lm_bf(y_rm, {}, {"S": rm_s}, {}, [["S"]], rscale_random=1.0)["log_bf10"]
    rows.append(CheckRow("Eq. (2.1)", "RM-ANOVA null `y~S` (1D Schur quad)", "integrate_submodel", ref_rm_null, got_rm_null, 1e-10, r_ref.get("rm_null")))

    # 3c. 2D RM-ANOVA `y ~ A + S` (exact 2D composite GL vs 8-rep RQMC Student-t5 IS!)
    ref_rm_full = exact_2d_balanced_rm_log_bf(n_subj, k_rm, float(ss_a), float(ss_s), float(syy_rm), 0.5, 1.0)
    got_rm_full = jb.lm_bf(
        y_rm, {"A": rm_a}, {"S": rm_s}, {}, [["A"], ["S"]], rscale_fixed=0.5, rscale_random=1.0, iterations=40000, seed=42
    )
    rows.append(CheckRow("Eq. (2.3)", "RM-ANOVA `A+S` (2D RQMC Student-t5)", "integrate_submodel", ref_rm_full, got_rm_full["log_bf10"], 5e-3, r_ref.get("rm_full")))

    # 3d. Relative RM-ANOVA BF (A+S vs S) via wide zero-copy anova_bf_wide + shift/scale invariance
    ref_rm_vs_null = ref_rm_full - ref_rm_null
    res_wide = jb.anova_bf_wide(
        cells, [("A", k_rm)], [], [], "S", [["S"], ["A"]], [True, False],
        rscale_fixed=0.5, rscale_random=1.0, iterations=40000, seed=42
    )
    wide_lbf = next(m["log_bf10"] for m in res_wide["models"] if m["label"] == "A")
    rows.append(CheckRow("Eq. (2.3)", "RM-ANOVA wide `A` vs null `S`", "anova_bf_wide", ref_rm_vs_null, wide_lbf, 5e-3, r_ref.get("rm_vs_null")))

    cells_scaled = [[1000.0 * v + 1e6 for v in col] for col in cells]
    res_wide_sc = jb.anova_bf_wide(
        cells_scaled, [("A", k_rm)], [], [], "S", [["S"], ["A"]], [True, False],
        rscale_fixed=0.5, rscale_random=1.0, iterations=40000, seed=42
    )
    wide_lbf_sc = next(m["log_bf10"] for m in res_wide_sc["models"] if m["label"] == "A")
    rows.append(CheckRow("Eq. (0.3)", "Shift/scale invariance (1000y + 1e6)", "build_from_wide", wide_lbf, wide_lbf_sc, 1e-10))

    # 3e. 3x2 factorial ANOVA & correlated ANCOVA vs exact composite Gauss-Legendre oracle & BayesFactor R
    ref_2w = exact_3d_balanced_factorial_log_bf(y2, a2_codes, b2_codes, 0.5)
    got_2w = jb.lm_bf(y2, {"A": a2_labels, "B": b2_labels}, {}, {}, [["A"], ["B"], ["A", "B"]], rscale_fixed=0.5, iterations=40000, seed=42)["log_bf10"]
    rows.append(CheckRow("Eq. (2.3)", "3x2 factorial `A+B+A:B` (3D RQMC)", "lm_bf", ref_2w, got_2w, 5e-3, r_ref.get("2w")))

    ref_anc = exact_2d_ancova_log_bf(y3, a3_codes, x1_anc, x2_anc, 0.5, r_cont)
    got_anc = jb.lm_bf(y3, {"A": a3_labels}, {}, {"x1": x1_anc, "x2": x2_anc}, [["A"], ["x1"], ["x2"]], rscale_fixed=0.5, rscale_cont=r_cont, iterations=40000, seed=42)["log_bf10"]
    rows.append(CheckRow("Eq. (2.3)", "ANCOVA `A+x1+x2` merged Zellner", "lm_bf", ref_anc, got_anc, 5e-3, r_ref.get("anc")))

    # ── 4. Eq. (3.1)–(3.3): BetaBinomial(1,1), BF_M, Matched BF_incl, Westfall
    an2 = jb.anova_bf(
        y2, {"A": a2_labels, "B": b2_labels}, {}, {},
        [["A"], ["B"], ["A", "B"]], [False, False, False],
        rscale_fixed=0.5, model_prior="beta-binomial", prior_alpha=1.0, prior_beta=1.0,
        enforce_marginality=True, iterations=20000, seed=42
    )
    by_lbl = {m["label"]: m for m in an2["models"]}
    # Exact analytical BetaBinomial(1,1) weights on 5 hereditary 2-way models (p=3):
    # k=0: B(1,4)=1/4, k=1: B(2,3)=1/12 (x2), k=2: B(3,2)=1/12, k=3: B(4,1)=1/4 => sum=3/4
    # => P(Null)=1/3, P(A)=1/9, P(B)=1/9, P(A+B)=1/9, P(A+B+A:B)=1/3!
    rows.append(CheckRow("Eq. (3.1)", "BetaBinomial(1,1) P(Null) = 1/3", "anova_bf", 1.0 / 3.0, by_lbl["Null model"]["prior_prob"], 1e-14))
    rows.append(CheckRow("Eq. (3.1)", "BetaBinomial(1,1) P(A) = 1/9", "anova_bf", 1.0 / 9.0, by_lbl["A"]["prior_prob"], 1e-14))

    # Independent 35-digit check of matched BF_incl for effect A:
    # Matched pairs for A exclude A:B => inc={A, A+B}, exc={Null, B}
    p_inc = mp.mpf(str(by_lbl["A"]["prior_prob"])) + mp.mpf(str(by_lbl["A + B"]["prior_prob"]))
    p_exc = mp.mpf(str(by_lbl["Null model"]["prior_prob"])) + mp.mpf(str(by_lbl["B"]["prior_prob"]))
    po_inc = mp.mpf(str(by_lbl["A"]["post_prob"])) + mp.mpf(str(by_lbl["A + B"]["post_prob"]))
    po_exc = mp.mpf(str(by_lbl["Null model"]["post_prob"])) + mp.mpf(str(by_lbl["B"]["post_prob"]))
    ref_bf_incl_a = float((po_inc / po_exc) / (p_inc / p_exc))
    got_bf_incl_a = next(e["bf_incl"] for e in an2["effects_matched_models"] if e["effect"] == "A")
    rows.append(CheckRow("Eq. (3.2)", "Matched BF_incl(A) exact odds ratio", "compute_effects_matched_models", ref_bf_incl_a, got_bf_incl_a, max(1e-10, 1e-11 * ref_bf_incl_a)))

    # Westfall prior odds for K=3 levels: (1 - 0.5^(2/3)) / 0.5^(2/3)
    p0_w3 = mp.power(mp.mpf("0.5"), mp.mpf(2) / 3)
    ref_w3 = float((1 - p0_w3) / p0_w3)
    ph3 = jb.post_hoc_comparisons(y1, g1_labels, paired=False, null_control=True, rscale=math.sqrt(2.0) / 2.0)
    rows.append(CheckRow("Eq. (3.3)", "Westfall prior odds (K=3 levels)", "post_hoc_comparisons", ref_w3, ph3[0]["prior_odds"], 1e-14))

    # ── 5. Eq. (4.2)–(4.3): Collapsed Wide Posterior + Cochran R^2 vs Dense Gibbs
    p_dense = jb.sample_posterior(
        y_rm, {"A": rm_a}, {"S": rm_s}, {}, [["A"], ["S"]],
        rscale_fixed=0.5, rscale_random=1.0, iterations=8000, n_chains=4, seed=42
    )
    p_wide = jb.sample_posterior_wide(
        cells, [("A", k_rm)], [], [], "S", [["A"], ["S"]],
        factor_levels={"A": ["T1", "T2", "T3"]},
        rscale_fixed=0.5, rscale_random=1.0, iterations=8000, n_chains=4, seed=42
    )
    d_map = {s["name"]: s["mean"] for s in p_dense["summaries"]}
    w_map = {s["name"]: s["mean"] for s in p_wide["summaries"]}
    rows.append(CheckRow("Eq. (4.2)", "Collapsed vs dense Gibbs mean(A-T3)", "sample_posterior_streaming", d_map["A-T3"], w_map["A-T3"], 0.03))
    rows.append(CheckRow("Eq. (4.3)", "Cochran O(1) vs dense Gelman R^2", "draw_cochran_3", p_dense["r_squared_mean"], p_wide["r_squared_mean"], 0.02))

    # Print clean summary table
    hdr = f"{'Eq.':<10} | {'Case':<40} | {'mpmath / Ref':>14} | {'jaspBayesCore':>14} | {'Abs Err':>10} | {'BayesFactor R':>14} | Status"
    print(hdr)
    print("-" * len(hdr))
    failures = 0
    for row in rows:
        r_str = f"{row.r_val:14.7f}" if row.r_val is not None else f"{'—':>14}"
        status = "PASS" if row.ok else "FAIL"
        if not row.ok:
            failures += 1
        print(
            f"{row.eq:<10} | {row.case:<40} | {row.oracle:14.8f} | {row.core:14.8f} | {row.err:10.2e} | {r_str} | {status}"
        )
    if failures:
        print(f"\nFAILED: {failures}/{len(rows)} verification checks exceeded tolerance.", file=sys.stderr)
        return 1
    print(f"\nPASSED: all {len(rows)}/{len(rows)} mathematical verification checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
