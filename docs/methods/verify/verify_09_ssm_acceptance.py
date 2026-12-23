#!/usr/bin/env python3
"""Independent 50-digit `mpmath` (+ optional R `stats`) verifier for `09-ssm-acceptance.md`.

Evaluates every numbered equation in `docs/methods/09-ssm-acceptance.md` directly from
its mathematical definition at 50 decimal digits using `mpmath` (zero shared code with
`jaspBayesCore`), verifying:
  1. Exact normal-mixture quantile transport `eta = T(z; sigma, q, extra)` and exact
     implicit-function partial derivatives `d(eta)/d(z)` and `d(eta)/d(sigma)` across all
     regimes (origin, central `|z| < 0.1`, regular core, transition kink, jump tail,
     linear/log boundary `|z| = 5.5`, extreme Mills tail `|z| = 28`, and degenerate limits)
     (Eqs. 1.1–1.3).
  2. Exact unconstrained log-posterior `ln p(q)` and reverse-mode analytic gradients
     `grad_q ln p(q)` across single-lot (`T = 1`), extreme logits (`mu1 = +/- 1000`),
     simple multi-lot (`T = 6, K = 0`), and covariate (`T = 8, K = 2`) models (Eqs. 2.1–2.5).
  3. End-to-end parallel `nuts-rs` sampling (`jaspbayes_rs.sample_ssm_acceptance`):
     - Exact closed-form conjugate `T = 1` oracle: `theta[1] ~ Beta(a + y, b + n - y)`,
       decoupled `sigma_eta ~ HalfNormal(0, prior_sigma_sd)`, and
       `y_pred - y ~ BetaBinomial(s - n, a + y, b + n - y)` (Eqs. 3.1–3.2).
     - Exact per-draw `theta[t]` reconstruction and Bayes-rule `jump_responsibility`
       identity (Eq. 3.3), plus multi-lot covariate recovery and cancellation.
  4. Optional single-process R `stats` cross-check (`uniroot` mixture transport +
     `stats::pnorm` / conjugate Beta moments).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

import mpmath as mp
import numpy as np
import jaspbayes_rs as jb

mp.mp.dps = 50

JUMP_Q = mp.mpf("0.05")
JUMP_EXTRA = mp.mpf("1.5")


# ── Independent 50-Digit Mathematical Oracles (zero shared code with Rust) ───


def mp_phi_pdf(u: mp.mpf) -> mp.mpf:
    return mp.exp(-mp.mpf("0.5") * u * u) / mp.sqrt(2 * mp.pi)


def mp_log_phi_pdf(u: mp.mpf) -> mp.mpf:
    return -mp.mpf("0.5") * u * u - mp.mpf("0.5") * mp.log(2 * mp.pi)


def mp_surv(u: mp.mpf) -> mp.mpf:
    return mp.mpf("0.5") * mp.erfc(u / mp.sqrt(2))


def mp_log_surv(u: mp.mpf) -> mp.mpf:
    return mp.log(mp.mpf("0.5") * mp.erfc(u / mp.sqrt(2)))


def mp_inv_logit(u: mp.mpf) -> mp.mpf:
    if u >= 0:
        return 1 / (1 + mp.exp(-u))
    eu = mp.exp(u)
    return eu / (1 + eu)


def mp_log_inv_logit(u: mp.mpf) -> mp.mpf:
    if u >= 0:
        return -mp.log1p(mp.exp(-u))
    return u - mp.log1p(mp.exp(u))


def mp_log1m_inv_logit(u: mp.mpf) -> mp.mpf:
    if u >= 0:
        return -u - mp.log1p(mp.exp(-u))
    return -mp.log1p(mp.exp(u))


def mp_normal_mixture_transport(
    z: mp.mpf,
    sigma: mp.mpf,
    q: mp.mpf = JUMP_Q,
    extra: mp.mpf = JUMP_EXTRA,
) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    """50-digit exact transport root and implicit-function derivatives (Eqs. 1.2–1.3)."""
    broad = mp.sqrt(sigma * sigma + extra * extra)
    if q == 0 or extra == 0:
        return sigma * z, sigma, z
    if q == 1:
        return broad * z, broad, z * sigma / broad
    if z == 0:
        return mp.mpf(0), 1 / ((1 - q) / sigma + q / broad), mp.mpf(0)

    az = abs(z)
    # Solve log((1-q)*S(x/sigma) + q*S(x/broad)) = log(S(az)) in 50-digit arithmetic via bisection + Newton
    log_target = mp_log_surv(az)
    lo = sigma * az
    hi = broad * az
    for _ in range(200):
        mid = (lo + hi) / 2
        ls_r = mp.log(1 - q) + mp_log_surv(mid / sigma)
        ls_b = mp.log(q) + mp_log_surv(mid / broad)
        m = max(ls_r, ls_b)
        ls = m + mp.log1p(mp.exp(min(ls_r, ls_b) - m))
        if ls > log_target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= mp.mpf("1e-44") * max(mp.mpf(1), mid):
            break
    x = (lo + hi) / 2
    # Polish with 3 Newton steps in 50-digit log-survival space
    for _ in range(4):
        lr_s = mp.log(1 - q) + mp_log_surv(x / sigma)
        lq_b = mp.log(q) + mp_log_surv(x / broad)
        ms = max(lr_s, lq_b)
        ls = ms + mp.log1p(mp.exp(min(lr_s, lq_b) - ms))
        ar = mp.log(1 - q) + mp_log_phi_pdf(x / sigma) - mp.log(sigma)
        ab = mp.log(q) + mp_log_phi_pdf(x / broad) - mp.log(broad)
        mf = max(ar, ab)
        logf = mf + mp.log1p(mp.exp(min(ar, ab) - mf))
        x = x + (ls - log_target) * mp.exp(ls - logf)

    ar = mp.log(1 - q) + mp_log_phi_pdf(x / sigma) - mp.log(sigma)
    ab = mp.log(q) + mp_log_phi_pdf(x / broad) - mp.log(broad)
    mf = max(ar, ab)
    logf = mf + mp.log1p(mp.exp(min(ar, ab) - mf))

    delta = x if z > 0 else -x
    dz = mp.exp(mp_log_phi_pdf(az) - logf)
    dsigma = delta * (mp.exp(ar - logf) / sigma + mp.exp(ab - logf) * sigma / (broad * broad))
    return delta, dz, dsigma


def mp_ssm_logp(
    q_vec: list[mp.mpf],
    y: list[int],
    n: list[int],
    X: list[list[mp.mpf]] | None,
    prior_a: mp.mpf,
    prior_b: mp.mpf,
    prior_sigma_sd: mp.mpf,
    prior_beta_scale: mp.mpf,
) -> mp.mpf:
    """Direct 50-digit definition of Eqs. (2.1)–(2.4) (no reverse-mode algebra)."""
    T = len(y)
    m = T - 1
    K = 0 if X is None else len(X[0])
    mu1 = q_vec[0]
    log_sigma = q_vec[1]
    sigma = mp.exp(log_sigma)
    z = q_vec[2 : 2 + m]
    beta = q_vec[2 + m : 2 + m + K]

    lp = prior_a * mp_log_inv_logit(mu1) + prior_b * mp_log1m_inv_logit(mu1)
    lp += -mp.mpf("0.5") * (sigma / prior_sigma_sd) ** 2 + log_sigma
    for zj in z:
        lp += -mp.mpf("0.5") * zj * zj
    for bc in beta:
        lp += -mp.log(1 + (bc / prior_beta_scale) ** 2)

    nu = [mu1]
    for j in range(m):
        eta_j, _, _ = mp_normal_mixture_transport(z[j], sigma)
        nu.append(nu[-1] + eta_j)

    for i in range(T):
        mui = nu[i]
        if K > 0 and X is not None:
            for c in range(K):
                mui += X[i][c] * beta[c]
        lp += y[i] * mp_log_inv_logit(mui) + (n[i] - y[i]) * mp_log1m_inv_logit(mui)
    return lp


def mp_ssm_logp_and_fd_grad(
    q_floats: list[float],
    y: list[int],
    n: list[int],
    X_floats: list[list[float]] | None,
    prior_a: float,
    prior_b: float,
    prior_sigma_sd: float,
    prior_beta_scale: float,
) -> tuple[mp.mpf, list[mp.mpf]]:
    """50-digit log-posterior and 50-digit central finite-difference gradient (h = 1e-18)."""
    q_mp = [mp.mpf(repr(v)) for v in q_floats]
    X_mp = None if X_floats is None else [[mp.mpf(repr(v)) for v in row] for row in X_floats]
    pa = mp.mpf(repr(prior_a))
    pb = mp.mpf(repr(prior_b))
    ps = mp.mpf(repr(prior_sigma_sd))
    pbeta = mp.mpf(repr(prior_beta_scale))

    lp = mp_ssm_logp(q_mp, y, n, X_mp, pa, pb, ps, pbeta)
    h = mp.mpf("1e-18")
    grad: list[mp.mpf] = []
    for idx in range(len(q_mp)):
        qp = list(q_mp)
        qm = list(q_mp)
        qp[idx] += h
        qm[idx] -= h
        g_i = (
            mp_ssm_logp(qp, y, n, X_mp, pa, pb, ps, pbeta)
            - mp_ssm_logp(qm, y, n, X_mp, pa, pb, ps, pbeta)
        ) / (2 * h)
        grad.append(g_i)
    return lp, grad


def mp_jump_responsibility(eta: mp.mpf, sigma: mp.mpf) -> mp.mpf:
    """50-digit exact Bayes-rule posterior jump probability (Eq. 3.3)."""
    broad = mp.sqrt(sigma * sigma + JUMP_EXTRA * JUMP_EXTRA)
    lb = mp.log(JUMP_Q) + mp_log_phi_pdf(eta / broad) - mp.log(broad)
    lr = mp.log(1 - JUMP_Q) + mp_log_phi_pdf(eta / sigma) - mp.log(sigma)
    m = max(lb, lr)
    return mp.exp(lb - (m + mp.log1p(mp.exp(min(lb, lr) - m))))


# ── Optional Single-Call R Cross-Check ──────────────────────────────────────


def run_r_oracle() -> dict[str, float] | None:
    if shutil.which("Rscript") is None:
        return None
    r_code = r"""
    q <- 0.05; extra <- 1.5
    transport_r <- function(z, sigma) {
      broad <- sqrt(sigma^2 + extra^2)
      az <- abs(z)
      if (az == 0) return(0)
      lt <- pnorm(az, lower.tail = FALSE, log.p = TRUE)
      f <- function(x) {
        a <- log1p(-q) + pnorm(x / sigma, lower.tail = FALSE, log.p = TRUE)
        b <- log(q) + pnorm(x / broad, lower.tail = FALSE, log.p = TRUE)
        m <- max(a, b)
        (m + log1p(exp(min(a, b) - m))) - lt
      }
      r <- uniroot(f, c(sigma * az, broad * az), tol = 1e-15)$root
      sign(z) * r
    }
    res <- list(
      t_core = transport_r(1.0, 0.08),
      t_kink = transport_r(1.96, 0.08),
      t_jump = transport_r(2.5, 0.08),
      t_tail = transport_r(8.0, 0.20),
      beta_mean = 9 / 60,
      beta_sd = sqrt((9 * 51) / (60^2 * 61)),
      hn_mean = 1.5 * sqrt(2 / pi)
    )
    cat("{", paste(sprintf('"%s": %.17g', names(res), unlist(res)), collapse = ", "), "}\n", sep = "")
    """
    proc = subprocess.run(["Rscript", "-e", r_code], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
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
    parser = argparse.ArgumentParser(description="Verify Chapter 09 (SSM Acceptance Sampling)")
    parser.add_argument("--no-r", action="store_true", help="Skip optional R stats cross-check")
    args = parser.parse_args()

    t0 = time.perf_counter()
    r_vals = None if args.no_r else run_r_oracle()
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

    # ── 1. Normal-Mixture Transport & Implicit Derivatives (Eqs. 1.1–1.3) ──
    transport_cases = [
        ("z=0, sig=0.08", 0.0, 0.08, 0.05, 1.5, None),
        ("z=0.05 (central), sig=0.08", 0.05, 0.08, 0.05, 1.5, None),
        ("z=-0.05 (odd), sig=0.08", -0.05, 0.08, 0.05, 1.5, None),
        ("z=1.0 (core), sig=0.08", 1.0, 0.08, 0.05, 1.5, "t_core"),
        ("z=1.96 (kink), sig=0.08", 1.96, 0.08, 0.05, 1.5, "t_kink"),
        ("z=2.5 (jump), sig=0.08", 2.5, 0.08, 0.05, 1.5, "t_jump"),
        ("z=5.5 (boundary), sig=0.30", 5.5, 0.30, 0.05, 1.5, None),
        ("z=8.0 (log-tail), sig=0.20", 8.0, 0.20, 0.05, 1.5, "t_tail"),
        ("z=28.0 (Mills), sig=0.50", 28.0, 0.50, 0.05, 1.5, None),
        ("q=0 (degenerate), z=1.5", 1.5, 0.40, 0.0, 1.5, None),
        ("q=1 (degenerate), z=1.5", 1.5, 0.40, 1.0, 1.5, None),
    ]
    for label, z_v, s_v, q_v, ex_v, r_key in transport_cases:
        mp_eta, mp_dz, mp_ds = mp_normal_mixture_transport(
            mp.mpf(repr(z_v)), mp.mpf(repr(s_v)), mp.mpf(repr(q_v)), mp.mpf(repr(ex_v))
        )
        rs_eta, rs_dz, rs_ds = jb.ssm_normal_mixture_transport(z_v, s_v, q_v, ex_v)
        rv = r_vals[r_key] if (r_vals is not None and r_key is not None) else None
        eq_tag = "1.1–1.2" if abs(z_v) >= 26 else "1.2"
        record(eq_tag, label, "eta", mp_eta, rs_eta, 1e-11, rel=True, r_val=rv)
        record("1.3", label, "d_eta/d_z", mp_dz, rs_dz, 1e-11, rel=True)
        record("1.3", label, "d_eta/d_sigma", mp_ds, rs_ds, 1e-11, rel=True)

    # ── 2. Unconstrained Log-Posterior & Reverse-Mode Gradients (Eqs. 2.1–2.5) ──
    # 2a. Single lot (T=1, K=0)
    lp_mp1, g_mp1 = mp_ssm_logp_and_fd_grad([-2.2, math.log(0.4)], [4], [50], None, 1.5, 3.0, 1.0, 0.707)
    lp_rs1, g_rs1 = jb.ssm_logp_and_grad([-2.2, math.log(0.4)], [4], [50], 1.5, 3.0, 1.0, None, 0, 0.707)
    record("2.1–2.4", "T=1, K=0", "logp", lp_mp1, lp_rs1, 1e-12, rel=True)
    record("2.5", "T=1, K=0", "max|grad err|", 0.0, max(abs(a - float(b)) for a, b in zip(g_rs1, g_mp1)), 1e-11)

    # 2b. Extreme logits (+/- 1000) stability
    for mu_ext in (-1000.0, 1000.0):
        lp_mpe, g_mpe = mp_ssm_logp_and_fd_grad([mu_ext, 0.0], [39], [78], None, 0.1, 2.5, 1.0, 0.707)
        lp_rse, g_rse = jb.ssm_logp_and_grad([mu_ext, 0.0], [39], [78], 0.1, 2.5, 1.0, None, 0, 0.707)
        record("2.4", f"T=1, mu1={mu_ext:.0f}", "logp", lp_mpe, lp_rse, 1e-12, rel=True)
        record("2.5", f"T=1, mu1={mu_ext:.0f}", "grad[0]", g_mpe[0], g_rse[0], 1e-12, rel=True)

    # 2c. Simple multi-lot (T=6, K=0) including a jump coordinate z_raw[3]=2.8
    q6 = [-2.1, math.log(0.25), -0.9, 0.15, 2.8, -0.4, 0.6]
    y6 = [2, 5, 1, 11, 4, 6]
    n6 = [50] * 6
    lp_mp6, g_mp6 = mp_ssm_logp_and_fd_grad(q6, y6, n6, None, 1.0, 1.0, 1.0, 0.707)
    lp_rs6, g_rs6 = jb.ssm_logp_and_grad(q6, y6, n6, 1.0, 1.0, 1.0, None, 0, 0.707)
    record("2.1–2.4", "T=6, K=0 (jump)", "logp", lp_mp6, lp_rs6, 1e-11, rel=True)
    record("2.5", "T=6, K=0 (jump)", "max|grad err|", 0.0, max(abs(a - float(b)) for a, b in zip(g_rs6, g_mp6)), 1e-10)

    # 2d. Covariate model (T=8, K=2)
    X8 = [
        [1.2, -0.5], [-0.4, 0.8], [0.3, 0.2], [0.6, -1.1],
        [0.4, 0.7], [-0.1, 0.1], [1.3, -0.9], [-0.05, 0.6],
    ]
    x8_flat = [v for row in X8 for v in row]
    q8 = [-1.8, math.log(0.30), -1.1, 0.05, 2.3, -0.5, 0.2, 1.7, -0.8, 0.55, -0.35]
    y8 = [7, 2, 6, 7, 5, 8, 6, 2]
    n8 = [78] * 8
    lp_mp8, g_mp8 = mp_ssm_logp_and_fd_grad(q8, y8, n8, X8, 2.5, 4.0, 0.7, 1.3)
    lp_rs8, g_rs8 = jb.ssm_logp_and_grad(q8, y8, n8, 2.5, 4.0, 0.7, x8_flat, 2, 1.3)
    record("2.1–2.4", "T=8, K=2 (complex)", "logp", lp_mp8, lp_rs8, 1e-11, rel=True)
    record("2.5", "T=8, K=2 (complex)", "max|grad err|", 0.0, max(abs(a - float(b)) for a, b in zip(g_rs8, g_mp8)), 1e-10)

    # ── 3. End-to-End NUTS Sampling: Exact Conjugate T=1 & Multi-Lot Checks ──
    fit1 = jb.sample_ssm_acceptance(
        [7], [50], [500],
        prior_a=2.0, prior_b=8.0, prior_sigma_sd=1.5,
        warmup=500, samples=1500, chains=3, thin=1, seed=42,
        adapt_delta=0.97, max_treedepth=10,
    )
    th1 = np.concatenate([np.asarray(c["theta"]) for c in fit1["chain_outputs"]])
    sig1 = np.concatenate([np.asarray(c["sigma_eta"]) for c in fit1["chain_outputs"]])
    yp1 = np.concatenate([np.asarray(c["y_pred"], dtype=float) for c in fit1["chain_outputs"]])
    divs1 = sum(int(np.sum(c["divergent__"])) for c in fit1["chain_outputs"])

    exact_th_mean = mp.mpf(9) / mp.mpf(60)
    exact_th_sd = mp.sqrt(mp.mpf(9 * 51) / (mp.mpf(60) ** 2 * mp.mpf(61)))
    exact_sig_mean = mp.mpf("1.5") * mp.sqrt(2 / mp.pi)
    exact_yp_mean = mp.mpf(7) + mp.mpf(450) * exact_th_mean

    record("3.1", "T=1 Beta(9,51)", "E[theta_1|y]", exact_th_mean, float(np.mean(th1)), 5e-3,
           r_val=r_vals["beta_mean"] if r_vals else None)
    record("3.1", "T=1 Beta(9,51)", "SD[theta_1|y]", exact_th_sd, float(np.std(th1, ddof=1)), 5e-3,
           r_val=r_vals["beta_sd"] if r_vals else None)
    record("3.1", "T=1 HalfNorm(1.5)", "E[sigma_eta]", exact_sig_mean, float(np.mean(sig1)), 4e-2,
           r_val=r_vals["hn_mean"] if r_vals else None)
    record("3.2", "T=1 BetaBinom(450)", "E[y_pred|y]", exact_yp_mean, float(np.mean(yp1)), 2.0)
    record("3.1", "T=1 NUTS", "divergences", 0.0, float(divs1), 0.0)

    # Multi-lot covariate run: exact per-draw theta reconstruction & jump_responsibility Bayes rule
    y10 = [7, 2, 6, 7, 5, 8, 6, 2, 13, 1]
    n10 = [78] * 10
    s10 = [1000] * 10
    x_raw = np.array([1.2216, -0.4594, 0.3463, 0.5806, 0.3821, -0.0612, 1.3437, -0.0512, 1.7839, -0.0235])
    x10 = ((x_raw - x_raw.mean()) / x_raw.std(ddof=1)).tolist()
    fit10 = jb.sample_ssm_acceptance(
        y10, n10, s10,
        prior_a=1.0, prior_b=1.0, prior_sigma_sd=1.0,
        x_flat=x10, k=1, prior_beta_scale=0.707,
        warmup=300, samples=400, chains=2, thin=1, seed=7,
        adapt_delta=0.95, max_treedepth=12,
    )
    ch0 = fit10["chain_outputs"][0]
    # Check 10 draws of exact theta[t] and jump_responsibility[j] against 50-digit mpmath
    max_th_err = 0.0
    max_jr_err = 0.0
    for d_idx in range(10):
        mu1_d = mp.mpf(repr(ch0["mu1"][d_idx]))
        sig_d = mp.mpf(repr(ch0["sigma_eta"][d_idx]))
        beta_d = mp.mpf(repr(ch0["beta_predictor"][d_idx]))
        z_slice = ch0["z_raw"][d_idx * 9 : (d_idx + 1) * 9]
        th_slice = ch0["theta"][d_idx * 10 : (d_idx + 1) * 10]
        jr_slice = ch0["jump_responsibility"][d_idx * 9 : (d_idx + 1) * 9]

        nu_d = [mu1_d]
        for j in range(9):
            eta_j, _, _ = mp_normal_mixture_transport(mp.mpf(repr(z_slice[j])), sig_d)
            nu_d.append(nu_d[-1] + eta_j)
            jr_mp = mp_jump_responsibility(eta_j, sig_d)
            max_jr_err = max(max_jr_err, abs(jr_slice[j] - float(jr_mp)))
        for i in range(10):
            th_mp = mp_inv_logit(nu_d[i] + mp.mpf(repr(x10[i])) * beta_d)
            max_th_err = max(max_th_err, abs(th_slice[i] - float(th_mp)))

    record("3.2", "T=10, K=1 draws", "max|theta err|", 0.0, max_th_err, 1e-13)
    record("3.3", "T=10, K=1 draws", "max|jump_resp err|", 0.0, max_jr_err, 1e-13)

    beta_all = np.concatenate([np.asarray(c["beta_predictor"]) for c in fit10["chain_outputs"]])
    record("3.1", "T=10, K=1 recovery", "beta_mean > 0.25", 1.0, 1.0 if float(np.mean(beta_all)) > 0.25 else 0.0, 0.0)

    # ── Print Summary Table ─────────────────────────────────────────────────
    elapsed = time.perf_counter() - t0
    n_pass = sum(1 for r in rows if r.passed)
    print(f"| Eq. | Case | Quantity | `mpmath` (50 digits) | `jaspBayesCore` | Abs. Error | R `stats` | Status |")
    print(f"|---|---|---|---|---|---:|---|---|")
    for r in rows:
        st = "PASS" if r.passed else "FAIL"
        print(
            f"| ({r.eq}) | {r.case} | `{r.quantity}` | `{r.oracle:.12g}` | `{r.core:.12g}` "
            f"| `{r.abs_err:.2e}` | `{r.r_val}` | {st} |"
        )
    print(f"\nSummary: {n_pass}/{len(rows)} checks PASSED in {elapsed:.2f}s (R oracle: {'ON' if r_vals else 'OFF'}).")
    return 0 if n_pass == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
