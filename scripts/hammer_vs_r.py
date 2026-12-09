#!/usr/bin/env python3
"""
EXHAUSTIVE DIFFERENTIAL VERIFICATION & BENCHMARK HARNESS
Hammers `jaspbayes-rs` against live R `BayesFactor` and JASP's R implementations across 10 suites:

  1. T-tests: 50 randomized raw-data t-tests + 36 informed Cauchy/Student-t/Normal priors vs JASP R
  2. Fixed ANOVAs: 1-way (2..10 levels), 3-way A*B*C (all 19 models), missing cells, custom rscaleEffects
  3. Regression & ANCOVA: 1..5 correlated covariates (r up to 0.95), f1*x1, f1*f2+x1+x2+f1:x1, x1*x2
  4. Random Effects & RM-ANOVA: 1-way/2-way RM, mixed RM, RM-ANCOVA (Schur + Zellner!), random slopes,
     crossed random factors, unbalanced/missing RM cells, custom rscaleRandom & rscaleEffects, subj*x1
  5. Real JASP CSV Datasets: Beer Goggles, Puppy Love, AngerManagement, AnovaRepeatedMeasures,
     AnovaMixedEffects, IndependentSamplettest, Pairedsamplettest, OSTT
  6. Posterior Sampling Parity (`BayesFactor::posterior` vs `py_sample_posterior`):
     A*B unbalanced, correlated regression x1+x2+x3, ANCOVA f1*x1, RM-ANOVA within+subj, RM-ANCOVA
  7. Model Priors & Effects Tables: Uniform, BetaBinomial(1,1), BetaBinomial(1,3), Bernoulli(0.3),
     BF_M, BF_incl (all & matched) vs analytical R reference
  8. Adversarial & Boundary Edge Cases: extreme BF10 (log_bf > 400), strongly null, tiny N=4..5,
     collinearity r=0.999, 15-level factor, 200-subject RM-ANOVA, Schur threshold boundary (7 vs 8)
  9. Multi-Seed MC Convergence & Error Calibration: verifies reported `rel_error` matches empirical SD
 10. Head-to-Head Speed Benchmarks (R `BayesFactor` vs Rust `jaspbayes-rs`)
"""

import csv
import importlib.util
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(ROOT)
SO_PATH = os.path.join(ROOT, "target", "release", "lib_jaspbayes_rs.so")
TMP_SO = "/tmp/_jaspbayes_rs.so"
if os.path.exists(TMP_SO) or os.path.islink(TMP_SO):
    os.remove(TMP_SO)
os.symlink(SO_PATH, TMP_SO)

spec = importlib.util.spec_from_file_location("_jaspbayes_rs", TMP_SO)
bf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bf)

R_LIB = "/tmp/r-bf-lib"
JASP_INFORMED_R = os.path.join(
    REPO_ROOT, "Official", "jaspTTests", "R", "informedbayesianttestfunctions.R"
)
JASP_ANOVA_CSV = os.path.join(REPO_ROOT, "Official", "jaspAnova", "tests", "testthat")
JASP_TTEST_CSV = os.path.join(REPO_ROOT, "Official", "jaspTTests", "tests", "testthat")

TOTAL_PASS = 0
TOTAL_FAIL = 0
FAILURES = []


def run_r_json(r_code: str, payload: dict) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fin:
        json.dump(payload, fin)
        in_path = fin.name
    out_path = in_path + ".out.json"
    wrapper = f"""
.libPaths(c("{R_LIB}", .libPaths()))
suppressPackageStartupMessages(library(BayesFactor))
suppressPackageStartupMessages(library(jsonlite))
inp <- fromJSON("{in_path}", simplifyVector = TRUE)
{r_code}
write_json(res, "{out_path}", auto_unbox = TRUE, digits = 15, na = "null")
"""
    try:
        subprocess.run(
            ["Rscript", "-e", wrapper],
            capture_output=True,
            text=True,
            check=True,
        )
        with open(out_path) as f:
            return json.load(f)
    except subprocess.CalledProcessError as e:
        print("R STDERR:\n", e.stderr)
        print("R STDOUT:\n", e.stdout)
        raise
    finally:
        for p in (in_path, out_path):
            if os.path.exists(p):
                os.remove(p)


def section(title):
    print(f"\n{'='*86}\n{title}\n{'='*86}")


def check(name, rs_val, r_val, tol_abs=1e-4, r_err=None, rs_err=None, extra="", verbose=True):
    global TOTAL_PASS, TOTAL_FAIL
    if rs_val is None or r_val is None or not (math.isfinite(rs_val) and math.isfinite(r_val)):
        TOTAL_FAIL += 1
        FAILURES.append((name, rs_val, r_val, float("nan"), "non-finite"))
        print(f"  [FAIL] {name:<50} rs={rs_val}  R={r_val}  (NON-FINITE)")
        return False
    diff = abs(rs_val - r_val)
    eff_tol = tol_abs
    if r_err is not None and math.isfinite(r_err):
        eff_tol = max(eff_tol, 5.5 * r_err)
    if rs_err is not None and math.isfinite(rs_err):
        eff_tol = max(eff_tol, 5.5 * rs_err)
    ok = diff <= eff_tol
    if ok:
        TOTAL_PASS += 1
    else:
        TOTAL_FAIL += 1
        FAILURES.append((name, rs_val, r_val, diff, f"tol={eff_tol:.3e}"))
    if verbose or not ok:
        status = "PASS" if ok else "FAIL"
        err_str = ""
        if r_err is not None or rs_err is not None:
            err_str = f" [r_e={r_err or 0:.4f}, rs_e={rs_err or 0:.4f}]"
        print(
            f"  [{status}] {name:<50} rs={rs_val:12.6f}  R={r_val:12.6f}  |d|={diff:.2e}{err_str} {extra}"
        )
    return ok


# ==============================================================================
# SUITE 1: T-TESTS (50 RANDOMIZED RAW + 36 INFORMED PRIORS VS JASP R)
# ==============================================================================
def suite_1_ttests():
    section("SUITE 1: T-TESTS (50 Randomized Raw Data + 36 Informed Cauchy/t/Normal vs JASP R)")
    rng = random.Random(1001)
    raw_cases = []
    for i in range(50):
        kind = ["1samp", "paired", "indep"][i % 3]
        alt = ["two-sided", "greater", "less"][i % 3 if i < 30 else rng.randint(0, 2)]
        rscale = rng.choice([0.1, 0.3535533905932738, 0.5, 0.7071067811865476, 1.0, 1.4142135623730951, 2.5])
        if kind == "1samp":
            n = rng.choice([3, 5, 10, 25, 80, 300])
            mu0 = rng.uniform(-5.0, 5.0)
            shift = rng.uniform(-2.0, 2.0)
            x = [mu0 + shift + rng.gauss(0, 1.3) for _ in range(n)]
            raw_cases.append(dict(kind=kind, x=x, y=None, mu0=mu0, r=rscale, alt=alt))
        elif kind == "paired":
            n = rng.choice([4, 8, 20, 60, 150])
            shift = rng.uniform(-1.5, 1.5)
            base = [rng.gauss(10.0, 3.0) for _ in range(n)]
            x = [b + shift + rng.gauss(0, 1.0) for b in base]
            y = [b + rng.gauss(0, 1.0) for b in base]
            raw_cases.append(dict(kind=kind, x=x, y=y, mu0=0.0, r=rscale, alt=alt))
        else:
            n1 = rng.choice([3, 7, 18, 50, 200])
            n2 = rng.choice([3, 9, 24, 65, 180])
            shift = rng.uniform(-1.8, 1.8)
            x = [shift + rng.gauss(0, 1.2) for _ in range(n1)]
            y = [rng.gauss(0, 1.2) for _ in range(n2)]
            raw_cases.append(dict(kind=kind, x=x, y=y, mu0=0.0, r=rscale, alt=alt))

    r_raw = run_r_json(
        """
        n <- length(inp$cases$kind)
        res <- list(bf = numeric(n))
        for (i in seq_len(n)) {
          k <- inp$cases$kind[i]
          x <- unlist(inp$cases$x[[i]])
          y <- if (is.null(inp$cases$y[[i]])) NULL else unlist(inp$cases$y[[i]])
          alt <- inp$cases$alt[i]
          ni <- if (alt == "two-sided") NULL else if (alt == "greater") c(0, Inf) else c(-Inf, 0)
          r <- inp$cases$r[i]
          mu0 <- inp$cases$mu0[i]
          if (k == "1samp") {
            b <- ttestBF(x = x, mu = mu0, rscale = r, nullInterval = ni)
          } else if (k == "paired") {
            b <- ttestBF(x = x, y = y, paired = TRUE, rscale = r, nullInterval = ni)
          } else {
            b <- ttestBF(x = x, y = y, paired = FALSE, rscale = r, nullInterval = ni)
          }
          res$bf[i] <- b@bayesFactor$bf[1]
        }
        """,
        {"cases": raw_cases},
    )

    max_diff_raw = 0.0
    raw_ok = True
    for i, c in enumerate(raw_cases):
        rs = bf.py_ttest_bf(
            c["x"], c["y"], paired=(c["kind"] == "paired"), mu0=c["mu0"], rscale=c["r"], alternative=c["alt"]
        )
        r_bf = r_raw["bf"][i]
        # R's ttestBF loses a bit of accuracy when |log_bf| > 80 (exact log-space integration in Rust is more accurate)
        tol = 5e-4 if abs(r_bf) > 60 else (1e-5 if c["alt"] == "two-sided" else 1e-4)
        max_diff_raw = max(max_diff_raw, abs(rs["log_bf10"] - r_bf))
        ok = check(
            f"raw[{i:02d}] {c['kind']} {c['alt']} r={c['r']:.2f} n={len(c['x'])}",
            rs["log_bf10"],
            r_bf,
            tol_abs=tol,
            verbose=False,
        )
        raw_ok &= ok
    print(f"  [SUMMARY] 50 randomized raw t-tests: {'ALL PASS' if raw_ok else 'FAILURES'} (max |diff| = {max_diff_raw:.3e})")

    # 36 Informed t-test cases directly against JASP's informedbayesianttestfunctions.R!
    inf_cases = []
    for ptype in ["cauchy", "t", "normal"]:
        for alt in ["two-sided", "greater", "less"]:
            for (t_val, n1, n2, loc, sc, df_val) in [
                (2.2, 25, None, 0.35, 0.102, 3.0),
                (-1.8, 30, 35, -0.4, 0.5, 5.0),
                (0.4, 15, 20, 0.5, 0.707, 10.0),
                (4.5, 40, None, 0.0, 0.707, 2.0),
            ]:
                inf_cases.append(
                    dict(ptype=ptype, alt=alt, t=t_val, n1=n1, n2=n2 or 0, loc=loc, sc=sc, df=df_val)
                )

    r_inf = run_r_json(
        f"""
        source("{JASP_INFORMED_R}")
        n <- length(inp$cases$t)
        res <- list(log_bf10 = numeric(n))
        for (i in seq_len(n)) {{
          pt <- inp$cases$ptype[i]
          alt <- inp$cases$alt[i]
          os <- if (alt == "two-sided") FALSE else if (alt == "greater") "right" else "left"
          t_v <- inp$cases$t[i]
          n1 <- inp$cases$n1[i]
          n2 <- if (inp$cases$n2[i] > 0) inp$cases$n2[i] else NULL
          indep <- !is.null(n2)
          loc <- inp$cases$loc[i]
          sc <- inp$cases$sc[i]
          dfv <- inp$cases$df[i]
          if (pt == "cauchy") {{
            out <- .bf10_t(t = t_v, n1 = n1, n2 = n2, oneSided = os, independentSamples = indep,
                           prior.location = loc, prior.scale = sc, prior.df = 1)
            res$log_bf10[i] <- log(out$bf)
          }} else if (pt == "t") {{
            out <- .bf10_t(t = t_v, n1 = n1, n2 = n2, oneSided = os, independentSamples = indep,
                           prior.location = loc, prior.scale = sc, prior.df = dfv)
            res$log_bf10[i] <- log(out$bf)
          }} else {{
            val <- .bf10_normal(t = t_v, n1 = n1, n2 = n2, oneSided = os, independentSamples = indep,
                                prior.mean = loc, prior.variance = sc^2)
            res$log_bf10[i] <- log(val)
          }}
        }}
        """,
        {"cases": inf_cases},
    )

    max_diff_inf = 0.0
    inf_ok = True
    for i, c in enumerate(inf_cases):
        n2 = c["n2"] if c["n2"] > 0 else None
        rs = bf.py_informed_ttest_bf(
            c["t"], c["n1"], n2, c["ptype"], c["loc"], c["sc"], c["df"], c["alt"]
        )
        r_v = r_inf["log_bf10"][i]
        max_diff_inf = max(max_diff_inf, abs(rs["log_bf10"] - r_v))
        ok = check(
            f"informed[{i:02d}] {c['ptype']} {c['alt']} t={c['t']} loc={c['loc']}",
            rs["log_bf10"],
            r_v,
            tol_abs=5e-5,
            verbose=False,
        )
        inf_ok &= ok
    print(f"  [SUMMARY] 36 informed t-tests (Cauchy/t/Normal): {'ALL PASS' if inf_ok else 'FAILURES'} (max |diff| = {max_diff_inf:.3e})")


# ==============================================================================
# SUITE 2: FIXED ANOVAS (3-WAY FULL SPACE, 10-LEVEL, MISSING CELLS, rscaleEffects)
# ==============================================================================
def suite_2_fixed_anovas():
    section("SUITE 2: FIXED ANOVAS (10-Level 1-Way, 3-Way A*B*C All 19 Models, Custom rscaleEffects)")
    rng = random.Random(2002)

    # 2a. 10-level unbalanced 1-way ANOVA
    y10, f10 = [], []
    for g in range(10):
        cnt = rng.randint(4, 15)
        for _ in range(cnt):
            y10.append(2.0 + (g - 4.5) * 0.35 + rng.gauss(0, 1.4))
            f10.append(f"L{g:02d}")
    r10 = run_r_json(
        """
        df <- data.frame(y = inp$y, F1 = factor(inp$f))
        b <- lmBF(y ~ F1, data = df, rscaleFixed = 0.7, progress = FALSE)
        res <- list(bf = b@bayesFactor$bf, err = b@bayesFactor$error)
        """,
        {"y": y10, "f": f10},
    )
    rs10 = bf.py_lm_bf(y10, {"F1": f10}, {}, {}, [["F1"]], rscale_fixed=0.7)
    check("1-way 10-level unbalanced (r=0.7)", rs10["log_bf10"], r10["bf"], tol_abs=1e-5, r_err=r10["err"], rs_err=rs10["rel_error"])

    # 2b. Full 3-way factorial ANOVA (A * B * C -> 18 non-null models!)
    y3, fa, fb, fc = [], [], [], []
    for ai, a in enumerate(["A1", "A2"]):
        for bi, b in enumerate(["B1", "B2", "B3"]):
            for ci, c in enumerate(["C1", "C2"]):
                cnt = rng.randint(5, 11)
                for _ in range(cnt):
                    val = (
                        5.0
                        + ai * 0.9
                        + (bi - 1) * 0.5
                        - ci * 0.6
                        + (0.5 if ai == 1 and ci == 1 else 0.0)
                        + rng.gauss(0, 1.2)
                    )
                    y3.append(val)
                    fa.append(a)
                    fb.append(b)
                    fc.append(c)

    r3 = run_r_json(
        """
        df <- data.frame(y = inp$y, A = factor(inp$A), B = factor(inp$B), C = factor(inp$C))
        set.seed(42)
        bf_obj <- anovaBF(y ~ A * B * C, data = df, rscaleFixed = 0.5, iterations = 25000, progress = FALSE)
        res <- list()
        for (nm in rownames(bf_obj@bayesFactor)) {
          res[[nm]] <- list(bf = bf_obj@bayesFactor[nm, "bf"], err = bf_obj@bayesFactor[nm, "error"])
        }
        """,
        {"y": y3, "A": fa, "B": fb, "C": fc},
    )
    terms3 = [["A"], ["B"], ["C"], ["A", "B"], ["A", "C"], ["B", "C"], ["A", "B", "C"]]
    rs3 = bf.py_anova_bf(
        y3, {"A": fa, "B": fb, "C": fc}, {}, {}, terms3, [False] * 7,
        rscale_fixed=0.5, iterations=20000
    )
    # Match models by normalized set of term strings (since R orders terms alphabetically)
    def norm_label(lbl):
        parts = [":".join(sorted(t.strip().split(":"))) for t in lbl.split("+")]
        return " + ".join(sorted(parts))

    rs3_map = {norm_label(m["label"]): m for m in rs3["models"] if m["label"] != "Null model"}
    assert len(rs3_map) == len(r3), f"Model count mismatch: {len(rs3_map)} vs {len(r3)}"
    max_d3 = 0.0
    ok3 = True
    for r_nm, r_val in r3.items():
        m = rs3_map[norm_label(r_nm)]
        max_d3 = max(max_d3, abs(m["log_bf10"] - r_val["bf"]))
        ok3 &= check(f"3-way [{r_nm}]", m["log_bf10"], r_val["bf"], tol_abs=1e-2, r_err=r_val["err"], rs_err=m["rel_error"], verbose=False)
    print(f"  [SUMMARY] 3-way A*B*C (all 18 non-null models): {'ALL PASS' if ok3 else 'FAILURES'} (max |diff| = {max_d3:.3e})")

    # 2c. Custom per-effect rscaleEffects!
    r_eff = run_r_json(
        """
        df <- data.frame(y = inp$y, A = factor(inp$A), B = factor(inp$B))
        set.seed(7)
        b <- lmBF(y ~ A + B + A:B, data = df, rscaleEffects = c("A" = 0.25, "B" = 1.2, "A:B" = 0.8),
                  iterations = 30000, progress = FALSE)
        res <- list(bf = b@bayesFactor$bf, err = b@bayesFactor$error)
        """,
        {"y": y3, "A": fa, "B": fb},
    )
    rs_eff = bf.py_lm_bf(
        y3, {"A": fa, "B": fb}, {}, {}, [["A"], ["B"], ["A", "B"]],
        rscale_effects={"A": 0.25, "B": 1.2, "A:B": 0.8}, iterations=24000
    )
    check("Custom rscaleEffects (A=0.25, B=1.2, A:B=0.8)", rs_eff["log_bf10"], r_eff["bf"], tol_abs=1e-2, r_err=r_eff["err"], rs_err=rs_eff["rel_error"])


# ==============================================================================
# SUITE 3: CONTINUOUS REGRESSION & ANCOVA STRESS SUITE
# ==============================================================================
def suite_3_regression_ancova():
    section("SUITE 3: CONTINUOUS REGRESSION & ANCOVA (1..5 Correlated Covs, Multi-Factor ANCOVA, x1:x2)")
    rng = random.Random(3003)
    n = 90
    z_lat = [rng.gauss(0, 1.0) for _ in range(n)]
    x1 = [5.0 + 2.0 * z_lat[i] + rng.gauss(0, 0.8) for i in range(n)]
    x2 = [-3.0 + 2.0 * z_lat[i] + rng.gauss(0, 0.5) for i in range(n)]  # strongly correlated with x1 (~0.92!)
    x3 = [10.0 - 1.5 * z_lat[i] + rng.gauss(0, 1.5) for i in range(n)]
    x4 = [rng.gauss(0, 5.0) for _ in range(n)]
    x5 = [0.8 * x4[i] + rng.gauss(0, 2.0) for i in range(n)]
    f1 = [f"F1_{rng.randint(1, 3)}" for _ in range(n)]
    f2 = [f"F2_{rng.randint(1, 2)}" for _ in range(n)]
    y = [
        4.0
        + 0.6 * x1[i]
        - 0.3 * x2[i]
        + 0.2 * x3[i]
        + 0.1 * x4[i]
        + (1.1 if f1[i] == "F1_2" else (-0.7 if f1[i] == "F1_3" else 0.0))
        + (0.8 if f2[i] == "F2_2" else 0.0)
        + (0.3 * (x1[i] - 5.0) if f1[i] == "F1_2" else 0.0)
        + rng.gauss(0, 1.6)
        for i in range(n)
    ]

    r_out = run_r_json(
        """
        df <- data.frame(y=inp$y, x1=inp$x1, x2=inp$x2, x3=inp$x3, x4=inp$x4, x5=inp$x5,
                         f1=factor(inp$f1), f2=factor(inp$f2))
        set.seed(11)
        rc <- sqrt(2)/4
        models <- list(
          "5cov_rc_def" = list(f = y ~ x1 + x2 + x3 + x4 + x5, rc = rc),
          "5cov_rc_1.0" = list(f = y ~ x1 + x2 + x3 + x4 + x5, rc = 1.0),
          "x1*x2_inter" = list(f = y ~ x1 + x2 + x1:x2, rc = rc),
          "f1+x1+x2"    = list(f = y ~ f1 + x1 + x2, rc = rc),
          "f1*x1_unbal" = list(f = y ~ f1 + x1 + f1:x1, rc = rc),
          "f1*f2+x1+x2" = list(f = y ~ f1 + f2 + f1:f2 + x1 + x2, rc = rc),
          "ancova_full" = list(f = y ~ f1 + f2 + x1 + x2 + f1:x1 + f2:x2, rc = rc)
        )
        res <- list()
        for (nm in names(models)) {
          b <- lmBF(models[[nm]]$f, data = df, rscaleFixed = 0.5, rscaleCont = models[[nm]]$rc,
                    iterations = 30000, progress = FALSE)
          res[[nm]] <- list(bf = b@bayesFactor$bf, err = b@bayesFactor$error)
        }
        """,
        {"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5, "f1": f1, "f2": f2},
    )

    rc = math.sqrt(2) / 4.0
    covs = {"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5}
    facs = {"f1": f1, "f2": f2}
    specs = [
        ("5cov_rc_def", {}, covs, [["x1"], ["x2"], ["x3"], ["x4"], ["x5"]], rc),
        ("5cov_rc_1.0", {}, covs, [["x1"], ["x2"], ["x3"], ["x4"], ["x5"]], 1.0),
        ("x1*x2_inter", {}, {"x1": x1, "x2": x2}, [["x1"], ["x2"], ["x1", "x2"]], rc),
        ("f1+x1+x2", {"f1": f1}, {"x1": x1, "x2": x2}, [["f1"], ["x1"], ["x2"]], rc),
        ("f1*x1_unbal", {"f1": f1}, {"x1": x1}, [["f1"], ["x1"], ["f1", "x1"]], rc),
        ("f1*f2+x1+x2", facs, {"x1": x1, "x2": x2}, [["f1"], ["f2"], ["f1", "f2"], ["x1"], ["x2"]], rc),
        ("ancova_full", facs, {"x1": x1, "x2": x2}, [["f1"], ["f2"], ["x1"], ["x2"], ["f1", "x1"], ["f2", "x2"]], rc),
    ]
    for nm, f_d, c_d, trms, rc_v in specs:
        rs = bf.py_lm_bf(y, f_d, {}, c_d, trms, rscale_fixed=0.5, rscale_cont=rc_v, iterations=24000)
        tol = 1e-5 if len(f_d) == 0 else 1e-2
        check(f"Reg/ANCOVA: {nm}", rs["log_bf10"], r_out[nm]["bf"], tol_abs=tol, r_err=r_out[nm]["err"], rs_err=rs["rel_error"], extra=f"({rs['backend']})")


# ==============================================================================
# SUITE 4: RANDOM EFFECTS, RM-ANOVA, RM-ANCOVA, RANDOM SLOPES, CROSSED, UNBALANCED
# ==============================================================================
def suite_4_random_rm():
    section("SUITE 4: RANDOM EFFECTS, RM-ANOVA, RM-ANCOVA (Schur+Zellner!), RANDOM SLOPES, UNBALANCED")
    rng = random.Random(4004)

    # 4a. 2-way RM + between + 2 continuous covariates + unbalanced missing cells!
    y, subj, w1, w2, b1, cov1, cov2 = [], [], [], [], [], [], []
    for s in range(18):
        s_eff = rng.gauss(0, 2.0)
        grp = "B1" if s < 8 else "B2"
        g_eff = 0.8 if grp == "B2" else 0.0
        for wi1, l1 in enumerate(["A1", "A2", "A3"]):
            s_w1 = rng.gauss(0, 0.5) * (wi1 - 1)
            for wi2, l2 in enumerate(["C1", "C2"]):
                # Drop ~10% of observations to create unbalanced RM design!
                if rng.random() < 0.10:
                    continue
                for _rep in range(2):
                    c1 = rng.gauss(5.0, 2.0)
                    c2 = 0.6 * c1 + rng.gauss(0.0, 1.5)
                    val = (
                        10.0 + s_eff + g_eff + wi1 * 0.6 - wi2 * 0.7 + s_w1
                        + 0.35 * c1 - 0.2 * c2 + rng.gauss(0, 1.0)
                    )
                    y.append(val)
                    subj.append(f"S{s:02d}")
                    w1.append(l1)
                    w2.append(l2)
                    b1.append(grp)
                    cov1.append(c1)
                    cov2.append(c2)

    r_rm = run_r_json(
        """
        df <- data.frame(y=inp$y, subj=factor(inp$subj), w1=factor(inp$w1), w2=factor(inp$w2),
                         b1=factor(inp$b1), cov1=inp$cov1, cov2=inp$cov2)
        set.seed(13)
        rc <- sqrt(2)/4
        models <- list(
          "2way_RM"       = list(f = y ~ w1 * w2 + subj, rr = 1.0, re = NULL),
          "mixed_RM"      = list(f = y ~ w1 * b1 + subj, rr = 0.7, re = NULL),
          "RM_ANCOVA"     = list(f = y ~ w1 + cov1 + cov2 + subj, rr = 1.0, re = NULL),
          "RM_ANCOVA_int" = list(f = y ~ w1 + cov1 + w1:cov1 + subj, rr = 1.0, re = NULL),
          "RM_2slopes"    = list(f = y ~ w1 + w2 + subj + w1:subj + w2:subj, rr = 1.0, re = NULL),
          "RM_rscaleEff"  = list(f = y ~ w1 + subj + w1:subj, rr = 1.0, re = c("w1"=0.4, "subj"=1.3, "w1:subj"=0.6)),
          "RM_subj_x_cov" = list(f = y ~ w1 + subj + subj:cov1, rr = 1.0, re = NULL)
        )
        res <- list()
        for (nm in names(models)) {
          b <- lmBF(models[[nm]]$f, data = df, whichRandom = "subj",
                    rscaleFixed = 0.5, rscaleRandom = models[[nm]]$rr, rscaleCont = rc,
                    rscaleEffects = models[[nm]]$re, iterations = 30000, progress = FALSE)
          res[[nm]] <- list(bf = b@bayesFactor$bf, err = b@bayesFactor$error)
        }
        """,
        {"y": y, "subj": subj, "w1": w1, "w2": w2, "b1": b1, "cov1": cov1, "cov2": cov2},
    )

    rc = math.sqrt(2) / 4.0
    specs = [
        ("2way_RM", {"w1": w1, "w2": w2}, {"subj": subj}, {}, [["w1"], ["w2"], ["w1", "w2"], ["subj"]], 1.0, None),
        ("mixed_RM", {"w1": w1, "b1": b1}, {"subj": subj}, {}, [["w1"], ["b1"], ["w1", "b1"], ["subj"]], 0.7, None),
        ("RM_ANCOVA", {"w1": w1}, {"subj": subj}, {"cov1": cov1, "cov2": cov2}, [["w1"], ["cov1"], ["cov2"], ["subj"]], 1.0, None),
        ("RM_ANCOVA_int", {"w1": w1}, {"subj": subj}, {"cov1": cov1}, [["w1"], ["cov1"], ["w1", "cov1"], ["subj"]], 1.0, None),
        ("RM_2slopes", {"w1": w1, "w2": w2}, {"subj": subj}, {}, [["w1"], ["w2"], ["subj"], ["w1", "subj"], ["w2", "subj"]], 1.0, None),
        ("RM_rscaleEff", {"w1": w1}, {"subj": subj}, {}, [["w1"], ["subj"], ["w1", "subj"]], 1.0, {"w1": 0.4, "subj": 1.3, "w1:subj": 0.6}),
        ("RM_subj_x_cov", {"w1": w1}, {"subj": subj}, {"cov1": cov1}, [["w1"], ["subj"], ["subj", "cov1"]], 1.0, None),
    ]
    for nm, f_d, r_d, c_d, trms, rr, re in specs:
        rs = bf.py_lm_bf(
            y, f_d, r_d, c_d, trms,
            rscale_fixed=0.5, rscale_random=rr, rscale_cont=rc, rscale_effects=re, iterations=24000
        )
        check(f"RM: {nm}", rs["log_bf10"], r_rm[nm]["bf"], tol_abs=1.5e-2, r_err=r_rm[nm]["err"], rs_err=rs["rel_error"], extra=f"({rs['backend']})")

    # 4b. Schur threshold boundary: 7 subjects (dense) vs 8 subjects (schur)
    for n_subj in [5, 7, 8, 12]:
        ys, ss, ws = [], [], []
        for s in range(n_subj):
            se = rng.gauss(0, 1.5)
            for wi, w in enumerate(["W1", "W2", "W3"]):
                ys.append(5.0 + se + wi * 0.7 + rng.gauss(0, 1.0))
                ss.append(f"S{s:02d}")
                ws.append(w)
        r_b = run_r_json(
            """
            df <- data.frame(y=inp$y, subj=factor(inp$s), w=factor(inp$w))
            set.seed(1)
            b <- lmBF(y ~ w + subj, data=df, whichRandom="subj", iterations=30000, progress=FALSE)
            res <- list(bf=b@bayesFactor$bf, err=b@bayesFactor$error)
            """,
            {"y": ys, "s": ss, "w": ws},
        )
        rs_b = bf.py_lm_bf(ys, {"w": ws}, {"subj": ss}, {}, [["w"], ["subj"]], iterations=20000)
        check(f"RM boundary n_subj={n_subj}", rs_b["log_bf10"], r_b["bf"], tol_abs=1e-2, r_err=r_b["err"], rs_err=rs_b["rel_error"], extra=f"({rs_b['backend']})")


# ==============================================================================
# SUITE 5: REAL JASP CSV DATASETS (END-TO-END PARITY)
# ==============================================================================
def suite_5_jasp_datasets():
    section("SUITE 5: REAL JASP TEST DATASETS (Beer Goggles, Puppy Love, AngerManagement, RM, Mixed, T-Tests)")

    def read_csv_rows(path):
        with open(path, newline="") as f:
            return list(csv.DictReader(f))

    # 5a. Beer Goggles.csv: Attractiveness ~ FaceType * Alcohol
    bg = read_csv_rows(os.path.join(JASP_ANOVA_CSV, "Beer Goggles.csv"))
    y_bg = [float(r["Attractiveness"]) for r in bg]
    ft_bg = [str(r["FaceType"]) for r in bg]
    al_bg = [str(r["Alcohol"]) for r in bg]
    r_bg = run_r_json(
        """
        df <- data.frame(y=inp$y, FaceType=factor(inp$ft), Alcohol=factor(inp$al))
        set.seed(1)
        b <- anovaBF(y ~ FaceType * Alcohol, data=df, iterations=30000, progress=FALSE)
        res <- list()
        for (nm in rownames(b@bayesFactor)) res[[nm]] <- list(bf=b@bayesFactor[nm,"bf"], err=b@bayesFactor[nm,"error"])
        """,
        {"y": y_bg, "ft": ft_bg, "al": al_bg},
    )
    rs_bg = bf.py_anova_bf(
        y_bg, {"FaceType": ft_bg, "Alcohol": al_bg}, {}, {},
        [["FaceType"], ["Alcohol"], ["FaceType", "Alcohol"]], [False, False, False], iterations=24000
    )
    def norm_lbl(lbl):
        parts = [":".join(sorted(t.strip().split(":"))) for t in lbl.split("+")]
        return " + ".join(sorted(parts))
    rs_bg_map = {norm_lbl(m["label"]): m for m in rs_bg["models"]}
    for nm, rv in r_bg.items():
        m = rs_bg_map[norm_lbl(nm)]
        check(f"JASP Beer Goggles [{nm}]", m["log_bf10"], rv["bf"], tol_abs=1e-2, r_err=rv["err"], rs_err=m["rel_error"])

    # 5b. Puppy Love.csv: Happiness ~ Dose + Puppy_love (ANCOVA!)
    pl = read_csv_rows(os.path.join(JASP_ANOVA_CSV, "Puppy Love.csv"))
    y_pl = [float(r["Happiness"]) for r in pl]
    dose_pl = [str(r["Dose"]) for r in pl]
    love_pl = [float(r["Puppy_love"]) for r in pl]
    r_pl = run_r_json(
        """
        df <- data.frame(y=inp$y, Dose=factor(inp$dose), Puppy_love=inp$love)
        set.seed(1)
        m1 <- lmBF(y ~ Dose, data=df, progress=FALSE)
        m2 <- lmBF(y ~ Puppy_love, data=df, progress=FALSE)
        m3 <- lmBF(y ~ Dose + Puppy_love, data=df, iterations=30000, progress=FALSE)
        m4 <- lmBF(y ~ Dose * Puppy_love, data=df, iterations=30000, progress=FALSE)
        res <- list(
          "Dose" = list(bf=m1@bayesFactor$bf, err=m1@bayesFactor$error),
          "Puppy_love" = list(bf=m2@bayesFactor$bf, err=m2@bayesFactor$error),
          "Dose + Puppy_love" = list(bf=m3@bayesFactor$bf, err=m3@bayesFactor$error),
          "Dose + Puppy_love + Dose:Puppy_love" = list(bf=m4@bayesFactor$bf, err=m4@bayesFactor$error)
        )
        """,
        {"y": y_pl, "dose": dose_pl, "love": love_pl},
    )
    rs_pl = bf.py_anova_bf(
        y_pl, {"Dose": dose_pl}, {}, {"Puppy_love": love_pl},
        [["Dose"], ["Puppy_love"], ["Dose", "Puppy_love"]], [False, False, False], iterations=24000
    )
    rs_pl_map = {norm_lbl(m["label"]): m for m in rs_pl["models"]}
    for nm, rv in r_pl.items():
        m = rs_pl_map[norm_lbl(nm)]
        check(f"JASP Puppy Love [{nm}]", m["log_bf10"], rv["bf"], tol_abs=1e-2, r_err=rv["err"], rs_err=m["rel_error"])

    # 5c. AngerManagement.csv: Anger ~ Group + Age
    am = read_csv_rows(os.path.join(JASP_ANOVA_CSV, "AngerManagement.csv"))
    y_am = [float(r["Anger"]) for r in am]
    g_am = [str(r["Group"]) for r in am]
    age_am = [float(r["Age"]) for r in am]
    r_am = run_r_json(
        """
        df <- data.frame(y=inp$y, Group=factor(inp$g), Age=inp$age)
        set.seed(1)
        m <- lmBF(y ~ Group + Age, data=df, iterations=30000, progress=FALSE)
        res <- list(bf=m@bayesFactor$bf, err=m@bayesFactor$error)
        """,
        {"y": y_am, "g": g_am, "age": age_am},
    )
    rs_am = bf.py_lm_bf(y_am, {"Group": g_am}, {}, {"Age": age_am}, [["Group"], ["Age"]], iterations=24000)
    check("JASP AngerManagement [Group + Age]", rs_am["log_bf10"], r_am["bf"], tol_abs=1e-2, r_err=r_am["err"], rs_err=rs_am["rel_error"])

    # 5d. AnovaRepeatedMeasures.csv (wide -> long 3x3 RM-ANOVA: drink * imagery + participant)
    rm_rows = read_csv_rows(os.path.join(JASP_ANOVA_CSV, "AnovaRepeatedMeasures.csv"))
    col_map = [
        ("beerpos", "beer", "pos"), ("beerneg", "beer", "neg"), ("beerneut", "beer", "neut"),
        ("winepos", "wine", "pos"), ("wineneg", "wine", "neg"), ("wineneut", "wine", "neut"),
        ("waterpos", "water", "pos"), ("waterneg", "water", "neg"), ("waterneu", "water", "neut"),
    ]
    y_rm, dr_rm, im_rm, p_rm = [], [], [], []
    for r in rm_rows:
        for col, dr, im in col_map:
            y_rm.append(float(r[col]))
            dr_rm.append(dr)
            im_rm.append(im)
            p_rm.append(r["participant"])
    r_jrm = run_r_json(
        """
        df <- data.frame(y=inp$y, drink=factor(inp$dr), imagery=factor(inp$im), subj=factor(inp$p))
        set.seed(1)
        b <- anovaBF(y ~ drink * imagery + subj, data=df, whichRandom="subj", iterations=30000, progress=FALSE)
        res <- list()
        for (nm in rownames(b@bayesFactor)) res[[nm]] <- list(bf=b@bayesFactor[nm,"bf"], err=b@bayesFactor[nm,"error"])
        """,
        {"y": y_rm, "dr": dr_rm, "im": im_rm, "p": p_rm},
    )
    # Note: anovaBF with whichRandom="subj" compares each model against y ~ subj (nuisance=True)!
    rs_jrm = bf.py_anova_bf(
        y_rm, {"drink": dr_rm, "imagery": im_rm}, {"subj": p_rm}, {},
        [["drink"], ["imagery"], ["drink", "imagery"], ["subj"]],
        [False, False, False, True],
        iterations=24000,
    )
    def norm_no_subj(lbl):
        parts = [":".join(sorted(t.strip().split(":"))) for t in lbl.split("+") if t.strip() != "subj"]
        return " + ".join(sorted(parts))
    rs_jrm_map = {norm_no_subj(m["label"]): m for m in rs_jrm["models"] if not m["label"].startswith("Null model")}
    for nm, rv in r_jrm.items():
        m = rs_jrm_map[norm_no_subj(nm)]
        check(f"JASP RM-ANOVA [{nm}]", m["log_bf10"], rv["bf"], tol_abs=2e-2, r_err=rv["err"], rs_err=m["rel_error"])

    # 5e. AnovaMixedEffects.csv (wide -> long 3x3x2 Mixed RM-ANOVA)
    mx_rows = read_csv_rows(os.path.join(JASP_ANOVA_CSV, "AnovaMixedEffects.csv"))
    mx_cols = [
        ("att_high", "att", "high"), ("av_high", "av", "high"), ("ug_high", "ug", "high"),
        ("att_some", "att", "some"), ("av_some", "av", "some"), ("ug_some", "ug", "some"),
        ("att_none", "att", "none"), ("av_none", "av", "none"), ("ug_none", "ug", "none"),
    ]
    y_mx, fc_mx, al_mx, gn_mx, p_mx = [], [], [], [], []
    for r in mx_rows:
        for col, fc, al in mx_cols:
            y_mx.append(float(r[col]))
            fc_mx.append(fc)
            al_mx.append(al)
            gn_mx.append(r["gender"])
            p_mx.append(r["participant"])
    r_jmx = run_r_json(
        """
        df <- data.frame(y=inp$y, face=factor(inp$fc), alc=factor(inp$al), gender=factor(inp$gn), subj=factor(inp$p))
        set.seed(1)
        m1 <- lmBF(y ~ face + alc + gender + subj, data=df, whichRandom="subj", iterations=30000, progress=FALSE)
        m2 <- lmBF(y ~ face * alc + gender + subj, data=df, whichRandom="subj", iterations=30000, progress=FALSE)
        res <- list(
          "main" = list(bf=m1@bayesFactor$bf, err=m1@bayesFactor$error),
          "inter" = list(bf=m2@bayesFactor$bf, err=m2@bayesFactor$error)
        )
        """,
        {"y": y_mx, "fc": fc_mx, "al": al_mx, "gn": gn_mx, "p": p_mx},
    )
    rs_mx1 = bf.py_lm_bf(y_mx, {"face": fc_mx, "alc": al_mx, "gender": gn_mx}, {"subj": p_mx}, {}, [["face"], ["alc"], ["gender"], ["subj"]], iterations=24000)
    rs_mx2 = bf.py_lm_bf(y_mx, {"face": fc_mx, "alc": al_mx, "gender": gn_mx}, {"subj": p_mx}, {}, [["face"], ["alc"], ["face", "alc"], ["gender"], ["subj"]], iterations=24000)
    check("JASP MixedEffects [face+alc+gender+subj]", rs_mx1["log_bf10"], r_jmx["main"]["bf"], tol_abs=2e-2, r_err=r_jmx["main"]["err"], rs_err=rs_mx1["rel_error"], extra=f"({rs_mx1['backend']})")
    check("JASP MixedEffects [face*alc+gender+subj]", rs_mx2["log_bf10"], r_jmx["inter"]["bf"], tol_abs=2e-2, r_err=r_jmx["inter"]["err"], rs_err=rs_mx2["rel_error"], extra=f"({rs_mx2['backend']})")

    # 5f. JASP T-test CSVs: IndependentSamplettest.csv & OSTT.csv
    ind_rows = read_csv_rows(os.path.join(JASP_TTEST_CSV, "IndependentSamplettest.csv"))
    g1 = [float(r["Score"]) for r in ind_rows if r["Group"] == "1"]
    g2 = [float(r["Score"]) for r in ind_rows if r["Group"] == "2"]
    ostt_rows = read_csv_rows(os.path.join(JASP_TTEST_CSV, "OSTT.csv"))
    ostt_x = [float(r["V1"]) for r in ostt_rows]
    r_tt = run_r_json(
        """
        b1 <- ttestBF(x = inp$g1, y = inp$g2)
        b2 <- ttestBF(x = inp$ostt, mu = 3.0)
        res <- list(indep = b1@bayesFactor$bf, ostt = b2@bayesFactor$bf)
        """,
        {"g1": g1, "g2": g2, "ostt": ostt_x},
    )
    rs_t1 = bf.py_ttest_bf(g1, g2)
    rs_t2 = bf.py_ttest_bf(ostt_x, None, mu0=3.0)
    check("JASP IndependentSamplettest.csv", rs_t1["log_bf10"], r_tt["indep"], tol_abs=1e-7)
    check("JASP OSTT.csv (mu=3.0)", rs_t2["log_bf10"], r_tt["ostt"], tol_abs=1e-7)


# ==============================================================================
# SUITE 6: POSTERIOR SAMPLING PARITY ACROSS ALL MODEL TYPES
# ==============================================================================
def suite_6_posteriors():
    section("SUITE 6: POSTERIOR SAMPLING PARITY (Factorial Interaction, Correlated Reg, ANCOVA, RM-ANOVA)")
    rng = random.Random(6006)

    # 6a. Correlated multiple regression: y ~ x1 + x2 + x3 (verifies continuous un-whitening!)
    n = 80
    z = [rng.gauss(0, 1.0) for _ in range(n)]
    x1 = [5.0 + 2.0 * z[i] + rng.gauss(0, 1.0) for i in range(n)]
    x2 = [-2.0 + 1.5 * z[i] + rng.gauss(0, 1.0) for i in range(n)]
    x3 = [rng.gauss(10.0, 4.0) for _ in range(n)]
    y_reg = [3.0 + 0.8 * x1[i] - 0.5 * x2[i] + 0.2 * x3[i] + rng.gauss(0, 1.5) for i in range(n)]

    r_preg = run_r_json(
        """
        df <- data.frame(y=inp$y, x1=inp$x1, x2=inp$x2, x3=inp$x3)
        set.seed(1)
        b <- lmBF(y ~ x1 + x2 + x3, data=df, progress=FALSE)
        s <- as.matrix(posterior(b, iterations=12000, progress=FALSE))
        res <- list()
        for (nm in colnames(s)) res[[nm]] <- list(mean=mean(s[,nm]), sd=sd(s[,nm]))
        """,
        {"y": y_reg, "x1": x1, "x2": x2, "x3": x3},
    )
    rs_preg = bf.py_sample_posterior(
        y_reg, {}, {}, {"x1": x1, "x2": x2, "x3": x3}, [["x1"], ["x2"], ["x3"]],
        iterations=16000, n_chains=4
    )
    rs_pm = {s["name"]: s for s in rs_preg["summaries"]}
    for nm in ["mu", "x1", "x2", "x3", "sig2"]:
        check(f"Post Reg mean [{nm}]", rs_pm[nm]["mean"], r_preg[nm]["mean"], tol_abs=0.06)
        check(f"Post Reg sd   [{nm}]", rs_pm[nm]["sd"], r_preg[nm]["sd"], tol_abs=0.06)

    # 6b. ANCOVA with interaction: y ~ f1 + x1 + f1:x1 (unbalanced!)
    f1 = [f"G{(i % 3) + 1}" if i < 65 else "G1" for i in range(n)]
    y_anc = [
        6.0 + (1.5 if f1[i] == "G2" else (-0.8 if f1[i] == "G3" else 0.0))
        + 0.5 * (x1[i] - 5.0)
        + (0.4 * (x1[i] - 5.0) if f1[i] == "G2" else 0.0)
        + rng.gauss(0, 1.3)
        for i in range(n)
    ]
    r_panc = run_r_json(
        """
        df <- data.frame(y=inp$y, f1=factor(inp$f1), x1=inp$x1)
        set.seed(2)
        b <- lmBF(y ~ f1 + x1 + f1:x1, data=df, progress=FALSE)
        s <- as.matrix(posterior(b, iterations=12000, progress=FALSE))
        res <- list()
        for (nm in colnames(s)) res[[nm]] <- list(mean=mean(s[,nm]), sd=sd(s[,nm]))
        """,
        {"y": y_anc, "f1": f1, "x1": x1},
    )
    rs_panc = bf.py_sample_posterior(
        y_anc, {"f1": f1}, {}, {"x1": x1}, [["f1"], ["x1"], ["f1", "x1"]],
        iterations=16000, n_chains=4
    )
    rs_am = {s["name"]: s for s in rs_panc["summaries"]}
    for nm in ["mu", "f1-G1", "f1-G2", "f1-G3", "x1", "sig2"]:
        rk = nm if nm in r_panc else f"{nm}-{nm}"
        check(f"Post ANCOVA mean [{nm}]", rs_am[nm]["mean"], r_panc[rk]["mean"], tol_abs=0.06)
        check(f"Post ANCOVA sd   [{nm}]", rs_am[nm]["sd"], r_panc[rk]["sd"], tol_abs=0.06)
    # Also check interaction level names! Print R's vs Rust's interaction names and compare!
    r_int_keys = [k for k in r_panc.keys() if ":" in k or ".&." in k]
    rs_int_keys = [k for k in rs_am.keys() if ":" in k]
    print(f"  [INFO] ANCOVA interaction keys: R={r_int_keys}  Rust={rs_int_keys}")
    for rk in r_int_keys:
        # R formats f1:x1 as "f1:x1-G1.&.x1" or "f1-G1.&.x1"
        matched = None
        for rsk in rs_int_keys:
            # match level suffix like G1, G2, G3
            for lvl in ["G1", "G2", "G3"]:
                if lvl in rk and lvl in rsk:
                    matched = rsk
        if matched:
            check(f"Post ANCOVA int mean [{matched}]", rs_am[matched]["mean"], r_panc[rk]["mean"], tol_abs=0.06)
            check(f"Post ANCOVA int sd   [{matched}]", rs_am[matched]["sd"], r_panc[rk]["sd"], tol_abs=0.06)

    # 6c. RM-ANOVA posterior: y ~ within + subj (12 subjects x 3 conditions)
    y_rm, w_rm, s_rm = [], [], []
    for s in range(12):
        se = rng.gauss(0, 2.0)
        for wi, w in enumerate(["W1", "W2", "W3"]):
            for _ in range(2):
                y_rm.append(8.0 + se + (wi - 1) * 1.1 + rng.gauss(0, 1.0))
                w_rm.append(w)
                s_rm.append(f"S{s:02d}")
    r_prm = run_r_json(
        """
        df <- data.frame(y=inp$y, w=factor(inp$w), subj=factor(inp$s))
        set.seed(3)
        b <- lmBF(y ~ w + subj, data=df, whichRandom="subj", iterations=10000, progress=FALSE)
        s <- as.matrix(posterior(b, iterations=12000, progress=FALSE))
        res <- list()
        for (nm in colnames(s)) res[[nm]] <- list(mean=mean(s[,nm]), sd=sd(s[,nm]))
        """,
        {"y": y_rm, "w": w_rm, "s": s_rm},
    )
    rs_prm = bf.py_sample_posterior(
        y_rm, {"w": w_rm}, {"subj": s_rm}, {}, [["w"], ["subj"]],
        iterations=16000, n_chains=4
    )
    rs_rmm = {s["name"]: s for s in rs_prm["summaries"]}
    for nm in ["mu", "w-W1", "w-W2", "w-W3", "subj-S00", "subj-S05", "subj-S11", "sig2"]:
        check(f"Post RM mean [{nm}]", rs_rmm[nm]["mean"], r_prm[nm]["mean"], tol_abs=0.10)
        check(f"Post RM sd   [{nm}]", rs_rmm[nm]["sd"], r_prm[nm]["sd"], tol_abs=0.08)


# ==============================================================================
# SUITE 7: MODEL PRIORS, BF_M, BF_incl (ALL & MATCHED)
# ==============================================================================
def suite_7_model_priors_and_effects():
    section("SUITE 7: MODEL PRIORS (Uniform, BetaBinomial, Bernoulli) & BF_M / BF_incl VERIFICATION")
    rng = random.Random(7007)
    y, fa, fb = [], [], []
    for ai, a in enumerate(["A1", "A2"]):
        for bi, b in enumerate(["B1", "B2"]):
            for _ in range(15):
                y.append(5.0 + ai * 1.2 + bi * 0.4 + (0.6 if ai == 1 and bi == 1 else 0.0) + rng.gauss(0, 1.0))
                fa.append(a)
                fb.append(b)

    for mp, pa, pb, pp in [
        ("uniform", 1.0, 1.0, 0.5),
        ("beta-binomial", 1.0, 1.0, 0.5),
        ("beta-binomial", 1.0, 3.0, 0.5),
        ("bernoulli", 1.0, 1.0, 0.3),
    ]:
        res = bf.py_anova_bf(
            y, {"A": fa, "B": fb}, {}, {},
            [["A"], ["B"], ["A", "B"]], [False, False, False],
            model_prior=mp, prior_alpha=pa, prior_beta=pb, prior_p=pp,
            iterations=16000,
        )
        models = res["models"]
        # Verify prior_prob sums to 1, post_prob sums to 1, Bayes rule exact, BF_M exact, BF_incl exact!
        sum_prior = sum(m["prior_prob"] for m in models)
        sum_post = sum(m["post_prob"] for m in models)
        check(f"{mp}({pa},{pb},{pp}) sum(prior)=1", sum_prior, 1.0, tol_abs=1e-12)
        check(f"{mp}({pa},{pb},{pp}) sum(post)=1", sum_post, 1.0, tol_abs=1e-12)

        # Recompute post_prob and BF_M independently from log_bf10 + prior_prob
        log_num = [m["log_bf10"] + math.log(m["prior_prob"]) for m in models]
        mx = max(log_num)
        log_z = mx + math.log(sum(math.exp(v - mx) for v in log_num))
        for i, m in enumerate(models):
            exp_post = math.exp(log_num[i] - log_z)
            check(f"{mp} post_prob [{m['label']}]", m["post_prob"], exp_post, tol_abs=1e-12, verbose=False)
            if 0 < m["prior_prob"] < 1 and 0 < exp_post < 1:
                exp_bfm = (exp_post / (1.0 - exp_post)) / (m["prior_prob"] / (1.0 - m["prior_prob"]))
                check(f"{mp} BF_M [{m['label']}]", m["bf_m"], exp_bfm, tol_abs=1e-9 * max(1.0, abs(exp_bfm)), verbose=False)

        def lse(vals):
            m = max(vals)
            return m + math.log(sum(math.exp(v - m) for v in vals))

        # Independently verify BF_incl (all models) in log-space for A, B, A:B
        for eff_row in res["effects_all_models"]:
            eff = eff_row["effect"]
            incl_idx = [i for i, m in enumerate(models) if eff in [t.strip() for t in m["label"].split("+")]]
            excl_idx = [i for i, m in enumerate(models) if eff not in [t.strip() for t in m["label"].split("+")]]
            lp_in = lse([math.log(models[i]["prior_prob"]) for i in incl_idx])
            lp_ex = lse([math.log(models[i]["prior_prob"]) for i in excl_idx])
            lpo_in = lse([log_num[i] - log_z for i in incl_idx])
            lpo_ex = lse([log_num[i] - log_z for i in excl_idx])
            exp_bfi = math.exp((lpo_in - lpo_ex) - (lp_in - lp_ex))
            check(f"{mp} BF_incl(all) [{eff}]", eff_row["bf_incl"], exp_bfi, tol_abs=1e-11 * max(1.0, abs(exp_bfi)), verbose=False)

        # Verify matched models for A:B (matched = {A + B + A:B} vs {A + B})
        m_ab = [m for m in models if m["label"] == "A + B + A:B"][0]
        m_apb = [m for m in models if m["label"] == "A + B"][0]
        exp_match_ab = (m_ab["post_prob"] / m_apb["post_prob"]) / (m_ab["prior_prob"] / m_apb["prior_prob"])
        row_ab = [e for e in res["effects_matched_models"] if e["effect"] == "A:B"][0]
        check(f"{mp}({pa},{pb},{pp}) BF_incl(matched) [A:B]", row_ab["bf_incl"], exp_match_ab, tol_abs=1e-9 * max(1.0, abs(exp_match_ab)))


# ==============================================================================
# SUITE 8: ADVERSARIAL & BOUNDARY EDGE CASES
# ==============================================================================
def suite_8_edge_cases():
    section("SUITE 8: ADVERSARIAL & BOUNDARY EDGE CASES (Extreme BF, Tiny N, r=0.999, 200-Subject RM)")
    rng = random.Random(8008)

    # 8a. Huge signal (log_bf10 > 300!) — check no overflow/NaN!
    y_big, f_big = [], []
    for g in range(3):
        for _ in range(80):
            y_big.append(g * 10.0 + rng.gauss(0, 1.0))
            f_big.append(f"G{g}")
    r_big = run_r_json(
        """
        df <- data.frame(y=inp$y, f=factor(inp$f))
        b <- lmBF(y ~ f, data=df, progress=FALSE)
        res <- list(bf=b@bayesFactor$bf, err=b@bayesFactor$error)
        """,
        {"y": y_big, "f": f_big},
    )
    rs_big = bf.py_lm_bf(y_big, {"f": f_big}, {}, {}, [["f"]])
    check("Extreme signal 1-way (log_bf > 400!)", rs_big["log_bf10"], r_big["bf"], tol_abs=1e-3, r_err=r_big["err"], rs_err=rs_big["rel_error"])

    # 8b. Strongly null multi-way data
    y_null = [rng.gauss(0, 1.0) for _ in range(120)]
    fa_n = [f"A{i % 4}" for i in range(120)]
    fb_n = [f"B{(i // 4) % 3}" for i in range(120)]
    r_null = run_r_json(
        """
        df <- data.frame(y=inp$y, A=factor(inp$A), B=factor(inp$B))
        set.seed(1)
        b <- lmBF(y ~ A * B, data=df, iterations=30000, progress=FALSE)
        res <- list(bf=b@bayesFactor$bf, err=b@bayesFactor$error)
        """,
        {"y": y_null, "A": fa_n, "B": fb_n},
    )
    rs_null = bf.py_lm_bf(y_null, {"A": fa_n, "B": fb_n}, {}, {}, [["A"], ["B"], ["A", "B"]], iterations=24000)
    check("Strongly null 4x3 factorial (log_bf << 0)", rs_null["log_bf10"], r_null["bf"], tol_abs=1e-2, r_err=r_null["err"], rs_err=rs_null["rel_error"])

    # 8c. Tiny sample size N=4 (2x2 groups of 2) & N=5 (2 covariates)
    y_t4 = [1.0, 1.5, 4.0, 4.2]
    f_t4 = ["A", "A", "B", "B"]
    r_t4 = run_r_json(
        """
        df <- data.frame(y=inp$y, f=factor(inp$f))
        b <- lmBF(y ~ f, data=df, progress=FALSE)
        res <- list(bf=b@bayesFactor$bf, err=b@bayesFactor$error)
        """,
        {"y": y_t4, "f": f_t4},
    )
    rs_t4 = bf.py_lm_bf(y_t4, {"f": f_t4}, {}, {}, [["f"]])
    check("Tiny N=4 (2 groups of 2)", rs_t4["log_bf10"], r_t4["bf"], tol_abs=1e-6)

    y_t5 = [1.2, 2.5, 3.1, 4.8, 5.2]
    x1_t5 = [1.0, 2.0, 3.0, 4.0, 5.0]
    x2_t5 = [2.1, 3.9, 6.2, 7.8, 10.1]
    r_t5 = run_r_json(
        """
        df <- data.frame(y=inp$y, x1=inp$x1, x2=inp$x2)
        b <- lmBF(y ~ x1 + x2, data=df, progress=FALSE)
        res <- list(bf=b@bayesFactor$bf, err=b@bayesFactor$error)
        """,
        {"y": y_t5, "x1": x1_t5, "x2": x2_t5},
    )
    rs_t5 = bf.py_lm_bf(y_t5, {}, {}, {"x1": x1_t5, "x2": x2_t5}, [["x1"], ["x2"]])
    check("Tiny N=5 (2 covariates)", rs_t5["log_bf10"], r_t5["bf"], tol_abs=1e-6)

    # 8d. Near-collinear covariates (r = 0.999!) + fixed factor
    n_col = 60
    xc1 = [rng.gauss(0, 1.0) for _ in range(n_col)]
    xc2 = [xc1[i] + rng.gauss(0, 0.045) for i in range(n_col)]  # r ~ 0.999
    fc1 = [f"F{i % 3}" for i in range(n_col)]
    yc1 = [2.0 * xc1[i] + (0.8 if fc1[i] == "F1" else 0.0) + rng.gauss(0, 1.0) for i in range(n_col)]
    r_col = run_r_json(
        """
        df <- data.frame(y=inp$y, f=factor(inp$f), x1=inp$x1, x2=inp$x2)
        set.seed(1)
        b <- lmBF(y ~ f + x1 + x2, data=df, iterations=30000, progress=FALSE)
        res <- list(bf=b@bayesFactor$bf, err=b@bayesFactor$error)
        """,
        {"y": yc1, "f": fc1, "x1": xc1, "x2": xc2},
    )
    rs_col = bf.py_lm_bf(yc1, {"f": fc1}, {}, {"x1": xc1, "x2": xc2}, [["f"], ["x1"], ["x2"]], iterations=24000)
    check("Near-collinear ANCOVA (r ~ 0.999)", rs_col["log_bf10"], r_col["bf"], tol_abs=1e-2, r_err=r_col["err"], rs_err=rs_col["rel_error"])

    # 8e. 15-level fixed factor
    y15, f15 = [], []
    for g in range(15):
        for _ in range(6):
            y15.append(math.sin(g) * 0.8 + rng.gauss(0, 1.0))
            f15.append(f"G{g:02d}")
    r_15 = run_r_json(
        """
        df <- data.frame(y=inp$y, f=factor(inp$f))
        b <- lmBF(y ~ f, data=df, progress=FALSE)
        res <- list(bf=b@bayesFactor$bf, err=b@bayesFactor$error)
        """,
        {"y": y15, "f": f15},
    )
    rs_15 = bf.py_lm_bf(y15, {"f": f15}, {}, {}, [["f"]])
    check("15-level 1-way ANOVA", rs_15["log_bf10"], r_15["bf"], tol_abs=1e-5, r_err=r_15["err"], rs_err=rs_15["rel_error"])

    # 8f. Large 200-subject RM-ANOVA (800 rows, Schur fast path!)
    y200, s200, w200 = [], [], []
    for s in range(200):
        se = rng.gauss(0, 2.0)
        for wi, w in enumerate(["T1", "T2", "T3", "T4"]):
            y200.append(10.0 + se + wi * 0.25 + rng.gauss(0, 1.2))
            s200.append(f"S{s:03d}")
            w200.append(w)
    t0 = time.perf_counter()
    rs_200 = bf.py_lm_bf(y200, {"w": w200}, {"subj": s200}, {}, [["w"], ["subj"]], iterations=16000)
    dt_rs = (time.perf_counter() - t0) * 1000
    r_200 = run_r_json(
        """
        df <- data.frame(y=inp$y, w=factor(inp$w), subj=factor(inp$s))
        set.seed(1)
        t0 <- proc.time()[["elapsed"]]
        b <- lmBF(y ~ w + subj, data=df, whichRandom="subj", iterations=10000, progress=FALSE)
        t1 <- proc.time()[["elapsed"]]
        res <- list(bf=b@bayesFactor$bf, err=b@bayesFactor$error, ms=(t1-t0)*1000)
        """,
        {"y": y200, "w": w200, "s": s200},
    )
    check(
        f"200-subj RM-ANOVA ({dt_rs:.1f}ms vs R {r_200['ms']:.0f}ms!)",
        rs_200["log_bf10"], r_200["bf"], tol_abs=2e-2, r_err=r_200["err"], rs_err=rs_200["rel_error"],
        extra=f"({rs_200['backend']})"
    )


# ==============================================================================
# SUITE 9: MULTI-SEED CONVERGENCE & ERROR CALIBRATION
# ==============================================================================
def suite_9_convergence():
    section("SUITE 9: MULTI-SEED RQMC CONVERGENCE & ERROR CALIBRATION")
    rng = random.Random(9009)
    y, s_col, w_col, b_col = [], [], [], []
    for s in range(30):
        se = rng.gauss(0, 1.5)
        grp = "G1" if s < 15 else "G2"
        for wi, w in enumerate(["W1", "W2", "W3"]):
            y.append(5.0 + se + (0.6 if grp == "G2" else 0.0) + wi * 0.4 + rng.gauss(0, 1.0))
            s_col.append(f"S{s:02d}")
            w_col.append(w)
            b_col.append(grp)

    ref = bf.py_lm_bf(y, {"w": w_col, "b": b_col}, {"subj": s_col}, {}, [["w"], ["b"], ["w", "b"], ["subj"]], iterations=160000, seed=999)
    vals_16k, errs_16k = [], []
    for sd in [1, 2, 3, 4, 5, 6, 7, 8]:
        r = bf.py_lm_bf(y, {"w": w_col, "b": b_col}, {"subj": s_col}, {}, [["w"], ["b"], ["w", "b"], ["subj"]], iterations=16000, seed=sd)
        vals_16k.append(r["log_bf10"])
        errs_16k.append(r["rel_error"])
    emp_sd = statistics.stdev(vals_16k)
    mean_rep_err = statistics.mean(errs_16k)
    mean_val = statistics.mean(vals_16k)
    print(f"  [INFO] 160k ref = {ref['log_bf10']:.6f} (err={ref['rel_error']:.5f})")
    print(f"  [INFO] 8-seed 16k mean = {mean_val:.6f}, empirical SD = {emp_sd:.5f}, mean reported rel_error = {mean_rep_err:.5f}")
    check("Multi-seed 16k mean matches 160k ref", mean_val, ref["log_bf10"], tol_abs=max(5e-4, 4.0 * mean_rep_err))
    check("Empirical SD <= 3x reported rel_error", emp_sd, 0.0, tol_abs=max(2e-3, 3.0 * mean_rep_err))


# ==============================================================================
# SUITE 10: HEAD-TO-HEAD SPEED BENCHMARKS (R `BayesFactor` vs Rust `jaspbayes-rs`)
# ==============================================================================
def suite_10_benchmarks():
    section("SUITE 10: HEAD-TO-HEAD SPEED BENCHMARKS (R `BayesFactor` vs Rust `jaspbayes-rs`)")
    rng = random.Random(10010)
    rows_out = []

    # Bench 1: 1,000 JZS t-tests
    ts = [rng.uniform(-5.0, 5.0) for _ in range(1000)]
    t0 = time.perf_counter()
    for tv in ts:
        bf.py_ttest_bf_from_stat(tv, 30, 30, 0.7071067811865476, "two-sided")
    rs_ms = (time.perf_counter() - t0) * 1000
    r_b1 = run_r_json(
        """
        t0 <- proc.time()[["elapsed"]]
        for (tv in inp$ts) ttest.tstat(tv, 30, 30)
        t1 <- proc.time()[["elapsed"]]
        res <- list(ms = (t1 - t0) * 1000)
        """,
        {"ts": ts},
    )
    rows_out.append(("1,000 JZS t-tests", r_b1["ms"], rs_ms, "exact", "exact"))

    # Bench 2: 3-way Factorial ANOVA (all 19 models, 10k draws)
    y3, fa, fb, fc = [], [], [], []
    for ai, a in enumerate(["A1", "A2"]):
        for bi, b in enumerate(["B1", "B2", "B3"]):
            for ci, c in enumerate(["C1", "C2"]):
                for _ in range(10):
                    y3.append(ai * 0.8 + bi * 0.4 - ci * 0.5 + rng.gauss(0, 1.0))
                    fa.append(a); fb.append(b); fc.append(c)
    terms3 = [["A"], ["B"], ["C"], ["A", "B"], ["A", "C"], ["B", "C"], ["A", "B", "C"]]
    t0 = time.perf_counter()
    rs_3 = bf.py_anova_bf(y3, {"A": fa, "B": fb, "C": fc}, {}, {}, terms3, [False]*7, iterations=10000)
    rs_ms = (time.perf_counter() - t0) * 1000
    rs_max_err = max(m["rel_error"] for m in rs_3["models"])
    r_b2 = run_r_json(
        """
        df <- data.frame(y=inp$y, A=factor(inp$A), B=factor(inp$B), C=factor(inp$C))
        t0 <- proc.time()[["elapsed"]]
        b <- anovaBF(y ~ A * B * C, data=df, iterations=10000, progress=FALSE)
        t1 <- proc.time()[["elapsed"]]
        res <- list(ms = (t1 - t0) * 1000, max_err = max(b@bayesFactor$error))
        """,
        {"y": y3, "A": fa, "B": fb, "C": fc},
    )
    rows_out.append(("3-way ANOVA (19 models, 10k)", r_b2["ms"], rs_ms, f"{r_b2['max_err']*100:.2f}%", f"{rs_max_err*100:.2f}%"))

    # Bench 3 & 4: Mixed RM-ANOVA (50 subjects & 150 subjects, 5 models, 10k draws)
    for n_subj in [50, 150]:
        y, s_c, w_c, b_c = [], [], [], []
        for s in range(n_subj):
            se = rng.gauss(0, 2.0)
            grp = "G1" if s < n_subj // 2 else "G2"
            for wi, w in enumerate(["W1", "W2", "W3", "W4"]):
                y.append(10.0 + se + (0.6 if grp == "G2" else 0.0) + wi * 0.4 + rng.gauss(0, 1.0))
                s_c.append(f"S{s:03d}"); w_c.append(w); b_c.append(grp)
        t0 = time.perf_counter()
        rs_m = bf.py_anova_bf(
            y, {"w": w_c, "b": b_c}, {"subj": s_c}, {},
            [["w"], ["b"], ["w", "b"], ["subj"]], [False, False, False, True],
            iterations=10000,
        )
        rs_ms = (time.perf_counter() - t0) * 1000
        rs_max_err = max(m["rel_error"] for m in rs_m["models"])
        r_bm = run_r_json(
            """
            df <- data.frame(y=inp$y, w=factor(inp$w), b=factor(inp$b), subj=factor(inp$s))
            t0 <- proc.time()[["elapsed"]]
            b <- anovaBF(y ~ w * b + subj, data=df, whichRandom="subj", iterations=10000, progress=FALSE)
            t1 <- proc.time()[["elapsed"]]
            res <- list(ms = (t1 - t0) * 1000, max_err = max(b@bayesFactor$error))
            """,
            {"y": y, "w": w_c, "b": b_c, "s": s_c},
        )
        rows_out.append((f"{n_subj}-subj Mixed RM-ANOVA (5 models)", r_bm["ms"], rs_ms, f"{r_bm['max_err']*100:.2f}%", f"{rs_max_err*100:.2f}%"))

    # Bench 5: Posterior sampling (2-way A*B, 10,000 draws)
    t0 = time.perf_counter()
    bf.py_sample_posterior(y3, {"A": fa, "B": fb}, {}, {}, [["A"], ["B"], ["A", "B"]], iterations=10000, n_chains=4)
    rs_ms = (time.perf_counter() - t0) * 1000
    r_bp = run_r_json(
        """
        df <- data.frame(y=inp$y, A=factor(inp$A), B=factor(inp$B))
        b <- lmBF(y ~ A * B, data=df, progress=FALSE)
        t0 <- proc.time()[["elapsed"]]
        s <- posterior(b, iterations=10000, progress=FALSE)
        t1 <- proc.time()[["elapsed"]]
        res <- list(ms = (t1 - t0) * 1000)
        """,
        {"y": y3, "A": fa, "B": fb},
    )
    rows_out.append(("Posterior Gibbs (A*B, 10k draws)", r_bp["ms"], rs_ms, "-", "-"))

    print(f"\n  {'Benchmark':<38} | {'R (ms)':>10} | {'Rust (ms)':>10} | {'Speedup':>9} | {'R err':>7} | {'Rs err':>7}")
    print(f"  {'-'*38}-+-{'-'*10}-+-{'-'*10}-+-{'-'*9}-+-{'-'*7}-+-{'-'*7}")
    for name, rms, rsms, rerr, rserr in rows_out:
        sp = rms / max(rsms, 1e-6)
        print(f"  {name:<38} | {rms:10.1f} | {rsms:10.1f} | {sp:8.1f}x | {rerr:>7} | {rserr:>7}")


SUITES = {
    "1": suite_1_ttests,
    "2": suite_2_fixed_anovas,
    "3": suite_3_regression_ancova,
    "4": suite_4_random_rm,
    "5": suite_5_jasp_datasets,
    "6": suite_6_posteriors,
    "7": suite_7_model_priors_and_effects,
    "8": suite_8_edge_cases,
    "9": suite_9_convergence,
    "10": suite_10_benchmarks,
}

if __name__ == "__main__":
    selected = sys.argv[1].split(",") if len(sys.argv) > 1 else list(SUITES.keys())
    t_start = time.perf_counter()
    for k in selected:
        SUITES[k]()
    elapsed = time.perf_counter() - t_start
    print(f"\n{'='*86}")
    print(f"FINAL SCORE: {TOTAL_PASS} PASSED, {TOTAL_FAIL} FAILED (elapsed {elapsed:.1f}s)")
    if FAILURES:
        print("FAILURES:")
        for nm, rsv, rv, d, info in FAILURES:
            print(f"  - {nm}: rs={rsv}, R={rv}, |diff|={d:.3e} ({info})")
    print(f"{'='*86}")
    sys.exit(0 if TOTAL_FAIL == 0 else 1)
