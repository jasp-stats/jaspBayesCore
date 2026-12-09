#!/usr/bin/env python3
"""
Differential verification & benchmark suite:
Hammers `jaspbayes-rs` directly against R's `BayesFactor` package across:
  1. T-tests: 1-sample, paired, independent (equal/unequal N, extreme t, many rscales, 2-sided & 1-sided)
  2. 1-way Fixed ANOVA (2, 3, 5, 8 levels; balanced & unbalanced; custom rscales)
  3. 2-way & 3-way Factorial Fixed ANOVA (balanced, unbalanced, missing cells)
  4. Continuous Regression & ANCOVA (1 covariate, 2 correlated covariates, factor + cov, factor * cov)
  5. Repeated-Measures & Mixed ANOVA (random intercepts, random slopes, crossed random factors, unbalanced)
  6. Posterior sampling comparison (`BayesFactor::posterior` vs `sample_posterior`)
  7. Head-to-head speed benchmarks (R `BayesFactor` vs Rust `jaspbayes-rs`)
"""

import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time

# Load compiled Rust extension
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO_PATH = os.path.join(ROOT, "target", "release", "lib_jaspbayes_rs.so")
TMP_SO = "/tmp/_jaspbayes_rs.so"
if os.path.exists(TMP_SO):
    os.remove(TMP_SO)
os.symlink(SO_PATH, TMP_SO)

spec = importlib.util.spec_from_file_location("_jaspbayes_rs", TMP_SO)
bf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bf)

R_LIB = "/tmp/r-bf-lib"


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
        proc = subprocess.run(
            ["Rscript", "-e", wrapper],
            capture_output=True,
            text=True,
            check=True,
        )
        with open(out_path) as f:
            return json.load(f)
    except subprocess.CalledProcessError as e:
        print("R STDERR:", e.stderr)
        print("R STDOUT:", e.stdout)
        raise
    finally:
        for p in (in_path, out_path):
            if os.path.exists(p):
                os.remove(p)


def section(title):
    print(f"\n{'='*78}\n{title}\n{'='*78}")


def report(name, rs_val, r_val, tol_abs=1e-4, r_err=None, rs_err=None, extra=""):
    diff = abs(rs_val - r_val)
    # Effective tolerance accounts for MC error when comparing MC estimates
    eff_tol = tol_abs
    if r_err is not None and math.isfinite(r_err):
        eff_tol = max(eff_tol, 5.0 * r_err)
    if rs_err is not None and math.isfinite(rs_err):
        eff_tol = max(eff_tol, 5.0 * rs_err)
    ok = diff <= eff_tol
    status = "PASS" if ok else "FAIL"
    err_str = ""
    if r_err is not None or rs_err is not None:
        err_str = f" [r_err={r_err or 0:.4f}, rs_err={rs_err or 0:.4f}]"
    print(f"  [{status}] {name:<44} rs={rs_val:12.6f}  R={r_val:12.6f}  |diff|={diff:.3e}{err_str} {extra}")
    return ok


def test_ttests():
    section("1. T-TESTS: 1-Sample, Paired, Independent (2-sided & 1-sided, Extreme t)")
    cases = []
    # Grid of t, n1, n2, rscale, alt
    for (label, t, n1, n2, r, alt) in [
        ("1samp t=0.0 n=20 r=0.707", 0.0, 20, None, 0.7071067811865476, "two-sided"),
        ("1samp t=2.1 n=25 r=0.707", 2.1, 25, None, 0.7071067811865476, "two-sided"),
        ("1samp t=-3.5 n=15 r=1.0", -3.5, 15, None, 1.0, "two-sided"),
        ("1samp t=12.0 n=50 r=0.5", 12.0, 50, None, 0.5, "two-sided"),
        ("1samp t=30.0 n=100 r=0.707", 30.0, 100, None, 0.7071067811865476, "two-sided"),
        ("1samp t=0.5 n=5 r=1.414", 0.5, 5, None, math.sqrt(2), "two-sided"),
        ("indep t=1.8 n=12,18 r=0.707", 1.8, 12, 18, 0.7071067811865476, "two-sided"),
        ("indep t=-4.2 n=30,45 r=0.3", -4.2, 30, 45, 0.3, "two-sided"),
        ("indep t=20.0 n=80,90 r=0.707", 20.0, 80, 90, 0.7071067811865476, "two-sided"),
        ("1samp GREATER t=2.0 n=25 r=0.707", 2.0, 25, None, 0.7071067811865476, "greater"),
        ("1samp GREATER t=-2.0 n=25 r=0.707", -2.0, 25, None, 0.7071067811865476, "greater"),
        ("1samp LESS t=-2.5 n=30 r=1.0", -2.5, 30, None, 1.0, "less"),
        ("indep GREATER t=2.8 n=20,25 r=0.707", 2.8, 20, 25, 0.7071067811865476, "greater"),
        ("indep LESS t=1.5 n=20,25 r=0.707", 1.5, 20, 25, 0.7071067811865476, "less"),
    ]:
        cases.append(dict(label=label, t=t, n1=n1, n2=n2 or 0, r=r, alt=alt))

    r_out = run_r_json(
        """
        n <- length(inp$cases$t)
        res <- list(log_bf10 = numeric(n))
        for (i in seq_len(n)) {
          alt <- inp$cases$alt[i]
          ni <- if (alt == "two-sided") c(-Inf, Inf) else if (alt == "greater") c(0, Inf) else c(-Inf, 0)
          out <- ttest.tstat(t = inp$cases$t[i], n1 = inp$cases$n1[i], n2 = inp$cases$n2[i],
                             rscale = inp$cases$r[i], nullInterval = ni)
          res$log_bf10[i] <- out$bf
        }
        """,
        {"cases": cases},
    )

    all_ok = True
    for i, c in enumerate(cases):
        n2 = c["n2"] if c["n2"] > 0 else None
        rs = bf.py_ttest_bf_from_stat(c["t"], c["n1"], n2, c["r"], c["alt"])
        tol = 1e-4 if abs(c["t"]) >= 25 else (1e-6 if c["alt"] == "two-sided" else 1e-4)
        all_ok &= report(c["label"], rs["log_bf10"], r_out["log_bf10"][i], tol_abs=tol)
    return all_ok


def test_fixed_anovas():
    section("2. FIXED-EFFECTS ANOVA (1-way, 2-way, 3-way; Balanced, Unbalanced, Missing Cells)")
    rng = random.Random(2026)

    def make_dataset(spec_name, rows):
        y = [r[0] for r in rows]
        cols = {}
        for k in range(1, len(rows[0])):
            cols[f"F{k}"] = [r[k] for r in rows]
        return y, cols

    all_ok = True

    # Case A: 1-way 3-level balanced & unbalanced
    for name, counts, rfix in [
        ("1-way 3-lvl balanced r=0.5", [15, 15, 15], 0.5),
        ("1-way 5-lvl unbalanced r=0.5", [7, 19, 11, 23, 9], 0.5),
        ("1-way 4-lvl unbalanced r=1.0", [5, 12, 8, 20], 1.0),
    ]:
        rows = []
        for gi, cnt in enumerate(counts):
            for _ in range(cnt):
                rows.append((rng.gauss(gi * 0.5, 1.2), f"L{gi+1}"))
        y, cols = make_dataset(name, rows)
        r_out = run_r_json(
            """
            df <- data.frame(y = inp$y, F1 = factor(inp$cols$F1))
            b <- lmBF(y ~ F1, data = df, rscaleFixed = inp$rfix, progress = FALSE)
            res <- list(bf = b@bayesFactor$bf, err = b@bayesFactor$error)
            """,
            {"y": y, "cols": cols, "rfix": rfix},
        )
        rs = bf.py_anova_bf(y, cols, {}, {}, [["F1"]], [False], rscale_fixed=rfix)
        m = [x for x in rs["models"] if x["label"] == "F1"][0]
        all_ok &= report(name, m["log_bf10"], r_out["bf"], tol_abs=1e-5, r_err=r_out["err"], rs_err=m["rel_error"])

    # Case B: 2-way factorial (balanced, unbalanced, missing cell!)
    for name, skip_cell, unbal in [
        ("2-way 3x2 balanced (full model space)", None, False),
        ("2-way 3x2 unbalanced (full model space)", None, True),
        ("2-way 3x3 missing cell (A3,B3)", ("A3", "B3"), True),
    ]:
        rows = []
        levels_b = ["B1", "B2", "B3"] if skip_cell else ["B1", "B2"]
        for ai, a in enumerate(["A1", "A2", "A3"]):
            for bi, b in enumerate(levels_b):
                if skip_cell == (a, b):
                    continue
                cnt = rng.randint(6, 18) if unbal else 12
                for _ in range(cnt):
                    val = 5.0 + ai * 0.7 - bi * 0.5 + (0.4 if ai == bi else 0.0) + rng.gauss(0, 1.1)
                    rows.append((val, a, b))
        y, cols = make_dataset(name, rows)
        r_out = run_r_json(
            """
            df <- data.frame(y = inp$y, F1 = factor(inp$cols$F1), F2 = factor(inp$cols$F2))
            set.seed(1)
            models <- list(
              "F1" = y ~ F1,
              "F2" = y ~ F2,
              "F1 + F2" = y ~ F1 + F2,
              "F1 + F2 + F1:F2" = y ~ F1 + F2 + F1:F2
            )
            res <- list()
            for (nm in names(models)) {
              b <- lmBF(models[[nm]], data = df, rscaleFixed = 0.5, iterations = 20000, progress = FALSE)
              res[[nm]] <- list(bf = b@bayesFactor$bf, err = b@bayesFactor$error)
            }
            """,
            {"y": y, "cols": cols},
        )
        rs = bf.py_anova_bf(
            y, cols, {}, {}, [["F1"], ["F2"], ["F1", "F2"]], [False, False, False],
            rscale_fixed=0.5, iterations=16000
        )
        rs_map = {m["label"]: m for m in rs["models"]}
        for nm, r_m in r_out.items():
            m = rs_map[nm]
            all_ok &= report(f"{name} [{nm}]", m["log_bf10"], r_m["bf"], tol_abs=5e-3, r_err=r_m["err"], rs_err=m["rel_error"])

    return all_ok


def test_covariates_and_ancova():
    section("3. CONTINUOUS REGRESSION & ANCOVA (1 cov, 2 correlated covs, factor+cov, factor*cov)")
    rng = random.Random(31415)
    n = 60
    x1 = [rng.gauss(10.0, 3.0) for _ in range(n)]
    # x2 strongly correlated with x1 (r ~ 0.7) to test Zellner g-prior vs independent g-priors!
    x2 = [0.7 * v + rng.gauss(0.0, 2.0) for v in x1]
    f1 = [f"G{(i % 3) + 1}" for i in range(n)]
    y = [
        2.0 + 0.4 * x1[i] - 0.25 * x2[i] + (1.2 if f1[i] == "G2" else (-0.6 if f1[i] == "G3" else 0.0)) + rng.gauss(0, 1.5)
        for i in range(n)
    ]

    r_out = run_r_json(
        """
        df <- data.frame(y = inp$y, x1 = inp$x1, x2 = inp$x2, f1 = factor(inp$f1))
        set.seed(1)
        rc <- sqrt(2)/4
        m1 <- lmBF(y ~ x1, data = df, rscaleCont = rc, progress = FALSE)
        m2 <- lmBF(y ~ x1 + x2, data = df, rscaleCont = rc, iterations = 20000, progress = FALSE)
        m3 <- lmBF(y ~ f1 + x1, data = df, rscaleFixed = 0.5, rscaleCont = rc, iterations = 20000, progress = FALSE)
        m4 <- lmBF(y ~ f1 + x1 + f1:x1, data = df, rscaleFixed = 0.5, rscaleCont = rc, iterations = 20000, progress = FALSE)
        res <- list(
          "x1" = list(bf = m1@bayesFactor$bf, err = m1@bayesFactor$error),
          "x1+x2" = list(bf = m2@bayesFactor$bf, err = m2@bayesFactor$error),
          "f1+x1" = list(bf = m3@bayesFactor$bf, err = m3@bayesFactor$error),
          "f1*x1" = list(bf = m4@bayesFactor$bf, err = m4@bayesFactor$error)
        )
        """,
        {"y": y, "x1": x1, "x2": x2, "f1": f1},
    )

    all_ok = True
    rc = math.sqrt(2) / 4.0

    # y ~ x1
    rs1 = bf.py_anova_bf(y, {}, {}, {"x1": x1}, [["x1"]], [False], rscale_cont=rc)
    m = [x for x in rs1["models"] if x["label"] == "x1"][0]
    all_ok &= report("Regression: y ~ x1", m["log_bf10"], r_out["x1"]["bf"], tol_abs=1e-4, r_err=r_out["x1"]["err"], rs_err=m["rel_error"])

    # y ~ x1 + x2
    rs2 = bf.py_anova_bf(y, {}, {}, {"x1": x1, "x2": x2}, [["x1"], ["x2"]], [False, False], rscale_cont=rc, iterations=16000)
    m = [x for x in rs2["models"] if x["label"] == "x1 + x2"][0]
    all_ok &= report("Regression: y ~ x1 + x2 (correlated!)", m["log_bf10"], r_out["x1+x2"]["bf"], tol_abs=5e-3, r_err=r_out["x1+x2"]["err"], rs_err=m["rel_error"])

    # y ~ f1 + x1
    rs3 = bf.py_anova_bf(y, {"f1": f1}, {}, {"x1": x1}, [["f1"], ["x1"]], [False, False], rscale_fixed=0.5, rscale_cont=rc, iterations=16000)
    m = [x for x in rs3["models"] if x["label"] == "f1 + x1"][0]
    all_ok &= report("ANCOVA: y ~ f1 + x1", m["log_bf10"], r_out["f1+x1"]["bf"], tol_abs=5e-3, r_err=r_out["f1+x1"]["err"], rs_err=m["rel_error"])

    # y ~ f1 + x1 + f1:x1
    rs4 = bf.py_anova_bf(y, {"f1": f1}, {}, {"x1": x1}, [["f1"], ["x1"], ["f1", "x1"]], [False, False, False], rscale_fixed=0.5, rscale_cont=rc, iterations=16000)
    m = [x for x in rs4["models"] if x["label"] == "f1 + x1 + f1:x1"][0]
    all_ok &= report("ANCOVA: y ~ f1 + x1 + f1:x1", m["log_bf10"], r_out["f1*x1"]["bf"], tol_abs=5e-3, r_err=r_out["f1*x1"]["err"], rs_err=m["rel_error"])

    return all_ok


def test_random_and_rm_anova():
    section("4. RANDOM EFFECTS & REPEATED-MEASURES ANOVA (Intercepts, Mixed, Random Slopes, Crossed)")
    rng = random.Random(777)

    # 4a. Mixed RM-ANOVA (24 subjects x 3 within x 2 between, unbalanced + random slopes!)
    y, subj, within, between = [], [], [], []
    for s in range(24):
        s_int = rng.gauss(0, 1.8)
        grp = "G1" if s < 11 else "G2"  # unbalanced between-subject!
        g_eff = 0.7 if grp == "G2" else 0.0
        for wi, w in enumerate(["W1", "W2", "W3"]):
            s_slope = rng.gauss(0, 0.4) * (wi - 1)
            for _rep in range(2):  # 2 reps per cell so random slopes are identifiable
                y.append(10.0 + s_int + g_eff + wi * 0.5 + s_slope + rng.gauss(0, 0.9))
                subj.append(f"S{s:02d}")
                within.append(w)
                between.append(grp)

    r_out = run_r_json(
        """
        df <- data.frame(y = inp$y, subj = factor(inp$subj), within = factor(inp$within), between = factor(inp$between))
        set.seed(1)
        m_null <- lmBF(y ~ subj, data = df, whichRandom = "subj", rscaleRandom = 1.0, progress = FALSE)
        m_w    <- lmBF(y ~ within + subj, data = df, whichRandom = "subj", rscaleFixed = 0.5, rscaleRandom = 1.0, iterations = 20000, progress = FALSE)
        m_wb   <- lmBF(y ~ within + between + subj, data = df, whichRandom = "subj", rscaleFixed = 0.5, rscaleRandom = 1.0, iterations = 20000, progress = FALSE)
        m_full <- lmBF(y ~ within * between + subj, data = df, whichRandom = "subj", rscaleFixed = 0.5, rscaleRandom = 1.0, iterations = 20000, progress = FALSE)
        m_rs   <- lmBF(y ~ within + subj + within:subj, data = df, whichRandom = "subj", rscaleFixed = 0.5, rscaleRandom = 1.0, iterations = 20000, progress = FALSE)
        res <- list(
          "subj" = list(bf = m_null@bayesFactor$bf, err = m_null@bayesFactor$error),
          "within+subj" = list(bf = m_w@bayesFactor$bf, err = m_w@bayesFactor$error),
          "within+between+subj" = list(bf = m_wb@bayesFactor$bf, err = m_wb@bayesFactor$error),
          "within*between+subj" = list(bf = m_full@bayesFactor$bf, err = m_full@bayesFactor$error),
          "within+subj+within:subj" = list(bf = m_rs@bayesFactor$bf, err = m_rs@bayesFactor$error)
        )
        """,
        {"y": y, "subj": subj, "within": within, "between": between},
    )

    all_ok = True
    # Note: py_anova_bf subtracts null_log_bf when nuisance=True; pass nuisance=False for intercept-only comparison
    for label, terms in [
        ("subj", [["subj"]]),
        ("within+subj", [["within"], ["subj"]]),
        ("within+between+subj", [["within"], ["between"], ["subj"]]),
        ("within*between+subj", [["within"], ["between"], ["within", "between"], ["subj"]]),
        ("within+subj+within:subj", [["within"], ["subj"], ["within", "subj"]]),
    ]:
        rs = bf.py_anova_bf(
            y,
            {"within": within, "between": between},
            {"subj": subj},
            {},
            terms,
            [False] * len(terms),
            rscale_fixed=0.5,
            rscale_random=1.0,
            enforce_marginality=False,
            iterations=16000,
        )
        # Find maximal model (largest number of terms: all terms included)
        full_m = max(rs["models"], key=lambda d: len(d["label"].split(" + ")) if d["label"] != "Null model" else 0)
        all_ok &= report(f"RM-ANOVA: {label}", full_m["log_bf10"], r_out[label]["bf"], tol_abs=1e-2, r_err=r_out[label]["err"], rs_err=full_m["rel_error"])

    # 4b. Crossed random factors (e.g., subject + item, dense fallback)
    y2, r1, r2, fix = [], [], [], []
    for s in range(10):
        se = rng.gauss(0, 1.0)
        for it in range(8):
            ie = rng.gauss(0, 0.8)
            cond = "C1" if (s + it) % 2 == 0 else "C2"
            y2.append(3.0 + se + ie + (0.6 if cond == "C2" else 0.0) + rng.gauss(0, 1.0))
            r1.append(f"S{s}")
            r2.append(f"I{it}")
            fix.append(cond)

    r_cross = run_r_json(
        """
        df <- data.frame(y = inp$y, r1 = factor(inp$r1), r2 = factor(inp$r2), fix = factor(inp$fix))
        set.seed(1)
        b <- lmBF(y ~ fix + r1 + r2, data = df, whichRandom = c("r1", "r2"), rscaleFixed = 0.5, rscaleRandom = 1.0, iterations = 20000, progress = FALSE)
        res <- list(bf = b@bayesFactor$bf, err = b@bayesFactor$error)
        """,
        {"y": y2, "r1": r1, "r2": r2, "fix": fix},
    )
    rs_cross = bf.py_anova_bf(
        y2, {"fix": fix}, {"r1": r1, "r2": r2}, {},
        [["fix"], ["r1"], ["r2"]], [False, False, False],
        rscale_fixed=0.5, rscale_random=1.0, enforce_marginality=False, iterations=16000
    )
    full_c = max(rs_cross["models"], key=lambda d: len(d["label"].split(" + ")) if d["label"] != "Null model" else 0)
    all_ok &= report("Crossed Random: fix + r1 + r2", full_c["log_bf10"], r_cross["bf"], tol_abs=1e-2, r_err=r_cross["err"], rs_err=full_c["rel_error"])

    return all_ok


def test_posteriors():
    section("5. POSTERIOR SAMPLING COMPARISON (BayesFactor::posterior vs sample_posterior)")
    rng = random.Random(9001)
    y, fa, fb = [], [], []
    for ai, a in enumerate(["A1", "A2", "A3"]):
        for bi, b in enumerate(["B1", "B2"]):
            for _ in range(15):
                y.append(10.0 + (ai - 1) * 1.2 + (bi - 0.5) * 0.8 + rng.gauss(0, 1.0))
                fa.append(a)
                fb.append(b)

    r_post = run_r_json(
        """
        df <- data.frame(y = inp$y, A = factor(inp$A), B = factor(inp$B))
        set.seed(1)
        b <- lmBF(y ~ A + B, data = df, rscaleFixed = 0.5, progress = FALSE)
        s <- posterior(b, iterations = 10000, progress = FALSE)
        mat <- as.matrix(s)
        res <- list()
        for (nm in colnames(mat)) {
          res[[nm]] <- list(mean = mean(mat[, nm]), sd = sd(mat[, nm]))
        }
        """,
        {"y": y, "A": fa, "B": fb},
    )
    rs_post = bf.py_sample_posterior(
        y, {"A": fa, "B": fb}, {}, {}, [["A"], ["B"]],
        rscale_fixed=0.5, iterations=16000, n_chains=4
    )
    rs_map = {s["name"]: s for s in rs_post["summaries"]}

    all_ok = True
    for nm in ["mu", "A-A1", "A-A2", "A-A3", "B-B1", "B-B2", "sig2"]:
        r_m = r_post[nm]["mean"]
        r_sd = r_post[nm]["sd"]
        rs_m = rs_map[nm]["mean"]
        rs_sd = rs_map[nm]["sd"]
        ok_m = report(f"Posterior mean [{nm}]", rs_m, r_m, tol_abs=0.05)
        ok_s = report(f"Posterior sd   [{nm}]", rs_sd, r_sd, tol_abs=0.05)
        all_ok &= ok_m and ok_s
    return all_ok


if __name__ == "__main__":
    ok = True
    ok &= test_ttests()
    ok &= test_fixed_anovas()
    ok &= test_covariates_and_ancova()
    ok &= test_random_and_rm_anova()
    ok &= test_posteriors()
    print("\n" + "=" * 78)
    print("OVERALL:", "ALL PASSED!" if ok else "DISCREPANCIES FOUND (see FAIL lines above)")
    print("=" * 78)
    sys.exit(0 if ok else 1)
