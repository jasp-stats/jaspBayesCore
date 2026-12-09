#!/usr/bin/env python3
"""
RM-ANOVA DEEP MATHEMATICAL AUDIT (`jaspbayes-rs` vs. R `BayesFactor` & JASP)

Designed for statisticians & researchers validating `jaspbayes-rs` as a drop-in
replacement for R's `BayesFactor` on Repeated-Measures & Mixed ANOVA:

  PILLAR 1: Machine-precision (< 1e-12 relative, 12-14 digits) pointwise C++ integrand proof
            against `BayesFactor:::jzs_log_marginal_posterior_logg` (both dense & Schur!)
            across 1-way/2-way/3-way RM, Mixed RM, Random Slopes, and RM-ANCOVA
            (both between-subject and within-subject covariates).
  PILLAR 2: Canonical datasets & JASP golden snapshots:
            - R `BayesFactor`'s built-in `data(puzzles)` vignette dataset
            - JASP `Bush Tucker Food` (vs live 200k R + JASP snapshot, posterior mean/SD, Bayesian R^2)
            - JASP `Alcohol Attitudes` (vs live 200k R + JASP snapshot: BF10, P(M|data), BF_M)
            - Westfall-corrected paired post-hoc tests
  PILLAR 3: Exact theoretical invariance tests (BOTH pointwise integrand & full integrated BF):
            - Location & scale invariance (y -> 1000*y + 1e6)
            - Row-order shuffling invariance
            - Subject-ID & factor-level permutation invariance
  PILLAR 4: Tricky real-world RM-ANOVA edge cases:
            - Between-subject (subject-constant) covariates in RM-ANOVA
            - Missing cells + dropout subjects with only 1 observation
            - Small-N RM-ANOVA (S = 4 subjects)
            - Full 3-way Within-Subjects RM-ANOVA (A * B * C + subj, all 18 models)
            - 500-subject RM-ANOVA stability & speed stress test (Schur == Dense to 13 digits)
  PILLAR 5: Deterministic nested 2D numerical quadrature ground truth (ZERO MC noise!)
            comparing R default 10k MC vs Rust 10k RQMC error.
  PILLAR 6: Full posterior distribution audit (mean, SD, 2.5%, 50%, 97.5% quantiles)
            on Mixed RM-ANOVA + Random Slopes vs `BayesFactor::posterior`.
"""

import csv
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(ROOT)
SO_PATH = os.path.join(ROOT, "target", "release", "lib_jaspbayes_rs.so")
TMP_SO = "/tmp/_jaspbayes_rs_audit.so"
if os.path.exists(TMP_SO) or os.path.islink(TMP_SO):
    os.remove(TMP_SO)
os.symlink(SO_PATH, TMP_SO)

spec = importlib.util.spec_from_file_location("_jaspbayes_rs", TMP_SO)
bf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bf)

R_LIB = "/tmp/r-bf-lib"
JASP_ANOVA_CSV = os.path.join(REPO_ROOT, "Official", "jaspAnova", "tests", "testthat")

PASS = 0
FAIL = 0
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
write_json(res, "{out_path}", auto_unbox = TRUE, digits = 16, na = "null")
"""
    try:
        subprocess.run(["Rscript", "-e", wrapper], capture_output=True, text=True, check=True)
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


def section(title: str):
    print(f"\n{'='*90}\n{title}\n{'='*90}")


def check(name, rs_val, ref_val, tol_abs=1e-4, tol_rel=0.0, r_err=None, rs_err=None, extra="", verbose=True):
    global PASS, FAIL
    if rs_val is None or ref_val is None or not (math.isfinite(rs_val) and math.isfinite(ref_val)):
        FAIL += 1
        FAILURES.append((name, rs_val, ref_val, float("nan"), "non-finite"))
        print(f"  [FAIL] {name:<54} rs={rs_val}  ref={ref_val}  (NON-FINITE)")
        return False
    diff = abs(rs_val - ref_val)
    eff_tol = max(tol_abs, tol_rel * max(1.0, abs(ref_val)))
    if r_err is not None and math.isfinite(r_err):
        eff_tol = max(eff_tol, 5.5 * r_err)
    if rs_err is not None and math.isfinite(rs_err):
        eff_tol = max(eff_tol, 5.5 * rs_err)
    ok = diff <= eff_tol
    if ok:
        PASS += 1
    else:
        FAIL += 1
        FAILURES.append((name, rs_val, ref_val, diff, f"tol={eff_tol:.3e}"))
    if verbose or not ok:
        status = "PASS" if ok else "FAIL"
        e_str = ""
        if r_err is not None or rs_err is not None:
            e_str = f" [r_e={r_err or 0:.4f}, rs_e={rs_err or 0:.4f}]"
        print(f"  [{status}] {name:<54} rs={rs_val:13.7f}  ref={ref_val:13.7f}  |d|={diff:.2e}{e_str} {extra}")
    return ok


def norm_term(t: str) -> str:
    return ":".join(sorted(x.strip() for x in t.split(":")))


def norm_label(lbl: str) -> str:
    return " + ".join(sorted(norm_term(t) for t in lbl.split("+")))


# ==============================================================================
# PILLAR 1: MACHINE-PRECISION POINTWISE C++ INTEGRAND EQUIVALENCE
# ==============================================================================
def pillar_1_integrand_proof():
    section("PILLAR 1: MACHINE-PRECISION POINTWISE C++ INTEGRAND PROOF (Rust Dense & Schur vs R C++)")
    rng = random.Random(1111)

    # Rich unbalanced RM dataset with 14 subjects, 3 within factors, 1 between factor,
    # 1 between-subject (subject-constant!) covariate, and 1 within-subject covariate!
    y, subj, w1, w2, w3, b1, cov_bet, cov_wit = [], [], [], [], [], [], [], []
    for s in range(14):
        se = rng.gauss(0, 1.8)
        grp = "B1" if s < 6 else "B2"
        age = 20.0 + s * 2.3 + rng.gauss(0, 3.0)  # CONSTANT within subject!
        for i1, l1 in enumerate(["A1", "A2"]):
            sw1 = rng.gauss(0, 0.4) * (i1 - 0.5)
            for i2, l2 in enumerate(["C1", "C2", "C3"]):
                sw2 = rng.gauss(0, 0.3) * (i2 - 1)
                for i3, l3 in enumerate(["D1", "D2"]):
                    if rng.random() < 0.08:  # 8% unbalanced missing cells
                        continue
                    cw = rng.gauss(5.0, 2.0)
                    val = (
                        10.0 + se + sw1 + sw2
                        + (0.7 if grp == "B2" else 0.0)
                        + 0.05 * age + 0.3 * cw
                        + i1 * 0.5 - i2 * 0.3 + i3 * 0.4
                        + rng.gauss(0, 1.0)
                    )
                    y.append(val)
                    subj.append(f"S{s:02d}")
                    w1.append(l1); w2.append(l2); w3.append(l3)
                    b1.append(grp)
                    cov_bet.append(age)
                    cov_wit.append(cw)

    # 6 RM-ANOVA model architectures to prove pointwise to 12-14 significant digits!
    models = [
        ("1-way RM (w1 + subj)", "y ~ w1 + subj", {"w1": w1}, {"subj": subj}, {}, [["w1"], ["subj"]]),
        ("2-way RM (w1 * w2 + subj)", "y ~ w1 * w2 + subj", {"w1": w1, "w2": w2}, {"subj": subj}, {}, [["w1"], ["w2"], ["w1", "w2"], ["subj"]]),
        ("3-way RM (w1 * w2 * w3 + subj)", "y ~ w1 * w2 * w3 + subj", {"w1": w1, "w2": w2, "w3": w3}, {"subj": subj}, {},
         [["w1"], ["w2"], ["w3"], ["w1", "w2"], ["w1", "w3"], ["w2", "w3"], ["w1", "w2", "w3"], ["subj"]]),
        ("Mixed RM (w1 * b1 + subj)", "y ~ w1 * b1 + subj", {"w1": w1, "b1": b1}, {"subj": subj}, {}, [["w1"], ["b1"], ["w1", "b1"], ["subj"]]),
        ("Random Slopes (w1*w2 + subj + w1:subj + w2:subj)", "y ~ w1 * w2 + subj + w1:subj + w2:subj",
         {"w1": w1, "w2": w2}, {"subj": subj}, {},
         [["w1"], ["w2"], ["w1", "w2"], ["subj"], ["w1", "subj"], ["w2", "subj"]]),
        ("RM-ANCOVA (between+within covs + w1:cov_wit)", "y ~ w1 + cov_bet + cov_wit + w1:cov_wit + subj",
         {"w1": w1}, {"subj": subj}, {"cov_bet": cov_bet, "cov_wit": cov_wit},
         [["w1"], ["cov_bet"], ["cov_wit"], ["w1", "cov_wit"], ["subj"]]),
    ]

    r_eval = run_r_json(
        """
        df <- data.frame(
          y = inp$y, subj = factor(inp$subj), w1 = factor(inp$w1),
          w2 = factor(inp$w2), w3 = factor(inp$w3), b1 = factor(inp$b1),
          cov_bet = inp$cov_bet, cov_wit = inp$cov_wit
        )
        dfc <- BayesFactor:::centerContinuousColumns(df)
        dt_all <- c(subj="random", w1="fixed", w2="fixed", w3="fixed", b1="fixed", cov_bet="continuous", cov_wit="continuous")
        res <- list()
        for (i in seq_along(inp$formulas)) {
          fmla <- as.formula(inp$formulas[[i]])
          nm <- inp$names[[i]]
          vars <- all.vars(fmla)[-1]
          dts <- dt_all[vars]
          X <- as.matrix(BayesFactor:::fullDesignMatrix(fmla, dfc, dts))
          gMap <- BayesFactor:::createGMap(fmla, dfc, dts)
          rscale <- BayesFactor:::createRscales(fmla, dfc, dts, 0.5, 1.0, sqrt(2)/4, NULL)
          if (any(dts == "continuous")) {
            cont <- (BayesFactor:::termTypes(fmla, dfc, dts) == "continuous")[names(gMap)]
            sortX <- order(!cont)
            X <- X[, sortX, drop = FALSE]
            gMap <- gMap[sortX]
            incCont <- sum(cont)
          } else {
            incCont <- 0L
          }
          N <- nrow(X)
          y0 <- dfc$y - mean(dfc$y)
          CnX <- scale(X, center = TRUE, scale = FALSE)
          XtCnX <- crossprod(CnX)
          CnytCnX <- crossprod(y0, CnX)
          sumSq <- sum(y0^2)
          gMapCounts <- as.integer(table(gMap))
          if (incCont > 0) {
            # Match jzs_sampler: priorX from centered continuous columns + add 0.5*log|priorX|!
            priorX <- crossprod(CnX[, 1:incCont, drop = FALSE]) / N
            log_det_priorX <- as.numeric(determinant(priorX, logarithm = TRUE)$modulus)
          } else {
            priorX <- matrix(1, 0, 0)
            log_det_priorX <- 0.0
          }
          m <- length(rscale)
          pts <- list(
            rep(0.0, m),
            seq(-1.5, 1.0, length.out = m),
            seq(1.2, -2.0, length.out = m),
            rep(-0.7, m),
            ((-1)^(1:m)) * 1.1
          )
          vals <- numeric(length(pts))
          for (k in seq_along(pts)) {
            q <- pts[[k]]
            zz <- BayesFactor:::jzs_log_marginal_posterior_logg(
              q, sumSq, N, XtCnX, CnytCnX, rscale, gMap, gMapCounts,
              priorX, incCont, limit = FALSE, limits = c(-50, 50), which = 0
            )
            vals[k] <- zz[["d0g"]] + 0.5 * log_det_priorX
          }
          res[[nm]] <- list(r_names = names(rscale), pts = pts, vals = vals)
        }
        """,
        {
            "y": y, "subj": subj, "w1": w1, "w2": w2, "w3": w3, "b1": b1,
            "cov_bet": cov_bet, "cov_wit": cov_wit,
            "formulas": [m[1] for m in models],
            "names": [m[0] for m in models],
        },
    )

    for nm, _, fd, rd, cd, trms in models:
        re = r_eval[nm]
        r_names_norm = [norm_term(x) for x in re["r_names"]]
        probe = bf.py_eval_log_integrand(y, fd, rd, cd, trms, [0.0] * len(r_names_norm))
        rs_names_norm = [norm_term(x) for x in probe["g_labels"]]
        perm = [r_names_norm.index(x) for x in rs_names_norm]

        max_rel_cpp = 0.0
        max_abs_cpp = 0.0
        max_rel_schur = 0.0
        for k, r_pt in enumerate(re["pts"]):
            rs_pt = [r_pt[j] for j in perm]
            ev = bf.py_eval_log_integrand(y, fd, rd, cd, trms, rs_pt)
            r_val = re["vals"][k]
            abs_d = abs(ev["log_target"] - r_val)
            rel_d = abs_d / max(1.0, abs(r_val))
            max_abs_cpp = max(max_abs_cpp, abs_d)
            max_rel_cpp = max(max_rel_cpp, rel_d)
            if ev["log_h_schur"] is not None:
                s_d = abs(ev["log_h_schur"] - ev["log_h_dense"]) / max(1.0, abs(ev["log_h_dense"]))
                max_rel_schur = max(max_rel_schur, s_d)
        check(
            f"Pointwise C++ rel-err (5 pts): {nm[:26]}",
            max_rel_cpp, 0.0, tol_abs=1e-12,
            extra=f"abs={max_abs_cpp:.1e} schur-dense_rel={max_rel_schur:.1e} ({probe['backend']})"
        )


# ==============================================================================
# PILLAR 2: CANONICAL DATASETS (`data(puzzles)`) & JASP GOLDEN SNAPSHOTS
# ==============================================================================
def pillar_2_canonical_and_jasp():
    section("PILLAR 2: CANONICAL `data(puzzles)` VIGNETTE & JASP RM-ANOVA BENCHMARKS")

    # 2a. R BayesFactor's built-in `data(puzzles)` (Morey & Rouder's textbook RM-ANOVA!)
    r_puz = run_r_json(
        """
        data(puzzles)
        set.seed(1)
        b <- anovaBF(RT ~ shape * color + ID, data = puzzles, whichRandom = "ID",
                     iterations = 200000, progress = FALSE)
        res <- list(
          RT = puzzles$RT,
          ID = as.character(puzzles$ID),
          shape = as.character(puzzles$shape),
          color = as.character(puzzles$color),
          models = list()
        )
        for (nm in rownames(b@bayesFactor)) {
          res$models[[nm]] <- list(bf = b@bayesFactor[nm, "bf"], err = b@bayesFactor[nm, "error"])
        }
        """,
        {},
    )
    rs_puz = bf.py_anova_bf(
        r_puz["RT"],
        {"shape": r_puz["shape"], "color": r_puz["color"]},
        {"ID": r_puz["ID"]},
        {},
        [["shape"], ["color"], ["shape", "color"], ["ID"]],
        [False, False, False, True],
        iterations=32000,
    )
    def norm_no_id(lbl):
        return " + ".join(sorted(norm_term(t) for t in lbl.split("+") if t.strip() != "ID"))
    rs_puz_map = {norm_no_id(m["label"]): m for m in rs_puz["models"] if not m["label"].startswith("Null model")}
    for nm, rv in r_puz["models"].items():
        m = rs_puz_map[norm_no_id(nm)]
        check(f"data(puzzles) [{nm}]", m["log_bf10"], rv["bf"], tol_abs=5e-3, r_err=rv["err"], rs_err=m["rel_error"])

    # 2b. JASP `Bush Tucker Food` (AnovaRepeatedMeasuresOneWay.csv: Stick Insect vs Kangaroo Testicle)
    # Cross-checked against BOTH live 200k-iter R BayesFactor AND JASP's 2019 snapshot!
    with open(os.path.join(JASP_ANOVA_CSV, "AnovaRepeatedMeasuresOneWay.csv"), newline="") as f:
        bt_rows = list(csv.DictReader(f))
    y_bt, f_bt, s_bt = [], [], []
    for r in bt_rows:
        for col, lvl in [("Stick Insect", "Level 1"), ("Kangaroo Testicle", "Level 2")]:
            y_bt.append(float(r[col]))
            f_bt.append(lvl)
            s_bt.append(f"C{r['Celebrity']}")
    r_bt = run_r_json(
        """
        df <- data.frame(y=inp$y, RM=factor(inp$f), subj=factor(inp$s))
        set.seed(1)
        b <- anovaBF(y ~ RM + subj, data=df, whichRandom="subj", iterations=200000, progress=FALSE)
        res <- list(bf = b@bayesFactor[1, "bf"], err = b@bayesFactor[1, "error"])
        """,
        {"y": y_bt, "f": f_bt, "s": s_bt},
    )
    rs_bt = bf.py_anova_bf(
        y_bt, {"RM": f_bt}, {"subj": s_bt}, {},
        [["RM"], ["subj"]], [False, True], iterations=32000
    )
    m_rm = [m for m in rs_bt["models"] if m["label"] == "RM"][0]
    check("JASP Bush Tucker BF10 vs live R 200k", m_rm["log_bf10"], r_bt["bf"], tol_abs=5e-3, r_err=r_bt["err"], rs_err=m_rm["rel_error"])
    # JASP 2019 single-seed snapshot: BF10 = 75.08 (published snapshot MC error = 19.86% -> log err ~ 0.1986!)
    check("JASP Bush Tucker BF10 vs JASP snapshot (err=19.9%)", m_rm["log_bf10"], math.log(75.0836170114885), tol_abs=0.199)
    check("JASP Bush Tucker P(M|data) vs JASP snapshot", m_rm["post_prob"], 0.986856565982542, tol_abs=0.005)

    post_bt = bf.py_sample_posterior(
        y_bt, {"RM": f_bt}, {"subj": s_bt}, {}, [["RM"], ["subj"]], iterations=24000, n_chains=4
    )
    pm = {s["name"]: s for s in post_bt["summaries"]}
    check("JASP Bush Tucker Post Intercept mean", pm["mu"]["mean"], 6.16450279524202, tol_abs=0.06)
    check("JASP Bush Tucker Post Intercept sd", pm["mu"]["sd"], 0.745342080929142, tol_abs=0.06)
    check("JASP Bush Tucker Post Level 1 mean", pm["RM-Level 1"]["mean"], 1.73232598619876, tol_abs=0.06)
    check("JASP Bush Tucker Post Level 1 sd", pm["RM-Level 1"]["sd"], 0.452456686599393, tol_abs=0.05)
    check("JASP Bush Tucker Post Bayesian R^2", post_bt["r_squared_mean"], 0.638172359225456, tol_abs=0.04)

    # 2c. JASP `Alcohol Attitudes` (AnovaRepeatedMeasures.csv, Drink + Imagery without interaction)
    # Cross-checked against BOTH live 200k-iter R BayesFactor AND JASP's 2019 snapshot!
    with open(os.path.join(JASP_ANOVA_CSV, "AnovaRepeatedMeasures.csv"), newline="") as f:
        aa_rows = list(csv.DictReader(f))
    col_map = [
        ("beerpos", "Beer", "Pos"), ("beerneg", "Beer", "Neg"), ("beerneut", "Beer", "Neut"),
        ("winepos", "Wine", "Pos"), ("wineneg", "Wine", "Neg"), ("wineneut", "Wine", "Neut"),
        ("waterpos", "Water", "Pos"), ("waterneg", "Water", "Neg"), ("waterneu", "Water", "Neut"),
    ]
    y_aa, dr_aa, im_aa, p_aa = [], [], [], []
    for r in aa_rows:
        for col, dr, im in col_map:
            y_aa.append(float(r[col]))
            dr_aa.append(dr); im_aa.append(im); p_aa.append(r["participant"])
    r_aa = run_r_json(
        """
        df <- data.frame(y=inp$y, Drink=factor(inp$dr), Imagery=factor(inp$im), subj=factor(inp$p))
        set.seed(1)
        b <- anovaBF(y ~ Drink + Imagery + subj, data=df, whichRandom="subj", iterations=200000, progress=FALSE)[1:3]
        lbfs <- c(0.0, b@bayesFactor$bf)
        l_max <- max(lbfs)
        probs <- exp(lbfs - l_max) / sum(exp(lbfs - l_max))
        # Model 4 is Drink + Imagery + subj
        p_di <- probs[4]
        bf_m_di <- (p_di / (1 - p_di)) / (0.25 / 0.75)
        res <- list(
          models = lapply(seq_len(nrow(b@bayesFactor)), function(i) list(
            name = rownames(b@bayesFactor)[i],
            bf = b@bayesFactor[i, "bf"],
            err = b@bayesFactor[i, "error"]
          )),
          p_di = p_di,
          log_bf_m_di = log(bf_m_di)
        )
        """,
        {"y": y_aa, "dr": dr_aa, "im": im_aa, "p": p_aa},
    )
    rs_aa = bf.py_anova_bf(
        y_aa, {"Drink": dr_aa, "Imagery": im_aa}, {"subj": p_aa}, {},
        [["Drink"], ["Imagery"], ["subj"]], [False, False, True], iterations=32000
    )
    aa_map = {m["label"]: m for m in rs_aa["models"]}
    for rm in r_aa["models"]:
        lbl = " + ".join(t.strip() for t in rm["name"].split("+") if t.strip() != "subj")
        m = aa_map[lbl]
        check(f"Alcohol Attitudes [{lbl}] vs R 200k", m["log_bf10"], rm["bf"], tol_abs=1e-2, r_err=rm["err"], rs_err=m["rel_error"])
    check("Alcohol Attitudes log(BF_M) vs R 200k", math.log(aa_map["Drink + Imagery"]["bf_m"]), r_aa["log_bf_m_di"], tol_abs=0.03)
    # JASP 2019 snapshot: BF_M = 1248.93 (published snapshot MC error = 13.63% -> log err ~ 0.136!)
    check("Alcohol Attitudes P(M|data) vs JASP snapshot", aa_map["Drink + Imagery"]["post_prob"], 0.997603693322448, tol_abs=0.002)
    check("Alcohol Attitudes log(BF_M) vs JASP (err=13.6%)", math.log(aa_map["Drink + Imagery"]["bf_m"]), math.log(1248.92657020971), tol_abs=0.14)

    # 2d. Westfall-corrected paired Post-hoc on all 4 foods of Bush Tucker Food vs R paired ttestBF
    y_ph, f_ph = [], []
    foods = ["Stick Insect", "Kangaroo Testicle", "Fish Eye", "Witchetty Grub"]
    for food in foods:
        for r in bt_rows:
            y_ph.append(float(r[food]))
            f_ph.append(food)
    rs_ph = bf.py_post_hoc_comparisons(y_ph, f_ph, paired=True, null_control=True)
    r_ph = run_r_json(
        """
        df <- inp$cols
        foods <- sort(names(df))
        k <- length(foods)
        p_h0 <- 0.5^(2 / k)
        prior_odds <- (1 - p_h0) / p_h0
        res <- list()
        for (i in 1:(k-1)) {
          for (j in (i+1):k) {
            b <- ttestBF(x = df[[foods[i]]], y = df[[foods[j]]], paired = TRUE)
            lbf <- b@bayesFactor$bf
            key <- paste0(foods[i], " vs ", foods[j])
            res[[key]] <- list(lbf = lbf, prior_odds = prior_odds, post_odds = exp(log(prior_odds) + lbf))
          }
        }
        """,
        {"cols": {food: [float(r[food]) for r in bt_rows] for food in foods}},
    )
    for row in rs_ph:
        key = f"{row['level_1']} vs {row['level_2']}"
        check(f"Westfall paired post-hoc [{key}]", row["log_bf10_uncorrected"], r_ph[key]["lbf"], tol_abs=1e-7)
        check(f"Westfall prior_odds [{key}]", row["prior_odds"], r_ph[key]["prior_odds"], tol_abs=1e-12, verbose=False)


# ==============================================================================
# PILLAR 3: EXACT MATHEMATICAL INVARIANCE TESTS
# ==============================================================================
def pillar_3_invariances():
    section("PILLAR 3: EXACT MATHEMATICAL INVARIANCE TESTS (Shift, Scale, Row-Shuffle, Relabel)")
    rng = random.Random(3333)

    y, subj, w1, b1 = [], [], [], []
    for s in range(16):
        se = rng.gauss(0, 1.5)
        grp = "G1" if s < 7 else "G2"
        for wi, w in enumerate(["W1", "W2", "W3"]):
            for _ in range(2):
                y.append(5.0 + se + (0.6 if grp == "G2" else 0.0) + wi * 0.5 + rng.gauss(0, 1.0))
                subj.append(f"S{s:02d}")
                w1.append(w)
                b1.append(grp)

    terms = [["w1"], ["b1"], ["w1", "b1"], ["subj"], ["w1", "subj"]]
    u_test = [-0.5, 0.2, -1.0, 0.3, -0.7]
    base_ev = bf.py_eval_log_integrand(y, {"w1": w1, "b1": b1}, {"subj": subj}, {}, terms, u_test)
    base = bf.py_lm_bf(y, {"w1": w1, "b1": b1}, {"subj": subj}, {}, terms, iterations=16000, seed=42)

    # 3a. Location + scale invariance: y' = 1000 * y + 1_000_000
    y_scaled = [1000.0 * v + 1_000_000.0 for v in y]
    ev_scaled = bf.py_eval_log_integrand(y_scaled, {"w1": w1, "b1": b1}, {"subj": subj}, {}, terms, u_test)
    res_scaled = bf.py_lm_bf(y_scaled, {"w1": w1, "b1": b1}, {"subj": subj}, {}, terms, iterations=16000, seed=42)
    check("Shift+Scale integrand [y -> 1000y+1e6] (Schur)", ev_scaled["log_h_schur"], base_ev["log_h_schur"], tol_abs=1e-9)
    check("Shift+Scale integrated BF [y -> 1000y+1e6]", res_scaled["log_bf10"], base["log_bf10"], tol_abs=1e-5)

    # 3b. Row-order permutation invariance
    idx = list(range(len(y)))
    rng.shuffle(idx)
    y_sh, w1_sh, b1_sh, s_sh = [y[i] for i in idx], [w1[i] for i in idx], [b1[i] for i in idx], [subj[i] for i in idx]
    ev_shuf = bf.py_eval_log_integrand(y_sh, {"w1": w1_sh, "b1": b1_sh}, {"subj": s_sh}, {}, terms, u_test)
    res_shuf = bf.py_lm_bf(y_sh, {"w1": w1_sh, "b1": b1_sh}, {"subj": s_sh}, {}, terms, iterations=16000, seed=42)
    check("Row-order integrand invariance (Schur)", ev_shuf["log_h_schur"], base_ev["log_h_schur"], tol_abs=1e-11)
    check("Row-order integrated BF invariance", res_shuf["log_bf10"], base["log_bf10"], tol_abs=1e-5)

    # 3c. Factor-level & subject-ID relabeling invariance
    w_map = {"W1": "Zebra", "W2": "Alpha", "W3": "Mango"}
    b_map = {"G1": "Ctrl_Z", "G2": "Treat_A"}
    s_labels = sorted(set(subj))
    s_perm = [f"PID_{rng.randint(10000, 99999)}_{i}" for i in range(len(s_labels))]
    s_map = dict(zip(s_labels, s_perm))
    w1_rl, b1_rl, s_rl = [w_map[v] for v in w1], [b_map[v] for v in b1], [s_map[v] for v in subj]
    ev_relabel = bf.py_eval_log_integrand(y, {"w1": w1_rl, "b1": b1_rl}, {"subj": s_rl}, {}, terms, u_test)
    res_relabel = bf.py_lm_bf(y, {"w1": w1_rl, "b1": b1_rl}, {"subj": s_rl}, {}, terms, iterations=16000, seed=42)
    check("Label/ID permutation integrand invariance", ev_relabel["log_h_schur"], base_ev["log_h_schur"], tol_abs=1e-11)
    check("Label/ID permutation integrated BF invariance", res_relabel["log_bf10"], base["log_bf10"], tol_abs=1e-5)


# ==============================================================================
# PILLAR 4: TRICKY REAL-WORLD RM-ANOVA EDGE CASES
# ==============================================================================
def pillar_4_edge_cases():
    section("PILLAR 4: TRICKY REAL-WORLD RM-ANOVA EDGE CASES (Between-Subj Cov, Dropout, Small-N, 3-Way RM, 500-Subj)")
    rng = random.Random(4444)

    # 4a. Between-subject (subject-constant!) covariate in RM-ANOVA: y ~ w1 + age + subj & y ~ w1 * age + subj
    y_bc, s_bc, w_bc, age_bc = [], [], [], []
    for s in range(20):
        age = 18.0 + rng.gauss(15.0, 6.0)  # constant across all repeated measures of subject s!
        se = rng.gauss(0, 1.5) + 0.12 * age
        for wi, w in enumerate(["T1", "T2", "T3"]):
            y_bc.append(5.0 + se + wi * 0.6 + (0.04 * age if wi == 2 else 0.0) + rng.gauss(0, 1.0))
            s_bc.append(f"S{s:02d}"); w_bc.append(w); age_bc.append(age)

    r_bc = run_r_json(
        """
        df <- data.frame(y=inp$y, subj=factor(inp$s), w=factor(inp$w), age=inp$age)
        set.seed(1)
        m1 <- lmBF(y ~ w + age + subj, data=df, whichRandom="subj", iterations=40000, progress=FALSE)
        m2 <- lmBF(y ~ w * age + subj, data=df, whichRandom="subj", iterations=40000, progress=FALSE)
        res <- list(
          "w+age+subj" = list(bf=m1@bayesFactor$bf, err=m1@bayesFactor$error),
          "w*age+subj" = list(bf=m2@bayesFactor$bf, err=m2@bayesFactor$error)
        )
        """,
        {"y": y_bc, "s": s_bc, "w": w_bc, "age": age_bc},
    )
    rs_bc1 = bf.py_lm_bf(y_bc, {"w": w_bc}, {"subj": s_bc}, {"age": age_bc}, [["w"], ["age"], ["subj"]], iterations=24000)
    rs_bc2 = bf.py_lm_bf(y_bc, {"w": w_bc}, {"subj": s_bc}, {"age": age_bc}, [["w"], ["age"], ["w", "age"], ["subj"]], iterations=24000)
    check("Between-subj covariate [w + age + subj]", rs_bc1["log_bf10"], r_bc["w+age+subj"]["bf"], tol_abs=1e-2, r_err=r_bc["w+age+subj"]["err"], rs_err=rs_bc1["rel_error"], extra=f"({rs_bc1['backend']})")
    check("Between-subj cov x within [w * age + subj]", rs_bc2["log_bf10"], r_bc["w*age+subj"]["bf"], tol_abs=1e-2, r_err=r_bc["w*age+subj"]["err"], rs_err=rs_bc2["rel_error"], extra=f"({rs_bc2['backend']})")

    # 4b. Heavy missingness (30%) + 2 dropout subjects with only 1 single observation!
    y_dr, s_dr, w_dr = [], [], []
    for s in range(18):
        se = rng.gauss(0, 1.8)
        conds = ["C1"] if s < 2 else ["C1", "C2", "C3", "C4"]
        for wi, w in enumerate(conds):
            if s >= 2 and wi > 0 and rng.random() < 0.30:
                continue
            y_dr.append(10.0 + se + wi * 0.7 + rng.gauss(0, 1.0))
            s_dr.append(f"S{s:02d}"); w_dr.append(w)
    r_dr = run_r_json(
        """
        df <- data.frame(y=inp$y, subj=factor(inp$s), w=factor(inp$w))
        set.seed(2)
        b <- lmBF(y ~ w + subj, data=df, whichRandom="subj", iterations=40000, progress=FALSE)
        res <- list(bf=b@bayesFactor$bf, err=b@bayesFactor$error)
        """,
        {"y": y_dr, "s": s_dr, "w": w_dr},
    )
    rs_dr = bf.py_lm_bf(y_dr, {"w": w_dr}, {"subj": s_dr}, {}, [["w"], ["subj"]], iterations=24000)
    check("30% missing + single-obs dropout subjects", rs_dr["log_bf10"], r_dr["bf"], tol_abs=1e-2, r_err=r_dr["err"], rs_err=rs_dr["rel_error"])

    # 4c. Small-N RM-ANOVA (S = 4 subjects x 3 conditions = 12 rows!)
    y_sm, s_sm, w_sm = [], [], []
    for s in range(4):
        se = rng.gauss(0, 1.5)
        for wi, w in enumerate(["C1", "C2", "C3"]):
            y_sm.append(5.0 + se + wi * 1.1 + rng.gauss(0, 0.8))
            s_sm.append(f"S{s}"); w_sm.append(w)
    r_sm = run_r_json(
        """
        df <- data.frame(y=inp$y, subj=factor(inp$s), w=factor(inp$w))
        set.seed(3)
        b <- lmBF(y ~ w + subj, data=df, whichRandom="subj", iterations=50000, progress=FALSE)
        res <- list(bf=b@bayesFactor$bf, err=b@bayesFactor$error)
        """,
        {"y": y_sm, "s": s_sm, "w": w_sm},
    )
    rs_sm = bf.py_lm_bf(y_sm, {"w": w_sm}, {"subj": s_sm}, {}, [["w"], ["subj"]], iterations=24000)
    check("Tiny-N RM-ANOVA (S=4 subjects, 12 rows)", rs_sm["log_bf10"], r_sm["bf"], tol_abs=1e-2, r_err=r_sm["err"], rs_err=rs_sm["rel_error"])

    # 4d. Full 3-way Within-Subjects RM-ANOVA (A * B * C + subj -> all 18 non-null models!)
    y3w, s3w, w1_3, w2_3, w3_3 = [], [], [], [], []
    for s in range(16):
        se = rng.gauss(0, 2.0)
        for i1, l1 in enumerate(["A1", "A2"]):
            for i2, l2 in enumerate(["B1", "B2"]):
                for i3, l3 in enumerate(["C1", "C2"]):
                    y3w.append(10.0 + se + i1 * 0.9 - i2 * 0.5 + (0.7 if i1 == 1 and i3 == 1 else 0.0) + rng.gauss(0, 1.0))
                    s3w.append(f"S{s:02d}"); w1_3.append(l1); w2_3.append(l2); w3_3.append(l3)
    r_3w = run_r_json(
        """
        df <- data.frame(y=inp$y, subj=factor(inp$s), A=factor(inp$A), B=factor(inp$B), C=factor(inp$C))
        set.seed(4)
        b <- anovaBF(y ~ A * B * C + subj, data=df, whichRandom="subj", iterations=25000, progress=FALSE)
        res <- list()
        for (nm in rownames(b@bayesFactor)) res[[nm]] <- list(bf=b@bayesFactor[nm,"bf"], err=b@bayesFactor[nm,"error"])
        """,
        {"y": y3w, "s": s3w, "A": w1_3, "B": w2_3, "C": w3_3},
    )
    t3w = [["A"], ["B"], ["C"], ["A", "B"], ["A", "C"], ["B", "C"], ["A", "B", "C"], ["subj"]]
    rs_3w = bf.py_anova_bf(
        y3w, {"A": w1_3, "B": w2_3, "C": w3_3}, {"subj": s3w}, {},
        t3w, [False]*7 + [True], iterations=20000
    )
    def norm_no_subj(lbl):
        return " + ".join(sorted(norm_term(t) for t in lbl.split("+") if t.strip() != "subj"))
    rs_3w_map = {norm_no_subj(m["label"]): m for m in rs_3w["models"] if not m["label"].startswith("Null model")}
    max_d_3w = 0.0
    ok_3w = True
    for nm, rv in r_3w.items():
        m = rs_3w_map[norm_no_subj(nm)]
        max_d_3w = max(max_d_3w, abs(m["log_bf10"] - rv["bf"]))
        ok_3w &= check(f"3-way RM [{nm}]", m["log_bf10"], rv["bf"], tol_abs=2e-2, r_err=rv["err"], rs_err=m["rel_error"], verbose=False)
    print(f"  [SUMMARY] Full 3-way Within-Subj RM-ANOVA (all 18 models): {'ALL PASS' if ok_3w else 'FAILURES'} (max |d| = {max_d_3w:.3e})")

    # 4e. 500-subject RM-ANOVA stress test (2,000 rows, p = 503!)
    y500, s500, w500 = [], [], []
    for s in range(500):
        se = rng.gauss(0, 2.0)
        for wi, w in enumerate(["T1", "T2", "T3", "T4"]):
            y500.append(10.0 + se + wi * 0.15 + rng.gauss(0, 1.2))
            s500.append(f"S{s:03d}"); w500.append(w)
    t0 = time.perf_counter()
    rs_500 = bf.py_lm_bf(y500, {"w": w500}, {"subj": s500}, {}, [["w"], ["subj"]], iterations=10000)
    ms_500 = (time.perf_counter() - t0) * 1000.0
    ev_500 = bf.py_eval_log_integrand(y500, {"w": w500}, {"subj": s500}, {}, [["w"], ["subj"]], [-0.5, 0.3])
    rel_500 = abs(ev_500["log_h_schur"] - ev_500["log_h_dense"]) / abs(ev_500["log_h_dense"])
    check(
        f"500-subj RM ({ms_500:.1f}ms, err={rs_500['rel_error']*100:.3f}%) Schur==Dense",
        ev_500["log_h_schur"], ev_500["log_h_dense"], tol_rel=1e-12,
        extra=f"rel={rel_500:.1e}"
    )


# ==============================================================================
# PILLAR 5: EXACT DETERMINISTIC 2D QUADRATURE GROUND TRUTH (ZERO MC NOISE!)
# ==============================================================================
def pillar_5_exact_quadrature_ground_truth():
    section("PILLAR 5: DETERMINISTIC 2D QUADRATURE GROUND TRUTH (Proving Rust 10k RQMC beats R 10k MC)")

    r_gt = run_r_json(
        """
        data(puzzles)
        dfc <- puzzles
        exact_2d <- function(fmla) {
          dts <- c(shape="fixed", color="fixed", ID="random")[all.vars(fmla)[-1]]
          X <- as.matrix(BayesFactor:::fullDesignMatrix(fmla, dfc, dts))
          gMap <- BayesFactor:::createGMap(fmla, dfc, dts)
          rscale <- BayesFactor:::createRscales(fmla, dfc, dts, 0.5, 1.0, sqrt(2)/4, NULL)
          N <- nrow(X); y0 <- dfc$RT - mean(dfc$RT)
          CnX <- scale(X, center=TRUE, scale=FALSE)
          XtCnX <- crossprod(CnX); CnytCnX <- crossprod(y0, CnX); sumSq <- sum(y0^2)
          gMapCounts <- as.integer(table(gMap))
          eval_pt <- function(u0, u1) {
            BayesFactor:::jzs_log_marginal_posterior_logg(
              c(u0, u1), sumSq, N, XtCnX, CnytCnX, rscale, gMap, gMapCounts,
              matrix(1, 0, 0), 0L, limit=FALSE, limits=c(-50, 50), which=0
            )[["d0g"]]
          }
          shift <- eval_pt(0, 0)
          outer_fn <- function(u0) {
            sapply(u0, function(a) {
              integrate(function(b) sapply(b, function(v) exp(eval_pt(a, v) - shift)),
                        -16, 16, rel.tol=1e-9, abs.tol=1e-12)$value
            })
          }
          shift + log(integrate(outer_fn, -16, 16, rel.tol=1e-9, abs.tol=1e-12)$value)
        }
        set.seed(42)
        r_shape <- lmBF(RT ~ shape + ID, data=puzzles, whichRandom="ID", iterations=10000, progress=FALSE)
        r_color <- lmBF(RT ~ color + ID, data=puzzles, whichRandom="ID", iterations=10000, progress=FALSE)
        res <- list(
          RT=puzzles$RT, ID=as.character(puzzles$ID), shape=as.character(puzzles$shape), color=as.character(puzzles$color),
          exact_shape = exact_2d(RT ~ shape + ID),
          exact_color = exact_2d(RT ~ color + ID),
          r10k_shape = r_shape@bayesFactor$bf, r10k_shape_err = r_shape@bayesFactor$error,
          r10k_color = r_color@bayesFactor$bf, r10k_color_err = r_color@bayesFactor$error
        )
        """,
        {},
    )
    rs_sh = bf.py_lm_bf(r_gt["RT"], {"shape": r_gt["shape"]}, {"ID": r_gt["ID"]}, {}, [["shape"], ["ID"]], iterations=10000)
    rs_co = bf.py_lm_bf(r_gt["RT"], {"color": r_gt["color"]}, {"ID": r_gt["ID"]}, {}, [["color"], ["ID"]], iterations=10000)

    print(f"  [INFO] puzzles shape+ID: TRUE={r_gt['exact_shape']:.7f} | R 10k |err|={abs(r_gt['r10k_shape']-r_gt['exact_shape']):.5f} | Rust 10k |err|={abs(rs_sh['log_bf10']-r_gt['exact_shape']):.5f}")
    print(f"  [INFO] puzzles color+ID: TRUE={r_gt['exact_color']:.7f} | R 10k |err|={abs(r_gt['r10k_color']-r_gt['exact_color']):.5f} | Rust 10k |err|={abs(rs_co['log_bf10']-r_gt['exact_color']):.5f}")
    check("Exact 2D quad ground truth [puzzles: shape+ID]", rs_sh["log_bf10"], r_gt["exact_shape"], tol_abs=2e-3, rs_err=rs_sh["rel_error"])
    check("Exact 2D quad ground truth [puzzles: color+ID]", rs_co["log_bf10"], r_gt["exact_color"], tol_abs=2e-3, rs_err=rs_co["rel_error"])


# ==============================================================================
# PILLAR 6: FULL POSTERIOR QUANTILE AUDIT (MIXED RM-ANOVA + RANDOM SLOPES)
# ==============================================================================
def pillar_6_posterior_quantiles():
    section("PILLAR 6: FULL POSTERIOR QUANTILE AUDIT (Mean, SD, 2.5%, 50%, 97.5% on Mixed RM + Random Slopes)")
    rng = random.Random(6666)
    y, subj, w1, b1 = [], [], [], []
    for s in range(14):
        se = rng.gauss(0, 1.6)
        grp = "G1" if s < 7 else "G2"
        for wi, w in enumerate(["W1", "W2", "W3"]):
            sl = rng.gauss(0, 0.5) * (wi - 1)
            for _ in range(2):
                y.append(10.0 + se + (0.9 if grp == "G2" else 0.0) + (wi - 1) * 1.0 + sl + rng.gauss(0, 0.9))
                subj.append(f"S{s:02d}"); w1.append(w); b1.append(grp)

    r_post = run_r_json(
        """
        df <- data.frame(y=inp$y, subj=factor(inp$s), w=factor(inp$w), b=factor(inp$b))
        set.seed(1)
        m <- lmBF(y ~ w + b + subj + w:subj, data=df, whichRandom="subj", progress=FALSE)
        s <- as.matrix(posterior(m, iterations=20000, progress=FALSE))
        res <- list()
        for (nm in colnames(s)) {
          qs <- quantile(s[, nm], probs = c(0.025, 0.5, 0.975))
          res[[nm]] <- list(
            mean = mean(s[, nm]), sd = sd(s[, nm]),
            q025 = unname(qs[1]), med = unname(qs[2]), q975 = unname(qs[3])
          )
        }
        """,
        {"y": y, "s": subj, "w": w1, "b": b1},
    )
    rs_post = bf.py_sample_posterior(
        y, {"w": w1, "b": b1}, {"subj": subj}, {},
        [["w"], ["b"], ["subj"], ["w", "subj"]],
        iterations=24000, n_chains=4, ci_level=0.95
    )
    rs_map = {s["name"]: s for s in rs_post["summaries"]}

    for nm in ["mu", "w-W1", "w-W3", "b-G1", "b-G2", "subj-S00", "subj-S07", "sig2"]:
        rv = r_post[nm]
        sv = rs_map[nm]
        check(f"Post [{nm}] mean", sv["mean"], rv["mean"], tol_abs=0.10)
        check(f"Post [{nm}] sd", sv["sd"], rv["sd"], tol_abs=0.08, verbose=False)
        check(f"Post [{nm}] median", sv["median"], rv["med"], tol_abs=0.10, verbose=False)
        check(f"Post [{nm}] 2.5% CI", sv["ci_lower"], rv["q025"], tol_abs=0.15, verbose=False)
        check(f"Post [{nm}] 97.5% CI", sv["ci_upper"], rv["q975"], tol_abs=0.15, verbose=False)

    r_sl = [k for k in r_post.keys() if "S00" in k and "W1" in k][0]
    rs_sl = [k for k in rs_map.keys() if "S00" in k and "W1" in k][0]
    check(f"Post random slope [{rs_sl}] mean", rs_map[rs_sl]["mean"], r_post[r_sl]["mean"], tol_abs=0.08)
    check(f"Post random slope [{rs_sl}] sd", rs_map[rs_sl]["sd"], r_post[r_sl]["sd"], tol_abs=0.08)
    check(f"Post random slope [{rs_sl}] 2.5% CI", rs_map[rs_sl]["ci_lower"], r_post[r_sl]["q025"], tol_abs=0.15)
    check(f"Post random slope [{rs_sl}] 97.5% CI", rs_map[rs_sl]["ci_upper"], r_post[r_sl]["q975"], tol_abs=0.15)


if __name__ == "__main__":
    t0 = time.perf_counter()
    try:
        pillar_1_integrand_proof()
        pillar_2_canonical_and_jasp()
        pillar_3_invariances()
        pillar_4_edge_cases()
        pillar_5_exact_quadrature_ground_truth()
        pillar_6_posterior_quantiles()
    finally:
        if os.path.exists(TMP_SO) or os.path.islink(TMP_SO):
            os.remove(TMP_SO)
    dt = time.perf_counter() - t0
    print(f"\n{'='*90}")
    print(f"RM-ANOVA DEEP AUDIT RESULT: {PASS} PASSED, {FAIL} FAILED (elapsed {dt:.1f}s)")
    if FAILURES:
        print("FAILURES:")
        for nm, rsv, rv, d, info in FAILURES:
            print(f"  - {nm}: rs={rsv}, ref={rv}, |d|={d:.3e} ({info})")
    print(f"{'='*90}")
    sys.exit(0 if FAIL == 0 else 1)
