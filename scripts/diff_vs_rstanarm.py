#!/usr/bin/env python3
"""
Differential accuracy verification: Rust `jaspbayes-rs` vs live R `rstanarm` + `loo` + `emmeans`.

Compares posterior means, posterior SDs, `VarCorr` SDs & correlations, `WAIC`, `PSIS-LOO`,
`emmeans` (link & response scale), pairwise contrasts, and `emtrends` across:
  D1. Hierarchical Gaussian BLMM (N=240, 3-level factor + continuous + random intercept)
  D2. Correlated random slopes BLMM: (1 + x | subj)
  D3. Uncorrelated random slopes BLMM: (1 + x || subj)
  D4. All non-Gaussian BGLMM families & non-canonical links supported by `rstanarm`:
      Gaussian(log), Bernoulli(logit/probit/cloglog), Binomial(logit), Poisson(log),
      NegativeBinomial(log), Gamma(log), InverseGaussian(log)
  D5. Real JASP LMM.csv crossed BLMM & Gamma(log) BGLMM (N=1,200)
"""

import csv
import json
import math
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "crates", "jaspbayes-py", "python"))
import jaspbayes_rs as jb

R_DIFF_SCRIPT = r'''
.libPaths(c("/tmp/r-bf-lib", .libPaths()))
suppressPackageStartupMessages({
  library(rstanarm)
  library(loo)
  library(emmeans)
})
options(mc.cores = 3L)

contr_bayes <- function(n, contrasts = TRUE, sparse = FALSE) {
  if (!contrasts) return(diag(if (is.numeric(n) && length(n) == 1) as.integer(n) else length(n)))
  k <- if (is.numeric(n) && length(n) == 1) as.integer(n) else length(n)
  C <- diag(k) - 1 / k
  eig <- eigen(C, symmetric = TRUE)
  eig$vectors[, 1:(k - 1), drop = FALSE]
}

args <- commandArgs(trailingOnly = TRUE)
tmpdir <- args[1]

emit <- function(case_name, key, val) {
  cat(sprintf("DIFF|%s|%s|%.10g\n", case_name, key, as.numeric(val)))
}

extract_common <- function(case_name, fit, has_aux = TRUE) {
  message(sprintf("  [R done] %s", case_name))
  mat <- as.matrix(fit)
  emit(case_name, "intercept_mean", mean(mat[, "(Intercept)"]))
  emit(case_name, "intercept_sd",   sd(mat[, "(Intercept)"]))
  if ("x" %in% colnames(mat)) {
    emit(case_name, "x_mean", mean(mat[, "x"]))
    emit(case_name, "x_sd",   sd(mat[, "x"]))
  }
  if (has_aux) {
    aux_candidates <- c("sigma", "shape", "reciprocal_dispersion", "lambda")
    aux_col <- intersect(aux_candidates, colnames(mat))
    if (length(aux_col) >= 1) {
      emit(case_name, "aux_mean", mean(mat[, aux_col[1]]))
      emit(case_name, "aux_sd",   sd(mat[, aux_col[1]]))
    }
  }
  # Posterior mean VarCorr SDs & correlations (matching JASP/rstanarm summary)
  vc <- VarCorr(fit)
  for (idx in seq_along(vc)) {
    g <- names(vc)[idx]
    sds <- attr(vc[[idx]], "stddev")
    for (nm in names(sds)) {
      emit(case_name, paste0("vc_sd_", g, "_", nm), sds[[nm]])
    }
    corr <- attr(vc[[idx]], "correlation")
    if (is.matrix(corr) && nrow(corr) >= 2) {
      emit(case_name, paste0("vc_corr_", g, "_12"), corr[1, 2])
    }
  }
  w <- suppressWarnings(waic(fit, cores = 1L))
  l <- suppressWarnings(loo(fit, cores = 1L))
  emit(case_name, "waic", w$estimates["waic", "Estimate"])
  emit(case_name, "looic", l$estimates["looic", "Estimate"])
  emit(case_name, "p_loo", l$estimates["p_loo", "Estimate"])
}

old_contr <- options(contrasts = c("contr_bayes", "contr.poly"))

# --- D1: Hierarchical BLMM (N=240) ---
df1 <- read.csv(file.path(tmpdir, "d1.csv"), stringsAsFactors = FALSE)
df1$cond <- factor(df1$cond)
df1$subj <- factor(df1$subj)
fit1 <- suppressWarnings(suppressMessages(
  stan_lmer(y ~ cond + x + (1 | subj), data = df1, chains = 3, iter = 1600, warmup = 800, adapt_delta = 0.90, seed = 101, refresh = 0)
))
extract_common("D1_BLMM", fit1, TRUE)
emm1 <- emmeans(fit1, ~ cond)
emm1_s <- summary(emm1, point.est = mean)
for (i in seq_len(nrow(emm1_s))) {
  emit("D1_BLMM", paste0("emm_", as.character(emm1_s$cond[i])), emm1_s$emmean[i])
}
# Exact posterior means of contrasts B-A and C-A
c1 <- summary(contrast(emm1, list("B-A" = c(-1, 1, 0), "C-A" = c(-1, 0, 1))), point.est = mean)
emit("D1_BLMM", "contrast_BA", c1$estimate[1])
emit("D1_BLMM", "contrast_CA", c1$estimate[2])
emt1 <- summary(emtrends(fit1, ~ cond, var = "x"), point.est = mean)
emit("D1_BLMM", "emtrend_A", emt1$x.trend[1])

# --- D2: Correlated random slopes (1 + x | subj) ---
df2 <- read.csv(file.path(tmpdir, "d2.csv"), stringsAsFactors = FALSE)
df2$subj <- factor(df2$subj)
fit2 <- suppressWarnings(suppressMessages(
  stan_lmer(y ~ x + (1 + x | subj), data = df2, chains = 3, iter = 1600, warmup = 800, adapt_delta = 0.92, seed = 102, refresh = 0)
))
extract_common("D2_CorrSlope", fit2, TRUE)

# --- D3: Uncorrelated random slopes (1 + x || subj) ---
fit3 <- suppressWarnings(suppressMessages(
  stan_lmer(y ~ x + (1 + x || subj), data = df2, chains = 3, iter = 1600, warmup = 800, adapt_delta = 0.92, seed = 103, refresh = 0)
))
extract_common("D3_UncorrSlope", fit3, TRUE)

# --- D4: Non-Gaussian BGLMM families ---
df4 <- read.csv(file.path(tmpdir, "d4.csv"), stringsAsFactors = FALSE)
df4$subj <- factor(df4$subj)

run_bglmm_r <- function(cname, fml, fam, has_aux, is_nb = FALSE) {
  fit <- suppressWarnings(suppressMessages(
    if (is_nb) {
      stan_glmer.nb(fml, data = df4, chains = 3, iter = 1800, warmup = 900, adapt_delta = 0.90, seed = 104, refresh = 0)
    } else {
      stan_glmer(fml, data = df4, family = fam, chains = 3, iter = 1800, warmup = 900, adapt_delta = 0.90, seed = 104, refresh = 0)
    }
  ))
  extract_common(cname, fit, has_aux)
}

run_bglmm_r("D4_GaussLog",   y_glog ~ x + (1 | subj),             gaussian("log"),          TRUE)
run_bglmm_r("D4_BernLogit",  y_bern ~ x + (1 | subj),             binomial("logit"),        FALSE)
run_bglmm_r("D4_BernProbit", y_bern ~ x + (1 | subj),             binomial("probit"),       FALSE)
run_bglmm_r("D4_BernCloglog",y_bern ~ x + (1 | subj),             binomial("cloglog"),      FALSE)
run_bglmm_r("D4_BinomLogit", cbind(y_bin, n_bin - y_bin) ~ x + (1 | subj), binomial("logit"), FALSE)
run_bglmm_r("D4_PoisLog",    y_pois ~ x + (1 | subj),             poisson("log"),           FALSE)
run_bglmm_r("D4_NegBinLog",  y_nb   ~ x + (1 | subj),             NULL,                     TRUE, is_nb = TRUE)
run_bglmm_r("D4_GammaLog",   y_gam  ~ x + (1 | subj),             Gamma("log"),             TRUE)
run_bglmm_r("D4_InvGaussLog",y_ig   ~ x + (1 | subj),             inverse.gaussian("log"),  TRUE)

# --- D5: Real JASP LMM.csv (N=1200) ---
df5 <- read.csv(file.path(tmpdir, "d5.csv"), stringsAsFactors = FALSE)
df5$id <- factor(df5$id)
df5$item <- factor(df5$item)
df5$stimulus <- factor(df5$stimulus)
df5$density <- factor(df5$density)

fit5a <- suppressWarnings(suppressMessages(
  stan_lmer(log_rt ~ stimulus * density + (1 + stimulus | id) + (1 | item),
            data = df5, chains = 3, iter = 1600, warmup = 800, adapt_delta = 0.92, seed = 105, refresh = 0)
))
extract_common("D5_LMM_Crossed", fit5a, TRUE)
grid5a <- expand.grid(stimulus = levels(df5$stimulus), density = levels(df5$density))
lp5a <- posterior_linpred(fit5a, newdata = grid5a, re.form = NA)
for (i in seq_len(nrow(grid5a))) {
  emit("D5_LMM_Crossed", paste0("emm_", grid5a$stimulus[i], "_", grid5a$density[i]), mean(lp5a[, i]))
}

fit5b <- suppressWarnings(suppressMessages(
  stan_glmer(rt ~ stimulus + density + (1 | id), family = Gamma("log"),
             data = df5, chains = 3, iter = 1600, warmup = 800, adapt_delta = 0.90, seed = 106, refresh = 0)
))
extract_common("D5_LMM_Gamma", fit5b, TRUE)
emm5b <- summary(emmeans(fit5b, ~ stimulus, type = "response"), point.est = mean)
for (i in seq_len(nrow(emm5b))) {
  emit("D5_LMM_Gamma", paste0("emm_resp_", emm5b$stimulus[i]), emm5b$response[i])
}

options(old_contr)
'''

passed = 0
failed = 0


def check_diff(label, rust_val, r_val, tol, scale_label=""):
    global passed, failed
    diff = abs(rust_val - r_val)
    ok = math.isfinite(rust_val) and math.isfinite(r_val) and diff <= tol
    status = "PASS" if ok else "FAIL"
    if ok:
        passed += 1
    else:
        failed += 1
    extra = f" ({scale_label})" if scale_label else ""
    print(f"  [{status}] {label:<44s} Rust={rust_val:9.4f}  R={r_val:9.4f}  |diff|={diff:7.4f} <= {tol:.4f}{extra}")


def build_all_data(tmpdir):
    # D1: N=240 BLMM
    rng = random.Random(2026)
    rows_d1 = []
    cond_eff = {"A": -2.5, "B": 0.5, "C": 2.0}
    for s in range(20):
        u_s = rng.gauss(0.0, 1.8)
        for _ in range(4):
            for c in ["A", "B", "C"]:
                x = rng.gauss(0.0, 1.0)
                y = 12.0 + cond_eff[c] + 1.6 * x + u_s + rng.gauss(0.0, 0.9)
                rows_d1.append({"subj": f"S{s:02d}", "cond": c, "x": x, "y": y})
    with open(os.path.join(tmpdir, "d1.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["subj", "cond", "x", "y"])
        w.writeheader()
        w.writerows(rows_d1)

    # D2 & D3: N=600 Correlated / Uncorrelated slope
    rng2 = random.Random(77)
    rows_d2 = []
    for s in range(30):
        z0, z1 = rng2.gauss(0.0, 1.0), rng2.gauss(0.0, 1.0)
        b0 = 1.5 * z0
        b1 = 0.8 * (0.6 * z0 + 0.8 * z1)
        for _ in range(20):
            x = rng2.gauss(0.0, 1.0)
            y = 5.0 + 1.2 * x + b0 + b1 * x + rng2.gauss(0.0, 1.0)
            rows_d2.append({"subj": f"S{s:02d}", "x": x, "y": y})
    with open(os.path.join(tmpdir, "d2.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["subj", "x", "y"])
        w.writeheader()
        w.writerows(rows_d2)

    # D4: N=200 BGLMM dataset across all families
    rng4 = random.Random(314)
    rows_d4 = []
    for s in range(20):
        u_s = rng4.gauss(0.0, 0.55)
        for _ in range(10):
            x = rng4.gauss(0.0, 1.0)
            # Gaussian(log)
            y_glog = max(0.05, math.exp(0.7 + 0.45 * x + 0.3 * u_s) + rng4.gauss(0.0, 0.25))
            # Bernoulli
            p_b = 1.0 / (1.0 + math.exp(-(0.1 + 1.1 * x + u_s)))
            y_bern = 1 if rng4.random() < p_b else 0
            # Binomial(n=12)
            p_bin = 1.0 / (1.0 + math.exp(-(-0.2 + 0.8 * x + u_s)))
            y_bin = sum(1 for _ in range(12) if rng4.random() < p_bin)
            # Poisson
            lam_p = math.exp(0.9 + 0.55 * x + u_s)
            L, k, p = math.exp(-lam_p), 0, 1.0
            while p > L:
                k += 1
                p *= rng4.random()
            y_pois = k - 1
            # Negative Binomial (shape=4)
            mu_nb = math.exp(1.0 + 0.5 * x + u_s)
            lam_nb = rng4.gammavariate(4.0, mu_nb / 4.0)
            L, k, p = math.exp(-min(lam_nb, 40.0)), 0, 1.0
            while p > L:
                k += 1
                p *= rng4.random()
            y_nb = k - 1
            # Gamma (shape=6)
            mu_g = math.exp(0.9 + 0.45 * x + u_s)
            y_gam = rng4.gammavariate(6.0, mu_g / 6.0)
            # Inverse Gaussian (lambda=10)
            mu_ig = math.exp(0.8 + 0.45 * x + u_s)
            v = rng4.gauss(0.0, 1.0)
            y2 = v * v
            lam_ig = 10.0
            x1 = mu_ig + (mu_ig * mu_ig * y2) / (2 * lam_ig) - (mu_ig / (2 * lam_ig)) * math.sqrt(4 * mu_ig * lam_ig * y2 + mu_ig * mu_ig * y2 * y2)
            y_ig = x1 if rng4.random() <= mu_ig / (mu_ig + x1) else mu_ig * mu_ig / x1
            rows_d4.append({
                "subj": f"S{s:02d}", "x": x, "y_glog": y_glog,
                "y_bern": y_bern, "y_bin": y_bin, "n_bin": 12,
                "y_pois": y_pois, "y_nb": y_nb, "y_gam": y_gam, "y_ig": y_ig,
            })
    with open(os.path.join(tmpdir, "d4.csv"), "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["subj", "x", "y_glog", "y_bern", "y_bin", "n_bin", "y_pois", "y_nb", "y_gam", "y_ig"]
        )
        w.writeheader()
        w.writerows(rows_d4)

    # D5: Real JASP LMM.csv (N=1200)
    lmm_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "Official", "jaspMixedModels", "tests", "testthat", "LMM.csv"
    )
    with open(lmm_path, newline="") as f:
        rows_all = list(csv.DictReader(f))
    sub = [r for r in rows_all if r["task"] == "naming"][:1200]
    with open(os.path.join(tmpdir, "d5.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "item", "stimulus", "density", "rt", "log_rt"])
        w.writeheader()
        for r in sub:
            w.writerow({
                "id": r["id"], "item": r["item"], "stimulus": r["stimulus"],
                "density": r["density"], "rt": float(r["rt"]), "log_rt": float(r["log_rt"]),
            })
    return rows_d1, rows_d2, rows_d4, sub


def main():
    with tempfile.TemporaryDirectory() as tmpdir:
        rows_d1, rows_d2, rows_d4, sub_d5 = build_all_data(tmpdir)

        # 1. Run R rstanarm reference suite (cached in /tmp/rstanarm_diff_ref.json unless --refresh)
        cache_path = "/tmp/rstanarm_diff_ref.json"
        if os.path.exists(cache_path) and "--refresh" not in sys.argv:
            print(f"=== Loading cached live R `rstanarm` reference from {cache_path} (pass --refresh to re-run) ===")
            with open(cache_path) as f:
                ref = json.load(f)
        else:
            print("=== Running live R `rstanarm` + `loo` + `emmeans` reference suite ===")
            r_script = os.path.join(tmpdir, "diff.R")
            with open(r_script, "w") as f:
                f.write(R_DIFF_SCRIPT)
            proc = subprocess.Popen(["Rscript", r_script, tmpdir], stdout=subprocess.PIPE, stderr=None, text=True)
            stdout_lines = []
            for line in proc.stdout:
                stdout_lines.append(line.rstrip("\n"))
            proc.wait()
            if proc.returncode != 0:
                sys.exit(1)

            ref = {}
            for line in stdout_lines:
                if line.startswith("DIFF|"):
                    _, cname, k, v = line.split("|")
                    ref.setdefault(cname, {})[k] = float(v)
            with open(cache_path, "w") as f:
                json.dump(ref, f, indent=2)

        # 2. Run Rust jaspbayes-rs & compare!
        print("\n=== D1. Hierarchical BLMM (N=240): Fixed, Stanova/Emmeans, Contrasts, Emtrends, VarCorr, WAIC/LOO ===")
        fit1 = jb.fit_blmm(
            y=[r["y"] for r in rows_d1],
            fixed_factors={"cond": [r["cond"] for r in rows_d1]},
            covariates={"x": [r["x"] for r in rows_d1]},
            random_factors={"subj": [r["subj"] for r in rows_d1]},
            fixed_terms=["cond", "x"],
            random_effects=["subj"],
            chains=3, iter=1600, warmup=800, adapt_delta=0.90, seed=101,
        )
        r1 = ref["D1_BLMM"]
        fe1 = {row["name"]: row for row in fit1.fixed_effects}
        check_diff("D1 intercept mean", fe1["(Intercept)"]["mean"], r1["intercept_mean"], 0.25 * r1["intercept_sd"])
        check_diff("D1 intercept SD", fe1["(Intercept)"]["sd"], r1["intercept_sd"], 0.15 * r1["intercept_sd"])
        check_diff("D1 slope x mean", fe1["x"]["mean"], r1["x_mean"], 0.25 * r1["x_sd"])
        check_diff("D1 slope x SD", fe1["x"]["sd"], r1["x_sd"], 0.15 * r1["x_sd"])
        check_diff("D1 sigma mean", fit1.aux_summary["mean"], r1["aux_mean"], 0.25 * r1["aux_sd"])
        check_diff("D1 VarCorr SD(subj)", fit1.var_corr[0]["std_devs"][0], r1["vc_sd_subj_(Intercept)"], 0.15 * r1["vc_sd_subj_(Intercept)"])
        check_diff("D1 WAIC", fit1.fit_stats["waic"], r1["waic"], 2.0)
        check_diff("D1 PSIS-LOO (looic)", fit1.fit_stats["looic"], r1["looic"], 2.0)
        check_diff("D1 p_loo", fit1.fit_stats["p_loo"], r1["p_loo"], 1.5)

        emm1 = fit1.emmeans(["cond"])
        emm1_map = {tuple(sorted(row["cell"].items())): row["mean"] for row in emm1.rows}
        for c in ["A", "B", "C"]:
            check_diff(f"D1 emmeans(cond={c})", emm1_map[(("cond", c),)], r1[f"emm_{c}"], 0.25 * r1["intercept_sd"])
        c1 = emm1.contrasts([("B-A", [-1.0, 1.0, 0.0]), ("C-A", [-1.0, 0.0, 1.0])])
        check_diff("D1 contrast B-A", c1[0]["mean"], r1["contrast_BA"], 0.06)
        check_diff("D1 contrast C-A", c1[1]["mean"], r1["contrast_CA"], 0.06)
        emt1 = fit1.emtrends("x", ["cond"])
        check_diff("D1 emtrends(x | cond=A)", emt1.rows[0]["mean"], r1["emtrend_A"], 0.25 * r1["x_sd"])

        print("\n=== D2. Correlated Random Slope BLMM: (1 + x | subj) ===")
        fit2 = jb.fit_blmm(
            y=[r["y"] for r in rows_d2],
            covariates={"x": [r["x"] for r in rows_d2]},
            random_factors={"subj": [r["subj"] for r in rows_d2]},
            fixed_terms=["x"],
            random_effects=[{"group_var": "subj", "include_intercept": True, "slope_terms": ["x"], "correlated": True}],
            chains=3, iter=1600, warmup=800, adapt_delta=0.92, seed=102,
        )
        r2 = ref["D2_CorrSlope"]
        fe2 = {row["name"]: row for row in fit2.fixed_effects}
        check_diff("D2 intercept mean", fe2["(Intercept)"]["mean"], r2["intercept_mean"], 0.25 * r2["intercept_sd"])
        check_diff("D2 slope x mean", fe2["x"]["mean"], r2["x_mean"], 0.25 * r2["x_sd"])
        check_diff("D2 sigma mean", fit2.aux_summary["mean"], r2["aux_mean"], 0.25 * r2["aux_sd"])
        check_diff("D2 VarCorr SD(Intercept)", fit2.var_corr[0]["std_devs"][0], r2["vc_sd_subj_(Intercept)"], 0.15 * r2["vc_sd_subj_(Intercept)"])
        check_diff("D2 VarCorr SD(x)", fit2.var_corr[0]["std_devs"][1], r2["vc_sd_subj_x"], 0.15 * r2["vc_sd_subj_x"])
        check_diff("D2 VarCorr Corr(Int, x)", fit2.var_corr[0]["correlations"][0][1], r2["vc_corr_subj_12"], 0.12)
        check_diff("D2 PSIS-LOO", fit2.fit_stats["looic"], r2["looic"], 2.5)

        print("\n=== D3. Uncorrelated Random Slope BLMM: (1 + x || subj) ===")
        fit3 = jb.fit_blmm(
            y=[r["y"] for r in rows_d2],
            covariates={"x": [r["x"] for r in rows_d2]},
            random_factors={"subj": [r["subj"] for r in rows_d2]},
            fixed_terms=["x"],
            random_effects=[{"group_var": "subj", "include_intercept": True, "slope_terms": ["x"], "correlated": False}],
            chains=3, iter=1600, warmup=800, adapt_delta=0.92, seed=103,
        )
        r3 = ref["D3_UncorrSlope"]
        fe3 = {row["name"]: row for row in fit3.fixed_effects}
        check_diff("D3 intercept mean", fe3["(Intercept)"]["mean"], r3["intercept_mean"], 0.25 * r3["intercept_sd"])
        check_diff("D3 slope x mean", fe3["x"]["mean"], r3["x_mean"], 0.25 * r3["x_sd"])
        check_diff("D3 sigma mean", fit3.aux_summary["mean"], r3["aux_mean"], 0.25 * r3["aux_sd"])
        check_diff("D3 VarCorr SD(Intercept)", fit3.var_corr[0]["std_devs"][0], r3["vc_sd_subj_(Intercept)"], 0.15 * r3["vc_sd_subj_(Intercept)"])
        if "vc_sd_subj_x" in r3:
            check_diff("D3 VarCorr SD(x)", fit3.var_corr[0]["std_devs"][1], r3["vc_sd_subj_x"], 0.15 * r3["vc_sd_subj_x"])
        check_diff("D3 PSIS-LOO", fit3.fit_stats["looic"], r3["looic"], 2.5)

        print("\n=== D4. All Non-Gaussian BGLMM Families + Non-Canonical Links vs `rstanarm::stan_glmer` ===")
        x4 = [r["x"] for r in rows_d4]
        s4 = [r["subj"] for r in rows_d4]
        fam_specs = [
            ("D4_GaussLog",    "gaussian",         "log",     "y_glog", None,  True),
            ("D4_BernLogit",   "bernoulli",        "logit",   "y_bern", None,  False),
            ("D4_BernProbit",  "bernoulli",        "probit",  "y_bern", None,  False),
            ("D4_BernCloglog", "bernoulli",        "cloglog", "y_bern", None,  False),
            ("D4_BinomLogit",  "binomial",         "logit",   "y_bin",  "n_bin", False),
            ("D4_PoisLog",     "poisson",          "log",     "y_pois", None,  False),
            ("D4_NegBinLog",   "negativeBinomial", "log",     "y_nb",   None,  True),
            ("D4_GammaLog",    "gamma",            "log",     "y_gam",  None,  True),
            ("D4_InvGaussLog", "inverseGaussian",  "log",     "y_ig",   None,  True),
        ]
        for cname, fam, link, ycol, tcol, has_aux in fam_specs:
            covs = {"x": x4}
            if tcol:
                covs[tcol] = [float(r[tcol]) for r in rows_d4]
            fit = jb.fit_bglmm(
                y=[float(r[ycol]) for r in rows_d4],
                family=fam, link=link,
                trials_col=tcol,
                covariates=covs,
                random_factors={"subj": s4},
                fixed_terms=["x"],
                random_effects=["subj"],
                chains=3, iter=1800, warmup=900, adapt_delta=0.90, seed=104,
            )
            rr = ref[cname]
            fe = {row["name"]: row for row in fit.fixed_effects}
            check_diff(f"{cname} intercept", fe["(Intercept)"]["mean"], rr["intercept_mean"], max(0.05, 0.30 * rr["intercept_sd"]))
            check_diff(f"{cname} slope x", fe["x"]["mean"], rr["x_mean"], max(0.04, 0.30 * rr["x_sd"]))
            if has_aux:
                check_diff(f"{cname} aux", fit.aux_summary["mean"], rr["aux_mean"], max(0.05, 0.35 * rr["aux_sd"]))
            check_diff(f"{cname} VarCorr SD", fit.var_corr[0]["std_devs"][0], rr["vc_sd_subj_(Intercept)"], max(0.08, 0.25 * rr["vc_sd_subj_(Intercept)"]))
            check_diff(f"{cname} PSIS-LOO", fit.fit_stats["looic"], rr["looic"], 3.0)

        print("\n=== D5. Real JASP LMM.csv (N=1,200): Crossed BLMM & Gamma(log) BGLMM ===")
        ids = [r["id"] for r in sub_d5]
        items = [r["item"] for r in sub_d5]
        stim = [r["stimulus"] for r in sub_d5]
        dens = [r["density"] for r in sub_d5]
        rt = [float(r["rt"]) for r in sub_d5]
        log_rt = [float(r["log_rt"]) for r in sub_d5]

        fit5a = jb.fit_blmm(
            y=log_rt,
            fixed_factors={"stimulus": stim, "density": dens},
            random_factors={"id": ids, "item": items},
            fixed_terms=["stimulus", "density", "stimulus:density"],
            random_effects=[
                {"group_var": "id", "include_intercept": True, "slope_terms": ["stimulus"], "correlated": True},
                {"group_var": "item", "include_intercept": True, "slope_terms": [], "correlated": True},
            ],
            chains=3, iter=1600, warmup=800, adapt_delta=0.92, seed=105,
        )
        r5a = ref["D5_LMM_Crossed"]
        check_diff("D5a sigma", fit5a.aux_summary["mean"], r5a["aux_mean"], 0.015)
        vc_map = {v["group_var"]: v for v in fit5a.var_corr}
        check_diff("D5a VarCorr id SD(Int)", vc_map["id"]["std_devs"][0], r5a["vc_sd_id_(Intercept)"], 0.08)
        check_diff("D5a VarCorr item SD(Int)", vc_map["item"]["std_devs"][0], r5a["vc_sd_item_(Intercept)"], 0.02)
        check_diff("D5a PSIS-LOO", fit5a.fit_stats["looic"], r5a["looic"], 5.0)
        emm5a = fit5a.emmeans(["stimulus", "density"])
        emm5a_map = {tuple(sorted(row["cell"].items())): row["mean"] for row in emm5a.rows}
        for st in ["nonword", "word"]:
            for dn in ["high", "low"]:
                check_diff(f"D5a emm({st},{dn})", emm5a_map[(("density", dn), ("stimulus", st))], r5a[f"emm_{st}_{dn}"], 0.06)

        fit5b = jb.fit_bglmm(
            y=rt, family="gamma", link="log",
            fixed_factors={"stimulus": stim, "density": dens},
            random_factors={"id": ids},
            fixed_terms=["stimulus", "density"],
            random_effects=["id"],
            chains=3, iter=1600, warmup=800, adapt_delta=0.90, seed=106,
        )
        r5b = ref["D5_LMM_Gamma"]
        check_diff("D5b Gamma shape (aux)", fit5b.aux_summary["mean"], r5b["aux_mean"], 0.35 * r5b["aux_sd"])
        check_diff("D5b VarCorr id SD", fit5b.var_corr[0]["std_devs"][0], r5b["vc_sd_id_(Intercept)"], 0.08)
        check_diff("D5b PSIS-LOO", fit5b.fit_stats["looic"], r5b["looic"], 3.0)
        emm5b = fit5b.emmeans(["stimulus"], response_scale=True)
        emm5b_map = {tuple(sorted(row["cell"].items())): row["mean"] for row in emm5b.rows}
        for st in ["nonword", "word"]:
            check_diff(f"D5b emm_resp({st})", emm5b_map[(("stimulus", st),)], r5b[f"emm_resp_{st}"], 0.08)

        print(f"\n============================================================")
        print(f"RSTANARM DIFFERENTIAL VERIFICATION: {passed} PASSED, {failed} FAILED")
        print(f"============================================================")
        sys.exit(1 if failed > 0 else 0)


if __name__ == "__main__":
    main()
