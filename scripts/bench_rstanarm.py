#!/usr/bin/env python3
"""
Head-to-head performance benchmark: Rust `jaspbayes-rs` (`nuts-rs`) vs live R `rstanarm` (Stan C++).

Measures apples-to-apples wall-clock time (excluding R startup/library load), divergences,
max Rhat, min bulk ESS, and ESS/sec across 6 workloads:
  B1. Hierarchical BLMM (N=240, 20 subj, 3-level factor + continuous)
  B2. Correlated random slopes BLMM (N=600, 30 subj, (1 + x | subj))
  B3. Real JASP LMM.csv crossed BLMM (N=1,200, 565 items + 5 subj corr slope, ~580 params)
  B4. Real JASP LMM.csv Gamma(log) BGLMM (N=1,200)
  B5. Real JASP LMM.csv Bernoulli(logit) BGLMM (N=1,200)
  B6. Full JASP LMM.csv BLMM (N=12,960, 45 subj, corr slope)
"""

import csv
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "crates", "jaspbayes-py", "python"))
import jaspbayes_rs as jb

R_BENCH_SCRIPT = r'''
.libPaths(c("/tmp/r-bf-lib", .libPaths()))
suppressPackageStartupMessages({
  library(rstanarm)
  library(loo)
  library(posterior)
})
options(mc.cores = 3L)

contr_bayes <- function(n, contrasts = TRUE, sparse = FALSE) {
  if (!contrasts) return(diag(if (is.numeric(n) && length(n) == 1) as.integer(n) else length(n)))
  # Exact orthonormal sum-to-zero contrasts (Rouder et al. 2012 / stanova::contr.bayes)
  k <- if (is.numeric(n) && length(n) == 1) as.integer(n) else length(n)
  C <- diag(k) - 1 / k
  eig <- eigen(C, symmetric = TRUE)
  Q <- eig$vectors[, 1:(k - 1), drop = FALSE]
  Q
}

args <- commandArgs(trailingOnly = TRUE)
spec_path <- args[1]
out_path  <- args[2]

read_lines_json <- function(p) {
  # Simple CSV-driven runner without jsonlite dependency
  read.csv(p, stringsAsFactors = FALSE)
}

run_case <- function(name, df, formula_str, family_expr, chains, iter, warmup, adapt_delta, seed) {
  # Set factor contrasts to contr_bayes for every non-grouping factor in fixed effects
  for (nm in names(df)) {
    if (is.character(df[[nm]])) {
      df[[nm]] <- factor(df[[nm]])
    }
  }
  old_contr <- options(contrasts = c("contr_bayes", "contr.poly"))
  on.exit(options(old_contr), add = TRUE)

  fml <- as.formula(formula_str)
  t0 <- proc.time()[["elapsed"]]
  fit <- suppressWarnings(suppressMessages(
    if (is.null(family_expr)) {
      stan_lmer(
        fml, data = df,
        chains = chains, iter = iter, warmup = warmup,
        adapt_delta = adapt_delta, seed = seed, refresh = 0
      )
    } else {
      stan_glmer(
        fml, data = df, family = family_expr,
        chains = chains, iter = iter, warmup = warmup,
        adapt_delta = adapt_delta, seed = seed, refresh = 0
      )
    }
  ))
  t_fit <- proc.time()[["elapsed"]] - t0

  t1 <- proc.time()[["elapsed"]]
  loo_res <- suppressWarnings(loo(fit))
  t_loo <- proc.time()[["elapsed"]] - t1

  # Extract NUTS diagnostics & Vehtari Rhat / ESS via `posterior`
  sp <- rstan::get_sampler_params(fit$stanfit, inc_warmup = FALSE)
  n_div <- sum(sapply(sp, function(m) sum(m[, "divergent__"])))

  # Posterior draws of non-lp__ tracked parameters (fixed + sigma/aux + ranef/Sigma)
  draws_arr <- as.array(fit)
  summ <- suppressWarnings(posterior::summarise_draws(draws_arr, "rhat", "ess_bulk", "ess_tail"))
  max_rhat <- max(summ$rhat, na.rm = TRUE)
  min_ess_bulk <- min(summ$ess_bulk, na.rm = TRUE)
  med_ess_bulk <- median(summ$ess_bulk, na.rm = TRUE)

  cat(sprintf(
    "BENCH|%s|%.4f|%.4f|%d|%.4f|%.1f|%.1f|%.2f\n",
    name, t_fit, t_fit + t_loo, n_div, max_rhat, min_ess_bulk, med_ess_bulk,
    loo_res$estimates["looic", "Estimate"]
  ))
}

meta <- read.csv(spec_path, stringsAsFactors = FALSE)
for (i in seq_len(nrow(meta))) {
  row <- meta[i, ]
  df <- read.csv(row$csv_path, stringsAsFactors = FALSE)
  fam <- switch(
    row$family,
    "gaussian_identity" = NULL,
    "gamma_log"         = Gamma(link = "log"),
    "bernoulli_logit"   = binomial(link = "logit"),
    stop(paste("Unknown family:", row$family))
  )
  run_case(
    row$name, df, row$formula, fam,
    as.integer(row$chains), as.integer(row$iter), as.integer(row$warmup),
    as.numeric(row$adapt_delta), as.integer(row$seed)
  )
}
'''


def build_datasets(tmpdir):
    cases = []

    # B1: Hierarchical Gaussian BLMM (N=240, 20 subj, 3-level factor + continuous)
    rng = random.Random(2026)
    n_subj = 20
    conds = ["A", "B", "C"]
    cond_eff = {"A": -2.5, "B": 0.5, "C": 2.0}
    rows_b1 = []
    for s in range(n_subj):
        u_s = rng.gauss(0.0, 1.8)
        for _ in range(4):
            for c in conds:
                x = rng.gauss(0.0, 1.0)
                y = 12.0 + cond_eff[c] + 1.6 * x + u_s + rng.gauss(0.0, 0.9)
                rows_b1.append({"subj": f"S{s:02d}", "cond": c, "x": x, "y": y})
    p1 = os.path.join(tmpdir, "b1.csv")
    with open(p1, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["subj", "cond", "x", "y"])
        w.writeheader()
        w.writerows(rows_b1)
    cases.append({
        "name": "B1_BLMM_N240",
        "label": "BLMM (N=240, 20 subj, 3-lvl + x)",
        "csv_path": p1,
        "formula": "y ~ cond + x + (1 | subj)",
        "family": "gaussian_identity",
        "chains": 3, "iter": 2000, "warmup": 1000, "adapt_delta": 0.85, "seed": 1,
        "rust_fn": lambda: jb.fit_blmm(
            y=[r["y"] for r in rows_b1],
            fixed_factors={"cond": [r["cond"] for r in rows_b1]},
            covariates={"x": [r["x"] for r in rows_b1]},
            random_factors={"subj": [r["subj"] for r in rows_b1]},
            fixed_terms=["cond", "x"],
            random_effects=["subj"],
            chains=3, iter=2000, warmup=1000, adapt_delta=0.85, seed=1,
        ),
    })

    # B2: Correlated random slopes BLMM (N=600, 30 subj, (1 + x | subj))
    rng2 = random.Random(77)
    rows_b2 = []
    for s in range(30):
        z0, z1 = rng2.gauss(0.0, 1.0), rng2.gauss(0.0, 1.0)
        b0 = 1.5 * z0
        b1 = 0.8 * (0.6 * z0 + 0.8 * z1)
        for _ in range(20):
            x = rng2.gauss(0.0, 1.0)
            y = 5.0 + 1.2 * x + b0 + b1 * x + rng2.gauss(0.0, 1.0)
            rows_b2.append({"subj": f"S{s:02d}", "x": x, "y": y})
    p2 = os.path.join(tmpdir, "b2.csv")
    with open(p2, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["subj", "x", "y"])
        w.writeheader()
        w.writerows(rows_b2)
    cases.append({
        "name": "B2_CorrSlope_N600",
        "label": "BLMM corr slope (N=600, 30 subj)",
        "csv_path": p2,
        "formula": "y ~ x + (1 + x | subj)",
        "family": "gaussian_identity",
        "chains": 3, "iter": 2000, "warmup": 1000, "adapt_delta": 0.90, "seed": 2,
        "rust_fn": lambda: jb.fit_blmm(
            y=[r["y"] for r in rows_b2],
            covariates={"x": [r["x"] for r in rows_b2]},
            random_factors={"subj": [r["subj"] for r in rows_b2]},
            fixed_terms=["x"],
            random_effects=[{"group_var": "subj", "include_intercept": True, "slope_terms": ["x"], "correlated": True}],
            chains=3, iter=2000, warmup=1000, adapt_delta=0.90, seed=2,
        ),
    })

    # Load real JASP LMM.csv
    lmm_path = os.path.join(
        os.path.dirname(__file__), "..", "..", "Official", "jaspMixedModels", "tests", "testthat", "LMM.csv"
    )
    with open(lmm_path, newline="") as f:
        rows_all = list(csv.DictReader(f))
    sub = [r for r in rows_all if r["task"] == "naming"][:1200]
    p3 = os.path.join(tmpdir, "lmm_1200.csv")
    with open(p3, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "item", "stimulus", "density", "rt", "log_rt", "fast_rt"])
        w.writeheader()
        for r in sub:
            rt = float(r["rt"])
            w.writerow({
                "id": r["id"], "item": r["item"], "stimulus": r["stimulus"],
                "density": r["density"], "rt": rt, "log_rt": float(r["log_rt"]),
                "fast_rt": 1 if rt < 0.80 else 0,
            })

    ids = [r["id"] for r in sub]
    items = [r["item"] for r in sub]
    stim = [r["stimulus"] for r in sub]
    dens = [r["density"] for r in sub]
    rt = [float(r["rt"]) for r in sub]
    log_rt = [float(r["log_rt"]) for r in sub]
    fast_rt = [1.0 if v < 0.80 else 0.0 for v in rt]

    # B3: Crossed BLMM on LMM.csv (N=1,200, 565 items + 5 subj corr slope)
    cases.append({
        "name": "B3_LMM_Crossed_N1200",
        "label": "LMM.csv crossed BLMM (N=1200, ~580p)",
        "csv_path": p3,
        "formula": "log_rt ~ stimulus * density + (1 + stimulus | id) + (1 | item)",
        "family": "gaussian_identity",
        "chains": 3, "iter": 1500, "warmup": 750, "adapt_delta": 0.90, "seed": 3,
        "rust_fn": lambda: jb.fit_blmm(
            y=log_rt,
            fixed_factors={"stimulus": stim, "density": dens},
            random_factors={"id": ids, "item": items},
            fixed_terms=["stimulus", "density", "stimulus:density"],
            random_effects=[
                {"group_var": "id", "include_intercept": True, "slope_terms": ["stimulus"], "correlated": True},
                {"group_var": "item", "include_intercept": True, "slope_terms": [], "correlated": True},
            ],
            chains=3, iter=1500, warmup=750, adapt_delta=0.90, seed=3,
        ),
    })

    # B4: Gamma(log) BGLMM on LMM.csv (N=1,200)
    cases.append({
        "name": "B4_LMM_Gamma_N1200",
        "label": "LMM.csv Gamma(log) BGLMM (N=1200)",
        "csv_path": p3,
        "formula": "rt ~ stimulus + density + (1 | id)",
        "family": "gamma_log",
        "chains": 3, "iter": 1500, "warmup": 750, "adapt_delta": 0.88, "seed": 4,
        "rust_fn": lambda: jb.fit_bglmm(
            y=rt, family="gamma", link="log",
            fixed_factors={"stimulus": stim, "density": dens},
            random_factors={"id": ids},
            fixed_terms=["stimulus", "density"],
            random_effects=["id"],
            chains=3, iter=1500, warmup=750, adapt_delta=0.88, seed=4,
        ),
    })

    # B5: Bernoulli(logit) BGLMM on LMM.csv (N=1,200)
    cases.append({
        "name": "B5_LMM_Bern_N1200",
        "label": "LMM.csv Bernoulli(logit) BGLMM (N=1200)",
        "csv_path": p3,
        "formula": "fast_rt ~ stimulus + (1 | id)",
        "family": "bernoulli_logit",
        "chains": 3, "iter": 1500, "warmup": 750, "adapt_delta": 0.88, "seed": 5,
        "rust_fn": lambda: jb.fit_bglmm(
            y=fast_rt, family="bernoulli", link="logit",
            fixed_factors={"stimulus": stim},
            random_factors={"id": ids},
            fixed_terms=["stimulus"],
            random_effects=["id"],
            chains=3, iter=1500, warmup=750, adapt_delta=0.88, seed=5,
        ),
    })

    # B6: Full 12,960-row LMM.csv BLMM (45 subjects, corr slope)
    p6 = os.path.join(tmpdir, "lmm_full.csv")
    with open(p6, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "stimulus", "density", "log_rt"])
        w.writeheader()
        for r in rows_all:
            w.writerow({"id": r["id"], "stimulus": r["stimulus"], "density": r["density"], "log_rt": float(r["log_rt"])})
    all_ids = [r["id"] for r in rows_all]
    all_stim = [r["stimulus"] for r in rows_all]
    all_dens = [r["density"] for r in rows_all]
    all_log_rt = [float(r["log_rt"]) for r in rows_all]
    cases.append({
        "name": "B6_LMM_Full_N12960",
        "label": "Full LMM.csv BLMM (N=12960, 45 subj)",
        "csv_path": p6,
        "formula": "log_rt ~ stimulus * density + (1 + stimulus | id)",
        "family": "gaussian_identity",
        "chains": 3, "iter": 1000, "warmup": 500, "adapt_delta": 0.85, "seed": 6,
        "rust_fn": lambda: jb.fit_blmm(
            y=all_log_rt,
            fixed_factors={"stimulus": all_stim, "density": all_dens},
            random_factors={"id": all_ids},
            fixed_terms=["stimulus", "density", "stimulus:density"],
            random_effects=[{"group_var": "id", "include_intercept": True, "slope_terms": ["stimulus"], "correlated": True}],
            chains=3, iter=1000, warmup=500, adapt_delta=0.85, seed=6,
        ),
    })

    return cases


def main():
    with tempfile.TemporaryDirectory() as tmpdir:
        cases = build_datasets(tmpdir)

        # 1. Run Rust jaspbayes-rs (includes NUTS + WAIC + PSIS-LOO + stanova + VarCorr + Rhat/ESS)
        print("=== Running Rust `jaspbayes-rs` (`nuts-rs`) ===")
        rust_res = {}
        for c in cases:
            t0 = time.perf_counter()
            fit = c["rust_fn"]()
            dt = time.perf_counter() - t0
            d = fit.diagnostics
            rust_res[c["name"]] = {
                "time": dt,
                "div": d["divergences"],
                "rhat": d["max_rhat"],
                "min_ess": d["min_ess_bulk"],
                "looic": fit.fit_stats["looic"],
            }
            print(
                f"  {c['label']:<40s}  {dt:6.2f}s  div={d['divergences']:2d}  "
                f"rhat={d['max_rhat']:.4f}  minESS={d['min_ess_bulk']:6.1f}  "
                f"ESS/s={d['min_ess_bulk']/dt:6.1f}  LOO={fit.fit_stats['looic']:.1f}"
            )

        # 2. Run live R `rstanarm` (3 parallel cores, pure fit time AND fit+loo time)
        print("\n=== Running live R `rstanarm` (Stan C++, mc.cores=3) ===")
        meta_path = os.path.join(tmpdir, "meta.csv")
        with open(meta_path, "w", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["name", "csv_path", "formula", "family", "chains", "iter", "warmup", "adapt_delta", "seed"],
            )
            w.writeheader()
            for c in cases:
                w.writerow({k: c[k] for k in w.fieldnames})
        r_script = os.path.join(tmpdir, "bench.R")
        with open(r_script, "w") as f:
            f.write(R_BENCH_SCRIPT)

        proc = subprocess.run(
            ["Rscript", r_script, meta_path, os.path.join(tmpdir, "out.txt")],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            print("R STDERR:\n", proc.stderr)
            print("R STDOUT:\n", proc.stdout)
            sys.exit(1)

        r_res = {}
        for line in proc.stdout.splitlines():
            if line.startswith("BENCH|"):
                parts = line.split("|")
                r_res[parts[1]] = {
                    "t_fit": float(parts[2]),
                    "t_total": float(parts[3]),
                    "div": int(parts[4]),
                    "rhat": float(parts[5]),
                    "min_ess": float(parts[6]),
                    "med_ess": float(parts[7]),
                    "looic": float(parts[8]),
                }
            else:
                print("  [R]", line)

        # 3. Side-by-side summary table
        print("\n=== HEAD-TO-HEAD BENCHMARK: Rust `jaspbayes-rs` vs R `rstanarm` (3 parallel chains) ===")
        hdr = (
            f"{'Benchmark':<40s} | {'R fit':>7s} | {'R+LOO':>7s} | {'Rust*':>7s} | "
            f"{'Speedup':>8s} | {'R ESS/s':>7s} | {'Rs ESS/s':>8s} | {'dLOO':>6s}"
        )
        print(hdr)
        print("-" * len(hdr))
        for c in cases:
            rr = rust_res[c["name"]]
            sr = r_res[c["name"]]
            sp_fit = sr["t_fit"] / rr["time"]
            sp_tot = sr["t_total"] / rr["time"]
            r_ess_s = sr["min_ess"] / sr["t_fit"]
            rs_ess_s = rr["min_ess"] / rr["time"]
            dloo = rr["looic"] - sr["looic"]
            print(
                f"{c['label']:<40s} | {sr['t_fit']:6.2f}s | {sr['t_total']:6.2f}s | {rr['time']:6.2f}s | "
                f"{sp_fit:5.1f}x ({sp_tot:4.1f}x) | {r_ess_s:7.1f} | {rs_ess_s:8.1f} | {dloo:+6.1f}"
            )
        print("\n* Rust time includes NUTS sampling + WAIC + PSIS-LOO + stanova + VarCorr + ranef + Vehtari Rhat/ESS.")
        print("  Speedup shown as: R_fit_only / Rust_total (R_fit+LOO / Rust_total).")


if __name__ == "__main__":
    main()
