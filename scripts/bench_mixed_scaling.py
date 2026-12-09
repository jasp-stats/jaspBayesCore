#!/usr/bin/env python3
"""
Thread scaling benchmark for `jaspbayes-rs` Bayesian Mixed Models (`BLMM` / `BGLMM` via `nuts-rs`).

Runs a fresh Python subprocess at `RAYON_NUM_THREADS = 1, 2, 4, 8` so Rayon's global pool
initializes cleanly for each thread count, measuring wall-clock time, speedup vs 1T,
parallel efficiency, and min bulk ESS/sec.
"""

import csv
import json
import os
import random
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_DIR = os.path.join(ROOT, "crates", "jaspbayes-py", "python")
LMM_CSV = os.path.join(ROOT, "..", "Official", "jaspMixedModels", "tests", "testthat", "LMM.csv")

WORKER_CODE = r'''
import csv, json, os, random, sys, time
sys.path.insert(0, sys.argv[1])
import jaspbayes_rs as jb

lmm_csv = sys.argv[2]

# Build synthetic datasets identically across thread counts
rng = random.Random(2026)
cond_eff = {"A": -2.5, "B": 0.5, "C": 2.0}
y1, c1, x1, s1 = [], [], [], []
for s in range(20):
    u = rng.gauss(0.0, 1.8)
    for _ in range(4):
        for c in ["A", "B", "C"]:
            xv = rng.gauss(0.0, 1.0)
            y1.append(12.0 + cond_eff[c] + 1.6 * xv + u + rng.gauss(0.0, 0.9))
            c1.append(c); x1.append(xv); s1.append(f"S{s:02d}")

rng2 = random.Random(77)
y2, x2, s2 = [], [], []
for s in range(30):
    z0, z1 = rng2.gauss(0.0, 1.0), rng2.gauss(0.0, 1.0)
    b0 = 1.5 * z0
    b1 = 0.8 * (0.6 * z0 + 0.8 * z1)
    for _ in range(20):
        xv = rng2.gauss(0.0, 1.0)
        y2.append(5.0 + 1.2 * xv + b0 + b1 * xv + rng2.gauss(0.0, 1.0))
        x2.append(xv); s2.append(f"S{s:02d}")

with open(lmm_csv, newline="") as f:
    rows_all = list(csv.DictReader(f))
sub = [r for r in rows_all if r["task"] == "naming"][:1200]
ids = [r["id"] for r in sub]
items = [r["item"] for r in sub]
stim = [r["stimulus"] for r in sub]
dens = [r["density"] for r in sub]
rt = [float(r["rt"]) for r in sub]
log_rt = [float(r["log_rt"]) for r in sub]

all_ids = [r["id"] for r in rows_all]
all_stim = [r["stimulus"] for r in rows_all]
all_dens = [r["density"] for r in rows_all]
all_log_rt = [float(r["log_rt"]) for r in rows_all]

workloads = [
    ("W1_BLMM_N240_8ch", "BLMM N=240 (8ch x 1500)", lambda: jb.fit_blmm(
        y=y1, fixed_factors={"cond": c1}, covariates={"x": x1}, random_factors={"subj": s1},
        fixed_terms=["cond", "x"], random_effects=["subj"],
        chains=8, iter=1500, warmup=750, adapt_delta=0.85, seed=1,
    )),
    ("W2_CorrSlope_N600_8ch", "BLMM corr slope N=600 (8ch x 1500)", lambda: jb.fit_blmm(
        y=y2, covariates={"x": x2}, random_factors={"subj": s2},
        fixed_terms=["x"],
        random_effects=[{"group_var": "subj", "include_intercept": True, "slope_terms": ["x"], "correlated": True}],
        chains=8, iter=1500, warmup=750, adapt_delta=0.90, seed=2,
    )),
    ("W3_LMM_Crossed_8ch", "LMM.csv crossed N=1200 ~580p (8ch x 1000)", lambda: jb.fit_blmm(
        y=log_rt, fixed_factors={"stimulus": stim, "density": dens},
        random_factors={"id": ids, "item": items},
        fixed_terms=["stimulus", "density", "stimulus:density"],
        random_effects=[
            {"group_var": "id", "include_intercept": True, "slope_terms": ["stimulus"], "correlated": True},
            {"group_var": "item", "include_intercept": True, "slope_terms": [], "correlated": True},
        ],
        chains=8, iter=1000, warmup=500, adapt_delta=0.90, seed=3,
    )),
    ("W4_LMM_Gamma_8ch", "LMM.csv Gamma(log) N=1200 (8ch x 1000)", lambda: jb.fit_bglmm(
        y=rt, family="gamma", link="log",
        fixed_factors={"stimulus": stim, "density": dens},
        random_factors={"id": ids},
        fixed_terms=["stimulus", "density"], random_effects=["id"],
        chains=8, iter=1000, warmup=500, adapt_delta=0.88, seed=4,
    )),
    ("W5_LMM_Crossed_4ch", "LMM.csv crossed N=1200 ~580p (4ch x 1500)", lambda: jb.fit_blmm(
        y=log_rt, fixed_factors={"stimulus": stim, "density": dens},
        random_factors={"id": ids, "item": items},
        fixed_terms=["stimulus", "density", "stimulus:density"],
        random_effects=[
            {"group_var": "id", "include_intercept": True, "slope_terms": ["stimulus"], "correlated": True},
            {"group_var": "item", "include_intercept": True, "slope_terms": [], "correlated": True},
        ],
        chains=4, iter=1500, warmup=750, adapt_delta=0.90, seed=5,
    )),
    ("W6_Full_LMM_4ch", "Full LMM.csv N=12960 45 subj (4ch x 800)", lambda: jb.fit_blmm(
        y=all_log_rt, fixed_factors={"stimulus": all_stim, "density": all_dens},
        random_factors={"id": all_ids},
        fixed_terms=["stimulus", "density", "stimulus:density"],
        random_effects=[
            {"group_var": "id", "include_intercept": True, "slope_terms": ["stimulus"], "correlated": True},
        ],
        chains=4, iter=800, warmup=400, adapt_delta=0.85, seed=6,
    )),
]

# Quick warmup of Rayon pool & allocator
_ = jb.fit_blmm(
    y=y1[:60], fixed_factors={"cond": c1[:60]}, random_factors={"subj": s1[:60]},
    fixed_terms=["cond"], random_effects=["subj"],
    chains=2, iter=200, warmup=100, seed=99,
)

out = {}
for key, label, fn in workloads:
    t0 = time.perf_counter()
    fit = fn()
    dt = time.perf_counter() - t0
    d = fit.diagnostics
    out[key] = {
        "label": label,
        "time": dt,
        "min_ess": d["min_ess_bulk"],
        "rhat": d["max_rhat"],
        "div": d["divergences"],
    }
print("RESULT_JSON=" + json.dumps(out))
'''


def main():
    threads_list = [1, 2, 4, 8]
    results = {}
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(WORKER_CODE)
        worker_path = tf.name

    try:
        for nt in threads_list:
            env = os.environ.copy()
            env["RAYON_NUM_THREADS"] = str(nt)
            print(f"Running RAYON_NUM_THREADS={nt} ...", flush=True)
            proc = subprocess.run(
                [sys.executable, worker_path, PY_DIR, LMM_CSV],
                env=env, capture_output=True, text=True, check=False,
            )
            if proc.returncode != 0:
                print(proc.stderr)
                sys.exit(1)
            for line in proc.stdout.splitlines():
                if line.startswith("RESULT_JSON="):
                    results[nt] = json.loads(line[len("RESULT_JSON="):])
    finally:
        os.remove(worker_path)

    keys = list(results[1].keys())
    print("\n=== THREAD SCALING: `jaspbayes-rs` Mixed Models (`RAYON_NUM_THREADS = 1, 2, 4, 8`) ===")
    hdr = f"{'Workload':<42s} | {'1T':>7s} | {'2T (spd)':>14s} | {'4T (spd)':>14s} | {'8T (spd)':>14s} | {'8T ESS/s':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for k in keys:
        lbl = results[1][k]["label"]
        t1 = results[1][k]["time"]
        t2 = results[2][k]["time"]
        t4 = results[4][k]["time"]
        t8 = results[8][k]["time"]
        ess8 = results[8][k]["min_ess"] / t8
        print(
            f"{lbl:<42s} | {t1:6.2f}s | {t2:6.2f}s ({t1/t2:4.2f}x) | "
            f"{t4:6.2f}s ({t1/t4:4.2f}x) | {t8:6.2f}s ({t1/t8:4.2f}x) | {ess8:9.1f}"
        )


if __name__ == "__main__":
    main()
