#!/usr/bin/env python3
"""
Parallelism scaling benchmark:
Compares R `BayesFactor` (single-threaded) against `jaspbayes-rs` at
RAYON_NUM_THREADS = 1, 2, 4, and 8 across 6 workloads (median of 3 timed runs
after warmup, fresh subprocess per thread count so Rayon initializes cleanly).
"""

import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO_PATH = os.path.join(ROOT, "target", "release", "lib_jaspbayes_rs.so")
R_LIB = "/tmp/r-bf-lib"


def make_datasets():
    rng = random.Random(2026)

    # 1. 3-way ANOVA (A*B*C, 19 models)
    y3, fa, fb, fc = [], [], [], []
    for ai, a in enumerate(["A1", "A2"]):
        for bi, b in enumerate(["B1", "B2", "B3"]):
            for ci, c in enumerate(["C1", "C2"]):
                for _ in range(10):
                    y3.append(ai * 0.8 + bi * 0.4 - ci * 0.5 + rng.gauss(0, 1.0))
                    fa.append(a); fb.append(b); fc.append(c)

    # 2 & 3. 50-subj and 150-subj Mixed RM-ANOVA (5 models)
    rm_mixed = {}
    for n_subj in (50, 150):
        y, s_c, w_c, b_c = [], [], [], []
        for s in range(n_subj):
            se = rng.gauss(0, 2.0)
            grp = "G1" if s < n_subj // 2 else "G2"
            for wi, w in enumerate(["W1", "W2", "W3", "W4"]):
                y.append(10.0 + se + (0.6 if grp == "G2" else 0.0) + wi * 0.4 + rng.gauss(0, 1.0))
                s_c.append(f"S{s:03d}"); w_c.append(w); b_c.append(grp)
        rm_mixed[str(n_subj)] = dict(y=y, s=s_c, w=w_c, b=b_c)

    # 4. 200-subj RM-ANOVA (single model: w + subj)
    y200, s200, w200 = [], [], []
    for s in range(200):
        se = rng.gauss(0, 2.0)
        for wi, w in enumerate(["T1", "T2", "T3", "T4"]):
            y200.append(10.0 + se + wi * 0.25 + rng.gauss(0, 1.2))
            s200.append(f"S{s:03d}"); w200.append(w)

    # 5. 50-subj RM-ANOVA with Random Slopes (single model: w + subj + w:subj, 2 reps)
    yrs, srs, wrs = [], [], []
    for s in range(50):
        se = rng.gauss(0, 1.8)
        for wi, w in enumerate(["W1", "W2", "W3"]):
            sl = rng.gauss(0, 0.4) * (wi - 1)
            for _ in range(2):
                yrs.append(8.0 + se + wi * 0.5 + sl + rng.gauss(0, 0.9))
                srs.append(f"S{s:02d}"); wrs.append(w)

    return dict(
        anova3=dict(y=y3, A=fa, B=fb, C=fc),
        rm50=rm_mixed["50"],
        rm150=rm_mixed["150"],
        rm200=dict(y=y200, s=s200, w=w200),
        rm_slopes=dict(y=yrs, s=srs, w=wrs),
    )


def run_rust_worker(data_path: str, n_threads: int) -> dict:
    worker_code = f"""
import importlib.util, json, os, statistics, time
so_link = "/tmp/_bf_scale_{n_threads}.so"
if os.path.exists(so_link) or os.path.islink(so_link):
    os.remove(so_link)
os.symlink("{SO_PATH}", so_link)
spec = importlib.util.spec_from_file_location("_jaspbayes_rs", so_link)
bf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bf)
os.remove(so_link)

with open("{data_path}") as f:
    d = json.load(f)

def bench(fn, reps=3):
    fn()  # warmup
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(ts)

a3 = d["anova3"]
t3 = [["A"], ["B"], ["C"], ["A", "B"], ["A", "C"], ["B", "C"], ["A", "B", "C"]]
r50 = d["rm50"]
r150 = d["rm150"]
r200 = d["rm200"]
rsl = d["rm_slopes"]

out = {{
    "anova3": bench(lambda: bf.py_anova_bf(a3["y"], {{"A": a3["A"], "B": a3["B"], "C": a3["C"]}}, {{}}, {{}}, t3, [False]*7, iterations=10000)),
    "rm50": bench(lambda: bf.py_anova_bf(r50["y"], {{"w": r50["w"], "b": r50["b"]}}, {{"subj": r50["s"]}}, {{}}, [["w"], ["b"], ["w", "b"], ["subj"]], [False, False, False, True], iterations=10000)),
    "rm150": bench(lambda: bf.py_anova_bf(r150["y"], {{"w": r150["w"], "b": r150["b"]}}, {{"subj": r150["s"]}}, {{}}, [["w"], ["b"], ["w", "b"], ["subj"]], [False, False, False, True], iterations=10000)),
    "rm200": bench(lambda: bf.py_lm_bf(r200["y"], {{"w": r200["w"]}}, {{"subj": r200["s"]}}, {{}}, [["w"], ["subj"]], iterations=10000)),
    "rm_slopes": bench(lambda: bf.py_lm_bf(rsl["y"], {{"w": rsl["w"]}}, {{"subj": rsl["s"]}}, {{}}, [["w"], ["subj"], ["w", "subj"]], iterations=10000)),
    "gibbs_8ch": bench(lambda: bf.py_sample_posterior(a3["y"], {{"A": a3["A"], "B": a3["B"]}}, {{}}, {{}}, [["A"], ["B"], ["A", "B"]], iterations=16000, n_chains=8)),
}}
print(json.dumps(out))
"""
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(n_threads)
    proc = subprocess.run(
        [sys.executable, "-c", worker_code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def run_r_baseline(data_path: str) -> dict:
    out_path = data_path + ".r.json"
    r_code = f"""
.libPaths(c("{R_LIB}", .libPaths()))
suppressPackageStartupMessages(library(BayesFactor))
suppressPackageStartupMessages(library(jsonlite))
d <- fromJSON("{data_path}", simplifyVector = TRUE)

bench_r <- function(expr_fn, reps = 1) {{
  ts <- numeric(reps)
  for (i in seq_len(reps)) {{
    t0 <- proc.time()[["elapsed"]]
    expr_fn()
    ts[i] <- (proc.time()[["elapsed"]] - t0) * 1000
  }}
  median(ts)
}}

df3 <- data.frame(y=d$anova3$y, A=factor(d$anova3$A), B=factor(d$anova3$B), C=factor(d$anova3$C))
df50 <- data.frame(y=d$rm50$y, w=factor(d$rm50$w), b=factor(d$rm50$b), subj=factor(d$rm50$s))
df150 <- data.frame(y=d$rm150$y, w=factor(d$rm150$w), b=factor(d$rm150$b), subj=factor(d$rm150$s))
df200 <- data.frame(y=d$rm200$y, w=factor(d$rm200$w), subj=factor(d$rm200$s))
dfsl <- data.frame(y=d$rm_slopes$y, w=factor(d$rm_slopes$w), subj=factor(d$rm_slopes$s))
b_gibbs <- lmBF(y ~ A * B, data=df3, progress=FALSE)

res <- list(
  anova3    = bench_r(function() anovaBF(y ~ A * B * C, data=df3, iterations=10000, progress=FALSE), reps=2),
  rm50      = bench_r(function() anovaBF(y ~ w * b + subj, data=df50, whichRandom="subj", iterations=10000, progress=FALSE), reps=2),
  rm150     = bench_r(function() anovaBF(y ~ w * b + subj, data=df150, whichRandom="subj", iterations=10000, progress=FALSE), reps=1),
  rm200     = bench_r(function() lmBF(y ~ w + subj, data=df200, whichRandom="subj", iterations=10000, progress=FALSE), reps=1),
  rm_slopes = bench_r(function() lmBF(y ~ w + subj + w:subj, data=dfsl, whichRandom="subj", iterations=10000, progress=FALSE), reps=1),
  gibbs_8ch = bench_r(function() posterior(b_gibbs, iterations=16000, progress=FALSE), reps=3)
)
write_json(res, "{out_path}", auto_unbox=TRUE, digits=6)
"""
    subprocess.run(["Rscript", "-e", r_code], check=True, capture_output=True, text=True)
    with open(out_path) as f:
        res = json.load(f)
    os.remove(out_path)
    return res


if __name__ == "__main__":
    data = make_datasets()
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(data, tf)
        data_path = tf.name

    try:
        print("Running R BayesFactor baseline (1 thread)...")
        r_res = run_r_baseline(data_path)
        rs_res = {}
        for nt in (1, 2, 4, 8):
            print(f"Running jaspbayes-rs with RAYON_NUM_THREADS={nt}...")
            rs_res[nt] = run_rust_worker(data_path, nt)

        labels = [
            ("anova3", "3-way ANOVA (19 models, 10k)"),
            ("rm50", "50-subj Mixed RM-ANOVA (5 models)"),
            ("rm150", "150-subj Mixed RM-ANOVA (5 models)"),
            ("rm200", "200-subj RM-ANOVA (1 model, 10k)"),
            ("rm_slopes", "50-subj RM + Random Slopes (1 model)"),
            ("gibbs_8ch", "Posterior Gibbs (A*B, 16k draws)"),
        ]

        print("\n=== RAW TIMINGS (ms) & SPEEDUPS ===")
        hdr = f"{'Benchmark':<38} | {'R (1T)':>9} | {'Rs 1T':>8} | {'Rs 2T':>8} | {'Rs 4T':>8} | {'Rs 8T':>8} | {'1T vs R':>8} | {'8T vs R':>8} | {'8T/1T':>6}"
        print(hdr)
        print("-" * len(hdr))
        for k, name in labels:
            rv = r_res[k]
            t1, t2, t4, t8 = rs_res[1][k], rs_res[2][k], rs_res[4][k], rs_res[8][k]
            print(
                f"{name:<38} | {rv:9.1f} | {t1:8.1f} | {t2:8.1f} | {t4:8.1f} | {t8:8.1f} | {rv/t1:7.1f}x | {rv/t8:7.1f}x | {t1/t8:5.2f}x"
            )
    finally:
        if os.path.exists(data_path):
            os.remove(data_path)
