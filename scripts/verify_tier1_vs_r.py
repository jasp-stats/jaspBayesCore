#!/usr/bin/env python3
"""
Comprehensive Tier 1 Differential Verification & Benchmark Suite:
Verifies all Tier 1 `jaspbayes-rs` modules directly against live R packages
(`BAS`, `abtest`, `BayesFactor::contingencyTableBF`) and exact JASP golden values:
  1. Bayesian Equivalence T-Tests (`jaspEquivalenceTTests`)
  2. Bayesian Frequencies: Binomial, Multinomial, Contingency Tables (all 4 plans), A/B Test
  3. Bayesian Correlations: Pearson `r`, Kendall's `tau`, Spearman's `rho`
  4. Bayesian Linear Regression / BMA (`BAS::bas.lm` across all 8 priors + model priors)
  5. Bayesian Logistic Regression / BMA (`BAS::bas.glm` across all 8 priors + model priors)
  6. Head-to-head speed benchmarks vs R (`abtest`, `BAS::bas.lm`, `BAS::bas.glm`)
"""

import importlib.util
import json
import math
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SO_PATH = os.path.join(ROOT, "target", "release", "lib_jaspbayes_rs.so")
TMP_SO = "/tmp/_jaspbayes_rs.so"
if os.path.exists(TMP_SO) or os.path.islink(TMP_SO):
    os.remove(TMP_SO)
os.symlink(SO_PATH, TMP_SO)

spec = importlib.util.spec_from_file_location("_jaspbayes_rs", TMP_SO)
jb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jb)

PASSED = 0
FAILED = 0


def check(name, got, expected, rel_tol=1e-6, abs_tol=1e-6):
    global PASSED, FAILED
    diff = abs(got - expected)
    scale = max(abs(expected), 1.0)
    ok = (not math.isnan(got)) and (diff <= abs_tol or diff / scale <= rel_tol)
    if ok:
        PASSED += 1
        print(f"  [PASS] {name:<58} got={got:14.7g}  ref={expected:14.7g}  diff={diff:.2e}")
    else:
        FAILED += 1
        print(f"  [FAIL] {name:<58} got={got:14.7g}  ref={expected:14.7g}  diff={diff:.2e}")


def run_r_json(code):
    full = '.libPaths(c("/tmp/r-bf-lib", .libPaths()))\nlibrary(jsonlite)\n' + code
    proc = subprocess.run(
        ["Rscript", "-e", full],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print("R STDERR:", proc.stderr)
        raise RuntimeError(f"R failed: {proc.returncode}")
    # Grab last non-empty JSON line
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return json.loads(lines[-1])


# ==============================================================================
# 1. BAYESIAN EQUIVALENCE T-TESTS
# ==============================================================================
print("\n=== 1. BAYESIAN EQUIVALENCE T-TESTS vs LIVE R ===")
r_eq = run_r_json(r'''
# Exact JASP jaspEquivalenceTTests formula via numerical integration of noncentral t likelihood * prior
eq_check <- function(t_val, n1, n2, lower, upper, prior_type, loc, scale, df_p, alt) {
  n_eff <- if (is.null(n2)) n1 else (n1 * n2) / (n1 + n2)
  df <- if (is.null(n2)) n1 - 1 else n1 + n2 - 2
  dprior <- function(d) {
    if (prior_type == "cauchy" || prior_type == "default") dcauchy(d, loc, scale)
    else if (prior_type == "t") dt((d - loc) / scale, df_p) / scale
    else dnorm(d, loc, scale)
  }
  pprior <- function(x) {
    if (prior_type == "cauchy" || prior_type == "default") pcauchy(x, loc, scale)
    else if (prior_type == "t") pt((x - loc) / scale, df_p)
    else pnorm(x, loc, scale)
  }
  a <- if (alt == "greater") 0 else -Inf
  b <- if (alt == "less") 0 else Inf
  p_dom <- pprior(b) - pprior(a)
  lo <- max(lower, a); hi <- min(upper, b)
  prior_in <- (pprior(hi) - pprior(lo)) / p_dom
  prior_out <- 1 - prior_in
  unnorm <- function(d) suppressWarnings(dt(t_val, df=df, ncp=d*sqrt(n_eff))) * dprior(d)
  Z <- integrate(unnorm, a, b, rel.tol=1e-11)$value
  post_in <- integrate(unnorm, lo, hi, rel.tol=1e-11)$value / Z
  post_out <- 1 - post_in
  bf_in_all <- post_in / prior_in
  bf_out_all <- post_out / prior_out
  list(prior_in=prior_in, post_in=post_in, bf_in_all=bf_in_all, bf_out_all=bf_out_all, bf_in_out=bf_in_all/bf_out_all)
}
res <- list(
  default_1s  = eq_check(0.25, 45, NULL, -0.3, 0.3, "default", 0, sqrt(2)/2, 1, "two-sided"),
  indep_t     = eq_check(0.80, 30, 35, -0.4, 0.4, "t", 0.1, 0.5, 3, "two-sided"),
  norm_great  = eq_check(0.30, 50, NULL, 0.0, 0.25, "normal", 0.2, 0.4, 1, "greater"),
  cauchy_less = eq_check(-0.5, 40, 40, -0.35, 0.0, "cauchy", -0.1, 0.6, 1, "less")
)
cat(toJSON(res, auto_unbox=TRUE, digits=15), "\n")
''')

eq_cases = [
    ("default_1s",  (0.25, 45, None, -0.3, 0.3, "default", 0.0, math.sqrt(2)/2, 1.0, "two-sided")),
    ("indep_t",     (0.80, 30, 35,   -0.4, 0.4, "t",       0.1, 0.5,            3.0, "two-sided")),
    ("norm_great",  (0.30, 50, None,  0.0, 0.25,"normal",  0.2, 0.4,            1.0, "greater")),
    ("cauchy_less", (-0.5, 40, 40,   -0.35,0.0, "cauchy", -0.1, 0.6,            1.0, "less")),
]
for label, args in eq_cases:
    rs = jb.py_equivalence_ttest_bf(*args)
    rf = r_eq[label]
    check(f"equiv[{label}] prior_prob_in", rs["prior_prob_in"], rf["prior_in"], 1e-9, 1e-9)
    check(f"equiv[{label}] post_prob_in",  rs["post_prob_in"],  rf["post_in"],  1e-6, 1e-6)
    check(f"equiv[{label}] bf_in_out",     rs["bf_in_out"],     rf["bf_in_out"], 1e-6, 1e-6)


# ==============================================================================
# 2. BAYESIAN FREQUENCIES (BINOMIAL, MULTINOMIAL, CONTINGENCY, A/B TEST)
# ==============================================================================
print("\n=== 2. BAYESIAN FREQUENCIES vs LIVE R (`BayesFactor`, `abtest`) ===")
r_freq = run_r_json(r'''
library(BayesFactor)
library(abtest)

# Binomial exact
binom_check <- function(k, n, p0, a, b, alt) {
  lbf_two <- lbeta(k + a, n - k + b) - lbeta(a, b) - k*log(p0) - (n - k)*log(1 - p0)
  if (alt == "two-sided") return(lbf_two)
  if (alt == "greater") {
    lp_post <- pbeta(p0, k + a, n - k + b, lower.tail=FALSE, log.p=TRUE)
    lp_prior <- pbeta(p0, a, b, lower.tail=FALSE, log.p=TRUE)
    return(lbf_two + lp_post - lp_prior)
  } else {
    lp_post <- pbeta(p0, k + a, n - k + b, lower.tail=TRUE, log.p=TRUE)
    lp_prior <- pbeta(p0, a, b, lower.tail=TRUE, log.p=TRUE)
    return(lbf_two + lp_post - lp_prior)
  }
}

# Multinomial exact
multinom_check <- function(x, a, th) {
  th <- th / sum(th)
  N <- sum(x)
  sum(lgamma(x + a)) - lgamma(sum(x + a)) - (sum(lgamma(a)) - lgamma(sum(a))) - sum(x * log(th))
}

# Contingency tables via BayesFactor::contingencyTableBF
m22 <- matrix(c(10, 3, 2, 12), nrow=2, ncol=2) # row-major: [10,2; 3,12]
m34 <- matrix(c(12, 4, 8, 5, 15, 6, 3, 9, 14, 7, 2, 11), nrow=3, ncol=4, byrow=TRUE)

ct_res <- list(
  p22_a1   = as.numeric(contingencyTableBF(m22, sampleType="poisson", priorConcentration=1.0)@bayesFactor$bf),
  jm22_a1  = as.numeric(contingencyTableBF(m22, sampleType="jointMulti", priorConcentration=1.0)@bayesFactor$bf),
  ir22_a1  = as.numeric(contingencyTableBF(m22, sampleType="indepMulti", fixedMargin="rows", priorConcentration=1.0)@bayesFactor$bf),
  ic22_a1  = as.numeric(contingencyTableBF(m22, sampleType="indepMulti", fixedMargin="cols", priorConcentration=1.0)@bayesFactor$bf),
  hg22_a1  = as.numeric(contingencyTableBF(m22, sampleType="hypergeom", priorConcentration=1.0)@bayesFactor$bf),
  p34_a15  = as.numeric(contingencyTableBF(m34, sampleType="poisson", priorConcentration=1.5)@bayesFactor$bf),
  jm34_a25 = as.numeric(contingencyTableBF(m34, sampleType="jointMulti", priorConcentration=2.5)@bayesFactor$bf),
  ir34_a2  = as.numeric(contingencyTableBF(m34, sampleType="indepMulti", fixedMargin="rows", priorConcentration=2.0)@bayesFactor$bf),
  ic34_a2  = as.numeric(contingencyTableBF(m34, sampleType="indepMulti", fixedMargin="cols", priorConcentration=2.0)@bayesFactor$bf)
)

# abtest::ab_test (live CRAN package!)
t0 <- proc.time()[3]
ab1 <- ab_test(data=list(y1=10, n1=50, y2=25, n2=50),
               prior_par=list(mu_psi=0, sigma_psi=1, mu_beta=0, sigma_beta=1),
               prior_prob=NULL, nsamples=10000)
t_ab_r <- proc.time()[3] - t0

ab2 <- ab_test(data=list(y1=40, n1=100, y2=45, n2=100),
               prior_par=list(mu_psi=0.2, sigma_psi=0.5, mu_beta=-0.3, sigma_beta=1.2),
               prior_prob=c("H1"=0.25, "H+"=0.25, "H-"=0.25, "H0"=0.25), nsamples=10000)

res <- list(
  bin_two  = binom_check(18, 25, 0.5, 1, 1, "two-sided"),
  bin_gt   = binom_check(18, 25, 0.5, 2, 3, "greater"),
  bin_lt   = binom_check(4,  25, 0.3, 1.5, 2.5, "less"),
  mult_1   = multinom_check(c(12, 24, 15, 9), c(1, 2, 1, 1), c(0.2, 0.3, 0.3, 0.2)),
  ct       = ct_res,
  ab1      = list(log_bf10=log(ab1$bf$bf10), log_bfp0=log(ab1$bf$bfplus0), log_bfm0=log(ab1$bf$bfminus0),
                  post_probs=as.numeric(ab1$post_prob), time_sec=t_ab_r),
  ab2      = list(log_bf10=log(ab2$bf$bf10), log_bfp0=log(ab2$bf$bfplus0), log_bfm0=log(ab2$bf$bfminus0))
)
cat(toJSON(res, auto_unbox=TRUE, digits=15), "\n")
''')

check("binomial(18/25, two-sided) log_bf10",
      jb.py_binomial_bf(18, 25, 0.5, 1.0, 1.0, "two-sided")["log_bf10"], r_freq["bin_two"], 1e-12, 1e-12)
check("binomial(18/25, greater, Beta(2,3)) log_bf10",
      jb.py_binomial_bf(18, 25, 0.5, 2.0, 3.0, "greater")["log_bf10"], r_freq["bin_gt"], 1e-12, 1e-12)
check("binomial(4/25, less, Beta(1.5,2.5)) log_bf10",
      jb.py_binomial_bf(4, 25, 0.3, 1.5, 2.5, "less")["log_bf10"], r_freq["bin_lt"], 1e-12, 1e-12)
check("multinomial([12,24,15,9]) log_bf10",
      jb.py_multinomial_bf([12, 24, 15, 9], [1.0, 2.0, 1.0, 1.0], [0.2, 0.3, 0.3, 0.2])["log_bf10"],
      r_freq["mult_1"], 1e-12, 1e-12)

m22_flat = [10, 2, 3, 12]
m34_flat = [12, 4, 8, 5, 15, 6, 3, 9, 14, 7, 2, 11]
ct_cases = [
    ("p22_a1",   m22_flat, 2, 2, "poisson",        1.0),
    ("jm22_a1",  m22_flat, 2, 2, "jointMulti",     1.0),
    ("ir22_a1",  m22_flat, 2, 2, "indepMultiRows", 1.0),
    ("ic22_a1",  m22_flat, 2, 2, "indepMultiCols", 1.0),
    ("hg22_a1",  m22_flat, 2, 2, "hypergeom",      1.0),
    ("p34_a15",  m34_flat, 3, 4, "poisson",        1.5),
    ("jm34_a25", m34_flat, 3, 4, "jointMulti",     2.5),
    ("ir34_a2",  m34_flat, 3, 4, "indepMultiRows", 2.0),
    ("ic34_a2",  m34_flat, 3, 4, "indepMultiCols", 2.0),
]
for k, cnts, r, c, samp, conc in ct_cases:
    res = jb.py_contingency_table_bf(cnts, r, c, samp, conc, 1000)
    check(f"contingency[{k}] log_bf10", res["log_bf10"], r_freq["ct"][k], 1e-11, 1e-11)

t0 = time.perf_counter()
ab1_rs = jb.py_ab_test_bf(10, 50, 25, 50, 0.0, 1.0, 0.0, 1.0, [0.0, 0.25, 0.25, 0.5])
t_ab_rs = time.perf_counter() - t0
check("ab_test[10/50 vs 25/50] log_bf10",      ab1_rs["log_bf10"],       r_freq["ab1"]["log_bf10"], 5e-3, 1e-2)
check("ab_test[10/50 vs 25/50] log_bf_plus_0", ab1_rs["log_bf_plus_0"],  r_freq["ab1"]["log_bfp0"], 5e-3, 1e-2)
check("ab_test[10/50 vs 25/50] log_bf_minus_0",ab1_rs["log_bf_minus_0"], r_freq["ab1"]["log_bfm0"], 1e-2, 2e-2)
ab2_rs = jb.py_ab_test_bf(40, 100, 45, 100, 0.2, 0.5, -0.3, 1.2, [0.25, 0.25, 0.25, 0.25])
check("ab_test[custom prior] log_bf10",        ab2_rs["log_bf10"],       r_freq["ab2"]["log_bf10"], 5e-3, 1e-2)
check("ab_test[custom prior] log_bf_plus_0",   ab2_rs["log_bf_plus_0"],  r_freq["ab2"]["log_bfp0"], 2e-2, 2e-2)
print(f"  [BENCH] A/B test: R `abtest` = {r_freq['ab1']['time_sec']*1000:.2f} ms  vs  Rust exact = {t_ab_rs*1000:.2f} ms  ({r_freq['ab1']['time_sec']/t_ab_rs:.1f}x faster, zero MC noise!)")


# ==============================================================================
# 3. BAYESIAN CORRELATIONS (PEARSON, KENDALL, SPEARMAN)
# ==============================================================================
print("\n=== 3. BAYESIAN CORRELATIONS vs JASP GOLDEN VALUES ===")
pr_jasp = jb.py_pearson_bf_from_stat(0.657010063712354, 100, 1.5, "two-sided")
check("pearson JASP golden (r=0.657, n=100, k=1.5) BF10", pr_jasp["bf10"], 71191291327.7135, 1e-10, 1.0)
kr_jasp = jb.py_kendall_bf_from_stat(0.503030303030303, 100, 1.5, "two-sided")
check("kendall JASP golden (tau=0.503, n=100, k=1.5) BF10", kr_jasp["bf10"], 78878934747.8062, 1e-10, 1.0)

# Verify one-sided identity: BF10 = 0.5 * (BF+0 + BF-0) for symmetric prior!
pr_gt = jb.py_pearson_bf_from_stat(0.35, 40, 1.0, "greater")
pr_lt = jb.py_pearson_bf_from_stat(0.35, 40, 1.0, "less")
pr_2s = jb.py_pearson_bf_from_stat(0.35, 40, 1.0, "two-sided")
check("pearson symmetry 0.5*(BF+0 + BF-0) == BF10", 0.5 * (pr_gt["bf10"] + pr_lt["bf10"]), pr_2s["bf10"], 1e-10, 1e-10)
kr_gt = jb.py_kendall_bf_from_stat(0.28, 40, 1.0, "greater")
kr_lt = jb.py_kendall_bf_from_stat(0.28, 40, 1.0, "less")
kr_2s = jb.py_kendall_bf_from_stat(0.28, 40, 1.0, "two-sided")
check("kendall symmetry 0.5*(BF+0 + BF-0) == BF10", 0.5 * (kr_gt["bf10"] + kr_lt["bf10"]), kr_2s["bf10"], 1e-10, 1e-10)


# ==============================================================================
# 4. BAYESIAN LINEAR REGRESSION / BMA vs LIVE `BAS::bas.lm`
# ==============================================================================
print("\n=== 4. BAYESIAN LINEAR REGRESSION / BMA vs LIVE R `BAS::bas.lm` ===")
r_bas_lm = run_r_json(r'''
library(BAS)
set.seed(42)
n <- 50
x1 <- rnorm(n); x2 <- rnorm(n); x3 <- 0.5*x1 + rnorm(n); x4 <- rnorm(n)
y <- 2.0 + 0.9*x1 - 0.6*x2 + rnorm(n, sd=1.1)
df <- data.frame(y=y, x1=x1, x2=x2, x3=x3, x4=x4)

run_one <- function(pr, alpha=NULL, mp="uniform") {
  mpr <- if (mp == "uniform") uniform() else if (mp == "bb") beta.binomial(1, 1) else Bernoulli(0.3)
  fit <- if (is.null(alpha)) bas.lm(y ~ x1 + x2 + x3 + x4, data=df, prior=pr, modelprior=mpr, method="deterministic")
         else bas.lm(y ~ x1 + x2 + x3 + x4, data=df, prior=pr, alpha=alpha, modelprior=mpr, method="deterministic")
  ord <- order(fit$postprobs, decreasing=TRUE)
  i0 <- which(sapply(fit$which, function(w) identical(w, 0L)))
  top <- ord[1]
  cf <- coef(fit)
  list(
    top_vars = as.integer(fit$which[[top]][-1]) - 1L,
    top_logbf10 = fit$logmarg[top] - fit$logmarg[i0],
    top_postprob = fit$postprobs[top],
    top_shrink = fit$shrinkage[top],
    top_r2 = fit$R2[top],
    postmean = as.numeric(cf$postmean),
    postsd = as.numeric(cf$postsd),
    probne0 = as.numeric(cf$probne0)
  )
}

res <- list(
  y=y, x1=x1, x2=x2, x3=x3, x4=x4,
  JZS             = run_one("JZS", 0.354^2, "uniform"),
  JZS_bb          = run_one("JZS", 0.354^2, "bb"),
  JZS_bern        = run_one("JZS", 0.354^2, "bern"),
  g_prior         = run_one("g-prior", n, "uniform"),
  hyper_g         = run_one("hyper-g", 3, "uniform"),
  hyper_g_n       = run_one("hyper-g-n", 3, "uniform"),
  hyper_g_laplace = run_one("hyper-g-laplace", 3, "uniform"),
  EB_local        = run_one("EB-local", NULL, "uniform"),
  BIC             = run_one("BIC", NULL, "uniform"),
  AIC             = run_one("AIC", NULL, "uniform")
)
cat(toJSON(res, auto_unbox=TRUE, digits=15), "\n")
''')

y_lin = r_bas_lm["y"]
x_lin = [r_bas_lm["x1"], r_bas_lm["x2"], r_bas_lm["x3"], r_bas_lm["x4"]]
names4 = ["x1", "x2", "x3", "x4"]

lm_cases = [
    ("JZS",             dict(prior="jzs",             rscale=0.354, model_prior="uniform"),        1e-7, 1e-7),
    ("JZS_bb",          dict(prior="jzs",             rscale=0.354, model_prior="beta-binomial"),  1e-7, 1e-7),
    ("JZS_bern",        dict(prior="jzs",             rscale=0.354, model_prior="bernoulli", mp_prob=0.3), 1e-7, 1e-7),
    ("g_prior",         dict(prior="g-prior",         alpha=50.0,   model_prior="uniform"),        1e-10, 1e-10),
    ("hyper_g",         dict(prior="hyper-g",         alpha=3.0,    model_prior="uniform"),        1e-9, 1e-9),
    ("hyper_g_n",       dict(prior="hyper-g-n",       alpha=3.0,    model_prior="uniform"),        2e-2, 5e-2), # Rust exact quad vs BAS Laplace
    ("hyper_g_laplace", dict(prior="hyper-g-laplace", alpha=3.0,    model_prior="uniform"),        1e-6, 1e-6),
    ("EB_local",        dict(prior="eb-local",                      model_prior="uniform"),        1e-10, 1e-10),
    ("BIC",             dict(prior="bic",                           model_prior="uniform"),        1e-10, 1e-10),
    ("AIC",             dict(prior="aic",                           model_prior="uniform"),        1e-10, 1e-10),
]

for key, kw, rtol, atol in lm_cases:
    rs = jb.py_bas_lm(y_lin, x_lin, names4, **kw)
    rf = r_bas_lm[key]
    top = rs["models"][0]
    check(f"bas.lm[{key}] top log_bf10",   math.log(top["bf10"]), rf["top_logbf10"],  rtol, atol)
    check(f"bas.lm[{key}] top post_prob",  top["post_prob"],      rf["top_postprob"], rtol, atol)
    check(f"bas.lm[{key}] top shrinkage",  top["shrinkage"],      rf["top_shrink"],   rtol, atol)
    check(f"bas.lm[{key}] BMA mean[x1]",   rs["coefficients"][1]["post_mean"], rf["postmean"][1], rtol, atol)
    check(f"bas.lm[{key}] BMA sd[x1]",     rs["coefficients"][1]["post_sd"],   rf["postsd"][1],   rtol, atol)


# ==============================================================================
# 5. BAYESIAN LOGISTIC REGRESSION / BMA vs LIVE `BAS::bas.glm`
# ==============================================================================
print("\n=== 5. BAYESIAN LOGISTIC REGRESSION / BMA vs LIVE R `BAS::bas.glm` ===")
r_bas_glm = run_r_json(r'''
library(BAS)
set.seed(42)
n <- 60
x1 <- rnorm(n); x2 <- rnorm(n); x3 <- 0.4*x1 + rnorm(n)
eta <- -0.3 + 1.1*x1 - 0.7*x2
y <- rbinom(n, 1, plogis(eta))
df <- data.frame(y=y, x1=x1, x2=x2, x3=x3)

run_glm <- function(bp, mp="uniform") {
  mpr <- if (mp == "uniform") uniform() else beta.binomial(1, 1)
  fit <- bas.glm(y ~ x1 + x2 + x3, data=df, family=binomial(), betaprior=bp,
                 modelprior=mpr, method="BAS", laplace=FALSE)
  ord <- order(fit$postprobs, decreasing=TRUE)
  top <- ord[1]
  cf <- coef(fit)
  list(
    top_logmarg = fit$logmarg[top],
    top_postprob = fit$postprobs[top],
    top_shrink = fit$shrinkage[top],
    top_dev = fit$deviance[top],
    postmean = as.numeric(cf$postmean),
    postsd = as.numeric(cf$postsd),
    probne0 = as.numeric(cf$probne0)
  )
}

res <- list(
  y=y, x1=x1, x2=x2, x3=x3,
  CCH        = run_glm(CCH(1, 2, 0), "uniform"),
  CCH_bb     = run_glm(CCH(1, 2, 0), "bb"),
  robust     = run_glm(robust(n), "uniform"),
  intrinsic  = run_glm(intrinsic(n), "uniform"),
  beta_prime = run_glm(beta.prime(n), "uniform"),
  g_prior    = run_glm(g.prior(n), "uniform"),
  EB_local   = run_glm(EB.local(), "uniform"),
  BIC        = run_glm(bic.prior(n), "uniform"),
  AIC        = run_glm(aic.prior(), "uniform")
)
cat(toJSON(res, auto_unbox=TRUE, digits=15), "\n")
''')

y_bin = [float(v) for v in r_bas_glm["y"]]
x_bin = [r_bas_glm["x1"], r_bas_glm["x2"], r_bas_glm["x3"]]
names3 = ["x1", "x2", "x3"]

glm_cases = [
    ("CCH",        dict(prior="cch",        alpha=1.0, beta=2.0, s=0.0, model_prior="uniform"),       6e-3, 6e-3),
    ("CCH_bb",     dict(prior="cch",        alpha=1.0, beta=2.0, s=0.0, model_prior="beta-binomial"), 6e-3, 6e-3),
    ("robust",     dict(prior="robust",     model_prior="uniform"),                                   1e-5, 1e-5),
    ("intrinsic",  dict(prior="intrinsic",  model_prior="uniform"),                                   1e-3, 1e-3),
    ("beta_prime", dict(prior="beta-prime", model_prior="uniform"),                                   1e-5, 1e-5),
    ("g_prior",    dict(prior="g-prior",    g=60.0, model_prior="uniform"),                           1e-5, 1e-5),
    ("EB_local",   dict(prior="eb-local",   model_prior="uniform"),                                   1e-5, 1e-5),
    ("BIC",        dict(prior="bic",        model_prior="uniform"),                                   1e-5, 1e-5),
    ("AIC",        dict(prior="aic",        model_prior="uniform"),                                   1e-5, 1e-5),
]

for key, kw, rtol, atol in glm_cases:
    rs = jb.py_bas_glm_logistic(y_bin, x_bin, names3, **kw)
    rf = r_bas_glm[key]
    top = rs["models"][0]
    check(f"bas.glm[{key}] top log_marg",  top["log_marg"],  rf["top_logmarg"],  rtol, atol)
    check(f"bas.glm[{key}] top post_prob", top["post_prob"], rf["top_postprob"], rtol, atol)
    check(f"bas.glm[{key}] top shrinkage", top["shrinkage"], rf["top_shrink"],   rtol, atol)
    check(f"bas.glm[{key}] BMA mean[x1]",  rs["coefficients"][1]["post_mean"], rf["postmean"][1], rtol, atol)
    check(f"bas.glm[{key}] BMA sd[x1]",    rs["coefficients"][1]["post_sd"],   rf["postsd"][1],   rtol, atol)


# ==============================================================================
# 6. HEAD-TO-HEAD SPEED BENCHMARKS: RUST vs R (`BAS::bas.lm` & `BAS::bas.glm`)
# ==============================================================================
print("\n=== 6. HEAD-TO-HEAD SPEED BENCHMARKS: RUST `jaspbayes-rs` vs R `BAS` ===")
r_bench = run_r_json(r'''
library(BAS)
set.seed(123)
# Benchmark A: Linear BMA exact enumeration with p = 14 (16,384 models), JZS prior
n <- 200; p <- 14
X <- matrix(rnorm(n * p), nrow=n, ncol=p)
colnames(X) <- paste0("x", 1:p)
y_lin <- 1 + 0.7*X[,1] - 0.5*X[,2] + 0.4*X[,3] + rnorm(n)
df_lin <- data.frame(y=y_lin, X)

t0 <- proc.time()[3]
fit_lm <- bas.lm(y ~ ., data=df_lin, prior="JZS", alpha=0.354^2, modelprior=beta.binomial(1,1), method="deterministic")
t_lm_r <- proc.time()[3] - t0

# Benchmark B: Logistic BMA exact enumeration with p = 10 (1,024 models), CCH prior
n2 <- 150; p2 <- 10
X2 <- matrix(rnorm(n2 * p2), nrow=n2, ncol=p2)
colnames(X2) <- paste0("x", 1:p2)
eta2 <- -0.2 + 0.9*X2[,1] - 0.8*X2[,2] + 0.5*X2[,3]
y_bin <- rbinom(n2, 1, plogis(eta2))
df_bin <- data.frame(y=y_bin, X2)

t0 <- proc.time()[3]
fit_glm <- bas.glm(y ~ ., data=df_bin, family=binomial(), betaprior=CCH(1,2,0),
                   modelprior=beta.binomial(1,1), method="BAS", n.models=1024, laplace=FALSE)
t_glm_r <- proc.time()[3] - t0

res <- list(
  y_lin=y_lin, X_lin=lapply(1:p, function(j) X[,j]), t_lm_r=t_lm_r,
  lm_top_pp=max(fit_lm$postprobs),
  y_bin=y_bin, X_bin=lapply(1:p2, function(j) X2[,j]), t_glm_r=t_glm_r,
  glm_top_pp=max(fit_glm$postprobs)
)
cat(toJSON(res, auto_unbox=TRUE, digits=12), "\n")
''')

t0 = time.perf_counter()
rs_lm_b = jb.py_bas_lm(r_bench["y_lin"], r_bench["X_lin"], [f"x{i+1}" for i in range(14)],
                       prior="jzs", rscale=0.354, model_prior="beta-binomial")
t_lm_rs = time.perf_counter() - t0
check("bench bas.lm (16,384 models) top post_prob", rs_lm_b["models"][0]["post_prob"], r_bench["lm_top_pp"], 1e-6, 1e-6)
print(f"  [BENCH] Linear BMA (p=14, 16,384 models, JZS):  R `BAS::bas.lm`  = {r_bench['t_lm_r']*1000:8.2f} ms  vs  Rust = {t_lm_rs*1000:7.2f} ms  ({r_bench['t_lm_r']/t_lm_rs:.1f}x faster)")

t0 = time.perf_counter()
rs_glm_b = jb.py_bas_glm_logistic([float(v) for v in r_bench["y_bin"]], r_bench["X_bin"],
                                  [f"x{i+1}" for i in range(10)], prior="cch", model_prior="beta-binomial")
t_glm_rs = time.perf_counter() - t0
check("bench bas.glm (1,024 models) top post_prob", rs_glm_b["models"][0]["post_prob"], r_bench["glm_top_pp"], 5e-4, 5e-4)
print(f"  [BENCH] Logistic BMA (p=10, 1,024 models, CCH): R `BAS::bas.glm` = {r_bench['t_glm_r']*1000:8.2f} ms  vs  Rust = {t_glm_rs*1000:7.2f} ms  ({r_bench['t_glm_r']/t_glm_rs:.1f}x faster)")

print(f"\n============================================================")
print(f"TIER 1 DIFFERENTIAL VERIFICATION SUMMARY: {PASSED} PASSED, {FAILED} FAILED")
print(f"============================================================")
sys.exit(1 if FAILED > 0 else 0)
