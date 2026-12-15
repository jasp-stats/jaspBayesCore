#' JZS Bayesian T-Test from Sufficient Statistics
#'
#' Computes the exact Jeffreys-Zellner-Siow (JZS) Bayes factor directly from a
#' t-statistic and sample size(s).
#'
#' @param t Observed t-statistic.
#' @param n1 Sample size of group 1 (or single sample / number of pairs).
#' @param n2 Optional sample size of group 2 for an independent-samples t-test.
#' @param rscale Cauchy prior scale parameter (default `sqrt(2) / 2`).
#' @param alternative Hypothesis direction: `"two-sided"`, `"greater"`, or `"less"`.
#'
#' @return A named list with `log_bf10`, `bf10`, `bf01`, `rel_error`, `t_stat`, `df`, and `n_eff`.
#' @examples
#' ttest_bf_from_stat(t = 2.5, n1 = 30)
#' ttest_bf_from_stat(t = 2.1, n1 = 25, n2 = 28, alternative = "greater")
#' @export
ttest_bf_from_stat <- function(
    t,
    n1,
    n2 = NULL,
    rscale = sqrt(2) / 2,
    alternative = "two-sided") {
  r_ttest_bf_from_stat(
    as.double(t),
    as.double(n1),
    n2,
    as.double(rscale),
    as.character(alternative)
  )
}

#' JZS Bayesian T-Test on Raw Data
#'
#' Computes a one-sample, paired, or independent-samples Bayesian t-test with a
#' default JZS Cauchy prior on standardized effect size.
#'
#' @param x Numeric vector of observations.
#' @param y Optional numeric vector for paired or independent-samples t-tests.
#' @param paired Logical; if `TRUE` and `y` is provided, performs a paired t-test.
#' @param mu0 Null hypothesis mean for one-sample t-test (default `0`).
#' @param rscale Cauchy prior scale parameter (default `sqrt(2) / 2`).
#' @param alternative Hypothesis direction: `"two-sided"`, `"greater"`, or `"less"`.
#'
#' @return A named list with `log_bf10`, `bf10`, `bf01`, `rel_error`, `t_stat`, `df`, and `n_eff`.
#' @examples
#' ttest_bf(c(1.2, 2.1, 1.8, 2.5, 1.9, 2.3))
#' @export
ttest_bf <- function(
    x,
    y = NULL,
    paired = FALSE,
    mu0 = 0,
    rscale = sqrt(2) / 2,
    alternative = "two-sided") {
  r_ttest_bf(
    as_double_nocopy(x, "x"),
    if (is.null(y)) NULL else as_double_nocopy(y, "y"),
    isTRUE(paired),
    as.double(mu0),
    as.double(rscale),
    as.character(alternative)
  )
}

#' Informed Bayesian T-Test from Sufficient Statistics
#'
#' Evaluates a Bayesian t-test using an informed Cauchy, Student-t, or Normal prior
#' on the standardized effect size `delta`.
#'
#' @param t Observed t-statistic.
#' @param n1 Sample size of group 1 (or single sample).
#' @param n2 Optional sample size of group 2.
#' @param prior_type Prior family: `"cauchy"`, `"t"`, `"normal"`, or `"default"`.
#' @param location Prior location (mean/mode).
#' @param scale Prior scale (or standard deviation for `"normal"`).
#' @param df Degrees of freedom (used when `prior_type = "t"`).
#' @param alternative Hypothesis direction: `"two-sided"`, `"greater"`, or `"less"`.
#'
#' @return A named list with `log_bf10`, `bf10`, `bf01`, `rel_error`, `t_stat`, `df`, and `n_eff`.
#' @examples
#' informed_ttest_bf(t = 2.5, n1 = 30, prior_type = "t", location = 0.35, scale = 0.102, df = 3)
#' @export
informed_ttest_bf <- function(
    t,
    n1,
    n2 = NULL,
    prior_type = "cauchy",
    location = 0,
    scale = sqrt(2) / 2,
    df = 1,
    alternative = "two-sided") {
  r_informed_ttest_bf(
    as.double(t),
    as.double(n1),
    n2,
    as.character(prior_type),
    as.double(location),
    as.double(scale),
    as.double(df),
    as.character(alternative)
  )
}

#' Posterior Summary and Density Curves for Default JZS T-Test
#'
#' Computes exact posterior median, credible interval, Savage-Dickey densities at
#' `delta = 0`, and prior/posterior density curves for a default Cauchy JZS t-test.
#'
#' @param t Observed t-statistic.
#' @param n1 Sample size of group 1.
#' @param n2 Optional sample size of group 2.
#' @param rscale Cauchy prior scale parameter (default `sqrt(2) / 2`).
#' @param alternative Hypothesis direction: `"two-sided"`, `"greater"`, or `"less"`.
#' @param ci_level Credible interval probability mass (default `0.95`).
#' @param n_points Number of grid points for density curves (default `200`).
#'
#' @return A named list with `median`, `ci_lower`, `ci_upper`, `ci_level`,
#'   `prior_at_zero`, `posterior_at_zero`, `x`, `prior_density`, and `posterior_density`.
#' @examples
#' ttest_posterior_summary(t = 2.5, n1 = 30)
#' @export
ttest_posterior_summary <- function(
    t,
    n1,
    n2 = NULL,
    rscale = sqrt(2) / 2,
    alternative = "two-sided",
    ci_level = 0.95,
    n_points = 200L) {
  r_ttest_posterior_summary(
    as.double(t),
    as.double(n1),
    n2,
    as.double(rscale),
    as.character(alternative),
    as.double(ci_level),
    as.double(n_points)
  )
}

#' Posterior Summary and Density Curves for Informed Bayesian T-Test
#'
#' @inheritParams informed_ttest_bf
#' @param ci_level Credible interval probability mass (default `0.95`).
#' @param n_points Number of grid points for density curves (default `200`).
#'
#' @return A named list with `median`, `ci_lower`, `ci_upper`, `ci_level`,
#'   `prior_at_zero`, `posterior_at_zero`, `x`, `prior_density`, and `posterior_density`.
#' @examples
#' informed_posterior_summary(t = 2.5, n1 = 30, prior_type = "normal", location = 0.5, scale = 0.3)
#' @export
informed_posterior_summary <- function(
    t,
    n1,
    n2 = NULL,
    prior_type = "cauchy",
    location = 0,
    scale = sqrt(2) / 2,
    df = 1,
    alternative = "two-sided",
    ci_level = 0.95,
    n_points = 200L) {
  r_informed_posterior_summary(
    as.double(t),
    as.double(n1),
    n2,
    as.character(prior_type),
    as.double(location),
    as.double(scale),
    as.double(df),
    as.character(alternative),
    as.double(ci_level),
    as.double(n_points)
  )
}

#' Bayes Factor Robustness Curve over Cauchy Prior Widths
#'
#' Evaluates `BF10` in parallel across a grid of Cauchy prior widths `r_values`.
#'
#' @param t Observed t-statistic.
#' @param n1 Sample size of group 1.
#' @param n2 Optional sample size of group 2.
#' @param r_values Optional numeric vector of Cauchy scales; if `NULL`, uses a default
#'   50-point grid from `0.05` to `1.5` including standard JASP anchors.
#' @param alternative Hypothesis direction: `"two-sided"`, `"greater"`, or `"less"`.
#'
#' @return A `data.frame` with columns `rscales`, `log_bf10`, and `bf10`.
#' @examples
#' head(robustness_curve(t = 2.5, n1 = 30))
#' @export
robustness_curve <- function(
    t,
    n1,
    n2 = NULL,
    r_values = NULL,
    alternative = "two-sided") {
  res <- r_robustness_curve(
    as.double(t),
    as.double(n1),
    n2,
    if (is.null(r_values)) NULL else as_double_nocopy(r_values, "r_values"),
    as.character(alternative)
  )
  as_df(res)
}

#' Sequential Bayes Factor Trajectory (One-Sample T-Test)
#'
#' Computes cumulative JZS Bayes factors across prefixes `x[1:k]` in parallel.
#'
#' @param x Numeric vector of observations.
#' @param mu0 Null hypothesis mean (default `0`).
#' @param rscale Cauchy prior scale parameter (default `sqrt(2) / 2`).
#' @param alternative Hypothesis direction: `"two-sided"`, `"greater"`, or `"less"`.
#'
#' @return A `data.frame` with columns `n`, `log_bf10`, and `bf10`.
#' @examples
#' sequential_one_sample(c(0.5, 1.2, 0.9, 1.5, 1.1, 0.8))
#' @export
sequential_one_sample <- function(
    x,
    mu0 = 0,
    rscale = sqrt(2) / 2,
    alternative = "two-sided") {
  res <- r_sequential_one_sample(
    as_double_nocopy(x, "x"),
    as.double(mu0),
    as.double(rscale),
    as.character(alternative)
  )
  as_df(res)
}

#' Bayesian Equivalence T-Test
#'
#' Evaluates interval-null equivalence Bayes factors for standardized effect size
#' `delta` inside vs. outside `[lower, upper]`.
#'
#' @param t Observed t-statistic.
#' @param n1 Sample size of group 1.
#' @param n2 Optional sample size of group 2.
#' @param lower Lower equivalence bound on standardized effect size `delta`.
#' @param upper Upper equivalence bound on standardized effect size `delta`.
#' @param prior_type Prior family: `"default"`, `"cauchy"`, `"t"`, or `"normal"`.
#' @param location Prior location (for informed priors).
#' @param scale Prior scale (default `sqrt(2) / 2`).
#' @param df Degrees of freedom (for `"t"` prior).
#' @param alternative Hypothesis direction: `"two-sided"`, `"greater"`, or `"less"`.
#'
#' @return A named list with `prior_prob_in`, `prior_prob_out`, `post_prob_in`,
#'   `post_prob_out`, `bf_in_all`, `bf_out_all`, `bf_in_out`, `log_bf_in_out`,
#'   `log_bf10`, `t_stat`, `df`, and `n_eff`.
#' @examples
#' equivalence_ttest_bf(t = 0.25, n1 = 45, lower = -0.3, upper = 0.3)
#' @export
equivalence_ttest_bf <- function(
    t,
    n1,
    n2 = NULL,
    lower = -0.1,
    upper = 0.1,
    prior_type = "default",
    location = 0,
    scale = sqrt(2) / 2,
    df = 1,
    alternative = "two-sided") {
  r_equivalence_ttest_bf(
    as.double(t),
    as.double(n1),
    n2,
    as.double(lower),
    as.double(upper),
    as.character(prior_type),
    as.double(location),
    as.double(scale),
    as.double(df),
    as.character(alternative)
  )
}

#' Bayesian Mann-Whitney U and Wilcoxon Signed-Rank Test
#'
#' Parallel multi-chain latent-normal Gibbs sampler for non-parametric Bayesian
#' rank tests (van Doorn et al., 2020).
#'
#' @param x Numeric vector of observations.
#' @param y Optional numeric vector for paired Wilcoxon or independent Mann-Whitney.
#' @param paired Logical; if `TRUE` and `y` is given, computes paired differences `x - y`.
#' @param rscale Cauchy prior scale parameter (default `sqrt(2) / 2`).
#' @param alternative Hypothesis direction: `"two-sided"`, `"greater"`, or `"less"`.
#' @param n_samples Number of posterior draws per chain (default `1000`).
#' @param n_chains Number of parallel chains (default `5`).
#' @param seed Random seed (default `42`).
#'
#' @return A named list with `log_bf10`, `bf10`, `bf01`, `w_stat`, `r_hat`,
#'   `median`, `ci_lower`, and `ci_upper`.
#' @examples
#' wilcoxon_bf(c(1.2, 2.3, 1.9, 3.1, 2.4, 2.8), n_samples = 200, n_chains = 2)
#' @export
wilcoxon_bf <- function(
    x,
    y = NULL,
    paired = FALSE,
    rscale = sqrt(2) / 2,
    alternative = "two-sided",
    n_samples = 1000L,
    n_chains = 5L,
    seed = 42L) {
  r_wilcoxon_bf(
    as_double_nocopy(x, "x"),
    if (is.null(y)) NULL else as_double_nocopy(y, "y"),
    isTRUE(paired),
    as.double(rscale),
    as.character(alternative),
    as.double(n_samples),
    as.double(n_chains),
    as.double(seed)
  )
}
