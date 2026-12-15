#' Exact Bayesian Pearson Correlation from Sufficient Statistics
#'
#' Implements the exact Ly, Verhagen, & Wagenmakers (2016) stretched-Beta
#' Bayesian Pearson correlation test.
#'
#' @param r Observed sample Pearson correlation coefficient in `(-1, 1)`.
#' @param n Sample size (`>= 3`).
#' @param kappa Stretched-Beta prior width parameter (`> 0`, default `1`).
#' @param alternative Hypothesis direction: `"two-sided"`, `"greater"`, or `"less"`.
#' @param ci_level Credible interval probability mass (default `0.95`).
#'
#' @return A named list with `stat`, `n`, `kappa`, `log_bf10`, `bf10`, `bf01`,
#'   `post_median`, `ci_lower`, `ci_upper`, and `ci_level`.
#' @examples
#' pearson_bf_from_stat(r = 0.45, n = 50)
#' @export
pearson_bf_from_stat <- function(
    r,
    n,
    kappa = 1,
    alternative = "two-sided",
    ci_level = 0.95) {
  r_pearson_bf_from_stat(
    as.double(r),
    as.double(n),
    as.double(kappa),
    as.character(alternative),
    as.double(ci_level)
  )
}

#' Exact Bayesian Pearson Correlation on Raw Data
#'
#' @param x Numeric vector.
#' @param y Numeric vector of the same length as `x`.
#' @inheritParams pearson_bf_from_stat
#'
#' @return A named list with `stat`, `n`, `kappa`, `log_bf10`, `bf10`, `bf01`,
#'   `post_median`, `ci_lower`, `ci_upper`, and `ci_level`.
#' @examples
#' pearson_bf(c(1, 2, 3, 4, 5, 6), c(1.2, 1.9, 3.1, 3.8, 5.2, 6.1))
#' @export
pearson_bf <- function(
    x,
    y,
    kappa = 1,
    alternative = "two-sided",
    ci_level = 0.95) {
  r_pearson_bf(
    as_double_nocopy(x, "x"),
    as_double_nocopy(y, "y"),
    as.double(kappa),
    as.character(alternative),
    as.double(ci_level)
  )
}

#' Exact Bayesian Kendall's Tau Correlation from Sufficient Statistics
#'
#' Implements the van Doorn et al. (2018) stretched-Beta Bayesian Kendall's tau test.
#'
#' @param tau Observed Kendall's tau in `(-1, 1)`.
#' @param n Sample size (`>= 3`).
#' @param kappa Stretched-Beta prior width parameter (`> 0`, default `1`).
#' @param alternative Hypothesis direction: `"two-sided"`, `"greater"`, or `"less"`.
#' @param ci_level Credible interval probability mass (default `0.95`).
#'
#' @return A named list with `stat`, `n`, `kappa`, `log_bf10`, `bf10`, `bf01`,
#'   `post_median`, `ci_lower`, `ci_upper`, and `ci_level`.
#' @examples
#' kendall_bf_from_stat(tau = 0.35, n = 40)
#' @export
kendall_bf_from_stat <- function(
    tau,
    n,
    kappa = 1,
    alternative = "two-sided",
    ci_level = 0.95) {
  r_kendall_bf_from_stat(
    as.double(tau),
    as.double(n),
    as.double(kappa),
    as.character(alternative),
    as.double(ci_level)
  )
}

#' Exact Bayesian Kendall's Tau Correlation on Raw Data
#'
#' @param x Numeric vector.
#' @param y Numeric vector of the same length as `x`.
#' @inheritParams kendall_bf_from_stat
#'
#' @return A named list with `stat`, `n`, `kappa`, `log_bf10`, `bf10`, `bf01`,
#'   `post_median`, `ci_lower`, `ci_upper`, and `ci_level`.
#' @examples
#' kendall_bf(c(1, 2, 3, 4, 5, 6), c(1.2, 2.4, 2.9, 4.1, 5.0, 5.8))
#' @export
kendall_bf <- function(
    x,
    y,
    kappa = 1,
    alternative = "two-sided",
    ci_level = 0.95) {
  r_kendall_bf(
    as_double_nocopy(x, "x"),
    as_double_nocopy(y, "y"),
    as.double(kappa),
    as.character(alternative),
    as.double(ci_level)
  )
}

#' Bayesian Spearman's Rho Correlation (Latent-Normal Gibbs)
#'
#' Parallel multi-chain latent-normal Gibbs sampler for Bayesian Spearman's rho
#' (van Doorn et al., 2020).
#'
#' @param x Numeric vector.
#' @param y Numeric vector of the same length as `x`.
#' @param kappa Stretched-Beta prior width parameter (`> 0`, default `1`).
#' @param alternative Hypothesis direction: `"two-sided"`, `"greater"`, or `"less"`.
#' @param n_samples Posterior draws per chain (default `1000`).
#' @param n_chains Number of parallel chains (default `4`).
#' @param ci_level Credible interval probability mass (default `0.95`).
#' @param seed Random seed (default `42`).
#'
#' @return A named list with `stat`, `n`, `kappa`, `log_bf10`, `bf10`, `bf01`,
#'   `r_hat`, `post_median`, `ci_lower`, `ci_upper`, and `ci_level`.
#' @examples
#' spearman_bf(c(1, 2, 3, 4, 5, 6), c(1.2, 2.4, 2.9, 4.1, 5.0, 5.8), n_samples = 200, n_chains = 2)
#' @export
spearman_bf <- function(
    x,
    y,
    kappa = 1,
    alternative = "two-sided",
    n_samples = 1000L,
    n_chains = 4L,
    ci_level = 0.95,
    seed = 42L) {
  r_spearman_bf(
    as_double_nocopy(x, "x"),
    as_double_nocopy(y, "y"),
    as.double(kappa),
    as.character(alternative),
    as.double(n_samples),
    as.double(n_chains),
    as.double(ci_level),
    as.double(seed)
  )
}
