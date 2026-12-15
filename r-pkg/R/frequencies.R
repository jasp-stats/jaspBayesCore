#' Exact Bayesian Binomial Test
#'
#' Computes exact Bayes factors and Beta posterior summaries for a binomial
#' proportion against point null `theta0`.
#'
#' @param successes Number of observed successes.
#' @param trials Total number of trials.
#' @param theta0 Null hypothesis proportion (default `0.5`).
#' @param prior_a Beta prior alpha parameter (default `1`).
#' @param prior_b Beta prior beta parameter (default `1`).
#' @param alternative Hypothesis direction: `"two-sided"`, `"greater"`, or `"less"`.
#' @param ci_level Credible interval probability mass (default `0.95`).
#'
#' @return A named list containing `log_bf10`, `bf10`, `bf01`, posterior Beta
#'   parameters, mean, median, and credible interval.
#' @examples
#' binomial_bf(successes = 15, trials = 20, theta0 = 0.5)
#' @export
binomial_bf <- function(
    successes,
    trials,
    theta0 = 0.5,
    prior_a = 1,
    prior_b = 1,
    alternative = "two-sided",
    ci_level = 0.95) {
  r_binomial_bf(
    as.double(successes),
    as.double(trials),
    as.double(theta0),
    as.double(prior_a),
    as.double(prior_b),
    as.character(alternative),
    as.double(ci_level)
  )
}

#' Exact Bayesian Multinomial Test
#'
#' Evaluates an exact Dirichlet-Multinomial Bayes factor against null expected
#' category proportions `thetas`.
#'
#' @param counts Non-negative integer vector of observed category counts.
#' @param alphas Optional numeric vector of Dirichlet concentration parameters
#'   (defaults to all `1.0`).
#' @param thetas Optional numeric vector of null expected proportions
#'   (defaults to uniform `1 / k`).
#' @param ci_level Credible interval probability mass (default `0.95`).
#'
#' @return A named list with `total_count`, `log_bf10`, `bf10`, `bf01`, `ci_level`,
#'   and a `categories` `data.frame`.
#' @examples
#' multinomial_bf(c(20, 15, 5))
#' @export
multinomial_bf <- function(
    counts,
    alphas = NULL,
    thetas = NULL,
    ci_level = 0.95) {
  res <- r_multinomial_bf(
    counts,
    if (is.null(alphas)) NULL else as_double_nocopy(alphas, "alphas"),
    if (is.null(thetas)) NULL else as_double_nocopy(thetas, "thetas"),
    as.double(ci_level)
  )
  res$categories <- as_df(res$categories)
  res
}

#' Exact Bayesian Contingency Table Test (Gunel & Dickey, 1974)
#'
#' Evaluates exact Bayes factors for contingency tables across all four Gunel &
#' Dickey sampling plans (`"poisson"`, `"jointMulti"`, `"indepMultiRows"`,
#' `"indepMultiCols"`, and `"hypergeom"`), matching `BayesFactor::contingencyTableBF`.
#'
#' @param counts Either a 2D integer/numeric `matrix` or `table` of cell counts,
#'   or a flat row-major vector of counts (when `rows` and `cols` are supplied).
#' @param rows Number of rows (inferred automatically when `counts` is a matrix/table).
#' @param cols Number of columns (inferred automatically when `counts` is a matrix/table).
#' @param sampling Sampling plan: `"poisson"`, `"jointMulti"`, `"indepMultiRows"`,
#'   `"indepMultiCols"`, or `"hypergeom"`.
#' @param prior_concentration Prior concentration parameter `a` (default `1`).
#' @param posterior_samples Number of draws for 2x2 log odds ratio / Cramer's V
#'   summaries (default `10000`).
#' @param ci_level Credible interval probability mass (default `0.95`).
#' @param seed Random seed (default `42`).
#'
#' @return A named list with `rows`, `cols`, `total_count`, `prior_concentration`,
#'   `log_bf10`, `bf10`, `bf01`, `log_odds_ratio`, and `cramers_v`.
#' @examples
#' m <- matrix(c(10, 3, 2, 12), nrow = 2, byrow = TRUE)
#' contingency_table_bf(m, sampling = "poisson")
#' @export
contingency_table_bf <- function(
    counts,
    rows = NULL,
    cols = NULL,
    sampling = "poisson",
    prior_concentration = 1,
    posterior_samples = 10000L,
    ci_level = 0.95,
    seed = 42L) {
  if (is.matrix(counts) || is.table(counts)) {
    dm <- dim(counts)
    if (length(dm) != 2L) {
      stop("`counts` matrix/table must be 2-dimensional.", call. = FALSE)
    }
    rows <- dm[1L]
    cols <- dm[2L]
    # Convert R column-major matrix to row-major vector expected by core.
    flat_counts <- as.vector(t(counts))
  } else {
    if (is.null(rows) || is.null(cols)) {
      stop("`rows` and `cols` are required when `counts` is a flat vector.", call. = FALSE)
    }
    flat_counts <- counts
  }
  r_contingency_table_bf(
    flat_counts,
    as.double(rows),
    as.double(cols),
    as.character(sampling),
    as.double(prior_concentration),
    as.double(posterior_samples),
    as.double(ci_level),
    as.double(seed)
  )
}

#' Deterministic Exact Bayesian A/B Test
#'
#' Computes exact nested-quadrature Bayes factors (`BF10`, `BF+0`, `BF-0`),
#' posterior model probabilities, and posterior log odds ratio summaries matching
#' `abtest::ab_test` with zero Monte Carlo variance.
#'
#' @param y1 Successes in group 1 (control).
#' @param n1 Trials in group 1.
#' @param y2 Successes in group 2 (treatment).
#' @param n2 Trials in group 2.
#' @param mu_psi Prior mean on log odds ratio `psi` (default `0`).
#' @param sigma_psi Prior SD on `psi` (default `1`).
#' @param mu_beta Prior mean on baseline log-odds `beta` (default `0`).
#' @param sigma_beta Prior SD on `beta` (default `1`).
#' @param prior_probs Optional numeric vector of length 4 giving prior model
#'   probabilities for `c(H1, H+, H-, H0)` (default `c(0, 0.25, 0.25, 0.5)`).
#' @param ci_level Credible interval probability mass (default `0.95`).
#'
#' @return A named list with log and linear Bayes factors, named `post_probs`,
#'   and posterior summaries of `psi`.
#' @examples
#' ab_test_bf(y1 = 10, n1 = 50, y2 = 25, n2 = 50)
#' @export
ab_test_bf <- function(
    y1,
    n1,
    y2,
    n2,
    mu_psi = 0,
    sigma_psi = 1,
    mu_beta = 0,
    sigma_beta = 1,
    prior_probs = NULL,
    ci_level = 0.95) {
  res <- r_ab_test_bf(
    as.double(y1),
    as.double(n1),
    as.double(y2),
    as.double(n2),
    as.double(mu_psi),
    as.double(sigma_psi),
    as.double(mu_beta),
    as.double(sigma_beta),
    if (is.null(prior_probs)) NULL else as_double_nocopy(prior_probs, "prior_probs"),
    as.double(ci_level)
  )
  names(res$post_probs) <- c("H1", "H+", "H-", "H0")
  res
}
