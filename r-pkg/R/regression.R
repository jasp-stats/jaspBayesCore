#' Bayesian Linear Regression and Model Averaging (`BAS::bas.lm`)
#'
#' Performs parallel exact enumeration (or parallel MC3 MCMC for large predictor
#' sets) across all JASP/`BAS` coefficient and model priors.
#'
#' @param y Numeric response vector.
#' @param x Predictor matrix, `data.frame`, or list of numeric vectors.
#' @param names Optional character vector of predictor names (defaults to column
#'   names of `x` or `x1..xp`).
#' @param prior Coefficient prior: `"jzs"`, `"g-prior"`, `"hyper-g"`, `"hyper-g-n"`,
#'   `"hyper-g-laplace"`, `"eb-local"`, `"bic"`, or `"aic"`.
#' @param rscale JZS scale parameter (default `0.354`).
#' @param alpha Hyperparameter `alpha` for `g-prior` / `hyper-g*` priors (default `3`).
#' @param model_prior Model space prior: `"beta-binomial"`, `"uniform"`,
#'   `"bernoulli"`, `"castillo"`, or `"wilson"`.
#' @param mp_alpha Beta-binomial alpha parameter (default `1`).
#' @param mp_beta Beta-binomial beta parameter (default `1`).
#' @param mp_prob Bernoulli inclusion probability (default `0.5`).
#' @param mp_u Castillo prior hyperparameter `u` (default `1`).
#' @param mp_lambda Wilson prior hyperparameter `lambda` (default `1`).
#' @param include_always Optional 1-based integer predictor indices or predictor
#'   names forced into every model.
#' @param exact_max_p Maximum number of variable predictors for exact enumeration
#'   before switching to MC3 MCMC (default `16`).
#' @param mcmc_iterations MC3 iterations per chain when `p > exact_max_p` (default `10000`).
#' @param mcmc_chains Number of parallel MC3 chains (default `4`).
#' @param seed Random seed (default `42`).
#' @param ci_level Credible interval probability mass (default `0.95`).
#'
#' @return A named list with `n`, `n_predictors`, `n_models_evaluated`, `exact`,
#'   `models` (`data.frame` with list-column `predictors` of 1-based indices),
#'   and `coefficients` (`data.frame`).
#' @examples
#' set.seed(1)
#' x <- cbind(x1 = rnorm(40), x2 = rnorm(40))
#' y <- 1 + 1.5 * x[, 1] + rnorm(40, sd = 0.5)
#' res <- bas_lm(y, x)
#' res$coefficients
#' @export
bas_lm <- function(
    y,
    x,
    names = NULL,
    prior = "jzs",
    rscale = 0.354,
    alpha = 3,
    model_prior = "beta-binomial",
    mp_alpha = 1,
    mp_beta = 1,
    mp_prob = 0.5,
    mp_u = 1,
    mp_lambda = 1,
    include_always = NULL,
    exact_max_p = 16L,
    mcmc_iterations = 10000L,
    mcmc_chains = 4L,
    seed = 42L,
    ci_level = 0.95) {
  px <- normalize_predictor_matrix(x, names)
  inc <- normalize_include_always(include_always, px$names)
  res <- r_bas_lm(
    as_double_nocopy(y, "y"),
    px$cols,
    px$names,
    as.character(prior),
    as.double(rscale),
    as.double(alpha),
    as.character(model_prior),
    as.double(mp_alpha),
    as.double(mp_beta),
    as.double(mp_prob),
    as.double(mp_u),
    as.double(mp_lambda),
    inc,
    as.double(exact_max_p),
    as.double(mcmc_iterations),
    as.double(mcmc_chains),
    as.double(seed),
    as.double(ci_level)
  )
  res$models <- as_df(res$models)
  res$coefficients <- as_df(res$coefficients)
  res
}

#' Bayesian Logistic Regression and Model Averaging (`BAS::bas.glm`)
#'
#' Performs parallel damped IRLS + Schur-complement Wald BMA for binary logistic
#' regression across all JASP/`BAS` GLM priors.
#'
#' @param y Binary numeric response vector (`0` / `1`).
#' @param x Predictor matrix, `data.frame`, or list of numeric vectors.
#' @param names Optional character vector of predictor names.
#' @param prior Coefficient prior: `"cch"`, `"robust"`, `"intrinsic"`,
#'   `"beta-prime"`, `"g-prior"`, `"eb-local"`, `"bic"`, or `"aic"`.
#' @param alpha CCH `alpha` parameter (default `1`).
#' @param beta CCH `beta` parameter (default `2`).
#' @param s CCH `s` parameter (default `0`).
#' @param g Fixed `g` for `"g-prior"` (default `0`, meaning `g = n`).
#' @inheritParams bas_lm
#'
#' @return A named list with `n`, `n_predictors`, `n_models_evaluated`, `exact`,
#'   `models` (`data.frame`), and `coefficients` (`data.frame`).
#' @examples
#' set.seed(1)
#' x <- cbind(x1 = rnorm(50), x2 = rnorm(50))
#' y <- as.numeric(runif(50) < plogis(1.2 * x[, 1]))
#' res <- bas_glm_logistic(y, x)
#' res$coefficients
#' @export
bas_glm_logistic <- function(
    y,
    x,
    names = NULL,
    prior = "cch",
    alpha = 1,
    beta = 2,
    s = 0,
    g = 0,
    model_prior = "beta-binomial",
    mp_alpha = 1,
    mp_beta = 1,
    mp_prob = 0.5,
    mp_u = 1,
    mp_lambda = 1,
    include_always = NULL,
    exact_max_p = 13L,
    mcmc_iterations = 5000L,
    mcmc_chains = 4L,
    seed = 42L,
    ci_level = 0.95) {
  px <- normalize_predictor_matrix(x, names)
  inc <- normalize_include_always(include_always, px$names)
  res <- r_bas_glm_logistic(
    as_double_nocopy(y, "y"),
    px$cols,
    px$names,
    as.character(prior),
    as.double(alpha),
    as.double(beta),
    as.double(s),
    as.double(g),
    as.character(model_prior),
    as.double(mp_alpha),
    as.double(mp_beta),
    as.double(mp_prob),
    as.double(mp_u),
    as.double(mp_lambda),
    inc,
    as.double(exact_max_p),
    as.double(mcmc_iterations),
    as.double(mcmc_chains),
    as.double(seed),
    as.double(ci_level)
  )
  res$models <- as_df(res$models)
  res$coefficients <- as_df(res$coefficients)
  res
}
