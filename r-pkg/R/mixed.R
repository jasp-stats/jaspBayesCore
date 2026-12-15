wrap_mixed_fit <- function(ptr) {
  raw <- r_mixed_fit_summary(ptr)
  raw$fixed_effects <- as_df(raw$fixed_effects)
  raw$stanova_deviations <- lapply(raw$stanova_deviations, function(t) {
    t$rows <- as_df(t$rows)
    t
  })
  raw$stanova_marginal_means <- lapply(raw$stanova_marginal_means, function(t) {
    t$rows <- as_df(t$rows)
    t
  })
  raw$var_corr <- lapply(raw$var_corr, function(g) {
    if (is.matrix(g$correlations) && length(g$term_names) == nrow(g$correlations)) {
      dimnames(g$correlations) <- list(g$term_names, g$term_names)
    }
    g
  })
  raw$ranef <- lapply(raw$ranef, function(g) {
    if (is.matrix(g$estimates) &&
        length(g$group_levels) == nrow(g$estimates) &&
        length(g$term_names) == ncol(g$estimates)) {
      dimnames(g$estimates) <- list(g$group_levels, g$term_names)
    }
    g
  })
  raw$ptr <- ptr
  structure(raw, class = "jasp_mixed_fit")
}

wrap_emmeans_result <- function(ptr) {
  raw <- r_emmeans_to_list(ptr)
  raw$rows <- as_df(raw$rows)
  raw$ptr <- ptr
  structure(raw, class = "jasp_emmeans")
}

#' Fit a Bayesian Linear Mixed Model (`BLMM`)
#'
#' Fits a Gaussian Bayesian Linear Mixed Model using pure-Rust analytic gradients
#' and parallel `nuts-rs` HMC/NUTS sampling, matching `rstanarm` + `stanova` +
#' `loo` + `emmeans`.
#'
#' @param y Numeric response vector.
#' @param random_effects Character vector of grouping variable names (for random
#'   intercepts) or list of specs `list(group_var = ..., include_intercept = TRUE,
#'   slope_terms = character(0), correlated = TRUE)`.
#' @param fixed_factors Named list of fixed categorical factors.
#' @param random_factors Named list of random grouping factors.
#' @param covariates Named list of continuous covariates.
#' @param fixed_terms Character vector (e.g. `c("A", "B", "A:B")`) or list of
#'   character vectors specifying fixed effect terms.
#' @param include_intercept Logical; include global intercept (default `TRUE`).
#' @param prune_inestimable_slopes Logical; automatically prune non-estimable
#'   random slopes (default `TRUE`).
#' @param chains Number of parallel NUTS chains (default `3`).
#' @param iter Total iterations per chain including warmup (default `4000`).
#' @param warmup Warmup iterations per chain (default `2000`).
#' @param adapt_delta Target acceptance rate (default `0.80`).
#' @param max_treedepth Maximum NUTS tree depth (default `10`).
#' @param ci_level Credible interval probability mass (default `0.95`).
#' @param use_low_rank_mass_matrix Logical; use low-rank mass-matrix adaptation
#'   for moderate dimensions (default `TRUE`).
#' @param seed Random seed (default `1`).
#'
#' @return An object of S3 class `"jasp_mixed_fit"` containing `fixed_effects`,
#'   `stanova_deviations`, `stanova_marginal_means`, `var_corr`, `ranef`,
#'   `aux_summary`, `fit_stats` (WAIC & PSIS-LOO), `diagnostics`, `pruned_slopes`,
#'   and an opaque Rust handle for [emmeans_fit()] and [emtrends_fit()].
#' @examples
#' set.seed(1)
#' subj <- rep(paste0("s", 1:8), each = 6)
#' cond <- rep(c("A", "B"), times = 24)
#' y <- rnorm(48, mean = ifelse(cond == "B", 1, 0), sd = 0.5)
#' fit <- fit_blmm(
#'   y = y,
#'   random_effects = list("subj"),
#'   fixed_factors = list(cond = cond),
#'   random_factors = list(subj = subj),
#'   fixed_terms = c("cond"),
#'   chains = 2, iter = 300, warmup = 150
#' )
#' fit$fixed_effects
#' @export
fit_blmm <- function(
    y,
    random_effects,
    fixed_factors = list(),
    random_factors = list(),
    covariates = list(),
    fixed_terms = list(),
    include_intercept = TRUE,
    prune_inestimable_slopes = TRUE,
    chains = 3L,
    iter = 4000L,
    warmup = 2000L,
    adapt_delta = 0.80,
    max_treedepth = 10L,
    ci_level = 0.95,
    use_low_rank_mass_matrix = TRUE,
    seed = 1L) {
  ptr <- r_fit_blmm(
    as_double_nocopy(y, "y"),
    random_effects,
    normalize_factor_list(fixed_factors, "fixed_factors"),
    normalize_factor_list(random_factors, "random_factors"),
    normalize_cov_list(covariates, "covariates"),
    fixed_terms,
    isTRUE(include_intercept),
    isTRUE(prune_inestimable_slopes),
    as.double(chains),
    as.double(iter),
    as.double(warmup),
    as.double(adapt_delta),
    as.double(max_treedepth),
    as.double(ci_level),
    isTRUE(use_low_rank_mass_matrix),
    as.double(seed)
  )
  wrap_mixed_fit(ptr)
}

#' Fit a Bayesian Generalized Linear Mixed Model (`BGLMM`)
#'
#' Fits a Bayesian GLMM across all 8 JASP families (`"gaussian"`, `"bernoulli"`,
#' `"binomial"`, `"poisson"`, `"negative_binomial"`, `"gamma"`,
#' `"inverse_gaussian"`, `"beta"`) and their valid link functions.
#'
#' @inheritParams fit_blmm
#' @param family GLM distribution family (default `"bernoulli"`).
#' @param link Optional link function name; if `NULL`, uses the family's canonical link.
#' @param trials_col Optional covariate column name containing binomial trial counts
#'   (required when `family = "binomial"`).
#'
#' @return An object of S3 class `"jasp_mixed_fit"`.
#' @examples
#' set.seed(1)
#' subj <- rep(paste0("s", 1:8), each = 6)
#' cond <- rep(c("A", "B"), times = 24)
#' y <- as.numeric(runif(48) < plogis(ifelse(cond == "B", 1.2, -0.5)))
#' fit <- fit_bglmm(
#'   y = y,
#'   random_effects = list("subj"),
#'   family = "bernoulli",
#'   fixed_factors = list(cond = cond),
#'   random_factors = list(subj = subj),
#'   fixed_terms = c("cond"),
#'   chains = 2, iter = 300, warmup = 150
#' )
#' fit$fixed_effects
#' @export
fit_bglmm <- function(
    y,
    random_effects,
    family = "bernoulli",
    link = NULL,
    trials_col = NULL,
    fixed_factors = list(),
    random_factors = list(),
    covariates = list(),
    fixed_terms = list(),
    include_intercept = TRUE,
    prune_inestimable_slopes = TRUE,
    chains = 3L,
    iter = 4000L,
    warmup = 2000L,
    adapt_delta = 0.80,
    max_treedepth = 10L,
    ci_level = 0.95,
    use_low_rank_mass_matrix = TRUE,
    seed = 1L) {
  ptr <- r_fit_bglmm(
    as_double_nocopy(y, "y"),
    random_effects,
    as.character(family),
    if (is.null(link)) NULL else as.character(link),
    if (is.null(trials_col)) NULL else as.character(trials_col),
    normalize_factor_list(fixed_factors, "fixed_factors"),
    normalize_factor_list(random_factors, "random_factors"),
    normalize_cov_list(covariates, "covariates"),
    fixed_terms,
    isTRUE(include_intercept),
    isTRUE(prune_inestimable_slopes),
    as.double(chains),
    as.double(iter),
    as.double(warmup),
    as.double(adapt_delta),
    as.double(max_treedepth),
    as.double(ci_level),
    isTRUE(use_low_rank_mass_matrix),
    as.double(seed)
  )
  wrap_mixed_fit(ptr)
}

#' Extract Raw Fixed-Effect Posterior Draws from a Mixed Model Fit
#'
#' @param fit A `"jasp_mixed_fit"` object returned by [fit_blmm()] or [fit_bglmm()].
#'
#' @return A list of numeric matrices (one per chain, rows = draws, columns = fixed effects).
#' @export
mixed_fixed_draws <- function(fit) {
  if (!inherits(fit, "jasp_mixed_fit")) {
    stop("`fit` must be a `jasp_mixed_fit` object.", call. = FALSE)
  }
  chains <- r_mixed_fit_fixed_draws(fit$ptr)
  lapply(chains, function(mat) {
    if (is.matrix(mat) && ncol(mat) == length(fit$fixed_names)) {
      colnames(mat) <- fit$fixed_names
    }
    mat
  })
}

#' Compute Estimated Marginal Means (`emmeans`) for a Mixed Model Fit
#'
#' @param fit A `"jasp_mixed_fit"` object.
#' @param terms Character vector of factor/covariate names to compute marginal means over.
#' @param sd_factor Multiplier for covariate +/- SD reference grid (default `1`).
#' @param response_scale Logical; back-transform onto response scale (default `TRUE`).
#' @param ci_level Optional credible interval level (defaults to `fit$ci_level`).
#'
#' @return An object of S3 class `"jasp_emmeans"` with `rows` (`data.frame`),
#'   `draws` matrix, metadata, and an opaque Rust handle for [emmeans_contrasts()].
#' @export
emmeans_fit <- function(
    fit,
    terms,
    sd_factor = 1,
    response_scale = TRUE,
    ci_level = NULL) {
  if (!inherits(fit, "jasp_mixed_fit")) {
    stop("`fit` must be a `jasp_mixed_fit` object.", call. = FALSE)
  }
  ptr <- r_mixed_fit_emmeans(
    fit$ptr,
    as.character(terms),
    as.double(sd_factor),
    isTRUE(response_scale),
    ci_level
  )
  wrap_emmeans_result(ptr)
}

#' Compute Estimated Conditional Slopes (`emtrends`) for a Mixed Model Fit
#'
#' @param fit A `"jasp_mixed_fit"` object.
#' @param trend_var Name of the continuous covariate whose slope is evaluated.
#' @param by_vars Character vector of conditioning factor/covariate names.
#' @param sd_factor Multiplier for covariate +/- SD reference grid (default `1`).
#' @param ci_level Optional credible interval level (defaults to `fit$ci_level`).
#'
#' @return An object of S3 class `"jasp_emmeans"`.
#' @export
emtrends_fit <- function(
    fit,
    trend_var,
    by_vars = character(0),
    sd_factor = 1,
    ci_level = NULL) {
  if (!inherits(fit, "jasp_mixed_fit")) {
    stop("`fit` must be a `jasp_mixed_fit` object.", call. = FALSE)
  }
  ptr <- r_mixed_fit_emtrends(
    fit$ptr,
    as.character(trend_var),
    as.character(by_vars),
    as.double(sd_factor),
    ci_level
  )
  wrap_emmeans_result(ptr)
}

#' Evaluate Linear Contrasts on Estimated Marginal Means or Trends
#'
#' @param emm A `"jasp_emmeans"` object returned by [emmeans_fit()] or [emtrends_fit()].
#' @param specs Named list mapping contrast labels to numeric weight vectors of
#'   length `nrow(emm$rows)`.
#' @param ci_level Optional credible interval level (defaults to `emm$ci_level`).
#'
#' @return A `data.frame` with columns `name`, `median`, `mean`, `sd`,
#'   `hpd_lower`, and `hpd_upper`.
#' @export
emmeans_contrasts <- function(emm, specs, ci_level = NULL) {
  if (!inherits(emm, "jasp_emmeans")) {
    stop("`emm` must be a `jasp_emmeans` object.", call. = FALSE)
  }
  if (!is.list(specs) || is.null(names(specs)) || any(!nzchar(names(specs)))) {
    stop("`specs` must be a named list of numeric contrast weight vectors.", call. = FALSE)
  }
  specs_dbl <- lapply(specs, as_double_nocopy, name = "contrast weights")
  as_df(r_emmeans_contrasts(emm$ptr, specs_dbl, ci_level))
}

#' @export
print.jasp_mixed_fit <- function(x, ...) {
  cat(sprintf(
    "<jasp_mixed_fit> n_obs=%d, chains=%d, total_draws=%d, divergences=%d, max_rhat=%.3f, LOOIC=%.2f\n",
    x$n_obs,
    x$diagnostics$n_chains,
    x$diagnostics$total_draws,
    x$diagnostics$divergences,
    x$diagnostics$max_rhat,
    x$fit_stats$looic
  ))
  cat("\nFixed effects:\n")
  print(x$fixed_effects, row.names = FALSE)
  invisible(x)
}

#' @export
summary.jasp_mixed_fit <- function(object, ...) {
  print(object, ...)
}

#' @export
print.jasp_emmeans <- function(x, ...) {
  cat(sprintf(
    "<jasp_emmeans> terms=[%s], response_scale=%s, ci_level=%.2f\n",
    paste(x$terms, collapse = ", "),
    x$response_scale,
    x$ci_level
  ))
  print(x$rows, row.names = FALSE)
  invisible(x)
}
