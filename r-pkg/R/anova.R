#' Single Bayesian Linear Model Bayes Factor (`lmBF`)
#'
#' Computes the Rouder et al. (2012) JZS Bayes factor for a single linear /
#' ANOVA / ANCOVA / RM-ANOVA model against the intercept-only null model.
#'
#' @param y Numeric response vector.
#' @param fixed_factors Named list of fixed categorical factors (character/factor).
#' @param random_factors Named list of random categorical factors (e.g., subject).
#' @param covariates Named list of continuous numeric covariates.
#' @param terms Character vector (e.g. `c("A", "B", "A:B")`) or list of character
#'   vectors specifying model terms.
#' @param rscale_fixed Prior scale for fixed factors (default `0.5`).
#' @param rscale_random Prior scale for random factors (default `1.0`).
#' @param rscale_cont Prior scale for continuous covariates (default `sqrt(2) / 4`).
#' @param rscale_effects Optional named numeric vector or list of per-effect rscales.
#' @param method Integration method: `"auto"` or `"laplace"`.
#' @param iterations RQMC importance-sampling iterations for multi-block models (default `10000`).
#' @param seed Random seed (default `42`).
#'
#' @return A named list with `log_bf10`, `bf10`, `rel_error`, and `backend`.
#' @examples
#' y <- c(1.1, 1.4, 1.2, 2.5, 2.8, 2.6, 4.0, 4.2, 3.9)
#' grp <- rep(c("A", "B", "C"), each = 3)
#' lm_bf(y, fixed_factors = list(grp = grp), terms = c("grp"))
#' @export
lm_bf <- function(
    y,
    fixed_factors = list(),
    random_factors = list(),
    covariates = list(),
    terms = list(),
    rscale_fixed = 0.5,
    rscale_random = 1.0,
    rscale_cont = sqrt(2) / 4,
    rscale_effects = NULL,
    method = "auto",
    iterations = 10000L,
    seed = 42L) {
  r_lm_bf(
    as_double_nocopy(y, "y"),
    normalize_factor_list(fixed_factors, "fixed_factors"),
    normalize_factor_list(random_factors, "random_factors"),
    normalize_cov_list(covariates, "covariates"),
    terms,
    as.double(rscale_fixed),
    as.double(rscale_random),
    as.double(rscale_cont),
    rscale_effects,
    as.character(method),
    as.double(iterations),
    as.double(seed)
  )
}

#' Full Parallel Bayesian ANOVA / ANCOVA / RM-ANOVA (`anovaBF`)
#'
#' Evaluates the full model space and inclusion Bayes factors (`BF_incl` across
#' all models and matched models).
#'
#' @inheritParams lm_bf
#' @param nuisance_flags Optional logical vector matching `terms` indicating
#'   nuisance terms always included in every candidate model (e.g., `subject`).
#' @param model_prior Model prior: `"uniform"`, `"beta-binomial"`, or `"bernoulli"`.
#' @param prior_alpha Beta-binomial alpha parameter (default `1`).
#' @param prior_beta Beta-binomial beta parameter (default `1`).
#' @param prior_p Bernoulli inclusion probability (default `0.5`).
#' @param enforce_marginality Logical; enforce the principle of marginality for
#'   interactions (default `TRUE`).
#'
#' @return A named list with `models`, `effects_all_models`, and
#'   `effects_matched_models` (all `data.frame`s).
#' @examples
#' y <- c(1.1, 1.4, 1.2, 2.5, 2.8, 2.6, 4.0, 4.2, 3.9)
#' grp <- rep(c("A", "B", "C"), each = 3)
#' anova_bf(y, fixed_factors = list(grp = grp), terms = c("grp"))$models
#' @export
anova_bf <- function(
    y,
    fixed_factors = list(),
    random_factors = list(),
    covariates = list(),
    terms = list(),
    nuisance_flags = NULL,
    rscale_fixed = 0.5,
    rscale_random = 1.0,
    rscale_cont = sqrt(2) / 4,
    rscale_effects = NULL,
    model_prior = "uniform",
    prior_alpha = 1,
    prior_beta = 1,
    prior_p = 0.5,
    enforce_marginality = TRUE,
    method = "auto",
    iterations = 10000L,
    seed = 42L) {
  res <- r_anova_bf(
    as_double_nocopy(y, "y"),
    normalize_factor_list(fixed_factors, "fixed_factors"),
    normalize_factor_list(random_factors, "random_factors"),
    normalize_cov_list(covariates, "covariates"),
    terms,
    if (is.null(nuisance_flags)) NULL else as.logical(nuisance_flags),
    as.double(rscale_fixed),
    as.double(rscale_random),
    as.double(rscale_cont),
    rscale_effects,
    as.character(model_prior),
    as.double(prior_alpha),
    as.double(prior_beta),
    as.double(prior_p),
    isTRUE(enforce_marginality),
    as.character(method),
    as.double(iterations),
    as.double(seed)
  )
  res$models <- as_df(res$models)
  res$effects_all_models <- as_df(res$effects_all_models)
  res$effects_matched_models <- as_df(res$effects_matched_models)
  res
}

#' Parallel Conjugate Gibbs Posterior Sampling for JZS Linear Models
#'
#' @inheritParams lm_bf
#' @param iterations Total posterior draws across chains (default `4000`).
#' @param n_chains Number of parallel chains (default `4`).
#' @param ci_level Credible interval probability mass (default `0.95`).
#'
#' @return A named list with `summaries` (`data.frame`), `r_squared_mean`,
#'   `r_squared_ci_lower`, `r_squared_ci_upper`, and `n_samples`.
#' @examples
#' y <- c(1.1, 1.4, 1.2, 2.5, 2.8, 2.6, 4.0, 4.2, 3.9)
#' grp <- rep(c("A", "B", "C"), each = 3)
#' sample_posterior(y, fixed_factors = list(grp = grp), terms = c("grp"), iterations = 400)$summaries
#' @export
sample_posterior <- function(
    y,
    fixed_factors = list(),
    random_factors = list(),
    covariates = list(),
    terms = list(),
    rscale_fixed = 0.5,
    rscale_random = 1.0,
    rscale_cont = sqrt(2) / 4,
    rscale_effects = NULL,
    iterations = 4000L,
    n_chains = 4L,
    ci_level = 0.95,
    seed = 42L) {
  res <- r_sample_posterior(
    as_double_nocopy(y, "y"),
    normalize_factor_list(fixed_factors, "fixed_factors"),
    normalize_factor_list(random_factors, "random_factors"),
    normalize_cov_list(covariates, "covariates"),
    terms,
    as.double(rscale_fixed),
    as.double(rscale_random),
    as.double(rscale_cont),
    rscale_effects,
    as.double(iterations),
    as.double(n_chains),
    as.double(ci_level),
    as.double(seed)
  )
  res$summaries <- as_df(res$summaries)
  res
}

#' Evaluate Exact JZS Log-Integrand (Diagnostic Helper)
#'
#' Evaluates `log h(g)` via both dense Cholesky and (when applicable) the
#' Schur-complement fast path at `log_g`.
#'
#' @inheritParams lm_bf
#' @param log_g Numeric vector of `log(g)` values (one per g-block).
#'
#' @return A named list with `g_labels`, `backend`, `log_h_dense`, `log_h_schur`,
#'   and `log_target`.
#' @export
eval_log_integrand <- function(
    y,
    fixed_factors = list(),
    random_factors = list(),
    covariates = list(),
    terms = list(),
    log_g,
    rscale_fixed = 0.5,
    rscale_random = 1.0,
    rscale_cont = sqrt(2) / 4,
    rscale_effects = NULL) {
  r_eval_log_integrand(
    as_double_nocopy(y, "y"),
    normalize_factor_list(fixed_factors, "fixed_factors"),
    normalize_factor_list(random_factors, "random_factors"),
    normalize_cov_list(covariates, "covariates"),
    terms,
    as_double_nocopy(log_g, "log_g"),
    as.double(rscale_fixed),
    as.double(rscale_random),
    as.double(rscale_cont),
    rscale_effects
  )
}

#' Bayesian Post-Hoc Pairwise Comparisons (Westfall Multiplicity Correction)
#'
#' @param y Numeric response vector.
#' @param factor_vals Factor or character vector of group memberships.
#' @param paired Logical; whether comparisons are paired (default `FALSE`).
#' @param null_control Logical; apply Westfall-Johnson-Utts prior odds correction
#'   (default `TRUE`).
#' @param rscale Cauchy prior scale parameter (default `sqrt(2) / 2`).
#'
#' @return A `data.frame` with columns `level_1`, `level_2`, `prior_odds`,
#'   `post_odds`, `log_bf10_uncorrected`, `bf10_uncorrected`, and `rel_error`.
#' @examples
#' y <- c(1.1, 1.4, 1.2, 2.5, 2.8, 2.6, 4.0, 4.2, 3.9)
#' grp <- rep(c("A", "B", "C"), each = 3)
#' post_hoc_comparisons(y, grp)
#' @export
post_hoc_comparisons <- function(
    y,
    factor_vals,
    paired = FALSE,
    null_control = TRUE,
    rscale = sqrt(2) / 2) {
  if (anyNA(factor_vals)) {
    stop("`factor_vals` contains NA values.", call. = FALSE)
  }
  res <- r_post_hoc_comparisons(
    as_double_nocopy(y, "y"),
    as.character(factor_vals),
    isTRUE(paired),
    isTRUE(null_control),
    as.double(rscale)
  )
  as_df(res)
}

#' Zero-Copy Wide Bayesian Repeated Measures ANOVA (O(1) in N Subjects)
#'
#' Computes exact RM-ANOVA Bayes factors directly on wide subject-by-cell double
#' vectors without building a long design matrix.
#'
#' @param cells List of numeric vectors, `data.frame`, or matrix where each column
#'   corresponds to one within-subject RM cell (row-major product order of `rm_factors`).
#' @param rm_factors Named integer vector or named list mapping RM factor names to
#'   their number of levels (e.g. `c(time = 3L)`).
#' @param between_factors Optional named list of between-subject R factors (or
#'   `list(n_levels = ..., codes = ...)` with 0-based integer codes).
#' @param covariates Optional named list of subject-level numeric covariates.
#' @param subject_col Name of the implicit random subject factor (default `"subject"`).
#' @inheritParams anova_bf
#'
#' @return A named list with `models`, `effects_all_models`, and
#'   `effects_matched_models` (`data.frame`s).
#' @examples
#' set.seed(1)
#' s <- rnorm(20)
#' cells <- list(t1 = s + rnorm(20, 0, 0.5), t2 = s + 0.6 + rnorm(20, 0, 0.5))
#' anova_bf_wide(
#'   cells = cells,
#'   rm_factors = c(time = 2L),
#'   terms = c("time", "subject"),
#'   nuisance_flags = c(FALSE, TRUE)
#' )$models
#' @export
anova_bf_wide <- function(
    cells,
    rm_factors,
    between_factors = list(),
    covariates = list(),
    subject_col = "subject",
    terms = list(),
    nuisance_flags = NULL,
    rscale_fixed = 0.5,
    rscale_random = 1.0,
    rscale_cont = sqrt(2) / 4,
    rscale_effects = NULL,
    model_prior = "uniform",
    prior_alpha = 1,
    prior_beta = 1,
    prior_p = 0.5,
    enforce_marginality = TRUE,
    method = "auto",
    iterations = 10000L,
    seed = 42L) {
  res <- r_anova_bf_wide(
    normalize_wide_cells(cells),
    normalize_rm_factors(rm_factors),
    normalize_wide_between(between_factors),
    normalize_cov_list(covariates, "covariates"),
    as.character(subject_col),
    terms,
    if (is.null(nuisance_flags)) NULL else as.logical(nuisance_flags),
    as.double(rscale_fixed),
    as.double(rscale_random),
    as.double(rscale_cont),
    rscale_effects,
    as.character(model_prior),
    as.double(prior_alpha),
    as.double(prior_beta),
    as.double(prior_p),
    isTRUE(enforce_marginality),
    as.character(method),
    as.double(iterations),
    as.double(seed)
  )
  res$models <- as_df(res$models)
  res$effects_all_models <- as_df(res$effects_all_models)
  res$effects_matched_models <- as_df(res$effects_matched_models)
  res
}

#' Evaluate Custom Submodels from One Streaming Scan of Wide RM Data
#'
#' @inheritParams anova_bf_wide
#' @param all_terms Superset of model terms (character vector or list of character vectors).
#' @param model_term_indices List of 1-based integer vectors selecting subsets of `all_terms`.
#'
#' @return A `data.frame` with columns `log_bf10`, `bf10`, `rel_error`, and `backend`.
#' @export
eval_models_wide <- function(
    cells,
    rm_factors,
    between_factors = list(),
    covariates = list(),
    subject_col = "subject",
    all_terms = list(),
    model_term_indices = list(),
    rscale_fixed = 0.5,
    rscale_random = 1.0,
    rscale_cont = sqrt(2) / 4,
    rscale_effects = NULL,
    method = "auto",
    iterations = 10000L,
    seed = 42L) {
  zero_based <- lapply(model_term_indices, function(idx) {
    if (anyNA(idx) || any(idx < 1)) {
      stop("`model_term_indices` must contain 1-based positive integers.", call. = FALSE)
    }
    as.integer(idx - 1L)
  })
  res <- r_eval_models_wide(
    normalize_wide_cells(cells),
    normalize_rm_factors(rm_factors),
    normalize_wide_between(between_factors),
    normalize_cov_list(covariates, "covariates"),
    as.character(subject_col),
    all_terms,
    zero_based,
    as.double(rscale_fixed),
    as.double(rscale_random),
    as.double(rscale_cont),
    rscale_effects,
    as.character(method),
    as.double(iterations),
    as.double(seed)
  )
  as_df(res)
}

#' Zero-Copy Wide RM-ANOVA Single-Model Exact Collapsed Posterior Sampler
#'
#' @inheritParams anova_bf_wide
#' @param factor_levels Optional named list of character vectors supplying level
#'   labels for RM and between-subject factors.
#' @param iterations Total posterior draws (default `4000`).
#' @param n_chains Number of parallel chains (default `4`).
#' @param ci_level Credible interval probability mass (default `0.95`).
#'
#' @return A named list with `summaries` (`data.frame`), `r_squared_mean`,
#'   `r_squared_ci_lower`, `r_squared_ci_upper`, and `n_samples`.
#' @export
sample_posterior_wide <- function(
    cells,
    rm_factors,
    between_factors = list(),
    covariates = list(),
    subject_col = "subject",
    terms = list(),
    factor_levels = NULL,
    rscale_fixed = 0.5,
    rscale_random = 1.0,
    rscale_cont = sqrt(2) / 4,
    rscale_effects = NULL,
    iterations = 4000L,
    n_chains = 4L,
    ci_level = 0.95,
    seed = 42L) {
  res <- r_sample_posterior_wide(
    normalize_wide_cells(cells),
    normalize_rm_factors(rm_factors),
    normalize_wide_between(between_factors),
    normalize_cov_list(covariates, "covariates"),
    as.character(subject_col),
    terms,
    normalize_factor_list(factor_levels, "factor_levels"),
    as.double(rscale_fixed),
    as.double(rscale_random),
    as.double(rscale_cont),
    rscale_effects,
    as.double(iterations),
    as.double(n_chains),
    as.double(ci_level),
    as.double(seed)
  )
  res$summaries <- as_df(res$summaries)
  res
}

#' Zero-Copy Wide RM-ANOVA Multi-Model Exact Collapsed Posterior Sampler
#'
#' Samples posteriors for multiple candidate models in parallel from a single
#' streaming pass over wide RM columns.
#'
#' @inheritParams sample_posterior_wide
#' @param all_terms Superset of model terms.
#' @param model_specs List of model specs, each `list(term_indices = <1-based int>,
#'   iterations = 4000L, n_chains = 4L, seed = 42L)`.
#'
#' @return A list of posterior result objects (one per model spec).
#' @export
sample_models_posterior_wide <- function(
    cells,
    rm_factors,
    between_factors = list(),
    covariates = list(),
    subject_col = "subject",
    all_terms = list(),
    model_specs = list(),
    factor_levels = NULL,
    rscale_fixed = 0.5,
    rscale_random = 1.0,
    rscale_cont = sqrt(2) / 4,
    rscale_effects = NULL,
    ci_level = 0.95) {
  specs_0 <- lapply(model_specs, function(sp) {
    idx <- sp$term_indices
    if (is.null(idx) || anyNA(idx) || any(idx < 1)) {
      stop("Each `model_specs` entry must have 1-based positive `term_indices`.", call. = FALSE)
    }
    list(
      term_indices = as.integer(idx - 1L),
      iterations = as.double(if (is.null(sp$iterations)) 4000 else sp$iterations),
      n_chains = as.double(if (is.null(sp$n_chains)) 4 else sp$n_chains),
      seed = as.double(if (is.null(sp$seed)) 42 else sp$seed)
    )
  })
  res <- r_sample_models_posterior_wide(
    normalize_wide_cells(cells),
    normalize_rm_factors(rm_factors),
    normalize_wide_between(between_factors),
    normalize_cov_list(covariates, "covariates"),
    as.character(subject_col),
    all_terms,
    specs_0,
    normalize_factor_list(factor_levels, "factor_levels"),
    as.double(rscale_fixed),
    as.double(rscale_random),
    as.double(rscale_cont),
    rscale_effects,
    as.double(ci_level)
  )
  lapply(res, function(p) {
    p$summaries <- as_df(p$summaries)
    p
  })
}
