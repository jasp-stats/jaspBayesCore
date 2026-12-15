test_that("BLMM fitting, diagnostics, emmeans, emtrends, and contrasts work", {
  set.seed(101)
  n_subj <- 12
  subj <- rep(paste0("s", seq_len(n_subj)), each = 6)
  cond <- rep(c("A", "B"), times = n_subj * 3)
  x <- stats::rnorm(n_subj * 6)
  subj_int <- rep(stats::rnorm(n_subj, 0, 0.8), each = 6)
  y <- 1.0 + ifelse(cond == "B", 1.2, 0.0) + 0.5 * x + subj_int + stats::rnorm(n_subj * 6, 0, 0.4)

  fit <- fit_blmm(
    y = y,
    random_effects = list(list(group_var = "subj", include_intercept = TRUE, slope_terms = c("cond"), correlated = TRUE)),
    fixed_factors = list(cond = cond),
    random_factors = list(subj = subj),
    covariates = list(x = x),
    fixed_terms = c("cond", "x"),
    chains = 2,
    iter = 400,
    warmup = 200,
    seed = 42
  )

  expect_s3_class(fit, "jasp_mixed_fit")
  expect_s3_class(fit$fixed_effects, "data.frame")
  expect_true(is.finite(fit$fit_stats$looic))
  expect_true(is.finite(fit$fit_stats$waic))
  expect_equal(fit$diagnostics$n_chains, 2L)
  expect_true(length(fit$var_corr) == 1L)
  expect_true(is.matrix(fit$var_corr$subj$correlations))
  expect_true(is.matrix(fit$ranef$subj$estimates))

  draws <- mixed_fixed_draws(fit)
  expect_length(draws, 2L)
  expect_equal(ncol(draws[[1]]), length(fit$fixed_names))

  emm <- emmeans_fit(fit, terms = c("cond"))
  expect_s3_class(emm, "jasp_emmeans")
  expect_s3_class(emm$rows, "data.frame")
  expect_equal(nrow(emm$rows), 2L)
  expect_true("cond" %in% names(emm$rows))

  con <- emmeans_contrasts(emm, list("B - A" = c(-1, 1)))
  expect_s3_class(con, "data.frame")
  expect_gt(con$mean[1], 0.5)

  tr <- emtrends_fit(fit, trend_var = "x", by_vars = c("cond"))
  expect_s3_class(tr, "jasp_emmeans")
  expect_equal(nrow(tr$rows), 2L)

  expect_output(print(fit), "<jasp_mixed_fit>")
  expect_output(print(emm), "<jasp_emmeans>")
})

test_that("BGLMM Bernoulli fitting works", {
  set.seed(202)
  n_subj <- 10
  subj <- rep(paste0("s", seq_len(n_subj)), each = 6)
  cond <- rep(c("A", "B"), times = n_subj * 3)
  eta <- ifelse(cond == "B", 1.2, -0.8) + rep(stats::rnorm(n_subj, 0, 0.5), each = 6)
  y <- as.numeric(stats::runif(length(eta)) < stats::plogis(eta))

  fit <- fit_bglmm(
    y = y,
    random_effects = list("subj"),
    family = "bernoulli",
    fixed_factors = list(cond = cond),
    random_factors = list(subj = subj),
    fixed_terms = c("cond"),
    chains = 2,
    iter = 300,
    warmup = 150,
    seed = 7
  )
  expect_s3_class(fit, "jasp_mixed_fit")
  expect_true(is.finite(fit$fit_stats$looic))
  emm_resp <- emmeans_fit(fit, terms = c("cond"), response_scale = TRUE)
  expect_true(all(emm_resp$rows$mean > 0 & emm_resp$rows$mean < 1))
})
