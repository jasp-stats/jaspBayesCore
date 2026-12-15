test_that("bas_lm and bas_glm_logistic return BMA tables and respect include_always", {
  set.seed(123)
  n <- 60
  df <- data.frame(
    a = stats::rnorm(n),
    b = stats::rnorm(n),
    c = stats::rnorm(n)
  )
  y <- 1.5 + 1.8 * df$a - 0.9 * df$b + stats::rnorm(n, sd = 0.6)

  fit <- bas_lm(y, df, prior = "jzs")
  expect_true(fit$exact)
  expect_equal(fit$n_models_evaluated, 8L)
  expect_s3_class(fit$models, "data.frame")
  expect_s3_class(fit$coefficients, "data.frame")
  expect_equal(sum(fit$models$post_prob), 1.0, tolerance = 1e-10)
  # Strong predictors a and b have high posterior inclusion probability
  a_pip <- fit$coefficients$p_incl_given_data[fit$coefficients$name == "a"]
  expect_gt(a_pip, 0.95)

  # 1-based include_always by name and index agree
  fit_inc_nm <- bas_lm(y, df, include_always = "c")
  fit_inc_idx <- bas_lm(y, as.matrix(df), include_always = 3L)
  expect_equal(fit_inc_nm$models$log_marg, fit_inc_idx$models$log_marg, tolerance = 1e-12)
  expect_equal(fit_inc_nm$n_models_evaluated, 4L)

  # Logistic BMA
  eta <- 1.4 * df$a - 0.8 * df$b
  y_bin <- as.numeric(stats::runif(n) < stats::plogis(eta))
  gfit <- bas_glm_logistic(y_bin, df, prior = "cch")
  expect_s3_class(gfit$models, "data.frame")
  expect_s3_class(gfit$coefficients, "data.frame")
  expect_equal(sum(gfit$models$post_prob), 1.0, tolerance = 1e-10)
})
