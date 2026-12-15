test_that("default JZS t-tests work from stats and raw data", {
  r_stat <- ttest_bf_from_stat(t = 2.5, n1 = 30)
  expect_true(is.finite(r_stat$log_bf10))
  expect_gt(r_stat$bf10, 1.0)
  expect_equal(r_stat$bf10 * r_stat$bf01, 1.0, tolerance = 1e-12)
  expect_equal(r_stat$df, 29)

  x <- c(1.2, 2.1, 1.8, 2.5, 1.9, 2.3, 2.0, 2.4)
  y <- c(0.5, 0.9, 1.1, 0.7, 1.3, 0.8, 1.0, 0.6)
  r_one <- ttest_bf(x)
  r_paired <- ttest_bf(x, y, paired = TRUE)
  r_ind <- ttest_bf(x, y, paired = FALSE)
  expect_gt(r_one$bf10, 10)
  expect_gt(r_paired$bf10, 10)
  expect_gt(r_ind$bf10, 10)

  # Consistency between raw data and from_stat
  tt <- stats::t.test(x, y, var.equal = TRUE)
  r_check <- ttest_bf_from_stat(unname(tt$statistic), length(x), length(y))
  expect_equal(r_ind$log_bf10, r_check$log_bf10, tolerance = 1e-12)
})

test_that("informed t-tests, posterior summaries, robustness, sequential, equivalence, wilcoxon work", {
  inf <- informed_ttest_bf(
    t = 2.5, n1 = 30,
    prior_type = "t", location = 0.35, scale = 0.102, df = 3
  )
  expect_gt(inf$bf10, 1.0)

  post <- ttest_posterior_summary(t = 2.5, n1 = 30, n_points = 50)
  expect_length(post$x, 50)
  expect_lt(post$ci_lower, post$median)
  expect_lt(post$median, post$ci_upper)
  # Savage-Dickey density ratio check
  bf_ref <- ttest_bf_from_stat(t = 2.5, n1 = 30)$bf10
  expect_equal(post$prior_at_zero / post$posterior_at_zero, bf_ref, tolerance = 1e-4)

  ipost <- informed_posterior_summary(
    t = 2.5, n1 = 30, prior_type = "normal", location = 0.4, scale = 0.2, n_points = 40
  )
  expect_length(ipost$x, 40)

  rc <- robustness_curve(t = 2.5, n1 = 30, r_values = c(0.5, sqrt(2) / 2, 1.0))
  expect_s3_class(rc, "data.frame")
  expect_equal(nrow(rc), 3L)

  seq_df <- sequential_one_sample(c(0.5, 1.1, 0.9, 1.4, 1.2, 0.8, 1.3))
  expect_s3_class(seq_df, "data.frame")
  expect_true(all(is.finite(seq_df$log_bf10)))

  eq <- equivalence_ttest_bf(t = 0.2, n1 = 50, lower = -0.3, upper = 0.3)
  expect_gt(eq$bf_in_out, 1.0)
  expect_equal(eq$prior_prob_in + eq$prior_prob_out, 1.0, tolerance = 1e-10)
  expect_equal(eq$post_prob_in + eq$post_prob_out, 1.0, tolerance = 1e-10)

  w <- wilcoxon_bf(c(1.2, 2.3, 1.9, 3.1, 2.4, 2.8), n_samples = 200, n_chains = 2, seed = 7)
  expect_gt(w$bf10, 1.0)
  expect_true(is.finite(w$r_hat))
})

test_that("NA values are cleanly rejected", {
  expect_error(ttest_bf(c(1.0, NA_real_, 2.0)), "NA")
  expect_error(ttest_bf_from_stat(NA_real_, 20), "NA")
})
