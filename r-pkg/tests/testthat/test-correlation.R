test_that("Pearson, Kendall, and Spearman Bayesian correlations work", {
  x <- c(1.0, 2.1, 2.9, 4.2, 5.1, 6.0, 7.2, 7.9, 9.1, 10.0)
  y <- c(1.3, 2.0, 3.2, 3.9, 5.5, 5.8, 7.0, 8.3, 9.0, 10.4)

  p_raw <- pearson_bf(x, y, kappa = 1.5)
  p_stat <- pearson_bf_from_stat(stats::cor(x, y), length(x), kappa = 1.5)
  expect_equal(p_raw$log_bf10, p_stat$log_bf10, tolerance = 1e-12)
  expect_gt(p_raw$bf10, 100)

  k_raw <- kendall_bf(x, y)
  k_stat <- kendall_bf_from_stat(k_raw$stat, length(x))
  expect_equal(k_raw$log_bf10, k_stat$log_bf10, tolerance = 1e-12)
  expect_gt(k_raw$bf10, 10)

  s <- spearman_bf(x, y, n_samples = 200, n_chains = 2, seed = 11)
  expect_gt(s$bf10, 10)
  expect_true(is.finite(s$r_hat))
})
