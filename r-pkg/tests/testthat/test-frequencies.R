test_that("binomial, multinomial, contingency table, and A/B test work", {
  b <- binomial_bf(successes = 16, trials = 20, theta0 = 0.5)
  expect_gt(b$bf10, 5.0)
  expect_equal(b$proportion, 0.8)

  m <- multinomial_bf(c(25, 15, 5))
  expect_gt(m$bf10, 10.0)
  expect_s3_class(m$categories, "data.frame")
  expect_equal(nrow(m$categories), 3L)

  mat <- matrix(c(10, 2, 3, 12), nrow = 2, byrow = TRUE)
  for (plan in c("poisson", "jointMulti", "indepMultiRows", "indepMultiCols", "hypergeom")) {
    ct <- contingency_table_bf(mat, sampling = plan, posterior_samples = 1000)
    expect_gt(ct$bf10, 1.0)
    expect_equal(ct$rows, 2L)
    expect_equal(ct$cols, 2L)
    expect_true(is.list(ct$log_odds_ratio))
    expect_true(is.list(ct$cramers_v))
  }

  # Matrix input matches flat row-major vector input
  ct_mat <- contingency_table_bf(mat, sampling = "poisson", posterior_samples = 500)
  ct_vec <- contingency_table_bf(c(10, 2, 3, 12), rows = 2, cols = 2, sampling = "poisson", posterior_samples = 500)
  expect_equal(ct_mat$log_bf10, ct_vec$log_bf10, tolerance = 1e-14)

  ab <- ab_test_bf(y1 = 10, n1 = 50, y2 = 25, n2 = 50)
  expect_gt(ab$bf10, 5.0)
  expect_equal(sum(ab$post_probs), 1.0, tolerance = 1e-10)
  expect_identical(names(ab$post_probs), c("H1", "H+", "H-", "H0"))
})
