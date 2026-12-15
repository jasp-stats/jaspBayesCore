test_that("lm_bf, anova_bf, sample_posterior, and post_hoc_comparisons work", {
  set.seed(42)
  n_per <- 15
  grp <- rep(c("A", "B", "C"), each = n_per)
  y <- c(
    stats::rnorm(n_per, 0, 1),
    stats::rnorm(n_per, 1.2, 1),
    stats::rnorm(n_per, 2.4, 1)
  )

  lm_res <- lm_bf(y, fixed_factors = list(grp = grp), terms = c("grp"))
  expect_gt(lm_res$bf10, 10)
  expect_equal(lm_res$backend, "eigen-1d-quad")

  aov_res <- anova_bf(y, fixed_factors = list(grp = grp), terms = c("grp"))
  expect_s3_class(aov_res$models, "data.frame")
  expect_s3_class(aov_res$effects_all_models, "data.frame")
  expect_equal(sum(aov_res$models$post_prob), 1.0, tolerance = 1e-10)
  grp_row <- aov_res$models[aov_res$models$label == "grp", ]
  expect_equal(grp_row$log_bf10, lm_res$log_bf10, tolerance = 1e-12)

  post <- sample_posterior(
    y, fixed_factors = list(grp = grp), terms = c("grp"),
    iterations = 800, n_chains = 2, seed = 42
  )
  expect_s3_class(post$summaries, "data.frame")
  ols_r2 <- summary(stats::lm(y ~ grp))$r.squared
  expect_gt(post$r_squared_mean, 0.1)
  expect_lt(post$r_squared_mean, ols_r2)

  ph <- post_hoc_comparisons(y, grp)
  expect_s3_class(ph, "data.frame")
  expect_equal(nrow(ph), 3L)
})

test_that("wide RM-ANOVA matches long RM-ANOVA and dense vs Schur integrand agree", {
  set.seed(99)
  n_subj <- 25
  s_eff <- stats::rnorm(n_subj, 0, 1.5)
  c1 <- s_eff + stats::rnorm(n_subj, 0.0, 0.5)
  c2 <- s_eff + stats::rnorm(n_subj, 0.8, 0.5)
  c3 <- s_eff + stats::rnorm(n_subj, 1.5, 0.5)
  group <- factor(rep(c("ctrl", "trt"), length.out = n_subj))

  # Long format
  y_long <- c(c1, c2, c3)
  time_long <- rep(c("t1", "t2", "t3"), each = n_subj)
  subj_long <- rep(paste0("s", seq_len(n_subj)), times = 3)
  grp_long <- rep(as.character(group), times = 3)

  # Pointwise Schur vs dense exact parity
  diag <- eval_log_integrand(
    y = y_long,
    fixed_factors = list(time = time_long),
    random_factors = list(subject = subj_long),
    terms = c("time", "subject"),
    log_g = c(0.0, 0.5)
  )
  expect_equal(diag$log_h_dense, diag$log_h_schur, tolerance = 1e-11)

  long_res <- anova_bf(
    y = y_long,
    fixed_factors = list(time = time_long, group = grp_long),
    random_factors = list(subject = subj_long),
    terms = c("time", "group", "time:group", "subject"),
    nuisance_flags = c(FALSE, FALSE, FALSE, TRUE),
    iterations = 4000,
    seed = 7
  )

  wide_res <- anova_bf_wide(
    cells = list(c1, c2, c3),
    rm_factors = c(time = 3L),
    between_factors = list(group = group),
    subject_col = "subject",
    terms = c("time", "group", "time:group", "subject"),
    nuisance_flags = c(FALSE, FALSE, FALSE, TRUE),
    iterations = 4000,
    seed = 7
  )
  expect_equal(nrow(wide_res$models), nrow(long_res$models))
  # Match by label
  m_long <- long_res$models[order(long_res$models$label), ]
  m_wide <- wide_res$models[order(wide_res$models$label), ]
  expect_equal(m_wide$log_bf10, m_long$log_bf10, tolerance = 1e-2)

  ev <- eval_models_wide(
    cells = list(c1, c2, c3),
    rm_factors = c(time = 3L),
    all_terms = c("time", "subject"),
    model_term_indices = list(c(2L), c(1L, 2L)),
    iterations = 2000
  )
  expect_s3_class(ev, "data.frame")
  expect_equal(nrow(ev), 2L)
  expect_gt(ev$log_bf10[2] - ev$log_bf10[1], 5.0)

  pw <- sample_posterior_wide(
    cells = list(c1, c2, c3),
    rm_factors = c(time = 3L),
    terms = c("time", "subject"),
    factor_levels = list(time = c("t1", "t2", "t3")),
    iterations = 400,
    n_chains = 2
  )
  expect_s3_class(pw$summaries, "data.frame")
  expect_gt(nrow(pw$summaries), 0L)

  mpw <- sample_models_posterior_wide(
    cells = list(c1, c2, c3),
    rm_factors = c(time = 3L),
    all_terms = c("time", "subject"),
    model_specs = list(
      list(term_indices = c(1L, 2L), iterations = 400, n_chains = 2, seed = 1)
    )
  )
  expect_length(mpw, 1L)
  expect_s3_class(mpw[[1]]$summaries, "data.frame")
})
