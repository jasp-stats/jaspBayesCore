#' @keywords internal
"_PACKAGE"

# Fast columnar-list -> data.frame converter (no copying of columns).
as_df <- function(x) {
  if (length(x) == 0L) {
    return(data.frame())
  }
  n <- length(x[[1L]])
  structure(x, class = "data.frame", row.names = .set_row_names(n))
}

# Coerce a numeric vector to double without copying when already double.
as_double_nocopy <- function(x, name = "x") {
  if (!is.numeric(x)) {
    stop(sprintf("`%s` must be numeric.", name), call. = FALSE)
  }
  if (is.double(x)) x else as.double(x)
}

# Coerce a named list of categorical columns (factor/character/etc.) to character, rejecting NAs.
normalize_factor_list <- function(x, name = "factors") {
  if (is.null(x) || length(x) == 0L) {
    return(NULL)
  }
  if (!is.list(x) || is.null(names(x)) || any(!nzchar(names(x)))) {
    stop(sprintf("`%s` must be a named list or data.frame.", name), call. = FALSE)
  }
  lapply(names(x), function(nm) {
    col <- x[[nm]]
    if (anyNA(col)) {
      stop(sprintf("`%s$%s` contains NA values.", name, nm), call. = FALSE)
    }
    as.character(col)
  }) |>
    stats::setNames(names(x))
}

# Coerce a named list of continuous covariates to double vectors.
normalize_cov_list <- function(x, name = "covariates") {
  if (is.null(x) || length(x) == 0L) {
    return(NULL)
  }
  if (!is.list(x) || is.null(names(x)) || any(!nzchar(names(x)))) {
    stop(sprintf("`%s` must be a named list or data.frame.", name), call. = FALSE)
  }
  lapply(names(x), function(nm) {
    as_double_nocopy(x[[nm]], paste0(name, "$", nm))
  }) |>
    stats::setNames(names(x))
}

# Accept matrix, data.frame, or list of numeric columns for BAS regressions.
normalize_predictor_matrix <- function(x, names = NULL) {
  if (is.matrix(x)) {
    p <- ncol(x)
    cols <- lapply(seq_len(p), function(j) as_double_nocopy(x[, j], sprintf("x[, %d]", j)))
    inferred <- colnames(x)
  } else if (is.data.frame(x)) {
    cols <- lapply(seq_along(x), function(j) as_double_nocopy(x[[j]], names(x)[j]))
    inferred <- names(x)
  } else if (is.list(x)) {
    cols <- lapply(seq_along(x), function(j) as_double_nocopy(x[[j]], sprintf("x[[%d]]", j)))
    inferred <- names(x)
  } else {
    stop("`x` must be a numeric matrix, data.frame, or list of numeric vectors.", call. = FALSE)
  }
  p <- length(cols)
  pred_names <- if (!is.null(names)) {
    as.character(names)
  } else if (!is.null(inferred) && length(inferred) == p && all(nzchar(inferred))) {
    inferred
  } else {
    paste0("x", seq_len(p))
  }
  list(cols = cols, names = pred_names)
}

# Convert 1-based R predictor indices or predictor names to 0-based Rust indices.
normalize_include_always <- function(include_always, pred_names) {
  if (is.null(include_always) || length(include_always) == 0L) {
    return(NULL)
  }
  if (is.character(include_always)) {
    idx <- match(include_always, pred_names)
    if (anyNA(idx)) {
      bad <- include_always[is.na(idx)]
      stop(sprintf("Unknown predictor(s) in `include_always`: %s", paste(bad, collapse = ", ")), call. = FALSE)
    }
    return(as.integer(idx - 1L))
  }
  if (is.numeric(include_always)) {
    if (anyNA(include_always) || any(include_always < 1) || any(include_always > length(pred_names))) {
      stop(sprintf("`include_always` indices must be in 1..%d.", length(pred_names)), call. = FALSE)
    }
    return(as.integer(include_always - 1L))
  }
  stop("`include_always` must be NULL, integer indices (1-based), or predictor names.", call. = FALSE)
}

# Normalize wide RM cells (list, data.frame, or matrix) to list of double vectors (zero-copy when possible).
normalize_wide_cells <- function(cells) {
  if (is.matrix(cells)) {
    return(lapply(seq_len(ncol(cells)), function(j) as_double_nocopy(cells[, j], sprintf("cells[, %d]", j))))
  }
  if (is.data.frame(cells) || is.list(cells)) {
    return(lapply(seq_along(cells), function(j) as_double_nocopy(cells[[j]], sprintf("cells[[%d]]", j))))
  }
  stop("`cells` must be a list of numeric vectors, a data.frame, or a numeric matrix.", call. = FALSE)
}

# Normalize rm_factors named integer vector or named list -> named list of integers.
normalize_rm_factors <- function(rm_factors) {
  if (is.null(names(rm_factors)) || any(!nzchar(names(rm_factors)))) {
    stop("`rm_factors` must be a named integer vector or named list of level counts.", call. = FALSE)
  }
  as.list(rm_factors)
}

# Normalize wide between_factors: accept named list of R factors or list(n_levels=..., codes=...).
normalize_wide_between <- function(between_factors) {
  if (is.null(between_factors) || length(between_factors) == 0L) {
    return(NULL)
  }
  if (!is.list(between_factors) || is.null(names(between_factors)) || any(!nzchar(names(between_factors)))) {
    stop("`between_factors` must be a named list of factors or level-code specs.", call. = FALSE)
  }
  lapply(names(between_factors), function(nm) {
    entry <- between_factors[[nm]]
    if (is.list(entry) && !is.null(entry$n_levels) && !is.null(entry$codes)) {
      list(n_levels = as.integer(entry$n_levels), codes = as.integer(entry$codes))
    } else {
      f <- if (is.factor(entry)) entry else factor(entry)
      if (anyNA(f)) {
        stop(sprintf("`between_factors$%s` contains NA values.", nm), call. = FALSE)
      }
      list(n_levels = nlevels(f), codes = as.integer(f) - 1L)
    }
  }) |>
    stats::setNames(names(between_factors))
}
