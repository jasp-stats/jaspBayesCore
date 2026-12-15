# Stages `../crates/jaspbayes-core` into `src/rust/jaspbayes-core/` before
# `R CMD build` / R-universe packaging so the R source tarball is 100%
# self-contained while avoiding duplicated Rust source in git.

copy_if_changed <- function(src, dst) {
  dir.create(dirname(dst), recursive = TRUE, showWarnings = FALSE)
  if (file.exists(dst)) {
    src_bytes <- readBin(src, "raw", file.info(src)$size)
    dst_bytes <- readBin(dst, "raw", file.info(dst)$size)
    if (identical(src_bytes, dst_bytes)) {
      return(invisible(FALSE))
    }
  }
  ok <- file.copy(src, dst, overwrite = TRUE)
  if (!isTRUE(ok)) {
    stop(sprintf("bootstrap.R: failed to copy '%s' to '%s'", src, dst))
  }
  invisible(TRUE)
}

write_if_changed <- function(lines, dst) {
  dir.create(dirname(dst), recursive = TRUE, showWarnings = FALSE)
  content <- paste0(paste(lines, collapse = "\n"), "\n")
  raw_new <- charToRaw(content)
  if (file.exists(dst)) {
    raw_old <- readBin(dst, "raw", file.info(dst)$size)
    if (identical(raw_old, raw_new)) {
      return(invisible(FALSE))
    }
  }
  con <- file(dst, open = "wb")
  on.exit(close(con), add = TRUE)
  writeBin(raw_new, con)
  invisible(TRUE)
}

core_src <- normalizePath("../crates/jaspbayes-core", mustWork = FALSE)
core_dst <- file.path("src", "rust", "jaspbayes-core")

if (dir.exists(core_src)) {
  message("Staging jaspbayes-core from ", core_src, " into ", core_dst)

  # 1. Stage Cargo.toml, stripping workspace-relative [[example]] targets.
  toml_lines <- readLines(file.path(core_src, "Cargo.toml"), warn = FALSE)
  ex_idx <- grep("^\\[\\[example\\]\\]", toml_lines)
  if (length(ex_idx) > 0L) {
    toml_lines <- toml_lines[seq_len(ex_idx[1L] - 1L)]
    while (length(toml_lines) > 0L && !nzchar(trimws(toml_lines[length(toml_lines)]))) {
      toml_lines <- toml_lines[-length(toml_lines)]
    }
  }
  write_if_changed(toml_lines, file.path(core_dst, "Cargo.toml"))

  # 2. Mirror src/ files (preserving mtimes for unchanged files).
  src_root <- file.path(core_src, "src")
  dst_root <- file.path(core_dst, "src")
  rel_files <- list.files(src_root, recursive = TRUE, all.files = FALSE)
  for (rel in rel_files) {
    copy_if_changed(file.path(src_root, rel), file.path(dst_root, rel))
  }

  # 3. Remove any stale files in destination that were deleted in core.
  if (dir.exists(dst_root)) {
    existing <- list.files(dst_root, recursive = TRUE, all.files = FALSE)
    stale <- setdiff(existing, rel_files)
    if (length(stale) > 0L) {
      unlink(file.path(dst_root, stale))
    }
  }
} else if (!file.exists(file.path(core_dst, "Cargo.toml"))) {
  stop(
    "Cannot locate `jaspbayes-core` at '../crates/jaspbayes-core' or 'src/rust/jaspbayes-core'. ",
    "Build from the monorepo checkout or a bootstrapped source tarball."
  )
}
