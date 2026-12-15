# Stage `jaspbayes-core` automatically if building directly from a monorepo checkout.
if (dir.exists("../crates/jaspbayes-core") && file.exists("bootstrap.R")) {
  source("bootstrap.R")
}

# Check the package's MSRV first.
source("tools/msrv.R")

# Check DEBUG and NOT_CRAN environment variables.
env_debug <- Sys.getenv("DEBUG")
env_not_cran <- Sys.getenv("NOT_CRAN")

# Check if a vendored tarball exists.
vendor_exists <- file.exists("src/rust/vendor.tar.xz")

is_not_cran <- env_not_cran != ""
is_debug <- env_debug != ""

if (is_debug) {
  is_not_cran <- TRUE
  message("Creating DEBUG build.")
}

if (!is_not_cran) {
  message("Building for CRAN / isolated build environment.")
}

# Set CRAN flags only if NOT_CRAN is empty and vendored crates are present.
.cran_flags <- ifelse(
  !is_not_cran && vendor_exists,
  "-j 2 --offline",
  ""
)

# Isolate CARGO_HOME for CRAN or offline vendored builds; allow cache reuse on NOT_CRAN (e.g. R-universe).
.cargo_home_export <- ifelse(
  !is_not_cran || vendor_exists,
  'export CARGO_HOME="$(CARGOTMP)" && ',
  ""
)

.profile <- ifelse(is_debug, "", "--release")
.clean_targets <- ifelse(is_debug, "", "$(TARGET_DIR)")

# Support webR target.
webr_target <- "wasm32-unknown-emscripten"
is_wasm <- identical(R.version$platform, webr_target)
if (is_wasm) {
  message("Building for WebR.")
}

target_libpath <- if (is_wasm) webr_target else NULL
cfg <- if (is_debug) "debug" else "release"

.libdir <- paste(c(target_libpath, cfg), collapse = "/")
.target <- ifelse(is_wasm, paste0("--target=", webr_target), "")
.panic_exports <- ifelse(
  is_wasm,
  'CARGO_PROFILE_DEV_PANIC="abort" CARGO_PROFILE_RELEASE_PANIC="abort" ',
  ""
)

is_windows <- .Platform[["OS.type"]] == "windows"
.windows_target <- if (grepl("aarch", R.version$platform)) {
  "aarch64-pc-windows-gnullvm"
} else if (grepl("clang", Sys.getenv("R_COMPILED_BY"))) {
  "x86_64-pc-windows-gnullvm"
} else if (grepl("i386", R.version$platform)) {
  "i686-pc-windows-gnu"
} else {
  "x86_64-pc-windows-gnu"
}

mv_fp <- ifelse(is_windows, "src/Makevars.win.in", "src/Makevars.in")
mv_ofp <- ifelse(is_windows, "src/Makevars.win", "src/Makevars")

if (file.exists(mv_ofp)) {
  message("Cleaning previous `", mv_ofp, "`.")
  invisible(file.remove(mv_ofp))
}

mv_txt <- readLines(mv_fp)

new_txt <- gsub("@CRAN_FLAGS@", .cran_flags, mv_txt, fixed = TRUE) |>
  gsub("@CARGO_HOME_EXPORT@", .cargo_home_export, x = _, fixed = TRUE) |>
  gsub("@PROFILE@", .profile, x = _, fixed = TRUE) |>
  gsub("@WINDOWS_TARGET@", .windows_target, x = _, fixed = TRUE) |>
  gsub("@CLEAN_TARGET@", .clean_targets, x = _, fixed = TRUE) |>
  gsub("@LIBDIR@", .libdir, x = _, fixed = TRUE) |>
  gsub("@TARGET@", .target, x = _, fixed = TRUE) |>
  gsub("@PANIC_EXPORTS@", .panic_exports, x = _, fixed = TRUE)

message("Writing `", mv_ofp, "`.")
con <- file(mv_ofp, open = "wb")
writeLines(new_txt, con, sep = "\n")
close(con)

message("`tools/config.R` has finished.")
