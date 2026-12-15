desc <- read.dcf("DESCRIPTION")

if (!"SystemRequirements" %in% colnames(desc)) {
  stop(
    "`SystemRequirements` not found in `DESCRIPTION`.\n",
    "Please specify `SystemRequirements: Cargo (Rust's package manager), rustc`"
  )
}

sysreqs <- desc[, "SystemRequirements"]

if (!grepl("cargo", sysreqs, ignore.case = TRUE)) {
  stop("You must specify `Cargo (Rust's package manager)` in your `SystemRequirements`")
}

if (!grepl("rustc", sysreqs, ignore.case = TRUE)) {
  stop("You must specify `Cargo (Rust's package manager), rustc` in your `SystemRequirements`")
}

parts <- strsplit(sysreqs, ", ")[[1]]
rustc_ver <- parts[grepl("rustc", parts)]

no_cargo_msg <- c(
  "----------------------- [CARGO NOT FOUND]--------------------------",
  "The 'cargo' command was not found on the PATH. Please install Cargo",
  "from: https://www.rust-lang.org/tools/install",
  "-------------------------------------------------------------------"
)

no_rustc_msg <- c(
  "----------------------- [RUST NOT FOUND]---------------------------",
  "The 'rustc' compiler was not found on the PATH. Please install",
  paste(rustc_ver, "or higher from: https://www.rust-lang.org/tools/install"),
  "-------------------------------------------------------------------"
)

home_dir <- if (.Platform$OS.type == "windows" && nzchar(Sys.getenv("USERPROFILE"))) {
  Sys.getenv("USERPROFILE")
} else {
  Sys.getenv("HOME")
}
cargo_bin <- file.path(home_dir, ".cargo", "bin")
path_sep <- .Platform$path.sep
Sys.setenv(PATH = paste(Sys.getenv("PATH"), cargo_bin, sep = path_sep))

rustc_version <- tryCatch(
  system2("rustc", "--version", stdout = TRUE, stderr = TRUE),
  error = function(e) stop(paste(no_rustc_msg, collapse = "\n"))
)
if (length(rustc_version) == 0L) {
  stop(paste(no_rustc_msg, collapse = "\n"))
}

cargo_version <- tryCatch(
  system2("cargo", "--version", stdout = TRUE, stderr = TRUE),
  error = function(e) stop(paste(no_cargo_msg, collapse = "\n"))
)
if (length(cargo_version) == 0L) {
  stop(paste(no_cargo_msg, collapse = "\n"))
}

extract_semver <- function(ver) {
  v <- paste(ver, collapse = " ")
  if (grepl("\\d+\\.\\d+(\\.\\d+)?", v)) {
    sub(".*?(\\d+\\.\\d+(\\.\\d+)?).*", "\\1", v)
  } else {
    NA_character_
  }
}

msrv <- extract_semver(rustc_ver)
current_rust_version <- extract_semver(rustc_version)

if (!is.na(msrv) && !is.na(current_rust_version)) {
  if (utils::compareVersion(msrv, current_rust_version) == 1L) {
    stop(sprintf(
      "\n------------------ [UNSUPPORTED RUST VERSION]------------------\n- Minimum supported Rust version is %s.\n- Installed Rust version is %s.\n---------------------------------------------------------------",
      msrv,
      current_rust_version
    ))
  }
}

message(sprintf("Using %s\nUsing %s", cargo_version[1L], rustc_version[1L]))
