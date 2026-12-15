# jaspBayesCore

R bindings (`extendr`) to the pure-Rust [`jaspbayes-core`](../crates/jaspbayes-core) Bayesian statistics engine for JASP — replacing `BayesFactor`, `BAS`, `abtest`, `bstats`, `rstanarm`, `rstan`, `stanova`, `loo`, and `emmeans` with zero Stan/C++ runtime dependencies.

## Installation from JASP R-universe

Once published to `jasp-stats.r-universe.dev`, precompiled binaries for Windows, macOS (Intel & Apple Silicon), and Linux install directly without a local Rust toolchain:

```r
install.packages(
  "jaspBayesCore",
  repos = c("https://jasp-stats.r-universe.dev", "https://cloud.r-project.org")
)
```

### Adding to `jasp-stats/jasp-stats.r-universe.dev` (`packages.json`)

Add the following entry to `packages.json` in `jasp-stats/jasp-stats.r-universe.dev`:

```json
{
  "package": "jaspBayesCore",
  "url": "https://github.com/jasp-stats/jaspBayesCore",
  "branch": "main",
  "subdir": "r-pkg"
}
```

Because `DESCRIPTION` declares `Config/build/bootstrap: TRUE`, R-universe automatically runs `bootstrap.R` prior to `R CMD build`, staging `../crates/jaspbayes-core` into `src/rust/jaspbayes-core` so the source tarball is completely self-contained.

## Local Development

```bash
# Build & install locally (reuses your local Cargo cache)
NOT_CRAN=true R CMD INSTALL r-pkg

# Regenerate extendr R wrappers and roxygen2 docs after changing Rust #[extendr] exports
DEBUG=true NOT_CRAN=true ROXYGEN_PKG=1 R CMD INSTALL r-pkg
Rscript -e 'roxygen2::roxygenise("r-pkg")'

# Build bootstrapped source tarball & run full R CMD check
NOT_CRAN=true Rscript -e '
  tb <- pkgbuild::build("r-pkg")
  rcmdcheck::rcmdcheck(tb, args = "--no-manual")
'
```
