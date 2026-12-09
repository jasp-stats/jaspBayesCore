//! Bayesian Frequency Tests (`jaspFrequencies` equivalent):
//!
//! - Exact Bayesian Binomial Test (`binomial_bf`)
//! - Exact Bayesian Multinomial Test (`multinomial_bf`)
//! - Exact Bayesian Contingency Tables (`contingency_table_bf`, Gunel & Dickey 1974 / Jamil et al. 2017)
//! - Exact Bayesian A/B Test (`ab_test_bf`, Kass & Vaidyanathan 1992 / Gronau et al. 2021)

pub mod abtest;
pub mod binomial;
pub mod contingency;
pub mod multinomial;

pub use abtest::{ab_test_bf, AbTestPrior, AbTestResult};
pub use binomial::{binomial_bf, BinomialResult};
pub use contingency::{
    contingency_table_bf, ContingencyResult, ContingencySampling, OddsRatioSummary,
};
pub use multinomial::{multinomial_bf, MultinomialCategorySummary, MultinomialResult};
