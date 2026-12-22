//! Bayesian Frequency Tests (`jaspFrequencies` equivalent):
//!
//! - Exact Bayesian Binomial Test (`binomial_bf`)
//! - Exact Bayesian Multinomial Test (`multinomial_bf`)
//! - Exact Bayesian Contingency Tables (`contingency_table_bf`, Gunel & Dickey 1974 / Jamil et al. 2017)
//! - Exact Bayesian A/B Test (`ab_test_bf`, Kass & Vaidyanathan 1992 / Gronau et al. 2021)

pub mod abtest;
pub mod binomial;
pub mod contingency;
pub mod informed;
pub mod loglinear;
pub mod multinomial;

pub use abtest::{ab_test_bf, AbTestPrior, AbTestResult};
pub use binomial::{binomial_bf, binomial_sequential, BinomialResult};
pub use contingency::{
    contingency_table_bf, contingency_table_bf_ext, ContingencyResult, ContingencyResultExt,
    ContingencySampling, OddsRatioSummary,
};
pub use informed::{informed_binomial_bf, informed_multinomial_bf, InformedFrequencyResult};
pub use loglinear::{
    loglinear_bf, LogLinearCoeffRow, LogLinearColMeta, LogLinearModelRow, LogLinearPrior,
    LogLinearResult, LogLinearSubmodelParam, LogLinearSubmodelResult,
};
pub use multinomial::{multinomial_bf, MultinomialCategorySummary, MultinomialResult};
