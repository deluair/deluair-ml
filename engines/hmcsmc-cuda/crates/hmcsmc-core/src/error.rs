//! Error types for the `hmcsmc-core` Bayesian inference library.

use std::fmt;

/// Result alias for `hmcsmc-core` operations.
pub type HmcSmcResult<T> = Result<T, HmcSmcError>;

/// Errors returned by autodiff, model construction, MCMC/SMC/VI inference, and diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub enum HmcSmcError {
    /// Invalid hyperparameter, count, or constraint specification.
    InvalidInput(String),
    /// Vector, matrix, or chain array dimension mismatch.
    DimensionMismatch(String),
    /// Non-finite value, non-PSD covariance/metric, or numerical overflow/underflow.
    NumericalFailure(String),
    /// JSON or model specification parsing failure.
    ParseError(String),
    /// Optimization, adaptation, or solver failed to converge.
    ConvergenceFailure(String),
}

impl fmt::Display for HmcSmcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            Self::NumericalFailure(msg) => write!(f, "numerical failure: {msg}"),
            Self::ParseError(msg) => write!(f, "parse error: {msg}"),
            Self::ConvergenceFailure(msg) => write!(f, "convergence failure: {msg}"),
        }
    }
}

impl std::error::Error for HmcSmcError {}
