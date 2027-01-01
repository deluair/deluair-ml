//! Error types for `causalforest-core`.

use std::fmt;

/// Convenient result alias using [`CausalForestError`].
pub type Result<T> = std::result::Result<T, CausalForestError>;

/// Errors returned by forest estimators, inference routines, policy trees, and columnar parsers.
#[derive(Debug, Clone, PartialEq)]
pub enum CausalForestError {
    /// Invalid user input or domain violation (e.g., empty sample, invalid quantile, missing treatment arm).
    InvalidInput(String),
    /// Matrix, vector, or column dimension mismatch.
    DimensionMismatch(String),
    /// Singular or ill-conditioned matrix encountered during linear algebra solve.
    SingularMatrix(String),
    /// Numerical overflow, NaN, or non-finite value encountered during estimation.
    NumericalFailure(String),
    /// Iterative optimizer or cross-fitter failed to converge.
    ConvergenceFailure(String),
    /// JSON parsing error.
    JsonParseError(String),
    /// Binary Arrow/Parquet or CSV I/O and decoding error.
    IoError(String),
}

impl fmt::Display for CausalForestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            Self::SingularMatrix(msg) => write!(f, "singular matrix: {msg}"),
            Self::NumericalFailure(msg) => write!(f, "numerical failure: {msg}"),
            Self::ConvergenceFailure(msg) => write!(f, "convergence failure: {msg}"),
            Self::JsonParseError(msg) => write!(f, "json parse error: {msg}"),
            Self::IoError(msg) => write!(f, "io/codec error: {msg}"),
        }
    }
}

impl std::error::Error for CausalForestError {}
