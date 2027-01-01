//! Error types for `pdslasso-core`.

use std::fmt;

/// Result alias for `pdslasso-core` operations.
pub type Result<T> = std::result::Result<T, PdslassoError>;

/// Errors returned by `pdslasso-core` solvers, estimators, and parsers.
#[derive(Debug, Clone, PartialEq)]
pub enum PdslassoError {
    /// Input arrays, dimensions, or hyperparameters are invalid or non-finite.
    InvalidInput(String),
    /// Vector or matrix dimensions do not match.
    DimensionMismatch {
        /// Expected dimension or length.
        expected: usize,
        /// Observed dimension or length.
        got: usize,
        /// Descriptive context.
        context: String,
    },
    /// Linear system or Gram matrix is singular or rank-deficient.
    SingularMatrix(String),
    /// Iterative optimization failed to converge within tolerance.
    NonConvergence {
        /// Number of iterations attempted.
        iterations: usize,
        /// Final residual or KKT violation norm.
        residual: f64,
    },
    /// JSON or CSV parsing error.
    ParseError(String),
    /// I/O error.
    IoError(String),
}

impl fmt::Display for PdslassoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::DimensionMismatch {
                expected,
                got,
                context,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {got}"
            ),
            Self::SingularMatrix(msg) => write!(f, "singular matrix: {msg}"),
            Self::NonConvergence {
                iterations,
                residual,
            } => write!(
                f,
                "solver did not converge after {iterations} iterations (residual={residual:.3e})"
            ),
            Self::ParseError(msg) => write!(f, "parse error: {msg}"),
            Self::IoError(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for PdslassoError {}

impl From<std::io::Error> for PdslassoError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err.to_string())
    }
}
