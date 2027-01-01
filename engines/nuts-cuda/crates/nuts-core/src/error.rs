//! Error types for `nuts-core`.

use std::fmt;

/// Result alias for `nuts-core` operations.
pub type Result<T> = std::result::Result<T, NutsError>;

/// Structured errors returned by formula parsing, model compilation, sampling, and diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NutsError {
    /// Invalid input dimensions, parameters, or configuration.
    InvalidInput(String),
    /// Formula syntax or semantic specification error.
    FormulaError(String),
    /// Vector or matrix dimension mismatch.
    DimensionMismatch(String),
    /// Numerical failure (non-finite value, non-SPD matrix, degenerate gradient).
    NumericalError(String),
    /// Sampler or optimizer convergence/configuration issue.
    ConvergenceError(String),
    /// JSON parsing or formatting error.
    JsonError(String),
}

impl fmt::Display for NutsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::FormulaError(msg) => write!(f, "formula error: {msg}"),
            Self::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            Self::NumericalError(msg) => write!(f, "numerical error: {msg}"),
            Self::ConvergenceError(msg) => write!(f, "convergence error: {msg}"),
            Self::JsonError(msg) => write!(f, "json error: {msg}"),
        }
    }
}

impl std::error::Error for NutsError {}
