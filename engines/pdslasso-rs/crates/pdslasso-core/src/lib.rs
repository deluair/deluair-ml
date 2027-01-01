//! Sparse high-dimensional regularized causal inference and double/debiased machine
//! learning engine in pure `std` Rust:
//! - `lasso2` (`lasso`): Elastic Net, Lasso, Ridge, Adaptive Lasso, and Belloni-Chernozhukov-Wang
//!   (2011) Square-Root Lasso with strong + Gap-Safe sequential screening rules, KKT checks, IC/CV,
//!   and Post-Lasso OLS.
//! - `rlasso`: Belloni-Chernozhukov-Hansen (2012, 2014) rigorous plugin Lasso with homoskedastic,
//!   heteroskedastic, and cluster-robust scores, X-independent bounds, and CCK Gaussian multiplier
//!   bootstrap sup-score quantiles.
//! - `pdslasso` / `dsregress` / `poregress` / `xporegress` / `dslogit` / `dspois` (`pds`):
//!   Post-double-selection, partialling-out, and cross-fitted orthogonalized inference for linear,
//!   Logit, and Poisson models with HDFE absorption and HC/cluster VCEs.
//! - `ivlasso` / `poivregress` / `xpoivregress` (`ivlasso`): High-dimensional optimal-instrument
//!   selection (BCCH 2012), CHS (2015) sup-score weak-IV test, and Anderson-Rubin inference.
//! - `ddml`: Ahrens-Hansen-Schaffer-Wiemann (2024) multi-learner cross-fitted DML stacking (PLR,
//!   Interactive ATE/ATET, PLIV, Interactive IV/LATE) with NNLS/simplex weights, median-across-splits
//!   aggregation, and `std::thread::scope` parallelism.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod basis;
pub mod csv;
pub mod ddml;
pub mod error;
pub mod ivlasso;
pub mod json;
pub mod lasso;
pub mod linalg;
pub mod pds;
pub mod rlasso;

pub use basis::{expand_basis, BasisConfig, BasisExpansion};
pub use csv::{is_missing_token, CompleteCaseData, CsvTable};
pub use ddml::{
    fit_ddml, DdmlConfig, DdmlModel, DdmlResult, InteractiveEstimand, LearnerKind,
    NuisanceDiagnostics, SplitEstimate, StackingMethod,
};
pub use error::{PdslassoError, Result};
pub use ivlasso::{fit_iv_lasso, IvLassoConfig, IvLassoMethod, IvLassoResult, WeakIvDiagnostics};
pub use json::JsonValue;
pub use lasso::{
    compute_lambda_max, cv_lasso, fit_lasso, fit_lasso_path, partial_out_before_lasso,
    select_by_ic, CvLassoResult, LassoConfig, LassoFit, LassoMethod, LassoPathResult,
    SelectionCriterion,
};
pub use linalg::{
    absorb_hdfe, partial_out_controls, ridge_closed_form, solve_nnls, symmetric_eigen, CscMatrix,
    VceType,
};
pub use pds::{
    fit_ds_glm, fit_pds_ols, DsGlmConfig, DsGlmFamily, DsGlmResult, PdsConfig, PdsMethod, PdsResult,
};
pub use rlasso::{fit_rlasso, RlassoConfig, RlassoPenaltyMode, RlassoResult, RlassoScoreMode};
