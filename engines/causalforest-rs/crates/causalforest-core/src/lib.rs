//! Pure `std` Rust high-throughput Generalized Random Forests (`grf`), `ranger` forests,
//! Stata 19 `cate` cross-fitted estimators, heterogeneity inference (`BLP`, `GATES`, `CLAN`, `RATE`),
//! exact depth-$k$ optimal policy trees (`policy_tree`), and numeric Arrow IPC / Parquet / CSV I/O.
//!
//! # Key Estimators & Features
//! - **Generalized Random Forests (`grf`)**: Honest sample-splitting `CausalForest` (Robinson
//!   orthogonalization, ATE/ATT/ATC/ATO overlap weights), `MultiArmCausalForest`,
//!   `InstrumentalForest` (local IV / CLATE), `CausalSurvivalForest` (Cui et al. 2023 doubly-robust
//!   RMST & survival probability under right censoring), `LocalLinearForest` (Friedberg et al. 2020),
//!   and `QuantileForest` (Athey-Tibshirani-Wager 2019 gradient quantile splits).
//! - **Ranger Multi-Threaded Forests (`ranger`)**: `RegressionForest`, `ClassificationForest`,
//!   `ProbabilityForest`, and `SurvivalForest` (exact Log-Rank, martingale score, & Harrell C-index).
//! - **Uncertainty Quantification**: Bag-of-Little-Bootstraps (BLB) half-sample pairing and
//!   finite-$B$ bias-corrected Infinitesimal Jackknife (IJ) cluster-robust standard errors.
//! - **Stata 19 `cate` & Inference (`cate`)**: Cross-fitted `PO` (T-learner), `AIPW`, `DR-learner`,
//!   and `R-learner`, plus Chernozhukov et al. (2018) `BLP`, `test_calibration`, `GATES`, `CLAN`,
//!   and Yadlowsky et al. (2025) `RATE` (`AUTOC` / `QINI` / `TOC`).
//! - **Optimal Policy Assignment (`policy`)**: Athey & Wager (2021) exact depth-$k$ (`k <= 64`)
//!   globally optimal policy trees via regret-monotonicity branch and bound.
//! - **Zero-Dependency Columnar I/O (`arrow_io`)**: Pure-Rust `ARROW1` Arrow IPC reader/writer,
//!   minimal `PAR1` Parquet reader (`PLAIN`/`RLE_DICTIONARY`, `UNCOMPRESSED`/`GZIP`), and CSV parser.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod arrow_io;
pub mod cate;
pub mod error;
pub mod grf;
pub mod json;
pub mod linalg;
pub mod math;
pub mod policy;
pub mod ranger;
pub mod tree;

pub use arrow_io::ColumnTable;
pub use cate::{
    assign_quantile_groups, best_linear_projection, clan, fit_cate, gates,
    rank_average_treatment_effect, test_calibration, BlpResult, CalibrationResult, CateConfig,
    CateMethod, CateResult, ClanVariable, GatesGroup, GatesResult, RateResult, RateTarget,
    RegressionTerm, TocPoint,
};
pub use error::{CausalForestError, Result};
pub use grf::{
    AteEstimate, CausalForest, CausalForestOptions, CausalSurvivalForest, CausalSurvivalTarget,
    InstrumentalForest, LocalLinearForest, MultiArmCausalForest, MultiArmPrediction, TargetSample,
};
pub use json::JsonValue;
pub use linalg::{weighted_ols, weighted_ols_sandwich, weighted_ridge, Covariance, Mat, OlsFit};
pub use policy::{
    binary_rewards_from_dr, fit_policy_tree, PolicyNode, PolicyTree, PolicyTreeConfig,
};
pub use ranger::{
    harrell_c_index, ClassificationForest, ForestPrediction, QuantileForest, RegressionForest,
    SurvivalForest, SurvivalPrediction, SurvivalSplitRule,
};
pub use tree::{
    blb_group_variance, infinitesimal_jackknife_variance, ClusterIndex, FeatureStore, ForestConfig,
    Tree, TreeNode,
};
