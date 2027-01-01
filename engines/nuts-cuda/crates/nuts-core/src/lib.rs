//! Pure Rust batched multi-chain HMC/NUTS and ChEES-HMC with reverse-mode autodiff,
//! formula-driven hierarchical GLMMs, Pathfinder variational initialization,
//! Vehtari et al. (2021) split-Rhat/bulk-tail ESS diagnostics, and PSIS-LOO cross-validation.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod ad;
pub mod chees;
pub mod data;
pub mod diagnostics;
pub mod error;
pub mod formula;
pub mod gaussian;
pub mod json;
pub mod loo;
pub mod math;
pub mod model;
pub mod nuts;
pub mod panel;
pub mod pathfinder;

pub use chees::{run_chees_hmc, CheesConfig};
pub use diagnostics::{compute_ebfmi, diagnose_parameter, ParamDiagnostics};
pub use error::{NutsError, Result};
pub use formula::{
    compile_linear_predictor, parse_formula, CompiledLinearPredictor, CompiledRandomBlock,
    DataFrame, LinearFormulaSpec, Parameterization, RandomTermSpec,
};
pub use json::JsonValue;
pub use loo::{psis_loo, psis_smooth_log_weights, ParetoKCounts, PsisLooResult, PsisWeights};
pub use model::{GlmmModel, GlmmSpec, Likelihood, LogPosterior, PriorConfig};
pub use nuts::{run_nuts, MetricKind, NutsConfig, SamplerResult};
pub use pathfinder::{run_pathfinder, PathfinderConfig, PathfinderResult};
