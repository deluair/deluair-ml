//! Pure Rust reverse-mode autodiff Bayesian inference engine.
//!
//! Portable multi-threaded CPU implementation (`std::thread::scope`) covering:
//! - Reverse-mode Wengert-tape autodiff (`ad`) & JSON/closure/preset probabilistic models (`models`)
//! - Batched multi-chain Dynamic NUTS with Nesterov dual averaging and Stan windowed diagonal/dense
//!   mass-matrix adaptation (`hmc`)
//! - Massively parallel SoA ChEES-HMC with Halton trajectory jitter and harmonic-mean step-size
//!   adaptation (`chees`)
//! - Herbst-Schorfheide adaptive tempered Sequential Monte Carlo with ESS bisection, systematic/stratified
//!   resampling, HMC & Block-RWMH mutation kernels, and estimated marginal data density / Bayes factors (`smc`)
//! - Mean-field & full-rank Stochastic ADVI + Multi-Path quasi-Newton Pathfinder with PSIS warm-starts (`vi`)
//! - Vehtari et al. (2021) rank-normalized Split-$\hat{R}$, Bulk-ESS, Tail-ESS, E-BFMI, and PSIS-LOO (`diag`)

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod ad;
pub mod chees;
pub mod diag;
pub mod empirical;
pub mod error;
pub mod hmc;
pub mod json;
pub mod math;
pub mod models;
pub mod regression;
pub mod smc;
pub mod vi;

pub use ad::{eval_soa_batch, eval_tape_fn, Tape, Var};
pub use chees::{run_chees, CheesConfig, CheesResult};
pub use diag::{e_bfmi, psis_loo, summarize_parameter, ParamDiag, PsisLooResult};
pub use error::{HmcSmcError, HmcSmcResult};
pub use hmc::{run_nuts, MetricType, NutsConfig, NutsResult};
pub use models::{
    BayesianLogisticModel, BimodalMixtureModel, ClosureModel, ConjugateNormalModel,
    EightSchoolsModel, GraphModel, HorseshoeRegressionModel, MvNormalLkjModel, ProbModel,
};
pub use smc::{
    log_bayes_factor, run_smc, MutationKernel, ResamplingMethod, SmcConfig, SmcParamSummary,
    SmcResult, SmcStageInfo,
};
pub use vi::{
    run_advi, run_pathfinder, AdviConfig, AdviFamily, AdviResult, PathfinderConfig,
    PathfinderResult, ViOptimizer, ViParamSummary,
};
