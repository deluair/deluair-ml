//! Multi-learner cross-fitted Double/Debiased Machine Learning (`ddml`) following
//! Ahrens-Hansen-Schaffer-Wiemann (2024) and Chernozhukov et al. (2018):
//! PLR, Interactive Regression (ATE/ATET), PLIV, and Interactive IV (LATE),
//! with OLS, Ridge, CV-Lasso, CV-ElasticNet, Rigorous RLasso, Random Forest,
//! and Gradient-Boosted Trees learners, NNLS / simplex stacking, multi-split
//! median aggregation, and `std::thread::scope` parallelism.

use crate::error::{PdslassoError, Result};
use crate::lasso::{cv_lasso, fit_lasso, LassoConfig, LassoMethod};
use crate::linalg::{
    chi2_sf, dot, invert_matrix, norm_cdf, ols_fit, remap_ids, ridge_closed_form, solve_nnls,
    t_two_sided_pvalue, validate_clusters, validate_xy, SplitMix64, VceType,
};
use crate::rlasso::{fit_rlasso, RlassoConfig};

/// Structural causal model supported by `ddml`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DdmlModel {
    /// Partially Linear Regression: `Y = theta * D + g(X) + U`, `D = m(X) + V`.
    #[default]
    Plr,
    /// Interactive Regression Model (binary `D in {0, 1}`): ATE & ATET.
    Interactive,
    /// Partially Linear IV: `Y = theta * D + g(X) + U`, `D = m(X, Z) + V`.
    Pliv,
    /// Interactive IV Model (binary `D in {0, 1}`, binary `Z in {0, 1}`): LATE.
    InteractiveIv,
}

/// Target estimand for Interactive Regression (`DdmlModel::Interactive`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InteractiveEstimand {
    /// Average Treatment Effect (ATE).
    #[default]
    Ate,
    /// Average Treatment Effect on the Treated (ATET).
    Atet,
}

/// Base learner specification for `ddml` nuisance estimation.
#[derive(Debug, Clone, PartialEq)]
pub enum LearnerKind {
    /// Ordinary Least Squares (with small ridge guard if `p >= n`).
    Ols,
    /// Ridge regression (uses specified `lambda` or GCV-selected `lambda` if `None`).
    Ridge {
        /// Optional fixed L2 penalty; if `None`, tuned via generalized cross-validation.
        lambda: Option<f64>,
    },
    /// Cross-validated L1 Lasso (`lambda.min`).
    Lasso {
        /// Inner CV folds (e.g. `5`).
        n_folds: usize,
    },
    /// Cross-validated Elastic Net (`lambda.min`).
    ElasticNet {
        /// L1 ratio `alpha in (0, 1]`.
        alpha: f64,
        /// Inner CV folds.
        n_folds: usize,
    },
    /// Belloni-Chernozhukov-Hansen rigorous plugin Lasso with Post-Lasso OLS.
    Rlasso,
    /// Random Forest of CART regression trees.
    RandomForest {
        /// Number of trees.
        n_trees: usize,
        /// Maximum depth per tree.
        max_depth: usize,
        /// Minimum samples per leaf.
        min_samples_leaf: usize,
    },
    /// Gradient-Boosted Regression Trees (CART stagewise additive model).
    GradientBoostedTrees {
        /// Number of boosting stages.
        n_trees: usize,
        /// Shrinkage learning rate.
        learning_rate: f64,
        /// Maximum tree depth.
        max_depth: usize,
    },
}

impl LearnerKind {
    /// Human-readable learner label.
    pub fn label(&self) -> String {
        match self {
            Self::Ols => "ols".to_string(),
            Self::Ridge { .. } => "ridge".to_string(),
            Self::Lasso { .. } => "lasso".to_string(),
            Self::ElasticNet { alpha, .. } => format!("enet({alpha:.2})"),
            Self::Rlasso => "rlasso".to_string(),
            Self::RandomForest { n_trees, .. } => format!("rf({n_trees})"),
            Self::GradientBoostedTrees { n_trees, .. } => format!("gbt({n_trees})"),
        }
    }
}

/// Stacking / ensemble aggregation rule across base learners.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StackingMethod {
    /// Non-negative least squares (`w >= 0`, AHSW 2024 `nnls`).
    Nnls,
    /// Non-negative least squares constrained to the unit simplex (`w >= 0, sum w = 1`, `nnls1`).
    #[default]
    NnlsSimplex,
    /// Unconstrained OLS stacking weights.
    Ols,
    /// Single best learner with minimum out-of-fold MSE.
    SingleBest,
    /// Equal-weight average across all learners.
    Average,
}

/// Configuration for `ddml` estimation.
#[derive(Debug, Clone)]
pub struct DdmlConfig {
    /// Structural causal model.
    pub model: DdmlModel,
    /// Target estimand when `model == Interactive`.
    pub interactive_estimand: InteractiveEstimand,
    /// Candidate base learners stacked for each nuisance equation.
    pub learners: Vec<LearnerKind>,
    /// Stacking combiner rule.
    pub stacking: StackingMethod,
    /// Number of cross-fitting folds (`K >= 2`).
    pub n_folds: usize,
    /// Number of independent random splits for median aggregation (`n_splits >= 1`).
    pub n_splits: usize,
    /// Variance-covariance estimator (`Hc0`, `Hc1`, `Homoskedastic`, `Cluster`).
    pub vce: VceType,
    /// Propensity score trimming bound for Interactive / InteractiveIv (`[trim, 1 - trim]`).
    pub propensity_trim: f64,
    /// Base PRNG seed.
    pub seed: u64,
    /// Explicit worker thread count (`Some(1)` for single-thread, `None` for all cores).
    pub threads: Option<usize>,
}

impl Default for DdmlConfig {
    fn default() -> Self {
        Self {
            model: DdmlModel::Plr,
            interactive_estimand: InteractiveEstimand::Ate,
            learners: vec![
                LearnerKind::Ols,
                LearnerKind::Ridge { lambda: None },
                LearnerKind::Lasso { n_folds: 5 },
                LearnerKind::Rlasso,
                LearnerKind::RandomForest {
                    n_trees: 25,
                    max_depth: 5,
                    min_samples_leaf: 5,
                },
            ],
            stacking: StackingMethod::NnlsSimplex,
            n_folds: 5,
            n_splits: 1,
            vce: VceType::Hc1,
            propensity_trim: 0.01,
            seed: 42,
            threads: None,
        }
    }
}

/// Stacking diagnostics for a single nuisance equation (`E[Y|X]`, `E[D|X]`, etc.).
#[derive(Debug, Clone)]
pub struct NuisanceDiagnostics {
    /// Nuisance equation name (e.g. `"y_on_x"`, `"d0_on_x"`, `"g0"`, `"g1"`, `"m"`).
    pub name: String,
    /// Out-of-fold MSE of each candidate learner.
    pub learner_mses: Vec<f64>,
    /// Final stacking weights assigned to each candidate learner.
    pub weights: Vec<f64>,
    /// Out-of-fold MSE of the stacked ensemble.
    pub stacked_mse: f64,
}

/// Per-split estimation result prior to median aggregation.
#[derive(Debug, Clone)]
pub struct SplitEstimate {
    /// Split index (`0..n_splits`).
    pub split_idx: usize,
    /// Point estimates (`K_d` or `1` for Interactive/LATE).
    pub coef: Vec<f64>,
    /// Standard errors.
    pub se: Vec<f64>,
    /// Nuisance stacking diagnostics for this split.
    pub nuisances: Vec<NuisanceDiagnostics>,
}

/// Output from `ddml` estimation.
#[derive(Debug, Clone)]
pub struct DdmlResult {
    /// Model type estimated.
    pub model: DdmlModel,
    /// Median-aggregated causal parameter estimates (length `K_d` or `1`).
    pub coef: Vec<f64>,
    /// Median-aggregated standard errors (`sqrt(se_s^2 + (theta_s - theta_med)^2)`).
    pub se: Vec<f64>,
    /// t / z statistics.
    pub t_stat: Vec<f64>,
    /// Two-sided p-values.
    pub p_value: Vec<f64>,
    /// 95% confidence interval lower bounds.
    pub ci_low: Vec<f64>,
    /// 95% confidence interval upper bounds.
    pub ci_high: Vec<f64>,
    /// Joint Wald chi-squared statistic (`H_0: theta = 0`).
    pub wald_chi2: f64,
    /// Joint Wald p-value.
    pub wald_pvalue: f64,
    /// Learner labels matching weights/MSE vectors.
    pub learner_labels: Vec<String>,
    /// Mean stacking weights and out-of-fold MSEs across splits per nuisance equation.
    pub nuisance_summary: Vec<NuisanceDiagnostics>,
    /// Individual split estimates.
    pub splits: Vec<SplitEstimate>,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of covariates `p`.
    pub p_controls: usize,
    /// Number of worker threads actually used.
    pub threads_used: usize,
}

/// Fits `ddml` (PLR, Interactive ATE/ATET, PLIV, or Interactive IV/LATE).
pub fn fit_ddml(
    y: &[f64],
    d_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    z_cols: Option<&[Vec<f64>]>,
    clusters: Option<&[usize]>,
    config: &DdmlConfig,
) -> Result<DdmlResult> {
    let n = y.len();
    if d_cols.is_empty() {
        return Err(PdslassoError::InvalidInput(
            "d_cols must contain at least one treatment variable".to_string(),
        ));
    }
    if config.learners.is_empty() {
        return Err(PdslassoError::InvalidInput(
            "learners list cannot be empty".to_string(),
        ));
    }
    if config.n_folds < 2 || config.n_folds > n {
        return Err(PdslassoError::InvalidInput(format!(
            "n_folds={} must lie in 2..={n}",
            config.n_folds
        )));
    }
    if config.n_splits == 0 {
        return Err(PdslassoError::InvalidInput(
            "n_splits must be >= 1".to_string(),
        ));
    }
    let _ = validate_xy(y, d_cols)?;
    let (_, p) = validate_xy(y, x_cols)?;
    if p == 0 {
        return Err(PdslassoError::InvalidInput(
            "x_cols must contain at least one control covariate".to_string(),
        ));
    }
    if config.vce.requires_clusters() {
        let cl = clusters.ok_or_else(|| {
            PdslassoError::InvalidInput("Cluster VCE requires cluster IDs".to_string())
        })?;
        let _ = validate_clusters(cl, n)?;
    }

    match config.model {
        DdmlModel::Interactive => {
            if d_cols.len() != 1 {
                return Err(PdslassoError::InvalidInput(
                    "Interactive model requires exactly 1 binary treatment column".to_string(),
                ));
            }
            for (i, &di) in d_cols[0].iter().enumerate() {
                if (di - 0.0).abs() > 1e-12 && (di - 1.0).abs() > 1e-12 {
                    return Err(PdslassoError::InvalidInput(format!(
                        "Interactive model requires binary D in {{0,1}}, got d[{i}]={di}"
                    )));
                }
            }
        }
        DdmlModel::Pliv => {
            let zs = z_cols.ok_or_else(|| {
                PdslassoError::InvalidInput("PLIV model requires instrument z_cols".to_string())
            })?;
            if zs.len() < d_cols.len() {
                return Err(PdslassoError::InvalidInput(
                    "PLIV requires #instruments >= #treatments".to_string(),
                ));
            }
            let _ = validate_xy(y, zs)?;
        }
        DdmlModel::InteractiveIv => {
            if d_cols.len() != 1 {
                return Err(PdslassoError::InvalidInput(
                    "InteractiveIv model requires exactly 1 binary treatment column".to_string(),
                ));
            }
            let zs = z_cols.ok_or_else(|| {
                PdslassoError::InvalidInput(
                    "InteractiveIv model requires 1 binary instrument column".to_string(),
                )
            })?;
            if zs.len() != 1 {
                return Err(PdslassoError::InvalidInput(
                    "InteractiveIv model requires exactly 1 binary instrument column".to_string(),
                ));
            }
            let _ = validate_xy(y, zs)?;
            for (i, (&di, &zi)) in d_cols[0].iter().zip(zs[0].iter()).enumerate() {
                if (di != 0.0 && di != 1.0) || (zi != 0.0 && zi != 1.0) {
                    return Err(PdslassoError::InvalidInput(format!(
                        "InteractiveIv requires binary D,Z in {{0,1}} at row {i}"
                    )));
                }
            }
        }
        DdmlModel::Plr => {}
    }

    let threads_used = config
        .threads
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(1)
        })
        .max(1);

    let mut split_estimates = Vec::with_capacity(config.n_splits);
    for s in 0..config.n_splits {
        let split_est =
            run_single_split(s, y, d_cols, x_cols, z_cols, clusters, config, threads_used)?;
        split_estimates.push(split_est);
    }

    let k_out = split_estimates[0].coef.len();
    let mut coef = Vec::with_capacity(k_out);
    let mut se = Vec::with_capacity(k_out);
    let mut t_stat = Vec::with_capacity(k_out);
    let mut p_value = Vec::with_capacity(k_out);
    let mut ci_low = Vec::with_capacity(k_out);
    let mut ci_high = Vec::with_capacity(k_out);
    let z_crit = 1.959_963_984_540_054;
    let df_approx = n.saturating_sub(k_out).max(1) as f64;

    for k in 0..k_out {
        let mut thetas: Vec<f64> = split_estimates.iter().map(|sp| sp.coef[k]).collect();
        let theta_med = median_sorted(&mut thetas);
        let mut adj_ses: Vec<f64> = split_estimates
            .iter()
            .map(|sp| {
                let d = sp.coef[k] - theta_med;
                (sp.se[k] * sp.se[k] + d * d).sqrt()
            })
            .collect();
        let se_med = median_sorted(&mut adj_ses);
        let t = if se_med > 1e-15 {
            theta_med / se_med
        } else {
            0.0
        };
        let pv = match config.model {
            DdmlModel::Plr | DdmlModel::Pliv => t_two_sided_pvalue(t.abs(), df_approx),
            DdmlModel::Interactive | DdmlModel::InteractiveIv => 2.0 * (1.0 - norm_cdf(t.abs())),
        };
        coef.push(theta_med);
        se.push(se_med);
        t_stat.push(t);
        p_value.push(pv);
        ci_low.push(theta_med - z_crit * se_med);
        ci_high.push(theta_med + z_crit * se_med);
    }

    let wald_chi2: f64 = coef
        .iter()
        .zip(se.iter())
        .map(|(&c, &s)| if s > 1e-15 { (c / s).powi(2) } else { 0.0 })
        .sum();
    let wald_pvalue = chi2_sf(wald_chi2, k_out as f64);

    // Average nuisance summary across splits
    let m_nuis = split_estimates[0].nuisances.len();
    let l_cnt = config.learners.len();
    let mut nuisance_summary = Vec::with_capacity(m_nuis);
    for m_idx in 0..m_nuis {
        let name = split_estimates[0].nuisances[m_idx].name.clone();
        let mut avg_mses = vec![0.0; l_cnt];
        let mut avg_w = vec![0.0; l_cnt];
        let mut avg_smse = 0.0;
        let inv_s = 1.0 / (config.n_splits as f64);
        for sp in &split_estimates {
            for l in 0..l_cnt {
                avg_mses[l] += sp.nuisances[m_idx].learner_mses[l] * inv_s;
                avg_w[l] += sp.nuisances[m_idx].weights[l] * inv_s;
            }
            avg_smse += sp.nuisances[m_idx].stacked_mse * inv_s;
        }
        nuisance_summary.push(NuisanceDiagnostics {
            name,
            learner_mses: avg_mses,
            weights: avg_w,
            stacked_mse: avg_smse,
        });
    }

    let learner_labels = config.learners.iter().map(LearnerKind::label).collect();

    Ok(DdmlResult {
        model: config.model,
        coef,
        se,
        t_stat,
        p_value,
        ci_low,
        ci_high,
        wald_chi2,
        wald_pvalue,
        learner_labels,
        nuisance_summary,
        splits: split_estimates,
        n_obs: n,
        p_controls: p,
        threads_used,
    })
}

fn median_sorted(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let m = vals.len();
    if m % 2 == 1 {
        vals[m / 2]
    } else {
        0.5 * (vals[m / 2 - 1] + vals[m / 2])
    }
}

#[allow(clippy::too_many_arguments)]
fn run_single_split(
    split_idx: usize,
    y: &[f64],
    d_cols: &[Vec<f64>],
    x_cols: &[Vec<f64>],
    z_cols: Option<&[Vec<f64>]>,
    clusters: Option<&[usize]>,
    config: &DdmlConfig,
    threads: usize,
) -> Result<SplitEstimate> {
    let n = y.len();
    let mut rng = SplitMix64::new(config.seed.wrapping_add((split_idx as u64) * 1009 + 7));
    let perm = rng.shuffled_indices(n);
    let mut fold_of = vec![0usize; n];
    for (pos, &idx) in perm.iter().enumerate() {
        fold_of[idx] = pos % config.n_folds;
    }

    match config.model {
        DdmlModel::Plr => {
            let k_d = d_cols.len();
            let (y_hat, diag_y) = cross_fit_stacked_nuisance(
                "y_on_x",
                y,
                x_cols,
                None,
                &fold_of,
                config.n_folds,
                &config.learners,
                config.stacking,
                config.seed.wrapping_add(split_idx as u64 * 17),
                threads,
            )?;
            let y_res: Vec<f64> = y
                .iter()
                .zip(y_hat.iter())
                .map(|(&yi, &yh)| yi - yh)
                .collect();

            let mut d_res = Vec::with_capacity(k_d);
            let mut nuisances = vec![diag_y];
            for (k, dk) in d_cols.iter().enumerate() {
                let (d_hat, diag_d) = cross_fit_stacked_nuisance(
                    &format!("d{k}_on_x"),
                    dk,
                    x_cols,
                    None,
                    &fold_of,
                    config.n_folds,
                    &config.learners,
                    config.stacking,
                    config
                        .seed
                        .wrapping_add((split_idx as u64) * 31 + (k as u64) + 1),
                    threads,
                )?;
                d_res.push(
                    dk.iter()
                        .zip(d_hat.iter())
                        .map(|(&di, &dh)| di - dh)
                        .collect(),
                );
                nuisances.push(diag_d);
            }

            let compute_lev = matches!(config.vce, VceType::Hc2 | VceType::Hc3);
            let ols = ols_fit(&d_res, &y_res, None, false, compute_lev)?;
            let vcov = crate::linalg::ols_vcov(&ols, &d_res, false, config.vce, clusters)?;
            let mut ses = vec![0.0; k_d];
            let rank = ols.rank;
            for (pos, &orig_k) in ols.kept_cols.iter().enumerate() {
                if orig_k < k_d {
                    ses[orig_k] = vcov[pos * rank + pos].max(0.0).sqrt();
                }
            }
            Ok(SplitEstimate {
                split_idx,
                coef: ols.coef,
                se: ses,
                nuisances,
            })
        }
        DdmlModel::Interactive => {
            let d = &d_cols[0];
            let mask_0: Vec<bool> = d.iter().map(|&di| di < 0.5).collect();
            let mask_1: Vec<bool> = d.iter().map(|&di| di >= 0.5).collect();

            let (g0, diag_g0) = cross_fit_stacked_nuisance(
                "g0(X)=E[Y|D=0,X]",
                y,
                x_cols,
                Some(&mask_0),
                &fold_of,
                config.n_folds,
                &config.learners,
                config.stacking,
                config.seed.wrapping_add(split_idx as u64 * 17 + 1),
                threads,
            )?;
            let (g1, diag_g1) = cross_fit_stacked_nuisance(
                "g1(X)=E[Y|D=1,X]",
                y,
                x_cols,
                Some(&mask_1),
                &fold_of,
                config.n_folds,
                &config.learners,
                config.stacking,
                config.seed.wrapping_add(split_idx as u64 * 17 + 2),
                threads,
            )?;
            let (m_raw, diag_m) = cross_fit_stacked_nuisance(
                "m(X)=P(D=1|X)",
                d,
                x_cols,
                None,
                &fold_of,
                config.n_folds,
                &config.learners,
                config.stacking,
                config.seed.wrapping_add(split_idx as u64 * 17 + 3),
                threads,
            )?;
            let trim = config.propensity_trim.clamp(1e-4, 0.25);
            let m: Vec<f64> = m_raw
                .into_iter()
                .map(|v| v.clamp(trim, 1.0 - trim))
                .collect();

            let (theta, psi_scores): (f64, Vec<f64>) = match config.interactive_estimand {
                InteractiveEstimand::Ate => {
                    let scores: Vec<f64> = (0..n)
                        .map(|i| {
                            (g1[i] - g0[i]) + d[i] * (y[i] - g1[i]) / m[i]
                                - (1.0 - d[i]) * (y[i] - g0[i]) / (1.0 - m[i])
                        })
                        .collect();
                    let est = scores.iter().sum::<f64>() / (n as f64);
                    (est, scores)
                }
                InteractiveEstimand::Atet => {
                    let p_d = (d.iter().sum::<f64>() / (n as f64)).max(1e-8);
                    let raw: Vec<f64> = (0..n)
                        .map(|i| {
                            d[i] * (y[i] - g0[i]) / p_d
                                - (m[i] / (1.0 - m[i])) * (1.0 - d[i]) * (y[i] - g0[i]) / p_d
                        })
                        .collect();
                    let est = raw.iter().sum::<f64>() / (n as f64);
                    // Influence function accounts for estimated p_d: psi_i = raw_i - est * d_i / p_d
                    let if_scores: Vec<f64> =
                        (0..n).map(|i| raw[i] - est * (d[i] / p_d - 1.0)).collect();
                    (est, if_scores)
                }
            };

            let se = mean_score_se(&psi_scores, theta, config.vce, clusters)?;
            Ok(SplitEstimate {
                split_idx,
                coef: vec![theta],
                se: vec![se],
                nuisances: vec![diag_g0, diag_g1, diag_m],
            })
        }
        DdmlModel::Pliv => {
            let zs = z_cols
                .ok_or_else(|| PdslassoError::InvalidInput("PLIV requires z_cols".to_string()))?;
            let k_d = d_cols.len();
            let p_z = zs.len();

            let (y_hat, diag_y) = cross_fit_stacked_nuisance(
                "y_on_x",
                y,
                x_cols,
                None,
                &fold_of,
                config.n_folds,
                &config.learners,
                config.stacking,
                config.seed.wrapping_add(split_idx as u64 * 23),
                threads,
            )?;
            let y_res: Vec<f64> = y
                .iter()
                .zip(y_hat.iter())
                .map(|(&yi, &yh)| yi - yh)
                .collect();
            let mut nuisances = vec![diag_y];

            let mut d_res = Vec::with_capacity(k_d);
            for (k, dk) in d_cols.iter().enumerate() {
                let (dh, diag_d) = cross_fit_stacked_nuisance(
                    &format!("d{k}_on_x"),
                    dk,
                    x_cols,
                    None,
                    &fold_of,
                    config.n_folds,
                    &config.learners,
                    config.stacking,
                    config
                        .seed
                        .wrapping_add(split_idx as u64 * 23 + k as u64 + 1),
                    threads,
                )?;
                d_res.push(dk.iter().zip(dh.iter()).map(|(&di, &h)| di - h).collect());
                nuisances.push(diag_d);
            }

            let mut z_res = Vec::with_capacity(p_z);
            for (m, zm) in zs.iter().enumerate() {
                let (zh, diag_z) = cross_fit_stacked_nuisance(
                    &format!("z{m}_on_x"),
                    zm,
                    x_cols,
                    None,
                    &fold_of,
                    config.n_folds,
                    &config.learners,
                    config.stacking,
                    config
                        .seed
                        .wrapping_add(split_idx as u64 * 23 + 100 + m as u64),
                    threads,
                )?;
                z_res.push(zm.iter().zip(zh.iter()).map(|(&zi, &h)| zi - h).collect());
                nuisances.push(diag_z);
            }

            // 2SLS of y_res on d_res with instruments z_res (projects d_res onto z_res when p_z > k_d)
            let (coef, vcov) = pliv_2sls(&y_res, &d_res, &z_res, config.vce, clusters)?;
            let ses: Vec<f64> = (0..k_d)
                .map(|k| vcov[k * k_d + k].max(0.0).sqrt())
                .collect();
            Ok(SplitEstimate {
                split_idx,
                coef,
                se: ses,
                nuisances,
            })
        }
        DdmlModel::InteractiveIv => {
            let d = &d_cols[0];
            let z = &z_cols.ok_or_else(|| {
                PdslassoError::InvalidInput("InteractiveIv requires z".to_string())
            })?[0];
            let mask_z0: Vec<bool> = z.iter().map(|&zi| zi < 0.5).collect();
            let mask_z1: Vec<bool> = z.iter().map(|&zi| zi >= 0.5).collect();

            let (g0, diag_g0) = cross_fit_stacked_nuisance(
                "g0(X)=E[Y|Z=0,X]",
                y,
                x_cols,
                Some(&mask_z0),
                &fold_of,
                config.n_folds,
                &config.learners,
                config.stacking,
                config.seed.wrapping_add(split_idx as u64 * 29 + 1),
                threads,
            )?;
            let (g1, diag_g1) = cross_fit_stacked_nuisance(
                "g1(X)=E[Y|Z=1,X]",
                y,
                x_cols,
                Some(&mask_z1),
                &fold_of,
                config.n_folds,
                &config.learners,
                config.stacking,
                config.seed.wrapping_add(split_idx as u64 * 29 + 2),
                threads,
            )?;
            let (m0, diag_m0) = cross_fit_stacked_nuisance(
                "m0(X)=P(D=1|Z=0,X)",
                d,
                x_cols,
                Some(&mask_z0),
                &fold_of,
                config.n_folds,
                &config.learners,
                config.stacking,
                config.seed.wrapping_add(split_idx as u64 * 29 + 3),
                threads,
            )?;
            let (m1, diag_m1) = cross_fit_stacked_nuisance(
                "m1(X)=P(D=1|Z=1,X)",
                d,
                x_cols,
                Some(&mask_z1),
                &fold_of,
                config.n_folds,
                &config.learners,
                config.stacking,
                config.seed.wrapping_add(split_idx as u64 * 29 + 4),
                threads,
            )?;
            let (r_raw, diag_r) = cross_fit_stacked_nuisance(
                "r(X)=P(Z=1|X)",
                z,
                x_cols,
                None,
                &fold_of,
                config.n_folds,
                &config.learners,
                config.stacking,
                config.seed.wrapping_add(split_idx as u64 * 29 + 5),
                threads,
            )?;
            let trim = config.propensity_trim.clamp(1e-4, 0.25);
            let r: Vec<f64> = r_raw
                .into_iter()
                .map(|v| v.clamp(trim, 1.0 - trim))
                .collect();

            let mut psi_y = Vec::with_capacity(n);
            let mut psi_d = Vec::with_capacity(n);
            for i in 0..n {
                let py = (g1[i] - g0[i]) + z[i] * (y[i] - g1[i]) / r[i]
                    - (1.0 - z[i]) * (y[i] - g0[i]) / (1.0 - r[i]);
                let pd = (m1[i] - m0[i]) + z[i] * (d[i] - m1[i]) / r[i]
                    - (1.0 - z[i]) * (d[i] - m0[i]) / (1.0 - r[i]);
                psi_y.push(py);
                psi_d.push(pd);
            }
            let mean_y = psi_y.iter().sum::<f64>() / (n as f64);
            let mean_d = psi_d.iter().sum::<f64>() / (n as f64);
            if mean_d.abs() <= 1e-10 {
                return Err(PdslassoError::SingularMatrix(
                    "InteractiveIv first-stage compliance mean_d is near zero".to_string(),
                ));
            }
            let theta = mean_y / mean_d;
            let if_scores: Vec<f64> = (0..n)
                .map(|i| (psi_y[i] - theta * psi_d[i]) / mean_d)
                .collect();
            let se = mean_score_se(&if_scores, 0.0, config.vce, clusters)?;
            Ok(SplitEstimate {
                split_idx,
                coef: vec![theta],
                se: vec![se],
                nuisances: vec![diag_g0, diag_g1, diag_m0, diag_m1, diag_r],
            })
        }
    }
}

fn mean_score_se(
    scores: &[f64],
    center: f64,
    vce: VceType,
    clusters: Option<&[usize]>,
) -> Result<f64> {
    let n = scores.len();
    if vce.requires_clusters() {
        let cl = clusters.ok_or_else(|| {
            PdslassoError::InvalidInput("Cluster VCE requires cluster IDs".to_string())
        })?;
        let (mapped, g_cnt) = remap_ids(cl);
        let mut g_sums = vec![0.0; g_cnt];
        for i in 0..n {
            g_sums[mapped[i]] += scores[i] - center;
        }
        let scale = (g_cnt as f64) / ((g_cnt - 1).max(1) as f64);
        let var: f64 = g_sums.iter().map(|&s| s * s).sum::<f64>() * scale / ((n * n) as f64);
        Ok(var.max(0.0).sqrt())
    } else {
        let denom = if vce == VceType::Hc1 {
            (n.saturating_sub(1).max(1)) as f64
        } else {
            n as f64
        };
        let s2: f64 = scores
            .iter()
            .map(|&s| (s - center) * (s - center))
            .sum::<f64>()
            / denom;
        Ok((s2 / (n as f64)).max(0.0).sqrt())
    }
}

fn pliv_2sls(
    y: &[f64],
    d_cols: &[Vec<f64>],
    z_cols: &[Vec<f64>],
    vce: VceType,
    clusters: Option<&[usize]>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let n = y.len();
    let k_d = d_cols.len();
    let p_z = z_cols.len();
    // Project each d_k onto z_cols: d_hat_k = P_Z d_k
    let mut d_hat = Vec::with_capacity(k_d);
    for dk in d_cols {
        let ols_fs = ols_fit(z_cols, dk, None, false, false)?;
        d_hat.push(ols_fs.fitted);
    }
    let _ = p_z;

    // Solve (D_hat^T D) coef = D_hat^T y
    let mut dhtd = vec![0.0; k_d * k_d];
    let mut dhty = vec![0.0; k_d];
    for a in 0..k_d {
        dhty[a] = dot(&d_hat[a], y);
        for b in 0..k_d {
            dhtd[a * k_d + b] = dot(&d_hat[a], &d_cols[b]);
        }
    }
    let bread = invert_matrix(&dhtd, k_d)?;
    let mut coef = vec![0.0; k_d];
    for a in 0..k_d {
        let mut s = 0.0;
        for b in 0..k_d {
            s += bread[a * k_d + b] * dhty[b];
        }
        coef[a] = s;
    }

    let mut resid = y.to_vec();
    for k in 0..k_d {
        for i in 0..n {
            resid[i] -= coef[k] * d_cols[k][i];
        }
    }
    let df_resid = n.saturating_sub(k_d).max(1);
    let mut meat = vec![0.0; k_d * k_d];
    if vce.requires_clusters() {
        let cl = clusters.ok_or_else(|| {
            PdslassoError::InvalidInput("Cluster VCE requires cluster IDs".to_string())
        })?;
        let (mapped, g_cnt) = remap_ids(cl);
        let mut scores = vec![0.0; g_cnt * k_d];
        for i in 0..n {
            let g = mapped[i];
            for a in 0..k_d {
                scores[g * k_d + a] += d_hat[a][i] * resid[i];
            }
        }
        let scale =
            ((g_cnt as f64) / ((g_cnt - 1).max(1) as f64)) * (((n - 1) as f64) / (df_resid as f64));
        for g in 0..g_cnt {
            for a in 0..k_d {
                for b in 0..=a {
                    meat[a * k_d + b] += scale * scores[g * k_d + a] * scores[g * k_d + b];
                }
            }
        }
    } else if vce == VceType::Homoskedastic {
        let s2 = resid.iter().map(|&r| r * r).sum::<f64>() / (df_resid as f64);
        for a in 0..k_d {
            for b in 0..=a {
                meat[a * k_d + b] = s2 * dot(&d_hat[a], &d_hat[b]);
            }
        }
    } else {
        let scale = if vce == VceType::Hc1 {
            (n as f64) / (df_resid as f64)
        } else {
            1.0
        };
        for i in 0..n {
            let r2 = scale * resid[i] * resid[i];
            for a in 0..k_d {
                for b in 0..=a {
                    meat[a * k_d + b] += r2 * d_hat[a][i] * d_hat[b][i];
                }
            }
        }
    }
    for a in 0..k_d {
        for b in 0..a {
            meat[b * k_d + a] = meat[a * k_d + b];
        }
    }
    let mut tmp = vec![0.0; k_d * k_d];
    for a in 0..k_d {
        for c in 0..k_d {
            let mut s = 0.0;
            for b in 0..k_d {
                s += bread[a * k_d + b] * meat[b * k_d + c];
            }
            tmp[a * k_d + c] = s;
        }
    }
    let mut vcov = vec![0.0; k_d * k_d];
    for a in 0..k_d {
        for d in 0..=a {
            let mut s = 0.0;
            for c in 0..k_d {
                s += tmp[a * k_d + c] * bread[d * k_d + c];
            }
            vcov[a * k_d + d] = s;
            vcov[d * k_d + a] = s;
        }
    }
    Ok((coef, vcov))
}

/// Cross-fits all candidate learners across folds (parallelized via `std::thread::scope`)
/// and combines out-of-fold predictions using the requested stacking rule.
#[allow(clippy::too_many_arguments)]
fn cross_fit_stacked_nuisance(
    name: &str,
    target: &[f64],
    x_cols: &[Vec<f64>],
    train_mask: Option<&[bool]>,
    fold_of: &[usize],
    n_folds: usize,
    learners: &[LearnerKind],
    stacking: StackingMethod,
    seed: u64,
    threads: usize,
) -> Result<(Vec<f64>, NuisanceDiagnostics)> {
    let n = target.len();
    let p = x_cols.len();
    let l_cnt = learners.len();

    let run_fold = |f: usize| -> Result<(Vec<usize>, Vec<Vec<f64>>)> {
        let mut tr_idx = Vec::with_capacity(n);
        let mut va_idx = Vec::with_capacity(n / n_folds + 1);
        for i in 0..n {
            if fold_of[i] == f {
                va_idx.push(i);
            } else if train_mask.is_none_or(|m| m[i]) {
                tr_idx.push(i);
            }
        }
        if tr_idx.is_empty() {
            return Err(PdslassoError::InvalidInput(format!(
                "fold {f} has zero training observations matching subset mask in {name}"
            )));
        }
        let y_tr: Vec<f64> = tr_idx.iter().map(|&i| target[i]).collect();
        let x_tr: Vec<Vec<f64>> = (0..p)
            .map(|j| tr_idx.iter().map(|&i| x_cols[j][i]).collect())
            .collect();
        let x_va: Vec<Vec<f64>> = (0..p)
            .map(|j| va_idx.iter().map(|&i| x_cols[j][i]).collect())
            .collect();

        let mut preds_per_learner = Vec::with_capacity(l_cnt);
        for (l_idx, learner) in learners.iter().enumerate() {
            let l_seed = seed
                .wrapping_add((f as u64) * 131)
                .wrapping_add((l_idx as u64) * 997);
            let pred = fit_and_predict_learner(learner, &x_tr, &y_tr, &x_va, l_seed)?;
            preds_per_learner.push(pred);
        }
        Ok((va_idx, preds_per_learner))
    };

    let n_threads = threads.min(n_folds).max(1);
    type FoldPredSlot = Option<Result<(Vec<usize>, Vec<Vec<f64>>)>>;
    let mut fold_results = Vec::with_capacity(n_folds);
    if n_threads == 1 {
        for f in 0..n_folds {
            fold_results.push(run_fold(f)?);
        }
    } else {
        let mut slots: Vec<FoldPredSlot> = (0..n_folds).map(|_| None).collect();
        std::thread::scope(|scope| {
            let chunk = n_folds.div_ceil(n_threads);
            let mut handles = Vec::new();
            let mut offset = 0usize;
            for slice in slots.chunks_mut(chunk) {
                let start = offset;
                offset += slice.len();
                handles.push(scope.spawn(move || {
                    for (local, s) in slice.iter_mut().enumerate() {
                        *s = Some(run_fold(start + local));
                    }
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });
        for slot in slots {
            let res = slot.ok_or_else(|| {
                PdslassoError::InvalidInput("ddml fold worker failed".to_string())
            })??;
            fold_results.push(res);
        }
    }

    let mut oof_preds = vec![vec![0.0; n]; l_cnt];
    for (va_idx, preds) in fold_results {
        for l in 0..l_cnt {
            for (pos, &i) in va_idx.iter().enumerate() {
                oof_preds[l][i] = preds[l][pos];
            }
        }
    }

    // Evaluate stacking weights on the relevant subset (train_mask observations if conditional g0/g1/m0/m1)
    let eval_idx: Vec<usize> = match train_mask {
        Some(m) => (0..n).filter(|&i| m[i]).collect(),
        None => (0..n).collect(),
    };
    let y_eval: Vec<f64> = eval_idx.iter().map(|&i| target[i]).collect();
    let p_eval: Vec<Vec<f64>> = oof_preds
        .iter()
        .map(|col| eval_idx.iter().map(|&i| col[i]).collect())
        .collect();

    let n_eval = y_eval.len().max(1) as f64;
    let learner_mses: Vec<f64> = p_eval
        .iter()
        .map(|pred| {
            pred.iter()
                .zip(y_eval.iter())
                .map(|(&yh, &y)| (y - yh) * (y - yh))
                .sum::<f64>()
                / n_eval
        })
        .collect();

    let weights = if l_cnt == 1 {
        vec![1.0]
    } else {
        match stacking {
            StackingMethod::Nnls => solve_nnls(&p_eval, &y_eval, false)?,
            StackingMethod::NnlsSimplex => solve_nnls(&p_eval, &y_eval, true)?,
            StackingMethod::Ols => ols_fit(&p_eval, &y_eval, None, false, false)?.coef,
            StackingMethod::SingleBest => {
                let mut best = 0usize;
                for l in 1..l_cnt {
                    if learner_mses[l] < learner_mses[best] {
                        best = l;
                    }
                }
                let mut w = vec![0.0; l_cnt];
                w[best] = 1.0;
                w
            }
            StackingMethod::Average => vec![1.0 / (l_cnt as f64); l_cnt],
        }
    };

    let mut combined = vec![0.0; n];
    for l in 0..l_cnt {
        let wl = weights[l];
        if wl != 0.0 {
            for i in 0..n {
                combined[i] += wl * oof_preds[l][i];
            }
        }
    }
    let stacked_mse = eval_idx
        .iter()
        .map(|&i| {
            let e = target[i] - combined[i];
            e * e
        })
        .sum::<f64>()
        / n_eval;

    Ok((
        combined,
        NuisanceDiagnostics {
            name: name.to_string(),
            learner_mses,
            weights,
            stacked_mse,
        },
    ))
}

fn fit_and_predict_learner(
    learner: &LearnerKind,
    x_tr: &[Vec<f64>],
    y_tr: &[f64],
    x_va: &[Vec<f64>],
    seed: u64,
) -> Result<Vec<f64>> {
    let n_tr = y_tr.len();
    let p = x_tr.len();
    let n_va = x_va.first().map_or(0, Vec::len);

    match learner {
        LearnerKind::Ols => {
            if p < n_tr {
                let ols = ols_fit(x_tr, y_tr, None, true, false)?;
                Ok(linear_predict(ols.intercept, &ols.coef, x_va, n_va))
            } else {
                let (b0, coef) = ridge_closed_form(x_tr, y_tr, 1e-4, true)?;
                Ok(linear_predict(b0, &coef, x_va, n_va))
            }
        }
        LearnerKind::Ridge { lambda } => {
            let lam = match lambda {
                Some(l) => *l,
                None => tune_ridge_cv(x_tr, y_tr, 5, seed)?,
            };
            let (b0, coef) = ridge_closed_form(x_tr, y_tr, lam, true)?;
            Ok(linear_predict(b0, &coef, x_va, n_va))
        }
        LearnerKind::Lasso { n_folds } => {
            let k_folds = (*n_folds).max(2).min(n_tr);
            let cfg = LassoConfig::default();
            let cv = cv_lasso(x_tr, y_tr, k_folds, None, 25, None, &cfg, seed, Some(1))?;
            Ok(linear_predict(
                cv.fit_min.intercept,
                &cv.fit_min.coef,
                x_va,
                n_va,
            ))
        }
        LearnerKind::ElasticNet { alpha, n_folds } => {
            let k_folds = (*n_folds).max(2).min(n_tr);
            let cfg = LassoConfig {
                method: LassoMethod::ElasticNet { alpha: *alpha },
                ..LassoConfig::default()
            };
            let cv = cv_lasso(x_tr, y_tr, k_folds, None, 25, None, &cfg, seed, Some(1))?;
            Ok(linear_predict(
                cv.fit_min.intercept,
                &cv.fit_min.coef,
                x_va,
                n_va,
            ))
        }
        LearnerKind::Rlasso => {
            let rcfg = RlassoConfig::default();
            let res = fit_rlasso(x_tr, y_tr, None, None, None, None, &rcfg)?;
            Ok(linear_predict(
                res.post_intercept,
                &res.post_coef,
                x_va,
                n_va,
            ))
        }
        LearnerKind::RandomForest {
            n_trees,
            max_depth,
            min_samples_leaf,
        } => {
            let forest = fit_random_forest(
                x_tr,
                y_tr,
                (*n_trees).max(1),
                (*max_depth).max(1),
                (*min_samples_leaf).max(1),
                seed,
            );
            Ok(predict_random_forest(&forest, x_va, n_va))
        }
        LearnerKind::GradientBoostedTrees {
            n_trees,
            learning_rate,
            max_depth,
        } => {
            let gbt = fit_gbt(
                x_tr,
                y_tr,
                (*n_trees).max(1),
                learning_rate.clamp(0.01, 1.0),
                (*max_depth).max(1),
            );
            Ok(predict_gbt(&gbt, x_va, n_va))
        }
    }
}

fn linear_predict(b0: f64, coef: &[f64], x_va: &[Vec<f64>], n_va: usize) -> Vec<f64> {
    let mut preds = vec![b0; n_va];
    for (j, &b) in coef.iter().enumerate() {
        if b != 0.0 {
            let col = &x_va[j];
            for i in 0..n_va {
                preds[i] += b * col[i];
            }
        }
    }
    preds
}

fn tune_ridge_cv(x_cols: &[Vec<f64>], y: &[f64], n_folds: usize, seed: u64) -> Result<f64> {
    let n = y.len();
    let p = x_cols.len();
    let k_folds = n_folds.min(n).max(2);
    let grid = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0];
    let mut rng = SplitMix64::new(seed);
    let perm = rng.shuffled_indices(n);
    let mut fold_of = vec![0usize; n];
    for (pos, &idx) in perm.iter().enumerate() {
        fold_of[idx] = pos % k_folds;
    }

    let mut se_by_lam = [0.0f64; 7];
    if p <= n / 2 && p > 0 {
        // Fast path: build X_tr^T X_tr ONCE per fold and reuse across all 7 lambdas!
        for f in 0..k_folds {
            let mut tr = Vec::with_capacity(n);
            let mut va = Vec::with_capacity(n / k_folds + 1);
            for (i, &f_i) in fold_of.iter().enumerate() {
                if f_i == f {
                    va.push(i);
                } else {
                    tr.push(i);
                }
            }
            let n_tr = tr.len();
            let inv_n = 1.0 / (n_tr as f64);
            let y_mean: f64 = tr.iter().map(|&i| y[i]).sum::<f64>() * inv_n;
            let yc: Vec<f64> = tr.iter().map(|&i| y[i] - y_mean).collect();
            let mut x_means = vec![0.0; p];
            let xc: Vec<Vec<f64>> = (0..p)
                .map(|j| {
                    let m = tr.iter().map(|&i| x_cols[j][i]).sum::<f64>() * inv_n;
                    x_means[j] = m;
                    tr.iter().map(|&i| x_cols[j][i] - m).collect()
                })
                .collect();

            let mut xtx = vec![0.0; p * p];
            let mut xty = vec![0.0; p];
            for j in 0..p {
                xty[j] = dot(&xc[j], &yc);
                xtx[j * p + j] = dot(&xc[j], &xc[j]);
                for k in 0..j {
                    let d = dot(&xc[j], &xc[k]);
                    xtx[j * p + k] = d;
                    xtx[k * p + j] = d;
                }
            }

            let mut xtx_reg = xtx.clone();
            for (l_idx, &lam) in grid.iter().enumerate() {
                xtx_reg.copy_from_slice(&xtx);
                let pen = (n_tr as f64) * lam;
                for j in 0..p {
                    xtx_reg[j * p + j] += pen;
                }
                let coef = crate::linalg::cholesky_solve(&xtx_reg, &xty, p)?;
                let mut b0 = y_mean;
                for j in 0..p {
                    b0 -= x_means[j] * coef[j];
                }
                for &i in &va {
                    let mut pred = b0;
                    for j in 0..p {
                        pred += coef[j] * x_cols[j][i];
                    }
                    let e = y[i] - pred;
                    se_by_lam[l_idx] += e * e;
                }
            }
        }
    } else {
        for (l_idx, &lam) in grid.iter().enumerate() {
            for f in 0..k_folds {
                let mut tr = Vec::with_capacity(n);
                let mut va = Vec::with_capacity(n / k_folds + 1);
                for (i, &f_i) in fold_of.iter().enumerate() {
                    if f_i == f {
                        va.push(i);
                    } else {
                        tr.push(i);
                    }
                }
                let y_tr: Vec<f64> = tr.iter().map(|&i| y[i]).collect();
                let x_tr: Vec<Vec<f64>> = (0..p)
                    .map(|j| tr.iter().map(|&i| x_cols[j][i]).collect())
                    .collect();
                let (b0, coef) = ridge_closed_form(&x_tr, &y_tr, lam, true)?;
                for &i in &va {
                    let mut pred = b0;
                    for j in 0..p {
                        pred += coef[j] * x_cols[j][i];
                    }
                    let e = y[i] - pred;
                    se_by_lam[l_idx] += e * e;
                }
            }
        }
    }

    let mut best_idx = 2usize;
    let mut best_se = f64::INFINITY;
    for (l_idx, &se) in se_by_lam.iter().enumerate() {
        if se < best_se {
            best_se = se;
            best_idx = l_idx;
        }
    }
    let _ = fit_lasso;
    Ok(grid[best_idx])
}

// ---------------------------------------------------------------------------
// Fast pure-Rust CART Regression Trees, Random Forest, and GBT
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum TreeNode {
    Leaf(f64),
    Split {
        feature: usize,
        threshold: f64,
        left: Box<TreeNode>,
        right: Box<TreeNode>,
    },
}

impl TreeNode {
    fn predict_row(&self, x_cols: &[Vec<f64>], row: usize) -> f64 {
        let mut cur = self;
        loop {
            match cur {
                Self::Leaf(v) => return *v,
                Self::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    if x_cols[*feature][row] <= *threshold {
                        cur = left;
                    } else {
                        cur = right;
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_cart_tree(
    x_cols: &[Vec<f64>],
    y: &[f64],
    sample_indices: &[usize],
    depth: usize,
    max_depth: usize,
    min_leaf: usize,
    mtry: usize,
    rng: &mut SplitMix64,
) -> TreeNode {
    let n_sub = sample_indices.len();
    let mean = sample_indices.iter().map(|&i| y[i]).sum::<f64>() / (n_sub.max(1) as f64);
    if depth >= max_depth || n_sub < 2 * min_leaf {
        return TreeNode::Leaf(mean);
    }

    let p = x_cols.len();
    if p == 0 {
        return TreeNode::Leaf(mean);
    }

    // Choose candidate features (all if mtry >= p, else random subset of size mtry)
    let feat_candidates: Vec<usize> = if mtry >= p {
        (0..p).collect()
    } else {
        let mut perm: Vec<usize> = (0..p).collect();
        for i in (1..p).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }
        perm.truncate(mtry);
        perm
    };

    let total_sum: f64 = sample_indices.iter().map(|&i| y[i]).sum();
    let total_sq: f64 = sample_indices.iter().map(|&i| y[i] * y[i]).sum();
    let base_sse = (total_sq - total_sum * total_sum / (n_sub as f64)).max(0.0);
    if base_sse <= 1e-12 {
        return TreeNode::Leaf(mean);
    }

    let mut best_gain = 1e-12;
    let mut best_feat = 0usize;
    let mut best_thresh = 0.0f64;

    // O(n) 32-bin histogram splitting for large nodes (n_sub > 96), exact sorted scan for small nodes.
    let mut vals_buf: Vec<(f64, f64)> = if n_sub <= 96 {
        Vec::with_capacity(n_sub)
    } else {
        Vec::new()
    };
    const NBINS: usize = 32;
    let mut bin_sum = [0.0f64; NBINS];
    let mut bin_cnt = [0usize; NBINS];
    let base_term = total_sum * total_sum / (n_sub as f64);

    for &feat in &feat_candidates {
        let col = &x_cols[feat];
        if n_sub > 96 {
            let mut xmin = f64::INFINITY;
            let mut xmax = f64::NEG_INFINITY;
            for &i in sample_indices {
                let v = col[i];
                if v < xmin {
                    xmin = v;
                }
                if v > xmax {
                    xmax = v;
                }
            }
            let span = xmax - xmin;
            if span <= 1e-12 {
                continue;
            }
            bin_sum.fill(0.0);
            bin_cnt.fill(0);
            let scale = ((NBINS - 1) as f64) / span;
            for &i in sample_indices {
                let b = (((col[i] - xmin) * scale) as usize).min(NBINS - 1);
                bin_sum[b] += y[i];
                bin_cnt[b] += 1;
            }
            let mut left_sum = 0.0;
            let mut left_cnt = 0usize;
            for b in 0..(NBINS - 1) {
                left_sum += bin_sum[b];
                left_cnt += bin_cnt[b];
                let right_cnt = n_sub - left_cnt;
                if left_cnt < min_leaf || right_cnt < min_leaf {
                    continue;
                }
                let right_sum = total_sum - left_sum;
                let gain = left_sum * left_sum / (left_cnt as f64)
                    + right_sum * right_sum / (right_cnt as f64)
                    - base_term;
                if gain > best_gain {
                    best_gain = gain;
                    best_feat = feat;
                    best_thresh = xmin + ((b as f64) + 0.5) / scale;
                }
            }
        } else {
            vals_buf.clear();
            for &i in sample_indices {
                vals_buf.push((col[i], y[i]));
            }
            vals_buf.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut left_sum = 0.0;
            let mut left_cnt = 0usize;
            for pos in 0..(n_sub - 1) {
                left_sum += vals_buf[pos].1;
                left_cnt += 1;
                let right_cnt = n_sub - left_cnt;
                if left_cnt < min_leaf || right_cnt < min_leaf {
                    continue;
                }
                let x_cur = vals_buf[pos].0;
                let x_nxt = vals_buf[pos + 1].0;
                if (x_nxt - x_cur).abs() <= 1e-12 {
                    continue;
                }
                let right_sum = total_sum - left_sum;
                let gain = left_sum * left_sum / (left_cnt as f64)
                    + right_sum * right_sum / (right_cnt as f64)
                    - base_term;
                if gain > best_gain {
                    best_gain = gain;
                    best_feat = feat;
                    best_thresh = 0.5 * (x_cur + x_nxt);
                }
            }
        }
    }

    if best_gain <= 1e-12 {
        return TreeNode::Leaf(mean);
    }

    let mut left_idx = Vec::with_capacity(n_sub);
    let mut right_idx = Vec::with_capacity(n_sub);
    for &i in sample_indices {
        if x_cols[best_feat][i] <= best_thresh {
            left_idx.push(i);
        } else {
            right_idx.push(i);
        }
    }
    if left_idx.len() < min_leaf || right_idx.len() < min_leaf {
        return TreeNode::Leaf(mean);
    }

    let left = fit_cart_tree(
        x_cols,
        y,
        &left_idx,
        depth + 1,
        max_depth,
        min_leaf,
        mtry,
        rng,
    );
    let right = fit_cart_tree(
        x_cols,
        y,
        &right_idx,
        depth + 1,
        max_depth,
        min_leaf,
        mtry,
        rng,
    );

    TreeNode::Split {
        feature: best_feat,
        threshold: best_thresh,
        left: Box::new(left),
        right: Box::new(right),
    }
}

fn fit_random_forest(
    x_tr: &[Vec<f64>],
    y_tr: &[f64],
    n_trees: usize,
    max_depth: usize,
    min_leaf: usize,
    seed: u64,
) -> Vec<TreeNode> {
    let n = y_tr.len();
    let p = x_tr.len();
    let mtry = ((p as f64).sqrt().ceil() as usize).max(1).min(p);
    let mut rng = SplitMix64::new(seed);
    let mut trees = Vec::with_capacity(n_trees);
    for _ in 0..n_trees {
        let mut boot = Vec::with_capacity(n);
        for _ in 0..n {
            boot.push((rng.next_u64() as usize) % n);
        }
        trees.push(fit_cart_tree(
            x_tr, y_tr, &boot, 0, max_depth, min_leaf, mtry, &mut rng,
        ));
    }
    trees
}

fn predict_random_forest(trees: &[TreeNode], x_va: &[Vec<f64>], n_va: usize) -> Vec<f64> {
    let inv_t = 1.0 / (trees.len().max(1) as f64);
    let mut preds = vec![0.0; n_va];
    for (i, slot) in preds.iter_mut().enumerate() {
        let mut s = 0.0;
        for t in trees {
            s += t.predict_row(x_va, i);
        }
        *slot = s * inv_t;
    }
    preds
}

struct GbtModel {
    init: f64,
    learning_rate: f64,
    trees: Vec<TreeNode>,
}

fn fit_gbt(
    x_tr: &[Vec<f64>],
    y_tr: &[f64],
    n_trees: usize,
    learning_rate: f64,
    max_depth: usize,
) -> GbtModel {
    let n = y_tr.len();
    let p = x_tr.len();
    let init = y_tr.iter().sum::<f64>() / (n.max(1) as f64);
    let mut resid: Vec<f64> = y_tr.iter().map(|&yi| yi - init).collect();
    let all_idx: Vec<usize> = (0..n).collect();
    let mut rng = SplitMix64::new(17);
    let mut trees = Vec::with_capacity(n_trees);
    for _ in 0..n_trees {
        let tree = fit_cart_tree(x_tr, &resid, &all_idx, 0, max_depth, 3, p, &mut rng);
        for (i, slot) in resid.iter_mut().enumerate() {
            *slot -= learning_rate * tree.predict_row(x_tr, i);
        }
        trees.push(tree);
    }
    GbtModel {
        init,
        learning_rate,
        trees,
    }
}

fn predict_gbt(model: &GbtModel, x_va: &[Vec<f64>], n_va: usize) -> Vec<f64> {
    let mut preds = vec![model.init; n_va];
    for (i, slot) in preds.iter_mut().enumerate() {
        let mut s = model.init;
        for tree in &model.trees {
            s += model.learning_rate * tree.predict_row(x_va, i);
        }
        *slot = s;
    }
    preds
}
