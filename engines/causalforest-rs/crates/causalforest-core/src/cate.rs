//! Stata 19 `cate` cross-fitted estimators (`PO`, `AIPW`, `DR-learner`, `R-learner`),
//! Chernozhukov et al. (2018) `BLP`, `test_calibration`, `GATES`, `CLAN`,
//! and Yadlowsky et al. (2025) `RATE` (`AUTOC` / `QINI` / `TOC`).

use crate::error::{CausalForestError, Result};
use crate::grf::{
    influence_std_error, AteEstimate, CausalForest, CausalForestOptions, TargetSample,
};
use crate::linalg::{spd_inv, weighted_ols_sandwich, Mat};
use crate::math::{chi2_sf, mean, std_dev, two_sided_normal_p, Rng};
use crate::ranger::RegressionForest;
use crate::tree::{ClusterIndex, ForestConfig};

/// Cross-fitted heterogeneous treatment-effect estimator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CateMethod {
    /// Partialling out using a local residual-on-residual moment.
    Po,
    /// Separate outcome forests with a plug-in treatment contrast.
    TLearner,
    /// Cross-fitted Augmented Inverse Probability Weighting (`AIPW` scores + CATE prediction).
    Aipw,
    /// Kennedy (2023) Doubly-Robust Learner (`DR-learner`: second-stage regression on AIPW scores).
    DrLearner,
    /// Robinson (1988) / Nie & Wager (2021) Residual-on-Residual `R-learner`.
    RLearner,
}

/// Configuration for [`fit_cate`].
#[derive(Debug, Clone)]
pub struct CateConfig {
    /// Estimation method (`Po`, `Aipw`, `DrLearner`, or `RLearner`).
    pub method: CateMethod,
    /// Number of cross-fitting folds (`K >= 2`, default `5`).
    pub n_folds: usize,
    /// Propensity score clipping floor/ceiling (`eps`, clips to `[eps, 1 - eps]`, default `0.02`).
    pub propensity_clip: f64,
    /// Base forest configuration used for nuisance and CATE forests.
    pub forest: ForestConfig,
}

impl Default for CateConfig {
    fn default() -> Self {
        Self {
            method: CateMethod::DrLearner,
            n_folds: 5,
            propensity_clip: 0.02,
            forest: ForestConfig::default(),
        }
    }
}

/// Result of a Stata 19 `cate` estimation.
#[derive(Debug, Clone)]
pub struct CateResult {
    /// Estimator used.
    pub method: CateMethod,
    /// Doubly-robust Average Treatment Effect summary + per-unit `dr_scores`.
    pub ate: AteEstimate,
    /// Predicted individual CATEs `tau_hat(X_i)` (`n_obs`).
    pub cate_hat: Vec<f64>,
    /// Per-unit CATE standard errors (`n_obs`; `NaN` when not applicable).
    pub cate_se: Vec<f64>,
    /// Cross-fitted conditional mean under control `mu_0(X_i)`.
    pub mu0_hat: Vec<f64>,
    /// Cross-fitted conditional mean under treatment `mu_1(X_i)`.
    pub mu1_hat: Vec<f64>,
    /// Cross-fitted propensity score `e_hat(X_i)`.
    pub e_hat: Vec<f64>,
    /// Cross-fitted marginal outcome `m_hat(X_i)`.
    pub m_hat: Vec<f64>,
}

/// Fits a cross-fitted Stata 19 `cate` estimator (`PO`, `AIPW`, `DR-learner`, or `R-learner`).
pub fn fit_cate(
    x: &[Vec<f64>],
    y: &[f64],
    w: &[f64],
    cfg: CateConfig,
    clusters: Option<&[i64]>,
) -> Result<CateResult> {
    let n = x.len();
    if n < 10 || y.len() != n || w.len() != n {
        return Err(CausalForestError::InvalidInput(
            "invalid dimensions or insufficient sample size (n >= 10) for CATE".to_string(),
        ));
    }
    if x[0].is_empty() {
        return Err(CausalForestError::InvalidInput(
            "feature matrix x must have at least 1 column".to_string(),
        ));
    }
    let p_cols = x[0].len();
    for (i, row) in x.iter().enumerate() {
        if row.len() != p_cols {
            return Err(CausalForestError::DimensionMismatch(format!(
                "x row {i} len {} != {p_cols}",
                row.len()
            )));
        }
        if row.iter().any(|v| !v.is_finite()) || !y[i].is_finite() || !w[i].is_finite() {
            return Err(CausalForestError::InvalidInput(format!(
                "non-finite input in x/y/w at row {i}"
            )));
        }
    }
    if !cfg.propensity_clip.is_finite() || cfg.propensity_clip <= 0.0 || cfg.propensity_clip >= 0.5
    {
        return Err(CausalForestError::InvalidInput(format!(
            "propensity_clip {} must be in (0, 0.5)",
            cfg.propensity_clip
        )));
    }
    if cfg.n_folds < 2 || cfg.n_folds > n {
        return Err(CausalForestError::InvalidInput(format!(
            "n_folds {} must be in [2, n]",
            cfg.n_folds
        )));
    }
    for (i, &wi) in w.iter().enumerate() {
        if (!wi.is_finite() || (wi != 0.0 && wi != 1.0)) && cfg.method != CateMethod::RLearner {
            return Err(CausalForestError::InvalidInput(format!(
                "binary treatment (0/1) required for {:?}; got w[{i}] = {wi}",
                cfg.method
            )));
        }
    }

    let cluster_idx = match clusters {
        Some(c) => Some(ClusterIndex::from_ids(c, n)?),
        None => None,
    };

    if cluster_idx
        .as_ref()
        .is_some_and(|c| c.members.len() < cfg.n_folds)
    {
        return Err(CausalForestError::InvalidInput(
            "fewer clusters than folds".into(),
        ));
    }
    // Deterministic K-fold assignment (cluster-stratified when clusters provided)
    let fold_of = assign_folds(n, cfg.n_folds, cfg.forest.seed, cluster_idx.as_ref());

    let mut nuis_cfg = cfg.forest.clone();
    nuis_cfg.ci_group_size = 1;
    nuis_cfg.n_trees = cfg.forest.n_trees.clamp(50, 200);

    let mut mu0_hat = vec![0.0; n];
    let mut mu1_hat = vec![0.0; n];
    let mut e_hat = vec![0.0; n];
    let mut m_hat = vec![0.0; n];

    cfg.forest.validate(n, p_cols)?;
    let eps = cfg.propensity_clip;
    let is_binary_w = w.iter().all(|&wi| wi == 0.0 || wi == 1.0);

    let residual = matches!(cfg.method, CateMethod::Po | CateMethod::RLearner);
    for k in 0..cfg.n_folds {
        let mut train_x = Vec::with_capacity(n);
        let mut train_y = Vec::new();
        let mut train_w = Vec::new();
        let mut train_x0 = Vec::new();
        let mut train_y0 = Vec::new();
        let mut train_x1 = Vec::new();
        let mut train_y1 = Vec::new();
        let mut test_idx = Vec::new();
        let mut test_x = Vec::new();

        for i in 0..n {
            if fold_of[i] == k {
                test_idx.push(i);
                test_x.push(x[i].clone());
            } else {
                train_x.push(x[i].clone());
                if residual {
                    train_y.push(y[i]);
                }
                train_w.push(w[i]);
                if residual {
                    continue;
                }
                if w[i] < 0.5 {
                    train_x0.push(x[i].clone());
                    train_y0.push(y[i]);
                } else {
                    train_x1.push(x[i].clone());
                    train_y1.push(y[i]);
                }
            }
        }
        if test_idx.is_empty() {
            continue;
        }

        if train_x.len() < 2 || train_w.iter().all(|v| *v == train_w[0]) {
            return Err(CausalForestError::InvalidInput(format!(
                "training fold {k} lacks observations or treatment support"
            )));
        }
        let mut fc = nuis_cfg.clone();
        fc.seed = cfg.forest.seed.wrapping_add(1000 + k as u64);
        let features = crate::FeatureStore::from_rows(&train_x, fc.max_bins)?;
        let pw = RegressionForest::predict_fold(&features, &train_w, &fc, &test_x)?;
        if residual {
            fc.seed = cfg.forest.seed.wrapping_add(2000 + k as u64);
            let pm = RegressionForest::predict_fold(&features, &train_y, &fc, &test_x)?;
            for (pos, &i) in test_idx.iter().enumerate() {
                e_hat[i] = if is_binary_w {
                    pw[pos].clamp(eps, 1. - eps)
                } else {
                    pw[pos]
                };
                m_hat[i] = pm[pos];
            }
            continue;
        }
        let arm = |xx: &[Vec<f64>], yy: &[f64], offset: u64| -> Result<Vec<f64>> {
            if xx.len() < 4 {
                return Ok(vec![mean(yy); test_x.len()]);
            }
            let mut cfg_arm = nuis_cfg.clone();
            cfg_arm.seed = cfg.forest.seed.wrapping_add(offset + k as u64);
            let train = crate::FeatureStore::from_rows(xx, cfg_arm.max_bins)?;
            RegressionForest::predict_fold(&train, yy, &cfg_arm, &test_x)
        };
        let p0 = arm(&train_x0, &train_y0, 3000)?;
        let p1 = arm(&train_x1, &train_y1, 4000)?;
        for (pos, &i) in test_idx.iter().enumerate() {
            e_hat[i] = if is_binary_w {
                pw[pos].clamp(eps, 1.0 - eps)
            } else {
                pw[pos]
            };
            m_hat[i] = p0[pos] + e_hat[i] * (p1[pos] - p0[pos]);
            mu0_hat[i] = p0[pos];
            mu1_hat[i] = p1[pos];
        }
    }

    // Construct cross-fitted AIPW doubly-robust scores
    let mut dr_scores = vec![0.0; n];
    if is_binary_w && !residual {
        for i in 0..n {
            let ei = e_hat[i];
            let wi = w[i];
            dr_scores[i] = (mu1_hat[i] - mu0_hat[i]) + (wi / ei) * (y[i] - mu1_hat[i])
                - ((1.0 - wi) / (1.0 - ei)) * (y[i] - mu0_hat[i]);
        }
    }

    let (cate_hat, cate_se, ate_scores) = match cfg.method {
        CateMethod::TLearner => {
            // T-learner plug-in g-computation.
            // CATE = mu1_hat - mu0_hat; ATE & SE derived from cross-fitted PO contrast scores.
            let est: Vec<f64> = (0..n).map(|i| mu1_hat[i] - mu0_hat[i]).collect();
            let po_scores = est.clone();
            (est, vec![f64::NAN; n], po_scores)
        }
        CateMethod::Aipw => {
            // AIPW: doubly-robust AIPW scores for ATE/SE & heterogeneity inference;
            // CATE evaluated as mu1_hat - mu0_hat.
            let est: Vec<f64> = (0..n).map(|i| mu1_hat[i] - mu0_hat[i]).collect();
            (est, vec![f64::NAN; n], dr_scores)
        }
        CateMethod::DrLearner => {
            // Stage 2: Fit honest RegressionForest on (X, Gamma_AIPW) and report OOB predictions
            let mut s2_cfg = cfg.forest.clone();
            s2_cfg.seed = cfg.forest.seed.wrapping_add(5000);
            let rf_dr = RegressionForest::fit(x, &dr_scores, s2_cfg, clusters)?;
            // A full-sample prediction (and its SE) is not an OOB prediction.
            (rf_dr.oob_predictions, vec![f64::NAN; n], dr_scores)
        }
        CateMethod::Po | CateMethod::RLearner => {
            let opts = CausalForestOptions {
                forest: cfg.forest.clone(),
                stabilize_splits: true,
                y_hat: Some(m_hat.clone()),
                w_hat: Some(e_hat.clone()),
                nuisance_trees: 0,
            };
            let cf = CausalForest::fit(x, y, w, opts, clusters)?;
            for i in 0..n {
                mu0_hat[i] = m_hat[i] - e_hat[i] * cf.oob_predictions[i];
                mu1_hat[i] = mu0_hat[i] + cf.oob_predictions[i];
            }
            dr_scores = cf.average_treatment_effect(TargetSample::All)?.dr_scores;
            (cf.oob_predictions, cf.oob_std_errors, dr_scores)
        }
    };

    if cate_hat.iter().chain(&ate_scores).any(|v| !v.is_finite()) {
        return Err(CausalForestError::InvalidInput(
            "missing OOB support or nonfinite scores; check overlap and tree count".into(),
        ));
    }
    let ate_est = mean(&ate_scores);
    let psi: Vec<f64> = ate_scores.iter().map(|&g| g - ate_est).collect();
    let ate_se = influence_std_error(&psi, cluster_idx.as_ref());
    let z = if ate_se > 1e-15 {
        ate_est / ate_se
    } else {
        0.0
    };

    Ok(CateResult {
        method: cfg.method,
        ate: AteEstimate {
            estimate: ate_est,
            std_error: ate_se,
            z_stat: z,
            p_value: two_sided_normal_p(z),
            dr_scores: ate_scores,
        },
        cate_hat,
        cate_se,
        mu0_hat,
        mu1_hat,
        e_hat,
        m_hat,
    })
}

fn assign_folds(
    n: usize,
    n_folds: usize,
    seed: u64,
    clusters: Option<&ClusterIndex>,
) -> Vec<usize> {
    let mut rng = Rng::new(seed ^ 0x5555_AAAA_3333_CCCC);
    let mut fold_of = vec![0usize; n];
    if let Some(cl) = clusters {
        let mut c_perm: Vec<usize> = (0..cl.members.len()).collect();
        for i in (1..c_perm.len()).rev() {
            let j = rng.gen_range(i + 1);
            c_perm.swap(i, j);
        }
        for (pos, &c_idx) in c_perm.iter().enumerate() {
            let f = pos % n_folds;
            for &obs in &cl.members[c_idx] {
                fold_of[obs] = f;
            }
        }
    } else {
        let perm = rng.sample_without_replacement(n, n);
        for (pos, &obs) in perm.iter().enumerate() {
            fold_of[obs] = pos % n_folds;
        }
    }
    fold_of
}

// ============================================================================
// BLP (Best Linear Projection) & test_calibration (Chernozhukov et al. 2018)
// ============================================================================

/// Single coefficient row in a BLP or calibration regression.
#[derive(Debug, Clone)]
pub struct RegressionTerm {
    /// Term name (e.g., `"intercept"`, `"X0"`, `"mean.forest.prediction"`).
    pub name: String,
    /// OLS coefficient estimate.
    pub estimate: f64,
    /// HC1 or cluster-robust standard error.
    pub std_error: f64,
    /// z/t-statistic.
    pub statistic: f64,
    /// Two-sided normal p-value (or one-sided where labeled).
    pub p_value: f64,
}

/// Result of [`best_linear_projection`].
#[derive(Debug, Clone)]
pub struct BlpResult {
    /// Intercept + covariate projection terms.
    pub terms: Vec<RegressionTerm>,
    /// Joint Wald chi-square statistic testing all slope coefficients == 0.
    pub wald_stat: f64,
    /// Degrees of freedom for joint Wald test.
    pub wald_df: usize,
    /// Joint Wald p-value.
    pub wald_p_value: f64,
}

/// Computes Best Linear Projection (BLP) of CATE by regressing doubly-robust scores `dr_scores`
/// on `[1, covariates]` with HC1 or cluster-robust sandwich SEs.
pub fn best_linear_projection(
    dr_scores: &[f64],
    covariates: &[Vec<f64>],
    var_names: Option<&[String]>,
    clusters: Option<&[i64]>,
) -> Result<BlpResult> {
    let n = dr_scores.len();
    if n < 4 || covariates.len() != n {
        return Err(CausalForestError::InvalidInput(
            "BLP requires matching dr_scores and covariates with n >= 4".to_string(),
        ));
    }
    let k = covariates[0].len();
    let p = k + 1;
    let mut flat = Vec::with_capacity(n * p);
    for (i, row) in covariates.iter().enumerate() {
        if !dr_scores[i].is_finite() {
            return Err(CausalForestError::InvalidInput(format!(
                "non-finite dr_scores[{i}] in BLP"
            )));
        }
        if row.len() != k {
            return Err(CausalForestError::DimensionMismatch(format!(
                "covariate row {i} len != {k}"
            )));
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(CausalForestError::InvalidInput(format!(
                "non-finite covariate in BLP row {i}"
            )));
        }
        flat.push(1.0);
        flat.extend_from_slice(row);
    }
    let x_mat = Mat::from_vec(n, p, flat)?;
    let fit = weighted_ols_sandwich(&x_mat, dr_scores, None, clusters)?;

    let mut terms = Vec::with_capacity(p);
    #[allow(clippy::needless_range_loop)]
    for j in 0..p {
        let name = if j == 0 {
            "(Intercept)".to_string()
        } else if let Some(names) = var_names {
            names
                .get(j - 1)
                .cloned()
                .unwrap_or_else(|| format!("X{}", j - 1))
        } else {
            format!("X{}", j - 1)
        };
        let se = fit.std_errors[j];
        let stat = if se > 0.0 { fit.coef[j] / se } else { f64::NAN };
        terms.push(RegressionTerm {
            name,
            estimate: fit.coef[j],
            std_error: se,
            statistic: stat,
            p_value: two_sided_normal_p(stat),
        });
    }

    let active: Vec<_> = (1..p).filter(|j| !fit.aliased.contains(j)).collect();
    let k = active.len();
    // Joint Wald test on estimable slopes
    let (wald_stat, wald_p_value) = if k > 0 {
        let mut sub_v = Mat::zeros(k, k);
        for a in 0..k {
            for b in 0..k {
                sub_v.set(a, b, fit.vcov.get(active[a], active[b]));
            }
        }
        let inv_v = spd_inv(&sub_v)?;
        let slopes: Vec<_> = active.iter().map(|&i| fit.coef[i]).collect();
        let tmp = inv_v.mul_vec(&slopes)?;
        let stat: f64 = slopes.iter().zip(tmp.iter()).map(|(a, b)| a * b).sum();
        (stat.max(0.0), chi2_sf(stat.max(0.0), k))
    } else {
        (0.0, 1.0)
    };

    Ok(BlpResult {
        terms,
        wald_stat,
        wald_df: k,
        wald_p_value,
    })
}

/// Result of [`test_calibration`] (Chernozhukov et al. 2018 / Athey-Tibshirani-Wager 2019).
#[derive(Debug, Clone)]
pub struct CalibrationResult {
    /// Coefficient on `mean.forest.prediction` (ideal value = `1.0`).
    pub mean_prediction: RegressionTerm,
    /// Coefficient on `differential.forest.prediction` (`> 0` indicates true heterogeneity; one-sided p-value).
    pub differential_prediction: RegressionTerm,
}

/// Runs the `grf::test_calibration` heterogeneity & calibration test on centered outcomes/treatments.
pub fn test_calibration(
    y_cent: &[f64],
    w_cent: &[f64],
    tau_hat: &[f64],
    clusters: Option<&[i64]>,
) -> Result<CalibrationResult> {
    let n = y_cent.len();
    if clusters.is_some_and(|c| c.len() != n) || n < 5 || w_cent.len() != n || tau_hat.len() != n {
        return Err(CausalForestError::InvalidInput(
            "invalid lengths for test_calibration".to_string(),
        ));
    }
    let valid: Vec<usize> = (0..n)
        .filter(|&i| tau_hat[i].is_finite() && y_cent[i].is_finite() && w_cent[i].is_finite())
        .collect();
    if valid.len() < 5 {
        return Err(CausalForestError::InvalidInput(
            "insufficient finite tau_hat predictions".to_string(),
        ));
    }
    let tau_bar = valid.iter().map(|&i| tau_hat[i]).sum::<f64>() / valid.len() as f64;
    let mut flat = Vec::with_capacity(valid.len() * 2);
    let mut y_sub = Vec::with_capacity(valid.len());
    let mut cl_sub = clusters.map(|_| Vec::with_capacity(valid.len()));

    for &i in &valid {
        let wc = w_cent[i];
        flat.push(tau_bar * wc);
        flat.push((tau_hat[i] - tau_bar) * wc);
        y_sub.push(y_cent[i]);
        if let (Some(src), Some(dst)) = (clusters, cl_sub.as_mut()) {
            dst.push(src[i]);
        }
    }
    let x_mat = Mat::from_vec(valid.len(), 2, flat)?;
    let fit = weighted_ols_sandwich(&x_mat, &y_sub, None, cl_sub.as_deref())?;

    let se0 = fit.std_errors[0];
    let t0 = if se0 > 1e-15 { fit.coef[0] / se0 } else { 0.0 };
    let se1 = fit.std_errors[1];
    let t1 = if se1 > 1e-15 { fit.coef[1] / se1 } else { 0.0 };
    // One-sided p-value for H1: differential_coef > 0
    let p1_one_sided = crate::math::normal_cdf(-t1);

    Ok(CalibrationResult {
        mean_prediction: RegressionTerm {
            name: "mean.forest.prediction".to_string(),
            estimate: fit.coef[0],
            std_error: se0,
            statistic: t0,
            p_value: crate::math::normal_cdf(-t0),
        },
        differential_prediction: RegressionTerm {
            name: "differential.forest.prediction".to_string(),
            estimate: fit.coef[1],
            std_error: se1,
            statistic: t1,
            p_value: p1_one_sided,
        },
    })
}

// ============================================================================
// GATES (Sorted Group Average Treatment Effects) & CLAN (Chernozhukov et al. 2018)
// ============================================================================

/// Single quantile group estimate in [`GatesResult`].
#[derive(Debug, Clone)]
pub struct GatesGroup {
    /// Group index (`0` = lowest predicted CATE, `G - 1` = highest predicted CATE).
    pub group: usize,
    /// Number of observations in group.
    pub n_obs: usize,
    /// Mean predicted CATE within group.
    pub mean_pred_cate: f64,
    /// Group ATE point estimate (OLS on doubly-robust scores).
    pub estimate: f64,
    /// HC1 / cluster-robust standard error.
    pub std_error: f64,
    /// z-statistic.
    pub z_stat: f64,
    /// Two-sided p-value.
    pub p_value: f64,
}

/// Result of Chernozhukov et al. (2018) Sorted Group Average Treatment Effects (`GATES`).
#[derive(Debug, Clone)]
pub struct GatesResult {
    /// Per-group ATE estimates ordered from lowest to highest predicted CATE.
    pub groups: Vec<GatesGroup>,
    /// Difference `GATES[G-1] - GATES[0]` (Most-affected minus Least-affected).
    pub most_minus_least: f64,
    /// Standard error of `most_minus_least`.
    pub most_minus_least_se: f64,
    /// z-statistic of `most_minus_least`.
    pub most_minus_least_z: f64,
    /// Two-sided p-value of `most_minus_least`.
    pub most_minus_least_p: f64,
    /// Joint Wald chi-square statistic testing `H0: gamma_0 = gamma_1 = ... = gamma_{G-1}`.
    pub heterogeneity_wald_stat: f64,
    /// Joint Wald p-value (`df = G - 1`).
    pub heterogeneity_wald_p: f64,
}

/// Assigns each observation into `n_groups` equal-sized quantile groups sorted ascending by `scores`.
pub fn assign_quantile_groups(scores: &[f64], n_groups: usize) -> Result<Vec<usize>> {
    let n = scores.len();
    if n_groups < 2 || n < n_groups {
        return Err(CausalForestError::InvalidInput(format!(
            "n_groups ({n_groups}) must be >= 2 and <= n ({n})"
        )));
    }
    for (i, &s) in scores.iter().enumerate() {
        if !s.is_finite() {
            return Err(CausalForestError::InvalidInput(format!(
                "non-finite score at index {i}"
            )));
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]).then_with(|| a.cmp(&b)));
    let mut groups = vec![0usize; n];
    for (rank, &idx) in order.iter().enumerate() {
        groups[idx] = (rank * n_groups) / n;
    }
    Ok(groups)
}

/// Computes Chernozhukov et al. (2018) `GATES` over `n_groups` sorted CATE quantiles.
pub fn gates(
    dr_scores: &[f64],
    tau_hat: &[f64],
    n_groups: usize,
    clusters: Option<&[i64]>,
) -> Result<GatesResult> {
    let n = dr_scores.len();
    if tau_hat.len() != n {
        return Err(CausalForestError::DimensionMismatch(
            "tau_hat len != dr_scores len".to_string(),
        ));
    }
    for (i, &g) in dr_scores.iter().enumerate() {
        if !g.is_finite() {
            return Err(CausalForestError::InvalidInput(format!(
                "non-finite dr_scores[{i}] in GATES"
            )));
        }
    }
    let g_idx = assign_quantile_groups(tau_hat, n_groups)?;
    let mut flat = vec![0.0; n * n_groups];
    let mut counts = vec![0usize; n_groups];
    let mut pred_sums = vec![0.0; n_groups];
    for i in 0..n {
        let g = g_idx[i];
        flat[i * n_groups + g] = 1.0;
        counts[g] += 1;
        pred_sums[g] += tau_hat[i];
    }
    let x_mat = Mat::from_vec(n, n_groups, flat)?;
    let fit = weighted_ols_sandwich(&x_mat, dr_scores, None, clusters)?;

    let mut groups = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
        let est = fit.coef[g];
        let se = fit.std_errors[g];
        let z = if se > 1e-15 { est / se } else { 0.0 };
        groups.push(GatesGroup {
            group: g,
            n_obs: counts[g],
            mean_pred_cate: pred_sums[g] / counts[g].max(1) as f64,
            estimate: est,
            std_error: se,
            z_stat: z,
            p_value: two_sided_normal_p(z),
        });
    }

    let last = n_groups - 1;
    let diff = fit.coef[last] - fit.coef[0];
    let diff_var =
        (fit.vcov.get(last, last) + fit.vcov.get(0, 0) - 2.0 * fit.vcov.get(0, last)).max(0.0);
    let diff_se = diff_var.sqrt();
    let diff_z = if diff_se > 1e-15 { diff / diff_se } else { 0.0 };

    // Joint Wald contrast R * gamma = 0 where R_{j, j+1} = 1, R_{j, 0} = -1 for j = 1..G-1
    let df = n_groups - 1;
    let mut r_mat = Mat::zeros(df, n_groups);
    let mut r_coef = Vec::with_capacity(df);
    for j in 0..df {
        r_mat.set(j, 0, -1.0);
        r_mat.set(j, j + 1, 1.0);
        r_coef.push(fit.coef[j + 1] - fit.coef[0]);
    }
    let rv = r_mat.mul_mat(&fit.vcov)?;
    let mut rt = Mat::zeros(n_groups, df);
    for i in 0..df {
        for j in 0..n_groups {
            rt.set(j, i, r_mat.get(i, j));
        }
    }
    let rvr = rv.mul_mat(&rt)?;
    let wald_stat = match spd_inv(&rvr) {
        Ok(inv) => {
            let tmp = inv.mul_vec(&r_coef)?;
            r_coef
                .iter()
                .zip(tmp.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .max(0.0)
        }
        Err(_) => f64::NAN,
    };

    Ok(GatesResult {
        groups,
        most_minus_least: diff,
        most_minus_least_se: diff_se,
        most_minus_least_z: diff_z,
        most_minus_least_p: two_sided_normal_p(diff_z),
        heterogeneity_wald_stat: wald_stat,
        heterogeneity_wald_p: if wald_stat.is_finite() {
            chi2_sf(wald_stat, df)
        } else {
            f64::NAN
        },
    })
}

/// Classification Analysis (`CLAN`) row comparing covariate distributions across CATE groups.
#[derive(Debug, Clone)]
pub struct ClanVariable {
    /// Covariate name.
    pub name: String,
    /// Group means (`n_groups`, ordered from least-affected `0` to most-affected `G-1`).
    pub group_means: Vec<f64>,
    /// Group sample standard deviations (`n_groups`).
    pub group_stds: Vec<f64>,
    /// Difference `group_means[G-1] - group_means[0]`.
    pub top_minus_bottom: f64,
    /// Welch two-sample SE of `top_minus_bottom`.
    pub std_error: f64,
    /// t/z-statistic of `top_minus_bottom`.
    pub statistic: f64,
    /// Two-sided p-value of `top_minus_bottom`.
    pub p_value: f64,
}

/// Computes Chernozhukov et al. (2018) Classification Analysis (`CLAN`) across `n_groups` CATE quantiles.
pub fn clan(
    x: &[Vec<f64>],
    tau_hat: &[f64],
    n_groups: usize,
    var_names: Option<&[String]>,
) -> Result<Vec<ClanVariable>> {
    clan_with_clusters(x, tau_hat, n_groups, var_names, None)
}

/// CLAN with cluster-level sandwich inference for the top-minus-bottom contrast.
pub fn clan_with_clusters(
    x: &[Vec<f64>],
    tau_hat: &[f64],
    n_groups: usize,
    var_names: Option<&[String]>,
    clusters: Option<&[i64]>,
) -> Result<Vec<ClanVariable>> {
    let n = x.len();
    let cluster_idx = clusters
        .map(|ids| ClusterIndex::from_ids(ids, n))
        .transpose()?;
    if n < n_groups || tau_hat.len() != n {
        return Err(CausalForestError::DimensionMismatch(
            "x rows != tau_hat len for CLAN".to_string(),
        ));
    }
    if x.is_empty() || x[0].is_empty() {
        return Err(CausalForestError::InvalidInput(
            "x must be non-empty for CLAN".to_string(),
        ));
    }
    let p = x[0].len();
    for (i, row) in x.iter().enumerate() {
        if row.len() != p {
            return Err(CausalForestError::DimensionMismatch(format!(
                "x row {i} len != {p} in CLAN"
            )));
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(CausalForestError::InvalidInput(format!(
                "non-finite covariate in CLAN row {i}"
            )));
        }
    }
    let g_idx = assign_quantile_groups(tau_hat, n_groups)?;
    let mut group_obs = vec![Vec::new(); n_groups];
    for (i, &g) in g_idx.iter().enumerate() {
        group_obs[g].push(i);
    }

    let mut out = Vec::with_capacity(p);
    #[allow(clippy::needless_range_loop)]
    for j in 0..p {
        let name = var_names
            .and_then(|ns| ns.get(j).cloned())
            .unwrap_or_else(|| format!("X{j}"));
        let mut group_means = Vec::with_capacity(n_groups);
        let mut group_stds = Vec::with_capacity(n_groups);
        for obs in &group_obs {
            let vals: Vec<f64> = obs.iter().map(|&i| x[i][j]).collect();
            group_means.push(mean(&vals));
            group_stds.push(std_dev(&vals));
        }
        let last = n_groups - 1;
        let diff = group_means[last] - group_means[0];
        let n0 = group_obs[0].len().max(1) as f64;
        let n1 = group_obs[last].len().max(1) as f64;
        let se = ((group_stds[0] * group_stds[0]) / n0
            + (group_stds[last] * group_stds[last]) / n1)
            .sqrt();
        let se = if let Some(cl) = cluster_idx.as_ref() {
            let psi: Vec<_> = g_idx
                .iter()
                .enumerate()
                .map(|(i, &g)| {
                    let scale = if g == last {
                        1. / n1
                    } else if g == 0 {
                        -1. / n0
                    } else {
                        0.
                    };
                    n as f64 * scale * (x[i][j] - group_means[g])
                })
                .collect();
            influence_std_error(&psi, Some(cl))
        } else {
            se
        };
        let stat = if se > 0. { diff / se } else { f64::NAN };
        out.push(ClanVariable {
            name,
            group_means,
            group_stds,
            top_minus_bottom: diff,
            std_error: se,
            statistic: stat,
            p_value: two_sided_normal_p(stat),
        });
    }
    Ok(out)
}

// ============================================================================
// RATE / AUTOC / QINI & TOC Curve (Yadlowsky et al. 2025)
// ============================================================================

/// Weighting scheme for Rank-Weighted Average Treatment Effect (`RATE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RateTarget {
    /// Area Under TOC (`AUTOC` — uniform integral over treated fraction `q in (0, 1]`).
    Autoc,
    /// Qini coefficient (`integral q * TOC(q) dq`).
    Qini,
}

/// Point on the Targeting Operator Characteristic (`TOC`) curve.
#[derive(Debug, Clone)]
pub struct TocPoint {
    /// Top targeted population fraction `q in (0, 1]`.
    pub q: f64,
    /// `TOC(q) = E[Gamma_i | rank <= q] - E[Gamma_i]`.
    pub toc: f64,
}

/// Result of [`rank_average_treatment_effect`].
#[derive(Debug, Clone)]
pub struct RateResult {
    /// Target weighting (`Autoc` or `Qini`).
    pub target: RateTarget,
    /// Point estimate (`AUTOC` or `QINI`).
    pub estimate: f64,
    /// Bootstrap/cluster-bootstrap standard error.
    pub std_error: f64,
    /// z-statistic (`estimate / std_error`).
    pub z_stat: f64,
    /// Two-sided p-value.
    pub p_value: f64,
    /// Sampled `TOC(q)` curve points (`q in 0.05..=1.0`).
    pub toc_curve: Vec<TocPoint>,
}

/// Computes Rank-Weighted Average Treatment Effect (`AUTOC` or `QINI`) + `TOC` curve and SEs
/// (Yadlowsky, Fleming, Shah, Brunskill & Wager 2025).
pub fn rank_average_treatment_effect(
    dr_scores: &[f64],
    priorities: &[f64],
    target: RateTarget,
    n_boot: usize,
    clusters: Option<&[i64]>,
    seed: u64,
) -> Result<RateResult> {
    let n = dr_scores.len();
    if n < 5 || priorities.len() != n {
        return Err(CausalForestError::InvalidInput(
            "RATE requires matching dr_scores and priorities with n >= 5".to_string(),
        ));
    }
    for (i, (&g, &pr)) in dr_scores.iter().zip(priorities.iter()).enumerate() {
        if !g.is_finite() || !pr.is_finite() {
            return Err(CausalForestError::InvalidInput(format!(
                "non-finite dr_scores or priorities at index {i} in RATE"
            )));
        }
    }
    let cluster_idx = match clusters {
        Some(c) => Some(ClusterIndex::from_ids(c, n)?),
        None => None,
    };

    let (estimate, toc_curve) = compute_rate_and_toc(dr_scores, priorities, target, true);

    let std_error = if n_boot >= 10 {
        let mut rng = Rng::new(seed ^ 0xCAFE_BABE_1234_5678);
        let mut boot_vals = Vec::with_capacity(n_boot);
        let mut b_dr = Vec::with_capacity(n);
        let mut b_pr = Vec::with_capacity(n);

        for _ in 0..n_boot {
            b_dr.clear();
            b_pr.clear();
            if let Some(ref cl) = cluster_idx {
                let g = cl.members.len();
                for _ in 0..g {
                    let c_id = rng.gen_range(g);
                    for &idx in &cl.members[c_id] {
                        b_dr.push(dr_scores[idx]);
                        b_pr.push(priorities[idx]);
                    }
                }
            } else {
                for _ in 0..n {
                    let idx = rng.gen_range(n);
                    b_dr.push(dr_scores[idx]);
                    b_pr.push(priorities[idx]);
                }
            }
            let (val, _) = compute_rate_and_toc(&b_dr, &b_pr, target, false);
            boot_vals.push(val);
        }
        std_dev(&boot_vals)
    } else {
        0.0
    };

    let z = if std_error > 1e-15 {
        estimate / std_error
    } else {
        0.0
    };

    Ok(RateResult {
        target,
        estimate,
        std_error,
        z_stat: z,
        p_value: two_sided_normal_p(z),
        toc_curve,
    })
}

fn compute_rate_and_toc(
    dr_scores: &[f64],
    priorities: &[f64],
    target: RateTarget,
    build_toc: bool,
) -> (f64, Vec<TocPoint>) {
    let n = dr_scores.len();
    let mut order: Vec<usize> = (0..n).collect();
    // Sort descending by priority score
    order.sort_by(|&a, &b| priorities[b].total_cmp(&priorities[a]));

    let grand_mean = mean(dr_scores);
    // Average DR scores within exact priority ties so ordering within ties is invariant
    let mut tied_gamma = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let p_val = priorities[order[i]];
        let mut end = i + 1;
        let mut sum_g = dr_scores[order[i]];
        while end < n && (priorities[order[end]] - p_val).abs() <= 1e-15 {
            sum_g += dr_scores[order[end]];
            end += 1;
        }
        let avg_g = sum_g / (end - i) as f64;
        for g in &mut tied_gamma[i..end] {
            *g = avg_g;
        }
        i = end;
    }

    // Cumulative mean and exact AUTOC / QINI integral over k = 1..=n
    let mut cum_sum = 0.0;
    let mut est_sum = 0.0;
    let nf = n as f64;
    for (k_idx, &g) in tied_gamma.iter().enumerate() {
        cum_sum += g;
        let k = (k_idx + 1) as f64;
        let toc_k = (cum_sum / k) - grand_mean;
        match target {
            RateTarget::Autoc => est_sum += toc_k / nf,
            RateTarget::Qini => est_sum += (k / nf) * (toc_k / nf),
        }
    }

    let mut toc_curve = Vec::new();
    if build_toc {
        let mut pref = Vec::with_capacity(n);
        let mut acc = 0.0;
        for &g in &tied_gamma {
            acc += g;
            pref.push(acc);
        }
        let steps = 20usize;
        for s in 1..=steps {
            let q = s as f64 / steps as f64;
            let k = ((q * nf).ceil() as usize).clamp(1, n);
            let toc_q = (pref[k - 1] / k as f64) - grand_mean;
            toc_curve.push(TocPoint { q, toc: toc_q });
        }
    }

    (est_sum, toc_curve)
}

/// Cross-fitted AIPW for binary outcomes and categorical adjustment.
/// Each byte is 4 * stratum + 2 * treatment + outcome. Strata must be
/// consecutive from zero. Fold membership is row index modulo K, so shuffle
/// first if order is informative. Returns (estimate, iid score SE) overall
/// followed by the same pair in each stratum.
pub fn stratified_aipw<const K: usize>(cells: &[u8]) -> Result<Vec<[f64; 2]>> {
    if !(2..=64).contains(&K) || cells.len() < K {
        return Err(CausalForestError::InvalidInput(
            "need 2..64 nonempty folds".into(),
        ));
    }
    // Keep independent fold histograms in cache. No row-level score array.
    let mut hist = [[0usize; 256]; K];
    let (blocks, tail) = cells.as_chunks::<K>();
    // Ordered panels often repeat the same cell across consecutive folds.
    // Interleave eight streams of complete folds to break counter dependencies.
    let streams = 8;
    let size = blocks.len() / streams;
    let (full, remaining) = blocks.split_at(size * streams);
    for offset in 0..size {
        for j in 0..streams {
            for (counts, &cell) in hist.iter_mut().zip(&full[j * size + offset]) {
                counts[cell as usize] += 1;
            }
        }
    }
    for block in remaining {
        for (counts, &cell) in hist.iter_mut().zip(block) {
            counts[cell as usize] += 1;
        }
    }
    for (counts, &cell) in hist.iter_mut().zip(tail) {
        counts[cell as usize] += 1;
    }
    let mut totals = [0usize; 256];
    for fold in &hist {
        for (t, x) in totals.iter_mut().zip(fold) {
            *t += x;
        }
    }
    let groups = 1 + totals.iter().rposition(|&x| x > 0).unwrap_or(0) / 4;
    let mut moments = vec![[0.; 3]; groups + 1];
    for g in 0..groups {
        let i = g * 4;
        for (f, h) in hist.iter().enumerate() {
            let [a, b, c, d] = [0, 1, 2, 3].map(|k| (totals[i + k] - h[i + k]) as f64);
            if a + b == 0. || c + d == 0. {
                return Err(CausalForestError::InvalidInput(format!(
                    "no training overlap in stratum {g}, fold {f}"
                )));
            }
            let e = (c + d) / (a + b + c + d);
            let m0 = b / (a + b);
            let m1 = d / (c + d);
            let delta = m1 - m0;
            for (k, s) in [
                delta + m0 / (1. - e),
                delta - (1. - m0) / (1. - e),
                delta - m1 / e,
                delta + (1. - m1) / e,
            ]
            .iter()
            .enumerate()
            {
                let n = h[i + k] as f64;
                for j in [0, g + 1] {
                    moments[j][0] += n;
                    moments[j][1] += n * s;
                    moments[j][2] += n * s * s;
                }
            }
        }
    }
    Ok(moments
        .into_iter()
        .map(|[n, sum, sq]| {
            let avg = sum / n;
            [avg, ((sq / n - avg * avg).max(0.) / (n - 1.)).sqrt()]
        })
        .collect())
}
