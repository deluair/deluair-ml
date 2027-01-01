//! Athey-Tibshirani-Wager (2019) Generalized Random Forests:
//! - [`CausalForest`] (Robinson orthogonalization, ATE/ATT/ATO, BLB & IJ variance)
//! - [`MultiArmCausalForest`] (multi-arm contrasts vs baseline)
//! - [`InstrumentalForest`] (local IV / CLATE)
//! - [`CausalSurvivalForest`] (Cui et al. 2023 doubly-robust RMST & survival probability CATE)
//! - [`LocalLinearForest`] (Friedberg et al. 2020 ridge-regularized local linear forest)

use crate::error::{CausalForestError, Result};
use crate::linalg::{spd_solve_vec, weighted_ridge, Mat};
use crate::math::{mean, two_sided_normal_p};
use crate::ranger::{
    compute_forest_weights, weighted_km_na, ForestPrediction, RegressionForest, SurvivalForest,
    SurvivalSplitRule,
};
use crate::tree::{
    blb_group_variance, build_forest_trees, build_sampling_plans, infinitesimal_jackknife_variance,
    min_child_size, ClusterIndex, FeatureStore, ForestConfig, SplitCriterion, Tree,
};

const BIN_SPLIT_THRESHOLD: usize = 128;

/// Target average treatment effect estimand for [`CausalForest::average_treatment_effect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetSample {
    /// Average Treatment Effect across all units (`ATE`).
    All,
    /// Average Treatment Effect on the Treated (`ATT` / `ATET`).
    Treated,
    /// Average Treatment Effect on the Control (`ATC`).
    Control,
    /// Overlap-weighted Average Treatment Effect (`ATO`, Li-Morgan-Zaslavsky 2018).
    Overlap,
}

/// Scalar average treatment effect summary with doubly-robust SE, z-stat, and p-value.
#[derive(Debug, Clone)]
pub struct AteEstimate {
    /// Point estimate (`ATE`, `ATT`, `ATC`, `ATO`, or `CLATE`).
    pub estimate: f64,
    /// Standard error (cluster-robust if clusters were supplied).
    pub std_error: f64,
    /// z-statistic (`estimate / std_error`).
    pub z_stat: f64,
    /// Two-sided normal p-value.
    pub p_value: f64,
    /// Doubly-robust per-observation scores (`n_obs`).
    pub dr_scores: Vec<f64>,
}

// ============================================================================
// 1. Honest Causal Forest (Binary or Continuous Treatment)
// ============================================================================

struct CausalSplit<'a> {
    y_cent: &'a [f64],
    w_cent: &'a [f64],
    stabilize_splits: bool,
}

impl<'a> SplitCriterion for CausalSplit<'a> {
    fn default_mtry(&self, n_features: usize) -> usize {
        ((n_features as f64).sqrt().ceil() as usize + 3).min(n_features)
    }

    fn find_best_split(
        &self,
        features: &FeatureStore,
        split_indices: &[usize],
        cand_features: &[usize],
        cfg: &ForestConfig,
    ) -> Option<(usize, f64, f64)> {
        let n = split_indices.len();
        let min_c = min_child_size(n, cfg);
        if n < 2 * min_c {
            return None;
        }
        let mut sum_wy = 0.0;
        let mut sum_w2 = 0.0;
        let mut sum_w = 0.0;
        let mut sum_y = 0.0;
        for &idx in split_indices {
            let w = self.w_cent[idx];
            let y = self.y_cent[idx];
            sum_w += w;
            sum_y += y;
            sum_wy += w * y;
            sum_w2 += w * w;
        }
        let mean_w = sum_w / n as f64;
        let mean_y = sum_y / n as f64;
        let var_w = sum_w2 - n as f64 * mean_w * mean_w;
        if var_w <= 1e-12 {
            return None;
        }
        let tau_parent = (sum_wy - n as f64 * mean_w * mean_y) / var_w;

        // Precompute parent pseudo-outcome rho_i = (w_i - mean_w) * ((y_i - mean_y) - tau_p * (w_i - mean_w))
        let mut total_rho = 0.0;
        let mut local_rho = Vec::with_capacity(n);
        for &idx in split_indices {
            let dw = self.w_cent[idx] - mean_w;
            let dy = self.y_cent[idx] - mean_y;
            let r = dw * (dy - tau_parent * dw);
            local_rho.push(r);
            total_rho += r;
        }
        let min_w2_child = 1e-9 * var_w / n as f64 * min_c as f64;
        let mut best_gain = 1e-12;
        let mut best_var = 0usize;
        let mut best_val = 0.0;
        let mut found = false;

        let use_bins = n > BIN_SPLIT_THRESHOLD && cfg.max_bins >= 2;
        let mut cnt = [0usize; 256];
        let mut bin_rho = [0.; 256];
        let mut bin_w = [0.; 256];
        let mut bin_w2 = [0.; 256];
        let mut flat_buf: Vec<(f64, f64, f64)> = if use_bins {
            Vec::new()
        } else {
            Vec::with_capacity(n)
        };

        for &var in cand_features {
            if use_bins && !features.bin_edges[var].is_empty() {
                let edges = &features.bin_edges[var];
                let bins = &features.bin_ids[var];
                let n_bins = edges.len() + 1;
                cnt[..n_bins].fill(0);
                bin_rho[..n_bins].fill(0.0);
                bin_w[..n_bins].fill(0.0);
                bin_w2[..n_bins].fill(0.0);
                for (pos, &idx) in split_indices.iter().enumerate() {
                    let b = bins[idx] as usize;
                    let w = self.w_cent[idx];
                    cnt[b] += 1;
                    bin_rho[b] += local_rho[pos];
                    bin_w[b] += w;
                    bin_w2[b] += w * w;
                }
                let mut l_n = 0usize;
                let mut l_rho = 0.0;
                let mut l_w = 0.0;
                let mut l_w2 = 0.0;
                for b in 0..edges.len() {
                    l_n += cnt[b];
                    l_rho += bin_rho[b];
                    l_w += bin_w[b];
                    l_w2 += bin_w2[b];
                    let r_n = n - l_n;
                    if l_n < min_c || r_n < min_c {
                        continue;
                    }
                    let l_var_w = l_w2 - (l_w * l_w) / l_n as f64;
                    let r_w = sum_w - l_w;
                    let r_w2 = sum_w2 - l_w2;
                    let r_var_w = r_w2 - (r_w * r_w) / r_n as f64;
                    if l_var_w <= min_w2_child || r_var_w <= min_w2_child {
                        continue;
                    }
                    let r_rho = total_rho - l_rho;
                    let raw_score = if self.stabilize_splits {
                        (l_rho * l_rho) / l_var_w.max(1e-12) + (r_rho * r_rho) / r_var_w.max(1e-12)
                    } else {
                        (l_rho * l_rho) / l_n as f64 + (r_rho * r_rho) / r_n as f64
                    };
                    let penalty = cfg.imbalance_penalty * (1.0 / l_n as f64 + 1.0 / r_n as f64);
                    let gain = raw_score - penalty;
                    if gain > best_gain {
                        best_gain = gain;
                        best_var = var;
                        best_val = edges[b];
                        found = true;
                    }
                }
            } else {
                let col = &features.cols[var];
                flat_buf.clear();
                for (pos, &idx) in split_indices.iter().enumerate() {
                    flat_buf.push((col[idx], local_rho[pos], self.w_cent[idx]));
                }
                flat_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut l_rho = 0.0;
                let mut l_w = 0.0;
                let mut l_w2 = 0.0;
                for i in 0..(n - 1) {
                    let (xi, rho_i, w) = flat_buf[i];
                    l_rho += rho_i;
                    l_w += w;
                    l_w2 += w * w;
                    let l_n = i + 1;
                    let r_n = n - l_n;
                    let xn = flat_buf[i + 1].0;
                    if xi >= xn || l_n < min_c || r_n < min_c {
                        continue;
                    }
                    let l_var_w = l_w2 - (l_w * l_w) / l_n as f64;
                    let r_w = sum_w - l_w;
                    let r_w2 = sum_w2 - l_w2;
                    let r_var_w = r_w2 - (r_w * r_w) / r_n as f64;
                    if l_var_w <= min_w2_child || r_var_w <= min_w2_child {
                        continue;
                    }
                    let r_rho = total_rho - l_rho;
                    let raw_score = if self.stabilize_splits {
                        (l_rho * l_rho) / l_var_w.max(1e-12) + (r_rho * r_rho) / r_var_w.max(1e-12)
                    } else {
                        (l_rho * l_rho) / l_n as f64 + (r_rho * r_rho) / r_n as f64
                    };
                    let penalty = cfg.imbalance_penalty * (1.0 / l_n as f64 + 1.0 / r_n as f64);
                    let gain = raw_score - penalty;
                    if gain > best_gain {
                        best_gain = gain;
                        best_var = var;
                        best_val = 0.5 * (xi + xn);
                        found = true;
                    }
                }
            }
        }
        if found {
            Some((best_var, best_val, best_gain))
        } else {
            None
        }
    }

    fn is_honest_leaf_valid(&self, honest_indices: &[usize]) -> bool {
        if honest_indices.len() < 2 {
            return false;
        }
        let first = self.w_cent[honest_indices[0]];
        honest_indices
            .iter()
            .any(|&i| (self.w_cent[i] - first).abs() > 1e-12)
    }

    fn leaf_scalar_value(&self, honest_indices: &[usize]) -> f64 {
        if honest_indices.is_empty() {
            return 0.0;
        }
        let n = honest_indices.len() as f64;
        let sw: f64 = honest_indices.iter().map(|&i| self.w_cent[i]).sum();
        let sy: f64 = honest_indices.iter().map(|&i| self.y_cent[i]).sum();
        let mw = sw / n;
        let my = sy / n;
        let mut num = 0.0;
        let mut den = 0.0;
        for &i in honest_indices {
            let dw = self.w_cent[i] - mw;
            num += dw * (self.y_cent[i] - my);
            den += dw * dw;
        }
        if den > 1e-12 {
            num / den
        } else {
            0.0
        }
    }

    fn leaf_means(&self, honest_indices: &[usize]) -> [f64; 5] {
        if honest_indices.is_empty() {
            return [0.0; 5];
        }
        let inv = 1.0 / honest_indices.len() as f64;
        let mut sw = 0.0;
        let mut sy = 0.0;
        let mut swy = 0.0;
        let mut sw2 = 0.0;
        for &i in honest_indices {
            let w = self.w_cent[i];
            let y = self.y_cent[i];
            sw += w;
            sy += y;
            swy += w * y;
            sw2 += w * w;
        }
        [sw * inv, sy * inv, swy * inv, sw2 * inv, 0.0]
    }
}

/// Fitted Honest Causal Forest (Wager & Athey 2018; Athey, Tibshirani & Wager 2019).
#[derive(Debug, Clone)]
pub struct CausalForest {
    /// Fitted causal trees.
    pub trees: Vec<Tree>,
    /// Training outcomes `Y`.
    pub y_train: Vec<f64>,
    /// Training treatments `W`.
    pub w_train: Vec<f64>,
    /// Out-of-fold nuisance outcome predictions `Y_hat(X_i)`.
    pub y_hat: Vec<f64>,
    /// Out-of-fold nuisance treatment/propensity predictions `W_hat(X_i)`.
    pub w_hat: Vec<f64>,
    /// Orthogonalized outcomes `Y_i - Y_hat(X_i)`.
    pub y_cent: Vec<f64>,
    /// Orthogonalized treatments `W_i - W_hat(X_i)`.
    pub w_cent: Vec<f64>,
    /// Out-of-bag CATE predictions `tau_hat(-i)(X_i)`.
    pub oob_predictions: Vec<f64>,
    /// Out-of-bag CATE BLB/IJ standard errors.
    pub oob_std_errors: Vec<f64>,
    /// Number of training observations.
    pub n_obs: usize,
    /// Number of covariates.
    pub n_features: usize,
    /// Forest configuration.
    pub config: ForestConfig,
    /// Optional cluster index.
    pub clusters: Option<ClusterIndex>,
}

/// Options specific to [`CausalForest::fit`].
#[derive(Debug, Clone)]
pub struct CausalForestOptions {
    /// Shared tree & parallel forest configuration.
    pub forest: ForestConfig,
    /// Stabilize splits by child treatment variance (`true` by default).
    pub stabilize_splits: bool,
    /// Optional precomputed nuisance `Y_hat` (skips internal nuisance forest if supplied).
    pub y_hat: Option<Vec<f64>>,
    /// Optional precomputed nuisance `W_hat` (skips internal nuisance forest if supplied).
    pub w_hat: Option<Vec<f64>>,
    /// Number of trees in each internal nuisance forest (`0` = `min(200, max(50, n_trees / 4))`).
    pub nuisance_trees: usize,
}

impl Default for CausalForestOptions {
    fn default() -> Self {
        Self {
            forest: ForestConfig::default(),
            stabilize_splits: true,
            y_hat: None,
            w_hat: None,
            nuisance_trees: 0,
        }
    }
}

impl CausalForest {
    /// Fits an Honest Causal Forest with Robinson orthogonalization.
    pub fn fit(
        x: &[Vec<f64>],
        y: &[f64],
        w: &[f64],
        opts: CausalForestOptions,
        clusters: Option<&[i64]>,
    ) -> Result<Self> {
        let features = FeatureStore::from_rows(x, opts.forest.max_bins)?;
        opts.forest.validate(features.n_obs, features.n_features)?;
        if y.len() != features.n_obs || w.len() != features.n_obs {
            return Err(CausalForestError::DimensionMismatch(
                "y and w lengths must match X rows".to_string(),
            ));
        }
        for (i, (&yi, &wi)) in y.iter().zip(w.iter()).enumerate() {
            if !yi.is_finite() || !wi.is_finite() {
                return Err(CausalForestError::InvalidInput(format!(
                    "non-finite y or w at index {i}"
                )));
            }
        }
        let cluster_idx = match clusters {
            Some(c) => Some(ClusterIndex::from_ids(c, features.n_obs)?),
            None => None,
        };

        let n_nuis = if opts.nuisance_trees > 0 {
            opts.nuisance_trees
        } else {
            (opts.forest.n_trees / 2).clamp(50, 200)
        };
        let mut nuis_cfg = opts.forest.clone();
        nuis_cfg.n_trees = n_nuis;
        nuis_cfg.ci_group_size = 1;
        nuis_cfg.honesty = true;

        let y_hat = match opts.y_hat {
            Some(yh) => {
                if yh.len() != features.n_obs || yh.iter().any(|v| !v.is_finite()) {
                    return Err(CausalForestError::DimensionMismatch(
                        "y_hat nonfinite or length != n_obs".to_string(),
                    ));
                }
                yh
            }
            None => {
                let mut cfg_y = nuis_cfg.clone();
                cfg_y.seed = opts.forest.seed.wrapping_add(101);
                let rf_y = RegressionForest::fit_with_features(&features, y, cfg_y, clusters)?;
                let my = mean(y);
                rf_y.oob_predictions
                    .into_iter()
                    .map(|v| if v.is_finite() { v } else { my })
                    .collect()
            }
        };

        let w_hat = match opts.w_hat {
            Some(wh) => {
                if wh.len() != features.n_obs || wh.iter().any(|v| !v.is_finite()) {
                    return Err(CausalForestError::DimensionMismatch(
                        "w_hat nonfinite or length != n_obs".to_string(),
                    ));
                }
                wh
            }
            None => {
                let mut cfg_w = nuis_cfg;
                cfg_w.seed = opts.forest.seed.wrapping_add(202);
                let rf_w = RegressionForest::fit_with_features(&features, w, cfg_w, clusters)?;
                let mw = mean(w);
                rf_w.oob_predictions
                    .into_iter()
                    .map(|v| if v.is_finite() { v } else { mw })
                    .collect()
            }
        };

        let mut y_cent = Vec::with_capacity(features.n_obs);
        let mut w_cent = Vec::with_capacity(features.n_obs);
        for i in 0..features.n_obs {
            y_cent.push(y[i] - y_hat[i]);
            w_cent.push(w[i] - w_hat[i]);
        }

        if w.iter().all(|v| *v == w[0]) {
            return Err(CausalForestError::InvalidInput("constant treatment".into()));
        }
        let w_var: f64 = w_cent.iter().map(|&v| v * v).sum();
        if w_var <= 1e-12 {
            return Err(CausalForestError::InvalidInput(
                "treatment W has zero residual variation given X".to_string(),
            ));
        }

        let plans = build_sampling_plans(features.n_obs, &opts.forest, cluster_idx.as_ref());
        let criterion = CausalSplit {
            y_cent: &y_cent,
            w_cent: &w_cent,
            stabilize_splits: opts.stabilize_splits,
        };
        let trees = build_forest_trees(&features, &criterion, &plans, &opts.forest);

        // Compute OOB CATEs & OOB BLB SEs in parallel
        let (oob_predictions, oob_std_errors) = predict_causal_oob(
            &trees,
            &features,
            &y_cent,
            &w_cent,
            &opts.forest,
            cluster_idx.as_ref(),
        );

        Ok(Self {
            trees,
            y_train: y.to_vec(),
            w_train: w.to_vec(),
            y_hat,
            w_hat,
            y_cent,
            w_cent,
            oob_predictions,
            oob_std_errors,
            n_obs: features.n_obs,
            n_features: features.n_features,
            config: opts.forest,
            clusters: cluster_idx,
        })
    }

    /// Predicts CATE `tau(x)` and optional BLB / IJ variance on `x_test`.
    pub fn predict(
        &self,
        x_test: &[Vec<f64>],
        estimate_variance: bool,
    ) -> Result<ForestPrediction> {
        let m = x_test.len();
        if m == 0 {
            return Err(CausalForestError::InvalidInput(
                "x_test must not be empty".to_string(),
            ));
        }
        for (r, row) in x_test.iter().enumerate() {
            if row.len() != self.n_features {
                return Err(CausalForestError::DimensionMismatch(format!(
                    "x_test row {r} len != {}",
                    self.n_features
                )));
            }
            for &v in row {
                if !v.is_finite() {
                    return Err(CausalForestError::InvalidInput(format!(
                        "non-finite value in x_test row {r}"
                    )));
                }
            }
        }
        let n_threads = self.config.effective_threads().min(m).max(1);
        let mut predictions = vec![0.0; m];
        let mut variance = vec![f64::NAN; m];
        let mut std_errors = vec![f64::NAN; m];

        if n_threads == 1 || m < 128 {
            for i in 0..m {
                let (p, v) = eval_causal_row(
                    &self.trees,
                    &x_test[i],
                    &self.y_cent,
                    &self.w_cent,
                    self.n_obs,
                    &self.config,
                    self.clusters.as_ref(),
                    None,
                    estimate_variance,
                );
                predictions[i] = p;
                variance[i] = v;
                std_errors[i] = if v.is_finite() {
                    v.max(0.0).sqrt()
                } else {
                    f64::NAN
                };
            }
        } else {
            let chunk_size = m.div_ceil(n_threads);
            std::thread::scope(|s| {
                let pc = predictions.chunks_mut(chunk_size);
                let vc = variance.chunks_mut(chunk_size);
                let sec = std_errors.chunks_mut(chunk_size);
                for (tid, ((p_ch, v_ch), se_ch)) in pc.zip(vc).zip(sec).enumerate() {
                    let start = tid * chunk_size;
                    s.spawn(move || {
                        for off in 0..p_ch.len() {
                            let (p, v) = eval_causal_row(
                                &self.trees,
                                &x_test[start + off],
                                &self.y_cent,
                                &self.w_cent,
                                self.n_obs,
                                &self.config,
                                self.clusters.as_ref(),
                                None,
                                estimate_variance,
                            );
                            p_ch[off] = p;
                            v_ch[off] = v;
                            se_ch[off] = if v.is_finite() {
                                v.max(0.0).sqrt()
                            } else {
                                f64::NAN
                            };
                        }
                    });
                }
            });
        }

        Ok(ForestPrediction {
            predictions,
            variance,
            std_errors,
        })
    }

    /// Binary AIPW targets or residual slope for overlap and continuous treatment.
    /// For continuous treatment only TargetSample::All is supported.
    pub fn average_treatment_effect(&self, target: TargetSample) -> Result<AteEstimate> {
        let n = self.n_obs;
        let binary = self.w_train.iter().all(|&w| w == 0.0 || w == 1.0);
        if !binary && target != TargetSample::All {
            return Err(CausalForestError::InvalidInput(
                "ATT, ATC and ATO require binary treatment".into(),
            ));
        }
        let mut dr_scores = Vec::with_capacity(n);
        let mut target_weights = Vec::with_capacity(n);
        for i in 0..n {
            let w = self.w_train[i];
            let e = self.w_hat[i];
            let y = self.y_train[i] - self.y_hat[i];
            if !binary || target == TargetSample::Overlap {
                // Partial linear slope, equivalent to the overlap target for binary W.
                dr_scores.push((w - e) * y);
                target_weights.push((w - e).powi(2));
                continue;
            }
            let tau = self.oob_predictions[i];
            if !tau.is_finite() {
                return Err(CausalForestError::InvalidInput(
                    "no OOB prediction for binary treatment score".into(),
                ));
            }
            let e = e.clamp(1e-4, 1. - 1e-4);
            let (score, weight) = match target {
                TargetSample::Treated => ((w - e) / (1. - e) * (y + e * tau), w),
                TargetSample::Control => ((w - e) / e * (y - (1. - e) * tau), 1. - w),
                _ => (tau + (w - e) / (e * (1. - e)) * (y - (w - e) * tau), 1.),
            };
            dr_scores.push(score);
            target_weights.push(weight);
        }
        let sum_w_target = target_weights.iter().sum::<f64>();
        if sum_w_target <= 1e-12 {
            return Err(CausalForestError::NumericalFailure(
                "zero total target weight in ATE".to_string(),
            ));
        }

        let mean_wt = sum_w_target / n as f64;
        let est = dr_scores.iter().sum::<f64>() / sum_w_target;
        // Linearized influence function for ratio sum(score_i) / sum(wt_i):
        let mut if_vals = Vec::with_capacity(n);
        for i in 0..n {
            let psi = (dr_scores[i] - est * target_weights[i]) / mean_wt;
            if_vals.push(psi);
        }
        // Normalize dr_scores for All vs weighted targets
        if !binary || target != TargetSample::All {
            for i in 0..n {
                dr_scores[i] = est + if_vals[i];
            }
        }

        let se = influence_std_error(&if_vals, self.clusters.as_ref());
        let z = if se > 1e-15 { est / se } else { 0.0 };
        let p = two_sided_normal_p(z);
        Ok(AteEstimate {
            estimate: est,
            std_error: se,
            z_stat: z,
            p_value: p,
            dr_scores,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_causal_row(
    trees: &[Tree],
    row: &[f64],
    _y_cent: &[f64],
    _w_cent: &[f64],
    n_obs: usize,
    cfg: &ForestConfig,
    clusters: Option<&ClusterIndex>,
    oob_obs: Option<usize>,
    estimate_variance: bool,
) -> (f64, f64) {
    if !estimate_variance {
        let mut sum_mw = 0.0;
        let mut sum_my = 0.0;
        let mut sum_mwy = 0.0;
        let mut sum_mw2 = 0.0;
        let mut used = 0usize;
        for tree in trees {
            if let Some(obs) = oob_obs {
                if !tree.is_oob(obs) {
                    continue;
                }
            }
            let leaf = &tree.nodes[tree.find_leaf(row)];
            if leaf.sample_len == 0 {
                continue;
            }
            let lm = leaf.leaf_means;
            sum_mw += lm[0];
            sum_my += lm[1];
            sum_mwy += lm[2];
            sum_mw2 += lm[3];
            used += 1;
        }
        if used == 0 {
            return (f64::NAN, f64::NAN);
        }
        let inv_u = 1.0 / used as f64;
        let mw = sum_mw * inv_u;
        let my = sum_my * inv_u;
        let num = sum_mwy * inv_u - mw * my;
        let den = sum_mw2 * inv_u - mw * mw;
        let tau = if den > 1e-12 { num / den } else { 0.0 };
        return (tau, f64::NAN);
    }

    // Single-pass traversal caching leaf_means + group_id per used tree
    let mut cached_leaves: Vec<([f64; 5], usize)> = Vec::with_capacity(trees.len());
    let mut sum_mw = 0.0;
    let mut sum_my = 0.0;
    let mut sum_mwy = 0.0;
    let mut sum_mw2 = 0.0;
    for tree in trees {
        if let Some(obs) = oob_obs {
            if !tree.is_oob(obs) {
                continue;
            }
        }
        let leaf = &tree.nodes[tree.find_leaf(row)];
        if leaf.sample_len == 0 {
            continue;
        }
        let lm = leaf.leaf_means;
        sum_mw += lm[0];
        sum_my += lm[1];
        sum_mwy += lm[2];
        sum_mw2 += lm[3];
        cached_leaves.push((lm, tree.group_id));
    }
    let used = cached_leaves.len();
    if used == 0 {
        return (f64::NAN, f64::NAN);
    }
    let inv_u = 1.0 / used as f64;
    let mw = sum_mw * inv_u;
    let my = sum_my * inv_u;
    let num = sum_mwy * inv_u - mw * my;
    let den = sum_mw2 * inv_u - mw * mw;
    let tau = if den > 1e-12 { num / den } else { 0.0 };
    if den <= 1e-12 {
        return (tau, f64::NAN);
    }

    let mut theta_b = Vec::with_capacity(used);
    let mut gids = Vec::with_capacity(used);
    for &(lm, gid) in &cached_leaves {
        let [lw, ly, lwy, lw2, _] = lm;
        let grad = (lwy - mw * ly - my * lw + mw * my) - tau * (lw2 - 2.0 * mw * lw + mw * mw);
        theta_b.push(tau + grad / den);
        gids.push(gid);
    }

    let (_, blb_v) = blb_group_variance(&theta_b, &gids, cfg.ci_group_size);
    let var = if blb_v.is_finite() {
        blb_v
    } else if oob_obs.is_none() {
        infinitesimal_jackknife_variance(&theta_b, trees, n_obs, clusters)
    } else {
        f64::NAN
    };
    (tau, var)
}

fn predict_causal_oob(
    trees: &[Tree],
    features: &FeatureStore,
    y_cent: &[f64],
    w_cent: &[f64],
    cfg: &ForestConfig,
    clusters: Option<&ClusterIndex>,
) -> (Vec<f64>, Vec<f64>) {
    let n = features.n_obs;
    let est_var = cfg.ci_group_size >= 2;
    let n_threads = cfg.effective_threads().min(n).max(1);
    let mut preds = vec![f64::NAN; n];
    let mut ses = vec![f64::NAN; n];
    if n_threads == 1 || n < 128 {
        for i in 0..n {
            let (p, v) = eval_causal_row(
                trees,
                features.row(i),
                y_cent,
                w_cent,
                n,
                cfg,
                clusters,
                Some(i),
                est_var,
            );
            preds[i] = p;
            ses[i] = if v.is_finite() {
                v.max(0.0).sqrt()
            } else {
                f64::NAN
            };
        }
    } else {
        let chunk_size = n.div_ceil(n_threads);
        std::thread::scope(|s| {
            for (tid, (pc, sec)) in preds
                .chunks_mut(chunk_size)
                .zip(ses.chunks_mut(chunk_size))
                .enumerate()
            {
                let start = tid * chunk_size;
                s.spawn(move || {
                    for off in 0..pc.len() {
                        let i = start + off;
                        let (p, v) = eval_causal_row(
                            trees,
                            features.row(i),
                            y_cent,
                            w_cent,
                            n,
                            cfg,
                            clusters,
                            Some(i),
                            est_var,
                        );
                        pc[off] = p;
                        sec[off] = if v.is_finite() {
                            v.max(0.0).sqrt()
                        } else {
                            f64::NAN
                        };
                    }
                });
            }
        });
    }
    (preds, ses)
}

/// Computes cluster-robust or i.i.d. standard error from centered influence function values `psi_i`.
pub fn influence_std_error(psi: &[f64], clusters: Option<&ClusterIndex>) -> f64 {
    let n = psi.len();
    if n < 2 {
        return 0.0;
    }
    let m = mean(psi);
    if let Some(cl) = clusters {
        let g = cl.members.len();
        let mut var_sum = 0.0;
        for members in &cl.members {
            let cl_sum: f64 = members.iter().map(|&i| psi[i] - m).sum();
            var_sum += cl_sum * cl_sum;
        }
        let scale = g as f64 / ((g - 1) as f64 * (n as f64 * n as f64));
        (var_sum * scale).max(0.0).sqrt()
    } else {
        let ss: f64 = psi.iter().map(|&v| (v - m) * (v - m)).sum();
        (ss / (n * (n - 1)) as f64).max(0.0).sqrt()
    }
}

// ============================================================================
// 2. Multi-Arm Causal Forest (K >= 2 Arms, K - 1 Contrasts)
// ============================================================================

struct MultiArmCausalSplit<'a> {
    y_cent: &'a [f64],
    d_cent: &'a [f64], // n_obs * d row-major
    d_arms: usize,     // K - 1
}

impl<'a> SplitCriterion for MultiArmCausalSplit<'a> {
    fn default_mtry(&self, n_features: usize) -> usize {
        ((n_features as f64).sqrt().ceil() as usize + 3).min(n_features)
    }

    fn find_best_split(
        &self,
        features: &FeatureStore,
        split_indices: &[usize],
        cand_features: &[usize],
        cfg: &ForestConfig,
    ) -> Option<(usize, f64, f64)> {
        let n = split_indices.len();
        let d = self.d_arms;
        let min_c = min_child_size(n, cfg).max(d + 1);
        if n < 2 * min_c {
            return None;
        }

        // Fit parent tau_P = (D^T D + eps I)^-1 D^T Y
        let mut s_dd = Mat::zeros(d, d);
        let mut s_dy = vec![0.0; d];
        for &idx in split_indices {
            let y = self.y_cent[idx];
            let row = &self.d_cent[idx * d..(idx + 1) * d];
            for a in 0..d {
                s_dy[a] += row[a] * y;
                for b in a..d {
                    s_dd.add_assign(a, b, row[a] * row[b]);
                }
            }
        }
        for a in 0..d {
            s_dd.add_assign(a, a, 1e-6);
            for b in (a + 1)..d {
                s_dd.set(b, a, s_dd.get(a, b));
            }
        }
        let tau_p = spd_solve_vec(&s_dd, &s_dy).ok()?;

        let mut total_rho = vec![0.0; d];
        let mut local_rho = vec![0.0; n * d];
        for (pos, &idx) in split_indices.iter().enumerate() {
            let row = &self.d_cent[idx * d..(idx + 1) * d];
            let pred: f64 = row.iter().zip(tau_p.iter()).map(|(a, b)| a * b).sum();
            let resid = self.y_cent[idx] - pred;
            for a in 0..d {
                let r = row[a] * resid;
                local_rho[pos * d + a] = r;
                total_rho[a] += r;
            }
        }

        let mut best_gain = 1e-12;
        let mut best_var = 0usize;
        let mut best_val = 0.0;
        let mut found = false;

        let use_bins = n > BIN_SPLIT_THRESHOLD && cfg.max_bins >= 2;
        let mut order: Vec<usize> = if use_bins {
            Vec::new()
        } else {
            (0..n).collect()
        };

        for &var in cand_features {
            if use_bins && !features.bin_edges[var].is_empty() {
                let edges = &features.bin_edges[var];
                let bins = &features.bin_ids[var];
                let n_bins = edges.len() + 1;
                let mut cnt = vec![0usize; n_bins];
                let mut bin_rho = vec![0.0; n_bins * d];
                for (pos, &idx) in split_indices.iter().enumerate() {
                    let b = bins[idx] as usize;
                    cnt[b] += 1;
                    for a in 0..d {
                        bin_rho[b * d + a] += local_rho[pos * d + a];
                    }
                }
                let mut l_n = 0usize;
                let mut l_rho = vec![0.0; d];
                for b in 0..edges.len() {
                    l_n += cnt[b];
                    for a in 0..d {
                        l_rho[a] += bin_rho[b * d + a];
                    }
                    let r_n = n - l_n;
                    if l_n < min_c || r_n < min_c {
                        continue;
                    }
                    let mut gain = 0.0;
                    for a in 0..d {
                        let rr = total_rho[a] - l_rho[a];
                        gain += (l_rho[a] * l_rho[a]) / l_n as f64 + (rr * rr) / r_n as f64;
                    }
                    gain -= cfg.imbalance_penalty * (1.0 / l_n as f64 + 1.0 / r_n as f64);
                    if gain > best_gain {
                        best_gain = gain;
                        best_var = var;
                        best_val = edges[b];
                        found = true;
                    }
                }
            } else {
                let col = &features.cols[var];
                order.clear();
                order.extend(0..n);
                order.sort_unstable_by(|&a, &b| {
                    col[split_indices[a]].total_cmp(&col[split_indices[b]])
                });
                let mut l_rho = vec![0.0; d];
                for i in 0..(n - 1) {
                    let pos_i = order[i];
                    for a in 0..d {
                        l_rho[a] += local_rho[pos_i * d + a];
                    }
                    let l_n = i + 1;
                    let r_n = n - l_n;
                    let xi = col[split_indices[pos_i]];
                    let xn = col[split_indices[order[i + 1]]];
                    if xi >= xn || l_n < min_c || r_n < min_c {
                        continue;
                    }
                    let mut gain = 0.0;
                    for a in 0..d {
                        let rr = total_rho[a] - l_rho[a];
                        gain += (l_rho[a] * l_rho[a]) / l_n as f64 + (rr * rr) / r_n as f64;
                    }
                    gain -= cfg.imbalance_penalty * (1.0 / l_n as f64 + 1.0 / r_n as f64);
                    if gain > best_gain {
                        best_gain = gain;
                        best_var = var;
                        best_val = 0.5 * (xi + xn);
                        found = true;
                    }
                }
            }
        }
        if found {
            Some((best_var, best_val, best_gain))
        } else {
            None
        }
    }

    fn is_honest_leaf_valid(&self, honest_indices: &[usize]) -> bool {
        honest_indices.len() > self.d_arms
    }
}

/// Fitted Multi-Arm Causal Forest for `K >= 2` discrete treatment arms (`0` = control).
#[derive(Debug, Clone)]
pub struct MultiArmCausalForest {
    /// Fitted trees.
    pub trees: Vec<Tree>,
    /// Number of treatment arms `K >= 2`.
    pub n_arms: usize,
    /// Training outcomes `Y`.
    pub y_train: Vec<f64>,
    /// Training treatment arm labels (`0..n_arms`).
    pub w_train: Vec<usize>,
    /// Centered outcome `Y_i - m_hat(X_i)`.
    pub y_cent: Vec<f64>,
    /// Centered treatment contrast matrix `D_i - e_hat(X_i)` (`n_obs x (K-1)` row-major).
    pub d_cent: Vec<f64>,
    /// Nuisance propensities (`n_obs x (K-1)` row-major).
    pub e_hat: Vec<f64>,
    /// Nuisance outcomes (`n_obs`).
    pub y_hat: Vec<f64>,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of covariates.
    pub n_features: usize,
    /// Configuration.
    pub config: ForestConfig,
    /// Optional cluster index.
    pub clusters: Option<ClusterIndex>,
}

/// Multi-arm prediction result (`n_test x (K - 1)` contrasts vs baseline arm `0`).
#[derive(Debug, Clone)]
pub struct MultiArmPrediction {
    /// Contrast predictions (`n_test x (K - 1)`).
    pub predictions: Vec<Vec<f64>>,
    /// Contrast standard errors (`n_test x (K - 1)`).
    pub std_errors: Vec<Vec<f64>>,
}

impl MultiArmCausalForest {
    /// Fits a Multi-Arm Causal Forest for discrete arms `w in 0..K`.
    pub fn fit(
        x: &[Vec<f64>],
        y: &[f64],
        w: &[usize],
        cfg: ForestConfig,
        clusters: Option<&[i64]>,
    ) -> Result<Self> {
        let features = FeatureStore::from_rows(x, cfg.max_bins)?;
        cfg.validate(features.n_obs, features.n_features)?;
        if y.len() != features.n_obs || w.len() != features.n_obs {
            return Err(CausalForestError::DimensionMismatch(
                "y and w lengths must match X rows".to_string(),
            ));
        }
        let max_w = w.iter().copied().max().unwrap_or(0);
        let n_arms = max_w + 1;
        if n_arms < 2 {
            return Err(CausalForestError::InvalidInput(
                "multi-arm causal forest requires at least 2 treatment arms".to_string(),
            ));
        }
        let cluster_idx = match clusters {
            Some(c) => Some(ClusterIndex::from_ids(c, features.n_obs)?),
            None => None,
        };

        let mut nuis_cfg = cfg.clone();
        nuis_cfg.n_trees = (cfg.n_trees / 2).clamp(50, 200);
        nuis_cfg.ci_group_size = 1;
        nuis_cfg.honesty = true;

        let rf_y = RegressionForest::fit(x, y, nuis_cfg.clone(), clusters)?;
        let my = mean(y);
        let y_hat: Vec<f64> = rf_y
            .oob_predictions
            .into_iter()
            .map(|v| if v.is_finite() { v } else { my })
            .collect();

        let d = n_arms - 1;
        let mut e_hat = vec![0.0; features.n_obs * d];
        for a in 0..d {
            let arm = a + 1;
            let ind: Vec<f64> = w
                .iter()
                .map(|&wi| if wi == arm { 1.0 } else { 0.0 })
                .collect();
            let mut c_arm = nuis_cfg.clone();
            c_arm.seed = cfg.seed.wrapping_add(300 + arm as u64);
            let rf_a = RegressionForest::fit(x, &ind, c_arm, clusters)?;
            let ma = mean(&ind);
            for i in 0..features.n_obs {
                let p = if rf_a.oob_predictions[i].is_finite() {
                    rf_a.oob_predictions[i]
                } else {
                    ma
                };
                e_hat[i * d + a] = p.clamp(1e-4, 1.0 - 1e-4);
            }
        }

        let mut y_cent = Vec::with_capacity(features.n_obs);
        let mut d_cent = vec![0.0; features.n_obs * d];
        for i in 0..features.n_obs {
            y_cent.push(y[i] - y_hat[i]);
            for a in 0..d {
                let ind = if w[i] == a + 1 { 1.0 } else { 0.0 };
                d_cent[i * d + a] = ind - e_hat[i * d + a];
            }
        }

        let plans = build_sampling_plans(features.n_obs, &cfg, cluster_idx.as_ref());
        let criterion = MultiArmCausalSplit {
            y_cent: &y_cent,
            d_cent: &d_cent,
            d_arms: d,
        };
        let trees = build_forest_trees(&features, &criterion, &plans, &cfg);

        Ok(Self {
            trees,
            n_arms,
            y_train: y.to_vec(),
            w_train: w.to_vec(),
            y_cent,
            d_cent,
            e_hat,
            y_hat,
            n_obs: features.n_obs,
            n_features: features.n_features,
            config: cfg,
            clusters: cluster_idx,
        })
    }

    /// Predicts `(K - 1)` treatment contrasts vs control (`arm 0`) and BLB SEs on `x_test`.
    pub fn predict(
        &self,
        x_test: &[Vec<f64>],
        estimate_variance: bool,
    ) -> Result<MultiArmPrediction> {
        if x_test.is_empty() {
            return Err(CausalForestError::InvalidInput(
                "x_test must not be empty".to_string(),
            ));
        }
        let d = self.n_arms - 1;
        let mut predictions = Vec::with_capacity(x_test.len());
        let mut std_errors = Vec::with_capacity(x_test.len());

        for (r, row) in x_test.iter().enumerate() {
            if row.len() != self.n_features {
                return Err(CausalForestError::DimensionMismatch(format!(
                    "x_test row {r} len != {}",
                    self.n_features
                )));
            }
            let weights = compute_forest_weights(&self.trees, row, None);
            let mut s_dd = Mat::zeros(d, d);
            let mut s_dy = vec![0.0; d];
            for &(idx, alpha) in &weights {
                let yc = self.y_cent[idx];
                let dc = &self.d_cent[idx * d..(idx + 1) * d];
                for a in 0..d {
                    s_dy[a] += alpha * dc[a] * yc;
                    for b in a..d {
                        s_dd.add_assign(a, b, alpha * dc[a] * dc[b]);
                    }
                }
            }
            for a in 0..d {
                s_dd.add_assign(a, a, 1e-8);
                for b in (a + 1)..d {
                    s_dd.set(b, a, s_dd.get(a, b));
                }
            }
            let tau = spd_solve_vec(&s_dd, &s_dy)?;

            if !estimate_variance || self.config.ci_group_size < 2 {
                predictions.push(tau);
                std_errors.push(vec![f64::NAN; d]);
                continue;
            }

            let mut arm_thetas = vec![Vec::with_capacity(self.trees.len()); d];
            let mut gids = Vec::with_capacity(self.trees.len());
            for tree in &self.trees {
                let leaf = tree.leaf_sample_slice(row);
                if leaf.is_empty() {
                    continue;
                }
                let mut g = vec![0.0; d];
                for &idx in leaf {
                    let dc = &self.d_cent[idx * d..(idx + 1) * d];
                    let pred: f64 = dc.iter().zip(tau.iter()).map(|(u, v)| u * v).sum();
                    let res = self.y_cent[idx] - pred;
                    for a in 0..d {
                        g[a] += dc[a] * res;
                    }
                }
                let inv_l = 1.0 / leaf.len() as f64;
                for gv in &mut g {
                    *gv *= inv_l;
                }
                let step = spd_solve_vec(&s_dd, &g).unwrap_or_else(|_| vec![0.0; d]);
                for a in 0..d {
                    arm_thetas[a].push(tau[a] + step[a]);
                }
                gids.push(tree.group_id);
            }

            let mut ses = vec![f64::NAN; d];
            for a in 0..d {
                let (_, v) = blb_group_variance(&arm_thetas[a], &gids, self.config.ci_group_size);
                if v.is_finite() {
                    ses[a] = v.max(0.0).sqrt();
                }
            }
            predictions.push(tau);
            std_errors.push(ses);
        }

        Ok(MultiArmPrediction {
            predictions,
            std_errors,
        })
    }
}

// ============================================================================
// 3. Instrumental Forest (Local IV / CLATE, Athey-Tibshirani-Wager 2019 §7.1)
// ============================================================================

struct InstrumentalSplit<'a> {
    y_cent: &'a [f64],
    w_cent: &'a [f64],
    z_cent: &'a [f64],
    reduced_form_weight: f64,
}

impl<'a> SplitCriterion for InstrumentalSplit<'a> {
    fn default_mtry(&self, n_features: usize) -> usize {
        ((n_features as f64).sqrt().ceil() as usize + 3).min(n_features)
    }

    fn find_best_split(
        &self,
        features: &FeatureStore,
        split_indices: &[usize],
        cand_features: &[usize],
        cfg: &ForestConfig,
    ) -> Option<(usize, f64, f64)> {
        let n = split_indices.len();
        let min_c = min_child_size(n, cfg);
        if n < 2 * min_c {
            return None;
        }
        let mut s_zy = 0.0;
        let mut s_zw = 0.0;
        let mut s_z2 = 0.0;
        for &idx in split_indices {
            let z = self.z_cent[idx];
            s_zy += z * self.y_cent[idx];
            s_zw += z * self.w_cent[idx];
            s_z2 += z * z;
        }
        if s_z2 <= 1e-12 || s_zw.abs() <= 1e-10 * s_z2 {
            return None;
        }
        let tau_p = s_zy / s_zw;
        let rf_p = s_zy / s_z2;

        // Pseudo-outcome blending IV structural residual and reduced-form residual
        let lam = self.reduced_form_weight.clamp(0.0, 1.0);
        let mut local_rho = Vec::with_capacity(n);
        let mut total_rho = 0.0;
        for &idx in split_indices {
            let z = self.z_cent[idx];
            let y = self.y_cent[idx];
            let w = self.w_cent[idx];
            let iv_r = z * (y - tau_p * w);
            let rf_r = z * (y - rf_p * z);
            let rho = (1.0 - lam) * iv_r + lam * rf_r;
            local_rho.push(rho);
            total_rho += rho;
        }

        let mut best_gain = 1e-12;
        let mut best_var = 0usize;
        let mut best_val = 0.0;
        let mut found = false;

        let use_bins = n > BIN_SPLIT_THRESHOLD && cfg.max_bins >= 2;
        let mut order: Vec<usize> = if use_bins {
            Vec::new()
        } else {
            (0..n).collect()
        };

        for &var in cand_features {
            if use_bins && !features.bin_edges[var].is_empty() {
                let edges = &features.bin_edges[var];
                let bins = &features.bin_ids[var];
                let n_bins = edges.len() + 1;
                let mut cnt = vec![0usize; n_bins];
                let mut bin_rho = vec![0.0; n_bins];
                let mut bin_zw = vec![0.0; n_bins];
                for (pos, &idx) in split_indices.iter().enumerate() {
                    let b = bins[idx] as usize;
                    cnt[b] += 1;
                    bin_rho[b] += local_rho[pos];
                    bin_zw[b] += self.z_cent[idx] * self.w_cent[idx];
                }
                let mut l_n = 0usize;
                let mut l_rho = 0.0;
                let mut l_zw = 0.0;
                for b in 0..edges.len() {
                    l_n += cnt[b];
                    l_rho += bin_rho[b];
                    l_zw += bin_zw[b];
                    let r_n = n - l_n;
                    if l_n < min_c || r_n < min_c {
                        continue;
                    }
                    let r_zw = s_zw - l_zw;
                    let min_zw = 0.02 * s_zw.abs();
                    if l_zw.abs() <= min_zw || r_zw.abs() <= min_zw {
                        continue;
                    }
                    let r_rho = total_rho - l_rho;
                    let gain = (l_rho * l_rho) / l_n as f64 + (r_rho * r_rho) / r_n as f64
                        - cfg.imbalance_penalty * (1.0 / l_n as f64 + 1.0 / r_n as f64);
                    if gain > best_gain {
                        best_gain = gain;
                        best_var = var;
                        best_val = edges[b];
                        found = true;
                    }
                }
            } else {
                let col = &features.cols[var];
                order.clear();
                order.extend(0..n);
                order.sort_unstable_by(|&a, &b| {
                    col[split_indices[a]].total_cmp(&col[split_indices[b]])
                });
                let mut l_rho = 0.0;
                let mut l_zw = 0.0;
                for i in 0..(n - 1) {
                    let pos_i = order[i];
                    let idx = split_indices[pos_i];
                    l_rho += local_rho[pos_i];
                    l_zw += self.z_cent[idx] * self.w_cent[idx];
                    let l_n = i + 1;
                    let r_n = n - l_n;
                    let xi = col[idx];
                    let xn = col[split_indices[order[i + 1]]];
                    if xi >= xn || l_n < min_c || r_n < min_c {
                        continue;
                    }
                    let r_zw = s_zw - l_zw;
                    let min_zw = 0.02 * s_zw.abs();
                    if l_zw.abs() <= min_zw || r_zw.abs() <= min_zw {
                        continue;
                    }
                    let r_rho = total_rho - l_rho;
                    let gain = (l_rho * l_rho) / l_n as f64 + (r_rho * r_rho) / r_n as f64
                        - cfg.imbalance_penalty * (1.0 / l_n as f64 + 1.0 / r_n as f64);
                    if gain > best_gain {
                        best_gain = gain;
                        best_var = var;
                        best_val = 0.5 * (xi + xn);
                        found = true;
                    }
                }
            }
        }
        if found {
            Some((best_var, best_val, best_gain))
        } else {
            None
        }
    }

    fn is_honest_leaf_valid(&self, honest_indices: &[usize]) -> bool {
        if honest_indices.len() < 2 {
            return false;
        }
        let first_z = self.z_cent[honest_indices[0]];
        honest_indices
            .iter()
            .any(|&i| (self.z_cent[i] - first_z).abs() > 1e-12)
    }

    fn leaf_means(&self, honest_indices: &[usize]) -> [f64; 5] {
        if honest_indices.is_empty() {
            return [0.0; 5];
        }
        let inv = 1.0 / honest_indices.len() as f64;
        let mut sz = 0.0;
        let mut sw = 0.0;
        let mut sy = 0.0;
        let mut szy = 0.0;
        let mut szw = 0.0;
        for &i in honest_indices {
            let z = self.z_cent[i];
            let w = self.w_cent[i];
            let y = self.y_cent[i];
            sz += z;
            sw += w;
            sy += y;
            szy += z * y;
            szw += z * w;
        }
        [sz * inv, sw * inv, sy * inv, szy * inv, szw * inv]
    }
}

/// Fitted Honest Instrumental Forest for conditional local average treatment effects (CLATE).
#[derive(Debug, Clone)]
pub struct InstrumentalForest {
    /// Fitted trees.
    pub trees: Vec<Tree>,
    /// Centered outcomes `Y - Y_hat`.
    pub y_cent: Vec<f64>,
    /// Centered endogenous treatments `W - W_hat`.
    pub w_cent: Vec<f64>,
    /// Centered instruments `Z - Z_hat`.
    pub z_cent: Vec<f64>,
    /// Out-of-bag CLATE predictions.
    pub oob_predictions: Vec<f64>,
    /// Number of observations.
    pub n_obs: usize,
    /// Number of covariates.
    pub n_features: usize,
    /// Configuration.
    pub config: ForestConfig,
    /// Optional cluster index.
    pub clusters: Option<ClusterIndex>,
}

impl InstrumentalForest {
    /// Fits an Honest Instrumental Forest on `(x, y, w, z)`.
    pub fn fit(
        x: &[Vec<f64>],
        y: &[f64],
        w: &[f64],
        z: &[f64],
        reduced_form_weight: f64,
        cfg: ForestConfig,
        clusters: Option<&[i64]>,
    ) -> Result<Self> {
        let features = FeatureStore::from_rows(x, cfg.max_bins)?;
        cfg.validate(features.n_obs, features.n_features)?;
        if y.len() != features.n_obs || w.len() != features.n_obs || z.len() != features.n_obs {
            return Err(CausalForestError::DimensionMismatch(
                "y, w, and z lengths must match X rows".to_string(),
            ));
        }
        let cluster_idx = match clusters {
            Some(c) => Some(ClusterIndex::from_ids(c, features.n_obs)?),
            None => None,
        };

        let mut nuis_cfg = cfg.clone();
        nuis_cfg.n_trees = (cfg.n_trees / 2).clamp(50, 200);
        nuis_cfg.ci_group_size = 1;
        nuis_cfg.honesty = true;

        if !(0.0..=1.0).contains(&reduced_form_weight)
            || z.iter().chain(w).chain(y).any(|v| !v.is_finite())
            || z.iter().all(|v| *v == z[0])
            || w.iter().all(|v| *v == w[0])
        {
            return Err(CausalForestError::InvalidInput(
                "check IV inputs, variation and reduced-form weight".into(),
            ));
        }
        let mut c1 = nuis_cfg.clone();
        c1.seed = cfg.seed.wrapping_add(11);
        let rf_y = RegressionForest::fit(x, y, c1, clusters)?;

        let mut c2 = nuis_cfg.clone();
        c2.seed = cfg.seed.wrapping_add(22);
        let rf_w = RegressionForest::fit(x, w, c2, clusters)?;

        let mut c3 = nuis_cfg;
        c3.seed = cfg.seed.wrapping_add(33);
        let rf_z = RegressionForest::fit(x, z, c3, clusters)?;

        let (my, mw, mz) = (mean(y), mean(w), mean(z));
        let mut y_cent = Vec::with_capacity(features.n_obs);
        let mut w_cent = Vec::with_capacity(features.n_obs);
        let mut z_cent = Vec::with_capacity(features.n_obs);
        for i in 0..features.n_obs {
            let yh = if rf_y.oob_predictions[i].is_finite() {
                rf_y.oob_predictions[i]
            } else {
                my
            };
            let wh = if rf_w.oob_predictions[i].is_finite() {
                rf_w.oob_predictions[i]
            } else {
                mw
            };
            let zh = if rf_z.oob_predictions[i].is_finite() {
                rf_z.oob_predictions[i]
            } else {
                mz
            };
            y_cent.push(y[i] - yh);
            w_cent.push(w[i] - wh);
            z_cent.push(z[i] - zh);
        }

        let zw_total: f64 = z_cent.iter().zip(w_cent.iter()).map(|(a, b)| a * b).sum();
        if zw_total.abs() <= 1e-10 {
            return Err(CausalForestError::InvalidInput(
                "weak or zero first-stage correlation between Z and W given X".to_string(),
            ));
        }

        let plans = build_sampling_plans(features.n_obs, &cfg, cluster_idx.as_ref());
        let criterion = InstrumentalSplit {
            y_cent: &y_cent,
            w_cent: &w_cent,
            z_cent: &z_cent,
            reduced_form_weight,
        };
        let trees = build_forest_trees(&features, &criterion, &plans, &cfg);

        let mut model = Self {
            trees,
            y_cent,
            w_cent,
            z_cent,
            oob_predictions: Vec::new(),
            n_obs: features.n_obs,
            n_features: features.n_features,
            config: cfg,
            clusters: cluster_idx,
        };
        model.oob_predictions = model.evaluate(x, true, false).predictions;
        Ok(model)
    }

    /// Predicts CLATE `tau(x)` and optional BLB / IJ SEs on `x_test`.
    pub fn predict(
        &self,
        x_test: &[Vec<f64>],
        estimate_variance: bool,
    ) -> Result<ForestPrediction> {
        if x_test.is_empty() {
            return Err(CausalForestError::InvalidInput(
                "x_test must not be empty".to_string(),
            ));
        }
        for (i, row) in x_test.iter().enumerate() {
            if row.len() != self.n_features || row.iter().any(|v| !v.is_finite()) {
                return Err(CausalForestError::InvalidInput(format!(
                    "invalid IV prediction row {i}"
                )));
            }
        }
        Ok(self.evaluate(x_test, false, estimate_variance))
    }

    fn evaluate(&self, rows: &[Vec<f64>], oob: bool, estimate_variance: bool) -> ForestPrediction {
        let n = rows.len();
        let mut predictions = vec![0.; n];
        let mut variance = vec![f64::NAN; n];
        let chunk = n.div_ceil(self.config.effective_threads()).max(32);
        std::thread::scope(|scope| {
            for (block, (p, v)) in predictions
                .chunks_mut(chunk)
                .zip(variance.chunks_mut(chunk))
                .enumerate()
            {
                scope.spawn(move || {
                    let mut leaves = Vec::new();
                    let mut theta = Vec::new();
                    let mut gids = Vec::new();
                    for (offset, (est, var)) in p.iter_mut().zip(v).enumerate() {
                        let i = block * chunk + offset;
                        (*est, *var) = eval_iv_row(
                            self,
                            &rows[i],
                            oob.then_some(i),
                            estimate_variance,
                            &mut leaves,
                            &mut theta,
                            &mut gids,
                        );
                    }
                });
            }
        });
        let std_errors = variance.iter().map(|v| v.sqrt()).collect();
        ForestPrediction {
            predictions,
            variance,
            std_errors,
        }
    }

    /// Global residual IV ratio with score SE. A LATE interpretation needs IV assumptions.
    pub fn average_late(&self) -> Result<AteEstimate> {
        let n = self.n_obs;
        let num: f64 = self
            .z_cent
            .iter()
            .zip(self.y_cent.iter())
            .map(|(z, y)| z * y)
            .sum();
        let den: f64 = self
            .z_cent
            .iter()
            .zip(self.w_cent.iter())
            .map(|(z, w)| z * w)
            .sum();
        if den.abs() <= 1e-12 {
            return Err(CausalForestError::SingularMatrix(
                "zero first-stage denominator in average_late".to_string(),
            ));
        }
        let est = num / den;
        let mean_den = den / n as f64;
        let mut dr_scores = Vec::with_capacity(n);
        let mut psi = Vec::with_capacity(n);
        for i in 0..n {
            let s = self.z_cent[i] * (self.y_cent[i] - est * self.w_cent[i]) / mean_den;
            psi.push(s);
            dr_scores.push(est + s);
        }
        let se = influence_std_error(&psi, self.clusters.as_ref());
        let z = if se > 1e-15 { est / se } else { 0.0 };
        Ok(AteEstimate {
            estimate: est,
            std_error: se,
            z_stat: z,
            p_value: two_sided_normal_p(z),
            dr_scores,
        })
    }
}

fn eval_iv_row(
    model: &InstrumentalForest,
    row: &[f64],
    oob_obs: Option<usize>,
    estimate_variance: bool,
    leaves: &mut Vec<[f64; 5]>,
    theta_b: &mut Vec<f64>,
    gids: &mut Vec<usize>,
) -> (f64, f64) {
    leaves.clear();
    theta_b.clear();
    gids.clear();
    let trees = &model.trees;
    let mut sum_mz = 0.0;
    let mut sum_mw = 0.0;
    let mut sum_my = 0.0;
    let mut sum_mzy = 0.0;
    let mut sum_mzw = 0.0;
    let mut used = 0usize;

    for tree in trees {
        if let Some(obs) = oob_obs {
            if !tree.is_oob(obs) {
                continue;
            }
        }
        let leaf = &tree.nodes[tree.find_leaf(row)];
        if leaf.sample_len == 0 {
            continue;
        }
        let lm = leaf.leaf_means;
        if estimate_variance {
            leaves.push(lm);
            gids.push(tree.group_id);
        }
        sum_mz += lm[0];
        sum_mw += lm[1];
        sum_my += lm[2];
        sum_mzy += lm[3];
        sum_mzw += lm[4];
        used += 1;
    }
    if used == 0 {
        return (f64::NAN, f64::NAN);
    }
    let inv_u = 1.0 / used as f64;
    let mz = sum_mz * inv_u;
    let mw = sum_mw * inv_u;
    let my = sum_my * inv_u;
    let num = sum_mzy * inv_u - mz * my;
    let den = sum_mzw * inv_u - mz * mw;
    let tau = if den.abs() > 1e-10 {
        num / den
    } else {
        f64::NAN
    };
    if !estimate_variance || den.abs() <= 1e-10 {
        return (tau, f64::NAN);
    }

    for &[lz, lw, ly, lzy, lzw] in leaves.iter() {
        let grad = (lzy - mz * ly - my * lz + mz * my) - tau * (lzw - mz * lw - mw * lz + mz * mw);
        theta_b.push(tau + grad / den);
    }
    let (_, blb_v) = blb_group_variance(theta_b, gids, model.config.ci_group_size);
    let var = if blb_v.is_finite() {
        blb_v
    } else if oob_obs.is_none() {
        infinitesimal_jackknife_variance(theta_b, trees, model.n_obs, model.clusters.as_ref())
    } else {
        f64::NAN
    };
    (tau, var)
}

// ============================================================================
// 4. Causal Survival Forest (Cui-Kosorok-Sverdrup-Wager-Zhu 2023)
// ============================================================================

/// Target estimand for [`CausalSurvivalForest`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CausalSurvivalTarget {
    /// Restricted Mean Survival Time difference `E[min(T(1), h) - min(T(0), h) | X = x]`.
    RestrictedMeanSurvivalTime {
        /// Restriction time horizon `h > 0`.
        horizon: f64,
    },
    /// Survival probability difference `P(T(1) > h | X = x) - P(T(0) > h | X = x)`.
    SurvivalProbability {
        /// Target time horizon `h > 0`.
        horizon: f64,
    },
}

/// Fitted Doubly-Robust Causal Survival Forest under right censoring (Cui et al. 2023).
#[derive(Debug, Clone)]
pub struct CausalSurvivalForest {
    /// Underlying orthogonalized [`CausalForest`] trained on DR IPCW/martingale pseudo-outcomes.
    pub causal_forest: CausalForest,
    /// Target estimand (`RMST` or `SurvivalProbability`).
    pub target: CausalSurvivalTarget,
    /// Doubly-robust IPCW-augmented observed target outcomes (`n_obs`).
    pub dr_y: Vec<f64>,
}

impl CausalSurvivalForest {
    /// Fits a [`CausalSurvivalForest`] on `(x, time, status, w)` using Cui et al. (2023) DR scores.
    pub fn fit(
        x: &[Vec<f64>],
        time: &[f64],
        status: &[u8],
        w: &[f64],
        target: CausalSurvivalTarget,
        cfg: ForestConfig,
        clusters: Option<&[i64]>,
    ) -> Result<Self> {
        let n = x.len();
        if n < 10 || time.len() != n || status.len() != n || w.len() != n {
            return Err(CausalForestError::InvalidInput(
                "invalid dimensions or insufficient observations for CausalSurvivalForest"
                    .to_string(),
            ));
        }
        let horizon = match target {
            CausalSurvivalTarget::RestrictedMeanSurvivalTime { horizon }
            | CausalSurvivalTarget::SurvivalProbability { horizon } => horizon,
        };
        if !horizon.is_finite() || horizon <= 0.0 {
            return Err(CausalForestError::InvalidInput(
                "horizon must be positive".to_string(),
            ));
        }

        // 1. Propensity e_hat(X)
        let mut p_cfg = cfg.clone();
        p_cfg.n_trees = (cfg.n_trees / 2).clamp(50, 200);
        p_cfg.ci_group_size = 1;
        p_cfg.seed = cfg.seed.wrapping_add(701);
        let rf_w = RegressionForest::fit(x, w, p_cfg.clone(), clusters)?;
        let mw = mean(w);
        let e_hat: Vec<f64> = rf_w
            .oob_predictions
            .into_iter()
            .map(|v| if v.is_finite() { v } else { mw }.clamp(0.02, 0.98))
            .collect();

        // 2. Separate Survival forests S(t | X, W=0) and S(t | X, W=1), plus Censoring forest S_C(t | X, W)
        let mut x0 = Vec::new();
        let mut t0 = Vec::new();
        let mut s0_ev = Vec::new();
        let mut x1 = Vec::new();
        let mut t1 = Vec::new();
        let mut s1_ev = Vec::new();
        let mut xw = Vec::with_capacity(n);
        for i in 0..n {
            let mut r = x[i].clone();
            r.push(w[i]);
            xw.push(r);
            if w[i] < 0.5 {
                x0.push(x[i].clone());
                t0.push(time[i]);
                s0_ev.push(status[i]);
            } else {
                x1.push(x[i].clone());
                t1.push(time[i]);
                s1_ev.push(status[i]);
            }
        }
        if x0.len() < 4 || x1.len() < 4 {
            return Err(CausalForestError::InvalidInput(
                "insufficient treated or control observations for CausalSurvivalForest".to_string(),
            ));
        }

        let mut s0_cfg = p_cfg.clone();
        s0_cfg.seed = cfg.seed.wrapping_add(702);
        let sf0 = SurvivalForest::fit(&x0, &t0, &s0_ev, SurvivalSplitRule::LogRank, s0_cfg)?;

        let mut s1_cfg = p_cfg.clone();
        s1_cfg.seed = cfg.seed.wrapping_add(704);
        let sf1 = SurvivalForest::fit(&x1, &t1, &s1_ev, SurvivalSplitRule::LogRank, s1_cfg)?;

        let cens_status: Vec<u8> = status.iter().map(|&s| if s == 0 { 1 } else { 0 }).collect();
        let has_cens = cens_status.contains(&1);
        let sf_cens = if has_cens {
            let mut c_cfg = p_cfg;
            c_cfg.seed = cfg.seed.wrapping_add(703);
            Some(SurvivalForest::fit(
                &xw,
                time,
                &cens_status,
                SurvivalSplitRule::LogRank,
                c_cfg,
            )?)
        } else {
            None
        };

        // 3. Construct Cui et al. (2023) IPCW + censoring-martingale augmented outcome Y_i^DR
        let mut dr_y = Vec::with_capacity(n);
        let mut q0_vec = Vec::with_capacity(n);
        let mut q1_vec = Vec::with_capacity(n);
        let mut pos0 = 0usize;
        let mut pos1 = 0usize;

        for i in 0..n {
            let oob0 = if w[i] < 0.5 {
                let p = pos0;
                pos0 += 1;
                Some(p)
            } else {
                None
            };
            let oob1 = if w[i] >= 0.5 {
                let p = pos1;
                pos1 += 1;
                Some(p)
            } else {
                None
            };
            let w0 = compute_forest_weights(&sf0.trees, &x[i], oob0);
            let w1 = compute_forest_weights(&sf1.trees, &x[i], oob1);
            let (s0, _) = weighted_km_na(&w0, &t0, &s0_ev, &sf0.event_times);
            let (s1, _) = weighted_km_na(&w1, &t1, &s1_ev, &sf1.event_times);

            let q0 = conditional_target_expectation(target, &sf0.event_times, &s0, 0.0, horizon);
            let q1 = conditional_target_expectation(target, &sf1.event_times, &s1, 0.0, horizon);
            q0_vec.push(q0);
            q1_vec.push(q1);

            let (obs_grid, s_obs) = if w[i] >= 0.5 {
                (&sf1.event_times, &s1)
            } else {
                (&sf0.event_times, &s0)
            };
            let t_cap = time[i].min(horizon);
            let eff_event = status[i] == 1 || time[i] >= horizon;
            let y_obs = match target {
                CausalSurvivalTarget::RestrictedMeanSurvivalTime { .. } => t_cap,
                CausalSurvivalTarget::SurvivalProbability { .. } => {
                    if time[i] > horizon {
                        1.0
                    } else {
                        0.0
                    }
                }
            };

            let y_aug = if let Some(ref sfc) = sf_cens {
                let row_obs = &xw[i];
                let wc = compute_forest_weights(&sfc.trees, row_obs, Some(i));
                let c_grid = &sfc.event_times;
                let (sc, hc) = weighted_km_na(&wc, time, &cens_status, c_grid);
                let sc_at_t = eval_step_surv(c_grid, &sc, t_cap).max(0.05);

                let mut mg_int = 0.0;
                let mut prev_h = 0.0;
                for (k, &uk) in c_grid.iter().enumerate() {
                    if uk > t_cap {
                        break;
                    }
                    let dh = hc[k] - prev_h;
                    prev_h = hc[k];
                    let q_u = conditional_target_expectation(target, obs_grid, s_obs, uk, horizon);
                    let sc_u = sc[k].max(0.05);
                    let d_nc = if status[i] == 0 && (time[i] - uk).abs() <= 1e-12 {
                        1.0
                    } else {
                        0.0
                    };
                    let d_mc = d_nc - dh;
                    mg_int += (q_u / sc_u) * d_mc;
                }
                let term1 = if eff_event { y_obs / sc_at_t } else { 0.0 };
                term1 + mg_int
            } else {
                y_obs
            };
            dr_y.push(y_aug);
        }

        // Marginal nuisance m_hat(X) = e_hat * Q_1 + (1 - e_hat) * Q_0
        let y_hat: Vec<f64> = (0..n)
            .map(|i| e_hat[i] * q1_vec[i] + (1.0 - e_hat[i]) * q0_vec[i])
            .collect();

        let opts = CausalForestOptions {
            forest: cfg,
            stabilize_splits: true,
            y_hat: Some(y_hat),
            w_hat: Some(e_hat),
            nuisance_trees: 0,
        };
        let causal_forest = CausalForest::fit(x, &dr_y, w, opts, clusters)?;

        Ok(Self {
            causal_forest,
            target,
            dr_y,
        })
    }

    /// Predicts survival CATE `tau(x)` (RMST difference or Survival Prob difference) + SEs.
    pub fn predict(
        &self,
        x_test: &[Vec<f64>],
        estimate_variance: bool,
    ) -> Result<ForestPrediction> {
        self.causal_forest.predict(x_test, estimate_variance)
    }

    /// Computes doubly-robust average survival treatment effect (`ATE`, `ATT`, `ATO`).
    pub fn average_treatment_effect(&self, target: TargetSample) -> Result<AteEstimate> {
        self.causal_forest.average_treatment_effect(target)
    }
}

fn eval_step_surv(grid: &[f64], surv: &[f64], t: f64) -> f64 {
    if grid.is_empty() || t < grid[0] {
        return 1.0;
    }
    let idx = grid.partition_point(|&g| g <= t).saturating_sub(1);
    surv[idx]
}

fn conditional_target_expectation(
    target: CausalSurvivalTarget,
    grid: &[f64],
    surv: &[f64],
    t_start: f64,
    horizon: f64,
) -> f64 {
    if t_start >= horizon {
        return match target {
            CausalSurvivalTarget::RestrictedMeanSurvivalTime { .. } => horizon,
            CausalSurvivalTarget::SurvivalProbability { .. } => 1.0,
        };
    }
    let s_t = eval_step_surv(grid, surv, t_start).max(1e-6);
    match target {
        CausalSurvivalTarget::SurvivalProbability { .. } => {
            let s_h = eval_step_surv(grid, surv, horizon);
            (s_h / s_t).clamp(0.0, 1.0)
        }
        CausalSurvivalTarget::RestrictedMeanSurvivalTime { .. } => {
            // t_start + int_{t_start}^{horizon} (S(u) / S(t_start)) du
            let mut area = 0.0;
            let mut prev = t_start;
            for (&u, &su) in grid.iter().zip(surv.iter()) {
                if u <= t_start {
                    continue;
                }
                if u >= horizon {
                    break;
                }
                let s_prev = eval_step_surv(grid, surv, prev);
                area += (u - prev) * (s_prev / s_t).clamp(0.0, 1.0);
                let _ = su;
                prev = u;
            }
            let s_last = eval_step_surv(grid, surv, prev);
            area += (horizon - prev) * (s_last / s_t).clamp(0.0, 1.0);
            t_start + area
        }
    }
}

// ============================================================================
// 5. Local Linear Forest (Friedberg, Tibshirani, Athey & Wager 2020)
// ============================================================================

/// Fitted Local Linear Forest combining GRF weights `alpha_i(x)` with ridge local linear slopes.
#[derive(Debug, Clone)]
pub struct LocalLinearForest {
    /// Underlying honest Regression Forest supplying adaptive kernel weights `alpha_i(x)`.
    pub base_forest: RegressionForest,
    /// Training feature matrix (`n_obs x n_features`).
    pub x_train: Vec<Vec<f64>>,
    /// Covariate indices included in local linear correction.
    pub linear_vars: Vec<usize>,
    /// Selected or tuned ridge penalty `lambda`.
    pub lambda: f64,
}

impl LocalLinearForest {
    /// Fits a Local Linear Forest, optionally tuning `lambda` via OOB MSE over `lambda_grid`.
    pub fn fit(
        x: &[Vec<f64>],
        y: &[f64],
        linear_correction_variables: Option<&[usize]>,
        lambda: Option<f64>,
        cfg: ForestConfig,
        clusters: Option<&[i64]>,
    ) -> Result<Self> {
        let base_forest = RegressionForest::fit(x, y, cfg, clusters)?;
        let p = base_forest.n_features;
        let linear_vars: Vec<usize> = match linear_correction_variables {
            Some(vars) => {
                if vars.is_empty() || vars.iter().any(|&v| v >= p) {
                    return Err(CausalForestError::InvalidInput(
                        "invalid linear_correction_variables".to_string(),
                    ));
                }
                vars.to_vec()
            }
            None => (0..p).collect(),
        };

        let chosen_lambda = match lambda {
            Some(lam) => {
                if !lam.is_finite() || lam < 0.0 {
                    return Err(CausalForestError::InvalidInput(
                        "ll_lambda must be non-negative".to_string(),
                    ));
                }
                lam
            }
            None => {
                // OOB cross-validation over Friedberg et al. (2020) ridge grid
                let grid = [0.01, 0.1, 0.5, 1.0, 5.0, 20.0];
                let mut best_lam = 0.1;
                let mut best_mse = f64::INFINITY;
                let step = (base_forest.n_obs / 200).max(1);
                for &lam in &grid {
                    let mut sse = 0.0;
                    let mut cnt = 0usize;
                    for i in (0..base_forest.n_obs).step_by(step) {
                        let w = compute_forest_weights(&base_forest.trees, &x[i], Some(i));
                        if w.is_empty() {
                            continue;
                        }
                        if let Ok(pred) = solve_local_linear(&x[i], &w, x, y, &linear_vars, lam) {
                            let e = y[i] - pred;
                            sse += e * e;
                            cnt += 1;
                        }
                    }
                    if cnt > 0 {
                        let mse = sse / cnt as f64;
                        if mse < best_mse {
                            best_mse = mse;
                            best_lam = lam;
                        }
                    }
                }
                best_lam
            }
        };

        Ok(Self {
            base_forest,
            x_train: x.to_vec(),
            linear_vars,
            lambda: chosen_lambda,
        })
    }

    /// Predicts local linear estimates `mu_hat(x)` and optional BLB/IJ variance on `x_test`.
    pub fn predict(
        &self,
        x_test: &[Vec<f64>],
        estimate_variance: bool,
    ) -> Result<ForestPrediction> {
        if x_test.is_empty() {
            return Err(CausalForestError::InvalidInput(
                "x_test must not be empty".to_string(),
            ));
        }
        let mut predictions = Vec::with_capacity(x_test.len());
        let mut variance = Vec::with_capacity(x_test.len());
        let mut std_errors = Vec::with_capacity(x_test.len());

        for (r, row) in x_test.iter().enumerate() {
            if row.len() != self.base_forest.n_features {
                return Err(CausalForestError::DimensionMismatch(format!(
                    "x_test row {r} len != {}",
                    self.base_forest.n_features
                )));
            }
            let weights = compute_forest_weights(&self.base_forest.trees, row, None);
            let pred = solve_local_linear(
                row,
                &weights,
                &self.x_train,
                &self.base_forest.y_train,
                &self.linear_vars,
                self.lambda,
            )?;
            predictions.push(pred);

            if estimate_variance && self.base_forest.config.ci_group_size >= 2 {
                // Local-linear BLB variance via leaf residual perturbation around local linear fit
                let mut tree_preds = Vec::with_capacity(self.base_forest.trees.len());
                let mut gids = Vec::with_capacity(self.base_forest.trees.len());
                for tree in &self.base_forest.trees {
                    let leaf = tree.leaf_sample_slice(row);
                    if !leaf.is_empty() {
                        let w_leaf: Vec<(usize, f64)> = leaf
                            .iter()
                            .map(|&idx| (idx, 1.0 / leaf.len() as f64))
                            .collect();
                        let lp = solve_local_linear(
                            row,
                            &w_leaf,
                            &self.x_train,
                            &self.base_forest.y_train,
                            &self.linear_vars,
                            self.lambda.max(1.0),
                        )
                        .unwrap_or(pred);
                        tree_preds.push(lp);
                        gids.push(tree.group_id);
                    }
                }
                let (_, v) =
                    blb_group_variance(&tree_preds, &gids, self.base_forest.config.ci_group_size);
                variance.push(v);
                std_errors.push(if v.is_finite() {
                    v.max(0.0).sqrt()
                } else {
                    f64::NAN
                });
            } else {
                variance.push(f64::NAN);
                std_errors.push(f64::NAN);
            }
        }

        Ok(ForestPrediction {
            predictions,
            variance,
            std_errors,
        })
    }
}

fn solve_local_linear(
    x_target: &[f64],
    weights: &[(usize, f64)],
    x_train: &[Vec<f64>],
    y_train: &[f64],
    linear_vars: &[usize],
    lambda: f64,
) -> Result<f64> {
    if weights.is_empty() {
        return Ok(mean(y_train));
    }
    let m = weights.len();
    let k = linear_vars.len() + 1;
    let mut design = Vec::with_capacity(m * k);
    let mut y_sub = Vec::with_capacity(m);
    let mut w_sub = Vec::with_capacity(m);
    for &(idx, alpha) in weights {
        design.push(1.0);
        for &v in linear_vars {
            design.push(x_train[idx][v] - x_target[v]);
        }
        y_sub.push(y_train[idx]);
        w_sub.push(alpha);
    }
    let x_mat = Mat::from_vec(m, k, design)?;
    let beta = weighted_ridge(&x_mat, &y_sub, Some(&w_sub), lambda, false)?;
    Ok(beta[0])
}
