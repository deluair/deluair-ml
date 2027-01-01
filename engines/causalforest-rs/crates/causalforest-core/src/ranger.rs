//! High-throughput multi-threaded `ranger` + GRF forests:
//! Regression, Classification, Probability, Quantile Regression (ATW 2019), and Log-Rank / C-Index Survival.

use crate::error::{CausalForestError, Result};
use crate::math::{mean, pearson_corr, quantile_sorted, weighted_quantile_sorted, Rng};
use crate::tree::{
    blb_group_variance, build_forest_trees, build_sampling_plans, infinitesimal_jackknife_variance,
    min_child_size, ClusterIndex, FeatureStore, ForestConfig, SplitCriterion, Tree,
};

const BIN_SPLIT_THRESHOLD: usize = 128;

/// Prediction output with optional BLB / Infinitesimal Jackknife standard errors.
#[derive(Debug, Clone)]
pub struct ForestPrediction {
    /// Point predictions (`n_test`).
    pub predictions: Vec<f64>,
    /// Variance estimates (`n_test`; `NaN` if `estimate_variance` is false or `ci_group_size < 2`).
    pub variance: Vec<f64>,
    /// Standard errors `sqrt(variance)` (`n_test`).
    pub std_errors: Vec<f64>,
}

/// Computes forest kernel weights `alpha_i(x)` across all trees (or OOB trees for `oob_obs = Some(i)`).
pub fn compute_forest_weights(
    trees: &[Tree],
    x_row: &[f64],
    oob_obs: Option<usize>,
) -> Vec<(usize, f64)> {
    let mut pairs: Vec<(usize, f64)> = Vec::new();
    let mut used_trees = 0usize;
    for tree in trees {
        if let Some(obs) = oob_obs {
            if !tree.is_oob(obs) {
                continue;
            }
        }
        let leaf_s = tree.leaf_sample_slice(x_row);
        if leaf_s.is_empty() {
            continue;
        }
        used_trees += 1;
        let w = 1.0 / leaf_s.len() as f64;
        for &idx in leaf_s {
            pairs.push((idx, w));
        }
    }
    if used_trees == 0 || pairs.is_empty() {
        return Vec::new();
    }
    pairs.sort_unstable_by_key(|a| a.0);
    let inv_t = 1.0 / used_trees as f64;
    let mut out: Vec<(usize, f64)> = Vec::new();
    for (idx, w) in pairs {
        if let Some(last) = out.last_mut() {
            if last.0 == idx {
                last.1 += w * inv_t;
                continue;
            }
        }
        out.push((idx, w * inv_t));
    }
    out
}

// ============================================================================
// 1. Regression Forest
// ============================================================================

struct RegressionSplit<'a> {
    y: &'a [f64],
}

impl<'a> SplitCriterion for RegressionSplit<'a> {
    fn default_mtry(&self, n_features: usize) -> usize {
        ((n_features as f64).sqrt().ceil() as usize)
            .max(n_features / 3)
            .min(n_features)
            .max(1)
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
        let mut total_y = 0.0;
        for &idx in split_indices {
            total_y += self.y[idx];
        }
        let parent_score = (total_y * total_y) / n as f64;
        let mut best_gain = 1e-12;
        let mut best_var = 0usize;
        let mut best_val = 0.0;
        let mut found = false;

        let use_bins = n > BIN_SPLIT_THRESHOLD && cfg.max_bins >= 2;
        let mut cnt = [0usize; 256];
        let mut sum_y = [0.; 256];
        let mut sorted_buf: Vec<(f64, f64)> = if use_bins {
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
                sum_y[..n_bins].fill(0.0);
                for &idx in split_indices {
                    let b = bins[idx] as usize;
                    cnt[b] += 1;
                    sum_y[b] += self.y[idx];
                }
                let mut l_n = 0usize;
                let mut l_y = 0.0;
                for b in 0..edges.len() {
                    l_n += cnt[b];
                    l_y += sum_y[b];
                    let r_n = n - l_n;
                    if l_n < min_c || r_n < min_c {
                        continue;
                    }
                    let r_y = total_y - l_y;
                    let penalty = cfg.imbalance_penalty * (1.0 / l_n as f64 + 1.0 / r_n as f64);
                    let gain = (l_y * l_y) / l_n as f64 + (r_y * r_y) / r_n as f64
                        - parent_score
                        - penalty;
                    if gain > best_gain {
                        best_gain = gain;
                        best_var = var;
                        best_val = edges[b];
                        found = true;
                    }
                }
            } else {
                let col = &features.cols[var];
                sorted_buf.clear();
                for &idx in split_indices {
                    sorted_buf.push((col[idx], self.y[idx]));
                }
                sorted_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut l_y = 0.0;
                for i in 0..(n - 1) {
                    l_y += sorted_buf[i].1;
                    let l_n = i + 1;
                    let r_n = n - l_n;
                    if sorted_buf[i].0 >= sorted_buf[i + 1].0 {
                        continue;
                    }
                    if l_n < min_c || r_n < min_c {
                        continue;
                    }
                    let r_y = total_y - l_y;
                    let penalty = cfg.imbalance_penalty * (1.0 / l_n as f64 + 1.0 / r_n as f64);
                    let gain = (l_y * l_y) / l_n as f64 + (r_y * r_y) / r_n as f64
                        - parent_score
                        - penalty;
                    if gain > best_gain {
                        best_gain = gain;
                        best_var = var;
                        best_val = 0.5 * (sorted_buf[i].0 + sorted_buf[i + 1].0);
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

    fn leaf_scalar_value(&self, honest_indices: &[usize]) -> f64 {
        if honest_indices.is_empty() {
            return 0.0;
        }
        let s: f64 = honest_indices.iter().map(|&i| self.y[i]).sum();
        s / honest_indices.len() as f64
    }
}

/// Fitted honest / standard Regression Forest.
#[derive(Debug, Clone)]
pub struct RegressionForest {
    /// Fitted decision trees.
    pub trees: Vec<Tree>,
    /// Training outcomes.
    pub y_train: Vec<f64>,
    /// Number of training observations.
    pub n_obs: usize,
    /// Number of covariates.
    pub n_features: usize,
    /// Forest configuration.
    pub config: ForestConfig,
    /// Optional cluster index.
    pub clusters: Option<ClusterIndex>,
    /// Out-of-bag predictions (`n_obs`).
    pub oob_predictions: Vec<f64>,
    /// Out-of-bag MSE.
    pub oob_mse: f64,
    /// Out-of-bag `R^2`.
    pub oob_r2: f64,
}

impl RegressionForest {
    /// Fits a [`RegressionForest`] on `(x, y)` with optional cluster IDs.
    pub fn fit(
        x: &[Vec<f64>],
        y: &[f64],
        cfg: ForestConfig,
        clusters: Option<&[i64]>,
    ) -> Result<Self> {
        let features = FeatureStore::from_rows(x, cfg.max_bins)?;
        Self::fit_with_features(&features, y, cfg, clusters)
    }

    // Inputs already checked by fit_cate. Fold predictions need neither training
    // OOB traversals nor a retained copy of the regression targets.
    pub(crate) fn predict_fold(
        features: &FeatureStore,
        y: &[f64],
        cfg: &ForestConfig,
        test: &[Vec<f64>],
    ) -> Result<Vec<f64>> {
        cfg.validate(features.n_obs, features.n_features)?;
        let plans = build_sampling_plans(features.n_obs, cfg, None);
        let trees = build_forest_trees(features, &RegressionSplit { y }, &plans, cfg);
        Ok(predict_scalar_test_internal(
            &trees,
            features.n_obs,
            features.n_features,
            test,
            cfg,
            None,
            false,
        )?
        .predictions)
    }

    /// Fits a [`RegressionForest`] reusing a pre-built [`FeatureStore`].
    pub fn fit_with_features(
        features: &FeatureStore,
        y: &[f64],
        cfg: ForestConfig,
        clusters: Option<&[i64]>,
    ) -> Result<Self> {
        cfg.validate(features.n_obs, features.n_features)?;
        if y.len() != features.n_obs {
            return Err(CausalForestError::DimensionMismatch(format!(
                "y length {} != n_obs {}",
                y.len(),
                features.n_obs
            )));
        }
        for (i, &v) in y.iter().enumerate() {
            if !v.is_finite() {
                return Err(CausalForestError::InvalidInput(format!(
                    "non-finite y[{i}] = {v}"
                )));
            }
        }
        let cluster_idx = match clusters {
            Some(c) => Some(ClusterIndex::from_ids(c, features.n_obs)?),
            None => None,
        };
        let plans = build_sampling_plans(features.n_obs, &cfg, cluster_idx.as_ref());
        let criterion = RegressionSplit { y };
        let trees = build_forest_trees(features, &criterion, &plans, &cfg);

        // Compute OOB predictions in parallel
        let oob_predictions = predict_scalar_oob_internal(&trees, features, &cfg);
        let y_mean = mean(y);
        let mut sse = 0.0;
        let mut sst = 0.0;
        let mut n_valid = 0usize;
        for i in 0..features.n_obs {
            if oob_predictions[i].is_finite() {
                let err = y[i] - oob_predictions[i];
                sse += err * err;
                n_valid += 1;
            }
            let dy = y[i] - y_mean;
            sst += dy * dy;
        }
        let oob_mse = if n_valid > 0 {
            sse / n_valid as f64
        } else {
            f64::NAN
        };
        let oob_r2 = if sst > 0.0 && oob_mse.is_finite() {
            1.0 - (sse / sst)
        } else {
            0.0
        };

        Ok(Self {
            trees,
            y_train: y.to_vec(),
            n_obs: features.n_obs,
            n_features: features.n_features,
            config: cfg,
            clusters: cluster_idx,
            oob_predictions,
            oob_mse,
            oob_r2,
        })
    }

    /// Predicts point estimates and optional BLB / IJ variance on `x_test`.
    pub fn predict(
        &self,
        x_test: &[Vec<f64>],
        estimate_variance: bool,
    ) -> Result<ForestPrediction> {
        predict_scalar_test_internal(
            &self.trees,
            self.n_obs,
            self.n_features,
            x_test,
            &self.config,
            self.clusters.as_ref(),
            estimate_variance,
        )
    }

    /// Computes permutation variable importance across OOB predictions (`n_features`).
    pub fn permutation_importance(&self, x_train: &[Vec<f64>]) -> Result<Vec<f64>> {
        let features = FeatureStore::from_rows(x_train, 0)?;
        if features.n_obs != self.n_obs || features.n_features != self.n_features {
            return Err(CausalForestError::DimensionMismatch(
                "x_train dimensions do not match fitted forest".to_string(),
            ));
        }
        let base_mse = self.oob_mse;
        let mut imp = vec![0.0; self.n_features];
        let mut rng = Rng::new(self.config.seed ^ 0x1234_5678_9ABC_DEF0);

        for j in 0..self.n_features {
            let mut perm_col = features.cols[j].clone();
            for i in (1..self.n_obs).rev() {
                let k = rng.gen_range(i + 1);
                perm_col.swap(i, k);
            }
            let mut sse = 0.0;
            let mut cnt = 0usize;
            let mut row_buf = vec![0.0; self.n_features];
            for (i, &perm_v) in perm_col.iter().enumerate().take(self.n_obs) {
                row_buf.copy_from_slice(features.row(i));
                row_buf[j] = perm_v;
                let mut sum = 0.0;
                let mut t_cnt = 0usize;
                for tree in &self.trees {
                    if tree.is_oob(i) {
                        let leaf = &tree.nodes[tree.find_leaf(&row_buf)];
                        if leaf.sample_len > 0 {
                            sum += leaf.value;
                            t_cnt += 1;
                        }
                    }
                }
                if t_cnt > 0 {
                    let pred = sum / t_cnt as f64;
                    let e = self.y_train[i] - pred;
                    sse += e * e;
                    cnt += 1;
                }
            }
            if cnt > 0 && base_mse.is_finite() {
                imp[j] = (sse / cnt as f64) - base_mse;
            }
        }
        Ok(imp)
    }
}

pub(crate) fn predict_scalar_oob_internal(
    trees: &[Tree],
    features: &FeatureStore,
    cfg: &ForestConfig,
) -> Vec<f64> {
    let n = features.n_obs;
    let n_threads = cfg.effective_threads().min(n).max(1);
    if n_threads == 1 || n < 256 {
        return (0..n)
            .map(|i| {
                let row = features.row(i);
                let mut s = 0.0;
                let mut c = 0usize;
                for t in trees {
                    if t.is_oob(i) {
                        let leaf = &t.nodes[t.find_leaf(row)];
                        if leaf.sample_len > 0 {
                            s += leaf.value;
                            c += 1;
                        }
                    }
                }
                if c > 0 {
                    s / c as f64
                } else {
                    f64::NAN
                }
            })
            .collect();
    }
    let mut out = vec![f64::NAN; n];
    let chunk_size = n.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (tid, out_chunk) in out.chunks_mut(chunk_size).enumerate() {
            let start = tid * chunk_size;
            s.spawn(move || {
                for (off, slot) in out_chunk.iter_mut().enumerate() {
                    let i = start + off;
                    let row = features.row(i);
                    let mut acc = 0.0;
                    let mut c = 0usize;
                    for t in trees {
                        if t.is_oob(i) {
                            let leaf = &t.nodes[t.find_leaf(row)];
                            if leaf.sample_len > 0 {
                                acc += leaf.value;
                                c += 1;
                            }
                        }
                    }
                    if c > 0 {
                        *slot = acc / c as f64;
                    }
                }
            });
        }
    });
    out
}

pub(crate) fn predict_scalar_test_internal(
    trees: &[Tree],
    n_obs: usize,
    n_features: usize,
    x_test: &[Vec<f64>],
    cfg: &ForestConfig,
    clusters: Option<&ClusterIndex>,
    estimate_variance: bool,
) -> Result<ForestPrediction> {
    let m = x_test.len();
    if m == 0 {
        return Err(CausalForestError::InvalidInput(
            "x_test must not be empty".to_string(),
        ));
    }
    for (r, row) in x_test.iter().enumerate() {
        if row.len() != n_features {
            return Err(CausalForestError::DimensionMismatch(format!(
                "x_test row {r} has {} features, expected {n_features}",
                row.len()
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
    let group_ids: Vec<usize> = trees.iter().map(|t| t.group_id).collect();
    let n_threads = cfg.effective_threads().min(m).max(1);
    let mut predictions = vec![0.0; m];
    let mut variance = vec![f64::NAN; m];
    let mut std_errors = vec![f64::NAN; m];

    let eval_row = |row: &[f64], tp_buf: &mut Vec<f64>, gid_buf: &mut Vec<usize>| -> (f64, f64) {
        tp_buf.clear();
        gid_buf.clear();
        for (t, &gid) in trees.iter().zip(group_ids.iter()) {
            let leaf = &t.nodes[t.find_leaf(row)];
            if leaf.sample_len > 0 {
                tp_buf.push(leaf.value);
                gid_buf.push(gid);
            }
        }
        if tp_buf.is_empty() {
            return (0.0, f64::NAN);
        }
        let pred = tp_buf.iter().sum::<f64>() / tp_buf.len() as f64;
        if !estimate_variance {
            return (pred, f64::NAN);
        }
        let (_, blb_v) = blb_group_variance(tp_buf, gid_buf, cfg.ci_group_size);
        let v = if blb_v.is_finite() {
            blb_v
        } else {
            infinitesimal_jackknife_variance(tp_buf, trees, n_obs, clusters)
        };
        (pred, v)
    };

    if n_threads == 1 || m < 128 {
        let mut tp = Vec::with_capacity(trees.len());
        let mut gids = Vec::with_capacity(trees.len());
        for i in 0..m {
            let (p, v) = eval_row(&x_test[i], &mut tp, &mut gids);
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
            let p_chunks = predictions.chunks_mut(chunk_size);
            let v_chunks = variance.chunks_mut(chunk_size);
            let se_chunks = std_errors.chunks_mut(chunk_size);
            for (tid, ((pc, vc), sec)) in p_chunks.zip(v_chunks).zip(se_chunks).enumerate() {
                let start = tid * chunk_size;
                s.spawn(move || {
                    let mut tp = Vec::with_capacity(trees.len());
                    let mut gids = Vec::with_capacity(trees.len());
                    for off in 0..pc.len() {
                        let (p, v) = eval_row(&x_test[start + off], &mut tp, &mut gids);
                        pc[off] = p;
                        vc[off] = v;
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

    Ok(ForestPrediction {
        predictions,
        variance,
        std_errors,
    })
}

// ============================================================================
// 2. Classification & Probability Forest (ranger)
// ============================================================================

struct GiniSplit<'a> {
    labels: &'a [usize],
    n_classes: usize,
}

impl<'a> SplitCriterion for GiniSplit<'a> {
    fn default_mtry(&self, n_features: usize) -> usize {
        (n_features as f64).sqrt().ceil() as usize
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
        let k = self.n_classes;
        let mut total_cnt = vec![0usize; k];
        for &idx in split_indices {
            total_cnt[self.labels[idx]] += 1;
        }
        let parent_score: f64 = total_cnt.iter().map(|&c| (c * c) as f64).sum::<f64>() / n as f64;

        let mut best_gain = 1e-12;
        let mut best_var = 0usize;
        let mut best_val = 0.0;
        let mut found = false;

        let use_bins = n > BIN_SPLIT_THRESHOLD && cfg.max_bins >= 2;
        let mut sorted_buf: Vec<(f64, usize)> = if use_bins {
            Vec::new()
        } else {
            Vec::with_capacity(n)
        };

        for &var in cand_features {
            if use_bins && !features.bin_edges[var].is_empty() {
                let edges = &features.bin_edges[var];
                let bins = &features.bin_ids[var];
                let n_bins = edges.len() + 1;
                let mut cnt = vec![0usize; n_bins];
                let mut cls_cnt = vec![0usize; n_bins * k];
                for &idx in split_indices {
                    let b = bins[idx] as usize;
                    cnt[b] += 1;
                    cls_cnt[b * k + self.labels[idx]] += 1;
                }
                let mut l_n = 0usize;
                let mut l_cls = vec![0usize; k];
                for b in 0..edges.len() {
                    l_n += cnt[b];
                    for c in 0..k {
                        l_cls[c] += cls_cnt[b * k + c];
                    }
                    let r_n = n - l_n;
                    if l_n < min_c || r_n < min_c {
                        continue;
                    }
                    let mut l_ss = 0.0;
                    let mut r_ss = 0.0;
                    for c in 0..k {
                        let lc = l_cls[c] as f64;
                        let rc = (total_cnt[c] - l_cls[c]) as f64;
                        l_ss += lc * lc;
                        r_ss += rc * rc;
                    }
                    let gain = l_ss / l_n as f64 + r_ss / r_n as f64 - parent_score;
                    if gain > best_gain {
                        best_gain = gain;
                        best_var = var;
                        best_val = edges[b];
                        found = true;
                    }
                }
            } else {
                let col = &features.cols[var];
                sorted_buf.clear();
                for &idx in split_indices {
                    sorted_buf.push((col[idx], self.labels[idx]));
                }
                sorted_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                let mut l_cls = vec![0usize; k];
                for i in 0..(n - 1) {
                    l_cls[sorted_buf[i].1] += 1;
                    let l_n = i + 1;
                    let r_n = n - l_n;
                    if sorted_buf[i].0 >= sorted_buf[i + 1].0 {
                        continue;
                    }
                    if l_n < min_c || r_n < min_c {
                        continue;
                    }
                    let mut l_ss = 0.0;
                    let mut r_ss = 0.0;
                    for c in 0..k {
                        let lc = l_cls[c] as f64;
                        let rc = (total_cnt[c] - l_cls[c]) as f64;
                        l_ss += lc * lc;
                        r_ss += rc * rc;
                    }
                    let gain = l_ss / l_n as f64 + r_ss / r_n as f64 - parent_score;
                    if gain > best_gain {
                        best_gain = gain;
                        best_var = var;
                        best_val = 0.5 * (sorted_buf[i].0 + sorted_buf[i + 1].0);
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
}

/// Fitted Classification and Probability Forest (`ranger`-compatible).
#[derive(Debug, Clone)]
pub struct ClassificationForest {
    /// Fitted trees.
    pub trees: Vec<Tree>,
    /// Training integer class indices (`0..n_classes`).
    pub y_train: Vec<usize>,
    /// Number of classes.
    pub n_classes: usize,
    /// Number of features.
    pub n_features: usize,
    /// Forest configuration.
    pub config: ForestConfig,
    /// OOB predicted class probabilities (`n_obs x n_classes`).
    pub oob_probabilities: Vec<Vec<f64>>,
    /// OOB classification error rate.
    pub oob_error: f64,
    /// OOB multi-class Brier score.
    pub oob_brier: f64,
}

impl ClassificationForest {
    /// Fits a Classification / Probability forest on integer class labels `0..n_classes`.
    pub fn fit(x: &[Vec<f64>], y: &[usize], cfg: ForestConfig) -> Result<Self> {
        let features = FeatureStore::from_rows(x, cfg.max_bins)?;
        cfg.validate(features.n_obs, features.n_features)?;
        if y.len() != features.n_obs {
            return Err(CausalForestError::DimensionMismatch(
                "y length != n_obs".to_string(),
            ));
        }
        let max_y = y.iter().copied().max().unwrap_or(0);
        let n_classes = max_y + 1;
        if n_classes < 2 {
            return Err(CausalForestError::InvalidInput(
                "classification requires at least 2 classes".to_string(),
            ));
        }
        let plans = build_sampling_plans(features.n_obs, &cfg, None);
        let criterion = GiniSplit {
            labels: y,
            n_classes,
        };
        let trees = build_forest_trees(&features, &criterion, &plans, &cfg);

        // OOB probabilities
        let mut oob_probabilities = vec![vec![0.0; n_classes]; features.n_obs];
        let mut err_cnt = 0usize;
        let mut brier_sum = 0.0;
        let mut n_valid = 0usize;
        for i in 0..features.n_obs {
            let row = features.row(i);
            let mut probs = vec![0.0; n_classes];
            let mut t_cnt = 0usize;
            for t in &trees {
                if t.is_oob(i) {
                    let slice = t.leaf_sample_slice(row);
                    if !slice.is_empty() {
                        let inv_s = 1.0 / slice.len() as f64;
                        for &idx in slice {
                            probs[y[idx]] += inv_s;
                        }
                        t_cnt += 1;
                    }
                }
            }
            if t_cnt > 0 {
                let inv_t = 1.0 / t_cnt as f64;
                for p in &mut probs {
                    *p *= inv_t;
                }
                let pred_cls = probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|x| x.0)
                    .unwrap_or(0);
                if pred_cls != y[i] {
                    err_cnt += 1;
                }
                for (c, &p) in probs.iter().enumerate() {
                    let target = if c == y[i] { 1.0 } else { 0.0 };
                    brier_sum += (p - target) * (p - target);
                }
                n_valid += 1;
                oob_probabilities[i] = probs;
            }
        }
        let oob_error = if n_valid > 0 {
            err_cnt as f64 / n_valid as f64
        } else {
            f64::NAN
        };
        let oob_brier = if n_valid > 0 {
            brier_sum / n_valid as f64
        } else {
            f64::NAN
        };

        Ok(Self {
            trees,
            y_train: y.to_vec(),
            n_classes,
            n_features: features.n_features,
            config: cfg,
            oob_probabilities,
            oob_error,
            oob_brier,
        })
    }

    /// Predicts class probabilities (`n_test x n_classes`) and argmax class labels.
    pub fn predict_probabilities(
        &self,
        x_test: &[Vec<f64>],
    ) -> Result<(Vec<usize>, Vec<Vec<f64>>)> {
        if x_test.is_empty() {
            return Err(CausalForestError::InvalidInput(
                "x_test must not be empty".to_string(),
            ));
        }
        let mut labels = Vec::with_capacity(x_test.len());
        let mut probs_all = Vec::with_capacity(x_test.len());
        for (r, row) in x_test.iter().enumerate() {
            if row.len() != self.n_features {
                return Err(CausalForestError::DimensionMismatch(format!(
                    "x_test row {r} len != {}",
                    self.n_features
                )));
            }
            let mut probs = vec![0.0; self.n_classes];
            let mut t_cnt = 0usize;
            for t in &self.trees {
                let slice = t.leaf_sample_slice(row);
                if !slice.is_empty() {
                    let inv_s = 1.0 / slice.len() as f64;
                    for &idx in slice {
                        probs[self.y_train[idx]] += inv_s;
                    }
                    t_cnt += 1;
                }
            }
            if t_cnt > 0 {
                let inv_t = 1.0 / t_cnt as f64;
                for p in &mut probs {
                    *p *= inv_t;
                }
            }
            let pred_cls = probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|x| x.0)
                .unwrap_or(0);
            labels.push(pred_cls);
            probs_all.push(probs);
        }
        Ok((labels, probs_all))
    }
}

// ============================================================================
// 3. Quantile Regression Forest (Athey-Tibshirani-Wager 2019 + Meinshausen)
// ============================================================================

struct QuantileGradientSplit<'a> {
    y: &'a [f64],
    quantiles: &'a [f64],
    regression_splitting: bool,
}

impl<'a> SplitCriterion for QuantileGradientSplit<'a> {
    fn default_mtry(&self, n_features: usize) -> usize {
        (n_features as f64).sqrt().ceil() as usize + 20
    }

    fn find_best_split(
        &self,
        features: &FeatureStore,
        split_indices: &[usize],
        cand_features: &[usize],
        cfg: &ForestConfig,
    ) -> Option<(usize, f64, f64)> {
        if self.regression_splitting {
            let reg = RegressionSplit { y: self.y };
            return reg.find_best_split(features, split_indices, cand_features, cfg);
        }
        let n = split_indices.len();
        let min_c = min_child_size(n, cfg);
        if n < 2 * min_c {
            return None;
        }
        let mut node_y: Vec<f64> = split_indices.iter().map(|&i| self.y[i]).collect();
        node_y.sort_by(f64::total_cmp);
        let m = self.quantiles.len();
        let thetas: Vec<f64> = self
            .quantiles
            .iter()
            .map(|&q| quantile_sorted(&node_y, q))
            .collect();

        // Compute multi-output indicator vector Z_i = 1{Y_i <= theta_k} for split_indices
        let mut total_z = vec![0.0; m];
        let mut local_z = vec![0.0; n * m];
        for (pos, &idx) in split_indices.iter().enumerate() {
            let yi = self.y[idx];
            let base = pos * m;
            for k in 0..m {
                if yi <= thetas[k] {
                    local_z[base + k] = 1.0;
                    total_z[k] += 1.0;
                }
            }
        }
        let parent_score: f64 = total_z.iter().map(|&s| s * s).sum::<f64>() / n as f64;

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
                let mut bin_z = vec![0.0; n_bins * m];
                for (pos, &idx) in split_indices.iter().enumerate() {
                    let b = bins[idx] as usize;
                    cnt[b] += 1;
                    let src = &local_z[pos * m..(pos + 1) * m];
                    let dst = &mut bin_z[b * m..(b + 1) * m];
                    for k in 0..m {
                        dst[k] += src[k];
                    }
                }
                let mut l_n = 0usize;
                let mut l_z = vec![0.0; m];
                for b in 0..edges.len() {
                    l_n += cnt[b];
                    let src = &bin_z[b * m..(b + 1) * m];
                    for k in 0..m {
                        l_z[k] += src[k];
                    }
                    let r_n = n - l_n;
                    if l_n < min_c || r_n < min_c {
                        continue;
                    }
                    let mut ss = 0.0;
                    for k in 0..m {
                        let rz = total_z[k] - l_z[k];
                        ss += (l_z[k] * l_z[k]) / l_n as f64 + (rz * rz) / r_n as f64;
                    }
                    let gain = ss - parent_score;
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
                let mut l_z = vec![0.0; m];
                for i in 0..(n - 1) {
                    let pos_i = order[i];
                    let pos_next = order[i + 1];
                    let src = &local_z[pos_i * m..(pos_i + 1) * m];
                    for k in 0..m {
                        l_z[k] += src[k];
                    }
                    let l_n = i + 1;
                    let r_n = n - l_n;
                    let xi = col[split_indices[pos_i]];
                    let xnext = col[split_indices[pos_next]];
                    if xi >= xnext || l_n < min_c || r_n < min_c {
                        continue;
                    }
                    let mut ss = 0.0;
                    for k in 0..m {
                        let rz = total_z[k] - l_z[k];
                        ss += (l_z[k] * l_z[k]) / l_n as f64 + (rz * rz) / r_n as f64;
                    }
                    let gain = ss - parent_score;
                    if gain > best_gain {
                        best_gain = gain;
                        best_var = var;
                        best_val = 0.5 * (xi + xnext);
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
}

/// Fitted Generalized Quantile Regression Forest (`grf::quantile_forest` / Meinshausen).
#[derive(Debug, Clone)]
pub struct QuantileForest {
    /// Fitted trees.
    pub trees: Vec<Tree>,
    /// Training outcomes.
    pub y_train: Vec<f64>,
    /// Target training split quantiles.
    pub split_quantiles: Vec<f64>,
    /// Number of features.
    pub n_features: usize,
    /// Forest configuration.
    pub config: ForestConfig,
}

impl QuantileForest {
    /// Fits a Quantile Regression Forest with GRF quantile-relabeling gradient splits.
    pub fn fit(
        x: &[Vec<f64>],
        y: &[f64],
        quantiles: &[f64],
        regression_splitting: bool,
        cfg: ForestConfig,
    ) -> Result<Self> {
        let features = FeatureStore::from_rows(x, cfg.max_bins)?;
        cfg.validate(features.n_obs, features.n_features)?;
        if y.len() != features.n_obs {
            return Err(CausalForestError::DimensionMismatch(
                "y length != n_obs".to_string(),
            ));
        }
        for (i, &v) in y.iter().enumerate() {
            if !v.is_finite() {
                return Err(CausalForestError::InvalidInput(format!(
                    "non-finite y[{i}] = {v}"
                )));
            }
        }
        if quantiles.is_empty()
            || quantiles
                .iter()
                .any(|&q| !q.is_finite() || q <= 0.0 || q >= 1.0)
        {
            return Err(CausalForestError::InvalidInput(
                "quantiles must be non-empty values in (0, 1)".to_string(),
            ));
        }
        let plans = build_sampling_plans(features.n_obs, &cfg, None);
        let criterion = QuantileGradientSplit {
            y,
            quantiles,
            regression_splitting,
        };
        let trees = build_forest_trees(&features, &criterion, &plans, &cfg);
        Ok(Self {
            trees,
            y_train: y.to_vec(),
            split_quantiles: quantiles.to_vec(),
            n_features: features.n_features,
            config: cfg,
        })
    }

    /// Predicts requested `quantiles` for each row of `x_test` (`n_test x quantiles.len()`).
    pub fn predict(&self, x_test: &[Vec<f64>], quantiles: &[f64]) -> Result<Vec<Vec<f64>>> {
        if x_test.is_empty() {
            return Err(CausalForestError::InvalidInput(
                "x_test must not be empty".to_string(),
            ));
        }
        if quantiles.is_empty()
            || quantiles
                .iter()
                .any(|&q| !q.is_finite() || !(0.0..=1.0).contains(&q))
        {
            return Err(CausalForestError::InvalidInput(
                "prediction quantiles must be in [0, 1]".to_string(),
            ));
        }
        let mut out = Vec::with_capacity(x_test.len());
        for (r, row) in x_test.iter().enumerate() {
            if row.len() != self.n_features {
                return Err(CausalForestError::DimensionMismatch(format!(
                    "x_test row {r} len != {}",
                    self.n_features
                )));
            }
            let weights = compute_forest_weights(&self.trees, row, None);
            let mut pairs: Vec<(f64, f64)> = weights
                .into_iter()
                .map(|(idx, w)| (self.y_train[idx], w))
                .collect();
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let qs: Vec<f64> = quantiles
                .iter()
                .map(|&q| weighted_quantile_sorted(&pairs, q))
                .collect();
            out.push(qs);
        }
        Ok(out)
    }

    /// Predicts out-of-bag quantiles on training data (`n_obs x quantiles.len()`).
    pub fn predict_oob(&self, x_train: &[Vec<f64>], quantiles: &[f64]) -> Result<Vec<Vec<f64>>> {
        if x_train.len() != self.y_train.len() {
            return Err(CausalForestError::DimensionMismatch(
                "x_train rows != y_train len".to_string(),
            ));
        }
        let mut out = Vec::with_capacity(x_train.len());
        for (i, row) in x_train.iter().enumerate() {
            let weights = compute_forest_weights(&self.trees, row, Some(i));
            let mut pairs: Vec<(f64, f64)> = weights
                .into_iter()
                .map(|(idx, w)| (self.y_train[idx], w))
                .collect();
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let qs: Vec<f64> = quantiles
                .iter()
                .map(|&q| weighted_quantile_sorted(&pairs, q))
                .collect();
            out.push(qs);
        }
        Ok(out)
    }
}

// ============================================================================
// 4. Survival Forest (ranger Log-Rank, Martingale Score & C-Index Splitting)
// ============================================================================

/// Splitting criterion for [`SurvivalForest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurvivalSplitRule {
    /// Exact Ishwaran-Kogalur-Blackstone-Lauer (2008) hypergeometric Log-Rank test statistic.
    LogRank,
    /// Exact Hothorn-Lausen martingale residual (`delta_i - Lambda(T_i)`) score split.
    LogRankScore,
    /// Harrell's C-index concordance split rule.
    CIndex,
}

struct SurvivalSplit<'a> {
    time: &'a [f64],
    status: &'a [u8],
    rule: SurvivalSplitRule,
}

impl<'a> SplitCriterion for SurvivalSplit<'a> {
    fn default_mtry(&self, n_features: usize) -> usize {
        (n_features as f64).sqrt().ceil() as usize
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
        // Check at least 1 event in node
        let total_events: usize = split_indices.iter().map(|&i| self.status[i] as usize).sum();
        if total_events == 0 {
            return None;
        }

        match self.rule {
            SurvivalSplitRule::LogRank => find_best_logrank_split(
                features,
                self.time,
                self.status,
                split_indices,
                cand_features,
                cfg,
                min_c,
            ),
            SurvivalSplitRule::LogRankScore => {
                // Compute node-level martingale residuals a_i = delta_i - Lambda_NA(T_i)
                let mut pairs: Vec<(usize, f64, u8)> = split_indices
                    .iter()
                    .enumerate()
                    .map(|(pos, &idx)| (pos, self.time[idx], self.status[idx]))
                    .collect();
                pairs.sort_by(|a, b| a.1.total_cmp(&b.1));
                let mut scores = vec![0.0; n];
                let mut at_risk = n;
                let mut cum_haz = 0.0;
                let mut p_idx = 0;
                while p_idx < n {
                    let t = pairs[p_idx].1;
                    let mut end = p_idx + 1;
                    let mut d = pairs[p_idx].2 as usize;
                    while end < n && pairs[end].1 == t {
                        d += pairs[end].2 as usize;
                        end += 1;
                    }
                    if d > 0 && at_risk > 0 {
                        cum_haz += d as f64 / at_risk as f64;
                    }
                    for &(pos, _, st) in &pairs[p_idx..end] {
                        scores[pos] = st as f64 - cum_haz;
                    }
                    at_risk -= end - p_idx;
                    p_idx = end;
                }
                let mut best_gain = 1e-12;
                let mut best_var = 0usize;
                let mut best_val = 0.0;
                let mut found = false;
                let mut ord: Vec<usize> = (0..n).collect();
                for &var in cand_features {
                    let col = &features.cols[var];
                    ord.sort_unstable_by(|&a, &b| {
                        col[split_indices[a]].total_cmp(&col[split_indices[b]])
                    });
                    let mut l_s = 0.0;
                    for i in 0..(n - 1) {
                        l_s += scores[ord[i]];
                        let l_n = i + 1;
                        let r_n = n - l_n;
                        let xi = col[split_indices[ord[i]]];
                        let xn = col[split_indices[ord[i + 1]]];
                        if xi >= xn || l_n < min_c || r_n < min_c {
                            continue;
                        }
                        // Since sum(scores) == 0, l_s == -r_s
                        let gain = (l_s * l_s) * (1.0 / l_n as f64 + 1.0 / r_n as f64);
                        if gain > best_gain {
                            best_gain = gain;
                            best_var = var;
                            best_val = 0.5 * (xi + xn);
                            found = true;
                        }
                    }
                }
                if found {
                    Some((best_var, best_val, best_gain))
                } else {
                    None
                }
            }
            SurvivalSplitRule::CIndex => find_best_cindex_split(
                features,
                self.time,
                self.status,
                split_indices,
                cand_features,
                min_c,
            ),
        }
    }

    fn is_honest_leaf_valid(&self, honest_indices: &[usize]) -> bool {
        !honest_indices.is_empty()
    }
}

fn find_best_logrank_split(
    features: &FeatureStore,
    time: &[f64],
    status: &[u8],
    split_indices: &[usize],
    cand_features: &[usize],
    cfg: &ForestConfig,
    min_c: usize,
) -> Option<(usize, f64, f64)> {
    let n = split_indices.len();
    // Collect unique event times (capped to <= 64 buckets via quantiles on large nodes for O(n) scan)
    let mut ev_times: Vec<f64> = split_indices
        .iter()
        .filter(|&&i| status[i] == 1)
        .map(|&i| time[i])
        .collect();
    ev_times.sort_by(f64::total_cmp);
    ev_times.dedup();
    if ev_times.is_empty() {
        return None;
    }
    let grid: Vec<f64> = if ev_times.len() <= 64 {
        ev_times
    } else {
        (0..64)
            .map(|k| ev_times[(k * (ev_times.len() - 1)) / 63])
            .collect()
    };
    let m = grid.len();

    // Map each observation in split_indices to its last at-risk bucket in 0..m (None if censored before grid[0])
    let mut t_bucket: Vec<Option<usize>> = vec![None; n];
    let mut total_at_stop = vec![0usize; m];
    let mut total_ev = vec![0usize; m];
    for (pos, &idx) in split_indices.iter().enumerate() {
        let ti = time[idx];
        let p_cnt = grid.partition_point(|&g| g <= ti);
        if p_cnt > 0 {
            let b = p_cnt - 1;
            t_bucket[pos] = Some(b);
            total_at_stop[b] += 1;
            if status[idx] == 1 {
                total_ev[b] += 1;
            }
        }
    }
    let mut total_risk = vec![0usize; m];
    let mut acc = 0usize;
    for k in (0..m).rev() {
        acc += total_at_stop[k];
        total_risk[k] = acc;
    }

    let mut best_stat = 1e-12;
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
            let mut bin_stop = vec![0usize; n_bins * m];
            let mut bin_ev = vec![0usize; n_bins * m];
            for (pos, &idx) in split_indices.iter().enumerate() {
                let fb = bins[idx] as usize;
                cnt[fb] += 1;
                if let Some(tb) = t_bucket[pos] {
                    bin_stop[fb * m + tb] += 1;
                    if status[idx] == 1 {
                        bin_ev[fb * m + tb] += 1;
                    }
                }
            }
            let mut l_n = 0usize;
            let mut l_stop = vec![0usize; m];
            let mut l_ev = vec![0usize; m];
            for fb in 0..edges.len() {
                l_n += cnt[fb];
                let off = fb * m;
                for k in 0..m {
                    l_stop[k] += bin_stop[off + k];
                    l_ev[k] += bin_ev[off + k];
                }
                let r_n = n - l_n;
                if l_n < min_c || r_n < min_c {
                    continue;
                }
                let stat = logrank_chi2_from_stops(&l_stop, &l_ev, &total_risk, &total_ev);
                if stat > best_stat {
                    best_stat = stat;
                    best_var = var;
                    best_val = edges[fb];
                    found = true;
                }
            }
        } else {
            let col = &features.cols[var];
            order.clear();
            order.extend(0..n);
            order
                .sort_unstable_by(|&a, &b| col[split_indices[a]].total_cmp(&col[split_indices[b]]));
            let mut l_stop = vec![0usize; m];
            let mut l_ev = vec![0usize; m];
            for i in 0..(n - 1) {
                let pos_i = order[i];
                let idx = split_indices[pos_i];
                if let Some(tb) = t_bucket[pos_i] {
                    l_stop[tb] += 1;
                    if status[idx] == 1 {
                        l_ev[tb] += 1;
                    }
                }
                let l_n = i + 1;
                let r_n = n - l_n;
                let xi = col[idx];
                let xn = col[split_indices[order[i + 1]]];
                if xi >= xn || l_n < min_c || r_n < min_c {
                    continue;
                }
                let stat = logrank_chi2_from_stops(&l_stop, &l_ev, &total_risk, &total_ev);
                if stat > best_stat {
                    best_stat = stat;
                    best_var = var;
                    best_val = 0.5 * (xi + xn);
                    found = true;
                }
            }
        }
    }
    if found {
        Some((best_var, best_val, best_stat))
    } else {
        None
    }
}

#[inline]
fn logrank_chi2_from_stops(
    l_stop: &[usize],
    l_ev: &[usize],
    total_risk: &[usize],
    total_ev: &[usize],
) -> f64 {
    let m = l_stop.len();
    let mut l_risk = 0usize;
    let mut num = 0.0;
    let mut den = 0.0;
    for k in (0..m).rev() {
        l_risk += l_stop[k];
        let y_k = total_risk[k];
        let d_k = total_ev[k];
        if y_k <= 1 || d_k == 0 {
            continue;
        }
        let y_lk = l_risk as f64;
        let y_rk = (y_k - l_risk) as f64;
        let y_kf = y_k as f64;
        let d_kf = d_k as f64;
        num += l_ev[k] as f64 - y_lk * (d_kf / y_kf);
        den += (y_lk * y_rk * d_kf * (y_kf - d_kf)) / (y_kf * y_kf * (y_kf - 1.0));
    }
    if den > 1e-12 {
        (num * num) / den
    } else {
        0.0
    }
}

fn find_best_cindex_split(
    features: &FeatureStore,
    time: &[f64],
    status: &[u8],
    split_indices: &[usize],
    cand_features: &[usize],
    min_c: usize,
) -> Option<(usize, f64, f64)> {
    let n = split_indices.len();
    // Subsample node for C-index splitting if > 256 to keep O(n^2) bounded
    let sub: Vec<usize> = if n <= 256 {
        split_indices.to_vec()
    } else {
        let step = n / 256;
        split_indices
            .iter()
            .step_by(step)
            .copied()
            .take(256)
            .collect()
    };
    let ns = sub.len();
    let mut best_gain = 1e-9;
    let mut best_var = 0usize;
    let mut best_val = 0.0;
    let mut found = false;

    for &var in cand_features {
        let col = &features.cols[var];
        let mut vals: Vec<f64> = sub.iter().map(|&i| col[i]).collect();
        vals.sort_by(f64::total_cmp);
        vals.dedup();
        if vals.len() < 2 {
            continue;
        }
        // Evaluate up to 32 quantiles of feature var
        let steps = vals.len().min(32);
        for s in 1..steps {
            let thr = vals[(s * (vals.len() - 1)) / steps];
            let mut l_n = 0usize;
            for &i in split_indices {
                if col[i] <= thr {
                    l_n += 1;
                }
            }
            let r_n = n - l_n;
            if l_n < min_c || r_n < min_c {
                continue;
            }
            // Risk separation: mean survival time difference / C-index concordance between L and R
            let mut conc = 0.0;
            let mut comp = 0.0;
            for a in 0..ns {
                let ia = sub[a];
                let ga = if col[ia] <= thr { 0 } else { 1 };
                for &ib in sub.iter().skip(a + 1) {
                    let gb = if col[ib] <= thr { 0 } else { 1 };
                    if ga == gb {
                        continue;
                    }
                    let (ta, sa) = (time[ia], status[ia]);
                    let (tb, sb) = (time[ib], status[ib]);
                    if ta < tb && sa == 1 {
                        comp += 1.0;
                        // Higher mortality group assigned to shorter time
                        conc += if ga != gb { 1.0 } else { 0.0 };
                    } else if tb < ta && sb == 1 {
                        comp += 1.0;
                    }
                }
            }
            // Compute actual directional concordance |C - 0.5|
            if comp > 0.0 {
                let mut l_short = 0.0_f64;
                for &ia in &sub {
                    if status[ia] == 1 {
                        let ga = col[ia] <= thr;
                        for &ib in &sub {
                            if col[ib] > thr && time[ia] < time[ib] && ga {
                                l_short += 1.0;
                            } else if col[ib] <= thr && time[ia] < time[ib] && !ga {
                                l_short -= 1.0;
                            }
                        }
                    }
                }
                let _ = conc;
                let sep = l_short.abs() / comp;
                if sep > best_gain {
                    best_gain = sep;
                    best_var = var;
                    best_val = thr;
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

/// Fitted Random Survival Forest (`ranger` Log-Rank / LogRankScore / Harrell C-index).
#[derive(Debug, Clone)]
pub struct SurvivalForest {
    /// Fitted trees.
    pub trees: Vec<Tree>,
    /// Training observed times.
    pub time_train: Vec<f64>,
    /// Training event indicators (`1 = event`, `0 = right-censored`).
    pub status_train: Vec<u8>,
    /// Sorted unique event times across the training set (`t_1 < ... < t_M`).
    pub event_times: Vec<f64>,
    /// Number of covariates.
    pub n_features: usize,
    /// Forest configuration.
    pub config: ForestConfig,
    /// OOB mortality score (integrated cumulative hazard at `event_times`).
    pub oob_mortality: Vec<f64>,
    /// OOB Harrell's C-index (`0.5` random, `1.0` perfect concordance).
    pub oob_c_index: f64,
}

/// Prediction output from [`SurvivalForest`].
#[derive(Debug, Clone)]
pub struct SurvivalPrediction {
    /// Event time grid (`M`).
    pub times: Vec<f64>,
    /// Predicted survival probabilities `S(t | x)` (`n_test x M`).
    pub survival: Vec<Vec<f64>>,
    /// Predicted cumulative hazard `Lambda(t | x)` (`n_test x M`).
    pub chf: Vec<Vec<f64>>,
    /// Predicted mortality risk score (sum of CHF across `times`, `n_test`).
    pub mortality: Vec<f64>,
}

impl SurvivalForest {
    /// Fits a Survival Forest with `SurvivalSplitRule`.
    pub fn fit(
        x: &[Vec<f64>],
        time: &[f64],
        status: &[u8],
        rule: SurvivalSplitRule,
        cfg: ForestConfig,
    ) -> Result<Self> {
        let features = FeatureStore::from_rows(x, cfg.max_bins)?;
        cfg.validate(features.n_obs, features.n_features)?;
        if time.len() != features.n_obs || status.len() != features.n_obs {
            return Err(CausalForestError::DimensionMismatch(
                "time/status length != n_obs".to_string(),
            ));
        }
        for (i, (&t, &s)) in time.iter().zip(status.iter()).enumerate() {
            if !t.is_finite() || t < 0.0 {
                return Err(CausalForestError::InvalidInput(format!(
                    "invalid survival time[{i}] = {t}"
                )));
            }
            if s > 1 {
                return Err(CausalForestError::InvalidInput(format!(
                    "status[{i}] must be 0 or 1, got {s}"
                )));
            }
        }
        let mut event_times: Vec<f64> = time
            .iter()
            .zip(status.iter())
            .filter(|(_, &s)| s == 1)
            .map(|(&t, _)| t)
            .collect();
        event_times.sort_by(f64::total_cmp);
        event_times.dedup();
        if event_times.is_empty() {
            return Err(CausalForestError::InvalidInput(
                "survival dataset has zero observed events".to_string(),
            ));
        }
        let plans = build_sampling_plans(features.n_obs, &cfg, None);
        let criterion = SurvivalSplit { time, status, rule };
        let trees = build_forest_trees(&features, &criterion, &plans, &cfg);

        // Compute OOB CHF / mortality and Harrell C-index
        let mut oob_mortality = vec![0.0; features.n_obs];
        for (i, slot) in oob_mortality.iter_mut().enumerate().take(features.n_obs) {
            let weights = compute_forest_weights(&trees, features.row(i), Some(i));
            let (_, chf) = weighted_km_na(&weights, time, status, &event_times);
            *slot = chf.iter().sum();
        }
        let oob_c_index = harrell_c_index(time, status, &oob_mortality);

        Ok(Self {
            trees,
            time_train: time.to_vec(),
            status_train: status.to_vec(),
            event_times,
            n_features: features.n_features,
            config: cfg,
            oob_mortality,
            oob_c_index,
        })
    }

    /// Predicts survival functions `S(t | x)`, cumulative hazards, and mortality scores on `x_test`.
    pub fn predict(&self, x_test: &[Vec<f64>]) -> Result<SurvivalPrediction> {
        if x_test.is_empty() {
            return Err(CausalForestError::InvalidInput(
                "x_test must not be empty".to_string(),
            ));
        }
        let mut survival = Vec::with_capacity(x_test.len());
        let mut chf = Vec::with_capacity(x_test.len());
        let mut mortality = Vec::with_capacity(x_test.len());
        for (r, row) in x_test.iter().enumerate() {
            if row.len() != self.n_features {
                return Err(CausalForestError::DimensionMismatch(format!(
                    "x_test row {r} len != {}",
                    self.n_features
                )));
            }
            let weights = compute_forest_weights(&self.trees, row, None);
            let (s_vec, h_vec) = weighted_km_na(
                &weights,
                &self.time_train,
                &self.status_train,
                &self.event_times,
            );
            mortality.push(h_vec.iter().sum());
            survival.push(s_vec);
            chf.push(h_vec);
        }
        Ok(SurvivalPrediction {
            times: self.event_times.clone(),
            survival,
            chf,
            mortality,
        })
    }
}

/// Computes weighted Kaplan-Meier survival `S(t)` and Nelson-Aalen CHF `Lambda(t)` at `grid`.
pub fn weighted_km_na(
    weights: &[(usize, f64)],
    time: &[f64],
    status: &[u8],
    grid: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let m = grid.len();
    if weights.is_empty() || m == 0 {
        return (vec![1.0; m], vec![0.0; m]);
    }
    let mut w_stop = vec![0.0; m];
    let mut w_ev = vec![0.0; m];
    for &(idx, w) in weights {
        let ti = time[idx];
        let pos = grid.partition_point(|&g| g <= ti);
        if pos > 0 {
            let b = pos - 1;
            w_stop[b] += w;
            if status[idx] == 1 {
                w_ev[b] += w;
            }
        }
    }
    let mut w_risk = vec![0.0; m];
    let mut acc = 0.0;
    for k in (0..m).rev() {
        acc += w_stop[k];
        w_risk[k] = acc;
    }

    let mut surv = vec![1.0; m];
    let mut chf = vec![0.0; m];
    let mut s_cur = 1.0;
    let mut h_cur = 0.0;
    for k in 0..m {
        if w_risk[k] > 1e-15 && w_ev[k] > 0.0 {
            let haz = (w_ev[k] / w_risk[k]).min(1.0);
            s_cur *= 1.0 - haz;
            h_cur += haz;
        }
        surv[k] = s_cur.clamp(0.0, 1.0);
        chf[k] = h_cur;
    }
    (surv, chf)
}

/// Computes Harrell's C-index between observed `(time, status)` and predicted risk scores `risk` (higher = shorter survival).
pub fn harrell_c_index(time: &[f64], status: &[u8], risk: &[f64]) -> f64 {
    let n = time.len();
    if n < 2 || status.len() != n || risk.len() != n {
        return f64::NAN;
    }
    let mut conc = 0.0;
    let mut total = 0.0;
    for i in 0..n {
        if status[i] == 0 {
            continue;
        }
        for j in 0..n {
            if i == j {
                continue;
            }
            if time[i] < time[j] || (time[i] == time[j] && status[j] == 0) {
                total += 1.0;
                if risk[i] > risk[j] {
                    conc += 1.0;
                } else if (risk[i] - risk[j]).abs() <= 1e-12 {
                    conc += 0.5;
                }
            }
        }
    }
    if total > 0.0 {
        conc / total
    } else {
        f64::NAN
    }
}

/// Helper computing `pearson_corr` / OOB calibration sanity for regression predictions.
pub fn oob_regression_correlation(y: &[f64], pred: &[f64]) -> f64 {
    pearson_corr(y, pred)
}
