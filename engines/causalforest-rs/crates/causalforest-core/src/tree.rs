//! Cache-friendly tree arena, quantile feature binning, splitting traits, and honest leaf pruning.

use crate::error::{CausalForestError, Result};
use crate::math::Rng;

/// Configuration shared across all forest estimators (`grf` and `ranger`).
#[derive(Debug, Clone)]
pub struct ForestConfig {
    /// Number of trees in the forest (must be >= 1; rounded up to multiple of `ci_group_size` if > 1).
    pub n_trees: usize,
    /// Fraction of observations (or clusters) drawn per tree (`(0.0, 1.0]`).
    pub sample_fraction: f64,
    /// Number of candidate features considered at each split (`0` = automatic per forest type).
    pub mtry: usize,
    /// Minimum observations per child leaf.
    pub min_node_size: usize,
    /// Maximum tree depth (`0` = unlimited).
    pub max_depth: usize,
    /// Enable Wager-Athey honest sample splitting.
    pub honesty: bool,
    /// Fraction of each tree's subsample allocated to splitting (`1 - honesty_fraction` populates leaves).
    pub honesty_fraction: f64,
    /// Prune leaves upward when honest sample leaves are empty or degenerate.
    pub honesty_prune_leaves: bool,
    /// Minimum child fraction of parent node size (`[0.0, 0.5)`).
    pub alpha: f64,
    /// Split imbalance penalty (`>= 0.0`).
    pub imbalance_penalty: f64,
    /// Bag-of-Little-Bootstraps half-sample group size (`>= 2` enables exact BLB variance; `1` disables).
    pub ci_group_size: usize,
    /// Maximum histogram bins for fast splitting on large nodes (`0` = exact sorted splitting always).
    pub max_bins: usize,
    /// Number of worker threads (`0` = auto-detect via `std::thread::available_parallelism`).
    pub n_threads: usize,
    /// Master deterministic seed.
    pub seed: u64,
}

impl Default for ForestConfig {
    fn default() -> Self {
        Self {
            n_trees: 200,
            sample_fraction: 0.5,
            mtry: 0,
            min_node_size: 5,
            max_depth: 0,
            honesty: true,
            honesty_fraction: 0.5,
            honesty_prune_leaves: true,
            alpha: 0.05,
            imbalance_penalty: 0.0,
            ci_group_size: 2,
            max_bins: 128,
            n_threads: 0,
            seed: 42,
        }
    }
}

impl ForestConfig {
    /// Validates configuration parameters and resolves effective thread count & tree count.
    pub fn validate(&self, n_obs: usize, n_features: usize) -> Result<()> {
        if n_obs < 2 {
            return Err(CausalForestError::InvalidInput(
                "forest requires at least 2 observations".to_string(),
            ));
        }
        if n_features == 0 {
            return Err(CausalForestError::InvalidInput(
                "forest requires at least 1 feature".to_string(),
            ));
        }
        if self.n_trees == 0 {
            return Err(CausalForestError::InvalidInput(
                "n_trees must be >= 1".to_string(),
            ));
        }
        if !self.sample_fraction.is_finite()
            || self.sample_fraction <= 0.0
            || self.sample_fraction > 1.0
        {
            return Err(CausalForestError::InvalidInput(format!(
                "sample_fraction {} must be in (0, 1]",
                self.sample_fraction
            )));
        }
        if self.honesty
            && (!self.honesty_fraction.is_finite()
                || self.honesty_fraction <= 0.0
                || self.honesty_fraction >= 1.0)
        {
            return Err(CausalForestError::InvalidInput(format!(
                "honesty_fraction {} must be in (0, 1)",
                self.honesty_fraction
            )));
        }
        if !self.alpha.is_finite() || self.alpha < 0.0 || self.alpha >= 0.5 {
            return Err(CausalForestError::InvalidInput(format!(
                "alpha {} must be in [0, 0.5)",
                self.alpha
            )));
        }
        if self.max_bins > 256
            || self.ci_group_size == 0
            || (self.ci_group_size > 1 && self.sample_fraction > 0.5)
            || self.n_trees.checked_add(self.ci_group_size - 1).is_none()
        {
            return Err(CausalForestError::InvalidInput(
                "invalid bin or group count, or BLB sample fraction above half".into(),
            ));
        }
        if self.min_node_size == 0 || self.min_node_size > usize::MAX / 2 {
            return Err(CausalForestError::InvalidInput(
                "min_node_size must be >= 1".to_string(),
            ));
        }
        Ok(())
    }

    /// Resolves effective thread count.
    pub fn effective_threads(&self) -> usize {
        if self.n_threads > 0 {
            self.n_threads
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        }
    }

    /// Resolves `mtry` using a caller-supplied default when `self.mtry == 0`.
    pub fn effective_mtry(&self, n_features: usize, default_mtry: usize) -> usize {
        if self.mtry > 0 {
            self.mtry.min(n_features).max(1)
        } else {
            default_mtry.min(n_features).max(1)
        }
    }

    /// Effective number of trees (rounded up to a multiple of `ci_group_size` if `ci_group_size >= 2`).
    pub fn effective_n_trees(&self) -> usize {
        let g = self.ci_group_size.max(1);
        if g == 1 {
            self.n_trees
        } else {
            self.n_trees.div_ceil(g) * g
        }
    }
}

/// Column-major covariate matrix + optional precomputed quantile bins for fast splitting.
#[derive(Debug, Clone)]
pub struct FeatureStore {
    /// Number of observations.
    pub n_obs: usize,
    /// Number of features.
    pub n_features: usize,
    /// Column-major feature values: `cols[j]` has length `n_obs`.
    pub cols: Vec<Vec<f64>>,
    /// Row-major feature values (`n_obs * n_features`) for cache-local prediction traversal.
    pub rows: Vec<f64>,
    /// Precomputed bin edges per feature (`edges[j]` has `<= max_bins` strictly ascending thresholds).
    pub bin_edges: Vec<Vec<f64>>,
    /// Precomputed bin index per observation and feature (`bin_ids[j][i] in 0..=bin_edges[j].len()`).
    pub bin_ids: Vec<Vec<u8>>,
}

impl FeatureStore {
    /// Builds a [`FeatureStore`] from row-major `x` (`n_obs` rows of `n_features`) and checks finiteness.
    pub fn from_rows(x: &[Vec<f64>], max_bins: usize) -> Result<Self> {
        let n_obs = x.len();
        if n_obs == 0 {
            return Err(CausalForestError::InvalidInput(
                "feature matrix X has 0 rows".to_string(),
            ));
        }
        let n_features = x[0].len();
        if n_features == 0 {
            return Err(CausalForestError::InvalidInput(
                "feature matrix X has 0 columns".to_string(),
            ));
        }
        let mut cols = vec![vec![0.0; n_obs]; n_features];
        let mut rows = Vec::with_capacity(n_obs * n_features);
        for (i, row) in x.iter().enumerate() {
            if row.len() != n_features {
                return Err(CausalForestError::DimensionMismatch(format!(
                    "row {i} has {} features, expected {n_features}",
                    row.len()
                )));
            }
            for (j, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err(CausalForestError::InvalidInput(format!(
                        "non-finite feature X[{i}][{j}] = {v}"
                    )));
                }
                cols[j][i] = v;
                rows.push(v);
            }
        }

        let mut bin_edges = vec![Vec::new(); n_features];
        let mut bin_ids = vec![Vec::new(); n_features];

        if max_bins >= 2 {
            let max_b = max_bins.min(256);
            let mut rng = Rng::new(0x517C_C1B7_2722_0A95);
            for j in 0..n_features {
                let col = &cols[j];
                let mut sample = if n_obs <= 4096 {
                    col.clone()
                } else {
                    let idxs = rng.sample_without_replacement(n_obs, 4096);
                    idxs.into_iter().map(|idx| col[idx]).collect()
                };
                sample.sort_unstable_by(f64::total_cmp);
                let mut edges = Vec::with_capacity(max_b - 1);
                let mut last_val = f64::NEG_INFINITY;
                for b in 1..max_b {
                    let pos = (b * (sample.len() - 1)) / max_b;
                    let v = sample[pos];
                    if v > last_val {
                        edges.push(v);
                        last_val = v;
                    }
                }
                edges.dedup();
                let mut ids = Vec::with_capacity(n_obs);
                for &v in col {
                    let b = edges.partition_point(|&e| e < v);
                    ids.push(b.min(u8::MAX as usize) as u8);
                }
                bin_edges[j] = edges;
                bin_ids[j] = ids;
            }
        }

        Ok(Self {
            n_obs,
            n_features,
            cols,
            rows,
            bin_edges,
            bin_ids,
        })
    }

    /// Returns row `i` slice of features.
    #[inline]
    pub fn row(&self, i: usize) -> &[f64] {
        let off = i * self.n_features;
        &self.rows[off..off + self.n_features]
    }
}

/// Flat arena tree node.
#[derive(Debug, Clone)]
pub struct TreeNode {
    /// Split feature index (unused for leaf).
    pub split_var: usize,
    /// Split threshold (`x[split_var] <= split_val` -> `left_child`).
    pub split_val: f64,
    /// Left child index (`0` indicates this node is a leaf).
    pub left_child: usize,
    /// Right child index (`0` indicates this node is a leaf).
    pub right_child: usize,
    /// Start offset in `Tree::leaf_samples`.
    pub sample_start: usize,
    /// Number of honest/leaf samples in this node.
    pub sample_len: usize,
    /// Scalar leaf prediction (for regression / causal / etc. when directly cached).
    pub value: f64,
    /// Cached per-leaf sample means `[m0, m1, m2, m3, m4]` for O(1) forest-weight prediction.
    pub leaf_means: [f64; 5],
}

/// Single decision tree stored in a contiguous node arena.
#[derive(Debug, Clone)]
pub struct Tree {
    /// Nodes (`nodes[0]` is always the root).
    pub nodes: Vec<TreeNode>,
    /// Packed training observation indices occupying terminal leaves.
    pub leaf_samples: Vec<usize>,
    /// Half-sample group identifier (`usize::MAX` if no half-sample grouping).
    pub group_id: usize,
    /// Packed bitset of observations excluded from OOB evaluation (`H_g` or `S_b`).
    pub oob_bitset: Vec<u64>,
    /// Number of excluded observations in `oob_bitset`.
    pub n_excluded: usize,
}

impl Tree {
    /// Returns the terminal leaf node index for feature row `x`.
    #[inline]
    pub fn find_leaf(&self, x: &[f64]) -> usize {
        let mut node_idx = 0usize;
        loop {
            let node = &self.nodes[node_idx];
            if node.left_child == 0 {
                return node_idx;
            }
            if x[node.split_var] <= node.split_val {
                node_idx = node.left_child;
            } else {
                node_idx = node.right_child;
            }
        }
    }

    /// Returns slice of training sample indices belonging to the leaf reached by `x`.
    #[inline]
    pub fn leaf_sample_slice(&self, x: &[f64]) -> &[usize] {
        let leaf = &self.nodes[self.find_leaf(x)];
        &self.leaf_samples[leaf.sample_start..leaf.sample_start + leaf.sample_len]
    }

    /// Checks whether observation `i` is strictly out-of-bag for this tree in O(1).
    #[inline]
    pub fn is_oob(&self, i: usize) -> bool {
        let w = i >> 6;
        if w >= self.oob_bitset.len() {
            return true;
        }
        (self.oob_bitset[w] >> (i & 63)) & 1 == 0
    }
}

/// Sampling plan for one tree: `(split_samples, honest_samples, group_id, oob_excluded)`.
#[derive(Debug, Clone)]
pub struct TreeSamplePlan {
    /// Indices used to determine tree splits.
    pub split_samples: Vec<usize>,
    /// Indices used to populate terminal leaves (same as `split_samples` when `honesty == false`).
    pub honest_samples: Vec<usize>,
    /// Half-sample group index (`0..n_groups`), or `b` if `ci_group_size == 1`.
    pub group_id: usize,
    /// Sorted indices excluded from OOB evaluation for this tree (`H_g` when BLB enabled, else `S_b`).
    pub oob_excluded: Vec<usize>,
}

/// Precomputed cluster index mapping for cluster-robust subsampling & variance.
#[derive(Debug, Clone)]
pub struct ClusterIndex {
    /// Cluster label per cluster id (`0..n_clusters`).
    pub members: Vec<Vec<usize>>,
}

impl ClusterIndex {
    /// Builds cluster membership lists from per-observation cluster IDs.
    pub fn from_ids(clusters: &[i64], n_obs: usize) -> Result<Self> {
        if clusters.len() != n_obs {
            return Err(CausalForestError::DimensionMismatch(format!(
                "clusters length {} != n_obs {n_obs}",
                clusters.len()
            )));
        }
        let mut map = std::collections::BTreeMap::<i64, Vec<usize>>::new();
        for (i, &c) in clusters.iter().enumerate() {
            map.entry(c).or_default().push(i);
        }
        if map.len() < 2 {
            return Err(CausalForestError::InvalidInput(
                "clustering requires at least 2 distinct clusters".to_string(),
            ));
        }
        Ok(Self {
            members: map.into_values().collect(),
        })
    }
}

/// Generates deterministic per-tree sampling plans supporting BLB half-sample pairing and clusters.
pub fn build_sampling_plans(
    n_obs: usize,
    cfg: &ForestConfig,
    clusters: Option<&ClusterIndex>,
) -> Vec<TreeSamplePlan> {
    let n_trees = cfg.effective_n_trees();
    let ci_g = cfg.ci_group_size.max(1);
    let n_groups = n_trees / ci_g;
    let mut plans = Vec::with_capacity(n_trees);
    let mut membership = vec![];
    if let Some(cl) = clusters {
        membership.resize(n_obs, 0);
        for (g, rows) in cl.members.iter().enumerate() {
            for &i in rows {
                membership[i] = g;
            }
        }
    }

    for g in 0..n_groups {
        let mut g_rng = Rng::from_stream(cfg.seed ^ 0xA076_1D64_78BD_642F, g as u64);

        // Draw half-sample H_g if ci_g >= 2, else full population
        let half_clusters: Option<Vec<usize>> = if ci_g >= 2 {
            clusters.map(|cl| {
                let k = (cl.members.len() / 2).max(1);
                g_rng.sample_without_replacement(cl.members.len(), k)
            })
        } else {
            None
        };

        let half_obs: Option<Vec<usize>> = if ci_g >= 2 {
            match (clusters, &half_clusters) {
                (Some(cl), Some(hc)) => {
                    let mut obs = Vec::new();
                    for &c_idx in hc {
                        obs.extend_from_slice(&cl.members[c_idx]);
                    }
                    obs.sort_unstable();
                    Some(obs)
                }
                _ => {
                    let mut obs = g_rng.sample_without_replacement(n_obs, (n_obs / 2).max(2));
                    obs.sort_unstable();
                    Some(obs)
                }
            }
        } else {
            None
        };

        for m in 0..ci_g {
            let tree_idx = g * ci_g + m;
            let mut t_rng = Rng::from_stream(cfg.seed, tree_idx as u64);

            let subsample: Vec<usize> = match (clusters, &half_clusters, &half_obs) {
                (Some(cl), Some(hc), _) => {
                    let target_c = ((cl.members.len() as f64 * cfg.sample_fraction).floor()
                        as usize)
                        .clamp(1, hc.len());
                    let chosen_c = t_rng.sample_slice_without_replacement(hc, target_c);
                    let mut obs = Vec::new();
                    for c_idx in chosen_c {
                        obs.extend_from_slice(&cl.members[c_idx]);
                    }
                    obs
                }
                (Some(cl), None, _) => {
                    let target_c = ((cl.members.len() as f64 * cfg.sample_fraction).floor()
                        as usize)
                        .clamp(1, cl.members.len());
                    let chosen_c = t_rng.sample_without_replacement(cl.members.len(), target_c);
                    let mut obs = Vec::new();
                    for c_idx in chosen_c {
                        obs.extend_from_slice(&cl.members[c_idx]);
                    }
                    obs
                }
                (None, _, Some(ho)) => {
                    let target_n =
                        ((n_obs as f64 * cfg.sample_fraction).floor() as usize).clamp(2, ho.len());
                    t_rng.sample_slice_without_replacement(ho, target_n)
                }
                (None, _, None) => {
                    let target_n =
                        ((n_obs as f64 * cfg.sample_fraction).floor() as usize).clamp(2, n_obs);
                    t_rng.sample_without_replacement(n_obs, target_n)
                }
            };

            let (split_samples, honest_samples) = if cfg.honesty {
                let mut shuffled = subsample.clone();
                // subsample is already random order; split into split_n and rest
                let split_n = ((shuffled.len() as f64 * cfg.honesty_fraction).floor() as usize)
                    .clamp(1, shuffled.len().saturating_sub(1).max(1));
                // Sampled clusters occupy contiguous runs. Never split one across roles.
                let cut = if clusters.is_some() {
                    (1..shuffled.len())
                        .filter(|&i| membership[shuffled[i - 1]] != membership[shuffled[i]])
                        .min_by_key(|&i| i.abs_diff(split_n))
                        .unwrap_or(shuffled.len())
                } else {
                    split_n
                };
                let honest = shuffled.split_off(cut);
                if honest.is_empty() {
                    (Vec::new(), shuffled)
                } else {
                    (shuffled, honest)
                }
            } else {
                (subsample.clone(), subsample.clone())
            };

            let oob_excluded = if let Some(ref ho) = half_obs {
                ho.clone()
            } else {
                let mut s = subsample;
                s.sort_unstable();
                s
            };

            plans.push(TreeSamplePlan {
                split_samples,
                honest_samples,
                group_id: g,
                oob_excluded,
            });
        }
    }
    plans
}

/// Trait defining node-level splitting logic for any forest family (`ranger` or `grf`).
pub trait SplitCriterion: Sync {
    /// Default `mtry` when `cfg.mtry == 0`.
    fn default_mtry(&self, n_features: usize) -> usize;

    /// Finds the best split `(feature_idx, threshold, score)` among `cand_features` for `split_indices`.
    ///
    /// Returns `None` if no valid split satisfies `min_node_size`, `alpha`, or split positivity.
    fn find_best_split(
        &self,
        features: &FeatureStore,
        split_indices: &[usize],
        cand_features: &[usize],
        cfg: &ForestConfig,
    ) -> Option<(usize, f64, f64)>;

    /// Validates whether an honest leaf with `honest_indices` is non-degenerate (default: non-empty).
    fn is_honest_leaf_valid(&self, honest_indices: &[usize]) -> bool {
        !honest_indices.is_empty()
    }

    /// Computes a scalar leaf summary value (used for fast scalar regression/causal cache).
    fn leaf_scalar_value(&self, _honest_indices: &[usize]) -> f64 {
        0.0
    }

    /// Computes cached leaf sufficient-statistic means `[m0..m4]` for O(1) leaf evaluation.
    fn leaf_means(&self, _honest_indices: &[usize]) -> [f64; 5] {
        [0.0; 5]
    }
}

/// Builds a single honest or standard [`Tree`] using `criterion` and `plan`.
pub fn build_tree<C: SplitCriterion>(
    features: &FeatureStore,
    criterion: &C,
    plan: &TreeSamplePlan,
    cfg: &ForestConfig,
    tree_idx: usize,
) -> Tree {
    let mut rng = Rng::from_stream(cfg.seed ^ 0x94D0_49BB_1331_11EB, tree_idx as u64);
    let mtry = cfg.effective_mtry(
        features.n_features,
        criterion.default_mtry(features.n_features),
    );
    let mut nodes: Vec<TreeNode> = Vec::with_capacity(128);
    let mut feature_pool: Vec<usize> = (0..features.n_features).collect();
    let mut split_buf = plan.split_samples.clone();
    let mut honest_buf = plan.honest_samples.clone();

    build_node_recursive(
        features,
        criterion,
        cfg,
        mtry,
        &mut rng,
        &mut feature_pool,
        &mut split_buf,
        &mut honest_buf,
        0,
        &mut nodes,
    );

    // Counting-sort honest_samples into final pruned leaves with zero per-leaf allocations
    let n_nodes = nodes.len();
    let n_honest = plan.honest_samples.len();
    let mut counts = vec![0usize; n_nodes];
    let mut leaf_of_sample = Vec::with_capacity(n_honest);
    for &idx in &plan.honest_samples {
        let mut cur = 0usize;
        loop {
            let n = &nodes[cur];
            if n.left_child == 0 {
                counts[cur] += 1;
                leaf_of_sample.push(cur);
                break;
            }
            if features.cols[n.split_var][idx] <= n.split_val {
                cur = n.left_child;
            } else {
                cur = n.right_child;
            }
        }
    }
    let mut offsets = vec![0usize; n_nodes];
    let mut total = 0usize;
    for (node_idx, node) in nodes.iter_mut().enumerate() {
        if node.left_child == 0 {
            offsets[node_idx] = total;
            node.sample_start = total;
            node.sample_len = counts[node_idx];
            total += counts[node_idx];
        }
    }
    let mut leaf_samples = vec![0usize; total];
    let mut write_pos = offsets;
    for (&sample_idx, &leaf_idx) in plan.honest_samples.iter().zip(leaf_of_sample.iter()) {
        let p = write_pos[leaf_idx];
        leaf_samples[p] = sample_idx;
        write_pos[leaf_idx] = p + 1;
    }
    for node in &mut nodes {
        if node.left_child == 0 && node.sample_len > 0 {
            let bucket = &leaf_samples[node.sample_start..node.sample_start + node.sample_len];
            node.value = criterion.leaf_scalar_value(bucket);
            node.leaf_means = criterion.leaf_means(bucket);
        }
    }

    let n_words = features.n_obs.div_ceil(64);
    let mut oob_bitset = vec![0u64; n_words];
    for &i in &plan.oob_excluded {
        if i < features.n_obs {
            oob_bitset[i >> 6] |= 1u64 << (i & 63);
        }
    }

    Tree {
        nodes,
        leaf_samples,
        group_id: plan.group_id,
        oob_bitset,
        n_excluded: plan.oob_excluded.len(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_node_recursive<C: SplitCriterion>(
    features: &FeatureStore,
    criterion: &C,
    cfg: &ForestConfig,
    mtry: usize,
    rng: &mut Rng,
    feature_pool: &mut [usize],
    split_indices: &mut [usize],
    honest_indices: &mut [usize],
    depth: usize,
    nodes: &mut Vec<TreeNode>,
) -> usize {
    let my_idx = nodes.len();
    nodes.push(TreeNode {
        split_var: 0,
        split_val: 0.0,
        left_child: 0,
        right_child: 0,
        sample_start: 0,
        sample_len: 0,
        value: 0.0,
        leaf_means: [0.0; 5],
    });

    let depth_ok = cfg.max_depth == 0 || depth < cfg.max_depth;
    let size_ok = split_indices.len() >= 2 * cfg.min_node_size;
    if !depth_ok || !size_ok {
        return my_idx;
    }

    // Sample `mtry` candidate features via partial Fisher-Yates
    let p = feature_pool.len();
    for i in 0..mtry {
        let j = i + rng.gen_range(p - i);
        feature_pool.swap(i, j);
    }
    let cand = &feature_pool[..mtry];

    let Some((best_var, best_val, _best_score)) =
        criterion.find_best_split(features, split_indices, cand, cfg)
    else {
        return my_idx;
    };

    // Partition honest_indices first to check honesty pruning before recursing
    let col = &features.cols[best_var];
    let h_mid = partition_by_threshold(honest_indices, col, best_val);
    let (h_left, h_right) = honest_indices.split_at_mut(h_mid);

    if cfg.honesty && cfg.honesty_prune_leaves {
        if !criterion.is_honest_leaf_valid(h_left) || !criterion.is_honest_leaf_valid(h_right) {
            return my_idx;
        }
    } else if h_left.is_empty() && h_right.is_empty() {
        return my_idx;
    }

    let s_mid = partition_by_threshold(split_indices, col, best_val);
    let (s_left, s_right) = split_indices.split_at_mut(s_mid);

    let left_idx = build_node_recursive(
        features,
        criterion,
        cfg,
        mtry,
        rng,
        feature_pool,
        s_left,
        h_left,
        depth + 1,
        nodes,
    );
    let right_idx = build_node_recursive(
        features,
        criterion,
        cfg,
        mtry,
        rng,
        feature_pool,
        s_right,
        h_right,
        depth + 1,
        nodes,
    );

    // Bottom-up honesty check: if pruning caused either child to become a degenerate leaf, collapse
    if cfg.honesty && cfg.honesty_prune_leaves {
        let l_is_leaf = nodes[left_idx].left_child == 0;
        let r_is_leaf = nodes[right_idx].left_child == 0;
        if (l_is_leaf && !criterion.is_honest_leaf_valid(h_left))
            || (r_is_leaf && !criterion.is_honest_leaf_valid(h_right))
        {
            nodes.truncate(my_idx + 1);
            return my_idx;
        }
    }

    nodes[my_idx].split_var = best_var;
    nodes[my_idx].split_val = best_val;
    nodes[my_idx].left_child = left_idx;
    nodes[my_idx].right_child = right_idx;
    my_idx
}

#[inline]
fn partition_by_threshold(indices: &mut [usize], col: &[f64], threshold: f64) -> usize {
    let mut left = 0usize;
    let mut right = indices.len();
    while left < right {
        if col[indices[left]] <= threshold {
            left += 1;
        } else {
            right -= 1;
            indices.swap(left, right);
        }
    }
    left
}

/// Builds all trees in parallel using `std::thread::scope`, preserving deterministic tree ordering.
pub fn build_forest_trees<C: SplitCriterion>(
    features: &FeatureStore,
    criterion: &C,
    plans: &[TreeSamplePlan],
    cfg: &ForestConfig,
) -> Vec<Tree> {
    let n_trees = plans.len();
    let n_threads = cfg.effective_threads().min(n_trees).max(1);
    if n_threads == 1 || n_trees <= 4 {
        return plans
            .iter()
            .enumerate()
            .map(|(b, plan)| build_tree(features, criterion, plan, cfg, b))
            .collect();
    }

    let chunk_size = n_trees.div_ceil(n_threads);
    let mut chunk_results: Vec<Vec<Tree>> = vec![Vec::new(); n_threads];

    std::thread::scope(|s| {
        for (t_id, out_slot) in chunk_results.iter_mut().enumerate() {
            let start = t_id * chunk_size;
            if start >= n_trees {
                continue;
            }
            let end = (start + chunk_size).min(n_trees);
            let slice = &plans[start..end];
            s.spawn(move || {
                let mut local = Vec::with_capacity(slice.len());
                for (off, plan) in slice.iter().enumerate() {
                    local.push(build_tree(features, criterion, plan, cfg, start + off));
                }
                *out_slot = local;
            });
        }
    });

    let mut trees = Vec::with_capacity(n_trees);
    for chunk in chunk_results {
        trees.extend(chunk);
    }
    trees
}

/// Computes Bag-of-Little-Bootstraps (BLB) group variance from per-group tree predictions.
///
/// Groups of size `k >= 2` are drawn from half-samples `H_g`. The variance estimator is
/// `V_between - V_within` floored cleanly via positive Empirical Bayes shrinkage when finite-$G$
/// within-group noise exceeds between-group spread.
pub fn blb_group_variance(
    tree_preds: &[f64],
    group_ids: &[usize],
    ci_group_size: usize,
) -> (f64, f64) {
    if tree_preds.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let overall_mean = tree_preds.iter().sum::<f64>() / tree_preds.len() as f64;
    if ci_group_size < 2 || tree_preds.len() < ci_group_size * 2 {
        return (overall_mean, f64::NAN);
    }

    let max_g = group_ids.iter().copied().max().unwrap_or(0) + 1;
    let mut group_sums = vec![0.0; max_g];
    let mut group_counts = vec![0usize; max_g];
    for (&p, &g) in tree_preds.iter().zip(group_ids.iter()) {
        group_sums[g] += p;
        group_counts[g] += 1;
    }

    let mut valid_groups = Vec::new();
    for g in 0..max_g {
        if group_counts[g] >= 2 {
            valid_groups.push((g, group_sums[g] / group_counts[g] as f64, group_counts[g]));
        }
    }
    let n_g = valid_groups.len();
    if n_g < 2 {
        return (overall_mean, f64::NAN);
    }

    let g_mean = valid_groups.iter().map(|x| x.1).sum::<f64>() / n_g as f64;
    let var_between = valid_groups
        .iter()
        .map(|x| (x.1 - g_mean) * (x.1 - g_mean))
        .sum::<f64>()
        / (n_g - 1) as f64;

    let mut within_terms = vec![0.0; max_g];
    for (&p, &g) in tree_preds.iter().zip(group_ids.iter()) {
        let c = group_counts[g];
        if c >= 2 {
            let gm = group_sums[g] / c as f64;
            within_terms[g] += (p - gm) * (p - gm);
        }
    }
    let mut var_within_sum = 0.0;
    for &(g, _, c) in &valid_groups {
        var_within_sum += within_terms[g] / (c * (c - 1)) as f64;
    }
    let var_within = var_within_sum / n_g as f64;

    // Empirical Bayes positive variance estimator (avoids collapsing SE when finite-G noise makes diff <= 0)
    let raw = var_between - var_within;
    let var_est = if raw > 0.0 {
        raw
    } else {
        (0.5 * var_between).max(1e-16)
    };
    (overall_mean, var_est)
}

/// Computes Wager-Hastie-Efron (2014) Infinitesimal Jackknife (IJ) variance, optionally cluster-robust.
///
/// `tree_preds` has length `B`; `trees` contains `oob_excluded` (the subsample/half-sample indices).
pub fn infinitesimal_jackknife_variance(
    tree_preds: &[f64],
    trees: &[Tree],
    n_obs: usize,
    clusters: Option<&ClusterIndex>,
) -> f64 {
    let b_len = tree_preds.len();
    if b_len < 4 || trees.len() != b_len || n_obs < 2 {
        return f64::NAN;
    }
    let mean_pred = tree_preds.iter().sum::<f64>() / b_len as f64;
    let mut centered = vec![0.0; b_len];
    let mut var_trees = 0.0;
    for (b, &p) in tree_preds.iter().enumerate() {
        let d = p - mean_pred;
        centered[b] = d;
        var_trees += d * d;
    }
    var_trees /= (b_len - 1) as f64;

    // Cov_b(N_ib, tau_b) = (1 / B) * sum_b N_ib * (tau_b - tau_bar)
    // Cluster sampling has one inclusion indicator per cluster, independent of size.
    let units = clusters.map_or(n_obs, |c| c.members.len());
    let mut cov_sum = vec![0.0; units];
    let mut included = 0usize;
    for (tree, d) in trees.iter().zip(centered) {
        if let Some(cl) = clusters {
            for (sum, members) in cov_sum.iter_mut().zip(&cl.members) {
                if !tree.is_oob(members[0]) {
                    *sum += d;
                    included += 1;
                }
            }
        } else {
            included += tree.n_excluded;
            for (block, &word) in tree.oob_bitset.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    cov_sum[block * 64 + bits.trailing_zeros() as usize] += d;
                    bits &= bits - 1;
                }
            }
        }
    }
    let b = b_len as f64;
    let frac = included as f64 / b / units as f64;
    if !(0.0..1.0).contains(&frac) || frac == 0.0 {
        return f64::NAN;
    }
    let raw = cov_sum.iter().map(|s| (s / b).powi(2)).sum::<f64>();
    let bias = units as f64 * frac * (1.0 - frac) * var_trees / b;
    ((raw - bias) / (1.0 - frac).powi(2)).max(0.0)
}

/// Computes minimum valid child size given `cfg.min_node_size` and `cfg.alpha`.
#[inline]
pub fn min_child_size(n_parent: usize, cfg: &ForestConfig) -> usize {
    let alpha_min = (n_parent as f64 * cfg.alpha).ceil() as usize;
    cfg.min_node_size.max(alpha_min).max(1)
}
