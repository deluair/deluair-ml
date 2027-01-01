//! Athey & Wager (2021) Exact Depth-$k$ Optimal Policy-Assignment Trees (`policy_tree`).

use crate::error::{CausalForestError, Result};

/// Node in an optimal policy-assignment decision tree.
#[derive(Debug, Clone, PartialEq)]
pub enum PolicyNode {
    /// Leaf node assigning a single action `action in 0..n_actions`.
    Leaf {
        /// Assigned action index.
        action: usize,
    },
    /// Internal decision node routing `x[split_var] <= split_val` left, else right.
    Split {
        /// Splitting feature index.
        split_var: usize,
        /// Split threshold (`<=` goes left).
        split_val: f64,
        /// Left subtree.
        left: Box<PolicyNode>,
        /// Right subtree.
        right: Box<PolicyNode>,
    },
}

/// Fitted exact depth-$k$ Optimal Policy Tree (Athey & Wager 2021).
#[derive(Debug, Clone)]
pub struct PolicyTree {
    /// Root decision node.
    pub root: PolicyNode,
    /// Maximum depth `d` of this policy tree.
    pub depth: usize,
    /// Number of actions `K`.
    pub n_actions: usize,
    /// Number of covariates `p`.
    pub n_features: usize,
    /// Total reward `sum_i Gamma[i, pi(X_i)]` achieved on the training sample.
    pub total_reward: f64,
    /// Average reward per unit `total_reward / n`.
    pub mean_reward: f64,
}

impl PolicyTree {
    /// Predicts optimal action `pi(x)` for a single covariate row.
    #[inline]
    pub fn predict_row(&self, x: &[f64]) -> usize {
        let mut cur = &self.root;
        loop {
            match cur {
                PolicyNode::Leaf { action } => return *action,
                PolicyNode::Split {
                    split_var,
                    split_val,
                    left,
                    right,
                } => {
                    if x[*split_var] <= *split_val {
                        cur = left;
                    } else {
                        cur = right;
                    }
                }
            }
        }
    }

    /// Predicts optimal actions `pi(X_i)` for all rows of `x_test`.
    pub fn predict(&self, x_test: &[Vec<f64>]) -> Result<Vec<usize>> {
        if x_test.is_empty() {
            return Err(CausalForestError::InvalidInput(
                "x_test must not be empty".to_string(),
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
            if row.iter().any(|v| !v.is_finite()) {
                return Err(CausalForestError::InvalidInput(format!(
                    "nonfinite policy row {r}"
                )));
            }
            out.push(self.predict_row(row));
        }
        Ok(out)
    }
}

/// Configuration for [`fit_policy_tree`].
#[derive(Debug, Clone)]
pub struct PolicyTreeConfig {
    /// Tree depth (`0..=64` supported for exact global optimization; default `2`).
    pub depth: usize,
    /// Minimum observations per terminal leaf (`>= 1`, default `1`).
    pub min_node_size: usize,
    /// Candidate split thinning step (`1` = exact search over all unique thresholds; `> 1` = hybrid step).
    pub split_step: usize,
}

impl Default for PolicyTreeConfig {
    fn default() -> Self {
        Self {
            depth: 2,
            min_node_size: 1,
            split_step: 1,
        }
    }
}

/// Converts binary-treatment doubly-robust CATE scores `Gamma_i` into a 2-column reward matrix
/// `[[0.0, Gamma_i], ...]` (or centered `[[-0.5*Gamma_i, 0.5*Gamma_i], ...]`) for [`fit_policy_tree`].
pub fn binary_rewards_from_dr(dr_scores: &[f64]) -> Vec<Vec<f64>> {
    dr_scores.iter().map(|&g| vec![0.0, g]).collect()
}

/// Fits an exact globally optimal depth-$k$ Policy Tree maximizing `sum_i gamma[i][pi(X_i)]`
/// using regret-monotonicity branch-and-bound dynamic programming.
pub fn fit_policy_tree(
    x: &[Vec<f64>],
    gamma: &[Vec<f64>],
    cfg: PolicyTreeConfig,
) -> Result<PolicyTree> {
    let n = x.len();
    if n == 0 || gamma.len() != n {
        return Err(CausalForestError::DimensionMismatch(
            "X and gamma must have the same non-zero row count".to_string(),
        ));
    }
    if cfg.depth > 64 {
        return Err(CausalForestError::InvalidInput(format!(
            "exact policy_tree supports depth 0..=64 (got {})",
            cfg.depth
        )));
    }
    if cfg.min_node_size == 0 || cfg.split_step == 0 {
        return Err(CausalForestError::InvalidInput(
            "min_node_size and split_step must be >= 1".to_string(),
        ));
    }
    let p = x[0].len();
    let k = gamma[0].len();
    if p == 0 || k < 2 {
        return Err(CausalForestError::InvalidInput(
            "policy_tree requires p >= 1 features and K >= 2 actions".to_string(),
        ));
    }

    let mut flat_x_cols = vec![vec![0.0; n]; p];
    for (i, row) in x.iter().enumerate() {
        if row.len() != p {
            return Err(CausalForestError::DimensionMismatch(format!(
                "X row {i} len != {p}"
            )));
        }
        for (j, &v) in row.iter().enumerate() {
            if !v.is_finite() {
                return Err(CausalForestError::InvalidInput(format!(
                    "non-finite X[{i}][{j}]"
                )));
            }
            flat_x_cols[j][i] = v;
        }
    }

    // Regret transformation: regret[i][a] = max_{a'} gamma[i][a'] - gamma[i][a] >= 0
    let mut regrets = vec![0.0; n * k];
    let mut max_reward_sum = 0.0;
    for (i, row) in gamma.iter().enumerate() {
        if row.len() != k {
            return Err(CausalForestError::DimensionMismatch(format!(
                "gamma row {i} len != {k}"
            )));
        }
        let mut row_max = f64::NEG_INFINITY;
        for &v in row {
            if !v.is_finite() {
                return Err(CausalForestError::InvalidInput(format!(
                    "non-finite gamma[{i}]"
                )));
            }
            if v > row_max {
                row_max = v;
            }
        }
        max_reward_sum += row_max;
        for (a, &v) in row.iter().enumerate() {
            regrets[i * k + a] = row_max - v;
        }
    }

    if !max_reward_sum.is_finite() || !regrets.iter().sum::<f64>().is_finite() {
        return Err(CausalForestError::NumericalFailure(
            "reward range overflow".into(),
        ));
    }

    // Pre-sort observation indices per feature j once
    let mut sorted_by_feat: Vec<Vec<usize>> = Vec::with_capacity(p);
    for col in &flat_x_cols {
        let mut ord: Vec<usize> = (0..n).collect();
        ord.sort_by(|&a, &b| col[a].total_cmp(&col[b]));
        sorted_by_feat.push(ord);
    }

    let subset_all: Vec<usize> = (0..n).collect();
    let (_, root) = solve_exact(
        &subset_all,
        &sorted_by_feat,
        &flat_x_cols,
        &regrets,
        k,
        cfg.depth,
        cfg.min_node_size,
        cfg.split_step,
        f64::INFINITY,
    );

    let mut tree = PolicyTree {
        root,
        depth: cfg.depth,
        n_actions: k,
        n_features: p,
        total_reward: 0.,
        mean_reward: 0.,
    };
    tree.total_reward = x
        .iter()
        .zip(gamma)
        .map(|(row, rewards)| rewards[tree.predict_row(row)])
        .sum();
    tree.mean_reward = tree.total_reward / n as f64;
    Ok(tree)
}

fn solve_depth0(subset: &[usize], regrets: &[f64], k: usize) -> (f64, usize) {
    let mut sums = vec![0.0; k];
    for &i in subset {
        let off = i * k;
        for a in 0..k {
            sums[a] += regrets[off + a];
        }
    }
    let mut best_a = 0usize;
    let mut best_r = sums[0];
    for (a, &r) in sums.iter().enumerate().skip(1) {
        if r < best_r {
            best_r = r;
            best_a = a;
        }
    }
    (best_r, best_a)
}

#[allow(clippy::too_many_arguments)]
fn solve_depth1(
    subset: &[usize],
    sorted_by_feat: &[Vec<usize>],
    x_cols: &[Vec<f64>],
    regrets: &[f64],
    k: usize,
    min_node_size: usize,
    split_step: usize,
) -> (f64, PolicyNode) {
    let n_sub = subset.len();
    let (mut best_r, best_a0) = solve_depth0(subset, regrets, k);
    let mut best_node = PolicyNode::Leaf { action: best_a0 };

    if n_sub < min_node_size.saturating_mul(2) {
        return (best_r, best_node);
    }

    let mut total_r = vec![0.0; k];
    for &i in subset {
        let off = i * k;
        for a in 0..k {
            total_r[a] += regrets[off + a];
        }
    }

    let mut left_r = vec![0.0; k];
    for (var, ord) in sorted_by_feat.iter().enumerate() {
        let col = &x_cols[var];
        left_r.fill(0.0);
        let mut distinct_step = 0usize;
        for pos in 0..(n_sub - 1) {
            let idx = ord[pos];
            let off = idx * k;
            for a in 0..k {
                left_r[a] += regrets[off + a];
            }
            let l_n = pos + 1;
            let r_n = n_sub - l_n;
            let xi = col[idx];
            let xn = col[ord[pos + 1]];
            if xi >= xn {
                continue;
            }
            distinct_step += 1;
            if split_step > 1
                && !distinct_step.is_multiple_of(split_step)
                && (split_step < n_sub - l_n)
            {
                continue;
            }
            if l_n < min_node_size || r_n < min_node_size {
                continue;
            }
            let mut l_best_a = 0usize;
            let mut l_best_r = left_r[0];
            let mut r_best_a = 0usize;
            let mut r_best_r = total_r[0] - left_r[0];
            for a in 1..k {
                if left_r[a] < l_best_r {
                    l_best_r = left_r[a];
                    l_best_a = a;
                }
                let rr = total_r[a] - left_r[a];
                if rr < r_best_r {
                    r_best_r = rr;
                    r_best_a = a;
                }
            }
            let cand_r = l_best_r + r_best_r;
            if cand_r < best_r {
                best_r = cand_r;
                best_node = PolicyNode::Split {
                    split_var: var,
                    split_val: {
                        let m = xi.midpoint(xn);
                        if m < xn {
                            m
                        } else {
                            xi
                        }
                    },
                    left: Box::new(PolicyNode::Leaf { action: l_best_a }),
                    right: Box::new(PolicyNode::Leaf { action: r_best_a }),
                };
            }
        }
    }
    (best_r, best_node)
}

#[allow(clippy::too_many_arguments)]
fn solve_exact(
    subset: &[usize],
    sorted_by_feat: &[Vec<usize>],
    x_cols: &[Vec<f64>],
    regrets: &[f64],
    k: usize,
    depth: usize,
    min_node_size: usize,
    split_step: usize,
    budget: f64,
) -> (f64, PolicyNode) {
    if depth == 0 || subset.len() < min_node_size.saturating_mul(2) {
        let (r, a) = solve_depth0(subset, regrets, k);
        return (r, PolicyNode::Leaf { action: a });
    }
    if depth == 1 {
        return solve_depth1(
            subset,
            sorted_by_feat,
            x_cols,
            regrets,
            k,
            min_node_size,
            split_step,
        );
    }

    // Each subtree may stop early, so a stump provides a sufficient initial bound.
    let (mut best_r, mut best_node) = solve_depth1(
        subset,
        sorted_by_feat,
        x_cols,
        regrets,
        k,
        min_node_size,
        split_step,
    );
    best_r = best_r.min(budget);
    if best_r <= 0. {
        return (best_r, best_node);
    }
    let n_sub = subset.len();
    let max_idx = subset.iter().copied().max().unwrap_or(0) + 1;
    let mut is_left = vec![false; max_idx];
    let p = sorted_by_feat.len();

    let mut left_sorted = vec![Vec::new(); p];
    let mut right_sorted = vec![Vec::new(); p];
    for (var, ord) in sorted_by_feat.iter().enumerate() {
        is_left.fill(false);
        let col = &x_cols[var];
        let mut distinct_step = 0usize;
        for pos in 0..(n_sub - 1) {
            let idx = ord[pos];
            is_left[idx] = true;
            let l_n = pos + 1;
            let r_n = n_sub - l_n;
            let xi = col[idx];
            let xn = col[ord[pos + 1]];
            if xi >= xn {
                continue;
            }
            distinct_step += 1;
            if split_step > 1
                && !distinct_step.is_multiple_of(split_step)
                && (split_step < n_sub - l_n)
            {
                continue;
            }
            if l_n < min_node_size || r_n < min_node_size {
                continue;
            }

            // Build L and R index slices and filtered sorted feature lists

            let left_sub = &ord[..=pos];
            let right_sub = &ord[(pos + 1)..];

            for fj in 0..p {
                left_sorted[fj].clear();
                right_sorted[fj].clear();
                for &id in &sorted_by_feat[fj] {
                    if is_left[id] {
                        left_sorted[fj].push(id);
                    } else {
                        right_sorted[fj].push(id);
                    }
                }
            }

            let (r_left, left_tree) = solve_exact(
                left_sub,
                &left_sorted,
                x_cols,
                regrets,
                k,
                depth - 1,
                min_node_size,
                split_step,
                best_r,
            );
            if r_left >= best_r {
                // Under min_node_size == 1 and exact search, regret(L) is monotone non-decreasing as L grows!
                if min_node_size == 1 && split_step == 1 {
                    break;
                }
                continue;
            }
            let rem_budget = best_r - r_left;
            let (r_right, right_tree) = solve_exact(
                right_sub,
                &right_sorted,
                x_cols,
                regrets,
                k,
                depth - 1,
                min_node_size,
                split_step,
                rem_budget,
            );
            let total = r_left + r_right;
            if total < best_r {
                best_r = total;
                best_node = PolicyNode::Split {
                    split_var: var,
                    split_val: {
                        let m = xi.midpoint(xn);
                        if m < xn {
                            m
                        } else {
                            xi
                        }
                    },
                    left: Box::new(left_tree),
                    right: Box::new(right_tree),
                };
            }
        }
    }

    (best_r, best_node)
}
