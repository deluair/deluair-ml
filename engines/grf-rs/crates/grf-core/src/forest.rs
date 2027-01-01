use crate::{Matrix, Result};
use rayon::prelude::*;

/// A node's estimating equation expressed as gradient pseudo-outcomes.
/// Return an error for unidentified nodes to stop splitting locally.
pub trait Moment: Sync {
    fn dimensions(&self) -> usize {
        1
    }
    /// Fill one contiguous vector per row, in the order supplied.
    fn gradient(&self, rows: &[usize], out: &mut [f64]) -> Result<()>;
    /// The splitter can lend this buffer for node-local matrix solves.
    fn gradient_with_scratch(
        &self,
        rows: &[usize],
        out: &mut [f64],
        _scratch: &mut Vec<f64>,
    ) -> Result<()> {
        self.gradient(rows, out)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub trees: usize,
    /// Minimum number of structure observations in either child.
    pub min_leaf: usize,
    /// Features drawn without replacement per node. Zero selects ceil(sqrt(p)).
    pub mtry: usize,
    pub max_depth: usize,
    pub seed: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            trees: 500,
            min_leaf: 5,
            mtry: 0,
            max_depth: 32,
            seed: 1,
        }
    }
}

#[derive(Debug, PartialEq)]
enum Node {
    Leaf {
        start: usize,
        len: usize,
    },
    Split {
        feature: usize,
        cut: f64,
        left: usize,
        right: usize,
    },
}

#[derive(Debug, PartialEq)]
pub struct Tree {
    /// Sorted union of structure and estimation clusters.
    pub groups: Vec<usize>,
    nodes: Vec<Node>,
    observations: Vec<usize>,
}

impl Tree {
    pub fn is_oob(&self, group: usize) -> bool {
        self.groups.binary_search(&group).is_err()
    }

    /// Query a valid row with the training feature layout.
    pub fn leaf(&self, x: Matrix, i: usize) -> &[usize] {
        match self.nodes[self.leaf_index(x, i)] {
            Node::Leaf { start, len } => &self.observations[start..start + len],
            _ => unreachable!(),
        }
    }
    pub(crate) fn summaries(&self, f: impl Fn(&[usize]) -> [f64; 2]) -> Vec<[f64; 2]> {
        self.nodes
            .iter()
            .map(|node| match *node {
                Node::Leaf { start, len } => f(&self.observations[start..start + len]),
                _ => [0.; 2],
            })
            .collect()
    }
    pub(crate) fn leaf_index(&self, x: Matrix, i: usize) -> usize {
        let mut index = 0;
        loop {
            match self.nodes[index] {
                Node::Leaf { .. } => return index,
                Node::Split {
                    feature,
                    cut,
                    left,
                    right,
                } => {
                    index = if x.at(i, feature) <= cut { left } else { right };
                }
            }
        }
    }
}

#[derive(Debug, PartialEq)]
pub struct Forest {
    pub trees: Vec<Tree>,
}

// SplitMix64, with multiply-high rejection to sample bounded indices.
pub(crate) struct Rng(pub(crate) u64);
impl Rng {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    pub(crate) fn sample(&mut self, indices: &mut [usize], count: usize) {
        for i in 0..count {
            let range = (indices.len() - i) as u64;
            loop {
                let product = self.next() as u128 * range as u128;
                let low = product as u64;
                if low >= range || low >= range.wrapping_neg() % range {
                    indices.swap(i, i + ((product >> 64) as usize));
                    break;
                }
            }
        }
    }
}

struct Clusters {
    offsets: Vec<usize>,
    rows: Vec<usize>,
}
impl Clusters {
    fn new(ids: &[usize]) -> Result<Self> {
        let &max = ids.iter().max().ok_or("empty cluster IDs")?;
        if max >= ids.len() || max < 3 {
            return Err("need at least four dense clusters");
        }
        let mut offsets = vec![0; max + 2];
        for &g in ids {
            offsets[g + 1] += 1;
        }
        for g in 0..=max {
            if offsets[g + 1] == 0 {
                return Err("cluster IDs must be dense from zero");
            }
            offsets[g + 1] += offsets[g];
        }
        let mut rows = vec![0; ids.len()];
        let mut cursor = offsets.clone();
        for (i, &g) in ids.iter().enumerate() {
            rows[cursor[g]] = i;
            cursor[g] += 1;
        }
        Ok(Self { offsets, rows })
    }
    fn gather(&self, groups: &[usize], dest: &mut Vec<usize>) {
        dest.clear();
        dest.reserve(
            groups
                .iter()
                .map(|&g| self.offsets[g + 1] - self.offsets[g])
                .sum(),
        );
        for &g in groups {
            dest.extend_from_slice(&self.rows[self.offsets[g]..self.offsets[g + 1]]);
        }
    }
}

fn partition(rows: &mut [usize], col: &[f64], cut: f64) -> usize {
    let mut k = 0;
    for i in 0..rows.len() {
        if col[rows[i]] <= cut {
            rows.swap(i, k);
            k += 1;
        }
    }
    k
}

#[derive(Default)]
struct Scratch {
    groups: Vec<usize>,
    structure: Vec<usize>,
    split: Splitter,
}

#[derive(Default)]
struct Splitter {
    features: Vec<usize>,
    labels: Vec<f64>,
    scratch: Vec<f64>,
    order: Vec<(f64, usize)>,
    total: Vec<f64>,
    prefix: Vec<f64>,
    sorted_x: Vec<f64>,
    sorted_y: Vec<f64>,
}

/// Best scalar CART cut on a sorted feature and correspondingly sorted
/// gradient labels. Return the left-child size and gain. Zero means no cut.
/// The parent mean is shared across all candidate features.
#[inline]
pub fn scalar_split(x: &[f64], labels: &[f64], mean: f64, min_leaf: usize) -> (usize, f64) {
    let n = x.len();
    if min_leaf == 0 || min_leaf > n / 2 || labels.len() != n || x[0] == x[n - 1] {
        return (0, 0.);
    }
    let end = n - min_leaf;
    let mut sum = labels[..min_leaf - 1].iter().sum::<f64>();
    let mut best = [0.; 4];
    let mut left = [0; 4];
    // Independent maxima break the loop-carried comparison dependency.
    // Skip four tied positions together on discrete covariates.
    let mut j = min_leaf - 1;
    while j + 4 <= end {
        let values = &labels[j..j + 4];
        let keys = &x[j..=j + 4];
        if keys[0] == keys[4] {
            for &v in values {
                sum += v;
            }
        } else {
            for l in 0..4 {
                sum += values[l];
                let k = j + l + 1;
                let diff = sum - k as f64 * mean;
                let score = diff * diff / (k as f64 * (n - k) as f64);
                if (keys[l] < keys[l + 1]) & (score > best[l]) {
                    best[l] = score;
                    left[l] = k;
                }
            }
        }
        j += 4;
    }
    for l in 1..4 {
        if best[l] > best[0] || (best[l] == best[0] && left[l] < left[0]) {
            best[0] = best[l];
            left[0] = left[l];
        }
    }
    for i in j..end {
        sum += labels[i];
        let k = i + 1;
        let diff = sum - k as f64 * mean;
        let score = diff * diff / (k as f64 * (n - k) as f64);
        if x[i] < x[k] && score > best[0] {
            best[0] = score;
            left[0] = k;
        }
    }
    (left[0], best[0] * n as f64)
}

fn midpoint(lo: f64, hi: f64) -> f64 {
    let mid = lo * 0.5 + hi * 0.5;
    if mid >= lo && mid < hi {
        mid
    } else {
        lo
    }
}

struct Builder<'a, M> {
    x: Matrix<'a>,
    moment: &'a M,
    cfg: Config,
    rng: Rng,
    buf: &'a mut Splitter,
    nodes: Vec<Node>,
}

impl<M: Moment> Builder<'_, M> {
    fn split(&mut self, rows: &[usize]) -> Option<(usize, f64)> {
        let d = self.moment.dimensions();
        let b = &mut self.buf;
        b.labels.resize(d * rows.len(), 0.);
        self.moment
            .gradient_with_scratch(rows, &mut b.labels, &mut b.scratch)
            .ok()?;
        b.total.resize(d, 0.);
        b.total.fill(0.);
        for values in b.labels.chunks_exact(d) {
            for (sum, v) in b.total.iter_mut().zip(values) {
                *sum += v;
            }
        }
        if !b.total.iter().all(|v| v.is_finite()) {
            return None;
        }
        b.prefix.resize(d, 0.);
        let mut best = 0.;
        let mut split = None;
        self.rng.sample(&mut b.features, self.cfg.mtry);
        for &feature in &b.features[..self.cfg.mtry] {
            let col = self.x.col(feature);
            b.order.clear();
            b.order
                .extend(rows.iter().enumerate().map(|(k, &i)| (col[i], k)));
            b.order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            if d == 1 {
                b.sorted_x.clear();
                b.sorted_y.clear();
                b.sorted_x.extend(b.order.iter().map(|v| v.0));
                b.sorted_y.extend(b.order.iter().map(|v| b.labels[v.1]));
                let (k, gain) = scalar_split(
                    &b.sorted_x,
                    &b.sorted_y,
                    b.total[0] / rows.len() as f64,
                    self.cfg.min_leaf,
                );
                if gain > best {
                    best = gain;
                    split = Some((feature, midpoint(b.sorted_x[k - 1], b.sorted_x[k])));
                }
                continue;
            }
            b.prefix.fill(0.);
            for k in 1..=rows.len() - self.cfg.min_leaf {
                let (lo, j) = b.order[k - 1];
                let hi = b.order[k].0;
                for (v, w) in b.prefix.iter_mut().zip(&b.labels[j * d..j * d + d]) {
                    *v += w;
                }
                if k < self.cfg.min_leaf || lo == hi {
                    continue;
                }
                // Squared child mean separation times n_left*n_right/n.
                let frac = k as f64 / rows.len() as f64;
                let gain = b
                    .prefix
                    .iter()
                    .zip(&b.total)
                    .map(|(s, t)| (s - frac * t).powi(2))
                    .sum::<f64>()
                    / (k as f64 * (1. - frac));
                if gain > best {
                    let cut = midpoint(lo, hi);
                    best = gain;
                    split = Some((feature, cut));
                }
            }
        }
        split
    }

    fn grow(
        &mut self,
        rows: &mut [usize],
        honest: &mut [usize],
        start: usize,
        depth: usize,
    ) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(Node::Leaf {
            start,
            len: honest.len(),
        });
        if depth >= self.cfg.max_depth || rows.len() / 2 < self.cfg.min_leaf || honest.len() < 2 {
            return idx;
        }
        if let Some((feature, cut)) = self.split(rows) {
            let col = self.x.col(feature);
            let h = partition(honest, col, cut);
            // Collapse the parent when either child has no estimation support.
            if h == 0 || h == honest.len() {
                return idx;
            }
            let s = partition(rows, col, cut);
            let (rl, rr) = rows.split_at_mut(s);
            let (hl, hr) = honest.split_at_mut(h);
            let left = self.grow(rl, hl, start, depth + 1);
            let right = self.grow(rr, hr, start + h, depth + 1);
            self.nodes[idx] = Node::Split {
                feature,
                cut,
                left,
                right,
            };
        }
        idx
    }
}

/// Draw floor(G/2) clusters per tree, without replacement. Assign the first
/// floor(G/4) to structure and the remainder exclusively to estimation.
pub fn fit(x: Matrix, clusters: &[usize], mut cfg: Config, moment: &impl Moment) -> Result<Forest> {
    if x.n != clusters.len()
        || x.p == 0
        || cfg.trees == 0
        || cfg.min_leaf == 0
        || cfg.mtry > x.p
        || cfg.max_depth > 128
        || moment.dimensions() == 0
        || moment.dimensions().checked_mul(x.n).is_none()
    {
        return Err("invalid forest dimensions or configuration");
    }
    if cfg.mtry == 0 {
        cfg.mtry = (x.p as f64).sqrt().ceil() as usize;
    }
    let index = Clusters::new(clusters)?;
    let count = index.offsets.len() - 1;
    let sample = count / 2;
    let trees = (0..cfg.trees)
        .into_par_iter()
        .map_init(Scratch::default, |scratch, t| {
            let mut rng = Rng(Rng(cfg.seed.wrapping_add(t as u64)).next());
            scratch.groups.clear();
            scratch.groups.extend(0..count);
            rng.sample(&mut scratch.groups, sample);
            let mut groups = scratch.groups[..sample].to_vec();
            let mut observations = Vec::new();
            index.gather(&groups[..sample / 2], &mut scratch.structure);
            index.gather(&groups[sample / 2..], &mut observations);
            groups.sort_unstable();
            scratch.split.features.clear();
            scratch.split.features.extend(0..x.p);
            let mut builder = Builder {
                x,
                moment,
                cfg,
                rng,
                buf: &mut scratch.split,
                nodes: Vec::new(),
            };
            builder.grow(&mut scratch.structure, &mut observations, 0, 0);
            Tree {
                groups,
                nodes: builder.nodes,
                observations,
            }
        })
        .collect();
    Ok(Forest { trees })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[derive(Default)]
    struct Coordinate(Mutex<Vec<usize>>);
    impl Moment for Coordinate {
        fn dimensions(&self) -> usize {
            2
        }
        fn gradient(&self, rows: &[usize], out: &mut [f64]) -> Result<()> {
            self.0.lock().unwrap().extend_from_slice(rows);
            for (&i, z) in rows.iter().zip(out.as_chunks_mut::<2>().0) {
                z[0] = 0.;
                z[1] = (i % 2) as f64;
            }
            Ok(())
        }
    }

    #[test]
    fn cluster_honesty_and_vector_gradient() {
        let ids: Vec<_> = (0..64).map(|i| i / 2).collect();
        let bits: Vec<_> = (0..64).map(|i| (i % 2) as f64).collect();
        let x = Matrix::new(&bits, 64).unwrap();
        let moment = Coordinate::default();
        let cfg = Config {
            trees: 1,
            ..Config::default()
        };
        let forest = fit(x, &ids, cfg, &moment).unwrap();
        let tree = &forest.trees[0];
        assert_eq!(tree.groups.len(), 16);
        assert!(tree.groups.windows(2).all(|p| p[0] < p[1]));
        assert_eq!(tree.observations.len(), 16);
        let used = moment.0.into_inner().unwrap();
        assert_eq!(used.len(), 16);
        for i in used {
            assert!(!tree.is_oob(ids[i]));
            assert!(tree.observations.iter().all(|&j| ids[i] != ids[j]));
        }
        for i in 0..64 {
            let leaf = tree.leaf(x, i);
            assert_eq!(leaf.len(), 8);
            assert!(leaf
                .iter()
                .all(|&j| bits[i] == bits[j] && !tree.is_oob(ids[j])));
        }
    }

    #[test]
    fn prune_empty_honest_child() {
        let x = Matrix::new(&[0., 1., 0., 0.], 4).unwrap();
        let mut scratch = Splitter {
            features: vec![0],
            ..Default::default()
        };
        let mut builder = Builder {
            x,
            moment: &Coordinate::default(),
            cfg: Config {
                min_leaf: 1,
                mtry: 1,
                ..Config::default()
            },
            rng: Rng(7),
            buf: &mut scratch,
            nodes: Vec::new(),
        };
        assert_eq!(builder.split(&[0, 1]), Some((0, 0.5)));
        builder.grow(&mut [0, 1], &mut [2, 3], 0, 0);
        assert_eq!(builder.nodes, [Node::Leaf { start: 0, len: 2 }]);
    }

    #[test]
    fn reproducible_across_pools_and_reject_sparse_groups() {
        let ids: Vec<_> = (0..64).collect();
        let features: Vec<_> = (0..192).map(|i| (i % 11) as f64).collect();
        let x = Matrix::new(&features, 64).unwrap();
        let cfg = Config {
            trees: 32,
            min_leaf: 2,
            ..Config::default()
        };
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| fit(x, &ids, cfg, &Coordinate::default()).unwrap())
        };
        assert_eq!(run(1), run(3));
        let mut sparse = ids;
        sparse[1] = 0;
        assert!(fit(x, &sparse, cfg, &Coordinate::default()).is_err());
    }
}

#[test]
fn scalar_cut_matches_exhaustive_with_ties_and_tails() {
    for n in 2..100 {
        let x: Vec<_> = (0..n).map(|i| (i / 3) as f64).collect();
        let y: Vec<_> = (0..n).map(|i| (i % 5) as f64).collect();
        let mean = y.iter().sum::<f64>() / n as f64;
        for min in 1..=n / 2 {
            let mut expected = (0, 0.);
            for k in min..=n - min {
                if x[k - 1] == x[k] {
                    continue;
                }
                let diff = y[..k].iter().sum::<f64>() - k as f64 * mean;
                let gain = diff * diff / ((k * (n - k)) as f64);
                if gain > expected.1 {
                    expected = (k, gain);
                }
            }
            assert_eq!(
                scalar_split(&x, &y, mean, min),
                (expected.0, expected.1 * n as f64)
            );
        }
    }
}
