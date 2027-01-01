//! Exact empirical welfare maximization over axis-aligned decision trees.
use crate::{Matrix, Result};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Cross-fitted outcome regressions and treatment probabilities must use the
/// same column order. Actions are zero based. Output is column major.
pub fn dr_rewards(y: &[f64], action: &[usize], mu: Matrix, propensity: Matrix) -> Result<Vec<f64>> {
    if y.len() != mu.n
        || action.len() != mu.n
        || mu.n != propensity.n
        || mu.p != propensity.p
        || mu.p < 2
    {
        return Err("incompatible DR dimensions");
    }
    let mut scores = mu.data.to_vec();
    for (i, &a) in action.iter().enumerate() {
        let mut sum = 0.;
        for j in 0..mu.p {
            let e = propensity.at(i, j);
            if !(0. < e && e < 1.) {
                return Err("DR requires overlap");
            }
            sum += e;
        }
        if a >= mu.p || (sum - 1.).abs() > 1e-10 {
            return Err("invalid treatment or probability vector");
        }
        let r = &mut scores[a * mu.n + i];
        *r += (y[i] - *r) / propensity.at(i, a);
        if !r.is_finite() {
            return Err("nonfinite DR score");
        }
    }
    Ok(scores)
}

#[derive(Debug)]
pub enum Node {
    Action(usize),
    Split {
        feature: usize,
        threshold: f64,
        children: Box<[Node; 2]>,
    },
}
impl Node {
    fn action(&self, x: Matrix, i: usize) -> usize {
        let mut node = self;
        loop {
            match node {
                Self::Action(a) => return *a,
                Self::Split {
                    feature,
                    threshold,
                    children,
                } => node = &children[usize::from(x.at(i, *feature) > *threshold)],
            }
        }
    }
}

#[derive(Debug)]
pub struct Policy {
    pub root: Node,
    /// Sum of the chosen rewards on the training sample.
    pub value: f64,
    features: usize,
}
impl Policy {
    pub fn predict(&self, x: Matrix) -> Result<Vec<usize>> {
        if x.p != self.features {
            return Err("wrong policy feature count");
        }
        Ok((0..x.n).map(|i| self.root.action(x, i)).collect())
    }
}

// Two f64 lanes per pair for contiguous SIMD accumulation, including the
// common binary case. An unused final lane carries infinite regret.
type Pair = [f64; 2];
struct Search<'a> {
    x: Matrix<'a>,
    regret: Vec<Pair>,
    stride: usize,
}
// Store only the best decision during search. Replaying the winning
// subproblems allocates nodes only for the returned policy.
enum Decision {
    Leaf(usize),
    Cut(usize, usize),
}
struct Fit {
    cost: f64,
    decision: Decision,
}
#[derive(Default)]
struct Scratch {
    order: Vec<usize>,
    total: Vec<Pair>,
    suffix: Vec<f64>,
}

impl Search<'_> {
    #[inline]
    fn add(&self, total: &mut [Pair], i: usize) {
        let j = i * self.stride;
        for (s, r) in total.iter_mut().zip(&self.regret[j..j + self.stride]) {
            s[0] += r[0];
            s[1] += r[1];
        }
    }
    // Scan each choice of threshold once. Independent forward and reverse
    // sums avoid recovering small child totals by cancellation.
    fn stump(&self, order: &[usize], s: &mut Scratch, depth: usize) -> Fit {
        let n = order.len() / self.x.p;
        s.total.resize(self.stride, [0.; 2]);
        s.total.fill([0.; 2]);
        for &i in &order[..n] {
            self.add(&mut s.total, i)
        }
        let (mut cost, a) = minimum(&s.total);
        let mut decision = Decision::Leaf(a);
        if cost > 0. && depth > 0 && n > 1 {
            s.suffix.resize(n, 0.);
            'features: for (j, rows) in order.chunks_exact(n).enumerate() {
                let col = self.x.col(j);
                if col[rows[0]] == col[rows[n - 1]] {
                    continue;
                }
                s.total.fill([0.; 2]);
                for k in (1..n).rev() {
                    self.add(&mut s.total, rows[k]);
                    if col[rows[k - 1]] < col[rows[k]] {
                        s.suffix[k] = minimum(&s.total).0
                    }
                }
                s.total.fill([0.; 2]);
                for k in 1..n {
                    self.add(&mut s.total, rows[k - 1]);
                    let t = col[rows[k - 1]];
                    if t == col[rows[k]] {
                        continue;
                    }
                    let (l, _) = minimum(&s.total);
                    let r = s.suffix[k];
                    if l + r < cost {
                        cost = l + r;
                        decision = Decision::Cut(j, k);
                        if cost == 0. {
                            break 'features;
                        }
                    }
                }
            }
        }
        Fit { cost, decision }
    }

    fn build(
        &self,
        order: &[usize],
        decision: Decision,
        depth: usize,
        work: &mut [Scratch],
    ) -> Node {
        match decision {
            Decision::Leaf(a) => Node::Action(a),
            Decision::Cut(feature, k) => {
                let (here, rest) = work.split_first_mut().unwrap();
                let (threshold, left, right) = self.partition(order, feature, k, here);
                let children = [left, right].map(|rows| {
                    let fit = self.solve(rows, depth - 1, f64::INFINITY, rest).unwrap();
                    self.build(rows, fit.decision, depth - 1, rest)
                });
                Node::Split {
                    feature,
                    threshold,
                    children: Box::new(children),
                }
            }
        }
    }

    fn solve(
        &self,
        order: &[usize],
        depth: usize,
        budget: f64,
        work: &mut [Scratch],
    ) -> Option<Fit> {
        let (here, rest) = work.split_first_mut().unwrap();
        let base = self.stump(order, here, depth);
        let mut bound = budget.min(base.cost);
        let mut best = (base.cost < budget).then_some(base);
        let n = order.len() / self.x.p;
        if depth <= 1 || n <= 2 || bound == 0. {
            return best;
        }
        for j in 0..self.x.p {
            for k in 1..n {
                if let Some(fit) = self.branch(order, (j, k), depth, bound, here, rest) {
                    bound = fit.cost;
                    best = Some(fit);
                    if bound == 0. {
                        return best;
                    }
                }
            }
        }
        best
    }

    fn partition<'a>(
        &self,
        order: &[usize],
        feature: usize,
        k: usize,
        here: &'a mut Scratch,
    ) -> (f64, &'a [usize], &'a [usize]) {
        let col = self.x.col(feature);
        let threshold = col[order[feature * (order.len() / self.x.p) + k - 1]];
        // Stable partition preserves every column's sort order.
        here.order.resize(order.len(), 0);
        let (left, right) = here.order.split_at_mut(k * self.x.p);
        let (mut l, mut r) = (0, 0);
        for &i in order {
            if col[i] <= threshold {
                left[l] = i;
                l += 1
            } else {
                right[r] = i;
                r += 1
            }
        }
        (threshold, left, right)
    }

    fn branch(
        &self,
        order: &[usize],
        (feature, k): (usize, usize),
        depth: usize,
        bound: f64,
        here: &mut Scratch,
        rest: &mut [Scratch],
    ) -> Option<Fit> {
        let col = self.x.col(feature);
        let offset = feature * (order.len() / self.x.p) + k;
        if col[order[offset - 1]] == col[order[offset]] {
            return None;
        }
        let (_, left, right) = self.partition(order, feature, k, here);
        let (first, second) = if left.len() <= right.len() {
            (left, right)
        } else {
            (right, left)
        };
        // Regret is nonnegative. If the cheaper-to-search child alone
        // exhausts the budget, no completion can improve the incumbent.
        let a = self.solve(first, depth - 1, bound, rest)?;
        let b = self.solve(second, depth - 1, (bound - a.cost).next_up(), rest)?;
        let cost = a.cost + b.cost;
        if cost >= bound {
            return None;
        }
        Some(Fit {
            cost,
            decision: Decision::Cut(feature, k),
        })
    }
}
#[inline]
fn minimum(total: &[Pair]) -> (f64, usize) {
    let mut best = (f64::INFINITY, 0);
    for (j, &v) in total.as_flattened().iter().enumerate() {
        if v < best.0 {
            best = (v, j)
        }
    }
    best
}

/// Search all distinct observed splits to at most `depth` decisions per path.
/// Runtime is combinatorial. Use low depths and few distinct feature values.
pub fn optimize(x: Matrix, rewards: Matrix, depth: usize) -> Result<Policy> {
    if x.n != rewards.n || rewards.p < 2 {
        return Err("invalid policy rewards");
    }
    let n = x.n;
    let stride = rewards.p.div_ceil(2);
    let mut regret = vec![[f64::INFINITY; 2]; n * stride];
    let mut scale = 0.;
    for i in 0..n {
        let mut max = f64::NEG_INFINITY;
        let mut min = f64::INFINITY;
        for j in 0..rewards.p {
            max = max.max(rewards.at(i, j));
            min = min.min(rewards.at(i, j));
        }
        scale += max.abs().max(min.abs()).max(max - min);
        for j in 0..rewards.p {
            regret[i * stride + j / 2][j % 2] = max - rewards.at(i, j)
        }
    }
    if !scale.is_finite() {
        return Err("policy reward overflow");
    }
    let search = Search { x, regret, stride };
    let mut order: Vec<_> = (0..x.p).flat_map(|_| 0..n).collect();
    if depth > 0 {
        order.par_chunks_mut(n).enumerate().for_each(|(j, idx)| {
            let col = x.col(j);
            idx.sort_unstable_by(|&a, &b| col[a].total_cmp(&col[b]).then(a.cmp(&b)));
        });
    }
    let depth = depth.min(n - 1);
    let mut best = search.stump(&order, &mut Scratch::default(), depth);
    if depth > 1 && best.cost > 0. {
        let incumbent = AtomicU64::new(best.cost.to_bits());
        let first_zero = AtomicUsize::new(order.len());
        let tasks = (0..order.len())
            .into_par_iter()
            .map_init(Vec::<Scratch>::new, |work, z| {
                let (j, k) = (z / n, z % n);
                let bound = f64::from_bits(incumbent.load(Relaxed));
                if k == 0 || z > first_zero.load(Relaxed) {
                    return None;
                }
                work.resize_with(depth + 1, Scratch::default);
                let (here, rest) = work.split_first_mut().unwrap();
                // Retain ties, including zero, so deterministic feature/cut order
                // wins regardless of which worker first raised welfare.
                let fit = search.branch(&order, (j, k), depth, bound.next_up(), here, rest)?;
                incumbent.fetch_min(fit.cost.to_bits(), Relaxed);
                if fit.cost == 0. {
                    first_zero.fetch_min(z, Relaxed);
                }
                Some((z, fit))
            });
        if let Some((_, fit)) = tasks
            .flatten()
            .min_by(|(i, a), (j, b)| a.cost.total_cmp(&b.cost).then(i.cmp(j)))
        {
            if fit.cost < best.cost {
                best = fit
            }
        }
    }
    let mut work = Vec::new();
    work.resize_with(depth + 1, Scratch::default);
    let root = search.build(&order, best.decision, depth, &mut work);
    let value = (0..n)
        .map(|i| rewards.at(i, root.action(x, i)))
        .sum::<f64>();
    if !value.is_finite() {
        return Err("policy value overflow");
    }
    Ok(Policy {
        root,
        value,
        features: x.p,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exhaustive(x: Matrix, r: Matrix, ids: &[usize], d: usize) -> f64 {
        let mut v = (0..r.p)
            .map(|a| ids.iter().map(|&i| r.at(i, a)).sum::<f64>())
            .fold(f64::NEG_INFINITY, f64::max);
        if d > 0 {
            for j in 0..x.p {
                for &k in ids {
                    let (l, h): (Vec<_>, Vec<_>) =
                        ids.iter().copied().partition(|&i| x.at(i, j) <= x.at(k, j));
                    if !h.is_empty() {
                        v = v.max(exhaustive(x, r, &l, d - 1) + exhaustive(x, r, &h, d - 1))
                    }
                }
            }
        }
        v
    }
    #[test]
    fn compare_exhaustive_with_ties() {
        let x = Matrix::new(
            &[
                0., 1., 0., 1., 1., 2., 2., 2., 0., 1., 1., 0., 0., 2., 0., 1.,
            ],
            8,
        )
        .unwrap();
        for arms in 2..=5 {
            let data: Vec<_> = (0..8 * arms)
                .map(|i| ((i * i + 17 * i) % 23) as f64 - 12.)
                .collect();
            let r = Matrix::new(&data, 8).unwrap();
            for d in 0..=4 {
                let p = optimize(x, r, d).unwrap();
                assert_eq!(p.value, exhaustive(x, r, &[0, 1, 2, 3, 4, 5, 6, 7], d));
                let actions = p.predict(x).unwrap();
                assert_eq!(actions[3], actions[4]);
                assert_eq!(
                    p.value,
                    actions
                        .iter()
                        .enumerate()
                        .map(|(i, &a)| r.at(i, a))
                        .sum::<f64>()
                );
            }
        }
    }

    #[test]
    fn interaction_without_stump_gain() {
        let x = Matrix::new(&[0., 1., 0., 1., 0., 0., 1., 1.], 4).unwrap();
        let r = Matrix::new(&[1., 0., 0., 1., 0., 1., 1., 0.], 4).unwrap();
        assert_eq!(optimize(x, r, 1).unwrap().value, 2.);
        assert_eq!(optimize(x, r, 2).unwrap().predict(x).unwrap(), [0, 1, 1, 0]);
    }

    #[test]
    fn dr_only_updates_observed_arm() {
        let mu = Matrix::new(&[1., 2., 3., 4.], 2).unwrap();
        let e = Matrix::new(&[0.25, 0.5, 0.75, 0.5], 2).unwrap();
        assert_eq!(
            dr_rewards(&[3., 3.], &[0, 1], mu, e).unwrap(),
            [9., 2., 3., 2.]
        );
        let e = Matrix::new(&[1., 0.5, 0., 0.5], 2).unwrap();
        assert!(dr_rewards(&[3., 3.], &[0, 1], mu, e).is_err());
    }
}
