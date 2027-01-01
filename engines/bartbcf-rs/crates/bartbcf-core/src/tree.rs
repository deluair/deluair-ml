use crate::random::Rng;
#[derive(Clone, Copy, Default)]
pub struct Stat {
    pub n: usize,
    pub w: f64,
    pub s: f64,
}
impl Stat {
    pub(crate) fn add(&mut self, b: Self) {
        self.n += b.n;
        self.w += b.w;
        self.s += b.s
    }
    fn minus(self, b: Self, precision: bool) -> Self {
        Self {
            n: self.n - b.n,
            w: (self.w - b.w).max(0.),
            s: if precision {
                (self.s - b.s).max(0.)
            } else {
                self.s - b.s
            },
        }
    }
    fn score(self, p: Prior) -> f64 {
        if p.precision {
            let a = p.scale;
            let h = a + self.n as f64 / 2.;
            libm::lgamma(h) - libm::lgamma(a) + a * a.ln() - h * (a + self.s * 0.5).ln()
        } else {
            0.5 * (self.s * self.s / (p.scale + self.w) - (self.w / p.scale).ln_1p())
        }
    }
    fn draw(self, p: Prior, r: &mut Rng) -> f64 {
        if p.precision {
            r.gamma(p.scale + self.n as f64 / 2.) / (p.scale + self.s / 2.)
        } else {
            let v = 1. / (p.scale + self.w);
            self.s * v + v.sqrt() * r.normal()
        }
    }
}
#[derive(Clone, Copy)]
pub struct Prior {
    pub scale: f64,
    pub precision: bool,
    pub alpha: f64,
    pub beta: f64,
}
impl Prior {
    fn split(self, d: usize) -> f64 {
        self.alpha / (1. + d as f64).powf(self.beta)
    }
}
pub struct Design {
    pub n: usize,
    pub cuts: Vec<Vec<f64>>,
    bins: Vec<u16>,
    rules: Vec<(usize, u16)>,
}
impl Design {
    pub fn new(x: &[f64], n: usize, max: usize) -> Self {
        assert!(n > 0 && x.len().is_multiple_of(n) && (1..65535).contains(&max));
        let mut cuts = vec![];
        let mut bins = vec![];
        let mut rules = vec![];
        for j in 0..x.len() / n {
            let col = &x[j * n..(j + 1) * n];
            let mut v = col.to_vec();
            v.sort_unstable_by(f64::total_cmp);
            v.dedup();
            v.pop();
            if v.len() > max {
                v = (1..=max).map(|i| v[i * v.len() / (max + 1)]).collect()
            }
            for k in 0..v.len() {
                rules.push((j, k as u16))
            }
            bins.extend(col.iter().map(|a| v.partition_point(|b| b < a) as u16));
            cuts.push(v);
        }
        Self {
            n,
            cuts,
            bins,
            rules,
        }
    }
    fn left(&self, i: usize, rule: usize) -> bool {
        let (j, k) = self.rules[rule];
        self.bins[j * self.n + i] <= k
    }
}
#[derive(Clone, Copy, Default)]
struct Node {
    rule: Option<usize>,
    value: f64,
}
#[derive(Clone)]
pub struct Tree {
    nodes: Vec<Node>,
    leaves: Vec<u16>,
}
impl Tree {
    pub fn new(depth: usize, prec: bool) -> Self {
        Self {
            leaves: Vec::new(),
            nodes: vec![
                Node {
                    rule: None,
                    value: if prec { 1. } else { 0. }
                };
                2 << depth
            ],
        }
    }
    fn leaf(&self, x: &Design, i: usize) -> usize {
        let mut h = 1;
        while let Some(rule) = self.nodes[h].rule {
            h = 2 * h + usize::from(!x.left(i, rule))
        }
        h
    }
    pub fn init_rows(&mut self, n: usize) {
        self.leaves.resize(n, 1);
    }
    pub fn at(&self, i: usize) -> f64 {
        self.nodes[self.leaves[i] as usize].value
    }
    pub fn accumulate(&self, s: &mut Scratch, i: usize, row: Stat, xb: bool) {
        s.rows[i] = row;
        if !xb {
            s.stats[self.leaves[i] as usize].add(row);
        }
    }
    pub fn predict(&self, x: &Design, row: &[f64]) -> f64 {
        let mut h = 1;
        while let Some(rule) = self.nodes[h].rule {
            let (j, k) = x.rules[rule];
            h = 2 * h + usize::from(row[j] > x.cuts[j][k as usize])
        }
        self.nodes[h].value
    }
    fn active(&self, h: usize) -> bool {
        h == 1 || self.nodes[h / 2].rule.is_some()
    }
    fn eligible(&self, h: usize, m: usize) -> bool {
        let split = self.nodes[h].rule.is_some();
        match m {
            0 => !split && self.active(h) && 2 * h < self.nodes.len(),
            1 => split && self.nodes[2 * h].rule.is_none() && self.nodes[2 * h + 1].rule.is_none(),
            2 => split,
            _ => split && h > 1,
        }
    }
    fn count(&self, m: usize) -> usize {
        (1..self.nodes.len())
            .filter(|&h| self.eligible(h, m))
            .count()
    }
    fn propose(&mut self, nrules: usize, r: &mut Rng) -> Option<f64> {
        let m = r.index(4);
        let n = self.count(m);
        if n == 0 || nrules == 0 {
            return None;
        }
        let h = (1..self.nodes.len())
            .filter(|&i| self.eligible(i, m))
            .nth(r.index(n))
            .unwrap();
        match m {
            0 | 2 => self.nodes[h].rule = Some(r.index(nrules)),
            1 => self.nodes[h].rule = None,
            _ => {
                let a = self.nodes[h].rule;
                self.nodes[h].rule = self.nodes[h / 2].rule;
                self.nodes[h / 2].rule = a;
            }
        }
        // Uniform rule probabilities cancel against the tree prior.
        Some(if m < 2 {
            (n as f64 / self.count(1 - m) as f64).ln()
        } else {
            0.
        })
    }
    fn evaluate(&self, s: &Scratch, p: Prior) -> f64 {
        let mut score = 0.;
        for h in 1..self.nodes.len() {
            if !self.active(h) {
                continue;
            }
            let q = if 2 * h >= self.nodes.len() {
                0.
            } else {
                p.split(h.ilog2() as usize)
            };
            if self.nodes[h].rule.is_some() {
                score += q.ln()
            } else {
                if s.stats[h].n < s.min {
                    return f64::NEG_INFINITY;
                }
                score += (-q).ln_1p() + s.stats[h].score(p)
            }
        }
        score
    }
    pub fn update(&mut self, x: &Design, s: &mut Scratch, p: Prior, r: &mut Rng, xb: bool) {
        if xb {
            s.adjust_counts(x, self, false);
            self.nodes.fill(Node::default());
            self.grow(x, s, p, r, 1, 0..x.n);
            s.adjust_counts(x, self, true);
            return;
        }
        s.candidate.nodes.copy_from_slice(&self.nodes);
        if let Some(ratio) = s.candidate.propose(x.rules.len(), r) {
            let old = self.evaluate(s, p);
            std::mem::swap(&mut s.stats, &mut s.previous);
            s.stats.fill(Stat::default());
            for i in 0..x.n {
                let leaf = s.candidate.leaf(x, i);
                s.candidate.leaves[i] = leaf as u16;
                s.stats[leaf].add(s.rows[i]);
            }
            let new = s.candidate.evaluate(s, p);
            if r.u().ln() < new - old + ratio {
                std::mem::swap(self, &mut s.candidate);
            } else {
                std::mem::swap(&mut s.stats, &mut s.previous);
            }
        }
        for (node, stat) in self.nodes.iter_mut().zip(&s.stats) {
            if stat.n > 0 {
                node.value = stat.draw(p, r)
            }
        }
    }
    fn grow(
        &mut self,
        x: &Design,
        s: &mut Scratch,
        p: Prior,
        r: &mut Rng,
        h: usize,
        range: std::ops::Range<usize>,
    ) {
        let mut total = Stat::default();
        for &i in &s.ids[range.clone()] {
            total.add(s.rows[i])
        }
        if 2 * h < self.nodes.len() && total.n >= 2 * s.min {
            s.select(r);
            let ids = &s.ids[range.clone()];
            scan(
                x,
                ids,
                &s.rows,
                total,
                p,
                s.min,
                &s.selected,
                &mut s.hist,
                &mut s.scores,
            );
            let valid = s.scores.iter().filter(|a| a.is_finite()).count();
            if valid > 0 {
                let q = p.split(h.ilog2() as usize);
                let stop = total.score(p) + ((1. - q) * valid as f64 / q).ln();
                let max = s.scores.iter().copied().fold(stop, f64::max);
                let mut mass = (stop - max).exp();
                for a in &mut s.scores {
                    *a = (*a - max).exp();
                    mass += *a
                }
                let mut u = r.u() * mass;
                for (rule, &a) in s.scores.iter().enumerate() {
                    u -= a;
                    if u < 0. {
                        self.nodes[h].rule = Some(rule);
                        let mut mid = range.start;
                        for j in range.clone() {
                            if x.left(s.ids[j], rule) {
                                s.ids.swap(mid, j);
                                mid += 1
                            }
                        }
                        self.grow(x, s, p, r, h * 2, range.start..mid);
                        self.grow(x, s, p, r, h * 2 + 1, mid..range.end);
                        return;
                    }
                }
            }
        }
        for &i in &s.ids[range] {
            self.leaves[i] = h as u16;
        }
        self.nodes[h].value = total.draw(p, r)
    }
}
pub struct Scratch {
    pub rows: Vec<Stat>,
    pub(crate) stats: Vec<Stat>,
    previous: Vec<Stat>,
    hist: Vec<[Stat; 4]>,
    scores: Vec<f64>,
    ids: Vec<usize>,
    candidate: Tree,
    pub mtry: usize,
    counts: Vec<usize>,
    selected: Vec<bool>,
    keys: Vec<(f64, usize)>,
    min: usize,
}
impl Scratch {
    fn adjust_counts(&mut self, x: &Design, t: &Tree, add: bool) {
        if self.mtry == 0 {
            return;
        }
        for rule in t.nodes.iter().filter_map(|node| node.rule) {
            let n = &mut self.counts[x.rules[rule].0];
            if add { *n += 1 } else { *n -= 1 }
        }
    }
    fn select(&mut self, r: &mut Rng) {
        let p = self.counts.len();
        if self.mtry == 0 || self.mtry >= p {
            return;
        }
        // Exponential race with Dirichlet weights, keeping log weights for sparse features.
        for (i, key) in self.keys.iter_mut().enumerate() {
            let a = self.counts[i] as f64 + 1. / p as f64;
            let log_weight = r.gamma(a + 1.).ln() + r.u().ln() / a;
            *key = ((-r.u().ln()).ln() - log_weight, i);
        }
        self.keys
            .select_nth_unstable_by(self.mtry, |a, b| a.0.total_cmp(&b.0));
        self.selected.fill(false);
        for &(_, i) in &self.keys[..self.mtry] {
            self.selected[i] = true
        }
    }

    pub fn new(x: &Design, depth: usize, min: usize) -> Self {
        Self {
            rows: vec![Stat::default(); x.n],
            previous: vec![Stat::default(); 2 << depth],
            stats: vec![Stat::default(); 2 << depth],
            hist: vec![[Stat::default(); 4]; 1 + x.cuts.iter().map(Vec::len).max().unwrap_or(0)],
            scores: vec![0.; x.rules.len()],
            ids: (0..x.n).collect(),
            candidate: {
                let mut t = Tree::new(depth, false);
                t.init_rows(x.n);
                t
            },
            mtry: 0,
            counts: vec![0; x.cuts.len()],
            selected: vec![true; x.cuts.len()],
            keys: vec![(0., 0); x.cuts.len()],
            min,
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn scan(
    x: &Design,
    ids: &[usize],
    rows: &[Stat],
    total: Stat,
    p: Prior,
    min: usize,
    selected: &[bool],
    hist: &mut [[Stat; 4]],
    scores: &mut [f64],
) {
    let mut pos = 0;
    for ((col, cuts), &use_feature) in x.bins.chunks_exact(x.n).zip(&x.cuts).zip(selected) {
        if !use_feature || cuts.is_empty() {
            scores[pos..pos + cuts.len()].fill(f64::NEG_INFINITY);
            pos += cuts.len();
            continue;
        }
        hist[..=cuts.len()].fill([Stat::default(); 4]);
        // Independent accumulators break the dependency chain on frequent bins.
        if ids.len() == x.n {
            for (b, r) in col.as_chunks::<4>().0.iter().zip(rows.as_chunks::<4>().0) {
                for lane in 0..4 {
                    hist[b[lane] as usize][lane].add(r[lane])
                }
            }
            for (&bin, &row) in col.as_chunks::<4>().1.iter().zip(rows.as_chunks::<4>().1) {
                hist[bin as usize][0].add(row)
            }
        } else {
            for (j, &i) in ids.iter().enumerate() {
                hist[col[i] as usize][j % 4].add(rows[i])
            }
        }
        let mut left = Stat::default();
        for bin in &hist[..cuts.len()] {
            let before = left.n;
            for &part in bin {
                left.add(part)
            }
            let right = total.minus(left, p.precision);
            scores[pos] = if left.n > before && left.n >= min && right.n >= min {
                left.score(p) + right.score(p)
            } else {
                f64::NEG_INFINITY
            };
            pos += 1
        }
    }
}
/// Unit-weight Gaussian root scores for K responses sharing the same cut grid.
pub struct RootScan<const K: usize> {
    design: Design,
    counts: Vec<usize>,
    hist: Vec<[[f64; K]; 4]>,
    scores: Vec<[f64; K]>,
    min: usize,
}
impl<const K: usize> RootScan<K> {
    pub fn new(columns: &[f64], n: usize, cuts: usize, min: usize) -> Self {
        assert!(
            K > 0
                && n > 0
                && min > 0
                && !columns.is_empty()
                && columns.iter().all(|v| v.is_finite())
        );
        let design = Design::new(columns, n, cuts);
        let mut counts = Vec::with_capacity(design.rules.len());
        let mut prefix = vec![0; cuts + 1];
        for (col, grid) in design.bins.chunks_exact(n).zip(&design.cuts) {
            prefix.fill(0);
            for &b in col {
                prefix[b as usize] += 1;
            }
            let mut sum = 0;
            for &v in &prefix[..grid.len()] {
                sum += v;
                counts.push(sum);
            }
        }
        let hist = vec![[[0.; K]; 4]; design.rules.len() + design.cuts.len()];
        let scores = vec![[0.; K]; counts.len()];
        Self {
            design,
            counts,
            hist,
            scores,
            min,
        }
    }

    /// Each returned row is one candidate in feature then cut order.
    pub fn scores(&mut self, y: &[[f64; K]], precision: f64) -> &[[f64; K]] {
        assert_eq!(y.len(), self.design.n);
        assert!(precision.is_finite() && precision > 0.);
        let n = y.len();
        let mut total = [0.; K];
        self.hist.fill([[0.; K]; 4]);
        // Reuse the response block while it is hot across feature columns.
        for (block, ys) in y.chunks(512).enumerate() {
            for row in ys {
                for k in 0..K {
                    total[k] += row[k];
                }
            }
            let start = block * 512;
            let mut offset = 0;
            for (col, grid) in self.design.bins.chunks_exact(n).zip(&self.design.cuts) {
                for (i, (&b, row)) in col[start..start + ys.len()].iter().zip(ys).enumerate() {
                    let cell = &mut self.hist[offset + b as usize][i % 4];
                    for k in 0..K {
                        cell[k] += row[k];
                    }
                }
                offset += grid.len() + 1;
            }
        }
        let p = Prior {
            scale: precision,
            precision: false,
            alpha: 0.95,
            beta: 2.,
        };
        let mut j = 0;
        for (feature, grid) in self.design.cuts.iter().enumerate() {
            let mut left = [0.; K];
            for _ in grid {
                let l = self.counts[j];
                let r = n - l;
                for k in 0..K {
                    left[k] += self.hist[j + feature][0][k]
                        + self.hist[j + feature][1][k]
                        + self.hist[j + feature][2][k]
                        + self.hist[j + feature][3][k];
                    self.scores[j][k] = if l >= self.min && r >= self.min {
                        Stat {
                            n: l,
                            w: l as f64,
                            s: left[k],
                        }
                        .score(p)
                            + Stat {
                                n: r,
                                w: r as f64,
                                s: total[k] - left[k],
                            }
                            .score(p)
                    } else {
                        f64::NEG_INFINITY
                    };
                }
                j += 1;
            }
        }
        &self.scores
    }
}

pub struct SplitScan {
    design: Design,
    s: Scratch,
    total: Stat,
}
impl SplitScan {
    pub fn new(columns: &[f64], y: &[f64], cuts: usize, min: usize) -> Self {
        assert!(min > 0 && !columns.is_empty() && columns.iter().chain(y).all(|v| v.is_finite()));
        let design = Design::new(columns, y.len(), cuts);
        let mut s = Scratch::new(&design, 0, min);
        let mut total = Stat::default();
        for (row, &v) in s.rows.iter_mut().zip(y) {
            *row = Stat { n: 1, w: 1., s: v };
            total.add(*row)
        }
        Self { design, s, total }
    }
    pub fn scores(&mut self, precision: f64) -> &[f64] {
        assert!(precision.is_finite() && precision > 0.);
        let s = &mut self.s;
        scan(
            &self.design,
            &s.ids,
            &s.rows,
            self.total,
            Prior {
                precision: false,
                scale: precision,
                alpha: 0.95,
                beta: 2.,
            },
            s.min,
            &s.selected,
            &mut s.hist,
            &mut s.scores,
        );
        &s.scores
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn proposal_reversibility() {
        let mut t = Tree::new(3, false);
        let mut r = Rng(19);
        let mut seen = [false; 4];
        for _ in 0..2000 {
            let before = t.clone();
            let mut probe = Rng(r.0);
            let m = probe.index(4);
            if let Some(ratio) = t.propose(17, &mut r) {
                seen[m] = true;
                if m < 2 {
                    assert!(
                        (ratio.exp() * t.count(1 - m) as f64 - before.count(m) as f64).abs()
                            < 1e-12
                    )
                } else {
                    assert_eq!(ratio, 0.);
                    assert_eq!(before.count(m), t.count(m))
                }
                for h in 1..t.nodes.len() {
                    if t.nodes[h].rule.is_some() {
                        assert!(t.active(h))
                    }
                }
            }
        }
        assert!(seen.into_iter().all(|b| b))
    }
    #[test]
    fn conjugate_integrals() {
        let s = Stat { n: 2, w: 2., s: 2. };
        let mut p = Prior {
            scale: 1.,
            precision: false,
            alpha: 0.9,
            beta: 2.,
        };
        assert!((s.score(p).exp() - (2_f64 / 3.).exp() / 3_f64.sqrt()).abs() < 1e-12);
        p.precision = true;
        assert!((s.score(p).exp() - 0.25).abs() < 1e-12)
    }
}
