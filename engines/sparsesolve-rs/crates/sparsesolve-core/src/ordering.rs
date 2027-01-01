use crate::Csc;

#[derive(Clone, Copy, Debug)]
pub enum Ordering {
    Natural,
    /// Approximate minimum degree on the pattern of A + Aᵀ.
    Amd,
    /// Column approximate minimum degree on the row hypergraph of A.
    Colamd,
    /// Recursive vertex separators on the pattern of A + Aᵀ.
    NestedDissection,
}

impl Ordering {
    pub(crate) fn compute(self, a: &Csc) -> Vec<usize> {
        match self {
            Self::Natural => (0..a.n).collect(),
            Self::Colamd => {
                let mut rows = vec![Vec::new(); a.n];
                let limit = dense_limit(a.n);
                for j in 0..a.n {
                    for &i in &a.i[a.p[j]..a.p[j + 1]] {
                        rows[i].push(j);
                    }
                }
                // A dense row would create a clique in the normal equations.
                rows.retain(|r| r.len() > 1 && r.len() <= limit);
                minimum_degree(a.n, rows)
            }
            Self::Amd | Self::NestedDissection => {
                let mut graph = vec![Vec::new(); a.n];
                for j in 0..a.n {
                    for &i in &a.i[a.p[j]..a.p[j + 1]] {
                        if i != j {
                            graph[i].push(j);
                            graph[j].push(i);
                        }
                    }
                }
                for adj in &mut graph {
                    adj.sort_unstable();
                    adj.dedup();
                }
                let mut nd = Dissection {
                    graph,
                    depth: vec![NONE; a.n],
                    local: vec![NONE; a.n],
                    output: Vec::with_capacity(a.n),
                };
                let nodes: Vec<_> = (0..a.n).collect();
                if matches!(self, Self::Amd) {
                    nd.leaf(&nodes);
                } else {
                    nd.visit(&nodes);
                }
                nd.output
            }
        }
    }
}

const NONE: usize = usize::MAX;

fn dense_limit(n: usize) -> usize {
    16.max((10.0 * (n as f64).sqrt()) as usize)
}

// Intrusive degree buckets allow arbitrary score changes in constant time.
struct Buckets {
    head: Vec<usize>,
    prev: Vec<usize>,
    next: Vec<usize>,
    degree: Vec<usize>,
    min: usize,
}

impl Buckets {
    fn insert(&mut self, j: usize, d: usize) {
        self.prev[j] = NONE;
        self.next[j] = self.head[d];
        if self.head[d] != NONE {
            self.prev[self.head[d]] = j;
        }
        self.head[d] = j;
        self.degree[j] = d;
        self.min = self.min.min(d);
    }

    fn remove(&mut self, j: usize) {
        let (left, right) = (self.prev[j], self.next[j]);
        if left == NONE {
            self.head[self.degree[j]] = right;
        } else {
            self.next[left] = right;
        }
        if right != NONE {
            self.prev[right] = left;
        }
    }

    fn pop(&mut self) -> Option<usize> {
        while self.min < self.head.len() {
            let j = self.head[self.min];
            if j != NONE {
                self.remove(j);
                return Some(j);
            }
            self.min += 1;
        }
        None
    }
}

// A row represents a clique. For AMD each original edge starts as a
// two-vertex clique. For COLAMD the input rows are already the cliques.
fn minimum_degree(n: usize, mut rows: Vec<Vec<usize>>) -> Vec<usize> {
    let mut incident = vec![Vec::new(); n];
    let mut counts = vec![0; n];
    for row in &rows {
        for &j in row {
            counts[j] += 1;
        }
    }
    let limit = dense_limit(n);
    let mut queue = Buckets {
        head: vec![NONE; n],
        prev: vec![NONE; n],
        next: vec![NONE; n],
        degree: vec![0; n],
        min: n,
    };
    for (r, row) in rows.iter_mut().enumerate() {
        row.retain(|&j| counts[j] <= limit);
        if row.len() > 1 {
            for &j in row.iter() {
                incident[j].push(r);
                queue.degree[j] += row.len() - 1;
            }
        }
    }
    for j in (0..n).rev() {
        if counts[j] <= limit {
            queue.insert(j, queue.degree[j].min(n - 1));
        }
    }

    let mut result = Vec::with_capacity(n);
    let mut mark = vec![NONE; n];
    let mut touched = vec![NONE; rows.len()];
    let mut external = vec![0; rows.len()];
    let mut front = Vec::new();
    while let Some(pivot) = queue.pop() {
        result.push(pivot);
        let Some(&merged) = incident[pivot].first() else {
            continue;
        };
        mark[pivot] = pivot;
        front.clear();
        for &r in &incident[pivot] {
            for &j in &rows[r] {
                if mark[j] != pivot {
                    mark[j] = pivot;
                    front.push(j);
                }
            }
            if r == merged {
                rows[r].clear();
            } else {
                rows[r] = Vec::new();
            }
            touched[r] = pivot;
            external[r] = 0;
        }

        // Count |row \ front| once for each surviving adjacent row.
        for &j in &front {
            for &r in &incident[j] {
                if rows[r].is_empty() {
                    continue;
                }
                if touched[r] != pivot {
                    touched[r] = pivot;
                    external[r] = rows[r].len();
                }
                external[r] -= 1;
            }
        }
        for &j in &front {
            queue.remove(j);
            let mut degree = front.len() - 1;
            incident[j].retain(|&r| {
                // Absorb entire subsets of the new clique.
                if external[r] == 0 && r != merged && !rows[r].is_empty() {
                    rows[r] = Vec::new();
                }
                degree += external[r];
                external[r] != 0
            });
            if front.len() > 1 {
                incident[j].push(merged);
            }
            queue.insert(j, degree.min(n - result.len() - 1));
        }
        std::mem::swap(&mut rows[merged], &mut front);
    }
    result.extend((0..n).filter(|&j| counts[j] > limit));
    result
}

struct Dissection {
    graph: Vec<Vec<usize>>,
    depth: Vec<usize>,
    local: Vec<usize>,
    output: Vec<usize>,
}

impl Dissection {
    fn leaf(&mut self, nodes: &[usize]) {
        if nodes.len() < 3 {
            self.output.extend_from_slice(nodes);
            return;
        }
        let mut edges = Vec::new();
        for (j, &v) in nodes.iter().enumerate() {
            for &u in &self.graph[v] {
                if self.local[u] != NONE {
                    edges.push(vec![self.local[u], j]);
                }
            }
            self.local[v] = j;
        }
        for j in minimum_degree(nodes.len(), edges) {
            self.output.push(nodes[j]);
            self.local[nodes[j]] = NONE;
        }
    }

    // Only vertices marked with depth 0 belong to the current subgraph.
    fn bfs(&mut self, root: usize, queue: &mut Vec<usize>) {
        queue.clear();
        queue.push(root);
        self.depth[root] = 1;
        let mut pos = 0;
        while pos < queue.len() {
            let v = queue[pos];
            pos += 1;
            for &u in &self.graph[v] {
                if self.depth[u] == 0 {
                    self.depth[u] = self.depth[v] + 1;
                    queue.push(u);
                }
            }
        }
    }

    fn visit(&mut self, nodes: &[usize]) {
        if nodes.len() <= 32 {
            self.leaf(nodes);
            return;
        }
        for &v in nodes {
            self.depth[v] = 0;
        }
        let mut component = Vec::new();
        for &root in nodes {
            if self.depth[root] != 0 {
                continue;
            }
            self.bfs(root, &mut component);
            if component.len() > 32 {
                // Re-root at a peripheral vertex, then select a thin level
                // whose removal leaves at most 2/3 of the vertices per side.
                let far = *component.last().unwrap();
                for &v in &component {
                    self.depth[v] = 0;
                }
                self.bfs(far, &mut component);
            }
            let n = component.len();
            let mut best = None;
            let mut lo = 0;
            while lo < n {
                let level = self.depth[component[lo]];
                let mut hi = lo + 1;
                while hi < n && self.depth[component[hi]] == level {
                    hi += 1;
                }
                let larger = lo.max(n - hi);
                if n > 32 && larger <= 2 * n / 3 && hi - lo <= n / 2 {
                    let candidate = (hi - lo, larger, lo, hi);
                    best = Some(best.map_or(candidate, |b| candidate.min(b)));
                }
                lo = hi;
            }
            for &v in &component {
                self.depth[v] = NONE;
            }
            if let Some((_, _, start, end)) = best {
                self.visit(&component[..start]);
                self.visit(&component[end..]);
                self.leaf(&component[start..end]);
            } else {
                self.leaf(&component);
            }
        }
    }
}
