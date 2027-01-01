use crate::{Dual, Tape, Work};

/// A reusable compression and direct recovery plan. Rows use zero-based CSR order.
pub struct Coloring {
    rows: Vec<usize>,
    cols: Vec<usize>,
    color: Vec<usize>,
    groups: Vec<Vec<(usize, usize)>>,
    symmetric: bool,
}
impl Coloring {
    /// Supply the structural nonzeros, including entries that vanish at the current point.
    pub fn jacobian(m: usize, n: usize, pattern: &[(usize, usize)]) -> Self {
        Self::build(m, n, pattern, false)
    }
    /// Either triangle suffices. Recovery returns the full symmetric CSR matrix.
    pub fn hessian(n: usize, pattern: &[(usize, usize)]) -> Self {
        Self::build(n, n, pattern, true)
    }
    fn build(m: usize, n: usize, pattern: &[(usize, usize)], symmetric: bool) -> Self {
        let mut row = vec![vec![]; m];
        for &(i, j) in pattern {
            assert!(i < m && j < n);
            row[i].push(j);
            if symmetric {
                row[j].push(i)
            }
        }
        let mut col = vec![vec![]; n];
        for (i, r) in row.iter_mut().enumerate() {
            r.sort_unstable();
            r.dedup();
            for &j in r.iter() {
                col[j].push(i)
            }
        }
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by_key(|&j| std::cmp::Reverse(col[j].len()));
        let mut color = vec![usize::MAX; n];
        let mut used = vec![usize::MAX; n];
        let mut count = 0;
        for j in order {
            if col[j].is_empty() {
                continue;
            }
            if symmetric {
                // Proper star coloring. Forbid both positions of j in a two-colored P4.
                for &a in &row[j] {
                    if color[a] == usize::MAX {
                        continue;
                    }
                    used[color[a]] = j;
                    let repeated = row[j].iter().any(|&b| b != a && color[b] == color[a]);
                    for &b in &row[a] {
                        if b == a || color[b] == usize::MAX {
                            continue;
                        }
                        if repeated || row[b].iter().any(|&c| c != a && color[c] == color[a]) {
                            used[color[b]] = j
                        }
                    }
                }
            } else {
                for &i in &col[j] {
                    for &k in &row[i] {
                        if color[k] != usize::MAX {
                            used[color[k]] = j
                        }
                    }
                }
            }
            color[j] = used.iter().position(|&s| s != j).unwrap();
            count = count.max(color[j] + 1);
        }
        let mut rows = vec![0];
        let mut cols = Vec::new();
        let mut groups = vec![vec![]; count];
        for (i, r) in row.iter().enumerate() {
            for &j in r {
                let (source, lane) =
                    if symmetric && r.iter().any(|&k| k != j && color[k] == color[j]) {
                        (j, color[i])
                    } else {
                        (i, color[j])
                    };
                groups[lane].push((cols.len(), source));
                cols.push(j)
            }
            rows.push(cols.len())
        }
        Self {
            rows,
            cols,
            color,
            groups,
            symmetric,
        }
    }
    pub fn colors(&self) -> usize {
        self.groups.len()
    }
    pub fn csr(&self) -> (&[usize], &[usize]) {
        (&self.rows, &self.cols)
    }
    pub fn nnz(&self) -> usize {
        self.cols.len()
    }
    /// Jacobian triplets or lower-triangular Lagrangian Hessian triplets.
    pub fn triplets(&self, values: &[f64], out: &mut Vec<(usize, usize, f64)>) {
        assert_eq!(values.len(), self.nnz());
        out.clear();
        for (i, pair) in self.rows.windows(2).enumerate() {
            for (k, &value) in values.iter().enumerate().take(pair[1]).skip(pair[0]) {
                let j = self.cols[k];
                if !self.symmetric || j <= i {
                    out.push((i, j, value))
                }
            }
        }
    }
    /// For a Hessian use weights of the tape outputs, e.g. [1, lambda...].
    /// Jacobians take an empty weight slice.
    pub fn evaluate<const N: usize>(
        &self,
        t: &Tape,
        x: &[f64],
        weights: &[f64],
        values: &mut [f64],
        w: &mut Work<Dual<N>>,
    ) {
        assert_eq!(t.inputs(), self.color.len());
        assert_eq!(x.len(), t.inputs());
        if self.symmetric {
            assert_eq!(weights.len(), t.outputs())
        } else {
            assert!(weights.is_empty());
            assert_eq!(self.rows.len(), t.outputs() + 1)
        }
        self.recover(t, x, weights, values, w);
    }
    fn recover<const N: usize>(
        &self,
        t: &Tape,
        x: &[f64],
        weights: &[f64],
        values: &mut [f64],
        w: &mut Work<Dual<N>>,
    ) {
        assert_eq!(values.len(), self.nnz());
        for start in (0..self.colors()).step_by(N) {
            for (i, &value) in x.iter().enumerate() {
                w.v[i] = Dual {
                    value,
                    tangent: std::array::from_fn(|l| f64::from(self.color[i] == start + l)),
                }
            }
            t.run(w);
            if self.symmetric {
                t.reverse(w, weights)
            }
            for (l, group) in self.groups[start..].iter().take(N).enumerate() {
                for &(k, i) in group {
                    values[k] = if self.symmetric {
                        w.bar[i]
                    } else {
                        w.v[t.output(i)]
                    }
                    .tangent[l]
                }
            }
        }
    }
}

impl Coloring {
    /// Time-dependent state Jacobian. Tape inputs are [state..., time].
    /// Supply a square state pattern. The time tangent stays zero.
    pub fn ode_callback<'a, const N: usize>(
        &'a self,
        t: &'a Tape,
    ) -> impl FnMut(f64, &[f64], &mut [f64]) + 'a {
        let n = t.outputs();
        assert!(
            !self.symmetric
                && self.rows.len() == n + 1
                && self.color.len() == n
                && t.inputs() == n + 1
        );
        let mut w = t.work::<Dual<N>>();
        move |time, state, values| {
            assert_eq!(state.len(), n);
            w.v[n] = Dual {
                value: time,
                tangent: [0.; N],
            };
            self.recover(t, state, &[], values, &mut w)
        }
    }
}

impl Coloring {
    pub fn for_jacobian(t: &Tape) -> Self {
        Self::jacobian(t.outputs(), t.inputs(), &t.jacobian_pattern())
    }
    pub fn for_hessian(t: &Tape) -> Self {
        Self::hessian(t.inputs(), &t.hessian_pattern())
    }
    /// Include the identity mass matrix diagonal even for explicit RHS zeros.
    pub fn for_ode(t: &Tape) -> Self {
        let n = t.outputs();
        assert_eq!(t.inputs(), n + 1);
        let mut pattern = t.jacobian_pattern();
        pattern.retain(|&(_, j)| j < n);
        pattern.extend((0..n).map(|i| (i, i)));
        Self::jacobian(n, n, &pattern)
    }
}
