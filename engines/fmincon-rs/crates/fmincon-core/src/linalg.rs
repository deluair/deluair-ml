use std::collections::BTreeMap;

/// In-place row-pivoted elimination. The right-hand side receives the solution.
#[inline(always)]
pub fn solve(a: &mut [f64], b: &mut [f64]) -> bool {
    eliminate(a, b, &mut [])
}

#[inline(always)]
fn eliminate(a: &mut [f64], b: &mut [f64], swaps: &mut [usize]) -> bool {
    let n = b.len();
    if n.checked_mul(n) != Some(a.len()) {
        return false;
    }
    // Factor two columns at a time. Delaying the trailing update lets
    // each pair of eliminations share one load and store per entry.
    for start in (0..n).step_by(2) {
        let end = (start + 2).min(n);
        for k in start..end {
            let mut p = k;
            for i in k + 1..n {
                if a[i * n + k].abs() > a[p * n + k].abs() {
                    p = i
                }
            }
            if !swaps.is_empty() {
                swaps[k] = p;
            }
            if p != k {
                let first = if swaps.is_empty() { start } else { 0 };
                for j in first..n {
                    a.swap(k * n + j, p * n + j)
                }
                b.swap(k, p)
            }
            let pivot = a[k * n + k];
            if pivot == 0. || !pivot.is_finite() {
                return false;
            }
            if k != start {
                let f = a[k * n + start];
                let (prev, tail) = a.split_at_mut(k * n);
                for (v, &u) in tail[end..n].iter_mut().zip(&prev[start * n + end..]) {
                    *v -= f * u
                }
            }
            for i in k + 1..n {
                let f = a[i * n + k] / pivot;
                a[i * n + k] = f;
                if k + 1 < end {
                    a[i * n + k + 1] -= f * a[k * n + k + 1]
                }
                b[i] -= f * b[k];
            }
        }
        if end < n {
            let (top, tail) = a.split_at_mut(end * n);
            let u = &top[start * n + end..(start + 1) * n];
            let v = &top[(start + 1) * n + end..];
            for row in tail.chunks_exact_mut(n) {
                let (f, g) = (row[start], row[start + 1]);
                for ((t, &a), &b) in row[end..].iter_mut().zip(u).zip(v) {
                    *t = (*t - f * a) - g * b;
                }
            }
        }
    }
    backsolve(a, b)
}

#[inline(always)]
fn backsolve(a: &[f64], b: &mut [f64]) -> bool {
    let n = b.len();
    for i in (0..n).rev() {
        b[i] = (b[i] - crate::dot(&a[i * n + i + 1..(i + 1) * n], &b[i + 1..])) / a[i * n + i];
    }
    b.iter().all(|v| v.is_finite())
}

/// Row-pivoted sparse LU with dynamic fill. Input triplets are zero-based and additive.
pub struct SparseLu {
    offsets: Vec<usize>,
    diagonal: Vec<usize>,
    factors: Vec<(usize, f64)>,
    swaps: Vec<usize>,
}
impl SparseLu {
    pub fn factor(
        n: usize,
        entries: impl IntoIterator<Item = (usize, usize, f64)>,
    ) -> Option<Self> {
        let mut rows = vec![BTreeMap::new(); n];
        for (i, j, v) in entries {
            if i >= n || j >= n || !v.is_finite() {
                return None;
            }
            let entry = rows[i].entry(j).or_insert(0.);
            *entry += v;
            if !entry.is_finite() {
                return None;
            }
        }
        // Column lists hold original row identifiers, so pivoting only
        // changes the permutation. New fill is registered once per entry.
        let mut cols = vec![Vec::new(); n];
        for (i, row) in rows.iter().enumerate() {
            for &j in row.keys() {
                cols[j].push(i)
            }
        }
        let mut ids: Vec<_> = (0..n).collect();
        let mut pos = ids.clone();
        let mut swaps = Vec::with_capacity(n);
        for k in 0..n {
            let candidates = std::mem::take(&mut cols[k]);
            let mut p = k;
            let mut best = 0.;
            for &id in &candidates {
                let i = pos[id];
                if i >= k {
                    let v = rows[i][&k].abs();
                    if v > best {
                        p = i;
                        best = v
                    }
                }
            }
            if best == 0. || !best.is_finite() {
                return None;
            }
            rows.swap(k, p);
            ids.swap(k, p);
            pos[ids[k]] = k;
            pos[ids[p]] = p;
            swaps.push(p);
            let (prev, rest) = rows.split_at_mut(k + 1);
            let pivot = &prev[k];
            for id in candidates {
                let i = pos[id];
                if i <= k {
                    continue;
                }
                let row = &mut rest[i - k - 1];
                let f = row[&k] / pivot[&k];
                row.insert(k, f);
                if f != 0. {
                    for (&j, &t) in pivot.range(k + 1..) {
                        if t != 0. {
                            let u = row.entry(j).or_insert_with(|| {
                                cols[j].push(id);
                                0.
                            });
                            *u -= f * t;
                            if !u.is_finite() {
                                return None;
                            }
                        }
                    }
                }
            }
        }
        let mut offsets = vec![0];
        let mut factors = Vec::new();
        let mut diagonal = Vec::with_capacity(n);
        for (i, row) in rows.into_iter().enumerate() {
            for (j, v) in row {
                if j == i {
                    diagonal.push(factors.len())
                }
                if v != 0. {
                    factors.push((j, v))
                }
            }
            offsets.push(factors.len());
        }
        Some(Self {
            offsets,
            diagonal,
            factors,
            swaps,
        })
    }
    pub fn solve(&self, b: &mut [f64]) -> bool {
        if b.len() != self.swaps.len() {
            return false;
        }
        for (i, &p) in self.swaps.iter().enumerate() {
            b.swap(i, p)
        }
        for (i, &d) in self.diagonal.iter().enumerate() {
            for &(j, v) in &self.factors[self.offsets[i]..d] {
                b[i] -= v * b[j]
            }
        }
        for (i, &d) in self.diagonal.iter().enumerate().rev() {
            for &(j, v) in &self.factors[d + 1..self.offsets[i + 1]] {
                b[i] -= v * b[j]
            }
            b[i] /= self.factors[d].1;
        }
        b.iter().all(|v| v.is_finite())
    }
}
#[inline(always)]
pub fn kkt(a: &mut [f64], b: &mut [f64]) -> bool {
    let n = b.len();
    if n.checked_mul(n) != Some(a.len()) {
        return false;
    }
    if dense(a, n) {
        solve(a, b)
    } else {
        sparse_factor(a, n).is_some_and(|lu| lu.solve(b))
    }
}

fn dense(a: &[f64], n: usize) -> bool {
    n < 64 || a.iter().filter(|&&v| v != 0.).take(a.len() / 8).count() >= a.len() / 8
}

fn sparse_factor(a: &[f64], n: usize) -> Option<SparseLu> {
    SparseLu::factor(
        n,
        a.iter()
            .enumerate()
            .filter(|(_, v)| **v != 0.)
            .map(|(i, &v)| (i / n, i % n, v)),
    )
}

// The predictor and corrector share a matrix. Dense L and U live in the
// caller's matrix, including the multipliers from earlier pivot panels.
#[derive(Default)]
pub(super) struct Predictor {
    swaps: Vec<usize>,
    sparse: Option<SparseLu>,
}
impl Predictor {
    pub(super) fn factor_solve(&mut self, a: &mut [f64], b: &mut [f64]) -> bool {
        let n = b.len();
        if dense(a, n) {
            self.sparse = None;
            self.swaps.resize(n, 0);
            eliminate(a, b, &mut self.swaps)
        } else {
            self.sparse = sparse_factor(a, n);
            self.sparse.as_ref().is_some_and(|lu| lu.solve(b))
        }
    }
    pub(super) fn correct(&self, a: &[f64], b: &mut [f64]) -> bool {
        if let Some(lu) = &self.sparse {
            return lu.solve(b);
        }
        let n = b.len();
        for (i, &p) in self.swaps.iter().enumerate() {
            b.swap(i, p);
        }
        for i in 0..n {
            for j in 0..i {
                b[i] -= a[i * n + j] * b[j];
            }
        }
        backsolve(a, b)
    }
}

/// Solve symmetric [H a; a' 0] systems with right-hand side [0; 1].
/// Supply row-major matrices of order 2..=32, H positive definite and
/// a nonzero. Only the lower triangle is read. Reject failed LDL' pivots.
pub fn budget_kkt<const N: usize>(matrices: &[f64], out: &mut [f64]) -> bool {
    if !(2..=32).contains(&N)
        || !out.len().is_multiple_of(N)
        || out.len().checked_mul(N) != Some(matrices.len())
    {
        return false;
    }
    let systems = matrices.as_chunks::<N>().0.as_chunks::<N>().0;
    let results = out.as_chunks_mut::<N>().0;
    let (blocks, tail) = systems.as_chunks::<4>();
    let (full, rest) = results.as_chunks_mut::<4>();
    if !solve_blocks(blocks, full) {
        return false;
    }
    if !tail.is_empty() {
        let mut batch = [tail[0]; 4];
        batch[..tail.len()].copy_from_slice(tail);
        let mut x = [[0.; N]; 4];
        if !budget_block(&batch, &mut x) {
            return false;
        }
        rest.copy_from_slice(&x[..tail.len()]);
    }
    true
}

#[inline(never)]
fn solve_blocks<const N: usize>(blocks: &[[[[f64; N]; N]; 4]], full: &mut [[[f64; N]; 4]]) -> bool {
    for (batch, x) in blocks.iter().zip(full.iter_mut()) {
        if !budget_block(batch, x) {
            return false;
        }
    }
    true
}
type Block<const N: usize> = [[[f64; 4]; N]; N];

#[inline(always)]
fn pivot<const N: usize>(a: &mut Block<N>, j: usize) -> bool {
    if j >= N {
        return true;
    }
    let mut good = true;
    let mut inverse = [0.; 4];
    for (v, d) in inverse.iter_mut().zip(a[j][j]) {
        let positive = j + 1 < N;
        good &= (if positive { d > 0. } else { d < 0. }) & d.is_finite();
        *v = 1. / d;
    }
    if j + 1 == N {
        a[j][j] = inverse;
        return good;
    }
    // Descend so the entries below this pivot are still unscaled
    // when computing the rank-one update to row i.
    for i in (j + 1..N).rev() {
        let mut l = a[i][j];
        for lane in 0..4 {
            l[lane] *= inverse[lane];
        }
        let mut k = j + 1;
        while k <= i {
            for (lane, &v) in l.iter().enumerate() {
                a[i][k][lane] = (-v).mul_add(a[k][j][lane], a[i][k][lane]);
            }
            k += 1;
        }
        a[i][j] = l;
    }
    good
}

#[inline(always)]
fn substitute<const N: usize>(a: &mut Block<N>, j: usize) {
    if j + 1 >= N {
        return;
    }
    let mut x = [0.; 4];
    for (i, row) in a.iter().enumerate().skip(j + 1) {
        for (lane, v) in x.iter_mut().enumerate() {
            *v = (-row[j][lane]).mul_add(row[i][lane], *v);
        }
    }
    a[j][j] = x;
}

#[inline(always)]
fn budget_block<const N: usize>(batch: &[[[f64; N]; N]; 4], results: &mut [[f64; N]; 4]) -> bool {
    let mut a = [[[0.; 4]; N]; N];
    for (k, m) in batch.iter().enumerate() {
        for i in 0..N {
            for j in 0..=i {
                a[i][j][k] = m[i][j];
            }
        }
    }
    // Unroll the leading panel so small systems stay in registers.
    if !(pivot(&mut a, 0)
        && pivot(&mut a, 1)
        && pivot(&mut a, 2)
        && pivot(&mut a, 3)
        && pivot(&mut a, 4)
        && pivot(&mut a, 5)
        && pivot(&mut a, 6)
        && pivot(&mut a, 7))
    {
        return false;
    }
    for j in 8..N {
        if !pivot(&mut a, j) {
            return false;
        }
    }
    // L^-1 e_last = e_last. Reuse diagonal slots for the solution.
    for j in (7..N - 1).rev() {
        substitute(&mut a, j);
    }
    substitute(&mut a, 6);
    substitute(&mut a, 5);
    substitute(&mut a, 4);
    substitute(&mut a, 3);
    substitute(&mut a, 2);
    substitute(&mut a, 1);
    substitute(&mut a, 0);
    let mut valid = true;
    for (k, x) in results.iter_mut().enumerate() {
        for i in 0..N {
            x[i] = a[i][i][k];
            valid &= x[i].is_finite();
        }
    }
    valid
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sparse_indefinite_pivots_and_reuse() {
        let n = 80;
        let mut entries = Vec::new();
        for i in 0..n - 1 {
            entries.extend([
                (i, i + 1, 1.),
                (i + 1, i, 1.),
                (i, i, if i % 2 == 0 { 0. } else { 2. }),
            ]);
        }
        let lu = SparseLu::factor(n, entries.iter().copied()).unwrap();
        for offset in [0., 2.] {
            let x: Vec<_> = (0..n).map(|i| i as f64 - offset).collect();
            let mut a = vec![0.; n * n];
            let mut b = vec![0.; n];
            for &(i, j, v) in &entries {
                b[i] += v * x[j];
                a[i * n + j] += v
            }
            let mut c = b.clone();
            assert!(lu.solve(&mut b) && kkt(&mut a, &mut c));
            assert_eq!(x, b);
            assert_eq!(x, c);
        }
        assert!(SparseLu::factor(2, [(0, 0, 1.)]).is_none());
    }
}
