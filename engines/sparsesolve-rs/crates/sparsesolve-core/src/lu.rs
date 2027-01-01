use crate::{Csc, Error};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LuMethod {
    GilbertPeierls,
    Multifrontal,
}

#[derive(Debug)]
struct Columns {
    ptr: Vec<usize>,
    entries: Vec<(usize, f64)>,
}

impl Columns {
    fn new(n: usize) -> Self {
        let mut ptr = Vec::with_capacity(n + 1);
        ptr.push(0);
        Self {
            ptr,
            entries: Vec::new(),
        }
    }

    fn finish(&mut self) {
        self.ptr.push(self.entries.len());
    }

    fn get(&self, k: usize) -> &[(usize, f64)] {
        &self.entries[self.ptr[k]..self.ptr[k + 1]]
    }

    // Bucket by destination, preserving source order within each bucket.
    fn scatter(
        n: usize,
        indices: impl Iterator<Item = usize>,
        entries: impl Iterator<Item = (usize, usize, f64)>,
    ) -> Self {
        let mut ptr = vec![0; n + 1];
        for j in indices {
            ptr[j + 1] += 1;
        }
        for j in 0..n {
            ptr[j + 1] += ptr[j];
        }
        let mut cursor = ptr[..n].to_vec();
        let mut out = vec![(0, 0.); ptr[n]];
        for (j, i, x) in entries {
            out[cursor[j]] = (i, x);
            cursor[j] += 1;
        }
        Self { ptr, entries: out }
    }
}

/// Partial-pivoted PAQ = LU. Both strict triangles address original rows,
/// so the workspace for the two substitutions is the right hand side itself.
#[derive(Debug, Clone)]
pub struct Lu {
    order: Vec<usize>,
    method: LuMethod,
    lower: Packed,
    upper: Packed,
    pivots: Vec<usize>,
    diagonal: Vec<f64>,
    swaps: Vec<(usize, usize)>,
}
struct Builder {
    lower: Columns,
    upper: Columns,
    pivots: Vec<usize>,
    diagonal: Vec<f64>,
    swaps: Vec<(usize, usize)>,
}

const NONE: usize = usize::MAX;

impl Lu {
    pub(crate) fn factor(a: &Csc, order: &[usize], method: LuMethod) -> Result<Self, Error> {
        let n = a.n;
        let mut lu = Builder {
            lower: Columns::new(n),
            upper: Columns::new(n),
            pivots: Vec::with_capacity(n),
            diagonal: Vec::with_capacity(n),
            swaps: Vec::new(),
        };
        match method {
            LuMethod::GilbertPeierls => lu.gilbert_peierls(a, order)?,
            LuMethod::Multifrontal => lu.multifrontal(a, order)?,
        }
        // Cycle decomposition of the final scatter from pivot rows to variables.
        let mut dest = vec![NONE; n];
        for (&r, &j) in lu.pivots.iter().zip(order) {
            dest[r] = j;
        }
        for start in 0..n {
            let mut r = start;
            while dest[r] != NONE && dest[r] != start {
                lu.swaps.push((start, dest[r]));
                r = std::mem::replace(&mut dest[r], NONE);
            }
            dest[r] = NONE;
        }
        Ok(Self {
            order: order.to_vec(),
            method,
            lower: Packed::new(lu.lower),
            upper: Packed::new(lu.upper),
            pivots: lu.pivots,
            diagonal: lu.diagonal,
            swaps: lu.swaps,
        })
    }

    /// Replay the previous column structure with a numerical partial-pivot
    /// check. New fill or a stronger pivot triggers fresh factorization with
    /// the original method and column permutation. The old factor stays valid.
    pub fn refactor(&self, a: &Csc) -> Result<Self, Error> {
        if a.n != self.order.len() {
            return Err(Error::Dimension);
        }
        if let Some(updated) = self.replay(a) {
            return Ok(updated);
        }
        Self::factor(a, &self.order, self.method)
    }

    fn replay(&self, a: &Csc) -> Option<Self> {
        let mut result = self.clone();
        let mut rank = vec![0; a.n];
        for (k, &r) in self.pivots.iter().enumerate() {
            rank[r] = k
        }
        let mut work = vec![0.; a.n];
        let mut allowed = vec![NONE; a.n];
        let mut schedule = Vec::with_capacity(a.n);
        for (k, &j) in self.order.iter().enumerate() {
            let pivot = self.pivots[k];
            allowed[pivot] = k;
            schedule.clear();
            for (index, row) in self.upper.positions(k) {
                allowed[row] = k;
                schedule.push((rank[row], index, row));
            }
            for (_, row) in self.lower.positions(k) {
                allowed[row] = k
            }
            for t in a.p[j]..a.p[j + 1] {
                if allowed[a.i[t]] != k {
                    return None;
                }
                work[a.i[t]] = a.x[t];
            }
            // Packing can change the storage order of U. Eliminate earlier
            // pivot rows first, regardless of the original row labels.
            schedule.sort_unstable_by_key(|t| t.0);
            for &(column, index, r) in &schedule {
                let v = std::mem::take(&mut work[r]);
                if !v.is_finite() {
                    return None;
                }
                result.upper.values[index] = v;
                if v == 0. {
                    continue;
                }
                for (idx, row) in self.lower.positions(column) {
                    if allowed[row] != k {
                        return None;
                    }
                    work[row] -= v * result.lower.values[idx];
                }
            }
            let d = std::mem::take(&mut work[pivot]);
            if d == 0. || !d.is_finite() {
                return None;
            }
            result.diagonal[k] = d;
            for (idx, r) in self.lower.positions(k) {
                let x = std::mem::take(&mut work[r]);
                if !x.is_finite() || x.abs() > d.abs() {
                    return None;
                }
                result.lower.values[idx] = x / d;
            }
        }
        Some(result)
    }

    /// Stored coefficients of both triangles, counting the implicit unit diagonal.
    pub fn nnz(&self) -> usize {
        self.lower.values.len() + self.upper.values.len() + 2 * self.pivots.len()
    }

    pub fn log_abs_det(&self) -> f64 {
        self.diagonal.iter().map(|d| d.abs().ln()).sum()
    }

    pub fn solve_in_place(&self, b: &mut [f64]) -> Result<(), Error> {
        if b.len() != self.pivots.len() {
            return Err(Error::Dimension);
        }
        for (k, &r) in self.pivots.iter().enumerate() {
            let v = b[r];
            self.lower.update(k, v, b);
        }
        for (k, &r) in self.pivots.iter().enumerate().rev() {
            b[r] /= self.diagonal[k];
            let v = b[r];
            if !v.is_finite() {
                return Err(Error::NonFinite);
            }
            self.upper.update(k, v, b);
        }
        for &(i, j) in &self.swaps {
            b.swap(i, j);
        }
        Ok(())
    }
}
impl Builder {
    fn gilbert_peierls(&mut self, a: &Csc, order: &[usize]) -> Result<(), Error> {
        let n = a.n;
        let mut pivot_index = vec![NONE; n];
        let mut marked = vec![NONE; n];
        let mut work = vec![0.; n];
        let mut stack = Vec::with_capacity(n);
        let mut post = Vec::with_capacity(n);
        let mut candidates = Vec::with_capacity(n);
        for (k, &j) in order.iter().enumerate() {
            post.clear();
            candidates.clear();
            for t in a.p[j]..a.p[j + 1] {
                let root = a.i[t];
                work[root] = a.x[t];
                if marked[root] == k {
                    continue;
                }
                marked[root] = k;
                stack.push((root, 0));
                // DFS only through previously factored columns. Unpivoted rows
                // are leaves and become the candidate set for this pivot.
                while let Some((r, offset)) = stack.last_mut() {
                    let c = pivot_index[*r];
                    if c == NONE {
                        candidates.push(*r);
                        stack.pop();
                    } else if let Some(&(i, _)) = self.lower.get(c).get(*offset) {
                        *offset += 1;
                        if marked[i] != k {
                            marked[i] = k;
                            stack.push((i, 0));
                        }
                    } else {
                        post.push(*r);
                        stack.pop();
                    }
                }
            }
            for &r in post.iter().rev() {
                let u = std::mem::take(&mut work[r]);
                if !u.is_finite() {
                    return Err(Error::NonFinite);
                }
                if u != 0. {
                    self.upper.entries.push((r, u));
                    for &(i, x) in self.lower.get(pivot_index[r]) {
                        work[i] -= x * u;
                    }
                }
            }
            self.upper.finish();
            let mut pivot = NONE;
            let mut diag = 0.0_f64;
            for &r in &candidates {
                let x = work[r];
                if !x.is_finite() {
                    return Err(Error::NonFinite);
                }
                if x.abs() > diag.abs() {
                    pivot = r;
                    diag = x;
                }
            }
            if pivot == NONE {
                return Err(Error::Singular(k));
            }
            pivot_index[pivot] = k;
            self.pivots.push(pivot);
            self.diagonal.push(diag);
            for &r in &candidates {
                let x = std::mem::take(&mut work[r]);
                if r != pivot && x != 0. {
                    self.lower.entries.push((r, x / diag));
                }
            }
            self.lower.finish();
        }
        Ok(())
    }

    fn multifrontal(&mut self, a: &Csc, order: &[usize]) -> Result<(), Error> {
        let n = a.n;
        // Each input row is an element, arriving at its first ordered column.
        let rows = Columns::scatter(
            n,
            a.i.iter().copied(),
            order
                .iter()
                .enumerate()
                .flat_map(|(k, &j)| (a.p[j]..a.p[j + 1]).map(move |t| (a.i[t], k, a.x[t]))),
        );
        let mut first_row = vec![NONE; n];
        let mut next_row = vec![NONE; n];
        for r in (0..n).rev() {
            if let Some(&(j, _)) = rows.get(r).first() {
                next_row[r] = std::mem::replace(&mut first_row[j], r);
            }
        }

        // Pending child Schur complements, bucketed by the leftmost
        // remaining column. Each active row belongs to exactly one element.
        let mut children = vec![NONE; n];
        let mut next_child = vec![NONE; n];
        let mut pending: Vec<Option<Front>> = std::iter::repeat_with(|| None).take(n).collect();
        let mut spare = Front::default();
        let mut slot = vec![NONE; n];
        let mut upper_rows = Columns::new(n);
        for k in 0..n {
            let mut front = std::mem::take(&mut spare);
            front.cols.clear();
            front.rows.clear();
            let mut r = first_row[k];
            while r != NONE {
                front.rows.push(r);
                for &(j, _) in rows.get(r) {
                    front.include(j, &mut slot);
                }
                r = next_row[r];
            }
            let mut child = children[k];
            while child != NONE {
                let block = pending[child].as_ref().unwrap();
                front.rows.extend_from_slice(&block.rows[1..]);
                for &j in &block.cols[1..] {
                    front.include(j, &mut slot);
                }
                child = next_child[child];
            }
            if front.rows.is_empty() {
                return Err(Error::Singular(k));
            }
            front.cols.sort_unstable();
            let width = front.cols.len();
            for (s, &j) in front.cols.iter().enumerate() {
                slot[j] = s;
            }
            front.data.clear();
            front.data.resize(width * front.rows.len(), 0.);
            let mut panels = front.data.chunks_exact_mut(width);
            r = first_row[k];
            while r != NONE {
                let row = panels.next().unwrap();
                for &(j, x) in rows.get(r) {
                    row[slot[j]] = x;
                }
                r = next_row[r];
            }
            child = children[k];
            while child != NONE {
                let block = pending[child].take().unwrap();
                for src in block.data.chunks_exact(block.cols.len()).skip(1) {
                    let row = panels.next().unwrap();
                    for (&j, &x) in block.cols[1..].iter().zip(&src[1..]) {
                        row[slot[j]] = x;
                    }
                }
                spare = block;
                child = next_child[child];
            }
            for &j in &front.cols {
                slot[j] = NONE;
            }

            let mut pivot = 0;
            let mut diag = 0.0_f64;
            for (s, row) in front.data.chunks_exact(width).enumerate() {
                if row[0].abs() > diag.abs() {
                    diag = row[0];
                    pivot = s;
                }
            }
            if diag == 0. {
                return Err(Error::Singular(k));
            }
            if pivot != 0 {
                front.rows.swap(0, pivot);
                let (top, bottom) = front.data.split_at_mut(pivot * width);
                top[..width].swap_with_slice(&mut bottom[..width]);
            }
            self.pivots.push(front.rows[0]);
            self.diagonal.push(diag);
            let (u, tail) = front.data.split_at_mut(width);
            for (&j, &v) in front.cols[1..].iter().zip(&u[1..]) {
                if v != 0. {
                    upper_rows.entries.push((j, v));
                }
            }
            upper_rows.finish();
            for (&i, row) in front.rows[1..].iter().zip(tail.chunks_exact_mut(width)) {
                if row[0] == 0. {
                    continue;
                }
                let l = row[0] / diag;
                self.lower.entries.push((i, l));
                for (x, &v) in row[1..].iter_mut().zip(&u[1..]) {
                    *x -= l * v;
                }
                if row[1..].iter().any(|x| !x.is_finite()) {
                    return Err(Error::NonFinite);
                }
            }
            self.lower.finish();
            if width > 1 && front.rows.len() > 1 {
                let parent = front.cols[1];
                next_child[k] = std::mem::replace(&mut children[parent], k);
                pending[k] = Some(front);
            } else {
                spare = front;
            }
        }
        self.upper = Columns::scatter(
            n,
            upper_rows.entries.iter().map(|t| t.0),
            self.pivots
                .iter()
                .enumerate()
                .flat_map(|(k, &r)| upper_rows.get(k).iter().map(move |&(j, x)| (j, r, x))),
        );
        Ok(())
    }
}

#[derive(Default)]
struct Front {
    rows: Vec<usize>,
    cols: Vec<usize>,
    data: Vec<f64>,
}

impl Front {
    fn include(&mut self, j: usize, slot: &mut [usize]) {
        if slot[j] == NONE {
            slot[j] = 0;
            self.cols.push(j);
        }
    }
}

// A filled column whose row labels form one interval needs no index stream.
// Store the remaining columns as ordinary sparse scatters.
#[derive(Debug, Clone)]
struct Packed {
    ptr: Vec<usize>,
    spans: Vec<(usize, usize)>,
    rows: Vec<usize>,
    values: Vec<f64>,
}
impl Packed {
    fn new(cols: Columns) -> Self {
        let mut values = vec![0.; cols.entries.len()];
        let mut rows = Vec::new();
        let mut spans = Vec::with_capacity(cols.ptr.len() - 1);
        for w in cols.ptr.windows(2) {
            let data = &cols.entries[w[0]..w[1]];
            let out = &mut values[w[0]..w[1]];
            let (lo, hi) = data
                .iter()
                .fold((NONE, 0), |(lo, hi), &(r, _)| (lo.min(r), hi.max(r)));
            // Pivoting gives distinct row labels within each column.
            if lo != NONE && hi - lo + 1 == data.len() {
                spans.push((lo, NONE));
                for &(r, x) in data {
                    out[r - lo] = x
                }
            } else {
                spans.push((NONE, rows.len()));
                for (v, &(r, x)) in out.iter_mut().zip(data) {
                    *v = x;
                    rows.push(r)
                }
            }
        }
        Self {
            ptr: cols.ptr,
            values,
            rows,
            spans,
        }
    }
    fn positions(&self, k: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let (start, offset) = self.spans[k];
        (self.ptr[k]..self.ptr[k + 1])
            .enumerate()
            .map(move |(i, idx)| {
                (
                    idx,
                    if start == NONE {
                        self.rows[offset + i]
                    } else {
                        start + i
                    },
                )
            })
    }

    #[inline]
    fn update(&self, k: usize, v: f64, b: &mut [f64]) {
        let x = &self.values[self.ptr[k]..self.ptr[k + 1]];
        let (start, offset) = self.spans[k];
        if start != NONE {
            for (dst, &a) in b[start..start + x.len()].iter_mut().zip(x) {
                *dst -= a * v
            }
        } else {
            for (&r, &a) in self.rows[offset..offset + x.len()].iter().zip(x) {
                b[r] -= a * v
            }
        }
    }
}

impl Lu {
    /// Solve Aᵀx=b. Undo the final permutation first, then traverse Uᵀ
    /// and Lᵀ in pivot coordinates, gathering instead of scattering.
    pub fn solve_transpose_in_place(&self, b: &mut [f64]) -> Result<(), Error> {
        if b.len() != self.order.len() {
            return Err(Error::Dimension);
        }
        for &(i, j) in self.swaps.iter().rev() {
            b.swap(i, j)
        }
        for (k, &r) in self.pivots.iter().enumerate() {
            let mut v = b[r];
            for (idx, row) in self.upper.positions(k) {
                v -= self.upper.values[idx] * b[row];
            }
            b[r] = v / self.diagonal[k];
        }
        for (k, &r) in self.pivots.iter().enumerate().rev() {
            let mut v = b[r];
            for (idx, row) in self.lower.positions(k) {
                v -= self.lower.values[idx] * b[row];
            }
            b[r] = v;
        }
        crate::finite(b)
    }

    /// Hager-style estimate of 1/(||A||₁ ||A⁻¹||₁). Supply the matrix
    /// whose factors these are. This is a diagnostic, not a certified bound.
    pub fn rcond_one(&self, a: &Csc) -> Result<f64, Error> {
        let n = a.n;
        if self.order.len() != n {
            return Err(Error::Dimension);
        }
        let norm =
            a.p.windows(2)
                .map(|w| a.x[w[0]..w[1]].iter().map(|v| v.abs()).sum())
                .fold(0f64, f64::max);
        if norm == 0. || !norm.is_finite() {
            return Err(Error::InvalidInput);
        }
        let mut x = vec![1. / n as f64; n];
        let mut y = x.clone();
        let mut estimate = 0.;
        for _ in 0..8 {
            y.copy_from_slice(&x);
            self.solve_in_place(&mut y)?;
            let next = y.iter().map(|v| v.abs()).sum::<f64>();
            if next <= estimate {
                break;
            }
            estimate = next;
            for v in &mut y {
                *v = if *v < 0. { -1. } else { 1. };
            }
            self.solve_transpose_in_place(&mut y)?;
            let j = (0..n)
                .max_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs()))
                .unwrap();
            if y[j].abs() <= y.iter().zip(&x).map(|(v, w)| v * w).sum::<f64>() {
                break;
            }
            x.fill(0.);
            x[j] = 1.;
        }
        if estimate == 0. {
            return Err(Error::NonFinite);
        }
        Ok((1. / (norm * estimate)).min(1.))
    }

    /// Solve contiguous columns of length n using up to workers scoped
    /// threads. Workers share immutable factors and disjoint output slices.
    pub fn solve_many(&self, rhs: &mut [f64], workers: usize) -> Result<(), Error> {
        let n = self.order.len();
        if workers == 0 || !rhs.len().is_multiple_of(n) {
            return Err(Error::Dimension);
        }
        let cols = rhs.len() / n;
        let workers = workers
            .min(cols)
            .min(std::thread::available_parallelism().map_or(1, usize::from));
        let solve = |chunk: &mut [f64]| {
            chunk
                .chunks_exact_mut(n)
                .try_for_each(|b| self.solve_in_place(b))
        };
        if workers <= 1 {
            return solve(rhs);
        }
        std::thread::scope(|scope| {
            let handles = rhs
                .chunks_mut(cols.div_ceil(workers) * n)
                .map(|chunk| scope.spawn(move || solve(chunk)))
                .collect::<Vec<_>>();
            for h in handles {
                h.join().expect("LU solve worker panicked")?;
            }
            Ok(())
        })
    }
}

impl Lu {
    /// Row-major simultaneous RHS. Keep the pivot row in a small stack
    /// tile while applying the same sparse scatter to every RHS lane.
    pub fn solve_interleaved<const WIDTH: usize>(
        &self,
        b: &mut [[f64; WIDTH]],
    ) -> Result<(), Error> {
        if b.len() != self.pivots.len() || WIDTH == 0 {
            return Err(Error::Dimension);
        }
        for (k, &r) in self.pivots.iter().enumerate() {
            self.lower.update_rows(k, b[r], b);
        }
        for (k, &r) in self.pivots.iter().enumerate().rev() {
            let row = &mut b[r];
            let inverse = self.diagonal[k].recip();
            if inverse.is_normal() {
                for v in row.iter_mut() {
                    *v *= inverse;
                }
            } else {
                for v in row.iter_mut() {
                    *v /= self.diagonal[k];
                }
            }
            self.upper.update_rows(k, *row, b);
        }
        for &(i, j) in &self.swaps {
            b.swap(i, j);
        }
        crate::finite(b.as_flattened())
    }
}

impl Packed {
    #[inline]
    fn update_rows<const WIDTH: usize>(
        &self,
        k: usize,
        pivot: [f64; WIDTH],
        b: &mut [[f64; WIDTH]],
    ) {
        for (idx, row) in self.positions(k) {
            let out = &mut b[row];
            let v = -self.values[idx];
            for j in 0..WIDTH {
                out[j] = v.mul_add(pivot[j], out[j]);
            }
        }
    }
}

/// Independently factored contiguous diagonal blocks. Reject even a single
/// structural edge between blocks. The final block may be shorter.
pub struct BlockLu {
    size: usize,
    n: usize,
    factors: Vec<Lu>,
}

impl BlockLu {
    pub fn factor(
        a: &Csc,
        size: usize,
        order: crate::Ordering,
        method: LuMethod,
    ) -> Result<Self, Error> {
        if size == 0 || size > a.n {
            return Err(Error::Dimension);
        }
        let mut factors = Vec::with_capacity(a.n.div_ceil(size));
        for start in (0..a.n).step_by(size) {
            let end = (start + size).min(a.n);
            let range = a.p[start]..a.p[end];
            let rows = &a.i[range.clone()];
            if rows.iter().any(|r| !(start..end).contains(r)) {
                return Err(Error::PatternMismatch);
            }
            let block = Csc::new(
                end - start,
                a.p[start..=end].iter().map(|p| p - range.start).collect(),
                rows.iter().map(|i| i - start).collect(),
                a.x[range].to_vec(),
            )?;
            let lu = block
                .analyze(order)
                .lu(&block, method)
                .map_err(|e| match e {
                    Error::Singular(k) => Error::Singular(start + k),
                    _ => e,
                })?;
            factors.push(lu);
        }
        Ok(Self {
            size,
            n: a.n,
            factors,
        })
    }

    /// Copy and solve row-major RHS tiles, splitting only between independent
    /// blocks. The calling thread participates in the work.
    pub fn solve_into<const WIDTH: usize>(
        &self,
        b: &[[f64; WIDTH]],
        x: &mut [[f64; WIDTH]],
        workers: usize,
    ) -> Result<(), Error> {
        if b.len() != self.n || x.len() != self.n || workers == 0 || WIDTH == 0 {
            return Err(Error::Dimension);
        }
        let workers = workers.min(std::thread::available_parallelism().map_or(1, usize::from));
        let count = self.factors.len().div_ceil(workers);
        let rows = count * self.size;
        type Job<'a, const W: usize> = ((&'a mut [[f64; W]], &'a [[f64; W]]), &'a [Lu]);
        let solve = |((dst, src), factors): Job<'_, WIDTH>| {
            dst.copy_from_slice(src);
            for (part, lu) in dst.chunks_mut(self.size).zip(factors) {
                lu.solve_interleaved(part)?;
            }
            Ok::<(), Error>(())
        };
        let mut groups = x
            .chunks_mut(rows)
            .zip(b.chunks(rows))
            .zip(self.factors.chunks(count));
        let first = groups.next().unwrap();
        if groups.len() == 0 {
            return solve(first);
        }
        std::thread::scope(|scope| {
            let handles = groups
                .map(|group| scope.spawn(move || solve(group)))
                .collect::<Vec<_>>();
            solve(first)?;
            for handle in handles {
                handle.join().expect("block LU worker panicked")?;
            }
            Ok(())
        })
    }
}
