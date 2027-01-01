//! In-place dense elimination and restarted, right-preconditioned GMRES.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Linear {
    Dense,
    /// Column-pivoted Householder QR. Reject numerically rank-deficient steps.
    PivotedQr,
    Krylov,
}

/// Reusable workspace for row-major Newton matrices. For native sparse inputs
/// use [Gmres] directly to avoid reserving dense conversion buffers.
pub struct Solver {
    n: usize,
    pivots: Vec<usize>,
    qr: Option<Qr>,
    sparse: Option<Box<Conversion>>,
}

struct Conversion {
    offsets: Vec<usize>,
    columns: Vec<usize>,
    values: Vec<f64>,
    gmres: Gmres,
}

impl Solver {
    pub fn new(n: usize, method: Linear) -> Self {
        assert!(n > 0);
        let sparse = (method == Linear::Krylov).then(|| {
            Box::new(Conversion {
                offsets: vec![0; n + 1],
                columns: Vec::with_capacity(n * n),
                values: Vec::with_capacity(n * n),
                gmres: Gmres::new(n),
            })
        });
        Self {
            n,
            pivots: vec![0; n],
            qr: (method == Linear::PivotedQr).then(|| Qr {
                tau: vec![0.; n],
                work: vec![0.; n],
                rank: 0,
            }),
            sparse,
        }
    }

    /// Numerical rank of the last matrix factored with PivotedQr.
    pub fn rank(&self) -> Option<usize> {
        self.qr.as_ref().map(|q| q.rank)
    }

    pub(crate) fn repeat(&mut self, a: &[f64], b: &mut [f64]) -> bool {
        match &mut self.sparse {
            Some(s) => s.gmres.solve_csr(&s.offsets, &s.columns, &s.values, b),
            None if self.qr.is_some() => self.qr.as_mut().unwrap().apply(a, &self.pivots, b),
            None => substitute(a, &self.pivots, b),
        }
    }

    /// Solve A x = b, overwriting b with x. Both inputs may be destroyed on
    /// failure. Returns false on invalid input, breakdown or nonconvergence.
    pub fn solve(&mut self, a: &mut [f64], b: &mut [f64]) -> bool {
        let n = self.n;
        if a.len() != n * n || b.len() != n || !b.iter().all(|v| v.is_finite()) {
            return false;
        }
        if let Some(qr) = &mut self.qr {
            return qr.factor(a, &mut self.pivots) && qr.apply(a, &self.pivots, b);
        }
        let Some(s) = &mut self.sparse else {
            return a.iter().all(|v| v.is_finite())
                && factor(a, &mut self.pivots)
                && substitute(a, &self.pivots, b);
        };
        s.columns.clear();
        s.values.clear();
        for (i, row) in a.chunks_exact(n).enumerate() {
            for (j, &v) in row.iter().enumerate() {
                if v != 0.0 {
                    s.columns.push(j);
                    s.values.push(v);
                }
            }
            s.offsets[i + 1] = s.values.len();
        }
        s.gmres.solve_csr(&s.offsets, &s.columns, &s.values, b)
    }
}

struct Qr {
    tau: Vec<f64>,
    work: Vec<f64>,
    rank: usize,
}

impl Qr {
    // R above the diagonal, Householder vectors with implicit leading 1 below.
    fn factor(&mut self, a: &mut [f64], permutation: &mut [usize]) -> bool {
        self.rank = 0;
        if !a.iter().all(|v| v.is_finite()) {
            return false;
        }
        let n = permutation.len();
        for (i, v) in permutation.iter_mut().enumerate() {
            *v = i;
        }
        let mut cutoff = 0.;
        for k in 0..n {
            let mut largest = 0.;
            let mut pivot = k;
            for j in k..n {
                let length = a[k * n + j..]
                    .iter()
                    .step_by(n)
                    .fold(0_f64, |s, x| s.hypot(*x));
                if length > largest {
                    largest = length;
                    pivot = j;
                }
            }
            if k == 0 {
                cutoff = (n as f64 * f64::EPSILON) * largest;
            }
            if largest <= cutoff || !largest.is_finite() {
                return false;
            }
            permutation.swap(pivot, k);
            for row in a.chunks_exact_mut(n) {
                row.swap(pivot, k);
            }
            let diag = k * n + k;
            let beta = -largest.copysign(a[diag]);
            let tau = 1. - a[diag] / beta;
            self.tau[k] = tau;
            a[diag] = beta;
            for i in k + 1..n {
                a[i * n + k] = -(a[i * n + k] / beta) / tau;
            }
            for j in k + 1..n {
                let projection = tau
                    * (a[k * n + j] + (k + 1..n).map(|i| a[i * n + k] * a[i * n + j]).sum::<f64>());
                a[k * n + j] -= projection;
                for i in k + 1..n {
                    a[i * n + j] -= projection * a[i * n + k];
                }
            }
            self.rank += 1;
        }
        true
    }

    fn apply(&mut self, a: &[f64], permutation: &[usize], b: &mut [f64]) -> bool {
        let n = b.len();
        for k in 0..n {
            let projection =
                self.tau[k] * (b[k] + (k + 1..n).map(|i| a[i * n + k] * b[i]).sum::<f64>());
            b[k] -= projection;
            for i in k + 1..n {
                b[i] -= projection * a[i * n + k];
            }
        }
        for k in (0..n).rev() {
            let row = &a[k * n + k..(k + 1) * n];
            self.work[k] = (b[k] - dot(&row[1..], &self.work[k + 1..])) / row[0];
        }
        for k in 0..n {
            b[permutation[k]] = self.work[k];
        }
        b.iter().all(|v| v.is_finite())
    }
}

fn factor(a: &mut [f64], pivots: &mut [usize]) -> bool {
    let n = pivots.len();
    for k in 0..n {
        let mut p = k;
        for i in k + 1..n {
            if a[i * n + k].abs() > a[p * n + k].abs() {
                p = i;
            }
        }
        pivots[k] = p;
        if p != k {
            for j in 0..n {
                a.swap(p * n + j, k * n + j);
            }
        }
        let (head, tail) = a.split_at_mut((k + 1) * n);
        let pivot = &head[k * n + k..];
        if pivot[0] == 0.0 || !pivot[0].is_finite() {
            return false;
        }
        for row in tail.chunks_exact_mut(n) {
            if row[k] == 0.0 {
                continue;
            }
            let factor = row[k] / pivot[0];
            for (entry, &v) in row[k + 1..].iter_mut().zip(&pivot[1..]) {
                *entry -= factor * v;
            }
            row[k] = factor;
        }
    }
    true
}

fn substitute(a: &[f64], pivots: &[usize], b: &mut [f64]) -> bool {
    let n = b.len();
    for (k, &p) in pivots.iter().enumerate() {
        b.swap(k, p);
    }
    for k in 0..n {
        b[k] -= dot(&a[k * n..k * n + k], &b[..k]);
    }
    for k in (0..n).rev() {
        let row = &a[k * n + k..(k + 1) * n];
        b[k] = (b[k] - dot(&row[1..], &b[k + 1..])) / row[0];
    }
    b.iter().all(|v| v.is_finite())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(x: &[f64]) -> f64 {
    let sum = dot(x, x);
    if sum.is_normal() {
        sum.sqrt()
    } else {
        x.iter().fold(0.0_f64, |s, &v| s.hypot(v))
    }
}

struct Csr<'a> {
    offsets: &'a [usize],
    columns: &'a [usize],
    values: &'a [f64],
}

impl Csr<'_> {
    fn multiply(&self, x: &[f64], out: &mut [f64]) {
        for (i, y) in out.iter_mut().enumerate() {
            let range = self.offsets[i]..self.offsets[i + 1];
            *y = self.values[range.clone()]
                .iter()
                .zip(&self.columns[range])
                .map(|(v, &j)| v * x[j])
                .sum();
        }
    }
}

/// GMRES with a right Jacobi preconditioner and two passes of modified
/// Gram-Schmidt. Columns with negligible diagonal use their largest entry
/// magnitude as a scale. Storage depends only on dimension and restart length.
pub struct Gmres {
    m: usize,
    basis: Vec<f64>,
    h: Vec<f64>,
    rotations: Vec<(f64, f64)>,
    g: Vec<f64>,
    diagonal: Vec<f64>,
    x: Vec<f64>,
    z: Vec<f64>,
    w: Vec<f64>,
}

impl Gmres {
    pub fn new(n: usize) -> Self {
        assert!(n > 0);
        let m = n.min(32);
        Self {
            m,
            basis: vec![0.; n * (m + 1)],
            h: vec![0.; m * m],
            rotations: vec![(0., 0.); m],
            g: vec![0.; m + 1],
            diagonal: vec![0.; n],
            x: vec![0.; n],
            z: vec![0.; n],
            w: vec![0.; n],
        }
    }

    /// Solve from a zero initial guess using zero-based CSR, with duplicate
    /// entries summed. Only replace b when ||b-Ax||₂ ≤ 1e-11 ||b||₂.
    /// Restart every min(n,32) steps and allow max(64,4n) iterations.
    pub fn solve_csr(
        &mut self,
        offsets: &[usize],
        columns: &[usize],
        values: &[f64],
        b: &mut [f64],
    ) -> bool {
        let n = self.x.len();
        if b.len() != n
            || offsets.len() != n + 1
            || offsets[0] != 0
            || offsets[n] != values.len()
            || columns.len() != values.len()
            || offsets.windows(2).any(|pair| pair[0] > pair[1])
            || columns.iter().any(|&j| j >= n)
            || !values.iter().chain(b.iter()).all(|v| v.is_finite())
        {
            return false;
        }
        let a = Csr {
            offsets,
            columns,
            values,
        };
        self.z.fill(0.);
        for (&j, v) in columns.iter().zip(values) {
            self.z[j] = self.z[j].max(v.abs());
        }
        for i in 0..n {
            let d: f64 = (offsets[i]..offsets[i + 1])
                .filter(|&k| columns[k] == i)
                .map(|k| values[k])
                .sum();
            self.diagonal[i] = if d.is_normal() && d.abs() > self.z[i] * f64::EPSILON {
                d
            } else if self.z[i].is_normal() {
                self.z[i]
            } else {
                1.0
            };
        }
        self.x.fill(0.);
        self.w.copy_from_slice(b);
        let mut beta = norm(b);
        if !beta.is_finite() {
            return false;
        }
        let tolerance = beta * 1e-11;
        let mut remaining = (4 * n).max(64);
        let m = self.m;
        loop {
            if beta <= tolerance {
                b.copy_from_slice(&self.x);
                return true;
            }
            if remaining == 0 || !beta.is_finite() {
                return false;
            }
            for (v, r) in self.basis[..n].iter_mut().zip(&self.w) {
                *v = r / beta;
            }
            self.g.fill(0.);
            self.g[0] = beta;
            let mut size = 0;
            for j in 0..m.min(remaining) {
                remaining -= 1;
                for i in 0..n {
                    self.z[i] = self.basis[j * n + i] / self.diagonal[i];
                }
                a.multiply(&self.z, &mut self.w);

                // Store the upper triangle by column. The single subdiagonal
                // entry is consumed immediately by the new Givens rotation.
                let col = &mut self.h[j * m..j * m + j + 1];
                col.fill(0.);
                for _ in 0..2 {
                    for (h, v) in col.iter_mut().zip(self.basis.chunks_exact(n)) {
                        let proj = dot(v, &self.w);
                        *h += proj;
                        for (w, u) in self.w.iter_mut().zip(v) {
                            *w -= proj * u;
                        }
                    }
                }
                let sub = norm(&self.w);
                for (i, &(c, s)) in self.rotations[..j].iter().enumerate() {
                    (col[i], col[i + 1]) =
                        (c * col[i] + s * col[i + 1], c * col[i + 1] - s * col[i]);
                }
                let r = col[j].hypot(sub);
                if r == 0.0 || !r.is_finite() {
                    return false;
                }
                let (c, s) = (col[j] / r, sub / r);
                self.rotations[j] = (c, s);
                col[j] = r;
                self.g[j + 1] = -s * self.g[j];
                self.g[j] *= c;
                size = j + 1;
                if sub == 0.0 || self.g[j + 1].abs() <= tolerance {
                    break;
                }
                for (v, w) in self.basis[size * n..].iter_mut().zip(&self.w) {
                    *v = w / sub;
                }
            }
            self.z.fill(0.);
            for j in (0..size).rev() {
                let y = self.g[j] / self.h[j * m + j];
                for i in 0..j {
                    self.g[i] -= y * self.h[j * m + i];
                }
                for (z, v) in self.z.iter_mut().zip(&self.basis[j * n..]) {
                    *z += y * v;
                }
            }
            for i in 0..n {
                self.x[i] += self.z[i] / self.diagonal[i];
            }
            a.multiply(&self.x, &mut self.w);
            for (v, rhs) in self.w.iter_mut().zip(b.iter()) {
                *v = rhs - *v;
            }
            beta = norm(&self.w);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pivot_and_reuse() {
        for method in [Linear::Dense, Linear::Krylov] {
            let mut solver = Solver::new(3, method);
            let matrix = [0., 2., 1., 3., 1., 0., 1., 2., 4.];
            for scale in [1., 1e-120, 1e120] {
                let mut b = [-1., 1., 9.].map(|v| v * scale);
                assert!(solver.solve(&mut matrix.map(|v| v * scale), &mut b));
                for (v, expected) in b.iter().zip([1., -2., 3.]) {
                    assert!((v - expected).abs() < 1e-10);
                }
            }
            assert!(!solver.solve(&mut [0.; 9], &mut [1.; 3]));
            assert!(!solver.solve(&mut [f64::NAN; 9], &mut [1.; 3]));
        }
    }

    #[test]
    fn sparse_restart_and_true_residual() {
        // Lower bidiagonal Toeplitz matrix, rhs e_1. The inverse column
        // decays as (3/4)^k, requiring more than one Krylov cycle.
        let n = 120;
        let mut offsets = vec![0];
        let mut j = vec![];
        let mut a = vec![];
        for i in 0..n {
            if i > 0 {
                j.push(i - 1);
                a.push(-0.75);
            }
            j.push(i);
            a.push(1.);
            offsets.push(a.len());
        }
        let mut b = vec![0.; n];
        b[0] = 1.;
        let mut gmres = Gmres::new(n);
        assert!(gmres.solve_csr(&offsets, &j, &a, &mut b));
        let error = (b[0] - 1.).powi(2)
            + b.windows(2)
                .map(|w| (w[1] - 0.75 * w[0]).powi(2))
                .sum::<f64>();
        assert!(error.sqrt() <= 1e-11);
    }

    #[test]
    fn csr_validation_and_duplicate_diagonal() {
        let mut gmres = Gmres::new(2);
        let mut b = [6., 4.];
        assert!(!gmres.solve_csr(&[0, 2, 1], &[0], &[1.], &mut b));
        assert!(!gmres.solve_csr(&[0, 1, 2], &[0, 2], &[1., 1.], &mut b));
        assert!(gmres.solve_csr(&[0, 2, 3], &[0, 0, 1], &[1., 2., -2.], &mut b));
        assert!((b[0] - 2.).abs() < 1e-13 && (b[1] + 2.).abs() < 1e-13);
    }
}
