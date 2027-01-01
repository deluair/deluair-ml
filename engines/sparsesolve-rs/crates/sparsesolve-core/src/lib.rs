//! Square sparse direct solvers. Indices are zero-based. Symmetric methods
//! require both triangles, including matching explicit zeros.
mod chol;
mod ldl;
mod lu;
mod ordering;
pub use chol::{Cholesky, MixedCholesky, Refined, Symbolic};
pub use ldl::{Ldl, Pivot, Regularization};
pub use lu::{BlockLu, Lu, LuMethod};
pub use ordering::Ordering;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidInput,
    Dimension,
    NonFinite,
    PatternMismatch,
    NotSymmetric,
    NotPositiveDefinite(usize),
    Singular(usize),
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}

#[derive(Clone, Debug)]
pub struct Csc {
    pub(crate) n: usize,
    pub(crate) p: Vec<usize>,
    pub(crate) i: Vec<usize>,
    pub(crate) x: Vec<f64>,
}
impl Csc {
    /// Compressed arrays must have strictly increasing indices in each column.
    pub fn new(n: usize, p: Vec<usize>, i: Vec<usize>, x: Vec<f64>) -> Result<Self, Error> {
        if n == 0
            || p.len().checked_sub(1) != Some(n)
            || p[0] != 0
            || p[n] != i.len()
            || i.len() != x.len()
            || p.windows(2).any(|w| w[0] > w[1])
            || i.iter().any(|&r| r >= n)
            || p.windows(2)
                .any(|w| i[w[0]..w[1]].windows(2).any(|v| v[0] >= v[1]))
        {
            return Err(Error::InvalidInput);
        }
        finite(&x)?;
        Ok(Self { n, p, i, x })
    }
    pub fn from_csr(n: usize, p: Vec<usize>, i: Vec<usize>, x: Vec<f64>) -> Result<Self, Error> {
        let t = Self::new(n, p, i, x)?;
        let mut ptr = vec![0; n + 1];
        for &c in &t.i {
            ptr[c + 1] += 1
        }
        for j in 0..n {
            ptr[j + 1] += ptr[j]
        }
        let mut next = ptr.clone();
        let mut rows = vec![0; t.i.len()];
        let mut values = vec![0.; t.i.len()];
        for r in 0..n {
            for k in t.p[r]..t.p[r + 1] {
                let pos = &mut next[t.i[k]];
                rows[*pos] = r;
                values[*pos] = t.x[k];
                *pos += 1;
            }
        }
        Ok(Self {
            n,
            p: ptr,
            i: rows,
            x: values,
        })
    }
    /// Duplicate coordinates are summed. Explicit zeros remain structural.
    pub fn from_triplets(n: usize, mut entries: Vec<(usize, usize, f64)>) -> Result<Self, Error> {
        if n == 0
            || n >= isize::MAX as usize / std::mem::size_of::<usize>()
            || entries.iter().any(|&(r, c, _)| r >= n || c >= n)
        {
            return Err(Error::InvalidInput);
        }
        entries.sort_by_key(|&(r, c, _)| (c, r));
        let mut p = vec![0; n + 1];
        let mut i = Vec::new();
        let mut x: Vec<f64> = Vec::new();
        for (r, c, v) in entries {
            if p[c + 1] > 0 && i.last() == Some(&r) {
                *x.last_mut().unwrap() += v
            } else {
                p[c + 1] += 1;
                i.push(r);
                x.push(v)
            }
        }
        for j in 0..n {
            p[j + 1] += p[j]
        }
        Self::new(n, p, i, x)
    }
    pub fn dimension(&self) -> usize {
        self.n
    }
    pub fn values(&self) -> &[f64] {
        &self.x
    }
    pub fn with_values(&self, x: Vec<f64>) -> Result<Self, Error> {
        if self.i.len() != x.len() {
            return Err(Error::Dimension);
        }
        finite(&x)?;
        Ok(Self {
            n: self.n,
            p: self.p.clone(),
            i: self.i.clone(),
            x,
        })
    }
    fn symmetric(&self) -> Result<(), Error> {
        for c in 0..self.n {
            for k in self.p[c]..self.p[c + 1] {
                let r = self.i[k];
                let idx = self.i[self.p[r]..self.p[r + 1]]
                    .binary_search(&c)
                    .map_err(|_| Error::NotSymmetric)?;
                if self.x[k] != self.x[self.p[r] + idx] {
                    return Err(Error::NotSymmetric);
                }
            }
        }
        Ok(())
    }
    pub fn analyze(&self, ordering: Ordering) -> Analysis {
        Analysis {
            p: self.p.clone(),
            i: self.i.clone(),
            order: ordering.compute(self),
        }
    }
}
fn finite(x: &[f64]) -> Result<(), Error> {
    // A non-short-circuit reduction lets the compiler check full SIMD lanes.
    if x.iter().fold(true, |ok, v| ok & v.is_finite()) {
        Ok(())
    } else {
        Err(Error::NonFinite)
    }
}

/// Reusable structural pattern and permutation. Numerical pivoting may
/// change the fill of LU and LDL on every call.
pub struct Analysis {
    p: Vec<usize>,
    i: Vec<usize>,
    order: Vec<usize>,
}
impl Analysis {
    pub fn permutation(&self) -> &[usize] {
        &self.order
    }
    fn check(&self, a: &Csc) -> Result<(), Error> {
        if self.p != a.p || self.i != a.i {
            Err(Error::PatternMismatch)
        } else {
            Ok(())
        }
    }
    pub fn lu(&self, a: &Csc, method: LuMethod) -> Result<Lu, Error> {
        self.check(a)?;
        Lu::factor(a, &self.order, method)
    }
    pub fn ldl(&self, a: &Csc, pivot: Pivot, reg: Regularization) -> Result<Ldl, Error> {
        self.check(a)?;
        a.symmetric()?;
        Ldl::factor(a, &self.order, pivot, reg)
    }
    pub fn symbolic(self, a: &Csc) -> Result<Symbolic, Error> {
        self.check(a)?;
        a.symmetric()?;
        Ok(Symbolic::build(self, a))
    }
}

mod chain;
pub use chain::ChainLdl;
mod diagnostics;
pub use diagnostics::Residual;
