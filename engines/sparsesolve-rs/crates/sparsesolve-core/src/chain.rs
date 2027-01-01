//! LDLᵀ for SPD matrices with a single pair of off-diagonals.
//! Index t*s+j represents sample t on chain j. A zero edge starts a new chain.
use crate::{finite, Csc, Error};

#[derive(Debug)]
pub struct ChainLdl {
    stride: usize,
    neg_lower: Vec<f64>,
    inverse: Vec<f64>,
}

impl ChainLdl {
    /// Extract the diagonal and bands at offsets ±stride. Reject extra entries
    /// (even explicit zeros), missing positive pivots and asymmetric storage.
    pub fn from_csc(a: &Csc, stride: usize) -> Result<Self, Error> {
        if stride == 0 || stride > a.n {
            return Err(Error::Dimension);
        }
        a.symmetric()?;
        let mut d = vec![0.; a.n];
        let mut e = vec![0.; a.n - stride];
        for (j, v) in d.iter_mut().enumerate() {
            for k in a.p[j]..a.p[j + 1] {
                let i = a.i[k];
                if i == j {
                    *v = a.x[k]
                } else if i.abs_diff(j) != stride {
                    return Err(Error::InvalidInput);
                } else if i > j {
                    e[j] = a.x[k]
                }
            }
        }
        Self::factor(d, e)
    }

    /// Consume the diagonal and lower band (edge i connects i and i+stride).
    /// The difference of their lengths determines stride. Reuse both buffers.
    pub fn factor(mut d: Vec<f64>, mut e: Vec<f64>) -> Result<Self, Error> {
        if d.len() <= e.len() {
            return Err(Error::Dimension);
        }
        finite(&d)?;
        finite(&e)?;
        let stride = d.len() - e.len();
        for i in 0..d.len() {
            if i >= stride {
                let j = i - stride;
                let l = -e[j] * d[j];
                d[i] = l.mul_add(e[j], d[i]);
                e[j] = l;
            }
            if !d[i].is_finite() {
                return Err(Error::NonFinite);
            }
            if d[i] <= 0. {
                return Err(Error::NotPositiveDefinite(i));
            }
            d[i] = d[i].recip();
        }
        finite(&d)?;
        finite(&e)?;
        Ok(Self {
            stride,
            neg_lower: e,
            inverse: d,
        })
    }

    /// Fused RHS copy and forward solve, followed by D⁻¹ and L⁻ᵀ.
    /// Tiles of independent chains avoid a scalar dependency between lanes.
    pub fn solve_into(&self, b: &[f64], x: &mut [f64]) -> Result<(), Error> {
        let s = self.stride;
        let n = self.inverse.len();
        if b.len() != n || x.len() != n {
            return Err(Error::Dimension);
        }
        let e = &self.neg_lower;
        x[..s].copy_from_slice(&b[..s]);
        let mut i = 0;
        if s >= 16 {
            while i + 16 <= e.len() {
                let (left, right) = x.split_at_mut(i + s);
                let prev = &left[i..i + 16];
                let dst = &mut right[..16];
                let rhs = &b[i + s..i + s + 16];
                let l = &e[i..i + 16];
                for k in 0..16 {
                    dst[k] = l[k].mul_add(prev[k], rhs[k]);
                }
                i += 16;
            }
        }
        for j in i..e.len() {
            x[j + s] = e[j].mul_add(x[j], b[j + s]);
        }
        for (v, d) in x[e.len()..].iter_mut().zip(&self.inverse[e.len()..]) {
            *v *= d;
        }
        let mut i = e.len();
        if s >= 16 {
            while i >= 16 {
                i -= 16;
                let (left, right) = x.split_at_mut(i + s);
                let dst = &mut left[i..i + 16];
                let next = &right[..16];
                let d = &self.inverse[i..i + 16];
                let l = &e[i..i + 16];
                for k in 0..16 {
                    dst[k] = l[k].mul_add(next[k], dst[k] * d[k]);
                }
            }
        }
        for j in (0..i).rev() {
            x[j] = e[j].mul_add(x[j + s], x[j] * self.inverse[j]);
        }
        finite(x)
    }
}

impl ChainLdl {
    /// Fused numeric LDLᵀ and single solve for changing bands. Both x and
    /// work have length n. work stores reciprocal pivots. No factors persist.
    pub fn factor_solve(
        d: &[f64],
        e: &[f64],
        b: &[f64],
        x: &mut [f64],
        work: &mut [f64],
    ) -> Result<(), Error> {
        let n = d.len();
        if n <= e.len() || b.len() != n || x.len() != n || work.len() != n {
            return Err(Error::Dimension);
        }
        let s = n - e.len();
        for j in 0..s {
            work[j] = d[j].recip();
            x[j] = b[j] * work[j];
        }
        // The offset is also the independent vector length. A plain
        // recurrence lets LLVM choose a runtime-checked vector loop.
        for i in s..n {
            let v = e[i - s];
            work[i] = (-v * work[i - s]).mul_add(v, d[i]).recip();
            x[i] = (-v).mul_add(x[i - s], b[i]) * work[i];
        }
        // Fuse the validation pass into backward substitution. Positive
        // finite binary64 encodings occupy 1..INFINITY.to_bits().
        let valid = |v: f64| v.to_bits().wrapping_sub(1) < f64::INFINITY.to_bits() - 1;
        let mut ok = true;
        for j in e.len()..n {
            ok &= valid(work[j]) & x[j].is_finite();
        }
        for j in (0..e.len()).rev() {
            x[j] = (-e[j] * work[j]).mul_add(x[j + s], x[j]);
            ok &= valid(work[j]) & x[j].is_finite();
        }
        if !ok {
            for (j, &v) in work.iter().enumerate() {
                if !v.is_finite() || v == 0. {
                    // Distinguish an exactly zero pivot from a nonfinite input.
                    let pivot = if j < s {
                        d[j]
                    } else {
                        (-e[j - s] * work[j - s]).mul_add(e[j - s], d[j])
                    };
                    if pivot == 0. {
                        return Err(Error::NotPositiveDefinite(j));
                    }
                    return Err(Error::NonFinite);
                }
                if v < 0. {
                    return Err(Error::NotPositiveDefinite(j));
                }
            }
            return Err(Error::NonFinite);
        }
        Ok(())
    }
}
