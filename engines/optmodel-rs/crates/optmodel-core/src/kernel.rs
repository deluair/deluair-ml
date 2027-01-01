//! Separable convex allocation with a shared resource constraint.
use crate::{Error, Result};
use wide::{CmpGt, f64x4};
pub struct Allocation<'a> {
    mean: &'a [f64],
    inv: &'a [f64],
    cap: &'a [f64],
    lo: f64,
    hi: f64,
    total: f64,
}
impl<'a> Allocation<'a> {
    /// Inverse curvature must be strictly positive.
    pub fn new(mean: &'a [f64], inv: &'a [f64], cap: &'a [f64]) -> Result<Self> {
        if mean.is_empty() || inv.len() != mean.len() || cap.len() != mean.len() {
            return Err(Error::Invalid);
        }
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut total = 0.;
        let mut rounding = 0.;
        for ((&m, &w), &c) in mean.iter().zip(inv).zip(cap) {
            if !m.is_finite() || !w.is_finite() || w <= 0. || !c.is_finite() || c < 0. {
                return Err(Error::Invalid);
            }
            lo = lo.min(m - c / w);
            hi = hi.max(m);
            let adjusted = c - rounding;
            let next = total + adjusted;
            rounding = (next - total) - adjusted;
            total = next;
        }
        if !lo.is_finite() || !total.is_finite() {
            return Err(Error::Domain);
        }
        Ok(Self {
            mean,
            inv,
            cap,
            lo,
            hi,
            total,
        })
    }
    /// Minimize sum x²/(2 inv) - mean*x on [0,cap] with sum x = budget.
    /// Returns the equality multiplier.
    pub fn solve(&self, budget: f64, out: &mut [f64]) -> Result<f64> {
        if out.len() != self.mean.len() || !budget.is_finite() {
            return Err(Error::Invalid);
        }
        if budget < 0. || budget > self.total {
            return Err(Error::Infeasible);
        }
        if budget == 0. {
            out.fill(0.);
            return Ok(self.hi);
        }
        if budget == self.total {
            out.copy_from_slice(self.cap);
            return Ok(self.lo);
        }
        let (mut l, mut h) = (self.lo, self.hi);
        let mut t = l * 0.5 + h * 0.5;
        // On each linear segment the negative derivative is the sum of free
        // inverse curvatures. Keep a bracket for flat segments and overshoots.
        let (ms, mr) = self.mean.as_chunks::<4>();
        let (ws, wr) = self.inv.as_chunks::<4>();
        let (cs, cr) = self.cap.as_chunks::<4>();
        let (xs, xr) = out.as_chunks_mut::<4>();
        for iteration in 0..=2100 {
            let mut sums = f64x4::ZERO;
            let mut slopes = f64x4::ZERO;
            for (((x, m), w), c) in xs.iter_mut().zip(ms).zip(ws).zip(cs) {
                let w = f64x4::new(*w);
                let c = f64x4::new(*c);
                let v = (f64x4::new(*m) - t) * w;
                let clipped = v.fast_max(f64x4::ZERO).fast_min(c);
                *x = clipped.to_array();
                sums += clipped;
                slopes += w & v.cmp_gt(f64x4::ZERO) & c.cmp_gt(v);
            }
            let mut sums = sums.to_array();
            let mut slopes = slopes.to_array();
            for (j, (((x, &m), &w), &c)) in xr.iter_mut().zip(mr).zip(wr).zip(cr).enumerate() {
                let v = (m - t) * w;
                *x = v.clamp(0., c);
                sums[j] += *x;
                if v > 0. && v < c {
                    slopes[j] += w;
                }
            }
            let residual = sums.iter().sum::<f64>() - budget;
            if residual.abs() <= 16. * f64::EPSILON * budget {
                return Ok(t);
            }
            if residual > 0. {
                l = t;
            } else {
                h = t;
            }
            let slope = slopes.iter().sum::<f64>();
            let next = t + residual / slope;
            t = if iteration < 12 && slope > 0. && next > l && next < h {
                next
            } else {
                let mid = l * 0.5 + h * 0.5;
                if mid == l || mid == h {
                    return if residual.abs() <= 1e-10 * budget {
                        Ok(t)
                    } else {
                        Err(Error::Numerical)
                    };
                }
                mid
            };
        }
        Err(Error::Numerical)
    }
}

/// Independent rows with common inverse curvatures, caps and budget.
pub struct Batch<'a> {
    problems: Vec<Allocation<'a>>,
    width: usize,
}
impl<'a> Batch<'a> {
    pub fn new(means: &'a [f64], inv: &'a [f64], cap: &'a [f64]) -> Result<Self> {
        let width = inv.len();
        if width == 0 || means.is_empty() || !means.len().is_multiple_of(width) {
            return Err(Error::Invalid);
        }
        let problems = means
            .chunks_exact(width)
            .map(|row| Allocation::new(row, inv, cap))
            .collect::<Result<_>>()?;
        Ok(Self { problems, width })
    }

    /// Each worker writes a disjoint contiguous block, with no per-row allocation.
    pub fn solve(
        &self,
        budget: f64,
        workers: usize,
        out: &mut [f64],
        dual: &mut [f64],
    ) -> Result<()> {
        if workers == 0 || dual.len() != self.problems.len() || out.len() != dual.len() * self.width
        {
            return Err(Error::Invalid);
        }
        let block = dual.len().div_ceil(workers);
        let solve = |rows: &[Allocation], x: &mut [f64], lambda: &mut [f64]| -> Result<()> {
            for ((p, row), t) in rows.iter().zip(x.chunks_exact_mut(self.width)).zip(lambda) {
                *t = p.solve(budget, row)?;
            }
            Ok(())
        };
        if workers == 1 {
            return solve(&self.problems, out, dual);
        }
        std::thread::scope(|scope| {
            let mut blocks = self
                .problems
                .chunks(block)
                .zip(out.chunks_mut(block * self.width))
                .zip(dual.chunks_mut(block));
            let ((first, x), lambda) = blocks.next().unwrap();
            let mut jobs = Vec::with_capacity(blocks.len());
            for ((rows, x), lambda) in blocks {
                jobs.push(scope.spawn(move || solve(rows, x, lambda)));
            }
            let local = solve(first, x, lambda);
            for job in jobs {
                job.join().map_err(|_| Error::Numerical)??;
            }
            local
        })
    }
}
