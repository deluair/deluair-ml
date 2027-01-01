//! Model-independent conformal calibration. Alpha denotes miscoverage.
mod causal;
mod online;
mod regression;
pub use causal::*;
pub use online::*;
pub use regression::*;

pub type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub lower: f64,
    pub upper: f64,
}
impl Interval {
    pub const FULL: Self = Self {
        lower: f64::NEG_INFINITY,
        upper: f64::INFINITY,
    };
    pub const EMPTY: Self = Self {
        lower: f64::INFINITY,
        upper: f64::NEG_INFINITY,
    };
    pub fn contains(self, y: f64) -> bool {
        self.lower <= y && y <= self.upper
    }
    pub fn is_empty(self) -> bool {
        self.lower > self.upper
    }
    fn expand(self, q: f64) -> Self {
        let lower = self.lower - q;
        let upper = self.upper + q;
        if lower > upper {
            Self::EMPTY
        } else {
            Self { lower, upper }
        }
    }
    fn point(x: f64) -> Self {
        Self { lower: x, upper: x }
    }
}
fn probability(a: f64) -> Result<()> {
    if a > 0. && a < 1. {
        Ok(())
    } else {
        Err("expected probability strictly between zero and one")
    }
}
fn finite(x: f64) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err("nonfinite input or arithmetic overflow")
    }
}
fn validate(xs: &[f64]) -> Result<()> {
    if xs.is_empty() || !xs.iter().all(|x| x.is_finite()) {
        Err("expected nonempty finite sample")
    } else {
        Ok(())
    }
}
fn error(y: f64, p: f64) -> Result<f64> {
    finite((y - p).abs())
}
fn select(xs: &mut [f64], index: usize) -> f64 {
    *xs.select_nth_unstable_by(index, f64::total_cmp).1
}
// Zero-based, with index n denoting the test atom at infinity.
fn index(n: usize, a: f64) -> usize {
    n - tail_count(n + 1, a)
}

fn tail_count(size: usize, alpha: f64) -> usize {
    // Compare at the representable rational boundary (e.g. 15/22).
    let m = size as f64;
    let product = m * alpha;
    let k = product as usize;
    if (product - product.round()).abs() > f64::EPSILON * m {
        return k;
    }
    if k as f64 / m > alpha {
        k - 1
    } else {
        k + usize::from((k + 1) as f64 / m <= alpha)
    }
}

/// Upper split-conformal order statistic. Permutes the scores.
pub fn quantile(scores: &mut [f64], alpha: f64) -> Result<f64> {
    probability(alpha)?;
    validate(scores)?;
    let k = index(scores.len(), alpha);
    Ok(if k == scores.len() {
        f64::INFINITY
    } else {
        select(scores, k)
    })
}
pub fn split(y: &[f64], fit: &[f64], test: f64, alpha: f64) -> Result<Interval> {
    let mut scores = residuals(y, fit)?;
    Ok(Interval::point(finite(test)?).expand(quantile(&mut scores, alpha)?))
}
fn residuals(y: &[f64], fit: &[f64]) -> Result<Vec<f64>> {
    if y.len() != fit.len() || y.is_empty() {
        return Err("expected aligned nonempty predictions");
    }
    y.iter().zip(fit).map(|(&y, &p)| error(y, p)).collect()
}

#[derive(Clone, Copy, Debug)]
pub struct Band {
    pub lower: f64,
    pub upper: f64,
}
impl Band {
    fn checked(self) -> Result<Interval> {
        if self.lower > self.upper {
            return Err("crossed quantile predictions");
        }
        Ok(Interval {
            lower: finite(self.lower)?,
            upper: finite(self.upper)?,
        })
    }
    pub fn score(self, y: f64) -> Result<f64> {
        let p = self.checked()?;
        finite((p.lower - finite(y)?).max(y - p.upper))
    }
    pub fn calibrated(self, q: f64) -> Result<Interval> {
        if q.is_nan() {
            return Err("invalid correction");
        }
        Ok(self.checked()?.expand(q))
    }
}
pub fn cqr(y: &[f64], fit: &[Band], test: Band, alpha: f64) -> Result<Interval> {
    if y.len() != fit.len() {
        return Err("misaligned quantile predictions");
    }
    let mut scores = fit
        .iter()
        .zip(y)
        .map(|(b, &v)| b.score(v))
        .collect::<Result<Vec<_>>>()?;
    test.calibrated(quantile(&mut scores, alpha)?)
}

/// Reusable workspace for multiple test points with the same held-out residuals.
pub struct Plus {
    errors: Vec<f64>,
    folds: Vec<usize>,
    models: usize,
    lo: Vec<f64>,
    hi: Vec<f64>,
    radius: Option<(usize, f64)>,
}
impl Plus {
    pub fn jackknife(y: &[f64], loo: &[f64]) -> Result<Self> {
        if y.len() < 2 {
            return Err("need at least two models");
        }
        Ok(Self::from_folds(
            residuals(y, loo)?,
            (0..y.len()).collect(),
            y.len(),
        ))
    }
    /// Each fold ID indexes the model trained without that fold.
    pub fn cv(y: &[f64], held_out: &[f64], folds: &[usize]) -> Result<Self> {
        let n = y.len();
        if folds.len() != n || folds.iter().any(|&i| i >= n) {
            return Err("invalid fold indices");
        }
        let models = folds.iter().max().copied().unwrap_or(0) + 1;
        let mut used = vec![false; models];
        for &i in folds {
            used[i] = true
        }
        if models < 2 || used.contains(&false) {
            return Err("need contiguous zero-based folds and at least two models");
        }
        Ok(Self::from_folds(
            residuals(y, held_out)?,
            folds.to_vec(),
            models,
        ))
    }
    fn from_folds(errors: Vec<f64>, folds: Vec<usize>, models: usize) -> Self {
        let n = errors.len();
        Self {
            errors,
            folds,
            models,
            lo: vec![0.; n],
            hi: vec![0.; n],
            radius: None,
        }
    }
    fn check(&self, p: &[f64], a: f64) -> Result<usize> {
        probability(a)?;
        if p.len() != self.models {
            return Err("expected one test prediction per model");
        }
        validate(p)?;
        Ok(index(self.errors.len(), a))
    }
    pub fn predict(&mut self, p: &[f64], alpha: f64) -> Result<Interval> {
        let k = self.check(p, alpha)?;
        let n = self.errors.len();
        if k == n {
            return Ok(Interval::FULL);
        }
        for (i, (&r, &j)) in self.errors.iter().zip(&self.folds).enumerate() {
            self.lo[i] = p[j] - r;
            self.hi[i] = p[j] + r;
        }
        Ok(Interval {
            lower: select(&mut self.lo, n - 1 - k),
            upper: select(&mut self.hi, k),
        })
    }
    pub fn minmax(&mut self, p: &[f64], alpha: f64) -> Result<Interval> {
        let k = self.check(p, alpha)?;
        if self.models != self.errors.len() {
            return Err("minmax requires leave-one-out fits");
        }
        if k == self.errors.len() {
            return Ok(Interval::FULL);
        }
        let radius = match self.radius {
            Some((rank, q)) if rank == k => q,
            _ => {
                self.lo.copy_from_slice(&self.errors);
                let q = select(&mut self.lo, k);
                self.radius = Some((k, q));
                q
            }
        };
        Ok(Interval {
            lower: p.iter().copied().fold(f64::INFINITY, f64::min),
            upper: p.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        }
        .expand(radius))
    }
}
