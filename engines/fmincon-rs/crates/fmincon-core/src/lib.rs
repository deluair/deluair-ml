#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(i32)]
pub enum Status {
    Converged = 0,
    MaxIterations,
    NumericalFailure,
    Infeasible,
    Stalled,
    InvalidInput,
}
#[derive(Debug)]
pub struct Solution {
    pub x: Vec<f64>,
    pub value: f64,
    pub iterations: usize,
    pub status: Status,
    pub optimality: f64,
    pub violation: f64,
}
#[derive(Clone, Copy)]
pub struct Options {
    pub tol: f64,
    pub max_iter: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            tol: 1e-8,
            max_iter: 200,
        }
    }
}
#[derive(Clone, Copy)]
pub struct Bounds<'a> {
    pub lower: &'a [f64],
    pub upper: &'a [f64],
}
impl Bounds<'_> {
    pub fn valid(self, n: usize) -> bool {
        self.lower.len() == n
            && self.upper.len() == n
            && self
                .lower
                .iter()
                .zip(self.upper)
                .all(|(&l, &u)| l <= u && l < f64::INFINITY && u > f64::NEG_INFINITY)
    }
}
#[derive(Clone, Copy)]
pub struct Linear<'a> {
    pub a: &'a [f64],
    pub b: &'a [f64],
    pub eq: usize,
}
impl Solution {
    pub fn invalid() -> Self {
        Self {
            x: vec![],
            value: f64::NAN,
            iterations: 0,
            status: Status::InvalidInput,
            optimality: f64::INFINITY,
            violation: f64::INFINITY,
        }
    }
}
pub fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
pub fn norm_inf(x: &[f64]) -> f64 {
    x.iter().fold(0f64, |v, a| v.max(a.abs()))
}
mod linalg;
pub use linalg::*;
mod qp;
pub use qp::*;
mod nlp;
pub use nlp::*;
mod ffi;
mod least;
pub use least::*;

/// Workspace for min ||x-y||² subject to x[i] <= x[i+1].
#[derive(Default)]
pub struct Isotonic {
    sizes: Vec<usize>,
}
impl Isotonic {
    /// Pool adjacent violators in linear time. Reject empty or nonfinite data.
    pub fn project(&mut self, y: &[f64], x: &mut [f64]) -> bool {
        if y.is_empty() || y.len() != x.len() {
            return false;
        }
        if self.sizes.len() < y.len() {
            self.sizes.resize(y.len(), 0);
        }
        let sizes = &mut self.sizes[..y.len()];
        // Store pool means directly in the output. A descending run
        // necessarily pools, so it only needs one division.
        let mut pools = 0;
        let mut i = 0;
        while i < y.len() {
            let start = i;
            let mut sum = y[i];
            i += 1;
            while i < y.len() && y[i] < y[i - 1] {
                sum += y[i];
                i += 1;
            }
            let mut count = i - start;
            if !sum.is_finite() {
                return false;
            }
            let mut mean = if count == 1 { sum } else { sum / count as f64 };
            while pools > 0 && x[pools - 1] > mean {
                pools -= 1;
                let size = sizes[pools];
                count += size;
                sum += x[pools] * size as f64;
                if !sum.is_finite() {
                    return false;
                }
                mean = sum / count as f64;
            }
            x[pools] = mean;
            sizes[pools] = count;
            pools += 1;
        }
        let mut end = y.len();
        while end > pools {
            pools -= 1;
            let mean = x[pools];
            let start = end - sizes[pools];
            x[start..end].fill(mean);
            end = start;
        }
        true
    }
}
