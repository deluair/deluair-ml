//! Smooth nonlinear minimization. Constraint convention: equalities first,
//! followed by inequalities c(x) >= 0. Hessian of f + lambda^T c.
/// Analytic derivatives of a smooth objective and optional constraints.
pub trait Problem {
    /// Return the objective and overwrite every gradient component.
    fn objective(&self, x: &[f64], gradient: &mut [f64]) -> f64;
    /// Fixed counts of equality and inequality constraints, respectively.
    fn dimensions(&self) -> (usize, usize) {
        (0, 0)
    }
    /// Fill every constraint value and append Jacobian triplets to the empty buffer.
    fn constraints(&self, _x: &[f64], _values: &mut [f64], _jacobian: &mut Sparse) {}
    /// Append the lower triangle of the Lagrangian Hessian. Return false if unavailable.
    /// Multipliers follow constraint order and exclude variable bounds.
    fn hessian(&self, _x: &[f64], _lambda: &[f64], _lower: &mut Sparse) -> bool {
        false
    }
}
/// Zero-based (row, column, value) triplets. Repeated entries are summed.
pub type Sparse = Vec<(usize, usize, f64)>;
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Absolute first-order stopping tolerance, positive and finite.
    pub tol: f64,
    pub max_iter: usize,
    /// Number of L-BFGS-B correction pairs, capped at the dimension.
    pub memory: usize,
    /// Initial Euclidean trust radius.
    pub radius: f64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            tol: 1e-7,
            max_iter: 500,
            memory: 10,
            radius: 1.,
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    Converged,
    MaxIterations,
    Stalled,
    InvalidInput,
    NonFinite,
    MissingHessian,
}
#[derive(Debug)]
pub struct Solution {
    pub x: Vec<f64>,
    pub value: f64,
    pub iterations: usize,
    pub status: Status,
    /// Method-specific first-order residual. Check status before using it.
    pub residual: f64,
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn inf(a: &[f64]) -> f64 {
    a.iter().fold(0f64, |m, x| m.max(x.abs()))
}

mod trust;
pub use trust::{CgStop, CgWorkspace};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    InteriorPoint,
    Lbfgsb,
    Slsqp,
    TrustRegion,
}

/// Minimize from a finite starting point. Use signed infinities for absent bounds.
/// The box solver rejects general constraints. Newton-CG is unconstrained.
pub fn minimize(
    p: &dyn Problem,
    method: Method,
    mut x: Vec<f64>,
    lo: &[f64],
    hi: &[f64],
    o: Options,
) -> Solution {
    let n = x.len();
    if n == 0
        || lo.len() != n
        || hi.len() != n
        || !o.tol.is_finite()
        || o.tol <= 0.
        || !o.radius.is_finite()
        || o.radius <= 0.
        || o.memory == 0
        || (matches!(method, Method::TrustRegion | Method::Lbfgsb) && p.dimensions() != (0, 0))
        || (0..n).any(|i| {
            !x[i].is_finite()
                || !(lo[i] <= hi[i] && lo[i] < f64::INFINITY && hi[i] > f64::NEG_INFINITY)
                || (method == Method::TrustRegion && (lo[i].is_finite() || hi[i].is_finite()))
        })
    {
        return Solution {
            x,
            value: f64::NAN,
            iterations: 0,
            status: Status::InvalidInput,
            residual: f64::INFINITY,
        };
    }
    for i in 0..n {
        x[i] = x[i].clamp(lo[i], hi[i]);
    }
    match method {
        Method::TrustRegion => trust::solve(p, x, o),
        Method::InteriorPoint => ip::solve(p, x, lo, hi, o),
        Method::Slsqp => sqp::solve(p, x, lo, hi, o),
        Method::Lbfgsb => box_solver::solve(p, x, lo, hi, o),
    }
}
mod box_solver;
mod ip;
mod sqp;
