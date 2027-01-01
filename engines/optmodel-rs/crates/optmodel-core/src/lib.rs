//! Sparse algebraic minimization, network optimization and decomposition.
mod expr;
pub use expr::*;
pub mod decomposition;
pub mod kernel;
pub mod network;
pub mod panel;
mod sqp;
pub mod tracking;
use clarabel::{algebra::CscMatrix, solver::*};
use highs::{HighsModelStatus as Status, RowProblem, Sense};

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    Invalid,
    Domain,
    Unsupported,
    Infeasible,
    Unbounded,
    Limit,
    Numerical,
    Backend(String),
}
pub type Result<T> = std::result::Result<T, Error>;
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    Primal,
    Dual,
    Milp,
    Interior,
}
#[derive(Debug)]
pub struct Solution {
    pub x: Vec<f64>,
    pub objective: f64,
    /// Shadow prices with respect to scalar RHS values. Empty for integer models.
    pub dual: Vec<f64>,
}
/// Maximum absolute violations in the original units of each model component.
#[derive(Debug, Default)]
pub struct Violations {
    pub bounds: f64,
    pub integer: f64,
    pub equality: f64,
    pub inequality: f64,
    pub cone: f64,
}
impl Violations {
    pub fn max(&self) -> f64 {
        self.bounds
            .max(self.integer)
            .max(self.equality)
            .max(self.inequality)
            .max(self.cone)
    }
}
#[derive(Clone, Default)]
pub struct Model {
    bounds: Vec<(f64, f64, bool)>,
    objective: Option<Expr>,
    rows: Vec<(Expr, bool)>,
    cones: Vec<Vec<Expr>>,
}
impl Model {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn var(&mut self, lower: f64, upper: f64, integer: bool) -> Expr {
        let x = Expr::var(self.bounds.len());
        self.bounds.push((lower, upper, integer));
        x
    }
    pub fn minimize(&mut self, f: impl Into<Expr>) {
        self.objective = Some(f.into())
    }
    pub fn le(&mut self, lhs: Expr, rhs: impl Into<Expr>) {
        self.rows.push((lhs - rhs.into(), false))
    }
    pub fn eq(&mut self, lhs: Expr, rhs: impl Into<Expr>) {
        self.rows.push((lhs - rhs.into(), true))
    }
    /// Require ||tail||₂ <= head.
    pub fn soc(&mut self, head: Expr, tail: impl IntoIterator<Item = Expr>) {
        self.cones.push(std::iter::once(head).chain(tail).collect())
    }
    fn validate(&self) -> Result<()> {
        if self.bounds.is_empty()
            || self.bounds.iter().any(|&(l, u, _)| {
                l.is_nan() || u.is_nan() || l > u || l == f64::INFINITY || u == f64::NEG_INFINITY
            })
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    pub fn violations(&self, x: &[f64]) -> Result<Violations> {
        self.validate()?;
        if x.len() != self.bounds.len() || x.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid);
        }
        let mut r = Violations::default();
        for (&v, &(l, u, int)) in x.iter().zip(&self.bounds) {
            r.bounds = r.bounds.max(l - v).max(v - u);
            if int {
                r.integer = r.integer.max((v - v.round()).abs());
            }
        }
        let mut stack = Vec::new();
        for (e, eq) in &self.rows {
            let v = e.value(x, &mut stack)?;
            if *eq {
                r.equality = r.equality.max(v.abs());
            } else {
                r.inequality = r.inequality.max(v);
            }
        }
        for c in &self.cones {
            if c.len() < 2 {
                return Err(Error::Invalid);
            }
            let mut norm = 0_f64;
            for e in &c[1..] {
                norm = norm.hypot(e.value(x, &mut stack)?);
            }
            r.cone = r.cone.max(norm - c[0].value(x, &mut stack)?);
        }
        Ok(r)
    }
    pub fn derivatives(&self, x: &[f64]) -> Result<(Jet, Vec<Jet>)> {
        if x.len() != self.bounds.len() || x.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid);
        }
        Ok((
            self.objective
                .as_ref()
                .map(|f| f.eval(x))
                .transpose()?
                .unwrap_or_default(),
            self.rows
                .iter()
                .map(|(r, _)| r.eval(x))
                .collect::<Result<_>>()?,
        ))
    }
    pub fn solve(&self, method: Method) -> Result<Solution> {
        let s = self.solve_backend(method)?;
        if !s.objective.is_finite()
            || s.dual.iter().chain(&s.x).any(|v| !v.is_finite())
            || self.violations(&s.x)?.max() > 1e-6
        {
            return Err(Error::Numerical);
        }
        Ok(s)
    }
    fn solve_backend(&self, method: Method) -> Result<Solution> {
        self.validate()?;
        if self.rows.iter().any(|(e, _)| e.degree() > 1)
            || self
                .objective
                .as_ref()
                .is_some_and(|e| e.degree() > if method == Method::Interior { 2 } else { 1 })
            || (method != Method::Interior && !self.cones.is_empty())
            || (method != Method::Milp && self.bounds.iter().any(|b| b.2))
        {
            return Err(Error::Unsupported);
        }
        let n = self.bounds.len();
        let zero = vec![0.; n];
        let (f, rows) = self.derivatives(&zero)?;
        let mut q = zero.clone();
        for (&i, &v) in &f.grad {
            q[i] = v
        }
        if method == Method::Interior {
            check_convex(&f.hess, n)?;
            let mut a = Matrix::default();
            let mut b = vec![];
            let mut cones = vec![];
            for (r, (_, eq)) in rows.iter().zip(&self.rows) {
                a.row(&mut b, r, 1.);
                cones.push(if *eq {
                    ZeroConeT(1)
                } else {
                    NonnegativeConeT(1)
                })
            }
            let k = b.len();
            for (i, &(l, u, _)) in self.bounds.iter().enumerate() {
                for (v, s) in [(u, 1.), (-l, -1.)] {
                    if v.is_finite() {
                        a.push(b.len(), i, s);
                        b.push(v)
                    }
                }
            }
            if b.len() > k {
                cones.push(NonnegativeConeT(b.len() - k))
            }
            for c in &self.cones {
                if c.len() < 2 || c.iter().any(|e| e.degree() > 1) {
                    return Err(Error::Invalid);
                }
                for e in c {
                    a.row(&mut b, &e.eval(&zero)?, -1.)
                }
                cones.push(SecondOrderConeT(c.len()))
            }
            let mut sol = conic(f.hess, q, a, b, cones)?;
            sol.objective += f.value;
            sol.dual.truncate(k);
            return Ok(sol);
        }
        let mut p = RowProblem::new();
        let cols: Vec<_> = self
            .bounds
            .iter()
            .zip(q)
            .map(|(&(l, u, int), cost)| p.add_column_with_integrality(cost, l..=u, int))
            .collect();
        for (r, (_, eq)) in rows.iter().zip(&self.rows) {
            let lo = if *eq { -r.value } else { f64::NEG_INFINITY };
            p.add_row(lo..=-r.value, r.grad.iter().map(|(&i, &v)| (cols[i], v)));
        }
        let mut model = p
            .try_optimise(Sense::Minimise)
            .map_err(|_| Error::Invalid)?;
        model.make_quiet();
        model.set_option("presolve", "on");
        if method != Method::Milp {
            model.set_option("solver", "simplex");
            model.set_option(
                "simplex_strategy",
                if method == Method::Primal { 4 } else { 1 },
            );
        } else {
            model.set_option("mip_rel_gap", 0.0);
            model.set_option("mip_abs_gap", 0.0);
            model.set_option("mip_heuristic_run_rins", true);
        }
        let s = model.try_solve().map_err(|_| Error::Numerical)?;
        match s.status() {
            Status::Optimal => {
                let sol = s.get_solution();
                Ok(Solution {
                    x: sol.columns().to_vec(),
                    objective: s.objective_value() + f.value,
                    dual: if self.bounds.iter().any(|b| b.2) {
                        vec![]
                    } else {
                        sol.dual_rows().to_vec()
                    },
                })
            }
            Status::Infeasible => Err(Error::Infeasible),
            Status::Unbounded => Err(Error::Unbounded),
            other => Err(Error::Backend(format!("{other:?}"))),
        }
    }
}
#[derive(Default)]
struct Matrix(Vec<usize>, Vec<usize>, Vec<f64>);
impl Matrix {
    fn push(&mut self, i: usize, j: usize, v: f64) {
        self.0.push(i);
        self.1.push(j);
        self.2.push(v)
    }
    fn row(&mut self, b: &mut Vec<f64>, r: &Jet, sign: f64) {
        for (&j, &v) in &r.grad {
            self.push(b.len(), j, sign * v)
        }
        b.push(-sign * r.value)
    }
    fn finish(self, m: usize, n: usize) -> CscMatrix<f64> {
        CscMatrix::new_from_triplets(m, n, self.0, self.1, self.2)
    }
}
fn conic(
    h: Hessian,
    q: Vec<f64>,
    a: Matrix,
    b: Vec<f64>,
    cones: Vec<SupportedConeT<f64>>,
) -> Result<Solution> {
    let n = q.len();
    let mut p = Matrix::default();
    for ((i, j), v) in h {
        p.push(i, j, v)
    }
    let settings = DefaultSettings {
        verbose: false,
        tol_gap_abs: 1e-10,
        tol_gap_rel: 1e-10,
        tol_feas: 1e-10,
        ..Default::default()
    };
    let mut solver = DefaultSolver::new(
        &p.finish(n, n),
        &q,
        &a.finish(b.len(), n),
        &b,
        &cones,
        settings,
    )
    .map_err(|e| Error::Backend(e.to_string()))?;
    solver.solve();
    let s = solver.solution;
    match s.status {
        SolverStatus::Solved => Ok(Solution {
            x: s.x,
            objective: s.obj_val,
            dual: s.z.into_iter().map(|z| -z).collect(),
        }),
        SolverStatus::PrimalInfeasible => Err(Error::Infeasible),
        SolverStatus::DualInfeasible => Err(Error::Unbounded),
        other => Err(Error::Backend(format!("{other:?}"))),
    }
}

/// Unpivoted sparse LDLᵀ on a diagonally equilibrated symmetric matrix.
/// A zero pivot in a PSD Schur complement requires a zero residual row.
fn check_convex(h: &Hessian, n: usize) -> Result<()> {
    if h.is_empty() {
        return Ok(());
    }
    let mut scale = vec![0.; n];
    for (&(i, j), &v) in h {
        if i == j {
            if v < 0. {
                return Err(Error::Unsupported);
            }
            scale[i] = v.sqrt();
        }
    }
    let mut rows = vec![Gradient::new(); n];
    for (&(i, j), &v) in h {
        if i != j {
            let a = v / scale[i] / scale[j];
            if !a.is_finite() || a.abs() > 1. + 1e-12 {
                return Err(Error::Unsupported);
            }
            rows[i].insert(j, a);
        } else {
            rows[i].insert(i, 1.);
        }
    }
    for k in 0..n {
        let mut row = std::mem::take(&mut rows[k]);
        let d = row.remove(&k).unwrap_or_default();
        if !d.is_finite() || d < -1e-12 {
            return Err(Error::Unsupported);
        }
        if d <= 0. {
            if row.values().any(|v| v.abs() > 1e-12) {
                return Err(Error::Unsupported);
            }
            continue;
        }
        for (&i, &a) in &row {
            for (&j, &b) in row.range(i..) {
                *rows[i].entry(j).or_default() -= a * b / d;
            }
        }
    }
    Ok(())
}
