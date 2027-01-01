//! Sparse convex optimization. P stores only the upper triangle.
mod admm;
mod certificate;
mod lp;
mod panel;
pub use admm::*;
use clarabel::solver::{DefaultSettings, DefaultSolver, IPSolver};
pub use clarabel::{
    algebra::CscMatrix as Csc,
    solver::{DefaultSolution, SolverStatus, SupportedConeT as Cone},
};
pub use lp::*;
pub use panel::*;

pub type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Debug)]
pub struct Qp {
    pub p: Csc,
    pub q: Vec<f64>,
    pub a: Csc,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

fn finite(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_finite())
}

fn matrix(a: &Csc, m: usize, n: usize) -> bool {
    a.m == m
        && a.n == n
        && a.colptr.len() == n + 1
        && a.colptr[0] == 0
        && a.colptr.windows(2).all(|w| w[0] <= w[1])
        && a.colptr[n] == a.nzval.len()
        && a.nzval.len() == a.rowval.len()
        && finite(&a.nzval)
        && a.check_format().is_ok()
}

fn validate(p: &Csc, q: &[f64], a: &Csc, m: usize) -> Result<()> {
    let n = q.len();
    if n == 0
        || !finite(q)
        || !matrix(a, m, n)
        || !matrix(p, n, n)
        || (0..n).any(|j| {
            p.rowval[p.colptr[j]..p.colptr[j + 1]]
                .iter()
                .any(|&i| i > j)
        })
    {
        return Err(
            "invalid dimensions, nonfinite data or noncanonical CSC (P must be upper triangular)"
                .into(),
        );
    }
    // A PSD matrix has nonnegative diagonals and 2x2 principal minors.
    // The last entry of each nonempty upper CSC column is its diagonal, if present.
    let diagonal = |j: usize| {
        let end = p.colptr[j + 1];
        if end > p.colptr[j] && p.rowval[end - 1] == j {
            p.nzval[end - 1]
        } else {
            0.
        }
    };
    for j in 0..n {
        let d = diagonal(j);
        if d < 0. {
            return Err("negative Hessian diagonal".into());
        }
        for k in p.colptr[j]..p.colptr[j + 1] {
            let i = p.rowval[k];
            if i != j && p.nzval[k].abs() > d.sqrt() * diagonal(i).sqrt() * (1. + 8. * f64::EPSILON)
            {
                return Err("indefinite Hessian principal minor".into());
            }
        }
    }
    Ok(())
}

/// Solve min x'Px/2 + q'x subject to Ax+s=b, s in the ordered cone product.
pub fn conic(
    p: &Csc,
    q: &[f64],
    a: &Csc,
    b: &[f64],
    cones: &[Cone<f64>],
) -> Result<DefaultSolution<f64>> {
    validate(p, q, a, b.len())?;
    solve_cones(p, q, a, b, cones)
}

fn solve_cones(
    p: &Csc,
    q: &[f64],
    a: &Csc,
    b: &[f64],
    cones: &[Cone<f64>],
) -> Result<DefaultSolution<f64>> {
    let mut rows = 0usize;
    for cone in cones {
        let d = match cone {
            Cone::ZeroConeT(d) | Cone::NonnegativeConeT(d) | Cone::SecondOrderConeT(d)
                if *d > 0 =>
            {
                *d
            }
            Cone::ExponentialConeT() => 3,
            _ => return Err("unsupported or empty cone".into()),
        };
        rows = rows.checked_add(d).ok_or("cone size overflow")?;
    }
    if rows != b.len() || !finite(b) {
        return Err("invalid cone RHS".into());
    }
    if b.iter()
        .any(|&x| x.abs() >= (1. - 10. * f64::EPSILON) * clarabel::get_infinity())
    {
        return Err("rescale RHS below Clarabel infinity threshold".into());
    }
    let mut settings = DefaultSettings {
        verbose: false,
        direct_solve_method: "qdldl".into(),
        equilibrate_enable: true,
        ..Default::default()
    };
    if cones
        .iter()
        .all(|c| matches!(c, Cone::ZeroConeT(_) | Cone::NonnegativeConeT(_)))
    {
        settings.tol_gap_abs = 1e-11;
        settings.tol_gap_rel = 1e-11;
        settings.tol_feas = 1e-11;
    }
    let mut solver = DefaultSolver::new(p, q, a, b, cones, settings).map_err(|e| e.to_string())?;
    solver.solve();
    Ok(solver.solution)
}

impl Qp {
    /// JSON uses canonical CSC objects and null for an unbounded side.
    pub fn read_json(reader: impl std::io::Read) -> Result<Self> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Input {
            p: Csc,
            q: Vec<f64>,
            a: Csc,
            lower: Vec<Option<f64>>,
            upper: Vec<Option<f64>>,
        }
        let input: Input = serde_json::from_reader(reader).map_err(|e| e.to_string())?;
        let model = Self {
            p: input.p,
            q: input.q,
            a: input.a,
            lower: input
                .lower
                .into_iter()
                .map(|x| x.unwrap_or(f64::NEG_INFINITY))
                .collect(),
            upper: input
                .upper
                .into_iter()
                .map(|x| x.unwrap_or(f64::INFINITY))
                .collect(),
        };
        model.validate()?;
        Ok(model)
    }

    pub fn validate(&self) -> Result<()> {
        validate(&self.p, &self.q, &self.a, self.lower.len())?;
        if self.lower.len() != self.upper.len()
            || self
                .lower
                .iter()
                .zip(&self.upper)
                .any(|(&l, &u)| !(l <= u && l < f64::INFINITY && u > f64::NEG_INFINITY))
        {
            return Err("invalid row bounds".into());
        }
        Ok(())
    }
    /// Duals follow the expanded row order (equalities, then lower and upper faces).
    pub fn ipm(&self) -> Result<DefaultSolution<f64>> {
        self.validate()?;
        let mut b = Vec::new();
        let mut faces = vec![[None; 2]; self.a.m];
        for (i, (&l, &u)) in self.lower.iter().zip(&self.upper).enumerate() {
            if l == u {
                faces[i][0] = Some((b.len(), 1.));
                b.push(u)
            }
        }
        let eq = b.len();
        for (i, (&l, &u)) in self.lower.iter().zip(&self.upper).enumerate() {
            if l != u {
                if l.is_finite() {
                    faces[i][0] = Some((b.len(), -1.));
                    b.push(-l)
                }
                if u.is_finite() {
                    faces[i][1] = Some((b.len(), 1.));
                    b.push(u)
                }
            }
        }
        let mut cones = Vec::new();
        if eq > 0 {
            cones.push(Cone::ZeroConeT(eq))
        }
        if b.len() > eq {
            cones.push(Cone::NonnegativeConeT(b.len() - eq))
        }
        // Two ordered passes retain canonical CSC even when equalities and bounds alternate.
        let mut ptr = Vec::with_capacity(self.a.n + 1);
        let mut row = Vec::with_capacity(self.a.nnz());
        let mut values = Vec::with_capacity(self.a.nnz());
        ptr.push(0);
        for j in 0..self.a.n {
            for equality in [true, false] {
                for k in self.a.colptr[j]..self.a.colptr[j + 1] {
                    for &(i, sign) in faces[self.a.rowval[k]].iter().flatten() {
                        if (i < eq) == equality {
                            row.push(i);
                            values.push(sign * self.a.nzval[k]);
                        }
                    }
                }
            }
            ptr.push(row.len());
        }
        let a = Csc::new(b.len(), self.a.n, ptr, row, values);
        solve_cones(&self.p, &self.q, &a, &b, &cones)
    }
}

#[derive(Debug, serde::Serialize)]
pub struct Residuals {
    pub primal: f64,
    pub stationarity: f64,
    pub complementarity: f64,
    pub dual_sign: f64,
}

impl Qp {
    /// Map Clarabel's expanded face multipliers to the OSQP signed row convention.
    pub fn row_duals(&self, z: &[f64]) -> Result<Vec<f64>> {
        self.validate()?;
        let mut y = vec![0.; self.a.m];
        let mut duals = z.iter().copied();
        if !finite(z) {
            return Err("nonfinite multipliers".into());
        }
        for (i, v) in y.iter_mut().enumerate() {
            if self.lower[i] == self.upper[i] {
                *v = duals.next().ok_or("missing equality multiplier")?;
            }
        }
        for (i, v) in y.iter_mut().enumerate() {
            if self.lower[i] != self.upper[i] {
                if self.lower[i].is_finite() {
                    *v -= duals.next().ok_or("missing lower multiplier")?;
                }
                if self.upper[i].is_finite() {
                    *v += duals.next().ok_or("missing upper multiplier")?;
                }
            }
        }
        if duals.next().is_some() {
            return Err("extra multipliers".into());
        }
        Ok(y)
    }

    /// Infinity norms in original units. Positive row multipliers price upper bounds.
    pub fn residuals(&self, x: &[f64], y: &[f64]) -> Result<Residuals> {
        self.validate()?;
        if x.len() != self.a.n || y.len() != self.a.m || !finite(x) || !finite(y) {
            return Err("invalid primal or dual vector".into());
        }
        let mut ax = vec![0.; self.a.m];
        let mut grad = self.q.clone();
        for j in 0..self.a.n {
            for k in self.p.colptr[j]..self.p.colptr[j + 1] {
                let i = self.p.rowval[k];
                grad[i] += self.p.nzval[k] * x[j];
                if j != i {
                    grad[j] += self.p.nzval[k] * x[i];
                }
            }
            for k in self.a.colptr[j]..self.a.colptr[j + 1] {
                let i = self.a.rowval[k];
                ax[i] += self.a.nzval[k] * x[j];
                grad[j] += self.a.nzval[k] * y[i];
            }
        }
        if !finite(&ax) || !finite(&grad) {
            return Err("residual overflow".into());
        }
        let mut r = Residuals {
            primal: 0.,
            stationarity: grad.iter().map(|x| x.abs()).fold(0., f64::max),
            complementarity: 0.,
            dual_sign: 0.,
        };
        for (i, &v) in y.iter().enumerate() {
            r.primal = r
                .primal
                .max(self.lower[i] - ax[i])
                .max(ax[i] - self.upper[i]);
            if v == 0. {
                continue;
            }
            let b = if v > 0. { self.upper[i] } else { self.lower[i] };
            if b.is_finite() {
                r.complementarity = r.complementarity.max(((ax[i] - b) * v).abs());
            } else {
                r.dual_sign = r.dual_sign.max(v.abs());
            }
        }
        if !r.primal.is_finite() || !r.complementarity.is_finite() {
            return Err("residual overflow".into());
        }
        Ok(r)
    }
}
