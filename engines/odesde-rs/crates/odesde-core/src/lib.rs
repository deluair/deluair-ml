#![doc = include_str!("../../../README.md")]
mod init;
pub mod linear;
pub mod sde;
mod sensitivity;
pub mod uncertainty;
pub use init::*;
use linear::{Linear, Solver};
pub use sensitivity::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    Bdf,
    Radau,
    Esdirk,
    Ros2,
}
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub method: Method,
    pub linear: Linear,
    pub rtol: f64,
    pub atol: f64,
    pub first_step: f64,
    pub max_step: f64,
    pub max_attempts: usize,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            method: Method::Radau,
            linear: Linear::Dense,
            rtol: 1e-6,
            atol: 1e-9,
            first_step: 1e-3,
            max_step: f64::INFINITY,
            max_attempts: 100000,
        }
    }
}
#[derive(Debug, PartialEq)]
pub enum Error {
    InvalidInput,
    Inconsistent,
    StepUnderflow,
    AttemptLimit,
    NonFinite,
}
pub trait System {
    fn rhs(&self, t: f64, y: &[f64], out: &mut [f64]);
    /// Row-major state Jacobian. Override for analytic derivatives.
    fn jacobian(&self, t: f64, y: &[f64], j: &mut [f64], work: &mut [f64]) {
        let n = y.len();
        let (x, w) = work.split_at_mut(n);
        let (p, m) = w.split_at_mut(n);
        x.copy_from_slice(y);
        for k in 0..n {
            let d = f64::EPSILON.cbrt() * y[k].abs().max(1.);
            x[k] = y[k] + d;
            self.rhs(t, x, p);
            x[k] = y[k] - d;
            self.rhs(t, x, m);
            x[k] = y[k];
            for i in 0..n {
                j[i * n + k] = (p[i] - m[i]) / (2. * d);
            }
        }
    }
}
impl<F: Fn(f64, &[f64], &mut [f64])> System for F {
    fn rhs(&self, t: f64, y: &[f64], out: &mut [f64]) {
        self(t, y, out)
    }
}
#[derive(Default, Debug)]
pub struct Stats {
    pub accepted: usize,
    pub rejected: usize,
    pub max_order: usize,
    pub newton_iterations: usize,
    pub jacobian_evaluations: usize,
    pub linear_solves: usize,
    pub dense_factorizations: usize,
}
#[derive(Debug)]
pub struct Solution {
    pub times: Vec<f64>,
    states: Vec<f64>,
    n: usize,
    // Radau keeps the five internal values of two consecutive collocation
    // steps. Other methods store powers of normalized time above degree zero.
    radau: bool,
    coefficients: Vec<f64>,
    pub stats: Stats,
}
impl Solution {
    pub fn state(&self, i: usize) -> &[f64] {
        &self.states[i * self.n..(i + 1) * self.n]
    }
    pub fn last(&self) -> &[f64] {
        self.state(self.times.len() - 1)
    }
    pub fn at(&self, t: f64, out: &mut [f64]) -> Result<(), Error> {
        if out.len() != self.n || !(self.times[0]..=*self.times.last().unwrap()).contains(&t) {
            return Err(Error::InvalidInput);
        }
        let i = self.times.partition_point(|&v| v <= t) - 1;
        out.copy_from_slice(self.state(i));
        if t != self.times[i] {
            let z = (t - self.times[i]) / (self.times[i + 1] - self.times[i]);
            let coeff = &self.coefficients[i * 5 * self.n..(i + 1) * 5 * self.n];
            if self.radau {
                let c = tableau(Method::Radau).1;
                let nodes = [0., c[0], c[1], 1.];
                let (u, left, stages, right) = if z < 0.5 {
                    (2. * z, self.state(i), coeff, &coeff[2 * self.n..])
                } else {
                    (
                        2. * z - 1.,
                        &coeff[2 * self.n..],
                        &coeff[3 * self.n..],
                        self.state(i + 1),
                    )
                };
                let weight = |j| {
                    (0..4)
                        .filter(|&k| k != j)
                        .map(|k| (u - nodes[k]) / (nodes[j] - nodes[k]))
                        .product::<f64>()
                };
                let (a, b, d) = (weight(1), weight(2), weight(3));
                for (j, v) in out.iter_mut().enumerate() {
                    let x = left[j];
                    *v = x
                        + (a * (stages[j] - x) + b * (stages[self.n + j] - x) + d * (right[j] - x));
                }
            } else {
                for (v, c) in out.iter_mut().zip(coeff.as_chunks::<5>().0) {
                    *v += z * c.iter().rev().fold(0., |a, b| a * z + b);
                }
            }
        }
        Ok(())
    }
    /// Locate isolated sign changes. Exact mesh roots are emitted once.
    pub fn crossings(&self, g: impl Fn(f64, &[f64]) -> f64) -> Result<Vec<f64>, Error> {
        let mut roots = Vec::new();
        let mut y = vec![0.; self.n];
        let mut prev = 0.;
        for (i, &t) in self.times.iter().enumerate() {
            let b = g(t, self.state(i));
            if !b.is_finite() {
                return Err(Error::NonFinite);
            }
            if b == 0. {
                roots.push(t)
            } else if i > 0 && prev != 0. && (prev < 0.) != (b < 0.) {
                let (mut l, mut r) = (self.times[i - 1], t);
                for _ in 0..80 {
                    let m = l + (r - l) * 0.5;
                    if m == l || m == r {
                        break;
                    }
                    self.at(m, &mut y)?;
                    let a = g(m, &y);
                    if !a.is_finite() {
                        return Err(Error::NonFinite);
                    }
                    if a == 0. {
                        l = m;
                        r = m;
                        break;
                    }
                    if (a < 0.) == (prev < 0.) {
                        l = m
                    } else {
                        r = m
                    }
                }
                roots.push(l + (r - l) * 0.5);
            }
            prev = b;
        }
        Ok(roots)
    }
}
const G: f64 = 1. - std::f64::consts::FRAC_1_SQRT_2;
#[inline]
pub fn ros2_scalar(t: f64, y: f64, h: f64, f: impl Fn(f64, f64) -> f64, jac: f64) -> f64 {
    let inverse = (1. - h * G * jac).recip();
    let k1 = h * f(t, y) * inverse;
    let k2 = (h * f(t + h, y + k1) - 2. * h * G * jac * k1) * inverse;
    y + 0.5 * (k1 + k2)
}

/// Fixed-step ROS2 for y' = rate*y + u(t). Eliminate both stages once,
/// retaining separate weights for forcing at the two ends of each step.
pub struct AffineRos2 {
    retain: f64,
    left: f64,
    right: f64,
}

impl AffineRos2 {
    pub fn new(rate: f64, h: f64) -> Result<Self, Error> {
        if !rate.is_finite() || !h.is_finite() || h <= 0. {
            return Err(Error::InvalidInput);
        }
        let z = h * rate;
        let d = 1. - G * z;
        let right = 0.5 * h / d;
        let left = right * (1. + (1. - 2. * G) * z / d);
        let retain = 1. + rate * (left + right);
        if ![left, right, retain].iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(Self {
            retain,
            left,
            right,
        })
    }
    #[inline]
    pub fn step(&self, y: f64, u0: f64, u1: f64) -> f64 {
        self.retain * y + (self.left * u0 + self.right * u1)
    }
}

fn tableau(method: Method) -> ([[f64; 3]; 3], [f64; 3]) {
    if method == Method::Esdirk {
        return (
            [[0.; 3], [G, G, 0.], [(1. - G) / 2., (1. - G) / 2., G]],
            [0., 2. * G, 1.],
        );
    }
    let r = 6f64.sqrt();
    (
        [
            [
                (88. - 7. * r) / 360.,
                (296. - 169. * r) / 1800.,
                (-2. + 3. * r) / 225.,
            ],
            [
                (296. + 169. * r) / 1800.,
                (88. + 7. * r) / 360.,
                (-2. - 3. * r) / 225.,
            ],
            [(16. - r) / 36., (16. + r) / 36., 1. / 9.],
        ],
        [(4. - r) / 10., (4. + r) / 10., 1.],
    )
}
pub type SparseJacobian<'a> = dyn Fn(f64, &[f64], &mut [f64]) + 'a;
/// Constant mass values and Jacobian entries share one zero-based CSR pattern.
/// Include structural zeros wherever only one of the matrices is nonzero.
pub struct Sparse<'a> {
    pub offsets: &'a [usize],
    pub columns: &'a [usize],
    pub mass: &'a [f64],
    pub jacobian: &'a SparseJacobian<'a>,
}
enum Backend {
    Regular(Solver),
    Sparse {
        solver: Box<linear::Gmres>,
        rows: Vec<usize>,
        cols: Vec<usize>,
    },
}
impl Backend {
    fn solve(&mut self, a: &mut [f64], b: &mut [f64], repeat: bool) -> bool {
        match self {
            Self::Regular(s) if repeat => s.repeat(a, b),
            Self::Regular(s) => s.solve(a, b),
            Self::Sparse { solver, rows, cols } => solver.solve_csr(rows, cols, a, b),
        }
    }
}
struct Kernel<'a> {
    rows: &'a [usize],
    cols: &'a [usize],
    sparse_jac: Option<&'a SparseJacobian<'a>>,
    sys: &'a dyn System,
    m: &'a [f64],
    o: Options,
    solver: Backend,
    stats: Stats,
    known: Vec<f64>,
    a: Vec<f64>,
    j: Vec<f64>,
    work: Vec<f64>,
    x: Vec<f64>,
    f: Vec<f64>,
    b: Vec<f64>,
}
fn norm(u: &[f64], v: &[f64], scale: &[f64], o: Options) -> f64 {
    (u.iter()
        .zip(v)
        .zip(scale)
        .map(|((&x, &y), z)| ((x - y) / (o.atol + o.rtol * z.abs().max(x.abs()))).powi(2))
        .sum::<f64>()
        / u.len() as f64)
        .sqrt()
}
impl Kernel<'_> {
    fn linear_step(&mut self, repeat: bool) -> bool {
        self.stats.linear_solves += 1;
        if !repeat && self.o.linear != Linear::Krylov {
            self.stats.dense_factorizations += 1;
        }
        self.solver.solve(&mut self.a, &mut self.b, repeat)
    }
    fn step(&mut self, t: f64, y: &[f64], h: f64, out: &mut [f64]) -> bool {
        let n = y.len();
        if self.o.method == Method::Ros2 {
            self.stats.jacobian_evaluations += 1;
            if let Some(jac) = self.sparse_jac {
                jac(t, y, &mut self.j)
            } else {
                self.sys.jacobian(t, y, &mut self.j, &mut self.work);
            }
            for s in 0..2 {
                let z = if s == 0 { y } else { &self.x[..n] };
                self.sys.rhs(t + s as f64 * h, z, &mut self.b);
                for i in 0..n {
                    self.b[i] *= h;
                    for p in self.rows[i]..self.rows[i + 1] {
                        let k = self.cols[p];
                        if s == 0 {
                            self.a[p] = self.m[p] - h * G * self.j[p];
                        } else {
                            self.b[i] -= 2. * h * G * self.j[p] * self.f[k];
                        }
                    }
                }
                if !self.linear_step(s == 1) {
                    return false;
                }
                for i in 0..n {
                    if s == 0 {
                        self.f[i] = self.b[i];
                        self.x[i] = y[i] + self.b[i]
                    } else {
                        out[i] = y[i] + 0.5 * (self.f[i] + self.b[i])
                    }
                }
            }
            return true;
        }
        let (mut a, c) = tableau(self.o.method);
        if self.o.method == Method::Esdirk {
            // Known stages contribute to the residual, outside the mass product.
            self.sys.rhs(t, y, &mut self.known);
            self.x.copy_from_slice(y);
            a[0][0] = G;
            for v in &mut self.known {
                *v *= G;
            }
            if !self.newton(t, h, y, &a, &c[1..2]) {
                return false;
            }
            self.sys.rhs(t + c[1] * h, &self.x, &mut self.f);
            for (v, f) in self.known.iter_mut().zip(&self.f) {
                *v = a[2][0] / G * *v + a[2][1] * f;
            }
            if !self.newton(t, h, y, &a, &c[2..]) {
                return false;
            }
            out.copy_from_slice(&self.x);
            return true;
        }
        for x in self.x.chunks_mut(n) {
            x.copy_from_slice(y)
        }
        if !self.newton(t, h, y, &a, &c) {
            return false;
        }
        out.copy_from_slice(&self.x[2 * n..]);
        true
    }
    fn newton(&mut self, t: f64, h: f64, y: &[f64], a: &[[f64; 3]; 3], c: &[f64]) -> bool {
        let n = y.len();
        let dim = n * c.len();
        for _ in 0..12 {
            self.stats.newton_iterations += 1;
            for (s, &node) in c.iter().enumerate() {
                let x = &self.x[s * n..(s + 1) * n];
                self.sys
                    .rhs(t + node * h, x, &mut self.f[s * n..(s + 1) * n]);
                let nz = self.m.len();
                let block = &mut self.j[s * nz..(s + 1) * nz];
                self.stats.jacobian_evaluations += 1;
                if let Some(jac) = self.sparse_jac {
                    jac(t + node * h, x, block)
                } else {
                    self.sys.jacobian(t + node * h, x, block, &mut self.work);
                }
            }
            let mut entry = 0;
            for row in 0..dim {
                let r = row / n;
                let i = row % n;
                let range = self.rows[i]..self.rows[i + 1];
                let mut b = if self.o.method == Method::Esdirk {
                    h * self.known[i]
                } else {
                    0.
                };
                for p in range.clone() {
                    let k = self.cols[p];
                    b += self.m[p] * (y[k] - self.x[r * n + k]);
                }
                for (s, &weight) in a[r][..c.len()].iter().enumerate() {
                    let w = h * weight;
                    b += w * self.f[s * n + i];
                    for p in range.clone() {
                        self.a[entry] = (if r == s { self.m[p] } else { 0. })
                            - w * self.j[s * self.m.len() + p];
                        entry += 1;
                    }
                }
                self.b[row] = b;
            }
            if !self.linear_step(false) {
                return false;
            }
            let mut err = 0f64;
            for (x, &d) in self.x.iter_mut().zip(&self.b) {
                *x += d;
                if !x.is_finite() {
                    return false;
                }
                err = err.max(d.abs() / (self.o.atol + self.o.rtol * x.abs()));
            }
            if err < 0.01 {
                return true;
            }
        }
        false
    }
}

// Lagrange basis in ascending powers, at up to six distinct nodes.
fn basis(nodes: &[f64], k: usize) -> [f64; 6] {
    let mut a = [0.; 6];
    a[0] = 1.;
    for (i, &x) in nodes.iter().enumerate() {
        if i == k {
            continue;
        }
        let d = nodes[k] - x;
        for r in (1..nodes.len()).rev() {
            a[r] = (a[r - 1] - x * a[r]) / d
        }
        a[0] *= -x / d;
    }
    a
}
fn polynomial<'a>(nodes: &[f64], values: impl Fn(usize) -> &'a [f64], out: &mut [f64]) {
    out.fill(0.);
    let start = values(nodes.iter().position(|&z| z == 0.).unwrap());
    for k in 0..nodes.len() {
        let a = basis(nodes, k);
        for ((c, v), base) in out
            .as_chunks_mut::<5>()
            .0
            .iter_mut()
            .zip(values(k))
            .zip(start)
        {
            for j in 0..5 {
                c[j] += (v - base) * a[j + 1]
            }
        }
    }
}
pub fn solve(
    sys: &dyn System,
    t0: f64,
    end: f64,
    y0: &[f64],
    o: Options,
) -> Result<Solution, Error> {
    let n = y0.len();
    let mut m = vec![0.; n * n];
    for i in 0..n {
        m[i * n + i] = 1.
    }
    solve_mass(sys, &m, t0, end, y0, o)
}
/// Constant row-major mass matrix. For singular systems use Radau or BDF
/// with consistent initial values.
pub fn solve_mass(
    sys: &dyn System,
    m: &[f64],
    t0: f64,
    end: f64,
    y0: &[f64],
    o: Options,
) -> Result<Solution, Error> {
    integrate(sys, m, None, t0, end, y0, o)
}
/// Assemble Newton blocks directly in CSR and solve with GMRES.
pub fn solve_sparse(
    sys: &dyn System,
    pattern: Sparse<'_>,
    t0: f64,
    end: f64,
    y0: &[f64],
    mut o: Options,
) -> Result<Solution, Error> {
    o.linear = Linear::Krylov;
    let n = y0.len();
    if pattern.offsets.len() != n + 1
        || pattern.offsets[0] != 0
        || pattern.offsets[n] != pattern.columns.len()
        || pattern.mass.len() != pattern.columns.len()
        || pattern.offsets.windows(2).any(|w| w[0] >= w[1])
        || pattern.columns.iter().any(|&j| j >= n)
    {
        return Err(Error::InvalidInput);
    }
    integrate(sys, pattern.mass, Some(pattern), t0, end, y0, o)
}
fn integrate(
    sys: &dyn System,
    m: &[f64],
    pattern: Option<Sparse<'_>>,
    t0: f64,
    end: f64,
    y0: &[f64],
    o: Options,
) -> Result<Solution, Error> {
    let n = y0.len();
    if n == 0
        || (pattern.is_none() && m.len() != n * n)
        || !m.iter().chain(y0).all(|x| x.is_finite())
        || !(end > t0
            && (end - t0).is_finite()
            && o.first_step > 0.
            && o.first_step.is_finite()
            && o.max_step > 0.
            && o.atol > 0.
            && o.rtol > 0.
            && (o.atol + o.rtol).is_finite())
    {
        return Err(Error::InvalidInput);
    }
    let mut sol = Solution {
        times: vec![t0],
        states: y0.to_vec(),
        radau: o.method == Method::Radau,
        coefficients: vec![],
        stats: Stats::default(),
        n,
    };
    let dim = match o.method {
        Method::Radau => 3 * n,
        _ => n,
    };
    let stages = dim / n;
    let (dense_rows, dense_cols): (Vec<_>, Vec<_>);
    let (rows, cols, sparse_jac, solver) = if let Some(p) = pattern {
        let mut rows = vec![0];
        let mut cols = Vec::with_capacity(stages * stages * m.len());
        for i in 0..dim {
            let r = i % n;
            for j in 0..stages {
                cols.extend(
                    p.columns[p.offsets[r]..p.offsets[r + 1]]
                        .iter()
                        .map(|&k| j * n + k),
                );
            }
            rows.push(cols.len());
        }
        (
            p.offsets,
            p.columns,
            Some(p.jacobian),
            Backend::Sparse {
                solver: Box::new(linear::Gmres::new(dim)),
                rows,
                cols,
            },
        )
    } else {
        dense_rows = (0..=n).map(|i| i * n).collect();
        dense_cols = (0..n).cycle().take(n * n).collect();
        (
            dense_rows.as_slice(),
            dense_cols.as_slice(),
            None,
            Backend::Regular(Solver::new(dim, o.linear)),
        )
    };
    let mut k = Kernel {
        rows,
        cols,
        sparse_jac,
        solver,
        stats: Stats::default(),
        known: vec![0.; n],
        sys,
        m,
        o,

        a: vec![0.; stages * stages * m.len()],
        j: vec![0.; stages * m.len()],
        work: vec![0.; 3 * n],
        x: vec![0.; dim],
        b: vec![0.; dim],
        f: vec![0.; dim],
    };
    let (mut full, mut mid, mut next, mut pred, mut base) = (
        vec![0.; n],
        vec![0.; n],
        vec![0.; n],
        vec![0.; n],
        vec![0.; n],
    );
    let mut coeff = vec![0.; 5 * n];
    let mut t = t0;
    let mut h = o.first_step;
    let mut order = 1;
    let mut streak = 0;
    for _ in 0..o.max_attempts {
        h = h.min(o.max_step).min(end - t);
        let stop = if h == end - t { end } else { t + h };
        h = stop - t;
        if t + h / 2. == t || t + h / 2. == stop || stop <= t {
            return Err(Error::StepUnderflow);
        }
        let y = sol.last();
        let idx = k.stats.accepted;
        let mut nodes = [0.; 6];
        let p = match o.method {
            Method::Bdf => order,
            Method::Radau => 5,
            _ => 2,
        };
        let err = if o.method == Method::Bdf {
            // Differentiate the interpolation polynomial at the new endpoint.
            nodes[0] = 1.;
            for (j, node) in nodes.iter_mut().enumerate().take(order + 1).skip(1) {
                *node = (sol.times[idx + 1 - j] - t) / h;
            }
            let alpha = (1..=order).map(|i| 1. / (1. - nodes[i])).sum::<f64>();
            base.copy_from_slice(y);
            for j in 2..=order {
                let mut d = 1. / (nodes[j] - 1.);
                for l in 1..=order {
                    if j != l {
                        d *= (1. - nodes[l]) / (nodes[j] - nodes[l])
                    }
                }
                for ((v, x), cur) in base.iter_mut().zip(sol.state(idx + 1 - j)).zip(y) {
                    *v -= d * (x - cur) / alpha;
                }
            }
            pred.copy_from_slice(y);
            let mut old = [0.; 6];
            let count = (order + 1).min(idx + 1);
            for (j, node) in old.iter_mut().enumerate().take(count) {
                *node = (sol.times[idx - j] - t) / h;
            }
            for j in 1..count {
                let w = basis(&old[..count], j).iter().sum::<f64>();
                for ((v, x), cur) in pred.iter_mut().zip(sol.state(idx - j)).zip(y) {
                    *v += w * (x - cur)
                }
            }
            k.x.copy_from_slice(&pred);
            let mut a = [[0.; 3]; 3];
            a[0][0] = 1. / alpha;
            if !k.newton(t, h, &base, &a, &[1.]) {
                f64::INFINITY
            } else {
                next.copy_from_slice(&k.x);
                if idx == 0 {
                    k.x.copy_from_slice(y);
                    if k.newton(t, h / 2., y, &a, &[1.]) {
                        mid.copy_from_slice(&k.x);
                        if k.newton(t + h / 2., h / 2., &mid, &a, &[1.]) {
                            2. * norm(&next, &k.x, y, o)
                        } else {
                            f64::INFINITY
                        }
                    } else {
                        f64::INFINITY
                    }
                } else {
                    norm(&next, &pred, y, o) / (1. + alpha * (1. - old[order]))
                }
            }
        } else if k.step(t, y, h, &mut full) && k.step(t, y, h / 2., &mut mid) {
            if sol.radau {
                coeff[..3 * n].copy_from_slice(&k.x);
            }
            if k.step(t + h / 2., &mid, h / 2., &mut next) {
                // Stiff order reduction can invalidate the nominal Richardson divisor.
                norm(&next, &full, y, o) / 3.
            } else {
                f64::INFINITY
            }
        } else {
            f64::INFINITY
        };
        let accepted = err <= 1. && next.iter().all(|x| x.is_finite());
        let mut factor = if err.is_finite() {
            (0.85 * err.powf(-1. / (p + 1) as f64)).clamp(0.2, 2.)
        } else {
            0.2
        };
        if accepted {
            if o.method == Method::Bdf {
                polynomial(
                    &nodes[..=order],
                    |j| {
                        if j == 0 {
                            &next
                        } else {
                            sol.state(idx + 1 - j)
                        }
                    },
                    &mut coeff,
                );
            } else if sol.radau {
                coeff[3 * n..].copy_from_slice(&k.x[..2 * n]);
            } else {
                polynomial(
                    &[0., 0.5, 1.],
                    |j| match j {
                        0 => y,
                        1 => &mid,
                        _ => &next,
                    },
                    &mut coeff,
                );
            }
            sol.coefficients.extend_from_slice(&coeff);
            sol.states.extend_from_slice(&next);
            sol.times.push(stop);
            k.stats.accepted += 1;
            k.stats.max_order = k.stats.max_order.max(p);
            t = stop;
            if t == end {
                sol.stats = k.stats;
                return Ok(sol);
            }
            streak += 1;
            if o.method == Method::Bdf && order < 5 && streak >= order + 2 && err < 0.9 {
                order += 1;
                streak = 0;
                factor = factor.min(1.2);
            }
        } else {
            k.stats.rejected += 1;
            streak = 0;
            factor = factor.min(0.7);
            if order > 1 && err > 4. {
                order -= 1;
            }
        }
        h *= factor;
    }
    Err(Error::AttemptLimit)
}

/// Fixed-step ROS2 propagation of independent linear modes y'_i = rate_i y_i.
/// The scalar stability factors are computed once for the entire trajectory.
pub struct ModalRos2 {
    factors: Vec<f64>,
}
impl ModalRos2 {
    pub fn new(rates: &[f64], h: f64) -> Result<Self, Error> {
        if rates.is_empty() || !h.is_finite() || h <= 0. || !rates.iter().all(|r| r.is_finite()) {
            return Err(Error::InvalidInput);
        }
        let factors: Vec<_> = rates
            .iter()
            .map(|&r| ros2_scalar(0., 1., h, |_, y| r * y, r))
            .collect();
        if !factors.iter().all(|x| x.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(Self { factors })
    }
    /// In-place step. The state must contain exactly one value per rate.
    pub fn step(&self, state: &mut [f64]) {
        assert_eq!(state.len(), self.factors.len());
        for (value, factor) in state.iter_mut().zip(&self.factors) {
            *value *= factor;
        }
    }
}

/// Fixed-step ROS2 for K independent filters x' = (u - x)/tau driven by
/// a common piecewise constant signal. Each observation spans one step.
pub struct Relaxation<const K: usize> {
    retain: [f64; K],
    gain: [f64; K],
}

impl<const K: usize> Relaxation<K> {
    pub fn new(tau: [f64; K], h: f64) -> Result<Self, Error> {
        if K == 0 || h <= 0. || !h.is_finite() || tau.iter().any(|&x| x <= 0. || !x.is_finite()) {
            return Err(Error::InvalidInput);
        }
        // Compute the response to a unit input directly to avoid cancellation
        // when h/tau is small. Scale large arguments before multiplication.
        let gain = tau.map(|t| {
            let z = h / t;
            let q = if z <= 1. {
                z / (1. + G * z)
            } else {
                1. / (t / h + G)
            };
            q * (1. - (0.5 - G) * q)
        });
        Ok(Self {
            retain: gain.map(|g| 1. - g),
            gain,
        })
    }

    /// Return the terminal states and sums of the post-step states.
    pub fn run(&self, signal: &[f64], mut state: [f64; K]) -> Result<([f64; K], [f64; K]), Error> {
        if signal.is_empty() {
            return Err(Error::InvalidInput);
        }
        let mut total = [0.; K];
        for &u in signal {
            for j in 0..K {
                state[j] = state[j].mul_add(self.retain[j], self.gain[j] * u);
                total[j] += state[j];
            }
        }
        if !state.iter().chain(&total).all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok((state, total))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn radau_collocation_moments() {
        let (a, c) = tableau(Method::Radau);
        for i in 0..3 {
            for k in 0..if i == 2 { 5 } else { 3 } {
                let integral = c[i].powi(k + 1) / f64::from(k + 1);
                let approx = (0..3).map(|j| a[i][j] * c[j].powi(k)).sum::<f64>();
                assert!((integral - approx).abs() < 5e-16);
            }
        }
    }
}
