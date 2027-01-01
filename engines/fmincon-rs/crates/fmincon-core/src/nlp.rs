use super::*;

/// Return f and fill ∇f, c and the row-major Jacobian of c.
/// The first `eq` constraints are equalities, the remainder satisfy c ≤ 0.
pub trait Problem {
    fn evaluate(&self, x: &[f64], grad: &mut [f64], c: &mut [f64], jac: &mut [f64]) -> f64;
    /// Fill the symmetric row-major Hessian of f + λᵀc. Required for Exact.
    fn hessian(&self, _x: &[f64], _lambda: &[f64], h: &mut [f64]) {
        h.fill(f64::NAN)
    }
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    InteriorPoint,
    Sqp,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hessian {
    Exact,
    Bfgs,
    Sr1,
}

struct Point {
    x: Vec<f64>,
    f: f64,
    g: Vec<f64>,
    c: Vec<f64>,
    j: Vec<f64>,
}
impl Point {
    fn new(n: usize, r: usize) -> Self {
        Self {
            x: vec![0.; n],
            f: 0.,
            g: vec![0.; n],
            c: vec![0.; r],
            j: vec![0.; n * r],
        }
    }
    fn eval(&mut self, p: &impl Problem, b: Bounds, offset: usize, m: usize) -> bool {
        let n = self.x.len();
        let end = offset + m;
        self.g.fill(f64::NAN);
        self.c[offset..end].fill(f64::NAN);
        self.j[offset * n..end * n].fill(f64::NAN);
        self.f = p.evaluate(
            &self.x,
            &mut self.g,
            &mut self.c[offset..end],
            &mut self.j[offset * n..end * n],
        );
        // Fixed variables are equalities. Representing them by two opposite
        // inequalities would leave the barrier without a strict interior.
        let (mut fixed, mut row) = (0, end);
        for (i, &x) in self.x.iter().enumerate() {
            let (l, u) = (b.lower[i], b.upper[i]);
            if l == u {
                self.c[fixed] = x - l;
                self.j[fixed * n + i] = 1.;
                fixed += 1;
            } else {
                if l.is_finite() {
                    self.c[row] = l - x;
                    self.j[row * n + i] = -1.;
                    row += 1;
                }
                if u.is_finite() {
                    self.c[row] = x - u;
                    self.j[row * n + i] = 1.;
                    row += 1;
                }
            }
        }
        self.f.is_finite()
            && self
                .x
                .iter()
                .chain(&self.g)
                .chain(&self.c)
                .chain(&self.j)
                .all(|v| v.is_finite())
    }
    fn lagrangian(&self, lambda: &[f64], out: &mut [f64]) {
        out.copy_from_slice(&self.g);
        for (row, &v) in self.j.chunks_exact(self.x.len()).zip(lambda) {
            for (d, &a) in out.iter_mut().zip(row) {
                *d += v * a;
            }
        }
    }
    fn residual(&self, e: usize, s: &[f64], alpha: f64, ds: &[f64]) -> f64 {
        let mut total = self.c[..e].iter().map(|v| v.abs()).sum::<f64>();
        for (i, &c) in self.c[e..].iter().enumerate() {
            total += if s.is_empty() {
                c.max(0.)
            } else {
                (c + s[i] + alpha * ds[i]).abs()
            };
        }
        total
    }
}

// Powell damping maintains positive curvature for BFGS. SR1 may be
// indefinite, so convexification is applied only to the step model.
fn update(kind: Hessian, h: &mut [f64], step: &[f64], y: &mut [f64], hs: &mut [f64]) {
    let n = step.len();
    for (row, v) in h.chunks_exact(n).zip(hs.iter_mut()) {
        *v = dot(row, step);
    }
    let shs = dot(step, hs);
    let sy = dot(step, y);
    match kind {
        Hessian::Bfgs if shs > 0. => {
            if sy < 0.2 * shs {
                let theta = 0.8 * shs / (shs - sy);
                for i in 0..n {
                    y[i] = theta * y[i] + (1. - theta) * hs[i];
                }
            }
            let den = dot(step, y);
            if den > 0. {
                for i in 0..n {
                    for j in 0..n {
                        h[i * n + j] += y[i] * y[j] / den - hs[i] * hs[j] / shs;
                    }
                }
            }
        }
        Hessian::Sr1 => {
            for i in 0..n {
                y[i] -= hs[i];
            }
            let den = dot(step, y);
            if den.abs() > 1e-8 * dot(step, step).sqrt() * dot(y, y).sqrt() {
                for i in 0..n {
                    for j in 0..n {
                        h[i * n + j] += y[i] * y[j] / den;
                    }
                }
            }
        }
        _ => {}
    }
}

fn convex_model(h: &[f64], model: &mut [f64], n: usize) -> bool {
    let mut shift = 0.;
    let floor = 1e-10 * norm_inf(h).max(1.);
    for _ in 0..50 {
        model.copy_from_slice(h);
        let mut ok = true;
        for i in 0..n {
            for j in 0..=i {
                let a = model[i * n + j] - dot(&model[i * n..i * n + j], &model[j * n..j * n + j]);
                if i == j {
                    if a + shift < floor {
                        ok = false;
                        break;
                    }
                    model[i * n + j] = (a + shift).sqrt();
                } else {
                    model[i * n + j] = a / model[j * n + j];
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            model.copy_from_slice(h);
            for i in 0..n {
                model[i * n + i] += shift;
            }
            return true;
        }
        shift = (2. * shift).max(floor);
    }
    false
}

fn fraction(x: &[f64], d: &[f64], tau: f64) -> f64 {
    x.iter()
        .zip(d)
        .filter(|(_, di)| **di < 0.)
        .fold(1f64, |a, (xi, di)| a.min(-tau * xi / di))
}

struct Newton {
    factor: linalg::Predictor,
    mat: Vec<f64>,
    rhs: Vec<f64>,
    central: Vec<f64>,
    ds: Vec<f64>,
    dl: Vec<f64>,
}
impl Newton {
    fn new(n: usize, e: usize, r: usize) -> Self {
        Self {
            factor: Default::default(),
            mat: vec![0.; (n + e) * (n + e)],
            rhs: vec![0.; n + e],
            central: vec![0.; r - e],
            ds: vec![0.; r - e],
            dl: vec![0.; r],
        }
    }
    // Eliminate ds and dz. The reduced primal block is H + J' diag(z/s) J.
    fn direction(
        &mut self,
        pt: &Point,
        h: &[f64],
        grad: &[f64],
        s: &[f64],
        lambda: &[f64],
        reuse: bool,
    ) -> bool {
        let n = pt.x.len();
        let d = self.rhs.len();
        let e = d - n;
        let a = &mut self.mat;
        if !reuse {
            a.fill(0.);
        }
        for i in 0..n {
            self.rhs[i] = -grad[i];
            if !reuse {
                a[i * d..i * d + n].copy_from_slice(&h[i * n..i * n + n]);
            }
        }
        for (k, row) in pt.j.chunks_exact(n).enumerate() {
            if k < e {
                self.rhs[n + k] = -pt.c[k];
                if reuse {
                    continue;
                }
                for i in 0..n {
                    a[(n + k) * d + i] = row[i];
                    a[i * d + n + k] = row[i];
                }
            } else {
                let t = k - e;
                let w = lambda[k] / s[t];
                let v = self.central[t] / s[t] - w * (pt.c[k] + s[t]);
                for i in 0..n {
                    if row[i] == 0. {
                        continue;
                    }
                    self.rhs[i] += row[i] * v;
                    if reuse {
                        continue;
                    }
                    for j in 0..n {
                        a[i * d + j] += row[i] * w * row[j];
                    }
                }
            }
        }
        let solved = if reuse {
            self.factor.correct(a, &mut self.rhs)
        } else {
            self.factor.factor_solve(a, &mut self.rhs)
        };
        if !solved {
            return false;
        }
        self.dl[..e].copy_from_slice(&self.rhs[n..]);
        for (t, row) in pt.j[e * n..].chunks_exact(n).enumerate() {
            self.ds[t] = -pt.c[t + e] - s[t] - dot(row, &self.rhs[..n]);
            self.dl[e + t] = (-self.central[t] - lambda[e + t] * self.ds[t]) / s[t];
        }
        self.dl
            .iter()
            .chain(&self.ds)
            .chain(&self.rhs)
            .all(|v| v.is_finite())
    }

    fn predictor_corrector(
        &mut self,
        pt: &Point,
        h: &[f64],
        grad: &[f64],
        s: &[f64],
        lambda: &[f64],
        tol: f64,
    ) -> Option<f64> {
        let e = lambda.len() - s.len();
        let z = &lambda[e..];
        for i in 0..s.len() {
            self.central[i] = s[i] * z[i];
        }
        if !self.direction(pt, h, grad, s, lambda, false) {
            return None;
        }
        if s.is_empty() {
            return Some(0.);
        }
        let ap = fraction(s, &self.ds, 1.);
        let ad = fraction(z, &self.dl[e..], 1.);
        let mu = dot(s, z) / s.len() as f64;
        let aff = (0..s.len())
            .map(|i| (s[i] + ap * self.ds[i]) * (z[i] + ad * self.dl[e + i]))
            .sum::<f64>()
            / s.len() as f64;
        // Keep inactive slacks well-scaled until the other KKT residuals converge.
        let target = (mu * (aff / mu).clamp(0., 1.).powi(3)).max(0.01 * tol);
        for i in 0..s.len() {
            self.central[i] += self.ds[i] * self.dl[e + i] - target;
        }
        self.direction(pt, h, grad, s, lambda, true)
            .then_some(target)
    }
}

/// Minimize a smooth objective subject to `m` nonlinear constraints and bounds.
/// The initial guess is projected onto the box before the first evaluation.
#[allow(clippy::too_many_arguments)]
pub fn fmincon(
    p: &impl Problem,
    x0: &[f64],
    m: usize,
    eq: usize,
    bounds: Bounds,
    method: Method,
    hessian: Hessian,
    opts: Options,
) -> Solution {
    let n = x0.len();
    if n == 0
        || !bounds.valid(n)
        || !x0.iter().all(|x| x.is_finite())
        || eq > m
        || opts.tol <= 0.
        || !opts.tol.is_finite()
    {
        return Solution::invalid();
    }
    let mut fixed = 0;
    let mut extra = 0;
    for (&l, &u) in bounds.lower.iter().zip(bounds.upper) {
        if l == u {
            fixed += 1;
            extra += 1;
        } else {
            extra += l.is_finite() as usize + u.is_finite() as usize;
        }
    }
    let Some(r) = m.checked_add(extra) else {
        return Solution::invalid();
    };
    let e = eq + fixed;
    if r.checked_mul(n).is_none() || n.checked_add(e).and_then(|d| d.checked_mul(d)).is_none() {
        return Solution::invalid();
    }
    let ip = method == Method::InteriorPoint;
    let mut pt = Point::new(n, r);
    let mut trial = Point::new(n, r);
    for (i, &v) in x0.iter().enumerate() {
        let (l, u) = (bounds.lower[i], bounds.upper[i]);
        let pad = if ip { 0.01f64.min((u - l) * 0.1) } else { 0. };
        pt.x[i] = v.clamp(l + pad, u - pad);
    }
    if !pt.eval(p, bounds, fixed, m) {
        return Solution {
            x: pt.x,
            value: pt.f,
            iterations: 0,
            status: Status::NumericalFailure,
            optimality: f64::INFINITY,
            violation: f64::INFINITY,
        };
    }
    let mut lambda = vec![0.; r];
    let mut s = vec![0.; if ip { r - e } else { 0 }];
    for (t, v) in s.iter_mut().enumerate() {
        *v = (-pt.c[e + t]).max(1.);
        lambda[e + t] = 1. / *v;
    }
    let mut h = vec![0.; n * n];
    for i in 0..n {
        h[i * n + i] = 1.;
    }
    let mut model = vec![0.; n * n];
    let mut grad = vec![0.; n];
    let mut y = vec![0.; n];
    let mut hs = vec![0.; n];
    let mut step = vec![0.; n];
    let mut newton = Newton::new(n, e, r);
    let mut subproblem = (!ip).then(|| qp::Subproblem::new(n, e, r));
    let mut b = vec![0.; r];
    let mut penalty = 1f64;
    let mut iter = 0;
    let (mut violation, mut optimality);
    let status = loop {
        pt.lagrangian(&lambda, &mut grad);
        violation = pt.c[e..]
            .iter()
            .copied()
            .fold(norm_inf(&pt.c[..e]), f64::max);
        optimality = norm_inf(&grad);
        for i in e..r {
            optimality = optimality.max((lambda[i] * pt.c[i]).abs());
            if ip {
                optimality = optimality
                    .max(lambda[i] * s[i - e])
                    .max((pt.c[i] + s[i - e]).abs());
            }
        }
        if !grad.iter().all(|v| v.is_finite()) {
            break Status::NumericalFailure;
        }
        if violation.max(optimality) <= opts.tol {
            break Status::Converged;
        }
        if iter == opts.max_iter {
            break Status::MaxIterations;
        }
        if hessian == Hessian::Exact {
            h.fill(f64::NAN);
            p.hessian(&pt.x, &lambda[fixed..fixed + m], &mut h);
            // Mixed partials computed in different orders can differ by roundoff.
            for i in 0..n {
                for j in 0..i {
                    let (lo, hi) = (h[i * n + j], h[j * n + i]);
                    if (lo - hi).abs() > 1e-10 * lo.abs().max(hi.abs()).max(1.) {
                        return Solution::invalid();
                    }
                    let mid = 0.5 * lo + 0.5 * hi;
                    h[i * n + j] = mid;
                    h[j * n + i] = mid;
                }
            }
        }
        if !h.iter().all(|v| v.is_finite()) || !convex_model(&h, &mut model, n) {
            break Status::NumericalFailure;
        }
        let (target, mut ap, mut ad) = if ip {
            let Some(target) =
                newton.predictor_corrector(&pt, &model, &grad, &s, &lambda, opts.tol)
            else {
                break Status::NumericalFailure;
            };
            (
                target,
                fraction(&s, &newton.ds, 0.995),
                fraction(&lambda[e..], &newton.dl[e..], 0.995),
            )
        } else {
            for (v, &c) in b.iter_mut().zip(&pt.c) {
                *v = -c;
            }
            let linear = Linear {
                a: &pt.j,
                b: &b,
                eq: e,
            };
            let qp_opts = Options {
                tol: (opts.tol * 0.1).clamp(1e-13, 1e-8),
                max_iter: 200.max(2 * r),
            };
            let Some((dx, multipliers)) = subproblem
                .as_mut()
                .unwrap()
                .solve(&model, &pt.g, linear, qp_opts)
            else {
                // A nonlinear feasible set may have an inconsistent tangent
                // model here. Restore feasibility within the original box.
                if violation <= opts.tol || m == 0 {
                    break Status::Stalled;
                }
                let restored = lsqnonlin(
                    |x, c, j| {
                        if !p.evaluate(x, &mut y, c, j).is_finite() {
                            c.fill(f64::NAN);
                            return;
                        }
                        for (v, row) in c.iter_mut().zip(j.chunks_exact_mut(n)).skip(eq) {
                            if *v <= 0. {
                                *v = 0.;
                                row.fill(0.);
                            }
                        }
                    },
                    &pt.x,
                    m,
                    bounds,
                    LeastMethod::Reflective,
                    Options {
                        tol: qp_opts.tol,
                        max_iter: opts.max_iter - iter,
                    },
                );
                trial.x.copy_from_slice(&restored.x);
                if !trial.eval(p, bounds, fixed, m)
                    || trial.c[e..]
                        .iter()
                        .copied()
                        .fold(norm_inf(&trial.c[..e]), f64::max)
                        >= violation
                {
                    break Status::Stalled;
                }
                iter += restored.iterations.max(1);
                lambda.fill(0.);
                h.fill(0.);
                for i in 0..n {
                    h[i * n + i] = 1.;
                }
                std::mem::swap(&mut trial, &mut pt);
                continue;
            };
            newton.rhs[..n].copy_from_slice(dx);
            for i in 0..r {
                newton.dl[i] = multipliers[i] - lambda[i];
            }
            (0., 1., 1.)
        };
        let dx = &newton.rhs[..n];
        let residual = pt.residual(e, &s, 0., &newton.ds);
        let mut slope = dot(&pt.g, dx);
        for (&ds, &v) in newton.ds.iter().zip(&s) {
            slope -= target * ds / v;
        }
        for (&l, &dl) in lambda.iter().zip(&newton.dl) {
            penalty = penalty.max(1.1 * (l + dl).abs());
        }
        if residual > opts.tol {
            penalty = penalty.max(1.1 * slope / residual);
        }
        let descent = (slope - penalty * residual).min(0.);
        // Armijo backtracking on the l1 penalty plus log barrier. Compute
        // changes directly to avoid cancellation in the barrier sum.
        let mut accepted = false;
        for _ in 0..45 {
            for (i, &d) in dx.iter().enumerate() {
                trial.x[i] = (pt.x[i] + ap * d).clamp(bounds.lower[i], bounds.upper[i]);
            }
            if trial.eval(p, bounds, fixed, m) {
                let mut diff =
                    trial.f - pt.f + penalty * (trial.residual(e, &s, ap, &newton.ds) - residual);
                for (&ds, &v) in newton.ds.iter().zip(&s) {
                    diff -= target * (ap * ds / v).ln_1p();
                }
                let roundoff = 32.
                    * f64::EPSILON
                    * (1.
                        + pt.f.abs()
                        + penalty * residual
                        + penalty * norm_inf(&s) * s.len() as f64);
                if diff <= 1e-4 * ap * descent + roundoff {
                    accepted = true;
                    break;
                }
            }
            ap *= 0.5;
            ad *= 0.5;
        }
        if !accepted {
            break Status::Stalled;
        }
        for (v, &dl) in lambda.iter_mut().zip(&newton.dl) {
            *v += ad * dl;
        }
        for (v, &ds) in s.iter_mut().zip(&newton.ds) {
            *v += ap * ds;
        }
        if hessian != Hessian::Exact {
            pt.lagrangian(&lambda, &mut grad);
            trial.lagrangian(&lambda, &mut y);
            for i in 0..n {
                y[i] -= grad[i];
                step[i] = trial.x[i] - pt.x[i];
            }
            update(hessian, &mut h, &step, &mut y, &mut hs);
        }
        std::mem::swap(&mut pt, &mut trial);
        iter += 1;
    };
    Solution {
        x: pt.x,
        value: pt.f,
        iterations: iter,
        status,
        optimality,
        violation,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Closest point to (2,1) on the unit disk with x=y is (1,1)/sqrt(2).
    struct Disk;
    impl Problem for Disk {
        fn evaluate(&self, x: &[f64], g: &mut [f64], c: &mut [f64], j: &mut [f64]) -> f64 {
            g[0] = x[0] - 2.;
            g[1] = x[1] - 1.;
            c[0] = x[0] - x[1];
            c[1] = dot(x, x) - 1.;
            j.copy_from_slice(&[1., -1., 2. * x[0], 2. * x[1]]);
            0.5 * dot(g, g)
        }
        fn hessian(&self, _: &[f64], l: &[f64], h: &mut [f64]) {
            let d = 1. + 2. * l[1];
            h.copy_from_slice(&[d, 0., 0., d]);
        }
    }
    #[test]
    fn constrained_projection() {
        for method in [Method::InteriorPoint, Method::Sqp] {
            for hessian in [Hessian::Exact, Hessian::Bfgs, Hessian::Sr1] {
                let sol = fmincon(
                    &Disk,
                    &[1.3, 0.2],
                    2,
                    1,
                    Bounds {
                        lower: &[0.; 2],
                        upper: &[3.; 2],
                    },
                    method,
                    hessian,
                    Options::default(),
                );
                assert_eq!(
                    sol.status,
                    Status::Converged,
                    "{method:?} {hessian:?}: {sol:?}"
                );
                assert!(sol
                    .x
                    .iter()
                    .all(|x| (x - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-8));
                assert!(sol.violation.max(sol.optimality) <= 1e-8);
            }
        }
    }
}
