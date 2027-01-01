//! Dense sequential least squares programming.
use super::*;

struct Point {
    f: f64,
    g: Vec<f64>,
    c: Vec<f64>,
    a: Vec<f64>,
}

impl Point {
    fn new(n: usize, m: usize) -> Self {
        Self {
            f: 0.,
            g: vec![0.; n],
            c: vec![0.; m],
            a: vec![0.; m * n],
        }
    }

    fn evaluate(&mut self, p: &dyn Problem, x: &[f64], jac: &mut Sparse) -> Result<(), Status> {
        if !x.iter().all(|v| v.is_finite()) {
            return Err(Status::NonFinite);
        }
        self.g.fill(f64::NAN);
        self.c.fill(f64::NAN);
        self.f = p.objective(x, &mut self.g);
        jac.clear();
        p.constraints(x, &mut self.c, jac);
        self.a.fill(0.);
        for &(i, j, v) in jac.iter() {
            if i >= self.c.len() || j >= x.len() {
                return Err(Status::InvalidInput);
            }
            self.a[i * x.len() + j] += v;
        }
        if !self.f.is_finite()
            || !self
                .g
                .iter()
                .chain(&self.c)
                .chain(&self.a)
                .all(|v| v.is_finite())
        {
            return Err(Status::NonFinite);
        }
        Ok(())
    }
}

fn axpy(dst: &mut [f64], scale: f64, x: &[f64]) {
    for (a, b) in dst.iter_mut().zip(x) {
        *a += scale * b;
    }
}

fn forward(l: &[f64], v: &mut [f64]) {
    let n = v.len();
    for i in 0..n {
        v[i] = (v[i] - dot(&l[i * n..i * n + i], &v[..i])) / l[i * n + i];
    }
}

// With B = LL^T, minimize ||y||^2/2 where y = L^T d + L^-1 g.
// Project the origin onto affine equalities and half spaces by dual
// active-set steps. Q holds orthonormal rows, R is upper triangular.
struct Projection {
    rows: Vec<f64>,
    offset: Vec<f64>,
    scale: Vec<f64>,
    q: Vec<f64>,
    r: Vec<f64>,
    active: Vec<usize>,
    z: Vec<f64>,
    coeff: Vec<f64>,
    y: Vec<f64>,
    lambda: Vec<f64>,
}

impl Projection {
    fn new(n: usize, m: usize) -> Self {
        Self {
            rows: vec![0.; m * n],
            offset: vec![0.; m],
            scale: vec![0.; m],
            q: vec![0.; n * n],
            r: vec![0.; n * n],
            active: Vec::with_capacity(n),
            z: vec![0.; n],
            coeff: vec![0.; n],
            y: vec![0.; n],
            lambda: vec![0.; m],
        }
    }

    // Two passes keep the null-space direction accurate near dependence.
    fn orthogonalize(&mut self, i: usize, k: usize) -> f64 {
        let n = self.y.len();
        self.z.copy_from_slice(&self.rows[i * n..(i + 1) * n]);
        self.coeff[..k].fill(0.);
        for _ in 0..2 {
            for j in 0..k {
                let q = &self.q[j * n..(j + 1) * n];
                let a = dot(q, &self.z);
                self.coeff[j] += a;
                axpy(&mut self.z, -a, q);
            }
        }
        dot(&self.z, &self.z).sqrt()
    }

    fn append_column(&mut self, k: usize, norm: f64) {
        let n = self.y.len();
        for j in 0..k {
            self.r[j * n + k] = self.coeff[j];
        }
        self.r[k * n + k] = norm;
        for j in 0..n {
            self.q[k * n + j] = self.z[j] / norm;
        }
    }

    fn project(&mut self, m: usize, me: usize, tol: f64) -> bool {
        let n = self.y.len();
        self.active.clear();
        self.lambda.fill(0.);
        self.y.fill(0.);
        let mut eq = 0;
        let mut remaining = 20 * (m + n);
        loop {
            let i = if eq < me {
                eq += 1;
                eq - 1
            } else {
                let mut worst = -tol;
                let mut index = None;
                for j in me..m {
                    let gap = self.offset[j] + dot(&self.rows[j * n..(j + 1) * n], &self.y);
                    if gap < worst && !self.active.contains(&j) {
                        index = Some(j);
                        worst = gap;
                    }
                }
                let Some(j) = index else { return true };
                j
            };
            loop {
                if remaining == 0 {
                    return false;
                }
                remaining -= 1;
                let k = self.active.len();
                let norm = self.orthogonalize(i, k);
                let gap = self.offset[i] + dot(&self.rows[i * n..(i + 1) * n], &self.y);
                let independent = k < n && norm > 1e-13;
                if !independent && gap.abs() <= tol && self.lambda[i] == 0. {
                    break;
                }
                let full = if independent {
                    -gap / (norm * norm)
                } else {
                    f64::INFINITY
                };
                if independent {
                    self.append_column(k, norm);
                }
                let mut t = full;
                let mut drop = None;
                for j in (0..k).rev() {
                    let row = &self.r[j * n..(j + 1) * n];
                    self.coeff[j] =
                        (self.coeff[j] - dot(&row[j + 1..k], &self.coeff[j + 1..k])) / row[j];
                    let id = self.active[j];
                    if id >= me && self.coeff[j] > 1e-14 {
                        let limit = self.lambda[id].max(0.) / self.coeff[j];
                        if limit < t {
                            t = limit;
                            drop = Some(j);
                        }
                    }
                }
                if !t.is_finite() {
                    return false;
                }
                for (j, &id) in self.active.iter().enumerate() {
                    self.lambda[id] -= t * self.coeff[j];
                }
                self.lambda[i] += t;
                if independent {
                    axpy(&mut self.y, t, &self.z);
                }
                if let Some(j) = drop {
                    let id = self.active.remove(j);
                    self.lambda[id] = 0.;
                    for h in j..self.active.len() {
                        let length = self.orthogonalize(self.active[h], h);
                        if length <= 1e-13 {
                            return false;
                        }
                        self.append_column(h, length);
                    }
                } else {
                    self.active.push(i);
                    break;
                }
            }
        }
    }
}

struct Model {
    b: Vec<f64>,
    l: Vec<f64>,
    shift: Vec<f64>,
    d: Vec<f64>,
    projection: Projection,
    bd: Vec<f64>,
    change: Vec<f64>,
}

impl Model {
    fn new(n: usize, m: usize) -> Self {
        let mut model = Self {
            b: vec![0.; n * n],
            l: vec![0.; (n + 1) * (n + 1)],
            shift: vec![0.; n + 1],
            d: vec![0.; n + 1],
            projection: Projection::new(n + 1, m + 2 * n + 2),
            bd: vec![0.; n],
            change: vec![0.; n],
        };
        model.reset();
        model
    }

    fn reset(&mut self) {
        let n = self.bd.len();
        self.b.fill(0.);
        for i in 0..n {
            self.b[i * n + i] = 1.;
        }
    }

    fn factor(&mut self, point: &Point) -> bool {
        let n = point.g.len();
        let w = n + 1;
        for i in 0..n {
            for j in 0..=i {
                let v =
                    self.b[i * n + j] - dot(&self.l[i * w..i * w + j], &self.l[j * w..j * w + j]);
                self.l[i * w + j] = if i == j {
                    if v <= 0. || !v.is_finite() {
                        return false;
                    }
                    v.sqrt()
                } else {
                    v / self.l[j * w + j]
                };
            }
        }
        self.l[n * w + n] = 1.;
        self.shift[..n].copy_from_slice(&point.g);
        forward(&self.l, &mut self.shift);
        true
    }

    // A nonzero elastic cost enables Kraft's additional variable in [0,1].
    // At d=0, s=1 the relaxed linearization is always feasible.
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        point: &Point,
        x: &[f64],
        lo: &[f64],
        hi: &[f64],
        me: usize,
        cost: f64,
        tol: f64,
    ) -> bool {
        let n = x.len();
        let w = n + 1;
        let p = &mut self.projection;
        self.l[n * w + n] = cost.max(1.).sqrt();
        let m = point.c.len();
        p.rows.fill(0.);
        p.offset[..m].copy_from_slice(&point.c);
        for i in 0..m {
            p.rows[i * w..i * w + n].copy_from_slice(&point.a[i * n..(i + 1) * n]);
            if cost > 0. && (i < me || point.c[i] < 0.) {
                p.rows[i * w + n] = -point.c[i];
            }
        }
        let mut count = m;
        for j in 0..w {
            let (a, b) = if j == n {
                if cost == 0. {
                    break;
                }
                (0., 1.)
            } else {
                (x[j] - lo[j], hi[j] - x[j])
            };
            for (offset, sign) in [(a, 1.), (b, -1.)] {
                if offset.is_finite() {
                    p.offset[count] = offset;
                    p.rows[count * w + j] = sign;
                    count += 1;
                }
            }
        }
        for i in 0..count {
            let row = &mut p.rows[i * w..(i + 1) * w];
            forward(&self.l, row);
            let norm = row.iter().fold(0.0_f64, |acc, &v| acc.hypot(v));
            if !norm.is_finite() {
                return false;
            }
            let scale = if norm > 0. { norm.recip() } else { 1. };
            p.scale[i] = scale;
            for v in row.iter_mut() {
                *v *= scale;
            }
            p.offset[i] = p.offset[i] * scale - dot(row, &self.shift);
            if !p.offset[i].is_finite() {
                return false;
            }
        }
        if !p.project(count, me, tol) {
            return false;
        }
        for i in 0..count {
            p.lambda[i] *= p.scale[i];
        }
        for i in (0..w).rev() {
            let mut v = p.y[i] - self.shift[i];
            for j in i + 1..w {
                v -= self.l[j * w + i] * self.d[j];
            }
            self.d[i] = v / self.l[i * w + i];
        }
        self.d.iter().chain(&p.lambda).all(|v| v.is_finite())
    }

    fn gradient(&mut self, point: &Point) {
        let n = point.g.len();
        self.change.copy_from_slice(&point.g);
        for (a, &l) in point.a.chunks_exact(n).zip(&self.projection.lambda) {
            axpy(&mut self.change, -l, a);
        }
    }

    fn update(&mut self, old: &Point, new: &Point) {
        let n = self.bd.len();
        self.gradient(new);
        axpy(&mut self.change, -1., &old.g);
        for (a, &l) in old.a.chunks_exact(n).zip(&self.projection.lambda) {
            axpy(&mut self.change, l, a);
        }
        let s = &self.d[..n];
        for (v, row) in self.bd.iter_mut().zip(self.b.chunks_exact(n)) {
            *v = dot(row, s);
        }
        let curvature = dot(s, &self.bd);
        if curvature <= 0. || !curvature.is_finite() {
            self.reset();
            return;
        }
        let mut sy = dot(s, &self.change);
        if sy < 0.2 * curvature {
            let theta = 0.8 * curvature / (curvature - sy);
            for j in 0..n {
                self.change[j] = theta * self.change[j] + (1. - theta) * self.bd[j];
            }
            sy = dot(s, &self.change);
        }
        if sy <= 0. || !sy.is_finite() {
            self.reset();
            return;
        }
        for (i, row) in self.b.chunks_exact_mut(n).enumerate() {
            axpy(row, -self.bd[i] / curvature, &self.bd);
            axpy(row, self.change[i] / sy, &self.change);
        }
    }
}

fn violation(i: usize, me: usize, v: f64) -> f64 {
    if i < me {
        v.abs()
    } else {
        (-v).max(0.)
    }
}

fn penalty(c: &[f64], weights: &[f64], me: usize) -> f64 {
    c.iter()
        .zip(weights)
        .enumerate()
        .map(|(i, (&v, &w))| violation(i, me, v) * w)
        .sum()
}

pub(super) fn solve(
    p: &dyn Problem,
    mut x: Vec<f64>,
    lo: &[f64],
    hi: &[f64],
    o: Options,
) -> Solution {
    let n = x.len();
    let (me, mi) = p.dimensions();
    let m = me + mi;
    let mut current = Point::new(n, m);
    let mut trial = Point::new(n, m);
    let mut jac = Sparse::new();
    let mut next = vec![0.; n];
    let mut model = Model::new(n, m);
    let mut weights = vec![0.; m];
    let mut residual = f64::INFINITY;
    let mut iterations = 0;
    let mut reset = false;
    let qp_tol = (o.tol * 0.01).clamp(1e-14, 1e-10);
    let status = if let Err(e) = current.evaluate(p, &x, &mut jac) {
        e
    } else {
        'outer: loop {
            if !model.factor(&current) {
                model.reset();
                if !model.factor(&current) {
                    break Status::Stalled;
                }
            }
            if !model.step(&current, &x, lo, hi, me, 0., qp_tol) {
                let mut cost = 100.;
                loop {
                    if !model.step(&current, &x, lo, hi, me, cost, qp_tol) {
                        break 'outer Status::Stalled;
                    }
                    if model.d[n] < 0.1 || cost >= 1e7 {
                        break;
                    }
                    cost *= 10.;
                }
            }
            model.gradient(&current);
            if !model.change.iter().all(|v| v.is_finite()) {
                break Status::NonFinite;
            }
            residual = 0.;
            for j in 0..n {
                residual = residual.max(model.change[j].clamp(x[j] - hi[j], x[j] - lo[j]).abs());
            }
            for (i, w) in weights.iter_mut().enumerate() {
                let l = model.projection.lambda[i].abs();
                *w = (1.1 * l + 1e-8).max(0.5 * (*w + l));
                residual = residual.max(violation(i, me, current.c[i]));
                if i >= me {
                    residual = residual.max(l * current.c[i].abs());
                }
            }
            if !residual.is_finite() {
                break Status::NonFinite;
            }
            if residual <= o.tol {
                break Status::Converged;
            }
            if iterations >= o.max_iter {
                break Status::MaxIterations;
            }
            let v = penalty(&current.c, &weights, me);
            let slope = dot(&current.g, &model.d[..n]) - (1. - model.d[n]) * v;
            let merit = current.f + v;
            let mut alpha = 1.;
            let mut accepted = false;
            if slope < 0. && slope.is_finite() && merit.is_finite() {
                for _ in 0..40 {
                    for j in 0..n {
                        next[j] = (x[j] + alpha * model.d[j]).clamp(lo[j], hi[j]);
                    }
                    if next == x {
                        break;
                    }
                    match trial.evaluate(p, &next, &mut jac) {
                        Err(Status::InvalidInput) => break 'outer Status::InvalidInput,
                        Err(_) => {}
                        Ok(()) => {
                            let value = trial.f + penalty(&trial.c, &weights, me);
                            if value
                                <= merit + 1e-4 * alpha * slope + 8. * f64::EPSILON * merit.abs()
                            {
                                accepted = true;
                                break;
                            }
                        }
                    }
                    alpha *= 0.5;
                }
            }
            if !accepted {
                if reset {
                    break Status::Stalled;
                }
                model.reset();
                reset = true;
                continue;
            }
            reset = false;
            for j in 0..n {
                model.d[j] = next[j] - x[j];
            }
            model.update(&current, &trial);
            std::mem::swap(&mut current, &mut trial);
            std::mem::swap(&mut x, &mut next);
            iterations += 1;
            residual = f64::INFINITY;
        }
    };
    Solution {
        x,
        value: current.f,
        iterations,
        status,
        residual,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Circle;
    impl Problem for Circle {
        fn dimensions(&self) -> (usize, usize) {
            (1, 1)
        }
        fn objective(&self, x: &[f64], g: &mut [f64]) -> f64 {
            g.copy_from_slice(&[2. * (x[0] - 2.), 2. * x[1]]);
            (x[0] - 2.).powi(2) + x[1] * x[1]
        }
        fn constraints(&self, x: &[f64], v: &mut [f64], a: &mut Sparse) {
            v[0] = dot(x, x) - 1.;
            v[1] = x[1] - 0.6;
            a.extend([(0, 0, 2. * x[0]), (0, 1, 2. * x[1]), (1, 1, 1.)]);
        }
    }
    #[test]
    fn active_circle_with_inconsistent_initial_linearization() {
        // At (.1,.1) the equality requires x+y=5.1, beyond the upper bounds.
        let r = solve(
            &Circle,
            vec![0.1, 0.1],
            &[0.; 2],
            &[1.; 2],
            Options::default(),
        );
        assert_eq!(r.status, Status::Converged, "{r:?}");
        assert!((r.x[0] - 0.8).abs() < 1e-7 && (r.x[1] - 0.6).abs() < 1e-7);
    }

    struct Rosenbrock;
    impl Problem for Rosenbrock {
        fn objective(&self, x: &[f64], g: &mut [f64]) -> f64 {
            let d = x[1] - x[0] * x[0];
            g[0] = 2. * (x[0] - 1.) - 400. * x[0] * d;
            g[1] = 200. * d;
            (x[0] - 1.).powi(2) + 100. * d * d
        }
    }
    #[test]
    fn bounded_rosenbrock() {
        let r = solve(
            &Rosenbrock,
            vec![-1.2, 1.],
            &[-2.; 2],
            &[0.8, 2.],
            Options::default(),
        );
        assert_eq!(r.status, Status::Converged, "{r:?}");
        assert!((r.x[0] - 0.8).abs() < 1e-7 && (r.x[1] - 0.64).abs() < 1e-7);
    }

    #[test]
    fn dependent_halfspaces_drop_weaker_constraint() {
        let mut p = Projection::new(2, 3);
        p.rows.copy_from_slice(&[1., 0., 0.8, 0.6, 0., 1.]);
        p.offset.copy_from_slice(&[-1., -1.1, -1.]);
        assert!(p.project(3, 0, 1e-12));
        assert_eq!(p.lambda[1], 0.);
        assert!((p.y[0] - 1.).abs() < 1e-12 && (p.y[1] - 1.).abs() < 1e-12);
    }

    #[test]
    fn infeasible_circle_cannot_be_reported_as_solved() {
        let r = solve(
            &Circle,
            vec![0.2, 0.2],
            &[0.; 2],
            &[0.3; 2],
            Options::default(),
        );
        assert_ne!(r.status, Status::Converged);
        assert!(r.residual >= 0.3);
    }

    #[test]
    fn redundant_equality_and_fixed_bound() {
        struct Plane;
        impl Problem for Plane {
            fn dimensions(&self) -> (usize, usize) {
                (2, 0)
            }
            fn objective(&self, x: &[f64], g: &mut [f64]) -> f64 {
                g.copy_from_slice(x);
                dot(x, x) / 2.
            }
            fn constraints(&self, x: &[f64], v: &mut [f64], a: &mut Sparse) {
                v[0] = x.iter().sum::<f64>() - 5.;
                v[1] = 2. * v[0];
                for j in 0..3 {
                    a.extend([(0, j, 1.), (1, j, 1.), (1, j, 1.)]);
                }
            }
        }
        let r = solve(
            &Plane,
            vec![3., -2., 1.],
            &[-10., -10., 1.],
            &[10., 10., 1.],
            Options::default(),
        );
        assert_eq!(r.status, Status::Converged, "{r:?}");
        assert!((r.x[0] - 2.).abs() < 1e-7 && (r.x[1] - 2.).abs() < 1e-7 && r.x[2] == 1.);
    }
}
