use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LeastMethod {
    Reflective,
    Lm,
}

/// Minimize 0.5 * ||r(x)||². The callback fills r and its row-major Jacobian.
pub fn lsqnonlin(
    f: impl FnMut(&[f64], &mut [f64], &mut [f64]),
    x0: &[f64],
    m: usize,
    bounds: Bounds,
    method: LeastMethod,
    opts: Options,
) -> Solution {
    run(f, x0, m, bounds, method, opts, false)
}

/// Solve r(x) = 0. A stationary non-root returns Stalled, not Converged.
pub fn fsolve(
    f: impl FnMut(&[f64], &mut [f64], &mut [f64]),
    x0: &[f64],
    m: usize,
    bounds: Bounds,
    method: LeastMethod,
    opts: Options,
) -> Solution {
    run(f, x0, m, bounds, method, opts, true)
}

fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}

fn rotate(qr: &mut [f64], row: &mut [f64]) {
    let w = row.len();
    let n = w - 1;
    for i in 0..n {
        let v = row[i];
        if v == 0. {
            continue;
        }
        let ri = &mut qr[i * w..(i + 1) * w];
        let u = ri[i];
        let h = u.hypot(v);
        ri[i] = h;
        let (cs, sn) = (u / h, v / h);
        for k in i + 1..w {
            let (s, t) = (ri[k], row[k]);
            ri[k] = cs * s + sn * t;
            row[k] = cs * t - sn * s;
        }
    }
}

// Stream the rows of [JD; sqrt(C + lambda I)] through Givens rotations.
// R and the rotated right-hand side share an n by (n+1) buffer.
struct Model<'a> {
    factor: &'a [f64],
    d: &'a [f64],
    c: &'a [f64],
    g: &'a [f64],
}

impl Model<'_> {
    fn damped(&self, lambda: f64, qr: &mut [f64], row: &mut [f64], q: &mut [f64]) -> bool {
        let n = q.len();
        let w = n + 1;
        qr.fill(0.);
        for i in 0..n {
            qr[i * w + i] = (self.c[i] + lambda).sqrt();
        }
        if lambda == 0. && self.c.iter().all(|&v| v == 0.) {
            qr.copy_from_slice(self.factor);
        } else {
            for a in self.factor.chunks_exact(w) {
                row.copy_from_slice(a);
                rotate(qr, row);
            }
        }
        let cutoff = if lambda == 0. {
            (0..n).map(|i| qr[i * w + i].abs()).fold(0., f64::max) * (n as f64 * f64::EPSILON)
        } else {
            0.
        };
        for i in (0..n).rev() {
            let ri = &qr[i * w..(i + 1) * w];
            if ri[i].abs() <= cutoff {
                return false;
            }
            q[i] = (ri[n] - dot(&ri[i + 1..n], &q[i + 1..])) / ri[i];
        }
        q.iter().all(|v| v.is_finite())
    }

    fn trust(&self, radius: f64, qr: &mut [f64], row: &mut [f64], q: &mut [f64]) -> bool {
        if self.damped(0., qr, row, q) && norm(q) <= radius {
            return true;
        }
        let mut hi = norm(self.g) / radius;
        let mut lo = 0.;
        let mut lambda = hi;
        let n = q.len();
        // Safeguarded Newton iteration on 1/||q(lambda)|| - 1/radius.
        for _ in 0..48 {
            if !self.damped(lambda, qr, row, q) {
                return false;
            }
            let len = norm(q);
            if (len - radius).abs() <= 0.001 * radius {
                return true;
            }
            if len > radius {
                lo = lambda;
            } else {
                hi = lambda;
            }
            for i in 0..n {
                let mut v = q[i];
                for k in 0..i {
                    v -= qr[k * (n + 1) + i] * row[k];
                }
                row[i] = v / qr[i * (n + 1) + i];
            }
            let next = lambda + (len / radius - 1.) * len * len / dot(&row[..n], &row[..n]);
            lambda = if next > lo && next < hi {
                next
            } else {
                0.5 * (lo + hi)
            };
        }
        self.damped(hi, qr, row, q)
    }

    fn curvature(&self, p: &[f64]) -> f64 {
        self.factor
            .chunks_exact(p.len() + 1)
            .map(|a| dot(&a[..p.len()], p).powi(2))
            .sum::<f64>()
            + self.c.iter().zip(p).map(|(&c, &v)| c * v * v).sum::<f64>()
    }

    fn reduction(&self, p: &[f64]) -> f64 {
        -dot(self.g, p) - 0.5 * self.curvature(p)
    }

    // Minimize the quadratic along base + t * dir inside box and trust ball.
    fn ray(
        &self,
        base: &[f64],
        dir: &[f64],
        x: &[f64],
        bounds: Bounds,
        radius: f64,
        out: &mut [f64],
    ) {
        let a = dot(dir, dir);
        let b = dot(base, dir);
        let mut t =
            ((-b + (b * b + a * (radius * radius - dot(base, base)).max(0.)).sqrt()) / a).max(0.);
        let mut slope = dot(self.g, dir);
        for i in 0..x.len() {
            let v = self.d[i] * dir[i];
            if v != 0. {
                let bound = if v > 0. {
                    bounds.upper[i]
                } else {
                    bounds.lower[i]
                };
                t = t.min((bound - x[i] - self.d[i] * base[i]) / v);
            }
            slope += self.c[i] * base[i] * dir[i];
        }
        for row in self.factor.chunks_exact(x.len() + 1) {
            slope += dot(&row[..x.len()], base) * dot(&row[..x.len()], dir);
        }
        t = t.min(-slope / self.curvature(dir)).max(0.);
        for i in 0..x.len() {
            out[i] = base[i] + t * dir[i];
        }
    }
}

fn run(
    mut f: impl FnMut(&[f64], &mut [f64], &mut [f64]),
    x0: &[f64],
    m: usize,
    bounds: Bounds,
    method: LeastMethod,
    opts: Options,
    root: bool,
) -> Solution {
    let n = x0.len();
    if n == 0
        || m == 0
        || !bounds.valid(n)
        || !(opts.tol > 0. && opts.tol.is_finite())
        || x0.iter().any(|v| !v.is_finite())
        || m.checked_mul(n).is_none()
    {
        return Solution::invalid();
    }
    let mut x = x0.to_vec();
    for (i, xi) in x.iter_mut().enumerate() {
        *xi = xi.clamp(bounds.lower[i], bounds.upper[i]);
    }
    let mut r = vec![f64::NAN; m];
    let mut jac = vec![f64::NAN; m * n];
    let mut tr = r.clone();
    let mut tj = jac.clone();
    let mut trial = vec![0.; n];
    let mut g = vec![0.; n];
    let mut c = vec![0.; n];
    let mut d = vec![0.; n];
    let mut q = vec![0.; n];
    let mut base = vec![0.; n];
    let mut dir = vec![0.; n];
    let mut candidate = vec![0.; n];
    let mut qr = vec![0.; n * (n + 1)];
    let mut row = vec![0.; n + 1];
    let mut factor = qr.clone();
    let mut refresh = true;
    let mut radius = 1.;
    let mut lambda = 1e-3;
    let mut growth = 2.;
    let reflective = method == LeastMethod::Reflective;
    f(&x, &mut r, &mut jac);
    let mut it = 0;
    let mut optimality = f64::INFINITY;
    let status = loop {
        if !dot(&r, &r).is_finite() || !jac.iter().all(|v| v.is_finite()) {
            break Status::NumericalFailure;
        }
        if refresh {
            optimality = 0.;
            g.fill(0.);
            d.fill(0.);
            for (a, &v) in jac.chunks_exact(n).zip(&r) {
                for i in 0..n {
                    g[i] += a[i] * v;
                    d[i] += a[i] * a[i];
                }
            }
            for i in 0..n {
                let (grad, sq) = (g[i], d[i]);
                if !grad.is_finite() || !sq.is_finite() {
                    optimality = f64::INFINITY;
                    break;
                }
                let dist = if grad > 0. {
                    x[i] - bounds.lower[i]
                } else if grad < 0. {
                    bounds.upper[i] - x[i]
                } else {
                    f64::INFINITY
                };
                optimality = optimality.max(grad.abs().min(dist));
                let fixed = bounds.lower[i] == bounds.upper[i] || dist == 0.;
                d[i] = if fixed {
                    0.
                } else if !reflective {
                    1. / sq.sqrt().max(1e-12)
                } else if dist.is_finite() {
                    dist.sqrt()
                } else {
                    1.
                };
                c[i] = if fixed {
                    1.
                } else if reflective && dist.is_finite() {
                    grad.abs()
                } else {
                    0.
                };
                g[i] = grad * d[i];
            }
        }
        if !optimality.is_finite() || !norm(&g).is_finite() {
            break Status::NumericalFailure;
        }
        let error = if root { norm_inf(&r) } else { optimality };
        if error <= opts.tol {
            break Status::Converged;
        }
        if optimality == 0. {
            break Status::Stalled;
        }
        if it == opts.max_iter {
            break Status::MaxIterations;
        }
        it += 1;
        // Compress [JD | -r] once per accepted iterate. All damping trials and
        // model comparisons then use only the triangular factor.
        if refresh {
            factor.fill(0.);
            for (a, &b) in jac.chunks_exact(n).zip(&r) {
                for i in 0..n {
                    row[i] = a[i] * d[i];
                }
                row[n] = -b;
                rotate(&mut factor, &mut row);
            }
            refresh = false;
        }
        let model = Model {
            factor: &factor,
            g: &g,
            c: &c,
            d: &d,
        };
        let solved = if reflective {
            model.trust(radius, &mut qr, &mut row, &mut q)
        } else {
            model.damped(lambda, &mut qr, &mut row, &mut q)
        };
        if !solved {
            break Status::NumericalFailure;
        }
        if reflective {
            let mut hit = 1.;
            for i in 0..n {
                let v = d[i] * q[i];
                let edge = if v > 0. {
                    bounds.upper[i]
                } else {
                    bounds.lower[i]
                };
                dir[i] = if v == 0. {
                    f64::INFINITY
                } else {
                    (edge - x[i]) / v
                };
                hit = f64::min(hit, dir[i]);
            }
            if hit < 1. {
                for i in 0..n {
                    base[i] = hit * q[i];
                    dir[i] = if dir[i] == hit { -q[i] } else { q[i] };
                    q[i] = base[i];
                }
                model.ray(&base, &dir, &x, bounds, radius, &mut candidate);
                if model.reduction(&candidate) > model.reduction(&q) {
                    q.copy_from_slice(&candidate);
                }
            }
        } else {
            for i in 0..n {
                if d[i] > 0. {
                    q[i] = q[i].clamp(
                        (bounds.lower[i] - x[i]) / d[i],
                        (bounds.upper[i] - x[i]) / d[i],
                    );
                }
            }
        }
        base.fill(0.);
        for i in 0..n {
            dir[i] = -g[i];
        }
        model.ray(
            &base,
            &dir,
            &x,
            bounds,
            if reflective { radius } else { norm(&q) },
            &mut candidate,
        );
        if model.reduction(&candidate) > model.reduction(&q) {
            q.copy_from_slice(&candidate);
        }
        for i in 0..n {
            trial[i] = (x[i] + d[i] * q[i]).clamp(bounds.lower[i], bounds.upper[i]);
        }
        let pred = model.reduction(&q);
        if trial == x || pred <= 0. {
            break Status::Stalled;
        }
        tr.fill(f64::NAN);
        tj.fill(f64::NAN);
        f(&trial, &mut tr, &mut tj);
        let actual = 0.5
            * r.iter()
                .zip(&tr)
                .map(|(&a, &b)| (a - b) * (a + b))
                .sum::<f64>();
        let rho = if actual.is_finite() && tj.iter().all(|v| v.is_finite()) {
            actual / pred
        } else {
            f64::NEG_INFINITY
        };
        if reflective {
            if rho < 0.25 {
                radius = 0.25 * norm(&q);
            } else if rho > 0.75 && norm(&q) > 0.9 * radius {
                radius *= 2.;
            }
        } else if rho > 1e-4 {
            lambda = (lambda * (1. - (2. * rho - 1.).powi(3)).max(1. / 3.)).max(f64::EPSILON);
            growth = 2.;
        } else {
            lambda *= growth;
            growth *= 2.;
        }
        if rho > 1e-4 {
            refresh = true;
            std::mem::swap(&mut x, &mut trial);
            std::mem::swap(&mut r, &mut tr);
            std::mem::swap(&mut jac, &mut tj);
        }
    };
    Solution {
        x,
        value: 0.5 * dot(&r, &r),
        iterations: it,
        status,
        optimality,
        violation: if root { norm_inf(&r) } else { 0. },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const METHODS: [LeastMethod; 2] = [LeastMethod::Reflective, LeastMethod::Lm];

    #[test]
    fn rosenbrock_root() {
        let bounds = Bounds {
            lower: &[-2., -1.],
            upper: &[2., 3.],
        };
        for method in METHODS {
            let result = fsolve(
                |x, r, j| {
                    r[0] = 10. * (x[1] - x[0] * x[0]);
                    r[1] = 1. - x[0];
                    j.copy_from_slice(&[-20. * x[0], 10., -1., 0.]);
                },
                &[-1.2, 1.],
                2,
                bounds,
                method,
                Options::default(),
            );
            assert_eq!(result.status, Status::Converged, "{method:?}: {result:?}");
            assert!((result.x[0] - 1.).abs() < 1e-8 && (result.x[1] - 1.).abs() < 3e-8);
        }
    }

    #[test]
    fn active_and_fixed_bounds() {
        let bounds = Bounds {
            lower: &[0., 1., -2.],
            upper: &[2., 1., 3.],
        };
        for method in METHODS {
            let result = lsqnonlin(
                |x, r, j| {
                    r.copy_from_slice(&[x[0] - 4., x[1] + 3., x[2] - 2.]);
                    j.copy_from_slice(&[1., 0., 0., 0., 1., 0., 0., 0., 1.]);
                },
                &[-1., 0., 3.],
                3,
                bounds,
                method,
                Options::default(),
            );
            assert_eq!(result.status, Status::Converged, "{method:?}: {result:?}");
            assert!((result.value - 10.).abs() < 3e-8);
            assert_eq!(result.x[1], 1.);
            assert!((result.x[2] - 2.).abs() < 1e-8);
        }
    }

    #[test]
    fn underdetermined_root() {
        let bounds = Bounds {
            lower: &[f64::NEG_INFINITY; 2],
            upper: &[f64::INFINITY; 2],
        };
        for method in METHODS {
            let result = fsolve(
                |x, r, j| {
                    r[0] = x[0] + x[1] - 2.;
                    j.copy_from_slice(&[1., 1.]);
                },
                &[0., 0.],
                1,
                bounds,
                method,
                Options::default(),
            );
            assert_eq!(result.status, Status::Converged, "{method:?}: {result:?}");
            assert!((result.x[0] + result.x[1] - 2.).abs() < 1e-8);
        }
    }

    #[test]
    fn stationary_nonroot() {
        for method in METHODS {
            let result = fsolve(
                |x, r, j| {
                    r[0] = x[0] * x[0] + 1.;
                    j[0] = 2. * x[0];
                },
                &[0.],
                1,
                Bounds {
                    lower: &[-1.],
                    upper: &[1.],
                },
                method,
                Options::default(),
            );
            assert_eq!(result.status, Status::Stalled);
            assert_eq!(result.violation, 1.);
        }
    }
    #[test]
    fn overdetermined_nonzero_residual() {
        let bounds = Bounds {
            lower: &[-10.; 2],
            upper: &[10.; 2],
        };
        for method in METHODS {
            let result = lsqnonlin(
                |x, r, j| {
                    r.copy_from_slice(&[x[0] - 1., x[1] - 2., x[0] + x[1] - 6.]);
                    j.copy_from_slice(&[1., 0., 0., 1., 1., 1.]);
                },
                &[0., 0.],
                3,
                bounds,
                method,
                Options::default(),
            );
            assert_eq!(result.status, Status::Converged, "{method:?}: {result:?}");
            assert!((result.x[0] - 2.).abs() < 1e-8);
            assert!((result.x[1] - 3.).abs() < 1e-8);
            assert!((result.value - 1.5).abs() < 1e-12);
        }
    }
}
