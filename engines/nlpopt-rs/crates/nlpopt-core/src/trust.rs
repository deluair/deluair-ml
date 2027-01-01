use super::*;

#[derive(Debug, PartialEq, Eq)]
pub enum CgStop {
    Residual,
    Boundary,
    NegativeCurvature,
    IterationLimit,
    NonFinite,
}

/// Reusable storage for Steihaug-Toint truncated conjugate gradients.
pub struct CgWorkspace {
    r: Vec<f64>,
    d: Vec<f64>,
    hd: Vec<f64>,
}
impl CgWorkspace {
    /// Reserve space for solves of up to n coordinates.
    pub fn new(n: usize) -> Self {
        Self {
            r: vec![0.; n],
            d: vec![0.; n],
            hd: vec![0.; n],
        }
    }
    /// Minimize g's + s'Hs/2 within a Euclidean ball. The product callback
    /// must overwrite its output. Tolerance is absolute on the residual 2-norm.
    pub fn step(
        &mut self,
        g: &[f64],
        radius: f64,
        tolerance: f64,
        s: &mut [f64],
        mut multiply: impl FnMut(&[f64], &mut [f64]),
    ) -> CgStop {
        let Self { r, d, hd } = self;
        let n = g.len();
        let (r, d, hd) = (&mut r[..n], &mut d[..n], &mut hd[..n]);
        assert_eq!(s.len(), g.len());
        assert!(radius > 0. && radius.is_finite() && tolerance >= 0. && tolerance.is_finite());
        s.fill(0.);
        r.copy_from_slice(g);
        for (di, gi) in d.iter_mut().zip(g) {
            *di = -gi;
        }
        let mut rr = dot(r, r);
        if !rr.is_finite() {
            return CgStop::NonFinite;
        }
        if rr.sqrt() <= tolerance {
            return CgStop::Residual;
        }
        for _ in 0..g.len() {
            multiply(d, hd);
            // Independent partial sums allow SIMD without reassociating a
            // scalar floating-point reduction or enabling fast math.
            let mut curvature = [0.; 8];
            let mut dd = [0.; 8];
            let mut sd = [0.; 8];
            let mut ss = [0.; 8];
            let n = s.len();
            let whole = n / 8 * 8;
            for ((x, p), hp) in s
                .as_chunks::<8>()
                .0
                .iter()
                .zip(d.as_chunks::<8>().0.iter())
                .zip(hd.as_chunks::<8>().0.iter())
            {
                for k in 0..8 {
                    curvature[k] += p[k] * hp[k];
                    dd[k] += p[k] * p[k];
                    sd[k] += x[k] * p[k];
                    ss[k] += x[k] * x[k];
                }
            }
            for i in whole..n {
                curvature[0] += d[i] * hd[i];
                dd[0] += d[i] * d[i];
                sd[0] += s[i] * d[i];
                ss[0] += s[i] * s[i];
            }
            let [curvature, dd, sd, ss] = [curvature, dd, sd, ss].map(|a| a.iter().sum::<f64>());
            if !curvature.is_finite()
                || !dd.is_finite()
                || !sd.is_finite()
                || !ss.is_finite()
                || dd == 0.
            {
                return CgStop::NonFinite;
            }
            let gap = (radius * radius - ss).max(0.);
            let alpha = rr / curvature;
            if curvature <= 0. || alpha * (2. * sd + alpha * dd) >= gap {
                let root = sd.hypot(dd.sqrt() * gap.sqrt());
                // Compare both intersections for a concave line model.
                // Its derivative at their midpoint is -rr - curvature*sd/dd.
                let tau = if curvature < 0. && -(curvature / dd) * sd > rr {
                    -(root + sd) / dd
                } else if sd > 0. {
                    gap / (root + sd)
                } else {
                    (root - sd) / dd
                };
                if !tau.is_finite() {
                    return CgStop::NonFinite;
                }
                for (si, di) in s.iter_mut().zip(d) {
                    *si += tau * *di;
                }
                return if curvature <= 0. {
                    CgStop::NegativeCurvature
                } else {
                    CgStop::Boundary
                };
            }
            let mut squares = [0.; 8];
            for (((x, p), res), hp) in s
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip(d.as_chunks::<8>().0.iter())
                .zip(r.as_chunks_mut::<8>().0.iter_mut())
                .zip(hd.as_chunks::<8>().0.iter())
            {
                for k in 0..8 {
                    x[k] += alpha * p[k];
                    res[k] += alpha * hp[k];
                    squares[k] += res[k] * res[k];
                }
            }
            for i in whole..n {
                s[i] += alpha * d[i];
                r[i] += alpha * hd[i];
                squares[0] += r[i] * r[i];
            }
            let next = squares.iter().sum::<f64>();
            if !next.is_finite() {
                return CgStop::NonFinite;
            }
            if next.sqrt() <= tolerance {
                return CgStop::Residual;
            }
            let beta = next / rr;
            for (di, ri) in d.iter_mut().zip(r.iter()) {
                *di = beta * *di - ri;
            }
            rr = next;
        }
        CgStop::IterationLimit
    }
}
fn product(h: &Sparse, x: &[f64], y: &mut [f64]) {
    y.fill(0.);
    for &(i, j, a) in h {
        y[i] += a * x[j];
        if i != j {
            y[j] += a * x[i];
        }
    }
}
pub(super) fn solve(p: &dyn Problem, mut x: Vec<f64>, o: Options) -> Solution {
    let n = x.len();
    let mut cg = CgWorkspace::new(n);
    let mut radius = o.radius;
    let mut g = vec![f64::NAN; n];
    let mut trial = vec![0.; n];
    let mut gt = vec![0.; n];
    let mut step = vec![0.; n];
    let mut h = Sparse::new();
    let mut refresh = true;
    let mut value = p.objective(&x, &mut g);
    let mut iterations = 0;
    let status = loop {
        if !value.is_finite() || g.iter().any(|a| !a.is_finite()) {
            break Status::NonFinite;
        }
        if inf(&g) <= o.tol {
            break Status::Converged;
        }
        if iterations >= o.max_iter {
            break Status::MaxIterations;
        }
        if refresh {
            h.clear();
            if !p.hessian(&x, &[], &mut h) {
                break Status::MissingHessian;
            }
            if h.iter().any(|&(i, j, _)| i >= n || j > i) {
                break Status::InvalidInput;
            }
            if h.iter().any(|a| !a.2.is_finite()) {
                break Status::NonFinite;
            }
            refresh = false;
        }
        let norm = dot(&g, &g).sqrt();
        if !norm.is_finite() {
            break Status::NonFinite;
        }
        let stop = cg.step(
            &g,
            radius,
            norm.sqrt().min(0.5) * norm,
            &mut step,
            |v, w| product(&h, v, w),
        );
        if stop == CgStop::NonFinite {
            break Status::NonFinite;
        }
        product(&h, &step, &mut cg.hd);
        let pred = -dot(&g, &step) - 0.5 * dot(&step, &cg.hd);
        if !pred.is_finite() {
            break Status::NonFinite;
        }
        if pred <= 0. {
            break Status::Stalled;
        }
        for i in 0..n {
            trial[i] = x[i] + step[i];
        }
        if trial == x {
            break Status::Stalled;
        }
        iterations += 1;
        gt.fill(f64::NAN);
        let ft = if trial.iter().all(|v| v.is_finite()) {
            p.objective(&trial, &mut gt)
        } else {
            f64::INFINITY
        };
        let rho = if ft.is_finite() && gt.iter().all(|a| a.is_finite()) {
            // Near a minimizer the objective difference can round to zero
            // before the gradient converges. Require independent descent
            // in stationarity and a completed interior Newton step.
            let noise = 64. * f64::EPSILON * value.abs();
            if stop == CgStop::Residual
                && pred <= noise
                && (value - ft).abs() <= noise
                && inf(&gt) < 0.5 * inf(&g)
            {
                1.
            } else {
                (value - ft) / pred
            }
        } else {
            f64::NEG_INFINITY
        };
        if rho < 0.25 {
            radius *= 0.25;
            if radius == 0. {
                break Status::Stalled;
            }
        } else if rho > 0.75 && matches!(stop, CgStop::Boundary | CgStop::NegativeCurvature) {
            radius = (2. * radius).min(f64::MAX);
        }
        if rho > 0.1 {
            std::mem::swap(&mut x, &mut trial);
            std::mem::swap(&mut g, &mut gt);
            value = ft;
            refresh = true;
        }
    };
    Solution {
        x,
        value,
        status,
        iterations,
        residual: if status == Status::NonFinite {
            f64::INFINITY
        } else {
            inf(&g)
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_boundary_exits_and_workspace_reuse() {
        let mut cg = CgWorkspace::new(2);
        let mut s = [0.; 2];
        let g = [3., 4.];
        for (scale, reason) in [(-1., CgStop::NegativeCurvature), (1., CgStop::Boundary)] {
            assert_eq!(
                cg.step(&g, 1., 1e-12, &mut s, |v, w| {
                    w[0] = scale * v[0];
                    w[1] = scale * v[1];
                }),
                reason
            );
            assert!((dot(&s, &s) - 1.).abs() < 1e-14);
            assert!((dot(&s, &g) + 5.).abs() < 1e-14);
        }
        assert_eq!(
            cg.step(&g, 10., 1e-12, &mut s, |v, w| w.copy_from_slice(v)),
            CgStop::Residual
        );
        assert_eq!(s, [-3., -4.]);
    }
    struct Quartic;
    impl Problem for Quartic {
        fn objective(&self, x: &[f64], g: &mut [f64]) -> f64 {
            g[0] = 4. * x[0] * (x[0] * x[0] - 1.);
            (x[0] * x[0] - 1.).powi(2)
        }
        fn hessian(&self, x: &[f64], _: &[f64], h: &mut Sparse) -> bool {
            h.push((0, 0, 12. * x[0] * x[0] - 4.));
            true
        }
    }
    #[test]
    fn indefinite_start_and_rejected_large_trial() {
        let s = minimize(
            &Quartic,
            Method::TrustRegion,
            vec![0.2],
            &[f64::NEG_INFINITY],
            &[f64::INFINITY],
            Options {
                radius: 4.,
                ..Default::default()
            },
        );
        assert_eq!(s.status, Status::Converged);
        assert!((s.x[0] - 1.).abs() < 1e-7);
        assert!(s.iterations > 1);
    }
    #[test]
    fn rejects_unsupported_bounds() {
        assert_eq!(
            minimize(
                &Quartic,
                Method::TrustRegion,
                vec![0.2],
                &[0.],
                &[1.],
                Options::default()
            )
            .status,
            Status::InvalidInput
        );
    }
}
