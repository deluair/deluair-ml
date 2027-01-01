//! Limited-memory BFGS with a piecewise-linear projected search path.
use super::*;

struct Model {
    // Interleave y_i, s_i. Keeping S unscaled lets us reuse V'V as theta changes.
    columns: Vec<Vec<f64>>,
    gram: Vec<f64>,
    used: usize,
    theta: f64,
    k: Vec<f64>,
    lu: Vec<f64>,
    piv: Vec<usize>,
    breaks: Vec<(f64, usize)>,
    path: Vec<f64>,
    reduced: Vec<f64>,
    free: Vec<usize>,
    p: Vec<f64>,
    c: Vec<f64>,
    work: Vec<f64>,
}

impl Model {
    fn new(n: usize, m: usize) -> Self {
        let d = 2 * m;
        Self {
            columns: vec![vec![0.; n]; d],
            gram: vec![0.; d * d],
            used: 0,
            theta: 1.,
            k: vec![0.; d * d],
            lu: vec![0.; d * d],
            piv: vec![0; d],
            breaks: Vec::with_capacity(n),
            path: vec![0.; n],
            reduced: vec![0.; n],
            free: Vec::with_capacity(n),
            p: vec![0.; d],
            c: vec![0.; d],
            work: vec![0.; d],
        }
    }

    fn update(&mut self, x: &[f64], g: &[f64], xn: &[f64], gn: &[f64]) {
        let mut ys = 0.;
        let mut yy = 0.;
        let mut ss = 0.;
        for i in 0..x.len() {
            let y = gn[i] - g[i];
            let s = xn[i] - x[i];
            ys += y * s;
            yy += y * y;
            ss += s * s;
        }
        if ys <= 1e-10 * yy.sqrt() * ss.sqrt() || !(yy / ys).is_finite() || yy == 0. {
            return;
        }
        let stride = self.columns.len();
        if self.used == stride {
            self.columns.rotate_left(2);
            for j in 2..stride {
                let start = j * stride + 2;
                self.gram
                    .copy_within(start..(j + 1) * stride, (j - 2) * stride);
            }
            self.used -= 2;
        }
        let b = self.used;
        for i in 0..x.len() {
            self.columns[b][i] = gn[i] - g[i];
            self.columns[b + 1][i] = xn[i] - x[i];
        }
        self.used += 2;
        for i in b..self.used {
            for j in 0..b {
                let v = dot(&self.columns[i], &self.columns[j]);
                self.gram[i * stride + j] = v;
                self.gram[j * stride + i] = v;
            }
        }
        self.gram[b * stride + b] = yy;
        self.gram[b * stride + b + 1] = ys;
        self.gram[(b + 1) * stride + b] = ys;
        self.gram[(b + 1) * stride + b + 1] = ss;
        self.theta = yy / ys;
    }

    // B = theta I - V K^-1 V'. K has diagonal -D in the Y block,
    // L/theta in the S,Y block and S'S/theta in the S block.
    fn assemble(&mut self) -> bool {
        let d = self.used;
        let stride = self.columns.len();
        for i in 0..d {
            for j in 0..=i {
                let v = if i % 2 == 0 {
                    if i == j {
                        -self.gram[i * stride + i + 1]
                    } else {
                        0.
                    }
                } else if j == i - 1 {
                    0.
                } else {
                    self.gram[i * stride + j] / self.theta
                };
                self.k[i * d + j] = v;
                self.k[j * d + i] = v;
            }
        }
        self.lu[..d * d].copy_from_slice(&self.k[..d * d]);
        factor(&mut self.lu, &mut self.piv, d)
    }

    fn direction(
        &mut self,
        x: &[f64],
        g: &[f64],
        lo: &[f64],
        hi: &[f64],
        step: &mut [f64],
    ) -> bool {
        let n = x.len();
        let d = self.used;
        if d == 0 {
            for i in 0..n {
                step[i] = (-g[i]).clamp(lo[i] - x[i], hi[i] - x[i]);
            }
            return true;
        }
        let theta = self.theta;
        if !self.assemble() {
            return false;
        }
        self.breaks.clear();
        let mut norm2 = 0.;
        let mut moving = 0;
        for i in 0..n {
            let t = if g[i] > 0. {
                (x[i] - lo[i]) / g[i]
            } else if g[i] < 0. {
                (x[i] - hi[i]) / g[i]
            } else {
                0.
            };
            self.path[i] = if t > 0. { -g[i] } else { 0. };
            if t > 0. {
                moving += 1;
                norm2 += g[i] * g[i];
                if t.is_finite() {
                    self.breaks.push((t, i))
                }
            }
        }
        self.breaks.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for j in 0..d {
            self.p[j] = dot(&self.columns[j], &self.path);
            self.c[j] = 0.;
        }
        // Along each segment p=V'path, c=V'(x(t)-x). Crossing a breakpoint
        // removes a single coordinate from the path derivative.
        let mut time = 0.;
        let mut cursor = 0;
        while moving > 0 {
            self.work[..d].copy_from_slice(&self.p[..d]);
            substitute(&self.lu, &self.piv, &mut self.work[..d]);
            let slope = (theta * time - 1.) * norm2 - dot(&self.work[..d], &self.c[..d]);
            let curvature = theta * norm2 - dot(&self.work[..d], &self.p[..d]);
            if slope >= 0. {
                break;
            }
            if curvature <= 0. || !curvature.is_finite() {
                return false;
            }
            let next = self.breaks.get(cursor).map_or(f64::INFINITY, |b| b.0);
            let dt = (-slope / curvature).min(next - time);
            for j in 0..d {
                self.c[j] += dt * self.p[j];
            }
            if dt < next - time {
                time += dt;
                break;
            }
            time = next;
            while cursor < self.breaks.len() && self.breaks[cursor].0 == time {
                let i = self.breaks[cursor].1;
                for j in 0..d {
                    self.p[j] += self.columns[j][i] * g[i];
                }
                self.path[i] = 0.;
                norm2 -= g[i] * g[i];
                moving -= 1;
                cursor += 1;
            }
            if moving > 0 && norm2 <= 0. {
                norm2 = dot(&self.path, &self.path)
            }
        }
        self.free.clear();
        for i in 0..n {
            step[i] = (-time * g[i]).clamp(lo[i] - x[i], hi[i] - x[i]);
        }
        for &(_, i) in &self.breaks[..cursor] {
            step[i] = if g[i] > 0. {
                lo[i] - x[i]
            } else {
                hi[i] - x[i]
            };
        }
        for i in 0..n {
            if step[i] > lo[i] - x[i] && step[i] < hi[i] - x[i] {
                self.free.push(i);
            }
        }
        if self.free.is_empty() {
            return true;
        }
        substitute(&self.lu, &self.piv, &mut self.c[..d]);
        for &i in &self.free {
            self.reduced[i] = g[i] + theta * step[i];
        }
        for j in 0..d {
            for &i in &self.free {
                self.reduced[i] -= self.columns[j][i] * self.c[j];
            }
        }
        // Woodbury solve on the free subspace. Form V_F' V_F using the
        // smaller of F and its complement.
        if self.free.len() > n / 2 {
            let stride = self.columns.len();
            for j in 0..d {
                for k in 0..=j {
                    self.lu[j * d + k] = self.k[j * d + k] - self.gram[j * stride + k] / theta;
                }
            }
            for i in 0..n {
                if step[i] <= lo[i] - x[i] || step[i] >= hi[i] - x[i] {
                    for j in 0..d {
                        let a = self.columns[j][i] / theta;
                        for k in 0..=j {
                            self.lu[j * d + k] += a * self.columns[k][i];
                        }
                    }
                }
            }
        } else {
            for j in 0..d {
                for k in 0..=j {
                    let mut v = 0.;
                    for &i in &self.free {
                        v += self.columns[j][i] * self.columns[k][i];
                    }
                    self.lu[j * d + k] = self.k[j * d + k] - v / theta;
                }
            }
        }
        for j in 0..d {
            for k in 0..j {
                self.lu[k * d + j] = self.lu[j * d + k];
            }
            let mut v = 0.;
            for &i in &self.free {
                v += self.columns[j][i] * self.reduced[i];
            }
            self.work[j] = v / theta;
        }
        if !factor(&mut self.lu, &mut self.piv, d) {
            return true;
        }
        substitute(&self.lu, &self.piv, &mut self.work[..d]);
        for j in 0..d {
            for &i in &self.free {
                self.reduced[i] += self.columns[j][i] * self.work[j];
            }
        }
        let mut alpha = 1f64;
        for &i in &self.free {
            let v = -self.reduced[i] / theta;
            if !v.is_finite() {
                return true;
            }
            self.reduced[i] = v;
            if v > 0. {
                alpha = alpha.min((hi[i] - x[i] - step[i]) / v);
            }
            if v < 0. {
                alpha = alpha.min((lo[i] - x[i] - step[i]) / v);
            }
        }
        for &i in &self.free {
            step[i] = (step[i] + alpha * self.reduced[i]).clamp(lo[i] - x[i], hi[i] - x[i]);
        }
        true
    }
}

fn factor(a: &mut [f64], piv: &mut [usize], n: usize) -> bool {
    for i in 0..n {
        let mut p = i;
        for j in i + 1..n {
            if a[j * n + i].abs() > a[p * n + i].abs() {
                p = j;
            }
        }
        if a[p * n + i] == 0. || !a[p * n + i].is_finite() {
            return false;
        }
        piv[i] = p;
        for j in 0..n {
            a.swap(i * n + j, p * n + j);
        }
        for j in i + 1..n {
            a[j * n + i] /= a[i * n + i];
            for k in i + 1..n {
                a[j * n + k] -= a[j * n + i] * a[i * n + k];
            }
        }
    }
    true
}

fn substitute(a: &[f64], piv: &[usize], b: &mut [f64]) {
    let n = b.len();
    for (i, &pivot) in piv[..n].iter().enumerate() {
        b.swap(i, pivot);
    }
    for i in 0..n {
        for j in 0..i {
            b[i] -= a[i * n + j] * b[j];
        }
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            b[i] -= a[i * n + j] * b[j];
        }
        b[i] /= a[i * n + i];
    }
}

pub(super) fn solve(
    p: &dyn Problem,
    mut x: Vec<f64>,
    lo: &[f64],
    hi: &[f64],
    o: Options,
) -> Solution {
    let n = x.len();
    let mut model = Model::new(n, o.memory.min(n));
    let mut g = vec![f64::NAN; n];
    let mut trial = vec![0.; n];
    let mut gt = vec![0.; n];
    let mut step = vec![0.; n];
    let mut value = p.objective(&x, &mut g);
    let mut iterations = 0;
    let mut residual = f64::INFINITY;
    let status = 'outer: loop {
        if !value.is_finite() || !g.iter().all(|v| v.is_finite()) {
            break Status::NonFinite;
        }
        residual = 0.;
        for i in 0..n {
            residual = residual.max(g[i].clamp(x[i] - hi[i], x[i] - lo[i]).abs());
        }
        if residual <= o.tol {
            break Status::Converged;
        }
        if iterations >= o.max_iter {
            break Status::MaxIterations;
        }
        if model.direction(&x, &g, lo, hi, &mut step) {
            let slope = dot(&g, &step);
            if slope < 0. && slope.is_finite() {
                let mut cap = f64::INFINITY;
                for i in 0..n {
                    if step[i] > 0. {
                        cap = cap.min((hi[i] - x[i]) / step[i]);
                    }
                    if step[i] < 0. {
                        cap = cap.min((lo[i] - x[i]) / step[i]);
                    }
                }
                let mut a = 0.;
                let mut b = f64::INFINITY;
                let mut t = cap.min(1.);
                if model.used == 0 && cap > 1. {
                    t = t.min(inf(&step).recip());
                }
                // Bracket the weak Wolfe conditions, accepting Armijo alone
                // at the last feasible point on the ray.
                for _ in 0..60 {
                    for i in 0..n {
                        let delta = t * step[i];
                        trial[i] = if delta <= lo[i] - x[i] {
                            lo[i]
                        } else if delta >= hi[i] - x[i] {
                            hi[i]
                        } else {
                            (x[i] + delta).clamp(lo[i], hi[i])
                        };
                    }
                    gt.fill(f64::NAN);
                    let ft = if trial.iter().all(|v| v.is_finite()) {
                        p.objective(&trial, &mut gt)
                    } else {
                        f64::INFINITY
                    };
                    if !ft.is_finite()
                        || ft > value + 1e-4 * t * slope
                        || !gt.iter().all(|v| v.is_finite())
                    {
                        b = t;
                    } else if t < cap && dot(&gt, &step) < 0.9 * slope {
                        a = t;
                    } else {
                        model.update(&x, &g, &trial, &gt);
                        std::mem::swap(&mut x, &mut trial);
                        std::mem::swap(&mut g, &mut gt);
                        value = ft;
                        iterations += 1;
                        continue 'outer;
                    }
                    let next = if b.is_finite() {
                        0.5 * (a + b)
                    } else {
                        (2. * t).min(cap)
                    };
                    if next == t {
                        break;
                    }
                    t = next;
                }
            }
        }
        if model.used == 0 {
            break Status::Stalled;
        }
        model.used = 0;
        model.theta = 1.;
    };
    Solution {
        x,
        value,
        iterations,
        status,
        residual,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cauchy_breakpoint_and_free_newton_step() {
        // s=e1, y=(2,1,0) gives B with leading block [[2,1],[1,3]]
        // and B33=5/2. The first bound is reached at t=1/8.
        let mut model = Model::new(3, 1);
        model.update(&[0.; 3], &[0.; 3], &[1., 0., 0.], &[2., 1., 0.]);
        let mut step = [0.; 3];
        assert!(model.direction(
            &[0.; 3],
            &[-2., -1., -1.],
            &[-10.; 3],
            &[0.25, 10., 10.],
            &mut step
        ));
        assert_eq!(model.free, [1, 2]);
        for (v, w) in step.iter().zip([0.25, 0.25, 0.4]) {
            assert!((v - w).abs() < 1e-14);
        }
    }
    struct Rosenbrock;
    impl Problem for Rosenbrock {
        fn objective(&self, x: &[f64], g: &mut [f64]) -> f64 {
            let r = x[1] - x[0] * x[0];
            g[0] = 2. * (x[0] - 1.) - 400. * x[0] * r;
            g[1] = 200. * r;
            (1. - x[0]).powi(2) + 100. * r * r
        }
    }
    #[test]
    fn rosenbrock_rolls_history() {
        let r = solve(
            &Rosenbrock,
            vec![-1.2, 1.],
            &[f64::NEG_INFINITY; 2],
            &[f64::INFINITY; 2],
            Options::default(),
        );
        assert_eq!(r.status, Status::Converged, "{r:?}");
        assert!(r.value < 1e-12);
    }
    struct Quadratic;
    impl Problem for Quadratic {
        fn objective(&self, x: &[f64], g: &mut [f64]) -> f64 {
            let mut sum = 0.;
            for i in 0..x.len() {
                let r = x[i] - (i % 7) as f64 + 3.;
                g[i] = (i + 1) as f64 * r;
                sum += 0.5 * r * g[i];
            }
            sum
        }
    }
    #[test]
    fn mixed_active_and_fixed() {
        let n = 32;
        let mut lo = vec![-1.5; n];
        let hi = vec![1.5; n];
        lo[0] = hi[0];
        let mut x = vec![0.; n];
        x[0] = hi[0];
        let r = solve(
            &Quadratic,
            x,
            &lo,
            &hi,
            Options {
                memory: 4,
                tol: 1e-6,
                ..Options::default()
            },
        );
        assert_eq!(r.status, Status::Converged, "{r:?}");
        for i in 0..n {
            assert!((r.x[i] - ((i % 7) as f64 - 3.).clamp(lo[i], hi[i])).abs() <= 1e-6);
        }
    }
}
