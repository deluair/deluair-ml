use super::*;

// A stored by upper-triangular column. L stored by strict lower column.
// The elimination tree gives the reach of each row, including numeric fill.
#[derive(Default)]
struct Ldl {
    a: Sparse,
    pattern: Vec<(usize, usize)>,
    parent: Vec<usize>,
    mark: Vec<usize>,
    start: Vec<usize>,
    end: Vec<usize>,
    row: Vec<usize>,
    l: Vec<f64>,
    d: Vec<f64>,
    y: Vec<f64>,
    path: Vec<usize>,
    stack: Vec<usize>,
    shift: (usize, f64, f64),
}

impl Ldl {
    fn symbolic(&mut self, n: usize) {
        self.a.sort_unstable_by_key(|&(i, j, _)| (j, i));
        if self.d.len() == n
            && self
                .pattern
                .iter()
                .copied()
                .eq(self.a.iter().map(|&(i, j, _)| (i, j)))
        {
            return;
        }
        self.pattern.clear();
        self.pattern.extend(self.a.iter().map(|&(i, j, _)| (i, j)));
        self.parent.resize(n, n);
        self.parent.fill(n);
        self.mark.resize(n, n);
        self.mark.fill(n);
        self.start.resize(n + 1, 0);
        self.start.fill(0);
        for &(mut i, j, _) in &self.a {
            while i < j && self.mark[i] != j {
                self.mark[i] = j;
                self.start[i + 1] += 1;
                if self.parent[i] == n {
                    self.parent[i] = j;
                }
                i = self.parent[i];
            }
        }
        for i in 0..n {
            self.start[i + 1] += self.start[i];
        }
        self.row.resize(self.start[n], 0);
        self.l.resize(self.start[n], 0.);
        self.d.resize(n, 0.);
        self.y.resize(n, 0.);
        self.end.resize(n, 0);
        self.path.resize(n, 0);
        self.stack.resize(n, 0);
    }

    fn numeric(&mut self, n: usize, primal: f64, dual: f64) -> bool {
        self.shift = (n, primal, dual);
        let size = self.d.len();
        self.end.copy_from_slice(&self.start[..size]);
        self.mark.fill(size);
        self.y.fill(0.);
        let mut pos = 0;
        for k in 0..size {
            let mut top = size;
            self.mark[k] = k;
            while pos < self.a.len() && self.a[pos].1 == k {
                let (mut i, _, v) = self.a[pos];
                pos += 1;
                self.y[i] += v;
                let mut length = 0;
                while self.mark[i] != k {
                    self.mark[i] = k;
                    self.path[length] = i;
                    length += 1;
                    i = self.parent[i];
                }
                for &j in self.path[..length].iter().rev() {
                    top -= 1;
                    self.stack[top] = j;
                }
            }
            let mut pivot = self.y[k] + if k < n { primal } else { -dual };
            self.y[k] = 0.;
            for &i in &self.stack[top..] {
                let yi = self.y[i];
                self.y[i] = 0.;
                let end = self.end[i];
                for t in self.start[i]..end {
                    self.y[self.row[t]] -= self.l[t] * yi;
                }
                let v = yi / self.d[i];
                pivot -= yi * v;
                self.l[end] = v;
                self.row[end] = k;
                self.end[i] += 1;
            }
            if !pivot.is_finite() || pivot.abs() <= 1e-16 {
                return false;
            }
            self.d[k] = pivot;
        }
        // By congruence the signs of D give the KKT inertia. H itself
        // may be indefinite even with positive reduced curvature.
        self.d.iter().filter(|&&v| v > 0.).count() == n
    }

    fn factor(&mut self, n: usize, m: usize) -> bool {
        self.symbolic(n + m);
        if self.numeric(n, 0., 0.) {
            return true;
        }
        let mut shift = 1e-8;
        while shift <= 1e16 {
            if self.numeric(n, shift, 0.) || self.numeric(n, shift, 1e-10) {
                return true;
            }
            shift *= 10.;
        }
        false
    }

    fn refined_solve(&mut self, b: &[f64], step: &mut [f64]) {
        step.copy_from_slice(b);
        self.solve(step);
        let mut residual = std::mem::take(&mut self.y);
        let (n, primal, dual) = self.shift;
        for _ in 0..2 {
            for (i, r) in residual.iter_mut().enumerate() {
                *r = b[i] - step[i] * if i < n { primal } else { -dual };
            }
            for &(i, j, v) in &self.a {
                residual[i] -= v * step[j];
                if i != j {
                    residual[j] -= v * step[i];
                }
            }
            if inf(&residual) <= 1e-12 * (1. + inf(b)) {
                break;
            }
            self.solve(&mut residual);
            for (x, r) in step.iter_mut().zip(&residual) {
                *x += r;
            }
        }
        self.y = residual;
    }

    fn solve(&self, b: &mut [f64]) {
        for i in 0..b.len() {
            for t in self.start[i]..self.end[i] {
                b[self.row[t]] -= self.l[t] * b[i];
            }
        }
        for i in (0..b.len()).rev() {
            b[i] /= self.d[i];
            for t in self.start[i]..self.end[i] {
                b[i] -= self.l[t] * b[self.row[t]];
            }
        }
    }
}

// Fixed coordinates become equalities. Other finite bounds are affine
// inequalities with slacks initialized at their exact distance to the bound.
struct Model<'a> {
    p: &'a dyn Problem,
    raw: usize,
    eq: usize,
    fixed: usize,
    bounds: Vec<(usize, f64, f64)>,
}

struct Point {
    x: Vec<f64>,
    g: Vec<f64>,
    f: f64,
    c: Vec<f64>,
    j: Sparse,
    s: Vec<f64>,
}
impl Point {
    fn new(n: usize, m: usize) -> Self {
        Self {
            x: vec![0.; n],
            g: vec![0.; n],
            f: f64::NAN,
            c: vec![0.; m],
            j: vec![],
            s: vec![0.; m],
        }
    }
    fn eval(&mut self, model: &Model) -> Result<(), Status> {
        for &(j, v, _) in &model.bounds[..model.fixed] {
            self.x[j] = v;
        }
        if self.x.iter().any(|v| !v.is_finite())
            || model.bounds[model.fixed..]
                .iter()
                .any(|&(j, v, a)| a * (self.x[j] - v) <= 0.)
        {
            return Err(Status::NonFinite);
        }
        self.g.fill(f64::NAN);
        self.c.fill(f64::NAN);
        self.j.clear();
        self.f = model.p.objective(&self.x, &mut self.g);
        model
            .p
            .constraints(&self.x, &mut self.c[..model.raw], &mut self.j);
        for (i, j, _) in &mut self.j {
            if *i >= model.raw || *j >= self.x.len() {
                return Err(Status::InvalidInput);
            }
            if *i >= model.eq {
                *i += model.fixed;
            }
        }
        self.c
            .copy_within(model.eq..model.raw, model.eq + model.fixed);
        for (k, &(j, v, a)) in model.bounds.iter().enumerate() {
            let i = if k < model.fixed {
                model.eq + k
            } else {
                model.raw + k
            };
            self.c[i] = a * (self.x[j] - v);
            self.j.push((i, j, a));
        }
        if !self.f.is_finite()
            || self.g.iter().chain(&self.c).any(|v| !v.is_finite())
            || self.j.iter().any(|e| !e.2.is_finite())
        {
            return Err(Status::NonFinite);
        }
        Ok(())
    }
    fn merit(&self, e: usize, mu: f64) -> (f64, f64) {
        let theta = self.c.iter().zip(&self.s).map(|(c, s)| (c - s).abs()).sum();
        let phi = self.f - mu * self.s[e..].iter().map(|s| s.ln()).sum::<f64>();
        (theta, phi)
    }
    fn reset(&mut self, e: usize, base: usize, mu: f64) {
        for i in e..self.c.len() {
            self.s[i] = if i >= base {
                self.c[i]
            } else {
                self.c[i].max(mu)
            };
        }
    }
}

fn fraction(s: &[f64], ds: &[f64], tau: f64) -> f64 {
    s.iter()
        .zip(ds)
        .filter(|&(&a, &b)| (a < 0. && b > 0.) || (a > 0. && b < 0.))
        .fold(1f64, |t, (a, b)| t.min(-tau * a / b))
}

#[derive(Default)]
struct Filter(Vec<(f64, f64)>);
impl Filter {
    fn allows(&self, t: f64, f: f64) -> bool {
        t.is_finite() && f.is_finite() && self.0.iter().all(|&(a, b)| t <= a || f <= b)
    }
    fn add(&mut self, t: f64, f: f64) {
        let a = (1. - 1e-5) * t;
        let b = f - 1e-5 * t;
        self.0.retain(|&(x, y)| x < a || y < b);
        self.0.push((a, b));
    }
}

// Proximal Gauss-Newton restoration on the equalities and negative
// inequality parts. Refit slacks only after reducing real infeasibility.
fn violation(c: &[f64], e: usize) -> f64 {
    c.iter()
        .enumerate()
        .map(|(i, &v)| if i < e { v.abs() } else { (-v).max(0.) })
        .sum()
}
#[allow(clippy::too_many_arguments)]
fn restore(
    model: &Model,
    cur: &mut Point,
    trial: &mut Point,
    kkt: &mut Ldl,
    b: &mut [f64],
    mu: f64,
    filter: &Filter,
    theta: f64,
) -> Result<bool, Status> {
    let n = cur.x.len();
    let m = cur.c.len();
    let e = model.eq + model.fixed;
    let base = model.raw + model.fixed;
    let v = violation(&cur.c, e);
    kkt.a.clear();
    b.fill(0.);
    for i in 0..n {
        kkt.a.push((i, i, 1e-6));
    }
    for i in 0..m {
        kkt.a.push((n + i, n + i, -1.));
        b[n + i] = if i < e {
            -cur.c[i]
        } else {
            (-cur.c[i]).max(0.)
        };
    }
    for &(i, j, a) in &cur.j {
        if i < e || cur.c[i] < 0. {
            kkt.a.push((j, n + i, a));
        }
    }
    if !kkt.factor(n, m) {
        return Ok(false);
    }
    kkt.solve(b);
    let mut alpha = 1f64;
    for (k, &(j, _, a)) in model.bounds.iter().enumerate().skip(model.fixed) {
        if a * b[j] < 0. {
            alpha = alpha.min(-0.995 * cur.c[model.raw + k] / (a * b[j]));
        }
    }
    for _ in 0..24 {
        for (j, x) in trial.x.iter_mut().enumerate() {
            *x = cur.x[j] + alpha * b[j];
        }
        let eval = trial.eval(model);
        if eval == Err(Status::InvalidInput) {
            return Err(Status::InvalidInput);
        }
        if eval.is_ok() {
            trial.reset(e, base, (0.01 * theta / (1 + m) as f64).min(mu));
            let (t, f) = trial.merit(e, mu);
            if t < 0.99 * theta && violation(&trial.c, e) <= v && filter.allows(t, f) {
                std::mem::swap(cur, trial);
                return Ok(true);
            }
        }
        alpha *= 0.5;
    }
    Ok(false)
}

pub(super) fn solve(
    p: &dyn Problem,
    mut x: Vec<f64>,
    lo: &[f64],
    hi: &[f64],
    o: Options,
) -> Solution {
    let n = x.len();
    let (eq, ineq) = p.dimensions();
    let mut bounds = Vec::new();
    for i in 0..n {
        if lo[i] == hi[i] {
            bounds.push((i, lo[i], 1.));
        }
    }
    let fixed = bounds.len();
    for i in 0..n {
        if lo[i] == hi[i] {
            continue;
        }
        if lo[i].next_up() >= hi[i] {
            return Solution {
                x,
                value: f64::NAN,
                iterations: 0,
                status: Status::InvalidInput,
                residual: f64::INFINITY,
            };
        }
        let gap = 0.01 * (hi[i] - lo[i]);
        if lo[i].is_finite() {
            bounds.push((i, lo[i], 1.));
            x[i] = x[i]
                .max(lo[i] + gap.min(0.01 * lo[i].abs().max(1.)))
                .max(lo[i].next_up());
        }
        if hi[i].is_finite() {
            bounds.push((i, hi[i], -1.));
            x[i] = x[i]
                .min(hi[i] - gap.min(0.01 * hi[i].abs().max(1.)))
                .min(hi[i].next_down());
        }
    }
    let m = eq + ineq + bounds.len();
    let e = eq + fixed;
    let base = eq + ineq + fixed;
    let model = Model {
        p,
        raw: eq + ineq,
        eq,
        fixed,
        bounds,
    };
    let mut cur = Point::new(n, m);
    cur.x = x;
    let mut iteration = 0;
    let mut residual = f64::INFINITY;
    macro_rules! finish {
        ($s:expr) => {
            return Solution {
                x: cur.x,
                value: cur.f,
                iterations: iteration,
                status: $s,
                residual,
            }
        };
    }
    if let Err(s) = cur.eval(&model) {
        finish!(s);
    }

    let mut mu = if e == m { 0. } else { 0.1 };
    cur.reset(e, base, mu);
    let mut lambda = vec![0.; m];
    for (l, s) in lambda[e..].iter_mut().zip(&cur.s[e..]) {
        *l = -mu / s;
    }
    let mut raw_lambda = vec![0.; model.raw];
    let mut trial = Point::new(n, m);
    let mut kkt = Ldl::default();
    let mut b = vec![0.; n + m];
    let mut step = b.clone();
    let mut ds = vec![0.; m];
    let mut filter = Filter::default();
    let small = 1e-4 * cur.merit(e, mu).0.max(1.);
    loop {
        b[..n].copy_from_slice(&cur.g);
        for &(i, j, a) in &cur.j {
            b[j] += lambda[i] * a;
        }
        let mut err = inf(&b[..n]);
        for i in 0..m {
            err = err.max((cur.c[i] - cur.s[i]).abs());
        }
        residual = err;
        let mut comp = 0f64;
        for (l, s) in lambda[e..].iter().zip(&cur.s[e..]) {
            let sz = -s * l;
            residual = residual.max(sz);
            comp = comp.max((sz - mu).abs());
        }
        if !residual.is_finite() || b[..n].iter().any(|v| !v.is_finite()) {
            finish!(Status::NonFinite);
        }
        if residual <= o.tol {
            finish!(Status::Converged);
        }
        if iteration == o.max_iter {
            finish!(Status::MaxIterations);
        }
        iteration += 1;
        if mu > 0. && err.max(comp) <= 10. * mu {
            mu = (0.2 * mu).min(mu.powf(1.5)).max(o.tol * 0.05);
            filter.0.clear();
        }
        let (theta, phi) = cur.merit(e, mu);
        raw_lambda[..eq].copy_from_slice(&lambda[..eq]);
        raw_lambda[eq..].copy_from_slice(&lambda[e..base]);
        kkt.a.clear();
        if !p.hessian(&cur.x, &raw_lambda, &mut kkt.a) {
            finish!(Status::MissingHessian);
        }
        for (i, j, a) in &mut kkt.a {
            if *i >= n || *j > *i {
                finish!(Status::InvalidInput);
            }
            if !a.is_finite() {
                finish!(Status::NonFinite);
            }
            std::mem::swap(i, j);
        }
        for &(i, j, a) in &cur.j {
            if i < base {
                kkt.a.push((j, n + i, a));
            }
        }
        // Eliminate ds using J dx - ds = s - c. Inequality multipliers
        // are negative, so S / lambda contributes a negative dual block.
        for v in &mut b[..n] {
            *v = -*v;
        }
        for i in 0..base {
            b[n + i] = -cur.c[i];
            if i >= e {
                kkt.a.push((n + i, n + i, cur.s[i] / lambda[i]));
                b[n + i] -= mu / lambda[i];
            }
        }
        // Each nonfixed bound has one Jacobian entry (+1 or -1).
        // Eliminate its multiplier first to avoid fill between bound rows.
        for (k, &(j, _, a)) in model.bounds.iter().enumerate().skip(fixed) {
            let i = model.raw + k;
            kkt.a.push((j, j, -lambda[i] / cur.s[i]));
            b[j] += a * (lambda[i] * cur.c[i] + mu) / cur.s[i];
        }
        if !kkt.factor(n, base) {
            finish!(Status::Stalled);
        }
        let tau = (1. - mu).clamp(0.99, 0.999999);
        let mut accepted = false;
        // On a rejected full trial solve the same KKT system with the
        // nonlinear constraint remainder added to the primal residual.
        for correction in 0..=2 {
            kkt.refined_solve(&b[..n + base], &mut step[..n + base]);
            for (k, &(j, _, a)) in model.bounds.iter().enumerate().skip(fixed) {
                let i = model.raw + k;
                step[n + i] = -(mu + lambda[i] * (cur.c[i] + a * step[j])) / cur.s[i];
            }
            if step.iter().any(|v| !v.is_finite()) {
                break;
            }
            for i in e..m {
                ds[i] = -cur.s[i] - (mu + cur.s[i] * step[n + i]) / lambda[i];
            }
            let slope =
                dot(&cur.g, &step[..n]) - mu * (e..m).map(|i| ds[i] / cur.s[i]).sum::<f64>();
            let mut alpha = fraction(&cur.s[e..], &ds[e..], tau);
            let dual = fraction(&lambda[e..], &step[n + e..], tau);
            let mut retry = false;
            for backtrack in 0..40 {
                for ((x, y), d) in trial.x.iter_mut().zip(&cur.x).zip(&step) {
                    *x = y + alpha * d;
                }
                for ((s, y), d) in trial.s[e..].iter_mut().zip(&cur.s[e..]).zip(&ds[e..]) {
                    *s = y + alpha * d;
                }
                let valid = trial.s[e..].iter().all(|&v| v > 0. && v.is_finite())
                    && match trial.eval(&model) {
                        Ok(()) => true,
                        Err(Status::InvalidInput) => finish!(Status::InvalidInput),
                        Err(_) => false,
                    };
                if valid {
                    let (t, f) = trial.merit(e, mu);
                    let switching = theta <= small
                        && slope < 0.
                        && alpha * (-slope).powf(2.3) > theta.powf(1.1);
                    let roundoff = 10. * f64::EPSILON * (1. + phi.abs());
                    let sufficient = if switching {
                        f <= phi + 1e-4 * alpha * slope + roundoff
                    } else {
                        (theta > 0. && t <= (1. - 1e-5) * theta)
                            || f < phi - 1e-5 * theta + roundoff
                    };
                    if filter.allows(t, f) && sufficient {
                        if !switching && theta > 0. {
                            filter.add(theta, phi);
                        }
                        for i in 0..m {
                            lambda[i] += if i < e { alpha } else { dual } * step[n + i];
                        }
                        std::mem::swap(&mut cur, &mut trial);
                        accepted = true;
                        break;
                    }
                    if backtrack == 0 && correction == 0 && t > theta && base > fixed {
                        for i in 0..base {
                            b[n + i] += cur.c[i] - trial.c[i];
                        }
                        for &(i, j, a) in &cur.j {
                            if i < base {
                                b[n + i] += alpha * a * step[j];
                            }
                        }
                        retry = true;
                        break;
                    }
                }
                if correction == 1 {
                    break;
                }
                alpha *= 0.5;
            }
            if accepted {
                break;
            }
            if correction == 1 {
                for i in 0..base {
                    b[n + i] = -cur.c[i] - if i < e { 0. } else { mu / lambda[i] };
                }
            } else if !retry {
                break;
            }
        }
        if !accepted {
            if theta <= o.tol {
                finish!(Status::Stalled);
            }
            match restore(
                &model, &mut cur, &mut trial, &mut kkt, &mut b, mu, &filter, theta,
            ) {
                Err(status) => finish!(status),
                Ok(false) => finish!(Status::Stalled),
                Ok(true) => {}
            }
            lambda[..e].fill(0.);
            for (l, s) in lambda[e..].iter_mut().zip(&cur.s[e..]) {
                *l = -mu / s;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn indefinite_with_fill() {
        let mut ldl = Ldl::default();
        ldl.a.extend([
            (0, 0, 3.),
            (1, 1, 5.),
            (2, 2, 7.),
            (0, 1, -1.),
            (0, 2, 1.),
            (1, 3, 1.),
            (2, 3, 1.),
        ]);
        assert!(ldl.factor(3, 1));
        let mut b = [4., 13., 26., 5.];
        ldl.solve(&mut b);
        for (i, a) in b.iter().enumerate() {
            assert!((a - (i + 1) as f64).abs() < 1e-12);
        }
    }
    struct Disk;
    impl Problem for Disk {
        fn dimensions(&self) -> (usize, usize) {
            (1, 1)
        }
        fn objective(&self, x: &[f64], g: &mut [f64]) -> f64 {
            g.copy_from_slice(&[-1., 0.]);
            -x[0]
        }
        fn constraints(&self, x: &[f64], c: &mut [f64], j: &mut Sparse) {
            c[0] = x[0] - x[1];
            c[1] = 2. - dot(x, x);
            j.extend([
                (0, 0, 1.),
                (0, 1, -1.),
                (1, 0, -2. * x[0]),
                (1, 1, -2. * x[1]),
            ]);
        }
        fn hessian(&self, _: &[f64], l: &[f64], h: &mut Sparse) -> bool {
            h.extend([(0, 0, -2. * l[1]), (1, 1, -2. * l[1])]);
            true
        }
    }
    #[test]
    fn infeasible_start_and_curved_inequality() {
        for start in [[2., 3.], [0., 0.], [-2., 0.]] {
            let s = solve(
                &Disk,
                start.to_vec(),
                &[-4.; 2],
                &[4.; 2],
                Options::default(),
            );
            assert_eq!(s.status, Status::Converged, "{s:?}");
            assert!((s.value + 1.).abs() < 1e-6);
        }
    }
    struct Linear;
    impl Problem for Linear {
        fn objective(&self, x: &[f64], g: &mut [f64]) -> f64 {
            g.fill(1.);
            x.iter().sum()
        }
        fn hessian(&self, _: &[f64], _: &[f64], _: &mut Sparse) -> bool {
            true
        }
    }
    #[test]
    fn active_and_fixed_bounds() {
        let s = solve(
            &Linear,
            vec![0., 1.],
            &[0., 1.],
            &[2., 1.],
            Options::default(),
        );
        assert_eq!(s.status, Status::Converged, "{s:?}");
        assert!(s.x[0] >= 0. && s.x[0] < 1e-7);
        assert_eq!(s.x[1], 1.);
    }

    #[test]
    fn product_on_sphere() {
        struct Product;
        impl Problem for Product {
            fn dimensions(&self) -> (usize, usize) {
                (1, 1)
            }
            fn objective(&self, x: &[f64], g: &mut [f64]) -> f64 {
                let (a, b, c, d) = (x[0], x[1], x[2], x[3]);
                g.copy_from_slice(&[d * (2. * a + b + c), a * d, a * d + 1., a * (a + b + c)]);
                a * d * (a + b + c) + c
            }
            fn constraints(&self, x: &[f64], c: &mut [f64], j: &mut Sparse) {
                let p = x.iter().product::<f64>();
                c[0] = dot(x, x) - 40.;
                c[1] = p - 25.;
                for (i, &v) in x.iter().enumerate() {
                    j.extend([(0, i, 2. * v), (1, i, p / v)]);
                }
            }
            fn hessian(&self, x: &[f64], l: &[f64], h: &mut Sparse) -> bool {
                let p = x.iter().product::<f64>();
                for i in 0..4 {
                    h.push((i, i, 2. * l[0]));
                    for j in 0..i {
                        h.push((i, j, l[1] * p / (x[i] * x[j])));
                    }
                }
                h.extend([
                    (0, 0, 2. * x[3]),
                    (1, 0, x[3]),
                    (2, 0, x[3]),
                    (3, 0, 2. * x[0] + x[1] + x[2]),
                    (3, 1, x[0]),
                    (3, 2, x[0]),
                ]);
                true
            }
        }
        let s = solve(
            &Product,
            vec![1., 5., 5., 1.],
            &[1.; 4],
            &[5.; 4],
            Options::default(),
        );
        assert_eq!(s.status, Status::Converged, "{s:?}");
        assert!((dot(&s.x, &s.x) - 40.).abs() < 1e-7);
        assert!((s.x.iter().product::<f64>() - 25.).abs() < 1e-6);
        assert!((s.x[0] - 1.).abs() < 1e-6);
    }

    #[test]
    fn restoration_reduces_violation() {
        let model = Model {
            p: &Disk,
            raw: 2,
            eq: 1,
            fixed: 0,
            bounds: vec![],
        };
        let mut cur = Point::new(2, 2);
        cur.x.copy_from_slice(&[3., 2.]);
        cur.eval(&model).unwrap();
        cur.reset(1, 2, 0.1);
        let theta = cur.merit(1, 0.1).0;
        let initial = violation(&cur.c, 1);
        assert!(restore(
            &model,
            &mut cur,
            &mut Point::new(2, 2),
            &mut Ldl::default(),
            &mut [0.; 4],
            0.1,
            &Filter::default(),
            theta
        )
        .unwrap());
        assert!(violation(&cur.c, 1) < initial);
    }
}
