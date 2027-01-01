use crate::*;
impl Model {
    /// Local elastic SQP. Initial point must satisfy variable bounds.
    pub fn sqp(&self, mut x: Vec<f64>, tol: f64, limit: usize) -> Result<Solution> {
        self.validate()?;
        if !self.cones.is_empty() || self.bounds.iter().any(|b| b.2) {
            return Err(Error::Unsupported);
        }
        let n = self.bounds.len();
        let m = self.rows.len();
        if !tol.is_finite()
            || tol <= 0.
            || x.len() != n
            || x.iter()
                .zip(&self.bounds)
                .any(|(&v, &(l, u, _))| !v.is_finite() || v < l || v > u)
        {
            return Err(Error::Invalid);
        }
        let violation = |rows: &[Jet]| {
            rows.iter()
                .zip(&self.rows)
                .map(|(r, (_, eq))| if *eq { r.value.abs() } else { r.value.max(0.) })
                .sum::<f64>()
        };
        let mut trial = vec![0.; n];
        let mut stack = Vec::new();
        let mut merit = |v: &[f64], rho: f64| -> Result<f64> {
            let mut total = 0.;
            for (e, eq) in &self.rows {
                let r = e.value(v, &mut stack)?;
                total += if *eq { r.abs() } else { r.max(0.) };
            }
            let f = self
                .objective
                .as_ref()
                .map(|e| e.value(v, &mut stack))
                .transpose()?
                .unwrap_or_default();
            Ok(f + rho * total)
        };
        let mut dual = vec![0.; m];
        let mut penalty = 10.;
        let mut radius = vec![0.; n];
        let mut gradient = vec![0.; n];
        for _ in 0..limit {
            let (f, rows) = self.derivatives(&x)?;
            let infeas = violation(&rows);
            let mut h = f.hess;
            for (r, &z) in rows.iter().zip(&dual) {
                for (&ij, &v) in &r.hess {
                    *h.entry(ij).or_default() -= z * v
                }
            }
            // Diagonal modification ensures a positive definite step model.
            radius.fill(0.);
            for (&(i, j), &v) in &h {
                if i != j {
                    radius[i] += v.abs();
                    radius[j] += v.abs()
                }
            }
            for (i, r) in radius.iter().copied().enumerate() {
                let d = h.entry((i, i)).or_default();
                *d = d.max(r + 1e-5)
            }
            let mut q = vec![0.; n];
            for (&j, &v) in &f.grad {
                q[j] = v
            }
            let mut a = Matrix::default();
            let mut b = vec![];
            let mut cones = vec![];
            for (r, (_, eq)) in rows.iter().zip(&self.rows) {
                a.push(b.len(), q.len(), -1.);
                q.push(penalty);
                if *eq {
                    a.push(b.len(), q.len(), 1.);
                    q.push(penalty)
                }
                a.row(&mut b, r, 1.);
                cones.push(if *eq {
                    ZeroConeT(1)
                } else {
                    NonnegativeConeT(1)
                })
            }
            for j in n..q.len() {
                a.push(b.len(), j, -1.);
                b.push(0.)
            }
            for (j, &(l, u, _)) in self.bounds.iter().enumerate() {
                for (v, s) in [(u - x[j], 1.), (x[j] - l, -1.)] {
                    if v.is_finite() {
                        a.push(b.len(), j, s);
                        b.push(v)
                    }
                }
            }
            if b.len() > m {
                cones.push(NonnegativeConeT(b.len() - m))
            }
            let step = conic(h, q, a, b, cones)?;
            dual.copy_from_slice(&step.dual[..m]);
            let norm = step.x[..n].iter().fold(0f64, |a, v| a.max(v.abs()));
            let slack = step.x[n..].iter().map(|v| v.max(0.)).sum::<f64>();
            // Project the Lagrangian gradient onto the box to account for active bounds.
            gradient.fill(0.);
            for (&j, &v) in &f.grad {
                gradient[j] = v
            }
            let mut complementarity = 0f64;
            for ((r, &z), (_, eq)) in rows.iter().zip(&dual).zip(&self.rows) {
                for (&j, &v) in &r.grad {
                    gradient[j] -= z * v
                }
                if !eq {
                    complementarity = complementarity.max((z * r.value).abs()).max(z)
                }
            }
            let stationarity = x
                .iter()
                .zip(gradient.iter().copied())
                .zip(&self.bounds)
                .fold(0f64, |err, ((&v, g), &(l, u, _))| {
                    err.max((v - (v - g).clamp(l, u)).abs())
                });
            if norm <= tol && infeas <= tol && stationarity <= tol && complementarity <= tol {
                return Ok(Solution {
                    x,
                    objective: f.value,
                    dual,
                });
            }
            if slack > tol.max(0.5 * infeas) && penalty < 1e8 {
                penalty *= 10.;
                continue;
            }
            let slope = f.grad.iter().map(|(&j, &v)| v * step.x[j]).sum::<f64>()
                + penalty * (slack - infeas);
            let mut alpha = 1.;
            let mut accepted = false;
            for _ in 0..40 {
                for (j, t) in trial.iter_mut().enumerate() {
                    let (l, u, _) = self.bounds[j];
                    *t = (x[j] + alpha * step.x[j]).clamp(l, u);
                }
                if let Ok(next) = merit(&trial, penalty)
                    && next.is_finite()
                    && next <= f.value + penalty * infeas + 1e-4 * alpha * slope.min(0.)
                    && trial != x
                {
                    std::mem::swap(&mut x, &mut trial);
                    accepted = true;
                    break;
                }
                alpha *= 0.5
            }
            if !accepted {
                return Err(Error::Numerical);
            }
        }
        Err(Error::Limit)
    }
}
