use super::{Error, Linear, Solver, System};

/// For diag(I,0) in differential-then-algebraic order. IndexTwo selects
/// one adjustable differential component per constraint.
pub enum Index<'a> {
    One,
    Two(&'a [usize]),
}
pub fn consistent(
    sys: &dyn System,
    t: f64,
    guess: &[f64],
    d: usize,
    index: Index,
    tol: f64,
) -> Result<Vec<f64>, Error> {
    let n = guess.len();
    if d == 0
        || d >= n
        || !t.is_finite()
        || !guess.iter().all(|v| v.is_finite())
        || !(tol > 0. && tol.is_finite())
    {
        return Err(Error::InvalidInput);
    }
    let m = n - d;
    let mut y = guess.to_vec();
    let mut f = vec![0.; n];
    let mut plus = vec![0.; n];
    let mut minus = vec![0.; n];
    let mut a = vec![0.; m * m];
    let mut b = vec![0.; m];
    let mut solver = Solver::new(m, Linear::PivotedQr);
    let mut trial = guess.to_vec();
    let mut residual = vec![0.; m];
    let mut z = guess.to_vec();
    let algebraic: Vec<_> = (d..n).collect();
    let project = match index {
        Index::One => None,
        Index::Two(p) => {
            if p.len() != m
                || p.iter()
                    .enumerate()
                    .any(|(i, &j)| j >= d || p[..i].contains(&j))
            {
                return Err(Error::InvalidInput);
            }
            Some(p)
        }
    };
    for (phase, vars) in [project, Some(algebraic.as_slice())]
        .into_iter()
        .enumerate()
    {
        let Some(vars) = vars else { continue };
        let mut evaluate = |x: &[f64], r: &mut [f64]| {
            sys.rhs(t, x, &mut f);
            if phase == 1 && project.is_some() {
                // Directional difference of g along (1,f,0) gives g_t + g_x f.
                let h = f64::EPSILON.cbrt() * (1. + t.abs())
                    / (1. + f[..d].iter().fold(0f64, |v, x| v.max(x.abs())));
                z.copy_from_slice(x);
                for i in 0..d {
                    z[i] = x[i] + h * f[i]
                }
                sys.rhs(t + h, &z, &mut plus);
                for i in 0..d {
                    z[i] = x[i] - h * f[i]
                }
                sys.rhs(t - h, &z, &mut minus);
                for i in 0..m {
                    r[i] = (plus[d + i] - minus[d + i]) / (2. * h)
                }
            } else {
                r.copy_from_slice(&f[d..]);
            }
        };
        for attempt in 0..=20 {
            evaluate(&y, &mut b);
            if b.iter().all(|v| v.abs() <= tol) {
                break;
            }
            if attempt == 20 || b.iter().any(|x| !x.is_finite()) {
                return Err(Error::Inconsistent);
            }
            for (j, &v) in vars.iter().enumerate() {
                let x = y[v];
                let delta = 1e-5 * x.abs().max(1.);
                y[v] = x + delta;
                evaluate(&y, &mut residual);
                y[v] = x;
                for i in 0..m {
                    a[i * m + j] = (residual[i] - b[i]) / delta;
                }
            }
            let before = b.iter().fold(0_f64, |v, x| v.max(x.abs()));
            if !solver.solve(&mut a, &mut b) {
                return Err(Error::Inconsistent);
            }
            // Backtrack if a full Newton step leaves the constraint domain
            // or fails to reduce the maximum absolute residual.
            trial.copy_from_slice(&y);
            let mut scale = 1.;
            loop {
                for (&v, &step) in vars.iter().zip(&b) {
                    trial[v] = y[v] - scale * step;
                }
                if trial.iter().all(|x| x.is_finite()) {
                    evaluate(&trial, &mut residual);
                    if residual.iter().all(|x| x.abs() < before) {
                        std::mem::swap(&mut trial, &mut y);
                        break;
                    }
                }
                if scale <= 1. / 4096. {
                    return Err(Error::Inconsistent);
                }
                scale *= 0.5;
            }
        }
    }
    sys.rhs(t, &y, &mut f);
    if !f.iter().all(|v| v.is_finite()) || !f[d..].iter().all(|v| v.abs() <= tol) {
        return Err(Error::Inconsistent);
    }
    Ok(y)
}

impl super::Solution {
    /// Interpolate and project a semi-explicit DAE state onto its constraints.
    pub fn projected_at(
        &self,
        sys: &dyn System,
        t: f64,
        d: usize,
        index: Index,
        tol: f64,
    ) -> Result<Vec<f64>, Error> {
        let mut guess = vec![0.; self.n];
        self.at(t, &mut guess)?;
        consistent(sys, t, &guess, d, index, tol)
    }
}
