use crate::Tape;
#[derive(Debug, PartialEq)]
pub enum SolveError {
    Singular,
    NonFinite,
    NotConverged,
    IllConditioned,
}
/// Dense row-major LU with partial pivoting.
pub struct Lu {
    a: Vec<f64>,
    p: Vec<usize>,
}
impl Lu {
    pub fn factor(n: usize, mut a: Vec<f64>) -> Result<Self, SolveError> {
        assert_eq!(a.len(), n * n);
        if !a.iter().all(|v| v.is_finite()) {
            return Err(SolveError::NonFinite);
        }
        let mut p = Vec::with_capacity(n);
        for k in 0..n {
            let r = (k..n)
                .max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))
                .unwrap();
            if a[r * n + k] == 0. {
                return Err(SolveError::Singular);
            }
            p.push(r);
            for j in 0..n {
                a.swap(k * n + j, r * n + j)
            }
            for i in k + 1..n {
                a[i * n + k] /= a[k * n + k];
                for j in k + 1..n {
                    a[i * n + j] -= a[i * n + k] * a[k * n + j]
                }
            }
        }
        if a.iter().any(|x| !x.is_finite()) {
            return Err(SolveError::NonFinite);
        }
        Ok(Self { a, p })
    }
    /// Compute reciprocal infinity condition number via n solves.
    pub fn rcond(&self, norm_inf: f64) -> f64 {
        let n = self.p.len();
        let mut e = vec![0.; n];
        let mut norm = 0_f64;
        for i in 0..n {
            e.fill(0.);
            e[i] = 1.;
            self.solve_transpose(&mut e);
            let sum = e.iter().map(|x| x.abs()).sum::<f64>();
            if !sum.is_finite() {
                return 0.;
            }
            norm = norm.max(sum);
        }
        1. / (norm * norm_inf)
    }
    /// Solve for dx given perturbations of A and b. db is overwritten.
    pub fn tangent(&self, x: &[f64], da: &[f64], db: &mut [f64]) {
        let n = self.p.len();
        assert_eq!(x.len(), n);
        assert_eq!(da.len(), n * n);
        for i in 0..n {
            for j in 0..n {
                db[i] -= da[i * n + j] * x[j];
            }
        }
        self.solve(db);
    }
    pub fn solve(&self, b: &mut [f64]) {
        let n = self.p.len();
        assert_eq!(b.len(), n);
        for i in 0..n {
            b.swap(i, self.p[i]);
            for j in 0..i {
                b[i] -= self.a[i * n + j] * b[j]
            }
        }
        for i in (0..n).rev() {
            for j in i + 1..n {
                b[i] -= self.a[i * n + j] * b[j]
            }
            b[i] /= self.a[i * n + i]
        }
    }
    pub fn solve_transpose(&self, b: &mut [f64]) {
        let n = self.p.len();
        assert_eq!(b.len(), n);
        for i in 0..n {
            for j in 0..i {
                b[i] -= self.a[j * n + i] * b[j]
            }
            b[i] /= self.a[i * n + i]
        }
        for i in (0..n).rev() {
            for j in i + 1..n {
                b[i] -= self.a[j * n + i] * b[j]
            }
        }
        for i in (0..n).rev() {
            b.swap(i, self.p[i])
        }
    }
    /// Given x from Ax=b, overwrite the seed with db and write dA.
    pub fn adjoint(&self, x: &[f64], seed: &mut [f64], da: &mut [f64]) {
        let n = self.p.len();
        assert_eq!(x.len(), n);
        assert_eq!(da.len(), n * n);
        self.solve_transpose(seed);
        for i in 0..n {
            for j in 0..n {
                da[i * n + j] = -seed[i] * x[j]
            }
        }
    }
}
/// The tape maps [converged state, parameters] to the next state.
pub fn fixed_point_adjoint(t: &Tape, point: &[f64], seed: &[f64]) -> Result<Vec<f64>, SolveError> {
    implicit(t, point, seed, true, None)
}

/// Pull back through R(x,p)=0. Check the infinity residual and reciprocal
/// condition number before returning -R_p^T R_x^{-T} seed.
pub fn root_adjoint(
    t: &Tape,
    point: &[f64],
    seed: &[f64],
    atol: f64,
    min_rcond: f64,
) -> Result<Vec<f64>, SolveError> {
    implicit(t, point, seed, false, Some((atol, min_rcond)))
}
pub fn checked_fixed_point_adjoint(
    t: &Tape,
    point: &[f64],
    seed: &[f64],
    atol: f64,
    min_rcond: f64,
) -> Result<Vec<f64>, SolveError> {
    implicit(t, point, seed, true, Some((atol, min_rcond)))
}
fn implicit(
    t: &Tape,
    point: &[f64],
    seed: &[f64],
    fixed: bool,
    checks: Option<(f64, f64)>,
) -> Result<Vec<f64>, SolveError> {
    let n = t.outputs();
    let m = t.inputs();
    assert!(n > 0 && m >= n);
    assert_eq!(seed.len(), n);
    let mut work = t.work::<f64>();
    work.v[..m].copy_from_slice(point);
    t.run(&mut work);
    if !point.iter().chain(seed).all(|x| x.is_finite())
        || !(0..n).all(|i| work.v[t.output(i)].is_finite())
    {
        return Err(SolveError::NonFinite);
    }
    if let Some((tol, min)) = checks {
        assert!(tol >= 0. && tol.is_finite() && (0.0..=1.0).contains(&min));
        if (0..n).any(|i| (work.v[t.output(i)] - if fixed { point[i] } else { 0. }).abs() > tol) {
            return Err(SolveError::NotConverged);
        }
    }
    let mut a = vec![0.; n * n];
    for i in 0..n {
        work.bar.fill(0.);
        work.bar[t.output(i)] = 1.;
        t.propagate(&mut work);
        for j in 0..n {
            a[i * n + j] = f64::from(fixed && i == j) - work.bar[j]
        }
    }
    let mut lambda = seed.to_vec();
    let norm = a
        .chunks_exact(n)
        .map(|row| row.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0., f64::max);
    let lu = Lu::factor(n, a)?;
    if let Some((_, min)) = checks
        && lu.rcond(norm) < min
    {
        return Err(SolveError::IllConditioned);
    }
    lu.solve_transpose(&mut lambda);
    if !lambda.iter().all(|x| x.is_finite()) {
        return Err(SolveError::NonFinite);
    }
    t.reverse(&mut work, &lambda);
    let out = work.bar[n..m].to_vec();
    if out.iter().any(|x| !x.is_finite()) {
        return Err(SolveError::NonFinite);
    }
    Ok(out)
}
