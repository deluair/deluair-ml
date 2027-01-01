//! Known-scale Gaussian and heavy-tailed regression. The prior on coefficients divided by
//! observation scale is independent standard normal, including the intercept.
use crate::{
    empirical::Design,
    math::{Rng, LN_SQRT_2PI},
    HmcSmcError::InvalidInput,
    HmcSmcResult as Result, ProbModel, Tape, Var,
};
use nalgebra::DMatrix;

/// Likelihood family.
#[derive(Clone, Copy, PartialEq)]
pub enum Family {
    /// Known standard deviation.
    Gaussian,
    /// Four degrees of freedom and known scale.
    Student,
}
/// Regression with a compact QR likelihood for Gaussian observations.
pub struct Regression {
    data: Design,
    family: Family,
    sigma: f64,
    // Rows of [X | y/sigma], or its upper triangular factor, column-major.
    a: DMatrix<f64>,
    constant: f64,
}
fn err(s: &str) -> crate::HmcSmcError {
    InvalidInput(s.into())
}
impl Regression {
    /// Cache the likelihood representation. Proper priors retain all collinear directions.
    pub fn new(data: Design, family: Family, sigma: f64) -> Result<Self> {
        if !sigma.is_finite() || sigma <= 0. {
            return Err(err("invalid observation scale"));
        }
        let (n, d) = data.x.shape();
        let mut a = data.x.clone().insert_column(d, 0.);
        a.column_mut(d).copy_from(&(&data.y / sigma));
        if !a.iter().all(|v| v.is_finite()) {
            return Err(err("response overflow"));
        }
        let constant = n as f64
            * (match family {
                Family::Gaussian => {
                    a = a.qr().r();
                    -LN_SQRT_2PI
                }
                Family::Student => (3.0_f64 / 8.).ln(),
            } - sigma.ln());
        Ok(Self {
            data,
            family,
            sigma,
            a,
            constant,
        })
    }
    // Posterior precision root inverse, dimensionless mean and log normalizer.
    fn posterior(&self) -> Result<(DMatrix<f64>, nalgebra::DVector<f64>, f64)> {
        if self.family != Family::Gaussian {
            return Err(err("exact requires Gaussian likelihood"));
        }
        let d = self.dim();
        let mut augmented = self.a.clone().insert_rows(0, d, 0.);
        augmented.view_mut((0, 0), (d, d)).fill_with_identity();
        let r = augmented.qr().r();
        let upper = r.view((0, 0), (d, d)).into_owned();
        let inv = upper
            .solve_upper_triangular(&DMatrix::identity(d, d))
            .ok_or_else(|| err("posterior solve failed"))?;
        let mu = &inv * r.column(d).rows(0, d);
        let log_z = self.constant
            - 0.5 * r[(d, d)].powi(2)
            - upper.diagonal().iter().map(|v| v.abs().ln()).sum::<f64>();
        if !log_z.is_finite() {
            return Err(err("nonfinite evidence"));
        }
        Ok((inv, mu, log_z))
    }
    /// Gaussian posterior means and SDs on the response scale, and exact log evidence.
    pub fn exact(&self) -> Result<(Vec<f64>, Vec<f64>, f64)> {
        let (inv, mu, log_z) = self.posterior()?;
        let mu = mu * self.sigma;
        let sd = inv.row_iter().map(|row| row.norm() * self.sigma).collect();
        Ok((mu.as_slice().to_vec(), sd, log_z))
    }
    /// Exact pointwise Gaussian leave-one-out predictive log densities.
    /// The full-design scaling and coefficient prior stay fixed across deletions.
    pub fn exact_loo(&self) -> Result<Vec<f64>> {
        let (inv, mu, _) = self.posterior()?;
        let fitted = &self.data.x * mu;
        let projected = &self.data.x * inv;
        let c = self.constant / self.n_obs() as f64;
        projected
            .row_iter()
            .enumerate()
            .map(|(i, row)| {
                // Rank-one deletion gives predictive variance sigma²/(1-h).
                let h = row.norm_squared();
                let residual = self.data.y[i] / self.sigma - fitted[i];
                let value = c + 0.5 * ((-h).ln_1p() - residual * residual / (1. - h));
                if value.is_finite() {
                    Ok(value)
                } else {
                    Err(err("singular Gaussian deletion"))
                }
            })
            .collect()
    }
    /// Column-major likelihood operator [X | y/scale], QR compressed for Gaussian models.
    pub fn operator(&self) -> &[f64] {
        self.a.as_slice()
    }
    /// Row-major compact Gaussian residual operator for external accelerators.
    pub fn compact(&self) -> Result<Vec<f64>> {
        if self.family != Family::Gaussian {
            return Err(err("compression requires Gaussian likelihood"));
        }
        Ok(self.a.transpose().as_slice().to_vec())
    }
    fn evaluate(&self, q: &[f64], phi: f64, g: &mut [f64]) -> Result<(f64, f64, f64)> {
        let d = self.dim();
        if q.len() != d || (!g.is_empty() && g.len() != d) || !(0.0..=1.0).contains(&phi) {
            return Err(err("invalid regression arguments"));
        }
        let mut lp = -(d as f64) * LN_SQRT_2PI;
        for &x in q {
            lp -= 0.5 * x * x;
        }
        for (v, &x) in g.iter_mut().zip(q) {
            *v = -x;
        }
        let mut ll = self.constant;
        for row in self.a.row_iter() {
            let r = row[d] - q.iter().zip(row.iter()).map(|(x, a)| x * a).sum::<f64>();
            let score = match self.family {
                Family::Gaussian => {
                    ll -= 0.5 * r * r;
                    r
                }
                Family::Student => {
                    ll -= 2.5 * (0.25 * r * r).ln_1p();
                    5. * r / r.mul_add(r, 4.)
                }
            };
            for (v, &x) in g.iter_mut().zip(row.iter()) {
                *v += phi * score * x
            }
        }
        let t = lp + phi * ll;
        if !t.is_finite() || g.iter().any(|v| !v.is_finite()) {
            return Err(err("nonfinite regression density"));
        }
        Ok((t, lp, ll))
    }
    /// Integrate independent unit-mass Student-t trajectories. Input/output rows contain
    /// five positions followed by five momenta. Metropolis selection is left to the caller.
    pub fn trajectories(
        &self,
        states: &mut [[f64; 10]],
        eps: f64,
        steps: usize,
        threads: usize,
    ) -> Result<()> {
        if self.family != Family::Student
            || self.dim() != 5
            || steps == 0
            || !eps.is_finite()
            || states.is_empty()
        {
            return Err(err(
                "expected 4 predictors and nonempty Student trajectories",
            ));
        }
        let a = self.a.as_slice();
        let n = self.n_obs();
        let worker = |chunk: &mut [[f64; 10]]| {
            for state in chunk {
                let (q, p) = state.split_at_mut(5);
                for i in 0..=steps {
                    let force = student_force(a, n, [q[0], q[1], q[2], q[3], q[4]]);
                    let kick = if i == 0 || i == steps { eps * 0.5 } else { eps };
                    for j in 0..5 {
                        p[j] += kick * force[j];
                        if i < steps {
                            q[j] += eps * p[j]
                        }
                    }
                }
            }
        };
        let workers = crate::math::resolve_threads(threads).min(states.len());
        if workers == 1 {
            worker(states)
        } else {
            // Dynamic chunks keep faster cores busy on heterogeneous hosts.
            let size = (states.len() / (workers * 32)).max(1);
            let queue = std::sync::Mutex::new(states.chunks_mut(size));
            std::thread::scope(|scope| {
                for _ in 0..workers {
                    scope.spawn(|| loop {
                        let next = queue.lock().unwrap_or_else(|e| e.into_inner()).next();
                        match next {
                            Some(chunk) => worker(chunk),
                            None => break,
                        }
                    });
                }
            });
        }
        if states.iter().flatten().all(|x| x.is_finite()) {
            Ok(())
        } else {
            Err(err("nonfinite trajectory"))
        }
    }
}

// Eight independent accumulators expose SIMD while bounding the reduction depth.
fn student_force(a: &[f64], n: usize, q: [f64; 5]) -> [f64; 5] {
    let mut sums = [[0.; 8]; 5];
    let mut out = q.map(|x| -x);
    let cols: [&[f64]; 5] = std::array::from_fn(|j| &a[(j + 1) * n..(j + 2) * n]);
    let lanes = cols.map(|c| c.as_chunks::<8>().0);
    for base in 0..n / 8 {
        let [x, y, z, w, t] = lanes.map(|c| &c[base]);
        for i in 0..8 {
            let left = q[2].mul_add(y[i], q[1].mul_add(x[i], q[0]));
            let right = (-q[4]).mul_add(w[i], (-q[3]).mul_add(z[i], t[i]));
            let r = right - left;
            let s = 5. * r / r.mul_add(r, 4.);
            sums[0][i] += s;
            sums[1][i] = s.mul_add(x[i], sums[1][i]);
            sums[2][i] = s.mul_add(y[i], sums[2][i]);
            sums[3][i] = s.mul_add(z[i], sums[3][i]);
            sums[4][i] = s.mul_add(w[i], sums[4][i]);
        }
    }
    for j in 0..5 {
        out[j] += sums[j].iter().sum::<f64>()
    }
    for i in n - n % 8..n {
        let [x, y, z, w, t] = cols.map(|c| c[i]);
        let r = t - (q[0] + q[1] * x + q[2] * y + q[3] * z + q[4] * w);
        let s = 5. * r / r.mul_add(r, 4.);
        for (v, u) in out.iter_mut().zip([1., x, y, z, w]) {
            *v += s * u
        }
    }
    out
}
impl ProbModel for Regression {
    fn name(&self) -> &str {
        match self.family {
            Family::Gaussian => "gaussian",
            Family::Student => "student",
        }
    }
    fn dim(&self) -> usize {
        self.data.x.ncols()
    }
    fn n_obs(&self) -> usize {
        self.data.rows()
    }
    fn param_names(&self) -> Vec<String> {
        self.data.names.clone()
    }
    fn log_prior_tape(&self, t: &mut Tape, q: &[Var]) -> Result<Var> {
        if q.len() != self.dim() {
            return Err(err("prior dimension"));
        }
        let mut p = t.constant(-(q.len() as f64) * LN_SQRT_2PI);
        for &v in q {
            let sq = t.square(v);
            let term = t.mul_const(sq, -0.5);
            p = t.add(p, term)
        }
        Ok(p)
    }
    fn log_lik_tape(&self, t: &mut Tape, q: &[Var]) -> Result<Var> {
        if q.len() != self.dim() {
            return Err(err("likelihood dimension"));
        }
        let mut ll = t.constant(self.constant);
        for row in self.a.row_iter() {
            let mut r = t.constant(row[q.len()]);
            for (&v, &x) in q.iter().zip(row.iter()) {
                let prod = t.mul_const(v, x);
                r = t.sub(r, prod)
            }
            let sq = t.square(r);
            let term = match self.family {
                Family::Gaussian => t.mul_const(sq, -0.5),
                Family::Student => {
                    let a = t.mul_const(sq, 0.25);
                    let b = t.add_const(a, 1.);
                    let c = t.ln(b);
                    t.mul_const(c, -2.5)
                }
            };
            ll = t.add(ll, term);
        }
        Ok(ll)
    }
    fn log_prob_grad(&self, _: &mut Tape, q: &[f64], g: &mut [f64]) -> Result<f64> {
        if g.is_empty() {
            return Err(err("empty gradient"));
        }
        Ok(self.evaluate(q, 1., g)?.0)
    }
    fn log_tempered_grad(
        &self,
        _: &mut Tape,
        q: &[f64],
        phi: f64,
        g: &mut [f64],
    ) -> Result<(f64, f64, f64)> {
        if g.is_empty() {
            return Err(err("empty gradient"));
        }
        self.evaluate(q, phi, g)
    }
    fn log_prior_and_lik(&self, _: &mut Tape, q: &[f64]) -> Result<(f64, f64)> {
        let (_, lp, ll) = self.evaluate(q, 1., &mut [])?;
        Ok((lp, ll))
    }
    fn log_lik_pointwise(&self, q: &[f64], out: &mut [f64]) -> Result<()> {
        if out.len() != self.n_obs() {
            return Err(err("observation count"));
        }
        self.log_lik_block(q, 0, out)
    }
    fn log_lik_block(&self, q: &[f64], start: usize, out: &mut [f64]) -> Result<()> {
        if q.len() != self.dim() || start > self.n_obs() || out.len() > self.n_obs() - start {
            return Err(err("pointwise dimensions"));
        }
        for (i, v) in out.iter_mut().enumerate() {
            let i = i + start;
            let r = self.data.y[i] / self.sigma
                - self
                    .data
                    .x
                    .row(i)
                    .iter()
                    .zip(q)
                    .map(|(x, v)| x * v)
                    .sum::<f64>();
            *v = self.constant / self.n_obs() as f64
                - match self.family {
                    Family::Gaussian => 0.5 * r * r,
                    Family::Student => 2.5 * (0.25 * r * r).ln_1p(),
                };
        }
        Ok(())
    }
    fn sample_prior(&self, rng: &mut Rng, out: &mut [f64]) -> Result<()> {
        if out.len() != self.dim() {
            return Err(err("prior dimension"));
        }
        rng.fill_normal(out);
        Ok(())
    }
    fn to_constrained(&self, q: &[f64]) -> Vec<f64> {
        q.iter().map(|v| v * self.sigma).collect()
    }
}
