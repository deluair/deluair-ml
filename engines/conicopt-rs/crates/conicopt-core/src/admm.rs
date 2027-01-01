use super::*;
pub use num_rational::BigRational as Rational;
use osqp::{Problem, Settings, Status};

pub struct Admm {
    problem: Problem,
    model: Qp,
}

#[derive(Debug)]
pub enum Outcome {
    Optimal {
        x: Vec<f64>,
        y: Vec<f64>,
        objective: f64,
        iterations: u32,
    },
    PrimalInfeasible(Vec<Rational>),
    DualInfeasible(Vec<Rational>),
    UnverifiedRay {
        primal_infeasible: bool,
        ray: Vec<f64>,
    },
    Stopped(String),
}

fn borrow(a: &Csc) -> osqp::CscMatrix<'_> {
    osqp::CscMatrix {
        nrows: a.m,
        ncols: a.n,
        indptr: a.colptr.as_slice().into(),
        indices: a.rowval.as_slice().into(),
        data: a.nzval.as_slice().into(),
    }
}

fn osqp_bounds(lower: &[f64], upper: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    if lower
        .iter()
        .chain(upper)
        .any(|x| x.is_finite() && x.abs() >= 1e26)
    {
        return Err("finite bound exceeds OSQP range".into());
    }
    Ok((
        lower.iter().map(|x| x.max(-1e30)).collect(),
        upper.iter().map(|x| x.min(1e30)).collect(),
    ))
}

impl Admm {
    pub fn new(model: Qp) -> Result<Self> {
        model.validate()?;
        let (lower, upper) = osqp_bounds(&model.lower, &model.upper)?;
        let settings = Settings::default()
            .verbose(false)
            .eps_abs(1e-8)
            .eps_rel(1e-8)
            .eps_prim_inf(1e-8)
            .eps_dual_inf(1e-8)
            .polish(true)
            .max_iter(100_000)
            .warm_start(true);
        let problem = Problem::new(
            borrow(&model.p),
            &model.q,
            borrow(&model.a),
            &lower,
            &upper,
            &settings,
        )
        .map_err(|e| e.to_string())?;
        Ok(Self { problem, model })
    }
    pub fn model(&self) -> &Qp {
        &self.model
    }
    pub fn warm_start(&mut self, x: &[f64], y: &[f64]) -> Result<()> {
        if x.len() != self.model.a.n || y.len() != self.model.a.m || !finite(x) || !finite(y) {
            return Err("invalid warm start".into());
        }
        self.problem.warm_start(x, y);
        Ok(())
    }
    pub fn update_cost(&mut self, q: &[f64]) -> Result<()> {
        if q.len() != self.model.a.n || !finite(q) {
            return Err("invalid cost".into());
        }
        self.problem.update_lin_cost(q);
        self.model.q.copy_from_slice(q);
        Ok(())
    }
    pub fn update_bounds(&mut self, lower: &[f64], upper: &[f64]) -> Result<()> {
        if lower.len() != self.model.a.m
            || upper.len() != self.model.a.m
            || lower
                .iter()
                .zip(upper)
                .any(|(&l, &u)| !(l <= u && l < f64::INFINITY && u > f64::NEG_INFINITY))
        {
            return Err("invalid row bounds".into());
        }
        let (l, u) = osqp_bounds(lower, upper)?;
        self.problem.update_bounds(&l, &u);
        self.model.lower.copy_from_slice(lower);
        self.model.upper.copy_from_slice(upper);
        Ok(())
    }
    pub fn solve(&mut self) -> Outcome {
        let result = self.problem.solve();
        let iterations = result.iter();
        let (primal, ray) = match &result {
            Status::Solved(s) => {
                if !finite(s.x())
                    || !finite(s.y())
                    || !finite(&[s.obj_val(), s.pri_res(), s.dua_res()])
                {
                    return Outcome::Stopped("nonfinite OSQP solution".into());
                }
                return Outcome::Optimal {
                    x: s.x().to_vec(),
                    y: s.y().to_vec(),
                    objective: s.obj_val(),
                    iterations,
                };
            }
            Status::PrimalInfeasible(c) | Status::PrimalInfeasibleInaccurate(c) => {
                (true, c.delta_y())
            }
            Status::DualInfeasible(c) | Status::DualInfeasibleInaccurate(c) => (false, c.delta_x()),
            Status::SolvedInaccurate(s)
            | Status::MaxIterationsReached(s)
            | Status::TimeLimitReached(s) => {
                let reason = match result {
                    Status::SolvedInaccurate(_) => "inaccurate",
                    Status::MaxIterationsReached(_) => "iteration limit",
                    _ => "time limit",
                };
                return Outcome::Stopped(format!(
                    "{reason} after {iterations} iterations, primal {}, dual {}",
                    s.pri_res(),
                    s.dua_res()
                ));
            }
            _ => return Outcome::Stopped("OSQP failure or nonconvex model".into()),
        };
        match certificate::recover(&self.model, primal, ray) {
            Some(v) if primal => Outcome::PrimalInfeasible(v),
            Some(v) => Outcome::DualInfeasible(v),
            None => Outcome::UnverifiedRay {
                primal_infeasible: primal,
                ray: ray.to_vec(),
            },
        }
    }
}

/// Specialized scaled ADMM iteration for diagonal P and identity A, rho = 1.
/// inv = 1/(diag(P)+1), c = -q. All slices must have equal length.
pub fn box_iterations(
    inv: &[f64],
    c: &[f64],
    lower: &[f64],
    upper: &[f64],
    z: &mut [f64],
    dual: &mut [f64],
    steps: usize,
) {
    let n = z.len();
    assert!(
        inv.len() == n && c.len() == n && lower.len() == n && upper.len() == n && dual.len() == n
    );
    // Independent blocks reuse their inputs in L1 across iterations.
    for base in (0..n).step_by(256) {
        let end = (base + 256).min(n);
        #[cfg(target_arch = "aarch64")]
        let split = base + (end - base) / 8 * 8;
        #[cfg(not(target_arch = "aarch64"))]
        let split = base;
        for step in (0..steps).step_by(2) {
            let count = (steps - step).min(2);
            #[cfg(target_arch = "aarch64")]
            for i in (base..split).step_by(8) {
                use std::arch::aarch64::*;
                // AArch64 NEON processes two doubles per vector. The length
                // check and rounded split keep all four vectors in bounds.
                unsafe {
                    for j in [i, i + 2, i + 4, i + 6] {
                        let mut y = vld1q_f64(dual.as_ptr().add(j));
                        let mut p = vld1q_f64(z.as_ptr().add(j));
                        let c = vld1q_f64(c.as_ptr().add(j));
                        let inv = vld1q_f64(inv.as_ptr().add(j));
                        let lo = vld1q_f64(lower.as_ptr().add(j));
                        let hi = vld1q_f64(upper.as_ptr().add(j));
                        for _ in 0..count {
                            let b = vaddq_f64(vsubq_f64(p, y), c);
                            let w = vaddq_f64(vmulq_f64(b, inv), y);
                            p = vminnmq_f64(vmaxnmq_f64(w, lo), hi);
                            y = vsubq_f64(w, p);
                        }
                        vst1q_f64(z.as_mut_ptr().add(j), p);
                        vst1q_f64(dual.as_mut_ptr().add(j), y);
                    }
                }
            }
            for _ in 0..count {
                for i in split..end {
                    let w = (z[i] - dual[i] + c[i]) * inv[i] + dual[i];
                    z[i] = w.max(lower[i]).min(upper[i]);
                    dual[i] = w - z[i];
                }
            }
        }
    }
}

/// Batched projection onto sum(z)=0, |z|<=cap for each observation.
/// Solves min ||z-r||² with scaled ADMM (rho=1). Lanes hold independent dates.
pub struct NeutralProjection {
    series: usize,
    dates: usize,
    cap: f64,
    cost: Vec<[f64; LANES]>,
    state: Vec<[f64; LANES]>,
    dual: Vec<[f64; LANES]>,
}

const LANES: usize = 16;

impl NeutralProjection {
    pub fn new(returns: &[f64], series: usize, cap: f64) -> Result<Self> {
        if series == 0
            || returns.is_empty()
            || !returns.len().is_multiple_of(series)
            || !cap.is_finite()
            || cap <= 0.
            || returns
                .iter()
                .any(|v| !v.is_finite() || v.abs() > f64::MAX / (8. * series as f64))
        {
            return Err("invalid projection dimensions, scale or cap".into());
        }
        let dates = returns.len() / series;
        let size = dates.div_ceil(LANES) * series;
        let mut cost = vec![[0.; LANES]; size];
        for (t, row) in returns.chunks_exact(series).enumerate() {
            for (i, &v) in row.iter().enumerate() {
                cost[t / LANES * series + i][t % LANES] = 2. * v;
            }
        }
        Ok(Self {
            series,
            dates,
            cap,
            cost,
            state: vec![[0.; LANES]; size],
            dual: vec![[0.; LANES]; size],
        })
    }

    pub fn reset(&mut self) {
        self.state.fill([0.; LANES]);
        self.dual.fill([0.; LANES]);
    }

    /// Continue from the current projected and scaled dual vectors.
    pub fn iterate(&mut self, steps: usize, threads: std::num::NonZeroUsize) {
        let n = self.series;
        let cap = self.cap;
        let block = (self.cost.len() / n).div_ceil(threads.get()) * n;
        std::thread::scope(|scope| {
            for ((c, z), y) in self
                .cost
                .chunks(block)
                .zip(self.state.chunks_mut(block))
                .zip(self.dual.chunks_mut(block))
            {
                scope.spawn(move || {
                    for ((cost, state), dual) in c
                        .chunks_exact(n)
                        .zip(z.chunks_exact_mut(n))
                        .zip(y.chunks_exact_mut(n))
                    {
                        if steps == 0 {
                            continue;
                        }
                        let inv = 1. / n as f64;
                        let mut mean = [0.; LANES];
                        for ((r, w), y) in cost.iter().zip(&mut *state).zip(&*dual) {
                            for j in 0..LANES {
                                let b = (w[j] - y[j] + r[j]) * (1. / 3.);
                                mean[j] += b;
                                w[j] = b + y[j];
                            }
                        }
                        mean = neutral_sweeps(cost, state, mean, cap, steps - 1);
                        for (w, y) in state.iter_mut().zip(dual) {
                            for j in 0..LANES {
                                let v = w[j] - mean[j] * inv;
                                w[j] = v.max(-cap).min(cap);
                                y[j] = v - w[j];
                            }
                        }
                    }
                });
            }
        });
    }

    /// Copy projected and scaled dual values into date-major order.
    pub fn solution(&self) -> (Vec<f64>, Vec<f64>) {
        let unpack = |blocks: &[[f64; LANES]]| {
            let mut v = Vec::with_capacity(self.dates * self.series);
            for t in 0..self.dates {
                let base = t / LANES * self.series;
                v.extend(
                    blocks[base..base + self.series]
                        .iter()
                        .map(|a| a[t % LANES]),
                );
            }
            v
        };
        (unpack(&self.state), unpack(&self.dual))
    }
}

#[inline(never)]
fn neutral_sweeps(
    cost: &[[f64; LANES]],
    state: &mut [[f64; LANES]],
    mut mean: [f64; LANES],
    cap: f64,
    steps: usize,
) -> [f64; LANES] {
    let inv = 1. / cost.len() as f64;
    // Center the previous sweep while loading the next.
    // Until the final projection, w stores b + scaled dual.
    for _ in 0..steps {
        for m in &mut mean {
            *m *= inv;
        }
        let mut sum = [0.; LANES];
        for (r, w) in cost.iter().zip(&mut *state) {
            for j in 0..LANES {
                let v = w[j] - mean[j];
                let p = v.max(-cap).min(cap);
                let d = v - p;
                let b = (p - d + r[j]) * (1. / 3.);
                sum[j] += b;
                w[j] = b + d;
            }
        }
        mean = sum;
    }

    mean
}
