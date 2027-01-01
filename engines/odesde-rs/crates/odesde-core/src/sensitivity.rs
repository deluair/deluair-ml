use super::{solve, Error, Options, Solution, System};
use std::cell::RefCell;

/// Parameter Jacobian in row-major order, evaluated at the nominal parameters.
pub trait Parametric: System {
    fn parameters(&self) -> usize;
    fn partials(&self, t: f64, y: &[f64], out: &mut [f64]);
}
/// Integrate the augmented ODE [y, vec(dy/dp)] with row-major sensitivities.
pub fn forward(
    model: &impl Parametric,
    t: f64,
    end: f64,
    y: &[f64],
    initial: &[f64],
    o: Options,
) -> Result<Solution, Error> {
    let n = y.len();
    let p = model.parameters();
    if p == 0 || n.checked_mul(p) != Some(initial.len()) {
        return Err(Error::InvalidInput);
    }
    let mut state = y.to_vec();
    state.extend_from_slice(initial);
    let buf = RefCell::new(vec![0.; n * n + 3 * n]);
    solve(
        &|t: f64, state: &[f64], out: &mut [f64]| {
            let mut buf = buf.borrow_mut();
            let (j, w) = buf.split_at_mut(n * n);
            let (x, s) = state.split_at(n);
            let (f, ds) = out.split_at_mut(n);
            model.rhs(t, x, f);
            model.jacobian(t, x, j, w);
            model.partials(t, x, ds);
            for i in 0..n {
                for k in 0..n {
                    for l in 0..p {
                        ds[i * p + l] += j[i * n + k] * s[k * p + l]
                    }
                }
            }
        },
        t,
        end,
        &state,
        o,
    )
}
/// Continuous adjoint for a terminal objective. Returns [dL/dy0, dL/dp]
/// for fixed initial state and no explicit parameter dependence of L.
pub fn adjoint(
    model: &impl Parametric,
    path: &Solution,
    terminal: &[f64],
    o: Options,
) -> Result<Vec<f64>, Error> {
    let n = path.n;
    let p = model.parameters();
    if terminal.len() != n || p == 0 {
        return Err(Error::InvalidInput);
    }
    let mut state = terminal.to_vec();
    state.resize(n + p, 0.);
    let end = *path.times.last().unwrap();
    let t0 = path.times[0];
    let system = Reverse {
        model,
        path,
        end,
        t0,
        p,
        buffer: RefCell::new(vec![0.; n * n + n * p + 4 * n]),
    };
    let rev = solve(&system, 0., end - t0, &state, o)?;
    Ok(rev.last().to_vec())
}

struct Reverse<'a, T> {
    model: &'a T,
    path: &'a Solution,
    end: f64,
    t0: f64,
    p: usize,
    buffer: RefCell<Vec<f64>>,
}

impl<T: Parametric> Reverse<'_, T> {
    fn matrices(&self, s: f64, apply: impl FnOnce(&[f64], &[f64])) {
        let t = (self.end - s).clamp(self.t0, self.end);
        let n = self.path.n;
        let mut buf = self.buffer.borrow_mut();
        let (x, w) = buf.split_at_mut(n);
        let (j, w) = w.split_at_mut(n * n);
        let (b, w) = w.split_at_mut(n * self.p);
        self.path.at(t, x).unwrap();
        self.model.jacobian(t, x, j, w);
        self.model.partials(t, x, b);
        apply(j, b);
    }
}
impl<T: Parametric> System for Reverse<'_, T> {
    fn rhs(&self, s: f64, state: &[f64], out: &mut [f64]) {
        let n = self.path.n;
        out.fill(0.);
        self.matrices(s, |j, b| {
            for i in 0..n {
                for k in 0..n {
                    out[k] += j[i * n + k] * state[i];
                }
                for k in 0..self.p {
                    out[n + k] += b[i * self.p + k] * state[i];
                }
            }
        });
    }
    fn jacobian(&self, s: f64, state: &[f64], out: &mut [f64], _: &mut [f64]) {
        let n = self.path.n;
        let dim = state.len();
        out.fill(0.);
        self.matrices(s, |j, b| {
            for i in 0..n {
                for k in 0..n {
                    out[k * dim + i] = j[i * n + k];
                }
                for k in 0..self.p {
                    out[(n + k) * dim + i] = b[i * self.p + k];
                }
            }
        });
    }
}
