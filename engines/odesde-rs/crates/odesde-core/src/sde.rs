//! Fixed-step Itô integration with independent, reproducible path streams.
//! State and noise dimensions are compile-time constants. Choose dimensions that
//! fit the worker stack, especially for the dense implicit Jacobian.

use std::array::from_fn;
use std::f64::consts::{SQRT_2, TAU};

pub trait Ito<const N: usize, const M: usize>: Sync {
    fn drift(&self, t: f64, y: &[f64; N]) -> [f64; N];
    /// One state vector per independent Brownian driver.
    fn diffusion(&self, t: f64, y: &[f64; N]) -> [[f64; N]; M];
    /// Enable only when all diffusion vector fields commute.
    fn commutative(&self) -> bool {
        M == 1
    }
    /// Directional derivative of each field along v. Override for analytic derivatives.
    fn directional(&self, t: f64, y: &[f64; N], v: &[f64; N]) -> [[f64; N]; M] {
        let size = v.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        if size == 0.0 {
            return [[0.; N]; M];
        }
        let eps = f64::EPSILON.cbrt() * y.iter().fold(1.0_f64, |a, b| a.max(b.abs())) / size;
        let plus = self.diffusion(t, &from_fn(|i| y[i] + eps * v[i]));
        let minus = self.diffusion(t, &from_fn(|i| y[i] - eps * v[i]));
        from_fn(|j| from_fn(|i| (plus[j][i] - minus[j][i]) / (2. * eps)))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Milstein,
    /// Backward Euler drift with explicit Milstein diffusion correction.
    DriftImplicitMilstein,
    /// Rößler strong order 1.5, one Brownian driver.
    Sriw1,
}

#[derive(Debug, Clone, Copy)]
pub struct Config {
    pub method: Method,
    pub t0: f64,
    pub h: f64,
    pub steps: usize,
    pub paths: usize,
    pub threads: usize,
    pub seed: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidConfig,
    NonFinite { path: usize, step: usize },
    NewtonFailure { path: usize, step: usize },
}

// SplitMix64 with path-specific scrambling before stream initialization.
struct Noise(u64, Option<f64>);
impl Noise {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        ((mix(self.0) >> 12) as f64 + 0.5) * (1. / 4503599627370496.)
    }
    fn normal(&mut self) -> f64 {
        if let Some(z) = self.1.take() {
            return z;
        }
        let r = (-2. * self.uniform().ln()).sqrt();
        let (s, c) = (TAU * self.uniform()).sin_cos();
        self.1 = Some(r * s);
        r * c
    }
}
pub(crate) fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

// I_ij = integral (W_i(s)-W_i(t)) dW_j(s). The antisymmetric part is
// the Kloeden-Platen-Wright expansion. Its mean square tail is O(h^2/modes).
fn iterated<const M: usize>(dw: [f64; M], h: f64, modes: usize, rng: &mut Noise) -> [[f64; M]; M] {
    let mut integrals =
        from_fn(|i| from_fn(|j| 0.5 * (dw[i] * dw[j] - if i == j { h } else { 0. })));
    let scale = SQRT_2 / h.sqrt();
    for k in 1..=modes {
        let x: [f64; M] = from_fn(|_| rng.normal());
        let z: [f64; M] = from_fn(|i| rng.normal() + scale * dw[i]);
        let factor = h / (TAU * k as f64);
        for i in 0..M {
            for j in 0..i {
                let area = factor * (x[i] * z[j] - x[j] * z[i]);
                integrals[i][j] += area;
                integrals[j][i] -= area;
            }
        }
    }
    integrals
}

fn sriw1<const N: usize, const M: usize>(
    model: &impl Ito<N, M>,
    y: [f64; N],
    t: f64,
    h: f64,
    w: f64,
    z: f64,
) -> [f64; N] {
    let root = h.sqrt();
    let i10 = (w + z / 3_f64.sqrt()) * 0.5;
    let i11 = (w * w - h) / (2. * root);
    let i111 = w * (w * w - 3. * h) / (6. * h);
    let a = model.drift(t, &y);
    let g = model.diffusion(t, &y)[0];
    let stage = |time, point: [f64; N]| model.diffusion(t + time * h, &point)[0];
    let b = stage(
        0.25,
        from_fn(|i| y[i] + 0.25 * h * a[i] + 0.5 * root * g[i]),
    );
    let c = stage(1., from_fn(|i| y[i] + h * a[i] - root * g[i]));
    let d = stage(
        0.25,
        from_fn(|i| y[i] + 0.25 * h * a[i] + root * (-5. * g[i] + 3. * b[i] + 0.5 * c[i])),
    );
    let a2 = model.drift(
        t + 0.75 * h,
        &from_fn(|i| y[i] + 0.75 * h * a[i] + 1.5 * i10 * g[i]),
    );
    from_fn(|i| {
        let db = b[i] - g[i];
        let dc = c[i] - g[i];
        let dd = d[i] - g[i];
        y[i] + w * g[i]
            + (h * (a[i] + 2. * a2[i])
                + (w - i10) * (4. * db + 2. * dc)
                + i11 * (4. * db - dc)
                + i111 * (5. * db - 2. * dc + 3. * dd))
                / 3.
    })
}

// Solve x - h a(t,x) = rhs via pivoted Newton corrections.
fn backward<const N: usize, const M: usize>(
    model: &impl Ito<N, M>,
    rhs: [f64; N],
    t: f64,
    h: f64,
) -> Option<[f64; N]> {
    let mut x = rhs;
    for _ in 0..16 {
        let a = model.drift(t, &x);
        let mut r: [f64; N] = from_fn(|i| rhs[i] - x[i] + h * a[i]);
        if (0..N).all(|i| {
            r[i].abs() <= 1e-12 * (1. + rhs[i].abs()) + 1e-12 * x[i].abs() && r[i].is_finite()
        }) {
            return Some(x);
        }
        let mut mat = [[0.; N]; N];
        for j in 0..N {
            let mut p = x;
            p[j] += f64::EPSILON.sqrt() * x[j].abs().max(1.);
            let ap = model.drift(t, &p);
            for i in 0..N {
                mat[i][j] = f64::from(i == j) - h * (ap[i] - a[i]) / (p[j] - x[j]);
            }
        }
        for k in 0..N {
            let pivot = (k..N).max_by(|&i, &j| mat[i][k].abs().total_cmp(&mat[j][k].abs()))?;
            mat.swap(k, pivot);
            r.swap(k, pivot);
            if mat[k][k] == 0. || !mat[k][k].is_finite() {
                return None;
            }
            let (top, bottom) = mat.split_at_mut(k + 1);
            let pivot = &top[k];
            let rhs = r[k];
            for (row, ri) in bottom.iter_mut().zip(&mut r[k + 1..]) {
                let m = row[k] / pivot[k];
                for (value, entry) in row[k + 1..].iter_mut().zip(&pivot[k + 1..]) {
                    *value -= m * entry;
                }
                *ri -= m * rhs;
            }
        }
        for i in (0..N).rev() {
            r[i] = (r[i] - (i + 1..N).map(|j| mat[i][j] * r[j]).sum::<f64>()) / mat[i][i];
            x[i] += r[i];
        }
        if !x.iter().all(|v| v.is_finite()) {
            return None;
        }
    }
    None
}

fn simulate<const N: usize, const M: usize>(
    model: &impl Ito<N, M>,
    mut y: [f64; N],
    cfg: Config,
    path: usize,
) -> Result<[f64; N], Error> {
    let mut rng = Noise(mix(cfg.seed.wrapping_add(path as u64)), None);
    let h = cfg.h;
    let root = h.sqrt();
    let modes = if M == 1 || model.commutative() {
        0
    } else {
        cfg.steps
    };
    for step in 0..cfg.steps {
        let t = cfg.t0 + h * step as f64;
        let next = cfg.t0 + h * (step + 1) as f64;
        if next <= t {
            return Err(Error::InvalidConfig);
        }
        let dw: [f64; M] = from_fn(|_| root * rng.normal());
        y = if cfg.method == Method::Sriw1 {
            sriw1(model, y, t, h, dw[0], root * rng.normal())
        } else {
            let ii = iterated(dw, h, modes, &mut rng);
            let g = model.diffusion(t, &y);
            let mut rhs = y;
            for j in 0..M {
                let dg = model.directional(t, &y, &g[j]);
                for (i, value) in rhs.iter_mut().enumerate() {
                    *value += g[j][i] * dw[j] + (0..M).map(|k| dg[k][i] * ii[j][k]).sum::<f64>();
                }
            }
            if cfg.method == Method::DriftImplicitMilstein {
                backward(model, rhs, next, h).ok_or(Error::NewtonFailure { path, step })?
            } else {
                let drift = model.drift(t, &y);
                from_fn(|i| rhs[i] + h * drift[i])
            }
        };
        if !y.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite { path, step });
        }
    }
    Ok(y)
}

/// Terminal states in path order. Each path uses seed + path index before
/// scrambling. Use disjoint seed ranges for separate batches. For noncommuting
/// fields the Fourier mode count equals steps, giving quadratic work per path.
pub fn ensemble<const N: usize, const M: usize>(
    model: &impl Ito<N, M>,
    initial: [f64; N],
    cfg: Config,
) -> Result<Vec<[f64; N]>, Error> {
    let end = cfg.t0 + cfg.h * cfg.steps as f64;
    if N == 0
        || M == 0
        || cfg.paths == 0
        || cfg.threads == 0
        || cfg.steps == 0
        || cfg.h <= 0.
        || !end.is_finite()
        || cfg.t0 + cfg.h == cfg.t0
        || end - cfg.h == end
        || !initial.iter().all(|v| v.is_finite())
        || (cfg.method == Method::Sriw1 && M != 1)
    {
        return Err(Error::InvalidConfig);
    }
    let mut out = vec![[0.; N]; cfg.paths];
    let workers = cfg
        .threads
        .min(std::thread::available_parallelism().map_or(1, usize::from));
    let chunk = cfg.paths.div_ceil(workers);
    let fill = |first: usize, values: &mut [[f64; N]]| -> Result<(), Error> {
        for (i, v) in values.iter_mut().enumerate() {
            *v = simulate(model, initial, cfg, first + i)?
        }
        Ok(())
    };
    if chunk == cfg.paths {
        fill(0, &mut out)?
    } else {
        std::thread::scope(|s| {
            let jobs: Vec<_> = out
                .chunks_mut(chunk)
                .enumerate()
                .map(|(i, values)| s.spawn(move || fill(i * chunk, values)))
                .collect();
            for job in jobs {
                job.join().unwrap()?
            }
            Ok(())
        })?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Gbm;
    impl Ito<2, 1> for Gbm {
        fn drift(&self, _: f64, y: &[f64; 2]) -> [f64; 2] {
            [0.25 * y[0], 0.]
        }
        fn diffusion(&self, _: f64, y: &[f64; 2]) -> [[f64; 2]; 1] {
            [[0.5 * y[0], 1.]]
        }
    }
    fn config(method: Method, steps: usize) -> Config {
        Config {
            method,
            t0: 0.,
            h: 1. / steps as f64,
            steps,
            paths: 4096,
            threads: 2,
            seed: 42,
        }
    }
    #[test]
    fn strong_convergence_against_exact_same_path_gbm() {
        for (method, order) in [
            (Method::Milstein, 1.),
            (Method::DriftImplicitMilstein, 1.),
            (Method::Sriw1, 1.5),
        ] {
            let rms = |steps| {
                let paths = ensemble(&Gbm, [1., 0.], config(method, steps)).unwrap();
                (paths
                    .iter()
                    .map(|[x, w]| (x - (0.125 + 0.5 * w).exp()).powi(2))
                    .sum::<f64>()
                    / paths.len() as f64)
                    .sqrt()
            };
            let rate = (rms(8) / rms(64)).log(8.);
            assert!((rate - order).abs() < 0.2, "{method:?} rate {rate}");
        }
    }
    struct Integral;
    impl Ito<2, 2> for Integral {
        fn drift(&self, _: f64, _: &[f64; 2]) -> [f64; 2] {
            [0., 0.]
        }
        fn diffusion(&self, _: f64, y: &[f64; 2]) -> [[f64; 2]; 2] {
            [[1., 0.], [0., y[0]]]
        }
    }
    #[test]
    fn noncommuting_ito_integral() {
        let mut cfg = config(Method::Milstein, 4);
        cfg.paths = 16384;
        let paths = ensemble(&Integral, [0., 0.], cfg).unwrap();
        // Ito isometry gives E[(integral W1 dW2)^2] = integral t dt.
        let m2 = paths.iter().map(|y| y[1] * y[1]).sum::<f64>() / paths.len() as f64;
        assert!((m2 - 0.5).abs() < 0.04, "{m2}");
        cfg.threads = 1;
        cfg.paths = 93;
        assert_eq!(ensemble(&Integral, [0., 0.], cfg).unwrap(), paths[..93]);
        cfg.method = Method::Sriw1;
        assert_eq!(
            ensemble(&Integral, [0., 0.], cfg),
            Err(Error::InvalidConfig)
        );
    }
    #[test]
    fn stiff_drift_is_damped() {
        struct Decay;
        impl Ito<1, 1> for Decay {
            fn drift(&self, _: f64, y: &[f64; 1]) -> [f64; 1] {
                [-1000. * y[0]]
            }
            fn diffusion(&self, _: f64, _: &[f64; 1]) -> [[f64; 1]; 1] {
                [[0.]]
            }
        }
        let mut cfg = config(Method::DriftImplicitMilstein, 1);
        cfg.paths = 1;
        let x = ensemble(&Decay, [1.], cfg).unwrap()[0][0];
        assert!((x - 1. / 1001.).abs() < 1e-14);
    }
}
