//! Special mathematical functions, deterministic PRNG/QMC, dense linear algebra, and thread-pool helpers.

use crate::error::{HmcSmcError, HmcSmcResult};

/// Natural logarithm of $\sqrt{2\pi}$.
pub const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;
/// Natural logarithm of $2\pi$.
pub const LN_2PI: f64 = 1.837_877_066_409_345_3;
/// $\pi$.
pub const PI: f64 = std::f64::consts::PI;

/// SplitMix64 64-bit mixing PRNG / seed expander.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Initializes SplitMix64 with a 64-bit seed.
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances state and returns next `u64`.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Fast deterministic Xoshiro256++ PRNG for MCMC chains and SMC particle clouds.
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    /// Constructs a seeded `Rng` using `SplitMix64` state expansion.
    pub fn new(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed ^ 0x517c_c1b7_2722_0a95);
        let s0 = sm.next_u64();
        let s1 = sm.next_u64();
        let s2 = sm.next_u64();
        let s3 = sm.next_u64();
        let mut out = Self {
            s: [s0, s1, s2, s3],
        };
        if out.s == [0, 0, 0, 0] {
            out.s[0] = 1;
        }
        out
    }

    /// Forks an independent deterministic child stream by index.
    pub fn fork(&self, stream_id: u64) -> Self {
        let mixed =
            self.s[0] ^ self.s[1].rotate_left(17) ^ stream_id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self::new(mixed)
    }

    /// Returns a 64-bit unsigned integer.
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[0].wrapping_add(self.s[3]))
            .rotate_left(23)
            .wrapping_add(self.s[0]);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Returns a uniform `f64` strictly inside `(0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        if u <= 0.0 {
            1e-16
        } else if u >= 1.0 {
            1.0 - 1e-16
        } else {
            u
        }
    }

    /// Returns a standard normal variate via Box-Muller transform.
    pub fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-300);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }

    /// Returns a pair of independent standard normal variates.
    pub fn next_normal_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_f64().max(1e-300);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        (r * theta.cos(), r * theta.sin())
    }

    /// Fills a slice with independent standard normal draws.
    pub fn fill_normal(&mut self, out: &mut [f64]) {
        let mut i = 0;
        while i + 1 < out.len() {
            let (z0, z1) = self.next_normal_pair();
            out[i] = z0;
            out[i + 1] = z1;
            i += 2;
        }
        if i < out.len() {
            out[i] = self.next_normal();
        }
    }

    /// Samples an exact continuous $\text{Gamma}(\alpha, \beta)$ variate (shape $\alpha > 0$, rate $\beta > 0$)
    /// using the Marsaglia & Tsang (2000) rejection method (with Ahrens-Dieter boost for $\alpha < 1$).
    pub fn next_gamma(&mut self, alpha: f64, beta: f64) -> f64 {
        if alpha <= 0.0 || beta <= 0.0 || !alpha.is_finite() || !beta.is_finite() {
            return f64::NAN;
        }
        if alpha < 1.0 {
            let g1 = self.next_gamma(alpha + 1.0, 1.0);
            let u = self.next_f64();
            return (g1 * u.powf(1.0 / alpha)) / beta;
        }
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_normal();
            let v_base = 1.0 + c * x;
            if v_base <= 0.0 {
                continue;
            }
            let v = v_base * v_base * v_base;
            let u = self.next_f64();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return (d * v) / beta;
            }
            if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return (d * v) / beta;
            }
        }
    }
}

/// 1D Halton radical-inverse quasi-random sequence in `(0, 1)` (skipping index 0).
pub fn halton_1d(index: usize, base: usize) -> f64 {
    let mut n = index + 1;
    let mut f = 1.0;
    let mut r = 0.0;
    let b = base.max(2) as f64;
    let base_u = base.max(2);
    while n > 0 {
        f /= b;
        r += f * ((n % base_u) as f64);
        n /= base_u;
    }
    r.clamp(1e-6, 1.0 - 1e-6)
}

/// Numerically stable $\log(1 + e^x)$.
#[inline]
pub fn log1p_exp(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Numerically stable logistic sigmoid $\sigma(x) = 1 / (1 + e^{-x})$.
#[inline]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0 / (1.0 + z)
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

/// Numerically stable log-sum-exp over a slice.
pub fn log_sum_exp(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut m = f64::NEG_INFINITY;
    for &v in vals {
        if v > m {
            m = v;
        }
    }
    if !m.is_finite() {
        return m;
    }
    let mut sum = 0.0;
    for &v in vals {
        sum += (v - m).exp();
    }
    m + sum.ln()
}

/// Numerically stable log-mean-exp over a slice.
pub fn log_mean_exp(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return f64::NEG_INFINITY;
    }
    log_sum_exp(vals) - (vals.len() as f64).ln()
}

/// Lanczos approximation for $\ln \Gamma(x)$ for $x > 0$ (precision $< 10^{-14}$).
pub fn ln_gamma(x: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x <= 0.0 || !x.is_finite() {
        return f64::NAN;
    }
    if x < 0.5 {
        let sin_pi_x = (PI * x).sin();
        if sin_pi_x == 0.0 {
            return f64::INFINITY;
        }
        return PI.ln() - sin_pi_x.abs().ln() - ln_gamma(1.0 - x);
    }
    let z = x - 1.0;
    let mut acc = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        acc += c / (z + i as f64);
    }
    let t = z + 7.5;
    LN_SQRT_2PI + (z + 0.5) * t.ln() - t + acc.ln()
}

/// Digamma function $\psi(x) = \frac{d}{dx} \ln \Gamma(x)$ for $x > 0$.
pub fn digamma(mut x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return f64::NAN;
    }
    let mut result = 0.0;
    if x < 0.5 {
        result -= PI / (PI * x).tan();
        x = 1.0 - x;
        // reflection: psi(1-x) - psi(x) = pi cot(pi x) => psi(x) = psi(1-x) - pi cot(pi x)
        let mut r = 0.0;
        while x < 8.0 {
            r -= 1.0 / x;
            x += 1.0;
        }
        let inv = 1.0 / x;
        let inv2 = inv * inv;
        r += x.ln()
            - 0.5 * inv
            - inv2
                * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0))));
        return r + result;
    }
    while x < 8.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result + x.ln()
        - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0 - inv2 / 132.0))))
}

/// Error function $\operatorname{erf}(x)$ (max error $< 1.5 \times 10^{-7}$ or series/continued fraction $< 10^{-15}$).
pub fn erf(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() {
            f64::NAN
        } else if x > 0.0 {
            1.0
        } else {
            -1.0
        };
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax < 3.5 {
        // Power series for small |x|
        let two_over_sqrt_pi = 2.0 / PI.sqrt();
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        for k in 1..200 {
            term *= -x2 / (k as f64);
            let add = term / ((2 * k + 1) as f64);
            sum += add;
            if add.abs() < 1e-16 * sum.abs() {
                break;
            }
        }
        sign * two_over_sqrt_pi * sum
    } else {
        sign * (1.0 - erfc_large(ax))
    }
}

fn erfc_large(x: f64) -> f64 {
    // Modified Lentz continued fraction for erfc(x), x >= 3.5
    let inv_2x2 = 1.0 / (2.0 * x * x);
    let mut f = 1.0;
    let mut c = 1.0;
    let mut d = 0.0;
    for k in 1..120 {
        let a = (k as f64) * inv_2x2;
        d = 1.0 + a * d;
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        c = 1.0 + a / c;
        if c.abs() < 1e-30 {
            c = 1e-30;
        }
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    (-x * x).exp() / (PI.sqrt() * x * f)
}

/// Complementary error function $\operatorname{erfc}(x) = 1 - \operatorname{erf}(x)$.
#[inline]
pub fn erfc(x: f64) -> f64 {
    if x >= 3.5 {
        erfc_large(x)
    } else if x <= -3.5 {
        2.0 - erfc_large(-x)
    } else {
        1.0 - erf(x)
    }
}

/// Standard normal CDF $\Phi(x)$.
#[inline]
pub fn normal_cdf(x: f64) -> f64 {
    0.5 * erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}

/// Acklam rational approximation + 2 Halley refinements for $\Phi^{-1}(p)$, $p \in (0, 1)$.
pub fn normal_inv_cdf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley refinement steps for machine precision
    for _ in 0..2 {
        let err = normal_cdf(x) - p;
        let pdf = (-0.5 * x * x - LN_SQRT_2PI).exp();
        if pdf > 1e-300 {
            let u = err / pdf;
            x -= u / (1.0 + 0.5 * x * u);
        }
    }
    x
}

/// Computes dense lower-triangular Cholesky factor $L$ ($A = L L^T$) of symmetric PSD matrix `a` (`n x n`).
pub fn cholesky(a: &[f64], n: usize) -> HmcSmcResult<Vec<f64>> {
    if a.len() != n * n {
        return Err(HmcSmcError::DimensionMismatch(format!(
            "cholesky expected {}x{} matrix, got length {}",
            n,
            n,
            a.len()
        )));
    }
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(HmcSmcError::NumericalFailure(format!(
                        "matrix not positive-definite at diagonal {i}: {sum}"
                    )));
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Computes Cholesky factor with adaptive diagonal jitter if near-singular.
pub fn cholesky_with_jitter(a: &[f64], n: usize) -> HmcSmcResult<Vec<f64>> {
    if let Ok(l) = cholesky(a, n) {
        return Ok(l);
    }
    let mut mat = a.to_vec();
    if mat.len() != n * n {
        return Err(HmcSmcError::DimensionMismatch(
            "matrix length mismatch in cholesky_with_jitter".to_string(),
        ));
    }
    // Symmetrize first
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (mat[i * n + j] + mat[j * n + i]);
            mat[i * n + j] = avg;
            mat[j * n + i] = avg;
        }
    }
    let mut jitter = 1e-10;
    for _ in 0..12 {
        let mut trial = mat.clone();
        for i in 0..n {
            trial[i * n + i] += jitter;
        }
        if let Ok(l) = cholesky(&trial, n) {
            return Ok(l);
        }
        jitter *= 10.0;
    }
    Err(HmcSmcError::NumericalFailure(
        "matrix remained non-PSD after adaptive diagonal jitter".to_string(),
    ))
}

/// Solves $L x = b$ where $L$ is lower-triangular (`n x n`).
pub fn cholesky_solve_lower(l: &[f64], b: &[f64], n: usize) -> HmcSmcResult<Vec<f64>> {
    if l.len() != n * n || b.len() != n {
        return Err(HmcSmcError::DimensionMismatch(
            "dimension mismatch in cholesky_solve_lower".to_string(),
        ));
    }
    let mut x = vec![0.0; n];
    for i in 0..n {
        let mut sum = b[i];
        for j in 0..i {
            sum -= l[i * n + j] * x[j];
        }
        let diag = l[i * n + i];
        if diag.abs() < 1e-30 {
            return Err(HmcSmcError::NumericalFailure(
                "zero diagonal in lower-triangular solve".to_string(),
            ));
        }
        x[i] = sum / diag;
    }
    Ok(x)
}

/// Solves $L^T x = b$ where $L$ is lower-triangular (`n x n`).
pub fn cholesky_solve_upper_t(l: &[f64], b: &[f64], n: usize) -> HmcSmcResult<Vec<f64>> {
    if l.len() != n * n || b.len() != n {
        return Err(HmcSmcError::DimensionMismatch(
            "dimension mismatch in cholesky_solve_upper_t".to_string(),
        ));
    }
    let mut x = b.to_vec();
    solve_momentum(l, &mut x)?;
    Ok(x)
}
pub(crate) fn solve_momentum(l: &[f64], x: &mut [f64]) -> HmcSmcResult<()> {
    let n = x.len();
    for i in (0..n).rev() {
        let mut sum = x[i];
        for j in (i + 1)..n {
            sum -= l[j * n + i] * x[j];
        }
        let diag = l[i * n + i];
        if diag.abs() < 1e-30 {
            return Err(HmcSmcError::NumericalFailure(
                "zero diagonal in upper-triangular solve".to_string(),
            ));
        }
        x[i] = sum / diag;
    }
    Ok(())
}

/// Solves $(L L^T) x = b$.
pub fn cholesky_solve(l: &[f64], b: &[f64], n: usize) -> HmcSmcResult<Vec<f64>> {
    let y = cholesky_solve_lower(l, b, n)?;
    cholesky_solve_upper_t(l, &y, n)
}

/// Multiplies lower-triangular $L$ (`n x n`) by vector `z` (`n`): $y = L z$.
pub fn lower_mat_vec(l: &[f64], z: &[f64], n: usize, out: &mut [f64]) {
    for i in 0..n {
        let mut sum = 0.0;
        let row = &l[i * n..i * n + n];
        for j in 0..=i {
            sum += row[j] * z[j];
        }
        out[i] = sum;
    }
}

/// Multiplies symmetric/dense `a` (`n x n`) by vector `x` (`n`): $y = A x$.
pub fn dense_mat_vec(a: &[f64], x: &[f64], n: usize, out: &mut [f64]) {
    for i in 0..n {
        let mut sum = 0.0;
        let row = &a[i * n..i * n + n];
        for j in 0..n {
            sum += row[j] * x[j];
        }
        out[i] = sum;
    }
}

/// Inverts SPD matrix from its lower-triangular Cholesky factor $L$ ($A^{-1} = L^{-T} L^{-1}$).
pub fn cholesky_invert(l: &[f64], n: usize) -> HmcSmcResult<Vec<f64>> {
    let mut linv = vec![0.0; n * n];
    for j in 0..n {
        let diag_j = l[j * n + j];
        if diag_j.abs() < 1e-30 {
            return Err(HmcSmcError::NumericalFailure(
                "singular Cholesky factor during inversion".to_string(),
            ));
        }
        linv[j * n + j] = 1.0 / diag_j;
        for i in (j + 1)..n {
            let mut sum = 0.0;
            for k in j..i {
                sum -= l[i * n + k] * linv[k * n + j];
            }
            linv[i * n + j] = sum / l[i * n + i];
        }
    }
    let mut inv = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in i..n {
                sum += linv[k * n + i] * linv[k * n + j];
            }
            inv[i * n + j] = sum;
            inv[j * n + i] = sum;
        }
    }
    Ok(inv)
}

/// Online Welford accumulator for mean and diagonal/dense sample covariance.
#[derive(Debug, Clone)]
pub struct WelfordCov {
    dim: usize,
    dense: bool,
    count: usize,
    mean: Vec<f64>,
    delta: Vec<f64>,
    m2_diag: Vec<f64>,
    m2_dense: Vec<f64>,
}

impl WelfordCov {
    /// Creates a new Welford accumulator.
    pub fn new(dim: usize, dense: bool) -> Self {
        Self {
            dim,
            dense,
            count: 0,
            mean: vec![0.0; dim],
            delta: vec![0.; dim],
            m2_diag: vec![0.0; dim],
            m2_dense: if dense {
                vec![0.0; dim * dim]
            } else {
                Vec::new()
            },
        }
    }

    /// Resets accumulator state.
    pub fn reset(&mut self) {
        self.count = 0;
        self.mean.fill(0.0);
        self.m2_diag.fill(0.0);
        self.m2_dense.fill(0.0);
    }

    /// Returns number of samples accumulated.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Adds a sample vector `x`.
    pub fn update(&mut self, x: &[f64]) {
        if x.len() != self.dim {
            return;
        }
        self.count += 1;
        let inv_n = 1.0 / (self.count as f64);
        let delta = &mut self.delta;
        for i in 0..self.dim {
            delta[i] = x[i] - self.mean[i];
            self.mean[i] += delta[i] * inv_n;
        }
        if self.dense {
            for i in 0..self.dim {
                let d2_i = x[i] - self.mean[i];
                for (j, &xj) in x.iter().enumerate().take(i + 1) {
                    let v = delta[i] * (xj - self.mean[j]);
                    self.m2_dense[i * self.dim + j] += v;
                    if i != j {
                        self.m2_dense[j * self.dim + i] += v;
                    }
                }
                self.m2_diag[i] += delta[i] * d2_i;
            }
        } else {
            for i in 0..self.dim {
                let d2 = x[i] - self.mean[i];
                self.m2_diag[i] += delta[i] * d2;
            }
        }
    }

    /// Returns Stan-regularized diagonal variance (inverse-metric diagonal).
    pub fn regularized_diag_cov(&self) -> Vec<f64> {
        let n = self.count as f64;
        if self.count < 2 {
            return vec![1.0; self.dim];
        }
        let scale = n / (n + 5.0);
        let floor = 1e-3 * (5.0 / (n + 5.0));
        let denom = n - 1.0;
        let mut out = vec![1.0; self.dim];
        for (i, ov) in out.iter_mut().enumerate().take(self.dim) {
            let v = (self.m2_diag[i] / denom).max(1e-12);
            *ov = (scale * v + floor).max(1e-10);
        }
        out
    }

    /// Returns Stan-regularized dense covariance matrix (`dim x dim`).
    pub fn regularized_dense_cov(&self) -> Vec<f64> {
        let d = self.dim;
        let mut out = vec![0.0; d * d];
        if self.count < 2 || !self.dense {
            for i in 0..d {
                out[i * d + i] = 1.0;
            }
            return out;
        }
        let n = self.count as f64;
        let scale = n / (n + 5.0);
        let floor = 1e-3 * (5.0 / (n + 5.0));
        let denom = n - 1.0;
        for i in 0..d {
            for j in 0..d {
                out[i * d + j] = scale * (self.m2_dense[i * d + j] / denom);
            }
            out[i * d + i] = (out[i * d + i] + floor).max(1e-10);
        }
        out
    }
}

/// Resolves effective worker thread count (`0` -> `available_parallelism()`).
pub fn resolve_threads(requested: usize) -> usize {
    if requested > 0 {
        requested
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1)
    }
}
