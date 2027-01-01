//! Deterministic PRNG, QMC Halton sequences, special math functions, and dense linear algebra.

use crate::error::{NutsError, Result};
use std::f64::consts::{LN_2, PI, SQRT_2};

const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
const LOG_SQRT_2PI: f64 = 0.918_938_533_204_672_7;

/// Deterministic PRNG using `Xoshiro256++` seeded via `SplitMix64`.
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Rng {
    /// Creates a new deterministic PRNG from a 64-bit seed.
    pub fn from_seed(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut next_sm = || {
            z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^ (x >> 31)
        };
        let mut s = [next_sm(), next_sm(), next_sm(), next_sm()];
        if s == [0, 0, 0, 0] {
            s[0] = 1;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Generates the next uniform `u64`.
    #[inline]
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

    /// Generates a uniform float in `(0, 1)`.
    #[inline]
    pub fn uniform01(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        if u <= 0.0 {
            1e-16
        } else if u >= 1.0 {
            1.0 - 1e-16
        } else {
            u
        }
    }

    /// Generates a standard normal `N(0, 1)` variate via Box-Muller transform.
    #[inline]
    pub fn normal01(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.uniform01();
        let u2 = self.uniform01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Generates an index in `0..n` uniformly.
    #[inline]
    pub fn gen_index(&mut self, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        (self.next_u64() % (n as u64)) as usize
    }
}

/// Computes the 1D Halton quasi-random point in `(0, 1)` for 1-based `index` and `base >= 2`.
#[inline]
pub fn halton(mut index: u64, base: u64) -> f64 {
    let b = base.max(2) as f64;
    let mut f = 1.0;
    let mut r = 0.0;
    while index > 0 {
        f /= b;
        r += f * ((index % base.max(2)) as f64);
        index /= base.max(2);
    }
    r
}

/// Log-Gamma function `ln(Gamma(x))` for `x > 0` using Lanczos approximation (`g = 7, n = 9`).
#[inline]
pub fn lgamma(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NAN;
    }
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
    if x < 0.5 {
        let s = (PI * x).sin();
        if s <= 0.0 {
            return f64::INFINITY;
        }
        return PI.ln() - s.ln() - lgamma(1.0 - x);
    }
    let z = x - 1.0;
    let mut acc = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        acc += c / (z + i as f64);
    }
    let t = z + 7.5;
    LOG_SQRT_2PI + (z + 0.5) * t.ln() - t + acc.ln()
}

/// Digamma function `psi(x) = d/dx ln(Gamma(x))` for `x > 0`.
#[inline]
pub fn digamma(mut x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NAN;
    }
    let mut result = 0.0;
    if x < 0.5 {
        result -= PI / (PI * x).tan();
        x = 1.0 - x;
    }
    while x < 16.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result + x.ln()
        - 0.5 * inv
        - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0))))
}

/// Complementary error function `erfc(x)` accurate to ~1e-15 across all real `x`.
#[inline]
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x > 27.0 {
        return 0.0;
    }
    if x < 1.25 {
        return 1.0 - erf_small(x);
    }
    // Rational Chebyshev / continued fraction for erfc(x), x >= 1.25
    // Lentz continued fraction for erfc(x) = exp(-x^2) / (sqrt(pi) * (x + 1/2 / (x + 1 / (x + 3/2 / ...))))
    let mut b = x;
    let mut c = b;
    let mut d = 0.0;
    let mut cf = b;
    for i in 1..120 {
        let a = 0.5 * (i as f64);
        // Modify Lentz for x + a_1/(x + a_2/(x + ...))
        d = b + a * d;
        if d.abs() < 1e-300 {
            d = 1e-300;
        }
        c = b + a / c;
        if c.abs() < 1e-300 {
            c = 1e-300;
        }
        d = 1.0 / d;
        let delta = c * d;
        cf *= delta;
        b = x;
        if (delta - 1.0).abs() < 1e-15 {
            break;
        }
    }
    (-x * x).exp() / (PI.sqrt() * cf)
}

#[inline]
fn erf_small(x: f64) -> f64 {
    // Power series for erf(x), |x| < 1.25: 2/sqrt(pi) * sum (-1)^n x^(2n+1)/(n! (2n+1))
    let x2 = x * x;
    let mut term = x;
    let mut sum = term;
    for n in 1..30 {
        term *= -x2 / (n as f64);
        let contrib = term / ((2 * n + 1) as f64);
        sum += contrib;
        if contrib.abs() < 1e-16 * sum.abs() {
            break;
        }
    }
    (2.0 / PI.sqrt()) * sum
}

/// Standard normal PDF `phi(x)`.
#[inline]
pub fn normal_pdf(x: f64) -> f64 {
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Log standard normal PDF `ln(phi(x))`.
#[inline]
pub fn log_normal_pdf(x: f64) -> f64 {
    -LOG_SQRT_2PI - 0.5 * x * x
}

/// Standard normal CDF `Phi(x)`.
#[inline]
pub fn normal_cdf(x: f64) -> f64 {
    0.5 * erfc(-x / SQRT_2)
}

/// Numerically stable `ln(Phi(x))` avoiding underflow for large negative `x`.
#[inline]
pub fn log_normal_cdf(x: f64) -> f64 {
    if x > 0.0 {
        let q = 0.5 * erfc(x / SQRT_2);
        (-q).ln_1p()
    } else if x > -15.0 {
        (0.5 * erfc(-x / SQRT_2)).ln()
    } else {
        // Asymptotic expansion: ln(Phi(x)) = -0.5*x^2 - ln(-x) - 0.5*ln(2*pi) + ln(1 - 1/x^2 + 3/x^4 - 15/x^6 + ...)
        let inv = 1.0 / x;
        let inv2 = inv * inv;
        let series = 1.0 - inv2 * (1.0 - inv2 * (3.0 - inv2 * 15.0));
        -0.5 * x * x - (-x).ln() - LOG_SQRT_2PI + series.max(1e-12).ln()
    }
}

/// Inverse standard normal CDF `Phi^{-1}(p)` using Acklam's approximation + symmetric Halley refinement (~1e-15 accuracy).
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
        2.506_628_277_459_239,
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
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];

    let p_low = 0.024_25;
    let p_high = 1.0 - p_low;

    let mut z = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Symmetric Halley refinement in the smaller tail
    let pdf = normal_pdf(z);
    if pdf > 0.0 {
        let err = if p <= 0.5 {
            0.5 * erfc(-z / SQRT_2) - p
        } else {
            (1.0 - p) - 0.5 * erfc(z / SQRT_2)
        };
        let u = err / pdf;
        z -= u / (1.0 + 0.5 * z * u);
    }
    z
}

/// Logistic sigmoid `1 / (1 + exp(-x))`.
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

/// Numerically stable `ln(1 + exp(x))`.
#[inline]
pub fn log1p_exp(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Numerically stable `ln(sigmoid(x)) = -ln(1 + exp(-x))`.
#[inline]
pub fn log_sigmoid(x: f64) -> f64 {
    -log1p_exp(-x)
}

/// Numerically stable `ln(1 - exp(x))` for `x < 0`.
#[inline]
pub fn log1m_exp(x: f64) -> f64 {
    if x >= 0.0 {
        f64::NEG_INFINITY
    } else if x > -LN_2 {
        (-x.exp_m1()).ln()
    } else {
        (-x.exp()).ln_1p()
    }
}

/// Numerically stable `log_sum_exp` over a slice.
pub fn log_sum_exp(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NEG_INFINITY;
    }
    let m = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    let sum: f64 = xs.iter().map(|&x| (x - m).exp()).sum();
    m + sum.ln()
}

/// Dot product of two slices of equal length.
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Computes lower-triangular Cholesky factor `L` (`L L^T = A`) for an `n x n` SPD matrix.
pub fn cholesky(a: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != n * n {
        return Err(NutsError::DimensionMismatch(format!(
            "expected {}x{} matrix, got {} elements",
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
                    return Err(NutsError::NumericalError(format!(
                        "matrix is not positive definite at pivot {i} (val={sum})"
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

/// Solves `L y = b` for lower-triangular `L`.
pub fn solve_lower(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for j in 0..i {
            s -= l[i * n + j] * y[j];
        }
        y[i] = s / l[i * n + i];
    }
    y
}

/// Solves `L^T x = y` for lower-triangular `L`.
pub fn solve_lower_t(l: &[f64], y: &[f64], n: usize) -> Vec<f64> {
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for j in (i + 1)..n {
            s -= l[j * n + i] * x[j];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

/// Solves `A x = b` given lower-triangular Cholesky factor `L` (`A = L L^T`).
pub fn cholesky_solve(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let y = solve_lower(l, b, n);
    solve_lower_t(l, &y, n)
}

/// Computes `y = L x` for lower-triangular `L`.
pub fn mul_lower(l: &[f64], x: &[f64], n: usize) -> Vec<f64> {
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..=i {
            s += l[i * n + j] * x[j];
        }
        y[i] = s;
    }
    y
}

/// Computes `A^{-1}` from lower-triangular Cholesky factor `L`.
pub fn invert_spd_from_chol(l: &[f64], n: usize) -> Vec<f64> {
    let mut inv = vec![0.0; n * n];
    let mut e = vec![0.0; n];
    for j in 0..n {
        e.fill(0.0);
        e[j] = 1.0;
        let col = cholesky_solve(l, &e, n);
        for i in 0..n {
            inv[i * n + j] = col[i];
        }
    }
    inv
}

/// Symmetric Jacobi eigendecomposition of an `n x n` symmetric matrix.
/// Returns `(eigenvalues, V_row_major)` where `A = V * diag(eigenvalues) * V^T` and columns of `V` are eigenvectors.
pub fn sym_eig_jacobi(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    if a.len() != n * n {
        return Err(NutsError::DimensionMismatch(
            "sym_eig_jacobi matrix size mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut d = a.to_vec();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let max_sweeps = 100 * n * n.max(1);
    for _ in 0..max_sweeps {
        let mut p = 0;
        let mut q = 0;
        let mut max_off = 0.0;
        for i in 0..n {
            for j in (i + 1)..n {
                let val = d[i * n + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
        let app = d[p * n + p];
        let aqq = d[q * n + q];
        let apq = d[p * n + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        d[p * n + p] = app - t * apq;
        d[q * n + q] = aqq + t * apq;
        d[p * n + q] = 0.0;
        d[q * n + p] = 0.0;

        for r in 0..n {
            if r != p && r != q {
                let drp = d[r * n + p];
                let drq = d[r * n + q];
                d[r * n + p] = c * drp - s * drq;
                d[p * n + r] = d[r * n + p];
                d[r * n + q] = s * drp + c * drq;
                d[q * n + r] = d[r * n + q];
            }
        }
        for r in 0..n {
            let vrp = v[r * n + p];
            let vrq = v[r * n + q];
            v[r * n + p] = c * vrp - s * vrq;
            v[r * n + q] = s * vrp + c * vrq;
        }
    }
    let evals = (0..n).map(|i| d[i * n + i]).collect();
    Ok((evals, v))
}

/// Thin modified Gram-Schmidt QR decomposition with re-orthogonalization for `A` (`m x n`, `m >= n`).
/// Returns `(Q, R)` where `Q` is `m x k` (`k = min(m, n)`) and `R` is `k x n`.
pub fn thin_qr(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, usize) {
    let k = m.min(n);
    if m == 0 || n == 0 {
        return (Vec::new(), Vec::new(), 0);
    }
    let mut cols: Vec<Vec<f64>> = (0..n)
        .map(|j| (0..m).map(|i| a[i * n + j]).collect())
        .collect();
    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut r_mat = vec![0.0; k * n];
    let mut rank = 0;

    for (j, col) in cols.iter_mut().enumerate() {
        for (i, qi) in q_cols.iter().enumerate() {
            let mut proj = dot(qi, col);
            for (c, &qv) in col.iter_mut().zip(qi.iter()) {
                *c -= proj * qv;
            }
            // Re-orthogonalize for numerical stability
            let proj2 = dot(qi, col);
            for (c, &qv) in col.iter_mut().zip(qi.iter()) {
                *c -= proj2 * qv;
            }
            proj += proj2;
            r_mat[i * n + j] = proj;
        }
        let norm = dot(col, col).sqrt();
        if norm > 1e-12 && rank < k {
            r_mat[rank * n + j] = norm;
            let inv = 1.0 / norm;
            let qj: Vec<f64> = col.iter().map(|&v| v * inv).collect();
            q_cols.push(qj);
            rank += 1;
        }
    }

    let mut q_out = vec![0.0; m * rank];
    for (j, qj) in q_cols.iter().enumerate() {
        for (i, &val) in qj.iter().enumerate() {
            q_out[i * rank + j] = val;
        }
    }
    let r_out = r_mat[..rank * n].to_vec();
    (q_out, r_out, rank)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn special_functions_accuracy() {
        assert!((lgamma(1.0)).abs() < 1e-14);
        assert!((lgamma(5.0) - 24.0f64.ln()).abs() < 1e-13);
        assert!((lgamma(0.5) - 0.5 * PI.ln()).abs() < 1e-13);
        assert!((digamma(1.0) + 0.577_215_664_901_532_9).abs() < 1e-13);
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-14);
        assert!((normal_cdf(1.959_963_984_540_054) - 0.975).abs() < 1e-13);
        for &x in &[-50.0, -2.0, -LN_2 - 1e-4, -LN_2 + 1e-4, -0.3, -1e-6] {
            let v = log1m_exp(x);
            let exact = (1.0 - x.exp()).ln();
            assert!((v - exact).abs() < 1e-10, "x={x}: v={v}, exact={exact}");
        }
        for &p in &[1e-8, 0.001, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999, 1.0 - 1e-8] {
            let z = normal_inv_cdf(p);
            let p2 = normal_cdf(z);
            assert!((p - p2).abs() < 1e-12, "p={p}, z={z}, p2={p2}");
        }
    }
}
