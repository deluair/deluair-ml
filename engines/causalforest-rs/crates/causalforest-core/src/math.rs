//! Deterministic PRNG, probability distributions, quantiles, and summary statistics.

use crate::error::{CausalForestError, Result};

/// Deterministic SplitMix64 PRNG for thread-independent reproducible sampling.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    /// Creates a new PRNG from a 64-bit seed.
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    /// Derives an independent child PRNG from `(seed, stream_id)` using SplitMix64 mixing.
    pub fn from_stream(seed: u64, stream_id: u64) -> Self {
        let mut r = Self::new(seed.wrapping_add(stream_id.wrapping_mul(0xBF58_476D_1CE4_E5B9)));
        let _ = r.next_u64();
        r
    }

    /// Returns the next uniformly distributed `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniform `f64` in `[0, 1)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Returns a uniform `usize` in `[0, upper)` using unbiased Lemire multiplication.
    #[inline]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        let u = upper as u64;
        let threshold = u.wrapping_neg() % u;
        loop {
            let r = self.next_u64();
            let mul = (r as u128) * (u as u128);
            let low = mul as u64;
            if low >= threshold {
                return (mul >> 64) as usize;
            }
        }
    }

    /// Draws `k` distinct indices from `[0, n)` without replacement using partial Fisher-Yates.
    pub fn sample_without_replacement(&mut self, n: usize, k: usize) -> Vec<usize> {
        let k = k.min(n);
        let mut pool: Vec<usize> = (0..n).collect();
        for i in 0..k {
            let j = i + self.gen_range(n - i);
            pool.swap(i, j);
        }
        pool.truncate(k);
        pool
    }

    /// Draws `k` distinct indices from slice `population` without replacement.
    pub fn sample_slice_without_replacement(
        &mut self,
        population: &[usize],
        k: usize,
    ) -> Vec<usize> {
        let n = population.len();
        let k = k.min(n);
        let mut pool = population.to_vec();
        for i in 0..k {
            let j = i + self.gen_range(n - i);
            pool.swap(i, j);
        }
        pool.truncate(k);
        pool
    }
}

/// Standard normal probability density function.
#[inline]
pub fn normal_pdf(x: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * x * x).exp()
}

/// Complementary error function via the upper incomplete gamma ratio.
pub fn erfc_approx(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let tail = if x.abs() > 28. {
        0.
    } else {
        regularized_gamma_q(0.5, x * x)
    };
    if x < 0. {
        2. - tail
    } else {
        tail
    }
}

/// Standard normal cumulative distribution function `Phi(x)`.
#[inline]
pub fn normal_cdf(x: f64) -> f64 {
    const INV_SQRT_2: f64 = 0.707_106_781_186_547_5;
    0.5 * erfc_approx(-x * INV_SQRT_2)
}

/// Two-sided normal p-value `2 * (1 - Phi(|z|))`.
#[inline]
pub fn two_sided_normal_p(z: f64) -> f64 {
    if !z.is_finite() {
        return f64::NAN;
    }
    erfc_approx(z.abs() * 0.707_106_781_186_547_5).clamp(0.0, 1.0)
}

/// Inverse standard normal CDF `Phi^-1(p)` (Acklam's rational approximation, error < 1.15e-9, plus Halley refinement to ~1e-15).
pub fn normal_quantile(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(CausalForestError::InvalidInput(format!(
            "probability {p} must be in (0, 1)"
        )));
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
    // Halley refinement to machine precision
    for _ in 0..2 {
        let e = normal_cdf(x) - p;
        let u = e / normal_pdf(x).max(1e-300);
        x -= u / (1.0 + 0.5 * x * u);
    }
    Ok(x)
}

/// Natural log of Gamma function via Lanczos approximation.
pub fn ln_gamma(z: f64) -> f64 {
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
    if z < 0.5 {
        let pi = std::f64::consts::PI;
        (pi / (pi * z).sin()).ln() - ln_gamma(1.0 - z)
    } else {
        let z = z - 1.0;
        let mut x = COEFFS[0];
        for (i, &c) in COEFFS.iter().enumerate().skip(1) {
            x += c / (z + i as f64);
        }
        let t = z + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
    }
}

/// Regularized lower incomplete gamma `P(a, x)` for chi-square p-values.
pub fn regularized_gamma_p(a: f64, x: f64) -> f64 {
    if x <= 0.0 || a <= 0.0 {
        return 0.0;
    }
    if x < a + 1.0 {
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..500 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-14 {
                break;
            }
        }
        (sum * (-x + a * x.ln() - ln_gamma(a)).exp()).clamp(0.0, 1.0)
    } else {
        1.0 - regularized_gamma_q(a, x)
    }
}

/// Regularized upper incomplete gamma `Q(a, x) = 1 - P(a, x)`.
pub fn regularized_gamma_q(a: f64, x: f64) -> f64 {
    if x <= 0.0 || a <= 0.0 {
        return 1.0;
    }
    if x < a + 1.0 {
        return (1.0 - regularized_gamma_p(a, x)).clamp(0.0, 1.0);
    }
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / 1e-30;
    let mut d = 1.0 / b.max(1e-30);
    let mut h = d;
    for i in 1..=500 {
        let an = -(i as f64) * ((i as f64) - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < 1e-30 {
            d = 1e-30;
        }
        c = b + an / c;
        if c.abs() < 1e-30 {
            c = 1e-30;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-14 {
            break;
        }
    }
    ((-x + a * x.ln() - ln_gamma(a)).exp() * h).clamp(0.0, 1.0)
}

/// Upper-tail chi-square p-value `P(Chi2_df >= stat)`.
pub fn chi2_sf(stat: f64, df: usize) -> f64 {
    if !stat.is_finite() || stat < 0.0 || df == 0 {
        return f64::NAN;
    }
    regularized_gamma_q(0.5 * df as f64, 0.5 * stat)
}

/// Computes empirical quantile (`q in [0, 1]`) of a slice using linear interpolation (type 7).
pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 || q <= 0.0 {
        return sorted[0];
    }
    if q >= 1.0 {
        return sorted[sorted.len() - 1];
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Computes weighted empirical quantile from `(value, weight)` pairs sorted ascending by `value`.
pub fn weighted_quantile_sorted(sorted_pairs: &[(f64, f64)], q: f64) -> f64 {
    if sorted_pairs.is_empty() {
        return f64::NAN;
    }
    if sorted_pairs.len() == 1 || q <= 0.0 {
        return sorted_pairs[0].0;
    }
    if q >= 1.0 {
        return sorted_pairs[sorted_pairs.len() - 1].0;
    }
    let total_w: f64 = sorted_pairs.iter().map(|&(_, w)| w).sum();
    if total_w <= 0.0 {
        return f64::NAN;
    }
    let target = q * total_w;
    let mut cum = 0.0;
    for &(v, w) in sorted_pairs {
        cum += w;
        if cum >= target {
            return v;
        }
    }
    sorted_pairs[sorted_pairs.len() - 1].0
}

/// Arithmetic mean of a slice.
pub fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

/// Sample standard deviation (`n - 1` denominator).
pub fn std_dev(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let m = mean(xs);
    let ss: f64 = xs.iter().map(|&x| (x - m) * (x - m)).sum();
    (ss / (xs.len() - 1) as f64).sqrt()
}

/// Pearson correlation between two equal-length slices.
pub fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.len() < 2 {
        return f64::NAN;
    }
    let ma = mean(a);
    let mb = mean(b);
    let mut num = 0.0;
    let mut da2 = 0.0;
    let mut db2 = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = x - ma;
        let dy = y - mb;
        num += dx * dy;
        da2 += dx * dx;
        db2 += dy * dy;
    }
    let den = (da2 * db2).sqrt();
    if den <= 1e-30 {
        0.0
    } else {
        num / den
    }
}
