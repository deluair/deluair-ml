use std::ops::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dual<const N: usize> {
    pub value: f64,
    pub tangent: [f64; N],
}

pub trait Scalar:
    Copy
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn constant(x: f64) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    fn sqrt(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn tanh(self) -> Self;
    fn ln_1p(self) -> Self {
        (Self::constant(1.) + self).ln()
    }
    fn exp_m1(self) -> Self {
        self.exp() - Self::constant(1.)
    }
    fn sigmoid(self) -> Self {
        Self::constant(1.) / (Self::constant(1.) + (-self).exp())
    }
    fn softplus(self) -> Self {
        self.exp().ln_1p()
    }
    fn is_zero(self) -> bool {
        false
    }
}
impl Scalar for f64 {
    fn constant(x: f64) -> Self {
        x
    }
    fn exp(self) -> Self {
        self.exp()
    }
    fn ln(self) -> Self {
        self.ln()
    }
    fn sqrt(self) -> Self {
        self.sqrt()
    }
    fn sin(self) -> Self {
        self.sin()
    }
    fn cos(self) -> Self {
        self.cos()
    }
    fn ln_1p(self) -> Self {
        self.ln_1p()
    }
    fn exp_m1(self) -> Self {
        self.exp_m1()
    }
    fn sigmoid(self) -> Self {
        let e = (-self.abs()).exp();
        if self >= 0. {
            1. / (1. + e)
        } else {
            e / (1. + e)
        }
    }
    fn softplus(self) -> Self {
        self.max(0.) + (-self.abs()).exp().ln_1p()
    }
    fn is_zero(self) -> bool {
        self == 0.
    }
    fn tanh(self) -> Self {
        self.tanh()
    }
}

impl<const N: usize> Dual<N> {
    // A passive lane contributes nothing. Constant seeds skip this FMA entirely.
    #[inline]
    fn accumulate(seed: f64, value: f64, offset: f64) -> f64 {
        if seed == 0. {
            offset
        } else {
            seed.mul_add(value, offset)
        }
    }
    /// Multiply by a passive scalar and add another active value.
    #[inline]
    pub fn scale_add(self, scale: f64, offset: Self) -> Self {
        Self {
            value: self.value.mul_add(scale, offset.value),
            tangent: std::array::from_fn(|i| {
                Self::accumulate(self.tangent[i], scale, offset.tangent[i])
            }),
        }
    }
    /// Fused primal and product rule for self * b + offset.
    #[inline]
    pub fn mul_add(self, b: Self, offset: Self) -> Self {
        Self {
            value: self.value.mul_add(b.value, offset.value),
            tangent: std::array::from_fn(|i| {
                self.tangent[i].mul_add(
                    b.value,
                    Self::accumulate(b.tangent[i], self.value, offset.tangent[i]),
                )
            }),
        }
    }
    /// Accumulate a square with a single fused operation per tangent.
    #[inline]
    pub fn square_add(self, offset: Self) -> Self {
        Self {
            value: self.value.mul_add(self.value, offset.value),
            tangent: std::array::from_fn(|i| {
                self.tangent[i].mul_add(2. * self.value, offset.tangent[i])
            }),
        }
    }
    pub fn seed(value: f64, lane: usize) -> Self {
        let mut tangent = [0.; N];
        tangent[lane] = 1.;
        Self { value, tangent }
    }
    #[inline]
    fn unary(self, value: f64, d: f64) -> Self {
        Self {
            value,
            tangent: self.tangent.map(|x| x * d),
        }
    }
    #[inline]
    fn binary(self, b: Self, value: f64, p: f64, q: f64) -> Self {
        let mut tangent = [0.; N];
        let mut i = 0;
        #[cfg(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon")
        ))]
        while i + 2 <= N {
            // SAFETY: the baseline SIMD instructions accept unaligned pairs within these arrays.
            unsafe {
                let a = self.tangent.as_ptr().add(i);
                let b = b.tangent.as_ptr().add(i);
                let out = tangent.as_mut_ptr().add(i);
                #[cfg(target_arch = "x86_64")]
                {
                    use std::arch::x86_64::*;
                    _mm_storeu_pd(
                        out,
                        _mm_add_pd(
                            _mm_mul_pd(_mm_loadu_pd(a), _mm_set1_pd(p)),
                            _mm_mul_pd(_mm_loadu_pd(b), _mm_set1_pd(q)),
                        ),
                    );
                }
                #[cfg(target_arch = "aarch64")]
                {
                    use std::arch::aarch64::*;
                    vst1q_f64(
                        out,
                        vaddq_f64(vmulq_n_f64(vld1q_f64(a), p), vmulq_n_f64(vld1q_f64(b), q)),
                    );
                }
            }
            i += 2;
        }
        while i < N {
            tangent[i] = self.tangent[i] * p + b.tangent[i] * q;
            i += 1
        }
        Self { value, tangent }
    }
}
impl<const N: usize> Scalar for Dual<N> {
    fn constant(value: f64) -> Self {
        Self {
            value,
            tangent: [0.; N],
        }
    }
    fn exp(self) -> Self {
        let y = self.value.exp();
        self.unary(y, y)
    }
    fn ln(self) -> Self {
        self.unary(self.value.ln(), 1. / self.value)
    }
    fn sqrt(self) -> Self {
        let y = self.value.sqrt();
        self.unary(y, 0.5 / y)
    }
    fn sin(self) -> Self {
        self.unary(self.value.sin(), self.value.cos())
    }
    fn cos(self) -> Self {
        self.unary(self.value.cos(), -self.value.sin())
    }
    fn ln_1p(self) -> Self {
        self.unary(self.value.ln_1p(), 1. / (1. + self.value))
    }
    fn exp_m1(self) -> Self {
        self.unary(self.value.exp_m1(), self.value.exp())
    }
    fn sigmoid(self) -> Self {
        let y = self.value.sigmoid();
        self.unary(y, y * (-self.value).sigmoid())
    }
    fn softplus(self) -> Self {
        self.unary(self.value.softplus(), self.value.sigmoid())
    }
    fn is_zero(self) -> bool {
        self.value == 0. && self.tangent == [0.; N]
    }
    fn tanh(self) -> Self {
        let y = self.value.tanh();
        self.unary(y, 1. - y * y)
    }
}
impl<const N: usize> Neg for Dual<N> {
    type Output = Self;
    fn neg(self) -> Self {
        self.unary(-self.value, -1.)
    }
}
impl<const N: usize> Add for Dual<N> {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        self.binary(b, self.value + b.value, 1., 1.)
    }
}
impl<const N: usize> Sub for Dual<N> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self.binary(b, self.value - b.value, 1., -1.)
    }
}
impl<const N: usize> Mul for Dual<N> {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        self.binary(b, self.value * b.value, b.value, self.value)
    }
}
impl<const N: usize> Div for Dual<N> {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        let y = self.value / b.value;
        self.binary(b, y, 1. / b.value, -y / b.value)
    }
}

impl<const N: usize> Sub<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn sub(self, b: f64) -> Self {
        Self {
            value: self.value - b,
            ..self
        }
    }
}
