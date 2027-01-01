pub(crate) struct Rng(pub u64);
pub(crate) fn cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}
impl Rng {
    pub fn u(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((z ^ (z >> 31)) >> 12) as f64 + 0.5) * (1. / 4503599627370496.)
    }
    pub fn index(&mut self, n: usize) -> usize {
        (self.u() * n as f64) as usize
    }
    pub fn normal(&mut self) -> f64 {
        (-2. * self.u().ln()).sqrt() * (std::f64::consts::TAU * self.u()).cos()
    }
    pub fn gamma(&mut self, a: f64) -> f64 {
        if a < 1. {
            return self.gamma(a + 1.) * self.u().powf(1. / a);
        }
        let d = a - 1. / 3.;
        loop {
            let x = self.normal();
            let v = (1. + x / (9. * d).sqrt()).powi(3);
            if v > 0. && self.u().ln() < 0.5 * x * x + d * (1. - v + v.ln()) {
                return d * v;
            }
        }
    }
    pub fn above(&mut self, a: f64) -> f64 {
        if a <= 0. {
            loop {
                let x = self.normal();
                if x >= a {
                    return x;
                }
            }
        }
        let b = a * 0.5 + a.hypot(2.) * 0.5;
        loop {
            let x = a - self.u().ln() / b;
            if self.u().ln() <= -0.5 * (x - b).powi(2) {
                return x;
            }
        }
    }
    // Devroye alternating-series accept/reject for J*(|eta|/2) / 4.
    pub fn pg(&mut self, eta: f64) -> f64 {
        use std::f64::consts::PI;
        let z = eta.abs() / 2.;
        let t = 0.64_f64;
        let k = PI * PI / 8. + z * z / 2.;
        let ig_mass = if z > 40. {
            1.
        } else {
            cdf((t * z - 1.) / t.sqrt()) + (2. * z).exp() * cdf(-(t * z + 1.) / t.sqrt())
        };
        let tail = PI / (2. * k) * (z - k * t).exp();
        loop {
            let x = if self.u() * (tail + 2. * ig_mass) < tail {
                t - self.u().ln() / k
            } else if z * t < 1. {
                loop {
                    let e = -self.u().ln();
                    if -2. * self.u().ln() < t * e * e {
                        continue;
                    }
                    let x = t / (1. + t * e).powi(2);
                    if self.u().ln() <= -0.5 * z * z * x {
                        break x;
                    }
                }
            } else {
                loop {
                    let v = self.normal().powi(2) / (2. * z);
                    let a = 1. + v + (v * (2. + v)).sqrt();
                    let x = if self.u() < a / (1. + a) {
                        1. / (z * a)
                    } else {
                        a / z
                    };
                    if x <= t {
                        break x;
                    }
                }
            };
            let y = self.u();
            let mut s = 1.;
            let rate = if x > t { PI * PI * x / 2. } else { 2. / x };
            for n in 1.. {
                let a = n as f64;
                let r = (2. * a + 1.) * (-rate * a * (a + 1.)).exp();
                if n % 2 == 1 {
                    s -= r;
                    if y <= s {
                        return x / 4.;
                    }
                } else {
                    s += r;
                    if y > s {
                        break;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn polya_gamma_means() {
        let mut r = Rng(91);
        for z in [0_f64, 1., 3., 9., 100.] {
            let expected = if z == 0. {
                0.25
            } else {
                (z / 2.).tanh() / (2. * z)
            };
            let m = (0..100000).map(|_| r.pg(z)).sum::<f64>() / 100000.;
            assert!((m / expected - 1.).abs() < 0.012, "{z} {m}");
        }
    }
    #[test]
    fn truncation_and_gamma() {
        let mut r = Rng(13);
        for a in [-1., 0., 3.] {
            let m = (0..50000)
                .map(|_| {
                    let x = r.above(a);
                    assert!(x >= a);
                    x
                })
                .sum::<f64>()
                / 50000.;
            let expected = (-a * a / 2.).exp() / (std::f64::consts::TAU.sqrt() * cdf(-a));
            assert!((m - expected).abs() < 0.02);
        }
        let m = (0..50000).map(|_| r.gamma(3.)).sum::<f64>() / 50000.;
        assert!((m - 3.).abs() < 0.04)
    }
}
